//! CDT-based polygon clipping backend (canonical production path).
//!
//! Triangulates both polygons and their intersections using constrained
//! Delaunay triangulation, then classifies triangles by centroid
//! winding-number tests.
//!
//! This is the production backend behind `clip2d::boolean_clip`.

use super::geometry::{ensure_ccw, point_in_polygon, seg_intersect};
use super::ClipOp;
use crate::application::csg::arrangement::planar::{
    build_pslg_from_points_and_edges, collect_points_on_segment_interior_indexed,
    insert_shattered_subedges, PlanarEdgeKey, PlanarPointGridIndex,
};
use crate::application::csg::input_rounding::InputRounding;
use crate::application::welding::GridCell2d;
use crate::domain::core::constants::{
    CLIP2D_INTERSECT_PARAM_MARGIN, CLIP2D_SHATTER_DIST_SQ, CLIP2D_SHATTER_PARAM_MARGIN,
    CLIP2D_WELD_LEN,
};
use crate::domain::geometry::predicates::Orientation;
use hashbrown::HashMap;

/// Weld distance for the point grid and intersection welds.
///
/// Delegates to [`CLIP2D_WELD_LEN`] (SSOT).
const WELD_TOL: f64 = CLIP2D_WELD_LEN;
/// Parameter margin for "strictly interior" on a clip segment.
///
/// Delegates to [`CLIP2D_INTERSECT_PARAM_MARGIN`] (SSOT).
const INTERIOR_TOL: f64 = CLIP2D_INTERSECT_PARAM_MARGIN;

#[derive(Clone, Copy, Debug)]
struct EdgeAabb2d {
    a: [f64; 2],
    b: [f64; 2],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl EdgeAabb2d {
    fn new(a: [f64; 2], b: [f64; 2]) -> Self {
        Self {
            a,
            b,
            min_x: a[0].min(b[0]),
            min_y: a[1].min(b[1]),
            max_x: a[0].max(b[0]),
            max_y: a[1].max(b[1]),
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "degenerate-edge guard: consecutive polygon vertices that are bitwise-identical produce zero-length edges; comparing the 2-element f64 arrays by equality is correct here since they must be the same values from the same polygon array"
    )]
    fn from_polygon(poly: &[[f64; 2]]) -> Vec<Self> {
        let n = poly.len();
        let mut edges = Vec::with_capacity(n);
        for i in 0..n {
            let j = (i + 1) % n;
            let a = poly[i];
            let b = poly[j];
            if a != b {
                edges.push(Self::new(a, b));
            }
        }
        edges
    }

    #[inline]
    fn aabb_overlaps(self, other: Self) -> bool {
        self.min_x <= other.max_x
            && other.min_x <= self.max_x
            && self.min_y <= other.max_y
            && other.min_y <= self.max_y
    }
}

/// Uniform-grid spatial welding for 2-D points.
///
/// # Theorem — 3x3 neighborhood suffices
///
/// Let the grid cell width be `h = tol`. For any two points `p` and `q` with
/// `||p-q||_2 < tol`, their cell coordinates differ by at most 1 along each
/// axis, so `q` lies in one of the 9 neighboring cells of `p`.
///
/// **Proof sketch**
///
/// For each axis, `|p_i-q_i| <= ||p-q||_2 < h`. Dividing by `h` and taking
/// floor indices implies cell index difference in `{-1,0,1}`. Cartesian product
/// over two axes gives exactly the 3x3 neighborhood. ∎
struct SpatialHashWeld2d {
    inv_cell: f64,
    tol_sq: f64,
    bins: HashMap<GridCell2d, Vec<usize>>,
}

impl SpatialHashWeld2d {
    fn new(tol: f64) -> Self {
        Self {
            inv_cell: 1.0 / tol,
            tol_sq: tol * tol,
            bins: HashMap::new(),
        }
    }

    #[inline]
    fn cell_of(&self, p: [f64; 2]) -> GridCell2d {
        GridCell2d::from_point(&p, self.inv_cell)
    }

    fn insert_or_weld(&mut self, p: [f64; 2], unique: &mut Vec<[f64; 2]>) -> usize {
        let cell = self.cell_of(p);

        for nb_cell in cell.neighborhood_9() {
            if let Some(candidates) = self.bins.get(&nb_cell) {
                for &idx in candidates {
                    let q = unique[idx];
                    let ex = p[0] - q[0];
                    let ey = p[1] - q[1];
                    if ex * ex + ey * ey <= self.tol_sq {
                        return idx;
                    }
                }
            }
        }

        let idx = unique.len();
        unique.push(p);
        self.bins.entry(cell).or_default().push(idx);
        idx
    }
}

/// Sweep index for clip edges sorted by `min_x`.
struct ClipEdgeSweepIndex2d {
    by_min_x: Vec<usize>,
}

impl ClipEdgeSweepIndex2d {
    fn build(clip_edges: &[EdgeAabb2d]) -> Self {
        let mut by_min_x: Vec<usize> = (0..clip_edges.len()).collect();
        by_min_x.sort_unstable_by(|&i, &j| clip_edges[i].min_x.total_cmp(&clip_edges[j].min_x));
        Self { by_min_x }
    }

    /// Collect all clip-edge indices whose AABBs overlap `subject_edge`.
    ///
    /// # Theorem — completeness
    ///
    /// Let `L = {c | c.min_x <= s.max_x}`. Any clip edge whose AABB overlaps
    /// `s` must be in `L` (x-overlap necessity), so scanning only `L` cannot
    /// miss true overlaps. Filtering by `c.max_x >= s.min_x` and y-overlap then
    /// yields exactly the AABB-overlap set.
    fn query_overlaps(
        &self,
        subject_edge: EdgeAabb2d,
        clip_edges: &[EdgeAabb2d],
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let limit = self
            .by_min_x
            .partition_point(|&idx| clip_edges[idx].min_x <= subject_edge.max_x);
        for &cj in &self.by_min_x[..limit] {
            let ce = clip_edges[cj];
            if ce.max_x < subject_edge.min_x {
                continue;
            }
            if subject_edge.aabb_overlaps(ce) {
                out.push(cj);
            }
        }
        // Preserve original clip-edge order for deterministic welding behavior.
        out.sort_unstable();
    }
}

/// Emit all subject-vs-clip edge pairs whose AABBs overlap using sweep queries.
fn collect_overlapping_edge_pairs_sweep(
    subject_edges: &[EdgeAabb2d],
    clip_edges: &[EdgeAabb2d],
    mut emit: impl FnMut(usize, usize),
) {
    let index = ClipEdgeSweepIndex2d::build(clip_edges);
    let mut candidates: Vec<usize> = Vec::new();
    for (si, &se) in subject_edges.iter().enumerate() {
        index.query_overlaps(se, clip_edges, &mut candidates);
        for &cj in &candidates {
            emit(si, cj);
        }
    }
}

/// CDT-based polygon clipping using constrained Delaunay triangulation.
///
/// # Algorithm
///
/// 1. Weld subject and clip vertices into a shared unique set (`O(n)` expected).
/// 2. Find edge-edge intersection points using sweep broad-phase + exact segment test.
/// 3. Build a PSLG with shattered constraint edges from both polygons.
/// 4. Compute CDT.
/// 5. Classify each output triangle by testing its centroid against both
///    input polygons (winding number test).
#[expect(
    clippy::similar_names,
    reason = "subject/clip polygon shorthand is standard for clipping algorithms"
)]
pub(crate) fn cdt_clip(
    subject: &[[f64; 2]],
    clip: &[[f64; 2]],
    op: ClipOp,
    rounding: InputRounding,
) -> Vec<Vec<[f64; 2]>> {
    use crate::application::delaunay::Cdt;

    if subject.len() < 3 || clip.len() < 3 {
        return Vec::new();
    }

    let mut subj = subject.to_vec();
    let mut clp = clip.to_vec();
    ensure_ccw(&mut subj);
    ensure_ccw(&mut clp);

    let mut unique: Vec<[f64; 2]> = Vec::with_capacity(subj.len() + clp.len());
    let mut welder = SpatialHashWeld2d::new(WELD_TOL);

    let mut subj_indices: Vec<usize> = Vec::with_capacity(subj.len());
    let mut clip_indices: Vec<usize> = Vec::with_capacity(clp.len());

    for &p in &subj {
        subj_indices.push(welder.insert_or_weld(p, &mut unique));
    }
    for &p in &clp {
        clip_indices.push(welder.insert_or_weld(p, &mut unique));
    }

    let subj_edges = EdgeAabb2d::from_polygon(&subj);
    let clip_edges = EdgeAabb2d::from_polygon(&clp);

    collect_overlapping_edge_pairs_sweep(&subj_edges, &clip_edges, |si, cj| {
        let se = subj_edges[si];
        let ce = clip_edges[cj];
        // Edges on one line overlap instead of crossing. Where two lines cross
        // that differ by a rounding only, says nothing.
        if [ce.a, ce.b].map(|p| rounding.orient_2d(se.a, se.b, p)) == [Orientation::Degenerate; 2] {
            return;
        }
        if let Some((t, s)) = seg_intersect(se.a, se.b, ce.a, ce.b)
            && t > INTERIOR_TOL
            && t < 1.0 - INTERIOR_TOL
            && s > INTERIOR_TOL
            && s < 1.0 - INTERIOR_TOL
        {
            let px = se.a[0] + t * (se.b[0] - se.a[0]);
            let py = se.a[1] + t * (se.b[1] - se.a[1]);
            let _ = welder.insert_or_weld([px, py], &mut unique);
        }
    });

    if unique.len() < 3 {
        return Vec::new();
    }

    let point_index = PlanarPointGridIndex::new(&unique, WELD_TOL);
    let mut pslg_edges = Vec::<PlanarEdgeKey>::new();
    add_shattered_edges(&subj, &subj_indices, &unique, &point_index, &mut pslg_edges);
    add_shattered_edges(&clp, &clip_indices, &unique, &point_index, &mut pslg_edges);

    pslg_edges.sort_unstable();
    pslg_edges.dedup();

    let pslg = build_pslg_from_points_and_edges(&unique, &pslg_edges);

    let cdt = Cdt::from_pslg(&pslg);
    let dt = cdt.triangulation();

    let verts = dt.vertices();
    let mut result: Vec<Vec<[f64; 2]>> = Vec::new();

    for (_, tri) in dt.interior_triangles() {
        let [v0, v1, v2] = tri.vertices;
        let p0 = [verts[v0.idx()].x, verts[v0.idx()].y];
        let p1 = [verts[v1.idx()].x, verts[v1.idx()].y];
        let p2 = [verts[v2.idx()].x, verts[v2.idx()].y];

        let mx = (p0[0] + p1[0] + p2[0]) / 3.0;
        let my = (p0[1] + p1[1] + p2[1]) / 3.0;

        let in_subj = point_in_polygon(mx, my, &subj);
        let in_clip = point_in_polygon(mx, my, &clp);

        let keep = match op {
            ClipOp::Intersection => in_subj && in_clip,
            ClipOp::Union => in_subj || in_clip,
            ClipOp::Difference => in_subj && !in_clip,
        };

        if keep {
            result.push(vec![p0, p1, p2]);
        }
    }

    result
}

fn add_shattered_edges(
    poly: &[[f64; 2]],
    indices: &[usize],
    unique: &[[f64; 2]],
    point_index: &PlanarPointGridIndex,
    pslg_edges: &mut Vec<PlanarEdgeKey>,
) {
    let n = poly.len();
    let mut candidates: Vec<usize> = Vec::new();
    let mut on_edge: Vec<(f64, usize)> = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let ri = indices[i];
        let rj = indices[j];
        if ri == rj {
            continue;
        }
        collect_points_on_segment_interior_indexed(
            unique,
            point_index,
            poly[i],
            poly[j],
            (ri, rj),
            CLIP2D_SHATTER_PARAM_MARGIN,
            CLIP2D_SHATTER_DIST_SQ,
            &mut candidates,
            &mut on_edge,
        );
        insert_shattered_subedges(&mut on_edge, pslg_edges);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hashbrown::HashSet;
    use proptest::prelude::*;

    fn brute_overlapping_pairs(
        subject: &[EdgeAabb2d],
        clip: &[EdgeAabb2d],
    ) -> HashSet<(usize, usize)> {
        let mut set = HashSet::new();
        for (i, &se) in subject.iter().enumerate() {
            for (j, &ce) in clip.iter().enumerate() {
                if se.aabb_overlaps(ce) {
                    let _ = set.insert((i, j));
                }
            }
        }
        set
    }

    fn sweep_overlapping_pairs(
        subject: &[EdgeAabb2d],
        clip: &[EdgeAabb2d],
    ) -> HashSet<(usize, usize)> {
        let mut set = HashSet::new();
        collect_overlapping_edge_pairs_sweep(subject, clip, |i, j| {
            let _ = set.insert((i, j));
        });
        set
    }

    proptest! {
        #[test]
        fn sweep_pairs_match_bruteforce(
            subj in prop::collection::vec((-40_i16..40_i16, -40_i16..40_i16), 3..10),
            clip in prop::collection::vec((-40_i16..40_i16, -40_i16..40_i16), 3..10)
        ) {
            let subj_poly: Vec<[f64;2]> = subj.into_iter()
                .map(|(x,y)| [f64::from(x) * 0.25, f64::from(y) * 0.25])
                .collect();
            let clip_poly: Vec<[f64;2]> = clip.into_iter()
                .map(|(x,y)| [f64::from(x) * 0.25, f64::from(y) * 0.25])
                .collect();

            let subj_edges = EdgeAabb2d::from_polygon(&subj_poly);
            let clip_edges = EdgeAabb2d::from_polygon(&clip_poly);

            let brute = brute_overlapping_pairs(&subj_edges, &clip_edges);
            let sweep = sweep_overlapping_pairs(&subj_edges, &clip_edges);
            prop_assert_eq!(sweep, brute);
        }

        #[test]
        fn spatial_hash_weld_is_idempotent_and_merges_close_points(
            x in -10_000.0_f64..10_000.0_f64,
            y in -10_000.0_f64..10_000.0_f64,
            dx in -2.0e-9_f64..2.0e-9_f64,
            dy in -2.0e-9_f64..2.0e-9_f64,
        ) {
            let mut unique = Vec::new();
            let mut welder = SpatialHashWeld2d::new(WELD_TOL);

            let p = [x, y];
            let q = [x + dx, y + dy];

            let i0 = welder.insert_or_weld(p, &mut unique);
            let i1 = welder.insert_or_weld(p, &mut unique);
            let i2 = welder.insert_or_weld(q, &mut unique);

            prop_assert_eq!(i0, i1);
            prop_assert_eq!(i0, i2);
            prop_assert_eq!(unique.len(), 1);
        }
    }

    #[test]
    fn sweep_finds_crossing_pair() {
        let subject = vec![[0.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let clip = vec![[0.0, 2.0], [2.0, 0.0], [2.0, 2.0]];

        let subject_edges = EdgeAabb2d::from_polygon(&subject);
        let clip_edges = EdgeAabb2d::from_polygon(&clip);

        let pairs = sweep_overlapping_pairs(&subject_edges, &clip_edges);
        assert!(
            !pairs.is_empty(),
            "crossing polygons must produce overlap candidates"
        );
    }
}
