//! Coplanar Boolean Operations Kernel
//!
//! ## Algorithmic Invariants
//!
//! ### `process_triangle` Complexity
//!
//! For **Intersection** (`want_inside = true`), complexity is O(n) in the number
//! of candidate opposing triangles — each emits at most one clipped polygon piece.
//!
//! For **Difference** (`want_inside = false`), the naive approach accumulates a
//! `remaining` fragment list that can grow as each opposing triangle is subtracted.
//! The fix uses per-fragment AABB pre-screening:
//!
//! ```text
//! For each candidate ci:
//!   aabb_ci = candidate triangle AABB
//!   For each remaining fragment frag:
//!     if aabb_of(frag) ∩ aabb_ci = ∅ → skip (O(1) guard)
//!     else → boolean_clip(Difference)
//! ```
//!
//! For a circular cross-section with N cap triangles, the number of triangles
//! that overlap any given fragment AABB is O(1) (adjacent sectors only), so the
//! total work is O(N) rather than O(N·|remaining|).
//!
//! Packed triangle-coordinate and AABB buffers use `leto::Array` as Gaia's
//! Atlas-owned contiguous numeric storage boundary. The exact clipping kernels
//! borrow slices from those arrays, so this changes storage ownership without
//! copying during the hot query loops.
//!

use super::basis::PlaneBasis;
use super::geometry2d::{aabb2, aabb_overlaps};
use crate::application::csg::boolean::BooleanOp;
use crate::application::csg::clip::{
    boolean_clip_rounded, clip_polygon_to_rounded_triangle, fan_triangulate, ClipOp,
};
use crate::application::csg::input_rounding::InputRounding;
use crate::domain::core::scalar::Point3r;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use leto::Storage;

fn emit_one(
    p0: Point3r,
    p1: Point3r,
    p2: Point3r,
    basis: &PlaneBasis,
    region: crate::domain::core::index::RegionId,
    result: &mut Vec<FaceData>,
    pool: &mut VertexPool,
) {
    let ab = p1 - p0;
    let ac = p2 - p0;
    let fn_ = ab.cross(ac);
    if fn_.norm() < 1e-20 {
        return;
    }
    let flip = fn_.dot(basis.normal) < 0.0;
    let (o0, o1, o2) = if flip { (p0, p2, p1) } else { (p0, p1, p2) };
    let v0 = pool.insert_or_weld(o0, basis.normal);
    let v1 = pool.insert_or_weld(o1, basis.normal);
    let v2 = pool.insert_or_weld(o2, basis.normal);
    if v0 != v1 && v1 != v2 && v0 != v2 {
        result.push(FaceData::new(v0, v1, v2, region));
    }
}

fn emit_poly2d(
    poly2d: &[[f64; 2]],
    basis: &PlaneBasis,
    region: crate::domain::core::index::RegionId,
    result: &mut Vec<FaceData>,
    pool: &mut VertexPool,
) {
    let poly3d: Vec<Point3r> = poly2d.iter().map(|&[u, v]| basis.lift(u, v)).collect();
    for [t0, t1, t2] in fan_triangulate(&poly3d) {
        emit_one(t0, t1, t2, basis, region, result, pool);
    }
}

/// Compute the 2-D AABB `[min_u, min_v, max_u, max_v]` of an arbitrary polygon.
///
/// Returns `None` for degenerate (empty/point/degenerate) input.
#[inline]
fn aabb2_of_poly(poly: &[[f64; 2]]) -> Option<[f64; 4]> {
    if poly.len() < 3 {
        return None;
    }
    let mut min_u = f64::MAX;
    let mut min_v = f64::MAX;
    let mut max_u = f64::MIN;
    let mut max_v = f64::MIN;
    for &[u, v] in poly {
        if u < min_u {
            min_u = u;
        }
        if u > max_u {
            max_u = u;
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if max_u - min_u < 1e-20 && max_v - min_v < 1e-20 {
        return None; // degenerate point
    }
    Some([min_u, min_v, max_u, max_v])
}

// ── Broad phase index ────────────────────────────────────────────────────────

/// 2-D sweep-and-prune broad-phase index over triangle AABBs.
/// Completeness follows from filtering all entries with `min_u <= src.max_u`
/// using exact `aabb_overlaps` checks.
struct SweepAabbIndex2d {
    by_min_u: Vec<usize>,
}

impl SweepAabbIndex2d {
    fn build(aabbs: &[[f64; 4]]) -> Self {
        let mut by_min_u: Vec<usize> = (0..aabbs.len()).collect();
        by_min_u.sort_unstable_by(|&i, &j| aabbs[i][0].total_cmp(&aabbs[j][0]));
        Self { by_min_u }
    }

    /// Query overlapping opposing AABBs into `out` (allocation-free).
    fn query_overlaps(&self, src_aabb: &[f64; 4], aabbs: &[[f64; 4]], out: &mut Vec<usize>) {
        out.clear();
        let max_u = src_aabb[2];
        let limit = self.by_min_u.partition_point(|&idx| aabbs[idx][0] <= max_u);
        for &idx in &self.by_min_u[..limit] {
            let aabb = &aabbs[idx];
            if aabb[2] < src_aabb[0] {
                continue;
            }
            if aabb_overlaps(src_aabb, aabb) {
                out.push(idx);
            }
        }
    }
}

// ── Pre-computed triangle data ─────────────────────────────────────────────────

struct TriData {
    coords2d: [f64; 6],    // [ax,ay, bx,by, cx,cy] for point-in-union and clipping
    aabb2d: [f64; 4],      // [min_u, min_v, max_u, max_v], grown by the rounding
    verts3d: [Point3r; 3], // 3-D positions (needed to emit original triangles)
}

struct CoplanarBuffers {
    tris: leto::Array<[f64; 6], leto::VecStorage<[f64; 6]>, 1>,
    aabbs: leto::Array<[f64; 4], leto::VecStorage<[f64; 4]>, 1>,
}

struct CoplanarOperandView<'a> {
    faces: &'a [FaceData],
    data: &'a [TriData],
    tris: &'a [[f64; 6]],
    aabbs: &'a [[f64; 4]],
    index: &'a SweepAabbIndex2d,
}

impl CoplanarBuffers {
    fn from_tri_data(data: &[TriData]) -> Self {
        let tris = data.iter().map(|tri| tri.coords2d).collect();
        let aabbs = data.iter().map(|tri| tri.aabb2d).collect();
        Self {
            tris: leto::Array::from_shape_vec([data.len()], tris)
                .expect("invariant: collected one coordinate row per triangle"),
            aabbs: leto::Array::from_shape_vec([data.len()], aabbs)
                .expect("invariant: collected one AABB row per triangle"),
        }
    }

    #[inline]
    fn tris(&self) -> &[[f64; 6]] {
        self.tris.storage().as_slice()
    }

    #[inline]
    fn aabbs(&self) -> &[[f64; 4]] {
        self.aabbs.storage().as_slice()
    }
}

fn build_tri_data(
    faces: &[FaceData],
    pool: &VertexPool,
    basis: &PlaneBasis,
    rounding: InputRounding,
) -> Vec<TriData> {
    faces
        .iter()
        .map(|f| {
            let p = *pool.position(f.vertices[0]);
            let q = *pool.position(f.vertices[1]);
            let r = *pool.position(f.vertices[2]);
            let [px, py] = basis.project(&p);
            let [qx, qy] = basis.project(&q);
            let [rx, ry] = basis.project(&r);
            TriData {
                coords2d: [px, py, qx, qy, rx, ry],
                aabb2d: rounding.grow_2d(aabb2(px, py, qx, qy, rx, ry)),
                verts3d: [p, q, r],
            }
        })
        .collect()
}

// ── Core: process one source triangle against opposing triangles ───────────────

/// Process one source triangle (in 2-D) against opposing triangles.
///
/// `want_inside = true`  → emit src ∩ (∪ opp)   (Intersection)
/// `want_inside = false` → emit src \ (∪ opp)   (Difference / Union B\A)
#[expect(
    clippy::too_many_arguments,
    reason = "coplanar Boolean kernel: source geometry, opposing slices, spatial index, classification flag, output buffers, and scratch space are all required by the algorithm — grouping into a struct would add indirection to a hot inner loop"
)]
fn process_triangle(
    src: &[f64; 6],        // [ax,ay,bx,by,cx,cy] of source in 2-D
    src_3d: &[Point3r; 3], // 3-D positions for fast-path emit
    src_aabb: &[f64; 4],
    aabb_index: &SweepAabbIndex2d,
    opp: &[TriData],
    opp_tris: &[[f64; 6]], // 2-D coords of ALL opposing triangles
    opp_aabbs: &[[f64; 4]],
    want_inside: bool,
    basis: &PlaneBasis,
    rounding: InputRounding,
    region: crate::domain::core::index::RegionId,
    result: &mut Vec<FaceData>,
    pool: &mut VertexPool,
    candidates: &mut Vec<usize>,
) {
    aabb_index.query_overlaps(src_aabb, opp_aabbs, candidates);

    if candidates.is_empty() {
        if !want_inside {
            emit_one(src_3d[0], src_3d[1], src_3d[2], basis, region, result, pool);
        }
        return;
    }

    let corners = |[ax, ay, bx, by, cx, cy]: [f64; 6]| [[ax, ay], [bx, by], [cx, cy]];
    let in_opposing = |p: [f64; 2]| {
        candidates
            .iter()
            .any(|&i| rounding.triangle_holds(corners(opp_tris[i]), p))
    };
    let [va, vb, vc] = corners(*src).map(in_opposing);

    let all_in = va && vb && vc;
    let all_out_vertices = !va && !vb && !vc;
    let all_out = all_out_vertices
        && candidates.iter().all(|&i| {
            !corners(opp_tris[i])
                .into_iter()
                .any(|p| rounding.triangle_holds(corners(*src), p))
        });

    if all_in {
        if want_inside {
            emit_one(src_3d[0], src_3d[1], src_3d[2], basis, region, result, pool);
        }
        return;
    }
    if all_out && want_inside {
        return;
    }

    let src_poly: Vec<[f64; 2]> = corners(*src).to_vec();

    if want_inside {
        for &ci in candidates.iter() {
            let inside =
                clip_polygon_to_rounded_triangle(&src_poly, corners(opp[ci].coords2d), rounding);
            if inside.len() >= 3 {
                emit_poly2d(&inside, basis, region, result, pool);
            }
        }
    } else {
        // ── Difference path: src \ (∪ candidates) ────────────────────────────
        // Maintain a list of remaining polygon fragments representing the
        // portion of `src` not yet subtracted by any candidate.
        //
        // AABB pre-screening: skip `boolean_clip` when fragment/candidate
        // boxes do not overlap.
        // For a circular cross-section, each fragment only overlaps O(1)
        // adjacent sector triangles, reducing the total work from O(N·|rem|)
        // to O(N) for N candidate triangles.
        //
        // **Invariant**: at all times, `remaining` exactly partitions the
        // portion of `src` lying outside all subtracted candidates so far.
        let mut remaining: Vec<Vec<[f64; 2]>> = vec![src_poly];

        for &ci in candidates.iter() {
            let cand_aabb = opp_aabbs[ci];
            let b_poly = corners(opp[ci].coords2d);

            let mut new_rem: Vec<Vec<[f64; 2]>> = Vec::with_capacity(remaining.len());

            for poly in remaining {
                // AABB guard: if this fragment cannot possibly overlap the
                // candidate triangle, skip the CDT call entirely.
                match aabb2_of_poly(&poly) {
                    None => {} // degenerate fragment — discard
                    Some(frag_aabb) if !aabb_overlaps(&frag_aabb, &cand_aabb) => {
                        new_rem.push(poly); // no overlap — fragment unchanged
                    }
                    Some(_) => {
                        // Actual clip: fragment minus candidate triangle.
                        let pieces = 
                            boolean_clip_rounded(&poly, &b_poly, ClipOp::Difference, rounding);
                        for piece in pieces {
                            if piece.len() >= 3 {
                                new_rem.push(piece);
                            }
                        }
                    }
                }
            }
            remaining = new_rem;

            // Early exit: nothing left to subtract from.
            if remaining.is_empty() {
                return;
            }
        }

        for poly in &remaining {
            emit_poly2d(poly, basis, region, result, pool);
        }
    }
}

/// Process one operand's coplanar source triangles against the opposing operand.
fn process_coplanar_operand(
    op: BooleanOp,
    src: &CoplanarOperandView<'_>,
    opp: &CoplanarOperandView<'_>,
    basis: &PlaneBasis,
    rounding: InputRounding,
    result: &mut Vec<FaceData>,
    pool: &mut VertexPool,
    candidate_buf: &mut Vec<usize>,
) {
    for (src_idx, face) in src.faces.iter().enumerate() {
        let src_tri = &src.tris[src_idx];
        let src_3d = &src.data[src_idx].verts3d;
        let src_aabb = &src.aabbs[src_idx];

        match op {
            BooleanOp::Union => {
                process_triangle(
                    src_tri,
                    src_3d,
                    src_aabb,
                    opp.index,
                    opp.data,
                    opp.tris,
                    opp.aabbs,
                    false,
                    basis,
                    rounding,
                    face.region,
                    result,
                    pool,
                    candidate_buf,
                );
                process_triangle(
                    src_tri,
                    src_3d,
                    src_aabb,
                    opp.index,
                    opp.data,
                    opp.tris,
                    opp.aabbs,
                    true,
                    basis,
                    rounding,
                    face.region,
                    result,
                    pool,
                    candidate_buf,
                );
            }
            BooleanOp::Intersection => {
                process_triangle(
                    src_tri,
                    src_3d,
                    src_aabb,
                    opp.index,
                    opp.data,
                    opp.tris,
                    opp.aabbs,
                    true,
                    basis,
                    rounding,
                    face.region,
                    result,
                    pool,
                    candidate_buf,
                );
            }
            BooleanOp::Difference => {
                process_triangle(
                    src_tri,
                    src_3d,
                    src_aabb,
                    opp.index,
                    opp.data,
                    opp.tris,
                    opp.aabbs,
                    false,
                    basis,
                    rounding,
                    face.region,
                    result,
                    pool,
                    candidate_buf,
                );
            }
        }
    }
}

pub(crate) fn boolean_coplanar(
    op: BooleanOp,
    faces_a: &[FaceData],
    faces_b: &[FaceData],
    pool: &mut VertexPool,
    basis: &PlaneBasis,
    rounding: InputRounding,
) -> Vec<FaceData> {
    let mut result: Vec<FaceData> = Vec::new();

    let b_data = build_tri_data(faces_b, pool, basis, rounding);
    let a_data = build_tri_data(faces_a, pool, basis, rounding);

    let b_buffers = CoplanarBuffers::from_tri_data(&b_data);
    let a_buffers = CoplanarBuffers::from_tri_data(&a_data);
    let b_tris = b_buffers.tris();
    let a_tris = a_buffers.tris();
    let b_aabbs = b_buffers.aabbs();
    let a_aabbs = a_buffers.aabbs();
    let b_index = SweepAabbIndex2d::build(b_aabbs);
    let a_index = SweepAabbIndex2d::build(a_aabbs);
    let mut candidate_buf_ab: Vec<usize> = Vec::new();
    let mut candidate_buf_ba: Vec<usize> = Vec::new();
    let a_view = CoplanarOperandView {
        faces: faces_a,
        data: &a_data,
        tris: a_tris,
        aabbs: a_aabbs,
        index: &a_index,
    };
    let b_view = CoplanarOperandView {
        faces: faces_b,
        data: &b_data,
        tris: b_tris,
        aabbs: b_aabbs,
        index: &b_index,
    };

    process_coplanar_operand(
        op,
        &a_view,
        &b_view,
        basis,
        rounding,
        &mut result,
        pool,
        &mut candidate_buf_ab,
    );

    if matches!(op, BooleanOp::Union) {
        process_coplanar_operand(
            BooleanOp::Difference,
            &b_view,
            &a_view,
            basis,
            rounding,
            &mut result,
            pool,
            &mut candidate_buf_ba,
        );
    }

    result
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::many_single_char_names,
        reason = "standard radius and offset naming in coplanar-operation tests"
    )]
    use super::super::geometry2d::polygon_area_2d;
    use super::{aabb_overlaps, CoplanarBuffers, SweepAabbIndex2d, TriData};
    use crate::application::csg::boolean::{csg_boolean, BooleanOp};
    use crate::domain::core::scalar::Point3r;
    use crate::domain::geometry::primitives::{Disk, PrimitiveMesh};
    use crate::domain::mesh::IndexedMesh;

    fn area(mesh: &IndexedMesh) -> f64 {
        mesh.faces
            .iter()
            .map(|f| {
                let a = mesh.vertices.position(f.vertices[0]);
                let b = mesh.vertices.position(f.vertices[1]);
                let c = mesh.vertices.position(f.vertices[2]);
                (b - a).cross(c - a).norm() * 0.5
            })
            .sum()
    }

    fn disk(cx: f64, r: f64, n: usize) -> IndexedMesh {
        use crate::domain::core::scalar::Point3r;
        Disk {
            center: Point3r::new(cx, 0., 0.),
            radius: r,
            segments: n,
        }
        .build()
        .unwrap()
    }

    #[test]
    fn sweep_index_matches_bruteforce_candidates() {
        let opp_aabbs = vec![
            [-2.0, -1.0, -1.0, 1.0],
            [-0.5, -0.5, 0.5, 0.5],
            [0.25, -1.5, 1.0, -0.25],
            [1.0, 0.0, 2.0, 2.0],
            [-1.5, 1.1, -0.2, 2.2],
        ];
        let queries = vec![
            [-3.0, -0.2, -1.2, 0.2],
            [-0.75, -0.75, 0.75, 0.75],
            [0.1, -2.0, 1.1, -0.1],
            [0.8, -0.2, 1.8, 1.8],
            [-10.0, -10.0, 10.0, 10.0],
            [2.1, 2.1, 3.0, 3.0],
        ];

        let index = SweepAabbIndex2d::build(&opp_aabbs);
        let mut got = Vec::new();
        for q in queries {
            index.query_overlaps(&q, &opp_aabbs, &mut got);
            got.sort_unstable();

            let mut want: Vec<usize> = opp_aabbs
                .iter()
                .enumerate()
                .filter(|(_, b)| aabb_overlaps(&q, b))
                .map(|(i, _)| i)
                .collect();
            want.sort_unstable();

            assert_eq!(got, want, "query={q:?}");
        }
    }

    #[test]
    fn sweep_index_orders_min_u_totally() {
        let opp_aabbs = vec![
            [0.0, -1.0, 1.0, 1.0],
            [f64::NAN, -1.0, 1.0, 1.0],
            [-0.0, -1.0, 1.0, 1.0],
            [f64::NEG_INFINITY, -1.0, 1.0, 1.0],
        ];
        let index = SweepAabbIndex2d::build(&opp_aabbs);
        let mut expected: Vec<usize> = (0..opp_aabbs.len()).collect();
        expected.sort_unstable_by(|&i, &j| opp_aabbs[i][0].total_cmp(&opp_aabbs[j][0]));

        assert_eq!(index.by_min_u, expected);
    }

    #[test]
    fn coplanar_buffers_preserve_packed_triangle_order() {
        let data = vec![
            TriData {
                coords2d: [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                aabb2d: [0.0, 0.0, 1.0, 1.0],
                verts3d: [
                    Point3r::new(0.0, 0.0, 0.0),
                    Point3r::new(1.0, 0.0, 0.0),
                    Point3r::new(0.0, 1.0, 0.0),
                ],
            },
            TriData {
                coords2d: [1.0, 1.0, 2.0, 1.0, 1.0, 2.0],
                aabb2d: [1.0, 1.0, 2.0, 2.0],
                verts3d: [
                    Point3r::new(1.0, 1.0, 0.0),
                    Point3r::new(2.0, 1.0, 0.0),
                    Point3r::new(1.0, 2.0, 0.0),
                ],
            },
        ];

        let buffers = CoplanarBuffers::from_tri_data(&data);

        assert_eq!(
            buffers.tris(),
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 2.0, 1.0, 1.0, 2.0]
            ]
        );
        assert_eq!(
            buffers.aabbs(),
            [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]]
        );
    }

    #[test]
    fn split_outside_partition_identity() {
        use crate::application::csg::clip::{
            clip_polygon_to_triangle, split_polygon_outside_triangle,
        };

        let poly = vec![[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]];
        let (dx, dy, ex, ey, fx, fy) = (0.5, 0.0, 1.5, 0.0, 1.0, 1.0);
        let a_poly = polygon_area_2d(&poly);
        let a_inside = polygon_area_2d(&clip_polygon_to_triangle(&poly, dx, dy, ex, ey, fx, fy));
        let a_outside: f64 = split_polygon_outside_triangle(&poly, dx, dy, ex, ey, fx, fy)
            .iter()
            .map(|p| polygon_area_2d(p))
            .sum();
        let err1 = ((a_inside + a_outside) - a_poly).abs();
        assert!(err1 < 1e-12, "case 1: partition err={err1:.2e}");
    }

    #[test]
    fn identical_disks_union_equals_single() {
        let a = disk(0., 1., 64);
        let b = disk(0., 1., 64);
        let u = csg_boolean(BooleanOp::Union, &a, &b).unwrap();
        let err = (area(&u) - std::f64::consts::PI).abs() / std::f64::consts::PI;
        assert!(err < 0.02, "union err {:.1}%", err * 100.);
    }

    #[test]
    fn offset_disks_intersection_area() {
        let (r, d) = (1.0_f64, 1.0_f64);
        let a = disk(-d / 2., r, 128);
        let b = disk(d / 2., r, 128);
        let inter = csg_boolean(BooleanOp::Intersection, &a, &b).unwrap();
        let th = (d / (2. * r)).acos();
        let exp = 2. * r * r * (th - th.sin() * th.cos());
        let err = (area(&inter) - exp).abs() / exp;
        assert!(err < 0.02, "inter err {:.1}%", err * 100.);
    }

    #[test]
    fn disk_inclusion_exclusion() {
        let (r, d) = (1.0_f64, 1.0_f64);
        let a = disk(-d / 2., r, 128);
        let b = disk(d / 2., r, 128);
        let u = csg_boolean(BooleanOp::Union, &a, &b).unwrap();
        let i = csg_boolean(BooleanOp::Intersection, &a, &b).unwrap();
        let lhs = area(&a) + area(&b);
        let rhs = area(&u) + area(&i);
        let err = (lhs - rhs).abs() / lhs;
        assert!(err < 0.02, "incl-excl err {:.1}%", err * 100.);
    }

    #[test]
    fn disk_difference_area() {
        let (r, d) = (1.0_f64, 1.0_f64);
        let a = disk(-d / 2., r, 128);
        let b = disk(d / 2., r, 128);
        let diff = csg_boolean(BooleanOp::Difference, &a, &b).unwrap();
        let inter = csg_boolean(BooleanOp::Intersection, &a, &b).unwrap();
        let area_a = area(&a);
        let lhs = area(&diff) + area(&inter);
        let err = (lhs - area_a).abs() / area_a;
        assert!(err < 0.05, "inclusion-exclusion err {:.1}%", err * 100.);
    }
}
