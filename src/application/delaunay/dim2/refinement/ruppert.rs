//! Ruppert's refinement algorithm.
//!
//! # Theorem — Ruppert Termination and Quality Guarantee
//!
//! **Statement** (Ruppert 1995; Miller, Pav & Walkington 2003): Given a valid
//! PSLG, the algorithm terminates for every bound $B \geq \sqrt{2}$, and in the
//! result
//! 1. no segment is encroached;
//! 2. every triangle has a radius-edge ratio $\leq B$, that is, no angle below
//!    $\arcsin(1/2B) \geq 20.7°$, unless its shortest edge subtends an input
//!    angle below 60° (see below).
//!
//! **Proof sketch**: Vertices are only added at two kinds of places. The
//! circumcenter (or off-center) of a triangle over the bound is at least
//! $B \cdot l_{\min}$ away from every vertex, so it does not create an edge
//! shorter than those around it. A point on a segment is added when a vertex
//! or a rejected circumcenter lies inside its diametral circle, and then the
//! new edges are shorter by a factor of $\sqrt{2}$ at most. With
//! $B \geq \sqrt{2}$ the two factors cancel along every chain of insertions,
//! so edge lengths stay above a multiple of the local feature size, and a
//! packing argument bounds the number of vertices.
//!
//! # Small input angles
//!
//! Where two segments meet at less than 45°, splitting one at its midpoint can
//! put a vertex inside the diametral circle of the other and vice versa for
//! ever. Two rules stop that:
//!
//! 1. **Concentric shells** (Ruppert 1995, §6): a segment whose endpoint is
//!    the apex of an angle below 60° is split at a distance from the apex that
//!    is a power of two. The segments around the apex end up with vertices at
//!    the same distances, and those do not encroach on each other.
//! 2. **Triangles across the angle stay** (Miller, Pav & Walkington 2003): the
//!    edge between two vertices on the same shell subtends the input angle.
//!    It is short because the angle is small, and no vertex can change that. A
//!    triangle whose shortest edge is such an edge is not refined.
//!
//! # Which triangles are looked at
//!
//! An insertion changes only the triangles around the new vertex. They are
//! examined right away, for encroachment and for quality. A triangle whose
//! circumcenter was rejected goes back into the queue behind the segments that
//! rejected it, so a triangle over the bound leaves the queue only by leaving
//! the mesh.
//!
//! # References
//!
//! - Ruppert, J. (1995). A Delaunay refinement algorithm for quality
//!   2-dimensional mesh generation. *J. Algorithms* 18(3).
//! - Shewchuk, J. R. (2002). Delaunay refinement algorithms for triangular mesh
//!   generation. *Computational Geometry* 22(1–3).
//! - Miller, G. L., Pav, S. E. & Walkington, N. J. (2003). When and why
//!   Ruppert's algorithm works. *12th International Meshing Roundtable*.
//! - Üngör, A. (2009). Off-centers: A new type of Steiner points for computing
//!   size-optimal quality-guaranteed Delaunay triangulations. *Computational
//!   Geometry* 42(2).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::application::delaunay::dim2::constraint::enforce::{Cdt, Probe};
use crate::application::delaunay::dim2::pslg::vertex::{PslgVertex, PslgVertexId};
use crate::application::delaunay::dim2::refinement::circumcenter::off_center;
use crate::application::delaunay::dim2::refinement::metric::MetricTensor;
use crate::application::delaunay::dim2::refinement::quality::TriangleQuality;
use crate::application::delaunay::dim2::triangulation::triangle::{
    Triangle, TriangleId, GHOST_TRIANGLE,
};

/// An off-center is placed for this fraction of the ratio bound, so that
/// rounding does not push the triangle that it completes over the bound.
/// Triangle uses the same margin.
const OFF_CENTER_MARGIN: f64 = 0.95;

/// Two vertices are on the same shell if their distances from the apex differ
/// by less than this fraction. Shells are a factor of two apart, so the value
/// only has to exceed rounding.
const SHELL_TOLERANCE: f64 = 1e-3;

/// A triangle that needs refinement, as it was when it was queued.
#[derive(Clone, Copy, Debug)]
struct BadTriangle {
    tid: TriangleId,
    /// Tells whether the triangle still exists: flips and insertions reuse IDs.
    vertices: [PslgVertexId; 3],
    ratio: f64,
}

impl PartialEq for BadTriangle {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for BadTriangle {}

impl PartialOrd for BadTriangle {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BadTriangle {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: worst quality first.
        self.ratio.total_cmp(&other.ratio)
    }
}

/// A constrained edge to be split, as the edge from `start` to `end` of a
/// triangle.
///
/// If the triangle no longer has that edge, the entry is void. The edge then
/// has a new triangle on that side, which was examined when it was made.
#[derive(Clone, Copy, Debug)]
struct EncroachedEdge {
    tid: TriangleId,
    start: PslgVertexId,
    end: PslgVertexId,
}

/// Work left to do, and buffers that live as long as one refinement run.
#[derive(Default)]
struct Worklist {
    segments: Vec<EncroachedEdge>,
    triangles: BinaryHeap<BadTriangle>,
    star: Vec<TriangleId>,
    probe: Probe,
}

/// Ruppert's refinement algorithm operating on a CDT.
///
/// Supports both isotropic refinement (default) and anisotropic refinement via
/// an optional [`MetricTensor`] that redefines the quality metric.
///
/// # Example — Isotropic
///
/// ```rust,no_run
/// use gaia::application::delaunay::{Pslg, Cdt, RuppertRefiner};
///
/// let pslg = Pslg::new(); // populate with vertices and segments
/// let cdt = Cdt::try_from_pslg(&pslg).unwrap();
/// let mut refiner = RuppertRefiner::new(cdt);
/// refiner.set_max_ratio(1.414);
/// refiner.refine();
/// ```
///
/// # Example — Anisotropic (10:1 elongation along x)
///
/// ```rust,no_run
/// use aequitas::systems::si::quantities::Angle;
/// use gaia::application::delaunay::{Pslg, Cdt, RuppertRefiner, MetricTensor};
///
/// let pslg = Pslg::new();
/// let cdt = Cdt::try_from_pslg(&pslg).unwrap();
/// let metric = MetricTensor::anisotropic_along(Angle::from_base(0.0), 10.0);
/// let mut refiner = RuppertRefiner::new(cdt).with_metric(metric);
/// refiner.set_max_ratio(1.414);
/// refiner.refine();
/// ```
pub struct RuppertRefiner {
    cdt: Cdt,
    /// Maximum allowed radius-edge ratio (default: √2 ≈ 1.414).
    max_ratio: f64,
    /// Maximum allowed triangle area (optional constraint).
    max_area: Option<f64>,
    /// Maximum number of Steiner points to insert (safety limit).
    max_steiner: usize,
    /// Number of Steiner points inserted.
    steiner_count: usize,
    /// Optional anisotropic metric tensor.
    ///
    /// When `Some(M)`, triangle quality is measured in M-space (the Cholesky
    /// transform of M is applied to all vertices before computing the
    /// isotropic radius-edge ratio).  When `None`, standard Euclidean quality
    /// is used — identical to previous behaviour.
    metric: Option<MetricTensor>,
}

impl RuppertRefiner {
    /// Create a new refiner wrapping a CDT.
    #[must_use]
    pub fn new(cdt: Cdt) -> Self {
        Self {
            cdt,
            max_ratio: core::f64::consts::SQRT_2,
            max_area: None,
            max_steiner: 100_000,
            steiner_count: 0,
            metric: None,
        }
    }

    /// Set the anisotropic metric tensor (builder pattern).
    ///
    /// When set, triangle quality is evaluated in M-space rather than
    /// Euclidean space, allowing anisotropic refinement.
    ///
    /// Default: `None` (isotropic Euclidean — fully backward-compatible).
    #[must_use]
    pub fn with_metric(mut self, metric: MetricTensor) -> Self {
        self.metric = Some(metric);
        self
    }

    /// Set (or replace) the anisotropic metric tensor.
    pub fn set_metric(&mut self, metric: MetricTensor) {
        self.metric = Some(metric);
    }

    /// Remove the anisotropic metric, reverting to isotropic Euclidean quality.
    pub fn clear_metric(&mut self) {
        self.metric = None;
    }

    /// Set the maximum radius-edge ratio bound.
    ///
    /// Must be ≥ 1.0 (lower values demand higher quality but may not terminate
    /// for inputs with small angles).  The theoretical minimum for guaranteed
    /// termination is $\sqrt{2}$.
    pub fn set_max_ratio(&mut self, ratio: f64) {
        self.max_ratio = ratio.max(1.0);
    }

    /// Set the maximum triangle area constraint.
    pub fn set_max_area(&mut self, area: f64) {
        self.max_area = Some(area);
    }

    /// Set the maximum number of Steiner points (safety limit).
    pub fn set_max_steiner(&mut self, n: usize) {
        self.max_steiner = n;
    }

    /// Run the refinement algorithm.
    ///
    /// Boundary edges of the domain that are not segments become segments
    /// first, because refinement needs a boundary that it can split. That
    /// concerns only domains that the PSLG does not outline.
    ///
    /// Returns the number of Steiner points inserted. On return, every
    /// triangle meets the bounds, except those that
    /// [`Self::unrefined_triangles`] counts.
    pub fn refine(&mut self) -> usize {
        self.cdt.enclose();
        let mut work = Worklist::default();

        // Phase 1: split segments until none is encroached.
        for index in 0..self.cdt.triangulation().triangles_slice().len() {
            self.queue_encroached(&mut work.segments, TriangleId::from_usize(index));
        }
        self.split_encroached(&mut work, false);

        // Phase 2: insert the off-centers of bad triangles.
        for index in 0..self.cdt.triangulation().triangles_slice().len() {
            self.queue_bad(&mut work.triangles, TriangleId::from_usize(index));
        }
        self.fix_bad_triangles(&mut work);

        self.steiner_count
    }

    /// Number of triangles that exceed the ratio or area bound and could still
    /// be refined.
    ///
    /// Zero after a [`Self::refine`] that ran to completion. It is positive if
    /// refinement stopped at the limit on Steiner points, or if a triangle is
    /// so small that a vertex inside it cannot be told apart from its corners
    /// in `f64`. Triangles across a small input angle are not counted, since
    /// no refinement removes that angle.
    #[must_use]
    pub fn unrefined_triangles(&self) -> usize {
        self.cdt
            .triangulation()
            .interior_triangles()
            .filter(|(_, tri)| self.ratio_if_bad(tri).is_some())
            .count()
    }

    /// Phase 2: insert the off-center of each bad triangle, or split the
    /// segments that it encroaches on.
    fn fix_bad_triangles(&mut self, work: &mut Worklist) {
        while let Some(bad) = work.triangles.pop() {
            if self.steiner_count >= self.max_steiner {
                return;
            }
            let dt = self.cdt.triangulation();
            let tri = dt.triangle(bad.tid);
            if !tri.alive || tri.vertices != bad.vertices {
                continue;
            }
            let [a, b, c] = tri.vertices.map(|v| *dt.vertex(v));
            let Some(point) = off_center(&a, &b, &c, OFF_CENTER_MARGIN * self.max_ratio) else {
                continue;
            };
            let point = PslgVertex::from(point);

            if let Some(location) = self.cdt.probe(bad.tid, point, &mut work.probe) {
                let vid = self.cdt.insert_vertex_at(location, point);
                self.steiner_count += 1;
                self.queue_around(work, vid, true);
                continue;
            }
            let dt = self.cdt.triangulation();
            for &(tid, edge) in &work.probe.encroached {
                let (start, end) = dt.triangle(tid).edge_vertices(edge);
                work.segments.push(EncroachedEdge { tid, start, end });
            }
            // Without progress the triangle would come back for ever. That
            // happens where the coordinates leave no room for a vertex.
            if self.split_encroached(work, true) > 0 {
                work.triangles.push(bad);
            }
        }
    }

    /// Split the queued segments, and those that become encroached by it.
    ///
    /// Returns how many vertices were inserted.
    fn split_encroached(&mut self, work: &mut Worklist, queue_triangles: bool) -> usize {
        let before = self.steiner_count;
        while let Some(EncroachedEdge { tid, start, end }) = work.segments.pop() {
            if self.steiner_count >= self.max_steiner {
                work.segments.clear();
                break;
            }
            let tri = self.cdt.triangulation().triangle(tid);
            let Some(edge) = (0..3).find(|&e| tri.alive && tri.edge_vertices(e) == (start, end))
            else {
                continue;
            };
            let point = self.split_point(tid, edge);
            if let Some(vid) = self.cdt.split_constrained_edge(tid, edge, point) {
                self.steiner_count += 1;
                self.queue_around(work, vid, queue_triangles);
            }
        }
        self.steiner_count - before
    }

    /// Queue what an inserted vertex has made necessary.
    ///
    /// # Theorem — The star of the new vertex suffices
    ///
    /// **Statement**: If the queues held every encroached segment and every
    /// bad triangle before `vid` was inserted, they do so again after its star
    /// has been examined.
    ///
    /// **Proof**: Insertion and the flips that follow it write only triangles
    /// incident on `vid`; the others are untouched. An encroached segment has
    /// an encroaching vertex opposite it in one of its triangles (see
    /// [`encroachment`](super::encroachment)), and so is found from the
    /// triangle on that side when that triangle is made. ∎
    fn queue_around(&self, work: &mut Worklist, vid: PslgVertexId, queue_triangles: bool) {
        let mut star = std::mem::take(&mut work.star);
        self.cdt.triangulation().collect_star(vid, &mut star);
        for &tid in &star {
            self.queue_encroached(&mut work.segments, tid);
            if queue_triangles {
                self.queue_bad(&mut work.triangles, tid);
            }
        }
        work.star = star;
    }

    /// Queue the constrained edges of a triangle whose opposite vertex
    /// encroaches on them.
    fn queue_encroached(&self, segments: &mut Vec<EncroachedEdge>, tid: TriangleId) {
        let dt = self.cdt.triangulation();
        let tri = dt.triangle(tid);
        for edge in (0..3).filter(|&edge| tri.alive && tri.constrained[edge]) {
            let (start, end) = tri.edge_vertices(edge);
            let apex = dt.vertex(tri.vertices[edge]).to_point2();
            if self.cdt.encroaches(start, end, &apex) {
                segments.push(EncroachedEdge { tid, start, end });
            }
        }
    }

    /// Queue a triangle that exceeds a bound.
    fn queue_bad(&self, triangles: &mut BinaryHeap<BadTriangle>, tid: TriangleId) {
        let tri = self.cdt.triangulation().triangle(tid);
        if !tri.alive {
            return;
        }
        if let Some(ratio) = self.ratio_if_bad(tri) {
            triangles.push(BadTriangle {
                tid,
                vertices: tri.vertices,
                ratio,
            });
        }
    }

    /// The radius-edge ratio of a triangle that needs refinement.
    fn ratio_if_bad(&self, tri: &Triangle) -> Option<f64> {
        let q = self.triangle_quality(tri);
        let bad =
            self.exceeds_area(&q) || (!q.is_good(self.max_ratio) && !self.spans_input_angle(tri));
        bad.then_some(q.radius_edge_ratio)
    }

    /// Whether the shortest edge of `tri` joins two vertices on the same shell
    /// around an apex where two segments meet at less than 60°.
    fn spans_input_angle(&self, tri: &Triangle) -> bool {
        let dt = self.cdt.triangulation();
        let length_sq = |a: PslgVertexId, b: PslgVertexId| dt.vertex(a).dist_sq(dt.vertex(b));
        let (p, q) = (0..3)
            .map(|edge| tri.edge_vertices(edge))
            .min_by(|&(a, b), &(c, d)| length_sq(a, b).total_cmp(&length_sq(c, d)))
            .expect("a triangle has three edges");
        let (Some(first), Some(second)) =
            (self.cdt.segment_through(p), self.cdt.segment_through(q))
        else {
            return false;
        };
        if first == second {
            return false;
        }
        let apex = if first.0 == second.0 || first.0 == second.1 {
            first.0
        } else if first.1 == second.0 || first.1 == second.1 {
            first.1
        } else {
            return false;
        };
        // A chord shorter than the radius subtends less than 60°.
        let (radius_p, radius_q) = (length_sq(apex, p), length_sq(apex, q));
        (radius_p - radius_q).abs() <= 2.0 * SHELL_TOLERANCE * radius_p
            && length_sq(p, q) < radius_p.min(radius_q)
    }

    /// Where to split the constrained edge `edge` of `tid`.
    ///
    /// At the midpoint, unless an endpoint is the apex of a small angle. Then
    /// at the power of two that comes closest to halving the edge, measured
    /// from that endpoint: the parts are between one and two thirds of it.
    fn split_point(&self, tid: TriangleId, edge: usize) -> PslgVertex {
        let dt = self.cdt.triangulation();
        let (a, b) = dt.triangle(tid).edge_vertices(edge);
        let (from, to) = if self.is_small_angle_apex(tid, edge, a) {
            (dt.vertex(a), dt.vertex(b))
        } else if self.is_small_angle_apex(tid, edge, b) {
            (dt.vertex(b), dt.vertex(a))
        } else {
            return dt.vertex(a).midpoint(dt.vertex(b));
        };
        let length = from.dist(to);
        let shell = (length / 1.5).log2().floor().exp2();
        let t = shell / length;
        PslgVertex::new(from.x + t * (to.x - from.x), from.y + t * (to.y - from.y))
    }

    /// Whether the constrained edge `edge` of `tid` makes an angle below 60°
    /// with the next segment on either side at its endpoint `apex`.
    ///
    /// Turns away from the edge until it meets a constrained edge or has
    /// covered 60°. The wedge between the segments has to be part of the
    /// domain, since segments on both sides of a notch do not interact.
    fn is_small_angle_apex(&self, tid: TriangleId, edge: usize, apex: PslgVertexId) -> bool {
        // Only an input vertex can join segments of different directions.
        if self.cdt.segment_through(apex).is_some() {
            return false;
        }
        let dt = self.cdt.triangulation();
        let origin = *dt.vertex(apex);
        let direction = |v: PslgVertexId| {
            let v = dt.vertex(v);
            (v.x - origin.x, v.y - origin.y)
        };
        let (a, b) = dt.triangle(tid).edge_vertices(edge);
        let along = direction(if a == apex { b } else { a });
        let within_60_degrees = |v: PslgVertexId| {
            let d = direction(v);
            let lengths = along.0.hypot(along.1) * d.0.hypot(d.1);
            2.0 * (along.0 * d.0 + along.1 * d.1) > lengths
        };

        [tid, dt.triangle(tid).adj[edge]]
            .into_iter()
            .filter(|&side| side != GHOST_TRIANGLE)
            .any(|side| {
                let (mut current, mut entry) = if side == tid {
                    (tid, edge)
                } else {
                    let back = dt.triangle(side).shared_edge(tid);
                    (side, back.expect("adjacency broken"))
                };
                loop {
                    let tri = dt.triangle(current);
                    if !within_60_degrees(tri.vertices[entry]) {
                        return false;
                    }
                    // The other edge at the apex, opposite the vertex that the
                    // entry edge has besides it.
                    let exit = (0..3)
                        .find(|&e| e != entry && tri.vertices[e] != apex)
                        .expect("a triangle has two edges at each vertex");
                    if tri.constrained[exit] {
                        return true;
                    }
                    let next = tri.adj[exit];
                    entry = dt
                        .triangle(next)
                        .shared_edge(current)
                        .expect("adjacency broken");
                    current = next;
                }
            })
    }

    /// Compute triangle quality, using the anisotropic metric when set.
    ///
    /// ## Metric-Weighted Quality
    ///
    /// When a metric is set, the transpose of its lower Cholesky factor
    /// maps the vertices into Euclidean coordinates with the metric edge
    /// lengths. Measure circumradius, shortest edge, and area there.
    fn triangle_quality(&self, tri: &Triangle) -> TriangleQuality {
        let dt = self.cdt.triangulation();
        let a = dt.vertex(tri.vertices[0]);
        let b = dt.vertex(tri.vertices[1]);
        let c = dt.vertex(tri.vertices[2]);

        if let Some(ref m) = self.metric {
            // Transform vertices by Cholesky(M) and compute isotropic quality.
            if let Some(l) = m.cholesky() {
                use crate::application::delaunay::dim2::pslg::vertex::PslgVertex;
                let (ax2, ay2) = MetricTensor::apply_cholesky(&l, a.x, a.y);
                let (bx2, by2) = MetricTensor::apply_cholesky(&l, b.x, b.y);
                let (cx2, cy2) = MetricTensor::apply_cholesky(&l, c.x, c.y);
                let a2 = PslgVertex::new(ax2, ay2);
                let b2 = PslgVertex::new(bx2, by2);
                let c2 = PslgVertex::new(cx2, cy2);
                return TriangleQuality::compute(&a2, &b2, &c2);
            }
            // Metric is not PD (degenerate) — fall through to Euclidean.
        }

        TriangleQuality::compute(a, b, c)
    }

    /// Check if triangle area exceeds the maximum.
    fn exceeds_area(&self, q: &TriangleQuality) -> bool {
        self.max_area.is_some_and(|max| q.area > max)
    }

    // ── Public accessors ──────────────────────────────────────────────────

    /// Access the CDT.
    #[must_use]
    pub fn cdt(&self) -> &Cdt {
        &self.cdt
    }

    /// Consume the refiner and return the CDT.
    #[must_use]
    pub fn into_cdt(self) -> Cdt {
        self.cdt
    }

    /// Number of Steiner points inserted.
    #[must_use]
    pub fn steiner_count(&self) -> usize {
        self.steiner_count
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::delaunay::dim2::constraint::enforce::Cdt;
    use crate::application::delaunay::dim2::pslg::graph::Pslg;
    use crate::application::delaunay::dim2::refinement::metric::MetricTensor;
    use aequitas::systems::si::quantities::Angle;

    /// Build a square PSLG (0,0)-(1,0)-(1,1)-(0,1) with constrained boundary.
    fn square_cdt() -> Cdt {
        let mut p = Pslg::new();
        let v0 = p.add_vertex(0.0, 0.0);
        let v1 = p.add_vertex(1.0, 0.0);
        let v2 = p.add_vertex(1.0, 1.0);
        let v3 = p.add_vertex(0.0, 1.0);
        p.add_segment(v0, v1);
        p.add_segment(v1, v2);
        p.add_segment(v2, v3);
        p.add_segment(v3, v0);
        Cdt::from_pslg(&p)
    }

    /// Isotropic refiner terminates and produces ≥ 2 interior triangles.
    #[test]
    fn isotropic_refiner_terminates() {
        let cdt = square_cdt();
        let mut refiner = RuppertRefiner::new(cdt);
        refiner.set_max_ratio(1.5);
        let n = refiner.refine();
        assert!(n <= 100_000, "Steiner count should be bounded");
        assert!(
            refiner.cdt().triangulation().interior_triangles().count() >= 2,
            "should have interior triangles"
        );
    }

    /// Identity metric gives same result as no metric (backward compat).
    #[test]
    fn identity_metric_matches_no_metric() {
        let cdt_a = square_cdt();
        let cdt_b = square_cdt();

        let mut r_iso = RuppertRefiner::new(cdt_a);
        r_iso.set_max_ratio(1.5);
        r_iso.set_max_steiner(50);
        r_iso.refine();

        let mut r_id = RuppertRefiner::new(cdt_b).with_metric(MetricTensor::identity());
        r_id.set_max_ratio(1.5);
        r_id.set_max_steiner(50);
        r_id.refine();

        // Both should produce the same number of interior triangles
        // (identity metric ≡ Euclidean quality).
        assert_eq!(
            r_iso.cdt().triangulation().interior_triangles().count(),
            r_id.cdt().triangulation().interior_triangles().count(),
            "identity metric should give same result as no metric"
        );
    }

    /// Anisotropic metric terminates within the safety limit.
    ///
    /// A 2:1 anisotropic metric on the unit square is used (rather than 10:1)
    /// because very high aspect ratios cause O(α²) insertions on a square domain
    /// where all edges are comparable in Euclidean space.  The test checks that
    /// the refiner honours `max_steiner` and produces a valid CDT.
    #[test]
    fn anisotropic_refiner_terminates() {
        let cdt = square_cdt();
        // 2:1 anisotropy along x: triangles may be 2× longer in x than in y.
        let metric = MetricTensor::anisotropic_along(Angle::from_base(0.0), 2.0);
        let mut refiner = RuppertRefiner::new(cdt).with_metric(metric);
        refiner.set_max_ratio(1.5);
        refiner.set_max_steiner(2_000); // explicit safety cap for test
        let n = refiner.refine();
        assert!(
            n <= 2_000,
            "anisotropic refiner Steiner count should be bounded: {n}"
        );
        assert!(
            refiner.cdt().triangulation().interior_triangles().count() >= 2,
            "CDT must contain triangles after anisotropic refinement"
        );
    }

    #[test]
    fn anisotropic_quality_accepts_triangle_stretched_along_heading() {
        let mut p = Pslg::new();
        let a = p.add_vertex(0.0, 0.0);
        let b = p.add_vertex(3.2, 2.4);
        let c = p.add_vertex(-0.6, 0.8);
        p.add_segment(a, b);
        p.add_segment(b, c);
        p.add_segment(c, a);
        let metric = MetricTensor::anisotropic_along(Angle::from_base(3.0_f64.atan2(4.0)), 4.0);
        let refiner = RuppertRefiner::new(Cdt::from_pslg(&p)).with_metric(metric);
        let (_, triangle) = refiner
            .cdt()
            .triangulation()
            .interior_triangles()
            .next()
            .unwrap();
        let quality = refiner.triangle_quality(triangle);
        // Metric leg lengths are one. The hypotenuse is sqrt(2).
        assert!(
            (quality.radius_edge_ratio - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12,
            "radius/shortest edge: {}",
            quality.radius_edge_ratio
        );
    }

    /// `set_metric` / `clear_metric` mutate metric field correctly.
    #[test]
    fn set_and_clear_metric() {
        let mut refiner = RuppertRefiner::new(square_cdt());
        assert!(refiner.metric.is_none());
        let metric = MetricTensor::anisotropic_along(Angle::from_base(0.5), 5.0);
        refiner.set_metric(metric);
        assert_eq!(refiner.metric, Some(metric));
        refiner.clear_metric();
        assert!(refiner.metric.is_none());
    }

    /// `with_metric` builder sets metric; final CDT is valid (≥ 1 alive triangle).
    ///
    /// Uses a moderate 3:1 anisotropy to keep Steiner point count manageable.
    #[test]
    fn with_metric_builder_produces_valid_cdt() {
        let cdt = square_cdt();
        let mut refiner = RuppertRefiner::new(cdt)
            .with_metric(MetricTensor::anisotropic_along(Angle::from_base(0.0), 3.0));
        refiner.set_max_steiner(2_000);
        refiner.refine();
        let tri_count = refiner.cdt().triangulation().interior_triangles().count();
        assert!(
            tri_count >= 1,
            "CDT must contain triangles after anisotropic refinement"
        );
    }

    #[test]
    fn bad_triangle_ordering_is_total() {
        let bad = |tid, ratio| BadTriangle {
            tid: TriangleId::new(tid),
            vertices: [0, 1, 2].map(PslgVertexId::new),
            ratio,
        };
        let (nan_a, nan_b) = (bad(0, f64::NAN), bad(1, f64::NAN));
        assert_eq!(nan_a.cmp(&nan_b), Ordering::Equal);
        assert_eq!(nan_a, nan_b);

        let (negative_zero, positive_zero) = (bad(2, -0.0), bad(3, 0.0));
        assert_eq!(negative_zero.cmp(&positive_zero), Ordering::Less);
        assert_ne!(negative_zero, positive_zero);
    }
}
