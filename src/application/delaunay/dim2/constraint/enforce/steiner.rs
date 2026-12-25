//! Inserting vertices into a CDT without losing a segment.

use super::Cdt;
use crate::application::delaunay::core::canonical_edge;
use crate::application::delaunay::dim2::pslg::vertex::{PslgVertex, PslgVertexId};
use crate::application::delaunay::dim2::triangulation::locate::Location;
use crate::application::delaunay::dim2::triangulation::triangle::{TriangleId, GHOST_TRIANGLE};
use crate::domain::core::scalar::Real;
use crate::domain::geometry::predicates::{in_diametral_circle, incircle, orient_2d, Orientation};
use leto::geometry::Point2;

/// Result and buffers of [`Cdt::probe`], kept from one point to the next.
#[derive(Default)]
pub(crate) struct Probe {
    /// The constrained edges that the point sees from inside their diametral
    /// circles, each as a triangle and an edge index.
    pub(crate) encroached: Vec<(TriangleId, usize)>,
    /// Triangles in conflict with the point and the edge each was entered by.
    region: Vec<(TriangleId, usize)>,
}

impl Cdt {
    /// Find where `p` would go, starting from triangle `start`, and which
    /// constrained edges it would encroach on.
    ///
    /// Returns the location if `p` can be inserted there. Otherwise
    /// `probe.encroached` lists the constrained edges in the way. If the walk
    /// to `p` is blocked by one, that is the only one listed, and none is if
    /// `p` coincides with a vertex.
    ///
    /// # Theorem — The conflict region holds every encroached segment
    ///
    /// **Statement**: In a CDT where no vertex encroaches on a segment, let
    /// `p` see a segment `s` from inside its diametral circle. Then the
    /// triangle at `s` on the side of `p` has `p` in its circumcircle.
    ///
    /// **Proof**: The apex `c` of that triangle is not inside the diametral
    /// circle, so on the side of `c` its circumcircle contains the diametral
    /// disk. ∎
    ///
    /// The triangles in conflict with `p` form a connected region around it,
    /// so only that region is searched, instead of all segments.
    ///
    /// # Theorem — A blocked walk names an encroached segment
    ///
    /// **Statement**: Let `p` lie inside the circumcircle of `start`. If the
    /// walk stops at a constrained edge `s`, then `p` or the apex behind `s`
    /// lies in its diametral circle.
    ///
    /// **Proof**: Crossing an unconstrained edge towards `p` lowers the power
    /// of `p` with respect to the circumcircle, because the edge is locally
    /// Delaunay. So `p` is inside the circumcircle of the last triangle, in
    /// the part cut off by `s`. If the apex is outside the diametral circle,
    /// that part lies within it. ∎
    pub(crate) fn probe(
        &self,
        start: TriangleId,
        p: PslgVertex,
        Probe { encroached, region }: &mut Probe,
    ) -> Option<Location> {
        encroached.clear();
        region.clear();
        let point = p.to_point2();
        let location = self.walk(start, &point, encroached)?;
        match location {
            Location::OnVertex(..) => return None,
            Location::Inside(tid) => region.push((tid, 3)),
            Location::OnEdge(tid, edge) => {
                let tri = self.dt.triangle(tid);
                if tri.constrained[edge] {
                    encroached.push((tid, edge));
                    return None;
                }
                let nbr = tri.adj[edge];
                let back = self
                    .dt
                    .triangle(nbr)
                    .shared_edge(tid)
                    .expect("adjacency broken");
                region.extend([(tid, edge), (nbr, back)]);
            }
        }
        // The region is a disk with all its vertices on the rim, so no triangle
        // is reached twice. The budget covers meshes that smoothing has made
        // non-Delaunay, where that does not hold.
        let mut budget = self.dt.triangles_slice().len();
        while let Some((tid, entry)) = region.pop() {
            budget = budget.checked_sub(1)?;
            let tri = self.dt.triangle(tid);
            for edge in (0..3).filter(|&edge| edge != entry) {
                if tri.constrained[edge] {
                    let (a, b) = tri.edge_vertices(edge);
                    if self.encroaches(a, b, &point) {
                        encroached.push((tid, edge));
                    }
                    continue;
                }
                let nbr = tri.adj[edge];
                let nbr_tri = self.dt.triangle(nbr);
                let [a, b, c] = nbr_tri.vertices.map(|v| self.dt.vertex(v).to_point2());
                if incircle(&a, &b, &c, &point) == Orientation::Positive {
                    let back = nbr_tri.shared_edge(tid).expect("adjacency broken");
                    region.push((nbr, back));
                }
            }
        }
        encroached.is_empty().then_some(location)
    }

    /// Walk towards `p` without crossing a constrained edge.
    fn walk(
        &self,
        mut tid: TriangleId,
        p: &Point2<Real>,
        encroached: &mut Vec<(TriangleId, usize)>,
    ) -> Option<Location> {
        // The power of `p` falls with every step (see `probe`), so the walk
        // ends. The bound covers meshes that smoothing has made non-Delaunay.
        for _ in 0..self.dt.triangles_slice().len() {
            let tri = self.dt.triangle(tid);
            let corners = tri.vertices.map(|v| self.dt.vertex(v).to_point2());
            let sides: [Orientation; 3] = std::array::from_fn(|edge| {
                orient_2d(&corners[(edge + 1) % 3], &corners[(edge + 2) % 3], p)
            });
            let beyond = |edge: &usize| sides[*edge] == Orientation::Negative;
            if let Some(edge) = (0..3).filter(beyond).find(|&edge| !tri.constrained[edge]) {
                tid = tri.adj[edge];
                debug_assert_ne!(tid, GHOST_TRIANGLE, "segments bound the domain");
                continue;
            }
            if let Some(edge) = (0..3).find(beyond) {
                encroached.push((tid, edge));
                return None;
            }
            let on = |edge: usize| sides[edge] == Orientation::Degenerate;
            return Some(match (on(0), on(1), on(2)) {
                (false, false, false) => Location::Inside(tid),
                (true, false, false) => Location::OnEdge(tid, 0),
                (false, true, false) => Location::OnEdge(tid, 1),
                (false, false, true) => Location::OnEdge(tid, 2),
                (false, true, true) => Location::OnVertex(tid, 0),
                (true, false, true) => Location::OnVertex(tid, 1),
                (true, true, _) => Location::OnVertex(tid, 2),
            });
        }
        None
    }

    /// Insert `p` at a location that [`Self::probe`] returned for it.
    pub(crate) fn insert_vertex_at(&mut self, location: Location, p: PslgVertex) -> PslgVertexId {
        let vid = self.dt.add_vertex(p);
        match location {
            Location::Inside(tid) => self.dt.insert_in_triangle(vid, tid),
            Location::OnEdge(tid, edge) => self.dt.insert_on_edge(vid, tid, edge),
            Location::OnVertex(..) => unreachable!("probe returns no occupied location"),
        }
        vid
    }

    /// Split the constrained edge `edge` of `tid` at `p`.
    ///
    /// Both halves take over its place: they are constrained, belong to the
    /// same input segment and replace it in [`Self::constrained_edges`].
    ///
    /// `p` is meant to be on the edge and may miss it by rounding. Returns
    /// `None` and changes nothing if that error would turn one of the
    /// triangles at the edge over, which means that the edge is too short to
    /// be split at this precision.
    pub(crate) fn split_constrained_edge(
        &mut self,
        tid: TriangleId,
        edge: usize,
        p: PslgVertex,
    ) -> Option<PslgVertexId> {
        let tri = self.dt.triangle(tid);
        debug_assert!(tri.constrained[edge]);
        let (a, b) = tri.edge_vertices(edge);
        let nbr = tri.adj[edge];
        let mut apexes = [Some(tri.vertices[edge]), None];
        if nbr != GHOST_TRIANGLE {
            let nbr = self.dt.triangle(nbr);
            apexes[1] = Some(nbr.vertices[nbr.shared_edge(tid).expect("adjacency broken")]);
        }
        let point = p.to_point2();
        let [pa, pb] = [a, b].map(|v| self.dt.vertex(v).to_point2());
        for ((from, to), apex) in [(&pa, &pb), (&pb, &pa)].into_iter().zip(apexes) {
            let Some(apex) = apex else { continue };
            let apex = self.dt.vertex(apex).to_point2();
            if orient_2d(from, &point, &apex) != Orientation::Positive
                || orient_2d(&point, to, &apex) != Orientation::Positive
            {
                return None;
            }
        }

        let segment = self.segment_containing(a, b);
        let vid = self.dt.add_vertex(p);
        self.dt.insert_on_edge(vid, tid, edge);
        self.set_segment_through(vid, segment);
        self.constrained_edges.remove(&canonical_edge(a, b));
        self.constrained_edges.insert(canonical_edge(a, vid));
        self.constrained_edges.insert(canonical_edge(vid, b));
        Some(vid)
    }

    /// Whether `p` lies strictly inside the diametral circle of `(a, b)`.
    #[inline]
    pub(crate) fn encroaches(&self, a: PslgVertexId, b: PslgVertexId, p: &Point2<Real>) -> bool {
        let [a, b] = [a, b].map(|v| self.dt.vertex(v).to_point2());
        in_diametral_circle(&a, &b, p) == Orientation::Positive
    }
}
