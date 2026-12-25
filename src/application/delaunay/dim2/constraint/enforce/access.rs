//! `Cdt` accessors and the bookkeeping that ties edges to input segments.

use super::Cdt;
use crate::application::delaunay::core::canonical_edge;
use crate::application::delaunay::dim2::pslg::vertex::PslgVertexId;
use crate::application::delaunay::dim2::triangulation::bowyer_watson::DelaunayTriangulation;
use hashbrown::HashSet;

impl Cdt {
    // ── Public API ──────────────────────────────────────────────────

    /// Access the underlying triangulation.
    #[must_use]
    pub fn triangulation(&self) -> &DelaunayTriangulation {
        &self.dt
    }

    /// Consume the CDT, returning the underlying triangulation.
    #[must_use]
    pub fn into_triangulation(self) -> DelaunayTriangulation {
        self.dt
    }

    /// Mutable access to the underlying triangulation.
    pub(crate) fn triangulation_mut(&mut self) -> &mut DelaunayTriangulation {
        &mut self.dt
    }

    /// Check if `(a, b)` is a constrained edge of the mesh.
    ///
    /// A segment with vertices strictly inside it is present as the edges
    /// between them, and not as one edge from end to end. Use
    /// [`Self::segment_of`] to tell which segment an edge belongs to.
    #[must_use]
    pub fn is_constrained(&self, a: PslgVertexId, b: PslgVertexId) -> bool {
        self.constrained_edges.contains(&canonical_edge(a, b))
    }

    /// The set of all constrained edges.
    ///
    /// Each of them is an edge of at least one triangle of the mesh, and is
    /// marked in [`Triangle::constrained`] there.
    ///
    /// [`Triangle::constrained`]: crate::application::delaunay::dim2::triangulation::triangle::Triangle::constrained
    #[must_use]
    pub fn constrained_edges(&self) -> &HashSet<(PslgVertexId, PslgVertexId)> {
        &self.constrained_edges
    }

    /// The input segment that the constrained edge `(a, b)` is part of, as its
    /// two endpoints in ascending order, or `None` if the edge is not
    /// constrained.
    ///
    /// Refinement splits segments. This identifies a boundary edge of the
    /// refined mesh with the segment of the PSLG it came from.
    #[must_use]
    pub fn segment_of(
        &self,
        a: PslgVertexId,
        b: PslgVertexId,
    ) -> Option<(PslgVertexId, PslgVertexId)> {
        self.is_constrained(a, b)
            .then(|| self.segment_containing(a, b))
    }

    // ── Segment bookkeeping ─────────────────────────────────────────

    /// The segment that contains `v` strictly inside it.
    #[inline]
    pub(crate) fn segment_through(&self, v: PslgVertexId) -> Option<(PslgVertexId, PslgVertexId)> {
        self.segment_through.get(v.idx()).copied().flatten()
    }

    /// Record that `v` lies strictly inside `segment`.
    pub(super) fn set_segment_through(
        &mut self,
        v: PslgVertexId,
        segment: (PslgVertexId, PslgVertexId),
    ) {
        if self.segment_through.len() <= v.idx() {
            self.segment_through.resize(v.idx() + 1, None);
        }
        self.segment_through[v.idx()] = Some(segment);
    }

    /// The segment that the constrained edge `(a, b)` is part of.
    ///
    /// An edge that is not a whole segment has at least one endpoint inside
    /// the segment, and a vertex is inside one segment at most.
    pub(super) fn segment_containing(
        &self,
        a: PslgVertexId,
        b: PslgVertexId,
    ) -> (PslgVertexId, PslgVertexId) {
        self.segment_through(a)
            .or_else(|| self.segment_through(b))
            .unwrap_or_else(|| canonical_edge(a, b))
    }
}
