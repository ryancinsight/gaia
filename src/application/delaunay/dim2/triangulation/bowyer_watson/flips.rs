//! Lawson edge-flip restoration of the Delaunay property after insertion.

use super::DelaunayTriangulation;
use crate::application::delaunay::dim2::triangulation::triangle::GHOST_TRIANGLE;

impl DelaunayTriangulation {
    /// Flip the edges queued by a vertex insertion until every edge around the
    /// new vertex is constrained or locally Delaunay.
    ///
    /// Each entry of `flip_stack` is `(triangle, edge)`, where the edge lies
    /// opposite the new vertex.
    ///
    /// # Theorem — Two pushes per flip suffice
    ///
    /// **Statement**: If the triangulation was constrained Delaunay before the
    /// insertion, only edges opposite the new vertex `p` can violate the
    /// empty-circle property, and it is enough to test each of them once.
    ///
    /// **Proof sketch** (Lawson 1977; Guibas & Stolfi 1985): an edge between
    /// two old triangles keeps both of them, so it stays locally Delaunay. A
    /// flip removes an edge opposite `p` and connects `p` to the vertex behind
    /// it. The new edge is Delaunay, because shrinking the circumcircle that
    /// contained `p` gives an empty circle through both endpoints. The flip
    /// exposes two edges of the removed triangle, which are now opposite `p`
    /// and are the two pushed here. Every flip raises the degree of `p`, so
    /// the sequence ends. ∎
    pub(super) fn legalize_new_vertex(&mut self) {
        while let Some((tid, edge)) = self.flip_stack.pop() {
            let tri = &self.triangles[tid.idx()];
            let nbr = tri.adj[edge];
            if nbr == GHOST_TRIANGLE {
                continue;
            }
            let nbr_tri = &self.triangles[nbr.idx()];
            let nbr_edge = nbr_tri.shared_edge(tid).expect("adjacency broken");
            debug_assert_eq!(
                tri.constrained[edge], nbr_tri.constrained[nbr_edge],
                "both triangles at an edge agree on whether it is constrained",
            );
            if tri.constrained[edge] {
                continue;
            }
            if !self.in_circumcircle(tri.vertices, nbr_tri.vertices[nbr_edge]) {
                continue;
            }

            let nbr = self.flip_shared_edge(tid, edge);
            self.flip_stack.push((tid, 0));
            self.flip_stack.push((nbr, 1));
        }
    }
}
