//! Removing the triangles outside the domain.

use super::DelaunayTriangulation;
use crate::application::delaunay::dim2::triangulation::triangle::{TriangleId, GHOST_TRIANGLE};

impl DelaunayTriangulation {
    /// Remove every triangle whose entry in `removed` is set.
    ///
    /// Edges between a kept and a removed triangle become boundary edges with
    /// a [`GHOST_TRIANGLE`] neighbour, and every vertex hint names a kept
    /// triangle, or none if the vertex has none left.
    ///
    /// Removed regions that meet at a vertex split its triangles into several
    /// fans. Each fan has one boundary edge that starts at the vertex, so the
    /// vertices with more than one are recorded in `split_stars`.
    ///
    /// `O(T + V)`.
    pub(crate) fn remove_triangles(&mut self, removed: &[bool]) {
        debug_assert_eq!(removed.len(), self.triangles.len());
        self.vert_to_tri.fill(GHOST_TRIANGLE);
        self.last_triangle = GHOST_TRIANGLE;
        self.split_stars.clear();
        let mut starts_boundary = vec![false; self.vertices.len()];

        for (index, &gone) in removed.iter().enumerate() {
            let tri = &mut self.triangles[index];
            if gone {
                tri.alive = false;
            }
            if !tri.alive {
                continue;
            }
            let tid = TriangleId::from_usize(index);
            self.last_triangle = tid;
            for edge in 0..3 {
                self.vert_to_tri[tri.vertices[edge].idx()] = tid;
                let nbr = tri.adj[edge];
                if nbr != GHOST_TRIANGLE && removed[nbr.idx()] {
                    tri.adj[edge] = GHOST_TRIANGLE;
                }
                if tri.adj[edge] == GHOST_TRIANGLE {
                    let (start, _) = tri.edge_vertices(edge);
                    if std::mem::replace(&mut starts_boundary[start.idx()], true) {
                        self.split_stars.insert(start);
                    }
                }
            }
        }
    }
}
