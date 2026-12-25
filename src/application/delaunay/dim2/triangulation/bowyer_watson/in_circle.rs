//! The empty-circle test every edge decision goes through.

use super::DelaunayTriangulation;
use crate::application::delaunay::dim2::pslg::vertex::PslgVertexId;
use crate::domain::geometry::predicates::{incircle, orient_2d, Orientation};

impl DelaunayTriangulation {
    /// Whether `v` is one of the three super-triangle vertices.
    #[inline]
    pub(crate) fn is_super_vertex(&self, v: PslgVertexId) -> bool {
        v.raw().wrapping_sub(self.super_verts[0].raw()) < 3
    }

    /// Whether `d` lies strictly inside the circumcircle of the
    /// counter-clockwise triangle `[a, b, c]`.
    ///
    /// # Super vertices are infinitely high
    ///
    /// The in-circle determinant is the lifted orientation of the points on
    /// the paraboloid `h = x² + y²`: `d` conflicts with `abc` when its lifted
    /// point lies below the plane through the other three. Super vertices are
    /// not input. They are raised by `H₀ ≫ H₁ ≫ H₂ ≫ 1` above the paraboloid,
    /// so the lower hull of the real points, which is their Delaunay
    /// triangulation, never sees them and every convex hull triangle survives
    /// whatever its circumradius. Their finite positions only close the
    /// triangulation outside the hull.
    ///
    /// The determinant is linear in each height, and the coefficient of a
    /// height is the orientation of the other three vertices:
    ///
    /// ```text
    /// D = h_a·orient(b,c,d) + h_b·orient(c,a,d) + h_c·orient(a,b,d) − h_d·orient(a,b,c)
    /// ```
    ///
    /// The sign is that of the first nonzero coefficient, highest super vertex
    /// first, and that of the plain determinant when all of them vanish. Each
    /// is evaluated exactly.
    #[inline]
    pub(crate) fn in_circumcircle(&self, triangle: [PslgVertexId; 3], d: PslgVertexId) -> bool {
        let [a, b, c] = triangle;
        if triangle.iter().any(|&v| self.is_super_vertex(v)) || self.is_super_vertex(d) {
            for sv in self.super_verts {
                let coefficient = if sv == a {
                    self.orientation(b, c, d)
                } else if sv == b {
                    self.orientation(c, a, d)
                } else if sv == c {
                    self.orientation(a, b, d)
                } else if sv == d {
                    Orientation::Negative
                } else {
                    continue;
                };
                if coefficient != Orientation::Degenerate {
                    return coefficient == Orientation::Positive;
                }
            }
        }
        let [pa, pb, pc, pd] = [a, b, c, d].map(|v| self.vertices[v.idx()].to_point2());
        incircle(&pa, &pb, &pc, &pd) == Orientation::Positive
    }

    /// Exact orientation of three vertices.
    #[inline]
    pub(crate) fn orientation(
        &self,
        a: PslgVertexId,
        b: PslgVertexId,
        c: PslgVertexId,
    ) -> Orientation {
        let [a, b, c] = [a, b, c].map(|v| self.vertices[v.idx()].to_point2());
        orient_2d(&a, &b, &c)
    }
}
