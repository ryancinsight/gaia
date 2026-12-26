//! Outward orientation repair.

use super::IndexedMesh;
use crate::domain::core::scalar::Scalar;
use crate::domain::mesh::shells::{face_windings, FaceWinding};

impl<T: Scalar> IndexedMesh<T> {
    /// Wind every face so that its normal points out of the solid.
    ///
    /// Faces joined across an edge of exactly two faces form a shell, and each
    /// shell is oriented on its own:
    ///
    /// - A closed shell gets the winding that gives it positive volume, so its
    ///   normals point away from the region it bounds. Separate bodies do not
    ///   influence each other, nor do bodies that touch. Where a solid touches
    ///   itself along edges, the sheets between them are taken together.
    /// - A shell inside an odd number of others is the wall of a cavity.
    ///   Its normals point *into* the cavity, which is out of the solid. A
    ///   shell at even depth, such as a body inside a cavity, is oriented like
    ///   an outermost one. [`signed_volume`](Self::signed_volume) is then the
    ///   volume of the material, `V_outer − V_cavity + V_core − …`.
    /// - A shell with a boundary is wound to face away from the mean of its
    ///   corners. This is out for a solid with a hole or crack in it. It
    ///   encloses the shells from which it covers more than three quarters of
    ///   the directions.
    /// - A shell that has no inside at the precision of its coordinates, such
    ///   as a flat sheet, is made consistent with the majority of its faces.
    ///
    /// Faces that name a vertex twice are left as they are.
    ///
    /// # Bodies in contact
    ///
    /// Bodies that rest on each other cross by the rounding of their
    /// coordinates, and a round pin cuts into the wall of a hole that has fewer
    /// sides. That does not make one a cavity in the other, provided that
    ///
    /// - it cuts in by less than 1/8 of its width, the second largest extent.
    ///   This holds for pins in holes of the same radius with five or more
    ///   sides;
    /// - somewhere it is at least twice as far clear of the other body as it
    ///   cuts in. This is looked for at up to 172 points, in the middle of its
    ///   sides and spread over its area whatever the order of its faces. If all
    ///   that is clear is less than 2% of the area, it can be missed, as for a
    ///   ball in a socket that is almost closed.
    ///
    /// If a shell is neither clear of the other nor clearly inside it, they are
    /// taken to lie on each other, as a plug does on the wall of the cavity that
    /// it fills. Such shells are not nested, and stay as they are if they face
    /// opposite ways. Nothing tells of a plug and a cavity that are both
    /// inverted that they are. Deeper crossings bound no solid; the shells are
    /// oriented each on its own, but whether one counts as nested in the other
    /// is unspecified.
    ///
    /// A mesh that is already oriented this way keeps every winding. Only the
    /// order of the corners within a face changes, so topology and positions
    /// are preserved. Vertex normals are recomputed to match, as by
    /// [`recompute_normals`](Self::recompute_normals).
    ///
    /// # Complexity
    ///
    /// For `F` faces in `n` shells, finding, measuring and flipping the shells
    /// takes `O(F)` time for a bounded number of faces at each vertex, and
    /// finding shells whose boxes are nested usually `O(n log n)`. Each such
    /// pair is then compared at a few points, up to the smallest shell that
    /// encloses the inner one. A comparison looks at the faces around the point
    /// and along a ray from it, and for an outer shell with a hole also at the
    /// boundary of that.
    ///
    /// The worst case is `O(n F + F log F)`. It takes shells whose boxes are
    /// nested, both along the coordinate axes and along those of the outer
    /// shell, while they are not, such as many curved fibres side by side: then
    /// all pairs of shells are compared. Memory is `O(F)` in any case.
    ///
    /// # Example
    ///
    /// ```
    /// use gaia::domain::geometry::primitives::{Cube, PrimitiveMesh};
    ///
    /// let mut mesh = Cube::unit().build().expect("unit cube builds");
    /// mesh.flip_faces();
    /// assert_eq!(mesh.signed_volume(), -1.0);
    /// mesh.orient_outward();
    /// assert_eq!(mesh.signed_volume(), 1.0);
    /// ```
    pub fn orient_outward(&mut self) {
        if self.faces.is_empty() {
            return;
        }
        let windings = face_windings(&self.vertices, self.faces.as_slice());
        for (face, winding) in self.faces.iter_mut().zip(windings) {
            if winding == FaceWinding::Inward {
                face.flip();
            }
        }
        self.edges = None;
        self.recompute_normals();
    }
}
