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
    /// Bodies that rest on each other cross by the rounding of their
    /// coordinates. That does not make one a cavity in the other: the parts of
    /// a shell that are clear of the other decide, up to crossings of a few
    /// hundredths of its size. Shells that lie on each other everywhere, such as
    /// a cavity and a plug that fills it, stay as they are if they face opposite
    /// ways. Deeper crossings bound no solid; the shells are oriented each on
    /// its own, but whether one counts as nested in the other is unspecified.
    /// Faces that name a vertex twice are left as they are.
    ///
    /// A mesh that is already oriented this way keeps every winding. Only the
    /// order of the corners within a face changes, so topology and positions
    /// are preserved. Vertex normals are recomputed to match, as by
    /// [`recompute_normals`](Self::recompute_normals).
    ///
    /// Takes time and memory linear in the number of faces, plus
    /// `O(n log n)` for `n` shells and, for each shell with others within its
    /// bounding box, a few passes over its faces. A shell with a boundary takes
    /// a few passes for each shell that it may enclose.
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
