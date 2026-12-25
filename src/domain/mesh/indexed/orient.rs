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
    ///   influence each other, nor do bodies that touch along an edge.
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
    /// Shells that cross each other bound no solid. They are oriented each on
    /// its own, but whether one counts as nested in the other is unspecified.
    /// Faces that name a vertex twice are left as they are.
    ///
    /// A mesh that is already oriented this way keeps every winding. Only the
    /// order of the corners within a face changes, so topology and positions
    /// are preserved. Vertex normals are recomputed to match, as by
    /// [`recompute_normals`](Self::recompute_normals).
    ///
    /// Takes time and memory linear in the number of faces, plus, for shells
    /// within the bounding box of another, one pass over the faces of the
    /// latter, or one per enclosed shell if it has a boundary.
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
