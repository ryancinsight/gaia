//! Measurement and validation queries: extent, area, volume, watertightness,
//! and the quality report.

use super::IndexedMesh;
use crate::domain::core::length_unit::MeshPoint3;
use crate::domain::core::scalar::Scalar;
use crate::domain::geometry::aabb::Aabb;
use crate::domain::geometry::measure;
use aequitas::systems::si::quantities::{Area, Volume};

impl<T: Scalar> IndexedMesh<T> {
    // ── Geometric queries ─────────────────────────────────────────────────

    /// Axis-aligned bounding box.
    pub fn bounding_box(&self) -> Aabb<T> {
        let mut bounds = Aabb::empty();
        for point in self.vertices.positions() {
            bounds.expand(&point);
        }
        bounds
    }

    /// The corners of every face.
    fn triangles(&self) -> impl Iterator<Item = [MeshPoint3<T>; 3]> + '_ {
        self.faces
            .iter()
            .map(|face| face.vertices.map(|v| self.vertices.mesh_position(v)))
    }

    /// Surface area of all triangles, the same in whichever unit the mesh is.
    ///
    /// Each triangle is measured in `T`, in the unit of the mesh, and they are
    /// added in `f64`. The sum is converted with one multiplication and rounded to
    /// `T` once.
    ///
    /// ```
    /// use aequitas::systems::si::units::{CubicMillimeter, Inch, Meter, SquareMillimeter};
    /// use gaia::domain::geometry::primitives::{Cube, PrimitiveMesh};
    /// use gaia::LengthUnit;
    ///
    /// let mut mesh = Cube::centred(10.0).build().unwrap();
    /// for unit in [LengthUnit::of::<Meter>(), LengthUnit::of::<Inch>()] {
    ///     mesh.convert_to_length_unit(unit);
    ///     assert_eq!(format!("{:.3}", mesh.area().display(SquareMillimeter)), "600.000 mm²");
    ///     assert_eq!(format!("{:.3}", mesh.volume().display(CubicMillimeter)), "1000.000 mm³");
    /// }
    /// // The bare numbers count squares and cubes of the unit of the mesh.
    /// assert_eq!(format!("{:.3}", mesh.surface_area()), "0.930");
    /// ```
    #[must_use]
    pub fn area(&self) -> Area<T> {
        let area = measure::wide_surface_area(self.triangles());
        self.length_unit().to_si(area).cast()
    }

    /// Volume, positive for a closed mesh with outward faces and negative for one
    /// with inward faces. It is the same in whichever unit the mesh is.
    ///
    /// It is [`signed_volume`](Self::signed_volume), which is a bare number in the
    /// cube of the unit of the mesh, converted with one multiplication before it is
    /// rounded to `T`. Both add up all faces. A mesh of cells has some between them,
    /// which do not belong in the sum: measure its
    /// [`extract_boundary_mesh`](Self::extract_boundary_mesh), turned by
    /// [`orient_outward`](Self::orient_outward).
    #[must_use]
    pub fn volume(&self) -> Volume<T> {
        let volume = measure::wide_signed_volume(self.triangles());
        self.length_unit().to_si(volume).cast()
    }

    /// Total surface area of all triangles, in the square of the unit of the mesh.
    ///
    /// It is added in `T`, so in `f32` it drifts with the number of faces;
    /// [`area`](Self::area) does not.
    pub fn surface_area(&self) -> T {
        measure::total_surface_area(self.triangles()).into_base()
    }

    /// Signed volume (positive for outward-oriented closed mesh), in the cube of
    /// the unit of the mesh. [`volume`](Self::volume) says it in SI.
    ///
    /// Shells wound as [`orient_outward`](Self::orient_outward) leaves them add
    /// up to the volume of the material, with cavities subtracted. The result
    /// does not lose digits when the mesh is far from the origin.
    pub fn signed_volume(&self) -> T {
        measure::total_signed_volume(self.triangles()).into_base()
    }

    // ── Validation ────────────────────────────────────────────────────────

    /// Check watertightness (rebuilds edges if needed).
    ///
    /// # Panics
    ///
    /// Panics if `rebuild_edges()` fails to repopulate `self.edges` before the
    /// watertightness check runs.
    pub fn is_watertight(&mut self) -> bool {
        self.rebuild_edges();
        let edges = self
            .edges
            .as_ref()
            .expect("invariant: rebuild_edges() sets edges to Some");
        let report = crate::application::watertight::check::check_watertight(
            &self.vertices,
            &self.faces,
            edges,
        );
        report.is_watertight
    }

    /// Run quality validation against default thresholds.
    pub fn quality_report(&self) -> crate::application::quality::validation::QualityReport {
        let validator = crate::application::quality::validation::MeshValidator::default();
        validator.validate(&self.faces, &self.vertices)
    }
}
