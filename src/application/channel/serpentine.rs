//! Serpentine channel mesh builder.
//!
//! Builds a structured mesh for a sinuous (serpentine) microchannel.
//! All arithmetic is `f64` â€” fake-generic eliminated per `core_invariants` Â§2.

use crate::application::channel::parameters::{
    proportion, require_not_negative, require_positive, ring_table,
};
use crate::application::channel::venturi::BuildError;
use crate::domain::core::index::RegionId;
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;
use crate::domain::topology::PackedRows;
use eunomia::FloatElement;

/// Builds a serpentine channel mesh (all lengths in metres, f64).
///
/// The mesh is in metres and says so ([`IndexedMesh::length_unit`]).
#[derive(Clone, Debug)]
pub struct SerpentineMeshBuilder {
    /// Channel diameter (m).
    pub diameter: f64,
    /// Amplitude of the sinusoidal path (m).
    pub amplitude: f64,
    /// Wavelength (m).
    pub wavelength: f64,
    /// Number of full periods.
    pub num_periods: usize,
    resolution_x: usize,
    resolution_y: usize,
    circular: bool,
}

impl SerpentineMeshBuilder {
    /// Create a serpentine builder with given diameter, amplitude, wavelength.
    #[must_use]
    pub fn new(diameter: f64, amplitude: f64, wavelength: f64) -> Self {
        Self {
            diameter,
            amplitude,
            wavelength,
            num_periods: 3,
            resolution_x: 32,
            resolution_y: 4,
            circular: true,
        }
    }

    /// Create a serpentine builder from typed
    /// [`aequitas`](aequitas::systems::si::quantities) `Length` quantities.
    ///
    /// All values are stored in SI metres internally.
    ///
    /// # Example
    ///
    /// ```rust
    /// use gaia::SerpentineMeshBuilder;
    /// use gaia::domain::core::constants::length_mm;
    ///
    /// let builder = SerpentineMeshBuilder::from_quantities(
    ///     length_mm(1.0),   // diameter
    ///     length_mm(5.0),   // amplitude
    ///     length_mm(10.0),  // wavelength
    /// );
    /// let mesh = builder.build_surface().unwrap();
    /// assert!(!mesh.faces.is_empty());
    /// ```
    #[must_use]
    pub fn from_quantities(
        diameter: aequitas::systems::si::quantities::Length<f64>,
        amplitude: aequitas::systems::si::quantities::Length<f64>,
        wavelength: aequitas::systems::si::quantities::Length<f64>,
    ) -> Self {
        Self::new(
            diameter.into_base(),
            amplitude.into_base(),
            wavelength.into_base(),
        )
    }

    /// Set the number of full sinusoidal periods.
    #[must_use]
    pub fn with_periods(mut self, periods: usize) -> Self {
        self.num_periods = periods;
        self
    }

    /// Set the mesh resolution (axial Ã— radial).
    #[must_use]
    pub fn with_resolution(mut self, x: usize, y: usize) -> Self {
        self.resolution_x = x;
        self.resolution_y = y;
        self
    }

    /// Use a circular cross-section.
    #[must_use]
    pub fn with_circular(mut self, circular: bool) -> Self {
        self.circular = circular;
        self
    }

    /// Build a watertight surface mesh.
    ///
    /// # Errors
    ///
    /// Returns [`BuildError`] if the diameter or the wavelength is not finite and
    /// above zero, the amplitude is not finite or below zero, there is no period,
    /// the channel reaches beyond the range of `f64`, or the resolution makes more
    /// vertices or faces than a mesh can index. An amplitude of zero is a straight
    /// channel.
    pub fn build_surface(&self) -> Result<IndexedMesh, BuildError> {
        build_serpentine_surface(self)
    }
}

/// A point of the path with the unit direction across it in the y-z plane.
struct Station {
    y: f64,
    z: f64,
    across_y: f64,
    across_z: f64,
}

fn build_serpentine_surface(b: &SerpentineMeshBuilder) -> Result<IndexedMesh, BuildError> {
    require_positive(
        "serpentine",
        &[("diameter", b.diameter), ("wavelength", b.wavelength)],
    )?;
    require_not_negative("serpentine", &[("amplitude", b.amplitude)])?;
    if b.num_periods == 0 {
        return Err(BuildError("serpentine needs at least one period".into()));
    }
    let (n_ax, n_ang) = ring_table(
        "serpentine",
        b.resolution_x.max(4).checked_mul(b.num_periods),
        if b.circular {
            b.resolution_y.max(2).checked_mul(4)
        } else {
            Some(4)
        },
    )?;
    let total_len = b.wavelength * f64::from_count(b.num_periods);
    let r = b.diameter / 2.0;
    // No coordinate below is larger than these two, so all are finite.
    require_positive(
        "serpentine",
        &[("length", total_len), ("half height", b.amplitude + r)],
    )?;

    let wall_region = RegionId::from_usize(0);
    let inlet_region = RegionId::from_usize(1);
    let outlet_region = RegionId::from_usize(2);

    // Every vertex below is its own, so none is welded: channels of any size keep
    // their rings.
    let mut mesh = IndexedMesh::with_length_unit(LengthUnit::METRE);
    // Each ring lies in the plane across the path, so the channel keeps its
    // diameter where the path climbs. The path y = A sin(2 pi z / wavelength) has
    // the tangent (0, A cos, wavelength / 2 pi) up to scale; `across` is that
    // turned a quarter in the y-z plane, and x is across the path everywhere.
    let spine: Vec<Station> = (0..n_ax)
        .map(|i| {
            let z = proportion(total_len, f64::from_count(i), f64::from_count(n_ax - 1));
            let (sin_p, cos_p) = proportion(std::f64::consts::TAU, z, b.wavelength).sin_cos();
            let (run, rise) = (b.wavelength / std::f64::consts::TAU, b.amplitude * cos_p);
            let length = run.hypot(rise);
            let (across_y, across_z) = if length > 0.0 {
                (run / length, -rise / length)
            } else {
                (1.0, 0.0)
            };
            Station {
                y: b.amplitude * sin_p,
                z,
                across_y,
                across_z,
            }
        })
        .collect();

    let mut ring_values: Vec<crate::domain::core::index::VertexId> =
        Vec::with_capacity(n_ax * n_ang);
    let mut ring_offsets: Vec<usize> = Vec::with_capacity(n_ax + 1);
    ring_offsets.push(0);
    // The end rings are the tube cut by the planes z = 0 and z = length, so the
    // inlet and outlet stay flat across z. That cut is an ellipse, `r / across_y`
    // wide in y; both ends have the same slope, so one check covers both.
    let ends = spine[0].across_y;
    require_positive("serpentine", &[("end half height", b.amplitude + r / ends)])?;
    for (index, station) in spine.iter().enumerate() {
        let is_end = index == 0 || index == n_ax - 1;
        for ia in 0..n_ang {
            let theta = std::f64::consts::TAU * f64::from_count(ia) / f64::from_count(n_ang);
            let (sin_t, cos_t) = theta.sin_cos();
            let normal = Vector3r::new(cos_t, sin_t * station.across_y, sin_t * station.across_z);
            // On an end ring the point slides along the tube onto the end plane.
            let (y, z) = if is_end {
                ((r / station.across_y) * sin_t, 0.0)
            } else {
                (r * normal.y, r * normal.z)
            };
            ring_values.push(mesh.add_vertex_unique_deferred(
                Point3r::new(r * normal.x, station.y + y, station.z + z),
                normal,
            ));
        }
        ring_offsets.push(ring_values.len());
    }
    let rings = PackedRows::from_parts(ring_offsets, ring_values);

    for iz in 0..(n_ax - 1) {
        for ia in 0..n_ang {
            let ia1 = (ia + 1) % n_ang;
            let (v00, v01) = (rings[iz][ia], rings[iz][ia1]);
            let (v10, v11) = (rings[iz + 1][ia], rings[iz + 1][ia1]);
            mesh.add_face_with_region(v00, v10, v01, wall_region);
            mesh.add_face_with_region(v01, v10, v11, wall_region);
        }
    }

    // The end rings lie on the end planes, so the caps are flat across z.
    let first = &spine[0];
    let ic = mesh.add_vertex_unique_deferred(
        Point3r::new(0.0, first.y, first.z),
        Vector3r::new(0.0, 0.0, -1.0),
    );
    for ia in 0..n_ang {
        let ia1 = (ia + 1) % n_ang;
        mesh.add_face_with_region(ic, rings[0][ia1], rings[0][ia], inlet_region);
    }

    let last = n_ax - 1;
    let end = &spine[last];
    let oc = mesh.add_vertex_unique_deferred(
        Point3r::new(0.0, end.y, end.z),
        Vector3r::new(0.0, 0.0, 1.0),
    );
    for ia in 0..n_ang {
        let ia1 = (ia + 1) % n_ang;
        mesh.add_face_with_region(oc, rings[last][ia], rings[last][ia1], outlet_region);
    }

    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::core::index::{FaceId, VertexId};

    /// Pins the pre-refactor ring layout: vertex/face counts follow the
    /// documented `n_ax`/`n_ang` formulas, ring-0 vertices sit on the
    /// closed-form circle (spine z = y = 0 there, so no path-amplitude term
    /// enters), and the first wall quad references the expected vertex ids
    /// in construction order. The `PackedRows` storage swap must not reorder
    /// or drop rows, so this must hold unchanged before and after it.
    #[test]
    fn serpentine_ring_topology_is_pinned() {
        let mesh = SerpentineMeshBuilder::new(0.002, 0.005, 0.020)
            .with_periods(1)
            .with_resolution(4, 2)
            .build_surface()
            .expect("should succeed");

        // n_ax = resolution_x.max(4) * periods = 4.
        // n_ang = (resolution_y.max(2) * 4).max(4) = 8.
        let n_ax = 4usize;
        let n_ang = 8usize;
        assert_eq!(mesh.vertices.len(), n_ax * n_ang + 2);
        assert_eq!(
            mesh.faces.as_slice().len(),
            2 * n_ang * (n_ax - 1) + 2 * n_ang
        );

        // Ring 0 is the tube cut by z = 0, where the path climbs at
        // dy/dz = 2 pi A / wavelength: an ellipse stretched in y by that slope.
        let r = 0.002 / 2.0;
        let slope = std::f64::consts::TAU * 0.005 / 0.020;
        let across_y = 1.0 / slope.hypot(1.0);
        let eps = 1e-12; // several ULPs above f64 sin_cos error at this magnitude
        for ia in 0..n_ang {
            let theta = std::f64::consts::TAU * ia as f64 / n_ang as f64;
            let (sin_t, cos_t) = theta.sin_cos();
            let expected = [r * cos_t, r * sin_t / across_y, 0.0];
            let actual = mesh.vertices.position(VertexId::from_usize(ia));
            assert!(
                (actual.x - expected[0]).abs() < eps
                    && (actual.y - expected[1]).abs() < eps
                    && (actual.z - expected[2]).abs() < eps,
                "ring-0 vertex {ia}: expected {expected:?}, got {actual:?}"
            );
        }

        let f0 = mesh.faces.get(FaceId::from_usize(0));
        assert_eq!(
            f0.vertices,
            [
                VertexId::from_usize(0),
                VertexId::from_usize(n_ang),
                VertexId::from_usize(1),
            ]
        );
        let f1 = mesh.faces.get(FaceId::from_usize(1));
        assert_eq!(
            f1.vertices,
            [
                VertexId::from_usize(1),
                VertexId::from_usize(n_ang),
                VertexId::from_usize(n_ang + 1),
            ]
        );
    }

    /// Every ring between the ends is a circle of the channel's radius across
    /// the path, so the channel keeps its diameter where the path climbs, and
    /// the wall normals point away from the path. The end rings lie on the end
    /// planes, on the same tube.
    #[test]
    fn rings_are_across_the_path() {
        let (diameter, amplitude, wavelength) = (0.002, 0.005, 0.020);
        let (n_ax, n_ang) = (16, 8);
        let mesh = SerpentineMeshBuilder::new(diameter, amplitude, wavelength)
            .with_periods(1)
            .with_resolution(n_ax, 2)
            .build_surface()
            .expect("should succeed");
        for ring in 0..n_ax {
            let is_end = ring == 0 || ring == n_ax - 1;
            let ids = (0..n_ang).map(|ia| VertexId::from_usize(ring * n_ang + ia));
            let z = wavelength * ring as f64 / (n_ax - 1) as f64;
            let phase = std::f64::consts::TAU * z / wavelength;
            let centre = Point3r::new(0.0, amplitude * phase.sin(), z);
            let slope = std::f64::consts::TAU * amplitude / wavelength * phase.cos();
            let tangent = Vector3r::new(0.0, slope, 1.0).normalize();
            for id in ids {
                let mut offset = mesh.vertices.position(id) - centre;
                let normal = mesh.vertices.normal(id);
                if is_end {
                    assert!(offset.z.abs() < 1e-15, "{ring}: {offset:?}");
                    // Slide back along the tube onto the plane across the path.
                    offset -= tangent * offset.dot(tangent);
                }
                assert!(
                    (offset.norm() - diameter / 2.0).abs() < 1e-12,
                    "{ring}: {offset:?}"
                );
                assert!(offset.dot(tangent).abs() < 1e-12, "{ring}: {offset:?}");
                assert!((*normal - offset / (diameter / 2.0)).norm() < 1e-9);
            }
        }
    }

    /// Issue #316: no periods panicked, a wavelength of zero made NaN vertices,
    /// and the other cases made a mesh.
    #[test]
    fn invalid_serpentine_parameters_are_rejected() {
        let valid = SerpentineMeshBuilder::new(0.002, 0.005, 0.020);
        let new = SerpentineMeshBuilder::new;
        let cases = [
            (
                new(0.0, 0.005, 0.020),
                "serpentine parameter diameter must be finite and > 0, got 0",
            ),
            (
                new(-0.002, 0.005, 0.020),
                "serpentine parameter diameter must be finite and > 0, got -0.002",
            ),
            (
                new(0.002, 0.005, 0.0),
                "serpentine parameter wavelength must be finite and > 0, got 0",
            ),
            (
                new(0.002, f64::NAN, 0.020),
                "serpentine parameter amplitude must be finite and >= 0, got NaN",
            ),
            (
                new(0.002, -0.005, 0.020),
                "serpentine parameter amplitude must be finite and >= 0, got -0.005",
            ),
            (
                new(0.002, 0.005, 1e308),
                "serpentine parameter length must be finite and > 0, got inf",
            ),
            (
                valid.clone().with_periods(0),
                "serpentine needs at least one period",
            ),
            (
                valid.clone().with_periods(usize::MAX),
                "serpentine resolution overflows the vertex indices",
            ),
            (
                valid.clone().with_resolution(32, usize::MAX),
                "serpentine resolution overflows the vertex indices",
            ),
            (
                valid.with_resolution(1 << 20, 1 << 10),
                "serpentine resolution overflows the vertex indices",
            ),
        ];
        for (builder, expected) in cases {
            assert_eq!(builder.build_surface().map(|_| ()).unwrap_err().0, expected);
        }
        let straight = new(0.002, 0.0, 0.020).build_surface().unwrap();
        assert!(straight.vertices.positions().all(|p| p.y.abs() <= 0.001));
    }

    #[test]
    fn serpentine_produces_non_empty_mesh() {
        let mesh = SerpentineMeshBuilder::new(0.002, 0.005, 0.020)
            .with_periods(2)
            .with_resolution(8, 2)
            .build_surface()
            .expect("should succeed");
        assert!(!mesh.faces.is_empty());
        assert!(!mesh.vertices.is_empty());
    }

    #[test]
    fn serpentine_more_periods_more_faces() {
        let one = SerpentineMeshBuilder::new(0.002, 0.005, 0.020)
            .with_periods(1)
            .with_resolution(8, 2)
            .build_surface()
            .unwrap();
        let two = SerpentineMeshBuilder::new(0.002, 0.005, 0.020)
            .with_periods(2)
            .with_resolution(8, 2)
            .build_surface()
            .unwrap();
        assert!(two.faces.len() > one.faces.len());
    }
}
