//! Venturi tube mesh builder.
//!
//! Builds a structured mesh for a Venturi flow passage.
//! Use [`VenturiMeshBuilder::build_surface`] for the [`IndexedMesh`]
//! boundary-surface output.
//!
//! ## Design Note
//!
//! All arithmetic is `f64`. A generic `<T: Scalar>` parameter is a
//! fake generic (`core_invariants` Â§2): the body unconditionally converts Tâ†’f64
//! before computation; parametrising T adds no numerical benefit.

use crate::application::channel::parameters::{
    proportion, require_not_negative, require_positive, ring_table,
};
use crate::domain::core::index::RegionId;
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;
use crate::domain::topology::PackedRows;
use eunomia::FloatElement;

/// Error type for Venturi mesh building.
#[derive(Debug)]
pub struct BuildError(pub String);

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mesh build error: {}", self.0)
    }
}

impl std::error::Error for BuildError {}

/// Builds a Venturi tube mesh.
///
/// All length parameters are in metres (`f64`). The mesh is in metres and says so
/// ([`IndexedMesh::length_unit`]).
///
/// ```rust
/// use gaia::VenturiMeshBuilder;
/// let mesh = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
///     .build_surface()
///     .unwrap();
/// assert!(!mesh.faces.is_empty());
/// ```
#[derive(Clone, Debug)]
pub struct VenturiMeshBuilder {
    /// Inlet diameter (m).
    pub d_inlet: f64,
    /// Throat diameter (m).
    pub d_throat: f64,
    /// Inlet section length (m).
    pub l_inlet: f64,
    /// Convergent section length (m).
    pub l_convergent: f64,
    /// Throat section length (m).
    pub l_throat: f64,
    /// Divergent section length (m).
    pub l_divergent: f64,
    /// Outlet section length (m).
    pub l_outlet: f64,
    resolution_x: usize,
    resolution_y: usize,
    circular: bool,
}

impl VenturiMeshBuilder {
    /// Create a Venturi mesh builder with the given geometry (all in metres).
    #[must_use]
    pub fn new(
        d_inlet: f64,
        d_throat: f64,
        l_inlet: f64,
        l_convergent: f64,
        l_throat: f64,
        l_divergent: f64,
        l_outlet: f64,
    ) -> Self {
        Self {
            d_inlet,
            d_throat,
            l_inlet,
            l_convergent,
            l_throat,
            l_divergent,
            l_outlet,
            resolution_x: 8,
            resolution_y: 4,
            circular: true,
        }
    }

    /// Create a Venturi mesh builder from typed
    /// [`aequitas`](aequitas::systems::si::quantities) `Length` quantities.
    ///
    /// All values are stored in SI metres internally.  Using typed quantities
    /// prevents accidental unit mix-ups between diameters and lengths.
    ///
    /// # Example
    ///
    /// ```rust
    /// use gaia::VenturiMeshBuilder;
    /// use gaia::domain::core::constants::{length_mm, default_channel_diameter};
    ///
    /// let builder = VenturiMeshBuilder::from_quantities(
    ///     length_mm(10.0),  // d_inlet
    ///     length_mm(4.0),   // d_throat
    ///     length_mm(20.0),  // l_inlet
    ///     length_mm(40.0),  // l_convergent
    ///     length_mm(10.0),  // l_throat
    ///     length_mm(60.0),  // l_divergent
    ///     length_mm(20.0),  // l_outlet
    /// );
    /// let mesh = builder.build_surface().unwrap();
    /// assert!(!mesh.faces.is_empty());
    /// ```
    #[must_use]
    pub fn from_quantities(
        d_inlet: aequitas::systems::si::quantities::Length<f64>,
        d_throat: aequitas::systems::si::quantities::Length<f64>,
        l_inlet: aequitas::systems::si::quantities::Length<f64>,
        l_convergent: aequitas::systems::si::quantities::Length<f64>,
        l_throat: aequitas::systems::si::quantities::Length<f64>,
        l_divergent: aequitas::systems::si::quantities::Length<f64>,
        l_outlet: aequitas::systems::si::quantities::Length<f64>,
    ) -> Self {
        Self::new(
            d_inlet.into_base(),
            d_throat.into_base(),
            l_inlet.into_base(),
            l_convergent.into_base(),
            l_throat.into_base(),
            l_divergent.into_base(),
            l_outlet.into_base(),
        )
    }

    /// Set the mesh resolution (axial Ã— radial).
    #[must_use]
    pub fn with_resolution(mut self, x: usize, y: usize) -> Self {
        self.resolution_x = x;
        self.resolution_y = y;
        self
    }

    /// Use a circular cross-section (default) vs. square.
    #[must_use]
    pub fn with_circular(mut self, circular: bool) -> Self {
        self.circular = circular;
        self
    }

    /// Build a watertight surface mesh.
    ///
    /// # Errors
    ///
    /// Returns [`BuildError`] if a diameter is not finite and above zero, the
    /// throat is wider than the inlet, the length of a section is not finite or
    /// below zero, all of them are zero, their sum is beyond the range of `f64`,
    /// or the resolution makes more vertices or faces than a mesh can index. A
    /// throat as wide as the inlet is a straight pipe, and a section of zero length
    /// is left out.
    pub fn build_surface(&self) -> Result<IndexedMesh, BuildError> {
        build_venturi_surface(self)
    }
}

fn build_venturi_surface(b: &VenturiMeshBuilder) -> Result<IndexedMesh, BuildError> {
    let (d_in, d_th) = (b.d_inlet, b.d_throat);
    require_positive("venturi", &[("d_inlet", d_in), ("d_throat", d_th)])?;
    if d_th > d_in {
        return Err(BuildError(format!(
            "venturi parameter d_throat must not exceed d_inlet, got {d_th} and {d_in}"
        )));
    }
    require_not_negative(
        "venturi",
        &[
            ("l_inlet", b.l_inlet),
            ("l_convergent", b.l_convergent),
            ("l_throat", b.l_throat),
            ("l_divergent", b.l_divergent),
            ("l_outlet", b.l_outlet),
        ],
    )?;
    let (inlet_length, convergent_length, throat_length, divergent_length, outlet_length) = (
        b.l_inlet,
        b.l_convergent,
        b.l_throat,
        b.l_divergent,
        b.l_outlet,
    );
    // The axial samples are `resolution_x` even steps plus the four profile
    // breakpoints, so the table is checked for that many rings.
    let (nx, n_ang) = ring_table(
        "venturi",
        b.resolution_x.max(2).checked_add(4),
        if b.circular {
            b.resolution_y.max(2).checked_mul(4)
        } else {
            Some(4)
        },
    )?;
    let total_l =
        inlet_length + convergent_length + throat_length + divergent_length + outlet_length;
    require_positive("venturi", &[("length", total_l)])?;

    let wall_region = RegionId::from_usize(0);
    let inlet_region = RegionId::from_usize(1);
    let outlet_region = RegionId::from_usize(2);

    let (r_in, r_th) = (d_in / 2.0, d_th / 2.0);
    let (z1, z2, z3, z4) = (
        inlet_length,
        inlet_length + convergent_length,
        inlet_length + convergent_length + throat_length,
        inlet_length + convergent_length + throat_length + divergent_length,
    );
    let radius_at = |z: f64| -> f64 {
        if z <= z1 {
            r_in
        } else if z <= z2 {
            r_in + proportion(r_th - r_in, z - z1, convergent_length)
        } else if z <= z3 {
            r_th
        } else if z <= z4 {
            r_th + proportion(r_in - r_th, z - z3, divergent_length)
        } else {
            r_in
        }
    };

    // Every vertex below is its own, so none is welded: channels of any size keep
    // their rings.
    let mut mesh = IndexedMesh::with_length_unit(LengthUnit::METRE);
    let mut ring_values: Vec<crate::domain::core::index::VertexId> = Vec::with_capacity(nx * n_ang);
    let mut ring_offsets: Vec<usize> = Vec::with_capacity(nx + 1);
    ring_offsets.push(0);
    // Even steps alone can miss a short throat and cut the cone kinks, so the
    // breakpoints where the profile changes slope are rings too.
    let steps = nx - 4;
    let mut zs: Vec<f64> = (0..steps)
        .map(|i| proportion(total_l, f64::from_count(i), f64::from_count(steps - 1)))
        .chain(
            [z1, z2, z3, z4]
                .into_iter()
                .filter(|&z| z > 0.0 && z < total_l),
        )
        .collect();
    zs.sort_by(f64::total_cmp);
    let tolerance = total_l * 1e-9;
    zs.dedup_by(|later, earlier| *later - *earlier <= tolerance);
    let nx = zs.len();
    // The outward normal of the surface of revolution r(z) has a radial part
    // `dz` and an axial part `-dr` along the wall. Each section gives its own
    // unit pair from its length and change of radius, so a section of any
    // length stays finite; a ring on a kink takes the mean of the two sides.
    let normal_at = |z: f64| -> (f64, f64) {
        let side = |z: f64| -> (f64, f64) {
            let (length, rise) = if z > z1 && z < z2 {
                (convergent_length, r_th - r_in)
            } else if z > z3 && z < z4 {
                (divergent_length, r_in - r_th)
            } else {
                return (1.0, 0.0);
            };
            let norm = length.hypot(rise);
            (length / norm, -rise / norm)
        };
        let (before, after) = (side(z - tolerance), side(z + tolerance));
        let (radial, axial) = (before.0 + after.0, before.1 + after.1);
        let norm = radial.hypot(axial);
        if norm > 0.0 {
            (radial / norm, axial / norm)
        } else {
            (1.0, 0.0)
        }
    };
    for &z in &zs {
        let r = radius_at(z);
        let (radial, axial) = normal_at(z);
        for ia in 0..n_ang {
            let theta = std::f64::consts::TAU * f64::from_count(ia) / f64::from_count(n_ang);
            let (sin_t, cos_t) = theta.sin_cos();
            ring_values.push(mesh.add_vertex_unique_deferred(
                Point3r::new(r * cos_t, r * sin_t, z),
                Vector3r::new(cos_t * radial, sin_t * radial, axial),
            ));
        }
        ring_offsets.push(ring_values.len());
    }
    let rings = PackedRows::from_parts(ring_offsets, ring_values);

    for iz in 0..(nx - 1) {
        for ia in 0..n_ang {
            let ia1 = (ia + 1) % n_ang;
            let (v00, v01) = (rings[iz][ia], rings[iz][ia1]);
            let (v10, v11) = (rings[iz + 1][ia], rings[iz + 1][ia1]);
            mesh.add_face_with_region(v00, v01, v11, wall_region);
            mesh.add_face_with_region(v00, v11, v10, wall_region);
        }
    }

    let ic =
        mesh.add_vertex_unique_deferred(Point3r::new(0.0, 0.0, 0.0), Vector3r::new(0.0, 0.0, -1.0));
    for ia in 0..n_ang {
        let ia1 = (ia + 1) % n_ang;
        mesh.add_face_with_region(ic, rings[0][ia1], rings[0][ia], inlet_region);
    }

    let oc = mesh.add_vertex_unique_deferred(
        Point3r::new(0.0, 0.0, total_l),
        Vector3r::new(0.0, 0.0, 1.0),
    );
    let last = nx - 1;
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

    /// Pins the pre-refactor ring layout the same way as the serpentine
    /// builder's characterization test: ring 0 sits at `z = 0`, inside the
    /// inlet section (`0 <= l_inlet`), so its radius is the closed-form
    /// `d_inlet / 2` with no piecewise taper applied. The `PackedRows` storage
    /// swap must not reorder or drop rows, so this must hold unchanged
    /// before and after it.
    #[test]
    fn venturi_ring_topology_is_pinned() {
        let mesh = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
            .with_resolution(4, 2)
            .build_surface()
            .expect("should succeed");

        // Four even steps (z = 0, 0.05, 0.10, 0.15) plus the breakpoints
        // 0.02, 0.06, 0.07 and 0.13 give eight rings.
        // n_ang = if circular { resolution_y.max(2) * 4 } = 8.
        let nx = 8usize;
        let n_ang = 8usize;
        assert_eq!(mesh.vertices.len(), nx * n_ang + 2);
        assert_eq!(
            mesh.faces.as_slice().len(),
            2 * n_ang * (nx - 1) + 2 * n_ang
        );

        let r = 0.010 / 2.0;
        let eps = 1e-12; // several ULPs above f64 sin_cos error at this magnitude
        for ia in 0..n_ang {
            let theta = std::f64::consts::TAU * ia as f64 / n_ang as f64;
            let (sin_t, cos_t) = theta.sin_cos();
            let actual = mesh.vertices.position(VertexId::from_usize(ia));
            assert!(
                (actual.x - r * cos_t).abs() < eps
                    && (actual.y - r * sin_t).abs() < eps
                    && actual.z.abs() < eps,
                "ring-0 vertex {ia}: expected ({}, {}, 0.0), got ({}, {}, {})",
                r * cos_t,
                r * sin_t,
                actual.x,
                actual.y,
                actual.z
            );
        }

        let f0 = mesh.faces.get(FaceId::from_usize(0));
        assert_eq!(
            f0.vertices,
            [
                VertexId::from_usize(0),
                VertexId::from_usize(1),
                VertexId::from_usize(n_ang + 1),
            ]
        );
        let f1 = mesh.faces.get(FaceId::from_usize(1));
        assert_eq!(
            f1.vertices,
            [
                VertexId::from_usize(0),
                VertexId::from_usize(n_ang + 1),
                VertexId::from_usize(n_ang),
            ]
        );
    }

    /// A throat shorter than the ring spacing still gets its own rings, so the
    /// narrowest ring is the throat and the cone normals tilt with the wall.
    #[test]
    fn short_throat_keeps_its_radius_and_cone_normals() {
        let (d_in, d_th) = (0.010, 0.004);
        let mesh = VenturiMeshBuilder::new(d_in, d_th, 0.020, 0.040, 0.002, 0.060, 0.020)
            .build_surface()
            .expect("should succeed");
        let narrowest = mesh
            .vertices
            .iter()
            .map(|(_, v)| v.position.x.hypot(v.position.y))
            .filter(|&r| r > 0.0)
            .fold(f64::INFINITY, f64::min);
        assert!(
            (narrowest - d_th / 2.0).abs() < 1e-12,
            "narrowest ring radius {narrowest}, throat radius {}",
            d_th / 2.0
        );

        // Mid convergent cone: dr/dz = (0.002 - 0.005) / 0.040.
        let slope: f64 = (d_th - d_in) / 2.0 / 0.040;
        let expected_nz = -slope / slope.hypot(1.0);
        let mid_cone = mesh
            .vertices
            .iter()
            .map(|(_, v)| (v.position, v.normal))
            .filter(|(p, _)| p.z > 0.021 && p.z < 0.059 && p.x.hypot(p.y) > 0.0)
            .collect::<Vec<_>>();
        assert!(!mid_cone.is_empty());
        for (_, n) in mid_cone {
            assert!((n.z - expected_nz).abs() < 1e-12, "normal z {}", n.z);
            assert!((n.norm() - 1.0).abs() < 1e-12);
        }
    }

    /// Issue #316: all of these made a mesh, some with NaN vertices.
    #[test]
    fn invalid_venturi_parameters_are_rejected() {
        let valid = [0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020];
        let build = |[d_in, d_th, l_in, l_conv, l_th, l_div, l_out]: [f64; 7]| {
            VenturiMeshBuilder::new(d_in, d_th, l_in, l_conv, l_th, l_div, l_out).build_surface()
        };
        let with = |index: usize, value: f64| {
            let mut parameters = valid;
            parameters[index] = value;
            build(parameters)
        };
        let cases = [
            (
                with(0, 0.0),
                "venturi parameter d_inlet must be finite and > 0, got 0",
            ),
            (
                with(1, -0.004),
                "venturi parameter d_throat must be finite and > 0, got -0.004",
            ),
            (
                with(1, 0.011),
                "venturi parameter d_throat must not exceed d_inlet, got 0.011 and 0.01",
            ),
            (
                with(4, -0.010),
                "venturi parameter l_throat must be finite and >= 0, got -0.01",
            ),
            (
                with(6, f64::INFINITY),
                "venturi parameter l_outlet must be finite and >= 0, got inf",
            ),
            (
                build([0.010, 0.004, 0.0, 0.0, 0.0, 0.0, 0.0]),
                "venturi parameter length must be finite and > 0, got 0",
            ),
            (
                VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
                    .with_resolution(usize::MAX, 4)
                    .build_surface(),
                "venturi resolution overflows the vertex indices",
            ),
        ];
        for (result, expected) in cases {
            assert_eq!(result.map(|_| ()).unwrap_err().0, expected);
        }

        // A straight pipe, and a throat without a length of its own.
        for mesh in [with(1, 0.010), with(4, 0.0)] {
            let mut mesh = mesh.unwrap();
            assert!(mesh.is_watertight());
            assert!(mesh.signed_volume() > 0.0);
        }
    }

    #[test]
    fn venturi_produces_non_empty_mesh() {
        let mesh = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
            .build_surface()
            .expect("should succeed");
        assert!(!mesh.faces.is_empty());
        assert!(!mesh.vertices.is_empty());
    }

    #[test]
    fn venturi_resolution_affects_face_count() {
        let lo = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
            .with_resolution(4, 2)
            .build_surface()
            .unwrap();
        let hi = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
            .with_resolution(8, 4)
            .build_surface()
            .unwrap();
        assert!(hi.faces.len() > lo.faces.len());
    }
}
