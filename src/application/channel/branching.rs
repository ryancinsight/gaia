//! Branching (bifurcation / trifurcation) mesh builder.
//!
//! Builds a structured mesh for a Y-shaped or T-shaped branching passage.
//! Use [`BranchingMeshBuilder::build_surface`] for the modern [`IndexedMesh`]
//! boundary-surface output.
//!
//! ## Design Note
//!
//! All geometry and arithmetic is performed in `f64`.  A generic
//! `<T: Scalar>` parameter would be a fake generic (`core_invariants` rule 2)
//! because the algorithm uses `sin`/`cos`, square-root normalisation, and CSG
//! Boolean union — all operating natively in `f64`.  Parametrising `T` would
//! silently zero-out geometry via `unwrap_or(0.0)` on conversion failure.

use crate::application::channel::parameters::{require_positive, require_square, ring_table};
use crate::application::channel::venturi::BuildError;
use crate::domain::core::index::RegionId;
use crate::domain::mesh::IndexedMesh;
use aequitas::systems::si::quantities::{Angle, Length};
use eunomia::FloatElement;

mod tube;

/// Builds a branching (bifurcation) flow passage mesh.
///
/// All lengths are in metres (`f64`). The mesh is in metres and
/// says so ([`IndexedMesh::length_unit`]).
#[derive(Clone, Debug)]
pub struct BranchingMeshBuilder {
    /// Parent tube diameter (m).
    pub d_parent: f64,
    /// Parent tube length (m).
    pub l_parent: f64,
    /// Daughter tube diameter (m).
    pub d_daughter: f64,
    /// Daughter tube length (m).
    pub l_daughter: f64,
    /// Angle between the axes of neighbouring daughters in radians, in
    /// `(0, π/2)`. The two of a bifurcation leave the axis of the parent by half
    /// of it.
    #[deprecated(
        since = "0.14.0",
        note = "use a typed constructor or with_branching_angle to set it and branching_angle() to read it, as an Angle"
    )]
    pub branching_angle: f64,
    /// Axial mesh resolution per tube segment; must be at least four rings.
    pub resolution: usize,
    /// Number of daughter branches (2 = bifurcation, 3 = trifurcation).
    pub n_daughters: usize,
}

impl BranchingMeshBuilder {
    /// Create a symmetric bifurcation (1 parent, 2 daughters) from typed
    /// [`aequitas`](aequitas::systems::si::quantities) `Length` and `Angle`
    /// quantities.
    ///
    /// All length values are stored in SI metres internally. Using typed
    /// quantities prevents unit mix-ups between diameters and tube lengths.
    ///
    /// # Example
    ///
    /// ```rust
    /// use gaia::BranchingMeshBuilder;
    /// use gaia::domain::core::constants::{angle_deg, length_mm};
    ///
    /// let builder = BranchingMeshBuilder::bifurcation_typed(
    ///     length_mm(4.0),   // d_parent
    ///     length_mm(20.0),  // l_parent
    ///     length_mm(3.0),   // d_daughter
    ///     length_mm(15.0),  // l_daughter
    ///     angle_deg(30.0),  // branching_angle
    ///     4,
    /// );
    /// ```
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn bifurcation_typed(
        d_parent: Length<f64>,
        l_parent: Length<f64>,
        d_daughter: Length<f64>,
        l_daughter: Length<f64>,
        branching_angle: Angle<f64>,
        resolution: usize,
    ) -> Self {
        Self {
            d_parent: d_parent.into_base(),
            l_parent: l_parent.into_base(),
            d_daughter: d_daughter.into_base(),
            l_daughter: l_daughter.into_base(),
            branching_angle: branching_angle.into_base(),
            resolution,
            n_daughters: 2,
        }
    }

    /// Create a symmetric trifurcation (1 parent, 3 daughters) from typed
    /// [`aequitas`](aequitas::systems::si::quantities) `Length` and `Angle`
    /// quantities.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn trifurcation_typed(
        d_parent: Length<f64>,
        l_parent: Length<f64>,
        d_daughter: Length<f64>,
        l_daughter: Length<f64>,
        branching_angle: Angle<f64>,
        resolution: usize,
    ) -> Self {
        Self {
            d_parent: d_parent.into_base(),
            l_parent: l_parent.into_base(),
            d_daughter: d_daughter.into_base(),
            l_daughter: l_daughter.into_base(),
            branching_angle: branching_angle.into_base(),
            resolution,
            n_daughters: 3,
        }
    }

    /// [`bifurcation_typed`](Self::bifurcation_typed) with lengths in metres
    /// and the angle in radians.
    #[deprecated(
        since = "0.14.0",
        note = "use bifurcation_typed, which takes Lengths and an Angle"
    )]
    #[must_use]
    pub fn bifurcation(
        d_parent: f64,
        l_parent: f64,
        d_daughter: f64,
        l_daughter: f64,
        branching_angle: f64,
        resolution: usize,
    ) -> Self {
        Self::bifurcation_typed(
            Length::from_base(d_parent),
            Length::from_base(l_parent),
            Length::from_base(d_daughter),
            Length::from_base(l_daughter),
            Angle::from_base(branching_angle),
            resolution,
        )
    }

    /// [`trifurcation_typed`](Self::trifurcation_typed) with lengths in metres
    /// and the angle in radians.
    #[deprecated(
        since = "0.14.0",
        note = "use trifurcation_typed, which takes Lengths and an Angle"
    )]
    #[must_use]
    pub fn trifurcation(
        d_parent: f64,
        l_parent: f64,
        d_daughter: f64,
        l_daughter: f64,
        branching_angle: f64,
        resolution: usize,
    ) -> Self {
        Self::trifurcation_typed(
            Length::from_base(d_parent),
            Length::from_base(l_parent),
            Length::from_base(d_daughter),
            Length::from_base(l_daughter),
            Angle::from_base(branching_angle),
            resolution,
        )
    }

    /// Set the angle between the axes of neighbouring daughters, which must be in
    /// `(0, π/2)`.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn with_branching_angle(mut self, branching_angle: Angle<f64>) -> Self {
        self.branching_angle = branching_angle.into_base();
        self
    }

    /// The angle between the axes of neighbouring daughters.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn branching_angle(&self) -> Angle<f64> {
        Angle::from_base(self.branching_angle)
    }

    /// Build a watertight surface mesh (parent + daughter walls, inlet, and outlet caps).
    ///
    /// Region IDs:
    /// - `RegionId(0)` — wall (all tube surfaces)
    /// - `RegionId(1)` — inlet cap (parent inlet)
    /// - `RegionId(2+d)` — outlet cap for daughter `d`
    ///
    /// # Errors
    ///
    /// Returns [`BuildError`] when a dimension, angle, daughter count, or
    /// resolution violates the builder contract, when the tubes are so small or
    /// large that `f64` cannot hold their squared lengths, when they have more
    /// vertices or faces than a mesh can index, or when the CSG union cannot
    /// produce a watertight result.
    pub fn build_surface(&self) -> Result<IndexedMesh, BuildError> {
        build_branching_surface(self)
    }
}

fn build_branching_surface(b: &BranchingMeshBuilder) -> Result<IndexedMesh, BuildError> {
    let mesh = build_branching_union(b)?;
    validate_branching_result(&mesh, b)?;
    Ok(mesh)
}

fn build_branching_union(b: &BranchingMeshBuilder) -> Result<IndexedMesh, BuildError> {
    validate_parameters(b)?;

    let d_parent = b.d_parent;
    let l_parent = b.l_parent;
    let d_daughter = b.d_daughter;
    let l_daughter = b.l_daughter;
    let branching_angle = b.branching_angle().into_base();

    let r_parent = d_parent / 2.0_f64;
    let r_daughter = d_daughter / 2.0_f64;
    let n_ax = b.resolution;
    let n_tubes = 1 + b.n_daughters;
    // Angular resolution derived from the tube leaf — consistent with
    // venturi/serpentine.
    let n_ang = tube::ANGULAR_SEGMENTS;
    // The union indexes the vertices and faces of all tubes together.
    ring_table("branching", n_ax.checked_mul(n_tubes), Some(n_ang))?;
    let vertex_capacity = n_ax * n_ang + 2;
    let face_capacity = 2 * n_ax * n_ang;

    // The tubes overlap this far to ensure solid overlap for CSG union.
    let overlap = r_parent * 1.5;
    // The axis of a tube is divided by its length and the union by the diagonal of
    // the box around it. No coordinate is above the lengths and diameters
    // together, so no side of the box is above twice that, and no diagonal above
    // four times.
    require_square(
        "branching",
        &[
            ("parent length", l_parent + overlap),
            ("daughter length", l_daughter + overlap),
            (
                "size",
                4.0 * (l_parent + l_daughter + d_parent + d_daughter),
            ),
        ],
    )?;

    let mut meshes = Vec::with_capacity(n_tubes);

    // 1. Parent tube, ending at the junction. The daughters reach back into it,
    // so the union overlaps; a parent that ran on past the junction left a
    // dead-end stub between the daughters.
    let mesh_parent = tube::build_closed_tube(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, l_parent),
        r_parent,
        n_ax,
        true,
        0,
        vertex_capacity,
        face_capacity,
    );
    meshes.push(mesh_parent);

    // 2. Daughter tubes
    let half_daughters = f64::from_count(b.n_daughters - 1) / 2.0_f64;
    for d in 0..b.n_daughters {
        let angle_step = if b.n_daughters == 1 {
            0.0_f64
        } else {
            branching_angle * (f64::from_count(d) - half_daughters)
        };
        let sin_a = angle_step.sin();
        let cos_a = angle_step.cos();

        // Start daughter tube deep inside the parent to guarantee volume overlap.
        let start_x = -overlap * sin_a;
        let start_y = 0.0;
        let start_z = l_parent - overlap * cos_a;

        // End position
        let run_dist = l_daughter + overlap;
        let dx = run_dist * sin_a;
        let dy = 0.0;
        let dz = run_dist * cos_a;

        let mesh_d = tube::build_closed_tube(
            (start_x, start_y, start_z),
            (dx, dy, dz),
            r_daughter,
            n_ax,
            false,
            d,
            vertex_capacity,
            face_capacity,
        );
        meshes.push(mesh_d);
    }

    // 3. Boolean Union across all branch bounds.
    crate::application::csg::boolean::csg_boolean_nary(
        crate::application::csg::boolean::BooleanOp::Union,
        &meshes,
    )
    .map_err(|e| BuildError(format!("CSG Boolean failed on branch connection: {e:?}")))
}

fn validate_parameters(b: &BranchingMeshBuilder) -> Result<(), BuildError> {
    require_positive(
        "branching",
        &[
            ("d_parent", b.d_parent),
            ("l_parent", b.l_parent),
            ("d_daughter", b.d_daughter),
            ("l_daughter", b.l_daughter),
        ],
    )?;
    let branching_angle = b.branching_angle().into_base();
    if !branching_angle.is_finite()
        || branching_angle <= 0.0
        || branching_angle >= std::f64::consts::FRAC_PI_2
    {
        return Err(BuildError(format!(
            "branching_angle must be finite and lie in (0, π/2), got {branching_angle}"
        )));
    }
    if b.resolution < 4 {
        return Err(BuildError(format!(
            "resolution must be at least 4, got {}",
            b.resolution
        )));
    }
    if !matches!(b.n_daughters, 2 | 3) {
        return Err(BuildError(format!(
            "n_daughters must be 2 or 3, got {}",
            b.n_daughters
        )));
    }
    Ok(())
}

fn validate_branching_result(
    mesh: &IndexedMesh,
    b: &BranchingMeshBuilder,
) -> Result<(), BuildError> {
    let r_daughter = b.d_daughter / 2.0;
    let half_daughters = f64::from_count(b.n_daughters - 1) / 2.0;
    for daughter in 0..b.n_daughters {
        let angle = b.branching_angle().into_base() * (f64::from_count(daughter) - half_daughters);
        let expected_x = b.l_daughter * angle.sin();
        let expected_z = b.l_parent + b.l_daughter * angle.cos();
        let has_outlet_neighborhood = mesh.vertices.positions().any(|point| {
            let dx = point.x - expected_x;
            let dy = point.y;
            let dz = point.z - expected_z;
            dx * dx + dy * dy + dz * dz <= (r_daughter * 1.5).powi(2)
        });
        let outlet_region = RegionId::from_usize(2 + daughter);
        let has_outlet_region = mesh.faces.iter().any(|face| face.region == outlet_region);
        if !has_outlet_neighborhood || !has_outlet_region {
            return Err(BuildError(format!(
                "CSG Boolean omitted daughter outlet geometry for daughter {daughter}"
            )));
        }
    }
    Ok(())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Two daughters, with lengths in metres and an angle in radians.
    fn bifurcation(
        d_parent: f64,
        l_parent: f64,
        d_daughter: f64,
        l_daughter: f64,
        radians: f64,
        resolution: usize,
    ) -> BranchingMeshBuilder {
        BranchingMeshBuilder::bifurcation_typed(
            Length::from_base(d_parent),
            Length::from_base(l_parent),
            Length::from_base(d_daughter),
            Length::from_base(l_daughter),
            Angle::from_base(radians),
            resolution,
        )
    }

    /// The same with a third daughter between the two.
    fn trifurcation(
        d_parent: f64,
        l_parent: f64,
        d_daughter: f64,
        l_daughter: f64,
        radians: f64,
        resolution: usize,
    ) -> BranchingMeshBuilder {
        BranchingMeshBuilder {
            n_daughters: 3,
            ..bifurcation(
                d_parent, l_parent, d_daughter, l_daughter, radians, resolution,
            )
        }
    }

    /// The deprecated constructors take metres and radians.
    #[test]
    #[expect(deprecated, reason = "the subject of the test")]
    fn raw_and_typed_constructors_bind_the_same_parameters() {
        let lengths = [4.0, 20.0, 3.0, 15.0].map(crate::domain::core::constants::length_mm);
        let [d_parent, l_parent, d_daughter, l_daughter] = lengths;
        let angle = crate::domain::core::constants::angle_deg(30.0);
        let raw = |build: fn(f64, f64, f64, f64, f64, usize) -> BranchingMeshBuilder| {
            build(0.004, 0.020, 0.003, 0.015, 30.0_f64.to_radians(), 6)
        };
        for (typed, raw, daughters) in [
            (
                BranchingMeshBuilder::bifurcation_typed(
                    d_parent, l_parent, d_daughter, l_daughter, angle, 6,
                ),
                raw(BranchingMeshBuilder::bifurcation),
                2,
            ),
            (
                BranchingMeshBuilder::trifurcation_typed(
                    d_parent, l_parent, d_daughter, l_daughter, angle, 6,
                ),
                raw(BranchingMeshBuilder::trifurcation),
                3,
            ),
        ] {
            assert_eq!(typed.n_daughters, daughters);
            assert_eq!(typed.branching_angle(), angle);
            assert_eq!(
                [
                    typed.d_parent,
                    typed.l_parent,
                    typed.d_daughter,
                    typed.l_daughter
                ],
                [0.004, 0.020, 0.003, 0.015]
            );
            assert_eq!(format!("{typed:?}"), format!("{raw:?}"));
        }
    }

    #[test]
    fn invalid_branching_parameters_are_rejected() {
        let mut invalid_daughters = bifurcation(0.004, 0.020, 0.002, 0.015, 0.5, 4);
        invalid_daughters.n_daughters = 4;
        let cases = [
            (
                bifurcation(0.0, 0.020, 0.002, 0.015, 0.5, 4),
                "branching parameter d_parent must be finite and > 0, got 0",
            ),
            (
                bifurcation(0.004, 0.020, 0.002, 0.015, 0.0, 4),
                "branching_angle must be finite and lie in (0, π/2), got 0",
            ),
            (
                bifurcation(0.004, 0.020, 0.002, 0.015, 0.5, 3),
                "resolution must be at least 4, got 3",
            ),
            (invalid_daughters, "n_daughters must be 2 or 3, got 4"),
            // The limit is the index of a mesh; it was the capacity of a `usize`.
            (
                bifurcation(0.004, 0.020, 0.002, 0.015, 0.5, usize::MAX),
                "branching resolution overflows the vertex indices",
            ),
            // Issue #426: this panicked with `capacity overflow`.
            (
                bifurcation(2e-3, 1e-2, 1.4e-3, 1e-2, 0.5, 1 << 57),
                "branching resolution overflows the vertex indices",
            ),
            // Three tubes of 2^25 rings: 3 * 2^30 vertices, but 6 * 2^30 faces.
            (
                bifurcation(0.004, 0.020, 0.002, 0.015, 0.5, 1 << 25),
                "branching resolution overflows the face indices",
            ),
        ];
        for (builder, expected) in cases {
            let Err(error) = builder.build_surface() else {
                panic!("invalid branching parameters unexpectedly built a mesh");
            };
            assert_eq!(error.0, expected);
        }
    }

    #[test]
    fn small_daughter_trifurcation_builds_without_weld_collapse() {
        let mut mesh = trifurcation(0.004, 0.020, 0.001, 0.010, 0.5, 4)
            .build_surface()
            .expect("small daughter trifurcation");
        mesh.rebuild_edges();
        let report = crate::application::watertight::check::check_watertight(
            &mesh.vertices,
            &mesh.faces,
            mesh.edges_ref().expect("edges rebuilt"),
        );
        assert!(
            report.is_watertight,
            "small daughter mesh must be watertight"
        );
        assert!(
            report.signed_volume > 0.0,
            "small daughter volume must be positive"
        );
    }

    #[test]
    fn representative_branching_union_preserves_watertight_outlets() {
        let builder = bifurcation(0.004, 0.020, 0.002, 0.015, 0.5, 4);
        let mut mesh = build_branching_union(&builder).expect("branch union");
        mesh.rebuild_edges();
        let report = crate::application::watertight::check::check_watertight(
            &mesh.vertices,
            &mesh.faces,
            mesh.edges_ref().expect("edges rebuilt"),
        );
        assert!(
            report.is_watertight,
            "branch union must be watertight: boundary={} non_manifold={}",
            report.boundary_edge_count, report.non_manifold_edge_count,
        );
        for daughter in 0..builder.n_daughters {
            let outlet_region = RegionId::from_usize(2 + daughter);
            assert!(
                mesh.faces.iter().any(|face| face.region == outlet_region),
                "branch union omitted outlet region {daughter}",
            );
        }
    }

    #[test]
    fn representative_branching_cases_build_watertight_meshes() {
        let builders = [
            bifurcation(0.004, 0.020, 0.002, 0.015, 0.5, 4),
            trifurcation(0.004, 0.020, 0.002, 0.015, 0.5, 6),
        ];
        for builder in builders {
            let mut mesh = builder
                .build_surface()
                .expect("representative branching mesh");
            mesh.rebuild_edges();
            let report = crate::application::watertight::check::check_watertight(
                &mesh.vertices,
                &mesh.faces,
                mesh.edges_ref().expect("edges rebuilt"),
            );
            assert!(
                report.is_watertight,
                "representative branch must be watertight"
            );
            assert!(
                report.signed_volume > 0.0,
                "representative branch volume must be positive"
            );
            for daughter in 0..builder.n_daughters {
                let outlet_region = RegionId::from_usize(2 + daughter);
                assert!(
                    mesh.faces.iter().any(|face| face.region == outlet_region),
                    "representative branch omitted outlet region {daughter}",
                );
            }
        }
    }

    /// Past the junction there is nothing but daughters: every vertex beyond
    /// `l_parent` is on or inside a daughter tube.
    #[test]
    fn nothing_of_the_parent_runs_on_past_the_junction() {
        let builders = [
            bifurcation(0.004, 0.020, 0.003, 0.015, 0.5, 4),
            trifurcation(0.004, 0.020, 0.002, 0.015, 0.5, 6),
        ];
        for builder in builders {
            let mesh = builder.build_surface().expect("branching mesh");
            let r_daughter = builder.d_daughter / 2.0;
            let half = (builder.n_daughters - 1) as f64 / 2.0;
            let axes: Vec<_> = (0..builder.n_daughters)
                .map(|d| {
                    let angle = builder.branching_angle().into_base() * (d as f64 - half);
                    crate::domain::core::scalar::Vector3r::new(angle.sin(), 0.0, angle.cos())
                })
                .collect();
            let junction = crate::domain::core::scalar::Point3r::new(0.0, 0.0, builder.l_parent);
            for p in mesh.vertices.positions() {
                if p.z <= builder.l_parent * (1.0 + 1e-9) {
                    continue;
                }
                let offset = p - junction;
                let nearest = axes
                    .iter()
                    .map(|axis| (offset - *axis * offset.dot(*axis)).norm())
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    nearest <= r_daughter * (1.0 + 1e-6),
                    "{p:?} is {nearest} from every daughter axis"
                );
            }
        }
    }
}
