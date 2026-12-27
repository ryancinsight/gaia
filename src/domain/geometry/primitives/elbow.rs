//! Circular-arc pipe bend (elbow) primitive.

use aequitas::systems::si::quantities::Angle;
use eunomia::FloatElement;
use std::f64::consts::{PI, TAU};

use super::rings::{
    add_ring_end_cap, add_ring_wall_quads, closes_on_itself, CapWinding, VertexRings,
};
use super::{require_positive, PrimitiveError, PrimitiveMesh};
use crate::domain::core::index::RegionId;
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;

/// Builds a closed circular-arc tube sweep (pipe bend / elbow).
///
/// The arc lies in the XZ plane.  The bend centre is at the origin; the arc
/// starts at `(0, 0, 0)` and sweeps to angle `bend_angle`.
///
/// ## Geometry
///
/// The centreline follows:
/// ```text
/// C(α) = ( R·(1 − cos α),  0,  R·sin α )   α ∈ [0, bend_angle]
/// ```
///
/// The exact Frenet–Serret frame for a planar circle in XZ:
/// ```text
/// T(α) = (sin α,  0,  cos α)      — tangent
/// N(α) = (cos α,  0, −sin α)      — principal normal (centripetal)
/// B     = (0,      1,  0   )      — binormal (constant = +Y)
/// ```
///
/// Tube cross-section at `(α, β)`:
/// ```text
/// P(α, β) = C(α) + r·(cos β · N(α) + sin β · B)
/// n(α, β) =        cos β · N(α) + sin β · B
/// ```
///
/// ## Region IDs
///
/// | `RegionId` | Surface |
/// |----------|---------|
/// | 1 | Outer tube wall |
/// | 2 | Inlet cap (α = 0) |
/// | 3 | Outlet cap (α = `bend_angle`) |
///
/// A full turn is a torus and has no caps. A `bend_angle` that brings all of
/// the outlet back to within the weld distance of the mesh is taken for `2π`.
///
/// ## Uses
///
/// 90°/180° bends in millifluidic chips, Dean-vortex secondary-flow studies,
/// serpentine-channel building blocks.
///
/// ## Output
///
/// - `signed_volume ≈ π r_tube² · R_bend · bend_angle` (Pappus theorem)
///
/// # Example
///
/// ```
/// use aequitas::systems::si::{quantities::Angle, units::Degree};
/// use gaia::domain::geometry::primitives::{Elbow, PrimitiveMesh};
///
/// let bend = Elbow {
///     tube_radius: 0.25,
///     ..Elbow::default()
/// }
/// .with_bend_angle(Angle::from_unit::<Degree>(45.0));
/// assert!(bend.build()?.signed_volume() > 0.0);
/// # Ok::<(), gaia::domain::geometry::primitives::PrimitiveError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Elbow {
    /// Tube (cross-section) radius (mm).
    pub tube_radius: f64,
    /// Bend centreline radius (mm). Must be > `tube_radius`.
    pub bend_radius: f64,
    /// Total sweep angle in radians. Must be in `(0, 2π]`.
    #[deprecated(
        since = "0.14.0",
        note = "use with_bend_angle to set it and bend_angle() to read it, as an Angle"
    )]
    pub bend_angle: f64,
    /// Angular divisions around the tube cross-section (≥ 3).
    pub tube_segments: usize,
    /// Divisions along the bend arc (≥ 1, and enough for steps of less than half
    /// a turn).
    pub arc_segments: usize,
}

impl Default for Elbow {
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    fn default() -> Self {
        Self {
            tube_radius: 0.5,
            bend_radius: 2.0,
            bend_angle: std::f64::consts::FRAC_PI_2, // 90°
            tube_segments: 16,
            arc_segments: 24,
        }
    }
}

impl Elbow {
    /// Set the total sweep angle. It must be in `(0, 2π]`; a full turn makes a
    /// torus.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn with_bend_angle(mut self, bend_angle: Angle<f64>) -> Self {
        self.bend_angle = bend_angle.into_base();
        self
    }

    /// The total sweep angle.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn bend_angle(&self) -> Angle<f64> {
        Angle::from_base(self.bend_angle)
    }
}

impl PrimitiveMesh for Elbow {
    fn build(&self) -> Result<IndexedMesh, PrimitiveError> {
        build(self)
    }
}

fn build(el: &Elbow) -> Result<IndexedMesh, PrimitiveError> {
    require_positive("tube_radius", el.tube_radius)?;
    require_positive("bend_radius", el.bend_radius)?;
    if el.bend_radius <= el.tube_radius {
        return Err(PrimitiveError::InvalidParam(format!(
            "bend_radius ({}) must be > tube_radius ({})",
            el.bend_radius, el.tube_radius
        )));
    }
    let bend_angle = el.bend_angle().into_base();
    if !(bend_angle > 0.0 && bend_angle <= TAU) {
        return Err(PrimitiveError::InvalidParam(format!(
            "bend_angle must be in (0, 2π], got {bend_angle}"
        )));
    }
    if el.tube_segments < 3 {
        return Err(PrimitiveError::TooFewSegments(el.tube_segments));
    }
    if el.arc_segments < 1 {
        return Err(PrimitiveError::InvalidParam(
            "arc_segments must be ≥ 1".into(),
        ));
    }

    let wall_region = RegionId::new(1);
    let inlet_region = RegionId::new(2);
    let outlet_region = RegionId::new(3);

    let mut mesh = IndexedMesh::new();
    let r = el.tube_radius;
    let big_r = el.bend_radius;
    let is_full_circle = closes_on_itself(&mesh, bend_angle, big_r + r);
    let ba = if is_full_circle { TAU } else { bend_angle };
    let ns = el.tube_segments;
    let na = el.arc_segments;

    // Straight walls between sections half a turn apart pass through the axis,
    // and beyond that they take the short way round.
    if ba / f64::from_count(na) >= PI {
        return Err(PrimitiveError::InvalidParam(format!(
            "arc_segments must divide a bend of {ba} into steps below π, got {na}"
        )));
    }

    // ── Helpers ──────────────────────────────────────────────────────────────

    // Frenet frame at arc angle alpha (planar circle in XZ plane).
    let frenet = |alpha: f64| -> (Vector3r, Vector3r, Vector3r) {
        let t = Vector3r::new(alpha.sin(), 0.0, alpha.cos()); // tangent
        let n = Vector3r::new(alpha.cos(), 0.0, -alpha.sin()); // principal normal
        let b = Vector3r::y(); // binormal = +Y
        (t, n, b)
    };

    // Centreline position at arc angle alpha.
    let centre_at = |alpha: f64| -> Point3r {
        Point3r::new(big_r * (1.0 - alpha.cos()), 0.0, big_r * alpha.sin())
    };

    // Tube vertex + outward normal at (arc angle alpha, tube angle beta).
    let tube_vertex = |alpha: f64, beta: f64| -> (Point3r, Vector3r) {
        let (_, n_frame, b_frame) = frenet(alpha);
        let cb = beta.cos();
        let sb = beta.sin();
        let n_out = n_frame * cb + b_frame * sb;
        let pos = centre_at(alpha) + n_out * r;
        (pos, n_out)
    };

    // Pre-build ring vertex arrays for shared edge connectivity
    // rings[ia][ib] = VertexId at arc station ia, tube angle ib.
    // Caps reuse rings[0] and rings[na] so wall/cap edges are topologically shared.
    let ring_count = na.checked_add(1).ok_or_else(|| {
        PrimitiveError::InvalidParam(format!(
            "arc_segments must be below {}, got {na}",
            usize::MAX
        ))
    })?;
    let mut rings = VertexRings::with_rows(ring_count, ns)?;
    let distinct = if is_full_circle { na } else { ring_count };
    for ia in 0..distinct {
        let alpha = f64::from_count(ia) / f64::from_count(na) * ba;
        rings.fill_ring(ia, |ib| {
            let beta = f64::from_count(ib) / f64::from_count(ns) * TAU;
            let (p, n) = tube_vertex(alpha, beta);
            mesh.add_vertex_unique_deferred(p, n)
        });
    }
    if is_full_circle {
        rings.close();
    }

    add_ring_wall_quads(&mut mesh, &rings, wall_region);

    // Inlet and outlet caps: only add for partial bends (not full 360 torus).
    // For a full circle, rings[0] == rings[na] and the lateral wall already closes itself.
    if !is_full_circle {
        // Inlet cap (alpha = 0, outward normal = -T(0))
        // Reuse rings[0] for shared wall<->cap edge topology.
        {
            let (t0, _, _) = frenet(0.0);
            let n_cap = -t0;
            let center = centre_at(0.0);
            // CCW from outside (-T direction): centre -> r_{i+1} -> r_i
            add_ring_end_cap(
                &mut mesh,
                rings.ring(0),
                center,
                n_cap,
                inlet_region,
                CapWinding::Reversed,
            );
        }

        // Outlet cap (alpha = bend_angle, outward normal = +T(bend_angle))
        // Reuse rings[na] for shared wall<->cap edge topology.
        {
            let (t_end, _, _) = frenet(ba);
            let n_cap = t_end;
            let center = centre_at(ba);
            // CCW from outside (+T direction): centre -> r_i -> r_{i+1}
            add_ring_end_cap(
                &mut mesh,
                rings.ring(na),
                center,
                n_cap,
                outlet_region,
                CapWinding::Forward,
            );
        }
    }

    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::watertight::check::check_watertight;
    use crate::infrastructure::storage::edge_store::EdgeStore;
    use std::f64::consts::PI;

    #[test]
    fn elbow_is_watertight() {
        let mesh = Elbow::default().build().unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_watertight, "elbow must be watertight");
        assert_eq!(report.euler_characteristic, Some(2));
    }

    #[test]
    fn elbow_volume_positive_and_approximately_correct() {
        let r = 0.5_f64;
        let big_r = 2.0_f64;
        let ba = PI; // 180° bend
        let mesh = Elbow {
            tube_radius: r,
            bend_radius: big_r,
            tube_segments: 32,
            arc_segments: 48,
            ..Elbow::default()
        }
        .with_bend_angle(Angle::from_base(ba))
        .build()
        .unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.signed_volume > 0.0);
        // Pappus: V = π r² · R · θ
        let expected = PI * r * r * big_r * ba;
        let error = (report.signed_volume - expected).abs() / expected;
        assert!(
            error < 0.01,
            "volume error {:.4}% should be < 1% at 32×48",
            error * 100.0
        );
    }

    #[test]
    fn elbow_refuses_an_arc_count_that_cannot_name_a_ring_table() {
        let result = Elbow {
            arc_segments: usize::MAX,
            ..Elbow::default()
        }
        .build();
        let Err(error) = result else {
            panic!("an arc count that cannot name a ring table must be refused");
        };
        assert!(
            matches!(error, PrimitiveError::InvalidParam(_)),
            "got {error:?}"
        );
    }

    #[test]
    fn elbow_full_torus_is_genus1() {
        // A full 360° elbow is topologically a torus: euler = 0
        let mesh = Elbow {
            arc_segments: 48,
            tube_segments: 24,
            ..Elbow::default()
        }
        .with_bend_angle(Angle::from_base(TAU))
        .build()
        .unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_watertight);
        assert_eq!(report.euler_characteristic, Some(0));
        assert!(report.signed_volume > 0.0);
    }

    #[test]
    fn elbow_rejects_invalid_params() {
        assert!(Elbow {
            tube_radius: 0.0,
            ..Elbow::default()
        }
        .build()
        .is_err());
        assert!(Elbow {
            bend_radius: 0.4,
            tube_radius: 0.5,
            ..Elbow::default()
        }
        .build()
        .is_err());
        assert!(Elbow::default()
            .with_bend_angle(Angle::from_base(0.0))
            .build()
            .is_err());
        assert!(Elbow::default()
            .with_bend_angle(Angle::from_base(7.0))
            .build()
            .is_err()); // > 2π
        assert!(Elbow {
            tube_segments: 2,
            ..Elbow::default()
        }
        .build()
        .is_err());
        assert!(Elbow {
            arc_segments: 0,
            ..Elbow::default()
        }
        .build()
        .is_err());
    }
}
