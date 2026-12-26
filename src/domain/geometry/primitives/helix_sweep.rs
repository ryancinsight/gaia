//! Helix sweep primitive — circular tube swept along a helix.

use eunomia::FloatElement;
use std::f64::consts::{PI, TAU};

use super::rings::{add_ring_end_cap, add_ring_wall_quads, CapWinding, VertexRings};
use super::{require_positive, PrimitiveError, PrimitiveMesh};
use crate::domain::core::index::RegionId;
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;

/// Builds a closed circular tube swept along a helical centreline.
///
/// The helix axis is +Y.  The centreline follows:
/// ```text
/// C(θ) = ( R·cos θ,   pitch·θ/(2π),   R·sin θ )     θ ∈ [0, 2π·turns]
/// ```
///
/// ## Frenet–Serret frame (exact analytic)
///
/// Let `L = √(R² + (pitch/2π)²)` (constant arc-length scale factor).
///
/// ```text
/// T(θ) = (−R·sin θ,  pitch/(2π),   R·cos θ ) / L     — tangent
/// N(θ) = (−cos θ,    0,           −sin θ   )          — centripetal normal
/// B(θ) = (−(pitch/2π)·sin θ,  −R,  (pitch/2π)·cos θ) / L   — binormal
/// ```
///
/// Tube cross-section: `P(θ, β) = C(θ) + r·(cos β · N + sin β · B)`
///
/// ## Smallest pitch
///
/// The tube is solid, so its turns must not run into each other. The points of
/// the helix that come closest to `C(θ)` one turn on are at `C(θ ± Δ)`, where
/// `sin Δ / Δ = −(pitch / 2πR)²`: there the line between the two is normal to
/// both tangents. It is `2·tube_radius` long at the smallest pitch, which gives
///
/// ```text
/// 2(1 − cos Δ) − Δ·sin Δ = (2·tube_radius / R)²     4.5 < Δ < 2π
/// pitch_min = 2πR·√(−sin Δ / Δ)
/// ```
///
/// That is a little above `2·tube_radius·√(R² + (pitch/2π)²) / R`, the value
/// for two straight tubes at the slope of the helix. A smaller pitch is valid
/// only for a coil that is too short to come round to where it started.
///
/// This is about the round tube. The straight walls of a mesh with `N` segments
/// per turn can still cut into each other at pitches up to about `1/N²` above
/// the smallest one.
///
/// ## Region IDs
///
/// | `RegionId` | Surface |
/// |----------|---------|
/// | 1 | Tube wall |
/// | 2 | Inlet cap  (θ = 0)            |
/// | 3 | Outlet cap (θ = 2π·turns)     |
///
/// ## Uses
///
/// Spiral separators, Dean-vortex mixing channels, SDT fibre bundles,
/// helical heat-exchanger microchannels.
///
/// ## Output
///
/// - `signed_volume ≈ π·r_tube²·arc_length`  where
///   `arc_length = turns·√((2πR)² + pitch²)` (Pappus theorem)
#[derive(Clone, Debug)]
pub struct HelixSweep {
    /// Helix (coil) centreline radius (mm).
    pub coil_radius: f64,
    /// Tube cross-section radius (mm).
    pub tube_radius: f64,
    /// Axial rise per full turn (mm). See the smallest pitch above.
    pub pitch: f64,
    /// Number of complete turns (> 0).
    pub turns: f64,
    /// Angular segments around the tube cross-section (≥ 3).
    pub tube_segments: usize,
    /// Arc segments per full turn (≥ 3). A part of a segment counts as one.
    pub arc_segments_per_turn: usize,
}

impl Default for HelixSweep {
    fn default() -> Self {
        Self {
            coil_radius: 2.0,
            tube_radius: 0.3,
            pitch: 1.0,
            turns: 2.0,
            tube_segments: 16,
            arc_segments_per_turn: 32,
        }
    }
}

impl PrimitiveMesh for HelixSweep {
    fn build(&self) -> Result<IndexedMesh, PrimitiveError> {
        build(self)
    }
}

/// The smallest pitch at which a helix of radius 1 leaves room for a tube of
/// radius `tube` between its turns.
///
/// With `ε = 2π − Δ`, the left side of the equation in [`HelixSweep`] is
/// `4 sin²(ε/2) + (2π − ε)·sin ε`. It rises from 0 at `ε = 0` to 6.8 where
/// `tan Δ = Δ`, and the right side is below 4.
fn smallest_pitch(tube: f64) -> f64 {
    let room = 4.0 * tube * tube;
    let (mut low, mut high) = (0.0_f64, 1.789_f64);
    loop {
        let middle = f64::midpoint(low, high);
        if middle <= low || middle >= high {
            return TAU * (high.sin() / (TAU - high)).sqrt();
        }
        if 4.0 * (middle / 2.0).sin().powi(2) + (TAU - middle) * middle.sin() < room {
            low = middle;
        } else {
            high = middle;
        }
    }
}

/// Whether two sections of a tube of radius `tube`, wound `angle` around a
/// helix of radius 1 whose pitch is below the smallest one, overlap.
///
/// The planes of two sections `Δ` apart meet in a line whose nearest point to
/// both centres is at the distance `ρ` from them, where, with `q = (pitch/2π)²`,
///
/// ```text
/// ρ² = 1 + q·Δ·cot(Δ/2) + q·Δ²/4·(1 + q / sin²(Δ/2))
/// ```
///
/// Up to half a turn that is at least 1. From there it falls until the sections
/// are where the tube comes closest to itself, so the ends of a shorter tube
/// decide.
fn sections_overlap(tube: f64, pitch: f64, angle: f64) -> bool {
    let q = (pitch / TAU).powi(2);
    let short = TAU - angle;
    if short >= PI {
        return false;
    }
    if short <= 0.0 {
        return true;
    }
    let is_past_closest = angle > 4.5 && short.sin() <= q * angle;
    let half = (short / 2.0).sin();
    let squared =
        1.0 - q * angle / (short / 2.0).tan() + q * angle * angle / 4.0 * (1.0 + q / (half * half));
    is_past_closest || squared < tube * tube
}

fn build(hs: &HelixSweep) -> Result<IndexedMesh, PrimitiveError> {
    require_positive("coil_radius", hs.coil_radius)?;
    require_positive("tube_radius", hs.tube_radius)?;
    if hs.tube_radius >= hs.coil_radius {
        return Err(PrimitiveError::InvalidParam(format!(
            "tube_radius ({}) must be < coil_radius ({})",
            hs.tube_radius, hs.coil_radius
        )));
    }
    require_positive("pitch", hs.pitch)?;
    require_positive("turns", hs.turns)?;
    let tube = hs.tube_radius / hs.coil_radius;
    let least = smallest_pitch(tube) * hs.coil_radius;
    if hs.pitch < least && sections_overlap(tube, hs.pitch / hs.coil_radius, TAU * hs.turns) {
        return Err(PrimitiveError::InvalidParam(format!(
            "pitch ({}) must be ≥ {least} for the turns not to run into each other",
            hs.pitch
        )));
    }
    if hs.tube_segments < 3 {
        return Err(PrimitiveError::TooFewSegments(hs.tube_segments));
    }
    if hs.arc_segments_per_turn < 3 {
        return Err(PrimitiveError::InvalidParam(
            "arc_segments_per_turn must be ≥ 3".into(),
        ));
    }

    let wall_region = RegionId::new(1);
    let inlet_region = RegionId::new(2);
    let outlet_region = RegionId::new(3);

    let mut mesh = IndexedMesh::new();

    let big_r = hs.coil_radius;
    let r = hs.tube_radius;
    let pitch = hs.pitch;
    let ns = hs.tube_segments;
    // Enough segments for the requested resolution, and hence at least one. The
    // factor keeps a product that rounding put just above an integer.
    let arc_segments = f64::from_count(hs.arc_segments_per_turn) * hs.turns * (1.0 - 1e-12);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the count is positive, and one too large for a usize saturates and is refused"
    )]
    let na = arc_segments.ceil() as usize;
    let ring_count = na.checked_add(1).ok_or_else(|| {
        PrimitiveError::InvalidParam(format!("{arc_segments} arc segments are too many"))
    })?;
    let theta_max = TAU * hs.turns;

    // Constant arc-length factor L = sqrt(R² + (pitch/2π)²)
    let p2pi = pitch / TAU; // pitch / (2π)
    let big_l = (big_r * big_r + p2pi * p2pi).sqrt();

    // ── Frenet–Serret frame at helix parameter θ ─────────────────────────────
    let helix_frame = |theta: f64| -> (Vector3r, Vector3r, Vector3r, Point3r) {
        let (ct, st) = (theta.cos(), theta.sin());
        // Centreline
        let centre = Point3r::new(big_r * ct, p2pi * theta, big_r * st);
        // Tangent T
        let t = Vector3r::new(-big_r * st / big_l, p2pi / big_l, big_r * ct / big_l);
        // Principal normal N (centripetal, toward helix axis)
        let n = Vector3r::new(-ct, 0.0, -st);
        // Binormal B = T × N
        let b = t.cross(n);
        (t, n, b, centre)
    };

    // Tube vertex + outward normal at (theta, beta).
    let tube_vertex = |theta: f64, beta: f64| -> (Point3r, Vector3r) {
        let (_, n_frame, b_frame, centre) = helix_frame(theta);
        let cb = beta.cos();
        let sb = beta.sin();
        let n_out = n_frame * cb + b_frame * sb;
        let pos = centre + n_out * r;
        (pos, n_out)
    };

    // Pre-build ring vertex arrays for shared edge connectivity
    //
    // The ring table's own guard refuses a table that cannot be addressed.
    let mut rings = VertexRings::with_rows(ring_count, ns)?;
    for ia in 0..=na {
        let theta = f64::from_count(ia) / f64::from_count(na) * theta_max;
        rings.fill_ring(ia, |ib| {
            let beta = f64::from_count(ib) / f64::from_count(ns) * TAU;
            let (p, n) = tube_vertex(theta, beta);
            mesh.add_vertex_unique_deferred(p, n)
        });
    }

    add_ring_wall_quads(&mut mesh, &rings, wall_region);

    // Inlet cap (theta = 0): inward fan, normal = -T(0)
    let (t0, _, _, centre0) = helix_frame(0.0);
    add_ring_end_cap(
        &mut mesh,
        rings.ring(0),
        centre0,
        -t0,
        inlet_region,
        CapWinding::Reversed,
    );

    // Outlet cap (theta = theta_max): outward fan, normal = +T(theta_max)
    let (t_end, _, _, centre_end) = helix_frame(theta_max);
    add_ring_end_cap(
        &mut mesh,
        rings.ring(na),
        centre_end,
        t_end,
        outlet_region,
        CapWinding::Forward,
    );

    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::watertight::check::check_watertight;
    use crate::infrastructure::storage::edge_store::EdgeStore;
    use std::f64::consts::PI;

    #[test]
    fn helix_sweep_is_watertight() {
        let mesh = HelixSweep::default().build().unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_watertight, "helix_sweep must be watertight");
        assert_eq!(report.euler_characteristic, Some(2));
    }

    #[test]
    fn helix_sweep_volume_positive_and_pappus() {
        let hs = HelixSweep {
            coil_radius: 2.0,
            tube_radius: 0.3,
            pitch: 1.0,
            turns: 2.0,
            tube_segments: 32,
            arc_segments_per_turn: 64,
        };
        let mesh = hs.build().unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.signed_volume > 0.0);
        // V ≈ π r² * arc_length; arc_length = turns * sqrt((2πR)² + pitch²)
        let r = 0.3_f64;
        let arc_len = 2.0 * ((TAU * 2.0).powi(2) + 1.0_f64.powi(2)).sqrt();
        let expected = PI * r * r * arc_len;
        let error = (report.signed_volume - expected).abs() / expected;
        assert!(
            error < 0.01,
            "Pappus volume error {:.4}% should be < 1%",
            error * 100.0
        );
    }

    #[test]
    fn helix_sweep_rejects_invalid_params() {
        assert!(HelixSweep {
            coil_radius: 0.0,
            ..HelixSweep::default()
        }
        .build()
        .is_err());
        assert!(HelixSweep {
            tube_radius: 0.0,
            ..HelixSweep::default()
        }
        .build()
        .is_err());
        assert!(HelixSweep {
            tube_radius: 3.0,
            coil_radius: 2.0,
            ..HelixSweep::default()
        }
        .build()
        .is_err());
        assert!(HelixSweep {
            pitch: 0.0,
            ..HelixSweep::default()
        }
        .build()
        .is_err());
        assert!(HelixSweep {
            turns: 0.0,
            ..HelixSweep::default()
        }
        .build()
        .is_err());
        assert!(HelixSweep {
            tube_segments: 2,
            ..HelixSweep::default()
        }
        .build()
        .is_err());
        assert!(HelixSweep {
            arc_segments_per_turn: 2,
            ..HelixSweep::default()
        }
        .build()
        .is_err());
    }
}
