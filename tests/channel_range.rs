//! The channel builders give a finite mesh or an error for any parameters.
//!
//! A channel scaled by a power of two is the same channel: `f64` represents the
//! scaled lengths exactly, so the expected vertices of a very large or very small
//! channel are those of an ordinary one, scaled. Issue #426.

#![expect(
    clippy::unwrap_used,
    reason = "a failed unwrap is a failed test with a source location"
)]

use gaia::application::channel::venturi::BuildError;
use gaia::domain::core::constants::{angle_rad, length_m};
use gaia::{BranchingMeshBuilder, IndexedMesh, SerpentineMeshBuilder, VenturiMeshBuilder};

/// `value * 2^exponent`, in two steps because a factor may be beyond `f64`.
fn scaled(value: f64, exponent: i32) -> f64 {
    let half = exponent / 2;
    value * 2.0_f64.powi(half) * 2.0_f64.powi(exponent - half)
}

fn serpentine([diameter, amplitude, wavelength]: [f64; 3]) -> Result<IndexedMesh, BuildError> {
    SerpentineMeshBuilder::new(diameter, amplitude, wavelength)
        .with_resolution(9, 2)
        .build_surface()
}

fn venturi(parameters: [f64; 7]) -> Result<IndexedMesh, BuildError> {
    let [d_inlet, d_throat, inlet, convergent, throat, divergent, outlet] = parameters;
    VenturiMeshBuilder::new(
        d_inlet, d_throat, inlet, convergent, throat, divergent, outlet,
    )
    .with_resolution(24, 2)
    .build_surface()
}

fn assert_finite(mesh: &IndexedMesh, what: &dyn std::fmt::Debug) {
    for (_, vertex) in mesh.vertices.iter() {
        let (p, n) = (vertex.position, vertex.normal);
        assert!(
            [p.x, p.y, p.z, n.x, n.y, n.z]
                .into_iter()
                .all(f64::is_finite),
            "{what:?} has a vertex at {p:?} with the normal {n:?}"
        );
    }
}

/// `large` is `ordinary` times `2^exponent`, to the rounding of its largest side.
fn assert_scaled(large: &IndexedMesh, ordinary: &IndexedMesh, exponent: i32) {
    assert_eq!(large.faces.as_slice(), ordinary.faces.as_slice());
    assert_eq!(large.vertex_count(), ordinary.vertex_count());
    let bounds = ordinary.bounding_box();
    let side = scaled((bounds.max - bounds.min).norm(), exponent);
    for (actual, expected) in large
        .vertices
        .positions()
        .zip(ordinary.vertices.positions())
    {
        for (actual, expected) in [
            (actual.x, expected.x),
            (actual.y, expected.y),
            (actual.z, expected.z),
        ] {
            let expected = scaled(expected, exponent);
            assert!(
                (actual - expected).abs() <= 8.0 * f64::EPSILON * side,
                "2^{exponent}: expected {expected:e}, got {actual:e}"
            );
        }
    }
}

/// Between them the exponents reach the ends of the range: 0.15 m times `2^1026`
/// is 1.1e308, and at `2^-1000` a length keeps all its bits but products do not.
#[test]
fn a_channel_of_any_size_is_an_ordinary_one_scaled() {
    let channel = [0.002, 0.005, 0.020];
    let tube = [0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020];
    let [ordinary_channel, ordinary_tube] = [serpentine(channel).unwrap(), venturi(tube).unwrap()];
    for exponent in [-1000, -600, -520, 1, 515, 600, 1000, 1019, 1026] {
        let size = |value| scaled(value, exponent);
        assert_scaled(
            &serpentine(channel.map(size)).unwrap(),
            &ordinary_channel,
            exponent,
        );
        assert_scaled(&venturi(tube.map(size)).unwrap(), &ordinary_tube, exponent);
    }
}

/// The calls of the issue, whose lengths `f64` can represent.
#[test]
fn a_length_below_the_largest_number_makes_a_mesh() {
    let mesh = SerpentineMeshBuilder::new(2e-3, 5e-3, 1e306)
        .build_surface()
        .unwrap();
    assert_finite(&mesh, &"serpentine");
    let bounds = mesh.bounding_box();
    assert!((bounds.max.z - 3e306).abs() <= 1e291 && bounds.min.z.abs() <= 0.0);
    // The peaks of the path and the radius on either side.
    assert!(bounds.max.y <= 6e-3 && bounds.min.y >= -6e-3 && bounds.max.y > 5e-3);

    let mesh = venturi([1e155, 5e154, 1e155, 1e155, 1e155, 1e155, 1e155]).unwrap();
    assert_finite(&mesh, &"venturi");
    for point in mesh.vertices.positions() {
        let radius = point.x.hypot(point.y);
        // Halfway down the cones the radius is halfway between the two.
        let from_throat = (point.z / 1e155 - 2.5).abs();
        let expected = 2.5e154 * (from_throat.clamp(0.5, 1.5) + 0.5);
        assert!(
            radius <= 0.0 || (radius / expected - 1.0).abs() < 1e-12,
            "radius {radius:e} at {:e}, not {expected:e}",
            point.z
        );
    }
}

const EXTREMES: [f64; 14] = [
    5e-324,
    1e-310,
    1e-200,
    1e-162,
    1e-20,
    1e-3,
    1.0,
    1e20,
    1e153,
    1e155,
    1e200,
    1e306,
    8.9e307,
    f64::MAX,
];

#[test]
fn a_serpentine_of_any_parameters_is_finite_or_an_error() {
    for diameter in EXTREMES {
        for amplitude in EXTREMES.into_iter().chain([0.0]) {
            for wavelength in EXTREMES {
                let parameters = [diameter, amplitude, wavelength];
                if let Ok(mesh) = serpentine(parameters) {
                    assert_finite(&mesh, &parameters);
                }
            }
        }
    }
    assert_eq!(
        serpentine([f64::MAX, f64::MAX, 1.0])
            .map(|_| ())
            .unwrap_err()
            .0,
        "serpentine parameter half height must be finite and > 0, got inf"
    );
}

#[test]
fn a_venturi_of_any_parameters_is_finite_or_an_error() {
    for inlet in EXTREMES {
        for ratio in [1.0, 0.5, 1e-150] {
            for long in EXTREMES {
                for short in EXTREMES.into_iter().chain([0.0]) {
                    let throat = inlet * ratio;
                    for parameters in [
                        [inlet, throat, short, long, short, long, short],
                        [inlet, throat, long, short, long, short, long],
                    ] {
                        if let Ok(mesh) = venturi(parameters) {
                            assert_finite(&mesh, &parameters);
                        }
                    }
                }
            }
        }
    }
}

/// The union of the tubes takes squares of lengths. Where `f64` holds those it
/// makes a mesh, and elsewhere the builder says so instead of a panic in the
/// union, or an error about a mesh that is not watertight.
#[test]
fn a_branching_channel_beyond_squares_is_an_error() {
    let bifurcation = |lengths: [f64; 4]| {
        let [d_parent, l_parent, d_daughter, l_daughter] = lengths.map(length_m);
        let angle = angle_rad(0.5);
        BranchingMeshBuilder::bifurcation_typed(
            d_parent, l_parent, d_daughter, l_daughter, angle, 4,
        )
        .build_surface()
    };
    let build = |unit: f64| bifurcation([unit, 5.0 * unit, 0.7 * unit, 5.0 * unit]);
    for unit in [1e-150, 1e150] {
        let mesh = build(unit).unwrap();
        assert_finite(&mesh, &unit);
    }
    for unit in [5e-324, 1e-310, 1e-200, 1e-160, 1e154, 1e200, 1e306, 3e307] {
        let error = build(unit).map(|_| ()).unwrap_err().0;
        assert!(
            error.contains("square that f64 can hold"),
            "{unit:e}: {error}"
        );
    }
    // A daughter too short for its axis to have a direction.
    let error = bifurcation([1e-170, 1.0, 1e-170, 1e-170])
        .map(|_| ())
        .unwrap_err()
        .0;
    assert!(
        error.starts_with("branching parameter daughter length "),
        "{error}"
    );
}
