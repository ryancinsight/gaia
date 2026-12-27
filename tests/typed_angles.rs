//! An angle stated in degrees, the same one in radians and the deprecated number
//! give the same bits.
//!
//! `f64::to_radians` multiplies by the nearest `f64` to π/180, as aequitas does
//! for a `Degree`, so the two inputs are the same number before gaia sees them.
#![expect(
    clippy::unwrap_used,
    reason = "a test panics on the failure it exists to report"
)]
#![expect(clippy::float_cmp, reason = "bit equality is the property under test")]

use std::f64::consts::TAU;

use aequitas::systems::si::{
    quantities::Angle,
    units::{Degree, Radian},
};
use gaia::application::delaunay::MetricTensor;
use gaia::application::quality::validation::QualityThresholds;
use gaia::application::render::transform::perspective_projection;
use gaia::application::render::LookAtCamera;
use gaia::domain::core::index::VertexId;
use gaia::domain::core::scalar::{Point3r, Vector3r};
use gaia::domain::geometry::primitives::{Elbow, PrimitiveMesh, RevolutionSweep};
use gaia::IndexedMesh;

fn deg(angle: f64) -> Angle<f64> {
    Angle::from_unit::<Degree>(angle)
}

fn rad(angle: f64) -> Angle<f64> {
    Angle::from_unit::<Radian>(angle)
}

/// Vertices, normals and faces, bit for bit.
fn bits(mesh: &IndexedMesh) -> (Vec<[u64; 6]>, Vec<[usize; 3]>) {
    let vertices = mesh.vertices.iter().map(|(_, vertex)| {
        let (p, n) = (vertex.position, vertex.normal);
        [p.x, p.y, p.z, n.x, n.y, n.z].map(f64::to_bits)
    });
    let faces = mesh.faces.iter();
    let faces = faces.map(|face| face.vertices.map(VertexId::as_usize));
    (vertices.collect(), faces.collect())
}

#[test]
#[expect(deprecated, reason = "the raw fields stay for one release")]
fn sweeps_are_the_same_in_degrees_and_radians() {
    for degrees in [1.0, 45.0, 90.0, 270.0, 359.0, 360.0] {
        let radians = f64::to_radians(degrees);

        let elbow = Elbow::default().with_bend_angle(deg(degrees));
        assert_eq!(elbow.bend_angle(), rad(radians));
        let expected = bits(&elbow.build().unwrap());
        let typed = Elbow::default().with_bend_angle(rad(radians));
        assert_eq!(bits(&typed.build().unwrap()), expected);
        let raw = Elbow {
            bend_angle: radians,
            ..Elbow::default()
        };
        assert_eq!(bits(&raw.build().unwrap()), expected);

        let sweep = RevolutionSweep::default().with_angle(deg(degrees));
        assert_eq!(sweep.angle(), rad(radians));
        let expected = bits(&sweep.build().unwrap());
        let typed = RevolutionSweep::default().with_angle(rad(radians));
        assert_eq!(bits(&typed.build().unwrap()), expected);
        let raw = RevolutionSweep {
            angle: radians,
            ..RevolutionSweep::default()
        };
        assert_eq!(bits(&raw.build().unwrap()), expected);
    }
    // A full turn is not one rounding too long for the limit of 2π.
    assert_eq!(deg(360.0), rad(TAU));
}

/// Pappus: the volume of a bend is its cross-section times the length of its
/// arc. The section is a polygon of 16 sides in a circle of radius 1/2, and the
/// arc of radius 2 is cut into 24 chords, each `sin(h) / h` of its arc for steps
/// of `h`.
#[test]
fn an_elbow_bends_by_the_degrees_it_is_given() {
    let section = 8.0 * 0.25 * (TAU / 16.0).sin();
    for degrees in [30.0, 90.0, 180.0] {
        let arc = degrees / 360.0 * TAU;
        let step = arc / 24.0;
        let expected = section * 2.0 * arc * step.sin() / step;
        let elbow = Elbow::default().with_bend_angle(deg(degrees));
        let volume = elbow.build().unwrap().signed_volume();
        assert!(
            (volume / expected - 1.0).abs() < 1e-12,
            "{volume} {expected}"
        );
    }
}

#[test]
#[expect(deprecated, reason = "the raw names stay for one release")]
fn metrics_thresholds_and_projections_are_the_same_in_degrees_and_radians() {
    for degrees in [0.5, 15.0, 30.0, 60.0, 90.0, 179.0] {
        let radians = f64::to_radians(degrees);

        let metric = MetricTensor::anisotropic_along(deg(degrees), 7.0);
        assert_eq!(metric, MetricTensor::anisotropic_along(rad(radians), 7.0));
        assert_eq!(metric, MetricTensor::anisotropic(radians, 7.0));

        let thresholds = QualityThresholds::default().with_min_angle(deg(degrees));
        assert_eq!(thresholds.min_angle(), rad(radians));
        assert_eq!(thresholds.min_angle, radians);

        let camera = LookAtCamera::new(
            Point3r::new(0.0, 0.0, 5.0),
            Point3r::new(0.0, 0.0, 0.0),
            Vector3r::new(0.0, 1.0, 0.0),
        );
        let camera = camera.with_field_of_view(deg(degrees));
        assert_eq!(camera, camera.with_field_of_view(rad(radians)));
        assert_eq!(camera, camera.with_fov_y(radians));
        assert_eq!(camera.fov_y(), radians);

        let projection = perspective_projection(deg(degrees), 1.5, 0.1, 10.0).unwrap();
        let cotangent = 1.0 / (radians / 2.0).tan();
        assert_eq!(projection.iter().nth(5), Some(&cotangent));
        let radians = perspective_projection(rad(radians), 1.5, 0.1, 10.0);
        assert_eq!(radians, Some(projection));
    }
    assert_eq!(QualityThresholds::default().min_angle(), deg(15.0));
}
