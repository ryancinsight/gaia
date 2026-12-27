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

use std::f64::consts::{FRAC_PI_2, TAU};

use aequitas::systems::si::{
    quantities::Angle,
    units::{Degree, Radian},
};
use gaia::application::delaunay::dim2::pslg::vertex::PslgVertex;
use gaia::application::delaunay::{MetricTensor, TriangleQuality};
use gaia::application::quality::triangle;
use gaia::application::quality::validation::QualityThresholds;
use gaia::application::render::transform::{self, perspective_projection};
use gaia::application::render::{self, LookAtCamera};
use gaia::domain::core::constants;
use gaia::domain::core::index::VertexId;
use gaia::domain::core::scalar::{Point3r, Vector3r};
use gaia::domain::geometry::normal;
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

/// The deprecated functions and constants against closed forms. The angles of a
/// 3-4-5 triangle are `atan(3/4)`, `atan(4/3)` and a right one.
#[test]
#[expect(deprecated, reason = "the subject of the test")]
fn the_deprecated_numbers_keep_their_unit() {
    let close = |found: f64, expected: f64| {
        assert!(
            (found - expected).abs() < 1e-14 * expected,
            "{found} {expected}"
        );
    };
    let least = 0.75_f64.atan();

    let [a, b, c] = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]].map(|[x, y]| Point3r::new(x, y, 0.0));
    close(triangle::min_angle(&a, &b, &c), least);
    close(triangle::max_angle(&a, &b, &c), FRAC_PI_2);
    close(triangle::min_interior_angle(&a, &b, &c).into_base(), least);
    close(
        triangle::max_interior_angle(&a, &b, &c).into_base(),
        FRAC_PI_2,
    );

    let [a, b, c] = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]].map(|[x, y]| PslgVertex::new(x, y));
    let quality = TriangleQuality::compute(&a, &b, &c);
    close(quality.min_angle().into_base(), least);
    close(quality.min_angle_rad, least);
    close(quality.min_angle_deg(), 36.869_897_645_844_02);

    // The weights of two normals at a right angle are the legs of 3-4-5 again.
    let (across, up) = (Vector3r::new(1.0, 0.0, 0.0), Vector3r::new(0.0, 1.0, 0.0));
    let raw = normal::angle_weighted_normal([(across, 0.3), (up, 0.4)].into_iter()).unwrap();
    let typed = normal::normal_weighted_by_angle([(across, rad(0.3)), (up, rad(0.4))].into_iter());
    assert_eq!(typed, Some(raw));
    close(raw.x, 0.6);
    close(raw.y, 0.8);

    // The cotangent of half a right angle is 1.
    let projection = transform::perspective(FRAC_PI_2, 1.0, 0.1, 10.0).unwrap();
    close(projection.iter().copied().nth(5).unwrap(), 1.0);

    close(constants::DEFAULT_MIN_ANGLE, TAU / 24.0);
    close(render::DEFAULT_FOV_Y, TAU / 8.0);
}
