//! Extraction on frames whose axes are not perpendicular.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use gaia_cartesian::{AffineGridFrame, AxisSpacing, WorldPosition};

use super::tests::{count, face_points, frame, topology, Matrix, MIRROR, ROTATION};
use super::{marching_cubes, IsoSurfaceOptions, SampledField};
use crate::domain::mesh::IndexedMesh;

const SHAPE: [usize; 3] = [28, 30, 26];
const CENTRE: [f64; 3] = [40.0, -25.0, 300.0];
const RADIUS: f64 = 8.0;

/// Sample `radius − |x − centre|` on a lattice through `direction` whose middle
/// node lies near the centre.
fn ball(direction: Matrix) -> (AffineGridFrame<f64, 3>, Vec<f64>) {
    let spacing = [1.0, 0.9, 1.1];
    let mm = Length::<f64>::from_unit::<Millimeter>;
    let place = |origin: [f64; 3]| {
        AffineGridFrame::try_new(
            SHAPE,
            origin.map(|x| WorldPosition::from_length(mm(x))),
            spacing.map(|s| AxisSpacing::from_length(mm(s))),
            direction,
        )
        .expect("invertible direction")
    };
    let middle = SHAPE.map(|n| (count(n) - 1.0) / 2.0);
    let world = |frame: &AffineGridFrame<f64, 3>, index: [f64; 3]| {
        frame
            .position_from_index(index)
            .map(|x| x.length().in_unit::<Millimeter>())
    };
    let shift = world(&place([0.0; 3]), middle);
    let frame = place(core::array::from_fn(|axis| CENTRE[axis] - shift[axis]));
    let mut values = Vec::with_capacity(SHAPE.iter().product());
    for k in 0..SHAPE[2] {
        for j in 0..SHAPE[1] {
            for i in 0..SHAPE[0] {
                values.push(RADIUS - distance(world(&frame, [i, j, k].map(count))));
            }
        }
    }
    (frame, values)
}

fn distance(point: [f64; 3]) -> f64 {
    radial(point).1
}

/// Unit direction from the centre to `point`, and its distance.
fn radial(point: [f64; 3]) -> ([f64; 3], f64) {
    let offset: [f64; 3] = core::array::from_fn(|axis| point[axis] - CENTRE[axis]);
    let length = offset.iter().map(|x| x * x).sum::<f64>().sqrt();
    (offset.map(|x| x / length), length)
}

fn extract(field: &SampledField<'_, f64, AffineGridFrame<f64, 3>>) -> IndexedMesh<f64> {
    marching_cubes(field, &IsoSurfaceOptions::new(0.0)).expect("finite iso-value")
}

/// The normal of a level set transforms with the inverse transpose of the map.
/// Carrying it with the direction itself is right for a rotation, and is off by
/// up to the shear angle here.
#[test]
fn a_sheared_ball_is_closed_with_radial_normals() {
    let tilt = 25.0_f64.to_radians();
    let shear = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, tilt.sin()],
        [0.0, 0.0, tilt.cos()],
    ];
    let mirrored = shear.map(|[x, y, z]| [-x, y, z]);
    for direction in [shear, mirrored] {
        let (frame, values) = ball(direction);
        let field = SampledField::x_fastest(&values, frame).expect("one value per node");
        let mesh = extract(&field);
        assert_eq!(topology(&mesh), (true, 2));
        for (_, vertex) in mesh.vertices.iter() {
            let point = [vertex.position.x, vertex.position.y, vertex.position.z];
            let (outward, length) = radial(point);
            assert!((length - RADIUS).abs() < 0.05, "vertex at radius {length}");
            let normal = [vertex.normal.x, vertex.normal.y, vertex.normal.z];
            let cosine: f64 = outward.iter().zip(normal).map(|(a, b)| a * b).sum();
            assert!(cosine > 0.995, "normal {normal:?} at {point:?}: {cosine}");
        }
        for [a, b, c] in face_points(&mesh) {
            let edge = |p: [f64; 3]| -> [f64; 3] { core::array::from_fn(|i| p[i] - a[i]) };
            let (u, v) = (edge(b), edge(c));
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let outward = radial(a).0;
            let side: f64 = cross.iter().zip(outward).map(|(x, y)| x * y).sum();
            assert!(side > 0.0, "face at {a:?} is wound inward");
        }
    }
}

/// A checkerboard has no gradient at its inner nodes, so normals fall back to
/// the edge that is crossed. Its direction column need not be a unit vector.
#[test]
fn normals_are_unit_vectors_where_the_gradient_vanishes() {
    let shape = [6; 3];
    let values: Vec<f64> = (0..216)
        .map(|i| f64::from(u8::from((i / 36 + i / 6 % 6 + i % 6) % 2 == 0)) - 0.5)
        .collect();
    let mm = Length::<f64>::from_unit::<Millimeter>;
    for direction in [
        [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.4], [0.0, 0.0, 1.0]],
    ] {
        let frame = AffineGridFrame::try_new(
            shape,
            [WorldPosition::from_length(mm(0.0)); 3],
            [AxisSpacing::from_length(mm(1.0)); 3],
            direction,
        )
        .expect("invertible direction");
        let mesh = extract(&SampledField::x_fastest(&values, frame).expect("one value per node"));
        assert!(mesh.face_count() > 0);
        for (_, vertex) in mesh.vertices.iter() {
            let normal = [vertex.normal.x, vertex.normal.y, vertex.normal.z];
            let length = normal.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!((length - 1.0).abs() < 1e-12, "normal {normal:?}: {length}");
        }
    }
}

/// A rotation gives the same mesh through either frame, bit for bit.
#[test]
fn an_orthonormal_direction_extracts_identically_through_both_frames() {
    let options = IsoSurfaceOptions::new(0.25);
    let shape = [6, 5, 7];
    let values: Vec<f64> = (0..shape.iter().product())
        .map(|i: usize| f64::from(u32::try_from(i * i * 7 % 31).expect("small")) / 31.0)
        .collect();
    for direction in [ROTATION, MIRROR] {
        let exact = frame(shape, [3.0, -7.0, 11.0], [0.5, 0.75, 2.0], direction);
        let general = AffineGridFrame::from(exact);
        let a: IndexedMesh<f64> = marching_cubes(
            &SampledField::x_fastest(&values, exact).expect("layout"),
            &options,
        )
        .expect("finite");
        let b: IndexedMesh<f64> = marching_cubes(
            &SampledField::x_fastest(&values, general).expect("layout"),
            &options,
        )
        .expect("finite");
        assert!(a.face_count() > 0);
        assert_eq!(a.face_count(), b.face_count());
        for ((_, left), (_, right)) in a.vertices.iter().zip(b.vertices.iter()) {
            assert_eq!(left.position, right.position);
            assert_eq!(left.normal, right.normal);
        }
    }
}
