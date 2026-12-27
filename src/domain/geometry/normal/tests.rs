use super::{
    average_normal, newell_normal, normal_weighted_by_angle, triangle_cross, triangle_normal,
};
use crate::domain::core::length_unit::MeshPoint3;
use crate::domain::core::scalar::Scalar;
use aequitas::systems::si::quantities::Angle;
use leto::geometry::{Point3, Vector3};

fn unit_z<T: Scalar>() -> Vector3<T> {
    Vector3::new(T::from_int(0), T::from_int(0), T::from_int(1))
}

/// A triangle with base `size` and altitude `size · thickness`.
fn needle<T: Scalar>(size: T, thickness: T) -> [Point3<T>; 3] {
    let zero = T::from_int(0);
    [
        Point3::new(zero, zero, zero),
        Point3::new(size, zero, zero),
        Point3::new(size / T::from_int(2), size * thickness, zero),
    ]
}

/// The altitude decides relative to the longest edge, in any unit of length
/// and from any corner. `base = 1`, so the condition is `altitude > 4 ε`.
fn degeneracy_ignores_scale_and_order<T: Scalar>(exponents: core::ops::RangeInclusive<i32>) {
    for exponent in exponents {
        let size = <T as Scalar>::from_f64(2.0_f64.powi(exponent));
        for (ulps, valid) in [
            (1 << 20, true),
            (5, true),
            (4, false),
            (1, false),
            (0, false),
        ] {
            let [a, b, c] = needle(size, T::from_int(ulps) * T::EPSILON);
            for corners in [[a, b, c], [b, c, a], [c, a, b]] {
                let [a, b, c] = &corners;
                let expected = valid.then(unit_z::<T>);
                assert_eq!(
                    triangle_normal(a, b, c),
                    expected,
                    "{ulps} ε at 2^{exponent}"
                );
                assert_eq!(triangle_normal(a, c, b), expected.map(|normal| -normal));
                let [a, b, c] = [a, b, c].map(|p| MeshPoint3::from_array(*p.as_array()));
                assert_eq!(triangle_cross(&a, &b, &c).is_some(), valid);
                assert_eq!(newell_normal(&corners).is_some(), ulps > 0);
            }
        }
    }
}

#[test]
fn degeneracy_ignores_the_unit_of_length() {
    // Down to 1e-15 units, up to 1e15.
    degeneracy_ignores_scale_and_order::<f32>(-30..=50);
    degeneracy_ignores_scale_and_order::<f64>(-300..=300);
}

/// The equilateral faces of the issue: below an edge of 0.0034 units an `f32`
/// one had no normal, below 3.4e-5 an `f64` one.
fn equilateral_faces_have_normals<T: Scalar>() {
    for length in [1e-2, 1e-3, 1e-4, 1e-5, 1e-9] {
        let at = |x: f64, y: f64| {
            Point3::new(
                <T as Scalar>::from_f64(x * length),
                <T as Scalar>::from_f64(y * length),
                T::from_int(0),
            )
        };
        let corners = [at(0.0, 0.0), at(1.0, 0.0), at(0.5, 0.75_f64.sqrt())];
        let [a, b, c] = &corners;
        assert_eq!(triangle_normal(a, b, c), Some(unit_z()), "edge {length}");
        assert_eq!(newell_normal(&corners), Some(unit_z()), "edge {length}");
    }
}

#[test]
fn small_faces_have_normals() {
    equilateral_faces_have_normals::<f32>();
    equilateral_faces_have_normals::<f64>();
}

/// Collinear corners at oblique positions, whose cross product is not zero but
/// rounding error.
#[test]
fn collinear_corners_have_no_normal() {
    for (s, t) in [(0.1, 0.7), (0.3, 0.6), (1.7, 2.9), (-0.9, 0.2)] {
        let at = |x: f64| Point3::new(0.1 + 0.3 * x, 0.7 * x, 5.3 - 0.9 * x);
        let corners = [at(0.0), at(s), at(t)];
        let [a, b, c] = &corners;
        assert_eq!(triangle_normal(a, b, c), None, "{s} {t}");
        assert_eq!(newell_normal(&corners), None, "{s} {t}");
    }
}

fn sums_of_normals_cancel_relative_to_their_terms<T: Scalar>() {
    let (zero, one) = (T::from_int(0), T::from_int(1));
    let up = unit_z::<T>();
    let tilted = Vector3::new(T::from_int(3), zero, T::from_int(4)) / T::from_int(5);
    let tiny = T::EPSILON * T::EPSILON;

    assert_eq!(average_normal([].iter()), None::<Vector3<T>>);
    assert_eq!(average_normal([up, -up].iter()), None);
    assert_eq!(average_normal([tilted, up, -tilted, -up].iter()), None);
    assert_eq!(average_normal([up * tiny].iter()), Some(up));
    // Two normals almost opposite leave a small sum with a clear direction.
    let near = Vector3::new(T::from_int(64) * T::EPSILON, zero, -one);
    let across = average_normal([up, near].iter());
    assert_eq!(across, Some(Vector3::new(one, zero, zero)));

    // The tip of a needle has a normal, however small its angle.
    let weighted = |faces: &[(Vector3<T>, T)]| {
        let faces = faces.iter();
        normal_weighted_by_angle(faces.map(|&(normal, angle)| (normal, Angle::from_base(angle))))
    };
    assert_eq!(weighted(&[(up, tiny)]), Some(up));
    assert_eq!(weighted(&[(up, one), (-up, one)]), None);
    assert_eq!(weighted(&[(up, zero)]), None);
}

#[test]
fn sums_of_normals_cancel_relative_to_their_length() {
    sums_of_normals_cancel_relative_to_their_terms::<f32>();
    sums_of_normals_cancel_relative_to_their_terms::<f64>();
}
