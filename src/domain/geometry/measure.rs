//! Area and volume measurements — generic over scalar precision `T: Scalar`.

use crate::domain::core::scalar::Scalar;
use leto::geometry::Point3;

mod range;

/// Unsigned area of the stored triangle, including thin faces whose normal
/// is ill-conditioned. Recover from the original vertices if the rounded
/// cross product is unresolved or overflows.
///
/// # Examples
///
/// ```
/// use gaia::domain::geometry::measure::triangle_area;
/// use leto::geometry::Point3;
/// let leg = 2_f32.powi(64);
/// let origin = Point3::new(0., 0., 0.);
/// let right = Point3::new(leg, 0., 0.);
/// let top = Point3::new(0., leg, 0.);
/// assert_eq!(triangle_area(&origin, &right, &top), 2_f32.powi(127));
/// ```
#[inline]
pub fn triangle_area<T: Scalar>(a: &Point3<T>, b: &Point3<T>, c: &Point3<T>) -> T {
    let ab = b - a;
    let ac = c - a;
    let doubled = ab.cross(ac).norm();
    // Each signed product has two rounded edge differences, a product
    // and a final subtraction. In round-to-nearest, with u = EPSILON/2,
    // the sum of absolute component errors is at most gamma_4 times
    // the sum of the six unsigned products (apart from underflow).
    // Their sum is bounded by ||ab||_1 ||ac||_1. Each computed extent
    // retains at least (1-u)^3 of its exact value, hence their product
    // retains (1-u)^7. Even allowing six rounding factors for the scaled
    // norm, gamma_4 (1+u)^6 < 8u (1-u)^7 for u <= 2^-24. MIN_POSITIVE
    // dominates the few least-subnormal additive errors. Overflow of
    // either the scale or the norm also selects recovery.
    // This selects an evaluation method, never a geometric tolerance.
    let extent = |edge: &[T; 3]| edge[0].abs() + edge[1].abs() + edge[2].abs();
    let scale = extent(ab.as_array()) * extent(ac.as_array());
    let bound = T::from_int(4) * T::EPSILON * scale + T::MIN_POSITIVE;
    if doubled > bound && doubled.is_finite() {
        doubled * <T as Scalar>::from_f64(0.5)
    } else {
        range::area(a, b, c, doubled)
    }
}

/// Signed volume of the tetrahedron between the origin and one triangle.
///
/// Formula: `V_i = (1/6) · v0 · (v1 × v2)`. Summed over all faces of a closed
/// mesh this gives the enclosed volume in exact arithmetic, but each term grows
/// with the cube of the distance from the origin. Use [`total_signed_volume`]
/// for a sum: it measures from a corner of the mesh.
#[inline]
pub fn signed_triangle_volume<T: Scalar>(a: &Point3<T>, b: &Point3<T>, c: &Point3<T>) -> T {
    a.coords().dot(b.coords().cross(*c.coords())) / T::from_int(6)
}

/// Six times the signed volume between `apex` and the triangle `(a, b, c)`.
///
/// Equal to `(a − r)·((b − r) × (c − r))`, which expands to this form because
/// every extra term holds `a − r` twice. The edges are short, so the rounding
/// error is proportional to the area of the triangle, not to `|a − r|³`.
#[inline]
fn six_signed_volume<T: Scalar>(
    apex: &Point3<T>,
    a: &Point3<T>,
    b: &Point3<T>,
    c: &Point3<T>,
) -> T {
    (a - apex).dot((b - a).cross(c - a))
}

/// Total surface area from an iterator of triangle vertex triples.
pub fn total_surface_area<'a, T: Scalar + 'a>(
    triangles: impl Iterator<Item = (&'a Point3<T>, &'a Point3<T>, &'a Point3<T>)>,
) -> T {
    triangles
        .map(|(a, b, c)| triangle_area(a, b, c))
        .fold(<T as eunomia::NumericElement>::ZERO, |acc, v| acc + v)
}

/// [`total_surface_area`] added in `f64`, and not rounded to `T`.
///
/// Each area is computed in `T`. For `f64` the sum is the same to the bit.
pub(crate) fn wide_surface_area<'a, T: Scalar + 'a>(
    triangles: impl Iterator<Item = (&'a Point3<T>, &'a Point3<T>, &'a Point3<T>)>,
) -> f64 {
    triangles.fold(0.0, |sum, (a, b, c)| {
        sum + <T as eunomia::NumericElement>::to_f64(triangle_area(a, b, c))
    })
}

/// Total signed volume from an iterator of triangle vertex triples.
///
/// Positive for outward-oriented closed meshes. By the divergence theorem the
/// volumes between any one point and the triangles add up to it, and that point
/// is the first corner of the first triangle here, so the result does not lose
/// digits with the distance of the mesh from the origin. Each term is computed
/// in `T`. They are added in `f64`, because a sum in `f32` drifts with the
/// number of terms: at 330 000 faces by `3e-5` of the volume instead of `1e-10`.
///
/// A surface with a boundary encloses nothing. Its sum is the volume of the
/// cone over it from that first corner.
pub fn total_signed_volume<'a, T: Scalar + 'a>(
    triangles: impl Iterator<Item = (&'a Point3<T>, &'a Point3<T>, &'a Point3<T>)>,
) -> T {
    <T as Scalar>::from_f64(wide_signed_volume(triangles))
}

/// [`total_signed_volume`] before it is rounded to `T`.
pub(crate) fn wide_signed_volume<'a, T: Scalar + 'a>(
    mut triangles: impl Iterator<Item = (&'a Point3<T>, &'a Point3<T>, &'a Point3<T>)>,
) -> f64 {
    let Some((apex, b, c)) = triangles.next() else {
        return 0.0;
    };
    // The first term is zero, unless a corner is not finite.
    let first = six_signed_volume(apex, apex, b, c);
    let six_volumes = triangles
        .map(|(a, b, c)| six_signed_volume(apex, a, b, c))
        .fold(
            <T as eunomia::NumericElement>::to_f64(first),
            |sum, term| sum + <T as eunomia::NumericElement>::to_f64(term),
        );
    six_volumes / 6.0
}
