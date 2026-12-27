//! Area and volume measurements — generic over scalar precision `T: Scalar`.
//!
//! Corners are coordinates of a mesh, counted in its unit, and so the results are
//! areas and volumes in the square and cube of that unit.
//! [`LengthUnit::to_si`](crate::LengthUnit::to_si) converts them.

use crate::domain::core::length_unit::{MeshArea, MeshPoint3, MeshVolume};
use crate::domain::core::scalar::Scalar;
use aequitas::Quantity;
use leto::geometry::metric::{CrossProduct, VectorMetric};

/// The same number in `f64`, for a sum that must not drift.
#[inline]
fn widen<T: Scalar, D>(quantity: Quantity<T, D>) -> Quantity<f64, D> {
    Quantity::from_base(<T as eunomia::NumericElement>::to_f64(quantity.into_base()))
}

/// Area of a triangle.
#[inline]
pub fn triangle_area<T: Scalar>(
    a: &MeshPoint3<T>,
    b: &MeshPoint3<T>,
    c: &MeshPoint3<T>,
) -> MeshArea<T> {
    let ab = b - a;
    let ac = c - a;
    ab.cross(ac).norm() * <T as Scalar>::from_f64(0.5)
}

/// Signed volume of the tetrahedron between the origin and one triangle.
///
/// Formula: `V_i = (1/6) · v0 · (v1 × v2)`. Summed over all faces of a closed
/// mesh this gives the enclosed volume in exact arithmetic, but each term grows
/// with the cube of the distance from the origin. Use [`total_signed_volume`]
/// for a sum: it measures from a corner of the mesh.
#[inline]
pub fn signed_triangle_volume<T: Scalar>(
    a: &MeshPoint3<T>,
    b: &MeshPoint3<T>,
    c: &MeshPoint3<T>,
) -> MeshVolume<T> {
    a.coords().dot(b.coords().cross(*c.coords())) / T::from_int(6)
}

/// Six times the signed volume between `apex` and the triangle `(a, b, c)`.
///
/// Equal to `(a − r)·((b − r) × (c − r))`, which expands to this form because
/// every extra term holds `a − r` twice. The edges are short, so the rounding
/// error is proportional to the area of the triangle, not to `|a − r|³`.
#[inline]
fn six_signed_volume<T: Scalar>(
    apex: MeshPoint3<T>,
    a: MeshPoint3<T>,
    b: MeshPoint3<T>,
    c: MeshPoint3<T>,
) -> MeshVolume<T> {
    (a - apex).dot((b - a).cross(c - a))
}

/// Total surface area from an iterator of triangle vertex triples.
pub fn total_surface_area<T: Scalar>(
    triangles: impl Iterator<Item = [MeshPoint3<T>; 3]>,
) -> MeshArea<T> {
    triangles
        .map(|[a, b, c]| triangle_area(&a, &b, &c))
        .fold(MeshArea::default(), |acc, v| acc + v)
}

/// [`total_surface_area`] added in `f64`, and not rounded to `T`.
///
/// Each area is computed in `T`. For `f64` the sum is the same to the bit.
pub(crate) fn wide_surface_area<T: Scalar>(
    triangles: impl Iterator<Item = [MeshPoint3<T>; 3]>,
) -> MeshArea<f64> {
    triangles.fold(MeshArea::default(), |sum, [a, b, c]| {
        sum + widen(triangle_area(&a, &b, &c))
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
pub fn total_signed_volume<T: Scalar>(
    triangles: impl Iterator<Item = [MeshPoint3<T>; 3]>,
) -> MeshVolume<T> {
    wide_signed_volume(triangles).cast()
}

/// [`total_signed_volume`] before it is rounded to `T`.
pub(crate) fn wide_signed_volume<T: Scalar>(
    mut triangles: impl Iterator<Item = [MeshPoint3<T>; 3]>,
) -> MeshVolume<f64> {
    let Some([apex, b, c]) = triangles.next() else {
        return MeshVolume::default();
    };
    // The first term is zero, unless a corner is not finite.
    let first = six_signed_volume(apex, apex, b, c);
    let six_volumes: MeshVolume<f64> = triangles
        .map(|[a, b, c]| six_signed_volume(apex, a, b, c))
        .fold(widen(first), |sum, term| sum + widen(term));
    six_volumes / 6.0
}
