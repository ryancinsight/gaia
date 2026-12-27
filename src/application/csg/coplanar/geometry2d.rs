//! 2-D point and AABB helpers.

#[cfg(test)]
use eunomia::NumericElement;

use crate::domain::core::scalar::Scalar;

/// 2-D AABB of a triangle: `[min_u, min_v, max_u, max_v]`.
#[inline]
pub(crate) fn aabb2<T: Scalar>(ax: T, ay: T, bx: T, by: T, cx: T, cy: T) -> [T; 4] {
    [
        ax.min_scalar(bx).min_scalar(cx),
        ay.min_scalar(by).min_scalar(cy),
        ax.max_scalar(bx).max_scalar(cx),
        ay.max_scalar(by).max_scalar(cy),
    ]
}

/// True if two 2-D AABBs intersect (inclusive boundary).
#[inline]
pub(crate) fn aabb_overlaps<T: Scalar>(a: &[T; 4], b: &[T; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// Unsigned area of a 2-D polygon via the shoelace formula.
#[cfg(test)]
#[inline]
pub(crate) fn polygon_area_2d<T: Scalar + std::ops::Neg<Output = T>>(poly: &[[T; 2]]) -> T {
    let n = poly.len();
    if n < 3 {
        return <T as NumericElement>::ZERO;
    }
    let mut sum = <T as NumericElement>::ZERO;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
    }
    <T as NumericElement>::abs(sum) * <T as Scalar>::from_f64(0.5)
}
