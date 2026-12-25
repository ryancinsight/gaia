//! Shared provider boundary; return only a determinant sign to public wrappers.
//!
//! Keep legacy nonfinite-input behavior separate from the finite exactness
//! repair (GAIA-027). Such inputs still take the same expansion calls and
//! converters; this change adds no error variant, precondition or panic.

use super::exact;
use geometry_predicates as gp;

#[inline]
pub(crate) fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    let points = [a, b, c];
    if exact::expansion_range(&points) || !exact::finite(&points) {
        gp::orient2d(a, b, c)
    } else {
        exact::orient2d(points)
    }
}

#[inline]
pub(crate) fn orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let points = [a, b, c, d];
    if exact::expansion_range(&points) || !exact::finite(&points) {
        gp::orient3d(a, b, c, d)
    } else {
        exact::orient3d(points)
    }
}

#[inline]
pub(crate) fn incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let points = [a, b, c, d];
    if exact::expansion_range(&points) || !exact::finite(&points) {
        gp::incircle(a, b, c, d)
    } else {
        exact::incircle(points)
    }
}

/// Sign of the dot product `(a - p)·(b - p)`.
///
/// The sum of two products of coordinate differences has the form of the 2-D
/// orientation determinant, so Shewchuk's stage-A bound for that determinant
/// decides all but the nearly perpendicular configurations. If the four
/// differences are exact there, the dot product *is* an orientation
/// determinant, of `(dx_a, dy_a)` and `(-dy_b, dx_b)` about the origin.
/// Otherwise the integer path evaluates it.
#[inline]
pub(crate) fn dot2d(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    /// `(3 + 16ε)ε` with `ε = 2⁻⁵³` (Shewchuk 1997, `ccwerrboundA`).
    const RELATIVE_ERROR: f64 = 3.330_669_073_875_471_6e-16;

    /// Whether the rounded difference `d` of `x` and `y` has no error.
    fn exact(x: f64, y: f64, d: f64) -> bool {
        let y_virtual = x - d;
        let x_virtual = d + y_virtual;
        x - x_virtual == 0.0 && y_virtual - y == 0.0
    }

    let points = [a, b, p];
    if !exact::finite(&points) {
        return f64::NAN;
    }
    let (ax, ay) = (a[0] - p[0], a[1] - p[1]);
    let (bx, by) = (b[0] - p[0], b[1] - p[1]);
    if exact::expansion_range(&points) {
        let products = [ax * bx, ay * by];
        let dot = products[0] + products[1];
        if dot.abs() > RELATIVE_ERROR * (products[0].abs() + products[1].abs()) {
            return dot;
        }
    }
    if exact(a[0], p[0], ax)
        && exact(a[1], p[1], ay)
        && exact(b[0], p[0], bx)
        && exact(b[1], p[1], by)
    {
        orient2d([ax, ay], [-by, bx], [0.0, 0.0])
    } else {
        exact::dot2d(points)
    }
}

#[inline]
pub(crate) fn insphere(
    first: [f64; 3],
    second: [f64; 3],
    third: [f64; 3],
    fourth: [f64; 3],
    query: [f64; 3],
) -> f64 {
    let points = [first, second, third, fourth, query];
    if exact::expansion_range(&points) || !exact::finite(&points) {
        gp::insphere(first, second, third, fourth, query)
    } else {
        exact::insphere(points)
    }
}
