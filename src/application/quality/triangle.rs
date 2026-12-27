//! Per-triangle quality measurements.
//!
//! ## DRY / SSOT note
//!
//! All angle-based metrics (`min_interior_angle`, `max_interior_angle`,
//! `equiangle_skewness`)
//! delegate to the private `triangle_angles` helper which computes the three
//! interior angles **exactly once** per triangle.  Previously each function
//! recomputed the same six normalized edge vectors independently.

use crate::domain::core::scalar::{Point3r, Scalar};
use aequitas::systems::si::quantities::Angle;
use eunomia::{NumericElement, RealField};

// ── Private helper ─────────────────────────────────────────────────────────────

/// Compute the three interior angles of the triangle `(a, b, c)` in radians.
///
/// Returns `[angle_at_a, angle_at_b, angle_at_c]`.
///
/// Uses clamped `acos` to guard against floating-point values outside `[-1, 1]`
/// produced by roundoff. Degenerate triangles return `[NaN; 3]` because at
/// least one angle is undefined.
///
/// # Theorem — Interior Angle Sum
///
/// For a non-degenerate Euclidean triangle, the three interior angles sum to
/// exactly π radians.  The implementation derives all three angles from the
/// same three edge vectors, so the computed values share one geometric source
/// of truth; tests assert the π-sum and equilateral angle contracts within a
/// bounded floating-point tolerance.
#[inline]
pub(crate) fn triangle_angles<T: Scalar>(
    a: &leto::geometry::Point3<T>,
    b: &leto::geometry::Point3<T>,
    c: &leto::geometry::Point3<T>,
) -> [T; 3] {
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;

    let lab = ab.norm();
    let lac = ac.norm();
    let lbc = bc.norm();

    if lab <= <T as NumericElement>::ZERO
        || lac <= <T as NumericElement>::ZERO
        || lbc <= <T as NumericElement>::ZERO
    {
        return [<T as NumericElement>::NAN; 3];
    }

    let angle = |dot: T, lhs_len: T, rhs_len: T| -> T {
        (dot / (lhs_len * rhs_len))
            .clamp(-<T as NumericElement>::ONE, <T as NumericElement>::ONE)
            .acos()
    };

    [
        angle(ab.dot(ac), lab, lac),     // angle at A
        angle((-ab).dot(bc), lab, lbc),  // angle at B
        angle((-ac).dot(-bc), lac, lbc), // angle at C
    ]
}

// ── Public API ─────────────────────────────────────────────────────────────────

/// Triangle aspect ratio: `longest_edge / shortest_altitude`; see
/// [`aspect_ratio`].
#[inline]
#[must_use]
pub(crate) fn aspect_ratio_native<T: Scalar>(
    a: &leto::geometry::Point3<T>,
    b: &leto::geometry::Point3<T>,
    c: &leto::geometry::Point3<T>,
) -> T {
    let ab = b - a;
    let bc = c - b;
    let ca = a - c;
    let edges = [ab.norm(), bc.norm(), ca.norm()];
    let longest = edges
        .iter()
        .copied()
        .fold(<T as NumericElement>::ZERO, T::max_scalar);
    // ab already computed — reuse for cross product to avoid a second subtraction.
    let area_twice = ab.cross(-ca).norm();

    // Compare the area against a scale-relative bound.  An absolute epsilon
    // incorrectly classifies valid micro-scale or macro-scale triangles.
    let scale = longest * longest;
    if longest <= <T as NumericElement>::ZERO || area_twice <= <T as RealField>::EPSILON * scale {
        return <T as NumericElement>::INFINITY; // Degenerate
    }

    let shortest_alt = area_twice / longest;
    longest / shortest_alt
}

/// Smallest interior angle of a triangle, NaN if two corners coincide.
///
/// # Example
///
/// ```
/// use aequitas::systems::si::{quantities::Angle, units::Degree};
/// use gaia::application::quality::triangle::min_interior_angle;
/// use leto::geometry::Point3;
///
/// let corners = [[0.0_f64, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(Point3::from);
/// let [a, b, c] = &corners;
/// assert!(min_interior_angle(a, b, c) > Angle::from_unit::<Degree>(44.9));
/// ```
#[inline]
#[must_use]
pub fn min_interior_angle<T: Scalar>(
    a: &leto::geometry::Point3<T>,
    b: &leto::geometry::Point3<T>,
    c: &leto::geometry::Point3<T>,
) -> Angle<T> {
    let [a0, a1, a2] = triangle_angles(a, b, c);
    Angle::from_base(a0.min(a1).min(a2))
}

/// Largest interior angle of a triangle, NaN if two corners coincide.
#[inline]
#[must_use]
pub fn max_interior_angle<T: Scalar>(
    a: &leto::geometry::Point3<T>,
    b: &leto::geometry::Point3<T>,
    c: &leto::geometry::Point3<T>,
) -> Angle<T> {
    let [a0, a1, a2] = triangle_angles(a, b, c);
    Angle::from_base(a0.max(a1).max(a2))
}

/// Equiangle skewness: measures deviation from equilateral.
///
/// Range: 0 (equilateral) → 1 (degenerate).
///
/// Computed from a single `triangle_angles` call — min and max are
/// both extracted from the same `[f64; 3]` array, avoiding the prior 2×
/// angle computation overhead.
#[inline]
#[must_use]
pub(crate) fn equiangle_skewness_native<T: Scalar>(
    a: &leto::geometry::Point3<T>,
    b: &leto::geometry::Point3<T>,
    c: &leto::geometry::Point3<T>,
) -> T {
    let ideal = <T as RealField>::PI / T::from_int(3); // 60° for equilateral triangle
    let angles = triangle_angles(a, b, c);
    let max_a = angles
        .iter()
        .copied()
        .fold(-<T as NumericElement>::INFINITY, T::max_scalar);
    let min_a = angles
        .iter()
        .copied()
        .fold(<T as NumericElement>::INFINITY, |lhs, rhs| {
            lhs.min_scalar(rhs)
        });

    let skew_max = (max_a - ideal) / (<T as RealField>::PI - ideal);
    let skew_min = (ideal - min_a) / ideal;

    if skew_max.is_nan() || skew_min.is_nan() {
        <T as NumericElement>::NAN
    } else {
        skew_max.max_scalar(skew_min)
    }
}

/// Edge length ratio: `shortest_edge / longest_edge`.
///
/// 1.0 = all edges equal, approaching 0 = bad quality.
#[inline]
#[must_use]
pub(crate) fn edge_length_ratio_native<T: Scalar>(
    a: &leto::geometry::Point3<T>,
    b: &leto::geometry::Point3<T>,
    c: &leto::geometry::Point3<T>,
) -> T {
    let edges = [(b - a).norm(), (c - b).norm(), (a - c).norm()];
    let shortest = edges
        .iter()
        .copied()
        .fold(<T as NumericElement>::INFINITY, |lhs, rhs| {
            lhs.min_scalar(rhs)
        });
    let longest = edges.iter().copied().fold(
        <T as NumericElement>::ZERO,
        eunomia::NumericElement::max_scalar,
    );

    if longest <= <T as NumericElement>::ZERO {
        return <T as NumericElement>::ZERO;
    }

    shortest / longest
}

/// Triangle aspect ratio: `longest_edge / shortest_altitude`, which is
/// `L_max² / (2 A)` for the area `A`.
///
/// The least value is that of an equilateral triangle, `2/√3 ≈ 1.1547`, and a
/// degenerate triangle has infinity. This is the scale of
/// [`QualityThresholds::max_aspect_ratio`](super::validation::QualityThresholds::max_aspect_ratio).
/// Other tools normalize it to 1; [`verdict_aspect_ratio`] is one such metric.
#[inline]
#[must_use]
pub fn aspect_ratio(a: &Point3r, b: &Point3r, c: &Point3r) -> f64 {
    aspect_ratio_native(a, b, c)
}

/// Triangle aspect ratio as defined by the Verdict library, which `ParaView`
/// and Cubit use: `L_max (L₀ + L₁ + L₂) / (4√3 A)`.
///
/// That is the longest edge over the radius of the inscribed circle, divided by
/// its value `2√3` for an equilateral triangle, which therefore has 1. A
/// degenerate triangle has infinity. (C. J. Stimpson et al., "The Verdict
/// Geometric Quality Library", SAND2007-1751.)
///
/// The ratio to [`aspect_ratio`] is `(L₀ + L₁ + L₂) / (2√3 L_max)`. It is not
/// constant: it falls from 0.866 for an equilateral triangle to 0.577 for a
/// needle. A limit for one is therefore no limit for the other.
///
/// # Example
///
/// ```
/// use gaia::application::quality::triangle::verdict_aspect_ratio;
/// use leto::geometry::Point3;
///
/// let (a, b) = (Point3::new(0.0_f64, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0));
/// let equilateral = Point3::new(0.5, 0.75_f64.sqrt(), 0.0);
/// assert!((verdict_aspect_ratio(&a, &b, &equilateral) - 1.0).abs() < 1e-15);
/// ```
#[inline]
#[must_use]
pub fn verdict_aspect_ratio<T: Scalar>(
    a: &leto::geometry::Point3<T>,
    b: &leto::geometry::Point3<T>,
    c: &leto::geometry::Point3<T>,
) -> T {
    let ratio = aspect_ratio_native(a, b, c);
    if !ratio.is_finite() {
        return ratio;
    }
    let edges = [(b - a).norm(), (c - b).norm(), (a - c).norm()];
    let longest = edges[0].max_scalar(edges[1]).max_scalar(edges[2]);
    let perimeter = edges[0] + edges[1] + edges[2];
    ratio * (perimeter / longest) / T::from_int(12).sqrt()
}

/// Minimum interior angle of a triangle (in radians).
#[deprecated(
    since = "0.14.0",
    note = "use min_interior_angle, which returns an Angle"
)]
#[inline]
#[must_use]
pub fn min_angle(a: &Point3r, b: &Point3r, c: &Point3r) -> f64 {
    min_interior_angle(a, b, c).into_base()
}

/// Maximum interior angle of a triangle (in radians).
#[deprecated(
    since = "0.14.0",
    note = "use max_interior_angle, which returns an Angle"
)]
#[inline]
#[must_use]
pub fn max_angle(a: &Point3r, b: &Point3r, c: &Point3r) -> f64 {
    max_interior_angle(a, b, c).into_base()
}

/// Equiangle skewness: deviation from an equilateral triangle.
#[inline]
#[must_use]
pub fn equiangle_skewness(a: &Point3r, b: &Point3r, c: &Point3r) -> f64 {
    equiangle_skewness_native(a, b, c)
}

/// Edge length ratio: `shortest_edge / longest_edge`.
#[inline]
#[must_use]
pub fn edge_length_ratio(a: &Point3r, b: &Point3r, c: &Point3r) -> f64 {
    edge_length_ratio_native(a, b, c)
}

// ── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::core::scalar::Point3r;

    fn equilateral() -> (Point3r, Point3r, Point3r) {
        use std::f64::consts::SQRT_2;
        let s = SQRT_2;
        (
            Point3r::new(0.0, 0.0, 0.0),
            Point3r::new(1.0, 0.0, 0.0),
            Point3r::new(
                0.5,
                s * 0.5 * std::f64::consts::FRAC_1_SQRT_2 * 2.0_f64.sqrt(),
                0.0,
            ),
        )
    }

    /// `triangle_angles` sums to π for an equilateral triangle.
    #[test]
    fn triangle_angles_sum_to_pi_for_equilateral() {
        let (a, b, c) = equilateral();
        let angles = triangle_angles(&a, &b, &c);
        let sum: f64 = angles.iter().sum();
        assert!(
            (sum - std::f64::consts::PI).abs() < 1e-10,
            "angle sum {sum} should be π"
        );
    }

    /// Equilateral triangle has all angles equal to π/3.
    #[test]
    fn triangle_angles_equilateral_all_sixty_degrees() {
        let a = Point3r::new(0.0, 0.0, 0.0);
        let b = Point3r::new(1.0, 0.0, 0.0);
        let c = Point3r::new(0.5, (3.0_f64).sqrt() / 2.0, 0.0);
        let [a0, a1, a2] = triangle_angles(&a, &b, &c);
        let sixty = std::f64::consts::PI / 3.0;
        assert!((a0 - sixty).abs() < 1e-10, "angle at A = {a0}");
        assert!((a1 - sixty).abs() < 1e-10, "angle at B = {a1}");
        assert!((a2 - sixty).abs() < 1e-10, "angle at C = {a2}");
    }

    /// The smallest and the largest angle agree for equilateral triangle.
    #[test]
    fn min_max_angle_consistent_equilateral() {
        let a = Point3r::new(0.0, 0.0, 0.0);
        let b = Point3r::new(1.0, 0.0, 0.0);
        let c = Point3r::new(0.5, (3.0_f64).sqrt() / 2.0, 0.0);
        let sixty = std::f64::consts::PI / 3.0;
        assert!((min_interior_angle(&a, &b, &c).into_base() - sixty).abs() < 1e-10);
        assert!((max_interior_angle(&a, &b, &c).into_base() - sixty).abs() < 1e-10);
    }

    /// Equiangle skewness of equilateral triangle is ~0.
    #[test]
    fn skewness_zero_for_equilateral() {
        let a = Point3r::new(0.0, 0.0, 0.0);
        let b = Point3r::new(1.0, 0.0, 0.0);
        let c = Point3r::new(0.5, (3.0_f64).sqrt() / 2.0, 0.0);
        assert!(
            equiangle_skewness(&a, &b, &c).abs() < 1e-10,
            "skewness of equilateral should be ~0"
        );
    }

    /// The least aspect ratio is `2/√3`, not 1.
    #[test]
    fn aspect_ratio_of_an_equilateral_triangle() {
        let a = Point3r::new(0.0, 0.0, 0.0);
        let b = Point3r::new(1.0, 0.0, 0.0);
        let c = Point3r::new(0.5, (3.0_f64).sqrt() / 2.0, 0.0);
        let ar = aspect_ratio(&a, &b, &c);
        assert!((ar - 2.0 / 3.0_f64.sqrt()).abs() < 1e-15, "{ar}");
    }

    /// Closed forms of Verdict's metric, `L_max / (2√3 r)` with the inscribed
    /// radius `r`: the 3-4-5 triangle has `r = 1`, the right isosceles one
    /// `r = 1 − 1/√2`. The needle has edges 1, 1 and 1/1000.
    #[test]
    fn verdict_aspect_ratio_matches_closed_forms() {
        fn check<T: Scalar>() {
            let point = |x: f64, y: f64| {
                let [x, y] = [x, y].map(<T as Scalar>::from_f64);
                leto::geometry::Point3::new(x, y, T::from_int(0))
            };
            let half_apex = (0.5_f64 / 1000.0).asin();
            for (corners, expected) in [
                ([(0.0, 0.0), (2.0, 0.0), (1.0, 3.0_f64.sqrt())], 1.0),
                ([(0.0, 0.0), (3.0, 0.0), (0.0, 4.0)], 5.0 / 12.0_f64.sqrt()),
                (
                    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
                    (1.0 + 2.0_f64.sqrt()) / 3.0_f64.sqrt(),
                ),
                (
                    [(0.0, 0.0), (0.001, 0.0), (0.0005, half_apex.cos())],
                    2.001 / (2.0 * 3.0_f64.sqrt() * 0.001 * half_apex.cos()),
                ),
            ] {
                let [a, b, c] = corners.map(|(x, y)| point(x, y));
                for [a, b, c] in [[a, b, c], [b, c, a], [c, b, a]] {
                    let ratio = verdict_aspect_ratio(&a, &b, &c).to_f64();
                    let tolerance = 4000.0 * T::EPSILON.to_f64() * expected;
                    assert!((ratio - expected).abs() <= tolerance, "{ratio} {expected}");
                }
            }
            let corner = point(0.0, 0.0);
            for third in [point(2.0, 0.0), corner] {
                let flat = verdict_aspect_ratio(&corner, &corner, &third);
                assert!(flat.to_f64().is_infinite());
            }
        }
        check::<f32>();
        check::<f64>();
    }

    /// Edge length ratio of equilateral triangle is 1.0.
    #[test]
    fn edge_ratio_equilateral_is_one() {
        let a = Point3r::new(0.0, 0.0, 0.0);
        let b = Point3r::new(1.0, 0.0, 0.0);
        let c = Point3r::new(0.5, (3.0_f64).sqrt() / 2.0, 0.0);
        assert!((edge_length_ratio(&a, &b, &c) - 1.0).abs() < 1e-10);
    }

    /// Degenerate (zero-area) triangle returns INFINITY for aspect ratio.
    #[test]
    fn degenerate_aspect_ratio_is_infinity() {
        let a = Point3r::new(0.0, 0.0, 0.0);
        let b = Point3r::new(1.0, 0.0, 0.0);
        let c = Point3r::new(2.0, 0.0, 0.0); // collinear
        assert!(aspect_ratio(&a, &b, &c).is_infinite());
    }

    /// Degenerate angle geometry returns NaN because collinear duplicate points
    /// do not define all three interior angles.
    #[test]
    fn degenerate_triangle_angles_are_nan() {
        let a = Point3r::new(0.0, 0.0, 0.0);
        let b = Point3r::new(0.0, 0.0, 0.0);
        let c = Point3r::new(1.0, 0.0, 0.0);
        let angles = triangle_angles(&a, &b, &c);
        assert!(angles.iter().all(|angle| angle.is_nan()));
    }
}
