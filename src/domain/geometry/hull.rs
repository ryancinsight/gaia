//! 2-D convex hull computation using Andrew's monotone-chain algorithm.

use eunomia::NumericElement;
use leto::geometry::Point2;

use crate::domain::core::scalar::Scalar;

/// Compute the counter-clockwise 2-D convex hull of `points` using Andrew's
/// monotone-chain algorithm.
///
/// Non-finite coordinates (`NaN`, `±∞`) and exact duplicates are filtered out
/// before sorting deterministically via IEEE 754 total order. Collinear
/// interior boundary vertices are omitted.
///
/// # Example
///
/// ```
/// use gaia::domain::geometry::hull::convex_hull_2d;
/// use leto::geometry::Point2;
///
/// let pts = [
///     Point2::new(0.0_f64, 0.0),
///     Point2::new(2.0, 0.0),
///     Point2::new(1.0, 0.5),
///     Point2::new(2.0, 2.0),
///     Point2::new(0.0, 2.0),
/// ];
/// let hull = convex_hull_2d(&pts);
/// assert_eq!(hull.len(), 4);
/// ```
#[must_use]
pub fn convex_hull_2d<T: Scalar>(points: &[Point2<T>]) -> Vec<Point2<T>> {
    let zero = <T as NumericElement>::ZERO;
    let mut pts: Vec<Point2<T>> = points
        .iter()
        .copied()
        .filter(|p| <T as NumericElement>::is_finite(p.x) && <T as NumericElement>::is_finite(p.y))
        .collect();
    pts.sort_by(|a, b| Scalar::total_cmp(&a.x, &b.x).then_with(|| Scalar::total_cmp(&a.y, &b.y)));
    pts.dedup_by(|a, b| a.x == b.x && a.y == b.y);
    if pts.len() <= 2 {
        return pts;
    }
    let cross = |o: Point2<T>, a: Point2<T>, b: Point2<T>| {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    };
    let mut lower: Vec<Point2<T>> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= zero {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Point2<T>> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= zero {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_with_interior_collinear_dups_and_non_finite() {
        let pts = [
            Point2::new(0.0_f64, 0.0),
            Point2::new(1.0, 0.0),
            Point2::new(2.0, 0.0),
            Point2::new(2.0, 0.0),
            Point2::new(2.0, 2.0),
            Point2::new(1.0, 1.0),
            Point2::new(0.0, 2.0),
            Point2::new(f64::NAN, 0.0),
            Point2::new(0.0, f64::INFINITY),
        ];
        let hull = convex_hull_2d(&pts);
        assert_eq!(
            hull,
            vec![
                Point2::new(0.0, 0.0),
                Point2::new(2.0, 0.0),
                Point2::new(2.0, 2.0),
                Point2::new(0.0, 2.0),
            ]
        );
    }

    #[test]
    fn handles_small_inputs() {
        assert!(convex_hull_2d::<f64>(&[]).is_empty());
        let one = [Point2::new(1.0_f32, 2.0)];
        assert_eq!(convex_hull_2d(&one), one);
        let two = [Point2::new(2.0_f64, 0.0), Point2::new(0.0, 0.0)];
        assert_eq!(
            convex_hull_2d(&two),
            vec![Point2::new(0.0, 0.0), Point2::new(2.0, 0.0)]
        );
    }
}
