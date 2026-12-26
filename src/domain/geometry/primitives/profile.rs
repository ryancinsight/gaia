//! The plane profile that a sweep turns into a solid.
//!
//! A profile is a loop of points that bounds the section of the solid. Whether
//! it does, and on which side the section lies, are decided here with the exact
//! predicates, for [`LinearSweep`](super::LinearSweep) and
//! [`RevolutionSweep`](super::RevolutionSweep) alike.

use super::PrimitiveError;
use crate::application::delaunay::{Pslg, PslgValidationError};
use crate::domain::geometry::predicates::{orient_2d, Orientation};
use leto::geometry::Point2;

/// The way around `profile`, a loop whose last point joins its first.
///
/// The orientation is that of the corner at the lowest of the leftmost points.
/// Such a corner is convex, and in a simple polygon it is never straight, so
/// one exact predicate decides, where the sign of a computed area can be lost
/// to rounding.
///
/// # Errors
///
/// Returns [`PrimitiveError::TooFewSegments`] for fewer than three points, and
/// [`PrimitiveError::InvalidParam`] unless the loop is a simple polygon: finite
/// coordinates, no two points in the same place, and no two sides that share
/// more than a common end. Takes expected `O(n log n)` time.
pub(super) fn winding(profile: &[Point2<f64>]) -> Result<Orientation, PrimitiveError> {
    let count = profile.len();
    if count < 3 {
        return Err(PrimitiveError::TooFewSegments(count));
    }
    let mut outline = Pslg::with_capacity(count, count);
    let first = outline.add_vertex(profile[0].x, profile[0].y);
    let mut last = first;
    for point in &profile[1..] {
        let next = outline.add_vertex(point.x, point.y);
        outline.add_segment(last, next);
        last = next;
    }
    outline.add_segment(last, first);
    outline.validate().map_err(|reason| {
        let reason = describe(&reason, count);
        PrimitiveError::InvalidParam(format!("profile must be a simple polygon: {reason}"))
    })?;

    let lowest = (1..count).fold(0, |lowest, i| {
        let (p, q) = (&profile[i], &profile[lowest]);
        if (p.x, p.y) < (q.x, q.y) {
            i
        } else {
            lowest
        }
    });
    let before = if lowest == 0 { count } else { lowest } - 1;
    let after = if lowest + 1 == count { 0 } else { lowest + 1 };
    Ok(orient_2d(
        &profile[before],
        &profile[lowest],
        &profile[after],
    ))
}

/// Say what is wrong with a profile of `count` points in terms of these.
fn describe(reason: &PslgValidationError, count: usize) -> String {
    // Side `i` starts at point `i`.
    let side = |start: usize| {
        if start + 1 == count {
            format!("the side from point {start} back to point 0, which closes the profile")
        } else {
            format!("the side from point {start} to point {}", start + 1)
        }
    };
    match reason {
        PslgValidationError::IntersectingSegments { first, second } => {
            format!("{} meets {}", side(first.idx()), side(second.idx()))
        }
        PslgValidationError::CoincidentVertices { first, second } => {
            let (first, second) = (first.idx(), second.idx());
            format!("points {first} and {second} are in the same place")
        }
        PslgValidationError::NonFiniteVertex { vertex } => {
            format!("point {} is not finite", vertex.idx())
        }
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_name_the_points_of_the_profile() {
        let reason = |points: &[(f64, f64)]| {
            let profile: Vec<_> = points.iter().map(|&(x, y)| Point2::new(x, y)).collect();
            match winding(&profile) {
                Err(PrimitiveError::InvalidParam(reason)) => reason,
                other => panic!("expected an invalid profile, got {other:?}"),
            }
        };
        let closing = reason(&[(1.0, 0.0), (2.0, 1.0), (0.5, 2.0), (1.0, 3.0)]);
        assert_eq!(
            closing,
            "profile must be a simple polygon: the side from point 1 to point 2 meets \
             the side from point 3 back to point 0, which closes the profile"
        );
        let other = reason(&[(0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 1.5)]);
        assert!(
            other.ends_with(
                "the side from point 0 to point 1 meets the side from point 2 to point 3"
            ),
            "{other}"
        );
        let same = reason(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (1.0, 0.0)]);
        assert!(
            same.ends_with("points 1 and 3 are in the same place"),
            "{same}"
        );
        let missing = reason(&[(0.0, 0.0), (1.0, f64::NAN), (1.0, 1.0)]);
        assert!(missing.ends_with("point 1 is not finite"), "{missing}");
    }

    #[test]
    fn the_winding_of_a_far_profile_is_exact() {
        // A triangle with legs of 2⁻²⁰ at 2²⁰: the products in the area are
        // 2⁴⁰, and it is 2⁻⁴¹, 28 bits below their rounding.
        let (at, leg) = (1_048_576.0, 1.0 / 1_048_576.0);
        let mut profile = vec![
            Point2::new(at, at),
            Point2::new(at + leg, at),
            Point2::new(at, at + leg),
        ];
        for _ in 0..3 {
            assert_eq!(winding(&profile).ok(), Some(Orientation::Positive));
            profile.rotate_left(1);
        }
        profile.reverse();
        assert_eq!(winding(&profile).ok(), Some(Orientation::Negative));
    }
}
