//! Finding an illegal pair of segments with a plane sweep.
//!
//! # Algorithm (Shamos & Hoey 1976)
//!
//! A vertical line sweeps the plane from left to right. The segments it meets
//! are kept in the order in which it meets them. Two segments are compared
//! when they become neighbours in that order, which happens when a segment
//! begins between them or one between them ends.
//!
//! # Theorem — An illegal pair is found if there is one
//!
//! **Statement**: Call two segments an illegal pair if they share a point that
//! is not a common endpoint. The sweep reports an illegal pair iff one exists.
//!
//! **Proof sketch**: Let `q` be the leftmost point where an illegal pair meets.
//! Left of `q` the order is consistent, because segments change places only
//! where they meet. Just before the line reaches `q`, the segments through `q`
//! that have begun by then are consecutive in the order, so two of them have
//! been neighbours and were compared. If fewer than two have begun, `q` is the
//! left endpoint of a segment that is compared with its neighbours there. ∎
//!
//! Vertical segments and equal abscissas need no special treatment, because
//! points are swept in lexicographic order, which amounts to a line that is
//! tilted by an infinitesimal angle. All decisions are exact orientations.
//!
//! # Complexity
//!
//! `O(s log s)` time for `s` segments, whatever their arrangement, and `O(s)`
//! memory.

use super::intersection::{collinear_overlap_interior, segments_intersect_closed};
use super::segment::PslgSegment;
use super::vertex::PslgVertex;
use crate::domain::core::scalar::Scalar;
use crate::domain::geometry::predicates::{orient_2d, Orientation};
use leto::geometry::Point2;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::ops::Bound::{Excluded, Unbounded};

fn lexicographic<T: Scalar>(a: &Point2<T>, b: &Point2<T>) -> Ordering {
    // Adding zero makes -0.0 and 0.0 the same abscissa.
    (a.x + T::ZERO)
        .total_cmp(&(b.x + T::ZERO))
        .then_with(|| (a.y + T::ZERO).total_cmp(&(b.y + T::ZERO)))
}

/// A segment that the sweep line meets, ordered from bottom to top.
#[derive(Clone, Copy)]
struct Active<T: Scalar> {
    left: Point2<T>,
    right: Point2<T>,
    segment: usize,
}

impl<T: Scalar> Ord for Active<T> {
    /// Compare where the sweep line meets both segments.
    ///
    /// Valid while both are active and no illegal pair has been passed. The
    /// segment that begins later has its left endpoint on one side of the
    /// other one. If it begins on the other one, their right endpoints decide.
    fn cmp(&self, other: &Self) -> Ordering {
        if self.segment == other.segment {
            return Ordering::Equal;
        }
        let above =
            |segment: &Self, p: &Point2<T>| match orient_2d(&segment.left, &segment.right, p) {
                Orientation::Positive => Ordering::Greater,
                Orientation::Negative => Ordering::Less,
                Orientation::Degenerate => Ordering::Equal,
            };
        let order = if lexicographic(&self.left, &other.left).is_ge() {
            above(other, &self.left).then_with(|| above(other, &self.right))
        } else {
            above(self, &other.left)
                .then_with(|| above(self, &other.right))
                .reverse()
        };
        order.then(self.segment.cmp(&other.segment))
    }
}

impl<T: Scalar> PartialOrd for Active<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: Scalar> PartialEq for Active<T> {
    fn eq(&self, other: &Self) -> bool {
        self.segment == other.segment
    }
}

impl<T: Scalar> Eq for Active<T> {}

/// Two segments that share a point which is not a common endpoint, as indices
/// in ascending order.
///
/// Requires finite vertices at distinct positions, endpoints in range, and
/// segments that are neither degenerate nor duplicated.
pub(super) fn find_illegal_pair<T: Scalar>(
    vertices: &[PslgVertex<T>],
    segments: &[PslgSegment],
) -> Option<(usize, usize)> {
    let active: Vec<Active<T>> = segments
        .iter()
        .enumerate()
        .map(|(segment, s)| {
            let [a, b] = [s.start, s.end].map(|v| vertices[v.idx()].to_point2());
            let (left, right) = if lexicographic(&a, &b).is_lt() {
                (a, b)
            } else {
                (b, a)
            };
            Active {
                left,
                right,
                segment,
            }
        })
        .collect();

    // Segments end before others begin at the same point: they only meet in a
    // common endpoint there, which is legal.
    let mut events: Vec<(usize, bool)> = (0..active.len())
        .flat_map(|i| [(i, false), (i, true)])
        .collect();
    let at = |&(i, begins): &(usize, bool)| {
        if begins {
            &active[i].left
        } else {
            &active[i].right
        }
    };
    events.sort_unstable_by(|a, b| lexicographic(at(a), at(b)).then(a.1.cmp(&b.1)));

    let illegal = |a: &Active<T>, b: &Active<T>| {
        let (s, t) = (segments[a.segment], segments[b.segment]);
        let joined = s.start == t.start || s.start == t.end || s.end == t.start || s.end == t.end;
        let ends = (&a.left, &a.right, &b.left, &b.right);
        segments_intersect_closed(ends.0, ends.1, ends.2, ends.3)
            && (!joined || collinear_overlap_interior(ends.0, ends.1, ends.2, ends.3))
    };
    let report =
        |a: &Active<T>, b: &Active<T>| Some((a.segment.min(b.segment), a.segment.max(b.segment)));

    let mut line: BTreeSet<Active<T>> = BTreeSet::new();
    for (i, begins) in events {
        let segment = &active[i];
        let below = line.range((Unbounded, Excluded(segment))).next_back();
        let above = line.range((Excluded(segment), Unbounded)).next();
        if begins {
            for neighbour in [below, above].into_iter().flatten() {
                if illegal(neighbour, segment) {
                    return report(neighbour, segment);
                }
            }
            line.insert(*segment);
        } else {
            if let (Some(below), Some(above)) = (below, above)
                && illegal(below, above)
            {
                return report(below, above);
            }
            line.remove(segment);
        }
    }
    None
}
