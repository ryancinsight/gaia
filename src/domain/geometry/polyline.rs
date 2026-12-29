//! Validated open polyline geometry.
//!
//! A [`Polyline`] is an ordered sequence of finite 3-D points connected by
//! straight segments. It is open: the final point is not connected back to the
//! first unless callers include that closing point explicitly.

use eunomia::NumericElement;
use leto::geometry::{Point2, Point3};
use thiserror::Error as ThisError;

use crate::domain::core::scalar::Scalar;
use crate::domain::geometry::Aabb;

/// Error returned when constructing a [`Polyline`].
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
#[non_exhaustive]
pub enum PolylineError {
    /// Fewer than two points were provided.
    #[error("polyline requires at least 2 points, got {0}")]
    TooFewPoints(usize),
    /// A point contains NaN or infinity.
    #[error("polyline point at index {index} is not finite")]
    NonFinitePoint {
        /// Input point index.
        index: usize,
    },
}

/// An immutable open polyline in three-dimensional space.
///
/// Construction validates at least two finite points. Storage is frozen as a
/// boxed slice so retained capacity cannot exceed the vertex count.
///
/// # Examples
///
/// ```
/// use gaia::Polyline;
/// use leto::geometry::Point3;
///
/// let line = Polyline::<f64>::new(vec![
///     Point3::new(0.0, 0.0, 0.0),
///     Point3::new(3.0, 4.0, 0.0),
/// ])?;
/// assert_eq!(line.segment_count(), 1);
/// assert!((line.arc_length() - 5.0).abs() < f64::EPSILON);
/// # Ok::<(), gaia::PolylineError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Polyline<T: Scalar = f64> {
    points: Box<[Point3<T>]>,
}

impl<T: Scalar> Polyline<T> {
    /// Create a polyline from ordered vertex positions.
    ///
    /// # Errors
    ///
    /// Returns [`PolylineError::TooFewPoints`] for fewer than two points or
    /// [`PolylineError::NonFinitePoint`] for the first NaN/infinite point.
    pub fn new(points: Vec<Point3<T>>) -> Result<Self, PolylineError> {
        if points.len() < 2 {
            return Err(PolylineError::TooFewPoints(points.len()));
        }
        if let Some((index, _)) = points.iter().enumerate().find(|(_, point)| {
            !<T as NumericElement>::is_finite(point.x)
                || !<T as NumericElement>::is_finite(point.y)
                || !<T as NumericElement>::is_finite(point.z)
        }) {
            return Err(PolylineError::NonFinitePoint { index });
        }
        Ok(Self {
            points: points.into_boxed_slice(),
        })
    }

    /// Number of vertices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether this polyline contains no vertices.
    ///
    /// A successfully constructed polyline is never empty; this method keeps
    /// the collection-style `len`/`is_empty` contract complete.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Number of straight segments.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.points.len() - 1
    }

    /// Borrow the ordered vertex positions.
    #[must_use]
    pub fn points(&self) -> &[Point3<T>] {
        &self.points
    }

    /// First vertex.
    ///
    /// # Panics
    ///
    /// Panics if the polyline is empty despite the construction invariant that
    /// it stores at least two points.
    #[must_use]
    pub fn first(&self) -> Point3<T> {
        self.points
            .first()
            .copied()
            .expect("invariant: a polyline contains at least two points")
    }

    /// Last vertex.
    ///
    /// # Panics
    ///
    /// Panics if the polyline is empty despite the construction invariant that
    /// it stores at least two points.
    #[must_use]
    pub fn last(&self) -> Point3<T> {
        self.points
            .last()
            .copied()
            .expect("invariant: a polyline contains at least two points")
    }

    /// Sum of Euclidean segment lengths.
    #[must_use]
    pub fn arc_length(&self) -> T {
        self.points
            .windows(2)
            .map(|segment| (segment[1] - segment[0]).norm())
            .fold(<T as NumericElement>::ZERO, |total, length| total + length)
    }

    /// Axis-aligned bounding box enclosing every vertex.
    #[must_use]
    pub fn aabb(&self) -> Aabb<T> {
        Aabb::from_points(self.points.iter())
    }

    /// Iterate over consecutive segment endpoints.
    pub fn segments(&self) -> impl Iterator<Item = (&Point3<T>, &Point3<T>)> {
        self.points
            .windows(2)
            .map(|segment| (&segment[0], &segment[1]))
    }
}

#[cfg(test)]
mod tests;

/// Simplify a 2-D polyline using the iterative Ramer–Douglas–Peucker algorithm.
///
/// Preserves the endpoints and returns a clone of `points` when `points.len() <= 2`,
/// `epsilon` is non-finite, or `epsilon <= 0`.
#[must_use]
pub fn simplify_polyline<R: Scalar>(points: &[Point2<R>], epsilon: R) -> Vec<Point2<R>> {
    let zero = <R as NumericElement>::ZERO;
    if points.len() <= 2 || !<R as NumericElement>::is_finite(epsilon) || epsilon <= zero {
        return points.to_vec();
    }
    let eps2 = epsilon * epsilon;
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[points.len() - 1] = true;
    let mut stack = vec![(0_usize, points.len() - 1)];

    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = points[start];
        let b = points[end];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len2 = dx * dx + dy * dy;

        let mut max_d2 = zero;
        let mut split = start;
        for (idx, p) in points.iter().enumerate().take(end).skip(start + 1) {
            let d2 = if len2 > zero {
                let px = p.x - a.x;
                let py = p.y - a.y;
                let cross = px * dy - py * dx;
                (cross * cross) / len2
            } else {
                let px = p.x - a.x;
                let py = p.y - a.y;
                px * px + py * py
            };
            if <R as NumericElement>::is_finite(d2) && d2 > max_d2 {
                max_d2 = d2;
                split = idx;
            }
        }
        if max_d2 > eps2 && split > start && split < end {
            keep[split] = true;
            stack.push((start, split));
            stack.push((split, end));
        }
    }

    points
        .iter()
        .zip(keep)
        .filter_map(|(&pt, kept)| kept.then_some(pt))
        .collect()
}
