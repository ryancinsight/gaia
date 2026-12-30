//! Validated open polyline geometry.
//!
//! A [`Polyline`] is an ordered sequence of finite 3-D points connected by
//! straight segments. It is open: the final point is not connected back to the
//! first unless callers include that closing point explicitly.

use super::contour::ContourDimension;
use aequitas::Quantity;
use eunomia::NumericElement;
use leto::geometry::Point3;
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

/// Iterative Ramer–Douglas–Peucker simplification using distance to the
/// finite segment. Endpoints are retained. Short inputs and non-positive or
/// non-finite tolerances return the original points unchanged in a new vector.
///
/// World coordinates require a length, lattice coordinates an index offset.
///
/// ```
/// use gaia::domain::geometry::{contour::*, simplify_polyline};
/// let p = [Position::from_unit::<Millimeter>(2.0_f64); 2];
/// let q = [IndexPosition::from_base(2.0_f64); 2];
/// let _ = simplify_polyline(&[p], Length::from_unit::<Millimeter>(0.1));
/// let _ = simplify_polyline(&[q], IndexOffset::from_base(0.1));
/// ```
///
/// ```compile_fail,E0308
/// use gaia::domain::geometry::{contour::*, simplify_polyline};
/// let p: WorldPoint = [Position::from_base(0.0); 2];
/// let _ = simplify_polyline(&[p], IndexOffset::from_base(1.0));
/// ```
///
/// ```compile_fail,E0308
/// use gaia::domain::geometry::{contour::*, simplify_polyline};
/// let p: IndexPoint = [IndexPosition::from_base(0.0); 2];
/// let _ = simplify_polyline(&[p], Length::from_base(1.0));
/// ```
///
/// ```compile_fail,E0308
/// use gaia::domain::geometry::{contour::*, simplify_polyline};
/// let p: WorldPoint = [Position::from_base(0.0); 2];
/// let _ = simplify_polyline(&[p], 0.5);
/// ```
#[must_use]
pub fn simplify_polyline<R: Scalar, D: ContourDimension>(
    points: &[[Quantity<R, D>; 2]],
    epsilon: Quantity<R, D::Offset>,
) -> Vec<[Quantity<R, D>; 2]> {
    simplify_polyline_by(points, epsilon, std::convert::identity)
}

/// Simplify records by their typed positions and retain the original records.
/// The projection must be deterministic. It is evaluated on demand so that
/// callers need no converted input buffer and retain exact endpoint values.
#[must_use]
pub fn simplify_polyline_by<T: Copy, R: Scalar, D: ContourDimension>(
    points: &[T],
    epsilon: Quantity<R, D::Offset>,
    position: impl Fn(T) -> [Quantity<R, D>; 2],
) -> Vec<T> {
    let epsilon = epsilon.into_base();
    let zero = <R as NumericElement>::ZERO;
    if points.len() <= 2 || !<R as NumericElement>::is_finite(epsilon) || epsilon <= zero {
        return points.to_vec();
    }
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[points.len() - 1] = true;
    let mut stack = Vec::new();
    let mut next = Some((0_usize, points.len() - 1));
    let mut retained = 2;

    while let Some((start, end)) = next.take().or_else(|| stack.pop()) {
        if end <= start + 1 {
            continue;
        }
        let [ax, ay] = position(points[start]).map(Quantity::into_base);
        let [bx, by] = position(points[end]).map(Quantity::into_base);
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        // Compare the cross product to tolerance times segment length.
        // Outside the segment use distance to the nearest endpoint.
        let length = if len2 > zero {
            len2.sqrt()
        } else {
            <R as NumericElement>::ONE
        };
        let mut best = epsilon * length;
        let mut split = start;
        let project = |p| {
            let [x, y] = position(p).map(Quantity::into_base);
            let px = x - ax;
            let py = y - ay;
            (px * dx + py * dy, (px * dy - py * dx).abs())
        };
        let consider = |idx: usize, dot: R, area: R, best: &mut R, split: &mut usize| {
            let score = if dot < zero || dot > len2 || len2 == zero {
                let [x, y] = position(points[idx]).map(Quantity::into_base);
                let (ex, ey) = if dot > len2 {
                    (x - bx, y - by)
                } else {
                    (x - ax, y - ay)
                };
                (ex * ex + ey * ey).sqrt() * length
            } else {
                area
            };
            if score > *best && <R as NumericElement>::is_finite(score) {
                *best = score;
                *split = idx;
            }
        };
        let (groups, tail) = points[start + 1..end].as_chunks::<4>();
        let mut idx = start + 1;
        for group in groups {
            let terms = group.map(project);
            // Test four projections independently before the ordered
            // reduction. Only valid for a non-degenerate segment.
            #[expect(
                clippy::needless_bitwise_bool,
                reason = "evaluate every lane without a short-circuit dependency so the reduction can vectorize"
            )]
            let candidate = terms.iter().fold(false, |any, &(dot, area)| {
                any | (area > best) | (dot < zero) | (dot > len2)
            });
            if !candidate && len2 > zero {
                idx += 4;
                continue;
            }
            for (dot, area) in terms {
                consider(idx, dot, area, &mut best, &mut split);
                idx += 1;
            }
        }
        for &p in tail {
            let (dot, area) = project(p);
            consider(idx, dot, area, &mut best, &mut split);
            idx += 1;
        }
        if split != start {
            keep[split] = true;
            retained += 1;
            // Recurse into the shorter side first, deferring the longer
            // one only if both contain interior points.
            let (short, long) = if split - start < end - split {
                ((start, split), (split, end))
            } else {
                ((split, end), (start, split))
            };
            if short.1 > short.0 + 1 {
                next = Some(short);
                stack.push(long);
            } else if long.1 > long.0 + 1 {
                next = Some(long);
            }
        }
    }

    if retained == 2 {
        return vec![points[0], points[points.len() - 1]];
    }
    let mut output = Vec::with_capacity(retained);
    output.extend(
        points
            .iter()
            .zip(keep)
            .filter_map(|(&pt, kept)| kept.then_some(pt)),
    );
    output
}
