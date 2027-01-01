//! Balanced generic `D`-dimensional k-d tree over [`SpatialPoint`] entries.

use core::marker::PhantomData;
use eunomia::NumericElement;
use leto::geometry::{Point2, Point3};

use crate::domain::core::scalar::Scalar;

/// Compile-time coordinate accessor for [`KdTree`].
pub trait SpatialPoint<T: Scalar = f64, const D: usize = 3>: Copy {
    /// Return the `D`-dimensional coordinates of this point.
    fn coords(&self) -> [T; D];
}

impl<T: Scalar, const D: usize> SpatialPoint<T, D> for [T; D] {
    #[inline]
    fn coords(&self) -> [T; D] {
        *self
    }
}

impl<T: Scalar> SpatialPoint<T, 2> for Point2<T> {
    #[inline]
    fn coords(&self) -> [T; 2] {
        [self.x, self.y]
    }
}

impl<T: Scalar> SpatialPoint<T, 3> for Point3<T> {
    #[inline]
    fn coords(&self) -> [T; 3] {
        [self.x, self.y, self.z]
    }
}

#[derive(Clone, Copy, Debug)]
struct KdNode<P> {
    point: P,
    axis: u8,
}

/// Balanced generic `D`-dimensional k-d tree over [`SpatialPoint`] entries.
#[derive(Clone, Debug)]
pub struct KdTree<P, T: Scalar = f64, const D: usize = 3> {
    nodes: Vec<KdNode<P>>,
    _marker: PhantomData<T>,
}

fn split_kd<P: SpatialPoint<T, D>, T: Scalar, const D: usize>(nodes: &mut [KdNode<P>]) {
    if nodes.len() <= 1 || D == 0 {
        return;
    }
    let mut min = nodes[0].point.coords();
    let mut max = min;
    for n in &*nodes {
        let c = n.point.coords();
        for i in 0..D {
            if c[i] < min[i] {
                min[i] = c[i];
            }
            if c[i] > max[i] {
                max[i] = c[i];
            }
        }
    }
    let mut axis = 0usize;
    let mut best_span = max[0] - min[0];
    for i in 1..D {
        let span = max[i] - min[i];
        if span > best_span {
            best_span = span;
            axis = i;
        }
    }
    let mid = nodes.len() / 2;
    let (left, root, right) = nodes.select_nth_unstable_by(mid, |a, b| {
        Scalar::total_cmp(&a.point.coords()[axis], &b.point.coords()[axis])
    });
    #[expect(
        clippy::cast_possible_truncation,
        reason = "KdTree::new enforces D <= u8::MAX so axis < 256"
    )]
    {
        root.axis = axis as u8;
    }
    split_kd::<P, T, D>(left);
    split_kd::<P, T, D>(right);
}

fn sq_dist_f64<T: Scalar, const D: usize>(a: &[T; D], b: &[T; D]) -> f64 {
    let mut dist_sq = 0.0_f64;
    for i in 0..D {
        let di = a[i].to_f64() - b[i].to_f64();
        dist_sq += di * di;
    }
    dist_sq
}

fn search_kd<P: SpatialPoint<T, D>, T: Scalar, const D: usize>(
    nodes: &[KdNode<P>],
    q: [T; D],
    best: &mut f64,
    hit: &mut Option<P>,
) {
    if nodes.is_empty() {
        return;
    }
    let mid = nodes.len() / 2;
    let root = nodes[mid];
    let p = root.point.coords();
    let dist_sq = sq_dist_f64(&q, &p);
    if dist_sq.is_finite() && (dist_sq < *best || (hit.is_none() && dist_sq <= *best)) {
        *best = dist_sq;
        *hit = Some(root.point);
    }
    let axis = usize::from(root.axis);
    let offset = q[axis].to_f64() - p[axis].to_f64();
    let (a, b) = nodes.split_at(mid);
    let (near, far) = if offset < 0.0 {
        (a, &b[1..])
    } else {
        (&b[1..], a)
    };
    search_kd::<P, T, D>(near, q, best, hit);
    if offset * offset <= *best {
        search_kd::<P, T, D>(far, q, best, hit);
    }
}

fn search_radius_kd<P: SpatialPoint<T, D>, T: Scalar, const D: usize>(
    nodes: &[KdNode<P>],
    q: [T; D],
    radius_sq: f64,
    out: &mut Vec<(P, T)>,
) {
    if nodes.is_empty() {
        return;
    }
    let mid = nodes.len() / 2;
    let root = nodes[mid];
    let p = root.point.coords();
    let dist_sq = sq_dist_f64(&q, &p);
    if dist_sq.is_finite() && dist_sq <= radius_sq {
        out.push((root.point, <T as Scalar>::from_f64(dist_sq)));
    }
    let axis = usize::from(root.axis);
    let offset = q[axis].to_f64() - p[axis].to_f64();
    let (a, b) = nodes.split_at(mid);
    let (near, far) = if offset < 0.0 {
        (a, &b[1..])
    } else {
        (&b[1..], a)
    };
    search_radius_kd::<P, T, D>(near, q, radius_sq, out);
    if offset * offset <= radius_sq {
        search_radius_kd::<P, T, D>(far, q, radius_sq, out);
    }
}

impl<P: SpatialPoint<T, D>, T: Scalar, const D: usize> KdTree<P, T, D> {
    /// Build a balanced k-d tree from finite points.
    ///
    /// Returns `None` if `points` is empty, `D == 0`, `D > u8::MAX`, or any
    /// coordinate is non-finite.
    #[must_use]
    pub fn new(points: &[P]) -> Option<Self> {
        if points.is_empty() || D == 0 || D > usize::from(u8::MAX) {
            return None;
        }
        let mut nodes = Vec::with_capacity(points.len());
        for &point in points {
            if !point
                .coords()
                .iter()
                .all(|&v| <T as NumericElement>::is_finite(v))
            {
                return None;
            }
            nodes.push(KdNode { point, axis: 0 });
        }
        split_kd::<P, T, D>(&mut nodes);
        Some(Self {
            nodes,
            _marker: PhantomData,
        })
    }

    /// Number of indexed points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when the tree stores no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the nearest point and squared Euclidean distance within `radius`.
    ///
    /// Returns `None` for negative/non-finite `radius`, non-finite query
    /// coordinates, or when no point lies within `radius`.
    #[must_use]
    pub fn nearest(&self, q: [T; D], radius: T) -> Option<(P, T)> {
        let zero = <T as NumericElement>::ZERO;
        if radius < zero
            || !<T as NumericElement>::is_finite(radius)
            || !q.iter().all(|&v| <T as NumericElement>::is_finite(v))
        {
            return None;
        }
        let r = NumericElement::to_f64(radius);
        let mut best = r * r;
        let mut hit = None;
        search_kd::<P, T, D>(&self.nodes, q, &mut best, &mut hit);
        hit.map(|p| (p, <T as Scalar>::from_f64(best)))
    }

    /// Collect every point and its squared Euclidean distance within `radius`.
    ///
    /// Returns an empty vector for negative/non-finite `radius` or non-finite
    /// query coordinates.
    #[must_use]
    pub fn radius_search(&self, q: [T; D], radius: T) -> Vec<(P, T)> {
        let zero = <T as NumericElement>::ZERO;
        if radius < zero
            || !<T as NumericElement>::is_finite(radius)
            || !q.iter().all(|&v| <T as NumericElement>::is_finite(v))
        {
            return Vec::new();
        }
        let r = NumericElement::to_f64(radius);
        let mut out = Vec::new();
        search_radius_kd::<P, T, D>(&self.nodes, q, r * r, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Tagged {
        id: usize,
        p: [f64; 3],
    }

    impl SpatialPoint<f64, 3> for Tagged {
        fn coords(&self) -> [f64; 3] {
            self.p
        }
    }

    #[test]
    fn nearest_and_radius_match_brute_force_3d() {
        let pts: Vec<Tagged> = (0..40)
            .map(|i| Tagged {
                id: i,
                p: [
                    ((i * 7) % 13) as f64 * 0.5,
                    ((i * 11) % 17) as f64 * 0.3,
                    ((i * 5) % 11) as f64 * 0.4,
                ],
            })
            .collect();
        let tree = KdTree::new(&pts).unwrap();
        assert_eq!(tree.len(), pts.len());
        assert!(!tree.is_empty());

        let q = [2.1, 1.8, 1.5];
        let (hit, d2) = tree.nearest(q, 5.0).unwrap();
        let expected = pts
            .iter()
            .map(|&t| (t, sq_dist_f64(&q, &t.p)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert_eq!(hit.id, expected.0.id);
        assert!((d2 - expected.1).abs() < 1e-12);

        let r = 1.6;
        let mut found: Vec<usize> = tree
            .radius_search(q, r)
            .into_iter()
            .map(|(t, _)| t.id)
            .collect();
        found.sort_unstable();
        let mut brute: Vec<usize> = pts
            .iter()
            .filter(|t| sq_dist_f64(&q, &t.p) <= r * r)
            .map(|t| t.id)
            .collect();
        brute.sort_unstable();
        assert_eq!(found, brute);
    }

    #[test]
    fn supports_2d_and_rejects_invalid_inputs() {
        let pts = [Point2::new(0.0_f32, 0.0), Point2::new(3.0, 4.0)];
        let tree = KdTree::new(&pts).unwrap();
        assert_eq!(tree.nearest([0.0, 0.0], 1.0).unwrap().0, pts[0]);
        assert!(tree.nearest([0.0, 0.0], -1.0).is_none());
        assert!(tree.nearest([f32::NAN, 0.0], 1.0).is_none());
        assert!(tree.radius_search([0.0, 0.0], f32::INFINITY).is_empty());
        assert!(KdTree::<Point2<f32>, f32, 2>::new(&[]).is_none());
        assert!(KdTree::new(&[Point2::new(f32::NAN, 0.0)]).is_none());
    }
}
