//! Plane representation and polygon splitting.
//!
//! Adapted from csgrs's BSP plane, but operating on indexed vertices rather
//! than owned `Polygon<S>` structs. The plane is defined by the Hessian
//! normal form: `n · x + d = 0`.

use crate::domain::core::scalar::{Real, Scalar};
use eunomia::NumericElement;
use leto::geometry::{Point3, Vector3};

mod collinearity;
mod segment;

/// Classification of a point relative to a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointClassification {
    /// On the positive (front) side of the plane.
    Front,
    /// On the negative (back) side of the plane.
    Back,
    /// Within tolerance of the plane.
    Coplanar,
}

/// An oriented plane in Hessian normal form: `normal · x + w = 0`.
///
/// Generic over the scalar seam with an `f64` default; the classification
/// tolerance is [`Scalar::tolerance`], so each precision uses its own
/// documented geometry tolerance (`f64`: 1 nm, `f32`: 10 µm).
#[derive(Clone, Copy, Debug)]
pub struct Plane<T = Real> {
    /// Unit normal vector.
    pub normal: Vector3<T>,
    /// Signed distance from origin (w = -normal · `point_on_plane`).
    pub w: T,
}

impl<T: Scalar> Plane<T> {
    /// Create a plane from a normal and signed distance.
    #[inline]
    #[must_use]
    pub fn new(normal: Vector3<T>, w: T) -> Self {
        Self { normal, w }
    }

    /// Create a plane from a normal and a point on the plane.
    #[inline]
    #[must_use]
    pub fn from_normal_and_point(normal: Vector3<T>, point: &Point3<T>) -> Self {
        let n = normal.normalize();
        let w = -n.dot(*point.coords());
        Self { normal: n, w }
    }

    /// Create a plane from three non-collinear points (CCW winding → outward normal).
    ///
    /// Returns `None` for exactly collinear points, non-finite coordinates, a
    /// computed doubled triangle area below [`Scalar::tolerance_sq`], or
    /// arithmetic that cannot represent a finite cross-product norm or plane
    /// offset in `T`.
    ///
    /// # Theorem
    ///
    /// The cross product has magnitude `2 × area`, with units of length², so
    /// its physical threshold is the squared length tolerance. Collinearity
    /// means that all three 2×2 minors of the edge matrix vanish: exactly the
    /// orientation determinants of its XY, YZ and ZX projections. Evaluate
    /// these on the original stored points with an exponent-safe exact-zero
    /// decision when a native rounding-error filter cannot certify nonzero.
    /// Thus rounded edge differences cannot invent a plane for an exactly
    /// collinear triple. The area, normal and offset stay in `T`.
    /// Dividing by the finite non-zero norm yields a unit normal;
    /// `w = -normal · a` places the vertices on the plane up to rounding.
    #[inline]
    #[must_use]
    pub fn from_three_points(a: &Point3<T>, b: &Point3<T>, c: &Point3<T>) -> Option<Self> {
        let ab = b - a;
        let ac = c - a;
        let cross = ab.cross(ac);
        let len = cross.norm();
        if !<T as NumericElement>::is_finite(len) || len < T::tolerance_sq() {
            return None; // Degenerate (collinear points)
        }
        if collinearity::is_collinear(a, b, c, ab, ac, cross) {
            return None;
        }
        let normal = cross / len;
        let w = -normal.dot(*a.coords());
        <T as NumericElement>::is_finite(w).then_some(Self { normal, w })
    }

    /// Signed distance from a point to this plane.
    ///
    /// Positive = front side, negative = back side, ~0 = coplanar.
    #[inline]
    #[must_use]
    pub fn signed_distance(&self, point: &Point3<T>) -> T {
        self.normal.dot(*point.coords()) + self.w
    }

    /// Classify a point relative to this plane (using the scalar's tolerance).
    #[inline]
    #[must_use]
    pub fn classify_point(&self, point: &Point3<T>) -> PointClassification {
        self.classify_point_with_eps(point, T::tolerance().into_base())
    }

    /// Classify a point with a custom epsilon (used by BSP operations).
    #[inline]
    #[must_use]
    pub fn classify_point_with_eps(&self, point: &Point3<T>, eps: T) -> PointClassification {
        let dist = self.signed_distance(point);
        if dist > eps {
            PointClassification::Front
        } else if dist < -eps {
            PointClassification::Back
        } else {
            PointClassification::Coplanar
        }
    }

    /// Flip the plane (reverse normal and w).
    #[inline]
    #[must_use]
    pub fn flip(&self) -> Self {
        Self {
            normal: -self.normal,
            w: -self.w,
        }
    }

    /// Compute the intersection parameter `t` along the line segment `a → b`.
    ///
    /// Returns `None` if the segment is parallel to the plane.
    #[inline]
    #[must_use]
    pub fn intersect_segment(&self, a: &Point3<T>, b: &Point3<T>) -> Option<T> {
        self.intersect_segment_with_eps(a, b, T::tolerance().into_base())
    }

    /// Compute the intersection parameter with a custom epsilon.
    #[inline]
    #[must_use]
    pub fn intersect_segment_with_eps(&self, a: &Point3<T>, b: &Point3<T>, eps: T) -> Option<T> {
        let da = self.signed_distance(a);
        let db = self.signed_distance(b);
        let denom = da - db;
        if denom.abs() < eps {
            return None;
        }
        let t = if <T as NumericElement>::is_finite(denom) {
            da / denom
        } else {
            segment::overflow_parameter(da, db, denom, eps)
        };
        // Clamp to `[0,1]` to avoid extrapolation from accumulated FP error
        Some(
            t.max(<T as NumericElement>::ZERO)
                .min(<T as NumericElement>::ONE),
        )
    }
}

impl<T: Scalar> PartialEq for Plane<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let tol = T::tolerance().into_base();
        (self.normal - other.normal).norm() < tol && (self.w - other.w).abs() < tol
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::core::scalar::{Point3r, Vector3r};

    fn basis_plane<T: Scalar>() -> Plane<T> {
        let f = <T as Scalar>::from_f64;
        Plane::from_three_points(
            &Point3::new(f(0.0), f(0.0), f(0.0)),
            &Point3::new(f(1.0), f(0.0), f(0.0)),
            &Point3::new(f(0.0), f(1.0), f(0.0)),
        )
        .expect("invariant: the basis triangle is non-degenerate")
    }

    #[test]
    fn from_three_points_classifies_corners() {
        let plane = Plane::from_three_points(
            &Point3r::new(0.0, 0.0, 0.0),
            &Point3r::new(1.0, 0.0, 0.0),
            &Point3r::new(0.0, 1.0, 0.0),
        )
        .expect("invariant: the basis triangle is non-degenerate");
        assert_eq!(
            plane.classify_point(&Point3r::new(0.0, 0.0, 1.0)),
            PointClassification::Front
        );
        assert_eq!(
            plane.classify_point(&Point3r::new(0.0, 0.0, -1.0)),
            PointClassification::Back
        );
        assert_eq!(
            plane.classify_point(&Point3r::new(0.25, 0.75, 0.0)),
            PointClassification::Coplanar
        );
    }

    #[test]
    fn degenerate_triple_is_rejected() {
        assert!(Plane::from_three_points(
            &Point3r::new(0.0, 0.0, 0.0),
            &Point3r::new(1.0, 1.0, 1.0),
            &Point3r::new(2.0, 2.0, 2.0)
        )
        .is_none());
    }

    fn assert_small_triangle_contract<T: Scalar>() {
        let f = <T as Scalar>::from_f64;
        // Dyadic lengths are exact in both precisions. Even the smallest
        // edge exceeds both linear tolerances, but its cross product is
        // smaller than either linear tolerance: it has units of length².
        for edge in [1.0 / 65536.0, 1.0, 1024.0].map(f) {
            let a = Point3::new(edge, edge, edge);
            let b = Point3::new(edge + edge, edge, edge);
            let c = Point3::new(edge, edge + edge, edge);
            let plane = Plane::from_three_points(&a, &b, &c)
                .expect("resolved right triangle defines a plane");
            assert_eq!(plane.normal, Vector3::new(f(0.0), f(0.0), f(1.0)));
            assert_eq!(plane.w, -edge);
            assert_eq!(plane.signed_distance(&a), f(0.0));
            assert_eq!(plane.signed_distance(&b), f(0.0));
            assert_eq!(plane.signed_distance(&c), f(0.0));
            let reversed = Plane::from_three_points(&a, &c, &b)
                .expect("reversed triangle defines the opposite plane");
            assert_eq!(reversed.normal, -plane.normal);
            assert_eq!(reversed.w, -plane.w);
        }
    }

    fn assert_large_aspect_triangle<T: Scalar>(exponents: &[i32]) {
        let f = <T as Scalar>::from_f64;
        for &exponent in exponents {
            // The native cross has exactly one nonzero component, 2^e:
            // its norm is finite even when c-relative predicate products
            // would overflow at 2^(2e). Both windings define exact planes.
            let large = f(2.0_f64.powi(exponent));
            let mut b = Point3::new(f(1.0), f(0.0), f(0.0));
            let mut c = Point3::new(large, large, f(0.0));
            let mut normal = Vector3::new(f(0.0), f(0.0), f(1.0));
            for _ in 0..3 {
                for (first, second, expected) in [(b, c, normal), (c, b, -normal)] {
                    let plane = Plane::from_three_points(&Point3::origin(), &first, &second)
                        .expect("finite native high-aspect triangle defines a plane");
                    assert_eq!(plane.normal, expected, "exponent {exponent}");
                    assert_eq!(plane.w, f(0.0));
                    assert_eq!(plane.signed_distance(&first), f(0.0));
                    assert_eq!(plane.signed_distance(&second), f(0.0));
                }
                b = Point3::new(b.y, b.z, b.x);
                c = Point3::new(c.y, c.z, c.x);
                normal = Vector3::new(normal.y, normal.z, normal.x);
            }
        }
    }

    #[test]
    fn large_aspect_triangles_keep_both_windings() {
        assert_large_aspect_triangle::<f32>(&[0, 32, 64, 100, 127]);
        assert_large_aspect_triangle::<f64>(&[0, 128, 511, 512, 600, 900, 1023]);
    }

    fn assert_nonfinite_triangle_contract<T: Scalar>() {
        let f = <T as Scalar>::from_f64;
        let valid = [
            [f(0.0), f(0.0), f(0.0)],
            [f(1.0), f(0.0), f(0.0)],
            [f(0.0), f(1.0), f(0.0)],
        ];
        for invalid in [T::nan(), T::infinity(), T::neg_infinity()] {
            for vertex in 0..3 {
                for axis in 0..3 {
                    let mut points = valid;
                    points[vertex][axis] = invalid;
                    let points = points.map(|p| Point3::new(p[0], p[1], p[2]));
                    assert_eq!(
                        Plane::from_three_points(&points[0], &points[1], &points[2]),
                        None,
                        "nonfinite vertex {vertex}, axis {axis}: {invalid}"
                    );
                }
            }
        }
    }

    fn assert_unrepresentable_plane_contract<T: Scalar>() {
        let f = <T as Scalar>::from_f64;
        // The coordinates are finite, but native-precision area arithmetic
        // overflows. Construction must not return a zero or NaN normal.
        let huge = <T as NumericElement>::MAX_VALUE;
        assert_eq!(
            Plane::from_three_points(
                &Point3::origin(),
                &Point3::new(huge, f(0.0), f(0.0)),
                &Point3::new(f(0.0), huge, f(0.0)),
            ),
            None
        );
    }

    #[test]
    fn unrepresentable_triangles_cannot_construct_planes() {
        assert_unrepresentable_plane_contract::<f32>();
        assert_unrepresentable_plane_contract::<f64>();
    }

    #[test]
    fn small_triangles_keep_native_precision_plane() {
        assert_small_triangle_contract::<f32>();
        assert_small_triangle_contract::<f64>();
    }

    #[test]
    fn nonfinite_triangles_cannot_construct_planes() {
        assert_nonfinite_triangle_contract::<f32>();
        assert_nonfinite_triangle_contract::<f64>();
    }

    fn assert_degenerate_triangle_contract<T: Scalar>() {
        let f = <T as Scalar>::from_f64;
        let short = T::tolerance().into_base() / f(4.0);
        for points in [
            [Point3::origin(); 3],
            [
                Point3::origin(),
                Point3::new(f(1.0), f(2.0), f(3.0)),
                Point3::new(f(2.0), f(4.0), f(6.0)),
            ],
            [
                Point3::origin(),
                Point3::new(short, f(0.0), f(0.0)),
                Point3::new(f(0.0), short, f(0.0)),
            ],
        ] {
            assert_eq!(
                Plane::from_three_points(&points[0], &points[1], &points[2]),
                None
            );
        }
    }

    #[test]
    fn degenerate_triangles_still_cannot_construct_planes() {
        assert_degenerate_triangle_contract::<f32>();
        assert_degenerate_triangle_contract::<f64>();
    }

    fn assert_cancellation_collinearity<T: Scalar>(parameters: [f64; 3], exponent: i32) {
        let f = <T as Scalar>::from_f64;
        let scale = 2.0_f64.powi(exponent);
        // Each integer x and 3x fits the selected scalar's significand;
        // multiplication by this power of two is exact. Thus all stored
        // points satisfy y = 3x and z = 0 as exact rational equalities.
        let mut points = parameters.map(|x| Point3::new(f(x * scale), f(3.0 * x * scale), f(0.0)));
        for point in points {
            assert_eq!(point.y, f(3.0) * point.x);
        }
        for (left, right) in [(0, 1), (0, 2), (1, 2)] {
            assert!((points[right] - points[left]).norm() > T::tolerance().into_base());
        }
        let rounded_area = (points[1] - points[0]).cross(points[2] - points[0]).norm();
        assert!(rounded_area >= T::tolerance_sq());
        assert!(rounded_area < T::tolerance().into_base());
        for _ in 0..3 {
            for [first, second, third] in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                assert_eq!(
                    Plane::from_three_points(&points[first], &points[second], &points[third]),
                    None
                );
            }
            points = points.map(|p| Point3::new(p.y, p.z, p.x));
        }
    }

    #[test]
    fn collinear_cancellation_at_single_precision_is_rejected() {
        assert_cancellation_collinearity::<f32>([-4_000_001.0, 4_000_000.0, 1_000_000.0], -24);
    }

    #[test]
    fn collinear_cancellation_at_double_precision_is_rejected() {
        assert_cancellation_collinearity::<f64>(
            [
                -2_000_000_000_000_001.0,
                2_000_000_000_000_000.0,
                1_000_000_000_000_001.0,
            ],
            -53,
        );
    }

    fn assert_noncollinear_projection_contract<T: Scalar>() {
        let f = <T as Scalar>::from_f64;
        // The XY projection is collinear, but the full triangle is not.
        // Its cross product is (20, -15, 0), with norm 25 by 3² + 4² = 5².
        let mut points = [
            Point3::origin(),
            Point3::new(f(3.0), f(4.0), f(0.0)),
            Point3::new(f(6.0), f(8.0), f(5.0)),
        ];
        let mut expected = Vector3::new(f(0.8), f(-0.6), f(0.0));
        for _ in 0..3 {
            let plane = Plane::from_three_points(&points[0], &points[1], &points[2])
                .expect("a nonzero projected determinant defines a plane");
            assert_eq!(plane.normal, expected);
            assert_eq!(plane.w, f(0.0));
            for point in points {
                assert_eq!(plane.classify_point(&point), PointClassification::Coplanar);
            }
            points = points.map(|p| Point3::new(p.y, p.z, p.x));
            expected = Vector3::new(expected.y, expected.z, expected.x);
        }
    }

    #[test]
    fn noncollinear_triangles_survive_degenerate_coordinate_projections() {
        assert_noncollinear_projection_contract::<f32>();
        assert_noncollinear_projection_contract::<f64>();
    }

    #[test]
    fn intersect_segment_midpoint_parameter() {
        let plane = Plane::new(Vector3r::new(0.0, 0.0, 1.0), 0.0);
        let t = plane
            .intersect_segment(&Point3r::new(0.0, 0.0, -1.0), &Point3r::new(0.0, 0.0, 1.0))
            .expect("invariant: the segment crosses the plane");
        assert!((t - 0.5).abs() < 1e-12);
    }

    /// The scalar seam monomorphizes: dyadic coordinates classify identically
    /// at `f32` and `f64` — every input value is exact at both precisions and
    /// the comparison distances dominate both tolerances.
    #[test]
    fn f32_instantiation_matches_f64_on_dyadic_inputs() {
        let p32 = basis_plane::<f32>();
        let p64 = basis_plane::<f64>();
        let q32 = Point3::<f32>::new(0.25, 0.25, 0.5);
        let q64 = Point3::<f64>::new(0.25, 0.25, 0.5);
        assert_eq!(p32.classify_point(&q32), p64.classify_point(&q64));
        assert_eq!(p32.classify_point(&q32), PointClassification::Front);
        let below32 = Point3::<f32>::new(0.0, 0.0, -0.5);
        let below64 = Point3::<f64>::new(0.0, 0.0, -0.5);
        assert_eq!(p32.classify_point(&below32), p64.classify_point(&below64));
    }
}
