//! Continuation of the `tests.rs` tests, split to keep each file under the size budget.

use super::*;

#[test]
fn rational_curve_averages_maximum_coordinates_without_overflow() {
    assert_constant_rational_curve_coordinate(f32::MAX);
    assert_constant_rational_curve_coordinate(f64::MAX);
    assert_constant_rational_curve_coordinate_with_weights(f32::MAX, [6.0, 31.0]);
    assert_constant_rational_curve_coordinate_with_weights(f64::MAX, [1.0, 2.0]);
}

/// Cancellation among large dyadic contributions must not erase smaller
/// representable residuals placed at multiple basis positions.
#[test]
fn rational_curve_reduction_preserves_cancellation_residuals() {
    let large32 = 2.0_f32.powi(80);
    let small32 = 2.0_f32.powi(-80);
    assert_curve_point([large32, -large32 / 2.0, small32], 2.0_f32.powi(-82));
    assert_curve_point([large32, small32, -large32], 2.0_f32.powi(-81));
    assert_curve_point(
        [large32, 1.5 * 2.0_f32.powi(-70), -large32],
        1.5 * 2.0_f32.powi(-71),
    );

    let large64 = 2.0_f64.powi(600);
    let small64 = 2.0_f64.powi(-600);
    assert_curve_point([large64, -large64 / 2.0, small64], 2.0_f64.powi(-602));
    assert_curve_point([large64, small64, -large64], 2.0_f64.powi(-601));
    let boundary_large64 = 2.0_f64.powi(475);
    assert_curve_point(
        [
            boundary_large64,
            1.5 * 2.0_f64.powi(-600),
            -boundary_large64,
        ],
        1.5 * 2.0_f64.powi(-601),
    );
}

/// The tangent of a dyadic linear curve evaluates exactly at `f32`:
/// every knot, control point, and parameter is dyadic, so the
/// degree-lowered recurrence involves no rounding, and the analytic
/// value `C' = (P₁ − P₀)/(ξᵢ₊₁ − ξᵢ) = P₁ − P₀` is reproduced bit-for-bit.
#[test]
fn f32_derivative_of_dyadic_linear_curve_is_exact() {
    let pts = vec![
        SVector::<f32, 3>::new(0.0, 0.0, 0.0),
        SVector::<f32, 3>::new(1.0, 0.5, 0.25),
    ];
    let curve = BSplineCurve::<3, f32>::clamped(pts, 1);
    let (_, tan) = curve.point_and_tangent(0.5);
    assert_eq!(tan[0].to_bits(), 1.0_f32.to_bits());
    assert_eq!(tan[1].to_bits(), 0.5_f32.to_bits());
    assert_eq!(tan[2].to_bits(), 0.25_f32.to_bits());
}

/// An unclamped knot vector defines the curve on `[ξₚ, ξₙ₊₁]` only.
#[test]
fn unclamped_curve_is_defined_on_its_active_span() {
    let kv = KnotVector::try_new(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
    let cps = vec![
        SVector::<f64, 2>::new(0.0, 0.0),
        SVector::<f64, 2>::new(1.0, 1.0),
        SVector::<f64, 2>::new(2.0, 0.0),
    ];
    let curve = BSplineCurve::new(cps, kv, 2).unwrap();
    assert_eq!(curve.domain(), (2.0, 3.0));
    // Uniform quadratic weights at the middle of a span are 1/8, 6/8, 1/8.
    let mid = curve.point(2.5);
    assert!((mid.x - 1.0).abs() < 1e-15 && (mid.y - 0.75).abs() < 1e-15);
    // Every sample lies in the domain, including the right end.
    assert_eq!(curve.sample_uniform(5).len(), 5);
    let nurbs = NurbsCurve::from_bspline(curve.clone());
    assert_eq!(nurbs.domain(), (2.0, 3.0));
    assert_eq!(nurbs.point(3.0), curve.point(3.0));
    assert!(std::panic::catch_unwind(|| curve.point(0.5)).is_err());
    assert!(std::panic::catch_unwind(|| curve.point(4.0)).is_err());
}

#[test]
fn fewer_control_points_than_order_is_an_error() {
    let kv = KnotVector::try_new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let cps = vec![
        SVector::<f64, 2>::new(0.0, 0.0),
        SVector::<f64, 2>::new(1.0, 1.0),
    ];
    assert_eq!(
        BSplineCurve::new(cps.clone(), kv.clone(), 3).unwrap_err(),
        CurveError::TooFewControlPoints {
            got: 2,
            required: 4
        }
    );
    assert_eq!(
        NurbsCurve::new(cps, vec![1.0, 1.0], kv, 3).unwrap_err(),
        CurveError::TooFewControlPoints {
            got: 2,
            required: 4
        }
    );
}
