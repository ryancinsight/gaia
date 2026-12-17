//! Scalar type abstraction — zero-cost generic floating-point precision.
//!
//! # Design
//!
//! Instead of a compile-time feature flag that forces a single precision
//! across the whole crate, every mesh type is generic over `T: Scalar`.
//! Monomorphisation generates optimal machine code per instantiation —
//! identical to a hand-written `f64`-only implementation — while letting
//! callers freely mix `IndexedMesh<f32>` and `IndexedMesh<f64>` in one
//! binary without recompilation.
//!
//! # Theorem: Scalar completeness
//!
//! **Statement**: `Scalar` covers exactly the floating-point types that
//! support all mesh-geometry operations required by `gaia`.
//!
//! **Proof sketch**: `eunomia::RealField` provides a complete ordered field
//! with the algebraic/trigonometric operations needed for vector maths over the
//! `leto` geometry types, plus `infinity`/`neg_infinity`/`floor`/`sqrt`/
//! `min_scalar`/`max_scalar` and lossless `to_f64` conversion for human-readable
//! outputs.  The sealed super-trait restricts the impl set to `{f32, f64}`,
//! matching IEEE 754 hardware support.

use aequitas::systems::si::quantities::Length;
use leto::geometry::{Point3, Vector3};

// ── Sealed trait ──────────────────────────────────────────────────────────────
// Prevents downstream crates from implementing `Scalar` for arbitrary types.
mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Zero-cost generic floating-point scalar for all CFD mesh operations.
///
/// Implemented only by `f32` and `f64`.  Mesh types parameterised by
/// `T: Scalar` monomorphise to zero-overhead code, equivalent to writing a
/// separate `f32` and `f64` implementation by hand.
///
/// # Choosing between precisions
///
/// | Precision | Tolerance | Use case |
/// |-----------|-----------|----------|
/// | `f64` (default) | 1 nm | High-fidelity CFD, validation, export to `OpenFOAM` |
/// | `f32` | 10 µm | GPU-side geometry staging where bandwidth matters |
///
/// # Example
///
/// ```rust
/// use gaia::IndexedMesh;
///
/// // Both coexist in the same binary — no feature flag, no recompilation:
/// let hi: IndexedMesh<f64> = IndexedMesh::new();
/// let lo: IndexedMesh<f32> = IndexedMesh::new();
/// assert_eq!(hi.vertex_count(), 0);
/// assert_eq!(lo.vertex_count(), 0);
/// ```
///
/// # Converting counts
///
/// `Scalar` extends `eunomia::RealField`, so element counts and signed
/// indices convert through `eunomia::FloatElement::from_count` and
/// `from_integer`, which round to nearest with ties to even and are exact
/// below 2^24 for `f32` and 2^53 for `f64`:
///
/// ```rust
/// use eunomia::FloatElement;
/// use gaia::domain::core::scalar::Scalar;
///
/// fn mean<T: Scalar>(sum: T, count: usize) -> T {
///     sum / T::from_usize(count)
/// }
///
/// assert_eq!(mean(6.0_f64, 3), 2.0);
/// assert_eq!(mean(6.0_f32, 3), 2.0);
/// assert_eq!(f64::from_integer(-7), -7.0);
/// ```
pub trait Scalar: eunomia::RealField + std::fmt::Display + private::Sealed {
    /// Absolute geometry tolerance appropriate for this precision.
    ///
    /// - `f64` → `1 × 10⁻⁹` m  (sub-nanometer; millifluidic mm-scale geometry)
    /// - `f32` → `1 × 10⁻⁵` m  (10 µm; bounded by single-precision rounding)
    fn tolerance() -> Length<Self>;

    /// Convert an `f64` literal to this scalar type.
    ///
    /// **Deliberately shadows `eunomia::FloatElement::from_f64`** (whose
    /// wrapper path uses precision-preserving odd rounding for narrow formats).
    /// This version is the crate's explicit f64-to-f32 narrowing seam: for
    /// `f64` it is a zero-cost identity; for the primitive `f32` it delegates
    /// to `FloatElement::from_f64`, whose contract is Rust round-to-nearest
    /// narrowing at this explicit boundary.
    ///
    /// Always qualify at call sites as `<T as Scalar>::from_f64(v)` to avoid
    /// ambiguity with the `FloatElement` supertrait method.
    fn from_f64(v: f64) -> Self;

    /// Convert a collection length/count into this scalar via Eunomia's
    /// exact count-conversion seam.
    #[inline]
    #[must_use]
    fn from_usize(v: usize) -> Self {
        <Self as eunomia::FloatElement>::from_count(v)
    }

    /// Convert a signed integer constant to this scalar type.
    ///
    /// Delegates to [`eunomia::FloatElement::from_integer`]; exact for
    /// `|k| ≤ 2²⁴` in `f32` and `|k| ≤ 2⁵³` in `f64`. Use instead of
    /// `from_f64(2.0)` / `from_f64(3.0)` etc. so integer constants use the
    /// integer-to-float path rather than the f64-narrowing seam.
    #[inline]
    #[must_use]
    fn from_int(k: i32) -> Self {
        <Self as eunomia::FloatElement>::from_integer(i64::from(k))
    }

    /// Compare values using the IEEE 754 total order, including signed zero and NaN.
    ///
    /// ```
    /// use gaia::domain::core::scalar::Scalar;
    ///
    /// assert_eq!(
    ///     Scalar::total_cmp(&-0.0_f64, &0.0_f64),
    ///     core::cmp::Ordering::Less
    /// );
    /// ```
    fn total_cmp(&self, other: &Self) -> core::cmp::Ordering;

    /// Squared tolerance — avoids `sqrt` in distance comparisons.
    #[inline]
    #[must_use]
    fn tolerance_sq() -> Self {
        let t = Self::tolerance().into_base();
        t * t
    }
}

impl Scalar for f64 {
    #[inline]
    fn tolerance() -> Length<Self> {
        Length::from_base(1e-9)
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn total_cmp(&self, other: &Self) -> core::cmp::Ordering {
        f64::total_cmp(self, other)
    }
}

impl Scalar for f32 {
    #[inline]
    fn tolerance() -> Length<Self> {
        Length::from_base(1e-5_f32)
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        <Self as eunomia::FloatElement>::from_f64(v)
    }
    #[inline]
    fn total_cmp(&self, other: &Self) -> core::cmp::Ordering {
        f32::total_cmp(self, other)
    }
}

// ── Default-precision convenience aliases ─────────────────────────────────────

/// Default scalar precision — `f64` for sub-nanometer millifluidic accuracy.
///
/// All existing code that references `Real` continues to compile unchanged.
/// New code should prefer the generic `T: Scalar` pattern.
pub type Real = f64;

/// 3-D point at default (`f64`) precision.
pub type Point3r = Point3<Real>;

/// 3-D vector at default (`f64`) precision.
pub type Vector3r = Vector3<Real>;

/// Absolute geometry tolerance at default precision (1 nm).
pub const TOLERANCE: Real = 1e-9;

/// Squared tolerance at default precision — avoids `sqrt` in distance checks.
pub const TOLERANCE_SQ: Real = TOLERANCE * TOLERANCE;

// ── Generic sanitisation helpers ──────────────────────────────────────────────

/// Replace NaN or ±Inf with zero — generic over any `T: Scalar`.
#[inline]
pub fn sanitize<T: Scalar>(v: T) -> T {
    if <T as eunomia::NumericElement>::is_finite(v) {
        v
    } else {
        <T as eunomia::NumericElement>::ZERO
    }
}

/// Replace NaN / ±Inf components of a point with zero — generic.
#[inline]
pub fn sanitize_point<T: Scalar>(p: &Point3<T>) -> Point3<T> {
    Point3::new(sanitize(p.x), sanitize(p.y), sanitize(p.z))
}

/// Replace NaN / ±Inf components of a vector with zero — generic.
#[inline]
pub fn sanitize_vector<T: Scalar>(v: &Vector3<T>) -> Vector3<T> {
    Vector3::new(sanitize(v.x), sanitize(v.y), sanitize(v.z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_ordering() {
        assert!(
            f64::from(f32::tolerance().into_base()) > f64::tolerance().into_base(),
            "f32 tolerance must be coarser than f64"
        );
    }

    #[test]
    fn explicit_narrowing_preserves_ieee_rounding_boundaries() {
        // IEEE 754 binary64 inputs: signed zero, infinity, the midpoint of
        // adjacent binary32 values near 1, and the subnormal zero midpoint.
        // Ties choose the even binary32 significand; one binary64 ULP above
        // each midpoint chooses the next binary32 value.
        for (input, expected) in [
            (0x0000_0000_0000_0000, 0x0000_0000),
            (0x8000_0000_0000_0000, 0x8000_0000),
            (0x7ff0_0000_0000_0000, 0x7f80_0000),
            (0xfff0_0000_0000_0000, 0xff80_0000),
            (0x3ff0_0000_1000_0000, 0x3f80_0000),
            (0x3ff0_0000_1000_0001, 0x3f80_0001),
            (0x3690_0000_0000_0000, 0x0000_0000),
            (0x3690_0000_0000_0001, 0x0000_0001),
            (0x36a0_0000_0000_0000, 0x0000_0001),
        ] {
            assert_eq!(
                <f32 as Scalar>::from_f64(f64::from_bits(input)).to_bits(),
                expected
            );
        }
    }

    #[test]
    fn total_order_distinguishes_signed_zero() {
        fn assert_total_order<T: Scalar>() {
            let negative_zero = -T::ZERO;
            let positive_zero = T::ZERO;
            let infinity = <T as eunomia::RealField>::infinity();
            let nan = <T as eunomia::RealField>::nan();
            assert_eq!(
                <T as Scalar>::total_cmp(&negative_zero, &positive_zero),
                core::cmp::Ordering::Less
            );
            assert_eq!(
                <T as Scalar>::total_cmp(&infinity, &nan),
                core::cmp::Ordering::Less
            );
        }

        assert_total_order::<f32>();
        assert_total_order::<f64>();
    }

    #[test]
    fn from_f64_identity_f64() {
        assert_eq!(f64::from_f64(1.0_f64).to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn from_f64_cast_f32() {
        let v: f32 = f32::from_f64(0.5_f64);
        assert!((v - 0.5_f32).abs() < 1e-7, "f32 cast must be accurate");
    }

    #[test]
    fn sanitize_finite_passthrough() {
        assert_eq!(sanitize(1.5_f64).to_bits(), 1.5_f64.to_bits());
        assert_eq!(sanitize(1.5_f32).to_bits(), 1.5_f32.to_bits());
    }

    #[test]
    fn sanitize_nan_to_zero() {
        assert_eq!(sanitize(f64::NAN).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sanitize(f32::NAN).to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn sanitize_inf_to_zero() {
        assert_eq!(sanitize(f64::INFINITY).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sanitize(f32::NEG_INFINITY).to_bits(), 0.0_f32.to_bits());
    }
}
