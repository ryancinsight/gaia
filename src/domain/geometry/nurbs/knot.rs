//! # Knot Vector
//!
//! A knot vector `Ξ = {ξ₀, ξ₁, …, ξₘ}` is a non-decreasing sequence of
//! parameter values that partitions the parameter domain.  For a B-spline of
//! degree `p` with `n+1` control points, the knot vector has `m+1 = n+p+2`
//! entries.
//!
//! ## Valid knot vectors
//!
//! A knot vector is *valid* for degree `p` and `n+1` control points iff:
//! 1. It is non-decreasing: `ξᵢ ≤ ξᵢ₊₁` for all `i`.
//! 2. It has exactly `n + p + 2` entries.
//!
//! A *clamped* (open) knot vector has the first and last knot repeated `p+1`
//! times, so the curve interpolates its first and last control points.
//!
//! ## Span search
//!
//! Given a parameter value `ξ`, the **active knot span** is the index `i`
//! such that `ξᵢ ≤ ξ < ξᵢ₊₁` and `ξᵢ < ξᵢ₊₁`.
//! (At the right boundary `ξ = ξₙ₊₁` we return `i = n`.)
//!
//! Binary search gives O(log m) lookup.

use crate::domain::core::scalar::Scalar;
use eunomia::NumericElement;

/// A validated knot vector, generic over the scalar seam.
///
/// Cloned cheaply — internally backed by a `Vec<T>`.
#[derive(Clone, Debug, PartialEq)]
pub struct KnotVector<T = f64> {
    knots: Vec<T>,
}

impl<T: Scalar> KnotVector<T> {
    /// Create from a raw vector, validating non-decreasingness.
    ///
    /// # Errors
    /// Returns `Err` if the vector is empty or has a decreasing pair.
    pub fn try_new(knots: Vec<T>) -> Result<Self, KnotError> {
        if knots.is_empty() {
            return Err(KnotError::Empty);
        }
        for i in 0..knots.len() - 1 {
            if knots[i] > knots[i + 1] {
                return Err(KnotError::Decreasing { index: i });
            }
        }
        Ok(Self { knots })
    }

    /// Create without validation (caller guarantees non-decreasingness).
    ///
    /// # Safety (logical, not memory)
    /// Providing a decreasing knot vector leads to incorrect basis evaluation
    /// but not undefined memory behavior.
    #[must_use]
    pub fn new_unchecked(knots: Vec<T>) -> Self {
        Self { knots }
    }

    /// Construct a **clamped uniform** knot vector for degree `p` and
    /// `n+1` control points.
    ///
    /// The result is `{0,…,0, 1/(m-2p), 2/(m-2p), …, 1,…,1}` where the
    /// first and last knot are repeated `p+1` times.
    ///
    /// # Panics
    /// Panics if `n < p` (not enough control points for the degree).
    #[must_use]
    pub fn clamped_uniform(n: usize, p: usize) -> Self {
        assert!(n >= p, "need at least p+1 control points for degree p");
        let m = n + p + 1; // last knot index
        let interior = m - 2 * p; // number of interior knot spans
        let mut knots = Vec::with_capacity(m + 1);
        let zero = <T as NumericElement>::ZERO;
        let one = <T as NumericElement>::ONE;
        // p+1 zeros
        for _ in 0..=p {
            knots.push(zero);
        }
        // interior knots
        for j in 1..interior {
            knots.push(T::from_count(j) / T::from_count(interior));
        }
        // p+1 ones
        for _ in 0..=p {
            knots.push(one);
        }
        debug_assert_eq!(knots.len(), m + 1);
        Self { knots }
    }

    /// [`Self::find_span`] for a spline of degree `p` with `n + 1` control
    /// points. The span is at least `p`, so `span - p` indexes the first of
    /// the `p + 1` control points that act at `t`.
    ///
    /// # Panics
    ///
    /// Panics if `t` is outside [`Self::active_domain`].
    #[must_use]
    pub fn find_active_span(&self, t: T, n: usize, p: usize) -> usize {
        let (lo, hi) = self.active_domain(n, p);
        assert!(
            t >= lo && t <= hi,
            "parameter {t} outside spline domain [{lo}, {hi}]"
        );
        self.find_span(t, n).max(p)
    }

    /// Number of knots (= `n + p + 2` for a valid B-spline).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.knots.len()
    }

    /// Returns `true` when the knot vector has no entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.knots.is_empty()
    }

    /// Raw slice of knot values.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.knots
    }

    /// Get knot value by index.
    #[inline]
    #[must_use]
    pub fn get(&self, i: usize) -> T {
        self.knots[i]
    }

    /// The parameter domain: `[knots[0], knots[last]]`.
    ///
    /// # Panics
    ///
    /// Panics if the knot vector is empty, which violates the non-empty
    /// construction invariant enforced by `KnotVector`.
    #[must_use]
    pub fn domain(&self) -> (T, T) {
        (
            *self
                .knots
                .first()
                .expect("invariant: KnotVector is non-empty by construction"),
            *self
                .knots
                .last()
                .expect("invariant: KnotVector is non-empty by construction"),
        )
    }

    /// The domain on which `n + 1` basis functions of degree `p` sum to one:
    /// `[ξₚ, ξₙ₊₁]` (Piegl & Tiller, *The NURBS Book*, eq. 2.4).
    ///
    /// For a clamped knot vector this is [`Self::domain`]. For any other it
    /// is narrower: outside it fewer than `p + 1` basis functions are nonzero
    /// and a curve is not defined.
    ///
    /// # Panics
    ///
    /// Panics if the vector has fewer than `n + 2` knots or `p > n + 1`.
    #[must_use]
    pub fn active_domain(&self, n: usize, p: usize) -> (T, T) {
        assert!(
            p <= n + 1 && n + 1 < self.knots.len(),
            "invariant: degree {p} and last control index {n} fit {} knots",
            self.knots.len()
        );
        (self.knots[p], self.knots[n + 1])
    }

    /// Find the knot span index `i` such that `ξᵢ ≤ ξ < ξᵢ₊₁`.
    ///
    /// Uses binary search — O(log m).
    ///
    /// At the right boundary (`ξ == ξₙ₊₁`), returns the last non-zero-length
    /// span.  This makes the parameter domain a half-open interval
    /// `[ξ₀, ξₙ₊₁)` with a special-case for the right endpoint.
    ///
    /// # Panics
    /// Panics if `ξ` is outside `[ξ₀, ξₙ₊₁]`. Past `ξₙ₊₁` no span among
    /// the first `n + 1` holds the parameter.
    #[must_use]
    pub fn find_span(&self, t: T, n: usize) -> usize {
        let lo = self.domain().0;
        let hi = self.knots[n + 1];
        assert!(
            t >= lo && t <= hi,
            "parameter {t} outside knot domain [{lo}, {hi}]"
        );
        // Special case: right boundary
        if t == self.knots[n + 1] {
            // Walk back to the last non-degenerate span
            let mut span = n;
            while span > 0 && self.knots[span] == self.knots[span + 1] {
                span -= 1;
            }
            return span;
        }
        // Binary search in knots[0..=n+1]
        let mut low = 0usize;
        let mut high = n + 1;
        let mut mid = usize::midpoint(low, high);
        while t < self.knots[mid] || t >= self.knots[mid + 1] {
            if t < self.knots[mid] {
                high = mid;
            } else {
                low = mid;
            }
            mid = usize::midpoint(low, high);
        }
        mid
    }

    /// Return the multiplicity of knot value `t` (number of times it appears).
    #[must_use]
    pub fn multiplicity(&self, t: T) -> usize {
        let tie = <T as Scalar>::from_f64(1e-14);
        self.knots.iter().filter(|&&k| (k - t).abs() < tie).count()
    }

    /// Return `true` if this is a clamped (open) knot vector for degree `p`:
    /// the first `p+1` entries are equal and the last `p+1` entries are equal.
    #[must_use]
    pub fn is_clamped(&self, p: usize) -> bool {
        let m = self.knots.len() - 1;
        if m < 2 * p {
            return false;
        }
        let tie = <T as Scalar>::from_f64(1e-14);
        let first = self.knots[0];
        let last = self.knots[m];
        self.knots[..=p].iter().all(|&k| (k - first).abs() < tie)
            && self.knots[m - p..].iter().all(|&k| (k - last).abs() < tie)
    }
}

use thiserror::Error as ThisError;

/// Error produced when constructing an invalid [`KnotVector`].
#[derive(Clone, Debug, PartialEq, ThisError)]
pub enum KnotError {
    /// Empty knot vector.
    #[error("knot vector is empty")]
    Empty,
    /// Knot at `index+1` is less than knot at `index`.
    #[error("knot vector is decreasing at index {index}")]
    Decreasing {
        /// Index of the first offending pair.
        index: usize,
    },
    /// The number of knots is inconsistent with degree and control-point count.
    #[error("knot vector has {got} entries; expected {expected}")]
    WrongLength {
        /// Number of knots provided.
        got: usize,
        /// Number of knots expected.
        expected: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_fails() {
        assert_eq!(
            KnotVector::try_new(Vec::<f64>::new()),
            Err(KnotError::Empty)
        );
    }

    #[test]
    fn decreasing_fails() {
        let r = KnotVector::try_new(vec![0.0, 1.0, 0.5]);
        assert!(matches!(r, Err(KnotError::Decreasing { index: 1 })));
    }

    #[test]
    fn clamped_uniform_cubic() {
        // Cubic (p=3) with 6 control points (n=5): m = 5+3+1 = 9, 10 knots
        let kv = KnotVector::<f64>::clamped_uniform(5, 3);
        assert_eq!(kv.len(), 10);
        assert!(kv.is_clamped(3));
        assert_eq!(kv.get(0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(kv.get(9).to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn find_span_basic() {
        // Linear (p=1), 3 control points: knots = [0, 0, 0.5, 1, 1]
        let kv = KnotVector::<f64>::try_new(vec![0.0, 0.0, 0.5, 1.0, 1.0]).unwrap();
        // n = 3 - 1 = 2 (number of control points - 1)
        let n = 2;
        assert_eq!(kv.find_span(0.0, n), 1);
        assert_eq!(kv.find_span(0.25, n), 1);
        assert_eq!(kv.find_span(0.5, n), 2);
        assert_eq!(kv.find_span(0.75, n), 2);
        assert_eq!(kv.find_span(1.0, n), 2); // right boundary
    }

    #[test]
    fn multiplicity() {
        let kv = KnotVector::<f64>::try_new(vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]).unwrap();
        assert_eq!(kv.multiplicity(0.0), 3);
        assert_eq!(kv.multiplicity(0.5), 1);
        assert_eq!(kv.multiplicity(1.0), 3);
    }

    /// The scalar seam monomorphizes: the `f32` instantiation must produce
    /// the same span indices and multiplicities the `f64` instantiation
    /// computes for knot values exactly representable at both precisions.
    #[test]
    fn f32_instantiation_matches_f64_on_dyadic_knots() {
        let kv64 = KnotVector::<f64>::try_new(vec![0.0, 0.0, 0.25, 0.5, 1.0, 1.0]).unwrap();
        let kv32 = KnotVector::<f32>::try_new(vec![0.0, 0.0, 0.25, 0.5, 1.0, 1.0]).unwrap();
        for &t in &[0.0_f32, 0.125, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(
                kv32.find_span(t, 3),
                kv64.find_span(f64::from(t), 3),
                "span must agree at t = {t}"
            );
            assert_eq!(kv32.multiplicity(t), kv64.multiplicity(f64::from(t)));
        }
        assert!(kv32.is_clamped(1) && kv64.is_clamped(1));
    }
}
