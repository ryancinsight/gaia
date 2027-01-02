//! Fixed-width histogram for mesh quality distributions.
//!
//! ## Complexity
//!
//! | Operation | Complexity | Notes |
//! |-----------|------------|-------|
//! | `compute` | O(n)       | n = value count |
//! | `exact_percentile` | O(n log n) | strictly sort-based exact percentile |
//!
//! ## References
//!
//! Sturges, H.A. (1926). "The Choice of a Class Interval". *JASA* 21(153): 65-66.

use crate::domain::core::scalar::Scalar;
use eunomia::{FloatElement, NumericElement};
use std::ops::{Add, Mul, Sub};

/// Compute the exact p-th percentile (0.0 = min, 1.0 = max) from a slice of values.
///
/// Non-finite values (NaN, +/-Inf) are ignored.
#[must_use]
pub fn exact_percentile(values: &[f64], p: f64) -> Option<f64> {
    exact_percentile_scalar::<f64>(values, p)
}

/// Generic exact percentile over any `T: Scalar`.
///
/// Non-finite values are ignored. Complexity O(n log n).
#[must_use]
pub(crate) fn exact_percentile_scalar<T: Scalar>(values: &[T], p: f64) -> Option<T> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the rounded percentile position is clamped into the finite slice bounds before the checked integer conversion"
    )]
    fn rounded_index(value: f64) -> usize {
        usize::try_from(value.round() as i64).expect("percentile index fits in usize")
    }

    let mut finite: Vec<T> = values
        .iter()
        .copied()
        .filter(|v| <T as NumericElement>::is_finite(*v))
        .collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let target_position = p.clamp(0.0, 1.0) * (finite.len() - 1) as f64;
    let target_idx = rounded_index(target_position);
    Some(finite[target_idx])
}

// ── Public histogram ────────────────────────────────────────────────────

/// Fixed-width histogram over a set of values.
///
/// `Q` is what was measured: a bare number, or an aequitas quantity.
///
/// `edges` has `n_bins + 1` elements: `edges[i]` is the left boundary of bin `i`,
/// and `edges[n_bins]` is the right boundary of the last bin.
/// `bins[i]` is the count of values in `[edges[i], edges[i+1])`.
/// Values exactly equal to `max` fall into the last bin. Values that are all equal
/// have no range to divide: they are in the last bin, and the bins have no width.
#[derive(Clone, Debug)]
pub struct Histogram<Q = f64> {
    /// Per-bin counts.
    pub bins: Vec<usize>,
    /// Bin boundary values; length = `bins.len() + 1`.
    pub edges: Vec<Q>,
    /// Minimum value observed.
    pub min: Q,
    /// Maximum value observed.
    pub max: Q,
}

impl Histogram {
    /// Build a fixed-width histogram from `values` with `n_bins` bins.
    ///
    /// Returns `None` when `values` is empty or `n_bins` is zero.
    ///
    /// All finite values are bucketed. Non-finite values (NaN, +/-Inf) are silently
    /// skipped so that degenerate triangle metrics do not corrupt the histogram.
    #[must_use]
    pub fn compute(values: &[f64], n_bins: usize) -> Option<Self> {
        HistogramT::compute(values, n_bins).map(HistogramT::into_real_histogram)
    }

    /// This histogram, with every value stated as the quantity `quantity` makes
    /// of it.
    pub(crate) fn typed<Q>(self, quantity: impl Fn(f64) -> Q) -> Histogram<Q> {
        Histogram {
            bins: self.bins,
            min: quantity(self.min),
            max: quantity(self.max),
            edges: self.edges.into_iter().map(quantity).collect(),
        }
    }
}

impl<Q> Histogram<Q> {
    /// Number of bins.
    #[must_use]
    pub fn n_bins(&self) -> usize {
        self.bins.len()
    }
}

impl<Q> Histogram<Q>
where
    Q: Copy + Default + Add<Output = Q> + Sub<Output = Q> + Mul<f64, Output = Q>,
{
    /// Bin width (uniform).
    #[must_use]
    pub fn bin_width(&self) -> Q {
        if self.edges.len() < 2 {
            return Q::default();
        }
        self.edges[1] - self.edges[0]
    }

    /// Bin midpoint for bin index `i`.
    #[must_use]
    pub fn midpoint(&self, i: usize) -> Q {
        (self.edges[i] + self.edges[i + 1]) * 0.5
    }
}

// ── Generic histogram (T: Scalar) ─────────────────────────────────────────────

/// Fixed-width histogram generic over `T: Scalar`.
///
/// Keeps histogram arithmetic in the input precision; edges and extrema are
/// stored as `T`, not widened to `f64`.
#[derive(Clone, Debug)]
pub(crate) struct HistogramT<T> {
    /// Per-bin counts.
    pub bins: Vec<usize>,
    /// Bin boundary values; length = `bins.len() + 1`.
    pub edges: Vec<T>,
    /// Minimum value observed.
    pub min: T,
    /// Maximum value observed.
    pub max: T,
}

impl<T: Scalar> HistogramT<T> {
    /// Build a fixed-width histogram from `values` with `n_bins` bins.
    ///
    /// Returns `None` when `values` is empty or `n_bins` is zero.
    #[must_use]
    pub fn compute(values: &[T], n_bins: usize) -> Option<Self> {
        if values.is_empty() || n_bins == 0 {
            return None;
        }
        let finite: Vec<T> = values
            .iter()
            .copied()
            .filter(|v| <T as NumericElement>::is_finite(*v))
            .collect();
        if finite.is_empty() {
            return None;
        }
        let min = finite
            .iter()
            .copied()
            .fold(<T as NumericElement>::INFINITY, T::min_scalar);
        let max = finite
            .iter()
            .copied()
            .fold(-<T as NumericElement>::INFINITY, T::max_scalar);

        let edge_count = n_bins.checked_add(1)?;
        let mut edges = Vec::with_capacity(edge_count);
        let half = <T as Scalar>::from_f64(0.5);
        let two = <T as Scalar>::from_int(2);
        let n_f = <T as FloatElement>::from_count(n_bins);
        let raw_range = max - min;
        let range_overflowed = !<T as NumericElement>::is_finite(raw_range);
        let epsilon = T::EPSILON;
        let scale = min.abs().max(max.abs());
        let is_one_value = !range_overflowed && raw_range <= epsilon * scale;
        let half_min = min * half;
        let half_bin_w = if range_overflowed {
            (max * half - half_min) / n_f
        } else {
            <T as NumericElement>::ZERO
        };
        let bin_w = if is_one_value || range_overflowed {
            <T as NumericElement>::ZERO
        } else {
            raw_range / n_f
        };
        let deg_range = is_one_value
            || (if range_overflowed { half_bin_w } else { bin_w }) == <T as NumericElement>::ZERO;
        if deg_range {
            edges.resize(n_bins, min);
            edges.push(max + epsilon);
        } else if range_overflowed {
            edges.push(min);
            for i in 1..n_bins {
                let offset = <T as FloatElement>::from_count(i) * half_bin_w;
                edges.push(two * (half_min + offset));
            }
            let padded = max + scale * epsilon;
            edges.push(if <T as NumericElement>::is_finite(padded) {
                padded
            } else {
                max
            });
        } else {
            for i in 0..n_bins {
                edges.push(min + <T as FloatElement>::from_count(i) * bin_w);
            }
            let padded = max + scale * epsilon;
            edges.push(if <T as NumericElement>::is_finite(padded) {
                padded
            } else {
                max
            });
        }

        let mut bins = vec![0usize; n_bins];
        if deg_range {
            bins[n_bins - 1] = finite.len();
            return Some(Self {
                bins,
                edges,
                min,
                max,
            });
        }
        let max_bin_f = f64::from_count(n_bins - 1);
        for &v in &finite {
            let bucket_f = if range_overflowed {
                (v * half - half_min) / half_bin_w
            } else {
                (v - min) / bin_w
            };
            let floored = bucket_f.to_f64().floor();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "floored is verified finite and clamped into [0, n_bins - 1] before integer conversion"
            )]
            let idx = if !floored.is_finite() || floored <= 0.0 {
                0
            } else if floored >= max_bin_f {
                n_bins - 1
            } else {
                usize::try_from(floored as i64).expect("clamped bin index fits in usize")
            };
            bins[idx] += 1;
        }

        Some(Self {
            bins,
            edges,
            min,
            max,
        })
    }

    /// Number of bins.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "GAIA-003 keeps generic histogram helpers available for the upcoming analyzer/report migration even though the lib target does not consume them yet"
        )
    )]
    #[must_use]
    pub fn n_bins(&self) -> usize {
        self.bins.len()
    }

    /// Bin width (uniform).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "GAIA-003 keeps generic histogram helpers available for the upcoming analyzer/report migration even though the lib target does not consume them yet"
        )
    )]
    #[must_use]
    pub fn bin_width(&self) -> T {
        if self.edges.len() < 2 {
            return <T as NumericElement>::ZERO;
        }
        self.edges[1] - self.edges[0]
    }

    /// Bin midpoint for bin index `i`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "GAIA-003 keeps generic histogram helpers available for the upcoming analyzer/report migration even though the lib target does not consume them yet"
        )
    )]
    #[must_use]
    pub fn midpoint(&self, i: usize) -> T {
        let half = <T as Scalar>::from_f64(0.5);
        half * (self.edges[i] + self.edges[i + 1])
    }
}

impl HistogramT<f64> {
    /// Convert into the public `Histogram` type (zero-cost for `f64`).
    fn into_real_histogram(self) -> Histogram {
        Histogram {
            bins: self.bins,
            edges: self.edges,
            min: self.min,
            max: self.max,
        }
    }
}

#[cfg(test)]
mod tests;
