//! Quality metric definitions.

use crate::domain::core::scalar::Scalar;
use eunomia::NumericElement;

/// A quality metric measurement.
///
/// `Q` is what was measured: a bare number for angles and ratios, an aequitas
/// quantity where the number would depend on a unit.
#[derive(Clone, Debug)]
pub struct QualityMetric<Q = f64> {
    /// Minimum value across all elements.
    pub min: Q,
    /// Maximum value across all elements.
    pub max: Q,
    /// Mean value across all elements.
    pub mean: Q,
    /// Number of elements measured.
    pub count: usize,
}

impl QualityMetric {
    /// This metric, with every value stated as the quantity `quantity` makes of
    /// it.
    pub(crate) fn typed<Q>(self, quantity: impl Fn(f64) -> Q) -> QualityMetric<Q> {
        QualityMetric {
            min: quantity(self.min),
            max: quantity(self.max),
            mean: quantity(self.mean),
            count: self.count,
        }
    }
}

impl QualityMetric {
    /// Create from a slice of values.
    pub fn from_values(values: &[f64]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        if values.iter().any(|value| value.is_nan()) {
            return Some(Self {
                min: f64::NAN,
                max: f64::NAN,
                mean: f64::NAN,
                count: values.len(),
            });
        }
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum = values
            .iter()
            .copied()
            .fold(<f64 as NumericElement>::ZERO, |acc, value| acc + value);
        let count = <f64 as Scalar>::from_usize(values.len());
        Some(Self {
            min,
            max,
            mean: sum / count,
            count: values.len(),
        })
    }

    /// Create a report metric from native-precision values.
    ///
    /// The extrema and sum are reduced in `T` and converted to `f64` only at
    /// the reporting boundary. This keeps validation arithmetic in the mesh's
    /// scalar precision instead of silently widening `f32` geometry.
    pub fn from_scalar_values_direct<T: Scalar>(values: &[T]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        if values.iter().copied().any(<T as NumericElement>::is_nan) {
            return Some(Self {
                min: f64::NAN,
                max: f64::NAN,
                mean: f64::NAN,
                count: values.len(),
            });
        }
        let min = values
            .iter()
            .copied()
            .fold(<T as NumericElement>::INFINITY, |lhs, rhs| {
                lhs.min_scalar(rhs)
            });
        let max = values
            .iter()
            .copied()
            .fold(-<T as NumericElement>::INFINITY, |lhs, rhs| {
                lhs.max_scalar(rhs)
            });
        let sum = values
            .iter()
            .copied()
            .fold(<T as NumericElement>::ZERO, |sum, value| sum + value);
        let count = <T as Scalar>::from_usize(values.len());
        Some(Self {
            min: min.to_f64(),
            max: max.to_f64(),
            mean: (sum / count).to_f64(),
            count: values.len(),
        })
    }

    /// Create a report metric from native-precision values.
    ///
    /// Compatibility wrapper around [`Self::from_scalar_values_direct`].
    pub fn from_scalar_values<T: Scalar>(values: &[T]) -> Option<Self> {
        Self::from_scalar_values_direct(values)
    }

    /// Number of elements below a threshold.
    #[must_use]
    pub fn count_below(values: &[f64], threshold: f64) -> usize {
        Self::count_below_scalar(values, threshold)
    }

    /// Generic version of `count_below` over any `T: Scalar`.
    #[must_use]
    pub fn count_below_scalar<T: Scalar + PartialOrd>(values: &[T], threshold: T) -> usize {
        values.iter().filter(|&&v| v < threshold).count()
    }
}
