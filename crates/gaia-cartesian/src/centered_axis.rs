//! Centered sample coordinates and nearest-sample assignment.

use aequitas::systems::si::quantities::Length;
use eunomia::{convert::IntegerTarget, FloatElement};

use crate::uniform_displacement;

#[inline]
fn midpoint(count: usize) -> f64 {
    0.5 * f64::from_count(count.saturating_sub(1))
}

/// Position of an axis sample relative to the midpoint of the first and last samples.
///
/// The caller supplies a nonempty axis and positive spacing. Fractional and
/// out-of-range indices are evaluated without clipping.
#[inline]
#[must_use]
pub fn centered_sample_position(count: usize, index: f64, spacing: Length<f64>) -> Length<f64> {
    uniform_displacement(index - midpoint(count), spacing)
}

/// Continuous sample index for a position relative to the midpoint of the axis.
///
/// The caller supplies a nonempty axis and positive spacing. The result is
/// not clipped. Position and spacing are both interpreted in SI metres.
#[inline]
#[must_use]
pub fn centered_sample_index(count: usize, position: Length<f64>, spacing: Length<f64>) -> f64 {
    *position.as_base() / *spacing.as_base() + midpoint(count)
}

/// Round a continuous index to the nearest sample, rejecting outside indices.
///
/// Half ties round away from zero. The rounding step precedes the bounds
/// check, so the admitted interval is open at both outer half-sample edges.
#[inline]
#[must_use]
pub fn nearest_sample_index(count: usize, index: f64) -> Option<usize> {
    let rounded = FloatElement::round(index);
    if !rounded.is_finite() || rounded < 0.0 {
        return None;
    }
    let candidate = usize::from_truncated(rounded);
    (candidate < count).then_some(candidate)
}

/// Round a continuous index to the nearest sample and clamp to the axis.
///
/// An empty axis or a NaN index returns `None`. Infinite indices select the
/// corresponding end of the axis. Half ties round away from zero.
#[inline]
#[must_use]
pub fn nearest_sample_index_clamped(count: usize, index: f64) -> Option<usize> {
    let last = count.checked_sub(1)?;
    if index.is_nan() {
        return None;
    }
    Some(usize::from_truncated(FloatElement::round(index)).min(last))
}

/// Select the nearest centered sample for a point between the endpoint samples.
///
/// The caller supplies positive spacing. The first and last sample positions
/// are included. Points outside their span or with a nonfinite position are
/// rejected. An empty axis has no sample.
#[inline]
#[must_use]
pub fn nearest_centered_sample_within_endpoints(
    count: usize,
    position: Length<f64>,
    spacing: Length<f64>,
) -> Option<usize> {
    let last = count.checked_sub(1)?;
    let span = *uniform_displacement(f64::from_count(last), spacing).as_base();
    let local = 0.5 * span + *position.as_base();
    if !local.is_finite() || local < 0.0 || local > span {
        return None;
    }
    nearest_sample_index(count, local / *spacing.as_base())
}
