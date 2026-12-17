//! Centered sample coordinates and nearest-sample assignment.

use aequitas::systems::si::quantities::Length;
use eunomia::{convert::IntegerTarget, FloatElement};

use crate::quantity::{AxisSpacing, WorldPosition};
use crate::uniform_displacement;

#[inline]
fn midpoint<T: FloatElement>(count: usize) -> T {
    T::from_f64(0.5) * T::from_count(count.saturating_sub(1))
}

/// Position of an axis sample relative to the midpoint of the first and last samples.
///
/// The caller supplies a nonempty axis and positive spacing. Fractional and
/// out-of-range indices are evaluated without clipping.
#[inline]
#[must_use]
pub fn centered_sample_position(
    count: usize,
    index: f64,
    spacing: AxisSpacing<f64>,
) -> WorldPosition<f64> {
    WorldPosition::from_length(centered_sample_position_native(
        count,
        index,
        spacing.length(),
    ))
}

#[inline]
pub(crate) fn centered_sample_position_native<T: FloatElement>(
    count: usize,
    index: T,
    spacing: Length<T>,
) -> Length<T> {
    uniform_displacement(index - midpoint::<T>(count), spacing)
}

/// Continuous sample index for a position relative to the midpoint of the axis.
///
/// The caller supplies a nonempty axis and positive spacing. The result is
/// not clipped. Position and spacing are both interpreted in SI metres.
#[inline]
#[must_use]
pub fn centered_sample_index(
    count: usize,
    position: WorldPosition<f64>,
    spacing: AxisSpacing<f64>,
) -> f64 {
    centered_sample_index_native(count, position.length(), spacing.length())
}

#[inline]
pub(crate) fn centered_sample_index_native<T: FloatElement>(
    count: usize,
    position: Length<T>,
    spacing: Length<T>,
) -> T {
    *position.as_base() / *spacing.as_base() + midpoint::<T>(count)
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
    position: WorldPosition<f64>,
    spacing: AxisSpacing<f64>,
) -> Option<usize> {
    nearest_centered_sample_within_endpoints_native(count, position.length(), spacing.length())
}

#[inline]
pub(crate) fn nearest_centered_sample_within_endpoints_native<T: FloatElement>(
    count: usize,
    position: Length<T>,
    spacing: Length<T>,
) -> Option<usize> {
    let last = count.checked_sub(1)?;
    let span = *uniform_displacement(T::from_count(last), spacing).as_base();
    let half = T::from_f64(0.5) * span;
    let coordinate = *position.as_base();
    let step = *spacing.as_base();
    if step <= T::ZERO
        || !span.is_finite()
        || !coordinate.is_finite()
        || coordinate < T::ZERO - half
        || coordinate > half
    {
        return None;
    }
    if coordinate == T::ZERO - half {
        return Some(0);
    }
    if coordinate == half {
        return Some(last);
    }
    nearest_sample_index(count, ((half + coordinate) / step).to_f64())
}
