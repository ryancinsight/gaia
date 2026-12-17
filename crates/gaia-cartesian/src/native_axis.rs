use aequitas::systems::si::quantities::Length;
use eunomia::FloatElement;

use crate::quantity::{AxisSpacing, WorldPosition};

/// Divide a physical span into uniformly spaced intervals.
///
/// The caller selects the interval count and supplies its representation in the
/// native scalar. A zero count follows the scalar's division semantics.
#[inline]
#[must_use]
pub fn uniform_interval_spacing<T: FloatElement>(span: Length<T>, intervals: T) -> Length<T> {
    Length::from_base(*span.as_base() / intervals)
}

/// Scale a continuous index to a displacement, retaining native-scalar rounding.
#[inline]
#[must_use]
pub fn uniform_displacement<T: FloatElement>(index: T, spacing: Length<T>) -> Length<T> {
    Length::from_base(scale(index, *spacing.as_base()))
}

/// Translate a uniform sample from its origin using a separately rounded displacement.
#[inline]
#[must_use]
pub fn uniform_position<T: FloatElement>(
    origin: WorldPosition<T>,
    spacing: AxisSpacing<T>,
    index: T,
) -> WorldPosition<T> {
    WorldPosition::from_base(
        origin.base() + *uniform_displacement(index, spacing.length()).as_base(),
    )
}

#[inline]
pub(crate) fn scale<T: FloatElement>(index: T, spacing: T) -> T {
    index * spacing
}
