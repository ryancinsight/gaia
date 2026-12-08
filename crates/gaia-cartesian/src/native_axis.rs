use aequitas::systems::si::quantities::Length;
use eunomia::FloatElement;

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
    origin: Length<T>,
    index: T,
    spacing: Length<T>,
) -> Length<T> {
    Length::from_base(*origin.as_base() + *uniform_displacement(index, spacing).as_base())
}

#[inline]
pub(crate) fn scale<T: FloatElement>(index: T, spacing: T) -> T {
    index * spacing
}
