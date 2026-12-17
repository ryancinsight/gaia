//! Roles for lengths that a caller could otherwise swap.
//!
//! A world position and an axis spacing are both [`Length`] values in aequitas
//! 0.11.0. These newtypes keep that representation and make a positional swap
//! fail to compile. Each is `repr(transparent)`, so an array of them has the
//! layout of the underlying scalar array.

use aequitas::systems::si::quantities::Length;

/// World coordinate of a sample, a grid origin, or a located point.
///
/// TODO(aequitas#212): aequitas 0.11.0 has no affine position distinct from a
/// displacement. [`Length`] is the closest typed form; this newtype records
/// only the caller-facing role.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldPosition<T>(Length<T>);

/// Spacing of one uniform Cartesian axis.
///
/// The value is a length. Validation that it is finite and positive stays
/// with the grid constructor that consumes it.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisSpacing<T>(Length<T>);

impl<T> WorldPosition<T> {
    /// Wrap a length without converting it.
    #[inline]
    #[must_use]
    pub const fn from_length(length: Length<T>) -> Self {
        Self(length)
    }

    /// The stored length.
    #[inline]
    #[must_use]
    pub fn length(self) -> Length<T> {
        self.0
    }

    /// Wrap a value already expressed in metres.
    #[inline]
    #[must_use]
    pub const fn from_base(value: T) -> Self {
        Self(Length::from_base(value))
    }

    /// Borrow the metre value.
    #[inline]
    #[must_use]
    pub const fn as_base(&self) -> &T {
        self.0.as_base()
    }
}

impl<T: Copy> WorldPosition<T> {
    /// The metre value.
    #[inline]
    #[must_use]
    pub const fn base(self) -> T {
        *self.0.as_base()
    }
}

impl<T> AxisSpacing<T> {
    /// Wrap a length without converting it.
    #[inline]
    #[must_use]
    pub const fn from_length(length: Length<T>) -> Self {
        Self(length)
    }

    /// The stored length.
    #[inline]
    #[must_use]
    pub fn length(self) -> Length<T> {
        self.0
    }

    /// Wrap a value already expressed in metres.
    #[inline]
    #[must_use]
    pub const fn from_base(value: T) -> Self {
        Self(Length::from_base(value))
    }

    /// Borrow the metre value.
    #[inline]
    #[must_use]
    pub const fn as_base(&self) -> &T {
        self.0.as_base()
    }
}

impl<T: Copy> AxisSpacing<T> {
    /// The metre value.
    #[inline]
    #[must_use]
    pub const fn base(self) -> T {
        *self.0.as_base()
    }
}
