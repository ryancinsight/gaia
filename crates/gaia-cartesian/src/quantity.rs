//! Roles for lengths that a caller could otherwise swap.
//!
//! A world position and an axis spacing are both stored as [`Length`] values.
//! These newtypes keep that representation and make a positional swap
//! fail to compile. Each is `repr(transparent)`, so an array of them has the
//! layout of the underlying scalar array.

use aequitas::systems::si::quantities::Length;

/// World coordinate of a sample, a grid origin, or a located point.
///
/// Moving to an affine type is tracked in aequitas#212: aequitas 0.12.0 adds `Position`, an affine length
/// coordinate. This newtype still stores a [`Length`] and records only the
/// caller-facing role until it moves to `Position`.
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
