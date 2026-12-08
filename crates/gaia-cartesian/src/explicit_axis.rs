use core::{fmt, marker::PhantomData};

use aequitas::{
    systems::si::{dimensions, quantities::Length, units::Meter},
    unit::Unit,
};
use eunomia::RealField;

/// Why an explicit Cartesian axis could not be constructed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExplicitAxisError {
    /// At least two faces are required to bound a cell.
    TooFewFaces,
    /// A face coordinate is not finite.
    NonFiniteFace {
        /// Index of the invalid face.
        index: usize,
    },
    /// A cell width is nonpositive or non-finite.
    InvalidCellWidth {
        /// Index of the cell between the two faces.
        index: usize,
    },
    /// The full axis span is not finite.
    InvalidSpan,
}

impl fmt::Display for ExplicitAxisError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewFaces => formatter.write_str("an explicit axis needs at least two faces"),
            Self::NonFiniteFace { index } => write!(formatter, "face {index} is not finite"),
            Self::InvalidCellWidth { index } => {
                write!(formatter, "cell {index} width must be finite and positive")
            }
            Self::InvalidSpan => formatter.write_str("the explicit axis span is not finite"),
        }
    }
}

impl core::error::Error for ExplicitAxisError {}

mod sealed {
    use super::{dimensions, Length, Meter, RealField, Unit};

    pub trait Face<T, U> {}

    impl<T: RealField, U: Unit<dimensions::Length>> Face<T, U> for T {}
    impl<T: RealField> Face<T, Meter> for Length<T> {}
}

/// Storage entry supported by an explicit Cartesian axis.
///
/// A scalar face already uses the declared coordinate unit. An Aequitas
/// length face uses its canonical metre value.
pub trait ExplicitFace<T, U>: sealed::Face<T, U> {
    /// Read the coordinate in the axis's declared unit.
    fn coordinate(&self) -> T;
}

impl<T: RealField, U: Unit<dimensions::Length>> ExplicitFace<T, U> for T {
    #[inline]
    fn coordinate(&self) -> T {
        *self
    }
}

impl<T: RealField> ExplicitFace<T, Meter> for Length<T> {
    #[inline]
    fn coordinate(&self) -> T {
        *self.as_base()
    }
}

/// Borrowed non-uniform Cartesian axis in coordinate unit `U`.
///
/// All face coordinates, widths, and the span use `U` and the native scalar
/// `T`. The first face is the axis origin. Aequitas lengths can be borrowed
/// directly in their canonical metre representation. Scalars use Eunomia's
/// real-field contract so width and midpoint overflow remain detectable.
///
/// Saturating formats such as `F8` do not implement that contract.
///
/// ```compile_fail
/// use aequitas::systems::si::units::Meter;
/// use eunomia::{F8, FloatElement};
/// use gaia_cartesian::ExplicitAxis;
///
/// let faces = [F8::from_f32(128.0), F8::from_f32(192.0)];
/// let _ = ExplicitAxis::<_, Meter>::try_from_coordinates(&faces);
/// ```
///
/// # Invariants
///
/// The axis has at least two finite faces, finite positive widths, and a
/// finite span. The face slice is validated once and borrowed immutably.
///
/// # Examples
///
/// ```
/// use aequitas::systems::si::{quantities::Length, units::{Meter, Millimeter}};
/// use gaia_cartesian::ExplicitAxis;
///
/// let faces = [0.0_f64, 0.1, 0.3, 0.6, 1.0];
/// let axis = ExplicitAxis::<_, Millimeter>::try_from_coordinates(&faces).unwrap();
/// assert_eq!(axis.locate(0.125), Some(1));
///
/// let lengths = faces.map(Length::from_unit::<Millimeter>);
/// let axis = ExplicitAxis::try_from_lengths(&lengths).unwrap();
/// let position = Length::from_unit::<Millimeter>(0.125);
/// assert_eq!(axis.locate(position.in_unit::<Meter>()), Some(1));
/// ```
#[derive(Debug)]
pub struct ExplicitAxis<'a, T, U, F = T> {
    faces: &'a [F],
    coordinate_unit: PhantomData<(T, U)>,
}

impl<'a, T: RealField, U: Unit<dimensions::Length>> ExplicitAxis<'a, T, U> {
    /// Borrow and validate scalar face coordinates already expressed in `U`.
    ///
    /// # Errors
    ///
    /// Returns an error for too few faces, a non-finite coordinate, an
    /// invalid width, or a non-finite span.
    pub fn try_from_coordinates(faces: &'a [T]) -> Result<Self, ExplicitAxisError> {
        Self::validate(faces)
    }
    /// Read the width of one cell from a prevalidated scalar face slice.
    ///
    /// Use this constant-time query when a legacy data structure owns the
    /// slice and validates it separately. An incomplete pair returns `None`.
    #[inline]
    #[must_use]
    pub fn cell_width_at(faces: &[T], index: usize) -> Option<T> {
        let [lower, upper] = faces.get(index..)?.first_chunk::<2>()?;
        Some(*upper - *lower)
    }

    /// Read the midpoint of one cell from a prevalidated scalar face slice.
    ///
    /// An incomplete pair returns `None`.
    #[inline]
    #[must_use]
    pub fn cell_center_at(faces: &[T], index: usize) -> Option<T> {
        let [lower, upper] = faces.get(index..)?.first_chunk::<2>()?;
        Some(midpoint(*lower, *upper))
    }

    /// Read center separation using the mean of separately rounded adjacent widths.
    ///
    /// Use this constant-time query on a prevalidated scalar face slice when
    /// maintaining the adjacent-width rounding of an existing discretization.
    /// An overflowing sum falls back to half the finite two-cell span.
    /// A missing interior pair returns `None`.
    #[inline]
    #[must_use]
    pub fn center_spacing_from_widths_at(faces: &[T], index: usize) -> Option<T> {
        let [lower, shared, upper] = faces.get(index..)?.first_chunk::<3>()?;
        let half = T::from_f64(0.5);
        let sum = (*shared - *lower) + (*upper - *shared);
        if sum.is_finite() {
            Some(sum * half)
        } else {
            Some((*upper - *lower) * half)
        }
    }
}

impl<'a, T: RealField> ExplicitAxis<'a, T, Meter, Length<T>> {
    /// Borrow and validate typed face coordinates in canonical metres.
    ///
    /// # Errors
    ///
    /// Returns an error for too few faces, a non-finite coordinate, an
    /// invalid width, or a non-finite span in metres.
    pub fn try_from_lengths(faces: &'a [Length<T>]) -> Result<Self, ExplicitAxisError> {
        Self::validate(faces)
    }
}

impl<'a, T: RealField, U: Unit<dimensions::Length>, F: ExplicitFace<T, U>>
    ExplicitAxis<'a, T, U, F>
{
    fn validate(faces: &'a [F]) -> Result<Self, ExplicitAxisError> {
        let [first, rest @ ..] = faces else {
            return Err(ExplicitAxisError::TooFewFaces);
        };
        if rest.is_empty() {
            return Err(ExplicitAxisError::TooFewFaces);
        }
        let origin = first.coordinate();
        if !origin.is_finite() {
            return Err(ExplicitAxisError::NonFiniteFace { index: 0 });
        }
        let mut previous = origin;
        for (cell, face) in rest.iter().enumerate() {
            let coordinate = face.coordinate();
            if !coordinate.is_finite() {
                return Err(ExplicitAxisError::NonFiniteFace { index: cell + 1 });
            }
            let width = coordinate - previous;
            if !width.is_finite() || width <= T::ZERO {
                return Err(ExplicitAxisError::InvalidCellWidth { index: cell });
            }
            previous = coordinate;
        }
        if !(previous - origin).is_finite() {
            return Err(ExplicitAxisError::InvalidSpan);
        }
        Ok(Self {
            faces,
            coordinate_unit: PhantomData,
        })
    }

    /// Number of cells between the faces.
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.faces.len() - 1
    }

    /// Physical coordinates of the first and last faces.
    #[inline]
    #[must_use]
    pub fn bounds(&self) -> [T; 2] {
        [
            self.faces[0].coordinate(),
            self.faces[self.cell_count()].coordinate(),
        ]
    }

    /// Distance between the first and last faces.
    #[inline]
    #[must_use]
    pub fn span(&self) -> T {
        let [lower, upper] = self.bounds();
        upper - lower
    }

    /// Coordinate of a face, including both outer faces.
    #[inline]
    #[must_use]
    pub fn face(&self, index: usize) -> Option<T> {
        self.faces.get(index).map(ExplicitFace::coordinate)
    }

    /// Width of a cell, or `None` for an index at or beyond the cell count.
    #[inline]
    #[must_use]
    pub fn cell_width(&self, index: usize) -> Option<T> {
        let [lower, upper] = self.faces.get(index..)?.first_chunk::<2>()?;
        Some(upper.coordinate() - lower.coordinate())
    }

    /// Midpoint of a cell, or `None` for an index at or beyond the cell count.
    ///
    /// The finite cell midpoint remains within its faces after rounding.
    #[inline]
    #[must_use]
    pub fn cell_center(&self, index: usize) -> Option<T> {
        let [lower, upper] = self.faces.get(index..)?.first_chunk::<2>()?;
        Some(midpoint(lower.coordinate(), upper.coordinate()))
    }

    /// Distance between the exact centers of cells `index` and `index + 1`,
    /// evaluated as half the span of the pair.
    ///
    /// Returns `None` when the pair does not exist. A singleton has no
    /// interior cell pair.
    #[inline]
    #[must_use]
    pub fn center_spacing(&self, index: usize) -> Option<T> {
        let [lower, _, upper] = self.faces.get(index..)?.first_chunk::<3>()?;
        Some((upper.coordinate() - lower.coordinate()) * T::from_f64(0.5))
    }

    /// Locate a position in half-open cells. The upper outer face is excluded.
    ///
    /// An interior face belongs to the cell above it. Non-finite positions
    /// and positions outside the axis return `None`.
    #[must_use]
    pub fn locate(&self, position: T) -> Option<usize> {
        let [lower, upper] = self.bounds();
        if !(position >= lower && position < upper) {
            return None;
        }
        Some(
            self.faces
                .partition_point(|face| face.coordinate() <= position)
                - 1,
        )
    }

    /// Locate a position as in [`Self::locate`], including the upper outer face.
    #[must_use]
    pub fn locate_including_upper(&self, position: T) -> Option<usize> {
        if position == self.bounds()[1] {
            Some(self.cell_count() - 1)
        } else {
            self.locate(position)
        }
    }
}

#[inline]
fn midpoint<T: RealField>(lower: T, upper: T) -> T {
    let half = T::from_f64(0.5);
    let sum = lower + upper;
    if sum.is_finite() {
        sum * half
    } else {
        lower * half + upper * half
    }
}
