//! Sampling frames whose axes need not be perpendicular.

use core::fmt;

use aequitas::systems::si::quantities::Length;
use eunomia::RealField;

use crate::frame::{validate_frame, GridFrame};
use crate::quantity::{AxisSpacing, WorldPosition};
use crate::{
    index_to_world, invert_direction, world_to_index, GridFrameError, OrthonormalGridFrame,
};

/// Why an affine frame could not be constructed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AffineGridFrameError {
    /// The shape, spacing, origin or an entry of the direction is invalid.
    Frame(GridFrameError),
    /// The direction matrix has no inverse to working precision, so a world
    /// position does not determine an index.
    SingularDirection,
}

impl fmt::Display for AffineGridFrameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frame(error) => write!(formatter, "invalid grid frame: {error:?}"),
            Self::SingularDirection => {
                formatter.write_str("the direction matrix is singular to working precision")
            }
        }
    }
}

impl core::error::Error for AffineGridFrameError {}

impl From<GridFrameError> for AffineGridFrameError {
    fn from(error: GridFrameError) -> Self {
        Self::Frame(error)
    }
}

/// A Cartesian shape, Aequitas spacing and origin, and any invertible direction.
///
/// Image formats store direction cosines rounded to a few decimals, and a CT
/// gantry tilt shears the slice axis against the rows. Neither is orthonormal to
/// machine precision, so [`OrthonormalGridFrame`] refuses them. This frame maps
/// them both ways, and keeps the inverse so that a query does not compute it.
///
/// Rows of the direction follow the world axes and columns the index axes, as in
/// [`index_to_world`].
///
/// # Invariants
/// The rank and extents are positive, their product fits in `usize`, spacing
/// values are positive and finite, the origin and direction are finite, and
/// `inverse_direction · direction` is the identity to working precision.
///
/// # Examples
/// ```
/// use aequitas::systems::si::{quantities::Length, units::Millimeter};
/// use gaia_cartesian::{AffineGridFrame, AxisSpacing, WorldPosition};
///
/// // Slices 5 mm apart, each shifted by 3 mm along the rows.
/// let mm = Length::<f64>::from_unit::<Millimeter>;
/// let frame = AffineGridFrame::try_new(
///     [4, 3],
///     [mm(0.0), mm(10.0)].map(WorldPosition::from_length),
///     [mm(1.0), mm(5.0)].map(AxisSpacing::from_length),
///     [[1.0, 0.6], [0.0, 0.8]],
/// ).unwrap();
/// let world = frame.position_from_index([0.0, 1.0]);
/// assert_eq!(world.map(|x| x.length().in_unit::<Millimeter>().round()), [3.0, 14.0]);
/// let index = frame.index_from_position(world);
/// assert!(index[0].abs() < 1e-12 && (index[1] - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineGridFrame<T, const RANK: usize> {
    shape: [usize; RANK],
    spacing: [AxisSpacing<T>; RANK],
    origin: [WorldPosition<T>; RANK],
    direction: [[T; RANK]; RANK],
    inverse_direction: [[T; RANK]; RANK],
    value_count: usize,
}

impl<T: RealField, const RANK: usize> AffineGridFrame<T, RANK> {
    /// Validate a grid geometry and prepare its inverse.
    ///
    /// The direction is singular to working precision when its condition number
    /// `‖D‖ · ‖D⁻¹‖`, in the maximum-row-sum norm, reaches `1 / ε_T`: an index
    /// computed through such an inverse need not have one correct digit. The test
    /// does not depend on the scale of the matrix.
    ///
    /// # Errors
    ///
    /// [`AffineGridFrameError::Frame`] when the rank, extents, spacing, origin, a
    /// direction entry or the checked value count is invalid, and
    /// [`AffineGridFrameError::SingularDirection`] when the direction has no
    /// inverse to working precision.
    pub fn try_new(
        shape: [usize; RANK],
        origin: [WorldPosition<T>; RANK],
        spacing: [AxisSpacing<T>; RANK],
        direction: [[T; RANK]; RANK],
    ) -> Result<Self, AffineGridFrameError> {
        let value_count = validate_frame(
            &shape,
            &origin.map(WorldPosition::length),
            &spacing.map(AxisSpacing::length),
            &direction,
        )?;
        let inverse_direction =
            invert_direction(direction, T::ZERO).ok_or(AffineGridFrameError::SingularDirection)?;
        let condition = max_row_sum(&direction) * max_row_sum(&inverse_direction);
        if !condition.is_finite() || condition * T::EPSILON >= T::ONE {
            return Err(AffineGridFrameError::SingularDirection);
        }
        Ok(Self {
            shape,
            spacing,
            origin,
            direction,
            inverse_direction,
            value_count,
        })
    }

    /// World position of a continuous index, without clipping to the extent.
    #[inline]
    #[must_use]
    pub fn position_from_index(&self, index: [T; RANK]) -> [WorldPosition<T>; RANK] {
        index_to_world(index, self.origin, self.spacing, &self.direction)
    }

    /// Continuous index of a world position, without clipping to the extent.
    #[inline]
    #[must_use]
    pub fn index_from_position(&self, position: [WorldPosition<T>; RANK]) -> [T; RANK] {
        world_to_index(position, self.origin, self.spacing, &self.inverse_direction)
    }

    /// World displacement between two samples whose indices differ by `offset`.
    ///
    /// The origin takes no part, so no digits are lost on a grid far from it.
    #[inline]
    #[must_use]
    pub fn displacement_from_offset(&self, offset: [T; RANK]) -> [Length<T>; RANK] {
        let zero = [WorldPosition::from_base(T::ZERO); RANK];
        index_to_world(offset, zero, self.spacing, &self.direction).map(WorldPosition::length)
    }

    /// Sample counts per index axis.
    #[must_use]
    pub const fn shape(&self) -> &[usize; RANK] {
        &self.shape
    }

    /// Number of samples in the lattice.
    #[must_use]
    pub const fn value_count(&self) -> usize {
        self.value_count
    }

    /// Positive spacing along each index axis.
    #[must_use]
    pub const fn spacing(&self) -> &[AxisSpacing<T>; RANK] {
        &self.spacing
    }

    /// Finite world position of index zero.
    #[must_use]
    pub const fn origin(&self) -> &[WorldPosition<T>; RANK] {
        &self.origin
    }

    /// Direction matrix as supplied.
    #[must_use]
    pub const fn direction(&self) -> &[[T; RANK]; RANK] {
        &self.direction
    }

    /// The prepared inverse of the direction matrix.
    #[must_use]
    pub const fn inverse_direction(&self) -> &[[T; RANK]; RANK] {
        &self.inverse_direction
    }
}

/// Largest sum of absolute values in one row, the matrix norm induced by the
/// maximum norm.
fn max_row_sum<T: RealField, const RANK: usize>(matrix: &[[T; RANK]; RANK]) -> T {
    matrix
        .iter()
        .map(|row| row.iter().fold(T::ZERO, |sum, entry| sum + entry.abs()))
        .fold(
            T::ZERO,
            |largest, sum| if sum > largest { sum } else { largest },
        )
}

impl<T: RealField, const RANK: usize> From<OrthonormalGridFrame<T, RANK>>
    for AffineGridFrame<T, RANK>
{
    fn from(frame: OrthonormalGridFrame<T, RANK>) -> Self {
        Self {
            shape: *frame.shape(),
            spacing: frame.spacing().map(AxisSpacing::from_length),
            origin: frame.origin().map(WorldPosition::from_length),
            direction: *frame.direction(),
            inverse_direction: frame.inverse_direction(),
            value_count: frame.value_count(),
        }
    }
}

impl<T: RealField, const RANK: usize> GridFrame<T, RANK> for AffineGridFrame<T, RANK> {
    fn shape(&self) -> [usize; RANK] {
        self.shape
    }

    fn value_count(&self) -> usize {
        self.value_count
    }

    fn origin(&self) -> [WorldPosition<T>; RANK] {
        self.origin
    }

    fn spacing(&self) -> [AxisSpacing<T>; RANK] {
        self.spacing
    }

    fn direction(&self) -> [[T; RANK]; RANK] {
        self.direction
    }

    fn inverse_direction(&self) -> [[T; RANK]; RANK] {
        self.inverse_direction
    }
}
