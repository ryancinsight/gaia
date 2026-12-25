use core::array::from_fn;

use aequitas::systems::si::quantities::Length;
use eunomia::{FloatElement, RealField};

use crate::quantity::{AxisSpacing, WorldPosition};
use crate::sampling::{checked_shape, ShapeError};

/// Why a Cartesian frame could not be constructed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GridFrameError {
    /// The geometry rank is zero and therefore has no physical axes.
    ZeroRank,
    /// A grid extent is zero and cannot contain a field value.
    ZeroExtent {
        /// Axis whose extent is invalid.
        axis: usize,
    },
    /// The product of the grid extents does not fit in `usize`.
    ShapeOverflow,
    /// A grid spacing is non-finite or not strictly positive.
    InvalidSpacing {
        /// Axis whose spacing is invalid.
        axis: usize,
    },
    /// An origin coordinate is not finite.
    NonFiniteOrigin {
        /// Axis whose origin is invalid.
        axis: usize,
    },
    /// A direction-cosine entry is not finite.
    NonFiniteDirection {
        /// Row containing the invalid entry.
        row: usize,
        /// Column containing the invalid entry.
        column: usize,
    },
    /// The direction-cosine matrix is not orthonormal within its derived bound.
    NonOrthonormalDirection {
        /// Row of the failed dot-product check.
        row: usize,
        /// Column of the failed dot-product check.
        column: usize,
    },
}

/// The geometry of a sampled lattice: where each index lies in the world.
///
/// Code that works on sampled fields takes this trait, so that a caller picks
/// the frame that states what it knows. [`OrthonormalGridFrame`] promises
/// perpendicular unit axes, and [`AffineGridFrame`](crate::AffineGridFrame) only that the map has an
/// inverse. Each use is monomorphized.
pub trait GridFrame<T, const RANK: usize> {
    /// Sample counts per index axis.
    fn shape(&self) -> [usize; RANK];

    /// Number of samples in the lattice.
    fn value_count(&self) -> usize;

    /// World position of index zero.
    fn origin(&self) -> [WorldPosition<T>; RANK];

    /// Spacing along each index axis.
    fn spacing(&self) -> [AxisSpacing<T>; RANK];

    /// Direction matrix: column `c` is the world direction of index axis `c`.
    fn direction(&self) -> [[T; RANK]; RANK];

    /// Inverse of [`direction`](Self::direction).
    fn inverse_direction(&self) -> [[T; RANK]; RANK];
}

// A dot product of RANK terms has at most RANK rounding sites. The factor also
// covers perturbations in the two input entries and the diagonal reference.
const ORTHONORMAL_TOLERANCE_FACTOR: f64 = 16.0;

/// A Cartesian shape, Aequitas spacing and origin, and orthonormal direction.
///
/// Matrices use the caller's row and column convention. Both rows and columns
/// of a square orthonormal matrix form an orthonormal basis. This type stores
/// geometric metadata independently of the field data or exchange protocol.
///
/// # Invariants
/// The rank and extents are positive, their product fits in `usize`, spacing
/// values are positive and finite, and the origin and direction are finite.
/// Direction rows are orthonormal within the constructor's tolerance; rigid
/// rotations and reflected axes are both admitted.
///
/// # Examples
/// ```
/// use aequitas::systems::si::{quantities::Length, units::Millimeter};
/// use gaia_cartesian::OrthonormalGridFrame;
/// let mm = Length::from_unit::<Millimeter>;
/// use gaia_cartesian::{AxisSpacing, WorldPosition};
/// let frame = OrthonormalGridFrame::try_new(
///     [3, 2],
///     [mm(4.0), mm(-3.0)].map(WorldPosition::from_length),
///     [mm(0.5_f64), mm(1.0)].map(AxisSpacing::from_length),
///     [[0.0, -1.0], [1.0, 0.0]],
/// ).unwrap();
/// assert_eq!(frame.value_count(), 6);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthonormalGridFrame<T, const RANK: usize> {
    shape: [usize; RANK],
    spacing: [Length<T>; RANK],
    origin: [Length<T>; RANK],
    direction: [[T; RANK]; RANK],
    value_count: usize,
}

impl<T, const RANK: usize> OrthonormalGridFrame<T, RANK>
where
    T: RealField,
{
    /// Validate and construct a grid geometry.
    ///
    /// Direction-cosine validation uses the bound
    /// `16 · RANK · ε_T`, where `ε_T` is [`RealField::EPSILON`]. The factor
    /// accounts for the two input roundings, one fused multiply-add per dot
    /// product term, and the diagonal reference rounding. This conservative
    /// bound is a construction-time validity threshold, not a numerical result
    /// tolerance.
    ///
    /// # Errors
    ///
    /// Returns a [`GridFrameError`] when the rank, extents, spacing, origin,
    /// direction matrix, or checked value-count product is invalid.
    pub fn try_new(
        shape: [usize; RANK],
        origin: [WorldPosition<T>; RANK],
        spacing: [AxisSpacing<T>; RANK],
        direction: [[T; RANK]; RANK],
    ) -> Result<Self, GridFrameError> {
        let origin = origin.map(WorldPosition::length);
        let spacing = spacing.map(AxisSpacing::length);
        let value_count = validate_frame(&shape, &origin, &spacing, &direction)?;

        // RANK is a structural parameter for a fixed-size matrix. The
        // conversion is used only to scale the construction-time error bound;
        // practical grid ranks are far below the precision-loss threshold.
        let rank = f64::from_count(RANK);
        let tolerance = T::EPSILON * T::from_f64(ORTHONORMAL_TOLERANCE_FACTOR) * T::from_f64(rank);
        for (row, row_values) in direction.iter().enumerate() {
            for (column, column_values) in direction.iter().enumerate() {
                let dot = row_values
                    .iter()
                    .zip(column_values)
                    .fold(T::ZERO, |sum, (&left, &right)| {
                        left.scalar_fmadd(right, sum)
                    });
                let expected = if row == column { T::ONE } else { T::ZERO };
                if (dot - expected).abs() > tolerance {
                    return Err(GridFrameError::NonOrthonormalDirection { row, column });
                }
            }
        }

        Ok(Self {
            shape,
            spacing,
            origin,
            direction,
            value_count,
        })
    }

    /// Return the number of cells represented by the geometry.
    #[must_use]
    pub const fn value_count(&self) -> usize {
        self.value_count
    }

    /// Return the compile-time-rank grid extents.
    #[must_use]
    pub const fn shape(&self) -> &[usize; RANK] {
        &self.shape
    }

    /// Return the positive spacing for each grid axis.
    #[must_use]
    pub const fn spacing(&self) -> &[Length<T>; RANK] {
        &self.spacing
    }

    /// Return the finite world-space origin.
    #[must_use]
    pub const fn origin(&self) -> &[Length<T>; RANK] {
        &self.origin
    }

    /// Return the validated direction-cosine matrix.
    #[must_use]
    pub const fn direction(&self) -> &[[T; RANK]; RANK] {
        &self.direction
    }

    /// Return the inverse direction, which for an orthonormal matrix is its
    /// transpose.
    #[must_use]
    pub fn inverse_direction(&self) -> [[T; RANK]; RANK] {
        from_fn(|row| from_fn(|column| self.direction[column][row]))
    }
}

impl<T: RealField, const RANK: usize> GridFrame<T, RANK> for OrthonormalGridFrame<T, RANK> {
    fn shape(&self) -> [usize; RANK] {
        *self.shape()
    }

    fn value_count(&self) -> usize {
        self.value_count()
    }

    fn origin(&self) -> [WorldPosition<T>; RANK] {
        self.origin().map(WorldPosition::from_length)
    }

    fn spacing(&self) -> [AxisSpacing<T>; RANK] {
        self.spacing().map(AxisSpacing::from_length)
    }

    fn direction(&self) -> [[T; RANK]; RANK] {
        *self.direction()
    }

    fn inverse_direction(&self) -> [[T; RANK]; RANK] {
        self.inverse_direction()
    }
}

/// Check what every frame needs, whatever its direction, and count its values.
pub(crate) fn validate_frame<T: RealField, const RANK: usize>(
    shape: &[usize; RANK],
    origin: &[Length<T>; RANK],
    spacing: &[Length<T>; RANK],
    direction: &[[T; RANK]; RANK],
) -> Result<usize, GridFrameError> {
    if RANK == 0 {
        return Err(GridFrameError::ZeroRank);
    }

    let value_count = checked_shape(shape).map_err(|error| match error {
        ShapeError::EmptyAxis(axis) => GridFrameError::ZeroExtent { axis },
        ShapeError::Overflow => GridFrameError::ShapeOverflow,
    })?;

    for (axis, spacing_value) in spacing.iter().map(Length::as_base).enumerate() {
        let value = *spacing_value;
        if !value.is_finite() || value <= T::ZERO {
            return Err(GridFrameError::InvalidSpacing { axis });
        }
    }

    for (axis, origin_value) in origin.iter().map(Length::as_base).enumerate() {
        if !origin_value.is_finite() {
            return Err(GridFrameError::NonFiniteOrigin { axis });
        }
    }

    for (row, entries) in direction.iter().enumerate() {
        for (column, &value) in entries.iter().enumerate() {
            if !value.is_finite() {
                return Err(GridFrameError::NonFiniteDirection { row, column });
            }
        }
    }

    Ok(value_count)
}
