use core::{array::from_fn, marker::PhantomData};

use aequitas::{
    systems::si::{dimensions, quantities::Length},
    unit::Unit,
};
use eunomia::{FloatElement, UnitScalar};

use crate::native_axis::scale;

/// Why a uniform Cartesian sampling geometry could not be constructed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CartesianSamplingError<T> {
    /// A sample axis has no nodes.
    EmptyAxis {
        /// The index of the empty axis.
        axis: usize,
    },
    /// The product of the shape entries exceeds `usize::MAX`.
    SampleCountOverflow,
    /// Sample spacing in the selected coordinate unit is not finite and positive.
    InvalidSpacing {
        /// The index of the invalid axis.
        axis: usize,
        /// The converted spacing in the selected coordinate unit.
        value: T,
    },
}

/// Shape and per-axis spacing of a uniform Cartesian sample lattice.
///
/// Index zero is the local origin. The shape counts sample nodes, and the
/// interval count on each axis is one less than its sample count. Rank zero
/// represents one sample. The lattice stores no samples or strides.
///
/// Spacings enter as Aequitas lengths and are converted once to `U`. Local
/// displacement coordinates are expressed in `U`. A consumer can then apply
/// its own rotation and translation to that displacement.
///
/// # Examples
///
/// ```
/// use aequitas::systems::si::{quantities::Length, units::{Meter, Millimeter}};
/// use gaia_cartesian::CartesianSampling;
///
/// let grid = CartesianSampling::<f64, Millimeter, 2>::try_new(
///     [4, 2],
///     [Length::from_unit::<Meter>(0.002), Length::from_unit::<Millimeter>(4.0)],
/// ).unwrap();
/// assert_eq!(grid.sample_count(), 8);
/// assert_eq!(grid.displacement_from_index([1.5, 1.0]), [3.0, 4.0]);
/// ```
#[derive(Debug)]
pub struct CartesianSampling<T, U, const D: usize> {
    shape: [usize; D],
    spacing: [T; D],
    unit: PhantomData<U>,
}

impl<T: Copy, U, const D: usize> Clone for CartesianSampling<T, U, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Copy, U, const D: usize> Copy for CartesianSampling<T, U, D> {}

impl<T: PartialEq, U, const D: usize> PartialEq for CartesianSampling<T, U, D> {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.spacing == other.spacing
    }
}

impl<T: FloatElement, U: Unit<dimensions::Length>, const D: usize> CartesianSampling<T, U, D> {
    /// Validate the shape and convert per-axis spacings to coordinate unit `U`.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty sample axis, a sample count that overflows
    /// `usize`, or a spacing that is non-finite or nonpositive after conversion.
    ///
    /// ```compile_fail
    /// use aequitas::systems::si::{quantities::Time, units::{Meter, Second}};
    /// use gaia_cartesian::CartesianSampling;
    ///
    /// let _ = CartesianSampling::<f64, Meter, 1>::try_new(
    ///     [10], [Time::from_unit::<Second>(0.5)],
    /// );
    /// ```
    pub fn try_new(
        shape: [usize; D],
        spacing: [Length<T>; D],
    ) -> Result<Self, CartesianSamplingError<T>>
    where
        T: UnitScalar,
    {
        if let Some(axis) = shape.iter().position(|&count| count == 0) {
            return Err(CartesianSamplingError::EmptyAxis { axis });
        }
        checked_shape(&shape).map_err(|error| match error {
            ShapeError::EmptyAxis(axis) => CartesianSamplingError::EmptyAxis { axis },
            ShapeError::Overflow => CartesianSamplingError::SampleCountOverflow,
        })?;

        // Aequitas stores SI metres. Apply the same single division as
        // Quantity::in_unit through this crate's UnitScalar bound. Compatible
        // Aequitas releases can rely on a different Eunomia trait identity.
        let spacing = spacing.map(|length| length.into_base().divide_by_factor(U::SCALE));
        for (axis, &value) in spacing.iter().enumerate() {
            if !value.is_finite() || value <= T::ZERO {
                return Err(CartesianSamplingError::InvalidSpacing { axis, value });
            }
        }
        Ok(Self {
            shape,
            spacing,
            unit: PhantomData,
        })
    }

    /// Sample counts in physical axis order.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> [usize; D] {
        self.shape
    }

    /// Total number of sample nodes.
    #[inline]
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.shape.iter().product()
    }

    /// Per-axis spacing in coordinate unit `U`.
    #[inline]
    #[must_use]
    pub const fn spacing_in_unit(&self) -> [T; D] {
        self.spacing
    }

    /// Scale a continuous index to a local displacement in coordinate unit `U`.
    ///
    /// Indices may extend outside the sample lattice.
    #[inline]
    #[must_use]
    pub fn displacement_from_index(&self, index: [T; D]) -> [T; D] {
        scale_index(index, self.spacing)
    }

    /// Prepare the linear index-to-world coefficients in coordinate unit `U`.
    ///
    /// Rows are world output axes and columns are index input axes.
    /// Apply the world origin separately.
    #[inline]
    #[must_use]
    pub fn index_to_world_linear(&self, direction: &[[T; D]; D]) -> [[T; D]; D] {
        crate::oriented::index_to_world_linear_raw(self.spacing, direction)
    }

    /// Prepare the linear world-to-index coefficients for coordinates in `U`.
    ///
    /// Rows are index output axes and columns are world input axes.
    /// Subtract the world origin before applying the matrix.
    #[inline]
    #[must_use]
    pub fn world_to_index_linear(&self, inverse_direction: &[[T; D]; D]) -> [[T; D]; D] {
        crate::oriented::world_to_index_linear_raw(self.spacing, inverse_direction)
    }

    /// Convert a local displacement in `U` to a continuous index using a
    /// separately rounded reciprocal of each spacing.
    ///
    /// This operation preserves reciprocal-multiplication conventions in
    /// callers that rely on their rounding at sample boundaries. A spacing
    /// whose reciprocal overflows follows IEEE arithmetic. The result can
    /// extend outside the sample lattice.
    #[inline]
    #[must_use]
    pub fn index_from_displacement_with_reciprocal(&self, displacement: [T; D]) -> [T; D] {
        from_fn(|axis| displacement[axis] * self.spacing[axis].recip())
    }
}

#[inline]
pub(crate) fn scale_index<T: FloatElement, const D: usize>(
    index: [T; D],
    spacing: [T; D],
) -> [T; D] {
    from_fn(|axis| scale(index[axis], spacing[axis]))
}

pub(crate) enum ShapeError {
    EmptyAxis(usize),
    Overflow,
}

pub(crate) fn checked_shape(shape: &[usize]) -> Result<usize, ShapeError> {
    let mut count = 1_usize;
    for (axis, &extent) in shape.iter().enumerate() {
        if extent == 0 {
            return Err(ShapeError::EmptyAxis(axis));
        }
        count = count.checked_mul(extent).ok_or(ShapeError::Overflow)?;
    }
    Ok(count)
}
