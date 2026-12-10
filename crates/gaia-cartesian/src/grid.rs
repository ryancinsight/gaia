//! Owning, axis-aligned Cartesian sample geometry.

use core::array::from_fn;

use aequitas::systems::si::{quantities::Length, units::Meter};
use eunomia::{FloatElement, UnitScalar};

use crate::{
    centered_sample_index, centered_sample_position, nearest_centered_sample_within_endpoints,
    uniform_displacement, CartesianSampling, CartesianSamplingError,
};

/// The world position of sample index zero on each axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node<T, const D: usize> {
    origin: [Length<T>; D],
}

/// A lattice whose first and last samples are symmetric about world zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Centered;

/// An error constructing physical sample geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GridError<T> {
    /// The sample shape or spacing is invalid.
    Sampling(CartesianSamplingError<T>),
    /// The origin of this axis is not finite.
    InvalidOrigin {
        /// Index of the affected axis.
        axis: usize,
    },
    /// This axis's sample span is nonfinite or rounds to zero for multiple samples.
    InvalidExtent {
        /// Index of the affected axis.
        axis: usize,
    },
}

/// Allocation-free Cartesian sample geometry in physical axis order.
///
/// The shape counts samples. The placement determines the physical location
/// of a sample, while storage order belongs to the caller. A centered grid
/// stores no origin array. The node-anchored grid stores one Aequitas length
/// per axis for its origin.
///
/// # Examples
///
/// ```
/// use aequitas::systems::si::{quantities::Length, units::Millimeter};
/// use gaia_cartesian::{Centered, Grid};
///
/// let grid = Grid::<f64, 2, Centered>::try_centered(
///     [4, 3], [Length::from_unit::<Millimeter>(2.0); 2],
/// ).unwrap();
/// let [x, y] = grid.sample_position([0, 2]).unwrap();
/// assert_eq!(x.in_unit::<Millimeter>(), -3.0);
/// assert_eq!(y.in_unit::<Millimeter>(), 2.0);
/// assert_eq!(grid.nearest_within_endpoints([x, y]), Some([0, 2]));
/// ```
///
/// ```compile_fail
/// use aequitas::systems::si::quantities::Time;
/// use gaia_cartesian::{Centered, Grid};
///
/// let _ = Grid::<f64, 1, Centered>::try_centered([2], [Time::from_base(1.0)]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid<T: FloatElement, const D: usize, P = Node<T, D>> {
    sampling: CartesianSampling<T, Meter, D>,
    placement: P,
}

impl<T: FloatElement, const D: usize, P> Grid<T, D, P> {
    /// Sample counts in physical axis order.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> [usize; D] {
        self.sampling.shape()
    }

    /// Number of samples across the whole lattice.
    #[inline]
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.sampling.sample_count()
    }

    /// Physical spacing along each axis.
    #[inline]
    #[must_use]
    pub fn spacing(&self) -> [Length<T>; D] {
        self.sampling.spacing_in_unit().map(Length::from_base)
    }

    #[inline]
    fn continuous_if_in_bounds(&self, index: [usize; D]) -> Option<[T; D]> {
        index
            .iter()
            .zip(self.shape())
            .all(|(&i, count)| i < count)
            .then(|| index.map(T::from_count))
    }
}

impl<T: FloatElement, const D: usize> Grid<T, D> {
    /// Construct a physical lattice anchored at the sample-zero position.
    ///
    /// # Errors
    ///
    /// Rejects invalid sampling, nonfinite origins and axes whose last sample
    /// or the represented span is nonfinite, or the endpoints coincide on a
    /// multi-sample axis.
    pub fn try_new(
        shape: [usize; D],
        spacing: [Length<T>; D],
        origin: [Length<T>; D],
    ) -> Result<Self, GridError<T>>
    where
        T: UnitScalar,
    {
        let sampling = CartesianSampling::try_new(shape, spacing).map_err(GridError::Sampling)?;
        let steps = sampling.spacing_in_unit();
        for (axis, point) in origin.iter().enumerate() {
            let first = *point.as_base();
            if !first.is_finite() {
                return Err(GridError::InvalidOrigin { axis });
            }
            let last = T::from_count(shape[axis] - 1).scalar_fmadd(steps[axis], first);
            if !last.is_finite()
                || !(last - first).is_finite()
                || (shape[axis] > 1 && last <= first)
            {
                return Err(GridError::InvalidExtent { axis });
            }
        }
        Ok(Self {
            sampling,
            placement: Node { origin },
        })
    }

    /// The world position of sample zero.
    #[inline]
    #[must_use]
    pub const fn origin(&self) -> [Length<T>; D] {
        self.placement.origin
    }

    /// Map a continuous index to physical position with one fused operation per axis.
    #[inline]
    #[must_use]
    pub fn position_from_index(&self, index: [T; D]) -> [Length<T>; D] {
        let spacing = self.sampling.spacing_in_unit();
        from_fn(|axis| {
            Length::from_base(
                index[axis].scalar_fmadd(spacing[axis], *self.placement.origin[axis].as_base()),
            )
        })
    }

    /// Map a physical position to a continuous index without clipping.
    #[inline]
    #[must_use]
    pub fn index_from_position(&self, position: [Length<T>; D]) -> [T; D] {
        let spacing = self.sampling.spacing_in_unit();
        from_fn(|axis| {
            (*position[axis].as_base() - *self.placement.origin[axis].as_base()) / spacing[axis]
        })
    }

    /// Map an in-bounds discrete sample index to a physical position.
    #[inline]
    #[must_use]
    pub fn sample_position(&self, index: [usize; D]) -> Option<[Length<T>; D]> {
        Some(self.position_from_index(self.continuous_if_in_bounds(index)?))
    }
}

impl<T: FloatElement, const D: usize> Grid<T, D, Centered> {
    /// Construct a lattice centered on world zero.
    ///
    /// # Errors
    ///
    /// Rejects invalid sampling, nonfinite full sample spans and multi-sample
    /// axes whose endpoints coincide after rounding.
    pub fn try_centered(shape: [usize; D], spacing: [Length<T>; D]) -> Result<Self, GridError<T>>
    where
        T: UnitScalar,
    {
        let sampling = CartesianSampling::try_new(shape, spacing).map_err(GridError::Sampling)?;
        for (axis, step) in sampling.spacing_in_unit().into_iter().enumerate() {
            let span =
                uniform_displacement(T::from_count(shape[axis] - 1), Length::from_base(step));
            if !span.as_base().is_finite()
                || (shape[axis] > 1 && T::from_f64(0.5) * *span.as_base() <= T::ZERO)
            {
                return Err(GridError::InvalidExtent { axis });
            }
        }
        Ok(Self {
            sampling,
            placement: Centered,
        })
    }

    /// The world position of sample zero.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> [Length<T>; D] {
        self.position_from_index([T::ZERO; D])
    }

    /// Map a continuous index to a centered position without clipping.
    #[inline]
    #[must_use]
    pub fn position_from_index(&self, index: [T; D]) -> [Length<T>; D] {
        let shape = self.shape();
        let spacing = self.spacing();
        from_fn(|axis| centered_sample_position(shape[axis], index[axis], spacing[axis]))
    }

    /// Map a centered position to a continuous index without clipping.
    #[inline]
    #[must_use]
    pub fn index_from_position(&self, position: [Length<T>; D]) -> [T; D] {
        let shape = self.shape();
        let spacing = self.spacing();
        from_fn(|axis| centered_sample_index(shape[axis], position[axis], spacing[axis]))
    }

    /// Map an in-bounds discrete sample index to a centered position.
    #[inline]
    #[must_use]
    pub fn sample_position(&self, index: [usize; D]) -> Option<[Length<T>; D]> {
        Some(self.position_from_index(self.continuous_if_in_bounds(index)?))
    }

    /// Locate the nearest sample between the first and last samples on every axis.
    #[inline]
    #[must_use]
    pub fn nearest_within_endpoints(&self, position: [Length<T>; D]) -> Option<[usize; D]> {
        let shape = self.shape();
        let spacing = self.spacing();
        let mut cells = [0; D];
        for axis in 0..D {
            cells[axis] = nearest_centered_sample_within_endpoints(
                shape[axis],
                position[axis],
                spacing[axis],
            )?;
        }
        Some(cells)
    }
}
