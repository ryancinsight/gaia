//! Prepared, translated Cartesian cell lookup.

use super::{GridAxisError, UniformAxis};
use crate::quantity::{AxisSpacing, WorldPosition};

/// A prepared array of uniform Cartesian axes for repeated cell lookup.
///
/// Each axis has its own spacing, lower face and cell count. The coordinate
/// and index arrays use the same order throughout. Preparation validates
/// the axes once without allocating and does not depend on field layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniformGrid<const D: usize> {
    axes: [UniformAxis; D],
}

impl<const D: usize> UniformGrid<D> {
    /// Prepare the bounds of each axis in a common physical length unit.
    ///
    /// # Errors
    ///
    /// Returns the index of the first invalid axis under [`UniformAxis::new`],
    /// or axis zero for an empty set of axes.
    #[inline]
    pub fn try_new(
        shape: [usize; D],
        origin: [WorldPosition<f64>; D],
        spacing: [AxisSpacing<f64>; D],
    ) -> Result<Self, GridAxisError> {
        if D == 0 {
            return Err(GridAxisError { axis: 0 });
        }
        let first =
            UniformAxis::new(shape[0], origin[0], spacing[0]).ok_or(GridAxisError { axis: 0 })?;
        let mut axes = [first; D];
        for (axis, output) in axes.iter_mut().enumerate().skip(1) {
            *output = UniformAxis::new(shape[axis], origin[axis], spacing[axis])
                .ok_or(GridAxisError { axis })?;
        }
        Ok(Self { axes })
    }

    /// Access the prepared axes in the same order as the input geometry.
    #[inline]
    #[must_use]
    pub const fn axes(&self) -> &[UniformAxis; D] {
        &self.axes
    }

    /// Test membership in the half-open domain.
    #[inline]
    #[must_use]
    pub fn contains(&self, point: [WorldPosition<f64>; D]) -> bool {
        self.axes
            .iter()
            .zip(point)
            .all(|(axis, value)| axis.contains(value))
    }

    /// Locate a point in the half-open domain.
    #[inline]
    #[must_use]
    pub fn locate(&self, point: [WorldPosition<f64>; D]) -> Option<[usize; D]> {
        self.locate_cell::<false>(point)
    }

    /// Locate a point, assigning each exact upper face to its last cell.
    #[inline]
    #[must_use]
    pub fn locate_including_upper(&self, point: [WorldPosition<f64>; D]) -> Option<[usize; D]> {
        self.locate_cell::<true>(point)
    }

    #[inline]
    fn locate_cell<const INCLUDE_UPPER: bool>(
        &self,
        point: [WorldPosition<f64>; D],
    ) -> Option<[usize; D]> {
        let mut cell = [0; D];
        for (axis, (position, index)) in self.axes.iter().zip(point.into_iter().zip(&mut cell)) {
            *index = axis.locate_with_upper::<true, INCLUDE_UPPER>(position.base())?;
        }
        Some(cell)
    }
}
