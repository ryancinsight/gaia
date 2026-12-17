//! Validated grid geometry and half-open point location.

mod axis;
mod crossing;
mod uniform;

use core::fmt;
use crossing::crossing_in_cell;
use eunomia::FloatElement;

use crate::quantity::{AxisSpacing, WorldPosition};

pub use axis::{sample_coordinate, sample_index, UniformAxis};
pub use crossing::{adjacent, first_crossing, FaceCrossing};
pub use uniform::UniformGrid;

/// Invalid specification of a grid axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GridAxisError {
    /// Axis index in x, y, z order.
    pub axis: usize,
}

impl fmt::Display for GridAxisError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid Cartesian grid axis {}", self.axis)
    }
}

impl core::error::Error for GridAxisError {}

/// Validated, origin-zero Cartesian voxels with half-open cell bounds.
#[derive(Clone, Copy, Debug)]
pub struct CartesianGrid {
    shape: [usize; 3],
    spacing: [f64; 3],
    upper: [f64; 3],
}

impl CartesianGrid {
    /// Validate the grid and calculate its outer face coordinates.
    ///
    /// # Errors
    ///
    /// Returns the first axis with zero cells, more than 2^52 cells,
    /// nonpositive or nonfinite spacing, or a nonfinite upper bound.
    #[inline]
    pub fn try_new(
        shape: [usize; 3],
        spacing: [AxisSpacing<f64>; 3],
    ) -> Result<Self, GridAxisError> {
        let spacing = spacing.map(AxisSpacing::base);
        let mut upper = [0.0; 3];
        for axis in 0..3 {
            let count = shape[axis];
            let width = spacing[axis];
            let bound = face_coordinate(count, width);
            if !axis::valid_count_and_spacing(count, width) || !bound.is_finite() {
                return Err(GridAxisError { axis });
            }
            upper[axis] = bound;
        }
        Ok(Self {
            shape,
            spacing,
            upper,
        })
    }

    /// Locate a point using the rounded face coordinates.
    ///
    /// Returns `None` for exterior and nonfinite points. A point exactly at
    /// an interior face belongs to the cell on the higher-index side.
    #[inline]
    #[must_use]
    pub fn locate(&self, pos: [WorldPosition<f64>; 3]) -> Option<[usize; 3]> {
        let pos = pos.map(WorldPosition::base);
        let mut cell = [0; 3];
        for (axis, point) in pos.into_iter().enumerate() {
            let grid_axis = UniformAxis {
                count: self.shape[axis],
                spacing: self.spacing[axis],
                origin: 0.0,
                upper: self.upper[axis],
            };
            cell[axis] = grid_axis.locate_with_upper::<false, false>(point)?;
        }
        Some(cell)
    }

    /// Find the first crossed face of a cell. See [`first_crossing`] for
    /// the position, direction and tie conventions. The cell must be inside
    /// this grid.
    #[inline]
    #[must_use]
    pub fn crossing(
        &self,
        pos: [WorldPosition<f64>; 3],
        dir: [f64; 3],
        cell: [usize; 3],
    ) -> FaceCrossing {
        let pos = pos.map(WorldPosition::base);
        crossing_in_cell::<true>(pos, dir, cell, self.spacing)
    }

    /// Return the cell across a face, or `None` at the exterior.
    ///
    /// # Panics
    ///
    /// Panics for an axis outside 0 through 2.
    #[inline]
    #[must_use]
    pub fn adjacent(&self, cell: [usize; 3], axis: usize, positive: bool) -> Option<[usize; 3]> {
        adjacent(cell, self.shape, axis, positive)
    }
}

/// Coordinate of face `index` along an axis of cell width `width`.
///
/// [`FloatElement::from_count`] converts `index` exactly through 2^53 and
/// to the nearest binary64 value above that, and the product with `width`
/// rounds to nearest. A validated grid passes indices of at most 2^52 from
/// [`CartesianGrid::locate`], and from [`CartesianGrid::crossing`] for a
/// cell inside it. [`CartesianGrid::try_new`] also passes a count it has
/// not yet checked, and discards the bound computed from it when the count
/// is above 2^52. [`first_crossing`] passes the face index of a
/// caller-supplied cell, which no grid bounds.
#[inline]
fn face_coordinate(index: usize, width: f64) -> f64 {
    f64::from_count(index) * width
}
