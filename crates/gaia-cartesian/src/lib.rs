#![no_std]
#![deny(missing_docs)]
//! Allocation-free geometry for uniform Cartesian voxels.
//!
//! The origin-zero voxel grid stores axis counts, spacings and upper bounds.
//! Translated operations use [`UniformGrid`] and [`UniformAxis`]. Oriented
//! grids use [`index_to_world`] and [`world_to_index`] with direction matrices.
//! Positions and spacings use one caller-selected length unit. Directions
//! are dimensionless. Face ordering uses binary64 operations.

mod cartesian;
mod oriented;

pub use cartesian::{
    adjacent, first_crossing, sample_coordinate, CartesianGrid, FaceCrossing, GridAxisError,
    UniformAxis, UniformGrid,
};

pub use oriented::{index_to_world, invert_direction, world_to_index};
