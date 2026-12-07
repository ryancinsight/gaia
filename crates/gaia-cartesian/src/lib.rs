#![no_std]
#![deny(missing_docs)]
//! Allocation-free geometry for uniform Cartesian voxels.
//!
//! The origin-zero voxel grid stores axis counts, spacings and upper bounds.
//! Translated operations use [`UniformGrid`] and [`UniformAxis`]. Oriented
//! grids use [`index_to_world`] and [`world_to_index`] with direction matrices.
//! [`CartesianSampling`] validates shapes and accepts Aequitas lengths.
//! Positions and spacings use one unit selected by the caller. Directions
//! are dimensionless. Face ordering uses binary64 operations.

mod cartesian;
mod oriented;
mod sampling;

pub use cartesian::{
    adjacent, first_crossing, sample_coordinate, CartesianGrid, FaceCrossing, GridAxisError,
    UniformAxis, UniformGrid,
};

pub use oriented::{index_to_world, invert_direction, world_to_index};
pub use sampling::{CartesianSampling, CartesianSamplingError};
