#![no_std]
#![deny(missing_docs)]
//! Allocation-free geometry for uniform Cartesian voxels.
//!
//! The origin-zero voxel grid stores axis counts, spacings and upper bounds.
//! Translated operations use [`UniformGrid`] and [`UniformAxis`] without allocating a mesh.
//! Positions and spacings use one caller-selected length unit. Directions
//! are dimensionless. Face ordering uses binary64 operations.

mod cartesian;

pub use cartesian::{
    CartesianGrid, FaceCrossing, GridAxisError, UniformAxis, UniformGrid, adjacent, first_crossing,
    sample_coordinate,
};
