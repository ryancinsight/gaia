#![no_std]
#![deny(missing_docs)]
//! Allocation-free geometry for uniform Cartesian voxels.
//!
//! The grid stores only the three axis counts, spacings and upper bounds.
//! Positions and spacings use one caller-selected length unit. Directions
//! are dimensionless. Face ordering uses binary64 operations.

mod cartesian;

pub use cartesian::{adjacent, first_crossing, CartesianGrid, FaceCrossing, GridAxisError};
