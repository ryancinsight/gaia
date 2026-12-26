#![no_std]
#![deny(missing_docs)]
//! Allocation-free geometry for Cartesian grids.
//!
//! The origin-zero voxel grid stores axis counts, spacings and upper bounds.
//! Translated operations use [`UniformGrid`] and [`UniformAxis`]. Oriented
//! grids use [`index_to_world`] and [`world_to_index`] with direction matrices,
//! [`OrthonormalGridFrame`] when their axes are perpendicular, or
//! [`AffineGridFrame`] for any invertible direction.
//! [`Grid`] owns Aequitas-typed sampling geometry with a placement in its type.
//! [`CartesianSampling`] provides origin-free displacements in a selected unit.
//! [`ExplicitAxis`] borrows non-uniform faces in a declared length unit.
//! Directions are dimensionless. The uniform voxel traversal uses binary64
//! face ordering.

mod affine;
mod cartesian;
mod centered_axis;
mod explicit_axis;
mod frame;
mod grid;
mod native_axis;
mod oriented;
mod quantity;
mod sampling;

pub use affine::{AffineGridFrame, AffineGridFrameError};
pub use cartesian::{
    adjacent, first_crossing, sample_coordinate, sample_index, CartesianGrid, FaceCrossing,
    GridAxisError, UniformAxis, UniformGrid,
};

pub use centered_axis::{
    centered_sample_index, centered_sample_position, nearest_centered_sample_within_endpoints,
    nearest_sample_index, nearest_sample_index_clamped,
};
pub use explicit_axis::{ExplicitAxis, ExplicitAxisError, ExplicitFace};
pub use frame::{GridFrame, GridFrameError, OrthonormalGridFrame};
pub use grid::{Centered, Grid, GridError, Node};
pub use native_axis::{uniform_displacement, uniform_interval_spacing, uniform_position};
pub use oriented::{
    index_to_world, index_to_world_linear, index_to_world_linear_raw, index_to_world_raw,
    invert_direction, world_to_index, world_to_index_linear, world_to_index_linear_raw,
    world_to_index_raw,
};
pub use quantity::{AxisSpacing, WorldPosition};
pub use sampling::{CartesianSampling, CartesianSamplingError};
