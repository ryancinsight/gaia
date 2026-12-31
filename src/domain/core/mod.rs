//! Core types: scalar abstraction, units, indices, errors, constants.
//!
//! Single source of truth for all fundamental types used across the crate.

pub mod constants;
pub mod error;
pub mod index;
pub mod length_unit;
pub mod scalar;

pub use error::{require, Error, ErrorContext, MeshError, MeshResult, NurbsKind, Result};
pub use index::{
    EdgeId, FaceId, FaceKey, HalfEdgeKey, PatchKey, RegionId, RegionKey, VertexId, VertexKey,
};
pub use length_unit::LengthUnit;
#[expect(deprecated, reason = "kept for one release")]
pub use scalar::Real;
pub use scalar::Scalar;
