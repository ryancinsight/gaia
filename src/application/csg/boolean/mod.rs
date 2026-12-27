//! Boolean operations: union, difference, intersection.
//!
//! This module exposes two API levels:
//!
//! ## Low-level face-soup API (backward compatible)
//!
//! [`csg_boolean`] operates on `Vec<FaceData>` + a shared `VertexPool`.
//! It preserves the historical API shape but now dispatches across:
//! - coplanar 2-D Boolean handling for flat meshes,
//! - arrangement/corefine reconstruction for intersecting meshes,
//! - whole shells for solids whose surfaces do not meet.
//!
//! ## High-level `IndexedMesh` API (new in Phase 8)
//!
//! [`csg_boolean`] takes two `IndexedMesh` objects, merges their
//! vertex pools, runs the Boolean pipeline, and reconstructs a fresh mesh.
//!
//! [`CsgNode`] provides a composable CSG tree that evaluates lazily.

pub mod containment;
pub mod indexed;
pub mod operations;
pub mod tree;

mod normalization;
mod rectangular_prism;

pub use indexed::{csg_boolean, csg_boolean_nary};
pub use operations::BooleanOp;
pub use tree::CsgNode;
