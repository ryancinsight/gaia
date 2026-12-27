//! Coplanar 2-D Boolean operations for flat surface meshes.
//!
//! When both operand meshes are flat (all triangles share a common plane),
//! the standard 3-D intersection/classification pipelines break down because
//! `orient_3d` degenerates for all coplanar query points.
//!
//! So they are resolved in the plane: [`basis`] projects the faces to it, and
//! [`operations`] overlays their outlines in one constrained Delaunay
//! triangulation and keeps the pieces that belong to the result. The boundary is
//! made of the exact crossings of the outlines, lifted back to 3-D, and all pieces
//! meet along whole edges.

pub mod basis;
pub mod geometry2d;
pub mod operations;

pub(crate) use basis::{basis_of_largest, detect_flat_plane};
pub(crate) use operations::{boolean_flat, boolean_in_plane, outlines_cross, Sheets};
