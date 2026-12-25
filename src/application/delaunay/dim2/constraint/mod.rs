//! Constrained Delaunay Triangulation (CDT) extension.
//!
//! After constructing a Delaunay triangulation, the triangles that a segment of
//! the PSLG crosses are replaced by ones that have it as an edge.

pub mod cavity;
pub mod enforce;

pub use enforce::Cdt;
