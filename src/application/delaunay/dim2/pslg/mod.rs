//! PSLG vertex, segment, and graph types.
//!
//! A Planar Straight-Line Graph (PSLG) is the standard input representation
//! for constrained Delaunay triangulation.

pub mod graph;
pub mod segment;
pub mod vertex;

mod crossings;
mod intersection;
mod sweep;
mod validation;

pub use graph::Pslg;
pub use segment::PslgSegmentId;
pub use vertex::PslgVertexId;
