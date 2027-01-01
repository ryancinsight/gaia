//! Exact arithmetic spatial partitioning structures.
//!
//! Features the SAH-BVH for fast broad-phase and the Sparse Voxel DAG (SSVDAG)
//! for exact scalar-field partitioning.

pub mod bvh;
pub mod kdtree;
pub mod ssvdag;

pub use kdtree::{KdTree, SpatialPoint};
