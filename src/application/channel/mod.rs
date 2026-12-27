//! Millifluidic channel construction.
//!
//! Generates watertight mesh geometry for microfluidic/millifluidic channels,
//! substrates, and junctions. Adapted from blue2mesh's extrusion pipeline
//! but using indexed mesh storage.
//!
//! [`BranchingMeshBuilder`], [`SerpentineMeshBuilder`] and [`VenturiMeshBuilder`]
//! make meshes in metres, [`SubstrateBuilder`] in millimetres. Each mesh says so
//! ([`IndexedMesh::length_unit`](crate::IndexedMesh::length_unit)), and
//! [`SweepMesher`] follows the pool it is given.

mod parameters;
pub mod path;
pub mod profile;
pub mod substrate;
pub mod sweep;

pub use path::{ChannelPath, ChannelPathError};
pub use profile::ChannelProfile;
pub use substrate::SubstrateBuilder;
pub use sweep::{SweepError, SweepMesher};

pub mod branching;
pub mod serpentine;
pub mod venturi;

pub use branching::BranchingMeshBuilder;
pub use serpentine::SerpentineMeshBuilder;
pub use venturi::VenturiMeshBuilder;
