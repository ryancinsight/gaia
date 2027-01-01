//! Iso-surface extraction from scalar fields sampled on structured grids.
//!
//! This module owns gaia's one marching-cubes implementation: the lookup
//! tables ([`tables`]), the cell loop with its exact edge-keyed vertex cache
//! (`engine`), and the public sampled-grid extractors [`marching_cubes`],
//! [`marching_cubes_gated`], and [`marching_cubes_masked`]. The TPMS builders
//! in [`super::tpms`] run on the same engine.
//!
//! ## Sampled grids
//!
//! A [`SampledField`] borrows the node values of a 3-D grid together with its
//! [`OrthonormalGridFrame`] (shape, origin, spacing and direction cosines,
//! from `gaia-cartesian`) and the memory strides of its three index axes.
//! Node `(i, j, k)` lies at
//!
//! ```text
//! x = origin + D · (spacing ⊙ [i, j, k])
//! ```
//!
//! where column `c` of the direction matrix `D` is the world direction of index
//! axis `c` and `spacing[c]` is the node pitch along it. An [`AffineGridFrame`]
//! serves directions that are invertible but not orthonormal, such as rounded
//! cosines from an image file or the shear of a gantry tilt. 3-D mesh vertices use millimetre counts.
//!
//! [`marching_squares`] returns Aequitas physical positions and
//! [`marching_squares_index`] returns continuous lattice positions.
//! Convert a world point with `p.map(|x| x.in_unit::<Millimeter>())`
//! when comparing it with a default mesh. Never scale an index as a length.
//!
//! ## Output contract
//!
//! [`marching_cubes`] returns an [`IndexedMesh`] in which
//!
//! * every crossed grid edge contributes exactly one vertex, shared by all the
//!   cells around that edge (exact, edge-keyed — no distance weld);
//! * faces are wound so their right-hand normal points from the
//!   [`Interior`] side to the exterior, in world space, also for mirrored
//!   (`det D < 0`) frames;
//! * the surface is closed wherever the field's interior does not touch the
//!   grid boundary;
//! * vertex normals follow [`VertexNormals`]: by default the normalised field
//!   gradient, signed to point to the exterior like the faces.
//!
//! ## Ambiguity
//!
//! The extractor uses the canonical Lorensen–Cline/Bourke tables, which
//! resolve every ambiguous face by separating the interior corners; that rule
//! is applied identically on both sides of every face, so the output has no
//! cracks. (Neither predecessor in ritk-filter or kwavers implemented the
//! asymptotic decider or MC33.)
//!
//! ## References
//!
//! Lorensen, W. E. & Cline, H. E. (1987). *Marching cubes: a high resolution 3D
//! surface construction algorithm.* SIGGRAPH '87, 163–169.

mod engine;
mod marching_squares;
mod marching_tetrahedra;
mod sampled;
pub mod tables;

pub(crate) use engine::{march, Lattice};
pub use gaia_cartesian::{AffineGridFrame, GridFrame, OrthonormalGridFrame};
pub use marching_squares::{
    marching_squares, marching_squares_index, IsoContourOptions, SampledField2D,
};
pub use marching_tetrahedra::{extract_marching_tets_cell, MarchingTetrahedra};
pub use sampled::{
    marching_cubes, marching_cubes_gated, marching_cubes_masked, IsoSurfaceError,
    IsoSurfaceOptions, SampledField,
};

use crate::domain::mesh::indexed::NormalWeighting;
#[cfg(doc)]
use crate::domain::mesh::IndexedMesh;

/// Which side of the iso-value is the solid the surface encloses.
///
/// A node is interior iff its value lies *strictly* on this side; a node
/// exactly at the iso-value, or incomparable to it (NaN), is exterior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Interior {
    /// Values above the iso-value are inside — bright objects in an image,
    /// foreground `1` in a label map, concentration or pressure blobs.
    #[default]
    Above,
    /// Values below the iso-value are inside — signed-distance fields that are
    /// negative inside, and the `F < c` phase of a TPMS.
    Below,
}

/// Which normals [`marching_cubes`], [`marching_cubes_gated`], and
/// [`marching_cubes_masked`] store on the vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VertexNormals {
    /// Zero normals; nothing is computed.
    Zero,
    /// The normalised field gradient interpolated along the crossed edge and
    /// signed to point to the exterior. Gradients come from central
    /// differences at interior nodes and one-sided differences at the grid
    /// boundary, in world space (spacing and direction applied).
    #[default]
    Gradient,
    /// Normals recomputed from the extracted faces with the given weighting
    /// (see [`IndexedMesh::recompute_normals_weighted`]).
    Faces(NormalWeighting),
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_affine;
#[cfg(test)]
mod tests_gating;
#[cfg(test)]
mod tests_reference;
