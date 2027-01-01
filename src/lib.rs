//! # gaia
//!
//! State-of-the-art watertight CFD mesh generation for millifluidic devices.
//!
//! This crate provides the canonical indexed and half-edge mesh representations,
//! a complete Boolean CSG pipeline, spatial-hash vertex welding, exact
//! geometric predicates, manifold/watertight checking, and OpenFOAM-compatible
//! I/O — all targeting millimetre-scale microfluidic channel geometries.
//!
//! ## Units
//!
//! A mesh knows the unit of its coordinates, [`IndexedMesh::length_unit`]:
//! millimetres unless its builder works in metres or it was told otherwise. See
//! [`LengthUnit`], and `infrastructure::io` for what each file format makes of it.
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! // Illustrative — see MeshBuilder for the full builder API.
//! use gaia::MeshBuilder;
//! let mesh: gaia::IndexedMesh = MeshBuilder::new().build();
//! assert!(mesh.face_count() == 0);
//! ```
//!
//! ## Architecture Diagram
//!
//! ```text
//! ┌─ gaia crate ─────────────────────────────────────────────────────────┐
//! │                                                                           │
//! │  Entry points                                                             │
//! │  ┌──────────────────┐    ┌───────────────────┐    ┌──────────────────┐   │
//! │  │  with_mesh(f)    │    │   MeshBuilder     │    │  csg_boolean_*   │   │
//! │  │  HalfEdgeMesh    │    │   IndexedMesh     │    │  CsgNode tree    │   │
//! │  └────────┬─────────┘    └────────┬──────────┘    └────────┬─────────┘   │
//! │           │                       │                         │             │
//! │  ┌────────▼─────────┐    ┌────────▼──────────┐   ┌────────▼──────────┐  │
//! │  │ permission/      │    │ storage/           │   │ csg/              │  │
//! │  │  GhostToken      │    │  VertexPool        │   │  BspTree          │  │
//! │  │  GhostCell       │    │  FaceStore         │   │  BvhTree          │  │
//! │  └────────┬─────────┘    │  EdgeStore         │   │  boolean pipeline │  │
//! │           │              └────────┬──────────┘   └───────────────────┘  │
//! │  ┌────────▼─────────┐            │                                       │
//! │  │ topology/        │    ┌────────▼──────────┐                           │
//! │  │  halfedge kernel │    │ geometry/          │                           │
//! │  │  BoundaryPatch   │    │  exact predicates  │                           │
//! │  │  ElementType     │    │  AABB, Plane, NURBS│                           │
//! │  └──────────────────┘    └───────────────────┘                           │
//! │                                                                           │
//! │  Cross-cutting: welding/  watertight/  quality/  io/  core/              │
//! └───────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Module Overview
//!
//! | Module | Contents |
//! |--------|---------|
//! | `domain::mesh` | `HalfEdgeMesh`, `IndexedMesh`, `MeshBuilder` |
//! | `domain::topology` | Half-edge structures, boundary patches, element types |
//! | `domain::geometry` | Exact predicates, AABB, plane, NURBS, builders |
//! | `application::welding` | 26-neighbor `SnappingGrid`, `SpatialHashGrid`, `MeshWelder` |
//! | `infrastructure::storage` | `VertexPool`, `FaceStore`, `EdgeStore`, `SlotPool` |
//! | `application::watertight` | Manifold check, Euler characteristic, repair |
//! | `application::quality` | Triangle quality metrics and validation reports |
//! | `infrastructure::permission` | `GhostToken`, `GhostCell`, `PermissionedArena` |
//! | [`core`] | Scalar types, indices (`VertexKey`, `VertexId`, …), errors |
//! | `infrastructure::io` | STL and VTK mesh I/O |
//! | `application::csg` | BSP-tree + BVH boolean operations |
//!
//! ## Invariants
//!
//! The following mesh invariants are enforced at all API boundaries:
//!
//! 1. **Manifold half-edge**: every interior edge is shared by exactly 2 faces;
//!    `twin(twin(he)) == he` and `next(prev(he)) == he`.
//! 2. **Spatial deduplication**: `VertexPool` and `SnappingGrid` guarantee that
//!    no two vertex positions are closer than `TOLERANCE` apart.
//! 3. **Watertight closure**: `IndexedMesh::is_watertight()` verifies zero
//!    boundary edges (every edge has exactly 2 adjacent faces).
//! 4. **Generational key safety**: `VertexKey` / `FaceKey` values are valid
//!    only within the mesh that created them; stale keys return `None`.

// The lint floor lives in Cargo.toml `[lints]`, where CI can deny it. The
// block that used to sit here declared `warn` levels nothing ever ran under
// `-D warnings`, so it enforced nothing; twelve of its allows were also dead
// (the lints no longer fire, or no longer exist in the pedantic group).
//
// Test code is exempt from the panic-policy lint: an `unwrap()` in a test is
// the assertion, not an input-dependent failure path. This is the crate-root
// half of that carve-out; the example, bench, bin and integration-test targets
// carry their own, since they are separate crates.
// Every public item is documented; the workspace lint table denies the same.
#![deny(missing_docs)]
#![cfg_attr(
    test,
    expect(
        clippy::unwrap_used,
        reason = "test code: an unwrap is the assertion, not an input-dependent failure path"
    )
)]
// Test code is exempt from the float-comparison lint: exact float equality in
// test assertions verifies IEEE-754 behaviour of specific computations (e.g.
// that a GWN on an empty mesh is exactly 0.0, or that two constants derived
// from the same formula agree bit-for-bit).
#![cfg_attr(
    test,
    expect(
        clippy::float_cmp,
        reason = "test code: direct float equality assertions verify exact computed values and IEEE-754 properties"
    )
)]
// Test code is exempt from integer-truncation and floating-point precision-loss
// lints: test fixtures deliberately use raw casts to construct boundary values,
// small mesh counts, and coordinate arrays that are known to be in range.
#![cfg_attr(
    test,
    expect(
        clippy::cast_possible_truncation,
        reason = "test code: truncation casts in known-bounded test fixture values"
    )
)]
#![cfg_attr(
    test,
    expect(
        clippy::cast_precision_loss,
        reason = "test code: precision-loss casts for test fixture coordinates and counts"
    )
)]

pub mod application;
pub mod domain;
pub mod infrastructure;
#[cfg(test)]
pub mod test_support;

/// Unified error type for all gaia operations.
pub use domain::core::error::{Error, ErrorContext, NurbsKind, Result};

/// Unit of length that the coordinates of a mesh are stored in.
pub use domain::core::LengthUnit;

/// Canonical watertight-first indexed surface mesh.
pub use domain::mesh::IndexedMesh;

/// Ergonomic builder for `IndexedMesh`.
pub use domain::mesh::MeshBuilder;

/// Validated tetrahedral volume-mesh builder.
pub use domain::mesh::TetrahedralMeshBuilder;

/// Branded half-edge surface mesh.
pub use domain::mesh::HalfEdgeMesh;

/// Canonical entry point for branded mesh operations.
pub use domain::mesh::with_mesh;

// ── Convenience re-exports ────────────────────────────────────────────────────

/// Normal-orientation analysis report for `IndexedMesh` surfaces.
pub use application::quality::{analyze_normals, NormalAnalysis};

/// Named CFD boundary patch (Inlet / Outlet / Wall / Symmetry / Periodic).
pub use domain::topology::halfedge::BoundaryPatch;

/// CFD boundary patch type discriminant.
pub use domain::topology::halfedge::PatchType;

/// Open polyline — the canonical curve type for tractography streamlines.
pub use domain::geometry::Polyline;

/// Polyline construction and operation errors.
pub use domain::geometry::PolylineError;

/// Andrew's monotone-chain 2-D convex hull.
pub use domain::geometry::convex_hull_2d;

/// Incremental edge-welded Marching Tetrahedra isosurface extractor.
pub use domain::geometry::isosurface::{extract_marching_tets_cell, MarchingTetrahedra};

/// Chart-based UV atlas parameterization for [`IndexedMesh`].
pub use domain::mesh::{parameterize_mesh_uv, UvAtlasConfig, UvAtlasLayout};

/// Balanced generic `D`-dimensional k-d tree.
pub use infrastructure::spatial::{KdTree, SpatialPoint};

/// Deterministic geodesic samples carrying a unit-vector invariant.
pub use domain::geometry::UnitSphereDirectionSet;

/// Exact Shewchuk orientation result.
pub use domain::geometry::Orientation;

/// Directed half-line with a normalized direction and its construction error.
pub use domain::geometry::{Ray, RayError};

/// Axis-aligned bounding box — the ray/voxel traversal companion to [`Ray`]
/// (`Ray::intersect_aabb`), consumed by downstream imaging and dose ray-tracers.
pub use domain::geometry::Aabb;

/// Analytic mesh primitives (26 builders from tetrahedron to truncated icosahedron).
pub use domain::geometry::primitives;

/// Primitive builder re-exports for ergonomic top-level access.
pub use domain::geometry::{
    Antiprism,
    BiconcaveDisk,
    Capsule,
    Cone,
    Cube,
    Cuboctahedron,
    Cylinder,
    Disk,
    Dodecahedron,
    Elbow,
    Ellipsoid,
    // TPMS expansion: Neovius, Lidinoid, I-WP, Split P, FRD, Fischer-Koch C(Y)
    FischerKochCySphere,
    FrdSphere,
    Frustum,
    GeodesicSphere,
    GyroidSphere,
    HelixSweep,
    Icosahedron,
    IwpSphere,
    LidinoidSphere,
    LinearSweep,
    NeoviusSphere,
    Octahedron,
    Pipe,
    Pyramid,
    RevolutionSweep,
    RoundedCube,
    SchwarzDSphere,
    SchwarzPSphere,
    SerpentineTube,
    SphericalShell,
    SplitPSphere,
    StadiumPrism,
    Tetrahedron,
    Torus,
    TruncatedIcosahedron,
    UvSphere,
};

/// Application-level channel builders.
pub use application::channel::{
    BranchingMeshBuilder, ChannelPath, ChannelPathError, ChannelProfile, SerpentineMeshBuilder,
    SubstrateBuilder, SweepError, SweepMesher, VenturiMeshBuilder,
};
