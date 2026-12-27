# User Guide

Gaia is the Atlas stack's mesh-generation library. This chapter shows how to
use each mesh family from Rust and documents the key API surface. Every mesh
[carries the unit](#units-of-length) of its coordinates; physical quantities use
[`aequitas`](https://docs.rs/aequitas) types to prevent unit confusion at the
type-system level.

> **Hosted book:** The complete Gaia Mesh Book — including this guide, the
> reviewed gallery, and the full model catalog — is published at
> **<https://ryancinsight.github.io/gaia/>** and is rebuilt on every push to
> `main` by the `Gaia mesh book` GitHub Actions workflow.

## Dependency

```toml
[dependencies]
gaia = { package = "gaia-mesh", version = "0.13.0" }
aequitas = "0.14.1"   # for typed length/angle quantities
```

---

## Units of Length

`IndexedMesh::length_unit` says what the coordinates of a mesh count. It is a
`LengthUnit`, an `aequitas` unit as a value, and there is no other way to make
one: `LengthUnit::of::<Inch>()`.

| Made by | Unit |
|---------|------|
| Primitives, `SubstrateBuilder`, TPMS and iso-surfaces, file readers, `IndexedMesh::new` | millimetre |
| Serpentine, Venturi and branching builders | metre |
| `IndexedMesh::with_length_unit(unit)`, `welding_within(unit, distance)`, and builders with `.with_length_unit(unit)` | `unit` |
| A mesh made from another mesh | that of the mesh; for a Boolean, that of the first operand |

Two calls change it, and they are opposites:

```rust,ignore
use aequitas::systems::si::units::{Meter, Millimeter};
use gaia::LengthUnit;

// A cube of 10 mm.
let mut mesh = Cube::centred(10.0).build().expect("cube");

// Same cube, other numbers: 0.01 m. Coordinates and weld tolerance are scaled.
mesh.convert_to_length_unit(LengthUnit::of::<Meter>());

// Same numbers, another cube: 0.01 mm.
mesh.declare_length_unit(LengthUnit::of::<Millimeter>());
```

Declare the unit of numbers that were in it all along, such as the vertices of
an STL file in inches. To build a mesh in metres from the start, use
`IndexedMesh::with_length_unit`: a new mesh welds within 1e-4 mm, and declaring
it to be in metres afterwards would make that 0.1 mm. For the same reason,
name the unit of an OBJ or PLY file when it is read (see
[Reading files](#reading-files)).

To choose the weld distance, state it as a length. `with_tolerance` and
`with_cell_size` take numbers, which are another distance in each unit:

```rust,ignore
use aequitas::systems::si::{quantities::Length, units::{Meter, Nanometer}};

let distance = Length::from_unit::<Nanometer>(500.0);
let mesh = IndexedMesh::welding_within(LengthUnit::of::<Meter>(), distance);
```

`area` and `volume` return an `aequitas` `Area` and `Volume`, which are the same
in whichever unit the mesh is. `surface_area` and `signed_volume` return bare
numbers in the square and the cube of its unit.

```rust,ignore
use aequitas::systems::si::units::{CubicMillimeter, SquareMillimeter};

println!("{:.1}", mesh.area().display(SquareMillimeter)); // 600.0 mm²
let cubic_millimetres = mesh.volume().in_unit::<CubicMillimeter>();
```

Attributes are not converted, for the mesh does not know what they measure.

---

## Primitive Meshes

All primitives implement `PrimitiveMesh` and return `Result<IndexedMesh, PrimitiveError>`.

### Cube

The canonical closed cuboid. `Cube::unit()` and `Cube::centred(side)` are
convenience constructors. Dimensions are in millimetres, as for all primitives.

```rust,ignore
use gaia::{Cube, primitives::PrimitiveMesh};

// Cube of 2 mm centred at the origin
let mesh = Cube::centred(2.0).build().expect("cube");
assert_eq!(mesh.vertex_count(), 8);
assert_eq!(mesh.face_count(), 12);
assert!(mesh.is_watertight());
```

![Cube](figures/models/primitive/cube.svg)

### UV Sphere

Latitude–longitude parametric sphere; increasing `segments`/`stacks` reduces
faceting error.

```rust,ignore
use gaia::{UvSphere, primitives::PrimitiveMesh};
use gaia::domain::core::scalar::Point3r;

let mesh = UvSphere {
    radius: 1.0,
    center: Point3r::origin(),
    segments: 32,
    stacks: 16,
}
.build()
.expect("sphere");
```

![UV sphere](figures/models/primitive/uv-sphere.svg)

### Geodesic Sphere

Icosphere subdivision — uniform triangles, minimal variation in face area.

```rust,ignore
use gaia::{GeodesicSphere, primitives::PrimitiveMesh};

let mesh = GeodesicSphere::default().build().expect("geodesic sphere");
```

![Geodesic sphere](figures/models/primitive/geodesic-sphere.svg)

### Cylinder / Cone / Frustum / Capsule / Pipe

```rust,ignore
use gaia::primitives::PrimitiveMesh;
use gaia::{Cylinder, Cone, Frustum, Capsule, Pipe};

let cyl     = Cylinder::default().build().expect("cylinder");
let cone    = Cone::default().build().expect("cone");
let frustum = Frustum::default().build().expect("frustum");
let capsule = Capsule::default().build().expect("capsule");
let pipe    = Pipe::default().build().expect("pipe");
```

| Model | Preview |
|-------|---------|
| Cylinder | ![Cylinder](figures/models/primitive/cylinder.svg) |
| Cone     | ![Cone](figures/models/primitive/cone.svg)         |
| Frustum  | ![Frustum](figures/models/primitive/frustum.svg)   |
| Capsule  | ![Capsule](figures/models/primitive/capsule.svg)   |
| Pipe     | ![Pipe](figures/models/primitive/pipe.svg)         |

### Torus / Ellipsoid / Disk / Spherical Shell

```rust,ignore
use gaia::{Torus, Ellipsoid, Disk, SphericalShell};
use gaia::primitives::PrimitiveMesh;

let torus   = Torus::default().build().expect("torus");
let ellipse = Ellipsoid::default().build().expect("ellipsoid");
```

| Model | Preview |
|-------|---------|
| Torus         | ![Torus](figures/models/primitive/torus.svg)                         |
| Ellipsoid     | ![Ellipsoid](figures/models/primitive/ellipsoid.svg)                 |
| Disk          | ![Disk](figures/models/primitive/disk.svg)                           |
| Spherical shell | ![Spherical shell](figures/models/primitive/spherical-shell.svg)   |

### Polyhedra

```rust,ignore
use gaia::primitives::PrimitiveMesh;
use gaia::{Tetrahedron, Octahedron, Icosahedron, Dodecahedron};

let tet = Tetrahedron.build().expect("tetrahedron");
let ico = Icosahedron.build().expect("icosahedron");
```

| Model | Preview |
|-------|---------|
| Tetrahedron           | ![Tetrahedron](figures/models/primitive/tetrahedron.svg)                    |
| Octahedron            | ![Octahedron](figures/models/primitive/octahedron.svg)                      |
| Icosahedron           | ![Icosahedron](figures/models/primitive/icosahedron.svg)                    |
| Dodecahedron          | ![Dodecahedron](figures/models/primitive/dodecahedron.svg)                  |
| Cuboctahedron         | ![Cuboctahedron](figures/models/primitive/cuboctahedron.svg)                |
| Truncated icosahedron | ![Truncated icosahedron](figures/models/primitive/truncated-icosahedron.svg)|
| Pyramid               | ![Pyramid](figures/models/primitive/pyramid.svg)                            |
| Antiprism             | ![Antiprism](figures/models/primitive/antiprism.svg)                        |

### Sweeps and Compound Shapes

| Model | Preview |
|-------|---------|
| Linear sweep    | ![Linear sweep](figures/models/primitive/linear-sweep.svg)        |
| Revolution sweep| ![Revolution sweep](figures/models/primitive/revolution-sweep.svg)|
| Helix sweep     | ![Helix sweep](figures/models/primitive/helix-sweep.svg)          |
| Serpentine tube | ![Serpentine tube](figures/models/primitive/serpentine-tube.svg)  |
| Rounded cube    | ![Rounded cube](figures/models/primitive/rounded-cube.svg)        |
| Biconcave disk  | ![Biconcave disk](figures/models/primitive/biconcave-disk.svg)    |
| Stadium prism   | ![Stadium prism](figures/models/primitive/stadium-prism.svg)      |

---

## TPMS Surfaces

Triply Periodic Minimal Surfaces are sphere-clipped implicit-surface meshes
with zero mean curvature. Adjust `iso_value` to shift the isosurface position.

```rust,ignore
use gaia::{GyroidSphere, primitives::PrimitiveMesh};

let gyroid = GyroidSphere {
    radius: 2.0,
    period: 2.0,
    resolution: 18,
    iso_value: 0.0,
}
.build()
.expect("gyroid sphere");
```

| Family            | Preview |
|-------------------|---------|
| Gyroid            | ![Gyroid sphere](figures/models/primitive/gyroid-sphere.svg)          |
| Schwarz-P         | ![Schwarz-P sphere](figures/models/primitive/schwarz-p-sphere.svg)    |
| Schwarz-D         | ![Schwarz-D sphere](figures/models/primitive/schwarz-d-sphere.svg)    |
| Neovius           | ![Neovius sphere](figures/models/primitive/neovius-sphere.svg)        |
| IWP               | ![I-WP sphere](figures/models/primitive/iwp-sphere.svg)               |
| Split-P           | ![Split-P sphere](figures/models/primitive/split-p-sphere.svg)        |
| FRD               | ![FRD sphere](figures/models/primitive/frd-sphere.svg)                |
| Fischer-Koch C(Y) | ![Fischer-Koch](figures/models/primitive/fischer-koch-cy-sphere.svg)  |
| Lidinoid          | ![Lidinoid](figures/models/primitive/lidinoid-sphere.svg)             |

---

## Channel and Millifluidic Meshes

Channel builders use [`aequitas`] `Length` quantities for all dimensional
inputs to prevent metre/millimetre confusion. The meshes are in metres and say
so. `build_surface` returns a `BuildError` for parameters without a geometry,
such as a diameter of zero, no periods, or a throat wider than its inlet, and for
those no mesh can hold: a length beyond `f64`, or more vertices or faces than a
`u32` can index.

### Serpentine Channel

```rust,ignore
use gaia::SerpentineMeshBuilder;
use gaia::domain::core::constants::length_mm;

let mesh = SerpentineMeshBuilder::from_quantities(
    length_mm(1.0),   // diameter
    length_mm(5.0),   // amplitude
    length_mm(10.0),  // wavelength
)
.with_periods(2)
.with_resolution(12, 4)
.build_surface()
.expect("serpentine channel");
```

![Serpentine channel](figures/models/channel/serpentine-channel.svg)

### Venturi Channel

The Venturi builder also accepts typed `Length` quantities.

```rust,ignore
use gaia::VenturiMeshBuilder;
use gaia::domain::core::constants::length_mm;

let mesh = VenturiMeshBuilder::from_quantities(
    length_mm(10.0),   // d_inlet
    length_mm(4.0),    // d_throat
    length_mm(20.0),   // l_inlet
    length_mm(40.0),   // l_convergent
    length_mm(10.0),   // l_throat
    length_mm(60.0),   // l_divergent
    length_mm(20.0),   // l_outlet
)
.build_surface()
.expect("venturi channel");
```

![Venturi channel](figures/models/channel/venturi-channel.svg)

### Branching Networks

| Model | Preview |
|-------|---------|
| Bifurcation  | ![Bifurcation](figures/models/channel/branching-bifurcation.svg)   |
| Trifurcation | ![Trifurcation](figures/models/channel/branching-trifurcation.svg) |

### Profile Sweep / Substrate

| Model   | Preview |
|---------|---------|
| Profile sweep | ![Profile sweep](figures/models/channel/profile-sweep.svg) |
| Substrate     | ![Substrate](figures/models/channel/substrate.svg)         |

---

## Topology and Volume Meshes

### Structured Grids

```rust,ignore
use gaia::domain::grid::StructuredGrid;

let tet_grid = StructuredGrid::tetrahedral(2, 2, 2).build();
let hex_grid = StructuredGrid::hexahedral(2, 2, 2).build();
```

| Model       | Preview |
|-------------|---------|
| Tetrahedral | ![Tetrahedral grid](figures/models/topology/structured-tetrahedral-grid.svg) |
| Hexahedral  | ![Hexahedral grid](figures/models/topology/structured-hexahedral-grid.svg)   |

### Hex → Tet Conversion

![Hex to tet](figures/models/topology/hex-to-tet.svg)

### P2 Surface Refinement

1:4 midpoint refinement of each surface triangle.

![P2 surface refinement](figures/models/topology/p2-refinement.svg)

### SDF Tetrahedral Volume

Generate a body-fitted tetrahedral volume from a signed distance function:

```rust,ignore
use gaia::application::delaunay::dim3::SphereSdf;

let volume = SphereSdf { radius: 1.0, cell_size: 0.8 }
    .build()
    .expect("SDF volume");
```

![SDF tetrahedral volume](figures/models/topology/sdf-tetrahedral-volume.svg)

---

## CSG Boolean Operations

Gaia supports robust closed-mesh Booleans via `csg_boolean`:

```rust,ignore
use gaia::application::csg::{csg_boolean, BooleanOp};
use gaia::{Cube, UvSphere, primitives::PrimitiveMesh};
use gaia::domain::core::scalar::Point3r;

let cube = Cube::centred(2.0).build().expect("cube");
let sphere = UvSphere {
    radius: 1.2,
    center: Point3r::origin(),
    segments: 16,
    stacks: 8,
}
.build()
.expect("sphere");

// cube ∩ sphere
let intersection = csg_boolean(BooleanOp::Intersection, &cube, &sphere)
    .expect("intersection");
assert!(intersection.is_watertight());

// cube ∪ sphere
let union = csg_boolean(BooleanOp::Union, &cube, &sphere).expect("union");

// cube \ sphere
let difference = csg_boolean(BooleanOp::Difference, &cube, &sphere)
    .expect("difference");
```

Operands may be in different units. The result is in the unit of the first one;
the others are used as converted copies, and operands in the same unit are not
copied.

For more than two operands use `csg_boolean_nary`:

```rust,ignore
use gaia::application::csg::csg_boolean_nary;

let result = csg_boolean_nary(BooleanOp::Union, &[mesh_a, mesh_b, mesh_c])
    .expect("n-ary union");
```

![CSG n-ary identity](figures/models/topology/csg-nary-identity.svg)

---

## Mesh Quality Metrics

### Mean Curvature (Generic — f32 and f64)

`vertex_mean_curvature` is generic over `T: Scalar` and works without silent
precision widening on both `IndexedMesh` (f64) and `IndexedMesh<f32>`:

```rust,ignore
use gaia::application::quality::vertex_mean_curvature;

let curvatures: Vec<f64> = vertex_mean_curvature(&mesh);
println!("Max curvature: {:.4}",
         curvatures.iter().cloned().fold(f64::NAN, f64::max));
```

### Quality Histograms (Generic — f32 and f64)

`HistogramT<T>` computes fixed-width histograms in the input scalar precision
with no widening to `f64`:

```rust,ignore
use gaia::application::quality::histograms::HistogramT;

// f32 mesh — histogram bins stay in f32
let curvatures_f32: Vec<f32> = vertex_mean_curvature(&mesh_f32);
if let Some(hist) = HistogramT::compute(&curvatures_f32, 10) {
    println!("Bin 0 [{:.3}, {:.3}]: {} faces",
             hist.edges[0], hist.edges[1], hist.bins[0]);
    println!("min={:.4} max={:.4}", hist.min, hist.max);
}
```

### Tetrahedral Quality — Aequitas-Typed Criteria

```rust,ignore
use gaia::application::quality::{TetrahedralQualityCriteria, tetrahedral_quality_report};
use aequitas::systems::si::quantities::{Angle, Dimensionless, Volume};
use aequitas::systems::si::units::{CubicMillimeter, Degree};

// try_new_typed: compile-time dimension safety
let criteria = TetrahedralQualityCriteria::<f64>::try_new_typed(
    Dimensionless::from_base(2.0),   // max radius-edge ratio
    Angle::from_unit::<Degree>(23.0), // min dihedral angle
    Dimensionless::from_base(0.3),   // min normalized volume
    Some(Volume::from_unit::<CubicMillimeter>(0.01)), // max volume, or None
)
.expect("valid criteria");

if let Some(acceptance) = criteria.assess(&volume_mesh) {
    println!("Accepted:  {}", acceptance.accepted_cell_count);
    println!("Slivers:   {}", acceptance.sliver_count);
    println!("Passed:    {}", acceptance.passed());
}

if let Some(report) = tetrahedral_quality_report(&volume_mesh) {
    if let Some(vol) = &report.volume {
        // Volumes, not numbers in the unit of the mesh.
        println!("Volume min/mean/max: {:.4}/{:.4}/{:.4} mm³",
                 vol.min.in_unit::<CubicMillimeter>(),
                 vol.mean.in_unit::<CubicMillimeter>(),
                 vol.max.in_unit::<CubicMillimeter>());
    }
}
```

### Boundary Facet Quality

```rust,ignore
use gaia::application::quality::BoundaryFacetQualityCriteria;
use aequitas::systems::si::quantities::{Angle, Dimensionless, Length};
use aequitas::systems::si::units::{Degree, Millimeter};

let facet_criteria = BoundaryFacetQualityCriteria::<f64>::try_new(
    Angle::from_unit::<Degree>(30.0),   // min angle
    Dimensionless::from_base(0.5),      // min edge-length ratio
    Some(Length::from_unit::<Millimeter>(2.0)), // max edge length
)
.expect("valid facet criteria");
```

The limits on size are a `Length` and a `Volume`, so they hold for a mesh in any
unit. To measure bare points, tell `boundary_facet_quality` and
`tetrahedron_quality` the unit they are in.

---

## Watertightness Validation

```rust,ignore
use gaia::application::watertight::check::check_watertight;

let report = check_watertight(&mesh);
if report.is_watertight {
    println!("✓ Watertight (χ = {:?})", report.euler_characteristic);
} else {
    eprintln!("✗ Open mesh");
    eprintln!("  boundary edges:     {}", report.boundary_edge_count);
    eprintln!("  non-manifold edges: {}", report.non_manifold_edge_count);
    eprintln!("  consistent orient.: {}", report.orientation_consistent);
}
```

---

## Export Formats

STL, OBJ and PLY export is generic over `T: Scalar` — `IndexedMesh<f32>` and
`IndexedMesh<f64>` can both be exported without conversion. Coordinates are
written in `f64` (ASCII formats) or `f32` (binary STL and GLB, per
specification).

A file has the size of the mesh as far as its format can state it:

| Format | Unit of its coordinates | Coordinates written |
|--------|-------------------------|---------------------|
| glTF/GLB, OpenFOAM | metre, by definition | converted to metres: 10 mm is 0.01 |
| 3MF, DXF | stated in the file | as stored, with the unit of the mesh |
| STL, OBJ, PLY, VTK | not stated anywhere | as stored |

For the last row, call `convert_to_length_unit` before writing if the reader
expects another unit than the mesh is in.

```rust,ignore
use std::fs::File;
use gaia::infrastructure::io::{
    stl::write_binary_stl,
    obj::write_obj,
    ply::write_ply,
    gltf_export::write_glb,
    vtk::write_vtk_indexed,
    three_mf::write_3mf,
};

// f64 mesh — Binary STL
write_binary_stl(&mut File::create("mesh.stl").unwrap(), &mesh_f64).expect("STL");

// f32 mesh — same API, no conversion needed
write_binary_stl(&mut File::create("mesh_f32.stl").unwrap(), &mesh_f32).expect("STL f32");

// OBJ
write_obj(&mut File::create("mesh.obj").unwrap(), &mesh).expect("OBJ");

// PLY
write_ply(&mut File::create("mesh.ply").unwrap(), &mesh).expect("PLY");

// glTF binary (.glb) — web-ready
write_glb(&mut File::create("mesh.glb").unwrap(), &mesh).expect("GLB");
```

---

## Reading Files

STL, OBJ and PLY files are read with `read_stl`, `read_obj` and `read_ply`, which
take them to be in millimetres. `read_obj_in` and `read_ply_in` take the unit of
the file:

```rust,ignore
use aequitas::systems::si::units::Meter;
use gaia::LengthUnit;
use gaia::infrastructure::io::ply::read_ply_in;

let file = File::open("channel.ply").unwrap();
let mesh = read_ply_in(file, LengthUnit::of::<Meter>()).expect("PLY");
```

OBJ and PLY number their vertices, and the mesh has the same ones in the same
order: none is merged with another or left out. Files that repeat a vertex for
every face, or along creases, therefore hold faces that share no edges. Join them
before a Boolean or a check for watertightness:

```rust,ignore
use gaia::application::csg::reconstruct::reconstruct_mesh;

// Within 1e-4 mm, or 1% of the shortest edge if that is less.
let joined = reconstruct_mesh(mesh.faces.as_slice(), &mesh.vertices);
```

STL has no numbers for its vertices, so `read_stl` joins those within 1e-4 mm.
For a file in another unit, give `read_binary_stl` or `read_ascii_stl` a
`VertexPool` that is in it.

---

## Visual Inspection

### Gaia Book Gallery

The gallery generator produces SVG panels for every canonical mesh and a
[full model catalog](model_catalog.md):

```bash
cargo run --bin book_mesh_gallery -- docs/book
```

Each SVG is a 280×240 orthographic projection with a wireframe overlay.
Open any panel in a browser or the Metis web viewer for visual QA.

### With Metis

Load the generated SVGs or exported GLB/OBJ files directly in the Metis web
viewer to inspect geometry interactively.

### With RITK

For raster-based triage (intensity windows, spatial analysis), export to STL
and load via the RITK IO pipeline:

```rust,ignore
// In a RITK-enabled context:
use ritk_io::mesh::load_stl;
let surface = load_stl("mesh.stl").expect("load");
```

---

## Precision Contract

Quality-metric functions are generic over `T: Scalar`; call them on
`IndexedMesh<f32>` or `IndexedMesh<f64>` without precision widening:

```rust,ignore
// f32 mesh — curvature stays in f32 throughout
let mesh_f32: IndexedMesh<f32> = Cube::centred(2.0_f32).build().expect("cube");
let curvatures_f32: Vec<f32> = vertex_mean_curvature(&mesh_f32);
```

See the [mesh-generation contract](mesh_generation_contract.md) for the full
precision policy.
