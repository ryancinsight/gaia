# ADR 0012: Give mesh coordinates a dimension and keep the mesh's unit

- Status: Accepted
- Date: 2026-12-27
- Change class: [arch]
- Drivers: [#278](https://github.com/ryancinsight/gaia/issues/278),
  [#362](https://github.com/ryancinsight/gaia/issues/362),
  [#428](https://github.com/ryancinsight/gaia/issues/428)

## Context

Gaia passes lengths, areas, volumes and tolerances as bare numbers. A cross
product has been compared with a length (#267), a length to the fourth power
with a squared length (#283), and a coordinate has been declared to be metres
(#281, #428). Each compiled.

Since #424 a mesh states its unit of length at run time as a `LengthUnit`.
Primitives count millimetres, channel builders metres, and 3MF and DXF files
name their unit themselves.

An Aequitas `Quantity` stores SI base units. Millimetre coordinates are often
exact in binary; the same coordinates in metres are rounded. Exact predicates
and Booleans depend on coordinates that agree to the bit.

## Decision

- A mesh coordinate is `leto::geometry::Point3<T, Local<Length>>`. `Local<D>` is
  the Aequitas dimension marker for `D` counted in a unit that is stated beside
  the number ([aequitas#308](https://github.com/ryancinsight/aequitas/pull/308)).
  It follows the dimensional algebra: a product of two local lengths is a local
  area, and a ratio of two is dimensionless.
- The stored number stays in the unit of the mesh. No coordinate is converted to
  metres on entry.
- `LengthUnit` is the only conversion between a number of the mesh and an SI
  quantity. It holds the scales of a length, an area and a volume as Aequitas
  rounds them, so a measurement is converted in one multiplication. It is
  Aequitas' `LocalUnit<Length>` with the default of a millimetre.
- Leto returns quantities from `norm`, `dot`, `cross` and `distance` of every
  vector with a dimension, local ones included. Untyped vectors are unchanged.
- `IndexedMesh::area` returns `Area<T>` and `IndexedMesh::volume` returns
  `Volume<T>`. Both are added and converted in `f64` and rounded to `T` once.
- A tolerance is one of three things: a bare number that is relative by
  construction, a `Length` that `LengthUnit` converts once, or a local length
  computed from the size of the mesh. Kernels hold no other absolute numbers.
- A public angle is an Aequitas `Angle`.
- These stay untyped: the sign predicates, component arithmetic inside hot
  loops, ratios, normals and winding numbers, NURBS parameters, screen space,
  parsers, and topology.

## Delivery

Typed accessors are added beside the raw ones, modules move one at a time with
unchanged results, and one breaking release removes the raw accessors. A change
of behaviour, such as the repair of #283, is a pull request of its own.

| Stage | Contents | State |
| --- | --- | --- |
| 1 | `area`, `volume`, `LengthUnit::area`, and `welding_within` for meshes, pools and builders | Done with this ADR |
| 2 | Public angles as `Angle` | Done by #434 |
| 3 | Aequitas: `Local<D>` and `LocalUnit` | Released in aequitas 0.14.2 |
| 4 | Leto: metric operations of vectors with a dimension | leto 0.57.0 |
| 5 | Vertex pool, measurement, normals and writers with local coordinates | Done |
| 6 | Quality, watertightness and hierarchy | Planned |
| 7 | Booleans, in three parts | Planned |
| 8 | Repair of #283 | Planned |
| 9 | SDF mesher, NURBS, welding and camera distances | Planned |
| 10 | Breaking release without the raw accessors | Planned |

Stage 5 stores local coordinates. `VertexPool::position` and `positions`, the raw
accessors that stay until stage 10, return the untyped point by value: a borrowed
one cannot be made from a typed position without `unsafe`. `mesh_position` and
`mesh_positions` return the stored type. Insertion still takes an untyped point.

Two things of stage 1 are not final:

- `DEFAULT_MESH_CELL_SIZE` is a number of millimetres and is not deprecated yet,
  because the reconstruction of Boolean results reads it. Stage 7 moves that to
  `DEFAULT_WELD_DISTANCE`.
- `WatertightReport::signed_volume` counts the cube of the unit of the pool. The
  report can be built by callers, so a field with a `Volume` waits for stage 10.

## Alternatives rejected

- **`Point3<T, Length>` in metres.** On boxes with edges on a quarter-millimetre
  grid up to 10 mm, Booleans gave a wrong volume or an error in 61 of 5,797
  cases, against 2 in millimetres. It would also change almost every stored bit.
- **`Point3<T, Length>` that holds the mesh's number.** That is the defect of
  #428 applied to every coordinate: the type says metres and the value is not.
- **The unit as a type parameter.** 388 of 583 functions on meshes, pools and
  points are compiled once for `f64`. They would become generic and be compiled
  per unit in each consumer. The unit of a file is known only at run time.
- **Typed public boundaries over raw kernels, and nothing more.** This is
  stage 1. It cannot catch a comparison of mixed powers, because those are
  inside kernels.
- **Point, vector and quantity types owned by Gaia.** They would duplicate the
  arithmetic of Leto and Aequitas.

## Consequences

- With stage 1, a bare number as the distance of `welding_within` does not
  compile, and the results of `area` and `volume` do not depend on the unit of
  the mesh.
- With the later stages, comparing an area with a length and using a mesh
  coordinate as a metre no longer compile.
- The types do not know which mesh a local quantity came from. Combining meshes
  in different units stays a run-time conversion.
- The types do not detect a lost sign (#265), a wrong definition (#266) or a
  poorly chosen origin (#272). `into_base` and `from_base` still bypass them.
- In a prototype of local coordinates in the pool, measurement, normals and
  Boolean clipping, results were bit-identical and the kernels took between 2.6%
  fewer and 0.004% more instructions.
- Stage 5 needs aequitas 0.14.2 and leto 0.57.0.
- The breaking release changes `VertexPool::position`, the dimensions of
  primitives and the channel builders for consumers. `Aabb`, `Ray` and
  `Polyline` take a dimension parameter that defaults to dimensionless.

## Verification

Of stage 1, in `tests/si_measures.rs`:

- The same box, sphere and channel in millimetres, metres, inches and feet give
  the closed-form `Area` and `Volume`.
- An `f32` mesh whose exact area or volume needs 25 bits gives the nearest `f32`
  to the SI value, which rounding before the conversion misses.
- `surface_area`, `signed_volume` and the weld grids keep the bits they had
  before the change.

Of every later stage:

- Compile-fail tests, one per defect class it covers: area against length,
  length to the fourth against length squared, a squared length against one, a
  mesh length as a `Length`, a mesh point as a point in metres, a `Length` as a
  mesh coordinate.
- Digests of positions, faces and volumes of the Boolean and primitive suites
  equal those of the previous commit, unless the stage states a change of
  behaviour.
- Instruction counts of the vertex pool, area, volume, normal and Boolean
  kernels stay within 0.5% of the previous commit.

Overturning evidence: a kernel whose generated code is measurably slower with
the marker, or a Leto geometry whose unit is carried by the frame parameter.
