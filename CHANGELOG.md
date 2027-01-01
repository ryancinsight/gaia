# Changelog

## Gaia Mesh 0.20.2 (proposed)

### Changed

- [patch] #518 select Mnemosyne Memory 0.17.1 in the STL inspector and
  book gallery. Remove redundant dev requirements for Mnemosyne and Moirai.

## Gaia Mesh 0.20.1 (proposed)

### Changed

- [patch] Defer the structured tetrahedral grid weld table allocation
  until the first coordinate lookup (#514).

## Gaia Mesh 0.20.0 and Gaia Render WGPU 0.5.0 (proposed)

### Added

- [minor] `TetrahedralMeshBuilder::vertex_unique` assigns one identifier per
  indexed input node. Existing vertex methods retain welded insertion (#273).

### Fixed

- [patch] Preserve fine tetrahedral lattice nodes and derive x-fast indices
  directly. Avoid staging one identifier per node.

### Changed

- [minor] Render WGPU now uses the same Gaia Mesh 0.20 types. Consumers
  passing meshes to the renderer should update both dependencies together.

## Gaia Mesh 0.19.1 (proposed)

### Fixed

- [patch] Follow shared Rust modules from the Cargo example targets while rejecting orphaned files and missing targets (#511).

- [patch] Include the two polar caps in the sphere–cylinder overlap (#510). Both through-bore examples now check the volume against the input tessellation error, check topology and face normals, and fail before writing an invalid result.

## Gaia Mesh 0.19.0 and Gaia Render WGPU 0.4.0 (proposed)

### Added

- [minor] `stl::write_binary_file(&mesh, path)` writes and flushes a binary STL file. All 65 binary STL examples use it (#505).

### Fixed

- [patch] OpenFOAM propagates the final write error for each polyMesh file (#506). Export tests use private directories (#507).

### Breaking

- The renderer accepts the 0.19 mesh types. Applications passing Gaia types to the renderer must upgrade `gaia-mesh` to 0.19 and `gaia-render-wgpu` to 0.4 together. The borrowed STL encoders retain their signatures and leave flushing to the stream owner.

## Gaia Mesh 0.18.1 (proposed)

### Fixed

- [patch] Average and angle-weighted normals retain their direction when a weight product or total length is outside scalar range. Nonfinite reduction inputs return `None`. Indexed meshes now normalize finite incident sums even when their length overflows (#501).

## Gaia Mesh 0.18.0 and Gaia Render WGPU 0.3.0 (proposed)

### Added

- Evaluate weighted normals on borrowed meshes with `IndexedMesh::vertex_normals`, check UV connectivity with `UvAtlasLayout::validate_for` and stream optional normal overrides through `ObjExport`.

### Fixed

- Both OBJ writers reject invalid references before output and use dense indices directly.

### Breaking

- Renderer consumers passing mesh types across crate boundaries must update to gaia-render-wgpu 0.3 and gaia-mesh 0.18 together. Mesh types from 0.17 have a distinct crate identity.

## Gaia Mesh 0.17.3 (proposed)

### Fixed

- [patch] Honor translated origins with default spacing (#286). Classify tetrahedral grid ports from the generated planes and remove the face-sized update buffer (#492). Reject grids exceeding the vertex or face identifier range before reserving storage (#493).

## Gaia Mesh 0.17.1 (proposed)

- [minor] Add geometry and spatial SSOT primitives migrated from `theia`:
  - `MarchingTetrahedra` and `extract_marching_tets_cell` (`domain::geometry::isosurface`) for incremental edge-welded, exact-linear-gradient-oriented 6-tetrahedra Kuhn isosurface extraction supporting both `Interior::Below` (SDF/TSDF) and `Interior::Above`.
  - `UvAtlasConfig`, `UvAtlasLayout`, and `parameterize_mesh_uv` (`domain::mesh::indexed::uv`) for deterministic planar-chart UV atlas parameterization, plus `write_obj_with_uv` (`infrastructure::io::obj`).
  - `convex_hull_2d` (`domain::geometry::hull`) using Andrew's monotone-chain algorithm with IEEE 754 total-order sorting and non-finite filtering.
  - Generic balanced `KdTree` and `SpatialPoint` (`infrastructure::spatial::kdtree`) supporting arbitrary dimensions `D` and `Scalar` types with exact radius search.

## Gaia Mesh 0.17.0 (proposed)

- [patch] Store four internal jagged tables contiguously, with no API or result change: the Boolean near-face flags and prepared classification faces become one buffer with per-mesh offsets or slices, Taubin weights become one row per factor, and the truncated icosahedron keeps its 3-regular adjacency and pentagon/hexagon corners inline.
- [patch] Depend on `moirai-parallel` 0.12 instead of the `moirai-runtime` facade. Gaia only uses its data-parallel slice API, and the facade also pulled QUIC, rustls and async I/O. The bench allocator Mnemosyne follows Moirai's 0.11 line, so the lock carries one Mnemosyne. That takes duplicated crates in the lock from 14 to 5.
- [patch] Clear Atlas debt-ratchet rows with no API change: error tests check the `InvalidParam` message or panic text instead of only `is_err()`, the regression script and welding tests drop production-scanned `unwrap()`s (the welding test sidecar is now `tests_snap.rs`), tracked `aequitas#212` notes are no longer `TODO` markers, the deprecated `Real` re-export uses `#[expect]`, both library roots deny `missing_docs`, and five private helpers lose their type-suffixed names.
- [breaking] 2D contours now carry Aequitas positions. Use `p.map(|x| x.in_unit::<Millimeter>())` for a mesh overlay or `p.map(IndexPosition::into_base)` for pixel counts. Pass a `Length` or `IndexOffset` respectively to `simplify_polyline`. Its distance is to the finite segment, including when the path doubles back. The scalar threshold and 3D mesh API are unchanged.

## Release validation

### Fixed

- [patch] Check Cartesian and Mesh against the dependencies shipped in each baseline archive. Keep a separate build with fresh dependencies.

## Gaia Cartesian 0.7.1 and Gaia Mesh 0.16.2 — 2026-12-29

### Fixed

- [patch] Preserve the public scalar bounds when converting SI spacing and
  angular tolerances. Apply each unit scale once through the scalar's own
  provider. Round surface area and signed volume once after SI conversion.
  [RITK #1920](https://github.com/ryancinsight/ritk/issues/1920) records the
  failure on older clients with Aequitas 0.14.4.

## [Unreleased]

### Fixed

- `BranchingMeshBuilder` ends the parent tube at the junction. It ran on
  1.5 parent radii past it, and its rim stuck out between the daughters as a
  dead-end stub; the daughters already reach back into the parent for the union
  (#455).
- `SweepMesher` stretches the ring at a bend of the path into the miter of its two
  segments, by `1 / cos(half the bend)` along the turn, so the channel keeps its
  width. The ring was the unscaled profile, so the walls pinched in at every bend:
  a channel at a right angle was 0.71 of its width there (#453).
- `SerpentineMeshBuilder` puts each ring across the path instead of in a plane of
  constant z, so the channel keeps its diameter where the path climbs. It was
  `diameter / sqrt(1 + slope²)` across there, 46 % narrow at the steepest point of
  a 2 mm channel with a 5 mm amplitude and 20 mm wavelength. Wall normals point
  away from the path. The inlet and outlet still lie on z = 0 and z = length, as
  the cut of the tube by those planes (#451).
- `VenturiMeshBuilder` puts rings at the ends of the inlet, throat and divergent
  cone as well as at its even steps, so a throat shorter than the ring spacing keeps
  its diameter and the cone angles are those asked for. Wall normals on the cones
  tilt with the wall instead of pointing straight out from the axis (#449).
- `BowyerWatson3D` keeps the convex hull of its points. Tetrahedra with a corner of
  the enclosing tetrahedron are dropped at the end, and with those corners 5 box
  sizes away, flat tetrahedra on the hull went with them: 1000 uniform points lost
  1% of their hull as notches in the boundary. The corners are now 10 000 box sizes
  away; the predicates are exact, so this costs no accuracy.
  See [#446](https://github.com/ryancinsight/gaia/issues/446).
- `HexToTetConverter` keeps the given triangles of a cell whose side diagonals meet
  at no corner three at a time. Such a cell was split by a pattern that cut some
  sides along the other diagonal, leaving a crack against its neighbour. It is now
  split into twelve tetrahedra from a vertex added at its centroid.
  See [#447](https://github.com/ryancinsight/gaia/issues/447).
- `SpatialHashGrid::query_radius`, `query_radius_to` and `query_nearest` find every
  point within the radius. They searched the 27 cells around the query only, so a
  radius larger than the cell size missed points further away. They now visit the
  cells the radius covers, at most 8 for a radius under half a cell, and the
  occupied cells when that is fewer.
- `CapsuleSdf` with coincident ends is a sphere. It divided zero by zero and gave
  NaN at every point.
- NURBS curves and surfaces with a knot vector that is not clamped are evaluated on
  `[ξₚ, ξₙ₊₁]`, where they are defined. `domain()` returned the whole knot range, and
  evaluating at its ends panicked on an index underflow or looped forever, so
  `sample_uniform`, `aabb` and tessellation of such a curve never returned.
  `KnotVector::active_domain` and `find_active_span` give that range and its spans.
- A curve or surface with no more control points than its degree is an error,
  `TooFewControlPoints`, from `new` and `clamped`. `BSplineSurface::clamped`
  panicked, and `new` built a spline whose evaluation panicked. The new error
  variants change the public enums `CurveError` and `SurfaceError`.
- The vertex normals of Gyroid and Split P meshes point along the gradient of their
  field. The Gyroid's y and z derivatives had an extra term each, and the last term
  of each Split P derivative had the wrong sign. On the surface, Gyroid normals were
  off by 19° at the median and up to 41°, Split P normals by 52° at the median and
  some pointed the opposite way.
  A test now compares every TPMS gradient with central differences of its field.
- `HexToTetConverter` gives a conforming mesh: neighbouring tetrahedra share whole
  faces. Each cell was split into five tetrahedra along diagonals of its own choice,
  which cut every side it shares with a neighbour along the other diagonal, so a
  2 × 2 × 2 grid had 80 boundary triangles instead of 48. A cell is now split into
  six tetrahedra that keep the triangles its sides are given in, from a corner
  through which the diagonals of its three sides pass. Cells with no such corner
  are split as before.

## [0.14.1] - 2026-12-27

`gaia-mesh` 0.14.1. Boolean results change where 0.14.0 gave wrong ones, and the
faces of shared planes are cut differently. No API changes.

### Changed

- The faces of a Boolean in a plane that operands share are new triangles between
  the outlines. Corners inside a flat part, such as the centre of a cap, are gone,
  and the number of faces and vertices differs from before.

### Fixed

- Booleans give the right volume where faces should be coplanar and are so only up
  to the rounding of their corners. Two boxes multiplied by 0.1 could lose 11% of
  their union, watertight, and of two boxes with a common face, turned by any angle,
  43% of the unions were wrong or failed. The first stage that compares two faces
  took the exact sign of a rounding error for a gap or a crossing. Whether two faces
  lie in one plane is now decided there, once, and for all later stages: they do if
  moving the corners by 64 units of rounding of the largest coordinate, 14 fm at
  1 m, can make it so. Where that holds for some faces of two planes and not for
  others, all of them get one answer, and a chain of such planes is one plane. The
  decision is the same in every unit of length, and flat operands follow the same
  bound. Corners closer than the weld distance are still welded.
  See [#425](https://github.com/ryancinsight/gaia/issues/425).
- Two planes further apart than that, but closer than the weld distance, no longer
  lose or double the piece between them: 1% of the Booleans of boxes with a gap of
  1e-13 to 1e-8 of their size were wrong. A piece is inside or outside by a point of
  the face it was cut from, and not by its welded corners, which may lie on the other
  plane. A face and its reverse cancel.
- Layers thicker than the weld distance, 1e-4 in units of operands with a diagonal of
  0.5 to 10, keep their volume. Corners that were kept apart at first were joined
  later: within twice that distance, within 1e-4 of the mean edge length, or for being
  within a milliradian of an edge. The tool of 2⁻¹³ in the issue keeps what it has in
  common with the block and what sticks out of it. Thinner layers are still lost.
  See [#407](https://github.com/ryancinsight/gaia/issues/407).
- A Boolean never returns a mesh that is open or has no volume. It was checked before
  the last steps that move vertices, and is now checked after them.
- An operand counts as lying inside another only if no two of their faces cut or
  overlap, and one point on each of its shells then decides. That was decided before
  the faces were compared, by the bounding boxes and the centre of the inner one: the
  intersection of a sphere with a cube whose corners stick out of it was the whole
  cube, and the difference an error.
  See [#292](https://github.com/ryancinsight/gaia/issues/292) and
  [#405](https://github.com/ryancinsight/gaia/issues/405).
- A Boolean keeps every piece of its result. Pieces with fewer than 4 faces, or a
  twentieth of those of the largest, were dropped without a word, so a cube next to a
  sphere of 960 faces disappeared, a sphere cut out of a cube gave the sphere, and a
  plate without its middle lost its ends. Only a piece that moving its boundary by the
  rounding of the operands can make empty is removed now, with a warning. Faceted
  solids can leave real slivers, so some results have more shells than before.
  `retain_largest_component` still goes by the number of faces, and its documentation
  says so. See [#296](https://github.com/ryancinsight/gaia/issues/296) and
  [#404](https://github.com/ryancinsight/gaia/issues/404).
- A Boolean of solids without any volume in it is an `EmptyBooleanResult`, also where
  the operands have faces in common. It was `NotWatertight` with a count of 0, or a
  mesh without faces for flat operands. That is left for a result that is not known to
  be empty: surfaces cross, but the part between them is thinner than the weld
  distance and was lost.
  See [#408](https://github.com/ryancinsight/gaia/issues/408).
- The faces that operands have in one plane are resolved by one triangulation of
  their outlines, and a piece belongs to the result if the Boolean fills one side of
  it and not the other. Pieces of a shared plane inside a third operand are gone:
  the union of three overlapping boxes was wrong in two cases of three at any scale.
  Triangles may leave a concave region between corners inside it, and overlapping
  disks no longer lose up to 45% of their union. The pieces meet along whole edges,
  so flush parts need no repair: subtracting a flush cylinder of 256 sides from a
  cube takes 7 ms instead of 85 ms.
  See [#303](https://github.com/ryancinsight/gaia/issues/303) and
  [#420](https://github.com/ryancinsight/gaia/issues/420).
- Solids that touch along an edge keep their volume in a union, which gives each its
  own copy of that edge. The repair took two of the four faces off it and closed the
  hole across a corner, so two unit cubes had a volume of 1.916667.
  See [#406](https://github.com/ryancinsight/gaia/issues/406).
- A solid may be cut along its own edges. An edge in the plane of a face was no
  intersection, so an octahedron cut by a cube through its corners came back whole
  and their intersection had no volume.
- A cut that ends inside a face is always an edge of the pieces. Its line was left
  out of the triangulation of the face, and a piece across it was kept or dropped as
  a whole: 4% of the unions of two boxes at arbitrary angles were wrong.

## [0.14.0] - 2026-12-27

`gaia-mesh` 0.14.0 and `gaia-cartesian` 0.6.1. The second only adds
`AffineGridFrame` and `GridFrame`.

### Breaking

- [major] A GLB file of a mesh in millimetres is 1000 times smaller. glTF defines
  every distance as metres, and `write_glb` now converts to them from the unit
  of the mesh; a cube of 10 mm used to open as one of 10 m. Remove any scale of
  0.001 applied to these files. A mesh in metres that no gaia builder made has
  to say so with `declare_length_unit`, or it comes out 1000 times too small.
  See [#281](https://github.com/ryancinsight/gaia/issues/281).
- [major] `write_openfoam_polymesh` converts `points` to metres in the same way.
  Leave out the `transformPoints` that did it.
- [major] `SweepMesher` puts a `ChannelProfile` into the pool in the unit of the
  pool, millimetres by default. It used to add the profile in metres whatever
  the path was in, so a channel of 1 mm along a path in millimetres was 1 µm
  wide. For a path in metres, call `convert_to_length_unit` on the empty pool.
- [major] The serpentine and Venturi builders return a `BuildError` for
  parameters without a geometry: a diameter, wavelength or total length that is
  not above zero, a negative amplitude or section length, a throat wider than
  its inlet, no periods, or more vertices than a mesh can index. They used to
  panic or return a mesh, with NaN vertices in some cases.
  See [#316](https://github.com/ryancinsight/gaia/issues/316).
- [major] `read_obj` and `read_ply` give the mesh the vertices of the file, in
  its order. They merged those within 1e-4 of the unit of the file, whichever it
  was: a channel of 0.1 mm written in metres came back with 24 of its 770
  vertices, and solids that touch in a point became one in any unit. `read_obj`
  also keeps vertices that no face names. A file that repeats a vertex for every
  face, or along creases, used to come back joined and is now read as faces that
  share no edges; `reconstruct_mesh(mesh.faces.as_slice(), &mesh.vertices)` joins
  them. An indexed file takes about half the time to read.
  See [#427](https://github.com/ryancinsight/gaia/issues/427).
- [major] `boundary_facet_quality` and `tetrahedron_quality` take the
  `LengthUnit` of their points, which is `mesh.length_unit()` for those of a mesh.
  `TetrahedralQualityCriteria` takes and returns `max_volume` as an aequitas
  `Volume`, and so are `TetrahedronQuality::volume` and the values of
  `TetrahedralQualityReport::volume`. These were bare numbers in the cubed unit of
  the mesh: write `Volume::from_unit::<CubicMillimeter>(v)` for a limit `v` on
  a mesh in millimetres.
  See [#428](https://github.com/ryancinsight/gaia/issues/428).
- [major] The reports on quality give angles as aequitas `Angle`s:
  `QualityReport::min_angle`, `FullQualityReport::min_angle_histogram`,
  `TetrahedronQuality::min_dihedral_angle` and
  `TetrahedralQualityReport::min_dihedral_angle`, which were in radians, and
  `CellQualityReport::non_orthogonality`, which was in degrees. Read them with
  `in_unit::<Degree>()`, or with `into_base()` in radians. Code that takes them for
  numbers does not compile, with one exception: `{:?}` of
  `CellQualityReport::non_orthogonality`, or of the whole report, still does and
  prints radians.
  See [#278](https://github.com/ryancinsight/gaia/issues/278).
- [major] The field `TessellationOptions::max_angle_deg` is `angular_tolerance`, an
  `Angle`: write `Angle::from_unit::<Degree>(d)` for a limit `d`. The angle between
  two normals or tangents is compared in radians instead of being converted to
  degrees every time. That decides otherwise only for an angle that is the limit
  to the last bit.
  See [#278](https://github.com/ryancinsight/gaia/issues/278).
- [major] `CellQualityReport` has a new field, `folded_face_count`, and is
  `#[non_exhaustive]`: code outside the crate can no longer build one or match it
  without `..`, and later fields will not break it. `high_skewness_count` counts
  faces above `HIGH_SKEWNESS`, which is 4 on the scale of OpenFOAM that skewness
  is now on; it was 0.85 on another scale.

### Changed

- Names that take or return an angle as a number are deprecated for typed ones
  with the same results. In radians: `triangle::min_angle` and `max_angle`
  (`min_interior_angle`, `max_interior_angle`), `TetrahedralQualityCriteria::try_new`
  (`try_new_typed`) and `min_dihedral_angle` (`min_dihedral_angle_quantity`),
  `DEFAULT_MIN_ANGLE` (`DEFAULT_MIN_INTERIOR_ANGLE`), `TriangleQuality::min_angle_rad`
  (`min_angle()`), `MetricTensor::anisotropic` (`anisotropic_along`),
  `normal::angle_weighted_normal` (`normal_weighted_by_angle`),
  `BranchingMeshBuilder::bifurcation` and `trifurcation` (`bifurcation_typed`,
  `trifurcation_typed`), `transform::perspective` (`perspective_projection`),
  `DEFAULT_FOV_Y` (`DEFAULT_FIELD_OF_VIEW`), and of the cameras `fov_y`, `with_fov_y`,
  `set_fov_y`, `yaw`, `pitch`, `set_angles` and `orbit` (`field_of_view`,
  `with_field_of_view`, `set_field_of_view`, `azimuth`, `elevation`,
  `set_orientation`, `orbit_by`). In degrees: `TriangleQuality::min_angle_deg`,
  `cell_quality::face_non_orthogonality` (`face_non_orthogonality_angle`) and
  `TessellationOptions::with_max_angle` (`with_angular_tolerance`).
  See [#278](https://github.com/ryancinsight/gaia/issues/278).
- The fields `Elbow::bend_angle`, `RevolutionSweep::angle`,
  `BranchingMeshBuilder::branching_angle` and `QualityThresholds::min_angle` are
  deprecated and still hold radians. `with_bend_angle`, `with_angle`,
  `with_branching_angle` and `with_min_angle` set them from an `Angle`, and methods
  with the names of the fields read them as one.
  See [#278](https://github.com/ryancinsight/gaia/issues/278).
- The error for a mesh with inward faces states its signed volume in mm³, not as
  a bare number, and the watertightness manifest of the book lists all volumes in
  mm³.
- Requires Aequitas 0.14.1, the first with a unit for the foot of 3MF and DXF.
- `domain::core::Real` is deprecated. Write `f64`.
- Indexed Booleans no longer copy out-of-band operands to normalize them.
  Positions are read through the coordinate transform as they are welded into
  the shared pool, the vertex remap is a flat table instead of a hash map, and
  a rescaled pool drops its spatial hash for the next weld to rebuild instead
  of rebuilding it at once. Results are unchanged; operand preparation for two
  80k-vertex spheres takes 59 ms instead of 77 ms and no longer holds a second
  copy of each operand. See [#402](https://github.com/ryancinsight/gaia/issues/402).
- A `Cdt` covers what the segments enclose. The notches of a non-convex outline
  are no longer meshed, refined and exported: an L-shape of area 3 came out as
  its hull of area 3.5. `Cdt::try_from_pslg_in` with `CdtDomain::ConvexHull`
  gives the former domain. Segments that enclose nothing still leave the convex
  hull. See [#310](https://github.com/ryancinsight/gaia/issues/310).
- `Cdt::constrained_edges` and `is_constrained` name edges of the mesh only. A
  segment with vertices on it is present as the edges between them, and one
  outside the domain not at all.
- Building a CDT and refining it no longer has quadratic parts. Validation
  compared all pairs of vertices and of segments, refinement searched all
  segments for every vertex, and each hole swept all triangles. Vertices go in
  in randomized rounds, so points on facing curves take expected `O(n log n)`
  as well. With 100k vertices in a square, a CDT takes 0.3 s instead of 5.5 s.
- A `RevolutionSweep` is always a closed solid. Its last profile point joins the
  first, as the caps of a partial turn already assumed, so repeating the first
  point is optional: `(0.5, 0), (1, 0), (1, 2), (0.5, 2)` is a hollow cylinder
  with its bore, which used to be missing. A straight wall of two or more points
  is closed through the axis, which makes the default a cylinder with its end
  faces. Profiles that cross themselves or enclose no area are an `InvalidParam`
  that names the points, also where the side back to the first one is at fault.

### Fixed

- `Histogram::compute` keeps the edges in order for values that are all equal,
  such as the angles of equilateral triangles. The bins were 1 wide in any unit
  and the last edge was put back to the largest value, so three values of 1 in
  four bins had the edges 1, 2, 3, 4, 1. Such bins have no width now, and the
  values are in the last one instead of the first.
- `TetrahedralQualityCriteria::assess_boundary` measures the edges of facets in
  the unit of the mesh. It took all coordinates for metres, so with a limit of
  2 mm it rejected every facet of a cube of 1 mm in millimetres and none of the
  same cube in metres.
  See [#428](https://github.com/ryancinsight/gaia/issues/428).
- The serpentine, Venturi and branching builders return a mesh with finite
  vertices or a `BuildError` for any parameters. The first two gave infinite and
  NaN vertices where a product of lengths left the range of `f64`; such channels
  are now built as long as the result can be represented, and others are the same
  to the bit. The branching builder panicked for a resolution beyond memory, and
  could for tubes above about 1e154 m or below 1e-154 m. All three check the faces
  against the `u32` index of a mesh, and not only the vertices.
  See [#426](https://github.com/ryancinsight/gaia/issues/426).
- The Venturi example states its lengths in millimetres. It passed them to a
  builder that takes metres, so its mesh was a tube of 7 m.
  See [#429](https://github.com/ryancinsight/gaia/issues/429).
- `write_3mf` states the unit of the mesh in the `unit` attribute instead of
  `millimeter` for all. A channel of 1 mm, which is built in metres, came out as
  1 µm.
- The serpentine and Venturi builders keep every vertex of their rings. The weld
  distance of 1e-4 mm was applied to their coordinates in metres as 0.1 mm: at 32
  segments a channel of 1 mm kept 16 vertices per ring and one of 0.1 mm a single
  one, so solvers now get more vertices for channels below 1.02 mm. Tubes of the
  branching builder between 1.02 and 1.8 mm could lose some as well. Where no
  vertex was lost the meshes are the same to the bit, and building one takes
  about a tenth of the time.
  See [#316](https://github.com/ryancinsight/gaia/issues/316).
- `extract_boundary_mesh` and `CsgNode::Transform` keep the vertices and the weld
  tolerance of their mesh. They welded again at 1e-4, which collapsed meshes in
  metres and those with details below that. The boundary of a mesh with 80k
  vertices takes 2.3 ms instead of 31 ms.
- The union of two boxes compares volumes within a bound that has the unit of a
  volume. The bound of 1.4e-14 was a number, and in metres it took two cubes of
  10 µm that stand apart for one box around both.
- `IndexedMesh::orient_outward` orients each shell by its own volume. It judged
  a shell by one face, the one farthest along `x`, whose normal may point to
  `−x`, and corrected all shells together if the total volume was negative. Two
  sound bodies could come back with one inside out. Cavities face into the
  cavity, bodies within cavities outward again, solids that touch along an edge
  are kept apart, and a flat sheet keeps its winding. Whether a shell is inside
  another is decided by how deep points all over it get on either side of the
  other, so bodies that rest on each other stay bodies although their
  coordinates are rounded, and so do pins of many sides in holes of few. It was
  decided by a single point at an absolute distance. `analyze_normals` shares
  the decision, so it counts exactly the faces `orient_outward` would flip; it
  called half the faces of two sound bodies inward, and every wall of a cavity.
  Repairing 100k faces takes 12 ms instead of 24 ms, 8000 separate bodies 12 ms
  instead of 160 ms, 2000 nested boxes 0.07 s instead of 1.7 s, and a 45k-face
  skin around 1000 cavities 16 ms instead of 2.9 s.
  See [#268](https://github.com/ryancinsight/gaia/issues/268) and
  [#269](https://github.com/ryancinsight/gaia/issues/269).
- Searching a bounding volume hierarchy over primitives of very many sizes, such
  as 3000 boxes each 10% larger than the last, no longer panics. The tree could
  get deeper than the stack that walks it.
- `signed_volume` and `measure::total_signed_volume` measure from a corner of
  the mesh instead of the origin, and add in `f64`. An `f32` sphere of volume
  0.519 at (1000, 1000, 1000) had volume −416. For a surface with a boundary,
  which has no volume, the value changes to that of the cone from that corner.
  See [#272](https://github.com/ryancinsight/gaia/issues/272).
- `TetrahedralMeshBuilder` decides the orientation of a cell with the exact
  predicate. A rounded product turned some flat cells inside out and accepted
  some with exactly coplanar corners. `HexToTetConverter` winds the faces of its
  tetrahedra the same way; up to a third of its boundary faces pointed inward.
  See [#271](https://github.com/ryancinsight/gaia/issues/271).
- Whether a triangle is degenerate depends on its shape and not on the unit of
  length: its shortest altitude is at most `4 EPSILON` times its longest edge.
  Twice its area was compared with a length, so an `f32` face with edges under
  0.0034 had no normal, and a mesh of such faces kept stale vertex normals. This
  holds for `triangle_normal`, `triangle_cross`, `recompute_normals`,
  `MeshRepair::remove_degenerate_faces` and `inspect_stl`. `newell_normal`,
  `average_normal` and `angle_weighted_normal` return `None` when the sum is not
  above its rounding error. STL facets without a normal are written as `0 0 0`
  instead of `0 0 1`. When read they give their vertices none, and the next
  facet at a vertex does.
  See [#267](https://github.com/ryancinsight/gaia/issues/267).
- `inspect_stl` tells the walls of cavities from shells turned inside out, and
  exits with 1 for the latter.
- Every segment of a valid PSLG is in the CDT. Flips could lose the edges still
  to be crossed, a Steiner point put on the segment made it impossible to
  recover, and a vertex lying on a segment left it out, which let the hole fill
  delete the whole domain. All of these reported success. A segment now becomes
  a chain of constrained edges between the vertices on it, no vertex is added,
  and the mesh is constrained Delaunay after every segment.
  See [#301](https://github.com/ryancinsight/gaia/issues/301),
  [#305](https://github.com/ryancinsight/gaia/issues/305),
  [#329](https://github.com/ryancinsight/gaia/issues/329) and
  [#333](https://github.com/ryancinsight/gaia/issues/333).
- `RuppertRefiner` keeps the segments it refines and leaves no triangle above
  the bound. New vertices erased the constraint of the edges around them, so
  later flips removed input segments, and a triangle whose circumcenter was
  rejected was forgotten. Refinement ends for any input angle; triangles across
  an angle below 60° stay, as in Shewchuk's Triangle.
  See [#320](https://github.com/ryancinsight/gaia/issues/320) and
  [#324](https://github.com/ryancinsight/gaia/issues/324).
- `off_center` is Üngör's off-center, at `l(β + √(β² − ¼))` from the shortest
  edge instead of `β·l`, which replaced circumcenters that were near enough.
  See [#325](https://github.com/ryancinsight/gaia/issues/325).
- Refinement does not depend on the unit of length. Encroachment is decided
  exactly, and a triangle is degenerate relative to its own size. Below 2e-7 no
  segment was ever encroached and every triangle counted as bad.
  See [#308](https://github.com/ryancinsight/gaia/issues/308).
- `DelaunayTriangulation` covers the convex hull. Flat hull triangles were
  missing if their circumcircle reached the super triangle, and
  `convex_hull_vertices` named interior vertices next to them.
  See [#299](https://github.com/ryancinsight/gaia/issues/299).
- `is_k_connected` and `min_vertex_connectivity` look at all vertices of a
  refined mesh. They took the super triangle for the last three.
- `LinearSweep` tiles the caps of any simple profile. The fan from the first
  vertex covered the notches of a profile it could not see across, twice, with
  triangles that faced into the solid. A profile that crosses or touches itself
  or repeats a point is an `InvalidParam` instead of a broken mesh.
  See [#315](https://github.com/ryancinsight/gaia/issues/315).
- `RevolutionSweep` faces outward whichever way its profile runs. A clockwise
  one, such as `(0, 2), (1, 0)`, gave the solid inside out.
  See [#319](https://github.com/ryancinsight/gaia/issues/319).
- A wall of a `RevolutionSweep` that ends on the axis ends in one vertex with
  one triangle per segment. Each segment had a second one that named the vertex
  twice, so a half-disc gave a sphere with `χ = 64`. Two walls that end in the
  same point of the axis have a vertex each. Its caps tile the profile as those
  of `LinearSweep` do.
  See [#321](https://github.com/ryancinsight/gaia/issues/321).
- `HelixSweep` rounds the number of arc segments up. Less than half a segment
  became none, and every vertex NaN. A pitch at which the turns run into each
  other is an `InvalidParam` that names the smallest one.
  See [#323](https://github.com/ryancinsight/gaia/issues/323).
- `Elbow` and `RevolutionSweep` have caps at both ends or are closed rings, at
  every angle. Just below 2π some or all vertices of the end were welded to the
  start and both caps added on top. The turn is closed if all of the end is
  within the weld distance of the start. An `Elbow` with steps of half a turn or
  more is an `InvalidParam`.
  See [#340](https://github.com/ryancinsight/gaia/issues/340).
- `RoundedCube` is sound at its largest radius, where it is a sphere, a rod with
  round ends or a slab with a round rim. The straight edges without length left
  204 faces that named a vertex twice on a 2 mm cube of radius 1.
  See [#309](https://github.com/ryancinsight/gaia/issues/309).
- These builders refuse parameters that are not finite, and no longer weld
  vertices, so parts of any size keep their shape.
- `read_ply` and `read_obj` cut a face with more than three vertices into
  triangles that cover it. They used to emit a strip, which overlapped itself
  and left holes: a hexagon imported with 33% less area and every quad with one
  half doubled. A polygon that the fan from its first vertex does not cover,
  such as one with a notch, a bridged hole or straight corners, is triangulated
  by a sweep on exact predicates in `O(n log n)`. Repeated vertices and spikes
  are allowed, and take triangles without area. A face that crosses itself has
  no exact covering; it keeps its outline and vector area, at the same cost.
  See [#276](https://github.com/ryancinsight/gaia/issues/276).
- `read_obj` accepts negative indices, which count back from the face record. A
  normal index the file never declared is an error, as a position index already
  was, instead of a zero normal.
- `read_ply` follows the header. It reads `binary_little_endian` and
  `binary_big_endian` files, finds vertex properties and the face list by name
  and steps over everything else by declared type and count, so colours ahead of
  the normals are no longer read as normals and an element ahead of the faces is
  no longer read as faces. The `int64` and `uint64` columns meshio writes are
  understood as well. A header that does not describe the body (no
  `format`, an unknown line or type, no `x`, `y`, `z`, no `vertex_indices` or
  `vertex_index`) is an error.
  See [#277](https://github.com/ryancinsight/gaia/issues/277).
- `write_ply`, `write_obj` and `write_ascii_stl` write the shortest decimal that
  parses back to the same value. Seven fixed decimals lost 3% of 1.2e-6 and all
  of 4e-8. `write_ply` declares `double` properties for an `f64` mesh.
- `read_ascii_stl` rejects a facet that does not have exactly three
  `vertex x y z` records. One used to make every later facet in the file
  disappear from an `Ok` result. Text without a closing `endsolid`, which
  includes a truncated file, is an error too. Lines that begin with no STL
  keyword, such as `color`, are ignored inside facets as well as between them,
  keywords may be upper case, and `end solid` closes a solid.
  See [#279](https://github.com/ryancinsight/gaia/issues/279).
- `write_vtk_he` writes faces with more than three vertices as `VTK_POLYGON`
  cells instead of counting them in the header and leaving them out, which made
  the file unreadable. A broken half-edge loop is an error, reported before
  anything is written, instead of a cell on vertex 0.
  See [#275](https://github.com/ryancinsight/gaia/issues/275).
- `write_glb` writes `NORMAL` at unit length, and leaves it out when a vertex has
  no normal. A mesh without faces is a valid asset without a mesh, and a
  position that is not finite as `f32` is an error. The Khronos validator
  rejected the previous files.
  See [#281](https://github.com/ryancinsight/gaia/issues/281).
- `inspect_stl` loads files through the library, so a binary STL whose header
  starts with `solid` is read as binary and the counts describe the welded mesh
  Gaia works with. A file without triangles no longer passes. Orientation is
  judged by winding consistency and the signed volume of each shell instead of
  the direction to the centroid, which called a third of a sound torus inward.
  The exit code is 0 only for a mesh that `check_watertight` accepts and that
  has no degenerate face, so an inside-out or inconsistently wound mesh now
  exits with 1. See [#338](https://github.com/ryancinsight/gaia/issues/338).
- Welding a vertex more than about 9e18 weld cells from the origin no longer
  overflows the neighbour search, which panicked in builds with overflow checks.
- `TetrahedralQualityCriteria::classify` accepts a normalized volume up to
  `1 + 32 EPSILON`. The regular tetrahedron has the largest one, exactly 1, and
  a quarter of regular cells in `f64` and 40% in `f32` were `Invalid`, as theirs
  was rounded up. See [#264](https://github.com/ryancinsight/gaia/issues/264).
- `face_non_orthogonality` keeps the sign of the angle, as OpenFOAM does. A cell
  folded back over its neighbour gives up to 180° instead of 0°, and a face
  without area 90°. The outside of the owner is found from the closed surface
  around it, so concave cells whose centre is beyond their own faces are right as
  well. `CellQualityReport::folded_face_count` counts every face with both cells
  on one side, including folds too shallow for the angle to show.
  See [#265](https://github.com/ryancinsight/gaia/issues/265).
- `face_skewness` is OpenFOAM's: the distance is divided by the extent of the
  face in that direction, or a fifth of the distance between the cells, and no
  longer by the distance from the owner. `cell_centroid` is the volume centroid
  of any cell with closed faces, instead of the mean of its corners, which is off
  for all but tetrahedra and parallelepipeds. `cell_quality_report` finds each
  centroid once and is faster than before, by a quarter to a third for a few
  hundred hexahedra that list their corners and about eightfold for 135k
  tetrahedra. A single call of `cell_centroid` integrates over the faces: 0.2 µs
  for a hexahedron, where the mean of listed corners took 12 ns.
  See [#266](https://github.com/ryancinsight/gaia/issues/266).
- The documentation of `QualityThresholds::max_aspect_ratio` names its default,
  10.0, and its scale. The value is unchanged.
  See [#270](https://github.com/ryancinsight/gaia/issues/270).

### Added

- `IndexedMesh::area` and `IndexedMesh::volume` return an aequitas `Area` and
  `Volume`, the same in whichever unit the mesh is. The sum over the faces is
  taken in `f64`, converted with one multiplication and rounded to the scalar of
  the mesh once. The volume has the sign of `signed_volume`. `surface_area` and
  `signed_volume` still return numbers in the square and the cube of the unit of
  the mesh, and the same ones. `LengthUnit::area` states a number of squares.
  [ADR 0012](docs/adr/0012-mesh-coordinates-with-a-dimension.md) says what follows.
  See [#278](https://github.com/ryancinsight/gaia/issues/278).
- `VertexPool`, `IndexedMesh` and `MeshBuilder` have `welding_within(unit,
  distance)`, which takes the weld distance as a `Length`. The number that
  `with_tolerance` takes is another distance in each unit: `1e-4` is 100 nm in
  millimetres and 0.1 mm in metres. `DEFAULT_WELD_DISTANCE` is the 100 nm of a
  new mesh. A distance that is not finite and positive panics.
  See [#278](https://github.com/ryancinsight/gaia/issues/278).
- An `IndexedMesh` carries the unit of its coordinates. `length_unit` tells it,
  `declare_length_unit` states it and changes no number, and
  `convert_to_length_unit` scales coordinates and weld tolerance and keeps the
  shape. `LengthUnit::of::<Millimeter>()` makes an aequitas unit of length a
  value. A mesh is in millimetres, as the primitives are, unless a channel builder
  made it in metres or it is started with `with_length_unit`, which `MeshBuilder`,
  `TetrahedralMeshBuilder` and `StructuredGridBuilder` have too. Meshes made from
  a mesh keep its unit. Booleans convert their operands to the unit of the first,
  without a copy if they are in it already.
  See [#281](https://github.com/ryancinsight/gaia/issues/281) and
  [#316](https://github.com/ryancinsight/gaia/issues/316).
- `read_obj_in` and `read_ply_in` take the unit of the file. The mesh is in it and
  welds what is added later within 1e-4 mm, where declaring the unit after reading
  leaves 1e-4 of that unit.
  See [#427](https://github.com/ryancinsight/gaia/issues/427).
- `LengthUnit::volume` states a number of cubes of the unit as an aequitas
  `Volume`, and `QualityMetric<Q>` and `Histogram<Q>` hold quantities as well as
  numbers, which stay their default.
- `cell_quality::SEVERE_NON_ORTHOGONALITY` is the 70° above which a face counts in
  `CellQualityReport::high_non_orthogonality_count`, as an `Angle`.
  See [#278](https://github.com/ryancinsight/gaia/issues/278).
- `write_dxf` states the unit of the mesh in the header variable `$INSUNITS`.
- `ChannelProfile::generate_points_in` gives the points of a profile in any unit.
- `gaia_cartesian::AffineGridFrame` places a lattice with any invertible
  direction matrix and keeps the inverse, with typed `position_from_index`,
  `index_from_position` and `displacement_from_offset`. The orthonormal frame
  refuses cosines rounded by an image file and the shear of a CT gantry tilt. A
  direction whose condition number reaches `1/ε` is refused as singular.
  `GridFrame` is the trait both frames implement.
  See [#361](https://github.com/ryancinsight/gaia/issues/361).
- `isosurface::SampledField` takes either frame. Vertex normals on a sheared
  lattice follow the inverse transpose of the direction.
- `Cdt::segment_of` tells which segment of the PSLG a constrained edge is part
  of, also after refinement has split it.
- `RuppertRefiner::unrefined_triangles` counts the triangles that still exceed
  the bounds, for a run that stops at the limit on Steiner points.
- `predicates::in_diametral_circle` is an exact test for the circle on a
  segment.
- `stl::read_stl_bytes` reads an STL already in memory without copying it, and
  `stl::StlFormat::detect` tells the two encodings apart by the size rule
  `read_stl` uses.
- `triangle::verdict_aspect_ratio` is the aspect ratio of the Verdict library, 1
  for an equilateral triangle, for limits that other tools state on that scale.

## [0.13.0] - 2026-12-22

`gaia-mesh` 0.13.0 and `gaia-cartesian` 0.6.0.

### Breaking

- [major] Both packages move to Aequitas 0.14, and `gaia-mesh` to Leto 0.56 and Iris
  0.4, whose types they expose. Upgrade direct dependencies on these together.

### Fixed

- Cartesian face crossing no longer selects a parallel axis when all outgoing
  ray parameters overflow. The selected outgoing face is returned with an
  infinite distance.

## [0.12.0] - 2026-12-21

### Breaking

- [major] `gaia-mesh` 0.12.0 and `gaia-cartesian` 0.5.0 move to Aequitas
  0.12, Leto 0.55 and Eunomia 0.13.6. Aequitas `Length` appears in
  `gaia-cartesian`'s `WorldPosition` and `AxisSpacing` and in `gaia-mesh`'s
  constants, TPMS and quality APIs, and Leto points appear in the welding and
  PSLG helpers, so callers move to Aequitas 0.12 and Leto 0.55 with these
  releases. Meshing, quality and file-format results are unchanged.
  Aequitas 0.12 makes a metre-family unit a unit of both `Length` and the
  affine `Position`, so Gaia reads the millimetre and centimetre scales
  through their length impl. The deprecated `MM` and `CM` aliases keep
  their values. Positions are still `Length` values; moving them to
  Aequitas `Position` (#212) is a later change. Mnemosyne Memory stays on
  0.11 because Moirai Runtime 0.12.1, the newest release, requires it.
  Iris 0.2.7 still requires Aequitas 0.11, so a graph with Gaia holds both
  Aequitas lines until Iris publishes on 0.12; Gaia's API uses only Iris's
  colour type, which carries no Aequitas type.

## [0.11.0] - 2026-12-19

### Breaking

- [major] The rasteriser's colour is Iris's shared `iris::color::Rgba8`
  (iris-viz 0.2.7), the same type Métis's framebuffer uses, instead of a
  Gaia-local copy. `Rgba8::new` is `Rgba8::rgba`, `packed()` is
  `to_argb32()`, and `render::premultiply(c)` is `c.premultiplied()`, all
  with identical arithmetic. The viewport default is `raster::color::DARK_GRAY`;
  the unused `GRAY` and `LIGHT_GRAY` constants are removed.

## [0.10.0] - 2026-12-19

This section also still holds entries from 0.8.1 to 0.9.0 that were
recorded under one unreleased heading before they were published; each
names its version.

### Breaking

- [major] `gaia-cartesian` 0.4.0 types the Cartesian operation API.
  `index_to_world`, `world_to_index`, `sample_coordinate`, `UniformAxis`,
  `UniformGrid`, `CartesianGrid`, `first_crossing`, `Grid::try_new`,
  `uniform_position`, the centered sample queries, and
  `OrthonormalGridFrame::try_new` take `WorldPosition` and `AxisSpacing`
  instead of raw coordinates. Origin comes before spacing. `sample_index` is
  the continuous inverse of `sample_coordinate`. The arithmetic kernels are
  unchanged: a value built with `from_base` round-trips through `base` with
  the same bits, including `+0.0` face distances. A world position remains an
  aequitas `Length` until aequitas#212 distinguishes an affine position.
  Downstream crates that call these functions — ritk, CFDrs, helios, kwavers,
  apollo, hyperion, and harmonia — move to 0.4.0 with that crate.

- [major] `gaia-mesh` 0.10.0 types length and angle defaults and the TPMS
  parameter surface. `MM`, `CM`, `UM` and the `*_MM` / `*_DEG` constants are
  deprecated aliases of aequitas `Millimeter`, `Centimeter` and `Degree`
  scales; `UM` stays raw because aequitas 0.11.0 has no micrometre.
  `Tpms::field` takes a length position and an `AngularWavenumber`.
  `TpmsParams`, `TpmsBoxParams` and `McParams` take `Length` periods and
  radii, and a graded period that is not positive is an error instead of
  being clamped to `1e-12`. `ChannelProfile` lengths and
  `Scalar::tolerance` are `Length`. Kernel coordinates and the historical
  numeric gates are unchanged for values that round-trip through the
  millimetre unit, including the default 5 mm / 2.5 mm TPMS. Downstream
  crates that construct these parameters — including the TPMS primitives'
  callers and channel profiles — move to 0.10.0.

- [major] `gaia-mesh` 0.10.0 changes three existing behaviours, so meshes
  built by the same calls differ from 0.9:
  - TPMS marching cubes winds faces toward increasing `F`, the direction of
    the stored gradient normals, so `build_tpms_sphere` faces agree with
    their vertex normals. `build_tpms_box` and `build_tpms_box_graded` now
    return the solid `{F < iso} ∩ box` with outward faces and positive
    signed volume. The winding of every TPMS mesh is reversed. Fixes #334.
  - TPMS marching cubes shares crossing vertices by lattice edge and no
    longer merges them with the 1e-4 spatial weld, so vertex counts change.
    On grids commensurate with the TPMS period, such as the default
    `TpmsParams`, the weld had collapsed coincident crossings into
    repeated-index faces and non-manifold edges: 34% of the faces of the
    default Schwarz P sphere. The box builders' per-cell edge cache could not
    share a vertex across cells and also relied on that weld. Fixes the
    collapse reported in #331. Grid nodes that lie exactly on the level set
    still produce coincident vertex positions, but each one has its own id,
    so the mesh stays manifold.
  - `IndexedMesh::recompute_normals` skips degenerate faces, through the
    same gate as `triangle_normal` (it used to add `+z` to each of their
    vertices), and sets a vertex's normal whenever its summed weight is
    non-zero and finite, where it used to keep the old normal below the
    length tolerance. Area sums scale with the square of the mesh size and
    angle sums of sliver corners can be tiny, so small meshes no longer keep
    stale normals.

- [major] `gaia-mesh` 0.9.0 moves its public provider identities to
  Eunomia 0.13, Aequitas 0.11 and Leto 0.53. `Scalar` extends Eunomia's
  `RealField`, quality thresholds take Aequitas quantities and welding and
  PSLG helpers return Leto points, so callers move all three together.
  Mnemosyne Memory moves to 0.11 from the same git source as Moirai, which
  now requires 0.11 too, so a graph holds one Mnemosyne. Meshing, quality and file
  format results are unchanged. See
  [ADR 0011](docs/adr/0011-published-provider-boundary.md).

- [major] `gaia-cartesian` 0.3.0 requires Eunomia 0.13 and Aequitas 0.11,
  whose `Length` and `UnitScalar` types appear in its grid, sampling and
  axis APIs. `f32` spacings converted between units round once against the
  exact coefficient, so their last bits can differ from 0.2; `f64` lookup
  and traversal results are unchanged.

- Both packages require Eunomia 0.13.1 rather than 0.13.0. Eunomia 0.13.0
  made complex floating-point products about 19 times slower, and 0.13.1
  restores their speed, so 0.13.1 is the lowest release Gaia accepts.

### Fixed

- [patch] `gaia-mesh` back-face culling in the software renderer tests the
  eye against each face's plane (`n · (eye − a) > 0`) instead of the face
  normal against the view axis. Under the perspective projection the old
  test dropped visible off-axis faces of closed meshes, 16% of an off-axis
  cube's footprint in the reported case. Images of on-axis scenes are
  unchanged. Fixes #327.

- [patch] `gaia-cartesian` crossings that start exactly on a cell face
  report a distance of `+0.0` on every supported toolchain. The clamp used
  `f64::max(-0.0, 0.0)`, whose zero sign IEEE 754 leaves open, so Rust 1.95
  (the declared MSRV) returned `-0.0`. Fixes #377.

- [patch] `gaia-mesh` 0.10.0: rows 202 and 203 of the marching-cubes
  `TRI_TABLE` now match the canonical Lorensen–Cline/Bourke table. The old
  rows left cracks and inconsistently oriented edges wherever those two
  corner configurations occurred. A randomized test now covers all 256
  configurations and requires a closed, consistently oriented surface.

### Added

- [minor] `gaia-mesh` software renderer: Phong-family lighting and
  multi-mesh frames. `Renderer::begin_frame` returns a `Frame` whose depth
  buffer every `Frame::draw` shares, so several meshes occlude each other in
  one image, optionally drawn over an uncleared target. `SurfaceStyle` picks
  per draw between the existing headlight flat shading and `Shading::Lit`: a
  `PhongMaterial` (per-channel ambient, diffuse and specular, shininess,
  opacity) under any number of `DirectionalLight`s, with Blinn-Phong (default)
  or classic Phong specular, evaluated per triangle, per vertex (Gouraud) or
  per pixel with perspective-correct interpolated vertex normals (default).
  `SurfaceStyle::double_sided` draws open surfaces with the side facing the
  eye lit. Frames write `0xAARRGGBB` words or RGBA bytes (`RgbaBytes`), in
  straight or premultiplied alpha, through the `ColorTarget` trait, and read
  an `IndexedMesh` or borrowed slices (`TriangleSoup`) through
  `TriangleSource`. `LookAtCamera` adds an explicit eye/target/up camera next
  to `OrbitCamera`, both behind the sealed `RenderView` trait.
  `Renderer::render` keeps its signature and output. Each draw resolves its
  alpha convention, shading model and interpolation once into a face loop
  compiled for that combination (`TriangleSource::visit_triangles` takes the
  normals flag as a const parameter), and Gouraud lights each shared vertex
  once per draw into a cache the renderer reuses, instead of once per
  incident face. On a 160k-face sphere at 1024x768 the headlight render is
  about 8% faster than before these frames and Gouraud about 1.8x faster than lighting
  every corner per face, with identical pixels.

- [minor] `gaia-mesh` 0.8.4 exposes checked packed-row construction,
  read-only flat slices and a transactional streaming builder for mesh import.
  Empty rows, duplicates and ordering are preserved.

- [minor] `gaia-mesh` 0.10.0 adds `domain::geometry::isosurface`, which holds
  the one marching-cubes implementation for gaia and the stack.
  `marching_cubes::<S, R>(&SampledField<S>, &IsoSurfaceOptions)` extracts
  an `IndexedMesh<R>` from a borrowed scalar grid. The grid is placed by a
  `gaia_cartesian::OrthonormalGridFrame` (origin, per-axis spacing,
  direction cosines, including mirrored frames) and laid out x-fastest,
  x-slowest or with arbitrary strides. Values may be `f32`, `f64` or 8-, 16-
  or 32-bit integers, and the code is monomorphised for each type. The
  iso-value is an `f64` for every value type, so an integer label map is
  thresholded between its levels (`0.5` between labels `0` and `1`) and no
  crossing lands on a node. Each crossed grid edge gives exactly one
  vertex, shared by edge key through a two-slab cache, with no weld
  tolerance and no per-cell allocation. Faces point from the chosen
  `Interior` (above or below the iso-value) to the exterior. Vertex normals can be zero, the outward field gradient, or
  recomputed from the faces. The extractor replaces the copies in
  ritk-filter (`MarchingCubesFilter`) and kwavers (`IsosurfaceExtractor`).
  A test checks it against a port of the ritk-filter output. `gaia-mesh`
  now depends on `gaia-cartesian` 0.4.

- [minor] `IndexedMesh::smooth_laplacian` and `IndexedMesh::smooth_taubin`
  smooth vertex positions with the umbrella operator. `LaplacianSmoothing`
  defaults to the ritk-vtk `SmoothFilter` behaviour: 20 steps at λ = 0.5,
  every vertex free. `TaubinSmoothing` applies Taubin's volume-preserving
  λ|μ filter, with μ derived from λ and the pass-band frequency. Boundary
  vertices can be free, fixed or slid along the boundary. Feature edges
  above a dihedral angle become creases, and crease corners stay fixed.
  The adjacency is built once in CSR form and the steps are double-buffered.

- [minor] `IndexedMesh::recompute_normals_weighted(NormalWeighting)` adds
  area weighting (the ritk-vtk `ComputeNormalsFilter` behaviour) and
  angle weighting (Thürmer & Wüthrich) to the existing uniform average.
  Angle weighting does not depend on how the surface is triangulated.
  Faces are skipped through the same degeneracy gate as `triangle_normal`,
  now exposed as `geometry::normal::triangle_cross`.

- [minor] `VertexPool::insert_unique_deferred` and
  `IndexedMesh::add_vertex_unique_deferred` append a vertex without a
  spatial-hash insert, for producers whose sharing is exact by
  construction. A later weld hashes the pending vertices first, in index
  order, so it welds exactly as if they had been hashed on insertion.
  Marching cubes appends this way, and smoothing drops the hash instead of
  rebuilding it. With the TPMS samplers now writing their z-slices in place
  in parallel, a 256³ `f32` sphere field extracts in 152 ms instead of
  275 ms with 13 MB less peak memory, and a resolution-256 gyroid sphere
  builds in 0.42 s instead of 1.55 s with 125 to 150 MB less peak memory.

- [minor] `gaia-cartesian` 0.1.8 adds allocation-free owning node-anchored
  and midpoint-centered Cartesian grids with Aequitas-typed lengths and
  native `f32` and `f64` coordinates. Centered nearest-sample lookup also
  checks physical endpoints before translating to index space.

- [minor] `gaia-cartesian` 0.1.7 prepares batched Cartesian transform
  coefficients from Aequitas-typed sample lattices or legacy coordinate spacing.

- [minor] `gaia-mesh` 0.8.3 accepts owned arrays, vectors, and boxed slices
  as packed adjacency rows.

- [minor] `gaia-cartesian` 0.1.6 adds Aequitas-typed centered sample
  transforms and explicitly bounded or clamped nearest-sample lookup.

- [minor] `gaia-mesh` 0.8.2 packs supplied adjacency rows with their exact
  ordering and exposes both buffers to consumers without copying.

- [minor] `gaia-mesh` 0.8.1 adds element-owned facets and edges for indexed
  linear and quadratic meshes. Connectivity preserves original node IDs,
  facet order and vertex-sharing neighbors across mixed element layouts.

- [minor] `gaia-cartesian` 0.1.5 adds validated orthonormal Aequitas grid
  frames, native-scalar uniform coordinates, and bounded explicit-face
  queries for consumers that own and validate a face array separately.

- [minor] `gaia-cartesian` 0.1.4 adds borrowed explicit-face axes with
  checked widths, overflow-safe cell centers, native-scalar queries, and
  Aequitas length support for non-uniform Cartesian geometry.

- [minor] `gaia-cartesian` 0.1.3 adds validated uniform sample shapes and
  Aequitas length inputs. Sample lattices convert to a selected coordinate
  unit once and share native-precision index scaling with oriented grids.

- [minor] `gaia-cartesian` 0.1.2 adds allocation-free oriented index/world
  transforms and finite direction inversion for rotated, reflected, and
  nonorthogonal grids. Callers can reuse the inverse across points.

- [minor] `gaia-cartesian` 0.1.1 adds allocation-free translated uniform
  axes, prepared Cartesian lookup, fused sample coordinates, and explicit
  upper-face cell policies.
  Origin-zero voxel traversal shares the lookup primitive and keeps its
  existing face convention and grid footprint.

- [minor] Add the independent `gaia-cartesian` 0.1.0 package for origin-zero
  Cartesian voxel geometry. The dependency-free Rust 1.95 crate validates
  counts and spacings, locates points in half-open cells and calculates
  face crossings without storing a mesh.

### Changed

- [major] `gaia-mesh` 0.10.0 resolves every provider from crates.io
  instead of git: Leto 0.54.0, Melinoe 0.10.2, Consus ZIP 0.5.0, Mnemosyne
  Memory 0.11 and Moirai Runtime 0.12.1. The git requirement on Leto
  `^0.53.0` stopped resolving once Leto's main moved to 0.54, so the 0.10.0
  release check failed and nothing published. Leto 0.54 is a public
  provider: Gaia's points and vectors are Leto 0.54 types, whose storage is
  private (`coords()`, `as_array()`) and which have no `From<Vector> for
  Point` (`Point::from_coords`). Callers that pass points or vectors into
  Gaia move to Leto 0.54. Rotations built with `UnitQuaternion::from_axis_angle`
  take an Aequitas `Angle`. Meshing, quality and file format results are
  unchanged: the migration reads and writes the same base-unit coordinates.

- [patch] The TPMS sphere and box builders run on the shared
  marching-cubes engine. The edge-vertex cache now holds two node slabs,
  `5·n²` slots, instead of every edge in the grid, `3·n·(n+1)²` slots. The
  box builders' per-cell `HashMap` is gone.

- [patch] SDF volume meshing compacts snapped seeds in place, shares one
  link buffer across welding cells and sizes the tetrahedralizer from the
  welded seed count. Seeded insertion order and jitter are preserved.

- [patch] `gaia-cartesian` converts axis counts and cell indices through
  `eunomia` 0.12.1 (default features off, still `no_std`), its first
  dependency. Grid validation and point location return the same values.

### Fixed

- [patch] `triangle_centroid` stays finite when the raw sum of finite
  coordinates overflows (three `f32` coordinates of `2^127` gave infinity).
  Finite-sum bits and nonfinite-input results are unchanged.
- [patch] `newell_normal` returns a finite unit vector, or `None`, where its
  accumulation over finite vertices overflowed and gave NaN. Terms of the sum
  below the documented loss limit can make it `None` or misdirect it. Results
  whose accumulated sums are finite are unchanged.

## [0.8.0] - 2026-11-20

### Breaking

- [major] Update public geometry and quantity identities to Leto 0.52 and
  Aequitas 0.5. Move both providers together when exchanging points, vectors,
  or quantities with Gaia. See [ADR 0011](docs/adr/0011-published-provider-boundary.md).

## [0.7.0] - Unreleased

### Breaking

- [major] Use Leto 0.51.0 for public points, vectors, and other geometry
  values, Aequitas 0.4.0 for quantities, and Eunomia 0.12.1 for scalar
  bounds. Update these dependencies together in consumers that exchange
  their values with Gaia. See [ADR 0011](docs/adr/0011-published-provider-boundary.md).

## [0.6.10] - 2026-11-19

### Changed

- [patch] Admit Leto 0.50.0 and widen the workspace requirement from `0.49.0`
  to `>=0.49.0, <0.51.0`. The workspace and fuzz locks move only Leto (0.49.0
  to 0.50.0, source `bd349c5e` to `6483eac3`); Leto 0.50 removes the unsafe
  `VecStorage::uninit`, which Gaia does not call, and no Gaia signature
  changes.
- [patch] Write 3MF packages through the first-party `consus-zip` container
  instead of the `zip` crate, so the dependency graph no longer carries `zip`
  and its extraction surface (consus ADR0007). The 3MF parts, their names and
  DEFLATE compression are unchanged; `write_3mf` keeps its signature and maps
  container I/O failures to `MeshError::Io`.

## [0.6.9] - 2026-10-17

### Fixed

- [patch] Recover finite plane/segment intersection parameters when endpoint
  distance subtraction overflows. Halve both distances only on the overflowing
  path; retain ordinary bits, tiny/subnormal arithmetic, parallel thresholds,
  extrapolation clamp and nonfinite-distance/invalid-epsilon policies.

### Base and acceptance

This independent plane repair targets the next verified available patch, 0.6.9,
from published 0.6.8, without held #184 normal/centroid code. Its earlier 0.6.10
candidate is unpublished. The independent correctness review of that source
reports no findings in verified scope; scoped ordinary cost acceptance covers
+0.118–0.143 ns/segment and zero sampled allocations in direct, indirect and
streaming callers. No whole-mesh or universal performance guarantee follows.
The equivalent-code optimization experiment is not adopted. Renumbering changes
release metadata only; renew exact-head review, all gates, package identity and
publication scope before merge. #184's version remains provisional and its
centroid/performance/resource holds remain; it requires a future accepted-main
rebase and then-current version. No merge/publication or dependency change occurs.

## [0.6.8] - Unreleased

### Fixed

- [patch] Keep NDC's ordinary caller path inlineable and its cold return
  vector-only, avoiding an Option temporary. Classify zero/subnormal w from
  exact IEEE exponent bits. Preserve all arithmetic and nonfinite behavior;
  record both author and independent caller contexts and remaining costs.

- [patch] Recover perspective depth coefficients after avoidable product,
  sum or reciprocal overflow, or a zeroed product, when native reordered
  arithmetic can represent them. Preserve finite nonzero legacy coefficients.
  Recover finite clip-coordinate quotients when a nonzero subnormal w has an
  overflowing reciprocal. Preserve ordinary bits, signed-zero rejection,
  nonfinite-vector behavior and existing frustum acceptance policies.
- Keep zero/subnormal w handling in a cold helper behind one ordinary-path
  branch. Sampled external consumer overhead is recorded in
  `docs/verification/projection-range.md`; no heap allocation requests are
  observed. All providers, compiler/test limits and existing tests remain.

### Acceptance

This separate draft requires independent exact-head review and final hosted,
package and publication-scope checks. No merge, publication, release tag or
service deployment is performed by this repair. GAIA-NEXTEST-PIPE stays open.

## [0.6.7] - Unreleased

### Fixed

- [patch] Recover representable AABB centers when finite same-sign endpoints
  overflow during addition. Keep the ordinary native sum/half path, including
  least-subnormal values. A cold native helper uses exact endpoint halves only
  for overflow coordinates of fully finite ordered boxes. Preserve the entire
  original result for nonfinite or inverted bounds. Keep the public generic
  method inlineable; no invalid-box or ray policy changes. Raw-sum whole-point
  guards and independent scalar recovery results let projected callers discard
  unrelated axes under standard opt2/3 without forced inlining or lint changes.
  Record direct/streaming/cold performance tradeoffs and retain the independent
  nextest output-pipe recurrence as unresolved verification work.

### Sequencing

PR #181 is accepted and integrates as 012fa6e118b0de4c3e248306c02754e912a5bbd4.
This separate 0.6.7 candidate requires its own current gates, independent exact-head
review and release-scope assessment before any merge or publication.

## [0.6.6] - 2026-10-16

### Fixed

- [patch] Reject finite-box misses whose distinct slab intervals collapse to
  equal native finite distances. Check exact stored-coordinate interval order
  at ties, preserving inclusive genuine contact and the existing returned
  distance bits. The existing infinity-collapse repair remains in effect.
- [patch] Certify origin-containing and axis-aligned candidates directly;
  compare same-origin/same-denominator endpoint ratios by their bounds after
  exact sign normalization. Other ambiguous ties use the shared exact predicate.
  NaN/infinite-bound policy, range representation and all providers are unchanged.

- [patch] Keep the entire tie-only classification decision cold and non-inlined,
  with the public slab kernel inlineable, to repair an ordinary untied caller
  regression under standard consumer flags. Preserve all numerical expressions,
  exact certificates and native tuples. Add mixed-exponent finite true-contact
  controls and document that some finite ties allocate and take over a microsecond
  in sampled exact-predicate cases; cheap contacts do not bound the general cost.

### Sequencing

PR #181 is independently accepted at 685580317928e89f7ca395cd2893574e70229b2f
and merges at 012fa6e118b0de4c3e248306c02754e912a5bbd4 with the same tree.
Only gaia-mesh 0.6.6 publishes; actual archive/all 421 Rust files/manifest/VCS/
checksum/tag/main CI and authorized Pages verify. Independent ordinary overhead
reaches 6.73% in sampled callers. Mixed-exponent finite contacts still take over
a microsecond and allocate 35 temporaries in samples, with none retained.
Cheap contacts do not bound all cases or establish whole-mesh throughput.

## [0.6.5] - 2026-10-16

### Fixed

- [patch] Reject proven finite-box misses when native positive entry and exit
  distances collapse to infinity. Use at most five exact stored-coordinate
  ratio comparisons through the existing predicate provider; retain true hits
  with native infinite distances. Keep NaN/infinite-bound behavior, public API,
  physical tolerances and provider versions unchanged.
- [patch] Record 456 pre-existing finite rounded-endpoint false hits as GAIA-031;
  this bounded overflow repair does not fix or certify those cases.

### Sequencing

PR #180 is independently accepted at bf1379266f0d9374bbde386de4b25f4918571cc6
and merges at 0e2f98a22dca3911843fae27cd409807872b33c2 with the same reviewed
tree. Sole 0.6.5 actual archive/VCS/all 420 Rust files/original manifest/tag,
main CI and authorized automatic docs verify. Independent cost samples reach
19% ordinary overhead, 5.35 us exceptional latency and 3104 requested live heap
bytes with none retained; ordinary samples allocate nothing. These are warmed
local ARM64 fixture measurements, not formal bounds or whole-mesh throughput.

## [0.6.4] - 2026-10-16

### Fixed

- [patch] Recover representable ray/AABB slab distances when a reciprocal or
  reciprocal product overflows, using native division for nonfinite products.
  Preserve zero boundary distances for subnormal direction components. Reject
  empty/inverted boxes and intervals strictly behind the ray origin, while
  preserving signed entry distances for origins inside the box and inclusive
  contact at the origin. No direction floor, scalar widening or tolerance
  change is introduced. Distances outside the scalar range and NaN bounds
  remain a separate checked-contract design item (GAIA-029).
- [patch] Keep the exceptional quotient in a cold, non-inlined generic helper,
  preventing speculative fallback divisions on ordinary finite-product slabs.
  Preserve every operand, selection decision and returned interval.

### Integration evidence — 2026-10-16

GAIA-028 closes through PR #179 at
`bcd3d50e78eb821f2cc189752e4b0c23f2778af9`, with the independently accepted
bf55af4 tree. Main CI, automatic API release gate/publication and authorized
Pages deployment pass. Only Gaia 0.6.4 publishes; the actual registry archive
checksum is `8912137124c5ae691724e4ffc42c2e1bdfacf294d1253fd52a57102d37bd275c`.
All 417 packaged Rust files, original manifest and VCS match the merge; its
release tag targets the same commit. GAIA-029/030/031 and the output-pipe
followup stay separate. No settings, credentials or other service change.

## [0.6.3] - 2026-10-16

### Fixed
- [patch] Preserve exact signs for every finite stored coordinate across all
  orientation, incircle and insphere wrappers, including overflow, underflow
  and cyclic-order inconsistencies. Keep both existing 3-D sign conventions.
- [patch] Keep Delaunay tetrahedron winding/circumsphere and CSG projected
  degeneracy decisions correct on finite extreme-exponent fixtures.

### Changed
- [patch] Share the existing adaptive provider in its proven exponent range and
  a bounded exact-integer sign fallback elsewhere (ADR 0009). Use current private
  num-bigint 0.5.1 with defaults disabled; public provider identities are unchanged.
  Exact shared dyadic-factor removal reduces integer work without rescaling or
  rounding any float. Physical tolerances and native constructions stay unchanged.
- [patch] Preserve legacy nonfinite-input behavior pending GAIA-027's separate
  versioned contract. The finite-input repair adds no enum case, panic or error API.

### Integration evidence — 2026-10-16

GAIA-026 closes through PR #178 at `9e494758dd7d906f753abcea4378005e3501dd36`.
The integrated tree matches the accepted exact-head independent review
(`418a2e4`); main native CI and the automatic release/API gate pass. The actual
0.6.3 registry archive checksum is
`92679b8095428f14b7e9d32783cfea4bc17132cd8d97c6046c69e608aeb63f16`;
all 416 packaged Rust files and original manifest match the merge. The release
tag targets that merge and authorized Pages deployment succeeds. Only Gaia
0.6.3 publishes. Invalid predicate inputs remain GAIA-027; the output-pipe
followup remains open. Independent validation adds 11,346 rational oracle
cases in both build modes; this is not exhaustive IEEE enumeration or a
whole-provider audit.

## [0.6.2] - 2026-10-16

### Fixed

- [patch] Compare the doubled triangle area in `Plane::from_three_points`
  with the squared scalar tolerance, preserving resolved small triangles in
  both precisions. Reject non-finite coordinates and unrepresentable plane
  arithmetic instead of returning a plane with NaN or zero normals.
  Reject exact collinearity through the canonical original-point orientation
  predicates, so cross-product cancellation cannot invent an arbitrary plane.
  Reject exactly collinear stored points despite native cancellation noise;
  certify ordinary nonzero minors with native arithmetic and evaluate ambiguous
  cases using full-exponent exact dyadic integer sums. Preserve valid finite
  high-aspect triangles in both windings. Plane coefficients remain in their
  native precision; the accepted ZIP 9.0.4/provider graph remains unchanged.
  Try every cheap projected-minor certificate before exact fallback, avoiding
  expensive integer work when one projection is noisy but another resolves
  the triangle; cover the chosen path without timing-dependent assertions.

- [patch] Restore fresh source consumers after Moirai PR #625 advances the
  provider workspace to 0.10.0. Advance both internal runtime declarations and
  their nine lock identities to the published current cohort; retain disabled
  defaults and the parallel feature. No Gaia Rust source or public provider
  identity changes. The normal published API comparison and stricter patch
  diagnostic pass; identical external generic code retains the exposed
  Eunomia 0.10 / Leto 0.46 contract in published and source consumers.

## [0.6.1] - Unreleased

### Fixed

- [patch] Restore fresh-consumer resolution by advancing the private 3MF ZIP
  dependency from the entirely yanked 2.x series to current 9.0.4. Keep
  defaults disabled and Deflate enabled; Gaia's public API and first-party
  provider identities remain unchanged. CI now resolves a lock-free external
  consumer and checks its real 3MF geometry with independent ZIP/XML readers.

### Integration evidence — 2026-10-16

GAIA-025 closes through PR #177 and gaia-mesh 0.6.1. The normal merge's tree
matches the exact-head independent review and all required checks. The actual
registry archive matches its index checksum and merge-commit VCS/source receipt;
the release tag and authorized Pages deployment are verified. Only Gaia ships.
The authentic unchanged locked API comparison passes independently (196 checks;
stricter patch diagnostic 223). Raw fresh 0.6.0 baseline resolution remains
inconclusive because ZIP 2.x is yanked; workflow tolerance is not an API verdict.

## [0.6.0] - Unreleased

### Breaking

- [major] Move the public `Scalar: RealField` contract to Eunomia 0.10 and
  public geometry types to Leto 0.46. Generic consumers using the old Eunomia
  0.9 bound must select the new provider identity and advance Gaia to 0.6.
  ADR0008 records the boundary; the external-consumer regression reproduces it.
- Require the coherent Eunomia 0.10, Leto 0.46, Aequitas 0.3, memory 0.10 and
  Moirai 0.9.3 cohort through existing Git sources/features/defaults. This also
  fixes normalized package verification against the published providers.
  Geometry kernels, precision tolerances and all 166 registry records remain
  unchanged.

## [0.5.3] - Unreleased

### Fixed

- [patch] Admit Moirai 0.9 through the existing scheduling API in runtime and
  development dependencies (`>=0.7.0, <0.10.0`). The standalone lock records
  the actual published Rust page provider revision; unrelated provider pins
  retain their existing identities. Geometry and public APIs remain unchanged.


## [0.5.2] - Unreleased

### Fixed

- Admit the API-compatible Moirai 0.8 provider alongside 0.7 (`>=0.7.0, <0.9.0`)
  in both runtime and development dependencies. Metis's shared Git source can
  now resolve one provider identity rather than fail on Gaia's former 0.7-only
  range. No geometry, scheduling API or scalar implementation changes.
- The standalone lock binds the integration to Moirai's pushed Rust browser and
  macOS scope-wait correction. Unrelated provider revisions remain pinned.
- Preserve the existing explicit narrowing contract through Eunomia's primitive
  `CastFrom` seam and compare precision-specific tolerances after exact widening
  in the test. IEEE 754 midpoint/subnormal/signed-zero/Infinity bit oracles replace
  two bare casts without changing geometry tolerances or precision semantics.

### Integration evidence — 2026-10-12

Gaia PR [169](https://github.com/ryancinsight/gaia/pull/169) merges at
`2279ae294ff76bc925a18c65a152bfe64f6e13f0`. Metis PR
[493](https://github.com/ryancinsight/metis/pull/493) consumes Gaia 0.5.2
and one Moirai 0.8.2 Git identity in its frozen workspace/fuzz graphs; unrelated
Metis provider pins remain unchanged. The consumer passes its protected
Windows, Apple, API, lock and parser gates. The provider-graph backlog item is
complete; broader scalar conversion and geometry work keeps its existing owners.
