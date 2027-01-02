# ADR 0013: Share triangle measures across hosted and freestanding consumers

- Status: Proposed
- Date: 2027-01-02
- Change class: [arch]
- Drivers: [Gaia #535](https://github.com/ryancinsight/gaia/issues/535),
  [Ares #150](https://github.com/ryancinsight/ares/issues/150)

## Context

Ares `6199639` computes three-dimensional facet areas in
`ares::boundary::facet_measure_base`. The result controls boundary admission,
consistent nodal forces, coupling admission and interface work. Gaia computes
the same geometric quantity through `triangle_area` and its mesh accessors.

The existing dependency boundaries differ. Ares Solid supports Rust 1.95,
`no_std` and Eunomia `RealField`. Gaia Mesh targets Rust 1.97, links the
standard library and seals `Scalar` to binary32 and binary64. Its public
Leto point types are versioned under [ADR 0011](0011-published-provider-boundary.md).
Requiring the whole mesh crate would narrow the Ares contract and bring
a second Leto version into the workspace.

## Proposed decision

Create a Gaia workspace package for allocation-free simplex geometry.
Its first operation is unsigned triangle area in three dimensions. Target
Rust 1.95 and `#![no_std]` with no allocator, I/O, runtime or solver
dependencies. Use the existing Eunomia scalar vocabulary and Aequitas
dimensional vocabulary with default features disabled.

```mermaid
flowchart TD
    M[Gaia Mesh] --> G[Gaia simplex geometry]
    C[Ares Coupling] --> A[Ares Solid]
    A --> G
    G --> E[Eunomia scalar operations]
    G --> Q[Aequitas dimensions]
```

- Read three borrowed positions through a monomorphized coordinate accessor.
  Encode the coordinate unit in the input and square it in the result.
  An accessor for a stored mesh unit reads the existing numeric components
  without converting them to metres. Ares reads SI coordinates from its
  typed quantities. Preserve [ADR 0012](0012-mesh-coordinates-with-a-dimension.md)
  and the affine distinction between positions and differences.
- Keep one determinant and norm implementation. Select arithmetic through
  scalar capabilities. Preserve both Leto and Ares entry points, borrowing
  their validated storage without constructing a mesh, copying a collection,
  changing frames or erasing the scalar type.
- Keep traction, load accumulation, work, validation errors and the
  positive-dimension invariant in Ares. Its one-dimensional point,
  two-dimensional edge and higher-dimensional simplex rules are separate
  operations. Do not transfer the normal-direction rejection threshold to
  unsigned area.
- Preserve the full public scalar domain. Binary32 and binary64 have native
  fused residuals. Verify the wrapper contracts separately. The proof that
  two words suffice for a product does not automatically hold for Eunomia
  DoubleWord or another RealField implementation. Require a justified
  decomposition and error bound for each supported representation before
  replacing either caller. Never discard the low word or widen a workload.

## Alternatives

Direct dependence on Gaia Mesh breaks the freestanding boundary. Putting
triangle measures in Gaia Cartesian makes the grid and voxel package
responsible for unrelated simplicial geometry. Maintaining separate scaled
cross products leaves the two implementations with different failure modes.
A solver-owned operation reverses the geometry dependency.

## Failure modes and verification

For vertices A, B and C, area is half the norm of the three signed projected
determinants. Evaluate in the stored unit and preserve nonnegative area
under every permutation. A small determinant can lose its sign or magnitude
during subtraction. A finite area can have an unrepresentable doubled area.
Scaling an entire edge can erase the only nonzero perpendicular component.

The following exact oracles use an origin and two remaining vertices in
the xy plane unless stated otherwise. All z coordinates are zero.

| Scalar | Geometry | Exact area |
| --- | --- | --- |
| binary32 | (2^100, 0), (2^100, 2^-100) | 1/2 |
| binary64 | (1, 1+h), (1+h, 1+2h), h = 2^-52 | 2^-105 |
| binary64 | (-M, 0), (M, 0), (0, n) with M the maximum and n the minimum normal | predecessor of 4 |
| binary32 | (-M, -M), (M, M), (1, 0) with M the maximum | M |

Verify all six orders, true collinearity, distinct near-collinear points,
subnormal ties, translations, powers of two, unit conversions, nonfinite
rejection and overflow. Test wrapped and extended scalars with nonzero
low components. Compare against exact dyadic references. Measure ordinary
and recovery costs and assert zero allocation traffic. Verify the actual
Gaia mesh area accessors, Ares nodal force and moment, and coupling work
through their public APIs. A range-safe geometric result alone cannot
prevent a later traction product or division from underflowing.

## Rollout

Approval precedes implementation. Verify Rust 1.95 freestanding builds and
registry-only consumers before adoption. Publish the provider first under
separate release authorization. Replace both private calculations and retain
their independent regression suites. Verify default and all-feature graphs
and public consumers before closing the ownership issue. No public removal
or deprecation is proposed.
