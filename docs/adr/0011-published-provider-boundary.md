# ADR 0011: Version the Leto 0.51 geometry boundary

- Status: Accepted
- Date: 2026-11-19
- Change class: [major]

## Context

Gaia 0.6.10 exposes Leto points and vectors and requires Aequitas 0.3.
A standalone caller using Leto 0.51 points and vectors fails with E0308
when it passes them to the published Gaia plane constructor. With the
merged Gaia and Leto source pair, the same caller constructs the plane
through `(0,0,3)` with normal `(0,0,2)` and obtains offset −3.

## Decision

Release Gaia 0.7.0 with Leto 0.51.0, Aequitas 0.4.0, and Eunomia 0.12.1.
Keep library and fuzz lockfiles on the same provider revisions. Consumers
that share Gaia geometry or scalar traits advance their provider
requirements together. The algorithms and 3MF archive representation
remain the same.

A patch release would preserve a version range whose callers can supply
incompatible geometry types. Re-exporting the old types would keep two
competing definitions at a public boundary.

## Verification

Compare with the published 0.6.10 API using cargo-semver-checks. Verify
the clean package and the existing native, documentation, and Miri
checks. After publishing, resolve the exact registry versions in a new
Cargo project and rerun the plane construction and 3MF archive checks.

## Aequitas 0.5 registry revision

Gaia 0.8 carries the Leto 0.52 and Aequitas 0.5 identities already selected
by the integrated source. The original 0.7 registry archive retains its
published requirements. RITK and other registry consumers advance to 0.8
for the single-provider graph. Geometry, file formats, and numerical
acceptance tests follow the same contracts.

## Eunomia 0.13 provider revision

Gaia 0.9 carries Leto 0.53, Aequitas 0.11 and Eunomia 0.13, the cohort Leto
0.53 itself requires, so a consumer graph holds one copy of each public
provider. The 0.8 registry archives keep their published requirements, and
`gaia-cartesian` 0.3 moves to the same Eunomia and Aequitas lines. Geometry,
file formats and numerical acceptance tests follow the same contracts.

## Leto 0.54 provider revision

Gaia 0.10 carries Leto 0.54 with the same Aequitas 0.11 and Eunomia 0.13.1
cohort, and resolves every provider (Leto, Melinoe, Consus ZIP, Mnemosyne
Memory, Moirai Runtime) from crates.io instead of git. A git source tracks the
provider's main branch, so when Leto's main moved to 0.54 a `^0.53` git
requirement stopped resolving and the 0.10.0 release could not be checked or
published. Leto 0.54 makes `Point` and `Vector` storage private and removes
`From<Vector> for Point`; Gaia reads coordinates through `coords()` and
`as_array()` and builds positions with `Point::from_coords`, with the same
arithmetic. Rotation angles are Aequitas `Angle` quantities in radians.

## Aequitas 0.12 provider revision

Gaia 0.12 and `gaia-cartesian` 0.5 carry Aequitas 0.12, Leto 0.55 and
Eunomia 0.13.6, the cohort Leto 0.55 itself requires. Aequitas 0.12 adds the
affine `Position`, and a metre-family unit is a unit of both `Length` and
`Position`, so Gaia reads a unit's length scale through its `Length` impl.
Gaia's positions stay `Length` values until they move to `Position`
(aequitas#212). Iris 0.2.7 still requires Aequitas 0.11, so until Iris
publishes on 0.12 every graph that includes Gaia holds both Aequitas lines.
Gaia uses only Iris's colour type, which carries no Aequitas type, so the two
lines do not meet in Gaia's API.
