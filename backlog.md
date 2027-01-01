# Backlog

- [patch] #518 verify both 0.20.2 binaries in the published archive and
  repeat the cross-provider checks in #487.

- [patch] Confirm the lazy weld allocation contract in packaged 0.20.1
  and recheck downstream use after #513 and #514 integrate.

- [minor] Verify the 0.20.0 indexed insertion contract and paired renderer
  after integration (#273). Track orientation and quality differences before
  replacing the [Kwavers lattice](https://github.com/ryancinsight/kwavers/issues/1664).

- [patch] Keep Cargo metadata and the shared source traversal aligned when adding example roots or support modules (#511).

- [patch] Recheck the through-bore examples after [#508](https://github.com/ryancinsight/gaia/pull/508) lands. Preserve the distinct lower-pole contact in [CFDrs #891](https://github.com/ryancinsight/CFDrs/issues/891) during the example migration.

- [minor] Qualify the [checked file writer](https://github.com/ryancinsight/gaia/issues/505) after #502 and migrate [CFDrs #890](https://github.com/ryancinsight/CFDrs/issues/890) after registry verification. Keep OpenFOAM topology (#274) separate from file handling (#506).

- [patch] Qualify Gaia Mesh 0.18.1 normal reductions after #499 and verify downstream adoption in [Kwavers #2365](https://github.com/ryancinsight/kwavers/issues/2365).

- [minor] Qualify borrowed mesh normals and checked OBJ output (#497, #498) against Theia, then verify registry resolution after the 0.17.3 prerequisite and 0.18.0 release.

- [patch] Verify [Gaia Mesh 0.17.3](CHECKLIST.md) placement, boundary membership and capacity checks.
- [arch] Decide the fallible sizing contract for the separate hexahedral grid API (#493).

[patch] Keep the [release API check](.github/workflows/rust-release.yml) reproducible when a transitive update breaks an old build.

[patch] Gaia Cartesian 0.7.1 and Gaia Mesh 0.16.2 — Preserve SI conversions across provider versions for [RITK #1920](https://github.com/ryancinsight/ritk/issues/1920). Check an external consumer after each publication.

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)


<a id="gaia-cartesian-grid"></a>
## GAIA-CARTESIAN-GRID — Share implicit Cartesian voxel geometry [minor]
- status: todo
- priority: architecture
- milestone: M-seam
- needs: GAIA-CI-LEAF-GATES
- outcome: Hyperion uses one Gaia implementation for grid validation, cell location and crossed faces. The geometry uses constant storage and carries no material data or physics.
- scope: `gaia-cartesian` 0.1.0, including rounded faces, half-open cells, finite bounds, shallow rays and deterministic corner ties.
- acceptance: pass the leaf tests on Rust 1.95 and compare the migrated packet path with v0.4.0. Preserve tally values, public typed APIs and zero tracing-thread allocations.
- next step: `gaia-cartesian` 0.1.0 is on crates.io (created 2026-12-03T16:03:20Z per the registry API) and Hyperion's lockfile resolves it from the registry; Hyperion's v0.4.2 sprint record holds the Rust 1.95 and packet-path evidence. Delete this block when GAIA-CI-LEAF-GATES lands.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`.

<a id="gaia-stable-qualification"></a>
## GAIA-STABLE-QUALIFICATION — Qualify Gaia 1.0 [arch]
- status: todo
- priority: verification
- milestone: M-1.0
- needs: M-robustness, M-seam, M-coherence, M-gates, M-docs, M-debt
- outcome: release `gaia-mesh` 1.0.0 with an approved public geometry, meshing, topology and I/O contract.
- scope: the published `gaia-mesh` crate, its private `gaia-fuzz` harness and Gaia-owned release evidence.
- acceptance: pass the [stable release checklist](CHECKLIST.md#stable-release-checklist) on the exact packaged candidate, obtain release-authority approval, then verify the published archive and fresh consumers.
- next step: qualify GAIA-037 on current `main`, review the entire delta from the 0.8.0 release tag, and resolve the seeded-output classification before a version bump can trigger publication.
- basis: `fd521dd4f3d40ea01516dd796caf769705c5a33e` and `crate-gaia-mesh-v0.8.0` (`bdac6214249f`).

### Release baseline and sequencing

[Published 0.8.0](https://docs.rs/crate/gaia-mesh/0.8.0) is the baseline. Earlier minor and patch lines are release history. The root workspace publishes `gaia-mesh` (import `gaia`, Rust 1.97, no Cargo feature flags) and stages the independently versioned `gaia-cartesian` leaf. The separate `fuzz/` workspace has one private `gaia-fuzz` package at `0.0.0`. Its three parser targets advance with library contracts and keep their own lockfile.

At the review basis, `main` still declares 0.8.0. The published tag uses Rand 0.8 and `main` directly uses Rand 0.10.3. The root and fuzz locks also differ in their provider revisions for Leto, Consus, Mnemosyne and Moirai. The plane/segment midpoint repair is already merged, GAIA-037 still needs independent review, and the centroid fix from [#245](https://github.com/ryancinsight/gaia/pull/245) is on `main`. Since that basis the Newell recovery slices landed on `main`; the scale-budget decision and the accuracy bound (work kept at `refs/pull/250/head`) remain under GAIA-035. The sprint targets below are proposed. Publish an increment only if its release contents qualify against the latest published patch in that line. Extend either line with `.10`, `.11` and later patches when evidence or fixes require it.

| Target | Delivery and board work | Blocks the next stage until |
| --- | --- | --- |
| 0.8.1 | Reconcile the release source and archive, rerun GAIA-037 and review #182/#183/#185. Inventory every unreleased change since the tag, including Rand and the centroid. | AABB MAX centers, extreme projection and symmetric/asymmetric plane ratios pass f32/f64 oracles. Record exact-head reviews and the package-level SemVer and seeded-output verdict. If the combined delta breaks compatibility, move that change to 0.9.0 or qualify an isolated compatible patch. |
| 0.8.2 | Close the GAIA-035/036 centroid slice. | Exact finite means, ordinary/nonfinite controls and paired direct, indirect and streaming benchmarks clear the outstanding centroid cost review. |
| 0.8.3 | Deliver the reviewed Newell slices in order and settle GAIA-038's zero-epsilon plane policy. | Legacy bits, degenerate and translated polygons, overflow/cancellation and the recovered-normal error budget pass independent f32/f64 tests. Record the parallel-policy decision and carry any breaking change to 0.9.0. |
| 0.8.4 | Reconcile provider identities, GAIA-MOIRAI-09-COHERENCE and the historical 0.7 receipt under GAIA-RELEASE-CLASS-0610. | Source, normalized package and fresh registry resolver each have an identified graph. Explain root/fuzz divergence and verify the shared Leto point type, typed plane offset and Consus-backed 3MF archive. |
| 0.8.5 | Isolate OpenFOAM test outputs and investigate nextest output handles (GAIA-040, GAIA-NEXTEST-PIPE). | Concurrent suites use distinct directories and clean up on assertion failure. Attribute and correct retained pipes, then rerun the full suite under the committed timeout with raw reports. |
| 0.8.6 | Qualify the seeded SDF mesher stream and parser harness (GAIA-SDF-STREAM-PIN, GAIA-FUZZ-TARGETS). | Compare the packaged Rand 0.8 stream with `main`, pin the approved fixture and verify figure regeneration. Confirm locked STL, OBJ and PLY fuzz targets run under the shared sanitizer workflow. |
| 0.8.7 | Enforce review, format and supply-chain gates (GAIA-JUDGE-GATE, GAIA-039, GAIA-008). | The exact-head judge and format failures block merge in a verified exercise. Hosted SemVer, `cargo deny` and dependency checks run in their intended scopes. |
| 0.8.8 | Implement the float-comparison guard and measure benchmark and example budgets (GAIA-016–020, GAIA-012). | Test the guard on real Clippy output, including suppression and budget-growth failures. Run checked benchmark and example smoke workloads, and record timing and allocation baselines for CSG, welding and topology. |
| 0.8.9 | Stage GAIA-003 module by module and design GAIA-027, GAIA-029 and GAIA-021 with consumers. | Start with render and channel code. Record the intentional f64 CDT/CSG boundary, enumerate residual `Real` uses, and test proposed checked signatures and error handling in downstream callers. |
| 0.9.0 | Cut the proposed API transition after the 0.8 exits. Complete GAIA-003 and land the approved checked predicate, ray/slab and NURBS contracts. | NaN/infinity are distinguishable from exact degeneracy, invalid/unrepresentable ray bounds from a genuine miss, and invalid weights from positive finite weights. Preserve public `Real` defaults, review exhaustive-match migrations and test shared provider types. Include breaking behavior or provider changes here only if reviewed and documented. |
| 0.9.1 | Qualify predicate and query behavior on the new surface. | Exact/reference corpora cover orientation and insphere, plus finite ray/slab and projection extremes. Prove finite signs and checked failures separately across f32/f64. |
| 0.9.2 | Qualify NURBS constructors, derivatives and tessellation. | Check analytical curves/surfaces, endpoint and repeated-knot behavior, typed rejection of nonfinite weights, and extreme-exponent derivatives against an independent oracle on the released Eunomia capabilities Gaia uses. |
| 0.9.3 | Qualify mesh topology, welding and arena/storage edges (GAIA-INDEX-EXPECT-INVARIANT). | Indexed and branded half-edge fixtures cover manifold incidence, stale keys, winding, watertightness, index limits and defined failures. Confirm cross-thread `GhostCell` safety with the applicable Miri tests (GAIA-007). |
| 0.9.4 | Qualify channel and volume meshing, CSG and supported refinement scope (GAIA-015). | Check volume/orientation and named patches for Venturi and branching meshes, positive tetrahedra, and CSG disjoint, touching and coplanar cases. Deliver constrained 3-D refinement/remeshing only with an accepted consumer contract or document the scope exclusion required by ADR 0010. |
| 0.9.5 | Qualify serialization and format interoperability. | Inventory each reader/writer direction. Check STL/OBJ/PLY round trips, external-reader 3MF and glTF/GLB, and semantic VTK/DXF/OpenFOAM output for the supported directions. Record precision loss and typed malformed-input outcomes by format. |
| 0.9.6 | Close performance and maintainability exits (GAIA-013, GAIA-RESCUE-QUEUE). | File-size and lint counts fall or justified cohesion exceptions are recorded. Recheck measured time, allocations and peak memory for representative CSG, welding, topology and volume workloads. Preserve discovered test coverage across module moves. |
| 0.9.7 | Close public examples, book and design records (GAIA-005/010/011/022, GAIA-ADR0008-PROVIDER-BOUND, GAIA-BOARD-ITEM-FORM). | Run doctests, warning-clean Rustdoc and book checks. Reconcile current provider bounds, public examples and legacy checklist entries with exact evidence. Record Edition 2024 (GAIA-014) from the manifest. |
| 0.9.8 | Rehearse standalone packaging and publish control. | Compare source, normalized package and new registry-only app. Record exact provider receipts, dependency identity, archive manifest, registry SemVer verdict, MSRV and `cargo publish --dry-run --locked`. Exercise the version-change workflow before authorizing a bump. |
| 0.9.9 | Rehearse real downstream workflows and pin the freeze proposal. | Collect exact-revision receipts for CFDrs mesh and named patches, Kwavers tetrahedral input, RITK surface/VTK or tractography and Metis mesh rendering. Resolve failures owned by Gaia and link independent rollout work from the consumer boards. |
| 1.0.0-beta.1 | Approve the freeze scope and run the supported public API and format matrix from the package. | Authority records stable paths, behavior and compatibility promises. Record the 0.9-to-1.0 migration, including public provider types and exhaustive matches. |
| 1.0.0-rc.1 | Run all applicable ADR 0010 and Atlas qualification exits on the exact RC. | Required CI, independent review, artifact and downstream receipts agree on the exact revision and package graph. Repeat with the next RC number when changes invalidate evidence. |
| 1.0.0 | Qualify stable metadata and package, approve the bump, then verify publication. | Stable-only version changes are reviewed against the RC. Verify tag, source and archive identity, registry checksum, Docs.rs and a fresh published-crate downstream run. |

### Atlas dependency and consumer order

| Boundary | Evidence Gaia needs |
| --- | --- |
| Public geometry and scalar providers | Leto `^0.55.0` supplies point/vector types, Eunomia `^0.13.6` supplies the scalar traits, and Aequitas `^0.12.0` supplies typed quantities for channel construction. Cross-check public types and trait identities in the normalized package with a consumer that also imports the providers. Review exposed types and bounds before adopting a new provider line. |
| Internal scheduling, allocation and archive | Record the released versions for Moirai Runtime `^0.12.1`, Mnemosyne Memory `^0.11.0` and its Arena dependency, Melinoe `^0.10.2`, and Consus ZIP `^0.5.0`. Test parallel/serial mesh invariants, storage lifetimes and 3MF ZIP/XML on the selected published graph. Document necessary target-specific or test-only graph differences. |
| Downstream and Atlas | Published provider graph → packaged Gaia candidate → representative consumer workflows → Gaia registry publication → consumer-owned pins and Atlas gitlink/evidence updates. [ADR 0010](docs/adr/0010-release-scope-1-0.md) assigns Ares contact geometry and full CFDrs/Kwavers migration to M-ecosystem. Candidate smoke evidence qualifies Gaia's contracts while the downstream releases proceed on their own boards. |

<a id="M-robustness"></a>
## M-robustness: exact-predicate and range correctness defects are repaired — needs: none
- exit: each item's acceptance oracle passes at head with renewed independent review; no open correctness item in the predicate surface.
<a id="M-seam"></a>
## M-seam: the `T: Scalar` precision contract completes — needs: none
- exit: zero internal `Real` sites outside the intentional f64 boundary, cast ratchets at zero, NURBS error variants typed and migration-documented.
<a id="M-coherence"></a>
## M-coherence: provider coherence and test hygiene hold — needs: none
- exit: fresh consumers resolve one coherent provider set, the suite exits without leaked pipes, no test shares a fixed temp path.

- [patch] The source lock selects Mnemosyne Arena 0.7.2 and Memory 0.10.2
  for the published Gaia 0.8 provider cohort.
<a id="M-gates"></a>
## M-gates: verification gates are mechanized — needs: none
- exit: doctests runnable, Miri covers the `unsafe` items, supply-chain/semver/float-comparison/bench budgets run in CI, unformatted code cannot reach main.
<a id="M-docs"></a>
## M-docs: the architecture is recorded and taught — needs: none
- exit: decided architecture has ADRs, the book derives the theory, refinement/remeshing delivered or declared a non-goal, checklist consolidated.
<a id="M-debt"></a>
## M-debt: file-size and lint debt burns down — needs: none
- exit: every source file at or under the 500-line target or a recorded cohesion exception; ratchet counts monotone decreasing.
<a id="M-1.0"></a>
## Milestone M-1.0 (1.0.0): stable geometry release (authority-gated) — needs: M-robustness, M-seam, M-coherence, M-gates, M-docs, M-debt
- exit: `cargo semver-checks`, publish dry-run, `cargo doc`, full nextest/doctest/Miri green, zero open correctness items. Veto: release authority sets the API-freeze contents; never forces `publish = true` without it.
<a id="M-ecosystem"></a>
## M-ecosystem: consumer-owned migrations (ares, CFDrs, kwavers) — needs: M-1.0
- exit: consumer receipts on their own boards; does not gate 1.0.
- ladder: [ADR 0010](docs/adr/0010-release-scope-1-0.md); every open item below carries exactly one `milestone:`.

<a id="GAIA-037"></a>
## GAIA-037 — Review the merged finite-range repairs (GAIA-032, GAIA-033, GAIA-034, GAIA-037) [patch]
- status: todo; priority: verification; milestone: M-robustness; needs: none
- outcome: the AABB-center (GAIA-032), perspective-depth (GAIA-033), perspective-quotient (GAIA-034) and plane-segment-parameter (GAIA-037) repairs merged without independent exact-head review, which the M-robustness exit requires. Each repair adds no widening, tolerance, dependency or public API change.
- acceptance: an independent judge posts a verdict per head with the cases each item names; findings are fixed forward. Heads: #182 `240a245` (GAIA-032), #183 `17068c5` (GAIA-033, GAIA-034), #185 `ba78874` (GAIA-037).
- cases GAIA-032: `tests/aabb_center_range.rs` singleton at MAX and positive-width extremes (f32, f64), ordinary, subnormal and inverted controls; the four regressions fail on 0.6.5 and the 0.6.6 source (oracle `scripts/regressions/check_aabb_center_oracle.py`); sampled full-point cost at most 26.66%/0.184 ns, residual f32 stream-axis 0.37 ns against a 0.20 ns baseline.
- cases GAIA-033: depth tests in `tests/projection_range_audit.rs`; near=2^512, far=2^513 gives -3/-2^514 and all 2095 dyadic near exponents map both endpoints and coefficients; ordinary coefficient bits and the existing rejection policy are unchanged.
- cases GAIA-034: `small_w_division_preserves_exact_values_and_signed_zero`, `nonzero_subnormal_perspective_divide_retains_representable_values` and `ordinary_ndc_and_nonfinite_components_keep_original_results` in the same file (w=2^-1074, clip=(w,2w,0,w) gives (1,2,0)); ordinary-caller cost (+0.76% to +4.88% by the author, 33-38% in one independent caller; `docs/verification/projection-range.md`); projection Miri coverage UNVERIFIED, the hosted job runs two GhostCell tests.
- cases GAIA-037: `tests/plane_segment_range_audit.rs` symmetric finite endpoints at native MAX give t=1/2, plus asymmetric, cancellation, subnormal, parallel and nonfinite controls; parallel test, finite-denominator division and clamp unchanged; cost in `docs/verification/plane-segment-range.md`.
- evidence (`9daa782`): #182 `a9f3dd3`, #183 `5eca6a6` and #185 `ea7411d` are merged ancestors of main; the three test files are in the tree; `CI` on main succeeds at `9daa782`; `gh pr view` shows zero reviews and `gh api .../statuses` zero statuses on each head.
- scope: `src/domain/geometry/aabb.rs`, `src/domain/geometry/plane.rs`, `src/application/render/transform.rs`, `tests/aabb_center_range.rs`, `tests/projection_range_audit.rs`, `tests/plane_segment_range_audit.rs`.
- next step: record verdicts for the named heads and replay the cases on current `main` under the [0.8.1 release checklist](CHECKLIST.md#stable-release-checklist). GAIA-038 owns the custom-zero-epsilon policy.
- basis: `9daa782f4ac78aa9e900e6cb6a5912d85713885d`

<a id="GAIA-JUDGE-GATE"></a>
## GAIA-JUDGE-GATE — Bind independent verdicts to merge [patch]
- status: todo; priority: verification; milestone: M-gates; needs: none
- outcome: a `judge-required` pull request cannot merge until an independent verdict succeeds on its exact head.
- acceptance: the pull-request workflow posts no success for a live `judge-required` label, branch protection requires the `judge` context, and a regression exercise proves auto-merge remains held until an independent status succeeds on the unchanged head.
- evidence (`8349d59e4ae48aa439293294cd1d842a57913246`): Gaia #251 carried `judge-required` and auto-rebase merged before any judge context existed; the later independent PASS matched the landed tree, so this is a merge-control escape rather than a code defect.
- scope: `.github/workflows/ci.yml`, repository required-check rules, and a workflow regression test.
- next step: implement the labeled/unlabeled status workflow, require `judge`, test the hold, then remove this block in its delivery PR.
- basis: `8349d59e4ae48aa439293294cd1d842a57913246`

<a id="GAIA-CI-LEAF-GATES"></a>
## GAIA-CI-LEAF-GATES — Gate the `gaia-cartesian` leaf and private-item doc links in CI [patch]
- status: todo
- priority: verification
- milestone: M-robustness
- needs: none
- outcome: hosted CI tests the independent leaf at its declared Rust 1.95 floor, includes it in the SemVer comparison, and fails a broken intra-doc link in a private item.
- evidence (`fd0d713`): `crates/gaia-cartesian/Cargo.toml:5` declares `rust-version = "1.95"` and the crate depends on `eunomia`; `.github/workflows/ci.yml` sets `RUST_TOOLCHAIN: 1.97.0` (:33), names only `package: gaia-mesh` in the SemVer job (:85) although the reusable workflow takes a comma-separated list, and runs `cargo doc` without `--document-private-items` (:178), so a dead link in a private item's doc exits 0 (gaia#261 round-3 case 1). The judge's local 1.95.0 run passed 5 tests, which is not hosted evidence. The stack-owned pre-push rustdoc stage runs `cargo doc --no-deps` without the flag too (atlas `6c1b720`, `scripts/git-hooks/pre-push:2111-2112`).
- acceptance: two hosted runs of the delivering PR, the first with a planted link to a nonexistent item in the `face_coordinate` doc and the second without it. In both, a job that prints `rustc -V` as 1.95 passes `cargo nextest run --locked -p gaia-cartesian`, and the SemVer job log lists `gaia-cartesian` and `gaia-mesh`; the first run's doc job fails with `unresolved link` and the second's passes. Outcomes and careless fixes are derived, unrun. Careless fixes it fails: a job labelled 1.95 that runs the 1.97 pin of `rust-toolchain.toml` (its `rustc -V` shows 1.97), a SemVer list without `gaia-cartesian`, and a doc flag that skips `gaia-cartesian` (the first run's doc job passes).
- scope: `.github/workflows/ci.yml`, and the `src/` Rustdoc that the private-item doc build reports.
- next step: run `cargo doc --workspace --locked --no-deps --all-features --document-private-items` with `RUSTDOCFLAGS=-D warnings` on an export of `main`, fix what it reports, then add the three CI changes.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`

<a id="GAIA-CHANGELOG-LEAF-RELEASE"></a>
## GAIA-CHANGELOG-LEAF-RELEASE — Record the released `gaia-cartesian` 0.1.0 under its own heading [patch]
- status: todo
- priority: verification
- milestone: M-robustness
- needs: none
- outcome: `CHANGELOG.md` lists the `gaia-cartesian` 0.1.0 addition under a dated release heading and keeps only unreleased changes under `[Unreleased]`.
- evidence (`fd0d713`): `CHANGELOG.md:7-10` holds the "Add the independent `gaia-cartesian` 0.1.0 package" entry under `## [Unreleased]` (:3), while crates.io lists 0.1.0 as created 2026-12-03T16:03:20Z (registry API). The `### Changed` entry at :14-15 (the `eunomia` dependency) is unreleased and stays. No gate in `.github`, `scripts`, `agents.md` or `CHECKLIST.md` reads the file (gaia#261 rounds 1-3).
- acceptance: (A) `awk '/^## \[/{u=($0 ~ /Unreleased/)} u' CHANGELOG.md | grep -c "independent .gaia-cartesian. 0.1.0"` prints 0 (1 at base); (B) `awk '/^## \[/{r=($0 ~ /0\.1\.0.*2026-12-03/)} r' CHANGELOG.md | grep -c "independent .gaia-cartesian. 0.1.0"` prints 1 (0 at base); (C) the window of (A) with `grep -c "converts axis counts and cell indices through"` prints 1. Leaving the entry fails (A); moving the `### Changed` entry along fails (C); a heading dated by the delivering PR instead of the registry fails (B). Each outcome was run on a scratch copy of the base file.
- scope: `CHANGELOG.md`.
- next step: move the entry; if the stack's commit-derived changelog replaces hand edits first, its output must pass the same three checks.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`

<a id="GAIA-038"></a>
## GAIA-038 — Zero-epsilon parallel rejection policy [patch]
- milestone: M-robustness.
- status: blocked; owner: unassigned; target: unassigned; priority: correctness.
- evidence: unit-normal x=0 plane, equal off-plane signed distances +1/+1
  or -1/-1, custom eps=0, f32/f64. Both unchanged 0.6.8 and GAIA-037 return
  Some(1) or Some(0), rather than parallel rejection: abs(0)<0 is false.
- contract: the default entry point documents None for parallel segments;
  establish the custom-zero-epsilon policy explicitly before a separate repair.
  Keep exact zero distinct from minimum-subnormal nonparallel crossings.
- scope: pre-existing finite-denominator behavior, intentionally preserved by
  GAIA-037. No fix or acceptance is claimed by its overflow recovery draft.

<a id="GAIA-035"></a>
## GAIA-035 — Finite triangle centroids and Newell normals (GAIA-036) [patch]
- status: todo; priority: correctness; milestone: M-robustness; needs: none
- outcome: `triangle_centroid` and `newell_normal` in `src/domain/geometry/normal.rs` return the representable result for finite inputs: finite equal large x coordinates give their exact mean, not infinity; translated finite coordinate-plane triangles give their exact unit normal, not NaN (f32, f64). Ordinary bits, nonfinite behavior and thresholds are unchanged.
- acceptance: `tests/normal_range_audit.rs` (20 tests), `tests/normal_determinant_regression.rs` (10) and `tests/normal_translation_regression.rs` (6) from `refs/pull/184/head` pass on a rebase onto current main, the ten determinant tests fail on the head before the repair (PR #184 body), and an independent exact-head review records no finding; the O3 f64 centroid regression 3.018 to 20.161 ns (`docs/verification/normal-range.md` in that ref) is removed or accepted by that review with its measurements recorded.
- evidence (`9daa782`): the earlier claim for this item was released by the stale-claim sweep on 2026-11-10; `git ls-remote origin refs/pull/184/head` resolves its head, and its tests, `src/domain/geometry/normal/expansion.rs` and the verification record are absent from main. Review of that head found no new correctness issue in verified scope; merge stayed held for centroid performance and resource acceptance. Holds: `gap_audit.md:32-35`, `CHECKLIST.md:15-19,35`.
- scope: `src/domain/geometry/normal.rs`, `gap_audit.md`, `CHECKLIST.md`.
- next step: qualify the centroid slice gaia#245 with paired performance evidence. For Newell, the recovery slice (`tests/normal_newell_range.rs`, re-filed from gaia#247) covers only sums that overflow: a distant polygon whose sums stay finite keeps its legacy rounding error, which the last slice corrects or this outcome is reworded to accept; a recovered sum with terms below the documented loss limit `eta / c^2` gives `None` or a misdirected normal for a nondegenerate polygon (`f32` `(MAX, 0, 0), (-MAX, 2^-141, 2^-140), (0, 0, 0)` gives `None`), and a finite sum whose length overflows gives the zero vector (`f32` `(a, 0, 0), (0, a, 0), (0, 0, a)` with `a = 1.75 * 2^63`), both left to the last slice likewise. With the recovery slice merged, resolve the scale budget, then review the accuracy bound for recovered normals and its test (kept at `refs/pull/250/head`) on the accepted recovery. Remaining from `refs/pull/246/head`: the determinant grid's loop-order permutations and totals -2 and -3, the shared-edge and double-wound cancellation polygons, the minimum-subnormal triangle, and the zero-height, ordinary, all-vertex-nonfinite and `triangle_normal` controls of its `tests/normal_determinant_regression.rs`, `tests/normal_translation_regression.rs` and `tests/normal_range_audit.rs`; `gap_audit.md`/`CHECKLIST.md` hold text and this block's deletion, with the centroid and Newell performance clause measured. Update the verification record with the resulting evidence.
- basis: `9daa782f4ac78aa9e900e6cb6a5912d85713885d`

<a id="GAIA-CARTESIAN-CELL-RANGE"></a>
## GAIA-CARTESIAN-CELL-RANGE — Define `CartesianGrid::crossing` outside the grid [major]
- status: todo
- priority: correctness
- milestone: M-robustness
- needs: none
- outcome: `CartesianGrid::crossing` no longer reports a plausible face for a cell outside its grid, and the `face_coordinate` Rustdoc states the conversion rule exactly. Recommended, veto point for release authority: `crossing` returns `Option<FaceCrossing>`, `None` for such a cell, a break of `gaia-cartesian` 0.1.0 that the next 0.x minor carries.
- evidence (`fd0d713`): `cartesian.rs:96-97` says "The cell must be inside this grid" and `crossing` (:100) runs `crossing_in_cell::<true>`, which wraps the face index with `wrapping_add` (`crossing.rs:47-48`). The gaia#261 round-3 verdict (point 8) probed a 4 by 4 by 4 grid of spacing 1.0: cell `usize::MAX` with a positive direction returns axis 0, coordinate 0.0, distance 0.0; with a negative direction it passes `usize::MAX` (coordinate 2^64); cell 10 gives coordinate 11.0. `cartesian.rs:119` reads "to the nearest binary64 value above that", which leaves out the tie rule at midpoints such as 2^53 + 1 (derived). Hyperion (origin/main `caf91da`) calls `grid.crossing(` at `crates/hyperion-photon-mc/src/transport.rs:223`.
- acceptance: `cargo nextest run -p gaia-cartesian --test cartesian`, also with `--release`, with new `crossing_rejects_cells_outside_the_grid` on `try_new([4, 4, 4], [1.0; 3])`: `crossing([0.5; 3], d, c)` is the rejection (`None` if recommended) for `d` +x with `c` in `[usize::MAX, 0, 0]` and `[10, 0, 0]`, `d` -x with `c` = `[usize::MAX, 0, 0]`, `d` +y with `c` = `[0, usize::MAX, 0]`, and `d` +z with `c` = `[0, 0, usize::MAX]`; `crossing([3.5, 0.5, 0.5], [1.0, 0.0, 0.0], [3, 0, 0])` keeps axis 0, coordinate 4.0, distance 0.5; `grep -c "ties to even" crates/gaia-cartesian/src/cartesian.rs` prints at least 1 (0 at base). Expected values and the careless fixes are derived, unrun. Careless fixes it fails: `saturating_add` for `wrapping_add` (cell 10 and `usize::MAX` still return a coordinate), a `debug_assert!` (the `--release` run still wraps), a check on x and y only (the z case), a check on the positive direction only (the -x case).
- scope: `crates/gaia-cartesian/src/cartesian.rs`, `crates/gaia-cartesian/src/cartesian/crossing.rs`, `crates/gaia-cartesian/tests/cartesian.rs`, `docs/adr/`, `CHANGELOG.md`, and Hyperion's `gaia-cartesian` call sites (stack co-evolution sweep).
- next step: draft the ADR (Proposed, recommended signature, rejected alternatives) with the Hyperion migration note first; then the failing test, the check against `self.shape` in `CartesianGrid::crossing`, the `[major]` CHANGELOG entry, and the Hyperion call-site update in the same co-evolution unit.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`

<a id="GAIA-BASIS-FINITE-RANGE"></a>
## GAIA-BASIS-FINITE-RANGE — Keep `PlaneBasis::from_points_centroid` finite for finite polygons [patch]
- status: todo
- priority: correctness
- milestone: M-robustness
- needs: none
- outcome: for a finite polygon whose vertex sum overflows, `from_points_centroid` returns the representable mean as its origin, and it returns the recovered normal for one whose Newell sums overflow, as `triangle_centroid` and `newell_normal` now do; ordinary results keep their bits.
- evidence (`fd0d713`, derived by reading, not run): `basis.rs:104-109` sums raw `p.coords` and scales by `1 / n`, so three finite `f64` vertices with z = 2^1023 give a sum of +inf (2^1023 + 2^1023 exceeds `f64::MAX`) and `origin.z` of +inf, which `project` turns nonfinite; the gaia#255 review-1 verdict found no test of this caller's overflow path, and `basis.rs:221` and `:242` test only a 2 by 1 rectangle and a collinear loop.
- acceptance: one generic test in `basis.rs` for `f32` (side 2^70, height 2^127) and `f64` (side 2^520, height 2^1023), `tip = side + side * EPSILON`. (1) Vertices `(0,0,0), (side,side,0), (side,tip,0)` give `Some` with `normal == (0,0,1)`, `u == (1,0,0)`, `v == (0,1,0)` exactly (passes at `fd0d713`, pins the recovery through this caller). (2) Vertices `(0,0,height), (1,0,height), (0,1,height)` give `origin.z == height` and `origin.x == 1 / 3` exactly; fails at `fd0d713` on `origin.z`. (3) For `(0.1,0.2,0.3), (0.7,0.11,0.13), (0.3,0.9,0.5)` each origin component has the bits of the legacy `(0 + a + b + c) * (1 / 3)`, which rejects dividing each coordinate by `n` before summing (Python emulation of IEEE rounding, run at authoring: the divide-first form differs from the legacy form on `f64` axis 0 and `f32` axis 1).
- scope: `src/application/csg/coplanar/basis.rs`, `src/domain/geometry/normal.rs` (extend the finite-mean recovery behind `triangle_centroid` to n vertices; add no second routine).
- next step: add the three tests and confirm (2) fails, then generalize the recovery in `normal.rs` and call it from `from_points_centroid`.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`

<a id="GAIA-NEWELL-F64-LEG"></a>
## GAIA-NEWELL-F64-LEG — Make the `f64` recovery fixtures kill the E01 and E03 mutants [patch]
- status: todo
- priority: verification
- milestone: M-robustness
- needs: none
- outcome: `tests/normal_newell_range.rs` fails in `overflowing_products_and_differences_are_scaled` on its `f64` calls under mutant E01 (`add_product` drops the fused product residual, `expansion.rs:32`) and under mutant E03 (the larger factor always takes `shrink * shrink`, `expansion.rs:23-26`), as it does on its `f32` calls (at `fd0d713` the `f32` call is `tests/normal_newell_range.rs:269`, root 2^64 and grain 2^5; the `f64` call is `:273`, root 2^512 and grain 2^60).
- evidence: gaia#255 review 2 rebuilt E03 at f7149e0 (`git diff --quiet f7149e0 fd0d713 -- src tests` exits 0): it fails the `f32` call and passes every `f64` test, because `fine / 2 = 2^59 + 2^7` scaled by `2^-1030` keeps its last bit. Review 1 built E01 at 7cd5168, not rebuilt since: its `f64` probe fails the subloop and triangle tests but passes the overflow test. Review 1 derived that at `root = 2^512` the bit is lost only for `grain <= 2^8` while the lost area reaches the `f64` tolerance only for `grain >= 2^12`, and that a remedy needs a different `root` as well.
- acceptance: `cargo nextest run -p gaia-mesh --test normal_newell_range` on a scratch copy with the `f32` calls removed fails `overflowing_products_and_differences_are_scaled` under E01 and under E03 separately, and passes unmutated; the committed file passes unmutated for both types. The current `f64` call does not meet this (E03 passes every `f64` test per review 2; E01's overflow leg passes per review 1). Careless fixes it fails (derived from review 1, unrun): a `grain` change at `root = 2^512` alone, and a doc-only qualification of the fixture.
- scope: `tests/normal_newell_range.rs`.
- next step: rebuild E01 and E03 on the `f64`-only copy at `fd0d713` and record which tests fail; then search `(root, grain)` jointly, or a loops shape whose second factor is independent of `fine`. If a bounded joint search finds no `f64` fixture, record the search and its bound in the fixture doc and move the `f64` clause to `gap_audit.md`; do not close the item on a `grain` search alone.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`

<a id="GAIA-NEWELL-BOUND-COUNT"></a>
## GAIA-NEWELL-BOUND-COUNT — State the counting step beside the `16 (n - 2) eta` bound [patch]
- status: todo
- priority: verification
- milestone: M-robustness
- needs: none
- outcome: the Rustdoc of `newell_normal` derives its `16 (n - 2) eta` expansion bound from per-call error counts instead of asserting it.
- evidence (`fd0d713`): `normal.rs:192` states "each expansion is within `16 (n - 2) eta` of `c^2 S`" and `expansion.rs:15-16` "within two least subnormals" per call; no text counts the calls. gaia#255 review 1 (section (a)) derived the count: each `add_product` call is within `2 eta` (the scaled larger factor loses at most one least subnormal, the fused residual at most one more), with 8 calls per axis and fan triangle (4 pairings, 2 products) and `n - 2` triangles. The exact-oracle property test that review also asked for belongs to the accuracy-bound step of GAIA-035.
- acceptance: `grep -n -B8 -A8 "16 (n - 2) eta" src/domain/geometry/normal.rs` prints a line containing `8 calls` and a line containing `2 eta` (neither at base), and `cargo doc -p gaia-mesh --no-deps` with `RUSTDOCFLAGS=-D warnings` stays clean. Restating `16 (n - 2) eta` alone, or putting the count in `expansion.rs` only, prints no such line (the grep outcomes were run on scratch copies of `normal.rs` at `fd0d713`; the `cargo doc` clause is unrun).
- scope: `src/domain/geometry/normal.rs`.
- next step: add the counting sentence from the review-1 derivation beside the bound.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`

<a id="GAIA-TEST-HARNESS"></a>
## GAIA-TEST-HARNESS — Consolidate the 14 integration-test binaries into one harness [patch]
- status: todo
- priority: tightening
- milestone: M-robustness
- needs: none
- outcome: the 14 files of `tests/` link as one integration-test binary, `tests/regressions/main.rs` with one module per old file, and no test is lost or skipped.
- evidence (`fd0d713`): `tests/` holds `aabb_center_range`, `csg_regressions`, `diag_cube_cube`, `fuzz_entry_points`, `module_reachability`, `normal_newell_range`, `normal_range_audit`, `plane_segment_range_audit`, `predicate_range`, `predicate_range_properties`, `projection_range_audit`, `ray_finite_ties`, `ray_overflow_classification` and `ray_slab_regressions` (`.rs`), plus `tests/support`. Cargo compiles each `tests/*.rs` as its own crate and a `tests/<dir>/main.rs` as one target named for the directory (Cargo Book, "Cargo Targets" and "Package Layout", read 2026-12-04); `Cargo.toml` sets neither `autotests` nor `[[test]]`. Source: gaia#247 verdict 1 (judge 1428) F6, carried by gaia#254 review F5. The instruction file lists the integration-binary count among its lint-floor classes; atlas `atlas-conformance.py` at 6c1b720 has no counter for it.
- acceptance: record before (at `fd0d713`) and after: (a) the last `::` segment of every test path in `cargo nextest list -p gaia-mesh`, sorted and not deduplicated, is identical; (b) `cargo nextest run -p gaia-mesh --no-fail-fast` reports equal passed and skipped counts; (c) `ls tests/*.rs` prints nothing and `tests/regressions/main.rs` is the only `main.rs` under `tests/`. Careless fixes it fails (derived, unrun): `#[ignore]` on a test (skipped count rises), deleting one (passed count falls, names differ), and adding `main.rs` beside the 14 files (c).
- scope: `tests/`, and every citation of a moved path: `gap_audit.md:7`, `fuzz/fuzz_targets/fuzz_read_stl.rs:12`, the `tests/<file>.rs` citations in `backlog.md` (grep `tests/`).
- next step: `git mv` each file to `tests/regressions/<same name>.rs`, add `main.rs` declaring the 14 modules, change `include!("support/predicate_range.rs")` to `include!("../support/predicate_range.rs")` (`tests/support` holds standalone drivers that `scripts/regressions/run_predicate_range_probe.py:34` and `check_ray_interval_oracle.py:3` read, and stays), move the inner attributes at `diag_cube_cube.rs:3` and `plane_segment_range_audit.rs:2` with their modules (they then scope to the module), update the citations, then diff the name lists.
- basis: `fd0d713dfcf358b6adc4f6daf7e42503e0f2da1e`

<a id="GAIA-029"></a>
## GAIA-029 — Specify checked ray/slab range and invalid bounds [minor]
- milestone: M-robustness.
- status: blocked; owner: unclaimed; priority: correctness.
- outcome: A checked contract distinguishes an actual miss from an
  unrepresentable distance or invalid NaN box bound.
- evidence: A ray from MAX toward -MAX reaches a finite point at distance
  2*MAX, outside either native scalar range; legacy results contain infinity.
  Public Aabb fields accept NaN without a construction error. The current
  Option interval cannot distinguish range failure from an actual miss.
- boundary: GAIA-028 repairs representable arithmetic and existing empty/half-line
  semantics only. It does not add an error variant, panic, widening policy or
  claim exact correctly rounded results for every slab calculation.
- next: Select/version a checked API and audit callers before changing the
  legacy overflow/invalid-input result contract. Do not classify overflow as
  an ordinary miss merely to make returned values finite.

<a id="GAIA-027"></a>
## GAIA-027 — Specify invalid predicate inputs [minor]
- milestone: M-robustness.
- status: blocked; owner: unclaimed; priority: correctness.
- outcome: Invalid/nonfinite input is distinguished from exact degeneracy.
- scope: Orientation::from_det, Sign::from_exact_f64 and predicate callers.
- evidence: Both public converters map NaN to the zero variant; their three-way
  result types cannot represent invalid input. No explicit checked contract exists.
- boundary: GAIA-026 repairs finite inputs only. Nonfinite coordinates still
  execute the same expansion calls and converters; no error variant, new panic,
  return type, tolerance or precondition is silently introduced.
- next: Select the public invalid-input contract, classify/version the change,
  and audit caller handling with explicit NaN/infinity computed-value tests.

Shared state and ownership board for `gaia-mesh` (import path `gaia`).
This board is the ordered queue of open work. GAIA-022 reconciles the legacy
execution records with this queue. `CHECKLIST.md` records release evidence.

Schema per item: **outcome**, **priority**, **needs**, **scope**,
**acceptance oracle**, and **next step**; audited items also record **basis**.

Seeded 2026-08-20 by the Atlas gap audit (`atlas-gap-audit`) at
`4980732`. Every item cites the evidence that opened it.

Triage order: correctness → architecture → verification → tightening → feature.


<a id="GAIA-MOIRAI-09-COHERENCE"></a>
## GAIA-MOIRAI-09-COHERENCE — Verify current provider compatibility [patch]
- status: todo; priority: correctness; milestone: M-coherence; needs: none
- outcome: fresh Gaia and Metis consumers resolve one coherent Moirai provider identity through the existing internal scheduling API; Moirai types stay out of Gaia's public fields, signatures, bounds, aliases and re-exports.
- acceptance: at current main (a) a fresh consumer crate that depends on the packaged `gaia-mesh` runs `cargo generate-lockfile`, and its `Cargo.lock` holds one `moirai-runtime` entry and every `moirai-*` entry shares one version and one source (M-coherence exit), (b) `cargo package --locked` and (c) `cargo publish --dry-run --locked` pass in this repository; a second version or source in (a), or a failed command, is the defect.
- evidence (`9daa782`): from tracked files only; no cargo command has run for this item. `Cargo.lock` lists twelve `moirai-*` packages (async, async-macros, core, executor, pal, parallel, quic, runtime, scheduler, sync, transport, utils), all 0.12.0 from `Moirai.git#9e78bb77`; `Cargo.toml:82` and `:88` both require `moirai-runtime` 0.12.0 (PRs #191, #205). The 0.10.0 candidate and its receipts (Gaia 0.6.2, PR #176) are superseded: `git show e8ee1d2:backlog.md`.
- scope: the two `moirai-runtime` lines in `Cargo.toml` and the twelve-package `moirai-*` cohort in `Cargo.lock`.
- next step: run (a) to (c); delete this block citing the run if they pass, otherwise repair. Downstream Metis verification stays on its owner's board.
- basis: `9daa782f4ac78aa9e900e6cb6a5912d85713885d`

<a id="GAIA-NEXTEST-PIPE"></a>
## GAIA-NEXTEST-PIPE — Explain retained test output pipes [patch]
- milestone: M-coherence.
- status: todo
- priority: verification
- outcome: Every completed test releases its actual output handles.
- scope: Reproduce the unchanged suite's process and output-handle lifetimes.
- acceptance: Identify the owning process/handle and verify the original full suite exits without leaked output pipes; retain all computed assertions and deadlines.
- basis: Two provider-candidate runs pass 1,159 values but report one leak in different tests; focused reproduction and the preceding baseline exit cleanly.
- additional evidence: the GAIA-024 repair passes 1,166 values but once flags
  `cylinder_through_torus_union`; subsequent focused/full repeats exit cleanly.
- bounded evidence: 20 focused repetitions and eight full main-branch suites
  (1159 passes/one skip each) report no leak under unchanged capture/budgets.
  Read-only process/pipe snapshots are preserved; no owning writer/cause or
  production fix is established. These clean runs do not close this item.
- review recurrence: In the original #182 review, the independent native run reports
  1224 passes/one skip and one LEAK for
  `application::csg::coplanar::operations::tests::coplanar_buffers_preserve_packed_triangle_order`
  with exit zero. Preserve the raw report; ownership/cause remains unresolved.
  The component repair's local rerun has the same computed passes and no leak
  line; that observation does not close this item or certify the suite clean.
- next: Capture process/handle evidence around an actual reported leak, then correct the identified owner.


---

<a id="GAIA-003"></a>
## GAIA-003 — Collapse the `Real` alias onto the `Scalar` seam
- status: todo
- priority: architecture
- milestone: M-seam
- needs: none; the predicate seam landed in PR #73 / ADR 0005.
- outcome: `T: Scalar` is the internal precision contract; `Real` remains only as the public default type parameter.
- acceptance: `git grep -w Real -- src` reports no internal site outside the intentional `f64` boundary, which ADR 0007 names as "the CDT and CSG arrangement backends" at the exact-predicate boundary, and no workspace cast `allow` remains; each slice migrates one module family, updates its callers and passes its gate.
- evidence (`9daa782`): 722 `Real` hits in 106 `src/` files (`domain/core/constants.rs` 61, `render/camera.rs` 35, `channel/branching.rs` 31, `channel/venturi.rs` 26, `csg/coplanar/operations.rs` 24), from 848 initially. The `Cargo.toml` comment states 0 production cast sites (not re-measured) and keeps `cast_precision_loss = "allow"` for non-library targets. Delivery narrative: `git show e8ee1d2:backlog.md`.
- scope: `src/domain/core/scalar.rs` and its consumer modules; preserve public defaults. Index-to-float conversion uses eunomia `FloatElement::from_count` and `from_integer`; `Scalar` carries no conversion methods (GAIA-COUNT-CONV-001).
- next step: migrate `render/camera.rs`, then `channel/`, one family per slice; the CDT and CSG arrangement backends stay at `f64` per ADR 0007 and are excluded by path. ADR 0007 does not list those paths: `.to_f64()` occurs in `csg` and `delaunay` only in `arrangement/planar.rs` (8), `clip/polygon2d/geometry.rs` (2) and `dim3/lattice.rs` (13), and ADR 0005 makes the predicate wrappers generic over `T`, so the first slice records the path list in an ADR 0007 revision note.
- basis: `9daa782f4ac78aa9e900e6cb6a5912d85713885d`

---

<a id="GAIA-005"></a>
## GAIA-005 — Retire the 39 ignored doctests
- milestone: M-gates.

- **Outcome**: the public API's documented examples compile and run, so
  `cargo test --doc` is a real contract gate instead of covering 8 of 47
  examples.
- **Scope**: the 36 ```` ```rust,ignore ```` and 3 ```` ```ignore ```` fences
  across `src/`. Non-goals: ```` ```text ```` diagram blocks (97 of them),
  which are prose, not examples.
- **Acceptance oracle**: `rg -c '```rust,ignore|```ignore' src` reaches 0, or
  each surviving `ignore` is converted to `no_run` / `compile_fail` with a
  stated reason; `cargo test --doc --all-features` reports a runnable count
  matching the public item count in the touched modules.
- **Dependencies**: none. Burns down per module.
- **Risk / change class**: [verification] [docs] [patch] — M.
- **Status**: todo. **Owner**: unclaimed.

Evidence: 36 `rust,ignore` + 3 `ignore` fences vs 4 `rust` + 1 `no_run`;
`CHECKLIST.md` Phase 52 records "All eight runnable doctests pass; 39
additional doctests remain intentionally ignored". Examples that never compile
rot silently — `src/lib.rs:12-19` and `src/domain/core/scalar.rs:46-52` are
both `rust,ignore`.

---

<a id="GAIA-007"></a>
## GAIA-007 — Miri gate for the GhostCell `Send`/`Sync` impls
- milestone: M-gates.

- **Outcome**: the crate's only two `unsafe` items are covered by the
  verification the deeper-gate rule requires for reachable unsafe.
- **Scope**: `src/infrastructure/permission/cell.rs:34` and `:40`;
  a `miri` job in `.github/workflows/ci.yml` under a nightly verification
  toolchain, with the pinned build toolchain unchanged.
- **Acceptance oracle**: `cargo +nightly miri nextest run` (or `miri test`
  over the permission and half-edge modules) is green in CI and covers a test
  that exercises branded aliasing across threads, not only construction.
- **Dependencies**: none.
- **Risk / change class**: [verification] [patch] — S.
- **Status**: todo. Delivered Phase 14 (2026-09-29): two cross-thread tests added to `cell.rs` (Send/Sync theorems documented inline); `miri` CI job added under nightly toolchain with `-Zmiri-strict-provenance`. **Owner**: root.

Evidence: `rg 'unsafe ' src` returns exactly `cell.rs:34` and `cell.rs:40`
(`unsafe impl Send`/`Sync` for `GhostCell`); `.github/workflows/ci.yml` now
includes a `miri` job targeting `infrastructure::permission::cell::tests`.

---

<a id="GAIA-008"></a>
## GAIA-008 — Supply-chain and semver gates
- milestone: M-gates.

- **Outcome**: CI enforces the checks the stack's engineering gates require for
  a published crate: advisory/licence/ban scanning, unused-dependency
  detection, and public-surface semver classification.
- **Scope**: `.github/workflows/ci.yml`, plus a `deny.toml`. Non-goals:
  changing the dependency set; the gates report first, remediation is its own
  item.
- **Acceptance oracle**: `cargo deny check`, `cargo machete`, and
  `cargo semver-checks check-release` run in CI; the semver job is required on
  any PR touching `pub` surface and gates `rust-release.yml`.
- **Dependencies**: none.
- **Risk / change class**: [verification] [security] [patch] — M.
- **Status**: todo. **Owner**: unclaimed.

Evidence: `.github/workflows/ci.yml` job `gate` has exactly five steps (fmt,
clippy, nextest, doctests, doc). `CHECKLIST.md` records semver comparisons run
by hand ("196 checks passed, 57 skipped") — a manual sequence performed more
than twice is a mechanization defect.

Progress (Phase 29, 2026-10-02):
- Added root `deny.toml` with RustSec advisories, license policy, crate-ban, and source-policy defaults for Gaia's dependency surface.
- Wired `cargo deny check` and `cargo machete` into `.github/workflows/ci.yml` so the main verification job now enforces supply-chain and unused-dependency gates alongside fmt/clippy/tests/docs.

---

<a id="GAIA-010"></a>
## GAIA-010 — Retroactive ADRs for the decided architecture
- milestone: M-docs.

- **Outcome**: the decisions the README already presents as settled have
  records, so a cold-start agent finds them by index instead of by prose.
- **Scope**: `docs/adr/`, `docs/adr/README.md` (generated by
  `scripts/adr-index.py`). Candidate subjects, each an as-built Accepted ADR
  grounded strictly in current code: the GhostCell brand + slotmap topology
  seam; the `Scalar` sealed-trait precision seam and the `Real` default; the
  exact-predicate boundary and where exactness ends (GWN); the CSG operand
  normalization band `0.5..=10.0`; the GAIA-LINT-1 ratchet as the conformance
  policy. Non-goals: inventing rationale — backfill is trigger-driven, one ADR
  per item that touches its scope, never a speculative sweep.
- **Acceptance oracle**: each new ADR cites its board item and the code it
  describes; `python scripts/adr-index.py check` passes; no ADR restates a
  README paragraph without naming the rejected alternative.
- **Dependencies**: GAIA-003 carries the remaining precision candidate; the
  predicate boundary and GWN band landed as ADRs 0005 and 0004.
- **Risk / change class**: [docs] [patch] — M.
- **Status**: todo. **Owner**: unclaimed.

Evidence: `docs/adr/README.md` indexes five ADRs (0001 channel-path validation,
0002 boundary quality criteria, 0003 indexed CSG repair modules, 0004 GWN
thresholds, 0005 predicate boundary) for a 73 214-line kernel whose README § Core
Architecture presents six distinct architectural decisions as settled.

---

<a id="GAIA-011"></a>
## GAIA-011 — Domain book: teach the geometry, not only the contract
- milestone: M-docs.

- **Outcome**: the book teaches robust computational geometry from the ground
  up — exact predicate arithmetic, the Delaunay empty-circumsphere property
  and Ruppert termination, winding-number membership, manifold/Euler
  invariants — and then maps gaia's abstractions onto that theory. The current
  contract and gallery chapters stay; they become the applied layer.
- **Scope**: `docs/book/SUMMARY.md` and new chapters. Non-goals: migrating
  `CHECKLIST.md` status prose into the book; figures stay generated by
  `src/bin/book_mesh_gallery`, never hand-assembled.
- **Acceptance oracle**: `mdbook test` passes with runnable samples in each new
  chapter; each theory chapter cites a resolved primary reference (Shewchuk
  1997 for the predicates, Ruppert 1995 for refinement, Jacobson et al. for the
  generalized winding number) with a locator, and states its domain of
  validity.
- **Dependencies**: none; the GWN band decision is recorded in ADR 0004.
- **Risk / change class**: [docs] [patch] — L.
- **Status**: todo. **Owner**: unclaimed.

Evidence: `docs/book/SUMMARY.md` lists six chapters totalling 289 lines —
mesh-generation contract, Atlas ownership, gallery, two figure manifests, and
watertightness diagnostics. All describe what gaia guarantees; none derives
why the algorithms hold.

---

<a id="GAIA-012"></a>
## GAIA-012 — Benchmark and example runtime budgets
- milestone: M-gates.

- **Outcome**: the three criterion benches and the CI-safe examples carry
  enforced finite budgets, so a performance regression fails a gate instead of
  being noticed by hand.
- **Scope**: `.github/workflows/ci.yml`, `benches/{csg_performance,
  hex_to_tet_performance, tpms_performance}.rs`. Non-goals: adding benches;
  changing bench workloads to fit a budget (that is instrument tuning).
- **Acceptance oracle**: CI smoke-runs the bench binaries in single-iteration
  mode (`cargo test --benches` / criterion `--test`) inside the committed
  30 s nextest budget, and the CI-safe examples run within it; a committed
  per-binary wall-clock bound exists for full timing runs.
- **Dependencies**: GAIA-006 (example targets must exist before they can be
  budgeted).
- **Risk / change class**: [perf] [verification] [patch] — S.
- **Status**: todo. **Owner**: unclaimed.

Evidence: `.config/nextest.toml` budgets tests only; `.github/workflows/ci.yml`
never invokes a bench or example target beyond `clippy --all-targets`
type-checking, so no bench body has ever been executed by a gate.

---

<a id="GAIA-013"></a>
## GAIA-013 — GAIA-LINT-1 ratchet burn-down and file-size debt
- status: todo
- priority: tightening
- milestone: M-debt
- needs: none
- outcome: the allow entries under `[workspace.lints.clippy]` in `Cargo.toml` are deleted as their counts reach zero, and every `src/` file is at most 500 lines or carries a recorded cohesion exception (ADR 0003 owns CSG repair module ownership).
- acceptance: each increment lowers at least one measured count (allow entries, `cargo clippy --all-targets --all-features -- --force-warn clippy::too_many_lines` emissions, `src/` files over 500 lines) and raises none; an increment that deletes an allow line shows its zero emission count from that command.
- evidence (`9daa782`): 19 `src/` files exceed 500 lines (largest: `csg/arrangement/adversarial_tests.rs` 2312, `csg/arrangement/tests.rs` 1064, `csg/boolean/indexed_tests.rs` 1045, `domain/geometry/predicates.rs` 788). `Cargo.toml` keeps `cast_precision_loss = "allow"` and `too_many_lines = "allow"` with comments that state 0; the clippy emission counts were not re-measured, and the earlier "58 emissions" and "two `unwrap_used` sites" are superseded (`unwrap_used = "deny"`). Delivery narrative: `git show e8ee1d2:backlog.md`.
- scope: `Cargo.toml` `[workspace.lints.clippy]` and the over-500-line files. Non-goal: slicing that breaks domain cohesion.
- next step: run the force-warn command and delete each `allow` whose count is 0, then split `predicates.rs`, `csg/coplanar/operations.rs` and `csg/arrangement/patch.rs` by operation family. GAIA-003 retires the `cast_precision_loss` allow.
- basis: `9daa782f4ac78aa9e900e6cb6a5912d85713885d`

---

<a id="GAIA-014"></a>
## GAIA-014 — Edition 2024
- milestone: M-debt.
- **Outcome**: the crate builds on edition 2024, gaining
  `unsafe_op_in_unsafe_fn`, let-chains, and the current resolver behaviour the
  stack's other members already assume.
- **Scope**: `Cargo.toml` `edition`, plus whatever `cargo fix --edition`
  surfaces. Non-goals: raising the pinned toolchain (1.97.0 already supports
  it).
- **Acceptance oracle**: `cargo clippy --all-targets --all-features -- -D
  warnings` and the full nextest suite pass on edition 2024 with no new
  ratchet entries; `manual_let_else` (51 allowed) drops as let-chains land.
- **Dependencies**: none.
- **Risk / change class**: [patch] — M.
- **Status**: todo. Delivered with GAIA-013 / Phase 13. **Owner**: root.

Evidence: delivered with [GAIA-013](#GAIA-013): the manifest now uses edition
2024 and resolver 3 with the pinned Rust 1.97.0 toolchain. Strict all-target
Clippy and the full nextest suite pass.

---

<a id="GAIA-015"></a>
## GAIA-015 — Constrained 3-D refinement and remeshing (carried forward)
- milestone: M-docs.

- **Outcome**: the two P1 capability gaps the repo's own 2026-08-04 audit
  recorded are either delivered behind a consumer-driven acceptance contract or
  explicitly declared out of scope in the README so no reader infers them.
- **Scope**: `docs/mesh_library_gap_audit.md` rows "3-D constrained
  refinement" and "Remeshing/repair"; `src/application/delaunay/dim3/`.
  Non-goals: adding a public refinement API before the predicate contract,
  sizing-field contract, feature-protection criteria, and termination gates
  are specified — that gate is already recorded in `CHECKLIST.md` Phase 52.
- **Acceptance oracle**: either a sizing-field + radius-edge refinement loop
  with a proven termination bound and a boundary-feature protection test, or a
  README scope statement naming both as non-goals with the consumer driver
  that would reopen them.
- **Dependencies**: none — the predicate contract landed with GAIA-002
  (PR #73).
- **Risk / change class**: [arch] [minor] — L.
- **Status**: todo. **Owner**: unclaimed.

Evidence: re-verified 2026-08-20 against the current tree —
`rg -li 'remesh|decimat|advancing_front|SizingField' src` returns zero files;
`sliver` appears only in CSG fragment classification and quality *measurement*,
never in an optimization pass. The audit's finding still holds.

---

<a id="GAIA-016"></a>
## GAIA-016 — Pin exact floating-point test values
- milestone: M-gates.
- Status: todo. Delivered Phase 13 (test assertions) + Phase 17 (full discharge). `float_cmp = "allow"` removed from ratchet; 5 production sites carry `#[expect]` with documented reasons (tie-breaking, identity check, edge guard, convex hull pivot); test-code sites covered by `#![cfg_attr(test, expect(clippy::float_cmp))]` in lib.rs. Count: 44 → 25 (P13) → 0 (P17). **Owner**: root.
- priority: verification

<a id="GAIA-017"></a>
## GAIA-017 — Parse float-comparison diagnostics
- milestone: M-gates.
- Status: todo; priority: P1; integrator: unclaimed; last-update: 2026-09-24.

- outcome: Cargo JSON diagnostics become validated records with workspace-local
  source and macro-expansion chains.
- priority: verification
- needs: GAIA-016
- scope: `scripts/float_cmp_diagnostics.py` and focused tests.
- acceptance: malformed messages fail closed; external packages are excluded;
  local absolute, relative, generated, and expanded sources have exact tests.
- basis: `34f0229`
- next: implement the parser and its value-semantic tests under 400 changed lines.

<a id="GAIA-018"></a>
## GAIA-018 — Reject hidden float-comparison diagnostics
- milestone: M-gates.
- Status: todo; priority: P1; integrator: unclaimed; last-update: 2026-09-24.

- outcome: Rust lint attributes cannot conceal the measured diagnostic class.
- priority: verification
- needs: GAIA-016
- scope: `scripts/float_cmp_suppressions.py` and focused tests.
- acceptance: comments and strings are ignored; broad allows and non-local
  `float_cmp` suppression are rejected; narrow item expectations are accepted.
- basis: `34f0229`
- next: implement the scanner and adversarial lexical cases under 400 lines.

<a id="GAIA-019"></a>
## GAIA-019 — Enforce the float-comparison ceiling
- milestone: M-gates.
- Status: todo; priority: P1; integrator: unclaimed; last-update: 2026-09-24.

- outcome: the manifest ceiling is machine-checked against diagnostics and its
  accepted base value.
- priority: verification
- needs: GAIA-017, GAIA-018
- scope: `scripts/float_cmp_budget.py` manifest, base, and count rules plus tests.
- acceptance: missing, duplicate, malformed, or raised ceilings fail; 44
  emissions pass and 45 fail; shallow-history base resolution is tested.
- basis: `34f0229`
- next: implement the pure budget rules and CLI-free tests under 400 lines.

<a id="GAIA-020"></a>
## GAIA-020 — Gate float-comparison growth in CI
- milestone: M-gates.
- Status: todo; priority: P1; integrator: unclaimed; last-update: 2026-09-24.

- outcome: the repository gate runs strict Clippy once and rejects diagnostic or
  suppression growth on pull requests and main.
- priority: verification
- needs: GAIA-019
- scope: `.github/workflows/ci.yml`, Cargo execution in
  `scripts/float_cmp_budget.py`.
- acceptance: the script reports the 44-emission inventory, checks the base
  ceiling and suppressions, and the hosted gate passes on its exact revision.
- basis: `34f0229`
- next: integrate the runner and workflow under 400 changed lines.

<a id="GAIA-021"></a>
## GAIA-021 — Validate finite rational NURBS weights
- milestone: M-seam.
- Status: todo; priority: P1; integrator: unclaimed; last-update: 2026-09-24.

- outcome: rational curves and surfaces reject non-finite weights at their
  construction boundary while preserving the positive-weight contract.
- priority: correctness
- needs: GAIA-003
- scope: `src/domain/geometry/nurbs/{curve,surface}.rs`, public construction
  error enums, tests, Rustdoc, and the breaking-change migration guide.
- acceptance: NaN and positive infinity return typed exhaustive error variants;
  finite positive weights remain accepted; cargo-semver-checks classifies the
  enum change and a major-version migration documents exhaustive-match updates.
- basis: `34f0229`
- next: specify the public error migration before implementation.

<a id="GAIA-022"></a>
## GAIA-022 — Consolidate the legacy execution checklist
- milestone: M-docs.
- status: todo
- outcome: every open deliverable has one complete record in this queue.
- priority: verification
- needs: none
- scope: `CHECKLIST.md`, `backlog.md`, and docs linking to checklist anchors.
- acceptance: revalidate each legacy entry against the tree and hosting, map it
  to an item or historical receipt, and update its links. Keep the stable release
  checklist for version-specific evidence and use the backlog for task ownership.
- basis: `e43c3e6` (current main).
- next: compare each unchecked entry with the current tree, backlog, and PRs.


<a id="GAIA-039"></a>
## GAIA-039 — Unformatted code can still reach main
- milestone: M-gates.
- status: todo
- outcome: unformatted code cannot reach `main`.
- priority: correctness
- needs: none
- scope: `.githooks/pre-push` (line 1123: `SKIP_LOCAL_GATE=1` exits the push phase before its fmt check; hook install is opt-in via the atlas stack script `scripts/atlas-lock-form.py install-hooks`, an atlas repository path); `main` branch protection.
- acceptance: a recorded decision on the enforcement mechanism, and a check showing an unformatted push or merge to `main` is rejected.
- evidence (2026-11-13, measured at `a0ecea2`): `gh api repos/ryancinsight/gaia/branches/main/protection` reports `enforce_admins` false, no required pull-request reviews, `strict` false; `gh api repos/ryancinsight/gaia/rulesets` is empty. Of the 42 first-parent commits in `532577e^..a0ecea2` (2026-10-05 onward), 5 have an empty `gh api repos/ryancinsight/gaia/commits/<sha>/pulls` (the other 37 return a PR): `532577e`, `f85f185`, `447adeb`, `dc56f42` (a merge), `541ba01`. The required contexts include "fmt + clippy + supply-chain + nextest + doctests + doc"; while `enforce_admins` is false, an admin push bypasses them (read 2026-11-13; when that context became required is not established).
- basis: `a0ecea2` (current main).
- next: decide between enforcing admins, requiring a PR, and removing the skip in the atlas-owned hook (`scripts/git-hooks/pre-push` in the atlas repository); no atlas item carries that upstream change at atlas `2b000c51b`, so it is filed at the next atlas filing sweep.

<a id="GAIA-RESCUE-QUEUE"></a>
## GAIA-RESCUE-QUEUE — Port the rescue branch's file splits onto main
- milestone: M-debt.
- status: todo
- outcome: the file splits and test-module extractions of rescue branch #134 are ported onto current main, each file at or under 500 lines, or recorded as a GAIA-013 cohesion exception.
- priority: correctness
- needs: none
- scope: the `.rs` paths #134 changes (kept at `refs/pull/134/head`); the board of this repository.
- acceptance: every `.rs` path #134 changes that exists on main is at or under 500 lines, or is recorded as a cohesion exception; the `cargo nextest list` names of ported modules are unchanged.
- basis: `2a3aa98` (current main).
- queue: `ryancinsight/gaia#134` (`rescue/audit-gaia-20260928`, 98 files, base `9d382c4`) is the only surviving source; its work is kept at `refs/pull/134/head`. #121 and #123 resolve against main (witnesses in the bodies of #209 and #210). #120 is subsumed by #134 plus a rescue-hook hunk that main's classifier dispatch supersedes and mid-edit defects read from its diff, not compiled (an orphaned doc comment in `bowyer_watson.rs`, a dropped `DelaunayTriangulation` import in `bowyer_watson/{access,repair}.rs`, stale imports in `lattice.rs`, `mod data;` dropped but still re-exported in `vertex_pool.rs`); its work is kept at `refs/pull/120/head`.
- port plan: main has moved 308 commits since #134's base and `git merge-tree` reports 31 conflicted paths (5 modify/delete), so it ports file by file, leaf-first. Extractions use `<mod>/tests.rs`, the layout main uses; the `partN.rs` and `tests_<x>.rs` layout does not port. Drop #134's two case-only renames (`CHECKLIST.md` to `checklist.md`, `agents.md` to `AGENTS.md`): main keeps the original names. 19 of the `.rs` paths #134 changes that exist on main still exceed 500 lines; `quality/boundary.rs`, `openfoam.rs`, `edge_store.rs`, `adjacency.rs`, `arrangement/stitch.rs`, `arrangement/snap_round.rs`, `arrangement/planar.rs`, `quality/normals.rs`, `primitives/revolution_sweep.rs` and `tpms/box_clip.rs` are already ported.
- decision for the lead: whether `partN` slicing of the three 1000+ line test files (`adversarial_tests.rs`, `tests.rs`, `indexed_tests.rs`) is acceptable under GAIA-013's cohesion non-goal, or each is re-split by operation family.
- next: port the remaining #134 files, each file at or under 500 lines.

<a id="GAIA-040"></a>
## GAIA-040 — OpenFOAM writer tests share fixed temp paths
- milestone: M-coherence.
- status: todo
- outcome: the `openfoam` tests write only under per-test temporary directories, so no test reads or overwrites another run's output.
- priority: verification
- needs: none
- scope: `src/infrastructure/io/openfoam/tests.rs`; `Cargo.toml` `[dev-dependencies]` only if a tempdir crate is chosen (none is declared today).
- acceptance: no test derives a path from a fixed name under `std::env::temp_dir()`; the six `infrastructure::io::openfoam::tests` pass under parallel `cargo nextest run -p gaia-mesh`, and a failing assertion leaves no directory behind.
- evidence (read at `c582974`, `tests.rs:23-123`): the tests join `gaia_of_test_five`, `_vcount`, `_fcount`, `_boundary`, `_named` and `_empty` onto `std::env::temp_dir()`; the five that write call `remove_dir_all` only after their last assertion, so a failed assertion leaves residue, and any two runs sharing the OS temp directory (peer trees) write the same paths.
- basis: `c582974` (current main).
- next: give each test a unique directory removed by a drop guard; reuse std unless adding a tempdir dev-dependency is accepted.

<a id="GAIA-ADR0008-PROVIDER-BOUND"></a>
## GAIA-ADR0008-PROVIDER-BOUND — Revise the stale Leto bound in ADR 0008 and gap_audit.md [patch]
- status: todo
- priority: verification
- milestone: M-docs
- needs: none
- outcome: ADR 0008 and `gap_audit.md` state the Leto bound the manifest admits, and every cross-reference in them resolves.
- acceptance: `git grep -n 'Leto \^0.46'` matches only a dated revision note in ADR 0008 naming `>=0.49.0, <0.51.0` and the commits that moved it; `gap_audit.md` has no link to `backlog.md#gaia-eunomia-010`; its section "Eunomia 0.10 / Leto 0.46 public boundary" is deleted in favor of the ADR or rewritten to match it; `docs/adr/README.md` agrees.
- evidence (origin/main `bbd8f08`): `docs/adr/0008-eunomia-010-provider-boundary.md:22` says "require Leto ^0.46"; `Cargo.toml:56-57` require leto `>=0.49.0, <0.51.0` and eunomia `0.12.0`, moved since the ADR (eunomia 0.10 to 0.11 at `92c8d11` and to 0.12 at `a84fe68`; leto 0.46 to 0.47.1 at `a84fe68`, 0.48 at `64a1098`, 0.49 at `f62d219`, then the current range); `gap_audit.md:169` links `backlog.md#gaia-eunomia-010`, an anchor `backlog.md` does not define; `gap_audit.md:137-170` repeats the same decision. Sources: gaia#225 verdict 1 F1, verdict 2 N2, verdict 3 F12.
- scope: `docs/adr/0008-eunomia-010-provider-boundary.md`, `docs/adr/README.md`, `gap_audit.md`.
- next step: rewrite the ADR 0008 Decision in place with the revision note (what, why, evidence), then delete the duplicate `gap_audit.md` section.
- basis: `bbd8f08730f16c4fca4e73039fd90b39280d87d1`

<a id="GAIA-RELEASE-CLASS-0610"></a>
## GAIA-RELEASE-CLASS-0610 — Release the Leto 0.51 geometry boundary in Gaia 0.7.0 [major]
- status: todo
- priority: correctness
- milestone: M-coherence
- needs: none
- outcome: Gaia receives the same Leto 0.51 geometry values as its consumers under the published Aequitas and Eunomia requirements.
- acceptance: release gate against 0.6.10, exact-head CI, normalized package build, and a fresh registry consumer exercising typed geometry and 3MF export.
- evidence: the published 0.6.10 API rejects a caller's Leto 0.51 points and vectors. The merged Gaia and Leto source pair returns exact plane offset −3. [ADR 0011](docs/adr/0011-published-provider-boundary.md) records the release decision.
- next step: verify the 0.7.0 candidate and record the registry receipt.

<a id="GAIA-FUZZ-TARGETS"></a>
## GAIA-FUZZ-TARGETS — Delete the inert fuzz target and run `fuzz/` in bounded CI [patch]
- status: todo
- priority: verification
- milestone: M-gates
- needs: none
- outcome: `fuzz/` holds only registered targets, and a bounded job builds and runs each parser target.
- acceptance: `fuzz/fuzz_targets/fuzz_read_stl_he.rs` is deleted and the `agents.md` I/O row names only registered targets; a scheduled or dedicated-nightly job builds and runs every `[[bin]]` in `fuzz/Cargo.toml` for a finite derived budget, so `git grep -n -i fuzz -- .github` is nonempty.
- evidence (`bbd8f08`): `fuzz/Cargo.toml` registers `fuzz_read_stl`, `fuzz_read_obj`, `fuzz_read_ply`; the tracked `fuzz_read_stl_he.rs` begins "REMOVED" and instructs `git rm`; `agents.md:706` still lists `fuzz_read_stl_he`; `git grep -n -i fuzz origin/main -- .github` is empty. Source: gaia#225 verdict F8.
- evidence (`9daa782`): after the rand 0.9 update `fuzz/Cargo.lock` was merged textually and no hosted job resolves it: `git grep -n -i fuzz -- .github` is empty. At `d4986c9`, `fuzz/Cargo.lock` resolves quinn-udp against windows-sys 0.61.2 while the root lock keeps 0.52.0. The job here must run `cargo metadata --locked --manifest-path fuzz/Cargo.toml` or build under `--locked`. Source: gaia#242 verdict F2, F8.
- scope: `fuzz/`, `agents.md`, `.github/workflows/`.
- next step: `git rm` the file and fix the `agents.md` row, then add the dedicated-nightly job.
- basis: `bbd8f08730f16c4fca4e73039fd90b39280d87d1`

<a id="GAIA-INDEX-EXPECT-INVARIANT"></a>
## GAIA-INDEX-EXPECT-INVARIANT — Make `raw_from_usize` state its invariant or return a typed error [patch]
- status: todo
- priority: verification
- milestone: M-debt
- needs: none
- outcome: `src/domain/core/index.rs` has no `expect` whose message lacks the `invariant:` prefix, and an index above `u32::MAX` is not an unexplained panic.
- acceptance: `raw_from_usize` either returns a typed error on overflow with its callers updated, or its `expect` message begins `invariant:` and names why overflow is unreachable at every caller; a test asserts the overflow behavior by value.
- evidence (`bbd8f08`): `index.rs:115` is `u32::try_from(n).expect("Index exceeds u32::MAX")`, a message that narrates the failure; the symbol appears in `index.rs` and `storage/vertex_pool.rs` (9 line references). Source: gaia#223 judge F3 (`639e20e`).
- scope: `src/domain/core/index.rs`, `src/infrastructure/storage/vertex_pool.rs`.
- next step: read the callers, then choose the typed error or the proven invariant.
- basis: `bbd8f08730f16c4fca4e73039fd90b39280d87d1`

<a id="GAIA-SDF-STREAM-PIN"></a>
## GAIA-SDF-STREAM-PIN — Settle and pin the seeded SDF mesher stream [patch]
- status: todo
- priority: verification
- milestone: M-coherence
- needs: none
- outcome: The tracked SDF tetrahedral figure and manifest match the approved `SdfMesher` stream. A deterministic fixture and a gallery regeneration check detect future drift.
- acceptance: compare the published Rand 0.8 output and current Rand 0.10.3 output for `SdfMesher::new(0.8)` on the unit `SphereSdf`. Decide the compatibility and release class, record the verdict in the changelog, pin the approved result, and require that `cargo run --locked --quiet --bin book_mesh_gallery -- docs/book` leaves the tracked gallery clean.
- evidence (`9daa782`): `lattice.rs:277` seeds `StdRng`, then `shuffle` (:293, :297) and three `random_range` per point (:303-305); the judge of gaia#242 read rand 0.8.8 `seq/mod.rs:586-591` (downward, one draw per element) against 0.9.5 `seq/slice.rs:373-410` (upward, packed draws), so the permutation and jitter differ for a fixed seed. `book-pages.yml:75` regenerates the figures and nothing diffs them.
- scope: `src/application/delaunay/dim3/lattice_tests.rs`, `docs/book/figures/models/topology/sdf-tetrahedral-volume.svg`, `docs/book/figure_manifest.md`, `.github/workflows/book-pages.yml`, `CHANGELOG.md`.
- next step: review the package-level behavior before 0.8.1 and complete the fixture and figure checks in the 0.8.6 sprint.
- basis: `fd521dd4f3d40ea01516dd796caf769705c5a33e` and published `crate-gaia-mesh-v0.8.0`.

<a id="GAIA-BOARD-ITEM-FORM"></a>
## GAIA-BOARD-ITEM-FORM — Bring open items to the 15-line schema with anchors [patch]
- status: todo
- priority: verification
- milestone: M-docs
- needs: none
- outcome: every open item is about 15 lines or fewer and has an `<a id>` anchor immediately before its heading.
- acceptance: heading-to-heading line count (anchor excluded) is at most 15 for every `## GAIA-` item and an anchor precedes each; long delivery narrative moves to commits, PRs or ADRs.
- evidence (`9daa782` plus this change): 12 of 33 `## GAIA-` items still exceed 15 lines by that count (GAIA-010 28, -008 27, -011 27, -015 27, -027 26, -NEXTEST-PIPE 25, -005 25, -012 24, -007 21, -014 21, -029 16, -021 16); every item has an anchor. Separately, GAIA-017 to -021 carry `priority: P1` outside the closed set (lint violations). `atlas-artifact-budget.py` reports item length only for per-item files and the lint checks neither length nor anchors, so no check sees the length class.
- scope: `backlog.md` only.
- next step: compact the twelve items above, largest first, keeping outcome, acceptance oracle and next step; GAIA-029 and -021 each exceed by one line.
- basis: `9daa782f4ac78aa9e900e6cb6a5912d85713885d`
