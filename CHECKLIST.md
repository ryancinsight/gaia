# Gaia Mesh 0.20.1

- [x] [patch] Reserve only vertex data for deferred lattice insertion (#514).
- [x] [patch] Verify first weld lookup and hash capacity for both splits.
- [ ] [patch] Verify integrated CI and registry resolution after #513.

# Gaia Mesh 0.20.0 and Gaia Render WGPU 0.5.0

- [x] [minor] Preserve distinct imported nodes, deferred weld lookup, and
  rejection of coplanar cells. Verify both lattice splits below the weld scale (#273).
- [x] [patch] Compare translated, anisotropic six-tet grids with Kwavers.
- [ ] [minor] Verify integrated CI and fresh registry consumers of both packages.

# Gaia Mesh 0.19.1

- [x] [patch] Verify shared and nested modules, reject orphans, missing roots and missing children (#511).

- [x] [patch] Validate both through-bore commands against independent continuous volumes, Euler characteristics and six baseline STL files (#510).
- [ ] [patch] Verify the integrated revision and published consumer after #508 and the release gates.

# Gaia Mesh 0.19.0 and Gaia Render WGPU 0.4.0

- [x] [minor] Route 65 examples through the binary STL file API. Check stored bytes and failure on final flush (#505).
- [x] [patch] Check five polyMesh files against baseline snapshots and induce one real I/O failure per file (#506). Reserve private test directories (#507).
- [ ] [minor] Recheck after #502, qualify the renderer and CFDrs against published artifacts, and confirm the release and Pages gates.

# Gaia Mesh 0.18.1 and Gaia Render WGPU 0.3.0

- [x] [patch] Reproduce #501 and check both scalar formats, allocation counts and the relative cancellation boundary.
- [ ] [patch] Verify main CI and published consumer resolution after #499 lands.

- [x] [minor] Check borrowed normals, UV validation, allocation counts and OBJ bytes (#497, #498).
- [ ] [minor] Qualify Theia, retarget after #496, verify main CI and check published consumers.
- [x] [patch] 0.17.3 — Reproduce #286, #492 and the tetrahedral case of #493 through StructuredGridBuilder and verify their corrections.
- [ ] [patch] 0.17.3 — Verify hosted checks and validate an external consumer after publication.
- [patch] Compare Cartesian 0.7.1 and Mesh 0.16.2 against their preceding locked registry archives before publishing. Confirm fresh resolution separately.
- [patch] Verify [SI geometry](scripts/regressions/typed_units.rs) with fresh resolution and repeat [against the registry](scripts/check_unit_consumer.py) after publishing Cartesian then Mesh.

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)

## Stable release checklist

Review basis `fd521dd4f3d40ea01516dd796caf769705c5a33e`. Published baseline `gaia-mesh` 0.8.0. [Sprint plan](backlog.md#gaia-stable-qualification) · [Release scope](docs/adr/0010-release-scope-1-0.md).

- [ ] At sprint entry, recheck `main`, the latest registry release, open PRs and the applicable board items. Record the selected source and archive bases, change class, and dependency and review prerequisites.
- [ ] At sprint exit, link the exact tested SHA, affected acceptance oracles, locked provider graph, runtime and resource results where applicable, and required independent review and CI. Record a rerun after changes that invalidate evidence.
- [ ] Before a publishing bump merges, compare the normalized package to the latest published baseline with `cargo semver-checks`, run the fresh consumer and `cargo publish --dry-run --locked`, and check the release workflow. Pushes to `main` and its daily job can publish pending versions. Attach registry checksum, release tag and fresh-consumer results after each publication.

### Cartesian voxel package

- [x] [minor] Implement `gaia-cartesian` 0.1.0 with no runtime dependencies, heap storage or mesh topology. Verify rounded face membership, ties, shallow rays and invalid axes on Rust 1.95.
- [ ] [minor] Pass hosted workspace checks and approve independent publication of the normalized archive.
- [ ] [minor] Verify that the Hyperion packet crate packages against the released provider. Preserve zero tracing-thread allocations and seeded tally results.

### 0.8 compatibility sprints

- [ ] **0.8.1** — Replay the landed GAIA-037, AABB and projection fixtures on `main` and document independent reviews of #182/#183/#185. Compare the full tagged-to-candidate delta, including the Rand stream, before deciding the patch payload.
- [ ] **0.8.2** — Record the centroid oracle and paired performance receipts for #245 across f32/f64 and direct/indirect/streaming callers. Close the cost hold only on reviewed evidence.
- [ ] **0.8.3** — Qualify the stacked Newell work in dependency order with legacy-bit, translated and cancellation fixtures and a reviewed error bound. Record the GAIA-038 zero-epsilon policy and its change class.
- [ ] **0.8.4** — Compare root, fuzz and packaged locks with a fresh registry resolution. Record the 0.7 receipt, the typed plane construction and verified 3MF archive on the selected graph.
- [ ] **0.8.5** — Verify parallel OpenFOAM tests and failure cleanup. Capture and attribute any nextest pipe leak and record the full accepted suite outcome under unchanged budgets.
- [ ] **0.8.6** — Pin the approved SDF fixture and figure and verify that regenerating the gallery is clean. Record sanitizer runs for all three private fuzz targets and confirm their locked provider graph.
- [ ] **0.8.7** — Capture branch and workflow evidence that an absent exact-head judge verdict and a format failure block merge. Confirm supply-chain and SemVer gates in the intended scopes.
- [ ] **0.8.8** — Run float diagnostic parsing, suppression and growth tests. Record accepted bench/example bounds and representative timing and allocation measurements.
- [ ] **0.8.9** — Stage compatible scalar migrations and pin the intentional f64 paths. Review proposed checked predicate, ray/slab and NURBS changes against real callers before authorizing the minor release.

### 0.9 API transition and qualification sprints

- [ ] **0.9.0** — Compare the new API with the final published 0.8 patch. Approve the breaking surface and verify typed invalid inputs, finite degeneracy and genuine misses, public `Real` defaults, and consumer migration through the shared scalar and geometry providers.
- [ ] **0.9.1** — Run f32/f64 exact sign and query suites, including exponent extremes, contact/ties, and invalid input distinct from a geometric miss.
- [ ] **0.9.2** — Verify rational curve/surface endpoint, weight, derivative and tessellation contracts with computed values and the released Eunomia graph.
- [ ] **0.9.3** — Verify incidence, manifold and welding invariants, stale-key and index-limit outcomes, and Miri on the branded `GhostCell` cross-thread paths.
- [ ] **0.9.4** — Record channel, CSG and tetrahedral mesh invariants with named patches and signed volumes. Record the constrained-refinement/remeshing scope decision under ADR 0010.
- [ ] **0.9.5** — Attach the format direction matrix and independent interoperability results, including semantic metadata and error outcomes for applicable malformed inputs.
- [ ] **0.9.6** — Record lint and file-size deltas, cohesion exceptions, discovered test coverage, and matched performance and allocation comparisons.
- [ ] **0.9.7** — Verify doctests, Rustdoc, book examples and links. Reconcile legacy receipts and current `Cargo.toml` with the ADRs and published docs.
- [ ] **0.9.8** — Run the normalized archive, MSRV, registry-only consumer, SemVer and dry-run checks and record how the pending-publish workflow handles the version bump.
- [ ] **0.9.9** — Attach candidate consumer receipts from CFDrs, Kwavers, RITK and Metis. Record linked ownership for any separate consumer rollout and close Gaia-owned integration failures before proposing freeze.
- [ ] **0.8.10+ / 0.9.10+ when needed** — For each extra increment, name the blocked exit, give it an executable acceptance oracle, and link a new receipt before promoting to the next minor or prerelease.

### 1.0 public API and publication

- [ ] **1.0.0-beta.1** — Obtain authority approval of the public API, numeric behavior, I/O directions, supported precision and platform claims, and the 0.9 migration guide. Confirm the documented contracts from the packaged beta with downstream smoke cases.
- [ ] **1.0.0-rc.1** — Attach exact-revision [Atlas qualification evidence](https://github.com/ryancinsight/atlas/blob/17b0124a7548ad81e817284afc5cb115c1d1bc78/docs/parity/repositories.json) and pass ADR 0010 exits. Include formatting, locked Clippy and nextest, doctests, Rustdoc, applicable Miri and fuzz, analytical and property checks, performance, provider and consumer evidence, archive/dry-run, SemVer and independent CI/review. Any skipped or unavailable applicable gate stays open. Use a fresh RC for substantive changes.
- [ ] **1.0.0** — Verify the exact stable archive against the accepted RC, obtain authority approval before automatic publication can run, and confirm the release tag, registry checksum, Docs.rs and fresh registry consumer. Link Atlas evidence and downstream adoption follow-ups.

### Historical correctness evidence

Historical independent correctness target: **0.6.9**, GAIA-037.
Base: published 0.6.8 main; held #184 source is not included. This is the next
verified available patch, independent of #184's provisional version declaration.
Scoped caller cost is accepted; no whole-mesh/universal guarantee. Version-only
renewal requires all exact-head gates, package and independent review before
merge/publication. #184 and every owner/service hold remain.

- [ ] **GAIA-037: native plane/segment ratio range [patch]**
    - [x] Preserve original four red cases/six controls and expand finite,
      asymmetric, cancellation/subnormal and nonfinite-policy coverage.
    - [x] Repair only finite-distance subtraction overflow with exact native
      halves, retaining ordinary bits, parallel threshold and invalid policies.
    - [x] Verify oracle, representative caller/allocation, source gates, fresh
      consumer, published patch API and complete-history conformance.
    - [x] Record the earlier independent correctness review and accepted scoped
      direct/indirect/stream cost; reject the equivalent-code rewrite as no gain.
    - [ ] Renew final normalized package, normal push and hosted gates for the
      accepted release head, including any later review-driven change.
    - [x] Record separate unowned GAIA-038 custom-zero parallel policy gap;
      preserve its existing finite-denominator behavior in this repair.
    - [ ] Obtain renewed independent exact-head review of the 0.6.9 candidate
      and final publication-scope acceptance before merge; no held-#184 code.

Prior projection correctness target: **0.6.8** (GAIA-033/034 renderer projection).

- [ ] **GAIA-033 / GAIA-034: finite projection range [patch]**
    - [x] Inspect current default, open PRs and backlog ownership; preserve
      the unchanged audit reproductions and all release/owner holds.
    - [x] Save unchanged-source failures before implementing native recovery;
      preserve ordinary bits, signed zero and existing nonfinite policies.
    - [x] Verify 2095 dyadic frusta, nine focused tests, full native/docs,
      strict diagnostics and the real published 0.6.7 patch API comparison.
    - [x] Measure paired opt2/3 consumer latency and allocation requests;
      consolidate zero/subnormal handling to retain one ordinary NDC branch.
    - [x] Reconcile the independent 33–38% caller result with the original
      author sample; preserve both contexts and examine actual standard codegen.
    - [x] Remove the cold Option temporary without changing numerical results;
      disclose sampled ordinary/cold costs and the two-test GhostCell Miri scope.
    - [ ] Finish normalized package/fresh consumer, normal push and hosted gates.
    - [ ] Obtain independent exact-head review and publication-scope acceptance
      before merge/publication; GAIA-NEXTEST-PIPE and all other holds remain.

Prior isolated correctness target: **0.6.7** (GAIA-032 finite AABB centers).
Prerequisite: PR #181 publishes 0.6.6 at 012fa6e1; source/archive/tag/CI/docs verify.

- [ ] **GAIA-032: finite AABB center range [patch] — isolated 0.6.7**
    - [x] Audit ownership and reproduce four unchanged-baseline failures in
      debug and standard level-2/3 clients, with four ordinary/invalid controls.
    - [x] Recover only finite ordered-box overflow with exact native endpoint
      halves; retain all original bits for nonfinite or inverted boxes.
    - [x] Replay 60108 author/reviewer boxes per debug/opt2/opt3 mode with
      identical old-fixed-head whole-point and independent-projection results.
    - [x] Repair shared-guard projection coupling with normal inline hints;
      inspect f32/f64 x/y/z opt2/3 ordinary codegen for selected-axis-only work.
    - [x] Verify 1224 native passes/one skip, 57 doctests/one ignore, strict
      diagnostics and published/original-head patch API checks (223/30 each).
      Retain the independent native output-pipe recurrence under GAIA-NEXTEST-PIPE.
    - [x] Measure seven alternating triples per opt2/3 direct, opaque, indirect
      and streaming context, including cold paths and zero-allocation samples.
      Disclose residual f32 stream-axis overhead and primitive measurement limits.
    - [ ] Complete final-head clean normalized package/consumer/dry-run, normal
      commit/push and all applicable hosted gates under unchanged settings.
    - [ ] Obtain independent exact-head re-review and fresh release-scope checks
      before any normal 0.6.7 merge/publication; preserve all other holds.

- [x] **GAIA-031: finite rounded slab ties [patch] — published 0.6.6**
    - [x] Check original/current intersection contracts and current ownership.
    - [x] Prove all 456 residual false hits; reproduce four saved failures on
      unchanged #180 in both build modes with genuine-contact controls.
    - [x] Extend exact interval ordering only to native ties, preserving native
      true-hit tuples, nonfinite bounds and range policy; certify cheap contacts.
    - [x] Verify full native/docs/diagnostic gates and both exact Fraction modes.
    - [x] Reproduce independent P2 caller-context overhead; outline the complete
      tie-only decision and inspect ordinary codegen under standard level 2/3,
      direct, opaque-wrapper and function-pointer callers without flag changes.
    - [x] Record paired latency/allocation samples and add the mixed-exponent
      finite true-contact controls; cheap contacts do not bound all tie costs.
    - [x] Accept re-review at 6855803; normal merge 012fa6e1 has the same tree.
      Sole 0.6.6 archive/all 421 Rust/manifest/VCS/tag/main CI/docs verify.
      Preserve the sampled performance limits and excluded contracts.

- [ ] **GAIA-026: full-exponent finite predicate signs [patch]**
    - [x] Preserve ownership and reproduce the unchanged 0.6.2 failures with
      exact analytical fixtures and public geometry/topology interfaces.
    - [x] Assess coherent providers and add the current private exact integer
      dependency; retain proven expansion fast paths and all stored finite bits.
    - [x] Verify saved red/green regressions, 4096 independent exact cases in
      debug/release, 50 rational determinants, proptest and actual caller decisions.
    - [x] Pass 1190 native values/one skip, 57 docs/one ignore, strict diagnostics,
      supply chain, hygiene, fresh 3MF and explicit published API/patch comparisons.
    - [x] Measure paired release latency and separate allocations/peak live bytes;
      report ordinary-path costs and dense full-exponent fallback costs.
    - [ ] Complete final normalized package/consumer and publish dry-run, normal
      push/hosted gates and independent exact-head review before integration.
    - [ ] Merge/publish only after accepted review and all applicable checks;
      GAIA-027 [minor] and GAIA-NEXTEST-PIPE remain open.

- [x] **GAIA-024: three-point plane correctness [patch] — published 0.6.2**
    - [x] Preserve dimensional/nonfinite/overflow/collinearity/range and fast-path
      regressions, exact rational corpora and native construction coefficients.
    - [x] Accept independent review at 093dce6f; normal merge bae557a6 has the
      exact reviewed tree. Verify sole 0.6.2 archive/source/tag and authorized docs.
    - [x] Keep the broader predicate, invalid-input and pipe followups separate.

- [x] **GAIA-025: current ZIP compatibility [patch] — published 0.6.1**
    - [x] Exact-head independent review: no actionable findings; independently
      regenerated authentic locked API comparison passes (196 checks; stricter
      patch diagnostic 223). Raw fresh 0.6.0 resolution remains inconclusive.
    - [x] Verify normal gates, fresh/normalized consumers, native/docs, standard
      package verification, registry archive identity and release tag at PR #177.
    - [x] Verify only gaia-mesh 0.6.1 publishes and automatic Pages deploy succeeds.

- [ ] **Executable Gaia book gate [patch]**
    - [x] Confirm the direct `mdbook test` command was vacuous at `dbed97a`:
      the book contained zero Rust fences.
    - [x] Add an included `Cube::centred` example with value-semantic
      watertightness, vertex-count, and face-count assertions, and stage Gaia
      plus dependency artifacts before the book test.
    - [x] Verify `cargo fmt --all -- --check`, `mdbook build`, and strict links
      (9 files, 16 links, zero missing files/anchors/read failures).
    - [ ] Collect a clean-toolchain `mdbook test` result and hosted exact-head
      book evidence; the shared Atlas target is locally contaminated by
      multiple historical Gaia artifacts and the local locked build is blocked
      by the stack overlay lock-form mismatch.

- [x] **Source-module reachability audit [patch]**
    - [x] Enumerate crate roots and follow declarative modules, including
      `#[path]` modules and binary targets.
    - [x] Delete the unreachable `application/csg/boolean/union_strategy.rs`
      and `infrastructure/storage/cell_store.rs` artifacts after confirming
      their historical code had no live owner.
    - [x] Add an integration regression that reports every Rust source file
      not reachable from a library, binary, or declared module root.
    - [x] Verify the reachability scan and formatting; hosted Gaia CI remains
      the crate-compilation and full-gate oracle.

- [x] **Atlas tetrahedral volume-builder contract [minor]**
    - [x] Audit current Gaia surface, volume-cell, boundary-label, and I/O
      contracts against CFDrs, Kwavers, Helios, and RITK consumers.
    - [x] Remove retired reverse CFDrs integration test targets after the
      CFDrs → Gaia ownership boundary was established.
    - [x] Add one validated Gaia-owned tetrahedral builder and route the
      structured-grid generator through it.
    - [x] Verify generic f32/f64 value semantics, shared-face deduplication,
      positive cell orientation, and rejection of invalid cells.
    - [x] Synchronize the public mesh documentation and record the residual
      mixed-cell/polygonal-face boundary as out of the current consumer scope.

- [x] **Scalar-independent tetrahedral topology [patch]**
    - [x] Extract face identity, validation, and cell construction from the
      scalar-parameterized tetrahedral kernel.
    - [x] Preserve native-precision orientation and value-semantic behavior.
    - [x] Verify release LLVM output keeps topology helpers non-generic.

- [ ] **crates.io release automation [patch]**
    - [x] Correct the Mnemosyne and Moirai facade package identities and retain
      their public dependency keys.
    - [x] Add exact package/version validation and environment-gated crates.io
      Trusted Publishing.
    - [x] Repair the exposed progressive coplanar-union defect with a validated
      rectangular-prism operation-boundary path; preserve L-shaped unions on
      the general arrangement engine.
    - [x] Pass 929/929 standalone library tests, 6/6 doctests, warning-denied
      library Clippy, and formatting on the registry-ready dependency graph.
    - [ ] Verify the standalone package, merge the exact hosted revision,
      publish `gaia` 0.3.0, enforce trusted-publishing-only mode, and create the
      matching GitHub Release.

- [ ] **RITK tractography polyline provider [minor]**
    - [x] Reclaim the ownerless `Polyline` implementation required by RITK's
      tractography geometry boundary.
    - [x] Complete finite-input, immutable-storage, and arc-length contracts and split
      the overlong source into canonical implementation and test modules.
    - [x] Verify generic f32/f64 finite-coordinate and range-stable arc-length
      value tests, source formatting, warning-denied Clippy, doctests, Rustdoc,
      and SemVer compatibility against the merged Leto correction.
    - [ ] Commit, push, merge, and update RITK to the merged provider revision.

- [ ] **Ray provider refresh takeover [minor]**
    - [x] Reclaim the stale five-file Ray/provider work after its last source
      update remained uncommitted for more than one hour.
    - [x] Encode the ray's finite-origin and unit-direction invariants with
      Leto's `UnitVector3` and typed construction errors, including native
      `f32` and `f64` contract coverage.
    - [x] Verify the Leto `Ray<T>` geometry contract and its finite-direction
      boundary cases with warnings-denied compilation, 923/923 nextest,
      doctest (5 passed, 39 ignored), and rustdoc gates.
    - [x] Run the explicit-feature SemVer comparison against `origin/main`
      (196 checks passed, 57 skipped). The unrestricted all-feature comparison
      remains externally blocked until CFDrs publishes its Moirai 0.4 pin:
      the published CFDrs graph still requests Themis `^0.6` while the merged
      provider is 0.10.1.
    - [ ] Commit, push, and merge the validated provider refresh to `main`.

- [x] **Melinoe 0.9 provider refresh [patch]**
    - [x] Raise Gaia's Melinoe contract to the validated executor-capability
      generation; Gaia does not consume the changed registration API.
    - [x] Refresh the lock and pass metadata, library check, Clippy, 949/949
      library nextest (one cfg-gated test skipped), and rustfmt verification.
      The gate also replaced the stale Leto `normalize_mut` call with native
      value-returning `normalize` and normalized pre-existing format drift.

- [x] **Phase 17: RITK MeshBuilder Array API Provider Slice**
    - [x] Add `MeshBuilder::vertex_xyz`, `vertex_array`, and `add_triangle_soup_arrays`
      so consumers can build Gaia meshes without importing `nalgebra::Point3`.
    - [x] Add value-semantic tests for duplicate-coordinate welding and array-backed
      triangle soup face construction.
    - [x] Verify provider gates: `cargo fmt --check`, `cargo check --all-targets`,
      `cargo clippy --all-targets --all-features -- -D warnings`, `cargo nextest run`
      (922 passed, 1 skipped), `cargo test --doc` (5 passed, 39 ignored), and
      `cargo doc --no-deps`.
    - [x] Land before the RITK consumer branch that removes mesh-only direct `nalgebra`
      dependencies from `ritk-filter`, `ritk-vtk`, and `ritk-io`.

- [x] **Phase 1: Diagnosis & Analysis**
    - [x] Run `examples/csg_cube_sphere.rs` and capture output/error.
    - [x] Audit `src/application/csg/bsp.rs` for correct plane classification logic.
    - [x] Audit `src/application/csg/split.rs` for triangle splitting numerical stability.
- [x] Check `src/application/csg/boolean` for correct set operation logic (Union, Intersection, Difference) and decompose flat file.
- [x] **Phase 2: Core Boolean Logic Fixes**
    - [x] Robustify plane/triangle intersection tests (e.g., epsilon handling).
    - [x] Fix re-triangulation of split polygons (ensure CCW winding/normals).
    - [x] Handle "on-plane" cases correctly (coplanar surfaces) and decompose logic.
    - [x] Coplanar cube–cylinder CSG (caps flush with walls): union, intersection, difference — all watertight with <1% volume error.
    - [x] Fix O(n²) coplanar Difference bottleneck: AABB per-fragment pre-screening → 64-seg completes in 8ms.

- [x] **Phase 3: Tooling & Verification**
    - [x] Create `inspect_stl` binary — watertightness, volume, normals, aspect ratio, bounds.
    - [x] Add "watertight" check (edge manifoldness). *(done inside inspect_stl)*
    - [x] Add normal orientation check (outward facing).
    - [x] Add degenerate triangle check (zero area).
    - [x] `csg_cube_cylinder_coplanar` example: union, intersection, difference with coplanar end caps (64 segments, 8ms Difference).

- [x] **Phase 4: TPMS Primitives Expansion**
    - [x] Neovius surface — `tpms/neovius.rs` + `primitives/neovius_sphere.rs` + example
    - [x] Lidinoid — `tpms/lidinoid.rs` + `primitives/lidinoid_sphere.rs` + example
    - [x] I-WP (Schoen) — `tpms/iwp.rs` + `primitives/iwp_sphere.rs` + example
    - [x] Split P — `tpms/split_p.rs` + `primitives/split_p_sphere.rs` + example
    - [x] FRD (Schoen F-RD) — `tpms/frd.rs` + `primitives/frd_sphere.rs` + example
    - [x] Fischer-Koch C(Y) — `tpms/fischer_koch_cy.rs` + `primitives/fischer_koch_cy_sphere.rs` + example
    - [x] 398 tests pass; examples compile clean

- [x] **Phase 5: Performance, Memory & Correctness Audit (Sprint 2)**
    - [x] `reconstruct.rs`: replace `Vec<Option<VertexId>>` id_map with `HashMap` — O(face_count) vs O(pool_size)
    - [x] `reconstruct.rs`: add `region_invalid_uses_untagged_path` + `large_pool_small_face_set_no_over_alloc` tests
    - [x] `classify.rs`: fix all garbled UTF-8 mojibake section separators
    - [x] `classify.rs`: add module doc with GWN theorem, `classify_fragment` decision flowchart, complexity table, references
    - [x] `classify.rs`: optimize `gwn()` — use `norm_squared()` for near-vertex guard (avoids 3 sqrt calls per face)
    - [x] `classify.rs`: add 8 unit tests: gwn interior/exterior/clamped/empty, classify inside/outside/coplanar, centroid/tri_normal helpers
    - [x] `vertex_pool.rs`: add snap-rounding architecture diagram + 27-neighbour completeness theorem
    - [x] 419 tests pass (up from 408); 2 pre-existing v_shape failures unchanged

- [x] **Phase 6: Retain Largest Component Precision Preservation (Sprint 3)**
    - [x] Audit `gaia` hierarchy, finding Delaunay tools are optimally implemented `O(N log N)`.
    - [x] Spot precision-loss bug in `IndexedMesh::retain_largest_component` fallback to default.
    - [x] Extract `empty_clone()` to `VertexPool` and `IndexedMesh` to precisely preserve config.
    - [x] Repair `retain_largest_component` to use `empty_clone()`.
    - [x] Write two new tests: `empty_clone_preserves_custom_tolerance` and `retain_largest_component_preserves_tolerance`.
    - [x] Test suite 421 passes (2 pre-existing v-shape failures persist unaffected).

- [x] **Phase 7: Clippy, CSG Test Hierarchy, and Benchmark Gate (Sprint 4)**
    - [x] Extract `application::csg::boolean::indexed` inline tests into `indexed_tests.rs`; runtime module reduced to 1,813 lines.
    - [x] Resolve all-target clippy debt without lint suppression: half-edge traversal, 3MF indexing, RegionId defaults, regression-test matches, example config initialization, and NURBS error SSOT.
    - [x] Verify `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo nextest run`, and `cargo test --doc`.
    - [x] Run `cargo bench --bench csg_performance -- --warm-up-time 1 --measurement-time 2 --sample-size 10`; GWN paths improved versus stored baseline, classify prepared showed no statistically significant change.
    - [x] Close residual rustdoc link debt: `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` is warning-clean.
    - [x] Re-run `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo nextest run`, `cargo test --doc`, and short `csg_performance` benchmark gate.
    - [x] Benchmark rerun shows no repeatable regression: six cases no-change, `csg_union_cube_cube` improved versus the immediate baseline.

- [x] **Phase 8: NURBS Basis Allocation Gate (Sprint 5)**
    - [x] Review uncommitted NURBS basis diff and surrounding curve/surface call sites.
    - [x] Verify allocation-avoiding slice basis APIs are canonical and call sites are clippy-clean.
    - [x] Add and verify value-semantic basis tests: stack-degree slice equivalence, heap-degree slice equivalence, derivative wrapper equivalence, and central-difference derivative check.
    - [x] Verify `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo nextest run`, `cargo test --doc`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`, and short `csg_performance` benchmark gate.

- [x] **Phase 9: Atlas Moirai Integration (Sprint 6)**
    - [x] Add `moirai::ParallelSlice::map_collect_index` upstream so consumers can collect indexed slice maps without pointer-derived indices.
    - [x] Replace Gaia CSG fragment classification's parallel unsafe pointer offset with `map_collect_index`.
    - [x] Verify producer: `cargo fmt --check`, `cargo clippy -p moirai-parallel --all-targets -- -D warnings`, `cargo test -p moirai-parallel`, and warning-clean `cargo doc -p moirai-parallel --no-deps`.
    - [x] Verify consumer: `cargo fmt --check`, `cargo clippy --all-targets --features parallel -- -D warnings`, `cargo nextest run --features parallel`, warning-clean `cargo doc --no-deps --features parallel`, and `cargo bench --bench csg_performance --features parallel -- --warm-up-time 1 --measurement-time 2 --sample-size 10`.

- [x] **Phase 10: CSG Fragment Classification Cleanup (Sprint 7)**
    - [x] Consolidate sequential and Moirai-backed parallel fragment filtering behind one canonical helper.
    - [x] Pre-size valid-fragment and kept-face buffers from exact upper bounds.
    - [x] Verify with focused fragment-classification tests plus format, clippy, nextest, rustdoc, and short CSG benchmark gates.

- [x] **Phase 11: Quality Metric Angle SSOT (Sprint 8)**
    - [x] Review local quality/welding optimization commit before push; no content diff remains unstaged.
    - [x] Tighten `triangle_angles` to derive all angles from three edge vectors and three norms instead of six normalized directed edges.
    - [x] Document degenerate angle behavior and add a value-semantic NaN regression test.
    - [x] Restore `MeshWelder` vertex adjacency to Vec-backed low-valence storage with a single push-unique helper to avoid per-vertex hash table allocation.

- [x] **Phase 12: CSG Edge-Use Cache Audit (Sprint 9)**
    - [x] Review current CSG/watertight/grid diff before merge.
    - [x] Fix `collapse_degenerate_faces` edge-use cache invariant so degenerate faces are never counted in the non-degenerate edge-use map.

- [x] **Phase 13: CSG Selection Hot-Path Cleanup (Sprint 10)**
    - [x] Review clean-tree diff state before continuing optimization.
    - [x] Remove avoidable hot-loop `unwrap()` calls from CSG closest-pair and non-manifold pair selection.
    - [x] Pre-size CSG repair hash maps/sets where loop-local upper bounds are already known.

- [x] **Phase 14: BVH Median Ordering Cleanup (Sprint 11)**
    - [x] Review clean-tree diff state before continuing optimization.
    - [x] Replace BVH median fallback `partial_cmp` ordering with total float ordering.
    - [x] Verify focused BVH partition tests, format, clippy, nextest, doctests, rustdoc, and CSG benchmark gates.

- [x] **Phase 15: Ruppert Queue Ordering Cleanup (Sprint 12)**
    - [x] Review clean-tree diff state before continuing optimization.
    - [x] Replace Ruppert bad-triangle priority ordering fallback with total float ordering.
    - [x] Add value-semantic regression coverage for NaN and signed-zero ordering consistency.
    - [x] Verify focused Ruppert tests, format, clippy, nextest, doctests, rustdoc, and CSG benchmark gates.
    - [x] Record residual gate observations: `sphere_sphere_intersection_volume` is marginally slow in isolation (31.105s), and the confirmatory CSG benchmark rerun leaves only unrelated SVDAG rasterize noise.

- [x] **Phase 16: Coplanar Sweep Ordering Cleanup (Sprint 13)**
    - [x] Review clean-tree diff state before continuing optimization.
    - [x] Replace coplanar sweep-index `partial_cmp` fallback ordering with total float ordering.
    - [x] Add value-semantic regression coverage for NaN and signed-zero AABB sort order.
    - [x] Verify focused coplanar tests, format, clippy, nextest, doctests, rustdoc, and CSG benchmark gates.
    - [x] Record residual gate observation: CSG sphere stress tests still pass but exceed the 30s slow threshold in full-suite and isolated runs.

- [x] **Phase 17: Bounded Traversal Allocation Cleanup (Sprint 14)**
    - [x] Review clean-tree diff state before continuing optimization.
    - [x] Pre-size generalized arrangement candidate-pair storage from pairwise face-count minima.
    - [x] Reuse one BVH hit buffer per source mesh and cap coplanar-pair preallocation by face-count upper bound.
    - [x] Reuse `IndexedMesh::orient_outward` traversal queue across disconnected components with exact face-count capacity.
    - [x] Add value-semantic coverage for the arrangement capacity estimator.
    - [x] Verify focused CSG and indexed-mesh tests, format, clippy, nextest, doctests, rustdoc, and CSG benchmark gates.
    - [x] Record residual gate observation: `dense_sphere_sphere_union_64x32` and `sphere_sphere_intersection_volume` pass under 30s when isolated individually, but exceed the slow threshold when run concurrently or under full-suite contention; isolated touched-path `csg_union_cube_cube` benchmark rerun reports improvement.

- [x] **Phase 18: Dense Adjacency Capacity Cleanup (Sprint 15)**
    - [x] Review clean-tree diff state before continuing topology allocation cleanup.
    - [x] Count vertex-face incidence, vertex valence, and pre-dedup face-neighbor entries before filling dense adjacency vectors.
    - [x] Allocate each adjacency list with exact pre-dedup capacity while preserving dense O(1) lookup APIs.
    - [x] Update adjacency module documentation to describe the count/fill construction.
    - [x] Verify focused adjacency and connectivity tests, format, clippy, nextest, doctests, rustdoc, and CSG benchmark gates.
    - [x] Record residual gate observation: full-suite nextest passed with `dense_sphere_sphere_union_64x32` at 30.063s and `sphere_sphere_intersection_volume` at 33.563s; isolated `classify_prepared_2400f` benchmark rerun reports improvement after a noisy full benchmark regression.

- [x] **Phase 19: Exporter Capacity Cleanup (Sprint 16)**
    - [x] Review clean-tree diff state before continuing I/O allocation cleanup.
    - [x] Pre-size GLB, OBJ, PLY, and 3MF vertex remap tables from exact mesh vertex counts.
    - [x] Pre-size GLB position, normal, and index buffers from exact vertex and face counts.
    - [x] Pre-size 3MF XML output using a bounded static/per-element capacity estimate.
    - [x] Add value-semantic coverage for the 3MF capacity estimator and archive signature.
    - [x] Verify focused I/O tests plus `three-mf-io` feature tests, format, clippy, nextest, doctests, rustdoc, and CSG benchmark gates.

- [x] **Phase 20: Atlas Leto Coplanar Buffer Integration (Sprint 17)**
    - [x] Review clean-tree diff state and audit local Atlas crates for usable `leto`, `moirai`, and `mnemosyne` replacement surfaces.
    - [x] Keep `nalgebra` at Gaia's geometry boundary until `leto` exposes point/vector contracts; use `leto::Array` for packed numeric triangle/AABB buffers instead.
    - [x] Replace coplanar CSG triangle-coordinate and AABB materialization with Atlas-owned `leto` contiguous arrays borrowed as slices in hot loops.
    - [x] Add value-semantic coverage proving `leto` buffer construction preserves row order and values.
    - [x] Verify focused coplanar tests, format, clippy, nextest, doctests, rustdoc, and CSG benchmark gates.
    - [x] Record residual integration observation: `leto` is usable for Gaia's contiguous numeric buffers today; full `nalgebra::Point3`/`Vector3` replacement remains blocked until `leto` owns geometry point/vector contracts.

- [x] **Phase 21: Grid and OpenFOAM Allocation Cleanup (Sprint 18)**
    - [x] Review clean-tree diff state and audit remaining Atlas dependency replacement candidates.
    - [x] Keep `mnemosyne::BrandedVec` out of Gaia mesh storage until branded heap/token ownership can be introduced without compatibility shims or fake integration.
    - [x] Pre-size structured-grid face deduplication from the exact five-tet candidate-face upper bound.
    - [x] Remove per-face temporary vector allocation from structured-grid boundary labelling.
    - [x] Replace OpenFOAM export's per-face linear patch lookup with one `RegionId` index map and exact bucket pre-counting.
    - [x] Verify focused OpenFOAM tests, format, clippy, nextest, doctests, rustdoc, and short benchmark command execution.
    - [x] Record residual observations: Gaia still emits unused Atlas patch warnings for optional Moirai/Mnemosyne crates; full-suite nextest has existing CSG slow tests above 30s; the unrelated CSG/SVDAG benchmark group reported regressions and remains the next performance-investigation target.

- [x] **Phase 22: Delaunay, Hierarchy, and Seam Propagation Allocation Cleanup (Sprint 19)**
    - [x] Pre-size `seen` and `hull` vectors in `convex_hull_vertices` in `vertex_star.rs`, and pre-size `b_vertices` and reuse `next_pos` in `lattice.rs`.
    - [x] Add `empty_clone_with_capacity` to `VertexPool` and `IndexedMesh` to support pre-allocated empty clones while preserving tolerances.
    - [x] Refactored `P2MeshConverter` and `HexToTetConverter` to use `empty_clone_with_capacity` and pre-allocate midpoint maps, face maps, and local adjacency maps.
    - [x] Refactored `propagate_seam_vertices_until_stable` to construct edge-to-face adjacency map exactly once per convergence loop using a heap-allocation-free inline `AdjacentFaces` struct.
    - [x] Pre-allocated `interior_vid_set` in `corefine_face` and sets/vectors in `consolidate_cross_mesh_vertices`.
    - [x] Migrated `boundary_labels` from `HashMap<FaceId, String>` to `HashMap<FaceId, std::borrow::Cow<'static, str>>` to avoid redundant string allocations.
    - [x] Verify format, clippy, nextest, doctests, and CSG benchmark gates.

- [x] **Phase 23: OpenFOAM Streaming Export Cleanup (Sprint 20)**
    - [x] Review clean-tree diff state before continuing I/O allocation cleanup.
    - [x] Stream OpenFOAM point output directly from `VertexPool::positions()` using `mesh.vertex_count()` instead of collecting a temporary point vector.
    - [x] Stream OpenFOAM face output directly from pre-counted patch buckets instead of flattening into a second sorted-face vector.
    - [x] Fix `schematic_to_openfoam` after the `Cow<'static, str>` boundary-label migration by using stable `as_ref()` matching instead of unstable `Cow::as_str()`.
    - [x] Keep Gaia `Cargo.lock` pinned to the currently committed `leto` version; local Leto 0.35.0 Schur/SVD work is uncommitted producer WIP and not part of this consumer slice.
    - [x] Verify focused OpenFOAM tests, format, clippy, nextest, doctests, and rustdoc.
    - [x] Run the short CSG benchmark gate: initial full benchmark command improved the first three GWN cases but crashed during `classify_prepared_2400f`; isolated `classify_prepared_2400f` rerun completed and reported improvement. The access violation remains a residual benchmark-harness risk outside this OpenFOAM slice.

- [x] **Phase 24: Atlas Melinoe Integration (Sprint 21)**
    - [x] Add `melinoe` dependency to `Cargo.toml`.
    - [x] Refactor `permission/cell.rs` and `permission/token.rs` to wrap `melinoe::MelinoeCell` and `melinoe::ExclusiveToken` respectively.
    - [x] Mark unchecked ancient items as completed.
    - [x] Verify focused permission tests, format, clippy, nextest, doctests, and CSG benchmark gates.

- [x] **Phase 25: Watertight Repair & Pipeline Allocation Optimization (Sprint 22)**
    - [x] Hoist `repaired_faces` allocation in `MeshRepair::iterative_boundary_stitch` (`repair.rs`).
    - [x] Pre-size `boundary_pairs` and `adj` map in boundary loop sealing (`seal.rs`).
    - [x] Pre-allocate `port_mesh` and `vmap` capacities in shell pipeline (`shell_mesh.rs`).
    - [x] Verify focused pipeline/repair tests, format, clippy, nextest, and CSG benchmark gates.

- [x] **Phase 26: Seam Injection & Coplanar DSU Allocation Optimization (Sprint 23)**
    - [x] Hoist `candidates`, `cut_params`, and `params` in `inject_cap_seam_into_barrels` (`propagate.rs`).
    - [x] Pre-size coplanar index and group sets/maps in `coplanar_groups.rs`.
    - [x] Pre-allocate `PlanarPointGridIndex` bins and reuse output vectors in `planar.rs` and `cdt.rs`.
    - [x] Verify focused pipeline/repair tests, format, clippy, nextest, and CSG benchmark gates.

- [x] **Phase 27: Corefinement & Seam Propagation Allocation Optimization (Sprint 24)**
    - [x] Hoist `injections` and `pts` allocations in `propagate_seam_vertices_impl` (`propagate.rs`).
    - [x] Define and integrate `CorefinerScratch` in `corefine.rs` and `fragment_refinement.rs`.
    - [x] Pre-size `frags` in `boolean_csg.rs` and `SeamVertexMap` in `corefine.rs`.
    - [x] Verify `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, full `cargo nextest run --all-features` (968 tests), focused `cargo nextest run --all-features csg` (346 tests), doctests, rustdoc, and `cargo bench --bench csg_performance csg_union_cube_cube -- --warm-up-time 1 --measurement-time 2 --sample-size 10` (median 205.14 us; p=0.18, no statistically significant change).

- [x] **Phase 28: Intersection Segment Calculation Stack-Allocation Optimization (Sprint 25)**
    - [x] Refactor `edge_crossings_interval` in `segment.rs` to use stack-allocated array.
    - [x] Verify `cargo fmt --check`.
    - [x] Verify `cargo clippy --all-targets --all-features -- -D warnings`.
    - [x] Run full test suite (968 tests).
    - [x] Verify `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`.
    - [x] Run benchmark verification tests.

- [x] **Phase 29: Parallel Read Sharing & Contiguous Curvature Optimization (Sprint 26)**
    - [x] Introduce covariant `SharedGhostToken` read sharing in `permission::token` and `cell` to allow contention-free parallel reads.
    - [x] Implement thread-safe parallel BVH queries using shared tokens.
    - [x] Parallelize AABB precomputation and broad-phase intersection search using Moirai task parallelism with thread-local scratch vectors.
    - [x] Parallelize classification face preparation in GWN.
    - [x] Reorganize mean curvature estimation to use contiguous, flat `Vec` storage arrays indexed by `VertexId` offset instead of sparse `HashMap` accumulators.
    - [x] Verify formatting (`cargo fmt --check`).
    - [x] Verify lint rules (`cargo clippy --all-targets --all-features -- -D warnings`).
    - [x] Run full test suite (968 tests).
    - [x] Verify documentation compilation (`RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`).
    - [x] Run benchmark verification tests.

- [x] **Phase 30: Vertex Welding Allocation & Coplanar pre-sizing Optimization (Sprint 27)**
    - [x] Introduce `query_radius_to` in `spatial_hash.rs` to append matching indices directly into a pre-allocated vector.
    - [x] Refactor greedy topological clustering in `MeshWelder::weld` to reuse a single `candidates` query buffer.
    - [x] Replace the sparse `cur_face_verts` HashMap in `MeshWelder` with a flat contiguous Vec indexed directly by face ID offsets, converting $O(\log F)$ lookups into $O(1)$ slice access.
    - [x] Pre-size `id_map` in `coplanar_dispatch.rs` using `HashMap::with_capacity(unique_list.len())` to prevent map resizing and rehashing.
    - [x] Verify formatting (`cargo fmt --check`).
    - [x] Verify lint rules (`cargo clippy --all-targets --all-features -- -D warnings`).
    - [x] Run full test suite (968 tests).
    - [x] Verify documentation compilation (`RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`).
    - [x] Run benchmark verification tests.

- [x] **Phase 31: SVDAG Memory Optimization & Pre-sizing (Sprint 28)**
    - [x] Introduce `with_capacity` constructor and `finalize()` method in `SparseVoxelDag` to release internal construction-only deduplication maps and reclaim ~60% memory.
    - [x] Call `svo.finalize()` inside SVO `from_mesh` rasterization.
    - [x] Pre-size result DAG and memoization tables inside `MergeContext` in `boolean.rs` using capacity heuristics, and call `result.finalize()` before returning.
    - [x] Verify formatting (`cargo fmt --check`).
    - [x] Verify lint rules (`cargo clippy --all-targets --all-features -- -D warnings`).
    - [x] Run full test suite (968 tests).
    - [x] Verify documentation compilation (`RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`).
    - [x] Run benchmark verification tests.

- [x] **Phase 32: Hex-to-tet Fixed-Capacity Decomposition [patch]**
    - [x] Owner: Codex; scope: `src/application/hierarchy/hex_to_tet.rs`.
    - [x] Replace per-cell unique-vertex, decomposition, and face-key
      allocations with fixed-capacity storage and direct canonical ordering.
    - [x] Preserve native-precision volume validation and converted topology.
    - [x] Verify 4/4 focused conversion tests, 932/932 all-feature library
      tests, formatting, Clippy, 6/6 doctests, and warning-denied rustdoc.
    - [x] Verify release LLVM output drops the library from 400,041 to 398,569
      lines and the canonical triangle key from general-sort expansion to a
      57-line compare-swap helper.
    - [x] Record residual: no runtime throughput claim is made without a
      matched Criterion baseline; the evidence is allocation and codegen
      structure for this slice.

- [x] **Phase 33: Exercise Real Hexahedral Conversion [patch]**
    - [x] Owner: Codex; scope: `src/application/hierarchy/hex_to_tet.rs`,
      `src/domain/grid.rs`, `benches/hex_to_tet_performance.rs`,
      `Cargo.toml`, and `README.md`.
    - [x] Replace tetrahedral-only conversion fixtures with a triangulated
      hexahedral fixture that reaches the conversion branch.
    - [x] Add value-semantic coverage for converted cell count, topology, and
      non-degenerate tetrahedral volumes.
    - [x] Add a bounded Criterion target for the real conversion workload and
      compare the current implementation against its parent revision: 1.0689 ms
      current versus 1.0987 ms parent for 512 cells, with overlapping ranges.
    - [x] Verify 4/4 focused tests, 932/932 all-feature library tests,
      benchmark smoke, formatting, Clippy, 6/6 doctests, and warning-denied
      rustdoc.
    - [x] Record residual: the matched benchmark does not establish a
      statistically significant runtime change; the delivered claim remains
      fixture correctness plus allocation/codegen structure.

- [x] **Phase 34: Share Orient-Outward Face Topology [audit]**
    - [x] Owner: Codex; scope: `src/domain/mesh/indexed.rs`.
    - [x] Evaluate extracting scalar-independent undirected face-edge
      construction from
      `IndexedMesh::orient_outward` into one non-generic helper.
    - [x] Preserve orientation, nesting, signed-volume, and normal contracts
      in the retained implementation; focused orientation tests remained 4/4.
    - [x] Reject the candidate: `orient_outward` fell from 2,073 to 1,954
      LLVM lines, but the helper added 144 lines and total release output rose
      from 399,675 to 399,700 lines. No production code change is retained.

- [x] **Phase 35: Retain-Component Remap Memory Audit [patch]**
    - [x] Owner: Codex; scope: `src/domain/mesh/indexed.rs`.
    - [x] Avoid allocating reconstruction and remap storage when all connected
      components meet the retention threshold.
    - [x] Replace `Option<VertexId>` and `Option<FaceId>` remap vectors with
      compact sentinel-backed `u32` storage while preserving face, vertex,
      attribute, and label results.
    - [x] Verify focused component-retention tests, generic scalar coverage,
      full format/lint/test/doc gates, and release LLVM output against the
      current baseline: 399,422 lines versus 399,675 before the slice.
    - [x] Record residual: the change establishes no-op allocation avoidance,
      compact remap storage, and lower release codegen; no runtime throughput
      claim is made without a matched benchmark.

- [x] **Phase 36: Hex Vertex-Order Adjacency Storage [patch]**
    - [x] Owner: Codex; scope: `src/application/hierarchy/hex_to_tet.rs`.
    - [x] Replace per-cell `HashMap<VertexId, Vec<VertexId>>` adjacency
      construction with bounded fixed storage for the eight-node topology.
    - [x] Keep adjacency construction and neighbor queries non-generic so
      scalar-dependent recovery monomorphizes only the geometric kernel.
    - [x] Preserve recovered-order selection, decomposition validity, and
      fallback behavior; 4/4 focused conversion tests and 933/933 all-feature
      library tests pass.
    - [x] Reject the first fixed-storage form's sort path: it raised release
      LLVM output to 401,983 lines. The retained deduplicated linear-membership
      form is 399,822 lines versus 399,422 before the slice.
    - [x] Verify the bounded benchmark: 398.10 us median on 512 cells; the
      final form improved 7.4178% over the preceding fixed-storage form
      (p < 0.05), following that form's 63.046% improvement over the stored
      pre-slice baseline. One severe outlier occurred in the 10-sample run.
    - [x] Verify formatting, Clippy, doctests, and warning-denied rustdoc.
      Residual: the benchmark result is workload-specific and the codegen
      output is 400 LLVM lines above Phase 35; no broader runtime claim is made.

- [x] **Phase 37: Pack Adjacency Rows [patch]**
    - [x] Owner: Codex; scope: `src/domain/topology/adjacency.rs` and its
      topology tests.
    - [x] Replace the three nested `Vec<Vec<...>>` adjacency families with
      contiguous packed rows and offsets while preserving the public query
      slices and invalid-ID behavior.
    - [x] Preserve duplicate-face defensive deduplication and connected-
      component semantics.
    - [x] Verify the packed layout analytically: the 64×64 benchmark mesh has
      4,225 vertices and 8,192 faces, so the former three nested families
      carried 16,642 inner `Vec` headers (399,408 bytes at 24 bytes each),
      while packed offsets require 16,645 `usize` entries (133,160 bytes);
      value buffers remain contiguous 4-byte index storage. This is a layout
      bound, not a process-RSS measurement.
    - [x] Verify the bounded benchmark: packed construction is 257.10 us
      median ([232.53, 274.79] us) versus 680.11 us ([651.04, 702.11] us)
      for the parent nested-row implementation on the same 64×64 grid. The
      independent runs establish a workload-specific construction reduction;
      the automatic cross-worktree Criterion delta was discarded after the
      shared target reused the parent binary.
    - [x] Run full Gaia gates: formatting, warning-denied all-target Clippy,
      934/934 all-feature library nextest tests with one skipped, 6/6
      doctests with 39 ignored, and warning-denied all-feature rustdoc.
    - [x] Verify final release codegen at 400,732 LLVM lines versus 399,822
      before the slice (+910); benchmark smoke passes. Residual: the codegen
      increase is accepted for the measured construction and layout result,
      and no broader throughput or process-RSS claim is made.

- [x] **Phase 38: Inline Boundary Loop Links [patch]**
    - [x] Owner: Codex; scope: `src/application/watertight/seal.rs` and its
      boundary-loop tests.
    - [x] Evaluate inline-two/spill storage and an indexed contiguous link
      arena; the three focused semantic tests and `cargo check --lib
      --all-features` passed for the candidate forms.
    - [x] Reject both candidate forms on release codegen: direct
      `HashMap<VertexId, BoundaryLinks>` measured 402,102 LLVM lines and the
      indexed `HashMap<VertexId, usize>` arena measured 402,246, versus the
      400,732 Phase 37 baseline. The indexed arena was +1,514 lines and did
      not recover the monomorphization cost.
    - [x] Restore the original `HashMap<VertexId, Vec<VertexId>>` path after
      the rejection. No runtime, allocation, or process-memory improvement is
      claimed; the inline/spill design remains an audit residual for a future
      measurement-backed implementation.

- [x] **Phase 39: Consolidate CSG Boundary Loop Tracing [patch]**
    - [x] Owner: Codex; scope: `src/application/csg/arrangement/stitch.rs` and
      `src/application/csg/arrangement/patch.rs`.
    - [x] Use one non-generic boundary-loop DFS implementation for stitching
      and patching, preserving the callers' distinct path and output limits:
      `512/512` for stitching and `MAX_PATCH_LOOP * 4` traversal with a
      `MAX_PATCH_LOOP` output cap for patching.
    - [x] Verify closed loops, figure-8 inner-cycle extraction, patch filling,
      arrangement volume, and watertightness: 210/210 focused arrangement
      tests pass and the full all-feature library gate passes 934/934 with one
      skipped.
    - [x] Verify release codegen: 399,937 LLVM lines versus 400,732 before the
      slice (-795); the duplicate patch-local DFS is removed and one shared
      `stitch::trace_loops` symbol remains at 683 LLVM lines.
    - [x] Run formatting, warning-denied Clippy, doctests (6/6 with 39
      ignored), and warning-denied all-feature rustdoc. Residual: this is a
      codegen/monomorphization improvement; no runtime-throughput or process-
      memory improvement is claimed without a matched benchmark.

- [x] **Phase 40: Hoist BCC Boundary Adjacency [patch]**
    - [x] Owner: Codex; scope: `src/application/delaunay/dim3/lattice.rs` and
      its BCC mesher tests.
    - [x] Evaluate the non-generic boundary adjacency hoist; `cargo check
      --lib --all-features` passed for the candidate.
    - [x] Reject the hoist on release codegen: 400,983 LLVM lines versus the
      399,937 Phase 39 baseline (+1,046). The helper and six closure bodies
      outweighed the intended generic-fanout reduction.
    - [x] Restore the original scalar-generic source. No runtime, allocation,
      or process-memory improvement is claimed; the hoist remains a residual
      for a future implementation with lower emitted helper cost.

- [x] **Phase 41: Hoist Component Analysis Core [patch]**
    - [x] Owner: Codex; scope: `fragment_analysis.rs` and
      `fragment_classification.rs`.
    - [x] Replace the single-instantiation callback/generic edge-analysis
      helper with a non-generic normalized-edge core; preserve source-boundary
      connectivity and the existing component-root contract.
    - [x] Verify classification value semantics, release LLVM-line output, and
      the focused/full Gaia gates. Focused classification: 4/4; arrangement:
      210/210; full native: 934/934; doctests: 6/6 with 39 ignored; clippy,
      rustdoc, and format checks pass. Release codegen is 399,858 LLVM lines /
      7,595 copies versus the Phase 39 baseline of 399,937 / 7,598. This is
      a codegen/monomorphization result; no runtime-throughput or process-memory
      improvement is claimed without a matched benchmark.

- [x] **Phase 42: Pack Marching-Cubes Edge Cache [perf]**
    - [x] Owner: Codex; scope: `src/domain/geometry/tpms/marching_cubes.rs`,
      its value-semantic tests, and a focused TPMS benchmark.
    - [x] Replace the hash-keyed per-edge cache with three bounded axis-aligned
      edge arrays; preserve shared-edge identity, output topology, and normals.
      The cache now stores `3 * n * (n + 1)^2` raw `u32` slots and uses the
      existing `u32::MAX` invalid-mesh-ID invariant, removing hash keys,
      bucket metadata, and the `Option<VertexId>` occupancy discriminant. At
      resolution 24, the slot payload is 45,000 `u32` values (180,000 bytes),
      excluding the three vector headers; no process-RSS reduction is claimed.
    - [x] Verify TPMS value semantics: 38/38 focused tests pass, including
      x-, y-, and z-axis shared-edge identity. Matched Criterion runs use 10
      samples with 1 s warmup and 2 s measurement: the pre-change Gyroid sphere
      baseline is 12.030 ms [11.630, 12.357], and the final packed-cache run is
      4.830 ms [4.479, 5.446] with one severe outlier, approximately 60%
      lower by median. Release `cargo llvm-lines --release --lib` reports
      397,595 lines / 7,555 copies versus Phase 41's 399,858 / 7,595; no
      unsupported runtime or RSS claim is made.

- [x] **Phase 43: Remove TPMS Closure Wrapper Instantiations [patch]**
    - [x] Owner: Codex; scope: `src/domain/geometry/tpms/mod.rs`,
      `src/domain/geometry/tpms/marching_cubes.rs`, and the existing TPMS
      semantic/benchmark lanes.
    - [x] Replace the two per-surface closure wrappers around the `Tpms` trait
      with one private statically-dispatched evaluator contract; preserve the
      public closure-based `extract` API and custom-`Tpms` behavior.
    - [x] Retain on evidence: release codegen is 397,145 LLVM lines / 7,555
      copies versus 397,595 / 7,555 for Phase 42; the matched TPMS benchmark
      is 3.7302--3.8800 ms and Criterion reports -16.325% median change
      (p < 0.05). No dynamic-dispatch, memory, or total-instantiation claim
      is made.

- [x] **Phase 44: Reuse Hex Decomposition Quality [perf]**
    - [x] Owner: Codex; scope: `src/application/hierarchy/hex_to_tet.rs`,
      its value-semantic tests, and the existing hex-to-tet benchmark lane.
    - [x] Return the selected decomposition quality from the existing selector
      so recovered-order ranking does not recompute tetrahedral volumes; keep
      the five-versus-six selection contract and native-scalar arithmetic.
    - [x] Retain on evidence: the confirmation benchmark is 453.55 us median
      [441.51, 466.43] versus 549.17 us immediately before the change;
      Criterion reports -37.835% against its stored baseline (p < 0.05).
      Release codegen remains 397,145 LLVM lines / 7,555 copies. The first
      sample was noisy at 730.60 us and is retained as a host-noise observation,
      not as the performance claim. Full nextest is 939/939 with one skipped.

- [x] **Phase 45: Right-Size Hex-to-Tet Face Storage [perf]**
    - [x] Owner: Codex; scope: `src/application/hierarchy/hex_to_tet.rs`,
      its value-semantic tests, and the existing hex-to-tet benchmark lane.
    - [x] Replace the input-face multiplier reservation with a topology-derived
      upper bound: six tetrahedra × four faces per hexahedral cell plus the
      original face count for preserved non-hexahedral cells; keep capacity
      arithmetic saturating and the map operation type-independent.
    - [x] Retain on evidence: the logical reservation for the 512-cell
      structured input falls from 18,432 to 12,288 entries (33.3% lower).
      The matched benchmark is 449.76 us [439.68, 460.58], with no change
      detected by Criterion (p = 0.59); the mixed-cell bound test is included
      in 5/5 focused tests. Release bench codegen is 74,910 LLVM lines /
      2,060 copies versus 74,907 / 2,060, so no specialization reduction is
      claimed and no RSS or allocator-byte claim is made. Full nextest is
      940/940 with one skipped.

- [x] **Phase 46: Tetrahedral and Generic Seam Audit [audit]**
    - [x] Audit `TetrahedralMeshBuilder`, `P2MeshConverter`, and the public
      `Cell` representation for a safe next monomorphization or storage slice.
    - [x] Retain the existing design: face identity, validation, and cell
      construction are already scalar-independent; the builder's release
      artifact has one 404-LLVM-line `tetrahedron` specialization. Do not add
      a registry seam to P2 conversion without a shipped Gaia instantiation
      and matched benchmark.
    - [x] Record residual: `Cell` stores public `Vec` fields consumed by
      hierarchy, Delaunay, quality, and indexed-mesh code, so replacing them
      with inline topology would be a public contract change requiring an
      ADR and consumer migration rather than a local optimization slice.

- [x] **Phase 47: Public Mesh Family Book and Figure Gallery [docs]**
    - [x] Owner: Codex; scope: `docs/book/`, the book gallery binary/modules, and
      synchronized documentation/checklist entries.
    - [x] Add a Gaia-owned mdBook that defines the exhaustive-by-public-family
      mesh coverage boundary and records Gaia as the Atlas mesh-generation SSOT.
    - [x] Generate deterministic SVG sheets and a manifest from real public
      mesh builders for 37 primitive, 4 successful channel, and 6 topology
      cases. The manifest records two blocked branching builders with their
      exact errors instead of treating them as successful figures.
    - [x] Convert all three sheets with `rsvg-convert` and inspect the review
      rasters: `outputs/book-review/primitive-mesh-families.png`,
      `outputs/book-review/channel-mesh-families.png`, and
      `outputs/book-review/topology-mesh-families.png`. No successful panel has
      clipped labels, an empty mesh, or an off-canvas projection; TPMS panels
      are dense but remain readable at the review scale.
    - [x] Build the book with `mdbook build docs/book`; the HTML output contains
      all three SVG assets and the linkcheck2 backend completes without errors.
    - [x] The gallery generator compiles and runs through a direct `rustc`
      supplementary check against the existing Gaia library artifact. A fresh
      Cargo check is currently blocked before Gaia compilation by the peer
      `ritk-registration` manifest error requiring `example.name`; this is
      retained as verification residual rather than hidden.

- [x] **Phase 48: Mesh Builder Input and Branch Stability [safety]**
    - [x] Owner: Codex; scope: `ChannelPath::new`,
      `SweepMesher::sweep_variable`, and branching Boolean composition.
    - [x] Replace the input-dependent `ChannelPath::new` assertion with
      `ChannelPathError`, validate finite/non-degenerate waypoints, freeze
      waypoint storage as `Box<[Point3r]>`, and make `segment_direction` safe
      for out-of-range indices.
    - [x] Make variable sweep length mismatch a surfaced `SweepError` instead
      of an empty mesh; the mismatch path leaves the vertex pool unchanged.
      Focused nextest passes 4/4, including the matching-scale kernel path.
    - [x] Verify library and gallery binary checks, `clippy --lib -D warnings`,
      and warning-clean `cargo doc --no-deps` against the changed public API.
    - [x] Validate branching dimensions, angle, daughter count, resolution,
      and capacity arithmetic before mesh allocation. Pre-size each tube from
      its topology and retain only first/previous rings, reducing temporary
      ring-index storage from axial-by-angular to angular-only without a
      runtime claim.
    - [x] Reject watertight-but-incomplete Boolean results when a daughter
      outlet region or its analytical outlet neighborhood is absent. The
      focused regression covers the previously observed straight-tube false
      positive.
    - [x] Repair the branching Boolean watertightness contract. Outward tube
      winding, conditional CSG normalization outside the stable `0.5..=10.0`
      diagonal band, and scale-aware operand snap cells make the documented
      bifurcation and trifurcation representatives watertight while preserving
      every daughter outlet region.
    - [x] Audit sequential binary CSG and exact/smooth SDF alternatives. Both
      remained invalid for the representative branch geometry (the SDF
      boundary was non-manifold). Removing internal daughter start caps also
      remained non-watertight, so no approximation or fallback was shipped.

- [x] **Phase 49: Deterministic Volume Gallery Regeneration [stability]**
    - [x] Owner: Codex; scope: `src/application/delaunay/dim3/lattice.rs`,
      `src/application/csg/boolean/indexed.rs`,
      `src/application/csg/arrangement/boolean_csg.rs`,
      `src/application/csg/arrangement/coplanar_dispatch.rs`,
      `src/application/csg/arrangement/coplanar_groups.rs`,
      `src/application/csg/arrangement/fragment_refinement.rs`,
      `src/application/csg/arrangement/mod.rs`, focused regressions, gallery
      artifacts, and synchronized book/PM entries.
    - [x] Audit the same gallery inputs across fresh runs. SDF volume counts
      changed from `V=158 F=1016 C=430` to `V=158 F=1062 C=453`; branching
      errors changed from `4/15` to `7/14`. The unreviewed regeneration was
      restored, preserving the previously inspected sheets.
    - [x] Canonicalize SDF macro-block order, broad-phase candidates, CSG
      arrangement/repair traversal, and union-find inputs. The focused
      regression compares repeated same-process results; two consecutive fresh
      gallery runs have identical manifest and topology SVG SHA-256 hashes.
      The stable manifest values are SDF `V=158 F=1000 C=422`, bifurcation
      `V=414 F=824`, and trifurcation `V=909 F=1814`.
    - [x] Resolve the CSG watertightness defect without a fallback or
      fabricated result. The previous branch blocker counts `4/15` are retained
      as historical audit evidence; current builders pass the canonical report.
    - [x] Verification: `cargo fmt --check`, `git diff --check`, focused
      `cargo nextest` (9/9), `cargo clippy --lib --offline -- -D warnings`,
      `cargo check --bin book_mesh_gallery --offline`, `cargo doc --no-deps
      --offline`, `cargo test --doc --offline`, `mdbook build docs/book`, and
      `mdbook test docs/book` all pass on the delivered tree.

- [x] **Phase 50: Watertightness Evidence and Pages Publication [docs]**
    - [x] Generate a watertightness sheet from Gaia's canonical report using
      closed, open, non-manifold, and inconsistent-orientation concrete mesh
      cases; render successful branch Boolean unions as real panels and retain
      typed rejection handling for future invalid cases.
    - [x] Add the watertightness chapter and generated manifest, documenting
      the exact report values and the no-fabricated-geometry boundary.
    - [x] Add the pinned GitHub Pages workflow. Pull requests regenerate and
      verify the book; successful `main` builds deploy the exact mdBook HTML
      artifact through the `github-pages` environment.
    - [x] Convert and inspect the watertightness sheet raster, then run the
      exact local book and full Rust gates on the final revision. The reviewed
      raster has no off-canvas geometry or clipped labels, includes every
      analytical failure highlight, and contains only validated branch output.
    - [x] Verify the final `main` Pages deployment and live HTTP response after
      merge commit `94db9783`: workflow run `30851106193` completed the build
      and `github-pages` deployment `5733331735` for that SHA. The root book,
      watertightness chapter, and diagnostics SVG each return HTTP 200 at
      `https://ryancinsight.github.io/gaia/`; the live chapter contains the
      validated bifurcation/trifurcation counts.

- [x] **Phase 51: CSG Normalization Ownership [perf]**
    - [x] Audit the CSG normalization boundary for avoidable operand clones;
      the prior direct-transform remap candidate was rejected after matched
      Criterion runs reported a normalized n-ary regression of `+3.9%` to
      `+26.8%`.
    - [x] Keep the established normalized remap path for out-of-band geometry
      and introduce a static borrowed/owned operand view. Stable
      `0.5..=10.0` combined-diagonal inputs now borrow their original meshes;
      only the scale-normalized path materializes transformed storage.
    - [x] Add a value-semantic structural regression covering the borrowed
      stable path and owned scaled path, plus the scaled n-ary CSG benchmark
      workload. No runtime or RSS improvement is claimed from the noisy
      shared-host reruns; the delivered claim is reduced common-path mesh and
      spatial-hash clone work.
    - [x] Synchronize the README and mesh-generation contract with the
      normalization ownership rule.
    - [x] Run the final Gaia format, clippy, nextest, doctest, rustdoc, and
      benchmark smoke gates on the exact working revision. Scoped format and
      `git diff --check` pass; clippy is warning-clean; nextest is 945/945
      with one skipped; doctests are 6/6 with 39 ignored; rustdoc and mdBook
      verification pass. The short scaled n-ary benchmark measures
      `677.92 us [636.92, 706.76]`; shared-host variance prevents a runtime
      improvement claim. The unrelated repository-wide Leto format residual
      remains outside this Gaia scope.

- [ ] **Phase 52: Mesh-library Gap Audit and Native Validation [audit]**
    - [x] Compare Gaia's public meshing surface against primary CGAL, Gmsh,
      TetGen, and libigl documentation; record present capability, confirmed
      gaps, evidence boundaries, and dependency-ordered follow-up work in
      `docs/mesh_library_gap_audit.md`.
    - [x] Fix native-precision quality validation: triangle metrics, threshold
      comparisons, and reductions remain in `T`, with `f64` conversion only at
      the report boundary. Reject non-finite metrics from degenerate faces.
    - [x] Fix watertightness semantics: require finite positive signed volume,
      reject globally inverted closed surfaces, and accept valid non-spherical
      topology through `assert_watertight`.
    - [x] Add value-semantic tests for `f32` quality validation, degenerate
      quality rejection, inverted surfaces, torus topology, and direct 3-D
      Bowyer-Watson output invariants.
    - [x] Activate the CFD cell-quality module and add native tetrahedral
      volume, radius-edge, minimum-dihedral, normalized-volume, sliver, and
      invalid-cell coverage for `f32` and `f64`.
    - [x] Add explicit native-precision tetrahedral acceptance criteria for
      radius-edge, minimum dihedral angle, normalized volume, and optional
      maximum cell volume. Classify sliver candidates, other shape failures,
      oversized cells, and invalid cells without hidden defaults.
    - [x] Add explicit native-precision Aequitas-typed boundary-facet criteria
      for angle, dimensionless edge-length ratio, and optional SI length. Compose them
      with cell criteria by single-cell face incidence; reject malformed
      boundary topology and cover `f32`/`f64`, sizing, invalid-face, and
      malformed-cell cases.
    - [x] Add an explicit opt-in self-intersection status/error path without
      adding BVH work to the default watertight check; cover crossing and
      clean-mesh value semantics.
    - [ ] Add constrained 3-D Delaunay refinement after the predicate contract,
      feature-consumer criteria, sizing-field contract, and termination gates
      are defined; no state-of-the-art refinement capability is claimed before
      those gates.
    - [x] Collect the exact-final-revision gates: format, warning-denied
      all-target Clippy, full 967/967 native nextest with one skipped,
      warning-denied Rustdoc, mdBook test/build with linkcheck2, and
      `git diff --check` pass. All eight runnable doctests pass; 39 additional
      doctests remain intentionally ignored. No controlled runtime or RSS
      improvement claim is made; benchmark evidence remains required for the
      open refinement and optimization items.

- [x] **Phase 53: CSG Boolean Vertical Hierarchy [arch]**
    - [x] Audit `src/application/csg/boolean/indexed.rs` and its tests for
      distinct operation-family ownership and select one complete leaf split
      that preserves the public API and value semantics.
    - [x] Move the selected operation family into a named dedicated module;
      keep imports explicit, retain one canonical implementation, and delete
      the superseded inline ownership.
    - [x] Preserve the rectangular-prism union value tests with an explicit
      private-leaf import and synchronize the new leaf module documentation.
    - [x] Verify formatting, warning-denied all-target Clippy, focused and full
      nextest (975 started, one skipped), doctests, rustdoc, and
      `git diff --check` on the exact revision.
    - [x] Owner: Codex, lane `fix/gaia-csg-hierarchy`, scope limited to the
      Boolean implementation/test leaves and this checklist entry.

- [x] **Phase 54: CSG Operand-Normalization Ownership Leaf [arch]**
    - [x] Audit the coordinate-normalization family and its borrowed-versus-
      owned operand invariant against the current Boolean call sites.
    - [x] Move the cohesive normalization family into the named private
      `boolean::normalization` leaf with explicit imports, preserving the
      public API and canonical Boolean helpers.
    - [x] Preserve value-semantic Boolean coverage and synchronize the leaf
      module documentation. The stable unit-scale path still borrows meshes;
      only out-of-band geometry materializes transformed storage.
    - [x] Verify formatting, warning-denied all-target Clippy, focused 3/3 and
      full nextest (975/975 with one skipped), doctests (9/9 with 39 ignored),
      rustdoc, and `git diff --check` on the exact revision.
    - [x] Owner: Codex, lane `fix/gaia-degenerate-collapse`, scope limited to
      the normalization leaf, its call-site imports, tests, and this checklist
      entry.

- [x] **Phase 55: Branching Tube Ownership Leaf [arch]**
    - [x] Audit the closed-tube operand family and its ring-frame, region-label,
      and snap-cell invariants against the branching composition call sites.
    - [x] Move that cohesive geometry family into the private
      `channel::branching::tube` leaf with explicit imports, preserving the
      public branching builder API and Boolean composition.
    - [x] Preserve value-semantic branching and watertightness coverage while
      reducing `branching.rs` from 507 to 364 lines; the new tube leaf is 127
      lines and the implementation remains allocation-bounded by caller caps.
    - [x] Verify formatting, warning-denied all-target Clippy, focused nextest
      7/7, and `git diff --check` on the exact revision.
    - [x] Owner: Codex, lane `audit/gaia-conformance`, scope limited to the
      branching tube leaf, call-site imports, tests, and this checklist entry.

- [ ] **Phase 56: CSG Degenerate-Face Cleanup Leaf [arch]**
    - [ ] Audit the degenerate-face collapse helper and its shared union-find
      invariant against the current Boolean repair call sites.
    - [ ] Move that cohesive cleanup family into a named private leaf with
      explicit imports, preserving the public API and canonical helper.
    - [ ] Preserve value-semantic Boolean repair coverage and synchronize the
      module documentation.
    - [ ] Verify formatting, warning-denied all-target Clippy, focused and full
      nextest, doctests, rustdoc, and `git diff --check` on the exact revision.

## gap-audit-2026-08-20 (owner: atlas-gap-audit)

Execution steps for the board seeded in `backlog.md` at `4980732`. Ordered by
triage: correctness, then architecture required for correctness, then missing
verification, then documentation, then hygiene. Each step's completion
condition is the item's acceptance oracle in `backlog.md`; do not restate it
here.

- [x] Audit pass: static evidence only (no build, no test run, detached tree
      left as found). Findings filed as GAIA-001 .. GAIA-015 in `backlog.md`.
- [x] Documentation drift fixed in place: removed the `application/pipeline/`
      row from the `README.md` directory tree — the directory does not exist
      (`src/application/` holds channel, csg, delaunay, hierarchy, quality,
      watertight, welding).
- [ ] GAIA-003 — burn down `Real` toward the `Scalar` seam, module family by
      module family; each increment lowers a `Cargo.toml` ratchet count.
    - [ ] Family `src/domain/geometry` (155 sites, 7 files): generic types
      over `T: Scalar` with `f64` defaults; delete the family's
      concrete-`Real` helper surface.
- [ ] GAIA-005 — convert the 39 ignored doctests, module by module.
- [ ] GAIA-008 — add `cargo deny`, `cargo machete`, and `cargo semver-checks`
      to CI; retire the hand-run semver comparisons recorded above.
- [ ] GAIA-012 — add bench and example runtime budgets to CI.
- [ ] GAIA-010 — backfill the as-built ADRs, trigger-driven, one per touching
      item.
- [ ] GAIA-011 — add the theory chapters to the book.
- [ ] GAIA-013 — GAIA-LINT-1 burn-down; correct the stale "4 production sites"
      comment (the measured count is 2) in the first increment that touches
      the ratchet table.
- [ ] GAIA-014 — migrate to edition 2024.
- [ ] GAIA-015 — deliver or explicitly de-scope constrained 3-D refinement and
      remeshing; re-verified 2026-08-20 as still absent from the tree.
