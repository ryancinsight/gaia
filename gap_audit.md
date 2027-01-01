## [patch] Binary allocation ownership (#518)

On 6dc01ec neither binary selected the provider for global Rust allocations.
The same observer also missed both allocations after the provider upgrade
alone. Selecting Mnemosyne at the binary roots exposes the requested 4097
bytes and the corresponding release of the same address. The free hook
reports the backing block size, which includes any allocator padding.
This check covers the Rust global allocator. Foreign memory and device
storage require separate owner checks.

# Gaia provider compatibility audit

## [patch] Deferred grid allocation (#514)

At 1d88b15 an 18-node grid reserved 28 unused hash entries. The lattice
builder now reserves vertex storage alone. Both splits keep zero bucket
capacity until lookup. Welding the far corner then indexes all 18 nodes
and returns the existing ID 17. Eager pool constructors remain unchanged.

## [minor] Indexed tetrahedral nodes (#273)

On fd2489d the first tetrahedron failed with duplicate identifiers for
a step of 0.00005 in default millimetres. The same numeric step with
explicit metres worked because the weld length rescales. Both splits now
preserve all 125 nodes, including for 50 nm expressed in metres. The exact
integer lattice determinants are positive and sum to 384, or six times
the 64-cell volume. Half an ulp at origin 1 still fails as degenerate.

The existing vertex methods document welding, which coordinate-only
tetrahedra use for sharing. Keep that contract. Indexed input appends
distinct records and defers spatial hashing to the first explicit weld.
The regular grid needs no lookup array because the checked iteration order
defines each ID. This removes four bytes of ID storage per node. The pool
still reserves hash capacity.

An isolated comparison with Kwavers 588074a5 used 5 × 4 × 3 nodes, origin
(-9, 3, 7) and pitch (1, 2, 3) scaled by 50 µm and 50 nm. With explicit
metres, coordinates and volumes match bitwise. All 144 element vertex
sets, adjacency sets and 104 oriented boundary faces match. Positive
orientation changes the local ordering of 72 elements. At 50 µm, 16
quality results differ by up to four representable steps. At 50 nm all
match. These observations do not establish an error bound or solver
equivalence. Kwavers #1664 remains open.

## [patch] Example source ownership (#511)

The old file-to-target comparison rejected the two shared bore modules
after both public commands ran. The revised test starts from locked Cargo
metadata and follows external Rust module declarations with the source
scanner. Its scope is static reachability. The build and the example tests
separately exercise the selected configuration. A commented declaration
cannot make an orphan pass.

## [patch] Through-bore references (#510)

The sphere example on [#508](https://github.com/ryancinsight/gaia/pull/508)
reports 0.9214 mm³ because it counts only the central cylinder. The
corrected radial integral agrees with the independent central cylinder
plus two spherical caps. The union, intersection and difference have
continuous volumes 4.7328, 0.9640 and 3.2248 mm³ respectively.
The tessellated outputs differ by 0.029829, 0.001962 and 0.027408 mm³,
below the 0.031861 mm³ bound from the two input discretizations.

The cube and sphere cases share the operation loop and rejection checks.
Both return Euler characteristics 2, 2 and 0. The six STL files match
the pre-change bytes. The separate CFDrs lower-pole contact and its
unregistered command are tracked in [CFDrs #891](https://github.com/ryancinsight/CFDrs/issues/891).

## [minor] Buffered mesh export (#505, #506, #507)

At the [#502 candidate](https://github.com/ryancinsight/gaia/pull/502/commits/a60c7777c1a0a0b2a79bdf39c1893b04ae17cfaa),
the five OpenFOAM writes separately returned success with the target file
empty. The cube example on main reported three successful STL files even
though all three were empty. Ordinary output has 12 triangles per file,
so the 84-byte prefix and 50 bytes per triangle require 684 bytes.

The shared file owner checks the final flush. The borrowed stream API
remains composable. The Unix regressions in `tests/file_completion.rs`
set a child-only file-size limit, divert other parts to a character
device and require a file-size error. Successful polyMesh output matches
all 5,278 bytes captured before the change. This checks serialization,
not the topology question in #274.

## [patch] Normal reduction range (#501)

At b47b2f7 five public regressions fail. Six equal area vectors can have
finite component sums but infinite total length. The cancellation check
then treats aligned vectors as opposites. Weight products can also vanish
before summation. A common binary exponent keeps the vector and length
sums comparable in one pass without retaining faces. The indexed path
still uses only its result buffer and requires representable partial
component sums. A nonfinite sum retains the stored vertex normal.
The public tests cover both supported scalar formats and every binary
power from the least subnormal to the highest finite exponent.

## [minor] Borrowed normals and OBJ output (#497, #498)

At 0e8cc85b the two writers allocate 152 scratch bytes together on the test triangle, panic on an invalid vertex or emit partial output for a bad UV. [Regressions](tests/obj_storage.rs) check zero scratch allocations with a preallocated sink and a single normals buffer. [Design](src/domain/mesh/indexed/normal-export.md) records ordering and failure guarantees. Fresh registry qualification remains open.

## [patch] Tetrahedral grid construction

At de34d96 the public translated grid keeps the zero origin, a 2²⁰ by 1 by 2⁻¹⁰ box labels a side as inlet, and an axis of usize::MAX panics. The 0.17.3 candidate uses the stored endpoint planes, checks counts before reservation and labels directly. See [public regressions](tests/structured_grid.rs). The count proof covers index representability, not physical memory availability. The infallible hexahedral builder remains separate (#493).

## [patch] Reproduce the published API

The [release rehearsal](https://github.com/ryancinsight/gaia/actions/runs/52585989342)
resolved Mesh 0.14.1 against a newer unit provider and failed in Cartesian
0.6.2 before comparison. The [release gate](.github/workflows/rust-release.yml)
checks the checksum and lock of each previous archive. On a maintenance
line, the baseline is the highest stable, unyanked version below the candidate.
Independent clients still resolve current compatible dependencies.

## [patch] Scalar traits across Aequitas releases

Cartesian 0.6.2 and Mesh 0.14.1 failed to build with Aequitas 0.14.4.
A scalar bound from Eunomia 0.13 cannot satisfy a trait from 0.14.
Use the declared scalar for physical scaling and read or write SI values
through the quantity interface. Keep the locked 3MF check and also run
`python3 scripts/check_unit_consumer.py` with an empty consumer lock.
The [executable](scripts/regressions/typed_units.rs) verifies signed displacements,
adjacent lengths, invalid spacing, degree conversion and cube area and volume.
After both releases, run it with `--registry` to check exact package identities.

## Incremental release baseline

Reviewed [gaia-mesh 0.8.0](Cargo.toml) at [ce7513c375ff](https://github.com/ryancinsight/gaia/tree/ce7513c375ff4709e9863667635a4044d72ce4b1). The exact version appears in the [registry](https://crates.io/crates/gaia-mesh/0.8.0).

The next [patch] checkpoint uses [plane segment range audit](tests/plane_segment_range_audit.rs). [Target version and acceptance criteria](CHECKLIST.md#stable-release-checklist).

The Atlas board check reports 5 existing schema findings, including `GAIA-017`. Verify each item against its delivery evidence, archive completed work and rerun the board check before the freeze.

## Gaia 0.8 release and source lock [patch]

The crates.io archive matches the sparse index checksum and records source
`bdac6214249fbe9791b0140ee204de13ef7717ba`. Gaia 0.8 uses Leto 0.52 and
Aequitas 0.5 at the public geometry boundary. The development lock selects
Mnemosyne Arena 0.7.2 and Memory 0.10.2. Cargo also refreshes their shared
Melinoe and Themis revisions, and resolves Windows compatibility dependencies
within their existing requirements. The local locked nextest suite passes
1,256 tests with one existing skip.

## GAIA-037 — Finite plane/segment ratio range [patch]

On published 0.6.8, finite opposite distances can overflow da-db, causing
representable segment midpoint t=1/2 to collapse to zero. The independent plane
repair recovers only this finite-distance overflow with exact native halves;
ordinary bits, subnormals, parallel thresholds and invalid policies remain.
Independent review of its earlier candidate reports no findings in verified
scope. Scoped caller cost acceptance covers +0.118–0.143 ns/segment with zero
sampled allocations; no whole-mesh/universal guarantee. A single equivalent
predicate experiment gives identical codegen and no consistent gain, so its
source is not adopted. Release metadata now targets verified next patch 0.6.9
from published 0.6.8; no held #184 source is included. Renew every applicable
exact-head gate, normalized package, dependency/publication scope and independent
review before merge. #184's declaration is provisional; its reviewed code and
centroid/performance/resource holds remain untouched. Main merge may publish the
new version automatically. See `docs/verification/plane-segment-range.md`.

## GAIA-034 caller-cost renewal [patch]

Independent review at the original projection head has no actionable code
finding but measures a larger NDC caller cost than the original author context.
Keep that acceptance issue explicit. A normal inline hint, exact exponent-bit
classification and vector-only cold return remove the observed option temporary
and reduce the sampled ordinary gap in both preserved callers. No arithmetic,
policy, gate or compiler threshold changes. Renew independent exact-head review
before merge. Hosted Miri covers two GhostCell tests and zero projection tests.

## GAIA-033 / GAIA-034 — Renderer finite range [patch]

The original bounded audit reproduces two valid finite-input failures on
unchanged main. This separate 0.6.8 repair retains finite nonzero perspective
coefficient bits and ordinary reciprocal/multiplication results, recovering
only collapsed/overflowed depth coefficients and finite-vector quotients after
reciprocal overflow. Zero and nonfinite input behavior remains unchanged.
The mathematical fixture, native bounds, measured costs and remaining scope
are recorded in `docs/verification/projection-range.md`. Full native values
pass 1233/one skip; docs pass 57/one ignore. These completions do not resolve
GAIA-NEXTEST-PIPE or establish universal numerical/resource behavior.

## GAIA-032 finite AABB center range [patch]

The documented arithmetic centre of a finite ordered box is bounded by its
endpoints. A singleton at MAX therefore has center MAX, yet the unchanged
native sum/half returns infinity. Positive-width extreme intervals fail too.
Four analytical tests fail on unchanged 0.6.5 and accepted #181 in debug and
standard opt2/3; four controls pass. The actual main integration 012fa6e1 has the
identical #181 tree and AABB source. No active PR owns this subsystem.

Keep native sum/half bits on ordinary coordinates; recover only overflowing
coordinates of fully finite ordered boxes using exact halves of large same-sign
normal endpoints. Preserve the complete old result for nonfinite/inverted boxes.
Always halving would lose least-subnormal singletons. No invalid-input policy,
widening, epsilon, dependency or API change applies. Ordinary means are not
promised universally correctly rounded; whole-mesh callers require separate
measurement.

The independent review of the original draft finds P2 shared point-guard coupling and unused
axis work. Check raw sums before scaling for the full-point fast return, then
return independent scalar recovery results with normal inline hints. Strict
infinity comparisons express finite/ordered eligibility. ARM64 f32/f64 x/y/z
ordinary projections at opt2/3 each load just two endpoints and execute one add
and multiply without a call. Forced inlining fails the existing Clippy gate;
no lint waiver or custom compiler threshold is used in the selected repair.

The original eight tests preserve four baseline failures/four controls; all
repaired debug/opt2/opt3 clients pass. Every mode replays 60108 boxes (30762 author
and 29346 independent review cases) with whole-point and projected outputs
bit-identical to the prior fixed head. Exact author overflow oracles, signed
zero, subnormal, nonfinite and inverted coverage remain intact. Local computed
results: 1224 native passes/one skip; 57 doctests/one ignore; strict diagnostics,
supply-chain/hygiene and patch API checks against published 0.6.6 and old #182
pass (223/30 instrument skips each). The independent native run reports one
output-handle LEAK despite exit zero; retain its named-test/log evidence under
GAIA-NEXTEST-PIPE. A subsequent no-leak-line run does not establish a cause or
close that followup; do not describe the entire native run as clean.

Seven alternating baseline/old/repair samples use standard Rust 1.97 opt2/3,
direct/opaque/indirect callers and axis/full-point streams. Ordinary full-point
repair range is 0.82-1.40 ns; maximum paired baseline overhead is 26.66%/0.184 ns,
versus the original roughly 0.65 ns overhead. Direct f64 opt3 is 0.82 ns versus
old 1.38/base 0.77; f64 stream-axis is 0.41 versus old 0.83/base 0.40. The f32
stream-axis tradeoff remains 0.37 versus old 0.78/base 0.20 ns (92% relative).
Cold repair range is 2.94-3.48 ns. All sampled paths allocate zero requested heap;
these are warmed ARM64 primitive samples, not universal latency, RSS/stack/cache,
whole-mesh or formal resource bounds. Final package/normalized consumer/dry-run,
normal push/hosted gates and independent exact-head re-review remain required
before a fresh sole-0.6.7 lifecycle assessment.

## GAIA-031 finite rounded ray/slab ties [patch]

The ray/AABB method promises an intersection, with `None` for a miss. No
conservative-candidate allowance is documented. The 456 saved finite ties have
strictly disjoint exact stored-coordinate intervals; 228 boxes have positive
width on all axes. Near 0.5, a stored x=y ray cannot reach unequal point slabs
or disjoint positive-width x/y intervals. Parent #180 returns an equal finite
interval anyway. Four analytical regressions fail in both build modes while
real contacts pass. This is a classification defect under the existing contract,
separate from the quality of the approximate distance representation.

The isolated 0.6.6 candidate extends the already-established exact finite-box
postfilter to native endpoint ties. It certifies contained origins and cardinal
rays without determinant work. Endpoint sign normalization is exact; common
origins/denominators cancel, allowing direct bound order. Other ambiguous ratios
use the existing exact predicate seam, with at most five calls. True-hit output
bits, nonfinite-bound behavior and unrepresentable-distance policy are preserved.
Unequal native intervals are outside this bounded change; it does not establish
universal exact classification or a conservative/correctly-rounded enclosure.

PR #180 publishes 0.6.5 at 0e2f98a22dca3911843fae27cd409807872b33c2; the
reviewed tree, actual archive/VCS/420 Rust files/manifest/tag, main CI and docs
verify. This isolated followup requires its own independent review and gates.

### GAIA-031 independent performance finding and bounded repair

The first independent review demonstrates an ordinary untied f64 axis call
returning the same `Some((2,4))` but taking about 8.6 ns versus 3.2 ns in a
saved executable. Freshly linked identical assembly can measure about 3.5 ns;
this is an artifact/caller-sensitive result, not a universal slowdown claim.
An inline hint alone leaves another slow context. Keep the complete tie-only
decision cold and non-inlined, with the public slab kernel inlineable. Standard
level-2/3 direct, opaque-wrapper and function-pointer codegen restores the
observed double method frame from 192 to 144 bytes, retaining three reciprocal
divisions. The frame observation alone does not establish the full timing cause.

Numerical expressions and every exact certificate are unchanged. All three
corpora (13502/16592/10224 cases) retain original #181 outputs in debug and both
optimized client modes. Add two true-contact value tests with origin y=eta,
x=0.5, y in [0.5,next(0.5)] and eta the least subnormal. Such finite contacts
can require allocating full-exponent predicate work: the independent review
samples about 1.1-1.3 us, 35 allocation calls and 384/2088 requested live bytes,
zero retained. The cheap roughly 12 ns contact fixtures are not a general
latency/allocation bound. Repaired exact-head gates and independent re-review
remain required; no flag, provider, budget, NaN or range-policy changes apply.

## Eunomia 0.10 / Leto 0.46 public boundary [major]

Gaia175's provider update at `273eb814` keeps Gaia 0.5.3 and Leto ^0.45.
Standard `cargo publish --dry-run --locked -p gaia-mesh` fails with 149 type
errors: the normalized graph combines Gaia's Eunomia 0.10 with published
Leto 0.45.2's Eunomia 0.9.2. The Git-locked build alone hides that mismatch.

Gaia's public Scalar trait extends Eunomia::RealField, and its public geometry
aliases/mesh fields expose Leto types. An unchanged external generic consumer
builds and runs on published Gaia 0.5.3/Eunomia 0.9.2. It fails E0277 against
the coherent upgraded package because Scalar no longer supplies the old
RealField bound. The traits are nominally different even when their source
spelling matches. The API scanner's 196 passing checks do not detect this
external identity loss; the real consumer establishes the breaking boundary.

Version Gaia at 0.6 and require Leto ^0.46, retaining the existing Eunomia 0.10,
Aequitas 0.3 and memory 0.10 admissions. Moirai runtime/dev floors admit 0.9.3.
The canonical lock retains all 166 registry records; production Rust,
features/defaults, geometry tolerances and test budgets are unchanged.

Reproduce after a clean commit:

```sh
cargo +1.97.0 publish --dry-run --locked -p gaia-mesh
python3 scripts/check_provider_boundary.py --evidence-dir target/provider-boundary-proof
```

The probe requires the normalized 0.6 package and runs identical source in
real registry-backed baseline/current consumers. A successful probe means
the old consumer passes and the upgraded public-bound case fails with E0277.
It adds no production source replacement, old-provider fallback or alias.
See [ADR0008](docs/adr/0008-eunomia-010-provider-boundary.md) and
[GAIA-EUNOMIA-010](backlog.md#gaia-eunomia-010). Final-head gates/review remain
required before integration/publication; the existing checks remain intact.

## Moirai 0.9 adoption [patch]

Gaia 0.5.2 excludes the additive Moirai 0.9 provider through its `<0.9.0` bound.
Metis's Rust page implementation cannot resolve its canonical Git graph while
that bound remains. Gaia 0.5.3 admits 0.7/0.8/0.9 through the existing scheduling
surface; source geometry algorithms and all unrelated provider pins retain
exactly their preceding identities.

Actual verification: 1,159 mesh/topology/property tests pass with one existing
ignored test in each of two candidate runs. Nextest reports one output-pipe
leak per run, in different tests: nonempty-serpentine mesh and matching-width
sweep. Focused serpentine and the preceding committed baseline's full suite
exit cleanly. The cause remains unverified; no timeout, workload or assertion
changes suppress the observation. Track it in
[GAIA-NEXTEST-PIPE](backlog.md#gaia-nextest-pipe).

Moirai [PR 619](https://github.com/ryancinsight/Moirai/pull/619) passes its
required Windows/browser/API gates and merges at
`7828f5df7cf76b7fdec68695ee8b2a49da8e5ba7`. Gaia's standalone lock records that
default-branch identity; unrelated pins retain their preceding values. Gaia
publication and Metis consumer acceptance remain pending. Active integration
work lives in [backlog.md](backlog.md#gaia-moirai-09-coherence).

The merged-provider rerun passes all 1,159 computed tests in 12.989 seconds
without a reported pipe leak; strict all-target Clippy passes. This observation
does not establish the earlier leaks' cause, so their investigation stays open.

<a id="GAIA-GAP-TARGET-FORK-2026-11-16"></a>
## GAIA-GAP-TARGET-FORK-2026-11-16 — A repo-local cargo target exists in the gaia tree
- risk: `D:/atlas/repos/gaia/target` is a second build cache next to the shared target; the pre-push hook reports host row `target_forks` 0 -> 1 for gaia (gaia#225 residual). It is derived and machine-local; its writer is unidentified, presumably a cargo run without the shared `CARGO_TARGET_DIR`.
- evidence: the path holds `CACHEDIR.TAG` (mtime 2026-11-09) and `debug/`, read 2026-11-16 at origin/main `bbd8f08`.
- re-open trigger: the writer is found and the tree deleted, then a hook run reports `target_forks` 0 for gaia.
