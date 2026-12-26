# Algorithm Reference

This chapter documents the key algorithms Gaia uses with their theoretical
guarantees, practical bounds, and relationships to the generated gallery figures.

---

## Exact Geometric Predicates

Gaia uses adaptive-precision arithmetic for all orientation and in-circle
decisions. The two foundations are:

- **`orient_2d(a,b,c)`** — returns the sign of the signed area of triangle
  `(a,b,c)`. Positive means CCW, Negative means CW, Degenerate means exactly
  collinear.
- **`orient_3d(a,b,c,d)`** — returns the sign of the scalar triple product
  `(b−a)·((c−a)×(d−a))`. Used for tetrahedral volume sign and half-space tests.

### Why exact predicates matter for CSG

A Boolean union of two slightly touching cubes produces a *shared edge* whose
orientation can flip between `Positive` and `Negative` depending on floating-
point rounding. Without exact predicates, the CSG kernel would misclassify the
edge as a self-intersection and either silently omit the face or produce a
non-manifold result. Exact arithmetic ensures the classification is
deterministic regardless of coordinate magnitude or compiler optimizations.

### Where exactness ends

Exact predicates decide sign. They do not decide CSG inside/outside membership.
`classify_fragment` uses the Generalized Winding Number with symmetric
thresholds `GWN_OUTSIDE_THRESHOLD = 0.25` and `GWN_INSIDE_THRESHOLD = 0.75`
(see ADR-0004), then resolves the `[0.25, 0.75]` band with coplanarity and
nearest-face tiebreakers (see ADR-0005).

---

## Constrained Delaunay Triangulation (CDT)

CDT is used in three places:

1. **2-D polygon Boolean operations** (`clip/polygon2d/cdt.rs`) — the canonical
   production backend for coplanar face overlap.
2. **CDT co-refinement** (`corefine.rs`) — splitting intersecting face pairs into
   a shared planar arrangement.
3. **Ruppert's algorithm** (`delaunay/dim2/refinement/`) — quality-controlled
   surface triangulation.

### Bowyer–Watson insertion

The kernel inserts one point at a time by:
1. Finding all triangles whose circumcircle contains the new point (the *conflict
   region*).
2. Removing the conflict triangles to expose a star-shaped cavity.
3. Connecting the new point to every edge of the cavity.

**Correctness**: the empty-circumsphere property is restored after each insertion
because the Delaunay condition holds for all edges of the cavity before the new
point is added, and the reconnection only creates edges that satisfy it
(Shewchuk 1997, Lemma 2.1). ∎

Points go in rounds of doubling size, each sorted along a Hilbert curve. The
rounds are chosen at random, which keeps the expected number of changes linear
for any input (Amenta, Choi & Rote 2003).

The three vertices of the enclosing super triangle count as infinitely high in
the lifted in-circle test. They never displace a triangle between input points,
so the result covers the convex hull however flat its triangles are.

### Segment recovery

Each segment of the PSLG becomes a chain of edges:
1. Walk from one end of the segment towards the other. At a vertex on the
   segment, the chain gets an edge and the walk starts again from there.
2. Where the walk crosses triangles instead, remove them. That leaves a polygon
   on each side of the new edge.
3. Cut the convex corners off each polygon in random order, put them back in
   reverse, and flip around each one.

**Correctness**: a triangle that the segment does not cross stays constrained
Delaunay, because a constraint only takes visibility away. The two polygons are
filled with their own constrained Delaunay triangulations, so the whole is one
(Shewchuk & Brown 2015). No vertex is added. ∎

### Domain

Triangles that can be reached from outside the hull, or from a hole seed,
without crossing a constrained edge are removed. What is left is what the
segments enclose. If they enclose nothing, the convex hull is the domain;
`CdtDomain::ConvexHull` asks for it in any case.

### Ruppert's refinement termination

Ruppert's algorithm inserts a vertex for any triangle whose radius-edge ratio
`ρ = R / l_min > B` (the bound): the circumcenter, or the nearer off-center of
Üngör (2009). If that vertex would lie inside the diametral circle of a segment,
the segment is split instead and the triangle is tried again. It terminates
because edges cannot get shorter without limit:

1. A circumcenter or off-center is at least `B · l_min` away from every vertex.
2. A split makes edges that are shorter by a factor of `√2` at most than the
   distance to the vertex that caused it.
3. With `B ≥ √2` the first makes up for the second, so all distances stay above
   a fraction of the local feature size, and only finitely many vertices fit.

**Bound**: for B ≥ √2 ≈ 1.414, the algorithm is guaranteed to terminate and
produces a mesh with all angles ≥ arcsin(1/(2B)) ≥ 20.7°
(Ruppert 1995, Theorem 4.1). Segments that meet at less than 60° are split at
distances from the common endpoint that are powers of two, and a triangle whose
shortest edge spans such an angle between two of these points is left as it is.
No other triangle exceeds the bound (Miller, Pav & Walkington 2003).

---

## Generalized Winding Number (GWN)

The GWN classifies a 3-D query point against a triangle soup without requiring
the soup to be manifold. For each query point `q`:

```text
w(q) = (1/4π) Σ_i Ω_i(q)
```

where `Ω_i` is the solid angle subtended by triangle `i` at `q`.

**Properties:**
- For a closed, outward-oriented surface: `w(q) = 1` inside, `0` outside.
- For an open surface or inconsistently wound mesh: `w(q) ∈ ℝ`.
- Scale invariant: `w(λq) = w(q)` for any scaling `λ`.
- The van Oosterom–Strackee formula avoids expensive arcsine computation:
  `Ω = 2 atan2(det([a,b,c]), 1 + a·b + b·c + c·a)`.

Gaia's implementation in the gallery figures:
- Triangle soups with consistent winding produce clean GWN classification
  as shown in the cube and sphere panels.
- The watertightness diagnostics show how boundary edges and non-manifold
  edges corrupt the winding number: see [Watertightness diagnostics](watertightness.md).

---

## Hexahedron → Tetrahedron Decomposition

The `HexToTetConverter` decomposes each hexahedron into either 5 or 6 tetrahedra
using quality-maximizing patterns.

### Five-tet pattern

```text
[v0,v1,v3,v4], [v1,v2,v3,v6], [v4,v7,v6,v3],
[v4,v6,v5,v1], [v1,v3,v4,v6]
```

### Six-tet pattern (fan)

Fan from vertex v0 through the opposite face:
```text
[v0,v1,v2,v6], [v0,v2,v3,v6], [v0,v3,v7,v6],
[v0,v7,v4,v6], [v0,v4,v5,v6], [v0,v5,v1,v6]
```

The converter selects the pattern with the larger minimum tet volume (better
quality). **Winding correction** (Phase 34, 2026-10-05): for a positive-volume
tet `[v0,v1,v2,v3]`, the outward face normals are:

| Face (opposite) | Winding |
|---|---|
| opposite v3 | `[v0, v2, v1]` |
| opposite v2 | `[v0, v1, v3]` |
| opposite v1 | `[v0, v3, v2]` |
| opposite v0 | `[v1, v2, v3]` |

The gallery panel confirms correct boundary rendering after this fix.

![Hex to tet](figures/models/topology/hex-to-tet.svg)

---

## Watertightness Verification

A surface mesh is **watertight** if:

1. **Manifold + closed**: every edge is shared by exactly 2 faces.
2. **Euler characteristic** `V − E + F = 2(1 − g)` where `g` is the genus.
   A sphere or cube has `g = 0` → characteristic = 2.
3. **Orientation consistency**: no two adjacent faces have the same directed-edge
   orientation.
4. **Positive signed volume**: the divergence-theorem integral
   `V = (1/6) |Σ_i (a_i × b_i)·c_i|` is finite and positive.

For a triangle mesh: `E = 3F/2` (each interior edge shared by 2 faces), so the
Euler relation becomes `V − F/2 = 2`.

See the [watertightness diagnostics](watertightness.md) for visual examples of
each failure mode, and the [Watertightness figure manifest](watertightness_manifest.md)
for exact diagnostic values.

---

## Surface Normal Orientation Repair (`orient_outward`)

After mesh construction or Boolean operations, some surface faces may have
inward-pointing normals. `orient_outward` repairs them shell by shell:

1. Faces joined across an edge of exactly two faces form a shell. A BFS makes
   its windings consistent: two faces that run along their shared edge in
   opposite directions agree, and two that run along it in the same direction do
   not.
2. The signed volume of that shell alone, taken about the mean of its corners,
   tells whether it faces out. No single face can: one at the greatest X may
   point to −X and still be outward. A shell without volume, such as a flat
   sheet, keeps the winding of the majority of its faces.
3. A shell inside an odd number of others is the wall of a cavity and faces into
   it, so that `signed_volume` is that of the material. Each shell is compared
   with those that its box fits into, from small to large, up to the first that
   it is inside of. Rays with exact predicates tell on which side of the other
   shell points of it are. How deep they get there decides, so bodies that rest
   on each other are told from nested ones although their coordinates are
   rounded.

`analyze_normals` makes the same decision, so it reports the faces that
`orient_outward` would flip.

**Complexity**: O(F) time and space, plus O(S log S) to find the S shells with
nested bounding boxes. Comparing two shells usually takes one ray. The worst case
is O(S F + F log F), if the boxes of all shells are nested but the shells are
not.

---

## Cotangent-Weighted Mean Curvature

`vertex_mean_curvature<T>` computes discrete mean curvature at each vertex via
the Laplace-Beltrami operator:

```text
H(v_i) = || K(v_i) || / 2

K(v_i) = (1/A_i) × Σ_{j∈N(i)} (cot α_ij + cot β_ij) × (v_j − v_i)
```

where `A_i` is the barycentric area (sum of adjacent face areas / 3), and
`α_ij, β_ij` are the angles opposite edge `(i,j)` in the two sharing faces.

**Convergence**: O(h²) in edge length `h` for interior vertices on well-shaped
triangles (Meyer et al., VisMath 2003).

**Precision**: the entire computation runs in the mesh scalar `T` — no widening
from `f32` to `f64`. The gallery quality report uses `HistogramT<T>` for the
same reason.

---

## References

- Shewchuk, J.R. (1997). *Adaptive Precision Floating-Point Arithmetic and Fast
  Robust Geometric Predicates*. Discrete & Computational Geometry 18(3), 305–363.
- Ruppert, J. (1995). *A Delaunay Refinement Algorithm for Quality 2-Dimensional
  Mesh Generation*. Journal of Algorithms 18(3), 548–585.
- Amenta, N., Choi, S. & Rote, G. (2003). *Incremental Constructions con BRIO*.
  19th Symposium on Computational Geometry, 211–219.
- Miller, G.L., Pav, S.E. & Walkington, N.J. (2003). *When and Why Ruppert's
  Algorithm Works*. 12th International Meshing Roundtable, 91–102.
- Üngör, A. (2009). *Off-centers: A New Type of Steiner Points for Computing
  Size-Optimal Quality-Guaranteed Delaunay Triangulations*. Computational
  Geometry 42(2), 109–118.
- Shewchuk, J.R. & Brown, B.C. (2015). *Fast Segment Insertion and Incremental
  Construction of Constrained Delaunay Triangulations*. Computational Geometry
  48(8), 554–574.
- Jacobson, A., Kavan, L., & Sorkine-Hornung, O. (2013). *Robust Inside-Outside
  Segmentation using Generalized Winding Numbers*. ACM TOG 32(4).
- Meyer, M., Desbrun, M., Schröder, P., & Barr, A.H. (2003). *Discrete
  Differential-Geometry Operators for Triangulated 2-Manifolds*. VisMath 2002.
- van Oosterom, A. & Strackee, J. (1983). *The Solid Angle of a Plane Triangle*.
  IEEE Trans. Biomedical Engineering 30(2), 125–126.
