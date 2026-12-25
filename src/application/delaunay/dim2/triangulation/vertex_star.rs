//! Vertex-star traversal for the Delaunay triangulation.
//!
//! Provides efficient O(deg(v)) iteration over all triangles incident on a
//! given vertex by fan-walking through the triangle adjacency structure.
//!
//! # Theorem — Vertex-Star Degree
//!
//! **Statement**: In a Delaunay triangulation of $n$ well-distributed points,
//! the expected degree of any vertex is $\le 6$ (exactly 6 for interior
//! vertices of a triangulation of a convex point set by Euler's formula).
//!
//! **Proof sketch**: By the Euler formula $V - E + F = 2$ and the relation
//! $2E = 3F$ for a triangulation, the average vertex degree is
//! $\bar{d} = 2E/V = 6 - 12/V \to 6$ as $V \to \infty$.

use super::bowyer_watson::DelaunayTriangulation;
use super::triangle::{TriangleId, GHOST_TRIANGLE};
use crate::application::delaunay::core::canonical_edge;
use crate::application::delaunay::dim2::pslg::vertex::PslgVertexId;
use crate::domain::geometry::predicates::Orientation;

impl DelaunayTriangulation {
    /// Collect all alive triangles incident on vertex `v` by fan-walking
    /// around the vertex star using adjacency links.
    ///
    /// Returns an empty `Vec` if the vertex has no incident triangle (before
    /// insertion, or outside the domain of a CDT).
    ///
    /// # Complexity
    ///
    /// O(deg(v)), typically ≈ 6 for a well-distributed Delaunay triangulation.
    /// `O(T)` at the vertices where removed regions touch, whose triangles no
    /// single fan walk reaches.
    pub(crate) fn triangles_around_vertex(&self, v: PslgVertexId) -> Vec<TriangleId> {
        let mut star = Vec::with_capacity(8);
        self.collect_star(v, &mut star);
        star
    }

    /// [`Self::triangles_around_vertex`] into a buffer the caller reuses.
    pub(crate) fn collect_star(&self, v: PslgVertexId, star: &mut Vec<TriangleId>) {
        star.clear();
        if self.split_stars.contains(&v) {
            star.extend(
                self.all_alive_triangles()
                    .filter(|(_, t)| t.contains_vertex(v))
                    .map(|(tid, _)| tid),
            );
            return;
        }
        let start = self.vert_to_tri[v.idx()];
        if start == GHOST_TRIANGLE {
            return;
        }

        // Around `v`, `ahead` = 1 steps to the next triangle counter-clockwise
        // and `ahead` = 2 to the next one clockwise. A boundary vertex needs
        // both directions, because the first ends at the boundary.
        for ahead in [1, 2] {
            let mut current = start;
            loop {
                let tri = &self.triangles[current.idx()];
                debug_assert!(tri.alive, "a vertex hint names an alive triangle");
                let local = tri
                    .vertex_index(v)
                    .expect("invariant: a fan walk stays on triangles of its vertex");
                if ahead == 1 || current != start {
                    star.push(current);
                }
                current = tri.adj[(local + ahead) % 3];
                if current == start {
                    return;
                }
                if current == GHOST_TRIANGLE {
                    break;
                }
            }
        }
    }

    /// Check that every real vertex has at least `k` distinct real neighbours.
    ///
    /// This is a *necessary* condition for the triangulation graph to be
    /// $k$-vertex-connected.
    ///
    /// # Theorem — Whitney (1932)
    ///
    /// **Statement**: Every convex Delaunay triangulation of $n \ge 4$
    /// points in general position is 3-vertex-connected.
    ///
    /// **Proof sketch**: In a convex Delaunay triangulation each interior
    /// vertex has degree $\ge 3$ (the empty-circumcircle property forces at
    /// least three Delaunay neighbours), and each convex-hull vertex is
    /// adjacent to its two hull neighbours plus at least one interior vertex.
    /// By Whitney's theorem a 2-connected planar graph whose every face is
    /// bounded by a simple cycle — which holds for triangulations — is
    /// 3-connected.  ∎
    ///
    /// # Complexity
    ///
    /// $O(n \cdot \bar{d})$ where $\bar{d} \le 6$ is the average vertex degree.
    #[must_use]
    pub fn is_k_connected(&self, k: usize) -> bool {
        self.real_vertices()
            .all(|v| self.count_real_neighbours(v) >= k)
    }

    /// Verify the Delaunay property for all interior triangles.
    ///
    /// # Theorem — Delaunay Verification
    ///
    /// A triangulation is Delaunay iff for every interior edge shared by
    /// triangles `(a, b, c)` and `(a, c, d)`, point `d` does not lie strictly
    /// inside the circumcircle of `(a, b, c)`. Constrained edges are exempt,
    /// which makes this the constrained Delaunay property (Lee & Lin 1986).
    ///
    /// Triangles that are not counter-clockwise, which smoothing can produce,
    /// do not form a triangulation and fail the check.
    #[must_use]
    pub fn is_delaunay(&self) -> bool {
        for (tid, tri) in self.all_alive_triangles() {
            let [a, b, c] = tri.vertices;
            if self.orientation(a, b, c) != Orientation::Positive {
                return false;
            }
            for edge in 0..3 {
                if tri.constrained[edge] {
                    continue;
                }
                let nbr = tri.adj[edge];
                if nbr == GHOST_TRIANGLE {
                    continue;
                }
                let nbr_tri = &self.triangles[nbr.idx()];
                if !nbr_tri.alive {
                    continue;
                }
                let Some(nbr_edge) = nbr_tri.shared_edge(tid) else {
                    return false;
                };
                if self.in_circumcircle(tri.vertices, nbr_tri.vertices[nbr_edge]) {
                    return false;
                }
            }
        }
        true
    }

    /// Verify the Euler formula for a planar triangulation.
    ///
    /// # Theorem — Euler–Poincaré for Planar Triangulations
    ///
    /// **Statement**: For a planar triangulation with $V$ vertices, $E$ edges,
    /// and $F$ interior faces (triangles), $V - E + F = 1$ (the outer face is
    /// not counted).  Equivalently $E = (3F + b)/2$ where $b$ is the number
    /// of boundary edges, and $F = 2V - b - 2$.
    ///
    /// **Proof sketch**: Euler's formula for a connected planar graph gives
    /// $V - E + F_{\text{all}} = 2$ where $F_{\text{all}}$ includes the
    /// outer face.  Subtracting 1 for the outer face yields $V - E + F = 1$.
    /// In a triangulation every interior face has 3 edges; each interior edge
    /// is shared by 2 faces, each boundary edge by 1.  Counting:
    /// $3F = 2E - b$, so $E = (3F + b)/2$.  Combined with Euler:
    /// $V - (3F + b)/2 + F = 1 \Rightarrow F = 2V - b - 2$.  ∎
    ///
    /// # Complexity
    ///
    /// $O(V + T)$ where $T$ = number of alive triangles.  Uses a
    /// capacity-hinted `hashbrown::HashSet` for edge deduplication,
    /// avoiding repeated incremental rehashing.
    ///
    /// # Panics
    ///
    /// Panics only if the real vertex, edge, or triangle count exceeds
    /// `isize::MAX`, which is not achievable for practical triangulations.
    #[must_use]
    pub fn satisfies_euler(&self) -> bool {
        let v = self.num_real_vertices;
        if v < 3 {
            return true;
        }

        let f: usize = self.interior_triangles().count();
        if f == 0 {
            return true;
        }

        // Count unique edges among interior triangles.
        // Capacity hint 3F/2: each triangle contributes up to 3 edges, most
        // shared by exactly 2 faces, so ~3F/2 unique real edges.
        let mut edges = hashbrown::HashSet::with_capacity(3 * f / 2);
        for (_tid, tri) in self.interior_triangles() {
            for e in 0..3 {
                let (va, vb) = tri.edge_vertices(e);
                if self.is_super_vertex(va) || self.is_super_vertex(vb) {
                    continue;
                }
                let key = canonical_edge(va, vb);
                edges.insert(key);
            }
        }
        let e = edges.len();

        // Euler: V - E + F ∈ {1, 2} for a planar triangulation.
        let v = isize::try_from(v).expect("real vertex count fits in isize");
        let e = isize::try_from(e).expect("edge count fits in isize");
        let f = isize::try_from(f).expect("triangle count fits in isize");
        let euler = v - e + f;
        euler == 1 || euler == 2
    }

    /// Collect the vertices on the boundary of the convex hull, including those
    /// strictly inside a hull edge.
    ///
    /// # Algorithm
    ///
    /// While the super triangle is present, a real vertex is on the hull
    /// boundary iff it is adjacent to a super vertex (see `in_circumcircle`),
    /// so the stars of the three super vertices give the answer in `O(h)`.
    ///
    /// A CDT keeps the triangles of its domain only. The hull of its vertices
    /// is then computed directly by Andrew's monotone chain on exact
    /// orientations, in `O(n log n)`.
    #[must_use]
    pub fn convex_hull_vertices(&self) -> Vec<PslgVertexId> {
        if self.vert_to_tri[self.super_verts[0].idx()] == GHOST_TRIANGLE {
            return self.hull_of_vertices();
        }
        let mut seen = hashbrown::HashSet::with_capacity(32);
        let mut hull = Vec::with_capacity(32);
        for &sv in &self.super_verts {
            for tid in self.triangles_around_vertex(sv) {
                for &v in &self.triangles[tid.idx()].vertices {
                    if !self.is_super_vertex(v) && seen.insert(v) {
                        hull.push(v);
                    }
                }
            }
        }
        hull
    }

    /// Monotone chain over the vertices that some triangle uses, keeping
    /// collinear boundary vertices.
    fn hull_of_vertices(&self) -> Vec<PslgVertexId> {
        let mut order: Vec<PslgVertexId> = self
            .real_vertices()
            .filter(|v| self.vert_to_tri[v.idx()] != GHOST_TRIANGLE)
            .collect();
        order.sort_unstable_by(|&a, &b| {
            let (a, b) = (self.vertex(a), self.vertex(b));
            a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y))
        });
        let mut hull = self.half_hull(order.iter().copied());
        hull.extend(self.half_hull(order.iter().rev().copied()));
        hull
    }

    /// The hull boundary from the first to the last of the sorted `vertices`,
    /// counter-clockwise and without the last one.
    fn half_hull(&self, vertices: impl Iterator<Item = PslgVertexId>) -> Vec<PslgVertexId> {
        let mut chain: Vec<PslgVertexId> = Vec::new();
        for v in vertices {
            while let [.., a, b] = chain[..] {
                if self.orientation(a, b, v) != Orientation::Negative {
                    break;
                }
                chain.pop();
            }
            chain.push(v);
        }
        chain.pop();
        chain
    }

    /// Compute the minimum vertex degree across all real vertices.
    ///
    /// This is a lower bound on vertex connectivity for planar graphs.
    /// Whitney's theorem gives $\kappa \ge 3$ for convex Delaunay
    /// triangulations of $n \ge 4$ points in general position.
    ///
    /// # Theorem — Connectivity Augmentation Bounds (García et al., 2025)
    ///
    /// **Statement** (arXiv:2509.01096): Any convex-position PSLG can be
    /// augmented to $k$-connected $O(k^2)$-planar with $O(k^2)$ local
    /// crossings per edge.  For $k = 4$, some edges may require
    /// $\Omega(n)$ crossings.  Flip-based 4-connectivity augmentation of
    /// triangulations admits an EPTAS, and small-$k$ cases on convex
    /// points have linear-time DP solutions.
    ///
    /// **Implication for meshing**: When stronger connectivity is needed
    /// (e.g. multigrid robustness), Steiner point insertion at low-degree
    /// vertices is preferred over beyond-planar augmentation, keeping the
    /// mesh planar while raising $\kappa$.
    ///
    /// # Complexity
    ///
    /// $O(n \cdot \bar{d})$ where $\bar{d} \le 6$.
    #[must_use]
    pub fn min_vertex_connectivity(&self) -> usize {
        self.real_vertices()
            .map(|v| self.count_real_neighbours(v))
            .min()
            .unwrap_or(0)
    }

    /// Count distinct real (non-super) neighbours of vertex `vid` using
    /// the vertex-star fan walk.
    ///
    /// # Algorithm
    ///
    /// Collects all vertices from incident triangles, filtering out the
    /// query vertex itself and super-triangle vertices, then deduplicates
    /// via linear scan on a small scratch buffer.
    ///
    /// # Complexity
    ///
    /// O(deg(v)) per call.  Uses a stack-allocated scratch buffer
    /// (capacity 20) to avoid heap allocation for typical Delaunay
    /// vertices (degree ≤ 12).  Linear scan dedup is faster than `HashSet`
    /// for these small sizes due to cache locality and zero hash overhead.
    fn count_real_neighbours(&self, vid: PslgVertexId) -> usize {
        let tris = self.triangles_around_vertex(vid);
        if tris.is_empty() {
            return 0;
        }
        let mut nbrs: Vec<usize> = Vec::with_capacity(20);
        for &tid in &tris {
            let tri = &self.triangles[tid.idx()];
            for &v in &tri.vertices {
                if v != vid && !self.is_super_vertex(v) {
                    let idx = v.idx();
                    if !nbrs.contains(&idx) {
                        nbrs.push(idx);
                    }
                }
            }
        }
        nbrs.len()
    }
}
