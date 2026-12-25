//! Re-triangulating the channel of triangles that a segment crosses.
//!
//! Recovering the edge `(z, w)` removes the triangles it crosses. That leaves
//! two polygons, one on each side of the edge, bounded by the edge and by a
//! chain of old edges. This module triangulates both and writes the result
//! back into the slots of the removed triangles.
//!
//! # Theorem — The result is the constrained Delaunay triangulation
//!
//! **Statement**: Let `T` be a constrained Delaunay triangulation and let the
//! open segment `(z, w)` cross only unconstrained edges and no vertex.
//! Replacing the crossed triangles by the constrained Delaunay triangulations
//! of the two polygons gives the constrained Delaunay triangulation with
//! `(z, w)` as an additional constraint.
//!
//! **Proof sketch** (Shewchuk & Brown 2015): a new constraint only takes away
//! visibility, so a triangle that it does not cross stays constrained Delaunay
//! and remains. The uncrossed triangles therefore belong to the result, and
//! what is left to fill is exactly the two polygons. ∎
//!
//! # Triangulating one polygon
//!
//! Every chain vertex is an endpoint of a crossed edge. The crossed edges reach
//! the recovered edge without meeting each other or the chain, so they are
//! lines of sight from the vertices to the base.
//!
//! **Lemma**: A convex corner of the chain is an ear, and cutting it off leaves
//! a polygon with the same property.
//!
//! **Proof**: Let the triangle at the corner `v` between `u` and `w` hold
//! another chain vertex `x`, say one that comes after `w`. Its line of sight
//! has to leave the triangle through the side `(u, w)`, which is before `w`,
//! and ends on the base after that of `w`. So the two lines of sight cross,
//! which they do not. For the second part, no line of sight of another vertex
//! enters the triangle, since it would have to leave it through `(u, v)` or
//! `(v, w)`. ∎
//!
//! The polygon has at least three convex corners and the base has two of them,
//! so there is always a corner to cut until only the base is left. Putting the
//! corners back in reverse order builds the triangulation: each adds one
//! triangle outside an edge, and Lawson flips around the new vertex make it
//! constrained Delaunay again. The number of flips is below the degree that the
//! vertex gets. Cutting the corners in random order keeps it small: in a convex
//! polygon its expected value is constant and the whole takes expected `O(k)`
//! time (Chew 1990).
//!
//! Chains that run along both sides of an edge need no special treatment,
//! because vertices are told apart by their position in the chain. No step
//! moves a vertex or adds one.
//!
//! # References
//!
//! - Chew, L. P. (1990). Building Voronoi diagrams for convex polygons in linear
//!   expected time. Technical report PCS-TR90-147, Dartmouth College.
//! - Shewchuk, J. R. & Brown, B. C. (2015). Fast segment insertion and
//!   incremental construction of constrained Delaunay triangulations.
//!   *Computational Geometry* 48(8).

use crate::application::delaunay::core::scatter;
use crate::application::delaunay::dim2::pslg::vertex::PslgVertexId;
use crate::application::delaunay::dim2::triangulation::bowyer_watson::DelaunayTriangulation;
use crate::application::delaunay::dim2::triangulation::triangle::{
    Triangle, TriangleId, GHOST_TRIANGLE,
};
use crate::domain::geometry::predicates::Orientation;

/// One edge of a chain, between a crossed triangle and what lies behind it.
#[derive(Clone, Copy)]
struct ChainEdge {
    /// The crossed triangle that owned the edge.
    inner: TriangleId,
    /// The triangle behind the edge, or [`GHOST_TRIANGLE`].
    outer: TriangleId,
    /// Edge index within `outer`.
    outer_edge: usize,
    constrained: bool,
    /// The chain edge on the other side, if the chain runs along both sides of
    /// this edge because the triangle behind it is crossed too.
    fold: Option<usize>,
}

/// What lies across an edge of a [`LocalTriangle`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Across {
    /// The recovered edge.
    Base,
    /// The boundary of the polygon that is triangulated so far. The value is
    /// the chain position where the edge starts. Once all vertices are in, that
    /// is the index of a chain edge.
    Chain(usize),
    /// Another triangle of the same polygon.
    Local(usize),
}

/// A corner cut off the chain, by position, with its neighbours at that time.
#[derive(Clone, Copy)]
struct Ear {
    before: usize,
    corner: usize,
    after: usize,
}

/// A triangle whose vertices are positions in the chain.
#[derive(Clone, Copy)]
struct LocalTriangle {
    vertices: [usize; 3],
    across: [Across; 3],
}

impl LocalTriangle {
    fn edge_facing(&self, across: Across) -> usize {
        self.across
            .iter()
            .position(|&a| a == across)
            .expect("invariant: neighbours refer to each other")
    }
}

#[derive(Clone, Copy)]
struct Link {
    before: usize,
    after: usize,
    convex: bool,
}

/// One of the two polygons beside the recovered edge.
#[derive(Default)]
struct Polygon {
    /// Boundary vertices in counter-clockwise order. The base runs from the
    /// last back to the first.
    chain: Vec<PslgVertexId>,
    /// `edges[i]` joins `chain[i]` to `chain[i + 1]`.
    edges: Vec<ChainEdge>,
    triangles: Vec<LocalTriangle>,
    /// For each position, the triangle with the boundary edge that starts
    /// there.
    holders: Vec<usize>,
    /// For each position, its neighbours in what is left of the chain, and
    /// whether it is a known convex corner.
    links: Vec<Link>,
    /// The convex corners that are left.
    corners: Vec<usize>,
    /// The corners in the order they were cut off.
    ears: Vec<Ear>,
    /// Edges left to test, as a triangle and an edge index.
    flips: Vec<(usize, usize)>,
    /// Chain edges whose other side has not come up yet.
    open_folds: Vec<usize>,
}

/// Buffers for recovering edges, kept from one edge to the next.
#[derive(Default)]
pub(super) struct Channel {
    /// The crossed triangles in order from `z` to `w`.
    crossed: Vec<TriangleId>,
    left: Polygon,
    right: Polygon,
}

impl Channel {
    /// Recover the part of the segment from `z` towards `target` that starts
    /// by leaving triangle `tid` through `edge`, opposite `z`.
    ///
    /// The part ends at the first vertex `w` on the segment, which is `target`
    /// or a vertex strictly inside it. The edge `(z, w)` then exists, is
    /// marked as constrained on both sides, and `w` is returned.
    pub(super) fn recover(
        &mut self,
        dt: &mut DelaunayTriangulation,
        z: PslgVertexId,
        target: PslgVertexId,
        tid: TriangleId,
        edge: usize,
    ) -> PslgVertexId {
        let w = self.cross(dt, z, target, tid, edge);
        // The left chain was collected against the orientation of its polygon.
        self.left.chain.reverse();
        self.left.edges.reverse();
        for polygon in [&mut self.left, &mut self.right] {
            polygon.match_folds(dt);
            polygon.triangulate(dt);
        }
        self.write_back(dt);
        w
    }

    /// Walk along the segment, retire the crossed triangles and collect the
    /// chains on both sides.
    fn cross(
        &mut self,
        dt: &mut DelaunayTriangulation,
        z: PslgVertexId,
        target: PslgVertexId,
        mut tid: TriangleId,
        mut edge: usize,
    ) -> PslgVertexId {
        self.crossed.clear();
        for polygon in [&mut self.left, &mut self.right] {
            polygon.chain.clear();
            polygon.edges.clear();
            polygon.chain.push(z);
        }

        // `edge` of `tid` runs from the right to the left of the segment. The
        // other two edges are the first of each chain.
        let (right, left) = dt.triangle(tid).edge_vertices(edge);
        self.right.push(dt, tid, (edge + 2) % 3, right);
        self.left.push(dt, tid, (edge + 1) % 3, left);
        self.retire(dt, tid);

        loop {
            let crossed = dt.triangle(tid);
            debug_assert!(
                !crossed.constrained[edge],
                "segments of a valid PSLG do not cross"
            );
            let next = crossed.adj[edge];
            let entry = dt
                .triangle(next)
                .shared_edge(tid)
                .expect("adjacency broken");
            // The entry edge runs from left to right here, so the edge behind
            // its left end leads from the right vertex to the apex.
            let apex = dt.triangle(next).vertices[entry];
            let (right_edge, left_edge) = ((entry + 1) % 3, (entry + 2) % 3);
            let side = dt.orientation(z, target, apex);
            if side != Orientation::Positive {
                self.right.push(dt, next, right_edge, apex);
            }
            if side != Orientation::Negative {
                self.left.push(dt, next, left_edge, apex);
            }
            self.retire(dt, next);
            tid = next;
            edge = match side {
                Orientation::Positive => right_edge,
                Orientation::Negative => left_edge,
                Orientation::Degenerate => return apex,
            };
        }
    }

    fn retire(&mut self, dt: &mut DelaunayTriangulation, tid: TriangleId) {
        dt.triangle_mut(tid).alive = false;
        self.crossed.push(tid);
    }

    /// Store the new triangles in the slots of the crossed ones.
    fn write_back(&mut self, dt: &mut DelaunayTriangulation) {
        let (left_ids, right_ids) = self.crossed.split_at(self.left.triangles.len());
        debug_assert_eq!(right_ids.len(), self.right.triangles.len());
        let left_base = left_ids[self.left.triangle_on_base()];
        let right_base = right_ids[self.right.triangle_on_base()];
        self.left.write_back(dt, left_ids, right_base);
        self.right.write_back(dt, right_ids, left_base);
    }
}

impl Polygon {
    /// Extend the chain by `edge` of the crossed triangle `tid`, which leads
    /// to `vertex`.
    fn push(
        &mut self,
        dt: &DelaunayTriangulation,
        tid: TriangleId,
        edge: usize,
        vertex: PslgVertexId,
    ) {
        let tri = dt.triangle(tid);
        let outer = tri.adj[edge];
        let outer_edge = if outer == GHOST_TRIANGLE {
            0
        } else {
            dt.triangle(outer)
                .shared_edge(tid)
                .expect("adjacency broken")
        };
        self.chain.push(vertex);
        self.edges.push(ChainEdge {
            inner: tid,
            outer,
            outer_edge,
            constrained: tri.constrained[edge],
            fold: None,
        });
    }

    /// Pair up the two sides of each edge that the chain runs along twice.
    ///
    /// The chain walks around the edges that hang into the polygon like around
    /// a tree, so the sides nest.
    fn match_folds(&mut self, dt: &DelaunayTriangulation) {
        self.open_folds.clear();
        for i in 0..self.edges.len() {
            let ChainEdge { inner, outer, .. } = self.edges[i];
            if outer == GHOST_TRIANGLE || dt.triangle(outer).alive {
                continue;
            }
            match self.open_folds.last() {
                Some(&j) if (self.edges[j].outer, self.edges[j].inner) == (inner, outer) => {
                    self.edges[i].fold = Some(j);
                    self.edges[j].fold = Some(i);
                    self.open_folds.pop();
                }
                _ => self.open_folds.push(i),
            }
        }
        debug_assert!(self.open_folds.is_empty(), "folds nest");
    }

    /// Fill `triangles` with the constrained Delaunay triangulation.
    fn triangulate(&mut self, dt: &DelaunayTriangulation) {
        self.cut_ears(dt);
        self.triangles.clear();
        self.holders.clear();
        self.holders.resize(self.chain.len(), 0);
        while let Some(Ear {
            before,
            corner,
            after,
        }) = self.ears.pop()
        {
            // The edge from `before` to `after` is on the boundary so far.
            let index = self.triangles.len();
            let behind = if index == 0 {
                Across::Base
            } else {
                let holder = self.holders[before];
                let edge = self.triangles[holder].edge_facing(Across::Chain(before));
                self.triangles[holder].across[edge] = Across::Local(index);
                Across::Local(holder)
            };
            self.triangles.push(LocalTriangle {
                vertices: [before, corner, after],
                across: [Across::Chain(corner), behind, Across::Chain(before)],
            });
            self.holders[before] = index;
            self.holders[corner] = index;

            // Only edges opposite the new vertex can have become illegal.
            self.flips.push((index, 1));
            while let Some((t, edge)) = self.flips.pop() {
                let tri = self.triangles[t];
                let Across::Local(n) = tri.across[edge] else {
                    continue;
                };
                let nbr = self.triangles[n];
                let nbr_edge = nbr.edge_facing(Across::Local(t));
                let vertices = nbr.vertices.map(|v| self.chain[v]);
                if dt.in_circumcircle(vertices, self.chain[tri.vertices[edge]]) {
                    self.flip((t, edge), (n, nbr_edge));
                    self.flips.extend([(t, 0), (n, 1)]);
                }
            }
        }
        debug_assert_eq!(self.triangles.len() + 2, self.chain.len());
    }

    /// Cut convex corners off the chain, picked at random, until only the base
    /// is left.
    fn cut_ears(&mut self, dt: &DelaunayTriangulation) {
        let last = self.chain.len() - 1;
        self.links.clear();
        self.links.extend((0..=last).map(|i| Link {
            before: i.saturating_sub(1),
            after: i + 1,
            convex: false,
        }));
        self.corners.clear();
        self.ears.clear();
        for i in 1..last {
            self.note_if_convex(dt, i);
        }
        while !self.corners.is_empty() {
            let pick = scatter(self.ears.len()) % self.corners.len() as u64;
            let pick = usize::try_from(pick).expect("a remainder is below its divisor");
            let corner = self.corners.swap_remove(pick);
            let Link { before, after, .. } = self.links[corner];
            self.ears.push(Ear {
                before,
                corner,
                after,
            });
            self.links[before].after = after;
            self.links[after].before = before;
            // Cutting a corner off makes the angles next to it smaller.
            for neighbour in [before, after] {
                if neighbour != 0 && neighbour != last {
                    self.note_if_convex(dt, neighbour);
                }
            }
        }
        debug_assert_eq!(self.ears.len() + 1, last, "every corner was cut off");
    }

    /// Add position `i` to the convex corners if it has become one.
    fn note_if_convex(&mut self, dt: &DelaunayTriangulation, i: usize) {
        let Link {
            before,
            after,
            convex,
        } = self.links[i];
        if !convex {
            let [a, b, c] = [before, i, after].map(|v| self.chain[v]);
            if dt.orientation(a, b, c) == Orientation::Positive {
                self.links[i].convex = true;
                self.corners.push(i);
            }
        }
    }

    /// Replace the edge shared by `t` and `n` with the other diagonal.
    ///
    /// Afterwards that diagonal is edge 2 of both triangles.
    #[expect(
        clippy::many_single_char_names,
        reason = "standard vertex naming for the two triangles at a flipped edge"
    )]
    fn flip(&mut self, (t, t_edge): (usize, usize), (n, n_edge): (usize, usize)) {
        let (tri, nbr) = (self.triangles[t], self.triangles[n]);
        let at = |tri: &LocalTriangle, edge: usize| (tri.vertices[edge % 3], tri.across[edge % 3]);
        let (p, _) = at(&tri, t_edge);
        let (a, across_bp) = at(&tri, t_edge + 1);
        let (b, across_pa) = at(&tri, t_edge + 2);
        let (q, _) = at(&nbr, n_edge);
        let (_, across_aq) = at(&nbr, n_edge + 1);
        let (_, across_qb) = at(&nbr, n_edge + 2);

        self.triangles[t] = LocalTriangle {
            vertices: [p, q, b],
            across: [across_qb, across_bp, Across::Local(n)],
        };
        self.triangles[n] = LocalTriangle {
            vertices: [q, p, a],
            across: [across_pa, across_aq, Across::Local(t)],
        };
        for (moved, from, to) in [(across_qb, n, t), (across_pa, t, n)] {
            match moved {
                Across::Base => {}
                Across::Chain(i) => self.holders[i] = to,
                Across::Local(k) => {
                    let edge = self.triangles[k].edge_facing(Across::Local(from));
                    self.triangles[k].across[edge] = Across::Local(to);
                }
            }
        }
    }

    fn triangle_on_base(&self) -> usize {
        self.triangles
            .iter()
            .position(|t| t.across.contains(&Across::Base))
            .expect("invariant: one triangle rests on the base")
    }

    /// Write the triangles to `ids`, with `base` behind the recovered edge.
    fn write_back(&mut self, dt: &mut DelaunayTriangulation, ids: &[TriangleId], base: TriangleId) {
        for (tri, &tid) in self.triangles.iter().zip(ids) {
            let [v0, v1, v2] = tri.vertices.map(|v| self.chain[v]);
            let mut written = Triangle::new(v0, v1, v2);
            for (edge, &across) in tri.across.iter().enumerate() {
                (written.adj[edge], written.constrained[edge]) = match across {
                    Across::Base => (base, true),
                    Across::Local(n) => (ids[n], false),
                    Across::Chain(i) => {
                        let ChainEdge {
                            outer,
                            constrained,
                            fold,
                            ..
                        } = self.edges[i];
                        let behind = fold.map_or(outer, |other| ids[self.holders[other]]);
                        (behind, constrained)
                    }
                };
            }
            *dt.triangle_mut(tid) = written;
            for v in written.vertices {
                dt.vert_to_tri[v.idx()] = tid;
            }
        }
        for (chain_edge, &t) in self.edges.iter().zip(&self.holders) {
            if chain_edge.outer != GHOST_TRIANGLE && chain_edge.fold.is_none() {
                dt.triangle_mut(chain_edge.outer).adj[chain_edge.outer_edge] = ids[t];
            }
        }
    }
}
