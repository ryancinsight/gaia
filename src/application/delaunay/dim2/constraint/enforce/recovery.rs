//! Making a segment appear as edges of the triangulation.

use super::channel::Channel;
use super::Cdt;
use crate::application::delaunay::core::{canonical_edge, scatter};
use crate::application::delaunay::dim2::pslg::vertex::PslgVertexId;
use crate::application::delaunay::dim2::triangulation::triangle::{TriangleId, GHOST_TRIANGLE};
use crate::domain::geometry::predicates::{in_diametral_circle, Orientation};

/// How the segment `z → target` leaves the star of `z`.
enum Exit {
    /// Along the edge from `z` to this vertex, which is edge `.1` of `.0`.
    Along(TriangleId, usize, PslgVertexId),
    /// Through edge `.1` of triangle `.0`, opposite `z`.
    Through(TriangleId, usize),
}

impl Cdt {
    /// Recover all segments of a PSLG.
    ///
    /// Segments that are edges already need no work, which is the rule for the
    /// boundary of a well-sampled domain. The other ones are recovered in a
    /// scattered order. That bounds the expected number of triangles that all
    /// of them together replace by `O(n log² k)`, for `k` segments between `n`
    /// vertices in any arrangement (Agarwal, Arge & Yi 2005). In the order of
    /// the input it can be quadratic. The order has no effect on the result, up
    /// to cocircular vertices.
    pub(super) fn recover_segments(
        &mut self,
        segments: impl Iterator<Item = (PslgVertexId, PslgVertexId)>,
    ) {
        let mut missing = Vec::new();
        for (a, b) in segments {
            match self.find_edge(a, b) {
                Ok((tid, edge)) => {
                    self.constrain_edge(tid, edge);
                    self.constrained_edges.insert(canonical_edge(a, b));
                }
                Err(_) => missing.push((a, b)),
            }
        }
        let mut order: Vec<usize> = (0..missing.len()).collect();
        order.sort_unstable_by_key(|&i| scatter(i));
        let mut channel = Channel::default();
        for (a, b) in order.into_iter().map(|i| missing[i]) {
            self.recover_segment(a, b, &mut channel);
        }
    }

    /// Recover one input segment.
    ///
    /// The segment becomes one constrained edge, or a chain of them if
    /// vertices of the triangulation lie exactly on it. Each of those vertices
    /// is recorded as lying inside the segment.
    ///
    /// Requires the full triangulation, before the region outside the domain
    /// is removed.
    ///
    /// # Complexity
    ///
    /// An edge that exists is found from whichever endpoint has fewer
    /// triangles. A missing one costs time proportional to the number of
    /// triangles it crosses, plus the flips that make them Delaunay.
    fn recover_segment(&mut self, start: PslgVertexId, end: PslgVertexId, channel: &mut Channel) {
        let (mut a, mut b) = (start, end);
        while a != b {
            // `z` is the endpoint to leave from, and `reached` the vertex at
            // the other end of the first edge along the segment.
            let (z, reached) = match self.find_edge(a, b) {
                Ok((tid, edge)) => {
                    self.constrain_edge(tid, edge);
                    (a, b)
                }
                Err(z) => {
                    let target = if z == a { b } else { a };
                    let reached = match self.exit_towards(z, target) {
                        Exit::Along(tid, edge, vertex) => {
                            self.constrain_edge(tid, edge);
                            vertex
                        }
                        Exit::Through(tid, edge) => {
                            channel.recover(&mut self.dt, z, target, tid, edge)
                        }
                    };
                    (z, reached)
                }
            };
            self.constrained_edges.insert(canonical_edge(z, reached));
            let other = if z == a { b } else { a };
            if reached != other {
                self.set_segment_through(reached, canonical_edge(start, end));
            }
            if z == a {
                a = reached;
            } else {
                b = reached;
            }
        }
    }

    /// Find the edge `(a, b)`, or the endpoint with the smaller star if there
    /// is no such edge.
    ///
    /// Turns around both endpoints in step, so the cost is that of the smaller
    /// star. A vertex with thousands of segments does not make each of them
    /// expensive.
    fn find_edge(
        &self,
        a: PslgVertexId,
        b: PslgVertexId,
    ) -> Result<(TriangleId, usize), PslgVertexId> {
        let start = [a, b].map(|v| self.dt.vert_to_tri[v.idx()]);
        let mut current = start;
        loop {
            for (i, (z, other)) in [(a, b), (b, a)].into_iter().enumerate() {
                let tri = self.dt.triangle(current[i]);
                let local = tri
                    .vertex_index(z)
                    .expect("invariant: a fan walk stays on triangles of its vertex");
                if tri.vertices[(local + 1) % 3] == other {
                    return Ok((current[i], (local + 2) % 3));
                }
                current[i] = tri.adj[(local + 1) % 3];
                debug_assert_ne!(current[i], GHOST_TRIANGLE, "real vertices are interior");
                if current[i] == start[i] {
                    return Err(z);
                }
            }
        }
    }

    /// Find how the segment from `z` to `target` leaves the star of `z`.
    fn exit_towards(&self, z: PslgVertexId, target: PslgVertexId) -> Exit {
        let ahead = |v: PslgVertexId| {
            let [z, target, v] = [z, target, v].map(|v| self.dt.vertex(v).to_point2());
            // `v` is on the line through both. It is behind `z` exactly when
            // `z` lies between the two.
            in_diametral_circle(&v, &target, &z) != Orientation::Positive
        };
        let mut tid = self.dt.vert_to_tri[z.idx()];
        let local = |tid: TriangleId| {
            self.dt
                .triangle(tid)
                .vertex_index(z)
                .expect("invariant: a fan walk stays on triangles of its vertex")
        };
        let first = self.dt.triangle(tid).vertices[(local(tid) + 1) % 3];
        let mut right = self.dt.orientation(z, target, first);
        loop {
            let at = local(tid);
            let tri = self.dt.triangle(tid);
            let (u, v) = (tri.vertices[(at + 1) % 3], tri.vertices[(at + 2) % 3]);
            if right == Orientation::Degenerate && ahead(u) {
                return Exit::Along(tid, (at + 2) % 3, u);
            }
            let left = self.dt.orientation(z, target, v);
            if right == Orientation::Negative && left == Orientation::Positive {
                return Exit::Through(tid, at);
            }
            tid = tri.adj[(at + 1) % 3];
            right = left;
        }
    }

    /// Mark an edge as constrained in both triangles that share it.
    pub(super) fn constrain_edge(&mut self, tid: TriangleId, edge: usize) {
        self.dt.triangle_mut(tid).constrained[edge] = true;
        let nbr = self.dt.triangle(tid).adj[edge];
        if nbr != GHOST_TRIANGLE {
            let nbr = self.dt.triangle_mut(nbr);
            let back = nbr.shared_edge(tid).expect("adjacency broken");
            nbr.constrained[back] = true;
        }
    }
}
