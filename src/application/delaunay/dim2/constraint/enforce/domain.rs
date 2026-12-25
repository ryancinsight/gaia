//! Which triangles belong to the domain of a CDT.

use super::Cdt;
use crate::application::delaunay::core::canonical_edge;
use crate::application::delaunay::dim2::pslg::vertex::PslgVertex;
use crate::application::delaunay::dim2::triangulation::locate::Location;
use crate::application::delaunay::dim2::triangulation::triangle::{TriangleId, GHOST_TRIANGLE};

/// The part of the plane that a [`Cdt`] triangulates, before holes are taken
/// out of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CdtDomain {
    /// What the segments enclose: every point that cannot reach infinity
    /// without crossing a segment. The notches of a non-convex outline are
    /// left out. This is what Triangle's `-p` switch does.
    ///
    /// Segments that enclose nothing, like an open chain or none at all, do
    /// not outline a domain. The convex hull is triangulated then.
    #[default]
    Enclosed,
    /// The convex hull of the vertices, whatever the segments enclose
    /// (Triangle's `-c` switch).
    ConvexHull,
}

impl Cdt {
    /// Remove the triangles outside `domain` and those that a hole seed can
    /// reach without crossing a constrained edge.
    ///
    /// One pass over the triangulation serves the exterior and all holes, so
    /// the cost is `O(T)` plus the search for each seed. The seeds are located
    /// first, while a walk can still cross the whole triangulation.
    ///
    /// Constrained edges with no triangle left on either side leave the mesh,
    /// and [`Self::constrained_edges`] with it.
    pub(super) fn carve(&mut self, domain: CdtDomain, holes: &[PslgVertex]) {
        let mut hole_seeds = Vec::with_capacity(holes.len());
        let mut start = self.dt.last_triangle();
        for hole in holes {
            if let Some(
                Location::Inside(tid) | Location::OnEdge(tid, _) | Location::OnVertex(tid, _),
            ) = self.dt.locate_from(start, hole.x, hole.y)
            {
                hole_seeds.push(tid);
                start = tid;
            }
        }

        let mut outside = vec![false; self.dt.triangles_slice().len()];
        let mut front = Vec::new();
        for sv in self.dt.super_verts {
            front.extend(self.dt.triangles_around_vertex(sv));
        }
        let beyond_hull = front.clone();
        if domain == CdtDomain::Enclosed {
            let reached = self.flood(&mut outside, front);
            if reached == self.dt.triangle_count_raw() {
                outside.fill(false);
            }
        }
        for tid in beyond_hull {
            outside[tid.idx()] = true;
        }
        self.flood(&mut outside, hole_seeds);

        self.forget_removed_edges(&outside);
        self.dt.remove_triangles(&outside);
    }

    /// Mark every triangle that `front` reaches without crossing a constrained
    /// edge or a marked triangle. Returns how many were marked.
    fn flood(&self, marked: &mut [bool], mut front: Vec<TriangleId>) -> usize {
        front.retain(|tid| !std::mem::replace(&mut marked[tid.idx()], true));
        let mut count = front.len();
        while let Some(tid) = front.pop() {
            let tri = self.dt.triangle(tid);
            for edge in 0..3 {
                let nbr = tri.adj[edge];
                if !tri.constrained[edge]
                    && nbr != GHOST_TRIANGLE
                    && !std::mem::replace(&mut marked[nbr.idx()], true)
                {
                    front.push(nbr);
                    count += 1;
                }
            }
        }
        count
    }

    /// Drop the constrained edges between two removed triangles from the set.
    fn forget_removed_edges(&mut self, removed: &[bool]) {
        for (index, _) in removed.iter().enumerate().filter(|&(_, &gone)| gone) {
            let tri = self.dt.triangle(TriangleId::from_usize(index));
            if !tri.alive {
                continue;
            }
            for edge in 0..3 {
                let nbr = tri.adj[edge];
                if tri.constrained[edge] && (nbr == GHOST_TRIANGLE || removed[nbr.idx()]) {
                    let (a, b) = tri.edge_vertices(edge);
                    self.constrained_edges.remove(&canonical_edge(a, b));
                }
            }
        }
    }

    /// Turn every boundary edge of the domain into a constrained one.
    ///
    /// The outline of an [`CdtDomain::Enclosed`] domain consists of input
    /// segments already. The hull edges of any other domain need not be, and
    /// refinement can only stay inside a domain that segments bound.
    pub(crate) fn enclose(&mut self) {
        for index in 0..self.dt.triangles_slice().len() {
            let tid = TriangleId::from_usize(index);
            let tri = *self.dt.triangle(tid);
            if !tri.alive {
                continue;
            }
            for edge in 0..3 {
                if tri.adj[edge] == GHOST_TRIANGLE && !tri.constrained[edge] {
                    let (a, b) = tri.edge_vertices(edge);
                    self.constrain_edge(tid, edge);
                    self.constrained_edges.insert(canonical_edge(a, b));
                }
            }
        }
    }
}
