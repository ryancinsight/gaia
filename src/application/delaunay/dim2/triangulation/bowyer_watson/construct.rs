//! Bowyer-Watson constructors: point-set builds and super-triangle setup.

use super::DelaunayTriangulation;
use crate::application::delaunay::dim2::pslg::vertex::{PslgVertex, PslgVertexId};
use crate::application::delaunay::dim2::triangulation::locate::Location;
use crate::application::delaunay::dim2::triangulation::ordering::insertion_order;
use crate::application::delaunay::dim2::triangulation::triangle::{
    Triangle, TriangleId, GHOST_TRIANGLE,
};
use crate::domain::core::scalar::Real;
use crate::domain::geometry::predicates::{orient_2d, Orientation};
use hashbrown::HashSet;

impl DelaunayTriangulation {
    /// Build a Delaunay triangulation from a set of 2-D points.
    ///
    /// The points are inserted incrementally via Bowyer-Watson.
    #[must_use]
    pub fn from_points(points: &[(Real, Real)]) -> Self {
        let vertices: Vec<PslgVertex> =
            points.iter().map(|&(x, y)| PslgVertex::new(x, y)).collect();
        Self::from_vertices(&vertices)
    }

    /// Build from an existing vertex array.
    ///
    /// Inserts the vertices in randomized rounds of increasing size, each
    /// sorted along a Hilbert curve (Amenta, Choi & Rote 2003). That takes
    /// expected `O(n log n)` time for vertices in any arrangement.
    #[must_use]
    pub fn from_vertices(real_vertices: &[PslgVertex]) -> Self {
        let n = real_vertices.len();
        let mut dt = Self::init_with_super_triangle(real_vertices);

        if n == 0 {
            return dt;
        }

        // Compute the insertion order.
        let order = insertion_order(real_vertices);

        for &orig_idx in &order {
            let vid = PslgVertexId::from_usize(orig_idx);
            dt.insert_vertex(vid);
        }

        dt.num_real_vertices = n;
        dt
    }

    /// Initialize the triangulation with a super-triangle that encloses all
    /// input vertices.
    fn init_with_super_triangle(real_vertices: &[PslgVertex]) -> Self {
        // Compute the bounding box of the input.
        let (mut min_x, mut min_y) = (Real::INFINITY, Real::INFINITY);
        let (mut max_x, mut max_y) = (Real::NEG_INFINITY, Real::NEG_INFINITY);

        for v in real_vertices {
            if v.x < min_x {
                min_x = v.x;
            }
            if v.y < min_y {
                min_y = v.y;
            }
            if v.x > max_x {
                max_x = v.x;
            }
            if v.y > max_y {
                max_y = v.y;
            }
        }

        // Handle degenerate case (0 or 1 point).
        if !min_x.is_finite() {
            min_x = -1.0;
            min_y = -1.0;
            max_x = 1.0;
            max_y = 1.0;
        }

        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let mut dmax = (max_x - min_x).max(max_y - min_y);
        if dmax == 0.0 {
            // One location only: any size that its coordinates resolve does.
            dmax = 1.0_f64.max(cx.abs()).max(cy.abs());
        }

        // The super triangle only has to contain the input strictly. How far
        // out it lies has no effect on the triangulation of the real vertices;
        // see `in_circumcircle`.
        let margin = 20.0 * dmax;
        let sv0 = PslgVertex::new(cx - margin, cy - margin);
        let sv1 = PslgVertex::new(cx + margin, cy - margin);
        let sv2 = PslgVertex::new(cx, cy + margin);

        let n = real_vertices.len();
        let sv0_id = PslgVertexId::from_usize(n);
        let sv1_id = PslgVertexId::from_usize(n + 1);
        let sv2_id = PslgVertexId::from_usize(n + 2);

        let mut vertices: Vec<PslgVertex> = Vec::with_capacity(n + 3);
        vertices.extend_from_slice(real_vertices);
        vertices.push(sv0);
        vertices.push(sv1);
        vertices.push(sv2);

        let super_tri = Triangle::new(sv0_id, sv1_id, sv2_id);
        let triangles = vec![super_tri];
        let super_tid = TriangleId::new(0);

        // Initialize vert_to_tri: super-triangle vertices point to t0,
        // real vertices start as GHOST (updated on insertion).
        let mut vert_to_tri = vec![GHOST_TRIANGLE; n + 3];
        vert_to_tri[sv0_id.idx()] = super_tid;
        vert_to_tri[sv1_id.idx()] = super_tid;
        vert_to_tri[sv2_id.idx()] = super_tid;

        Self {
            vertices,
            triangles,
            last_triangle: TriangleId::new(0),
            num_real_vertices: 0,
            super_verts: [sv0_id, sv1_id, sv2_id],
            vert_to_tri,
            locate_epoch: vec![0; 1],
            locate_gen: 0,
            flip_stack: Vec::with_capacity(32),
            split_stars: HashSet::new(),
        }
    }

    /// Locate the triangle containing `(qx, qy)` via Lawson's oriented walk
    /// with epoch-based cycle detection.
    ///
    /// # Theorem — Epoch-Stamped Visited Tracking
    ///
    /// **Statement**: A per-triangle epoch vector `E[0..T]` and a global
    /// generation counter `g` provide amortised $O(1)$ visited-set
    /// operations with $O(T)$ memory allocated once, eliminating the
    /// per-call `HashSet` allocation incurred by the cold-path
    /// [`locate()`](crate::application::delaunay::dim2::triangulation::locate::locate) free function.
    ///
    /// **Proof**: Each call increments `g` and marks visited triangles by
    /// setting `E[tid] = g`.  A triangle is "visited in this call" iff
    /// `E[tid] == g`.  Since `g` is unique per call, all previous marks
    /// are implicitly invalidated without clearing `E`.  The `Vec` grows
    /// monotonically (amortised $O(1)$ push); no other allocation occurs.
    /// When `g` wraps around $2^{32}$ we reset `E` to zero — this happens
    /// once per ~4 billion locate calls and costs $O(T)$.  ∎
    pub(crate) fn locate_point(
        &mut self,
        start: TriangleId,
        qx: Real,
        qy: Real,
    ) -> Option<Location> {
        self.locate_gen = self.locate_gen.wrapping_add(1);
        if self.locate_gen == 0 {
            // Epoch wrapped — clear all stamps.
            self.locate_epoch.fill(0);
            self.locate_gen = 1;
        }
        let r#gen = self.locate_gen;

        // Ensure epoch vec covers all triangles.
        if self.locate_epoch.len() < self.triangles.len() {
            self.locate_epoch.resize(self.triangles.len(), 0);
        }
        let vertices = &self.vertices;
        let triangles = &self.triangles;
        let locate_epoch = &mut self.locate_epoch;
        crate::application::delaunay::dim2::triangulation::locate::locate_with_visited(
            vertices,
            triangles,
            start,
            qx,
            qy,
            |idx| {
                let was_visited = locate_epoch[idx] == r#gen;
                locate_epoch[idx] = r#gen;
                was_visited
            },
        )
    }

    /// The triangle that the next point location starts from by default.
    pub(crate) fn last_triangle(&self) -> TriangleId {
        self.last_triangle
    }

    /// Locate a point in a triangulation that may hold constrained edges.
    ///
    /// The oriented walk is certain to arrive in a Delaunay triangulation. A
    /// constrained edge that is not locally Delaunay can send it in a circle,
    /// and then the triangle is searched for. `None` means that no triangle
    /// contains the point.
    pub(crate) fn locate_from(
        &mut self,
        start: TriangleId,
        qx: Real,
        qy: Real,
    ) -> Option<Location> {
        self.locate_point(start, qx, qy).or_else(|| {
            let q = PslgVertex::new(qx, qy).to_point2();
            let (tid, _) = self.all_alive_triangles().find(|(_, tri)| {
                let [a, b, c] = tri.vertices.map(|v| self.vertices[v.idx()].to_point2());
                [(&a, &b), (&b, &c), (&c, &a)]
                    .iter()
                    .all(|(from, to)| orient_2d(from, to, &q) != Orientation::Negative)
            })?;
            self.locate_point(tid, qx, qy)
        })
    }

    /// Insert a vertex into the triangulation via Bowyer-Watson.
    pub(crate) fn insert_vertex(&mut self, vid: PslgVertexId) {
        let v = self.vertices[vid.idx()];

        // 1. Locate the containing triangle (epoch-based, zero-alloc).
        let loc = if let Some(l) = self.locate_point(self.last_triangle, v.x, v.y) {
            l
        } else {
            // Fallback: linear scan for a valid starting triangle.
            let start = self
                .triangles
                .iter()
                .position(|t| t.alive)
                .map_or(TriangleId::new(0), TriangleId::from_usize);

            match self.locate_point(start, v.x, v.y) {
                Some(l) => l,
                None => return, // Point outside super-triangle — skip.
            }
        };

        match loc {
            Location::OnVertex(_, _) => {
                // Duplicate point — skip insertion.
            }
            Location::Inside(tid) => {
                self.insert_in_triangle(vid, tid);
            }
            Location::OnEdge(tid, edge) => {
                self.insert_on_edge(vid, tid, edge);
            }
        }
    }
}
