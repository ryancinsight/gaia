//! Segment encroachment detection and resolution.
//!
//! # Definition — Encroached Segment
//!
//! A segment is *encroached* if there exists a vertex (other than its
//! endpoints) strictly inside its diametral circle (the circle whose
//! diameter is the segment).
//!
//! # Theorem — Segment Splitting Preserves Conformity
//!
//! **Statement**: If a segment is encroached, inserting its midpoint and
//! splitting the segment into two sub-segments produces a valid PSLG
//! refinement.  The new subsegments may themselves become encroached, but
//! the process terminates because segment lengths strictly decrease and
//! are bounded below by the local feature size.
//!
//! **Proof sketch**: The diametral circle of each subsegment is contained
//! within the diametral circle of the original segment, so the new
//! subsegments are "better separated" from vertices.  Ruppert (1995)
//! shows termination using a local feature size argument: no segment can
//! be split shorter than the local feature size $\text{lfs}(v)$ at its
//! midpoint.
//!
//! # Theorem — Local Encroachment Sufficiency (CDT Optimisation)
//!
//! **Statement**: In a CDT where segment $(a,b)$ is a constraint edge, if any
//! vertex that sees the segment encroaches it, then so does the opposite
//! vertex of one of the (at most two) triangles incident on that edge.
//!
//! **Proof sketch**: Let $D$ be the diametral circle of $(a,b)$ and $(a,b,c)$
//! the triangle on the side of the encroaching vertex $v$.  If $c$ is not
//! inside $D$, the circumcircle of $(a,b,c)$ contains the half of $D$ on that
//! side, and with it $v$.  That contradicts the constrained empty-circle
//! property, because $v$ sees the segment.  Hence only the opposite vertices
//! need to be tested.  ∎
//!
//! **Complexity**: $O(1)$ per segment (two opposite-vertex lookups) vs
//! the naïve $O(T)$ full scan.

use crate::application::delaunay::dim2::pslg::vertex::{PslgVertex, PslgVertexId};
use crate::application::delaunay::dim2::triangulation::bowyer_watson::DelaunayTriangulation;
use crate::domain::core::scalar::Real;
use crate::domain::geometry::predicates::{in_diametral_circle, Orientation};

/// Check if the segment `(a, b)` is encroached by any vertex in the
/// triangulation.
///
/// Uses the local CDT property: only the opposite vertices of the two
/// triangles sharing edge $(a,b)$ are checked.  Falls back to a
/// vertex-star scan when the edge is not found directly.
///
/// # Complexity
///
/// $O(\deg(a))$ — typically $O(6)$ for well-distributed Delaunay.
#[must_use]
pub fn is_encroached(dt: &DelaunayTriangulation, a: PslgVertexId, b: PslgVertexId) -> bool {
    encroaching_vertex(dt, a, b).is_some()
}

/// Find a vertex that encroaches the segment `(a, b)`.
///
/// Returns `Some(vid)` if a vertex is found strictly inside the diametral
/// circle, or `None` if the segment is unencroached.
///
/// # Algorithm
///
/// 1. Walk the vertex star of `a` to find triangles containing both `a`
///    and `b`.  These are the (at most two) triangles sharing edge $(a,b)$.
/// 2. For each such triangle, test the opposite vertex (the one that is
///    neither `a` nor `b`) against the diametral circle.
/// 3. If no such triangle is found (edge does not exist in the
///    triangulation), fall back to scanning all neighbours of both `a`
///    and `b` — still $O(\deg(a) + \deg(b))$, not $O(T)$.
#[must_use]
pub fn encroaching_vertex(
    dt: &DelaunayTriangulation,
    a: PslgVertexId,
    b: PslgVertexId,
) -> Option<PslgVertexId> {
    let (va, vb) = (dt.vertex(a), dt.vertex(b));
    let encroaches = |vid: PslgVertexId| {
        let v = dt.vertex(vid);
        vid != a
            && vid != b
            && !dt.is_super_vertex(vid)
            && point_encroaches_segment(va, vb, v.x, v.y)
    };

    // Fast path: find the ≤2 triangles sharing edge (a,b) via vertex-star.
    let star_a = dt.triangles_around_vertex(a);
    let mut found_edge = false;
    for &tid in &star_a {
        let tri = dt.triangle(tid);
        if !tri.contains_vertex(b) {
            continue;
        }
        found_edge = true;
        if let Some(vid) = tri.vertices.into_iter().find(|&vid| encroaches(vid)) {
            return Some(vid);
        }
    }
    if found_edge {
        return None;
    }

    // Fallback: edge (a,b) is not in the triangulation.  Scan all
    // unique neighbours of a and b — still O(deg(a) + deg(b)).
    star_a
        .into_iter()
        .chain(dt.triangles_around_vertex(b))
        .flat_map(|tid| dt.triangle(tid).vertices)
        .find(|&vid| encroaches(vid))
}

/// Check if a point `(px, py)` encroaches the segment between vertices
/// `a` and `b`, that is, lies strictly inside its diametral circle.
///
/// The test is exact, so it holds at every scale: the midpoint of a segment
/// encroaches it however short it is, and its endpoints never do.
#[must_use]
pub fn point_encroaches_segment(va: &PslgVertex, vb: &PslgVertex, px: Real, py: Real) -> bool {
    let p = PslgVertex::new(px, py).to_point2();
    in_diametral_circle(&va.to_point2(), &vb.to_point2(), &p) == Orientation::Positive
}
