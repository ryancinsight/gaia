//! Exact intersection predicates.

use crate::application::csg::input_rounding::InputRounding;
use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::Point3r;
use crate::domain::geometry::predicates::Orientation;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

use super::segment::compute_segment;
use super::types::{IntersectionType, SnapSegment};

/// Test whether two triangles intersect using exact orientation predicates.
///
/// # Arguments
///
/// * `fa`, `pool_a` — Triangle and vertex pool from mesh A.
/// * `fb`, `pool_b` — Triangle and vertex pool from mesh B.  May equal `pool_a`.
///
/// # Returns
///
/// - [`IntersectionType::None`] when the triangles are disjoint.
/// - [`IntersectionType::Coplanar`] when they lie in the same plane.
/// - [`IntersectionType::Segment`] when they intersect along a segment.
#[must_use]
pub fn intersect_triangles(
    fa: &FaceData,
    pool_a: &VertexPool,
    fb: &FaceData,
    pool_b: &VertexPool,
) -> IntersectionType {
    match meet_rounded(fa, pool_a, fb, pool_b, InputRounding::NONE) {
        FaceContact::Apart | FaceContact::AlongEdge { .. } => IntersectionType::None,
        FaceContact::Coplanar => IntersectionType::Coplanar,
        FaceContact::Cut(SnapSegment { start, end }) => IntersectionType::Segment { start, end },
    }
}

/// How two faces of different operands meet.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FaceContact {
    /// They have no more than a point in common.
    Apart,
    /// They lie in one plane.
    Coplanar,
    /// Each has corners on both sides of the other, and they cross.
    Cut(SnapSegment),
    /// An edge of at least one of them lies in the plane of the other, and
    /// `segment` is the part of it that both faces hold.
    ///
    /// Whether the surface goes through the other one there depends on the face
    /// on the far side of that edge.
    AlongEdge {
        segment: SnapSegment,
        /// The edge of the first and of the second face, if it is on the plane.
        edges: [Option<[VertexId; 2]>; 2],
    },
}

/// What is known of a corner of one face and the plane of another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    /// Nothing but their coordinates, which are rounded.
    Rounded,
    /// The corner is on the plane.
    OnPlane,
    /// The corner is on the side that the stored coordinates give.
    AsStored,
}

/// Find how two faces with rounded corners meet.
///
/// This is where the arrangement decides whether two faces lie in one plane.
/// Later stages use the answer and do not ask again.
pub(crate) fn meet_rounded(
    fa: &FaceData,
    pool_a: &VertexPool,
    fb: &FaceData,
    pool_b: &VertexPool,
    rounding: InputRounding,
) -> FaceContact {
    let nothing = [[Placement::Rounded; 3]; 2];
    meet_placed(fa, pool_a, fb, pool_b, rounding, nothing)
}

/// The same with what is known of the corners of the first face and the plane of the
/// second one, and of the corners of the second face and the plane of the first one.
#[inline]
pub(crate) fn meet_placed(
    fa: &FaceData,
    pool_a: &VertexPool,
    fb: &FaceData,
    pool_b: &VertexPool,
    rounding: InputRounding,
    [placed_a, placed_b]: [[Placement; 3]; 2],
) -> FaceContact {
    let t1 = fa.vertices.map(|vertex| pool_a.position(vertex));
    let t2 = fb.vertices.map(|vertex| pool_b.position(vertex));
    let (t1, t2) = (t1.each_ref(), t2.each_ref());
    let sides = |plane: [&Point3r; 3], triangle: [&Point3r; 3], placed: [Placement; 3]| {
        let mut sides = rounding.sides(plane, triangle);
        if placed != [Placement::Rounded; 3] {
            let stored = InputRounding::NONE.sides(plane, triangle);
            for (corner, placement) in placed.into_iter().enumerate() {
                match placement {
                    Placement::Rounded => {}
                    Placement::OnPlane => sides[corner] = Orientation::Degenerate,
                    Placement::AsStored => sides[corner] = stored[corner],
                }
            }
        }
        sides
    };
    let on_plane = |signs: [Orientation; 3]| signs.map(Orientation::is_degenerate);
    let same_plane = || {
        if rounding.spans_plane(t1) && rounding.spans_plane(t2) {
            FaceContact::Coplanar
        } else {
            FaceContact::Apart
        }
    };

    // ── Step 1: classify T1 vertices against T2's plane ──────────────────
    let signs_t1 = sides(t2, t1, placed_a);
    if on_plane(signs_t1) == [true; 3] {
        return same_plane();
    }
    if touches_at_most_once(signs_t1) {
        return FaceContact::Apart;
    }

    // ── Step 2: classify T2 vertices against T1's plane ──────────────────
    let signs_t2 = sides(t1, t2, placed_b);
    if on_plane(signs_t2) == [true; 3] {
        return same_plane();
    }
    if touches_at_most_once(signs_t2) {
        return FaceContact::Apart;
    }

    // ── Step 3: compute the intersection segment ──────────────────────────
    let Some(segment) = compute_segment(t1, signs_t1, t2, signs_t2) else {
        return FaceContact::Apart;
    };
    let edges = [
        edge_on_plane(fa.vertices, signs_t1),
        edge_on_plane(fb.vertices, signs_t2),
    ];
    if edges == [None; 2] {
        FaceContact::Cut(segment)
    } else {
        FaceContact::AlongEdge { segment, edges }
    }
}

/// Whether a triangle that is not in a plane has at most one point on it: all
/// corners are on one side, except for one that may be on the plane.
fn touches_at_most_once(signs: [Orientation; 3]) -> bool {
    let count = |side| signs.iter().filter(|&&sign| sign == side).count();
    let (above, below) = (count(Orientation::Positive), count(Orientation::Negative));
    (above == 0 || below == 0) && above + below >= 2
}

/// The edge of a triangle whose two ends are both on the plane.
fn edge_on_plane(corners: [VertexId; 3], signs: [Orientation; 3]) -> Option<[VertexId; 2]> {
    (0..3).find_map(|start| {
        let end = (start + 1) % 3;
        (signs[start].is_degenerate() && signs[end].is_degenerate())
            .then(|| [corners[start], corners[end]])
    })
}
