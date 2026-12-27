//! Exact intersection predicates.

use crate::application::csg::input_rounding::InputRounding;
use crate::domain::geometry::predicates::Orientation;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

use super::segment::compute_segment;
use super::types::IntersectionType;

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
    intersect_rounded_triangles(fa, pool_a, fb, pool_b, InputRounding::NONE)
}

/// [`intersect_triangles`] for corners that are rounded.
///
/// This is where the arrangement decides whether two faces lie in one plane.
/// Later stages use the answer and do not ask again.
#[expect(
    clippy::many_single_char_names,
    reason = "standard triangle vertex naming for exact intersection predicates"
)]
pub(crate) fn intersect_rounded_triangles(
    fa: &FaceData,
    pool_a: &VertexPool,
    fb: &FaceData,
    pool_b: &VertexPool,
    rounding: InputRounding,
) -> IntersectionType {
    let a = pool_a.position(fa.vertices[0]);
    let b = pool_a.position(fa.vertices[1]);
    let c = pool_a.position(fa.vertices[2]);
    let d = pool_b.position(fb.vertices[0]);
    let e = pool_b.position(fb.vertices[1]);
    let f = pool_b.position(fb.vertices[2]);

    let (t1, t2) = ([a, b, c], [d, e, f]);
    let coplanar = |signs: [Orientation; 3]| signs.iter().all(|sign| sign.is_degenerate());
    let same_plane = || {
        if rounding.spans_plane(t1) && rounding.spans_plane(t2) {
            IntersectionType::Coplanar
        } else {
            IntersectionType::None
        }
    };

    // ── Step 1: classify T1 vertices against T2's plane ──────────────────
    let signs_t1 = rounding.sides(t2, t1);
    if coplanar(signs_t1) {
        return same_plane();
    }
    if not_straddling(signs_t1) {
        return IntersectionType::None;
    }

    // ── Step 2: classify T2 vertices against T1's plane ──────────────────
    let signs_t2 = rounding.sides(t1, t2);
    if coplanar(signs_t2) {
        return same_plane();
    }
    if not_straddling(signs_t2) {
        return IntersectionType::None;
    }

    // ── Step 3: compute the intersection segment ──────────────────────────
    compute_segment(a, b, c, d, e, f)
}

/// Returns `true` when the triangle does **not** straddle the plane.
///
/// A triangle straddles a plane iff at least one vertex is `Positive` AND at
/// least one is `Negative`.  A `Degenerate` (on-plane) vertex counts as
/// neither side.
fn not_straddling(signs: [Orientation; 3]) -> bool {
    let any_pos = signs.contains(&Orientation::Positive);
    let any_neg = signs.contains(&Orientation::Negative);
    !(any_pos && any_neg)
}
