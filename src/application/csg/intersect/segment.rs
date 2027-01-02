//! Floating-point line intersection math.

use super::types::SnapSegment;
use crate::domain::core::constants::{DEGENERATE_NORMAL_REL_SQ, INTERVAL_OVERLAP_REL};
use crate::domain::core::scalar::Point3r;
use crate::domain::geometry::predicates::Orientation;

/// Compute the segment that two triangles in different planes have in common.
///
/// `signs1` and `signs2` are the sides of the corners of one triangle on the plane
/// of the other. They decide where an edge crosses that plane, and a corner on it
/// is taken as it is; the distances only place the crossings in between.
///
/// Returns `None` if the triangles are apart or have one point in common.
#[expect(
    clippy::many_single_char_names,
    reason = "standard triangle vertex naming for segment-intersection math"
)]
pub(crate) fn compute_segment(
    t1: [&Point3r; 3],
    signs1: [Orientation; 3],
    t2: [&Point3r; 3],
    signs2: [Orientation; 3],
) -> Option<SnapSegment> {
    let ([a, b, c], [d, e, f]) = (t1, t2);
    let n1 = (b - a).cross(c - a);
    let n2 = (e - d).cross(f - d);

    // Direction of the intersection line (L = n1 × n2).
    let dir = n1.cross(n2);

    // Choose the axis with the largest |dir| component to maximise numerical
    // stability of the 1-D projection (Möller 1997 §3).
    let abs_dir = [dir.x.abs(), dir.y.abs(), dir.z.abs()];
    let max_axis = if abs_dir[0] >= abs_dir[1] && abs_dir[0] >= abs_dir[2] {
        0
    } else if abs_dir[1] >= abs_dir[2] {
        1
    } else {
        2
    };
    let coord = |p: &Point3r| match max_axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    };

    // Signed distances of T1 vertices to T2's plane (un-normalised).
    let da = n2.dot(a - d);
    let db = n2.dot(b - d);
    let dc = n2.dot(c - d);
    // Signed distances of T2 vertices to T1's plane.
    let dd = n1.dot(d - a);
    let de = n1.dot(e - a);
    let df = n1.dot(f - a);

    // 1-D projections onto the intersection line (max-axis coordinate).
    let (pa, pb, pc) = (coord(a), coord(b), coord(c));
    let (pd, pe, pf) = (coord(d), coord(e), coord(f));

    let (t1_min, t1_max, pt1_enter, pt1_leave) =
        edge_crossings_interval(t1, [pa, pb, pc], [da, db, dc], signs1)?;
    let (t2_min, t2_max, pt2_enter, pt2_leave) =
        edge_crossings_interval(t2, [pd, pe, pf], [dd, de, df], signs2)?;

    // Overlap of the two intervals.
    let t_enter = t1_min.max(t2_min);
    let t_leave = t1_max.min(t2_max);

    // Scale-relative interval gap tolerance.
    let span = (t1_max - t1_min)
        .abs()
        .max((t2_max - t2_min).abs())
        .max(1e-30);
    if t_enter > t_leave + INTERVAL_OVERLAP_REL * span {
        return None;
    }

    // Select the 3-D endpoints from whichever triangle provides each bound.
    let start = if t1_min >= t2_min {
        pt1_enter
    } else {
        pt2_enter
    };
    let end = if t1_max <= t2_max {
        pt1_leave
    } else {
        pt2_leave
    };

    // Scale-relative touching-point check: compare squared length against L² edge scale.
    let max_edge_sq = |tri: [&Point3r; 3]| {
        (tri[1] - tri[0])
            .norm_squared()
            .max((tri[2] - tri[1]).norm_squared())
            .max((tri[0] - tri[2]).norm_squared())
    };
    let edge_scale_sq = max_edge_sq(t1).max(max_edge_sq(t2));
    if (end - start).norm_squared() < DEGENERATE_NORMAL_REL_SQ * edge_scale_sq {
        return None; // Touching at a single point only.
    }

    Some(SnapSegment { start, end })
}

/// Compute the interval `[t_min, t_max]` where a triangle's edges cross the
/// other triangle's plane, together with the 3-D crossing points.
///
/// Returns `None` for degenerate configurations where fewer than two distinct
/// crossings are found.
fn edge_crossings_interval(
    verts: [&Point3r; 3],
    projs: [f64; 3],
    dists: [f64; 3],
    signs: [Orientation; 3],
) -> Option<(f64, f64, Point3r, Point3r)> {
    let mut crossings = [(0.0, Point3r::default()); 3];
    let mut count = 0;
    let mut push = |crossing| {
        crossings[count] = crossing;
        count += 1;
    };

    // The three corners and the three edges make at most two crossings between
    // them: each corner on the plane takes the crossings of its two edges.
    for i in 0..3 {
        let j = (i + 1) % 3;
        if signs[i].is_degenerate() {
            push((projs[i], *verts[i]));
        } else if !signs[j].is_degenerate() && signs[i] != signs[j] {
            // The signs are exact and the distances rounded, so these may even agree.
            let across = dists[i] - dists[j];
            let t = if across == 0.0 {
                0.5
            } else {
                (dists[i] / across).clamp(0.0, 1.0)
            };
            push((
                projs[i] + (projs[j] - projs[i]) * t,
                lerp(verts[i], verts[j], t),
            ));
        }
    }

    // Deduplicate by 1-D projection (vertex-on-plane may appear from two edges).
    // Scale-relative: use projection span for dedup tolerance.
    let proj_span = projs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - projs.iter().copied().fold(f64::INFINITY, f64::min);
    let dedup_tol = INTERVAL_OVERLAP_REL * proj_span.abs().max(1e-30);

    let slice = &mut crossings[0..count];
    slice.sort_by(|x, y| x.0.total_cmp(&y.0));

    let mut new_count = count;
    if count > 1 {
        let mut write = 1;
        for read in 1..count {
            if (slice[read].0 - slice[write - 1].0).abs() >= dedup_tol {
                slice[write] = slice[read];
                write += 1;
            }
        }
        new_count = write;
    }

    if new_count < 2 {
        return None;
    }

    let (t_min, pt_min) = slice[0];
    let (t_max, pt_max) = slice[new_count - 1];
    Some((t_min, t_max, pt_min, pt_max))
}

/// Linear interpolation between two 3-D points.
#[inline]
fn lerp(a: &Point3r, b: &Point3r, t: f64) -> Point3r {
    Point3r::new(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
    )
}
