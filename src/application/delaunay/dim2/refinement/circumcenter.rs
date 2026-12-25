//! Circumcenter computation for triangles.
//!
//! # Theorem — Circumcenter as Voronoi Vertex
//!
//! **Statement**: The circumcenter of a Delaunay triangle is the Voronoi
//! vertex dual to the three generators.  It is equidistant from all three
//! vertices of the triangle.
//!
//! **Proof sketch**: The circumcenter is defined as the intersection of
//! the perpendicular bisectors of any two edges.  By construction, it is
//! equidistant from all three vertices, hence it is the center of the
//! unique circumscribed circle.

use crate::application::delaunay::dim2::pslg::vertex::PslgVertex;
use crate::domain::core::scalar::Real;
use crate::domain::geometry::predicates::{orient_2d, Orientation};

/// Compute the circumcenter of triangle `(a, b, c)`.
///
/// Returns `(cx, cy)`.
///
/// # Panics
///
/// Returns `None` if the three points are collinear (degenerate triangle).
#[must_use]
pub fn circumcenter(a: &PslgVertex, b: &PslgVertex, c: &PslgVertex) -> Option<(Real, Real)> {
    // Using the formula from Shewchuk's "Triangle" library.
    let ax = a.x - c.x;
    let ay = a.y - c.y;
    let bx = b.x - c.x;
    let by = b.y - c.y;

    let d = 2.0 * (ax * by - ay * bx);

    // Scale-relative degenerate guard: |d| ≈ 2·|AC|·|BC|·sin(θ).
    // For near-collinear triangles sin(θ) → 0 and d → 0.
    let scale = ((ax * ax + ay * ay) * (bx * bx + by * by))
        .sqrt()
        .max(1e-30);
    if d.abs() < scale * 1e-14 {
        return None; // Degenerate (collinear or near-collinear).
    }

    let a_sq = ax * ax + ay * ay;
    let b_sq = bx * bx + by * by;

    let cx = (a_sq * by - b_sq * ay) / d + c.x;
    let cy = (b_sq * ax - a_sq * bx) / d + c.y;

    Some((cx, cy))
}

/// Compute the off-center of the triangle `(a, b, c)`.
///
/// Let `p`, `q` be the shortest edge, of length `l`. On its perpendicular
/// bisector, on the side of the third vertex, lies the point `c'` whose
/// triangle `(p, q, c')` has the radius-edge ratio `ratio_bound = β` exactly.
/// Its distance from the edge is
///
/// $$h = l\,\bigl(\beta + \sqrt{\beta^2 - 1/4}\bigr)$$
///
/// because the circumcenter of that triangle is `l·√(β² − 1/4)` away from the
/// edge and `c'` is one circumradius `β·l` further. The off-center is the
/// circumcenter of `(a, b, c)` if that is no further than `c'`, and `c'`
/// otherwise. Inserting `c'` instead of a distant circumcenter leaves a
/// triangle that is just good enough at the short edge, instead of one that
/// is skinny again, and so takes fewer vertices to reach the bound.
///
/// Returns `None` for collinear points.
///
/// # Reference
///
/// Üngör, A. (2009), "Off-centers: A new type of Steiner points for computing
/// size-optimal quality-guaranteed Delaunay triangulations", *Computational
/// Geometry* 42(2).
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "standard vertex naming for a triangle and its shortest edge"
)]
pub fn off_center(
    a: &PslgVertex,
    b: &PslgVertex,
    c: &PslgVertex,
    ratio_bound: Real,
) -> Option<(Real, Real)> {
    let (ab, bc, ca) = (a.dist_sq(b), b.dist_sq(c), c.dist_sq(a));
    let (p, q, apex) = if ab <= bc && ab <= ca {
        (a, b, c)
    } else if bc <= ca {
        (b, c, a)
    } else {
        (c, a, b)
    };

    // The apex sees the shortest edge under the smallest angle, γ. That angle
    // is acute, so the circumcenter is on the same side of the edge, at the
    // distance (l/2)·cot γ. The exact orientation gives the side, also for
    // needles whose cross product is lost to rounding.
    let side = match orient_2d(&p.to_point2(), &q.to_point2(), &apex.to_point2()) {
        Orientation::Positive => 1.0,
        Orientation::Negative => -1.0,
        Orientation::Degenerate => return None,
    };
    let (px, py) = (p.x - apex.x, p.y - apex.y);
    let (qx, qy) = (q.x - apex.x, q.y - apex.y);
    let dot = px * qx + py * qy;
    let cross = (px * qy - py * qx) * side;

    // Heights in units of l. The comparison is multiplied out, because the
    // cross product of a needle can round to zero or below.
    let furthest = ratio_bound + (ratio_bound * ratio_bound - 0.25).max(0.0).sqrt();
    let height = if 0.5 * dot <= furthest * cross {
        0.5 * dot / cross
    } else {
        furthest
    };
    let (normal_x, normal_y) = ((p.y - q.y) * side, (q.x - p.x) * side);
    Some((
        (p.x + q.x) * 0.5 + normal_x * height,
        (p.y + q.y) * 0.5 + normal_y * height,
    ))
}
