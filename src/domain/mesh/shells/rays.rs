//! Rays cast at the faces of a shell.
//!
//! Both questions about a face, whether the ray meets it and whether that is
//! ahead of the origin, are signs that [`orient_2d_arr`] and [`orient_3d`] give
//! exactly. A ray that meets an edge or a vertex is resolved by moving its
//! origin by `(0, ε, ε²)` for an infinitesimal `ε` (Edelsbrunner & Mücke,
//! "Simulation of Simplicity", ACM Transactions on Graphics 9(1):66–104, 1990).
//! It then meets no edge, and the faces around one agree on which side of it
//! the ray passes. The count does not depend on the unit of length or on the
//! winding of the faces.
//!
//! What it says about a point *on* a face, or closer to one than the coordinates
//! are accurate, is worth nothing. Every probe therefore also measures how far
//! it is from the nearest face.

use super::{position, NONE};
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::predicates::{orient_2d_arr, orient_3d, Orientation};
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// The origin of a ray, and what is known about it so far.
pub(super) struct Probe {
    /// Coordinates in the frame of the ray, which runs along the first axis.
    origin: [f64; 3],
    /// What the probe was sent for.
    pub(super) subject: u32,
    /// A face to ignore, for a ray that starts on it.
    skipped: u32,
    /// Whether the ray crosses an odd number of faces.
    pub(super) crosses_odd: bool,
    /// Distance to the nearest face, up to the reach given at the start.
    pub(super) clearance: f64,
}

impl Probe {
    /// A probe for `subject` from `origin` along `axis` that looks for faces
    /// within `reach`.
    pub(super) fn new(origin: Point3r, axis: usize, subject: u32, reach: f64) -> Self {
        Self {
            origin: along(origin, axis),
            subject,
            skipped: NONE,
            crosses_odd: false,
            clearance: reach,
        }
    }

    /// The same probe, blind to the face that it starts on.
    pub(super) fn ignoring(self, face: u32) -> Self {
        Self {
            skipped: face,
            ..self
        }
    }

    /// Whether the origin is a point at all.
    pub(super) fn is_finite(&self) -> bool {
        self.origin.iter().all(|x| x.is_finite())
    }
}

/// Coordinates in cyclic order from `axis`. This keeps orientations.
#[inline]
fn along(point: Point3r, axis: usize) -> [f64; 3] {
    [point[axis], point[(axis + 1) % 3], point[(axis + 2) % 3]]
}

/// Casts every probe along `axis` at all of `shell` in a single pass.
///
/// The probes are looked up by their second coordinate, so a face only meets
/// those that it could concern.
pub(super) fn cast_all<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    shell: &[u32],
    axis: usize,
    probes: &mut [Probe],
) {
    probes.sort_unstable_by(|a, b| f64::total_cmp(&a.origin[1], &b.origin[1]));
    let reach = probes
        .iter()
        .fold(0.0, |reach: f64, probe| reach.max(probe.clearance));
    for &face in shell {
        let triangle = faces[face as usize]
            .vertices
            .map(|vertex| along(position(vertices, vertex), axis));
        let spans = [0, 1, 2].map(|axis| {
            let [a, b, c] = triangle.map(|corner| corner[axis]);
            (a.min(b).min(c), a.max(b).max(c))
        });
        let (low, high) = (spans[1].0 - reach, spans[1].1 + reach);
        let first = probes.partition_point(|probe| probe.origin[1] < low);
        for probe in probes[first..]
            .iter_mut()
            .take_while(|probe| probe.origin[1] <= high)
        {
            let [ahead, across, up] = probe.origin;
            // Most faces are to the side of the ray or behind it, out of reach.
            if up < spans[2].0 - probe.clearance
                || up > spans[2].1 + probe.clearance
                || ahead > spans[0].1 + probe.clearance
                || probe.skipped == face
            {
                continue;
            }
            probe.crosses_odd ^= crosses(&triangle, &spans, probe.origin);
            if ahead >= spans[0].0 - probe.clearance
                && across >= spans[1].0 - probe.clearance
                && across <= spans[1].1 + probe.clearance
            {
                let distance = distance(&triangle, probe.origin);
                probe.clearance = probe.clearance.min(distance);
            }
        }
    }
}

/// Whether the ray from `origin` crosses a triangle with the given extents.
fn crosses(triangle: &[[f64; 3]; 3], spans: &[(f64, f64); 3], origin: [f64; 3]) -> bool {
    let [ahead, across, up] = *spans;
    if !(across.0..=across.1).contains(&origin[1])
        || !(up.0..=up.1).contains(&origin[2])
        || !(..=ahead.1).contains(&origin[0])
    {
        return false;
    }
    let [a, b, c] = *triangle;
    let faces_forward = passes_left(a, b, origin);
    if passes_left(b, c, origin) != faces_forward || passes_left(c, a, origin) != faces_forward {
        return false;
    }
    if origin[0] < ahead.0 {
        return true;
    }
    // Looking along the ray, a triangle that faces forward is ahead of the
    // points behind its plane, and one that faces back of those in front of it.
    match orient_3d(a, b, c, origin) {
        Orientation::Positive => !faces_forward,
        Orientation::Negative => faces_forward,
        Orientation::Degenerate => false,
    }
}

/// Whether the ray, moved by `(0, ε, ε²)`, passes left of the edge as seen
/// against its direction.
///
/// Moving it changes the determinant by `(from₂ − to₂) ε + (to₁ − from₁) ε²`,
/// which decides if it is zero. An edge along the ray has neither term, and its
/// triangle no area across the ray.
fn passes_left(from: [f64; 3], to: [f64; 3], origin: [f64; 3]) -> bool {
    let flat = |point: [f64; 3]| [point[1], point[2]];
    match orient_2d_arr(flat(from), flat(to), flat(origin)) {
        Orientation::Positive => true,
        Orientation::Negative => false,
        Orientation::Degenerate => from[2] > to[2] || (from[2] >= to[2] && from[1] < to[1]),
    }
}

/// Distance from `point` to the triangle.
fn distance(triangle: &[[f64; 3]; 3], point: [f64; 3]) -> f64 {
    let point = Vector3r::from(point);
    let [a, b, c] = triangle.map(Vector3r::from);
    let edges = [(a, b), (b, c), (c, a)];
    let normal = (b - a).cross(c - a);
    let above_interior = edges
        .iter()
        .all(|&(from, to)| (to - from).cross(point - from).dot(normal) >= 0.0);
    let length = normal.norm();
    if above_interior && length > 0.0 {
        return (point - a).dot(normal).abs() / length;
    }
    edges
        .into_iter()
        .map(|(from, to)| {
            let (edge, offset) = (to - from, point - from);
            let square = edge.norm_squared();
            let along = if square > 0.0 {
                (offset.dot(edge) / square).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (offset - edge * along).norm()
        })
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests;
