//! Rays cast at the faces of a shell.
//!
//! Both questions about a face, whether the ray meets it and whether that is
//! ahead of the origin, are signs that [`orient_2d_arr`] and [`orient_3d`] give
//! exactly. A ray that meets an edge or a vertex is resolved by moving its
//! origin by `(0, ε, ε²)` for an infinitesimal `ε` (Edelsbrunner & Mücke,
//! "Simulation of Simplicity", ACM Transactions on Graphics 9(1):66–104, 1990).
//! It then meets no edge, and the faces around one agree on which side of it
//! the ray passes. The count does not depend on the unit of length, and whether
//! it is odd not on the winding of the faces.
//!
//! What it says about a point *on* a face, or closer to one than the coordinates
//! are accurate, is worth nothing. Every probe therefore also measures how far
//! it is from the nearest face.

use super::{position, NONE};
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::aabb::Aabb;
use crate::domain::geometry::predicates::{orient_2d_arr, orient_3d, Orientation};
use crate::infrastructure::spatial::bvh::with_bvh;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Probes that a face may meet, on average, before a tree over the faces is
/// built instead of passing over them. Building it costs about as much.
const SWEEP_LIMIT: usize = 32;

/// Corners of a triangle in the frame of a ray, which runs along the first axis.
pub(super) type Triangle = [[f64; 3]; 3];

/// Least and greatest coordinate along each axis.
type Spans = [(f64, f64); 3];

/// The origin of a ray, and what is known about it so far.
pub(super) struct Probe {
    /// Coordinates in the frame of the ray.
    pub(super) origin: [f64; 3],
    /// What the probe was sent for.
    pub(super) subject: u32,
    /// A face to ignore, for a ray that starts on it.
    skipped: u32,
    /// Faces crossed from behind less faces crossed from the front.
    pub(super) crossings: i32,
    /// The distance up to which faces are looked for.
    reach: f64,
    /// Distance to the nearest face, up to the reach.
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
            crossings: 0,
            reach,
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

    /// Whether the ray changes sides of a closed surface, all in all.
    pub(super) fn crosses_odd(&self) -> bool {
        self.crossings % 2 != 0
    }

    /// Whether something within these spans can be on the ray, or nearer than
    /// all that was found so far.
    #[inline]
    fn concerns(&self, spans: &Spans) -> bool {
        self.is_within(spans, 2, self.clearance)
            && self.is_within(spans, 1, self.clearance)
            && self.origin[0] <= spans[0].1 + self.clearance
            && (self.origin[0] >= spans[0].0 - self.clearance || self.is_beside(spans))
    }

    /// Whether something within these spans can be on the line of the ray.
    #[inline]
    fn is_beside(&self, spans: &Spans) -> bool {
        self.is_within(spans, 2, 0.0) && self.is_within(spans, 1, 0.0)
    }

    #[inline]
    fn is_within(&self, spans: &Spans, axis: usize, margin: f64) -> bool {
        let (low, high) = spans[axis];
        low - margin <= self.origin[axis] && self.origin[axis] <= high + margin
    }

    /// Takes a face into account that concerns the probe. `agrees` tells whether it counts as it is
    /// wound or the other way.
    fn meet(&mut self, triangle: &Triangle, spans: &Spans, agrees: bool) {
        if self.is_beside(spans)
            && self.origin[0] <= spans[0].1
            && let Some(faces_forward) = crosses(triangle, self.origin)
        {
            self.crossings += if faces_forward == agrees { 1 } else { -1 };
        }
        if self.is_within(spans, 0, self.clearance) {
            self.clearance = self.clearance.min(distance(triangle, self.origin));
        }
    }
}

/// Coordinates in cyclic order from `axis`. This keeps orientations.
#[inline]
fn along(point: Point3r, axis: usize) -> [f64; 3] {
    [point[axis], point[(axis + 1) % 3], point[(axis + 2) % 3]]
}

fn spans_of(triangle: &Triangle) -> Spans {
    [0, 1, 2].map(|axis| {
        let [a, b, c] = triangle.map(|corner| corner[axis]);
        (a.min(b).min(c), a.max(b).max(c))
    })
}

/// Some faces of a mesh, and which way each of them counts.
#[derive(Clone, Copy)]
pub(super) struct Surface<'a, T: Scalar> {
    pub(super) vertices: &'a VertexPool<T>,
    pub(super) faces: &'a [FaceData],
    /// For every face of the mesh, whether it counts as it is wound.
    pub(super) agrees: &'a [bool],
    /// The faces that make up the surface.
    pub(super) members: &'a [u32],
}

impl<T: Scalar> Surface<'_, T> {
    #[inline]
    pub(super) fn corners(&self, face: u32) -> [Point3r; 3] {
        self.faces[face as usize]
            .vertices
            .map(|vertex| position(self.vertices, vertex))
    }

    #[inline]
    fn triangle(&self, face: u32, axis: usize) -> Triangle {
        self.corners(face).map(|corner| along(corner, axis))
    }

    /// Casts every probe along `axis`. Returns how many times a probe was
    /// compared with a face.
    ///
    /// Few probes, or probes that few faces are beside, are answered in a pass
    /// over the faces. Otherwise a tree over the faces is built and searched.
    pub(super) fn cast(&self, axis: usize, probes: &mut [Probe]) -> usize {
        let limit = SWEEP_LIMIT.saturating_mul(self.members.len());
        let mut compared = 0;
        if self.sweep(axis, probes, limit, &mut compared) {
            return compared;
        }
        for probe in &mut *probes {
            (probe.crossings, probe.clearance) = (0, probe.reach);
        }
        compared + self.search(axis, probes)
    }

    /// Passes over the faces and looks up the probes beside each of them by
    /// their second coordinate. Gives up after more than `limit` comparisons.
    fn sweep(&self, axis: usize, probes: &mut [Probe], limit: usize, compared: &mut usize) -> bool {
        probes.sort_unstable_by(|a, b| f64::total_cmp(&a.origin[1], &b.origin[1]));
        let reach = probes
            .iter()
            .fold(0.0, |reach: f64, probe| reach.max(probe.reach));
        for &face in self.members {
            if *compared > limit {
                return false;
            }
            let triangle = self.triangle(face, axis);
            let spans = spans_of(&triangle);
            let (low, high) = (spans[1].0 - reach, spans[1].1 + reach);
            let first = probes.partition_point(|probe| probe.origin[1] < low);
            for probe in probes[first..]
                .iter_mut()
                .take_while(|probe| probe.origin[1] <= high)
            {
                *compared += 1;
                if probe.concerns(&spans) && probe.skipped != face {
                    probe.meet(&triangle, &spans, self.agrees[face as usize]);
                }
            }
        }
        true
    }

    /// Finds the faces that concern each probe in a tree over all of them.
    fn search(&self, axis: usize, probes: &mut [Probe]) -> usize {
        let boxes: Vec<Aabb<f64>> = self
            .members
            .iter()
            .map(|&face| {
                let [ahead, across, up] = spans_of(&self.triangle(face, axis));
                Aabb::new(
                    Point3r::new(ahead.0, across.0, up.0),
                    Point3r::new(ahead.1, across.1, up.1),
                )
            })
            .collect();
        let mut compared = 0;
        with_bvh(&boxes, |tree, token| {
            for probe in probes {
                tree.visit(
                    &token,
                    probe,
                    |probe, Aabb { min, max }| {
                        probe.concerns(&[(min.x, max.x), (min.y, max.y), (min.z, max.z)])
                    },
                    |probe, member| {
                        compared += 1;
                        let face = self.members[member];
                        if probe.skipped != face {
                            let triangle = self.triangle(face, axis);
                            let spans = spans_of(&triangle);
                            probe.meet(&triangle, &spans, self.agrees[face as usize]);
                        }
                    },
                );
            }
        });
        compared
    }
}

/// Whether the ray from `origin` crosses a triangle, and if so whether the
/// triangle faces the way that the ray runs.
fn crosses(triangle: &Triangle, origin: [f64; 3]) -> Option<bool> {
    let [a, b, c] = *triangle;
    let faces_forward = passes_left(a, b, origin);
    if passes_left(b, c, origin) != faces_forward || passes_left(c, a, origin) != faces_forward {
        return None;
    }
    // Looking along the ray, a triangle that faces forward is ahead of the
    // points behind its plane, and one that faces back of those in front of it.
    let is_ahead = triangle.iter().all(|corner| origin[0] < corner[0])
        || is_in_front(triangle, origin) != faces_forward;
    is_ahead.then_some(faces_forward)
}

/// Whether the triangle faces `origin`, or would if a point on it were moved a
/// little along the ray.
fn is_in_front(&[a, b, c]: &Triangle, origin: [f64; 3]) -> bool {
    match orient_3d(a, b, c, origin) {
        Orientation::Positive => true,
        Orientation::Negative => false,
        Orientation::Degenerate => passes_left(a, b, origin),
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
fn distance(triangle: &Triangle, point: [f64; 3]) -> f64 {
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

/// The winding number about `probe` of a surface that lacks `cap`, where the
/// probe was cast at that surface and triangles that make it closed are `cap`.
///
/// Of a closed surface it is the number of crossings. What the cap contributes
/// to it is the solid angle that it covers, as a share of the whole sphere. So
/// the time does not depend on the number of faces, but on the length of the
/// boundary. The solid angle of a triangle is
/// `2 atan2(a·(b × c), 1 + a·b + b·c + c·a)` for the unit vectors `a`, `b`, `c`
/// to its corners (van Oosterom & Strackee, "The Solid Angle of a Plane
/// Triangle", IEEE Transactions on Biomedical Engineering 30(2):125–126, 1983).
/// Its sign has to be that of the exact predicate, or a probe on the cap would
/// be on one side for the crossing and on the other for the angle.
pub(super) fn winding_without(cap: &[Triangle], probe: &Probe) -> f64 {
    let mut crossings = probe.crossings;
    let mut half_angles = 0.0;
    for triangle in cap {
        if let Some(faces_forward) = crosses(triangle, probe.origin) {
            crossings += if faces_forward { 1 } else { -1 };
        }
        let [a, b, c] = triangle.map(|corner| {
            let direction = Vector3r::from(corner) - Vector3r::from(probe.origin);
            let length = direction.norm();
            // A corner at the origin takes no part of the view.
            if length > 0.0 {
                direction / length
            } else {
                Vector3r::zeros()
            }
        });
        let half_angle = a
            .dot(b.cross(c))
            .abs()
            .atan2(1.0 + a.dot(b) + b.dot(c) + c.dot(a));
        half_angles += if is_in_front(triangle, probe.origin) {
            -half_angle
        } else {
            half_angle
        };
    }
    // The whole sphere is `4 pi`, or `2 pi` in half angles.
    f64::from(crossings) - half_angles / (2.0 * std::f64::consts::PI)
}

#[cfg(test)]
mod tests;
