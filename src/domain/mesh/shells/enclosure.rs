//! Which shells lie inside others.
//!
//! A shell is inside a closed one if any point of it is, provided the two do
//! not cross, and a point is inside if a ray from it crosses the closed shell
//! an odd number of times (Jordan–Brouwer). The candidates come from a sweep
//! over the bounding boxes: a shell can only be inside one whose box contains
//! its own.
//!
//! A shell with a hole or crack has no inside in this sense, but it still
//! encloses what it surrounds. There a point counts as inside if the winding
//! number of the shell about it, the share of the directions that it covers, is
//! above [`GWN_INSIDE_THRESHOLD`], where Booleans call a point inside without
//! further evidence (Jacobson et al., "Robust Inside-Outside Segmentation using
//! Generalized Winding Numbers", ACM Transactions on Graphics 32(4):33, 2013).
//! That tells the wall of a cavity behind a cracked skin from a body near the
//! rim of a bowl.
//!
//! # Rays
//!
//! They run along `+x`, and both questions about a face, whether the ray
//! meets it and on which side of its plane the ray starts, are signs that
//! [`orient_2d_arr`] and [`orient_3d`] give exactly. A ray that meets an edge
//! or a vertex is resolved by moving its origin by `(0, ε, ε²)` for an
//! infinitesimal `ε` (Edelsbrunner & Mücke, "Simulation of Simplicity", ACM
//! Transactions on Graphics 9(1):66–104, 1990). It then meets no edge, and the
//! faces around one agree on which side of it the ray passes. There is no
//! tolerance and no dependence on the unit of length or on the winding of the
//! faces.
//!
//! A point *on* the other shell tells nothing. Shells may touch, for instance
//! where a pinched vertex has been split, so another point is tried then.
//! Shells that cross each other bound no solid; each point then speaks for the
//! part of the shell around it.

use super::{position, Shape, Shells};
use crate::domain::core::constants::GWN_INSIDE_THRESHOLD;
use crate::domain::core::scalar::{Point3r, Scalar};
use crate::domain::geometry::normal::triangle_centroid;
use crate::domain::geometry::predicates::{orient_2d_arr, orient_3d, Orientation};
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Points of a shell that are tried before it counts as lying on the other.
///
/// Corners alternate with centroids, spread over the shell: a solid inscribed
/// in another has all its corners on it but not its faces.
const ATTEMPTS: usize = 16;

/// Fewer faces than this are no skin around anything. Triangle soup has many
/// such shells, and need not be searched for what they enclose.
const FEWEST_ENCLOSING: usize = 3;

/// Tells for every shell whether an odd number of others enclose it.
pub(super) fn odd_depth<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    shells: &Shells,
    closed: &[bool],
    shapes: &[Shape],
) -> Vec<bool> {
    let mut odd = vec![false; shapes.len()];
    let mut nested = nested_boxes(shells, shapes);
    nested.sort_unstable();

    let mut pending: Vec<u32> = Vec::new();
    let mut probes: Vec<Probe> = Vec::new();
    for pairs in nested.chunk_by(|first, second| first.0 == second.0) {
        let outer_shell = pairs[0].0 as usize;
        let outer = shells.faces.get(outer_shell);
        pending.clear();
        pending.extend(pairs.iter().map(|&(_, inner)| inner));
        for attempt in 0..ATTEMPTS {
            if pending.is_empty() {
                break;
            }
            probes.clear();
            probes.extend(
                pending
                    .drain(..)
                    .map(|shell| Probe {
                        origin: sample(vertices, faces, shells.faces.get(shell as usize), attempt),
                        shell,
                        inside: false,
                        touches: false,
                    })
                    // A point that is nowhere is not inside anything, and
                    // would break the order the rays are looked up in.
                    .filter(|probe| probe.origin.iter().all(|x| x.is_finite())),
            );
            cast_all(vertices, faces, outer, &mut probes);
            for probe in &probes {
                if probe.touches {
                    pending.push(probe.shell);
                    continue;
                }
                let inside = if closed[outer_shell] {
                    probe.inside
                } else {
                    surrounds(vertices, faces, shells, outer, probe.origin)
                };
                odd[probe.shell as usize] ^= inside;
            }
        }
    }
    odd
}

/// Pairs `(outer, inner)` of shells with the box of `outer` around that of
/// `inner`, by a sweep along `x`.
fn nested_boxes(shells: &Shells, shapes: &[Shape]) -> Vec<(u32, u32)> {
    let mut order: Vec<u32> = (0_u32..).zip(shapes).map(|(shell, _)| shell).collect();
    let bounds = |shell: u32| &shapes[shell as usize].bounds;
    order.sort_unstable_by(|&a, &b| f64::total_cmp(&bounds(a).min.x, &bounds(b).min.x));

    let mut pairs = Vec::new();
    let mut open: Vec<u32> = Vec::new();
    let mut entering = order.iter().copied().peekable();
    for &inner in &order {
        let start = bounds(inner).min.x;
        while let Some(outer) = entering.next_if(|&shell| bounds(shell).min.x <= start) {
            if shells.faces.get(outer as usize).len() >= FEWEST_ENCLOSING {
                open.push(outer);
            }
        }
        open.retain(|&outer| {
            if outer != inner && bounds(outer).contains_aabb(bounds(inner)) {
                pairs.push((outer, inner));
            }
            bounds(outer).max.x >= start
        });
    }
    pairs
}

/// The origin of a ray along `+x`, and what it has met so far.
struct Probe {
    origin: [f64; 3],
    shell: u32,
    /// Whether the ray has crossed an odd number of faces.
    inside: bool,
    /// Whether the origin lies on a face.
    touches: bool,
}

/// The point of `shell` to try at the given attempt.
fn sample<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    shell: &[u32],
    attempt: usize,
) -> [f64; 3] {
    let face = shell[attempt * shell.len() / ATTEMPTS];
    let corners = faces[face as usize]
        .vertices
        .map(|vertex| position(vertices, vertex));
    let point = if attempt.is_multiple_of(2) {
        corners[attempt / 2 % 3]
    } else {
        triangle_centroid(&corners[0], &corners[1], &corners[2])
    };
    [point.x, point.y, point.z]
}

/// Casts every probe at all faces of one shell in a single pass.
fn cast_all<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    outer: &[u32],
    probes: &mut [Probe],
) {
    probes.sort_unstable_by(|a, b| f64::total_cmp(&a.origin[1], &b.origin[1]));
    for &face in outer {
        let triangle = faces[face as usize].vertices.map(|vertex| {
            let point = position(vertices, vertex);
            [point.x, point.y, point.z]
        });
        let (low, high) = span(&triangle, 1);
        let first = probes.partition_point(|probe| probe.origin[1] < low);
        for probe in probes[first..]
            .iter_mut()
            .take_while(|probe| probe.origin[1] <= high)
        {
            match cast(&triangle, probe.origin) {
                Hit::Miss => {}
                Hit::Crosses => probe.inside = !probe.inside,
                Hit::Touches => probe.touches = true,
            }
        }
    }
}

/// Whether the winding number of a shell about `origin` is that of an inner
/// point, counting all its faces in the winding of its seed.
///
/// The solid angle of a face is `2 atan2(a·(b × c), 1 + a·b + b·c + c·a)` for
/// the unit vectors `a`, `b`, `c` to its corners (van Oosterom & Strackee, "The
/// Solid Angle of a Plane Triangle", IEEE Transactions on Biomedical
/// Engineering 30(2):125–126, 1983).
fn surrounds<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    shells: &Shells,
    outer: &[u32],
    origin: [f64; 3],
) -> bool {
    let origin = Point3r::new(origin[0], origin[1], origin[2]);
    let mut half_angles = 0.0;
    for &face in outer {
        let [a, b, c] = faces[face as usize].vertices.map(|vertex| {
            let direction = position(vertices, vertex) - origin;
            direction / direction.norm()
        });
        let half_angle = (a.dot(b.cross(c))).atan2(1.0 + a.dot(b) + b.dot(c) + c.dot(a));
        half_angles += if shells.agrees[face as usize] {
            half_angle
        } else {
            -half_angle
        };
    }
    // The whole sphere is `4 pi`, or `2 pi` in half angles.
    half_angles.abs() > GWN_INSIDE_THRESHOLD * 2.0 * std::f64::consts::PI
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hit {
    Miss,
    Crosses,
    Touches,
}

/// What a ray from `origin` along `+x` does at a triangle.
fn cast(triangle: &[[f64; 3]; 3], origin: [f64; 3]) -> Hit {
    let [a, b, c] = *triangle;
    let (low, high) = span(triangle, 2);
    let (_, ahead) = span(triangle, 0);
    if !(low..=high).contains(&origin[2]) || !(..=ahead).contains(&origin[0]) {
        return Hit::Miss;
    }
    let side = orient_3d(a, b, c, origin);
    if side.is_degenerate() {
        // In the plane of the triangle, the ray meets it here or nowhere: it
        // leaves the plane, or stays in it and passes when moved by `ε`.
        return if contains_coplanar(triangle, origin) {
            Hit::Touches
        } else {
            Hit::Miss
        };
    }
    let turns = [(a, b), (b, c), (c, a)].map(|(from, to)| passes_left(from, to, origin));
    let faces_forward = turns[0];
    if turns != [faces_forward; 3] {
        return Hit::Miss;
    }
    // Looking along `+x`, a triangle that faces forward is ahead of the points
    // behind its plane, and one that faces back of the points in front of it.
    if side.is_negative() == faces_forward {
        Hit::Crosses
    } else {
        Hit::Miss
    }
}

/// Whether the ray, moved by `(0, ε, ε²)`, passes left of the edge in `(y, z)`.
///
/// Moving it changes the determinant by
/// `(from.z − to.z) ε + (to.y − from.y) ε²`, which decides if it is zero. An
/// edge along the ray has neither term, and its triangle no area in `(y, z)`.
fn passes_left(from: [f64; 3], to: [f64; 3], origin: [f64; 3]) -> bool {
    let flat = |point: [f64; 3]| [point[1], point[2]];
    match orient_2d_arr(flat(from), flat(to), flat(origin)) {
        Orientation::Positive => true,
        Orientation::Negative => false,
        Orientation::Degenerate => from[2] > to[2] || (from[2] >= to[2] && from[1] < to[1]),
    }
}

/// Whether a point in the plane of a triangle lies on it, edges included.
///
/// A triangle of no area counts as not containing anything; its edges belong
/// to its neighbours too.
fn contains_coplanar(triangle: &[[f64; 3]; 3], point: [f64; 3]) -> bool {
    let [a, b, c] = *triangle;
    [(1, 2), (2, 0), (0, 1)]
        .into_iter()
        .find_map(|(i, j)| {
            let turn = |from: [f64; 3], to: [f64; 3], at: [f64; 3]| {
                orient_2d_arr([from[i], from[j]], [to[i], to[j]], [at[i], at[j]])
            };
            let winding = turn(a, b, c);
            (!winding.is_degenerate()).then(|| {
                [(a, b), (b, c), (c, a)].into_iter().all(|(from, to)| {
                    let at = turn(from, to, point);
                    at.is_degenerate() || at == winding
                })
            })
        })
        .unwrap_or(false)
}

#[inline]
fn span(triangle: &[[f64; 3]; 3], axis: usize) -> (f64, f64) {
    let [a, b, c] = triangle.map(|corner| corner[axis]);
    (a.min(b).min(c), a.max(b).max(c))
}

#[cfg(test)]
mod tests;
