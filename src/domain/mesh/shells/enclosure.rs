//! Which shells lie inside others.
//!
//! Provided two shells do not cross, one is inside the other if any point of it
//! is. A point is inside a closed shell if a ray from it crosses that shell an
//! odd number of times (Jordan–Brouwer); see [`super::rays`].
//!
//! # Contact
//!
//! Solids rest on each other, and the coordinates of the faces in contact are
//! rounded. There the surfaces cross by a few units in the last place, or by
//! whatever a file format rounds to, and a point in the contact lies on either
//! side by chance. A point tells as much as it is away from the other shell, so
//! that is the weight of its vote, up to a full vote at 1/16 of the size of the
//! shell it belongs to. Face centres and corners of the shell vote in turn:
//!
//! - Two full votes ahead decide. This is all that happens for shells that are
//!   apart by that much somewhere, which is nearly always.
//! - After [`ATTEMPTS`] votes, a side with seven eighths of the total weight
//!   wins. So a cavity just under the skin is recognized.
//! - Otherwise, or if the weight is no more than rounding of the coordinates
//!   explains (`8 EPSILON` times the largest one, per vote), the shells coincide
//!   and nothing is concluded.
//!
//! Coincident shells may be a solid and its copy, or the wall of a cavity and
//! the plug that fills it. Positions cannot tell these apart, but in the second
//! case one faces the other way. A shell therefore keeps the winding it has if
//! its nesting speaks against it and a coincident one faces the other way.
//!
//! # Holes
//!
//! A shell with a hole or crack has no inside in the sense above, but it still
//! encloses what it surrounds. There a point counts as inside if the winding
//! number of the shell about it, the share of the directions that it covers, is
//! above [`GWN_INSIDE_THRESHOLD`], where Booleans call a point inside without
//! further evidence (Jacobson et al., "Robust Inside-Outside Segmentation using
//! Generalized Winding Numbers", ACM Transactions on Graphics 32(4):33, 2013).
//! That tells the wall of a cavity behind a cracked skin from a body near the
//! rim of a bowl.

use super::rays::{cast_all, Probe};
use super::{position, Shape, Shells};
use crate::domain::core::constants::GWN_INSIDE_THRESHOLD;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::aabb::Aabb;
use crate::domain::geometry::normal::triangle_centroid;
use crate::infrastructure::spatial::bvh::with_bvh;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use eunomia::NumericElement;

/// Points of a shell that vote on whether it is inside another: 16 face
/// centres, which are all of them for a small shell, and 8 corners.
const ATTEMPTS: usize = 24;

/// Size of a shell over the clearance at which a point has a full vote.
const SIZE_PER_VOTE: f64 = 16.0;

/// Fewer faces than this are no skin around anything. Triangle soup has many
/// such shells, and need not be searched for what they enclose.
const FEWEST_ENCLOSING: usize = 3;

/// Tells for every shell whether its faces point into the region it bounds:
/// because an odd number of other shells enclose it, or because it coincides
/// with one that takes the other side.
pub(super) fn cavity_walls<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    shells: &Shells,
    shapes: &[Shape],
) -> Vec<bool> {
    let mut walls = vec![false; shapes.len()];
    let mut coincident: Vec<(u32, u32)> = Vec::new();
    let rounding = 8.0 * <T as NumericElement>::to_f64(T::EPSILON);

    // Shells without a place in space enclose nothing.
    let placed: Vec<u32> = (0_u32..)
        .zip(shapes)
        .filter(|(_, shape)| shape.size.is_finite())
        .map(|(shell, _)| shell)
        .collect();
    let boxes: Vec<Aabb<f64>> = placed
        .iter()
        .map(|&shell| shapes[shell as usize].bounds)
        .collect();
    with_bvh(&boxes, |tree, token| {
        let mut found: Vec<usize> = Vec::new();
        let mut ballots: Vec<Ballot> = Vec::new();
        let mut probes: Vec<Probe> = Vec::new();
        for &outer in &placed {
            let members = shells.faces.get(outer as usize);
            if members.len() < FEWEST_ENCLOSING {
                continue;
            }
            let around = &shapes[outer as usize];
            found.clear();
            tree.query_overlapping(&around.bounds, &token, &mut found);
            ballots.clear();
            ballots.extend(
                found
                    .iter()
                    .map(|&index| placed[index])
                    .filter(|&inner| inner != outer)
                    .filter_map(|inner| Ballot::open(inner, &shapes[inner as usize], around)),
            );
            ballots.sort_unstable_by_key(|ballot| ballot.shell);

            for attempt in 0..ATTEMPTS {
                if ballots.iter().all(Ballot::is_decided) {
                    break;
                }
                probes.clear();
                probes.extend(
                    (0_u32..)
                        .zip(&ballots)
                        .filter(|(_, ballot)| !ballot.is_decided())
                        .map(|(index, ballot)| {
                            let shell = shells.faces.get(ballot.shell as usize);
                            let origin = sample(vertices, faces, shell, attempt);
                            Probe::new(origin, 0, index, ballot.full_vote)
                        })
                        .filter(Probe::is_finite),
                );
                cast_all(vertices, faces, members, 0, &mut probes);
                for probe in &probes {
                    let ballot = &mut ballots[probe.subject as usize];
                    let inside = if shells.closed[outer as usize] {
                        probe.crosses_odd
                    } else {
                        let shell = shells.faces.get(ballot.shell as usize);
                        let origin = sample(vertices, faces, shell, attempt);
                        surrounds(vertices, faces, shells, members, origin)
                    };
                    ballot.cast(inside, probe.clearance);
                }
            }
            for ballot in &ballots {
                let inner = &shapes[ballot.shell as usize];
                let noise = rounding * around.farthest().max(inner.farthest());
                match ballot.verdict(noise) {
                    Some(inside) => walls[ballot.shell as usize] ^= inside,
                    None => coincident.push((ballot.shell, outer)),
                }
            }
        }
    });

    // Decided from the windings as they are, so the order does not matter.
    let kept: Vec<u32> = coincident
        .iter()
        .filter(|&&(shell, other)| {
            let outward = |shell: u32| shapes[shell as usize].points_out;
            outward(shell) == walls[shell as usize] && outward(shell) != outward(other)
        })
        .map(|&(shell, _)| shell)
        .collect();
    for shell in kept {
        walls[shell as usize] = !shapes[shell as usize].points_out;
    }
    walls
}

/// The votes on whether one shell is inside another.
struct Ballot {
    shell: u32,
    /// The clearance beyond which a point counts no more.
    full_vote: f64,
    /// Weight for inside less weight for outside.
    lead: f64,
    total: f64,
}

impl Ballot {
    /// `None` if the box of the shell is not within that of the one around it.
    /// It may reach out by one vote, since both boxes are rounded too.
    fn open(shell: u32, inner: &Shape, around: &Shape) -> Option<Self> {
        let full_vote = inner.size / SIZE_PER_VOTE;
        let slack = Vector3r::new(full_vote, full_vote, full_vote);
        let widened = Aabb::new(around.bounds.min - slack, around.bounds.max + slack);
        widened.contains_aabb(&inner.bounds).then_some(Self {
            shell,
            full_vote,
            lead: 0.0,
            total: 0.0,
        })
    }

    fn cast(&mut self, inside: bool, clearance: f64) {
        self.lead += if inside { clearance } else { -clearance };
        self.total += clearance;
    }

    fn is_decided(&self) -> bool {
        self.lead.abs() >= 2.0 * self.full_vote
    }

    fn verdict(&self, noise: f64) -> Option<bool> {
        let clear = self.total > noise * f64::from(u8::try_from(ATTEMPTS).unwrap_or(u8::MAX));
        (clear && self.lead.abs() > 0.75 * self.total).then_some(self.lead > 0.0)
    }
}

/// The point of `shell` that votes at the given attempt: two face centres and a
/// corner in turn, each from parts of the shell that are far apart in its order.
fn sample<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    shell: &[u32],
    attempt: usize,
) -> Point3r {
    // 0, 8, 4, 12, 2, ...: the bits of the count in reverse.
    let sixteenth = |count: usize| {
        (0..4).fold(0, |place, bit| place | (count >> bit & 1) << (3 - bit)) * shell.len() / 16
    };
    let (turn, is_corner) = (attempt / 3, attempt % 3 == 2);
    let count = if is_corner { turn } else { attempt - turn };
    let corners = faces[shell[sixteenth(count)] as usize]
        .vertices
        .map(|vertex| position(vertices, vertex));
    if is_corner {
        corners[turn % 3]
    } else {
        triangle_centroid(&corners[0], &corners[1], &corners[2])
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
    origin: Point3r,
) -> bool {
    let mut half_angles = 0.0;
    for &face in outer {
        let [a, b, c] = faces[face as usize].vertices.map(|vertex| {
            let direction = position(vertices, vertex) - origin;
            let length = direction.norm();
            // A corner at the origin takes no part of the view.
            if length > 0.0 {
                direction / length
            } else {
                Vector3r::zeros()
            }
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
