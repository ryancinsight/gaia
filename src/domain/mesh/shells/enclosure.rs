//! Which shells lie inside others.
//!
//! Provided two shells do not cross, one is inside the other if any point of it
//! is. A point is inside a closed shell if a ray from it crosses that shell an
//! odd number of times (Jordan–Brouwer); see [`super::rays`].
//!
//! # Pairs
//!
//! Of two shells only the one of smaller volume can be inside the other, and its
//! box has to fit into the box of the other, both along the coordinate axes and
//! along the axes of the outer shell; see [`super::outline`]. Shells that hold
//! the same one are inside each other. So outer shells are taken from small to
//! large, the first that holds a shell is its *parent*, and the shell is not
//! compared with any other: it is inside one more than its parent.
//!
//! # Contact
//!
//! Solids rest on each other, and the coordinates of the faces in contact are
//! rounded. There the surfaces cross by a few units in the last place, or by
//! whatever a file format rounds to, and a pin of many sides cuts into the wall
//! of a hole of few. A point in the contact lies on either side by chance. A
//! shell that is inside may be close to the other everywhere, but only on one
//! side. What tells is therefore how *deep* the points of a shell get on either
//! side of the other one:
//!
//! 1. The points in the middle of the sides of the shell are asked first. One of
//!    them decides if it is 1/8 of the width of its shell away from the other,
//!    unless another gets half as deep on the other side. The width is the
//!    second largest extent, the diameter of a rod or a disc. The wall of a
//!    round hole with `n` sides is `(1 − cos(π/n)) / 2` of the diameter thicker
//!    in the middle of a side, which is less than 1/8 from `n = 5` on.
//! 2. If they are all on one side, but none is that far, the shell may be the
//!    inside of a thin wall, or a body that is free only in some small place.
//!    Then up to [`CROWD`] points from all over the shell have to confirm it:
//!    none may get 1/64 as deep on the other side.
//! 3. Otherwise a [`SAMPLE`] of points from all over the shell is asked. One side
//!    wins under the conditions of step 1, or if points get 64 times as deep
//!    there as on the other and step 2 has not failed. That is a thin body or
//!    wall with coordinates from a file.
//! 4. Otherwise, or if no point is farther from the other shell than rounding of
//!    the coordinates explains (`8 EPSILON` times the largest one), the shells
//!    coincide and nothing is concluded.
//!
//! So a body in contact can only be taken for a nested one if the points miss
//! all of it that is clear of the other body. If that is a share `p` of its area,
//! the chance is about `(1 − p)^CROWD`, which is a tenth for `p = 2%`, or more for
//! a body of fewer faces.
//!
//! Coincident shells may be a solid and its copy, or the wall of a cavity and
//! the plug that fills it. Positions cannot tell these apart, but in the second
//! case one faces the other way. A shell therefore keeps the winding it has if
//! its nesting speaks against it and a coincident one faces the other way.
//!
//! # Holes
//!
//! A shell with a hole or crack has no inside in the sense above, but it still
//! encloses what it surrounds. The winding number of the shell about a point is
//! the share of the directions that it covers. If the mean over the points of
//! another shell, each with its distance up to that in step 1 as its weight, is
//! above [`GWN_INSIDE_THRESHOLD`], where Booleans call a point inside without
//! further evidence, that shell is inside (Jacobson et al., "Robust Inside-
//! Outside Segmentation using Generalized Winding Numbers", ACM Transactions on
//! Graphics 32(4):33, 2013). That tells the wall of a cavity behind a cracked
//! skin from a body near the rim of a bowl.
//!
//! # Work
//!
//! A pair of shells costs at most `12 + CROWD + SAMPLE` points, each compared at
//! most twice with every face of the outer shell. Usually it is one point and
//! few faces. Pairs that need no comparison cost a look at their boxes, and only
//! those with one box in the other cost anything.

use super::outline::Outline;
use super::rays::{winding_without, Probe, Surface, Triangle};
use super::{Shape, Shells};
use crate::domain::core::constants::GWN_INSIDE_THRESHOLD;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::aabb::Aabb;
use crate::domain::topology::PackedRows;
use crate::infrastructure::spatial::bvh::with_bvh;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use eunomia::NumericElement;

/// Points from all over a shell that are asked if it touches another.
const SAMPLE: usize = 32;

/// Points that are asked if it is close to another everywhere, but no more than
/// one for every face.
const CROWD: usize = 128;

/// Pairs of shells that are looked for before they are compared. This bounds the
/// memory if the boxes of very many shells are nested.
const PAIRS_AT_ONCE: usize = 1 << 20;

/// Width of a shell over the distance at which one point of it decides.
const WIDTH_PER_VOTE: f64 = 8.0;

/// How far a box may reach out of the one around it, as a share of the
/// thickness of the shell in it, for the wall of a cavity that touches the skin.
const THICKNESS_PER_SLACK: f64 = 16.0;

/// How much deeper the points of a shell have to get on one side, if they get
/// as deep as decides for one point, and if not.
const DEPTH_RATIOS: [f64; 2] = [2.0, 64.0];

/// Shells that fit into the box of another before it pays off to look closer at
/// the outer one.
const MANY: usize = 4;

/// Fewer faces than this are no skin around anything. Triangle soup has many
/// such shells, and need not be searched for what they enclose.
const FEWEST_ENCLOSING: usize = 3;

/// Tells for every shell whether its faces point into the region it bounds:
/// because an odd number of other shells enclose it, or because it coincides
/// with one that takes the other side.
///
/// Also returns how many times a point was compared with a face.
pub(super) fn cavity_walls<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    shells: &Shells,
    shapes: &[Shape],
) -> (Vec<bool>, usize) {
    // Shells without a place in space enclose nothing.
    let mut order: Vec<u32> = (0_u32..)
        .zip(shapes)
        .filter(|(_, shape)| shape.size.is_finite())
        .map(|(shell, _)| shell)
        .collect();
    order.sort_by(|&a, &b| f64::total_cmp(&shapes[a as usize].edge, &shapes[b as usize].edge));
    let count = order.len();
    let mut search = Search {
        vertices,
        faces,
        shells,
        shapes,
        order,
        parents: vec![None; count],
        coincident: Vec::new(),
        compared: 0,
    };
    let mut first = 0;
    while first < count {
        let fitting = search.fitting(&mut first);
        search.compare(&fitting);
    }

    let mut walls = vec![false; shapes.len()];
    for (&shell, is_wall) in search.order.iter().zip(search.walls()) {
        walls[shell as usize] = is_wall;
    }
    (walls, search.compared)
}

/// The search for the parent of every shell. Shells are given by their rank in
/// the order of their volumes.
struct Search<'a, T: Scalar> {
    vertices: &'a VertexPool<T>,
    faces: &'a [FaceData],
    shells: &'a Shells,
    shapes: &'a [Shape],
    /// The shells from small to large.
    order: Vec<u32>,
    /// The smallest shell around each one, as far as found.
    parents: Vec<Option<usize>>,
    /// Pairs of a shell and a larger one at the same place.
    coincident: Vec<(usize, usize)>,
    /// How many times a point was compared with a face.
    compared: usize,
}

impl<'a, T: Scalar> Search<'a, T> {
    fn shape(&self, rank: usize) -> &'a Shape {
        &self.shapes[self.order[rank] as usize]
    }

    fn surface(&self, rank: usize) -> Surface<'a, T> {
        Surface {
            vertices: self.vertices,
            faces: self.faces,
            agrees: &self.shells.agrees,
            members: self.shells.faces.get(self.order[rank] as usize),
        }
    }

    /// The distance that rounding of the coordinates explains.
    fn noise(&self, rank: usize) -> f64 {
        8.0 * <T as NumericElement>::to_f64(T::EPSILON) * self.shape(rank).farthest()
    }

    /// How far a shell may reach out of the box of one that it is inside of.
    fn slack(&self, rank: usize) -> f64 {
        self.noise(rank)
            .max(self.shape(rank).thickness / THICKNESS_PER_SLACK)
    }

    /// For every shell, the smaller ones that may be inside it by their boxes.
    ///
    /// Covers the shells from `first` on, up to about [`PAIRS_AT_ONCE`] pairs,
    /// and moves `first` past them.
    fn fitting(&self, first: &mut usize) -> PackedRows<usize> {
        let boxes: Vec<Aabb<f64>> = (0..self.order.len())
            .map(|rank| self.shape(rank).bounds)
            .collect();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        with_bvh(&boxes, |tree, token| {
            while *first < boxes.len() && pairs.len() < PAIRS_AT_ONCE {
                let inner = *first;
                let slack = self.slack(inner);
                tree.visit(
                    &token,
                    &mut pairs,
                    |_, around| fits(&boxes[inner], around, slack),
                    |pairs, outer| {
                        if outer > inner && self.surface(outer).members.len() >= FEWEST_ENCLOSING {
                            pairs.push((outer, inner));
                        }
                    },
                );
                *first += 1;
            }
        });
        let mut counts = vec![0; boxes.len()];
        for &(outer, _) in &pairs {
            counts[outer] += 1;
        }
        let (mut fitting, mut cursors) = PackedRows::from_counts(counts);
        for (outer, inner) in pairs {
            fitting.write(&mut cursors, outer, inner);
        }
        fitting
    }

    /// Finds the parents of shells among those that they fit into.
    fn compare(&mut self, fitting: &PackedRows<usize>) {
        let mut speakers: Vec<Option<Speaker<'_, T>>> = Vec::new();
        speakers.resize_with(self.order.len(), || None);
        let mut ballots: Vec<Ballot> = Vec::new();
        for (outer, fitting) in fitting.iter().enumerate() {
            let is_open = |inner: &&usize| self.parents[**inner].is_none();
            if !fitting.iter().any(|inner| is_open(&inner)) {
                continue;
            }
            let surface = self.surface(outer);
            let outline = (fitting.len() >= MANY).then(|| Outline::of(&surface, self.shape(outer)));
            ballots.clear();
            for &inner in fitting.iter().filter(is_open) {
                let speaker = speakers[inner]
                    .get_or_insert_with(|| Speaker::of(self.surface(inner), self.shape(inner)));
                let slack = self.slack(inner);
                let mut points = speaker.landmarks.iter();
                if outline
                    .as_ref()
                    .is_none_or(|outline| points.all(|&point| outline.holds(point, slack)))
                {
                    let noise = self.noise(inner).max(self.noise(outer));
                    ballots.push(Ballot::new(inner, speaker, noise));
                }
            }
            if ballots.is_empty() {
                continue;
            }
            self.compared += if self.shells.closed[self.order[outer] as usize] {
                poll(&surface, &mut ballots, &speakers)
            } else {
                poll_open(&surface, &mut ballots, &speakers)
            };
            for ballot in &ballots {
                match ballot.is_inside {
                    Some(true) => {
                        self.parents[ballot.shell] = Some(outer);
                        speakers[ballot.shell] = None;
                    }
                    Some(false) => {}
                    None => self.coincident.push((ballot.shell, outer)),
                }
            }
        }
    }

    /// Whether each shell is the wall of a cavity.
    fn walls(&self) -> Vec<bool> {
        // Decided from the windings as they are, so the order does not matter.
        let outward = |rank: usize| self.shape(rank).points_out;
        let opposite: Vec<(usize, usize)> = self
            .coincident
            .iter()
            .copied()
            .filter(|&(shell, other)| outward(shell) != outward(other))
            .collect();
        // What is inside a plug is also inside the cavity that the plug fills.
        let mut fills_another = vec![false; self.order.len()];
        for &(shell, _) in &opposite {
            fills_another[shell] ^= true;
        }
        let mut walls = vec![false; self.order.len()];
        for (shell, parent) in self.parents.iter().enumerate().rev() {
            if let &Some(parent) = parent {
                walls[shell] = walls[parent] == fills_another[parent];
            }
        }
        let kept: Vec<usize> = opposite
            .iter()
            .flat_map(|&(shell, other)| [shell, other])
            .filter(|&shell| outward(shell) == walls[shell])
            .collect();
        for shell in kept {
            walls[shell] = !outward(shell);
        }
        walls
    }
}

/// Whether a box is within another or reaches out of it by no more than `slack`.
fn fits(inner: &Aabb<f64>, around: &Aabb<f64>, slack: f64) -> bool {
    let slack = Vector3r::new(slack, slack, slack);
    Aabb::new(around.min - slack, around.max + slack).contains_aabb(inner)
}

/// A shell that is asked about others.
struct Speaker<'a, T: Scalar> {
    surface: Surface<'a, T>,
    outline: Outline,
    /// Points in the middle of its sides.
    landmarks: Vec<Point3r>,
    area: f64,
}

impl<'a, T: Scalar> Speaker<'a, T> {
    fn of(surface: Surface<'a, T>, shape: &Shape) -> Self {
        let outline = Outline::of(&surface, shape);
        let (landmarks, area) = outline.landmarks(&surface);
        Self {
            surface,
            outline,
            landmarks,
            area,
        }
    }

    fn scatter(&self, count: usize) -> impl Iterator<Item = Point3r> {
        self.outline.scatter(self.surface, self.area, count)
    }
}

/// The points that are asked about a pair of shells, one kind after the other
/// until they decide.
#[derive(Clone, Copy)]
enum Step {
    /// One side of the shell.
    First,
    /// The other sides.
    Sides,
    /// Very many points, if so far all are close to the other shell on one side.
    Crowd,
    /// Many points.
    Sample,
}

/// What is known about whether one shell is inside another.
struct Ballot {
    /// Rank of the inner shell.
    shell: usize,
    /// How far a point has to be from the outer shell to decide on its own.
    vote: f64,
    /// How far it has to be to count at all.
    noise: f64,
    /// The greatest distance of a point inside and of one outside.
    depth: f64,
    height: f64,
    /// Whether it looked like a thin wall and was not one.
    is_contested: bool,
    is_inside: Option<bool>,
}

impl Ballot {
    fn new<T: Scalar>(shell: usize, speaker: &Speaker<'_, T>, noise: f64) -> Self {
        Self {
            shell,
            vote: (speaker.outline.width() / WIDTH_PER_VOTE).max(2.0 * noise),
            noise,
            depth: 0.0,
            height: 0.0,
            is_contested: false,
            is_inside: None,
        }
    }

    fn cast(&mut self, probe: &Probe) {
        let side = if probe.crosses_odd() {
            &mut self.depth
        } else {
            &mut self.height
        };
        *side = side.max(probe.clearance);
    }

    /// Whether some point decides alone, unless another one contradicts it.
    fn is_clear(&self) -> bool {
        self.depth.max(self.height) >= self.vote
    }

    /// Whether all points are on one side, but not far enough to be sure that
    /// this is not for being in contact.
    fn is_shallow(&self) -> bool {
        !self.is_clear()
            && self.depth.min(self.height) <= 0.0
            && self.depth.max(self.height) > self.noise
    }

    /// What all points say that were asked so far.
    fn verdict(&self) -> Option<bool> {
        let (most, least) = if self.depth > self.height {
            (self.depth, self.height)
        } else {
            (self.height, self.depth)
        };
        let ratio = DEPTH_RATIOS[usize::from(!self.is_clear())];
        let is_certain = most > self.noise && most > ratio * least;
        (is_certain && (self.is_clear() || !self.is_contested)).then_some(self.depth > self.height)
    }
}

/// Finds out about all `ballots` whether they are inside the closed shell
/// `outer`. Returns how many times a point was compared with a face.
fn poll<T: Scalar>(
    outer: &Surface<'_, T>,
    ballots: &mut [Ballot],
    speakers: &[Option<Speaker<'_, T>>],
) -> usize {
    let mut compared = 0;
    let mut probes: Vec<Probe> = Vec::new();
    for step in [Step::First, Step::Sides, Step::Crowd, Step::Sample] {
        probes.clear();
        for (subject, ballot) in (0_u32..).zip(&*ballots) {
            let Some(speaker) = &speakers[ballot.shell] else {
                continue;
            };
            if ballot.is_inside.is_some() {
                continue;
            }
            let mut ask = |points: &mut dyn Iterator<Item = Point3r>, reach: f64| {
                probes.extend(points.map(|point| Probe::new(point, 0, subject, reach)));
            };
            let mut landmarks = speaker.landmarks.iter().copied();
            match step {
                // It is enough to know that the point is as far as decides.
                Step::First => ask(&mut landmarks.take(1), ballot.vote),
                // To compare depths, those that are greater have to be known.
                Step::Sides => ask(&mut landmarks.by_ref().skip(1), 4.0 * ballot.vote),
                Step::Crowd if ballot.is_shallow() => {
                    let count = CROWD.min(speaker.surface.members.len());
                    // Here it is a point on the other side that counts.
                    let reach = ballot.depth.max(ballot.height);
                    ask(&mut speaker.scatter(count), reach);
                }
                Step::Crowd => {}
                Step::Sample => ask(&mut speaker.scatter(SAMPLE), 4.0 * ballot.vote),
            }
        }
        if probes.is_empty() {
            continue;
        }
        compared += outer.cast(0, &mut probes);
        let shallow: Vec<bool> = ballots.iter().map(Ballot::is_shallow).collect();
        for probe in &probes {
            ballots[probe.subject as usize].cast(probe);
        }
        for (ballot, was_shallow) in ballots.iter_mut().zip(shallow) {
            let is_enough = match step {
                Step::First | Step::Sides => ballot.is_clear(),
                Step::Crowd => was_shallow,
                Step::Sample => true,
            };
            if ballot.is_inside.is_none() && is_enough {
                ballot.is_inside = ballot.verdict();
                ballot.is_contested = ballot.is_inside.is_none();
            }
        }
    }
    compared
}

/// Finds out about all `ballots` whether they are inside the open shell `outer`,
/// by the share of the directions that it covers as seen from their points.
fn poll_open<T: Scalar>(
    outer: &Surface<'_, T>,
    ballots: &mut [Ballot],
    speakers: &[Option<Speaker<'_, T>>],
) -> usize {
    let mut probes: Vec<Probe> = Vec::with_capacity(SAMPLE * ballots.len());
    for (subject, ballot) in (0_u32..).zip(&*ballots) {
        let points = speakers[ballot.shell]
            .iter()
            .flat_map(|speaker| speaker.scatter(SAMPLE));
        probes.extend(points.map(|point| Probe::new(point, 0, subject, ballot.vote)));
    }
    let compared = outer.cast(0, &mut probes);
    let cap = cap(outer);
    let mut sums = vec![(0.0_f64, 0.0_f64); ballots.len()];
    for probe in &probes {
        let (winding, weight) = &mut sums[probe.subject as usize];
        *winding += probe.clearance * winding_without(&cap, probe);
        *weight += probe.clearance;
    }
    for (ballot, (winding, weight)) in ballots.iter_mut().zip(sums) {
        if weight > ballot.noise {
            ballot.is_inside = Some(winding.abs() > GWN_INSIDE_THRESHOLD * weight);
        }
    }
    compared
}

/// Triangles that close an open surface: a cone over its boundary, with the tip
/// on the boundary itself, in the frame of rays along the first axis.
fn cap<T: Scalar>(surface: &Surface<'_, T>) -> Vec<Triangle> {
    // An edge is on the boundary as many times as more faces run along it one
    // way than the other.
    let mut edges: Vec<_> = surface
        .members
        .iter()
        .flat_map(|&face| {
            let agrees = surface.agrees[face as usize];
            surface.faces[face as usize]
                .edges_directed()
                .map(|(from, to)| (from.min(to), from.max(to), (from < to) == agrees))
        })
        .collect();
    edges.sort_unstable();
    let mut boundary = Vec::new();
    for edge in edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let (low, high, _) = edge[0];
        let upward = edge.iter().filter(|(_, _, is_upward)| *is_upward).count();
        let downward = edge.len() - upward;
        // The cap runs along the edge against the surface.
        let (from, to) = if upward > downward {
            (high, low)
        } else {
            (low, high)
        };
        boundary.extend(std::iter::repeat_n((from, to), upward.abs_diff(downward)));
    }
    let Some(&(tip, _)) = boundary.first() else {
        return Vec::new();
    };
    boundary
        .into_iter()
        .filter(|&(from, to)| from != tip && to != tip)
        .map(|(from, to)| {
            [tip, from, to].map(|vertex| {
                let corner = super::position(surface.vertices, vertex);
                [corner.x, corner.y, corner.z]
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
