//! Triangulation of a loop by one pass of a vertical line from left to right.
//!
//! The method is that of S. Hertel and K. Mehlhorn, "Fast triangulation of
//! simple polygons", Fundamentals of Computation Theory, LNCS 158:207-218,
//! 1983. The line crosses the polygon in disjoint vertical *intervals*, each
//! between a lower and an upper edge. To the left of the line, what is still
//! uncut in an interval is bounded by its two edges and a *chain* of vertices
//! that runs from the start of one to the start of the other and bulges to the
//! right. A vertex the line reaches is joined to the chain and cuts off every
//! triangle it can at that end, which leaves the chain bulging again.
//!
//! Each vertex joins at most two chains and each triangle takes a vertex off
//! one, so that part is linear. Sorting the vertices and finding the interval a
//! new vertex falls in cost `O(n log n)`. Neither depends on the loop being
//! simple: for one that crosses itself the triangles are of no particular use,
//! but the work is bounded by the same count.

use std::cmp::Ordering;

use super::status::Status;
use crate::domain::core::scalar::Real;
use crate::domain::geometry::predicates::{orient_2d_arr, Orientation};

const NONE: usize = usize::MAX;

/// The ends of an interval and of its chain.
const LOWER: usize = 0;
const UPPER: usize = 1;

/// A vertical interval of the polygon's interior.
#[derive(Clone, Copy, Debug)]
struct Interval {
    /// The lower and upper edges. Edge `i` runs from vertex `i` to the next, so
    /// with the interior on its left a lower edge runs right, an upper one left.
    edges: [usize; 2],
    /// The chain links at the lower and at the upper edge.
    ends: [usize; 2],
    /// The link that joined last, which holds the chain's rightmost vertex.
    /// Nothing lies between it and the line, so any vertex the line reaches
    /// inside the interval can be joined to it.
    latest: usize,
}

/// One vertex of a chain.
#[derive(Clone, Copy, Debug)]
struct Link {
    vertex: usize,
    /// The neighbours toward the lower and toward the upper edge.
    toward: [usize; 2],
}

/// Buffers of the sweep, kept between loops.
#[derive(Debug, Default)]
pub(super) struct Sweep {
    /// Vertices from left to right, and the place of each in that order.
    order: Vec<usize>,
    rank: Vec<usize>,
    /// Vertices that share a place, each after its phase there.
    phases: Vec<(u8, usize)>,
    /// The interval each edge currently bounds.
    owner: Vec<usize>,
    intervals: Vec<Interval>,
    links: Vec<Link>,
    pub(super) status: Status,
}

impl Sweep {
    /// Cut the counter-clockwise loop `plane` into triangles.
    ///
    /// A simple polygon gives `plane.len() - 2` triangles, none of them
    /// clockwise. A corner is not cut off by itself while it is straight to
    /// within `straight`, the sine of the angle it turns by; cutting it off
    /// would make a triangle of no height. Such corners wait to be joined to a
    /// vertex across the polygon. With `straight == 0` only corners that are
    /// exactly straight wait, which never costs a simple polygon its covering.
    ///
    /// Any other loop gives some number of triangles of either orientation.
    pub(super) fn triangulate(
        &mut self,
        plane: &[[Real; 2]],
        straight: Real,
        triangles: &mut Vec<[usize; 3]>,
    ) {
        let count = plane.len();
        self.sort(plane);
        self.owner.clear();
        self.owner.resize(count, NONE);
        self.intervals.clear();
        self.links.clear();
        self.status.clear();

        let mut cut = Cut {
            plane,
            straight,
            triangles,
        };
        for place in 0..count {
            let vertex = self.order[place];
            // Edge `before` ends at `vertex`, and edge `vertex` leaves it.
            let before = if vertex == 0 { count - 1 } else { vertex - 1 };
            let after = if vertex + 1 == count { 0 } else { vertex + 1 };
            match (self.rank[before] < place, self.rank[after] < place) {
                (true, false) => self.advance(LOWER, before, vertex, vertex, &mut cut),
                (false, true) => self.advance(UPPER, vertex, before, vertex, &mut cut),
                (true, true) => {
                    let (above, below) = (self.owner[before], self.owner[vertex]);
                    if above == below {
                        self.close(above, vertex, &mut cut);
                    } else {
                        self.merge(below, above, vertex, &mut cut);
                    }
                }
                (false, false) => self.open(vertex, before, after, &mut cut),
            }
        }
    }

    /// Order the vertices from left to right, and upward where `x` is equal.
    ///
    /// Where a loop touches itself several vertices share a place. The edges
    /// that end there come first, so that the ones still open lead on and tell
    /// on which side of them a new one lies. Then comes the corner that has the
    /// interior on its left, of which a loop that does not cross itself has at
    /// most one, and last the corners that begin an interval in what it leaves.
    /// The index settles the rest: the order is strict, which keeps the
    /// bookkeeping consistent for every loop.
    fn sort(&mut self, plane: &[[Real; 2]]) {
        let count = plane.len();
        let compare = |a: usize, b: usize| {
            plane[a][0]
                .total_cmp(&plane[b][0])
                .then(plane[a][1].total_cmp(&plane[b][1]))
        };
        let phase = |vertex: usize| {
            let before = if vertex == 0 { count - 1 } else { vertex - 1 };
            let after = if vertex + 1 == count { 0 } else { vertex + 1 };
            if compare(before, vertex).is_lt() || compare(after, vertex).is_lt() {
                0
            } else if orient_2d_arr(plane[before], plane[vertex], plane[after])
                == Orientation::Positive
            {
                2
            } else {
                1
            }
        };
        self.order.clear();
        self.order.extend(0..count);
        self.order
            .sort_unstable_by(|&a, &b| compare(a, b).then(a.cmp(&b)));
        for shared in self
            .order
            .chunk_by_mut(|&a, &b| compare(a, b).is_eq())
            .filter(|shared| shared.len() > 1)
        {
            self.phases.clear();
            self.phases
                .extend(shared.iter().map(|&vertex| (phase(vertex), vertex)));
            self.phases.sort_unstable();
            for (vertex, (_, sorted)) in shared.iter_mut().zip(&self.phases) {
                *vertex = *sorted;
            }
        }
        self.rank.clear();
        self.rank.resize(plane.len(), 0);
        for (place, &vertex) in self.order.iter().enumerate() {
            self.rank[vertex] = place;
        }
    }

    /// `vertex` ends the `side` edge `old` of its interval and starts `new`.
    fn advance(&mut self, side: usize, old: usize, new: usize, vertex: usize, cut: &mut Cut) {
        let interval = self.owner[old];
        self.join(interval, side, vertex, cut);
        self.bound(interval, side, new);
    }

    fn bound(&mut self, interval: usize, side: usize, edge: usize) {
        self.intervals[interval].edges[side] = edge;
        self.owner[edge] = interval;
    }

    /// Both edges at `vertex` lead right: a new interval begins there, or the
    /// one around it is split in two.
    fn open(&mut self, vertex: usize, before: usize, after: usize, cut: &mut Cut) {
        let plane = cut.plane;
        let turn = orient_2d_arr(plane[before], plane[vertex], plane[after]);
        // At a convex corner the interior is between the edges, at a reflex
        // corner it is around them. Two edges that leave in one direction are
        // either, and then being inside an interval decides.
        let around = if turn == Orientation::Positive {
            None
        } else {
            let found = self.locate(plane, vertex, [before, after], true);
            found.filter(|(_, side)| turn == Orientation::Negative || side.is_eq())
        };

        if let Some((lower, _)) = around {
            // Join `vertex` to the latest vertex of the chain and divide the
            // chain there; both parts keep that vertex.
            let Interval {
                edges: [_, upper_edge],
                ends: [_, upper_end],
                latest,
            } = self.intervals[lower];
            let divided = self.links[latest];
            let copy = self.links.len();
            self.links.push(Link {
                vertex: divided.vertex,
                toward: [NONE, divided.toward[UPPER]],
            });
            self.links[latest].toward[UPPER] = NONE;
            if divided.toward[UPPER] != NONE {
                self.links[divided.toward[UPPER]].toward[LOWER] = copy;
            }
            self.intervals[lower].ends[UPPER] = latest;

            let upper = self.status.insert(Some((lower, Ordering::Greater)));
            debug_assert_eq!(upper, self.intervals.len());
            self.intervals.push(Interval {
                edges: [vertex, upper_edge],
                ends: [copy, if upper_end == latest { copy } else { upper_end }],
                latest: copy,
            });
            self.owner[upper_edge] = upper;
            self.owner[vertex] = upper;
            self.bound(lower, UPPER, before);
            self.join(lower, UPPER, vertex, cut);
            self.join(upper, LOWER, vertex, cut);
        } else {
            let beside = self.locate(plane, vertex, [before, after], false);
            let interval = self.status.insert(beside);
            debug_assert_eq!(interval, self.intervals.len());
            let link = self.links.len();
            self.links.push(Link {
                vertex,
                toward: [NONE; 2],
            });
            self.intervals.push(Interval {
                edges: [vertex, before],
                ends: [link; 2],
                latest: link,
            });
            self.owner[vertex] = interval;
            self.owner[before] = interval;
        }
    }

    /// Find the interval around `vertex`, or the neighbour it belongs beside.
    ///
    /// `ends` are the far ends of the two edges leaving `vertex`: `before`,
    /// then `after`. They decide where the loop touches itself and `vertex`
    /// lies on the edge of an interval. An edge running along another then
    /// counts as inside when it is `within`, a vertex that would split the
    /// interval, and as outside when it would begin one.
    fn locate(
        &mut self,
        plane: &[[Real; 2]],
        vertex: usize,
        ends: [usize; 2],
        within: bool,
    ) -> Option<(usize, Ordering)> {
        let [before, after] = ends;
        let (rank, intervals) = (&self.rank, &self.intervals);
        self.status.find(|interval| {
            // Where the edge from `vertex` to `end` leaves an interval's edge.
            let relative = |side: usize, end: usize| {
                let edge = intervals[interval].edges[side];
                let next = if edge + 1 == plane.len() { 0 } else { edge + 1 };
                let (left, right) = if rank[edge] < rank[next] {
                    (edge, next)
                } else {
                    (next, edge)
                };
                match orient_2d_arr(plane[left], plane[right], plane[vertex]) {
                    Orientation::Degenerate => orient_2d_arr(plane[left], plane[right], plane[end]),
                    sign => sign,
                }
            };
            // The new lower edge leads to `after`, the new upper to `before`,
            // for the interval begun as for the gap that splits one.
            match relative(UPPER, after) {
                Orientation::Positive => return Ordering::Greater,
                Orientation::Degenerate if !within => return Ordering::Greater,
                _ => {}
            }
            if !within || relative(LOWER, before) == Orientation::Negative {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        })
    }

    /// Both edges at `vertex` come from the left and bound one interval: cut up
    /// all that remains of it.
    fn close(&mut self, interval: usize, vertex: usize, cut: &mut Cut) {
        let mut link = self.links[self.intervals[interval].ends[LOWER]];
        while link.toward[UPPER] != NONE {
            let next = self.links[link.toward[UPPER]];
            cut.triangles.push([vertex, next.vertex, link.vertex]);
            link = next;
        }
        self.status.remove(interval);
    }

    /// Both edges at `vertex` come from the left and bound two intervals: the
    /// gap between them ends, and `below` takes over `above`.
    fn merge(&mut self, below: usize, above: usize, vertex: usize, cut: &mut Cut) {
        self.join(below, UPPER, vertex, cut);
        self.join(above, LOWER, vertex, cut);
        // Both chains now end in `vertex`. Keep one of the two links.
        let Interval { edges, ends, .. } = self.intervals[above];
        let kept = self.intervals[below].latest;
        let next = self.links[ends[LOWER]].toward[UPPER];
        self.links[kept].toward[UPPER] = next;
        self.links[next].toward[LOWER] = kept;
        self.intervals[below].ends[UPPER] = ends[UPPER];
        self.bound(below, UPPER, edges[UPPER]);
        self.status.remove(above);
    }

    /// Join `vertex` to the `side` end of a chain, first cutting off the
    /// triangles it completes there.
    fn join(&mut self, interval: usize, side: usize, vertex: usize, cut: &mut Cut) {
        let inward = 1 - side;
        let mut end = self.intervals[interval].ends[side];
        loop {
            let next = self.links[end].toward[inward];
            if next == NONE {
                break;
            }
            let (corner, far) = (self.links[end].vertex, self.links[next].vertex);
            let triangle = if side == LOWER {
                [far, corner, vertex]
            } else {
                [vertex, corner, far]
            };
            if !cut.is_sound(triangle) {
                break;
            }
            cut.triangles.push(triangle);
            end = next;
        }
        let link = self.links.len();
        let mut toward = [NONE; 2];
        toward[inward] = end;
        self.links.push(Link { vertex, toward });
        self.links[end].toward[side] = link;
        self.intervals[interval].ends[side] = link;
        self.intervals[interval].latest = link;
    }
}

/// What the sweep cuts, and into what.
struct Cut<'a> {
    plane: &'a [[Real; 2]],
    straight: Real,
    triangles: &'a mut Vec<[usize; 3]>,
}

impl Cut<'_> {
    fn is_sound(&self, triangle: [usize; 3]) -> bool {
        is_sound(triangle.map(|vertex| self.plane[vertex]), self.straight)
    }
}

/// Whether a triangle is counter-clockwise, and its widest corner is short of
/// straight by an angle whose sine is more than `straight`.
pub(super) fn is_sound(corners: [[Real; 2]; 3], straight: Real) -> bool {
    let [a, b, c] = corners;
    if orient_2d_arr(a, b, c) != Orientation::Positive {
        return false;
    }
    if straight == 0.0 {
        return true;
    }
    let sides = [[a, b], [b, c], [c, a]].map(|[from, to]| [to[0] - from[0], to[1] - from[1]]);
    let squares = sides.map(|[x, y]| x * x + y * y);
    let longest = squares[0].max(squares[1]).max(squares[2]);
    // The widest corner is between the two shorter sides, and twice the area
    // is their product times its sine.
    let doubled = sides[0][0] * sides[1][1] - sides[0][1] * sides[1][0];
    let shorter = squares[0] * (squares[1] / longest) * squares[2];
    doubled * doubled > straight * straight * shorter
}
