//! Triangulation of a polygonal face given as a loop of 3-D vertices.
//!
//! # Theorem — a covering is exact when no triangle is inverted
//!
//! Let `P` be the projection of a closed loop of `n` vertices, and let `T` be
//! triangles obtained by cutting the loop along diagonals. If no triangle of
//! `T` is clockwise in the projection, each point off the edges lies in exactly
//! as many triangles as `P` winds around it.
//!
//! **Proof sketch.** Each diagonal bounds two triangles in opposite directions,
//! so the oriented boundaries of `T` sum to the loop, and the winding number of
//! the loop around a point is the sum of those of the triangles. A
//! counter-clockwise triangle contributes one inside and zero outside, and one
//! without area contributes nothing. ∎
//!
//! A simple counter-clockwise polygon winds once around its interior and not at
//! all around its exterior, so `T` tiles it: no overlap, no hole, no triangle
//! across a notch. [`PolygonTriangulator`] therefore asks one question of a
//! candidate triangulation, whichever way it was found, and answers it with the
//! exact orientation predicate in linear time.
//!
//! # Why not the CSG hole filler or the Delaunay triangulation
//!
//! `application::csg::arrangement::stitch` also cuts loops into triangles, but
//! for repairing a mesh: it leaves out triangles that would be small or would
//! make an edge non-manifold, works on vertex ids already in a pool, and stops
//! at 512 vertices. A face read from a file must keep all of its triangles.
//! `application::delaunay` rejects loops that touch themselves, such as a
//! polygon joined to its hole by a bridge edge, and compares every pair of
//! edges to find that out, which is quadratic in a size the file chooses.

mod status;
mod sweep;

use self::sweep::{is_sound, Sweep};
use crate::domain::core::scalar::{Point3r, Real, Vector3r};
use crate::domain::geometry::predicates::{orient_2d_arr, Orientation};

/// The sine of the turn below which a corner counts as straight when choosing
/// between coverings. Coordinates stored in single precision, or as text with
/// six decimals, put a vertex about this far off the edge it was placed on.
/// It never decides whether a covering is correct.
const STRAIGHT: Real = 1e-5;

/// How many times the area it encloses a loop may cover, in the best
/// triangulation so far, and still be taken for a damaged simple polygon.
const FAR_FROM_SIMPLE: Real = 4.0;

/// Cuts polygon loops into triangles, reusing its buffers between loops.
#[derive(Debug, Default)]
pub(crate) struct PolygonTriangulator {
    /// The loop, projected so that it winds counter-clockwise.
    plane: Vec<[Real; 2]>,
    sweep: Sweep,
    triangles: Vec<[usize; 3]>,
    /// The best triangulation so far of a loop that has no exact one.
    best: Vec<[usize; 3]>,
}

impl PolygonTriangulator {
    /// Cut the loop `points` into `points.len() - 2` triangles of indices into
    /// it.
    ///
    /// The oriented boundary of the result is the loop, edge for edge, whatever
    /// the input. Beyond that:
    ///
    /// - **A simple polygon is covered exactly**, in the projection below. If
    ///   the fan from the first vertex does that without a needlessly flat
    ///   triangle, as for a convex polygon, it is the fan. A polygon that
    ///   touches itself without crossing, such as one joined to its hole by a
    ///   bridge edge, is covered exactly as well.
    /// - **Corners that are straight** give no triangle of zero area. A corner
    ///   that rounding has moved off the line by less than about `1e-5` of its
    ///   sides is treated the same where the polygon allows it. That is a
    ///   preference and not a promise: when only a covering with such a flat
    ///   triangle is found, it is returned, because the covering is exact.
    /// - **A loop that crosses itself** has no exact covering in general. The
    ///   result is the one that inverts the least area of a fixed few: the fan,
    ///   and sweeps from up to four directions. The vector area, and hence the
    ///   volume enclosed by a closed mesh, is that of the loop in any case. A
    ///   loop without area is fanned.
    ///
    /// Fewer than three points give no triangles.
    ///
    /// # Cost
    ///
    /// `O(n)` when the fan serves and `O(n log n)` otherwise, for every input:
    /// the bound does not depend on the loop being simple.
    ///
    /// # Projection
    ///
    /// The loop is flattened by dropping the coordinate its area vector is
    /// largest in. That copies the other two coordinates bit for bit, so the
    /// orientation tests are exact for the flattened polygon.
    pub(crate) fn triangulate(&mut self, points: &[Point3r]) -> &[[usize; 3]] {
        let count = points.len();
        if count > 3 && self.flatten(points) && !self.fan_is_sound() {
            // The first try holds out for triangles that all have area; the
            // second takes any exact covering.
            if !self.sweep_covers(STRAIGHT, Orientation::Positive)
                && !self.sweep_covers(0.0, Orientation::Degenerate)
            {
                self.invert_least(count);
            }
        } else {
            self.triangles.clear();
            self.triangles.extend(fan(count));
        }
        &self.triangles
    }

    /// Sweep the loop, and check by the module theorem that the result covers
    /// it exactly, with triangles that are counter-clockwise or `worst`.
    fn sweep_covers(&mut self, straight: Real, worst: Orientation) -> bool {
        self.triangles.clear();
        self.sweep
            .triangulate(&self.plane, straight, &mut self.triangles);
        self.triangles.len() == self.plane.len() - 2
            && self.triangles.iter().all(|&triangle| {
                let [a, b, c] = self.corners(triangle);
                let orientation = orient_2d_arr(a, b, c);
                orientation == Orientation::Positive || orientation == worst
            })
    }

    /// Triangulate a loop that crosses itself: of the fan and a sweep in each
    /// of the four axis directions, keep the one that inverts the least area.
    /// [`Self::triangles`] holds the sweep in the first direction.
    ///
    /// Where a loop only just crosses itself, because its coordinates were
    /// rounded for instance, a sweep can take the crossing for what was meant
    /// or for something else, depending on the direction it comes from. A loop
    /// that is nowhere near simple gains nothing from the other directions, and
    /// is left at the first.
    fn invert_least(&mut self, count: usize) {
        let enclosed = fan(count)
            .map(|triangle| self.doubled_area(triangle))
            .sum::<Real>()
            .abs();
        self.best.clear();
        self.best.extend(fan(count));
        let mut least = self.unsigned_area(&self.best);
        for direction in 0..4 {
            if direction > 0 {
                for point in &mut self.plane {
                    *point = [0.0 - point[1], point[0]];
                }
                self.triangles.clear();
                self.sweep
                    .triangulate(&self.plane, 0.0, &mut self.triangles);
            }
            let area = self.unsigned_area(&self.triangles);
            if self.triangles.len() == count - 2 && area < least {
                least = area;
                std::mem::swap(&mut self.best, &mut self.triangles);
            }
            if least > FAR_FROM_SIMPLE * enclosed {
                break;
            }
        }
        std::mem::swap(&mut self.best, &mut self.triangles);
    }

    /// Project `points` into [`Self::plane`], counter-clockwise. Returns
    /// `false` if the loop has no area to orient it by.
    fn flatten(&mut self, points: &[Point3r]) -> bool {
        let origin = points[0];
        let area = points[1..].windows(2).fold(Vector3r::zeros(), |sum, edge| {
            sum + (edge[0] - origin).cross(edge[1] - origin)
        });
        // The two kept axes, in the order that preserves orientation when the
        // dropped component of the area vector is positive.
        let (along, [mut u, mut v]) = if area.x.abs() >= area.y.abs().max(area.z.abs()) {
            (area.x, [1, 2])
        } else if area.y.abs() >= area.z.abs() {
            (area.y, [2, 0])
        } else {
            (area.z, [0, 1])
        };
        if along < 0.0 {
            std::mem::swap(&mut u, &mut v);
        }
        self.plane.clear();
        // Adding zero turns a negative zero into a positive one, so that equal
        // coordinates have equal bits and sort as equal.
        self.plane
            .extend(points.iter().map(|point| [point[u] + 0.0, point[v] + 0.0]));
        along.abs() > 0.0
    }

    fn corners(&self, triangle: [usize; 3]) -> [[Real; 2]; 3] {
        triangle.map(|vertex| self.plane[vertex])
    }

    fn fan_is_sound(&self) -> bool {
        fan(self.plane.len()).all(|triangle| is_sound(self.corners(triangle), STRAIGHT))
    }

    /// Twice the sum of the triangle areas. The signed sum is the same for all
    /// triangulations of a loop, so this grows with the area inverted.
    fn unsigned_area(&self, triangles: &[[usize; 3]]) -> Real {
        triangles
            .iter()
            .map(|&triangle| self.doubled_area(triangle).abs())
            .sum()
    }

    fn doubled_area(&self, triangle: [usize; 3]) -> Real {
        let [a, b, c] = self.corners(triangle);
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    }
}

/// The fan of a loop of `count` vertices from its first.
fn fan(count: usize) -> impl Iterator<Item = [usize; 3]> {
    (2..count).map(|third| [0, third - 1, third])
}

#[cfg(test)]
mod tests;
