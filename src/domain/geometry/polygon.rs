//! Triangulation of a polygonal face given as a loop of 3-D vertices.
//!
//! # Theorem — a positive triangulation covers the polygon exactly
//!
//! Let `P` be the projection of a closed loop of `n` vertices, and let `T` be
//! `n - 2` triangles obtained by cutting the loop along diagonals. If every
//! triangle of `T` is counter-clockwise in the projection, each point off the
//! edges lies in exactly as many triangles as `P` winds around it.
//!
//! **Proof sketch.** Each diagonal bounds two triangles in opposite directions,
//! so the oriented boundaries of `T` sum to the loop, and the winding number of
//! the loop around a point is the sum of those of the triangles. A
//! counter-clockwise triangle contributes one inside and zero outside. ∎
//!
//! A simple counter-clockwise polygon winds once around its interior and not at
//! all around its exterior, so `T` tiles it: no overlap, no hole, no triangle
//! across a notch. [`PolygonTriangulator`] therefore asks one question of a
//! candidate triangulation — are all its triangles positive? — and answers it
//! with the exact orientation predicate.
//!
//! # Why not the CSG hole filler
//!
//! `application::csg::arrangement::stitch` also cuts loops into triangles, but
//! for repairing a mesh: it leaves out triangles that would be small or would
//! make an edge non-manifold, works on vertex ids already in a pool, and stops
//! at 512 vertices. A face read from a file must keep all of its triangles.

use crate::domain::core::scalar::{Point3r, Real, Vector3r};
use crate::domain::geometry::predicates::{orient_2d_arr, Orientation};

/// Marks a vertex that has been cut off the remaining loop.
const CLIPPED: usize = usize::MAX;

/// Cuts polygon loops into triangles, reusing its buffers between loops.
#[derive(Debug, Default)]
pub(crate) struct PolygonTriangulator {
    /// The loop, projected so that it winds counter-clockwise.
    plane: Vec<[Real; 2]>,
    previous: Vec<usize>,
    next: Vec<usize>,
    /// Vertices still to be tried as ears, in order.
    candidates: Vec<usize>,
    triangles: Vec<[usize; 3]>,
}

impl PolygonTriangulator {
    /// Cut the loop `points` into `points.len() - 2` triangles of indices into
    /// it.
    ///
    /// The oriented boundary of the result is the loop, edge for edge, whatever
    /// the input. Beyond that:
    ///
    /// - A polygon whose fan from the first vertex covers it exactly — every
    ///   convex one without collinear corners — is returned as that fan.
    /// - Any other simple polygon is cut by ear clipping, which covers it
    ///   exactly and gives no zero-area triangle for a corner that is merely
    ///   collinear with its neighbours.
    /// - A loop that has no exact covering (self-intersecting, or of zero area)
    ///   is fanned from where ear clipping stops. The vector area, and hence
    ///   the enclosed volume of a closed mesh, is still that of the loop.
    ///
    /// Fewer than three points give no triangles. The cost is `O(n)` for the
    /// fan and `O(n^2)` for ear clipping.
    ///
    /// # Projection
    ///
    /// The loop is flattened by dropping the coordinate its area vector is
    /// largest in. That copies the other two coordinates bit for bit, so the
    /// orientation tests are exact for the flattened polygon, and it needs no
    /// tolerance, so it treats a nanometre and a kilometre alike.
    pub(crate) fn triangulate(&mut self, points: &[Point3r]) -> &[[usize; 3]] {
        self.triangles.clear();
        let count = points.len();
        if count > 3 && self.flatten(points) && !self.fan_is_positive() {
            self.clip_ears(count);
        } else {
            self.triangles
                .extend((2..count).map(|third| [0, third - 1, third]));
        }
        &self.triangles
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
        self.plane
            .extend(points.iter().map(|point| [point[u], point[v]]));
        along.abs() > 0.0
    }

    fn is_positive(&self, a: usize, b: usize, c: usize) -> bool {
        orient_2d_arr(self.plane[a], self.plane[b], self.plane[c]) == Orientation::Positive
    }

    fn fan_is_positive(&self) -> bool {
        (2..self.plane.len()).all(|third| self.is_positive(0, third - 1, third))
    }

    /// Cut ears off the loop until three vertices or no ears are left, then
    /// fan the remainder.
    ///
    /// A simple polygon always has an ear (G. H. Meisters, "Polygons have
    /// ears", American Mathematical Monthly 82(6):648-651, 1975), and cutting
    /// one can only turn its two neighbours into ears, so a vertex is retried
    /// only after a neighbour was cut. That bounds the ear tests by `3 n` for
    /// any input.
    fn clip_ears(&mut self, count: usize) {
        self.next.clear();
        self.next.extend((1..count).chain([0]));
        self.previous.clear();
        self.previous
            .extend([count - 1].into_iter().chain(0..count - 1));
        // Every other vertex first: clipping neighbours one after another
        // would fan slivers around a single vertex.
        self.candidates.clear();
        self.candidates
            .extend((0..count).step_by(2).chain((1..count).step_by(2)));

        let mut remaining = count;
        let mut cursor = 0;
        while remaining > 3 && cursor < self.candidates.len() {
            let tip = self.candidates[cursor];
            cursor += 1;
            if self.next[tip] == CLIPPED || !self.is_ear(tip) {
                continue;
            }
            let (before, after) = (self.previous[tip], self.next[tip]);
            self.triangles.push([before, tip, after]);
            self.next[before] = after;
            self.previous[after] = before;
            self.next[tip] = CLIPPED;
            self.candidates.extend([before, after]);
            remaining -= 1;
        }

        let Some(apex) = self.next.iter().position(|&next| next != CLIPPED) else {
            return;
        };
        let mut second = self.next[apex];
        let mut third = self.next[second];
        while third != apex {
            self.triangles.push([apex, second, third]);
            second = third;
            third = self.next[third];
        }
    }

    /// Whether the corner at `tip` is a counter-clockwise triangle with no
    /// other vertex of the remaining loop in it or on its sides.
    ///
    /// A vertex at the same place as a corner does not count: a polygon joined
    /// to its hole by a bridge edge visits both ends of the bridge twice.
    fn is_ear(&self, tip: usize) -> bool {
        let (before, after) = (self.previous[tip], self.next[tip]);
        if !self.is_positive(before, tip, after) {
            return false;
        }
        let corners = [before, tip, after].map(|vertex| self.plane[vertex]);
        let bounds = [0, 1].map(|axis| {
            let [a, b, c] = corners.map(|corner| corner[axis]);
            (a.min(b).min(c), a.max(b).max(c))
        });
        let mut vertex = self.next[after];
        while vertex != before {
            let point = self.plane[vertex];
            let near = point[0] >= bounds[0].0
                && point[0] <= bounds[0].1
                && point[1] >= bounds[1].0
                && point[1] <= bounds[1].1;
            if near
                && !corners.contains(&point)
                && [(0, 1), (1, 2), (2, 0)].into_iter().all(|(from, to)| {
                    orient_2d_arr(corners[from], corners[to], point) != Orientation::Negative
                })
            {
                return false;
            }
            vertex = self.next[vertex];
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hashbrown::HashMap;
    use proptest::prelude::*;

    fn flat(points: &[[Real; 2]]) -> Vec<Point3r> {
        points
            .iter()
            .map(|&[x, y]| Point3r::new(x, y, 0.0))
            .collect()
    }

    /// Twice the shoelace area, computed on the loop rather than on triangles.
    fn shoelace(points: &[[Real; 2]]) -> Real {
        (0..points.len())
            .map(|i| {
                let ([x0, y0], [x1, y1]) = (points[i], points[(i + 1) % points.len()]);
                x0 * y1 - x1 * y0
            })
            .sum()
    }

    /// The count, and the oriented boundary: cancelling diagonals must leave
    /// exactly the loop's own edges. Holds for every input.
    fn assert_cuts_the_loop(count: usize, triangles: &[[usize; 3]]) {
        assert_eq!(triangles.len(), count - 2);
        let mut edges: HashMap<(usize, usize), i32> = HashMap::new();
        for [a, b, c] in triangles {
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let sign = if from < to { 1 } else { -1 };
                *edges.entry((*from.min(to), *from.max(to))).or_default() += sign;
            }
        }
        edges.retain(|_, net| *net != 0);
        assert_eq!(edges.len(), count);
        for from in 0..count {
            let to = (from + 1) % count;
            let sign = if from < to { 1 } else { -1 };
            assert_eq!(edges.get(&(from.min(to), from.max(to))), Some(&sign));
        }
    }

    /// The premise of the module theorem, for a counter-clockwise loop.
    fn assert_covers_exactly(points: &[[Real; 2]]) -> Vec<[usize; 3]> {
        let mut triangulator = PolygonTriangulator::default();
        let triangles = triangulator.triangulate(&flat(points)).to_vec();
        assert_cuts_the_loop(points.len(), &triangles);
        for &[a, b, c] in &triangles {
            assert_eq!(
                orient_2d_arr(points[a], points[b], points[c]),
                Orientation::Positive,
                "triangle {a} {b} {c} of {points:?}"
            );
        }
        triangles
    }

    #[test]
    fn convex_polygons_are_fanned_from_the_first_vertex() {
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        assert_eq!(assert_covers_exactly(&square), [[0, 1, 2], [0, 2, 3]]);
        let pentagon = [[0.0, 0.0], [2.0, 0.0], [3.0, 2.0], [1.0, 3.0], [-1.0, 2.0]];
        assert_eq!(
            assert_covers_exactly(&pentagon),
            [[0, 1, 2], [0, 2, 3], [0, 3, 4]]
        );
    }

    #[test]
    fn notched_polygons_are_covered_exactly() {
        // The reflex corner is each vertex in turn.
        let mut dart = [[-2.0, -1.0], [0.0, 0.0], [2.0, -1.0], [0.0, 3.0]];
        for _ in 0..dart.len() {
            dart.rotate_left(1);
            assert_covers_exactly(&dart);
        }
        // A comb: five teeth, so four notches between them.
        let mut comb = vec![[9.0, 0.0]];
        for tooth in (0..5).rev().map(|tooth| f64::from(tooth) * 2.0) {
            comb.extend([[tooth + 1.0, 5.0], [tooth, 5.0]]);
            if tooth > 0.0 {
                comb.extend([[tooth, 1.0], [tooth - 1.0, 1.0]]);
            }
        }
        comb.push([0.0, 0.0]);
        assert_covers_exactly(&comb);
    }

    /// Mid-edge vertices are how a conforming mesh meets a finer neighbour. A
    /// zero-area triangle there would be a face the file never described.
    #[test]
    fn collinear_corners_give_no_zero_area_triangle() {
        let square = [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [2.0, 2.0],
            [1.0, 2.0],
            [0.0, 2.0],
            [0.0, 1.0],
        ];
        assert_covers_exactly(&square);
        assert_covers_exactly(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 2.0]]);
    }

    /// A 6 by 6 square with a 2 by 2 hole, joined by a bridge walked twice.
    #[test]
    fn a_bridged_hole_is_left_open() {
        let keyhole = [
            [0.0, 0.0],
            [6.0, 0.0],
            [6.0, 6.0],
            [0.0, 6.0],
            [0.0, 0.0],
            [2.0, 2.0],
            [2.0, 4.0],
            [4.0, 4.0],
            [4.0, 2.0],
            [2.0, 2.0],
        ];
        let triangles = assert_covers_exactly(&keyhole);
        let area: Real = triangles
            .iter()
            .map(|triangle| shoelace(&triangle.map(|vertex| keyhole[vertex])))
            .sum();
        assert_eq!(area.to_bits(), (2.0_f64 * (36.0 - 4.0)).to_bits());
    }

    #[test]
    fn loops_without_an_exact_covering_keep_their_boundary() {
        let bowtie = [[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 1.0]];
        let segment = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        let point = [[1.0, 1.0]; 5];
        let repeated = [[0.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let mut triangulator = PolygonTriangulator::default();
        for points in [&bowtie[..], &segment, &point, &repeated] {
            let triangles = triangulator.triangulate(&flat(points));
            assert_cuts_the_loop(points.len(), triangles);
        }
    }

    #[test]
    fn short_loops_need_no_projection() {
        let mut triangulator = PolygonTriangulator::default();
        let line = flat(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]);
        assert_eq!(triangulator.triangulate(&line), [[0, 1, 2]]);
        assert!(triangulator.triangulate(&line[..2]).is_empty());
        assert!(triangulator.triangulate(&[]).is_empty());
    }

    proptest! {
        /// A polygon that is star-shaped about the origin is simple. Its
        /// triangles stay positive wherever the loop starts, in every
        /// coordinate plane, on a slope, reversed, and at nanometre size.
        #[test]
        fn star_shaped_polygons_are_covered_exactly(
            radii in prop::collection::vec(0.05_f64..1.0, 5..40),
            start in 0_usize..40,
            axis in 0_usize..3,
            slope in -0.7_f64..0.7,
            scale in prop::sample::select(vec![1.0, 2.0_f64.powi(-30), 2.0_f64.powi(20)]),
        ) {
            let count = radii.len();
            let mut outline: Vec<[Real; 2]> = radii
                .iter()
                .enumerate()
                .map(|(k, radius)| {
                    let turn = std::f64::consts::TAU * k as f64 / count as f64;
                    [scale * radius * turn.cos(), scale * radius * turn.sin()]
                })
                .collect();
            outline.rotate_left(start % count);
            assert_covers_exactly(&outline);

            // Lift into the plane `third = slope * u`, and reverse the winding.
            let mut lifted: Vec<Point3r> = outline
                .iter()
                .map(|&[u, v]| {
                    let mut point = [slope * u, u, v];
                    point.rotate_right(axis);
                    Point3r::new(point[0], point[1], point[2])
                })
                .collect();
            lifted.reverse();
            outline.reverse();
            let mut triangulator = PolygonTriangulator::default();
            let triangles = triangulator.triangulate(&lifted);
            assert_cuts_the_loop(count, triangles);
            for &[a, b, c] in triangles {
                prop_assert_eq!(
                    orient_2d_arr(outline[a], outline[b], outline[c]),
                    Orientation::Negative
                );
            }
        }
    }
}
