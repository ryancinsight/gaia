//! What the rounding of the operands' coordinates can do to a plane.
//!
//! A corner that should be at `0.7` is stored as `0.7` by one operand and as
//! `0.4 + 0.3 = 0.7000000000000001` by the other, and a rotated face does not
//! hold its own four corners exactly. The predicates of
//! [`crate::domain::geometry::predicates`] give the exact sign for the stored
//! coordinates, which is then the sign of a rounding error.
//!
//! [`InputRounding`] is the distance that a stored corner may have from the one
//! that was meant. Its orientation test returns `Degenerate` when some
//! displacement of the four points by at most that distance makes them coplanar,
//! and the exact sign otherwise. This is an *ε-predicate* in the sense of
//! epsilon geometry (Guibas, Salesin and Stolfi 1989).
//!
//! Such a relation is not transitive, so stages that each evaluate it may still
//! disagree. The arrangement asks it once per pair of candidate faces, in
//! [`super::intersect::exact::intersect_rounded_triangles`], and hands the
//! answer on: faces found coplanar are resolved as one plane, whichever corner
//! is tested against whichever face later.
//!
//! ## Reference
//!
//! - Guibas, Salesin & Stolfi (1989), *Epsilon geometry: building robust
//!   algorithms from imprecise computations*, SoCG '89.

use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::aabb::Aabb;
use crate::domain::geometry::predicates::{evaluate, Orientation};
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Largest distance between a stored corner of an operand and the one meant.
///
/// Relative to the largest coordinate and not to the size of the operands,
/// because that is how floating-point numbers round: a part of 1 mm at a
/// distance of 1 m from the origin has corners rounded like those of a part of
/// 1 m. The bound therefore follows the unit of length, is the same after
/// scaling by a power of two, and grows with a translation as the rounding does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InputRounding(f64);

impl InputRounding {
    /// Roundings of a coordinate allowed for, in units of `f64::EPSILON`.
    ///
    /// `origin + width` with scaled operands takes three of half a unit, and a
    /// rigid motion eight per axis. 64 leaves room for a chain of such steps. The
    /// bound at coordinates of 1 m is 14 fm, a hundred-thousandth of an atom.
    const ROUNDINGS: f64 = 64.0;

    /// The coordinates are meant as they are stored.
    pub(crate) const NONE: Self = Self(0.0);

    /// Rounding of coordinates whose absolute values are at most `largest`.
    pub(crate) fn of_coordinates_up_to(largest: f64) -> Self {
        Self(Self::ROUNDINGS * f64::EPSILON * largest)
    }

    /// Rounding of the corners within `bounds`.
    pub(crate) fn within(bounds: &Aabb) -> Self {
        let largest = [bounds.min, bounds.max]
            .into_iter()
            .flat_map(|corner| [corner.x, corner.y, corner.z])
            .fold(0.0_f64, |largest, coordinate| largest.max(coordinate.abs()));
        Self::of_coordinates_up_to(largest)
    }

    /// Rounding of the corners that `meshes` use.
    pub(crate) fn of_faces(meshes: &[Vec<FaceData>], pool: &VertexPool) -> Self {
        let mut bounds = Aabb::empty();
        for face in meshes.iter().flatten() {
            for &vertex in &face.vertices {
                bounds.expand(pool.position(vertex));
            }
        }
        if bounds.min.x > bounds.max.x {
            return Self::NONE;
        }
        Self::within(&bounds)
    }

    /// The same distance in coordinates multiplied by `scale`.
    pub(crate) fn scaled(self, scale: f64) -> Self {
        Self(self.0 * scale)
    }

    /// `bounds`, grown so that it meets every box it would meet without rounding.
    ///
    /// Both boxes may be off by the bound, and the corners of one may have been
    /// welded onto those of the other, which moves them by twice the bound.
    pub(crate) fn grow(self, bounds: Aabb) -> Aabb {
        let slack = Vector3r::new(4.0 * self.0, 4.0 * self.0, 4.0 * self.0);
        Aabb {
            min: bounds.min - slack,
            max: bounds.max + slack,
        }
    }

    /// Whether the corners of a triangle span a plane.
    ///
    /// If its shortest altitude is within the rounding, they are on one line as
    /// far as anyone can tell, and lie in every plane through it.
    pub(crate) fn spans_plane(self, triangle: [&Point3r; 3]) -> bool {
        let [a, b, c] = triangle;
        let longest_sq = (b - a)
            .norm_squared()
            .max((c - a).norm_squared())
            .max((c - b).norm_squared());
        let area = (b - a).cross(c - a).norm();
        area >= 4.0 * self.0 * longest_sq.sqrt()
    }

    /// Side of the plane through `plane` that each corner of `triangle` is on.
    ///
    /// `Positive` is the side that the normal of `plane` points away from, as
    /// for [`crate::domain::geometry::predicates::orient_3d`].
    ///
    /// # Theorem — first-order sensitivity
    ///
    /// The determinant `D = −n·(q − a)`, with `n = (b − a) × (c − a)`, is linear
    /// in each of the four points, and its gradient with respect to one of them
    /// is the area vector of the opposite face of the tetrahedron `a b c q`.
    /// Displacements of at most `δ` therefore change `D` by at most `δ G` up to
    /// terms in `δ²`, where `G` is the sum of the lengths of the four area
    /// vectors, and for each `|D| ≤ δ G` there are displacements that make `D`
    /// zero. `D/|n|` is the distance of `q` from the plane, and `G/|n|` grows
    /// with the distance of `q` from the triangle: a small face says little about
    /// a point far away on its plane. ∎
    ///
    /// Each area vector is at most `R²` long, where `R` is the longest of the
    /// differences used, so `|D| > 4 δ R²` settles the sign without `G`. The
    /// rounding of `D` itself is below `16 ε R³`.
    pub(crate) fn sides(self, plane: [&Point3r; 3], triangle: [&Point3r; 3]) -> [Orientation; 3] {
        let [a, b, c] = plane;
        let (ab, ac) = (b - a, c - a);
        let normal = ab.cross(ac);
        let plane_reach_sq = ab.norm_squared().max(ac.norm_squared());
        triangle.map(|q| {
            let aq = q - a;
            let determinant = -normal.dot(aq);
            let reach_sq = plane_reach_sq.max(aq.norm_squared());
            let undecided = reach_sq * (8.0 * self.0 + 16.0 * f64::EPSILON * reach_sq.sqrt());
            if determinant.abs() > undecided {
                return Orientation::from_det(determinant);
            }
            let sensitivity = normal.norm()
                + ab.cross(aq).norm()
                + ac.cross(aq).norm()
                + (ac - ab).cross(aq - ab).norm();
            if determinant.abs() <= self.0 * sensitivity && self.0 > 0.0 {
                return Orientation::Degenerate;
            }
            let point = |p: &Point3r| [p.x, p.y, p.z];
            Orientation::from_det(evaluate::orient3d(point(a), point(b), point(c), point(q)))
        })
    }

    /// [`Self::sides`] in the plane: on which side of the line from `a` to `b`
    /// the point `q` lies, `Positive` for the left.
    ///
    /// The gradient of the determinant with respect to one of the three points
    /// is as long as the side opposite to it.
    pub(crate) fn orient_2d(self, a: [f64; 2], b: [f64; 2], q: [f64; 2]) -> Orientation {
        let ab = [b[0] - a[0], b[1] - a[1]];
        let aq = [q[0] - a[0], q[1] - a[1]];
        let determinant = ab[0] * aq[1] - ab[1] * aq[0];
        let sensitivity =
            ab[0].hypot(ab[1]) + aq[0].hypot(aq[1]) + (aq[0] - ab[0]).hypot(aq[1] - ab[1]);
        if self.0 > 0.0 && determinant.abs() <= self.0 * sensitivity {
            return Orientation::Degenerate;
        }
        Orientation::from_det(evaluate::orient2d(a, b, q))
    }

    /// Whether `q` lies in the triangle `corners`, which may wind either way, or
    /// on its boundary. A triangle without a plane of its own holds nothing.
    pub(crate) fn triangle_holds(self, corners: [[f64; 2]; 3], q: [f64; 2]) -> bool {
        let [a, b, c] = corners;
        if self.orient_2d(a, b, c).is_degenerate() {
            return false;
        }
        let sides = [(a, b), (b, c), (c, a)].map(|(from, to)| self.orient_2d(from, to, q));
        !(sides.contains(&Orientation::Positive) && sides.contains(&Orientation::Negative))
    }

    /// `bounds` as `[min_u, min_v, max_u, max_v]`, grown like [`Self::grow`].
    pub(crate) fn grow_2d(self, bounds: [f64; 4]) -> [f64; 4] {
        let slack = 4.0 * self.0;
        let [min_u, min_v, max_u, max_v] = bounds;
        [min_u - slack, min_v - slack, max_u + slack, max_v + slack]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::geometry::predicates::Orientation::{Degenerate, Negative, Positive};

    fn p(x: f64, y: f64, z: f64) -> Point3r {
        Point3r::new(x, y, z)
    }

    const TRIANGLE: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

    #[test]
    fn a_corner_off_a_plane_by_a_rounding_is_on_it() {
        // 0.4 + 0.3 is one unit in the last place above 0.7.
        let (stored, meant) = (0.4 + 0.30000000000000004, 0.7);
        assert_ne!(stored, meant);
        let (a, b, c) = (p(meant, 0.5, 0.4), p(meant, 0.9, 0.4), p(meant, 0.9, 0.9));
        let (q, above, below) = (
            p(stored, 0.7, 0.3),
            p(0.7 + 1e-12, 0.7, 0.3),
            p(0.6, 0.7, 0.3),
        );
        let rounding = InputRounding::of_coordinates_up_to(0.9);
        assert_eq!(
            InputRounding::NONE.sides([&a, &b, &c], [&q, &above, &below]),
            [Negative, Negative, Positive],
            "the signs of the stored coordinates"
        );
        assert_eq!(
            rounding.sides([&a, &b, &c], [&q, &above, &below]),
            [Degenerate, Negative, Positive]
        );
    }

    #[test]
    fn the_decision_follows_powers_of_two() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            f64::from(u32::try_from(seed >> 32).expect("32 bits")) / f64::from(u32::MAX)
        };
        for _ in 0..2000 {
            let plane = [0; 3].map(|_| p(unit(), unit(), 0.5));
            let near = [0; 3].map(|_| p(unit(), unit(), 0.5 + 4e-14 * (unit() - 0.5)));
            let sides = |factor: f64| {
                let [a, b, c] = plane.map(|q| p(q.x * factor, q.y * factor, q.z * factor));
                let [d, e, f] = near.map(|q| p(q.x * factor, q.y * factor, q.z * factor));
                InputRounding::of_coordinates_up_to(factor).sides([&a, &b, &c], [&d, &e, &f])
            };
            let here = sides(1.0);
            for exponent in [-40, -3, 1, 40] {
                assert_eq!(
                    sides(2.0_f64.powi(exponent)),
                    here,
                    "scaled by 2^{exponent}"
                );
            }
        }
    }

    #[test]
    fn a_small_face_says_little_about_a_point_far_away_on_its_plane() {
        // Corners 1e-6 apart, each off by up to 1e-14, tilt the plane by 1e-8.
        let (a, b, c) = (p(0.0, 0.0, 0.0), p(1e-6, 0.0, 0.0), p(0.0, 1e-6, 0.0));
        let rounding = InputRounding::of_coordinates_up_to(1.0);
        let side = |x: f64, z: f64| rounding.sides([&a, &b, &c], [&p(x, 0.0, z); 3])[0];
        assert_eq!(side(1.0, 1e-9), Degenerate);
        assert_eq!(side(1e-6, 1e-9), Negative);
        assert_eq!(side(1.0, 1e-6), Negative);
    }

    #[test]
    fn three_corners_on_one_line_span_no_plane() {
        let rounding = InputRounding::of_coordinates_up_to(1.0);
        let (a, b) = (p(0.0, 0.0, 0.0), p(1.0, 1.0, 1.0));
        assert!(!rounding.spans_plane([&a, &b, &p(0.3, 0.1 + 0.2, 0.3)]));
        assert!(rounding.spans_plane([&a, &b, &p(0.3, 0.3 + 1e-12, 0.3)]));
    }

    #[test]
    fn a_triangle_holds_its_inside_and_boundary() {
        for rounding in [
            InputRounding::NONE,
            InputRounding::of_coordinates_up_to(1.0),
        ] {
            assert!(rounding.triangle_holds(TRIANGLE, [0.25, 0.25]));
            assert!(rounding.triangle_holds(TRIANGLE, [0.5, 0.0]));
            assert!(!rounding.triangle_holds(TRIANGLE, [2.0, 2.0]));
            assert!(!rounding.triangle_holds(TRIANGLE, [0.5, -1e-12]));
        }
        assert!(!InputRounding::NONE.triangle_holds(TRIANGLE, [0.5, -1e-16]));
        assert!(InputRounding::of_coordinates_up_to(1.0).triangle_holds(TRIANGLE, [0.5, -1e-16]));
    }

    #[test]
    fn a_triangle_without_area_holds_nothing() {
        let (line, point) = ([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], [[0.0, 0.0]; 3]);
        for rounding in [
            InputRounding::NONE,
            InputRounding::of_coordinates_up_to(2.0),
        ] {
            assert!(!rounding.triangle_holds(line, [1.0, 0.0]));
            assert!(!rounding.triangle_holds(line, [1.0, 1.0]));
            assert!(!rounding.triangle_holds(point, [0.0, 0.0]));
        }
    }
}
