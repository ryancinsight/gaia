//! Booleans of flat operands, against areas from exact rational arithmetic.
//!
//! The polygons have integer corners. The area of what two of them have in common is
//! a sum of trapezoids between the `x` of all corners and crossings, which are
//! fractions of small integers.

use std::cmp::Ordering;

use gaia::application::csg::{csg_boolean, csg_boolean_nary, BooleanOp};
use gaia::domain::core::error::MeshError;
use gaia::domain::mesh::MeshBuilder;
use gaia::IndexedMesh;

const OPS: [BooleanOp; 3] = [
    BooleanOp::Union,
    BooleanOp::Intersection,
    BooleanOp::Difference,
];

/// A simple polygon, counterclockwise, and a triangulation of it.
#[derive(Clone, Debug)]
struct Polygon {
    corners: Vec<[i32; 2]>,
    triangles: Vec<[[i32; 2]; 3]>,
}

impl Polygon {
    fn rectangle([left, bottom]: [i32; 2], [right, top]: [i32; 2]) -> Self {
        let corners = vec![[left, bottom], [right, bottom], [right, top], [left, top]];
        let triangles = vec![
            [corners[0], corners[1], corners[2]],
            [corners[0], corners[2], corners[3]],
        ];
        Self { corners, triangles }
    }

    /// Triangles between a centre and corners at increasing angles around it.
    fn star(centre: [i32; 2], corners: Vec<[i32; 2]>) -> Self {
        let next = corners.iter().cycle().skip(1);
        let triangles = corners
            .iter()
            .zip(next)
            .map(|(&from, &to)| [centre, from, to])
            .collect();
        Self { corners, triangles }
    }

    fn mesh(&self, scale: f64) -> IndexedMesh {
        let mut mesh = MeshBuilder::<f64>::with_cell_size(1e-9);
        for triangle in &self.triangles {
            let [a, b, c] = triangle
                .map(|[x, y]| mesh.vertex_xyz(f64::from(x) * scale, f64::from(y) * scale, 0.0));
            mesh.triangle(a, b, c);
        }
        mesh.build()
    }

    fn sides(&self) -> impl Iterator<Item = [[i128; 2]; 2]> + '_ {
        let next = self.corners.iter().cycle().skip(1);
        let side = self.corners.iter().zip(next);
        side.map(|(&from, &to)| [from.map(i128::from), to.map(i128::from)])
    }

    /// The shoelace formula.
    fn area(&self) -> f64 {
        let doubled: i128 = self
            .sides()
            .map(|[[x0, y0], [x1, y1]]| x0 * y1 - x1 * y0)
            .sum();
        Fraction::new(doubled, 2).value()
    }

    /// Where the line at `x`, which goes through no corner, is in the polygon.
    fn section(&self, x: Fraction) -> Vec<[Fraction; 2]> {
        let mut ends: Vec<Fraction> = self
            .sides()
            .filter(|[from, to]| {
                let (low, high) = (from[0].min(to[0]), from[0].max(to[0]));
                x.is_above(low) && !x.is_above(high)
            })
            .map(|[[x0, y0], [x1, y1]]| {
                // y0 + (x - x0) (y1 - y0) / (x1 - x0)
                Fraction::new(
                    y0 * (x1 - x0) * x.over + (x.top - x0 * x.over) * (y1 - y0),
                    (x1 - x0) * x.over,
                )
            })
            .collect();
        ends.sort_by(Fraction::order);
        ends.chunks(2).map(|pair| [pair[0], pair[1]]).collect()
    }

    fn area_in_common(&self, other: &Self) -> f64 {
        let mut stops: Vec<Fraction> = self
            .corners
            .iter()
            .chain(&other.corners)
            .map(|corner| Fraction::new(i128::from(corner[0]), 1))
            .collect();
        for [p, q] in self.sides() {
            for [r, s] in other.sides() {
                let (along, across) = ([q[0] - p[0], q[1] - p[1]], [s[0] - r[0], s[1] - r[1]]);
                let turn = along[0] * across[1] - along[1] * across[0];
                if turn != 0 {
                    // p + t along, which matters only where it is on both sides.
                    let t = (r[0] - p[0]) * across[1] - (r[1] - p[1]) * across[0];
                    stops.push(Fraction::new(p[0] * turn + t * along[0], turn));
                }
            }
        }
        stops.sort_by(Fraction::order);

        let mut area = 0.0;
        for ends in stops.windows(2) {
            let width = ends[1].minus(ends[0]);
            if width.top == 0 {
                continue;
            }
            let middle = Fraction::new(
                ends[0].top * ends[1].over + ends[1].top * ends[0].over,
                2 * ends[0].over * ends[1].over,
            );
            for [low, high] in self.section(middle) {
                for [other_low, other_high] in other.section(middle) {
                    let low = std::cmp::max_by(low, other_low, Fraction::order);
                    let high = std::cmp::min_by(high, other_high, Fraction::order);
                    area += width.value() * high.minus(low).value().max(0.0);
                }
            }
        }
        area
    }
}

/// `top / over` with `over > 0`, in lowest terms.
#[derive(Clone, Copy, Debug)]
struct Fraction {
    top: i128,
    over: i128,
}

impl Fraction {
    fn new(top: i128, over: i128) -> Self {
        let (mut a, mut b) = (top.abs(), over.abs());
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let common = a * over.signum();
        Self {
            top: top / common,
            over: over / common,
        }
    }

    fn order(&self, other: &Self) -> Ordering {
        (self.top * other.over).cmp(&(other.top * self.over))
    }

    fn is_above(self, whole: i128) -> bool {
        self.top > whole * self.over
    }

    fn minus(self, other: Self) -> Self {
        Self::new(
            self.top * other.over - other.top * self.over,
            self.over * other.over,
        )
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "both terms are far below 2^53, where conversion is exact"
    )]
    fn value(self) -> f64 {
        assert!(self.top.abs().max(self.over) < 1 << 53);
        self.top as f64 / self.over as f64
    }
}

/// Xorshift, so that the polygons are the same everywhere.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: u8) -> i32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        i32::try_from(self.0 % u64::from(bound)).expect("below 256")
    }

    fn polygon(&mut self) -> Polygon {
        let [x, y] = [0; 2].map(|_| self.below(9));
        if self.below(2) == 0 {
            let [width, height] = [0; 2].map(|_| 1 + self.below(8));
            return Polygon::rectangle([x, y], [x + width, y + height]);
        }
        // The first of each four are at right angles and always there, so that the
        // star has its centre inside.
        let corners = [
            [1, 0],
            [2, 1],
            [1, 1],
            [1, 2],
            [0, 1],
            [-1, 2],
            [-1, 1],
            [-2, 1],
            [-1, 0],
            [-2, -1],
            [-1, -1],
            [-1, -2],
            [0, -1],
            [1, -2],
            [1, -1],
            [2, -1],
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(index, [across, up])| {
            let (used, length) = (self.below(2) == 0, 1 + self.below(3));
            (used || index % 4 == 0).then_some([x + length * across, y + length * up])
        })
        .collect();
        Polygon::star([x, y], corners)
    }
}

fn check(a: &Polygon, b: &Polygon, scale: f64) {
    let common = a.area_in_common(b);
    let expected = [a.area() + b.area() - common, common, a.area() - common];
    let meshes = [a.mesh(scale), b.mesh(scale)];
    for (op, expected) in OPS.into_iter().zip(expected) {
        let result = csg_boolean(op, &meshes[0], &meshes[1]);
        if expected < 1e-12 {
            assert!(
                matches!(result, Err(MeshError::EmptyBooleanResult { .. })),
                "{op:?} of {a:?} and {b:?} at {scale} should be empty"
            );
            continue;
        }
        let area = result.expect("a sheet").surface_area() / scale.powi(2);
        assert!(
            (area - expected).abs() < 1e-9 * expected,
            "{op:?} of {a:?} and {b:?} at {scale}: {area}, not {expected}"
        );
    }
}

fn assert_near(area: f64, expected: f64) {
    assert!((area - expected).abs() < 1e-12, "{area}, not {expected}");
}

/// The reference itself, on areas that can be read off.
#[test]
fn trapezoids_add_up_to_known_areas() {
    let square = Polygon::rectangle([0, 0], [2, 2]);
    // |x - 2| + |y - 2| <= 2: a quarter of it is half of the square.
    let diamond = Polygon::star([2, 2], vec![[4, 2], [2, 4], [0, 2], [2, 0]]);
    assert_near(diamond.area(), 8.0);
    assert_near(square.area_in_common(&diamond), 2.0);
    assert_near(diamond.area_in_common(&square), 2.0);
    assert_near(diamond.area_in_common(&diamond), 8.0);
    let apart = Polygon::rectangle([5, 0], [6, 2]);
    assert_near(diamond.area_in_common(&apart), 0.0);
}

/// An L without a strip across both of its arms is three pieces, of area 1, 0.4 and 1,
/// and the outer two were dropped for having two faces each.
#[test]
fn a_strip_cuts_an_l_shape_in_pieces() {
    let mut l_shape = Polygon::rectangle([0, 0], [20, 10]);
    l_shape
        .triangles
        .extend([[[0, 10], [10, 10], [10, 20]], [[0, 10], [10, 20], [0, 20]]]);
    l_shape.corners = vec![[0, 0], [20, 0], [20, 10], [10, 10], [10, 20], [0, 20]];
    let strip = Polygon::rectangle([-10, 5], [30, 8]);
    assert_near(l_shape.area_in_common(&strip), 60.0);
    for scale in [1.0, 0.1] {
        check(&l_shape, &strip, scale);
    }
}

#[test]
fn a_plate_without_its_middle_is_two_squares() {
    let plate = Polygon::rectangle([0, 0], [3, 1]);
    let middle = Polygon::rectangle([1, 0], [2, 1]);
    check(&plate, &middle, 1.0);

    // Squares that do not touch, also more than two of them.
    let squares = [0, 2, 4].map(|x| Polygon::rectangle([x, 0], [x + 1, 1]));
    check(&squares[0], &squares[1], 1.0);
    let meshes = squares.map(|square| square.mesh(1.0));
    let union = csg_boolean_nary(BooleanOp::Union, &meshes).expect("three squares");
    assert_near(union.surface_area(), 3.0);
}

#[test]
fn flat_polygons_have_the_area_of_exact_arithmetic() {
    let mut random = Random(433);
    for index in 0..300 {
        let (a, b) = (random.polygon(), random.polygon());
        check(&a, &b, [1.0, 0.1, 12.776][index % 3]);
    }
}

/// Two squares that overlap by a strip narrower than the weld distance, and squares that
/// only touch.
#[test]
fn a_strip_that_was_lost_is_not_reported_as_empty() {
    let square = Polygon::rectangle([0, 0], [1, 1]).mesh(1.0);
    let beside = |x: f64, y: f64, height: f64| {
        let mut mesh = MeshBuilder::<f64>::with_cell_size(1e-9);
        let [a, b, c, d] = [[x, y], [x + 1.0, y], [x + 1.0, y + height], [x, y + height]]
            .map(|[x, y]| mesh.vertex_xyz(x, y, 0.0));
        mesh.triangle(a, b, c);
        mesh.triangle(a, c, d);
        mesh.build()
    };
    for (y, height) in [(0.0, 1.0), (0.25, 0.5)] {
        for width in [1e-5, 1e-7, 1e-9] {
            let other = beside(1.0 - width, y, height);
            match csg_boolean(BooleanOp::Intersection, &square, &other) {
                Ok(strip) => assert!((strip.surface_area() - width * height).abs() < 1e-9),
                Err(error) => assert!(
                    matches!(error, MeshError::NotWatertight { count: 0 }),
                    "{error} for a strip of {width}"
                ),
            }
        }
        let touching = csg_boolean(BooleanOp::Intersection, &square, &beside(1.0, y, height));
        assert!(matches!(
            touching,
            Err(MeshError::EmptyBooleanResult { .. })
        ));
    }
}
