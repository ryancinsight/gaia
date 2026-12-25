use super::*;
use hashbrown::HashMap;
use proptest::prelude::*;

mod touching;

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

/// Rounding moves a vertex placed on a tilted edge off it, to either side. It
/// is not cut off on its own even so: the least height among the triangles is
/// that of the shape, not of the rounding.
#[test]
fn nearly_collinear_corners_give_no_flat_triangle() {
    let outline = [
        [0.0, 0.0],
        [3.0, 0.0],
        [3.0, 2.0],
        [2.0, 2.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ];
    let mut triangulator = PolygonTriangulator::default();
    for step in 0_u16..500 {
        let angle = |rate: f64| (rate * f64::from(step)).sin_cos();
        let ((sin_a, cos_a), (sin_b, cos_b)) = (angle(0.7), angle(1.3));
        let mut points = Vec::new();
        for (from, to) in outline.iter().zip(outline.iter().cycle().skip(1)) {
            for part in 0..3 {
                let part = f64::from(part) / 3.0;
                let [x, y] = [0, 1].map(|axis| from[axis] + part * (to[axis] - from[axis]));
                let (x, y) = (x * cos_a - y * sin_a, x * sin_a + y * cos_a);
                points.push(Point3r::new(x * cos_b, y, x * sin_b));
            }
        }
        let count = points.len();
        points.rotate_left(usize::from(step) % count);
        let triangles = triangulator.triangulate(&points);
        assert_cuts_the_loop(count, triangles);
        let mut total = 0.0;
        for triangle in triangles {
            let [a, b, c] = triangle.map(|vertex| points[vertex]);
            let area = (b - a).cross(c - a).norm() / 2.0;
            let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm());
            // Unrotated, the vertices are on a grid of pitch 1/3 and span 9 by
            // 6 of it, so one that is off a line through two others is off by
            // at least 1/3 over the longest span, sqrt(9^2 + 6^2): 0.0308.
            // This is half that height.
            assert!(area / longest > 0.01, "step {step}: {area} {longest}");
            total += area;
        }
        assert!((total - 5.0).abs() < 1e-12, "step {step}: {total}");
    }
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

/// A 10 by 10 square with three unit holes, two of them bridged to its first
/// corner and the third to one of those, so that corners share places.
#[test]
fn bridges_may_share_their_ends() {
    #[rustfmt::skip]
    let mut points = vec![
        [0.0, 10.0], [0.0, 0.0],
        [2.0, 6.0], [2.0, 7.0],
        [5.0, 8.0], [5.0, 9.0], [6.0, 9.0], [6.0, 8.0], [5.0, 8.0],
        [2.0, 7.0], [3.0, 7.0], [3.0, 6.0], [2.0, 6.0],
        [0.0, 0.0],
        [6.0, 2.0], [6.0, 3.0], [7.0, 3.0], [7.0, 2.0], [6.0, 2.0],
        [0.0, 0.0], [10.0, 0.0], [10.0, 10.0],
    ];
    for _ in 0..points.len() {
        points.rotate_left(1);
        let area: Real = assert_covers_exactly(&points)
            .iter()
            .map(|triangle| shoelace(&triangle.map(|vertex| points[vertex])))
            .sum();
        assert_eq!(area.to_bits(), (2.0_f64 * (100.0 - 3.0)).to_bits());
    }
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

/// Moving the two walks of a bridge apart by rounding makes them cross. The
/// harm stays of that size.
#[test]
fn a_loop_that_just_crosses_itself_is_nearly_covered() {
    let keyhole = |shift: f64| {
        flat(&[
            [0.0, 0.0],
            [6.0, 0.0],
            [6.0, 6.0],
            [0.0, 6.0],
            [0.0, 0.0],
            [2.0 + shift, 2.0 - shift],
            [2.0, 4.0],
            [4.0, 4.0],
            [4.0, 2.0],
            [2.0, 2.0],
        ])
    };
    let mut triangulator = PolygonTriangulator::default();
    for shift in [1e-12, -1e-12, 1e-6, -1e-6] {
        let points = keyhole(shift);
        let triangles = triangulator.triangulate(&points);
        assert_cuts_the_loop(points.len(), triangles);
        let area: Real = triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(|vertex| points[vertex]);
                (b - a).cross(c - a).norm() / 2.0
            })
            .sum();
        assert!((area - 32.0).abs() < 100.0 * shift.abs(), "{shift}: {area}");
    }
}

/// Faces come from files, so their size is the file's to choose, and so is
/// whether they cross themselves. The work must grow as `n log n` for all of
/// them. Counting it keeps the test independent of the machine.
#[test]
fn the_cost_is_bounded_whatever_the_loop() {
    type Shape<'a> = (&'a str, &'a dyn Fn(usize) -> Vec<[Real; 2]>);
    let turn = |rounds: f64, k: usize, count: usize| {
        (std::f64::consts::TAU * rounds * k as f64 / count as f64).sin_cos()
    };
    let shapes: [Shape; 5] = [
        ("comb", &|count| {
            let mut points = Vec::new();
            for tooth in (0..count / 4).rev().map(|tooth| 2.0 * tooth as f64) {
                points.extend([
                    [tooth + 1.0, 9.0],
                    [tooth, 9.0],
                    [tooth, 1.0],
                    [tooth - 1.0, 1.0],
                ]);
            }
            points.extend([[-1.0, 0.0], [count as f64, 0.0]]);
            points
        }),
        ("spiral", &|count| {
            let arm = |k: usize, offset: f64| {
                let (sin, cos) = turn(count as f64 / 100.0, k, count / 2);
                let radius = 5.0 + offset + count as f64 / 50.0 * k as f64 / (count / 2) as f64;
                [radius * cos, radius * sin]
            };
            let out = (0..count / 2).map(|k| arm(k, 0.5));
            out.chain((0..count / 2).rev().map(|k| arm(k, 0.0)))
                .collect()
        }),
        ("star", &|count| {
            let point = |k: usize| {
                let (sin, cos) = turn(1.0, k, count);
                let radius = 1.0 + ((k * 7919) % 101) as f64 / 101.0;
                [radius * cos, radius * sin]
            };
            (0..count).map(point).collect()
        }),
        ("wound seven times", &|count| {
            let point = |k: usize| {
                let (sin, cos) = turn(7.0, k, count);
                let radius = 9.0 - k as f64 / count as f64;
                [radius * cos, radius * sin]
            };
            (0..count).map(point).collect()
        }),
        ("scribble over 200 places", &|count| {
            let place = |k: usize| (k * k + 31 * k) % 211 % 200;
            (0..count)
                .map(|k| [(place(k) % 20) as f64, (place(k) / 20) as f64])
                .collect()
        }),
    ];
    for (name, shape) in shapes {
        for count in [1_000, 16_000] {
            let points = flat(&shape(count));
            let mut triangulator = PolygonTriangulator::default();
            let triangles = triangulator.triangulate(&points);
            assert_eq!(triangles.len(), points.len() - 2);
            let steps = triangulator.sweep.status.steps as f64;
            let bound = 8.0 * count as f64 * (count as f64).log2();
            assert!(
                steps < bound,
                "{name} of {count}: {steps} steps, bound {bound}"
            );
        }
    }
}

/// Reorder `points` until the loop through them no longer meets itself.
fn untangle(mut points: Vec<[Real; 2]>) -> Option<Vec<[Real; 2]>> {
    let count = points.len();
    let within = |a: [Real; 2], b: [Real; 2], p: [Real; 2]| {
        orient_2d_arr(a, b, p) == Orientation::Degenerate
            && (0..2).all(|axis| p[axis] >= a[axis].min(b[axis]) && p[axis] <= a[axis].max(b[axis]))
    };
    let meets = |points: &[[Real; 2]], i: usize, j: usize| {
        let [a, b, c, d] = [i, i + 1, j, j + 1].map(|index| points[index % count]);
        if j == i + 1 {
            return within(a, b, d) || within(c, d, a);
        }
        if (j + 1) % count == i {
            return within(a, b, c) || within(c, d, b);
        }
        let sides = [(a, b, c), (a, b, d), (c, d, a), (c, d, b)];
        let touches = sides
            .iter()
            .any(|&(from, to, point)| within(from, to, point));
        let signs = sides.map(|(from, to, point)| orient_2d_arr(from, to, point));
        touches
            || (signs[0] != signs[1]
                && signs[2] != signs[3]
                && !signs.contains(&Orientation::Degenerate))
    };
    for _ in 0..20 * count {
        let pairs = (0..count).flat_map(|i| (i + 1..count).map(move |j| (i, j)));
        let Some((i, j)) = pairs.into_iter().find(|&(i, j)| meets(&points, i, j)) else {
            if shoelace(&points) < 0.0 {
                points.reverse();
            }
            return Some(points);
        };
        points[i + 1..=j].reverse();
    }
    None
}

proptest! {
    /// Any simple polygon, on a coarse grid so that straight corners, vertical
    /// edges and shared abscissas are common.
    #[test]
    fn simple_polygons_are_covered_exactly(
        points in prop::collection::hash_set((0_u8..9, 0_u8..9), 4..24),
        start in any::<prop::sample::Index>(),
    ) {
        let points = points.into_iter().map(|(x, y)| [f64::from(x), f64::from(y)]).collect();
        let Some(mut polygon) = untangle(points) else {
            return Err(TestCaseError::reject("still tangled"));
        };
        let start = start.index(polygon.len());
        polygon.rotate_left(start);
        assert_covers_exactly(&polygon);
    }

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
