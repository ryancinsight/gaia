//! Loops that repeat vertices or touch themselves, checked with exact integer
//! areas.
//!
//! Coordinates are small integers, so the area of the loop and those of the
//! triangles are computed without rounding, and independently: one from the
//! loop, the other from the triangles. A loop that does not cross itself is
//! covered exactly if and only if the two are equal.

use super::*;
use crate::domain::geometry::polygon::sweep::neighbours;
use rand::{rngs::StdRng, RngExt, SeedableRng};

type Place = [i64; 2];

/// Twice the signed area of a triangle.
fn doubled([a, b, c]: [Place; 3]) -> i64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn side(a: Place, b: Place, c: Place) -> i64 {
    doubled([a, b, c]).signum()
}

/// Whether `place` is on the segment, ends included.
fn is_on(a: Place, b: Place, place: Place) -> bool {
    side(a, b, place) == 0
        && (0..2).all(|axis| (a[axis].min(b[axis])..=a[axis].max(b[axis])).contains(&place[axis]))
}

/// Whether two segments have a point in common.
fn meet(a: Place, b: Place, c: Place, d: Place) -> bool {
    is_on(a, b, c)
        || is_on(a, b, d)
        || is_on(c, d, a)
        || is_on(c, d, b)
        || (side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0)
}

/// Triangulate `points`, check the outline, and return the triangles.
fn cut(points: &[Place]) -> Vec<[Place; 3]> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "the coordinates are far below 2^53"
    )]
    let floats: Vec<Point3r> = points
        .iter()
        .map(|&[x, y]| Point3r::new(x as Real, y as Real, 0.0))
        .collect();
    let mut triangulator = PolygonTriangulator::default();
    let triangles = triangulator.triangulate(&floats);
    // Vertices that share a place are still different vertices of the loop.
    assert_cuts_the_loop(points.len(), triangles);
    triangles
        .iter()
        .map(|triangle| triangle.map(|vertex| points[vertex]))
        .collect()
}

/// Check `points` for exact covering from every kind of start and both ways
/// round, and return the triangles of the last.
fn assert_covered(points: &[Place], rng: &mut StdRng, what: &str) -> Vec<[Place; 3]> {
    let mut points = points.to_vec();
    let start = rng.random_range(0..points.len());
    points.rotate_left(start);
    if rng.random_range(0..2) == 0 {
        points.reverse();
    }
    let area: i64 = (0..points.len())
        .map(|k| doubled([[0, 0], points[k], points[(k + 1) % points.len()]]))
        .sum();
    let triangles = cut(&points);
    let covered: i64 = triangles
        .iter()
        .map(|triangle| doubled(*triangle).abs())
        .sum();
    assert_eq!(covered, area.abs(), "{what}: {points:?} gave {triangles:?}");
    triangles
}

fn without_area(triangles: &[[Place; 3]]) -> usize {
    triangles
        .iter()
        .filter(|&&triangle| doubled(triangle) == 0)
        .count()
}

/// Two walks around one triangle, of area 3/2, in which the vertex `(9, 12)`
/// comes twice in succession. The repeat hid the rest of the outline from the
/// sweep, and the faces read as area 57/2.
#[test]
fn a_repeated_vertex_does_not_hide_the_rest() {
    let mut rng = StdRng::seed_from_u64(0);
    for points in [
        [[12, 6], [10, 1], [9, 12], [9, 12], [10, 0]],
        [[9, 12], [10, 0], [12, 6], [10, 1], [9, 12]],
    ] {
        for _ in 0..20 {
            let triangles = assert_covered(&points, &mut rng, "repeat");
            assert_eq!(triangles.iter().map(|t| doubled(*t).abs()).sum::<i64>(), 3);
            assert_eq!(without_area(&triangles), 1);
        }
    }
}

/// A random polygon that neither crosses nor touches itself, counter-clockwise.
fn polygon(rng: &mut StdRng, count: usize, size: i64) -> Option<Vec<Place>> {
    let mut points: Vec<Place> = Vec::new();
    while points.len() < count {
        let place = [rng.random_range(0..size), rng.random_range(0..size)];
        if !points.contains(&place) {
            points.push(place);
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "the coordinates are far below 2^53"
    )]
    let floats = points
        .iter()
        .map(|&[x, y]| [x as Real, y as Real])
        .collect();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the coordinates are integers that were converted above"
    )]
    let places = untangle(floats)?
        .iter()
        .map(|&[x, y]| [x as i64, y as i64])
        .collect();
    Some(places)
}

/// Lengthen the loop `points` by a walk from one of its corners to some place
/// and back, unless the walk would meet the `outline` or another spike.
fn add_spike(
    rng: &mut StdRng,
    points: &mut Vec<Place>,
    spikes: &mut Vec<[Place; 2]>,
    outline: &[Place],
) {
    let count = outline.len();
    let corner = rng.random_range(0..count);
    let foot = outline[corner];
    let [before, after] = neighbours(corner, count).map(|vertex| outline[vertex]);
    // Past the foot on the line of one of its edges, or anywhere.
    let tip = match rng.random_range(0..3) {
        0 => [0, 1].map(|axis| 2 * foot[axis] - before[axis]),
        1 => [0, 1].map(|axis| 2 * foot[axis] - after[axis]),
        _ => [rng.random_range(-3..18), rng.random_range(-3..18)],
    };
    let is_blocked = (0..count).any(|k| {
        let (from, to) = (outline[k], outline[(k + 1) % count]);
        if from == foot || to == foot {
            let end = if from == foot { to } else { from };
            is_on(foot, tip, end) || is_on(foot, end, tip)
        } else {
            meet(foot, tip, from, to)
        }
    }) || spikes.iter().any(|&[from, to]| meet(foot, tip, from, to));
    if tip == foot || is_blocked {
        return;
    }
    let Some(at) = points.iter().position(|place| *place == foot) else {
        return;
    };
    // A spike that leads straight on needs no vertex at its foot on the way out.
    let leads_on = side(before, foot, tip) == 0 && rng.random_range(0..2) == 0;
    let walk = if leads_on { vec![tip] } else { vec![foot, tip] };
    points.splice(at..at, walk);
    spikes.push([foot, tip]);
}

/// Repeats and spikes, inward and outward, on small concave polygons.
#[test]
fn repeats_and_spikes_are_covered_exactly() {
    let mut rng = StdRng::seed_from_u64(410);
    let (mut plain, mut spiked, mut both) = (0, 0, 0);
    while both < 4_000 {
        let count = rng.random_range(4..16);
        let Some(outline) = polygon(&mut rng, count, 15) else {
            continue;
        };
        let with_repeats = |points: &[Place], rng: &mut StdRng| {
            let mut points = points.to_vec();
            for _ in 0..rng.random_range(1..5) {
                let at = rng.random_range(0..points.len());
                points.insert(at, points[at]);
            }
            points
        };

        let points = with_repeats(&outline, &mut rng);
        let triangles = assert_covered(&points, &mut rng, "repeats");
        assert_eq!(without_area(&triangles), points.len() - count);
        plain += 1;

        let (mut points, mut added) = (outline.clone(), Vec::new());
        for _ in 0..rng.random_range(1..5) {
            add_spike(&mut rng, &mut points, &mut added, &outline);
        }
        if added.is_empty() {
            continue;
        }
        assert_covered(&points, &mut rng, "spikes");
        spiked += 1;

        let mut points = with_repeats(&points, &mut rng);
        assert_covered(&points, &mut rng, "spikes and repeats");

        // A spike encloses nothing, so it may cross whatever it likes.
        for _ in 0..rng.random_range(1..4) {
            let at = rng.random_range(0..points.len());
            let tip = [rng.random_range(-3..18), rng.random_range(-3..18)];
            points.insert(at, tip);
            points.insert(at, points[at + 1]);
        }
        assert_covered(&points, &mut rng, "crossing spikes");
        both += 1;
    }
    assert!(plain >= both && spiked >= both);
}

/// The edges of a random plane graph, as the neighbours of each place in
/// counter-clockwise order.
fn plane_graph(rng: &mut StdRng, places: &[Place]) -> Vec<Vec<usize>> {
    let count = places.len();
    let mut edges: Vec<[usize; 2]> = Vec::new();
    for _ in 0..3 * count {
        let [i, j] = [0, 1].map(|_| rng.random_range(0..count));
        let is_free = i != j
            && (0..count).all(|k| k == i || k == j || !is_on(places[i], places[j], places[k]))
            && edges.iter().all(|&[k, l]| {
                let shares_an_end = [k, l].contains(&i) || [k, l].contains(&j);
                [i, j] != [k, l]
                    && [i, j] != [l, k]
                    && (shares_an_end || !meet(places[i], places[j], places[k], places[l]))
            });
        if is_free {
            edges.push([i, j]);
        }
    }
    let mut around = vec![Vec::new(); count];
    for [i, j] in edges {
        around[i].push(j);
        around[j].push(i);
    }
    for (centre, ends) in around.iter_mut().enumerate() {
        let from = places[centre];
        // By half-plane, then by the side one direction is on of the other.
        let is_down = |end: usize| (places[end][1], places[end][0]) < (from[1], from[0]);
        ends.sort_unstable_by(|&a, &b| {
            is_down(a)
                .cmp(&is_down(b))
                .then_with(|| 0.cmp(&side(from, places[a], places[b])))
        });
    }
    around
}

/// Walk around each face of random plane graphs. Such a walk crosses itself
/// nowhere, and touches itself in every way a loop can: at corners, along
/// bridges, spikes and cracks, straight and bent. The walk around the outside,
/// reversed, encloses all there is and has the graph's loose ends as spikes.
#[test]
fn walks_around_faces_are_covered_exactly() {
    let mut rng = StdRng::seed_from_u64(275);
    let (mut inner, mut outer) = (0, 0);
    while inner < 3_000 || outer < 3_000 {
        let size = [3, 4, 6, 10][rng.random_range(0..4)];
        let mut places: Vec<Place> = Vec::new();
        for _ in 0..rng.random_range(4..18) {
            let place = [rng.random_range(0..size), rng.random_range(0..size)];
            if !places.contains(&place) {
                places.push(place);
            }
        }
        let around = plane_graph(&mut rng, &places);
        let mut unwalked: Vec<[usize; 2]> = (0..places.len())
            .flat_map(|from| around[from].iter().map(move |&to| [from, to]))
            .collect();
        while let Some(&first) = unwalked.first() {
            let (mut walk, mut step) = (Vec::new(), first);
            loop {
                unwalked.retain(|other| *other != step);
                walk.push(places[step[0]]);
                // The next edge clockwise keeps the face on the left.
                let [from, at] = step;
                let ends = &around[at];
                let came = ends.iter().position(|&end| end == from).expect("both ways");
                step = [at, ends[(came + ends.len() - 1) % ends.len()]];
                if step == first {
                    break;
                }
            }
            let area: i64 = (0..walk.len())
                .map(|k| doubled([[0, 0], walk[k], walk[(k + 1) % walk.len()]]))
                .sum();
            if area == 0 {
                continue;
            }
            // Leave out some vertices that the walk passes straight through, so
            // that a corner may touch an edge between its ends.
            let mut k = 0;
            while k < walk.len() && walk.len() > 4 {
                let [before, after] = neighbours(k, walk.len()).map(|vertex| walk[vertex]);
                let is_straight = before != after && is_on(before, after, walk[k]);
                if is_straight && rng.random_range(0..3) == 0 {
                    walk.remove(k);
                } else {
                    k += 1;
                }
            }
            let triangles = assert_covered(&walk, &mut rng, "face");
            if area > 0 {
                // The inside of a face is in one piece, cracks and all.
                assert_eq!(without_area(&triangles), 0, "{walk:?}");
                inner += 1;
            } else {
                outer += 1;
            }
            // Go over some edges more than once: back, and on again.
            for _ in 0..rng.random_range(1..3) {
                let k = rng.random_range(0..walk.len());
                let next = walk[(k + 1) % walk.len()];
                walk.insert(k + 1, walk[k]);
                walk.insert(k + 1, next);
            }
            assert_covered(&walk, &mut rng, "face, some edges three times");
        }
    }
}
