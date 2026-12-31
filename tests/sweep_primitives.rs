//! The swept primitives against their closed forms.
//!
//! Each mesh is audited from its faces alone, without the crate's own edge
//! store or watertight check: every directed edge occurs once and so does its
//! reverse, the faces around every vertex form one fan, no face repeats a
//! vertex or lacks area, and every vertex is used. That is the definition of a
//! closed oriented 2-manifold.
//!
//! Where a sweep about an axis is cut into `m` equal steps of angle `h`, its
//! polyhedron has the volume `sin(h) / h` times the one Pappus gives: a section
//! at height `y` is made of triangles `½ r² sin h` in place of the circular
//! sectors `½ r² h`, and the walls between two sections are flat. The volumes
//! of [`RevolutionSweep`] and [`Elbow`] are therefore known to rounding.
#![expect(
    clippy::unwrap_used,
    reason = "a test panics on the failure it exists to report"
)]

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use aequitas::systems::si::quantities::Angle;
use gaia::domain::core::index::VertexId;
use gaia::domain::geometry::primitives::{
    Elbow, HelixSweep, LinearSweep, PrimitiveError, PrimitiveMesh, RevolutionSweep, RoundedCube,
};
use gaia::IndexedMesh;
use leto::geometry::{Point3, Vector3};
use proptest::prelude::*;

/// What a closed oriented 2-manifold encloses.
struct Solid {
    euler: i64,
    volume: f64,
    area: f64,
}

/// Check that `mesh` is a closed oriented 2-manifold, and measure it.
fn audit(mesh: &IndexedMesh, what: &str) -> Solid {
    let place: Vec<Point3<f64>> = mesh.vertices.positions().copied().collect();
    assert!(
        place.iter().all(|p| p.coords().norm().is_finite()),
        "{what}: a vertex is not finite"
    );
    let faces: Vec<[usize; 3]> = mesh
        .faces
        .iter()
        .map(|face| face.vertices.map(VertexId::as_usize))
        .collect();

    // The face to the left of each directed edge, by its third corner.
    let mut apex: HashMap<[usize; 2], usize> = HashMap::new();
    let mut degree = vec![0_usize; place.len()];
    let origin = place[0];
    let (mut volume, mut area) = (0.0, 0.0);
    for &[a, b, c] in &faces {
        assert!(
            a != b && b != c && c != a,
            "{what}: a face repeats a vertex"
        );
        for [from, to, third] in [[a, b, c], [b, c, a], [c, a, b]] {
            assert!(
                apex.insert([from, to], third).is_none(),
                "{what}: two faces run along {from} -> {to}"
            );
            degree[from] += 1;
        }
        let cross = (place[b] - place[a]).cross(place[c] - place[a]);
        assert!(cross.norm() > 0.0, "{what}: a face has no area");
        area += cross.norm() / 2.0;
        volume += (place[a] - origin).dot(cross) / 6.0;
    }
    for &[from, to] in apex.keys() {
        assert!(
            apex.contains_key(&[to, from]),
            "{what}: {from} -> {to} is on the boundary"
        );
    }
    // Turning about a vertex from face to face passes all of its faces.
    let mut first = vec![None; place.len()];
    for &[from, to] in apex.keys() {
        first[from] = Some(to);
    }
    for (vertex, &degree) in degree.iter().enumerate() {
        let start = first[vertex].unwrap_or_else(|| panic!("{what}: vertex {vertex} is unused"));
        let mut spoke = start;
        let mut turned = 0;
        loop {
            spoke = apex[&[vertex, spoke]];
            turned += 1;
            if spoke == start {
                break;
            }
        }
        assert_eq!(
            turned, degree,
            "{what}: vertex {vertex} joins separate fans"
        );
    }
    let count = |n: usize| i64::try_from(n).unwrap();
    Solid {
        euler: count(place.len()) - count(apex.len() / 2) + count(faces.len()),
        volume,
        area,
    }
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, relative: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{what}: {actual} should be {expected}"
    );
}

#[track_caller]
fn assert_invalid<T>(result: &Result<T, PrimitiveError>, fragment: &str) {
    match result {
        Err(PrimitiveError::InvalidParam(reason)) => assert!(
            reason.contains(fragment),
            "{reason:?} should mention {fragment:?}"
        ),
        Err(other) => panic!("expected an invalid parameter, got {other}"),
        Ok(_) => panic!("expected an error that mentions {fragment:?}"),
    }
}

/// Twice the area of a loop, and its moment about the axis `x = 0`.
fn area_and_moment(points: &[(f64, f64)]) -> (f64, f64) {
    let (x0, y0) = points[0];
    let (mut area, mut moment) = (0.0, 0.0);
    for pair in points[1..].windows(2) {
        let ((ax, ay), (bx, by)) = (pair[0], pair[1]);
        let cross = (ax - x0) * (by - y0) - (bx - x0) * (ay - y0);
        area += cross / 2.0;
        moment += cross / 2.0 * (x0 + ax + bx) / 3.0;
    }
    (area, moment)
}

/// `sin(h) / h` for the step `h` of a sweep of `angle` in `steps` steps.
fn inscribed(angle: f64, steps: usize) -> f64 {
    let step = angle / f64::from(u32::try_from(steps).unwrap());
    step.sin() / step
}

/// A counter-clockwise loop that its first vertex sees only in part.
fn crab() -> Vec<(f64, f64)> {
    vec![
        (0.0, 0.0),
        (3.0, 0.0),
        (3.0, 1.0),
        (1.0, 1.0),
        (1.0, 2.0),
        (3.0, 2.0),
        (3.0, 3.0),
        (0.0, 3.0),
    ]
}

/// A comb of `teeth` teeth, whose spine is one edge.
fn comb(teeth: u32) -> Vec<(f64, f64)> {
    let mut points = vec![(0.0, 0.0), (f64::from(2 * teeth - 1), 0.0)];
    for tooth in (0..teeth).rev() {
        let left = f64::from(2 * tooth);
        points.extend([(left + 1.0, 5.0), (left, 5.0)]);
        if tooth > 0 {
            points.extend([(left, 1.0), (left - 1.0, 1.0)]);
        }
    }
    points
}

/// A band that winds `turns` times around itself.
fn spiral(turns: u32) -> Vec<(f64, f64)> {
    let side = |shift: f64| {
        (0..=turns * 12).map(move |i| {
            let angle = f64::from(i) * PI / 6.0;
            let radius = 1.0 + shift + angle / TAU;
            (radius * angle.cos(), radius * angle.sin())
        })
    };
    let mut points: Vec<_> = side(0.5).collect();
    points.extend(side(0.0).rev());
    points
}

/// A loop around the origin with a vertex at each of the `radii`.
fn star(radii: &[f64]) -> Vec<(f64, f64)> {
    let count = f64::from(u32::try_from(radii.len()).unwrap());
    (0_u32..)
        .zip(radii)
        .map(|(i, radius)| {
            let angle = f64::from(i) * TAU / count;
            (radius * angle.cos(), radius * angle.sin())
        })
        .collect()
}

fn shifted(points: &[(f64, f64)], scale: f64, by: (f64, f64)) -> Vec<(f64, f64)> {
    points
        .iter()
        .map(|&(x, y)| (x * scale + by.0, y * scale + by.1))
        .collect()
}

/// Every start vertex of a loop, which the fan of old depended on.
fn rotations(points: &[(f64, f64)]) -> impl Iterator<Item = Vec<(f64, f64)>> + '_ {
    (0..points.len()).map(|start| {
        let mut points = points.to_vec();
        points.rotate_left(start);
        points
    })
}

// ── LinearSweep ──────────────────────────────────────────────────────────────

/// Sweep a counter-clockwise simple loop, and check everything about it.
fn check_prism(profile: &[(f64, f64)], height: f64, what: &str) {
    let (area, _) = area_and_moment(profile);
    let perimeter: f64 = profile
        .iter()
        .zip(profile.iter().cycle().skip(1))
        .map(|(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
        .sum();
    let mesh = LinearSweep {
        profile: profile
            .iter()
            .map(|&(x, z)| LinearSweep::pt(x, z))
            .collect(),
        height,
    }
    .build()
    .unwrap();
    let solid = audit(&mesh, what);
    assert_eq!(solid.euler, 2, "{what}");
    assert_eq!(mesh.face_count(), 4 * profile.len() - 4, "{what}");
    assert_close(solid.volume, area * height, 1e-9, what);
    // Equal only if no cap triangle is inverted or overlaps another.
    let exact = 2.0 * area + perimeter * height;
    assert_close(solid.area, exact, 1e-9, what);
    for face in mesh.faces.iter() {
        let [a, b, c] = face.vertices.map(|v| *mesh.vertices.position(v));
        if a.y.to_bits() == b.y.to_bits() && b.y.to_bits() == c.y.to_bits() {
            let up = (b - a).cross(c - a).y > 0.0;
            assert_eq!(up, a.y > 0.0, "{what}: a cap faces into the solid");
        }
    }
}

#[test]
fn a_linear_sweep_tiles_the_caps_of_any_simple_profile() {
    for (name, profile) in [("crab", crab()), ("comb", comb(9)), ("spiral", spiral(3))] {
        for (start, profile) in rotations(&profile).enumerate() {
            check_prism(&profile, 2.5, &format!("{name} from {start}"));
        }
    }
}

#[test]
fn a_linear_sweep_does_not_depend_on_scale_or_place() {
    for scale in [1e-6, 1e-3, 1.0, 1e3] {
        for by in [(0.0, 0.0), (1e3, -2e3), (-1e6 * scale, 3e6 * scale)] {
            let profile = shifted(&crab(), scale, by);
            check_prism(&profile, scale, &format!("scale {scale} at {by:?}"));
        }
    }
    for height in [1e-9, 1e-5, 1e5] {
        check_prism(&crab(), height, &format!("height {height}"));
    }
}

// ── RevolutionSweep ──────────────────────────────────────────────────────────

/// Revolve a counter-clockwise simple loop, either way round and with or
/// without the point that closes it, and check everything about it.
///
/// `full` is the Euler characteristic of the full turn: 0 for a ring, and 2 for
/// each stretch of the loop from the axis to the axis.
fn check_turn(
    profile: &[(f64, f64)],
    full: i64,
    (angle, segments): (f64, usize),
    (reversed, closed): (bool, bool),
    what: &str,
) {
    let what =
        format!("{what}, angle {angle}, {segments} segments, reversed {reversed}, closed {closed}");
    let (area, moment) = area_and_moment(profile);
    assert!(
        area > 0.0,
        "{what}: the test expects a counter-clockwise loop"
    );
    let mut profile = profile.to_vec();
    if reversed {
        profile.reverse();
    }
    if closed {
        profile.push(profile[0]);
    }
    let sweep = RevolutionSweep {
        profile,
        segments,
        ..RevolutionSweep::default()
    }
    .with_angle(Angle::from_base(angle));
    let solid = audit(&sweep.build().unwrap(), &what);
    let is_full = TAU - angle < 1e-6;
    assert_eq!(solid.euler, if is_full { full } else { 2 }, "{what}");
    let expected = moment * angle * inscribed(angle, segments);
    assert_close(solid.volume, expected, 2e-7, &what);
}

fn check_revolution(profile: &[(f64, f64)], full: i64, what: &str) {
    for turn in [
        (TAU, 3),
        (TAU, 16),
        (FRAC_PI_2, 5),
        (PI, 3),
        (5.0, 7),
        (1e-3, 3),
        (1e-7, 4),
        (TAU - 1e-3, 24),
        (TAU - 1e-10, 24),
    ] {
        for way in [(false, false), (false, true), (true, false), (true, true)] {
            check_turn(profile, full, turn, way, what);
        }
    }
}

// ── HelixSweep ───────────────────────────────────────────────────────────────

/// Half the distance between a point of a helix and the closest one a turn on,
/// by a search over the angle between them. The distance has one minimum there.
fn half_clearance(coil_radius: f64, pitch: f64) -> f64 {
    let half_distance = |angle: f64| {
        let across = 2.0 * coil_radius * (angle / 2.0).sin();
        across.hypot(pitch * angle / TAU) / 2.0
    };
    let (mut low, mut high) = (4.5, TAU);
    for _ in 0..200 {
        let third = (high - low) / 3.0;
        if half_distance(low + third) < half_distance(high - third) {
            high -= third;
        } else {
            low += third;
        }
    }
    half_distance(low)
}

// ── RoundedCube ──────────────────────────────────────────────────────────────

/// The volume of all points within `r` of a box of sides `a`, `b` and `c`.
fn rounded_volume(size: [f64; 3], r: f64) -> f64 {
    let [a, b, c] = size.map(|side| side - 2.0 * r);
    a * b * c
        + 2.0 * r * (a * b + b * c + c * a)
        + PI * r * r * (a + b + c)
        + 4.0 / 3.0 * PI * r.powi(3)
}

// ── Any simple profile ───────────────────────────────────────────────────────

/// Whether the loop through grid points is a simple polygon, by comparing all
/// sides in integer arithmetic.
fn is_simple(points: &[(i64, i64)]) -> bool {
    let count = points.len();
    let point = |i: usize| points[i % count];
    let cross = |o: (i64, i64), a: (i64, i64), b: (i64, i64)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let dot = |o: (i64, i64), a: (i64, i64), b: (i64, i64)| {
        (a.0 - o.0) * (b.0 - o.0) + (a.1 - o.1) * (b.1 - o.1)
    };
    let is_on = |a, b, p| cross(a, b, p) == 0 && dot(p, a, b) <= 0;
    // Two sides in a row share more than their corner if they fold back.
    let folds = (0..count).any(|i| {
        let (a, b, c) = (point(i), point(i + 1), point(i + 2));
        a == b || (cross(b, a, c) == 0 && dot(b, a, c) > 0)
    });
    let meets = |i: usize, j: usize| {
        let ((a, b), (c, d)) = ((point(i), point(i + 1)), (point(j), point(j + 1)));
        let sides = [
            cross(a, b, c),
            cross(a, b, d),
            cross(c, d, a),
            cross(c, d, b),
        ];
        let [c_side, d_side, a_side, b_side] = sides.map(i64::signum);
        (c_side * d_side < 0 && a_side * b_side < 0)
            || is_on(a, b, c)
            || is_on(a, b, d)
            || is_on(c, d, a)
            || is_on(c, d, b)
    };
    !folds && (0..count).all(|i| (i + 2..count).all(|j| (j + 1) % count == i || !meets(i, j)))
}

/// Whether the grid points follow each other along a straight line.
fn is_straight(points: &[(i64, i64)]) -> bool {
    let (first, last) = (points[0], points[points.len() - 1]);
    let along = (last.0 - first.0, last.1 - first.1);
    points.windows(2).all(|pair| {
        let step = (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1);
        step.0 * along.1 == step.1 * along.0 && step.0 * along.0 + step.1 * along.1 > 0
    })
}

#[path = "sweep_primitives/part_1.rs"]
mod part_1;
#[path = "sweep_primitives/part_2.rs"]
mod part_2;
