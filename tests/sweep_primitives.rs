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

#[test]
fn a_linear_sweep_takes_straight_corners_and_single_precision() {
    // Every side of the crab is cut in four, so whole runs are collinear.
    let crab = crab();
    let fine: Vec<_> = crab
        .iter()
        .zip(crab.iter().cycle().skip(1))
        .flat_map(|(&a, &b)| {
            (0..4).map(move |i| {
                let t = f64::from(i) / 4.0;
                (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
            })
        })
        .collect();
    for (start, profile) in rotations(&fine).enumerate() {
        check_prism(&profile, 1.0, &format!("straight corners from {start}"));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the coordinates are meant to lose precision"
    )]
    let single: Vec<_> = shifted(&spiral(2), 1.0 / 3.0, (70.1, -30.7))
        .iter()
        .map(|&(x, y)| (f64::from(x as f32), f64::from(y as f32)))
        .collect();
    check_prism(&single, 1.0, "single precision");
}

#[test]
fn a_linear_sweep_refuses_profiles_that_are_not_simple() {
    let build = |points: &[(f64, f64)]| {
        LinearSweep {
            profile: points.iter().map(|&(x, z)| LinearSweep::pt(x, z)).collect(),
            height: 1.0,
        }
        .build()
    };
    let simple = "profile must be a simple polygon";
    // A figure of eight whose larger half is counter-clockwise.
    let eight = [(1.0, 1.5), (3.0, 0.0), (3.0, 3.0), (0.0, 0.0)];
    assert_invalid(&build(&eight[..]), simple);
    // A pentagram winds twice around its middle and never backwards.
    let ring = star(&[1.0; 5]);
    let pentagram: Vec<_> = (0..5).map(|i| ring[i * 2 % 5]).collect();
    assert_invalid(&build(&pentagram), simple);
    // One corner rests on the opposite side.
    let touching = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (2.0, 0.0), (0.0, 3.0)];
    assert_invalid(&build(&touching), simple);
    // The sides of a slit share a line, and corners share a place.
    let slit = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (4.0, 2.0), (0.0, 4.0)];
    assert_invalid(&build(&slit), simple);
    let repeated = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)];
    assert_invalid(&build(&repeated), simple);
    let flat = [(0.0, 0.0), (1.0, 1.0), (3.0, 3.0)];
    assert_invalid(&build(&flat), simple);
    let missing = [(0.0, 0.0), (f64::NAN, 1.0), (3.0, 3.0)];
    assert_invalid(&build(&missing), simple);

    let mut clockwise = crab();
    clockwise.reverse();
    assert_invalid(&build(&clockwise), "signed area must be > 0");
    for height in [f64::NAN, f64::INFINITY, -1.0] {
        let sweep = LinearSweep {
            height,
            ..LinearSweep::default()
        };
        assert_invalid(&sweep.build(), "height must be");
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

#[test]
fn a_revolution_sweep_is_a_solid_of_the_volume_pappus_gives() {
    // Off the axis: a ring.
    check_revolution(&shifted(&crab(), 1.0, (1.0, 0.0)), 0, "crab");
    check_revolution(&shifted(&comb(4), 1.0, (0.01, -7.0)), 0, "comb");
    check_revolution(&shifted(&spiral(2), 0.1, (50.0, 1e3)), 0, "spiral");
    // One side on the axis: a ball.
    check_revolution(&crab(), 2, "crab on the axis");
    // Six corners of a side on the axis, one of them at its end.
    let mut stem: Vec<_> = (0..6).map(|i| (0.0, 5.0 - f64::from(i))).collect();
    stem.push((2.0, 1.0));
    check_revolution(&stem, 2, "straight corners on the axis");
}

#[test]
fn a_revolution_sweep_ends_each_wall_on_the_axis_in_a_pole_of_its_own() {
    // A corner that touches the axis pinches the ring shut.
    let pinch = [(0.0, 0.0), (1.0, -1.0), (1.0, 1.0)];
    check_revolution(&pinch, 2, "pinched ring");
    // Two such corners separate the outer wall from a cavity.
    let cavity = [(0.0, 0.0), (3.0, 1.0), (0.0, 2.0), (1.0, 1.0)];
    check_revolution(&cavity, 4, "cavity between poles");
    // A side and a corner on the axis.
    let both = [(0.0, 0.0), (3.0, 0.0), (0.0, 3.0), (1.0, 1.5), (0.0, 1.0)];
    check_revolution(&both, 4, "side and corner on the axis");
}

#[test]
fn a_revolved_half_disc_converges_to_a_sphere() {
    // 4π/3 minus terms in the squares of both steps. `sin(k π / n)` is not zero
    // at k = n, and comes out negative in single precision.
    let error = |n: u32, single: bool| {
        let profile = (0..=n)
            .map(|k| {
                let angle = PI * f64::from(k) / f64::from(n);
                if single {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "the coordinates are meant to lose precision"
                    )]
                    let angle = angle as f32;
                    (f64::from(angle.sin()), -f64::from(angle.cos()))
                } else {
                    (angle.sin(), -angle.cos())
                }
            })
            .collect();
        let sweep = RevolutionSweep {
            profile,
            segments: 2 * usize::try_from(n).unwrap(),
            ..RevolutionSweep::default()
        }
        .with_angle(Angle::from_base(TAU));
        let solid = audit(&sweep.build().unwrap(), &format!("sphere of {n}"));
        assert_eq!(solid.euler, 2);
        1.0 - solid.volume / (4.0 * PI / 3.0)
    };
    for single in [false, true] {
        let errors = [16, 32, 64].map(|n| error(n, single));
        for pair in errors.windows(2) {
            assert!((pair[0] / pair[1] - 4.0).abs() < 0.03, "{errors:?}");
        }
    }
}

#[test]
fn a_revolution_sweep_closes_a_straight_wall_through_the_axis() {
    let sweep = |profile: Vec<(f64, f64)>, angle: f64| {
        let sweep = RevolutionSweep {
            profile,
            segments: 32,
            ..RevolutionSweep::default()
        }
        .with_angle(Angle::from_base(angle));
        let solid = audit(&sweep.build().unwrap(), "wall");
        assert_eq!(solid.euler, 2);
        solid.volume / inscribed(angle, 32)
    };
    for angle in [TAU, 1.0] {
        let turn = angle / TAU;
        for reversed in [false, true] {
            let wall = |mut profile: Vec<(f64, f64)>| {
                if reversed {
                    profile.reverse();
                }
                sweep(profile, angle)
            };
            let cone = wall(vec![(0.0, 2.0), (1.0, 0.0)]);
            assert_close(cone, turn * PI * 2.0 / 3.0, 1e-12, "cone");
            let cylinder = wall(vec![(1.0, 0.0), (1.0, 2.0)]);
            assert_close(cylinder, turn * PI * 2.0, 1e-12, "cylinder");
            let frustum = wall(vec![(3.0, 1.0), (1.0, 3.0)]);
            assert_close(frustum, turn * PI * 2.0 * 13.0 / 3.0, 1e-12, "frustum");
            // Points in between do not make it another solid. These are on the
            // line to rounding only.
            let cut = (0..=10).map(|i| f64::from(i) * 0.1);
            let frustum = wall(cut.map(|t| (3.0 - 2.0 * t, 1.0 + 2.0 * t)).collect());
            assert_close(frustum, turn * PI * 2.0 * 13.0 / 3.0, 1e-12, "cut frustum");
            let cylinder = wall(vec![(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)]);
            assert_close(cylinder, turn * PI * 2.0, 1e-12, "cut cylinder");
            let cone = wall(vec![(0.0, 2.0), (0.1, 1.8), (0.7, 0.6), (1.0, 0.0)]);
            assert_close(cone, turn * PI * 2.0 / 3.0, 1e-12, "cut cone");
        }
    }
}

#[test]
fn a_revolution_sweep_takes_a_closing_point_that_is_off_by_rounding() {
    // A circle whose last point is the first one again, up to the rounding of
    // the angle: 2e-16 in double and 2e-7 in single precision.
    let single = |i: u32| {
        let angle = i as f32 * std::f32::consts::TAU / 24.0;
        (3.0 + f64::from(angle.cos()), f64::from(angle.sin()))
    };
    let double = |i: u32| {
        let angle = f64::from(i) * TAU / 24.0;
        (3.0 + angle.cos(), angle.sin())
    };
    let torus = 3.0 * 12.0 * (TAU / 24.0).sin();
    for profile in [
        (0..=24).map(single).collect::<Vec<_>>(),
        (0..=24).map(double).collect(),
        (0..=24).rev().map(double).collect(),
    ] {
        for (angle, euler) in [(TAU, 0), (2.0, 2)] {
            let sweep = RevolutionSweep {
                profile: profile.clone(),
                segments: 24,
                ..RevolutionSweep::default()
            }
            .with_angle(Angle::from_base(angle));
            let mesh = sweep.build().unwrap();
            let solid = audit(&mesh, "torus");
            assert_eq!(solid.euler, euler);
            assert_eq!(mesh.vertex_count(), 24 * if euler == 0 { 24 } else { 25 });
            let expected = torus * angle * inscribed(angle, 24);
            assert_close(solid.volume, expected, 1e-6, "torus");
        }
    }
}

#[test]
fn a_revolution_sweep_does_not_depend_on_scale_or_place() {
    for scale in [1e-6, 1e-3, 1e3] {
        for by in [(0.0, 0.0), (scale, 1e3), (1e5 * scale, -1e6 * scale)] {
            let profile = shifted(&crab(), scale, by);
            let euler = if by.0 == 0.0 { 2 } else { 0 };
            for angle in [TAU, TAU - 0.05, 1.0] {
                let sweep = RevolutionSweep {
                    profile: profile.clone(),
                    segments: 12,
                    ..RevolutionSweep::default()
                }
                .with_angle(Angle::from_base(angle));
                let what = format!("scale {scale} at {by:?}, angle {angle}");
                let solid = audit(&sweep.build().unwrap(), &what);
                let is_full = angle.to_bits() == TAU.to_bits();
                assert_eq!(solid.euler, if is_full { euler } else { 2 }, "{what}");
                let expected = area_and_moment(&profile).1 * angle * inscribed(angle, 12);
                assert_close(solid.volume, expected, 1e-8, &what);
            }
        }
    }
}

#[test]
fn a_revolution_sweep_refuses_what_encloses_no_volume() {
    let build = |profile: &[(f64, f64)], angle: f64| {
        RevolutionSweep {
            profile: profile.to_vec(),
            segments: 8,
            ..RevolutionSweep::default()
        }
        .with_angle(Angle::from_base(angle))
        .build()
    };
    let eight = [(2.0, 1.5), (4.0, 0.0), (4.0, 3.0), (1.0, 0.0)];
    assert_invalid(&build(&eight, TAU), "profile must be a simple polygon");
    let there_and_back = [(1.0, 0.0), (2.0, 3.0), (1.0, 0.0)];
    assert_invalid(&build(&there_and_back, TAU), "encloses no area");
    assert_invalid(&build(&[(1.0, 2.0), (3.0, 2.0)], TAU), "encloses no area");
    assert_invalid(&build(&[(0.0, 2.0), (0.0, 5.0)], TAU), "encloses no area");
    let flat = [(1.0, 2.0), (2.0, 2.0), (3.0, 2.0)];
    assert_invalid(&build(&flat, TAU), "encloses no area");
    let axis = [(0.0, 2.0), (0.0, 3.0), (0.0, 5.0)];
    assert_invalid(&build(&axis, TAU), "encloses no area");
    // A straight wall that turns back, and an open wall that is not straight and
    // bends around its closing side.
    let back = [(1.0, 0.0), (1.0, 2.0), (1.0, 1.0)];
    assert_invalid(&build(&back, TAU), "profile must be a simple polygon");
    let around = [(1.0, 0.0), (2.0, 1.0), (0.5, 2.0), (1.0, 3.0)];
    assert_invalid(
        &build(&around, TAU),
        "the side from point 1 to point 2 meets the side from point 3 back to point 0, \
         which closes the profile",
    );
    assert_invalid(&build(&[(1.0, 2.0), (1.0, f64::NAN)], TAU), "finite");
    assert_invalid(&build(&[(1.0, 2.0), (f64::NAN, 1.0)], TAU), "finite");
    assert_invalid(&build(&[(1.0, 0.0), (1.0, 1.0)], f64::NAN), "angle");
    assert_invalid(&build(&[(1.0, 0.0), (1.0, 1.0)], 6.3), "angle");
}

// ── Closing a sweep that comes round ─────────────────────────────────────────

#[test]
fn an_elbow_is_a_torus_near_a_full_turn_and_a_capped_bend_below() {
    let mut seen = [false; 2];
    for (tube, bend) in [(0.5, 2.0), (1.999, 2.0), (1e-4, 3e-4), (20.0, 1e4)] {
        for short in [
            0.0,
            1e-15,
            1e-12,
            1e-10,
            1e-9,
            1e-8,
            1e-7,
            1e-6,
            1e-5,
            3e-5,
            5e-5,
            7e-5,
            1e-4,
            1e-3,
            0.01,
            0.1,
            1.0,
            PI,
            6.0,
            TAU - 1e-4,
            TAU - 1e-9,
        ] {
            let angle = TAU - short;
            let what = format!("tube {tube}, bend {bend}, {short} short of a turn");
            let elbow = Elbow {
                tube_radius: tube,
                bend_radius: bend,
                tube_segments: 16,
                arc_segments: 24,
                ..Elbow::default()
            }
            .with_bend_angle(Angle::from_base(angle));
            let solid = audit(&elbow.build().unwrap(), &what);
            // The outermost points come back to within 1e-4, and to within
            // 1e-4 of their distance from the axis.
            let gap = short * (tube + bend);
            let is_ring = gap <= 1e-4_f64.min(1e-4 * (tube + bend));
            assert_eq!(solid.euler, if is_ring { 0 } else { 2 }, "{what}");
            seen[usize::from(is_ring)] = true;
            let section = tube * tube * 8.0 * (TAU / 16.0).sin();
            let exact = section * bend * angle * inscribed(angle, 24);
            // A ring is closed over the gap, and a thin slice of a large bend is
            // the difference of large numbers.
            let slack = if is_ring { short / angle } else { 0.0 };
            assert_close(solid.volume, exact, slack + 1e-12 + 1e-14 / angle, &what);
        }
    }
    assert_eq!(seen, [true; 2]);
}

#[test]
fn a_revolution_sweep_is_a_ring_near_a_full_turn_and_a_wedge_below() {
    let ring = [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0)];
    for (short, euler) in [
        (0.0, 0),
        (1e-10, 0),
        (1e-6, 0),
        (4e-5, 0),
        // The inner wall comes back to within 1e-4 and the outer does not.
        (7e-5, 2),
        (1.1e-4, 2),
        (1e-2, 2),
    ] {
        let sweep = RevolutionSweep {
            profile: ring.to_vec(),
            segments: 16,
            ..RevolutionSweep::default()
        }
        .with_angle(Angle::from_base(TAU - short));
        let solid = audit(&sweep.build().unwrap(), &format!("{short} short of a turn"));
        assert_eq!(solid.euler, euler, "{short} short of a turn");
        let exact = 1.5 * (TAU - short) * inscribed(TAU - short, 16);
        assert_close(solid.volume, exact, 1e-5, "ring");
    }
}

#[test]
fn an_elbow_refuses_steps_of_half_a_turn_and_angles_that_are_no_number() {
    let elbow = |bend_angle: f64, arc_segments: usize| {
        Elbow {
            arc_segments,
            ..Elbow::default()
        }
        .with_bend_angle(Angle::from_base(bend_angle))
        .build()
    };
    for (angle, segments) in [(TAU, 1), (TAU, 2), (TAU - 1e-6, 2), (PI, 1), (4.0, 1)] {
        assert_invalid(&elbow(angle, segments), "arc_segments");
    }
    for (angle, segments, euler) in [(TAU, 3, 0), (3.1, 1, 2), (4.0, 2, 2)] {
        let solid = audit(&elbow(angle, segments).unwrap(), "coarse elbow");
        assert_eq!(solid.euler, euler);
        assert!(solid.volume > 0.0);
    }
    assert_invalid(&elbow(f64::NAN, 24), "bend_angle");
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

#[test]
fn a_helix_sweep_of_any_length_has_a_section_at_both_ends() {
    for turns in [1e-6, 1e-3, 0.01, 0.015, 0.2, 0.5, 1.0, 2.75] {
        let helix = HelixSweep {
            turns,
            ..HelixSweep::default()
        };
        let mesh = helix.build().unwrap();
        let solid = audit(&mesh, &format!("{turns} turns"));
        assert_eq!(solid.euler, 2);
        // Never coarser than asked for, nor finer by a whole segment.
        let rings = (mesh.vertex_count() - 2) / 16;
        let steps = f64::from(u32::try_from(rings).unwrap()) - 1.0;
        assert!(steps >= 32.0 * turns && steps < 32.0 * turns + 1.0);
        let section = 0.09 * 8.0 * (TAU / 16.0).sin();
        let length = turns * (TAU * 2.0).hypot(1.0);
        assert_close(solid.volume, section * length, 7e-3, "helix");
    }
}

#[test]
fn a_helix_sweep_converges_to_section_times_arc_length() {
    let error = |level: usize| {
        let helix = HelixSweep {
            tube_segments: 16 << level,
            arc_segments_per_turn: 32 << level,
            turns: 1.75,
            ..HelixSweep::default()
        };
        let solid = audit(&helix.build().unwrap(), "helix");
        let exact = PI * 0.09 * 1.75 * (TAU * 2.0).hypot(1.0);
        1.0 - solid.volume / exact
    };
    let errors = [0, 1, 2].map(error);
    for pair in errors.windows(2) {
        assert!((pair[0] / pair[1] - 4.0).abs() < 0.1, "{errors:?}");
    }
}

#[test]
fn a_helix_sweep_refuses_turns_that_run_into_each_other() {
    let coil = |tube_radius: f64, pitch: f64, turns: f64| {
        HelixSweep {
            tube_radius,
            pitch,
            turns,
            ..HelixSweep::default()
        }
        .build()
    };
    for tube in [0.01, 0.3, 1.0, 1.9] {
        // The pitch at which the sampled clearance equals the tube radius.
        let (mut low, mut high) = (tube, 4.0 * tube);
        for _ in 0..40 {
            let middle = f64::midpoint(low, high);
            if half_clearance(2.0, middle) < tube {
                low = middle;
            } else {
                high = middle;
            }
        }
        assert_invalid(&coil(tube, low * (1.0 - 1e-6), 2.0), "pitch");
        assert_invalid(&coil(tube, low * (1.0 - 1e-6), 1.0), "pitch");
        assert_invalid(&coil(tube, low / 10.0, 2.0), "pitch");
        let solid = audit(&coil(tube, high * (1.0 + 1e-6), 2.0).unwrap(), "tight coil");
        assert_eq!(solid.euler, 2);
    }
    // Less than a turn does not come back over itself, at any pitch.
    for (pitch, turns) in [(0.5, 0.5), (0.1, 0.9), (1e-3, 0.99)] {
        assert_eq!(audit(&coil(0.3, pitch, turns).unwrap(), "arc").euler, 2);
    }
    // Unless its end leans over its start. The two sections of this one meet in
    // a line that passes both centres at a distance of 1.75.
    assert_eq!(audit(&coil(1.7, 1.2, 0.95).unwrap(), "arc").euler, 2);
    assert_invalid(&coil(1.8, 1.2, 0.95), "pitch");
}

#[test]
fn a_helix_sweep_refuses_numbers_that_are_not_finite() {
    for bad in [f64::NAN, f64::INFINITY] {
        for helix in [
            HelixSweep {
                coil_radius: bad,
                ..HelixSweep::default()
            },
            HelixSweep {
                tube_radius: bad,
                ..HelixSweep::default()
            },
            HelixSweep {
                pitch: bad,
                ..HelixSweep::default()
            },
            HelixSweep {
                turns: bad,
                ..HelixSweep::default()
            },
        ] {
            assert_invalid(&helix.build(), "must be");
        }
    }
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

#[test]
fn a_rounded_cube_is_sound_up_to_the_largest_radius() {
    for (size, radius) in [
        ([2.0, 2.0, 2.0], 1.0),
        ([2.0, 1.0, 1.0], 0.5),
        ([1.0, 2.0, 1.0], 0.5),
        ([1.0, 1.0, 2.0], 0.5),
        ([1.0, 2.0, 3.0], 0.5),
        ([2.0, 1.0, 3.0], 0.5),
        ([3.0, 2.0, 1.0], 0.5),
        ([2.0, 2.0, 2.0], 0.99997),
        ([2.0, 2.0, 2.0], 0.9999),
        ([2.0, 2.0, 2.0], 0.2),
        ([4.0, 3.0, 2.0], 0.5),
        ([0.3, 0.7, 1.1], 0.15),
        ([2e-5, 4e-5, 3e-5], 1e-5),
    ] {
        for origin in [[0.0; 3], [1e3, -7e2, 0.1], [1e6, 1e6, -1e6]] {
            for corner_segments in [1, 2, 5] {
                let what = format!("{size:?} r {radius} at {origin:?}, {corner_segments} segments");
                let cube = RoundedCube {
                    origin: Point3::new(origin[0], origin[1], origin[2]),
                    width: size[0],
                    height: size[1],
                    depth: size[2],
                    corner_radius: radius,
                    corner_segments,
                };
                let mesh = cube.build().unwrap();
                let solid = audit(&mesh, &what);
                assert_eq!(solid.euler, 2, "{what}");
                assert!(solid.volume < rounded_volume(size, radius), "{what}");
                // A cube of the largest radius with one segment is an octahedron.
                assert!(solid.volume > 0.16 * size.iter().product::<f64>(), "{what}");
                let bounds = mesh.bounding_box();
                let extent: Vector3<f64> = bounds.max - bounds.min;
                for (axis, side) in size.into_iter().enumerate() {
                    let rounding = 4.0 * f64::EPSILON * origin[axis].abs().max(side);
                    assert!(
                        (extent[axis] - side).abs() <= rounding,
                        "{what}: axis {axis}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_rounded_cube_converges_to_the_volume_of_a_rounded_box() {
    for (size, radius) in [
        ([2.0, 2.0, 2.0], 1.0),
        ([2.0, 1.0, 1.0], 0.5),
        ([3.0, 2.0, 1.0], 0.5),
        ([4.0, 3.0, 2.0], 0.5),
    ] {
        let error = |corner_segments: usize| {
            let cube = RoundedCube {
                width: size[0],
                height: size[1],
                depth: size[2],
                corner_radius: radius,
                corner_segments,
                ..RoundedCube::default()
            };
            let solid = audit(&cube.build().unwrap(), "rounded cube");
            rounded_volume(size, radius) - solid.volume
        };
        let errors = [4, 8, 16, 32].map(error);
        for pair in errors.windows(2) {
            assert!((pair[0] / pair[1] - 4.0).abs() < 0.1, "{errors:?}");
        }
    }
}

#[test]
fn a_rounded_cube_refuses_numbers_that_are_not_finite() {
    let cube = RoundedCube::default();
    for bad in [f64::NAN, f64::INFINITY] {
        for cube in [
            RoundedCube {
                width: bad,
                ..cube.clone()
            },
            RoundedCube {
                corner_radius: bad,
                ..cube.clone()
            },
            RoundedCube {
                origin: Point3::new(0.0, bad, 0.0),
                ..cube.clone()
            },
        ] {
            assert!(matches!(cube.build(), Err(PrimitiveError::InvalidParam(_))));
        }
    }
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    #[test]
    fn a_loop_of_grid_points_is_swept_if_and_only_if_it_is_simple(
        points in prop::collection::vec((0_i64..5, 0_i64..5), 3..9),
        angle in 0.1_f64..6.0,
    ) {
        // The last point of a revolution may repeat the first.
        prop_assume!(points[0] != points[points.len() - 1]);
        let real = |i: i64| f64::from(i32::try_from(i).unwrap());
        let profile: Vec<_> = points.iter().map(|&(x, y)| (real(x), real(y))).collect();
        let prism = LinearSweep {
            profile: profile.iter().map(|&(x, z)| LinearSweep::pt(x, z)).collect(),
            height: 1.0,
        }
        .build();
        let turn = |angle: f64| {
            RevolutionSweep { profile: profile.clone(), segments: 5, ..RevolutionSweep::default() }.with_angle(Angle::from_base(angle)).build()
        };
        if !is_simple(&points) {
            assert_invalid(&prism, "profile must be a simple polygon");
            let (first, last) = (profile[0], profile[profile.len() - 1]);
            if !is_straight(&points) {
                assert_invalid(&turn(TAU), "profile must be a simple polygon");
            } else if first.1.to_bits() == last.1.to_bits() || first.0.max(last.0) == 0.0 {
                assert_invalid(&turn(TAU), "encloses no area");
            } else {
                // A wall, and the frustum between it and the axis.
                let square = first.0 * first.0 + first.0 * last.0 + last.0 * last.0;
                let moment = square * (last.1 - first.1).abs() / 6.0;
                for angle in [TAU, angle] {
                    let solid = audit(&turn(angle).unwrap(), "wall");
                    prop_assert_eq!(solid.euler, 2);
                    assert_close(solid.volume, moment * angle * inscribed(angle, 5), 1e-12, "wall");
                }
            }
            return Ok(());
        }

        let mut upright = profile.clone();
        if area_and_moment(&profile).0 > 0.0 {
            check_prism(&profile, 1.0, "grid");
        } else {
            assert_invalid(&prism, "signed area must be > 0");
            upright.reverse();
        }
        // Each stretch from the axis to the axis starts with one side that
        // leaves it.
        let stretches: i64 = points
            .iter()
            .zip(points.iter().cycle().skip(1))
            .map(|(from, to)| i64::from(from.0 == 0 && to.0 > 0))
            .sum();
        let moment = area_and_moment(&upright).1;
        for (angle, euler) in [(TAU, 2 * stretches), (angle, 2)] {
            let solid = audit(&turn(angle).unwrap(), "grid");
            prop_assert_eq!(solid.euler, euler);
            assert_close(solid.volume, moment * angle * inscribed(angle, 5), 1e-12, "grid");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn sweeps_of_any_star_are_sound(
        radii in prop::collection::vec(0.05_f64..1.0, 3..40),
        start in any::<prop::sample::Index>(),
        away in 1.0_f64..3.0,
        height in 1e-3_f64..10.0,
        turn in (1e-3_f64..TAU, 3_usize..20),
        way in any::<(bool, bool)>(),
    ) {
        let mut profile = star(&radii);
        profile.rotate_left(start.index(radii.len()));
        check_prism(&profile, height, "star");
        let ring = shifted(&profile, 1.0, (away, 0.0));
        check_turn(&ring, 0, turn, way, "star");
        check_turn(&ring, 0, (TAU, turn.1), way, "star");
    }
}
