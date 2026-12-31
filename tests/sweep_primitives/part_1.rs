//! Continuation of the `sweep_primitives.rs` tests, split to keep each file under the size budget.

use super::*;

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
