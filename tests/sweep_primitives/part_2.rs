//! Continuation of the `sweep_primitives.rs` tests, split to keep each file under the size budget.

use super::*;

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
