//! Continuation of the `constrained_delaunay_tests.rs` tests, split to keep each file under the size budget.

use super::*;

#[test]
#[should_panic(expected = "segment (v0, v2) misses (v0, v2)")]
fn check_notices_a_missing_segment() {
    let Domain { pslg, area } = square_with_two_vertices();
    let mut segments = segments_of(&pslg);
    segments.push((PslgVertexId::new(0), PslgVertexId::new(2)));
    check_cdt("test", &Cdt::from_pslg(&pslg), &segments, area);
}

#[test]
#[should_panic(expected = "constrained edges off the segments")]
fn check_notices_an_extra_constraint() {
    let Domain { pslg, area } = square_with_two_vertices();
    let segments = segments_of(&pslg);
    check_cdt("test", &Cdt::from_pslg(&pslg), &segments[1..], area);
}

#[test]
#[should_panic(expected = "is inside the circle of")]
fn check_notices_a_triangle_that_is_not_delaunay() {
    let Domain { pslg, area } = square_with_two_vertices();
    let mut cdt = Cdt::from_pslg(&pslg);
    // The mesh has the edge from corner 0 to vertex 5. With that vertex near
    // the top, the edge from corner 3 to vertex 4 has to take its place.
    cdt.triangulation_mut().vertices[5] = PslgVertex::new(0.5, 0.95);
    check_cdt("test", &cdt, &segments_of(&pslg), area);
}

#[test]
#[should_panic(expected = "instead of 0.9")]
fn check_notices_a_wrong_area() {
    let Domain { pslg, .. } = square_with_two_vertices();
    check_cdt("test", &Cdt::from_pslg(&pslg), &segments_of(&pslg), 0.9);
}

// ── Reported cases ───────────────────────────────────────────────────────────

/// Hull triangles with a circumradius far beyond the extent of the input.
/// Reference: `scipy.spatial.Delaunay` finds three triangles and area 2 for
/// each `depth` (gaia#299).
#[test]
fn flat_hull_triangles_are_kept() {
    for depth in [0.1, 0.01, 0.001, 1e-9, 1e-300] {
        let pslg = pslg_from(&[(-1.0, 0.0), (0.0, -depth), (1.0, 0.0), (0.0, -2.0)], &[]);
        let cdt = Cdt::from_pslg(&pslg);
        assert_eq!(cdt.triangulation().triangle_count(), 3, "depth {depth}");
        check_cdt(&format!("depth {depth}"), &cdt, &[], 2.0);
    }

    let square_and_dent = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.001)];
    let corners: Vec<_> = (0..4).map(PslgVertexId::new).collect();
    let points = DelaunayTriangulation::from_points(&square_and_dent);
    let cdt = Cdt::from_pslg(&pslg_from(&square_and_dent, &[]));
    for dt in [&points, cdt.triangulation()] {
        let mut hull = dt.convex_hull_vertices();
        hull.sort_unstable();
        assert_eq!(hull, corners);
    }
}

/// The segment that main reported as constrained without having it (gaia#301).
#[test]
fn segment_across_queued_flips_is_recovered() {
    let points = [
        (0.0, 0.5),
        (1.0, 0.5),
        (0.52, 0.81),
        (0.96, 0.29),
        (0.77, 0.7),
        (0.66, 0.11),
    ];
    check_hull("gaia#301", &pslg_from(&points, &[(0, 1)]));
}

/// A square with a square hole and a vertex on one side of the hole.
/// Reference: Triangle `-p` gives 9 triangles and area 12 (gaia#305).
#[test]
fn vertex_on_a_segment_splits_it() {
    let points = [
        (0.0, 0.0),
        (4.0, 0.0),
        (4.0, 4.0),
        (0.0, 4.0),
        (1.0, 1.0),
        (3.0, 1.0),
        (3.0, 3.0),
        (1.0, 3.0),
        (2.0, 1.0),
    ];
    let segments: Vec<_> = closed_loop(0..4).chain(closed_loop(4..8)).collect();
    let mut pslg = pslg_from(&points, &segments);
    pslg.add_hole(2.0, 2.0);
    let cdt = check_domain("gaia#305", &Domain { pslg, area: 12.0 });
    assert_eq!(cdt.triangulation().triangle_count(), 9);

    let v = PslgVertexId::new;
    assert!(cdt.is_constrained(v(4), v(8)) && cdt.is_constrained(v(8), v(5)));
    assert!(!cdt.is_constrained(v(4), v(5)), "not an edge of the mesh");
    assert_eq!(cdt.segment_of(v(5), v(8)), Some((v(4), v(5))));
    assert_eq!(cdt.segment_of(v(4), v(5)), None);
}

/// An L-shape of area 3. References: Triangle `-p` gives 4 triangles, and 5
/// with area 3.5 if it keeps the convex hull (`-pc`) (gaia#310).
#[test]
fn notch_of_a_concave_outline_is_not_meshed() {
    let points = [
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 1.0),
        (1.0, 1.0),
        (1.0, 2.0),
        (0.0, 2.0),
    ];
    let outline: Vec<_> = closed_loop(0..6).collect();
    let pslg = pslg_from(&points, &outline);
    let inside = Cdt::from_pslg(&pslg);
    assert_eq!(inside.triangulation().triangle_count(), 4);
    check_cdt("L", &inside, &segments_of(&pslg), 3.0);
    let hull = Cdt::try_from_pslg_in(&pslg, CdtDomain::ConvexHull).unwrap();
    assert_eq!(hull.triangulation().triangle_count(), 5);
    check_cdt("hull of the L", &hull, &segments_of(&pslg), 3.5);

    // Without its last side the outline encloses nothing.
    let open = pslg_from(&points, &outline[..5]);
    let cdt = Cdt::from_pslg(&open);
    check_cdt("open L", &cdt, &segments_of(&open), 3.5);
}

/// Outlines inside a hole and outside of each other are separate parts of the
/// domain, and segments that are not part of it are not constrained edges.
#[test]
fn islands_and_removed_segments() {
    let square = |centre: f64, half: f64| {
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, y)| (centre + half * x, half * y))
    };
    let mut points = square(0.0, 4.0).to_vec();
    points.extend(square(0.0, 3.0));
    points.extend(square(0.0, 1.0));
    points.extend(square(10.0, 2.0));
    points.extend([(-2.5, -2.0), (-2.0, 2.0), (6.0, 0.0), (7.0, 1.0)]);
    let mut segments: Vec<_> = (0..4).flat_map(|i| closed_loop(4 * i..4 * i + 4)).collect();
    segments.extend([(16, 17), (18, 19)]);
    let mut pslg = pslg_from(&points, &segments);
    pslg.add_hole(2.0, 0.0);
    let cdt = Cdt::from_pslg(&pslg);
    check_cdt(
        "islands",
        &cdt,
        &segments_of(&pslg)[..16],
        (64.0 - 36.0) + 4.0 + 16.0,
    );
}

/// Input without a triangle gives an empty mesh, which refinement leaves alone.
#[test]
fn input_without_area_is_empty() {
    let line: Vec<_> = (0..5).map(|i| (f64::from(i), 2.0 * f64::from(i))).collect();
    for (points, segments) in [
        (&line[..0], &[][..]),
        (&line[..1], &[]),
        (&line[..2], &[(0, 1)]),
        (&line[..], &[(0, 1), (4, 1)]),
    ] {
        let mut pslg = pslg_from(points, segments);
        pslg.add_hole(1.0, 1.0);
        for domain in [CdtDomain::Enclosed, CdtDomain::ConvexHull] {
            let cdt = Cdt::try_from_pslg_in(&pslg, domain).unwrap();
            assert_eq!(cdt.triangulation().triangle_count_raw(), 0);
            assert!(cdt.constrained_edges().is_empty());
            assert!(cdt.triangulation().convex_hull_vertices().is_empty());
            let mut refiner = RuppertRefiner::new(cdt);
            assert_eq!(refiner.refine(), 0);
            assert_eq!(refiner.unrefined_triangles(), 0);
        }
    }
}

/// A pentagon with a reflex notch, from which refinement used to flip two
/// sides away (gaia#320), and a hexagon where it used to stop at a ratio of
/// 1.985 (gaia#324). Triangle `-pq20.7` meets the bound with 9 and 11 vertices.
#[test]
fn refinement_keeps_segments_and_meets_the_bound() {
    let pentagon = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (2.0, 0.3), (0.0, 3.0)];
    let hexagon = [
        (0.187, 0.779),
        (0.169, 0.774),
        (-0.398, -0.756),
        (-0.156, -0.894),
        (0.531, -0.397),
        (0.71, -0.011),
    ];
    for (name, points, triangle) in [
        ("gaia#320", &pentagon[..], 9),
        ("gaia#324", &hexagon[..], 11),
    ] {
        let corners: Vec<PslgVertex> = points.iter().map(|&p| p.into()).collect();
        let outline: Vec<_> = closed_loop(0..points.len()).collect();
        let domain = Domain {
            pslg: pslg_from(points, &outline),
            area: 0.5 * double_area(&corners),
        };
        let (refiner, exempt) = refined(name, &domain, SQRT_2);
        assert_eq!(exempt, 0, "{name}: no input angle is below 35°");
        let steiner = refiner.steiner_count();
        assert!(
            steiner <= 2 * triangle,
            "{name}: {steiner} vertices, Triangle needs {triangle}"
        );
    }
}

#[test]
fn random_segments_between_random_points() {
    let mut rng = StdRng::seed_from_u64(301);
    for round in 0..60 {
        let count = rng.random_range(3..60);
        let scale = random_scale(&mut rng);
        let pslg = random_graph(&mut rng, count, 4 * count, |rng| {
            (rng.random::<f64>() * scale, rng.random::<f64>() * scale)
        });
        check_hull(&format!("round {round}, scale {scale}"), &pslg);
    }
}

/// Small integer coordinates make vertices on segments, cocircular points and
/// collinear hull points the rule.
#[test]
fn random_segments_between_lattice_points() {
    let mut rng = StdRng::seed_from_u64(305);
    for round in 0..80 {
        let side: u32 = rng.random_range(3..9);
        let count = rng.random_range(4..=(side * side) as usize);
        let scale = random_scale(&mut rng);
        let pslg = random_graph(&mut rng, count, 3 * count, |rng| {
            let mut coordinate = || f64::from(rng.random_range(0..side)) * scale;
            (coordinate(), coordinate())
        });
        check_hull(&format!("round {round}, scale {scale}"), &pslg);
    }
}

/// Vertices a few ulps from a line that many segments follow.
#[test]
fn random_segments_between_nearly_collinear_points() {
    let mut rng = StdRng::seed_from_u64(329);
    for round in 0..40 {
        let count = rng.random_range(4..40);
        let slope = rng.random::<f64>();
        // The validation tolerance is 128 ulps of the coordinates.
        let ulps = f64::from(rng.random_range(1_u32..2000)) * f64::EPSILON;
        let pslg = random_graph(&mut rng, count, 4 * count, |rng| {
            let x = f64::from(rng.random_range(0_u32..40)) / 8.0;
            let offset = f64::from(rng.random_range(-3..=3)) * ulps;
            (x, slope * x + offset)
        });
        if pslg.validate().is_ok() {
            check_hull(&format!("round {round}"), &pslg);
        }
    }
}

#[test]
fn random_concave_domains_with_holes() {
    let mut rng = StdRng::seed_from_u64(310);
    for round in 0..60 {
        let scale = random_scale(&mut rng);
        let domain = random_domain(&mut rng, scale);
        check_domain(&format!("round {round}, scale {scale}"), &domain);
    }
}

/// Holes that touch each other and the outline at their corners, so that the
/// triangles at most vertices form two separate fans.
#[test]
fn checkerboard_of_touching_holes() {
    let side = 6_u32;
    let index = |i: u32, j: u32| (i * (side + 1) + j) as usize;
    let mut points = Vec::new();
    for i in 0..=side {
        for j in 0..=side {
            points.push((f64::from(i), f64::from(j)));
        }
    }
    let mut segments = Vec::new();
    for i in 0..side {
        for j in 0..=side {
            segments.push((index(i, j), index(i + 1, j)));
            segments.push((index(j, i), index(j, i + 1)));
        }
    }
    let mut pslg = pslg_from(&points, &segments);
    for i in 0..side {
        for j in (i % 2..side).step_by(2) {
            pslg.add_hole(f64::from(i) + 0.4, f64::from(j) + 0.3);
        }
    }
    let area = f64::from(side * side) / 2.0;

    // The outline of a removed corner square is outside the domain.
    let kept: Vec<Edge> = {
        let cdt = Cdt::from_pslg(&pslg);
        segments_of(&pslg)
            .into_iter()
            .filter(|&(a, b)| cdt.is_constrained(a, b))
            .collect()
    };
    assert_eq!(
        kept.len(),
        18 * 4,
        "each kept square has its own four sides"
    );
    let cdt = Cdt::from_pslg(&pslg);
    check_cdt("checkerboard", &cdt, &kept, area);

    // Every star is complete, also where a fan walk reaches only one part.
    let dt = cdt.triangulation();
    for v in dt.real_vertices() {
        let expected = dt
            .interior_triangles()
            .filter(|(_, t)| t.contains_vertex(v))
            .count();
        assert_eq!(dt.triangles_around_vertex(v).len(), expected, "{v}");
    }

    let mut refiner = RuppertRefiner::new(cdt);
    refiner.set_max_area(0.05);
    refiner.refine();
    check_refined("checkerboard", &refiner, &kept, area, SQRT_2);
}

#[test]
fn refinement_of_random_domains() {
    let mut rng = StdRng::seed_from_u64(324);
    for round in 0..40 {
        let scale = random_scale(&mut rng);
        let domain = random_domain(&mut rng, scale);
        refined(&format!("round {round}, scale {scale}"), &domain, SQRT_2);
    }
}

#[test]
fn refinement_ends_at_small_input_angles() {
    for angle in [59.0, 45.0, 44.0, 30.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5] {
        for length in [1.0, 1.1, 1.9, 0.3, 0.031] {
            let name = format!("angle {angle}, length {length}");
            refined(&name, &wedge(angle, length), SQRT_2);
        }
    }
}

/// Many segments that meet in one vertex at 7.5° to each other, inside a
/// square.
#[test]
fn refinement_ends_at_a_fan_of_segments() {
    let mut points = vec![
        (-2.0, -2.0),
        (2.0, -2.0),
        (2.0, 2.0),
        (-2.0, 2.0),
        (0.0, 0.0),
    ];
    let mut segments: Vec<_> = closed_loop(0..4).collect();
    for i in 0..48 {
        let angle = std::f64::consts::TAU * f64::from(i) / 48.0;
        let length = 0.7 + 0.02 * f64::from(i);
        segments.push((4, points.len()));
        points.push((length * angle.cos(), length * angle.sin()));
    }
    let domain = Domain {
        pslg: pslg_from(&points, &segments),
        area: 16.0,
    };
    let (_, exempt) = refined("fan", &domain, SQRT_2);
    assert!(exempt > 0, "the fan has angles below the bound");
}
