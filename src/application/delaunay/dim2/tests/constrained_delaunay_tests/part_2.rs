//! Continuation of the `constrained_delaunay_tests.rs` tests, split to keep each file under the size budget.

use super::*;

/// Scaling by a power of two is exact in `f64`, so refinement has to make the
/// same decisions and place the same vertices at any such scale (gaia#308).
#[test]
fn refinement_is_scale_invariant() {
    let mut rng = StdRng::seed_from_u64(308);
    let reference = random_domain(&mut rng, 1.0);
    let (at_unit_scale, _) = refined("unit scale", &reference, SQRT_2);
    assert!(at_unit_scale.steiner_count() > 0);
    for exponent in [-300, -40, -24, 20, 300] {
        let scale = 2.0_f64.powi(exponent);
        let mut pslg = Pslg::new();
        for v in reference.pslg.vertices() {
            pslg.add_vertex(v.x * scale, v.y * scale);
        }
        for s in reference.pslg.segments() {
            pslg.add_segment(s.start, s.end);
        }
        for h in reference.pslg.holes() {
            pslg.add_hole(h.x * scale, h.y * scale);
        }
        let mut refiner = RuppertRefiner::new(Cdt::from_pslg(&pslg));
        refiner.refine();
        let vertices = |refiner: &RuppertRefiner, scale: f64| -> Vec<PslgVertex> {
            let dt = refiner.cdt().triangulation();
            dt.real_vertices()
                .map(|v| *dt.vertex(v))
                .map(|v| PslgVertex::new(v.x * scale, v.y * scale))
                .collect()
        };
        assert_eq!(
            vertices(&refiner, 1.0),
            vertices(&at_unit_scale, scale),
            "2^{exponent}"
        );
    }
}

/// A domain that no segment bounds gets its hull edges as segments.
#[test]
fn refinement_bounds_an_open_domain() {
    let mut rng = StdRng::seed_from_u64(3);
    let pslg = random_graph(&mut rng, 30, 5, |rng| (rng.random(), rng.random()));
    let area = hull_area(pslg.vertices());
    let mut refiner = RuppertRefiner::new(Cdt::from_pslg(&pslg));
    refiner.refine();
    let cdt = refiner.cdt();
    let hull = pslg.vertices().len();
    let mut segments: Vec<Edge> = cdt
        .constrained_edges()
        .iter()
        .map(|&(a, b)| cdt.segment_of(a, b).unwrap())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    segments.sort_unstable();
    assert!(
        segments.iter().all(|s| s.1.idx() < hull),
        "input vertices only"
    );
    for (a, b) in segments_of(&pslg) {
        assert!(segments.contains(&sorted(a, b)));
    }
    check_refined("open domain", &refiner, &segments, area, SQRT_2);
}

/// The limit on Steiner points holds in both phases, and what it leaves
/// undone is reported.
#[test]
fn steiner_limit_is_reported() {
    let mut rng = StdRng::seed_from_u64(4);
    let domain = random_domain(&mut rng, 1.0);
    let (complete, _) = refined("complete", &domain, SQRT_2);
    let needed = complete.steiner_count();
    for limit in [0, 1, needed / 2, needed] {
        let mut refiner = RuppertRefiner::new(Cdt::from_pslg(&domain.pslg));
        refiner.set_max_steiner(limit);
        assert_eq!(refiner.refine(), limit);
        assert_eq!(refiner.unrefined_triangles() == 0, limit == needed);
        check_cdt(
            "limited",
            refiner.cdt(),
            &segments_of(&domain.pslg),
            domain.area,
        );
        // A second run picks up the work where the first one stopped.
        refiner.set_max_steiner(STEINER_LIMIT);
        refiner.refine();
        let segments = segments_of(&domain.pslg);
        check_refined("resumed", &refiner, &segments, domain.area, SQRT_2);
    }
}
