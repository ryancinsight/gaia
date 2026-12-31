//! Refinement checks shared by the constrained Delaunay tests.

use super::*;

/// Check a refined mesh: [`check_cdt`], no encroached segment, and no triangle
/// above the ratio bound but those across a small input angle. Returns the
/// number of the latter.
pub(super) fn check_refined(
    name: &str,
    refiner: &RuppertRefiner,
    segments: &[Edge],
    area: f64,
    bound: f64,
) -> usize {
    let cdt = refiner.cdt();
    let dt = cdt.triangulation();
    check_cdt(name, cdt, segments, area);
    assert_eq!(refiner.unrefined_triangles(), 0, "{name}");
    for &(a, b) in cdt.constrained_edges() {
        assert!(!is_encroached(dt, a, b), "{name}: ({a}, {b}) is encroached");
    }

    let mut across_small_angles = 0;
    for (tid, tri) in dt.interior_triangles() {
        let lengths = [0, 1, 2].map(|edge| {
            let (a, b) = tri.edge_vertices(edge);
            (dt.vertex(a).dist(dt.vertex(b)), a, b)
        });
        let double = double_area(&tri.vertices.map(|v| *dt.vertex(v)));
        let radius = lengths.iter().map(|l| l.0).product::<f64>() / (2.0 * double);
        let &(shortest, p, q) = lengths.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        if radius / shortest <= bound * (1.0 + 1e-9) {
            continue;
        }
        // Allowed only between points at the same distance from a common
        // endpoint of two segments that meet there at less than 60°.
        let ends = [p, q].map(|v| {
            let segment = segments
                .iter()
                .find(|&&(a, b)| v != a && v != b && cdt.segment_through(v) == Some(sorted(a, b)));
            segment.unwrap_or_else(|| panic!("{name}: {tid} has ratio {}", radius / shortest))
        });
        let ((a, b), (c, d)) = (*ends[0], *ends[1]);
        let apex = if a == c || a == d { a } else { b };
        assert!(apex == c || apex == d, "{name}: {tid} spans no input angle");
        let far = |(a, b): Edge| *dt.vertex(if a == apex { b } else { a });
        assert!(
            angle_between(dt.vertex(apex), &far((a, b)), &far((c, d))) < 60.0,
            "{name}: {tid} spans a large input angle"
        );
        let [r, s] = [p, q].map(|v| dt.vertex(apex).dist(dt.vertex(v)));
        assert!((r - s).abs() <= 1e-3 * r, "{name}: {tid} joins two shells");
        across_small_angles += 1;
    }
    across_small_angles
}

/// The angle at `apex` between the directions to `a` and `b`, in degrees.
pub(super) fn angle_between(apex: &PslgVertex, a: &PslgVertex, b: &PslgVertex) -> f64 {
    let (u, v) = ((a.x - apex.x, a.y - apex.y), (b.x - apex.x, b.y - apex.y));
    let cross = u.0 * v.1 - u.1 * v.0;
    let dot = u.0 * v.0 + u.1 * v.1;
    cross.abs().atan2(dot).to_degrees()
}

/// Refinement ends on its own, far below this. It is there to make a failure
/// quick.
pub(super) const STEINER_LIMIT: usize = 20_000;

pub(super) fn refined(name: &str, domain: &Domain, bound: f64) -> (RuppertRefiner, usize) {
    let mut refiner = RuppertRefiner::new(Cdt::from_pslg(&domain.pslg));
    refiner.set_max_ratio(bound);
    refiner.set_max_steiner(STEINER_LIMIT);
    let steiner = refiner.refine();
    assert!(steiner < STEINER_LIMIT, "{name}: does not terminate");
    let segments = segments_of(&domain.pslg);
    let exempt = check_refined(name, &refiner, &segments, domain.area, bound);
    (refiner, exempt)
}

/// An outline `(0, 0), (1, 0), length·(cos, sin)(angle)` in degrees.
pub(super) fn wedge(angle: f64, length: f64) -> Domain {
    let (sin, cos) = angle.to_radians().sin_cos();
    let points = [(0.0, 0.0), (1.0, 0.0), (length * cos, length * sin)];
    Domain {
        area: 0.5 * double_area(&points.map(PslgVertex::from)),
        pslg: pslg_from(&points, &[(0, 1), (1, 2), (2, 0)]),
    }
}
