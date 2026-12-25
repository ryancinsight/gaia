//! The CDT and its refinement checked against the definitions.
//!
//! [`check_cdt`] takes nothing from the implementation but its output. It
//! verifies, by exhaustive search and on exact predicates, that
//!
//! 1. the triangles are counter-clockwise, meet edge to edge, and agree with
//!    their neighbours on adjacency and constraint flags;
//! 2. every PSLG segment is a chain of constrained edges between the vertices
//!    on it, and the set of constrained edges is exactly the set of flagged
//!    ones;
//! 3. no triangle has a vertex inside its circumcircle that is visible from
//!    its interior (the definition of Lee & Lin 1986);
//! 4. the areas of the triangles add up to that of the domain, which each test
//!    knows from the shoelace formula.
//!
//! [`check_refined`] adds the guarantees of Delaunay refinement. The reference
//! values that the issue tests quote come from Shewchuk's Triangle.

#![expect(
    clippy::many_single_char_names,
    reason = "standard vertex naming in geometric checks"
)]

use crate::application::delaunay::dim2::pslg::vertex::PslgVertex;
use crate::application::delaunay::dim2::refinement::encroachment::is_encroached;
use crate::application::delaunay::dim2::triangulation::adjacency::Adjacency;
use crate::application::delaunay::dim2::triangulation::bowyer_watson::DelaunayTriangulation;
use crate::application::delaunay::dim2::triangulation::triangle::GHOST_TRIANGLE;
use crate::application::delaunay::{Cdt, CdtDomain, Pslg, PslgVertexId, RuppertRefiner};
use crate::domain::geometry::predicates::{incircle, orient_2d, Orientation};
use hashbrown::{HashMap, HashSet};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::f64::consts::SQRT_2;

type Edge = (PslgVertexId, PslgVertexId);

fn sorted(a: PslgVertexId, b: PslgVertexId) -> Edge {
    (a.min(b), a.max(b))
}

fn side(a: &PslgVertex, b: &PslgVertex, p: &PslgVertex) -> Orientation {
    orient_2d(&a.to_point2(), &b.to_point2(), &p.to_point2())
}

/// Whether `p` lies on the closed segment `ab`.
fn on_segment(a: &PslgVertex, b: &PslgVertex, p: &PslgVertex) -> bool {
    side(a, b, p) == Orientation::Degenerate
        && (a.x.min(b.x)..=a.x.max(b.x)).contains(&p.x)
        && (a.y.min(b.y)..=a.y.max(b.y)).contains(&p.y)
}

/// Whether the closed segments `ab` and `cd` share a point.
fn segments_meet(a: &PslgVertex, b: &PslgVertex, c: &PslgVertex, d: &PslgVertex) -> bool {
    let (c_side, d_side) = (side(a, b, c), side(a, b, d));
    let (a_side, b_side) = (side(c, d, a), side(c, d, b));
    if [c_side, d_side, a_side, b_side].contains(&Orientation::Degenerate) {
        return on_segment(a, b, c)
            || on_segment(a, b, d)
            || on_segment(c, d, a)
            || on_segment(c, d, b);
    }
    c_side != d_side && a_side != b_side
}

/// Twice the signed area of a polygon (shoelace formula).
fn double_area(polygon: &[PslgVertex]) -> f64 {
    let origin = polygon[0];
    polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(a, b)| (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x))
        .sum()
}

/// The area of the convex hull of `points`, by gift wrapping.
fn hull_area(points: &[PslgVertex]) -> f64 {
    let leftmost = |a: &PslgVertex, b: &PslgVertex| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y));
    let start = *points.iter().min_by(|a, b| leftmost(a, b)).unwrap();
    let mut hull = vec![start];
    loop {
        let from = *hull.last().unwrap();
        let next = points
            .iter()
            .filter(|&&p| p != from)
            .copied()
            .reduce(|best, p| match side(&from, &best, &p) {
                Orientation::Negative => p,
                Orientation::Degenerate if from.dist_sq(&p) > from.dist_sq(&best) => p,
                _ => best,
            })
            .unwrap();
        if next == start {
            return 0.5 * double_area(&hull);
        }
        hull.push(next);
    }
}

fn mesh_area(cdt: &Cdt) -> f64 {
    let dt = cdt.triangulation();
    dt.interior_triangles()
        .map(|(_, t)| 0.5 * double_area(&t.vertices.map(|v| *dt.vertex(v))))
        .sum()
}

/// Check properties 1 to 4 of the module documentation.
///
/// `segments` are the segments that have to be in the mesh.
fn check_cdt(name: &str, cdt: &Cdt, segments: &[Edge], area: f64) {
    let dt = cdt.triangulation();
    let triangles: Vec<_> = dt.interior_triangles().collect();
    assert_eq!(
        triangles.len(),
        dt.triangle_count_raw(),
        "{name}: a CDT holds triangles of its domain only"
    );
    assert!(Adjacency::verify_symmetry(dt.triangles_slice()), "{name}");

    // 1. Each directed edge belongs to one triangle, and its reverse to the
    // neighbour recorded there.
    let mut owners = HashMap::new();
    for &(tid, tri) in &triangles {
        let [a, b, c] = tri.vertices.map(|v| *dt.vertex(v));
        assert_eq!(side(&a, &b, &c), Orientation::Positive, "{name}: {tid}");
        for edge in 0..3 {
            let owner = owners.insert(tri.edge_vertices(edge), (tid, tri.constrained[edge]));
            assert_eq!(owner, None, "{name}: overlapping triangles at {tid}");
        }
    }
    let mut flagged = HashSet::new();
    for &(tid, tri) in &triangles {
        for edge in 0..3 {
            let (a, b) = tri.edge_vertices(edge);
            match owners.get(&(b, a)) {
                Some(&(nbr, constrained)) => {
                    assert_eq!(tri.adj[edge], nbr, "{name}: neighbour of {tid}");
                    assert_eq!(tri.constrained[edge], constrained, "{name}: flag at {tid}");
                }
                None => assert_eq!(tri.adj[edge], GHOST_TRIANGLE, "{name}: {tid}"),
            }
            if tri.constrained[edge] {
                flagged.insert(sorted(a, b));
            }
        }
    }

    // 2. Segments.
    assert_eq!(&flagged, cdt.constrained_edges(), "{name}");
    let used: Vec<PslgVertexId> = triangles
        .iter()
        .flat_map(|(_, t)| t.vertices)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let mut covered = HashSet::new();
    for &(start, end) in segments {
        let (a, b) = (*dt.vertex(start), *dt.vertex(end));
        let mut on_it: Vec<_> = used
            .iter()
            .copied()
            .filter(|&v| {
                v == start
                    || v == end
                    || cdt.segment_through(v) == Some(sorted(start, end))
                    || on_segment(&a, &b, dt.vertex(v))
            })
            .collect();
        on_it.sort_by(|&u, &v| a.dist_sq(dt.vertex(u)).total_cmp(&a.dist_sq(dt.vertex(v))));
        assert_eq!((on_it[0], on_it[on_it.len() - 1]), (start, end), "{name}");
        for pair in on_it.windows(2) {
            assert!(
                cdt.is_constrained(pair[0], pair[1]),
                "{name}: segment ({start}, {end}) misses ({}, {})",
                pair[0],
                pair[1]
            );
            assert_eq!(cdt.segment_of(pair[0], pair[1]), Some(sorted(start, end)));
            covered.insert(sorted(pair[0], pair[1]));
        }
    }
    assert_eq!(
        covered, flagged,
        "{name}: constrained edges off the segments"
    );

    // 3. The constrained empty circle property.
    let walls: Vec<[PslgVertex; 2]> = flagged
        .iter()
        .map(|&(a, b)| [*dt.vertex(a), *dt.vertex(b)])
        .collect();
    for &(tid, tri) in &triangles {
        let corners = tri.vertices.map(|v| *dt.vertex(v));
        let [a, b, c] = corners.map(|v| v.to_point2());
        for &v in used.iter().filter(|v| !tri.vertices.contains(v)) {
            let point = *dt.vertex(v);
            if incircle(&a, &b, &c, &point.to_point2()) != Orientation::Positive {
                continue;
            }
            let visible = interior_points(&corners).into_iter().any(|from| {
                !walls.iter().any(|[p, q]| {
                    segments_meet(&from, &point, p, q) && !(*p == point || *q == point)
                })
            });
            assert!(
                !visible,
                "{name}: {v} is inside the circle of {tid} and visible"
            );
        }
    }
    assert!(dt.is_delaunay(), "{name}");

    // 4. Coverage. Both areas are sums of products of coordinates, whose
    // rounding matters for nearly collinear input only.
    let actual = mesh_area(cdt);
    let extent = used
        .iter()
        .map(|&v| dt.vertex(v))
        .fold(0.0, |m: f64, v| m.max(v.x.abs()).max(v.y.abs()));
    assert!(
        (actual - area).abs() <= 1e-9 * area + 1e-13 * extent * extent,
        "{name}: area {actual} instead of {area}"
    );
}

/// The centroid and points near the corners and edges of a triangle.
fn interior_points([a, b, c]: &[PslgVertex; 3]) -> Vec<PslgVertex> {
    [
        [1.0, 1.0, 1.0],
        [8.0, 1.0, 1.0],
        [1.0, 8.0, 1.0],
        [1.0, 1.0, 8.0],
        [1.0, 8.0, 8.0],
        [8.0, 1.0, 8.0],
        [8.0, 8.0, 1.0],
    ]
    .into_iter()
    .map(|[u, v, w]: [f64; 3]| {
        let sum = u + v + w;
        PslgVertex::new(
            (u * a.x + v * b.x + w * c.x) / sum,
            (u * a.y + v * b.y + w * c.y) / sum,
        )
    })
    // Rounding can put a point of a needle outside of it.
    .filter(|p| {
        [(a, b), (b, c), (c, a)]
            .into_iter()
            .all(|(from, to)| side(from, to, p) == Orientation::Positive)
    })
    .collect()
}

fn segments_of(pslg: &Pslg) -> Vec<Edge> {
    pslg.segments().iter().map(|s| (s.start, s.end)).collect()
}

fn pslg_from(points: &[(f64, f64)], segments: &[(usize, usize)]) -> Pslg {
    let mut pslg = Pslg::new();
    for &(x, y) in points {
        pslg.add_vertex(x, y);
    }
    for &(a, b) in segments {
        pslg.add_segment(PslgVertexId::from_usize(a), PslgVertexId::from_usize(b));
    }
    pslg
}

fn closed_loop(range: std::ops::Range<usize>) -> impl Iterator<Item = (usize, usize)> {
    let (start, len) = (range.start, range.len());
    range.map(move |i| (i, start + (i + 1 - start) % len))
}

// ── The checks themselves ────────────────────────────────────────────────────

/// A square whose vertices 0 to 3 are its corners, with vertex 4 close to the
/// bottom side and vertex 5 in the middle.
fn square_with_two_vertices() -> Domain {
    let points = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.1),
        (0.5, 0.6),
    ];
    let outline: Vec<_> = closed_loop(0..4).collect();
    Domain {
        pslg: pslg_from(&points, &outline),
        area: 1.0,
    }
}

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

// ── Random planar graphs ─────────────────────────────────────────────────────

/// `count` points from `sample` at distinct positions, and as many of `tries`
/// random segments between them as fit without meeting each other.
fn random_graph(
    rng: &mut StdRng,
    count: usize,
    tries: usize,
    mut sample: impl FnMut(&mut StdRng) -> (f64, f64),
) -> Pslg {
    let mut points: Vec<(f64, f64)> = Vec::new();
    while points.len() < count {
        let p = sample(rng);
        if !points.contains(&p) {
            points.push(p);
        }
    }
    let at = |i: usize| PslgVertex::from(points[i]);
    let mut segments: Vec<(usize, usize)> = Vec::new();
    for _ in 0..tries {
        let (a, b) = (rng.random_range(0..count), rng.random_range(0..count));
        let meets = |&(c, d): &(usize, usize)| {
            let shared = [a, b].iter().filter(|v| **v == c || **v == d).count();
            match shared {
                0 => segments_meet(&at(a), &at(b), &at(c), &at(d)),
                1 => {
                    let (joint, u) = if a == c || a == d { (a, b) } else { (b, a) };
                    let v = if joint == c { d } else { c };
                    on_segment(&at(joint), &at(u), &at(v)) || on_segment(&at(joint), &at(v), &at(u))
                }
                _ => true,
            }
        };
        if a != b && !segments.iter().any(meets) {
            segments.push((a, b));
        }
    }
    pslg_from(&points, &segments)
}

fn check_hull(name: &str, pslg: &Pslg) {
    assert_eq!(pslg.validate(), Ok(()), "{name}");
    let cdt = Cdt::try_from_pslg_in(pslg, CdtDomain::ConvexHull).unwrap();
    assert_eq!(
        cdt.triangulation().vertex_count(),
        pslg.vertex_count(),
        "{name}: recovering a segment adds no vertex"
    );
    let area = hull_area(pslg.vertices());
    if area == 0.0 {
        // All vertices on a line: there is no triangle to hold a segment.
        assert_eq!(cdt.triangulation().triangle_count(), 0, "{name}");
        return;
    }
    check_cdt(name, &cdt, &segments_of(pslg), area);
}

/// Powers of ten and of two between 1e-6 and 1e6. Scaling by a power of two
/// keeps collinear lattice points collinear, scaling by a power of ten leaves
/// them a rounding error apart.
fn random_scale(rng: &mut StdRng) -> f64 {
    if rng.random() {
        10.0_f64.powi(rng.random_range(-6..=6))
    } else {
        2.0_f64.powi(rng.random_range(-20..=20))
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

// ── Random polygons ──────────────────────────────────────────────────────────

/// A polygon that is star-shaped about `centre`, with `count` corners between
/// `inner` and `outer` away from it.
///
/// Neighbouring corners are at most 1.8 steps apart. Four corners or more leave
/// no gap of 180°, and ten or more keep the sides `inner·cos(33°)` away.
fn star_polygon(
    rng: &mut StdRng,
    centre: (f64, f64),
    (inner, outer): (f64, f64),
    count: usize,
) -> Vec<(f64, f64)> {
    assert!(count >= 4);
    let n = f64::from(u32::try_from(count).unwrap());
    (0..count)
        .map(|i| {
            let step = f64::from(u32::try_from(i).unwrap()) + 0.8 * rng.random::<f64>();
            let angle = std::f64::consts::TAU * step / n;
            let radius = inner + (outer - inner) * rng.random::<f64>();
            (
                centre.0 + radius * angle.cos(),
                centre.1 + radius * angle.sin(),
            )
        })
        .collect()
}

/// A PSLG and the area that its outline encloses, less its holes.
struct Domain {
    pslg: Pslg,
    area: f64,
}

/// A concave outline with up to three concave holes and scattered vertices,
/// which can also lie in the holes and outside.
fn random_domain(rng: &mut StdRng, scale: f64) -> Domain {
    let outline_corners = rng.random_range(10..18);
    let mut points = star_polygon(rng, (0.0, 0.0), (6.0, 10.0), outline_corners);
    let mut segments: Vec<_> = closed_loop(0..points.len()).collect();
    let mut area = 0.5 * double_area(&points.iter().map(|&p| p.into()).collect::<Vec<_>>());
    let mut seeds = Vec::new();
    let centres = [(2.6, 0.0), (-1.3, 2.25), (-1.3, -2.25)];
    for &centre in centres.iter().take(rng.random_range(0..=3)) {
        let corners = rng.random_range(4..9);
        let hole = star_polygon(rng, centre, (0.4, 1.9), corners);
        area -= 0.5 * double_area(&hole.iter().map(|&p| p.into()).collect::<Vec<_>>());
        segments.extend(closed_loop(points.len()..points.len() + corners));
        points.extend(hole);
        seeds.push(centre);
    }
    for _ in 0..rng.random_range(0..12) {
        points.push((
            10.0 * (rng.random::<f64>() - 0.5),
            10.0 * (rng.random::<f64>() - 0.5),
        ));
    }
    let scaled = |&(x, y): &(f64, f64)| (x * scale, y * scale);
    let points: Vec<_> = points.iter().map(scaled).collect();
    let mut pslg = pslg_from(&points, &segments);
    for (x, y) in seeds.iter().map(scaled) {
        pslg.add_hole(x, y);
    }
    Domain {
        pslg,
        area: area * scale * scale,
    }
}

fn check_domain(name: &str, Domain { pslg, area }: &Domain) -> Cdt {
    let cdt = Cdt::try_from_pslg(pslg).unwrap();
    check_cdt(name, &cdt, &segments_of(pslg), *area);
    cdt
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

// ── Refinement ───────────────────────────────────────────────────────────────

/// Check a refined mesh: [`check_cdt`], no encroached segment, and no triangle
/// above the ratio bound but those across a small input angle. Returns the
/// number of the latter.
fn check_refined(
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
fn angle_between(apex: &PslgVertex, a: &PslgVertex, b: &PslgVertex) -> f64 {
    let (u, v) = ((a.x - apex.x, a.y - apex.y), (b.x - apex.x, b.y - apex.y));
    let cross = u.0 * v.1 - u.1 * v.0;
    let dot = u.0 * v.0 + u.1 * v.1;
    cross.abs().atan2(dot).to_degrees()
}

/// Refinement ends on its own, far below this. It is there to make a failure
/// quick.
const STEINER_LIMIT: usize = 20_000;

fn refined(name: &str, domain: &Domain, bound: f64) -> (RuppertRefiner, usize) {
    let mut refiner = RuppertRefiner::new(Cdt::from_pslg(&domain.pslg));
    refiner.set_max_ratio(bound);
    refiner.set_max_steiner(STEINER_LIMIT);
    let steiner = refiner.refine();
    assert!(steiner < STEINER_LIMIT, "{name}: does not terminate");
    let segments = segments_of(&domain.pslg);
    let exempt = check_refined(name, &refiner, &segments, domain.area, bound);
    (refiner, exempt)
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

/// An outline `(0, 0), (1, 0), length·(cos, sin)(angle)` in degrees.
fn wedge(angle: f64, length: f64) -> Domain {
    let (sin, cos) = angle.to_radians().sin_cos();
    let points = [(0.0, 0.0), (1.0, 0.0), (length * cos, length * sin)];
    Domain {
        area: 0.5 * double_area(&points.map(PslgVertex::from)),
        pslg: pslg_from(&points, &[(0, 1), (1, 2), (2, 0)]),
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
