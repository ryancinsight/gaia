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

#[path = "constrained_delaunay_tests/refine.rs"]
mod refine;
use refine::*;

#[path = "constrained_delaunay_tests/part_1.rs"]
mod part_1;
#[path = "constrained_delaunay_tests/part_2.rs"]
mod part_2;
