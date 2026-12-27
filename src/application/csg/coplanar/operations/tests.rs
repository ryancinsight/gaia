//! Areas of flat Booleans against polygons clipped in closed form.

use super::*;
use crate::application::csg::boolean::{csg_boolean, csg_boolean_nary};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::primitives::{Disk, PrimitiveMesh};
use crate::domain::mesh::IndexedMesh;

const OPS: [BooleanOp; 3] = [
    BooleanOp::Union,
    BooleanOp::Intersection,
    BooleanOp::Difference,
];

fn area(mesh: &IndexedMesh) -> f64 {
    mesh.faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.vertices.map(|vertex| *mesh.vertices.position(vertex));
            0.5 * (b - a).cross(c - a).norm()
        })
        .sum()
}

fn disk(x: f64, z: f64, segments: usize) -> IndexedMesh {
    Disk {
        center: Point3r::new(x, 0.0, z),
        radius: 1.0,
        segments,
    }
    .build()
    .expect("disk builds")
}

/// Faces in the plane `z = 0` in a pool of their own, and the basis of that plane.
fn flat(layers: &[&[[[f64; 2]; 3]]]) -> (VertexPool, Vec<Vec<FaceData>>, PlaneBasis) {
    let up = Vector3r::new(0.0, 0.0, 1.0);
    let mut pool = VertexPool::for_csg();
    let faces = layers
        .iter()
        .map(|triangles| {
            triangles
                .iter()
                .map(|corners| {
                    let [a, b, c] =
                        corners.map(|[u, v]| pool.insert_or_weld(Point3r::new(u, v, 0.0), up));
                    FaceData::untagged(a, b, c)
                })
                .collect()
        })
        .collect();
    let [origin, right, top] =
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|[u, v]: [f64; 2]| Point3r::new(u, v, 0.0));
    let basis = PlaneBasis::from_triangle(&origin, &right, &top).expect("a plane");
    (pool, faces, basis)
}

fn soup_area(faces: &[FaceData], pool: &VertexPool) -> f64 {
    faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.vertices.map(|vertex| *pool.position(vertex));
            0.5 * (b - a).cross(c - a).norm()
        })
        .sum()
}

/// No corner of a piece lies on a side of another one.
fn assert_conforming(faces: &[FaceData], pool: &VertexPool) {
    use crate::application::csg::predicates3d::point_on_segment_exact;
    let corners: std::collections::BTreeSet<_> =
        faces.iter().flat_map(|face| face.vertices).collect();
    for face in faces {
        let [a, b, c] = face.vertices;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            for &corner in &corners {
                let [start, end, point] = [from, to, corner].map(|vertex| pool.position(vertex));
                assert!(
                    corner == from
                        || corner == to
                        || point_on_segment_exact(start, end, point).is_none(),
                    "corner {point:?} lies on the side {start:?} to {end:?}"
                );
            }
        }
    }
}

/// An L of three unit squares with the notch at the upper right.
const L_SHAPE: [[[f64; 2]; 3]; 6] = [
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
    [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    [[1.0, 0.0], [2.0, 0.0], [2.0, 1.0]],
    [[1.0, 0.0], [2.0, 1.0], [1.0, 1.0]],
    [[0.0, 1.0], [1.0, 1.0], [1.0, 2.0]],
    [[0.0, 1.0], [1.0, 2.0], [0.0, 2.0]],
];

/// All corners of this triangle are in the L, but its long side `u + v = 2.3` cuts
/// the triangle (1, 1), (1.3, 1), (1, 1.3) of area 0.045 off the notch (#303). The
/// triangle has area |(−1.3)(−0.3) − 1.3·(−1.6)| / 2 = 1.235.
#[test]
fn a_side_may_leave_a_concave_region_between_corners_inside_it() {
    let triangle = [[[1.8, 0.5], [0.5, 1.8], [0.2, 0.2]]];
    for (first, second, areas) in [
        (&triangle[..], &L_SHAPE[..], [3.045, 1.19, 0.045]),
        (&L_SHAPE[..], &triangle[..], [3.045, 1.19, 1.81]),
    ] {
        for (op, expected) in OPS.into_iter().zip(areas) {
            let (mut pool, faces, basis) = flat(&[first, second]);
            let result = boolean_flat(op, &faces, &basis, &mut pool).expect("arranged");
            let got = soup_area(&result, &pool);
            assert!(
                (got - expected).abs() < 1e-12,
                "{op:?}: {got}, not {expected}"
            );
            assert_conforming(&result, &pool);
        }
    }
}

/// A square ring of width 1 around a hole of 2 by 2, and a triangle whose corners
/// are in the ring and whose inside is mostly the hole. Clipping the triangle
/// (0.5, 0.5), (3.5, 0.5), (0.5, 3.5) of area 4.5 to the hole [1, 3]² leaves the
/// triangle (1, 1), (3, 1), (1, 3) of area 2.
#[test]
fn a_triangle_may_span_a_hole() {
    let ring: Vec<[[f64; 2]; 3]> = [
        [[0.0, 0.0], [4.0, 0.0], [3.0, 1.0], [1.0, 1.0]],
        [[4.0, 0.0], [4.0, 4.0], [3.0, 3.0], [3.0, 1.0]],
        [[4.0, 4.0], [0.0, 4.0], [1.0, 3.0], [3.0, 3.0]],
        [[0.0, 4.0], [0.0, 0.0], [1.0, 1.0], [1.0, 3.0]],
    ]
    .iter()
    .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
    .collect();
    let triangle = [[[0.5, 0.5], [3.5, 0.5], [0.5, 3.5]]];
    for (op, expected) in OPS.into_iter().zip([14.0, 2.5, 9.5]) {
        let (mut pool, faces, basis) = flat(&[&ring, &triangle]);
        let result = boolean_flat(op, &faces, &basis, &mut pool).expect("arranged");
        let got = soup_area(&result, &pool);
        assert!(
            (got - expected).abs() < 1e-12,
            "{op:?}: {got}, not {expected}"
        );
        assert_conforming(&result, &pool);
    }
}

/// The disks of #420. The expected areas are those of the two 96-gons, clipped
/// against each other by Sutherland–Hodgman and measured by the shoelace formula.
#[test]
fn overlapping_disks_have_the_areas_of_their_polygons() {
    for (x, z) in [
        (0.1, 0.05),
        (0.2, 0.13),
        (0.35, 0.2),
        (0.5, 0.0),
        (1.0, 0.3),
    ] {
        let segments = 96;
        let ring = |x: f64, z: f64| -> Vec<[f64; 2]> {
            let mesh = disk(x, z, segments);
            let rim: Vec<Point3r> = mesh.vertices.positions().copied().collect();
            let mut rim: Vec<[f64; 2]> = rim
                .iter()
                .filter(|p| (p.x - x).hypot(p.z - z) > 0.5)
                .map(|p| [p.x, p.z])
                .collect();
            rim.sort_by(|p, q| {
                (p[1] - z)
                    .atan2(p[0] - x)
                    .total_cmp(&(q[1] - z).atan2(q[0] - x))
            });
            rim
        };
        let shoelace = |polygon: &[[f64; 2]]| -> f64 {
            let next = polygon.iter().cycle().skip(1);
            0.5 * polygon
                .iter()
                .zip(next)
                .map(|(p, q)| p[0] * q[1] - q[0] * p[1])
                .sum::<f64>()
        };
        let (first, second) = (ring(0.0, 0.0), ring(x, z));
        assert_eq!(first.len(), segments);
        let mut common = first.clone();
        for (index, &a) in second.iter().enumerate() {
            let b = second[(index + 1) % second.len()];
            let side = |p: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
            let mut clipped = Vec::new();
            for (index, &p) in common.iter().enumerate() {
                let q = common[(index + 1) % common.len()];
                let (from, to) = (side(p), side(q));
                if from >= 0.0 {
                    clipped.push(p);
                }
                if (from > 0.0) != (to > 0.0) && from != to {
                    let t = from / (from - to);
                    clipped.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
                }
            }
            common = clipped;
        }
        let (whole, common) = (shoelace(&first), shoelace(&common));
        for (op, expected) in OPS
            .into_iter()
            .zip([2.0 * whole - common, common, whole - common])
        {
            let result = csg_boolean(op, &disk(0.0, 0.0, segments), &disk(x, z, segments))
                .expect("disks overlap");
            let got = area(&result);
            assert!(
                (got - expected).abs() < 1e-6,
                "{op:?} with a disk at ({x}, {z}): {got}, not {expected}"
            );
        }
    }
}

#[test]
fn identical_disks_are_their_union_and_intersection() {
    let (a, b) = (disk(0.0, 0.0, 64), disk(0.0, 0.0, 64));
    for op in [BooleanOp::Union, BooleanOp::Intersection] {
        let result = csg_boolean(op, &a, &b).expect("disks coincide");
        assert!((area(&result) - area(&a)).abs() < 1e-12);
    }
}

/// `|A ∪ B ∪ C| = Σ|A| − Σ|A ∩ B| + |A ∩ B ∩ C|`.
#[test]
fn three_disks_obey_inclusion_and_exclusion() {
    let disks = [disk(0.0, 0.0, 48), disk(0.7, 0.1, 48), disk(0.3, 0.6, 48)];
    let measure = |op, disks: &[IndexedMesh]| {
        area(&csg_boolean_nary(op, disks).expect("the disks have a common part"))
    };
    let singles: f64 = disks.iter().map(area).sum();
    let pairs: f64 = [[0, 1], [1, 2], [2, 0]]
        .iter()
        .map(|&[i, j]| {
            measure(
                BooleanOp::Intersection,
                &[disks[i].clone(), disks[j].clone()],
            )
        })
        .sum();
    let union = measure(BooleanOp::Union, &disks);
    let common = measure(BooleanOp::Intersection, &disks);
    assert!((union - (singles - pairs + common)).abs() < 1e-6);
}

/// The front of one solid on the back of another: only what sticks out remains.
#[test]
fn sheets_that_face_each_other_cancel() {
    let square = |u: f64| {
        [
            [[u, 0.0], [u + 2.0, 0.0], [u + 2.0, 1.0]],
            [[u, 0.0], [u + 2.0, 1.0], [u, 1.0]],
        ]
    };
    let (left, right) = (square(0.0), square(1.0));
    let (mut pool, faces, basis) = flat(&[&left, &right]);
    let sheets = [
        Sheets {
            front: faces[0].clone(),
            back: Vec::new(),
        },
        Sheets {
            front: Vec::new(),
            back: faces[1].clone(),
        },
    ];
    let outside = |_: usize, _: &Point3r| false;
    let result = boolean_in_plane(BooleanOp::Union, &sheets, &[], &basis, &mut pool, outside)
        .expect("arranged");
    let (front, back): (Vec<FaceData>, Vec<FaceData>) = result.iter().partition(|face| {
        let [a, b, c] = face.vertices.map(|vertex| *pool.position(vertex));
        (b - a).cross(c - a).dot(basis.normal) > 0.0
    });
    assert!((soup_area(&front, &pool) - 1.0).abs() < 1e-15);
    assert!((soup_area(&back, &pool) - 1.0).abs() < 1e-15);
}

/// Two squares side by side whose common side is off by one rounding.
#[test]
fn outlines_that_differ_by_a_rounding_are_one_line() {
    let at = 0.7_f64.next_up();
    let left = [
        [[0.0, 0.0], [0.7, 0.0], [0.7, 1.0]],
        [[0.0, 0.0], [0.7, 1.0], [0.0, 1.0]],
    ];
    let right = [
        [[at, 0.2], [2.0, 0.2], [2.0, 0.6]],
        [[at, 0.2], [2.0, 0.6], [at, 0.6]],
    ];
    let (mut pool, faces, basis) = flat(&[&left, &right]);
    let result = boolean_flat(BooleanOp::Union, &faces, &basis, &mut pool).expect("arranged");
    assert!((soup_area(&result, &pool) - (0.7 + 1.3 * 0.4)).abs() < 1e-12);
    // The outline of the union: nothing is open along the common side.
    let mut sides = Vec::new();
    outline(&result, &mut sides);
    assert_eq!(sides.len(), 8);
}
