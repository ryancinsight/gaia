#![expect(
    clippy::many_single_char_names,
    reason = "standard triangle-geometry shorthand in collapse tests"
)]

use super::*;
use crate::domain::core::scalar::{Point3r, Vector3r};

/// A face with `sin²θ = sin2` at vertex `a`, scaled by `scale`:
/// `ab = (L, 0, 0)` and `ac = (L, L·t, 0)` with `t = √(sin2/(1 − sin2))`.
fn face_with_sin2(scale: f64, sin2: f64) -> (IndexedMesh, FaceData) {
    let t = (sin2 / (1.0 - sin2)).sqrt();
    let mut mesh: IndexedMesh = IndexedMesh::with_cell_size(scale * 1e-6);
    let n = Vector3r::zeros();
    let a = mesh.add_vertex_unique(Point3r::new(0.0, 0.0, 0.0), n);
    let b = mesh.add_vertex_unique(Point3r::new(scale, 0.0, 0.0), n);
    let c = mesh.add_vertex_unique(Point3r::new(scale, scale * t, 0.0), n);
    let face = FaceData::untagged(a, b, c);
    (mesh, face)
}

fn is_degenerate(mesh: &IndexedMesh, face: &FaceData) -> bool {
    !matches!(face_geometry(mesh, face), FaceGeometry::Nondegenerate)
}

/// The degeneracy decision must not depend on the mesh's scale: a face with a
/// given `sin²θ` is repaired or kept identically at 10 µm and at 1 km.
///
/// Under the previous `cross² / max_edge²` threshold this failed — that ratio
/// carries a `length²`, so the same face drifted across the boundary with
/// scale.
#[test]
fn degeneracy_decision_is_scale_invariant() {
    // Deliberately away from the threshold: at exactly `sin²θ = tol` the
    // comparison is a rounding coin flip and pins nothing.
    for &sin2 in &[1e-14_f64, 1e-10] {
        let mut decisions = Vec::new();
        for scale in [1e-5_f64, 1e-3, 1.0, 1e3, 1e5] {
            let (mesh, face) = face_with_sin2(scale, sin2);
            decisions.push(is_degenerate(&mesh, &face));
        }
        assert!(
            decisions.windows(2).all(|w| w[0] == w[1]),
            "sin²θ = {sin2:e} must be classified the same at every scale: {decisions:?}"
        );
        assert_eq!(
            decisions[0],
            sin2 < DEGENERACY_SIN2_TOL,
            "the decision must follow the sin²θ bound"
        );
    }
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [1, 0, 2],
    [0, 2, 1],
    [2, 1, 0],
];

#[test]
fn minimum_angle_matches_all_corners() {
    for scale in [1e-80, 1e-5, 1.0, 1e5, 1e80] {
        for ratio in [
            1e-10,
            2e-8,
            2e-4 / 300.0,
            0.999_999e-6,
            1.000_001e-6,
            2e-6,
            0.25,
        ] {
            for shift in [0.0, 0.5, 1.0] {
                let mut mesh = IndexedMesh::with_cell_size(scale);
                let points = [
                    Point3r::origin(),
                    Point3r::new(1.0, 0.0, 0.0),
                    Point3r::new(shift, ratio, 0.0),
                ];
                let ids = points.map(|p| {
                    mesh.add_vertex_unique(
                        Point3r::new(p.x * scale, p.y * scale, 0.0),
                        Vector3r::zeros(),
                    )
                });
                let expected = (0..3).any(|i| {
                    let u = points[(i + 1) % 3] - points[i];
                    let v = points[(i + 2) % 3] - points[i];
                    let sine = (u.x * v.y - u.y * v.x).abs() / (u.x.hypot(u.y) * v.x.hypot(v.y));
                    sine < DEGENERACY_SIN2_TOL.sqrt()
                });
                for order in ORDERS {
                    let [a, b, c] = order.map(|i| ids[i]);
                    assert_eq!(
                        is_degenerate(&mesh, &FaceData::untagged(a, b, c)),
                        expected,
                        "scale={scale} shift={shift} ratio={ratio} order={order:?}"
                    );
                }
            }
        }
    }
    assert!(angle_tests([1.0, 1.0, 1e-12], DEGENERACY_SIN2_TOL).0);
}

#[test]
fn coincident_weld_and_collinear_repair_ignore_winding() {
    for order in ORDERS {
        for (x, y) in [(1e-10, 0.0), (1e-9, 0.5), (0.0, 0.5), (0.0, 0.0)] {
            let mut mesh = IndexedMesh::with_cell_size(1e-6);
            let ids = [
                Point3r::origin(),
                Point3r::new(x, y, 0.0),
                Point3r::new(0.0, 1.0, 0.0),
            ]
            .map(|p| mesh.add_vertex_unique(p, Vector3r::zeros()));
            let [a, b, c] = order.map(|i| ids[i]);
            mesh.add_face(a, b, c);
            let mut workspace = CollapseWorkspace::with_capacity(1);
            merge_near_coincident_vertices(&mut mesh, &mut workspace);
            assert_eq!(mesh.face_count(), usize::from(y != 0.0));
            collapse_degenerate_faces(&mut mesh);
            assert_eq!(mesh.face_count(), 0);
        }
    }
}

#[test]
fn thin_closed_plate_keeps_every_oriented_face() {
    for order in ORDERS {
        let mut mesh = IndexedMesh::with_cell_size(1e-6);
        let ids = std::array::from_fn::<_, 8, _>(|i: usize| {
            mesh.add_vertex_unique(
                Point3r::new(
                    if i & 1 == 0 { 0.0 } else { 300.0 },
                    if i & 2 == 0 { 0.0 } else { 10.0 },
                    if i & 4 == 0 { 0.0 } else { 2e-4 },
                ),
                Vector3r::zeros(),
            )
        });
        for tri in [
            [0, 2, 3],
            [0, 3, 1],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 6, 7],
            [2, 7, 3],
            [0, 4, 6],
            [0, 6, 2],
            [1, 3, 7],
            [1, 7, 5],
        ] {
            let [a, b, c] = order.map(|i| ids[tri[i]]);
            mesh.add_face(a, b, c);
        }
        let before: Vec<_> = mesh.faces.iter().map(|f| f.vertices).collect();
        assert!(mesh.faces.iter().any(|f| is_degenerate(&mesh, f)));
        collapse_degenerate_faces(&mut mesh);
        assert!(mesh.faces.iter().map(|f| f.vertices).eq(before));
        assert!((mesh.signed_volume().abs() - 0.6).abs() < 1e-12);
    }
}

#[test]
fn split_tetrahedron_recovers_closed_oriented_surface() {
    for order in ORDERS {
        let mut mesh = IndexedMesh::with_cell_size(1e-6);
        let ids = [
            Point3r::origin(),
            Point3r::new(1., 0., 0.),
            Point3r::new(0., 1., 0.),
            Point3r::new(0., 0., 1.),
            Point3r::new(1e-10, 0., 0.),
        ]
        .map(|p| mesh.add_vertex_unique(p, Vector3r::zeros()));
        for tri in [
            [0, 2, 4],
            [4, 2, 1],
            [0, 4, 3],
            [4, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ] {
            let [a, b, c] = order.map(|i| ids[tri[i]]);
            mesh.add_face(a, b, c);
        }
        collapse_degenerate_faces(&mut mesh);
        assert_eq!(mesh.face_count(), 4);
        let mut directed = std::collections::HashSet::new();
        for f in mesh.faces.iter() {
            let [a, b, c] = f.vertices;
            assert!(!f.vertices.contains(&ids[4]));
            for edge in [(a, b), (b, c), (c, a)] {
                assert!(directed.insert(edge));
            }
        }
        assert!(directed.iter().all(|&(a, b)| directed.contains(&(b, a))));
        assert!((mesh.signed_volume().abs() - 1.0 / 6.0).abs() < 1e-14);
    }
}

#[test]
fn protected_needles_agree_with_canonical_path_at_shortcut_boundaries() {
    for scale in [1e-60, 1e-3, 1.0, 1e6, 1e60] {
        for ratio in [1e-12, 1e-9, 1e-7, 7.07e-7, 7.08e-7, 1.01e-6] {
            for slope in [0.0, 0.99e-6, 1.01e-6, 1.42e-6, 1.0] {
                let mut mesh = IndexedMesh::with_cell_size(scale);
                let points = [
                    Point3r::origin(),
                    Point3r::new(scale, 0.0, 0.0),
                    Point3r::new(scale * ratio, scale * ratio * slope, 0.0),
                ];
                let ids = points.map(|p| mesh.add_vertex_unique(p, Vector3r::zeros()));
                for order in ORDERS {
                    let [a, b, c] = order.map(|i| ids[i]);
                    let face = FaceData::untagged(a, b, c);
                    let expected = classify_narrow_face(&mesh, &face);
                    let actual = face_geometry(&mesh, &face);
                    assert_eq!(
                        std::mem::discriminant(&actual),
                        std::mem::discriminant(&expected),
                        "scale {scale:e} ratio {ratio:e} slope {slope:e} order {order:?}"
                    );
                }
            }
        }
    }
}
