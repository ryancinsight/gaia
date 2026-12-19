//! Tests for weighted vertex-normal recomputation.

use leto::geometry::{Point3, Vector3};

use super::NormalWeighting;
use crate::domain::core::index::VertexId;
use crate::domain::mesh::IndexedMesh;

/// The corner `o` of a unit cube with the three faces around it, the
/// `z = 0` face split into `split` triangles fanning from `o`.
fn corner(split: usize) -> (IndexedMesh, VertexId) {
    let mut mesh = IndexedMesh::new();
    let mut vertex =
        |p: [f64; 3]| mesh.add_vertex_unique(Point3::new(p[0], p[1], p[2]), Vector3::zeros());
    let origin = vertex([0.0, 0.0, 0.0]);
    let axis_x = vertex([1.0, 0.0, 0.0]);
    let axis_y = vertex([0.0, 1.0, 0.0]);
    let axis_z = vertex([0.0, 0.0, 1.0]);
    let mid_top = vertex([1.0, 1.0, 0.0]);
    let mid_back = vertex([0.0, 1.0, 1.0]);
    let mid_side = vertex([1.0, 0.0, 1.0]);
    // Faces wound with normals pointing away from the cube interior (−x, −y, −z).
    mesh.add_face(origin, axis_z, mid_back);
    mesh.add_face(origin, mid_back, axis_y);
    mesh.add_face(origin, axis_x, mid_side);
    mesh.add_face(origin, mid_side, axis_z);
    // z = 0 face, normal −z: fan from the origin over the path y → xy → x,
    // each leg cut into `split` segments.
    let legs = [
        (
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
            mid_top,
        ),
        (
            Point3::new(1.0, 1.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            axis_x,
        ),
    ];
    let segments = f64::from(u32::try_from(split).expect("small"));
    let mut fan = vec![axis_y];
    for (from, to, end) in legs {
        for step in 1..split {
            let fraction = f64::from(u32::try_from(step).expect("small")) / segments;
            fan.push(mesh.add_vertex_unique(from + (to - from) * fraction, Vector3::zeros()));
        }
        fan.push(end);
    }
    for pair in fan.windows(2) {
        mesh.add_face(origin, pair[0], pair[1]);
    }
    (mesh, origin)
}

fn normal(mesh: &IndexedMesh, v: VertexId) -> Vector3<f64> {
    *mesh.vertices.normal(v)
}

#[test]
fn angle_weighting_is_independent_of_the_triangulation() {
    let expected = Vector3::new(-1.0, -1.0, -1.0) / 3.0_f64.sqrt();
    for split in [1, 3, 6] {
        let (mut mesh, o) = corner(split);
        mesh.recompute_normals_weighted(NormalWeighting::Angle);
        let n = normal(&mesh, o);
        assert!((n - expected).norm() < 1e-12, "split {split}: {n:?}");
    }
    // Uniform weighting leans toward the more finely split face.
    let (mut coarse, o) = corner(1);
    coarse.recompute_normals_weighted(NormalWeighting::Uniform);
    let (mut fine, o_fine) = corner(6);
    fine.recompute_normals_weighted(NormalWeighting::Uniform);
    assert!(normal(&fine, o_fine).z < normal(&coarse, o).z - 0.05);
}

#[test]
fn area_weighting_matches_the_vtk_style_cross_product_sum() {
    let (mut mesh, o) = corner(1);
    mesh.recompute_normals_weighted(NormalWeighting::Area);
    // Faces at o: two of area 1/2 on each of the x = 0 and y = 0 faces, and on
    // z = 0 two triangles of area 1/2: Σ (b − a) × (c − a) = (−2, −2, −2).
    let n = normal(&mesh, o);
    assert!((n - Vector3::new(-1.0, -1.0, -1.0) / 3.0_f64.sqrt()).norm() < 1e-12);
    // The x-axis vertex touches the y = 0 face (area 1/2) and the z = 0 face
    // (area 1/2): normal ∝ (0, −1, −1).
    let x = VertexId::from_usize(1);
    let nx = normal(&mesh, x);
    assert!((nx - Vector3::new(0.0, -1.0, -1.0) / 2.0_f64.sqrt()).norm() < 1e-12);
}

#[test]
fn degenerate_faces_and_isolated_vertices_keep_their_normals() {
    let mut mesh = IndexedMesh::new();
    let keep = Vector3::new(0.0, 1.0, 0.0);
    let a = mesh.add_vertex_unique(Point3::new(0.0, 0.0, 0.0), keep);
    let b = mesh.add_vertex_unique(Point3::new(1.0, 0.0, 0.0), keep);
    let c = mesh.add_vertex_unique(Point3::new(2.0, 0.0, 0.0), keep);
    mesh.add_face(a, b, c);
    for weighting in [
        NormalWeighting::Uniform,
        NormalWeighting::Area,
        NormalWeighting::Angle,
    ] {
        mesh.recompute_normals_weighted(weighting);
        assert_eq!(normal(&mesh, a), keep);
    }
}

/// A non-degenerate face with a tiny corner angle still sets that corner's
/// normal: the final test is scale-free, not the length tolerance.
#[test]
fn a_tiny_angle_sum_still_sets_the_normal() {
    let mut mesh = IndexedMesh::new();
    let stale = Vector3::new(0.0, 1.0, 0.0);
    // Twice the area is 2e-9, just above the f64 degeneracy gate of 1e-9, and
    // the angle at `a` is 2e-11 rad, below that gate read as a length.
    let a = mesh.add_vertex_unique(Point3::new(0.0, 0.0, 0.0), stale);
    let b = mesh.add_vertex_unique(Point3::new(10.0, 0.0, 0.0), stale);
    let c = mesh.add_vertex_unique(Point3::new(10.0, 2e-10, 0.0), stale);
    mesh.add_face(a, b, c);
    for weighting in [
        NormalWeighting::Uniform,
        NormalWeighting::Area,
        NormalWeighting::Angle,
    ] {
        mesh.recompute_normals_weighted(weighting);
        for v in [a, b, c] {
            assert_eq!(
                normal(&mesh, v),
                Vector3::new(0.0, 0.0, 1.0),
                "{weighting:?}"
            );
        }
    }
}
