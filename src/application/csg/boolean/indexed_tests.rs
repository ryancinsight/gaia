#![cfg(test)]
#![expect(
    clippy::many_single_char_names,
    reason = "standard geometric shorthand in indexed Boolean regression tests"
)]

use super::super::rectangular_prism::rectangular_prism_union;
use super::repair::split_non_manifold_edges;
use super::{csg_boolean, csg_boolean_nary};
use crate::application::csg::boolean::normalization::normalization_transform;
use crate::application::csg::boolean::BooleanOp;
use crate::application::watertight::check::check_watertight;
use crate::domain::core::scalar::Point3r;
use crate::domain::geometry::primitives::{Cube, Cylinder, Disk, PrimitiveMesh, UvSphere};
use crate::domain::mesh::IndexedMesh;
use crate::infrastructure::storage::face_store::FaceData;

fn sphere() -> IndexedMesh {
    UvSphere {
        radius: 1.0,
        center: Point3r::origin(),
        segments: 16,
        stacks: 8,
    }
    .build()
    .expect("sphere build")
}

fn cylinder() -> IndexedMesh {
    Cylinder {
        base_center: Point3r::new(0.0, -1.5, 0.0),
        radius: 0.4,
        height: 3.0,
        segments: 16,
    }
    .build()
    .expect("cylinder build")
}

fn cube_a() -> IndexedMesh {
    Cube {
        origin: Point3r::new(-1.0, -1.0, -1.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("cube_a build")
}

fn cube_b() -> IndexedMesh {
    Cube {
        origin: Point3r::new(-0.5, -0.5, -0.5),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("cube_b build")
}

#[test]
fn rectangular_prism_union_is_axis_independent() {
    let a = Cube::unit().build().expect("unit prism");
    let b = Cube {
        origin: Point3r::new(0.0, 0.5, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("offset prism");

    let result = rectangular_prism_union(&a, &b).expect("the set union is one prism");
    let expected_volume = 1.5_f64;
    let tolerance = 64.0 * f64::EPSILON * expected_volume;
    assert!((result.signed_volume() - expected_volume).abs() <= tolerance);
    assert_eq!(result.faces.len(), 12);
}

#[test]
fn rectangular_prism_union_does_not_fill_an_l_shaped_gap() {
    let a = Cube::unit().build().expect("unit prism");
    let b = Cube {
        origin: Point3r::new(0.5, 0.5, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("diagonally offset prism");

    let result = csg_boolean(BooleanOp::Union, &a, &b).expect("L-shaped union");
    let expected_volume = 1.75_f64;
    let tolerance = 512.0 * f64::EPSILON * expected_volume;
    assert!(
        (result.signed_volume() - expected_volume).abs() <= tolerance,
        "the union must preserve the L-shaped gap: expected {expected_volume}, got {}",
        result.signed_volume(),
    );
}

fn disk_a() -> IndexedMesh {
    Disk {
        center: Point3r::new(0.0, 0.0, 0.0),
        radius: 1.0,
        segments: 16,
    }
    .build()
    .expect("disk_a build")
}

fn disk_b() -> IndexedMesh {
    Disk {
        center: Point3r::new(0.5, 0.0, 0.0),
        radius: 1.0,
        segments: 16,
    }
    .build()
    .expect("disk_b build")
}

/// Assert a 3-D CSG result is watertight with a positive signed volume.
fn assert_3d_watertight(mut mesh: IndexedMesh) {
    mesh.rebuild_edges();
    let report = check_watertight(&mesh.vertices, &mesh.faces, mesh.edges_ref().unwrap());
    assert!(
        report.is_watertight,
        "CSG result must be watertight: {} boundary edge(s), {} non-manifold edge(s)",
        report.boundary_edge_count, report.non_manifold_edge_count,
    );
    assert!(
        mesh.signed_volume() > 0.0,
        "CSG result must have positive signed volume (outward-oriented normals)",
    );
}

fn component_count(mesh: &mut IndexedMesh) -> usize {
    use crate::domain::topology::connectivity::connected_components;
    use crate::domain::topology::AdjacencyGraph;

    mesh.rebuild_edges();
    let adjacency = AdjacencyGraph::build(&mesh.faces, mesh.edges_ref().unwrap());
    connected_components(&mesh.faces, &adjacency).len()
}

fn symmetric_parallel_cylinders(segments: usize) -> (IndexedMesh, IndexedMesh) {
    let radius = 0.6;
    let height = 3.0;
    let separation = radius;
    let cyl_a = Cylinder {
        base_center: Point3r::new(-separation / 2.0, -height / 2.0, 0.0),
        radius,
        height,
        segments,
    }
    .build()
    .expect("symmetric cyl_a build");
    let cyl_b = Cylinder {
        base_center: Point3r::new(separation / 2.0, -height / 2.0, 0.0),
        radius,
        height,
        segments,
    }
    .build()
    .expect("symmetric cyl_b build");
    (cyl_a, cyl_b)
}

fn planar_branch(angle_from_x: f64, radius: f64, height: f64, segments: usize) -> IndexedMesh {
    use crate::application::csg::CsgNode;
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};

    let raw = Cylinder {
        base_center: Point3r::new(0.0, 0.0, 0.0),
        radius,
        height,
        segments,
    }
    .build()
    .expect("branch build");
    let rotation = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::z_axis(),
        Angle::from_unit::<Radian>(angle_from_x - std::f64::consts::FRAC_PI_2),
    );
    CsgNode::Transform {
        node: Box::new(CsgNode::Leaf(Box::new(raw))),
        iso: Isometry3::from_parts(Translation3::new(0.0, 0.0, 0.0), rotation),
    }
    .evaluate()
    .expect("branch transform")
}

fn planar_trunk(radius: f64, height: f64, extension: f64, segments: usize) -> IndexedMesh {
    use crate::application::csg::CsgNode;
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};

    let raw = Cylinder {
        base_center: Point3r::new(0.0, 0.0, 0.0),
        radius,
        height: height + extension,
        segments,
    }
    .build()
    .expect("trunk build");
    let rotation = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::z_axis(),
        Angle::from_unit::<Radian>(-std::f64::consts::FRAC_PI_2),
    );
    CsgNode::Transform {
        node: Box::new(CsgNode::Leaf(Box::new(raw))),
        iso: Isometry3::from_parts(Translation3::new(-height, 0.0, 0.0), rotation),
    }
    .evaluate()
    .expect("trunk transform")
}

fn quadfurcation_meshes() -> Vec<IndexedMesh> {
    let radius = 0.5;
    let height = 3.0;
    let extension = radius * 0.10;
    let segments = 32;
    let mut meshes = vec![planar_trunk(radius, height, extension, segments)];
    for angle_deg in [60.0_f64, 20.0, -20.0, -60.0] {
        meshes.push(planar_branch(
            angle_deg.to_radians(),
            radius,
            height,
            segments,
        ));
    }
    meshes
}

fn trifurcation_meshes() -> Vec<IndexedMesh> {
    let radius = 0.5;
    let height = 3.0;
    let extension = radius * 0.10;
    let segments = 32;
    let mut meshes = vec![planar_trunk(radius, height, extension, segments)];
    for angle_deg in [45.0_f64, 90.0, -45.0] {
        meshes.push(planar_branch(
            angle_deg.to_radians(),
            radius,
            height,
            segments,
        ));
    }
    meshes
}

fn pentafurcation_meshes() -> Vec<IndexedMesh> {
    let radius = 0.5;
    let height = 3.0;
    let extension = radius * 0.10;
    let segments = 32;
    let mut meshes = vec![planar_trunk(radius, height, extension, segments)];
    for angle_deg in [60.0_f64, 30.0, 0.0, -30.0, -60.0] {
        meshes.push(planar_branch(
            angle_deg.to_radians(),
            radius,
            height,
            segments,
        ));
    }
    meshes
}

// ── sphere × cylinder (curved × curved — arrangement pipeline) ─────────────

#[test]
fn sphere_cylinder_union_is_watertight() {
    let result = csg_boolean(BooleanOp::Union, &sphere(), &cylinder()).expect("sphere ∪ cylinder");
    assert_3d_watertight(result);
}

#[test]
fn sphere_cylinder_intersection_is_watertight() {
    let result =
        csg_boolean(BooleanOp::Intersection, &sphere(), &cylinder()).expect("sphere ∩ cylinder");
    assert_3d_watertight(result);
}

#[test]
fn sphere_cylinder_difference_is_watertight() {
    let result =
        csg_boolean(BooleanOp::Difference, &sphere(), &cylinder()).expect("sphere \\ cylinder");
    assert_3d_watertight(result);
}

// ── cube × cube (flat faces — intersecting arrangement pipeline) ───────────

#[test]
fn cube_cube_union_is_watertight() {
    let result = csg_boolean(BooleanOp::Union, &cube_a(), &cube_b()).expect("cube ∪ cube");
    assert_3d_watertight(result);
}

#[test]
fn cube_cube_intersection_is_watertight() {
    let result = csg_boolean(BooleanOp::Intersection, &cube_a(), &cube_b()).expect("cube ∩ cube");
    assert_3d_watertight(result);
}

#[test]
fn cube_cube_difference_is_watertight() {
    let result = csg_boolean(BooleanOp::Difference, &cube_a(), &cube_b()).expect("cube \\ cube");
    assert_3d_watertight(result);
}

// ── cube × cylinder coplanar (caps flush with cube walls) ──────────────────

fn cylinder_coplanar() -> IndexedMesh {
    Cylinder {
        base_center: Point3r::new(0.0, -1.0, 0.0),
        radius: 0.4,
        height: 2.0,
        segments: 16,
    }
    .build()
    .expect("cylinder_coplanar build")
}

/// Difference of cube minus a coplanar cylinder must be watertight.
/// The cylinder end caps are coplanar with the cube's top and bottom walls.
/// The 2-D coplanar pipeline must subtract circular discs from the square
/// walls, producing annular rings (tunnel openings).
#[test]
fn cube_cylinder_coplanar_difference_is_watertight() {
    let result = csg_boolean(BooleanOp::Difference, &cube_a(), &cylinder_coplanar())
        .expect("cube \\\\ cylinder_coplanar");
    assert_3d_watertight(result);
}

#[test]
fn cube_cylinder_coplanar_union_is_watertight() {
    let result = csg_boolean(BooleanOp::Union, &cube_a(), &cylinder_coplanar())
        .expect("cube ∪ cylinder_coplanar");
    assert_3d_watertight(result);
}

#[test]
fn cube_cylinder_coplanar_intersection_is_watertight() {
    let result = csg_boolean(BooleanOp::Intersection, &cube_a(), &cylinder_coplanar())
        .expect("cube ∩ cylinder_coplanar");
    assert_3d_watertight(result);
}

// ── disk × disk (coplanar — 2-D overlay) ──────────────────────────────────
// Disk operands are open surfaces; the coplanar path produces an open
// surface result.  Only assert the operation completes without error.

#[test]
fn disk_disk_union_succeeds() {
    csg_boolean(BooleanOp::Union, &disk_a(), &disk_b()).expect("disk ∪ disk must not error");
}

#[test]
fn disk_disk_intersection_succeeds() {
    csg_boolean(BooleanOp::Intersection, &disk_a(), &disk_b()).expect("disk ∩ disk must not error");
}

#[test]
fn disk_disk_difference_succeeds() {
    csg_boolean(BooleanOp::Difference, &disk_a(), &disk_b()).expect("disk \\ disk must not error");
}

#[test]
fn symmetric_parallel_cylinder_intersection_is_single_watertight_component() {
    let (cyl_a, cyl_b) = symmetric_parallel_cylinders(64);
    let mut result =
        csg_boolean(BooleanOp::Intersection, &cyl_a, &cyl_b).expect("symmetric intersection");

    result.rebuild_edges();
    let report = check_watertight(&result.vertices, &result.faces, result.edges_ref().unwrap());
    assert!(
        report.is_watertight,
        "symmetric cylinder intersection must be watertight: boundary={}, non_manifold={}",
        report.boundary_edge_count, report.non_manifold_edge_count
    );
    assert_eq!(
        component_count(&mut result),
        1,
        "symmetric cylinder intersection must remain a single component",
    );

    let radius = 0.6;
    let height = 3.0;
    let theta = std::f64::consts::FRAC_PI_3;
    let overlap_area = 2.0 * radius * radius * (theta - theta.sin() * theta.cos());
    let expected = height * overlap_area;
    let relative_error = (result.signed_volume() - expected).abs() / expected;
    assert!(
        relative_error < 0.01,
        "symmetric cylinder intersection volume error {:.2}% exceeds 1%",
        relative_error * 100.0
    );
}

// ── Trifurcation 60° pinch-vertex regression ─────────────────────────

fn trifurcation_60deg_meshes() -> Vec<IndexedMesh> {
    let radius = 0.5;
    let height = 3.0;
    let extension = radius * 0.10;
    let segments = 32;
    let mut meshes = vec![planar_trunk(radius, height, extension, segments)];
    for angle_deg in [60.0_f64, 90.0, -60.0] {
        meshes.push(planar_branch(
            angle_deg.to_radians(),
            radius,
            height,
            segments,
        ));
    }
    meshes
}

#[path = "indexed_tests/part_1.rs"]
mod part_1;
#[path = "indexed_tests/part_2.rs"]
mod part_2;
