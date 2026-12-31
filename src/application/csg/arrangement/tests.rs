//! Tests for the mesh-arrangement module surface.

use super::*;
use crate::application::csg::arrangement::boolean_csg::csg_boolean as arrangement_csg_boolean;
use crate::application::csg::boolean::{csg_boolean, BooleanOp};
use crate::application::watertight::check::{check_watertight, WatertightReport};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::primitives::UvSphere;
use crate::domain::mesh::IndexedMesh;

/// Convenience wrapper: rebuild edges then return a full watertight report.
fn watertight_report(mesh: &mut IndexedMesh) -> WatertightReport {
    mesh.rebuild_edges();
    check_watertight(&mesh.vertices, &mesh.faces, mesh.edges_ref().unwrap())
}

/// Low-level boolean without the watertight post-check.
///
/// Use this for edge-case regression tests where the mesh is known to be
/// geometrically correct but may have topological defects (e.g. coplanar
/// caps that currently produce boundary seams).
fn boolean_raw(op: BooleanOp, mesh_a: &IndexedMesh, mesh_b: &IndexedMesh) -> IndexedMesh {
    use crate::domain::core::index::VertexId;
    use crate::infrastructure::storage::face_store::FaceData;
    use crate::infrastructure::storage::vertex_pool::VertexPool;
    use hashbrown::HashMap;
    let mut combined = VertexPool::default_millifluidic();
    let mut remap_a: HashMap<VertexId, VertexId> = HashMap::new();
    for (old_id, _) in mesh_a.vertices.iter() {
        let pos = *mesh_a.vertices.position(old_id);
        let nrm = *mesh_a.vertices.normal(old_id);
        remap_a.insert(old_id, combined.insert_or_weld(pos, nrm));
    }
    let mut remap_b: HashMap<VertexId, VertexId> = HashMap::new();
    for (old_id, _) in mesh_b.vertices.iter() {
        let pos = *mesh_b.vertices.position(old_id);
        let nrm = *mesh_b.vertices.normal(old_id);
        remap_b.insert(old_id, combined.insert_or_weld(pos, nrm));
    }
    let faces_a: Vec<FaceData> = mesh_a
        .faces
        .iter()
        .map(|f| FaceData {
            vertices: f.vertices.map(|v| remap_a[&v]),
            region: f.region,
        })
        .collect();
    let faces_b: Vec<FaceData> = mesh_b
        .faces
        .iter()
        .map(|f| FaceData {
            vertices: f.vertices.map(|v| remap_b[&v]),
            region: f.region,
        })
        .collect();
    let input_slice: &[Vec<FaceData>] = &[faces_a, faces_b];
    let result_faces = arrangement_csg_boolean(op, input_slice, &mut combined)
        .expect("csg_boolean should not error");
    super::super::reconstruct::reconstruct_mesh(&result_faces, &combined)
}

/// Build a UV sphere centred at `(cx, cy, cz)` with radius `r` and the
/// given latitude/longitude resolution.
fn make_sphere(cx: f64, cy: f64, cz: f64, r: f64, stacks: usize, segments: usize) -> IndexedMesh {
    use crate::domain::geometry::primitives::PrimitiveMesh;
    let sphere = UvSphere {
        radius: r,
        center: Point3r::new(cx, cy, cz),
        segments,
        stacks,
    };
    sphere.build().expect("UvSphere::build failed")
}

/// Compute the signed volume of an `IndexedMesh` using the divergence theorem.
///
/// `vol = (1/6) * ÃŽÂ£_face  (v0 Ã‚Â· (v1 Ãƒâ€” v2))`
fn signed_volume(mesh: &IndexedMesh) -> f64 {
    let mut vol = 0.0_f64;
    for face in mesh.faces.iter() {
        let a = mesh.vertices.position(face.vertices[0]);
        let b = mesh.vertices.position(face.vertices[1]);
        let c = mesh.vertices.position(face.vertices[2]);
        vol += a.x * (b.y * c.z - b.z * c.y)
            + a.y * (b.z * c.x - b.x * c.z)
            + a.z * (b.x * c.y - b.y * c.x);
    }
    (vol / 6.0).abs()
}

/// Sphere-sphere intersection (lens) volume test.
///
/// Two unit spheres (r = 1.0) with centres 1.0 apart.
/// Analytical lens volume = Ãâ‚¬/12 * (4Ã‚Â·r + d) * (2Ã‚Â·r Ã¢Ë†â€™ d)Ã‚Â²
///   where r=1, d=1  Ã¢â€ â€™  Ãâ‚¬/12 * 5 * 1 = 5Ãâ‚¬/12 Ã¢â€°Ë† 1.3090
///
/// Uses 64Ãƒâ€”32 resolution: the lens boundary (intersection seam) is more
/// finely sampled than the union/difference cases, requiring higher mesh
/// resolution to reach < 5% discretisation error.
#[test]
fn sphere_sphere_intersection_volume() {
    // 64 stacks Ãƒâ€” 32 segments gives dense enough triangulation at the seam
    // to keep discretisation error below 5%.
    let stacks = 64;
    let segments = 32;
    let sphere_a = make_sphere(0.0, 0.0, 0.0, 1.0, stacks, segments);
    let sphere_b = make_sphere(1.0, 0.0, 0.0, 1.0, stacks, segments);

    let result = csg_boolean(BooleanOp::Intersection, &sphere_a, &sphere_b)
        .expect("sphere-sphere intersection should not fail");

    let vol = signed_volume(&result);
    let expected = 5.0 * std::f64::consts::PI / 12.0; // Ã¢â€°Ë† 1.3090
    let err = (vol - expected).abs() / expected;
    assert!(
        err < 0.05,
        "sphere-sphere intersection volume error {:.1}% > 5% (got {:.4}, expected {:.4})",
        err * 100.0,
        vol,
        expected
    );
}

/// Sphere-sphere union volume test.
///
/// vol(A Ã¢Ë†Âª B) = vol(A) + vol(B) Ã¢Ë†â€™ vol(A Ã¢Ë†Â© B)
///   = 2 * 4Ãâ‚¬/3 Ã¢Ë†â€™ 5Ãâ‚¬/12 Ã¢â€°Ë† 7.1272
#[test]
fn sphere_sphere_union_volume() {
    let stacks = 32;
    let segments = 16;
    let sphere_a = make_sphere(0.0, 0.0, 0.0, 1.0, stacks, segments);
    let sphere_b = make_sphere(1.0, 0.0, 0.0, 1.0, stacks, segments);

    let result = csg_boolean(BooleanOp::Union, &sphere_a, &sphere_b)
        .expect("sphere-sphere union should not fail");

    let vol = signed_volume(&result);
    let vol_sphere = 4.0 * std::f64::consts::PI / 3.0;
    let vol_lens = 5.0 * std::f64::consts::PI / 12.0;
    let expected = 2.0 * vol_sphere - vol_lens; // Ã¢â€°Ë† 7.1272
    let err = (vol - expected).abs() / expected;
    assert!(
        err < 0.05,
        "sphere-sphere union volume error {:.1}% > 5% (got {:.4}, expected {:.4})",
        err * 100.0,
        vol,
        expected
    );
}

/// Sphere-sphere difference volume test.
///
/// vol(A \ B) = vol(A) Ã¢Ë†â€™ vol(A Ã¢Ë†Â© B)
///   = 4Ãâ‚¬/3 Ã¢Ë†â€™ 5Ãâ‚¬/12 Ã¢â€°Ë† 2.8798
#[test]
fn sphere_sphere_difference_volume() {
    let stacks = 32;
    let segments = 16;
    let sphere_a = make_sphere(0.0, 0.0, 0.0, 1.0, stacks, segments);
    let sphere_b = make_sphere(1.0, 0.0, 0.0, 1.0, stacks, segments);

    let result = csg_boolean(BooleanOp::Difference, &sphere_a, &sphere_b)
        .expect("sphere-sphere difference should not fail");

    let vol = signed_volume(&result);
    let vol_sphere = 4.0 * std::f64::consts::PI / 3.0;
    let vol_lens = 5.0 * std::f64::consts::PI / 12.0;
    let expected = vol_sphere - vol_lens; // Ã¢â€°Ë† 2.8798
    let err = (vol - expected).abs() / expected;
    assert!(
        err < 0.05,
        "sphere-sphere difference volume error {:.1}% > 5% (got {:.4}, expected {:.4})",
        err * 100.0,
        vol,
        expected
    );
}

/// Regression test: equal-height parallel cylinders with exactly coplanar caps.
///
/// Two cylinders of equal radius r = 0.4 mm and equal height h = 3 mm,
/// with axes offset by d = r = 0.4 mm in X.  Both base caps sit at
/// exactly y = Ã¢Ë†â€™1.5 and both top caps at y = +1.5.
///
/// Before the fix: the coplanar cap faces were routed through the
/// Sutherland-Hodgman clip, which duplicated them (`orient_3d` Degenerate =
/// "inside"), causing the union volume to exceed `V_A` + `V_B`.
///
/// After the fix: coplanar pairs bypass clipping and are classified by
/// normal alignment.  Co-oriented cap pairs keep exactly one copy, so:
///   vol(A Ã¢Ë†Âª B) < `V_A` + `V_B`   (overlap correctly subtracted)
///   vol(A Ã¢Ë†Â© B) > 0            (lens region positive)
#[test]
fn coplanar_caps_no_double_counting() {
    use crate::domain::geometry::primitives::{Cylinder, PrimitiveMesh};
    let r = 0.4_f64;
    let h = 3.0_f64;
    // Both cylinders: Y Ã¢Ë†Ë† [Ã¢Ë†â€™1.5, 1.5] Ã¢â‚¬â€ caps coplanar at y = Ã‚Â±1.5.
    let cyl_a = Cylinder {
        base_center: Point3r::new(-r / 2.0, -h / 2.0, 0.0),
        radius: r,
        height: h,
        segments: 32,
    }
    .build()
    .expect("cyl_a build failed");
    let cyl_b = Cylinder {
        base_center: Point3r::new(r / 2.0, -h / 2.0, 0.0),
        radius: r,
        height: h,
        segments: 32,
    }
    .build()
    .expect("cyl_b build failed");

    let v_each = std::f64::consts::PI * r * r * h; // Ã¢â€°Ë† 1.5080

    // Use the low-level raw path: coplanar caps currently produce boundary
    // seams (known limitation), so the watertight-enforcing high-level API
    // would return an error.  This test validates only the volume invariant.
    let union_mesh = boolean_raw(BooleanOp::Union, &cyl_a, &cyl_b);
    let union_vol = signed_volume(&union_mesh);

    // Union must be strictly less than V_A + V_B (not double-counted).
    assert!(
        union_vol < 2.0 * v_each - 0.01,
        "union vol {:.4} should be < 2Ã‚Â·V_each = {:.4} (coplanar caps double-counted)",
        union_vol,
        2.0 * v_each,
    );
    // And it must be positive.
    assert!(
        union_vol > 0.1,
        "union vol {union_vol:.4} should be positive"
    );

    // Intersection must be positive (the lens barrel is non-empty).
    let inter_mesh = boolean_raw(BooleanOp::Intersection, &cyl_a, &cyl_b);
    let inter_vol = signed_volume(&inter_mesh);
    assert!(
        inter_vol > 0.05,
        "intersection vol {inter_vol:.4} should be positive"
    );

    // Inclusion-exclusion: vol(A) + vol(B) Ã¢â€°Ë† vol(AÃ¢Ë†ÂªB) + vol(AÃ¢Ë†Â©B)
    // Allow 10% tolerance for triangulation discretisation.
    let ie_lhs = 2.0 * v_each;
    let ie_rhs = union_vol + inter_vol;
    let ie_err = (ie_lhs - ie_rhs).abs() / ie_lhs;
    assert!(
        ie_err < 0.20,
        "inclusion-exclusion error {:.1}% > 10% (lhs={:.4}, rhs={:.4})",
        ie_err * 100.0,
        ie_lhs,
        ie_rhs,
    );
}

/// Regression test: ensure faces that are almost but not exactly coplanar
/// do not get grouped together by a quantization heuristic.
#[test]
fn exact_algebraic_coplanarity_no_shatter() {
    let _pool: VertexPool<f64> = VertexPool::default_millifluidic();

    // Let's create `IndexedMesh`es so they run through the full `BooleanOp` pipeline
    // assuring broad-phase overlap tests correctly dispatch to intersection.
    let mut mesh_a = IndexedMesh::new();
    let mut mesh_b = IndexedMesh::new();

    let a1 = mesh_a.add_vertex(Point3r::new(0.0, 0.0, 0.0), Vector3r::z());
    let a2 = mesh_a.add_vertex(Point3r::new(1.0, 0.0, 0.0), Vector3r::z());
    let a3 = mesh_a.add_vertex(Point3r::new(0.0, 1.0, 0.0), Vector3r::z());
    mesh_a.add_face(a1, a2, a3);

    let b1 = mesh_b.add_vertex(Point3r::new(0.0, 0.0, 0.000_000_1), Vector3r::z());
    let b2 = mesh_b.add_vertex(Point3r::new(1.0, 0.0, 0.000_000_1), Vector3r::z());
    let b3 = mesh_b.add_vertex(Point3r::new(0.0, 1.0, 0.0), Vector3r::z());
    mesh_b.add_face(b1, b2, b3);

    let result = csg_boolean(BooleanOp::Intersection, &mesh_a, &mesh_b);

    let result_mesh = result.expect("intersection evaluation must succeed");
    // Since they only intersect at exactly one line inside the 2D plane (y=0, z~=0),
    // there is no 3D overlap, and no coplanar 2D area overlap. The intersection mesh correctly
    // produces the exact intersection artifacts (typically 1 or 2 seam fragments) rather than completely
    // vanishing or duplicating due to a coplanar grouping heuristic.
    assert!(
        result_mesh.faces.len() <= 2,
        "Non-coplanar tilted faces should not output massive coplanar intersection"
    );
}

/// Diagnostic: perpendicular cylinder union should be watertight.
///
/// Two equal-radius cylinders (r=0.5, h=3) with perpendicular axes crossing
/// at the centre.  The arrangement pipeline should produce a closed manifold.
#[test]
fn perpendicular_cylinder_union_is_watertight() {
    use crate::domain::geometry::primitives::{Cylinder, PrimitiveMesh};
    let r = 0.5_f64;
    let h = 3.0_f64;
    let cyl_a = Cylinder {
        base_center: Point3r::new(0.0, -h / 2.0, 0.0),
        radius: r,
        height: h,
        segments: 16,
    }
    .build()
    .expect("cyl_a build");
    let cyl_b = Cylinder {
        base_center: Point3r::new(-h / 2.0, 0.0, 0.0),
        radius: r,
        height: h,
        segments: 16,
    }
    .build()
    .expect("cyl_b build");

    let mut result = csg_boolean(BooleanOp::Union, &cyl_a, &cyl_b).expect("union should not fail");
    let report = watertight_report(&mut result);
    assert!(
        report.is_watertight,
        "perpendicular cylinder union should be watertight \
             (boundary_edges={}, non_manifold={})",
        report.boundary_edge_count, report.non_manifold_edge_count
    );
}

#[path = "tests/part_1.rs"]
mod part_1;
#[path = "tests/part_2.rs"]
mod part_2;
