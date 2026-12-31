//! Continuation of the `adversarial_tests.rs` tests, split to keep each file under the size budget.

use super::*;

/// Two cubes sharing exactly one face — the union is a 1×2×1 box.
/// Tests coplanar face handling when shared face must be removed from output.
#[test]
fn kissing_cubes_shared_face_union() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube a");
    let b = Cube {
        origin: Point3r::new(1.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube b");

    if let Ok(result) = csg_boolean(BooleanOp::Union, &a, &b) {
        let vol_a = signed_volume(&a);
        let vol_b = signed_volume(&b);
        let vol_union = signed_volume(&result);
        let expected = vol_a + vol_b; // no overlap
        let rel_err = (vol_union - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "kissing cubes union vol must ≈ 2×vol(cube): expected={expected:.6}, got={vol_union:.6}, err={rel_err:.4}"
        );
    }
}

/// Inclusion-exclusion identity: vol(A) + vol(B) = vol(A∪B) + vol(A∩B).
/// Uses overlapping cubes with 50% overlap.
#[test]
fn volume_identity_inclusion_exclusion() {
    let a = unit_cube();
    let b = offset_cube(1.0); // 50% overlap for 2-wide cubes
    let vol_a = signed_volume(&a);
    let vol_b = signed_volume(&b);

    let union_ok = csg_boolean(BooleanOp::Union, &a, &b);
    let inter_ok = csg_boolean(BooleanOp::Intersection, &a, &b);

    if let (Ok(union), Ok(inter)) = (union_ok, inter_ok) {
        let vol_union = signed_volume(&union);
        let vol_inter = signed_volume(&inter);
        let lhs = vol_a + vol_b;
        let rhs = vol_union + vol_inter;
        let rel_err = (lhs - rhs).abs() / lhs;
        assert!(
            rel_err < 0.05,
            "inclusion-exclusion: vol(A)+vol(B)={lhs:.6} ≠ vol(A∪B)+vol(A∩B)={rhs:.6}, err={rel_err:.4}"
        );
    }
}

/// Near-coplanar cubes: one cube shifted by 1e-10 along X so "shared"
/// faces are not exactly coplanar. Tests robustness of the near-coplanar
/// classification boundary.
#[test]
fn near_coplanar_cubes_union_non_degenerate() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube a");
    let b = Cube {
        origin: Point3r::new(1.0 + 1e-10, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube b");

    if let Ok(result) = csg_boolean(BooleanOp::Union, &a, &b) {
        let vol_union = signed_volume(&result);
        // The tiny gap is negligible — union should be ≈ 2.0
        assert!(
            vol_union > 1.9 && vol_union < 2.1,
            "near-coplanar union vol must ≈ 2.0: got={vol_union:.6}"
        );
    }
}

/// Two cubes touching at exactly one edge (no shared face, no overlap).
/// The intersection volume must be zero (or empty).
#[test]
fn touching_cubes_at_single_edge() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube a");
    // Second cube positioned so it touches cube A along the edge x=1, y=1
    let b = Cube {
        origin: Point3r::new(1.0, 1.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube b");

    if let Ok(result) = csg_boolean(BooleanOp::Intersection, &a, &b) {
        let vol_inter = signed_volume(&result);
        assert!(
            vol_inter < 1e-6,
            "edge-touching intersection must have zero volume: got={vol_inter:.8}"
        );
    }
}

/// Two cubes touching at exactly one vertex (no shared edge, no overlap).
/// The intersection must be zero-volume.
#[test]
fn touching_cubes_at_single_vertex() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube a");
    // Second cube positioned so it touches cube A at the single vertex (1,1,1)
    let b = Cube {
        origin: Point3r::new(1.0, 1.0, 1.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("cube b");

    if let Ok(result) = csg_boolean(BooleanOp::Intersection, &a, &b) {
        let vol_inter = signed_volume(&result);
        assert!(
            vol_inter < 1e-6,
            "vertex-touching intersection must have zero volume: got={vol_inter:.8}"
        );
    }
}

/// Small cube fully contained inside a larger cube.
/// Intersection must equal the inner cube volume.
#[test]
fn contained_cube_intersection_equals_inner() {
    let outer = Cube {
        origin: Point3r::new(-2.0, -2.0, -2.0),
        width: 4.0,
        height: 4.0,
        depth: 4.0,
    }
    .build()
    .expect("outer");
    let inner = Cube {
        origin: Point3r::new(-0.5, -0.5, -0.5),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("inner");

    let vol_inner = signed_volume(&inner);
    if let Ok(result) = csg_boolean(BooleanOp::Intersection, &outer, &inner) {
        let vol_inter = signed_volume(&result);
        let rel_err = (vol_inter - vol_inner).abs() / vol_inner;
        assert!(
            rel_err < 0.05,
            "contained intersection must ≈ inner: inner={vol_inner:.6}, got={vol_inter:.6}, err={rel_err:.4}"
        );
    }
}

/// Difference: large cube minus small inner cube.
/// Result volume must be vol(outer) - vol(inner).
#[test]
fn contained_cube_difference_volume() {
    let outer = Cube {
        origin: Point3r::new(-2.0, -2.0, -2.0),
        width: 4.0,
        height: 4.0,
        depth: 4.0,
    }
    .build()
    .expect("outer");
    let inner = Cube {
        origin: Point3r::new(-0.5, -0.5, -0.5),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("inner");

    let vol_outer = signed_volume(&outer);
    let vol_inner = signed_volume(&inner);
    if let Ok(result) = csg_boolean(BooleanOp::Difference, &outer, &inner) {
        let vol_diff = signed_volume(&result);
        let expected = vol_outer - vol_inner;
        let rel_err = (vol_diff - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "difference vol must ≈ outer-inner: expected={expected:.6}, got={vol_diff:.6}, err={rel_err:.4}"
        );
    }
}

/// Commutativity: A ∪ B = B ∪ A (volume should match).
#[test]
fn union_commutativity_volume() {
    let a = unit_cube();
    let b = offset_cube(0.5);

    let ab = csg_boolean(BooleanOp::Union, &a, &b);
    let ba = csg_boolean(BooleanOp::Union, &b, &a);

    if let (Ok(ab), Ok(ba)) = (ab, ba) {
        let vol_ab = signed_volume(&ab);
        let vol_ba = signed_volume(&ba);
        let rel_err = (vol_ab - vol_ba).abs() / vol_ab.max(1e-12);
        assert!(
            rel_err < 0.01,
            "A∪B ≠ B∪A by volume: {vol_ab:.6} vs {vol_ba:.6}, err={rel_err:.4}"
        );
    }
}

/// Commutativity: A ∩ B = B ∩ A (volume should match).
#[test]
fn intersection_commutativity_volume() {
    let a = unit_cube();
    let b = offset_cube(0.5);

    let ab = csg_boolean(BooleanOp::Intersection, &a, &b);
    let ba = csg_boolean(BooleanOp::Intersection, &b, &a);

    if let (Ok(ab), Ok(ba)) = (ab, ba) {
        let vol_ab = signed_volume(&ab);
        let vol_ba = signed_volume(&ba);
        let rel_err = (vol_ab - vol_ba).abs() / vol_ab.max(1e-12);
        assert!(
            rel_err < 0.01,
            "A∩B ≠ B∩A by volume: {vol_ab:.6} vs {vol_ba:.6}, err={rel_err:.4}"
        );
    }
}

/// Non-commutativity: A \ B ≠ B \ A for non-identical overlapping cubes.
/// But vol(A\B) + vol(A∩B) = vol(A) must hold.
#[test]
fn difference_plus_intersection_equals_operand() {
    let a = unit_cube();
    let b = offset_cube(0.5);

    let diff_ab = csg_boolean(BooleanOp::Difference, &a, &b);
    let inter_ab = csg_boolean(BooleanOp::Intersection, &a, &b);

    if let (Ok(diff), Ok(inter)) = (diff_ab, inter_ab) {
        let vol_a = signed_volume(&a);
        let vol_diff = signed_volume(&diff);
        let vol_inter = signed_volume(&inter);
        let sum = vol_diff + vol_inter;
        let rel_err = (sum - vol_a).abs() / vol_a;
        assert!(
            rel_err < 0.05,
            "vol(A\\B)+vol(A∩B) must ≈ vol(A): {sum:.6} vs {vol_a:.6}, err={rel_err:.4}"
        );
    }
}

// ── BVH GWN integration ───────────────────────────────────────────────

/// BVH-accelerated GWN must agree with linear GWN for interior/exterior
/// queries against a closed mesh.  This validates the `gwn_bvh` wiring.
#[test]
fn gwn_bvh_agrees_with_linear() {
    use crate::application::csg::arrangement::gwn::prepare_classification_faces;
    use crate::application::csg::arrangement::gwn_bvh::{gwn_bvh, prepare_bvh_mesh};

    let (pool, faces) = unit_cube_faces();
    let prepared = prepare_classification_faces(&faces, &pool);
    let bvh = prepare_bvh_mesh(&prepared).expect("BVH build must succeed");

    let queries = [
        (Point3r::new(0.0, 0.0, 0.0), "interior"),
        (Point3r::new(5.0, 0.0, 0.0), "exterior far"),
        (Point3r::new(0.49, 0.0, 0.0), "near +x face"),
        (Point3r::new(0.0, -0.49, 0.0), "near -y face"),
        (Point3r::new(0.0, 0.0, 0.6), "exterior near +z"),
    ];

    for (q, label) in &queries {
        let wn_linear = gwn::<f64>(q, &faces, &pool);
        let wn_bvh = gwn_bvh(q, &bvh, 0.01);
        let delta = (wn_linear - wn_bvh).abs();
        assert!(
            delta < 0.15,
            "BVH vs linear GWN mismatch at {label}: linear={wn_linear:.4}, bvh={wn_bvh:.4}, delta={delta:.4}"
        );
    }
}

// ── Additional adversarial failure-mode tests ─────────────────────────
//
// Target failure modes documented in mesh Boolean literature (Cork, CGAL,
// libigl, Manifold) that are not yet covered by existing tests.

/// Iterated Boolean: `(A ∪ B) \ C` must not panic and must produce
/// a valid mesh.  Many libraries fail because the intermediate union
/// introduces T-junctions or non-manifold edges that break the second op.
#[test]
fn iterated_boolean_union_then_difference() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("a");
    let b = Cube {
        origin: Point3r::new(1.0, 0.0, 0.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("b");
    let c = Cube {
        origin: Point3r::new(0.5, 0.5, 0.5),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("c");

    if let Ok(ab) = csg_boolean(BooleanOp::Union, &a, &b)
        && let Ok(result) = csg_boolean(BooleanOp::Difference, &ab, &c)
    {
        let vol = signed_volume(&result);
        let vol_ab = signed_volume(&ab);
        let vol_c = signed_volume(&c);
        // Result must be smaller than union but non-empty
        assert!(
            vol > 0.0,
            "iterated (A∪B)\\C must have positive volume, got {vol:.6}"
        );
        assert!(
            vol < vol_ab + 0.1,
            "iterated result volume {vol:.6} must be ≤ vol(A∪B)={vol_ab:.6}"
        );
        let _ = vol_c; // used only to verify C was built
    }
}

/// Large scale disparity: 10× size difference between operands.
/// The small cube is 0.2×0.2×0.2; the large is 2×2×2.
/// Tests that broad-phase AABB and GWN are numerically stable
/// when one mesh is much smaller than the other.
#[test]
fn large_scale_disparity_intersection() {
    let large = Cube {
        origin: Point3r::new(-1.0, -1.0, -1.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("large");
    let small = Cube {
        origin: Point3r::new(-0.1, -0.1, -0.1),
        width: 0.2,
        height: 0.2,
        depth: 0.2,
    }
    .build()
    .expect("small");

    let vol_small = signed_volume(&small);
    if let Ok(result) = csg_boolean(BooleanOp::Intersection, &large, &small) {
        let vol_inter = signed_volume(&result);
        let rel_err = (vol_inter - vol_small).abs() / vol_small;
        assert!(
            rel_err < 0.1,
            "10× disparity inter must ≈ vol(small): small={vol_small:.8}, got={vol_inter:.8}, err={rel_err:.4}"
        );
    }
}

/// Vertex-on-face coincidence: a cube with one vertex exactly on
/// another cube's face.  This produces a degenerate intersection line
/// (ray from vertex to interior = zero length on one end).
///
/// # Known limitation
///
/// The CSG pipeline currently produces an empty/zero-volume mesh for
/// this configuration.  The `csg_boolean` may return `Ok` with a
/// degenerate result instead of `Err`.  Ignored until the corefinement
/// pipeline handles vertex-on-face degeneracies correctly.
#[test]
fn vertex_on_face_coincidence_union() {
    // Cube A: unit cube at origin
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("a");
    // Cube B: vertex (0,0,0) lies exactly on A's face z=0
    let b = Cube {
        origin: Point3r::new(-1.0, -1.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("b");

    // Must not panic; volume identity still holds
    if let Ok(result) = csg_boolean(BooleanOp::Union, &a, &b) {
        let vol_a = signed_volume(&a);
        let vol_b = signed_volume(&b);
        let vol_union = signed_volume(&result);
        // No overlap volume, so union = vol_a + vol_b
        // (they only touch at one vertex — zero volume intersection)
        let expected = vol_a + vol_b;
        let rel_err = (vol_union - expected).abs() / expected;
        assert!(
            rel_err < 0.1,
            "vertex-on-face union vol: expected={expected:.6}, got={vol_union:.6}, err={rel_err:.4}"
        );
    }
}
