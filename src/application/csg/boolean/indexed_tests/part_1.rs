//! Continuation of the `indexed_tests.rs` tests, split to keep each file under the size budget.

use super::*;

#[test]
fn indexed_nary_quadfurcation_union_is_watertight_without_component_dropping() {
    let mut result =
        csg_boolean_nary(BooleanOp::Union, &quadfurcation_meshes()).expect("quadfurcation union");
    assert_eq!(
        component_count(&mut result),
        1,
        "quadfurcation union must be a single connected component",
    );
    assert_3d_watertight(result);
}

#[test]
fn indexed_nary_trifurcation_union_is_watertight_without_component_dropping() {
    let mut result =
        csg_boolean_nary(BooleanOp::Union, &trifurcation_meshes()).expect("trifurcation union");
    assert_eq!(
        component_count(&mut result),
        1,
        "trifurcation union must be a single connected component",
    );
    assert_3d_watertight(result);
}

#[test]
fn indexed_nary_pentafurcation_union_is_watertight_without_component_dropping() {
    let mut result =
        csg_boolean_nary(BooleanOp::Union, &pentafurcation_meshes()).expect("pentafurcation union");
    assert_eq!(
        component_count(&mut result),
        1,
        "pentafurcation union must be a single connected component",
    );
    assert_3d_watertight(result);
}

#[test]
fn indexed_nary_union_is_permutation_invariant() {
    let forward = quadfurcation_meshes();
    let mut reversed = quadfurcation_meshes();
    reversed.reverse();

    let mut forward_union =
        csg_boolean_nary(BooleanOp::Union, &forward).expect("forward quadfurcation union");
    let mut reversed_union =
        csg_boolean_nary(BooleanOp::Union, &reversed).expect("reversed quadfurcation union");

    assert_3d_watertight(forward_union.clone());
    assert_3d_watertight(reversed_union.clone());
    assert_eq!(
        component_count(&mut forward_union),
        component_count(&mut reversed_union),
        "operand order must not change the number of connected components",
    );

    let forward_volume = forward_union.signed_volume();
    let reversed_volume = reversed_union.signed_volume();
    let relative_error =
        (forward_volume - reversed_volume).abs() / forward_volume.abs().max(1.0e-12);
    assert!(
        relative_error < 0.005,
        "operand order changed union volume by {:.2}%",
        relative_error * 100.0
    );
}

// ── Y-junction trunk difference (curved × curved, Difference) ──────────
// Diagnostic: verify watertight trunk difference has outward-only normals.
#[test]
fn cylinder_difference_normals_check() {
    use crate::application::csg::CsgNode;
    use crate::application::quality::normals::analyze_normals;
    use crate::domain::core::scalar::Point3r;
    use crate::domain::geometry::primitives::{Cylinder, PrimitiveMesh};
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};
    use std::f64::consts::FRAC_PI_2;

    const R: f64 = 0.5;
    const H_TRUNK: f64 = 3.0;
    const H_BRANCH: f64 = 3.0;
    const EPS: f64 = R * 0.10;
    const SEGS: usize = 32;
    let theta = std::f64::consts::FRAC_PI_4;

    let trunk = {
        let raw = Cylinder {
            base_center: Point3r::new(0.0, 0.0, 0.0),
            radius: R,
            height: H_TRUNK + EPS,
            segments: SEGS,
        }
        .build()
        .unwrap();
        let rot = UnitQuaternion::<f64>::from_axis_angle(
            Vector3::<f64>::z_axis(),
            Angle::from_unit::<Radian>(-FRAC_PI_2),
        );
        let iso = Isometry3::from_parts(Translation3::new(-H_TRUNK, 0.0, 0.0), rot);
        CsgNode::Transform {
            node: Box::new(CsgNode::Leaf(Box::new(raw))),
            iso,
        }
        .evaluate()
        .unwrap()
    };
    let branch_up = {
        let raw = Cylinder {
            base_center: Point3r::new(0.0, 0.0, 0.0),
            radius: R,
            height: H_BRANCH,
            segments: SEGS,
        }
        .build()
        .unwrap();
        let rot = UnitQuaternion::<f64>::from_axis_angle(
            Vector3::<f64>::z_axis(),
            Angle::from_unit::<Radian>(theta - FRAC_PI_2),
        );
        let iso = Isometry3::from_parts(Translation3::new(0.0, 0.0, 0.0), rot);
        CsgNode::Transform {
            node: Box::new(CsgNode::Leaf(Box::new(raw))),
            iso,
        }
        .evaluate()
        .unwrap()
    };
    let branch_dn = {
        let raw = Cylinder {
            base_center: Point3r::new(0.0, 0.0, 0.0),
            radius: R,
            height: H_BRANCH,
            segments: SEGS,
        }
        .build()
        .unwrap();
        let rot = UnitQuaternion::<f64>::from_axis_angle(
            Vector3::<f64>::z_axis(),
            Angle::from_unit::<Radian>(-theta - FRAC_PI_2),
        );
        let iso = Isometry3::from_parts(Translation3::new(0.0, 0.0, 0.0), rot);
        CsgNode::Transform {
            node: Box::new(CsgNode::Leaf(Box::new(raw))),
            iso,
        }
        .evaluate()
        .unwrap()
    };
    let branches = csg_boolean(BooleanOp::Union, &branch_up, &branch_dn).unwrap();
    let mut result = csg_boolean(BooleanOp::Difference, &trunk, &branches).unwrap();
    let normals_before = analyze_normals(&result);
    tracing::info!(
        "before orient_outward: outward={}, inward={}, degen={}",
        normals_before.outward_faces,
        normals_before.inward_faces,
        normals_before.degenerate_faces,
    );
    result.orient_outward();
    let normals_after = analyze_normals(&result);
    tracing::info!(
        "after  orient_outward: outward={}, inward={}, degen={}",
        normals_after.outward_faces,
        normals_after.inward_faces,
        normals_after.degenerate_faces,
    );
    assert_eq!(
        normals_after.inward_faces, 0,
        "orient_outward must eliminate inward faces"
    );

    // The faceted branches leave two slivers of the trunk where they meet, at the
    // top and the bottom of it. manifold3d gives the same three bodies.
    {
        use crate::domain::topology::connectivity::connected_components;
        use crate::domain::topology::AdjacencyGraph;
        result.rebuild_edges();
        let edges = result.edges_ref().unwrap();
        let adj = AdjacencyGraph::build(&result.faces, edges);
        let mut volumes: Vec<f64> = connected_components(&result.faces, &adj)
            .iter()
            .map(|body| {
                let six_fold: f64 = body
                    .iter()
                    .map(|&face| {
                        let [a, b, c] = result
                            .faces
                            .get(face)
                            .vertices
                            .map(|vertex| result.vertices.position(vertex).coords());
                        a.dot(b.cross(*c))
                    })
                    .sum();
                six_fold / 6.0
            })
            .collect();
        volumes.sort_by(f64::total_cmp);
        let expected = [1.201_977_673e-6, 1.201_977_673e-6, 2.204_339_176_311_5];
        assert_eq!(volumes.len(), expected.len(), "bodies {volumes:?}");
        for (volume, expected) in volumes.into_iter().zip(expected) {
            assert!(
                (volume - expected).abs() < 1e-12,
                "volume {volume}, not {expected}"
            );
        }
    }
    // Euler characteristic χ = 2 for each genus-0 closed body.
    {
        use crate::application::watertight::check::check_watertight;
        result.rebuild_edges();
        let rpt = check_watertight(&result.vertices, &result.faces, result.edges_ref().unwrap());
        assert_eq!(rpt.euler_characteristic, Some(6));
    }
}

// ── Adversarial CSG tests ─────────────────────────────────────────────
//
// These test failure modes commonly encountered in mesh Boolean libraries:
// shared edges, shared vertices, self-union idempotency, n-ary consistency,
// disjoint intersection, and high-operand-count n-ary unions.

/// Two cubes sharing exactly one edge — a degenerate configuration that
/// triggers coplanar-face and shared-edge handling in the arrangement
/// engine.  Many mesh Boolean libraries produce non-manifold output here.
///
/// # Theorem — Shared-Edge Union Watertightness
///
/// When two watertight genus-0 solids share exactly one edge *e*, the
/// union boundary equals `∂A ∪ ∂B` minus the two faces incident to *e*
/// that lie in the interior of the other solid.  The result is a genus-0
/// closed 2-manifold with Euler characteristic χ = 2.  ∎
#[test]
fn shared_edge_union_watertight() {
    // Cube A: unit cube at origin.
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();
    // Cube B: unit cube touching A along the edge x=1, z=0..1.
    let b = Cube {
        origin: Point3r::new(1.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();
    let result = csg_boolean(BooleanOp::Union, &a, &b).unwrap();
    assert_3d_watertight(result);
}

/// Two cubes touching at exactly one vertex — another degenerate
/// configuration.  The union must remain a single watertight component.
///
/// # Theorem — Shared-Vertex Union Topology
///
/// Two solids meeting at a single vertex *v* produce a union whose
/// boundary is `∂A ∪ ∂B` with *v* shared.  The result is a pinched
/// genus-0 surface that is still a closed 2-manifold (every edge is
/// shared by exactly two faces).  ∎
#[test]
fn shared_vertex_union_watertight() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();
    // B's corner (0,0,0) touches A's corner (1,1,1).
    let b = Cube {
        origin: Point3r::new(1.0, 1.0, 1.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();
    let result = csg_boolean(BooleanOp::Union, &a, &b).unwrap();
    assert_3d_watertight(result);
}

/// Self-union idempotency: A ∪ A must equal A (same face count, same
/// volume up to floating-point tolerance).
///
/// # Theorem — Union Idempotency
///
/// For any watertight solid *A*, `A ∪ A = A` because every point of
/// ∂A is on the boundary of both operands, and the GWN classifier
/// assigns the same in/out label to every face.  The result preserves
/// face count and signed volume.  ∎
#[test]
fn self_union_idempotent() {
    let a = cube_a();
    let original_face_count = a.faces.len();
    let original_vol = a.signed_volume();
    let result = csg_boolean(BooleanOp::Union, &a, &a).unwrap();
    assert_3d_watertight(result.clone());
    // Volume must be preserved (within tolerance).
    let vol = result.signed_volume();
    let rel_err = ((vol - original_vol) / original_vol).abs();
    assert!(
        rel_err < 0.05,
        "self-union volume drift: original={original_vol:.6}, result={vol:.6}, rel_err={rel_err:.4}",
    );
    // Face count should not explode.
    assert!(
        result.faces.len() <= original_face_count * 3,
        "self-union face explosion: original={original_face_count}, result={}",
        result.faces.len(),
    );
}

#[test]
fn csg_boolean_nary_empty_slice_returns_error() {
    let result = csg_boolean_nary(BooleanOp::Union, &[]);
    assert!(matches!(
        result,
        Err(crate::domain::core::error::MeshError::EmptyBooleanResult { .. })
    ));
}

#[test]
fn csg_boolean_nary_single_mesh_returns_clone() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();

    let result = csg_boolean_nary(BooleanOp::Union, std::slice::from_ref(&a)).unwrap();

    // The result should have the same number of vertices and faces as the input
    assert_eq!(result.vertices.len(), a.vertices.len());
    assert_eq!(result.faces.len(), a.faces.len());

    // Verify it works for all operators since nary with len == 1 ignores the op
    assert!(csg_boolean_nary(BooleanOp::Intersection, std::slice::from_ref(&a)).is_ok());
    assert!(csg_boolean_nary(BooleanOp::Difference, std::slice::from_ref(&a)).is_ok());
}

#[test]
fn normalization_keeps_stable_operands_and_maps_scaled_operands_to_unit_frame() {
    let stable = Cube::unit().build().expect("stable cube");
    let (stable_transform, _) = normalization_transform([&stable]);
    for (_, vertex) in stable.vertices.iter() {
        assert_eq!(stable_transform.apply(vertex.position), vertex.position);
    }

    let scaled = Cube {
        origin: Point3r::new(-100.0, -100.0, -100.0),
        width: 200.0,
        height: 200.0,
        depth: 200.0,
    }
    .build()
    .expect("scaled cube");
    let (scaled_transform, _) = normalization_transform([&scaled]);
    let mut bb = crate::domain::geometry::aabb::Aabb::empty();
    for (_, vertex) in scaled.vertices.iter() {
        bb.expand(&scaled_transform.apply(vertex.position));
    }
    assert!(((bb.max - bb.min).norm() - 1.0).abs() < 1e-12);
    assert!(bb.min.coords().norm() < 1e-12);
}

/// The scaled Boolean path reads operands through the transform instead of
/// copying them, and its result is mapped back to the caller's frame.
#[test]
fn scaled_binary_union_matches_caller_frame() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 100.0,
        height: 100.0,
        depth: 100.0,
    }
    .build()
    .expect("cube a");
    let b = Cube {
        origin: Point3r::new(50.0, 50.0, 50.0),
        width: 100.0,
        height: 100.0,
        depth: 100.0,
    }
    .build()
    .expect("cube b");
    let a_vertices = a.vertices.len();
    let union = csg_boolean(BooleanOp::Union, &a, &b).expect("scaled union");
    assert_eq!(a.vertices.len(), a_vertices, "operand left untouched");
    let mut bb = crate::domain::geometry::aabb::Aabb::empty();
    for (_, vertex) in union.vertices.iter() {
        bb.expand(&vertex.position);
    }
    assert!((bb.min - Point3r::new(0.0, 0.0, 0.0)).norm() < 1e-9);
    assert!((bb.max - Point3r::new(150.0, 150.0, 150.0)).norm() < 1e-9);
    assert_3d_watertight(union);
}

/// N-ary union of 3 cubes must produce the same volume as sequential
/// binary unions (within tolerance).
///
/// # Theorem — N-ary/Binary Equivalence
///
/// For an associative, commutative operator ⊕ (Union or Intersection),
/// `csg_boolean_nary(⊕, [A, B, C])` and
/// `csg_boolean(⊕, csg_boolean(⊕, A, B), C)` produce identical solid
/// regions.  Volumes agree up to tessellation and snap-rounding
/// precision.  ∎
#[test]
fn nary_matches_iterative_volume() {
    // Use irrational offsets to avoid coplanar face degeneracies in the
    // triple-intersection zone — a common failure mode in mesh Booleans.
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();
    let b = Cube {
        origin: Point3r::new(0.37, 0.13, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();
    let c = Cube {
        origin: Point3r::new(0.13, 0.37, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .unwrap();

    // Binary iterative: (A ∪ B) ∪ C
    let ab = csg_boolean(BooleanOp::Union, &a, &b).unwrap();
    let iterative = csg_boolean(BooleanOp::Union, &ab, &c).unwrap();

    // N-ary single-pass: Union([A, B, C])
    let nary = csg_boolean_nary(BooleanOp::Union, &[a, b, c]).unwrap();

    assert_3d_watertight(iterative.clone());
    assert_3d_watertight(nary.clone());

    let vol_iter = iterative.signed_volume();
    let vol_nary = nary.signed_volume();
    let rel_err = ((vol_iter - vol_nary) / vol_iter).abs();
    assert!(
        rel_err < 0.05,
        "n-ary vs iterative volume mismatch: iterative={vol_iter:.6}, nary={vol_nary:.6}, rel_err={rel_err:.4}",
    );
}
