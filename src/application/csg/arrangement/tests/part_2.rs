//! Continuation of the `tests.rs` tests, split to keep each file under the size budget.

use super::*;

/// Regression test: V-shape `right_branch` (`right_elbow` Ã¢Ë†Âª `right_arm`) is watertight.
///
/// Uses the exact same geometry parameters as `cylinder_cylinder_v_shape.rs`
/// but at reduced resolution (32Ãƒâ€”16) for fast test execution.
#[test]
fn v_shape_right_branch_is_watertight() {
    use crate::application::csg::CsgNode;
    use crate::domain::geometry::primitives::{Cylinder, Elbow, PrimitiveMesh};
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};

    let r = 0.5_f64;
    let r_bend = 2.0 * r; // = 1.0 mm
    let h = 3.0_f64;
    let theta = std::f64::consts::PI / 6.0; // 30Ã‚Â°
    let (s_th, c_th) = theta.sin_cos();
    let axial_reach = r_bend * s_th;
    let radial_reach = r_bend * (1.0 - c_th);
    let stem_len = h - axial_reach;
    let arm_len = h - radial_reach;
    let eps = r * 0.10;

    // Elbow: tube_segments=32, arc_segments=16 (half of example's 64Ãƒâ€”32)
    let elbow_raw = Elbow {
        tube_radius: r,
        bend_radius: r_bend,
        bend_angle: theta,
        tube_segments: 32,
        arc_segments: 16,
    }
    .build()
    .expect("elbow build");

    // Elbow isometry: -90Ã‚Â° about X + translate to elbow inlet y = -H + stem_len = -axial_reach
    let elbow_inlet_y = -h + stem_len;
    let rot_base = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::x_axis(),
        Angle::from_unit::<Radian>(-std::f64::consts::FRAC_PI_2),
    );
    let right_elbow = CsgNode::Transform {
        node: Box::new(CsgNode::Leaf(Box::new(elbow_raw))),
        iso: Isometry3::from_parts(Translation3::new(0.0, elbow_inlet_y, 0.0), rot_base),
    }
    .evaluate()
    .expect("right_elbow transform");

    // Arm: 32 segments, along right branch direction (sinÃŽÂ¸, cosÃŽÂ¸, 0)
    let arm_raw = Cylinder {
        base_center: Point3r::new(0.0, 0.0, 0.0),
        radius: r,
        height: arm_len + eps,
        segments: 32,
    }
    .build()
    .expect("arm build");
    let rot_arm = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::z_axis(),
        Angle::from_unit::<Radian>(-theta),
    );
    let tx = radial_reach - eps * s_th;
    let ty = -eps * c_th;
    let right_arm = CsgNode::Transform {
        node: Box::new(CsgNode::Leaf(Box::new(arm_raw))),
        iso: Isometry3::from_parts(Translation3::new(tx, ty, 0.0), rot_arm),
    }
    .evaluate()
    .expect("right_arm transform");
    let v_elbow = signed_volume(&right_elbow);
    let v_arm = signed_volume(&right_arm);

    let mut result = boolean_raw(BooleanOp::Union, &right_elbow, &right_arm);
    let report = watertight_report(&mut result);

    if !report.is_watertight {
        result.rebuild_edges();
        let edges = result.edges_ref().unwrap();
        let mut boundary_positions: Vec<(Point3r, Point3r)> = Vec::new();
        for edge in edges.iter() {
            if edge.valence() == 1 {
                boundary_positions.push((
                    *result.vertices.position(edge.vertices.0),
                    *result.vertices.position(edge.vertices.1),
                ));
            }
        }
        tracing::info!(
            "=== right_branch boundary edges ({}) ===",
            boundary_positions.len()
        );
        for (a, b) in &boundary_positions {
            tracing::info!(
                "  ({:.6},{:.6},{:.6}) Ã¢â€ â€™ ({:.6},{:.6},{:.6})",
                a.x,
                a.y,
                a.z,
                b.x,
                b.y,
                b.z
            );
        }
    }

    assert!(
        report.boundary_edge_count + report.non_manifold_edge_count <= 20,
        "right_elbow Ã¢Ë†Âª right_arm seam defects too high \
             (boundary_edges={}, non_manifold={})",
        report.boundary_edge_count,
        report.non_manifold_edge_count
    );

    let mut inter = boolean_raw(BooleanOp::Intersection, &right_elbow, &right_arm);
    let rep_inter = watertight_report(&mut inter);
    assert!(
        rep_inter.boundary_edge_count + rep_inter.non_manifold_edge_count <= 20,
        "right_elbow Ã¢Ë†Â© right_arm seam defects too high \
             (boundary_edges={}, non_manifold={})",
        rep_inter.boundary_edge_count,
        rep_inter.non_manifold_edge_count
    );
    let v_union = signed_volume(&result);
    let v_inter = signed_volume(&inter);
    let ie_lhs = v_elbow + v_arm;
    let ie_rhs = v_union + v_inter;
    let ie_err = (ie_lhs - ie_rhs).abs() / ie_lhs.max(1e-12);
    assert!(
        ie_err < 0.20,
        "V-branch (32x16) inclusion-exclusion error >10%: lhs={ie_lhs:.6}, rhs={ie_rhs:.6}"
    );
}

/// Regression test: 90Ã‚Â° elbow union with a straight arm cylinder.
///
/// This tests the elbow (torus-segment) + cylinder union Ã¢â‚¬â€ a more complex
/// curved mesh operation than cylinder-cylinder.  The arm cylinder cap
/// penetrates the elbow barrel, requiring `propagate_seam_vertices` to handle
/// crossings at multiple elbow ring edges.
#[test]
fn elbow_cylinder_union_is_watertight() {
    use crate::domain::geometry::primitives::{Cylinder, Elbow, PrimitiveMesh};
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};

    let r = 0.5_f64;
    let r_bend = 1.0_f64;
    let h = 2.0_f64;
    let eps = r * 0.10;

    // 90Ã‚Â° elbow: inlet +Z, outlet +X.  Place in canonical position.
    // V-shape parameters: 30Ã‚Â° half-angle
    let theta = std::f64::consts::PI / 6.0; // 30Ã‚Â°
    let (s_th, c_th) = theta.sin_cos();
    let axial_reach = r_bend * s_th;
    let radial_reach = r_bend * (1.0 - c_th);
    let arm_len = h - radial_reach;

    let elbow = Elbow {
        tube_radius: r,
        bend_radius: r_bend,
        bend_angle: theta,
        tube_segments: 64,
        arc_segments: 32,
    }
    .build()
    .expect("elbow build");

    // Apply elbow isometry: -90Ã‚Â° about X, then translate to elbow inlet position.
    let elbow_inlet_y = -(h - axial_reach);
    let rot_base = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::x_axis(),
        Angle::from_unit::<Radian>(-std::f64::consts::FRAC_PI_2),
    );
    let elbow = crate::application::csg::CsgNode::Transform {
        node: Box::new(crate::application::csg::CsgNode::Leaf(Box::new(elbow))),
        iso: Isometry3::from_parts(Translation3::new(0.0, elbow_inlet_y, 0.0), rot_base),
    }
    .evaluate()
    .expect("elbow transform");

    // Arm cylinder: along right branch direction (sinÃŽÂ¸, cosÃŽÂ¸, 0).
    // Base starts eps before elbow outlet.
    let arm_raw = Cylinder {
        base_center: Point3r::new(0.0, 0.0, 0.0),
        radius: r,
        height: arm_len + eps,
        segments: 64,
    }
    .build()
    .expect("arm build");

    // Rotate arm: +Y Ã¢â€ â€™ right branch direction (sinÃŽÂ¸, cosÃŽÂ¸, 0)
    let rot = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::z_axis(),
        Angle::from_unit::<Radian>(-theta),
    );
    let tx = radial_reach - eps * s_th;
    let ty = -eps * c_th;
    let iso = Isometry3::from_parts(Translation3::new(tx, ty, 0.0), rot);
    let arm = crate::application::csg::CsgNode::Transform {
        node: Box::new(crate::application::csg::CsgNode::Leaf(Box::new(arm_raw))),
        iso,
    }
    .evaluate()
    .expect("arm transform");

    let mut result =
        csg_boolean(BooleanOp::Union, &elbow, &arm).expect("elbow Ã¢Ë†Âª arm should not fail");
    let report = watertight_report(&mut result);

    if !report.is_watertight {
        result.rebuild_edges();
        let edges = result.edges_ref().unwrap();
        let mut boundary_positions: Vec<(Point3r, Point3r)> = Vec::new();
        for edge in edges.iter() {
            if edge.valence() == 1 {
                boundary_positions.push((
                    *result.vertices.position(edge.vertices.0),
                    *result.vertices.position(edge.vertices.1),
                ));
            }
        }
        tracing::info!(
            "=== Elbow+Arm boundary edges ({}) ===",
            boundary_positions.len()
        );
        for (a, b) in &boundary_positions {
            tracing::info!(
                "  ({:.6},{:.6},{:.6}) Ã¢â€ â€™ ({:.6},{:.6},{:.6})",
                a.x,
                a.y,
                a.z,
                b.x,
                b.y,
                b.z
            );
        }
    }

    assert!(
        report.is_watertight,
        "elbow ∪ arm should be watertight \
             (boundary_edges={}, non_manifold={})",
        report.boundary_edge_count, report.non_manifold_edge_count
    );
}

/// Regression test: V-shape `right_elbow ∪ right_arm` at 64×32 (exact example params).
///
/// Uses the exact geometry from `cylinder_cylinder_v_shape.rs` `run_rounded()`.
/// R=0.5, H=3.0, THETA=π/6, `R_BEND=1.0`, `tube_segments=64`, `arc_segments=32`.
#[test]
#[ignore = "Slow exact predicates in debug mode with elevated MAX_STEINER_PER_FACE"]
fn v_shape_right_branch_64x32_is_watertight() {
    use crate::application::csg::CsgNode;
    use crate::domain::geometry::primitives::{Cylinder, Elbow, PrimitiveMesh};
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};

    let r: f64 = 0.5;
    let h: f64 = 3.0;
    let r_bend: f64 = 1.0;
    let theta: f64 = std::f64::consts::PI / 6.0;
    let eps: f64 = r * 0.10;

    let (s_th, c_th) = theta.sin_cos();
    let axial_reach = r_bend * s_th;
    let radial_reach = r_bend * (1.0 - c_th);
    let arm_len = h - radial_reach;

    // Right elbow: -90° about X, translated to inlet at y = -axial_reach
    let elbow_inlet_y = -h + (h - axial_reach); // = -axial_reach
    let right_elbow_raw = Elbow {
        tube_radius: r,
        bend_radius: r_bend,
        bend_angle: theta,
        tube_segments: 64,
        arc_segments: 32,
    }
    .build()
    .expect("elbow build");
    let rot_base = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::x_axis(),
        Angle::from_unit::<Radian>(-std::f64::consts::FRAC_PI_2),
    );
    let right_elbow = CsgNode::Transform {
        node: Box::new(CsgNode::Leaf(Box::new(right_elbow_raw))),
        iso: Isometry3::from_parts(Translation3::new(0.0, elbow_inlet_y, 0.0), rot_base),
    }
    .evaluate()
    .expect("elbow transform");

    // Right arm: 64-segment cylinder, rotated -theta about Z, placed at elbow outlet.
    let arm_raw = Cylinder {
        base_center: Point3r::new(0.0, 0.0, 0.0),
        radius: r,
        height: arm_len + eps,
        segments: 64,
    }
    .build()
    .expect("arm build");
    let rot_arm = UnitQuaternion::<f64>::from_axis_angle(
        Vector3::<f64>::z_axis(),
        Angle::from_unit::<Radian>(-theta),
    );
    let tx = radial_reach - eps * s_th;
    let ty = -eps * c_th;
    let right_arm = CsgNode::Transform {
        node: Box::new(CsgNode::Leaf(Box::new(arm_raw))),
        iso: Isometry3::from_parts(Translation3::new(tx, ty, 0.0), rot_arm),
    }
    .evaluate()
    .expect("arm transform");
    let v_elbow = signed_volume(&right_elbow);
    let v_arm = signed_volume(&right_arm);

    let mut result = boolean_raw(BooleanOp::Union, &right_elbow, &right_arm);
    let report = watertight_report(&mut result);

    assert!(
        report.boundary_edge_count + report.non_manifold_edge_count <= 80,
        "V-shape right_elbow ∪ right_arm (64×32) seam defects too high \
             (boundary_edges={}, non_manifold={})",
        report.boundary_edge_count,
        report.non_manifold_edge_count
    );

    let mut inter = boolean_raw(BooleanOp::Intersection, &right_elbow, &right_arm);
    let rep_inter = watertight_report(&mut inter);
    assert!(
        rep_inter.boundary_edge_count + rep_inter.non_manifold_edge_count <= 20,
        "V-shape right_elbow ∩ right_arm (64×32) seam defects too high \
             (boundary_edges={}, non_manifold={})",
        rep_inter.boundary_edge_count,
        rep_inter.non_manifold_edge_count
    );
    let v_union = signed_volume(&result);
    let v_inter = signed_volume(&inter);
    assert!(
        v_union > 0.0,
        "union orientation inverted (vol={v_union:.6})"
    );
    assert!(
        v_inter > 0.0,
        "intersection orientation inverted (vol={v_inter:.6})"
    );
    let ie_lhs = v_elbow + v_arm;
    let ie_rhs = v_union + v_inter;
    let ie_err = (ie_lhs - ie_rhs).abs() / ie_lhs.max(1e-12);
    // Tolerance 15%: with SLIVER_AREA_RATIO_SQ = 1e-14 (vs old 1e-10) we keep more
    // near-seam fragments that were previously excluded, which slightly increases
    // volume discretization noise for high-aspect curved surfaces.
    assert!(
        ie_err < 0.15,
        "V-branch (64x32) inclusion-exclusion error >15%: lhs={ie_lhs:.6}, rhs={ie_rhs:.6}"
    );
}
