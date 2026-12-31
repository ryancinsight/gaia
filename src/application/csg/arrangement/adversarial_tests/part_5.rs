//! Continuation of the `adversarial_tests.rs` tests, split to keep each file under the size budget.

use super::*;

/// Four cylinders at 90° spacing in a cross pattern — dense 4-way junction.
///
/// # Known Library Failures
///
/// A 4-way cross junction creates 6 pairwise intersection curves
/// meeting at the origin.  The 90° symmetry maximises vertex
/// coincidence at the junction, making pinch vertices likely
/// in libraries with single-valued half-edge adjacency.
#[test]
fn cross_4_cylinder_union_no_pinch() {
    use crate::application::csg::boolean::csg_boolean_nary;
    use crate::application::csg::CsgNode;
    use crate::application::watertight::check::check_watertight;
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};

    let radius = 0.4;
    let height = 3.0;
    let segments = 24;
    let mut meshes = Vec::new();
    for angle_deg in [0.0_f64, 90.0, 180.0, 270.0] {
        let raw = Cylinder {
            base_center: Point3r::new(0.0, 0.0, 0.0),
            radius,
            height,
            segments,
        }
        .build()
        .expect("cross cylinder");
        let rotation = UnitQuaternion::<f64>::from_axis_angle(
            Vector3::<f64>::z_axis(),
            Angle::from_unit::<Radian>(angle_deg.to_radians() - std::f64::consts::FRAC_PI_2),
        );
        let m = CsgNode::Transform {
            node: Box::new(CsgNode::Leaf(Box::new(raw))),
            iso: Isometry3::from_parts(Translation3::new(0.0, 0.0, 0.0), rotation),
        }
        .evaluate()
        .expect("cross cylinder transform");
        meshes.push(m);
    }

    let mut result = csg_boolean_nary(BooleanOp::Union, &meshes).expect("cross-4 cylinder union");
    result.rebuild_edges();
    let report = check_watertight(&result.vertices, &result.faces, result.edges_ref().unwrap());
    assert!(
        report.is_watertight,
        "cross-4 cylinder union must be watertight"
    );
    assert_eq!(
        report.euler_characteristic,
        Some(2),
        "cross-4 cylinder union χ = {:?}, expected 2 — pinch vertex(es) detected",
        report.euler_characteristic,
    );
}

/// Star-shaped cylinder union — 5 cylinders at 72° spacing through origin.
///
/// # Known Library Failures
///
/// Five co-planar cylinders create a star junction with 10 pairwise
/// intersection curves.  The junction region has extreme vertex density,
/// making shared-neighbour collisions in half-edge adjacency nearly
/// guaranteed without multi-valued maps.
///
/// # Theorem (Star Junction Vertex Count)
///
/// For *k* cylinders through a common center, the junction creates
/// O(k²) intersection curves.  At each crossing of two curves, a
/// potential pinch vertex arises.  The total number of potential pinch
/// vertices is O(k²), requiring the detection algorithm to handle
/// arbitrary fan multiplicity.  ∎
#[test]
fn star_5_cylinder_union_no_pinch() {
    use crate::application::csg::boolean::csg_boolean_nary;
    use crate::application::csg::CsgNode;
    use crate::application::watertight::check::check_watertight;
    use aequitas::systems::si::{quantities::Angle, units::Radian};
    use leto::geometry::{Isometry3, Translation3, UnitQuaternion, Vector3};

    let radius = 0.3;
    let height = 3.0;
    let segments = 20;
    let mut meshes = Vec::new();
    for i in 0..5 {
        let angle_deg = f64::from(i) * 72.0;
        let raw = Cylinder {
            base_center: Point3r::new(0.0, 0.0, 0.0),
            radius,
            height,
            segments,
        }
        .build()
        .expect("star cylinder");
        let rotation = UnitQuaternion::<f64>::from_axis_angle(
            Vector3::<f64>::z_axis(),
            Angle::from_unit::<Radian>(angle_deg.to_radians() - std::f64::consts::FRAC_PI_2),
        );
        let m = CsgNode::Transform {
            node: Box::new(CsgNode::Leaf(Box::new(raw))),
            iso: Isometry3::from_parts(Translation3::new(0.0, 0.0, 0.0), rotation),
        }
        .evaluate()
        .expect("star cylinder transform");
        meshes.push(m);
    }

    let mut result = csg_boolean_nary(BooleanOp::Union, &meshes).expect("star-5 cylinder union");
    result.rebuild_edges();
    let report = check_watertight(&result.vertices, &result.faces, result.edges_ref().unwrap());
    assert!(
        report.is_watertight,
        "star-5 cylinder union must be watertight"
    );
    assert_eq!(
        report.euler_characteristic,
        Some(2),
        "star-5 cylinder union χ = {:?}, expected 2 — pinch vertex(es) detected",
        report.euler_characteristic,
    );
}
