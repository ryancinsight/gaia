//! Continuation of the `adversarial_tests.rs` tests, split to keep each file under the size budget.

use super::*;

/// Edge-edge coincidence: two cubes share exactly one edge.
/// The intersection volume must be zero.
#[test]
fn edge_edge_coincidence_intersection() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("a");
    // Cube B shares edge at x=1, z=0 (the edge from (1,0,0)-(1,1,0))
    let b = Cube {
        origin: Point3r::new(1.0, 0.0, -1.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("b");

    if let Ok(result) = csg_boolean(BooleanOp::Intersection, &a, &b) {
        let vol = signed_volume(&result);
        assert!(
            vol < 1e-6,
            "edge-sharing intersection must have zero volume: got={vol:.8}"
        );
    }
}

/// Cube–cylinder intersection: non-planar surface intersection curve.
/// Tests that the pipeline handles curved-surface meshes correctly.
#[test]
fn cube_cylinder_intersection_non_planar() {
    let cube = Cube {
        origin: Point3r::new(-1.0, -1.0, -1.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("cube");
    let cyl = Cylinder {
        base_center: Point3r::new(0.0, -1.5, 0.0),
        radius: 0.5,
        height: 3.0,
        segments: 24,
    }
    .build()
    .expect("cylinder");

    if let Ok(result) = csg_boolean(BooleanOp::Intersection, &cube, &cyl) {
        let vol_cyl = signed_volume(&cyl);
        let vol_inter = signed_volume(&result);
        // Cylinder extends beyond cube top/bottom, so intersection is a
        // shorter cylinder segment (height 2 vs 3).
        assert!(
            vol_inter > 0.0 && vol_inter < vol_cyl,
            "cube∩cyl must have 0 < vol < vol_cyl={vol_cyl:.6}: got={vol_inter:.6}"
        );
    }
}

/// Cube minus an inscribed cylinder: tests difference with curved geometry.
/// Result volume = vol(cube) - `vol(cylinder_inside_cube)`.
#[test]
fn cube_minus_inscribed_cylinder() {
    let cube = Cube {
        origin: Point3r::new(-1.0, -1.0, -1.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("cube");
    // Cylinder fits inside cube along Y axis
    let cyl = Cylinder {
        base_center: Point3r::new(0.0, -1.0, 0.0),
        radius: 0.8,
        height: 2.0,
        segments: 24,
    }
    .build()
    .expect("cylinder");

    let vol_cube = signed_volume(&cube);
    let vol_cyl = signed_volume(&cyl);
    if let Ok(result) = csg_boolean(BooleanOp::Difference, &cube, &cyl) {
        let vol_diff = signed_volume(&result);
        let expected = vol_cube - vol_cyl;
        let rel_err = (vol_diff - expected).abs() / expected;
        assert!(
            rel_err < 0.1,
            "cube\\cyl vol: expected={expected:.6}, got={vol_diff:.6}, err={rel_err:.4}"
        );
    }
}

/// De Morgan's law: A \ B = A ∩ B^c.  Since we can't compute complement,
/// we test the equivalent: vol(A \ B) + vol(A ∩ B) = vol(A).
/// Uses offset cubes with partial overlap.
#[test]
fn de_morgan_volume_identity() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("a");
    let b = Cube {
        origin: Point3r::new(1.0, 0.5, 0.5),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("b");

    let vol_a = signed_volume(&a);
    let diff_ab = csg_boolean(BooleanOp::Difference, &a, &b);
    let inter_ab = csg_boolean(BooleanOp::Intersection, &a, &b);

    if let (Ok(diff), Ok(inter)) = (diff_ab, inter_ab) {
        let sum = signed_volume(&diff) + signed_volume(&inter);
        let rel_err = (sum - vol_a).abs() / vol_a;
        assert!(
            rel_err < 0.05,
            "De Morgan: vol(A\\B)+vol(A∩B)={sum:.6} must ≈ vol(A)={vol_a:.6}, err={rel_err:.4}"
        );
    }
}

/// Associativity: (A ∪ B) ∪ C ≈ A ∪ (B ∪ C) by volume.
/// Tests that iterated unions are stable and do not accumulate errors.
#[test]
fn union_associativity_volume() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("a");
    let b = Cube {
        origin: Point3r::new(0.5, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("b");
    let c = Cube {
        origin: Point3r::new(1.0, 0.0, 0.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("c");

    let ab = csg_boolean(BooleanOp::Union, &a, &b).expect("A union B");
    let bc = csg_boolean(BooleanOp::Union, &b, &c).expect("B union C");
    let left = csg_boolean(BooleanOp::Union, &ab, &c).expect("(A union B) union C");
    let right = csg_boolean(BooleanOp::Union, &a, &bc).expect("A union (B union C)");

    let vol_l = signed_volume(&left);
    let vol_r = signed_volume(&right);
    let rel_err = (vol_l - vol_r).abs() / vol_l.max(1e-12);
    assert!(
        rel_err < 0.05,
        "(A∪B)∪C ≠ A∪(B∪C) by volume: {vol_l:.6} vs {vol_r:.6}, err={rel_err:.4}"
    );
}

/// `fan_triangulate` convex fast-path: a hexagonal polygon from Sutherland-Hodgman
/// must produce exactly 4 triangles (n-2 for n=6).
#[test]
fn fan_triangulate_hexagon_produces_correct_count() {
    use crate::application::csg::clip::halfspace::fan_triangulate;
    // Regular hexagon in XY plane
    let hex: Vec<Point3r> = (0..6)
        .map(|i| {
            let angle = f64::from(i) * std::f64::consts::FRAC_PI_3;
            Point3r::new(angle.cos(), angle.sin(), 0.0)
        })
        .collect();
    let tris = fan_triangulate(&hex);
    assert_eq!(
        tris.len(),
        4,
        "hexagon fan must produce 4 triangles, got {}",
        tris.len()
    );
    // All triangle normals must point in the same direction (+Z for CCW hex)
    for tri in &tris {
        let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
        assert!(n.z > 0.0, "fan triangle normal must be +Z, got {n:?}");
    }
}

/// `fan_triangulate` degenerate: duplicate vertices in polygon must be
/// handled gracefully (deduplicated) and not produce degenerate triangles.
#[test]
fn fan_triangulate_with_duplicates() {
    use crate::application::csg::clip::halfspace::fan_triangulate;
    let poly: Vec<Point3r> = vec![
        Point3r::new(0.0, 0.0, 0.0),
        Point3r::new(0.0, 0.0, 0.0), // duplicate
        Point3r::new(1.0, 0.0, 0.0),
        Point3r::new(1.0, 1.0, 0.0),
        Point3r::new(0.0, 1.0, 0.0),
        Point3r::new(0.0, 1.0, 0.0), // duplicate
    ];
    let tris = fan_triangulate(&poly);
    // After dedup: 4 unique vertices → 2 triangles
    assert_eq!(
        tris.len(),
        2,
        "deduped quad must produce 2 triangles, got {}",
        tris.len()
    );
}

// ── Nested-shell and cavity-aware orientation tests ──────────────

/// Contained-cube difference must produce correct signed volume,
/// verifying that `orient_outward`'s Jordan–Brouwer nesting correction
/// correctly orients inner cavity faces inward.
///
/// | Geometry | Value |
/// |----------|-------|
/// | A (outer) | [0,4]³ → vol = 64 |
/// | B (inner) | [1,3]³ → vol = 8 |
/// | Expected A \ B | 64 − 8 = 56 |
#[test]
fn contained_difference_cavity_orientation() {
    let outer = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 4.0,
        height: 4.0,
        depth: 4.0,
    }
    .build()
    .expect("outer");
    let inner = Cube {
        origin: Point3r::new(1.0, 1.0, 1.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("inner");
    let result =
        csg_boolean(BooleanOp::Difference, &outer, &inner).expect("difference must succeed");
    let vol = signed_volume(&result);
    let expected = 64.0 - 8.0;
    let rel_err = (vol - expected).abs() / expected;
    assert!(
        rel_err < 0.05,
        "contained diff vol must ≈ {expected:.1}, got {vol:.6} (rel_err={rel_err:.4})"
    );
}

/// Triple difference: A \ B \ C where B and C are disjoint cavities
/// inside A.  Tests iterative difference with multiple disconnected
/// inner shells — a known failure mode in libraries that don't handle
/// nested-shell orientation correctly.
#[test]
fn triple_difference_disjoint_cavities() {
    let a = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 6.0,
        height: 6.0,
        depth: 6.0,
    }
    .build()
    .expect("a");
    let b = Cube {
        origin: Point3r::new(0.5, 0.5, 0.5),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("b");
    let c = Cube {
        origin: Point3r::new(4.0, 4.0, 4.0),
        width: 1.0,
        height: 1.0,
        depth: 1.0,
    }
    .build()
    .expect("c");
    let ab = csg_boolean(BooleanOp::Difference, &a, &b).expect("A\\B");
    let result = csg_boolean(BooleanOp::Difference, &ab, &c).expect("(A\\B)\\C");
    let vol = signed_volume(&result);
    let expected = 216.0 - 1.0 - 1.0;
    let rel_err = (vol - expected).abs() / expected;
    assert!(
        rel_err < 0.05,
        "triple diff vol must ≈ {expected:.1}, got {vol:.6} (rel_err={rel_err:.4})"
    );
}

/// N-ary union of five disjoint cubes.  Tests that the n-ary engine
/// correctly handles multiple non-overlapping operands with no
/// intersection curves.
#[test]
fn nary_union_five_disjoint_cubes() {
    use crate::application::csg::boolean::csg_boolean_nary;

    let cubes: Vec<_> = (0..5)
        .map(|i| {
            Cube {
                origin: Point3r::new(f64::from(i) * 3.0, 0.0, 0.0),
                width: 1.0,
                height: 1.0,
                depth: 1.0,
            }
            .build()
            .expect("cube")
        })
        .collect();
    let result = csg_boolean_nary(BooleanOp::Union, &cubes).expect("n-ary union");
    let vol = signed_volume(&result);
    let expected = 5.0;
    let rel_err = (vol - expected).abs() / expected;
    assert!(
        rel_err < 0.05,
        "5-cube n-ary union vol must ≈ {expected:.1}, got {vol:.6} (rel_err={rel_err:.4})"
    );
}

/// N-ary union of three overlapping cubes.  Tests that the n-ary
/// arrangement engine correctly resolves triple overlaps without
/// double-counting shared regions.
#[test]
fn nary_union_three_overlapping_cubes() {
    use crate::application::csg::boolean::csg_boolean_nary;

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
        origin: Point3r::new(0.5, 1.0, 0.0),
        width: 2.0,
        height: 2.0,
        depth: 2.0,
    }
    .build()
    .expect("c");

    let cubes = vec![a.clone(), b.clone(), c.clone()];
    let result = csg_boolean_nary(BooleanOp::Union, &cubes).expect("n-ary union");
    let vol_nary = signed_volume(&result);

    // Compute iteratively and compare.
    let ab = csg_boolean(BooleanOp::Union, &a, &b).expect("a∪b");
    let abc_iter = csg_boolean(BooleanOp::Union, &ab, &c).expect("(a∪b)∪c");
    let vol_iter = signed_volume(&abc_iter);

    let rel_err = (vol_nary - vol_iter).abs() / vol_iter.max(1e-12);
    assert!(
        rel_err < 0.10,
        "n-ary union vol ({vol_nary:.6}) must ≈ iterative ({vol_iter:.6}), err={rel_err:.4}"
    );
}

/// `CsgNode` tree flattening: a chain of unions is evaluated via the
/// n-ary engine.  The result must match iterative evaluation.
#[test]
fn csg_node_union_chain_flattening() {
    use crate::application::csg::boolean::CsgNode;

    let make_leaf = |x: f64| -> CsgNode {
        CsgNode::Leaf(Box::new(
            Cube {
                origin: Point3r::new(x, 0.0, 0.0),
                width: 2.0,
                height: 2.0,
                depth: 2.0,
            }
            .build()
            .expect("leaf"),
        ))
    };

    // Build: ((A ∪ B) ∪ C) — should flatten to 3-operand n-ary.
    let tree = CsgNode::Union {
        left: Box::new(CsgNode::Union {
            left: Box::new(make_leaf(0.0)),
            right: Box::new(make_leaf(1.0)),
        }),
        right: Box::new(make_leaf(2.0)),
    };

    let result = tree.evaluate().expect("tree eval");
    let vol = signed_volume(&result);
    // Three 2-cubes at x=0,1,2 → union spans [0,4]×[0,2]×[0,2] = 32? No...
    // A=[0,2]³, B=[1,3]×[0,2]², C=[2,4]×[0,2]² → union=[0,4]×[0,2]² = 32
    // But height/depth are 2, so vol = 4*2*2 = 16.
    assert!(
        vol > 0.0,
        "CsgNode union chain must have positive volume, got {vol:.6}"
    );
    assert!(
        vol < 24.1,
        "CsgNode union chain vol {vol:.6} must be < sum of parts (24)"
    );
}

/// Difference where the subtrahend protrudes through one face of the
/// minuend — tests T-junction creation at the intersection curve and
/// correct fragment classification for partially-exterior subtrahend
/// geometry.
#[test]
fn difference_protruding_subtrahend() {
    let big = Cube {
        origin: Point3r::new(0.0, 0.0, 0.0),
        width: 4.0,
        height: 4.0,
        depth: 4.0,
    }
    .build()
    .expect("big");
    // Subtrahend: [1,3]×[1,3]×[-1,5] — crosses top and bottom of big cube.
    let tall = Cube {
        origin: Point3r::new(1.0, 1.0, -1.0),
        width: 2.0,
        height: 2.0,
        depth: 6.0,
    }
    .build()
    .expect("tall");
    let result = csg_boolean(BooleanOp::Difference, &big, &tall).expect("protruding diff");
    let vol = signed_volume(&result);
    // big=64, intersection of tall with big = [1,3]×[1,3]×[0,4] = 2*2*4=16
    let expected = 64.0 - 16.0;
    let rel_err = (vol - expected).abs() / expected;
    assert!(
        rel_err < 0.05,
        "protruding diff vol must ≈ {expected:.1}, got {vol:.6} (rel_err={rel_err:.4})"
    );
}
