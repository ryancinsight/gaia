//! Continuation of the `cdt_tests.rs` tests, split to keep each file under the size budget.

use super::*;

// ── Constraint forces Delaunay restoration ────────────────────────────────

/// Theorem: CDT Locally-Delaunay Property (Chew 1989, Lee & Lin 1986).
///
/// Statement: In a constrained Delaunay triangulation, every non-constrained
/// edge satisfies the empty-circumcircle (in-circle) criterion.
///
/// This test builds a 3 × 3 grid whose sides and diagonal are constrained.
/// Each of these segments has a grid point halfway, so it is present as two
/// constrained edges, and all other edges must pass the in-circle test.
#[test]
fn cdt_constraint_restores_delaunay() {
    let mut pslg = Pslg::new();
    // 3 × 3 grid points.
    let v00 = pslg.add_vertex(0.0, 0.0);
    let v10 = pslg.add_vertex(1.0, 0.0);
    let v20 = pslg.add_vertex(2.0, 0.0);
    let v01 = pslg.add_vertex(0.0, 1.0);
    let v11 = pslg.add_vertex(1.0, 1.0);
    let v21 = pslg.add_vertex(2.0, 1.0);
    let v02 = pslg.add_vertex(0.0, 2.0);
    let v12 = pslg.add_vertex(1.0, 2.0);
    let v22 = pslg.add_vertex(2.0, 2.0);

    // Boundary.
    pslg.add_segment(v00, v20);
    pslg.add_segment(v20, v22);
    pslg.add_segment(v22, v02);
    pslg.add_segment(v02, v00);

    // Diagonal constraint cutting across multiple Delaunay edges.
    pslg.add_segment(v00, v22);

    let cdt = Cdt::from_pslg(&pslg);
    let dt = cdt.triangulation();

    for (from, middle, to) in [
        (v00, v11, v22),
        (v00, v10, v20),
        (v20, v21, v22),
        (v22, v12, v02),
        (v02, v01, v00),
    ] {
        assert!(cdt.is_constrained(from, middle) && cdt.is_constrained(middle, to));
        assert_eq!(cdt.segment_of(from, middle), cdt.segment_of(middle, to));
    }
    assert!(
        dt.is_delaunay(),
        "CDT with grid + diagonal should be Delaunay"
    );
    // All 9 points should be in the triangulation.
    assert!(dt.vertex_count() >= 9);
}

// ── PSLG rejects coincident vertices ──────────────────────────────────────

/// Two vertices at the same position should be rejected by validation.
#[test]
fn pslg_rejects_coincident_vertices() {
    let mut pslg = Pslg::new();
    pslg.add_vertex(1.0, 2.0);
    pslg.add_vertex(1.0, 2.0); // exact duplicate

    let err = pslg.validate().expect_err("should reject coincident verts");
    assert!(
        matches!(err, PslgValidationError::CoincidentVertices { .. }),
        "expected CoincidentVertices, got: {err}"
    );
}

/// Near-coincident vertices (within tolerance) should also be rejected.
#[test]
fn pslg_rejects_near_coincident_vertices() {
    let mut pslg = Pslg::new();
    pslg.add_vertex(1.0, 2.0);
    pslg.add_vertex(1.0 + 1e-16, 2.0 + 1e-16); // within tolerance

    let err = pslg.validate().expect_err("should reject near-coincident");
    assert!(
        matches!(err, PslgValidationError::CoincidentVertices { .. }),
        "expected CoincidentVertices, got: {err}"
    );
}

/// Vertices that are clearly distinct should pass validation.
#[test]
fn pslg_accepts_distinct_vertices() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    let c = pslg.add_vertex(0.5, 1.0);
    pslg.add_segment(a, b);
    pslg.add_segment(b, c);
    pslg.add_segment(c, a);

    assert!(pslg.validate().is_ok(), "distinct vertices should pass");
}

// ── Adversarial near-degenerate constraint ────────────────────────────────

/// A very thin, long triangle with a constraint across its shortest edge.
/// Tests that scale-relative tolerances handle near-degenerate geometry.
#[test]
fn cdt_near_degenerate_thin_triangle() {
    let mut pslg = Pslg::new();
    // Very elongated triangle: base 1000, height ~0.001
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1000.0, 0.0);
    let c = pslg.add_vertex(500.0, 0.001);
    pslg.add_segment(a, b);
    pslg.add_segment(b, c);
    pslg.add_segment(c, a);

    let cdt = Cdt::from_pslg(&pslg);
    let dt = cdt.triangulation();

    assert!(
        dt.triangle_count() >= 1,
        "Near-degenerate CDT should produce triangles"
    );
    assert!(cdt.is_constrained(a, b));
    assert!(cdt.is_constrained(b, c));
    assert!(cdt.is_constrained(c, a));
}
