//! Continuation of the `adversarial_tests.rs` tests, split to keep each file under the size budget.

use super::*;

/// **Failure mode**: CDT with constraints forming a complex polygon with
/// narrow angles.  Tests constraint recovery near-degenerate angles.
#[test]
fn cdt_narrow_angle_polygon() {
    let mut pslg = Pslg::new();
    // Star-shaped polygon with narrow tips.
    let n = 5;
    let mut vids = Vec::new();
    for i in 0..n {
        let angle = 2.0 * PI * f64::from(i) / f64::from(n);
        // Outer vertex (tip of star).
        let r_outer = 2.0;
        vids.push(pslg.add_vertex(r_outer * angle.cos(), r_outer * angle.sin()));
        // Inner vertex (notch between tips).
        let inner_angle = angle + PI / f64::from(n);
        let r_inner = 0.5;
        vids.push(pslg.add_vertex(r_inner * inner_angle.cos(), r_inner * inner_angle.sin()));
    }
    // Close the star polygon with segments.
    for i in 0..vids.len() {
        pslg.add_segment(vids[i], vids[(i + 1) % vids.len()]);
    }
    let cdt = Cdt::from_pslg(&pslg);
    let dt = cdt.triangulation();
    assert!(dt.is_delaunay());
    assert!(dt.triangle_count() > 0);
}

/// **Failure mode**: CDT with many crossing constraints that must be resolved
/// via Steiner points.  Tests `resolve_crossings` and constraint recovery
/// interaction.
#[test]
fn cdt_dense_crosshatch_constraints() {
    let mut pslg = Pslg::new();
    // 5×5 grid of vertices in the unit square.
    let mut grid = Vec::new();
    for i in 0..=4 {
        let mut row = Vec::new();
        for j in 0..=4 {
            row.push(pslg.add_vertex(f64::from(i) / 4.0, f64::from(j) / 4.0));
        }
        grid.push(row);
    }
    // Horizontal segments.
    for row in &grid {
        for w in row.windows(2) {
            pslg.add_segment(w[0], w[1]);
        }
    }
    // Vertical segments.
    for (upper, lower) in grid.iter().zip(grid.iter().skip(1)) {
        for (&top, &bottom) in upper.iter().zip(lower.iter()) {
            pslg.add_segment(top, bottom);
        }
    }
    let cdt = Cdt::from_pslg(&pslg);
    let dt = cdt.triangulation();
    assert!(dt.is_delaunay());
    // 4×4 grid = 16 cells × 2 triangles = 32 expected.
    assert!(
        dt.triangle_count() >= 30,
        "4×4 grid CDT should have ~32 triangles, got {}",
        dt.triangle_count()
    );
}

/// **Failure mode**: CDT with a hole entirely inside the domain.
/// Tests that hole-seeding and flood-fill removal correctly identify
/// interior vs. exterior regions.
#[test]
fn cdt_hole_inside_domain() {
    let mut pslg = Pslg::new();
    // Outer square.
    let o0 = pslg.add_vertex(0.0, 0.0);
    let o1 = pslg.add_vertex(4.0, 0.0);
    let o2 = pslg.add_vertex(4.0, 4.0);
    let o3 = pslg.add_vertex(0.0, 4.0);
    pslg.add_segment(o0, o1);
    pslg.add_segment(o1, o2);
    pslg.add_segment(o2, o3);
    pslg.add_segment(o3, o0);

    // Inner square (hole).
    let h0 = pslg.add_vertex(1.0, 1.0);
    let h1 = pslg.add_vertex(3.0, 1.0);
    let h2 = pslg.add_vertex(3.0, 3.0);
    let h3 = pslg.add_vertex(1.0, 3.0);
    pslg.add_segment(h0, h1);
    pslg.add_segment(h1, h2);
    pslg.add_segment(h2, h3);
    pslg.add_segment(h3, h0);

    // Seed the hole.
    pslg.add_hole(2.0, 2.0);
    let cdt = Cdt::from_pslg(&pslg);
    let dt = cdt.triangulation();

    // Verify no triangles exist inside the hole.
    for (_, tri) in dt.interior_triangles() {
        let centroid_x: f64 = tri.vertices.iter().map(|v| dt.vertex(*v).x).sum::<f64>() / 3.0;
        let centroid_y: f64 = tri.vertices.iter().map(|v| dt.vertex(*v).y).sum::<f64>() / 3.0;
        let inside_hole =
            centroid_x > 1.1 && centroid_x < 2.9 && centroid_y > 1.1 && centroid_y < 2.9;
        assert!(
            !inside_hole,
            "triangle centroid ({centroid_x}, {centroid_y}) should not be inside hole"
        );
    }
}

// ── Refinement adversarial ────────────────────────────────────────────────

/// **Failure mode**: Ruppert refinement with acute input angles (< 20°).
/// Known to cause infinite Steiner point insertion loops in naive
/// implementations.  Robust implementations must handle encroachment
/// splitting of obtuse Steiner vertices.
///
/// **Literature**: Ruppert (1995), "A Delaunay Refinement Algorithm for
/// Quality 2-Dimensional Mesh Generation." Theorem 4: termination requires
/// minimum input angle ≥ ~20.7°.
#[test]
fn ruppert_acute_input_angle() {
    use crate::application::delaunay::dim2::refinement::ruppert::RuppertRefiner;

    let mut pslg = Pslg::new();
    // Isoceles triangle with very narrow top — ~10° at the apex.
    let v0 = pslg.add_vertex(0.0, 0.0);
    let v1 = pslg.add_vertex(2.0, 0.0);
    // Apex angle ~10°.
    let apex_half_angle = 5.0_f64.to_radians();
    let h = 1.0 / apex_half_angle.tan();
    let v2 = pslg.add_vertex(1.0, h);
    pslg.add_segment(v0, v1);
    pslg.add_segment(v1, v2);
    pslg.add_segment(v2, v0);

    let cdt = Cdt::from_pslg(&pslg);
    let mut refiner = RuppertRefiner::new(cdt);
    refiner.set_max_steiner(500);
    let _n_steiner = refiner.refine();
    // Should terminate (the Steiner limit prevents infinite loops).
    let dt = refiner.cdt().triangulation();
    assert!(dt.triangle_count() > 0);
    assert!(dt.is_delaunay());
}

/// **Failure mode**: Ruppert on a highly elongated rectangle.  Tests that
/// refinement correctly handles high aspect-ratio input domains.
#[test]
fn ruppert_elongated_rectangle() {
    use crate::application::delaunay::dim2::refinement::ruppert::RuppertRefiner;

    let mut pslg = Pslg::new();
    let v0 = pslg.add_vertex(0.0, 0.0);
    let v1 = pslg.add_vertex(10.0, 0.0);
    let v2 = pslg.add_vertex(10.0, 1.0);
    let v3 = pslg.add_vertex(0.0, 1.0);
    pslg.add_segment(v0, v1);
    pslg.add_segment(v1, v2);
    pslg.add_segment(v2, v3);
    pslg.add_segment(v3, v0);

    let cdt = Cdt::from_pslg(&pslg);
    let mut refiner = RuppertRefiner::new(cdt);
    refiner.set_max_area(0.5);
    refiner.set_max_steiner(10000);
    let _n_steiner = refiner.refine();
    let dt = refiner.cdt().triangulation();
    assert!(
        dt.triangle_count() > 10,
        "10×1 rectangle with max_area=0.5 should have many triangles, got {}",
        dt.triangle_count()
    );
    assert!(dt.is_delaunay());
}
