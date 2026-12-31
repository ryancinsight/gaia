//! Continuation of the `pslg_tests.rs` tests, split to keep each file under the size budget.

use super::*;

#[test]
fn resolve_crossings_handles_multiple_crossings() {
    let mut pslg = Pslg::new();
    // A long horizontal segment crossed by two separate vertical segments.
    //   seg 0: (0,0)→(4,0)   long horizontal
    //   seg 1: (1,-1)→(1,1)  vertical at x=1, crosses seg 0 at (1, 0)
    //   seg 2: (3,-1)→(3,1)  vertical at x=3, crosses seg 0 at (3, 0)
    // The two crossings are at distinct points so no degenerate three-way
    // intersection arises.
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(4.0, 0.0);
    let c = pslg.add_vertex(1.0, -1.0);
    let d = pslg.add_vertex(1.0, 1.0);
    let e = pslg.add_vertex(3.0, -1.0);
    let f = pslg.add_vertex(3.0, 1.0);
    pslg.add_segment(a, b); // horizontal
    pslg.add_segment(c, d); // vertical at x=1
    pslg.add_segment(e, f); // vertical at x=3

    // At least one crossing before.
    assert!(pslg.validate().is_err());

    pslg.resolve_crossings();

    // After resolution the PSLG must be valid.
    assert!(pslg.validate().is_ok(), "all crossings should be resolved");
    // 6 original + 2 intersection vertices.
    assert_eq!(pslg.vertex_count(), 8);
    // 1 horizontal → 3 sub-segments; 2 verticals → 2×2 = 4 sub-segments = 7 total.
    assert_eq!(pslg.segment_count(), 7);
}

// ── Non-finite vertex validation ──────────────────────────────────────────

/// PSLG containing a NaN coordinate must be rejected by `validate()`.
#[test]
fn pslg_validate_rejects_nan_vertex() {
    let mut pslg = Pslg::new();
    pslg.add_vertex(0.0, 0.0);
    pslg.add_vertex(f64::NAN, 1.0);
    pslg.add_vertex(1.0, 0.0);

    let err = pslg.validate().expect_err("NaN vertex should be rejected");
    assert!(
        matches!(err, PslgValidationError::NonFiniteVertex { vertex } if vertex.idx() == 1),
        "Expected NonFiniteVertex for idx 1, got {err:?}"
    );
}

/// PSLG containing an infinite coordinate must be rejected.
#[test]
fn pslg_validate_rejects_inf_vertex() {
    let mut pslg = Pslg::new();
    pslg.add_vertex(0.0, f64::INFINITY);

    let err = pslg.validate().expect_err("Inf vertex should be rejected");
    assert!(matches!(err, PslgValidationError::NonFiniteVertex { .. }));
}

/// PSLG containing a negative infinite coordinate must be rejected.
#[test]
fn pslg_validate_rejects_neg_inf_vertex() {
    let mut pslg = Pslg::new();
    pslg.add_vertex(f64::NEG_INFINITY, 0.0);

    let err = pslg.validate().expect_err("-Inf vertex should be rejected");
    assert!(matches!(err, PslgValidationError::NonFiniteVertex { .. }));
}

/// A valid PSLG with only finite coordinates should pass validation.
#[test]
fn pslg_validate_accepts_finite_vertices() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    let c = pslg.add_vertex(0.5, 1.0);
    pslg.add_segment(a, b);
    pslg.add_segment(b, c);
    pslg.add_segment(c, a);
    assert!(pslg.validate().is_ok());
}

#[test]
fn public_api_rejects_non_finite_hole_coordinates() {
    for (name, value) in [
        ("NaN", f64::NAN),
        ("+Inf", f64::INFINITY),
        ("-Inf", f64::NEG_INFINITY),
    ] {
        for (axis, (x, y)) in [("x", (value, 0.5)), ("y", (0.5, value))] {
            let pslg = unit_square_with_hole(x, y);

            assert!(
                matches!(
                    pslg.validate(),
                    Err(PslgValidationError::NonFiniteVertex { .. })
                ),
                "Pslg::validate accepted {name} in hole {axis}"
            );
            assert!(
                matches!(
                    Cdt::try_from_pslg(&pslg),
                    Err(PslgValidationError::NonFiniteVertex { .. })
                ),
                "Cdt::try_from_pslg accepted {name} in hole {axis}"
            );
        }
    }
}

#[test]
fn public_api_preserves_finite_hole_removal() {
    let pslg = unit_square_with_hole(0.5, 0.5);
    let cdt = match Cdt::try_from_pslg(&pslg) {
        Ok(cdt) => cdt,
        Err(err) => panic!("finite hole seed should be accepted: {err}"),
    };

    assert_eq!(cdt.triangulation().triangle_count(), 0);
}

// ── Large polygon ────────────────────────────────────────────────────────

/// 50-vertex polygon PSLG should validate cleanly.
#[test]
fn pslg_large_polygon_validates() {
    use std::f64::consts::PI;

    let mut pslg = Pslg::new();
    let n = 50;
    let mut vids = Vec::with_capacity(n);
    for i in 0..n {
        let angle = 2.0 * PI * i as f64 / n as f64;
        vids.push(pslg.add_vertex(angle.cos(), angle.sin()));
    }
    for i in 0..n {
        pslg.add_segment(vids[i], vids[(i + 1) % n]);
    }
    assert!(pslg.validate().is_ok(), "50-gon PSLG should be valid");
    assert_eq!(pslg.vertex_count(), n);
    assert_eq!(pslg.segment_count(), n);
}

// ── With-capacity builder ─────────────────────────────────────────────────

#[test]
fn pslg_with_capacity_works() {
    let mut pslg = Pslg::with_capacity(100, 50);
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    pslg.add_segment(a, b);
    assert_eq!(pslg.vertex_count(), 2);
    assert_eq!(pslg.segment_count(), 1);
}

// ── NonFiniteVertex Display format ────────────────────────────────────────

#[test]
fn non_finite_vertex_error_display() {
    let err = PslgValidationError::NonFiniteVertex {
        vertex: PslgVertexId::new(7),
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("non-finite"),
        "Display should mention 'non-finite', got: {msg}"
    );
}

#[test]
fn pslg_geometry_uses_each_supported_scalar_precision() {
    assert_pslg_scalar_behavior::<f32>();
    assert_pslg_scalar_behavior::<f64>();
}

#[test]
fn pslg_crossing_resolution_scales_determinants_for_f32_and_f64() {
    assert_crossing_at_scale::<f32>(<f32 as Scalar>::from_f64(2.0_f64.powi(-80)));
    assert_crossing_at_scale::<f32>(<f32 as Scalar>::from_f64(2.0_f64.powi(80)));
    assert_crossing_at_scale::<f64>(2.0_f64.powi(-400));
    assert_crossing_at_scale::<f64>(2.0_f64.powi(400));
}

#[test]
fn validation_reports_crossing_when_f32_construction_cancels() {
    let mut pslg = Pslg::<f32>::default();
    let a1 = pslg.add_vertex(0.0, 0.0);
    let a2 = pslg.add_vertex(8192.0, 8191.0);
    let b1 = pslg.add_vertex(0.5, 0.5);
    let b2 = pslg.add_vertex(8191.5, 8190.5);
    pslg.add_segment(a1, a2);
    pslg.add_segment(b1, b2);

    pslg.resolve_crossings();

    assert!(matches!(
        pslg.validate(),
        Err(PslgValidationError::IntersectingSegments { .. })
    ));
}

#[test]
fn intersection_sweep_matches_all_pairs() {
    assert_sweep_matches_all_pairs::<f32>();
    assert_sweep_matches_all_pairs::<f64>();
}

/// The first coincident pair is the one that comparing all pairs finds first.
#[test]
fn coincident_vertices_match_all_pairs() {
    let mut rng = StdRng::seed_from_u64(6);
    let (mut distinct, mut coincident) = (0, 0);
    for round in 0..2000 {
        // Offsets around the tolerance of 128 ulps of the largest coordinate,
        // which is 1, at positions that include cell and axis boundaries.
        let count = rng.random_range(2..12);
        let mut points = vec![(1.0, -1.0)];
        for _ in 1..count {
            let mut coordinate = || {
                let base = f64::from(rng.random_range(-2..=2)) * 0.25;
                base + f64::from(rng.random_range(-300..=300)) * f64::EPSILON
            };
            points.push((coordinate(), coordinate()));
        }
        // The reference: the documented tolerance on all pairs. The extent of
        // the bounding box exceeds the coordinates here.
        let extent = |axis: fn(&(f64, f64)) -> f64| {
            let values = points.iter().map(axis);
            values.clone().fold(f64::MIN, f64::max) - values.fold(f64::MAX, f64::min)
        };
        let (width, height) = (extent(|p| p.0), extent(|p| p.1));
        let tolerance = 128.0 * f64::EPSILON;
        let scale_sq = (width * width + height * height).max(1.0);
        let limit = scale_sq * tolerance * tolerance;
        let expected = (0..count)
            .flat_map(|i| (i + 1..count).map(move |j| (i, j)))
            .find(|&(i, j)| {
                let (dx, dy): (f64, f64) = (points[i].0 - points[j].0, points[i].1 - points[j].1);
                dx * dx + dy * dy < limit
            });
        let mut pslg = Pslg::new();
        for &(x, y) in &points {
            pslg.add_vertex(x, y);
        }
        let found = match pslg.validate() {
            Ok(()) => None,
            Err(PslgValidationError::CoincidentVertices { first, second }) => {
                Some((first.idx(), second.idx()))
            }
            Err(other) => panic!("{other}"),
        };
        assert_eq!(found, expected, "round {round}: {points:?}");
        if found.is_some() {
            coincident += 1;
        } else {
            distinct += 1;
        }
    }
    assert!(
        distinct > 300 && coincident > 300,
        "{distinct}, {coincident}"
    );
}

/// The squared distance underflows at these scales. Equal positions are still
/// an error, and distinct ones are not.
#[test]
fn coincident_vertices_below_the_square_root_of_the_smallest_number() {
    for scale in [0.0, 1e-200, 1e-310] {
        let mut pslg = Pslg::new();
        pslg.add_vertex(scale, 0.0);
        pslg.add_vertex(-0.0, 3.0 * scale);
        pslg.add_vertex(scale, -0.0);
        let expected = if scale == 0.0 { (0, 1) } else { (0, 2) };
        assert_eq!(
            pslg.validate(),
            Err(PslgValidationError::CoincidentVertices {
                first: PslgVertexId::from_usize(expected.0),
                second: PslgVertexId::from_usize(expected.1),
            })
        );
    }
}
