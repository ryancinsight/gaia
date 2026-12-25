//! Tests for PSLG data structures.

#![expect(
    clippy::many_single_char_names,
    reason = "standard vertex-label naming in PSLG tests"
)]

use crate::application::delaunay::dim2::pslg::segment::PslgSegment;
use crate::application::delaunay::dim2::pslg::vertex::{PslgVertex, PslgVertexId, GHOST_VERTEX};
use crate::application::delaunay::{Cdt, Pslg, PslgValidationError};
use crate::domain::core::scalar::Scalar;
use rand::{rngs::StdRng, seq::SliceRandom, RngExt, SeedableRng};

// ── Vertex ────────────────────────────────────────────────────────────────

#[test]
fn vertex_creation() {
    const X: f64 = 3.125;
    const Y: f64 = 2.75;
    let v = PslgVertex::new(X, Y);
    assert!((v.x - X).abs() < 1e-15);
    assert!((v.y - Y).abs() < 1e-15);
}

#[test]
fn vertex_distance() {
    let a = PslgVertex::new(0.0, 0.0);
    let b = PslgVertex::new(3.0, 4.0);
    assert!((a.dist(&b) - 5.0).abs() < 1e-12);
    assert!((a.dist_sq(&b) - 25.0).abs() < 1e-12);
}

#[test]
fn vertex_midpoint() {
    let a = PslgVertex::new(0.0, 0.0);
    let b = PslgVertex::new(2.0, 4.0);
    let m = a.midpoint(&b);
    assert!((m.x - 1.0).abs() < 1e-15);
    assert!((m.y - 2.0).abs() < 1e-15);
}

#[test]
fn vertex_id_sentinel() {
    assert_eq!(GHOST_VERTEX.idx(), u32::MAX as usize);
}

// ── Segment ───────────────────────────────────────────────────────────────

#[test]
fn segment_canonical() {
    let s = PslgSegment::new(PslgVertexId::new(5), PslgVertexId::new(2));
    let (a, b) = s.canonical();
    assert!(a <= b, "canonical should order (min, max)");
}

// ── PSLG graph ────────────────────────────────────────────────────────────

#[test]
fn pslg_add_vertices_and_segments() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    let c = pslg.add_vertex(0.5, 1.0);

    pslg.add_segment(a, b);
    pslg.add_segment(b, c);
    pslg.add_segment(c, a);

    assert_eq!(pslg.vertices().len(), 3);
    assert_eq!(pslg.segments().len(), 3);
}

#[test]
fn pslg_bounding_box() {
    let mut pslg = Pslg::new();
    pslg.add_vertex(-5.0, -3.0);
    pslg.add_vertex(7.0, 11.0);
    pslg.add_vertex(2.0, 4.0);

    let (lo, hi) = pslg.bounding_box().expect("non-empty PSLG");
    assert!((lo.x - (-5.0)).abs() < 1e-15);
    assert!((lo.y - (-3.0)).abs() < 1e-15);
    assert!((hi.x - 7.0).abs() < 1e-15);
    assert!((hi.y - 11.0).abs() < 1e-15);
}

#[test]
fn pslg_add_hole() {
    let mut pslg = Pslg::new();
    pslg.add_hole(1.0, 1.0);
    assert_eq!(pslg.holes().len(), 1);
    assert!((pslg.holes()[0].x - 1.0).abs() < 1e-15);
}

#[test]
fn pslg_empty() {
    let pslg = Pslg::new();
    assert_eq!(pslg.vertices().len(), 0);
    assert_eq!(pslg.segments().len(), 0);
    assert_eq!(pslg.holes().len(), 0);
}

#[test]
fn pslg_validate_ok_shared_endpoint() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    let c = pslg.add_vertex(1.0, 1.0);
    pslg.add_segment(a, b);
    pslg.add_segment(b, c);
    assert!(pslg.validate().is_ok());
}

#[test]
fn pslg_validate_detects_duplicate_segments() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    pslg.add_segment(a, b);
    pslg.add_segment(b, a);

    let err = pslg
        .validate()
        .expect_err("expected duplicate segment error");
    assert!(matches!(err, PslgValidationError::DuplicateSegment { .. }));
}

#[test]
fn pslg_validate_detects_crossing_segments() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 1.0);
    let c = pslg.add_vertex(0.0, 1.0);
    let d = pslg.add_vertex(1.0, 0.0);

    pslg.add_segment(a, b);
    pslg.add_segment(c, d);

    let err = pslg.validate().expect_err("expected intersection error");
    assert!(matches!(
        err,
        PslgValidationError::IntersectingSegments { .. }
    ));
}

#[test]
fn pslg_validate_detects_degenerate_segment() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    // Bypass add_segment debug assertions to build an invalid PSLG explicitly.
    pslg.segments_mut_for_test_only()
        .push(PslgSegment::new(a, a));

    let err = pslg
        .validate()
        .expect_err("expected degenerate segment error");
    assert!(matches!(err, PslgValidationError::DegenerateSegment { .. }));
}

// ── resolve_crossings ──────────────────────────────────────────────────────

#[test]
fn resolve_crossings_splits_crossing_pair() {
    let mut pslg = Pslg::new();
    // Two crossing diagonals: (0,0)→(1,1) and (0,1)→(1,0), cross at (0.5, 0.5).
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 1.0);
    let c = pslg.add_vertex(0.0, 1.0);
    let d = pslg.add_vertex(1.0, 0.0);
    pslg.add_segment(a, b);
    pslg.add_segment(c, d);

    assert!(pslg.validate().is_err(), "should be invalid before resolve");

    pslg.resolve_crossings();

    assert!(pslg.validate().is_ok(), "should be valid after resolve");
    assert_eq!(pslg.vertex_count(), 5, "4 original + 1 intersection vertex");
    assert_eq!(pslg.segment_count(), 4, "2 original → 4 sub-segments");

    // The intersection vertex was appended last: index 4.
    let xv = pslg.vertices()[4];
    assert!(
        (xv.x - 0.5).abs() < 1e-12,
        "intersection x ≈ 0.5, got {}",
        xv.x
    );
    assert!(
        (xv.y - 0.5).abs() < 1e-12,
        "intersection y ≈ 0.5, got {}",
        xv.y
    );
}

#[test]
fn resolve_crossings_noop_on_valid_pslg() {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    let c = pslg.add_vertex(1.0, 1.0);
    pslg.add_segment(a, b);
    pslg.add_segment(b, c);

    assert!(pslg.validate().is_ok());
    pslg.resolve_crossings();
    assert!(pslg.validate().is_ok(), "valid PSLG must stay valid");
    assert_eq!(pslg.vertex_count(), 3, "no new vertices on valid PSLG");
    assert_eq!(pslg.segment_count(), 2, "no new segments on valid PSLG");
}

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

fn unit_square_with_hole(x: f64, y: f64) -> Pslg {
    let mut pslg = Pslg::new();
    let a = pslg.add_vertex(0.0, 0.0);
    let b = pslg.add_vertex(1.0, 0.0);
    let c = pslg.add_vertex(1.0, 1.0);
    let d = pslg.add_vertex(0.0, 1.0);
    pslg.add_segment(a, b);
    pslg.add_segment(b, c);
    pslg.add_segment(c, d);
    pslg.add_segment(d, a);
    pslg.add_hole(x, y);
    pslg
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

fn assert_pslg_scalar_behavior<T: Scalar>() {
    let zero = T::ZERO;
    let one = T::ONE;
    let two = T::from_int(2);
    let start = PslgVertex::<T>::from([zero, zero]);
    let end = PslgVertex::<T>::from((one, one));
    assert_eq!(start.dist_sq(&end), two);
    assert_eq!(start.midpoint(&end).x, <T as Scalar>::from_f64(0.5));
    assert_eq!(start.to_point2().y, zero);

    // Powers of two exercise scale-relative crossing behavior without adding
    // decimal representation error to the coordinate transformations.
    for scale in [
        <T as Scalar>::from_f64(1.0 / 1024.0),
        one,
        T::from_int(1024),
    ] {
        let mut pslg = Pslg::<T>::default();
        let a = pslg.add_vertex(-scale, -scale);
        let b = pslg.add_vertex(scale, scale);
        let c = pslg.add_vertex(-scale, scale);
        let d = pslg.add_vertex(scale, -scale);
        pslg.add_segment(a, b);
        pslg.add_segment(c, d);

        pslg.resolve_crossings();

        assert_eq!(pslg.vertex_count(), 5);
        assert_eq!(pslg.segment_count(), 4);
        assert_eq!(pslg.vertices()[4].x, zero);
        assert_eq!(pslg.vertices()[4].y, zero);
        assert_eq!(pslg.validate(), Ok(()));
    }

    for offset in [
        T::from_int(256) * <T as eunomia::RealField>::EPSILON,
        T::from_int(512) * <T as eunomia::RealField>::EPSILON,
    ] {
        let mut shallow = Pslg::<T>::default();
        let a = shallow.add_vertex(zero, zero);
        let b = shallow.add_vertex(one, zero);
        let c = shallow.add_vertex(zero, offset);
        let d = shallow.add_vertex(one, -offset);
        shallow.add_segment(a, b);
        shallow.add_segment(c, d);

        shallow.resolve_crossings();

        assert_eq!(shallow.vertex_count(), 5);
        assert_eq!(shallow.vertices()[4].x, <T as Scalar>::from_f64(0.5));
        assert_eq!(shallow.vertices()[4].y, zero);
        assert_eq!(shallow.validate(), Ok(()));
    }

    let mut overlap = Pslg::<T>::default();
    let a = overlap.add_vertex(zero, zero);
    let b = overlap.add_vertex(T::from_int(4), zero);
    let c = overlap.add_vertex(one, zero);
    let d = overlap.add_vertex(T::from_int(3), zero);
    overlap.add_segment(a, b);
    overlap.add_segment(c, d);
    overlap.resolve_crossings();
    assert_eq!(overlap.segment_count(), 3);
    assert_eq!(overlap.validate(), Ok(()));

    let epsilon = <T as eunomia::RealField>::EPSILON;
    let mut coincident = Pslg::<T>::default();
    coincident.add_vertex(one, zero);
    coincident.add_vertex(one + T::from_int(32) * epsilon, zero);
    assert!(matches!(
        coincident.validate(),
        Err(PslgValidationError::CoincidentVertices { .. })
    ));

    let mut distinct = Pslg::<T>::default();
    distinct.add_vertex(one, zero);
    distinct.add_vertex(one + T::from_int(256) * epsilon, zero);
    assert_eq!(distinct.validate(), Ok(()));
}

#[test]
fn pslg_geometry_uses_each_supported_scalar_precision() {
    assert_pslg_scalar_behavior::<f32>();
    assert_pslg_scalar_behavior::<f64>();
}

fn assert_crossing_at_scale<T: Scalar>(scale: T) {
    let zero = T::ZERO;
    let mut pslg = Pslg::<T>::default();
    let a = pslg.add_vertex(-scale, -scale);
    let b = pslg.add_vertex(scale, scale);
    let c = pslg.add_vertex(-scale, scale);
    let d = pslg.add_vertex(scale, -scale);
    pslg.add_segment(a, b);
    pslg.add_segment(c, d);

    pslg.resolve_crossings();

    assert_eq!(pslg.vertex_count(), 5, "scale={scale:?}");
    assert_eq!(pslg.segment_count(), 4);
    assert_eq!(pslg.vertices()[4].x, zero);
    assert_eq!(pslg.vertices()[4].y, zero);
    assert_eq!(pslg.validate(), Ok(()));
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

// ── Validation against exhaustive search ──────────────────────────────────────

/// Whether two segments share a point that is not a common endpoint, decided
/// in integers.
fn illegal_in_integers(points: &[(i64, i64)], s: (usize, usize), t: (usize, usize)) -> bool {
    let turn = |a: usize, b: usize, c: usize| {
        let ((ax, ay), (bx, by), (cx, cy)) = (points[a], points[b], points[c]);
        ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)).signum()
    };
    let strictly_inside = |a: usize, b: usize, p: usize| {
        let ((ax, ay), (bx, by), (px, py)) = (points[a], points[b], points[p]);
        turn(a, b, p) == 0 && (ax - px) * (bx - px) + (ay - py) * (by - py) < 0
    };
    let ((a, b), (c, d)) = (s, t);
    let crossing = turn(a, b, c) * turn(a, b, d) < 0 && turn(c, d, a) * turn(c, d, b) < 0;
    let touching = strictly_inside(a, b, c)
        || strictly_inside(a, b, d)
        || strictly_inside(c, d, a)
        || strictly_inside(c, d, b);
    crossing || touching
}

/// The sweep finds an illegal pair exactly when trying all pairs does, and the
/// pair that it names is one. Small coordinates make shared abscissas, vertical
/// segments, overlaps and T-junctions common.
fn assert_sweep_matches_all_pairs<T: Scalar>() {
    let mut rng = StdRng::seed_from_u64(5);
    let (mut valid, mut invalid) = (0, 0);
    for _ in 0..3000 {
        let side = rng.random_range(2_i64..9);
        let mut points: Vec<(i64, i64)> = (0..side * side).map(|i| (i / side, i % side)).collect();
        points.shuffle(&mut rng);
        let count = points.len();
        let mut segments: Vec<(usize, usize)> = Vec::new();
        for _ in 0..rng.random_range(1..7) {
            let (a, b) = (rng.random_range(0..count), rng.random_range(0..count));
            if a != b && !segments.contains(&(a, b)) && !segments.contains(&(b, a)) {
                segments.push((a, b));
            }
        }
        let mut pslg = Pslg::<T>::default();
        for &(x, y) in &points {
            pslg.add_vertex(
                <T as Scalar>::from_f64(x as f64),
                <T as Scalar>::from_f64(y as f64),
            );
        }
        for &(a, b) in &segments {
            pslg.add_segment(PslgVertexId::from_usize(a), PslgVertexId::from_usize(b));
        }

        let any = (0..segments.len())
            .any(|i| (0..i).any(|j| illegal_in_integers(&points, segments[i], segments[j])));
        match pslg.validate() {
            Ok(()) => {
                valid += 1;
                assert!(!any, "missed: {segments:?} between {points:?}");
            }
            Err(PslgValidationError::IntersectingSegments { first, second }) => {
                invalid += 1;
                assert!(first < second);
                let pair = [first, second].map(|s| segments[s.idx()]);
                assert!(illegal_in_integers(&points, pair[0], pair[1]), "{pair:?}");
            }
            Err(other) => panic!("{other}"),
        }
    }
    assert!(valid > 500 && invalid > 500, "{valid} valid, {invalid} not");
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
