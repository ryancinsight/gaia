use aequitas::systems::si::{quantities::Length, units::Millimeter};

use super::*;
use crate::domain::core::index::VertexId;
use crate::domain::geometry::tpms::Gyroid;

fn mm(value: f64) -> Length<f64> {
    Length::from_unit::<Millimeter>(value)
}

/// The `InvalidParam` message of a rejected build.
fn invalid_param<T>(result: Result<T, PrimitiveError>) -> String {
    match result {
        Err(PrimitiveError::InvalidParam(message)) => message,
        Err(other) => panic!("expected InvalidParam, got {other:?}"),
        Ok(_) => panic!("expected InvalidParam, the build succeeded"),
    }
}

fn box_mm(raw: [f64; 6]) -> TpmsBounds {
    TpmsBounds {
        min: [raw[0], raw[1], raw[2]].map(mm),
        max: [raw[3], raw[4], raw[5]].map(mm),
    }
}

#[test]
fn box_clip_produces_nonempty_mesh() {
    let params = TpmsBoxParams {
        bounds: box_mm([-5.0, -5.0, -5.0, 5.0, 5.0, 5.0]),
        period: mm(2.5),
        resolution: 16,
        iso_value: 0.0,
    };
    let mesh = build_tpms_box(&Gyroid, &params).expect("should succeed");
    assert!(
        mesh.face_count() > 0,
        "gyroid-in-box must produce at least one face"
    );
    assert!(
        mesh.vertex_count() > 0,
        "gyroid-in-box must produce at least one vertex"
    );
}

#[test]
fn box_clip_validates_degenerate_bounds() {
    let params = TpmsBoxParams {
        bounds: box_mm([5.0, 0.0, 0.0, 5.0, 10.0, 10.0]),
        period: mm(2.5),
        resolution: 16,
        iso_value: 0.0,
    };
    let message = invalid_param(build_tpms_box(&Gyroid, &params));
    assert!(message.contains("positive extents"), "{message}");
}

#[test]
fn box_clip_validates_low_resolution() {
    let params = TpmsBoxParams {
        bounds: box_mm([0.0, 0.0, 0.0, 10.0, 10.0, 10.0]),
        period: mm(2.5),
        resolution: 2,
        iso_value: 0.0,
    };
    let message = invalid_param(build_tpms_box(&Gyroid, &params));
    assert!(message.contains("resolution must be >= 4"), "{message}");
}

#[test]
fn box_clip_all_vertices_within_bounds() {
    let params = TpmsBoxParams {
        bounds: box_mm([-3.0, -2.0, -1.0, 4.0, 5.0, 6.0]),
        period: mm(3.0),
        resolution: 16,
        iso_value: 0.0,
    };
    let mesh = build_tpms_box(&Gyroid, &params).expect("should succeed");
    let eps = millimetres(params.period) / f64::from_count(params.resolution);
    for vid in 0..mesh.vertex_count() {
        let p = mesh.vertices.position(VertexId::from_usize(vid));
        assert!(
            p.x >= -3.0 - eps && p.x <= 4.0 + eps,
            "vertex x={} out of bounds",
            p.x,
        );
        assert!(
            p.y >= -2.0 - eps && p.y <= 5.0 + eps,
            "vertex y={} out of bounds",
            p.y,
        );
        assert!(
            p.z >= -1.0 - eps && p.z <= 6.0 + eps,
            "vertex z={} out of bounds",
            p.z,
        );
    }
}

#[test]
fn graded_uniform_matches_box_clip() {
    let raw = [-5.0, -5.0, -5.0, 5.0, 5.0, 5.0];
    let period = mm(2.5);
    let params = TpmsBoxParams {
        bounds: box_mm(raw),
        period,
        resolution: 16,
        iso_value: 0.0,
    };
    let uniform = build_tpms_box(&Gyroid, &params).unwrap();
    let graded = build_tpms_box_graded(&Gyroid, box_mm(raw), 16, 0.0, move |_| Ok(period)).unwrap();
    assert_eq!(
        uniform.face_count(),
        graded.face_count(),
        "constant-period graded must produce same face count as uniform"
    );
}

#[test]
fn graded_mesh_nonempty() {
    let mesh = build_tpms_box_graded(
        &Gyroid,
        box_mm([0.0, 0.0, 0.0, 10.0, 10.0, 5.0]),
        20,
        0.0,
        |position| {
            let y = position[1].in_unit::<Millimeter>();
            let y_frac = y / 10.0;
            let wall_dist = (2.0 * (y_frac - 0.5)).abs();
            Ok(mm(5.0 * (1.0 - wall_dist) + 1.5 * wall_dist))
        },
    )
    .unwrap();
    assert!(mesh.face_count() > 0, "graded gyroid must produce faces");
}

#[test]
fn graded_rejects_degenerate_bounds() {
    let message = invalid_param(build_tpms_box_graded(
        &Gyroid,
        box_mm([0.0, 0.0, 0.0, 0.0, 10.0, 10.0]),
        16,
        0.0,
        |_| Ok(mm(3.0)),
    ));
    assert!(message.contains("positive extents"), "{message}");
}

#[test]
fn graded_rejects_non_positive_period() {
    let error = build_tpms_box_graded(
        &Gyroid,
        box_mm([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]),
        8,
        0.0,
        |_| Ok(mm(0.0)),
    );
    let message = invalid_param(error);
    assert!(
        message.contains("period must be positive and finite"),
        "{message}"
    );
    let error = build_tpms_box_graded(
        &Gyroid,
        box_mm([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]),
        8,
        0.0,
        |_| Ok(Length::from_base(-0.001)),
    );
    let message = invalid_param(error);
    assert!(
        message.contains("period must be positive and finite"),
        "{message}"
    );
}

#[test]
fn box_clip_rejects_non_finite_period_and_overflowing_resolution() {
    for bad_period in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let params = TpmsBoxParams {
            bounds: box_mm([0.0, 0.0, 0.0, 10.0, 10.0, 10.0]),
            period: mm(bad_period),
            resolution: 8,
            iso_value: 0.0,
        };
        let message = invalid_param(build_tpms_box(&Gyroid, &params));
        assert!(
            message.contains("period must be finite and > 0"),
            "{message}"
        );
    }

    for bad_res in [usize::MAX, 1usize << 22] {
        let params = TpmsBoxParams {
            bounds: box_mm([0.0, 0.0, 0.0, 10.0, 10.0, 10.0]),
            period: mm(2.5),
            resolution: bad_res,
            iso_value: 0.0,
        };
        let message = invalid_param(build_tpms_box(&Gyroid, &params));
        assert!(message.contains("overflows grid"), "{message}");

        let graded_message = invalid_param(build_tpms_box_graded(
            &Gyroid,
            box_mm([0.0, 0.0, 0.0, 10.0, 10.0, 10.0]),
            bad_res,
            0.0,
            |_| Ok(mm(2.5)),
        ));
        assert!(
            graded_message.contains("overflows grid"),
            "{graded_message}"
        );
    }
}

#[test]
fn graded_rejects_non_finite_period() {
    for bad_period in [f64::NAN, f64::INFINITY] {
        let message = invalid_param(build_tpms_box_graded(
            &Gyroid,
            box_mm([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]),
            8,
            0.0,
            |_| Ok(mm(bad_period)),
        ));
        assert!(
            message.contains("period must be positive and finite"),
            "{message}"
        );
    }
}
