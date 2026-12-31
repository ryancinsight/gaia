//! Tests for the venturi channel builder.

use super::*;
use crate::domain::core::index::{FaceId, VertexId};

/// Pins the pre-refactor ring layout the same way as the serpentine
/// builder's characterization test: ring 0 sits at `z = 0`, inside the
/// inlet section (`0 <= l_inlet`), so its radius is the closed-form
/// `d_inlet / 2` with no piecewise taper applied. The `PackedRows` storage
/// swap must not reorder or drop rows, so this must hold unchanged
/// before and after it.
#[test]
fn venturi_ring_topology_is_pinned() {
    let mesh = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
        .with_resolution(4, 2)
        .build_surface()
        .expect("should succeed");

    // Four even steps (z = 0, 0.05, 0.10, 0.15) plus the breakpoints
    // 0.02, 0.06, 0.07 and 0.13 give eight rings.
    // n_ang = if circular { resolution_y.max(2) * 4 } = 8.
    let nx = 8usize;
    let n_ang = 8usize;
    assert_eq!(mesh.vertices.len(), nx * n_ang + 2);
    assert_eq!(
        mesh.faces.as_slice().len(),
        2 * n_ang * (nx - 1) + 2 * n_ang
    );

    let r = 0.010 / 2.0;
    let eps = 1e-12; // several ULPs above f64 sin_cos error at this magnitude
    for ia in 0..n_ang {
        let theta = std::f64::consts::TAU * ia as f64 / n_ang as f64;
        let (sin_t, cos_t) = theta.sin_cos();
        let actual = mesh.vertices.position(VertexId::from_usize(ia));
        assert!(
            (actual.x - r * cos_t).abs() < eps
                && (actual.y - r * sin_t).abs() < eps
                && actual.z.abs() < eps,
            "ring-0 vertex {ia}: expected ({}, {}, 0.0), got ({}, {}, {})",
            r * cos_t,
            r * sin_t,
            actual.x,
            actual.y,
            actual.z
        );
    }

    let f0 = mesh.faces.get(FaceId::from_usize(0));
    assert_eq!(
        f0.vertices,
        [
            VertexId::from_usize(0),
            VertexId::from_usize(1),
            VertexId::from_usize(n_ang + 1),
        ]
    );
    let f1 = mesh.faces.get(FaceId::from_usize(1));
    assert_eq!(
        f1.vertices,
        [
            VertexId::from_usize(0),
            VertexId::from_usize(n_ang + 1),
            VertexId::from_usize(n_ang),
        ]
    );
}

/// A throat shorter than the ring spacing still gets its own rings, so the
/// narrowest ring is the throat and the cone normals tilt with the wall.
#[test]
fn short_throat_keeps_its_radius_and_cone_normals() {
    let (d_in, d_th) = (0.010, 0.004);
    let mesh = VenturiMeshBuilder::new(d_in, d_th, 0.020, 0.040, 0.002, 0.060, 0.020)
        .build_surface()
        .expect("should succeed");
    let narrowest = mesh
        .vertices
        .iter()
        .map(|(_, v)| v.position.x.hypot(v.position.y))
        .filter(|&r| r > 0.0)
        .fold(f64::INFINITY, f64::min);
    assert!(
        (narrowest - d_th / 2.0).abs() < 1e-12,
        "narrowest ring radius {narrowest}, throat radius {}",
        d_th / 2.0
    );

    // Mid convergent cone: dr/dz = (0.002 - 0.005) / 0.040.
    let slope: f64 = (d_th - d_in) / 2.0 / 0.040;
    let expected_nz = -slope / slope.hypot(1.0);
    let mid_cone = mesh
        .vertices
        .iter()
        .map(|(_, v)| (v.position, v.normal))
        .filter(|(p, _)| p.z > 0.021 && p.z < 0.059 && p.x.hypot(p.y) > 0.0)
        .collect::<Vec<_>>();
    assert!(!mid_cone.is_empty());
    for (_, n) in mid_cone {
        assert!((n.z - expected_nz).abs() < 1e-12, "normal z {}", n.z);
        assert!((n.norm() - 1.0).abs() < 1e-12);
    }
}

/// Issue #316: all of these made a mesh, some with NaN vertices.
#[test]
fn invalid_venturi_parameters_are_rejected() {
    let valid = [0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020];
    let build = |[d_in, d_th, l_in, l_conv, l_th, l_div, l_out]: [f64; 7]| {
        VenturiMeshBuilder::new(d_in, d_th, l_in, l_conv, l_th, l_div, l_out).build_surface()
    };
    let with = |index: usize, value: f64| {
        let mut parameters = valid;
        parameters[index] = value;
        build(parameters)
    };
    let cases = [
        (
            with(0, 0.0),
            "venturi parameter d_inlet must be finite and > 0, got 0",
        ),
        (
            with(1, -0.004),
            "venturi parameter d_throat must be finite and > 0, got -0.004",
        ),
        (
            with(1, 0.011),
            "venturi parameter d_throat must not exceed d_inlet, got 0.011 and 0.01",
        ),
        (
            with(4, -0.010),
            "venturi parameter l_throat must be finite and >= 0, got -0.01",
        ),
        (
            with(6, f64::INFINITY),
            "venturi parameter l_outlet must be finite and >= 0, got inf",
        ),
        (
            build([0.010, 0.004, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "venturi parameter length must be finite and > 0, got 0",
        ),
        (
            VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
                .with_resolution(usize::MAX, 4)
                .build_surface(),
            "venturi resolution overflows the vertex indices",
        ),
    ];
    for (result, expected) in cases {
        assert_eq!(result.map(|_| ()).unwrap_err().0, expected);
    }

    // A straight pipe, and a throat without a length of its own.
    for mesh in [with(1, 0.010), with(4, 0.0)] {
        let mut mesh = mesh.unwrap();
        assert!(mesh.is_watertight());
        assert!(mesh.signed_volume() > 0.0);
    }
}

#[test]
fn venturi_produces_non_empty_mesh() {
    let mesh = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
        .build_surface()
        .expect("should succeed");
    assert!(!mesh.faces.is_empty());
    assert!(!mesh.vertices.is_empty());
}

#[test]
fn venturi_resolution_affects_face_count() {
    let lo = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
        .with_resolution(4, 2)
        .build_surface()
        .unwrap();
    let hi = VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020)
        .with_resolution(8, 4)
        .build_surface()
        .unwrap();
    assert!(hi.faces.len() > lo.faces.len());
}
