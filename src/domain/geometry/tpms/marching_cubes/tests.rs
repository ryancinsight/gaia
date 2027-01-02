//! Regression tests for the TPMS extractors on the shared engine
//! (gaia#331 weld collapse, gaia#334 winding).

use std::collections::HashMap;

use aequitas::systems::si::{quantities::Length, units::Millimeter};

use crate::domain::core::index::VertexId;
use crate::domain::geometry::tpms::{
    build_tpms_box, build_tpms_box_graded, build_tpms_sphere, Gyroid, SchwarzP, TpmsBounds,
    TpmsBoxParams, TpmsParams,
};
use crate::domain::mesh::IndexedMesh;

fn mm(value: f64) -> Length<f64> {
    Length::from_unit::<Millimeter>(value)
}

/// Faces with a repeated vertex id, and undirected edges with more than two
/// incident faces.
fn defects(mesh: &IndexedMesh) -> (usize, usize) {
    let mut repeated = 0;
    let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
    for face in mesh.faces.iter() {
        let [a, b, c] = face.vertices.map(VertexId::raw);
        if a == b || b == c || c == a {
            repeated += 1;
        }
        for (u, w) in [(a, b), (b, c), (c, a)] {
            *edges.entry((u.min(w), u.max(w))).or_default() += 1;
        }
    }
    (repeated, edges.values().filter(|&&n| n > 2).count())
}

/// Every undirected edge has exactly two faces that traverse it in opposite
/// directions.
fn closed_and_oriented(mesh: &IndexedMesh) -> bool {
    let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
    for face in mesh.faces.iter() {
        let [a, b, c] = face.vertices.map(VertexId::raw);
        for e in [(a, b), (b, c), (c, a)] {
            *directed.entry(e).or_default() += 1;
        }
    }
    directed
        .iter()
        .all(|(&(a, b), &n)| n == 1 && directed.get(&(b, a)) == Some(&1))
}

/// `(faces whose winding agrees with their stored vertex normals, faces that
/// disagree)`, over faces with non-zero area.
fn winding_vs_normals(mesh: &IndexedMesh) -> (usize, usize) {
    let (mut agree, mut disagree) = (0, 0);
    for face in mesh.faces.iter() {
        let [p0, p1, p2] = face.vertices.map(|v| *mesh.vertices.position(v));
        let face_normal = (p1 - p0).cross(p2 - p0);
        let stored = face
            .vertices
            .iter()
            .map(|&v| *mesh.vertices.normal(v))
            .fold(leto::geometry::Vector3::zeros(), |sum, n| sum + n);
        let alignment = face_normal.dot(stored);
        if alignment > 0.0 {
            agree += 1;
        } else if alignment < 0.0 {
            disagree += 1;
        }
    }
    (agree, disagree)
}

#[test]
fn lattice_aligned_schwarz_p_sphere_has_no_collapsed_faces() {
    // Default parameters: the grid step is period/16, so many nodes sit on the
    // level set. The former 1e-4 weld merged their crossings (gaia#331).
    let mesh = build_tpms_sphere(&SchwarzP, &TpmsParams::default()).expect("valid params");
    assert!(mesh.face_count() > 10_000);
    assert_eq!(
        defects(&mesh),
        (0, 0),
        "repeated-index faces, non-manifold edges"
    );
}

#[test]
fn schwarz_p_sphere_faces_agree_with_gradient_normals() {
    let mesh = build_tpms_sphere(&SchwarzP, &TpmsParams::default()).expect("valid params");
    let (agree, disagree) = winding_vs_normals(&mesh);
    assert_eq!(
        disagree, 0,
        "{agree} faces agree, {disagree} disagree (gaia#334)"
    );
}

#[test]
fn box_clipped_gyroid_is_a_closed_outward_solid() {
    let params = TpmsBoxParams {
        bounds: TpmsBounds {
            min: [0.0, 0.0, 0.0].map(mm),
            max: [2.5, 2.5, 2.5].map(mm),
        },
        period: mm(2.5),
        resolution: 24,
        iso_value: 0.0,
    };
    let mesh = build_tpms_box(&Gyroid, &params).expect("valid params");
    assert_eq!(defects(&mesh), (0, 0));
    assert!(closed_and_oriented(&mesh));
    // The gyroid splits space into two congruent phases: the solid fills half
    // the box. The signed volume was −7.62 before gaia#334.
    let volume = mesh.signed_volume();
    let half_box = 0.5 * 2.5_f64.powi(3);
    assert!(
        (volume - half_box).abs() < 0.05 * half_box,
        "signed volume {volume}, expected ≈ {half_box}"
    );

    let graded = build_tpms_box_graded(&Gyroid, params.bounds, 24, 0.0, |_| Ok(mm(2.5)))
        .expect("valid params");
    assert_eq!(graded.face_count(), mesh.face_count());
    assert!((graded.signed_volume() - volume).abs() < 1e-9);
}

#[test]
fn tpms_sphere_rejects_non_finite_params_and_overflowing_resolution() {
    use crate::domain::geometry::primitives::PrimitiveError;

    for bad in [f64::NAN, f64::INFINITY] {
        let bad_radius = TpmsParams {
            radius: mm(bad),
            ..TpmsParams::default()
        };
        assert!(matches!(
            build_tpms_sphere(&Gyroid, &bad_radius),
            Err(PrimitiveError::InvalidParam(_))
        ));

        let bad_period = TpmsParams {
            period: mm(bad),
            ..TpmsParams::default()
        };
        assert!(matches!(
            build_tpms_sphere(&Gyroid, &bad_period),
            Err(PrimitiveError::InvalidParam(_))
        ));
    }

    for bad_res in [usize::MAX, 1usize << 22] {
        let bad = TpmsParams {
            resolution: bad_res,
            ..TpmsParams::default()
        };
        assert!(matches!(
            build_tpms_sphere(&Gyroid, &bad),
            Err(PrimitiveError::InvalidParam(_))
        ));
    }
}

#[test]
fn marching_cubes_extract_handles_zero_resolution() {
    let mut mesh = IndexedMesh::new();
    let params = super::McParams {
        radius: mm(5.0),
        resolution: 0,
        period: mm(2.5),
        iso_value: 0.0,
    };
    super::extract(
        &mut mesh,
        &params,
        |_, _, _, _| 0.0,
        |_, _, _, _| crate::domain::core::scalar::Vector3r::y(),
    );
    assert_eq!(mesh.face_count(), 0);
    assert_eq!(mesh.vertex_count(), 0);
}
