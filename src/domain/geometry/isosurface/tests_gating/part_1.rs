//! Continuation of the `tests_gating.rs` tests, split to keep each file under the size budget.

use super::*;

#[test]
fn degenerate_grid_non_finite_iso_and_normal_modes() {
    // Axis with 1 node -> empty mesh, predicate never called.
    let flat = frame([3, 3, 1], [0.0; 3], [1.0; 3], IDENTITY);
    let flat_data = [1.0_f32; 9];
    let flat_field = SampledField::x_fastest(&flat_data, flat).expect("layout");
    let mut called = false;
    let empty =
        marching_cubes_gated::<f32, f64, _>(&flat_field, &IsoSurfaceOptions::new(0.5), |_| {
            called = true;
            true
        })
        .expect("ok");
    assert_eq!((empty.vertex_count(), empty.face_count()), (0, 0));
    assert!(!called);

    // Non-finite iso-value -> error, predicate never called.
    let unit = frame([2, 2, 2], [0.0; 3], [1.0; 3], IDENTITY);
    let data = [1.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let field = SampledField::x_fastest(&data, unit).expect("layout");
    for iso in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut called = false;
        let err = marching_cubes_gated::<f64, f64, _>(&field, &IsoSurfaceOptions::new(iso), |_| {
            called = true;
            true
        })
        .err();
        assert_eq!(err, Some(IsoSurfaceError::NonFiniteIsoValue));
        assert!(!called);
    }

    // Face and zero normal modes work identically through the gated entry point.
    let face_opts =
        IsoSurfaceOptions::new(0.5).with_normals(VertexNormals::Faces(NormalWeighting::Angle));
    let zero_opts = IsoSurfaceOptions::new(0.5).with_normals(VertexNormals::Zero);
    let face_mesh = marching_cubes_gated::<f64, f64, _>(&field, &face_opts, |_| true).expect("ok");
    let zero_mesh = marching_cubes_gated::<f64, f64, _>(&field, &zero_opts, |_| true).expect("ok");
    assert_eq!(face_mesh.face_count(), 1);
    assert_eq!(zero_mesh.face_count(), 1);
    assert!(face_mesh.vertices.iter().all(|(_, v)| v.normal.x > 0.0));
    assert!(zero_mesh
        .vertices
        .iter()
        .all(|(_, v)| [v.normal.x, v.normal.y, v.normal.z] == [0.0; 3]));
}

#[test]
fn masked_extraction_ignores_unmeasured_sentinels_and_preserves_boundary_normals() {
    // Slab x in [start, cutoff) is measured on a sphere; outside holds
    // arbitrary sentinels (+10, -10, NaN). Forward (i == start) and backward
    // (i == cutoff - 1) one-sided differences must stay bit-exact across
    // sentinel choices and remain aligned with the outward sphere normal.
    let shape = [20, 20, 20];
    let (start, cutoff) = (8_usize, 12_usize);
    let f = frame(shape, [0.0; 3], [1.0; 3], IDENTITY);
    let centre = [9.5, 9.5, 9.5];
    let radius = 5.5;
    let build = |sentinel: f64| {
        let mut values = sphere_sdf_grid(&f, shape, centre, radius, Interior::Above);
        let mut weights = vec![0.0_f64; shape.iter().product()];
        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    let n = idx(shape, i, j, k);
                    if (start..cutoff).contains(&i) {
                        weights[n] = 2.0;
                    } else {
                        values[n] = sentinel;
                    }
                }
            }
        }
        (values, weights)
    };
    let options = IsoSurfaceOptions::new(0.0);
    let (vals_pos, weights) = build(10.0);
    let (vals_neg, _) = build(-10.0);
    let (vals_nan, _) = build(f64::NAN);
    let is_valid = |[i, j, k]: [usize; 3]| weights[idx(shape, i, j, k)] > 0.0;

    let field_pos = SampledField::x_fastest(&vals_pos, f).expect("layout");
    let field_neg = SampledField::x_fastest(&vals_neg, f).expect("layout");
    let field_nan = SampledField::x_fastest(&vals_nan, f).expect("layout");

    let m_pos = marching_cubes_masked::<f64, f64, _>(&field_pos, &options, is_valid).expect("pos");
    let m_neg = marching_cubes_masked::<f64, f64, _>(&field_neg, &options, is_valid).expect("neg");
    let m_nan = marching_cubes_masked::<f64, f64, _>(&field_nan, &options, is_valid).expect("nan");
    assert!(m_pos.face_count() > 0);
    assert_meshes_bit_equal(&m_pos, &m_neg);
    assert_meshes_bit_equal(&m_pos, &m_nan);

    let (x_min, x_max) = (
        f64::from(u32::try_from(start).expect("small")),
        f64::from(u32::try_from(cutoff - 1).expect("small")),
    );
    let (mut saw_min_rim, mut saw_max_rim) = (false, false);
    for (_, v) in m_pos.vertices.iter() {
        assert!(v.position.x >= x_min && v.position.x <= x_max);
        saw_min_rim |= (v.position.x - x_min).abs() < 1e-12;
        saw_max_rim |= (v.position.x - x_max).abs() < 1e-12;
        let dot = sphere_normal_dot(v, centre);
        assert!(
            dot > 0.98,
            "boundary normal misaligned at {:?}: dot={dot:.4}",
            v.position
        );
    }
    assert!(saw_min_rim && saw_max_rim);

    // Confirm cell-only gating IS poisoned by the finite sentinel +10.0 on the rim.
    let gated_pos = marching_cubes_gated::<f64, f64, _>(&field_pos, &options, |cell| {
        cell_all_corners(shape, cell, |n| weights[n] > 0.0)
    })
    .expect("gated");
    let min_dot_gated = gated_pos
        .vertices
        .iter()
        .map(|(_, v)| sphere_normal_dot(v, centre))
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_dot_gated < 0.2,
        "expected sentinel poisoning in cell-only gating, got min dot={min_dot_gated}"
    );
}

#[test]
fn masked_single_node_hole_shares_edges_with_no_orphans() {
    // Mask one NaN node on the sphere surface (dropping its incident cells) and
    // verify no orphaned vertices, no non-manifold edges, and unit normals.
    let shape = [16, 16, 16];
    let f = frame(shape, [0.0; 3], [1.0; 3], IDENTITY);
    let centre = [7.5, 7.5, 7.5];
    let mut values = sphere_sdf_grid(&f, shape, centre, 4.5, Interior::Above);
    let bad_node = [12, 7, 7];
    values[idx(shape, bad_node[0], bad_node[1], bad_node[2])] = f64::NAN;
    let field = SampledField::x_fastest(&values, f).expect("layout");
    let mesh = marching_cubes_masked::<f64, f64, _>(&field, &IsoSurfaceOptions::new(0.0), |n| {
        n != bad_node
    })
    .expect("masked");
    let full = marching_cubes::<f64, f64>(&field, &IsoSurfaceOptions::new(0.0)).expect("full");
    assert!(mesh.face_count() > 0 && mesh.face_count() < full.face_count());
    let (closed, _) = topology(&mesh);
    assert!(!closed, "single masked node opens the sphere");

    let mut used = std::collections::HashSet::new();
    let mut directed = std::collections::HashSet::new();
    for face in mesh.faces.iter() {
        let [a, b, c] = face.vertices.map(crate::domain::core::index::VertexId::raw);
        for v in [a, b, c] {
            used.insert(v);
        }
        for e in [(a, b), (b, c), (c, a)] {
            assert!(directed.insert(e), "non-manifold directed edge {e:?}");
        }
    }
    assert_eq!(used.len(), mesh.vertex_count(), "orphaned vertex emitted");
    for (_, v) in mesh.vertices.iter() {
        let len = (v.normal.x.powi(2) + v.normal.y.powi(2) + v.normal.z.powi(2)).sqrt();
        assert!(len.is_finite() && (len - 1.0).abs() < 1e-12);
    }
}
