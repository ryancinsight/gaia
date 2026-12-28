//! Tests for per-cell validity and support gating in [`marching_cubes_gated`].

use super::tests::{face_points, frame, topology, world, IDENTITY, MIRROR, ROTATION};
use super::{
    marching_cubes, marching_cubes_gated, Interior, IsoSurfaceError, IsoSurfaceOptions,
    SampledField, VertexNormals,
};
use crate::domain::mesh::indexed::NormalWeighting;

fn idx(shape: [usize; 3], i: usize, j: usize, k: usize) -> usize {
    i + shape[0] * (j + shape[1] * k)
}

fn cell_all_corners(
    shape: [usize; 3],
    cell: [usize; 3],
    mut pred: impl FnMut(usize) -> bool,
) -> bool {
    let [i, j, k] = cell;
    for dk in 0..=1 {
        for dj in 0..=1 {
            for di in 0..=1 {
                if !pred(idx(shape, i + di, j + dj, k + dk)) {
                    return false;
                }
            }
        }
    }
    true
}

#[test]
fn fully_valid_predicate_matches_marching_cubes_identically() {
    let shape = [20, 18, 16];
    let radius = 5.4;
    for (direction, interior) in [(ROTATION, Interior::Above), (MIRROR, Interior::Below)] {
        let f = frame(shape, [-2.0, 1.0, 3.0], [0.8, 1.1, 0.9], direction);
        let origin_centre = world(&f, [10, 9, 8]);
        let mut values = Vec::with_capacity(shape.iter().product());
        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    let p = world(&f, [i, j, k]);
                    let d = (0..3)
                        .map(|a| (p[a] - origin_centre[a]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let sdf = match interior {
                        Interior::Above => radius - d,
                        Interior::Below => d - radius,
                    };
                    values.push(sdf);
                }
            }
        }
        let field = SampledField::x_fastest(&values, f).expect("layout");
        let options = IsoSurfaceOptions::new(0.0).with_interior(interior);
        let baseline = marching_cubes::<f64, f64>(&field, &options).expect("extract");
        let gated = marching_cubes_gated::<f64, f64, _>(&field, &options, |_| true).expect("gated");

        assert!(baseline.face_count() > 0);
        assert_eq!(gated.vertex_count(), baseline.vertex_count());
        assert_eq!(gated.face_count(), baseline.face_count());
        assert_eq!(face_points(&gated), face_points(&baseline));
        for ((_, va), (_, vb)) in gated.vertices.iter().zip(baseline.vertices.iter()) {
            assert_eq!(va.position.x.to_bits(), vb.position.x.to_bits());
            assert_eq!(va.position.y.to_bits(), vb.position.y.to_bits());
            assert_eq!(va.position.z.to_bits(), vb.position.z.to_bits());
            assert_eq!(va.normal.x.to_bits(), vb.normal.x.to_bits());
            assert_eq!(va.normal.y.to_bits(), vb.normal.y.to_bits());
            assert_eq!(va.normal.z.to_bits(), vb.normal.z.to_bits());
        }
        for (fa, fb) in gated.faces.iter().zip(baseline.faces.iter()) {
            assert_eq!(fa.vertices, fb.vertices);
        }
    }
}

#[test]
fn unmeasured_cells_with_non_positive_weight_emit_zero_triangles() {
    let shape = [2, 2, 2];
    let f = frame(shape, [0.0; 3], [1.0; 3], IDENTITY);
    let mut values = [0.0_f32; 8];
    values[0] = 1.0;
    let field = SampledField::x_fastest(&values, f).expect("layout");
    let options = IsoSurfaceOptions::new(0.5);

    // Sanity: ungated extracts one triangle.
    let ungated = marching_cubes::<f32, f64>(&field, &options).expect("extract");
    assert_eq!((ungated.vertex_count(), ungated.face_count()), (3, 1));

    // Zero weight everywhere -> skipped.
    let zero_weights = [0.0_f32; 8];
    let mesh = marching_cubes_gated::<f32, f64, _>(&field, &options, |cell| {
        cell_all_corners(shape, cell, |n| zero_weights[n] > 0.0)
    })
    .expect("gated");
    assert_eq!((mesh.vertex_count(), mesh.face_count()), (0, 0));

    // Negative weight on a single corner -> cell skipped.
    let mut neg_weights = [1.0_f32; 8];
    neg_weights[7] = -0.5;
    let mesh = marching_cubes_gated::<f32, f64, _>(&field, &options, |cell| {
        cell_all_corners(shape, cell, |n| neg_weights[n] > 0.0)
    })
    .expect("gated");
    assert_eq!((mesh.vertex_count(), mesh.face_count()), (0, 0));

    // Unmeasured cell containing NaN and ±Inf values is never read and emits nothing.
    let toxic = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0,
        -1.0,
        f64::NAN,
        0.0,
    ];
    let toxic_field = SampledField::x_fastest(&toxic, f).expect("layout");
    let mesh =
        marching_cubes_gated::<f64, f64, _>(&toxic_field, &options, |_| false).expect("gated");
    assert_eq!((mesh.vertex_count(), mesh.face_count()), (0, 0));
}

#[test]
fn adjacent_nan_unmeasured_nodes_do_not_poison_valid_cell_output() {
    // 3x2x2 grid: cell [0,0,0] is fully measured with one bright corner;
    // the i = 2 slice is unmeasured and holds NaN.
    let shape = [3, 2, 2];
    let f = frame(shape, [0.0; 3], [1.0; 3], IDENTITY);
    let mut values = [0.0_f64; 12];
    let mut weights = [1.0_f64; 12];
    values[idx(shape, 0, 0, 0)] = 1.0;
    for k in 0..shape[2] {
        for j in 0..shape[1] {
            let n = idx(shape, 2, j, k);
            values[n] = f64::NAN;
            weights[n] = 0.0;
        }
    }
    let field = SampledField::x_fastest(&values, f).expect("layout");
    let options = IsoSurfaceOptions::new(0.5);
    let mesh = marching_cubes_gated::<f64, f64, _>(&field, &options, |cell| {
        cell_all_corners(shape, cell, |n| weights[n] > 0.0)
    })
    .expect("gated");

    assert_eq!((mesh.vertex_count(), mesh.face_count()), (3, 1));
    for (_, v) in mesh.vertices.iter() {
        assert!(v.position.x.is_finite() && v.position.y.is_finite() && v.position.z.is_finite());
        assert!(v.normal.x.is_finite() && v.normal.y.is_finite() && v.normal.z.is_finite());
        let len = (v.normal.x.powi(2) + v.normal.y.powi(2) + v.normal.z.powi(2)).sqrt();
        assert!((len - 1.0).abs() < 1e-12, "normal length {len}");
    }
}

#[test]
fn masked_out_uniform_block_emits_no_spurious_shell() {
    // A uniform negative-TSDF interior block (weight > 0) surrounded by
    // unmeasured positive-TSDF background (weight = 0). Ungated extraction
    // emits a closed spurious box shell; gated extraction must emit nothing.
    let shape = [10, 10, 10];
    let f = frame(shape, [0.0; 3], [1.0; 3], IDENTITY);
    let mut values = vec![1.0_f32; shape.iter().product()];
    let mut weights = vec![0.0_f32; shape.iter().product()];
    for k in 2..8 {
        for j in 2..8 {
            for i in 2..8 {
                let n = idx(shape, i, j, k);
                values[n] = -0.5;
                weights[n] = 1.0;
            }
        }
    }
    let field = SampledField::x_fastest(&values, f).expect("layout");
    let options = IsoSurfaceOptions::new(0.0).with_interior(Interior::Below);

    let ungated = marching_cubes::<f32, f64>(&field, &options).expect("extract");
    assert!(ungated.face_count() > 0);
    assert!(
        topology(&ungated).0,
        "ungated wraps the block in a closed shell"
    );

    let gated = marching_cubes_gated::<f32, f64, _>(&field, &options, |cell| {
        cell_all_corners(shape, cell, |n| weights[n] > 0.0)
    })
    .expect("gated");
    assert_eq!((gated.vertex_count(), gated.face_count()), (0, 0));
}

#[test]
fn half_masked_sphere_emits_no_spurious_back_of_surface_cap() {
    // Sample a sphere (positive inside), then mask out i >= cutoff with
    // weight = 0 and an opposite-sign value (+10.0) simulating an unobserved
    // region that would otherwise cause a spurious closing wall at the cut.
    let shape = [20, 20, 20];
    let cutoff = 11_usize;
    let f = frame(shape, [0.0; 3], [1.0; 3], IDENTITY);
    let centre = [9.5, 9.5, 9.5];
    let radius = 5.5;
    let mut values = vec![0.0_f64; shape.iter().product()];
    let mut weights = vec![0.0_f64; shape.iter().product()];
    for k in 0..shape[2] {
        for j in 0..shape[1] {
            for i in 0..shape[0] {
                let n = idx(shape, i, j, k);
                if i < cutoff {
                    let p = world(&f, [i, j, k]);
                    let d = (0..3)
                        .map(|a| (p[a] - centre[a]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    values[n] = radius - d;
                    weights[n] = 2.0;
                } else {
                    values[n] = 10.0;
                    weights[n] = 0.0;
                }
            }
        }
    }
    let field = SampledField::x_fastest(&values, f).expect("layout");
    let options = IsoSurfaceOptions::new(0.0);

    // Ungated extraction crosses into the masked region (x > cutoff - 1).
    let ungated = marching_cubes::<f64, f64>(&field, &options).expect("extract");
    let max_x_ungated = ungated
        .vertices
        .positions()
        .map(|p| p.x)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_x_ungated > f64::from(u32::try_from(cutoff - 1).expect("small")),
        "expected ungated mesh to leak into masked region, got max x = {max_x_ungated}"
    );

    // Gated extraction skips every cell touching i >= cutoff, so every vertex
    // lies within the measured slab [0, cutoff - 1], the surface is open (no cap),
    // and every face lies on the true sphere surface facing outward.
    let gated = marching_cubes_gated::<f64, f64, _>(&field, &options, |cell| {
        cell_all_corners(shape, cell, |n| weights[n] > 0.0)
    })
    .expect("gated");
    assert!(gated.face_count() > 0);
    let max_x_allowed = f64::from(u32::try_from(cutoff - 1).expect("small"));
    for p in gated.vertices.positions() {
        assert!(
            p.x <= max_x_allowed,
            "vertex leaked past measured boundary: x = {} > {max_x_allowed}",
            p.x
        );
        let r = ((p.x - centre[0]).powi(2) + (p.y - centre[1]).powi(2) + (p.z - centre[2]).powi(2))
            .sqrt();
        assert!(
            (r - radius).abs() < 0.05,
            "spurious vertex off sphere at radius {r} (expected {radius})"
        );
    }
    let (closed, _) = topology(&gated);
    assert!(!closed, "gated half-sphere must remain open, not capped");
    // Every open boundary edge must lie on the cut plane x == cutoff - 1;
    // no cracks or spurious holes inside the measured slab.
    let mut directed: std::collections::HashMap<(u32, u32), usize> =
        std::collections::HashMap::new();
    for face in gated.faces.iter() {
        let [a, b, c] = face.vertices.map(crate::domain::core::index::VertexId::raw);
        for e in [(a, b), (b, c), (c, a)] {
            *directed.entry(e).or_default() += 1;
        }
    }
    let mut boundary_edges = 0_usize;
    for (&(a, b), &count) in &directed {
        assert_eq!(count, 1, "non-manifold directed edge ({a}, {b})");
        if !directed.contains_key(&(b, a)) {
            boundary_edges += 1;
            let pa = gated
                .vertices
                .position(crate::domain::core::index::VertexId::new(a));
            let pb = gated
                .vertices
                .position(crate::domain::core::index::VertexId::new(b));
            assert!(
                (pa.x - max_x_allowed).abs() < 1e-12 && (pb.x - max_x_allowed).abs() < 1e-12,
                "boundary edge off cut plane x={max_x_allowed}: ({}, {}) -> ({}, {})",
                pa.x,
                pa.y,
                pb.x,
                pb.y
            );
        }
    }
    assert!(boundary_edges > 0, "expected open rim along cut plane");
    for [a, b, c] in face_points(&gated) {
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0 - centre[0],
            (a[1] + b[1] + c[1]) / 3.0 - centre[1],
            (a[2] + b[2] + c[2]) / 3.0 - centre[2],
        ];
        let dot = n[0] * centroid[0] + n[1] * centroid[1] + n[2] * centroid[2];
        assert!(dot > 0.0, "face points inward near masked boundary");
    }
}

#[test]
fn support_threshold_gates_low_weight_cells_and_queries_every_cell_once() {
    // Two disjoint 2x2x2 crossing cells inside a 4x2x2 grid:
    // cell [0,0,0] has weight 5.0; cell [2,0,0] has weight 1.0; middle is 5.0.
    let shape = [4, 2, 2];
    let f = frame(shape, [0.0; 3], [1.0; 3], IDENTITY);
    let mut values = [0.0_f32; 16];
    let mut weights = [5.0_f32; 16];
    values[idx(shape, 0, 0, 0)] = 1.0;
    values[idx(shape, 3, 0, 0)] = 1.0;
    weights[idx(shape, 3, 0, 0)] = 1.0;

    let field = SampledField::x_fastest(&values, f).expect("layout");
    let options = IsoSurfaceOptions::new(0.5);
    let min_support = 3.0_f32;

    let mut queried = 0_usize;
    let mut accepted = 0_usize;
    let mesh = marching_cubes_gated::<f32, f64, _>(&field, &options, |cell| {
        queried += 1;
        let ok = cell_all_corners(shape, cell, |n| weights[n] >= min_support);
        if ok {
            accepted += 1;
        }
        ok
    })
    .expect("gated");

    let total_cells = (shape[0] - 1) * (shape[1] - 1) * (shape[2] - 1);
    assert_eq!(queried, total_cells);
    assert_eq!(accepted, 2); // cells [0,0,0] and [1,0,0]; [2,0,0] rejected
    assert_eq!((mesh.vertex_count(), mesh.face_count()), (3, 1));
    for p in mesh.vertices.positions() {
        assert!(p.x <= 1.0, "low-support triangle leaked at x = {}", p.x);
    }
}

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
