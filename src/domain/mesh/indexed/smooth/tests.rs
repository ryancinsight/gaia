//! Tests for Laplacian and Taubin smoothing.

use std::collections::HashMap;

use aequitas::systems::si::{
    quantities::{Angle, Length},
    units::Millimeter,
};
use gaia_cartesian::{AxisSpacing, WorldPosition};
use leto::geometry::{Point3, Vector3};

use super::{BoundaryConstraint, LaplacianSmoothing, SmoothingError, TaubinSmoothing};
use crate::domain::core::index::VertexId;
use crate::domain::geometry::isosurface::{
    marching_cubes, IsoSurfaceOptions, OrthonormalGridFrame, SampledField,
};
use crate::domain::mesh::IndexedMesh;

fn add(mesh: &mut IndexedMesh, p: [f64; 3]) -> VertexId {
    mesh.add_vertex_unique(Point3::new(p[0], p[1], p[2]), Vector3::zeros())
}

fn position(mesh: &IndexedMesh, v: VertexId) -> [f64; 3] {
    let p = mesh.vertices.position(v);
    [p.x, p.y, p.z]
}

/// Open square pyramid: apex `(0, 0, 1)` over the unit square's corners.
fn pyramid() -> (IndexedMesh, VertexId, [VertexId; 4]) {
    let mut mesh = IndexedMesh::new();
    let apex = add(&mut mesh, [0.0, 0.0, 1.0]);
    let base = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
    .map(|p| add(&mut mesh, p));
    for i in 0..4 {
        mesh.add_face(apex, base[i], base[(i + 1) % 4]);
    }
    (mesh, apex, base)
}

fn laplacian(
    iterations: usize,
    relaxation: f64,
    boundary: BoundaryConstraint,
) -> LaplacianSmoothing<f64> {
    LaplacianSmoothing {
        iterations,
        relaxation,
        boundary,
        ..LaplacianSmoothing::default()
    }
}

#[test]
fn one_step_moves_each_vertex_toward_its_neighbour_mean() {
    // ritk-vtk SmoothFilter semantics: Jacobi update from the previous
    // positions, all vertices free.
    let (mut mesh, apex, base) = pyramid();
    mesh.smooth_laplacian(&laplacian(1, 0.5, BoundaryConstraint::Free))
        .expect("valid");
    assert_eq!(position(&mesh, apex), [0.0, 0.0, 0.5]);
    // Base corner 0 has neighbours apex, corner 1 and corner 3:
    // mean = (0, 0, 1/3); half-way from (1, 0, 0).
    let p = position(&mesh, base[0]);
    let want = [0.5, 0.0, 1.0 / 6.0];
    assert!((0..3).all(|k| (p[k] - want[k]).abs() < 1e-15), "{p:?}");

    let (mut mesh, apex, _) = pyramid();
    mesh.smooth_laplacian(&laplacian(1, 1.0, BoundaryConstraint::Free))
        .expect("valid");
    assert_eq!(position(&mesh, apex), [0.0, 0.0, 0.0]);
}

#[test]
fn zero_iterations_or_zero_relaxation_change_nothing() {
    for params in [
        laplacian(0, 0.5, BoundaryConstraint::Free),
        laplacian(5, 0.0, BoundaryConstraint::Free),
    ] {
        let (mut mesh, apex, _) = pyramid();
        mesh.smooth_laplacian(&params).expect("valid");
        assert_eq!(position(&mesh, apex), [0.0, 0.0, 1.0]);
    }
}

#[test]
fn isolated_vertices_stay_put() {
    let (mut mesh, _, _) = pyramid();
    let lone = add(&mut mesh, [5.0, 5.0, 5.0]);
    mesh.smooth_laplacian(&LaplacianSmoothing::default())
        .expect("valid");
    mesh.smooth_taubin(&TaubinSmoothing::default())
        .expect("valid");
    assert_eq!(position(&mesh, lone), [5.0, 5.0, 5.0]);
}

#[test]
fn fixed_boundary_holds_the_rim() {
    let (mut mesh, apex, base) = pyramid();
    mesh.smooth_laplacian(&laplacian(3, 0.5, BoundaryConstraint::Fixed))
        .expect("valid");
    assert_eq!(position(&mesh, base[0]), [1.0, 0.0, 0.0]);
    assert_eq!(position(&mesh, apex), [0.0, 0.0, 0.125]);
}

/// A bumpy `n × n` patch over `[0, 1]²` with a straight rim.
fn patch(n: usize) -> (IndexedMesh, Vec<VertexId>) {
    let mut mesh = IndexedMesh::new();
    let step = 1.0 / f64::from(u32::try_from(n - 1).expect("small"));
    let mut ids = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            let (fi, fj) = (
                f64::from(u32::try_from(i).expect("small")),
                f64::from(u32::try_from(j).expect("small")),
            );
            // Rim nodes are jittered *along* the rim; interior nodes bumped in z.
            let along = if (i + j) % 2 == 0 {
                0.2 * step
            } else {
                -0.2 * step
            };
            let x = fi * step + if j == 0 || j == n - 1 { along } else { 0.0 };
            let y = fj * step + if i == 0 || i == n - 1 { along } else { 0.0 };
            let corner = (i == 0 || i == n - 1) && (j == 0 || j == n - 1);
            let (x, y) = if corner {
                (fi * step, fj * step)
            } else {
                (x, y)
            };
            let z = if i == 0 || j == 0 || i == n - 1 || j == n - 1 {
                0.0
            } else {
                0.1 * ((i * 7 + j * 3) % 5) as f64
            };
            ids.push(add(&mut mesh, [x, y, z]));
        }
    }
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let v = |a: usize, b: usize| ids[b * n + a];
            mesh.add_face(v(i, j), v(i + 1, j), v(i + 1, j + 1));
            mesh.add_face(v(i, j), v(i + 1, j + 1), v(i, j + 1));
        }
    }
    (mesh, ids)
}

#[test]
fn along_boundary_slides_rim_vertices_on_the_rim() {
    let n = 7;
    let (mut mesh, ids) = patch(n);
    mesh.smooth_laplacian(&laplacian(10, 0.5, BoundaryConstraint::Along))
        .expect("valid");
    for j in 0..n {
        for i in 0..n {
            let p = position(&mesh, ids[j * n + i]);
            let corner = (i == 0 || i == n - 1) && (j == 0 || j == n - 1);
            if corner {
                // Two rim edges turning by 90° > the 15° edge angle.
                let step = 1.0 / f64::from(u32::try_from(n - 1).expect("small"));
                let fi = f64::from(u32::try_from(i).expect("small"));
                let fj = f64::from(u32::try_from(j).expect("small"));
                assert_eq!(p, [fi * step, fj * step, 0.0], "corner moved");
            }
            if i == 0 {
                assert!(p[0].abs() < 1e-15, "x rim left at {p:?}");
            }
            if j == 0 {
                assert!(p[1].abs() < 1e-15, "y rim left at {p:?}");
            }
            if i == 0 || j == 0 || i == n - 1 || j == n - 1 {
                assert!(p[2].abs() < 1e-15, "rim lifted at {p:?}");
            }
        }
    }
}

/// Closed cube `[-1, 1]³` with `n × n` quads per face, split into triangles,
/// wound outward.
fn cube(n: usize) -> IndexedMesh {
    let mut mesh = IndexedMesh::new();
    let mut index: HashMap<[i64; 3], VertexId> = HashMap::new();
    let half = i64::try_from(n).expect("small");
    let mut vertex = |mesh: &mut IndexedMesh, g: [i64; 3]| {
        *index.entry(g).or_insert_with(|| {
            let p = g.map(|c| {
                f64::from(i32::try_from(c).expect("small"))
                    / f64::from(i32::try_from(half).expect("small"))
            });
            add(mesh, p)
        })
    };
    // Each face: fixed axis `a` at sign `s`, spanned by axes `u`, `w` chosen
    // so that u × w points along +s·e_a.
    for (a, u, w) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        for s in [-1_i64, 1] {
            for p in 0..n {
                for q in 0..n {
                    let (p, q) = (
                        i64::try_from(p).expect("small"),
                        i64::try_from(q).expect("small"),
                    );
                    let grid = |dp: i64, dq: i64| {
                        let mut g = [0_i64; 3];
                        g[a] = s * half;
                        g[u] = 2 * (p + dp) - half;
                        g[w] = 2 * (q + dq) - half;
                        g
                    };
                    let quad = [grid(0, 0), grid(1, 0), grid(1, 1), grid(0, 1)];
                    let ids = quad.map(|g| vertex(&mut mesh, g));
                    let ids = if s > 0 {
                        ids
                    } else {
                        [ids[0], ids[3], ids[2], ids[1]]
                    };
                    mesh.add_face(ids[0], ids[1], ids[2]);
                    mesh.add_face(ids[0], ids[2], ids[3]);
                }
            }
        }
    }
    mesh
}

#[test]
fn feature_edges_keep_a_cube_a_cube() {
    let mut mesh = cube(4);
    let volume_before = mesh.signed_volume();
    assert!((volume_before - 8.0).abs() < 1e-12);
    let params = TaubinSmoothing {
        feature_angle: Some(Angle::from_base(30_f64.to_radians())),
        ..TaubinSmoothing::default()
    };
    mesh.smooth_taubin(&params).expect("valid");
    for p in mesh.vertices.positions() {
        let linf = p.x.abs().max(p.y.abs()).max(p.z.abs());
        assert!((linf - 1.0).abs() < 1e-12, "vertex {p:?} left the cube");
    }
    assert!((mesh.signed_volume() - 8.0).abs() < 1e-9);

    // Without feature detection the corners are rounded off.
    let mut free = cube(4);
    free.smooth_laplacian(&LaplacianSmoothing::default())
        .expect("valid");
    assert!(free.signed_volume() < 7.0);
}

fn ball_mesh() -> (IndexedMesh, [f64; 3], f64) {
    let mm = Length::<f64>::from_unit::<Millimeter>;
    let n = 24;
    let frame = OrthonormalGridFrame::try_new(
        [n; 3],
        [mm(0.0); 3].map(WorldPosition::from_length),
        [mm(1.0); 3].map(AxisSpacing::from_length),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .expect("frame");
    let centre = [11.6, 11.3, 11.45];
    let radius = 8.0;
    let mut values = Vec::with_capacity(n * n * n);
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let p = [i, j, k].map(|c| f64::from(u32::try_from(c).expect("small")));
                let r = ((p[0] - centre[0]).powi(2)
                    + (p[1] - centre[1]).powi(2)
                    + (p[2] - centre[2]).powi(2))
                .sqrt();
                values.push(radius - r);
            }
        }
    }
    let field = SampledField::x_fastest(&values, frame).expect("layout");
    let mesh = marching_cubes::<f64, f64>(&field, &IsoSurfaceOptions::new(0.0)).expect("extract");
    (mesh, centre, radius)
}

/// Root-mean-square deviation of the vertex radii from their mean, and the mean.
fn radial_stats(mesh: &IndexedMesh, centre: [f64; 3]) -> (f64, f64) {
    let radii: Vec<f64> = mesh
        .vertices
        .positions()
        .map(|p| {
            ((p.x - centre[0]).powi(2) + (p.y - centre[1]).powi(2) + (p.z - centre[2]).powi(2))
                .sqrt()
        })
        .collect();
    let count = f64::from(u32::try_from(radii.len()).expect("small"));
    let mean = radii.iter().sum::<f64>() / count;
    let rms = (radii.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / count).sqrt();
    (rms, mean)
}

#[test]
fn taubin_preserves_volume_where_laplacian_shrinks() {
    let (mut noisy, centre, _) = ball_mesh();
    // Deterministic radial noise of ±0.15 mm.
    let ids: Vec<VertexId> = noisy.vertices.iter().map(|(id, _)| id).collect();
    for (n, id) in ids.into_iter().enumerate() {
        let p = *noisy.vertices.position(id);
        let radial = Vector3::new(p.x - centre[0], p.y - centre[1], p.z - centre[2]);
        let offset = 0.15
            * if (n * 2_654_435_761) % 7 < 3 {
                1.0
            } else {
                -1.0
            };
        noisy
            .vertices
            .set_position(id, p + radial / radial.norm() * offset);
    }
    let volume = noisy.signed_volume();
    let (rms, mean) = radial_stats(&noisy, centre);

    let mut laplace = noisy.clone();
    laplace
        .smooth_laplacian(&LaplacianSmoothing::default())
        .expect("valid");
    let mut taubin = noisy.clone();
    taubin
        .smooth_taubin(&TaubinSmoothing::default())
        .expect("valid");

    let (laplace_rms, laplace_mean) = radial_stats(&laplace, centre);
    let (taubin_rms, taubin_mean) = radial_stats(&taubin, centre);
    assert!(
        laplace_rms < 0.5 * rms && taubin_rms < 0.5 * rms,
        "noise not removed: {rms} → {laplace_rms}, {taubin_rms}"
    );

    let laplace_loss = 1.0 - laplace.signed_volume() / volume;
    let taubin_change = (taubin.signed_volume() / volume - 1.0).abs();
    assert!(laplace_loss > 0.03, "Laplacian shrinkage {laplace_loss}");
    assert!(taubin_change < 0.01, "Taubin volume change {taubin_change}");
    assert!(taubin_change < 0.25 * laplace_loss);
    assert!((taubin_mean - mean).abs() < (laplace_mean - mean).abs());
}

#[test]
fn smoothing_rejects_out_of_range_parameters() {
    let (mut mesh, apex, _) = pyramid();
    for relaxation in [-0.1, 1.5, f64::NAN] {
        assert_eq!(
            mesh.smooth_laplacian(&laplacian(1, relaxation, BoundaryConstraint::Free)),
            Err(SmoothingError::InvalidRelaxation)
        );
    }
    let taubin = TaubinSmoothing::<f64>::default();
    for lambda in [0.0, 1.0, f64::INFINITY] {
        let params = TaubinSmoothing { lambda, ..taubin };
        assert_eq!(
            mesh.smooth_taubin(&params),
            Err(SmoothingError::InvalidLambda)
        );
    }
    for pass_band in [0.0, 1.0] {
        let params = TaubinSmoothing {
            pass_band,
            ..taubin
        };
        assert_eq!(
            mesh.smooth_taubin(&params),
            Err(SmoothingError::InvalidPassBand)
        );
    }
    for angle in [0.0, 4.0] {
        let params = TaubinSmoothing {
            feature_angle: Some(Angle::from_base(angle)),
            ..taubin
        };
        assert_eq!(
            mesh.smooth_taubin(&params),
            Err(SmoothingError::InvalidFeatureAngle)
        );
    }
    let params = TaubinSmoothing {
        edge_angle: Angle::from_base(-0.1),
        ..taubin
    };
    assert_eq!(
        mesh.smooth_taubin(&params),
        Err(SmoothingError::InvalidEdgeAngle)
    );
    assert_eq!(
        position(&mesh, apex),
        [0.0, 0.0, 1.0],
        "rejected calls do not move vertices"
    );
    // μ satisfies the Taubin condition μ < −λ < 0.
    assert!(taubin.mu() < -taubin.lambda);
}
