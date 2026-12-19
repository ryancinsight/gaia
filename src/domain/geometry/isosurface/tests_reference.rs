//! Table-consistency and ritk-filter equivalence tests for the sampled-grid
//! extractor.

use super::tables::{CORNERS, EDGES, TRI_TABLE};
use super::tests::{
    count, face_points, frame, narrow, signed_volume, topology, world, Matrix, IDENTITY, MIRROR,
    ROTATION,
};
use super::{marching_cubes, Interior, IsoSurfaceOptions, SampledField};

// ── Table consistency ─────────────────────────────────────────────────────────

/// Deterministic xorshift for reproducible random fields.
struct XorShift(u64);

impl XorShift {
    fn next_unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        f64::from(u32::try_from(self.0 >> 40).expect("24 bits")) / f64::from(1_u32 << 24)
    }
}

#[test]
fn random_fields_give_closed_oriented_surfaces() {
    // Random interiors with an exterior border: every one of the 256
    // configurations occurs, and the result must be closed and consistently
    // oriented for both polarities and for mirrored frames.
    let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
    let n = 9;
    let mut seen = [false; 256];
    for round in 0..40 {
        let mut values = vec![1.0_f64; n * n * n];
        for k in 1..n - 1 {
            for j in 1..n - 1 {
                for i in 1..n - 1 {
                    values[i + n * (j + n * k)] = rng.next_unit() * 2.0 - 1.0;
                }
            }
        }
        for k in 0..n - 1 {
            for j in 0..n - 1 {
                for i in 0..n - 1 {
                    let mut config = 0;
                    for (c, &(dx, dy, dz)) in CORNERS.iter().enumerate() {
                        if values[(i + dx) + n * ((j + dy) + n * (k + dz))] < 0.0 {
                            config |= 1 << c;
                        }
                    }
                    seen[config] = true;
                }
            }
        }
        let direction = if round % 2 == 0 { IDENTITY } else { MIRROR };
        let f = frame([n; 3], [0.0; 3], [1.0; 3], direction);
        let field = SampledField::x_fastest(&values, f).expect("layout");
        let options = IsoSurfaceOptions::new(0.0).with_interior(Interior::Below);
        let mesh = marching_cubes::<f64, f64>(&field, &options).expect("extract");
        let (closed, _) = topology(&mesh);
        assert!(closed, "round {round}: cracks or inconsistent orientation");
        let centre = world(&f, [n / 2; 3]);
        assert!(
            signed_volume(&mesh, centre) > 0.0,
            "round {round}: inward surface"
        );

        let flipped: Vec<f64> = values.iter().map(|v| -v).collect();
        let field = SampledField::x_fastest(&flipped, f).expect("layout");
        let mesh =
            marching_cubes::<f64, f64>(&field, &IsoSurfaceOptions::new(0.0)).expect("extract");
        assert!(topology(&mesh).0, "round {round}: Above polarity cracks");
    }
    assert!(seen.iter().all(|&s| s), "all 256 configurations exercised");
}

// ── Equivalence with the ritk-filter extractor it replaces ────────────────────

/// Port of ritk-filter `MarchingCubesFilter::extract` (before delegation):
/// bright-inside classification `v > iso`, physical-space interpolation from
/// the table's first edge corner, triangle soup reversed unless `det D < 0`.
fn ritk_reference(
    data: &[f32],
    [nz, ny, nx]: [usize; 3],
    iso: f32,
    geometry: (&[f64; 3], &[f64; 3], &Matrix),
    mirrored: bool,
) -> Vec<[[f64; 3]; 3]> {
    let (origin, spacing, direction) = geometry;
    let phys = |ix: usize, iy: usize, iz: usize| -> [f64; 3] {
        let scaled = [
            count(ix) * spacing[0],
            count(iy) * spacing[1],
            count(iz) * spacing[2],
        ];
        core::array::from_fn(|r| {
            origin[r]
                + direction[r][0] * scaled[0]
                + direction[r][1] * scaled[1]
                + direction[r][2] * scaled[2]
        })
    };
    let mut soup = Vec::new();
    for iz in 0..nz - 1 {
        for iy in 0..ny - 1 {
            for ix in 0..nx - 1 {
                let mut vals = [0.0_f32; 8];
                let mut cpos = [[0.0; 3]; 8];
                let mut config = 0;
                for (c, &(dx, dy, dz)) in CORNERS.iter().enumerate() {
                    vals[c] = data[(iz + dz) * ny * nx + (iy + dy) * nx + ix + dx];
                    cpos[c] = phys(ix + dx, iy + dy, iz + dz);
                    if vals[c] > iso {
                        config |= 1 << c;
                    }
                }
                let mut edge_points = [[0.0; 3]; 12];
                for (e, &[a, b]) in EDGES.iter().enumerate() {
                    let dv = f64::from(vals[b] - vals[a]);
                    let t = if dv.abs() < f64::EPSILON {
                        0.0
                    } else {
                        (f64::from(iso) - f64::from(vals[a])) / dv
                    };
                    edge_points[e] =
                        core::array::from_fn(|k| cpos[a][k] + (cpos[b][k] - cpos[a][k]) * t);
                }
                for tri in TRI_TABLE[config].chunks_exact(3) {
                    let (Ok(a), Ok(b), Ok(c)) = (
                        usize::try_from(tri[0]),
                        usize::try_from(tri[1]),
                        usize::try_from(tri[2]),
                    ) else {
                        break;
                    };
                    let (b, c) = if mirrored { (b, c) } else { (c, b) };
                    soup.push([edge_points[a], edge_points[b], edge_points[c]]);
                }
            }
        }
    }
    soup
}

#[test]
fn matches_the_retired_ritk_filter_output() {
    let shape_zyx = [6, 4, 5];
    let [nz, ny, nx] = shape_zyx;
    let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
    let data: Vec<f32> = (0..nx * ny * nz).map(|_| narrow(rng.next_unit())).collect();
    let iso = 0.43_f32;
    let origin = [10.0, -4.0, 7.5];
    let spacing = [0.8, 1.25, 2.0];
    for (direction, mirrored) in [(ROTATION, false), (MIRROR, true)] {
        let want = ritk_reference(
            &data,
            shape_zyx,
            iso,
            (&origin, &spacing, &direction),
            mirrored,
        );
        let f = frame([nx, ny, nz], origin, spacing, direction);
        let field = SampledField::x_fastest(&data, f).expect("layout");
        let mesh = marching_cubes::<f32, f64>(&field, &IsoSurfaceOptions::new(f64::from(iso)))
            .expect("extract");
        let got = face_points(&mesh);
        assert!(!want.is_empty());
        assert_eq!(got.len(), want.len(), "triangle count");
        let same = |p: &[f64; 3], q: &[f64; 3]| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-9);
        for w in &want {
            let found = got.iter().any(|g| {
                (0..3).any(|r| {
                    same(&g[r], &w[0])
                        && same(&g[(r + 1) % 3], &w[1])
                        && same(&g[(r + 2) % 3], &w[2])
                })
            });
            assert!(found, "ritk triangle {w:?} (with its winding) missing");
        }
        // ritk welded the soup within 1e-4 mm; the edge-keyed vertices are the
        // same set without a tolerance.
        let mut distinct: Vec<[f64; 3]> = Vec::new();
        for p in want.iter().flatten() {
            if !distinct.iter().any(|q| same(p, q)) {
                distinct.push(*p);
            }
        }
        assert_eq!(mesh.vertex_count(), distinct.len());
    }
}
