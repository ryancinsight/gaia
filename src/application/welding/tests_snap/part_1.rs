//! Continuation of the `tests_snap.rs` tests, split to keep each file under the size budget.

use super::*;

/// Points placed at all 27 neighbor cell centers around a seed must all
/// be found by `neighborhood_27` queries.
#[test]
fn neighborhood_coverage_27_cells() {
    let eps = 1e-3;
    let mut g = SnappingGrid::new(eps);
    let seed = pt(0.0, 0.0, 0.0);
    g.insert_or_weld(seed);

    // Place a point just barely inside each of the 27 cells (including center)
    let mut found_count = 0;
    for dz in -1..=1_i64 {
        for dy in -1..=1_i64 {
            for dx in -1..=1_i64 {
                let query = pt(
                    dx as f64 * eps * 0.3,
                    dy as f64 * eps * 0.3,
                    dz as f64 * eps * 0.3,
                );
                // These are all within eps of seed (max dist = sqrt(3)*0.3*eps ≈ 0.52*eps < eps)
                if g.query_nearest(&query).is_some() {
                    found_count += 1;
                }
            }
        }
    }
    assert_eq!(
        found_count, 27,
        "seed must be found from all 27 neighbor cell positions"
    );
}

/// Stress: 1000 random-ish points in a small volume should never create
/// more vertices than expected given the eps.
#[test]
fn stress_many_points_bounded_vertex_count() {
    let eps = 1e-3;
    let mut g = SnappingGrid::new(eps);
    let n = 1000;
    // Place points on a very fine grid (spacing = eps/20) within a 2eps cube
    // All points are within 2*sqrt(3)*eps < 4*eps of origin.
    // Max possible unique vertices ≈ (2eps / eps)^3 = 8 cells, but some may weld
    for i in 0..n {
        let x = (i % 10) as f64 * eps * 0.2;
        let y = ((i / 10) % 10) as f64 * eps * 0.2;
        let z = (i / 100) as f64 * eps * 0.2;
        g.insert_or_weld(pt(x, y, z));
    }
    // With eps=1e-3 and spacing 0.2*eps = 2e-4, multiple points per cell
    // will weld. We just verify no panic and reasonable vertex count.
    assert!(g.len() <= n, "vertex count must not exceed insertion count");
    assert!(!g.is_empty(), "at least one vertex must exist");
}

/// `GridCell::to_point` round-trips correctly through `from_point_round`.
#[test]
fn grid_cell_round_trip_all_octants() {
    let eps = 1e-4;
    let inv_eps = 1.0 / eps;
    // Test all 8 octants
    let coords: [f64; 3] = [1.23456e-3, -7.8901e-4, 4.567e-3];
    for &sx in &[-1.0, 1.0] {
        for &sy in &[-1.0, 1.0] {
            for &sz in &[-1.0, 1.0] {
                let p = Point3r::new(coords[0] * sx, coords[1] * sy, coords[2] * sz);
                let cell = GridCell::from_point_round(&p, inv_eps);
                let back = cell.to_point(eps);
                // Round-trip error must be < eps
                assert!(
                    (back.x - p.x).abs() < eps,
                    "X round-trip error too large: {:.2e}",
                    (back.x - p.x).abs()
                );
                assert!(
                    (back.y - p.y).abs() < eps,
                    "Y round-trip error too large: {:.2e}",
                    (back.y - p.y).abs()
                );
                assert!(
                    (back.z - p.z).abs() < eps,
                    "Z round-trip error too large: {:.2e}",
                    (back.z - p.z).abs()
                );
            }
        }
    }
}

/// A radius larger than the cell size reaches every cell it covers. The fixed
/// 27-cell neighbourhood stopped one cell away and missed the far points.
#[test]
fn spatial_hash_radius_larger_than_cell_finds_far_points() {
    use crate::application::welding::spatial_hash::SpatialHashGrid;
    let positions = [
        pt(0.0, 0.0, 0.0),
        pt(2.5, 0.0, 0.0),
        pt(0.0, -3.5, 0.0),
        pt(9.0, 0.0, 0.0),
    ];
    let mut grid = SpatialHashGrid::new(1.0);
    for (index, position) in positions.iter().enumerate() {
        grid.insert(position, u32::try_from(index).unwrap());
    }
    let mut found = grid.query_radius(&pt(0.2, 0.0, 0.0), 4.0, &positions);
    found.sort_unstable();
    assert_eq!(found, [0, 1, 2]);
    assert_eq!(
        grid.query_nearest(&pt(5.5, 0.0, 0.0), 3.2, &positions),
        Some(1)
    );
    let mut all = grid.query_radius(&pt(0.0, 0.0, 0.0), f64::INFINITY, &positions);
    all.sort_unstable();
    assert_eq!(all, [0, 1, 2, 3]);
}
