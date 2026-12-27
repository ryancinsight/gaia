//! Deferred spatial hashing welds exactly like eager hashing.

use aequitas::systems::si::units::Inch;
use leto::geometry::metric::PointMetric;
use leto::geometry::{Point3, Vector3};

use super::VertexPool;
use crate::domain::core::index::VertexId;
use crate::domain::core::length_unit::{LengthUnit, MeshLength};

fn p(x: f64, y: f64, z: f64) -> Point3<f64> {
    Point3::new(x, y, z)
}

/// Points spread over a few cells, two sharing a cell, and weld probes that
/// hit each case: same cell, neighbouring cell within tolerance, and none.
const POINTS: [[f64; 3]; 5] = [
    [0.0, 0.0, 0.0],
    [0.000_02, 0.0, 0.0],
    [1.0, 1.0, 1.0],
    [1.000_15, 1.0, 1.0],
    [5.0, 0.0, 0.0],
];
const PROBES: [[f64; 3]; 4] = [
    [0.000_01, 0.0, 0.0],
    [1.000_08, 1.0, 1.0],
    [5.000_05, 0.0, 0.0],
    [9.0, 9.0, 9.0],
];

fn welds(mut pool: VertexPool<f64>, deferred: &[bool]) -> Vec<VertexId> {
    for (&[x, y, z], &defer) in POINTS.iter().zip(deferred) {
        if defer {
            pool.insert_unique_deferred(p(x, y, z), Vector3::zeros());
        } else {
            pool.insert_unique(p(x, y, z), Vector3::zeros());
        }
    }
    let ids = PROBES
        .iter()
        .map(|&[x, y, z]| pool.insert_or_weld(p(x, y, z), Vector3::zeros()))
        .collect();
    assert_eq!(pool.len(), POINTS.len() + 1, "only the far probe is new");
    ids
}

#[test]
fn deferred_appends_weld_like_eager_ones_in_both_modes() {
    let pools = || {
        [
            VertexPool::<f64>::default_millifluidic(),
            VertexPool::<f64>::for_csg(),
        ]
    };
    let eager = [false; 5];
    for (snap, (a, b)) in pools().into_iter().zip(pools()).enumerate() {
        let want = welds(a, &eager);
        // All deferred, and deferred then eager (which queues behind).
        for pattern in [[true; 5], [true, false, true, false, false]] {
            let got = welds(b.clone(), &pattern);
            assert_eq!(got, want, "mode {snap}, pattern {pattern:?}");
        }
    }
}

#[test]
fn a_deferred_vertex_is_hashed_where_it_is_when_the_weld_comes() {
    let mut pool = VertexPool::<f64>::for_csg();
    let id = pool.insert_unique_deferred(p(0.0, 0.0, 0.0), Vector3::zeros());
    pool.set_position(id, p(3.0, 0.0, 0.0));
    assert_eq!(pool.insert_or_weld(p(3.0, 0.0, 0.0), Vector3::zeros()), id);
    // After an invalidation every vertex is hashed afresh.
    pool.set_position(id, p(7.0, 0.0, 0.0));
    pool.invalidate_spatial_hash();
    assert_eq!(pool.insert_or_weld(p(7.0, 0.0, 0.0), Vector3::zeros()), id);
    assert_eq!(pool.len(), 1);
}

/// The dimension is a type and nothing else: whichever way a position is read, it
/// has the bits that were put in, and a pool in another unit has other numbers for
/// the same length. 3-4-5 and the inch of 25.4 mm are exact.
#[test]
fn a_position_with_a_dimension_has_the_stored_bits() {
    let mut pool = VertexPool::default_millifluidic();
    let stored = [
        p(-0.0, 0.1, 1e-300),
        p(3.0 * 25.4, 0.0, 0.0),
        p(0.0, 4.0 * 25.4, 0.0),
    ];
    let ids = stored.map(|point| pool.insert_unique(point, Vector3::zeros()));
    let bits = |coordinates: &[f64; 3]| coordinates.map(f64::to_bits);
    for (((id, point), typed), raw) in ids
        .into_iter()
        .zip(stored)
        .zip(pool.mesh_positions())
        .zip(pool.positions())
    {
        assert_eq!(
            bits(pool.mesh_position(id).as_array()),
            bits(point.as_array())
        );
        assert_eq!(bits(typed.as_array()), bits(point.as_array()));
        assert_eq!(bits(raw.as_array()), bits(point.as_array()));
        assert_eq!(bits(pool.position(id).as_array()), bits(point.as_array()));
    }

    let edge = |pool: &VertexPool| {
        let edge: MeshLength = pool
            .mesh_position(ids[1])
            .distance(pool.mesh_position(ids[2]));
        edge
    };
    let millimetres = edge(&pool);
    pool.convert_to_length_unit(LengthUnit::of::<Inch>());
    let inches = edge(&pool);
    assert!((millimetres.into_base() - 127.0).abs() < 1e-12);
    assert!((inches.into_base() - 5.0).abs() < 1e-14);
    let metres = pool.length_unit().to_si(inches).into_base();
    assert!((metres - 0.127).abs() < 1e-15);
}
