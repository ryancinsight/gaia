//! Deferred spatial hashing welds exactly like eager hashing.

use leto::geometry::{Point3, Vector3};

use super::VertexPool;
use crate::domain::core::index::VertexId;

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

#[test]
fn grid_allocates_weld_buckets_only_on_first_lookup() {
    use crate::domain::grid::{StructuredGridBuilder, TetDecomposition};
    use tracing::info_span;
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    for split in [
        TetDecomposition::FiveTetAlternating,
        TetDecomposition::SixTetBodyDiagonal,
    ] {
        let grid = info_span!("arrange", ?split)
            .in_scope(|| StructuredGridBuilder::new(2, 1, 2).with_decomposition(split));
        let mut pool = info_span!("act", ?split).in_scope(|| grid.build().unwrap().vertices);
        info_span!("assert", ?split).in_scope(|| {
            assert_eq!(pool.len(), 18);
            assert_eq!(pool.spatial_hash.capacity(), 0);
            assert_eq!(pool.hashed, 0);
        });
        let id = info_span!("act", "operation" = "weld")
            .in_scope(|| pool.insert_or_weld(p(1.0, 1.0, 1.0), Vector3::zeros()));
        let _span = info_span!("assert", ?split).entered();
        assert_eq!(id, VertexId::from_usize(17));
        assert_eq!(pool.len(), 18);
        assert_eq!(pool.hashed, 18);
        assert_eq!(pool.spatial_hash.len(), 18);
    }
}
