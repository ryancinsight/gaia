//! Independent face and point-location fixtures.
use gaia_cartesian::{first_crossing, AxisSpacing, CartesianGrid, GridAxisError, WorldPosition};

fn at(value: f64) -> WorldPosition<f64> {
    WorldPosition::from_base(value)
}

fn step(value: f64) -> AxisSpacing<f64> {
    AxisSpacing::from_base(value)
}

#[test]
fn location_uses_half_open_rounded_faces() {
    let grid = CartesianGrid::try_new([44, 1, 1], [0.1, 2.0, 3.0].map(step)).expect("valid grid");
    let face = 43.0_f64 * 0.1;
    assert_eq!(
        grid.locate([face.next_down(), 0.0, -0.0].map(at)),
        Some([42, 0, 0])
    );
    assert_eq!(grid.locate([face, 0.0, 0.0].map(at)), Some([43, 0, 0]));
    assert_eq!(grid.locate([44.0 * 0.1, 0.0, 0.0].map(at)), None);
    assert_eq!(grid.locate([0.0, 2.0, 0.0].map(at)), None);
    assert_eq!(grid.locate([0.0, 0.0, f64::NAN].map(at)), None);
}

#[test]
fn invalid_axis_reports_first_failure() {
    assert!(matches!(
        CartesianGrid::try_new([2, 0, 2], [1.0, f64::NAN, f64::MAX].map(step)),
        Err(GridAxisError { axis: 1 })
    ));
    assert!(matches!(
        CartesianGrid::try_new([2; 3], [f64::MAX, 1.0, 1.0].map(step)),
        Err(GridAxisError { axis: 0 })
    ));
    #[cfg(target_pointer_width = "64")]
    assert!(matches!(
        CartesianGrid::try_new([1, 1, (1_usize << 52) + 1], [1.0; 3].map(step)),
        Err(GridAxisError { axis: 2 })
    ));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn largest_axis_count_locates_its_last_cell() {
    let cells = 1_usize << 52;
    let grid =
        CartesianGrid::try_new([1, 1, cells], [1.0; 3].map(step)).expect("2^52 cells are valid");
    // With unit spacing the upper bound is 2^52. Its predecessor, 2^52 - 1/2,
    // is the midpoint of the last cell.
    let upper = 4_503_599_627_370_496.0_f64;
    assert_eq!(
        grid.locate([0.0, 0.0, upper.next_down()].map(at)),
        Some([0, 0, cells - 1])
    );
    assert_eq!(grid.locate([0.0, 0.0, upper].map(at)), None);
}

#[test]
fn first_crossing_matches_planes_and_uses_axis_tie_order() {
    let grid = CartesianGrid::try_new([2; 3], [1.0; 3].map(step)).expect("valid grid");
    let hit = grid.crossing([0.5; 3].map(at), [1.0, 1.0, 1.0], [0; 3]);
    assert_eq!(hit.axis, 0);
    assert_eq!(hit.distance.into_base().to_bits(), 0.5_f64.to_bits());
    assert_eq!(hit.coordinate.base().to_bits(), 1.0_f64.to_bits());
    assert_eq!(grid.adjacent([0; 3], hit.axis, true), Some([1, 0, 0]));
    let hit = grid.crossing([1.0, 0.5, 0.5].map(at), [-1.0, 0.0, 0.0], [1, 0, 0]);
    assert_eq!(hit.axis, 0);
    assert_eq!(hit.distance.into_base().to_bits(), 0.0_f64.to_bits());
    assert_eq!(grid.adjacent([1, 0, 0], hit.axis, false), Some([0; 3]));
    assert_eq!(grid.adjacent([0; 3], hit.axis, false), None);
}

#[test]
fn shallow_finite_directions_reach_thin_faces() {
    let width = f64::from_bits(2);
    let spacing = [width, 1.0, 1.0];
    let grid = CartesianGrid::try_new([2; 3], spacing.map(step)).expect("valid thin grid");
    for positive in [false, true] {
        let pos = [f64::from_bits(1), 0.5, 0.5];
        let component = if positive { 1e-300 } else { -1e-300 };
        let dir = [component, 1.0, -0.0];
        let actual = grid.crossing(pos.map(at), dir, [0; 3]);
        let direct = first_crossing(pos.map(at), dir, [0; 3], spacing.map(step));
        let expected = f64::from_bits(1) / component.abs();
        let face = if positive { width } else { 0.0 };
        assert_eq!(actual.axis, 0);
        assert_eq!(actual.distance.into_base().to_bits(), expected.to_bits());
        assert_eq!(
            actual.distance.into_base().to_bits(),
            direct.distance.into_base().to_bits()
        );
        assert_eq!(actual.coordinate.base().to_bits(), face.to_bits());
    }
}

#[test]
fn overflowed_crossings_never_select_a_parallel_axis() {
    let grid = CartesianGrid::try_new([2; 3], [1.0; 3].map(step)).expect("valid grid");
    let tiny = f64::from_bits(1);
    // Each moving component travels half a cell; division overflows for tiny.
    // Among equal moving distances Y wins over Z, and finite always wins.
    for (dir, axis, face, distance) in [
        ([0.0, tiny, -0.0], 1, 1.0_f64, f64::INFINITY),
        ([-0.0, 0.0, -tiny], 2, 0.0, f64::INFINITY),
        ([-0.0, -tiny, tiny], 1, 0.0, f64::INFINITY),
        ([tiny, 1.0, -0.0], 1, 1.0, 0.5),
    ] {
        let pos = [0.5; 3].map(at);
        for hit in [
            grid.crossing(pos, dir, [0; 3]),
            first_crossing(pos, dir, [0; 3], [1.0; 3].map(step)),
        ] {
            assert_eq!(hit.axis, axis, "direction {dir:?}");
            assert_eq!(hit.coordinate.base().to_bits(), face.to_bits());
            assert_eq!(hit.distance.into_base().to_bits(), distance.to_bits());
        }
    }
}
