//! Contract fixtures for shared rank, grid-frame and native sample operations.

use aequitas::systems::si::{
    quantities::Length,
    units::{Meter, Millimeter},
};
use gaia_cartesian::{
    uniform_displacement, uniform_interval_spacing, uniform_position, AxisSpacing, ExplicitAxis,
    GridFrameError, OrthonormalGridFrame, WorldPosition,
};

#[test]
fn preserves_reflection_units_and_axis_order() {
    let mm = Length::from_unit::<Millimeter>;
    let m = Length::from_unit::<Meter>;
    let frame = OrthonormalGridFrame::try_new(
        [2, 3],
        [m(-1.0), mm(250.0)].map(WorldPosition::from_length),
        [mm(200.0_f64), m(0.5)].map(AxisSpacing::from_length),
        [[0.0, 1.0], [1.0, 0.0]],
    )
    .expect("axis permutation is orthonormal");
    assert_eq!(frame.shape(), &[2, 3]);
    assert_eq!(frame.value_count(), 6);
    assert_eq!(frame.spacing(), &[m(0.2), m(0.5)]);
    assert_eq!(frame.origin(), &[m(-1.0), m(0.25)]);
}

#[test]
fn rejects_overflow_and_reports_the_first_bad_matrix_entry() {
    let m = Length::from_unit::<Meter>;
    let spacing = [m(1.0_f32); 2];
    let origin = [m(0.0); 2];
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    assert_eq!(
        OrthonormalGridFrame::try_new(
            [usize::MAX, 2],
            origin.map(WorldPosition::from_length),
            spacing.map(AxisSpacing::from_length),
            identity,
        ),
        Err(GridFrameError::ShapeOverflow)
    );
    assert_eq!(
        OrthonormalGridFrame::try_new(
            [2, 3],
            origin.map(WorldPosition::from_length),
            spacing.map(AxisSpacing::from_length),
            [[1.0, 0.0], [0.0, f32::NAN]],
        ),
        Err(GridFrameError::NonFiniteDirection { row: 1, column: 1 })
    );
    assert_eq!(
        OrthonormalGridFrame::try_new(
            [2, 3],
            origin.map(WorldPosition::from_length),
            spacing.map(AxisSpacing::from_length),
            [[1.0, 0.0], [0.0, 2.0]],
        ),
        Err(GridFrameError::NonOrthonormalDirection { row: 1, column: 1 })
    );
}

#[test]
fn native_coordinates_and_explicit_windows_preserve_rounding() {
    let m = Length::from_unit::<Meter>;
    let spacing = uniform_interval_spacing(m(3.0_f32), 4.0);
    let index = 8_388_609.0_f32 + 0.5;
    assert_eq!(uniform_displacement(index, spacing), m(6_291_457.5));
    assert_eq!(
        uniform_position(
            WorldPosition::from_length(m(2.0)),
            AxisSpacing::from_length(spacing),
            0.5,
        )
        .length(),
        m(2.375)
    );

    let faces = [0.0_f32, 0.1, 0.3, 0.6, 1.0];
    let axis = ExplicitAxis::<_, Meter>::try_from_coordinates(&faces).expect("positive widths");
    assert_eq!(
        ExplicitAxis::<_, Meter>::cell_center_at(&faces, 1).map(f32::to_bits),
        axis.cell_center(1).map(f32::to_bits)
    );
    assert_eq!(
        ExplicitAxis::<_, Meter>::cell_width_at(&faces, 1).map(f32::to_bits),
        axis.cell_width(1).map(f32::to_bits)
    );
    let expected = ((faces[1] - faces[0]) + (faces[2] - faces[1])) * 0.5;
    assert_eq!(
        ExplicitAxis::<_, Meter>::center_spacing_from_widths_at(&faces, 0).map(f32::to_bits),
        Some(expected.to_bits())
    );
    assert_eq!(
        ExplicitAxis::<_, Meter>::center_spacing_from_widths_at(&faces, 3),
        None
    );
}
