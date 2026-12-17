//! Owning Cartesian grid contracts.
#![allow(clippy::float_cmp)]

use core::mem::size_of;

use aequitas::systems::si::{
    quantities::Length,
    units::{Meter, Millimeter},
};
use gaia_cartesian::{
    AxisSpacing, CartesianSampling, CartesianSamplingError, Centered, Grid, GridError,
    WorldPosition,
};

#[test]
fn node_geometry_uses_typed_anisotropic_axes_and_fused_translation() {
    let grid = Grid::<f64, 3>::try_new(
        [4, 3, 1],
        [-0.3, 2.0, -4.0].map(WorldPosition::from_base),
        [
            Length::from_unit::<Millimeter>(100.0),
            Length::from_unit::<Meter>(2.0),
            Length::from_unit::<Meter>(0.5),
        ]
        .map(AxisSpacing::from_length),
    )
    .unwrap();

    assert_eq!(grid.sample_count(), 12);
    assert_eq!(grid.shape(), [4, 3, 1]);
    assert_eq!(grid.spacing().map(Length::into_base), [0.1, 2.0, 0.5]);
    let position = grid.sample_position([3, 2, 0]).unwrap();
    assert_eq!(
        position.map(Length::into_base),
        [3.0_f64.mul_add(0.1, -0.3), 6.0, -4.0]
    );
    let [i, j, k] = grid.index_from_position(position);
    assert!((i - 3.0).abs() <= 4.0 * f64::EPSILON);
    assert_eq!([j, k], [2.0, 0.0]);
    assert_eq!(grid.sample_position([0, 0, 1]), None);
}

#[test]
fn centered_geometry_preserves_parity_and_endpoint_ownership() {
    let shape = [4, 5, 1];
    let spacing = [0.25_f64, 0.1, 0.75].map(Length::from_base);
    let grid = Grid::<f64, 3, Centered>::try_centered(shape, spacing).unwrap();
    assert_eq!(grid.sample_count(), 20);
    assert_eq!(grid.origin().map(Length::into_base), [-0.375, -0.2, 0.0]);
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            let position = grid.sample_position([i, j, 0]).unwrap();
            assert_eq!(
                position.map(Length::into_base),
                [
                    (f64::from(u32::try_from(i).unwrap()) - 1.5) * 0.25,
                    (f64::from(u32::try_from(j).unwrap()) - 2.0) * 0.1,
                    0.0
                ],
            );
            assert_eq!(grid.nearest_within_endpoints(position), Some([i, j, 0]));
        }
    }
    let upper = 0.2_f64;
    assert_eq!(
        grid.nearest_within_endpoints([0.0, upper.next_up(), 0.0].map(Length::from_base)),
        None,
    );
    assert_eq!(
        grid.nearest_within_endpoints([0.0, (-upper).next_down(), 0.0].map(Length::from_base)),
        None,
    );
    assert_eq!(
        grid.nearest_within_endpoints([0.0, 0.0, f64::from_bits(1)].map(Length::from_base)),
        None,
    );
    assert_eq!(
        grid.position_from_index([1.5, 2.0, 0.0])
            .map(Length::into_base),
        [0.0; 3]
    );
}

#[test]
fn centered_geometry_runs_in_native_binary32_and_stores_no_origin_array() {
    let grid =
        Grid::<f32, 2, Centered>::try_centered([4, 3], [0.1_f32, 0.25].map(Length::from_base))
            .unwrap();
    let point = grid.position_from_index([2.75, 2.0]);
    assert_eq!(point.map(Length::into_base), [(2.75_f32 - 1.5) * 0.1, 0.25]);
    assert_eq!(grid.index_from_position(point), [2.75, 2.0]);
    assert_eq!(grid.nearest_within_endpoints(point), Some([3, 2]));
    assert_eq!(
        size_of::<Grid<f32, 2, Centered>>(),
        size_of::<CartesianSampling<f32, Meter, 2>>(),
    );
    assert_eq!(
        size_of::<Grid<f32, 2>>(),
        size_of::<Grid<f32, 2, Centered>>() + size_of::<[Length<f32>; 2]>(),
    );
}

#[test]
fn invalid_shape_spacing_and_extents_are_rejected_at_construction() {
    let one = Length::from_base(1.0_f64);
    assert_eq!(
        Grid::<f64, 2, Centered>::try_centered([usize::MAX, 2], [one; 2]),
        Err(GridError::Sampling(
            CartesianSamplingError::SampleCountOverflow
        )),
    );
    assert_eq!(
        Grid::<f64, 1, Centered>::try_centered([3], [Length::from_base(f64::MAX)]),
        Err(GridError::InvalidExtent { axis: 0 }),
    );
    assert_eq!(
        Grid::<f64, 1>::try_new(
            [1],
            [WorldPosition::from_base(f64::NAN)],
            [AxisSpacing::from_length(one)],
        ),
        Err(GridError::InvalidOrigin { axis: 0 }),
    );
    assert_eq!(
        Grid::<f64, 1>::try_new(
            [2],
            [WorldPosition::from_base(f64::MAX)],
            [AxisSpacing::from_length(one)],
        ),
        Err(GridError::InvalidExtent { axis: 0 }),
    );
    assert_eq!(
        Grid::<f64, 1>::try_new(
            [3],
            [WorldPosition::from_base(-f64::MAX)],
            [AxisSpacing::from_base(f64::MAX * 0.75)],
        ),
        Err(GridError::InvalidExtent { axis: 0 }),
    );
    assert_eq!(
        Grid::<f64, 1, Centered>::try_centered([2], [Length::from_base(f64::from_bits(1))]),
        Err(GridError::InvalidExtent { axis: 0 }),
    );
    assert_eq!(
        Grid::<f64, 1, Centered>::try_centered([2], [Length::from_base(0.0)]),
        Err(GridError::Sampling(
            CartesianSamplingError::InvalidSpacing {
                axis: 0,
                value: 0.0
            }
        )),
    );
}

#[test]
fn native_index_precision_is_enforced_without_allocating_samples() {
    let spacing = [Length::<f32>::from_base(1.0)];
    let last_exact = 1 << 24;
    let grid = Grid::<f32, 1, Centered>::try_centered([last_exact + 1], spacing).unwrap();
    let endpoint = grid.sample_position([last_exact]).unwrap();
    assert_eq!(grid.nearest_within_endpoints(endpoint), Some([last_exact]));

    assert!(matches!(
        Grid::<f32, 1, Centered>::try_centered([last_exact + 2], spacing),
        Err(GridError::InvalidExtent { axis: 0 })
    ));
    assert!(matches!(
        Grid::try_new(
            [last_exact + 3],
            [WorldPosition::from_base(0.0)],
            spacing.map(AxisSpacing::from_length),
        ),
        Err(GridError::InvalidExtent { axis: 0 })
    ));
}
