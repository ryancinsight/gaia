//! Regression fixtures for oriented Cartesian index and world coordinates.

use gaia_cartesian::{
    index_to_world, invert_direction, world_to_index, AxisSpacing, WorldPosition,
};

#[test]
fn reflected_shear_preserves_the_order_of_tensor_and_world_axes() {
    let direction = [[0.0, 0.5, -1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
    let inverse = invert_direction(direction, 1e-10).expect("reflected shear is invertible");
    let origin = [11.0, -7.0, 3.0].map(WorldPosition::from_base);
    let spacing = [4.0, 2.0, 8.0].map(AxisSpacing::from_base);

    // The tensor axes advance along -Z, shear XY, and advance along -X.
    let index = [1.5, -2.0, 0.25];
    let point = [7.0, -11.0, -3.0];
    assert_eq!(
        index_to_world(index, origin, spacing, &direction)
            .map(WorldPosition::base)
            .map(f64::to_bits),
        point.map(f64::to_bits)
    );
    assert_eq!(
        world_to_index(
            point.map(WorldPosition::from_base),
            origin,
            spacing,
            &inverse
        )
        .map(f64::to_bits),
        index.map(f64::to_bits)
    );
}

#[test]
fn rotated_voxel_centers_support_f32_and_f64() {
    let direction = [[0.6_f32, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]];
    let inverse = invert_direction(direction, 0.0).expect("rotation is invertible");
    let origin = [10.0, 20.0, 30.0].map(WorldPosition::from_base);
    let spacing = [2.0, 3.0, 4.0].map(AxisSpacing::from_base);
    let index = [2.5, 1.0, 0.75];
    let point = index_to_world(index, origin, spacing, &direction);
    let recovered = world_to_index(point, origin, spacing, &inverse);
    for (actual, expected) in point
        .into_iter()
        .map(WorldPosition::base)
        .zip([10.6, 25.8, 33.0])
    {
        assert!((actual - expected).abs() < 4.0 * f32::EPSILON * expected);
    }
    for (actual, expected) in recovered.into_iter().zip(index) {
        assert!((actual - expected).abs() < 16.0 * f32::EPSILON);
    }

    let direction = [[0.6_f64, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]];
    let inverse = invert_direction(direction, 0.0).expect("rotation is invertible");
    let origin = [10.0, 20.0, 30.0].map(WorldPosition::from_base);
    let spacing = [2.0, 3.0, 4.0].map(AxisSpacing::from_base);
    let index = [2.5, 1.0, 0.75];
    let point = index_to_world(index, origin, spacing, &direction);
    let recovered = world_to_index(point, origin, spacing, &inverse);
    for (actual, expected) in point
        .into_iter()
        .map(WorldPosition::base)
        .zip([10.6, 25.8, 33.0])
    {
        assert!((actual - expected).abs() < 4.0 * f64::EPSILON * expected);
    }
    for (actual, expected) in recovered.into_iter().zip(index) {
        assert!((actual - expected).abs() < 16.0 * f64::EPSILON);
    }
}

#[test]
fn inversion_respects_the_strict_pivot_threshold() {
    let threshold = 1e-10_f64;

    assert!(invert_direction([[threshold]], threshold).is_some());
    assert!(invert_direction([[threshold.next_down()]], threshold).is_none());
    assert!(invert_direction([[0.0_f64]], 0.0).is_none());
    assert!(invert_direction([[1.0_f64]], -1.0).is_none());
    assert!(invert_direction([[1.0_f64]], f64::NAN).is_none());
}

#[test]
fn inversion_rejects_singular_nonfinite_and_overflowing_directions() {
    assert!(invert_direction([[1.0, 2.0], [2.0, 4.0]], 0.0).is_none());
    assert!(invert_direction([[1.0, f64::INFINITY], [0.0, 1.0]], 0.0).is_none());
    assert!(invert_direction([[f64::MIN_POSITIVE / 8.0]], 0.0).is_none());
    assert!(invert_direction([[1.0, f64::MAX], [1.0, -f64::MAX]], 0.0).is_none());
}

#[test]
fn typed_linear_coefficients_preserve_axis_order_and_units() {
    use aequitas::systems::si::{
        quantities::Length,
        units::{Meter, Millimeter},
    };
    use gaia_cartesian::CartesianSampling;

    let sampling = CartesianSampling::<f64, Millimeter, 3>::try_new(
        [2, 3, 4],
        [0.004, 0.008, 0.002].map(Length::from_unit::<Meter>),
    )
    .unwrap();
    let direction = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
    let inverse = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];

    let forward = sampling.index_to_world_linear(&direction);
    let backward = sampling.world_to_index_linear(&inverse);
    assert_eq!(
        forward,
        [[0.0, -8.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, -2.0]]
    );
    assert_eq!(
        backward,
        [[0.0, 0.25, 0.0], [-0.125, 0.0, 0.0], [0.0, 0.0, -0.5]]
    );
}
