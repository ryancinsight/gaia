//! Centered grid query contracts.
#![allow(clippy::float_cmp)]

use aequitas::systems::si::{
    quantities::Length,
    units::{Meter, Millimeter},
};
use gaia_cartesian::{
    centered_sample_index, centered_sample_position, nearest_centered_sample_within_endpoints,
    nearest_sample_index, nearest_sample_index_clamped, AxisSpacing, ExplicitAxis, WorldPosition,
};

#[test]
fn centered_even_odd_and_singleton_axes_use_typed_spacing() {
    let mm = Length::from_unit::<Millimeter>;
    let spacing = AxisSpacing::from_length(mm(125.0));
    for (count, expected) in [(1, 0.0), (4, -0.1875), (5, -0.25)] {
        let lower = centered_sample_position(count, 0.0, spacing);
        assert_eq!(lower.base(), expected);
        assert_eq!(centered_sample_index(count, lower, spacing), 0.0);
    }
    assert_eq!(
        centered_sample_index(4, WorldPosition::from_length(mm(0.0)), spacing),
        1.5
    );
    assert_eq!(nearest_sample_index(4, 1.5), Some(2));
}

#[test]
fn outside_clamped_and_endpoint_policies_are_distinct() {
    let m = Length::from_base;
    assert_eq!(nearest_sample_index(4, -0.5), None);
    assert_eq!(nearest_sample_index(4, (-0.5_f64).next_up()), Some(0));
    assert_eq!(nearest_sample_index(4, 3.5), None);
    assert_eq!(nearest_sample_index(4, 3.5_f64.next_down()), Some(3));
    assert_eq!(nearest_sample_index(4, f64::NAN), None);
    assert_eq!(nearest_sample_index_clamped(4, f64::NAN), None);
    assert_eq!(nearest_sample_index_clamped(4, f64::INFINITY), Some(3));
    assert_eq!(nearest_sample_index_clamped(4, f64::NEG_INFINITY), Some(0));
    assert_eq!(nearest_sample_index_clamped(0, 0.0), None);
    assert_eq!(
        nearest_centered_sample_within_endpoints(
            3,
            WorldPosition::from_length(m(-1.0)),
            AxisSpacing::from_length(m(1.0)),
        ),
        Some(0)
    );
    assert_eq!(
        nearest_centered_sample_within_endpoints(
            3,
            WorldPosition::from_length(m(1.0)),
            AxisSpacing::from_length(m(1.0)),
        ),
        Some(2)
    );
    assert_eq!(
        nearest_centered_sample_within_endpoints(
            3,
            WorldPosition::from_length(m(-1.1)),
            AxisSpacing::from_length(m(1.0)),
        ),
        None
    );
    assert_eq!(
        nearest_centered_sample_within_endpoints(
            1,
            WorldPosition::from_length(m(0.0)),
            AxisSpacing::from_length(m(1.0)),
        ),
        Some(0)
    );
    assert_eq!(
        nearest_centered_sample_within_endpoints(
            1,
            WorldPosition::from_length(m(0.1)),
            AxisSpacing::from_length(m(1.0)),
        ),
        None
    );
}

#[test]
fn prevalidated_adjacent_widths_fall_back_to_the_rounded_span() {
    let faces = [0.0, 3.0 * 2.0_f64.powi(970), f64::MAX];
    assert_eq!(
        ExplicitAxis::<f64, Meter>::center_spacing_from_widths_at(&faces, 0)
            .unwrap()
            .to_bits(),
        (f64::MAX * 0.5).to_bits()
    );
}
