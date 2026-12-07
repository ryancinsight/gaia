//! Fixtures for unit-typed Cartesian sample geometry.

use aequitas::systems::si::{
    quantities::Length,
    units::{Centimeter, Meter, Millimeter},
};
use gaia_cartesian::{CartesianSampling, CartesianSamplingError};

#[test]
fn mixed_units_share_one_native_precision_lattice() {
    let sampling = CartesianSampling::<f32, Millimeter, 3>::try_new(
        [7, 3, 1],
        [
            Length::from_unit::<Meter>(0.002),
            Length::from_unit::<Millimeter>(4.0),
            Length::from_unit::<Centimeter>(0.05),
        ],
    )
    .expect("valid anisotropic sampling");
    assert_eq!(sampling.shape(), [7, 3, 1]);
    assert_eq!(sampling.sample_count(), 21);
    assert_eq!(
        sampling.spacing_in_unit().map(f32::to_bits),
        [2.0_f32, 4.0, 0.5].map(f32::to_bits),
    );
    let displacement = sampling.displacement_from_index([3.0, -2.0, 0.0]);
    assert_eq!(
        displacement.map(f32::to_bits),
        [6.0_f32, -8.0, 0.0].map(f32::to_bits),
    );
    assert_eq!(
        sampling
            .index_from_displacement_with_reciprocal(displacement)
            .map(f32::to_bits),
        [3.0_f32, -2.0, 0.0].map(f32::to_bits),
    );
}

#[test]
fn validation_reports_empty_axes_overflow_and_bad_spacing() {
    type Sampling = CartesianSampling<f64, Millimeter, 2>;

    let spacing = [Length::from_unit::<Millimeter>(1.0); 2];
    assert_eq!(
        Sampling::try_new([usize::MAX, 0], spacing),
        Err(CartesianSamplingError::EmptyAxis { axis: 1 })
    );
    assert_eq!(
        Sampling::try_new([usize::MAX, 2], spacing),
        Err(CartesianSamplingError::SampleCountOverflow)
    );
    for invalid in [f64::NAN, f64::INFINITY, -0.0, -1.0] {
        let error = Sampling::try_new(
            [2, 3],
            [spacing[0], Length::from_unit::<Millimeter>(invalid)],
        );
        assert!(matches!(
            error,
            Err(CartesianSamplingError::InvalidSpacing { axis: 1, .. })
        ));
    }
}

#[test]
fn inverse_keeps_the_callers_separately_rounded_reciprocal() {
    let sampling =
        CartesianSampling::<f64, Meter, 1>::try_new([15], [Length::from_unit::<Meter>(10.0)])
            .expect("finite positive sampling");
    assert_ne!(
        (3.0_f64 / 10.0).to_bits(),
        (3.0_f64 * 10.0_f64.recip()).to_bits()
    );
    assert_eq!(
        sampling.index_from_displacement_with_reciprocal([3.0])[0].to_bits(),
        (3.0_f64 * 10.0_f64.recip()).to_bits()
    );
}
