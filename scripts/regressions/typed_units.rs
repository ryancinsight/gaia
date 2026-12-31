use aequitas::systems::si::{
    quantities::Length,
    units::{Meter, Millimeter},
};
use gaia_cartesian::{CartesianSampling, CartesianSamplingError};

fn check_sampling() {
    let spacing = Length::from_unit::<Millimeter>(125.0);
    let grid = CartesianSampling::<f64, Meter, 1>::try_new([3], [spacing]).expect("a positive spacing is valid");
    assert_eq!(grid.spacing_in_unit()[0].to_bits(), 0.125_f64.to_bits());
    assert_eq!(
        grid.displacement_from_index([-0.5])[0].to_bits(),
        (-0.0625_f64).to_bits()
    );
    assert_eq!(
        grid.index_from_displacement_with_reciprocal([0.25])[0].to_bits(),
        2.0_f64.to_bits()
    );
    let scales = [
        1.0_f64.to_bits() - 1,
        1.0_f64.to_bits(),
        1.0_f64.to_bits() + 1,
    ];
    for v in scales.map(f64::from_bits) {
        let space = Length::from_unit::<Meter>(v);
        let g = CartesianSampling::<f64, Millimeter, 1>::try_new([1], [space]).expect("a positive spacing is valid");
        assert_eq!(g.spacing_in_unit()[0].to_bits(), (v / 0.001_f64).to_bits());
    }
    for v in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let value = Length::from_unit::<Millimeter>(v);
        let result = CartesianSampling::<f64, Meter, 1>::try_new([2], [value]);
        assert!(matches!(
            result,
            Err(CartesianSamplingError::InvalidSpacing { axis: 0, .. })
        ));
    }
}
use aequitas::systems::si::{quantities::Angle, units::Degree};
use gaia::{
    domain::geometry::{
        nurbs::TessellationOptions,
        primitives::{Cube, PrimitiveMesh},
    },
    LengthUnit,
};
fn main() {
    check_sampling();
    assert_eq!(
        TessellationOptions::<f32>::default()
            .angular_tolerance
            .into_base()
            .to_bits(),
        Angle::from_unit::<Degree>(5.0_f32).into_base().to_bits()
    );
    assert_eq!(
        TessellationOptions::<f64>::default()
            .angular_tolerance
            .into_base()
            .to_bits(),
        (5.0_f64 * (std::f64::consts::PI / 180.)).to_bits()
    );
    for side in [125., 250., 500.] {
        let mut cube = Cube::centred(side).build().expect("a positive side builds a cube");
        cube.convert_to_length_unit(LengthUnit::of::<Meter>());
        let a = side / 1000.;
        assert_eq!(cube.area().into_base().to_bits(), (6.0 * a * a).to_bits());
        assert_eq!(cube.volume().into_base().to_bits(), (a * a * a).to_bits());
    }
}
