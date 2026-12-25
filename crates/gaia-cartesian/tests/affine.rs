//! Contract fixtures for grid frames with any invertible direction.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use gaia_cartesian::{
    AffineGridFrame, AffineGridFrameError, AxisSpacing, GridFrame, GridFrameError,
    OrthonormalGridFrame, WorldPosition,
};

type Matrix = [[f64; 3]; 3];

/// Rotation by the 3-4-5 angle about z, then about x.
const ROTATION: Matrix = [[0.6, -0.48, 0.64], [0.8, 0.36, -0.48], [0.0, 0.8, 0.6]];

fn positions(values: [f64; 3]) -> [WorldPosition<f64>; 3] {
    values.map(|x| WorldPosition::from_length(Length::from_unit::<Millimeter>(x)))
}

fn spacings(values: [f64; 3]) -> [AxisSpacing<f64>; 3] {
    values.map(|x| AxisSpacing::from_length(Length::from_unit::<Millimeter>(x)))
}

fn millimetres(position: WorldPosition<f64>) -> f64 {
    position.length().in_unit::<Millimeter>()
}

fn affine(direction: Matrix) -> Result<AffineGridFrame<f64, 3>, AffineGridFrameError> {
    AffineGridFrame::try_new(
        [5, 4, 3],
        positions([-120.0, 80.5, 1000.0]),
        spacings([0.5, 0.75, 3.0]),
        direction,
    )
}

fn assert_round_trip(frame: &AffineGridFrame<f64, 3>) {
    for index in [[0.0, 0.0, 0.0], [4.0, 3.0, 2.0], [1.25, -7.5, 40.0]] {
        let back = frame.index_from_position(frame.position_from_index(index));
        for (axis, (got, expected)) in back.iter().zip(index).enumerate() {
            assert!(
                (got - expected).abs() < 1e-9,
                "axis {axis}: {got} for {expected}"
            );
        }
    }
}

/// A DICOM decimal string or a `NIfTI` quaternion gives cosines that are orthonormal
/// to a few digits only.
#[test]
fn accepts_rounded_direction_cosines_that_the_orthonormal_frame_refuses() {
    let (sin, cos) = 0.3_f64.sin_cos();
    let round = |x: f64| (x * 1e6).round() / 1e6;
    let direction = [
        [round(cos), -round(sin), 0.0],
        [round(sin), round(cos), 0.0],
        [0.0, 0.0, 1.0],
    ];
    assert!(matches!(
        OrthonormalGridFrame::try_new(
            [5, 4, 3],
            positions([0.0; 3]),
            spacings([1.0; 3]),
            direction,
        ),
        Err(GridFrameError::NonOrthonormalDirection { .. })
    ));
    assert_round_trip(&affine(direction).expect("rounded cosines are invertible"));
}

/// A CT gantry tilt shears the slice axis against the rows.
#[test]
fn maps_a_sheared_slice_axis_both_ways() {
    let tilt = 20.0_f64.to_radians();
    let direction = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, tilt.sin()],
        [0.0, 0.0, tilt.cos()],
    ];
    let frame = affine(direction).expect("a shear is invertible");
    let world = frame.position_from_index([2.0, 0.0, 1.0]).map(millimetres);
    let expected = [-119.0, 80.5 + 3.0 * tilt.sin(), 1000.0 + 3.0 * tilt.cos()];
    for (got, expected) in world.iter().zip(expected) {
        assert!((got - expected).abs() < 1e-9, "{got} for {expected}");
    }
    assert_round_trip(&frame);
}

#[test]
fn refuses_directions_without_a_usable_inverse_at_any_scale() {
    let parallel = [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let nearly_parallel = [[1.0, 1.0, 0.0], [0.0, 1e-17, 0.0], [0.0, 0.0, 1.0]];
    let thin = [[1.0, 1.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1.0]];
    for scale in [1e-3, 1.0, 1e3] {
        let scaled = |matrix: Matrix| matrix.map(|row| row.map(|entry| entry * scale));
        for matrix in [parallel, nearly_parallel] {
            assert_eq!(
                affine(scaled(matrix)),
                Err(AffineGridFrameError::SingularDirection)
            );
        }
        assert!(
            affine(scaled(thin)).is_ok(),
            "ill-conditioned but invertible"
        );
    }
}

#[test]
fn reports_the_same_geometry_errors_as_the_orthonormal_frame() {
    assert_eq!(
        AffineGridFrame::try_new([5, 0, 3], positions([0.0; 3]), spacings([1.0; 3]), ROTATION,),
        Err(AffineGridFrameError::Frame(GridFrameError::ZeroExtent {
            axis: 1
        }))
    );
    assert_eq!(
        AffineGridFrame::try_new(
            [5, 4, 3],
            positions([0.0; 3]),
            spacings([1.0, 1.0, -1.0]),
            ROTATION,
        ),
        Err(AffineGridFrameError::Frame(
            GridFrameError::InvalidSpacing { axis: 2 }
        ))
    );
}

/// The displacement must not pass through world positions, where an origin of
/// 10⁹ mm leaves only about 10⁻⁷ mm.
#[test]
fn displacement_keeps_its_digits_far_from_the_origin() {
    let frame = AffineGridFrame::try_new(
        [5, 4, 3],
        positions([1e9; 3]),
        spacings([0.1, 0.2, 0.3]),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .expect("identity direction");
    let offset = frame.displacement_from_offset([1.0, -1.0, 2.0]);
    for (got, expected) in offset.iter().zip([0.1, -0.2, 0.6]) {
        let got = got.in_unit::<Millimeter>();
        assert!((got - expected).abs() < 1e-15, "{got} for {expected}");
    }
}

#[test]
fn an_orthonormal_frame_converts_with_its_transpose_as_inverse() {
    let exact = OrthonormalGridFrame::try_new(
        [5, 4, 3],
        positions([-120.0, 80.5, 1000.0]),
        spacings([0.5, 0.75, 3.0]),
        ROTATION,
    )
    .expect("exact rotation");
    let frame = AffineGridFrame::from(exact);
    assert_eq!(GridFrame::shape(&frame), GridFrame::shape(&exact));
    assert_eq!(GridFrame::origin(&frame), GridFrame::origin(&exact));
    assert_eq!(GridFrame::spacing(&frame), GridFrame::spacing(&exact));
    assert_eq!(GridFrame::direction(&frame), GridFrame::direction(&exact));
    assert_eq!(GridFrame::value_count(&frame), 60);
    for (row, entries) in frame.inverse_direction().iter().enumerate() {
        for (column, &entry) in entries.iter().enumerate() {
            assert_eq!(entry.to_bits(), ROTATION[column][row].to_bits());
        }
    }
    assert_round_trip(&frame);
}
