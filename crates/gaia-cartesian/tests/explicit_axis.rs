//! Geometry and boundary regressions for borrowed explicit axes.

#![expect(
    clippy::float_cmp,
    reason = "Exact coordinates and face policy are the test contracts"
)]

use aequitas::systems::si::{
    quantities::Length,
    units::{Meter, Millimeter},
};
use gaia_cartesian::{ExplicitAxis, ExplicitAxisError};
use std::mem::size_of_val;

#[test]
fn stretched_mac_fixture_preserves_geometry() {
    let faces = [0.0_f64, 0.1, 0.3, 0.6, 1.0];
    let axis = ExplicitAxis::<_, Meter>::try_from_coordinates(&faces).unwrap();
    let expected = [0.1, 0.2, 0.3, 0.4];
    let centers = [0.05, 0.2, 0.45, 0.8];
    let spacings = [0.15, 0.25, 0.35];
    assert_eq!(size_of_val(&axis), size_of::<&[f64]>());
    assert_eq!(axis.cell_count(), 4);
    assert_eq!(axis.bounds(), [0.0, 1.0]);
    assert_eq!(axis.span(), 1.0);
    assert_eq!(axis.face(1), Some(0.1));
    assert_eq!(axis.face(4), Some(1.0));
    assert_eq!(axis.locate(0.125), Some(1));

    for (cell, (width, center)) in expected.into_iter().zip(centers).enumerate() {
        assert!((axis.cell_width(cell).unwrap() - width).abs() < 1e-15);
        assert!((axis.cell_center(cell).unwrap() - center).abs() < 1e-15);
    }
    for (cell, spacing) in spacings.into_iter().enumerate() {
        assert!((axis.center_spacing(cell).unwrap() - spacing).abs() < 1e-15);
    }
    assert_eq!(axis.center_spacing(3), None);
}

#[test]
fn coordinate_units_and_typed_faces_use_the_same_geometry() {
    let millimetres = [2.0_f32, 2.5, 4.0];
    let lengths = millimetres.map(Length::from_unit::<Millimeter>);
    let coordinates = lengths.map(Length::into_base);
    let native = ExplicitAxis::<_, Meter>::try_from_coordinates(&coordinates).unwrap();
    let typed = ExplicitAxis::try_from_lengths(&lengths).unwrap();
    let raw_mm = ExplicitAxis::<_, Millimeter>::try_from_coordinates(&millimetres).unwrap();
    assert_eq!(size_of_val(&typed), size_of::<&[Length<f32>]>());
    assert_eq!(native.bounds(), typed.bounds());
    assert_eq!(native.cell_width(1), typed.cell_width(1));
    assert_eq!(native.cell_center(0), typed.cell_center(0));
    assert_eq!(native.center_spacing(0), typed.center_spacing(0));
    assert_eq!(typed.locate(lengths[1].into_base()), Some(1));
    assert_eq!(raw_mm.locate(2.5), Some(1));
    assert_eq!(raw_mm.cell_center(0), Some(2.25));
    assert_eq!(raw_mm.span(), 2.0);
    assert!((Length::from_base(typed.span()).in_unit::<Millimeter>() - raw_mm.span()).abs() < 1e-6);
}

#[test]
fn explicit_lookup_matches_linear_oracle_around_every_face() {
    let faces = [-8.0_f64, -7.75, -1.25, 0.0, 0.2, 1.0, 3.0, 3.5];
    let axis = ExplicitAxis::<_, Meter>::try_from_coordinates(&faces).unwrap();
    for position in faces
        .into_iter()
        .flat_map(|face| [face.next_down(), face, face.next_up()])
    {
        let expected = faces
            .windows(2)
            .position(|pair| position >= pair[0] && position < pair[1]);
        assert_eq!(axis.locate(position), expected);
        assert_eq!(
            axis.locate_including_upper(position),
            expected.or((position == 3.5).then_some(6)),
        );
    }
    for position in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(axis.locate(position), None);
        assert_eq!(axis.locate_including_upper(position), None);
    }
}

#[test]
fn rejects_malformed_faces_and_overflowing_total_extent() {
    let invalid: &[(&[f64], ExplicitAxisError)] = &[
        (&[], ExplicitAxisError::TooFewFaces),
        (&[0.0], ExplicitAxisError::TooFewFaces),
        (
            &[f64::NAN, 0.0],
            ExplicitAxisError::NonFiniteFace { index: 0 },
        ),
        (
            &[0.0, f64::INFINITY],
            ExplicitAxisError::NonFiniteFace { index: 1 },
        ),
        (
            &[0.0, 0.5, 0.5],
            ExplicitAxisError::InvalidCellWidth { index: 1 },
        ),
        (
            &[0.0, 0.5, 0.25],
            ExplicitAxisError::InvalidCellWidth { index: 1 },
        ),
        (
            &[-f64::MAX, f64::MAX],
            ExplicitAxisError::InvalidCellWidth { index: 0 },
        ),
        (&[-f64::MAX, 0.0, f64::MAX], ExplicitAxisError::InvalidSpan),
    ];
    for &(faces, error) in invalid {
        assert_eq!(
            ExplicitAxis::<_, Meter>::try_from_coordinates(faces).unwrap_err(),
            error
        );
    }
    let invalid = [Length::from_base(1.0_f32), Length::from_base(f32::NAN)];
    assert_eq!(
        ExplicitAxis::try_from_lengths(&invalid).unwrap_err(),
        ExplicitAxisError::NonFiniteFace { index: 1 },
    );
}

#[test]
fn singleton_bounds_and_extreme_indices_are_explicit() {
    let axis = ExplicitAxis::<_, Meter>::try_from_coordinates(&[2.0_f32, 3.0]).unwrap();
    assert_eq!(axis.bounds(), [2.0, 3.0]);
    assert_eq!(axis.cell_width(0), Some(1.0));
    assert_eq!(axis.center_spacing(0), None);
    assert_eq!(axis.cell_center(1), None);
    assert_eq!(axis.locate(3.0), None);
    assert_eq!(axis.locate_including_upper(3.0), Some(0));
    assert_eq!(axis.face(usize::MAX), None);
    assert_eq!(axis.cell_width(usize::MAX), None);
    assert_eq!(axis.cell_center(usize::MAX), None);
    assert_eq!(axis.center_spacing(usize::MAX), None);
}

#[test]
fn finite_centers_survive_overflow_and_subnormal_faces() {
    let huge = [f64::MAX * 0.5, f64::MAX];
    let axis = ExplicitAxis::<_, Meter>::try_from_coordinates(&huge).unwrap();
    assert_eq!(axis.cell_center(0), Some(f64::MAX * 0.75));
    let negative = [-f32::MAX, -f32::MAX * 0.5];
    let axis = ExplicitAxis::<_, Meter>::try_from_coordinates(&negative).unwrap();
    assert_eq!(axis.cell_center(0), Some(-f32::MAX * 0.75));
    let minimum = f32::from_bits(1);
    let tiny = [0.0, minimum, 2.0 * minimum];
    let axis = ExplicitAxis::<_, Meter>::try_from_coordinates(&tiny).unwrap();
    assert_eq!(axis.cell_width(1), Some(minimum));
    assert_eq!(axis.center_spacing(0), Some(minimum));
    assert_eq!(axis.cell_center(1), Some(2.0 * minimum));
}
