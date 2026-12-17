//! Translated-axis contract fixtures.

use gaia_cartesian::{sample_coordinate, sample_index, AxisSpacing, UniformAxis, WorldPosition};

fn at(value: f64) -> WorldPosition<f64> {
    WorldPosition::from_base(value)
}

fn step(value: f64) -> AxisSpacing<f64> {
    AxisSpacing::from_base(value)
}

#[test]
fn translated_faces_are_half_open_with_an_explicit_closed_option() {
    let axis = UniformAxis::new(4, at(-1.5), step(0.25)).expect("valid translated axis");
    assert_eq!(
        axis.bounds().map(WorldPosition::base).map(f64::to_bits),
        [-1.5_f64, -0.5].map(f64::to_bits)
    );
    assert_eq!(axis.locate(at(-1.5)), Some(0));
    assert_eq!(axis.locate(at((-1.25_f64).next_down())), Some(0));
    assert_eq!(axis.locate(at(-1.25)), Some(1));
    assert_eq!(axis.locate(at((-1.25_f64).next_up())), Some(1));
    assert_eq!(axis.locate(at((-0.5_f64).next_down())), Some(3));
    assert_eq!(axis.locate(at(-0.5)), None);
    assert_eq!(axis.locate_including_upper(at(-0.5)), Some(3));
    for exterior in [
        (-1.5_f64).next_down(),
        (-0.5_f64).next_up(),
        f64::NAN,
        f64::INFINITY,
    ] {
        assert!(!axis.contains(at(exterior)));
        assert_eq!(axis.locate(at(exterior)), None);
        assert_eq!(axis.locate_including_upper(at(exterior)), None);
    }
}

#[test]
fn rounded_interior_faces_agree_with_sampling() {
    let axis = UniformAxis::new(44, at(-0.3), step(0.1)).expect("valid translated axis");
    let face = 43.0_f64.mul_add(0.1, -0.3);
    assert_eq!(
        sample_coordinate(43.0, at(-0.3), step(0.1))
            .base()
            .to_bits(),
        face.to_bits()
    );
    assert_eq!(axis.locate(at(face.next_down())), Some(42));
    assert_eq!(axis.locate(at(face)), Some(43));
    assert_eq!(axis.locate(at(face.next_up())), Some(43));
    let singleton = UniformAxis::new(1, at(0.25), step(0.5)).expect("valid singleton");
    assert_eq!(singleton.locate(at(0.25)), Some(0));
    assert_eq!(singleton.locate(at(0.75)), None);
}

#[test]
fn coincident_faces_select_the_rightmost_cell() {
    let origin = 2.0_f64.powi(52);
    let axis = UniformAxis::new(32, at(origin), step(0.125)).expect("nonzero translated extent");
    assert_eq!(axis.locate(at(origin)), Some(4));
    assert_eq!(axis.locate(at(origin + 1.0)), Some(11));
    assert_eq!(axis.locate(at(origin + 2.0)), Some(20));
    assert_eq!(axis.locate(at(origin + 4.0)), None);
    assert_eq!(axis.locate_including_upper(at(origin + 4.0)), Some(31));
}

#[test]
fn overflowing_local_displacement_still_locates_by_finite_faces() {
    let axis =
        UniformAxis::new(4, at(-f64::MAX), step(f64::MAX / 2.0)).expect("finite world bounds");
    assert_eq!(axis.locate(at(f64::MAX / 4.0)), Some(2));
    assert_eq!(axis.locate(at(f64::MAX / 2.0)), Some(3));
    assert_eq!(axis.locate(at(f64::MAX)), None);
}

#[test]
fn rejects_invalid_or_unrepresentable_bounds() {
    for (count, spacing, origin) in [
        (0, 1.0, 0.0),
        (1, 0.0, 0.0),
        (1, -1.0, 0.0),
        (1, f64::INFINITY, 0.0),
        (1, 1.0, f64::NAN),
        (1, 0.125, 2.0_f64.powi(52)),
        (2, f64::MAX, 0.0),
    ] {
        assert_eq!(UniformAxis::new(count, at(origin), step(spacing)), None);
    }
}

#[test]
fn prepared_geometry_preserves_axis_order_and_face_policies() {
    use gaia_cartesian::{GridAxisError, UniformGrid};

    let grid = UniformGrid::try_new([4, 3], [-1.0, 2.0].map(at), [0.25, 0.5].map(step))
        .expect("valid grid");
    assert_eq!(grid.locate([-0.75, 3.0].map(at)), Some([1, 2]));
    assert_eq!(grid.locate([0.0, 3.5].map(at)), None);
    assert_eq!(
        grid.locate_including_upper([0.0, 3.5].map(at)),
        Some([3, 2])
    );
    assert!(grid.contains([-1.0, 2.0].map(at)));
    assert!(!grid.contains([-1.0, 3.5].map(at)));
    assert_eq!(
        UniformGrid::try_new([4, 3], [-1.0, f64::INFINITY].map(at), [0.25, 0.5].map(step)),
        Err(GridAxisError { axis: 1 })
    );
    assert_eq!(
        UniformGrid::<0>::try_new([], [], []),
        Err(GridAxisError { axis: 0 })
    );
}

#[test]
fn sample_index_is_the_origin_aware_inverse_of_sample_coordinate() {
    let origin = at(10.0);
    let spacing = step(2.0);
    let position = sample_coordinate(1.0, origin, spacing);
    assert_eq!(position.base().to_bits(), 12.0_f64.to_bits());
    assert_eq!(
        sample_index(position, origin, spacing).to_bits(),
        1.0_f64.to_bits()
    );
    // An origin-blind division is a different index.
    assert_ne!(
        (position.base() / spacing.base()).to_bits(),
        1.0_f64.to_bits()
    );
}

#[test]
fn typed_index_transform_matches_the_metre_kernel() {
    use gaia_cartesian::index_to_world;

    let index = [1.5, -2.0];
    let origin = [11.0, -7.0];
    let spacing = [4.0, 2.0];
    let direction = [[0.0, 0.5], [-1.0, 0.0]];
    let scaled = [index[0] * spacing[0], index[1] * spacing[1]];
    let expected = [
        origin[0] + direction[0][0] * scaled[0] + direction[0][1] * scaled[1],
        origin[1] + direction[1][0] * scaled[0] + direction[1][1] * scaled[1],
    ];
    let actual = index_to_world(index, origin.map(at), spacing.map(step), &direction)
        .map(WorldPosition::base);
    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
}

#[test]
fn position_and_spacing_have_the_scalar_layout() {
    use core::mem::{align_of, size_of};

    assert_eq!(size_of::<WorldPosition<f64>>(), size_of::<f64>());
    assert_eq!(align_of::<WorldPosition<f64>>(), align_of::<f64>());
    assert_eq!(size_of::<AxisSpacing<f32>>(), size_of::<f32>());
    assert_eq!(size_of::<[WorldPosition<f64>; 3]>(), size_of::<[f64; 3]>());
    assert_eq!(size_of::<[AxisSpacing<f64>; 3]>(), size_of::<[f64; 3]>());
}
