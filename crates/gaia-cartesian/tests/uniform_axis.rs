//! Translated-axis contract fixtures.

use gaia_cartesian::{sample_coordinate, UniformAxis};

#[test]
fn translated_faces_are_half_open_with_an_explicit_closed_option() {
    let axis = UniformAxis::new(4, 0.25, -1.5).expect("valid translated axis");
    assert_eq!(
        axis.bounds().map(f64::to_bits),
        [-1.5_f64, -0.5].map(f64::to_bits)
    );
    assert_eq!(axis.locate(-1.5), Some(0));
    assert_eq!(axis.locate((-1.25_f64).next_down()), Some(0));
    assert_eq!(axis.locate(-1.25), Some(1));
    assert_eq!(axis.locate((-1.25_f64).next_up()), Some(1));
    assert_eq!(axis.locate((-0.5_f64).next_down()), Some(3));
    assert_eq!(axis.locate(-0.5), None);
    assert_eq!(axis.locate_including_upper(-0.5), Some(3));
    for exterior in [
        (-1.5_f64).next_down(),
        (-0.5_f64).next_up(),
        f64::NAN,
        f64::INFINITY,
    ] {
        assert!(!axis.contains(exterior));
        assert_eq!(axis.locate(exterior), None);
        assert_eq!(axis.locate_including_upper(exterior), None);
    }
}

#[test]
fn rounded_interior_faces_agree_with_sampling() {
    let axis = UniformAxis::new(44, 0.1, -0.3).expect("valid translated axis");
    let face = 43.0_f64.mul_add(0.1, -0.3);
    assert_eq!(sample_coordinate(43.0, 0.1, -0.3).to_bits(), face.to_bits());
    assert_eq!(axis.locate(face.next_down()), Some(42));
    assert_eq!(axis.locate(face), Some(43));
    assert_eq!(axis.locate(face.next_up()), Some(43));
    let singleton = UniformAxis::new(1, 0.5, 0.25).expect("valid singleton");
    assert_eq!(singleton.locate(0.25), Some(0));
    assert_eq!(singleton.locate(0.75), None);
}

#[test]
fn coincident_faces_select_the_rightmost_cell() {
    let origin = 2.0_f64.powi(52);
    let axis = UniformAxis::new(32, 0.125, origin).expect("nonzero translated extent");
    assert_eq!(axis.locate(origin), Some(4));
    assert_eq!(axis.locate(origin + 1.0), Some(11));
    assert_eq!(axis.locate(origin + 2.0), Some(20));
    assert_eq!(axis.locate(origin + 4.0), None);
    assert_eq!(axis.locate_including_upper(origin + 4.0), Some(31));
}

#[test]
fn overflowing_local_displacement_still_locates_by_finite_faces() {
    let axis = UniformAxis::new(4, f64::MAX / 2.0, -f64::MAX).expect("finite world bounds");
    assert_eq!(axis.locate(f64::MAX / 4.0), Some(2));
    assert_eq!(axis.locate(f64::MAX / 2.0), Some(3));
    assert_eq!(axis.locate(f64::MAX), None);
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
        assert_eq!(UniformAxis::new(count, spacing, origin), None);
    }
}

#[test]
fn prepared_geometry_preserves_axis_order_and_face_policies() {
    use gaia_cartesian::{GridAxisError, UniformGrid};

    let grid = UniformGrid::try_new([4, 3], [0.25, 0.5], [-1.0, 2.0]).expect("valid grid");
    assert_eq!(grid.locate([-0.75, 3.0]), Some([1, 2]));
    assert_eq!(grid.locate([0.0, 3.5]), None);
    assert_eq!(grid.locate_including_upper([0.0, 3.5]), Some([3, 2]));
    assert!(grid.contains([-1.0, 2.0]));
    assert!(!grid.contains([-1.0, 3.5]));
    assert_eq!(
        UniformGrid::try_new([4, 3], [0.25, 0.5], [-1.0, f64::INFINITY]),
        Err(GridAxisError { axis: 1 })
    );
    assert_eq!(
        UniformGrid::<0>::try_new([], [], []),
        Err(GridAxisError { axis: 0 })
    );
}
