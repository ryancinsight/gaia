use super::{cast, Hit};
use crate::domain::geometry::predicates::{orient_3d, Orientation};

const FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

/// Where `point` is by the half-spaces of a positively oriented tetrahedron:
/// outside if it is in front of a face, else on it if it is in a face plane.
fn by_half_spaces(corners: &[[f64; 3]; 4], point: [f64; 3]) -> Orientation {
    let sides = FACES.map(|[a, b, c]| orient_3d(corners[a], corners[b], corners[c], point));
    if sides.contains(&Orientation::Positive) {
        Orientation::Negative
    } else if sides.contains(&Orientation::Degenerate) {
        Orientation::Degenerate
    } else {
        Orientation::Positive
    }
}

/// Casts at all faces, whose windings are flipped where `mask` has a bit.
fn by_crossings(corners: &[[f64; 3]; 4], point: [f64; 3], mask: usize) -> Orientation {
    let mut inside = false;
    for (index, [a, b, c]) in FACES.into_iter().enumerate() {
        let triangle = if mask >> index & 1 == 1 {
            [corners[a], corners[c], corners[b]]
        } else {
            [corners[a], corners[b], corners[c]]
        };
        match cast(&triangle, point) {
            Hit::Miss => {}
            Hit::Crosses => inside = !inside,
            Hit::Touches => return Orientation::Degenerate,
        }
    }
    if inside {
        Orientation::Positive
    } else {
        Orientation::Negative
    }
}

/// Every point of a grid against tetrahedra with corners on it. Rays run
/// through corners, along edges and within faces, the cases in which counting
/// crossings goes wrong without a consistent rule.
#[test]
fn crossings_agree_with_half_spaces_on_a_grid() {
    let grid = |index: usize| [index % 3, index / 3 % 3, index / 9].map(|x| [0.0, 1.0, 2.0][x]);
    let (mut inside, mut touching) = (0, 0);
    for first in 1..27 {
        for second in (first + 1)..27 {
            for third in (second + 1)..27 {
                let mut corners = [grid(0), grid(first), grid(second), grid(third)];
                match orient_3d(corners[0], corners[1], corners[2], corners[3]) {
                    Orientation::Degenerate => continue,
                    Orientation::Negative => corners.swap(1, 2),
                    Orientation::Positive => {}
                }
                for point in (0..125).map(|index| {
                    [index % 5, index / 5 % 5, index / 25].map(|x| [0.0, 0.5, 1.0, 1.5, 2.0][x])
                }) {
                    let expected = by_half_spaces(&corners, point);
                    let mask = (first + second + third) % 16;
                    assert_eq!(
                        by_crossings(&corners, point, mask),
                        expected,
                        "{point:?} in {corners:?}"
                    );
                    inside += usize::from(expected.is_positive());
                    touching += usize::from(expected.is_degenerate());
                }
            }
        }
    }
    assert!(inside > 1000 && touching > 10_000, "{inside} {touching}");
}

/// The side of a face is found for a point one unit in the last place away.
#[test]
fn a_point_next_to_a_face_is_on_its_side() {
    // The plane x = 1/4 + y/4 + 3z/4, which holds x = 1/2 at y = z = 1/4.
    let triangle = [[0.25, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 1.0]];
    let origin = |x: f64| [x, 0.25, 0.25];
    assert_eq!(cast(&triangle, origin(0.5_f64.next_down())), Hit::Crosses);
    assert_eq!(cast(&triangle, origin(0.5)), Hit::Touches);
    assert_eq!(cast(&triangle, origin(0.5_f64.next_up())), Hit::Miss);
    assert_eq!(cast(&triangle, origin(f64::NAN)), Hit::Miss);
}
