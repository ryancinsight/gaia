use super::{crosses, distance};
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

fn meets(triangle: [[f64; 3]; 3], origin: [f64; 3]) -> bool {
    let spans = [0, 1, 2].map(|axis| {
        let along = triangle.map(|corner| corner[axis]);
        (
            along.into_iter().fold(f64::INFINITY, f64::min),
            along.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    });
    crosses(&triangle, &spans, origin)
}

/// Whether a ray from `point` crosses an odd number of faces, whose windings
/// are flipped where `mask` has a bit, and the distance to the nearest one.
fn by_crossings(corners: &[[f64; 3]; 4], point: [f64; 3], mask: usize) -> (bool, f64) {
    let mut inside = false;
    let mut clearance = f64::INFINITY;
    for (index, [a, b, c]) in FACES.into_iter().enumerate() {
        let triangle = if mask >> index & 1 == 1 {
            [corners[a], corners[c], corners[b]]
        } else {
            [corners[a], corners[b], corners[c]]
        };
        inside ^= meets(triangle, point);
        clearance = clearance.min(distance(&triangle, point));
    }
    (inside, clearance)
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
                    let (odd, clearance) = by_crossings(&corners, point, mask);
                    // The nearest that a point off a face plane gets to it is
                    // 1/2 over the longest normal, (4, 4, 4).
                    let on_surface = clearance < 1e-12;
                    assert_eq!(
                        on_surface,
                        expected.is_degenerate(),
                        "{point:?} in {corners:?}"
                    );
                    if !on_surface {
                        assert!(clearance > 0.07);
                        assert_eq!(odd, expected.is_positive(), "{point:?} in {corners:?}");
                    }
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
    assert!(meets(triangle, origin(0.5_f64.next_down())));
    assert!(!meets(triangle, origin(0.5_f64.next_up())));
    assert!(!meets(triangle, origin(f64::NAN)));
}

/// Nearest points inside the face, on an edge, at a corner, and for triangles
/// that are a segment or a point.
#[test]
fn distances_match_closed_forms() {
    let triangle = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0]];
    let segment = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
    for (triangle, point, expected) in [
        (triangle, [1.0, 1.0, -2.0], 2.0),
        (triangle, [1.0, 1.0, 0.0], 0.0),
        (triangle, [2.0, -3.0, 4.0], 5.0),
        // The line 3x + 4y = 12 is (12 + 16 − 12)/5 away from (4, 4).
        (triangle, [4.0, 4.0, 0.0], 3.2),
        (triangle, [-2.0, -1.0, 2.0], 3.0),
        (segment, [2.0, 3.0, 4.0], 5.0),
        (segment, [6.0, 2.0, 1.0], 3.0),
        ([[1.0, 1.0, 1.0]; 3], [3.0, 2.0, 3.0], 3.0),
    ] {
        for order in [[0, 1, 2], [1, 2, 0], [0, 2, 1]] {
            let found = distance(&order.map(|corner| triangle[corner]), point);
            assert!((found - expected).abs() < 1e-15, "{found} for {point:?}");
        }
    }
}
