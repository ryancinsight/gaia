//! Continuation of the `tests.rs` tests, split to keep each file under the size budget.

use super::*;

/// An L-shaped prism with arms of length 4 and width 1. The mean corner
/// `(5/3, 5/3)` is outside, so faces may point to it and still point outward.
/// Two rectangles of area 4 and 3 with centres `(2, 1/2)` and `(1/2, 5/2)` give
/// `(19, 19)/14`.
#[test]
fn concave_cells_have_their_volume_centroid() {
    let outline = [
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 1.0],
        [1.0, 1.0],
        [1.0, 4.0],
        [0.0, 4.0],
    ];
    let corners: Vec<[f64; 3]> = [0.0, 2.0]
        .into_iter()
        .flat_map(|z| outline.map(|[x, y]| [x, y, z]))
        .collect();
    let mut triangles = Vec::new();
    for [a, b, c] in [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]] {
        triangles.extend([[a, c, b], [a + 6, b + 6, c + 6]]);
    }
    for low in 0..6 {
        let next = (low + 1) % 6;
        triangles.extend([[low, next, next + 6], [low, next + 6, low + 6]]);
    }
    assert_centroid(&corners, &triangles, [19.0 / 14.0, 19.0 / 14.0, 1.0]);
}

/// The L-shaped prism of [`concave_cells_have_their_volume_centroid`], a box
/// that fills its notch, and one that fills the upper half of an arm.
///
/// The centre of the L is at `(19, 19)/14` in the plane, inside the notch, and
/// that of the notch at `(5, 5)/2`: the line between them makes 45° with both
/// walls. Seen from its centre the walls face the L, not the notch.
#[test]
fn concave_cells_know_their_outside() {
    let plane = [
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 1.0],
        [1.0, 1.0],
        [1.0, 4.0],
        [0.0, 4.0],
        [4.0, 4.0],
        [0.0, 1.0],
    ];
    let corners: Vec<[f64; 3]> = [0.0, 2.0]
        .into_iter()
        .flat_map(|z| plane.map(|[x, y]| [x, y, z]))
        .collect();
    let bend = prism(
        &[0, 1, 2, 3, 4, 5],
        8,
        &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]],
    );
    let notch = prism(&[3, 2, 6, 4], 8, &[[0, 1, 2], [0, 2, 3]]);
    let arm = prism(&[7, 3, 4, 5], 8, &[[0, 1, 2], [0, 2, 3]]);
    for mask in [0, usize::MAX, 0x5555_5555_5555_5555, 0x0f3c_a596_1234_8765] {
        for cells in [[bend.clone(), notch.clone()], [notch.clone(), bend.clone()]] {
            let mesh = mesh_of(&corners, &cells, mask);
            let report = cell_quality_report(&mesh).expect("internal faces");
            assert_eq!(report.internal_face_count, 4);
            for angle in [report.non_orthogonality.min, report.non_orthogonality.max] {
                assert!((degrees(angle) - 45.0).abs() < 1e-12, "{angle:?}");
            }
            assert_eq!(report.high_non_orthogonality_count, 0);
            assert_eq!(report.folded_face_count, 0);
            for face in 0..mesh.face_count() {
                if mesh.cells().iter().all(|cell| cell.faces.contains(&face)) {
                    let angle = face_non_orthogonality_angle(FaceId::from_usize(face), 0, 1, &mesh);
                    let angle = degrees(angle.expect("both cells exist"));
                    assert!((angle - 45.0).abs() < 1e-12);
                }
            }
        }

        // This one shares the wall at x = 1 from the inside, and with the end
        // of the arm two triangles more. Their centres are on different sides
        // of the wall, but the cells are not.
        for cells in [[bend.clone(), arm.clone()], [arm.clone(), bend.clone()]] {
            let mesh = mesh_of(&corners, &cells, mask);
            let report = cell_quality_report(&mesh).expect("internal faces");
            assert_eq!(report.internal_face_count, 4);
            assert_eq!(report.folded_face_count, 4);
        }
    }
}

/// A comb with more corners than fit on the stack, and the box between two of
/// its teeth. The centre of the comb is in the spine, below the gap.
#[test]
fn large_cells_are_measured_like_small_ones() {
    // Teeth of width 1 and height 5 on a spine of height 1, one apart.
    let teeth = 12_usize;
    let coordinate = |i: usize| f64::from(u32::try_from(i).expect("a small number"));
    let width = coordinate(2 * teeth - 1);
    let mut plane = vec![[0.0, 0.0], [width, 0.0]];
    let mut fan = Vec::new();
    for tooth in (0..teeth).rev() {
        let left = coordinate(2 * tooth);
        plane.extend([
            [left + 1.0, 1.0],
            [left + 1.0, 5.0],
            [left, 5.0],
            [left, 1.0],
        ]);
        let last = plane.len();
        fan.extend([
            [last - 4, last - 3, last - 2],
            [last - 4, last - 2, last - 1],
        ]);
        // The spine below the tooth and the gap to its left.
        fan.push([0, last - 4, last - 1]);
        if tooth > 0 {
            fan.push([0, last - 1, last]);
        }
    }
    fan.push([0, 1, 2]);
    // The upper corners of the outer teeth continue the ends of the spine.
    let up = plane.len();
    let corners: Vec<[f64; 3]> = [0.0, 2.0]
        .into_iter()
        .flat_map(|z| plane.iter().map(move |&[x, y]| [x, y, z]))
        .collect();
    let comb = prism(&(0..up).collect::<Vec<_>>(), up, &fan);
    // Between the first two teeth from the right: corner 5 is at the foot of
    // the first, 6 at that of the second, and 7 and 4 are above them.
    let gap = prism(&[6, 5, 4, 7], up, &[[0, 1, 2], [0, 2, 3]]);

    let (spine, tooth) = (width, 4.0);
    let teeth_area = tooth * coordinate(teeth);
    let height = (spine * 0.5 + teeth_area * 3.0) / (spine + teeth_area);
    for mask in [0, 0x0f3c_a596_1234_8765] {
        for (cells, comb_at) in [
            ([comb.clone(), gap.clone()], 0),
            ([gap.clone(), comb.clone()], 1),
        ] {
            let mesh = mesh_of(&corners, &cells, mask);
            let centre = cell_centroid(comb_at, &mesh).expect("the cell exists");
            let expected = Point3::new(width / 2.0, height, 1.0);
            assert!((centre - expected).norm() < 1e-12, "{centre:?}");
            let report = cell_quality_report(&mesh).expect("internal faces");
            assert_eq!(report.internal_face_count, 6);
            assert_eq!(report.folded_face_count, 0);

            // Out of the comb: +y at the foot of the gap, and towards the gap
            // at the teeth, one of which lies on the way from the centre.
            let d = Point3::new(width - 1.5, 3.0, 1.0) - expected;
            let angle = |cosine: f64| (cosine / d.norm()).acos().to_degrees();
            let largest = angle(-d.x.abs()).max(angle(d.y));
            assert!((degrees(report.non_orthogonality.max) - largest).abs() < 1e-10);
            let least = angle(d.x.abs()).min(angle(d.y));
            assert!((degrees(report.non_orthogonality.min) - least).abs() < 1e-10);
        }
    }
}

/// A face that is not in the mesh leaves the surface open. It used to be looked
/// up only for cells that do not list their corners.
#[test]
fn faces_that_do_not_exist_leave_the_mean_corner() {
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    for (last, vertex_ids) in [(12, (0..8).collect()), (usize::MAX, Vec::new())] {
        for copies in [1, 8] {
            let mut mesh = cell_of(&corners, &HEXAHEDRON, 0);
            let faces = (0..11 * copies).map(|face| face % 11).chain([last]);
            mesh.add_cell(Cell {
                faces: faces.collect(),
                element_type: ElementType::Hexahedron,
                vertex_ids: Vec::clone(&vertex_ids),
            });
            let centre = cell_centroid(1, &mesh).expect("the cell exists");
            assert!((centre - Point3::new(0.5, 0.5, 0.5)).norm() < 1e-15);
            let report = cell_quality_report(&mesh).expect("internal faces");
            assert_eq!(report.internal_face_count, 11);
        }
    }
}

/// Without a closed surface or a volume the mean of the corners remains.
#[test]
fn cells_without_a_volume_fall_back_to_the_mean_corner() {
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [2.0, 2.0, 2.0],
        [0.0, 1.0, 1.0],
    ];
    assert_centroid(&corners, &HEXAHEDRON[..11], [0.625; 3]);
    let flat = corners.map(|[x, y, _]| [x, y, 0.1 * x + 0.3 * y]);
    assert_centroid(&flat, &HEXAHEDRON, [0.625, 0.625, 0.25]);
    assert_eq!(cell_centroid(1, &cell_of(&corners, &HEXAHEDRON, 0)), None);
}

/// The faces of this grid all wind inward.
#[test]
fn hexahedral_grids_have_centred_cells() {
    let mesh = StructuredHexGridBuilder::new(2, 1, 1).build();
    for (cell, x) in [(0, 0.25), (1, 0.75)] {
        let centroid = cell_centroid(cell, &mesh).expect("the cell exists");
        assert!((centroid - Point3::new(x, 0.5, 0.5)).norm() < 1e-15);
    }
}
