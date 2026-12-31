//! Reference values are closed forms, or come from a separate implementation of
//! the definitions in `NumPy` with cell centres from the pyramids over the faces
//! about the mean face centre:
//!
//! ```python
//! def ortho(co, cn, S):
//!     d = cn - co
//!     return np.degrees(np.arccos(d @ S / (norm(d) * norm(S))))
//! def skew(co, cn, S, pts):
//!     fc = pts.mean(0); C = fc - co; d = cn - co
//!     sv = C - (S @ C) / (S @ d) * d; sh = sv / norm(sv)
//!     return norm(sv) / max([0.2 * norm(d)] + [abs(sh @ (p - fc)) for p in pts])
//! ```

use super::*;
use crate::domain::core::index::VertexId;
use crate::domain::grid::{StructuredGridBuilder, StructuredHexGridBuilder, TetDecomposition};
use crate::domain::mesh::TetrahedralMeshBuilder;
use crate::domain::topology::Cell;
use crate::domain::topology::ElementType;

fn degrees(angle: Angle<f64>) -> f64 {
    angle.in_unit::<Degree>()
}

/// Two tetrahedra on the face `(0,0,0), (1,0,0), (0,1,0)` with the given
/// opposite corners. The first one is the owner.
fn pair<T: Scalar>(owner: [f64; 3], neighbour: [f64; 3]) -> IndexedMesh<T> {
    let mut builder = TetrahedralMeshBuilder::<T>::new();
    let mut vertex = |point: [f64; 3]| builder.vertex_array(point.map(<T as Scalar>::from_f64));
    let [a, b, c] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(&mut vertex);
    let (below, above) = (vertex(owner), vertex(neighbour));
    builder.tetrahedron([a, b, c, below]).expect("a solid cell");
    builder.tetrahedron([a, b, c, above]).expect("a solid cell");
    builder.build()
}

fn shared_face<T: Scalar>(mesh: &IndexedMesh<T>) -> FaceId {
    let [first, second] = [0, 1].map(|cell| &mesh.cells()[cell].faces);
    let shared = first.iter().find(|face| second.contains(face));
    FaceId::from_usize(*shared.expect("the cells share a face"))
}

/// Angle in degrees and skewness, checked not to depend on the winding of the face.
fn measure<T: Scalar>(mesh: &mut IndexedMesh<T>, owner: usize, neighbour: usize) -> [f64; 2] {
    let face = shared_face(mesh);
    let [first, second] = [(); 2].map(|()| {
        mesh.faces.get_mut(face).flip();
        let angle =
            face_non_orthogonality_angle(face, owner, neighbour, mesh).expect("both cells exist");
        let skewness = face_skewness(face, owner, neighbour, mesh).expect("both cells exist");
        [
            angle
                .into_base()
                .divide_by_factor(1.0_f64.to_radians())
                .to_f64(),
            skewness.to_f64(),
        ]
    });
    for (one, other) in first.into_iter().zip(second) {
        assert!((one - other).abs() <= 1e-5, "{one} {other}");
    }
    first
}

fn assert_measures<T: Scalar>(neighbour: [f64; 3], angle: f64, skewness: f64) {
    let mut mesh = pair::<T>([0.3, 0.3, -1.0], neighbour);
    let tolerance = 200.0 * T::EPSILON.to_f64();
    for (owner, other) in [(0, 1), (1, 0)] {
        let [found_angle, found_skewness] = measure(&mut mesh, owner, other);
        assert!(
            (found_angle - angle).abs() <= 90.0 * tolerance.sqrt(),
            "{found_angle}"
        );
        assert!(
            (found_skewness - skewness).abs() <= tolerance,
            "{found_skewness}"
        );
    }
}

/// Sound pairs. By symmetry about `x = y` the first two are closed forms: with
/// `d = (0.3, 0.3, 0.5)` the cosine is `0.5 / √0.43` and the skewness 17/40;
/// with `d = (0, 0, 0.5)` the face centre is `√2/120` off the line and the face
/// extends `√2/3` that way, a skewness of 1/40. It used to be divided by the
/// distance from the owner's centre, which made the first one 0.80.
#[test]
fn faces_between_sound_cells_match_the_definitions() {
    let first = (0.5 / 0.43_f64.sqrt()).acos().to_degrees();
    for (neighbour, angle, skewness) in [
        ([1.5, 1.5, 1.0], first, 0.425),
        ([0.3, 0.3, 1.0], 0.0, 0.025),
        ([6.0, 0.0, 0.5], 75.275_929_301_090, 1.375_321_888_412),
    ] {
        assert_measures::<f64>(neighbour, angle, skewness);
        assert_measures::<f32>(neighbour, angle, skewness);
    }
}

/// The neighbour lies on the owner's side of the face and reaches further from
/// it, so the line of centres runs into the owner: 180°, where the absolute
/// value of the cosine used to give 0°. Seen from the deeper cell the angle is
/// 0° by definition; the count of folded faces does not depend on that.
#[test]
fn folded_neighbours_are_invalid() {
    let mut mesh = pair::<f64>([0.3, 0.3, -1.0], [0.3, 0.3, -3.0]);
    let [angle, skewness] = measure(&mut mesh, 0, 1);
    assert!((angle - 180.0).abs() < 1e-5, "{angle}");
    assert!((skewness - 0.025).abs() < 1e-14, "{skewness}");
    assert!(measure(&mut mesh, 1, 0)[0] < 1e-5);

    let report = cell_quality_report(&mesh).expect("one internal face");
    assert_eq!(report.high_non_orthogonality_count, 1);
    assert!((degrees(report.non_orthogonality.max) - 180.0).abs() < 1e-5);

    for (owner, neighbour) in [(-1.0, -3.0), (-3.0, -1.0), (1.0, 0.5), (0.5, 1.0)] {
        let mesh = pair::<f64>([0.3, 0.3, owner], [0.2, 0.4, neighbour]);
        let report = cell_quality_report(&mesh).expect("one internal face");
        assert_eq!(
            (report.folded_face_count, report.internal_face_count),
            (1, 1)
        );
    }
    let sound = pair::<f64>([0.3, 0.3, -1.0], [1.5, 1.5, 1.0]);
    let report = cell_quality_report(&sound).expect("one internal face");
    assert_eq!(report.folded_face_count, 0);
}

/// An oblique fold: `d = (0.3, 0, −0.5)`, so the cosine is `−0.5 / √0.34`.
#[test]
fn angles_beyond_a_right_angle_are_kept() {
    let mut mesh = pair::<f64>([0.3, 0.3, -1.0], [1.5, 0.3, -3.0]);
    let expected = (-0.5 / 0.34_f64.sqrt()).acos().to_degrees();
    let [angle, _] = measure(&mut mesh, 0, 1);
    assert!(
        expected > 90.0 && (angle - expected).abs() < 1e-12,
        "{angle}"
    );
}

/// Scale does not matter, down to faces that used to count as degenerate and
/// score a perfect 0.
#[test]
fn metrics_do_not_depend_on_the_unit_of_length() {
    let mut mesh = pair::<f64>([0.3, 0.3, -1.0], [1.5, 1.5, 1.0]);
    let expected = measure(&mut mesh, 0, 1);
    for exponent in [-60, -30, 30] {
        let mut scaled = IndexedMesh::<f64>::new();
        for point in mesh.vertices.positions() {
            let scale = 2.0_f64.powi(exponent);
            let point = Point3::new(point.x * scale, point.y * scale, point.z * scale);
            scaled.add_vertex_unique(point, Vector3::zeros());
        }
        for face in mesh.faces.iter() {
            let [a, b, c] = face.vertices;
            scaled.add_face(a, b, c);
        }
        for cell in mesh.cells() {
            scaled.add_cell(cell.clone());
        }
        let found = measure(&mut scaled, 0, 1);
        for (one, other) in found.into_iter().zip(expected) {
            assert!((one - other).abs() < 1e-12, "{one} {other} at 2^{exponent}");
        }
    }
}

/// `checkMesh` reports faces above 70°, and the deprecated function returns the
/// angle in degrees. `d = (sin θ, 0, cos θ) / 4` from the owner's centre.
#[test]
#[expect(deprecated, reason = "the subject of the test")]
fn seventy_degrees_are_severe() {
    for (angle, severe) in [(69.999, 0), (70.001, 1)] {
        let (across, up) = f64::to_radians(angle).sin_cos();
        let mesh = pair::<f64>([0.3, 0.3, -0.25], [0.3 + across, 0.3, up - 0.25]);
        let report = cell_quality_report(&mesh).expect("one internal face");
        assert_eq!(report.high_non_orthogonality_count, severe);
        let found = face_non_orthogonality(shared_face(&mesh), 0, 1, &mesh);
        assert!((found.expect("both cells exist") - angle).abs() < 1e-12);
    }
}

/// Without area or distance there is no angle. `checkMesh` takes a cosine of 0.
#[test]
fn faces_without_a_direction_are_not_orthogonal() {
    let mut mesh = pair::<f64>([0.3, 0.3, -1.0], [0.3, 0.3, 1.0]);
    let face = shared_face(&mesh);
    let same = face_non_orthogonality_angle(face, 0, 0, &mesh).expect("the cell exists");
    assert!((degrees(same) - 90.0).abs() < 1e-12);

    let vertices = &mut mesh.faces.get_mut(face).vertices;
    vertices[2] = vertices[1];
    let flat = face_non_orthogonality_angle(face, 0, 1, &mesh).expect("both cells exist");
    assert!((degrees(flat) - 90.0).abs() < 1e-12);
    assert_eq!(face_non_orthogonality_angle(face, 0, 2, &mesh), None);
    assert_eq!(face_skewness(face, 2, 0, &mesh), None);
}

/// The line of centres runs along the face at a distance.
#[test]
fn skewness_is_unbounded_beside_the_face() {
    // Centres (1/4)(1 + x, 1 + y, −1) for corners (x, y, −1).
    let mesh = pair::<f64>([0.0, 0.0, -1.0], [2.0, 0.0, -1.0]);
    let face = shared_face(&mesh);
    let skewness = face_skewness(face, 0, 1, &mesh).expect("both cells exist");
    assert!(skewness.is_infinite() && skewness > 0.0);
    let report = cell_quality_report(&mesh).expect("one internal face");
    assert_eq!(report.high_skewness_count, 1);
}

#[test]
fn surface_meshes_have_no_cell_quality() {
    assert!(cell_quality_report(&IndexedMesh::<f64>::new()).is_none());
}

/// Every internal face of the grid of five tetrahedra per cube is one of two
/// kinds. Between a corner tetrahedron and the central one the centres are
/// `(1, 1, 1)/4` and `(1, 1, 1)/2`, on the axis of the face. Between mirrored
/// corners of neighbouring cubes the line of centres is normal to the face and
/// misses its centre by `√2/12`, a quarter of the extent `√2/3` that way.
#[test]
fn five_tetrahedra_per_cube_have_two_kinds_of_faces() {
    let mesh = StructuredGridBuilder::new(2, 2, 2).build().expect("a grid");
    let report = cell_quality_report(&mesh).expect("internal faces");
    // 4 per cube around the central cell, and 2 on each of the 12 inner sides.
    assert_eq!(report.internal_face_count, 8 * 4 + 12 * 2);
    assert!(
        degrees(report.non_orthogonality.max) < 1e-5,
        "{:?}",
        report.non_orthogonality
    );
    assert!(report.skewness.min.abs() < 1e-14);
    assert!(
        (report.skewness.max - 0.25).abs() < 1e-14,
        "{:?}",
        report.skewness
    );
    let mean = 0.25 * 24.0 / 56.0;
    assert!((report.skewness.mean - mean).abs() < 1e-14);
    assert_eq!(report.high_non_orthogonality_count, 0);
    assert_eq!(report.high_skewness_count, 0);
    assert_eq!(report.folded_face_count, 0);
}

#[test]
fn sheared_grids_are_sound() {
    let mesh = StructuredGridBuilder::new(3, 2, 2)
        .with_decomposition(TetDecomposition::SixTetBodyDiagonal)
        .build()
        .expect("a grid");
    let report = cell_quality_report(&mesh).expect("internal faces");
    assert!(degrees(report.non_orthogonality.max) < 90.0);
    assert_eq!(report.folded_face_count, 0);
}

/// A cell of the given triangles, whose windings are flipped where `mask` has
/// a bit.
fn cell_of(corners: &[[f64; 3]], triangles: &[[usize; 3]], mask: usize) -> IndexedMesh<f64> {
    let mut mesh = IndexedMesh::<f64>::new();
    let ids: Vec<VertexId> = corners
        .iter()
        .map(|&[x, y, z]| mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros()))
        .collect();
    let faces = triangles
        .iter()
        .enumerate()
        .map(|(index, &[a, b, c])| {
            let (b, c) = if mask >> index & 1 == 1 {
                (c, b)
            } else {
                (b, c)
            };
            mesh.add_face(ids[a], ids[b], ids[c]).as_usize()
        })
        .collect();
    mesh.add_cell(Cell {
        faces,
        element_type: ElementType::Hexahedron,
        vertex_ids: Vec::new(),
    });
    mesh
}

fn assert_centroid(corners: &[[f64; 3]], triangles: &[[usize; 3]], expected: [f64; 3]) {
    for mask in [0, 0b1, 0b1010_1100_0110, 0b0101_0011, usize::MAX] {
        let mesh = cell_of(corners, triangles, mask);
        let found = cell_centroid(0, &mesh).expect("the cell exists");
        for (axis, expected) in expected.into_iter().enumerate() {
            assert!(
                (found[axis] - expected).abs() < 1e-14,
                "{found:?} for {mask:#b}"
            );
        }
    }
}

/// Outward, with the diagonals of the faces at corner 6 through it.
const HEXAHEDRON: [[usize; 3]; 12] = [
    [0, 2, 1],
    [0, 3, 2],
    [4, 5, 6],
    [4, 6, 7],
    [0, 1, 5],
    [0, 5, 4],
    [1, 2, 6],
    [1, 6, 5],
    [2, 3, 6],
    [3, 7, 6],
    [3, 0, 4],
    [3, 4, 7],
];

/// The unit cube with its corner `(1, 1, 1)` moved to `(2, 2, 2)`. This is the
/// convex hull of the corners, with volume 2 and centroid `(3, 3, 3)/4`
/// (`scipy.spatial.Delaunay`); the mean corner is at 5/8.
#[test]
fn distorted_hexahedra_have_their_volume_centroid() {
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
    assert_centroid(&corners, &HEXAHEDRON, [0.75; 3]);
}

/// A right prism whose top slants from height 1 at two corners to 3 at the
/// third. The volume below a slanted top is the integral of the height, which
/// gives 5/6, and the moments give (3, 4, 9)/10.
#[test]
fn slanted_wedges_have_their_volume_centroid() {
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 3.0],
    ];
    let triangles = [
        [0, 2, 1],
        [3, 4, 5],
        [0, 1, 4],
        [0, 4, 3],
        [1, 2, 5],
        [1, 5, 4],
        [2, 0, 3],
        [2, 3, 5],
    ];
    assert_centroid(&corners, &triangles, [0.3, 0.4, 0.9]);
}

/// Cells on common corners, each a list of outward triangles. A triangle that two
/// cells have in common is one face, wound as the first of them has it unless
/// `mask` has a bit for it.
fn mesh_of(corners: &[[f64; 3]], cells: &[Vec<[usize; 3]>], mask: usize) -> IndexedMesh<f64> {
    let mut mesh = IndexedMesh::<f64>::new();
    for &[x, y, z] in corners {
        mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros());
    }
    let mut known: Vec<[usize; 3]> = Vec::new();
    for triangles in cells {
        let faces = triangles
            .iter()
            .map(|&triangle| {
                let mut key = triangle;
                key.sort_unstable();
                let place = known.iter().position(|&other| other == key);
                place.unwrap_or_else(|| {
                    known.push(key);
                    let [a, b, c] = triangle.map(VertexId::from_usize);
                    let is_flipped = mask >> (known.len() % 60) & 1 == 1;
                    let [b, c] = if is_flipped { [c, b] } else { [b, c] };
                    mesh.add_face(a, b, c).as_usize()
                })
            })
            .collect();
        mesh.add_cell(Cell {
            faces,
            element_type: ElementType::Hexahedron,
            vertex_ids: Vec::new(),
        });
    }
    mesh
}

/// A right prism on a loop of corners `low`, with corner `i + up` above corner
/// `i`. `fan` cuts the loop into triangles.
fn prism(low: &[usize], up: usize, fan: &[[usize; 3]]) -> Vec<[usize; 3]> {
    let caps = fan.iter().flat_map(|&[a, b, c]| {
        let [a, b, c] = [low[a], low[b], low[c]];
        [[a, c, b], [a + up, b + up, c + up]]
    });
    let walls = low.iter().zip(low.iter().cycle().skip(1));
    let walls = walls.flat_map(|(&a, &b)| {
        // Cut from the smaller end, so that both sides of a wall agree.
        if a < b {
            [[a, b, b + up], [a, b + up, a + up]]
        } else {
            [[a, b, a + up], [b, b + up, a + up]]
        }
    });
    caps.chain(walls).collect()
}

#[path = "tests/part_1.rs"]
mod part_1;
