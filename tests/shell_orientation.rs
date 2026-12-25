//! Orientation and volume of meshes with several shells.
//!
//! Expected volumes are closed forms: products of edge lengths, and for
//! polycubes the number of cells. Volumes of single shells were checked against
//! rational arithmetic on the stored coordinates.

#![expect(
    clippy::float_cmp,
    reason = "volumes of boxes with short binary corners are exact"
)]

use std::collections::HashMap;

use gaia::analyze_normals;
use gaia::domain::core::index::VertexId;
use gaia::domain::core::scalar::Scalar;
use gaia::domain::geometry::primitives::{Cube, GeodesicSphere, PrimitiveMesh, Torus};
use gaia::domain::mesh::IndexedMesh;
use gaia::infrastructure::storage::face_store::FaceData;
use leto::geometry::{Point3, Vector3};

/// Outward faces of a tetrahedron `(p0, p1, p2, p3)` of positive volume.
const TETRAHEDRON: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

/// Outward faces of a box with corner `x + 2 y + 4 z`, `x, y, z ∈ {0, 1}`.
const BOX: [[usize; 3]; 12] = [
    [0, 2, 3],
    [0, 3, 1],
    [4, 5, 7],
    [4, 7, 6],
    [0, 1, 5],
    [0, 5, 4],
    [2, 6, 7],
    [2, 7, 3],
    [0, 4, 6],
    [0, 6, 2],
    [1, 3, 7],
    [1, 7, 5],
];

/// Adds a shell with vertices of its own, even where they coincide with others.
fn add_shell<T: Scalar>(mesh: &mut IndexedMesh<T>, corners: &[[f64; 3]], faces: &[[usize; 3]]) {
    let ids: Vec<VertexId> = corners
        .iter()
        .map(|corner| {
            let [x, y, z] = corner.map(<T as Scalar>::from_f64);
            mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros())
        })
        .collect();
    for &[a, b, c] in faces {
        mesh.add_face(ids[a], ids[b], ids[c]);
    }
}

fn add_box<T: Scalar>(mesh: &mut IndexedMesh<T>, low: [f64; 3], size: [f64; 3]) {
    let corners: Vec<[f64; 3]> = (0..8)
        .map(|corner| {
            [0, 1, 2].map(|axis| low[axis] + size[axis] * f64::from((corner >> axis) & 1))
        })
        .collect();
    add_shell(mesh, &corners, &BOX);
}

fn windings<T: Scalar>(mesh: &IndexedMesh<T>) -> Vec<FaceData> {
    mesh.faces.iter().copied().collect()
}

/// Compares windings face by face, naming the first few that differ.
fn assert_windings<T: Scalar>(mesh: &IndexedMesh<T>, expected: &[FaceData], context: &str) {
    let wrong: Vec<usize> = (0..expected.len())
        .filter(|&face| mesh.faces.as_slice()[face] != expected[face])
        .collect();
    assert_eq!(mesh.face_count(), expected.len());
    let first = &wrong[..wrong.len().min(8)];
    assert!(
        wrong.is_empty(),
        "{} wrong faces {first:?}: {context}",
        wrong.len()
    );
}

/// Flips the faces whose bit in `mask` is set, cycling through its 64 bits.
fn flip_by_mask<T: Scalar>(mesh: &mut IndexedMesh<T>, mask: u64) {
    for (index, face) in mesh.faces.iter_mut().enumerate() {
        if mask >> (index % 64) & 1 == 1 {
            face.flip();
        }
    }
}

/// A small generator of reproducible masks (Marsaglia's xorshift64).
fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// `mesh` holds the right windings. They must be kept, reported as outward,
/// and restored from any flips of single faces.
fn assert_oriented(mesh: &IndexedMesh<f64>) {
    let expected = windings(mesh);
    let report = analyze_normals(mesh);
    assert_eq!(
        (report.outward_faces, report.inward_faces),
        (expected.len(), 0)
    );

    let mut state = 0x9e37_79b9_7f4a_7c15;
    let masks = (0..8).map(|_| next_random(&mut state));
    for mask in [0, u64::MAX].into_iter().chain(masks) {
        let mut repaired = mesh.clone();
        flip_by_mask(&mut repaired, mask);
        let flipped = windings(&repaired)
            .iter()
            .zip(&expected)
            .filter(|(now, then)| now != then)
            .count();
        assert_eq!(analyze_normals(&repaired).inward_faces, flipped);
        repaired.orient_outward();
        assert_windings(&repaired, &expected, &format!("from mask {mask:#x}"));
    }
}

/// The face of `B` found first at its greatest `x` points to `−x` and is
/// outward. Reading its direction off as the wrong side inverted `A`.
#[test]
fn separate_bodies_are_oriented_separately() {
    let a = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let b = [
        [10.0, 0.0, 0.0],
        [9.9, 1.0, 0.0],
        [9.9, 0.0, 1.0],
        [9.5, 10.0, 10.0],
    ];
    let mut both = IndexedMesh::<f64>::new();
    add_shell(&mut both, &a, &TETRAHEDRON);
    add_shell(&mut both, &b, &TETRAHEDRON);
    // Volumes 1/6 and, by rational arithmetic, 1/4.
    assert!((both.signed_volume() - (1.0 / 6.0 + 0.25)).abs() < 1e-14);
    assert_oriented(&both);

    let mut single = IndexedMesh::<f32>::new();
    add_shell(&mut single, &a, &TETRAHEDRON);
    add_shell(&mut single, &b, &TETRAHEDRON);
    let expected = windings(&single);
    for mask in 0..256 {
        flip_by_mask(&mut single, mask);
        single.orient_outward();
        assert_windings(&single, &expected, &format!("from mask {mask:#b}"));
    }
}

/// Material alternates with depth: a solid, a cavity in it, a core in that.
#[test]
fn nested_shells_alternate() {
    let mut mesh = IndexedMesh::<f64>::new();
    for (low, size) in [(-3.0, 6.0), (-2.0, 4.0), (-1.0, 2.0)] {
        add_box(&mut mesh, [low; 3], [size; 3]);
    }
    // The cavity is the middle one, the last body is outside of all.
    for face in mesh.faces.iter_mut().skip(12).take(12) {
        face.flip();
    }
    add_box(&mut mesh, [5.0, 0.0, 0.0], [1.0; 3]);
    assert_eq!(mesh.signed_volume(), 216.0 - 64.0 + 8.0 + 1.0);
    assert_oriented(&mesh);
}

/// All corners of the octahedron lie on the faces of the cube around it, on
/// the diagonals that split them. Only points off the corners are inside.
#[test]
fn a_cavity_may_touch_the_outer_shell() {
    let mut mesh = IndexedMesh::<f64>::new();
    add_box(&mut mesh, [-1.0; 3], [2.0; 3]);
    let corners = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut cavity = Vec::new();
    for signs in 0..8_usize {
        let [x, y, z] = [signs & 1, 2 + (signs >> 1 & 1), 4 + (signs >> 2)];
        // Outward from the octahedron has the order (x, y, z) for an even
        // number of negative octant signs; the cavity wall is the reverse.
        let even = signs.count_ones() % 2 == 0;
        cavity.push(if even { [x, z, y] } else { [x, y, z] });
    }
    add_shell(&mut mesh, &corners, &cavity);
    // The cube has volume 8 and the octahedron 4/3.
    assert!((mesh.signed_volume() - 20.0 / 3.0).abs() < 1e-14);
    assert_oriented(&mesh);
}

#[test]
fn overlapping_bodies_do_not_count_as_nested() {
    let mut mesh = IndexedMesh::<f64>::new();
    add_box(&mut mesh, [0.0; 3], [2.0; 3]);
    add_box(&mut mesh, [1.0; 3], [2.0; 3]);
    assert_oriented(&mesh);
}

/// The surface of a union of unit cells, wound outward.
///
/// `None` if two cells touch along an edge only. Four faces meet there, and
/// the surface falls into sheets that do not all close on their own.
fn polycube(cells: &[[i32; 3]]) -> Option<IndexedMesh<f64>> {
    let solid = |cell: [i32; 3]| cells.contains(&cell);
    let mut mesh = IndexedMesh::<f64>::new();
    let mut ids: HashMap<[i32; 3], VertexId> = HashMap::new();
    let mut edges: HashMap<[VertexId; 2], usize> = HashMap::new();
    for &cell in cells {
        for axis in 0..3 {
            for side in [0, 1] {
                let mut beyond = cell;
                beyond[axis] += 2 * side - 1;
                if solid(beyond) {
                    continue;
                }
                // Counterclockwise in the plane of the other two, seen from
                // +axis.
                let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
                let quad = [[0, 0], [1, 0], [1, 1], [0, 1]].map(|[du, dv]| {
                    let mut corner = cell;
                    corner[axis] += side;
                    corner[next] += du;
                    corner[last] += dv;
                    *ids.entry(corner).or_insert_with(|| {
                        let [x, y, z] = corner.map(f64::from);
                        mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros())
                    })
                });
                let quad = if side == 1 {
                    quad
                } else {
                    [quad[0], quad[3], quad[2], quad[1]]
                };
                mesh.add_face(quad[0], quad[1], quad[2]);
                mesh.add_face(quad[0], quad[2], quad[3]);
                for (index, &from) in quad.iter().enumerate() {
                    let to = quad[(index + 1) % 4];
                    *edges.entry([from.min(to), from.max(to)]).or_default() += 1;
                }
            }
        }
    }
    edges.values().all(|&count| count == 2).then_some(mesh)
}

/// Random solids on a grid, with cavities, handles, separate bodies, bodies
/// within cavities, and shells that share vertices. The cells tell which side
/// of each face is solid. All coordinates are small integers, so every probe
/// of the enclosure test runs along faces and through edges.
#[test]
fn polycubes_are_oriented_like_their_cells() {
    const SIZE: i32 = 5;
    let mut state = 0x0123_4567_89ab_cdef;
    let (mut solids, mut hollow) = (0, 0);
    while solids < 200 {
        // Removing a few cells from a block leaves cavities.
        let removed = 2 + next_random(&mut state) % 12;
        let mut cells: Vec<[i32; 3]> = (0..SIZE.pow(3))
            .map(|index| [index % SIZE, index / SIZE % SIZE, index / SIZE / SIZE])
            .collect();
        for _ in 0..removed {
            let index = next_random(&mut state) % cells.len() as u64;
            cells.swap_remove(usize::try_from(index).expect("below 125"));
        }
        let Some(mesh) = polycube(&cells) else {
            continue;
        };
        solids += 1;
        let volume = f64::from(u8::try_from(cells.len()).expect("below 125"));
        assert_eq!(mesh.signed_volume(), volume);
        let expected = windings(&mesh);
        assert!(analyze_normals(&mesh).all_outward());

        let mut repaired = mesh.clone();
        flip_by_mask(&mut repaired, next_random(&mut state));
        repaired.orient_outward();
        assert_windings(&repaired, &expected, &format!("{cells:?}"));

        let mut alone = mesh;
        hollow += usize::from(alone.retain_largest_component() > 0);
    }
    assert!(hollow > 60, "only {hollow} of {solids} had several shells");
}

/// Four faces meet at the shared edge and connect nothing.
#[test]
fn bodies_that_touch_along_an_edge_stay_separate() {
    let mut mesh = IndexedMesh::<f64>::new();
    let corner = |x: f64, y: f64, z: f64| [x, y, z];
    let corners: Vec<[f64; 3]> = [0.0, 1.0, 2.0]
        .into_iter()
        .flat_map(|x| [0.0, 1.0, 2.0].into_iter().map(move |y| (x, y)))
        .flat_map(|(x, y)| [corner(x, y, 0.0), corner(x, y, 1.0)])
        .collect();
    let at = |x: usize, y: usize, z: usize| 2 * (3 * x + y) + z;
    let faces: Vec<[usize; 3]> = [(0, 0), (1, 1)]
        .into_iter()
        .flat_map(|(x, y)| {
            BOX.map(|face| face.map(|bits| at(x + (bits & 1), y + (bits >> 1 & 1), bits >> 2)))
        })
        .collect();
    add_shell(&mut mesh, &corners, &faces);
    assert_eq!(mesh.signed_volume(), 2.0);
    assert_oriented(&mesh);
}

fn assert_sheet_keeps_winding<T: Scalar>(corners: &[[f64; 3]], faces: &[[usize; 3]]) {
    let mut sheet = IndexedMesh::<T>::new();
    add_shell(&mut sheet, corners, faces);
    for _ in 0..2 {
        let expected = windings(&sheet);
        flip_by_mask(&mut sheet, 0b100_1001);
        sheet.orient_outward();
        assert_windings(&sheet, &expected, "sheet");
        sheet.flip_faces();
    }
}

/// A sheet in an oblique plane far from the origin. No side is out, so the
/// winding of most faces stays, whichever it is.
#[test]
fn a_flat_sheet_keeps_its_winding() {
    const STEPS: usize = 40;
    let corners: Vec<[f64; 3]> = (0..=STEPS)
        .flat_map(|i| (0..=STEPS).map(move |j| (i as f64 * 0.1, j as f64 * 0.1)))
        .map(|(s, t)| {
            [
                700.0 + 0.6 * s - 0.3 * t,
                0.7 * s + 0.2 * t,
                0.1 * s + 0.9 * t - 50.0,
            ]
        })
        .collect();
    let faces: Vec<[usize; 3]> = (0..STEPS)
        .flat_map(|i| (0..STEPS).map(move |j| i * (STEPS + 1) + j))
        .flat_map(|low| {
            let (right, up) = (low + STEPS + 1, low + 1);
            [[low, right, right + 1], [low, right + 1, up]]
        })
        .collect();
    assert_sheet_keeps_winding::<f64>(&corners, &faces);
    assert_sheet_keeps_winding::<f32>(&corners, &faces);
}

#[test]
fn a_solid_with_a_hole_still_faces_out() {
    let mut mesh = IndexedMesh::<f64>::new();
    add_shell(
        &mut mesh,
        &(0..8)
            .map(|corner| [0, 1, 2].map(|axis| 90.0 + f64::from((corner >> axis) & 1)))
            .collect::<Vec<_>>(),
        &BOX[..11],
    );
    assert_oriented(&mesh);
}

/// A cracked skin still separates the cavity in it from the outside. Something
/// lying in an open bowl is a body of its own.
#[test]
fn shells_with_a_hole_enclose_what_they_surround() {
    let mut cracked = IndexedMesh::<f64>::new();
    let corners: Vec<[f64; 3]> = (0..8)
        .map(|corner| [0, 1, 2].map(|axis| f64::from((corner >> axis) & 1) * 4.0 - 2.0))
        .collect();
    add_shell(&mut cracked, &corners, &BOX[..11]);
    add_box(&mut cracked, [-1.0; 3], [2.0; 3]);
    for face in cracked.faces.iter_mut().skip(11) {
        face.flip();
    }
    assert_oriented(&cracked);

    // Without its side at z = 2 the cube covers 1 − asin(4 / (4 + h²)) / π of
    // the directions from a point at depth h on its axis: 0.57 at h = 0.3.
    let open: Vec<[usize; 3]> = [&BOX[..2], &BOX[4..]].concat();
    let mut bowl = IndexedMesh::<f64>::new();
    add_shell(&mut bowl, &corners, &open);
    add_box(&mut bowl, [-0.1, -0.1, 1.7], [0.2; 3]);
    assert_oriented(&bowl);
}

/// Every rounded operation of the sum about a corner is exact for this cube,
/// so the volume is too. About the origin the terms are near `1e9 / 6`, where
/// the spacing of `f32` is 8.
#[test]
fn volume_does_not_depend_on_position() {
    fn cube_volume<T: Scalar>(offset: f64) -> T {
        let mut mesh = IndexedMesh::<T>::new();
        add_box(&mut mesh, [offset; 3], [0.5; 3]);
        mesh.signed_volume()
    }
    for offset in [0.0, 10.0, -100.0, 1000.0, 1e6] {
        assert_eq!(cube_volume::<f32>(offset), 0.125);
        assert_eq!(cube_volume::<f64>(offset), 0.125);
    }
    assert_eq!(cube_volume::<f64>(1e15), 0.125);
}

/// The sphere of the issue, which had volume −416 at (1000, 1000, 1000).
#[test]
fn volume_and_orientation_of_a_distant_f32_sphere() {
    let sphere = GeodesicSphere {
        radius: 0.5,
        center: Point3::new(0.0, 0.0, 0.0),
        frequency: 8,
    }
    .build()
    .expect("sphere builds");
    for offset in [0.0, 10.0, 100.0, 1000.0] {
        let mut mesh = IndexedMesh::<f32>::new();
        let corners: Vec<[f64; 3]> = sphere
            .vertices
            .positions()
            .map(|p| [p.x + offset, p.y + offset, p.z + offset])
            .collect();
        let faces: Vec<[usize; 3]> = sphere
            .faces
            .iter()
            .map(|face| face.vertices.map(VertexId::as_usize))
            .collect();
        add_shell(&mut mesh, &corners, &faces);

        // The volume of the stored coordinates by the textbook determinant in
        // `f64`, where the differences of `f32` values are exact.
        let stored = |id: VertexId| {
            let p = mesh.vertices.position(id);
            let reference = mesh.vertices.position(VertexId::from_usize(0));
            [p.x, p.y, p.z]
                .map(f64::from)
                .into_iter()
                .zip([reference.x, reference.y, reference.z].map(f64::from))
                .map(|(x, r)| x - r)
                .collect::<Vec<f64>>()
        };
        let expected: f64 = mesh
            .faces
            .iter()
            .map(|face| {
                let [a, b, c] = face.vertices.map(stored);
                a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum::<f64>()
            / 6.0;
        let volume = f64::from(mesh.signed_volume());
        assert!(
            (volume - expected).abs() <= 4.0 * f64::from(f32::EPSILON) * expected,
            "{volume} instead of {expected} at {offset}"
        );

        let outward = windings(&mesh);
        mesh.orient_outward();
        assert_windings(&mesh, &outward, &format!("at {offset}"));
        mesh.flip_faces();
        assert!(mesh.signed_volume() < 0.0);
        mesh.orient_outward();
        assert_windings(&mesh, &outward, &format!("at {offset}"));
    }
}

#[test]
fn volume_of_unusable_input() {
    assert_eq!(IndexedMesh::<f64>::new().signed_volume(), 0.0);
    let mut mesh = IndexedMesh::<f64>::new();
    add_box(&mut mesh, [0.0; 3], [f64::NAN, 1.0, 1.0]);
    assert!(mesh.signed_volume().is_nan());
    // There is nothing to find out, but nothing to panic about either.
    add_box(&mut mesh, [0.0; 3], [f64::INFINITY, 1.0, 1.0]);
    add_box(&mut mesh, [0.25; 3], [0.5; 3]);
    let _ = analyze_normals(&mesh);
    mesh.orient_outward();
}

/// Faces that name a vertex twice have no winding and must not disturb others.
#[test]
fn collapsed_faces_are_left_alone() {
    let mut mesh = IndexedMesh::<f64>::new();
    add_box(&mut mesh, [0.0; 3], [1.0; 3]);
    let [a, b, _] = mesh.faces.as_slice()[0].vertices;
    mesh.faces.push(FaceData::untagged(a, b, b));
    let expected = windings(&mesh);
    flip_by_mask(&mut mesh, 0b1010_0110);
    mesh.orient_outward();
    assert_windings(&mesh, &expected, "collapsed");
    let report = analyze_normals(&mesh);
    assert_eq!((report.outward_faces, report.degenerate_faces), (12, 1));
}

#[test]
fn primitives_are_outward() {
    let torus = Torus {
        major_radius: 3.0,
        minor_radius: 0.5,
        major_segments: 24,
        minor_segments: 12,
    };
    assert_oriented(&torus.build().expect("torus builds"));
    assert_oriented(&Cube::unit().build().expect("cube builds"));
}
