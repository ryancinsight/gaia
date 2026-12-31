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

/// A number in `low..high` with two decimals.
fn random_decimal(state: &mut u64, low: f64, high: f64) -> f64 {
    let share = f64::from(u32::try_from(next_random(state) >> 32).expect("32 bits"));
    ((low + (high - low) * share / 2.0_f64.powi(32)) * 100.0).round() / 100.0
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

/// Outward faces of a bar of cross-section 10 × 10 with a groove along it: the
/// corners run around the section and then around it at the other end.
const GROOVED: [[usize; 3]; 28] = [
    [0, 1, 4],
    [0, 4, 5],
    [1, 2, 3],
    [1, 3, 4],
    [0, 5, 6],
    [0, 6, 7],
    [8, 12, 9],
    [8, 13, 12],
    [9, 11, 10],
    [9, 12, 11],
    [8, 14, 13],
    [8, 15, 14],
    [0, 8, 9],
    [0, 9, 1],
    [1, 9, 10],
    [1, 10, 2],
    [2, 10, 11],
    [2, 11, 3],
    [3, 11, 12],
    [3, 12, 4],
    [4, 12, 13],
    [4, 13, 5],
    [5, 13, 14],
    [5, 14, 6],
    [6, 14, 15],
    [6, 15, 7],
    [7, 15, 8],
    [7, 8, 0],
];

/// Corners and faces.
type Shell = (Vec<[f64; 3]>, Vec<[usize; 3]>);

/// Solids that touch, as shells in the right winding.
#[derive(Clone, Copy, Debug)]
enum Contact {
    /// A block on the floor of a groove, within the box of the grooved bar.
    InGroove,
    /// The same, as wide as the groove.
    BetweenWalls,
    /// A body on the floor of a cavity.
    InCavity,
    /// The same, against five of its six walls.
    InCavityCorner,
    /// Two copies of a body.
    Twice,
}

fn contact_scene(contact: Contact, state: &mut u64) -> Vec<Shell> {
    let block = |low: [f64; 3], size: [f64; 3]| {
        let corners = (0..8)
            .map(|corner| [0, 1, 2].map(|a| low[a] + size[a] * f64::from((corner >> a) & 1)))
            .collect::<Vec<[f64; 3]>>();
        (corners, BOX.to_vec())
    };
    let inverted = |(corners, faces): Shell| {
        let faces = faces.into_iter().map(|[a, b, c]| [a, c, b]).collect();
        (corners, faces)
    };
    let floor = random_decimal(state, 1.0, 5.0);
    let (x, y) = (
        random_decimal(state, 2.5, 4.0),
        random_decimal(state, 1.0, 3.0),
    );
    let grooved = || {
        let section = [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [8.0, 10.0],
            [8.0, floor],
            [2.0, floor],
            [2.0, 10.0],
            [0.0, 10.0],
        ];
        let corners = [0.0, 10.0]
            .into_iter()
            .flat_map(|y| section.map(|[x, z]| [x, y, z]))
            .collect();
        (corners, GROOVED.to_vec())
    };
    let hollow = || {
        [
            block([0.0; 3], [10.0; 3]),
            inverted(block([1.0, 1.0, floor], [8.0, 8.0, 4.0])),
        ]
    };
    match contact {
        Contact::InGroove => vec![grooved(), block([x, y, floor], [2.03, 3.01, 2.07])],
        Contact::BetweenWalls => vec![grooved(), block([2.0, y, floor], [6.0, 3.0, 2.0])],
        Contact::InCavity => [&hollow()[..], &[block([x, y, floor], [2.0, 3.0, 2.0])]].concat(),
        Contact::InCavityCorner => {
            [&hollow()[..], &[block([1.0, 1.0, floor], [2.0, 8.0, 4.0])]].concat()
        }
        Contact::Twice => vec![block([x, y, floor], [2.0, 3.0, 2.0]); 2],
    }
}

/// Three orthonormal axes in a random direction.
fn random_frame(state: &mut u64) -> [Vector3<f64>; 3] {
    loop {
        let [first, second] = [(); 2].map(|()| {
            let [x, y, z] = [(); 3].map(|()| random_decimal(state, -1.0, 1.0));
            Vector3::new(x, y, z)
        });
        let third = first.cross(second);
        if third.norm() > 0.1 {
            let (first, third) = (first.normalize(), third.normalize());
            return [first, third.cross(first), third];
        }
    }
}

/// Bodies in contact keep their windings, and get them back from the inverted
/// mesh. Whether a corner or a face centre in the contact lies on one side of
/// the other body or the other is decided by rounding: of the coordinates of
/// the block, by a rotation, by `f32`, or by a file with four decimals.
fn contacts_are_kept<T: Scalar>(contact: Contact, rotated: bool, decimals: Option<i32>) {
    let mut state = 0x1357_9bdf_0246_8ace;
    for round in 0..30 {
        let axes = random_frame(&mut state);
        let mut mesh = IndexedMesh::<T>::new();
        for (corners, mut faces) in contact_scene(contact, &mut state) {
            let corners: Vec<[f64; 3]> = corners
                .into_iter()
                .map(|[x, y, z]| {
                    let point = if rotated {
                        axes[0] * x + axes[1] * y + axes[2] * z
                    } else {
                        Vector3::new(x, y, z)
                    };
                    let point = [point.x, point.y, point.z];
                    decimals.map_or(point, |decimals| {
                        let unit = 10.0_f64.powi(decimals);
                        point.map(|x| (x * unit).round() / unit)
                    })
                })
                .collect();
            for last in (1..faces.len()).rev() {
                let other = next_random(&mut state) % (last as u64 + 1);
                faces.swap(last, usize::try_from(other).expect("below 28"));
            }
            add_shell(&mut mesh, &corners, &faces);
        }
        let expected = windings(&mesh);
        // Of two copies with a mixed winding, one may as well be a cavity.
        let mixed = match contact {
            Contact::Twice => u64::MAX,
            _ => next_random(&mut state),
        };
        for mask in [0, u64::MAX, mixed] {
            flip_by_mask(&mut mesh, mask);
            mesh.orient_outward();
            let context = format!("{contact:?} {rotated} {decimals:?} {round} {mask:#x}");
            assert_windings(&mesh, &expected, &context);
        }
    }
}

/// All faces as they are, all flipped, and some flipped.
const MASKS: [u64; 3] = [0, u64::MAX, 0x5a5a_0f0f_3c3c_9669];

/// A solid of revolution about the z axis by its profile of `[radius, height]`
/// from one end of the axis to the other.
fn turned_solid(sides: usize, phase: f64, profile: &[[f64; 2]]) -> Shell {
    let rings = profile.len() - 2;
    let mut corners = vec![[0.0, 0.0, profile[0][1]]];
    for &[radius, height] in &profile[1..=rings] {
        corners.extend((0..sides).map(|side| {
            let angle = std::f64::consts::TAU * (side as f64 + phase) / sides as f64;
            [radius * angle.cos(), radius * angle.sin(), height]
        }));
    }
    corners.push([0.0, 0.0, profile[rings + 1][1]]);
    let at = |ring: usize, side: usize| 1 + ring * sides + side % sides;
    let mut faces = Vec::new();
    for ring in 0..rings - 1 {
        for side in 0..sides {
            let quad = [(0, 0), (0, 1), (1, 1), (1, 0)].map(|(r, s)| at(ring + r, side + s));
            faces.extend([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]);
        }
    }
    // The ends come last and take turns.
    for side in 0..sides {
        faces.push([0, at(0, side + 1), at(0, side)]);
        faces.push([
            corners.len() - 1,
            at(rings - 1, side),
            at(rings - 1, side + 1),
        ]);
    }
    (corners, faces)
}

/// Adds shells that are turned and moved together.
fn add_turned<T: Scalar>(mesh: &mut IndexedMesh<T>, shells: &[Shell], state: &mut u64) {
    let axes = random_frame(state);
    for (corners, faces) in shells {
        let corners: Vec<[f64; 3]> = corners
            .iter()
            .map(|&[x, y, z]| {
                let point = axes[0] * x + axes[1] * y + axes[2] * (z + 3.0);
                [point.x, point.y, point.z]
            })
            .collect();
        add_shell(mesh, &corners, faces);
    }
}

fn assert_kept_and_repaired<T: Scalar>(mesh: &mut IndexedMesh<T>, masks: &[u64], context: &str) {
    let expected = windings(mesh);
    for &mask in masks {
        flip_by_mask(mesh, mask);
        mesh.orient_outward();
        assert_windings(mesh, &expected, context);
    }
}

/// The surface of a union of unit cells, wound outward, and whether two of them
/// touch along an edge only. Four faces meet there, and the surface may fall
/// into sheets that do not close on their own.
fn polycube(cells: &[[i32; 3]]) -> (IndexedMesh<f64>, bool) {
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
    (mesh, edges.values().any(|&count| count > 2))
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

#[path = "shell_orientation/part_1.rs"]
mod part_1;
#[path = "shell_orientation/part_2.rs"]
mod part_2;
