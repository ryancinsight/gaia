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

/// Two tetrahedra, the small one outside on the slanted face of the large one.
/// The centre of the face in contact is `(4/3, 2, 20/3)`, which rounds to the
/// inner side of that plane. Volumes 1000/6 and 5/6.
#[test]
fn a_body_resting_on_another_is_not_a_cavity() {
    let large = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
    ];
    let small = [
        [1.0, 2.0, 7.0],
        [2.0, 1.0, 7.0],
        [1.0, 3.0, 6.0],
        [5.0, 5.0, 5.0],
    ];
    let mut mesh = IndexedMesh::<f64>::new();
    add_shell(&mut mesh, &large, &TETRAHEDRON);
    add_shell(&mut mesh, &small, &TETRAHEDRON);
    assert_eq!(mesh.signed_volume(), 167.5);
    assert_oriented(&mesh);
    mesh.orient_outward();
    assert_eq!(mesh.signed_volume(), 167.5);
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

#[test]
fn bodies_in_contact_keep_their_winding() {
    for contact in [
        Contact::InGroove,
        Contact::BetweenWalls,
        Contact::InCavity,
        Contact::InCavityCorner,
        Contact::Twice,
    ] {
        for rotated in [false, true] {
            contacts_are_kept::<f64>(contact, rotated, None);
            contacts_are_kept::<f32>(contact, rotated, None);
            contacts_are_kept::<f64>(contact, rotated, Some(4));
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

/// A pin of many sides cuts into the wall of a hole with few, by up to 0.19 of
/// its radius for five. Only its ends, which are flush or set back, are clear of
/// the block. They have the smallest and the last faces, and for a long pin a
/// hundredth of its area.
#[test]
fn pins_in_blind_holes_are_not_cavities() {
    let mut state = 0x0f1e_2d3c_4b5a_6978;
    for round in 0..240 {
        let choose = |state: &mut u64, from: &[usize]| {
            let index = next_random(state) % from.len() as u64;
            from[usize::try_from(index).expect("small")]
        };
        let hole_sides = choose(&mut state, &[5, 6, 8, 12, 24]);
        let pin_sides = choose(&mut state, &[5, 8, 16, 48, 96]);
        let length = [0.05, 0.3, 1.0, 1.5, 3.0, 10.0, 40.0][round % 7];
        let set_back = [0.0, 0.0, 0.1 * length][round % 3];
        let block = turned_solid(
            hole_sides,
            random_decimal(&mut state, 0.0, 1.0),
            &[
                [0.0, -1.0],
                [3.0, -1.0],
                [3.0, length],
                [1.0, length],
                [1.0, 0.0],
                [0.0, 0.0],
            ],
        );
        let top = length - set_back;
        let mut profile = vec![[0.0, 0.0], [1.0, 0.0]];
        let rings = choose(&mut state, &[1, 4]);
        profile.extend((1..=rings).map(|ring| [1.0, top * ring as f64 / rings as f64]));
        profile.push([0.0, top]);
        let pin = turned_solid(pin_sides, random_decimal(&mut state, 0.0, 1.0), &profile);
        let context = format!("{pin_sides} in {hole_sides}, length {length}, {set_back} back");
        // A disc is not twice as far off the floor of the hole as it cuts in. It
        // may be a plug then, so only if both face the same way can it be told.
        let masks = &MASKS[..if length < 0.5 { 2 } else { 3 }];
        let shells = [block, pin];
        let mut mesh = IndexedMesh::<f64>::new();
        add_turned(&mut mesh, &shells, &mut state);
        assert_kept_and_repaired(&mut mesh, masks, &context);
        let mut mesh = IndexedMesh::<f32>::new();
        add_turned(&mut mesh, &shells, &mut state);
        assert_kept_and_repaired(&mut mesh, masks, &context);
    }
}

/// Two copies of a hollow body. Each wall is inside both of them, but it is a
/// cavity in both and not a body within a cavity.
#[test]
fn copies_of_a_hollow_body_stay_hollow() {
    let mut mesh = IndexedMesh::<f64>::new();
    for _ in 0..2 {
        add_box(&mut mesh, [0.1; 3], [3.0, 4.0, 5.0]);
        add_box(&mut mesh, [0.7; 3], [1.0, 2.0, 3.0]);
        let cavity = mesh.face_count() - 12;
        for face in mesh.faces.iter_mut().skip(cavity) {
            face.flip();
        }
    }
    let expected = windings(&mesh);
    for mask in [0, u64::MAX] {
        flip_by_mask(&mut mesh, mask);
        mesh.orient_outward();
        assert_windings(&mesh, &expected, "copies");
    }
}

/// Far out in `f32` the cavity is a thousand steps wide. The points that tell
/// that it is inside are off the skin by more than that.
#[test]
fn small_cavities_far_out_are_repaired() {
    for size in [0.25, 0.0625, 0.015_625] {
        let mut mesh = IndexedMesh::<f32>::new();
        add_box(&mut mesh, [1000.0; 3], [4.0; 3]);
        add_box(&mut mesh, [1001.5; 3], [size; 3]);
        for face in mesh.faces.iter_mut().skip(12) {
            face.flip();
        }
        assert_kept_and_repaired(&mut mesh, &MASKS, &format!("cavity of {size}"));
    }
}

/// Walls down to a few units in the last place, all around.
#[test]
fn thin_walls_have_an_inside() {
    let mut state = 0x7654_3210_fedc_ba98;
    for wall in [1e-2, 1e-4, 1e-7, 1e-12] {
        let profile = |inset: f64| {
            (0..=12)
                .map(|ring| {
                    let angle = std::f64::consts::PI * f64::from(ring) / 12.0;
                    [(1.0 - inset) * angle.sin(), -(1.0 - inset) * angle.cos()]
                })
                .collect::<Vec<_>>()
        };
        let skin = turned_solid(24, 0.0, &profile(0.0));
        let (corners, faces) = turned_solid(24, 0.0, &profile(wall));
        let cavity = (corners, faces.iter().map(|&[a, b, c]| [a, c, b]).collect());
        let mut mesh = IndexedMesh::<f64>::new();
        add_turned(&mut mesh, &[skin, cavity], &mut state);
        assert_kept_and_repaired(&mut mesh, &MASKS, &format!("wall of {wall}"));
    }
}

/// The wall of a cavity and the plug that fills it lie at the same place. The
/// only sign of which is which is that they face opposite ways, so both stay.
#[test]
fn a_filled_cavity_stays_as_it_is() {
    let mut mesh = IndexedMesh::<f64>::new();
    add_box(&mut mesh, [0.0; 3], [10.0; 3]);
    add_box(&mut mesh, [1.1, 2.3, 3.7], [4.0; 3]);
    for face in mesh.faces.iter_mut().skip(12) {
        face.flip();
    }
    add_box(&mut mesh, [1.1, 2.3, 3.7], [4.0; 3]);
    let expected = windings(&mesh);
    mesh.orient_outward();
    assert_windings(&mesh, &expected, "plug");
    assert!(analyze_normals(&mesh).all_outward());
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

/// Random solids on a grid, with cavities, handles, separate bodies, bodies
/// within cavities, and shells that share vertices or edges. The cells tell
/// which side of each face is solid. All coordinates are small integers, so
/// every probe of the enclosure test runs along faces and through edges.
#[test]
fn polycubes_are_oriented_like_their_cells() {
    const SIZE: i32 = 5;
    let mut state = 0x0123_4567_89ab_cdef;
    let (mut hollow, mut cut) = (0, 0);
    for round in 0..300 {
        // A block without a few cells has cavities; one with half of them has
        // sheets that meet at edges.
        let removed = if round % 2 == 0 {
            2 + next_random(&mut state) % 12
        } else {
            50 + next_random(&mut state) % 40
        };
        let mut cells: Vec<[i32; 3]> = (0..SIZE.pow(3))
            .map(|index| [index % SIZE, index / SIZE % SIZE, index / SIZE / SIZE])
            .collect();
        for _ in 0..removed {
            let index = next_random(&mut state) % cells.len() as u64;
            cells.swap_remove(usize::try_from(index).expect("below 125"));
        }
        let (mesh, touches_along_edges) = polycube(&cells);
        cut += usize::from(touches_along_edges);
        let volume = f64::from(u8::try_from(cells.len()).expect("below 125"));
        assert_eq!(mesh.signed_volume(), volume);
        let expected = windings(&mesh);
        assert!(analyze_normals(&mesh).all_outward(), "{cells:?}");

        for mask in [u64::MAX, next_random(&mut state)] {
            let mut repaired = mesh.clone();
            flip_by_mask(&mut repaired, mask);
            repaired.orient_outward();
            assert_windings(&repaired, &expected, &format!("{cells:?}"));
        }

        let mut alone = mesh;
        hollow += usize::from(alone.retain_largest_component() > 0);
    }
    assert!(hollow > 100 && cut > 200, "{hollow} {cut}");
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

/// Two boxes with one face in common, both copies of which are kept on the same
/// four vertices. Each copy points into the other box, and nothing tells which
/// belongs to which, so only the volume can be checked: 1 + 1.
#[test]
fn boxes_glued_on_a_face_are_repaired() {
    let mut mesh = IndexedMesh::<f64>::new();
    let corners: Vec<[f64; 3]> = (0..12)
        .map(|corner| [corner % 3, corner / 3 % 2, corner / 6].map(f64::from))
        .collect();
    let faces: Vec<[usize; 3]> = [0, 1]
        .into_iter()
        .flat_map(|x| {
            BOX.map(|face| face.map(|bits| x + (bits & 1) + 3 * (bits >> 1 & 1) + 6 * (bits >> 2)))
        })
        .collect();
    add_shell(&mut mesh, &corners, &faces);
    let expected = windings(&mesh);
    mesh.orient_outward();
    assert_windings(&mesh, &expected, "glued");
    assert_eq!(mesh.signed_volume(), 2.0);
    mesh.flip_faces();
    mesh.orient_outward();
    assert_eq!(mesh.signed_volume(), 2.0);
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

/// Three million units out the cube is four units in the last place wide, and
/// its corners are exact. The scales are those whose cubes leave the range.
#[test]
fn far_and_tiny_and_huge_shells_are_repaired() {
    fn assert_repaired<T: Scalar>(low: f64, size: f64) {
        let mut mesh = IndexedMesh::<T>::new();
        add_box(&mut mesh, [low; 3], [size; 3]);
        let expected = windings(&mesh);
        mesh.flip_faces();
        mesh.orient_outward();
        assert_windings(&mesh, &expected, &format!("{size} at {low}"));
    }
    for low in [1e6, 3e6, 8e6] {
        assert_repaired::<f32>(low, 1.0);
        assert_repaired::<f32>(-low, 1.0);
    }
    for size in [1e-160, 1e-110, 1e110, 1e160] {
        assert_repaired::<f64>(0.0, size);
    }
    for size in [1e-30, 1e30] {
        assert_repaired::<f32>(0.0, size);
    }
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
