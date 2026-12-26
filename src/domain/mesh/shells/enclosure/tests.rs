use super::super::measured_shells;
use super::super::rays::{winding_without, Probe, Surface};
use super::{cap, cavity_walls};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::primitives::{GeodesicSphere, PrimitiveMesh};
use crate::domain::mesh::IndexedMesh;

/// Adds a prism along `axis` over the polygon through `corners` at its end.
fn add_prism(mesh: &mut IndexedMesh<f64>, corners: &[Point3r], axis: Vector3r) {
    let count = corners.len();
    let ids: Vec<_> = [Vector3r::zeros(), axis]
        .iter()
        .flat_map(|&shift| corners.iter().map(move |&corner| corner + shift))
        .map(|corner| mesh.add_vertex_unique(corner, Vector3r::zeros()))
        .collect();
    for this in 0..count {
        let next = (this + 1) % count;
        mesh.add_face(ids[this], ids[next], ids[count + next]);
        mesh.add_face(ids[this], ids[count + next], ids[count + this]);
        if this > 0 && next > 0 {
            mesh.add_face(ids[0], ids[next], ids[this]);
            mesh.add_face(ids[count], ids[count + this], ids[count + next]);
        }
    }
}

/// 24 x 24 rods of 12 sides, 1 apart and 0.76 thick, in an oblique direction so
/// that the boxes of most are almost the same. Lengths by `length`.
fn bundle(length: impl Fn(usize) -> f64) -> IndexedMesh<f64> {
    let axes = [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]].map(Vector3r::from);
    let mut mesh = IndexedMesh::new();
    for rod in 0..24 * 24 {
        let length = length(rod);
        let [column, row] = [rod % 24, rod / 24].map(|place| place as f64);
        let end: Vec<Point3r> = (0..12)
            .map(|side| {
                let (sin, cos) = (f64::from(side) * std::f64::consts::TAU / 12.0).sin_cos();
                Point3r::origin()
                    + axes[0] * (column + 0.38 * cos)
                    + axes[1] * (row + 0.38 * sin)
                    + axes[2] * (-0.5 * length)
            })
            .collect();
        add_prism(&mut mesh, &end, axes[2] * length);
    }
    mesh
}

/// Whether each shell is the wall of a cavity, and the comparisons per face.
fn walls_and_work(mesh: &IndexedMesh<f64>) -> (Vec<bool>, f64) {
    let faces = mesh.faces.as_slice();
    let (shells, shapes) = measured_shells(&mesh.vertices, faces);
    let (walls, compared) = cavity_walls(&mesh.vertices, faces, &shells, &shapes);
    (walls, compared as f64 / faces.len() as f64)
}

/// The boxes of all rods overlap, and those of short ones are in those of long
/// ones by the thousand. Comparing all pairs would take 288 points per face.
#[test]
fn rods_side_by_side_are_not_compared() {
    let (walls, work) = walls_and_work(&bundle(|_| 200.0));
    assert_eq!(walls, [false; 576]);
    assert!(work <= 0.0, "{work}");

    let (walls, work) = walls_and_work(&bundle(|rod| 100.0 + (rod * 7 % 576) as f64));
    assert_eq!(walls, [false; 576]);
    assert!(work < 1.0, "{work}");
}

/// Every box is inside all larger ones. It is enough to compare it with the
/// next, at 18 points and 12 faces per box of 12. All pairs would be 250.
#[test]
fn nested_boxes_are_compared_with_the_next_one() {
    let mut mesh = IndexedMesh::new();
    for depth in 0..500 {
        let half = 1000.0 - f64::from(depth);
        let end = [(-half, -half), (half, -half), (half, half), (-half, half)]
            .map(|(x, y)| Point3r::new(x, y, -half));
        add_prism(&mut mesh, &end, Vector3r::new(0.0, 0.0, 2.0 * half));
    }
    let (walls, work) = walls_and_work(&mesh);
    assert!(walls
        .iter()
        .enumerate()
        .all(|(depth, &wall)| wall == (depth % 2 == 1)));
    assert!(work <= 20.0, "{work}");
}

/// The winding number of an open surface by way of what closes it, against the
/// sum of the solid angles of all its faces. Some of the points are on the
/// triangles of the cap or on their edges and corners.
#[test]
fn winding_number_does_not_need_the_faces() {
    let sphere = GeodesicSphere {
        radius: 1.0,
        center: Point3r::origin(),
        frequency: 4,
    }
    .build()
    .expect("sphere builds");
    let faces = sphere.faces.as_slice();
    // Three holes, one of them of several faces around a vertex.
    let around = faces[100].vertices[0];
    let members: Vec<u32> = (0_u32..)
        .zip(faces)
        .filter(|(index, face)| ![7, 200].contains(index) && !face.vertices.contains(&around))
        .map(|(index, _)| index)
        .collect();
    // Every third face counts the other way, and is wound the other way.
    let mut faces = faces.to_vec();
    let agrees: Vec<bool> = (0..faces.len()).map(|index| index % 3 != 0).collect();
    for (face, _) in faces
        .iter_mut()
        .zip(&agrees)
        .filter(|(_, agrees)| !**agrees)
    {
        face.flip();
    }
    let surface = Surface {
        vertices: &sphere.vertices,
        faces: &faces,
        agrees: &agrees,
        members: &members,
    };
    let cap = cap(&surface);
    assert!(!cap.is_empty() && cap.len() < 12, "{}", cap.len());

    let grid = (0..343).map(|index| {
        [index % 7, index / 7 % 7, index / 49].map(|step| f64::from(step) * 0.375 - 1.125)
    });
    let on_cap = cap
        .iter()
        .map(|[a, b, c]| [0, 1, 2].map(|axis| 0.25 * a[axis] + 0.25 * b[axis] + 0.5 * c[axis]));
    let (mut inside, mut between) = (0, 0);
    for [x, y, z] in grid.chain(on_cap) {
        let point = Point3r::new(x, y, z);
        let mut probes = [Probe::new(point, 0, 0, 0.0)];
        surface.cast(0, &mut probes);
        let winding = winding_without(&cap, &probes[0]);

        let expected: f64 = members
            .iter()
            .map(|&face| {
                let [a, b, c] = surface.corners(face).map(|corner| corner - point);
                let lengths = [a, b, c].map(Vector3r::norm);
                let below = lengths[0] * lengths[1] * lengths[2]
                    + a.dot(b) * lengths[2]
                    + b.dot(c) * lengths[0]
                    + c.dot(a) * lengths[1];
                let angle = 2.0 * a.dot(b.cross(c)).atan2(below);
                if agrees[face as usize] {
                    angle
                } else {
                    -angle
                }
            })
            .sum::<f64>()
            / (4.0 * std::f64::consts::PI);
        assert!(
            (winding - expected).abs() < 1e-9,
            "{winding} {expected} at {point:?}"
        );
        inside += usize::from(expected > 0.9);
        between += usize::from((0.1..0.9).contains(&expected));
    }
    assert!(inside > 50 && between > 5, "{inside} {between}");
}
