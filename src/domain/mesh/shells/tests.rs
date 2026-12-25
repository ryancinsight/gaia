use super::{face_windings, EdgeTable, FaceWinding, Shells};
use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::Point3r;
use crate::domain::mesh::IndexedMesh;
use crate::infrastructure::storage::face_store::FaceData;

const TETRAHEDRON: [[u32; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

fn face([a, b, c]: [u32; 3]) -> FaceData {
    FaceData::untagged(VertexId::new(a), VertexId::new(b), VertexId::new(c))
}

/// Two tetrahedra on either side of the shared edge `(0, 1)`, one of them with
/// a face missing, and a collapsed face.
#[test]
fn an_edge_of_four_faces_joins_no_shells() {
    let mut faces: Vec<FaceData> = TETRAHEDRON.map(face).to_vec();
    faces.push(face([2, 2, 3]));
    let second = |corner: u32| if corner < 2 { corner } else { corner + 2 };
    faces.extend(TETRAHEDRON.map(|corners| face(corners.map(second))));
    // The last face does not contain the shared edge.
    faces.pop();
    let edges = EdgeTable::build(6, &faces);
    let shells = Shells::collect(&faces, &edges);
    let sizes: Vec<usize> = shells.faces.iter().map(<[u32]>::len).collect();
    assert_eq!(sizes, [4, 3]);
    assert_eq!(shells.closed(&edges), [true, false]);
    assert!(shells.agrees.iter().all(|&agrees| agrees));

    faces[2].flip();
    let shells = Shells::collect(&faces, &EdgeTable::build(6, &faces));
    let disagreeing: Vec<usize> = (0..faces.len()).filter(|&f| !shells.agrees[f]).collect();
    assert_eq!(disagreeing, [2]);
}

/// A shell folded flat has no volume to tell its sides by.
#[test]
fn a_shell_without_volume_follows_its_majority() {
    let mut mesh = IndexedMesh::<f64>::new();
    // Corners of an oblique plane whose coordinates are not representable.
    let ids = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        .map(|(s, t)| mesh.add_vertex_pos(Point3r::new(0.3 * s, 0.1 * t, 0.7 * s + 0.9 * t)));
    for [a, b, c] in TETRAHEDRON {
        mesh.add_face(ids[a as usize], ids[b as usize], ids[c as usize]);
    }
    for flipped in 0..4 {
        let mut faces = mesh.faces.as_slice().to_vec();
        faces[flipped].flip();
        let windings = face_windings(&mesh.vertices, &faces);
        for (index, winding) in windings.into_iter().enumerate() {
            assert_eq!(winding == FaceWinding::Inward, index == flipped);
        }
    }
}
