//! Removal of the pieces of a result that are nothing but rounding.

use crate::application::csg::input_rounding::InputRounding;
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;
use crate::domain::topology::connectivity::connected_components;
use crate::domain::topology::AdjacencyGraph;
use crate::infrastructure::storage::face_store::{FaceData, FaceStore};

/// Size of a connected piece of a result.
#[derive(Clone, Copy, Default)]
struct Piece {
    /// Six times the volume enclosed. Means nothing for a piece with a rim.
    volume: f64,
    /// Twice the area.
    area: f64,
    /// Length of the edges that have a face on one side only.
    rim: f64,
}

impl Piece {
    /// Add a face. Volumes are relative to a corner of the piece, and not to an origin
    /// that may be far away.
    fn add(&mut self, mesh: &IndexedMesh, face: &FaceData, corner: &Point3r) {
        let [a, b, c]: [Vector3r; 3] = face
            .vertices
            .map(|vertex| *mesh.vertices.position(vertex) - *corner);
        self.volume += a.dot(b.cross(c));
        self.area += (b - a).cross(c - a).norm();
    }

    /// Whether moving the boundary of the piece by `distance` can leave nothing of it.
    ///
    /// To first order that changes the volume of a solid by at most the distance
    /// times its area, and the area of a sheet by the distance times its rim.
    fn is_within(self, distance: f64) -> bool {
        if self.rim > 0.0 {
            self.area <= 2.0 * distance * self.rim
        } else {
            self.volume.abs() <= 3.0 * distance * self.area
        }
    }
}

/// Whether a whole result is empty up to the rounding of the operands. A `sheet` has an
/// area and no volume.
pub(super) fn is_debris(mesh: &IndexedMesh, rounding: InputRounding, sheet: bool) -> bool {
    let Some(first) = mesh.faces.iter().next() else {
        return true;
    };
    let origin = *mesh.vertices.position(first.vertices[0]);
    let mut whole = Piece::default();
    for face in mesh.faces.iter() {
        whole.add(mesh, face, &origin);
    }
    if sheet {
        return whole.area == 0.0;
    }
    whole.is_within(rounding.distance())
}

/// Remove the pieces that are empty up to the rounding of the operands, and return
/// how many there were.
///
/// The size of a piece decides, relative to the rounding. How many faces it has only
/// says how finely it was meshed: a cube has twelve next to the thousands of a sphere,
/// and a square two.
pub(super) fn remove_debris(mesh: &mut IndexedMesh, rounding: InputRounding) -> usize {
    mesh.rebuild_edges();
    let edges = mesh.edges_ref().expect("invariant: edges are rebuilt");
    let adjacency = AdjacencyGraph::build(&mesh.faces, edges);
    let components = connected_components(&mesh.faces, &adjacency);

    let mut piece_of = vec![0_usize; mesh.faces.len()];
    let mut pieces = Vec::with_capacity(components.len());
    for component in &components {
        let mut piece = Piece::default();
        let origin = *mesh
            .vertices
            .position(mesh.faces.get(component[0]).vertices[0]);
        for &face in component {
            piece_of[face.as_usize()] = pieces.len();
            piece.add(mesh, mesh.faces.get(face), &origin);
        }
        pieces.push(piece);
    }
    for edge in edges.iter().filter(|edge| edge.is_boundary()) {
        let (from, to) = edge.vertices;
        let length = (mesh.vertices.position(to) - mesh.vertices.position(from)).norm();
        for face in &edge.faces {
            pieces[piece_of[face.as_usize()]].rim += length;
        }
    }

    let removed: Vec<bool> = pieces
        .iter()
        .map(|piece| piece.is_within(rounding.distance()))
        .collect();
    let count = removed.iter().filter(|&&removed| removed).count();
    if count == 0 {
        return 0;
    }
    tracing::warn!(
        "Boolean result: {count} of {} pieces were empty up to the rounding of the \
         operands and have been removed",
        pieces.len()
    );
    let kept: Vec<FaceData> = mesh
        .faces
        .iter()
        .zip(&piece_of)
        .filter(|&(_, &piece)| !removed[piece])
        .map(|(face, _)| *face)
        .collect();
    let mut faces = FaceStore::with_capacity(kept.len());
    for face in kept {
        faces.push(face);
    }
    mesh.faces = faces;
    mesh.rebuild_edges();
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The corners of a box of the given size at `x`, and its faces.
    fn add_box(mesh: &mut IndexedMesh, x: f64, [width, height, depth]: [f64; 3]) {
        let corner = [0, 1, 2, 3, 4, 5, 6, 7].map(|i: u32| {
            let along = |bit: u32, size: f64| if i >> bit & 1 == 1 { size } else { 0.0 };
            mesh.add_vertex_pos(Point3r::new(
                x + along(0, width),
                along(1, height),
                along(2, depth),
            ))
        });
        for [a, b, c, d] in [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ] {
            mesh.add_face(corner[a], corner[b], corner[c]);
            mesh.add_face(corner[a], corner[c], corner[d]);
        }
    }

    /// Coordinates are up to 16, which gives a rounding of `64 ε 16 = 2.3e-13`.
    #[test]
    fn size_decides_and_not_the_number_of_faces() {
        let rounding = InputRounding::of_coordinates_up_to(16.0);
        let mut mesh = IndexedMesh::with_cell_size(1e-15);
        add_box(&mut mesh, 0.0, [4.0, 4.0, 4.0]);
        add_box(&mut mesh, 8.0, [1e-3, 1e-3, 1e-3]);
        add_box(&mut mesh, 10.0, [1.0, 1.0, 1e-9]);
        assert_eq!(remove_debris(&mut mesh, rounding), 0);
        assert_eq!(mesh.face_count(), 36);

        add_box(&mut mesh, 12.0, [1.0, 1.0, 1e-13]);
        assert_eq!(remove_debris(&mut mesh, rounding), 1);
        assert_eq!(mesh.face_count(), 36);
    }

    #[test]
    fn a_single_triangle_is_kept_and_a_thread_is_not() {
        let rounding = InputRounding::of_coordinates_up_to(16.0);
        let mut mesh = IndexedMesh::with_cell_size(1e-15);
        for (x, height) in [(0.0, 1e-6), (8.0, 1e-13)] {
            let corners = [[x, 0.0], [x + 1.0, 0.0], [x, height]]
                .map(|[x, y]| mesh.add_vertex_pos(Point3r::new(x, y, 0.0)));
            mesh.add_face(corners[0], corners[1], corners[2]);
        }
        assert_eq!(remove_debris(&mut mesh, rounding), 1);
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.surface_area(), 0.5e-6);
    }
}
