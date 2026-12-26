//! Mesh repair utilities.

use crate::application::csg::arrangement::snap_round;
use crate::application::csg::arrangement::stitch;
use crate::domain::core::index::FaceId;
use crate::domain::geometry::normal::triangle_cross;
use crate::domain::topology::orientation;
use crate::infrastructure::storage::edge_store::EdgeStore;
use crate::infrastructure::storage::face_store::FaceStore;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Mesh repair operations.
pub struct MeshRepair;

impl MeshRepair {
    /// Fix inconsistent winding orientations.
    ///
    /// Returns the number of faces flipped.
    #[inline]
    #[must_use]
    pub fn fix_orientations(face_store: &mut FaceStore, edge_store: &EdgeStore) -> usize {
        orientation::fix_orientation(face_store, edge_store)
    }

    /// Find degenerate faces: those that name a vertex twice, and those with no
    /// normal by [`triangle_cross`].
    ///
    /// The second condition depends on the shape of a face and not on its size,
    /// so the result does not change with the unit of length. Returns the IDs
    /// of the faces to remove.
    #[must_use]
    pub fn remove_degenerate_faces(
        face_store: &FaceStore,
        vertex_pool: &VertexPool,
    ) -> Vec<FaceId> {
        let mut degenerate = Vec::new();

        for (fid, face) in face_store.iter_enumerated() {
            // Check for duplicate vertex references
            if face.vertices[0] == face.vertices[1]
                || face.vertices[1] == face.vertices[2]
                || face.vertices[2] == face.vertices[0]
            {
                degenerate.push(fid);
                continue;
            }

            let a = vertex_pool.position(face.vertices[0]);
            let b = vertex_pool.position(face.vertices[1]);
            let c = vertex_pool.position(face.vertices[2]);
            if triangle_cross(a, b, c).is_none() {
                degenerate.push(fid);
            }
        }

        degenerate
    }

    /// Apply bounded iterative snap-rounding and loop filling to reduce
    /// residual boundary edges without unbounded repair churn.
    ///
    /// Returns the number of repair passes that strictly reduced the boundary
    /// edge count.
    pub fn iterative_boundary_stitch(
        face_store: &mut FaceStore,
        vertex_pool: &VertexPool,
        max_passes: usize,
    ) -> usize {
        let mut boundary_edges = EdgeStore::from_face_store(face_store).boundary_edge_count();
        let mut improved_passes = 0usize;

        let mut repaired_faces = Vec::with_capacity(face_store.len());

        for _ in 0..max_passes {
            if boundary_edges == 0 {
                break;
            }

            repaired_faces.clear();
            repaired_faces.extend(face_store.iter().copied());

            snap_round::snap_round_tjunctions(&mut repaired_faces, vertex_pool);
            stitch::fill_boundary_loops(&mut repaired_faces, vertex_pool);

            let mut repaired_store = FaceStore::with_capacity(repaired_faces.len());
            for &face in &repaired_faces {
                repaired_store.push(face);
            }

            let next_boundary_edges =
                EdgeStore::from_face_store(&repaired_store).boundary_edge_count();
            if next_boundary_edges >= boundary_edges {
                break;
            }

            *face_store = repaired_store;
            boundary_edges = next_boundary_edges;
            improved_passes += 1;
        }

        improved_passes
    }
}
