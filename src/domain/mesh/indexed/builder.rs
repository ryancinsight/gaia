//! `MeshBuilder`: the ergonomic front end for assembling an indexed mesh.

use super::IndexedMesh;
use crate::domain::core::index::{FaceId, VertexId};
use crate::domain::core::scalar::Scalar;
use crate::infrastructure::storage::face_store::FaceData;
use leto::geometry::Point3;

/// Ergonomic builder for constructing an [`IndexedMesh<T>`].
pub struct MeshBuilder<T: Scalar = f64> {
    mesh: IndexedMesh<T>,
    has_collapsed_faces: bool,
}

impl<T: Scalar> MeshBuilder<T> {
    /// Start building with default millifluidic tolerances.
    #[must_use]
    pub fn new() -> Self {
        Self {
            mesh: IndexedMesh::new(),
            has_collapsed_faces: false,
        }
    }

    /// Start building with a custom exact cell grid sizing.
    pub fn with_cell_size(cell_size: T) -> Self {
        Self {
            mesh: IndexedMesh::with_cell_size(cell_size),
            has_collapsed_faces: false,
        }
    }

    /// Add a vertex by position; returns its [`VertexId`].
    pub fn vertex(&mut self, pos: Point3<T>) -> VertexId {
        self.mesh.add_vertex_pos(pos)
    }

    /// Add a vertex from explicit coordinates; returns its [`VertexId`].
    pub fn vertex_xyz(&mut self, x: T, y: T, z: T) -> VertexId {
        self.vertex(Point3::new(x, y, z))
    }

    /// Add a vertex from a coordinate array; returns its [`VertexId`].
    pub fn vertex_array(&mut self, pos: [T; 3]) -> VertexId {
        let [x, y, z] = pos;
        self.vertex_xyz(x, y, z)
    }

    /// Add a triangle from three vertex IDs, returning its provisional face ID.
    ///
    /// A repeated vertex ID can result from position welding. Such faces are
    /// discarded by [`Self::build`], so later provisional face IDs may change.
    /// Use [`Self::build_with_face_remap`] if you retain these IDs, or use
    /// [`Self::try_triangle`] exclusively to receive final IDs at insertion.
    pub fn triangle(&mut self, v0: VertexId, v1: VertexId, v2: VertexId) -> FaceId {
        self.has_collapsed_faces |= FaceData::untagged(v0, v1, v2).is_degenerate();
        self.mesh.add_face(v0, v1, v2)
    }

    /// Add a triangle unless welding collapsed two or more of its vertex IDs.
    ///
    /// Returns `None` without inserting a face when IDs repeat. When all
    /// faces are inserted through this method or the soup methods, returned
    /// face IDs are final; mixing in [`Self::triangle`] can require remapping.
    pub fn try_triangle(&mut self, v0: VertexId, v1: VertexId, v2: VertexId) -> Option<FaceId> {
        if FaceData::untagged(v0, v1, v2).is_degenerate() {
            return None;
        }
        Some(self.mesh.add_face(v0, v1, v2))
    }

    /// Add raw triangle soup — each triple is `(p0, p1, p2)`.
    /// Faces collapsed by welding are not inserted.
    pub fn add_triangle_soup(&mut self, triangles: &[(Point3<T>, Point3<T>, Point3<T>)]) {
        for (a, b, c) in triangles {
            let va = self.mesh.add_vertex_pos(*a);
            let vb = self.mesh.add_vertex_pos(*b);
            let vc = self.mesh.add_vertex_pos(*c);
            let _ = self.try_triangle(va, vb, vc);
        }
    }

    /// Add raw triangle soup from coordinate arrays; each triple is `(p0, p1, p2)`.
    /// Faces collapsed by welding are not inserted.
    pub fn add_triangle_soup_arrays(&mut self, triangles: &[([T; 3], [T; 3], [T; 3])]) {
        for &(a, b, c) in triangles {
            let va = self.vertex_array(a);
            let vb = self.vertex_array(b);
            let vc = self.vertex_array(c);
            let _ = self.try_triangle(va, vb, vc);
        }
    }

    /// Finalise: discard repeated-ID faces, build edges and return the mesh.
    ///
    /// Surviving faces retain their insertion order. If you retained provisional
    /// face IDs from [`Self::triangle`], use [`Self::build_with_face_remap`].
    pub fn build(mut self) -> IndexedMesh<T> {
        if self.has_collapsed_faces {
            self.mesh.faces.retain(|face| !face.is_degenerate());
        }
        self.mesh.rebuild_edges();
        self.mesh
    }

    /// Finalise the mesh and map each stored provisional face ID to its final
    /// ID, or `None` for a face discarded because vertex IDs repeat.
    ///
    /// The map is indexed by the provisional [`FaceId::as_usize`]. Soup and
    /// checked insertions that were rejected did not receive provisional IDs.
    pub fn build_with_face_remap(self) -> (IndexedMesh<T>, Vec<Option<FaceId>>) {
        let mut next = 0;
        let remap = self
            .mesh
            .faces
            .iter()
            .map(|face| {
                if face.is_degenerate() {
                    None
                } else {
                    let id = FaceId::from_usize(next);
                    next += 1;
                    Some(id)
                }
            })
            .collect();
        (self.build(), remap)
    }
}

impl<T: Scalar> Default for MeshBuilder<T> {
    fn default() -> Self {
        Self::new()
    }
}
