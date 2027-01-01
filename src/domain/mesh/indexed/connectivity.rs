//! Validation for consumers indexing the dense vertex pool.
use super::{EdgeStore, IndexedMesh};
use crate::domain::core::{
    error::{MeshError, MeshResult},
    scalar::Scalar,
};

impl<T: Scalar> IndexedMesh<T> {
    // ── Edge / adjacency access ───────────────────────────────────────────

    /// Get (or lazily build) the edge store.
    ///
    /// # Panics
    ///
    /// Panics if `EdgeStore::from_face_store` fails to populate `self.edges`
    /// during the lazy rebuild path.
    pub fn edges(&mut self) -> &EdgeStore {
        if self.edges.is_none() {
            self.edges = Some(EdgeStore::from_face_store(&self.faces));
        }
        self.edges
            .as_ref()
            .expect("invariant: edges is Some after the if-branch sets it")
    }

    /// Force rebuild of edge adjacency.
    pub fn rebuild_edges(&mut self) {
        self.edges = Some(EdgeStore::from_face_store(&self.faces));
    }

    /// Immutable view of the edge store (may be stale).
    pub fn edges_ref(&self) -> Option<&EdgeStore> {
        self.edges.as_ref()
    }

    /// Validate every face corner before indexing or emitting geometry.
    pub(crate) fn validate_vertex_references(&self) -> MeshResult<()> {
        let count = self.vertex_count();
        for (face, data) in self.faces.iter_enumerated() {
            for vertex in data.vertices {
                if vertex.as_usize() >= count {
                    return Err(MeshError::InvalidVertexRef { face, vertex });
                }
            }
        }
        Ok(())
    }
}

impl super::UvAtlasLayout {
    /// Check face correspondence and vertex and texture indices before sampling or export.
    /// This checks connectivity only, not UV values, packing or image dimensions.
    ///
    /// # Errors
    /// Returns [`MeshError::InvalidVertexRef`] for invalid geometry or
    /// [`MeshError::Other`] for a mismatched face count or UV index.
    pub fn validate_for<T: Scalar>(&self, mesh: &IndexedMesh<T>) -> MeshResult<()> {
        mesh.validate_vertex_references()?;
        if self.face_uvs.len() != mesh.face_count() {
            return Err(MeshError::Other(format!(
                "UV face count ({}) does not match mesh face count ({})",
                self.face_uvs.len(),
                mesh.face_count()
            )));
        }
        let len = self.uvs.len();
        for (face, indices) in self.face_uvs.iter().enumerate() {
            if indices.iter().any(|&index| index >= len) {
                return Err(MeshError::Other(format!(
                    "UV index out of range on face {face} (uv count: {len})"
                )));
            }
        }

        Ok(())
    }
}
