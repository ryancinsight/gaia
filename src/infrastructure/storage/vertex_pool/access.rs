//! Indexed and sequential vertex access.
use super::{Point3, Scalar, Vector3, VertexData, VertexId, VertexPool};

impl<T: Scalar> VertexPool<T> {
    /// Get vertex data by ID.
    #[inline]
    pub fn get(&self, id: VertexId) -> &VertexData<T> {
        &self.vertices[id.as_usize()]
    }

    /// Get vertex data mutably by ID.
    #[inline]
    pub fn get_mut(&mut self, id: VertexId) -> &mut VertexData<T> {
        &mut self.vertices[id.as_usize()]
    }

    /// Get vertex position by ID.
    #[must_use]
    #[inline]
    pub fn position(&self, id: VertexId) -> &Point3<T> {
        &self.vertices[id.as_usize()].position
    }

    /// Get vertex normal by ID.
    #[must_use]
    #[inline]
    pub fn normal(&self, id: VertexId) -> &Vector3<T> {
        &self.vertices[id.as_usize()].normal
    }

    /// Set vertex normal by ID.
    #[inline]
    pub fn set_normal(&mut self, id: VertexId, normal: Vector3<T>) {
        self.vertices[id.as_usize()].normal = normal;
    }

    /// Set vertex normal by raw index (for bulk updates).
    #[inline]
    pub fn set_normal_by_index(&mut self, index: usize, normal: Vector3<T>) {
        self.vertices[index].normal = normal;
    }

    /// Iterate over all (id, data) pairs.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (VertexId, &VertexData<T>)> {
        self.vertices
            .iter()
            .enumerate()
            .map(|(i, v)| (VertexId::from_usize(i), v))
    }

    /// Iterate over all vertex positions.
    #[inline]
    pub fn positions(&self) -> impl Iterator<Item = &Point3<T>> {
        self.vertices.iter().map(|v| &v.position)
    }
}
