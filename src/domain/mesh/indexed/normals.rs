//! Vertex-normal recomputation from the current face winding.

use super::IndexedMesh;
use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::scalar::Scalar;
use crate::domain::geometry::normal::triangle_cross;
use leto::geometry::Vector3;

/// How the normals of the faces around a vertex combine into its normal.
///
/// Every variant follows the face winding: a consistently outward-wound
/// closed mesh gets outward vertex normals.
///
/// | Variant | Weight of face `f` at vertex `v` | Notes |
/// |---------|-----------------------------------|-------|
/// | [`Uniform`](Self::Uniform) | 1 (unit face normal) | historic [`IndexedMesh::recompute_normals`] |
/// | [`Area`](Self::Area) | area of `f` | `vtkPolyDataNormals`-style accumulation of `(b − a) × (c − a)` |
/// | [`Angle`](Self::Angle) | interior angle of `f` at `v` | Thürmer & Wüthrich (1998) |
///
/// `Angle` is the default: it is the only one of the three that does not
/// change when a face around `v` is split into several, so it does not depend
/// on how the surface happens to be triangulated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NormalWeighting {
    /// Equal weight per incident face.
    Uniform,
    /// Weight proportional to the incident face's area.
    Area,
    /// Weight equal to the incident face's interior angle at the vertex.
    #[default]
    Angle,
}

impl<T: Scalar> IndexedMesh<T> {
    // ── Normal Recomputation ──────────────────────────────────

    /// Recompute all vertex normals from face geometry with equal weights.
    ///
    /// After CSG operations, face winding may have changed, but the vertex
    /// normals stored in the pool are the original normals. This method
    /// recalculates normals based on the current face winding, averaging the
    /// unit normals of all non-degenerate faces that share each vertex.
    ///
    /// Equivalent to
    /// [`recompute_normals_weighted(NormalWeighting::Uniform)`](Self::recompute_normals_weighted).
    ///
    /// # Panics
    /// Panics on invalid vertex references or unavailable normal storage.
    pub fn recompute_normals(&mut self) {
        self.recompute_normals_weighted(NormalWeighting::Uniform);
    }

    /// Recompute all vertex normals from face geometry with the given weighting.
    ///
    /// Degenerate faces, as told by [`triangle_cross`] from their shape and not
    /// from their size, contribute nothing. A vertex whose weighted sum is
    /// exactly zero or not finite — no incident face, or contributions that
    /// cancel — keeps its stored normal. The test is scale-free: any non-zero
    /// sum has a direction, however small the mesh or its angles.
    ///
    /// # Example
    ///
    /// ```
    /// use gaia::domain::mesh::indexed::NormalWeighting;
    /// use gaia::IndexedMesh;
    /// use leto::geometry::{Point3, Vector3};
    ///
    /// let mut mesh = IndexedMesh::<f64>::new();
    /// let a = mesh.add_vertex_pos(Point3::new(0.0, 0.0, 0.0));
    /// let b = mesh.add_vertex_pos(Point3::new(1.0, 0.0, 0.0));
    /// let c = mesh.add_vertex_pos(Point3::new(0.0, 1.0, 0.0));
    /// mesh.add_face(a, b, c);
    /// mesh.recompute_normals_weighted(NormalWeighting::Angle);
    /// assert_eq!(*mesh.vertices.normal(a), Vector3::new(0.0, 0.0, 1.0));
    /// ```
    ///
    /// # Panics
    /// Panics on invalid vertex references or unavailable normal storage.
    /// Use [`Self::vertex_normals`] for fallible evaluation.
    pub fn recompute_normals_weighted(&mut self, weighting: NormalWeighting) {
        let normals = self
            .vertex_normals(weighting)
            .expect("valid mesh with addressable normal storage");
        for (index, normal) in normals.into_iter().enumerate() {
            self.vertices.set_normal_by_index(index, normal);
        }
    }

    /// Compute weighted normals in dense vertex order without changing the mesh.
    ///
    /// The result buffer doubles as the accumulator. A contribution is a unit
    /// face normal scaled by one, twice the area or the corner angle. The
    /// common factor two cancels during normalization. Vertices without a
    /// finite nonzero sum retain their stored normal, including isolated
    /// vertices and vertices whose incident contributions cancel.
    ///
    /// # Errors
    /// Returns [`MeshError::InvalidVertexRef`] for an out-of-range face corner
    /// or [`MeshError::Other`] if the output buffer cannot be reserved.
    pub fn vertex_normals(&self, weighting: NormalWeighting) -> MeshResult<Vec<Vector3<T>>> {
        self.validate_vertex_references()?;
        let mut sums = Vec::new();
        sums.try_reserve_exact(self.vertex_count())
            .map_err(|_| MeshError::Other("cannot reserve vertex normals".into()))?;
        sums.resize(self.vertex_count(), Vector3::<T>::zeros());

        for face in self.faces.iter() {
            let [ia, ib, ic] = face.vertices;
            let a = *self.vertices.position(ia);
            let b = *self.vertices.position(ib);
            let c = *self.vertices.position(ic);
            let Some((cross, twice_area)) = triangle_cross(&a, &b, &c) else {
                continue;
            };
            match weighting {
                NormalWeighting::Uniform => {
                    let unit = cross / twice_area;
                    for v in face.vertices {
                        sums[v.as_usize()] += unit;
                    }
                }
                NormalWeighting::Area => {
                    for v in face.vertices {
                        sums[v.as_usize()] += cross;
                    }
                }
                NormalWeighting::Angle => {
                    let unit = cross / twice_area;
                    let corners = [(ia, a, b, c), (ib, b, c, a), (ic, c, a, b)];
                    for (vertex, apex, next, prev) in corners {
                        let to_next = next - apex;
                        let to_prev = prev - apex;
                        // atan2(|u × w|, u · w) is accurate for every angle,
                        // unlike acos of a normalised dot product near 0 and π.
                        let angle = to_next.cross(to_prev).norm().atan2(to_next.dot(to_prev));
                        sums[vertex.as_usize()] += unit * angle;
                    }
                }
            }
        }

        let zero = <T as eunomia::NumericElement>::ZERO;
        for (sum, (_, vertex)) in sums.iter_mut().zip(self.vertices.iter()) {
            let len = sum.norm();
            *sum = if len > zero && <T as eunomia::NumericElement>::is_finite(len) {
                *sum / len
            } else {
                vertex.normal
            };
        }
        Ok(sums)
    }
}

#[cfg(test)]
mod tests;
