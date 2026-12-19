//! What a draw reads: triangles, from an [`IndexedMesh`] or from borrowed
//! slices.
//!
//! The renderer is generic over [`TriangleSource`], so a host that already
//! holds positions and triangle indices in its own arrays — an imaging viewer
//! with a VTK poly-data mesh, a simulation with a surface extracted into flat
//! buffers — renders them through [`TriangleSoup`] without copying or welding
//! them into an [`IndexedMesh`] first. Each source is a monomorphised visit, so
//! neither path pays for the other.

use thiserror::Error as ThisError;

use crate::domain::core::scalar::{Point3r, Real, Vector3r};
use crate::domain::mesh::indexed::IndexedMesh;

/// One triangle as the renderer reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceTriangle {
    /// The three corners' vertex indices, below
    /// [`TriangleSource::vertex_count`].
    ///
    /// A draw that lights vertices (Gouraud) uses them as cache keys, so a
    /// vertex shared by several faces is lit once per draw. A source without
    /// shared vertices may number every corner on its own; an index at or past
    /// the vertex count is lit per face instead of cached.
    pub vertices: [usize; 3],
    /// The three corners, in winding order. Counter-clockwise seen from the
    /// front.
    pub positions: [Point3r; 3],
    /// The corners' vertex normals, if the source has any. A zero or
    /// non-finite normal means "none for this vertex" and falls back to the
    /// face normal.
    pub normals: Option<[Vector3r; 3]>,
}

/// A collection of triangles the renderer can draw.
pub trait TriangleSource {
    /// How many vertices the triangles index into: one past the largest
    /// [`SourceTriangle::vertices`] entry a cache needs to hold.
    fn vertex_count(&self) -> usize;

    /// Call `visit` once per triangle, in order.
    ///
    /// `WITH_NORMALS` says whether the draw reads vertex normals. When it is
    /// `false` a source should leave [`SourceTriangle::normals`] as `None` and
    /// skip reading them, so flat shading does not pay for normal loads. It is
    /// a const parameter so each case compiles to its own loop with no
    /// per-face test.
    fn visit_triangles<const WITH_NORMALS: bool, F: FnMut(&SourceTriangle)>(&self, visit: F);
}

impl TriangleSource for IndexedMesh<Real> {
    fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Vertex normals are read from the vertex pool; a vertex added by
    /// position only carries a zero normal and so uses the face normal.
    fn visit_triangles<const WITH_NORMALS: bool, F: FnMut(&SourceTriangle)>(&self, mut visit: F) {
        for face in self.faces.as_slice() {
            let [a, b, c] = face.vertices;
            visit(&SourceTriangle {
                vertices: [a.as_usize(), b.as_usize(), c.as_usize()],
                positions: [
                    *self.vertices.position(a),
                    *self.vertices.position(b),
                    *self.vertices.position(c),
                ],
                normals: WITH_NORMALS.then(|| {
                    [
                        *self.vertices.normal(a),
                        *self.vertices.normal(b),
                        *self.vertices.normal(c),
                    ]
                }),
            });
        }
    }
}

/// A coordinate triple a [`TriangleSoup`] can read.
pub trait SoupPosition: Copy {
    /// Widen to the renderer's scalar.
    fn to_vector(self) -> Vector3r;
}

impl SoupPosition for [f32; 3] {
    #[inline]
    fn to_vector(self) -> Vector3r {
        Vector3r::new(f64::from(self[0]), f64::from(self[1]), f64::from(self[2]))
    }
}

impl SoupPosition for [f64; 3] {
    #[inline]
    fn to_vector(self) -> Vector3r {
        Vector3r::new(self[0], self[1], self[2])
    }
}

impl SoupPosition for Point3r {
    #[inline]
    fn to_vector(self) -> Vector3r {
        *self.coords()
    }
}

impl SoupPosition for Vector3r {
    #[inline]
    fn to_vector(self) -> Vector3r {
        self
    }
}

/// Why a [`TriangleSoup`] was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ThisError)]
pub enum TriangleSoupError {
    /// A triangle names a vertex past the end of the positions.
    #[error("triangle {triangle} names vertex {index}, but there are {vertices} vertices")]
    IndexOutOfRange {
        /// The offending triangle.
        triangle: usize,
        /// The out-of-range index.
        index: u32,
        /// How many positions there are.
        vertices: usize,
    },
    /// The normals array does not have one normal per position.
    #[error("{normals} normals for {vertices} vertices")]
    NormalCountMismatch {
        /// How many normals were supplied.
        normals: usize,
        /// How many positions there are.
        vertices: usize,
    },
}

/// Borrowed positions, triangle indices, and optional per-vertex normals.
///
/// Indices are validated once, at construction, so the draw loop indexes
/// without per-face checks and without a failure path. Nothing is copied.
/// Positions and normals may use different element types (`Point3r`
/// positions with `Vector3r` normals, or `f32` positions with `f64` normals).
#[derive(Debug, Clone, Copy)]
pub struct TriangleSoup<'a, P: SoupPosition, N: SoupPosition = P> {
    positions: &'a [P],
    triangles: &'a [[u32; 3]],
    normals: Option<&'a [N]>,
}

impl<'a, P: SoupPosition> TriangleSoup<'a, P> {
    /// Borrow `positions` and `triangles`.
    ///
    /// A flat index buffer of whole triangles converts with
    /// [`slice::as_chunks`], and so does the value array of a packed row table
    /// whose rows are all triangles.
    ///
    /// # Errors
    ///
    /// [`TriangleSoupError::IndexOutOfRange`] when a triangle names a missing
    /// vertex.
    pub fn new(positions: &'a [P], triangles: &'a [[u32; 3]]) -> Result<Self, TriangleSoupError> {
        let vertices = positions.len();
        for (triangle, corners) in triangles.iter().enumerate() {
            for &index in corners {
                let in_range = usize::try_from(index).is_ok_and(|i| i < vertices);
                if !in_range {
                    return Err(TriangleSoupError::IndexOutOfRange {
                        triangle,
                        index,
                        vertices,
                    });
                }
            }
        }
        Ok(Self {
            positions,
            triangles,
            normals: None,
        })
    }
}

impl<'a, P: SoupPosition, N: SoupPosition> TriangleSoup<'a, P, N> {
    /// Attach one normal per position, replacing any attached before.
    ///
    /// # Errors
    ///
    /// [`TriangleSoupError::NormalCountMismatch`] when the lengths differ.
    pub fn with_normals<M: SoupPosition>(
        self,
        normals: &'a [M],
    ) -> Result<TriangleSoup<'a, P, M>, TriangleSoupError> {
        if normals.len() != self.positions.len() {
            return Err(TriangleSoupError::NormalCountMismatch {
                normals: normals.len(),
                vertices: self.positions.len(),
            });
        }
        Ok(TriangleSoup {
            positions: self.positions,
            triangles: self.triangles,
            normals: Some(normals),
        })
    }

    /// How many triangles the soup holds.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.triangles.len()
    }

    /// Whether the soup holds no triangles.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }
}

/// Widen a validated `u32` index; the soup's constructor proved it fits.
#[inline]
fn slot(index: u32) -> usize {
    usize::try_from(index).unwrap_or(usize::MAX)
}

impl<P: SoupPosition, N: SoupPosition> TriangleSource for TriangleSoup<'_, P, N> {
    fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    fn visit_triangles<const WITH_NORMALS: bool, F: FnMut(&SourceTriangle)>(&self, mut visit: F) {
        let normals = self.normals.filter(|_| WITH_NORMALS);
        for corners in self.triangles {
            let [a, b, c] = corners.map(slot);
            let position = |i: usize| {
                let v = self.positions[i].to_vector();
                Point3r::new(v.x, v.y, v.z)
            };
            visit(&SourceTriangle {
                vertices: [a, b, c],
                positions: [position(a), position(b), position(c)],
                normals: normals.map(|normals| {
                    [
                        normals[a].to_vector(),
                        normals[b].to_vector(),
                        normals[c].to_vector(),
                    ]
                }),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_soup_refuses_out_of_range_indices_and_mismatched_normals() {
        let positions = [[0.0_f32; 3]; 3];
        assert!(matches!(
            TriangleSoup::new(&positions, &[[0, 1, 3]]),
            Err(TriangleSoupError::IndexOutOfRange {
                triangle: 0,
                index: 3,
                vertices: 3
            })
        ));
        let soup = TriangleSoup::new(&positions, &[[0, 1, 2]]).expect("valid soup");
        assert_eq!(soup.len(), 1);
        assert!(matches!(
            soup.with_normals(&positions[..2]),
            Err(TriangleSoupError::NormalCountMismatch {
                normals: 2,
                vertices: 3
            })
        ));
    }

    #[test]
    fn a_soup_visits_its_triangles_widened_and_in_order() {
        let positions = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5]];
        let normals = [[0.0_f32, 0.0, 1.0]; 3];
        let soup = TriangleSoup::new(&positions, &[[0, 1, 2], [2, 1, 0]])
            .and_then(|s| s.with_normals(&normals))
            .expect("valid soup");
        let mut seen = Vec::new();
        soup.visit_triangles::<true, _>(|t| seen.push(*t));
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1].vertices, [2, 1, 0]);
        assert_eq!(soup.vertex_count(), 3);
        assert_eq!(seen[1].positions[0], Point3r::new(0.0, 1.0, 0.5));
        assert_eq!(
            seen[0].normals.expect("normals")[2],
            Vector3r::new(0.0, 0.0, 1.0)
        );
    }
}
