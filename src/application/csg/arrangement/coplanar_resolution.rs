//! Shared coplanar-group resolution for arrangement CSG.
//!
//! Resolves the faces that one or more meshes have in one plane, while
//! respecting face orientation relative to the plane normal.

use super::super::boolean::BooleanOp;
use super::super::coplanar::basis::PlaneBasis;
use super::super::coplanar::boolean_sheets;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Resolve one coplanar group using the canonical orientation-aware policy.
///
/// Faces that face the way of the basis normal and those that face against it are
/// kept apart, so that same-side and opposite-side sheets do not cancel
/// incorrectly. Returns `None` if the outlines of the faces cannot be arranged.
pub(crate) fn resolve_oriented_coplanar_group(
    op: BooleanOp,
    faces_by_mesh: &[Vec<FaceData>],
    basis: &PlaneBasis,
    pool: &mut VertexPool,
) -> Option<Vec<FaceData>> {
    let meshes = faces_by_mesh.len();
    let mut sheets = vec![Vec::new(); 2 * meshes];
    for (mesh_idx, mesh_faces) in faces_by_mesh.iter().enumerate() {
        for face in mesh_faces {
            let [p0, p1, p2] = face.vertices.map(|vertex| *pool.position(vertex));
            let normal = (p1 - p0).cross(p2 - p0);
            let along = normal.dot(basis.normal) > 0.0;
            sheets[if along { mesh_idx } else { meshes + mesh_idx }].push(*face);
        }
    }
    boolean_sheets(op, &sheets, basis, pool)
}
