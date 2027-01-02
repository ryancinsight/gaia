//! Boundary relaxation that keeps every incident tetrahedron positively oriented.

use crate::application::delaunay::dim3::sdf::Sdf3D;
use crate::domain::core::index::{FaceId, VertexId};
use crate::domain::core::scalar::Scalar;
use crate::domain::geometry::predicates::{orient_3d_pts, Orientation};
use crate::domain::mesh::indexed::IndexedMesh;
use hashbrown::{HashMap, HashSet};
use leto::geometry::{Point3, Vector3};

/// Relax the boundary rings and reproject them to the SDF surface for smoother output triangles.
///
/// Every candidate move is clamped to `0.25 * h` and checked against the exact
/// `orient_3d_pts` sign of every incident tetrahedron using backtracking
/// halving so no element can invert or become degenerate (`gaia#374`).
pub(super) fn relax_boundary_vertices<T: Scalar, S: Sdf3D<T>>(
    mesh: &mut IndexedMesh<T>,
    sdf: &S,
    b_faces: &[FaceId],
    h: T,
) {
    let mut b_vertices = HashSet::with_capacity(b_faces.len() / 2);
    let mut b_adj: HashMap<VertexId, Vec<VertexId>> = HashMap::with_capacity(b_faces.len() / 2);
    for fid in b_faces {
        let face = mesh.faces.get(*fid);
        let v = face.vertices;
        for &vid in &v {
            b_vertices.insert(vid);
        }
        b_adj
            .entry(v[0])
            .or_insert_with(|| Vec::with_capacity(6))
            .extend([v[1], v[2]]);
        b_adj
            .entry(v[1])
            .or_insert_with(|| Vec::with_capacity(6))
            .extend([v[0], v[2]]);
        b_adj
            .entry(v[2])
            .or_insert_with(|| Vec::with_capacity(6))
            .extend([v[0], v[1]]);
    }

    for neighbors in b_adj.values_mut() {
        neighbors.sort_unstable();
        neighbors.dedup();
    }

    let mut ordered_vertices: Vec<VertexId> = b_vertices.iter().copied().collect();
    ordered_vertices.sort_unstable();

    let mut vertex_to_cells: HashMap<VertexId, Vec<usize>> =
        HashMap::with_capacity(ordered_vertices.len());
    let mut cell_orientations: Vec<Orientation> = Vec::with_capacity(mesh.cells.len());
    for (cell_idx, cell) in mesh.cells.iter().enumerate() {
        if cell.vertex_ids.len() == 4 {
            let v0 = VertexId::from_usize(cell.vertex_ids[0]);
            let v1 = VertexId::from_usize(cell.vertex_ids[1]);
            let v2 = VertexId::from_usize(cell.vertex_ids[2]);
            let v3 = VertexId::from_usize(cell.vertex_ids[3]);
            let orient = orient_3d_pts(
                mesh.vertices.position(v0),
                mesh.vertices.position(v1),
                mesh.vertices.position(v2),
                mesh.vertices.position(v3),
            );
            cell_orientations.push(orient);
            for vid in [v0, v1, v2, v3] {
                if b_vertices.contains(&vid) {
                    vertex_to_cells.entry(vid).or_default().push(cell_idx);
                }
            }
        } else {
            cell_orientations.push(Orientation::Degenerate);
        }
    }

    let max_step = <T as Scalar>::from_f64(0.25) * h;
    let zero = <T as eunomia::NumericElement>::ZERO;
    let proj_tol = <T as Scalar>::from_f64(1e-6) * h;
    let grad_tol = <T as Scalar>::from_f64(1e-12);
    let alphas = [
        <T as Scalar>::from_f64(1.0),
        <T as Scalar>::from_f64(0.5),
        <T as Scalar>::from_f64(0.25),
    ];

    for _ in 0..10 {
        for &vid in &ordered_vertices {
            let Some(incident) = vertex_to_cells.get(&vid) else {
                continue;
            };
            let neighbors = &b_adj[&vid];
            let mut sum = Vector3::zeros();
            for &n_vid in neighbors {
                sum += *mesh.vertices.position(n_vid).coords();
            }

            let weight = T::from_count(neighbors.len());
            let old_pos = *mesh.vertices.position(vid);
            let mut target = Point3::from_coords(sum / weight);
            let mut dist = sdf.eval(&target);
            for _ in 0..5 {
                let grad = sdf.gradient(&target);
                if grad.norm_squared() > grad_tol {
                    target -= grad * dist;
                }
                dist = sdf.eval(&target);
                if eunomia::NumericElement::abs(dist) < proj_tol {
                    break;
                }
            }

            let mut delta = target - old_pos;
            let delta_norm = delta.norm();
            if !eunomia::NumericElement::is_finite(delta_norm) || delta_norm <= zero {
                continue;
            }
            if delta_norm > max_step {
                delta *= max_step / delta_norm;
            }

            for alpha in alphas {
                let candidate = old_pos + delta * alpha;
                let preserved = incident.iter().all(|&cell_idx| {
                    let expected = cell_orientations[cell_idx];
                    if expected.is_degenerate() {
                        return false;
                    }
                    let ids = &mesh.cells[cell_idx].vertex_ids;
                    let pos = |raw: usize| {
                        let id = VertexId::from_usize(raw);
                        if id == vid {
                            candidate
                        } else {
                            *mesh.vertices.position(id)
                        }
                    };
                    let p0 = pos(ids[0]);
                    let p1 = pos(ids[1]);
                    let p2 = pos(ids[2]);
                    let p3 = pos(ids[3]);
                    orient_3d_pts(&p0, &p1, &p2, &p3) == expected
                });
                if preserved {
                    mesh.vertices.set_position(vid, candidate);
                    break;
                }
            }
        }
    }
}
