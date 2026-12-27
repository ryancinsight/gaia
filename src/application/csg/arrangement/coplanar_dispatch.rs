//! Coplanar face dispatch for arrangement CSG.
//!
//! When two operand meshes share faces that lie in the same geometric plane,
//! the standard co-refinement + GWN classification pipeline cannot resolve
//! them: the intersection curve is degenerate (a polygon, not a curve) and
//! the generalized winding number is discontinuous on the shared plane.
//!
//! This module detects groups of coplanar faces across operands, resolves
//! each group in its plane (delegated to
//! [`boolean_in_plane`]), and injects the resulting seam
//! vertices into adjacent non-coplanar ("barrel") faces so the downstream
//! CDT co-refinement can stitch everything into a watertight surface.
//!
//! ## Algorithm — Coplanar Dispatch
//!
//! 1. **Build coplanar groups** — Coplanar face pairs `(mesh_a, face_a, mesh_b, face_b)`
//!    are merged via DSU into connected components.  Each component shares
//!    one geometric plane.
//!
//! 2. **Resolve each group** — For each connected component, project faces
//!    onto the shared plane, with the segments along which other faces cut them,
//!    and evaluate the Boolean on both sides of it via [`boolean_in_plane`].
//!
//! 3. **Inject seam vertices** — Boundary vertices of the resolved 2D result
//!    are injected as Steiner points into adjacent barrel faces via
//!    [`inject_cap_seam_into_barrels`], preventing T-junctions at the
//!    coplanar–non-coplanar boundary.
//!
//! ## Theorem — DSU Group Correctness
//!
//! All faces that share a geometric plane are placed in the same DSU
//! component if and only if there exists a chain of coplanar-pair entries
//! connecting them.
//!
//! *Proof.*  DSU union is transitive.  Each coplanar pair `(fa, fb)` causes
//! `union(id(fa), id(fb))`.  If `fa ∼ fb` and `fb ∼ fc` via two pairs,
//! then `find(fa) = find(fb) = find(fc)` after both unions.  Conversely,
//! faces that share no pair chain remain in disjoint components.  ∎
//!
//! ## References
//!
//! - Attene, M. (2010). "A lightweight approach to repairing digitized
//!   polygon meshes." *The Visual Computer*, 26(11), 1393–1406.
//! - Bernstein, G., & Fussell, D. (2009). "Fast, exact, linear Booleans."
//!   *Computer Graphics Forum*, 28(5), 1269–1278.

use hashbrown::{HashMap, HashSet};

use super::super::boolean::BooleanOp;
use super::super::coplanar::basis::PlaneBasis;
use super::super::coplanar::{basis_of_largest, boolean_in_plane, Sheets};
use super::super::intersect::SnapSegment;
use super::dsu::DisjointSet;
use super::propagate::inject_cap_seam_into_barrels;
use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::Point3r;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Result of coplanar face dispatch.
///
/// Contains the faces that were resolved by 2D polygon Booleans, plus
/// bookkeeping of which original faces were consumed (so they can be
/// excluded from the standard 3D co-refinement pipeline).
pub(crate) struct CoplanarDispatchResult {
    /// Per-mesh set of face indices that were handled by coplanar resolution
    /// and should be skipped during 3D co-refinement.
    pub(crate) skipped_faces_by_mesh: Vec<HashSet<usize>>,
    /// Resolved 2D Boolean result faces, already in 3D coordinates.
    pub(crate) result_faces: Vec<FaceData>,
}

/// Dispatch coplanar face groups for 2D polygon Boolean resolution.
///
/// Groups coplanar face pairs via DSU, resolves each group through
/// [`boolean_in_plane`], and injects boundary seam
/// vertices into adjacent barrel faces.
///
/// ## Complexity
///
/// | Phase | Time | Space |
/// |-------|------|-------|
/// | DSU grouping | O(P α(P)) | O(F) |
/// | Per-group resolution | O(Σ Gᵢ log Gᵢ) | O(max Gᵢ) |
/// | Seam injection | O(F × S) per mesh | O(S) |
///
/// where P = number of coplanar pairs, F = total unique faces, Gᵢ = faces
/// in group i, S = boundary seam vertices per group.
pub(crate) fn dispatch_boolean_coplanar(
    op: BooleanOp,
    n_meshes: usize,
    meshes: &[Vec<FaceData>],
    coplanar_pairs: &[(usize, usize, usize, usize)],
    pool: &mut VertexPool,
    segs: &mut [Vec<Vec<SnapSegment>>],
    inside: impl Fn(usize, &Point3r) -> bool,
) -> CoplanarDispatchResult {
    let mut skipped_faces_by_mesh = vec![HashSet::new(); n_meshes];
    if coplanar_pairs.is_empty() {
        return CoplanarDispatchResult {
            skipped_faces_by_mesh,
            result_faces: Vec::new(),
        };
    }

    // 1. Gather unique indices
    let mut unique_list = Vec::new();
    let mut set = HashSet::new();
    for &(ma, fa, mb, fb) in coplanar_pairs {
        if set.insert((ma, fa)) {
            unique_list.push((ma, fa));
        }
        if set.insert((mb, fb)) {
            unique_list.push((mb, fb));
        }
    }

    let mut id_map = HashMap::with_capacity(unique_list.len());
    for (i, &key) in unique_list.iter().enumerate() {
        id_map.insert(key, i);
    }

    let mut dsu = DisjointSet::new(unique_list.len());
    for &(ma, fa, mb, fb) in coplanar_pairs {
        dsu.union(id_map[&(ma, fa)], id_map[&(mb, fb)]);
    }

    let mut groups: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (i, &key) in unique_list.iter().enumerate() {
        groups.entry(dsu.find(i)).or_default().push(key);
    }

    let mut groups: Vec<_> = groups.into_iter().collect();
    // Hash-map iteration is not part of the Boolean contract.  The DSU root
    // is stable for a stable coplanar-pair stream, so use it as the emission
    // key before representative and seam result construction.
    groups.sort_unstable_by_key(|(root, _)| *root);

    let cut_count = |group: &[(usize, usize)], segs: &[Vec<Vec<SnapSegment>>]| -> usize {
        group.iter().map(|&(mid, fid)| segs[mid][fid].len()).sum()
    };
    let resolve = |group: &[(usize, usize)],
                   basis: &PlaneBasis,
                   segs: &[Vec<Vec<SnapSegment>>],
                   pool: &mut VertexPool| {
        let mut cuts = Vec::with_capacity(cut_count(group, segs));
        let sheets: Vec<Sheets> = (0..n_meshes)
            .map(|mid| {
                let of_mesh = group.iter().filter(|&&(m, _)| m == mid);
                let faces = of_mesh.map(|&(_, fid)| {
                    cuts.extend_from_slice(&segs[mid][fid]);
                    meshes[mid][fid]
                });
                Sheets::of_solid(faces, basis, pool)
            })
            .collect();
        boolean_in_plane(op, &sheets, &cuts, basis, pool, &inside)
    };

    let mut resolved = Vec::with_capacity(groups.len());
    for (_, group) in groups {
        // The faces of a group share a plane by the decision that paired them.
        // The largest of them is the least tilted by the rounding of its corners.
        let faces = group.iter().map(|&(m, f)| meshes[m][f]);
        let Some(basis) = basis_of_largest(faces, pool) else {
            continue;
        };
        let cuts = cut_count(&group, segs);
        let Some(res) = resolve(&group, &basis, segs, pool) else {
            continue;
        };
        for &(mid, fid) in &group {
            skipped_faces_by_mesh[mid].insert(fid);
        }

        let mut seam_vids_sorted = boundary_vertex_ids(&res);
        seam_vids_sorted.sort_unstable();
        let seam_positions: Vec<Point3r> = seam_vids_sorted
            .iter()
            .map(|&vid| *pool.position(vid))
            .collect();
        if !seam_positions.is_empty() {
            for mid in 0..n_meshes {
                let used_in_mesh: HashSet<usize> = group
                    .iter()
                    .filter(|&&(m, _)| m == mid)
                    .map(|&(_, f)| f)
                    .collect();
                if used_in_mesh.is_empty() {
                    continue;
                }
                inject_cap_seam_into_barrels(
                    &meshes[mid],
                    &used_in_mesh,
                    &basis.origin,
                    &basis.normal,
                    &seam_positions,
                    &mut segs[mid],
                    pool,
                );
            }
        }
        resolved.push((group, basis, cuts, res));
    }

    // A plane may have put corners on the edge that it shares with a plane resolved
    // before it. That one is triangulated again, with these corners.
    let mut result = Vec::new();
    for (group, basis, cuts, res) in resolved {
        if cut_count(&group, segs) == cuts {
            result.extend(res);
        } else {
            result.extend(resolve(&group, &basis, segs, pool).unwrap_or(res));
        }
    }

    CoplanarDispatchResult {
        skipped_faces_by_mesh,
        result_faces: result,
    }
}

/// Extract boundary vertex IDs from a face soup.
///
/// A half-edge is on the boundary if and only if its canonical (sorted)
/// undirected edge appears exactly once across all faces.  Returns the
/// deduplicated set of vertex IDs incident to such boundary edges.
fn boundary_vertex_ids(faces: &[FaceData]) -> Vec<VertexId> {
    let mut edge_counts: HashMap<(VertexId, VertexId), usize> =
        HashMap::with_capacity(faces.len() * 3);
    for face in faces {
        for (a, b) in [
            (face.vertices[0], face.vertices[1]),
            (face.vertices[1], face.vertices[2]),
            (face.vertices[2], face.vertices[0]),
        ] {
            let edge = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(edge).or_default() += 1;
        }
    }

    let mut boundary_vids = HashSet::new();
    for ((a, b), count) in edge_counts {
        if count == 1 {
            boundary_vids.insert(a);
            boundary_vids.insert(b);
        }
    }

    boundary_vids.into_iter().collect()
}
