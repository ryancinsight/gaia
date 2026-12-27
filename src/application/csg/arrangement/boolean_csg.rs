//! Canonical mesh-arrangement CSG pipeline for binary and multi-mesh operations.
use crate::application::csg::arrangement::classify::{prepare_classification_faces, PreparedFace};
use crate::application::csg::arrangement::coplanar_dispatch::dispatch_boolean_coplanar;
use crate::application::csg::arrangement::fragment_refinement::append_corefined_fragments;
use crate::application::csg::arrangement::gwn::winding_number_inside;
use crate::application::csg::arrangement::multi_mesh_resolution::resolve_multi_mesh_fragments;
pub use crate::application::csg::arrangement::multi_mesh_resolution::BooleanFragmentRecord;
use crate::application::csg::arrangement::propagate::propagate_seam_vertices_until_stable;
use crate::application::csg::arrangement::result_finalization::finalize_boolean_faces;
use crate::application::csg::boolean::containment::{containment, Containment};
use crate::application::csg::coplanar::{boolean_flat, detect_flat_plane};
use crate::application::csg::corefine::build_seam_vertex_map;
use crate::application::csg::input_rounding::InputRounding;
use crate::application::csg::intersect::{meet_rounded, FaceContact, SnapSegment};
use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::VertexId;
use crate::domain::geometry::aabb::Aabb;
use crate::infrastructure::spatial::bvh::with_bvh;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Broad-phase overlapping face pair between two meshes in the canonical Boolean pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BooleanCandidatePair {
    /// Index of the first mesh in the operand slice.
    pub mesh_a: usize,
    /// Index of the candidate face within `mesh_a`.
    pub face_a: usize,
    /// Index of the second mesh in the operand slice.
    pub mesh_b: usize,
    /// Index of the candidate face within `mesh_b`.
    pub face_b: usize,
}

/// Defines the semantic target for the generalized Boolean arrangement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BooleanOp {
    /// Result survives if exterior to all other volumes. (A ∪ B ∪ ...)
    Union,
    /// Result survives if interior to all other volumes. (A ∩ B ∩ ...)
    Intersection,
    /// Base mesh (index 0) carving. Survives if base is exterior to all others, OR if subtractors (index > 0) are interior to base AND exterior to all other subtractors.
    Difference,
}

/// Computes an exact Boolean result for one or more meshes using a single generalized arrangement pass.
///
/// This avoids the progressive geometry degradation associated with iteratively computing
/// `(A op B) op C`, solving directly for the global multi-way topological boundaries.
///
/// # Errors
///
/// Returns [`MeshError::EmptyBooleanResult`] if the selected boundary is empty,
/// or propagates repair/validation failures such as [`MeshError::NotWatertight`]
/// from the finalization pass.
pub fn csg_boolean(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
) -> MeshResult<Vec<FaceData>> {
    let rounding = InputRounding::of_faces(meshes, pool);
    csg_boolean_with_policy(op, meshes, pool, rounding, true)
}

pub(crate) fn csg_boolean_unfinalized(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
) -> MeshResult<Vec<FaceData>> {
    csg_boolean_with_policy(op, meshes, pool, rounding, false)
}

fn csg_boolean_with_policy(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
    finalize_faces: bool,
) -> MeshResult<Vec<FaceData>> {
    match meshes {
        [] => Err(MeshError::EmptyBooleanResult {
            op: "BooleanUnion".to_string(),
        }),
        [mesh] => Ok(mesh.clone()),
        _ => execute_generalized_boolean(op, meshes, pool, rounding, finalize_faces),
    }
}

/// Execute the canonical arrangement pipeline after any decisive operand
/// relationships have been resolved.
fn execute_generalized_boolean(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
    finalize_faces: bool,
) -> MeshResult<Vec<FaceData>> {
    if let Some(short_circuit) = resolve_short_circuit_boolean(op, meshes, pool, rounding) {
        return short_circuit;
    }

    Ok(execute_arrangement_pass(
        op,
        meshes,
        pool,
        rounding,
        finalize_faces,
    ))
}

fn resolve_short_circuit_boolean(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
) -> Option<MeshResult<Vec<FaceData>>> {
    // ── Coplanar flat-mesh fast-path ─────────────────────────────────────────
    // If all N operands lie in one plane, dispatch directly to the 2-D pipeline
    // rather than full 3-D intersections.
    let all_faces = meshes.iter().flatten();
    if let Some(basis) = detect_flat_plane(all_faces, pool, rounding)
        && let Some(result) = boolean_flat(op, meshes, &basis, pool)
    {
        return Some(non_empty_result(op, result));
    }

    if let [faces_a, faces_b] = meshes {
        let result = match containment(faces_a, faces_b, pool, rounding) {
            Containment::BInsideA => match op {
                BooleanOp::Union => faces_a.clone(),
                BooleanOp::Intersection => faces_b.clone(),
                BooleanOp::Difference => return None,
            },
            Containment::AInsideB => match op {
                BooleanOp::Union => faces_b.clone(),
                BooleanOp::Intersection => faces_a.clone(),
                BooleanOp::Difference => Vec::new(),
            },
            Containment::Disjoint => match op {
                BooleanOp::Union => {
                    let mut result = Vec::with_capacity(faces_a.len() + faces_b.len());
                    result.extend_from_slice(faces_a);
                    result.extend_from_slice(faces_b);
                    result
                }
                BooleanOp::Intersection => Vec::new(),
                BooleanOp::Difference => faces_a.clone(),
            },
            Containment::Intersecting => return None,
        };

        return Some(non_empty_result(op, result));
    }

    None
}

#[inline]
fn non_empty_result(op: BooleanOp, result: Vec<FaceData>) -> MeshResult<Vec<FaceData>> {
    if result.is_empty() {
        Err(MeshError::EmptyBooleanResult {
            op: format!("{op:?}"),
        })
    } else {
        Ok(result)
    }
}

/// Classify broad-phase face-pair hits into seam segments and coplanar pairs.
fn collect_pair_intersections(
    pairs: &[BooleanCandidatePair],
    meshes: &[Vec<FaceData>],
    pool: &VertexPool,
    rounding: InputRounding,
    segs: &mut [Vec<Vec<SnapSegment>>],
    coplanar_pairs: &mut Vec<(usize, usize, usize, usize)>,
) {
    let cut =
        |pair: &BooleanCandidatePair, segment: SnapSegment, segs: &mut [Vec<Vec<SnapSegment>>]| {
            segs[pair.mesh_a][pair.face_a].push(segment);
            segs[pair.mesh_b][pair.face_b].push(segment);
        };
    let mut along_edges = Vec::new();
    for pair in pairs {
        let fa = &meshes[pair.mesh_a][pair.face_a];
        let fb = &meshes[pair.mesh_b][pair.face_b];
        match meet_rounded(fa, pool, fb, pool, rounding) {
            FaceContact::Cut(segment) => cut(pair, segment, segs),
            FaceContact::Coplanar => {
                coplanar_pairs.push((pair.mesh_a, pair.face_a, pair.mesh_b, pair.face_b));
            }
            FaceContact::AlongEdge { segment, edges } => along_edges.push((pair, segment, edges)),
            FaceContact::Apart => {}
        }
    }
    if along_edges.is_empty() {
        return;
    }

    // An edge in the plane of a face is a cut, unless the face on its other side
    // lies in that plane too: then the two are resolved as one plane, and the
    // edge is part of the outline that is.
    let mut partners: Vec<[(usize, usize); 2]> = coplanar_pairs
        .iter()
        .flat_map(|&(ma, fa, mb, fb)| [[(ma, fa), (mb, fb)], [(mb, fb), (ma, fa)]])
        .collect();
    partners.sort_unstable();
    let bounds_plane = |edge: Option<[VertexId; 2]>, face: (usize, usize)| {
        edge.is_some_and(|edge| {
            let first = partners.partition_point(|pair| pair[0] < face);
            partners[first..]
                .iter()
                .take_while(|pair| pair[0] == face)
                .any(|&[_, (mesh, index)]| {
                    let corners = meshes[mesh][index].vertices;
                    edge.iter().all(|end| corners.contains(end))
                })
        })
    };
    for (pair, segment, [edge_a, edge_b]) in along_edges {
        if !bounds_plane(edge_a, (pair.mesh_b, pair.face_b))
            && !bounds_plane(edge_b, (pair.mesh_a, pair.face_a))
        {
            cut(pair, segment, segs);
        }
    }
}

/// Compute a bounding box per mesh, expanded by a scale-relative margin to
/// defeat floating-point precision misses on snapped vertices.
fn build_expanded_mesh_aabbs(
    meshes: &[Vec<FaceData>],
    pool: &VertexPool,
    rounding: InputRounding,
) -> Vec<Aabb> {
    let mut mesh_aabbs: Vec<Aabb> = Vec::with_capacity(meshes.len());
    for m in meshes {
        let mut bb = Aabb::empty();
        for f in m {
            bb.expand(pool.position(f.vertices[0]));
            bb.expand(pool.position(f.vertices[1]));
            bb.expand(pool.position(f.vertices[2]));
        }
        let diag = (bb.max - bb.min).norm().max(1e-30);
        let eps = crate::domain::core::constants::AABB_RELATIVE_EXPANSION * diag;
        bb.min -= crate::domain::core::scalar::Vector3r::new(eps, eps, eps);
        bb.max += crate::domain::core::scalar::Vector3r::new(eps, eps, eps);
        mesh_aabbs.push(rounding.grow(bb));
    }
    mesh_aabbs
}

fn execute_arrangement_pass(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
    finalize_faces: bool,
) -> Vec<FaceData> {
    let n_meshes = meshes.len();
    let mesh_aabbs = build_expanded_mesh_aabbs(meshes, pool, rounding);

    let total_face_count: usize = meshes.iter().map(Vec::len).sum();
    let mut pairs = Vec::with_capacity(estimate_candidate_pair_capacity(meshes));
    let face_aabb = |face: &FaceData| {
        let mut aabb = Aabb::empty();
        for &vertex in &face.vertices {
            aabb.expand(pool.position(vertex));
        }
        rounding.grow(aabb)
    };
    for i in 0..n_meshes {
        let partners: Vec<usize> = ((i + 1)..n_meshes)
            .filter(|&j| mesh_aabbs[i].intersects(&mesh_aabbs[j]))
            .collect();

        // The faces of mesh i that can meet another mesh. The rest of it needs no
        // place in the tree.
        let mut near = Vec::new();
        let mut near_aabbs = Vec::new();
        for (index, face) in meshes[i].iter().enumerate() {
            let aabb = face_aabb(face);
            if partners.iter().any(|&j| mesh_aabbs[j].intersects(&aabb)) {
                near.push(index);
                near_aabbs.push(aabb);
            }
        }
        if near.is_empty() {
            continue;
        }

        with_bvh(&near_aabbs, |tree, token| {
            let mut hits = Vec::new();
            for &j in &partners {
                for (fb, f_b) in meshes[j].iter().enumerate() {
                    let aabb_b = face_aabb(f_b);
                    if !mesh_aabbs[i].intersects(&aabb_b) {
                        continue;
                    }
                    hits.clear();
                    tree.query_overlapping(&aabb_b, &token, &mut hits);
                    for &hit in &hits {
                        pairs.push(BooleanCandidatePair {
                            mesh_a: i,
                            face_a: near[hit],
                            mesh_b: j,
                            face_b: fb,
                        });
                    }
                }
            }
        });
    }

    // BVH traversal order is an implementation detail. Candidate order feeds
    // seam propagation and coplanar grouping, so canonicalize the complete
    // key before any stateful narrow-phase work.
    pairs.sort_unstable_by_key(|pair| (pair.mesh_a, pair.face_a, pair.mesh_b, pair.face_b));

    // ── Phase 2: Narrow Segment Intersect ───────────────────────────────────────────
    let mut segs: Vec<Vec<Vec<SnapSegment>>> =
        meshes.iter().map(|m| vec![Vec::new(); m.len()]).collect();
    let coplanar_pair_capacity = pairs.len().min(total_face_count);
    let mut coplanar_pairs = Vec::with_capacity(coplanar_pair_capacity);
    collect_pair_intersections(
        &pairs,
        meshes,
        pool,
        rounding,
        &mut segs,
        &mut coplanar_pairs,
    );

    // ── Phase 2b.5: Propagate seam vertices
    for i in 0..n_meshes {
        propagate_seam_vertices_until_stable(&meshes[i], &mut segs[i], pool);
    }

    // ── Phase 2c: Coplanar Dispatches ───────────────────────────────────────────────
    let prepared_meshes: Vec<Vec<PreparedFace>> = meshes
        .iter()
        .map(|faces| prepare_classification_faces(faces, pool))
        .collect();
    let coplanar_phase = dispatch_boolean_coplanar(
        op,
        n_meshes,
        meshes,
        &coplanar_pairs,
        pool,
        &mut segs,
        |mesh, point| {
            mesh_aabbs[mesh].contains_point(point)
                && winding_number_inside(point, &prepared_meshes[mesh])
        },
    );

    // Coplanar-cap resolution can inject new seam segments onto rim triangles
    // after the initial propagation pass. Propagate once more so adjacent barrel
    // triangles sharing those edges receive matching Steiner vertices.
    for i in 0..n_meshes {
        propagate_seam_vertices_until_stable(&meshes[i], &mut segs[i], pool);
    }

    // ── Phase 3: Universal Co-refinement ────────────────────────────────────────────
    // Build per-mesh seam vertex maps so that co-refinement uses canonical
    // Steiner vertices shared across adjacent faces on the same mesh edge.
    let seam_maps: Vec<_> = (0..n_meshes)
        .map(|i| build_seam_vertex_map(&meshes[i], &segs[i], pool))
        .collect();

    let mut frags: Vec<BooleanFragmentRecord> = Vec::with_capacity(total_face_count);

    for (m_idx, m_faces) in meshes.iter().enumerate() {
        append_corefined_fragments(
            &mut frags,
            m_faces,
            &coplanar_phase.skipped_faces_by_mesh[m_idx],
            &segs[m_idx],
            pool,
            &seam_maps[m_idx],
            |face, parent_idx| BooleanFragmentRecord {
                face,
                mesh_idx: m_idx,
                parent_idx,
            },
        );
    }

    // ── Phase 3.5/4: Generalized fragment consolidation and classification ─────────
    let mut result_faces = resolve_multi_mesh_fragments(
        op,
        &mut frags,
        meshes,
        &prepared_meshes,
        &mesh_aabbs,
        coplanar_phase.result_faces,
        pool,
    );

    // ── Phase 5: Global Patching ────────────────────────────────────────────────────

    if finalize_faces {
        finalize_boolean_faces(&mut result_faces, pool);
    }

    result_faces
}

fn estimate_candidate_pair_capacity(meshes: &[Vec<FaceData>]) -> usize {
    let mut estimate = 0usize;
    for (i, m_i) in meshes.iter().enumerate() {
        let count_i = m_i.len();
        for m_j in &meshes[(i + 1)..] {
            let count_j = m_j.len();
            estimate = estimate.saturating_add(count_i.min(count_j));
        }
    }
    estimate
}

#[cfg(test)]
mod tests {
    use super::estimate_candidate_pair_capacity;
    use crate::infrastructure::storage::face_store::FaceData;

    #[test]
    fn candidate_pair_capacity_sums_pairwise_minima() {
        let dummy = FaceData {
            vertices: [crate::domain::core::index::VertexId::default(); 3],
            region: crate::domain::core::index::RegionId::INVALID,
        };
        let meshes = vec![Vec::new(), vec![dummy; 4], vec![dummy; 7], vec![dummy; 2]];

        assert_eq!(estimate_candidate_pair_capacity(&meshes), 8);
    }
}
