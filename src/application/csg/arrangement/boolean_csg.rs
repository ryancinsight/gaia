//! Canonical mesh-arrangement CSG pipeline for binary and multi-mesh operations.
use crate::application::csg::arrangement::coplanar_dispatch::dispatch_boolean_coplanar;
use crate::application::csg::arrangement::fragment_refinement::append_corefined_fragments;
use crate::application::csg::arrangement::multi_mesh_resolution::resolve_multi_mesh_fragments;
pub use crate::application::csg::arrangement::multi_mesh_resolution::BooleanFragmentRecord;
use crate::application::csg::arrangement::propagate::propagate_seam_vertices_until_stable;
use crate::application::csg::arrangement::result_finalization::finalize_boolean_faces;
use crate::application::csg::boolean::containment::{containment, Containment};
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
    if let Some(basis) =
        crate::application::csg::coplanar::detect_flat_plane(all_faces, pool, rounding)
    {
        // N-ary coplanar Boolean via balanced reduction tree.
        //
        // ## Algorithm — Balanced Pairwise Reduction
        //
        // Instead of left-folding `((M₀ ⊕ M₁) ⊕ M₂) ⊕ M₃ …` which
        // accumulates tessellation complexity on the left operand, we
        // merge adjacent pairs in each level of a binary tree:
        //
        //   Level 0:  M₀⊕M₁  M₂⊕M₃  M₄⊕M₅  …
        //   Level 1:  R₀⊕R₁     R₂⊕R₃   …
        //   …
        //
        // ## Theorem — Reduction Tree Correctness
        //
        // For an associative operation ⊕ ∈ {∪, ∩, −} over exact 2D
        // polygon Booleans, the result is independent of evaluation order
        // (Sutherland–Hodgman clipping is exact for convex clips; our
        // pipeline decomposes into convex sub-polygons first).  The tree
        // structure minimises intermediate operand size for Union,
        // reducing total clipping work from O(n·F_max) to O(n·F_avg).  ∎
        //
        // Note: Difference is left-associative by convention. For n > 2,
        // `A − B − C = (A − B) − C`, which is handled by the sequential
        // fallback below.
        let result = if op == BooleanOp::Difference {
            // Difference: left-fold (non-commutative)
            let mut current = meshes[0].clone();
            for next_faces in &meshes[1..] {
                current = crate::application::csg::coplanar::boolean_coplanar(
                    op, &current, next_faces, pool, &basis, rounding,
                );
                if current.is_empty() {
                    break;
                }
            }
            current
        } else {
            // Union / Intersection: balanced reduction tree (commutative & associative)
            let mut level: Vec<Vec<FaceData>> = meshes.to_vec();
            while level.len() > 1 {
                let mut next_level = Vec::with_capacity(level.len().div_ceil(2));
                let mut i = 0;
                while i + 1 < level.len() {
                    let merged = crate::application::csg::coplanar::boolean_coplanar(
                        op,
                        &level[i],
                        &level[i + 1],
                        pool,
                        &basis,
                        rounding,
                    );
                    next_level.push(merged);
                    i += 2;
                }
                if i < level.len() {
                    // Odd element — promote to next level
                    next_level.push(std::mem::take(&mut level[i]));
                }
                level = next_level;
            }
            level.into_iter().next().unwrap_or_default()
        };

        if result.is_empty() {
            return Some(Err(MeshError::EmptyBooleanResult {
                op: format!("{op:?}"),
            }));
        }
        return Some(Ok(result));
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
fn build_expanded_mesh_aabbs(meshes: &[Vec<FaceData>], pool: &VertexPool) -> Vec<Aabb> {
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
        mesh_aabbs.push(bb);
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
    let mesh_aabbs = build_expanded_mesh_aabbs(meshes, pool);

    let total_face_count: usize = meshes.iter().map(Vec::len).sum();
    let mut pairs = Vec::with_capacity(estimate_candidate_pair_capacity(meshes));
    for i in 0..n_meshes {
        if meshes[i].is_empty() {
            continue;
        }

        // On-demand face AABBs for mesh i (the BVH build target)
        let mut face_aabbs_i = Vec::with_capacity(meshes[i].len());
        for f in &meshes[i] {
            let a = pool.position(f.vertices[0]);
            let b = pool.position(f.vertices[1]);
            let c = pool.position(f.vertices[2]);
            let mut aabb = Aabb::empty();
            aabb.expand(a);
            aabb.expand(b);
            aabb.expand(c);
            face_aabbs_i.push(aabb);
        }

        with_bvh(&face_aabbs_i, |tree, token| {
            let mut hits = Vec::new();
            for j in (i + 1)..n_meshes {
                if !mesh_aabbs[i].intersects(&mesh_aabbs[j]) {
                    continue;
                }
                for (fb, f_b) in meshes[j].iter().enumerate() {
                    // Compute AABB for f_b on-the-fly
                    let a = pool.position(f_b.vertices[0]);
                    let b = pool.position(f_b.vertices[1]);
                    let c = pool.position(f_b.vertices[2]);
                    let mut aabb_b = Aabb::empty();
                    aabb_b.expand(a);
                    aabb_b.expand(b);
                    aabb_b.expand(c);

                    hits.clear();
                    tree.query_overlapping(&rounding.grow(aabb_b), &token, &mut hits);
                    for &fa in &hits {
                        pairs.push(BooleanCandidatePair {
                            mesh_a: i,
                            face_a: fa,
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
    let coplanar_phase = dispatch_boolean_coplanar(
        op,
        n_meshes,
        meshes,
        &coplanar_pairs,
        rounding,
        pool,
        &mut segs,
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
