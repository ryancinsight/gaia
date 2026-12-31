//! Canonical mesh-arrangement CSG pipeline for binary and multi-mesh operations.
use crate::application::csg::arrangement::classify::{prepare_classification_faces, PreparedFace};
use crate::application::csg::arrangement::coplanar_dispatch::dispatch_boolean_coplanar;
use crate::application::csg::arrangement::fragment_refinement::append_corefined_fragments;
use crate::application::csg::arrangement::gwn::winding_number_inside;
pub use crate::application::csg::arrangement::multi_mesh_resolution::BooleanFragmentRecord;
use crate::application::csg::arrangement::multi_mesh_resolution::{
    cancel_doubled_faces, resolve_multi_mesh_fragments,
};
use crate::application::csg::arrangement::propagate::propagate_seam_vertices_until_stable;
use crate::application::csg::arrangement::result_finalization::finalize_boolean_faces;
use crate::application::csg::arrangement::shared_planes::SharedPlanes;
use crate::application::csg::boolean::containment::boolean_of_separate_surfaces;
use crate::application::csg::coplanar::{boolean_flat, detect_flat_plane, outlines_cross};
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
    let arranged = csg_boolean_with_policy(op, meshes, pool, rounding, true);
    if arranged.faces.is_empty() {
        return Err(arranged.if_empty.error(op, false));
    }
    Ok(arranged.faces)
}

/// The faces of a Boolean before any repair.
pub(crate) struct Arranged {
    pub(crate) faces: Vec<FaceData>,
    /// What it means if no face is left now, or after the repair.
    pub(crate) if_empty: IfEmpty,
}

/// What a result without faces says about the solids.
///
/// Corners within the weld distance are one, so a part of the result thinner than that
/// can vanish. Whether the operands have no such part is known from their faces as
/// they were compared before that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IfEmpty {
    /// The result is empty: the surfaces are apart, and no shell is part of it.
    Empty,
    /// The surfaces are close but do not cross and no piece of them is part of the
    /// result, so it is empty if the operands have been compared as they are.
    EmptyIfUnmoved,
    /// There is something, or for more than two operands there can be: surfaces cross,
    /// or a piece of one is part of the result.
    Lost,
}

impl IfEmpty {
    /// The error for a result without faces. `moved` tells that corners of the operands
    /// have been welded that are further apart than their rounding.
    pub(crate) fn error(self, op: BooleanOp, moved: bool) -> MeshError {
        if self == Self::Empty || self == Self::EmptyIfUnmoved && !moved {
            return MeshError::EmptyBooleanResult {
                op: format!("{op:?}"),
            };
        }
        tracing::warn!(
            "the {op:?} has no faces, but it may have a part thinner than the weld distance"
        );
        MeshError::NotWatertight { count: 0 }
    }
}

pub(crate) fn csg_boolean_unfinalized(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
) -> Arranged {
    csg_boolean_with_policy(op, meshes, pool, rounding, false)
}

fn csg_boolean_with_policy(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
    finalize_faces: bool,
) -> Arranged {
    match meshes {
        [] => Arranged {
            faces: Vec::new(),
            if_empty: IfEmpty::Empty,
        },
        [mesh] => Arranged {
            faces: mesh.clone(),
            if_empty: IfEmpty::Empty,
        },
        _ => execute_generalized_boolean(op, meshes, pool, rounding, finalize_faces),
    }
}

/// Execute the canonical arrangement pipeline. Operands that all lie in one plane
/// need the 2-D part of it only.
fn execute_generalized_boolean(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
    finalize_faces: bool,
) -> Arranged {
    if let Some(basis) = detect_flat_plane(meshes.iter().flatten(), pool, rounding)
        && let Some(faces) = boolean_flat(op, meshes, &basis, pool)
    {
        let if_empty = if faces.is_empty() && !outlines_cross(meshes, &basis, pool, rounding) {
            IfEmpty::EmptyIfUnmoved
        } else {
            IfEmpty::Lost
        };
        return Arranged { faces, if_empty };
    }
    execute_arrangement_pass(op, meshes, pool, rounding, finalize_faces)
}

/// Two faces of different meshes that hold a part of an edge of one of them, and those
/// edges.
type EdgeContact = (
    BooleanCandidatePair,
    SnapSegment,
    [Option<[VertexId; 2]>; 2],
);

fn cut(pair: &BooleanCandidatePair, segment: SnapSegment, segs: &mut [Vec<Vec<SnapSegment>>]) {
    segs[pair.mesh_a][pair.face_a].push(segment);
    segs[pair.mesh_b][pair.face_b].push(segment);
}

/// Sort the pairs by how `meet` finds that their faces meet. Returns the contacts along
/// edges, and whether faces cross.
fn meet_pairs(
    pairs: &[BooleanCandidatePair],
    meet: impl Fn(&BooleanCandidatePair) -> FaceContact,
    segs: &mut [Vec<Vec<SnapSegment>>],
    coplanar_pairs: &mut Vec<(usize, usize, usize, usize)>,
) -> (Vec<EdgeContact>, bool) {
    let mut along_edges = Vec::new();
    let mut crossing = false;
    for pair in pairs {
        match meet(pair) {
            FaceContact::Cut(segment) => {
                crossing = true;
                cut(pair, segment, segs);
            }
            FaceContact::Coplanar => {
                coplanar_pairs.push((pair.mesh_a, pair.face_a, pair.mesh_b, pair.face_b));
            }
            FaceContact::AlongEdge { segment, edges } => along_edges.push((*pair, segment, edges)),
            FaceContact::Apart => {}
        }
    }
    (along_edges, crossing)
}

/// Classify broad-phase face-pair hits into seam segments and coplanar pairs. Returns
/// whether any faces cross each other, and not only touch.
fn collect_pair_intersections(
    pairs: &[BooleanCandidatePair],
    meshes: &[Vec<FaceData>],
    pool: &VertexPool,
    rounding: InputRounding,
    segs: &mut [Vec<Vec<SnapSegment>>],
    coplanar_pairs: &mut Vec<(usize, usize, usize, usize)>,
) -> bool {
    let meet = |pair: &BooleanCandidatePair| {
        let fa = &meshes[pair.mesh_a][pair.face_a];
        let fb = &meshes[pair.mesh_b][pair.face_b];
        meet_rounded(fa, pool, fb, pool, rounding)
    };
    let (mut along_edges, mut crossing) = meet_pairs(pairs, meet, segs, coplanar_pairs);
    if coplanar_pairs.is_empty() && along_edges.is_empty() {
        return crossing;
    }
    if let Some(planes) = SharedPlanes::in_doubt(pairs, coplanar_pairs, meshes, pool, rounding) {
        segs.iter_mut().flatten().for_each(Vec::clear);
        coplanar_pairs.clear();
        (along_edges, crossing) = meet_pairs(pairs, |pair| planes.meet(pair), segs, coplanar_pairs);
    }
    if along_edges.is_empty() {
        return crossing;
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
            cut(&pair, segment, segs);
        }
    }
    crossing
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

/// The faces of different meshes whose bounds meet once they are grown by `reach`.
fn candidate_pairs(
    meshes: &[Vec<FaceData>],
    mesh_aabbs: &[Aabb],
    pool: &VertexPool,
    reach: InputRounding,
) -> Vec<BooleanCandidatePair> {
    let mut pairs = Vec::with_capacity(estimate_candidate_pair_capacity(meshes));
    let face_aabb = |face: &FaceData| {
        let mut aabb = Aabb::empty();
        for &vertex in &face.vertices {
            aabb.expand(pool.position(vertex));
        }
        reach.grow(aabb)
    };
    for i in 0..meshes.len() {
        let partners: Vec<usize> = ((i + 1)..meshes.len())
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
    pairs
}

fn execute_arrangement_pass(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    pool: &mut VertexPool,
    rounding: InputRounding,
    finalize_faces: bool,
) -> Arranged {
    let n_meshes = meshes.len();
    let mesh_aabbs = build_expanded_mesh_aabbs(meshes, pool, rounding);

    let total_face_count: usize = meshes.iter().map(Vec::len).sum();
    let pairs = candidate_pairs(meshes, &mesh_aabbs, pool, rounding);

    // ── Phase 2: Narrow Segment Intersect ───────────────────────────────────────────
    let mut segs: Vec<Vec<Vec<SnapSegment>>> =
        meshes.iter().map(|m| vec![Vec::new(); m.len()]).collect();
    let coplanar_pair_capacity = pairs.len().min(total_face_count);
    let mut coplanar_pairs = Vec::with_capacity(coplanar_pair_capacity);
    let crossing = collect_pair_intersections(
        &pairs,
        meshes,
        pool,
        rounding,
        &mut segs,
        &mut coplanar_pairs,
    );
    if coplanar_pairs.is_empty() && segs.iter().flatten().all(Vec::is_empty) {
        let faces = boolean_of_separate_surfaces(op, meshes, &mesh_aabbs, &pairs, pool);
        let if_empty = if faces.is_empty() {
            // Welding may have parted surfaces that are within its distance.
            let weld = pool.tolerance().unwrap_or_else(|| pool.cell_size());
            let reach = InputRounding::of_distance(weld);
            if candidate_pairs(meshes, &mesh_aabbs, pool, reach).is_empty() {
                IfEmpty::Empty
            } else {
                IfEmpty::EmptyIfUnmoved
            }
        } else {
            IfEmpty::Lost
        };
        return Arranged { faces, if_empty };
    }

    // ── Phase 2b.5: Propagate seam vertices
    for i in 0..n_meshes {
        propagate_seam_vertices_until_stable(&meshes[i], &mut segs[i], pool);
    }

    // ── Phase 2c: Coplanar Dispatches ───────────────────────────────────────────────
    // Every mesh's prepared faces in one buffer, viewed per mesh.
    let prepared_faces = prepare_classification_faces(&meshes.concat(), pool);
    let mut unclaimed = prepared_faces.as_slice();
    let prepared_meshes: Vec<&[PreparedFace]> = meshes
        .iter()
        .map(|faces| {
            let (own, rest) = unclaimed.split_at(faces.len());
            unclaimed = rest;
            own
        })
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
                && winding_number_inside(point, prepared_meshes[mesh])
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

    // A piece of the result that welding has closed up was there before.
    let is_lost = crossing || !result_faces.is_empty();
    cancel_doubled_faces(&mut result_faces);

    // ── Phase 5: Global Patching ────────────────────────────────────────────────────

    if finalize_faces {
        finalize_boolean_faces(&mut result_faces, pool);
    }

    Arranged {
        faces: result_faces,
        if_empty: if is_lost {
            IfEmpty::Lost
        } else {
            IfEmpty::EmptyIfUnmoved
        },
    }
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
