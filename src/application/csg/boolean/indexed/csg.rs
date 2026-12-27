//! Indexed-mesh CSG entry points and operand preparation.

use super::repair::postprocess_boolean_mesh;
use crate::application::csg::boolean::normalization::{
    denormalize_result, normalization_transform, CoordinateTransform,
};
use crate::application::csg::boolean::BooleanOp;
use crate::application::csg::input_rounding::InputRounding;
use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::VertexId;
use crate::domain::mesh::IndexedMesh;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use std::borrow::Cow;

/// High-level binary boolean operation on two [`IndexedMesh`] objects.
///
/// Merges both vertex pools into a shared [`VertexPool`] via `insert_or_weld`
/// (snap-welding within tolerance ε), runs the arrangement-based Boolean
/// pipeline, and reconstructs a fresh deduplicated `IndexedMesh`.
///
/// # Algorithm
///
/// 1. **Remap** — both meshes' vertices are inserted into a shared pool;
///    coincident vertices are welded to prevent T-junction seam gaps.
/// 2. **Coplanar detection** — both operands are checked for flat-plane
///    degeneracy to enable coplanar-aware repair.
/// 3. **Arrangement** — `csg_boolean_unfinalized` computes the generalized
///    arrangement: BVH-accelerated intersection detection, co-refinement,
///    GWN-based classification, and face selection per the `op` predicate.
/// 4. **Postprocessing** — normal recomputation, orientation repair (BFS +
///    `orient_outward`), escalating repair cascade, and fin removal.
///
/// For three or more operands, prefer [`csg_boolean_nary`] to avoid error
/// accumulation from repeated binary operations.
///
/// # Units
///
/// The result is in the length unit of `mesh_a`. If `mesh_b` is in another one, a
/// converted copy of it is used; operands in the same unit are not copied.
///
/// # Errors
///
/// Returns [`MeshError::EmptyBooleanResult`] if the result has no volume, or no area
/// for flat operands, and [`MeshError::NotWatertight`] if it has faces that cannot be
/// made watertight. That error has a count of 0 if no face is left although the
/// surfaces cross: the result has a part, but it is thinner than the distance of 1e-4
/// of the size of the operands within which corners are welded.
pub fn csg_boolean(
    op: BooleanOp,
    mesh_a: &IndexedMesh,
    mesh_b: &IndexedMesh,
) -> MeshResult<IndexedMesh> {
    let unit = mesh_a.length_unit();
    let mesh_b = &*mesh_b.in_length_unit(unit);
    if op == BooleanOp::Union
        && let Some(union) =
            super::super::rectangular_prism::rectangular_prism_union(mesh_a, mesh_b)
    {
        return Ok(union);
    }

    let (transform, rounding) = normalization_transform([mesh_a, mesh_b]);
    let mut combined = VertexPool::for_csg_with_scale(1.0);
    let mut moved = false;
    let mut remap =
        |mesh: &IndexedMesh| remap_face_soup(mesh, transform, rounding, &mut combined, &mut moved);
    let (faces_a, faces_b) = (remap(mesh_a), remap(mesh_b));
    let is_coplanar =
        is_flat(&faces_a, &combined, rounding) && is_flat(&faces_b, &combined, rounding);
    let arranged = crate::application::csg::arrangement::boolean_csg::csg_boolean_unfinalized(
        op,
        &[faces_a, faces_b],
        &mut combined,
        rounding,
    );
    postprocess_boolean_mesh(&arranged.faces, &combined, rounding, is_coplanar)
        .and_then(|mesh| mesh.ok_or_else(|| arranged.if_empty.error(op, moved)))
        .map(|mesh| denormalize_result(mesh, transform, unit))
}

/// Compute an indexed Boolean across an arbitrary number of meshes using the
/// canonical generalized arrangement engine.
///
/// # N-ary Generalized Arrangement Algorithm
///
/// Traditional CSG Boolean implementations process pairs of meshes iteratively:
/// `((A ∪ B) ∪ C) ∪ D`. This approach has two fundamental problems:
///
/// 1. **Error accumulation** — each intermediate mesh feeds into the next
///    Boolean, so approximation artifacts compound at every stage.
/// 2. **Redundant work** — faces between B and C are tessellated and classified
///    in the first Boolean, then re-tessellated when the intermediate result
///    meets D.
///
/// The n-ary algorithm avoids both problems by processing all operands in a
/// single pass:
///
/// ## Phase 1 — Vertex Pool Merging
///
/// All input meshes are remapped into a shared [`VertexPool`] via
/// `insert_or_weld`, which snaps coincident vertices (within tolerance ε)
/// to the same ID. This establishes a consistent coordinate frame and
/// prevents T-junction seam gaps from floating-point discrepancies.
///
/// ## Phase 2 — Generalized Arrangement
///
/// The face soups from all N operands are passed simultaneously to
/// `csg_boolean_unfinalized`. The arrangement engine:
///
/// - Detects **all pairwise intersections** between triangle faces from
///   different operands using a BVH acceleration structure.
/// - Computes exact intersection curves via robust geometric predicates
///   (Shewchuk orientation/incircle predicates with adaptive precision).
/// - **Co-refines** all intersecting triangles simultaneously, splitting
///   them along every intersection curve to produce a conforming
///   triangulation where no triangle spans a boundary between regions.
/// - **Classifies** each resulting sub-face by evaluating its centroid
///   against the winding number of every operand, determining which
///   operands contain each fragment.
/// - **Selects** faces according to the Boolean predicate:
///   - **Union**: face is on the boundary of at least one operand and
///     outside all others, or on a shared boundary.
///   - **Intersection**: face is inside every operand.
///   - **Difference** (A \ B₁ \ B₂ \ ... \ Bₙ): face is inside A and
///     outside all Bᵢ, plus faces from Bᵢ that are inside A and outside
///     all other Bⱼ (with flipped orientation).
///
/// ## Phase 3 — Postprocessing
///
/// The selected faces are reconstructed into an [`IndexedMesh`] by the
/// postprocessing stage, which applies:
///
/// - Normal recomputation from face geometry.
/// - Orientation repair (BFS + `orient_outward`).
/// - Boundary sealing, sliver gap closure, and non-manifold edge
///   resolution through an escalating repair cascade.
/// - Fin artifact removal, and removal of pieces within the rounding of the operands.
///
/// # Correctness Properties
///
/// **Theorem (Single-pass equivalence):** For associative operations (Union,
/// Intersection), the n-ary result is identical to any parenthesization of
/// pairwise operations on exact geometry. For Difference, the result equals
/// `A \ (B₁ ∪ B₂ ∪ ... ∪ Bₙ)`.
///
/// *Proof sketch:* The arrangement produces the identical planar subdivision
/// regardless of operand ordering because all pairwise intersections are
/// computed simultaneously. Face classification depends only on the
/// point-in-solid winding number query against each operand, which is
/// independent of processing order. ∎
///
/// **Theorem (Watertight output):** If all input meshes are watertight
/// (closed, oriented 2-manifolds), the output is watertight after repair,
/// or an error is returned.
///
/// *Proof sketch:* The co-refinement preserves the 2-manifold property at
/// intersection curves by construction (each original edge is split at
/// every crossing point). The repair cascade closes any residual gaps
/// from floating-point perturbation. The final watertight check rejects
/// meshes that cannot be repaired. ∎
///
/// # Arguments
///
/// * `op` — The Boolean operation to apply.
/// * `meshes` — The operand meshes. For [`BooleanOp::Difference`], the first
///   mesh is the minuend and all subsequent meshes are subtrahends.
///
/// # Units
///
/// The result is in the length unit of the first mesh. Meshes in another one are
/// used as converted copies; those in the same unit are not copied.
///
/// # Errors
///
/// Returns [`MeshError::EmptyBooleanResult`] if `meshes` is empty or the result has no
/// volume, or no area for flat operands, and [`MeshError::NotWatertight`] if it has
/// faces that cannot be made watertight. That error has a count of 0 if no face is left
/// although surfaces cross: then the result may have a part, thinner than the distance
/// of 1e-4 of the size of the operands within which corners are welded.
pub fn csg_boolean_nary(op: BooleanOp, meshes: &[IndexedMesh]) -> MeshResult<IndexedMesh> {
    if meshes.is_empty() {
        return Err(MeshError::EmptyBooleanResult {
            op: format!("{op:?}"),
        });
    }

    if meshes.len() == 1 {
        return Ok(meshes[0].clone());
    }

    let unit = meshes[0].length_unit();
    let meshes: Vec<Cow<'_, IndexedMesh>> = meshes
        .iter()
        .map(|mesh| mesh.in_length_unit(unit))
        .collect();
    let (transform, rounding) = normalization_transform(meshes.iter().map(|mesh| &**mesh));
    let mut combined = VertexPool::for_csg_with_scale(1.0);
    let mut moved = false;
    let face_soups: Vec<Vec<FaceData>> = meshes
        .iter()
        .map(|mesh| remap_face_soup(mesh, transform, rounding, &mut combined, &mut moved))
        .collect();
    let is_coplanar = face_soups
        .iter()
        .all(|faces| is_flat(faces, &combined, rounding));
    let arranged = crate::application::csg::arrangement::boolean_csg::csg_boolean_unfinalized(
        op,
        &face_soups,
        &mut combined,
        rounding,
    );
    postprocess_boolean_mesh(&arranged.faces, &combined, rounding, is_coplanar)
        .and_then(|mesh| mesh.ok_or_else(|| arranged.if_empty.error(op, moved)))
        .map(|mesh| denormalize_result(mesh, transform, unit))
}

/// Whether the faces of an operand lie in one plane.
fn is_flat(faces: &[FaceData], pool: &VertexPool, rounding: InputRounding) -> bool {
    crate::application::csg::coplanar::detect_flat_plane(faces.iter(), pool, rounding).is_some()
}

/// Weld one operand's vertices into the shared Boolean pool, in the
/// normalized frame, and return its faces rewritten onto the pooled ids.
///
/// Every operand vertex is welded in index order, operand by operand, so the
/// pool's weld decisions are the ones the earlier materialized-normalized-copy
/// path made: `transform.apply` is the same arithmetic that path stored with
/// `set_position`, and only positions and normals were ever read from the copy.
/// Reading them through the transform drops that whole-mesh clone (spatial
/// hash, faces, attributes, cells, labels) for out-of-band operands.
///
/// Source ids are dense (`0..len`), so the remap is a flat table rather than a
/// hash map: one allocation and an indexed load per face corner.
///
/// `moved` is set if a vertex is welded to one further away than the rounding.
fn remap_face_soup(
    mesh: &IndexedMesh,
    transform: CoordinateTransform,
    rounding: InputRounding,
    combined: &mut VertexPool,
    moved: &mut bool,
) -> Vec<FaceData> {
    let apart_sq = (2.0 * rounding.distance()).powi(2);
    let remap: Vec<VertexId> = mesh
        .vertices
        .iter()
        .map(|(vertex_id, vertex)| {
            let position = transform.apply(mesh.vertices.position(vertex_id));
            let id = combined.insert_or_weld(position, vertex.normal);
            *moved |= (combined.position(id) - position).norm_squared() > apart_sq;
            id
        })
        .collect();

    mesh.faces
        .iter()
        .map(|face| FaceData {
            vertices: face.vertices.map(|vertex_id| remap[vertex_id.as_usize()]),
            region: face.region,
        })
        .collect()
}
