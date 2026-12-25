//! Normal-orientation analysis for `IndexedMesh` surfaces.
//!
//! Provides [`NormalAnalysis`] and [`analyze_normals`] — routinely used by CSG
//! examples and validation tools to report face-winding consistency and
//! vertex-normal alignment across a mesh.
//!
//! ## Algorithm
//!
//! A face counts as outward when [`IndexedMesh::orient_outward`] would keep its
//! winding. Both use the same decision, made for each shell of the mesh from
//! its own volume and its nesting depth:
//!
//! - Separate bodies are judged separately.
//! - The wall of a cavity is outward when its normals point into the cavity,
//!   away from the material.
//! - For a surface with a boundary, outward is away from the mean of its
//!   corners, and a flat one is judged by the majority of its faces.
//!
//! No single face decides, so non-convex shapes need no special treatment.
//!
//! ## Interpretation
//!
//! | `inward_faces / total_faces` | Likely cause                                   |
//! |------------------------------|------------------------------------------------|
//! | 0%                           | Every face outward                             |
//! | < 5%                         | Acceptable; isolated CDT seam artefacts        |
//! | > 10%                        | Winding problem; check Boolean op result       |
//! | ≈ 50%                        | Mixed winding, or one of two bodies inside out |
//!
//! `face_vertex_alignment_mean` near 1.0 means stored vertex normals agree with
//! computed face normals (good for smooth-shaded rendering and CFD post-processing).

use crate::domain::core::scalar::{Real, Vector3r};
use crate::domain::geometry::normal::triangle_normal;
use crate::domain::mesh::shells::{face_windings, FaceWinding};
use crate::domain::mesh::IndexedMesh;
use eunomia::FloatElement;

// ── Public types ──────────────────────────────────────────────────────────────

/// Per-mesh normal-orientation statistics.
///
/// Returned by [`analyze_normals`].
///
/// # Invariants
///
/// - `outward_faces + inward_faces + degenerate_faces == total triangles checked`
/// - `face_vertex_alignment_mean` ∈ [−1, 1]; 1.0 = perfect agreement
/// - `face_vertex_alignment_min`  ∈ [−1, 1]; < 0 indicates at least one
///   face whose stored vertex normals point opposite to the winding normal
#[derive(Debug, Clone, PartialEq)]
pub struct NormalAnalysis {
    /// Number of faces whose normal points out of the solid.
    pub outward_faces: usize,
    /// Number of faces whose normal points into the solid; the faces that
    /// [`IndexedMesh::orient_outward`] would flip.
    pub inward_faces: usize,
    /// Number of degenerate (zero-area) faces skipped during analysis.
    pub degenerate_faces: usize,
    /// Mean dot product of the computed face normal vs the averaged stored
    /// vertex normals across all non-degenerate faces.
    pub face_vertex_alignment_mean: Real,
    /// Minimum dot product across all non-degenerate faces.
    pub face_vertex_alignment_min: Real,
}

impl NormalAnalysis {
    /// Total number of faces inspected (degenerate faces included).
    #[inline]
    #[must_use]
    pub fn total_faces(&self) -> usize {
        self.outward_faces + self.inward_faces + self.degenerate_faces
    }

    /// Fraction of non-degenerate faces that are inward-facing (0.0 – 1.0).
    ///
    /// Returns `0.0` when the mesh is empty.
    #[inline]
    #[must_use]
    pub fn inward_fraction(&self) -> Real {
        let n = Real::from_count(self.outward_faces + self.inward_faces);
        if n > 0.0 {
            Real::from_count(self.inward_faces) / n
        } else {
            0.0
        }
    }

    /// Returns true when the inward-face fraction is below a threshold.
    ///
    /// The threshold uses an [`aequitas`] `Dimensionless` quantity to
    /// prevent confusion with fraction vs percentage.
    #[inline]
    #[must_use]
    pub fn is_consistent_within(
        &self,
        max_inward_fraction: aequitas::systems::si::quantities::Dimensionless<Real>,
    ) -> bool {
        self.inward_fraction() <= max_inward_fraction.into_base()
    }

    /// Returns `true` when every non-degenerate face is outward-facing.
    #[inline]
    #[must_use]
    pub fn all_outward(&self) -> bool {
        self.inward_faces == 0
    }
}

// ── Public function ───────────────────────────────────────────────────────────

/// Analyse the normal orientation of every face in `mesh`.
///
/// The outward side is decided per shell from its signed volume and nesting
/// depth, as [`IndexedMesh::orient_outward`] does; see the module docs. This is
/// correct for any set of closed orientable 2-manifolds that do not cross,
/// including non-convex CSG difference solids, tori, cavities and separate
/// bodies.
///
/// # Arguments
///
/// * `mesh` — The surface mesh to analyse.  Takes a shared reference.
///
/// # Returns
///
/// A [`NormalAnalysis`] struct with per-category counts and alignment
/// statistics.
///
/// # Examples
///
/// ```rust
/// use gaia::{UvSphere, primitives::PrimitiveMesh, analyze_normals};
///
/// let sphere = UvSphere { radius: 1.0, segments: 32, stacks: 16, ..Default::default() }
///     .build().unwrap();
/// let report = analyze_normals(&sphere);
/// assert_eq!(report.inward_faces, 0, "sphere should be all-outward");
/// ```
#[must_use]
pub fn analyze_normals(mesh: &IndexedMesh) -> NormalAnalysis {
    let face_list = mesh.faces.as_slice();
    let n_faces = face_list.len();

    if n_faces == 0 {
        return NormalAnalysis {
            outward_faces: 0,
            inward_faces: 0,
            degenerate_faces: 0,
            face_vertex_alignment_mean: 0.0,
            face_vertex_alignment_min: 0.0,
        };
    }

    // Per-face computed normals (None = degenerate).
    let mut face_normals: Vec<Option<Vector3r>> = Vec::with_capacity(n_faces);
    for face in face_list {
        let a = mesh.vertices.position(face.vertices[0]);
        let b = mesh.vertices.position(face.vertices[1]);
        let c = mesh.vertices.position(face.vertices[2]);
        face_normals.push(triangle_normal(a, b, c));
    }

    // Faces without area have no normal to point anywhere.
    let (mut outward, mut inward, mut degen) = (0usize, 0usize, 0usize);
    for (winding, normal) in face_windings(&mesh.vertices, face_list)
        .into_iter()
        .zip(&face_normals)
    {
        match (winding, normal) {
            (FaceWinding::Outward, Some(_)) => outward += 1,
            (FaceWinding::Inward, Some(_)) => inward += 1,
            _ => degen += 1,
        }
    }

    // Face ↔ vertex-normal alignment statistics.
    let mut asum: Real = 0.0;
    let mut acnt = 0usize;
    let mut amin: Real = 1.0;

    for (fi, face) in face_list.iter().enumerate() {
        let Some(face_n) = face_normals[fi] else {
            continue;
        };
        let avg_n = (*mesh.vertices.normal(face.vertices[0])
            + *mesh.vertices.normal(face.vertices[1])
            + *mesh.vertices.normal(face.vertices[2]))
            / 3.0;
        let l = avg_n.norm();
        if l > 1e-12 {
            let al = face_n.dot(avg_n / l);
            asum += al;
            acnt += 1;
            amin = amin.min(al);
        }
    }

    NormalAnalysis {
        outward_faces: outward,
        inward_faces: inward,
        degenerate_faces: degen,
        face_vertex_alignment_mean: if acnt > 0 {
            asum / Real::from_count(acnt)
        } else {
            0.0
        },
        face_vertex_alignment_min: if acnt > 0 { amin } else { 0.0 },
    }
}

#[cfg(test)]
mod tests;
