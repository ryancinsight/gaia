//! Laplacian and Taubin λ|μ smoothing of vertex positions.
//!
//! Both smoothers move vertices toward the mean of their edge neighbours and
//! never change connectivity.
//!
//! ## Operators
//!
//! With `N(i)` the vertices sharing an edge with `vᵢ`, one umbrella step with
//! factor `s` is
//!
//! ```text
//! vᵢ ← vᵢ + s · ( (1/|N(i)|) Σ_{j ∈ N(i)} vⱼ − vᵢ )
//! ```
//!
//! * **Laplacian** applies the step `iterations` times with `s = λ`. This is
//!   the `vtkSmoothPolyDataFilter` / ritk-vtk `SmoothFilter` operator. It is a
//!   low-pass filter whose transfer function `(1 − λk)^N` attenuates *every*
//!   non-zero frequency `k`, so a closed surface shrinks toward its centroid.
//! * **Taubin λ|μ** (Taubin 1995) alternates a shrinking step `s = λ > 0` with
//!   an inflating step `s = μ < −λ`. The pair has transfer function
//!   `((1 − λk)(1 − μk))^N`, which is ≈ 1 below the pass-band frequency
//!   `k_PB = 1/λ + 1/μ` and decays above it, so noise is removed while the
//!   low-frequency shape — and with it the enclosed volume — is kept. `μ` is
//!   derived from `λ` and `k_PB` as `μ = 1 / (k_PB − 1/λ)`.
//!
//! ## Constraints
//!
//! Edges are classified once, from the input geometry:
//!
//! * a **boundary edge** has one incident face, a **non-manifold edge** three or
//!   more;
//! * a **feature edge** has two incident faces whose normals differ by more than
//!   the feature angle (only when one is given).
//!
//! A vertex on a boundary or non-manifold edge follows [`BoundaryConstraint`].
//! When a vertex has *crease* edges — boundary/non-manifold edges under
//! [`BoundaryConstraint::Along`], and feature edges — it averages only over the
//! neighbours across those edges, so it slides along the crease curve. A vertex
//! with other than two crease edges, or whose two crease edges turn by more
//! than the edge angle (`vtkSmoothPolyDataFilter`'s `EdgeAngle`, default 15°),
//! is a corner and stays fixed.
//!
//! ## Cost
//!
//! Adjacency is built once in CSR form (one contiguous neighbour buffer plus a
//! per-vertex offset table). Each step is one pass over that buffer into a
//! second position buffer; the two are swapped, so iterating allocates nothing.
//!
//! Positions change in place; stored vertex normals are not touched — call
//! [`IndexedMesh::recompute_normals_weighted`] afterwards when they matter.

use aequitas::systems::si::quantities::Angle;
use leto::geometry::Point3;

use super::IndexedMesh;
use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::Scalar;

/// How vertices on boundary (and non-manifold) edges move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoundaryConstraint {
    /// Boundary vertices average over all their neighbours, like interior
    /// ones (ritk-vtk `SmoothFilter` and `vtkSmoothPolyDataFilter` with
    /// boundary smoothing ignored).
    #[default]
    Free,
    /// Boundary vertices do not move.
    Fixed,
    /// Boundary vertices average only over their neighbours along the
    /// boundary, so open rims are smoothed as curves without being pulled
    /// inward (`vtkSmoothPolyDataFilter` boundary smoothing).
    Along,
}

/// Parameters of [`IndexedMesh::smooth_laplacian`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaplacianSmoothing<T: Scalar> {
    /// Number of smoothing steps.
    pub iterations: usize,
    /// Relaxation factor `λ ∈ [0, 1]`.
    pub relaxation: T,
    /// Movement of boundary and non-manifold vertices.
    pub boundary: BoundaryConstraint,
    /// Dihedral angle above which an edge is a feature edge; `None` disables
    /// feature detection.
    pub feature_angle: Option<Angle<T>>,
    /// Turn angle between the two crease edges of a crease vertex above which
    /// the vertex is a corner and stays fixed.
    pub edge_angle: Angle<T>,
}

impl<T: Scalar> Default for LaplacianSmoothing<T> {
    /// Twenty steps at `λ = 0.5`, every vertex free — the defaults of the
    /// ritk-vtk `SmoothFilter` this operator replaces.
    fn default() -> Self {
        Self {
            iterations: 20,
            relaxation: <T as Scalar>::from_f64(0.5),
            boundary: BoundaryConstraint::Free,
            feature_angle: None,
            edge_angle: default_edge_angle(),
        }
    }
}

/// Parameters of [`IndexedMesh::smooth_taubin`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaubinSmoothing<T: Scalar> {
    /// Number of λ|μ step pairs.
    pub iterations: usize,
    /// Shrinking factor `λ ∈ (0, 1)`.
    pub lambda: T,
    /// Pass-band frequency `k_PB ∈ (0, 1)`; Taubin recommends `0.01 – 0.1`.
    pub pass_band: T,
    /// Movement of boundary and non-manifold vertices.
    pub boundary: BoundaryConstraint,
    /// Dihedral angle above which an edge is a feature edge; `None` disables
    /// feature detection.
    pub feature_angle: Option<Angle<T>>,
    /// Turn angle between the two crease edges of a crease vertex above which
    /// the vertex is a corner and stays fixed.
    pub edge_angle: Angle<T>,
}

impl<T: Scalar> Default for TaubinSmoothing<T> {
    /// Twenty step pairs with `λ = 0.5` and `k_PB = 0.1` (`μ ≈ −0.526`).
    fn default() -> Self {
        Self {
            iterations: 20,
            lambda: <T as Scalar>::from_f64(0.5),
            pass_band: <T as Scalar>::from_f64(0.1),
            boundary: BoundaryConstraint::Free,
            feature_angle: None,
            edge_angle: default_edge_angle(),
        }
    }
}

impl<T: Scalar> TaubinSmoothing<T> {
    /// The inflating factor `μ = 1 / (k_PB − 1/λ)`, which satisfies `μ < −λ`.
    #[must_use]
    pub fn mu(&self) -> T {
        let one = <T as eunomia::NumericElement>::ONE;
        one / (self.pass_band - one / self.lambda)
    }
}

/// Why a smoothing request was rejected. The mesh is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SmoothingError {
    /// The Laplacian relaxation factor is not a finite value in `[0, 1]`.
    #[error("relaxation factor must be finite and in [0, 1]")]
    InvalidRelaxation,
    /// The Taubin `λ` is not a finite value in `(0, 1)`.
    #[error("Taubin lambda must be finite and in (0, 1)")]
    InvalidLambda,
    /// The Taubin pass-band frequency is not a finite value in `(0, 1)`.
    #[error("Taubin pass-band frequency must be finite and in (0, 1)")]
    InvalidPassBand,
    /// The feature angle is not a finite value in `(0, π]`.
    #[error("feature angle must be finite and in (0, pi]")]
    InvalidFeatureAngle,
    /// The edge angle is not a finite value in `[0, π]`.
    #[error("edge angle must be finite and in [0, pi]")]
    InvalidEdgeAngle,
}

impl<T: Scalar> IndexedMesh<T> {
    /// Smooth vertex positions with the uniform Laplacian operator.
    ///
    /// See the [module documentation](self) for the operator and the
    /// constraints. Laplacian smoothing shrinks closed surfaces; prefer
    /// [`smooth_taubin`](Self::smooth_taubin) when volume matters.
    ///
    /// # Errors
    ///
    /// [`SmoothingError`] when a parameter is out of range; the mesh is left
    /// unchanged.
    pub fn smooth_laplacian(
        &mut self,
        params: &LaplacianSmoothing<T>,
    ) -> Result<(), SmoothingError> {
        let zero = <T as eunomia::NumericElement>::ZERO;
        let one = <T as eunomia::NumericElement>::ONE;
        let lambda = params.relaxation;
        if !lambda.is_finite() || lambda < zero || lambda > one {
            return Err(SmoothingError::InvalidRelaxation);
        }
        let feature = validated_feature_angle(params.feature_angle)?;
        let edge = validated_edge_angle(params.edge_angle)?;
        if params.iterations == 0 || lambda == zero {
            return Ok(());
        }
        let adjacency = SmoothingAdjacency::build(self, params.boundary, feature, edge);
        self.relax(&adjacency, &[lambda], params.iterations);
        Ok(())
    }

    /// Smooth vertex positions with Taubin's volume-preserving λ|μ filter.
    ///
    /// See the [module documentation](self) for the operator and the
    /// constraints.
    ///
    /// # Errors
    ///
    /// [`SmoothingError`] when a parameter is out of range; the mesh is left
    /// unchanged.
    pub fn smooth_taubin(&mut self, params: &TaubinSmoothing<T>) -> Result<(), SmoothingError> {
        let zero = <T as eunomia::NumericElement>::ZERO;
        let one = <T as eunomia::NumericElement>::ONE;
        if !params.lambda.is_finite() || params.lambda <= zero || params.lambda >= one {
            return Err(SmoothingError::InvalidLambda);
        }
        if !params.pass_band.is_finite() || params.pass_band <= zero || params.pass_band >= one {
            return Err(SmoothingError::InvalidPassBand);
        }
        let feature = validated_feature_angle(params.feature_angle)?;
        let edge = validated_edge_angle(params.edge_angle)?;
        if params.iterations == 0 {
            return Ok(());
        }
        let adjacency = SmoothingAdjacency::build(self, params.boundary, feature, edge);
        let (lambda, mu) = (params.lambda, params.mu());
        self.relax(&adjacency, &[lambda, mu], params.iterations);
        Ok(())
    }

    /// Apply `iterations` rounds of one umbrella step per factor in
    /// `factors`, double-buffered.
    ///
    /// Each step moves a vertex by `factor / degree` times the sum of its
    /// neighbour offsets. That weight is computed once per vertex and factor
    /// before the first step, with the same division a step would do, so the
    /// loop multiplies only and the result is bit-identical to dividing every
    /// step.
    fn relax(&mut self, adjacency: &SmoothingAdjacency, factors: &[T], iterations: usize) {
        let n = self.vertices.len();
        let zero = <T as eunomia::NumericElement>::ZERO;
        // One row of `n` weights per factor, contiguous.
        let weights: Vec<T> = factors
            .iter()
            .flat_map(|&factor| {
                (0..n).map(move |v| match adjacency.neighbours(v).len() {
                    0 => zero,
                    degree => factor / T::from_usize(degree),
                })
            })
            .collect();
        let mut current: Vec<Point3<T>> = self.vertices.positions().copied().collect();
        let mut next = current.clone();
        for _ in 0..iterations {
            for weight in weights.chunks_exact(n.max(1)) {
                for (i, out) in next.iter_mut().enumerate() {
                    let p = current[i];
                    let neighbours = adjacency.neighbours(i);
                    if neighbours.is_empty() {
                        *out = p;
                        continue;
                    }
                    let mut sum = leto::geometry::Vector3::<T>::zeros();
                    for &j in neighbours {
                        sum += current[j as usize] - p;
                    }
                    *out = p + sum * weight[i];
                }
                core::mem::swap(&mut current, &mut next);
            }
        }
        for (i, p) in current.into_iter().enumerate() {
            self.vertices.set_position(VertexId::from_usize(i), p);
        }
        // Every position moved: the weld index is rebuilt only if a later
        // insertion welds into this mesh.
        self.vertices.invalidate_spatial_hash();
    }
}

/// `vtkSmoothPolyDataFilter`'s default `EdgeAngle`, 15°.
fn default_edge_angle<T: Scalar>() -> Angle<T> {
    Angle::from_base(<T as eunomia::RealField>::PI / T::from_int(12))
}

fn validated_edge_angle<T: Scalar>(angle: Angle<T>) -> Result<T, SmoothingError> {
    let value = angle.into_base();
    let zero = <T as eunomia::NumericElement>::ZERO;
    if !value.is_finite() || value < zero || value > <T as eunomia::RealField>::PI {
        return Err(SmoothingError::InvalidEdgeAngle);
    }
    Ok(value)
}

fn validated_feature_angle<T: Scalar>(
    angle: Option<Angle<T>>,
) -> Result<Option<T>, SmoothingError> {
    let Some(angle) = angle else {
        return Ok(None);
    };
    let value = angle.into_base();
    let zero = <T as eunomia::NumericElement>::ZERO;
    if !value.is_finite() || value <= zero || value > <T as eunomia::RealField>::PI {
        return Err(SmoothingError::InvalidFeatureAngle);
    }
    Ok(Some(value))
}

/// Per-vertex neighbour runs after constraints, in CSR form.
///
/// `neighbours[offsets[v]..offsets[v + 1]]` are the vertices `v` averages
/// over; an empty run, or `fixed[v]`, means `v` does not move.
struct SmoothingAdjacency {
    offsets: Vec<usize>,
    neighbours: Vec<u32>,
    /// Crease corners found after the runs were filled.
    fixed: Vec<bool>,
}

impl SmoothingAdjacency {
    #[inline]
    fn neighbours(&self, v: usize) -> &[u32] {
        if self.fixed[v] {
            return &[];
        }
        &self.neighbours[self.offsets[v]..self.offsets[v + 1]]
    }

    fn build<T: Scalar>(
        mesh: &IndexedMesh<T>,
        boundary: BoundaryConstraint,
        feature_angle: Option<T>,
        edge_angle: T,
    ) -> Self {
        let n = mesh.vertices.len();
        // Undirected edge incidences `(lo, hi, face)`, sorted so the faces of
        // one edge are contiguous.
        let mut incidences: Vec<(u32, u32, usize)> = Vec::with_capacity(3 * mesh.faces.len());
        for (fi, face) in mesh.faces.iter().enumerate() {
            let [a, b, c] = face.vertices.map(VertexId::raw);
            for (u, w) in [(a, b), (b, c), (c, a)] {
                if u != w {
                    incidences.push((u.min(w), u.max(w), fi));
                }
            }
        }
        incidences.sort_unstable();

        let cos_feature = feature_angle.map(|angle: T| angle.cos());
        let face_normals: Vec<Option<leto::geometry::Vector3<T>>> = if cos_feature.is_some() {
            mesh.faces
                .iter()
                .map(|face| {
                    let [a, b, c] = face.vertices.map(|v| *mesh.vertices.position(v));
                    crate::domain::geometry::normal::triangle_normal(&a, &b, &c)
                })
                .collect()
        } else {
            Vec::new()
        };

        // Each undirected edge once: (lo, hi, is_boundary_like, is_feature).
        let mut edges: Vec<(u32, u32, bool, bool)> = Vec::with_capacity(incidences.len() / 2 + 1);
        let mut start = 0;
        while start < incidences.len() {
            let (lo, hi, first_face) = incidences[start];
            let mut end = start + 1;
            while end < incidences.len() && incidences[end].0 == lo && incidences[end].1 == hi {
                end += 1;
            }
            let faces = end - start;
            let boundary_like = faces != 2;
            let feature = faces == 2
                && cos_feature.is_some_and(|cos_limit| {
                    match (
                        face_normals[first_face],
                        face_normals[incidences[start + 1].2],
                    ) {
                        (Some(n0), Some(n1)) => n0.dot(n1) < cos_limit,
                        _ => false,
                    }
                });
            edges.push((lo, hi, boundary_like, feature));
            start = end;
        }

        // Per-vertex classification.
        let mut on_boundary = vec![false; n];
        let mut crease_degree = vec![0_usize; n];
        let mut degree = vec![0_usize; n];
        let crease = |boundary_like: bool, feature: bool| {
            feature || (boundary_like && boundary == BoundaryConstraint::Along)
        };
        for &(lo, hi, boundary_like, feature) in &edges {
            for v in [lo as usize, hi as usize] {
                degree[v] += 1;
                on_boundary[v] |= boundary_like;
                if crease(boundary_like, feature) {
                    crease_degree[v] += 1;
                }
            }
        }
        // Effective run length: all neighbours, crease neighbours, or none.
        let run_len = |v: usize| -> usize {
            if on_boundary[v] && boundary == BoundaryConstraint::Fixed {
                0
            } else if crease_degree[v] == 0 {
                degree[v]
            } else if crease_degree[v] == 2 {
                2
            } else {
                0
            }
        };
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        for v in 0..n {
            let last = offsets[v];
            offsets.push(last + run_len(v));
        }
        let mut neighbours = vec![0_u32; offsets[n]];
        let mut cursor = offsets.clone();
        for &(lo, hi, boundary_like, feature) in &edges {
            let is_crease = crease(boundary_like, feature);
            for (v, other) in [(lo as usize, hi), (hi as usize, lo)] {
                let len = offsets[v + 1] - offsets[v];
                if len == 0 {
                    continue;
                }
                let restricted = crease_degree[v] != 0;
                if restricted && !is_crease {
                    continue;
                }
                neighbours[cursor[v]] = other;
                cursor[v] += 1;
            }
        }
        // A crease vertex whose two crease edges turn sharply is a corner:
        // drop its run so it stays fixed.
        let cos_edge = edge_angle.cos();
        let mut fixed = vec![false; n];
        for (v, is_fixed) in fixed.iter_mut().enumerate() {
            if crease_degree[v] != 2 || offsets[v + 1] - offsets[v] != 2 {
                continue;
            }
            let at = |raw: u32| *mesh.vertices.position(VertexId::new(raw));
            let p = *mesh.vertices.position(VertexId::from_usize(v));
            let incoming = p - at(neighbours[offsets[v]]);
            let outgoing = at(neighbours[offsets[v] + 1]) - p;
            let scale = incoming.norm() * outgoing.norm();
            *is_fixed = !(incoming.dot(outgoing) >= cos_edge * scale
                && scale > <T as eunomia::NumericElement>::ZERO);
        }
        Self {
            offsets,
            neighbours,
            fixed,
        }
    }
}

#[cfg(test)]
mod tests;
