//! Marching-cubes extraction for implicit TPMS surfaces.
//!
//! ## Algorithm
//!
//! The TPMS field is sampled on a uniform axis-aligned `(n+1)³` node grid
//! spanning `[-radius, radius]³` and handed to gaia's shared marching-cubes
//! engine ([`crate::domain::geometry::isosurface`]), which owns the single copy
//! of the Lorensen & Cline lookup tables (re-exported here as [`EDGE_TABLE`],
//! [`TRI_TABLE`], [`CORNERS`] and [`EDGES`]). Vertex normals are the analytic
//! TPMS gradient at each vertex.
//!
//! ## Orientation
//!
//! The filled phase is `{F < iso}`. Faces are wound so their right-hand normal
//! points toward increasing `F` — out of the filled phase and in the same
//! direction as the stored gradient normals (gaia#334).
//!
//! ## Vertex sharing
//!
//! Each crossed grid edge yields exactly one vertex, shared by every cell
//! around that edge; vertices are never merged by distance. Grids that are
//! commensurate with the TPMS lattice place nodes exactly on the level set,
//! and the former 1e-4 weld collapsed the coincident crossings there into
//! repeated-index, non-manifold faces (gaia#331).
//!
//! ## Theorem — Correctness
//!
//! A triangle edge intersects the zero level-set iff the two endpoint field
//! values have opposite signs.  Linear interpolation along the edge gives a
//! zero crossing that is first-order accurate; as grid spacing `h → 0` the
//! extracted surface converges to the true level-set at rate `O(h)` in
//! Hausdorff distance (Lorensen & Cline 1987).

use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::isosurface::{march, Interior, Lattice};
use crate::domain::mesh::IndexedMesh;
use eunomia::FloatElement;

pub use crate::domain::geometry::isosurface::tables::{CORNERS, EDGES, EDGE_TABLE, TRI_TABLE};

// ── Extraction engine ─────────────────────────────────────────────────────────

trait SurfaceEvaluator: Sync {
    fn field_mm(&self, x: f64, y: f64, z: f64, k: f64) -> f64;

    fn gradient_mm(&self, x: f64, y: f64, z: f64, k: f64) -> Vector3r;
}

struct ClosureEvaluator<F, G> {
    field: F,
    gradient: G,
}

impl<F, G> SurfaceEvaluator for ClosureEvaluator<F, G>
where
    F: Fn(f64, f64, f64, f64) -> f64 + Sync,
    G: Fn(f64, f64, f64, f64) -> Vector3r + Sync,
{
    #[inline]
    fn field_mm(&self, x: f64, y: f64, z: f64, k: f64) -> f64 {
        (self.field)(x, y, z, k)
    }

    #[inline]
    fn gradient_mm(&self, x: f64, y: f64, z: f64, k: f64) -> Vector3r {
        (self.gradient)(x, y, z, k)
    }
}

impl<S: super::KernelTpms + ?Sized> SurfaceEvaluator for S {
    #[inline]
    fn field_mm(&self, x: f64, y: f64, z: f64, k: f64) -> f64 {
        super::KernelTpms::field_mm(self, x, y, z, k)
    }

    #[inline]
    fn gradient_mm(&self, x: f64, y: f64, z: f64, k: f64) -> Vector3r {
        super::KernelTpms::gradient_mm(self, x, y, z, k)
    }
}

/// Marching cubes extraction parameters.
pub struct McParams {
    /// Clip-sphere radius. Triangles whose centroid exceeds this are discarded.
    pub radius: aequitas::systems::si::quantities::Length<f64>,
    /// Marching grid voxels per axis (the domain is `[-radius, radius]³`).
    pub resolution: usize,
    /// Unit-cell period. The kernel wavenumber is computed from this once.
    pub period: aequitas::systems::si::quantities::Length<f64>,
    /// Level-set threshold subtracted from the field before sign testing.
    pub iso_value: f64,
}

/// Extract a TPMS iso-surface from `field_fn` into `mesh`.
///
/// `field_fn(x, y, z, k) → f64` — the implicit field to march.
/// `gradient_fn(x, y, z, k) → Vector3r` — normalised surface normal at `(x,y,z)`.
pub fn extract(
    mesh: &mut IndexedMesh,
    params: &McParams,
    field_fn: impl Fn(f64, f64, f64, f64) -> f64 + Sync,
    gradient_fn: impl Fn(f64, f64, f64, f64) -> Vector3r + Sync,
) {
    let evaluator = ClosureEvaluator {
        field: field_fn,
        gradient: gradient_fn,
    };
    extract_impl(mesh, params, &evaluator);
}

pub(crate) fn extract_surface<S: super::Tpms>(
    mesh: &mut IndexedMesh,
    params: &McParams,
    surface: &S,
) {
    extract_impl(mesh, params, surface);
}

fn extract_impl<E: SurfaceEvaluator + ?Sized>(
    mesh: &mut IndexedMesh,
    params: &McParams,
    evaluator: &E,
) {
    let n = params.resolution;
    if n == 0 {
        return;
    }
    let Some(gs) = n.checked_add(1) else {
        return;
    };
    let Some(plane_len) = gs.checked_mul(gs) else {
        return;
    };
    let Some(total_len) = plane_len.checked_mul(gs) else {
        return;
    };
    let r = super::millimetres(params.radius);
    let k = super::kernel_wavenumber(params.period);
    let iso = params.iso_value;
    let r_sq = r * r;
    let step = 2.0 * r / f64::from_count(n);

    // Pre-sample `F − iso` on the (n+1)³ node grid. Each iz-slice is an
    // independent chunk of the one field buffer, written in place in
    // parallel, so the field is allocated once and never copied.
    let mut field = vec![0.0_f64; total_len];
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut field,
        plane_len,
        |iz, slice| {
            let wz = -r + f64::from_count(iz) * step;
            for (iy, row) in slice.chunks_exact_mut(gs).enumerate() {
                let wy = -r + f64::from_count(iy) * step;
                for (ix, value) in row.iter_mut().enumerate() {
                    let wx = -r + f64::from_count(ix) * step;
                    *value = evaluator.field_mm(wx, wy, wz, k) - iso;
                }
            }
        },
    );

    // x-fastest layout: node (ix, iy, iz) is field[ix + gs·(iy + gs·iz)].
    let lattice = Lattice::new_unchecked(&field, [gs; 3], [1, gs, plane_len]);
    march(
        &lattice,
        0.0,
        Interior::Below,
        false,
        mesh,
        |crossing| {
            let [wx, wy, wz] = crossing.index_position().map(|i| -r + i * step);
            (
                Point3r::new(wx, wy, wz),
                evaluator.gradient_mm(wx, wy, wz, k),
            )
        },
        |mesh, [v0, v1, v2]| {
            // Cull triangles whose centroid lies outside the clip sphere.
            let p0 = mesh.vertices.position(v0);
            let p1 = mesh.vertices.position(v1);
            let p2 = mesh.vertices.position(v2);
            let cx = (p0.x + p1.x + p2.x) / 3.0;
            let cy = (p0.y + p1.y + p2.y) / 3.0;
            let cz = (p0.z + p1.z + p2.z) / 3.0;
            cx * cx + cy * cy + cz * cz <= r_sq
        },
    );
}

#[cfg(test)]
mod tests;
