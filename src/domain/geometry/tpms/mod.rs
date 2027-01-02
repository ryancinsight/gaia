//! Triply Periodic Minimal Surfaces (TPMS) — implicit field definitions.
//!
//! ## What is a TPMS?
//!
//! A **Triply Periodic Minimal Surface** is a surface with zero mean curvature
//! everywhere that is periodic in three independent lattice directions.  Common
//! examples include:
//!
//! | Surface | Implicit field F(x,y,z) | Discoverer |
//! |---------|------------------------|------------|
//! | Gyroid | sin(kx)cos(ky)+sin(ky)cos(kz)+sin(kz)cos(kx) | Schoen (1970) |
//! | Schwarz P | cos(kx)+cos(ky)+cos(kz) | Schwarz (1890) |
//! | Schwarz D | sin(kx)sin(ky)sin(kz)+… | Schwarz (1890) |
//! | Neovius | 3(cos(kx)+cos(ky)+cos(kz))+4cos(kx)cos(ky)cos(kz) | Neovius (1883) |
//! | Lidinoid | ½(sin(2kx)cos(ky)sin(kz)+…)−½(cos(2kx)cos(2ky)+…)+0.15 | Lidin (1990) |
//! | I-WP | 2(cos(kx)cos(ky)+…)−(cos(2kx)+…) | Schoen (1970) |
//! | Split P | 1.1(sin(2kx)sin(kz)cos(ky)+…)−0.2(…)−0.4(…) | Fogden & Hyde (1992) |
//! | FRD | 4cos(kx)cos(ky)cos(kz)−(cos(2kx)cos(2ky)+…) | Schoen (1970) |
//! | Fischer-Koch C(Y) | cos(2kx)sin(ky)cos(kz)+… | Fischer & Koch (1989) |
//!
//! The zero level-set `F = 0` of each defines the TPMS.  Offset level-sets
//! (`F = c`) yield constant-thickness shell pairs (useful for lattice infill).
//!
//! ## Architecture
//!
//! ```text
//! tpms/
//! ├── mod.rs              ← this file: Tpms trait + TpmsParams + build_tpms_sphere()
//! ├── marching_cubes.rs   ← TPMS sampling + extract(); tables and cell loop live in
//! │                         geometry::isosurface (one copy, shared with sampled grids)
//! ├── gyroid.rs           ← Gyroid: F = sin(kx)cos(ky)+…
//! ├── schwarz_p.rs        ← SchwarzP: F = cos(kx)+cos(ky)+cos(kz)
//! ├── schwarz_d.rs        ← SchwarzD: F = sin(kx)sin(ky)sin(kz)+…
//! ├── neovius.rs          ← Neovius: F = 3Σcos+4Πcos
//! ├── lidinoid.rs         ← Lidinoid: F = ½Σsin2cos·sin−½Σcos2cos2+0.15
//! ├── iwp.rs              ← Iwp: F = 2Σcos·cos−Σcos2
//! ├── split_p.rs          ← SplitP: F = 1.1Σsin2sincos−0.2Σcos2cos2−0.4Σcos2
//! ├── frd.rs              ← Frd: F = 4Πcos−Σcos2cos2
//! └── fischer_koch_cy.rs  ← FischerKochCY: F = Σcos2·sin·cos (cyclic)
//! ```

pub mod box_clip;
pub mod fischer_koch_cy;
pub mod frd;
pub mod gyroid;
pub mod iwp;
pub mod lidinoid;
pub mod marching_cubes;
pub mod neovius;
pub mod schwarz_d;
pub mod schwarz_p;
pub mod split_p;

pub use box_clip::{build_tpms_box, build_tpms_box_graded, TpmsBounds, TpmsBoxParams};
pub use fischer_koch_cy::FischerKochCY;
pub use frd::Frd;
pub use gyroid::Gyroid;
pub use iwp::Iwp;
pub use lidinoid::Lidinoid;
pub use neovius::Neovius;
pub use schwarz_d::SchwarzD;
pub use schwarz_p::SchwarzP;
pub use split_p::SplitP;

use crate::domain::core::constants::MILLIMETRE_SCALE;
use crate::domain::core::scalar::Vector3r;
use crate::domain::geometry::primitives::PrimitiveError;
use crate::domain::mesh::IndexedMesh;
use aequitas::systems::si::{
    quantities::{AngularWavenumber, Length},
    units::Millimeter,
};

/// Millimetre count of a length, the coordinate unit of the TPMS kernels.
#[inline]
pub(crate) fn millimetres(length: Length<f64>) -> f64 {
    length.in_unit::<Millimeter>()
}

/// Kernel wavenumber in radians per millimetre.
///
/// [`AngularWavenumber::from_wavelength`] divides τ, owned by aequitas, by the
/// length's base value. The marching-cubes coordinate is the millimetre count,
/// so that count is the base value passed in. For `f64` the division is the
/// same one the previous `TAU / period` performed.
#[inline]
pub(crate) fn kernel_wavenumber(period: Length<f64>) -> f64 {
    let period_mm = millimetres(period);
    AngularWavenumber::from_wavelength(Length::from_base(period_mm)).into_base()
}

// ── TPMS trait ────────────────────────────────────────────────────────────────

/// Implicit field function for a Triply Periodic Minimal Surface.
///
/// Implementors define the specific algebraic form of the TPMS field.  The
/// shared [`build_tpms_sphere`] builder handles the marching-cubes extraction
/// and sphere clipping uniformly for all surfaces.
///
/// ## Theorem — Zero Mean Curvature
///
/// For each of the provided implementors, the zero level-set `F = 0` is a
/// minimal surface with `H = 0` everywhere.  This follows from the implicit
/// function theorem: a level-set `{F = 0}` has zero mean curvature iff
/// `div(∇F / |∇F|) = 0`.  Verification is by direct computation of the
/// Laplacian and second fundamental form for each surface (see individual
/// module docs).
/// Millimetre-coordinate kernel used by marching cubes.
///
/// `x`, `y` and `z` are millimetres and `k` is radians per millimetre.
/// [`Tpms::field`] is the public entry: it takes a length and an
/// [`AngularWavenumber`] and performs this conversion once.
pub trait KernelTpms: Send + Sync {
    /// Evaluate the implicit field at millimetre coordinates with `k` in rad/mm.
    fn field_mm(&self, x: f64, y: f64, z: f64, k: f64) -> f64;

    /// Analytical gradient at millimetre coordinates, normalised when nonzero.
    fn gradient_mm(&self, x: f64, y: f64, z: f64, k: f64) -> Vector3r;
}

/// Implicit field of a triply periodic minimal surface.
///
/// The public methods take a length position and an [`AngularWavenumber`].
/// The millimetre kernel stays crate-private.
pub trait Tpms: KernelTpms {
    /// Evaluate the implicit field at `position` for spatial angular wavenumber `k`.
    ///
    /// `k` is an [`AngularWavenumber`] (rad/m), not a temporal frequency and not
    /// a period. The kernel multiplies the millimetre coordinates by `k`
    /// expressed per millimetre.
    ///
    /// Positions are [`Length`] values.
    ///
    /// These are affine positions (tracked in aequitas#212). Aequitas 0.12.0 adds
    /// `Position`; the argument stays a `Length` until Gaia's positions move to it.
    fn field(&self, position: [Length<f64>; 3], wavenumber: AngularWavenumber<f64>) -> f64 {
        let [x, y, z] = position.map(millimetres);
        let k = wavenumber.into_base() * MILLIMETRE_SCALE;
        self.field_mm(x, y, z, k)
    }

    /// Normalised outward surface normal at `position`.
    ///
    /// Implementations fall back to `Vector3r::y()` when `|∇F| ≈ 0`.
    fn gradient(&self, position: [Length<f64>; 3], wavenumber: AngularWavenumber<f64>) -> Vector3r {
        let [x, y, z] = position.map(millimetres);
        let k = wavenumber.into_base() * MILLIMETRE_SCALE;
        self.gradient_mm(x, y, z, k)
    }
}

// ── Shared build helper ───────────────────────────────────────────────────────

/// Build parameters for sphere-clipped TPMS primitives.
#[derive(Clone, Debug)]
pub struct TpmsParams {
    /// Clip-sphere radius. The surface is extracted inside this sphere.
    pub radius: Length<f64>,
    /// Unit-cell period. The kernel wavenumber is `2π / period`.
    pub period: Length<f64>,
    /// Number of voxels per axis.  Higher values yield denser, more accurate meshes.
    pub resolution: usize,
    /// Level-set threshold.  `0.0` = exact minimal surface mid-sheet.
    /// Positive values shift the surface outward; negative inward.
    pub iso_value: f64,
}

impl Default for TpmsParams {
    fn default() -> Self {
        Self {
            radius: Length::from_unit::<Millimeter>(5.0),
            period: Length::from_unit::<Millimeter>(2.5),
            resolution: 64,
            iso_value: 0.0,
        }
    }
}

/// Extract a sphere-clipped TPMS mesh using the shared marching-cubes engine.
///
/// This is the single shared build path used by all TPMS sphere primitives.
/// New TPMS primitives need only implement [`Tpms`] and delegate to this
/// function — O(1) cost per new surface type.
///
/// # Errors
///
/// Returns [`PrimitiveError::InvalidParam`] if the radius or period is not
/// finite and positive, if the marching-cubes resolution is below 4 samples
/// per axis, or if the padded grid size overflows.
pub fn build_tpms_sphere<S: Tpms>(
    surface: &S,
    params: &TpmsParams,
) -> Result<IndexedMesh, PrimitiveError> {
    let radius = millimetres(params.radius);
    let period = millimetres(params.period);
    if !radius.is_finite() || radius <= 0.0 {
        return Err(PrimitiveError::InvalidParam(format!(
            "radius must be finite and > 0, got {radius} mm"
        )));
    }
    if !period.is_finite() || period <= 0.0 {
        return Err(PrimitiveError::InvalidParam(format!(
            "period must be finite and > 0, got {period} mm"
        )));
    }
    if params.resolution < 4 {
        return Err(PrimitiveError::InvalidParam(format!(
            "resolution must be >= 4, got {}",
            params.resolution
        )));
    }
    let gs = params.resolution.checked_add(1).ok_or_else(|| {
        PrimitiveError::InvalidParam(format!(
            "resolution {} overflows grid size",
            params.resolution
        ))
    })?;
    if gs.checked_mul(gs).and_then(|s| s.checked_mul(gs)).is_none() {
        return Err(PrimitiveError::InvalidParam(format!(
            "resolution {} overflows grid allocation",
            params.resolution
        )));
    }

    let mc_params = marching_cubes::McParams {
        radius: params.radius,
        resolution: params.resolution,
        period: params.period,
        iso_value: params.iso_value,
    };

    let mut mesh = IndexedMesh::new();
    marching_cubes::extract_surface(&mut mesh, &mc_params, surface);

    Ok(mesh)
}

#[cfg(test)]
#[expect(
    clippy::many_single_char_names,
    reason = "coordinate and wavenumber names of the field formulas"
)]
mod gradient_tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Central-difference gradient of the raw field, normalised.
    fn fd_normal<S: KernelTpms>(s: &S, x: f64, y: f64, z: f64, k: f64) -> Vector3r {
        let h = 1e-6;
        let gx = (s.field_mm(x + h, y, z, k) - s.field_mm(x - h, y, z, k)) / (2.0 * h);
        let gy = (s.field_mm(x, y + h, z, k) - s.field_mm(x, y - h, z, k)) / (2.0 * h);
        let gz = (s.field_mm(x, y, z + h, k) - s.field_mm(x, y, z - h, k)) / (2.0 * h);
        let len = (gx * gx + gy * gy + gz * gz).sqrt();
        Vector3r::new(gx / len, gy / len, gz / len)
    }

    fn check<S: KernelTpms>(name: &str, s: &S) {
        let k = TAU / 2.5;
        for i in 0..7 {
            for j in 0..7 {
                for l in 0..7 {
                    let (x, y, z) = (
                        0.137 + 0.31 * f64::from(i),
                        0.271 + 0.29 * f64::from(j),
                        0.053 + 0.37 * f64::from(l),
                    );
                    let a = s.gradient_mm(x, y, z, k);
                    let b = fd_normal(s, x, y, z, k);
                    let err = (a - b).norm();
                    assert!(
                        err < 1e-6,
                        "{name} gradient at ({x},{y},{z}): {a:?} vs FD {b:?}"
                    );
                }
            }
        }
    }

    /// Every analytic gradient is the normalised derivative of its own field.
    #[test]
    fn analytic_gradients_match_central_differences() {
        check("Gyroid", &Gyroid);
        check("SchwarzP", &SchwarzP);
        check("SchwarzD", &SchwarzD);
        check("Neovius", &Neovius);
        check("Lidinoid", &Lidinoid);
        check("Iwp", &Iwp);
        check("SplitP", &SplitP);
        check("Frd", &Frd);
        check("FischerKochCY", &FischerKochCY);
    }
}
