//! The Phong reflection family: directional lights, a material, and the
//! per-sample lighting evaluation.
//!
//! ## Model
//!
//! For a unit surface normal `n`, a unit vector `v` from the surface towards
//! the eye, and lights `i` with unit direction `l_i` (towards the light) and
//! colour `c_i`, every channel is
//!
//! ```text
//! I = k_a + Σ_i c_i · [ k_d · max(n·l_i, 0) + k_s · S_i ]      clamped to [0, 1]
//! ```
//!
//! with the specular lobe `S_i` taken from [`SpecularModel`]:
//!
//! - **Blinn-Phong** (the default): `S_i = max(n·h_i, 0)^s`, with the half
//!   vector `h_i = normalize(l_i + v)`.
//! - **Phong**: `S_i = max(r_i·v, 0)^s`, with the mirror direction
//!   `r_i = 2(n·l_i)n − l_i`.
//!
//! `S_i` is zero when `n·l_i <= 0`: a surface facing away from a light gets no
//! highlight from it. `k_a`, `k_d` and `k_s` are per-channel colours, so a
//! tinted ambient, a coloured diffuse albedo, and a white dielectric highlight
//! are all expressible; [`PhongMaterial::from_base_color`] derives them from
//! one base colour.
//!
//! ## Why Blinn-Phong is the default and Phong stays available
//!
//! Both lobes are kept because a host porting a classic-Phong renderer needs
//! bit-for-bit-comparable highlights, and the two are not interchangeable at
//! the same exponent. Blinn-Phong is the default because it is the more
//! accurate of the two:
//!
//! - it is the normal-distribution term of the microfacet model, so it
//!   matches measured glossy reflectance (Ngan, Durand & Matusik 2005) where
//!   Phong's lobe is too round at grazing view;
//! - its highlight stays elongated at grazing angles, as real highlights do,
//!   where Phong's lobe is clipped at `r·v = 0` and the highlight on a
//!   receding surface vanishes abruptly;
//! - it is the fixed-function OpenGL and Direct3D model, so it is what a host
//!   comparing against a GPU path expects.
//!
//! The Blinn exponent that gives a highlight of the same angular size as a
//! Phong exponent `s` is about `4s`, because `n·h` deviates from 1 at half the
//! angle `r·v` does.
//!
//! ## Colour encoding
//!
//! Channels are evaluated in the same encoding the material colours are given
//! in and written without a transfer function, as the flat headlight shading
//! does. A host that supplies linear-light colours and wants sRGB output
//! applies the transfer after the frame.

use crate::domain::core::scalar::{Real, Vector3r};

use super::color::Rgba8;

/// A linear RGB triple in `[0, 1]` per channel.
pub type Rgb = [Real; 3];

/// A parallel light infinitely far away.
///
/// The direction is stored normalised, so the per-fragment loop never
/// normalises it again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectionalLight {
    direction: Vector3r,
    color: Rgb,
}

impl DirectionalLight {
    /// A light shining from `toward_light` with `color`.
    ///
    /// `toward_light` points from the surface *towards* the light and need not
    /// be unit length. Returns `None` when it is zero or not finite, because a
    /// light with no direction cannot be evaluated.
    #[must_use]
    pub fn new(toward_light: Vector3r, color: Rgb) -> Option<Self> {
        let norm = toward_light.norm();
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        Some(Self {
            direction: toward_light / norm,
            color,
        })
    }

    /// A white light shining from `toward_light`.
    #[must_use]
    pub fn white(toward_light: Vector3r) -> Option<Self> {
        Self::new(toward_light, [1.0; 3])
    }

    /// A white light placed at the eye, shining along `forward` (the camera's
    /// view direction): the classic viewer headlight.
    #[must_use]
    pub fn headlight(forward: Vector3r) -> Option<Self> {
        Self::white(-forward)
    }

    /// The unit vector towards the light.
    #[must_use]
    pub const fn direction(&self) -> Vector3r {
        self.direction
    }

    /// The light's colour.
    #[must_use]
    pub const fn color(&self) -> Rgb {
        self.color
    }
}

impl Default for DirectionalLight {
    /// White, from `(1, 1, 1)`.
    fn default() -> Self {
        let third = 1.0 / Real::sqrt(3.0);
        Self {
            direction: Vector3r::new(third, third, third),
            color: [1.0; 3],
        }
    }
}

/// Which specular lobe a [`PhongMaterial`] uses. See the [module
/// documentation](self) for the comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecularModel {
    /// `max(n·h, 0)^s` with the half vector `h`.
    #[default]
    BlinnPhong,
    /// `max(r·v, 0)^s` with the mirror direction `r`.
    Phong,
}

/// Where lighting is evaluated across a triangle.
///
/// All three are kept because they trade accuracy for cost along a well-known
/// line, and a host may need any of them: `Phong` for a faithful image,
/// `Gouraud` for a cheap smooth preview, `Flat` to show the tessellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Once per triangle, with the face normal, at the centroid. The facets of
    /// the tessellation are visible.
    Flat,
    /// Once per vertex, with the vertex normal; the resulting colours are
    /// interpolated perspective-correctly. Smooth, but a highlight smaller
    /// than a triangle is missed or smeared.
    Gouraud,
    /// Once per pixel, with the perspective-correct interpolated normal and
    /// position. The most accurate; the default.
    #[default]
    Phong,
}

/// A material for the Phong reflection family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhongMaterial {
    /// Ambient colour `k_a`, added unlit.
    pub ambient: Rgb,
    /// Diffuse albedo `k_d`.
    pub diffuse: Rgb,
    /// Specular colour `k_s`.
    pub specular: Rgb,
    /// Specular exponent `s`; larger is a tighter highlight. Negative or
    /// non-finite values are treated as zero.
    pub shininess: Real,
    /// Opacity in `[0, 1]`, written as the fragment's alpha.
    pub opacity: Real,
    /// The specular lobe.
    pub specular_model: SpecularModel,
}

impl Default for PhongMaterial {
    /// A light-grey plastic: `k_a = 0.1`, `k_d = 0.8`, `k_s = 0.5`, `s = 32`,
    /// opaque, Blinn-Phong.
    fn default() -> Self {
        Self {
            ambient: [0.1; 3],
            diffuse: [0.8; 3],
            specular: [0.5; 3],
            shininess: 32.0,
            opacity: 1.0,
            specular_model: SpecularModel::BlinnPhong,
        }
    }
}

impl PhongMaterial {
    /// Derive a dielectric material from one base colour.
    ///
    /// The ambient and diffuse colours are `base * ambient` and
    /// `base * diffuse`; the highlight is white at `specular`, as it is for a
    /// dielectric (plastic, tissue, paint), whose specular reflection does not
    /// take the surface colour. Opacity is `base.a / 255`.
    #[must_use]
    pub fn from_base_color(
        base: Rgba8,
        ambient: Real,
        diffuse: Real,
        specular: Real,
        shininess: Real,
    ) -> Self {
        let rgb = [
            Real::from(base.r) / 255.0,
            Real::from(base.g) / 255.0,
            Real::from(base.b) / 255.0,
        ];
        Self {
            ambient: rgb.map(|c| c * ambient),
            diffuse: rgb.map(|c| c * diffuse),
            specular: [specular; 3],
            shininess,
            opacity: Real::from(base.a) / 255.0,
            specular_model: SpecularModel::BlinnPhong,
        }
    }

    /// Builder form of `specular_model`.
    #[must_use]
    pub const fn with_specular_model(mut self, model: SpecularModel) -> Self {
        self.specular_model = model;
        self
    }

    /// The lit colour of a surface sample, each channel clamped to `[0, 1]`.
    ///
    /// `normal` and `to_eye` must be unit vectors; `normal` is the side being
    /// shaded (already flipped for a two-sided back face).
    #[must_use]
    pub fn shade(&self, normal: &Vector3r, to_eye: &Vector3r, lights: &[DirectionalLight]) -> Rgb {
        let shininess = if self.shininess.is_finite() && self.shininess > 0.0 {
            self.shininess
        } else {
            0.0
        };
        let mut out = self.ambient;
        for light in lights {
            let l = light.direction;
            let n_dot_l = normal.dot(l);
            if n_dot_l.is_nan() || n_dot_l <= 0.0 {
                continue;
            }
            let lobe = match self.specular_model {
                SpecularModel::BlinnPhong => {
                    let half = l + *to_eye;
                    let len = half.norm();
                    if len > 0.0 {
                        normal.dot(half / len).max(0.0)
                    } else {
                        0.0
                    }
                }
                SpecularModel::Phong => {
                    let reflected = *normal * (2.0 * n_dot_l) - l;
                    reflected.dot(*to_eye).max(0.0)
                }
            };
            let specular = if lobe > 0.0 {
                lobe.powf(shininess)
            } else {
                0.0
            };
            for (channel, ((out, kd), ks)) in out
                .iter_mut()
                .zip(self.diffuse)
                .zip(self.specular)
                .enumerate()
            {
                *out += light.color[channel] * (kd * n_dot_l + ks * specular);
            }
        }
        out.map(|c| if c.is_nan() { 0.0 } else { c.clamp(0.0, 1.0) })
    }

    /// The material's opacity as an 8-bit alpha.
    #[must_use]
    pub fn alpha(&self) -> u8 {
        unit_to_u8(self.opacity)
    }
}

/// Quantise a unit-interval value to 8 bits, rounding to nearest; `NaN` and
/// values at or below zero give 0, values at or above one give 255.
#[must_use]
pub fn unit_to_u8(value: Real) -> u8 {
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    if value >= 1.0 {
        return u8::MAX;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is in (0, 1), so value * 255 rounded is an integer in [0, 255]"
    )]
    let quantised = (value * 255.0).round() as i64;
    u8::try_from(quantised).unwrap_or(u8::MAX)
}

/// Quantise a lit colour and an alpha into an [`Rgba8`].
#[must_use]
pub fn rgb_to_rgba8(rgb: Rgb, alpha: u8) -> Rgba8 {
    Rgba8::rgba(
        unit_to_u8(rgb[0]),
        unit_to_u8(rgb[1]),
        unit_to_u8(rgb[2]),
        alpha,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(x: Real, y: Real, z: Real) -> Vector3r {
        Vector3r::new(x, y, z).normalize()
    }

    #[test]
    fn a_light_needs_a_finite_nonzero_direction() {
        assert!(DirectionalLight::white(Vector3r::zeros()).is_none());
        assert!(DirectionalLight::white(Vector3r::new(Real::NAN, 0.0, 0.0)).is_none());
        let light = DirectionalLight::white(Vector3r::new(0.0, 3.0, 4.0)).expect("light");
        assert!((light.direction() - Vector3r::new(0.0, 0.6, 0.8)).norm() < 1e-15);
    }

    /// Head-on light and eye: both lobes peak at exactly 1, so the sample is
    /// `k_a + k_d + k_s` per channel, clamped.
    #[test]
    fn head_on_light_and_eye_give_the_full_sum() {
        let n = Vector3r::new(0.0, 0.0, 1.0);
        let light = DirectionalLight::white(n).expect("light");
        for model in [SpecularModel::BlinnPhong, SpecularModel::Phong] {
            let m = PhongMaterial {
                ambient: [0.1, 0.0, 0.05],
                diffuse: [0.5, 0.25, 0.1],
                specular: [0.2, 0.2, 0.2],
                shininess: 50.0,
                opacity: 1.0,
                specular_model: model,
            };
            let c = m.shade(&n, &n, &[light]);
            for (got, want) in c.iter().zip([0.8, 0.45, 0.35]) {
                assert!((got - want).abs() < 1e-12, "{model:?}: {c:?}");
            }
        }
    }

    /// The two lobes differ in the known way: with the eye at angle 2θ from
    /// the mirror direction, Phong evaluates cos(2θ)^s and Blinn cos(θ)^s.
    #[test]
    fn the_two_specular_lobes_follow_their_closed_forms() {
        let n = Vector3r::new(0.0, 0.0, 1.0);
        let light = DirectionalLight::white(n).expect("light");
        let theta: Real = 0.2;
        // The mirror direction of a head-on light is n itself, so an eye 2θ off
        // the normal is 2θ off the mirror, and its half vector is θ off n.
        let to_eye = unit((2.0 * theta).sin(), 0.0, (2.0 * theta).cos());
        let base = PhongMaterial {
            ambient: [0.0; 3],
            diffuse: [0.0; 3],
            specular: [1.0; 3],
            shininess: 10.0,
            opacity: 1.0,
            specular_model: SpecularModel::Phong,
        };
        let phong = base.shade(&n, &to_eye, &[light])[0];
        let blinn =
            base.with_specular_model(SpecularModel::BlinnPhong)
                .shade(&n, &to_eye, &[light])[0];
        assert!((phong - (2.0 * theta).cos().powf(10.0)).abs() < 1e-12);
        assert!((blinn - theta.cos().powf(10.0)).abs() < 1e-12);
    }

    /// A light behind the surface contributes neither diffuse nor specular.
    #[test]
    fn a_light_behind_the_surface_adds_nothing() {
        let n = Vector3r::new(0.0, 0.0, 1.0);
        let behind = DirectionalLight::white(-n).expect("light");
        let m = PhongMaterial::default();
        assert_eq!(m.shade(&n, &n, &[behind]), m.ambient);
    }

    /// Lights add, and a coloured light tints only its own channels.
    #[test]
    fn lights_accumulate_per_channel() {
        let n = Vector3r::new(0.0, 0.0, 1.0);
        let red = DirectionalLight::new(n, [1.0, 0.0, 0.0]).expect("light");
        let blue = DirectionalLight::new(n, [0.0, 0.0, 1.0]).expect("light");
        let m = PhongMaterial {
            ambient: [0.0; 3],
            diffuse: [0.5; 3],
            specular: [0.0; 3],
            ..PhongMaterial::default()
        };
        assert_eq!(m.shade(&n, &n, &[red, blue]), [0.5, 0.0, 0.5]);
    }

    #[test]
    fn base_colour_derivation_and_quantisation() {
        let m = PhongMaterial::from_base_color(Rgba8::rgba(255, 0, 51, 128), 0.2, 0.6, 0.3, 16.0);
        assert_eq!(m.ambient, [0.2, 0.0, 0.2 * 0.2]);
        assert_eq!(m.specular, [0.3; 3]);
        assert_eq!(m.alpha(), 128);
        assert_eq!(unit_to_u8(Real::NAN), 0);
        assert_eq!(unit_to_u8(0.5), 128);
        assert_eq!(unit_to_u8(2.0), 255);
    }
}
