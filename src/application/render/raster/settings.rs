//! What to draw and how: cull mode, material, and the settings bundle.

use crate::domain::core::scalar::{Real, Vector3r};

use super::color::Rgba8;

/// Per-triangle or per-pixel shading mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShadingMode {
    /// One colour per triangle, lit by the triangle face normal.
    #[default]
    Flat,
    /// Perspective-correct interpolated vertex normals with two-light Blinn-Phong shading.
    Smooth,
}

/// Which triangles to discard before rasterising them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CullMode {
    /// Drop triangles whose outward normal faces away from the camera.
    ///
    /// Correct and roughly twice as fast for a closed, consistently wound
    /// surface — which is what this crate produces. Use [`Self::None`] for an
    /// open surface, or for one whose winding has not been corrected.
    #[default]
    Back,
    /// Keep every triangle; the depth test resolves visibility on its own.
    None,
}

/// A flat-shaded surface material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    /// The unlit surface colour.
    pub base_color: Rgba8,
    /// Fraction of the base colour present with no light contribution.
    pub ambient: Real,
    /// Fraction of the base colour that the diffuse term may add.
    pub diffuse: Real,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            base_color: Rgba8::rgb(180, 190, 200),
            ambient: 0.25,
            diffuse: 0.75,
        }
    }
}

impl Material {
    /// The default neutral surface.
    #[must_use]
    pub fn surface() -> Self {
        Self::default()
    }

    /// Builder form of `base_color`.
    #[must_use]
    pub const fn with_base_color(mut self, base_color: Rgba8) -> Self {
        self.base_color = base_color;
        self
    }

    /// The flat colour for a triangle with unit outward `normal`, lit by a
    /// headlight along `light_dir`.
    ///
    /// The Lambert term is `|n·l|`: an absolute value, so a triangle facing away
    /// from the light is shaded as if it faced towards it. That is deliberate.
    /// A viewer is often handed a mesh whose winding is not yet consistent, and
    /// `max(0, n·l)` would render half of such a mesh black and make the winding
    /// look like a lighting bug.
    #[must_use]
    pub fn shade(&self, normal: &Vector3r, light_dir: &Vector3r) -> Rgba8 {
        let lambert = normal.dot(*light_dir).abs().clamp(0.0, 1.0);
        let intensity = (self.ambient + self.diffuse * lambert).clamp(0.0, 1.0);
        self.base_color.scaled(intensity)
    }

    /// Shade a surface point using a two-sided key light, fill light, and subtle
    /// Blinn-Phong specular highlight, preserving `self.base_color.a`.
    #[must_use]
    pub fn shade_smooth(
        &self,
        normal: &Vector3r,
        light_dir: &Vector3r,
        fill_dir: &Vector3r,
        view_dir: &Vector3r,
    ) -> Rgba8 {
        let key = normal.dot(*light_dir).abs().clamp(0.0, 1.0);
        let fill = normal.dot(*fill_dir).abs().clamp(0.0, 1.0);
        let diff = (self.ambient + self.diffuse * (0.78 * key + 0.22 * fill)).clamp(0.0, 1.0);
        let mut half_sum = *light_dir + *view_dir;
        let hl = half_sum.norm();
        let spec = if hl.is_finite() && hl > 1.0e-12 {
            half_sum /= hl;
            let ndh = normal.dot(half_sum).abs().clamp(0.0, 1.0);
            0.20 * ndh.powf(24.0)
        } else {
            0.0
        };
        let base = self.base_color.scaled(diff);
        let add_spec = |ch: u8| -> u8 {
            let v = Real::from(ch) + spec * 255.0;
            if v.is_nan() || v <= 0.0 {
                0
            } else if v >= 255.0 {
                255
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "channel value is clamped into [0, 255] before flooring"
                )]
                {
                    u8::try_from(v.floor() as i64).unwrap_or(255)
                }
            }
        };
        Rgba8::rgba(
            add_spec(base.r),
            add_spec(base.g),
            add_spec(base.b),
            self.base_color.a,
        )
    }
}

/// Per-mesh draw state for multi-mesh compositing via [`super::renderer::Renderer::draw_mesh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawOptions {
    /// Surface material (base colour including alpha, ambient, and diffuse weights).
    pub material: Material,
    /// Face culling mode.
    pub cull: CullMode,
    /// Flat or perspective-correct smooth shading.
    pub shading: ShadingMode,
    /// Whether passing fragments update the depth buffer (set `false` for translucent shells).
    pub depth_write: bool,
    /// Whether fragments are tested against the depth buffer.
    pub depth_test: bool,
}

impl Default for DrawOptions {
    fn default() -> Self {
        Self {
            material: Material::surface(),
            cull: CullMode::Back,
            shading: ShadingMode::Flat,
            depth_write: true,
            depth_test: true,
        }
    }
}

impl DrawOptions {
    /// Builder preset for a translucent shell (`depth_write = false`, `depth_test = true`).
    #[must_use]
    pub fn translucent(color: Rgba8) -> Self {
        Self {
            material: Material::surface().with_base_color(color),
            cull: CullMode::Back,
            shading: ShadingMode::Smooth,
            depth_write: false,
            depth_test: true,
        }
    }

    /// Builder setting the material base colour (including alpha).
    #[must_use]
    pub fn with_color(mut self, color: Rgba8) -> Self {
        self.material = self.material.with_base_color(color);
        self
    }

    /// Builder setting the cull mode.
    #[must_use]
    pub const fn with_cull(mut self, cull: CullMode) -> Self {
        self.cull = cull;
        self
    }

    /// Builder setting the shading mode.
    #[must_use]
    pub const fn with_shading(mut self, shading: ShadingMode) -> Self {
        self.shading = shading;
        self
    }

    /// Builder setting whether fragments write to the depth buffer.
    #[must_use]
    pub const fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Builder setting whether fragments test against the depth buffer.
    #[must_use]
    pub const fn with_depth_test(mut self, depth_test: bool) -> Self {
        self.depth_test = depth_test;
        self
    }
}

/// What to draw and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderSettings {
    /// Colour written where no triangle covers a pixel.
    pub background: Rgba8,
    /// The surface material.
    pub material: Material,
    /// Which triangles to discard.
    pub cull: CullMode,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            background: super::color::DARK_GRAY,
            material: Material::surface(),
            cull: CullMode::Back,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shade_uses_an_ambient_floor_and_an_absolute_lambert_term() {
        let m = Material {
            base_color: Rgba8::rgb(200, 200, 200),
            ambient: 0.25,
            diffuse: 0.75,
        };
        let light = Vector3r::new(1.0, 0.0, 0.0);
        let facing = m.shade(&Vector3r::new(1.0, 0.0, 0.0), &light);
        let away = m.shade(&Vector3r::new(-1.0, 0.0, 0.0), &light);
        let edge_on = m.shade(&Vector3r::new(0.0, 0.0, 1.0), &light);
        assert_eq!(facing.r, 200);
        assert_eq!(away, facing, "the Lambert term is absolute");
        assert_eq!(edge_on.r, 50, "ambient only at 90 degrees");
    }
}
