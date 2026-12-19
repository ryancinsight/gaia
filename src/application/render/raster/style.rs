//! How one draw looks: its shading, its culling, and its sidedness.

use super::lighting::{DirectionalLight, Interpolation, PhongMaterial};
use super::settings::{CullMode, Material};

/// The shading model of one draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shading<'l> {
    /// One colour per triangle from a headlight on the view axis, with the
    /// absolute Lambert term of [`Material::shade`]: the original viewer
    /// shading, readable even on a mesh whose winding is inconsistent.
    Headlight(Material),
    /// The Phong reflection family under explicit directional lights.
    Lit {
        /// The surface material.
        material: PhongMaterial,
        /// The lights, in world space. An empty slice leaves only the ambient
        /// term.
        lights: &'l [DirectionalLight],
        /// Where lighting is evaluated across a triangle.
        interpolation: Interpolation,
    },
}

/// How one mesh is drawn into a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceStyle<'l> {
    /// The shading model.
    pub shading: Shading<'l>,
    /// Which triangles to discard before rasterising them.
    pub cull: CullMode,
    /// Light a triangle seen from behind with its normal reversed.
    ///
    /// The `gl_FrontFacing` rule: the side the eye sees is the side that is
    /// lit, so an open surface — a scanned skin, a cut-away shell, a sheet —
    /// shows a lit inside rather than a dark one. Only meaningful with
    /// [`CullMode::None`], since back-facing triangles are otherwise culled.
    pub two_sided: bool,
}

impl SurfaceStyle<'_> {
    /// The original viewer look: headlight flat shading, back faces culled.
    #[must_use]
    pub const fn headlight(material: Material) -> Self {
        Self {
            shading: Shading::Headlight(material),
            cull: CullMode::Back,
            two_sided: false,
        }
    }
}

impl<'l> SurfaceStyle<'l> {
    /// Per-pixel Phong-family lighting under `lights`, back faces culled.
    #[must_use]
    pub const fn lit(material: PhongMaterial, lights: &'l [DirectionalLight]) -> Self {
        Self {
            shading: Shading::Lit {
                material,
                lights,
                interpolation: Interpolation::Phong,
            },
            cull: CullMode::Back,
            two_sided: false,
        }
    }

    /// Draw both sides and light whichever one faces the eye.
    ///
    /// For an open or inconsistently wound surface. This replaces the
    /// "duplicate every triangle with the opposite winding" workaround, at
    /// half its memory and none of its coplanar-depth ties.
    #[must_use]
    pub const fn double_sided(mut self) -> Self {
        self.cull = CullMode::None;
        self.two_sided = true;
        self
    }

    /// Builder form of the interpolation of a [`Shading::Lit`] style; a
    /// headlight style is returned unchanged.
    #[must_use]
    pub const fn with_interpolation(mut self, interpolation: Interpolation) -> Self {
        if let Shading::Lit {
            material, lights, ..
        } = self.shading
        {
            self.shading = Shading::Lit {
                material,
                lights,
                interpolation,
            };
        }
        self
    }
}
