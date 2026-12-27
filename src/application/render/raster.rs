//! Z-buffered software rasterisation of indexed triangle meshes.
//!
//! The renderer owns only what a frame cannot be drawn without and the host
//! cannot supply — the depth buffer — and writes colour into a slice the caller
//! owns. That keeps the handoff to a host framebuffer a plain copy rather than
//! a second full-resolution allocation per frame, and it means this module
//! never needs to know what a window is.
//!
//! ## Pipeline
//!
//! 1. **Transform.** Each face's three positions go to clip space through the
//!    camera's view-projection matrix.
//! 2. **Cull.** Back-facing triangles are dropped in world space, before any
//!    per-vertex work. A face is front-facing exactly when the eye lies on its
//!    outward side, `n · (eye − a) > 0` for a corner `a`. Under a perspective
//!    projection the view axis is not a substitute: `n · forward` agrees only
//!    for faces on that axis and drops visible faces off it (gaia#327).
//! 3. **Clip.** Triangles straddling the near plane are clipped against it, so
//!    the perspective divide never runs on a vanishing `w`. The far plane is
//!    left to the depth test.
//! 4. **Rasterise.** Each surviving triangle is scanned over its screen-space
//!    bounding box with half-space edge functions and tested against the depth
//!    buffer.
//!
//! ## Depth
//!
//! The depth key is `1/w`, which is *affine* in screen space, so it interpolates
//! with plain barycentric weights and needs no perspective correction. Larger
//! `1/w` is nearer, so the test keeps the maximum. `w` equals the eye-space
//! distance in front of the camera under
//! [`super::transform::perspective_projection`]; the test
//! `perspective_w_is_eye_space_depth` pins that, because depth ordering silently
//! inverts if it ever stops holding.
//!
//! ## Shading
//!
//! Two models, chosen per draw by [`style::Shading`]:
//!
//! - **Headlight** — flat, one colour per triangle, lit by a headlight on the
//!   view axis with an ambient floor, the same default a VTK surface render
//!   uses. Lambert uses `|n·l|` so a mesh with inconsistent winding is still
//!   readable rather than half black; the host can correct the winding with
//!   [`crate::domain::mesh::IndexedMesh::orient_outward`]. This is what
//!   [`Renderer::render`] draws.
//! - **Lit** — the Phong reflection family of [`lighting`]: a material under
//!   directional lights, Blinn-Phong or Phong specular, evaluated per
//!   triangle, per vertex, or per pixel. Per-vertex and per-pixel values are
//!   interpolated perspective-correctly: each is weighted by its vertex's
//!   `1/w` and the sum divided by the interpolated `1/w`.
//!
//! ## Frames
//!
//! [`Renderer::begin_frame`] clears the depth buffer once and returns a
//! [`frame::Frame`]; every draw into it shares that depth buffer, so several
//! meshes with their own styles composite by depth in one image.
//!
//! ## Module layout
//!
//! One concern per module, so a stage can be read and changed without the
//! others:
//!
//! - [`color`] — the colour type and its host packing.
//! - [`target`] — where fragments go: `0xAARRGGBB` words or RGBA bytes, and
//!   the alpha convention.
//! - [`source`] — what a draw reads: an indexed mesh or borrowed slices.
//! - [`lighting`] — lights, the Phong-family material, and its evaluation.
//! - [`style`] — the shading, culling and sidedness of one draw.
//! - [`frame`] — a frame in progress and its draws.
//! - [`settings`] — cull mode, the headlight material, and the
//!   [`Renderer::render`] settings bundle.
//! - [`stats`] — the per-frame counters.
//! - [`error`] — why a frame could not be rendered.
//! - [`renderer`] — the depth buffer, the viewport, and the frame loop.
//! - `clip` and `rasterize` — the two internal stages, kept private because
//!   their signatures are an implementation detail of the frame loop.

/// Largest colour buffer the renderer will allocate a depth buffer for.
///
/// 16 M pixels, matching the host framebuffer limit in `metis-platform`, so a
/// renderer and a surface agree on what "too large" means.
pub const MAX_PIXELS: usize = 16 * 1024 * 1024;

pub mod color;
pub mod error;
pub mod frame;
pub mod lighting;
pub mod renderer;
pub mod settings;
pub mod source;
pub mod stats;
pub mod style;
pub mod target;

mod clip;
mod rasterize;

#[cfg(test)]
mod lit_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_support;

pub use color::Rgba8;
pub use error::RenderError;
pub use frame::{Frame, FrameSettings};
pub use lighting::{DirectionalLight, Interpolation, PhongMaterial, Rgb, SpecularModel};
pub use renderer::{pick_mesh, PickHit, Renderer};
pub use settings::{CullMode, DrawOptions, Material, RenderSettings, ShadingMode};
pub use source::{SoupPosition, SourceTriangle, TriangleSoup, TriangleSoupError, TriangleSource};
pub use stats::RenderStats;
pub use style::{Shading, SurfaceStyle};
pub use target::{AlphaMode, ColorTarget, RgbaBytes};
