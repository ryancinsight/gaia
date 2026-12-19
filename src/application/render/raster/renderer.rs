//! The renderer: a depth buffer, a viewport, and the per-frame loop.

use crate::domain::core::scalar::Real;
use crate::domain::mesh::indexed::IndexedMesh;

use super::super::camera::OrbitCamera;
use super::super::view::RenderView;
use super::error::RenderError;
use super::frame::{Frame, FrameSettings, ViewState};
use super::lighting::Rgb;
use super::settings::RenderSettings;
use super::stats::RenderStats;
use super::style::{Shading, SurfaceStyle};
use super::target::{AlphaMode, ColorTarget};
use super::MAX_PIXELS;

/// Rasterises meshes into a caller-owned colour target.
///
/// Owns only the depth buffer and a per-vertex lighting cache that is reused
/// across draws. [`Self::render`] is the one-mesh headlight
/// path; [`Self::begin_frame`] is the general one: lit or headlight shading,
/// any number of meshes per depth buffer, any [`ColorTarget`] layout.
#[derive(Debug, Clone)]
pub struct Renderer {
    width: u32,
    height: u32,
    depth: Vec<Real>,
    /// Per-vertex colours of a Gouraud draw, kept so later draws reuse the
    /// allocation.
    vertex_colors: Vec<Rgb>,
}

impl Renderer {
    /// Create a renderer for a `width` x `height` viewport.
    ///
    /// # Errors
    ///
    /// [`RenderError::DimensionsTooLarge`] when `width * height` exceeds
    /// [`MAX_PIXELS`]. A zero dimension is allowed and renders nothing, because
    /// a window can legitimately be collapsed to nothing mid-drag.
    pub fn new(width: u32, height: u32) -> Result<Self, RenderError> {
        let mut renderer = Self {
            width: 0,
            height: 0,
            depth: Vec::new(),
            vertex_colors: Vec::new(),
        };
        renderer.resize(width, height)?;
        Ok(renderer)
    }

    /// Change the viewport size, reallocating the depth buffer.
    ///
    /// # Errors
    ///
    /// [`RenderError::DimensionsTooLarge`] as for [`Self::new`].
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), RenderError> {
        let pixels = pixel_count(width, height);
        if pixels > MAX_PIXELS {
            return Err(RenderError::DimensionsTooLarge { width, height });
        }
        self.width = width;
        self.height = height;
        self.depth.clear();
        self.depth.resize(pixels, 0.0);
        Ok(())
    }

    /// The current viewport width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The current viewport height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The depth buffer, row-major, holding `1/w` per pixel.
    ///
    /// Exposed for tests and for a host that wants to pick a world position out
    /// of a pixel; a value of zero means nothing was drawn there.
    #[must_use]
    pub fn depth(&self) -> &[Real] {
        &self.depth
    }

    /// Start a frame: clear the depth buffer, optionally clear `target`, and
    /// return a [`Frame`] that any number of meshes can be drawn into against
    /// that one depth buffer.
    ///
    /// Only the first `width * height` pixels of `target` are touched, so a
    /// host may pass a larger buffer. A zero-sized viewport returns a frame in
    /// which every draw is a no-op, before the target or the camera is
    /// examined, because a window collapsed mid-drag is not an error.
    ///
    /// # Errors
    ///
    /// [`RenderError::ColorBufferTooSmall`] when `target` cannot hold the
    /// frame, or [`RenderError::DegenerateCamera`] when the view has no usable
    /// projection for the current aspect.
    pub fn begin_frame<'a, V, T>(
        &'a mut self,
        view: &V,
        target: &'a mut T,
        settings: &FrameSettings,
    ) -> Result<Frame<'a, T>, RenderError>
    where
        V: RenderView,
        T: ColorTarget + ?Sized,
    {
        let pixels = pixel_count(self.width, self.height);
        let (width, height) = (self.width, self.height);
        if pixels == 0 {
            return Ok(Frame {
                width,
                height,
                depth: &mut self.depth[..0],
                target,
                vertex_colors: &mut self.vertex_colors,
                view: None,
                alpha: settings.alpha,
                stats: RenderStats::default(),
            });
        }
        let provided = target.pixel_capacity();
        if provided < pixels {
            return Err(RenderError::ColorBufferTooSmall {
                needed: pixels,
                provided,
            });
        }

        let aspect = Real::from(width) / Real::from(height);
        let view_projection = view
            .view_projection(aspect)
            .ok_or(RenderError::DegenerateCamera)?;

        if let Some(clear) = settings.clear_color {
            target.fill(pixels, T::encode(clear, settings.alpha));
        }
        let depth = &mut self.depth[..pixels];
        depth.fill(0.0);

        Ok(Frame {
            width,
            height,
            depth,
            target,
            vertex_colors: &mut self.vertex_colors,
            view: Some(ViewState {
                eye: view.eye(),
                forward: view.forward(),
                near: view.near(),
                view_projection,
            }),
            alpha: settings.alpha,
            stats: RenderStats::default(),
        })
    }

    /// Render `mesh` into `color` with the headlight flat shading of
    /// `settings`.
    ///
    /// `color` is row-major `0xAARRGGBB`, `width * height` entries, and is fully
    /// overwritten — background first, then triangles. Only its first
    /// `width * height` entries are touched, so a host may pass a larger buffer.
    /// This is a one-draw [`Self::begin_frame`]; use that directly for lit
    /// shading, several meshes in one depth buffer, or an RGBA byte target.
    ///
    /// # Errors
    ///
    /// [`RenderError::ColorBufferTooSmall`] when `color` cannot hold the frame,
    /// or [`RenderError::DegenerateCamera`] when the camera has no usable
    /// projection for the current aspect.
    pub fn render(
        &mut self,
        mesh: &IndexedMesh<Real>,
        camera: &OrbitCamera,
        color: &mut [u32],
        settings: &RenderSettings,
    ) -> Result<RenderStats, RenderError> {
        let mut frame = self.begin_frame(
            camera,
            color,
            &FrameSettings {
                clear_color: Some(settings.background),
                alpha: AlphaMode::Straight,
            },
        )?;
        frame.draw(
            mesh,
            &SurfaceStyle {
                shading: Shading::Headlight(settings.material),
                cull: settings.cull,
                two_sided: false,
            },
        );
        Ok(frame.finish())
    }
}

/// `width * height` as a pixel count, saturating rather than wrapping.
fn pixel_count(width: u32, height: u32) -> usize {
    usize::try_from(width)
        .expect("renderer width fits in usize")
        .saturating_mul(usize::try_from(height).expect("renderer height fits in usize"))
}
