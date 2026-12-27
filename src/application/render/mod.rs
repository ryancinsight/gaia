//! Software mesh rendering: cameras, a z-buffered rasteriser, and headlight or
//! Phong-family shading.
//!
//! This module turns an [`IndexedMesh`](crate::domain::mesh::IndexedMesh) into
//! pixels. It is deliberately split from whatever owns a window:
//!
//! - [`OrbitCamera`] is the interaction model — orbit, pan, dolly, fit —
//!   expressed as semantic operations, with no notion of pixels or events.
//! - [`LookAtCamera`] is an explicit eye/target/up viewpoint for a host that
//!   computes its own; both cameras implement the sealed [`RenderView`].
//! - [`Renderer`] owns a depth buffer and writes colour into a target the
//!   caller supplies, so a host can render straight into its own framebuffer
//!   or image. A [`Frame`] shares that depth buffer across many draws.
//! - [`transform`] holds the two matrix constructions the pipeline needs.
//!
//! ## Host split
//!
//! Nothing here knows what a window, a surface, or an input event is. A host
//! supplies three things and gets a frame back:
//!
//! 1. a colour buffer of `width * height` `u32` pixels,
//! 2. mouse and keyboard events, mapped onto the camera's semantic operations,
//! 3. a present call.
//!
//! [`Rgba8::to_argb32`] and [`Renderer::render`] agree with the host framebuffer
//! used by `metis-platform` (`0xAARRGGBB`, row-major, top-down), so the handoff
//! is a copy with no swizzle. Keeping that agreement here rather than in the
//! host means the renderer can be exercised headlessly in this crate's tests.
//!
//! ## Example
//!
//! ```rust,no_run
//! use gaia::application::render::{OrbitCamera, RenderSettings, Renderer};
//! use gaia::domain::core::scalar::Point3r;
//! use gaia::domain::mesh::IndexedMesh;
//!
//! let mesh: IndexedMesh = IndexedMesh::new();
//! let (width, height) = (800_u32, 600_u32);
//!
//! let mut camera = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 10.0);
//! camera.fit(&mesh.bounding_box(), f64::from(width) / f64::from(height));
//!
//! let mut renderer = Renderer::new(width, height)?;
//! let mut pixels = vec![0_u32; (width * height) as usize];
//! let stats = renderer.render(&mesh, &camera, &mut pixels, &RenderSettings::default())?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Several lit meshes in one depth buffer, written as RGBA bytes:
//!
//! ```rust
//! use gaia::application::render::{
//!     DirectionalLight, FrameSettings, LookAtCamera, PhongMaterial, RenderView, Renderer,
//!     Rgba8, RgbaBytes, SurfaceStyle, TriangleSoup,
//! };
//! use gaia::domain::core::scalar::{Point3r, Vector3r};
//!
//! let camera = LookAtCamera::new(
//!     Point3r::new(0.0, 0.0, 5.0),
//!     Point3r::new(0.0, 0.0, 0.0),
//!     Vector3r::new(0.0, 1.0, 0.0),
//! );
//! let lights = [DirectionalLight::headlight(camera.forward()).expect("finite direction")];
//! let skin = PhongMaterial::from_base_color(Rgba8::rgb(220, 180, 160), 0.2, 0.7, 0.3, 32.0);
//!
//! // Borrowed f32 positions and triangle indices, as an imaging mesh holds them.
//! let positions = [[-1.0_f32, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
//! let triangles = [[0_u32, 1, 2]];
//! let surface = TriangleSoup::new(&positions, &triangles)?;
//!
//! let (width, height) = (64_u32, 48_u32);
//! let mut bytes = vec![0_u8; (width * height * 4) as usize];
//! let mut renderer = Renderer::new(width, height)?;
//! let mut target = RgbaBytes::new(&mut bytes);
//! let mut frame = renderer.begin_frame(&camera, &mut target, &FrameSettings::default())?;
//! frame.draw(&surface, &SurfaceStyle::lit(skin, &lights).double_sided());
//! // ... more `frame.draw` calls share the same depth buffer ...
//! let stats = frame.finish();
//! assert!(stats.fragments_passed > 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod camera;
pub mod raster;
pub mod transform;
pub mod view;

#[expect(deprecated, reason = "re-exported for the release that deprecates it")]
pub use camera::DEFAULT_FOV_Y;
pub use camera::{OrbitCamera, DEFAULT_FIELD_OF_VIEW};
pub use raster::{
    pick_mesh, AlphaMode, ColorTarget, CullMode, DirectionalLight, DrawOptions, Frame,
    FrameSettings, Interpolation, Material, PhongMaterial, PickHit, RenderError, RenderSettings,
    RenderStats, Renderer, Rgb, Rgba8, RgbaBytes, Shading, ShadingMode, SoupPosition,
    SourceTriangle, SpecularModel, SurfaceStyle, TriangleSoup, TriangleSoupError, TriangleSource,
    MAX_PIXELS,
};
pub use transform::Mat4;
pub use view::{LookAtCamera, RenderView};
