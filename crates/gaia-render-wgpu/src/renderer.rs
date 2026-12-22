//! Stateful `wgpu` 30.0.0 renderer consuming a caller-supplied device and queue.

mod section;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{mpsc, Arc};

use gaia::application::render::{CullMode, DrawOptions, OrbitCamera, Rgba8, ShadingMode};
use gaia::domain::core::scalar::{Point3r, Real, Vector3r};
use gaia::domain::mesh::IndexedMesh;

use crate::math::{
    align_up, append_colored_mesh_vertices, append_line_vertices, append_point_vertices,
    camera_lighting, gl_to_wgpu_view_projection, pack_uniforms, padded_bytes_per_row,
    unpack_padded_rgba_to_argb, MAX_RENDER_PIXELS, MODE_LINE, MODE_MESH_FLAT, MODE_MESH_SMOOTH,
    MODE_POINT, UNIFORM_BYTE_SIZE, VERTEX_STRIDE,
};
use crate::retained::{RetainedMesh, RetainedMeshCache};
use crate::shader::SHADER_WGSL;

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;
const INITIAL_VERTEX_BYTES: u64 = 256 * 1024;
const INITIAL_UNIFORM_SLOTS: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PipelineKind {
    Mesh,
    Overlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Coverage {
    Mark,
    Empty,
    Occupied,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "pipeline cache key directly mirrors independent fixed-function boolean states"
)]
struct PipelineKey {
    coverage: Coverage,
    kind: PipelineKind,
    cull_back: bool,
    blend: bool,
    depth_test: bool,
    depth_write: bool,
}

struct DrawCommand {
    pipeline_key: PipelineKey,
    retained: Option<RetainedMesh>,
    vertex_offset_bytes: u64,
    vertex_count: u32,
    uniform_offset: u32,
}

struct FrameTargets {
    width: u32,
    height: u32,
    padded_bpr: u32,
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    readback_buffer: wgpu::Buffer,
}

impl FrameTargets {
    fn create(device: &wgpu::Device, width: u32, height: u32) -> Result<Self, String> {
        let padded_bpr = padded_bytes_per_row(width)?;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gaia_render_wgpu_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gaia_render_wgpu_depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let readback_size = u64::from(padded_bpr)
            .checked_mul(u64::from(height))
            .ok_or_else(|| "readback buffer size overflows u64".to_string())?;
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaia_render_wgpu_readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            width,
            height,
            padded_bpr,
            color_texture,
            color_view,
            _depth_texture: depth_texture,
            depth_view,
            readback_buffer,
        })
    }
}

/// Hardware-accelerated Gaia renderer backed by a caller-supplied `wgpu` device and queue.
///
/// Never acquires a new adapter or instance. Call [`Self::begin`], issue any sequence of
/// [`Self::draw_mesh`], [`Self::draw_lines`], and [`Self::draw_points`], then call
/// [`Self::finish`] to rasterize and read back packed `0xAARRGGBB` pixels matching
/// Gaia's CPU renderer convention.
pub struct GpuRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    shader: wgpu::ShaderModule,
    uniform_bgl: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    uniform_stride: u32,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    targets: Option<FrameTargets>,
    sections: Option<section::Sections>,
    vertex_buffer: wgpu::Buffer,
    vertex_buffer_capacity: u64,
    uniform_buffer: wgpu::Buffer,
    uniform_buffer_capacity: u64,
    uniform_bind_group: wgpu::BindGroup,
    staged_vertices: Vec<u8>,
    staged_uniforms: Vec<u8>,
    draws: Vec<DrawCommand>,
    retained: RetainedMeshCache,
    width: u32,
    height: u32,
    clear_color: Rgba8,
    frame_active: bool,
}

impl GpuRenderer {
    /// Create a renderer reusing an existing `wgpu` device and queue (e.g. from Hephaestus).
    ///
    /// # Errors
    /// Returns an error string if device limits cannot accommodate the uniform layout.
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Result<Self, String> {
        let min_uniform_size = NonZeroU64::new(UNIFORM_BYTE_SIZE as u64)
            .ok_or_else(|| "uniform byte size must be non-zero".to_string())?;
        let uniform_align = device.limits().min_uniform_buffer_offset_alignment.max(1);
        let uniform_stride = align_up(
            u32::try_from(UNIFORM_BYTE_SIZE)
                .map_err(|_| "uniform byte size overflows u32".to_string())?,
            uniform_align,
        );
        let max_uniform_range = device.limits().max_uniform_buffer_binding_size;
        if (UNIFORM_BYTE_SIZE as u64) > max_uniform_range {
            return Err(format!(
                "device max_uniform_buffer_binding_size ({max_uniform_range}) is smaller than {UNIFORM_BYTE_SIZE}"
            ));
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaia_render_wgpu_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaia_render_wgpu_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: Some(min_uniform_size),
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaia_render_wgpu_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bgl)],
            immediate_size: 0,
        });

        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaia_render_wgpu_vertices"),
            size: INITIAL_VERTEX_BYTES,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_buffer_capacity = u64::from(uniform_stride)
            .checked_mul(INITIAL_UNIFORM_SLOTS)
            .ok_or_else(|| "initial uniform buffer size overflows u64".to_string())?;
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaia_render_wgpu_uniforms"),
            size: uniform_buffer_capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind_group = create_uniform_bind_group(&device, &uniform_bgl, &uniform_buffer)?;

        Ok(Self {
            device,
            queue,
            shader,
            uniform_bgl,
            pipeline_layout,
            uniform_stride,
            pipelines: HashMap::new(),
            targets: None,
            sections: None,
            vertex_buffer,
            vertex_buffer_capacity: INITIAL_VERTEX_BYTES,
            uniform_buffer,
            uniform_buffer_capacity,
            uniform_bind_group,
            staged_vertices: Vec::new(),
            staged_uniforms: Vec::new(),
            draws: Vec::new(),
            retained: RetainedMeshCache::with_default_budget(),
            width: 0,
            height: 0,
            clear_color: Rgba8::BLACK,
            frame_active: false,
        })
    }

    /// Begin a new offscreen frame of `width x height` pixels cleared to `bg`.
    ///
    /// Reuses existing color, depth, and readback allocations when the dimensions match.
    /// A `0 x 0` frame is accepted as a no-op matching Gaia's CPU renderer.
    ///
    /// # Errors
    /// Returns an error string when dimensions exceed device limits or `MAX_RENDER_PIXELS`.
    pub fn begin(&mut self, width: u32, height: u32, bg: Rgba8) -> Result<(), String> {
        if let Some(stack) = &mut self.sections {
            stack.active = 0;
        }
        self.staged_vertices.clear();
        self.staged_uniforms.clear();
        self.draws.clear();
        self.clear_color = bg;

        if width == 0 || height == 0 {
            self.width = 0;
            self.height = 0;
            self.frame_active = true;
            return Ok(());
        }

        let max_dim = self.device.limits().max_texture_dimension_2d;
        if width > max_dim || height > max_dim {
            self.frame_active = false;
            return Err(format!(
                "viewport {width}x{height} exceeds device max_texture_dimension_2d ({max_dim})"
            ));
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| "viewport pixel count overflows u64".to_string())?;
        if pixels > MAX_RENDER_PIXELS {
            self.frame_active = false;
            return Err(format!(
                "viewport {width}x{height} ({pixels} px) exceeds MAX_RENDER_PIXELS ({MAX_RENDER_PIXELS})"
            ));
        }

        let needs_resize = !matches!(
            &self.targets,
            Some(t) if t.width == width && t.height == height
        );
        if needs_resize {
            self.targets = Some(FrameTargets::create(&self.device, width, height)?);
        }

        self.width = width;
        self.height = height;
        self.frame_active = true;
        Ok(())
    }

    /// Queue a mesh draw into the active frame using Gaia's camera, material, and depth options.
    ///
    /// # Errors
    /// Returns an error string if called outside [`Self::begin`]/[`Self::finish`] or when
    /// the camera projection is degenerate.
    pub fn draw_mesh(
        &mut self,
        mesh: &IndexedMesh<Real>,
        camera: &OrbitCamera,
        options: &DrawOptions,
    ) -> Result<(), String> {
        self.queue_mesh(None, mesh, None, camera, options, Coverage::Mark)
    }

    /// Queue a per-vertex-colored mesh draw into the active frame.
    ///
    /// `vertex_colors` maps 1-to-1 to `mesh.vertices` by `VertexId` index. When empty or
    /// mismatched in length, rendering falls back cleanly to `options.material.base_color`.
    ///
    /// # Errors
    /// Returns an error string if called outside [`Self::begin`]/[`Self::finish`] or when
    /// the camera projection is degenerate.
    pub fn draw_colored_mesh(
        &mut self,
        mesh: &IndexedMesh<Real>,
        vertex_colors: &[[u8; 3]],
        camera: &OrbitCamera,
        options: &DrawOptions,
    ) -> Result<(), String> {
        self.queue_mesh(
            None,
            mesh,
            Some(vertex_colors),
            camera,
            options,
            Coverage::Mark,
        )
    }

    /// Retain geometry across frames with a scene-scoped key. Supply a new key
    /// or invalidate before changing vertex data or topology under an old key.
    /// Shading and color variants are tracked separately. Oversized meshes are transient.
    ///
    /// # Errors
    /// Returns upload or projection errors, or an error outside an active frame.
    pub fn draw_retained_mesh(
        &mut self,
        key: u64,
        mesh: &IndexedMesh<Real>,
        camera: &OrbitCamera,
        options: &DrawOptions,
    ) -> Result<(), String> {
        self.queue_mesh(Some(key), mesh, None, camera, options, Coverage::Mark)
    }

    /// Retain per-vertex-colored geometry across frames with a scene-scoped key.
    ///
    /// Supply a new key or call [`Self::invalidate_mesh`] whenever positions, normals,
    /// topology, or vertex colors change under an existing key. When `vertex_colors` is
    /// empty or mismatched in length, falls back cleanly to `options.material.base_color`.
    ///
    /// # Errors
    /// Returns upload or projection errors, or an error outside an active frame.
    pub fn draw_retained_colored_mesh(
        &mut self,
        key: u64,
        mesh: &IndexedMesh<Real>,
        vertex_colors: &[[u8; 3]],
        camera: &OrbitCamera,
        options: &DrawOptions,
    ) -> Result<(), String> {
        self.queue_mesh(
            Some(key),
            mesh,
            Some(vertex_colors),
            camera,
            options,
            Coverage::Mark,
        )
    }

    /// Composite a translucent outer shell over a scene. Its normal opacity
    /// applies over the clear color. Over previous geometry and markers use
    /// `over_content_alpha` to preserve internal detail. Both draws share one
    /// vertex buffer and test the same coverage stencil without modifying it.
    ///
    /// # Errors
    /// Returns upload and camera errors, or an error outside an active frame.
    pub fn draw_retained_shell(
        &mut self,
        key: u64,
        mesh: &IndexedMesh<Real>,
        camera: &OrbitCamera,
        options: &DrawOptions,
        over_content_alpha: u8,
    ) -> Result<(), String> {
        let mut shell = *options;
        shell.depth_write = false;
        self.queue_mesh(Some(key), mesh, None, camera, &shell, Coverage::Empty)?;
        shell.material.base_color.a = over_content_alpha;
        self.queue_mesh(Some(key), mesh, None, camera, &shell, Coverage::Occupied)
    }

    /// Invalidate all shading and vertex-color variants for this mesh. Pending draws remain valid.
    pub fn invalidate_mesh(&mut self, key: u64) {
        self.retained.invalidate_mesh(key);
    }

    /// Forget all static geometry when changing scenes.
    pub fn clear_mesh_cache(&mut self) {
        self.retained.clear();
        self.sections = None;
    }

    /// Set the retained GPU byte limit. Zero disables retention.
    pub fn set_mesh_budget(&mut self, bytes: u64) {
        self.retained.set_budget_bytes(bytes);
    }

    /// Number of cached buffers, used bytes and total byte budget.
    #[must_use]
    pub fn mesh_cache_usage(&self) -> (usize, u64, u64) {
        (
            self.retained.len(),
            self.retained.total_bytes(),
            self.retained.budget_bytes(),
        )
    }

    fn queue_mesh(
        &mut self,
        key: Option<u64>,
        mesh: &IndexedMesh<Real>,
        vertex_colors: Option<&[[u8; 3]]>,
        camera: &OrbitCamera,
        options: &DrawOptions,
        coverage: Coverage,
    ) -> Result<(), String> {
        self.require_active_frame()?;
        if self.width == 0 || self.height == 0 || mesh.faces.as_slice().is_empty() {
            return Ok(());
        }

        let aspect = Real::from(self.width) / Real::from(self.height);
        let vp_gl = camera
            .view_projection(aspect)
            .ok_or_else(|| "degenerate camera projection".to_string())?;
        let vp_wgpu = gl_to_wgpu_view_projection(&vp_gl);
        let (view_dir, light_dir, fill_dir) = camera_lighting(camera);

        let retained = match (key, vertex_colors) {
            (Some(id), Some(colors)) => self.retained.get_or_upload_colored(
                &self.device,
                &self.queue,
                id,
                mesh,
                Some(colors),
                options.shading,
            )?,
            (Some(id), None) => {
                self.retained
                    .get_or_upload(&self.device, &self.queue, id, mesh, options.shading)?
            }
            (None, _) => None,
        };
        let (vertex_offset_bytes, vertex_count) = if let Some(hit) = &retained {
            (0, hit.vertex_count)
        } else {
            let offset = u64::try_from(self.staged_vertices.len())
                .map_err(|_| "staged vertex buffer offset overflows u64".to_string())?;
            (
                offset,
                append_colored_mesh_vertices(
                    mesh,
                    vertex_colors,
                    options.shading,
                    &mut self.staged_vertices,
                ),
            )
        };
        if vertex_count == 0 {
            return Ok(());
        }

        let mode = match options.shading {
            ShadingMode::Flat => MODE_MESH_FLAT,
            ShadingMode::Smooth => MODE_MESH_SMOOTH,
        };
        let uniform_bytes = pack_uniforms(
            &vp_wgpu,
            light_dir,
            fill_dir,
            view_dir,
            options.material.ambient,
            options.material.diffuse,
            mode,
            options.material.base_color,
            None,
            1.0,
        );
        let uniform_offset = self.push_uniform_slot(&uniform_bytes)?;

        let pipeline_key = PipelineKey {
            coverage,
            kind: PipelineKind::Mesh,
            cull_back: options.cull == CullMode::Back,
            blend: options.material.base_color.a < 255,
            depth_test: options.depth_test,
            depth_write: options.depth_write,
        };
        self.draws.push(DrawCommand {
            pipeline_key,
            retained,
            vertex_offset_bytes,
            vertex_count,
            uniform_offset,
        });
        Ok(())
    }

    /// Queue 3D line segments expanded into screen-space quads of `thickness` pixels.
    ///
    /// # Errors
    /// Returns an error string if called outside [`Self::begin`]/[`Self::finish`] or when
    /// the camera projection is degenerate.
    pub fn draw_lines(
        &mut self,
        segments: &[(Point3r, Point3r)],
        camera: &OrbitCamera,
        line_color: Rgba8,
        thickness: u32,
        depth_test: bool,
    ) -> Result<(), String> {
        self.require_active_frame()?;
        if self.width == 0 || self.height == 0 || segments.is_empty() {
            return Ok(());
        }

        let aspect = Real::from(self.width) / Real::from(self.height);
        let vp_gl = camera
            .view_projection(aspect)
            .ok_or_else(|| "degenerate camera projection".to_string())?;

        let vertex_offset_bytes = u64::try_from(self.staged_vertices.len())
            .map_err(|_| "staged vertex buffer offset overflows u64".to_string())?;
        let vertex_count = append_line_vertices(
            segments,
            &vp_gl,
            camera.near(),
            self.width,
            self.height,
            thickness,
            &mut self.staged_vertices,
        );
        if vertex_count == 0 {
            return Ok(());
        }

        let uniform_bytes = pack_uniforms(
            &identity_f32(),
            Vector3r::new(0.0, 0.0, 1.0),
            Vector3r::new(0.0, 0.0, 1.0),
            Vector3r::new(0.0, 0.0, 1.0),
            0.0,
            0.0,
            MODE_LINE,
            line_color,
            None,
            1.0,
        );
        let uniform_offset = self.push_uniform_slot(&uniform_bytes)?;

        let pipeline_key = PipelineKey {
            coverage: Coverage::Mark,
            kind: PipelineKind::Overlay,
            cull_back: false,
            blend: line_color.a < 255,
            depth_test,
            depth_write: false,
        };
        self.draws.push(DrawCommand {
            retained: None,
            pipeline_key,
            vertex_offset_bytes,
            vertex_count,
            uniform_offset,
        });
        Ok(())
    }

    /// Queue circular 3D point markers expanded into screen-space quads with optional outline.
    ///
    /// # Errors
    /// Returns an error string if called outside [`Self::begin`]/[`Self::finish`] or when
    /// the camera projection is degenerate.
    pub fn draw_points(
        &mut self,
        points: &[Point3r],
        camera: &OrbitCamera,
        point_color: Rgba8,
        outline_color: Option<Rgba8>,
        radius_px: u32,
        depth_test: bool,
    ) -> Result<(), String> {
        self.require_active_frame()?;
        if self.width == 0 || self.height == 0 || points.is_empty() {
            return Ok(());
        }

        let aspect = Real::from(self.width) / Real::from(self.height);
        let vp_gl = camera
            .view_projection(aspect)
            .ok_or_else(|| "degenerate camera projection".to_string())?;

        let vertex_offset_bytes = u64::try_from(self.staged_vertices.len())
            .map_err(|_| "staged vertex buffer offset overflows u64".to_string())?;
        let has_outline = outline_color.is_some_and(|c| c.a > 0);
        let (vertex_count, inner_radius_sq) = append_point_vertices(
            points,
            &vp_gl,
            camera.near(),
            self.width,
            self.height,
            radius_px,
            has_outline,
            &mut self.staged_vertices,
        );
        if vertex_count == 0 {
            return Ok(());
        }

        let uniform_bytes = pack_uniforms(
            &identity_f32(),
            Vector3r::new(0.0, 0.0, 1.0),
            Vector3r::new(0.0, 0.0, 1.0),
            Vector3r::new(0.0, 0.0, 1.0),
            0.0,
            0.0,
            MODE_POINT,
            point_color,
            outline_color,
            inner_radius_sq,
        );
        let uniform_offset = self.push_uniform_slot(&uniform_bytes)?;

        let blend = point_color.a < 255 || outline_color.is_some_and(|c| c.a < 255);
        let pipeline_key = PipelineKey {
            coverage: Coverage::Mark,
            kind: PipelineKind::Overlay,
            cull_back: false,
            blend,
            depth_test,
            depth_write: false,
        };
        self.draws.push(DrawCommand {
            retained: None,
            pipeline_key,
            vertex_offset_bytes,
            vertex_count,
            uniform_offset,
        });
        Ok(())
    }

    /// Execute all queued draw commands, copy the color target, and unpack packed `0xAARRGGBB`
    /// pixels into `pixels`.
    ///
    /// # Errors
    /// Returns an error string when no frame is active, `pixels` is too short, GPU buffer
    /// mapping fails, or device polling returns an error.
    #[expect(
        clippy::too_many_lines,
        reason = "single GPU frame submission and synchronous readback sequence"
    )]
    pub fn finish(&mut self, pixels: &mut [u32]) -> Result<(), String> {
        if !self.frame_active {
            return Err("GpuRenderer::finish called without a matching begin()".to_string());
        }
        self.frame_active = false;

        let width = self.width;
        let height = self.height;
        if width == 0 || height == 0 {
            if let Some(stack) = &mut self.sections {
                stack.release_unused();
            }
            return Ok(());
        }

        let needed = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "viewport pixel count overflows usize".to_string())?;
        if pixels.len() < needed {
            return Err(format!(
                "destination pixel slice too small: need {needed}, got {}",
                pixels.len()
            ));
        }

        // Ensure all required pipelines exist before starting the render pass.
        for idx in 0..self.draws.len() {
            let key = self.draws[idx].pipeline_key;
            self.ensure_pipeline(key);
        }

        // Upload staged vertex and uniform buffers, growing geometrically only when needed.
        self.upload_buffers()?;

        let Some(targets) = self.targets.as_ref() else {
            return Err("render targets missing for active frame".to_string());
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaia_render_wgpu_encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gaia_render_wgpu_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(self.clear_color.r) / 255.0,
                            g: f64::from(self.clear_color.g) / 255.0,
                            b: f64::from(self.clear_color.b) / 255.0,
                            a: f64::from(self.clear_color.a) / 255.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_stencil_reference(1);
            if let Some(stack) = &self.sections {
                stack.draw(&mut pass);
            }
            for draw in &self.draws {
                let Some(pipeline) = self.pipelines.get(&draw.pipeline_key) else {
                    continue;
                };
                let byte_len = u64::from(draw.vertex_count) * (VERTEX_STRIDE as u64);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.uniform_bind_group, &[draw.uniform_offset]);
                let buffer = match &draw.retained {
                    Some(hit) => {
                        debug_assert!(byte_len <= hit.byte_len);
                        hit.buffer.as_ref()
                    }
                    None => &self.vertex_buffer,
                };
                pass.set_vertex_buffer(
                    0,
                    buffer.slice(draw.vertex_offset_bytes..draw.vertex_offset_bytes + byte_len),
                );
                pass.draw(0..draw.vertex_count, 0..1);
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &targets.readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(targets.padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let submission = self.queue.submit(Some(encoder.finish()));
        if let Some(stack) = &mut self.sections {
            stack.release_unused();
        }

        let slice = targets.readback_buffer.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        let poll_res = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(std::time::Duration::from_secs(3)),
        });
        if let Err(err) = poll_res {
            targets.readback_buffer.unmap();
            return Err(format!("wgpu device poll failed: {err}"));
        }

        let map_status = rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .map_err(|err| format!("GPU readback callback failed: {err}"));
        let unpack_result = match map_status {
            Ok(Ok(())) => slice
                .get_mapped_range()
                .map_err(|err| format!("GPU readback range unavailable: {err}"))
                .and_then(|view| {
                    unpack_padded_rgba_to_argb(&view, width, height, targets.padded_bpr, pixels)
                }),
            Ok(Err(err)) => Err(format!("GPU readback map_async failed: {err}")),
            Err(err) => Err(err),
        };
        targets.readback_buffer.unmap();
        unpack_result
    }

    fn upload_buffers(&mut self) -> Result<(), String> {
        if !self.staged_vertices.is_empty() {
            let v_bytes = u64::try_from(self.staged_vertices.len())
                .map_err(|_| "staged vertex buffer size overflows u64".to_string())?;
            let padded_v = v_bytes.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
            if padded_v > self.vertex_buffer_capacity {
                let next_cap = self
                    .vertex_buffer_capacity
                    .saturating_mul(2)
                    .max(padded_v)
                    .next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
                let max_buf = self.device.limits().max_buffer_size;
                if next_cap > max_buf {
                    return Err(format!(
                        "vertex buffer size ({next_cap}) exceeds device max_buffer_size ({max_buf})"
                    ));
                }
                self.vertex_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gaia_render_wgpu_vertices"),
                    size: next_cap,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.vertex_buffer_capacity = next_cap;
            }
            self.queue
                .write_buffer(&self.vertex_buffer, 0, &self.staged_vertices);
        }

        if !self.staged_uniforms.is_empty() {
            let u_bytes = u64::try_from(self.staged_uniforms.len())
                .map_err(|_| "staged uniform buffer size overflows u64".to_string())?;
            if u_bytes > self.uniform_buffer_capacity {
                let next_cap = self.uniform_buffer_capacity.saturating_mul(2).max(u_bytes);
                let max_buf = self.device.limits().max_buffer_size;
                if next_cap > max_buf {
                    return Err(format!(
                        "uniform buffer size ({next_cap}) exceeds device max_buffer_size ({max_buf})"
                    ));
                }
                self.uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gaia_render_wgpu_uniforms"),
                    size: next_cap,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.uniform_buffer_capacity = next_cap;
                self.uniform_bind_group = create_uniform_bind_group(
                    &self.device,
                    &self.uniform_bgl,
                    &self.uniform_buffer,
                )?;
            }
            self.queue
                .write_buffer(&self.uniform_buffer, 0, &self.staged_uniforms);
        }
        Ok(())
    }

    fn require_active_frame(&self) -> Result<(), String> {
        if self.frame_active {
            Ok(())
        } else {
            Err("draw call requires an active begin()..finish() frame".to_string())
        }
    }

    fn push_uniform_slot(&mut self, bytes: &[u8; UNIFORM_BYTE_SIZE]) -> Result<u32, String> {
        let offset = u32::try_from(self.staged_uniforms.len())
            .map_err(|_| "staged uniform buffer offset overflows u32".to_string())?;
        let stride = self.uniform_stride as usize;
        let next_len = self
            .staged_uniforms
            .len()
            .checked_add(stride)
            .ok_or_else(|| "staged uniform buffer size overflows usize".to_string())?;
        self.staged_uniforms.resize(next_len, 0);
        let start = offset as usize;
        self.staged_uniforms[start..start + UNIFORM_BYTE_SIZE].copy_from_slice(bytes);
        Ok(offset)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "wgpu RenderPipelineDescriptor construction is declarative"
    )]
    fn ensure_pipeline(&mut self, key: PipelineKey) {
        if self.pipelines.contains_key(&key) {
            return;
        }
        let vertex_attrs = [
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x3,
            },
        ];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: VERTEX_STRIDE as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex_attrs,
        };
        let (vs_entry, fs_entry) = match key.kind {
            PipelineKind::Mesh => ("vs_mesh", "fs_mesh"),
            PipelineKind::Overlay => ("vs_overlay", "fs_overlay"),
        };
        let cull_mode = if key.cull_back {
            Some(wgpu::Face::Back)
        } else {
            None
        };
        let blend = if key.blend {
            Some(wgpu::BlendState::ALPHA_BLENDING)
        } else {
            None
        };
        let depth_compare = if key.depth_test {
            wgpu::CompareFunction::LessEqual
        } else {
            wgpu::CompareFunction::Always
        };

        let face = wgpu::StencilFaceState {
            compare: match key.coverage {
                Coverage::Mark => wgpu::CompareFunction::Always,
                Coverage::Empty => wgpu::CompareFunction::NotEqual,
                Coverage::Occupied => wgpu::CompareFunction::Equal,
            },
            pass_op: if key.coverage == Coverage::Mark {
                wgpu::StencilOperation::Replace
            } else {
                wgpu::StencilOperation::Keep
            },
            ..Default::default()
        };
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("gaia_render_wgpu_pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some(vs_entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(vertex_layout)],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(key.depth_write),
                    depth_compare: Some(depth_compare),
                    stencil: wgpu::StencilState {
                        front: face,
                        back: face,
                        read_mask: 1,
                        write_mask: u32::from(key.coverage == Coverage::Mark),
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(fs_entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        self.pipelines.insert(key, pipeline);
    }
}

fn create_uniform_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> Result<wgpu::BindGroup, String> {
    let size = NonZeroU64::new(UNIFORM_BYTE_SIZE as u64)
        .ok_or_else(|| "uniform byte size must be non-zero".to_string())?;
    Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaia_render_wgpu_uniform_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: Some(size),
            }),
        }],
    }))
}

const fn identity_f32() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, 1.0, 0.0, // col 2
        0.0, 0.0, 0.0, 1.0, // col 3
    ]
}
