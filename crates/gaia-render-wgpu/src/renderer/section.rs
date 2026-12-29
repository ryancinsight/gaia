//! Reuse texture allocations across frames. Draw the image quads before
//! geometry in the same pass, with the same clip convention and depth.
use super::{Arc, GpuRenderer, OrbitCamera, Point3r, COLOR_FORMAT, DEPTH_FORMAT};
use gaia::application::render::transform::{to_homogeneous, transform};

pub(super) struct Sections {
    pipeline: wgpu::RenderPipeline,
    slots: Vec<Slot>,
    pub(super) active: usize,
}
struct Slot {
    bind: wgpu::BindGroup,
    texture: wgpu::Texture,
    geometry: wgpu::Buffer,
    source: Option<Arc<[u32]>>,
}

impl Sections {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Gaia section"),
            source: wgpu::ShaderSource::Wgsl(include_str!("section.wgsl").into()),
        });
        let face = wgpu::StencilFaceState {
            pass_op: wgpu::StencilOperation::Replace,
            ..Default::default()
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Gaia depth-tested image"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("section"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState {
                    front: face,
                    back: face,
                    read_mask: 1,
                    write_mask: 1,
                },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("texel"),
                targets: &[Some(COLOR_FORMAT.into())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            slots: Vec::new(),
            active: 0,
        }
    }

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.active == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        for slot in &self.slots[..self.active] {
            pass.set_bind_group(0, &slot.bind, &[]);
            pass.draw(0..4, 0..1);
        }
    }

    pub(super) fn release_unused(&mut self) {
        for slot in &mut self.slots[self.active..] {
            slot.source = None;
        }
    }
}

impl Slot {
    fn new(device: &wgpu::Device, pipeline: &wgpu::RenderPipeline, size: wgpu::Extent3d) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Gaia ARGB image"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let geometry = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Gaia section corners"),
            size: 64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Gaia section group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: geometry.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        Self {
            texture,
            geometry,
            bind,
            source: None,
        }
    }
}

impl GpuRenderer {
    /// Queue an opaque image in the shared camera. Corners are ordered
    /// top left, top right, bottom left, bottom right. The source is ARGB.
    ///
    /// # Errors
    /// Reject invalid image dimensions, clip coordinates and inactive frames.
    pub fn draw_section(
        &mut self,
        corners: [Point3r; 4],
        camera: &OrbitCamera,
        size: [usize; 2],
        source: &Arc<[u32]>,
    ) -> Result<(), String> {
        self.require_active_frame()?;
        if self.width == 0 || self.height == 0 {
            return Ok(());
        }
        let [w, h] = size;
        let limit = self.device.limits().max_texture_dimension_2d as usize;
        if !(1..=limit).contains(&w)
            || !(1..=limit).contains(&h)
            || w.checked_mul(h) != Some(source.len())
        {
            return Err("Invalid Gaia image extent".into());
        }
        let vp = camera
            .view_projection(f64::from(self.width) / f64::from(self.height))
            .ok_or("Invalid section camera")?;
        let geometry = corners.map(|p| {
            let c = transform(&vp, &to_homogeneous(&p));
            // Clip once at camera precision, then pack for WGSL vec4f.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "WGSL position format is binary32"
            )]
            [c[0], c[1], 0.5 * (c[2] + c[3]), c[3]].map(|x| x as f32)
        });
        if geometry.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Nonfinite image projection".into());
        }
        let stack = self
            .sections
            .get_or_insert_with(|| Sections::new(&self.device));
        let extent = wgpu::Extent3d {
            width: u32::try_from(w).map_err(|e| e.to_string())?,
            height: u32::try_from(h).map_err(|e| e.to_string())?,
            depth_or_array_layers: 1,
        };
        let slot = stack.active;
        if slot == stack.slots.len() {
            stack
                .slots
                .push(Slot::new(&self.device, &stack.pipeline, extent));
        }
        let entry = &mut stack.slots[slot];
        if entry.texture.size() != extent {
            *entry = Slot::new(&self.device, &stack.pipeline, extent);
        }
        if !entry
            .source
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, source))
        {
            #[cfg(target_endian = "big")]
            let source_bytes: Vec<_> = source.iter().flat_map(|p| p.to_le_bytes()).collect();
            #[cfg(target_endian = "big")]
            let bytes = source_bytes.as_slice();
            #[cfg(target_endian = "little")]
            let bytes = eunomia::layout::cast_slice(source.as_ref());
            self.queue.write_texture(
                entry.texture.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(extent.width * 4),
                    rows_per_image: None,
                },
                extent,
            );
            entry.source = Some(Arc::clone(source));
        }
        self.queue
            .write_buffer(&entry.geometry, 0, eunomia::layout::cast_slice(&geometry));
        stack.active += 1;
        Ok(())
    }
}
