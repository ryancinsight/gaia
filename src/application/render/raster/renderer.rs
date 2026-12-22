//! The renderer: a depth buffer, a viewport, and the per-frame loop.

use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::{Point3r, Real, Vector3r};
use crate::domain::mesh::indexed::IndexedMesh;

use super::super::camera::OrbitCamera;
use super::super::transform::{to_homogeneous, transform};
use super::super::view::RenderView;
use super::clip::{
    clip_segment_against_near_plane, clip_triangle_with_normals,
    clip_triangle_with_normals_and_colors,
};
use super::color::Rgba8;
use super::error::RenderError;
use super::frame::{Frame, FrameSettings, ViewState};
use super::lighting::Rgb;
use super::rasterize::{
    rasterize_line, rasterize_mesh_triangle, rasterize_point, screen_colored_shaded_triangle,
    screen_shaded_triangle, FragmentShading, ScreenPoint,
};
use super::settings::{CullMode, DrawOptions, RenderSettings, ShadingMode};
use super::stats::RenderStats;
use super::style::{Shading, SurfaceStyle};
use super::target::{AlphaMode, ColorTarget};
use super::MAX_PIXELS;

/// Result of a ray-mesh intersection query from [`pick_mesh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickHit {
    /// World-space intersection point.
    pub point: Point3r,
    /// Unit triangle face normal at the hit.
    pub normal: Vector3r,
    /// Ray parameter (world distance from the camera eye).
    pub distance: Real,
    /// Zero-based face index inside the picked [`IndexedMesh`].
    pub face_index: usize,
}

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

    /// Shared reciprocal clip depths for a host raster pass between mesh draws.
    /// The pass must preserve the camera, pixel order and greater-than test.
    pub fn depth_mut(&mut self) -> &mut [Real] {
        &mut self.depth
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

    /// Clear `color` and the internal depth buffer for a multi-mesh frame.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::ColorBufferTooSmall`] when `color` has fewer than
    /// `width * height` pixels.
    pub fn clear(&mut self, color: &mut [u32], background: Rgba8) -> Result<(), RenderError> {
        let pixels = pixel_count(self.width, self.height);
        if pixels == 0 {
            return Ok(());
        }
        if color.len() < pixels {
            return Err(RenderError::ColorBufferTooSmall {
                needed: pixels,
                provided: color.len(),
            });
        }
        color[..pixels].fill(background.to_argb32());
        self.depth[..pixels].fill(0.0);
        Ok(())
    }

    /// Draw `mesh` into the existing `color` and depth buffers without clearing.
    ///
    /// Call [`Self::clear`] once per frame, draw opaque meshes with
    /// `depth_write = true`, then draw translucent shells with
    /// `depth_write = false` and `alpha < 255`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::ColorBufferTooSmall`] when `color` is shorter than
    /// `width * height`, or [`RenderError::DegenerateCamera`] when the camera
    /// has no usable projection.
    pub fn draw_mesh(
        &mut self,
        mesh: &IndexedMesh<Real>,
        camera: &OrbitCamera,
        color: &mut [u32],
        options: &DrawOptions,
    ) -> Result<RenderStats, RenderError> {
        self.draw_mesh_with_colors(mesh, None, camera, color, options)
    }

    /// Draw `mesh` using per-vertex RGB colors modulated by `options.material.base_color`.
    ///
    /// `vertex_colors` maps 1-to-1 to `mesh.vertices` by [`VertexId`] index. When
    /// `vertex_colors` is empty or its length does not match `mesh.vertex_count()`,
    /// this falls back cleanly to single-color rendering with `options.material.base_color`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::ColorBufferTooSmall`] when `color` is shorter than
    /// `width * height`, or [`RenderError::DegenerateCamera`] when the camera
    /// has no usable projection.
    pub fn draw_colored_mesh(
        &mut self,
        mesh: &IndexedMesh<Real>,
        vertex_colors: &[[u8; 3]],
        camera: &OrbitCamera,
        color: &mut [u32],
        options: &DrawOptions,
    ) -> Result<RenderStats, RenderError> {
        self.draw_mesh_with_colors(mesh, Some(vertex_colors), camera, color, options)
    }

    fn draw_mesh_with_colors(
        &mut self,
        mesh: &IndexedMesh<Real>,
        vertex_colors: Option<&[[u8; 3]]>,
        camera: &OrbitCamera,
        color: &mut [u32],
        options: &DrawOptions,
    ) -> Result<RenderStats, RenderError> {
        let mut stats = RenderStats::default();
        let pixels = pixel_count(self.width, self.height);
        if pixels == 0 {
            return Ok(stats);
        }
        if color.len() < pixels {
            return Err(RenderError::ColorBufferTooSmall {
                needed: pixels,
                provided: color.len(),
            });
        }

        let active_colors =
            vertex_colors.filter(|c| !c.is_empty() && c.len() == mesh.vertex_count());
        let aspect = Real::from(self.width) / Real::from(self.height);
        let view_projection = camera
            .view_projection(aspect)
            .ok_or(RenderError::DegenerateCamera)?;
        let near = camera.near();
        let forward = camera.forward();
        let right = camera.right();
        let up = camera.up();
        let view_dir = -forward;
        let light_dir = (view_dir * 0.85 + right * 0.45 + up * 0.55).normalize();
        let fill_dir = (view_dir * 0.5 - right * 0.60 - up * 0.35).normalize();

        for face in mesh.faces.as_slice() {
            stats.faces_considered += 1;
            let [ia, ib, ic] = face.vertices;
            let pa = *mesh.vertices.position(ia);
            let pb = *mesh.vertices.position(ib);
            let pc = *mesh.vertices.position(ic);

            let raw_normal = (pb - pa).cross(pc - pa);
            let normal_len = raw_normal.norm();
            if !normal_len.is_finite() || normal_len <= 0.0 {
                stats.degenerate_faces += 1;
                continue;
            }
            let face_normal = raw_normal / normal_len;

            if options.cull == CullMode::Back && face_normal.dot(forward) >= 0.0 {
                stats.backface_culled += 1;
                continue;
            }

            let clip = [
                transform(&view_projection, &to_homogeneous(&pa)),
                transform(&view_projection, &to_homogeneous(&pb)),
                transform(&view_projection, &to_homogeneous(&pc)),
            ];

            let v_normals = match options.shading {
                ShadingMode::Flat => [face_normal, face_normal, face_normal],
                ShadingMode::Smooth => {
                    let vn = |id| {
                        let n = *mesh.vertices.normal(id);
                        let nl = n.norm();
                        if nl.is_finite() && nl > 1.0e-12 {
                            n / nl
                        } else {
                            face_normal
                        }
                    };
                    [vn(ia), vn(ib), vn(ic)]
                }
            };

            if let Some(colors_slice) = active_colors {
                let vc = |id: VertexId| -> [Real; 3] {
                    usize::try_from(id.0)
                        .ok()
                        .and_then(|i| colors_slice.get(i))
                        .map_or([1.0, 1.0, 1.0], |&[r, g, b]| {
                            [
                                Real::from(r) / 255.0,
                                Real::from(g) / 255.0,
                                Real::from(b) / 255.0,
                            ]
                        })
                };
                let v_colors = [vc(ia), vc(ib), vc(ic)];
                let (polygon, poly_norms, poly_colors, count) =
                    clip_triangle_with_normals_and_colors(&clip, &v_normals, &v_colors, near);
                if count < 3 {
                    stats.near_plane_clipped += 1;
                    continue;
                }
                let frag_shading = match options.shading {
                    ShadingMode::Flat => FragmentShading::FlatVertexColor(face_normal),
                    ShadingMode::Smooth => FragmentShading::SmoothVertexColor,
                };
                for i in 1..count - 1 {
                    let Some(tri) = screen_colored_shaded_triangle(
                        [polygon[0], polygon[i], polygon[i + 1]],
                        [poly_norms[0], poly_norms[i], poly_norms[i + 1]],
                        [poly_colors[0], poly_colors[i], poly_colors[i + 1]],
                        self.width,
                        self.height,
                    ) else {
                        continue;
                    };
                    stats.triangles_rasterized += 1;
                    stats.fragments_passed += rasterize_mesh_triangle(
                        tri,
                        frag_shading,
                        &options.material,
                        &light_dir,
                        &fill_dir,
                        &view_dir,
                        options.depth_test,
                        options.depth_write,
                        self.width,
                        self.height,
                        &mut color[..pixels],
                        &mut self.depth[..pixels],
                    );
                }
            } else {
                let frag_shading = match options.shading {
                    ShadingMode::Flat => {
                        FragmentShading::FlatSingle(options.material.shade(&face_normal, &view_dir))
                    }
                    ShadingMode::Smooth => FragmentShading::SmoothSingle,
                };
                let (polygon, poly_norms, count) =
                    clip_triangle_with_normals(&clip, &v_normals, near);
                if count < 3 {
                    stats.near_plane_clipped += 1;
                    continue;
                }
                for i in 1..count - 1 {
                    let Some(tri) = screen_shaded_triangle(
                        [polygon[0], polygon[i], polygon[i + 1]],
                        [poly_norms[0], poly_norms[i], poly_norms[i + 1]],
                        self.width,
                        self.height,
                    ) else {
                        continue;
                    };
                    stats.triangles_rasterized += 1;
                    stats.fragments_passed += rasterize_mesh_triangle(
                        tri,
                        frag_shading,
                        &options.material,
                        &light_dir,
                        &fill_dir,
                        &view_dir,
                        options.depth_test,
                        options.depth_write,
                        self.width,
                        self.height,
                        &mut color[..pixels],
                        &mut self.depth[..pixels],
                    );
                }
            }
        }

        Ok(stats)
    }

    /// Draw depth-tested 3D line segments into the active frame.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::ColorBufferTooSmall`] or [`RenderError::DegenerateCamera`].
    pub fn draw_lines(
        &mut self,
        segments: &[(Point3r, Point3r)],
        camera: &OrbitCamera,
        color: &mut [u32],
        line_color: Rgba8,
        thickness: u32,
        depth_test: bool,
    ) -> Result<usize, RenderError> {
        let pixels = pixel_count(self.width, self.height);
        if pixels == 0 || segments.is_empty() {
            return Ok(0);
        }
        if color.len() < pixels {
            return Err(RenderError::ColorBufferTooSmall {
                needed: pixels,
                provided: color.len(),
            });
        }
        let aspect = Real::from(self.width) / Real::from(self.height);
        let vp = camera
            .view_projection(aspect)
            .ok_or(RenderError::DegenerateCamera)?;
        let near = camera.near();
        let mut written = 0usize;

        for (p0, p1) in segments {
            let c0 = transform(&vp, &to_homogeneous(p0));
            let c1 = transform(&vp, &to_homogeneous(p1));
            let Some((ca, cb)) = clip_segment_against_near_plane(c0, c1, near) else {
                continue;
            };
            let Some(sa) = project_clip_point(ca, self.width, self.height) else {
                continue;
            };
            let Some(sb) = project_clip_point(cb, self.width, self.height) else {
                continue;
            };
            written += rasterize_line(
                sa,
                sb,
                line_color,
                thickness,
                depth_test,
                self.width,
                self.height,
                &mut color[..pixels],
                &self.depth[..pixels],
            );
        }
        Ok(written)
    }

    /// Draw depth-tested 3D point markers into the active frame.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::ColorBufferTooSmall`] or [`RenderError::DegenerateCamera`].
    #[expect(
        clippy::too_many_arguments,
        reason = "public overlay entry point mirrors colour, outline, radius, and depth toggle"
    )]
    pub fn draw_points(
        &mut self,
        points: &[Point3r],
        camera: &OrbitCamera,
        color: &mut [u32],
        point_color: Rgba8,
        outline_color: Option<Rgba8>,
        radius_px: u32,
        depth_test: bool,
    ) -> Result<usize, RenderError> {
        let pixels = pixel_count(self.width, self.height);
        if pixels == 0 || points.is_empty() {
            return Ok(0);
        }
        if color.len() < pixels {
            return Err(RenderError::ColorBufferTooSmall {
                needed: pixels,
                provided: color.len(),
            });
        }
        let aspect = Real::from(self.width) / Real::from(self.height);
        let vp = camera
            .view_projection(aspect)
            .ok_or(RenderError::DegenerateCamera)?;
        let near = camera.near();
        let mut written = 0usize;

        for p in points {
            let c = transform(&vp, &to_homogeneous(p));
            if c[3] < near || !c[3].is_finite() {
                continue;
            }
            let Some(sp) = project_clip_point(c, self.width, self.height) else {
                continue;
            };
            written += rasterize_point(
                sp,
                point_color,
                outline_color,
                radius_px,
                depth_test,
                self.width,
                self.height,
                &mut color[..pixels],
                &self.depth[..pixels],
            );
        }
        Ok(written)
    }
}

/// Project a single clip-space point (with `w > 0`) to viewport coordinates.
fn project_clip_point(
    v: super::super::transform::Vec4,
    width: u32,
    height: u32,
) -> Option<ScreenPoint> {
    let w = v[3];
    if !w.is_finite() || w <= 0.0 {
        return None;
    }
    let inv_w = 1.0 / w;
    let ndc_x = v[0] * inv_w;
    let ndc_y = v[1] * inv_w;
    if !ndc_x.is_finite() || !ndc_y.is_finite() {
        return None;
    }
    Some(ScreenPoint {
        x: (ndc_x + 1.0) * 0.5 * Real::from(width),
        y: (1.0 - ndc_y) * 0.5 * Real::from(height),
        inv_w,
    })
}

/// Intersect a camera picking ray through viewport pixel `(px, py)` against `mesh`
/// using exact Möller–Trumbore ray-triangle tests with AABB slab rejection.
///
/// Only `mesh` is tested, so callers can pass a single anatomical surface (e.g.,
/// a patient head mesh) to guarantee overlays never steal picks.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "Möller–Trumbore ray-triangle intersection uses standard h, a, f, s, u, q, v, t variables"
)]
pub fn pick_mesh(
    mesh: &IndexedMesh<Real>,
    camera: &OrbitCamera,
    px: Real,
    py: Real,
    width: u32,
    height: u32,
) -> Option<PickHit> {
    if mesh.faces.as_slice().is_empty() {
        return None;
    }
    let (origin, dir) = camera.pixel_ray(px, py, width, height)?;
    let bounds = mesh.bounding_box();
    let near = camera.near();
    let far = camera.far();

    // Fast AABB slab test before iterating triangles.
    let mut t_min = near;
    let mut t_max = far;
    for (o, (d, (bmin, bmax))) in
        [origin.x, origin.y, origin.z]
            .into_iter()
            .zip([dir.x, dir.y, dir.z].into_iter().zip([
                (bounds.min.x, bounds.max.x),
                (bounds.min.y, bounds.max.y),
                (bounds.min.z, bounds.max.z),
            ]))
    {
        if d.abs() < 1.0e-12 {
            if o < bmin || o > bmax {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (bmin - o) * inv;
            let mut t2 = (bmax - o) * inv;
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    let mut best: Option<PickHit> = None;
    let mut best_t = far;
    for (face_index, face) in mesh.faces.as_slice().iter().enumerate() {
        let [ia, ib, ic] = face.vertices;
        let v0 = *mesh.vertices.position(ia);
        let v1 = *mesh.vertices.position(ib);
        let v2 = *mesh.vertices.position(ic);
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let h = dir.cross(e2);
        let a = e1.dot(h);
        if !a.is_finite() || a.abs() < 1.0e-12 {
            continue;
        }
        let f = 1.0 / a;
        let s = origin - v0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(e1);
        let v = f * dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = f * e2.dot(q);
        if t.is_finite() && t >= near && t < best_t {
            let raw_n = e1.cross(e2);
            let nl = raw_n.norm();
            let normal = if nl.is_finite() && nl > 1.0e-12 {
                raw_n / nl
            } else {
                -dir
            };
            best_t = t;
            best = Some(PickHit {
                point: origin + dir * t,
                normal,
                distance: t,
                face_index,
            });
        }
    }
    best
}

/// `width * height` as a pixel count, saturating rather than wrapping.
fn pixel_count(width: u32, height: u32) -> usize {
    usize::try_from(width)
        .expect("renderer width fits in usize")
        .saturating_mul(usize::try_from(height).expect("renderer height fits in usize"))
}

#[cfg(test)]
mod vertex_color_tests {
    use super::*;

    fn rgb(packed: u32) -> (u8, u8, u8) {
        let [_, r, g, b] = packed.to_be_bytes();
        (r, g, b)
    }

    fn front_facing_triangle(x_depth: Real) -> IndexedMesh<Real> {
        let mut mesh = IndexedMesh::new();
        let n = Vector3r::new(1.0, 0.0, 0.0);
        let a = mesh.add_vertex_unique(Point3r::new(x_depth, -2.0, -1.5), n);
        let b = mesh.add_vertex_unique(Point3r::new(x_depth, 2.0, -1.5), n);
        let c = mesh.add_vertex_unique(Point3r::new(x_depth, 0.0, 2.0), n);
        mesh.add_face(a, b, c);
        mesh
    }

    fn quad_at(x_depth: Real, half: Real) -> IndexedMesh<Real> {
        let mut mesh = IndexedMesh::new();
        let normal = Vector3r::new(1.0, 0.0, 0.0);
        let v0 = mesh.add_vertex_unique(Point3r::new(x_depth, -half, -half), normal);
        let v1 = mesh.add_vertex_unique(Point3r::new(x_depth, half, -half), normal);
        let v2 = mesh.add_vertex_unique(Point3r::new(x_depth, half, half), normal);
        let v3 = mesh.add_vertex_unique(Point3r::new(x_depth, -half, half), normal);
        mesh.add_face(v0, v1, v2);
        mesh.add_face(v0, v2, v3);
        mesh
    }

    #[test]
    fn draw_colored_mesh_interpolates_vertex_colors_flat_and_smooth() {
        let mesh = front_facing_triangle(0.0);
        let colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
        let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 6.0);
        let bg = Rgba8::BLACK;
        let (width, height) = (96_u32, 96_u32);

        for shading in [ShadingMode::Flat, ShadingMode::Smooth] {
            let Ok(mut renderer) = Renderer::new(width, height) else {
                panic!("valid renderer size");
            };
            let mut pixels = vec![0_u32; (width * height) as usize];
            if let Err(err) = renderer.clear(&mut pixels, bg) {
                panic!("clear failed: {err}");
            }
            let opts = DrawOptions::default()
                .with_color(Rgba8::WHITE)
                .with_cull(CullMode::None)
                .with_shading(shading);
            if let Err(err) = renderer.draw_colored_mesh(&mesh, &colors, &cam, &mut pixels, &opts) {
                panic!("draw_colored_mesh failed: {err}");
            }
            let mut has_red = false;
            let mut has_green = false;
            let mut has_blue = false;
            for &px in &pixels {
                if px == bg.to_argb32() {
                    continue;
                }
                let (red, green, blue) = rgb(px);
                if red > green.saturating_add(40) && red > blue.saturating_add(40) {
                    has_red = true;
                }
                if green > red.saturating_add(40) && green > blue.saturating_add(40) {
                    has_green = true;
                }
                if blue > red.saturating_add(40) && blue > green.saturating_add(40) {
                    has_blue = true;
                }
            }
            assert!(has_red, "expected red-dominant pixels in {shading:?}");
            assert!(has_green, "expected green-dominant pixels in {shading:?}");
            assert!(has_blue, "expected blue-dominant pixels in {shading:?}");
        }
    }

    #[test]
    fn draw_colored_mesh_preserves_depth_occlusion_and_translucency() {
        let far_mesh = quad_at(-1.0, 2.0);
        let near_mesh = quad_at(1.0, 1.0);
        let far_colors = [[0, 0, 255]; 4];
        let near_colors = [[255, 0, 0]; 4];
        let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
        let (w, h) = (64_u32, 64_u32);
        let center_idx = ((h / 2) * w + (w / 2)) as usize;

        // Opaque nearer red quad occludes farther blue quad.
        let Ok(mut renderer) = Renderer::new(w, h) else {
            panic!("valid renderer size");
        };
        let mut pixels = vec![0_u32; (w * h) as usize];
        if let Err(err) = renderer.clear(&mut pixels, Rgba8::BLACK) {
            panic!("clear failed: {err}");
        }
        let opaque = DrawOptions::default()
            .with_color(Rgba8::WHITE)
            .with_cull(CullMode::None)
            .with_shading(ShadingMode::Smooth);
        if let Err(err) =
            renderer.draw_colored_mesh(&near_mesh, &near_colors, &cam, &mut pixels, &opaque)
        {
            panic!("draw near failed: {err}");
        }
        if let Err(err) =
            renderer.draw_colored_mesh(&far_mesh, &far_colors, &cam, &mut pixels, &opaque)
        {
            panic!("draw far failed: {err}");
        }
        let (cr, _cg, cb) = rgb(pixels[center_idx]);
        assert!(cr > cb.saturating_add(40), "near red must occlude far blue");

        // Translucent nearer red quad blends over opaque farther blue quad.
        let mut blend_pixels = vec![0_u32; (w * h) as usize];
        if let Err(err) = renderer.clear(&mut blend_pixels, Rgba8::BLACK) {
            panic!("clear failed: {err}");
        }
        if let Err(err) =
            renderer.draw_colored_mesh(&far_mesh, &far_colors, &cam, &mut blend_pixels, &opaque)
        {
            panic!("draw far failed: {err}");
        }
        let translucent = DrawOptions::translucent(Rgba8::rgba(255, 255, 255, 128))
            .with_cull(CullMode::None)
            .with_shading(ShadingMode::Smooth);
        if let Err(err) = renderer.draw_colored_mesh(
            &near_mesh,
            &near_colors,
            &cam,
            &mut blend_pixels,
            &translucent,
        ) {
            panic!("draw translucent near failed: {err}");
        }
        let (br, _bg, bb) = rgb(blend_pixels[center_idx]);
        assert!(
            br > 40 && bb > 40,
            "expected red+blue blend, got ({br}, {bb})"
        );
    }

    #[test]
    fn draw_colored_mesh_falls_back_to_single_color_when_empty_or_mismatched() {
        let mesh = front_facing_triangle(0.0);
        let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 6.0);
        let (w, h) = (64_u32, 64_u32);
        let opts = DrawOptions::default()
            .with_color(Rgba8::rgb(40, 180, 120))
            .with_cull(CullMode::None)
            .with_shading(ShadingMode::Smooth);

        let Ok(mut renderer) = Renderer::new(w, h) else {
            panic!("valid renderer size");
        };
        let mut ref_pixels = vec![0_u32; (w * h) as usize];
        if let Err(err) = renderer.clear(&mut ref_pixels, Rgba8::BLACK) {
            panic!("clear failed: {err}");
        }
        if let Err(err) = renderer.draw_mesh(&mesh, &cam, &mut ref_pixels, &opts) {
            panic!("draw_mesh failed: {err}");
        }

        for bad_colors in [&[][..], &[[255, 0, 0], [0, 255, 0]][..]] {
            let mut test_pixels = vec![0_u32; (w * h) as usize];
            if let Err(err) = renderer.clear(&mut test_pixels, Rgba8::BLACK) {
                panic!("clear failed: {err}");
            }
            if let Err(err) =
                renderer.draw_colored_mesh(&mesh, bad_colors, &cam, &mut test_pixels, &opts)
            {
                panic!("draw_colored_mesh fallback failed: {err}");
            }
            assert_eq!(test_pixels, ref_pixels);
        }
    }
}
