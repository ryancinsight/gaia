//! A frame in progress: one cleared depth buffer shared by any number of draws.
//!
//! [`Renderer::begin_frame`](super::Renderer::begin_frame) clears the depth
//! buffer (and, optionally, the colour target) and returns a [`Frame`]. Each
//! [`Frame::draw`] rasterises one mesh with its own [`SurfaceStyle`] against
//! the same depth buffer, so several meshes — a registered surface set, an
//! instrument over an anatomy, a part over its fixture — occlude each other
//! correctly whatever order they are drawn in.

use crate::domain::core::scalar::{Point3r, Real, Vector3r};

use super::super::transform::{to_homogeneous, transform, Mat4};
use super::clip::{clip_against_near_plane, ClipVertex};
use super::color::Rgba8;
use super::lighting::{rgb_to_rgba8, Interpolation};
use super::rasterize::{interpolate, rasterize, screen_triangle, ScreenVertex};
use super::settings::CullMode;
use super::source::{SourceTriangle, TriangleSource};
use super::stats::RenderStats;
use super::style::{Shading, SurfaceStyle};
use super::target::{AlphaMode, ColorTarget};

/// How a frame starts and how its pixels are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSettings {
    /// Colour written to every pixel before the first draw, or `None` to keep
    /// what the target already holds and draw over it. The depth buffer is
    /// cleared either way.
    pub clear_color: Option<Rgba8>,
    /// How alpha is stored, for the clear colour and every fragment.
    pub alpha: AlphaMode,
}

impl Default for FrameSettings {
    /// Cleared to transparent black, straight alpha: a layer that composites
    /// to nothing where no surface is drawn.
    fn default() -> Self {
        Self {
            clear_color: Some(Rgba8::new(0, 0, 0, 0)),
            alpha: AlphaMode::Straight,
        }
    }
}

/// The per-frame viewpoint facts every draw needs.
#[derive(Debug, Clone, Copy)]
pub(super) struct ViewState {
    pub(super) eye: Point3r,
    pub(super) forward: Vector3r,
    pub(super) near: Real,
    pub(super) view_projection: Mat4,
}

/// A frame being drawn: the renderer's depth buffer and the caller's colour
/// target, both borrowed for the frame's lifetime.
#[derive(Debug)]
pub struct Frame<'a, T: ColorTarget + ?Sized> {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: &'a mut [Real],
    pub(super) target: &'a mut T,
    /// `None` for a zero-sized viewport, in which every draw is a no-op.
    pub(super) view: Option<ViewState>,
    pub(super) alpha: AlphaMode,
    pub(super) stats: RenderStats,
}

impl<T: ColorTarget + ?Sized> Frame<'_, T> {
    /// Rasterise `mesh` with `style`, testing against and updating the depth
    /// buffer this frame shares with every other draw.
    ///
    /// Returns this draw's counters; [`Self::stats`] accumulates them.
    pub fn draw<M: TriangleSource + ?Sized>(
        &mut self,
        mesh: &M,
        style: &SurfaceStyle<'_>,
    ) -> RenderStats {
        let Some(view) = self.view else {
            return RenderStats::default();
        };
        let mut stats = RenderStats::default();
        let reads_normals = matches!(
            style.shading,
            Shading::Lit {
                interpolation: Interpolation::Gouraud | Interpolation::Phong,
                ..
            }
        );
        mesh.visit_triangles(reads_normals, |triangle| {
            self.draw_triangle(triangle, style, &view, &mut stats);
        });
        self.stats += stats;
        stats
    }

    /// The counters of every draw so far.
    #[must_use]
    pub const fn stats(&self) -> RenderStats {
        self.stats
    }

    /// The depth buffer, row-major, holding `1/w` per pixel; zero where
    /// nothing has been drawn yet.
    #[must_use]
    pub fn depth(&self) -> &[Real] {
        self.depth
    }

    /// End the frame, returning the counters of every draw.
    #[must_use]
    pub const fn finish(self) -> RenderStats {
        self.stats
    }

    fn draw_triangle(
        &mut self,
        triangle: &SourceTriangle,
        style: &SurfaceStyle<'_>,
        view: &ViewState,
        stats: &mut RenderStats,
    ) {
        stats.faces_considered += 1;
        let [pa, pb, pc] = triangle.positions;
        let raw_normal = (pb - pa).cross(pc - pa);
        let normal_len = raw_normal.norm();
        if !normal_len.is_finite() || normal_len <= 0.0 {
            stats.degenerate_faces += 1;
            return;
        }
        let normal = raw_normal / normal_len;

        // Under a perspective projection a face is front-facing exactly when
        // the eye lies on its outward side. The view axis is not a substitute:
        // `n · forward` misclassifies every face off that axis.
        let front = normal.dot(view.eye - pa) > 0.0;
        if style.cull == CullMode::Back && !front {
            stats.backface_culled += 1;
            return;
        }
        let flip = style.two_sided && !front;
        let side = if flip { -normal } else { normal };
        let alpha = self.alpha;

        match style.shading {
            Shading::Headlight(material) => {
                let pixel = T::encode(material.shade(&normal, &(-view.forward)), alpha);
                self.raster(&triangle.positions, [[0.0; 6]; 3], view, stats, |_, _| {
                    pixel
                });
            }
            Shading::Lit {
                material,
                lights,
                interpolation,
            } => {
                let opacity = material.alpha();
                match interpolation {
                    Interpolation::Flat => {
                        let centroid = Point3r::new(
                            (pa.x + pb.x + pc.x) / 3.0,
                            (pa.y + pb.y + pc.y) / 3.0,
                            (pa.z + pb.z + pc.z) / 3.0,
                        );
                        let to_eye = unit_or(view.eye - centroid, side);
                        let rgb = material.shade(&side, &to_eye, lights);
                        let pixel = T::encode(rgb_to_rgba8(rgb, opacity), alpha);
                        self.raster(&triangle.positions, [[]; 3], view, stats, |_, _| pixel);
                    }
                    Interpolation::Gouraud => {
                        let normals = vertex_normals(triangle, side, flip);
                        let mut varyings = [[0.0; 3]; 3];
                        for (slot, (p, n)) in varyings
                            .iter_mut()
                            .zip(triangle.positions.iter().zip(normals))
                        {
                            let to_eye = unit_or(view.eye - p, n);
                            *slot = material.shade(&n, &to_eye, lights);
                        }
                        self.raster(&triangle.positions, varyings, view, stats, |v, w| {
                            T::encode(rgb_to_rgba8(interpolate(v, w), opacity), alpha)
                        });
                    }
                    Interpolation::Phong => {
                        let normals = vertex_normals(triangle, side, flip);
                        let mut varyings = [[0.0; 6]; 3];
                        for (slot, (p, n)) in varyings
                            .iter_mut()
                            .zip(triangle.positions.iter().zip(normals))
                        {
                            *slot = [p.x, p.y, p.z, n.x, n.y, n.z];
                        }
                        let eye = view.eye;
                        self.raster(&triangle.positions, varyings, view, stats, |v, w| {
                            let c = interpolate(v, w);
                            let n = unit_or(Vector3r::new(c[3], c[4], c[5]), side);
                            let to_eye = unit_or(eye - Point3r::new(c[0], c[1], c[2]), n);
                            let rgb = material.shade(&n, &to_eye, lights);
                            T::encode(rgb_to_rgba8(rgb, opacity), alpha)
                        });
                    }
                }
            }
        }
    }

    /// Transform, clip, and rasterise one triangle with `shade`.
    fn raster<F, const N: usize>(
        &mut self,
        positions: &[Point3r; 3],
        varyings: [[Real; N]; 3],
        view: &ViewState,
        stats: &mut RenderStats,
        mut shade: F,
    ) where
        F: FnMut(&[ScreenVertex<N>; 3], [Real; 3]) -> T::Pixel,
    {
        let vertex = |i: usize| ClipVertex {
            position: transform(&view.view_projection, &to_homogeneous(&positions[i])),
            varyings: varyings[i],
        };
        let clip = [vertex(0), vertex(1), vertex(2)];
        let (polygon, count) = clip_against_near_plane(&clip, view.near);
        if count < 3 {
            stats.near_plane_clipped += 1;
            return;
        }
        // Fan-triangulate the clipped polygon. The near plane can turn a
        // triangle into a quad, and a fan covers both cases.
        for i in 1..count - 1 {
            let Some(screen) = screen_triangle(
                [polygon[0], polygon[i], polygon[i + 1]],
                self.width,
                self.height,
            ) else {
                continue;
            };
            stats.triangles_rasterized += 1;
            stats.fragments_passed += rasterize(
                screen,
                self.width,
                self.height,
                self.target,
                self.depth,
                &mut shade,
            );
        }
    }
}

/// `v` normalised, or `fallback` when `v` has no direction.
#[inline]
fn unit_or(v: Vector3r, fallback: Vector3r) -> Vector3r {
    let len = v.norm();
    if len.is_finite() && len > 0.0 {
        v / len
    } else {
        fallback
    }
}

/// The shading normal at each corner: the source's vertex normal where it has
/// a usable one, reversed with the face for a two-sided back face, and the
/// face's own shading normal otherwise.
fn vertex_normals(triangle: &SourceTriangle, side: Vector3r, flip: bool) -> [Vector3r; 3] {
    let Some(normals) = triangle.normals else {
        return [side; 3];
    };
    normals.map(|n| {
        let len = n.norm();
        if len.is_finite() && len > 0.0 {
            if flip {
                -n / len
            } else {
                n / len
            }
        } else {
            side
        }
    })
}
