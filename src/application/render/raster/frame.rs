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
use super::lighting::{rgb_to_rgba8, DirectionalLight, Interpolation, PhongMaterial, Rgb};
use super::rasterize::{interpolate, rasterize, screen_triangle, ScreenVertex};
use super::settings::{CullMode, Material};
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
            clear_color: Some(Rgba8::rgba(0, 0, 0, 0)),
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
    /// The renderer's per-vertex lighting cache, reused across draws and
    /// frames so per-vertex shading allocates only when a mesh outgrows it.
    pub(super) vertex_colors: &'a mut Vec<Rgb>,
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
    ///
    /// The alpha convention, the shading model and its interpolation are
    /// resolved here, once per draw, into a face loop compiled for exactly
    /// that combination, so neither the per-face nor the per-fragment path
    /// branches on them.
    pub fn draw<M: TriangleSource + ?Sized>(
        &mut self,
        mesh: &M,
        style: &SurfaceStyle<'_>,
    ) -> RenderStats {
        let Some(view) = self.view else {
            return RenderStats::default();
        };
        let stats = match self.alpha {
            AlphaMode::Straight => self.draw_style::<M, false>(mesh, style, &view),
            AlphaMode::Premultiplied => self.draw_style::<M, true>(mesh, style, &view),
        };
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

    /// Pick the face loop for `style` under the alpha convention `PREMUL`.
    fn draw_style<M: TriangleSource + ?Sized, const PREMUL: bool>(
        &mut self,
        mesh: &M,
        style: &SurfaceStyle<'_>,
        view: &ViewState,
    ) -> RenderStats {
        let sides = Sides {
            cull_back: style.cull == CullMode::Back,
            two_sided: style.two_sided,
        };
        match style.shading {
            Shading::Headlight(material) => {
                self.draw_faces::<M, _, false, PREMUL>(mesh, sides, view, &mut Headlight(material))
            }
            Shading::Lit {
                material,
                lights,
                interpolation,
            } => {
                let lit = Lit {
                    material,
                    lights,
                    opacity: material.alpha(),
                };
                match interpolation {
                    Interpolation::Flat => {
                        self.draw_faces::<M, _, false, PREMUL>(mesh, sides, view, &mut FlatLit(lit))
                    }
                    Interpolation::Gouraud => {
                        // Moved out for the draw so the face loop can borrow
                        // the frame and the cache at once; moved back after,
                        // keeping its allocation for the next draw.
                        let mut colors = core::mem::take(&mut *self.vertex_colors);
                        let layers = 1 + usize::from(sides.two_sided);
                        colors.clear();
                        colors.resize(mesh.vertex_count().saturating_mul(layers), UNLIT);
                        let mut shader = Gouraud {
                            lit,
                            colors: &mut colors,
                            layers,
                        };
                        let stats =
                            self.draw_faces::<M, _, true, PREMUL>(mesh, sides, view, &mut shader);
                        *self.vertex_colors = colors;
                        stats
                    }
                    Interpolation::Phong => {
                        self.draw_faces::<M, _, true, PREMUL>(mesh, sides, view, &mut PhongLit(lit))
                    }
                }
            }
        }
    }

    /// The face loop: reject degenerate faces, cull, pick the lit side, and
    /// hand each surviving face to `shader`.
    fn draw_faces<M, S, const WITH_NORMALS: bool, const PREMUL: bool>(
        &mut self,
        mesh: &M,
        sides: Sides,
        view: &ViewState,
        shader: &mut S,
    ) -> RenderStats
    where
        M: TriangleSource + ?Sized,
        S: FaceShader,
    {
        let mut stats = RenderStats::default();
        mesh.visit_triangles::<WITH_NORMALS, _>(|triangle| {
            stats.faces_considered += 1;
            let [pa, pb, pc] = triangle.positions;
            let raw_normal = (pb - pa).cross(pc - pa);
            let normal_len = raw_normal.norm();
            if !normal_len.is_finite() || normal_len <= 0.0 {
                stats.degenerate_faces += 1;
                return;
            }
            let normal = raw_normal / normal_len;

            // Under a perspective projection a face is front-facing exactly
            // when the eye lies on its outward side. The view axis is not a
            // substitute: `n · forward` misclassifies every face off that axis.
            let front = normal.dot(view.eye - pa) > 0.0;
            if sides.cull_back && !front {
                stats.backface_culled += 1;
                return;
            }
            let flip = sides.two_sided && !front;
            let face = Face {
                triangle,
                normal,
                side: if flip { -normal } else { normal },
                flip,
            };
            shader.shade::<T, PREMUL>(self, &face, view, &mut stats);
        });
        stats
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

/// The culling and sidedness of one draw.
#[derive(Debug, Clone, Copy)]
struct Sides {
    cull_back: bool,
    two_sided: bool,
}

/// A face that survived culling.
struct Face<'t> {
    triangle: &'t SourceTriangle,
    /// The unit geometric normal, from the winding.
    normal: Vector3r,
    /// The normal of the side that is lit: `normal`, reversed for a two-sided
    /// back face.
    side: Vector3r,
    /// Whether `side` is reversed.
    flip: bool,
}

/// One shading model's per-face work: compute what the face carries and
/// rasterise it. Each model is its own type, so the face loop is compiled
/// once per model with the model's code inlined into it.
trait FaceShader {
    fn shade<T: ColorTarget + ?Sized, const PREMUL: bool>(
        &mut self,
        frame: &mut Frame<'_, T>,
        face: &Face<'_>,
        view: &ViewState,
        stats: &mut RenderStats,
    );
}

/// Encode under the alpha convention fixed for the draw. `PREMUL` is a
/// constant here, so an inlined [`ColorTarget::encode`] folds its match away.
#[inline]
fn encode<T: ColorTarget + ?Sized, const PREMUL: bool>(color: Rgba8) -> T::Pixel {
    T::encode(
        color,
        if PREMUL {
            AlphaMode::Premultiplied
        } else {
            AlphaMode::Straight
        },
    )
}

/// Flat headlight shading: one pixel per face, no varyings.
struct Headlight(Material);

impl FaceShader for Headlight {
    #[inline]
    fn shade<T: ColorTarget + ?Sized, const PREMUL: bool>(
        &mut self,
        frame: &mut Frame<'_, T>,
        face: &Face<'_>,
        view: &ViewState,
        stats: &mut RenderStats,
    ) {
        let pixel = encode::<T, PREMUL>(self.0.shade(&face.normal, &(-view.forward)));
        frame.raster(&face.triangle.positions, [[]; 3], view, stats, |_, _| pixel);
    }
}

/// What every Phong-family model evaluates with.
#[derive(Clone, Copy)]
struct Lit<'l> {
    material: PhongMaterial,
    lights: &'l [DirectionalLight],
    opacity: u8,
}

impl Lit<'_> {
    /// The lit colour at `p` with unit shading normal `n`.
    #[inline]
    fn at(&self, p: &Point3r, n: Vector3r, eye: Point3r) -> Rgb {
        let to_eye = unit_or(eye - p, n);
        self.material.shade(&n, &to_eye, self.lights)
    }
}

/// Phong-family lighting once per face, at its centroid.
struct FlatLit<'l>(Lit<'l>);

impl FaceShader for FlatLit<'_> {
    #[inline]
    fn shade<T: ColorTarget + ?Sized, const PREMUL: bool>(
        &mut self,
        frame: &mut Frame<'_, T>,
        face: &Face<'_>,
        view: &ViewState,
        stats: &mut RenderStats,
    ) {
        let [pa, pb, pc] = face.triangle.positions;
        let centroid = Point3r::new(
            (pa.x + pb.x + pc.x) / 3.0,
            (pa.y + pb.y + pc.y) / 3.0,
            (pa.z + pb.z + pc.z) / 3.0,
        );
        let rgb = self.0.at(&centroid, face.side, view.eye);
        let pixel = encode::<T, PREMUL>(rgb_to_rgba8(rgb, self.0.opacity));
        frame.raster(&face.triangle.positions, [[]; 3], view, stats, |_, _| pixel);
    }
}

/// An unlit entry of the per-vertex cache. Lighting is clamped to `[0, 1]`,
/// so a lit entry is never NaN.
const UNLIT: Rgb = [Real::NAN; 3];

/// Phong-family lighting at the vertices, interpolated across the face.
///
/// A vertex's colour depends only on its position, its own normal and the
/// side lit, so it is cached per vertex and side for the draw: on an indexed
/// mesh each vertex is lit once instead of once per incident face (about six
/// times on a closed surface). A corner that falls back to the face normal
/// depends on the face and is lit per face, as is a corner whose index is
/// outside the cache.
struct Gouraud<'l, 'c> {
    lit: Lit<'l>,
    /// `layers` entries per vertex: the front side, then (two-sided draws
    /// only) the reversed side.
    colors: &'c mut [Rgb],
    layers: usize,
}

impl Gouraud<'_, '_> {
    fn corner(&mut self, face: &Face<'_>, corner: usize, eye: Point3r) -> Rgb {
        let p = &face.triangle.positions[corner];
        let Some(normals) = face.triangle.normals else {
            return self.lit.at(p, face.side, eye);
        };
        let slot = face.triangle.vertices[corner]
            .checked_mul(self.layers)
            .and_then(|key| self.colors.get_mut(key + usize::from(face.flip)));
        if let Some(cached) = &slot
            && !cached[0].is_nan()
        {
            return **cached;
        }
        match unit_normal(normals[corner], face.flip) {
            Some(n) => {
                let rgb = self.lit.at(p, n, eye);
                if let Some(slot) = slot {
                    *slot = rgb;
                }
                rgb
            }
            None => self.lit.at(p, face.side, eye),
        }
    }
}

impl FaceShader for Gouraud<'_, '_> {
    #[inline]
    fn shade<T: ColorTarget + ?Sized, const PREMUL: bool>(
        &mut self,
        frame: &mut Frame<'_, T>,
        face: &Face<'_>,
        view: &ViewState,
        stats: &mut RenderStats,
    ) {
        let varyings = [
            self.corner(face, 0, view.eye),
            self.corner(face, 1, view.eye),
            self.corner(face, 2, view.eye),
        ];
        let opacity = self.lit.opacity;
        frame.raster(&face.triangle.positions, varyings, view, stats, |v, w| {
            encode::<T, PREMUL>(rgb_to_rgba8(interpolate(v, w), opacity))
        });
    }
}

/// Phong-family lighting per fragment, from an interpolated position and
/// normal.
struct PhongLit<'l>(Lit<'l>);

impl FaceShader for PhongLit<'_> {
    #[inline]
    fn shade<T: ColorTarget + ?Sized, const PREMUL: bool>(
        &mut self,
        frame: &mut Frame<'_, T>,
        face: &Face<'_>,
        view: &ViewState,
        stats: &mut RenderStats,
    ) {
        let normals = vertex_normals(face);
        let mut varyings = [[0.0; 6]; 3];
        for (slot, (p, n)) in varyings
            .iter_mut()
            .zip(face.triangle.positions.iter().zip(normals))
        {
            *slot = [p.x, p.y, p.z, n.x, n.y, n.z];
        }
        let (lit, side, eye) = (self.0, face.side, view.eye);
        frame.raster(&face.triangle.positions, varyings, view, stats, |v, w| {
            let c = interpolate(v, w);
            let n = unit_or(Vector3r::new(c[3], c[4], c[5]), side);
            let rgb = lit.at(&Point3r::new(c[0], c[1], c[2]), n, eye);
            encode::<T, PREMUL>(rgb_to_rgba8(rgb, lit.opacity))
        });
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

/// A source vertex normal made unit length and reversed with the face for a
/// two-sided back face, or `None` when it has no usable direction.
#[inline]
fn unit_normal(n: Vector3r, flip: bool) -> Option<Vector3r> {
    let len = n.norm();
    (len.is_finite() && len > 0.0).then(|| if flip { -n / len } else { n / len })
}

/// The shading normal at each corner: the source's vertex normal where it has
/// a usable one, reversed with the face for a two-sided back face, and the
/// face's own shading normal otherwise.
fn vertex_normals(face: &Face<'_>) -> [Vector3r; 3] {
    let Some(normals) = face.triangle.normals else {
        return [face.side; 3];
    };
    normals.map(|n| unit_normal(n, face.flip).unwrap_or(face.side))
}
