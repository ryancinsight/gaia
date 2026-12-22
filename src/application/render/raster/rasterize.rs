//! Scanline fill of a screen-space triangle, testing a depth buffer.

use crate::domain::core::scalar::{Real, Vector3r};
use eunomia::FloatElement;

use super::super::transform::Vec4;
use super::clip::ClipVertex;
use super::color::Rgba8;
use super::settings::Material;
use super::target::ColorTarget;

/// A screen-space overlay vertex (position and depth key `1/w`) for lines and point markers.
#[derive(Debug, Clone, Copy)]
pub(super) struct ScreenPoint {
    pub(super) x: Real,
    pub(super) y: Real,
    pub(super) inv_w: Real,
}

/// A screen-space vertex with perspective-divided normal and RGB color for shading.
#[derive(Debug, Clone, Copy)]
pub(super) struct ShadedVertex {
    pub(super) x: Real,
    pub(super) y: Real,
    pub(super) inv_w: Real,
    pub(super) nx_over_w: Real,
    pub(super) ny_over_w: Real,
    pub(super) nz_over_w: Real,
    pub(super) r_over_w: Real,
    pub(super) g_over_w: Real,
    pub(super) b_over_w: Real,
}

/// Fragment shading mode selecting single-color vs perspective-correct vertex color.
#[derive(Debug, Clone, Copy)]
pub(super) enum FragmentShading {
    FlatSingle(Rgba8),
    FlatVertexColor(Vector3r),
    SmoothSingle,
    SmoothVertexColor,
}

/// Perspective-divide clip-space vertices and world normals into viewport space.
pub(super) fn screen_shaded_triangle(
    clip: [Vec4; 3],
    normals: [Vector3r; 3],
    width: u32,
    height: u32,
) -> Option<[ShadedVertex; 3]> {
    screen_colored_shaded_triangle(clip, normals, [[1.0; 3]; 3], width, height)
}

/// Perspective-divide clip-space vertices, world normals, and RGB colors into viewport space.
pub(super) fn screen_colored_shaded_triangle(
    clip: [Vec4; 3],
    normals: [Vector3r; 3],
    colors: [[Real; 3]; 3],
    width: u32,
    height: u32,
) -> Option<[ShadedVertex; 3]> {
    let mut out = [ShadedVertex {
        x: 0.0,
        y: 0.0,
        inv_w: 0.0,
        nx_over_w: 0.0,
        ny_over_w: 0.0,
        nz_over_w: 0.0,
        r_over_w: 0.0,
        g_over_w: 0.0,
        b_over_w: 0.0,
    }; 3];
    for (((slot, v), n), c) in out
        .iter_mut()
        .zip(clip.iter())
        .zip(normals.iter())
        .zip(colors.iter())
    {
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
        slot.x = (ndc_x + 1.0) * 0.5 * Real::from(width);
        slot.y = (1.0 - ndc_y) * 0.5 * Real::from(height);
        slot.inv_w = inv_w;
        slot.nx_over_w = n.x * inv_w;
        slot.ny_over_w = n.y * inv_w;
        slot.nz_over_w = n.z * inv_w;
        slot.r_over_w = c[0] * inv_w;
        slot.g_over_w = c[1] * inv_w;
        slot.b_over_w = c[2] * inv_w;
    }
    Some(out)
}

fn modulate_channel(base: u8, factor: Real) -> u8 {
    let scaled = Real::from(base) * factor;
    if !scaled.is_finite() || scaled <= 0.0 {
        0
    } else if scaled >= 255.0 {
        255
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "modulated channel is finite and clamped into (0, 255) before rounding"
        )]
        {
            u8::try_from(scaled.round() as i64).unwrap_or(255)
        }
    }
}

fn modulated_material(material: &Material, r: Real, g: Real, b: Real) -> Material {
    Material {
        base_color: Rgba8::rgba(
            modulate_channel(material.base_color.r, r),
            modulate_channel(material.base_color.g, g),
            modulate_channel(material.base_color.b, b),
            material.base_color.a,
        ),
        ..*material
    }
}

/// Porter-Duff `src_over` alpha compositing over a packed `0xAARRGGBB` pixel.
#[inline]
const fn blend_over(src: Rgba8, dst_packed: u32) -> u32 {
    if src.a == 255 {
        return src.to_argb32();
    }
    if src.a == 0 {
        return dst_packed;
    }
    let a = src.a as u32;
    let inv_a = 255 - a;
    let dr = (dst_packed >> 16) & 0xFF;
    let dg = (dst_packed >> 8) & 0xFF;
    let db = dst_packed & 0xFF;
    let r = ((src.r as u32) * a + dr * inv_a + 127) / 255;
    let g = ((src.g as u32) * a + dg * inv_a + 127) / 255;
    let b = ((src.b as u32) * a + db * inv_a + 127) / 255;
    0xFF00_0000 | (r << 16) | (g << 8) | b
}

#[inline]
fn edge_s(a: &ShadedVertex, b: &ShadedVertex, px: Real, py: Real) -> Real {
    (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)
}

/// Rasterise a triangle with optional perspective-correct smooth shading,
/// per-vertex RGB modulation, depth testing/writing, and Porter-Duff alpha blending.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "internal rasteriser entry point mirrors screen bounds and lighting vectors"
)]
pub(super) fn rasterize_mesh_triangle(
    mut v: [ShadedVertex; 3],
    shading: FragmentShading,
    material: &Material,
    light_dir: &Vector3r,
    fill_dir: &Vector3r,
    view_dir: &Vector3r,
    depth_test: bool,
    depth_write: bool,
    width: u32,
    height: u32,
    pixels: &mut [u32],
    depth: &mut [Real],
) -> usize {
    let mut area = edge_s(&v[0], &v[1], v[2].x, v[2].y);
    if area == 0.0 || !area.is_finite() {
        return 0;
    }
    if area < 0.0 {
        v.swap(1, 2);
        area = -area;
    }

    let max_x = Real::from(width) - 1.0;
    let max_y = Real::from(height) - 1.0;
    let min_px = v
        .iter()
        .map(|s| s.x)
        .fold(Real::INFINITY, Real::min)
        .max(0.0);
    let max_px = v
        .iter()
        .map(|s| s.x)
        .fold(Real::NEG_INFINITY, Real::max)
        .min(max_x);
    let min_py = v
        .iter()
        .map(|s| s.y)
        .fold(Real::INFINITY, Real::min)
        .max(0.0);
    let max_py = v
        .iter()
        .map(|s| s.y)
        .fold(Real::NEG_INFINITY, Real::max)
        .min(max_y);
    if min_px > max_px || min_py > max_py {
        return 0;
    }

    let x0 = floor_pixel_coord(min_px);
    let x1 = floor_pixel_coord(max_px);
    let y0 = floor_pixel_coord(min_py);
    let y1 = floor_pixel_coord(max_py);
    let stride = usize::try_from(width).expect("raster width fits in usize");
    let inv_area = 1.0 / area;

    let mut written = 0;
    for y in y0..=y1 {
        let py = Real::from_integer(y) + 0.5;
        let row_off = usize::try_from(y).expect("screen y is non-negative") * stride;
        for x in x0..=x1 {
            let px = Real::from_integer(x) + 0.5;
            let w0 = edge_s(&v[1], &v[2], px, py);
            let w1 = edge_s(&v[2], &v[0], px, py);
            let w2 = edge_s(&v[0], &v[1], px, py);
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }
            let b0 = w0 * inv_area;
            let b1 = w1 * inv_area;
            let b2 = w2 * inv_area;
            let inv_w = b0 * v[0].inv_w + b1 * v[1].inv_w + b2 * v[2].inv_w;
            if inv_w.is_nan() || inv_w <= 0.0 {
                continue;
            }
            let index = row_off + usize::try_from(x).expect("screen x is non-negative");
            if depth_test && inv_w <= depth[index] {
                continue;
            }
            let interp_color = || {
                (
                    (b0 * v[0].r_over_w + b1 * v[1].r_over_w + b2 * v[2].r_over_w) / inv_w,
                    (b0 * v[0].g_over_w + b1 * v[1].g_over_w + b2 * v[2].g_over_w) / inv_w,
                    (b0 * v[0].b_over_w + b1 * v[1].b_over_w + b2 * v[2].b_over_w) / inv_w,
                )
            };
            let interp_normal = || {
                let nx = (b0 * v[0].nx_over_w + b1 * v[1].nx_over_w + b2 * v[2].nx_over_w) / inv_w;
                let ny = (b0 * v[0].ny_over_w + b1 * v[1].ny_over_w + b2 * v[2].ny_over_w) / inv_w;
                let nz = (b0 * v[0].nz_over_w + b1 * v[1].nz_over_w + b2 * v[2].nz_over_w) / inv_w;
                let nvec = Vector3r::new(nx, ny, nz);
                let nlen = nvec.norm();
                if nlen.is_finite() && nlen > 1.0e-12 {
                    nvec / nlen
                } else {
                    *light_dir
                }
            };
            let src_color = match shading {
                FragmentShading::FlatSingle(fc) => fc,
                FragmentShading::FlatVertexColor(fnorm) => {
                    let (vr, vg, vb) = interp_color();
                    modulated_material(material, vr, vg, vb).shade(&fnorm, view_dir)
                }
                FragmentShading::SmoothSingle => {
                    let unit_n = interp_normal();
                    material.shade_smooth(&unit_n, light_dir, fill_dir, view_dir)
                }
                FragmentShading::SmoothVertexColor => {
                    let unit_n = interp_normal();
                    let (vr, vg, vb) = interp_color();
                    modulated_material(material, vr, vg, vb)
                        .shade_smooth(&unit_n, light_dir, fill_dir, view_dir)
                }
            };
            if src_color.a == 0 {
                continue;
            }
            if depth_write {
                depth[index] = inv_w;
            }
            pixels[index] = if src_color.a == 255 {
                src_color.to_argb32()
            } else {
                blend_over(src_color, pixels[index])
            };
            written += 1;
        }
    }
    written
}

/// Rasterise a depth-tested thick line segment with a small front bias so
/// surface overlays (e.g., acoustic beam axis) stay crisp.
#[expect(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "steps is clamped to [1, 4096] and screen coordinates are clamped to [0, dim-1]"
)]
pub(super) fn rasterize_line(
    a: ScreenPoint,
    b: ScreenPoint,
    color: Rgba8,
    thickness: u32,
    depth_test: bool,
    width: u32,
    height: u32,
    pixels: &mut [u32],
    depth: &[Real],
) -> usize {
    if width == 0 || height == 0 || color.a == 0 {
        return 0;
    }
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if !len.is_finite() {
        return 0;
    }
    let steps = len.ceil().clamp(1.0, 4096.0) as usize;
    let r_half = i64::from(thickness.saturating_sub(1)) / 2;
    let r_max = i64::from(thickness.max(1)) - 1 - r_half;
    let w_i = i64::from(width);
    let h_i = i64::from(height);
    let stride = usize::try_from(width).expect("width fits in usize");
    let mut written = 0usize;

    for s in 0..=steps {
        let t = Real::from_integer(i64::try_from(s).unwrap_or(0))
            / Real::from_integer(i64::try_from(steps).unwrap_or(1));
        let px = a.x + dx * t;
        let py = a.y + dy * t;
        if px < -Real::from_integer(r_max + 1)
            || py < -Real::from_integer(r_max + 1)
            || px > Real::from_integer(w_i + r_max)
            || py > Real::from_integer(h_i + r_max)
        {
            continue;
        }
        let inv_w = (a.inv_w + (b.inv_w - a.inv_w) * t) * 1.002;
        if !inv_w.is_finite() || inv_w <= 0.0 {
            continue;
        }
        let cx = px.round() as i64;
        let cy = py.round() as i64;
        for oy in -r_half..=r_max {
            let yy = cy + oy;
            if yy < 0 || yy >= h_i {
                continue;
            }
            for ox in -r_half..=r_max {
                let xx = cx + ox;
                if xx < 0 || xx >= w_i {
                    continue;
                }
                let index = usize::try_from(yy).expect("non-negative y") * stride
                    + usize::try_from(xx).expect("non-negative x");
                if depth_test && inv_w <= depth[index] {
                    continue;
                }
                pixels[index] = blend_over(color, pixels[index]);
                written += 1;
            }
        }
    }
    written
}

/// Rasterise a depth-tested filled disc marker with optional 1 px outline ring.
#[expect(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    reason = "screen coordinates are clamped to [0, dim-1] before integer pixel writes"
)]
pub(super) fn rasterize_point(
    pt: ScreenPoint,
    fill: Rgba8,
    outline: Option<Rgba8>,
    radius_px: u32,
    depth_test: bool,
    width: u32,
    height: u32,
    pixels: &mut [u32],
    depth: &[Real],
) -> usize {
    if width == 0 || height == 0 {
        return 0;
    }
    let inv_w = pt.inv_w * 1.003;
    if !inv_w.is_finite() || inv_w <= 0.0 {
        return 0;
    }
    let cx = pt.x.round() as i64;
    let cy = pt.y.round() as i64;
    let r = i64::from(radius_px.max(1));
    let r_out = if outline.is_some() { r + 1 } else { r };
    let r2 = r * r;
    let r_out2 = r_out * r_out;
    let w_i = i64::from(width);
    let h_i = i64::from(height);
    let stride = usize::try_from(width).expect("width fits in usize");
    let mut written = 0usize;

    for oy in -r_out..=r_out {
        let yy = cy + oy;
        if yy < 0 || yy >= h_i {
            continue;
        }
        for ox in -r_out..=r_out {
            let xx = cx + ox;
            if xx < 0 || xx >= w_i {
                continue;
            }
            let d2 = ox * ox + oy * oy;
            if d2 > r_out2 {
                continue;
            }
            let index = usize::try_from(yy).expect("non-negative y") * stride
                + usize::try_from(xx).expect("non-negative x");
            if depth_test && inv_w <= depth[index] {
                continue;
            }
            let col = if d2 <= r2 {
                fill
            } else if let Some(oc) = outline {
                oc
            } else {
                continue;
            };
            pixels[index] = blend_over(col, pixels[index]);
            written += 1;
        }
    }
    written
}

/// A screen-space vertex: pixel position, the depth key, and the values it
/// carries for interpolation.
#[derive(Debug, Clone, Copy)]
pub(super) struct ScreenVertex<const N: usize> {
    pub(super) x: Real,
    pub(super) y: Real,
    pub(super) inv_w: Real,
    pub(super) varyings: [Real; N],
}

/// Interpolate the varyings of `v` with perspective-correct `weights`.
#[inline]
pub(super) fn interpolate<const N: usize>(
    v: &[ScreenVertex<N>; 3],
    weights: [Real; 3],
) -> [Real; N] {
    let mut out = [0.0; N];
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = weights[0] * v[0].varyings[k]
            + weights[1] * v[1].varyings[k]
            + weights[2] * v[2].varyings[k];
    }
    out
}

/// Perspective-divide and map three clip-space vertices to the viewport.
///
/// Returns `None` if any vertex has a non-positive or non-finite `w`, which
/// cannot happen after near-plane clipping but would otherwise divide by zero.
pub(super) fn screen_triangle<const N: usize>(
    clip: [ClipVertex<N>; 3],
    width: u32,
    height: u32,
) -> Option<[ScreenVertex<N>; 3]> {
    let mut out = [ScreenVertex {
        x: 0.0,
        y: 0.0,
        inv_w: 0.0,
        varyings: [0.0; N],
    }; 3];
    for (slot, vertex) in out.iter_mut().zip(clip.iter()) {
        let v = &vertex.position;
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
        slot.x = (ndc_x + 1.0) * 0.5 * Real::from(width);
        // Screen y grows downward, so the normalised y axis is flipped here and
        // nowhere else.
        slot.y = (1.0 - ndc_y) * 0.5 * Real::from(height);
        slot.inv_w = inv_w;
        slot.varyings = vertex.varyings;
    }
    Some(out)
}

/// Twice the signed area of the triangle `(a, b, p)`, in screen coordinates.
#[inline]
fn edge<const N: usize>(a: &ScreenVertex<N>, b: &ScreenVertex<N>, px: Real, py: Real) -> Real {
    (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "screen-space bounds are clamped to the finite viewport before flooring to integer pixel coordinates"
)]
fn floor_pixel_coord(value: Real) -> i64 {
    value.floor() as i64
}

/// Fill a triangle, testing and updating the depth buffer.
///
/// `shade` is called once per fragment that passes the depth test, with the
/// triangle (in the rasteriser's winding) and that fragment's
/// perspective-correct barycentric weights; it returns the stored pixel. A
/// flat-shaded draw passes a closure that ignores both and returns a
/// precomputed pixel, which monomorphises to the plain fill.
///
/// Returns the number of pixels that passed the depth test. A half-space test
/// with a consistent winding gives every pixel exactly one owning triangle per
/// surface, so adjacent triangles neither seam nor double-shade; a pixel whose
/// centre lies exactly on a shared edge can still be counted twice, which is
/// what [`RenderStats::fragments_passed`](super::stats::RenderStats::fragments_passed)
/// documents.
#[expect(
    clippy::similar_names,
    reason = "standard min/max screen-coordinate naming in raster bounds"
)]
// Kept out of line: the pixel loop is the hot path, and inlining it into the
// per-face shading dispatch costs it registers for no saving per call.
#[inline(never)]
pub(super) fn rasterize<T, F, const N: usize>(
    mut v: [ScreenVertex<N>; 3],
    width: u32,
    height: u32,
    target: &mut T,
    depth: &mut [Real],
    mut shade: F,
) -> usize
where
    T: ColorTarget + ?Sized,
    F: FnMut(&[ScreenVertex<N>; 3], [Real; 3]) -> T::Pixel,
{
    let mut area = edge(&v[0], &v[1], v[2].x, v[2].y);
    if area == 0.0 || !area.is_finite() {
        return 0;
    }
    if area < 0.0 {
        v.swap(1, 2);
        area = -area;
    }

    let max_x = Real::from(width) - 1.0;
    let max_y = Real::from(height) - 1.0;
    let min_px = v
        .iter()
        .map(|s| s.x)
        .fold(Real::INFINITY, Real::min)
        .max(0.0);
    let max_px = v
        .iter()
        .map(|s| s.x)
        .fold(Real::NEG_INFINITY, Real::max)
        .min(max_x);
    let min_py = v
        .iter()
        .map(|s| s.y)
        .fold(Real::INFINITY, Real::min)
        .max(0.0);
    let max_py = v
        .iter()
        .map(|s| s.y)
        .fold(Real::NEG_INFINITY, Real::max)
        .min(max_y);
    // Screen coordinates are finite by the time they reach here, because
    // `screen_triangle` rejects a non-finite normalised coordinate.
    if min_px > max_px || min_py > max_py {
        return 0;
    }

    let x0 = floor_pixel_coord(min_px);
    let x1 = floor_pixel_coord(max_px);
    let y0 = floor_pixel_coord(min_py);
    let y1 = floor_pixel_coord(max_py);
    let stride = usize::try_from(width).expect("raster width fits in usize");

    let mut written = 0;
    for y in y0..=y1 {
        let py = Real::from_integer(y) + 0.5;
        for x in x0..=x1 {
            let px = Real::from_integer(x) + 0.5;
            let w0 = edge(&v[1], &v[2], px, py);
            let w1 = edge(&v[2], &v[0], px, py);
            let w2 = edge(&v[0], &v[1], px, py);
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }
            // `1/w` is affine in screen space, so plain barycentric weights are
            // already perspective-correct for it.
            let inv_w = (w0 * v[0].inv_w + w1 * v[1].inv_w + w2 * v[2].inv_w) / area;
            if inv_w.is_nan() || inv_w <= 0.0 {
                continue;
            }
            let index = usize::try_from(y).expect("screen y is non-negative") * stride
                + usize::try_from(x).expect("screen x is non-negative");
            if inv_w <= depth[index] {
                continue;
            }
            depth[index] = inv_w;
            // Screen-space weights are w_i / area; dividing each `1/w_i`-scaled
            // weight by the interpolated `1/w` makes them perspective-correct.
            let correction = 1.0 / (inv_w * area);
            let weights = [
                w0 * v[0].inv_w * correction,
                w1 * v[1].inv_w * correction,
                w2 * v[2].inv_w * correction,
            ];
            target.put(index, shade(&v, weights));
            written += 1;
        }
    }
    written
}
