//! Scanline fill of a screen-space triangle, testing a depth buffer.

use crate::domain::core::scalar::Real;
use eunomia::FloatElement;

use super::clip::ClipVertex;
use super::target::ColorTarget;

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
