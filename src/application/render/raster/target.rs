//! Where fragments go: the colour-target contract and its two pixel layouts.
//!
//! A frame is written straight into a buffer the host owns, so the renderer
//! never allocates a colour buffer and the handoff to a framebuffer or an image
//! is not a second copy. [`ColorTarget`] is the one seam: it encodes a shaded
//! [`Rgba8`] into the target's own pixel word once, and stores words by index.
//! The rasteriser is generic over it, so each layout is a monomorphised
//! store with no per-pixel dispatch.
//!
//! Two layouts ship with the crate:
//!
//! - `[u32]` — `0xAARRGGBB`, row-major, top-down: the `metis-platform`
//!   framebuffer word, as produced by [`Rgba8::packed`].
//! - [`RgbaBytes`] — four bytes per pixel in `R, G, B, A` order, the layout of
//!   an RGBA8 image buffer (`ritk-snap`'s `RgbaImage`, a PNG encoder, a GPU
//!   texture upload).
//!
//! ## Alpha
//!
//! Fragments are *written*, not blended: the nearest fragment replaces what
//! is in the target, whatever its alpha. Alpha is carried so that the finished
//! layer can be composited over something else downstream, and
//! [`AlphaMode`] says which convention that compositor expects. For an opaque
//! surface over an opaque or fully transparent background the two
//! conventions produce identical bytes.

use super::color::Rgba8;

/// How alpha is stored in the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaMode {
    /// Colour channels are stored as shaded; alpha is independent of them.
    #[default]
    Straight,
    /// Colour channels are multiplied by alpha (rounded to nearest) before
    /// they are stored, the convention of `over` compositing and of most GPU
    /// blend pipelines.
    Premultiplied,
}

impl AlphaMode {
    /// Apply this convention to a straight-alpha colour.
    #[must_use]
    #[inline]
    pub fn apply(self, color: Rgba8) -> Rgba8 {
        match self {
            Self::Straight => color,
            Self::Premultiplied => premultiply(color),
        }
    }
}

/// Multiply the colour channels by alpha, rounding to nearest.
#[must_use]
#[inline]
pub fn premultiply(color: Rgba8) -> Rgba8 {
    let alpha = u16::from(color.a);
    // (c * a + 127) / 255 is round-to-nearest of c * a / 255 for 8-bit
    // operands and never exceeds 255, so the conversion cannot fail.
    let scale = |channel: u8| -> u8 {
        u8::try_from((u16::from(channel) * alpha + 127) / 255).unwrap_or(u8::MAX)
    };
    Rgba8::new(scale(color.r), scale(color.g), scale(color.b), color.a)
}

/// A pixel buffer the renderer can write a frame into.
///
/// The renderer only ever touches the first `width * height` pixels, and only
/// after checking [`Self::pixel_capacity`] against that count, so an
/// implementation may index without further checks beyond the slice's own.
pub trait ColorTarget {
    /// One stored pixel.
    type Pixel: Copy;

    /// How many pixels the buffer holds.
    fn pixel_capacity(&self) -> usize;

    /// Encode a straight-alpha colour into a stored pixel under `alpha`.
    ///
    /// Called once per flat-shaded face and once per fragment for
    /// interpolated shading, never per pixel of a fill. A draw passes the
    /// same `alpha` for every call, as a constant of the face loop it was
    /// compiled into, so an `#[inline]` implementation that matches on it has
    /// the match folded away.
    fn encode(color: Rgba8, alpha: AlphaMode) -> Self::Pixel;

    /// Set the first `count` pixels to `pixel`.
    fn fill(&mut self, count: usize, pixel: Self::Pixel);

    /// Store `pixel` at `index`.
    fn put(&mut self, index: usize, pixel: Self::Pixel);
}

impl ColorTarget for [u32] {
    type Pixel = u32;

    fn pixel_capacity(&self) -> usize {
        self.len()
    }

    #[inline]
    fn encode(color: Rgba8, alpha: AlphaMode) -> u32 {
        alpha.apply(color).packed()
    }

    fn fill(&mut self, count: usize, pixel: u32) {
        self[..count].fill(pixel);
    }

    #[inline]
    fn put(&mut self, index: usize, pixel: u32) {
        self[index] = pixel;
    }
}

/// An RGBA8 byte buffer: four bytes per pixel, `R, G, B, A`, row-major,
/// top-down.
///
/// Wraps the caller's bytes without copying them. A trailing partial pixel
/// (a length that is not a multiple of four) is ignored.
#[derive(Debug)]
pub struct RgbaBytes<'a> {
    pixels: &'a mut [[u8; 4]],
}

impl<'a> RgbaBytes<'a> {
    /// View `bytes` as RGBA8 pixels.
    #[must_use]
    pub fn new(bytes: &'a mut [u8]) -> Self {
        Self {
            pixels: bytes.as_chunks_mut::<4>().0,
        }
    }

    /// The pixels, one `[r, g, b, a]` array each.
    #[must_use]
    pub fn pixels(&self) -> &[[u8; 4]] {
        self.pixels
    }
}

impl ColorTarget for RgbaBytes<'_> {
    type Pixel = [u8; 4];

    fn pixel_capacity(&self) -> usize {
        self.pixels.len()
    }

    #[inline]
    fn encode(color: Rgba8, alpha: AlphaMode) -> [u8; 4] {
        let c = alpha.apply(color);
        [c.r, c.g, c.b, c.a]
    }

    fn fill(&mut self, count: usize, pixel: [u8; 4]) {
        self.pixels[..count].fill(pixel);
    }

    #[inline]
    fn put(&mut self, index: usize, pixel: [u8; 4]) {
        self.pixels[index] = pixel;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premultiplication_rounds_to_nearest_and_keeps_extremes() {
        assert_eq!(
            premultiply(Rgba8::new(255, 128, 0, 255)),
            Rgba8::new(255, 128, 0, 255)
        );
        assert_eq!(
            premultiply(Rgba8::new(255, 128, 1, 0)),
            Rgba8::new(0, 0, 0, 0)
        );
        // 200 * 128 / 255 = 100.39 -> 100; 255 * 128 / 255 = 128.
        assert_eq!(
            premultiply(Rgba8::new(200, 255, 3, 128)),
            Rgba8::new(100, 128, 2, 128)
        );
    }

    #[test]
    fn both_layouts_store_the_same_colour() {
        let c = Rgba8::new(10, 20, 30, 128);
        assert_eq!(<[u32]>::encode(c, AlphaMode::Straight), 0x800A_141E);
        assert_eq!(RgbaBytes::encode(c, AlphaMode::Straight), [10, 20, 30, 128]);
        assert_eq!(
            RgbaBytes::encode(c, AlphaMode::Premultiplied),
            [5, 10, 15, 128]
        );

        let mut bytes = [0_u8; 4 * 3 + 2];
        let mut target = RgbaBytes::new(&mut bytes);
        assert_eq!(target.pixel_capacity(), 3, "a partial pixel is ignored");
        target.fill(3, [1, 2, 3, 4]);
        target.put(1, [9, 8, 7, 6]);
        assert_eq!(&bytes[..12], &[1, 2, 3, 4, 9, 8, 7, 6, 1, 2, 3, 4]);
    }
}
