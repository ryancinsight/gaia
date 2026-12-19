//! The colour the rasteriser writes: Iris's shared 8-bit display colour.
//!
//! [`Rgba8`] is [`iris::color::Rgba8`]: straight alpha, sRGB-encoded bytes,
//! packed for the host framebuffer by [`Rgba8::to_argb32`] (`0xAARRGGBB`), the
//! same word Métis's framebuffer stores, so a rendered frame copies across
//! with no swizzle. Iris owns the type and its byte laws (premultiplication,
//! the lighting `scaled` factor, compositing); Gaia keeps only its default
//! viewport colours.

pub use iris::color::Rgba8;

/// Dark grey, the default viewport background.
pub const DARK_GRAY: Rgba8 = Rgba8::rgb(32, 34, 38);
