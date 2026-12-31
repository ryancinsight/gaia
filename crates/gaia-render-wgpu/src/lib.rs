//! `wgpu` 30.0.0 GPU mesh and overlay renderer for Gaia.
//!
//! Accepts a caller-supplied `Arc<wgpu::Device>` and `Arc<wgpu::Queue>` (for example,
//! owned by Atlas Hephaestus) without acquiring any new GPU adapter or instance.
//! Rasterizes Gaia [`IndexedMesh`](gaia::domain::mesh::IndexedMesh) solids, translucent
//! shells, 3D line segments, and circular point markers using native WGSL shaders,
//! a shared depth and coverage stencil buffer, exact `OrbitCamera` framing parity with
//! [`pick_mesh`](gaia::application::render::pick_mesh), and padded RGBA-to-ARGB readback.
#![deny(missing_docs)]

mod math;
mod renderer;
mod retained;
mod shader;

pub use renderer::GpuRenderer;
