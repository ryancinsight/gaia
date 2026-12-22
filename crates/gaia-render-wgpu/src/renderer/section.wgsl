// Perspective interpolation must occur in the shared mesh projection.
struct Geometry { corner: array<vec4f,4> }
struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f
}
@group(0) @binding(0) var<uniform> quad: Geometry;
@group(0) @binding(1) var pixels: texture_2d<f32>;

@vertex fn section(@builtin(vertex_index) idx: u32) -> Vertex {
    let uv = vec2f(f32(idx & 1u),f32(idx >> 1u));
    return Vertex(quad.corner[idx],uv);
}
@fragment fn texel(in: Vertex) -> @location(0) vec4f {
    let size = textureDimensions(pixels);
    let uv = clamp(in.uv, vec2f(0.0), vec2f(1.0));
    let ij = min(vec2u(uv * vec2f(size)), size - vec2u(1u));
    return textureLoad(pixels,vec2i(ij),0);
}
