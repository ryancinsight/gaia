//! Native WGSL shaders shared by mesh, line, and point-marker pipelines.

/// Combined WGSL shader source for mesh shading and screen-space overlays.
pub const SHADER_WGSL: &str = r"
struct Uniforms {
    // Column-major view-projection matrix mapping world coordinates into WebGPU clip space (z in [0, w]).
    view_proj: mat4x4<f32>,
    // xyz = unit key light direction, w = ambient fraction.
    light_dir: vec4<f32>,
    // xyz = unit fill light direction, w = diffuse fraction.
    fill_dir: vec4<f32>,
    // xyz = unit view direction (towards eye), w = shader mode (0 flat, 1 smooth, 2 line, 3 point).
    view_dir: vec4<f32>,
    // Base RGBA color in [0, 1].
    base_color: vec4<f32>,
    // Optional outline RGBA color for point markers (a <= 0 disables outline).
    outline_color: vec4<f32>,
    // x = squared inner radius ratio for circular point marker outline ring.
    extra: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VertexIn {
    // Mesh: world position. Overlay: pre-projected WebGPU clip (x, y, z).
    @location(0) attr0: vec3<f32>,
    // Mesh: world normal. Overlay: (clip_w, local_u, local_v).
    @location(1) attr1: vec3<f32>,
    // Mesh: per-vertex RGB multiplier in [0, 1] (white [1, 1, 1] for single-color). Overlay: unused.
    @location(2) attr2: vec3<f32>,
}

struct MeshVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
}

@vertex
fn vs_mesh(in: VertexIn) -> MeshVsOut {
    var out: MeshVsOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.attr0, 1.0);
    out.normal = in.attr1;
    out.color = in.attr2;
    return out;
}

@fragment
fn fs_mesh(in: MeshVsOut) -> @location(0) vec4<f32> {
    let n_len = length(in.normal);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), in.normal / n_len, n_len > 1e-6);
    let ambient = u.light_dir.w;
    let diffuse = u.fill_dir.w;
    let view_dir = u.view_dir.xyz;
    let mode = u.view_dir.w;
    let albedo = u.base_color.rgb * in.color;

    if (mode < 0.5) {
        // Matches Gaia CPU Material::shade: two-sided headlight Lambert term.
        let lambert = clamp(abs(dot(n, view_dir)), 0.0, 1.0);
        let intensity = clamp(ambient + diffuse * lambert, 0.0, 1.0);
        return vec4<f32>(albedo * intensity, u.base_color.a);
    }

    // Matches Gaia CPU Material::shade_smooth: two-sided key + fill + Blinn-Phong highlight.
    let key = clamp(abs(dot(n, u.light_dir.xyz)), 0.0, 1.0);
    let fill = clamp(abs(dot(n, u.fill_dir.xyz)), 0.0, 1.0);
    let diff = clamp(ambient + diffuse * (0.78 * key + 0.22 * fill), 0.0, 1.0);

    let half_sum = u.light_dir.xyz + view_dir;
    let half_len = length(half_sum);
    var spec = 0.0;
    if (half_len > 1e-6) {
        let half_vec = half_sum / half_len;
        let ndh = clamp(abs(dot(n, half_vec)), 0.0, 1.0);
        if (ndh > 0.0) {
            spec = 0.20 * pow(ndh, 24.0);
        }
    }

    let lit_rgb = clamp(albedo * diff + vec3<f32>(spec), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(lit_rgb, u.base_color.a);
}

struct OverlayVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
}

@vertex
fn vs_overlay(in: VertexIn) -> OverlayVsOut {
    var out: OverlayVsOut;
    out.clip_pos = vec4<f32>(in.attr0.x, in.attr0.y, in.attr0.z, in.attr1.x);
    out.local_uv = vec2<f32>(in.attr1.y, in.attr1.z);
    return out;
}

@fragment
fn fs_overlay(in: OverlayVsOut) -> @location(0) vec4<f32> {
    let mode = u.view_dir.w;
    if (mode < 2.5) {
        return u.base_color;
    }

    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) {
        discard;
    }
    if (u.outline_color.a > 0.0 && r2 > u.extra.x) {
        return u.outline_color;
    }
    return u.base_color;
}
";
