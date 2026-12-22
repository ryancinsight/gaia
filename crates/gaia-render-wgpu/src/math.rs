//! Pure projection, vertex packing, uniform layout, and readback unpacking helpers.

use gaia::application::render::transform::{lerp4, to_homogeneous, transform, Mat4, Vec4};
use gaia::application::render::{OrbitCamera, Rgba8, ShadingMode};
use gaia::domain::core::scalar::{Point3r, Real, Vector3r};
use gaia::domain::mesh::IndexedMesh;

/// Stride in bytes of one interleaved GPU vertex (`attr0: [f32; 3]`, `attr1: [f32; 3]`, `attr2: [f32; 3]`).
pub const VERTEX_STRIDE: usize = 36;

/// Size in bytes of the shader `Uniforms` struct (16-byte aligned).
pub const UNIFORM_BYTE_SIZE: usize = 160;

/// Maximum viewport pixel count accepted by [`crate::GpuRenderer::begin`].
pub const MAX_RENDER_PIXELS: u64 = 4096 * 4096;

/// Shader mode selector encoded in `Uniforms::view_dir.w`.
pub const MODE_MESH_FLAT: f32 = 0.0;
/// Shader mode selector encoded in `Uniforms::view_dir.w`.
pub const MODE_MESH_SMOOTH: f32 = 1.0;
/// Shader mode selector encoded in `Uniforms::view_dir.w`.
pub const MODE_LINE: f32 = 2.0;
/// Shader mode selector encoded in `Uniforms::view_dir.w`.
pub const MODE_POINT: f32 = 3.0;

/// Round `value` up to the next multiple of `alignment` (non-zero power or positive integer).
#[must_use]
pub fn align_up(value: u32, alignment: u32) -> u32 {
    if alignment <= 1 {
        return value;
    }
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value.saturating_add(alignment - rem)
    }
}

/// Compute the 256-byte-aligned row pitch for an `Rgba8Unorm` texture copy of `width` pixels.
///
/// # Errors
/// Returns an error string when `width * 4` overflows `u32` or cannot align within `u32`.
pub fn padded_bytes_per_row(width: u32) -> Result<u32, String> {
    let unpadded = width
        .checked_mul(4)
        .ok_or_else(|| "viewport width overflows row byte count".to_string())?;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let rem = unpadded % align;
    if rem == 0 {
        Ok(unpadded)
    } else {
        unpadded
            .checked_add(align - rem)
            .ok_or_else(|| "padded row byte count overflows u32".to_string())
    }
}

/// Convert Gaia's row-major OpenGL clip-space view-projection matrix (`z in [-w, w]`)
/// into a column-major WebGPU clip-space matrix (`z in [0, w]`).
///
/// Preserves exact `(x_ndc, y_ndc)` pixel centers matching `OrbitCamera::pixel_ray`
/// and `gaia::application::render::pick_mesh`.
#[must_use]
pub fn gl_to_wgpu_view_projection(vp_gl: &Mat4) -> [f32; 16] {
    let mut rows = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            rows[r][c] = vp_gl[(r, c)];
        }
    }
    // Remap z_ndc from [-1, 1] to [0, 1]: z_wgpu = 0.5 * (z_gl + w_gl).
    let mut wgpu_rows = rows;
    for c in 0..4 {
        wgpu_rows[2][c] = 0.5 * (rows[2][c] + rows[3][c]);
    }
    // Serialize column-major for WGSL mat4x4<f32>.
    let mut out = [0.0_f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "WGPU uniform matrices are f32; precision loss is expected on upload"
            )]
            {
                out[c * 4 + r] = wgpu_rows[r][c] as f32;
            }
        }
    }
    out
}

/// Compute `(view_dir, light_dir, fill_dir)` matching Gaia's CPU renderer lighting rig.
#[must_use]
pub fn camera_lighting(camera: &OrbitCamera) -> (Vector3r, Vector3r, Vector3r) {
    let view_dir = -camera.forward();
    let right = camera.right();
    let up = camera.up();
    let light_dir = (view_dir * 0.85 + right * 0.45 + up * 0.55).normalize();
    let fill_dir = (view_dir * 0.50 - right * 0.60 - up * 0.35).normalize();
    (view_dir, light_dir, fill_dir)
}

/// Serialize one shader `Uniforms` block into little-endian bytes.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    reason = "mirrors WGSL Uniforms layout directly in f32 little-endian bytes"
)]
pub fn pack_uniforms(
    view_proj_col_major: &[f32; 16],
    light_dir: Vector3r,
    fill_dir: Vector3r,
    view_dir: Vector3r,
    ambient: Real,
    diffuse: Real,
    mode: f32,
    base_color: Rgba8,
    outline_color: Option<Rgba8>,
    inner_radius_sq: f32,
) -> [u8; UNIFORM_BYTE_SIZE] {
    let mut buf = [0_u8; UNIFORM_BYTE_SIZE];
    let mut cursor = 0_usize;
    let mut push_f32 = |v: f32| {
        buf[cursor..cursor + 4].copy_from_slice(&v.to_le_bytes());
        cursor += 4;
    };
    for &m in view_proj_col_major {
        push_f32(m);
    }
    push_f32(light_dir.x as f32);
    push_f32(light_dir.y as f32);
    push_f32(light_dir.z as f32);
    push_f32(ambient as f32);

    push_f32(fill_dir.x as f32);
    push_f32(fill_dir.y as f32);
    push_f32(fill_dir.z as f32);
    push_f32(diffuse as f32);

    push_f32(view_dir.x as f32);
    push_f32(view_dir.y as f32);
    push_f32(view_dir.z as f32);
    push_f32(mode);

    for c in [base_color, outline_color.unwrap_or(Rgba8::rgba(0, 0, 0, 0))] {
        for channel in [c.r, c.g, c.b, c.a] {
            push_f32(f32::from(channel) / 255.0);
        }
    }

    push_f32(inner_radius_sq);
    push_f32(0.0);
    push_f32(0.0);
    push_f32(0.0);

    debug_assert_eq!(cursor, UNIFORM_BYTE_SIZE);
    buf
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "GPU vertex buffer uses f32 attributes"
)]
fn push_vertex(out: &mut Vec<u8>, a: [f64; 3], b: [f64; 3], c: [f32; 3]) {
    for v in [a[0], a[1], a[2], b[0], b[1], b[2]] {
        out.extend_from_slice(&(v as f32).to_le_bytes());
    }
    for ch in c {
        out.extend_from_slice(&ch.to_le_bytes());
    }
}

/// Append interleaved `(position, normal, color)` vertices for non-degenerate mesh triangles,
/// filling vertex color with white `[1.0, 1.0, 1.0]` for single-color rendering.
///
/// Returns the number of vertices appended.
pub fn append_mesh_vertices(
    mesh: &IndexedMesh<Real>,
    shading: ShadingMode,
    out: &mut Vec<u8>,
) -> u32 {
    append_colored_mesh_vertices(mesh, None, shading, out)
}

/// Append interleaved `(position, normal, color)` vertices for non-degenerate mesh triangles.
///
/// When `vertex_colors` is `Some` and matches `mesh.vertex_count()` (non-empty), each vertex's
/// RGB triplet is normalized into `[0.0, 1.0]` and packed into `attr2`; otherwise white
/// `[1.0, 1.0, 1.0]` is written so uniform `base_color` controls the final tint.
///
/// Returns the number of vertices appended.
pub fn append_colored_mesh_vertices(
    mesh: &IndexedMesh<Real>,
    vertex_colors: Option<&[[u8; 3]]>,
    shading: ShadingMode,
    out: &mut Vec<u8>,
) -> u32 {
    let active_colors = vertex_colors.filter(|c| !c.is_empty() && c.len() == mesh.vertex_count());
    let faces = mesh.faces.as_slice();
    out.reserve(faces.len().saturating_mul(3 * VERTEX_STRIDE));
    let mut vertices = 0_u32;

    for face in faces {
        let [ia, ib, ic] = face.vertices;
        let pa = *mesh.vertices.position(ia);
        let pb = *mesh.vertices.position(ib);
        let pc = *mesh.vertices.position(ic);

        let raw_normal = (pb - pa).cross(pc - pa);
        let normal_len = raw_normal.norm();
        if !normal_len.is_finite() || normal_len <= 0.0 {
            continue;
        }
        let face_normal = raw_normal / normal_len;

        let normals = match shading {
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

        let vc = |id: gaia::domain::core::index::VertexId| -> [f32; 3] {
            active_colors
                .and_then(|cs| usize::try_from(id.0).ok().and_then(|i| cs.get(i)))
                .map_or([1.0, 1.0, 1.0], |&[r, g, b]| {
                    [
                        f32::from(r) / 255.0,
                        f32::from(g) / 255.0,
                        f32::from(b) / 255.0,
                    ]
                })
        };
        let colors = [vc(ia), vc(ib), vc(ic)];

        for ((p, n), c) in [(pa, normals[0]), (pb, normals[1]), (pc, normals[2])]
            .into_iter()
            .zip(colors)
        {
            push_vertex(out, [p.x, p.y, p.z], [n.x, n.y, n.z], c);
        }
        vertices = vertices.saturating_add(3);
    }

    vertices
}

/// Clip a homogeneous segment against the near plane `w >= near`.
fn clip_segment_near(a: Vec4, b: Vec4, near: Real) -> Option<(Vec4, Vec4)> {
    let wa = a[3];
    let wb = b[3];
    if !wa.is_finite() || !wb.is_finite() {
        return None;
    }
    let a_in = wa >= near;
    let b_in = wb >= near;
    if a_in && b_in {
        return Some((a, b));
    }
    if !a_in && !b_in {
        return None;
    }
    let denom = wb - wa;
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    let t = (near - wa) / denom;
    let mid = lerp4(&a, &b, t);
    if a_in {
        Some((a, mid))
    } else {
        Some((mid, b))
    }
}

/// Convert an OpenGL clip vector `(x, y, z_gl, w)` to WebGPU clip Z `(x, y, z_wgpu, w)`.
fn clip_gl_to_wgpu(v: Vec4) -> Vec4 {
    Vec4::new([v[0], v[1], 0.5 * (v[2] + v[3]), v[3]])
}

/// Expand 3D line segments into screen-space quads with perspective-correct clip depth.
///
/// Returns the number of vertices appended (6 per visible segment).
pub fn append_line_vertices(
    segments: &[(Point3r, Point3r)],
    vp_gl: &Mat4,
    near: Real,
    width: u32,
    height: u32,
    thickness: u32,
    out: &mut Vec<u8>,
) -> u32 {
    if width == 0 || height == 0 || segments.is_empty() {
        return 0;
    }
    let w_f = Real::from(width);
    let h_f = Real::from(height);
    let half_px = 0.5 * Real::from(thickness.max(1));
    out.reserve(segments.len().saturating_mul(6 * VERTEX_STRIDE));
    let mut vertices = 0_u32;

    for (p0, p1) in segments {
        let c0 = transform(vp_gl, &to_homogeneous(p0));
        let c1 = transform(vp_gl, &to_homogeneous(p1));
        let Some((clip_start_gl, clip_end_gl)) = clip_segment_near(c0, c1, near) else {
            continue;
        };
        let ca = clip_gl_to_wgpu(clip_start_gl);
        let cb = clip_gl_to_wgpu(clip_end_gl);
        if ca[3] <= 0.0 || cb[3] <= 0.0 || !ca[3].is_finite() || !cb[3].is_finite() {
            continue;
        }

        let sx0 = (ca[0] / ca[3]) * 0.5 * w_f;
        let sy0 = (ca[1] / ca[3]) * 0.5 * h_f;
        let sx1 = (cb[0] / cb[3]) * 0.5 * w_f;
        let sy1 = (cb[1] / cb[3]) * 0.5 * h_f;
        let dx = sx1 - sx0;
        let dy = sy1 - sy0;
        let len = (dx * dx + dy * dy).sqrt();
        let (nx, ny) = if len.is_finite() && len > 1.0e-6 {
            (-dy / len, dx / len)
        } else {
            (1.0, 0.0)
        };
        let horiz_ndc = nx * half_px * (2.0 / w_f);
        let vert_ndc = ny * half_px * (2.0 / h_f);

        let a_pos = [
            ca[0] + horiz_ndc * ca[3],
            ca[1] + vert_ndc * ca[3],
            ca[2],
            ca[3],
        ];
        let a_neg = [
            ca[0] - horiz_ndc * ca[3],
            ca[1] - vert_ndc * ca[3],
            ca[2],
            ca[3],
        ];
        let b_pos = [
            cb[0] + horiz_ndc * cb[3],
            cb[1] + vert_ndc * cb[3],
            cb[2],
            cb[3],
        ];
        let b_neg = [
            cb[0] - horiz_ndc * cb[3],
            cb[1] - vert_ndc * cb[3],
            cb[2],
            cb[3],
        ];

        for v in [a_neg, a_pos, b_pos, a_neg, b_pos, b_neg] {
            push_vertex(out, [v[0], v[1], v[2]], [v[3], 0.0, 0.0], [1.0, 1.0, 1.0]);
        }
        vertices = vertices.saturating_add(6);
    }

    vertices
}

/// Expand 3D point markers into screen-space quads with local UV coordinates in `[-1, 1]^2`.
///
/// Returns `(vertex_count, inner_radius_sq)` where `inner_radius_sq` is the squared
/// normalized radius inside which the fill color is drawn (outside draws the outline).
#[expect(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    reason = "pure marker expansion mirrors radius and outline flags; uniform threshold is f32"
)]
pub fn append_point_vertices(
    points: &[Point3r],
    vp_gl: &Mat4,
    near: Real,
    width: u32,
    height: u32,
    radius_px: u32,
    has_outline: bool,
    out: &mut Vec<u8>,
) -> (u32, f32) {
    if width == 0 || height == 0 || points.is_empty() {
        return (0, 1.0);
    }
    let inner_r = radius_px.max(1);
    let outer_r = if has_outline {
        inner_r.saturating_add(1)
    } else {
        inner_r
    };
    let ratio = Real::from(inner_r) / Real::from(outer_r);
    let inner_radius_sq = (ratio * ratio) as f32;
    let horiz_radius_ndc = Real::from(outer_r) * (2.0 / Real::from(width));
    let vert_radius_ndc = Real::from(outer_r) * (2.0 / Real::from(height));

    out.reserve(points.len().saturating_mul(6 * VERTEX_STRIDE));
    let mut vertices = 0_u32;

    for p in points {
        let c_gl = transform(vp_gl, &to_homogeneous(p));
        if c_gl[3] < near || !c_gl[3].is_finite() {
            continue;
        }
        let c = clip_gl_to_wgpu(c_gl);
        let ox = horiz_radius_ndc * c[3];
        let oy = vert_radius_ndc * c[3];
        let corners = [
            ([c[0] - ox, c[1] - oy, c[2]], [c[3], -1.0, -1.0]),
            ([c[0] + ox, c[1] - oy, c[2]], [c[3], 1.0, -1.0]),
            ([c[0] + ox, c[1] + oy, c[2]], [c[3], 1.0, 1.0]),
            ([c[0] - ox, c[1] - oy, c[2]], [c[3], -1.0, -1.0]),
            ([c[0] + ox, c[1] + oy, c[2]], [c[3], 1.0, 1.0]),
            ([c[0] - ox, c[1] + oy, c[2]], [c[3], -1.0, 1.0]),
        ];
        for (a, b) in corners {
            push_vertex(out, a, b, [1.0, 1.0, 1.0]);
        }
        vertices = vertices.saturating_add(6);
    }

    (vertices, inner_radius_sq)
}

/// Unpack a 256-byte-row-padded `Rgba8Unorm` GPU readback buffer into Gaia's packed `0xAARRGGBB` slice.
///
/// # Errors
/// Returns an error string when `dst` or `src` is smaller than required for `width x height`.
pub fn unpack_padded_rgba_to_argb(
    src: &[u8],
    width: u32,
    height: u32,
    padded_bpr: u32,
    dst: &mut [u32],
) -> Result<(), String> {
    let w = width as usize;
    let h = height as usize;
    let bpr = padded_bpr as usize;
    let unpadded = w
        .checked_mul(4)
        .ok_or_else(|| "viewport width overflows row byte size".to_string())?;
    let needed_pixels = w
        .checked_mul(h)
        .ok_or_else(|| "viewport pixel count overflows usize".to_string())?;
    if dst.len() < needed_pixels {
        return Err(format!(
            "destination pixel slice too small: need {needed_pixels}, got {}",
            dst.len()
        ));
    }
    if bpr < unpadded {
        return Err(format!(
            "padded bytes per row ({bpr}) smaller than unpadded row ({unpadded})"
        ));
    }
    let needed_src = bpr
        .checked_mul(h)
        .ok_or_else(|| "readback byte size overflows usize".to_string())?;
    if src.len() < needed_src {
        return Err(format!(
            "GPU readback slice too small: need {needed_src}, got {}",
            src.len()
        ));
    }

    for row in 0..h {
        let src_row = &src[row * bpr..row * bpr + unpadded];
        let dst_row = &mut dst[row * w..(row + 1) * w];
        let (pixels_rgba, _) = src_row.as_chunks::<4>();
        for (px, rgba) in dst_row.iter_mut().zip(pixels_rgba) {
            *px = Rgba8::rgba(rgba[0], rgba[1], rgba[2], rgba[3]).to_argb32();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaia::application::render::transform::perspective;

    fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
        let mut arr = [0_u8; 4];
        arr.copy_from_slice(&bytes[offset..offset + 4]);
        f32::from_le_bytes(arr)
    }

    #[test]
    fn gl_to_wgpu_projection_maps_depth_to_unit_interval_and_preserves_xy() {
        let near = 2.0_f64;
        let far = 200.0_f64;
        let aspect = 4.0_f64 / 3.0_f64;
        let fov = std::f64::consts::FRAC_PI_4;
        let Some(p_gl) = perspective(fov, aspect, near, far) else {
            panic!("valid perspective matrix");
        };
        let m = gl_to_wgpu_view_projection(&p_gl);
        let mul = |x: f32, y: f32, z: f32| -> [f32; 4] {
            let mut out = [0.0_f32; 4];
            for r in 0..4 {
                out[r] = m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r];
            }
            out
        };

        let at_near = mul(0.25, -0.5, -2.0);
        let at_far = mul(0.25, -0.5, -200.0);
        assert!((at_near[2] / at_near[3]).abs() < 1.0e-5);
        assert!((at_far[2] / at_far[3] - 1.0).abs() < 1.0e-5);

        let gl_near = transform(&p_gl, &Vec4::new([0.25, -0.5, -2.0, 1.0]));
        assert!((f64::from(at_near[0] / at_near[3]) - (gl_near[0] / gl_near[3])).abs() < 1.0e-5);
        assert!((f64::from(at_near[1] / at_near[3]) - (gl_near[1] / gl_near[3])).abs() < 1.0e-5);
    }

    #[test]
    fn padded_bytes_per_row_aligns_to_256() {
        assert_eq!(padded_bytes_per_row(1), Ok(256));
        assert_eq!(padded_bytes_per_row(63), Ok(256));
        assert_eq!(padded_bytes_per_row(64), Ok(256));
        assert_eq!(padded_bytes_per_row(65), Ok(512));
        assert_eq!(padded_bytes_per_row(520), Ok(2304));
    }

    #[test]
    fn unpack_padded_rgba_strips_padding_and_packs_argb() {
        let mut src = vec![0xAA_u8; 256 * 2];
        // Row 0: (10, 20, 30, 255), (40, 50, 60, 128)
        src[0..8].copy_from_slice(&[10, 20, 30, 255, 40, 50, 60, 128]);
        // Row 1 starts at offset 256: (1, 2, 3, 4), (255, 0, 127, 255)
        src[256..264].copy_from_slice(&[1, 2, 3, 4, 255, 0, 127, 255]);
        let mut dst = vec![0_u32; 4];
        assert_eq!(
            unpack_padded_rgba_to_argb(&src, 2, 2, 256, &mut dst),
            Ok(())
        );
        assert_eq!(dst[0], Rgba8::rgba(10, 20, 30, 255).to_argb32());
        assert_eq!(dst[1], Rgba8::rgba(40, 50, 60, 128).to_argb32());
        assert_eq!(dst[2], Rgba8::rgba(1, 2, 3, 4).to_argb32());
        assert_eq!(dst[3], Rgba8::rgba(255, 0, 127, 255).to_argb32());

        let mut short_dst = [0_u32; 3];
        assert!(unpack_padded_rgba_to_argb(&src, 2, 2, 256, &mut short_dst).is_err());
    }

    #[test]
    fn append_mesh_vertices_skips_degenerate_faces() {
        let mut mesh = IndexedMesh::new();
        let a = mesh.add_vertex_unique(Point3r::new(0.0, 0.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        let b = mesh.add_vertex_unique(Point3r::new(1.0, 0.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        let c = mesh.add_vertex_unique(Point3r::new(0.0, 1.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        let d = mesh.add_vertex_unique(Point3r::new(0.5, 0.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        mesh.add_face(a, b, c);
        mesh.add_face(a, d, b); // collinear degenerate triangle

        let mut buf = Vec::new();
        let count = append_mesh_vertices(&mesh, ShadingMode::Smooth, &mut buf);
        assert_eq!(count, 3);
        assert_eq!(buf.len(), 3 * VERTEX_STRIDE);
        assert!((read_f32_le(&buf, 20) - 1.0).abs() < 1.0e-6);
        // Default vertex color multiplier is white [1.0, 1.0, 1.0].
        assert!((read_f32_le(&buf, 24) - 1.0).abs() < 1.0e-6);
        assert!((read_f32_le(&buf, 28) - 1.0).abs() < 1.0e-6);
        assert!((read_f32_le(&buf, 32) - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn append_colored_mesh_vertices_packs_normalized_rgb_and_falls_back_to_white() {
        let mut mesh = IndexedMesh::new();
        let a = mesh.add_vertex_unique(Point3r::new(0.0, 0.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        let b = mesh.add_vertex_unique(Point3r::new(1.0, 0.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        let c = mesh.add_vertex_unique(Point3r::new(0.0, 1.0, 0.0), Vector3r::new(0.0, 0.0, 1.0));
        mesh.add_face(a, b, c);

        let colors = [[255, 0, 128], [0, 255, 0], [51, 102, 255]];
        let mut buf = Vec::new();
        let count =
            append_colored_mesh_vertices(&mesh, Some(&colors), ShadingMode::Smooth, &mut buf);
        assert_eq!(count, 3);
        assert_eq!(buf.len(), 3 * VERTEX_STRIDE);
        // Vertex 0: (255, 0, 128)
        assert!((read_f32_le(&buf, 24) - 1.0).abs() < 1.0e-6);
        assert!(read_f32_le(&buf, 28).abs() < 1.0e-6);
        assert!((read_f32_le(&buf, 32) - (128.0 / 255.0)).abs() < 1.0e-5);
        // Vertex 1: (0, 255, 0)
        assert!(read_f32_le(&buf, VERTEX_STRIDE + 24).abs() < 1.0e-6);
        assert!((read_f32_le(&buf, VERTEX_STRIDE + 28) - 1.0).abs() < 1.0e-6);
        assert!(read_f32_le(&buf, VERTEX_STRIDE + 32).abs() < 1.0e-6);
        // Vertex 2: (51, 102, 255)
        assert!((read_f32_le(&buf, 2 * VERTEX_STRIDE + 24) - (51.0 / 255.0)).abs() < 1.0e-5);
        assert!((read_f32_le(&buf, 2 * VERTEX_STRIDE + 28) - (102.0 / 255.0)).abs() < 1.0e-5);
        assert!((read_f32_le(&buf, 2 * VERTEX_STRIDE + 32) - 1.0).abs() < 1.0e-6);

        // Mismatched color length falls back to white [1.0, 1.0, 1.0].
        let mut fallback = Vec::new();
        let bad = [[255, 0, 0]];
        let fb_count =
            append_colored_mesh_vertices(&mesh, Some(&bad), ShadingMode::Smooth, &mut fallback);
        assert_eq!(fb_count, 3);
        for v in 0..3 {
            let base = v * VERTEX_STRIDE + 24;
            assert!((read_f32_le(&fallback, base) - 1.0).abs() < 1.0e-6);
            assert!((read_f32_le(&fallback, base + 4) - 1.0).abs() < 1.0e-6);
            assert!((read_f32_le(&fallback, base + 8) - 1.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn append_line_vertices_clips_near_plane_and_expands_quad() {
        let mut cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 10.0);
        cam.set_clip_planes(5.0, 100.0);
        let Some(vp) = cam.view_projection(4.0 / 3.0) else {
            panic!("valid camera");
        };
        let segs = [
            // Default OrbitCamera eye is at (+10, 0, 0) looking along -X, so x=9 is w=1 < 5.
            (Point3r::new(9.0, 0.0, 0.0), Point3r::new(8.0, 0.0, 0.0)),
            // Crosses near plane from w=2 (x=8) to w=10 (x=0).
            (Point3r::new(8.0, -1.0, 0.0), Point3r::new(0.0, 1.0, 0.0)),
        ];
        let mut buf = Vec::new();
        let count = append_line_vertices(&segs, &vp, cam.near(), 400, 300, 3, &mut buf);
        assert_eq!(count, 6);
        assert_eq!(buf.len(), 6 * VERTEX_STRIDE);
        // Clipped endpoint clip_w must be >= near (5.0).
        let w0 = read_f32_le(&buf, 12);
        assert!(w0 >= 4.999);
    }

    #[test]
    fn append_point_vertices_filters_behind_near_and_sets_outline_ratio() {
        let mut cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 10.0);
        cam.set_clip_planes(5.0, 100.0);
        let Some(vp) = cam.view_projection(1.0) else {
            panic!("valid camera");
        };
        // Default OrbitCamera eye is at (+10, 0, 0) looking along -X, so x=9 is w=1 < 5.
        let pts = [Point3r::new(9.0, 0.0, 0.0), Point3r::new(0.0, 0.0, 0.0)];
        let mut buf = Vec::new();
        let (count, inner_r2) =
            append_point_vertices(&pts, &vp, cam.near(), 200, 200, 3, true, &mut buf);
        assert_eq!(count, 6);
        assert!((inner_r2 - (9.0_f32 / 16.0_f32)).abs() < 1.0e-5);
    }

    #[test]
    fn pack_uniforms_encodes_expected_size_and_mode() {
        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let packed = pack_uniforms(
            &identity,
            Vector3r::new(0.0, 1.0, 0.0),
            Vector3r::new(1.0, 0.0, 0.0),
            Vector3r::new(0.0, 0.0, 1.0),
            0.25,
            0.75,
            MODE_MESH_SMOOTH,
            Rgba8::rgba(255, 128, 0, 128),
            None,
            1.0,
        );
        assert_eq!(packed.len(), UNIFORM_BYTE_SIZE);
        // view_dir.w (offset 108) carries shader mode.
        assert!((read_f32_le(&packed, 108) - MODE_MESH_SMOOTH).abs() < 1.0e-6);
        // base_color.r (offset 112) carries 1.0.
        assert!((read_f32_le(&packed, 112) - 1.0).abs() < 1.0e-6);
        // outline_color.a (offset 140) carries 0.0 when None.
        assert!(read_f32_le(&packed, 140).abs() < 1.0e-6);
    }
}
