//! Chart-based UV atlas parameterization for [`IndexedMesh`].
//!
//! Partitions faces into normal-coherent planar charts via breadth-first region
//! growing, projects each chart isometrically onto an orthonormal tangent plane,
//! and packs all charts at a uniform world-to-texel density using deterministic
//! shelf packing with gutter relaxation.

use hashbrown::HashMap;
use leto::geometry::Vector3;
use std::collections::VecDeque;

use super::IndexedMesh;
use crate::domain::core::scalar::Scalar;

/// Configuration for chart-based UV atlas parameterization
/// ([`parameterize_mesh_uv`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvAtlasConfig {
    /// Square texture atlas resolution in pixels (e.g. `1024`, `2048`, `4096`).
    pub atlas_size: u32,
    /// Padding gutter around each UV chart in texels to prevent mipmap bleeding.
    pub gutter_px: u32,
    /// Maximum angle (degrees) between face normals within a single planar chart.
    pub max_chart_angle_deg: f64,
}

impl Default for UvAtlasConfig {
    fn default() -> Self {
        Self {
            atlas_size: 1024,
            gutter_px: 4,
            max_chart_angle_deg: 45.0,
        }
    }
}

/// Packed UV atlas parameterization for an [`IndexedMesh`].
#[derive(Clone, Debug)]
pub struct UvAtlasLayout {
    /// Unique UV coordinates `[u, v]` in `[0.0, 1.0]^2` (OBJ convention:
    /// `v = 0` bottom, `v = 1` top).
    pub uvs: Vec<[f32; 2]>,
    /// Per-face corner UV indices `[vt0, vt1, vt2]` matching `mesh.faces` order.
    pub face_uvs: Vec<[usize; 3]>,
    /// Texture atlas width in pixels.
    pub atlas_width: u32,
    /// Texture atlas height in pixels.
    pub atlas_height: u32,
    /// Number of planar UV charts packed into the atlas.
    pub chart_count: usize,
    /// Fraction of atlas texels covered by packed chart bounding boxes.
    pub packing_efficiency: f64,
    /// Uniform world-to-texel scale factor shared across all charts.
    pub texels_per_unit: f64,
}

struct Chart2D {
    faces: Vec<usize>,
    vert_uv: HashMap<usize, [f64; 2]>,
    u_min: f64,
    v_min: f64,
    width: f64,
    height: f64,
}

fn orthonormal_tangent_basis(normal: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let n = if normal.norm_squared() > 1e-12 {
        normal.normalize()
    } else {
        Vector3::new(0.0, 0.0, 1.0)
    };
    let helper = if n.z.abs() < 0.9 {
        Vector3::new(0.0, 0.0, 1.0)
    } else {
        Vector3::new(1.0, 0.0, 0.0)
    };
    let u = helper.cross(n).normalize();
    let v = n.cross(u).normalize();
    (u, v)
}

fn build_charts(verts: &[Vector3<f64>], faces: &[[usize; 3]], cos_thresh: f64) -> Vec<Chart2D> {
    let n_faces = faces.len();
    let mut face_normals = Vec::with_capacity(n_faces);
    let mut face_areas = Vec::with_capacity(n_faces);
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(n_faces * 2);

    for (fi, &[a, b, c]) in faces.iter().enumerate() {
        let cross = (verts[b] - verts[a]).cross(verts[c] - verts[a]);
        let area = 0.5 * cross.norm();
        let n = if area > 1e-12 {
            cross * (0.5 / area)
        } else {
            Vector3::new(0.0, 0.0, 1.0)
        };
        face_normals.push(n);
        face_areas.push(area.max(1e-12));
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_faces.entry(key).or_default().push(fi);
        }
    }

    let mut visited = vec![false; n_faces];
    let mut charts: Vec<Chart2D> = Vec::new();
    let mut queue = VecDeque::new();
    for seed in 0..n_faces {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        queue.push_back(seed);
        let seed_n = face_normals[seed];
        let mut mean_n = seed_n * face_areas[seed];
        let mut chart_faces = Vec::new();
        while let Some(fi) = queue.pop_front() {
            chart_faces.push(fi);
            let cur_dir = if mean_n.norm_squared() > 1e-12 {
                mean_n.normalize()
            } else {
                seed_n
            };
            let [a, b, c] = faces[fi];
            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(nbs) = edge_faces.get(&key) {
                    for &nf in nbs {
                        if !visited[nf] {
                            let nn = face_normals[nf];
                            if nn.dot(seed_n) >= cos_thresh && nn.dot(cur_dir) >= cos_thresh {
                                visited[nf] = true;
                                mean_n += nn * face_areas[nf];
                                queue.push_back(nf);
                            }
                        }
                    }
                }
            }
        }
        charts.push(project_chart(verts, faces, chart_faces, mean_n));
    }
    charts
}

fn project_chart(
    verts: &[Vector3<f64>],
    faces: &[[usize; 3]],
    chart_faces: Vec<usize>,
    mean_n: Vector3<f64>,
) -> Chart2D {
    let (u_axis, v_axis) = orthonormal_tangent_basis(mean_n);
    let mut vert_uv = HashMap::<usize, [f64; 2]>::new();
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &fi in &chart_faces {
        for &vi in &faces[fi] {
            let uv = *vert_uv.entry(vi).or_insert_with(|| {
                let p = verts[vi];
                [p.dot(u_axis), p.dot(v_axis)]
            });
            u_min = u_min.min(uv[0]);
            u_max = u_max.max(uv[0]);
            v_min = v_min.min(uv[1]);
            v_max = v_max.max(uv[1]);
        }
    }
    Chart2D {
        faces: chart_faces,
        vert_uv,
        u_min,
        v_min,
        width: (u_max - u_min).max(1e-9),
        height: (v_max - v_min).max(1e-9),
    }
}

fn try_shelf_pack(
    charts: &[Chart2D],
    order: &[usize],
    scale: f64,
    atlas_size: f64,
    gutter: f64,
) -> Option<Vec<[f64; 2]>> {
    let mut placements = vec![[0.0_f64; 2]; charts.len()];
    let mut cur_x = gutter;
    let mut cur_y = gutter;
    let mut shelf_h = 0.0_f64;
    for &ci in order {
        let ch = &charts[ci];
        let pw = (ch.width * scale).max(1.0);
        let ph = (ch.height * scale).max(1.0);
        if pw + 2.0 * gutter > atlas_size || ph + 2.0 * gutter > atlas_size {
            return None;
        }
        if cur_x + pw + gutter > atlas_size {
            cur_x = gutter;
            cur_y += shelf_h + gutter;
            shelf_h = 0.0;
        }
        if cur_y + ph + gutter > atlas_size {
            return None;
        }
        placements[ci] = [cur_x, cur_y];
        cur_x += pw + gutter;
        shelf_h = shelf_h.max(ph);
    }
    Some(placements)
}

fn pack_charts(charts: &[Chart2D], atlas_f: f64, gutter: f64) -> (Vec<[f64; 2]>, f64) {
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        charts[b]
            .height
            .total_cmp(&charts[a].height)
            .then_with(|| charts[b].width.total_cmp(&charts[a].width))
            .then_with(|| a.cmp(&b))
    });
    let total_bbox_area: f64 = charts.iter().map(|c| c.width * c.height).sum();
    let max_dim = charts
        .iter()
        .map(|c| c.width.max(c.height))
        .fold(1e-9_f64, f64::max);

    let mut best_placements = None;
    let mut best_scale = 0.0_f64;
    let candidate_gutters = [gutter, (gutter * 0.5).floor(), 1.0, 0.0];
    for &eff_gutter in &candidate_gutters {
        if eff_gutter > gutter {
            continue;
        }
        let max_feasible_hi = ((atlas_f - 2.0 * eff_gutter).max(1.0)) / max_dim;
        let mut hi = max_feasible_hi.min((atlas_f * atlas_f / total_bbox_area.max(1e-9)).sqrt());
        let mut lo = 0.0_f64;
        while hi > 1e-12 {
            if let Some(p) = try_shelf_pack(charts, &order, hi, atlas_f, eff_gutter) {
                lo = hi;
                best_scale = hi;
                best_placements = Some(p);
                let next_hi = hi * 1.5;
                if next_hi > max_feasible_hi {
                    hi = max_feasible_hi;
                    break;
                }
                hi = next_hi;
            } else {
                break;
            }
        }
        for _ in 0..22 {
            let mid = 0.5 * (lo + hi);
            if let Some(p) = try_shelf_pack(charts, &order, mid, atlas_f, eff_gutter) {
                lo = mid;
                best_scale = mid;
                best_placements = Some(p);
            } else {
                hi = mid;
            }
        }
        if best_placements.is_some() {
            break;
        }
    }

    let placements = best_placements.unwrap_or_else(|| {
        let cols_f = <f64 as eunomia::FloatElement>::from_count(charts.len())
            .sqrt()
            .ceil()
            .max(1.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "cols_f = ceil(sqrt(charts.len())) >= 1 and fits in usize"
        )]
        let cols = cols_f as usize;
        let cell = atlas_f / cols_f;
        let eff_gutter = gutter.min(cell * 0.25);
        best_scale = ((cell - eff_gutter).max(cell * 0.5)) / max_dim;
        (0..charts.len())
            .map(|i| {
                [
                    <f64 as eunomia::FloatElement>::from_count(i % cols) * cell,
                    <f64 as eunomia::FloatElement>::from_count(i / cols) * cell,
                ]
            })
            .collect()
    });
    (placements, best_scale)
}

/// Partition an [`IndexedMesh<T>`] into normal-coherent planar charts, project
/// each chart isometrically onto its tangent plane, and pack all charts at a
/// uniform world-to-texel density into a `[0, 1]^2` UV atlas.
#[must_use]
pub fn parameterize_mesh_uv<T: Scalar>(mesh: &IndexedMesh<T>, cfg: UvAtlasConfig) -> UvAtlasLayout {
    let atlas_size = cfg.atlas_size.max(32);
    let gutter = f64::from(cfg.gutter_px.min(atlas_size / 8));
    if mesh.vertices.is_empty() || mesh.faces.is_empty() {
        return UvAtlasLayout {
            uvs: Vec::new(),
            face_uvs: Vec::new(),
            atlas_width: atlas_size,
            atlas_height: atlas_size,
            chart_count: 0,
            packing_efficiency: 0.0,
            texels_per_unit: 0.0,
        };
    }

    let verts: Vec<Vector3<f64>> = mesh
        .vertices
        .iter()
        .map(|(_, v)| {
            Vector3::new(
                v.position.x.to_f64(),
                v.position.y.to_f64(),
                v.position.z.to_f64(),
            )
        })
        .collect();
    let faces: Vec<[usize; 3]> = mesh
        .faces
        .iter()
        .map(|f| {
            [
                f.vertices[0].as_usize(),
                f.vertices[1].as_usize(),
                f.vertices[2].as_usize(),
            ]
        })
        .collect();

    let cos_thresh = cfg.max_chart_angle_deg.clamp(5.0, 85.0).to_radians().cos();
    let charts = build_charts(&verts, &faces, cos_thresh);
    let atlas_f = f64::from(atlas_size);
    let (placements, best_scale) = pack_charts(&charts, atlas_f, gutter);

    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut face_uvs = vec![[0usize; 3]; faces.len()];
    let inv_atlas = 1.0 / atlas_f;
    let mut covered_area_px = 0.0_f64;

    for (ci, ch) in charts.iter().enumerate() {
        let [ox, oy] = placements[ci];
        covered_area_px += (ch.width * best_scale) * (ch.height * best_scale);
        let mut local_map = HashMap::<usize, usize>::with_capacity(ch.vert_uv.len());
        let mut keys: Vec<usize> = ch.vert_uv.keys().copied().collect();
        keys.sort_unstable();
        for vi in keys {
            let [u_loc, v_loc] = ch.vert_uv[&vi];
            let px = (ox + (u_loc - ch.u_min) * best_scale).clamp(0.0, atlas_f - 1e-3);
            let py = (oy + (v_loc - ch.v_min) * best_scale).clamp(0.0, atlas_f - 1e-3);
            let u = <f32 as Scalar>::from_f64(px * inv_atlas);
            let v = <f32 as Scalar>::from_f64(1.0 - py * inv_atlas);
            let uv_idx = uvs.len();
            uvs.push([u, v]);
            local_map.insert(vi, uv_idx);
        }
        for &fi in &ch.faces {
            let [a, b, c] = faces[fi];
            face_uvs[fi] = [local_map[&a], local_map[&b], local_map[&c]];
        }
    }

    UvAtlasLayout {
        uvs,
        face_uvs,
        atlas_width: atlas_size,
        atlas_height: atlas_size,
        chart_count: charts.len(),
        packing_efficiency: (covered_area_px / (atlas_f * atlas_f)).clamp(0.0, 1.0),
        texels_per_unit: best_scale,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::geometry::primitives::{Cube, PrimitiveMesh};

    #[test]
    fn cube_parameterizes_deterministically_into_unit_square() {
        let cube = Cube::centred(10.0).build().unwrap();
        let cfg = UvAtlasConfig {
            atlas_size: 256,
            gutter_px: 4,
            max_chart_angle_deg: 45.0,
        };
        let a = parameterize_mesh_uv(&cube, cfg);
        let b = parameterize_mesh_uv(&cube, cfg);
        assert_eq!(a.chart_count, 6);
        assert_eq!(a.face_uvs.len(), cube.face_count());
        assert_eq!(a.uvs, b.uvs);
        assert_eq!(a.face_uvs, b.face_uvs);
        assert!(a.packing_efficiency > 0.0 && a.packing_efficiency <= 1.0);
        for &[u, v] in &a.uvs {
            assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn empty_mesh_returns_empty_layout() {
        let empty = IndexedMesh::<f64>::new();
        let layout = parameterize_mesh_uv(&empty, UvAtlasConfig::default());
        assert_eq!(layout.chart_count, 0);
        assert!(layout.uvs.is_empty());
        assert!(layout.face_uvs.is_empty());
    }
}
