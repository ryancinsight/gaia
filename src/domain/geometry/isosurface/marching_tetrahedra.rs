//! Support-gated Marching Tetrahedra isosurface extraction into [`IndexedMesh`].
//!
//! Splits each cubic voxel cell into 6 Kuhn tetrahedra sharing the main diagonal
//! `(0, 6)`, welds vertices along canonical sorted `(K, K)` edges without a
//! distance tolerance, skips zero-area or duplicate-vertex triangles, and orients
//! every emitted face along the exact per-tetrahedron linear gradient of the
//! scalar field (falling back to a caller-supplied gradient when degenerate).

use hashbrown::HashMap;
use leto::geometry::Vector3;
use leto::FixedMatrix;
use std::hash::Hash;

use super::Interior;
use crate::domain::core::index::VertexId;
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::Scalar;
use crate::domain::mesh::{IndexedMesh, MeshBuilder};

type EdgeVertexEntry<T> = (VertexId, [T; 3]);

/// Incremental, edge-welded Marching Tetrahedra surface extractor producing an
/// outward-oriented [`IndexedMesh<T>`].
///
/// Generic over cell-corner key `K` (e.g. `usize` for dense voxel grids or
/// `[i32; 3]` for block-hashed sparse TSDF volumes) and scalar precision `T`.
pub struct MarchingTetrahedra<K: Copy + Ord + Hash, T: Scalar = f64> {
    builder: MeshBuilder<T>,
    edge_verts: HashMap<(K, K), EdgeVertexEntry<T>>,
    interior: Interior,
    iso_value: f32,
}

impl<K: Copy + Ord + Hash, T: Scalar> MarchingTetrahedra<K, T> {
    /// Create a new extractor for the zero isosurface with default millimetre
    /// length unit.
    #[must_use]
    pub fn new(interior: Interior) -> Self {
        Self::with_iso_value(interior, 0.0)
    }

    /// Create a new extractor for `iso_value` in `unit`.
    #[must_use]
    pub fn with_length_unit(interior: Interior, unit: LengthUnit) -> Self {
        Self {
            builder: MeshBuilder::new().with_length_unit(unit),
            edge_verts: HashMap::new(),
            interior,
            iso_value: 0.0,
        }
    }

    /// Create a new extractor for an explicit `iso_value` with default
    /// millimetre length unit.
    #[must_use]
    pub fn with_iso_value(interior: Interior, iso_value: f32) -> Self {
        Self {
            builder: MeshBuilder::new(),
            edge_verts: HashMap::new(),
            interior,
            iso_value,
        }
    }

    /// Number of unique edge-interpolated vertices emitted so far.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.edge_verts.len()
    }

    /// Extract isosurface triangles from one cubic cell with corners ordered
    /// `(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)`.
    ///
    /// Outward face normals point from the [`Interior`] side to the exterior
    /// side. For [`Interior::Below`] (SDF/TSDF convention), faces align with
    /// the positive gradient `∇f`; for [`Interior::Above`], faces align with
    /// `-∇f`.
    pub fn extract_cell(
        &mut self,
        keys: [K; 8],
        positions: [[T; 3]; 8],
        values: [f32; 8],
        fallback_grad: [T; 3],
    ) {
        const TETS: [[usize; 4]; 6] = [
            [0, 5, 1, 6],
            [0, 1, 2, 6],
            [0, 2, 3, 6],
            [0, 3, 7, 6],
            [0, 7, 4, 6],
            [0, 4, 5, 6],
        ];
        let sign = match self.interior {
            Interior::Below => 1.0_f64,
            Interior::Above => -1.0_f64,
        };
        let shifted = values.map(|v| v - self.iso_value);
        let fallback_f64 = [
            fallback_grad[0].to_f64() * sign,
            fallback_grad[1].to_f64() * sign,
            fallback_grad[2].to_f64() * sign,
        ];
        for tet in TETS {
            let grad = tet_linear_gradient(tet, &positions, &shifted, sign, fallback_f64);
            let mut inside = [0usize; 4];
            let mut outside = [0usize; 4];
            let (mut in_len, mut out_len) = (0usize, 0usize);
            for &c in &tet {
                let is_in = match self.interior {
                    Interior::Below => shifted[c] < 0.0,
                    Interior::Above => shifted[c] > 0.0,
                };
                if is_in {
                    inside[in_len] = c;
                    in_len += 1;
                } else {
                    outside[out_len] = c;
                    out_len += 1;
                }
            }
            self.emit_tet_case(
                &keys, &positions, &shifted, inside, in_len, outside, out_len, grad,
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch carrying pre-partitioned tetrahedron corner indices"
    )]
    fn emit_tet_case(
        &mut self,
        keys: &[K; 8],
        positions: &[[T; 3]; 8],
        shifted: &[f32; 8],
        inside: [usize; 4],
        in_len: usize,
        outside: [usize; 4],
        out_len: usize,
        grad: [f64; 3],
    ) {
        let mut ev = |i: usize, j: usize| {
            edge_vertex(
                &mut self.builder,
                &mut self.edge_verts,
                (keys[i], positions[i], shifted[i]),
                (keys[j], positions[j], shifted[j]),
            )
        };
        match (in_len, out_len) {
            (1, 3) => {
                let a = inside[0];
                let v0 = ev(a, outside[0]);
                let v1 = ev(a, outside[1]);
                let v2 = ev(a, outside[2]);
                emit_oriented_tri(&mut self.builder, v0, v1, v2, grad);
            }
            (3, 1) => {
                let a = outside[0];
                let v0 = ev(a, inside[0]);
                let v1 = ev(a, inside[1]);
                let v2 = ev(a, inside[2]);
                emit_oriented_tri(&mut self.builder, v0, v2, v1, grad);
            }
            (2, 2) => {
                let (i0, i1) = (inside[0], inside[1]);
                let (o0, o1) = (outside[0], outside[1]);
                let v00 = ev(i0, o0);
                let v01 = ev(i0, o1);
                let v10 = ev(i1, o0);
                let v11 = ev(i1, o1);
                emit_oriented_tri(&mut self.builder, v00, v01, v11, grad);
                emit_oriented_tri(&mut self.builder, v00, v11, v10, grad);
            }
            _ => {}
        }
    }

    /// Finalise edge adjacency and return the extracted [`IndexedMesh<T>`].
    #[must_use]
    pub fn finish(self) -> IndexedMesh<T> {
        self.builder.build()
    }
}

/// Extract a single cubic cell using Marching Tetrahedra with [`Interior::Below`]
/// orientation (zero isosurface, SDF/TSDF convention).
///
/// Convenience helper for callers managing their own [`MeshBuilder`] and edge
/// vertex cache.
pub fn extract_marching_tets_cell<K: Copy + Ord + Hash, T: Scalar>(
    builder: &mut MeshBuilder<T>,
    edge_verts: &mut HashMap<(K, K), (VertexId, [T; 3])>,
    keys: [K; 8],
    positions: [[T; 3]; 8],
    values: [f32; 8],
    fallback_grad: [T; 3],
) {
    const TETS: [[usize; 4]; 6] = [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ];
    let fallback_f64 = fallback_grad.map(eunomia::NumericElement::to_f64);
    for tet in TETS {
        let grad = tet_linear_gradient(tet, &positions, &values, 1.0, fallback_f64);
        let mut inside = [0usize; 4];
        let mut outside = [0usize; 4];
        let (mut in_len, mut out_len) = (0usize, 0usize);
        for &c in &tet {
            if values[c] < 0.0 {
                inside[in_len] = c;
                in_len += 1;
            } else {
                outside[out_len] = c;
                out_len += 1;
            }
        }
        let mut ev = |i: usize, j: usize| {
            edge_vertex(
                builder,
                edge_verts,
                (keys[i], positions[i], values[i]),
                (keys[j], positions[j], values[j]),
            )
        };
        match (in_len, out_len) {
            (1, 3) => {
                let a = inside[0];
                let v0 = ev(a, outside[0]);
                let v1 = ev(a, outside[1]);
                let v2 = ev(a, outside[2]);
                emit_oriented_tri(builder, v0, v1, v2, grad);
            }
            (3, 1) => {
                let a = outside[0];
                let v0 = ev(a, inside[0]);
                let v1 = ev(a, inside[1]);
                let v2 = ev(a, inside[2]);
                emit_oriented_tri(builder, v0, v2, v1, grad);
            }
            (2, 2) => {
                let (i0, i1) = (inside[0], inside[1]);
                let (o0, o1) = (outside[0], outside[1]);
                let v00 = ev(i0, o0);
                let v01 = ev(i0, o1);
                let v10 = ev(i1, o0);
                let v11 = ev(i1, o1);
                emit_oriented_tri(builder, v00, v01, v11, grad);
                emit_oriented_tri(builder, v00, v11, v10, grad);
            }
            _ => {}
        }
    }
}

fn edge_vertex<K: Copy + Ord + Hash, T: Scalar>(
    builder: &mut MeshBuilder<T>,
    edge_verts: &mut HashMap<(K, K), EdgeVertexEntry<T>>,
    a: (K, [T; 3], f32),
    b: (K, [T; 3], f32),
) -> EdgeVertexEntry<T> {
    let (ia, pa, va) = a;
    let (ib, pb, vb) = b;
    let key = if ia < ib { (ia, ib) } else { (ib, ia) };
    if let Some(&entry) = edge_verts.get(&key) {
        return entry;
    }
    let denom = vb - va;
    let t = if denom.abs() > 1e-8 {
        f64::from((-va / denom).clamp(0.0, 1.0))
    } else {
        0.5
    };
    let pos = [
        <T as Scalar>::from_f64(pa[0].to_f64() + t * (pb[0].to_f64() - pa[0].to_f64())),
        <T as Scalar>::from_f64(pa[1].to_f64() + t * (pb[1].to_f64() - pa[1].to_f64())),
        <T as Scalar>::from_f64(pa[2].to_f64() + t * (pb[2].to_f64() - pa[2].to_f64())),
    ];
    let vid = builder.vertex_array(pos);
    edge_verts.insert(key, (vid, pos));
    (vid, pos)
}

fn emit_oriented_tri<T: Scalar>(
    builder: &mut MeshBuilder<T>,
    a: EdgeVertexEntry<T>,
    b: EdgeVertexEntry<T>,
    c: EdgeVertexEntry<T>,
    grad: [f64; 3],
) {
    let a64 = a.1.map(eunomia::NumericElement::to_f64);
    let b64 = b.1.map(eunomia::NumericElement::to_f64);
    let c64 = c.1.map(eunomia::NumericElement::to_f64);
    let e1 = [b64[0] - a64[0], b64[1] - a64[1], b64[2] - a64[2]];
    let e2 = [c64[0] - a64[0], c64[1] - a64[1], c64[2] - a64[2]];
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let dot = n[0] * grad[0] + n[1] * grad[1] + n[2] * grad[2];
    let area2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if area2 < 1e-18 || a.0 == b.0 || b.0 == c.0 || a.0 == c.0 {
        return;
    }
    if dot >= 0.0 {
        builder.triangle(a.0, b.0, c.0);
    } else {
        builder.triangle(a.0, c.0, b.0);
    }
}

fn tet_linear_gradient<T: Scalar>(
    tet: [usize; 4],
    pts: &[[T; 3]; 8],
    vals: &[f32; 8],
    sign: f64,
    fallback_grad: [f64; 3],
) -> [f64; 3] {
    let p0 = pts[tet[0]].map(eunomia::NumericElement::to_f64);
    let p1 = pts[tet[1]].map(eunomia::NumericElement::to_f64);
    let p2 = pts[tet[2]].map(eunomia::NumericElement::to_f64);
    let p3 = pts[tet[3]].map(eunomia::NumericElement::to_f64);
    let v0 = f64::from(vals[tet[0]]);
    let m = FixedMatrix::<f64, 3, 3>::from_rows([
        [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
        [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
        [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]],
    ]);
    let rhs = Vector3::new(
        (f64::from(vals[tet[1]]) - v0) * sign,
        (f64::from(vals[tet[2]]) - v0) * sign,
        (f64::from(vals[tet[3]]) - v0) * sign,
    );
    m.try_inverse()
        .map(|inv| {
            let g = inv * rhs;
            [g.x, g.y, g.z]
        })
        .filter(|g| g[0] * g[0] + g[1] * g[1] + g[2] * g[2] > 1e-18)
        .unwrap_or(fallback_grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_sphere_mesh(interior: Interior, sign: f32) -> IndexedMesh<f64> {
        const CORNERS: [[i32; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ];
        let mut mt = MarchingTetrahedra::<[i32; 3], f64>::new(interior);
        let n = 10_i32;
        let step = 0.25_f64;
        let sdf = |c: [i32; 3]| -> f32 {
            let x = f64::from(c[0] - n / 2) * step;
            let y = f64::from(c[1] - n / 2) * step;
            let z = f64::from(c[2] - n / 2) * step;
            sign * ((x * x + y * y + z * z).sqrt() - 0.8) as f32
        };
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let keys = CORNERS.map(|d| [i + d[0], j + d[1], k + d[2]]);
                    let vals = keys.map(sdf);
                    if vals.iter().all(|&v| v < 0.0) || vals.iter().all(|&v| v >= 0.0) {
                        continue;
                    }
                    let pts = keys.map(|c| {
                        [
                            f64::from(c[0] - n / 2) * step,
                            f64::from(c[1] - n / 2) * step,
                            f64::from(c[2] - n / 2) * step,
                        ]
                    });
                    mt.extract_cell(keys, pts, vals, [0.0, 0.0, 1.0]);
                }
            }
        }
        mt.finish()
    }

    #[test]
    fn unit_sphere_is_watertight_and_outward_oriented_below() {
        let mut mesh = unit_sphere_mesh(Interior::Below, 1.0);
        assert!(mesh.face_count() > 50);
        assert!(mesh.is_watertight());
        for face in mesh.faces.iter() {
            let a = *mesh.vertices.position(face.vertices[0]);
            let b = *mesh.vertices.position(face.vertices[1]);
            let c = *mesh.vertices.position(face.vertices[2]);
            let n = (b - a).cross(c - a);
            let centroid = (*a.coords() + *b.coords() + *c.coords()) / 3.0;
            assert!(n.dot(centroid) > 0.0, "expected outward normal");
        }
    }

    #[test]
    fn unit_sphere_is_outward_oriented_above() {
        let mut mesh = unit_sphere_mesh(Interior::Above, -1.0);
        assert!(mesh.face_count() > 50);
        assert!(mesh.is_watertight());
        for face in mesh.faces.iter() {
            let a = *mesh.vertices.position(face.vertices[0]);
            let b = *mesh.vertices.position(face.vertices[1]);
            let c = *mesh.vertices.position(face.vertices[2]);
            let n = (b - a).cross(c - a);
            let centroid = (*a.coords() + *b.coords() + *c.coords()) / 3.0;
            assert!(n.dot(centroid) > 0.0, "expected outward normal");
        }
    }

    #[test]
    fn degenerate_cell_skips_zero_area_triangles() {
        let mut builder = MeshBuilder::<f64>::new();
        let mut edge_verts = HashMap::new();
        let keys = [0usize, 1, 2, 3, 4, 5, 6, 7];
        let pts = [[0.0_f64; 3]; 8];
        let vals = [-1.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        extract_marching_tets_cell(
            &mut builder,
            &mut edge_verts,
            keys,
            pts,
            vals,
            [0.0, 0.0, 1.0],
        );
        let mesh = builder.build();
        assert_eq!(mesh.face_count(), 0);
    }
}
