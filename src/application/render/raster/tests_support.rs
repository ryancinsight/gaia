//! Fixtures shared by the rasteriser's frame-level tests.
//!
//! The scene builders and the coverage invariant are used by both the frame
//! tests and the near-plane clipping test, so they live here rather than being
//! repeated in each.

use aequitas::systems::si::quantities::Angle;

use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::indexed::IndexedMesh;

use super::super::camera::OrbitCamera;
use super::super::transform::{to_homogeneous, transform, Mat4};
use super::color::Rgba8;
use super::renderer::Renderer;
use super::stats::RenderStats;

/// An axis-aligned cube of half-extent 1, wound outward.
pub(super) fn cube() -> IndexedMesh<f64> {
    cube_between([-1.0; 3], [1.0; 3])
}

/// The axis-aligned box `[lo, hi]`, wound outward.
pub(super) fn cube_between(lo: [f64; 3], hi: [f64; 3]) -> IndexedMesh<f64> {
    let mut mesh = IndexedMesh::new();
    let ([x0, y0, z0], [x1, y1, z1]) = (lo, hi);
    let ids: Vec<_> = [
        Point3r::new(x0, y0, z0),
        Point3r::new(x1, y0, z0),
        Point3r::new(x1, y1, z0),
        Point3r::new(x0, y1, z0),
        Point3r::new(x0, y0, z1),
        Point3r::new(x1, y0, z1),
        Point3r::new(x1, y1, z1),
        Point3r::new(x0, y1, z1),
    ]
    .into_iter()
    .map(|p| mesh.add_vertex_pos(p))
    .collect();
    for q in [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [0, 4, 7, 3],
    ] {
        mesh.add_face(ids[q[0]], ids[q[1]], ids[q[2]]);
        mesh.add_face(ids[q[0]], ids[q[2]], ids[q[3]]);
    }
    mesh
}

/// A quad spanning y and z in `[-1, 1]` at a fixed `x`, so it faces the
/// camera's default `+x` eye.
#[allow(clippy::many_single_char_names)] // quad corners a/b/c/d read naturally
pub(super) fn quad_facing_camera(mesh: &mut IndexedMesh<f64>, x: f64) {
    let a = mesh.add_vertex_pos(Point3r::new(x, -1.0, -1.0));
    let b = mesh.add_vertex_pos(Point3r::new(x, 1.0, -1.0));
    let c = mesh.add_vertex_pos(Point3r::new(x, 1.0, 1.0));
    let d = mesh.add_vertex_pos(Point3r::new(x, -1.0, 1.0));
    mesh.add_face(a, b, c);
    mesh.add_face(a, c, d);
}

/// The default camera looks along `-x` from `+x`, so this views the cube
/// from a corner.
pub(super) fn camera_facing_cube() -> OrbitCamera {
    let mut cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
    cam.orbit_by(Angle::from_base(0.6), Angle::from_base(0.4));
    cam.set_clip_planes(0.1, 100.0);
    cam
}

/// Colour and depth coverage must agree, and the reported fragment count
/// must match the distinct pixels covered up to shared-edge double counts.
pub(super) fn assert_coverage_agrees(
    renderer: &Renderer,
    color: &[u32],
    background: Rgba8,
    stats: RenderStats,
) {
    let background = background.to_argb32();
    let covered = color.iter().filter(|&&p| p != background).count();
    let with_depth = renderer.depth().iter().filter(|&&d| d > 0.0).count();
    assert_eq!(
        covered, with_depth,
        "colour coverage ({covered}) and depth coverage ({with_depth}) disagree"
    );
    assert!(
        stats.fragments_passed >= covered,
        "a covered pixel must have been written: {} writes for {covered} pixels",
        stats.fragments_passed
    );
    assert!(
        stats.fragments_passed <= covered + covered / 50 + 1,
        "only shared-edge pixels may be counted twice: {} writes for {covered} pixels",
        stats.fragments_passed
    );
}

/// A unit UV sphere at the origin, wound outward, carrying its exact vertex
/// normals. The pole rows produce degenerate triangles, which the renderer
/// counts and skips.
pub(super) fn uv_sphere(rings: u32, segments: u32) -> IndexedMesh<f64> {
    let mut mesh = IndexedMesh::new();
    let mut ids = Vec::new();
    for i in 0..=rings {
        let theta = core::f64::consts::PI * f64::from(i) / f64::from(rings);
        for j in 0..=segments {
            let phi = core::f64::consts::TAU * f64::from(j) / f64::from(segments);
            let n = Vector3r::new(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            );
            ids.push(mesh.add_vertex_unique(Point3r::new(n.x, n.y, n.z), n));
        }
    }
    let stride = usize::try_from(segments).expect("segments fit") + 1;
    let rings = usize::try_from(rings).expect("rings fit");
    for i in 0..rings {
        for j in 0..stride - 1 {
            // theta grows southward and phi eastward; d(theta) x d(phi) is the
            // outward normal, so (a, b, c) with b one ring south is CCW outside.
            let a = ids[i * stride + j];
            let b = ids[(i + 1) * stride + j];
            let c = ids[(i + 1) * stride + j + 1];
            let d = ids[i * stride + j + 1];
            mesh.add_face(a, b, c);
            mesh.add_face(a, c, d);
        }
    }
    mesh
}

/// Project a world point to continuous screen coordinates, using the
/// rasteriser's viewport mapping.
pub(super) fn project(view_projection: &Mat4, p: Point3r, width: u32, height: u32) -> (f64, f64) {
    let c = transform(view_projection, &to_homogeneous(&p));
    let (x, y) = (c[0] / c[3], c[1] / c[3]);
    (
        (x + 1.0) * 0.5 * f64::from(width),
        (1.0 - y) * 0.5 * f64::from(height),
    )
}

/// Centroid, in screen coordinates of pixel centres, of the pixels whose
/// `score` equals the maximum score, and that maximum.
pub(super) fn brightest_centroid(
    pixels: &[u32],
    width: u32,
    score: impl Fn(u32) -> u32,
) -> ((f64, f64), u32) {
    let best = pixels
        .iter()
        .map(|&p| score(p))
        .max()
        .expect("non-empty frame");
    let stride = usize::try_from(width).expect("width fits");
    let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
    for (index, &p) in pixels.iter().enumerate() {
        if score(p) == best {
            sx += (index % stride) as f64 + 0.5;
            sy += (index / stride) as f64 + 0.5;
            n += 1.0;
        }
    }
    ((sx / n, sy / n), best)
}

/// The red channel of a packed `0xAARRGGBB` pixel.
pub(super) const fn red(pixel: u32) -> u32 {
    (pixel >> 16) & 0xFF
}
