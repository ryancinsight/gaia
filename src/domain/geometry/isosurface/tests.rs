//! Tests for the sampled-grid marching-cubes extractor.

use std::collections::HashMap;

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use gaia_cartesian::{AxisSpacing, WorldPosition};
use leto::geometry::{Point3, Vector3};

use super::{
    marching_cubes, Interior, IsoSurfaceError, IsoSurfaceOptions, OrthonormalGridFrame,
    SampledField, VertexNormals,
};
use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::Scalar;
use crate::domain::mesh::indexed::NormalWeighting;
use crate::domain::mesh::IndexedMesh;

pub(super) type Matrix = [[f64; 3]; 3];

pub(super) const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Rotation by the exact 3-4-5 angle about z, then about x.
pub(super) const ROTATION: Matrix = [[0.6, -0.48, 0.64], [0.8, 0.36, -0.48], [0.0, 0.8, 0.6]];

/// `ROTATION` with its first column negated: an improper rotation, det = −1.
pub(super) const MIRROR: Matrix = [[-0.6, -0.48, 0.64], [-0.8, 0.36, -0.48], [0.0, 0.8, 0.6]];

pub(super) fn frame(
    shape: [usize; 3],
    origin: [f64; 3],
    spacing: [f64; 3],
    direction: Matrix,
) -> OrthonormalGridFrame<f64, 3> {
    let mm = Length::<f64>::from_unit::<Millimeter>;
    OrthonormalGridFrame::try_new(
        shape,
        origin.map(|x| WorldPosition::from_length(mm(x))),
        spacing.map(|s| AxisSpacing::from_length(mm(s))),
        direction,
    )
    .expect("test frame is valid")
}

pub(super) fn count(i: usize) -> f64 {
    f64::from(u32::try_from(i).expect("small grid"))
}

pub(super) fn world(frame: &OrthonormalGridFrame<f64, 3>, node: [usize; 3]) -> [f64; 3] {
    let o = frame.origin().map(|x| x.in_unit::<Millimeter>());
    let s = frame.spacing().map(|x| x.in_unit::<Millimeter>());
    let d = frame.direction();
    let u: [f64; 3] = core::array::from_fn(|c| s[c] * count(node[c]));
    core::array::from_fn(|r| o[r] + d[r][0] * u[0] + d[r][1] * u[1] + d[r][2] * u[2])
}

/// Sample `f` at every node, x-fastest.
fn sample<S>(frame: &OrthonormalGridFrame<f64, 3>, f: impl Fn([f64; 3]) -> S) -> Vec<S> {
    let [nx, ny, nz] = *frame.shape();
    let mut values = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                values.push(f(world(frame, [i, j, k])));
            }
        }
    }
    values
}

fn to_f64<R: Scalar, D>(p: &Point3<R, D>) -> [f64; 3] {
    [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()]
}

fn to_f64_vec<R: Scalar>(v: Vector3<R>) -> [f64; 3] {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub(super) fn face_points<R: Scalar>(mesh: &IndexedMesh<R>) -> Vec<[[f64; 3]; 3]> {
    mesh.faces
        .iter()
        .map(|f| f.vertices.map(|v| to_f64(&mesh.vertices.position(v))))
        .collect()
}

/// `(closed and consistently oriented, Euler characteristic)`: every directed
/// edge occurs once and its reverse once.
pub(super) fn topology<R: Scalar>(mesh: &IndexedMesh<R>) -> (bool, i64) {
    let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
    for face in mesh.faces.iter() {
        let [a, b, c] = face.vertices.map(VertexId::raw);
        for e in [(a, b), (b, c), (c, a)] {
            *directed.entry(e).or_default() += 1;
        }
    }
    let closed = directed
        .iter()
        .all(|(&(a, b), &n)| n == 1 && directed.get(&(b, a)) == Some(&1));
    let edges = i64::try_from(directed.len() / 2).expect("small mesh");
    let v = i64::try_from(mesh.vertex_count()).expect("small mesh");
    let f = i64::try_from(mesh.face_count()).expect("small mesh");
    (closed, v - edges + f)
}

pub(super) fn signed_volume<R: Scalar>(mesh: &IndexedMesh<R>, centre: [f64; 3]) -> f64 {
    face_points(mesh)
        .iter()
        .map(|[a, b, c]| dot(sub(*a, centre), cross(sub(*b, centre), sub(*c, centre))) / 6.0)
        .sum()
}

// ── Single cell ───────────────────────────────────────────────────────────────

fn one_bright_corner() -> [f32; 8] {
    let mut data = [0.0_f32; 8];
    data[0] = 1.0;
    data
}

#[test]
fn single_corner_gives_one_outward_triangle_at_edge_midpoints() {
    let data = one_bright_corner();
    let unit = frame([2, 2, 2], [0.0; 3], [1.0; 3], IDENTITY);
    let field = SampledField::x_fastest(&data, unit).expect("layout");
    let mesh = marching_cubes::<f32, f64>(&field, &IsoSurfaceOptions::new(0.5)).expect("extract");
    assert_eq!((mesh.vertex_count(), mesh.face_count()), (3, 1));
    let triangle = face_points(&mesh)[0];
    let mut points = triangle.to_vec();
    points.sort_by(|p, q| p.partial_cmp(q).expect("finite"));
    assert_eq!(
        points,
        vec![[0.0, 0.0, 0.5], [0.0, 0.5, 0.0], [0.5, 0.0, 0.0]]
    );
    // The bright corner (0, 0, 0) is inside: the face normal points away from it.
    let [p0, p1, p2] = triangle;
    let face_normal = cross(sub(p1, p0), sub(p2, p0));
    assert!(
        dot(face_normal, [1.0, 1.0, 1.0]) > 0.0,
        "face normal {face_normal:?} points inward"
    );
    // Gradient normals agree: −∇f points away from the bright corner.
    for (_, v) in mesh.vertices.iter() {
        assert!(dot(to_f64_vec(v.normal), [1.0, 1.0, 1.0]) > 0.0);
    }
}

#[test]
fn oblique_direction_places_vertices_exactly() {
    // ritk-filter regression ATLAS-RITK-TRANSFORM-DIRECTION-081, ported: origin
    // (10, 20, 30), spacing (2, 3, 4) in (i, j, k) order, 3-4-5 rotation about z.
    let data = one_bright_corner();
    let direction = [[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]];
    let f = frame([2, 2, 2], [10.0, 20.0, 30.0], [2.0, 3.0, 4.0], direction);
    let field = SampledField::x_fastest(&data, f).expect("layout");
    let mesh = marching_cubes::<f32, f64>(&field, &IsoSurfaceOptions::new(0.5)).expect("extract");
    assert_eq!(mesh.face_count(), 1);
    let got: Vec<[f64; 3]> = mesh.vertices.positions().map(|p| to_f64(&p)).collect();
    for want in [[10.6, 20.8, 30.0], [8.8, 20.9, 30.0], [10.0, 20.0, 32.0]] {
        assert!(
            got.iter()
                .any(|p| (0..3).all(|k| (p[k] - want[k]).abs() < 1e-9)),
            "expected {want:?} in {got:?}"
        );
    }
}

#[test]
fn identity_direction_is_bit_identical_to_origin_plus_scaled_index() {
    let data = one_bright_corner();
    let f = frame([2, 2, 2], [10.0, 20.0, 30.0], [2.0, 3.0, 4.0], IDENTITY);
    let field = SampledField::x_fastest(&data, f).expect("layout");
    let mesh = marching_cubes::<f32, f64>(&field, &IsoSurfaceOptions::new(0.5)).expect("extract");
    let mut got: Vec<[f64; 3]> = mesh.vertices.positions().map(|p| to_f64(&p)).collect();
    got.sort_by(|p, q| p.partial_cmp(q).expect("finite"));
    let mut want = vec![
        [10.0 + 0.5 * 2.0, 20.0, 30.0],
        [10.0, 20.0 + 0.5 * 3.0, 30.0],
        [10.0, 20.0, 30.0 + 0.5 * 4.0],
    ];
    want.sort_by(|p, q| p.partial_cmp(q).expect("finite"));
    assert_eq!(got, want);
}

#[test]
fn uniform_and_degenerate_fields_give_empty_meshes() {
    let f = frame([2, 2, 2], [0.0; 3], [1.0; 3], IDENTITY);
    for value in [0.0_f32, 1.0] {
        let data = [value; 8];
        let field = SampledField::x_fastest(&data, f).expect("layout");
        let mesh = marching_cubes::<f32, f64>(&field, &IsoSurfaceOptions::new(0.5)).expect("ok");
        assert_eq!((mesh.vertex_count(), mesh.face_count()), (0, 0));
    }
    let flat = frame([3, 3, 1], [0.0; 3], [1.0; 3], IDENTITY);
    let data = [1.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let field = SampledField::x_fastest(&data, flat).expect("layout");
    let mesh = marching_cubes::<f32, f64>(&field, &IsoSurfaceOptions::new(0.5)).expect("ok");
    assert_eq!(mesh.face_count(), 0);
}

#[test]
fn layout_and_iso_value_errors_are_reported() {
    let f = frame([2, 2, 2], [0.0; 3], [1.0; 3], IDENTITY);
    let short = [0.0_f64; 7];
    let mismatch = IsoSurfaceError::LengthMismatch {
        expected: 8,
        actual: 7,
    };
    assert_eq!(SampledField::x_fastest(&short, f).err(), Some(mismatch));
    assert_eq!(SampledField::x_slowest(&short, f).err(), Some(mismatch));
    let data = [0.0_f64; 16];
    assert_eq!(
        SampledField::with_strides(&data, f, [0, 2, 4]).err(),
        Some(IsoSurfaceError::InvalidStrides)
    );
    assert_eq!(
        SampledField::with_strides(&data, f, [2, 4, 10]).err(),
        Some(IsoSurfaceError::InvalidStrides)
    );
    let strided = SampledField::with_strides(&data, f, [2, 4, 8]).expect("in bounds");
    assert_eq!(strided.value([1, 1, 1]), Some(0.0));
    assert_eq!(strided.value([2, 0, 0]), None);
    let field = SampledField::x_fastest(&data[..8], f).expect("layout");
    assert_eq!(
        marching_cubes::<f64, f64>(&field, &IsoSurfaceOptions::new(f64::NAN)).err(),
        Some(IsoSurfaceError::NonFiniteIsoValue)
    );
}

// ── Analytic sphere ───────────────────────────────────────────────────────────

struct Ball {
    frame: OrthonormalGridFrame<f64, 3>,
    centre: [f64; 3],
    radius: f64,
    /// Longest grid edge.
    h: f64,
}

impl Ball {
    fn new(direction: Matrix) -> Self {
        let shape = [30, 22, 26];
        let spacing = [0.7, 1.1, 0.9];
        let f = frame(shape, [-3.0, 5.0, 2.0], spacing, direction);
        // Grid centre in world space, nudged off the lattice symmetry.
        let mid = world(&f, [15, 11, 13]);
        let centre = [mid[0] + 0.137, mid[1] - 0.211, mid[2] + 0.083];
        Self {
            frame: f,
            centre,
            radius: 7.0,
            h: 1.1,
        }
    }

    /// Signed distance, positive inside.
    fn field(&self, p: [f64; 3]) -> f64 {
        self.radius - norm(sub(p, self.centre))
    }

    /// Linear interpolation of an SDF with `|f''| ≤ 1/(R − h)` over an edge of
    /// length `≤ h` misses the zero by at most `h² / (8 (R − h))`, and for a
    /// sphere SDF that miss is exactly the radial error.
    fn radial_bound(&self) -> f64 {
        self.h * self.h / (8.0 * (self.radius - self.h))
    }

    fn check<R: Scalar>(&self, mesh: &IndexedMesh<R>, slack: f64) {
        let bound = self.radial_bound() + slack;
        let mut worst = 0.0_f64;
        for p in mesh.vertices.positions() {
            worst = worst.max((norm(sub(to_f64(&p), self.centre)) - self.radius).abs());
        }
        assert!(worst <= bound, "radial error {worst} exceeds bound {bound}");

        let (closed, chi) = topology(mesh);
        assert!(
            closed,
            "sphere surface must be closed and consistently oriented"
        );
        assert_eq!(chi, 2, "sphere Euler characteristic");

        let volume = signed_volume(mesh, self.centre);
        let ball = 4.0 / 3.0 * core::f64::consts::PI * self.radius.powi(3);
        assert!(
            volume > 0.0 && (volume - ball).abs() < 0.02 * ball,
            "signed volume {volume} vs ball {ball}"
        );
        for [a, b, c] in face_points(mesh) {
            let n = cross(sub(b, a), sub(c, a));
            let centroid: [f64; 3] = core::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0);
            assert!(dot(n, sub(centroid, self.centre)) > 0.0, "inward face");
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "test fixture narrows a bounded SDF to f32"
)]
pub(super) fn narrow(v: f64) -> f32 {
    v as f32
}

fn extract_ball<S, R>(ball: &Ball, normals: VertexNormals) -> IndexedMesh<R>
where
    S: Copy + PartialOrd + Into<f64> + From<f32>,
    R: Scalar,
{
    let values: Vec<S> = sample(&ball.frame, |p| S::from(narrow(ball.field(p))));
    let field = SampledField::x_fastest(&values, ball.frame).expect("layout");
    let options = IsoSurfaceOptions::new(0.0).with_normals(normals);
    marching_cubes::<S, R>(&field, &options).expect("extract")
}

#[test]
fn sphere_f64_is_closed_outward_and_within_the_interpolation_bound() {
    let ball = Ball::new(IDENTITY);
    let values = sample(&ball.frame, |p| ball.field(p));
    let field = SampledField::x_fastest(&values, ball.frame).expect("layout");
    let mesh = marching_cubes::<f64, f64>(&field, &IsoSurfaceOptions::new(0.0)).expect("extract");
    ball.check(&mesh, 1e-12);
    // Gradient normals point radially outward.
    for (_, v) in mesh.vertices.iter() {
        let radial = sub(to_f64(&v.position), ball.centre);
        let n = to_f64_vec(v.normal);
        assert!((norm(n) - 1.0).abs() < 1e-12);
        assert!(
            dot(n, radial) / norm(radial) > 0.99,
            "normal {n:?} at {radial:?}"
        );
    }
}

#[test]
fn sphere_f32_field_and_f32_mesh() {
    let ball = Ball::new(IDENTITY);
    let mesh = extract_ball::<f32, f32>(&ball, VertexNormals::Gradient);
    ball.check(&mesh, 1e-4);
    let wide = extract_ball::<f32, f64>(&ball, VertexNormals::Gradient);
    assert_eq!(wide.face_count(), mesh.face_count());
}

#[test]
fn oriented_anisotropic_grids_keep_outward_winding() {
    for direction in [ROTATION, MIRROR] {
        let ball = Ball::new(direction);
        let mesh = extract_ball::<f64, f64>(&ball, VertexNormals::Gradient);
        ball.check(&mesh, 1e-6);
        for (_, v) in mesh.vertices.iter() {
            let radial = sub(to_f64(&v.position), ball.centre);
            assert!(dot(to_f64_vec(v.normal), radial) / norm(radial) > 0.99);
        }
    }
}

#[test]
fn below_interior_on_a_negative_inside_field_matches_above() {
    let ball = Ball::new(ROTATION);
    let positive_inside = sample(&ball.frame, |p| ball.field(p));
    let negative_inside: Vec<f64> = positive_inside.iter().map(|v| -v).collect();
    let above = SampledField::x_fastest(&positive_inside, ball.frame).expect("layout");
    let below = SampledField::x_fastest(&negative_inside, ball.frame).expect("layout");
    let a = marching_cubes::<f64, f64>(&above, &IsoSurfaceOptions::new(0.0)).expect("extract");
    let b = marching_cubes::<f64, f64>(
        &below,
        &IsoSurfaceOptions::new(0.0).with_interior(Interior::Below),
    )
    .expect("extract");
    assert_eq!(face_points(&a), face_points(&b));
    for ((_, va), (_, vb)) in a.vertices.iter().zip(b.vertices.iter()) {
        assert!(norm(sub(to_f64_vec(va.normal), to_f64_vec(vb.normal))) < 1e-12);
    }
    ball.check(&b, 1e-6);
}

#[test]
fn x_slowest_and_strided_layouts_match_x_fastest() {
    let ball = Ball::new(IDENTITY);
    let [nx, ny, nz] = *ball.frame.shape();
    let fast = sample(&ball.frame, |p| ball.field(p));
    let mut slow = vec![0.0; fast.len()];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                slow[k + nz * (j + ny * i)] = fast[i + nx * (j + ny * k)];
            }
        }
    }
    // Interleave with a second component to exercise arbitrary strides.
    let interleaved: Vec<f64> = fast.iter().flat_map(|&v| [v, f64::NAN]).collect();
    let options = IsoSurfaceOptions::new(0.0);
    let extract = |field: SampledField<'_, f64>| {
        marching_cubes::<f64, f64>(&field, &options).expect("extract")
    };
    let a = extract(SampledField::x_fastest(&fast, ball.frame).expect("layout"));
    let b = extract(SampledField::x_slowest(&slow, ball.frame).expect("layout"));
    let strides = [2, 2 * nx, 2 * nx * ny];
    let c = extract(SampledField::with_strides(&interleaved, ball.frame, strides).expect("layout"));
    assert_eq!(face_points(&a), face_points(&b));
    assert_eq!(face_points(&a), face_points(&c));
}

#[test]
fn integer_label_maps_extract_closed_surfaces() {
    let ball = Ball::new(IDENTITY);
    let labels: Vec<u8> = sample(&ball.frame, |p| u8::from(ball.field(p) > 0.0));
    let field = SampledField::x_fastest(&labels, ball.frame).expect("layout");
    let wide: Vec<u16> = labels.iter().map(|&l| u16::from(l)).collect();
    let wide_field = SampledField::x_fastest(&wide, ball.frame).expect("layout");
    // The real-valued iso-value thresholds between the two levels, so the
    // labels need no rescaling.
    let options = IsoSurfaceOptions::new(0.5);
    for mesh in [
        marching_cubes::<u8, f64>(&field, &options).expect("extract"),
        marching_cubes::<u16, f64>(&wide_field, &options).expect("extract"),
    ] {
        let (closed, chi) = topology(&mesh);
        assert!(closed);
        assert_eq!(chi, 2);
        assert!(signed_volume(&mesh, ball.centre) > 0.0);
    }
}

/// A `u8` label map thresholded at `0.5` puts every crossing at the midpoint
/// of its edge, so no two vertices share a position and no face collapses
/// (the label-map case of gaia#331).
#[test]
fn a_u8_label_map_at_half_has_no_zero_area_faces() {
    let ball = Ball::new(ROTATION);
    let labels: Vec<u8> = sample(&ball.frame, |p| u8::from(ball.field(p) > 0.0));
    let field = SampledField::x_fastest(&labels, ball.frame).expect("layout");
    let mesh = marching_cubes::<u8, f64>(&field, &IsoSurfaceOptions::new(0.5)).expect("extract");
    assert!(mesh.face_count() > 0);
    // Midpoint crossings sit at least half a pitch apart, so the smallest
    // face spans at least a fixed fraction of a voxel face.
    let pitch = ball.frame.spacing().map(|s| s.in_unit::<Millimeter>());
    let min_pitch = pitch.iter().copied().fold(f64::INFINITY, f64::min);
    for [a, b, c] in face_points(&mesh) {
        let area = 0.5 * norm(cross(sub(b, a), sub(c, a)));
        assert!(
            area > 0.05 * min_pitch * min_pitch,
            "face {a:?} {b:?} {c:?} has area {area}"
        );
    }
    let mut positions: Vec<[u64; 3]> = mesh
        .vertices
        .iter()
        .map(|(_, v)| to_f64(&v.position).map(f64::to_bits))
        .collect();
    let count = positions.len();
    positions.sort_unstable();
    positions.dedup();
    assert_eq!(positions.len(), count, "two vertices share a position");
}

#[test]
fn face_normal_option_recomputes_from_winding() {
    let ball = Ball::new(MIRROR);
    let mesh = extract_ball::<f64, f64>(&ball, VertexNormals::Faces(NormalWeighting::Angle));
    for (_, v) in mesh.vertices.iter() {
        let radial = sub(to_f64(&v.position), ball.centre);
        assert!(dot(to_f64_vec(v.normal), radial) / norm(radial) > 0.98);
    }
    let bare = extract_ball::<f64, f64>(&ball, VertexNormals::Zero);
    assert!(bare
        .vertices
        .iter()
        .all(|(_, v)| to_f64_vec(v.normal) == [0.0; 3]));
}
