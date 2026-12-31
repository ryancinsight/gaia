//! The area and the volume of a mesh are quantities, whatever its unit is.
//!
//! Expected values are closed forms of the solids, and of the exact definitions
//! 1 in = 25.4 mm and 1 ft = 0.3048 m. Issue #278.

#![expect(
    clippy::unwrap_used,
    reason = "a failed unwrap is a failed test with a source location"
)]

use std::f64::consts::PI;
use std::panic::catch_unwind;

use aequitas::systems::si::{
    quantities::{Area, Length, Volume},
    units::{Foot, Inch, Meter, Millimeter, Nanometer},
};
use gaia::application::channel::{ChannelPath, ChannelProfile, SweepMesher};
use gaia::application::watertight::check::check_watertight;
use gaia::domain::core::index::RegionId;
use gaia::domain::core::scalar::{Point3r, Scalar, Vector3r};
use gaia::domain::geometry::primitives::{PrimitiveMesh, UvSphere};
use gaia::infrastructure::storage::edge_store::EdgeStore;
use gaia::infrastructure::storage::vertex_pool::{VertexPool, DEFAULT_WELD_DISTANCE};
use gaia::{IndexedMesh, LengthUnit, MeshBuilder};
use leto::geometry::{Point3, Vector3};

const MM: LengthUnit = LengthUnit::of::<Millimeter>();
const UNITS: [LengthUnit; 4] = [
    MM,
    LengthUnit::of::<Meter>(),
    LengthUnit::of::<Inch>(),
    LengthUnit::of::<Foot>(),
];

/// Quads of a box, outward, with corner `i` at the bits of `i` as `[x, y, z]`.
const QUADS: [[usize; 4]; 6] = [
    [0, 2, 3, 1],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 6, 7, 3],
    [0, 4, 6, 2],
    [1, 3, 7, 5],
];

fn nm(value: f64) -> Length<f64> {
    Length::from_unit::<Nanometer>(value)
}

/// Relative difference in steps of `f64`. The round solids allow 256 of them,
/// `6e-14`, for the sines of their vertices and for sums of up to 2208 terms.
fn steps(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs() / f64::EPSILON
}

/// The box of `size` with a corner at `x` on the `x` axis, in `unit`.
fn cuboid(unit: LengthUnit, size: [Length<f64>; 3]) -> IndexedMesh {
    let size = size.map(|edge| unit.value_of(edge));
    let mut builder = MeshBuilder::welding_within(unit, nm(100.0));
    let corners = std::array::from_fn::<_, 8, _>(|i| {
        let [x, y, z] = [0, 1, 2].map(|axis| if i >> axis & 1 == 1 { size[axis] } else { 0.0 });
        builder.vertex_xyz(x, y, z)
    });
    for [a, b, c, d] in QUADS.map(|quad| quad.map(|corner| corners[corner])) {
        builder.triangle(a, b, c);
        builder.triangle(a, c, d);
    }
    builder.build()
}

/// Volume and area of a stack of frusta between regular polygons of `sides`
/// corners, given the circumradius and the position of each ring.
///
/// Bases of area `A` and `B` at a distance `h` hold `h (A + √(AB) + B) / 3`. The
/// faces between them are trapezoids: an edge is `2 r sin(π/sides)` long and
/// `r cos(π/sides)` from the centre, which gives them their slant height.
fn frusta(sides: f64, rings: &[(f64, f64)]) -> (f64, f64) {
    let (sin, cos) = (PI / sides).sin_cos();
    let base = |radius: f64| sides * sin * cos * radius * radius;
    let ends = base(rings[0].0) + base(rings[rings.len() - 1].0);
    let (mut volume, mut area) = (0.0, ends);
    for pair in rings.windows(2) {
        let [(low, start), (high, end)] = [pair[0], pair[1]];
        let height = (end - start).abs();
        volume += height * (base(low) + (base(low) * base(high)).sqrt() + base(high)) / 3.0;
        area += sides * sin * (low + high) * height.hypot(cos * (high - low));
    }
    (volume, area)
}

// ── The same solid in four units ──────────────────────────────────────────

/// A box of 1 ft × 2 ft × 3 ft. Its area is 22 ft² and its volume 6 ft³.
#[test]
fn a_box_has_one_area_and_one_volume() {
    let area = 2.043_866_88;
    let volume = 0.169_901_079_552;
    for unit in UNITS {
        let mesh = cuboid(unit, [1.0, 2.0, 3.0].map(Length::from_unit::<Foot>));
        assert_eq!(mesh.length_unit(), unit);
        // The edges are rounded once on their way into the unit, and the
        // products, the sum and the conversion once each.
        assert!(steps(mesh.area().into_base(), area) <= 4.0, "{unit}");
        assert!(steps(mesh.volume().into_base(), volume) <= 4.0, "{unit}");

        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_watertight);
        assert_eq!(unit.volume(report.signed_volume), mesh.volume());
    }
}

/// A sphere of 5 mm in 24 bands of 48 is a stack of frusta. It is built in
/// millimetres and converted.
#[test]
fn a_sphere_has_one_area_and_one_volume() {
    let (bands, sides) = (24, 48);
    let rings: Vec<_> = (0..=bands)
        .map(|ring| (PI * f64::from(ring) / f64::from(bands)).sin_cos())
        .map(|(sin, cos)| (5e-3 * sin, 5e-3 * cos))
        .collect();
    let (volume, area) = frusta(48.0, &rings);
    let sphere = UvSphere {
        radius: 5.0,
        center: Point3r::new(1.0, 2.0, 3.0),
        stacks: 24,
        segments: sides,
    };
    let mesh = sphere.build().unwrap();
    for unit in UNITS {
        let mesh = mesh.in_length_unit(unit);
        assert!(steps(mesh.area().into_base(), area) <= 256.0, "{unit}");
        assert!(steps(mesh.volume().into_base(), volume) <= 256.0, "{unit}");
    }
}

/// A round channel of 100 µm, 20 mm long, swept in each unit.
///
/// Vertices of its rings are 10 µm apart. A pool in metres that welds at the bare
/// `1e-4` of a pool in millimetres would leave one vertex of each ring.
#[test]
fn a_channel_has_one_area_and_one_volume() {
    let profile = ChannelProfile::Circular {
        radius: nm(50_000.0),
        segments: 32,
    };
    let (volume, area) = frusta(32.0, &[(5e-5, 0.0), (5e-5, 2e-2)]);
    for unit in UNITS {
        let end = unit.value_of(Length::from_unit::<Millimeter>(20.0));
        let path = ChannelPath::new(vec![Point3r::origin(), Point3r::new(end, 0.0, 0.0)]).unwrap();
        let mut mesh = IndexedMesh::welding_within(unit, nm(100.0));
        let region = RegionId::from_usize(0);
        for face in SweepMesher::new().sweep(&profile, &path, &mut mesh.vertices, region) {
            mesh.faces.push(face);
        }
        assert_eq!((mesh.vertex_count(), mesh.face_count()), (66, 128));
        assert!(steps(mesh.area().into_base(), area) <= 256.0, "{unit}");
        assert!(steps(mesh.volume().into_base(), volume) <= 256.0, "{unit}");
    }
}

#[test]
fn a_volume_has_the_sign_of_the_winding() {
    let mut mesh = cuboid(MM, [Length::from_unit::<Millimeter>(2.0); 3]);
    let (area, volume) = (mesh.area(), mesh.volume());
    assert!(volume > Volume::from_base(0.0));
    mesh.flip_faces();
    assert_eq!((mesh.area(), mesh.volume()), (area, -volume));

    let empty = IndexedMesh::<f64>::new();
    assert_eq!(empty.area().into_base().to_bits(), 0);
    assert_eq!(empty.volume().into_base().to_bits(), 0);
}

// ── Rounding ──────────────────────────────────────────────────────────────

/// Boxes `[x, y, z, width, height, depth]` in millimetres, in `f32`.
fn single(boxes: &[[f32; 6]]) -> IndexedMesh<f32> {
    let mut mesh = IndexedMesh::new();
    for &[x, y, z, width, height, depth] in boxes {
        let corners = std::array::from_fn::<_, 8, _>(|i| {
            let far = |axis: usize, edge: f32| if i >> axis & 1 == 1 { edge } else { 0.0 };
            let corner = Point3::new(x + far(0, width), y + far(1, height), z + far(2, depth));
            mesh.add_vertex(corner, Vector3::zeros())
        });
        for [a, b, c, d] in QUADS.map(|quad| quad.map(|corner| corners[corner])) {
            mesh.add_face(a, b, c);
            mesh.add_face(a, c, d);
        }
    }
    mesh
}

/// The exact sums need 25 bits, and `f32` holds 24. Rounded before they are
/// converted they come out one step or more away.
#[test]
fn single_precision_is_rounded_once() {
    // 2 (4097 · 2049 + 4097 + 2049) mm²
    let sheet = single(&[[0.0, 0.0, 0.0, 4097.0, 2049.0, 1.0]]);
    assert_eq!(sheet.area(), Area::from_base(16.801_798_f32));
    assert_ne!(MM.area(sheet.surface_area()), sheet.area());

    // 256³ + 1 mm³
    let grain = single(&[
        [0.0, 0.0, 0.0, 256.0, 256.0, 256.0],
        [300.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    ]);
    assert_eq!(grain.volume(), Volume::from_base(0.016_777_217_f32));
    assert_ne!(MM.volume(grain.signed_volume()), grain.volume());
}

/// The bare measurements of a pyramid as they were before `area` and `volume`
/// existed, at commit d1e3e58. Its exact volume is 6641/6000.
#[test]
fn bare_measurements_keep_their_bits() {
    let corners = [
        [0.1, 0.2, 0.3],
        [1.7, 0.3, 0.4],
        [1.5, 1.9, 0.6],
        [0.2, 1.3, 0.7],
        [0.9, 1.1, 2.3],
    ];
    let faces = [
        [0, 3, 1],
        [1, 3, 2],
        [0, 1, 4],
        [1, 2, 4],
        [2, 3, 4],
        [3, 0, 4],
    ];
    let mut double = IndexedMesh::<f64>::new();
    let mut single = IndexedMesh::<f32>::new();
    let wide = corners.map(|[x, y, z]| double.add_vertex(Point3::new(x, y, z), Vector3::zeros()));
    let narrow = corners.map(|corner| {
        let [x, y, z] = corner.map(<f32 as Scalar>::from_f64);
        single.add_vertex(Point3::new(x, y, z), Vector3::zeros())
    });
    for face in faces {
        let [a, b, c] = face.map(|corner| wide[corner]);
        double.add_face(a, b, c);
        let [a, b, c] = face.map(|corner| narrow[corner]);
        single.add_face(a, b, c);
    }
    assert_eq!(double.signed_volume().to_bits(), 0x3ff1_b596_de8c_a11b);
    assert_eq!(double.surface_area().to_bits(), 0x401e_16a9_df63_048c);
    assert_eq!(single.signed_volume().to_bits(), 0x3f8d_acb5);
    assert_eq!(single.surface_area().to_bits(), 0x40f0_b54e);
}

// ── Weld distances ────────────────────────────────────────────────────────

/// Points at 0, 60, 150 and 400 nm, welded within 100 nm: the second joins the
/// first, and the others stand alone.
#[test]
fn a_weld_distance_is_the_same_length_in_every_unit() {
    for unit in UNITS {
        let mut pool = VertexPool::welding_within(unit, nm(100.0));
        assert_eq!(pool.length_unit(), unit);
        let ids = [0.0, 60.0, 150.0, 400.0].map(|x| {
            let position = Point3r::new(unit.value_of(nm(x)), 0.0, 0.0);
            pool.insert_or_weld(position, Vector3r::zeros()).as_usize()
        });
        assert_eq!(ids, [0, 0, 1, 2], "{unit}");
    }
}

/// The mesh, its builder and its pool take the distance alike, and with the
/// default distance they are those that are made without one.
#[test]
fn the_default_weld_distance_is_the_one_of_a_new_mesh() {
    let grid = |pool: &VertexPool| (pool.cell_size(), pool.tolerance(), pool.length_unit());
    let expected = grid(&IndexedMesh::new().vertices);
    assert_eq!(expected, (1e-4, Some(1e-4), MM));
    let distance = DEFAULT_WELD_DISTANCE;
    assert_eq!(grid(&VertexPool::welding_within(MM, distance)), expected);
    let mesh = IndexedMesh::welding_within(MM, distance);
    assert_eq!(grid(&mesh.vertices), expected);
    let mesh = MeshBuilder::welding_within(MM, distance).build();
    assert_eq!(grid(&mesh.vertices), expected);
}

#[test]
fn a_weld_distance_is_finite_and_positive() {
    for metres in [0.0, -1e-7, f64::NAN, f64::INFINITY] {
        let pool = catch_unwind(|| VertexPool::welding_within(MM, Length::from_base(metres)));
        let Err(payload) = pool else {
            panic!("{metres} m: a non-positive or non-finite weld distance must panic");
        };
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(
            message.starts_with("weld distance must be finite and positive"),
            "{metres} m: {message}"
        );
    }
}
