//! A mesh knows the unit of its coordinates, so a file states its real size.
//!
//! Expected sizes are the lengths the geometry was built from, converted by
//! hand to the unit the format prescribes: glTF 2.0 section 3.4 defines all
//! linear distances as metres, and 3MF core section 3.4 multiplies coordinates
//! by the `unit` attribute of `model`. Issues #281, #316 and #428.

#![expect(
    clippy::unwrap_used,
    reason = "a failed unwrap is a failed test with a source location"
)]
#![expect(
    clippy::float_cmp,
    reason = "a unit that is declared must not change a bit of any number"
)]

use std::borrow::Cow;
use std::io::Cursor;

use aequitas::systems::si::{
    quantities::{Angle, Dimensionless, Length, Volume},
    units::{Centimeter, CubicMillimeter, Foot, Inch, Meter, Millimeter, Nanometer},
};
use aequitas::unit::{prefixes::Micro, Prefixed};
use gaia::application::channel::{ChannelPath, ChannelProfile, SubstrateBuilder, SweepMesher};
use gaia::application::csg::reconstruct::reconstruct_mesh;
use gaia::application::csg::{csg_boolean, csg_boolean_nary, BooleanOp, CsgNode};
use gaia::application::hierarchy::{
    hex_to_tet::HexToTetConverter, hierarchical_mesh::P2MeshConverter,
};
use gaia::application::quality::{
    boundary_facet_quality, tetrahedral_quality_report, BoundaryFacetQualityCriteria,
    TetrahedralQualityCriteria,
};
use gaia::domain::core::index::RegionId;
use gaia::domain::core::scalar::{Point3r, Vector3r};
use gaia::domain::geometry::primitives::{Cube, PrimitiveMesh};
use gaia::domain::geometry::Aabb;
use gaia::domain::grid::StructuredGridBuilder;
use gaia::infrastructure::io::{
    dxf::write_dxf, gltf_export::write_glb, obj::write_obj, three_mf::write_3mf,
};
use gaia::infrastructure::storage::vertex_pool::VertexPool;
use gaia::{
    BranchingMeshBuilder, IndexedMesh, LengthUnit, MeshBuilder, SerpentineMeshBuilder,
    TetrahedralMeshBuilder, VenturiMeshBuilder,
};
use leto::geometry::Isometry3;

const MM: LengthUnit = LengthUnit::of::<Millimeter>();
const METRE: LengthUnit = LengthUnit::of::<Meter>();
const INCH: LengthUnit = LengthUnit::of::<Inch>();

fn mm(value: f64) -> Length<f64> {
    Length::from_unit::<Millimeter>(value)
}

/// The box from `min` to `max`, both in millimetres.
fn cuboid(min: [f64; 3], max: [f64; 3]) -> IndexedMesh {
    let [x, y, z] = min;
    Cube {
        origin: Point3r::new(x, y, z),
        width: max[0] - x,
        height: max[1] - y,
        depth: max[2] - z,
    }
    .build()
    .unwrap()
}

fn cube(side: Length<f64>) -> IndexedMesh {
    cuboid([0.0; 3], [side.in_unit::<Millimeter>(); 3])
}

fn size(bounds: &Aabb) -> [f64; 3] {
    let extent = bounds.max - bounds.min;
    [extent.x, extent.y, extent.z]
}

fn assert_near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-9 * expected.abs(),
        "expected {expected}, got {actual}"
    );
}

/// A channel whose extent along `x` is its diameter.
fn channel(diameter: Length<f64>) -> IndexedMesh {
    SerpentineMeshBuilder::from_quantities(diameter, mm(5.0), mm(10.0))
        .build_surface()
        .unwrap()
}

/// The positions a GLB file holds, and the bounds it declares for them.
fn glb_positions(mesh: &IndexedMesh) -> (Vec<[f32; 3]>, [[f64; 3]; 2]) {
    let mut glb = Vec::new();
    write_glb(&mut glb, mesh).unwrap();
    let word = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap()) as usize;
    let binary = 20 + word(12) + 8;
    let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + word(12)]).unwrap();
    let accessor = &json["accessors"][1];
    let bound = |name: &str| {
        [0, 1, 2].map(|axis| {
            let value = accessor[name][axis].as_f64().unwrap();
            assert!(value.is_finite());
            value
        })
    };
    let offset = json["bufferViews"][1]["byteOffset"].as_u64().unwrap();
    let start = binary + usize::try_from(offset).unwrap();
    let count = usize::try_from(accessor["count"].as_u64().unwrap()).unwrap();
    let positions = glb[start..start + 12 * count]
        .chunks_exact(12)
        .map(|vector| {
            [0, 4, 8].map(|at| f32::from_le_bytes(vector[at..at + 4].try_into().unwrap()))
        })
        .collect();
    (positions, [bound("min"), bound("max")])
}

/// Extent of the positions in a GLB file, in metres.
fn glb_size(mesh: &IndexedMesh) -> [f64; 3] {
    let (positions, [min, max]) = glb_positions(mesh);
    [0, 1, 2].map(|axis| {
        let column = || positions.iter().map(|point| f64::from(point[axis]));
        let (low, high) = (
            column().fold(f64::INFINITY, f64::min),
            column().fold(f64::NEG_INFINITY, f64::max),
        );
        // The JSON holds the shortest decimals of the same `f32` numbers.
        assert!((low - min[axis]).abs() <= 1e-7 * high.abs().max(low.abs()));
        assert!((high - max[axis]).abs() <= 1e-7 * high.abs().max(low.abs()));
        high - low
    })
}

/// The `unit` a 3MF model declares, and the extent of its vertices in it.
fn three_mf_size(mesh: &IndexedMesh) -> (String, [f64; 3]) {
    fn attribute<'a>(tag: &'a str, name: &str) -> &'a str {
        let start = tag.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
        &tag[start..start + tag[start..].find('"').unwrap()]
    }
    let mut archive = Cursor::new(Vec::new());
    write_3mf(&mut archive, mesh).unwrap();
    let mut archive = consus_zip::ZipReader::new(Cursor::new(archive.into_inner())).unwrap();
    let model = String::from_utf8(archive.read_by_name("3D/3dmodel.model").unwrap()).unwrap();
    let unit = attribute(&model[model.find("<model").unwrap()..], "unit").to_owned();
    let size = ["x", "y", "z"].map(|axis| {
        let (low, high) = model
            .match_indices("<vertex ")
            .map(|(at, _)| attribute(&model[at..], axis).parse::<f64>().unwrap())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                (low.min(value), high.max(value))
            });
        high - low
    });
    (unit, size)
}

/// Metres per unit, for the names 3MF core defines.
fn three_mf_metres(unit: &str) -> f64 {
    match unit {
        "micron" => 1e-6,
        "millimeter" => 1e-3,
        "centimeter" => 1e-2,
        "inch" => 0.0254,
        "foot" => 0.3048,
        "meter" => 1.0,
        other => panic!("3MF has no unit {other}"),
    }
}

fn assert_size(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs(),
        "expected {expected} m, got {actual} m"
    );
}

// ── Files ─────────────────────────────────────────────────────────────────

#[test]
fn a_cube_of_10_mm_measures_10_mm_in_every_file() {
    let mesh = cube(mm(10.0));
    for size in glb_size(&mesh) {
        assert_size(size, 0.01, 1e-7);
    }
    let (unit, size) = three_mf_size(&mesh);
    for size in size {
        assert_size(size * three_mf_metres(&unit), 0.01, 1e-12);
    }
}

#[test]
fn a_channel_of_1_mm_measures_1_mm_in_every_file() {
    let mesh = channel(mm(1.0));
    assert_size(glb_size(&mesh)[0], 0.001, 1e-7);
    let (unit, size) = three_mf_size(&mesh);
    assert_size(size[0] * three_mf_metres(&unit), 0.001, 1e-12);
}

/// The same cube, built in millimetres, converted to metres and inches, and
/// built in metres outright.
#[test]
fn one_shape_makes_one_glb_whatever_unit_it_is_stored_in() {
    let millimetres = cube(mm(10.0));
    let (expected, _) = glb_positions(&millimetres);

    let mut by_hand = IndexedMesh::with_length_unit(METRE);
    for (_, vertex) in millimetres.vertices.iter() {
        let [x, y, z] = [vertex.position.x, vertex.position.y, vertex.position.z];
        by_hand.add_vertex(
            Point3r::new(x / 1000.0, y / 1000.0, z / 1000.0),
            vertex.normal,
        );
    }
    by_hand.faces = millimetres.faces.clone();

    let meshes = [
        millimetres.in_length_unit(METRE).into_owned(),
        millimetres.in_length_unit(INCH).into_owned(),
        by_hand,
    ];
    for mesh in meshes {
        let (positions, _) = glb_positions(&mesh);
        assert_eq!(positions.len(), expected.len());
        for (actual, expected) in positions.iter().flatten().zip(expected.iter().flatten()) {
            assert!(
                (actual - expected).abs() <= f32::EPSILON * expected.abs(),
                "{actual} is not {expected} to the precision of f32"
            );
        }
    }
}

/// 3MF core section 3.4: the six values of `unit`. The numbers of a mesh in one
/// of them are written as they are; any other unit becomes millimeters.
#[test]
fn a_3mf_model_names_the_unit_of_the_mesh() {
    let known = [
        (LengthUnit::of::<Prefixed<Micro, Meter>>(), "micron"),
        (MM, "millimeter"),
        (LengthUnit::of::<Centimeter>(), "centimeter"),
        (INCH, "inch"),
        (LengthUnit::of::<Foot>(), "foot"),
        (METRE, "meter"),
    ];
    let mut mesh = cuboid([0.0; 3], [0.1, 0.2, 0.3]);
    for (unit, name) in known {
        mesh.declare_length_unit(unit);
        assert_eq!(
            three_mf_size(&mesh),
            (name.to_owned(), [0.1, 0.2, 0.3]),
            "{unit}"
        );
        assert_near(unit.length(1.0_f64).into_base(), three_mf_metres(name));
    }
    mesh.declare_length_unit(LengthUnit::of::<Nanometer>());
    let (name, [x, _, z]) = three_mf_size(&mesh);
    assert_eq!(name, "millimeter");
    assert_near(x, 0.1e-6);
    assert_near(z, 0.3e-6);
}

/// DXF reference, header variable `$INSUNITS`: 1 inch, 2 foot, 4 millimetre,
/// 5 centimetre, 6 metre, 12 nanometre, 13 micron.
#[test]
fn a_dxf_drawing_states_the_unit_of_the_mesh() {
    let codes = [
        (INCH, "1"),
        (LengthUnit::of::<Foot>(), "2"),
        (MM, "4"),
        (LengthUnit::of::<Centimeter>(), "5"),
        (METRE, "6"),
        (LengthUnit::of::<Nanometer>(), "12"),
        (LengthUnit::of::<Prefixed<Micro, Meter>>(), "13"),
    ];
    let mut mesh = cuboid([0.0; 3], [0.1, 0.2, 0.3]);
    for (unit, code) in codes {
        mesh.declare_length_unit(unit);
        let mut file = Vec::new();
        write_dxf(&mut file, &mesh).unwrap();
        let file = String::from_utf8(file).unwrap();
        let header = format!("0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n{code}\n0\nENDSEC\n");
        assert!(file.starts_with(&header), "{unit}: {}", &file[..60]);
        // The third corner of the first face, as it is stored.
        assert!(file.contains("\n12\n0.1\n22\n0.2\n32\n0\n"), "{unit}");
    }
}

/// OBJ, like STL, PLY and VTK, has no field for a unit.
#[test]
fn a_format_without_units_gets_the_stored_numbers() {
    let obj = |mesh: &IndexedMesh| {
        let mut file = Vec::new();
        write_obj(&mut file, mesh).unwrap();
        String::from_utf8(file).unwrap()
    };
    let mut mesh = cube(mm(10.0));
    let millimetres = obj(&mesh);
    mesh.declare_length_unit(METRE);
    assert_eq!(obj(&mesh), millimetres);
    assert!(millimetres.contains("\nv 10 10 10\n"));
}

// ── Declaring and converting ──────────────────────────────────────────────

#[test]
fn declaring_a_unit_changes_no_number_and_converting_changes_all() {
    let original = cube(mm(10.0));
    let mut declared = original.clone();
    declared.declare_length_unit(METRE);
    assert_eq!(declared.length_unit(), METRE);
    assert_eq!(size(&declared.bounding_box()), [10.0; 3]);
    assert_eq!(declared.vertices.cell_size(), original.vertices.cell_size());
    assert_eq!(declared.vertices.tolerance(), original.vertices.tolerance());

    let mut converted = original.clone();
    converted.convert_to_length_unit(METRE);
    assert_eq!(converted.length_unit(), METRE);
    for side in size(&converted.bounding_box()) {
        assert_near(side, 0.01);
    }
    // 1e-4 mm.
    assert_near(converted.vertices.cell_size(), 1e-7);
    assert_near(converted.vertices.tolerance().unwrap(), 1e-7);
    assert_eq!(converted.faces.as_slice(), original.faces.as_slice());
    for ((_, before), (_, after)) in original.vertices.iter().zip(converted.vertices.iter()) {
        assert_eq!(before.normal, after.normal);
    }
}

/// A converted mesh welds what is within 1e-4 mm of its vertices, old and new,
/// and nothing else.
#[test]
fn a_converted_mesh_welds_at_the_same_distance() {
    let mut mesh = cube(mm(10.0));
    mesh.convert_to_length_unit(METRE);
    let zero = Vector3r::zeros();
    let count = mesh.vertex_count();
    mesh.add_vertex(Point3r::new(0.01 + 0.9e-7, 0.0, 0.0), zero);
    assert_eq!(mesh.vertex_count(), count);
    mesh.add_vertex(Point3r::new(0.01 + 1.1e-7, 0.0, 0.0), zero);
    assert_eq!(mesh.vertex_count(), count + 1);

    let mut single = IndexedMesh::<f32>::with_length_unit(METRE);
    let at = |x| leto::geometry::Point3::new(x, 0.0_f32, 0.0);
    for x in [0.0, 0.9e-7, 2.0e-7] {
        single.add_vertex_pos(at(x));
    }
    assert_eq!(single.vertex_count(), 2);
}

#[test]
fn a_mesh_already_in_the_unit_is_not_copied() {
    let mesh = cube(mm(10.0));
    assert!(matches!(mesh.in_length_unit(MM), Cow::Borrowed(_)));
    assert!(matches!(mesh.in_length_unit(METRE), Cow::Owned(_)));
}

// ── Meshes made from meshes ───────────────────────────────────────────────

/// A cuboid of tetrahedra, 2 x 2 x 2 cells of 50 µm.
///
/// In metres its cells are smaller than 1e-4, the number that is the weld
/// distance in millimetres, so a mesh rebuilt with the wrong one collapses.
fn fine_grid(unit: LengthUnit) -> IndexedMesh {
    let spacing = unit.value_of(mm(0.05));
    StructuredGridBuilder::new(2, 2, 2)
        .with_spacing([spacing; 3])
        .with_length_unit(unit)
        .build()
        .unwrap()
}

#[path = "length_units/part_1.rs"]
mod part_1;
