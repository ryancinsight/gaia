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

/// Every way gaia makes a mesh from one mesh keeps the unit and the vertices.
#[test]
fn a_derived_mesh_keeps_the_unit() {
    for unit in [MM, METRE, INCH] {
        let grid = fine_grid(unit);
        assert_eq!(grid.length_unit(), unit);
        assert_eq!(grid.vertex_count(), 27);

        let mut boundary = grid.extract_boundary_mesh();
        // All but the vertex in the middle.
        assert_eq!(boundary.vertex_count(), 26);
        assert!(boundary.is_watertight());

        // A fragment below 5% of the faces of the rest is dropped, and what
        // is left is rebuilt.
        let mut largest = P2MeshConverter::convert_to_p2(&boundary);
        let triangle = [0.0, 1.0, 2.0].map(|x| {
            let far = unit.value_of(mm(5.0 + x));
            largest.add_vertex_pos(Point3r::new(far, x * x * far, 0.0))
        });
        largest.add_face(triangle[0], triangle[1], triangle[2]);
        assert_eq!(largest.retain_largest_component(), 1);
        assert_eq!(largest.face_count(), 4 * boundary.face_count());

        let soup = reconstruct_mesh(boundary.faces.as_slice(), &boundary.vertices);
        assert_eq!(soup.vertex_count(), 26);

        let turned = CsgNode::Transform {
            node: Box::new(CsgNode::Leaf(Box::new(boundary.clone()))),
            iso: Isometry3::identity(),
        }
        .evaluate()
        .unwrap();
        assert_eq!(turned.vertex_count(), 26);

        let derived = [
            grid.clone(),
            grid.empty_clone(),
            grid.empty_clone_with_capacity(1, 1),
            HexToTetConverter::convert(&grid),
            P2MeshConverter::convert_to_p2(&grid),
            csg_boolean_nary(BooleanOp::Union, std::slice::from_ref(&boundary)).unwrap(),
            boundary,
            largest,
            soup,
            turned,
        ];
        for (index, mesh) in derived.iter().enumerate() {
            assert_eq!(mesh.length_unit(), unit, "mesh {index}");
            assert_near(
                mesh.vertices.cell_size().min(unit.value_of(mm(1e-4))),
                mesh.vertices.cell_size(),
            );
        }
    }
}

#[test]
fn a_builder_makes_a_mesh_in_the_unit_it_is_told() {
    let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .map(|corner| corner.map(|x: f64| METRE.value_of(mm(0.05 * x))));

    let mut surface = MeshBuilder::new().with_length_unit(METRE);
    surface.add_triangle_soup_arrays(&[(corners[0], corners[1], corners[2])]);
    let surface = surface.build();
    assert_eq!((surface.length_unit(), surface.vertex_count()), (METRE, 3));

    let mut volume = TetrahedralMeshBuilder::with_capacity(4, 1).with_length_unit(METRE);
    volume.tetrahedron_array(corners).unwrap();
    let volume = volume.build();
    assert_eq!((volume.length_unit(), volume.vertex_count()), (METRE, 4));
}

// ── Quality ───────────────────────────────────────────────────────────────

/// A cube of 1 mm is cut into a regular tetrahedron with edges of √2 mm, which is
/// a third of it, and four corners of a sixth each. Its 12 facets have a diagonal
/// of the cube's sides as their longest edge.
#[test]
fn a_cube_has_one_quality_in_every_unit() {
    let facet_limit = |millimetres| {
        BoundaryFacetQualityCriteria::<f64>::try_new(
            Angle::from_base(0.7),
            Dimensionless::from_base(0.7),
            Some(mm(millimetres)),
        )
        .unwrap()
    };
    let cell_limit = |cubic_millimetres| {
        let max_volume = Volume::from_unit::<CubicMillimeter>(cubic_millimetres);
        let half = Dimensionless::from_base(0.5);
        TetrahedralQualityCriteria::<f64>::try_new_typed(
            Dimensionless::from_base(1.0),
            Angle::from_base(0.5),
            half,
            Some(max_volume),
        )
        .unwrap()
    };
    for unit in [MM, METRE, INCH] {
        let mesh = StructuredGridBuilder::new(1, 1, 1)
            .with_spacing([unit.value_of(mm(1.0)); 3])
            .with_length_unit(unit)
            .build()
            .unwrap();
        for face in mesh.faces.iter() {
            let corners = face.vertices.map(|id| *mesh.vertices.position(id));
            let quality = boundary_facet_quality(corners, unit).unwrap();
            assert_near(
                quality.max_edge_length.in_unit::<Millimeter>(),
                std::f64::consts::SQRT_2,
            );
        }

        // (accepted, oversized) facets, of 12.
        for (limit, expected) in [(2.0, (12, 0)), (1.2, (0, 12))] {
            let result = cell_limit(1.0)
                .assess_boundary(&mesh, &facet_limit(limit))
                .unwrap();
            let facets = result.boundary_facet_acceptance;
            assert_eq!(
                (facets.accepted_facet_count, facets.oversized_facet_count),
                expected,
                "facets up to {limit} mm in a mesh in {unit}"
            );
            assert_eq!(result.passed(), expected.0 == 12);
        }

        // (accepted, oversized) cells, of 5.
        for (limit, expected) in [(0.4, (5, 0)), (0.2, (4, 1)), (0.1, (0, 5))] {
            let result = cell_limit(limit).assess(&mesh).unwrap();
            assert_eq!(
                (result.accepted_cell_count, result.oversized_cell_count),
                expected,
                "cells up to {limit} mm³ in a mesh in {unit}"
            );
        }

        let volume = tetrahedral_quality_report(&mesh).unwrap().volume.unwrap();
        let cubic_millimetres = |volume: Volume<f64>| volume.in_unit::<CubicMillimeter>();
        assert_near(cubic_millimetres(volume.min), 1.0 / 6.0);
        assert_near(cubic_millimetres(volume.max), 1.0 / 3.0);
        assert_near(cubic_millimetres(volume.mean), 0.2);
        assert_eq!(volume.count, 5);
    }
}

/// Corners of 1 mm³ stated in millimetres are exact, and so is the limit.
#[test]
fn a_cell_as_large_as_the_limit_is_not_larger() {
    let mut builder = TetrahedralMeshBuilder::new();
    builder
        .tetrahedron_array([[0.0; 3], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        .unwrap();
    let mesh: IndexedMesh = builder.build();
    let accepts = |cubic_millimetres| {
        let max_volume = Volume::from_unit::<CubicMillimeter>(cubic_millimetres);
        let ratio = Dimensionless::from_base;
        TetrahedralQualityCriteria::try_new_typed(
            ratio(10.0),
            Angle::from_base(0.0),
            ratio(0.0),
            Some(max_volume),
        )
        .unwrap()
        .assess(&mesh)
        .unwrap()
        .passed()
    };
    assert!(accepts(1.0));
    assert!(!accepts(1.0 - f64::EPSILON));
}

// ── Booleans ──────────────────────────────────────────────────────────────

/// Cubes `[0, 10]³` and `[5, 15]³` mm overlap in `[5, 10]³`.
#[test]
fn a_boolean_brings_its_operands_to_the_unit_of_the_first() {
    let first = cuboid([0.0; 3], [10.0; 3]);
    let second = cuboid([5.0; 3], [15.0; 3]);
    let cases = [
        (BooleanOp::Union, 1000.0 + 1000.0 - 125.0),
        (BooleanOp::Intersection, 125.0),
        (BooleanOp::Difference, 1000.0 - 125.0),
    ];
    for (op, cubic_millimetres) in cases {
        for unit in [MM, METRE, INCH] {
            let metres = unit.length(1.0_f64).into_base();
            let expected = cubic_millimetres * 1e-9 / metres.powi(3);
            for other in [MM, METRE, INCH] {
                let first = first.in_length_unit(unit);
                let second = second.in_length_unit(other);
                let result = csg_boolean(op, &first, &second).unwrap();
                assert_eq!(result.length_unit(), unit);
                assert_near(result.signed_volume(), expected);
            }
        }
    }
}

/// The third cube, of one inch, stands apart from the two of the test above.
#[test]
fn a_boolean_of_many_meshes_brings_them_to_the_unit_of_the_first() {
    let operands = [
        cuboid([0.0; 3], [10.0; 3]),
        cuboid([5.0; 3], [15.0; 3])
            .in_length_unit(METRE)
            .into_owned(),
        cuboid([20.0; 3], [45.4; 3])
            .in_length_unit(INCH)
            .into_owned(),
    ];
    let cubic_millimetres = 1875.0 + 25.4_f64.powi(3);
    let result = csg_boolean_nary(BooleanOp::Union, &operands).unwrap();
    assert_eq!(result.length_unit(), MM);
    assert_near(result.signed_volume(), cubic_millimetres);

    let [a, b, c] = operands;
    let leaf = |mesh| Box::new(CsgNode::Leaf(Box::new(mesh)));
    let tree = CsgNode::Union {
        left: Box::new(CsgNode::Union {
            left: leaf(b),
            right: leaf(c),
        }),
        right: leaf(a),
    };
    let result = tree.evaluate().unwrap();
    assert_eq!(result.length_unit(), METRE);
    assert_near(result.signed_volume(), cubic_millimetres * 1e-9);
}

/// Two boxes that make one box take a path of their own. These are 50 µm wide:
/// in metres that is less than 1e-4, at which a mesh in millimetres welds.
#[test]
fn boxes_that_make_a_box_keep_unit_and_size() {
    let left = cuboid([0.0; 3], [0.05; 3]);
    let right = cuboid([0.05, 0.0, 0.0], [0.1, 0.05, 0.05]);
    for unit in [MM, METRE] {
        let result = csg_boolean(BooleanOp::Union, &left.in_length_unit(unit), &right).unwrap();
        assert_eq!(result.length_unit(), unit);
        assert_eq!((result.vertex_count(), result.face_count()), (8, 12));
        let mut millimetres = result;
        millimetres.convert_to_length_unit(MM);
        assert_near(millimetres.signed_volume(), 0.1 * 0.05 * 0.05);
    }
}

/// The same two boxes with a gap between them are not one box in any unit.
#[test]
fn boxes_that_stand_apart_stay_apart() {
    let left = cuboid([0.0; 3], [0.01; 3]);
    let right = cuboid([0.03, 0.0, 0.0], [0.04, 0.01, 0.01]);
    for unit in [MM, METRE] {
        let mut union = csg_boolean(BooleanOp::Union, &left.in_length_unit(unit), &right).unwrap();
        assert_eq!(union.vertex_count(), 16);
        union.convert_to_length_unit(MM);
        assert_near(union.signed_volume(), 2.0 * 0.01_f64.powi(3));
    }
}

// ── Channel builders ──────────────────────────────────────────────────────

#[test]
fn channel_builders_make_metres_and_the_substrate_millimetres() {
    let branching = BranchingMeshBuilder::bifurcation_typed(
        mm(4.0),
        mm(20.0),
        mm(2.0),
        mm(15.0),
        Angle::from_base(0.5),
        4,
    )
    .build_surface();
    let venturi =
        VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020).build_surface();
    let substrate = SubstrateBuilder::well_plate_96(5.0).build_indexed();
    assert_eq!(branching.unwrap().length_unit(), METRE);
    assert_eq!(channel(mm(1.0)).length_unit(), METRE);
    let venturi = venturi.unwrap();
    assert_eq!(venturi.length_unit(), METRE);
    // The solver of CFDrs reads the numbers as metres.
    assert_near(size(&venturi.bounding_box())[0], 0.010);
    assert_near(size(&venturi.bounding_box())[2], 0.150);
    let substrate = substrate.unwrap();
    assert_eq!(substrate.length_unit(), MM);
    assert_eq!(size(&substrate.bounding_box()), [127.76, 85.47, 5.0]);
}

/// The table of #316: a ring of a channel of 1 mm kept 16 of 32 vertices and one
/// of 0.1 mm none but its centre, for 1e-4 mm was applied as 1e-4 m.
#[test]
fn a_channel_keeps_every_vertex_of_its_rings() {
    for diameter in [1.0, 0.5, 0.3, 0.1, 0.001] {
        for segments in [16, 32] {
            let serpentine =
                SerpentineMeshBuilder::from_quantities(mm(diameter), mm(5.0), mm(10.0))
                    .with_resolution(32, segments / 4)
                    .build_surface()
                    .unwrap();
            let [inlet, throat, length] = [mm(diameter), mm(0.5 * diameter), mm(1.0)];
            let venturi = VenturiMeshBuilder::from_quantities(
                inlet, throat, length, length, length, length, length,
            )
            .with_resolution(32, segments / 4)
            .build_surface()
            .unwrap();
            for mesh in [serpentine, venturi] {
                let at_inlet = mesh.vertices.positions().filter(|p| p.z == 0.0).count();
                assert_eq!(at_inlet, segments + 1, "{diameter} mm, {segments} segments");
                assert_eq!(mesh.vertex_count() % segments, 2);
            }
        }
    }
}

/// A profile is made of typed lengths, so it is 1 mm wide in whatever unit the
/// pool and the path are.
#[test]
fn a_swept_profile_takes_the_unit_of_the_pool() {
    let profile = ChannelProfile::Rectangular {
        width: mm(1.0),
        height: mm(0.5),
    };
    for unit in [MM, METRE] {
        let end = unit.value_of(mm(20.0));
        let path = ChannelPath::straight(Point3r::origin(), Point3r::new(end, 0.0, 0.0)).unwrap();
        let mut pool = VertexPool::default_millifluidic();
        pool.convert_to_length_unit(unit);
        let faces = SweepMesher::new().sweep(&profile, &path, &mut pool, RegionId::from_usize(0));
        let mesh = reconstruct_mesh(&faces, &pool);
        assert_eq!(mesh.length_unit(), unit);
        for (actual, millimetres) in size(&mesh.bounding_box()).into_iter().zip([20.0, 1.0, 0.5]) {
            assert_near(actual, unit.value_of(mm(millimetres)));
        }
    }
}

#[test]
fn a_substrate_is_converted_to_the_unit_of_the_pool() {
    let mut pool = VertexPool::default_millifluidic();
    pool.convert_to_length_unit(METRE);
    let faces = SubstrateBuilder::new(40.0, 30.0, 0.05).build(&mut pool, RegionId::from_usize(0));
    let mesh = reconstruct_mesh(&faces, &pool);
    assert_eq!(mesh.vertex_count(), 8);
    for (actual, metres) in size(&mesh.bounding_box())
        .into_iter()
        .zip([0.04, 0.03, 5e-5])
    {
        assert_near(actual, metres);
    }
}
