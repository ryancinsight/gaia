//! A mesh knows the unit of its coordinates, so a file states its real size.
//!
//! Expected sizes are the lengths the geometry was built from, converted by
//! hand to the unit the format prescribes: glTF 2.0 section 3.4 defines all
//! linear distances as metres, and 3MF core section 3.4 multiplies coordinates
//! by the `unit` attribute of `model`. Issues #281 and #316.

#![expect(
    clippy::unwrap_used,
    reason = "a failed unwrap is a failed test with a source location"
)]

use std::io::Cursor;

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use gaia::domain::core::scalar::Point3r;
use gaia::domain::geometry::primitives::{Cube, PrimitiveMesh};
use gaia::infrastructure::io::{gltf_export::write_glb, three_mf::write_3mf};
use gaia::{IndexedMesh, SerpentineMeshBuilder};

fn mm(value: f64) -> Length<f64> {
    Length::from_unit::<Millimeter>(value)
}

fn cube(side: Length<f64>) -> IndexedMesh {
    let side = side.in_unit::<Millimeter>();
    Cube {
        origin: Point3r::origin(),
        width: side,
        height: side,
        depth: side,
    }
    .build()
    .unwrap()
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
