//! 3MF (3D Manufacturing Format) export.
//!
//! 3MF is the modern replacement for STL in additive manufacturing workflows.
//! It is a ZIP archive containing an XML model file at `3D/3dmodel.model`.

use hashbrown::HashMap;
use std::fmt::Write as _;
use std::io::{Seek, Write};

use aequitas::systems::si::units::{Centimeter, Foot, Inch, Meter, Millimeter};
use aequitas::unit::{prefixes::Micro, Prefixed};
use consus_zip::{Method, ZipWriter};

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::mesh::IndexedMesh;

use super::unit_code::unit_code;

/// The values 3MF core defines for the `unit` attribute of `model`, its default
/// first.
const MODEL_UNITS: [(LengthUnit, &str); 6] = [
    (LengthUnit::of::<Millimeter>(), "millimeter"),
    (LengthUnit::of::<Prefixed<Micro, Meter>>(), "micron"),
    (LengthUnit::of::<Centimeter>(), "centimeter"),
    (LengthUnit::of::<Inch>(), "inch"),
    (LengthUnit::of::<Foot>(), "foot"),
    (LengthUnit::of::<Meter>(), "meter"),
];

/// Write an [`IndexedMesh`] as a 3MF archive.
///
/// The output is a ZIP archive containing the required content types and
/// relationships files, plus the `3D/3dmodel.model` XML payload, each as a
/// DEFLATE member.
///
/// # Units
///
/// The model states the [`length_unit`](IndexedMesh::length_unit) of the mesh, and
/// coordinates are written as stored. 3MF knows micron, millimeter, centimeter,
/// inch, foot and meter; a mesh in any other unit is written in millimeters.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if the writer fails, or [`MeshError::Other`] if
/// the ZIP container rejects a member.
pub fn write_3mf<W: Write + Seek>(writer: W, mesh: &IndexedMesh) -> MeshResult<()> {
    let mut zip = ZipWriter::new(writer);
    let model_xml = build_model_xml(mesh);
    for (name, payload) in [
        ("[Content_Types].xml", CONTENT_TYPES_XML),
        ("_rels/.rels", RELS_XML),
        ("3D/3dmodel.model", model_xml.as_str()),
    ] {
        zip.add_entry(name, payload.as_bytes(), Method::Deflated)
            .map_err(zip_error)?;
    }
    zip.finish().map_err(zip_error)?;
    Ok(())
}

fn zip_error(error: consus_zip::Error) -> MeshError {
    match error {
        consus_zip::Error::Io(io) => MeshError::Io(io),
        other => MeshError::Other(format!("ZIP error: {other}")),
    }
}

fn build_model_xml(mesh: &IndexedMesh) -> String {
    let vertex_count = mesh.vertex_count();
    let face_count = mesh.face_count();
    let mut xml = String::with_capacity(estimate_model_xml_capacity(vertex_count, face_count));
    let unit = mesh.length_unit();
    let (model_unit, unit_name) = unit_code(&MODEL_UNITS, unit);
    let [before_unit, after_unit] = MODEL_HEADER;
    for part in [before_unit, unit_name, after_unit] {
        xml.push_str(part);
    }

    // Vertices
    xml.push_str("      <vertices>\n");

    let mut id_to_idx: HashMap<crate::domain::core::index::VertexId, usize> =
        HashMap::with_capacity(vertex_count);
    for (idx, (vid, _)) in mesh.vertices.iter().enumerate() {
        id_to_idx.insert(vid, idx);
        let p = unit.convert_point(mesh.vertices.mesh_position(vid), model_unit);
        writeln!(
            xml,
            "        <vertex x=\"{}\" y=\"{}\" z=\"{}\" />",
            p.x, p.y, p.z
        )
        .expect("writing XML into a String cannot fail");
    }
    xml.push_str("      </vertices>\n");

    // Triangles
    xml.push_str("      <triangles>\n");
    for (_fid, face) in mesh.faces.iter_enumerated() {
        let v1 = id_to_idx[&face.vertices[0]];
        let v2 = id_to_idx[&face.vertices[1]];
        let v3 = id_to_idx[&face.vertices[2]];
        writeln!(
            xml,
            "        <triangle v1=\"{v1}\" v2=\"{v2}\" v3=\"{v3}\" />"
        )
        .expect("writing XML into a String cannot fail");
    }
    xml.push_str("      </triangles>\n");

    xml.push_str(MODEL_FOOTER);
    xml
}

const ESTIMATED_VERTEX_XML_BYTES: usize = 80;
const ESTIMATED_TRIANGLE_XML_BYTES: usize = 64;

fn estimate_model_xml_capacity(vertex_count: usize, face_count: usize) -> usize {
    let [before_unit, after_unit] = MODEL_HEADER;
    before_unit.len()
        + "millimeter".len()
        + after_unit.len()
        + MODEL_FOOTER.len()
        + "      <vertices>\n".len()
        + "      </vertices>\n".len()
        + "      <triangles>\n".len()
        + "      </triangles>\n".len()
        + vertex_count.saturating_mul(ESTIMATED_VERTEX_XML_BYTES)
        + face_count.saturating_mul(ESTIMATED_TRIANGLE_XML_BYTES)
}

const CONTENT_TYPES_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />
</Types>
"#;

const RELS_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />
</Relationships>
"#;

/// The document up to the value of the `unit` attribute, and from there on.
const MODEL_HEADER: [&str; 2] = [
    r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit=""#,
    r#"" xml:lang="en-US"
       xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model">
      <mesh>
"#,
];

const MODEL_FOOTER: &str = r#"      </mesh>
    </object>
  </resources>
  <build>
    <item objectid="1" />
  </build>
</model>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::core::scalar::Point3r;

    #[test]
    fn model_xml_capacity_covers_static_and_per_element_payloads() {
        let empty_capacity = estimate_model_xml_capacity(0, 0);
        assert!(empty_capacity >= MODEL_HEADER.concat().len() + MODEL_FOOTER.len());
        for (_, name) in MODEL_UNITS {
            assert!(name.len() <= "millimeter".len());
        }
        assert_eq!(
            estimate_model_xml_capacity(3, 1) - empty_capacity,
            3 * ESTIMATED_VERTEX_XML_BYTES + ESTIMATED_TRIANGLE_XML_BYTES
        );
    }

    #[test]
    fn write_3mf_archive_holds_the_three_package_parts() {
        let mut mesh = IndexedMesh::new();
        let v0 = mesh.add_vertex_pos(Point3r::new(0.0, 0.0, 0.0));
        let v1 = mesh.add_vertex_pos(Point3r::new(1.0, 0.0, 0.0));
        let v2 = mesh.add_vertex_pos(Point3r::new(0.0, 1.0, 0.0));
        mesh.add_face(v0, v1, v2);

        let mut cursor = std::io::Cursor::new(Vec::new());
        write_3mf(&mut cursor, &mesh).expect("3MF export should succeed");
        let mut archive = consus_zip::ZipReader::new(std::io::Cursor::new(cursor.into_inner()))
            .expect("3MF output is a ZIP archive");
        let names: Vec<&str> = archive
            .entries()
            .iter()
            .map(consus_zip::Entry::name)
            .collect();
        assert_eq!(
            names,
            ["[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"]
        );
        assert_eq!(
            archive.read_by_name("[Content_Types].xml").unwrap(),
            CONTENT_TYPES_XML.as_bytes()
        );
        assert_eq!(
            archive.read_by_name("_rels/.rels").unwrap(),
            RELS_XML.as_bytes()
        );
        let model = String::from_utf8(archive.read_by_name("3D/3dmodel.model").unwrap()).unwrap();
        assert_eq!(model, build_model_xml(&mesh));
        assert!(model.contains("<triangle v1=\"0\" v2=\"1\" v3=\"2\" />"));
    }
}
