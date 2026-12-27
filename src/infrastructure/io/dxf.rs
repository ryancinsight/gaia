//! DXF export for CNC fabrication workflows.
//!
//! Exports mesh faces as `3DFACE` entities in DXF R12 format. No external
//! dependencies are required — the DXF ASCII format is simple enough to
//! emit directly.

use std::io::Write;

use aequitas::systems::si::units::{
    Angstrom, Centimeter, Foot, Inch, Kilometer, Meter, Mile, Millimeter, Nanometer, Yard,
};
use aequitas::unit::{prefixes::Micro, Prefixed};

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::mesh::IndexedMesh;

use super::unit_code::unit_code;

/// The values of the DXF header variable `$INSUNITS`, millimetres first.
const DRAWING_UNITS: [(LengthUnit, u8); 11] = [
    (LengthUnit::of::<Millimeter>(), 4),
    (LengthUnit::of::<Inch>(), 1),
    (LengthUnit::of::<Foot>(), 2),
    (LengthUnit::of::<Mile>(), 3),
    (LengthUnit::of::<Centimeter>(), 5),
    (LengthUnit::of::<Meter>(), 6),
    (LengthUnit::of::<Kilometer>(), 7),
    (LengthUnit::of::<Yard>(), 10),
    (LengthUnit::of::<Angstrom>(), 11),
    (LengthUnit::of::<Nanometer>(), 12),
    (LengthUnit::of::<Prefixed<Micro, Meter>>(), 13),
];

/// Write an [`IndexedMesh`] as a DXF file with `3DFACE` entities.
///
/// Uses the minimal DXF R12 ASCII format, compatible with `AutoCAD`, `LibreCAD`,
/// and most CNC software.
///
/// # Units
///
/// The header variable `$INSUNITS` states the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh, and coordinates are
/// written as stored. A mesh in a unit the variable has no value for is written
/// in millimetres. `AutoCAD` 2000 introduced the variable; a reader that
/// predates it has to be told the unit.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if writing any DXF section, entity, or coordinate
/// record to `writer` fails.
pub fn write_dxf<W: Write>(writer: &mut W, mesh: &IndexedMesh) -> MeshResult<()> {
    let unit = mesh.length_unit();
    let (drawing_unit, code) = unit_code(&DRAWING_UNITS, unit);

    // HEADER section (minimal)
    w(writer, "0")?;
    w(writer, "SECTION")?;
    w(writer, "2")?;
    w(writer, "HEADER")?;
    w(writer, "9")?;
    w(writer, "$INSUNITS")?;
    w(writer, "70")?;
    w(writer, &code.to_string())?;
    w(writer, "0")?;
    w(writer, "ENDSEC")?;

    // ENTITIES section
    w(writer, "0")?;
    w(writer, "SECTION")?;
    w(writer, "2")?;
    w(writer, "ENTITIES")?;

    for (_fid, face) in mesh.faces.iter_enumerated() {
        let [a, b, c] = face
            .vertices
            .map(|id| unit.convert_point(mesh.vertices.mesh_position(id), drawing_unit));

        w(writer, "0")?;
        w(writer, "3DFACE")?;
        w(writer, "8")?;
        w(writer, "0")?; // Layer 0

        // First vertex (group codes 10, 20, 30)
        write_point(writer, 10, 20, 30, a.x, a.y, a.z)?;
        // Second vertex (group codes 11, 21, 31)
        write_point(writer, 11, 21, 31, b.x, b.y, b.z)?;
        // Third vertex (group codes 12, 22, 32)
        write_point(writer, 12, 22, 32, c.x, c.y, c.z)?;
        // Fourth vertex (same as third for triangles)
        write_point(writer, 13, 23, 33, c.x, c.y, c.z)?;
    }

    w(writer, "0")?;
    w(writer, "ENDSEC")?;

    // EOF
    w(writer, "0")?;
    w(writer, "EOF")?;

    Ok(())
}

fn w<W: Write>(writer: &mut W, s: &str) -> MeshResult<()> {
    writeln!(writer, "{s}").map_err(MeshError::Io)
}

fn write_point<W: Write>(
    writer: &mut W,
    gx: u16,
    gy: u16,
    gz: u16,
    x: f64,
    y: f64,
    z: f64,
) -> MeshResult<()> {
    writeln!(writer, "{gx}").map_err(MeshError::Io)?;
    writeln!(writer, "{x}").map_err(MeshError::Io)?;
    writeln!(writer, "{gy}").map_err(MeshError::Io)?;
    writeln!(writer, "{y}").map_err(MeshError::Io)?;
    writeln!(writer, "{gz}").map_err(MeshError::Io)?;
    writeln!(writer, "{z}").map_err(MeshError::Io)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::core::scalar::Point3r;

    #[test]
    fn dxf_contains_3dface() {
        let mut mesh = IndexedMesh::new();
        let v0 = mesh.add_vertex_pos(Point3r::new(0.0, 0.0, 0.0));
        let v1 = mesh.add_vertex_pos(Point3r::new(1.0, 0.0, 0.0));
        let v2 = mesh.add_vertex_pos(Point3r::new(0.0, 1.0, 0.0));
        mesh.add_face(v0, v1, v2);

        let mut buf = Vec::new();
        write_dxf(&mut buf, &mesh).unwrap();

        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("3DFACE"));
        assert!(text.contains("EOF"));
    }
}
