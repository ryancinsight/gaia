//! Wavefront OBJ import and export.
//!
//! Reads vertex positions, normals and polygonal faces; writes triangles.

use hashbrown::HashMap;
use std::io::{BufRead, BufReader, Read, Write};

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::{RegionId, VertexId};
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::polygon::PolygonTriangulator;
use crate::domain::mesh::indexed::uv::UvAtlasLayout;
use crate::domain::mesh::IndexedMesh;

use super::parse;

// =============================================================================
//  Export
// =============================================================================

/// Write an [`IndexedMesh`] as Wavefront OBJ.
///
/// Generic over scalar `T`. Each value is written as the shortest decimal that
/// parses back to the same `T`, so no coordinate loses precision at any scale.
///
/// Emits `v` (position), `vn` (normal), and `f` (face) records.
/// OBJ uses 1-based indexing.
///
/// # Units
///
/// OBJ does not state a unit. Coordinates are written as stored, in the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if writing any OBJ record to `writer` fails.
pub fn write_obj<W: Write, T: Scalar>(writer: &mut W, mesh: &IndexedMesh<T>) -> MeshResult<()> {
    writeln!(writer, "# OBJ exported by gaia").map_err(MeshError::Io)?;

    // Build a contiguous index map: VertexId -> 0-based index.
    let mut id_to_idx: HashMap<VertexId, usize> = HashMap::with_capacity(mesh.vertex_count());

    // Emit vertices and normals in insertion order.
    for (idx, (vid, vdata)) in mesh.vertices.iter().enumerate() {
        id_to_idx.insert(vid, idx);
        let p = &vdata.position;
        writeln!(writer, "v {} {} {}", p.x, p.y, p.z).map_err(MeshError::Io)?;
    }

    for (_vid, vdata) in mesh.vertices.iter() {
        let n = &vdata.normal;
        writeln!(writer, "vn {} {} {}", n.x, n.y, n.z).map_err(MeshError::Io)?;
    }

    // Emit faces (1-indexed).
    for (_fid, face) in mesh.faces.iter_enumerated() {
        let i0 = id_to_idx[&face.vertices[0]] + 1;
        let i1 = id_to_idx[&face.vertices[1]] + 1;
        let i2 = id_to_idx[&face.vertices[2]] + 1;
        writeln!(writer, "f {i0}//{i0} {i1}//{i1} {i2}//{i2}").map_err(MeshError::Io)?;
    }

    Ok(())
}

/// Write an [`IndexedMesh`] with UV texture coordinates (`v`, `vt`, `vn`, and
/// `f v/vt/vn`) as Wavefront OBJ.
///
/// Optionally emits `mtllib <mtl_file>` and `usemtl <material_name>` header
/// lines referencing an accompanying material file.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if writing fails, or [`MeshError::Other`] if
/// `uv.face_uvs.len()` does not match `mesh.face_count()` or any UV index is
/// out of range.
pub fn write_obj_with_uv<W: Write, T: Scalar>(
    writer: &mut W,
    mesh: &IndexedMesh<T>,
    uv: &UvAtlasLayout,
    mtl_file: Option<&str>,
    material_name: Option<&str>,
) -> MeshResult<()> {
    if uv.face_uvs.len() != mesh.face_count() {
        return Err(MeshError::Other(format!(
            "UV face count ({}) does not match mesh face count ({})",
            uv.face_uvs.len(),
            mesh.face_count()
        )));
    }
    writeln!(writer, "# OBJ with UVs exported by gaia").map_err(MeshError::Io)?;
    if let Some(mtl) = mtl_file {
        writeln!(writer, "mtllib {mtl}").map_err(MeshError::Io)?;
    }
    if let Some(name) = material_name {
        writeln!(writer, "usemtl {name}").map_err(MeshError::Io)?;
    }

    let mut id_to_idx: HashMap<VertexId, usize> = HashMap::with_capacity(mesh.vertex_count());
    for (idx, (vid, vdata)) in mesh.vertices.iter().enumerate() {
        id_to_idx.insert(vid, idx);
        let p = &vdata.position;
        writeln!(writer, "v {} {} {}", p.x, p.y, p.z).map_err(MeshError::Io)?;
    }
    for &[u, v] in &uv.uvs {
        writeln!(writer, "vt {u:.6} {v:.6}").map_err(MeshError::Io)?;
    }
    for (_vid, vdata) in mesh.vertices.iter() {
        let n = &vdata.normal;
        writeln!(writer, "vn {} {} {}", n.x, n.y, n.z).map_err(MeshError::Io)?;
    }
    let uv_len = uv.uvs.len();
    for (fi, (_fid, face)) in mesh.faces.iter_enumerated().enumerate() {
        let v0 = id_to_idx[&face.vertices[0]] + 1;
        let v1 = id_to_idx[&face.vertices[1]] + 1;
        let v2 = id_to_idx[&face.vertices[2]] + 1;
        let [t0, t1, t2] = uv.face_uvs[fi];
        if t0 >= uv_len || t1 >= uv_len || t2 >= uv_len {
            return Err(MeshError::Other(format!(
                "UV index out of range on face {fi} (uv count: {uv_len})"
            )));
        }
        let (t0, t1, t2) = (t0 + 1, t1 + 1, t2 + 1);
        writeln!(writer, "f {v0}/{t0}/{v0} {v1}/{t1}/{v1} {v2}/{t2}/{v2}")
            .map_err(MeshError::Io)?;
    }
    Ok(())
}

// =============================================================================
//  Import
// =============================================================================

/// Read a Wavefront OBJ file whose coordinates are millimetres.
///
/// This is [`read_obj_in`] with the unit that gaia's primitives are in. OBJ does
/// not state one, so name it there if the file is in another.
///
/// # Errors
///
/// The errors of [`read_obj_in`].
pub fn read_obj<R: Read>(reader: R) -> MeshResult<IndexedMesh> {
    read_obj_in(reader, LengthUnit::default())
}

/// Read a Wavefront OBJ file whose coordinates are in `unit`.
///
/// Supports `v`, `vn`, and `f` records. Face specifications may be:
/// - `f v1 v2 v3` (position only)
/// - `f v1//vn1 v2//vn2 v3//vn3` (position + normal)
/// - `f v1/vt1/vn1 ...` (position + texcoord + normal, texcoord ignored)
///
/// An index may be negative, counting back from the last `v` or `vn` record
/// before the face: `-1` is the most recent one.
///
/// A face with more than three vertices is cut into triangles that cover the
/// polygon exactly, convex or not, and are wound the same way. A polygon that
/// crosses itself has no such covering; the triangles then keep its outline and
/// its vector area. The cost is `O(n log n)` in the size of the face either way.
///
/// The coordinates are taken as they stand, and `unit` is the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh.
///
/// # Vertices
///
/// Vertex `i` of the mesh is the `i`-th `v` record of the file. None is left
/// out and none is welded to another, however close they are, so a file
/// written by [`write_obj`] gives back the vertices and faces of its mesh. The
/// normal of a vertex is the first one a face names for it that is not zero;
/// a file ties normals to vertices in faces only.
///
/// Faces share the vertices they name. A file that repeats a position for every
/// face, as one converted from STL does, therefore holds faces without a common
/// edge. [`reconstruct_mesh`](crate::application::csg::reconstruct::reconstruct_mesh)
/// joins them:
///
/// ```
/// use aequitas::systems::si::units::Meter;
/// use gaia::application::csg::reconstruct::reconstruct_mesh;
/// use gaia::infrastructure::io::obj::read_obj_in;
/// use gaia::LengthUnit;
///
/// // Two triangles of a square of 50 µm, with corners of their own.
/// let file = "v 0 0 0\nv 5e-5 0 0\nv 5e-5 5e-5 0\n\
///             v 0 0 0\nv 5e-5 5e-5 0\nv 0 5e-5 0\n\
///             f 1 2 3\nf 4 5 6\n";
/// let soup = read_obj_in(file.as_bytes(), LengthUnit::of::<Meter>()).unwrap();
/// assert_eq!(soup.vertex_count(), 6);
///
/// let joined = reconstruct_mesh(soup.faces.as_slice(), &soup.vertices);
/// assert_eq!((joined.vertex_count(), joined.face_count()), (4, 2));
/// ```
///
/// # Strictness
///
/// A record whose keyword this function understands must be well-formed;
/// only records it does not model are skipped. A face with fewer than three
/// vertices, a face naming a position or normal the file has not declared, and
/// a `v`/`vn` record with too few fields are all errors rather than silent
/// omissions. Dropping a `v` record silently would be worse than failing: it
/// shifts every later position index, so faces would resolve to the *wrong*
/// vertices rather than to none.
///
/// A face that names no normal is well-formed, and its vertices get a zero
/// normal.
///
/// # Errors
/// Returns [`MeshError::Io`] if reading fails, [`MeshError::Other`] if a record
/// is malformed, and [`MeshError::InvalidCoordinate`] if a position or normal
/// is NaN or infinite.
pub fn read_obj_in<R: Read>(reader: R, unit: LengthUnit) -> MeshResult<IndexedMesh> {
    let mut reader = BufReader::new(reader);
    let mut normals: Vec<Vector3r> = Vec::new();
    let mut mesh = IndexedMesh::with_length_unit(unit);
    let region = RegionId::from_usize(0);

    // Buffers reused by every record.
    let mut line = String::new();
    let mut face_positions: Vec<Point3r> = Vec::new();
    let mut ids: Vec<VertexId> = Vec::new();
    let mut triangulator = PolygonTriangulator::default();

    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(MeshError::Io)? == 0 {
            break;
        }
        let mut fields = line.split_whitespace();
        match fields.next() {
            Some("v") => {
                let position = parse::parse_point(three_fields("v", fields)?, mesh.vertex_count())?;
                mesh.add_vertex_unique_deferred(position, Vector3r::zeros());
            }
            // A normal is finite-checked on the same terms as a position:
            // `parse_real` accepts `nan` and `inf`, and a non-finite normal
            // is stored per vertex just as a non-finite position is.
            Some("vn") => normals.push(parse::parse_normal(
                three_fields("vn", fields)?,
                normals.len(),
            )?),
            Some("f") => {
                face_positions.clear();
                ids.clear();
                for corner in fields {
                    let (id, normal) = parse_face_vertex(corner, mesh.vertex_count(), &normals)?;
                    if let Some(normal) = normal
                        && *mesh.vertices.normal(id) == Vector3r::zeros()
                    {
                        mesh.vertices.set_normal(id, normal);
                    }
                    ids.push(id);
                    face_positions.push(*mesh.vertices.position(id));
                }
                if ids.len() < 3 {
                    return Err(MeshError::Other(format!(
                        "OBJ face has {} vertices; at least 3 are required",
                        ids.len()
                    )));
                }
                for triangle in triangulator.triangulate(&face_positions) {
                    let [a, b, c] = triangle.map(|corner| ids[corner]);
                    mesh.add_face_with_region(a, b, c, region);
                }
            }
            // Records this importer does not model carry no geometry it
            // claims to read: vt, mtllib, usemtl, o, g, s, l, p, vp, ...
            // Comments and blank lines carry none at all.
            _ => {}
        }
    }

    Ok(mesh)
}

/// The first three fields after a record's keyword. A fourth (`w`) or a vertex
/// colour may follow.
fn three_fields<'a>(
    keyword: &str,
    fields: impl Iterator<Item = &'a str>,
) -> MeshResult<[&'a str; 3]> {
    let (leading, count) = parse::leading_three(fields);
    if count < 3 {
        return Err(MeshError::Other(format!(
            "OBJ `{keyword}` record has {} fields; 4 are required",
            count + 1
        )));
    }
    Ok(leading)
}

// =============================================================================
//  Fuzz entry point
// =============================================================================

/// Fuzz entry point for OBJ parsing.
///
/// Accepts arbitrary bytes and attempts to parse them as OBJ. This function
/// must **never panic** — every failure is returned as `Err`. Suitable as the
/// inner body of a `cargo-fuzz` target.
///
/// # Example (in a fuzz target)
/// ```rust,no_run
/// #![no_main]
/// // libfuzzer_sys::fuzz_target!(|data: &[u8]| {
/// //     let _ = gaia::infrastructure::io::obj::fuzz_read_obj(data);
/// // });
/// ```
///
/// # Errors
///
/// Returns the same malformed-record, coordinate-validation, and I/O errors as
/// [`read_obj`].
pub fn fuzz_read_obj(data: &[u8]) -> MeshResult<IndexedMesh> {
    read_obj(std::io::Cursor::new(data))
}

/// Resolve a face vertex like `v`, `v/vt`, `v//vn`, or `v/vt/vn` against the
/// `vertices` positions and the normals read so far.
///
/// # Errors
/// Returns [`MeshError::Other`] if the specification has more than the three
/// slash-separated fields OBJ defines, or if an index is not a nonzero integer
/// naming a declared record.
fn parse_face_vertex(
    corner: &str,
    vertices: usize,
    normals: &[Vector3r],
) -> MeshResult<(VertexId, Option<Vector3r>)> {
    let mut fields = corner.split('/');
    let position = fields.next().unwrap_or_default();
    let normal = fields.nth(1).filter(|normal| !normal.is_empty());
    if fields.next().is_some() {
        return Err(MeshError::Other(format!(
            "invalid face vertex: {corner} (at most 3 slash-separated fields)"
        )));
    }
    let vertex = resolve_index(vertices, position, "OBJ face vertex position")?;
    let normal = match normal {
        Some(index) => {
            let index = resolve_index(normals.len(), index, "OBJ face vertex normal")?;
            Some(normals[index])
        }
        None => None,
    };
    Ok((VertexId::from_usize(vertex), normal))
}

/// The offset an OBJ index names among `declared` records: `1` is the first,
/// `-1` the last.
///
/// `declared` counts the records before the face, which is what a negative
/// index counts back from.
fn resolve_index(declared: usize, index: &str, what: &str) -> MeshResult<usize> {
    // Wide enough for any index a file could mean, whichever its sign.
    let number: i128 = index
        .parse()
        .map_err(|_| MeshError::Other(format!("{what} index is not an integer: {index:?}")))?;
    let offset = match number {
        0 => {
            return Err(MeshError::Other(format!(
                "{what} index 0 is invalid: OBJ counts from 1"
            )))
        }
        1.. => usize::try_from(number - 1).ok(),
        ..0 => usize::try_from(number.unsigned_abs())
            .ok()
            .and_then(|back| declared.checked_sub(back)),
    };
    offset.filter(|&offset| offset < declared).ok_or_else(|| {
        MeshError::Other(format!(
            "{what} index {index} is out of range ({declared} declared)"
        ))
    })
}

// =============================================================================
//  Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::assert_rejects;

    #[test]
    fn obj_round_trip() {
        let mut mesh = IndexedMesh::new();
        let v0 = mesh.add_vertex_pos(Point3r::new(0.0, 0.0, 0.0));
        let v1 = mesh.add_vertex_pos(Point3r::new(1.0, 0.0, 0.0));
        let v2 = mesh.add_vertex_pos(Point3r::new(0.0, 1.0, 0.0));
        mesh.add_face(v0, v1, v2);

        let mut buf = Vec::new();
        write_obj(&mut buf, &mesh).unwrap();

        let mesh2 = read_obj(std::io::Cursor::new(&buf)).unwrap();
        assert_eq!(mesh2.vertex_count(), 3);
        assert_eq!(mesh2.face_count(), 1);
    }

    #[test]
    fn obj_with_uv_round_trips_and_validates_counts() {
        use crate::domain::geometry::primitives::{Cube, PrimitiveMesh};
        use crate::domain::mesh::indexed::uv::{parameterize_mesh_uv, UvAtlasConfig};

        let cube = Cube::centred(4.0).build().unwrap();
        let uv = parameterize_mesh_uv(&cube, UvAtlasConfig::default());
        let mut buf = Vec::new();
        write_obj_with_uv(&mut buf, &cube, &uv, Some("cube.mtl"), Some("mat0")).unwrap();
        let text = String::from_utf8(buf.clone()).unwrap();
        assert!(text.contains("mtllib cube.mtl"));
        assert!(text.contains("usemtl mat0"));
        assert!(text.contains("\nvt "));
        assert!(text.contains("\nf "));

        let parsed = read_obj(std::io::Cursor::new(&buf)).unwrap();
        assert_eq!(parsed.vertex_count(), cube.vertex_count());
        assert_eq!(parsed.face_count(), cube.face_count());

        let mut bad_uv = uv;
        bad_uv.face_uvs.pop();
        assert_rejects(
            &write_obj_with_uv(&mut Vec::new(), &cube, &bad_uv, None, None),
            "does not match mesh face count",
        );
    }

    #[test]
    fn obj_quad_fan_triangulated() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
        let mesh = read_obj(std::io::Cursor::new(&obj[..])).unwrap();
        // A quad should produce 2 triangles via fan triangulation.
        assert_eq!(mesh.face_count(), 2);
    }

    // ── Malformed input is an error, never a panic ────────────────────────

    /// Regression: the position index was read with `positions[pi]`, so a face
    /// naming a position the file never declared panicked on file-controlled
    /// input.
    #[test]
    fn obj_out_of_range_position_index_is_an_error() {
        for face in ["f 9999 1 2", "f 1 2 18446744073709551615", "f 4 1 2"] {
            let obj = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\n{face}\n");
            assert_rejects(
                &read_obj(std::io::Cursor::new(obj.as_bytes())),
                "out of range",
            );
        }
    }

    /// Regression: this used to fall through to the "unsupported record" arm,
    /// so the face disappeared from the mesh without a word.
    #[test]
    fn obj_face_with_too_few_vertices_is_an_error() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n";
        assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "at least 3");
    }

    /// A dropped `v` record shifts every later position index, so faces would
    /// resolve to the *wrong* vertices rather than to none.
    #[test]
    fn obj_short_vertex_record_is_an_error() {
        let obj = b"v 0 0 0\nv 1 0\nv 0 1 0\nf 1 2 3\n";
        assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "4 are required");
    }

    /// `f64`'s parser accepts these spellings, so the syntax check alone let a
    /// non-finite coordinate into the mesh.
    #[test]
    fn obj_non_finite_position_is_an_error() {
        for spelling in ["nan", "inf", "-inf"] {
            let obj = format!("v {spelling} 0 0\n");
            assert_rejects(
                &read_obj(std::io::Cursor::new(obj.as_bytes())),
                "invalid coordinate at vertex 0",
            );
        }
    }

    /// `parse_real` accepts `nan` and `inf`, and a non-finite normal
    /// is stored per vertex exactly as a non-finite position is, so the
    /// position check alone left this open.
    #[test]
    fn obj_non_finite_normal_is_an_error() {
        for spelling in ["nan", "inf", "-inf"] {
            let obj = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn {spelling} 0 0\nf 1//1 2//1 3//1\n");
            assert_rejects(
                &read_obj(std::io::Cursor::new(obj.as_bytes())),
                "invalid coordinate at vertex 0",
            );
        }
    }

    /// A face may leave normals out, but one it names must exist, exactly as a
    /// position must. This used to be read as a zero normal, which made a
    /// damaged file indistinguishable from one without normals.
    #[test]
    fn obj_out_of_range_normal_index_is_an_error() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//99 2//99 3//99\n";
        assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "out of range");
    }

    #[test]
    fn obj_over_specified_face_vertex_is_an_error() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/2/3/4 2 3\n";
        assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "slash-separated");
    }

    /// Only records the importer does not model are skipped.
    #[test]
    fn obj_unmodelled_records_are_still_skipped() {
        let obj = b"mtllib x.mtl\no thing\ng grp\ns 1\nusemtl m\nv 0 0 0\n\
                    v 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let mesh = read_obj(std::io::Cursor::new(&obj[..])).unwrap();
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.vertex_count(), 3);
    }

    /// The fuzz entry point's contract: arbitrary bytes, no panic.
    #[test]
    fn fuzz_read_obj_never_panics_on_adversarial_input() {
        let inputs: &[&[u8]] = &[
            b"",
            b"\n\n\n",
            b"v",
            b"f",
            b"v 0 0 0\nf 1 1 1\n",
            b"v nan nan nan\nf 1 1 1\n",
            b"v 0 0 0\nf 1/2/3/4 1 1\n",
            b"v 0 0 0\nf -1 -2 -3\n",
            b"v 0 0 0\nf 0 0 0\n",
            b"v 1e400 0 0\nf 1 1 1\n",
        ];
        for input in inputs {
            let _ = fuzz_read_obj(input);
        }
    }
}
