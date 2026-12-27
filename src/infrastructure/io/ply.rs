//! Stanford PLY import and export.
//!
//! Reads vertex positions, normals and polygonal faces from ASCII and binary
//! files of either byte order, following the header's own description of the
//! body. Writes ASCII.

mod header;
mod source;

use hashbrown::HashMap;
use std::io::{BufReader, Read, Write};

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::{RegionId, VertexId};
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::polygon::PolygonTriangulator;
use crate::domain::mesh::IndexedMesh;

use self::header::{Element, Encoding, Header, IntegerType, Layout, ScalarType};
use self::source::{AsciiSource, BinarySource, RecordSource};
use super::parse;

/// Write the ASCII PLY header for an indexed mesh.
///
/// The declared type is the mesh's own: a reader that parses into the declared
/// type would otherwise round `f64` coordinates back to single precision.
fn write_ply_header<W: Write, T: Scalar>(
    writer: &mut W,
    vertex_count: usize,
    face_count: usize,
) -> MeshResult<()> {
    let real = if size_of::<T>() == size_of::<f32>() {
        "float"
    } else {
        "double"
    };
    writeln!(writer, "ply").map_err(MeshError::Io)?;
    writeln!(writer, "format ascii 1.0").map_err(MeshError::Io)?;
    writeln!(writer, "comment exported by gaia").map_err(MeshError::Io)?;
    writeln!(writer, "element vertex {vertex_count}").map_err(MeshError::Io)?;
    writeln!(writer, "property {real} x").map_err(MeshError::Io)?;
    writeln!(writer, "property {real} y").map_err(MeshError::Io)?;
    writeln!(writer, "property {real} z").map_err(MeshError::Io)?;
    writeln!(writer, "property {real} nx").map_err(MeshError::Io)?;
    writeln!(writer, "property {real} ny").map_err(MeshError::Io)?;
    writeln!(writer, "property {real} nz").map_err(MeshError::Io)?;
    writeln!(writer, "element face {face_count}").map_err(MeshError::Io)?;
    writeln!(writer, "property list uchar int vertex_indices").map_err(MeshError::Io)?;
    writeln!(writer, "end_header").map_err(MeshError::Io)?;
    Ok(())
}

/// Write the vertex section and return the contiguous vertex index map.
fn write_ply_vertices<W: Write, T: Scalar>(
    writer: &mut W,
    mesh: &IndexedMesh<T>,
) -> MeshResult<HashMap<VertexId, usize>> {
    let mut id_to_idx = HashMap::with_capacity(mesh.vertex_count());
    for (idx, (vid, vdata)) in mesh.vertices.iter().enumerate() {
        id_to_idx.insert(vid, idx);
        let p = &vdata.position;
        let n = &vdata.normal;
        writeln!(writer, "{} {} {} {} {} {}", p.x, p.y, p.z, n.x, n.y, n.z)
            .map_err(MeshError::Io)?;
    }
    Ok(id_to_idx)
}

/// Write the face section using the previously emitted vertex index map.
fn write_ply_faces<W: Write, T: Scalar>(
    writer: &mut W,
    mesh: &IndexedMesh<T>,
    id_to_idx: &HashMap<VertexId, usize>,
) -> MeshResult<()> {
    for (_fid, face) in mesh.faces.iter_enumerated() {
        let i0 = id_to_idx[&face.vertices[0]];
        let i1 = id_to_idx[&face.vertices[1]];
        let i2 = id_to_idx[&face.vertices[2]];
        writeln!(writer, "3 {i0} {i1} {i2}").map_err(MeshError::Io)?;
    }
    Ok(())
}

// =============================================================================
//  Export
// =============================================================================

/// Write an [`IndexedMesh`] as ASCII PLY.
///
/// Generic over scalar `T`. Each value is written as the shortest decimal that
/// parses back to the same `T`, and the header declares `float` or `double` to
/// match, so no coordinate loses precision at any scale.
///
/// # Units
///
/// PLY does not state a unit. Coordinates are written as stored, in the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if writing the PLY header, vertex records, or
/// face records fails.
pub fn write_ply<W: Write, T: Scalar>(writer: &mut W, mesh: &IndexedMesh<T>) -> MeshResult<()> {
    let vertex_count = mesh.vertex_count();
    let face_count = mesh.face_count();
    write_ply_header::<W, T>(writer, vertex_count, face_count)?;
    let id_to_idx = write_ply_vertices(writer, mesh)?;
    write_ply_faces(writer, mesh, &id_to_idx)?;

    Ok(())
}

// =============================================================================
//  Import
// =============================================================================

/// The vertex properties the reader keeps, in the order [`read_vertices`]
/// gathers them. Any other property is stepped over.
const VERTEX_FIELDS: [&str; 6] = ["x", "y", "z", "nx", "ny", "nz"];

/// Names in use for the list of a face's vertices.
const FACE_LISTS: [&str; 2] = ["vertex_indices", "vertex_index"];

/// Read a PLY file whose coordinates are millimetres.
///
/// This is [`read_ply_in`] with the unit that gaia's primitives are in. PLY does
/// not state one, so name it there if the file is in another.
///
/// # Errors
///
/// The errors of [`read_ply_in`].
pub fn read_ply<R: Read>(reader: R) -> MeshResult<IndexedMesh> {
    read_ply_in(reader, LengthUnit::default())
}

/// Read a PLY file whose coordinates are in `unit`.
///
/// ASCII, little-endian and big-endian files are read. Properties are found by
/// name: `x`, `y`, `z` and, when all three are present, `nx`, `ny`, `nz` of the
/// `vertex` element, and the `vertex_indices` (or `vertex_index`) list of the
/// `face` element. Every other property and element is stepped over by its
/// declared type and count, wherever it stands in the file.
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
/// Vertex `i` of the mesh is vertex `i` of the file. None is left out and none
/// is welded to another, however close they are, so a file written by
/// [`write_ply`] gives back the vertices, normals and faces of its mesh.
///
/// Faces share the vertices they name. A file that repeats a position for every
/// face, or along edges where the normal jumps, therefore holds faces without a
/// common edge.
/// [`reconstruct_mesh`](crate::application::csg::reconstruct::reconstruct_mesh)
/// joins them, as shown at [`read_obj_in`](super::obj::read_obj_in).
///
/// # Strictness
///
/// The header describes the body, so a header this function cannot follow is an
/// error: a missing or unknown `format`, an unknown line or type, a vertex
/// element without `x`, `y` and `z`, or a face element without a vertex list.
///
/// A record that cannot supply what it belongs to is an error rather than a
/// silent omission: a body shorter than the header declares, a face declaring
/// fewer than three vertices, a face naming a vertex the file never declared,
/// and a blank line where a record was expected all fail the read.
///
/// # Errors
/// Returns [`MeshError::Io`] if reading fails, [`MeshError::Other`] for a
/// malformed header or record, and [`MeshError::InvalidCoordinate`] if a
/// position or normal is NaN or infinite.
pub fn read_ply_in<R: Read>(reader: R, unit: LengthUnit) -> MeshResult<IndexedMesh> {
    let mut reader = BufReader::new(reader);
    let header = Header::read(&mut reader)?;
    let mesh = IndexedMesh::with_length_unit(unit);
    match header.encoding {
        Encoding::Ascii => read_body(&header, AsciiSource::new(reader), mesh),
        Encoding::BinaryLittleEndian => {
            read_body(&header, BinarySource::<_, false>::new(reader), mesh)
        }
        Encoding::BinaryBigEndian => read_body(&header, BinarySource::<_, true>::new(reader), mesh),
    }
}

/// Read the elements in file order into the empty `mesh`.
fn read_body<'header, S: RecordSource<'header>>(
    header: &'header Header,
    mut source: S,
    mut mesh: IndexedMesh,
) -> MeshResult<IndexedMesh> {
    let mut has_vertices = false;
    let mut faces = None;
    for element in &header.elements {
        match element.name.as_str() {
            "vertex" if !has_vertices => {
                read_vertices(element, &mut source, &mut mesh)?;
                has_vertices = true;
            }
            // Faces normally follow the vertices and are added as they are
            // read. The format allows them first, and then they have to wait.
            "face" if faces.is_none() => {
                let mut loops = FaceLoops::default();
                read_faces(element, &mut source, |indices| {
                    if has_vertices {
                        loops.add(&mut mesh, indices)
                    } else {
                        loops.defer(indices);
                        Ok(())
                    }
                })?;
                faces = Some(loops);
            }
            "vertex" | "face" => {
                return Err(MeshError::Other(format!(
                    "PLY element {} is declared twice",
                    element.name
                )));
            }
            _ => source.skip_element(element)?,
        }
        // Nothing after the last element of interest needs reading.
        if has_vertices && faces.is_some() {
            break;
        }
    }
    if let Some(mut faces) = faces {
        faces.add_deferred(&mut mesh)?;
    }
    Ok(mesh)
}

/// What to do with one property of a vertex record.
#[derive(Clone, Copy)]
enum VertexColumn {
    /// Keep it as this entry of [`VERTEX_FIELDS`].
    Keep(usize, ScalarType),
    Skip(Layout),
}

/// Add the vertices to `mesh` in file order, so that each has its place in the
/// file as its id.
fn read_vertices<'header, S: RecordSource<'header>>(
    element: &'header Element,
    source: &mut S,
    mesh: &mut IndexedMesh,
) -> MeshResult<()> {
    let mut columns = Vec::with_capacity(element.properties.len());
    let mut present = [false; VERTEX_FIELDS.len()];
    for property in &element.properties {
        let field = VERTEX_FIELDS.iter().position(|name| *name == property.name);
        columns.push(match (field, property.layout) {
            (Some(field), Layout::Scalar(scalar)) => {
                if std::mem::replace(&mut present[field], true) {
                    return Err(MeshError::Other(format!(
                        "PLY vertex property `{}` is declared twice",
                        property.name
                    )));
                }
                VertexColumn::Keep(field, scalar)
            }
            (_, layout) => VertexColumn::Skip(layout),
        });
    }
    if element.count > 0
        && let Some(missing) = present[..3].iter().position(|present| !present)
    {
        return Err(MeshError::Other(format!(
            "PLY vertex element has no scalar property `{}`",
            VERTEX_FIELDS[missing]
        )));
    }
    let has_normals = present[3..] == [true; 3];

    for ordinal in 0..element.count {
        source.begin_record(element)?;
        let mut fields: [f64; VERTEX_FIELDS.len()] = [0.0; VERTEX_FIELDS.len()];
        for column in &columns {
            match *column {
                VertexColumn::Keep(field, scalar) => fields[field] = source.real(scalar)?,
                VertexColumn::Skip(layout) => source.skip_property(layout)?,
            }
        }
        let [x, y, z, nx, ny, nz] = fields;
        let position = parse::finite_point(Point3r::new(x, y, z), ordinal)?;
        let normal = if has_normals {
            parse::finite_vector(Vector3r::new(nx, ny, nz), ordinal)?
        } else {
            Vector3r::zeros()
        };
        mesh.add_vertex_unique_deferred(position, normal);
    }
    Ok(())
}

/// Read each face's vertex list and hand it to `accept`.
fn read_faces<'header, S: RecordSource<'header>>(
    element: &'header Element,
    source: &mut S,
    mut accept: impl FnMut(&[usize]) -> MeshResult<()>,
) -> MeshResult<()> {
    if element.count == 0 {
        return Ok(());
    }
    let mut list: Option<(usize, IntegerType, IntegerType)> = None;
    for (column, property) in element.properties.iter().enumerate() {
        if let Layout::List { count, item } = property.layout
            && FACE_LISTS.contains(&property.name.as_str())
        {
            if list.is_some() {
                return Err(MeshError::Other(
                    "PLY face vertex list is declared twice".to_owned(),
                ));
            }
            list = Some((column, count, item.integer("the PLY face vertex list")?));
        }
    }
    let Some((list_column, count_type, index_type)) = list else {
        return Err(MeshError::Other(
            "PLY face element has no `vertex_indices` list".to_owned(),
        ));
    };

    let mut indices: Vec<usize> = Vec::new();
    for _ in 0..element.count {
        source.begin_record(element)?;
        for (column, property) in element.properties.iter().enumerate() {
            if column != list_column {
                source.skip_property(property.layout)?;
                continue;
            }
            // A face needs three vertices to have any area, so fewer is a
            // malformed record.
            let count = source.unsigned(count_type)?;
            if count < 3 {
                return Err(MeshError::Other(format!(
                    "PLY face declares {count} vertices; at least 3 are required"
                )));
            }
            // `count` is a claim, so the buffer grows only as values arrive.
            indices.clear();
            for _ in 0..count {
                indices.push(source.unsigned(index_type)?);
            }
        }
        accept(&indices)?;
    }
    Ok(())
}

/// Turns vertex lists into mesh faces, keeping the buffers this takes, and the
/// lists that came before the vertices they name.
#[derive(Default)]
struct FaceLoops {
    triangulator: PolygonTriangulator,
    positions: Vec<Point3r>,
    ids: Vec<VertexId>,
    deferred: Vec<usize>,
    /// End of each deferred list in `deferred`.
    deferred_ends: Vec<usize>,
}

impl FaceLoops {
    fn defer(&mut self, indices: &[usize]) {
        self.deferred.extend_from_slice(indices);
        self.deferred_ends.push(self.deferred.len());
    }

    fn add_deferred(&mut self, mesh: &mut IndexedMesh) -> MeshResult<()> {
        let indices = std::mem::take(&mut self.deferred);
        let mut start = 0;
        for end in std::mem::take(&mut self.deferred_ends) {
            self.add(mesh, &indices[start..end])?;
            start = end;
        }
        Ok(())
    }

    fn add(&mut self, mesh: &mut IndexedMesh, indices: &[usize]) -> MeshResult<()> {
        // Resolve every index before touching the mesh, so a face that fails
        // validation cannot leave half its triangles behind.
        self.positions.clear();
        self.ids.clear();
        for &index in indices {
            let id = parse::vertex_id(index, mesh.vertex_count(), "PLY face vertex")?;
            self.ids.push(id);
            self.positions.push(*mesh.vertices.position(id));
        }
        for triangle in self.triangulator.triangulate(&self.positions) {
            let [a, b, c] = triangle.map(|corner| self.ids[corner]);
            mesh.add_face_with_region(a, b, c, RegionId::from_usize(0));
        }
        Ok(())
    }
}

// =============================================================================
//  Fuzz entry point
// =============================================================================

/// Fuzz entry point for PLY parsing.
///
/// Accepts arbitrary bytes and attempts to parse them as PLY. This function
/// must **never panic** — every failure is returned as `Err`. Suitable as the
/// inner body of a `cargo-fuzz` target.
///
/// # Example (in a fuzz target)
/// ```rust,no_run
/// #![no_main]
/// // libfuzzer_sys::fuzz_target!(|data: &[u8]| {
/// //     let _ = gaia::infrastructure::io::ply::fuzz_read_ply(data);
/// // });
/// ```
///
/// # Errors
///
/// Returns the same malformed-record, coordinate-validation, and I/O errors as
/// [`read_ply`].
pub fn fuzz_read_ply(data: &[u8]) -> MeshResult<IndexedMesh> {
    read_ply(std::io::Cursor::new(data))
}

// =============================================================================
//  Tests
// =============================================================================

#[cfg(test)]
mod tests;
