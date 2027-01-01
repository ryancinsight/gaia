//! STL import and export.
//!
//! Supports both ASCII and binary STL formats.

use std::io::{BufRead, BufReader, Read, Write};

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::RegionId;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::mesh::IndexedMesh;
use crate::infrastructure::storage::face_store::{FaceData, FaceStore};
use crate::infrastructure::storage::vertex_pool::VertexPool;

use super::parse;

/// Create or truncate a binary STL file and flush all encoded bytes.
///
/// Uses the stored coordinate unit and the same facets as [`write_stl_binary`].
/// A failure can leave a partial file. No disk synchronization is requested.
///
/// # Errors
///
/// Returns [`MeshError::Io`] on creation, encoding or final flush failure.
///
/// # Panics
///
/// Panics if the triangle count exceeds the binary STL header capacity.
pub fn write_binary_file<T: Scalar>(
    mesh: &IndexedMesh<T>,
    path: &std::path::Path,
) -> MeshResult<()> {
    super::file::write(path, |writer| write_stl_binary(writer, mesh))
}

/// Write an indexed mesh as ASCII STL.
///
/// Generic over the scalar type `T`. Each value is written as the shortest
/// decimal that parses back to the same `T`, so no coordinate loses precision
/// at any scale. A facet without a normal of its own, one that is degenerate
/// by [`triangle_cross`](crate::domain::geometry::normal::triangle_cross), gets
/// `0 0 0`.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if writing any header, facet, or vertex record
/// to `writer` fails.
pub fn write_ascii_stl<W: Write, T: Scalar>(
    writer: &mut W,
    name: &str,
    vertex_pool: &VertexPool<T>,
    face_store: &FaceStore,
) -> MeshResult<()> {
    writeln!(writer, "solid {name}").map_err(MeshError::Io)?;

    for (_, face) in face_store.iter_enumerated() {
        let a = vertex_pool.position(face.vertices[0]);
        let b = vertex_pool.position(face.vertices[1]);
        let c = vertex_pool.position(face.vertices[2]);

        let normal = crate::domain::geometry::normal::triangle_normal(a, b, c)
            .unwrap_or_else(leto::geometry::Vector3::zeros);

        writeln!(
            writer,
            "  facet normal {} {} {}",
            normal.x, normal.y, normal.z
        )
        .map_err(MeshError::Io)?;
        writeln!(writer, "    outer loop").map_err(MeshError::Io)?;
        for p in [&a, &b, &c] {
            writeln!(writer, "      vertex {} {} {}", p.x, p.y, p.z).map_err(MeshError::Io)?;
        }
        writeln!(writer, "    endloop").map_err(MeshError::Io)?;
        writeln!(writer, "  endfacet").map_err(MeshError::Io)?;
    }

    writeln!(writer, "endsolid {name}").map_err(MeshError::Io)?;
    Ok(())
}

/// Write an indexed mesh as binary STL.
///
/// Generic over the scalar type `T`; vertex coordinates and normals are stored
/// as `f32` per the binary STL specification. A degenerate facet gets a zero
/// normal, as in [`write_ascii_stl`].
///
/// # Errors
///
/// Returns [`MeshError::Io`] if writing the header, triangle count, triangle
/// payload, or attribute bytes to `writer` fails.
///
/// # Panics
///
/// Panics if the triangle count exceeds the binary STL `u32` header field.
pub fn write_binary_stl<W: Write, T: Scalar>(
    writer: &mut W,
    vertex_pool: &VertexPool<T>,
    face_store: &FaceStore,
) -> MeshResult<()> {
    // 80-byte header
    let header = [0u8; 80];
    writer.write_all(&header).map_err(MeshError::Io)?;

    // Number of triangles
    let n_triangles = u32::try_from(face_store.len()).expect("triangle count fits in u32");
    writer
        .write_all(&n_triangles.to_le_bytes())
        .map_err(MeshError::Io)?;

    for (_, face) in face_store.iter_enumerated() {
        let a = vertex_pool.position(face.vertices[0]);
        let b = vertex_pool.position(face.vertices[1]);
        let c = vertex_pool.position(face.vertices[2]);

        let normal = crate::domain::geometry::normal::triangle_normal(a, b, c)
            .unwrap_or_else(leto::geometry::Vector3::zeros);

        // Normal (3 × f32) — eunomia's to_f32() is the explicit precision-reduction path
        write_le_float(writer, normal.x.to_f32())?;
        write_le_float(writer, normal.y.to_f32())?;
        write_le_float(writer, normal.z.to_f32())?;

        // Vertices (3 × 3 × f32)
        for p in [&a, &b, &c] {
            write_le_float(writer, p.x.to_f32())?;
            write_le_float(writer, p.y.to_f32())?;
            write_le_float(writer, p.z.to_f32())?;
        }

        // Attribute byte count
        writer
            .write_all(&0u16.to_le_bytes())
            .map_err(MeshError::Io)?;
    }

    Ok(())
}

/// Read an ASCII STL into the vertex pool and face store.
///
/// Keywords are matched without regard to case, `end solid` and `end facet` are
/// read as `endsolid` and `endfacet`, and a file may hold several solids. Lines
/// that begin with any other word are ignored wherever they stand: some
/// exporters add colours or comments, and they carry no geometry. A `vertex`
/// line damaged beyond recognition is still noticed, because its facet is then
/// a vertex short.
///
/// Returns the number of facets read.
///
/// # Strictness
///
/// A facet has exactly three `vertex x y z` records between `facet` and
/// `endfacet`; any other number is an error, because leaving the facet out would open a hole
/// the caller cannot see. ASCII STL has no facet count, so the closing
/// `endsolid` is the only evidence that a file is whole, and text that ends
/// without one is an error too.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if the input cannot be read line-by-line,
/// [`MeshError::Other`] if a facet is malformed, a vertex field is not a valid
/// number, or the input ends early, and [`MeshError::InvalidCoordinate`] if a
/// parsed vertex contains NaN or infinity. The facets before the error have
/// been added.
pub fn read_ascii_stl<R: Read>(
    reader: R,
    vertex_pool: &mut VertexPool,
    face_store: &mut FaceStore,
    region: RegionId,
) -> MeshResult<usize> {
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    let mut count = 0usize;
    let mut verts = [Point3r::new(0.0, 0.0, 0.0); 3];
    // Vertices read so far of the open facet; `None` between facets.
    let mut open_facet: Option<usize> = None;
    let mut complete = false;
    // Position of the next `vertex` record in the file, so a non-finite
    // coordinate is reported against the file rather than against a mesh id
    // that welding has not assigned yet.
    let mut ordinal = 0usize;

    // `count` is the zero-based number of the facet being read.
    let malformed =
        |count: usize, defect: &str| MeshError::Other(format!("ASCII STL facet {count} {defect}"));

    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(MeshError::Io)? == 0 {
            break;
        }
        let mut fields = line.split_whitespace();
        let Some(keyword) = fields.next() else {
            continue;
        };
        // `end solid` and `end facet` are in use beside the single words.
        let closed = if keyword.eq_ignore_ascii_case("end") {
            fields.next()
        } else {
            None
        };
        let is = |name: &str| match (closed, name.strip_prefix("end")) {
            (Some(closed), Some(name)) => closed.eq_ignore_ascii_case(name),
            _ => keyword.eq_ignore_ascii_case(name),
        };

        if is("vertex") {
            let Some(filled) = open_facet.as_mut() else {
                return Err(MeshError::Other(format!(
                    "ASCII STL vertex {ordinal} is outside a facet"
                )));
            };
            let Some(vert) = verts.get_mut(*filled) else {
                return Err(malformed(count, "has more than 3 vertices"));
            };
            let (coordinates, found) = parse::leading_three(fields);
            if found != 3 {
                return Err(malformed(
                    count,
                    &format!("has a vertex with {found} coordinates; 3 are required"),
                ));
            }
            *vert = parse::parse_point(coordinates, ordinal)?;
            *filled += 1;
            ordinal += 1;
        } else if is("endfacet") {
            match open_facet.take() {
                Some(3) => {}
                Some(filled) => {
                    return Err(malformed(
                        count,
                        &format!("has {filled} vertices; 3 are required"),
                    ))
                }
                None => return Err(malformed(count, "ends without having begun")),
            }
            push_facet(verts, region, vertex_pool, face_store);
            count += 1;
        } else if is("facet") || is("solid") || is("endsolid") {
            if open_facet.is_some() {
                return Err(malformed(count, "has no `endfacet`"));
            }
            complete = is("endsolid");
            if is("facet") {
                open_facet = Some(0);
            }
        }
    }

    if !complete {
        return Err(MeshError::Other(
            "ASCII STL has no closing `endsolid`: the input is truncated or not an STL".to_owned(),
        ));
    }
    Ok(count)
}

/// Add one facet. A vertex takes its normal from the first of its facets that
/// has one, which is not a degenerate facet that happens to come before.
fn push_facet(
    corners: [Point3r; 3],
    region: RegionId,
    vertex_pool: &mut VertexPool,
    face_store: &mut FaceStore,
) {
    let none = Vector3r::zeros();
    let [a, b, c] = &corners;
    let normal = crate::domain::geometry::normal::triangle_normal(a, b, c).unwrap_or(none);
    let vertices = corners.map(|corner| {
        let vertex = vertex_pool.insert_or_weld(corner, normal);
        if *vertex_pool.normal(vertex) == none {
            vertex_pool.set_normal(vertex, normal);
        }
        vertex
    });
    face_store.push(FaceData { vertices, region });
}

/// Write a single f32 in little-endian.
fn write_le_float<W: Write>(w: &mut W, v: f32) -> MeshResult<()> {
    w.write_all(&v.to_le_bytes()).map_err(MeshError::Io)
}

// =============================================================================
//  Low-level binary STL reader (to VertexPool + FaceStore)
// =============================================================================

/// Read a binary STL into the vertex pool and face store.
///
/// Binary STL format: 80-byte header, u32 triangle count, then for each
/// triangle: 12-byte normal, 3 × 12-byte vertices, 2-byte attribute count.
/// Vertex normals are recomputed from face geometry rather than read from the
/// file (the spec does not require them to be correct).
///
/// # Errors
///
/// Returns [`MeshError::Io`] if the binary records cannot be read,
/// or [`MeshError::InvalidCoordinate`] if any decoded vertex coordinate is NaN
/// or infinite.
pub fn read_binary_stl<R: Read>(
    reader: R,
    vertex_pool: &mut VertexPool,
    face_store: &mut FaceStore,
    region: RegionId,
) -> MeshResult<usize> {
    let mut buffered_reader = BufReader::new(reader);
    let mut header = [0u8; 80];
    buffered_reader
        .read_exact(&mut header)
        .map_err(MeshError::Io)?;
    let mut count_bytes = [0u8; 4];
    buffered_reader
        .read_exact(&mut count_bytes)
        .map_err(MeshError::Io)?;
    let triangle_count = u32::from_le_bytes(count_bytes) as usize;

    for triangle in 0..triangle_count {
        // Skip the stored normal (12 bytes) — we recompute it.
        let mut skip = [0u8; 12];
        buffered_reader
            .read_exact(&mut skip)
            .map_err(MeshError::Io)?;

        let mut verts = [Point3r::new(0.0, 0.0, 0.0); 3];
        for (index, vert) in verts.iter_mut().enumerate() {
            let mut vbuf = [0u8; 12];
            buffered_reader
                .read_exact(&mut vbuf)
                .map_err(MeshError::Io)?;
            let x_coord = f64::from(f32::from_le_bytes([vbuf[0], vbuf[1], vbuf[2], vbuf[3]]));
            let y_coord = f64::from(f32::from_le_bytes([vbuf[4], vbuf[5], vbuf[6], vbuf[7]]));
            let z_coord = f64::from(f32::from_le_bytes([vbuf[8], vbuf[9], vbuf[10], vbuf[11]]));
            // `f32::from_le_bytes` accepts every bit pattern, so the NaN and
            // infinity encodings are reachable from a well-formed 50-byte
            // record; the ordinal is this vertex's position in the file.
            *vert = parse::finite_point(
                Point3r::new(x_coord, y_coord, z_coord),
                triangle.saturating_mul(3).saturating_add(index),
            )?;
        }
        // Skip attribute byte count (2 bytes).
        let mut attr = [0u8; 2];
        buffered_reader
            .read_exact(&mut attr)
            .map_err(MeshError::Io)?;

        push_facet(verts, region, vertex_pool, face_store);
    }
    Ok(triangle_count)
}

// =============================================================================
//  High-level IndexedMesh helpers
// =============================================================================

/// The two encodings of an STL file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StlFormat {
    /// Text: `solid`, facets, `endsolid`.
    Ascii,
    /// An 80-byte header, a triangle count, and 50 bytes per triangle.
    Binary,
}

impl StlFormat {
    /// Classify a whole STL file by the binary record-size invariant,
    /// `file_bytes == 84 + triangle_count * 50`.
    ///
    /// The header text decides nothing: many CAD exporters begin the binary
    /// header with `solid`, the word that opens an ASCII file.
    #[must_use]
    pub fn detect(data: &[u8]) -> Self {
        let is_binary = data.len() >= 84
            && data.len()
                == 84 + u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize * 50;
        if is_binary {
            Self::Binary
        } else {
            Self::Ascii
        }
    }
}

/// Read an STL file (auto-detecting ASCII vs binary) into a new [`IndexedMesh`].
///
/// Reads the input to its end and hands it to [`read_stl_bytes`].
///
/// # Errors
///
/// Returns [`MeshError::Io`] if reading fails, and otherwise the errors of
/// [`read_stl_bytes`].
pub fn read_stl<R: Read>(mut reader: R) -> MeshResult<IndexedMesh> {
    let mut data = Vec::new();
    reader.read_to_end(&mut data).map_err(MeshError::Io)?;
    read_stl_bytes(&data)
}

/// Read a whole STL file already in memory into a new [`IndexedMesh`].
///
/// The format is that of [`StlFormat::detect`], and anything that is not binary
/// is attempted as ASCII. All faces are tagged with `RegionId(0)` (wall).
///
/// The mesh is in millimetres, and so is the weld distance of 1e-4. To read a
/// file in another unit, hand [`read_binary_stl`] or [`read_ascii_stl`] a pool
/// that is in it (`VertexPool::convert_to_length_unit`).
///
/// # Errors
///
/// Returns the same read or coordinate-validation errors as
/// [`read_binary_stl`] or [`read_ascii_stl`], depending on the detected format.
pub fn read_stl_bytes(data: &[u8]) -> MeshResult<IndexedMesh> {
    let region = RegionId::from_usize(0);
    let mut mesh = IndexedMesh::new();
    let read = match StlFormat::detect(data) {
        StlFormat::Binary => read_binary_stl,
        StlFormat::Ascii => read_ascii_stl,
    };
    read(data, &mut mesh.vertices, &mut mesh.faces, region)?;
    Ok(mesh)
}

/// Write an [`IndexedMesh`] as ASCII STL (convenience wrapper).
///
/// Generic over scalar `T`; existing callers with `IndexedMesh<f64>` are unchanged.
///
/// # Units
///
/// STL does not state a unit. Coordinates are written as stored, in the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if emitting the ASCII STL stream fails.
pub fn write_stl_ascii<W: Write, T: Scalar>(
    writer: &mut W,
    name: &str,
    mesh: &IndexedMesh<T>,
) -> MeshResult<()> {
    write_ascii_stl(writer, name, &mesh.vertices, &mesh.faces)
}

/// Write an [`IndexedMesh`] as binary STL (convenience wrapper).
///
/// Generic over scalar `T`; existing callers with `IndexedMesh<f64>` are unchanged.
///
/// # Units
///
/// STL does not state a unit. Coordinates are written as stored, in the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if emitting the binary STL stream fails.
pub fn write_stl_binary<W: Write, T: Scalar>(
    writer: &mut W,
    mesh: &IndexedMesh<T>,
) -> MeshResult<()> {
    write_binary_stl(writer, &mesh.vertices, &mesh.faces)
}

// =============================================================================
//  Fuzz entry point
// =============================================================================

/// Fuzz entry point for STL parsing.
///
/// Accepts arbitrary bytes and attempts to parse them as STL.  This function
/// must **never panic** — all errors are returned as `Err`.  Suitable as the
/// inner body of a `cargo-fuzz` target.
///
/// # Example (in a fuzz target)
/// ```rust,no_run
/// #![no_main]
/// // libfuzzer_sys::fuzz_target!(|data: &[u8]| {
/// //     let _ = gaia::infrastructure::io::stl::fuzz_read_stl(data);
/// // });
/// ```
///
/// # Errors
///
/// Returns the same parse and coordinate-validation errors as [`read_stl`].
pub fn fuzz_read_stl(data: &[u8]) -> MeshResult<IndexedMesh> {
    read_stl(std::io::Cursor::new(data))
}

#[cfg(test)]
#[path = "tests_stl.rs"]
mod tests;
