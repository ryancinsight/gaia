//! STL import and export.
//!
//! Supports both ASCII and binary STL formats.

use std::io::{BufReader, Read, Seek, Write};

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::RegionId;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::mesh::IndexedMesh;
use crate::infrastructure::storage::face_store::{FaceData, FaceStore};
use crate::infrastructure::storage::vertex_pool::VertexPool;

pub mod facet;
pub mod loss;
use facet::Facet;

fn facets<'a, T: Scalar>(
    pool: &'a VertexPool<T>,
    faces: &'a FaceStore,
) -> impl Iterator<Item = MeshResult<Facet<T>>> + 'a {
    faces.iter().map(|face| {
        if face.vertices.iter().any(|v| v.as_usize() >= pool.len()) {
            return Err(MeshError::Other(
                "STL face references an absent vertex".into(),
            ));
        }
        let [a, b, c] = face.vertices.map(|v| pool.position(v));
        let n = crate::domain::geometry::normal::triangle_normal(a, b, c)
            .unwrap_or_else(leto::geometry::Vector3::zeros);
        Ok(Facet {
            normal: [n.x, n.y, n.z],
            vertices: [a, b, c].map(|p| [p.x, p.y, p.z]),
            attribute: 0,
        })
    })
}

/// Create or truncate a binary STL file and flush all encoded bytes.
///
/// Uses the stored coordinate unit and the same facets as [`write_stl_binary`].
/// A failure can leave a partial file. No disk synchronization is requested.
///
/// # Errors
///
/// Returns [`MeshError::Io`] on creation, encoding or final flush failure.
///
/// Invalid geometry or excessive counts return an error.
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
    facet::write_ascii(writer, name, facets(vertex_pool, face_store))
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
/// Invalid geometry or excessive counts return an error.
pub fn write_binary_stl<W: Write, T: Scalar>(
    writer: &mut W,
    vertex_pool: &VertexPool<T>,
    face_store: &FaceStore,
) -> MeshResult<()> {
    facet::write_binary(
        writer,
        &[0; 80],
        face_store.len(),
        facets(vertex_pool, face_store).map(|f| {
            let f = f?;
            Ok(Facet {
                normal: f.normal.map(eunomia::FloatElement::to_f32),
                vertices: f.vertices.map(|p| p.map(eunomia::FloatElement::to_f32)),
                attribute: 0,
            })
        }),
    )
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
    facet::read_ascii(
        &mut BufReader::new(reader),
        facet::Ascii::Geometry,
        |f: Facet<f64>| {
            push_facet(
                f.vertices.map(|[x, y, z]| Point3r::new(x, y, z)),
                region,
                vertex_pool,
                face_store,
            )
        },
    )
}

/// Add one facet. A vertex takes its normal from the first of its facets that
/// has one, which is not a degenerate facet that happens to come before.
fn push_facet(
    corners: [Point3r; 3],
    region: RegionId,
    vertex_pool: &mut VertexPool,
    face_store: &mut FaceStore,
) -> MeshResult<()> {
    if vertex_pool.len() > u32::MAX as usize - 3 || face_store.len() >= u32::MAX as usize {
        return Err(MeshError::Other("STL exceeds mesh index capacity".into()));
    }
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
    Ok(())
}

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
    let mut input = BufReader::new(reader);
    let count = facet::read_header(&mut input)?;
    append_records(&mut input, count, vertex_pool, face_store, region)?;
    Ok(count as usize)
}

// =============================================================================
//  High-level IndexedMesh helpers
// =============================================================================

fn append_records(
    input: &mut impl std::io::BufRead,
    count: u32,
    pool: &mut VertexPool,
    faces: &mut FaceStore,
    region: RegionId,
) -> MeshResult<usize> {
    let mut words = 0usize;
    facet::read_buffered_records(input, count, |f| {
        words += usize::from(f.attribute != 0);
        push_facet(
            f.vertices
                .map(|[x, y, z]| Point3r::new(x.into(), y.into(), z.into())),
            region,
            pool,
            faces,
        )
    })?;
    Ok(words)
}

/// Read a seekable whole file without retaining the encoded bytes.
/// Uses the same exact-length detection as [`StlFormat::detect`].
///
/// # Errors
/// Returns seek, read and mesh validation failures.
pub fn read_stl_seekable(input: impl Read + Seek) -> MeshResult<IndexedMesh> {
    loss::read(input, loss::Policy::Report).map(|(mesh, _)| mesh)
}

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
        if facet::binary_count(data, data.len() as u64).is_some() {
            Self::Binary
        } else {
            Self::Ascii
        }
    }
}

/// Read an STL file (auto-detecting ASCII vs binary) into a new [`IndexedMesh`].
///
/// Buffers non-seekable input for exact detection. Prefer [`read_stl_seekable`] for files.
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
    read_stl_bytes(data)
}

#[cfg(test)]
#[path = "tests_stl.rs"]
mod tests;
