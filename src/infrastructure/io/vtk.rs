//! VTK unstructured grid export.
//!
//! Writes a VTK legacy ASCII file suitable for `ParaView` visualization.

use hashbrown::HashMap;
use std::io::Write;

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::{HalfEdgeKey, VertexKey};
use crate::domain::mesh::{HalfEdgeMesh, IndexedMesh};
use crate::infrastructure::permission::GhostToken;
use crate::infrastructure::storage::face_store::FaceStore;
use crate::infrastructure::storage::vertex_pool::VertexPool;

#[expect(
    clippy::cast_possible_truncation,
    reason = "VertexPool indices are allocated in the same u32-backed VertexId domain, so iterating 0..len only materializes valid vertex ids"
)]
fn vtk_vertex_id(index: usize) -> crate::domain::core::index::VertexId {
    crate::domain::core::index::VertexId::new(index as u32)
}

/// Write an indexed mesh as a VTK legacy ASCII unstructured grid.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if writing the VTK header, point list, cell
/// connectivity, or cell-type table fails.
pub fn write_vtk<W: Write>(
    writer: &mut W,
    vertex_pool: &VertexPool,
    face_store: &FaceStore,
) -> MeshResult<()> {
    let n_verts = vertex_pool.len();
    let n_faces = face_store.len();

    writeln!(writer, "# vtk DataFile Version 3.0").map_err(MeshError::Io)?;
    writeln!(writer, "gaia output").map_err(MeshError::Io)?;
    writeln!(writer, "ASCII").map_err(MeshError::Io)?;
    writeln!(writer, "DATASET UNSTRUCTURED_GRID").map_err(MeshError::Io)?;

    // Points
    writeln!(writer, "POINTS {n_verts} double").map_err(MeshError::Io)?;
    for i in 0..n_verts {
        let vid = vtk_vertex_id(i);
        let p = vertex_pool.position(vid);
        writeln!(writer, "{} {} {}", p.x, p.y, p.z).map_err(MeshError::Io)?;
    }

    // Cells (triangles, VTK type 5)
    let cell_data_size = n_faces * 4; // 3 vertices + count per face
    writeln!(writer, "CELLS {n_faces} {cell_data_size}").map_err(MeshError::Io)?;
    for (_, face) in face_store.iter_enumerated() {
        writeln!(
            writer,
            "3 {} {} {}",
            face.vertices[0].raw(),
            face.vertices[1].raw(),
            face.vertices[2].raw()
        )
        .map_err(MeshError::Io)?;
    }

    // Cell types
    writeln!(writer, "CELL_TYPES {n_faces}").map_err(MeshError::Io)?;
    for _ in 0..n_faces {
        writeln!(writer, "5").map_err(MeshError::Io)?; // VTK_TRIANGLE
    }

    Ok(())
}

/// Write an [`IndexedMesh`] as a VTK legacy ASCII unstructured grid (convenience).
///
/// # Units
///
/// VTK does not state a unit. Coordinates are written as stored, in the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh.
///
/// # Errors
///
/// Returns [`MeshError::Io`] if emitting the indexed VTK stream fails.
pub fn write_vtk_indexed<W: Write>(writer: &mut W, mesh: &IndexedMesh) -> MeshResult<()> {
    write_vtk(writer, &mesh.vertices, &mesh.faces)
}

/// Write a [`HalfEdgeMesh`] as a VTK legacy ASCII unstructured grid.
///
/// Vertex keys are mapped to sequential indices 0..n in iteration order. Every
/// face is written as one cell with the vertices of its half-edge loop: a
/// triangle as `VTK_TRIANGLE` (type 5), a longer loop as `VTK_POLYGON`
/// (type 7).
///
/// # Errors
///
/// Returns [`MeshError::Other`] if a face's half-edge loop is broken: it runs
/// into a key that is not in the mesh, never returns to its first half-edge, or
/// has fewer than three vertices. The loops are walked before anything is
/// written, so `writer` is untouched in that case.
///
/// Returns [`MeshError::Io`] if writing the VTK header, point list, cell
/// connectivity, or cell-type table fails.
pub fn write_vtk_he<'id, W: Write>(
    writer: &mut W,
    mesh: &HalfEdgeMesh<'id>,
    token: &GhostToken<'id>,
) -> MeshResult<()> {
    // Build a sequential index for every vertex key.
    let vertex_index: HashMap<VertexKey, usize> = mesh
        .vertex_keys()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect();

    // The size of the cell table comes before the table, so the loops are
    // walked first: vertex indices end to end, and where each face's stop.
    let n_faces = mesh.face_count();
    let mut connectivity: Vec<usize> = Vec::with_capacity(n_faces * 3);
    let mut ends: Vec<usize> = Vec::with_capacity(n_faces);
    for (face, cell) in mesh.faces.iter() {
        let first = cell.borrow(token).half_edge;
        append_loop(mesh, token, first, &vertex_index, &mut connectivity).map_err(|defect| {
            MeshError::Other(format!("the half-edge loop of face {face:?} {defect}"))
        })?;
        ends.push(connectivity.len());
    }
    let cells = || {
        ends.iter().scan(0, |start, &end| {
            Some(&connectivity[std::mem::replace(start, end)..end])
        })
    };

    writeln!(writer, "# vtk DataFile Version 3.0").map_err(MeshError::Io)?;
    writeln!(writer, "gaia output").map_err(MeshError::Io)?;
    writeln!(writer, "ASCII").map_err(MeshError::Io)?;
    writeln!(writer, "DATASET UNSTRUCTURED_GRID").map_err(MeshError::Io)?;

    // Points
    writeln!(writer, "POINTS {} double", mesh.vertex_count()).map_err(MeshError::Io)?;
    for cell in mesh.vertices.values() {
        let p = cell.borrow(token).position;
        writeln!(writer, "{} {} {}", p.x, p.y, p.z).map_err(MeshError::Io)?;
    }

    // Cells: a vertex count and that many indices per row.
    writeln!(writer, "CELLS {n_faces} {}", n_faces + connectivity.len()).map_err(MeshError::Io)?;
    for cell in cells() {
        write!(writer, "{}", cell.len()).map_err(MeshError::Io)?;
        for index in cell {
            write!(writer, " {index}").map_err(MeshError::Io)?;
        }
        writeln!(writer).map_err(MeshError::Io)?;
    }

    // Cell types
    writeln!(writer, "CELL_TYPES {n_faces}").map_err(MeshError::Io)?;
    for cell in cells() {
        let cell_type = if cell.len() == 3 { 5 } else { 7 }; // VTK_TRIANGLE, VTK_POLYGON
        writeln!(writer, "{cell_type}").map_err(MeshError::Io)?;
    }

    Ok(())
}

/// Append the indices of the vertices on the loop from `first` to
/// `connectivity`, or say what is wrong with the loop.
///
/// Unlike [`HalfEdgeMesh::face_vertices`] this tells a loop that closes from
/// one that stops short, and it ends on a loop that never closes.
fn append_loop<'id>(
    mesh: &HalfEdgeMesh<'id>,
    token: &GhostToken<'id>,
    first: HalfEdgeKey,
    vertex_index: &HashMap<VertexKey, usize>,
    connectivity: &mut Vec<usize>,
) -> Result<(), &'static str> {
    let start = connectivity.len();
    let mut current = first;
    // A loop visits each half-edge once, so it cannot be longer than this.
    for _ in 0..mesh.half_edge_count().max(1) {
        let half_edge = mesh
            .half_edges
            .get(current)
            .ok_or("leads to a half-edge that is not in the mesh")?
            .borrow(token);
        connectivity.push(
            *vertex_index
                .get(&half_edge.vertex)
                .ok_or("names a vertex that is not in the mesh")?,
        );
        current = half_edge.next;
        if current == first {
            return if connectivity.len() - start < 3 {
                Err("has fewer than 3 vertices")
            } else {
                Ok(())
            };
        }
    }
    Err("never returns to its first half-edge")
}
