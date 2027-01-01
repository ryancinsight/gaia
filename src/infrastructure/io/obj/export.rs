//! Wavefront output from borrowed indexed geometry.
use crate::domain::core::{
    error::{MeshError, MeshResult},
    scalar::Scalar,
};
use crate::domain::mesh::{indexed::UvAtlasLayout, IndexedMesh};
use leto::geometry::Vector3;
use std::io::Write;

struct Texture<'a> {
    layout: &'a UvAtlasLayout,
    material_file: Option<&'a str>,
    material: Option<&'a str>,
}

/// Borrow an indexed mesh for Wavefront output with optional normals and UVs.
///
/// Positions are written in the mesh's stored length unit. The shortest
/// round-tripping decimal preserves each scalar. OBJ does not encode units.
pub struct ObjExport<'a, T: Scalar> {
    mesh: &'a IndexedMesh<T>,
    normals: Option<&'a [Vector3<T>]>,
    texture: Option<Texture<'a>>,
}

impl<'a, T: Scalar> ObjExport<'a, T> {
    /// Start with the mesh's stored normals and no texture coordinates.
    #[must_use]
    pub fn new(mesh: &'a IndexedMesh<T>) -> Self {
        Self {
            mesh,
            normals: None,
            texture: None,
        }
    }

    /// Borrow one normal per vertex in pool order, for example from
    /// [`IndexedMesh::vertex_normals`]. The stored normals are unchanged.
    #[must_use]
    pub fn with_normals(mut self, normals: &'a [Vector3<T>]) -> Self {
        self.normals = Some(normals);
        self
    }

    /// Include texture coordinates and optional material references.
    #[must_use]
    pub fn with_uv(
        mut self,
        layout: &'a UvAtlasLayout,
        material_file: Option<&'a str>,
        material: Option<&'a str>,
    ) -> Self {
        self.texture = Some(Texture {
            layout,
            material_file,
            material,
        });
        self
    }

    fn validate(&self) -> MeshResult<()> {
        if self
            .normals
            .is_some_and(|n| n.len() != self.mesh.vertex_count())
        {
            return Err(MeshError::Other(
                "normal count does not match mesh vertex count".into(),
            ));
        }
        if let Some(texture) = &self.texture {
            texture.layout.validate_for(self.mesh)?;
        } else {
            self.mesh.validate_vertex_references()?;
        }
        Ok(())
    }

    /// Validate all references, then stream records in insertion order.
    ///
    /// # Errors
    /// Invalid vertex references, UV indices and mismatched normal or face
    /// counts fail before writing. An I/O error may leave partial output.
    pub fn write(&self, writer: &mut impl Write) -> MeshResult<()> {
        self.validate()?;
        self.emit(writer).map_err(MeshError::Io)
    }

    fn emit(&self, writer: &mut impl Write) -> std::io::Result<()> {
        if let Some(texture) = &self.texture {
            writeln!(writer, "# OBJ with UVs exported by gaia")?;
            if let Some(file) = texture.material_file {
                writeln!(writer, "mtllib {file}")?;
            }
            if let Some(name) = texture.material {
                writeln!(writer, "usemtl {name}")?;
            }
        } else {
            writeln!(writer, "# OBJ exported by gaia")?;
        }
        for (_, vertex) in self.mesh.vertices.iter() {
            let p = &vertex.position;
            writeln!(writer, "v {} {} {}", p.x, p.y, p.z)?;
        }
        if let Some(texture) = &self.texture {
            for &[u, v] in &texture.layout.uvs {
                writeln!(writer, "vt {u:.6} {v:.6}")?;
            }
        }
        for (id, vertex) in self.mesh.vertices.iter() {
            let n = self
                .normals
                .map_or(&vertex.normal, |normals| &normals[id.as_usize()]);
            writeln!(writer, "vn {} {} {}", n.x, n.y, n.z)?;
        }
        // VertexPool::iter enumerates the dense pool. OBJ numbers both v
        // and vn from one in that same order, so no remapping table is needed.
        for (index, face) in self.mesh.faces.iter().enumerate() {
            let [a, b, c] = face.vertices.map(|v| v.as_usize() + 1);
            if let Some(texture) = &self.texture {
                let [uv_a, uv_b, uv_c] = texture.layout.face_uvs[index].map(|v| v + 1);
                writeln!(writer, "f {a}/{uv_a}/{a} {b}/{uv_b}/{b} {c}/{uv_c}/{c}")?;
            } else {
                writeln!(writer, "f {a}//{a} {b}//{b} {c}//{c}")?;
            }
        }
        Ok(())
    }
}

/// Write positions, stored normals and faces as Wavefront OBJ in mesh units.
///
/// # Errors
/// Returns an error for invalid mesh references or failed writes.
pub fn write_obj<W: Write, T: Scalar>(writer: &mut W, mesh: &IndexedMesh<T>) -> MeshResult<()> {
    ObjExport::new(mesh).write(writer)
}

/// Write Wavefront OBJ with stored normals, texture coordinates and optional material.
///
/// # Errors
/// Returns an error for invalid mesh or UV references, mismatched face
/// counts or failed writes.
pub fn write_obj_with_uv<W: Write, T: Scalar>(
    writer: &mut W,
    mesh: &IndexedMesh<T>,
    uv: &UvAtlasLayout,
    mtl_file: Option<&str>,
    material_name: Option<&str>,
) -> MeshResult<()> {
    ObjExport::new(mesh)
        .with_uv(uv, mtl_file, material_name)
        .write(writer)
}
