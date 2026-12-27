//! glTF 2.0 Binary (GLB) export.
//!
//! Produces a single `.glb` file containing the mesh geometry in a binary
//! buffer. No external dependencies are required — the JSON and binary
//! payloads are assembled manually per the glTF 2.0 specification.

use hashbrown::HashMap;
use std::io::Write;

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::VertexId;
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::Vector3r;
use crate::domain::mesh::IndexedMesh;

/// Vertex attributes as glTF stores them, positions in metres.
struct VertexBuffers {
    positions: Vec<[f32; 3]>,
    /// Unit normals, or `None` when some vertex has no direction to store.
    normals: Option<Vec<[f32; 3]>>,
    id_to_idx: HashMap<VertexId, u32>,
    min_pos: [f32; 3],
    max_pos: [f32; 3],
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "glTF vertex attributes are serialized as f32, so exporting the mesh intentionally narrows each f64 component to the format's storage width"
)]
fn gltf_vec3(x: f64, y: f64, z: f64) -> [f32; 3] {
    [x as f32, y as f32, z as f32]
}

/// `normal` at unit length, or `None` if it is zero or not finite.
fn unit_normal(normal: Vector3r) -> Option<[f32; 3]> {
    let peak = normal.x.abs().max(normal.y.abs()).max(normal.z.abs());
    if !(peak > 0.0 && normal.x.is_finite() && normal.y.is_finite() && normal.z.is_finite()) {
        return None;
    }
    // Dividing by the largest component first keeps the squares in the length
    // away from overflow and underflow.
    let scaled = normal / peak;
    let unit = scaled / scaled.norm();
    Some(gltf_vec3(unit.x, unit.y, unit.z))
}

/// Encode mesh vertices into contiguous glTF position and normal buffers.
fn encode_vertex_buffers(mesh: &IndexedMesh) -> MeshResult<VertexBuffers> {
    let vertex_count = mesh.vertex_count();
    let mut id_to_idx: HashMap<VertexId, u32> = HashMap::with_capacity(vertex_count);
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    let mut normals: Option<Vec<[f32; 3]>> = Some(Vec::with_capacity(vertex_count));
    let mut min_pos = [f32::MAX; 3];
    let mut max_pos = [f32::MIN; 3];

    for (idx, (vid, vdata)) in mesh.vertices.iter().enumerate() {
        id_to_idx.insert(vid, u32::try_from(idx).expect("vertex index fits in u32"));
        let metres = mesh
            .length_unit()
            .convert_point(mesh.vertices.mesh_position(vid), LengthUnit::METRE);
        let position = gltf_vec3(metres.x, metres.y, metres.z);
        if !position.iter().all(|component| component.is_finite()) {
            return Err(MeshError::InvalidCoordinate {
                vertex: vid,
                point: mesh.vertices.position(vid),
            });
        }
        for axis in 0..3 {
            min_pos[axis] = min_pos[axis].min(position[axis]);
            max_pos[axis] = max_pos[axis].max(position[axis]);
        }
        positions.push(position);
        if let Some(units) = &mut normals {
            if let Some(unit) = unit_normal(vdata.normal) {
                units.push(unit);
            } else {
                normals = None;
            }
        }
    }

    Ok(VertexBuffers {
        positions,
        normals,
        id_to_idx,
        min_pos,
        max_pos,
    })
}

/// Encode mesh faces into a contiguous triangle index buffer.
fn encode_index_buffer(mesh: &IndexedMesh, id_to_idx: &HashMap<VertexId, u32>) -> Vec<u32> {
    let mut indices: Vec<u32> = Vec::with_capacity(mesh.face_count() * 3);
    for (_fid, face) in mesh.faces.iter_enumerated() {
        indices.push(id_to_idx[&face.vertices[0]]);
        indices.push(id_to_idx[&face.vertices[1]]);
        indices.push(id_to_idx[&face.vertices[2]]);
    }
    indices
}

/// Write an [`IndexedMesh`] as a glTF 2.0 Binary (`.glb`) file.
///
/// `NORMAL` holds the stored vertex normals at unit length. glTF allows no
/// other length, so when any vertex has none — a mesh built from positions
/// alone stores zero vectors — the attribute is left out and viewers shade each
/// triangle by its own plane, as the specification requires of them.
///
/// glTF gives every accessor and buffer a minimum size of one, so a mesh
/// without faces is written as a valid asset that contains no mesh.
///
/// # Units
///
/// glTF 2.0 defines every linear distance as metres (section 3.4) and has no
/// field to state another unit, so positions are converted from the
/// [`length_unit`](IndexedMesh::length_unit) of the mesh: 10 mm is 0.01 in the
/// file. The product is taken in `f64` before it is narrowed to `f32`.
///
/// # Errors
///
/// Returns [`MeshError::InvalidCoordinate`] if a vertex position in metres is not
/// finite as an `f32`, which neither glTF nor its JSON can represent. Nothing has been
/// written in that case.
///
/// Returns [`MeshError::Io`] if writing the GLB header, JSON chunk, or binary
/// chunk to `writer` fails.
///
/// # Panics
///
/// Panics if any mesh-derived count or chunk length exceeds the GLB `u32`
/// field width.
pub fn write_glb<W: Write>(writer: &mut W, mesh: &IndexedMesh) -> MeshResult<()> {
    const ASSET: &str = r#""asset":{"version":"2.0","generator":"gaia"}"#;

    if mesh.face_count() == 0 {
        return write_container(writer, format!("{{{ASSET}}}"), &[]);
    }

    let vertex_count = mesh.vertex_count();
    let VertexBuffers {
        positions,
        normals,
        id_to_idx,
        min_pos,
        max_pos,
    } = encode_vertex_buffers(mesh)?;
    let indices = encode_index_buffer(mesh, &id_to_idx);
    let index_count = indices.len();

    // Binary buffer: indices, then positions, then normals. Every component is
    // four bytes, so each part starts and ends on the alignment GLB requires.
    let indices_byte_len = index_count * 4;
    let vec3_byte_len = vertex_count * 12;
    let normals_offset = indices_byte_len + vec3_byte_len;
    let total_buffer_len = normals_offset + normals.as_ref().map_or(0, |_| vec3_byte_len);

    let mut bin_buf: Vec<u8> = Vec::with_capacity(total_buffer_len);
    for i in &indices {
        bin_buf.extend_from_slice(&i.to_le_bytes());
    }
    for attribute in [Some(&positions), normals.as_ref()].into_iter().flatten() {
        for vector in attribute {
            for v in vector {
                bin_buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    let (normal_attribute, normal_accessor, normal_view) = if normals.is_some() {
        (
            r#","NORMAL":2"#,
            format!(
                r#",{{"bufferView":2,"componentType":5126,"count":{vertex_count},"type":"VEC3"}}"#
            ),
            format!(
                r#",{{"buffer":0,"byteOffset":{normals_offset},"byteLength":{vec3_byte_len},"target":34962}}"#
            ),
        )
    } else {
        ("", String::new(), String::new())
    };
    let [min_x, min_y, min_z] = min_pos;
    let [max_x, max_y, max_z] = max_pos;
    let json = format!(
        r#"{{{ASSET},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":1{normal_attribute}}},"indices":0}}]}}],"accessors":[{{"bufferView":0,"componentType":5125,"count":{index_count},"type":"SCALAR"}},{{"bufferView":1,"componentType":5126,"count":{vertex_count},"type":"VEC3","min":[{min_x},{min_y},{min_z}],"max":[{max_x},{max_y},{max_z}]}}{normal_accessor}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{indices_byte_len},"target":34963}},{{"buffer":0,"byteOffset":{indices_byte_len},"byteLength":{vec3_byte_len},"target":34962}}{normal_view}],"buffers":[{{"byteLength":{total_buffer_len}}}]}}"#,
    );
    write_container(writer, json, &bin_buf)
}

/// Write the GLB header, the JSON chunk and, unless it is empty, the binary
/// chunk. `binary` must already be a multiple of four bytes long.
fn write_container<W: Write>(writer: &mut W, json: String, binary: &[u8]) -> MeshResult<()> {
    fn length_field(length: usize) -> [u8; 4] {
        u32::try_from(length)
            .expect("GLB length fits in u32")
            .to_le_bytes()
    }

    // The JSON chunk is padded to a multiple of four bytes with spaces.
    let mut json = json.into_bytes();
    json.resize(json.len().next_multiple_of(4), b' ');

    let chunks: [(&[u8; 4], &[u8]); 2] = [(b"JSON", &json), (b"BIN\0", binary)];
    let present = || chunks.iter().filter(|(_, data)| !data.is_empty());
    let total_len = 12 + present().map(|(_, data)| 8 + data.len()).sum::<usize>();

    writer.write_all(b"glTF").map_err(MeshError::Io)?;
    writer
        .write_all(&2u32.to_le_bytes())
        .map_err(MeshError::Io)?;
    writer
        .write_all(&length_field(total_len))
        .map_err(MeshError::Io)?;
    for (kind, data) in present() {
        writer
            .write_all(&length_field(data.len()))
            .map_err(MeshError::Io)?;
        writer.write_all(*kind).map_err(MeshError::Io)?;
        writer.write_all(data).map_err(MeshError::Io)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::core::scalar::Point3r;

    #[test]
    fn glb_write_produces_valid_header() {
        let mut mesh = IndexedMesh::new();
        let v0 = mesh.add_vertex_pos(Point3r::new(0.0, 0.0, 0.0));
        let v1 = mesh.add_vertex_pos(Point3r::new(1.0, 0.0, 0.0));
        let v2 = mesh.add_vertex_pos(Point3r::new(0.0, 1.0, 0.0));
        mesh.add_face(v0, v1, v2);

        let mut buf = Vec::new();
        write_glb(&mut buf, &mesh).unwrap();

        // Check GLB magic.
        assert_eq!(&buf[0..4], b"glTF");
        // Check version 2.
        assert_eq!(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]), 2);
        // Check total length matches buffer.
        let total = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
        assert_eq!(total, buf.len());
    }
}
