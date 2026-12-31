//! Mesh readers keep the geometry a file describes, and mesh writers emit
//! files other loaders accept.
//!
//! Expected values come from closed forms, the format specifications, or a
//! named reference loader; none of them come from this crate's own output.
//! Issues #275, #276, #277, #279, #281 and #427.

#![expect(
    clippy::unwrap_used,
    reason = "a failed unwrap is a failed test with a source location"
)]
#![expect(
    clippy::float_cmp,
    reason = "a reader must return the coordinate the file states, not one near it"
)]

use std::fmt::Write as _;

use aequitas::systems::si::units::{Meter, Millimeter};
use gaia::application::csg::reconstruct::reconstruct_mesh;
use gaia::application::hierarchy::hierarchical_mesh::P2MeshConverter;
use gaia::domain::core::scalar::{Point3r, Vector3r};
use gaia::infrastructure::io::{gltf_export, obj, ply, stl};
use gaia::{IndexedMesh, LengthUnit, SerpentineMeshBuilder, VenturiMeshBuilder};

fn read_ply(bytes: &[u8]) -> Result<IndexedMesh, String> {
    ply::read_ply(bytes).map_err(|error| error.to_string())
}

fn read_obj(text: &str) -> Result<IndexedMesh, String> {
    obj::read_obj(text.as_bytes()).map_err(|error| error.to_string())
}

fn read_stl(text: &str) -> Result<IndexedMesh, String> {
    stl::read_stl(text.as_bytes()).map_err(|error| error.to_string())
}

fn assert_rejected(result: Result<IndexedMesh, String>, fragment: &str) {
    match result {
        Ok(mesh) => panic!(
            "expected an error containing {fragment:?}, got a mesh with {} faces",
            mesh.face_count()
        ),
        Err(message) => assert!(
            message.contains(fragment),
            "expected an error containing {fragment:?}, got {message:?}"
        ),
    }
}

fn corners(mesh: &IndexedMesh) -> Vec<[Point3r; 3]> {
    mesh.faces
        .iter()
        .map(|face| face.vertices.map(|id| *mesh.vertices.position(id)))
        .collect()
}

/// Sum of the triangle areas, and the sum of their vector areas.
fn areas(mesh: &IndexedMesh) -> (f64, Vector3r) {
    corners(mesh)
        .iter()
        .map(|[a, b, c]| (b - a).cross(c - a) * 0.5)
        .fold((0.0, Vector3r::zeros()), |(area, vector), normal| {
            (area + normal.norm(), vector + normal)
        })
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "expected {expected}, got {actual}"
    );
}

// ── Vertices (#427) ───────────────────────────────────────────────────────

const MM: LengthUnit = LengthUnit::of::<Millimeter>();
const METRE: LengthUnit = LengthUnit::of::<Meter>();

/// Position and normal of every vertex, to the bit.
fn vertex_bits(mesh: &IndexedMesh) -> Vec<[u64; 6]> {
    mesh.vertices
        .iter()
        .map(|(_, vertex)| {
            let (p, n) = (vertex.position, vertex.normal);
            [p.x, p.y, p.z, n.x, n.y, n.z].map(f64::to_bits)
        })
        .collect()
}

/// `mesh` written as OBJ and as PLY, and read back as a file in `unit`.
fn round_trips(mesh: &IndexedMesh, unit: LengthUnit) -> [IndexedMesh; 2] {
    let (mut as_obj, mut as_ply) = (Vec::new(), Vec::new());
    obj::write_obj(&mut as_obj, mesh).unwrap();
    ply::write_ply(&mut as_ply, mesh).unwrap();
    [
        obj::read_obj_in(as_obj.as_slice(), unit).unwrap(),
        ply::read_ply_in(as_ply.as_slice(), unit).unwrap(),
    ]
}

/// A channel of 0.1 mm: 24 rings of 32 vertices and two caps, 3 µm between the
/// vertices of a ring. In metres it came back with 24 vertices.
#[test]
fn a_mesh_comes_back_from_its_own_file_in_either_unit() {
    let metres = SerpentineMeshBuilder::new(1e-4, 0.0, 1e-3)
        .with_resolution(8, 8)
        .build_surface()
        .unwrap();
    assert_eq!((metres.vertex_count(), metres.face_count()), (770, 1536));
    let millimetres = metres.in_length_unit(MM).into_owned();

    for mesh in [&metres, &millimetres] {
        let unit = mesh.length_unit();
        for read in round_trips(mesh, unit) {
            assert_eq!(read.length_unit(), unit);
            assert_eq!(vertex_bits(&read), vertex_bits(mesh));
            let faces = |mesh: &IndexedMesh| -> Vec<_> {
                mesh.faces.iter().map(|face| face.vertices).collect()
            };
            assert_eq!(faces(&read), faces(mesh));

            // What is done with it welds at 1e-4 mm, not at 1e-4 m, which left
            // no new vertex: V + E of a closed surface with E = 3 F / 2.
            let refined = P2MeshConverter::convert_to_p2(&read);
            assert_eq!(refined.vertex_count(), 770 + 1536 * 3 / 2);
        }
    }
}

// ── Polygon faces (#276) ──────────────────────────────────────────────────

/// One polygon, written as an OBJ face and as a PLY face.
fn polygon_files(points: &[[f64; 3]]) -> (String, String) {
    let mut obj = String::new();
    let mut ply = format!(
        "ply\nformat ascii 1.0\nelement vertex {}\n\
         property double x\nproperty double y\nproperty double z\n\
         element face 1\nproperty list uchar int vertex_indices\nend_header\n",
        points.len()
    );
    for [x, y, z] in points {
        writeln!(obj, "v {x} {y} {z}").unwrap();
        writeln!(ply, "{x} {y} {z}").unwrap();
    }
    write!(obj, "f").unwrap();
    write!(ply, "{}", points.len()).unwrap();
    for index in 0..points.len() {
        write!(obj, " {}", index + 1).unwrap();
        write!(ply, " {index}").unwrap();
    }
    obj.push('\n');
    ply.push('\n');
    (obj, ply)
}

/// Both readers import `points` as `n - 2` triangles that tile the polygon.
///
/// Three checks together are sufficient. The triangle edges left after opposite
/// directions cancel are the polygon's own, so the triangles sum to its
/// oriented region. Their total area equals the polygon's, so none is inverted
/// or overlaps another. The vector area fixes the side they face.
fn assert_polygon_imports(points: &[[f64; 3]], area: f64, unit_normal: [f64; 3]) {
    let (obj, ply) = polygon_files(points);
    for mesh in [read_obj(&obj).unwrap(), read_ply(ply.as_bytes()).unwrap()] {
        assert_eq!(mesh.face_count(), points.len() - 2);

        let mut boundary: Vec<(usize, usize)> = Vec::new();
        for triangle in corners(&mesh) {
            let [a, b, c] = triangle.map(|corner| {
                let corner = [corner.x, corner.y, corner.z];
                points.iter().position(|point| *point == corner).unwrap()
            });
            for (from, to) in [(a, b), (b, c), (c, a)] {
                match boundary.iter().position(|edge| *edge == (to, from)) {
                    Some(opposite) => drop(boundary.swap_remove(opposite)),
                    None => boundary.push((from, to)),
                }
            }
        }
        boundary.sort_unstable();
        let outline: Vec<_> = (0..points.len())
            .map(|index| (index, (index + 1) % points.len()))
            .collect();
        assert_eq!(boundary, outline);

        let (total, vector) = areas(&mesh);
        assert_close(total, area);
        for (component, expected) in [vector.x, vector.y, vector.z].into_iter().zip(unit_normal) {
            assert_close(component, expected * area);
        }
    }
}

// ── Binary PLY (#277) ─────────────────────────────────────────────────────

/// Written by trimesh 5.2.6:
///
/// ```python
/// v = np.array([[0,0,0],[2,0,0],[0,2,0],[0,0,2]], float)
/// f = [[0,2,1],[0,1,3],[1,2,3],[2,0,3]]
/// trimesh.Trimesh(v, f, process=False).export(file_type="ply", encoding="binary")
/// ```
const TRIMESH_BINARY_TETRAHEDRON: &[u8] = b"ply\nformat binary_little_endian 1.0\n\
comment https://github.com/mikedh/trimesh\nelement vertex 4\n\
property float x\nproperty float y\nproperty float z\n\
element face 4\nproperty list uchar int vertex_indices\nend_header\n\
\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0@\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0@\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0@\
\x03\0\0\0\0\x02\0\0\0\x01\0\0\0\x03\0\0\0\0\x01\0\0\0\x03\0\0\0\
\x03\x01\0\0\0\x02\0\0\0\x03\0\0\0\x03\x02\0\0\0\0\0\0\0\x03\0\0\0";

/// One value in the byte order under test.
#[derive(Clone, Copy)]
enum Field {
    U8(u8),
    I16(i16),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

fn encode(fields: &[Field], big_endian: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &field in fields {
        let start = bytes.len();
        match field {
            Field::U8(value) => bytes.push(value),
            Field::I16(value) => bytes.extend(value.to_le_bytes()),
            Field::U32(value) => bytes.extend(value.to_le_bytes()),
            Field::I64(value) => bytes.extend(value.to_le_bytes()),
            Field::U64(value) => bytes.extend(value.to_le_bytes()),
            Field::F32(value) => bytes.extend(value.to_le_bytes()),
            Field::F64(value) => bytes.extend(value.to_le_bytes()),
        }
        if big_endian {
            bytes[start..].reverse();
        }
    }
    bytes
}

/// Written by meshio 5.3.5, which gives integer point data its `numpy` type
/// although the format defines no 64-bit one:
///
/// ```python
/// points = np.array([[0,0,0],[1,0,0],[0,1,0]], np.float32)
/// data = {"id": np.array([7,8,-9]), "tag": np.array([1,2,2**63], np.uint64)}
/// mesh = meshio.Mesh(points, [("triangle", np.array([[0,1,2]], np.int32))], point_data=data)
/// meshio.write("t.ply", mesh, binary=False)
/// ```
const MESHIO_64_BIT_COLUMNS: &str = "ply\nformat ascii 1.0\n\
comment Created by meshio v5.3.5, 2026-12-24T17:32:30.449155\n\
element vertex 3\n\
property float x\n\
property float y\n\
property float z\n\
property int64 id\n\
property uint64 tag\n\
element face 1\n\
property list uint8 int32 vertex_indices\n\
end_header\n\
0.0 0.0 0.0 7 1\n\
1.0 0.0 0.0 8 2\n\
0.0 1.0 0.0 -9 9223372036854775808\n\
3 0 1 2\n";

// ── ASCII STL (#279) ──────────────────────────────────────────────────────

fn facet(vertices: &[&str]) -> String {
    let mut text = "  facet normal 0 0 1\n    outer loop\n".to_owned();
    for vertex in vertices {
        writeln!(text, "      vertex {vertex}").unwrap();
    }
    text + "    endloop\n  endfacet\n"
}

const FACET: [&str; 3] = ["1 0 0", "1 1 0", "0 1 0"];

// ── VTK polygons (#275) ───────────────────────────────────────────────────

mod vtk {
    use gaia::domain::core::index::{HalfEdgeKey, VertexKey};
    use gaia::domain::core::scalar::Point3r;
    use gaia::domain::mesh::HalfEdgeMesh;
    use gaia::domain::topology::halfedge::{FaceData, HalfEdgeData, VertexData};
    use gaia::infrastructure::io::vtk::write_vtk_he;
    use gaia::infrastructure::permission::GhostToken;
    use gaia::with_mesh;
    use leto::geometry::{UnitVector3, Vector3};

    /// Add a face whose half-edge loop visits `vertices` in order.
    fn add_loop<'id>(
        mesh: &mut HalfEdgeMesh<'id>,
        token: &mut GhostToken<'id>,
        vertices: &[VertexKey],
    ) -> Vec<HalfEdgeKey> {
        let unset = HalfEdgeKey::default();
        let edges: Vec<_> = vertices
            .iter()
            .map(|&vertex| {
                let data = HalfEdgeData {
                    vertex,
                    face: None,
                    twin: unset,
                    next: unset,
                    prev: unset,
                };
                mesh.add_half_edge(data, token)
            })
            .collect();
        for (position, &edge) in edges.iter().enumerate() {
            let next = edges[(position + 1) % edges.len()];
            mesh.half_edges[edge].borrow_mut(token).next = next;
        }
        let normal = UnitVector3::new_normalize(Vector3::z());
        mesh.add_face(FaceData::new(edges[0], normal), token);
        edges
    }

    fn add_vertices<'id>(
        mesh: &mut HalfEdgeMesh<'id>,
        token: &mut GhostToken<'id>,
    ) -> [VertexKey; 5] {
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0]]
            .map(|[x, y]| mesh.add_vertex(VertexData::new(Point3r::new(x, y, 0.0)), token))
    }

    /// VTK legacy format: the `CELLS` size is `sum(n_i + 1)`, and a polygon is
    /// cell type 7 beside the triangle's 5. meshio 5.3.5 reads exactly this
    /// text as one `triangle` block and one `polygon` block of four points.
    #[test]
    fn polygons_are_counted_and_written() {
        let file = with_mesh(|mut mesh, mut token| {
            let v = add_vertices(&mut mesh, &mut token);
            add_loop(&mut mesh, &mut token, &[v[1], v[4], v[2]]);
            add_loop(&mut mesh, &mut token, &v[..4]);
            let mut file = Vec::new();
            write_vtk_he(&mut file, &mesh, &token).unwrap();
            String::from_utf8(file).unwrap()
        });
        assert_eq!(
            file,
            "# vtk DataFile Version 3.0\ngaia output\nASCII\nDATASET UNSTRUCTURED_GRID\n\
             POINTS 5 double\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n2 0 0\n\
             CELLS 2 9\n3 1 4 2\n4 0 1 2 3\nCELL_TYPES 2\n5\n7\n"
        );
    }

    /// A loop that cannot be walked, names no live vertex, or has too few of
    /// them is an error, and nothing is written.
    #[test]
    fn broken_loops_are_errors() {
        for case in 0..4 {
            let (written, message) = with_mesh(|mut mesh, mut token| {
                let v = add_vertices(&mut mesh, &mut token);
                let edges = add_loop(&mut mesh, &mut token, &v[..3]);
                let last = &mesh.half_edges[edges[2]];
                match case {
                    0 => last.borrow_mut(&mut token).next = HalfEdgeKey::default(),
                    // Joins the loop past its start and never returns to it.
                    1 => last.borrow_mut(&mut token).next = edges[1],
                    2 => last.borrow_mut(&mut token).vertex = VertexKey::default(),
                    _ => mesh.half_edges[edges[1]].borrow_mut(&mut token).next = edges[0],
                }
                let mut file = Vec::new();
                let error = write_vtk_he(&mut file, &mesh, &token).unwrap_err();
                (file.len(), error.to_string())
            });
            assert_eq!(written, 0, "case {case}");
            assert!(message.contains("half-edge loop"), "case {case}: {message}");
        }
    }
}

// ── GLB (#281) ────────────────────────────────────────────────────────────

/// Split a GLB into its JSON document and its optional binary chunk, checking
/// the container against glTF 2.0 section 4.4.
fn glb_chunks(glb: &[u8]) -> (serde_json::Value, Option<&[u8]>) {
    let word = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap()) as usize;
    assert_eq!(&glb[..4], b"glTF");
    assert_eq!((word(4), word(8)), (2, glb.len()));
    let json_end = 20 + word(12);
    assert_eq!(&glb[16..20], b"JSON");
    let json = serde_json::from_slice(&glb[20..json_end]).unwrap();
    let binary = (json_end < glb.len()).then(|| {
        assert_eq!(&glb[json_end + 4..json_end + 8], b"BIN\0");
        assert_eq!(json_end + 8 + word(json_end), glb.len());
        &glb[json_end + 8..]
    });
    (json, binary)
}

fn write_glb(mesh: &IndexedMesh) -> Vec<u8> {
    let mut glb = Vec::new();
    gltf_export::write_glb(&mut glb, mesh).unwrap();
    glb
}

fn triangle(normals: [Vector3r; 3]) -> IndexedMesh {
    let mut mesh = IndexedMesh::new();
    let points = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]];
    let mut ids = points
        .into_iter()
        .zip(normals)
        .map(|([x, y, z], normal)| mesh.add_vertex(Point3r::new(x, y, z), normal));
    let ids = [(); 3].map(|()| ids.next().unwrap());
    mesh.add_face(ids[0], ids[1], ids[2]);
    mesh
}

#[path = "mesh_io_fidelity/part_1.rs"]
mod part_1;
#[path = "mesh_io_fidelity/part_2.rs"]
mod part_2;
