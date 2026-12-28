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

/// Two tetrahedra that touch in a point which both have as a vertex of their own,
/// and a vertex that no face names.
#[test]
fn vertices_in_one_place_stay_apart() {
    let mut mesh = IndexedMesh::new();
    for direction in [1.0, -1.0] {
        let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(
            |[x, y, z]: [f64; 3]| {
                let corner = Point3r::new(x * direction, y * direction, z * direction);
                mesh.add_vertex_unique(corner, Vector3r::zeros())
            },
        );
        for [a, b, c] in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            mesh.add_face(corners[a], corners[b], corners[c]);
        }
    }
    mesh.add_vertex_unique(Point3r::new(5.0, 5.0, 5.0), Vector3r::zeros());
    for read in round_trips(&mesh, MM) {
        assert_eq!(vertex_bits(&read), vertex_bits(&mesh));
        assert_eq!(read.face_count(), 8);
    }
}

/// A file that repeats a corner for every face is read as it stands, and joined
/// once its unit is known. Vertex counts are those of the solid it was made of.
#[test]
fn a_triangle_soup_stays_one_until_it_is_joined() {
    let channel = VenturiMeshBuilder::new(1e-4, 5e-5, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4)
        .with_resolution(24, 8)
        .build_surface()
        .unwrap();
    // 24 even rings and the 4 profile breakpoints, 32 vertices each, and 2 caps.
    assert_eq!((channel.vertex_count(), channel.face_count()), (898, 1792));
    let mut soup = IndexedMesh::with_length_unit(METRE);
    for corners in corners(&channel) {
        let [a, b, c] = corners.map(|corner| soup.add_vertex_unique(corner, Vector3r::zeros()));
        soup.add_face(a, b, c);
    }
    for mut read in round_trips(&soup, METRE) {
        assert_eq!((read.vertex_count(), read.face_count()), (5376, 1792));
        assert!(!read.is_watertight());
        let mut joined = reconstruct_mesh(read.faces.as_slice(), &read.vertices);
        assert_eq!((joined.vertex_count(), joined.face_count()), (898, 1792));
        assert_eq!(joined.length_unit(), METRE);
        assert!(joined.is_watertight());
    }
}

/// An OBJ corner names its normal, so one position can have several. A vertex has
/// one: the first that is named and not zero.
#[test]
fn an_obj_vertex_has_the_first_normal_that_is_named_for_it() {
    let mesh = read_obj(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nvn 0 0 0\nvn 0 0 1\nvn 1 0 0\n\
         f 1//1 2//2 3\nf 1//3 3//3 4\nf 1//2 2//3 4\n",
    )
    .unwrap();
    let normals: Vec<_> = mesh
        .vertices
        .iter()
        .map(|(_, vertex)| [vertex.normal.x, vertex.normal.y, vertex.normal.z])
        .collect();
    let expected = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0; 3]];
    assert_eq!(normals, expected);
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

/// A strip of a quad has the right total area but covers one half twice and the
/// other not at all; its boundary gives it away.
#[test]
fn a_quad_keeps_its_area_and_orientation() {
    assert_polygon_imports(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        1.0,
        [0.0, 0.0, 1.0],
    );
}

/// The regular hexagon of circumradius 1 has area `3 * sqrt(3) / 2 = 2.5981`,
/// which is also what trimesh 5.2.6 reports for the same OBJ face. The strip
/// `(0,1,2) (1,2,3) ...` the readers used to emit measures 1.7321.
#[test]
fn a_hexagon_keeps_its_area_and_orientation() {
    let hexagon: Vec<[f64; 3]> = (0..6)
        .map(|k| {
            let (sin, cos) = (std::f64::consts::FRAC_PI_3 * f64::from(k)).sin_cos();
            [cos, sin, 0.0]
        })
        .collect();
    assert_polygon_imports(&hexagon, 1.5 * 3.0_f64.sqrt(), [0.0, 0.0, 1.0]);
}

/// A dart whose reflex corner is its second vertex, so the fan from the first
/// vertex leaves the polygon: it would cover 8 + 2 square units. The shoelace
/// sum is `(0 + 0 + 6 + 6) / 2 = 6`.
#[test]
fn a_dart_is_not_fanned_across_its_notch() {
    assert_polygon_imports(
        &[
            [-2.0, -1.0, 0.0],
            [0.0, 0.0, 0.0],
            [2.0, -1.0, 0.0],
            [0.0, 3.0, 0.0],
        ],
        6.0,
        [0.0, 0.0, 1.0],
    );
}

/// A U-shaped outline, clockwise in `z = x`: a 5 by 4 rectangle less the
/// 3 by 3 slot open at the top is `20 - 9 = 11` in the `(x, y)` plane, and the
/// plane's slope stretches areas by `sqrt(2)`. The normal of `z = x` is
/// `(-1, 0, 1) / sqrt(2)`, reversed for a clockwise loop.
#[test]
fn a_tilted_clockwise_u_shape_is_covered_exactly() {
    let mut outline = [
        [0.0, 0.0],
        [5.0, 0.0],
        [5.0, 4.0],
        [4.0, 4.0],
        [4.0, 1.0],
        [1.0, 1.0],
        [1.0, 4.0],
        [0.0, 4.0],
    ]
    .map(|[x, y]| [x, y, x]);
    outline.reverse();
    let slope = std::f64::consts::FRAC_1_SQRT_2;
    assert_polygon_imports(&outline, 11.0 * 2.0_f64.sqrt(), [slope, 0.0, -slope]);
}

/// Exporters repeat vertices, in succession or to close a loop. The dart these
/// name has the shoelace sum `(-48 + 111 - 120 + 60) / 2 = 3 / 2`, repeat or not.
#[test]
fn a_repeated_vertex_leaves_the_face_as_it_is() {
    let points = [
        [12.0, 6.0, 0.0],
        [10.0, 1.0, 0.0],
        [9.0, 12.0, 0.0],
        [10.0, 0.0, 0.0],
    ];
    let (obj, _) = polygon_files(&points);
    let vertices = &obj[..obj.find('f').unwrap()];
    for (face, triangles) in [("f 1 2 3 4", 2), ("f 1 2 3 3 4", 3), ("f 3 4 1 2 3", 3)] {
        let mesh = read_obj(&format!("{vertices}{face}\n")).unwrap();
        assert_eq!(mesh.face_count(), triangles, "{face}");
        let (total, vector) = areas(&mesh);
        assert_close(total, 1.5);
        assert_close(vector.z.abs(), 1.5);
    }
}

// ── OBJ references (#276) ─────────────────────────────────────────────────

/// Wavefront OBJ specification, "Referencing groups of vertices": a negative
/// index counts back from the most recent record *at that point in the file*.
#[test]
fn obj_negative_indices_count_back_from_the_face_record() {
    let mesh = read_obj(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf -3//-1 -2//-1 -1//-1\n\
         v 0 0 5\nv 1 0 5\nv 0 1 5\nvn 0 0 -1\nf -3//-1 -1//-1 -2//-1\n",
    )
    .unwrap();
    let expected = [
        ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 1.0),
        ([[0.0, 0.0, 5.0], [0.0, 1.0, 5.0], [1.0, 0.0, 5.0]], -1.0),
    ];
    assert_eq!(mesh.face_count(), expected.len());
    for (face, (points, normal_z)) in mesh.faces.iter().zip(expected) {
        for (&id, point) in face.vertices.iter().zip(points) {
            let position = mesh.vertices.position(id);
            assert_eq!([position.x, position.y, position.z], point);
            assert_close(mesh.vertices.normal(id).z, normal_z);
        }
    }
}

#[test]
fn obj_references_to_undeclared_records_are_errors() {
    let vertices = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\n";
    for face in [
        "f -4 -2 -1",
        "f 1 2 4",
        "f 1//2 2//1 3//1",
        "f 1//-2 2//1 3//1",
    ] {
        assert_rejected(read_obj(&format!("{vertices}{face}\n")), "out of range");
    }
}

/// A cell index of the weld grid is an `i64`; these positions are past its
/// range on both sides. The neighbour search used to overflow there, which
/// panics in builds that check arithmetic. The reader welds nothing, so the
/// vertices are added to a mesh that does.
#[test]
fn coordinates_beyond_the_weld_grid_are_kept_apart() {
    let read = read_obj("v 1e30 0 0\nv -1e30 0 0\nv 0 1e300 0\nv 1e30 0 0\nf 1 2 3\n").unwrap();
    assert_eq!((read.vertex_count(), read.face_count()), (4, 1));
    let mut mesh = IndexedMesh::new();
    let ids: Vec<_> = read
        .vertices
        .positions()
        .map(|&position| mesh.add_vertex_pos(position).as_usize())
        .collect();
    assert_eq!(ids, [0, 1, 2, 0]);
    let xs: Vec<_> = mesh.vertices.positions().map(|p| p.x).collect();
    assert_eq!(xs, [1e30, -1e30, 0.0]);
}

// ── PLY header (#277) ─────────────────────────────────────────────────────

/// The file of issue #277. trimesh 5.2.6 and meshio 5.3.5 both read the
/// normals as `(0, 0, 1)`; columns 4 to 6 are the colours.
#[test]
fn ply_normals_are_found_by_name_behind_colours() {
    let mesh = read_ply(
        b"ply\nformat ascii 1.0\nelement vertex 3\n\
          property float x\nproperty float y\nproperty float z\n\
          property uchar red\nproperty uchar green\nproperty uchar blue\n\
          property float nx\nproperty float ny\nproperty float nz\n\
          element face 1\nproperty list uchar int vertex_indices\nend_header\n\
          0 0 0 255 0 0 0 0 1\n1 0 0 0 255 0 0 0 1\n0 1 0 0 0 255 0 0 1\n3 0 1 2\n",
    )
    .unwrap();
    assert_eq!(mesh.vertex_count(), 3);
    for (_, vertex) in mesh.vertices.iter() {
        let normal = vertex.normal;
        assert_eq!([normal.x, normal.y, normal.z], [0.0, 0.0, 1.0]);
    }
}

/// Every element the reader has no use for is stepped over by its declared
/// count, wherever it stands, and so is every property of the ones it reads.
#[test]
fn ply_undeclared_elements_and_properties_are_stepped_over() {
    let mesh = read_ply(
        b"ply\nformat ascii 1.0\nobj_info scan\n\
          element material 2\nproperty int id\nproperty list uchar float weights\n\
          element vertex 3\n\
          property list uchar int tags\nproperty float z\nproperty float x\n\
          property float confidence\nproperty float y\n\
          element edge 1\nproperty int vertex1\nproperty int vertex2\n\
          element face 1\n\
          property uchar flags\nproperty list uchar float texcoord\n\
          property list uchar int vertex_index\n\
          end_header\n\
          7 2 0.5 0.5\n8 0\n\
          2 9 9 5 0 0.1 0\n0 5 1 0.2 0\n1 9 5 0 0.3 1\n\
          0 1\n\
          1 6 0 0 1 0 0 1 3 0 1 2\n",
    )
    .unwrap();
    assert_eq!(
        corners(&mesh),
        [[
            Point3r::new(0.0, 0.0, 5.0),
            Point3r::new(1.0, 0.0, 5.0),
            Point3r::new(0.0, 1.0, 5.0)
        ]]
    );
}

/// The format fixes no element order, so faces may precede the vertices they
/// name.
#[test]
fn ply_faces_may_precede_vertices() {
    let mesh = read_ply(
        b"ply\nformat ascii 1.0\n\
          element face 1\nproperty list uchar int vertex_indices\n\
          element vertex 4\nproperty float x\nproperty float y\nproperty float z\n\
          end_header\n4 0 1 2 3\n0 0 0\n2 0 0\n2 2 0\n0 2 0\n",
    )
    .unwrap();
    assert_eq!(mesh.face_count(), 2);
    assert_close(areas(&mesh).0, 4.0);
}

#[test]
fn ply_headers_that_do_not_describe_the_body_are_errors() {
    let vertex = "element vertex 1\nproperty float x\nproperty float y\nproperty float z\n";
    for (header, fragment) in [
        (vertex.to_owned(), "format"),
        (format!("format ascii 1.0\n{vertex}propery float w\n"), "propery"),
        (format!("format utf8 1.0\n{vertex}"), "utf8"),
        ("format ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n".to_owned(), "`z`"),
        (format!("format ascii 1.0\n{vertex}property quad w\n"), "quad"),
        (format!("format ascii 1.0\n{vertex}property float x\n"), "`x`"),
        (format!("format ascii 1.0\nproperty float w\n{vertex}"), "before any element"),
        (format!("format ascii 1.0\n{vertex}element face 1\nproperty list uchar int loops\n"), "vertex_indices"),
        (format!("format ascii 1.0\n{vertex}element face 1\nproperty list uchar float vertex_indices\n"), "integer"),
        (format!("format ascii 1.0\n{vertex}element face 1\nproperty list float int vertex_indices\n"), "integer"),
    ] {
        let file = format!("ply\n{header}end_header\n0 0 0\n1 0\n");
        assert_rejected(read_ply(file.as_bytes()), fragment);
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

/// The corner tetrahedron with legs 2 has volume `2^3 / 6` and area
/// `3 * 2 + 2 * sqrt(3)`; trimesh reports the same 1.3333 and 9.4641.
#[test]
fn ply_reads_a_trimesh_binary_export() {
    let mesh = read_ply(TRIMESH_BINARY_TETRAHEDRON).unwrap();
    assert_eq!((mesh.vertex_count(), mesh.face_count()), (4, 4));
    assert_close(mesh.signed_volume(), 8.0 / 6.0);
    assert_close(mesh.surface_area(), 6.0 + 2.0 * 3.0_f64.sqrt());
}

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

/// Mixed widths, a list inside the vertex element, colours ahead of the
/// normals, an element between vertex and face, and a quad: any width or order
/// slip desynchronises everything after it.
#[test]
fn ply_binary_layouts_follow_the_header_in_both_byte_orders() {
    use Field::{F32, F64, I16, U32, U8};

    let mut fields = Vec::new();
    for [x, y] in [[0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [0.0, 2.0]] {
        fields.extend([F64(x), F64(y), F64(0.1), U8(200), U8(2), I16(-7), I16(9)]);
        fields.extend([F32(0.0), F32(0.0), F32(1.0)]);
    }
    fields.extend([U32(77), F32(0.5), U32(88), F32(0.25)]);
    fields.extend([U32(4), I16(0), I16(1), I16(2), I16(3), U8(1)]);

    for (big_endian, order) in [(false, "little"), (true, "big")] {
        let mut file = format!(
            "ply\r\nformat binary_{order}_endian 1.0\r\nelement vertex 4\r\n\
             property double x\r\nproperty float64 y\r\nproperty double z\r\n\
             property uint8 red\r\nproperty list uchar short tags\r\n\
             property float nx\r\nproperty float32 ny\r\nproperty float nz\r\n\
             element material 2\r\nproperty uint id\r\nproperty float weight\r\n\
             element face 1\r\nproperty list uint int16 vertex_indices\r\n\
             property uchar flags\r\nend_header\r\n"
        )
        .into_bytes();
        let body = file.len();
        file.extend(encode(&fields, big_endian));

        let mesh = read_ply(&file).unwrap();
        assert_eq!((mesh.vertex_count(), mesh.face_count()), (4, 2));
        let (area, vector) = areas(&mesh);
        assert_close(area, 6.0);
        assert_close(vector.z, 6.0);
        for (_, vertex) in mesh.vertices.iter() {
            assert_eq!(vertex.position.z.to_bits(), 0.1_f64.to_bits());
            assert_close(vertex.normal.z, 1.0);
        }

        // Every proper prefix of the body is missing data the header declared.
        for end in body..file.len() - 1 {
            assert_rejected(read_ply(&file[..end]), "unexpected end of PLY file");
        }
    }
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

#[test]
fn ply_reads_past_64_bit_columns() {
    use Field::{F32, I64, U64};

    let expected = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]];
    let points = |mesh: &IndexedMesh| -> Vec<[[f64; 3]; 3]> {
        corners(mesh)
            .iter()
            .map(|triangle| triangle.map(|corner| [corner.x, corner.y, corner.z]))
            .collect()
    };
    let mesh = read_ply(MESHIO_64_BIT_COLUMNS.as_bytes()).unwrap();
    assert_eq!(points(&mesh), expected);

    // The same columns in binary, and 64-bit types where a value is used.
    let mut fields = Vec::new();
    for [x, y] in [[0, 0], [1, 0], [0, 1]] {
        fields.extend([I64(x), I64(-9), U64(u64::MAX), F32(y as f32), U64(0)]);
    }
    fields.extend([U64(3), I64(0), I64(1), I64(2)]);
    for (big_endian, order) in [(false, "little"), (true, "big")] {
        let header = format!(
            "ply\nformat binary_{order}_endian 1.0\nelement vertex 3\n\
             property int64 x\nproperty int64 id\nproperty uint64 tag\n\
             property float y\nproperty uint64 z\n\
             element face 1\nproperty list uint64 int64 vertex_indices\nend_header\n"
        );
        let mut file = header.into_bytes();
        file.extend(encode(&fields, big_endian));
        assert_eq!(points(&read_ply(&file).unwrap()), expected);

        // A list too long for its bytes to be counted in 64 bits.
        let header = format!(
            "ply\nformat binary_{order}_endian 1.0\nelement blob 1\n\
             property list uint64 int64 data\nelement vertex 0\nend_header\n"
        );
        let mut file = header.into_bytes();
        file.extend(encode(&[U64(u64::MAX), I64(0)], big_endian));
        assert_rejected(read_ply(&file), "unexpected end of PLY file");
    }
}

#[test]
fn ply_binary_counts_are_claims_not_allocations() {
    let huge = u64::MAX;
    for (header, fragment) in [
        (
            format!("element blob {huge}\nproperty double a\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"),
            "too large",
        ),
        (
            format!("element vertex {huge}\nproperty float x\nproperty float y\nproperty float z\n"),
            "unexpected end of PLY file",
        ),
        (
            "element vertex 0\nelement face 1\nproperty list int int vertex_indices\n".to_owned(),
            "out of range",
        ),
    ] {
        let mut file = format!("ply\nformat binary_little_endian 1.0\n{header}end_header\n").into_bytes();
        file.extend([0xff; 4]);
        assert_rejected(read_ply(&file), fragment);
    }

    // An element without properties occupies no bytes, whatever its count.
    let mut file = format!(
        "ply\nformat binary_little_endian 1.0\nelement nothing {huge}\n\
         element vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
    )
    .into_bytes();
    file.extend([0; 12]);
    assert_eq!(read_ply(&file).unwrap().vertex_count(), 1);
}

// ── Writer precision (#277) ───────────────────────────────────────────────

/// Every coordinate parses back to the bits that were written, at magnitudes
/// where seven decimals keep nothing (4e-8), two digits (1.2e-6) or six.
#[test]
fn text_writers_round_trip_every_coordinate() {
    let points = [
        [1.234_567_89e-6, 0.012_345_678_9, 0.0],
        [1.0, 4e-8, -1.0 / 3.0],
        [0.0, 1.0, 123_456.789_012_345],
    ];
    let mut mesh = IndexedMesh::new();
    let mut narrow = IndexedMesh::<f32>::new();
    let ids = points.map(|[x, y, z]| mesh.add_vertex_pos(Point3r::new(x, y, z)));
    mesh.add_face(ids[0], ids[1], ids[2]);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the single-precision mesh holds the nearest f32 of each coordinate"
    )]
    let ids = points.map(|[x, y, z]| {
        narrow.add_vertex_pos(leto::geometry::Point3::new(x as f32, y as f32, z as f32))
    });
    narrow.add_face(ids[0], ids[1], ids[2]);

    let mut files = [(); 3].map(|()| [Vec::new(), Vec::new()]);
    ply::write_ply(&mut files[0][0], &mesh).unwrap();
    ply::write_ply(&mut files[0][1], &narrow).unwrap();
    obj::write_obj(&mut files[1][0], &mesh).unwrap();
    obj::write_obj(&mut files[1][1], &narrow).unwrap();
    stl::write_stl_ascii(&mut files[2][0], "t", &mesh).unwrap();
    stl::write_stl_ascii(&mut files[2][1], "t", &narrow).unwrap();

    for ([wide, single], (after, keyword)) in
        files
            .iter()
            .zip([("end_header", ""), ("", "v "), ("", "vertex ")])
    {
        for (file, is_single) in [(wide, false), (single, true)] {
            let text = std::str::from_utf8(file).unwrap();
            let body = text.split_once(after).unwrap().1;
            let written: Vec<Vec<&str>> = body
                .lines()
                .filter_map(|line| line.trim().strip_prefix(keyword))
                .filter(|line| !line.is_empty())
                .take(3)
                .map(|line| line.split_whitespace().take(3).collect())
                .collect();
            assert_eq!(written.len(), 3, "{text}");
            for (fields, point) in written.iter().zip(points) {
                for (field, expected) in fields.iter().zip(point) {
                    if is_single {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "compares against the f32 the mesh stored"
                        )]
                        let expected = expected as f32;
                        assert_eq!(field.parse::<f32>().unwrap().to_bits(), expected.to_bits());
                    } else {
                        assert_eq!(field.parse::<f64>().unwrap().to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}

/// A reader that honours the declared type would round the coordinates back
/// to single precision if an `f64` mesh were declared `float`.
#[test]
fn ply_declares_the_precision_it_writes() {
    let mut wide = Vec::new();
    ply::write_ply(&mut wide, &IndexedMesh::<f64>::new()).unwrap();
    let mut single = Vec::new();
    ply::write_ply(&mut single, &IndexedMesh::<f32>::new()).unwrap();
    assert!(String::from_utf8(wide)
        .unwrap()
        .contains("property double x\n"));
    assert!(String::from_utf8(single)
        .unwrap()
        .contains("property float x\n"));
}

// ── ASCII STL (#279) ──────────────────────────────────────────────────────

fn facet(vertices: &[&str]) -> String {
    let mut text = "  facet normal 0 0 1\n    outer loop\n".to_owned();
    for vertex in vertices {
        writeln!(text, "      vertex {vertex}").unwrap();
    }
    text + "    endloop\n  endfacet\n"
}

const FACET: [&str; 3] = ["1 0 0", "1 1 0", "0 1 0"];

/// trimesh 5.2.6 raises `ValueError: incorrect number of vertices` for the
/// short, long and four-vertex records alike.
#[test]
fn ascii_stl_malformed_facets_are_errors() {
    let good = facet(&FACET);
    for (bad, fragment) in [
        (facet(&["0 0 0", "1 0", "0 1 0"]), "2 coordinates"),
        (facet(&["0 0 0", "1 0 0 9", "0 1 0"]), "4 coordinates"),
        (facet(&["0 0 0", "1 0 0"]), "2 vertices"),
        (
            facet(&["0 0 0", "1 0 0", "1 1 0", "0 1 0"]),
            "more than 3 vertices",
        ),
        (good.replace("  endfacet\n", ""), "endfacet"),
        (
            good.replace("  facet normal 0 0 1\n", ""),
            "outside a facet",
        ),
        (good.replace("vertex 1 1 0", "vertx 1 1 0"), "2 vertices"),
    ] {
        // The defect may stand anywhere among well-formed facets.
        for facets in [
            format!("{bad}{good}{good}"),
            format!("{good}{bad}{good}"),
            format!("{good}{good}{bad}"),
        ] {
            assert_rejected(
                read_stl(&format!("solid t\n{facets}endsolid t\n")),
                fragment,
            );
        }
    }
}

#[test]
fn ascii_stl_truncated_or_foreign_text_is_an_error() {
    let good = facet(&FACET);
    let whole = format!("solid t\n{good}{good}endsolid t\n");
    assert_eq!(read_stl(&whole).unwrap().face_count(), 2);
    for end in 0..whole.len() - "endsolid t\n".len() {
        assert!(read_stl(&whole[..end]).is_err(), "prefix of {end} bytes");
    }
    assert_rejected(read_stl("solid part\nnot geometry at all\n"), "endsolid");
}

/// Keywords are case-insensitive to trimesh 5.2.6, which reads two faces here.
#[test]
fn ascii_stl_reads_uppercase_and_multi_solid_files() {
    let good = facet(&FACET);
    let upper = format!("solid t\n{good}{good}endsolid t\n").to_uppercase();
    assert_eq!(read_stl(&upper).unwrap().face_count(), 2);
    let solids = format!("solid a\n{good}endsolid a\nsolid b\n{good}endsolid b\n");
    assert_eq!(read_stl(&solids).unwrap().face_count(), 2);
    assert_eq!(read_stl("solid t\nendsolid t\n").unwrap().face_count(), 0);
}

/// Colours and comments are not STL, but exporters write them between facets
/// and inside them. They say nothing about the shape.
#[test]
fn ascii_stl_steps_over_lines_that_carry_no_geometry() {
    let good = facet(&FACET);
    let plain = read_stl(&format!("solid t\n{good}endsolid t\n")).unwrap();
    for extra in ["color 1 0 0", "  # exported by hand", "attribute 7"] {
        for place in ["    outer loop\n", "      vertex 1 1 0\n", "    endloop\n"] {
            let marked = good.replace(place, &format!("{extra}\n{place}{extra}\n"));
            assert_ne!(marked, good);
            let file = format!("{extra}\nsolid t\n{extra}\n{marked}{extra}\nendsolid t\n{extra}\n");
            assert_eq!(corners(&read_stl(&file).unwrap()), corners(&plain));
        }
    }
}

#[test]
fn ascii_stl_reads_closing_keywords_written_as_two_words() {
    let good = facet(&FACET);
    for (one, two) in [
        ("endsolid", "end solid"),
        ("endfacet", "End Facet"),
        ("endloop", "end loop"),
    ] {
        let file = format!("solid t\n{good}{good}endsolid t\n").replace(one, two);
        assert_eq!(read_stl(&file).unwrap().face_count(), 2, "{two}");
    }
    // The word alone, or before anything else, closes nothing.
    for file in [
        format!("solid t\n{good}end\n"),
        format!("solid t\n{good}end of file\n"),
    ] {
        assert_rejected(read_stl(&file), "endsolid");
    }
}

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

/// glTF 2.0 section 3.7.2.1: `NORMAL` holds unit vectors, and a client shades
/// flat when the attribute is absent. One vertex without a direction is enough
/// to make the attribute invalid.
#[test]
fn glb_omits_normals_that_have_no_direction() {
    let up = Vector3r::new(0.0, 0.0, 1.0);
    for normals in [[Vector3r::zeros(); 3], [up, Vector3r::zeros(), up]] {
        let glb = write_glb(&triangle(normals));
        let (json, binary) = glb_chunks(&glb);
        let attributes = &json["meshes"][0]["primitives"][0]["attributes"];
        assert_eq!(*attributes, serde_json::json!({ "POSITION": 1 }));
        assert_eq!(json["accessors"].as_array().unwrap().len(), 2);
        assert_eq!(json["bufferViews"].as_array().unwrap().len(), 2);
        // Three u32 indices and three f32 positions.
        assert_eq!(json["buffers"][0]["byteLength"], 3 * 4 + 9 * 4);
        assert_eq!(binary.unwrap().len(), 48);
    }
}

#[test]
fn glb_writes_stored_normals_at_unit_length() {
    let normals = [
        Vector3r::new(0.0, 0.0, 1.0),
        Vector3r::new(0.0, 0.0, 2.0),
        Vector3r::new(3e-7, 0.0, 4e-7),
    ];
    let glb = write_glb(&triangle(normals));
    let (json, binary) = glb_chunks(&glb);
    assert_eq!(
        json["meshes"][0]["primitives"][0]["attributes"]["NORMAL"],
        2
    );
    let written: Vec<f32> = binary.unwrap()[48..]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(written, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.6, 0.0, 0.8]);
}

/// glTF accessors, buffer views and buffers each have a minimum size of one,
/// so geometry-free is expressed by leaving them out: `asset` is the only
/// required member of the document.
#[test]
fn glb_of_a_mesh_without_faces_is_a_valid_empty_asset() {
    let mut points_only = IndexedMesh::new();
    points_only.add_vertex_pos(Point3r::new(1.0, 2.0, 3.0));
    for mesh in [IndexedMesh::new(), points_only] {
        let glb = write_glb(&mesh);
        let (json, binary) = glb_chunks(&glb);
        assert_eq!(
            json,
            serde_json::json!({ "asset": { "version": "2.0", "generator": "gaia" } })
        );
        assert_eq!(binary, None);
    }
}

/// JSON has no spelling for a non-finite accessor bound, and glTF forbids
/// non-finite accessor elements. `1e42` mm are `1e39` m, which is finite as `f64`
/// but not as `f32`.
#[test]
fn glb_rejects_positions_it_cannot_store() {
    for bad in [f64::NAN, f64::INFINITY, 1e42] {
        let mut mesh = triangle([Vector3r::zeros(); 3]);
        let id = mesh.add_vertex_unique(Point3r::new(bad, 0.0, 0.0), Vector3r::zeros());
        let first = mesh.faces.iter().next().unwrap().vertices;
        mesh.add_face(first[0], first[1], id);
        let error = gltf_export::write_glb(&mut Vec::new(), &mesh).unwrap_err();
        assert!(error.to_string().contains("invalid coordinate"), "{error}");
    }
}
