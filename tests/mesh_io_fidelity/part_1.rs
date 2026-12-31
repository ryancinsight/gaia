//! Continuation of the `mesh_io_fidelity.rs` tests, split to keep each file under the size budget.

use super::*;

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

/// The corner tetrahedron with legs 2 has volume `2^3 / 6` and area
/// `3 * 2 + 2 * sqrt(3)`; trimesh reports the same 1.3333 and 9.4641.
#[test]
fn ply_reads_a_trimesh_binary_export() {
    let mesh = read_ply(TRIMESH_BINARY_TETRAHEDRON).unwrap();
    assert_eq!((mesh.vertex_count(), mesh.face_count()), (4, 4));
    assert_close(mesh.signed_volume(), 8.0 / 6.0);
    assert_close(mesh.surface_area(), 6.0 + 2.0 * 3.0_f64.sqrt());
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
