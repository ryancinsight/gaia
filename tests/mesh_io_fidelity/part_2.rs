//! Continuation of the `mesh_io_fidelity.rs` tests, split to keep each file under the size budget.

use super::*;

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
