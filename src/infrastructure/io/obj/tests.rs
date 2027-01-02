//! Tests for the OBJ reader and writer.

use super::*;
use crate::test_support::assert_rejects;

#[test]
fn obj_round_trip() {
    let mut mesh = IndexedMesh::new();
    let v0 = mesh.add_vertex_pos(Point3r::new(0.0, 0.0, 0.0));
    let v1 = mesh.add_vertex_pos(Point3r::new(1.0, 0.0, 0.0));
    let v2 = mesh.add_vertex_pos(Point3r::new(0.0, 1.0, 0.0));
    mesh.add_face(v0, v1, v2);

    let mut buf = Vec::new();
    write_obj(&mut buf, &mesh).unwrap();

    let mesh2 = read_obj(std::io::Cursor::new(&buf)).unwrap();
    assert_eq!(mesh2.vertex_count(), 3);
    assert_eq!(mesh2.face_count(), 1);
}

#[test]
fn obj_with_uv_round_trips_and_validates_counts() {
    use crate::domain::geometry::primitives::{Cube, PrimitiveMesh};
    use crate::domain::mesh::indexed::uv::{parameterize_mesh_uv, UvAtlasConfig};

    let cube = Cube::centred(4.0).build().unwrap();
    let uv = parameterize_mesh_uv(&cube, UvAtlasConfig::default());
    let mut buf = Vec::new();
    write_obj_with_uv(&mut buf, &cube, &uv, Some("cube.mtl"), Some("mat0")).unwrap();
    let text = String::from_utf8(buf.clone()).unwrap();
    assert!(text.contains("mtllib cube.mtl"));
    assert!(text.contains("usemtl mat0"));
    assert!(text.contains("\nvt "));
    assert!(text.contains("\nf "));

    let parsed = read_obj(std::io::Cursor::new(&buf)).unwrap();
    assert_eq!(parsed.vertex_count(), cube.vertex_count());
    assert_eq!(parsed.face_count(), cube.face_count());

    let mut bad_uv = uv;
    bad_uv.face_uvs.pop();
    assert_rejects(
        &write_obj_with_uv(&mut Vec::new(), &cube, &bad_uv, None, None),
        "does not match mesh face count",
    );
}

#[test]
fn obj_quad_fan_triangulated() {
    let obj = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
    let mesh = read_obj(std::io::Cursor::new(&obj[..])).unwrap();
    // A quad should produce 2 triangles via fan triangulation.
    assert_eq!(mesh.face_count(), 2);
}

// ── Malformed input is an error, never a panic ────────────────────────

/// Regression: the position index was read with `positions[pi]`, so a face
/// naming a position the file never declared panicked on file-controlled
/// input.
#[test]
fn obj_out_of_range_position_index_is_an_error() {
    for face in ["f 9999 1 2", "f 1 2 18446744073709551615", "f 4 1 2"] {
        let obj = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\n{face}\n");
        assert_rejects(
            &read_obj(std::io::Cursor::new(obj.as_bytes())),
            "out of range",
        );
    }
}

/// Regression: this used to fall through to the "unsupported record" arm,
/// so the face disappeared from the mesh without a word.
#[test]
fn obj_face_with_too_few_vertices_is_an_error() {
    let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n";
    assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "at least 3");
}

/// A dropped `v` record shifts every later position index, so faces would
/// resolve to the *wrong* vertices rather than to none.
#[test]
fn obj_short_vertex_record_is_an_error() {
    let obj = b"v 0 0 0\nv 1 0\nv 0 1 0\nf 1 2 3\n";
    assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "4 are required");
}

/// `f64`'s parser accepts these spellings, so the syntax check alone let a
/// non-finite coordinate into the mesh.
#[test]
fn obj_non_finite_position_is_an_error() {
    for spelling in ["nan", "inf", "-inf"] {
        let obj = format!("v {spelling} 0 0\n");
        assert_rejects(
            &read_obj(std::io::Cursor::new(obj.as_bytes())),
            "invalid coordinate at vertex 0",
        );
    }
}

/// `parse_real` accepts `nan` and `inf`, and a non-finite normal
/// is stored per vertex exactly as a non-finite position is, so the
/// position check alone left this open.
#[test]
fn obj_non_finite_normal_is_an_error() {
    for spelling in ["nan", "inf", "-inf"] {
        let obj = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn {spelling} 0 0\nf 1//1 2//1 3//1\n");
        assert_rejects(
            &read_obj(std::io::Cursor::new(obj.as_bytes())),
            "invalid coordinate at vertex 0",
        );
    }
}

/// A face may leave normals out, but one it names must exist, exactly as a
/// position must. This used to be read as a zero normal, which made a
/// damaged file indistinguishable from one without normals.
#[test]
fn obj_out_of_range_normal_index_is_an_error() {
    let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//99 2//99 3//99\n";
    assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "out of range");
}

#[test]
fn obj_over_specified_face_vertex_is_an_error() {
    let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/2/3/4 2 3\n";
    assert_rejects(&read_obj(std::io::Cursor::new(&obj[..])), "slash-separated");
}

/// Only records the importer does not model are skipped.
#[test]
fn obj_unmodelled_records_are_still_skipped() {
    let obj = b"mtllib x.mtl\no thing\ng grp\ns 1\nusemtl m\nv 0 0 0\n\
                v 1 0 0\nv 0 1 0\nf 1 2 3\n";
    let mesh = read_obj(std::io::Cursor::new(&obj[..])).unwrap();
    assert_eq!(mesh.face_count(), 1);
    assert_eq!(mesh.vertex_count(), 3);
}

/// The fuzz entry point's contract: arbitrary bytes, no panic.
#[test]
fn fuzz_read_obj_never_panics_on_adversarial_input() {
    let inputs: &[&[u8]] = &[
        b"",
        b"\n\n\n",
        b"v",
        b"f",
        b"v 0 0 0\nf 1 1 1\n",
        b"v nan nan nan\nf 1 1 1\n",
        b"v 0 0 0\nf 1/2/3/4 1 1\n",
        b"v 0 0 0\nf -1 -2 -3\n",
        b"v 0 0 0\nf 0 0 0\n",
        b"v 1e400 0 0\nf 1 1 1\n",
    ];
    for input in inputs {
        let _ = fuzz_read_obj(input);
    }
}
