use super::*;
use crate::test_support::assert_rejects;

/// Assemble a minimal ASCII PLY from raw body text, so a test can put a
/// deliberately malformed record exactly where the reader will look for it.
fn ply_ascii(vertex_count: usize, vertices: &str, face_count: usize, faces: &str) -> String {
    format!(
        "ply\nformat ascii 1.0\n\
         element vertex {vertex_count}\n\
         property float x\nproperty float y\nproperty float z\n\
         element face {face_count}\n\
         property list uchar int vertex_indices\n\
         end_header\n\
         {vertices}{faces}"
    )
}

#[test]
fn ply_round_trip() {
    let mut mesh = IndexedMesh::new();
    let v0 = mesh.add_vertex_pos(Point3r::new(0.0, 0.0, 0.0));
    let v1 = mesh.add_vertex_pos(Point3r::new(1.0, 0.0, 0.0));
    let v2 = mesh.add_vertex_pos(Point3r::new(0.0, 1.0, 0.0));
    mesh.add_face(v0, v1, v2);

    let mut buf = Vec::new();
    write_ply(&mut buf, &mesh).unwrap();

    let mesh2 = read_ply(std::io::Cursor::new(&buf)).unwrap();
    assert_eq!(mesh2.vertex_count(), 3);
    assert_eq!(mesh2.face_count(), 1);
}

#[test]
fn ply_quad_fan_triangulated() {
    let ply = ply_ascii(4, "0 0 0\n1 0 0\n1 1 0\n0 1 0\n", 1, "4 0 1 2 3\n");
    let mesh = read_ply(std::io::Cursor::new(ply.as_bytes())).unwrap();
    assert_eq!(mesh.face_count(), 2);
}

// ── Malformed input is an error, never a panic ────────────────────────

/// Regression: the vertex index was read with `vertex_ids[face_verts[0]]`,
/// so a face naming a vertex the file never declared panicked.
#[test]
fn ply_out_of_range_vertex_index_is_an_error() {
    for face in ["3 0 1 99\n", "3 18446744073709551615 1 2\n"] {
        let ply = ply_ascii(3, "0 0 0\n1 0 0\n0 1 0\n", 1, face);
        assert_rejects(
            &read_ply(std::io::Cursor::new(ply.as_bytes())),
            "out of range",
        );
    }
}

/// Regression: `parts[1..=0]` is a reversed range, and slicing it panics.
#[test]
fn ply_zero_vertex_face_is_an_error() {
    let ply = ply_ascii(3, "0 0 0\n1 0 0\n0 1 0\n", 1, "0\n");
    assert_rejects(
        &read_ply(std::io::Cursor::new(ply.as_bytes())),
        "at least 3",
    );
}

/// Regression: `parts.len() < n_verts + 1` overflowed before it compared.
#[test]
fn ply_face_vertex_count_of_usize_max_does_not_overflow() {
    let ply = ply_ascii(
        3,
        "0 0 0\n1 0 0\n0 1 0\n",
        1,
        "18446744073709551615 0 1 2\n",
    );
    assert_rejects(
        &read_ply(std::io::Cursor::new(ply.as_bytes())),
        "face line too short",
    );
}

/// Regression: a blank line used to consume one of the declared faces, so
/// the last face in the file was dropped without a word.
#[test]
fn ply_blank_line_where_a_face_was_expected_is_an_error() {
    let ply = ply_ascii(3, "0 0 0\n1 0 0\n0 1 0\n", 1, "\n3 0 1 2\n");
    assert_rejects(
        &read_ply(std::io::Cursor::new(ply.as_bytes())),
        "blank line",
    );
}

#[test]
fn ply_non_finite_vertex_is_an_error() {
    for spelling in ["nan", "inf", "-inf"] {
        let ply = ply_ascii(1, &format!("{spelling} 0 0\n"), 0, "");
        assert_rejects(
            &read_ply(std::io::Cursor::new(ply.as_bytes())),
            "invalid coordinate at vertex 0",
        );
    }
}

/// The normal columns are finite-checked on the same terms as the position
/// columns. `parse_real` accepts `nan` and `inf`, and a non-finite normal is
/// stored per vertex exactly as a non-finite position is, so checking only
/// the position left this open.
#[test]
fn ply_non_finite_normal_is_an_error() {
    for spelling in ["nan", "inf", "-inf"] {
        let ply = format!(
            "ply\nformat ascii 1.0\n\
             element vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property float nx\nproperty float ny\nproperty float nz\n\
             end_header\n0 0 0 {spelling} 0 0\n"
        );
        assert_rejects(
            &read_ply(std::io::Cursor::new(ply.as_bytes())),
            "invalid coordinate at vertex 0",
        );
    }
}

/// The header count is a claim. Without the cap this asks the allocator for
/// tens of terabytes and aborts the process instead of reporting an error.
#[test]
fn ply_absurd_vertex_count_does_not_pre_allocate() {
    let ply = "ply\nformat ascii 1.0\n\
               element vertex 999999999999\n\
               property float x\nproperty float y\nproperty float z\n\
               end_header\n";
    assert_rejects(
        &read_ply(std::io::Cursor::new(ply.as_bytes())),
        "unexpected end of PLY file",
    );
}

/// Only `property` lines declare properties. These comments used to be
/// counted, claiming normals the file never declared — and the six-field
/// vertex lines then had their trailing columns read as those normals.
#[test]
fn ply_comment_mentioning_a_normal_property_declares_nothing() {
    let ply = ply_ascii(3, "0 0 0 9 9 9\n1 0 0 9 9 9\n0 1 0 9 9 9\n", 1, "3 0 1 2\n");
    let ply = ply.replace(
        "property float z\n",
        "property float z\ncomment nx\ncomment ny\ncomment nz\n",
    );
    let mesh = read_ply(std::io::Cursor::new(ply.as_bytes())).unwrap();
    assert_eq!(mesh.vertex_count(), 3);
    for (_vid, vertex) in mesh.vertices.iter() {
        assert_eq!(vertex.normal.x.to_bits(), 0.0_f64.to_bits());
        assert_eq!(vertex.normal.y.to_bits(), 0.0_f64.to_bits());
        assert_eq!(vertex.normal.z.to_bits(), 0.0_f64.to_bits());
    }
}

/// The fuzz entry point's contract: arbitrary bytes, no panic.
#[test]
fn fuzz_read_ply_never_panics_on_adversarial_input() {
    let inputs: &[&[u8]] = &[
        b"",
        b"ply",
        b"ply\nformat ascii 1.0\n",
        b"ply\nformat ascii 1.0\nend_header\n",
        b"ply\nformat ascii 1.0\nelement vertex 1\nend_header\n",
        b"ply\nformat ascii 1.0\nelement face 1\nend_header\n0 0 0\n",
        b"ply\nformat ascii 1.0\nelement vertex 1\nend_header\nnan nan nan\n",
        b"ply\nformat ascii 1.0\nelement vertex 0\nelement face 1\n\
          end_header\n18446744073709551615 0 0 0\n",
        b"ply\nformat ascii 1.0\nelement vertex 3\n\
          property float x\nproperty float y\nproperty float z\n\
          end_header\n0 0 0\n1 0 0\n0 1 0\n",
    ];
    for input in inputs {
        let _ = fuzz_read_ply(input);
    }
}
