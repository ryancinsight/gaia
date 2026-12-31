//! Continuation of the `shell_orientation.rs` tests, split to keep each file under the size budget.

use super::*;

/// The sphere of the issue, which had volume −416 at (1000, 1000, 1000).
#[test]
fn volume_and_orientation_of_a_distant_f32_sphere() {
    let sphere = GeodesicSphere {
        radius: 0.5,
        center: Point3::new(0.0, 0.0, 0.0),
        frequency: 8,
    }
    .build()
    .expect("sphere builds");
    for offset in [0.0, 10.0, 100.0, 1000.0] {
        let mut mesh = IndexedMesh::<f32>::new();
        let corners: Vec<[f64; 3]> = sphere
            .vertices
            .positions()
            .map(|p| [p.x + offset, p.y + offset, p.z + offset])
            .collect();
        let faces: Vec<[usize; 3]> = sphere
            .faces
            .iter()
            .map(|face| face.vertices.map(VertexId::as_usize))
            .collect();
        add_shell(&mut mesh, &corners, &faces);

        // The volume of the stored coordinates by the textbook determinant in
        // `f64`, where the differences of `f32` values are exact.
        let stored = |id: VertexId| {
            let p = mesh.vertices.position(id);
            let reference = mesh.vertices.position(VertexId::from_usize(0));
            [p.x, p.y, p.z]
                .map(f64::from)
                .into_iter()
                .zip([reference.x, reference.y, reference.z].map(f64::from))
                .map(|(x, r)| x - r)
                .collect::<Vec<f64>>()
        };
        let expected: f64 = mesh
            .faces
            .iter()
            .map(|face| {
                let [a, b, c] = face.vertices.map(stored);
                a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum::<f64>()
            / 6.0;
        let volume = f64::from(mesh.signed_volume());
        assert!(
            (volume - expected).abs() <= 4.0 * f64::from(f32::EPSILON) * expected,
            "{volume} instead of {expected} at {offset}"
        );

        let outward = windings(&mesh);
        mesh.orient_outward();
        assert_windings(&mesh, &outward, &format!("at {offset}"));
        mesh.flip_faces();
        assert!(mesh.signed_volume() < 0.0);
        mesh.orient_outward();
        assert_windings(&mesh, &outward, &format!("at {offset}"));
    }
}

#[test]
fn volume_of_unusable_input() {
    assert_eq!(IndexedMesh::<f64>::new().signed_volume(), 0.0);
    let mut mesh = IndexedMesh::<f64>::new();
    add_box(&mut mesh, [0.0; 3], [f64::NAN, 1.0, 1.0]);
    assert!(mesh.signed_volume().is_nan());
    // There is nothing to find out, but nothing to panic about either.
    add_box(&mut mesh, [0.0; 3], [f64::INFINITY, 1.0, 1.0]);
    add_box(&mut mesh, [0.25; 3], [0.5; 3]);
    let _ = analyze_normals(&mesh);
    mesh.orient_outward();
}

/// Faces that name a vertex twice have no winding and must not disturb others.
#[test]
fn collapsed_faces_are_left_alone() {
    let mut mesh = IndexedMesh::<f64>::new();
    add_box(&mut mesh, [0.0; 3], [1.0; 3]);
    let [a, b, _] = mesh.faces.as_slice()[0].vertices;
    mesh.faces.push(FaceData::untagged(a, b, b));
    let expected = windings(&mesh);
    flip_by_mask(&mut mesh, 0b1010_0110);
    mesh.orient_outward();
    assert_windings(&mesh, &expected, "collapsed");
    let report = analyze_normals(&mesh);
    assert_eq!((report.outward_faces, report.degenerate_faces), (12, 1));
}

#[test]
fn primitives_are_outward() {
    let torus = Torus {
        major_radius: 3.0,
        minor_radius: 0.5,
        major_segments: 24,
        minor_segments: 12,
    };
    assert_oriented(&torus.build().expect("torus builds"));
    assert_oriented(&Cube::unit().build().expect("cube builds"));
}
