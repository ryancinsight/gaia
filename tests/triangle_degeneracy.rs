//! Which faces have a normal, wherever that decision is used.
//!
//! A mesh keeps its shape when the unit of length changes, so nothing that
//! depends on shape alone may change with it. Scaling by a power of two is
//! exact, which makes the results comparable bit for bit.

use gaia::analyze_normals;
use gaia::application::watertight::repair::MeshRepair;
use gaia::domain::core::index::VertexId;
use gaia::domain::core::scalar::Scalar;
use gaia::domain::geometry::primitives::{GeodesicSphere, PrimitiveMesh};
use gaia::domain::mesh::{IndexedMesh, NormalWeighting};
use gaia::infrastructure::io::stl::{read_stl_bytes, write_ascii_stl, write_binary_stl};
use leto::geometry::{Point3, Vector3};

/// A sphere of 1280 faces, each about 0.1 long, scaled by `scale` in `T`.
fn sphere<T: Scalar>(scale: f64) -> IndexedMesh<T> {
    let unit = GeodesicSphere {
        radius: 1.0,
        center: Point3::new(0.0, 0.0, 0.0),
        frequency: 8,
    }
    .build()
    .expect("sphere builds");
    let mut mesh = IndexedMesh::<T>::new();
    for p in unit.vertices.positions() {
        let [x, y, z] = [p.x, p.y, p.z].map(|x| <T as Scalar>::from_f64(x * scale));
        mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros());
    }
    for face in unit.faces.iter() {
        let [a, b, c] = face.vertices;
        mesh.add_face(a, b, c);
    }
    mesh
}

fn normals<T: Scalar>(mesh: &IndexedMesh<T>) -> Vec<[T; 3]> {
    (0..mesh.vertex_count())
        .map(|vertex| {
            let normal = mesh.vertices.normal(VertexId::from_usize(vertex));
            [normal.x, normal.y, normal.z]
        })
        .collect()
}

/// At 2^-10 every face of the `f32` sphere, and at 2^-20 every one of the
/// `f64` sphere, used to be degenerate, and the vertices kept no normal.
fn vertex_normals_ignore_the_unit<T: Scalar>(exponents: [i32; 4]) {
    for weighting in [
        NormalWeighting::Uniform,
        NormalWeighting::Area,
        NormalWeighting::Angle,
    ] {
        let mut unit = sphere::<T>(1.0);
        unit.recompute_normals_weighted(weighting);
        let expected = normals(&unit);
        for exponent in exponents {
            let mut scaled = sphere::<T>(2.0_f64.powi(exponent));
            scaled.recompute_normals_weighted(weighting);
            assert!(
                normals(&scaled) == expected,
                "{weighting:?} normals differ at 2^{exponent}"
            );
        }
    }
}

#[test]
fn vertex_normals_do_not_depend_on_the_unit_of_length() {
    vertex_normals_ignore_the_unit::<f32>([-30, -10, 10, 30]);
    vertex_normals_ignore_the_unit::<f64>([-100, -20, 20, 100]);
}

#[test]
fn small_meshes_are_analyzed_and_repaired_like_large_ones() {
    for exponent in [-100, -20, 0, 20] {
        let mut mesh = sphere::<f64>(2.0_f64.powi(exponent));
        mesh.recompute_normals();
        let report = analyze_normals(&mesh);
        assert_eq!((report.outward_faces, report.degenerate_faces), (1280, 0));
        assert!(report.face_vertex_alignment_min > 0.99);

        let degenerate = MeshRepair::remove_degenerate_faces(&mesh.faces, &mesh.vertices);
        assert_eq!(degenerate, [], "at 2^{exponent}");

        mesh.flip_faces();
        mesh.orient_outward();
        assert_eq!(analyze_normals(&mesh).outward_faces, 1280);
    }
}

/// A 30 µm face in metres has area 3.9e-10 and used to be removed. A needle of
/// length 1e4 and height 1e-12 has area 5e-9 and used to be kept, although its
/// corners do not determine its direction.
#[test]
fn degenerate_faces_are_told_by_their_shape() {
    let mut mesh = IndexedMesh::<f64>::new();
    let mut face = |corners: [[f64; 3]; 3]| {
        let [a, b, c] =
            corners.map(|[x, y, z]| mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros()));
        mesh.add_face(a, b, c)
    };
    let small = 3e-5;
    face([
        [0.0, 0.0, 0.0],
        [small, 0.0, 0.0],
        [small / 2.0, small * 0.75_f64.sqrt(), 0.0],
    ]);
    let needle = face([[0.0, 0.0, 0.0], [1e4, 0.0, 0.0], [5e3, 1e-12, 0.0]]);
    let degenerate = MeshRepair::remove_degenerate_faces(&mesh.faces, &mesh.vertices);
    assert_eq!(degenerate, [needle]);
}

/// The facet normals of one written mesh, by file format.
fn written_normals(mesh: &IndexedMesh<f32>) -> [Vec<[f32; 3]>; 2] {
    let mut ascii = Vec::new();
    write_ascii_stl(&mut ascii, "t", &mesh.vertices, &mesh.faces).expect("writing to memory");
    let from_ascii = String::from_utf8(ascii)
        .expect("ASCII")
        .lines()
        .filter_map(|line| line.trim_start().strip_prefix("facet normal "))
        .map(|line| {
            let mut values = line.split(' ').map(|x| x.parse().expect("a number"));
            [(); 3].map(|()| values.next().expect("three components"))
        })
        .collect();

    let mut binary = Vec::new();
    write_binary_stl(&mut binary, &mesh.vertices, &mesh.faces).expect("writing to memory");
    let from_binary = binary[84..]
        .chunks_exact(50)
        .map(|record| {
            [0, 4, 8]
                .map(|at| f32::from_le_bytes(record[at..at + 4].try_into().expect("four bytes")))
        })
        .collect();
    [from_ascii, from_binary]
}

/// Faces with edges of 0.001 were written with the normal `0 0 1`, whatever
/// their direction. Only a face without a direction has none now.
#[test]
fn stl_facets_carry_their_own_normal() {
    let mut mesh = IndexedMesh::<f32>::new();
    let mut vertex =
        |x: f32, y: f32, z: f32| mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros());
    let origin = vertex(0.0, 0.0, 0.0);
    let (x, y, z) = (
        vertex(0.001, 0.0, 0.0),
        vertex(0.0, 0.001, 0.0),
        vertex(0.0, 0.0, 0.001),
    );
    let beyond = vertex(0.002, 0.0, 0.0);
    mesh.add_face(origin, y, z);
    mesh.add_face(origin, x, z);
    mesh.add_face(origin, x, beyond);
    for normals in written_normals(&mesh) {
        assert_eq!(normals, [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0; 3]]);
    }
}

/// A facet without area used to give its vertices the normal `+z`.
#[test]
fn reading_a_facet_without_area_invents_no_normal() {
    let mut mesh = IndexedMesh::<f64>::new();
    let ids =
        [0.0, 1.0, 3.0].map(|x| mesh.add_vertex_unique(Point3::new(x, 0.0, 0.0), Vector3::zeros()));
    mesh.add_face(ids[0], ids[1], ids[2]);
    let mut ascii = Vec::new();
    write_ascii_stl(&mut ascii, "t", &mesh.vertices, &mesh.faces).expect("writing to memory");
    let mut binary = Vec::new();
    write_binary_stl(&mut binary, &mesh.vertices, &mesh.faces).expect("writing to memory");
    for file in [ascii, binary] {
        let read = read_stl_bytes(&file).expect("a valid file");
        assert_eq!(read.face_count(), 1);
        assert_eq!(normals(&read), [[0.0; 3]; 3]);
    }
}

/// A corner keeps the normal of the first facet that has one, although a facet
/// without area came first and brought the vertex in.
#[test]
fn a_facet_without_area_does_not_take_the_normal_of_its_corners() {
    let mut mesh = IndexedMesh::<f64>::new();
    let mut vertex =
        |x: f64, y: f64, z: f64| mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::zeros());
    let origin = vertex(0.0, 0.0, 0.0);
    let (near, far) = (vertex(1.0, 0.0, 0.0), vertex(2.0, 0.0, 0.0));
    let (y, z) = (vertex(0.0, 1.0, 0.0), vertex(0.0, 0.0, 1.0));
    mesh.add_face(origin, near, far);
    mesh.add_face(origin, y, z);
    mesh.add_face(origin, near, y);
    let mut ascii = Vec::new();
    write_ascii_stl(&mut ascii, "t", &mesh.vertices, &mesh.faces).expect("writing to memory");
    let mut binary = Vec::new();
    write_binary_stl(&mut binary, &mesh.vertices, &mesh.faces).expect("writing to memory");
    for file in [ascii, binary] {
        let read = read_stl_bytes(&file).expect("a valid file");
        let by_position: Vec<[f64; 3]> = [origin, near, far, y, z]
            .into_iter()
            .map(|vertex| {
                let position = mesh.vertices.position(vertex);
                let index = read.vertices.positions().position(|p| p == position);
                normals(&read)[index.expect("the vertex was read")]
            })
            .collect();
        let (x, up) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        assert_eq!(by_position, [x, up, [0.0; 3], x, x]);
    }
}
