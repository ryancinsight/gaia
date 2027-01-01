//! Allocation and validation contracts for Wavefront output.
use gaia::domain::core::error::MeshError;
use gaia::domain::core::index::VertexId;
use gaia::infrastructure::io::obj::{write_obj, write_obj_with_uv};
use gaia::{IndexedMesh, UvAtlasLayout};
use leto::geometry::{Point3, Vector3};
use mnemosyne::{
    counting::{measure, CountingAllocator},
    Mnemosyne,
};
use tracing::info_span;

#[global_allocator]
static GLOBAL: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn triangle() -> (IndexedMesh<f64>, UvAtlasLayout) {
    let mut mesh = IndexedMesh::new();
    let [a, b, c] = [(0., 0.), (1., 0.), (0., 1.)]
        .map(|(x, y)| mesh.add_vertex_unique(Point3::new(x, y, 0.), Vector3::new(1., 0., 0.)));
    mesh.add_face(c, a, b);
    let uv = UvAtlasLayout {
        uvs: vec![[0., 0.], [1., 0.], [0., 1.]],
        face_uvs: vec![[1, 2, 0]],
        atlas_width: 8,
        atlas_height: 8,
        chart_count: 1,
        packing_efficiency: 1.,
        texels_per_unit: 8.,
    };
    (mesh, uv)
}

#[test]
fn dense_ids_need_no_export_scratch() {
    let _guard = trace();
    let (mesh, uv) = info_span!("arrange").in_scope(triangle);
    let mut plain = Vec::with_capacity(512);
    let mut textured = Vec::with_capacity(512);
    let ((), delta) = info_span!("act").in_scope(|| {
        measure(|| {
            write_obj(&mut plain, &mesh).expect("plain");
            write_obj_with_uv(&mut textured, &mesh, &uv, Some("a.mtl"), Some("a"))
                .expect("texture");
        })
    });
    let _assert = info_span!("assert").entered();
    assert_eq!(plain,b"# OBJ exported by gaia\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvn 1 0 0\nvn 1 0 0\nvn 1 0 0\nf 3//3 1//1 2//2\n");
    assert_eq!(textured,b"# OBJ with UVs exported by gaia\nmtllib a.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.000000 0.000000\nvt 1.000000 0.000000\nvt 0.000000 1.000000\nvn 1 0 0\nvn 1 0 0\nvn 1 0 0\nf 3/2/3 1/3/1 2/1/2\n");
    assert_eq!(delta.allocations, 0, "{delta:?}");
    assert_eq!(delta.reallocations, 0);
}

#[test]
fn bad_uv_leaves_output_untouched() {
    let _guard = trace();
    let (mesh, mut uv) = info_span!("arrange").in_scope(triangle);
    uv.face_uvs[0][2] = uv.uvs.len();
    let mut bytes = Vec::new();
    let result =
        info_span!("act").in_scope(|| write_obj_with_uv(&mut bytes, &mesh, &uv, None, None));
    let _assert = info_span!("assert").entered();
    assert!(matches!(result,Err(MeshError::Other(msg)) if msg.contains("UV index")));
    assert!(bytes.is_empty());
}

#[test]
fn bad_vertex_leaves_output_untouched() {
    let _guard = trace();
    let (mut mesh, uv) = info_span!("arrange").in_scope(triangle);
    let invalid = VertexId::from_usize(mesh.vertex_count());
    mesh.faces.iter_mut().next().expect("face").vertices[1] = invalid;
    let mut bytes = Vec::new();
    let results = info_span!("act").in_scope(|| {
        [
            write_obj(&mut bytes, &mesh),
            write_obj_with_uv(&mut bytes, &mesh, &uv, None, None),
        ]
    });
    let _assert = info_span!("assert").entered();
    for result in results {
        assert!(
            matches!(result,Err(MeshError::InvalidVertexRef{vertex,face}) if vertex==invalid && face.as_usize()==0)
        );
    }
    assert!(bytes.is_empty());
}

#[test]
fn borrowed_normals_and_uv_export_share_only_the_output_storage() {
    use gaia::domain::mesh::indexed::NormalWeighting;
    use gaia::infrastructure::io::obj::ObjExport;
    let _guard = trace();
    let (mesh, uv) = info_span!("arrange").in_scope(triangle);
    let mut bytes = Vec::with_capacity(512);
    let (normals, delta) = info_span!("act").in_scope(|| {
        measure(|| {
            let normals = mesh.vertex_normals(NormalWeighting::Area).expect("normals");
            ObjExport::new(&mesh)
                .with_normals(&normals)
                .with_uv(&uv, Some("a.mtl"), Some("a"))
                .write(&mut bytes)
                .expect("OBJ");
            normals
        })
    });
    let _assert = info_span!("assert").entered();
    assert_eq!(normals, vec![Vector3::new(0., 0., 1.); 3]);
    assert_eq!(delta.allocations, 1, "{delta:?}");
    assert_eq!(delta.bytes_allocated, 3 * size_of::<Vector3<f64>>());
    assert_eq!(delta.reallocations, 0);
    assert!(mesh
        .vertices
        .iter()
        .all(|(_, v)| v.normal == Vector3::new(1., 0., 0.)));
    let mut reference = mesh.clone();
    reference.recompute_normals_weighted(NormalWeighting::Area);
    let mut expected = Vec::new();
    write_obj_with_uv(&mut expected, &reference, &uv, Some("a.mtl"), Some("a")).expect("reference");
    assert_eq!(bytes, expected);
    let mut out = Vec::new();
    assert!(ObjExport::new(&mesh)
        .with_normals(&normals[..2])
        .write(&mut out)
        .is_err());
    assert!(out.is_empty());
}

#[test]
fn weighted_corner_has_known_direction_and_preserves_cancelled_normals() {
    use gaia::domain::mesh::indexed::NormalWeighting::{Angle, Area, Uniform};
    let _guard = trace();
    for scale in [2.0_f64.powi(-500), 1., 2.0_f64.powi(500)] {
        let _case = info_span!("case", scale).entered();
        let mut mesh = IndexedMesh::new();
        let stored = Vector3::new(-1., 0., 0.);
        let [origin, x, y, z, isolated] = info_span!("arrange").in_scope(|| {
            [
                [0., 0., 0.],
                [scale, 0., 0.],
                [0., 3. * scale, 0.],
                [0., 0., 4. * scale],
                [scale, scale, scale],
            ]
            .map(|[x, y, z]| mesh.add_vertex_unique(Point3::new(x, y, z), stored))
        });
        mesh.add_face(origin, x, y);
        mesh.add_face(origin, z, x);
        for mode in [Area, Uniform, Angle] {
            let normals = info_span!("act", ?mode)
                .in_scope(|| mesh.vertex_normals(mode))
                .expect("normals");
            let _assert = info_span!("assert").entered();
            let n = normals[origin.as_usize()];
            assert_eq!(n.x.to_bits(), 0.0_f64.to_bits());
            // Two right angles, areas in ratio 3:4. Orthogonal unit axes
            // make the exact area-weighted direction (0, 4/5, 3/5).
            if mode == Area {
                assert_eq!(n, Vector3::new(0., 4. / 5., 3. / 5.));
            } else {
                assert!(n.y > 0.);
                assert_eq!(n.y.to_bits(), n.z.to_bits());
                assert!((n.norm() - 1.).abs() <= 2. * f64::EPSILON);
            }
            assert_eq!(normals[isolated.as_usize()], stored);
            assert!(mesh.vertices.iter().all(|(_, v)| v.normal == stored));
        }
        mesh.add_face(origin, y, x);
        mesh.add_face(origin, x, z);
        for mode in [Area, Uniform, Angle] {
            let normals = mesh.vertex_normals(mode).expect("cancellation");
            assert!(normals.iter().all(|n| *n == stored));
        }
        mesh.faces.iter_mut().next().expect("face").vertices[0] = VertexId::from_usize(5);
        assert!(matches!(
            mesh.vertex_normals(Area),
            Err(MeshError::InvalidVertexRef { .. })
        ));
    }
}

#[test]
fn uv_validation_checks_geometry_and_corner_indices() {
    let _guard = trace();
    let (mut mesh, mut uv) = info_span!("arrange").in_scope(triangle);
    let valid = info_span!("act").in_scope(|| uv.validate_for(&mesh));
    let _assert = info_span!("assert").entered();
    valid.expect("valid reference");
    uv.face_uvs[0][1] = uv.uvs.len();
    assert!(uv.validate_for(&mesh).is_err());
    uv.face_uvs[0][1] = 2;
    mesh.faces.iter_mut().next().expect("face").vertices[2] = VertexId::from_usize(3);
    assert!(matches!(
        uv.validate_for(&mesh),
        Err(MeshError::InvalidVertexRef { .. })
    ));
}

#[test]
fn small_and_large_representable_faces_keep_their_winding() {
    use gaia::domain::mesh::indexed::NormalWeighting;
    let _guard = trace();
    for edge in [2.0_f32.powi(-60), 2.0_f32.powi(60)] {
        let mut mesh = IndexedMesh::<f32>::new();
        let [a, b, c] = info_span!("arrange", edge).in_scope(|| {
            [(0., 0.), (edge, 0.), (0., edge)].map(|(x, y)| {
                mesh.add_vertex_unique(Point3::new(x, y, 0.), Vector3::new(1., 0., 0.))
            })
        });
        mesh.add_face(a, c, b);
        let normals = info_span!("act")
            .in_scope(|| mesh.vertex_normals(NormalWeighting::Area))
            .expect("normals");
        let _assert = info_span!("assert").entered();
        assert_eq!(normals, vec![Vector3::new(0., 0., -1.); 3]);
        mesh.recompute_normals_weighted(NormalWeighting::Area);
        assert!(mesh
            .vertices
            .iter()
            .all(|(id, v)| v.normal == normals[id.as_usize()]));
    }
}

#[test]
fn borrowed_normal_order_follows_vertices_independently_of_face_and_uv_order() {
    use gaia::infrastructure::io::obj::ObjExport;
    let _guard = trace();
    let (mesh, layout) = info_span!("arrange").in_scope(triangle);
    let normals = [
        Vector3::new(0., 0., -1.),
        Vector3::new(0., 1., 0.),
        Vector3::new(-1., 0., 0.),
    ];
    let mut output = Vec::new();
    info_span!("act").in_scope(|| {
        ObjExport::new(&mesh)
            .with_normals(&normals)
            .with_uv(&layout, None, None)
            .write(&mut output)
            .expect("OBJ");
    });
    let _assert = info_span!("assert").entered();
    assert!(output.ends_with(b"vn 0 0 -1\nvn 0 1 0\nvn -1 0 0\nf 3/2/3 1/3/1 2/1/2\n"));
}
