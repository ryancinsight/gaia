use super::sdf::{FiniteCylinderSdf, SphereSdf};
use super::SdfMesher;
use crate::domain::core::index::VertexId;
use crate::domain::geometry::predicates::{orient_3d_pts, Orientation};
use crate::domain::mesh::indexed::IndexedMesh;
use crate::infrastructure::storage::face_store::FaceData;
use leto::geometry::{Point3, Vector3};

type MeshSignature = (
    Vec<[f64; 3]>,
    Vec<([u32; 3], u32)>,
    Vec<(Vec<usize>, crate::domain::topology::ElementType, Vec<usize>)>,
);

fn signature(mesh: &IndexedMesh<f64>) -> MeshSignature {
    (
        mesh.vertices
            .positions()
            .map(|point| [point.x, point.y, point.z])
            .collect(),
        mesh.faces
            .iter()
            .map(|face: &FaceData| (face.vertices.map(VertexId::raw), face.region.0))
            .collect(),
        mesh.cells
            .iter()
            .map(|cell| {
                (
                    cell.faces.clone(),
                    cell.element_type,
                    cell.vertex_ids.clone(),
                )
            })
            .collect(),
    )
}

#[test]
fn repeated_sdf_meshing_is_reproducible() {
    let sdf = SphereSdf {
        center: Point3::origin(),
        radius: 1.0,
    };
    let mesher = SdfMesher::new(0.8);

    let first = mesher.build_volume(&sdf);
    let second = mesher.build_volume(&sdf);

    assert_eq!(signature(&first), signature(&second));
}

#[test]
fn relaxed_sphere_has_no_inverted_or_degenerate_tetrahedra() {
    let sdf = SphereSdf {
        center: Point3::origin(),
        radius: 1.0,
    };
    for h in [0.8_f64, 0.3_f64] {
        let mesher = SdfMesher::new(h);
        let mesh = mesher.build_volume(&sdf);
        assert!(!mesh.cells.is_empty());
        let mut expected: Option<Orientation> = None;
        for cell in &mesh.cells {
            let p = |idx: usize| mesh.vertices.position(VertexId::from_usize(idx));
            let orient = orient_3d_pts(
                p(cell.vertex_ids[0]),
                p(cell.vertex_ids[1]),
                p(cell.vertex_ids[2]),
                p(cell.vertex_ids[3]),
            );
            assert!(
                !orient.is_degenerate(),
                "sphere h={h} produced degenerate tetrahedron"
            );
            match expected {
                None => expected = Some(orient),
                Some(ref_orient) => assert_eq!(
                    orient, ref_orient,
                    "sphere h={h} produced inverted tetrahedron"
                ),
            }
        }
    }
}

#[test]
fn unsnapped_cylinder_preserves_end_caps_and_axial_span() {
    let radius = 0.5_f64;
    let length = 2.0_f64;
    let theta = 0.15_f64;
    let axis = Vector3::new(theta.cos(), theta.sin(), 0.0);
    let p_inlet = Point3::origin();
    let p_outlet = p_inlet + axis * length;
    let sdf = FiniteCylinderSdf::new(p_inlet, p_outlet, radius);

    let mut mesher = SdfMesher::new(0.25_f64);
    mesher.snap_iterations = 0;
    let mesh = mesher.build_volume(&sdf);
    let mut min_proj = f64::INFINITY;
    let mut max_proj = f64::NEG_INFINITY;
    let mut has_interior_cap_node = false;
    for fid in mesh.boundary_faces() {
        for vid in mesh.faces.get(fid).vertices {
            let dp = mesh.vertices.position(vid) - p_inlet;
            let x = dp.dot(axis);
            let r = (dp - axis * x).norm();
            min_proj = min_proj.min(x);
            max_proj = max_proj.max(x);
            if r < 0.7 * radius {
                has_interior_cap_node = true;
            }
        }
    }
    assert!(
        min_proj < 0.25 && max_proj > length - 0.25,
        "cylinder boundary span collapsed to [{min_proj}, {max_proj}]"
    );
    assert!(
        has_interior_cap_node,
        "cylinder boundary is missing interior end-cap vertices"
    );
}
