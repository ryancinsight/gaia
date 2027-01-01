//! Shared checks for a centred cylinder passing through both ends of a solid.
use aequitas::systems::si::quantities::Volume;
use aequitas::systems::si::units::CubicMillimeter;
use gaia::application::csg::boolean::{csg_boolean, BooleanOp};
use gaia::application::watertight::check::check_watertight;
use gaia::domain::core::error::{MeshError, MeshResult};
use gaia::domain::core::scalar::Scalar;
use gaia::domain::geometry::primitives::{Cylinder, PrimitiveError, PrimitiveMesh};
use gaia::domain::topology::connectivity::connected_components;
use gaia::domain::topology::AdjacencyGraph;
use gaia::infrastructure::io::stl;
use gaia::{analyze_normals, IndexedMesh};
use std::time::Instant;

/// Continuous volumes in the same unit as the primitive inputs.
pub(super) struct Bore {
    pub overlap: Volume<f64>,
    pub remainder: Volume<f64>,
    pub host_deficit: Volume<f64>,
}

/// An inscribed regular n-gon retains sin(x)/x of its disk, x = 2π/n.
/// The missing fraction is at most x²/6 since sin(x) ≥ x − x³/6.
pub(super) fn polygon_loss(segments: usize) -> f64 {
    let step = std::f64::consts::TAU / <f64 as Scalar>::from_usize(segments);
    step * step / 6.
}

impl Bore {
    pub(super) fn export(
        &self,
        prefix: &str,
        host: &IndexedMesh,
        tool: &Cylinder,
    ) -> Result<(), PrimitiveError> {
        let cylinder = tool.build()?;
        let volume = Volume::from_unit::<CubicMillimeter>(
            std::f64::consts::PI * tool.radius.powi(2) * tool.height,
        );
        // Each Boolean membership can change only where at least one operand
        // changes. For inscribed meshes that region has volume at most the
        // sum of their deficits. This bounds discretization, not solver error.
        let budget = self.host_deficit + volume * polygon_loss(tool.segments);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("outputs/csg");
        std::fs::create_dir_all(&dir).map_err(MeshError::Io)?;
        println!(
            "  Input faces: {} solid + {} cylinder",
            host.face_count(),
            cylinder.face_count()
        );
        // The union and intersection have genus zero. The remainder
        // has one through-hole, hence χ = 2 − 2g = 0.
        for (op, name, expected, genus) in [
            (BooleanOp::Union, "union", self.remainder + volume, 0),
            (BooleanOp::Intersection, "intersection", self.overlap, 0),
            (BooleanOp::Difference, "difference", self.remainder, 1),
        ] {
            let start = Instant::now();
            let mut result = csg_boolean(op, host, &cylinder)?;
            println!("  {op:?} ({} ms)", start.elapsed().as_millis());
            report(&mut result, expected, budget, genus)?;
            let filename = format!("{prefix}_{name}.stl");
            stl::write_binary_file(&result, &dir.join(&filename))?;
            println!("  STL: outputs/csg/{filename}");
        }
        Ok(())
    }
}

pub(super) fn report(
    mesh: &mut IndexedMesh,
    expected: Volume<f64>,
    budget: Volume<f64>,
    genus: i64,
) -> MeshResult<()> {
    let vol = mesh.volume().in_unit::<CubicMillimeter>();
    let expected = expected.in_unit::<CubicMillimeter>();
    let limit = budget.in_unit::<CubicMillimeter>();
    let error = (vol - expected).abs();
    let normals = analyze_normals(mesh);
    mesh.rebuild_edges();
    let edges = mesh
        .edges_ref()
        .ok_or_else(|| MeshError::Other("missing rebuilt edges".into()))?;
    let wt = check_watertight(&mesh.vertices, &mesh.faces, edges);
    let adj = AdjacencyGraph::build(&mesh.faces, edges);
    let components = connected_components(&mesh.faces, &adj).len();
    let chi = 2 * (1 - genus);
    println!("    Faces      : {}", mesh.face_count());
    println!("    Volume     : {vol:.4} mm³  (expected {expected:.4})");
    println!("    Vol error  : {error:.6} mm³ (budget {limit:.6} mm³)");
    println!(
        "    Watertight : {}  (boundary={}, non-manifold={})",
        wt.is_watertight, wt.boundary_edge_count, wt.non_manifold_edge_count
    );
    println!(
        "    Euler χ    : {:?} (expected {chi}, genus {genus})",
        wt.euler_characteristic
    );
    println!("    Components : {components}");
    println!(
        "    Normals    : outward={}, inward={}, degen={}",
        normals.outward_faces, normals.inward_faces, normals.degenerate_faces
    );
    println!(
        "    Alignment  : mean={:.4}  min={:.4}",
        normals.face_vertex_alignment_mean, normals.face_vertex_alignment_min
    );
    if error <= limit
        && wt.is_watertight
        && wt.euler_characteristic == Some(chi)
        && components == 1
        && normals.inward_faces == 0
        && normals.degenerate_faces == 0
    {
        Ok(())
    } else {
        Err(MeshError::Other(
            "through-bore volume, topology or normal check failed".into(),
        ))
    }
}
