//! Export: Venturi Channel → `outputs/primitives/venturi.stl`
//!
//! Builds a millifluidic Venturi tube surface mesh using
//! [`gaia::VenturiMeshBuilder`], validates watertightness, and exports binary STL.
//!
//! The builder takes typed lengths and makes a mesh in metres. STL does not state
//! a unit and is read as millimetres by most programs, so the mesh is converted
//! before it is written.
//!
//! The Venturi mesh is aligned along the +Z axis with three named boundary
//! regions: wall (`RegionId(0)`), inlet cap (`RegionId(1)`), outlet cap (`RegionId(2)`).
//!
//! Run with:
//! ```sh
//! cargo run -p gaia-mesh --example primitives_venturi
//! ```

use std::fs;
use std::io::BufWriter;

use aequitas::systems::si::units::{CubicMillimeter, Millimeter};
use gaia::application::watertight::check::check_watertight;
use gaia::domain::core::constants::length_mm;
use gaia::infrastructure::io::stl;
use gaia::infrastructure::storage::edge_store::EdgeStore;
use gaia::{LengthUnit, VenturiMeshBuilder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=================================================================");
    println!("  Primitive: Venturi Channel  (via VenturiMeshBuilder)");
    println!("=================================================================");
    println!("  d_inlet=2.0 mm  d_throat=0.5 mm");
    println!("  l_inlet=2.0  l_conv=1.0  l_throat=1.0  l_div=1.0  l_outlet=2.0 mm");

    let mut mesh = VenturiMeshBuilder::from_quantities(
        length_mm(2.0), // d_inlet
        length_mm(0.5), // d_throat
        length_mm(2.0), // l_inlet
        length_mm(1.0), // l_convergent
        length_mm(1.0), // l_throat
        length_mm(1.0), // l_divergent
        length_mm(2.0), // l_outlet
    )
    .with_resolution(12, 8)
    .with_circular(true)
    .build_surface()
    .map_err(|e| format!("VenturiMeshBuilder: {e}"))?;
    mesh.convert_to_length_unit(LengthUnit::of::<Millimeter>());

    let edges = EdgeStore::from_face_store(&mesh.faces);
    let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);

    println!("  Vertices  : {}", mesh.vertices.len());
    println!("  Faces     : {}", mesh.faces.len());
    println!(
        "  Closed    : {} ({} boundary, {} non-manifold)",
        report.is_closed, report.boundary_edge_count, report.non_manifold_edge_count
    );
    println!("  Oriented  : {}", report.orientation_consistent);
    println!("  Watertight: {}", report.is_watertight);
    println!(
        "  Volume    : {:.6}",
        mesh.volume().display(CubicMillimeter)
    );
    println!(
        "  Euler χ   : {:?}  (expected 2)",
        report.euler_characteristic
    );

    let crate_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let out_dir = crate_dir.join("outputs").join("primitives");
    fs::create_dir_all(&out_dir)?;
    let stl_path = out_dir.join("venturi.stl");

    let file = fs::File::create(&stl_path)?;
    let mut writer = BufWriter::new(file);
    stl::write_binary_stl(&mut writer, &mesh.vertices, &mesh.faces)?;

    println!("  STL       : {}", stl_path.display());
    println!("=================================================================");
    Ok(())
}
