//! STL mesh inspection and watertightness analysis tool.
//!
//! ## Usage
//!
//! ```sh
//! inspect_stl <file.stl>
//! ```
//!
//! ## Output
//!
//! Reports mesh statistics, topology health (open/non-manifold edges), winding
//! consistency, the number of shells facing inward, volume and surface area,
//! bounding box, and degenerate face count.
//!
//! The file is loaded by the library's own `read_stl`, so the report describes
//! the mesh gaia would work with: same format detection, same vertex welding.
//!
//! Exits with code 0 if the mesh has faces, is watertight by the library's
//! `check_watertight` — closed, manifold, consistently wound, positive volume —
//! and has no degenerate face; 1 otherwise, including when the file cannot be
//! read.
//!
//! ## Algorithms
//!
//! - **Watertightness**: edge manifold test — each edge must appear exactly
//!   twice (once per adjacent face). Open edges indicate holes; ≥3 indicates
//!   non-manifold topology.
//! - **Volume**: signed tetrahedron sum from a corner `r` of the mesh (Gauss
//!   divergence theorem): `V = (1/6) Σ (p0 − r)·((p1 − p0) × (p2 − p0))`
//! - **Orientation**: two faces wound the same way run along their shared edge
//!   in opposite directions, so an edge both traverse alike is a winding error.
//!   On a closed shell without such edges the signed volume is positive exactly
//!   when the normals point outward, convex or not. A shell of negative volume
//!   is a cavity if it lies inside another shell, and inside out if it does not;
//!   `analyze_normals` tells the two apart.
//! - **Aspect ratio**: `longest_edge / shortest_edge` per triangle — high
//!   aspect ratios (> 10) indicate poor mesh quality.

use gaia::application::watertight::check::{check_watertight, WatertightReport};
use gaia::domain::core::scalar::{Point3r, Vector3r};
use gaia::domain::geometry::measure::total_signed_volume;
use gaia::domain::geometry::normal::triangle_cross;
use gaia::domain::topology::connectivity::connected_components;
use gaia::domain::topology::AdjacencyGraph;
use gaia::infrastructure::io::stl::{read_stl_bytes, StlFormat};
use gaia::infrastructure::storage::edge_store::EdgeStore;
use gaia::{analyze_normals, IndexedMesh};
use std::env;

/// Complete mesh analysis report.
struct StlStats {
    triangle_count: usize,
    vertex_count: usize,
    degenerate_faces: usize,
    /// Closure, manifoldness, winding and total volume, as the library sees them.
    topology: WatertightReport,
    /// Signed volume of each edge-connected shell.
    shell_volumes: Vec<f64>,
    /// Faces whose normal points into the material, given how shells nest.
    faces_into_solid: usize,
    area: f64,
    max_aspect_ratio: f64,
    mean_aspect_ratio: f64,
    min_corner: Point3r,
    max_corner: Point3r,
    centroid: Point3r,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: inspect_stl <file.stl>");
        eprintln!();
        eprintln!("  Analyzes an STL mesh file and reports:");
        eprintln!("    - Watertightness (open/non-manifold edges)");
        eprintln!("    - Volume and surface area");
        eprintln!("    - Bounding box and centroid");
        eprintln!("    - Degenerate face count");
        eprintln!("    - Winding consistency and shell orientation");
        eprintln!("    - Triangle quality (aspect ratio)");
        eprintln!();
        eprintln!("  Exit code: 0 = watertight manifold, 1 = issues detected");
        std::process::exit(1);
    }

    let path = &args[1];
    println!("═══════════════════════════════════════════════");
    println!("  STL Inspector: {path}");
    println!("═══════════════════════════════════════════════");

    let data = std::fs::read(path)?;
    let mesh = read_stl_bytes(&data)?;
    let format = match StlFormat::detect(&data) {
        StlFormat::Ascii => "ASCII",
        StlFormat::Binary => "Binary",
    };
    println!("  Format: {format}");
    println!();

    if mesh.face_count() == 0 {
        println!("  ✗  No geometry: the file holds no triangles.");
        std::process::exit(1);
    }

    let stats = analyze_mesh(&mesh);
    print_report(&stats);

    if stats.topology.is_watertight && stats.degenerate_faces == 0 && stats.faces_into_solid == 0 {
        println!("  ✓  Mesh is watertight and manifold.");
        std::process::exit(0);
    } else {
        println!("  ✗  Mesh has issues — see report above.");
        std::process::exit(1);
    }
}

// ── Analysis ──────────────────────────────────────────────────────────────────

fn analyze_mesh(mesh: &IndexedMesh) -> StlStats {
    let corners = |vertices: [_; 3]| vertices.map(|vertex| mesh.vertices.position(vertex));
    let mesh_corners =
        |vertices: [_; 3]| vertices.map(|vertex| mesh.vertices.mesh_position(vertex));

    let edges = EdgeStore::from_face_store(&mesh.faces);
    let adjacency = AdjacencyGraph::build(&mesh.faces, &edges);
    let shell_volumes = connected_components(&mesh.faces, &adjacency)
        .iter()
        .map(|shell| {
            total_signed_volume(
                shell
                    .iter()
                    .map(|&face| mesh_corners(mesh.faces.get(face).vertices)),
            )
            .into_base()
        })
        .collect();

    let mut degenerate_faces = 0;
    let mut total_area = 0.0;
    let mut max_aspect_ratio: f64 = 0.0;
    let mut min_corner = Point3r::new(f64::MAX, f64::MAX, f64::MAX);
    let mut max_corner = Point3r::new(f64::MIN, f64::MIN, f64::MIN);
    let mut centroid_sum = Vector3r::zeros();
    let mut aspect_sum: f64 = 0.0;

    for face in mesh.faces.iter() {
        let [p0, p1, p2] = corners(face.vertices);

        // Bounds
        for p in [p0, p1, p2] {
            min_corner.x = min_corner.x.min(p.x);
            min_corner.y = min_corner.y.min(p.y);
            min_corner.z = min_corner.z.min(p.z);
            max_corner.x = max_corner.x.max(p.x);
            max_corner.y = max_corner.y.max(p.y);
            max_corner.z = max_corner.z.max(p.z);
        }

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let e3 = p2 - p1;
        let area = e1.cross(e2).norm() * 0.5;
        total_area += area;

        // By shape, not size: a file does not say what its unit is.
        let [a, b, c] = mesh_corners(face.vertices);
        if triangle_cross(&a, &b, &c).is_none() {
            degenerate_faces += 1;
        }

        // Centroid accumulation (weighted by area).
        let fc = (*p0.coords() + *p1.coords() + *p2.coords()) / 3.0;
        centroid_sum += fc * area;

        // Aspect ratio: longest / shortest edge.
        let l1 = e1.norm();
        let l2 = e2.norm();
        let l3 = e3.norm();
        let longest = l1.max(l2).max(l3);
        let shortest = l1.min(l2).min(l3);
        let ar = if shortest > 1e-20 {
            longest / shortest
        } else {
            f64::MAX
        };
        if ar.is_finite() && ar > max_aspect_ratio {
            max_aspect_ratio = ar;
        }
        aspect_sum += if ar.is_finite() { ar } else { 0.0 };
    }

    // Centroid
    let centroid = if total_area > 1e-20 {
        let c = centroid_sum / total_area;
        Point3r::new(c.x, c.y, c.z)
    } else {
        Point3r::default()
    };

    StlStats {
        triangle_count: mesh.face_count(),
        vertex_count: mesh.vertex_count(),
        degenerate_faces,
        topology: check_watertight(&mesh.vertices, &mesh.faces, &edges),
        shell_volumes,
        faces_into_solid: analyze_normals(mesh).inward_faces,
        area: total_area,
        max_aspect_ratio,
        mean_aspect_ratio: aspect_sum / mesh.face_count() as f64,
        min_corner,
        max_corner,
        centroid,
    }
}

// ── Report ────────────────────────────────────────────────────────────────────

fn yes_no(ok: bool) -> &'static str {
    if ok {
        "YES ✓"
    } else {
        "NO  ✗"
    }
}

fn print_report(stats: &StlStats) {
    let topology = &stats.topology;
    let vol_sign = if topology.signed_volume < 0.0 {
        " ⚠ INVERTED"
    } else {
        ""
    };
    // A signed volume says which way a shell faces only if the shell is closed
    // and wound one way throughout.
    let orientation = if topology.is_closed && topology.orientation_consistent {
        let inward = stats.shell_volumes.iter().filter(|v| **v < 0.0).count();
        let note = match (stats.faces_into_solid, inward) {
            (0, 0) => String::new(),
            (0, _) => " (cavities)".to_owned(),
            (faces, _) => format!(" ⚠ {faces} faces point into the solid"),
        };
        format!("{inward} of {}{note}", stats.shell_volumes.len())
    } else {
        "undefined on an open or inconsistently wound mesh".to_owned()
    };

    println!("  ── Geometry ─────────────────────────────────");
    println!("  Triangles         : {}", stats.triangle_count);
    println!("  Vertices          : {}", stats.vertex_count);
    println!(
        "  Bounds (min)      : [{:.4}, {:.4}, {:.4}]",
        stats.min_corner.x, stats.min_corner.y, stats.min_corner.z
    );
    println!(
        "  Bounds (max)      : [{:.4}, {:.4}, {:.4}]",
        stats.max_corner.x, stats.max_corner.y, stats.max_corner.z
    );
    println!(
        "  Centroid          : [{:.4}, {:.4}, {:.4}]",
        stats.centroid.x, stats.centroid.y, stats.centroid.z
    );
    println!("  Surface area      : {:.6}", stats.area);
    println!(
        "  Volume            : {:.6}{vol_sign}",
        topology.signed_volume
    );
    println!();

    println!("  ── Topology ─────────────────────────────────");
    println!("  Watertight        : {}", yes_no(topology.is_watertight));
    println!("  Open edges        : {}", topology.boundary_edge_count);
    println!("  Non-manifold edges: {}", topology.non_manifold_edge_count);
    println!(
        "  Winding consistent: {}",
        yes_no(topology.orientation_consistent)
    );
    println!("  Inward shells     : {orientation}");
    println!();

    println!("  ── Quality ──────────────────────────────────");
    println!("  Degenerate faces  : {}", stats.degenerate_faces);
    println!("  Aspect ratio (max): {:.2}", stats.max_aspect_ratio);
    println!("  Aspect ratio (avg): {:.2}", stats.mean_aspect_ratio);
    println!("═══════════════════════════════════════════════");
    println!();
}
