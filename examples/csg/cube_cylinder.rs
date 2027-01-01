//! CSG Cube–Cylinder: union, intersection, and difference
//!
//! A 2×2×2 mm axis-aligned cube and a cylinder (r = 0.6 mm, h = 3 mm) aligned
//! with the Y axis and centred on the cube's XZ face at `(1, −0.5, 1)`.
//! The cylinder punches straight through the cube from below to above.
//! Because one operand is curved the **Mesh Arrangement pipeline** is used.
//!
//! ## Geometry
//!
//! ```text
//! Cube      A : [0, 2]³ mm           V_A = 8 mm³
//! Cylinder  B : base (1, −0.5, 1),   V_B = π·r²·h = π·0.36·3 ≈ 3.3929 mm³
//!               r = 0.6, h = 3 (−Y to +Y through cube)
//! Overlap     : cylinder clipped to cube height [0, 2]
//!               V_∩ = π·r²·2 = π·0.36·2 ≈ 2.2619 mm³
//! ```
//!
//! | Operation | Expected (mm³)          | Pipeline    |
//! |-----------|------------------------|-------------|
//! | A ∪ B     | `V_A` + `V_B` − V_∩        | Arrangement |
//! | A ∩ B     | V_∩ ≈ 2.2619           | Arrangement |
//! | A \ B     | `V_A` − V_∩ ≈ 5.7381     | Arrangement |
//!
//! ## Run
//!
//! ```sh
//! cargo run -p gaia-mesh --example csg_cube_cylinder
//! ```
//!
//! STL outputs are written to `outputs/csg/`.

mod bore;

use aequitas::systems::si::quantities::Volume;
use aequitas::systems::si::units::CubicMillimeter;
use gaia::domain::core::scalar::Point3r;
use gaia::domain::geometry::primitives::PrimitiveError;
use gaia::domain::geometry::primitives::{Cylinder, PrimitiveMesh};
use gaia::Cube;

fn main() -> Result<(), PrimitiveError> {
    let cube = Cube {
        origin: Point3r::origin(),
        width: 2.,
        height: 2.,
        depth: 2.,
    };
    let cylinder = Cylinder {
        base_center: Point3r::new(1., -0.5, 1.),
        radius: 0.6,
        height: 3.,
        segments: 64,
    };
    // The cylinder lies inside the square cross-section and crosses
    // both end planes. The triangulated cube has no volume deficit.
    let overlap = Volume::from_unit::<CubicMillimeter>(
        std::f64::consts::PI * cylinder.radius.powi(2) * cube.height,
    );
    let solid = Volume::from_unit::<CubicMillimeter>(cube.width * cube.height * cube.depth);
    bore::Bore {
        overlap,
        remainder: solid - overlap,
        host_deficit: Volume::from_base(0.),
    }
    .export("cube_cylinder", &cube.build()?, &cylinder)
}
