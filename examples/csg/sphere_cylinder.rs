//! CSG Sphere–Cylinder: union, intersection, and difference
//!
//! A unit sphere (r = 1 mm) and a tall cylinder (r = 0.4 mm, h = 3 mm)
//! sharing a common Y axis.  The cylinder base is at `(0, −1.5, 0)` and the
//! top at `(0, 1.5, 0)`, extending 0.5 mm past each sphere pole.  The
//! cylinder therefore protrudes cleanly through the sphere surface at both
//! ends.  Both operands are curved, so the **Mesh Arrangement pipeline** is
//! used automatically.
//!
//! ## Geometry
//!
//! ```text
//! Sphere   A : centre (0,0,0),    r = 1 mm     V_A = 4π/3 ≈ 4.1888 mm³
//! Cylinder B : base   (0,−1.5,0), r = 0.4 mm,
//!              h = 3 mm           V_B = π·r²·h = π·0.16·3 ≈ 1.5080 mm³
//! ```
//!
//! With z = √(R² − r²), the intersection includes the central cylinder
//! and two spherical caps. Integrating cylindrical shells gives
//! 4π ∫₀ʳ s √(R² − s²) ds = 4π(R³ − z³)/3.
//!
//! | Operation | Continuous volume (mm³) | Euler characteristic |
//! |-----------|------------------------|----------------------|
//! | Union | 4.7328 | 2 |
//! | Intersection | 0.9640 | 2 |
//! | Difference | 3.2248 | 0 |
//!
//! ## Run
//!
//! ```sh
//! cargo run -p gaia-mesh --example csg_sphere_cylinder
//! ```
//!
//! STL outputs are written to `outputs/csg/`.

mod bore;

use aequitas::systems::si::quantities::Volume;
use aequitas::systems::si::units::CubicMillimeter;
use gaia::domain::core::scalar::Point3r;
use gaia::domain::core::scalar::Scalar;
use gaia::domain::geometry::primitives::PrimitiveError;
use gaia::domain::geometry::primitives::UvSphere;
use gaia::domain::geometry::primitives::{Cylinder, PrimitiveMesh};

fn inputs() -> (UvSphere, Cylinder) {
    let sphere = UvSphere {
        radius: 1.,
        center: Point3r::origin(),
        stacks: 64,
        segments: 32,
    };
    let cylinder = Cylinder {
        base_center: Point3r::new(0., -1.5, 0.),
        radius: 0.4,
        height: 3.,
        segments: 64,
    };
    (sphere, cylinder)
}

fn main() -> Result<(), PrimitiveError> {
    let (sphere, cylinder) = inputs();
    reference(&sphere, &cylinder).export("sphere_cylinder", &sphere.build()?, &cylinder)
}

/// For the concentric, fully spanning bore shown above, 0 < r < R.
/// Factor R³ − z³ using R − z = r²/(R + z) to avoid subtracting
/// nearly equal volumes for a thin cylinder.
fn reference(sphere: &UvSphere, cylinder: &Cylinder) -> bore::Bore {
    let big = sphere.radius;
    let r = cylinder.radius;
    let z = ((big - r) * (big + r)).sqrt();
    let factor = 4. * std::f64::consts::PI / 3.;
    // A latitude strip with end radii a,b and height h has interpolated
    // squared-radius integral h(a²+ab+b²)/3. The sphere exceeds this by
    // h times the squared meridian chord divided by 6. Summing the strip
    // heights gives 2R, so the missing fraction is sin²(π/(2·stacks)).
    // Bound that by its squared angle, then add the polygon deficit.
    let half_step = std::f64::consts::FRAC_PI_2 / <f64 as Scalar>::from_usize(sphere.stacks);
    let loss = bore::polygon_loss(sphere.segments) + half_step.powi(2);
    bore::Bore {
        overlap: Volume::from_unit::<CubicMillimeter>(factor * r * r * (big + z * z / (big + z))),
        remainder: Volume::from_unit::<CubicMillimeter>(factor * z.powi(3)),
        host_deficit: Volume::from_unit::<CubicMillimeter>(factor * big.powi(3) * loss),
    }
}

#[cfg(test)]
#[path = "bore/tests.rs"]
mod tests;
