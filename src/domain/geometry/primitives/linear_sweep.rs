//! Linear-extrusion sweep primitive.
//!
//! Sweeps a closed 2D polygon profile along the +Y axis to produce a
//! watertight prismatic solid.
//!
//! ## Parametrisation
//!
//! Given a profile of `n` vertices `p_0 … p_{n-1}` in the XZ plane (y = 0),
//! the sweep extrudes them by `height` along +Y. The polygon must be
//! **simple**: no two vertices in the same place, and no two sides that share
//! more than a common corner. It may have notches of any shape. Its vertices
//! must be wound **counter-clockwise when viewed from −Y**, so that the bottom
//! cap faces downward (outward).
//!
//! ## Topology
//!
//! ```text
//! Faces = (n − 2)   (bottom cap)
//!       + (n − 2)   (top cap, the same triangles turned over)
//!       + 2·n       (lateral quads → 2 triangles each)
//! Total = 4n − 4    faces, on 2n vertices
//! ```
//!
//! The caps tile the profile: they are the fan from `p_0` where that covers
//! it, as for a convex profile, and a sweep-line triangulation otherwise.
//!
//! All faces carry `RegionId(1)`.
//!
//! ## Winding Convention
//!
//! Profile vertices are supplied in the XZ plane (y = 0).  They must be
//! ordered **CCW when viewed from −Y** (i.e. standard mathematical
//! counter-clockwise in the XZ plane with X right, Z up, looking in the +Y
//! direction, which is the same as CW if you think of X right, Z down).
//!
//! Concretely: the signed area of the profile computed as
//! `Σ (x_i · z_{i+1} − x_{i+1} · z_i) / 2` must be **positive** for a
//! valid (outward bottom normal) winding.  The builder checks this and
//! returns [`PrimitiveError::InvalidParam`] otherwise, as it does for a
//! profile that is not simple.
//!
//! ## Analytical Volume
//!
//! `V = A_profile × height`
//! where `A_profile` is the signed area of the polygon.
//!
//! ## Example
//!
//! ```rust
//! use gaia::{LinearSweep, primitives::PrimitiveMesh};
//!
//! // Square cross-section 2×2, swept 3 mm tall
//! let profile = vec![
//!     LinearSweep::pt(-1.0, -1.0),
//!     LinearSweep::pt( 1.0, -1.0),
//!     LinearSweep::pt( 1.0,  1.0),
//!     LinearSweep::pt(-1.0,  1.0),
//! ];
//! let mesh = LinearSweep { profile, height: 3.0 }.build().unwrap();
//! assert!(mesh.face_count() > 0);
//! ```

use eunomia::FloatElement;
use std::f64::consts::TAU;

use super::profile::winding;
use super::{require_positive, PrimitiveError, PrimitiveMesh};
use crate::domain::core::index::{RegionId, VertexId};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::polygon::PolygonTriangulator;
use crate::domain::geometry::predicates::Orientation;
use crate::domain::mesh::IndexedMesh;

// Re-use the 2-D point via f64 scalars.
/// 2-D point in the XZ plane.
pub type Point2 = leto::geometry::Point2<f64>;

/// Builds a watertight prismatic solid by linearly sweeping a 2D polygon
/// profile along the +Y axis.
///
/// # Invariants
///
/// - `profile.len() >= 3`
/// - Profile polygon is simple: its sides meet only at their common corners
/// - Profile polygon has positive signed area (CCW when viewed from −Y)
/// - `height > 0`
///
/// # Example
///
/// ```rust
/// use gaia::{LinearSweep, primitives::PrimitiveMesh};
///
/// let triangle = LinearSweep {
///     profile: vec![
///         LinearSweep::pt(-1.0, 0.0),
///         LinearSweep::pt( 1.0, 0.0),
///         LinearSweep::pt( 0.0, 1.732),
///     ],
///     height: 2.0,
/// };
/// let mesh = triangle.build().unwrap();
/// assert!(mesh.face_count() > 0);
/// ```
#[derive(Clone, Debug)]
pub struct LinearSweep {
    /// Profile vertices in the XZ plane (y = 0), ordered CCW when viewed
    /// from −Y.  The polygon is automatically closed (last vertex connects
    /// back to the first).
    pub profile: Vec<Point2>,
    /// Extrusion length along +Y (mm).
    pub height: f64,
}

impl LinearSweep {
    /// Convenience constructor for a profile point (x, z).
    #[must_use]
    pub fn pt(x: f64, z: f64) -> Point2 {
        Point2::new(x, z)
    }

    /// Build a regular n-gon (convex polygon) profile of the given radius.
    /// The first vertex is at angle 0 (i.e. `(radius, 0)` in XZ).
    #[must_use]
    pub fn regular_polygon(n: usize, radius: f64) -> Vec<Point2> {
        (0..n)
            .map(|i| {
                let a = f64::from_count(i) / f64::from_count(n) * TAU;
                Point2::new(radius * a.cos(), radius * a.sin())
            })
            .collect()
    }

    /// Compute the signed area of the profile polygon.
    ///
    /// Positive → CCW in XZ plane (correct winding for outward bottom normal).
    #[must_use]
    pub fn signed_area(profile: &[Point2]) -> f64 {
        // Taken about the first vertex, so that the distance of the profile
        // from the origin does not cost any digits.
        let Some((origin, rest)) = profile.split_first() else {
            return 0.0;
        };
        rest.windows(2)
            .map(|side| {
                let (a, b) = (side[0] - *origin, side[1] - *origin);
                a.x * b.y - b.x * a.y
            })
            .sum::<f64>()
            * 0.5
    }
}

impl Default for LinearSweep {
    /// Default: unit square (1×1) profile, 1 mm tall.
    fn default() -> Self {
        Self {
            profile: vec![
                Point2::new(-0.5, -0.5),
                Point2::new(0.5, -0.5),
                Point2::new(0.5, 0.5),
                Point2::new(-0.5, 0.5),
            ],
            height: 1.0,
        }
    }
}

impl PrimitiveMesh for LinearSweep {
    fn build(&self) -> Result<IndexedMesh, PrimitiveError> {
        build(self)
    }
}

fn build(s: &LinearSweep) -> Result<IndexedMesh, PrimitiveError> {
    require_positive("height", s.height)?;
    if winding(&s.profile)? != Orientation::Positive {
        let area = LinearSweep::signed_area(&s.profile);
        return Err(PrimitiveError::InvalidParam(format!(
            "profile signed area must be > 0 (CCW winding), got {area:.6}"
        )));
    }

    let n = s.profile.len();
    let region = RegionId::new(1);
    let mut mesh = IndexedMesh::new();

    // The outward normal of the side from vertex `i` to the next: the interior
    // of a counter-clockwise polygon is to its left, so (dz, −dx) points out.
    let side_normal = |i: usize| -> Vector3r {
        let side = s.profile[(i + 1) % n] - s.profile[i];
        Vector3r::new(side.y, 0.0, -side.x).normalize()
    };

    // Each profile vertex has one mesh vertex at the bottom and one at the
    // top, which the walls and the caps share. The vertices are the caller's,
    // and distinct, so none of them is welded.
    let mut before = side_normal(n - 1);
    let rails: Vec<[VertexId; 2]> = (0..n)
        .map(|i| {
            let after = side_normal(i);
            let both = before + after;
            let normal = if both.norm() > 1e-14 {
                both.normalize()
            } else {
                after
            };
            before = after;
            let point = &s.profile[i];
            [0.0, s.height]
                .map(|y| mesh.add_vertex_unique_deferred(Point3r::new(point.x, y, point.y), normal))
        })
        .collect();

    // ── Lateral surface ───────────────────────────────────────────────────────
    //
    // The wall below its diagonal runs along the bottom from `j` to `i`, and
    // the one above it along the top from `i` to `j`.
    for (i, &[bottom_i, top_i]) in rails.iter().enumerate() {
        let [bottom_j, top_j] = rails[(i + 1) % n];
        mesh.add_face_with_region(bottom_i, top_j, bottom_j, region);
        mesh.add_face_with_region(bottom_i, top_i, top_j, region);
    }

    // ── Caps ──────────────────────────────────────────────────────────────────
    //
    // A triangle in the order of the profile runs from `i` to `j` and faces
    // −Y, which is outward at the bottom. At the top it is turned over.
    let outline: Vec<Point3r> = rails
        .iter()
        .map(|&[bottom, _]| *mesh.vertices.position(bottom))
        .collect();
    let mut triangulator = PolygonTriangulator::default();
    let cap = triangulator.triangulate(&outline);
    for &[a, b, c] in cap {
        mesh.add_face_with_region(rails[a][0], rails[b][0], rails[c][0], region);
    }
    for &[a, b, c] in cap {
        mesh.add_face_with_region(rails[a][1], rails[c][1], rails[b][1], region);
    }

    Ok(mesh)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::watertight::check::check_watertight;
    use crate::infrastructure::storage::edge_store::EdgeStore;
    use crate::test_support::assert_rejects;

    #[test]
    fn linear_sweep_square_is_watertight() {
        // Square profile: 2×2, swept 3 mm tall → should be identical to a box
        let profile = vec![
            Point2::new(-1.0, -1.0),
            Point2::new(1.0, -1.0),
            Point2::new(1.0, 1.0),
            Point2::new(-1.0, 1.0),
        ];
        let mesh = LinearSweep {
            profile,
            height: 3.0,
        }
        .build()
        .unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_closed, "sweep must be closed");
        assert!(
            report.orientation_consistent,
            "sweep must be consistently oriented"
        );
        assert!(report.is_watertight, "sweep must be watertight");
        assert_eq!(report.euler_characteristic, Some(2), "genus-0 solid: χ=2");
    }

    #[test]
    fn linear_sweep_square_volume_correct() {
        // 2×2 square × 3 tall → volume = 4 × 3 = 12 mm³
        let profile = vec![
            Point2::new(-1.0, -1.0),
            Point2::new(1.0, -1.0),
            Point2::new(1.0, 1.0),
            Point2::new(-1.0, 1.0),
        ];
        let mesh = LinearSweep {
            profile,
            height: 3.0,
        }
        .build()
        .unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(
            report.signed_volume > 0.0,
            "outward normals → positive volume"
        );
        let expected = 12.0_f64; // exact for a box
        let error = (report.signed_volume - expected).abs() / expected;
        assert!(
            error < 1e-10,
            "square sweep volume must be exact, error={error:.2e}"
        );
    }

    #[test]
    fn linear_sweep_triangle_is_watertight() {
        // Equilateral-ish triangle
        let profile = vec![
            Point2::new(-1.0, 0.0),
            Point2::new(1.0, 0.0),
            Point2::new(0.0, 1.732),
        ];
        let mesh = LinearSweep {
            profile,
            height: 2.0,
        }
        .build()
        .unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_watertight, "triangular prism must be watertight");
        assert_eq!(report.euler_characteristic, Some(2));
    }

    #[test]
    fn linear_sweep_hexagonal_prism_watertight_and_volume_correct() {
        // Regular hexagon r=1, swept h=2 → A = 3√3/2 ≈ 2.5981, V ≈ 5.1962
        let n = 6_usize;
        let r = 1.0_f64;
        let h = 2.0_f64;
        let profile = LinearSweep::regular_polygon(n, r);
        let mesh = LinearSweep { profile, height: h }.build().unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_watertight, "hexagonal prism must be watertight");

        // Exact hexagon area: 3√3/2 * r²
        let expected_area = 3.0 * (3.0_f64).sqrt() / 2.0 * r * r;
        let expected_vol = expected_area * h;
        let error = (report.signed_volume - expected_vol).abs() / expected_vol;
        assert!(report.signed_volume > 0.0, "positive volume");
        assert!(
            error < 0.01,
            "hexagonal prism volume error {:.4}% < 1%",
            error * 100.0
        );
    }

    #[test]
    fn linear_sweep_rejects_cw_profile() {
        // CW profile (negative area) should be rejected
        let profile = vec![
            Point2::new(-1.0, 1.0),
            Point2::new(1.0, 1.0),
            Point2::new(1.0, -1.0),
            Point2::new(-1.0, -1.0),
        ];
        let result = LinearSweep {
            profile,
            height: 1.0,
        }
        .build();
        assert_rejects(
            &result,
            "invalid parameter: profile signed area must be > 0 (CCW winding), got -4.000000",
        );
    }

    #[test]
    fn linear_sweep_rejects_zero_height() {
        let profile = vec![
            Point2::new(-1.0, -1.0),
            Point2::new(1.0, -1.0),
            Point2::new(1.0, 1.0),
        ];
        let result = LinearSweep {
            profile,
            height: 0.0,
        }
        .build();
        assert_rejects(&result, "invalid parameter: height must be > 0, got 0");
    }

    #[test]
    fn linear_sweep_rejects_too_few_points() {
        let profile = vec![Point2::new(-1.0, -1.0), Point2::new(1.0, -1.0)];
        let result = LinearSweep {
            profile,
            height: 1.0,
        }
        .build();
        assert_rejects(&result, "segments must be >= 3, got 2");
    }
}
