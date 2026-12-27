//! Triangle quality measurement.
//!
//! # Radius-Edge Ratio
//!
//! The primary quality metric for Ruppert's algorithm is the radius-edge ratio:
//!
//! $$\rho(t) = \frac{R(t)}{l_{\min}(t)}$$
//!
//! where $R(t)$ is the circumradius and $l_{\min}(t)$ is the shortest edge
//! length of triangle $t$.
//!
//! # Theorem — Minimum Angle Relationship
//!
//! **Statement**: For a triangle $t$,
//!
//! $$\rho(t) = \frac{1}{2 \sin(\alpha_{\min})}$$
//!
//! where $\alpha_{\min}$ is the minimum interior angle.
//!
//! **Proof sketch**: By the law of sines, each edge $a$ opposite angle $A$
//! satisfies $\frac{a}{\sin A} = 2R$.  The shortest edge is opposite the
//! smallest angle, so $l_{\min} = 2R \sin(\alpha_{\min})$.
//! Hence $\rho = R / (2R \sin \alpha_{\min}) = 1 / (2 \sin \alpha_{\min})$.
//!
//! # Consequence
//!
//! A bound $\rho \leq B$ implies $\alpha_{\min} \geq \arcsin(1/(2B))$.
//!
//! | $B$ | $\alpha_{\min}$ (degrees) |
//! |-----|---------------------------|
//! | $\sqrt{2} \approx 1.414$ | 20.7° |
//! | $1.0$ | 30.0° |
//! | $0.58$ | 59.3° (near equilateral) |

use crate::application::delaunay::dim2::pslg::vertex::PslgVertex;
use aequitas::systems::si::quantities::Angle;

/// Law-of-sines denominator in the circumradius formula `R = abc / (4A)`.
const CIRCUMRADIUS_AREA_FACTOR: f64 = 4.0;
/// Law-of-cosines denominator factor `2ab` for the interior-angle cosine.
const LAW_OF_COSINES_DENOMINATOR_FACTOR: f64 = 2.0;
/// Clamp lower bound for cosine values before `acos`.
const MIN_COSINE: f64 = -1.0;
/// Clamp upper bound for cosine values before `acos`.
const MAX_COSINE: f64 = 1.0;

/// Quality metrics for a single triangle.
#[derive(Debug, Clone, Copy)]
pub struct TriangleQuality {
    /// The circumradius.
    pub circumradius: f64,
    /// The shortest edge length.
    pub shortest_edge: f64,
    /// The radius-edge ratio $R / l_{\min}$.
    pub radius_edge_ratio: f64,
    /// The minimum interior angle in radians.
    #[deprecated(since = "0.14.0", note = "use min_angle(), which returns an Angle")]
    pub min_angle_rad: f64,
    /// The area.
    pub area: f64,
}

impl TriangleQuality {
    /// Compute quality metrics for the triangle `(a, b, c)`.
    ///
    /// Uses scale-relative tolerances for degenerate-triangle detection so
    /// that the metric is stable across different coordinate magnitudes.
    ///
    /// # Degenerate Detection
    ///
    /// A triangle is considered degenerate (circumradius = ∞, ratio = ∞)
    /// when its signed area satisfies $|A| \leq \ell_{\max}^2 \cdot 10^{-14}$,
    /// where $\ell_{\max}$ is the longest edge length.  The threshold has no
    /// absolute part, so scaling a triangle scales its lengths and leaves its
    /// ratio and angles as they are.
    #[expect(deprecated, reason = "the raw field stays filled until it is removed")]
    #[inline]
    #[must_use]
    pub fn compute(a: &PslgVertex, b: &PslgVertex, c: &PslgVertex) -> Self {
        let (abx, aby) = (b.x - a.x, b.y - a.y);
        let (bcx, bcy) = (c.x - b.x, c.y - b.y);
        let (cax, cay) = (a.x - c.x, a.y - c.y);

        let lab_sq = abx * abx + aby * aby;
        let lbc_sq = bcx * bcx + bcy * bcy;
        let lca_sq = cax * cax + cay * cay;

        let lab = lab_sq.sqrt();
        let lbc = lbc_sq.sqrt();
        let lca = lca_sq.sqrt();

        let shortest = lab.min(lbc).min(lca);
        let longest_sq = lab_sq.max(lbc_sq).max(lca_sq);

        // Signed area (CCW positive).
        let area_2 = abx * (c.y - a.y) - aby * (c.x - a.x);
        let area = area_2.abs() * 0.5;

        // Scale-relative degenerate threshold.
        let area_tol = longest_sq * 1e-14;

        // Circumradius: R = (a * b * c) / (4 * area)
        let circumradius = if area > area_tol {
            (lab * lbc * lca) / (CIRCUMRADIUS_AREA_FACTOR * area)
        } else {
            f64::INFINITY
        };

        let edge_tol = longest_sq.sqrt() * 1e-14;
        let ratio = if shortest > edge_tol {
            circumradius / shortest
        } else {
            f64::INFINITY
        };

        // Minimum angle via law of cosines.
        let min_angle = Self::min_interior_angle(lab, lbc, lca);

        Self {
            circumradius,
            shortest_edge: shortest,
            radius_edge_ratio: ratio,
            min_angle_rad: min_angle,
            area,
        }
    }

    /// Check if the triangle quality satisfies the given radius-edge ratio bound.
    #[inline]
    #[must_use]
    pub fn is_good(&self, max_ratio: f64) -> bool {
        self.radius_edge_ratio <= max_ratio
    }

    /// The minimum interior angle.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[inline]
    #[must_use]
    pub fn min_angle(&self) -> Angle<f64> {
        Angle::from_base(self.min_angle_rad)
    }

    /// Minimum angle in degrees.
    #[deprecated(since = "0.14.0", note = "use min_angle(), which returns an Angle")]
    #[inline]
    #[must_use]
    pub fn min_angle_deg(&self) -> f64 {
        self.min_angle().into_base().to_degrees()
    }

    #[inline]
    fn min_interior_angle(ab: f64, bc: f64, ca: f64) -> f64 {
        // Angle at A (between edges AB and CA): cos A = (AB² + CA² - BC²) / (2·AB·CA)
        let cos_a = (ab * ab + ca * ca - bc * bc) / (LAW_OF_COSINES_DENOMINATOR_FACTOR * ab * ca);
        let cos_b = (ab * ab + bc * bc - ca * ca) / (LAW_OF_COSINES_DENOMINATOR_FACTOR * ab * bc);
        let cos_c = (bc * bc + ca * ca - ab * ab) / (LAW_OF_COSINES_DENOMINATOR_FACTOR * bc * ca);

        let angle_a = cos_a.clamp(MIN_COSINE, MAX_COSINE).acos();
        let angle_b = cos_b.clamp(MIN_COSINE, MAX_COSINE).acos();
        let angle_c = cos_c.clamp(MIN_COSINE, MAX_COSINE).acos();

        angle_a.min(angle_b).min(angle_c)
    }
}
