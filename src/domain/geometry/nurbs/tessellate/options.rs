use crate::domain::core::scalar::Scalar;
use aequitas::systems::si::{quantities::Angle, units::Degree};

// Preserve the native UnitScalar operation when the quantity crate
// depends on a different Eunomia release.
#[inline]
fn degrees<T: Scalar>(value: T) -> Angle<T> {
    use aequitas::{systems::si::dimensions, unit::Unit};
    Angle::from_base(value.scale_by_factor(<Degree as Unit<dimensions::Angle>>::SCALE))
}

// TessellationOptions
// ---------------------------------------------------------------------------

/// Options controlling curvature-adaptive tessellation.
///
/// # Example
///
/// ```
/// use aequitas::systems::si::{quantities::Angle, units::Degree};
/// use gaia::domain::geometry::nurbs::TessellationOptions;
///
/// let options = TessellationOptions::<f64>::new()
///     .with_angular_tolerance(Angle::from_unit::<Degree>(2.0))
///     .with_min_segments(8);
/// assert_eq!(options.angular_tolerance, Angle::from_base(2.0_f64.to_radians()));
/// ```
///
/// A bare number does not say whether it counts degrees or radians, and does not
/// compile:
///
/// ```compile_fail,E0308
/// use gaia::domain::geometry::nurbs::TessellationOptions;
///
/// let options = TessellationOptions::<f64>::new().with_angular_tolerance(2.0);
/// ```
#[derive(Clone, Debug)]
pub struct TessellationOptions<T = f64> {
    /// Largest angle between adjacent surface normals or curve tangents that
    /// does not subdivide a cell or segment. Default: 5°.
    pub angular_tolerance: Angle<T>,
    /// Minimum number of segments per parametric direction (>= 1).
    /// The tessellation always produces at least this many divisions
    /// even on flat faces. Default: 4.
    pub min_segments: usize,
    /// Maximum additional recursion depth beyond `min_segments`. Default: 6.
    pub max_depth: usize,
}

impl<T: Scalar> Default for TessellationOptions<T> {
    fn default() -> Self {
        Self {
            angular_tolerance: degrees(T::from_int(5)),
            min_segments: 4,
            max_depth: 6,
        }
    }
}

impl<T: Scalar> TessellationOptions<T> {
    /// Create with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the largest angle between adjacent normals or tangents (builder
    /// pattern).
    #[must_use]
    pub fn with_angular_tolerance(mut self, angular_tolerance: Angle<T>) -> Self {
        self.angular_tolerance = angular_tolerance;
        self
    }

    /// [`with_angular_tolerance`](Self::with_angular_tolerance) in degrees.
    #[deprecated(
        since = "0.14.0",
        note = "use with_angular_tolerance, which takes an Angle"
    )]
    #[must_use]
    pub fn with_max_angle(self, deg: T) -> Self {
        self.with_angular_tolerance(degrees(deg))
    }

    /// Set the minimum number of parameter segments (builder pattern).
    #[must_use]
    pub fn with_min_segments(mut self, n: usize) -> Self {
        self.min_segments = n.max(1);
        self
    }
}

// ---------------------------------------------------------------------------
