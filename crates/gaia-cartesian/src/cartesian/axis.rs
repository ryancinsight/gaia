//! Uniform axis sampling and cell lookup.

use super::face_coordinate;
use eunomia::{FloatElement, NumericElement, convert::IntegerTarget};

/// Evaluate the position of a possibly fractional sample index.
///
/// Index zero gives the origin of the lattice. Index, spacing and origin
/// are used directly in a fused multiply-add, with IEEE results for
/// nonfinite inputs. Callers choose a consistent length unit. Use
/// [`UniformAxis`] when validating a physical axis for cell lookup.
#[inline]
#[must_use]
pub fn sample_coordinate(index: f64, spacing: f64, origin: f64) -> f64 {
    index.scalar_fmadd(spacing, origin)
}

/// A validated, uniformly spaced axis with a translated origin.
///
/// Index zero denotes the lower face of the first cell. Cell `i` starts at
/// `sample_coordinate(i, spacing, origin)`. If rounding coincides two faces,
/// zero-width cells are skipped and an interior face selects the cell on its
/// higher-index side. Coordinates use one caller-selected length unit.
///
/// ```
/// use gaia_cartesian::UniformAxis;
///
/// let axis = UniformAxis::new(4, 0.25, -1.0).expect("valid axis");
/// assert_eq!(axis.bounds(), [-1.0, 0.0]);
/// assert_eq!(axis.locate(-0.5), Some(2));
/// assert_eq!(axis.locate(0.0), None);
/// assert_eq!(axis.locate_including_upper(0.0), Some(3));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniformAxis {
    pub(super) count: usize,
    pub(super) spacing: f64,
    pub(super) origin: f64,
    pub(super) upper: f64,
}

impl UniformAxis {
    /// Validate the count, spacing and lower and upper faces.
    ///
    /// Returns `None` for an empty axis, a count above 2^52, nonpositive or
    /// nonfinite spacing, a nonfinite origin or upper face, or an axis whose
    /// full physical extent rounds to zero.
    #[inline]
    #[must_use]
    pub fn new(count: usize, spacing: f64, origin: f64) -> Option<Self> {
        if !valid_count_and_spacing(count, spacing) || !origin.is_finite() {
            return None;
        }
        let upper = sample_coordinate(f64::from_count(count), spacing, origin);
        if !upper.is_finite() || upper <= origin {
            return None;
        }
        Some(Self {
            count,
            spacing,
            origin,
            upper,
        })
    }

    /// Return the lower and upper faces in physical coordinates.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> [f64; 2] {
        [self.origin, self.upper]
    }

    /// Test membership in the half-open interval `[lower, upper)`.
    #[inline]
    #[must_use]
    pub fn contains(&self, position: f64) -> bool {
        self.contains_with_upper::<false>(position)
    }

    /// Locate the cell containing a position in `[lower, upper)`.
    #[inline]
    #[must_use]
    pub fn locate(&self, position: f64) -> Option<usize> {
        self.locate_with_upper::<true, false>(position)
    }

    /// Locate the cell containing a position in `[lower, upper]`.
    ///
    /// An exact upper-face query returns the last cell. Interior face
    /// ownership is identical to [`Self::locate`].
    #[inline]
    #[must_use]
    pub fn locate_including_upper(&self, position: f64) -> Option<usize> {
        self.locate_with_upper::<true, true>(position)
    }

    #[inline]
    fn contains_with_upper<const INCLUDE_UPPER: bool>(&self, position: f64) -> bool {
        position >= self.origin
            && if INCLUDE_UPPER {
                position <= self.upper
            } else {
                position < self.upper
            }
    }

    #[inline]
    pub(super) fn locate_with_upper<const TRANSLATED: bool, const INCLUDE_UPPER: bool>(
        &self,
        position: f64,
    ) -> Option<usize> {
        if !self.contains_with_upper::<INCLUDE_UPPER>(position) {
            return None;
        }

        let last = self.count - 1;
        let local = if TRANSLATED {
            position - self.origin
        } else {
            position
        };
        let estimate = usize::from_truncated(local / self.spacing).min(last);
        if position < self.face::<TRANSLATED>(estimate) {
            // Face zero is the admitted lower bound, so estimate is positive.
            let previous = estimate - 1;
            if TRANSLATED && position < self.face::<true>(previous) {
                return Some(self.find_face(position, 0, previous - 1));
            }
            return Some(previous);
        }
        let next = estimate + 1;
        if next <= last && position >= self.face::<TRANSLATED>(next) {
            if TRANSLATED && next < last && position >= self.face::<true>(next + 1) {
                return Some(self.find_face(position, next + 1, last));
            }
            return Some(next);
        }
        Some(estimate)
    }

    #[inline]
    fn face<const TRANSLATED: bool>(&self, index: usize) -> f64 {
        if TRANSLATED {
            sample_coordinate(f64::from_count(index), self.spacing, self.origin)
        } else {
            face_coordinate(index, self.spacing)
        }
    }

    // Translation can collapse neighboring rounded faces or overflow the
    // local displacement. The rounded faces are monotone, so find the last
    // face at or below the position by bisection in those exceptional cases.
    #[cold]
    fn find_face(&self, position: f64, mut lower: usize, mut upper: usize) -> usize {
        while lower < upper {
            let middle = lower + (upper - lower).div_ceil(2);
            if position >= self.face::<true>(middle) {
                lower = middle;
            } else {
                upper = middle - 1;
            }
        }
        lower
    }
}

#[inline]
pub(super) fn valid_count_and_spacing(count: usize, spacing: f64) -> bool {
    count != 0
        && u64::try_from(count).is_ok_and(|cells| cells <= 1_u64 << 52)
        && spacing.is_finite()
        && spacing > 0.0
}
