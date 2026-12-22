use core::array::from_fn;

use aequitas::systems::si::quantities::{Length, ReciprocalLength};
use eunomia::FloatElement;

use crate::quantity::{AxisSpacing, WorldPosition};
use crate::sampling::scale_index;

/// Map a continuous index to world coordinates as `origin + direction * (spacing * index)`.
///
/// The origin is the world point of index zero. Direction rows follow world
/// axis order and columns follow index axis order. Spacing follows index axis
/// order. The caller supplies validated geometry. This operation does not clip
/// indices to a grid extent.
///
/// Positions and spacings are distinct types, so passing a spacing array where
/// an origin is required does not compile. Both still store an aequitas
/// [`Length`] until an affine position exists.
///
/// # Examples
///
/// ```
/// use gaia_cartesian::{index_to_world, AxisSpacing, WorldPosition};
///
/// let world = index_to_world(
///     [1.0, 2.0],
///     [10.0, 20.0].map(WorldPosition::from_base),
///     [4.0, 3.0].map(AxisSpacing::from_base),
///     &[[0.0, -1.0], [1.0, 0.0]],
/// );
/// assert_eq!(world.map(WorldPosition::base), [4.0, 24.0]);
/// ```
///
/// ```compile_fail
/// use gaia_cartesian::{index_to_world, AxisSpacing, WorldPosition};
///
/// let origin = [WorldPosition::from_base(10.0)];
/// let spacing = [AxisSpacing::from_base(4.0)];
/// let _ = index_to_world([1.0], spacing, origin, &[[1.0]]);
/// ```
#[inline]
#[must_use]
pub fn index_to_world<T: FloatElement, const D: usize>(
    index: [T; D],
    origin: [WorldPosition<T>; D],
    spacing: [AxisSpacing<T>; D],
    direction: &[[T; D]; D],
) -> [WorldPosition<T>; D] {
    index_to_world_raw(
        index,
        origin.map(WorldPosition::base),
        spacing.map(AxisSpacing::base),
        direction,
    )
    .map(WorldPosition::from_base)
}

/// Map a world point to a continuous index as `(inverse_direction * (point - origin)) / spacing`.
///
/// The origin and spacing follow [`index_to_world`]'s axis convention.
/// Prepare the inverse direction once with [`invert_direction`] and reuse it for
/// repeated queries. The caller supplies validated geometry, including nonzero
/// spacing. This operation does not assign a voxel or clip to a grid extent.
#[inline]
#[must_use]
pub fn world_to_index<T: FloatElement, const D: usize>(
    point: [WorldPosition<T>; D],
    origin: [WorldPosition<T>; D],
    spacing: [AxisSpacing<T>; D],
    inverse_direction: &[[T; D]; D],
) -> [T; D] {
    world_to_index_raw(
        point.map(WorldPosition::base),
        origin.map(WorldPosition::base),
        spacing.map(AxisSpacing::base),
        inverse_direction,
    )
}

/// Prepare the index-to-world linear coefficients for a batched transform.
///
/// Each row is a world output axis and each column is an index input axis.
/// Translation is applied separately. The caller supplies validated geometry.
/// A coefficient has the dimension of length because it scales a dimensionless
/// index.
#[inline]
#[must_use]
pub fn index_to_world_linear<T: FloatElement, const D: usize>(
    spacing: [AxisSpacing<T>; D],
    direction: &[[T; D]; D],
) -> [[Length<T>; D]; D] {
    index_to_world_linear_raw(spacing.map(AxisSpacing::base), direction)
        .map(|row| row.map(Length::from_base))
}

/// Prepare the world-to-index linear coefficients for a batched transform.
///
/// Each row is an index output axis and each column is a world input axis.
/// Subtract the origin before applying these coefficients. A coefficient is a
/// reciprocal length. The caller supplies validated geometry.
#[inline]
#[must_use]
pub fn world_to_index_linear<T: FloatElement, const D: usize>(
    spacing: [AxisSpacing<T>; D],
    inverse_direction: &[[T; D]; D],
) -> [[ReciprocalLength<T>; D]; D] {
    world_to_index_linear_raw(spacing.map(AxisSpacing::base), inverse_direction)
        .map(|row| row.map(ReciprocalLength::from_base))
}

/// Index to world for validated grids in one shared native length unit.
/// Preserve native units, including millimetres, without a round trip through metres.
#[inline]
#[must_use]
pub fn index_to_world_raw<T: FloatElement, const D: usize>(
    index: [T; D],
    origin: [T; D],
    spacing: [T; D],
    direction: &[[T; D]; D],
) -> [T; D] {
    let scaled = scale_index(index, spacing);
    let offset = apply_direction(direction, scaled);
    from_fn(|axis| origin[axis] + offset[axis])
}

/// World to index for validated grids in one shared native length unit.
/// Preserve native units, including millimetres, without a round trip through metres.
#[inline]
#[must_use]
pub fn world_to_index_raw<T: FloatElement, const D: usize>(
    point: [T; D],
    origin: [T; D],
    spacing: [T; D],
    inverse_direction: &[[T; D]; D],
) -> [T; D] {
    let offset = from_fn(|axis| point[axis] - origin[axis]);
    let rotated = apply_direction(inverse_direction, offset);
    from_fn(|axis| rotated[axis] / spacing[axis])
}

/// Index to world linear for validated grids in one shared native length unit.
/// Preserve native units, including millimetres, without a round trip through metres.
#[inline]
#[must_use]
pub fn index_to_world_linear_raw<T: FloatElement, const D: usize>(
    spacing: [T; D],
    direction: &[[T; D]; D],
) -> [[T; D]; D] {
    from_fn(|row| from_fn(|column| spacing[column] * direction[row][column]))
}

/// World to index linear for validated grids in one shared native length unit.
/// Preserve native units, including millimetres, without a round trip through metres.
#[inline]
#[must_use]
pub fn world_to_index_linear_raw<T: FloatElement, const D: usize>(
    spacing: [T; D],
    inverse_direction: &[[T; D]; D],
) -> [[T; D]; D] {
    from_fn(|row| from_fn(|column| inverse_direction[row][column] / spacing[row]))
}

#[inline]
fn apply_direction<T: FloatElement, const D: usize>(
    direction: &[[T; D]; D],
    offset: [T; D],
) -> [T; D] {
    from_fn(|row| {
        direction[row]
            .iter()
            .zip(&offset)
            .fold(T::ZERO, |sum, (&entry, &value)| sum + entry * value)
    })
}

/// Invert a direction matrix using partial-pivot Gauss–Jordan elimination.
///
/// Returns `None` for non-finite inputs or intermediate values, a zero pivot,
/// or a pivot whose absolute value is strictly below `minimum_pivot`. The
/// minimum must be finite and nonnegative. It is an absolute threshold in the
/// direction matrix's dimensionless scale. Reflected and nonorthogonal bases
/// are supported.
///
/// Row operations reduce the input to the identity while applying the same
/// operations to the identity on the right. In exact arithmetic the right-hand
/// matrix then multiplies the original direction to the identity.
#[must_use]
pub fn invert_direction<T: FloatElement, const D: usize>(
    mut direction: [[T; D]; D],
    minimum_pivot: T,
) -> Option<[[T; D]; D]> {
    if !minimum_pivot.is_finite()
        || minimum_pivot < T::ZERO
        || direction.iter().flatten().any(|entry| !entry.is_finite())
    {
        return None;
    }

    let mut inverse = [[T::ZERO; D]; D];
    for (axis, row) in inverse.iter_mut().enumerate() {
        row[axis] = T::ONE;
    }

    for column in 0..D {
        let mut pivot_row = column;
        let mut pivot_value = direction[column][column].abs();
        for (row, values) in direction.iter().enumerate().skip(column + 1) {
            let value = values[column].abs();
            if value > pivot_value {
                pivot_value = value;
                pivot_row = row;
            }
        }

        if pivot_value == T::ZERO || pivot_value < minimum_pivot {
            return None;
        }

        direction.swap(column, pivot_row);
        inverse.swap(column, pivot_row);
        let pivot = direction[column][column];
        for (entry, inverse_entry) in direction[column].iter_mut().zip(&mut inverse[column]) {
            *entry = *entry / pivot;
            *inverse_entry = *inverse_entry / pivot;
            if !entry.is_finite() || !inverse_entry.is_finite() {
                return None;
            }
        }

        let pivot_direction = direction[column];
        let pivot_inverse = inverse[column];
        for (row, (entries, inverse_entries)) in direction.iter_mut().zip(&mut inverse).enumerate()
        {
            if row == column {
                continue;
            }
            let factor = entries[column];
            for col in 0..D {
                entries[col] -= factor * pivot_direction[col];
                inverse_entries[col] -= factor * pivot_inverse[col];
                if !entries[col].is_finite() || !inverse_entries[col].is_finite() {
                    return None;
                }
            }
        }
    }

    Some(inverse)
}
