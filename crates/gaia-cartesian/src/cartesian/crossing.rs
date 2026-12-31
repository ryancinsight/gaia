//! Cartesian face crossings and adjacent-cell indexing.

use aequitas::systems::si::quantities::Length;

use super::face_coordinate;
use crate::quantity::{AxisSpacing, WorldPosition};

/// First face encountered along a ray from a cell.
#[derive(Clone, Copy, Debug)]
pub struct FaceCrossing {
    /// Nonnegative ray parameter. This is a distance for unit directions and
    /// is stored as a length of that parameter in metres. A non-unit direction
    /// keeps the same parameter the untyped kernel returned.
    pub distance: Length<f64>,
    /// Rounded coordinate of the selected outgoing face along its axis.
    ///
    /// This is an affine position along the axis (moving it to Aequitas
    /// `Position` is tracked in aequitas#212).
    pub coordinate: WorldPosition<f64>,
    /// Face axis in x, y, z order.
    pub axis: usize,
}

/// First outgoing face for a finite point inside the supplied voxel or on
/// its boundary, a finite nonzero direction, and positive finite spacings.
///
/// Zero direction components are parallel and cannot win. Ties between
/// computed outgoing distances, including overflow to positive infinity,
/// select x before y before z. The distance is the ray parameter and is in
/// the grid's length unit for a unit direction.
#[inline]
#[must_use]
pub fn first_crossing(
    pos: [WorldPosition<f64>; 3],
    dir: [f64; 3],
    cell: [usize; 3],
    spacing: [AxisSpacing<f64>; 3],
) -> FaceCrossing {
    crossing_in_cell::<false>(
        pos.map(WorldPosition::base),
        dir,
        cell,
        spacing.map(AxisSpacing::base),
    )
}

#[inline]
pub(super) fn crossing_in_cell<const BOUNDED: bool>(
    pos: [f64; 3],
    dir: [f64; 3],
    cell: [usize; 3],
    spacing: [f64; 3],
) -> FaceCrossing {
    let candidates = core::array::from_fn(|axis| {
        let component = dir[axis];
        if BOUNDED && component == 0.0 {
            return (f64::INFINITY, 0.0);
        }
        let offset = usize::from(component > 0.0);
        let plane = if BOUNDED {
            // The valid cell index is always below its axis count.
            cell[axis].wrapping_add(offset)
        } else {
            cell[axis].saturating_add(offset)
        };
        let coordinate = face_coordinate(plane, spacing[axis]);
        let distance = if component == 0.0 {
            f64::INFINITY
        } else {
            (coordinate - pos[axis]) / component
        };
        (distance, coordinate)
    });
    let [(tx, _), (ty, _), (tz, _)] = candidates;
    let mut axis = if tx <= ty && tx <= tz {
        0
    } else if ty <= tz {
        1
    } else {
        2
    };
    // Parallel axes and overflowing outgoing distances both use infinity.
    // Break that tie using only axes with an outgoing face.
    if candidates[axis].0 == f64::INFINITY && dir[axis] == 0.0 {
        axis = dir
            .iter()
            .position(|&component| component != 0.0)
            .unwrap_or(axis);
    }
    let (distance, coordinate) = candidates[axis];
    FaceCrossing {
        // `f64::max(-0.0, 0.0)` may return either zero (IEEE 754 leaves the
        // sign unspecified), so clamp explicitly: on-face crossings are `+0.0`
        // and NaN still maps to `+0.0` as before. `from_base` stores that bit
        // pattern unchanged.
        distance: Length::from_base(if distance > 0.0 { distance } else { 0.0 }),
        coordinate: WorldPosition::from_base(coordinate),
        axis,
    }
}

/// Find the adjacent cell across an indicated face of an in-bounds cell.
///
/// Returns `None` when the face lies on the outer boundary.
///
/// # Panics
///
/// Panics for an axis outside 0 through 2.
#[inline]
#[must_use]
pub fn adjacent(
    mut cell: [usize; 3],
    shape: [usize; 3],
    axis: usize,
    positive: bool,
) -> Option<[usize; 3]> {
    cell[axis] = if positive {
        cell[axis]
            .checked_add(1)
            .filter(|&index| index < shape[axis])?
    } else {
        cell[axis].checked_sub(1)?
    };
    Some(cell)
}
