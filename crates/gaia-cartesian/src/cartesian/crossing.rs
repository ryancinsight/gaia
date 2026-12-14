//! Cartesian face crossings and adjacent-cell indexing.

use super::face_coordinate;

/// First face encountered along a ray from a cell.
#[derive(Clone, Copy, Debug)]
pub struct FaceCrossing {
    /// Nonnegative ray parameter. This is a distance for unit directions.
    pub distance: f64,
    /// Rounded coordinate along the selected axis when the crossing is finite.
    pub coordinate: f64,
    /// Face axis in x, y, z order.
    pub axis: usize,
}

/// First outgoing face for a finite point inside the supplied voxel or on
/// its boundary, a finite nonzero direction, and positive finite spacings.
///
/// Only zero direction components are parallel. Ties select x before y
/// before z. The distance is the ray parameter and is in the grid's length
/// unit for a unit direction. An unrepresentable distance returns infinity.
#[inline]
#[must_use]
pub fn first_crossing(
    pos: [f64; 3],
    dir: [f64; 3],
    cell: [usize; 3],
    spacing: [f64; 3],
) -> FaceCrossing {
    crossing_in_cell::<false>(pos, dir, cell, spacing)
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
    let [(tx, x), (ty, y), (tz, z)] = candidates;
    let (distance, coordinate, axis) = if tx <= ty && tx <= tz {
        (tx, x, 0)
    } else if ty <= tz {
        (ty, y, 1)
    } else {
        (tz, z, 2)
    };
    FaceCrossing {
        // `f64::max(-0.0, 0.0)` may return either zero (IEEE 754 leaves the
        // sign unspecified), so clamp explicitly: on-face crossings are `+0.0`
        // and NaN still maps to `+0.0` as before.
        distance: if distance > 0.0 { distance } else { 0.0 },
        coordinate,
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
