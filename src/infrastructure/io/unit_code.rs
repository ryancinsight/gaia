//! The units of length that file formats have a name or a number for.

use crate::domain::core::length_unit::LengthUnit;

/// How a format states `unit`, and the unit to write coordinates in.
///
/// `codes` lists the units the format knows. A unit that is not among them is
/// written as the first.
pub(super) fn unit_code<C: Copy>(codes: &[(LengthUnit, C)], unit: LengthUnit) -> (LengthUnit, C) {
    *codes
        .iter()
        .find(|(known, _)| *known == unit)
        .unwrap_or(&codes[0])
}
