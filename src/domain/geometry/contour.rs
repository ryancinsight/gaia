//! Coordinate contracts shared by extraction and simplification.
//!
//! The quantities are Aequitas types. Re-export them so consumers can use
//! exactly the same provider version as Gaia.

use aequitas::systems::si::dimensions;
pub use aequitas::systems::si::{
    quantities::{IndexOffset, IndexPosition, Length, Position},
    units::Millimeter,
};

/// Continuous lattice coordinates, in column/row order for images.
pub type IndexPoint<R = f64> = [IndexPosition<R>; 2];
/// Physical coordinates. Use `point.map(|x| x.in_unit::<Millimeter>())`
/// at a default Gaia mesh boundary.
pub type WorldPoint<R = f64> = [Position<R>; 2];

mod private {
    pub trait Sealed {}
    impl Sealed for super::dimensions::IndexPosition {}
    impl Sealed for super::dimensions::Position {}
}

/// A point dimension and its corresponding displacement for contour distances.
/// Sealed to the two coordinate systems accepted by the extractor.
pub trait ContourDimension: private::Sealed {
    /// Dimension of the difference of two coordinates.
    type Offset;
}

impl ContourDimension for dimensions::IndexPosition {
    type Offset = dimensions::IndexOffset;
}

impl ContourDimension for dimensions::Position {
    type Offset = dimensions::Length;
}
