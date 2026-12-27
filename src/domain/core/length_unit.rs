//! The unit of length that coordinates are stored in.
//!
//! aequitas states a unit as a type, which suits a quantity whose unit is known
//! when the code is written. The unit of a mesh is known when the program runs:
//! primitives are millimetres, channel builders metres, and one list of operands
//! or one writer takes both. [`LengthUnit`] is that choice as a value. It can
//! only be made from an aequitas unit, so scales and symbols keep one owner, and
//! it converts as `Length::from_unit` and `Length::in_unit` do, to the bit.

use aequitas::systems::si::{
    dimensions,
    quantities::{Area, Length, Volume},
    units::{Meter, Millimeter},
};
use aequitas::unit::{LinearUnit, Product, Unit, UnitDimension};
use eunomia::UnitScalar;
use leto::geometry::Point3;

use super::scalar::Scalar;

/// An aequitas unit of length as a value.
///
/// Two units are equal if they have the same scale, whichever type they were
/// made from. The default is the millimetre, the unit of gaia's primitives.
///
/// ```
/// use aequitas::systems::si::{quantities::Length, units::{Meter, Millimeter}};
/// use gaia::LengthUnit;
///
/// let mm = LengthUnit::of::<Millimeter>();
/// assert_eq!(mm, LengthUnit::default());
/// assert_eq!(mm.symbol(), "mm");
/// assert_eq!(mm.length(3.0_f64), Length::from_unit::<Millimeter>(3.0));
/// assert_eq!(mm.value_of(Length::from_unit::<Meter>(2.0_f64)), 2000.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct LengthUnit {
    metres: f64,
    /// Behind a reference, so that a pool carries two words for its unit.
    detail: &'static Detail,
}

/// What converting a coordinate does not need.
#[derive(Debug)]
struct Detail {
    square_metres: f64,
    /// The scale of the cube of the unit, as aequitas rounds it. `metres` cubed
    /// is one step above `1e-6` for the centimetre.
    cubic_metres: f64,
    symbol: &'static str,
}

impl LengthUnit {
    /// The unit of gaia's primitives, and of a mesh nothing else is said about.
    pub(crate) const MILLIMETRE: Self = Self::of::<Millimeter>();

    /// The unit of the channel builders, and of the files that prescribe one.
    pub(crate) const METRE: Self = Self::of::<Meter>();

    /// The aequitas unit `U`.
    #[must_use]
    pub const fn of<U>() -> Self
    where
        U: LinearUnit<dimensions::Length> + UnitDimension<Dimension = dimensions::Length>,
    {
        Self {
            metres: <U as LinearUnit<dimensions::Length>>::SCALE,
            detail: const {
                &Detail {
                    square_metres: <Product<U, U> as Unit<dimensions::Area>>::SCALE,
                    cubic_metres: <Product<U, Product<U, U>> as Unit<dimensions::Volume>>::SCALE,
                    symbol: U::SYMBOL,
                }
            },
        }
    }

    /// The abbreviation aequitas gives the unit, such as `mm`.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        self.detail.symbol
    }

    /// The length that `value` states in this unit.
    #[inline]
    #[must_use]
    pub fn length<T: UnitScalar>(self, value: T) -> Length<T> {
        Length::from_base(value.scale_by_factor(self.metres))
    }

    /// The area that `value` states in squares of this unit.
    #[inline]
    #[must_use]
    pub fn area<T: UnitScalar>(self, value: T) -> Area<T> {
        Area::from_base(value.scale_by_factor(self.detail.square_metres))
    }

    /// The volume that `value` states in cubes of this unit.
    #[inline]
    #[must_use]
    pub fn volume<T: UnitScalar>(self, value: T) -> Volume<T> {
        Volume::from_base(value.scale_by_factor(self.detail.cubic_metres))
    }

    /// The number that states `length` in this unit.
    #[inline]
    #[must_use]
    pub fn value_of<T: UnitScalar>(self, length: Length<T>) -> T {
        length.into_base().divide_by_factor(self.metres)
    }

    /// `value` of this unit in `target`, untouched if they are the same.
    #[inline]
    pub(crate) fn convert(self, value: f64, target: Self) -> f64 {
        if self == target {
            value
        } else {
            target.value_of(self.length(value))
        }
    }

    /// `point` in `target`. The product is taken in `f64` and rounded once.
    #[inline]
    pub(crate) fn convert_point<T: Scalar>(self, point: &Point3<T>, target: Self) -> Point3<T> {
        let convert = |value: T| {
            let value = eunomia::NumericElement::to_f64(value);
            <T as Scalar>::from_f64(self.convert(value, target))
        };
        Point3::new(convert(point.x), convert(point.y), convert(point.z))
    }
}

impl PartialEq for LengthUnit {
    fn eq(&self, other: &Self) -> bool {
        self.metres.to_bits() == other.metres.to_bits()
    }
}

impl Eq for LengthUnit {}

impl Default for LengthUnit {
    fn default() -> Self {
        Self::MILLIMETRE
    }
}

impl std::fmt::Display for LengthUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(self.symbol())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::{
        Centimeter, CubicCentimeter, CubicMeter, CubicMillimeter, Foot, Inch, SquareCentimeter,
        SquareMeter, SquareMillimeter,
    };
    use aequitas::unit::{
        prefixes::{Micro, Milli},
        Prefixed,
    };

    /// The aequitas quantity is the reference: a consumer that converts with
    /// `Length` and gaia converting a mesh have to agree to the last bit, or
    /// faces that should be coplanar are not.
    #[test]
    fn a_conversion_is_the_one_aequitas_makes() {
        for value in [9.0, 0.1, 127.76, -42.735, 1e-7, 3e12] {
            assert_eq!(
                LengthUnit::MILLIMETRE.convert(value, LengthUnit::METRE),
                Length::from_unit::<Millimeter>(value).in_unit::<Meter>()
            );
            assert_eq!(
                LengthUnit::of::<Foot>().convert(value, LengthUnit::of::<Inch>()),
                Length::from_unit::<Foot>(value).in_unit::<Inch>()
            );
        }
    }

    /// The aequitas unit of volume is the reference here as well: a cell as large
    /// as a limit stated in it must not come out larger.
    #[test]
    fn a_volume_is_the_one_aequitas_states() {
        for value in [1.0, 1.0 / 6.0, 0.1, 127.76, 1e-9] {
            assert_eq!(
                LengthUnit::MILLIMETRE.volume(value),
                Volume::from_unit::<CubicMillimeter>(value)
            );
            assert_eq!(
                LengthUnit::of::<Centimeter>().volume(value),
                Volume::from_unit::<CubicCentimeter>(value)
            );
            assert_eq!(
                LengthUnit::METRE.volume(value),
                Volume::from_unit::<CubicMeter>(value)
            );
        }
        // One cubic inch is 16.387064 cm³ exactly.
        let inch = LengthUnit::of::<Inch>().volume(1.0_f64).into_base();
        assert!((inch - 16.387_064e-6).abs() <= 2.0 * f64::EPSILON * inch);
    }

    #[test]
    fn an_area_is_the_one_aequitas_states() {
        for value in [1.0, 0.5, 0.1, 127.76, 1e-9] {
            assert_eq!(
                LengthUnit::MILLIMETRE.area(value),
                Area::from_unit::<SquareMillimeter>(value)
            );
            assert_eq!(
                LengthUnit::of::<Centimeter>().area(value),
                Area::from_unit::<SquareCentimeter>(value)
            );
            assert_eq!(
                LengthUnit::METRE.area(value),
                Area::from_unit::<SquareMeter>(value)
            );
        }
    }

    /// Squares and cubes of the exact definitions, 1 in = 25.4 mm and
    /// 1 ft = 0.3048 m, worked out by hand. A literal is the nearest `f64` to its
    /// decimal, so this is one rounding, and a product of rounded scales is more:
    /// `0.01 * 0.01 * 0.01` and `1e-6 * 1e-6 * 1e-6` are not among these.
    #[test]
    fn squares_and_cubes_are_rounded_once() {
        let nearest = [
            (LengthUnit::METRE, 1.0, 1.0),
            (LengthUnit::of::<Centimeter>(), 1e-4, 1e-6),
            (LengthUnit::MILLIMETRE, 1e-6, 1e-9),
            (LengthUnit::of::<Prefixed<Micro, Meter>>(), 1e-12, 1e-18),
            (LengthUnit::of::<Inch>(), 6.4516e-4, 1.638_706_4e-5),
        ];
        for (unit, square, cube) in nearest {
            assert_eq!(unit.area(1.0_f64).into_base(), square, "{unit}²");
            assert_eq!(unit.volume(1.0_f64).into_base(), cube, "{unit}³");
        }

        let foot = LengthUnit::of::<Foot>();
        assert_eq!(foot.area(1.0_f64).into_base(), 0.092_903_04);
        // aequitas 0.14.1 multiplies the scale of the foot, and its cube comes
        // out as the next number above. An aequitas that rounds it once passes.
        let cube = foot.volume(1.0_f64).into_base();
        assert!(cube.to_bits().abs_diff(0.028_316_846_592_f64.to_bits()) <= 1);
    }

    #[test]
    fn a_unit_is_two_words() {
        assert_eq!(size_of::<LengthUnit>(), 2 * size_of::<f64>());
    }

    #[test]
    fn a_unit_is_its_scale_and_not_its_type() {
        assert_eq!(
            LengthUnit::of::<Prefixed<Milli, Meter>>(),
            LengthUnit::of::<Millimeter>()
        );
        assert_ne!(LengthUnit::of::<Meter>(), LengthUnit::of::<Millimeter>());
    }

    /// `x * 0.001 / 0.001` is not `x` for every `x`, so the same unit must not
    /// go through the scale at all.
    #[test]
    fn the_same_unit_changes_no_bit() {
        let mm = LengthUnit::MILLIMETRE;
        let value = (1..2000)
            .map(f64::from)
            .find(|&value| mm.value_of(mm.length(value)) != value)
            .expect("some value does not survive the round trip");
        assert_eq!(mm.convert(value, mm), value);
    }

    #[test]
    fn single_precision_points_are_rounded_once() {
        let point = Point3::new(16_777_215.0_f32, 0.1, 3.0);
        let metres = LengthUnit::MILLIMETRE.convert_point(&point, LengthUnit::METRE);
        assert_eq!(metres.x, 16_777.215_f32);
        assert_eq!(metres.y, (f64::from(0.1_f32) * 1e-3) as f32);
    }
}
