//! The unit of length that coordinates are stored in.
//!
//! aequitas states a unit as a type, which suits a quantity whose unit is known
//! when the code is written. The unit of a mesh is known when the program runs:
//! primitives are millimetres, channel builders metres, and one list of operands
//! or one writer takes both. [`LengthUnit`] is that choice as a value. It can
//! only be made from an aequitas unit, so scales and symbols keep one owner, and
//! it converts as `Length::from_unit` and `Length::in_unit` do, to the bit.

use aequitas::{
    dimension::Local,
    systems::si::{
        dimensions,
        quantities::{Area, Length, Volume},
        units::{Meter, Millimeter},
    },
    unit::{LinearUnit, LocalUnit, PowerOf},
    Quantity,
};
use eunomia::UnitScalar;
use leto::geometry::{Point3, Vector3};

use super::scalar::Scalar;

/// A length counted in the unit of the mesh it belongs to.
///
/// It has the arithmetic of a length and is not one in metres. The
/// [`LengthUnit`] of the mesh converts it, with [`LengthUnit::to_si`] and
/// [`LengthUnit::count`]. The type does not say which mesh that is.
///
/// ```
/// use aequitas::systems::si::{quantities::Area, units::SquareMillimeter};
/// use gaia::domain::core::length_unit::{LengthUnit, MeshLength};
///
/// let (width, height) = (MeshLength::from_base(3.0), MeshLength::from_base(4.0));
/// let area: Area = LengthUnit::default().to_si(width * height);
/// assert_eq!(area, Area::from_unit::<SquareMillimeter>(12.0));
/// ```
///
/// An area is not a length:
///
/// ```compile_fail,E0308
/// use gaia::domain::core::length_unit::MeshLength;
/// let edge = MeshLength::from_base(2.0);
/// let _ = edge * edge < edge;
/// ```
///
/// Nor is a length to the fourth power one squared (#283):
///
/// ```compile_fail,E0308
/// use gaia::domain::core::length_unit::MeshLength;
/// let edge = MeshLength::from_base(2.0);
/// let square = edge * edge;
/// let _ = square * square < square;
/// ```
///
/// Nor is a length of the mesh one in metres (#428):
///
/// ```compile_fail,E0308
/// use aequitas::systems::si::quantities::Length;
/// use gaia::domain::core::length_unit::MeshLength;
/// let _: Length = MeshLength::from_base(2.0);
/// ```
pub type MeshLength<T = f64> = Quantity<T, Local<dimensions::Length>>;

/// The reciprocal of a [`MeshLength`].
pub(crate) type PerMeshLength<T> = Quantity<T, Local<dimensions::ReciprocalLength>>;

/// An area counted in the square of the unit of the mesh.
pub type MeshArea<T = f64> = Quantity<T, Local<dimensions::Area>>;

/// A volume counted in the cube of the unit of the mesh.
pub type MeshVolume<T = f64> = Quantity<T, Local<dimensions::Volume>>;

/// A coordinate of a mesh, counted in the unit of the mesh.
///
/// `leto::geometry::metric` has its distances, and the products of the
/// differences of two:
///
/// ```
/// use gaia::domain::core::length_unit::{MeshArea, MeshLength, MeshPoint3};
/// use leto::geometry::metric::*;
///
/// let [a, b, c] = [[0.0; 3], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]].map(MeshPoint3::from_array);
/// let longest: MeshLength = b.distance(c);
/// let twice_area: MeshArea = (b - a).cross(c - a).norm();
/// assert_eq!((longest, twice_area), (MeshLength::from_base(5.0), MeshArea::from_base(12.0)));
/// ```
///
/// It is not a point in metres (#281):
///
/// ```compile_fail,E0308
/// use aequitas::systems::si::dimensions::Length;
/// use gaia::domain::core::length_unit::MeshPoint3;
/// use leto::geometry::Point3;
/// let _: Point3<f64, Length> = MeshPoint3::from_array([1.0, 2.0, 3.0]);
/// ```
///
/// And metres are not coordinates of a mesh (#316):
///
/// ```compile_fail,E0308
/// use aequitas::systems::si::quantities::Length;
/// use gaia::domain::core::length_unit::MeshPoint3;
/// let _ = MeshPoint3::from_quantities([Length::from_base(1e-3); 3]);
/// ```
pub type MeshPoint3<T = f64> = Point3<T, Local<dimensions::Length>>;

/// A displacement between two [`MeshPoint3`].
pub type MeshVector3<T = f64> = Vector3<T, Local<dimensions::Length>>;

/// The product of two [`MeshVector3`]: normal to both, and as long as the area of
/// the parallelogram between them.
pub type MeshAreaVector3<T = f64> = Vector3<T, Local<dimensions::Area>>;

/// The numbers of a stored `point`, which count the unit of its mesh.
#[inline]
pub(crate) fn mesh_point<T: Copy>(point: &Point3<T>) -> MeshPoint3<T> {
    MeshPoint3::from_array(*point.as_array())
}

/// The bare numbers of `point`, for storage and for untyped geometry.
#[inline]
pub(crate) fn untyped_point<T: Copy>(point: MeshPoint3<T>) -> Point3<T> {
    Point3::from_array(*point.as_array())
}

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LengthUnit(LocalUnit<dimensions::Length>);

impl LengthUnit {
    /// The unit of gaia's primitives, and of a mesh nothing else is said about.
    pub(crate) const MILLIMETRE: Self = Self::of::<Millimeter>();

    /// The unit of the channel builders, and of the files that prescribe one.
    pub(crate) const METRE: Self = Self::of::<Meter>();

    /// The aequitas unit `U`.
    #[must_use]
    pub const fn of<U: LinearUnit<dimensions::Length>>() -> Self {
        Self(LocalUnit::of::<U>())
    }

    /// The abbreviation aequitas gives the unit, such as `mm`.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        self.0.symbol()
    }

    /// The SI quantity that `count` states in this unit, or in its square or
    /// cube for an area or a volume. It is one multiplication, rounded once.
    #[inline]
    #[must_use]
    pub fn to_si<T: UnitScalar, D: PowerOf<dimensions::Length>>(
        self,
        count: Quantity<T, Local<D>>,
    ) -> Quantity<T, D> {
        self.0.to_si(count)
    }

    /// The count of this unit, or of its square or cube, that states `quantity`.
    #[inline]
    #[must_use]
    pub fn count<T: UnitScalar, D: PowerOf<dimensions::Length>>(
        self,
        quantity: Quantity<T, D>,
    ) -> Quantity<T, Local<D>> {
        self.0.count(quantity)
    }

    /// The length that `value` states in this unit.
    #[inline]
    #[must_use]
    pub fn length<T: UnitScalar>(self, value: T) -> Length<T> {
        self.to_si(Quantity::from_base(value))
    }

    /// The area that `value` states in squares of this unit.
    #[inline]
    #[must_use]
    pub fn area<T: UnitScalar>(self, value: T) -> Area<T> {
        self.to_si(Quantity::from_base(value))
    }

    /// The volume that `value` states in cubes of this unit.
    #[inline]
    #[must_use]
    pub fn volume<T: UnitScalar>(self, value: T) -> Volume<T> {
        self.to_si(Quantity::from_base(value))
    }

    /// The number that states `length` in this unit.
    #[inline]
    #[must_use]
    pub fn value_of<T: UnitScalar>(self, length: Length<T>) -> T {
        self.count(length).into_base()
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
    pub(crate) fn convert_point<T: Scalar>(
        self,
        point: MeshPoint3<T>,
        target: Self,
    ) -> MeshPoint3<T> {
        let convert = |value: T| {
            let value = eunomia::NumericElement::to_f64(value);
            <T as Scalar>::from_f64(self.convert(value, target))
        };
        MeshPoint3::from_array(point.as_array().map(convert))
    }
}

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
    /// decimal. The products `0.01 * 0.01 * 0.01` and `1e-6 * 1e-6 * 1e-6` are
    /// each one step away from it.
    #[test]
    fn squares_and_cubes_are_rounded_once() {
        let nearest = [
            (LengthUnit::METRE, 1.0, 1.0),
            (LengthUnit::of::<Centimeter>(), 1e-4, 1e-6),
            (LengthUnit::MILLIMETRE, 1e-6, 1e-9),
            (LengthUnit::of::<Prefixed<Micro, Meter>>(), 1e-12, 1e-18),
            (LengthUnit::of::<Inch>(), 6.4516e-4, 1.638_706_4e-5),
            (LengthUnit::of::<Foot>(), 0.092_903_04, 0.028_316_846_592),
        ];
        for (unit, square, cube) in nearest {
            assert_eq!(unit.area(1.0_f64).into_base(), square, "{unit}²");
            assert_eq!(unit.volume(1.0_f64).into_base(), cube, "{unit}³");
        }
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
        let point = MeshPoint3::from_array([16_777_215.0_f32, 0.1, 3.0]);
        let metres = LengthUnit::MILLIMETRE.convert_point(point, LengthUnit::METRE);
        assert_eq!(metres.x, 16_777.215_f32);
        assert_eq!(metres.y, (f64::from(0.1_f32) * 1e-3) as f32);
    }
}
