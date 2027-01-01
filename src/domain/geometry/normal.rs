//! Normal computation for triangles and polygon fans — generic over `T: Scalar`.

use crate::domain::core::scalar::Scalar;
use aequitas::systems::si::quantities::Angle;
use leto::geometry::{Point3, Vector3};

mod expansion;
mod reduction;
use expansion::ExactSum;
pub(crate) use reduction::direction;
use reduction::direction_of_sum;

/// Compute the face normal of a triangle (CCW winding → outward).
///
/// Returns `None` if the triangle is degenerate; see [`triangle_cross`] for the
/// condition.
///
/// # Example
///
/// ```
/// use gaia::domain::geometry::normal::triangle_normal;
/// use leto::geometry::{Point3, Vector3};
///
/// // A face with 1 µm edges, stored in metres.
/// let (o, h) = (Point3::new(0.0_f32, 0.0, 0.0), 1e-6_f32);
/// let normal = triangle_normal(&o, &Point3::new(h, 0.0, 0.0), &Point3::new(0.0, h, 0.0));
/// assert_eq!(normal, Some(Vector3::new(0.0, 0.0, 1.0)));
/// ```
#[inline]
#[must_use]
pub fn triangle_normal<T: Scalar>(
    a: &Point3<T>,
    b: &Point3<T>,
    c: &Point3<T>,
) -> Option<Vector3<T>> {
    triangle_cross(a, b, c).map(|(cross, len)| cross / len)
}

/// The cross product `(b − a) × (c − a)` of a triangle and its length (twice
/// the area), or `None` if the triangle is degenerate.
///
/// The one degeneracy gate for triangles: [`triangle_normal`], vertex-normal
/// recomputation and the removal of degenerate faces all use it, so a face is
/// either degenerate everywhere or nowhere.
///
/// # Condition
///
/// A triangle is degenerate when its shortest altitude is at most
/// `4 T::EPSILON` times its longest edge, that is when
/// `|cross| ≤ 4 ε L²`. Both sides are areas, so the unit of length does not
/// matter: the condition holds for a triangle exactly if it holds for its image
/// under any scaling by a power of two that keeps the squared edges in the
/// normal range of `T`. The order of the corners does not matter either, up to
/// the rounding of `|cross|`.
///
/// The factor is where the computed direction stops being meaningful. Each
/// component `p − q` of the cross product takes three roundings per product and
/// one for the difference, so its error is at most `2 ε (|p| + |q|)`. By the
/// Cauchy–Schwarz inequality the error vector is no longer than
/// `2 √2 ε |b − a| |c − a| < 3 ε L²`. A triangle that passes therefore has a
/// normal within 45° of that of its stored corners, and the error falls in
/// proportion as the altitude grows; one that fails may have any.
#[inline]
#[must_use]
pub fn triangle_cross<T: Scalar>(
    a: &Point3<T>,
    b: &Point3<T>,
    c: &Point3<T>,
) -> Option<(Vector3<T>, T)> {
    let (ab, ac) = (b - a, c - a);
    let cross = ab.cross(ac);
    let len = length(cross);
    let (first, second) = (ab.norm_squared(), ac.norm_squared());
    // `L² ≤ 2 (|ab|² + |ac|²)` spares most triangles the third edge.
    if len <= T::from_int(8) * T::EPSILON * (first + second) {
        let longest_squared = first.max_scalar(second).max_scalar((c - b).norm_squared());
        if len <= T::from_int(4) * T::EPSILON * longest_squared {
            return None;
        }
    }
    Some((cross, len))
}

/// Length of a vector, by the plain root of its square wherever that neither
/// overflows nor loses a component to underflow. `Vector3::norm` scales by the
/// largest component first, which takes three divisions.
#[inline]
fn length<T: Scalar>(vector: Vector3<T>) -> T {
    plain_length(vector).unwrap_or_else(|| scaled_length(vector))
}

#[inline]
fn plain_length<T: Scalar>(vector: Vector3<T>) -> Option<T> {
    let square = vector.norm_squared();
    // What underflows is less than the least normal value, and that is below
    // `EPSILON^5` in both precisions.
    let least = T::EPSILON * T::EPSILON * T::EPSILON * T::EPSILON;
    (square > least && <T as eunomia::NumericElement>::is_finite(square)).then(|| square.sqrt())
}

/// The same root after an exact scaling by a power of two, so that the bits of
/// the result do not depend on the unit of length either, and `Vector3::norm`
/// for what is left.
#[cold]
fn scaled_length<T: Scalar>(vector: Vector3<T>) -> T {
    let down = T::EPSILON * T::EPSILON;
    [T::from_int(1) / down, down]
        .into_iter()
        .find_map(|scale| plain_length(vector * scale).map(|length| length / scale))
        .unwrap_or_else(|| vector.norm())
}

/// Area-weighted normal of a triangle (magnitude = 2 × area).
///
/// Cheaper than `triangle_normal` when the caller only needs the direction sign,
/// not the unit normal.
#[inline]
#[must_use]
pub fn triangle_area_normal<T: Scalar>(a: &Point3<T>, b: &Point3<T>, c: &Point3<T>) -> Vector3<T> {
    let ab = b - a;
    let ac = c - a;
    ab.cross(ac)
}

/// Centroid (arithmetic mean) of a triangle.
///
/// Canonical SSOT implementation — used by CSG classify, GWN, and channel builders.
///
/// # Contract
///
/// Let `u` be the unit roundoff of `T` (`2^-24` for `f32`, `2^-53` for `f64`;
/// IEEE 754 round-to-nearest) and let `mean` be the real-number mean of the
/// three stored coordinates. Per coordinate:
///
/// - When the raw sum `(a + b) + c` is finite, the result is that sum times
///   the rounded `1/3`, bit for bit as before. No accuracy claim is added.
/// - When the raw sum overflows and every coordinate of all three vertices is
///   finite, the result is finite instead of infinity and obeys the bound
///   below. The tests also check it stays within the range of the inputs.
/// - When any input vertex is nonfinite, every coordinate keeps the legacy
///   result, including NaN and infinity propagation.
///
/// On the overflow path, three equal coordinates give that coordinate exactly;
/// on the finite-sum path the legacy `(3x) * (1/3)` rounding applies and may
/// differ from `x` by one ulp. No result is claimed to be the correctly rounded
/// mean: the bounds below apply, and some results are one ulp from it.
///
/// # Recovery error bound
///
/// Sort the coordinate as `lo <= m <= hi`. Each operation `x op y` is modelled
/// as `(x op y)(1 + d)` with `|d| <= u` for correctly rounded IEEE 754
/// operations that neither overflow nor underflow; terms of order `u^2` are
/// dropped. No error-free transformation is used here.
///
/// Size of the mean. Let `p`, `q`, `r` be the coordinates in addition order and
/// `ulp` the spacing just below `MAX`. Round-to-nearest overflows only when
/// the exact result has magnitude at least `MAX + ulp / 2`. If `p + q`
/// overflows, `|p + q| >= MAX + ulp / 2` and `|r| <= MAX`, so
/// `|p + q + r| >= ulp / 2`. Otherwise `t = fl(p + q)` is finite, the sum
/// `t + r` overflows, and `|t - (p + q)| <= ulp / 2`, so
/// `|p + q + r| >= MAX`. Hence `|mean| >= ulp / 6` whenever the sum overflows
/// (above `2^101` for `f32`, `2^968` for `f64`), so half a smallest subnormal
/// of underflow error is negligible against the bounds below.
///
/// - Same sign (`lo >= 0` or `hi <= 0`): the result is
///   `m + ((lo - m) + (hi - m)) / 3`. The two differences have opposite signs,
///   so neither they nor their sum overflow. Their rounding errors, the sum
///   and the division by 3 each contribute at most `u (hi - lo) / 3`
///   (`|lo - m| + |hi - m| = hi - lo`), and the final addition adds
///   `u |mean|`. For same-sign coordinates `hi - lo <= max(|lo|, |hi|) <=
///   3 |mean|`, giving `|result - mean| <= 4u |mean|`. Equal coordinates give
///   zero differences and the exact result `m`.
/// - Mixed signs (`lo < 0 < hi`): `lo + hi` cannot overflow, so it is formed
///   first and cancels large opposite coordinates before scaling. If adding
///   `m` stays finite the result is that sum times the rounded `1/3`, with
///   `|result - mean| <= u (|lo + hi| / 3 + 3 |mean|)`. Otherwise `lo + hi` and
///   `m` share a sign and `(lo + hi) / 3 + m / 3` gives
///   `|result - mean| <= 3u |mean|`.
///
/// The cold path is entered only after the plain sum is nonfinite, so ordinary
/// inputs pay one finiteness test per coordinate.
#[inline]
#[must_use]
pub fn triangle_centroid<T: Scalar>(a: &Point3<T>, b: &Point3<T>, c: &Point3<T>) -> Point3<T> {
    let third = <T as Scalar>::from_f64(1.0 / 3.0);
    Point3::new(
        centroid_component::<T, 0>(a, b, c, third),
        centroid_component::<T, 1>(a, b, c, third),
        centroid_component::<T, 2>(a, b, c, third),
    )
}

#[inline]
fn centroid_component<T: Scalar, const AXIS: usize>(
    a: &Point3<T>,
    b: &Point3<T>,
    c: &Point3<T>,
    third: T,
) -> T {
    let sum = a[AXIS] + b[AXIS] + c[AXIS];
    let center = sum * third;
    if <T as eunomia::NumericElement>::is_finite(sum) {
        center
    } else {
        recover_centroid_component::<T, AXIS>(a, b, c, center, third)
    }
}

#[cold]
#[inline]
fn recover_centroid_component<T: Scalar, const AXIS: usize>(
    a: &Point3<T>,
    b: &Point3<T>,
    c: &Point3<T>,
    center: T,
    third: T,
) -> T {
    if !(finite_point(a) & finite_point(b) & finite_point(c)) {
        return center;
    }
    let (mut a, mut b, mut c) = (a[AXIS], b[AXIS], c[AXIS]);
    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    if b > c {
        core::mem::swap(&mut b, &mut c);
    }
    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    let three = T::from_int(3);
    let zero = T::from_int(0);
    if a >= zero || c <= zero {
        // Same-sign endpoints have finite median-relative differences with
        // opposite signs. Recentring also retains an equal-coordinate mean
        // exactly, instead of rounding three individually divided endpoints.
        return b + ((a - b) + (c - b)) / three;
    }
    // Opposite extremes cannot overflow when added.
    let extremes = a + c;
    // Cancel opposite extremes before scaling, preserving small residuals.
    let ordered_sum = extremes + b;
    if <T as eunomia::NumericElement>::is_finite(ordered_sum) {
        ordered_sum * third
    } else {
        // Only two same-sign finite terms remain. Their divided sum is
        // bounded by 2*MAX/3 and neither can be a tiny cancellation term.
        extremes / three + b / three
    }
}

#[inline]
fn finite_point<T: Scalar>(point: &Point3<T>) -> bool {
    <T as eunomia::NumericElement>::is_finite(point.x)
        & <T as eunomia::NumericElement>::is_finite(point.y)
        & <T as eunomia::NumericElement>::is_finite(point.z)
}

/// Newell's method for computing the normal of a polygon with ≥3 vertices.
///
/// Robust for non-planar polygons and concave cases.
/// Returns `None` if the polygon is degenerate.
///
/// # Contract
///
/// - Finite accumulated components give the direction of the plain sum bit
///   for bit, rounding error included: a distant polygon whose sums stay finite
///   is not corrected, only recognized as degenerate once its sum is all
///   rounding error. A nonfinite vertex also gives the result of the plain sum,
///   so NaN and infinity propagate.
/// - Otherwise a cold path recomputes the Newell sum `S` as the fan anchored
///   at the first vertex, scaled by a power of two `c^2 <= 1` under which no
///   operation overflows. Differences from the anchor are unevaluated pairs
///   (Two-Diff, section 2.3), each product carries its rounding error
///   (Theorem 18, computed fused) and each sum is a floating expansion
///   (Grow-Expansion, Theorem 10). For `n` vertices and the least positive
///   subnormal `eta`, each expansion is within `16 (n - 2) eta` of `c^2 S`,
///   and equals it when `c = 1` and no product error lies below `eta`.
///   Dividing by `c^2`, terms of `S` below `eta / c^2` are lost: a polygon
///   whose sum is that small beside differences that large can be reported
///   degenerate or misdirected.
/// - The polygon is degenerate when `S` cannot be told from zero, whatever
///   the unit of length. A finite sum of `n` terms carries an error of up to
///   `(n + 2) EPSILON / 2` times the sum of the magnitudes of its terms: three
///   roundings per term and one per addition. It is degenerate when its length
///   is not above that. On the cold path the sum is exact up to the bound
///   above, and only a zero one is degenerate. A length that overflows is not
///   degenerate, so a direction is returned even where `S` is not
///   representable.
/// - Expansion values all below 1 are first multiplied by `1 / EPSILON`,
///   exactly, so their length is never subnormal. Summing each expansion, the
///   length and the division round; no bound on those is stated here.
///
/// Sections and theorems are those of J. R. Shewchuk, "Adaptive Precision
/// Floating-Point Arithmetic and Fast Robust Geometric Predicates", Discrete
/// & Computational Geometry 18(3):305-363, 1997 (report CMU-CS-96-140R).
#[inline]
pub fn newell_normal<T: Scalar>(vertices: &[Point3<T>]) -> Option<Vector3<T>> {
    if vertices.len() < 3 {
        return None;
    }
    let mut normal = Vector3::<T>::zeros();
    let n = vertices.len();
    // Error of one operation, scaled into each term so that it cannot overflow.
    let half_epsilon = T::EPSILON / T::from_int(2);
    let mut error = <T as eunomia::NumericElement>::ZERO;
    for i in 0..n {
        let curr = &vertices[i];
        let next = &vertices[(i + 1) % n];
        let terms = [
            (curr.y - next.y) * (curr.z + next.z),
            (curr.z - next.z) * (curr.x + next.x),
            (curr.x - next.x) * (curr.y + next.y),
        ];
        for (axis, term) in terms.into_iter().enumerate() {
            normal[axis] += term;
            error += term.abs() * half_epsilon;
        }
    }
    if ![normal.x, normal.y, normal.z]
        .into_iter()
        .all(<T as eunomia::NumericElement>::is_finite)
    {
        return recover_newell(vertices, normal);
    }
    let len = normal.norm();
    if len <= error * T::from_usize(n + 2) {
        return None;
    }
    Some(normal / len)
}

#[cold]
#[inline(never)]
fn recover_newell<T: Scalar>(vertices: &[Point3<T>], legacy: Vector3<T>) -> Option<Vector3<T>> {
    let one = <T as eunomia::NumericElement>::ONE;
    let sum = if vertices.iter().all(finite_point) {
        scaled_fan_sum(vertices)
    } else {
        legacy
    };
    // A subnormal length rounds to a multiple of `eta`, far from the true one.
    // Values all below 1 take the power of two `lift = 1 / EPSILON` exactly;
    // the largest is then zero or at least `eta / EPSILON`, the least normal
    // value. A legacy sum has a nonfinite component and keeps its bits.
    let small = (0..3).all(|axis| sum[axis].abs() < one);
    let normal = if small { sum * (one / T::EPSILON) } else { sum };
    let len = normal.norm();
    if len == <T as eunomia::NumericElement>::ZERO {
        return None;
    }
    Some(normal / len)
}

/// The collapsed expansions of `c^2 S`; see `newell_normal`.
fn scaled_fan_sum<T: Scalar>(vertices: &[Point3<T>]) -> Vector3<T> {
    let (zero, one, two) = (T::from_int(0), T::from_int(1), T::from_int(2));
    let (half, origin) = (one / two, &vertices[0]);
    // Half the largest coordinate difference from the anchor, up to rounding;
    // a difference of halves cannot overflow.
    let reach = vertices[1..]
        .iter()
        .flat_map(|p| (0..3).map(move |axis| (p[axis] * half - origin[axis] * half).abs()))
        .fold(zero, T::max_scalar);
    // Vertices are halved only where a difference could overflow; `shrink`
    // is then so small that the bit a subnormal loses stays far below `eta`.
    let pre = if reach < T::max_value() / T::from_int(4) {
        one
    } else {
        half
    };
    // A difference is at most `2 reach`, so a scaled product is at most
    // `4 (reach shrink)^2`. Each of the `n - 2` fan triangles adds, per axis,
    // two such products with their cross terms and rounding errors, a factor
    // `(1 + EPSILON)^3` more. With `(reach shrink)^2 <= MAX / (64 n)` the
    // magnitudes of everything added total under `MAX / 8`. Nonadjacent
    // components total under four times their sum, so a carry stays under
    // `5 MAX / 8` and the smallest-first sum under `MAX / 2`: nothing
    // overflows. The spare factor `8 / 5` covers every rounding above.
    let budget = T::max_value() / (T::from_int(64) * T::from_usize(vertices.len()));
    let mut shrink = one;
    while (reach * shrink) * (reach * shrink) > budget {
        shrink *= half;
    }
    let mut previous = compensated_difference(&vertices[1], origin, pre);
    let mut sums: [ExactSum<T>; 3] = core::array::from_fn(|_| ExactSum::new());
    for vertex in &vertices[2..] {
        let current = compensated_difference(vertex, origin, pre);
        // Keep both signed products of each determinant separate. Reducing
        // cross() first would discard its subtraction residual before summing.
        for (u, v) in [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(i, j)| (previous[i], current[j])) {
            for (axis, sum) in sums.iter_mut().enumerate() {
                let (first, second) = ((axis + 1) % 3, (axis + 2) % 3);
                sum.add_product(u[first], v[second], shrink);
                sum.add_product(-u[second], v[first], shrink);
            }
        }
        previous = current;
    }
    Vector3::from(sums.map(|sum| sum.estimate()))
}

// Two-Diff of `pre`-scaled coordinates: each low part is the exact rounding
// error of its high part.
#[inline]
fn compensated_difference<T: Scalar>(
    point: &Point3<T>,
    origin: &Point3<T>,
    pre: T,
) -> [Vector3<T>; 2] {
    let part = |axis: usize| {
        let (a, b) = (point[axis] * pre, origin[axis] * pre);
        let high = a - b;
        let virtual_b = a - high;
        (high, (a - (high + virtual_b)) + (virtual_b - b))
    };
    let (x, y, z) = (part(0), part(1), part(2));
    [Vector3::new(x.0, y.0, z.0), Vector3::new(x.1, y.1, z.1)]
}

/// Compute vertex normal by averaging adjacent face normals.
///
/// Returns the normalised average, or `None` if the normals cancel, that is if
/// their sum is no longer than the rounding error it may carry. The length of
/// the normals does not matter to that decision. Empty input and any
/// nonfinite component also return `None`.
///
/// # Theorem
/// A common positive scaling preserves the direction and cancellation test.
/// **Proof sketch** Both the resultant length and the sum of input lengths
/// scale by the same factor. The reduction carries that factor as a binary
/// exponent so it never needs to materialize an overflowing total.
///
/// # Examples
/// ```
/// use gaia::domain::geometry::normal::average_normal;
/// use leto::geometry::Vector3;
/// let v = Vector3::new(f64::MAX, 0., 0.);
/// assert_eq!(average_normal([v, v].iter()), Some(Vector3::new(1., 0., 0.)));
/// ```
#[inline]
pub fn average_normal<'a, T: Scalar + 'a>(
    face_normals: impl Iterator<Item = &'a Vector3<T>>,
) -> Option<Vector3<T>> {
    direction_of_sum(face_normals.map(|&normal| (normal, T::from_int(1))))
}

/// Vertex normal by angle: weight each face normal by the interior angle.
///
/// `faces`: iterator of `(face_normal, angle_at_vertex)` pairs.
///
/// Returns `None` if the weighted normals cancel, as [`average_normal`] does.
/// A small total angle is not a reason: the normal at the tip of a needle is
/// as well defined as any other. Empty input and any nonfinite component
/// or angle return `None`.
///
/// # Theorem
/// Factoring the exponents before multiplication preserves the direction.
/// **Proof sketch** If a vector and weight have binary exponents e and f,
/// their product has the common factor 2^(e+f). Aligning these factors
/// before addition applies the same positive scale to all contributions.
///
/// # Examples
/// ```
/// use aequitas::systems::si::quantities::Angle;
/// use gaia::domain::geometry::normal::normal_weighted_by_angle;
/// use leto::geometry::Vector3;
/// let v = Vector3::new(0., f64::MAX, 0.);
/// let direction = normal_weighted_by_angle([(v, Angle::from_base(2.))].into_iter());
/// assert_eq!(direction, Some(Vector3::new(0., 1., 0.)));
/// ```
#[inline]
pub fn normal_weighted_by_angle<T: Scalar>(
    faces: impl Iterator<Item = (Vector3<T>, Angle<T>)>,
) -> Option<Vector3<T>> {
    direction_of_sum(faces.map(|(normal, angle)| (normal, angle.into_base())))
}

/// [`normal_weighted_by_angle`] with the angles in radians.
#[deprecated(
    since = "0.14.0",
    note = "use normal_weighted_by_angle, which takes each angle as an Angle"
)]
#[inline]
pub fn angle_weighted_normal<T: Scalar>(
    faces: impl Iterator<Item = (Vector3<T>, T)>,
) -> Option<Vector3<T>> {
    normal_weighted_by_angle(faces.map(|(normal, angle)| (normal, Angle::from_base(angle))))
}

#[cfg(test)]
mod tests;
