//! One-pass relative cancellation test for unweighted and angle-weighted normals.
use crate::domain::core::scalar::Scalar;
use leto::geometry::Vector3;

#[inline]
fn magnitude<T: Scalar>(v: Vector3<T>) -> Option<T> {
    let components = [v.x, v.y, v.z];
    components
        .into_iter()
        .all(eunomia::NumericElement::is_finite)
        .then(|| v.x.abs().max_scalar(v.y.abs()).max_scalar(v.z.abs()))
}

/// For a finite nonzero sum, divide by its largest absolute component before
/// computing the length. Its squared length then lies in [1,3]. Dividing
/// directly also works when the reciprocal of the scale would overflow.
#[inline]
pub(crate) fn direction<T: Scalar>(sum: Vector3<T>) -> Option<Vector3<T>> {
    let scale = magnitude(sum)?;
    if scale == T::from_int(0) {
        return None;
    }
    let scaled = Vector3::new(sum.x / scale, sum.y / scale, sum.z / scale);
    Some(scaled / scaled.norm_squared().sqrt())
}

#[inline]
fn shift<T: Scalar>(v: Vector3<T>, by: i32) -> Vector3<T> {
    if by == 0 {
        return v;
    }
    Vector3::new(
        v.x.scale_binary(by),
        v.y.scale_binary(by),
        v.z.scale_binary(by),
    )
}

/// Let E be the largest sum of component and weight exponents observed.
/// Store both Σwv and Σ|w|‖v‖ in units of 2^E. When E grows, shift both
/// partial sums by exactly the same power of two. Thus the common factor
/// cancels from the unit direction and the relative cancellation test.
/// A term has components below four in these units, so even `usize::MAX`
/// terms on a 64-bit host cannot overflow either scalar format. Terms
/// lost to underflow during alignment are below the rounding scale of
/// the largest term. The two input exponents each lie in [-1074,1023].
#[inline]
pub(super) fn direction_of_sum<T: Scalar>(
    terms: impl Iterator<Item = (Vector3<T>, T)>,
) -> Option<Vector3<T>> {
    let zero = T::from_int(0);
    let mut sum = Vector3::<T>::zeros();
    let mut lengths = zero;
    let mut count = 0usize;
    let mut exponent = None;
    for (v, weight) in terms {
        count += 1;
        let largest = magnitude(v)?;
        if !eunomia::NumericElement::is_finite(weight) {
            return None;
        }
        if largest == zero || weight == zero {
            continue;
        }
        let component = largest.binary_exponent()?;
        // Unweighted instantiations have constant unit weight. No exponent
        // lookup or multiplication is needed on that path.
        let (factor, product) = if weight == T::from_int(1) {
            (0, shift(v, -component))
        } else {
            let factor = weight.binary_exponent()?;
            (factor, shift(v, -component) * weight.scale_binary(-factor))
        };
        let incoming = component + factor;
        let current = *exponent.get_or_insert(incoming);
        let next = current.max(incoming);
        if next > current {
            sum = shift(sum, current - next);
            lengths = lengths.scale_binary(current - next);
            exponent = Some(next);
        }
        // At least one component of the product has magnitude in [1,4).
        // Compute the length before alignment to avoid squaring a tiny term.
        let length = product.norm_squared().sqrt();
        let offset = incoming - next;
        sum += shift(product, offset);
        lengths += if offset == 0 {
            length
        } else {
            length.scale_binary(offset)
        };
    }
    if sum.norm() <= T::from_usize(count) * T::EPSILON * lengths {
        return None;
    }
    direction(sum)
}
