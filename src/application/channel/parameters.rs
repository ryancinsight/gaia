//! The checks the channel builders make of their parameters.

use super::venturi::BuildError;

/// Refuse the first of `lengths` that is not finite and above zero.
pub(super) fn require_positive(builder: &str, lengths: &[(&str, f64)]) -> Result<(), BuildError> {
    require(builder, lengths, "> 0", |length| length > 0.0)
}

/// Refuse the first of `lengths` that is not finite or below zero.
pub(super) fn require_not_negative(
    builder: &str,
    lengths: &[(&str, f64)],
) -> Result<(), BuildError> {
    require(builder, lengths, ">= 0", |length| length >= 0.0)
}

/// Refuse the first of `lengths` whose square is zero, subnormal or infinite in
/// `f64`.
///
/// A distance is the root of a sum of squares, so geometry that needs one is lost
/// long before the length itself leaves the range: at about `1e-154` and `1e154`.
pub(super) fn require_square(builder: &str, lengths: &[(&str, f64)]) -> Result<(), BuildError> {
    require(
        builder,
        lengths,
        "have a square that f64 can hold",
        |length| (length * length).is_normal(),
    )
}

fn require(
    builder: &str,
    lengths: &[(&str, f64)],
    bound: &str,
    accepts: impl Fn(f64) -> bool,
) -> Result<(), BuildError> {
    match lengths
        .iter()
        .find(|&&(_, length)| !(length.is_finite() && accepts(length)))
    {
        Some((name, length)) => Err(BuildError(format!(
            "{builder} parameter {name} must be finite and {bound}, got {length}"
        ))),
        None => Ok(()),
    }
}

/// `length * part / whole`, for a ratio of `part` to `whole` that is not large.
///
/// The product can leave the range of `f64` when the result does not. The ratio
/// is taken first then. It is not otherwise, for that rounds differently.
pub(super) fn proportion(length: f64, part: f64, whole: f64) -> f64 {
    let product = length * part;
    if product.is_normal() {
        product / whole
    } else {
        length * (part / whole)
    }
}

/// The rings of a tube and the segments of each, both possibly beyond `usize`, if
/// the whole tube has an index for every vertex, those of its two cap centres
/// included, and for every face.
pub(super) fn ring_table(
    builder: &str,
    rings: Option<usize>,
    segments: Option<usize>,
) -> Result<(usize, usize), BuildError> {
    let too_many =
        |what: &str| BuildError(format!("{builder} resolution overflows the {what} indices"));
    let fits = |count: Option<usize>| count.is_some_and(|count| u32::try_from(count).is_ok());

    let (rings, segments) = rings.zip(segments).ok_or_else(|| too_many("vertex"))?;
    let quads_and_caps = rings.checked_mul(segments);
    if !fits(quads_and_caps.and_then(|vertices| vertices.checked_add(2))) {
        return Err(too_many("vertex"));
    }
    // Two triangles for each quad between two rings, of which there are
    // `rings - 1` rows, and one for each segment of both caps.
    if !fits(quads_and_caps.and_then(|quads| quads.checked_mul(2))) {
        return Err(too_many("face"));
    }
    Ok((rings, segments))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counts on either side of the last index, `2^32 - 1`.
    #[test]
    fn a_tube_has_an_index_for_every_vertex_and_face() {
        let message = |rings, segments| {
            ring_table("tube", Some(rings), Some(segments))
                .map(|_| ())
                .map_err(|error| error.0)
        };
        let vertices = Err("tube resolution overflows the vertex indices".to_owned());
        let faces = Err("tube resolution overflows the face indices".to_owned());
        // 2^32 - 4 faces, then 2^32.
        assert_eq!(message((1 << 30) - 1, 2), Ok(()));
        assert_eq!(message(1 << 30, 2), faces);
        // 65535 * 65536 + 2 vertices, then 2^32 + 2.
        assert_eq!(message(65_535, 65_536), faces);
        assert_eq!(message(65_536, 65_536), vertices);
        assert_eq!(message(usize::MAX, 2), vertices);
        assert_eq!(
            ring_table("tube", None, Some(4)).unwrap_err().0,
            "tube resolution overflows the vertex indices"
        );
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "ordinary lengths must keep every bit of the direct formula"
    )]
    fn a_proportion_is_rounded_as_before_and_does_not_overflow() {
        for (length, part, whole) in [(0.06, 5.0, 11.0), (-0.003, 0.017, 0.04), (3.0, 0.0, 7.0)] {
            assert_eq!(proportion(length, part, whole), length * part / whole);
        }
        assert_eq!(proportion(f64::MAX, 3.0, 4.0), 0.75 * f64::MAX);
        assert_eq!(proportion(-1e200, 1e200, 4e200), -0.25e200);
        assert_eq!(proportion(1e-200, 1e-200, 4e-200), 0.25e-200);
    }
}
