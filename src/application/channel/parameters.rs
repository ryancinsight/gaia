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

/// The vertices in each ring of a tube with `rings` rings and `segments`
/// segments, both possibly beyond `usize`, if the whole tube and its two cap
/// centres have a vertex index.
pub(super) fn ring_table(
    builder: &str,
    rings: Option<usize>,
    segments: Option<usize>,
) -> Result<(usize, usize), BuildError> {
    rings
        .zip(segments)
        .filter(|&(rings, segments)| {
            rings
                .checked_mul(segments)
                .and_then(|vertices| vertices.checked_add(2))
                .is_some_and(|vertices| u32::try_from(vertices).is_ok())
        })
        .ok_or_else(|| BuildError(format!("{builder} resolution overflows the vertex indices")))
}
