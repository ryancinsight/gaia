//! Shared helpers of the Delaunay pipeline.

use crate::application::delaunay::dim2::pslg::vertex::PslgVertexId;

/// Canonicalize an undirected edge key by sorting endpoint IDs.
#[inline]
#[must_use]
pub(crate) fn canonical_edge(a: PslgVertexId, b: PslgVertexId) -> (PslgVertexId, PslgVertexId) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// A well-mixed value for each index, the same in every run.
///
/// Incremental constructions need a random order of insertion for their
/// expected running time. This gives one without a random number generator
/// (the output function of `SplitMix64`, Steele, Lea & Flood 2014).
#[inline]
#[must_use]
pub(crate) fn scatter(index: usize) -> u64 {
    let mut z = (index as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
