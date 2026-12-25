//! Biased randomized insertion order along a Hilbert curve (BRIO).
//!
//! # Theorem — Expected cost of a biased randomized insertion order
//!
//! **Statement** (Amenta, Choi & Rote 2003): Put each vertex into the last
//! round with probability 1/2, into the one before with probability 1/4, and
//! so on, and insert the rounds in turn. Whatever the order within a round,
//! the expected number of flips is that of a random insertion order up to a
//! constant factor. That is $O(n)$ for a Delaunay triangulation in the plane,
//! for any set of vertices.
//!
//! **Proof sketch**: A triangle with few conflicting vertices appears during
//! the construction only if its corners fall into earlier rounds than all of
//! its conflicts. The coin tosses make that as unlikely as a random
//! permutation does, up to a constant factor. ∎
//!
//! The freedom within a round goes into locality. Sorting it along a Hilbert
//! curve puts consecutive insertions next to each other, so the walk to the
//! next one takes $O(1)$ expected steps, and the triangles it touches are
//! still in the cache.
//!
//! The curve alone, without rounds, does not bound the number of flips. For
//! points on two facing curves it visits one curve first and then rebuilds the
//! fans of its vertices with every point of the other, which takes $O(n^2)$.
//!
//! # Reference
//!
//! - Amenta, N., Choi, S. & Rote, G. (2003). Incremental constructions con
//!   BRIO. *19th Symposium on Computational Geometry*, 211–219.

use crate::application::delaunay::core::scatter;
use crate::application::delaunay::dim2::pslg::vertex::PslgVertex;
use crate::domain::core::scalar::Real;

fn normalized_hilbert_coord(value: Real, min: Real, range: Real, scale: u32) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the normalized coordinate is clamped to [0, scale] before converting through a checked integer boundary"
    )]
    fn rounded_coord(value: Real) -> u32 {
        u32::try_from(value.round() as i64).expect("Hilbert coordinate fits in u32")
    }

    rounded_coord((((value - min) / range) * f64::from(scale)).clamp(0.0, f64::from(scale)))
}

/// The insertion round of a vertex: 64 for half of them, 63 for a quarter, and
/// so on.
fn insertion_round(index: usize) -> u64 {
    u64::from(u64::BITS - scatter(index).leading_zeros())
}

/// Compute the insertion order for a set of 2D vertices.
///
/// 1. Maps each vertex to integer coordinates in a $2^{16} \times 2^{16}$ grid.
/// 2. Computes the Hilbert index for each grid cell.
/// 3. Sorts vertices by round, then by Hilbert index; returns the permutation.
pub(crate) fn insertion_order(vertices: &[PslgVertex]) -> Vec<usize> {
    if vertices.is_empty() {
        return Vec::new();
    }

    // Compute bounding box.
    let (mut min_x, mut min_y) = (Real::INFINITY, Real::INFINITY);
    let (mut max_x, mut max_y) = (Real::NEG_INFINITY, Real::NEG_INFINITY);
    for v in vertices {
        if v.x < min_x {
            min_x = v.x;
        }
        if v.y < min_y {
            min_y = v.y;
        }
        if v.x > max_x {
            max_x = v.x;
        }
        if v.y > max_y {
            max_y = v.y;
        }
    }

    let range_x = (max_x - min_x).max(1e-30);
    let range_y = (max_y - min_y).max(1e-30);
    let scale = (1u32 << 16) - 1;

    // Compute the sort key of each vertex. The Hilbert index has 32 bits.
    let mut indexed: Vec<(u64, usize)> = vertices
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let ix = normalized_hilbert_coord(v.x, min_x, range_x, scale);
            let iy = normalized_hilbert_coord(v.y, min_y, range_y, scale);
            let hilbert_idx = xy_to_hilbert(ix.min(scale), iy.min(scale), 16);
            (insertion_round(i) << 32 | hilbert_idx, i)
        })
        .collect();

    indexed.sort_unstable();
    indexed.into_iter().map(|(_, i)| i).collect()
}

/// Convert 2D grid coordinates to a Hilbert curve index.
///
/// Uses the iterative algorithm for an `order`-bit Hilbert curve
/// (grid size $2^{\text{order}} \times 2^{\text{order}}$).
///
/// # Reference
///
/// Wikipedia: Hilbert curve mapping algorithms.
fn xy_to_hilbert(gx: u32, gy: u32, order: u32) -> u64 {
    let mut rot_x: u32;
    let mut rot_y: u32;
    let mut dist: u64 = 0;
    let grid = 1u32 << order;
    let mut tx = gx;
    let mut ty = gy;

    let mut half = grid >> 1;
    while half > 0 {
        rot_x = u32::from((tx & half) > 0);
        rot_y = u32::from((ty & half) > 0);
        dist += u64::from(half) * u64::from(half) * u64::from((3 * rot_x) ^ rot_y);
        // Rotate quadrant.
        if rot_y == 0 {
            if rot_x == 1 {
                tx = half.wrapping_mul(2).wrapping_sub(1).wrapping_sub(tx);
                ty = half.wrapping_mul(2).wrapping_sub(1).wrapping_sub(ty);
            }
            std::mem::swap(&mut tx, &mut ty);
        }
        half >>= 1;
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_deterministic() {
        let verts = vec![
            PslgVertex::new(0.0, 0.0),
            PslgVertex::new(1.0, 0.0),
            PslgVertex::new(0.5, 1.0),
            PslgVertex::new(0.5, 0.3),
        ];
        let order1 = insertion_order(&verts);
        let order2 = insertion_order(&verts);
        assert_eq!(order1, order2);
    }

    #[test]
    fn hilbert_empty() {
        assert!(insertion_order(&[]).is_empty());
    }

    #[test]
    fn hilbert_single() {
        let order = insertion_order(&[PslgVertex::new(42.0, 7.0)]);
        assert_eq!(order, vec![0]);
    }

    #[test]
    fn hilbert_preserves_all_indices() {
        let verts: Vec<PslgVertex> = (0..20)
            .map(|i| PslgVertex::new(f64::from(i) * 0.1, f64::from(i) * 0.05))
            .collect();
        let order = insertion_order(&verts);
        assert_eq!(order.len(), 20);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        let expected: Vec<usize> = (0..20).collect();
        assert_eq!(sorted, expected);
    }
}
