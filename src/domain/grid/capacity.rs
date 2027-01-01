//! Lattice counts checked before any mesh allocation.

use super::{Cell, FaceId, GridError, TetDecomposition, VertexId};
use crate::infrastructure::storage::{face_store::FaceData, vertex_pool::VertexData};
use std::alloc::Layout;

pub(super) struct Capacity {
    pub axes: [usize; 3],
    pub vertices: usize,
    pub tetrahedra: usize,
}

impl Capacity {
    pub(super) fn checked(cells: [usize; 3], split: TetDecomposition) -> Result<Self, GridError> {
        Self::counts(cells, split).ok_or_else(|| {
            GridError(format!(
                "structured grid {cells:?} exceeds mesh index or storage capacity"
            ))
        })
    }

    fn counts([x, y, z]: [usize; 3], split: TetDecomposition) -> Option<Self> {
        let axes = [x.checked_add(1)?, y.checked_add(1)?, z.checked_add(1)?];
        let vertices = axes.into_iter().try_fold(1usize, usize::checked_mul)?;
        VertexId::try_from(vertices.checked_sub(1)?).ok()?;
        let per_cell = match split {
            TetDecomposition::FiveTetAlternating => 5,
            TetDecomposition::SixTetBodyDiagonal => 6,
        };
        // All three pair products and their sum fit because they are
        // positive terms of the checked product (x+1)(y+1)(z+1).
        let tetrahedra = (x * y * z).checked_mul(per_cell)?;
        // 4T = 2F - B, with B = 4(xy + yz + zx) exterior triangles.
        let faces = tetrahedra
            .checked_add(x * y + y * z + z * x)?
            .checked_mul(2)?;
        FaceId::try_from(faces.checked_sub(1)?).ok()?;
        // Index width alone does not prove that each backing vector
        // fits in isize::MAX bytes, particularly on 32-bit targets.
        // The tetrahedral builder reserves four face slots per cell.
        Layout::array::<VertexData>(vertices).ok()?;
        Layout::array::<VertexId>(vertices).ok()?;
        Layout::array::<Cell>(tetrahedra).ok()?;
        Layout::array::<FaceData>(tetrahedra.checked_mul(4)?).ok()?;
        Some(Self {
            axes,
            vertices,
            tetrahedra,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_limits_do_not_require_an_allocation() {
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_test_writer()
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
                .finish(),
        );
        let cells = tracing::info_span!("arrange").in_scope(|| [710, 710, 710]);
        // 710³ cells fit 32-bit face identifiers with five tetrahedra
        // per cell, but require 4,297,956,600 faces with six.
        let (five, six) = tracing::info_span!("act").in_scope(|| {
            (
                Capacity::checked(cells, TetDecomposition::FiveTetAlternating),
                Capacity::checked(cells, TetDecomposition::SixTetBodyDiagonal),
            )
        });
        let _span = tracing::info_span!("assert").entered();
        #[cfg(target_pointer_width = "32")]
        assert!(five.is_err());
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            five.expect("five-tet capacity").tetrahedra,
            5 * 710usize.pow(3)
        );
        assert!(six.is_err());
        assert!(
            Capacity::checked([usize::MAX / 2, 2, 1], TetDecomposition::FiveTetAlternating)
                .is_err()
        );
    }
}
