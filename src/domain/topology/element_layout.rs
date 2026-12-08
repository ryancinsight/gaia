//! Reference node, edge and facet ordering for indexed elements.

/// Local node layout of an indexed linear or quadratic mesh element.
///
/// The corner-first order follows the VTK linear and quadratic cell layouts.
/// In a quadratic cell the edge nodes follow the corner nodes in the order
/// returned by [`Self::edges`]. A nine-node quadrilateral ends with its
/// interior node. Face corners follow the outward order of a positively
/// oriented reference cell. Face edge nodes follow the face's corner cycle.
///
/// VTK layout references:
/// [tetrahedron](https://vtk.org/doc/nightly/html/classvtkQuadraticTetra.html),
/// [hexahedron](https://vtk.org/doc/nightly/html/classvtkQuadraticHexahedron.html),
/// [quadrilateral](https://vtk.org/doc/nightly/html/classvtkBiQuadraticQuad.html).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementLayout {
    /// Two-node line.
    Line,
    /// Three-node line with a midpoint.
    Line3,
    /// Three-node triangle.
    Triangle,
    /// Six-node triangle.
    Triangle6,
    /// Four-node quadrilateral.
    Quadrilateral,
    /// Nine-node quadrilateral.
    Quadrilateral9,
    /// Four-node tetrahedron.
    Tetrahedron,
    /// Ten-node tetrahedron.
    Tetrahedron10,
    /// Eight-node hexahedron.
    Hexahedron,
    /// Twenty-node hexahedron.
    Hexahedron20,
    /// Five-node pyramid.
    Pyramid,
    /// Six-node triangular prism.
    Prism,
}

impl ElementLayout {
    /// Number of nodes prescribed by the element layout.
    #[must_use]
    pub const fn node_count(self) -> usize {
        match self {
            Self::Line => 2,
            Self::Line3 | Self::Triangle => 3,
            Self::Quadrilateral | Self::Tetrahedron => 4,
            Self::Pyramid => 5,
            Self::Triangle6 | Self::Prism => 6,
            Self::Hexahedron => 8,
            Self::Quadrilateral9 => 9,
            Self::Tetrahedron10 => 10,
            Self::Hexahedron20 => 20,
        }
    }

    /// Topological dimension of the element.
    #[must_use]
    pub const fn dimension(self) -> usize {
        match self {
            Self::Line | Self::Line3 => 1,
            Self::Triangle | Self::Triangle6 | Self::Quadrilateral | Self::Quadrilateral9 => 2,
            _ => 3,
        }
    }

    /// Local corner pairs in reference edge order.
    #[must_use]
    pub const fn edges(self) -> &'static [[usize; 2]] {
        match self {
            Self::Line | Self::Line3 => &[[0, 1]],
            Self::Triangle | Self::Triangle6 => &[[0, 1], [1, 2], [2, 0]],
            Self::Quadrilateral | Self::Quadrilateral9 => &[[0, 1], [1, 2], [2, 3], [3, 0]],
            Self::Tetrahedron | Self::Tetrahedron10 => {
                &[[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]
            }
            Self::Hexahedron | Self::Hexahedron20 => &[
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
                [4, 5],
                [5, 6],
                [6, 7],
                [7, 4],
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],
            ],
            Self::Pyramid => &[
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
                [0, 4],
                [1, 4],
                [2, 4],
                [3, 4],
            ],
            Self::Prism => &[
                [0, 1],
                [1, 2],
                [2, 0],
                [3, 4],
                [4, 5],
                [5, 3],
                [0, 3],
                [1, 4],
                [2, 5],
            ],
        }
    }

    pub(super) const fn first_midside(self) -> Option<usize> {
        match self {
            Self::Line3 => Some(2),
            Self::Triangle6 => Some(3),
            Self::Quadrilateral9 | Self::Tetrahedron10 => Some(4),
            Self::Hexahedron20 => Some(8),
            _ => None,
        }
    }

    pub(super) const fn facets(self) -> &'static [&'static [usize]] {
        match self {
            Self::Line | Self::Line3 => &[&[0], &[1]],
            Self::Triangle => &[&[0, 1], &[1, 2], &[2, 0]],
            Self::Triangle6 => &[&[0, 1, 3], &[1, 2, 4], &[2, 0, 5]],
            Self::Quadrilateral => &[&[0, 1], &[1, 2], &[2, 3], &[3, 0]],
            Self::Quadrilateral9 => &[&[0, 1, 4], &[1, 2, 5], &[2, 3, 6], &[3, 0, 7]],
            Self::Tetrahedron => &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]],
            Self::Tetrahedron10 => &[
                &[0, 2, 1, 6, 5, 4],
                &[0, 1, 3, 4, 8, 7],
                &[1, 2, 3, 5, 9, 8],
                &[2, 0, 3, 6, 7, 9],
            ],
            Self::Hexahedron => &[
                &[0, 3, 2, 1],
                &[4, 5, 6, 7],
                &[0, 1, 5, 4],
                &[1, 2, 6, 5],
                &[2, 3, 7, 6],
                &[3, 0, 4, 7],
            ],
            Self::Hexahedron20 => &[
                &[0, 3, 2, 1, 11, 10, 9, 8],
                &[4, 5, 6, 7, 12, 13, 14, 15],
                &[0, 1, 5, 4, 8, 17, 12, 16],
                &[1, 2, 6, 5, 9, 18, 13, 17],
                &[2, 3, 7, 6, 10, 19, 14, 18],
                &[3, 0, 4, 7, 11, 16, 15, 19],
            ],
            Self::Pyramid => &[
                &[0, 3, 2, 1],
                &[0, 1, 4],
                &[1, 2, 4],
                &[2, 3, 4],
                &[3, 0, 4],
            ],
            Self::Prism => &[
                &[0, 2, 1],
                &[3, 4, 5],
                &[0, 1, 4, 3],
                &[1, 2, 5, 4],
                &[2, 0, 3, 5],
            ],
        }
    }
}
