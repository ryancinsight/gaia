//! The one marching-cubes cell loop shared by every extractor in gaia.
//!
//! [`march`] and [`march_gated`] walk the cells of a node lattice slab by slab,
//! classifies the eight corners against the iso-value, creates one vertex per
//! crossed lattice edge, and emits the table triangles wound so that their
//! right-hand normal points from the interior to the exterior. Callers supply
//! only what differs between extractors: which cells are valid
//! ([`march_gated`]'s `cell_valid`), where a crossing lands in space and which
//! normal it carries (`place`), and which triangles to keep (`keep`).
//!
//! ## Edge cache
//!
//! A lattice edge is shared by up to four cells. Vertices are keyed by the
//! edge itself — its lower node and its axis — never by position, so a crossing
//! is created exactly once and every cell that meets the edge reuses its
//! [`VertexId`]. Only two node slabs are live at a time: the cache holds the
//! x- and y-edges of the lower and upper slab and the z-edges between them,
//! `5·nx·ny` slots in all, and is recycled when the walk advances one slab.
//! There is no per-cell allocation and no spatial weld.
//!
//! ## Theorem — orientation
//!
//! In every table row the right-hand normal of a triangle points toward the
//! flagged corners (see [`super::tables`]). [`march`] flags the interior
//! corners and emits each table triangle `(a, b, c)` as `(a, c, b)`, so in a
//! right-handed index frame every face normal points from the interior to the
//! exterior. A placement whose index-to-world map is orientation-reversing
//! (`det < 0`) flips handedness once more; `mirrored = true` keeps the table
//! order in that case, restoring outward faces in world space. ∎

use super::tables::{EDGE_TABLE, TRI_TABLE};
use super::Interior;
use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::Scalar;
use crate::domain::mesh::IndexedMesh;
use leto::geometry::{Point3, Vector3};

/// A borrowed node lattice: `dims` node counts per index axis and the element
/// stride of each axis inside `values`.
///
/// # Invariants
///
/// Every node `(i, j, k)` with `i < dims[0]`, `j < dims[1]`, `k < dims[2]` has
/// `i·strides[0] + j·strides[1] + k·strides[2] < values.len()`. Constructors in
/// this module establish the bound before building a lattice.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lattice<'a, S> {
    values: &'a [S],
    dims: [usize; 3],
    strides: [usize; 3],
}

impl<'a, S: Copy> Lattice<'a, S> {
    /// Wrap `values` without checking the stride bound.
    ///
    /// The caller guarantees the invariant documented on [`Lattice`]; an
    /// out-of-range node is a programmer error and panics on indexing.
    pub(crate) const fn new_unchecked(
        values: &'a [S],
        dims: [usize; 3],
        strides: [usize; 3],
    ) -> Self {
        Self {
            values,
            dims,
            strides,
        }
    }

    /// Node counts per index axis.
    #[inline]
    pub(crate) const fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// The value at node `(i, j, k)`.
    #[inline]
    pub(crate) fn at(&self, i: usize, j: usize, k: usize) -> S {
        self.values[i * self.strides[0] + j * self.strides[1] + k * self.strides[2]]
    }
}

/// One crossed lattice edge: from `node` to `node + e_axis`, crossed at the
/// fraction `t ∈ [0, 1]` measured from `node`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Crossing {
    /// Lower endpoint of the edge, in node indices.
    pub(crate) node: [usize; 3],
    /// Index axis the edge runs along (0, 1 or 2).
    pub(crate) axis: usize,
    /// Linear-interpolation parameter of the iso crossing from `node`.
    pub(crate) t: f64,
    /// Whether `node` is the interior endpoint.
    pub(crate) lower_inside: bool,
}

impl Crossing {
    /// The crossing as a continuous index position.
    #[inline]
    pub(crate) fn index_position(&self) -> [f64; 3] {
        let mut p = self.node.map(eunomia::FloatElement::from_count);
        p[self.axis] += self.t;
        p
    }
}

/// Per-edge endpoints in table corner numbering: `(lower corner, upper corner,
/// axis)`. The lower corner has the smaller coordinate along `axis`.
const EDGE_SPAN: [(usize, usize, usize); 12] = [
    (0, 1, 0),
    (1, 2, 1),
    (3, 2, 0),
    (0, 3, 1),
    (4, 5, 0),
    (5, 6, 1),
    (7, 6, 0),
    (4, 7, 1),
    (0, 4, 2),
    (1, 5, 2),
    (2, 6, 2),
    (3, 7, 2),
];

/// Corner offsets `(di, dj, dk)` in table numbering (same as
/// [`super::tables::CORNERS`], repeated as arrays for indexed arithmetic).
const CORNER_OFFSET: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

/// Cache family and in-slab offset `(family, di, dj)` of each cell edge.
///
/// Families: 0 = x-edges of the lower slab, 1 = y-edges of the lower slab,
/// 2 = x-edges of the upper slab, 3 = y-edges of the upper slab, 4 = z-edges
/// between the slabs.
const EDGE_SLOT: [(usize, usize, usize); 12] = [
    (0, 0, 0),
    (1, 1, 0),
    (0, 0, 1),
    (1, 0, 0),
    (2, 0, 0),
    (3, 1, 0),
    (2, 0, 1),
    (3, 0, 0),
    (4, 0, 0),
    (4, 1, 0),
    (4, 1, 1),
    (4, 0, 1),
];

/// Slice-pair edge-to-vertex cache.
struct SlabEdgeCache {
    families: [Vec<u32>; 5],
    row_len: [usize; 5],
}

impl SlabEdgeCache {
    const UNMAPPED: u32 = u32::MAX;

    fn new(nx: usize, ny: usize) -> Self {
        let x_edges = (nx - 1) * ny;
        let y_edges = nx * (ny - 1);
        let z_edges = nx * ny;
        Self {
            families: [
                vec![Self::UNMAPPED; x_edges],
                vec![Self::UNMAPPED; y_edges],
                vec![Self::UNMAPPED; x_edges],
                vec![Self::UNMAPPED; y_edges],
                vec![Self::UNMAPPED; z_edges],
            ],
            row_len: [nx - 1, nx, nx - 1, nx, nx],
        }
    }

    #[inline]
    fn slot(&mut self, edge: usize, i: usize, j: usize) -> &mut u32 {
        let (family, di, dj) = EDGE_SLOT[edge];
        let index = (j + dj) * self.row_len[family] + i + di;
        &mut self.families[family][index]
    }

    /// Advance one slab: the upper slab becomes the lower one, and the new
    /// upper slab and the z-edges start empty.
    fn advance(&mut self) {
        self.families.swap(0, 2);
        self.families.swap(1, 3);
        for family in &mut self.families[2..] {
            family.fill(Self::UNMAPPED);
        }
    }
}

/// Run marching cubes over `lattice` and append the surface to `mesh`.
///
/// * `iso` — the iso-value; a node is interior iff its value, widened to
///   `f64`, lies strictly on the `interior` side of it. Incomparable values
///   (NaN) are exterior. A real-valued `iso` lets an integer label map be
///   thresholded between two levels, so no crossing lands on a node.
/// * `mirrored` — the caller's index-to-world map reverses orientation.
/// * `place` — maps a [`Crossing`] to the vertex position and normal. Called
///   exactly once per crossed lattice edge, in a deterministic order.
/// * `keep` — decides whether a triangle (already wound outward) is emitted.
///
/// New vertices are appended with
/// [`IndexedMesh::add_vertex_unique_deferred`]: sharing is exact and keyed by
/// lattice edge, never by a distance tolerance, so the vertex pool's spatial
/// hash is not built unless a later caller welds into the mesh.
///
/// Lattices with fewer than two nodes on any axis contain no cell and leave
/// `mesh` unchanged.
pub(crate) fn march<S, R, P, K>(
    lattice: &Lattice<'_, S>,
    iso: f64,
    interior: Interior,
    mirrored: bool,
    mesh: &mut IndexedMesh<R>,
    place: P,
    keep: K,
) where
    S: Copy + Into<f64>,
    R: Scalar,
    P: FnMut(&Crossing) -> (Point3<R>, Vector3<R>),
    K: FnMut(&IndexedMesh<R>, [VertexId; 3]) -> bool,
{
    march_gated(
        lattice,
        iso,
        interior,
        mirrored,
        mesh,
        |_| true,
        place,
        keep,
    );
}

/// Run marching cubes over the valid cells of `lattice` and append the surface
/// to `mesh`.
///
/// Identical to [`march`], except `cell_valid([i, j, k])` is evaluated before
/// sampling each cell's eight corners. Returning `false` skips the cell
/// completely: its corner values are not read, no vertex is created solely for
/// it, and no triangle is emitted from it. Because `cell_valid` is
/// monomorphised, [`march`] passes `|_| true` with zero runtime overhead.
#[expect(
    clippy::too_many_arguments,
    reason = "internal engine entry point mirrors `march` with a cell-validity predicate"
)]
pub(crate) fn march_gated<S, R, C, P, K>(
    lattice: &Lattice<'_, S>,
    iso: f64,
    interior: Interior,
    mirrored: bool,
    mesh: &mut IndexedMesh<R>,
    cell_valid: C,
    place: P,
    keep: K,
) where
    S: Copy + Into<f64>,
    R: Scalar,
    C: FnMut([usize; 3]) -> bool,
    P: FnMut(&Crossing) -> (Point3<R>, Vector3<R>),
    K: FnMut(&IndexedMesh<R>, [VertexId; 3]) -> bool,
{
    // One cell loop per side, so classification is a single comparison with
    // no per-corner branch on `interior`.
    match interior {
        Interior::Above => {
            march_side::<S, R, C, P, K, true>(
                lattice, iso, mirrored, mesh, cell_valid, place, keep,
            );
        }
        Interior::Below => {
            march_side::<S, R, C, P, K, false>(
                lattice, iso, mirrored, mesh, cell_valid, place, keep,
            );
        }
    }
}

/// Whether `v` lies strictly on the interior side of `iso`: above it when
/// `ABOVE`, below it otherwise. NaN is on neither side.
#[inline]
fn inside<const ABOVE: bool>(v: f64, iso: f64) -> bool {
    if ABOVE {
        v > iso
    } else {
        v < iso
    }
}

fn march_side<S, R, C, P, K, const ABOVE: bool>(
    lattice: &Lattice<'_, S>,
    iso: f64,
    mirrored: bool,
    mesh: &mut IndexedMesh<R>,
    mut cell_valid: C,
    mut place: P,
    mut keep: K,
) where
    S: Copy + Into<f64>,
    R: Scalar,
    C: FnMut([usize; 3]) -> bool,
    P: FnMut(&Crossing) -> (Point3<R>, Vector3<R>),
    K: FnMut(&IndexedMesh<R>, [VertexId; 3]) -> bool,
{
    let [nx, ny, nz] = lattice.dims();
    if nx < 2 || ny < 2 || nz < 2 {
        return;
    }
    let mut cache = SlabEdgeCache::new(nx, ny);

    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                if !cell_valid([i, j, k]) {
                    continue;
                }
                let mut values = [0.0_f64; 8];
                let mut config = 0_usize;
                for (corner, offset) in CORNER_OFFSET.iter().enumerate() {
                    let v: f64 = lattice
                        .at(i + offset[0], j + offset[1], k + offset[2])
                        .into();
                    values[corner] = v;
                    config |= usize::from(inside::<ABOVE>(v, iso)) << corner;
                }
                let mask = EDGE_TABLE[config];
                if mask == 0 {
                    continue;
                }

                let mut ids = [VertexId::default(); 12];
                for (edge, id) in ids.iter_mut().enumerate() {
                    if mask & (1 << edge) == 0 {
                        continue;
                    }
                    let slot = cache.slot(edge, i, j);
                    if *slot != SlabEdgeCache::UNMAPPED {
                        *id = VertexId::new(*slot);
                        continue;
                    }
                    let (lo, hi, axis) = EDGE_SPAN[edge];
                    let t = crossing_fraction(iso, values[lo], values[hi]);
                    let offset = CORNER_OFFSET[lo];
                    let crossing = Crossing {
                        node: [i + offset[0], j + offset[1], k + offset[2]],
                        axis,
                        t,
                        lower_inside: config & (1 << lo) != 0,
                    };
                    let (position, normal) = place(&crossing);
                    let vid = mesh.add_vertex_unique_deferred(position, normal);
                    // A raw id equal to the sentinel is left uncached; a second
                    // request for the same edge then reaches the vertex pool,
                    // whose `u32` index space is already exhausted and panics.
                    *slot = vid.raw();
                    *id = vid;
                }

                let row = &TRI_TABLE[config];
                for tri in row.chunks_exact(3) {
                    let (Ok(a), Ok(b), Ok(c)) = (
                        usize::try_from(tri[0]),
                        usize::try_from(tri[1]),
                        usize::try_from(tri[2]),
                    ) else {
                        break;
                    };
                    let face = if mirrored {
                        [ids[a], ids[b], ids[c]]
                    } else {
                        [ids[a], ids[c], ids[b]]
                    };
                    if keep(mesh, face) {
                        mesh.add_face(face[0], face[1], face[2]);
                    }
                }
            }
        }
        cache.advance();
    }
}

/// Fraction along an edge at which the linear interpolant reaches `iso`,
/// measured from the lower endpoint.
///
/// The endpoints straddle the iso-value, so the denominator is non-zero for
/// comparable values; a non-finite quotient (NaN corner) falls back to the
/// midpoint. The result is clamped to `[0, 1]` against rounding.
#[inline]
fn crossing_fraction(iso: f64, lo: f64, hi: f64) -> f64 {
    let t = (iso - lo) / (hi - lo);
    if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

#[cfg(test)]
mod tests {
    use super::{SlabEdgeCache, CORNER_OFFSET, EDGE_SPAN};
    use crate::domain::geometry::isosurface::tables::{CORNERS, EDGES};

    #[test]
    fn edge_span_matches_the_table_edges() {
        for (edge, &(lo, hi, axis)) in EDGE_SPAN.iter().enumerate() {
            let [a, b] = EDGES[edge];
            assert!((lo, hi) == (a, b) || (lo, hi) == (b, a), "edge {edge}");
            let (l, h) = (CORNER_OFFSET[lo], CORNER_OFFSET[hi]);
            for d in 0..3 {
                let expect = usize::from(d == axis);
                assert_eq!(h[d] - l[d], expect, "edge {edge} axis {d}");
            }
        }
        for (corner, offset) in CORNER_OFFSET.iter().enumerate() {
            let (x, y, z) = CORNERS[corner];
            assert_eq!(*offset, [x, y, z]);
        }
    }

    #[test]
    fn slab_cache_shares_each_lattice_edge_across_cells() {
        // Every pair of (cell, edge) that names the same lattice edge must
        // resolve to the same slot; distinct lattice edges to distinct slots.
        let (nx, ny) = (4, 3);
        let mut cache = SlabEdgeCache::new(nx, ny);
        let mut owner = std::collections::HashMap::new();
        let mut next = 0_u32;
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                for (edge, &(lo, _, axis)) in EDGE_SPAN.iter().enumerate() {
                    let o = CORNER_OFFSET[lo];
                    let key = ([i + o[0], j + o[1], o[2]], axis);
                    let slot = cache.slot(edge, i, j);
                    if *slot == SlabEdgeCache::UNMAPPED {
                        assert!(!owner.contains_key(&key), "edge {key:?} lost its slot");
                        *slot = next;
                        owner.insert(key, next);
                        next += 1;
                    } else {
                        assert_eq!(owner.get(&key), Some(&*slot), "edge {key:?}");
                    }
                }
            }
        }
        // After advancing, the old upper slab's x/y edges are the new lower ones.
        cache.advance();
        let upper_x = owner[&([1, 1, 1], 0)];
        assert_eq!(*cache.slot(0, 1, 1), upper_x);
        assert_eq!(*cache.slot(8, 1, 1), SlabEdgeCache::UNMAPPED);
        assert_eq!(*cache.slot(4, 1, 1), SlabEdgeCache::UNMAPPED);
    }
}
