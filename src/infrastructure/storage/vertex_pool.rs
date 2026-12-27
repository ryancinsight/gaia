//! Vertex pool with spatial-hash deduplication — generic over scalar precision.
//!
//! ## Architecture
//!
//! ```text
//! insert_or_weld(point p)
//!         │
//!  ┌──────▼─────────────────────────────────────────┐
//!  │  Snap-rounding mode (tolerance_sq = None):       │
//!  │  key = floor(p / cell_size)                      │
//!  │  if spatial_hash[key] exists → return first id   │
//!  │  else → insert new vertex                        │
//!  └──────┬─────────────────────────────────────────┘
//!         │ OR
//!  ┌──────▼─────────────────────────────────────────┐
//!  │  Tolerance-based mode (tolerance_sq = Some(ε²)): │
//!  │  search 3×3×3 = 27 neighbouring cells            │
//!  │  return closest existing vertex within ε         │
//!  │  else → insert new vertex                        │
//!  └────────────────────────────────────────────────┘
//! ```
//!
//! ## Theorem — 27-Neighbour Search Completeness
//!
//! For `tolerance ≤ cell_size`, any point p' within distance `tolerance` of p
//! must lie in one of the 27 cells surrounding p's cell.  Proof: the maximum
//! distance from p to any corner of its cell is `cell_size · √3`.  A sphere of
//! radius `tolerance ≤ cell_size` around p is contained within the 27-cell
//! neighbourhood since each adjacent cell is at most one `cell_size` away
//! (Chebyshev distance ≤ 1).  Therefore the 27-cell scan never misses a valid
//! weld candidate.  ∎
//!
//! Unlike O(n²) linear-scan vertex matching, a spatial hash grid provides
//! O(1) amortised dedup lookups. Critical for vertex welding during CSG
//! operations and cross-region stitching.
//!
//! The pool is generic over `T: Scalar` so that both `VertexPool<f64>` (the
//! default) and `VertexPool<f32>` (GPU staging) compile to zero-overhead
//! monomorphised code.
//!
//! ## Unit of length
//!
//! Positions, the cell size and the weld tolerance are lengths in one unit,
//! [`VertexPool::length_unit`]. The pool holds everything a mesh states in that
//! unit, so the pool is what carries it: a copy, an empty clone or a pool moved
//! into another mesh takes its unit along.
//!
//! ## Exactness Mandate
//!
//! **Snap-rounding mode** uses pure integer grid-cell comparison — no
//! floating-point distance tolerances or epsilon spheres.  Points are
//! deterministically quantized to the nearest grid intersection via
//! `floor(p · inv_cell_size)`.  Two points in the same cell are always welded;
//! two points in different cells are never welded (regardless of geometric
//! proximity).  This gives reproducible, order-independent results.

use crate::domain::core::constants::MILLIMETRE_SCALE;
use crate::domain::core::index::VertexId;
use crate::domain::core::length_unit::{
    mesh_point, untyped_point, LengthUnit, MeshArea, MeshPoint3, PerMeshLength,
};
use crate::domain::core::scalar::Scalar;
use aequitas::systems::si::quantities::Length;
use hashbrown::HashMap;
use leto::geometry::metric::PointMetric;
use leto::geometry::{Point3, Vector3};

/// Default snap-rounding cell for millifluidic surface meshes, in millimetres.
///
/// The number is right for a pool in millimetres only. [`DEFAULT_WELD_DISTANCE`]
/// is the same length for any unit.
pub const DEFAULT_MESH_CELL_SIZE: f64 = 1.0e-4;

/// The distance within which a mesh or pool welds unless it is told: 100 nm.
///
/// For [`VertexPool::welding_within`]; in millimetres it is
/// [`DEFAULT_MESH_CELL_SIZE`] to the bit.
pub const DEFAULT_WELD_DISTANCE: Length<f64> =
    Length::from_base(DEFAULT_MESH_CELL_SIZE * MILLIMETRE_SCALE);

/// The inverse of a cell size that counts the unit of the pool.
#[inline]
fn per_cell<T: Scalar>(cell_size: T) -> PerMeshLength<T> {
    PerMeshLength::from_base(<T as eunomia::NumericElement>::ONE / cell_size)
}

// ── VertexData<T> ────────────────────────────────────────────────────────────

/// Data stored per vertex — position + surface normal.
#[derive(Clone, Debug)]
pub struct VertexData<T: Scalar = f64> {
    /// Position in 3-D space, counted in the unit of the pool.
    pub position: MeshPoint3<T>,
    /// Surface normal (may be zero for interior vertices).
    pub normal: Vector3<T>,
}

impl<T: Scalar> VertexData<T> {
    /// Create a vertex with explicit position and normal.
    pub fn new(position: MeshPoint3<T>, normal: Vector3<T>) -> Self {
        Self { position, normal }
    }

    /// Create a vertex with position only (zero normal).
    pub fn from_position(position: MeshPoint3<T>) -> Self {
        Self {
            position,
            normal: Vector3::zeros(),
        }
    }

    /// Linear interpolation between two vertices.
    ///
    /// Position is linearly interpolated; normal is renormalised.
    #[must_use = "interpolation returns a new vertex value"]
    pub fn lerp(&self, other: &Self, t: T) -> Self {
        let one_minus_t = <T as eunomia::NumericElement>::ONE - t;
        let position = MeshPoint3::from_coords(
            *self.position.coords() * one_minus_t + *other.position.coords() * t,
        );
        let n = self.normal * one_minus_t + other.normal * t;
        let len = n.norm();
        let normal = if len > <T as eunomia::NumericElement>::ZERO {
            n / len
        } else {
            Vector3::zeros()
        };
        Self { position, normal }
    }
}

// ── CellKey ───────────────────────────────────────────────────────────────────

/// Quantised spatial-hash grid cell key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct CellKey {
    x: i64,
    y: i64,
    z: i64,
}

impl CellKey {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "floor() produces an exact integer; mesh cell coordinates are far from i64::MAX"
    )]
    fn from_point<T: Scalar>(p: MeshPoint3<T>, inv_cell_size: PerMeshLength<T>) -> Self {
        // A length over a length: the cell number has no dimension.
        let inv_cell_size = inv_cell_size.into_base();
        let fx = (p.x * inv_cell_size).floor();
        let fy = (p.y * inv_cell_size).floor();
        let fz = (p.z * inv_cell_size).floor();
        Self {
            x: eunomia::NumericElement::to_f64(fx) as i64,
            y: eunomia::NumericElement::to_f64(fy) as i64,
            z: eunomia::NumericElement::to_f64(fz) as i64,
        }
    }
}

// ── CellIndices ──────────────────────────────────────────────────────────────

/// Stack-allocated, inline representation for spatial hash cell indices.
///
/// Avoids heap allocations for cells containing a single index (the most common case),
/// falling back to a boxed slice for cells containing multiple indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CellIndices {
    /// Exactly 1 index (inline stack-allocated).
    One(u32),
    /// Multiple indices (heap-allocated fallback).
    Many(Box<[u32]>),
}

impl CellIndices {
    /// Get the first index in the cell.
    #[inline]
    #[must_use]
    pub fn first(&self) -> u32 {
        match self {
            Self::One(idx) => *idx,
            Self::Many(slice) => slice[0],
        }
    }

    /// Push a new index to the cell.
    pub fn push(&mut self, idx: u32) {
        let current = std::mem::replace(self, Self::One(idx));
        *self = match current {
            Self::One(i0) => {
                let v = vec![i0, idx];
                Self::Many(v.into_boxed_slice())
            }
            Self::Many(slice) => {
                let mut v = slice.into_vec();
                v.push(idx);
                Self::Many(v.into_boxed_slice())
            }
        };
    }

    /// Access the indices as a slice of `u32`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(idx) => std::slice::from_ref(idx),
            Self::Many(slice) => slice,
        }
    }

    /// Iterate over indices in this cell.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, u32> {
        self.as_slice().iter()
    }
}

impl std::ops::Deref for CellIndices {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a CellIndices {
    type Item = &'a u32;
    type IntoIter = std::slice::Iter<'a, u32>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// ── VertexPool<T> ─────────────────────────────────────────────────────────────

/// A pool of deduplicated vertices backed by a spatial hash grid.
///
/// Generic over scalar precision `T`.  The default `T = f64` keeps all
/// existing call-sites unchanged.
///
/// # Welding Modes
///
/// - **Snap-rounding mode** (`tolerance_sq = None`): pure grid cell hash lookup.
///   Vertices in the same `cell_size`-grid cell are welded unconditionally.  Used
///   for primitive building where grid placement is exact and no distance drift
///   occurs between adjacent vertices.
///
/// - **Tolerance-based mode** (`tolerance_sq = Some(tol_sq)`): checks all 27
///   neighbouring grid cells for any existing vertex within distance `√tol_sq`.
///   Used for CSG operations where Steiner points computed by adjacent faces via
///   different numerical paths may differ by a small floating-point epsilon.
#[derive(Clone)]
pub struct VertexPool<T: Scalar = f64> {
    /// Contiguous vertex storage.
    vertices: Vec<VertexData<T>>,
    /// Spatial hash: grid cell → list of vertex indices in that cell.
    spatial_hash: HashMap<CellKey, CellIndices>,
    /// Vertices `..hashed` are in `spatial_hash`. Later ones were appended
    /// without a weld ([`Self::insert_unique_deferred`], or any insertion
    /// after one) and enter the hash, in index order, the next time
    /// [`Self::insert_or_weld`] looks something up. The deferred order is the
    /// eager order, so a cell's index list, and with it every weld, is the
    /// same as if each vertex had been hashed on insertion.
    hashed: usize,
    /// Inverse of the quantization cell size (1 / `cell_size`).
    inv_cell_size: PerMeshLength<T>,
    /// When `Some(tol_sq)`, `insert_or_weld` performs a distance check in the
    /// 27-neighbour cell neighbourhood instead of a single-cell hash lookup.
    tolerance_sq: Option<MeshArea<T>>,
    /// The unit of the positions, the cell size and the tolerance.
    length_unit: LengthUnit,
}

impl<T: Scalar> VertexPool<T> {
    /// Create a new vertex pool in pure snap-rounding mode.
    ///
    /// A new pool is in millimetres, whichever constructor makes it. See
    /// [`Self::declare_length_unit`] and [`Self::convert_to_length_unit`].
    pub fn new(cell_size: T) -> Self {
        Self {
            vertices: Vec::new(),
            spatial_hash: HashMap::new(),
            hashed: 0,
            inv_cell_size: per_cell(cell_size),
            tolerance_sq: None,
            length_unit: LengthUnit::MILLIMETRE,
        }
    }

    /// Create a new vertex pool in tolerance-based welding mode.
    ///
    /// Points within `tolerance` of an existing vertex are welded to it.
    /// Internally uses a spatial hash grid with `cell_size = tolerance` and
    /// checks all 27 neighbouring cells for a distance match.
    pub fn with_tolerance(cell_size: T, tolerance: T) -> Self {
        Self {
            vertices: Vec::new(),
            spatial_hash: HashMap::new(),
            hashed: 0,
            inv_cell_size: per_cell(cell_size),
            tolerance_sq: Some(MeshArea::from_base(tolerance * tolerance)),
            length_unit: LengthUnit::MILLIMETRE,
        }
    }

    /// Create a new vertex pool of positions in `unit` that welds points within
    /// `distance` of each other.
    ///
    /// The distance is a length, so it is the same in every unit. A bare number, as
    /// [`Self::with_tolerance`] takes, is another length in each.
    ///
    /// ```
    /// use aequitas::systems::si::{quantities::Length, units::{Meter, Nanometer}};
    /// use gaia::infrastructure::storage::VertexPool;
    /// use gaia::LengthUnit;
    /// use leto::geometry::{Point3, Vector3};
    ///
    /// let distance = Length::from_unit::<Nanometer>(500.0);
    /// let mut metres = VertexPool::welding_within(LengthUnit::of::<Meter>(), distance);
    /// for x in [0.0, 0.4e-6, 0.6e-6] {
    ///     metres.insert_or_weld(Point3::new(x, 0.0, 0.0), Vector3::zeros());
    /// }
    /// assert_eq!(metres.len(), 2);
    /// ```
    ///
    /// The unit cannot be left out by accident:
    ///
    /// ```compile_fail,E0308
    /// use gaia::infrastructure::storage::VertexPool;
    /// let _ = VertexPool::<f64>::welding_within(gaia::LengthUnit::default(), 1e-4);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `distance`, stated in `unit`, is not finite and positive.
    #[must_use]
    pub fn welding_within(unit: LengthUnit, distance: Length<T>) -> Self {
        let distance = unit.value_of(distance);
        assert!(
            distance.is_finite() && distance > <T as eunomia::NumericElement>::ZERO,
            "weld distance must be finite and positive, got {distance} {unit}"
        );
        let mut pool = Self::with_tolerance(distance, distance);
        pool.length_unit = unit;
        pool
    }

    /// Create a new vertex pool with reserved capacity in pure snap-rounding mode.
    pub fn with_capacity(capacity: usize, cell_size: T) -> Self {
        Self {
            vertices: Vec::with_capacity(capacity),
            spatial_hash: HashMap::with_capacity(capacity),
            hashed: 0,
            inv_cell_size: per_cell(cell_size),
            tolerance_sq: None,
            length_unit: LengthUnit::MILLIMETRE,
        }
    }

    /// Create a new vertex pool with reserved capacity in tolerance-based welding mode.
    pub fn with_capacity_and_tolerance(capacity: usize, cell_size: T, tolerance: T) -> Self {
        Self {
            vertices: Vec::with_capacity(capacity),
            spatial_hash: HashMap::with_capacity(capacity),
            hashed: 0,
            inv_cell_size: per_cell(cell_size),
            tolerance_sq: Some(MeshArea::from_base(tolerance * tolerance)),
            length_unit: LengthUnit::MILLIMETRE,
        }
    }

    /// Sensible defaults for millifluidic meshes (pure snap-rounding).
    ///
    /// - `cell_size = 1e-4 mm` (100 nm) — points in the same cell are welded.
    #[must_use]
    pub fn default_millifluidic() -> Self {
        Self::new(<T as Scalar>::from_f64(DEFAULT_MESH_CELL_SIZE))
    }

    /// Pool for CSG boolean operations (tolerance-based welding).
    ///
    /// Uses a `1e-4 mm` grid cell with `1e-4 mm` distance-squared tolerance.
    /// This welds Steiner points whose floating-point positions differ by up to
    /// `1e-4 mm` (100 nm) due to different numerical computation paths across
    /// adjacent faces, preventing T-junction seam gaps in the CSG result.
    ///
    /// **Warning:** This uses absolute tolerances and is only correct for meshes
    /// at millimetre-scale. For scale-invariant CSG, use [`Self::for_csg_with_scale`].
    #[must_use]
    pub fn for_csg() -> Self {
        Self::with_tolerance(<T as Scalar>::from_f64(1e-4), <T as Scalar>::from_f64(1e-4))
    }

    /// Scale-relative pool for CSG boolean operations.
    ///
    /// Tolerance is set to `characteristic_length * 1e-4`, providing four
    /// decades of separation between weld radius and mesh extent. This
    /// eliminates the scale-dependent vertex collapse that occurs with
    /// the absolute tolerance in [`Self::for_csg`], while remaining generous
    /// enough to weld Steiner points with floating-point drift from
    /// triangle-triangle intersection near mesh corners.
    ///
    /// # Algorithm
    ///
    /// **Theorem (no false welds):** If all distinct vertex pairs in the input
    /// satisfy `‖vᵢ − vⱼ‖ ≥ L / k` for some separation ratio `k`, then
    /// choosing `ε = L × 10⁻⁴` guarantees no false welds whenever `k < 10⁴`.
    ///
    /// *Proof:* Two distinct vertices weld iff `‖vᵢ − vⱼ‖ < ε`. By hypothesis
    /// `‖vᵢ − vⱼ‖ ≥ L/k > L × 10⁻⁴ = ε` when `k < 10⁴`. ∎
    ///
    /// For typical tessellated geometry, `k < 100`, so four decades is safe.
    ///
    /// # Arguments
    ///
    /// * `characteristic_length` — AABB diagonal or maximum edge length of the
    ///   combined operand meshes.
    #[must_use]
    pub fn for_csg_with_scale(characteristic_length: T) -> Self {
        let rel_tol = characteristic_length * <T as Scalar>::from_f64(1e-4);
        // Floor at machine-precision level to avoid zero-tolerance degenerate grid.
        let tol = if rel_tol > <T as Scalar>::from_f64(1e-15) {
            rel_tol
        } else {
            <T as Scalar>::from_f64(1e-15)
        };
        Self::with_tolerance(tol, tol)
    }

    /// Create an empty clone with the exact same `cell_size`, `tolerance_sq` and
    /// length unit as this pool. Useful for reconstructing a mesh without
    /// regressing to default scalar tolerances.
    #[must_use]
    pub fn empty_clone(&self) -> Self {
        Self {
            vertices: Vec::new(),
            spatial_hash: HashMap::new(),
            hashed: 0,
            inv_cell_size: self.inv_cell_size,
            tolerance_sq: self.tolerance_sq,
            length_unit: self.length_unit,
        }
    }

    /// Create an empty clone with the exact same `cell_size`, `tolerance_sq` and
    /// length unit, reserving capacity in both vertices and spatial hash.
    #[must_use]
    pub fn empty_clone_with_capacity(&self, capacity: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(capacity),
            spatial_hash: HashMap::with_capacity(capacity),
            hashed: 0,
            inv_cell_size: self.inv_cell_size,
            tolerance_sq: self.tolerance_sq,
            length_unit: self.length_unit,
        }
    }

    /// The unit of the positions, the cell size and the weld tolerance.
    #[must_use]
    #[inline]
    pub fn length_unit(&self) -> LengthUnit {
        self.length_unit
    }

    /// State the unit the numbers in this pool are in. **No number changes**, so
    /// the geometry takes another size.
    ///
    /// For numbers that were in `unit` all along, such as the vertices of a file
    /// that does not say. The cell size and the tolerance are among them: the
    /// default of `1e-4` is 100 nm in millimetres and 0.1 mm in metres. To
    /// start a pool in another unit with the same weld distance, call
    /// [`Self::convert_to_length_unit`] on the empty pool, and with a distance
    /// of your own, [`Self::welding_within`].
    pub fn declare_length_unit(&mut self, unit: LengthUnit) {
        self.length_unit = unit;
    }

    /// State the same geometry in `unit`. **The numbers change**: positions, the
    /// cell size and the tolerance, and nothing else, for nothing else in the
    /// pool is a length.
    ///
    /// Does nothing if the pool is in `unit` already.
    pub fn convert_to_length_unit(&mut self, unit: LengthUnit) {
        let current = std::mem::replace(&mut self.length_unit, unit);
        if current == unit {
            return;
        }
        for vertex in &mut self.vertices {
            vertex.position = current.convert_point(vertex.position, unit);
        }
        self.rescale_spatial_hash(<T as Scalar>::from_f64(current.convert(1.0, unit)));
    }

    /// Number of unique vertices.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.vertices.len()
    }

    /// `true` when the pool contains no vertices.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// Insert a vertex, welding if an existing vertex is nearby.
    ///
    /// In **snap-rounding mode** (`tolerance_sq = None`): welds unconditionally
    /// to the first vertex in the same grid cell.
    ///
    /// In **tolerance-based mode** (`tolerance_sq = Some(tol_sq)`): searches all
    /// 27 neighbouring cells and returns the closest existing vertex whose
    /// distance-squared is ≤ `tol_sq`. If none found, inserts a new vertex.
    pub fn insert_or_weld(&mut self, position: Point3<T>, normal: Vector3<T>) -> VertexId {
        self.sync_spatial_hash();
        let position = mesh_point(&position);
        let key = CellKey::from_point(position, self.inv_cell_size);

        if let Some(tol_sq) = self.tolerance_sq {
            // Tolerance-based mode: search 27-neighbour cells.
            let mut best_id: Option<u32> = None;
            let mut best_dist_sq = tol_sq;
            for dz in -1i64..=1 {
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        // Beyond about 9e18 cells from the origin the key
                        // saturates. Whatever cell a wrapped key names, only
                        // a vertex within the tolerance is taken from it.
                        let nk = CellKey {
                            x: key.x.wrapping_add(dx),
                            y: key.y.wrapping_add(dy),
                            z: key.z.wrapping_add(dz),
                        };
                        if let Some(indices) = self.spatial_hash.get(&nk) {
                            for &idx in indices {
                                let v = &self.vertices[idx as usize];
                                let d = v.position.distance_squared(position);
                                if d <= best_dist_sq {
                                    best_dist_sq = d;
                                    best_id = Some(idx);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(idx) = best_id {
                return VertexId::new(idx);
            }
        } else {
            // Snap-rounding mode: single cell lookup.
            if let Some(indices) = self.spatial_hash.get(&key) {
                return VertexId::new(indices.first());
            }
        }

        // No match — insert new vertex.
        let idx = VertexId::raw_from_usize(self.vertices.len());
        self.vertices.push(VertexData::new(position, normal));
        self.hash_vertex(key, idx);
        self.hashed = self.vertices.len();
        VertexId::new(idx)
    }

    /// Insert a vertex **without** deduplication (forced insert).
    ///
    /// The vertex is hashed at once, so a later weld finds it at this
    /// position, unless deferred vertices are already pending; it then
    /// queues behind them (see [`Self::insert_unique_deferred`]).
    pub fn insert_unique(&mut self, position: Point3<T>, normal: Vector3<T>) -> VertexId {
        let idx = VertexId::raw_from_usize(self.vertices.len());
        let position = mesh_point(&position);
        let key = CellKey::from_point(position, self.inv_cell_size);
        self.vertices.push(VertexData::new(position, normal));
        if self.hashed + 1 == self.vertices.len() {
            self.hash_vertex(key, idx);
            self.hashed = self.vertices.len();
        }
        VertexId::new(idx)
    }

    /// Append a vertex **without** deduplication and without touching the
    /// spatial hash.
    ///
    /// For bulk producers whose sharing is exact by construction — the
    /// marching-cubes edge cache, a mesh read from an indexed file — and that
    /// never weld: they pay only the push. Should a weld into the pool follow
    /// ([`Self::insert_or_weld`]), the pending vertices are hashed first, in
    /// index order, at their positions at that time, so the weld sees every
    /// vertex exactly as eager hashing would have placed it.
    pub fn insert_unique_deferred(&mut self, position: Point3<T>, normal: Vector3<T>) -> VertexId {
        let idx = VertexId::raw_from_usize(self.vertices.len());
        self.vertices
            .push(VertexData::new(mesh_point(&position), normal));
        VertexId::new(idx)
    }

    /// Add `idx` to the index list of cell `key`.
    #[inline]
    fn hash_vertex(&mut self, key: CellKey, idx: u32) {
        self.spatial_hash
            .entry(key)
            .and_modify(|indices| indices.push(idx))
            .or_insert(CellIndices::One(idx));
    }

    /// Hash every vertex appended since the hash was last complete.
    fn sync_spatial_hash(&mut self) {
        let len = self.vertices.len();
        if self.hashed == len {
            return;
        }
        if self.spatial_hash.is_empty() {
            self.spatial_hash.reserve(len - self.hashed);
        }
        for index in self.hashed..len {
            let key = CellKey::from_point(self.vertices[index].position, self.inv_cell_size);
            self.hash_vertex(key, VertexId::raw_from_usize(index));
        }
        self.hashed = len;
    }

    /// Drop the spatial hash after every position moved; it is rebuilt from
    /// the current positions by the next weld, if one ever comes.
    pub(crate) fn invalidate_spatial_hash(&mut self) {
        self.spatial_hash.clear();
        self.hashed = 0;
    }

    /// Get vertex data by ID.
    #[inline]
    pub fn get(&self, id: VertexId) -> &VertexData<T> {
        &self.vertices[id.as_usize()]
    }

    /// Get vertex data mutably by ID.
    #[inline]
    pub fn get_mut(&mut self, id: VertexId) -> &mut VertexData<T> {
        &mut self.vertices[id.as_usize()]
    }

    /// Get vertex position by ID, as bare numbers.
    ///
    /// [`Self::mesh_position`] is the same position as a length on each axis.
    #[must_use]
    #[inline]
    pub fn position(&self, id: VertexId) -> Point3<T> {
        untyped_point(self.mesh_position(id))
    }

    /// Get vertex position by ID, in the [unit of the pool](Self::length_unit).
    ///
    /// ```
    /// use aequitas::systems::si::{quantities::Length, units::Millimeter};
    /// use gaia::domain::core::length_unit::MeshLength;
    /// use gaia::infrastructure::storage::VertexPool;
    /// use leto::geometry::{metric::*, Point3, Vector3};
    ///
    /// let mut pool = VertexPool::<f64>::default_millifluidic();
    /// let [a, b] = [[0.0; 3], [3.0, 4.0, 0.0]]
    ///     .map(|p| pool.insert_unique(Point3::from_array(p), Vector3::zeros()));
    /// let edge: MeshLength = pool.mesh_position(a).distance(pool.mesh_position(b));
    /// let edge: Length = pool.length_unit().to_si(edge);
    /// assert_eq!(edge, Length::from_unit::<Millimeter>(5.0));
    /// ```
    #[must_use]
    #[inline]
    pub fn mesh_position(&self, id: VertexId) -> MeshPoint3<T> {
        self.vertices[id.as_usize()].position
    }

    /// Get vertex normal by ID.
    #[must_use]
    #[inline]
    pub fn normal(&self, id: VertexId) -> &Vector3<T> {
        &self.vertices[id.as_usize()].normal
    }

    /// Set vertex normal by ID.
    #[inline]
    pub fn set_normal(&mut self, id: VertexId, normal: Vector3<T>) {
        self.vertices[id.as_usize()].normal = normal;
    }

    /// Set vertex normal by raw index (for bulk updates).
    #[inline]
    pub fn set_normal_by_index(&mut self, index: usize, normal: Vector3<T>) {
        self.vertices[index].normal = normal;
    }

    /// Iterate over all (id, data) pairs.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (VertexId, &VertexData<T>)> {
        self.vertices
            .iter()
            .enumerate()
            .map(|(i, v)| (VertexId::from_usize(i), v))
    }

    /// Iterate over all vertex positions, in the [unit of the pool](Self::length_unit).
    #[inline]
    pub fn mesh_positions(&self) -> impl Iterator<Item = MeshPoint3<T>> + '_ {
        self.vertices.iter().map(|v| v.position)
    }

    /// Iterate over all vertex positions, as bare numbers.
    #[inline]
    pub fn positions(&self) -> impl Iterator<Item = Point3<T>> + '_ {
        self.vertices.iter().map(|v| untyped_point(v.position))
    }

    /// Return the exact weld grid cell size.
    #[must_use]
    pub fn cell_size(&self) -> T {
        <T as eunomia::NumericElement>::ONE / self.inv_cell_size.into_base()
    }

    /// Return the weld tolerance, if tolerance-based welding is enabled.
    #[must_use]
    pub fn tolerance(&self) -> Option<T> {
        self.tolerance_sq.map(|square| square.sqrt().into_base())
    }

    /// Update the exact position of a previously inserted vertex.
    ///
    /// Exclusively intended for post-processing topological relaxation (e.g., Laplacian
    /// surface smoothing) where the spatial hash coherence is no longer required.
    pub fn set_position(&mut self, id: VertexId, new_pos: Point3<T>) {
        self.vertices[id.as_usize()].position = mesh_point(&new_pos);
    }

    /// Rescale the spatial index when every stored position is multiplied by
    /// `coordinate_scale`.
    ///
    /// The hash is dropped, not rebuilt: the next weld rehashes every vertex
    /// in index order (see [`Self::sync_spatial_hash`]), which is the table an
    /// eager rebuild would have produced, and a pool that never welds again
    /// never pays for it.
    pub(crate) fn rescale_spatial_hash(&mut self, coordinate_scale: T) {
        self.inv_cell_size = self.inv_cell_size / coordinate_scale;
        if let Some(tolerance_sq) = &mut self.tolerance_sq {
            *tolerance_sq = *tolerance_sq * coordinate_scale * coordinate_scale;
        }
        self.invalidate_spatial_hash();
    }

    /// Clear all vertices and the spatial hash.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.spatial_hash.clear();
        self.hashed = 0;
    }
}

impl<T: Scalar> Default for VertexPool<T> {
    fn default() -> Self {
        Self::default_millifluidic()
    }
}

#[cfg(test)]
mod tests;
