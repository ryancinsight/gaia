//! Pool construction and capacity policy.
use super::{HashMap, Length, LengthUnit, Scalar, VertexPool, DEFAULT_MESH_CELL_SIZE};

impl<T: Scalar> VertexPool<T> {
    /// Reserve contiguous node storage without allocating weld buckets.
    ///
    /// The hashed prefix is unchanged. The first weld reserves its own
    /// index from the actual node count in `sync_spatial_hash`.
    pub(crate) fn reserve_deferred(&mut self, additional: usize) {
        self.vertices.reserve_exact(additional);
    }

    /// Create a new vertex pool in pure snap-rounding mode.
    ///
    /// A new pool is in millimetres, whichever constructor makes it. See
    /// [`Self::declare_length_unit`] and [`Self::convert_to_length_unit`].
    pub fn new(cell_size: T) -> Self {
        Self {
            vertices: Vec::new(),
            spatial_hash: HashMap::new(),
            hashed: 0,
            inv_cell_size: <T as eunomia::NumericElement>::ONE / cell_size,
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
            inv_cell_size: <T as eunomia::NumericElement>::ONE / cell_size,
            tolerance_sq: Some(tolerance * tolerance),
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
            inv_cell_size: <T as eunomia::NumericElement>::ONE / cell_size,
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
            inv_cell_size: <T as eunomia::NumericElement>::ONE / cell_size,
            tolerance_sq: Some(tolerance * tolerance),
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
}
