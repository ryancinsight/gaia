//! Standalone spatial hash grid for point queries.
//!
//! This is the same algorithm used inside `VertexPool`, but exposed as a
//! generic utility for any point set.
//!
//! `GridCell` is defined in `snap` (the canonical SSOT) and re-exported here
//! to eliminate the duplicate struct that previously existed in both modules.

use hashbrown::HashMap;

use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::infrastructure::storage::CellIndices;

/// Canonical 3-D grid cell key — re-exported from [`snap::GridCell`].
///
/// [`snap::GridCell`]: crate::application::welding::snap::GridCell
pub use super::snap::GridCell;

/// A spatial hash grid mapping 3D points to bucket indices.
pub struct SpatialHashGrid {
    /// Buckets: grid cell → list of indices.
    buckets: HashMap<GridCell, CellIndices>,
    /// Reciprocal of cell size.
    inv_cell_size: f64,
}

impl SpatialHashGrid {
    /// Create a new spatial hash grid.
    ///
    /// `cell_size` should be roughly the search radius for typical queries.
    ///
    /// # Panics
    ///
    /// Panics if `cell_size` is less than or equal to zero.
    #[must_use]
    pub fn new(cell_size: f64) -> Self {
        assert!(cell_size > 0.0, "cell_size must be positive");
        Self {
            buckets: HashMap::new(),
            inv_cell_size: 1.0 / cell_size,
        }
    }

    /// Insert a point with a given index.
    pub fn insert(&mut self, point: &Point3r, index: u32) {
        let cell = GridCell::from_point(point, self.inv_cell_size);
        self.buckets
            .entry(cell)
            .and_modify(|indices| indices.push(index))
            .or_insert(CellIndices::One(index));
    }

    /// Query: find all indices within `radius` of `point`.
    ///
    /// Searches the 3×3×3 neighborhood and filters by actual distance.
    #[must_use]
    pub fn query_radius(&self, point: &Point3r, radius: f64, positions: &[Point3r]) -> Vec<u32> {
        let mut results = Vec::new();
        self.query_radius_to(point, radius, positions, &mut results);
        results
    }

    /// Query: find all indices within `radius` of `point`, appending them to the provided vector.
    ///
    /// Searches the 3×3×3 neighborhood and filters by actual distance.
    pub fn query_radius_to(
        &self,
        point: &Point3r,
        radius: f64,
        positions: &[Point3r],
        out: &mut Vec<u32>,
    ) {
        let radius_sq = radius * radius;

        self.for_each_bucket_within(point, radius, |indices| {
            for &idx in indices {
                let dist_sq = (positions[idx as usize] - point).norm_squared();
                if dist_sq <= radius_sq {
                    out.push(idx);
                }
            }
        });
    }

    /// Find the nearest point within `radius`, if any.
    #[must_use]
    pub fn query_nearest(
        &self,
        point: &Point3r,
        radius: f64,
        positions: &[Point3r],
    ) -> Option<u32> {
        let radius_sq = radius * radius;
        let mut best: Option<(u32, f64)> = None;

        self.for_each_bucket_within(point, radius, |indices| {
            for &idx in indices {
                let dist_sq = (positions[idx as usize] - point).norm_squared();
                if dist_sq <= radius_sq && best.is_none_or(|(_, d)| dist_sq < d) {
                    best = Some((idx, dist_sq));
                }
            }
        });

        best.map(|(idx, _)| idx)
    }

    /// Visit the buckets of the cells that meet the cube of half-width
    /// `radius` around `point`.
    ///
    /// A fixed 27-cell neighbourhood holds every point within one cell size
    /// only: a larger radius missed points in farther cells. The cells from
    /// the one holding `point - radius` to the one holding `point + radius`
    /// hold every point within `radius` for any radius, and are at most 8
    /// for a radius under half a cell. When that box has more cells than the
    /// grid has buckets, the occupied buckets are visited instead.
    fn for_each_bucket_within(
        &self,
        point: &Point3r,
        radius: f64,
        mut visit: impl FnMut(&CellIndices),
    ) {
        let reach = Vector3r::new(radius, radius, radius);
        let lo = GridCell::from_point(&(point - reach), self.inv_cell_size);
        let hi = GridCell::from_point(&(point + reach), self.inv_cell_size);
        let span =
            |a: i64, b: i64| u64::try_from(i128::from(b) - i128::from(a) + 1).unwrap_or(u64::MAX);
        let cells = span(lo.x, hi.x)
            .saturating_mul(span(lo.y, hi.y))
            .saturating_mul(span(lo.z, hi.z));
        if cells > self.buckets.len() as u64 {
            self.buckets.values().for_each(visit);
            return;
        }
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    if let Some(indices) = self.buckets.get(&GridCell { x, y, z }) {
                        visit(indices);
                    }
                }
            }
        }
    }

    /// Clear the grid.
    pub fn clear(&mut self) {
        self.buckets.clear();
    }
}
