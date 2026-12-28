//! Profile sweep along a path to generate channel geometry.
//!
//! This is the core extrusion engine — the equivalent of blue2mesh's
//! `ExtrusionEngine` but producing indexed mesh faces directly.

use crate::application::channel::path::{ChannelPath, FrenetFrame};
use crate::application::channel::profile::ChannelProfile;
use crate::domain::core::index::{RegionId, VertexId};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::topology::PackedRows;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use thiserror::Error as ThisError;

/// Error returned when sweep inputs violate their structural contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ThisError)]
#[non_exhaustive]
pub enum SweepError {
    /// Width scales must provide one value for each path station.
    #[error("sweep width scale count {actual} does not match path station count {expected}")]
    WidthScaleCountMismatch {
        /// Number of path stations required by the sweep.
        expected: usize,
        /// Number of supplied width scales.
        actual: usize,
    },
}

/// Sweep mesher: sweeps a 2D profile along a 3D path.
///
/// The profile is made of typed lengths and is converted to the unit of the pool
/// ([`VertexPool::length_unit`]), millimetres unless the pool says otherwise. The
/// path is bare numbers, which have to be in that unit.
pub struct SweepMesher {
    /// Whether to cap the start of the sweep.
    pub cap_start: bool,
    /// Whether to cap the end of the sweep.
    pub cap_end: bool,
}

impl SweepMesher {
    /// Create with default settings (both ends capped).
    #[must_use]
    pub fn new() -> Self {
        Self {
            cap_start: true,
            cap_end: true,
        }
    }

    /// Sweep a profile along a path, producing indexed faces.
    ///
    /// Returns the list of generated faces. New vertices are inserted into
    /// `vertex_pool` via welding.
    pub fn sweep(
        &self,
        profile: &ChannelProfile,
        path: &ChannelPath,
        vertex_pool: &mut VertexPool,
        region: RegionId,
    ) -> Vec<FaceData> {
        self.sweep_inner(profile, path, |_| 1.0, vertex_pool, region)
    }

    /// Sweep a profile with variable width scaling along a path.
    ///
    /// `width_scales` must have the same length as the path stations.
    ///
    /// # Errors
    ///
    /// Returns [`SweepError::WidthScaleCountMismatch`] when the number of
    /// scales differs from the number of path stations. The vertex pool is
    /// unchanged on this error.
    pub fn sweep_variable(
        &self,
        profile: &ChannelProfile,
        path: &ChannelPath,
        width_scales: &[f64],
        vertex_pool: &mut VertexPool,
        region: RegionId,
    ) -> Result<Vec<FaceData>, SweepError> {
        let n_stations = path.points().len();
        if width_scales.len() != n_stations {
            return Err(SweepError::WidthScaleCountMismatch {
                expected: n_stations,
                actual: width_scales.len(),
            });
        }
        Ok(self.sweep_inner(profile, path, |i| width_scales[i], vertex_pool, region))
    }

    /// Canonical sweep kernel shared by `sweep` and `sweep_variable`.
    ///
    /// `scale_x_fn(station_index)` returns the X-scale at that station.
    fn sweep_inner(
        &self,
        profile: &ChannelProfile,
        path: &ChannelPath,
        scale_x_fn: impl Fn(usize) -> f64,
        vertex_pool: &mut VertexPool,
        region: RegionId,
    ) -> Vec<FaceData> {
        let profile_pts = profile.generate_points_in(vertex_pool.length_unit());
        let frames = path.compute_frames();
        let n_profile = profile_pts.len();
        let n_stations = frames.len();

        let mut ring_values: Vec<VertexId> = Vec::with_capacity(n_stations * n_profile);
        let mut ring_offsets: Vec<usize> = Vec::with_capacity(n_stations + 1);
        ring_offsets.push(0);
        for (i, frame) in frames.iter().enumerate() {
            let scale_x = scale_x_fn(i);
            let miter = miter_at(path.points(), i, frame);
            for pt2d in &profile_pts {
                let offset = frame.normal * (pt2d[0] * scale_x) + frame.binormal * pt2d[1];
                let offset = match miter {
                    Some((across, stretch)) => {
                        offset + across * ((stretch - 1.0) * offset.dot(across))
                    }
                    None => offset,
                };
                let pos = frame.position + offset;
                let outward = offset.normalize();
                let vid = vertex_pool.insert_or_weld(pos, outward);
                ring_values.push(vid);
            }
            ring_offsets.push(ring_values.len());
        }
        let rings = PackedRows::from_parts(ring_offsets, ring_values);

        let mut faces = Vec::new();

        for s in 0..(n_stations - 1) {
            let ring_a = &rings[s];
            let ring_b = &rings[s + 1];
            for i in 0..n_profile {
                let j = (i + 1) % n_profile;
                faces.push(FaceData::new(ring_a[i], ring_b[j], ring_b[i], region));
                faces.push(FaceData::new(ring_a[i], ring_a[j], ring_b[j], region));
            }
        }

        if self.cap_start && n_profile >= 3 {
            let center_pos = frames[0].position;
            let center_normal = -frames[0].tangent;
            let center = vertex_pool.insert_or_weld(center_pos, center_normal);
            let ring = &rings[0];
            for i in 0..n_profile {
                let j = (i + 1) % n_profile;
                faces.push(FaceData::new(center, ring[j], ring[i], region));
            }
        }

        if self.cap_end && n_profile >= 3 {
            let last = n_stations - 1;
            let center_pos = frames[last].position;
            let center_normal = frames[last].tangent;
            let center = vertex_pool.insert_or_weld(center_pos, center_normal);
            let ring = &rings[last];
            for i in 0..n_profile {
                let j = (i + 1) % n_profile;
                faces.push(FaceData::new(center, ring[i], ring[j], region));
            }
        }

        faces
    }
}

/// The stretch of the ring at a bend, so that it is the miter of the two
/// segments: the cut of a straight channel by the plane halfway between them.
///
/// The ring lies across the mean tangent, which meets each segment at half the
/// bend angle, so a channel of constant width is `1 / cos(half)` wide there along
/// the direction in which the path turns. Without it the walls pinch in at
/// every bend. A bend that nearly doubles back has a long miter, as a channel of
/// that shape does. `None` at the ends and where the path runs straight on.
fn miter_at(points: &[Point3r], station: usize, frame: &FrenetFrame) -> Option<(Vector3r, f64)> {
    let (before, here, after) = (
        points.get(station.checked_sub(1)?)?,
        points.get(station)?,
        points.get(station + 1)?,
    );
    let incoming = (here - before).normalize();
    let outgoing = (after - here).normalize();
    let turn = outgoing - incoming;
    let turn_length = turn.norm();
    let half_cos = incoming.dot(frame.tangent);
    (turn_length > 0.0 && half_cos > 0.0).then(|| (turn / turn_length, 1.0 / half_cos))
}

impl Default for SweepMesher {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use aequitas::systems::si::quantities::Length;

    use super::*;
    use crate::domain::core::scalar::Point3r;

    /// Pins the pre-refactor ring/face vertex-id layout for the same fixture
    /// `matching_width_scales_reach_the_canonical_sweep_kernel` already
    /// exercises (3 stations, 4-point rectangular profile, both caps): ring
    /// `s` occupies vertex ids `[4*s, 4*s+4)` in construction order, followed
    /// by the start-cap center (id 12) then the end-cap center (id 13). The
    /// `PackedRows` storage swap must not reorder or drop rows, so the exact
    /// vertex-id triples of the first interior quad and both cap fans must
    /// hold unchanged before and after it.
    #[test]
    fn sweep_ring_topology_is_pinned() {
        let path = ChannelPath::new(vec![
            Point3r::origin(),
            Point3r::new(1.0, 0.0, 0.0),
            Point3r::new(2.0, 0.0, 0.0),
        ])
        .expect("valid path");
        let profile = ChannelProfile::Rectangular {
            width: Length::from_base(1.0),
            height: Length::from_base(1.0),
        };
        let mut vertex_pool = VertexPool::default_millifluidic();
        let faces = SweepMesher::new()
            .sweep_variable(
                &profile,
                &path,
                &[1.0, 0.9, 1.1],
                &mut vertex_pool,
                RegionId::from_usize(0),
            )
            .expect("matching scales must build");

        assert_eq!(faces.len(), 24);
        assert_eq!(vertex_pool.len(), 14);

        // Interior loop, s = 0, i = 0, j = 1: ring_a = ring 0 (ids 0-3),
        // ring_b = ring 1 (ids 4-7).
        assert_eq!(
            faces[0],
            FaceData::new(
                VertexId::from_usize(0),
                VertexId::from_usize(5),
                VertexId::from_usize(4),
                RegionId::from_usize(0),
            )
        );
        assert_eq!(
            faces[1],
            FaceData::new(
                VertexId::from_usize(0),
                VertexId::from_usize(1),
                VertexId::from_usize(5),
                RegionId::from_usize(0),
            )
        );

        // Start cap: center is vertex id 12, appended right after the 12
        // ring vertices (3 stations * 4 profile points).
        assert_eq!(
            faces[16],
            FaceData::new(
                VertexId::from_usize(12),
                VertexId::from_usize(1),
                VertexId::from_usize(0),
                RegionId::from_usize(0),
            )
        );
        // End cap: center is vertex id 13, referencing the last ring
        // (ids 8-11).
        assert_eq!(
            faces[20],
            FaceData::new(
                VertexId::from_usize(13),
                VertexId::from_usize(8),
                VertexId::from_usize(9),
                RegionId::from_usize(0),
            )
        );
    }

    #[test]
    fn reports_width_scale_count_mismatch_without_mutating_the_pool() {
        let path = ChannelPath::new(vec![
            Point3r::origin(),
            Point3r::new(1.0, 0.0, 0.0),
            Point3r::new(2.0, 0.0, 0.0),
        ])
        .expect("valid path");
        let profile = ChannelProfile::Rectangular {
            width: Length::from_base(1.0),
            height: Length::from_base(1.0),
        };
        let mut vertex_pool = VertexPool::default_millifluidic();
        let before = vertex_pool.len();
        let error = SweepMesher::new()
            .sweep_variable(
                &profile,
                &path,
                &[1.0, 0.9],
                &mut vertex_pool,
                RegionId::from_usize(0),
            )
            .expect_err("mismatched scales must fail");

        assert_eq!(
            error,
            SweepError::WidthScaleCountMismatch {
                expected: 3,
                actual: 2,
            }
        );
        assert_eq!(vertex_pool.len(), before);
    }

    #[test]
    fn matching_width_scales_reach_the_canonical_sweep_kernel() {
        let path = ChannelPath::new(vec![
            Point3r::origin(),
            Point3r::new(1.0, 0.0, 0.0),
            Point3r::new(2.0, 0.0, 0.0),
        ])
        .expect("valid path");
        let profile = ChannelProfile::Rectangular {
            width: Length::from_base(1.0),
            height: Length::from_base(1.0),
        };
        let mut vertex_pool = VertexPool::default_millifluidic();
        let faces = SweepMesher::new()
            .sweep_variable(
                &profile,
                &path,
                &[1.0, 0.9, 1.1],
                &mut vertex_pool,
                RegionId::from_usize(0),
            )
            .expect("matching scales must build");

        assert_eq!(faces.len(), 24);
        assert_eq!(vertex_pool.len(), 14);
    }

    /// The ring at a right-angle bend is the miter of the two segments, so the
    /// walls of a 1 mm channel stay 0.5 mm from the path on either side.
    #[test]
    fn a_bend_keeps_the_channel_width() {
        let path = ChannelPath::new(vec![
            Point3r::origin(),
            Point3r::new(10.0, 0.0, 0.0),
            Point3r::new(10.0, 10.0, 0.0),
        ])
        .expect("valid path");
        let profile = ChannelProfile::Rectangular {
            width: Length::from_base(1e-3),
            height: Length::from_base(1e-3),
        };
        let mut vertex_pool = VertexPool::default_millifluidic();
        let _ =
            SweepMesher::new().sweep(&profile, &path, &mut vertex_pool, RegionId::from_usize(0));
        // Ring 1 is the bend: its corners are where the walls x = 10 +- 0.5 of
        // the second segment meet the walls y = -+0.5 of the first.
        let mut corners = (4..8)
            .map(|id| {
                let p = vertex_pool.position(VertexId::from_usize(id));
                [p.x, p.y]
            })
            .collect::<Vec<_>>();
        corners.sort_by(|a, b| a[0].total_cmp(&b[0]));
        for (actual, expected) in
            corners
                .iter()
                .zip([[9.5, 0.5], [9.5, 0.5], [10.5, -0.5], [10.5, -0.5]])
        {
            assert!(
                (actual[0] - expected[0]).abs() < 1e-12 && (actual[1] - expected[1]).abs() < 1e-12,
                "{corners:?}"
            );
        }
    }
}
