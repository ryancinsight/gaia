//! Surface-of-revolution (lathe / revolve) primitive.
//!
//! Sweeps a 2D profile curve in the YR plane (Y = axial, R = radial) around
//! the Y axis by a specified angle to produce a watertight solid.
//!
//! ## Profile
//!
//! The profile is the section of the solid in the half-plane right of the axis,
//! as a list of `(r, y)` points where:
//! - `r ≥ 0` is the **radial distance** from the Y axis
//! - `y` is the **axial coordinate**
//!
//! It is a **simple polygon**: its last point joins the first, no two points
//! share a place, and no two sides share more than a common corner. It may run
//! in either direction. Repeating the first point at the end changes nothing.
//!
//! Points along a straight line, two or more, are a wall that bounds no region by
//! itself. It encloses the region between it and the axis: `(0, 2), (1, 0)` is a
//! cone, and `(1, 0), (1, 2)` a cylinder, also with `(1, 1)` in between. Ending a
//! wall at its first point makes it a loop without area, which is refused.
//!
//! Points are taken as repeated, on one line, or on the axis when they are so to
//! single precision: within `5e-7` of the size of the profile, or for the axis
//! of its largest radius. `sin π` is not zero in floating point.
//!
//! ## Winding Convention
//!
//! All faces use **outward CCW** winding (right-hand rule → outward normal,
//! `signed_volume > 0`), whichever way the profile runs.
//!
//! ## Topology
//!
//! Each side of the profile sweeps `m` quads in `m` angular segments. Where it
//! ends on the axis the quad is a triangle, and all of them meet in one vertex.
//! A side along the axis sweeps nothing.
//!
//! - A **full revolution** (`angle = 2π`) has no caps. It is a torus (`χ = 0`)
//!   if the profile stays off the axis. Otherwise each stretch of the profile
//!   from the axis to the axis is a sphere (`χ = 2`). Where two of them meet in
//!   a single point of the axis, each has a vertex there.
//! - A **partial revolution** has the profile as its cap at both ends, and is a
//!   sphere (`χ = 2`). An angle that brings all of the profile back to within
//!   the weld distance of the mesh is taken for `2π`.
//!
//! ## Analytical Volume
//!
//! By Pappus's centroid theorem:
//! `V = R̄ · A_profile · angle`
//! where `R̄` is the centroid radius of the profile and `A_profile` is its area.
//! The mesh, whose sections are polygons inscribed in circles, has exactly
//! `sin(h) / h` times that volume for the angular step `h = angle / m`.
//!
//! ## Example
//!
//! ```rust
//! use aequitas::systems::si::{quantities::Angle, units::Degree};
//! use gaia::{RevolutionSweep, primitives::PrimitiveMesh};
//!
//! // Revolve a rectangular profile → hollow cylinder
//! let sweep = RevolutionSweep {
//!     profile: vec![(0.5, 0.0), (1.0, 0.0), (1.0, 2.0), (0.5, 2.0)],
//!     segments: 8,
//!     ..RevolutionSweep::default()
//! }
//! .with_angle(Angle::from_unit::<Degree>(360.0));
//! let mesh = sweep.build().unwrap();
//! assert_eq!(mesh.face_count(), 2 * 4 * 8);
//! assert!(mesh.signed_volume() > 0.0);
//! ```

use aequitas::systems::si::quantities::Angle;
use eunomia::FloatElement;
use std::f64::consts::TAU;

use super::profile::winding;
use super::rings::{closes_on_itself, VertexRings};
use super::{PrimitiveError, PrimitiveMesh};
use crate::domain::core::index::{RegionId, VertexId};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::polygon::PolygonTriangulator;
use crate::domain::geometry::predicates::Orientation;
use crate::domain::mesh::IndexedMesh;
use leto::geometry::{Point2, Vector2};

/// The share of the size of a profile that rounding its coordinates to single
/// precision, or computing them from a rounded angle, can move a point by.
const ROUNDING: f64 = 4.0 * f32::EPSILON as f64;

/// Builds a solid of revolution by sweeping a 2D profile in the YR plane
/// around the Y axis.
///
/// # Invariants
///
/// - `profile.len() >= 2`  (at least one segment)
/// - The profile is a simple polygon, or a straight wall that is closed through
///   the axis
/// - All `r` values in profile are `≥ 0`
/// - `segments >= 3`
/// - `0 < angle <= 2π`
///
/// # Example
///
/// ```rust
/// use aequitas::systems::si::{quantities::Angle, units::Degree};
/// use gaia::{RevolutionSweep, primitives::PrimitiveMesh};
///
/// // A quarter of a torus-like ring
/// let mesh = RevolutionSweep {
///     profile: vec![(2.0, -1.0), (3.0, 0.0), (2.0, 1.0)],
///     segments: 8,
///     ..RevolutionSweep::default()
/// }
/// .with_angle(Angle::from_unit::<Degree>(90.0))
/// .build()
/// .unwrap();
/// assert!(mesh.face_count() > 0);
/// ```
#[derive(Clone, Debug)]
pub struct RevolutionSweep {
    /// Profile points as `(r, y)` pairs.  `r` is radial distance from the
    /// Y axis (≥ 0); `y` is the axial coordinate.  The last point joins the
    /// first, which may be repeated to say so.  Either direction will do.
    pub profile: Vec<(f64, f64)>,
    /// Number of angular subdivisions around the Y axis (≥ 3).
    pub segments: usize,
    /// Total sweep angle in radians.  Use `TAU` (= 2π) for a full revolution.
    /// Must be in `(0, TAU]`.
    #[deprecated(
        since = "0.14.0",
        note = "use with_angle to set it and angle() to read it, as an Angle"
    )]
    pub angle: f64,
}

impl Default for RevolutionSweep {
    /// Default: revolve a wall at radius 1, 2 units tall, by 360° → cylinder.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    fn default() -> Self {
        Self {
            profile: vec![(1.0, 0.0), (1.0, 2.0)],
            segments: 32,
            angle: TAU,
        }
    }
}

impl RevolutionSweep {
    /// Set the total sweep angle. It must be in `(0, 2π]`, where 2π is a full
    /// revolution.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn with_angle(mut self, angle: Angle<f64>) -> Self {
        self.angle = angle.into_base();
        self
    }

    /// The total sweep angle.
    #[expect(
        deprecated,
        reason = "the raw field holds the angle until it is removed"
    )]
    #[must_use]
    pub fn angle(&self) -> Angle<f64> {
        Angle::from_base(self.angle)
    }
}

impl PrimitiveMesh for RevolutionSweep {
    fn build(&self) -> Result<IndexedMesh, PrimitiveError> {
        build(self)
    }
}

/// The section of the solid that `profile` describes: a simple polygon that
/// runs counter-clockwise, whose points on the axis have `r = 0` exactly.
fn section(profile: &[(f64, f64)]) -> Result<Vec<Point2<f64>>, PrimitiveError> {
    if let Some((r, y)) = profile
        .iter()
        .find(|(r, y)| !r.is_finite() || !y.is_finite())
    {
        return Err(PrimitiveError::InvalidParam(format!(
            "profile points must be finite, got ({r}, {y})"
        )));
    }
    let on_axis = ROUNDING * profile.iter().fold(0.0, |most: f64, &(r, _)| most.max(r));
    if let Some((r, _)) = profile.iter().find(|&&(r, _)| r < -on_axis) {
        return Err(PrimitiveError::InvalidParam(format!(
            "all radial values must be ≥ 0, got {r}"
        )));
    }
    let mut section: Vec<Point2<f64>> = profile
        .iter()
        .map(|&(r, y)| Point2::new(if r <= on_axis { 0.0 } else { r }, y))
        .collect();

    let no_area = || PrimitiveError::InvalidParam("profile encloses no area".into());
    if let Some([first, last]) = straight_wall(&section) {
        let wall = last - first;
        if wall.y.abs() <= ROUNDING * wall.norm() || first.x.max(last.x) <= 0.0 {
            return Err(no_area());
        }
        // Add the feet of both ends on the axis. An end on the axis is its own.
        let ends = [last, first].into_iter().filter(|end| end.x > 0.0);
        section.extend(ends.map(|end| Point2::new(0.0, end.y)));
    } else {
        let gap = section[section.len() - 1] - section[0];
        if gap.x.abs().max(gap.y.abs()) <= ROUNDING * size_of(&section) {
            section.pop();
        }
        if section.len() < 3 {
            return Err(no_area());
        }
    }

    if winding(&section)? == Orientation::Negative {
        section[1..].reverse();
    }
    Ok(section)
}

/// The longer side of the box around `points`.
fn size_of(points: &[Point2<f64>]) -> f64 {
    let (mut low, mut high) = (points[0], points[0]);
    for point in points {
        low = Point2::new(low.x.min(point.x), low.y.min(point.y));
        high = Point2::new(high.x.max(point.x), high.y.max(point.y));
    }
    (high.x - low.x).max(high.y - low.y)
}

/// The ends of `points` if these follow each other along a straight line.
fn straight_wall(points: &[Point2<f64>]) -> Option<[Point2<f64>; 2]> {
    let ends = [points[0], points[points.len() - 1]];
    let [first, last] = ends;
    let along = last - first;
    let length = along.norm();
    let is_wall = points.windows(2).all(|pair| {
        let (step, offset) = (pair[1] - pair[0], pair[1] - first);
        let height = along.x * offset.y - along.y * offset.x;
        step.dot(along) > 0.0 && height.abs() <= ROUNDING * length * length
    });
    is_wall.then_some(ends)
}

/// The corners of `section` that a full revolution sweeps.
///
/// Inside a side along the axis there are none. A corner that touches the axis
/// between two sides that leave it is the end of two walls, and appears twice.
fn split_at_axis(section: &[Point2<f64>]) -> Vec<Point2<f64>> {
    let n = section.len();
    let is_on_axis = |i: usize| section[i % n].x == 0.0;
    let mut corners = Vec::with_capacity(n + 1);
    for (i, &corner) in section.iter().enumerate() {
        let walls = [i + n - 1, i + 1].map(|other| usize::from(!is_on_axis(other)));
        let copies = if is_on_axis(i) {
            walls[0] + walls[1]
        } else {
            1
        };
        corners.extend(std::iter::repeat_n(corner, copies));
    }
    corners
}

/// The outward normals in the half-plane at each corner of `section`: the mean
/// of those of its sides, or zero if both lie on the axis.
fn corner_normals(section: &[Point2<f64>]) -> Vec<Vector2<f64>> {
    let n = section.len();
    // The interior is to the left of each side.
    let side_normal = |i: usize| {
        let (from, to) = (section[i], section[(i + 1) % n]);
        if from.x == 0.0 && to.x == 0.0 {
            Vector2::zeros()
        } else {
            Vector2::new(to.y - from.y, from.x - to.x).normalize()
        }
    };
    let mut before = side_normal(n - 1);
    (0..n)
        .map(|i| {
            let after = side_normal(i);
            let both = before + after;
            before = after;
            if both.norm() > 1e-14 {
                both.normalize()
            } else {
                after
            }
        })
        .collect()
}

fn build(s: &RevolutionSweep) -> Result<IndexedMesh, PrimitiveError> {
    let np = s.profile.len();
    if np < 2 {
        return Err(PrimitiveError::TooFewSegments(np));
    }
    if s.segments < 3 {
        return Err(PrimitiveError::TooFewSegments(s.segments));
    }
    let angle = s.angle().into_base();
    if !(angle > 0.0 && angle <= TAU + 1e-12) {
        return Err(PrimitiveError::InvalidParam(format!(
            "angle must be in (0, 2π], got {angle:.6}"
        )));
    }
    let section = section(&s.profile)?;

    let region = RegionId::new(1);
    let mut mesh = IndexedMesh::new();
    let nm = s.segments;
    let angle = angle.min(TAU);
    let reach = section.iter().fold(0.0, |most: f64, p| most.max(p.x));
    let is_full = closes_on_itself(&mesh, angle, reach);
    let (section, angle) = if is_full {
        (split_at_axis(&section), TAU)
    } else {
        (section, angle)
    };
    let n = section.len();
    let is_on_axis = |i: usize| section[i].x == 0.0;

    // ── Vertices ──────────────────────────────────────────────────────────────
    //
    // Column j holds the section turned by φ = j / nm × angle:
    //   x = r_i · cos(φ),  y = y_i,  z = r_i · sin(φ)
    // and its normals (n_r · cos(φ), n_y, n_r · sin(φ)). All columns share the
    // corners on the axis.
    let normals = corner_normals(&section);
    let poles: Vec<Option<VertexId>> = (0..n)
        .map(|i| {
            is_on_axis(i).then(|| {
                let along = normals[i].y;
                // Between sides along the axis, a cut out of the revolution
                // shows the axis from the side that is missing.
                let normal = if along == 0.0 {
                    Vector3r::new(-(angle / 2.0).cos(), 0.0, -(angle / 2.0).sin())
                } else {
                    Vector3r::new(0.0, along.signum(), 0.0)
                };
                mesh.add_vertex_unique_deferred(Point3r::new(0.0, section[i].y, 0.0), normal)
            })
        })
        .collect();
    let columns = nm.checked_add(1).ok_or_else(|| {
        PrimitiveError::InvalidParam(format!("segments must be below {}, got {nm}", usize::MAX))
    })?;
    let mut rings = VertexRings::with_rows(columns, n)?;
    let distinct = if is_full { nm } else { columns };
    for j in 0..distinct {
        let (sp, cp) = (f64::from_count(j) / f64::from_count(nm) * angle).sin_cos();
        rings.fill_ring(j, |i| {
            poles[i].unwrap_or_else(|| {
                let (corner, normal) = (section[i], normals[i]);
                mesh.add_vertex_unique_deferred(
                    Point3r::new(corner.x * cp, corner.y, corner.x * sp),
                    Vector3r::new(normal.x * cp, normal.y, normal.x * sp),
                )
            })
        });
    }
    if is_full {
        rings.close();
    }

    // ── Walls ─────────────────────────────────────────────────────────────────
    //
    // The side from corner i to the next, seen from outside with φ to the right
    // and the side running up: v00 → v01 → v11 → v10. An end on the axis makes
    // two of the four one vertex, and leaves one triangle.
    for j in 0..nm {
        let (left, right) = (rings.ring(j), rings.ring(j + 1));
        for i in 0..n {
            let next = (i + 1) % n;
            let (v00, v01) = (left[i], left[next]);
            let (v10, v11) = (right[i], right[next]);
            if !is_on_axis(next) {
                mesh.add_face_with_region(v00, v01, v11, region);
            }
            if !is_on_axis(i) {
                mesh.add_face_with_region(v00, v11, v10, region);
            }
        }
    }

    // ── End caps (only for partial revolution) ────────────────────────────────
    //
    // At φ = 0 the section lies in the XY plane, where its counter-clockwise
    // triangles face +Z, the direction of the sweep. That is outward at the end
    // and inward at the start.
    if !is_full {
        let outline: Vec<Point3r> = section
            .iter()
            .map(|p| Point3r::new(p.x, p.y, 0.0))
            .collect();
        let mut triangulator = PolygonTriangulator::default();
        let cap = triangulator.triangulate(&outline);
        let (start, end) = (rings.ring(0), rings.ring(nm));
        for &[a, b, c] in cap {
            mesh.add_face_with_region(start[a], start[c], start[b], region);
        }
        for &[a, b, c] in cap {
            mesh.add_face_with_region(end[a], end[b], end[c], region);
        }
    }

    Ok(mesh)
}

#[cfg(test)]
mod tests;
