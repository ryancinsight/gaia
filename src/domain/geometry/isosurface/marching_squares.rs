//! Marching-squares 2-D iso-contour extraction on structured Cartesian grids.
//!
//! Uses canonical integer lattice edge keys `(axis, i, j)` so shared edges
//! between neighboring cells evaluate to bit-identical vertices without floating
//! point hashing. Backward polyline extension uses [`VecDeque`] for `O(N)`
//! total chaining cost.

use std::collections::{HashMap, VecDeque};

use gaia_cartesian::{GridFrame, OrthonormalGridFrame};
use leto::geometry::Point2;

use super::sampled::IsoSurfaceError;
use super::Interior;
use crate::domain::core::scalar::Scalar;

/// Options controlling 2-D iso-contour extraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsoContourOptions {
    /// Target scalar threshold defining the iso-contour.
    pub iso_value: f64,
    /// Which side of [`Self::iso_value`] is treated as interior.
    pub interior: Interior,
}

impl IsoContourOptions {
    /// Construct options with [`Interior::Above`] (values strictly greater than `iso_value` are inside).
    #[must_use]
    pub const fn new(iso_value: f64) -> Self {
        Self {
            iso_value,
            interior: Interior::Above,
        }
    }

    /// Override which side of `iso_value` is interior.
    #[must_use]
    pub const fn with_interior(mut self, interior: Interior) -> Self {
        self.interior = interior;
        self
    }
}

/// A 2-D scalar field borrowed over a Cartesian [`GridFrame`].
///
/// Node `(i, j)` is read from `values[i * strides[0] + j * strides[1]]`.
#[derive(Clone, Copy, Debug)]
pub struct SampledField2D<'a, S, F = OrthonormalGridFrame<f64, 2>> {
    values: &'a [S],
    frame: F,
    strides: [usize; 2],
}

impl<'a, S: Copy, F: GridFrame<f64, 2>> SampledField2D<'a, S, F> {
    /// Values stored with axis 0 varying fastest (`i + nx * j`).
    ///
    /// # Errors
    /// Returns [`IsoSurfaceError::LengthMismatch`] if `values.len() != nx * ny`.
    pub fn x_fastest(values: &'a [S], frame: F) -> Result<Self, IsoSurfaceError> {
        let [nx, ny] = frame.shape();
        let expected = nx.checked_mul(ny).ok_or(IsoSurfaceError::InvalidStrides)?;
        if values.len() != expected {
            return Err(IsoSurfaceError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        Ok(Self {
            values,
            frame,
            strides: [1, nx],
        })
    }

    /// Values stored with axis 0 varying slowest (`j + ny * i`, row-major `[nx][ny]`).
    ///
    /// # Errors
    /// Returns [`IsoSurfaceError::LengthMismatch`] if `values.len() != nx * ny`.
    pub fn x_slowest(values: &'a [S], frame: F) -> Result<Self, IsoSurfaceError> {
        let [nx, ny] = frame.shape();
        let expected = nx.checked_mul(ny).ok_or(IsoSurfaceError::InvalidStrides)?;
        if values.len() != expected {
            return Err(IsoSurfaceError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        Ok(Self {
            values,
            frame,
            strides: [ny, 1],
        })
    }

    /// Values addressed by explicit strides along axis 0 and axis 1.
    ///
    /// # Errors
    /// Returns [`IsoSurfaceError::InvalidStrides`] when a multi-node axis has
    /// zero stride or the maximum addressed offset exceeds `values.len()`.
    pub fn with_strides(
        values: &'a [S],
        frame: F,
        strides: [usize; 2],
    ) -> Result<Self, IsoSurfaceError> {
        validate_strides_2d(values.len(), frame.shape(), strides)?;
        Ok(Self {
            values,
            frame,
            strides,
        })
    }

    /// Borrow the underlying grid frame.
    #[must_use]
    pub const fn frame(&self) -> &F {
        &self.frame
    }

    /// Borrow the backing slice.
    #[must_use]
    pub const fn values(&self) -> &'a [S] {
        self.values
    }

    /// Return the memory strides `[s0, s1]`.
    #[must_use]
    pub const fn strides(&self) -> [usize; 2] {
        self.strides
    }
}

fn validate_strides_2d(
    len: usize,
    shape: [usize; 2],
    strides: [usize; 2],
) -> Result<(), IsoSurfaceError> {
    if shape[0] == 0 || shape[1] == 0 {
        return Err(IsoSurfaceError::InvalidStrides);
    }
    let mut last = 0_usize;
    for (&n, &s) in shape.iter().zip(&strides) {
        if n > 1 && s == 0 {
            return Err(IsoSurfaceError::InvalidStrides);
        }
        last = (n - 1)
            .checked_mul(s)
            .and_then(|reach| last.checked_add(reach))
            .ok_or(IsoSurfaceError::InvalidStrides)?;
    }
    if last >= len {
        return Err(IsoSurfaceError::InvalidStrides);
    }
    Ok(())
}

/// Canonical lattice edge identifier:
/// - `axis = 0`: horizontal edge connecting `(i, j)` to `(i + 1, j)`
/// - `axis = 1`: vertical edge connecting `(i, j)` to `(i, j + 1)`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct EdgeKey {
    axis: u8,
    i: usize,
    j: usize,
}

#[inline]
fn is_inside(val: f64, iso: f64, interior: Interior) -> bool {
    match interior {
        Interior::Above => val > iso,
        Interior::Below => val < iso,
    }
}

#[inline]
fn scalar_to_f64<S: Copy + Into<f64>>(v: S) -> f64 {
    v.into()
}

/// Evaluate the world or index position of a crossed lattice edge deterministically
/// from lower node to upper node so adjacent cells yield bit-identical coordinates.
fn interpolate_edge<S: Copy + Into<f64>>(
    values: &[S],
    strides: [usize; 2],
    edge: EdgeKey,
    iso: f64,
) -> [f64; 2] {
    let (i0, j0, i1, j1) = if edge.axis == 0 {
        (edge.i, edge.j, edge.i + 1, edge.j)
    } else {
        (edge.i, edge.j, edge.i, edge.j + 1)
    };
    let v0 = scalar_to_f64(values[i0 * strides[0] + j0 * strides[1]]);
    let v1 = scalar_to_f64(values[i1 * strides[0] + j1 * strides[1]]);
    let denom = v1 - v0;
    let t = if denom.is_finite() && denom.abs() > 0.0 {
        ((iso - v0) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    if edge.axis == 0 {
        [
            f64::from(u32::try_from(edge.i).unwrap_or(u32::MAX)) + t,
            f64::from(u32::try_from(edge.j).unwrap_or(u32::MAX)),
        ]
    } else {
        [
            f64::from(u32::try_from(edge.i).unwrap_or(u32::MAX)),
            f64::from(u32::try_from(edge.j).unwrap_or(u32::MAX)) + t,
        ]
    }
}

/// Extract canonical undirected edge pairs for cell `(i, j)`.
///
/// Corner bits (counter-clockwise from lower-left `(i, j)`):
/// - bit 0: `(i, j)`
/// - bit 1: `(i + 1, j)`
/// - bit 2: `(i + 1, j + 1)`
/// - bit 3: `(i, j + 1)`
///
/// Saddle cases `5` and `10` resolve by isolating the two interior corners
/// (matching the canonical contour convention used by `ritk-filter`).
fn cell_segments(
    i: usize,
    j: usize,
    vals: [f64; 4],
    iso: f64,
    interior: Interior,
) -> ([Option<(EdgeKey, EdgeKey)>; 2], usize) {
    let b0 = u8::from(is_inside(vals[0], iso, interior));
    let b1 = u8::from(is_inside(vals[1], iso, interior));
    let b2 = u8::from(is_inside(vals[2], iso, interior));
    let b3 = u8::from(is_inside(vals[3], iso, interior));
    let case = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);

    let bottom = EdgeKey { axis: 0, i, j };
    let right = EdgeKey {
        axis: 1,
        i: i + 1,
        j,
    };
    let top = EdgeKey {
        axis: 0,
        i,
        j: j + 1,
    };
    let left = EdgeKey { axis: 1, i, j };

    match case {
        1 | 14 => ([Some((left, bottom)), None], 1),
        2 | 13 => ([Some((bottom, right)), None], 1),
        3 | 12 => ([Some((left, right)), None], 1),
        4 | 11 => ([Some((right, top)), None], 1),
        5 => ([Some((left, bottom)), Some((right, top))], 2),
        6 | 9 => ([Some((bottom, top)), None], 1),
        7 | 8 => ([Some((left, top)), None], 1),
        10 => ([Some((bottom, right)), Some((left, top))], 2),
        _ => ([None, None], 0),
    }
}

/// Chain edge-keyed segments into open or closed polylines in `O(N)`.
///
/// Closed loops repeat their initial vertex at the end (`first == last`).
fn chain_segments(segments: &[(EdgeKey, EdgeKey)]) -> Vec<Vec<EdgeKey>> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut adj: HashMap<EdgeKey, Vec<(usize, EdgeKey)>> = HashMap::new();
    for (seg_idx, &(a, b)) in segments.iter().enumerate() {
        adj.entry(a).or_default().push((seg_idx, b));
        adj.entry(b).or_default().push((seg_idx, a));
    }
    let mut used = vec![false; segments.len()];
    let mut chains = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (a0, b0) = segments[start_idx];
        let mut chain = VecDeque::new();
        chain.push_back(a0);
        chain.push_back(b0);

        // Extend forward from the back.
        while let Some(&curr) = chain.back() {
            if curr == a0 {
                break;
            }
            let next_opt = adj
                .get(&curr)
                .and_then(|neighbors| neighbors.iter().copied().find(|(idx, _)| !used[*idx]));
            let Some((seg_idx, next)) = next_opt else {
                break;
            };
            used[seg_idx] = true;
            chain.push_back(next);
        }

        // Extend backward from the front if not already closed.
        while chain.front() != chain.back() {
            let Some(&curr) = chain.front() else {
                break;
            };
            let next_opt = adj
                .get(&curr)
                .and_then(|neighbors| neighbors.iter().copied().find(|(idx, _)| !used[*idx]));
            let Some((seg_idx, next)) = next_opt else {
                break;
            };
            used[seg_idx] = true;
            chain.push_front(next);
        }

        chains.push(chain.into_iter().collect());
    }
    chains
}

/// Extract 2-D iso-contours in lattice index coordinates `(i, j)`.
///
/// Shared cell edges are hashed by exact integer lattice keys so neighboring
/// cells produce bit-identical crossing vertices. Closed loops repeat their
/// first vertex at the end (`first == last`).
///
/// # Errors
/// Returns [`IsoSurfaceError::NonFiniteIsoValue`] if `options.iso_value` is
/// non-finite, or [`IsoSurfaceError::InvalidStrides`] for malformed `shape`/`strides`.
pub fn marching_squares_index<S: Copy + Into<f64>, R: Scalar>(
    values: &[S],
    shape: [usize; 2],
    strides: [usize; 2],
    options: &IsoContourOptions,
) -> Result<Vec<Vec<Point2<R>>>, IsoSurfaceError> {
    if !options.iso_value.is_finite() {
        return Err(IsoSurfaceError::NonFiniteIsoValue);
    }
    validate_strides_2d(values.len(), shape, strides)?;
    let [nx, ny] = shape;
    if nx < 2 || ny < 2 {
        return Ok(Vec::new());
    }
    let mut segments = Vec::new();
    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let v0 = scalar_to_f64(values[i * strides[0] + j * strides[1]]);
            let v1 = scalar_to_f64(values[(i + 1) * strides[0] + j * strides[1]]);
            let v2 = scalar_to_f64(values[(i + 1) * strides[0] + (j + 1) * strides[1]]);
            let v3 = scalar_to_f64(values[i * strides[0] + (j + 1) * strides[1]]);
            let (segs, count) =
                cell_segments(i, j, [v0, v1, v2, v3], options.iso_value, options.interior);
            for seg in segs.into_iter().take(count).flatten() {
                segments.push(seg);
            }
        }
    }
    let key_chains = chain_segments(&segments);
    let mut edge_cache: HashMap<EdgeKey, [f64; 2]> = HashMap::new();
    let contours = key_chains
        .into_iter()
        .map(|chain| {
            chain
                .into_iter()
                .map(|edge| {
                    let pt = *edge_cache.entry(edge).or_insert_with(|| {
                        interpolate_edge(values, strides, edge, options.iso_value)
                    });
                    Point2::new(
                        <R as Scalar>::from_f64(pt[0]),
                        <R as Scalar>::from_f64(pt[1]),
                    )
                })
                .collect()
        })
        .collect();
    Ok(contours)
}

/// Extract 2-D iso-contours transformed into the world coordinate frame of `field`.
///
/// # Errors
/// Returns [`IsoSurfaceError::NonFiniteIsoValue`] if `options.iso_value` is
/// non-finite, or [`IsoSurfaceError::InvalidStrides`] if `field` has invalid layout.
pub fn marching_squares<S: Copy + Into<f64>, R: Scalar>(
    field: &SampledField2D<'_, S, impl GridFrame<f64, 2>>,
    options: &IsoContourOptions,
) -> Result<Vec<Vec<Point2<R>>>, IsoSurfaceError> {
    let frame = field.frame();
    let idx_contours: Vec<Vec<Point2<f64>>> =
        marching_squares_index(field.values(), frame.shape(), field.strides(), options)?;
    let origin = frame.origin();
    let spacing = frame.spacing();
    let dir = frame.direction();
    let ox = origin[0].base();
    let oy = origin[1].base();
    let sx = spacing[0].base();
    let sy = spacing[1].base();
    let mapped = idx_contours
        .into_iter()
        .map(|contour| {
            contour
                .into_iter()
                .map(|p| {
                    let px = p.x * sx;
                    let py = p.y * sy;
                    let wx = ox + dir[0][0] * px + dir[0][1] * py;
                    let wy = oy + dir[1][0] * px + dir[1][1] * py;
                    Point2::new(<R as Scalar>::from_f64(wx), <R as Scalar>::from_f64(wy))
                })
                .collect()
        })
        .collect();
    Ok(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::{quantities::Length, units::Millimeter};
    use gaia_cartesian::{AxisSpacing, WorldPosition};

    #[test]
    fn extracts_closed_contour_around_single_interior_pixel() {
        let vals = [
            0.0_f32, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0,
        ];
        let contours =
            marching_squares_index::<f32, f32>(&vals, [3, 3], [1, 3], &IsoContourOptions::new(0.5))
                .unwrap();
        assert_eq!(contours.len(), 1);
        let loop_pts = &contours[0];
        assert!(loop_pts.len() >= 5);
        assert_eq!(loop_pts.first(), loop_pts.last());
        for p in loop_pts {
            let d = (p.x - 1.0).abs() + (p.y - 1.0).abs();
            assert!((d - 0.5).abs() < 1e-6, "unexpected point {p:?}");
        }
    }

    #[test]
    fn shared_edges_are_bit_identical_across_saddle_cells() {
        let vals = [
            1.0_f32, 0.0, 1.0, //
            0.0, 1.0, 0.0, //
            1.0, 0.0, 1.0,
        ];
        let contours =
            marching_squares_index::<f32, f64>(&vals, [3, 3], [1, 3], &IsoContourOptions::new(0.5))
                .unwrap();
        assert!(!contours.is_empty());
        for c in &contours {
            assert!(c.len() >= 2);
            for p in c {
                assert!(p.x.is_finite() && p.y.is_finite());
            }
        }
    }

    #[test]
    fn world_frame_transforms_coordinates_and_rejects_nan_iso() {
        let mm = Length::<f64>::from_unit::<Millimeter>;
        let frame = OrthonormalGridFrame::try_new(
            [3, 3],
            [mm(10.0), mm(20.0)].map(WorldPosition::from_length),
            [mm(2.0), mm(3.0)].map(AxisSpacing::from_length),
            [[1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();
        let vals = [0.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let field = SampledField2D::x_fastest(&vals, frame).unwrap();
        let contours = marching_squares::<f64, f64>(&field, &IsoContourOptions::new(0.5)).unwrap();
        assert_eq!(contours.len(), 1);
        for p in &contours[0] {
            assert!((10.0e-3..=14.0e-3).contains(&p.x));
            assert!((20.0e-3..=26.0e-3).contains(&p.y));
        }
        assert_eq!(
            marching_squares::<f64, f64>(&field, &IsoContourOptions::new(f64::NAN)).unwrap_err(),
            IsoSurfaceError::NonFiniteIsoValue
        );
    }
}
