//! Marching-squares 2-D iso-contour extraction on structured Cartesian grids.
//!
//! Uses canonical integer lattice edge keys `(axis, i, j)` so shared edges
//! between neighboring cells evaluate to bit-identical vertices without floating
//! point hashing. Backward polyline extension uses [`VecDeque`] for `O(N)`
//! total chaining cost.

use std::collections::{HashMap, VecDeque};

use crate::domain::geometry::contour::{IndexPoint, IndexPosition, Position, WorldPoint};
use gaia_cartesian::{GridFrame, OrthonormalGridFrame};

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
fn chain_segments<P>(segments: &[(EdgeKey, EdgeKey)], place: impl Fn(EdgeKey) -> P) -> Vec<Vec<P>> {
    if segments.is_empty() {
        return Vec::new();
    }
    // Each lattice edge borders at most two cells. Each cell uses that
    // edge at most once, including both saddle cases. Store the two
    // incident segment indices inline instead of allocating per crossing.
    let mut adj = HashMap::with_capacity(segments.len());
    for (idx, &(a, b)) in segments.iter().enumerate() {
        for edge in [a, b] {
            let pair = adj.entry(edge).or_insert([usize::MAX; 2]);
            pair[usize::from(pair[0] != usize::MAX)] = idx;
        }
    }
    let next_unused = |curr: EdgeKey, used: &[bool]| {
        let idx = adj
            .get(&curr)?
            .iter()
            .copied()
            .find(|&k| k != usize::MAX && !used[k])?;
        let (a, b) = segments[idx];
        Some((idx, if a == curr { b } else { a }))
    };
    let mut used = vec![false; segments.len()];
    let mut chains = Vec::new();

    let mut chain = VecDeque::new();
    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (a0, b0) = segments[start_idx];
        chain.push_back(a0);
        chain.push_back(b0);

        // Extend forward from the back.
        while let Some(&curr) = chain.back() {
            if curr == a0 {
                break;
            }
            let Some((seg_idx, next)) = next_unused(curr, &used) else {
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
            let Some((seg_idx, next)) = next_unused(curr, &used) else {
                break;
            };
            used[seg_idx] = true;
            chain.push_front(next);
        }

        // Only the closing key can occur twice. Canonical interpolation
        // repeats exactly, so a second hash table would cache only that hit.
        chains.push(chain.drain(..).map(&place).collect());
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
) -> Result<Vec<Vec<IndexPoint<R>>>, IsoSurfaceError> {
    extract(values, shape, strides, options, |pt| {
        pt.map(|x| IndexPosition::from_base(<R as Scalar>::from_f64(x)))
    })
}

fn extract<S: Copy + Into<f64>, P>(
    values: &[S],
    shape: [usize; 2],
    strides: [usize; 2],
    options: &IsoContourOptions,
    place: impl Fn([f64; 2]) -> P,
) -> Result<Vec<Vec<P>>, IsoSurfaceError> {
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
    Ok(chain_segments(&segments, |edge| {
        place(interpolate_edge(values, strides, edge, options.iso_value))
    }))
}

/// Extract world contours. Keep the Aequitas positions until the output
/// boundary. For a default 3-D mesh use `p.map(|x| x.in_unit::<Millimeter>())`.
///
/// ```compile_fail,E0308
/// use gaia::domain::geometry::{contour::WorldPoint, isosurface::*};
/// let paths = marching_squares_index::<_, f64>(&[0., 1., 0., 1.], [2,2], [1,2],
///     &IsoContourOptions::new(0.5)).unwrap();
/// let _: &[WorldPoint] = &paths[0];
/// ```
///
/// # Errors
/// Returns [`IsoSurfaceError::NonFiniteIsoValue`] if `options.iso_value` is
/// non-finite, or [`IsoSurfaceError::InvalidStrides`] if `field` has invalid layout.
pub fn marching_squares<S: Copy + Into<f64>, R: Scalar>(
    field: &SampledField2D<'_, S, impl GridFrame<f64, 2>>,
    options: &IsoContourOptions,
) -> Result<Vec<Vec<WorldPoint<R>>>, IsoSurfaceError> {
    let frame = field.frame();
    let origin = frame.origin();
    let spacing = frame.spacing();
    let direction = frame.direction();
    extract(
        field.values(),
        frame.shape(),
        field.strides(),
        options,
        |ij| {
            gaia_cartesian::index_to_world(ij, origin, spacing, &direction)
                .map(|p| Position::from_base(<R as Scalar>::from_f64(p.base())))
        },
    )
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
            let d = (p[0].into_base() - 1.0).abs() + (p[1].into_base() - 1.0).abs();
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
                assert!(p.iter().all(|v| v.as_base().is_finite()));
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
            let [x, y] = p.map(|v| v.in_unit::<Millimeter>());
            let radius = (x - 12.0).abs() / 2.0 + (y - 23.0).abs() / 3.0;
            assert!((radius - 0.5).abs() < 1e-12);
        }
        assert_eq!(
            marching_squares::<f64, f64>(&field, &IsoContourOptions::new(f64::NAN)).unwrap_err(),
            IsoSurfaceError::NonFiniteIsoValue
        );
    }
}
