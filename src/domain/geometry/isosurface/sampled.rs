//! Marching cubes over a borrowed, sampled scalar grid.

use aequitas::systems::si::units::Millimeter;
use gaia_cartesian::{GridFrame, OrthonormalGridFrame};
use leto::geometry::{Point3, Vector3};

use super::engine::{march_gated, Crossing, Lattice};
use super::{Interior, VertexNormals};
use crate::domain::core::scalar::Scalar;
use crate::domain::mesh::IndexedMesh;

/// Why a sampled field or an extraction request was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum IsoSurfaceError {
    /// The value slice does not hold exactly one value per grid node.
    #[error("field holds {actual} values but the frame has {expected} nodes")]
    LengthMismatch {
        /// Node count of the frame.
        expected: usize,
        /// Length of the value slice.
        actual: usize,
    },
    /// A stride is zero on an axis with more than one node, or the strided
    /// layout reaches past the end of the value slice.
    #[error("strides do not address every node inside the value slice")]
    InvalidStrides,
    /// The iso-value is NaN or infinite.
    #[error("iso-value must be finite")]
    NonFiniteIsoValue,
}

/// A scalar field sampled at the nodes of an oriented Cartesian grid.
///
/// The field borrows its values; nothing is copied. Index axis `c` has
/// `frame.shape()[c]` nodes, pitch `frame.spacing()[c]`, world direction
/// column `c` of `frame.direction()`, and memory stride `strides()[c]`, so
/// node `(i, j, k)` is `values[i·s₀ + j·s₁ + k·s₂]`.
///
/// The frame `F` is an [`OrthonormalGridFrame`] or, for directions that were
/// rounded on their way through a file or sheared by a gantry tilt, a
/// [`gaia_cartesian::AffineGridFrame`].
///
/// # Example
///
/// ```
/// use aequitas::systems::si::{quantities::Length, units::Millimeter};
/// use gaia::domain::geometry::isosurface::{
///     marching_cubes, IsoSurfaceOptions, OrthonormalGridFrame, SampledField,
/// };
/// use gaia_cartesian::{AxisSpacing, WorldPosition};
///
/// let mm = Length::<f64>::from_unit::<Millimeter>;
/// let frame = OrthonormalGridFrame::try_new(
///     [2, 2, 2],
///     [mm(0.0); 3].map(WorldPosition::from_length),
///     [mm(1.0); 3].map(AxisSpacing::from_length),
///     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
/// )
/// .unwrap();
/// // One bright corner: a single triangle cutting off node (0, 0, 0).
/// let values = [1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// let field = SampledField::x_fastest(&values, frame).unwrap();
/// let mesh = marching_cubes::<f32, f64>(&field, &IsoSurfaceOptions::new(0.5)).unwrap();
/// assert_eq!((mesh.vertex_count(), mesh.face_count()), (3, 1));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SampledField<'a, S, F = OrthonormalGridFrame<f64, 3>> {
    values: &'a [S],
    frame: F,
    strides: [usize; 3],
}

impl<'a, S: Copy, F: GridFrame<f64, 3>> SampledField<'a, S, F> {
    /// Values stored with index axis 0 varying fastest (`i + nx·(j + ny·k)`):
    /// VTK image data, ITK/ritk images with axes reversed into `(x, y, z)`
    /// order, Fortran-order arrays.
    ///
    /// # Errors
    ///
    /// [`IsoSurfaceError::LengthMismatch`] unless `values` holds exactly one
    /// value per node.
    pub fn x_fastest(values: &'a [S], frame: F) -> Result<Self, IsoSurfaceError> {
        let [nx, ny, _] = frame.shape();
        Self::exact(values, frame, [1, nx, nx * ny])
    }

    /// Values stored with index axis 0 varying slowest (`k + nz·(j + ny·i)`):
    /// C-order `[nx][ny][nz]` arrays such as `leto::Array3` and `NumPy`
    /// defaults.
    ///
    /// # Errors
    ///
    /// [`IsoSurfaceError::LengthMismatch`] unless `values` holds exactly one
    /// value per node.
    pub fn x_slowest(values: &'a [S], frame: F) -> Result<Self, IsoSurfaceError> {
        let [_, ny, nz] = frame.shape();
        Self::exact(values, frame, [ny * nz, nz, 1])
    }

    /// Values at arbitrary element strides, e.g. a view into a larger array
    /// or one component of an interleaved vector field.
    ///
    /// # Errors
    ///
    /// [`IsoSurfaceError::InvalidStrides`] when an axis with more than one
    /// node has stride zero or the last node lies past the end of `values`.
    pub fn with_strides(
        values: &'a [S],
        frame: F,
        strides: [usize; 3],
    ) -> Result<Self, IsoSurfaceError> {
        let shape = frame.shape();
        let mut last = 0_usize;
        for (&n, &stride) in shape.iter().zip(&strides) {
            if n > 1 && stride == 0 {
                return Err(IsoSurfaceError::InvalidStrides);
            }
            last = (n - 1)
                .checked_mul(stride)
                .and_then(|reach| last.checked_add(reach))
                .ok_or(IsoSurfaceError::InvalidStrides)?;
        }
        if last >= values.len() {
            return Err(IsoSurfaceError::InvalidStrides);
        }
        Ok(Self {
            values,
            frame,
            strides,
        })
    }

    fn exact(values: &'a [S], frame: F, strides: [usize; 3]) -> Result<Self, IsoSurfaceError> {
        if values.len() != frame.value_count() {
            return Err(IsoSurfaceError::LengthMismatch {
                expected: frame.value_count(),
                actual: values.len(),
            });
        }
        Ok(Self {
            values,
            frame,
            strides,
        })
    }

    /// The borrowed node values.
    #[must_use]
    pub const fn values(&self) -> &'a [S] {
        self.values
    }

    /// The grid geometry.
    #[must_use]
    pub const fn frame(&self) -> &F {
        &self.frame
    }

    /// Element stride of each index axis.
    #[must_use]
    pub const fn strides(&self) -> [usize; 3] {
        self.strides
    }

    /// The value at node `[i, j, k]`, or `None` outside the grid.
    #[must_use]
    pub fn value(&self, node: [usize; 3]) -> Option<S> {
        let shape = self.frame.shape();
        if node.iter().zip(shape).any(|(&i, n)| i >= n) {
            return None;
        }
        Some(self.lattice().at(node[0], node[1], node[2]))
    }

    fn lattice(&self) -> Lattice<'a, S> {
        // The constructors checked that every node lies inside `values`.
        Lattice::new_unchecked(self.values, self.frame.shape(), self.strides)
    }
}

/// Parameters of [`marching_cubes`], [`marching_cubes_gated`], and
/// [`marching_cubes_masked`].
///
/// The iso-value is an `f64` whatever the field's value type, because the
/// level of a surface is a real number even when the samples are not: an
/// integer label map is thresholded *between* two labels (`0.5` for the
/// boundary of label `1` against background `0`), which puts every crossing
/// at the midpoint of its edge. Thresholding at a label itself would put
/// every crossing on a node, where several crossed edges share one position
/// and their faces collapse to zero area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsoSurfaceOptions {
    /// Level at which the surface is extracted. Must be finite.
    pub iso_value: f64,
    /// Which side of `iso_value` is enclosed.
    pub interior: Interior,
    /// Which vertex normals are stored.
    pub normals: VertexNormals,
}

impl IsoSurfaceOptions {
    /// Extract at `iso_value` with [`Interior::Above`] and gradient normals.
    #[must_use]
    pub const fn new(iso_value: f64) -> Self {
        Self {
            iso_value,
            interior: Interior::Above,
            normals: VertexNormals::Gradient,
        }
    }

    /// Set the enclosed side.
    #[must_use]
    pub const fn with_interior(mut self, interior: Interior) -> Self {
        self.interior = interior;
        self
    }

    /// Set the vertex normals.
    #[must_use]
    pub const fn with_normals(mut self, normals: VertexNormals) -> Self {
        self.normals = normals;
        self
    }
}

/// Extract the iso-surface of a sampled field with marching cubes.
///
/// `S` is the field's value type — any `Copy` type that widens losslessly to
/// `f64` (`f32`, `f64`, `u8`, `u16`, `u32`, `i8`, `i16`, `i32`) — and `R` the
/// precision of the returned mesh. Both are monomorphised. Each sample is
/// widened once and classified against the `f64` iso-value, so the widening
/// is exact and an integer field can be thresholded between its levels;
/// interpolation and placement run in `f64` before rounding to `R`.
///
/// See the [module documentation](super) for the geometry, winding and
/// sharing guarantees. A grid with fewer than two nodes on an axis, or with
/// no crossing, yields an empty mesh.
///
/// # Errors
///
/// [`IsoSurfaceError::NonFiniteIsoValue`] when the iso-value is NaN or ±∞.
///
/// # Panics
///
/// Panics if the surface needs more vertices than [`IndexedMesh`]'s `u32`
/// vertex index space holds.
pub fn marching_cubes<S, R>(
    field: &SampledField<'_, S, impl GridFrame<f64, 3>>,
    options: &IsoSurfaceOptions,
) -> Result<IndexedMesh<R>, IsoSurfaceError>
where
    S: Copy + Into<f64>,
    R: Scalar,
{
    extract_impl(field, options, |_| true, |_| true)
}

/// Extract the iso-surface of a sampled field with marching cubes, visiting
/// only cells accepted by `cell_valid`.
///
/// Cells are indexed by their lower node `[i, j, k]` with
/// `0 <= i < nx - 1`, `0 <= j < ny - 1`, and `0 <= k < nz - 1`, spanning the
/// eight corners `[i + di, j + dj, k + dk]` for `di, dj, dk ∈ {0, 1}`.
/// When `cell_valid([i, j, k])` returns `false`, the cell is skipped before
/// its eight corner values are read: it creates no vertices solely for itself
/// and emits no triangles.
///
/// This is intended for partially observed grids such as TSDF volumes, where
/// callers gate out cells containing unmeasured (`weight <= 0`) or low-support
/// corners so unobserved boundaries do not emit spurious back-of-surface faces.
/// `cell_valid` is monomorphised, so [`marching_cubes`] (which passes
/// `|_| true`) pays zero overhead.
///
/// # Normals near masked boundaries
///
/// [`VertexNormals::Gradient`] computes central finite differences across
/// neighboring lattice nodes, including neighbors outside accepted cells. If
/// unmeasured nodes hold `NaN` or non-finite values, the gradient fallback
/// emits the outward edge direction instead of a `NaN` normal. However,
/// **arbitrary finite sentinel values** stored in unmeasured nodes (such as
/// TSDF truncation values `0.0` or `+1.0`) will corrupt boundary gradient
/// normals. Callers with a per-node validity mask should prefer
/// [`marching_cubes_masked`], which never reads invalid nodes for either
/// classification or gradient normals; otherwise pass
/// [`VertexNormals::Faces`] or [`VertexNormals::Zero`].
///
/// # Errors
///
/// [`IsoSurfaceError::NonFiniteIsoValue`] when the iso-value is NaN or ±∞.
///
/// # Panics
///
/// Panics if the surface needs more vertices than [`IndexedMesh`]'s `u32`
/// vertex index space holds.
pub fn marching_cubes_gated<S, R, C>(
    field: &SampledField<'_, S, impl GridFrame<f64, 3>>,
    options: &IsoSurfaceOptions,
    cell_valid: C,
) -> Result<IndexedMesh<R>, IsoSurfaceError>
where
    S: Copy + Into<f64>,
    R: Scalar,
    C: FnMut([usize; 3]) -> bool,
{
    extract_impl(field, options, cell_valid, |_| true)
}

/// Extract the iso-surface of a sampled field with marching cubes using a
/// per-node validity predicate.
///
/// Nodes are indexed by `[i, j, k]` with `0 <= i < nx`, `0 <= j < ny`, and
/// `0 <= k < nz`. A cell is visited only when all eight of its corner nodes
/// satisfy `node_valid`, and [`VertexNormals::Gradient`] uses one-sided finite
/// differences at masked boundaries so invalid nodes are **never** read for
/// either cell classification or normal estimation.
///
/// This eliminates boundary normal corruption caused by finite sentinel values
/// (e.g. truncated TSDF values `0.0` or `1.0`) or `NaN`/`±Inf` stored in
/// unmeasured voxels, while remaining zero-cost when monomorphised with
/// `|_| true`.
///
/// # Errors
///
/// [`IsoSurfaceError::NonFiniteIsoValue`] when the iso-value is NaN or ±∞.
///
/// # Panics
///
/// Panics if the surface needs more vertices than [`IndexedMesh`]'s `u32`
/// vertex index space holds.
pub fn marching_cubes_masked<S, R, V>(
    field: &SampledField<'_, S, impl GridFrame<f64, 3>>,
    options: &IsoSurfaceOptions,
    node_valid: V,
) -> Result<IndexedMesh<R>, IsoSurfaceError>
where
    S: Copy + Into<f64>,
    R: Scalar,
    V: Fn([usize; 3]) -> bool,
{
    extract_impl(
        field,
        options,
        |[i, j, k]| {
            node_valid([i, j, k])
                && node_valid([i + 1, j, k])
                && node_valid([i, j + 1, k])
                && node_valid([i + 1, j + 1, k])
                && node_valid([i, j, k + 1])
                && node_valid([i + 1, j, k + 1])
                && node_valid([i, j + 1, k + 1])
                && node_valid([i + 1, j + 1, k + 1])
        },
        &node_valid,
    )
}

fn extract_impl<S, R, C, V>(
    field: &SampledField<'_, S, impl GridFrame<f64, 3>>,
    options: &IsoSurfaceOptions,
    cell_valid: C,
    node_valid: V,
) -> Result<IndexedMesh<R>, IsoSurfaceError>
where
    S: Copy + Into<f64>,
    R: Scalar,
    C: FnMut([usize; 3]) -> bool,
    V: Fn([usize; 3]) -> bool,
{
    let iso = options.iso_value;
    if !iso.is_finite() {
        return Err(IsoSurfaceError::NonFiniteIsoValue);
    }
    let placement = Placement::new(field.frame());
    let lattice = field.lattice();
    let gradient_sign = match options.interior {
        Interior::Above => -1.0,
        Interior::Below => 1.0,
    };
    let with_gradient = options.normals == VertexNormals::Gradient;

    let mut mesh = IndexedMesh::<R>::new();
    march_gated(
        &lattice,
        iso,
        options.interior,
        placement.mirrored,
        &mut mesh,
        cell_valid,
        |crossing: &Crossing| {
            let world = placement.point(crossing.index_position());
            let normal = if with_gradient {
                placement.outward_normal(&lattice, crossing, gradient_sign, &node_valid)
            } else {
                [0.0; 3]
            };
            (
                Point3::new(
                    <R as Scalar>::from_f64(world[0]),
                    <R as Scalar>::from_f64(world[1]),
                    <R as Scalar>::from_f64(world[2]),
                ),
                Vector3::new(
                    <R as Scalar>::from_f64(normal[0]),
                    <R as Scalar>::from_f64(normal[1]),
                    <R as Scalar>::from_f64(normal[2]),
                ),
            )
        },
        |_, _| true,
    );
    if let VertexNormals::Faces(weighting) = options.normals {
        mesh.recompute_normals_weighted(weighting);
    }
    Ok(mesh)
}

/// The frame's index-to-world map in millimetres, prepared once.
struct Placement {
    origin: [f64; 3],
    /// `linear[r][c] = direction[r][c] · spacing[c]`.
    linear: [[f64; 3]; 3],
    direction: [[f64; 3]; 3],
    /// Transpose of the inverse direction, which carries gradients to the world.
    /// It equals `direction` when the axes are orthonormal.
    dual: [[f64; 3]; 3],
    spacing: [f64; 3],
    mirrored: bool,
}

impl Placement {
    fn new(frame: &impl GridFrame<f64, 3>) -> Self {
        let origin = frame.origin().map(|x| x.length().in_unit::<Millimeter>());
        let spacing = frame.spacing().map(|s| s.length().in_unit::<Millimeter>());
        let direction = frame.direction();
        let inverse = frame.inverse_direction();
        let dual = core::array::from_fn(|r| core::array::from_fn(|c| inverse[c][r]));
        let linear = direction.map(|row| {
            [
                row[0] * spacing[0],
                row[1] * spacing[1],
                row[2] * spacing[2],
            ]
        });
        let d = direction;
        let det = d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1])
            - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0])
            + d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
        Self {
            origin,
            linear,
            direction,
            dual,
            spacing,
            mirrored: det < 0.0,
        }
    }

    /// `origin + D · (spacing ⊙ index)`. Zero coefficients contribute exact
    /// zeros, so an identity direction reproduces `origin + spacing · index`
    /// bit for bit.
    #[inline]
    fn point(&self, index: [f64; 3]) -> [f64; 3] {
        let l = &self.linear;
        core::array::from_fn(|r| {
            self.origin[r] + (l[r][0] * index[0] + l[r][1] * index[1] + l[r][2] * index[2])
        })
    }

    /// The field gradient at the crossing, mapped to world space, normalised
    /// and multiplied by `sign`; the outward edge direction when the gradient
    /// vanishes.
    fn outward_normal<S>(
        &self,
        lattice: &Lattice<'_, S>,
        crossing: &Crossing,
        sign: f64,
        node_valid: &impl Fn([usize; 3]) -> bool,
    ) -> [f64; 3]
    where
        S: Copy + Into<f64>,
    {
        let mut upper = crossing.node;
        upper[crossing.axis] += 1;
        let g0 = index_gradient(lattice, crossing.node, node_valid);
        let g1 = index_gradient(lattice, upper, node_valid);
        let t = crossing.t;
        let local: [f64; 3] =
            core::array::from_fn(|c| (g0[c] + (g1[c] - g0[c]) * t) / self.spacing[c]);
        let d = &self.dual;
        let world: [f64; 3] =
            core::array::from_fn(|r| d[r][0] * local[0] + d[r][1] * local[1] + d[r][2] * local[2]);
        let norm = (world[0] * world[0] + world[1] * world[1] + world[2] * world[2]).sqrt();
        if norm > 0.0 && norm.is_finite() {
            return world.map(|g| sign * g / norm);
        }
        // Degenerate gradient: the edge itself runs from the interior to the
        // exterior endpoint, which is an outward direction.
        let edge = [0, 1, 2].map(|r| self.direction[r][crossing.axis]);
        let length = (edge[0] * edge[0] + edge[1] * edge[1] + edge[2] * edge[2]).sqrt();
        let along = if crossing.lower_inside { 1.0 } else { -1.0 };
        edge.map(|x| along * x / length)
    }
}

/// Finite-difference gradient at a node in index units: central when both
/// neighbors are in-bounds and valid, one-sided on a grid or mask boundary,
/// zero when neither neighbor is valid. Invalid nodes are never read.
fn index_gradient<S: Copy + Into<f64>>(
    lattice: &Lattice<'_, S>,
    node: [usize; 3],
    node_valid: &impl Fn([usize; 3]) -> bool,
) -> [f64; 3] {
    let dims = lattice.dims();
    let value = |n: [usize; 3]| -> f64 { lattice.at(n[0], n[1], n[2]).into() };
    core::array::from_fn(|axis| {
        let n = dims[axis];
        let i = node[axis];
        if n < 2 {
            return 0.0;
        }
        let has_lo = i > 0 && {
            let mut lo = node;
            lo[axis] = i - 1;
            node_valid(lo)
        };
        let has_hi = i + 1 < n && {
            let mut hi = node;
            hi[axis] = i + 1;
            node_valid(hi)
        };
        match (has_lo, has_hi) {
            (true, true) => {
                let mut lo = node;
                let mut hi = node;
                lo[axis] = i - 1;
                hi[axis] = i + 1;
                (value(hi) - value(lo)) * 0.5
            }
            (false, true) => {
                let mut hi = node;
                hi[axis] = i + 1;
                value(hi) - value(node)
            }
            (true, false) => {
                let mut lo = node;
                lo[axis] = i - 1;
                value(node) - value(lo)
            }
            (false, false) => 0.0,
        }
    })
}
