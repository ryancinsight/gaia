//! CFD volume-cell quality metrics.
//!
//! The two metrics that `OpenFOAM`'s `checkMesh` reports for every internal
//! face, by the definitions of its `primitiveMeshTools`:
//!
//! | Metric | Definition | Reported by `checkMesh` |
//! |--------|------------|-------------------------|
//! | Non-orthogonality | `∠(S, d)`, `cos θ = S·d / (\|S\| \|d\|)` | above 70°; an error from 90° |
//! | Skewness | `\|s\| / max(0.2 \|d\|, maxₚ \|ŝ·(p − f)\|)` | above 4 |
//!
//! Here **d** leads from the owner's centre `Cₒ` to the neighbour's, **S** is
//! the area vector of the face pointing out of the owner, `f` the face centre
//! and `p` its corners. The skewness vector `s = f − Pᵢ` leads to the face
//! centre from the point `Pᵢ = Cₒ + (S·(f − Cₒ) / S·d) d` where the line of
//! centres meets the plane of the face, and `ŝ = s / |s|`. The denominator is
//! the extent of the face in that direction, unless the cells are far apart
//! compared with it.
//!
//! Cell centres are volume centroids; see [`cell_centroid`].
//!
//! # The outside of a cell
//!
//! An [`IndexedMesh`] does not tie the winding of a face to one of its cells.
//! Which way **S** points is found from the closed surface around the owner: its
//! faces are wound alike, and the sign of the volume tells which way that is.
//! This does not depend on the shape of the cell. The centre of a concave one
//! can lie beyond its own faces, and would tell their outside wrongly. It
//! decides only for tetrahedra, which are convex, and for cells without a closed
//! surface, with two triangles at every edge, or without a volume.
//!
//! # Folded cells
//!
//! In a sound mesh the two cells lie on either side of the face. If the
//! neighbour is folded back to the owner's side and beyond the owner's centre,
//! `S·d < 0` and the angle exceeds 90°. If it does not reach that far the angle
//! is an ordinary one: orthogonality compares the centres with each other and
//! not with the face. [`CellQualityReport::folded_face_count`] counts all faces
//! with both cells on one side, by the outside of each. `checkMesh` finds them by
//! the volumes of the pyramids from the centres over the faces, which are also
//! negative at some faces of sound concave cells. The angle at such a face can
//! exceed 90° too.

use aequitas::systems::si::{quantities::Angle, units::Degree};
use eunomia::NumericElement;
use leto::geometry::{Point3, Vector3};

use crate::application::quality::metrics::QualityMetric;
use crate::domain::core::index::FaceId;
use crate::domain::core::scalar::Scalar;
use crate::domain::mesh::IndexedMesh;

mod surface;
use self::surface::{survey, Buffers};

/// Non-orthogonality above which `checkMesh` reports a face, 70°
/// (`primitiveMesh::nonOrthThreshold_`).
pub const SEVERE_NON_ORTHOGONALITY: Angle<f64> = Angle::from_base(70.0 * Degree::SCALE);

/// Skewness above which `checkMesh` reports a face
/// (`primitiveMesh::skewThreshold_`).
pub const HIGH_SKEWNESS: f64 = 4.0;

/// A cell as one of its faces sees it.
#[derive(Clone, Copy)]
struct Side<T: Scalar> {
    centre: Point3<T>,
    /// Whether the stored winding of the face points out of the cell, if its
    /// surface tells.
    outward: Option<bool>,
}

impl<T: Scalar> Side<T> {
    /// Where `area`, the area vector by the stored winding, points at a face
    /// with this centre: 1 out of the cell, −1 into it. Without a surface to
    /// tell it is taken to point away from the centre of the cell, and 0 if that
    /// is in the plane of the face.
    fn sign(&self, face_centre: Point3<T>, area: Vector3<T>) -> i8 {
        let zero = <T as NumericElement>::ZERO;
        let height = area.dot(face_centre - self.centre);
        match self.outward {
            Some(true) => 1,
            Some(false) => -1,
            None => i8::from(height > zero) - i8::from(height < zero),
        }
    }
}

/// An internal face between its two cells.
struct InternalFace<T: Scalar> {
    corners: [Point3<T>; 3],
    centre: Point3<T>,
    /// Twice the area, pointing out of the owner.
    area: Vector3<T>,
    owner: Point3<T>,
    /// From the owner's centre to the neighbour's.
    d: Vector3<T>,
    /// Whether both cells are on the same side of the face.
    is_folded: bool,
}

impl<T: Scalar> InternalFace<T> {
    /// The winding of a face is not tied to its owner in an [`IndexedMesh`], so
    /// the normal is turned to where the owner says its outside is.
    fn new(mesh: &IndexedMesh<T>, face: FaceId, owner: Side<T>, neighbour: Side<T>) -> Self {
        let corners = mesh
            .faces
            .get(face)
            .vertices
            .map(|vertex| *mesh.vertices.position(vertex));
        let [a, b, c] = corners;
        let centre = triangle_centre(&corners);
        let area = (b - a).cross(c - a);
        let [out, back] = [owner, neighbour].map(|side| side.sign(centre, area));
        Self {
            corners,
            centre,
            area: if out < 0 || (out == 0 && back > 0) {
                -area
            } else {
                area
            },
            owner: owner.centre,
            d: neighbour.centre - owner.centre,
            is_folded: out * back > 0,
        }
    }

    /// The angle between `S` and `d`. A face without area or two cells with
    /// one centre have no angle, and count as 90° as they do in `checkMesh`.
    fn non_orthogonality(&self) -> Angle<T> {
        let one = <T as NumericElement>::ONE;
        let lengths = self.d.norm() * self.area.norm();
        let cosine = if lengths > <T as NumericElement>::ZERO {
            self.d.dot(self.area) / lengths
        } else {
            <T as NumericElement>::ZERO
        };
        Angle::from_base(cosine.max_scalar(-one).min_scalar(one).acos())
    }

    fn skewness(&self) -> T {
        let zero = <T as NumericElement>::ZERO;
        let to_centre = self.centre - self.owner;
        let (reach, height) = (self.area.dot(self.d), self.area.dot(to_centre));
        let skew = if reach.abs() > zero {
            to_centre - self.d * (height / reach)
        } else if height.abs() > zero {
            // The line of centres is parallel to the face and never meets it.
            return <T as NumericElement>::INFINITY;
        } else {
            to_centre
        };
        let length = skew.norm();
        if length <= zero {
            return zero;
        }
        let extent = self
            .corners
            .iter()
            .map(|corner| (skew.dot(corner - self.centre) / length).abs())
            .fold(self.d.norm() * <T as Scalar>::from_f64(0.2), T::max_scalar);
        length / extent
    }
}

fn triangle_centre<T: Scalar>(corners: &[Point3<T>; 3]) -> Point3<T> {
    let [a, b, c] = corners;
    a + ((b - a) + (c - a)) / T::from_int(3)
}

// ── Per-face computations ─────────────────────────────────────────────────────

/// Non-orthogonality, from 0° to 180°: the angle between the owner's outward
/// face normal and the vector **d** from the owner's centre to the neighbour's.
///
/// `OpenFOAM`'s `faceOrthogonality` returns the cosine of this angle. A
/// neighbour folded back beyond the owner's centre gives more than 90°; see the
/// [module documentation](self) for one that is folded less far, and for how
/// the outside of the owner is found. A face without area gives 90°.
///
/// Returns `None` when either cell identifier is not present, or a cell has no
/// vertices.
#[must_use]
pub fn face_non_orthogonality_angle<T: Scalar>(
    face: FaceId,
    owner: usize,
    neighbour: usize,
    mesh: &IndexedMesh<T>,
) -> Option<Angle<T>> {
    let [owner, neighbour] = sides(face, owner, neighbour, mesh)?;
    Some(InternalFace::new(mesh, face, owner, neighbour).non_orthogonality())
}

/// [`face_non_orthogonality_angle`] as a number of degrees.
#[deprecated(
    since = "0.14.0",
    note = "use face_non_orthogonality_angle, which returns an Angle"
)]
#[must_use]
pub fn face_non_orthogonality<T: Scalar>(
    face: FaceId,
    owner: usize,
    neighbour: usize,
    mesh: &IndexedMesh<T>,
) -> Option<T> {
    let angle = face_non_orthogonality_angle(face, owner, neighbour, mesh)?;
    Some(angle.into_base() * <T as Scalar>::from_f64(180.0 / std::f64::consts::PI))
}

/// Skewness: the distance from the face centre to where the line of cell
/// centres meets the plane of the face, divided by the extent of the face in
/// that direction or a fifth of the distance between the centres, whichever is
/// larger.
///
/// This is `OpenFOAM`'s `faceSkewness`. It does not depend on which cell is the
/// owner, except by rounding. It is infinite if that line is parallel to the
/// face.
///
/// Returns `None` when either cell identifier is not present, or a cell has no
/// vertices.
#[must_use]
pub fn face_skewness<T: Scalar>(
    face: FaceId,
    owner: usize,
    neighbour: usize,
    mesh: &IndexedMesh<T>,
) -> Option<T> {
    let [owner, neighbour] = sides(face, owner, neighbour, mesh)?;
    Some(InternalFace::new(mesh, face, owner, neighbour).skewness())
}

fn sides<T: Scalar>(
    face: FaceId,
    owner: usize,
    neighbour: usize,
    mesh: &IndexedMesh<T>,
) -> Option<[Side<T>; 2]> {
    let side = |cell: usize| {
        let cell = mesh.cells().get(cell)?;
        let mut outward = None;
        let centre = survey(cell, mesh, &mut Buffers::default(), |place, is_outward| {
            if cell.faces[place] == face.as_usize() {
                outward = Some(is_outward);
            }
        })?;
        Some(Side { centre, outward })
    };
    Some([side(owner)?, side(neighbour)?])
}

// ── Report ────────────────────────────────────────────────────────────────────

/// Summary of volume-cell quality for an entire [`IndexedMesh`], as returned by
/// [`cell_quality_report`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CellQualityReport {
    /// Non-orthogonality statistics over all internal faces.
    pub non_orthogonality: QualityMetric<Angle<f64>>,
    /// Skewness statistics over all internal faces.
    pub skewness: QualityMetric,
    /// Number of internal faces with non-orthogonality above
    /// [`SEVERE_NON_ORTHOGONALITY`].
    pub high_non_orthogonality_count: usize,
    /// Number of internal faces with skewness above [`HIGH_SKEWNESS`].
    pub high_skewness_count: usize,
    /// Number of internal faces whose two cells are on the same side of the
    /// face, so that one is folded over the other. A mesh of closed cells that do
    /// not overlap has none, whatever their shape; see the
    /// [module documentation](self) for how the side is found.
    pub folded_face_count: usize,
    /// Total internal faces evaluated.
    pub internal_face_count: usize,
}

/// Compute cell quality metrics for all internal faces.
///
/// Of the cells that share a face, the first in the mesh is its owner.
///
/// Returns `None` when the mesh has no volumetric cells or no internal faces.
#[must_use]
pub fn cell_quality_report<T: Scalar>(mesh: &IndexedMesh<T>) -> Option<CellQualityReport> {
    // The first and the last cell at each face, with what each says about it.
    type Incidence = (usize, Option<bool>);
    let mut cells_of_face: Vec<Option<[Incidence; 2]>> = vec![None; mesh.face_count()];
    let mut buffers = Buffers::default();
    let mut centroids = Vec::with_capacity(mesh.cell_count());
    for (cell_id, cell) in mesh.cells().iter().enumerate() {
        for &face in &cell.faces {
            if let Some(cells) = cells_of_face.get_mut(face) {
                let last = (cell_id, None);
                *cells = Some([cells.map_or(last, |[first, _]| first), last]);
            }
        }
        centroids.push(survey(cell, mesh, &mut buffers, |place, is_outward| {
            for (id, outward) in cells_of_face[cell.faces[place]].iter_mut().flatten() {
                if *id == cell_id {
                    *outward = Some(is_outward);
                }
            }
        }));
    }

    let mut non_orth_vals: Vec<f64> = Vec::new();
    let mut skew_vals: Vec<f64> = Vec::new();
    let mut folded_face_count = 0;
    for (face, cells) in cells_of_face.into_iter().enumerate() {
        let Some([owner, neighbour]) = cells.filter(|[owner, neighbour]| owner.0 != neighbour.0)
        else {
            continue;
        };
        let side = |(cell, outward): Incidence| {
            let centre = centroids[cell]?;
            Some(Side { centre, outward })
        };
        let (Some(owner), Some(neighbour)) = (side(owner), side(neighbour)) else {
            continue;
        };
        let face = InternalFace::new(mesh, FaceId::from_usize(face), owner, neighbour);
        non_orth_vals.push(face.non_orthogonality().into_base().to_f64());
        skew_vals.push(face.skewness().to_f64());
        folded_face_count += usize::from(face.is_folded);
    }

    let above = |values: &[f64], limit: f64| values.iter().filter(|&&v| v > limit).count();
    Some(CellQualityReport {
        non_orthogonality: QualityMetric::from_values(&non_orth_vals)?.typed(Angle::from_base),
        skewness: QualityMetric::from_values(&skew_vals)?,
        high_non_orthogonality_count: above(&non_orth_vals, SEVERE_NON_ORTHOGONALITY.into_base()),
        high_skewness_count: above(&skew_vals, HIGH_SKEWNESS),
        folded_face_count,
        internal_face_count: non_orth_vals.len(),
    })
}

// ── Cell centroids ────────────────────────────────────────────────────────────

/// Volume centroid of a cell, the cell centre of finite-volume codes.
///
/// A tetrahedron has it at the mean of its corners. Any other cell is split
/// into tetrahedra between its faces and the mean `m` of its corners, whose
/// signed volumes weight their centroids:
///
/// `C = m + ¾ Σ Vₖ (fₖ − m) / Σ Vₖ`,
///
/// with `fₖ` the centre of face `k`. For faces that close up this is the exact
/// centroid, whatever the shape of the cell and the winding of its faces, and
/// it is the scheme of `OpenFOAM`'s `makeCellCentresAndVols` on triangles.
///
/// A cell whose faces do not close up has no centroid, and one that is flat to
/// within the rounding of its coordinates none that can be told from them. The
/// mean of the corners is returned as the best estimate, and also if a face is
/// not in the mesh.
///
/// Returns `None` if there is no such cell or it has no vertices.
///
/// # Example
///
/// ```
/// use gaia::application::quality::cell_quality::cell_centroid;
/// use gaia::domain::topology::{Cell, ElementType};
/// use gaia::MeshBuilder;
///
/// // A pyramid of height 1 has its centroid at 1/4, its mean corner at 1/5.
/// let mut builder = MeshBuilder::<f64>::new();
/// let base = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
///     .map(|[x, y]| builder.vertex_array([x, y, 0.0]));
/// let apex = builder.vertex_array([0.0, 0.0, 1.0]);
/// builder.triangle(base[0], base[1], base[2]);
/// builder.triangle(base[0], base[2], base[3]);
/// for side in 0..4 {
///     builder.triangle(base[side], base[(side + 1) % 4], apex);
/// }
/// let mut mesh = builder.build();
/// mesh.add_cell(Cell {
///     faces: (0..6).collect(),
///     element_type: ElementType::Pyramid,
///     vertex_ids: Vec::new(),
/// });
/// let centroid = cell_centroid(0, &mesh).expect("the cell exists");
/// assert!((centroid.z - 0.25).abs() < 1e-15);
/// ```
#[must_use]
pub fn cell_centroid<T: Scalar>(cell_id: usize, mesh: &IndexedMesh<T>) -> Option<Point3<T>> {
    survey(
        mesh.cells().get(cell_id)?,
        mesh,
        &mut Buffers::default(),
        |_, _| {},
    )
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
