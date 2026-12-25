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
//! # Folded cells
//!
//! In a sound mesh the two cells lie on either side of the face. If the
//! neighbour is folded back to the owner's side and beyond the owner's centre,
//! `S·d < 0` and the angle exceeds 90°. If it does not reach that far the angle
//! is an ordinary one: orthogonality compares the centres with each other and
//! not with the face. `checkMesh` finds these cells by the volumes of the
//! pyramids over their faces, and [`CellQualityReport::folded_face_count`]
//! counts all faces with both cells on one side.

use eunomia::{FloatElement, NumericElement};
use leto::geometry::{Point3, Vector3};

use crate::application::quality::metrics::QualityMetric;
use crate::domain::core::index::{FaceId, VertexId};
use crate::domain::core::scalar::{Real, Scalar};
use crate::domain::mesh::IndexedMesh;
use crate::domain::topology::Cell;

/// Non-orthogonality above which `checkMesh` reports a face, in degrees
/// (`primitiveMesh::nonOrthThreshold_`).
pub const SEVERE_NON_ORTHOGONALITY_DEGREES: Real = 70.0;

/// Skewness above which `checkMesh` reports a face
/// (`primitiveMesh::skewThreshold_`).
pub const HIGH_SKEWNESS: Real = 4.0;

/// An internal face between the centres of its two cells.
struct InternalFace<T: Scalar> {
    corners: [Point3<T>; 3],
    centre: Point3<T>,
    /// Twice the area, pointing out of the owner.
    area: Vector3<T>,
    owner: Point3<T>,
    /// From the owner's centre to the neighbour's.
    d: Vector3<T>,
}

impl<T: Scalar> InternalFace<T> {
    /// The winding of a face is not tied to its owner in an [`IndexedMesh`], so
    /// the normal is turned away from the owner's centre.
    fn new(mesh: &IndexedMesh<T>, face: FaceId, owner: Point3<T>, neighbour: Point3<T>) -> Self {
        let corners = mesh
            .faces
            .get(face)
            .vertices
            .map(|vertex| *mesh.vertices.position(vertex));
        let [a, b, c] = corners;
        let centre = triangle_centre(&corners);
        let area = (b - a).cross(c - a);
        let outward = area.dot(centre - owner) >= <T as NumericElement>::ZERO;
        Self {
            corners,
            centre,
            area: if outward { area } else { -area },
            owner,
            d: neighbour - owner,
        }
    }

    /// The angle between `S` and `d`. A face without area or two cells with
    /// one centre have no angle, and count as 90° as they do in `checkMesh`.
    fn non_orthogonality(&self) -> T {
        let one = <T as NumericElement>::ONE;
        let lengths = self.d.norm() * self.area.norm();
        let cosine = if lengths > <T as NumericElement>::ZERO {
            self.d.dot(self.area) / lengths
        } else {
            <T as NumericElement>::ZERO
        };
        cosine.max_scalar(-one).min_scalar(one).acos()
            * <T as Scalar>::from_f64(180.0 / std::f64::consts::PI)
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

    /// Whether the neighbour's centre is on the owner's side of the face.
    fn is_folded(&self) -> bool {
        let to_neighbour = self.owner + self.d - self.centre;
        self.area.dot(to_neighbour) < <T as NumericElement>::ZERO
    }
}

fn triangle_centre<T: Scalar>(corners: &[Point3<T>; 3]) -> Point3<T> {
    let [a, b, c] = corners;
    a + ((b - a) + (c - a)) / T::from_int(3)
}

// ── Per-face computations ─────────────────────────────────────────────────────

/// Non-orthogonality in degrees, from 0 to 180: the angle between the owner's
/// outward face normal and the vector **d** from the owner's centre to the
/// neighbour's.
///
/// `OpenFOAM`'s `faceOrthogonality` returns the cosine of this angle. A
/// neighbour folded back beyond the owner's centre gives more than 90°; see the
/// [module documentation](self) for one that is folded less far. A face without
/// area gives 90°.
///
/// Returns `None` when either cell identifier is not present, or a cell has no
/// vertices.
#[must_use]
pub fn face_non_orthogonality<T: Scalar>(
    face: FaceId,
    owner: usize,
    neighbour: usize,
    mesh: &IndexedMesh<T>,
) -> Option<T> {
    let (owner, neighbour) = (cell_centroid(owner, mesh)?, cell_centroid(neighbour, mesh)?);
    Some(InternalFace::new(mesh, face, owner, neighbour).non_orthogonality())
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
    let (owner, neighbour) = (cell_centroid(owner, mesh)?, cell_centroid(neighbour, mesh)?);
    Some(InternalFace::new(mesh, face, owner, neighbour).skewness())
}

// ── Report ────────────────────────────────────────────────────────────────────

/// Summary of volume-cell quality for an entire [`IndexedMesh`].
#[derive(Clone, Debug)]
pub struct CellQualityReport {
    /// Non-orthogonality statistics (degrees) over all internal faces.
    pub non_orthogonality: QualityMetric,
    /// Skewness statistics over all internal faces.
    pub skewness: QualityMetric,
    /// Number of internal faces with non-orthogonality above
    /// [`SEVERE_NON_ORTHOGONALITY_DEGREES`].
    pub high_non_orthogonality_count: usize,
    /// Number of internal faces with skewness above [`HIGH_SKEWNESS`].
    pub high_skewness_count: usize,
    /// Number of internal faces whose two cells have their centres on the same
    /// side of the face, so that one is folded over the other. A sound mesh has
    /// none.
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
    // The first and the last cell at each face.
    let mut cells_of_face: Vec<Option<(usize, usize)>> = vec![None; mesh.face_count()];
    for (cell_id, cell) in mesh.cells().iter().enumerate() {
        for &face in &cell.faces {
            if let Some(sides) = cells_of_face.get_mut(face) {
                let (owner, _) = sides.unwrap_or((cell_id, cell_id));
                *sides = Some((owner, cell_id));
            }
        }
    }
    let mut scratch = Boundary::default();
    let centroids: Vec<Option<Point3<T>>> = mesh
        .cells()
        .iter()
        .map(|cell| scratch.centroid(cell, mesh))
        .collect();

    let mut non_orth_vals: Vec<Real> = Vec::new();
    let mut skew_vals: Vec<Real> = Vec::new();
    let mut folded_face_count = 0;
    for (face, sides) in cells_of_face.into_iter().enumerate() {
        let Some((owner, neighbour)) = sides.filter(|(owner, neighbour)| owner != neighbour) else {
            continue;
        };
        let (Some(owner), Some(neighbour)) = (centroids[owner], centroids[neighbour]) else {
            continue;
        };
        let face = InternalFace::new(mesh, FaceId::from_usize(face), owner, neighbour);
        non_orth_vals.push(face.non_orthogonality().to_f64());
        skew_vals.push(face.skewness().to_f64());
        folded_face_count += usize::from(face.is_folded());
    }

    let above = |values: &[Real], limit: Real| values.iter().filter(|&&v| v > limit).count();
    Some(CellQualityReport {
        non_orthogonality: QualityMetric::from_values(&non_orth_vals)?,
        skewness: QualityMetric::from_values(&skew_vals)?,
        high_non_orthogonality_count: above(&non_orth_vals, SEVERE_NON_ORTHOGONALITY_DEGREES),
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
/// mean of the corners is returned as the best estimate. Returns `None` if there is no such cell or it has no vertices.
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
    Boundary::default().centroid(mesh.cells().get(cell_id)?, mesh)
}

/// The boundary triangles of one cell; reused for the next one.
#[derive(Default)]
struct Boundary {
    triangles: Vec<[VertexId; 3]>,
    /// Whether the winding of a triangle agrees with that of the first one.
    agrees: Vec<Option<bool>>,
    corners: Vec<VertexId>,
    /// The ends of an edge in order, its triangle, and whether that one runs
    /// along it in this order.
    edges: Vec<(VertexId, VertexId, usize, bool)>,
}

impl Boundary {
    fn centroid<T: Scalar>(&mut self, cell: &Cell, mesh: &IndexedMesh<T>) -> Option<Point3<T>> {
        self.triangles.clear();
        self.triangles.extend(
            cell.faces
                .iter()
                .map(|&face| mesh.faces.get(FaceId::from_usize(face)).vertices),
        );
        self.corners.clear();
        if cell.vertex_ids.is_empty() {
            for &corner in self.triangles.iter().flatten() {
                if !self.corners.contains(&corner) {
                    self.corners.push(corner);
                }
            }
        } else {
            self.corners
                .extend(cell.vertex_ids.iter().copied().map(VertexId::from_usize));
        }

        let position = |vertex: VertexId| *mesh.vertices.position(vertex);
        let first = position(*self.corners.first()?);
        let offsets = self.corners.iter().fold(Vector3::zeros(), |sum, &corner| {
            sum + (position(corner) - first)
        });
        let mean = first + offsets / <T as FloatElement>::from_count(self.corners.len());
        if self.corners.len() == 4 || !self.make_consistent() {
            return Some(mean);
        }

        let zero = <T as NumericElement>::ZERO;
        let mut moment = Vector3::<T>::zeros();
        let (mut volume, mut area) = (zero, zero);
        for (triangle, &agrees) in self.triangles.iter().zip(&self.agrees) {
            let [a, b, c] = triangle.map(|vertex| position(vertex) - mean);
            let normal = (b - a).cross(c - a);
            let tetrahedron = if agrees == Some(true) {
                a.dot(normal)
            } else {
                -a.dot(normal)
            };
            // Four times the centroid of the tetrahedron, from the mean.
            moment += (a + b + c) * tetrahedron;
            volume += tetrahedron;
            area += normal.norm();
        }
        // A cell thinner than the rounding of its coordinates has no volume to
        // speak of, and the quotient would put the centre anywhere.
        let farthest = self
            .corners
            .iter()
            .map(|&corner| position(corner))
            .flat_map(|point| [point.x.abs(), point.y.abs(), point.z.abs()])
            .fold(zero, T::max_scalar);
        let steps = <T as FloatElement>::from_count(self.triangles.len() + 8);
        if volume.abs() <= steps * T::EPSILON * farthest * area {
            return Some(mean);
        }
        Some(mean + moment / (volume * T::from_int(4)))
    }

    /// Finds which triangles wind like the first one, seen from outside.
    ///
    /// Returns whether they form one closed surface, with exactly two of them
    /// at every edge.
    fn make_consistent(&mut self) -> bool {
        self.edges.clear();
        for (index, &[a, b, c]) in self.triangles.iter().enumerate() {
            for (from, to) in [(a, b), (b, c), (c, a)] {
                self.edges
                    .push((from.min(to), from.max(to), index, from < to));
            }
        }
        self.edges.sort_unstable();
        let mut fans = self
            .edges
            .chunk_by(|first, second| (first.0, first.1) == (second.0, second.1));
        if self.triangles.is_empty() || !fans.all(|fan| fan.len() == 2) {
            return false;
        }

        // Neighbours agree if they run along their edge in opposite directions.
        // Each pass reaches at least one ring of triangles further.
        self.agrees.clear();
        self.agrees.resize(self.triangles.len(), None);
        self.agrees[0] = Some(true);
        let mut reached = 1;
        loop {
            let before = reached;
            for pair in self.edges.chunks_exact(2) {
                let (_, _, first, first_forward) = pair[0];
                let (_, _, second, second_forward) = pair[1];
                let opposite = first_forward != second_forward;
                for (known, other) in [(first, second), (second, first)] {
                    if let (Some(agrees), None) = (self.agrees[known], self.agrees[other]) {
                        self.agrees[other] = Some(agrees == opposite);
                        reached += 1;
                    }
                }
            }
            if reached == before {
                return reached == self.triangles.len();
            }
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
