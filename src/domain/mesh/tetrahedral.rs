//! Validated tetrahedral volume-mesh construction.
//!
//! Surface [`super::MeshBuilder`] accepts triangle soup. This builder owns the
//! additional volume invariant: every inserted cell has four distinct,
//! finite vertices, a positive volume by the exact orientation predicate, and
//! one shared face record for each undirected triangle. The resulting boundary faces retain
//! their outward orientation, so [`crate::domain::mesh::IndexedMesh::extract_boundary_mesh`]
//! can produce a watertight surface without reconstructing cell topology.

use leto::geometry::{Point3, Vector3};

use crate::domain::core::error::{MeshError, MeshResult};
use crate::domain::core::index::{FaceId, VertexId};
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::Scalar;
use crate::domain::geometry::predicates::{orient_3d_pts, Orientation};
use crate::domain::mesh::IndexedMesh;
use crate::domain::topology::Cell;
use crate::infrastructure::storage::face_store::FaceStore;

/// Scalar-independent face identity and insertion state.
///
/// Keeping the registry separate from `IndexedMesh<T>` prevents the hash-table
/// and face-construction path from being copied into every scalar
/// monomorphization. The only generic work remains coordinate access and
/// the promotion of the coordinates for the orientation predicate.
struct FaceRegistry {
    face_ids: hashbrown::HashMap<[VertexId; 3], FaceId>,
}

impl FaceRegistry {
    fn with_capacity(cell_capacity: usize) -> Self {
        Self {
            face_ids: hashbrown::HashMap::with_capacity(cell_capacity.saturating_mul(4)),
        }
    }

    fn insert_or_get(&mut self, faces: &mut FaceStore, vertices: [VertexId; 3]) -> FaceId {
        let key = canonical_face(vertices);
        if let Some(&face) = self.face_ids.get(&key) {
            return face;
        }

        let face = faces.add_triangle(vertices[0], vertices[1], vertices[2]);
        self.face_ids.insert(key, face);
        face
    }
}

#[inline]
fn canonical_face(mut vertices: [VertexId; 3]) -> [VertexId; 3] {
    if vertices[0] > vertices[1] {
        vertices.swap(0, 1);
    }
    if vertices[1] > vertices[2] {
        vertices.swap(1, 2);
    }
    if vertices[0] > vertices[1] {
        vertices.swap(0, 1);
    }
    vertices
}

fn validate_vertex_ids(
    cell_index: usize,
    vertices: [VertexId; 4],
    vertex_count: usize,
) -> MeshResult<()> {
    for &vertex in &vertices {
        if vertex.as_usize() >= vertex_count {
            return Err(invalid_cell(
                cell_index,
                format!("references vertex {vertex} outside the vertex store"),
            ));
        }
    }

    if vertices
        .iter()
        .enumerate()
        .any(|(index, vertex)| vertices[..index].contains(vertex))
    {
        return Err(invalid_cell(
            cell_index,
            "contains duplicate vertex identifiers",
        ));
    }

    Ok(())
}

/// Order four vertices so that they span a positive volume.
///
/// The sign is that of the stored coordinates, computed without rounding: a
/// product of rounded differences gets it wrong for flat tetrahedra and calls
/// some coplanar vertices a tetrahedron. `None` if the vertices are coplanar.
#[inline]
pub(crate) fn positively_oriented<T: Scalar>(
    mesh: &IndexedMesh<T>,
    vertices: [VertexId; 4],
) -> Option<[VertexId; 4]> {
    let [a, b, c, d] = vertices.map(|vertex| mesh.vertices.position(vertex));
    match orient_3d_pts(a, b, c, d) {
        Orientation::Positive => Some(vertices),
        Orientation::Negative => Some([vertices[0], vertices[2], vertices[1], vertices[3]]),
        Orientation::Degenerate => None,
    }
}

fn tetrahedral_cell(faces: [FaceId; 4], vertices: [VertexId; 4]) -> Cell {
    let mut cell = Cell::tetrahedron(
        faces[0].as_usize(),
        faces[1].as_usize(),
        faces[2].as_usize(),
        faces[3].as_usize(),
    );
    cell.vertex_ids = vertices.map(VertexId::as_usize).to_vec();
    cell
}

/// Builder for tetrahedral volume meshes backed by [`IndexedMesh`].
///
/// The builder deduplicates shared triangular faces by their undirected vertex
/// set while preserving the first cell's outward winding. Cell vertex order is
/// normalized to a positive volume, whose sign is computed exactly, before the
/// four boundary faces are inserted. Mixed cells are intentionally outside this contract:
/// Gaia's indexed face store is triangular, and current Atlas consumers use
/// tetrahedral volume cells plus triangular surface meshes.
pub struct TetrahedralMeshBuilder<T: Scalar = f64> {
    mesh: IndexedMesh<T>,
    face_registry: FaceRegistry,
}

impl<T: Scalar> TetrahedralMeshBuilder<T> {
    /// Start an empty tetrahedral builder.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0, 0)
    }

    /// Start a builder with capacity for `vertex_capacity` vertices and
    /// `cell_capacity` tetrahedral cells.
    #[must_use]
    pub fn with_capacity(vertex_capacity: usize, cell_capacity: usize) -> Self {
        Self {
            mesh: IndexedMesh::with_capacity(
                vertex_capacity,
                cell_capacity.saturating_mul(4),
                cell_capacity,
            ),
            face_registry: FaceRegistry::with_capacity(cell_capacity),
        }
    }

    /// Reserve lattice payloads only. Unique insertion leaves the weld
    /// index empty until an explicit coordinate lookup requests it.
    pub(crate) fn with_lattice_capacity(vertices: usize, cells: usize) -> Self {
        let mut builder = Self::with_capacity(0, cells);
        builder.mesh.vertices.reserve_deferred(vertices);
        builder
    }

    /// Build in `unit` instead of millimetres.
    ///
    /// The weld distance stays the length it was. So does what has been added
    /// before; coordinates added from here on are in `unit`.
    #[must_use]
    pub fn with_length_unit(mut self, unit: LengthUnit) -> Self {
        self.mesh.convert_to_length_unit(unit);
        self
    }

    /// Append a distinct node for a lattice or indexed input, even at a coincident position.
    ///
    /// # Invariants
    ///
    /// The returned identifier is the previous vertex count. Later calls to
    /// [`Self::vertex`] include these nodes in their weld search. Distinct
    /// identifiers do not relax the nonzero-volume test for tetrahedra.
    ///
    /// # Panics
    ///
    /// Panics if the next node index exceeds the range of [`VertexId`].
    ///
    /// # Theorem
    ///
    /// Each call preserves the order and multiplicity of the input nodes.
    ///
    /// **Proof sketch**: the pool appends exactly one record without looking
    /// up a spatial key. The next append therefore advances the ID by one.
    ///
    /// # Examples
    ///
    /// ```
    /// use gaia::TetrahedralMeshBuilder;
    /// use leto::geometry::Point3;
    /// let mut mesh = TetrahedralMeshBuilder::new();
    /// let p = Point3::new(0.0_f64, 0.0, 0.0);
    /// assert_ne!(mesh.vertex_unique(p), mesh.vertex_unique(p));
    /// ```
    #[inline]
    pub fn vertex_unique(&mut self, position: Point3<T>) -> VertexId {
        self.mesh
            .add_vertex_unique_deferred(position, Vector3::<T>::zeros())
    }

    /// Add a vertex by position and return its welded identifier.
    pub fn vertex(&mut self, position: Point3<T>) -> VertexId {
        self.mesh.add_vertex_pos(position)
    }

    /// Add a vertex from three scalar coordinates.
    pub fn vertex_xyz(&mut self, x: T, y: T, z: T) -> VertexId {
        self.vertex(Point3::new(x, y, z))
    }

    /// Add a vertex from a coordinate array.
    pub fn vertex_array(&mut self, position: [T; 3]) -> VertexId {
        let [x, y, z] = position;
        self.vertex_xyz(x, y, z)
    }

    /// Add a tetrahedron from four existing vertex identifiers.
    ///
    /// The returned index is the cell index in the built [`IndexedMesh`].
    /// Input order may be either orientation; the builder reverses one pair
    /// when needed so every cell has a positive volume. The sign is exact for
    /// the stored coordinates, however flat the cell.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCell`] when a vertex identifier is out of
    /// range, a coordinate is non-finite, vertices are duplicated, or the
    /// vertices are exactly coplanar. A cell that is merely thin is accepted;
    /// [`TetrahedralQualityCriteria`](crate::application::quality::TetrahedralQualityCriteria)
    /// is the place to reject slivers.
    pub fn tetrahedron(&mut self, vertices: [VertexId; 4]) -> MeshResult<usize> {
        let cell_index = self.mesh.cell_count();
        validate_vertex_ids(cell_index, vertices, self.mesh.vertex_count())?;

        let points = vertices.map(|vertex| *self.mesh.vertices.position(vertex));
        if points.iter().any(|point| {
            !<T as eunomia::NumericElement>::is_finite(point.x)
                || !<T as eunomia::NumericElement>::is_finite(point.y)
                || !<T as eunomia::NumericElement>::is_finite(point.z)
        }) {
            return Err(invalid_cell(
                cell_index,
                "contains a non-finite vertex coordinate",
            ));
        }

        let Some(oriented) = positively_oriented(&self.mesh, vertices) else {
            return Err(invalid_cell(cell_index, "has zero signed volume"));
        };

        let [a, b, c, d] = oriented;
        let faces = [
            self.face_registry
                .insert_or_get(&mut self.mesh.faces, [a, c, b]),
            self.face_registry
                .insert_or_get(&mut self.mesh.faces, [a, b, d]),
            self.face_registry
                .insert_or_get(&mut self.mesh.faces, [a, d, c]),
            self.face_registry
                .insert_or_get(&mut self.mesh.faces, [b, c, d]),
        ];
        self.mesh.add_cell(tetrahedral_cell(faces, oriented));
        Ok(cell_index)
    }

    /// Add a tetrahedron from four coordinate arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCell`] if any coordinate is non-finite or
    /// if the four points are exactly coplanar.
    pub fn tetrahedron_array(&mut self, positions: [[T; 3]; 4]) -> MeshResult<usize> {
        let vertices = positions.map(|position| self.vertex_array(position));
        self.tetrahedron(vertices)
    }

    /// Finish construction and return the indexed volume mesh.
    #[must_use]
    pub fn build(mut self) -> IndexedMesh<T> {
        self.mesh.rebuild_edges();
        self.mesh
    }
}

impl<T: Scalar> Default for TetrahedralMeshBuilder<T> {
    fn default() -> Self {
        Self::new()
    }
}

fn invalid_cell(cell: usize, reason: impl Into<String>) -> MeshError {
    MeshError::InvalidCell {
        cell,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::many_single_char_names,
        reason = "standard tetrahedron vertex naming in builder tests"
    )]

    use super::*;
    use crate::domain::core::scalar::Scalar;

    fn unit_tetrahedron<T: Scalar>() {
        let mut builder = TetrahedralMeshBuilder::<T>::new();
        let scalar = |value| <T as Scalar>::from_f64(value);
        let vertices = [
            builder.vertex_array([scalar(0.0), scalar(0.0), scalar(0.0)]),
            builder.vertex_array([scalar(1.0), scalar(0.0), scalar(0.0)]),
            builder.vertex_array([scalar(0.0), scalar(1.0), scalar(0.0)]),
            builder.vertex_array([scalar(0.0), scalar(0.0), scalar(1.0)]),
        ];
        let cell = builder.tetrahedron([vertices[0], vertices[2], vertices[1], vertices[3]]);
        assert_eq!(cell.unwrap(), 0);

        let mut mesh = builder.build();
        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.face_count(), 4);
        assert_eq!(mesh.cell_count(), 1);
        assert_eq!(mesh.boundary_faces().len(), 4);
        assert!(mesh.is_watertight());
        let volume = <T as eunomia::NumericElement>::to_f64(mesh.signed_volume());
        assert!((volume - (1.0 / 6.0)).abs() < 1e-6);
        assert_eq!(mesh.cells()[0].vertex_ids.len(), 4);
    }

    #[test]
    fn supports_f32_and_f64_volume_contracts() {
        unit_tetrahedron::<f32>();
        unit_tetrahedron::<f64>();
    }

    #[test]
    fn deduplicates_shared_faces_and_keeps_boundary_watertight() {
        let mut builder = TetrahedralMeshBuilder::<f64>::new();
        let a = builder.vertex_array([0.0, 0.0, 0.0]);
        let b = builder.vertex_array([1.0, 0.0, 0.0]);
        let c = builder.vertex_array([0.0, 1.0, 0.0]);
        let d = builder.vertex_array([0.0, 0.0, 1.0]);
        let e = builder.vertex_array([0.0, 0.0, -1.0]);
        builder.tetrahedron([a, b, c, d]).unwrap();
        builder.tetrahedron([a, c, b, e]).unwrap();

        let mesh = builder.build();
        assert_eq!(mesh.cell_count(), 2);
        assert_eq!(mesh.face_count(), 7, "one shared face must be stored once");
        assert_eq!(mesh.boundary_faces().len(), 6);
    }

    #[test]
    fn rejects_duplicate_and_degenerate_cells_without_partial_faces() {
        let mut builder = TetrahedralMeshBuilder::<f64>::new();
        let a = builder.vertex_array([0.0, 0.0, 0.0]);
        let b = builder.vertex_array([1.0, 0.0, 0.0]);
        let c = builder.vertex_array([0.0, 1.0, 0.0]);
        let d = builder.vertex_array([0.25, 0.25, 0.0]);

        let duplicate = builder.tetrahedron([a, b, c, a]).unwrap_err();
        assert!(duplicate.to_string().contains("duplicate"));
        assert_eq!(builder.mesh.face_count(), 0);

        let degenerate = builder.tetrahedron([a, b, c, d]).unwrap_err();
        assert!(degenerate.to_string().contains("zero signed volume"));
        assert_eq!(builder.mesh.cell_count(), 0);
        assert_eq!(builder.mesh.face_count(), 0);
    }

    /// Exactly coplanar corners whose rounded triple product is `6.9e-18`
    /// (rational arithmetic: 0). The builder used to accept the cell.
    #[test]
    fn rejects_coplanar_corners_that_round_to_a_volume() {
        let corners = [
            [
                0.237_635_619_464_784_06,
                0.301_086_861_174_149_4,
                0.977_797_316_448_635_3,
            ],
            [
                0.521_127_293_281_206,
                0.548_430_467_686_862_2,
                0.011_457_486_364_219_06,
            ],
            [
                0.415_210_343_803_882,
                0.579_965_213_797_065_6,
                0.020_052_890_304_599_336,
            ],
            [
                0.423_775_137_457_769_5,
                0.494_478_252_586_234_85,
                0.255_191_294_870_418_2,
            ],
        ];
        let [a, b, c, d] = corners.map(|[x, y, z]| Point3::new(x, y, z));
        assert!((b - a).cross(c - a).dot(d - a) > 0.0);

        let mut builder = TetrahedralMeshBuilder::<f64>::new();
        let error = builder.tetrahedron_array(corners).unwrap_err();
        assert!(error.to_string().contains("zero signed volume"));
        assert_eq!(builder.mesh.face_count(), 0);
    }

    /// `6V` is `+1.74e-17` in rational arithmetic and `−1.56e-17` rounded, so
    /// the builder used to turn the cell inside out. Both input orders must end
    /// with the positive one.
    #[test]
    fn orients_flat_cells_by_their_exact_volume() {
        let corners = [
            [
                0.788_009_549_780_357,
                0.106_630_609_697_258_9,
                0.434_555_190_600_437_1,
            ],
            [
                0.149_245_344_540_257_84,
                0.844_733_897_005_362_9,
                0.294_812_926_211_971_1,
            ],
            [
                0.453_154_913_499_976_16,
                0.999_299_948_069_468,
                0.852_252_670_893_742_9,
            ],
            [
                0.384_913_788_090_212_2,
                0.698_849_587_944_363_2,
                0.469_108_428_479_530_55,
            ],
        ];
        let [a, b, c, d] = corners.map(|[x, y, z]| Point3::new(x, y, z));
        assert!((b - a).cross(c - a).dot(d - a) < 0.0);

        for order in [[0, 1, 2, 3], [0, 2, 1, 3]] {
            let mut builder = TetrahedralMeshBuilder::<f64>::new();
            builder
                .tetrahedron_array(order.map(|corner| corners[corner]))
                .expect("the corners are not coplanar");
            // Swapping two corners of the second order gives the first.
            let kept = builder.build().cells()[0].vertex_ids == [0, 1, 2, 3];
            assert_eq!(kept, order == [0, 1, 2, 3]);
        }
    }

    /// In `f32`, corners just off a plane far from the origin of the rounded
    /// differences. The exact sign comes from integer arithmetic.
    #[test]
    fn orients_flat_f32_cells_by_their_exact_volume() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut wrong_by_rounding = 0;
        for _ in 0..4000 {
            // Integers below 2^20 as coordinates; the fourth corner is in the
            // plane of the others but for rounding down.
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                i64::try_from(state >> 44).expect("20 bits")
            };
            let [first, second, third] = [(); 3].map(|()| [next(), next(), next()]);
            let fourth = [0, 1, 2].map(|axis| (first[axis] + 2 * second[axis] + third[axis]) / 4);
            let corners = [first, second, third, fourth];
            let edge = |to: usize, axis: usize| i128::from(corners[to][axis] - corners[0][axis]);
            let exact: i128 = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
                .into_iter()
                .map(|(i, j, k)| (edge(1, i) * edge(2, j) - edge(1, j) * edge(2, i)) * edge(3, k))
                .sum();
            let stored =
                corners.map(|corner| corner.map(<f32 as eunomia::FloatElement>::from_integer));
            let [a, b, c, d] = stored.map(|[x, y, z]| Point3::new(x, y, z));
            let rounded = (b - a).cross(c - a).dot(d - a);
            wrong_by_rounding +=
                usize::from((exact > 0) != (rounded > 0.0) || (exact < 0) != (rounded < 0.0));

            let mut builder = TetrahedralMeshBuilder::<f32>::new();
            let inserted = builder.tetrahedron_array(stored);
            assert_eq!(inserted.is_ok(), exact != 0, "{corners:?}");
            if exact != 0 {
                let kept = builder.build().cells()[0].vertex_ids == [0, 1, 2, 3];
                assert_eq!(kept, exact > 0, "{corners:?}");
            }
        }
        assert!(wrong_by_rounding > 50, "{wrong_by_rounding}");
    }
}
