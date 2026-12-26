//! Shells of a triangle mesh, and which way their faces wind.
//!
//! A *shell* is a maximal set of faces joined across edges that belong to
//! exactly two faces. Two solids that touch along an edge share an edge of
//! four faces; it joins nothing, so they stay two shells.
//!
//! [`face_windings`] is the one place that decides which way is out. The
//! repair ([`IndexedMesh::orient_outward`](super::IndexedMesh::orient_outward))
//! flips what it calls [`FaceWinding::Inward`] and the report
//! ([`analyze_normals`](crate::application::quality::normals::analyze_normals))
//! counts it, so the two always agree.
//!
//! # Method
//!
//! 1. **Within a shell**, neighbours are compared across their shared edge:
//!    they agree when they run along it in opposite directions. This fixes
//!    every face relative to the first one and needs no coordinates, so a face
//!    of no area takes part like any other. Shells with a boundary that close
//!    each other at edges of more than two faces are made one; see [`sheets`].
//! 2. **Which of the two sides is out** follows from the volume of that shell
//!    alone. By the divergence theorem `6V = Σ (a − r)·((b − a) × (c − a))` is
//!    positive exactly if the faces of a closed embedded shell point out of the
//!    region it bounds. No property of a single face can replace this: a face
//!    at the vertex of greatest `x` may point to `−x` and still be outward.
//! 3. **Nesting** decides where the material is. A shell inside an odd number
//!    of others is the wall of a cavity, and its outward direction is into the
//!    cavity; at even depth it is a body again. The volumes then add up to that
//!    of the solid. Solids that merely touch are told from nested ones by how
//!    far apart they get on either side; see [`enclosure`].
//!
//! The sum in step 2 is taken in `f64` about the mean corner of the shell, with
//! a bound on its error. A shell within it has no inside at this precision, and
//! keeps the winding of the majority of its faces. A shell with a boundary has
//! no volume; the same sum then tells whether it faces away from its mean
//! corner, which is out for a solid with a small hole or crack. For these the
//! bound also covers the rounding of the stored coordinates, so that a flat
//! sheet keeps its winding.
//!
//! Steps 1 and 2 are linear in the number of faces. Step 3 finds the pairs of
//! shells with nested bounding boxes through a bounding volume hierarchy, and
//! compares each shell with those around it from small to large, until one holds
//! it. In the worst case, when the boxes of all shells are nested and the shells
//! are not, these are all pairs.

mod enclosure;
mod outline;
mod rays;
mod sheets;

use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::{Point3r, Scalar, Vector3r};
use crate::domain::geometry::aabb::Aabb;
use crate::domain::topology::PackedRows;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use eunomia::{FloatElement, NumericElement};

/// The winding of a face relative to the solid its shell bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaceWinding {
    /// The normal points out of the solid.
    Outward,
    /// The normal points into the solid.
    Inward,
    /// The face names a vertex twice, so it has no winding.
    Collapsed,
}

/// Marks an edge slot that leads to no neighbour, and a face in no shell.
const NONE: u32 = u32::MAX;

/// Tells for every face whether it points out of the solid.
pub(crate) fn face_windings<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
) -> Vec<FaceWinding> {
    let (shells, shapes) = measured_shells(vertices, faces);
    let walls = if shapes.len() > 1 {
        enclosure::cavity_walls(vertices, faces, &shells, &shapes).0
    } else {
        vec![false; shapes.len()]
    };

    let mut windings = vec![FaceWinding::Collapsed; faces.len()];
    for ((shell, shape), wall) in shells.faces.iter().zip(&shapes).zip(walls) {
        for &face in shell {
            let points_out_of_shell = shells.agrees[face as usize] == shape.agreeing_point_out;
            windings[face as usize] = if points_out_of_shell == wall {
                FaceWinding::Inward
            } else {
                FaceWinding::Outward
            };
        }
    }
    windings
}

/// The shells of a mesh and what each is like on its own.
fn measured_shells<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
) -> (Shells, Vec<Shape>) {
    let edges = EdgeTable::build(vertices.len(), faces);
    let shells = Shells::collect(faces, &edges);
    let shells = sheets::join(vertices, faces, &edges, shells);
    let shapes = shells
        .faces
        .iter()
        .zip(&shells.closed)
        .map(|(shell, &closed)| Shape::measure(vertices, faces, shell, &shells.agrees, closed))
        .collect();
    (shells, shapes)
}

/// The faces of every edge, grouped by the smaller vertex of the edge.
///
/// One counting sort and short sorts per vertex, so building it is linear in
/// the number of faces for bounded vertex degree, without hashing.
struct EdgeTable {
    /// `entries[offsets[v]..offsets[v + 1]]` belong to edges `(v, w)`, `v < w`.
    offsets: Vec<usize>,
    /// `(w, face)`, sorted within each vertex.
    entries: Vec<(VertexId, u32)>,
}

impl EdgeTable {
    fn build(vertex_count: usize, faces: &[FaceData]) -> Self {
        let edges = || {
            (0_u32..)
                .zip(faces)
                .filter(|(_, face)| !is_collapsed(face))
                .flat_map(|(index, face)| {
                    face.edges_canonical()
                        .into_iter()
                        .map(move |(low, high)| (low.as_usize(), high, index))
                })
        };
        let mut counts = vec![0_usize; vertex_count];
        for (low, _, _) in edges() {
            counts[low] += 1;
        }
        let (mut rows, mut cursors) = PackedRows::from_counts(counts);
        for (low, high, face) in edges() {
            rows.write(&mut cursors, low, (high, face));
        }
        let (offsets, mut entries) = rows.into_parts();
        for row in offsets.windows(2) {
            entries[row[0]..row[1]].sort_unstable();
        }
        Self { offsets, entries }
    }

    /// The faces of each edge in turn, as `(low, [(high, face), ...])`.
    fn fans(&self) -> impl Iterator<Item = (VertexId, &[(VertexId, u32)])> {
        self.offsets.windows(2).enumerate().flat_map(|(low, row)| {
            self.entries[row[0]..row[1]]
                .chunk_by(|first, second| first.0 == second.0)
                .map(move |fan| (VertexId::from_usize(low), fan))
        })
    }
}

/// Faces grouped into shells, with the windings of each shell made comparable.
struct Shells {
    /// Faces of each shell.
    faces: PackedRows<u32>,
    /// Whether a face has one of the two consistent windings of its shell, the
    /// same one for all its faces.
    agrees: Vec<bool>,
    /// Whether each shell is closed: every edge carries an even number of its
    /// faces, which is what makes crossing its surface a change of side.
    closed: Vec<bool>,
}

impl Shells {
    fn collect(faces: &[FaceData], edges: &EdgeTable) -> Self {
        let mut neighbours = vec![[NONE; 3]; faces.len()];
        for (low, fan) in edges.fans() {
            if let [(high, first), (_, second)] = *fan {
                for (from, to) in [(first, second), (second, first)] {
                    let slot = edge_slot(&faces[from as usize], low, high);
                    neighbours[from as usize][slot] = to;
                }
            }
        }

        let mut shell_of = vec![NONE; faces.len()];
        let mut agrees = vec![true; faces.len()];
        // The faces of a shell in the order of discovery double as its queue.
        let mut members: Vec<u32> = Vec::with_capacity(faces.len());
        let mut offsets = vec![0_usize];
        for (seed, face) in (0_u32..).zip(faces) {
            if shell_of[seed as usize] != NONE || is_collapsed(face) {
                continue;
            }
            let shell = u32::try_from(offsets.len() - 1)
                .expect("invariant: a shell has a face, and face indices fit in u32");
            let mut head = members.len();
            shell_of[seed as usize] = shell;
            members.push(seed);
            while let Some(&current) = members.get(head) {
                head += 1;
                let corners = faces[current as usize].vertices;
                for slot in 0..3 {
                    let next = neighbours[current as usize][slot];
                    if next == NONE || shell_of[next as usize] != NONE {
                        continue;
                    }
                    let edge = (corners[slot], corners[(slot + 1) % 3]);
                    let same_direction = faces[next as usize].edges_directed().contains(&edge);
                    agrees[next as usize] = agrees[current as usize] != same_direction;
                    shell_of[next as usize] = shell;
                    members.push(next);
                }
            }
            offsets.push(members.len());
        }
        let mut closed = vec![true; offsets.len() - 1];
        let mut around: Vec<u32> = Vec::new();
        for (_, fan) in edges.fans().filter(|(_, fan)| fan.len() != 2) {
            around.clear();
            around.extend(fan.iter().map(|&(_, face)| shell_of[face as usize]));
            around.sort_unstable();
            for same in around.chunk_by(|first, second| first == second) {
                closed[same[0] as usize] &= same.len().is_multiple_of(2);
            }
        }
        Self {
            faces: PackedRows::from_parts(offsets, members),
            agrees,
            closed,
        }
    }
}

/// Position and orientation of one shell.
struct Shape {
    bounds: Aabb<f64>,
    /// Diagonal of the box.
    size: f64,
    /// Edge of the cube of the same volume. This is a length so that it does not
    /// leave the range of `f64`.
    edge: f64,
    /// At most three times the volume over the area, the radius of a ball. The
    /// thickness of a plate and the radius of a rod are 2/3 of that.
    thickness: f64,
    /// Whether the agreeing faces point out of the region the shell bounds.
    agreeing_point_out: bool,
    /// Whether most of its faces do.
    points_out: bool,
}

impl Shape {
    fn measure<T: Scalar>(
        vertices: &VertexPool<T>,
        faces: &[FaceData],
        shell: &[u32],
        agrees: &[bool],
        closed: bool,
    ) -> Self {
        let corners = |face: u32| {
            faces[face as usize]
                .vertices
                .map(|vertex| position(vertices, vertex))
        };
        let mut bounds = Aabb::empty();
        let mut offset = Vector3r::zeros();
        let anchor = corners(shell[0])[0];
        for &face in shell {
            let [a, b, c] = corners(face);
            for corner in [&a, &b, &c] {
                bounds.expand(corner);
            }
            offset += (a - anchor) + (b - anchor) + (c - anchor);
        }
        let mean = anchor + offset / f64::from_count(3 * shell.len());
        let mut shape = Self {
            bounds,
            size: (bounds.max - bounds.min).norm(),
            edge: 0.0,
            thickness: 0.0,
            agreeing_point_out: true,
            points_out: true,
        };
        let unit = shape.unit();

        let mut six_volume = 0.0_f64;
        let mut magnitude = 0.0_f64;
        let mut agreeing = 0_usize;
        for &face in shell {
            let [a, b, c] = corners(face);
            let (arm, first, second) = ((a - mean) * unit, (b - a) * unit, (c - a) * unit);
            let mut term = 0.0;
            for axis in 0..3 {
                let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
                let (plus, minus) = (first[next] * second[last], first[last] * second[next]);
                term += arm[axis] * (plus - minus);
                magnitude += plus.abs() + minus.abs();
            }
            if agrees[face as usize] {
                agreeing += 1;
                six_volume += term;
            } else {
                six_volume -= term;
            }
        }

        // Error of the sum. In units of `magnitude`, a term takes 8 roundings
        // of `EPSILON / 2` times an arm, no longer than the box, and summing
        // `n` terms adds `n` of them.
        let mut error = f64::from_count(shell.len() + 8) * f64::EPSILON;
        if !closed {
            // The same bound holds for the distance of the mean from the plane
            // of a flat sheet. Rounding the stored coordinates moves both ends
            // of an arm by up to `EPSILON / 2` times the largest coordinate per
            // axis, together `sqrt(3) < 2` times that. A closed shell is taken
            // as it is stored.
            let stored = <T as NumericElement>::to_f64(T::EPSILON);
            error += 2.0 * stored * shape.farthest() * unit;
        }
        let mostly_agreeing = 2 * agreeing >= shell.len();
        let agreeing_point_out = if six_volume.abs() > magnitude * error {
            six_volume > 0.0
        } else {
            mostly_agreeing
        };
        shape.agreeing_point_out = agreeing_point_out;
        shape.points_out = agreeing_point_out == mostly_agreeing;
        shape.edge = (six_volume.abs() / 6.0).cbrt() * shape.size;
        if magnitude > 0.0 {
            // `magnitude` is at least twice the area.
            shape.thickness = six_volume.abs() / magnitude * shape.size;
        }
        shape
    }

    /// One over the size, for working in units of it, so that no product leaves
    /// the range of `f64`.
    fn unit(&self) -> f64 {
        let unit = self.size.recip();
        if unit.is_finite() && unit > 0.0 {
            unit
        } else {
            1.0
        }
    }

    /// The largest coordinate, which bounds the rounding of all of them.
    fn farthest(&self) -> f64 {
        [self.bounds.min, self.bounds.max]
            .iter()
            .flat_map(|corner| [corner.x.abs(), corner.y.abs(), corner.z.abs()])
            .fold(0.0, f64::max)
    }
}

/// A stored position, exact in `f64`.
#[inline]
fn position<T: Scalar>(vertices: &VertexPool<T>, vertex: VertexId) -> Point3r {
    let point = vertices.position(vertex);
    Point3r::new(point.x.to_f64(), point.y.to_f64(), point.z.to_f64())
}

#[inline]
fn is_collapsed(face: &FaceData) -> bool {
    let [a, b, c] = face.vertices;
    a == b || b == c || c == a
}

/// The `k` for which the edge from corner `k` to the next joins `u` and `v`.
#[inline]
fn edge_slot(face: &FaceData, u: VertexId, v: VertexId) -> usize {
    // The corner that is on neither end is opposite the edge that follows it.
    let opposite = face
        .vertices
        .iter()
        .position(|&corner| corner != u && corner != v)
        .expect("invariant: a face with three distinct corners has one off each of its edges");
    (opposite + 1) % 3
}

#[cfg(test)]
mod tests;
