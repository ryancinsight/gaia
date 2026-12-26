//! The closed surface around a cell: what it encloses, and which way each of
//! its triangles winds.
//!
//! Neighbouring cells share a face, so its stored winding points out of one of
//! them at most, and a cell sees its own faces wound any way. The surface
//! settles that by itself. Two triangles on an edge wind the same way iff they
//! run along it in opposite directions, which carries the winding of one to all
//! of a connected surface, and the sign of the volume tells outward from
//! inward. No assumption about the shape of the cell enters, in particular not
//! that its centre is inside.
//!
//! Cells up to [`CORNERS`] and [`TRIANGLES`] are done on the stack, larger ones
//! in [`Buffers`]. The two differ in how they find the triangles at an edge and
//! in nothing else.

use eunomia::{FloatElement, NumericElement};
use leto::geometry::{Point3, Vector3};

use crate::domain::core::index::VertexId;
use crate::domain::core::scalar::Scalar;
use crate::domain::mesh::IndexedMesh;
use crate::domain::topology::Cell;

/// Corners of a cell that is done on the stack.
const CORNERS: usize = 16;
/// Triangles of a cell that is done on the stack, one bit each. A surface
/// without handles has 28 on 16 corners.
const TRIANGLES: usize = 32;

/// The centroid of `cell`, as [`cell_centroid`](super::cell_centroid) defines
/// it.
///
/// Calls `outward` for each place in `cell.faces` with whether the winding of
/// that face points out of the cell. It is not called for tetrahedra, whose
/// centre tells the same for less, and for cells without a closed surface or a
/// volume, whose windings tell nothing.
pub(super) fn survey<T: Scalar>(
    cell: &Cell,
    mesh: &IndexedMesh<T>,
    buffers: &mut Buffers,
    mut outward: impl FnMut(usize, bool),
) -> Option<Point3<T>> {
    let position = |&vertex: &VertexId| *mesh.vertices.position(vertex);
    if let [a, b, c, d] = cell.vertex_ids[..] {
        let corners = [a, b, c, d].map(VertexId::from_usize);
        return mean(corners.iter().map(position));
    }
    if let Some((corners, listed, triangles)) = number_corners(cell, mesh) {
        let mut places = [Point3::origin(); CORNERS];
        for (place, corner) in places.iter_mut().zip(corners.known()) {
            *place = position(corner);
        }
        let mean = mean(places[..listed].iter().copied())?;
        let triangles = &triangles[..cell.faces.len()];
        let agrees = match corners.count {
            0..=4 => None,
            5..=8 => windings::<1>(triangles),
            _ => windings::<4>(triangles),
        };
        let Some(agrees) = agrees else {
            return Some(mean);
        };
        let farthest = farthest(places[..corners.count].iter().copied());
        let offsets = places.map(|place| place - mean);
        let sides = triangles.iter().enumerate().map(|(place, corners)| {
            let corners = corners.map(|corner| offsets[usize::from(corner) % CORNERS]);
            (corners, agrees >> place & 1 == 1)
        });
        let Some((centre, is_outward)) = enclosed(sides, farthest) else {
            return Some(mean);
        };
        for place in 0..triangles.len() {
            outward(place, (agrees >> place & 1 == 1) == is_outward);
        }
        return Some(mean + centre);
    }

    let is_complete = buffers.load(cell, mesh);
    let points = buffers.corners.iter().map(position);
    let (mean, farthest) = (mean(points.clone())?, farthest(points));
    if !is_complete || !buffers.make_consistent() {
        return Some(mean);
    }
    let triangles = buffers.triangles.iter().zip(&buffers.agrees);
    let triangles = triangles.map(|(triangle, &agrees)| {
        let corners = triangle.map(|corner| position(&corner) - mean);
        (corners, agrees == Some(true))
    });
    let Some((centre, is_outward)) = enclosed(triangles, farthest) else {
        return Some(mean);
    };
    for (place, &agrees) in buffers.agrees.iter().enumerate() {
        outward(place, (agrees == Some(true)) == is_outward);
    }
    Some(mean + centre)
}

fn mean<T: Scalar>(points: impl ExactSizeIterator<Item = Point3<T>>) -> Option<Point3<T>> {
    let count = <T as FloatElement>::from_count(points.len());
    let mut points = points;
    let first = points.next()?;
    let offsets = points.fold(Vector3::zeros(), |sum, point| sum + (point - first));
    Some(first + offsets / count)
}

/// The largest coordinate, to whose rounding a cell of these points is known.
fn farthest<T: Scalar>(points: impl Iterator<Item = Point3<T>>) -> T {
    let zero = <T as NumericElement>::ZERO;
    let [x, y, z] = points.fold([zero; 3], |[x, y, z], point| {
        [
            x.max_scalar(point.x.abs()),
            y.max_scalar(point.y.abs()),
            z.max_scalar(point.z.abs()),
        ]
    });
    x.max_scalar(y).max_scalar(z)
}

/// The centroid of what `triangles` enclose, and whether those marked `true`
/// wind outward. The others wind the other way.
///
/// `None` if the volume can be the rounding of a flat cell with coordinates up
/// to `farthest`: the quotient would put the centre anywhere.
fn enclosed<T: Scalar>(
    triangles: impl ExactSizeIterator<Item = ([Vector3<T>; 3], bool)> + Clone,
    farthest: T,
) -> Option<(Vector3<T>, bool)> {
    let rounding = <T as FloatElement>::from_count(triangles.len() + 8) * T::EPSILON * farthest;
    let (zero, one) = (<T as NumericElement>::ZERO, <T as NumericElement>::ONE);
    let mut moment = Vector3::<T>::zeros();
    let (mut volume, mut bound) = (zero, zero);
    for ([a, b, c], agrees) in triangles.clone() {
        let normal = (b - a).cross(c - a);
        let tetrahedron = a.dot(normal) * if agrees { one } else { -one };
        // Four times the centroid of the tetrahedron.
        moment += (a + b + c) * tetrahedron;
        volume += tetrahedron;
        bound += normal.x.abs() + normal.y.abs() + normal.z.abs();
    }
    // The sum of the components is at least the length, so it settles all but
    // the thinnest cells without a square root.
    let is_solid = volume.abs() > rounding * bound || {
        let area = triangles.fold(zero, |sum, ([a, b, c], _)| {
            sum + (b - a).cross(c - a).norm()
        });
        volume.abs() > rounding * area
    };
    is_solid.then(|| (moment / (volume * T::from_int(4)), volume > zero))
}

/// The distinct corners of a cell, numbered in the order they are met.
struct Corners {
    vertices: [VertexId; CORNERS],
    count: usize,
    /// A hash table with linear probing of the numbers, each plus one.
    slots: [u8; 64],
}

impl Corners {
    fn new() -> Self {
        Self {
            vertices: [VertexId::default(); CORNERS],
            count: 0,
            slots: [0; 64],
        }
    }

    fn known(&self) -> &[VertexId] {
        &self.vertices[..self.count]
    }

    /// The number of `vertex`, a new one if need be. `None` if there are too
    /// many.
    fn number(&mut self, vertex: VertexId) -> Option<u8> {
        // Multiplicative hashing by the golden ratio, down to 6 bits.
        let mut slot = (vertex.raw().wrapping_mul(0x9E37_79B9) >> 26) as usize;
        loop {
            slot %= self.slots.len();
            let Some(number) = self.slots[slot].checked_sub(1) else {
                break;
            };
            if self.vertices[usize::from(number) % CORNERS] == vertex {
                return Some(number);
            }
            slot += 1;
        }
        *self.vertices.get_mut(self.count)? = vertex;
        self.count += 1;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "it counts the elements of an array of 16"
        )]
        let next = self.count as u8;
        self.slots[slot] = next;
        Some(next - 1)
    }
}

/// The corners of a cell, how many of them count for its mean, and its triangles
/// by the numbers of their corners. `None` if there are too many, or a face is
/// not in the mesh.
///
/// The corners that the cell lists come first, and are those that count. If it
/// lists none all do.
fn number_corners<T: Scalar>(
    cell: &Cell,
    mesh: &IndexedMesh<T>,
) -> Option<(Corners, usize, [[u8; 3]; TRIANGLES])> {
    if cell.faces.len() > TRIANGLES {
        return None;
    }
    let mut corners = Corners::new();
    for &vertex in &cell.vertex_ids {
        corners.number(VertexId::from_usize(vertex))?;
    }
    let listed = corners.count;
    let faces = mesh.faces.as_slice();
    let mut triangles = [[0; 3]; TRIANGLES];
    for (triangle, &face) in triangles.iter_mut().zip(&cell.faces) {
        let [a, b, c] = faces.get(face)?.vertices;
        *triangle = [corners.number(a)?, corners.number(b)?, corners.number(c)?];
    }
    let listed = if listed == 0 { corners.count } else { listed };
    Some((corners, listed, triangles))
}

/// The triangles that wind like the first one, one bit each. `None` unless they
/// form one closed orientable surface with two of them at every edge.
///
/// A set of directed edges is a square of bits, `WORDS` of 64: one for up to 8
/// corners, four for up to 16. The surface grows from the first triangle. One
/// that runs along an edge of it the opposite way winds alike, and one that runs
/// along it the same way is turned over. If it then has three different edges
/// per triangle, and each of them in both directions, every edge has exactly
/// two triangles, and these agree.
fn windings<const WORDS: usize>(triangles: &[[u8; 3]]) -> Option<u32> {
    let side = if WORDS == 1 { 8 } else { CORNERS };
    let edges = |corners: [u8; 3]| {
        let [a, b, c] = corners.map(usize::from);
        let mut set = [0_u64; WORDS];
        for edge in [side * a + b, side * b + c, side * c + a] {
            set[edge / 64 % WORDS] |= 1 << (edge % 64);
        }
        set
    };
    let meet = |one: &[u64; WORDS], other: &[u64; WORDS]| {
        one.iter().zip(other).fold(0, |all, (a, b)| all | a & b) != 0
    };
    let join = |set: &mut [u64; WORDS], more: &[u64; WORDS]| {
        for (word, more) in set.iter_mut().zip(more) {
            *word |= more;
        }
    };

    // One triangle can only close up by running along an edge twice.
    let &[first, _, ..] = triangles else {
        return None;
    };
    let turned = |[a, b, c]: [u8; 3]| [a, c, b];
    // The edges of the surface so far, and the same ones reversed.
    let (mut along, mut back) = (edges(first), edges(turned(first)));
    let mut agrees = 1_u32;
    let mut missing = u32::MAX >> (TRIANGLES - triangles.len()) & !1;
    while missing != 0 {
        let before = missing;
        let mut left = missing;
        while left != 0 {
            let place = left.trailing_zeros() as usize;
            left &= left - 1;
            let triangle = triangles[place];
            let (forward, reverse) = (edges(triangle), edges(turned(triangle)));
            if meet(&reverse, &along) {
                join(&mut along, &forward);
                join(&mut back, &reverse);
                agrees |= 1 << place;
            } else if meet(&forward, &along) {
                join(&mut along, &reverse);
                join(&mut back, &forward);
            } else {
                continue;
            }
            missing &= !(1 << place);
        }
        if missing == before {
            return None;
        }
    }
    let count: u32 = along.iter().map(|word| word.count_ones()).sum();
    (along == back && count as usize == 3 * triangles.len()).then_some(agrees)
}

/// The boundary triangles of a large cell; reused for the next one.
#[derive(Default)]
pub(super) struct Buffers {
    triangles: Vec<[VertexId; 3]>,
    corners: Vec<VertexId>,
    /// The ends of an edge in order, one side of a triangle on it, and whether
    /// that runs along the edge in this order.
    edges: Vec<(VertexId, VertexId, usize, bool)>,
    /// For each side the triangle beyond it, and whether that runs along it in
    /// the opposite direction. Triangle `t` has sides `3t` to `3t + 2`.
    beyond: Vec<(usize, bool)>,
    /// Whether the winding of a triangle agrees with that of the first one.
    agrees: Vec<Option<bool>>,
    reached: Vec<usize>,
}

impl Buffers {
    /// Returns whether all faces of the cell are in the mesh.
    fn load<T: Scalar>(&mut self, cell: &Cell, mesh: &IndexedMesh<T>) -> bool {
        let faces = mesh.faces.as_slice();
        self.triangles.clear();
        self.triangles.extend(
            cell.faces
                .iter()
                .filter_map(|&face| Some(faces.get(face)?.vertices)),
        );
        self.corners.clear();
        self.corners
            .extend(cell.vertex_ids.iter().copied().map(VertexId::from_usize));
        if self.corners.is_empty() {
            self.corners.extend(self.triangles.iter().flatten());
        }
        self.corners.sort_unstable();
        self.corners.dedup();
        self.triangles.len() == cell.faces.len()
    }

    /// [`windings`] for any number of triangles, in [`Self::agrees`].
    fn make_consistent(&mut self) -> bool {
        self.edges.clear();
        for (triangle, &[a, b, c]) in self.triangles.iter().enumerate() {
            for (side, (from, to)) in (3 * triangle..).zip([(a, b), (b, c), (c, a)]) {
                self.edges
                    .push((from.min(to), from.max(to), side, from < to));
            }
        }
        self.edges.sort_unstable();
        let mut fans = self
            .edges
            .chunk_by(|first, second| (first.0, first.1) == (second.0, second.1));
        let is_edge =
            |fan: &[(VertexId, VertexId, usize, bool)]| fan.len() == 2 && fan[0].0 != fan[0].1;
        if self.triangles.is_empty() || !fans.all(is_edge) {
            return false;
        }
        self.beyond.clear();
        self.beyond.resize(self.edges.len(), (0, false));
        for pair in self.edges.chunks_exact(2) {
            let (_, _, first, first_upward) = pair[0];
            let (_, _, second, second_upward) = pair[1];
            let is_opposite = first_upward != second_upward;
            self.beyond[first] = (second / 3, is_opposite);
            self.beyond[second] = (first / 3, is_opposite);
        }

        self.agrees.clear();
        self.agrees.resize(self.triangles.len(), None);
        self.agrees[0] = Some(true);
        self.reached.clear();
        self.reached.push(0);
        while let Some(triangle) = self.reached.pop() {
            for &(other, is_opposite) in &self.beyond[3 * triangle..][..3] {
                let expected = Some((self.agrees[triangle] == Some(true)) == is_opposite);
                if self.agrees[other].is_none() {
                    self.agrees[other] = expected;
                    self.reached.push(other);
                } else if self.agrees[other] != expected {
                    return false;
                }
            }
        }
        self.agrees.iter().all(Option::is_some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::topology::ElementType;
    use proptest::prelude::*;

    /// A mesh without geometry of one cell with these triangles.
    fn cell_of(triangles: &[[u32; 3]]) -> (IndexedMesh<f64>, Cell) {
        let mut mesh = IndexedMesh::<f64>::new();
        let faces = triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(VertexId::new);
                mesh.add_face(a, b, c).as_usize()
            })
            .collect();
        let cell = Cell {
            faces,
            element_type: ElementType::Hexahedron,
            vertex_ids: Vec::new(),
        };
        (mesh, cell)
    }

    /// The windings by both methods, which have to be the same.
    fn judge(triangles: &[[u32; 3]]) -> Option<Vec<bool>> {
        let (mesh, cell) = cell_of(triangles);
        let (corners, _, numbered) = number_corners(&cell, &mesh).expect("a small cell");
        let numbered = &numbered[..triangles.len()];
        let agrees = windings::<4>(numbered);
        if corners.count <= 8 {
            assert_eq!(windings::<1>(numbered), agrees, "{triangles:?}");
        }
        let small = agrees.map(|agrees| {
            (0..triangles.len())
                .map(|place| agrees >> place & 1 == 1)
                .collect::<Vec<_>>()
        });
        let mut buffers = Buffers::default();
        buffers.load(&cell, &mesh);
        let large = buffers
            .make_consistent()
            .then(|| buffers.agrees.iter().map(|&agrees| agrees == Some(true)));
        assert_eq!(small, large.map(Iterator::collect), "{triangles:?}");
        small
    }

    /// The double pyramid over a ring of `count` corners, outward.
    fn double_pyramid(count: u32) -> Vec<[u32; 3]> {
        (0..count)
            .flat_map(|i| {
                let next = (i + 1) % count;
                [[i, next, count], [next, i, count + 1]]
            })
            .collect()
    }

    /// The projective plane on six corners: every edge has two triangles, and
    /// there is no way to wind them all alike.
    #[test]
    fn a_one_sided_surface_has_no_windings() {
        let triangles = [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 5],
            [0, 5, 1],
            [1, 2, 4],
            [2, 3, 5],
            [3, 4, 1],
            [4, 5, 2],
            [5, 1, 3],
        ];
        assert_eq!(judge(&triangles), None);
    }

    #[test]
    fn a_surface_in_two_parts_has_no_windings() {
        let part = double_pyramid(4);
        let other = part
            .iter()
            .map(|triangle| triangle.map(|corner| corner + 6));
        let both: Vec<_> = part.iter().copied().chain(other).collect();
        assert_eq!(judge(&part), Some(vec![true; 8]));
        assert_eq!(judge(&both), None);
        assert_eq!(judge(&[]), None);
    }

    proptest! {
        /// Turning triangles over is found again, up to the turn of the first.
        #[test]
        fn windings_are_recovered(count in 3_u32..15, mask in any::<u32>()) {
            let mut triangles = double_pyramid(count);
            let turned = |place: usize| mask >> place & 1 == 1;
            for (place, triangle) in triangles.iter_mut().enumerate() {
                if turned(place) {
                    triangle.swap(1, 2);
                }
            }
            let expected = (0..triangles.len()).map(|place| turned(place) == turned(0));
            prop_assert_eq!(judge(&triangles), Some(expected.collect()));
        }

        /// Both methods judge any list of triangles alike.
        #[test]
        fn any_triangles_are_judged_alike(
            triangles in prop::collection::vec(prop::array::uniform3(0_u32..5), 0..9),
        ) {
            judge(&triangles);
        }
    }
}
