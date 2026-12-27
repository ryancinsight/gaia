//! One answer per plane where faces of two operands are about as far apart as the
//! rounding of their corners.
//!
//! Whether a rounded corner can lie on the plane of a face depends on both of them: a
//! small face says less about a corner far away than about a near one. Two planes a
//! little further apart than the rounding are therefore one plane for some pairs of
//! their faces and two for others, and an arrangement put together from both answers
//! is of no solid.
//!
//! Such planes are recognized by pairs that are only *nearly* coplanar. All faces that
//! are linked by coplanar or nearly coplanar pairs get one answer. If any pair of them
//! is coplanar, all are in one plane, and so is each corner of these faces for every
//! face in it. Otherwise the planes are apart, and the signs of the stored coordinates
//! hold between their faces and corners.
//!
//! Either answer moves faces by a small multiple of the rounding at most. It also
//! settles chains, in which each operand is coplanar with the next one but the first is
//! not with the last: they are in one plane.

use super::boolean_csg::BooleanCandidatePair;
use super::dsu::DisjointSet;
use crate::application::csg::input_rounding::InputRounding;
use crate::application::csg::intersect::{meet_placed, FaceContact, Placement};
use crate::domain::core::index::VertexId;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Two faces are nearly coplanar if corners rounded by this many times as much could
/// be. The bounds of two pairs of faces in the same planes differ by the extent of the
/// planes relative to the faces, and this is more than that of all but needles.
const NEARLY: f64 = 64.0;

/// The faces and corners on planes for which the pairs of faces disagree.
pub(super) struct SharedPlanes<'a> {
    meshes: &'a [Vec<FaceData>],
    pool: &'a VertexPool,
    rounding: InputRounding,
    /// Number of faces in the meshes before each.
    before: Vec<usize>,
    /// The plane of each face, if it is one of these.
    plane_of: Vec<Option<usize>>,
    /// Whether the faces of a plane are in it, or only near one another.
    is_shared: Vec<bool>,
    /// The corners of the faces of each plane, sorted.
    corners: Vec<(usize, VertexId)>,
}

impl<'a> SharedPlanes<'a> {
    /// Find these planes, given the pairs that are coplanar by themselves in the order
    /// of `pairs`. There are none if no other pair is nearly so.
    pub(super) fn in_doubt(
        pairs: &[BooleanCandidatePair],
        coplanar_pairs: &[(usize, usize, usize, usize)],
        meshes: &'a [Vec<FaceData>],
        pool: &'a VertexPool,
        rounding: InputRounding,
    ) -> Option<Self> {
        let wide = rounding.scaled(NEARLY);
        let mut coplanar = coplanar_pairs.iter().peekable();
        let nearly: Vec<&BooleanCandidatePair> = pairs
            .iter()
            .filter(|pair| {
                let key = (pair.mesh_a, pair.face_a, pair.mesh_b, pair.face_b);
                if coplanar.next_if_eq(&&key).is_some() {
                    return false;
                }
                let corners = |mesh: usize, face: usize| {
                    meshes[mesh][face].vertices.map(|v| pool.position(v))
                };
                wide.are_coplanar(
                    corners(pair.mesh_a, pair.face_a).each_ref(),
                    corners(pair.mesh_b, pair.face_b).each_ref(),
                )
            })
            .collect();
        if nearly.is_empty() {
            return None;
        }

        let mut count = 0;
        let before: Vec<usize> = meshes
            .iter()
            .map(|faces| {
                count += faces.len();
                count - faces.len()
            })
            .collect();
        let mut linked = DisjointSet::new(count);
        for pair in &nearly {
            linked.union(
                before[pair.mesh_a] + pair.face_a,
                before[pair.mesh_b] + pair.face_b,
            );
        }
        for &(mesh_a, face_a, mesh_b, face_b) in coplanar_pairs {
            linked.union(before[mesh_a] + face_a, before[mesh_b] + face_b);
        }

        // A plane in which all pairs agree needs nothing.
        let mut in_doubt = vec![false; count];
        for pair in &nearly {
            in_doubt[linked.find(before[pair.mesh_a] + pair.face_a)] = true;
        }
        let mut is_shared = vec![false; count];
        for &(mesh, face, ..) in coplanar_pairs {
            is_shared[linked.find(before[mesh] + face)] = true;
        }
        let plane_of: Vec<Option<usize>> = (0..count)
            .map(|face| Some(linked.find(face)).filter(|&plane| in_doubt[plane]))
            .collect();
        let mut corners: Vec<(usize, VertexId)> = plane_of
            .iter()
            .zip(meshes.iter().flatten())
            .filter_map(|(&plane, face)| Some((plane?, face)))
            .flat_map(|(plane, face)| face.vertices.map(|vertex| (plane, vertex)))
            .collect();
        corners.sort_unstable();
        corners.dedup();
        Some(Self {
            meshes,
            pool,
            rounding,
            before,
            plane_of,
            is_shared,
            corners,
        })
    }

    /// How two faces meet, given these planes.
    pub(super) fn meet(&self, pair: &BooleanCandidatePair) -> FaceContact {
        let faces = [(pair.mesh_a, pair.face_a), (pair.mesh_b, pair.face_b)];
        let plane_of = |(mesh, face): (usize, usize)| self.plane_of[self.before[mesh] + face];
        let [a, b] = faces.map(|(mesh, face)| &self.meshes[mesh][face]);
        let place = |face: &FaceData, plane: Option<usize>| {
            face.vertices.map(|vertex| match plane {
                Some(plane) if self.corners.binary_search(&(plane, vertex)).is_ok() => {
                    if self.is_shared[plane] {
                        Placement::OnPlane
                    } else {
                        Placement::AsStored
                    }
                }
                _ => Placement::Rounded,
            })
        };
        let (of_a, of_b) = (place(a, plane_of(faces[1])), place(b, plane_of(faces[0])));
        meet_placed(a, self.pool, b, self.pool, self.rounding, [of_a, of_b])
    }
}
