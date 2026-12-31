//! Booleans of solids whose surfaces stay clear of one another.
//!
//! ## Theorem — One Point Decides a Shell
//!
//! Let S be a connected piece of the surface of one operand (a *shell*: faces
//! joined across edges) that no face of a closed solid M cuts, overlaps or meets
//! along an edge. Then all of S is on one side of the surface of M, and any point
//! of S that is not on that surface tells which one.
//!
//! *Proof.* What S has in common with the surface of M is a finite set of points.
//! A connected surface stays connected without them, and the winding number of M
//! is constant on a connected set that misses the surface of M. ∎
//!
//! The premise is what the narrow phase of the arrangement finds out, so it comes
//! first. Bounding boxes cannot stand in for it: solids whose surfaces cross may
//! have one box in the other, and the centre of a box is a point of neither
//! surface.
//!
//! ## References
//!
//! - Jacobson et al. (2013), *Robust Inside-Outside Segmentation using
//!   Generalized Winding Numbers*, ACM SIGGRAPH.

use crate::application::csg::arrangement::boolean_csg::{BooleanCandidatePair, BooleanOp};
use crate::application::csg::arrangement::dsu::DisjointSet;
use crate::application::csg::arrangement::gwn::gwn;
use crate::domain::core::scalar::Point3r;
use crate::domain::geometry::aabb::Aabb;
use crate::domain::geometry::normal::triangle_centroid;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;

/// Whether `query`, a point off the surface, is inside a closed triangle mesh.
fn point_in_mesh(query: &Point3r, faces: &[FaceData], pool: &VertexPool) -> bool {
    gwn(query, faces, pool).abs() > 0.5
}

/// Number the shells of a mesh: the shell of every face, and how many there are.
fn shells(faces: &[FaceData]) -> (Vec<usize>, usize) {
    let mut sides = Vec::with_capacity(3 * faces.len());
    for (index, face) in faces.iter().enumerate() {
        let [a, b, c] = face.vertices;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            sides.push((from.min(to), from.max(to), index));
        }
    }
    sides.sort_unstable();
    let mut joined = DisjointSet::new(faces.len());
    for pair in sides.windows(2) {
        if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
            joined.union(pair[0].2, pair[1].2);
        }
    }

    let mut number = vec![usize::MAX; faces.len()];
    let mut count = 0;
    let shell_of = (0..faces.len())
        .map(|face| {
            let root = joined.find(face);
            if number[root] == usize::MAX {
                number[root] = count;
                count += 1;
            }
            number[root]
        })
        .collect();
    (shell_of, count)
}

/// The Boolean of `meshes` when no two of their faces cut one another, overlap in
/// a plane or meet along an edge: every shell is part of the result or none of it is.
///
/// `mesh_aabbs` contain the meshes, and `pairs` are the faces of different meshes
/// that come near one another.
pub(crate) fn boolean_of_separate_surfaces(
    op: BooleanOp,
    meshes: &[Vec<FaceData>],
    mesh_aabbs: &[Aabb],
    pairs: &[BooleanCandidatePair],
    pool: &VertexPool,
) -> Vec<FaceData> {
    // One flag per face of every mesh, contiguous; `start[m]` is mesh `m`'s first.
    let start: Vec<usize> = meshes
        .iter()
        .scan(0, |next, faces| {
            let first = *next;
            *next += faces.len();
            Some(first)
        })
        .collect();
    let mut near = vec![false; meshes.iter().map(Vec::len).sum()];
    for pair in pairs {
        near[start[pair.mesh_a] + pair.face_a] = true;
        near[start[pair.mesh_b] + pair.face_b] = true;
    }

    let mut result = Vec::with_capacity(near.len());
    for (index, faces) in meshes.iter().enumerate() {
        let others = || (0..meshes.len()).filter(move |&other| other != index);
        let (shell_of, count) =
            if others().any(|other| mesh_aabbs[index].intersects(&mesh_aabbs[other])) {
                shells(faces)
            } else {
                (vec![0; faces.len()], 1)
            };

        // The middle of the largest face, of those that no other surface is near
        // to if there are any: the others may be touched there.
        let mut samples = vec![(false, -1.0, Point3r::origin()); count];
        for (face, (&shell, &near)) in faces.iter().zip(
            shell_of
                .iter()
                .zip(&near[start[index]..start[index] + faces.len()]),
        ) {
            let [a, b, c] = face.vertices.map(|vertex| *pool.position(vertex));
            let size = (b - a).cross(c - a).norm_squared();
            let (clear, largest, _) = samples[shell];
            if (!near, size) > (clear, largest) {
                samples[shell] = (!near, size, triangle_centroid(&a, &b, &c));
            }
        }

        let removed = op == BooleanOp::Difference && index > 0;
        let kept: Vec<bool> = samples
            .iter()
            .map(|(_, _, sample)| {
                others().all(|other| {
                    let inside = mesh_aabbs[other].contains_point(sample)
                        && point_in_mesh(sample, &meshes[other], pool);
                    inside
                        == match op {
                            BooleanOp::Union => false,
                            BooleanOp::Intersection => true,
                            BooleanOp::Difference => removed && other == 0,
                        }
                })
            })
            .collect();

        for (face, &shell) in faces.iter().zip(&shell_of) {
            if kept[shell] {
                let [a, b, c] = face.vertices;
                result.push(if removed {
                    FaceData::new(a, c, b, face.region)
                } else {
                    *face
                });
            }
        }
    }
    result
}
