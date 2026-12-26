//! Sheets that only together close up.
//!
//! Where a solid touches itself along edges, four or more faces share them. No
//! winding passes such an edge, and if the edges go all the way round, they cut
//! the surface into sheets with a boundary. A sheet has no volume to tell its
//! sides by, but all of them together still bound the solid. Which side of a
//! sheet is outside then follows from a ray that starts on one of its faces: if
//! it crosses an even number of the other faces, it leaves into the outside.

use super::rays::{Probe, Surface};
use super::{EdgeTable, Shells};
use crate::domain::core::scalar::Scalar;
use crate::domain::geometry::normal::{triangle_area_normal, triangle_centroid};
use crate::domain::topology::PackedRows;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use eunomia::NumericElement;

/// Faces of a sheet that rays are sent from, the largest of as many parts.
const RAYS_PER_SHEET: usize = 4;

/// Makes one shell of the open shells that close each other, with windings that
/// agree if they point out of the region bounded by all of them.
pub(super) fn join<T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    edges: &EdgeTable,
    shells: Shells,
) -> Shells {
    let groups = closed_groups(edges, &shells);
    if groups
        .iter()
        .zip(0_u32..)
        .all(|(&group, shell)| group == shell)
    {
        return shells;
    }

    let mut order: Vec<(u32, u32)> = groups.into_iter().zip(0_u32..).collect();
    order.sort_unstable();
    let mut agrees = shells.agrees;
    let mut members: Vec<u32> = Vec::with_capacity(shells.faces.values().len());
    let mut offsets = vec![0_usize];
    let mut closed = Vec::with_capacity(order.len());
    for group in order.chunk_by(|first, second| first.0 == second.0) {
        let start = members.len();
        for &(_, shell) in group {
            members.extend(shells.faces.get(shell as usize));
        }
        if let &[(_, shell)] = group {
            closed.push(shells.closed[shell as usize]);
        } else {
            let sheets = group
                .iter()
                .map(|&(_, sheet)| shells.faces.get(sheet as usize));
            orient(vertices, faces, &members[start..], sheets, &mut agrees);
            closed.push(true);
        }
        offsets.push(members.len());
    }
    Shells {
        faces: PackedRows::from_parts(offsets, members),
        agrees,
        closed,
    }
}

/// The smallest shell of the group each one belongs to. Open shells that meet
/// at an edge form a group if they close up, which is to say that every edge has
/// an even number of their faces. All other shells are alone.
fn closed_groups(edges: &EdgeTable, shells: &Shells) -> Vec<u32> {
    fn root(parents: &mut [u32], mut shell: u32) -> u32 {
        while parents[shell as usize] != shell {
            let next = parents[parents[shell as usize] as usize];
            parents[shell as usize] = next;
            shell = next;
        }
        shell
    }

    let mut shell_of = vec![None; shells.agrees.len()];
    let mut parents: Vec<u32> = Vec::with_capacity(shells.closed.len());
    for ((shell, members), &closed) in (0_u32..).zip(&shells.faces).zip(&shells.closed) {
        parents.push(shell);
        if !closed {
            for &face in members {
                shell_of[face as usize] = Some(shell);
            }
        }
    }
    let open_shells = |fan: &[(_, u32)], around: &mut Vec<u32>| {
        around.clear();
        around.extend(fan.iter().filter_map(|&(_, face)| shell_of[face as usize]));
    };
    let mut around: Vec<u32> = Vec::new();
    for (_, fan) in edges.fans().filter(|(_, fan)| fan.len() > 2) {
        open_shells(fan, &mut around);
        for pair in around.windows(2) {
            let (first, second) = (root(&mut parents, pair[0]), root(&mut parents, pair[1]));
            parents[first.max(second) as usize] = first.min(second);
        }
    }
    let mut ragged = vec![false; parents.len()];
    for (_, fan) in edges.fans().filter(|(_, fan)| fan.len() != 2) {
        open_shells(fan, &mut around);
        for shell in &mut around {
            *shell = root(&mut parents, *shell);
        }
        around.sort_unstable();
        for same in around.chunk_by(|first, second| first == second) {
            ragged[same[0] as usize] |= same.len() % 2 == 1;
        }
    }
    (0..)
        .take(parents.len())
        .map(|shell| {
            let group = root(&mut parents, shell);
            if ragged[group as usize] {
                shell
            } else {
                group
            }
        })
        .collect()
}

/// Changes `agrees` so that it holds for the faces that point out of the region
/// bounded by `surface`, which is made up of `sheets`.
fn orient<'a, T: Scalar>(
    vertices: &VertexPool<T>,
    faces: &[FaceData],
    members: &[u32],
    sheets: impl Iterator<Item = &'a [u32]> + Clone,
    agrees: &mut [bool],
) {
    let surface = Surface {
        vertices,
        faces,
        agrees,
        members,
    };
    // Rays run along the axis that the face turns to most.
    let mut probes: [Vec<Probe>; 3] = Default::default();
    let mut starts: Vec<(u32, bool)> = Vec::new();
    let mut farthest = 0.0_f64;
    for (sheet, members) in (0_u32..).zip(sheets.clone()) {
        for part in members.chunks(members.len().div_ceil(RAYS_PER_SHEET)) {
            let mut best = (0.0, 0, part[0]);
            for &face in part {
                let [a, b, c] = surface.corners(face);
                let normal = triangle_area_normal(&a, &b, &c);
                for axis in 0..3 {
                    farthest = farthest.max(a[axis].abs());
                    if normal[axis].abs() > f64::abs(best.0) {
                        best = (normal[axis], axis, face);
                    }
                }
            }
            let (facing, axis, face) = best;
            let [a, b, c] = surface.corners(face);
            let subject = u32::try_from(starts.len()).expect("invariant: fewer rays than faces");
            // Whether the winding is right if the ray leaves into the outside.
            starts.push((sheet, (facing > 0.0) == surface.agrees[face as usize]));
            // Rarely is nothing else nearer than a face is long.
            let reach = (b - a).norm().max((c - a).norm());
            let probe = Probe::new(triangle_centroid(&a, &b, &c), axis, subject, reach);
            if probe.is_finite() {
                probes[axis].push(probe.ignoring(face));
            }
        }
    }

    let mut votes = vec![(0.0_f64, 0.0_f64); sheets.clone().count()];
    for (axis, probes) in probes.iter_mut().enumerate() {
        surface.cast(axis, probes);
        for probe in probes {
            let (sheet, right_if_outside) = starts[probe.subject as usize];
            let (lead, total) = &mut votes[sheet as usize];
            *lead += if right_if_outside == probe.crosses_odd() {
                -probe.clearance
            } else {
                probe.clearance
            };
            *total += probe.clearance;
        }
    }
    let noise = 8.0 * <T as NumericElement>::to_f64(T::EPSILON) * farthest;
    for (members, (lead, total)) in sheets.zip(votes) {
        let points_out = if total > noise && lead.abs() > 0.75 * total {
            lead > 0.0
        } else {
            // The sheet lies on another one, and either may be the outer side.
            let agreeing = members
                .iter()
                .filter(|&&face| agrees[face as usize])
                .count();
            2 * agreeing >= members.len()
        };
        if !points_out {
            for &face in members {
                agrees[face as usize] ^= true;
            }
        }
    }
}
