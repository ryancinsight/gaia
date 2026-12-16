//! Repair pass: collapse degenerate (zero-area) faces.

use super::uf_find;
use crate::domain::core::constants::{BOOLEAN_COINCIDENT_LEN_SQ, BOOLEAN_DEGENERACY_SIN2_TOL};
use crate::domain::core::index::VertexId;
use crate::domain::geometry::normal::triangle_normal;
use crate::domain::mesh::IndexedMesh;
use crate::infrastructure::storage::face_store::{FaceData, FaceStore};

/// Squared world length below which a degenerate face's shortest edge counts as
/// a coincident-vertex pair.
///
/// Delegates to [`BOOLEAN_COINCIDENT_LEN_SQ`] (SSOT).
const COINCIDENT_TOLERANCE_SQUARED: f64 = BOOLEAN_COINCIDENT_LEN_SQ;

/// Minimum-angle threshold from [`BOOLEAN_DEGENERACY_SIN2_TOL`].
const DEGENERACY_SIN2_TOL: f64 = BOOLEAN_DEGENERACY_SIN2_TOL;

enum FaceGeometry {
    Degenerate {
        // In canonical vertex order, independent of winding.
        edge_lengths_squared: [f64; 3],
        nearly_straight: bool,
    },
    // Below the minimum angle but neither coincident nor nearly straight.
    ProtectedNeedle,
    Nondegenerate,
}

#[derive(Clone, Copy)]
enum CollapseKind {
    Coincident,
    Sliver,
}

#[derive(Clone, Copy)]
struct CollapseCandidate {
    face_index: usize,
    keep: VertexId,
    remove: VertexId,
    kind: CollapseKind,
}

struct CollapseWorkspace {
    edge_use: hashbrown::HashMap<(VertexId, VertexId), usize>,
    skipped_faces: hashbrown::HashSet<usize>,
    face_keys: hashbrown::HashSet<[VertexId; 3]>,
    retained_faces: Vec<FaceData>,
    total_collapsed: usize,
}

impl CollapseWorkspace {
    fn with_capacity(face_count: usize) -> Self {
        Self {
            edge_use: hashbrown::HashMap::new(),
            skipped_faces: hashbrown::HashSet::with_capacity(face_count / 16),
            face_keys: hashbrown::HashSet::with_capacity(face_count),
            retained_faces: Vec::with_capacity(face_count),
            total_collapsed: 0,
        }
    }

    fn replace_faces(&mut self, mesh: &mut IndexedMesh) {
        let mut faces = FaceStore::with_capacity(self.retained_faces.len());
        for face in self.retained_faces.drain(..) {
            faces.push(face);
        }
        mesh.faces = faces;
    }
}

/// Collapse degenerate (zero-area) faces by merging the redundant vertex.
///
/// Near-coincident vertex pairs are merged in one union-find pass. Collinear
/// slivers are considered one at a time because each collapse changes the
/// edge-use counts used by the next candidate.
pub(super) fn collapse_degenerate_faces(mesh: &mut IndexedMesh) {
    let mut workspace = CollapseWorkspace::with_capacity(mesh.faces.len());
    merge_near_coincident_vertices(mesh, &mut workspace);
    build_edge_use(mesh, &mut workspace);

    while let Some(candidate) = find_collapse_candidate(mesh, &workspace) {
        if let CollapseKind::Sliver = candidate.kind
            && !sliver_collapse_is_safe(mesh, candidate, &mut workspace)
        {
            workspace.skipped_faces.insert(candidate.face_index);
            continue;
        }

        apply_collapse(mesh, candidate, &mut workspace);
    }

    if workspace.total_collapsed > 0 {
        tracing::debug!(
            "CSG postprocess: collapsed {} degenerate face(s)",
            workspace.total_collapsed
        );
    }
}

#[inline]
fn face_geometry(mesh: &IndexedMesh, face: &FaceData) -> FaceGeometry {
    let [a, b, c] = face.vertices;
    let pa = mesh.vertices.position(a);
    let pb = mesh.vertices.position(b);
    let pc = mesh.vertices.position(c);
    let ab = pb - pa;
    let ac = pc - pa;
    let d01 = ab.norm_squared();
    let d20 = ac.norm_squared();
    let d12 = (pc - pb).norm_squared();
    let longest = d01.max(d20).max(d12);
    let area_sq = ab.cross(ac).norm_squared();
    // Longest⁴ bounds every angle denominator from above. Accept only
    // clear passes here, leaving a factor of two for roundoff. Zero and
    // overflowing bounds also go through the full comparison.
    let bound = (2.0 * DEGENERACY_SIN2_TOL) * longest * longest;
    if bound > 0.0 && area_sq > bound {
        return FaceGeometry::Nondegenerate;
    }
    // By the sine rule, sin(min) <= shortest / longest (lengths).
    // A wide margin on the opposite test also rules out a straight
    // largest angle. Bound cancellation at a distant origin by requiring
    // the cross magnitude to exceed 1e-14 times the longest squared side.
    let shortest = d01.min(d20).min(d12);
    if shortest > COINCIDENT_TOLERANCE_SQUARED
        && shortest < (0.5 * DEGENERACY_SIN2_TOL) * longest
        && area_sq > (2.0 * DEGENERACY_SIN2_TOL * shortest).max(1e-28 * longest) * longest
    {
        return FaceGeometry::ProtectedNeedle;
    }
    classify_narrow_face(mesh, face)
}

#[inline(never)]
fn classify_narrow_face(mesh: &IndexedMesh, face: &FaceData) -> FaceGeometry {
    // Use the same subtraction order even on a rounding boundary. Do not
    // reorder the stored face (its winding carries orientation).
    let [a, b, c] = canonical_face_key(face.vertices);
    let pa = mesh.vertices.position(a);
    let pb = mesh.vertices.position(b);
    let pc = mesh.vertices.position(c);
    let ab = pb - pa;
    let bc = pc - pb;
    let ac = pc - pa;
    let lengths = [ab.norm_squared(), bc.norm_squared(), ac.norm_squared()];
    // Use the original edges when both fourth-order comparisons are
    // well inside f64 range. Normalize extreme scales only.
    let longest = lengths[0].max(lengths[1]).max(lengths[2]);
    let (first, second, third, sides) = if (1e-100..=1e100).contains(&longest) {
        (ab, ac, bc, lengths)
    } else {
        // Avoid fourth powers of world distances. Only the angle is
        // normalized. Coincidence remains an absolute squared distance.
        let scale =
            ab.x.abs()
                .max(ab.y.abs())
                .max(ab.z.abs())
                .max(ac.x.abs())
                .max(ac.y.abs())
                .max(ac.z.abs());
        if scale == 0.0 {
            return FaceGeometry::Degenerate {
                edge_lengths_squared: lengths,
                nearly_straight: false,
            };
        }
        let first = ab / scale;
        let second = ac / scale;
        let third = bc / scale;
        let sides = [
            first.norm_squared(),
            third.norm_squared(),
            second.norm_squared(),
        ];
        (first, second, third, sides)
    };
    // Include the shortest edge to avoid subtracting two nearly equal
    // products when the canonical origin is far from a close pair.
    let area = if sides[1] < sides[0].min(sides[2]) {
        first.cross(third)
    } else {
        first.cross(second)
    };
    let (valid, nearly_straight) = angle_tests(sides, area.norm_squared());
    if valid {
        FaceGeometry::Nondegenerate
    } else if !nearly_straight && lengths.iter().all(|&sq| sq > COINCIDENT_TOLERANCE_SQUARED) {
        FaceGeometry::ProtectedNeedle
    } else {
        FaceGeometry::Degenerate {
            edge_lengths_squared: lengths,
            nearly_straight,
        }
    }
}

/// Twice the area is common to all three sines. The largest denominator
/// uses the two longest sides. The smallest denominator tests the angle
/// opposite the longest side, which can only have tiny sine near π.
#[inline]
fn angle_tests([x, y, z]: [f64; 3], area_sq: f64) -> (bool, bool) {
    let lo = x.min(y);
    let hi = x.max(y);
    let middle = lo.max(hi.min(z));
    let longest = hi.max(z);
    let valid = middle > 0.0 && area_sq >= DEGENERACY_SIN2_TOL * longest * middle;
    let straight = area_sq < DEGENERACY_SIN2_TOL * middle * lo.min(z);
    (valid, straight)
}

fn shortest_pair(vertices: [VertexId; 3], [d01, d12, d20]: [f64; 3]) -> (VertexId, VertexId) {
    let [a, b, c] = vertices;
    if d01 <= d12 && d01 <= d20 {
        (a, b)
    } else if d12 <= d20 {
        (b, c)
    } else {
        (a, c)
    }
}

fn merge_near_coincident_vertices(mesh: &mut IndexedMesh, workspace: &mut CollapseWorkspace) {
    let vertex_count = mesh.vertices.len();
    if vertex_count == 0 {
        return;
    }

    let mut parent: Vec<u32> =
        (0..u32::try_from(vertex_count).expect("vertex count fits in u32")).collect();
    for face in mesh.faces.iter() {
        let FaceGeometry::Degenerate {
            edge_lengths_squared,
            ..
        } = face_geometry(mesh, face)
        else {
            continue;
        };
        let shortest = edge_lengths_squared[0]
            .min(edge_lengths_squared[1])
            .min(edge_lengths_squared[2]);
        if shortest > COINCIDENT_TOLERANCE_SQUARED {
            continue;
        }

        let (keep, remove) = shortest_pair(canonical_face_key(face.vertices), edge_lengths_squared);
        let keep_root = uf_find(&mut parent, keep.0);
        let remove_root = uf_find(&mut parent, remove.0);
        if keep_root != remove_root {
            let (lower, upper) = if keep_root < remove_root {
                (keep_root, remove_root)
            } else {
                (remove_root, keep_root)
            };
            parent[usize::try_from(upper).expect("union-find index fits in usize")] = lower;
        }
    }

    let roots: Vec<u32> = (0..vertex_count)
        .map(|index| {
            uf_find(
                &mut parent,
                u32::try_from(index).expect("vertex index fits in u32"),
            )
        })
        .collect();
    if !roots
        .iter()
        .enumerate()
        .any(|(index, &root)| root != u32::try_from(index).expect("vertex index fits in u32"))
    {
        return;
    }

    workspace.face_keys.clear();
    workspace.retained_faces.clear();
    let mut removed = 0;
    for face in mesh.faces.iter() {
        let mut remapped = *face;
        for vertex in &mut remapped.vertices {
            *vertex = VertexId(roots[vertex.as_usize()]);
        }
        if has_repeated_vertices(remapped.vertices)
            || !workspace
                .face_keys
                .insert(canonical_face_key(remapped.vertices))
        {
            removed += 1;
            continue;
        }
        workspace.retained_faces.push(remapped);
    }

    workspace.total_collapsed += removed;
    workspace.replace_faces(mesh);
}

#[inline]
fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn add_face_edges(
    map: &mut hashbrown::HashMap<(VertexId, VertexId), usize>,
    vertices: [VertexId; 3],
) {
    if has_repeated_vertices(vertices) {
        return;
    }
    for (a, b) in [
        (vertices[0], vertices[1]),
        (vertices[1], vertices[2]),
        (vertices[2], vertices[0]),
    ] {
        *map.entry(edge_key(a, b)).or_insert(0) += 1;
    }
}

#[inline]
fn remove_face_edges(
    map: &mut hashbrown::HashMap<(VertexId, VertexId), usize>,
    vertices: [VertexId; 3],
) {
    for (a, b) in [
        (vertices[0], vertices[1]),
        (vertices[1], vertices[2]),
        (vertices[2], vertices[0]),
    ] {
        let key = edge_key(a, b);
        match map.get_mut(&key) {
            Some(count) if *count > 1 => *count -= 1,
            _ => {
                map.remove(&key);
            }
        }
    }
}

fn build_edge_use(mesh: &IndexedMesh, workspace: &mut CollapseWorkspace) {
    workspace.edge_use = hashbrown::HashMap::with_capacity(mesh.faces.len() * 3 / 2);
    for face in mesh.faces.iter() {
        add_face_edges(&mut workspace.edge_use, face.vertices);
    }
}

fn find_collapse_candidate(
    mesh: &IndexedMesh,
    workspace: &CollapseWorkspace,
) -> Option<CollapseCandidate> {
    for (face_index, face) in mesh.faces.iter().enumerate() {
        if workspace.skipped_faces.contains(&face_index) {
            continue;
        }
        let FaceGeometry::Degenerate {
            edge_lengths_squared,
            nearly_straight,
        } = face_geometry(mesh, face)
        else {
            continue;
        };
        let shortest = edge_lengths_squared[0]
            .min(edge_lengths_squared[1])
            .min(edge_lengths_squared[2]);

        let vertices = canonical_face_key(face.vertices);
        if shortest <= COINCIDENT_TOLERANCE_SQUARED {
            let (keep, remove) = shortest_pair(vertices, edge_lengths_squared);
            return Some(CollapseCandidate {
                face_index,
                keep,
                remove,
                kind: CollapseKind::Coincident,
            });
        }

        // A narrow right triangle can span a real wall. Only remove a
        // noncoincident middle vertex when it lies nearly on the long edge.
        if !nearly_straight {
            continue;
        }
        let [a, b, c] = vertices;
        let [d01, d12, d20] = edge_lengths_squared;
        let (keep, remove) = if d01 >= d12 && d01 >= d20 {
            (if d20 <= d12 { a } else { b }, c)
        } else if d12 >= d20 {
            (if d01 <= d20 { b } else { c }, a)
        } else {
            (if d01 <= d12 { a } else { c }, b)
        };

        if workspace
            .edge_use
            .get(&edge_key(keep, remove))
            .copied()
            .unwrap_or(0)
            > 2
        {
            continue;
        }
        return Some(CollapseCandidate {
            face_index,
            keep,
            remove,
            kind: CollapseKind::Sliver,
        });
    }
    None
}

fn sliver_collapse_is_safe(
    mesh: &IndexedMesh,
    candidate: CollapseCandidate,
    workspace: &mut CollapseWorkspace,
) -> bool {
    workspace.face_keys.clear();
    for face in mesh.faces.iter() {
        let vertices = remap_vertex(face.vertices, candidate.remove, candidate.keep);
        if has_repeated_vertices(vertices) {
            continue;
        }
        if !workspace.face_keys.insert(canonical_face_key(vertices)) {
            return false;
        }
    }

    for face in mesh.faces.iter() {
        if !face.vertices.contains(&candidate.remove) {
            continue;
        }
        let before = face.vertices.map(|vertex| *mesh.vertices.position(vertex));
        let previous_normal = triangle_normal(&before[0], &before[1], &before[2]);
        let vertices = remap_vertex(face.vertices, candidate.remove, candidate.keep);
        if has_repeated_vertices(vertices) {
            continue;
        }
        let after = vertices.map(|vertex| *mesh.vertices.position(vertex));
        let next_normal = triangle_normal(&after[0], &after[1], &after[2]);
        if let (Some(previous), Some(next)) = (previous_normal, next_normal)
            && previous.dot(next) < 0.0
        {
            return false;
        }
    }

    true
}

fn apply_collapse(
    mesh: &mut IndexedMesh,
    candidate: CollapseCandidate,
    workspace: &mut CollapseWorkspace,
) {
    for face in mesh.faces.iter_mut() {
        if !face.vertices.contains(&candidate.remove) {
            continue;
        }
        remove_face_edges(&mut workspace.edge_use, face.vertices);
        face.vertices = remap_vertex(face.vertices, candidate.remove, candidate.keep);
        add_face_edges(&mut workspace.edge_use, face.vertices);
    }

    workspace.face_keys.clear();
    workspace.retained_faces.clear();
    let mut removed = 0;
    for face in mesh.faces.iter() {
        if has_repeated_vertices(face.vertices) {
            removed += 1;
            continue;
        }
        if !workspace
            .face_keys
            .insert(canonical_face_key(face.vertices))
        {
            remove_face_edges(&mut workspace.edge_use, face.vertices);
            removed += 1;
            continue;
        }
        workspace.retained_faces.push(*face);
    }

    workspace.total_collapsed += removed;
    workspace.skipped_faces.clear();
    workspace.replace_faces(mesh);
}

fn remap_vertex(vertices: [VertexId; 3], remove: VertexId, keep: VertexId) -> [VertexId; 3] {
    vertices.map(|vertex| if vertex == remove { keep } else { vertex })
}

fn has_repeated_vertices(vertices: [VertexId; 3]) -> bool {
    vertices[0] == vertices[1] || vertices[1] == vertices[2] || vertices[2] == vertices[0]
}

fn canonical_face_key(mut vertices: [VertexId; 3]) -> [VertexId; 3] {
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

#[cfg(test)]
mod tests;
