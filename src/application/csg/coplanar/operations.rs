//! Boolean of flat regions by overlaying their outlines.
//!
//! The faces that several operands have in one plane are resolved in that plane:
//!
//! 1. **Outline.** The sides of the faces of one operand that no second face of it
//!    shares. What lies between them, like the spokes of a cap, does not matter.
//! 2. **Arrangement.** The outlines of all operands are the segments of one planar
//!    straight-line graph, split where they cross and at every corner on them.
//! 3. **Triangulation.** One constrained Delaunay triangulation of that graph. No
//!    outline runs through a triangle, so each operand holds a triangle wholly or
//!    not at all.
//! 4. **Selection.** Each triangle is kept or not by the operands that hold its
//!    centroid.
//!
//! All pieces come out of one triangulation, so they meet along whole edges.
//!
//! ## Tolerance
//!
//! Corners closer than a hundredth of the weld distance of the vertex pool are one
//! corner, and an outline that passes a corner within that distance goes
//! through it, as a segment goes through a hot pixel in snap rounding (Hobby 1999).
//! This makes one line of two outlines that differ by the rounding of their ends.
//! The weld distance scales with the operands, and so does this one.
//!
//! ## Reference
//!
//! - Hobby (1999), *Practical segment intersection with finite precision output*,
//!   Computational Geometry 13(4), 199–214.

use super::basis::PlaneBasis;
use super::geometry2d::{aabb2, aabb_overlaps, point_in_tri_2d_exact};
use crate::application::csg::arrangement::planar::{
    build_pslg_from_points_and_edges, collect_points_on_segment_interior_indexed,
    insert_shattered_subedges, PlanarEdgeKey, PlanarPointGridIndex,
};
use crate::application::csg::boolean::BooleanOp;
use crate::application::csg::clip::polygon2d::cdt::SpatialHashWeld2d;
use crate::application::delaunay::Cdt;
use crate::domain::core::index::{RegionId, VertexId};
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use eunomia::FloatElement;

/// Snapping distance of the overlay as a part of the weld distance of the pool.
///
/// The weld may move a crossing point by its whole distance when it goes into the
/// pool, so this adds little to that, and it is far above any rounding.
const SNAP_PER_WELD: f64 = 1e-2;

/// Whether a point belongs to the result, given for each operand whether it holds
/// the point.
fn selects(op: BooleanOp, held: &[bool]) -> bool {
    match op {
        BooleanOp::Union => held.contains(&true),
        BooleanOp::Intersection => !held.contains(&false),
        BooleanOp::Difference => held[0] && !held[1..].contains(&true),
    }
}

/// Boolean of flat operands in the plane of `basis`, whichever way they face.
///
/// The faces of the result face the way of its normal. `None` if the outlines
/// cannot be arranged.
pub(crate) fn boolean_flat(
    op: BooleanOp,
    operands: &[Vec<FaceData>],
    basis: &PlaneBasis,
    pool: &mut VertexPool,
) -> Option<Vec<FaceData>> {
    overlay(operands, basis, pool, |held| {
        selects(op, held).then_some((false, 0..operands.len()))
    })
}

/// Boolean of the faces that solids have in the plane of `basis`.
///
/// `sheets` holds, for each operand, its faces that face the way of the normal,
/// and after all of these, for each operand, its faces that face the other way.
/// Where the result would have both, two solids touch and there is no surface.
/// `None` if the outlines cannot be arranged.
pub(crate) fn boolean_sheets(
    op: BooleanOp,
    sheets: &[Vec<FaceData>],
    basis: &PlaneBasis,
    pool: &mut VertexPool,
) -> Option<Vec<FaceData>> {
    let operands = sheets.len() / 2;
    overlay(sheets, basis, pool, |held| {
        let (front, back) = held.split_at(operands);
        match (selects(op, front), selects(op, back)) {
            (true, false) => Some((false, 0..operands)),
            (false, true) => Some((true, operands..2 * operands)),
            _ => None,
        }
    })
}

/// Overlay flat `layers` and keep the pieces that `select` accepts.
///
/// `select` gets which layers hold a piece. It returns whether the piece faces
/// against the normal, and the layers that its region is taken from: the first of
/// them that holds it decides.
fn overlay(
    layers: &[Vec<FaceData>],
    basis: &PlaneBasis,
    pool: &mut VertexPool,
    select: impl Fn(&[bool]) -> Option<(bool, std::ops::Range<usize>)>,
) -> Option<Vec<FaceData>> {
    let snap = SNAP_PER_WELD * pool.tolerance().unwrap_or_else(|| pool.cell_size());
    let (cdt, corners) = arrange(layers, basis, pool, snap)?;
    let layers: Vec<LayerIndex> = layers
        .iter()
        .map(|faces| LayerIndex::build(faces, basis, pool))
        .collect();

    let vertices = cdt.triangulation().vertices();
    let mut ids: Vec<Option<VertexId>> = corners.into_iter().map(Some).collect();
    ids.resize(vertices.len(), None);
    let mut held = vec![false; layers.len()];
    let mut holders = vec![RegionId::INVALID; layers.len()];
    let mut result = Vec::new();
    for (_, triangle) in cdt.triangulation().interior_triangles() {
        let slots = triangle.vertices.map(|vertex| vertex.idx());
        let [a, b, c] = slots.map(|slot| [vertices[slot].x, vertices[slot].y]);
        let centroid = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0];
        for (index, layer) in layers.iter().enumerate() {
            let region = layer.region_at(centroid);
            held[index] = region.is_some();
            holders[index] = region.unwrap_or(RegionId::INVALID);
        }
        let Some((reversed, sources)) = select(&held) else {
            continue;
        };
        let region = sources
            .clone()
            .find(|&index| held[index])
            .map_or(RegionId::INVALID, |index| holders[index]);
        // The triangles of a triangulation wind counter-clockwise in the basis.
        let [v0, v1, v2] = slots.map(|slot| {
            *ids[slot].get_or_insert_with(|| {
                let point = basis.lift(vertices[slot].x, vertices[slot].y);
                pool.insert_or_weld(point, basis.normal)
            })
        });
        // A crossing point may weld to a corner, which closes the pieces between.
        if v0 != v1 && v1 != v2 && v2 != v0 {
            result.push(if reversed {
                FaceData::new(v0, v2, v1, region)
            } else {
                FaceData::new(v0, v1, v2, region)
            });
        }
    }
    Some(result)
}

/// The sides of `faces` that bound the region they cover, or part two regions.
fn outline(faces: &[FaceData], sides: &mut Vec<(VertexId, VertexId, u32)>) {
    let start = sides.len();
    for face in faces {
        let [a, b, c] = face.vertices;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            if from != to {
                sides.push((from.min(to), from.max(to), face.region.0));
            }
        }
    }
    sides[start..].sort_unstable();
    let mut kept = start;
    let mut index = start;
    while index < sides.len() {
        let side = sides[index];
        let count = sides[index..]
            .iter()
            .take_while(|&&other| other == side)
            .count();
        if count != 2 {
            sides[kept] = side;
            kept += 1;
        }
        index += count;
    }
    sides.truncate(kept);
}

/// Triangulate the plane so that no outline of a layer runs through a triangle.
///
/// The first vertices of the triangulation are the returned corners of the faces,
/// the others are where outlines cross.
fn arrange(
    layers: &[Vec<FaceData>],
    basis: &PlaneBasis,
    pool: &VertexPool,
    snap: f64,
) -> Option<(Cdt, Vec<VertexId>)> {
    let mut sides = Vec::new();
    for faces in layers {
        outline(faces, &mut sides);
    }

    let mut points: Vec<[f64; 2]> = Vec::with_capacity(sides.len());
    let mut corners: Vec<VertexId> = Vec::with_capacity(sides.len());
    let mut welder = SpatialHashWeld2d::new(snap);
    let mut slot_of = |vertex: VertexId, points: &mut Vec<[f64; 2]>| {
        let slot = welder.insert_or_weld(basis.project(pool.position(vertex)), points);
        if slot == corners.len() {
            corners.push(vertex);
        }
        slot
    };
    let mut segments: Vec<PlanarEdgeKey> = sides
        .iter()
        .map(|&(a, b, _)| {
            let (a, b) = (slot_of(a, &mut points), slot_of(b, &mut points));
            (a.min(b), a.max(b))
        })
        .filter(|&(a, b)| a != b)
        .collect();
    segments.sort_unstable();
    segments.dedup();

    for crossing in crossings(&segments, &points, snap) {
        welder.insert_or_weld(crossing, &mut points);
    }

    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for &[u, v] in &points {
        bounds = [
            bounds[0].min(u),
            bounds[1].min(v),
            bounds[2].max(u),
            bounds[3].max(v),
        ];
    }
    let extent = (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]);
    let index = PlanarPointGridIndex::new(&points, extent / f64::from_count(points.len()).sqrt());
    let (mut candidates, mut on_segment, mut edges) = (Vec::new(), Vec::new(), Vec::new());
    for &(a, b) in &segments {
        collect_points_on_segment_interior_indexed(
            &points,
            &index,
            points[a],
            points[b],
            (a, b),
            0.0,
            snap * snap,
            &mut candidates,
            &mut on_segment,
        );
        insert_shattered_subedges(&mut on_segment, &mut edges);
    }
    edges.sort_unstable();
    edges.dedup();

    let mut pslg = build_pslg_from_points_and_edges(&points, &edges);
    let cdt = Cdt::try_from_pslg(&pslg).or_else(|_| {
        // Taking a segment through the corners near it can make it cross another
        // one that it only came close to.
        pslg.resolve_crossings();
        Cdt::try_from_pslg(&pslg)
    });
    match cdt {
        Ok(cdt) => Some((cdt, corners)),
        Err(error) => {
            tracing::warn!("the outlines of the faces in one plane cannot be arranged: {error}");
            None
        }
    }
}

/// Where two of `segments` cross with all four ends farther than `snap` from the
/// other one. An end that is closer is a corner on that segment.
fn crossings(segments: &[PlanarEdgeKey], points: &[[f64; 2]], snap: f64) -> Vec<[f64; 2]> {
    let mut boxes: Vec<([f64; 4], PlanarEdgeKey)> = segments
        .iter()
        .map(|&(a, b)| {
            let ([au, av], [bu, bv]) = (points[a], points[b]);
            (aabb2(au, av, bu, bv, bu, bv), (a, b))
        })
        .collect();
    boxes.sort_unstable_by(|x, y| x.0[0].total_cmp(&y.0[0]));

    // Distances of the ends of one segment from the line of another, up to the
    // length of the latter.
    let sides = |(a, b): PlanarEdgeKey, (c, d): PlanarEdgeKey| {
        let ([au, av], [bu, bv]) = (points[a], points[b]);
        let (du, dv) = (bu - au, bv - av);
        let side = |[u, v]: [f64; 2]| du * (v - av) - dv * (u - au);
        let (start, end) = (side(points[c]), side(points[d]));
        let reach = snap * du.hypot(dv);
        ((start > reach && end < -reach) || (start < -reach && end > reach)).then_some((start, end))
    };

    let mut found = Vec::new();
    for (index, (bounds, segment)) in boxes.iter().enumerate() {
        for (other_bounds, other) in &boxes[index + 1..] {
            if other_bounds[0] > bounds[2] {
                break;
            }
            if !aabb_overlaps(bounds, other_bounds) {
                continue;
            }
            if let (Some((start, end)), Some(_)) =
                (sides(*other, *segment), sides(*segment, *other))
            {
                let ([au, av], [bu, bv]) = (points[segment.0], points[segment.1]);
                let t = start / (start - end);
                found.push([au + (bu - au) * t, av + (bv - av) * t]);
            }
        }
    }
    found
}

/// The faces of one layer, sorted for searches by point.
struct LayerIndex {
    /// Bounds, corners and region of each face, by ascending lower bound in `u`.
    faces: Vec<([f64; 4], [f64; 6], RegionId)>,
}

impl LayerIndex {
    fn build(faces: &[FaceData], basis: &PlaneBasis, pool: &VertexPool) -> Self {
        let mut faces: Vec<_> = faces
            .iter()
            .map(|face| {
                let [[au, av], [bu, bv], [cu, cv]] = face
                    .vertices
                    .map(|vertex| basis.project(pool.position(vertex)));
                let bounds = aabb2(au, av, bu, bv, cu, cv);
                (bounds, [au, av, bu, bv, cu, cv], face.region)
            })
            .collect();
        faces.sort_unstable_by(|x, y| x.0[0].total_cmp(&y.0[0]));
        Self { faces }
    }

    /// The region of a face that holds the point, if there is one.
    fn region_at(&self, [u, v]: [f64; 2]) -> Option<RegionId> {
        let end = self.faces.partition_point(|(bounds, ..)| bounds[0] <= u);
        self.faces[..end]
            .iter()
            .find(|([_, min_v, max_u, max_v], [au, av, bu, bv, cu, cv], _)| {
                u <= *max_u
                    && *min_v <= v
                    && v <= *max_v
                    && point_in_tri_2d_exact(u, v, *au, *av, *bu, *bv, *cu, *cv)
            })
            .map(|&(.., region)| region)
    }
}

#[cfg(test)]
mod tests;
