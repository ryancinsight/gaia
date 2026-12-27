//! Boolean of the faces that several operands have in one plane.
//!
//! 1. **Outline.** The sides of the faces of one operand that no second face of it
//!    shares. What lies between them, like the spokes of a cap, does not matter.
//! 2. **Arrangement.** The outlines of all operands, and the lines along which other
//!    faces cut the plane, are the segments of one planar straight-line graph. They
//!    are split where they cross and at every corner on them.
//! 3. **Triangulation.** One constrained Delaunay triangulation of that graph. The
//!    triangles between the same segments are a cell. All of a cell is inside or
//!    outside each operand, on either side of the plane.
//! 4. **Selection.** The Boolean is evaluated for the two sides of each cell. The
//!    result has a surface there if it fills one side and not the other.
//!
//! All pieces come out of one triangulation, so they meet along whole edges. The
//! last step is a point-membership test of the space next to a face, which settles
//! faces on faces without cases for equal and opposite normals (Requicha and
//! Voelcker 1985).
//!
//! ## Tolerance
//!
//! Corners closer than a hundredth of the weld distance of the vertex pool are one
//! corner, and an outline that passes a corner within that distance goes
//! through it, as a segment goes through a hot pixel in snap rounding (Hobby 1999).
//! This makes one line of two outlines that differ by the rounding of their ends.
//! The weld distance scales with the operands, and so does this one.
//!
//! ## References
//!
//! - Requicha & Voelcker (1985), *Boolean operations in solid modeling: boundary
//!   evaluation and merging algorithms*, Proc. IEEE 73(1), 30–44.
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
use crate::application::csg::input_rounding::InputRounding;
use crate::application::csg::intersect::SnapSegment;
use crate::application::delaunay::dim2::triangulation::triangle::{TriangleId, GHOST_TRIANGLE};
use crate::application::delaunay::dim2::triangulation::DelaunayTriangulation;
use crate::application::delaunay::Cdt;
use crate::domain::core::index::{RegionId, VertexId};
use crate::domain::core::scalar::Point3r;
use crate::domain::geometry::normal::triangle_area_normal;
use crate::infrastructure::storage::face_store::FaceData;
use crate::infrastructure::storage::vertex_pool::VertexPool;
use eunomia::FloatElement;

/// Snapping distance of the overlay as a part of the weld distance of the pool.
///
/// The weld may move a crossing point by its whole distance when it goes into the
/// pool, so this adds little to that, and it is far above any rounding.
const SNAP_PER_WELD: f64 = 1e-2;

/// The faces of one operand in the plane, by the way they face.
#[derive(Clone, Debug, Default)]
pub(crate) struct Sheets {
    /// Faces whose normal is that of the plane: the operand is behind them.
    pub(crate) front: Vec<FaceData>,
    /// Faces that face against it: the operand is in front of them.
    pub(crate) back: Vec<FaceData>,
}

impl Sheets {
    /// Sort the faces of an operand by the way they face in the plane of `basis`.
    pub(crate) fn of_solid(
        faces: impl IntoIterator<Item = FaceData>,
        basis: &PlaneBasis,
        pool: &VertexPool,
    ) -> Self {
        let (front, back) = faces.into_iter().partition(|face| {
            let [a, b, c] = face.vertices.map(|vertex| pool.position(vertex));
            triangle_area_normal(&a, &b, &c).dot(basis.normal) > 0.0
        });
        Self { front, back }
    }
}

/// Whether a point belongs to the result, given for each operand whether it holds
/// the point.
fn selects(op: BooleanOp, mut held: impl Iterator<Item = bool>) -> bool {
    match op {
        BooleanOp::Union => held.any(|held| held),
        BooleanOp::Intersection => held.all(|held| held),
        BooleanOp::Difference => held.next().unwrap_or(false) && !held.any(|held| held),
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
    let sheets: Vec<Sheets> = operands
        .iter()
        .map(|faces| Sheets {
            front: faces.clone(),
            back: Vec::new(),
        })
        .collect();
    boolean_in_plane(op, &sheets, &[], basis, pool, |_, _| false)
}

/// Whether the outlines of flat operands cross, by more than their rounding. Two
/// operands whose outlines do overlap, and each has a part outside of the other.
pub(crate) fn outlines_cross(
    operands: &[Vec<FaceData>],
    basis: &PlaneBasis,
    pool: &VertexPool,
    rounding: InputRounding,
) -> bool {
    let mut sides = Vec::new();
    for faces in operands {
        outline(faces, &mut sides);
    }
    let ends = sides.iter().flat_map(|&(from, to, _)| [from, to]);
    let points: Vec<[f64; 2]> = ends
        .map(|vertex| basis.project(&pool.position(vertex)))
        .collect();
    let segments: Vec<PlanarEdgeKey> = (0..sides.len()).map(|i| (2 * i, 2 * i + 1)).collect();
    !crossings(&segments, &points, 2.0 * rounding.distance()).is_empty()
}

/// The faces that the Boolean of solids has in the plane of `basis`.
///
/// `sheets` are the faces of each operand there, and `cuts` the segments along
/// which other faces of the operands cut through them. `inside` tells whether an
/// operand holds a point of the plane where it has no face.
///
/// `None` if the outlines cannot be arranged.
pub(crate) fn boolean_in_plane(
    op: BooleanOp,
    sheets: &[Sheets],
    cuts: &[SnapSegment],
    basis: &PlaneBasis,
    pool: &mut VertexPool,
    inside: impl Fn(usize, &Point3r) -> bool,
) -> Option<Vec<FaceData>> {
    let snap = SNAP_PER_WELD * pool.tolerance().unwrap_or_else(|| pool.cell_size());
    let (cdt, corners) = arrange(sheets, cuts, basis, pool, snap)?;
    let indexes: Vec<[SheetIndex; 2]> = sheets
        .iter()
        .map(|sheet| [&sheet.front, &sheet.back].map(|faces| SheetIndex::build(faces, basis, pool)))
        .collect();

    let triangulation = cdt.triangulation();
    let points = triangulation.vertices();
    let mut ids: Vec<Option<VertexId>> = corners.into_iter().map(Some).collect();
    ids.resize(points.len(), None);
    let mut visited = vec![false; triangulation.triangles_slice().len()];
    let mut cell = Vec::new();
    // For each operand, the region of its front and back face on a cell, and
    // whether it fills the space behind and in front of the cell.
    let mut regions = vec![[None; 2]; sheets.len()];
    let mut filled = vec![[false; 2]; sheets.len()];
    let mut result = Vec::new();
    for (seed, _) in triangulation.interior_triangles() {
        if visited[seed.idx()] {
            continue;
        }
        visited[seed.idx()] = true;
        cell.clear();
        cell.push(seed);
        let mut next = 0;
        while let Some(&id) = cell.get(next) {
            next += 1;
            let triangle = triangulation.triangle(id);
            for (&neighbour, &wall) in triangle.adj.iter().zip(&triangle.constrained) {
                if !wall && neighbour != GHOST_TRIANGLE && !visited[neighbour.idx()] {
                    visited[neighbour.idx()] = true;
                    cell.push(neighbour);
                }
            }
        }

        let sample = sample_point(&cell, triangulation);
        for (region, index) in regions.iter_mut().zip(&indexes) {
            *region = [index[0].region_at(sample), index[1].region_at(sample)];
        }
        if regions.iter().flatten().all(Option::is_none) {
            continue;
        }
        let lifted = basis.lift(sample[0], sample[1]);
        for (operand, (filled, region)) in filled.iter_mut().zip(&regions).enumerate() {
            *filled = if *region == [None; 2] {
                [inside(operand, &lifted); 2]
            } else {
                region.map(|region| region.is_some())
            };
        }
        let [behind, before] = [0, 1].map(|side| selects(op, filled.iter().map(|f| f[side])));
        if behind == before {
            continue;
        }

        // The face of an operand that the piece is a part of. A subtracted operand
        // is turned inside out.
        let region = regions
            .iter()
            .enumerate()
            .find_map(|(operand, region)| {
                let turned = op == BooleanOp::Difference && operand > 0;
                region[usize::from(before != turned)]
            })
            .unwrap_or(RegionId::INVALID);
        for &id in &cell {
            let [v0, v1, v2] = triangulation.triangle(id).vertices.map(|vertex| {
                let slot = vertex.idx();
                *ids[slot].get_or_insert_with(|| {
                    let point = basis.lift(points[slot].x, points[slot].y);
                    pool.insert_or_weld(point, basis.normal)
                })
            });
            // A crossing point may weld to a corner, which closes the pieces between.
            if v0 != v1 && v1 != v2 && v2 != v0 {
                // Triangles of a triangulation wind counter-clockwise in the basis.
                result.push(if before {
                    FaceData::new(v0, v2, v1, region)
                } else {
                    FaceData::new(v0, v1, v2, region)
                });
            }
        }
    }
    Some(result)
}

/// The centroid of the largest triangle of a cell.
fn sample_point(cell: &[TriangleId], triangulation: &DelaunayTriangulation) -> [f64; 2] {
    let mut largest = (f64::NEG_INFINITY, [0.0; 2]);
    for &id in cell {
        let [a, b, c] = triangulation
            .triangle(id)
            .vertices
            .map(|vertex| triangulation.vertex(vertex));
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area > largest.0 {
            let centroid = [(a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0];
            largest = (area, centroid);
        }
    }
    largest.1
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

/// Triangulate the plane so that no outline and no cut runs through a triangle.
///
/// The first vertices of the triangulation are the returned corners of the faces,
/// the others are where outlines and cuts end or cross.
fn arrange(
    sheets: &[Sheets],
    cuts: &[SnapSegment],
    basis: &PlaneBasis,
    pool: &VertexPool,
    snap: f64,
) -> Option<(Cdt, Vec<VertexId>)> {
    let mut sides = Vec::new();
    for sheet in sheets {
        outline(&sheet.front, &mut sides);
        outline(&sheet.back, &mut sides);
    }

    let mut points: Vec<[f64; 2]> = Vec::with_capacity(sides.len());
    let mut corners: Vec<VertexId> = Vec::with_capacity(sides.len());
    let mut welder = SpatialHashWeld2d::new(snap);
    let mut slot_of = |vertex: VertexId, points: &mut Vec<[f64; 2]>| {
        let slot = welder.insert_or_weld(basis.project(&pool.position(vertex)), points);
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
        .collect();
    segments.extend(cuts.iter().map(|cut| {
        let [a, b] =
            [cut.start, cut.end].map(|end| welder.insert_or_weld(basis.project(&end), &mut points));
        (a.min(b), a.max(b))
    }));
    segments.retain(|&(a, b)| a != b);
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

/// The faces of one sheet, sorted for searches by point.
struct SheetIndex {
    /// Bounds, corners and region of each face, by ascending lower bound in `u`.
    faces: Vec<([f64; 4], [f64; 6], RegionId)>,
}

impl SheetIndex {
    fn build(faces: &[FaceData], basis: &PlaneBasis, pool: &VertexPool) -> Self {
        let mut faces: Vec<_> = faces
            .iter()
            .map(|face| {
                let [[au, av], [bu, bv], [cu, cv]] = face
                    .vertices
                    .map(|vertex| basis.project(&pool.position(vertex)));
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
