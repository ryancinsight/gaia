use super::graph::{Pslg, PslgValidationError};
use super::segment::{PslgSegment, PslgSegmentId};
use super::sweep::find_illegal_pair;
use super::vertex::{PslgVertex, PslgVertexId};
use crate::domain::core::scalar::Scalar;
use hashbrown::HashMap;

const COINCIDENT_TOLERANCE_ULPS: f64 = 128.0;

/// Check that every vertex and hole seed has finite coordinates and that no
/// two distinct vertices are closer than the ULP-scaled coincident tolerance.
fn check_vertex_positions<T: Scalar>(
    vertices: &[PslgVertex<T>],
    holes: &[PslgVertex<T>],
) -> Result<(), PslgValidationError> {
    // Phase 1: non-finite coordinate check.
    for (i, v) in vertices.iter().enumerate() {
        if !v.x.is_finite() || !v.y.is_finite() {
            return Err(PslgValidationError::NonFiniteVertex {
                vertex: PslgVertexId::from_usize(i),
            });
        }
    }
    for (i, hole) in holes.iter().enumerate() {
        if !hole.x.is_finite() || !hole.y.is_finite() {
            return Err(PslgValidationError::NonFiniteVertex {
                vertex: PslgVertexId::from_usize(i),
            });
        }
    }

    // Phase 2: coincident vertex check.
    let Some((first, remaining)) = vertices.split_first() else {
        return Ok(());
    };
    if remaining.is_empty() {
        return Ok(());
    }
    let mut min_x = first.x;
    let mut max_x = first.x;
    let mut min_y = first.y;
    let mut max_y = first.y;
    let mut max_abs = if first.x.abs() > first.y.abs() {
        first.x.abs()
    } else {
        first.y.abs()
    };
    for v in remaining {
        if v.x < min_x {
            min_x = v.x;
        }
        if v.x > max_x {
            max_x = v.x;
        }
        if v.y < min_y {
            min_y = v.y;
        }
        if v.y > max_y {
            max_y = v.y;
        }
        if v.x.abs() > max_abs {
            max_abs = v.x.abs();
        }
        if v.y.abs() > max_abs {
            max_abs = v.y.abs();
        }
    }
    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let diag_sq = dx * dx + dy * dy;
    let abs_sq = max_abs * max_abs;
    let scale_sq = if diag_sq > abs_sq { diag_sq } else { abs_sq };
    let tolerance =
        <T as Scalar>::from_f64(COINCIDENT_TOLERANCE_ULPS) * <T as eunomia::RealField>::EPSILON;
    let coin_tol = scale_sq * tolerance * tolerance;

    // The same tolerance as a length. Squares of very small coordinates can
    // underflow in `T`, this product does not.
    let to_f64 = <T as eunomia::NumericElement>::to_f64;
    let scale = to_f64(dx).hypot(to_f64(dy)).max(to_f64(max_abs));
    match find_coincident_pair(vertices, coin_tol, to_f64(tolerance) * scale) {
        Some((first, second)) => Err(PslgValidationError::CoincidentVertices {
            first: PslgVertexId::from_usize(first),
            second: PslgVertexId::from_usize(second),
        }),
        None => Ok(()),
    }
}

/// The first two vertices whose squared distance is below `coin_tol` or whose
/// positions are equal, in lexicographic order of their indices.
///
/// Vertices are binned into square cells whose side is a multiple of `radius`,
/// the square root of `coin_tol`. A partner lies in the same cell or, for a
/// vertex within `radius` of a cell edge, in the one across it. Expected
/// `O(n)`, because distinct vertices are rarely that close.
fn find_coincident_pair<T: Scalar>(
    vertices: &[PslgVertex<T>],
    coin_tol: T,
    radius: f64,
) -> Option<(usize, usize)> {
    /// Cell side in units of the radius. Wider cells hold more vertices,
    /// narrower ones have more vertices near an edge.
    const CELL_SIDE: f64 = 16.0;
    /// Reach of the search in units of the radius. The coordinates are below
    /// 2⁴⁶ radii, so one half covers the rounding of the cell coordinates.
    const REACH: f64 = 1.5;

    // A zero radius means that all vertices are at the origin, or so close to
    // it that one cell does for them.
    let radius = if radius == 0.0 { 1.0 } else { radius };
    let cell = |coordinate: T, shift: f64| {
        let scaled = <T as eunomia::NumericElement>::to_f64(coordinate) / radius;
        // Adding zero gives both zeros the same bits.
        (((scaled + shift) / CELL_SIDE).floor() + 0.0).to_bits()
    };

    // The vertices of a cell are linked through `next` in ascending order.
    let mut first_in_cell: HashMap<[u64; 2], usize> = HashMap::with_capacity(vertices.len());
    let mut next: Vec<Option<usize>> = vec![None; vertices.len()];
    for (i, v) in vertices.iter().enumerate().rev() {
        next[i] = first_in_cell.insert([cell(v.x, 0.0), cell(v.y, 0.0)], i);
    }

    let coincide = |v: &PslgVertex<T>, w: &PslgVertex<T>| {
        let (dx, dy) = (v.x - w.x, v.y - w.y);
        dx * dx + dy * dy < coin_tol || (dx == T::ZERO && dy == T::ZERO)
    };
    for (i, v) in vertices.iter().enumerate() {
        let columns = [cell(v.x, -REACH), cell(v.x, REACH)];
        let rows = [cell(v.y, -REACH), cell(v.y, REACH)];
        let mut partner: Option<usize> = None;
        for &column in &columns[usize::from(columns[0] == columns[1])..] {
            for &row in &rows[usize::from(rows[0] == rows[1])..] {
                let mut candidate = first_in_cell.get(&[column, row]).copied();
                while let Some(j) = candidate {
                    if j > i && coincide(v, &vertices[j]) {
                        partner = Some(partner.map_or(j, |other| other.min(j)));
                        break;
                    }
                    candidate = next[j];
                }
            }
        }
        if let Some(j) = partner {
            return Some((i, j));
        }
    }
    None
}

/// Check segment endpoint ranges, duplicate segments, and intersections.
fn check_segment_topology<T: Scalar>(
    vertices: &[PslgVertex<T>],
    segments: &[PslgSegment],
) -> Result<(), PslgValidationError> {
    let n_vertices = vertices.len();

    // Phase 3: endpoint range and degeneracy.
    for (idx, seg) in segments.iter().copied().enumerate() {
        let sid = PslgSegmentId::from_usize(idx);
        if seg.start.idx() >= n_vertices || seg.end.idx() >= n_vertices {
            return Err(PslgValidationError::SegmentVertexOutOfRange {
                segment: sid,
                start: seg.start,
                end: seg.end,
                vertex_count: n_vertices,
            });
        }
        if seg.is_degenerate() {
            return Err(PslgValidationError::DegenerateSegment {
                segment: sid,
                vertex: seg.start,
            });
        }
    }

    // Phase 4: duplicate segments.
    let mut seen: HashMap<(PslgVertexId, PslgVertexId), PslgSegmentId> =
        HashMap::with_capacity(segments.len());
    for (idx, seg) in segments.iter().copied().enumerate() {
        let sid = PslgSegmentId::from_usize(idx);
        let key = seg.canonical();
        if let Some(first) = seen.insert(key, sid) {
            return Err(PslgValidationError::DuplicateSegment {
                first,
                second: sid,
                a: key.0,
                b: key.1,
            });
        }
    }

    // Phase 5: intersecting segments.
    match find_illegal_pair(vertices, segments) {
        Some((first, second)) => Err(PslgValidationError::IntersectingSegments {
            first: PslgSegmentId::from_usize(first),
            second: PslgSegmentId::from_usize(second),
        }),
        None => Ok(()),
    }
}

impl<T: Scalar> Pslg<T> {
    /// Validate PSLG topological constraints.
    ///
    /// Checks:
    /// - All vertex and hole-seed coordinates are finite.
    /// - Segment endpoint indices are in range.
    /// - No degenerate segments.
    /// - No duplicate segments.
    /// - No two segments share a point other than a common endpoint.
    ///
    /// A vertex on the interior of a segment is valid as long as no segment
    /// ends there. The CDT splits the segment at such a vertex.
    ///
    /// Takes expected `O(n)` time for `n` vertices and `O(s log s)` for `s`
    /// segments. If several pairs are at fault, the error names one of them.
    ///
    /// # Errors
    ///
    /// Returns [`PslgValidationError::NonFiniteVertex`] for NaN or infinite
    /// vertex or hole-seed coordinates,
    /// [`PslgValidationError::CoincidentVertices`] for distinct vertices that
    /// collapse within tolerance, and the corresponding segment validation
    /// variants for out-of-range endpoints, degenerate segments, duplicate
    /// segments, or intersecting constraints.
    pub fn validate(&self) -> Result<(), PslgValidationError> {
        check_vertex_positions(&self.vertices, &self.holes)?;
        check_segment_topology(&self.vertices, &self.segments)
    }
}
