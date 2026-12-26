//! Rounded cube (filleted box) primitive.

use eunomia::FloatElement;
use std::f64::consts::FRAC_PI_2;

use super::rings::closed_gap;
use super::{require_positive, PrimitiveError, PrimitiveMesh};
use crate::domain::core::index::{RegionId, VertexId};
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;

/// Builds a box with cylindrical edge fillets and spherical corner octants.
///
/// The box occupies the region
/// `[origin.x, origin.x + width] × [origin.y, origin.y + height] × [origin.z, origin.z + depth]`.
/// Every edge is replaced by a quarter-cylinder of radius `corner_radius`
/// and every corner by a sphere octant of the same radius.
///
/// ## Geometry decomposition
///
/// | Region type | Count | Faces each |
/// |-------------|-------|-----------|
/// | Flat face panels (rectangular) | 6 | 2 |
/// | Quarter-cylinder edge strips | 12 | `2 × cs` |
/// | Sphere octant corners | 8 | `2 × cs² − cs` |
///
/// where `cs = corner_segments`. The octants hold all vertices; the strips and
/// the panels join them.
///
/// At the largest radius the box has no straight edges left along its shortest
/// side, and the octants at the two ends of these edges share the vertices on
/// their common border. The strips along the edges and the panels they bound
/// are then left out: a slab has a rounded rim, a square rod round ends, and a
/// cube is a sphere. The same goes for edges shorter than the weld distance of
/// the mesh.
///
/// ## Validation
///
/// - `corner_radius ≤ min(width, height, depth) / 2`
/// - `corner_segments ≥ 1`
/// - All dimensions > 0
///
/// ## Output
///
/// - All faces tagged `RegionId(1)`
/// - `signed_volume ≈ a·b·c + 2r·(ab + bc + ca) + π·r²·(a + b + c) + 4π·r³/3`
///   for the straight edges `a = width − 2r`, `b = height − 2r` and
///   `c = depth − 2r` (Steiner's formula)
#[derive(Clone, Debug)]
pub struct RoundedCube {
    /// Corner of the bounding box (minimum x, y, z).
    pub origin: Point3r,
    /// Extent along +X (mm).
    pub width: f64,
    /// Extent along +Y (mm).
    pub height: f64,
    /// Extent along +Z (mm).
    pub depth: f64,
    /// Fillet radius (mm). Must be ≤ `min(w, h, d) / 2`.
    pub corner_radius: f64,
    /// Angular segments per quarter-turn of the fillets (≥ 1).
    pub corner_segments: usize,
}

impl Default for RoundedCube {
    fn default() -> Self {
        Self {
            origin: Point3r::origin(),
            width: 2.0,
            height: 2.0,
            depth: 2.0,
            corner_radius: 0.2,
            corner_segments: 4,
        }
    }
}

impl PrimitiveMesh for RoundedCube {
    fn build(&self) -> Result<IndexedMesh, PrimitiveError> {
        build(self)
    }
}

/// The octants on the upper side of each axis have its bit set.
const X: usize = 1;
const Y: usize = 2;
const Z: usize = 4;

/// The vertices of the eight corner octants.
///
/// An octant is a grid over the angle `u` from the X axis and the angle `v`
/// from the XY plane, both from 0 to a quarter turn in equal steps. The row
/// `u = 0` is one point, repeated.
struct Octants {
    /// Vertices along one side of the grid.
    side: usize,
    vertices: Vec<VertexId>,
}

impl Octants {
    fn index(&self, octant: usize, iu: usize, iv: usize) -> usize {
        (octant * self.side + iu) * self.side + iv
    }

    fn vertex(&self, octant: usize, iu: usize, iv: usize) -> VertexId {
        self.vertices[self.index(octant, iu, iv)]
    }
}

/// Extent of the box along one axis.
#[derive(Clone, Copy)]
struct Extent {
    low: f64,
    size: f64,
    /// The bit of the axis if the edges along it have no straight part.
    joined: usize,
}

/// Add the vertices of all octants. Where a pair of them has no edge between
/// them, the border they share belongs to the lower one.
fn add_octants(
    mesh: &mut IndexedMesh,
    extents: [Extent; 3],
    r: f64,
    cs: usize,
) -> Result<Octants, PrimitiveError> {
    let too_many = || {
        PrimitiveError::InvalidParam(format!(
            "corner_segments ({cs}) exceed the addressable range"
        ))
    };
    let side = cs.checked_add(1).ok_or_else(too_many)?;
    let count = side
        .checked_mul(side)
        .and_then(|grid| grid.checked_mul(8))
        .ok_or_else(too_many)?;
    let mut octants = Octants {
        side,
        vertices: Vec::with_capacity(count),
    };

    // Cosine and sine of each step, exact at both ends of the quarter turn.
    let mut steps: Vec<(f64, f64)> = (0..side)
        .map(|k| {
            let (sin, cos) = (f64::from_count(k) / f64::from_count(cs) * FRAC_PI_2).sin_cos();
            (cos, sin)
        })
        .collect();
    steps[cs] = (0.0, 1.0);

    for octant in 0..8 {
        for (iu, &(cu, su)) in steps.iter().enumerate() {
            for (iv, &(cv, sv)) in steps.iter().enumerate() {
                // The direction from the centre of the octant, without signs.
                let direction = [cu, su * cv, su * sv];
                let mut owner = octant;
                for (component, extent) in direction.iter().zip(&extents) {
                    if *component == 0.0 {
                        owner &= !extent.joined;
                    }
                }
                let first = octants.index(owner, iu, if iu == 0 { 0 } else { iv });
                let vertex = if first < octants.vertices.len() {
                    octants.vertices[first]
                } else {
                    let mut position = [0.0; 3];
                    let mut normal = [0.0; 3];
                    for (axis, Extent { low, size, joined }) in extents.into_iter().enumerate() {
                        let component = direction[axis];
                        let is_upper = octant & (1 << axis) != 0;
                        // Measured from the faces, which are thus where the
                        // caller put them.
                        position[axis] = if joined != 0 && component == 0.0 {
                            low + size / 2.0
                        } else if is_upper {
                            low + size - r * (1.0 - component)
                        } else {
                            low + r * (1.0 - component)
                        };
                        normal[axis] = if is_upper { component } else { -component };
                    }
                    let [x, y, z] = position;
                    let [nx, ny, nz] = normal;
                    mesh.add_vertex_unique_deferred(
                        Point3r::new(x, y, z),
                        Vector3r::new(nx, ny, nz),
                    )
                };
                octants.vertices.push(vertex);
            }
        }
    }
    Ok(octants)
}

/// Add two triangles for a quad that is counter-clockwise seen from outside.
fn add_quad(mesh: &mut IndexedMesh, [a, b, c, d]: [VertexId; 4], region: RegionId) {
    mesh.add_face_with_region(a, b, c, region);
    mesh.add_face_with_region(a, c, d, region);
}

/// Add the faces of the six flat panels, except those without area.
fn add_panels(mesh: &mut IndexedMesh, octants: &Octants, joined: usize, region: RegionId) {
    let last = octants.side - 1;
    // The corners of a panel are the poles of four octants. The axes it extends
    // along are those in which its first and third corners differ.
    for (corners, iu, iv) in [
        ([0, Z, Y | Z, Y], 0, 0),
        ([X | Z, X, X | Y, X | Y | Z], 0, 0),
        ([Z, 0, X, X | Z], last, 0),
        ([Y, Y | Z, X | Y | Z, X | Y], last, 0),
        ([0, Y, X | Y, X], last, last),
        ([X | Z, X | Y | Z, Y | Z, Z], last, last),
    ] {
        if (corners[0] ^ corners[2]) & joined == 0 {
            add_quad(
                mesh,
                corners.map(|octant| octants.vertex(octant, iu, iv)),
                region,
            );
        }
    }
}

/// Add the twelve quarter-cylinder strips, except those without length.
fn add_strips(mesh: &mut IndexedMesh, octants: &Octants, joined: usize, region: RegionId) {
    let last = octants.side - 1;
    // An edge joins the borders of two octants that differ in one axis. The
    // others tell the four edges along it apart. The steps of a border are taken
    // such that they run counter-clockwise about the axis in the octant above
    // all three, and hence in every other octant.
    for (axis, others) in [(Z, [X, Y]), (X, [Y, Z]), (Y, [Z, X])] {
        if joined & axis != 0 {
            continue;
        }
        for edge in [0, others[0], others[1], others[0] | others[1]] {
            let is_forward = (edge & others[0] != 0) == (edge & others[1] != 0);
            let border = |octant: usize, k: usize| match axis {
                X => octants.vertex(octant, last, k),
                Y => octants.vertex(octant, last - k, last),
                _ => octants.vertex(octant, k, 0),
            };
            for k in 0..last {
                let (from, to) = if is_forward { (k, k + 1) } else { (k + 1, k) };
                let mut quad = [
                    border(edge, from),
                    border(edge, to),
                    border(edge | axis, to),
                    border(edge | axis, from),
                ];
                // The diagonal starts at the lower end of an edge along Z, and
                // at the upper end of the others.
                quad.rotate_left(usize::from(axis != Z));
                add_quad(mesh, quad, region);
            }
        }
    }
}

/// Add the faces of the eight corner octants.
fn add_corners(mesh: &mut IndexedMesh, octants: &Octants, region: RegionId) {
    let cs = octants.side - 1;
    for octant in 0..8_usize {
        // Every reflected axis turns the grid over.
        let is_upright = octant.count_ones() % 2 == 1;
        for iu in 0..cs {
            for iv in 0..cs {
                let v00 = octants.vertex(octant, iu, iv);
                let v10 = octants.vertex(octant, iu + 1, iv);
                let v11 = octants.vertex(octant, iu + 1, iv + 1);
                let v01 = octants.vertex(octant, iu, iv + 1);
                let [second, fourth] = if is_upright { [v10, v01] } else { [v01, v10] };
                if iu > 0 {
                    add_quad(mesh, [v00, second, v11, fourth], region);
                } else if is_upright {
                    mesh.add_face_with_region(v00, v10, v11, region);
                } else {
                    mesh.add_face_with_region(v00, v11, v10, region);
                }
            }
        }
    }
}

fn build(rc: &RoundedCube) -> Result<IndexedMesh, PrimitiveError> {
    let (w, h, d) = (rc.width, rc.height, rc.depth);
    let r = rc.corner_radius;
    let cs = rc.corner_segments;

    require_positive("width", w)?;
    require_positive("height", h)?;
    require_positive("depth", d)?;
    require_positive("corner_radius", r)?;
    if !rc.origin.coords().norm().is_finite() {
        return Err(PrimitiveError::InvalidParam(format!(
            "origin must be finite, got {:?}",
            rc.origin
        )));
    }
    if r > w / 2.0 || r > h / 2.0 || r > d / 2.0 {
        return Err(PrimitiveError::InvalidParam(format!(
            "corner_radius must be in (0, min(w,h,d)/2] = (0, {}], got {r}",
            w.min(h).min(d) / 2.0
        )));
    }
    if cs < 1 {
        return Err(PrimitiveError::InvalidParam(
            "corner_segments must be ≥ 1".into(),
        ));
    }

    let region = RegionId::new(1);
    let mut mesh = IndexedMesh::new();

    let extents = [
        (rc.origin.x, w, X),
        (rc.origin.y, h, Y),
        (rc.origin.z, d, Z),
    ]
    .map(|(low, size, bit)| Extent {
        low,
        size,
        joined: if size - 2.0 * r <= closed_gap(&mesh, size) {
            bit
        } else {
            0
        },
    });
    let joined = extents.iter().fold(0, |bits, extent| bits | extent.joined);

    let octants = add_octants(&mut mesh, extents, r, cs)?;
    add_panels(&mut mesh, &octants, joined, region);
    add_strips(&mut mesh, &octants, joined, region);
    add_corners(&mut mesh, &octants, region);

    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::watertight::check::check_watertight;
    use crate::infrastructure::storage::edge_store::EdgeStore;

    #[test]
    fn rounded_cube_is_watertight() {
        let mesh = RoundedCube::default().build().unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(
            report.is_watertight,
            "rounded_cube must be watertight: {report:?}"
        );
        assert_eq!(report.euler_characteristic, Some(2));
    }

    #[test]
    fn rounded_cube_volume_positive() {
        let mesh = RoundedCube {
            width: 4.0,
            height: 3.0,
            depth: 2.0,
            corner_radius: 0.3,
            corner_segments: 6,
            ..RoundedCube::default()
        }
        .build()
        .unwrap();
        let edges = EdgeStore::from_face_store(&mesh.faces);
        let report = check_watertight(&mesh.vertices, &mesh.faces, &edges);
        assert!(report.is_watertight);
        assert!(report.signed_volume > 0.0);
        // Volume must be less than bounding box
        assert!(report.signed_volume < 4.0 * 3.0 * 2.0);
    }

    #[test]
    fn rounded_cube_rejects_invalid_params() {
        assert!(RoundedCube {
            width: 0.0,
            ..RoundedCube::default()
        }
        .build()
        .is_err());
        assert!(RoundedCube {
            corner_radius: 0.0,
            ..RoundedCube::default()
        }
        .build()
        .is_err());
        // corner_radius > min(w,h,d)/2
        assert!(RoundedCube {
            corner_radius: 1.5,
            width: 2.0,
            height: 2.0,
            depth: 2.0,
            ..RoundedCube::default()
        }
        .build()
        .is_err());
        assert!(RoundedCube {
            corner_segments: 0,
            ..RoundedCube::default()
        }
        .build()
        .is_err());
    }
}
