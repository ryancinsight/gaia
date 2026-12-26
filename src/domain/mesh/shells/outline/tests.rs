use super::super::rays::Surface;
use super::super::{measured_shells, Shape};
use super::Outline;
use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::mesh::IndexedMesh;

const AXES: [[f64; 3]; 3] = [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]];

fn turned([x, y, z]: [f64; 3]) -> Point3r {
    let axes = AXES.map(Vector3r::from);
    Point3r::new(5.0, -3.0, 2.0) + axes[0] * x + axes[1] * y + axes[2] * z
}

/// The coordinates before turning.
fn turned_back(point: Point3r) -> [f64; 3] {
    let offset = point - Point3r::new(5.0, -3.0, 2.0);
    AXES.map(|axis| offset.dot(Vector3r::from(axis)))
}

/// A pin of radius 1 with 48 sides of two faces each, whose ends are divided
/// into rings. Faces of both ends take turns.
fn pin(length: f64) -> IndexedMesh<f64> {
    const SIDES: usize = 48;
    const RINGS: usize = 3;
    let mut mesh = IndexedMesh::new();
    let ends = [0.0, length].map(|z| {
        let centre = mesh.add_vertex_unique(turned([0.0, 0.0, z]), Vector3r::zeros());
        let rings: Vec<Vec<_>> = (1..=RINGS)
            .map(|ring| {
                let radius = ring as f64 / RINGS as f64;
                (0..SIDES)
                    .map(|side| {
                        let angle = side as f64 * std::f64::consts::TAU / SIDES as f64;
                        let corner = [radius * angle.cos(), radius * angle.sin(), z];
                        mesh.add_vertex_unique(turned(corner), Vector3r::zeros())
                    })
                    .collect()
            })
            .collect();
        (centre, rings)
    });
    for side in 0..SIDES {
        let next = (side + 1) % SIDES;
        let [(_, bottom), (_, top)] = &ends;
        let (bottom, top) = (&bottom[RINGS - 1], &top[RINGS - 1]);
        mesh.add_face(bottom[side], bottom[next], top[next]);
        mesh.add_face(bottom[side], top[next], top[side]);
        for ring in 0..RINGS {
            for (is_top, (centre, rings)) in ends.iter().enumerate() {
                let (from, to) = if is_top == 1 {
                    (side, next)
                } else {
                    (next, side)
                };
                if ring == 0 {
                    mesh.add_face(*centre, rings[0][from], rings[0][to]);
                } else {
                    let (inner, outer) = (&rings[ring - 1], &rings[ring]);
                    mesh.add_face(inner[from], outer[from], outer[to]);
                    mesh.add_face(inner[from], outer[to], inner[to]);
                }
            }
        }
    }
    mesh
}

fn with_outline(mesh: &IndexedMesh<f64>, check: impl Fn(&Surface<'_, f64>, &Outline, &Shape)) {
    let faces = mesh.faces.as_slice();
    let (shells, shapes) = measured_shells(&mesh.vertices, faces);
    let surface = Surface {
        vertices: &mesh.vertices,
        faces,
        agrees: &shells.agrees,
        members: shells.faces.get(0),
    };
    check(&surface, &Outline::of(&surface, &shapes[0]), &shapes[0]);
}

/// The box of a long rod is narrow in any position, and tells a point beside it
/// from one in it. A disc is as wide as it is long.
#[test]
fn the_box_is_turned_with_the_shell() {
    with_outline(&pin(100.0), |_, outline, shape| {
        assert!(
            (1.99..2.01).contains(&outline.width()),
            "{}",
            outline.width()
        );
        assert!(outline.holds(turned([0.5, 0.5, 90.0]), 0.0));
        let beside = turned([2.2, 0.0, 50.0]);
        assert!(shape.bounds.contains_point(&beside));
        assert!(!outline.holds(beside, 0.0) && outline.holds(beside, 2.0));
    });
    with_outline(&pin(0.01), |_, outline, _| {
        assert!(
            (1.99..2.01).contains(&outline.width()),
            "{}",
            outline.width()
        );
    });
}

/// The middle of both ends is among the first points for any length, although
/// the sides have larger faces, and all points are on the shell.
#[test]
fn both_ends_of_a_pin_are_landmarks() {
    for length in [0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0] {
        with_outline(&pin(length), |surface, outline, _| {
            let (landmarks, area) = outline.landmarks(surface);
            assert!((1..=12).contains(&landmarks.len()));
            for end in [0.0, length] {
                let is_middle = |point: &Point3r| {
                    let [x, y, z] = turned_back(*point);
                    x.hypot(y) < 0.4 && (z - end).abs() < 1e-9
                };
                assert!(landmarks.iter().any(is_middle), "{end} of {length}");
            }

            // A share of the points on each end that is about that of its area,
            // 1 / (2 + 2 length).
            let count = 200;
            let points: Vec<[f64; 3]> = outline
                .scatter(*surface, area, count)
                .map(turned_back)
                .collect();
            assert_eq!(points.len(), count);
            for end in [0.0, length] {
                let there = points.iter().filter(|[_, _, z]| (z - end).abs() < 1e-9);
                let expected = count as f64 / (2.0 + 2.0 * length);
                let found = there.count() as f64;
                assert!(
                    (found - expected).abs() <= 2.0 + 0.3 * expected,
                    "{found} of {expected} at {end} of {length}"
                );
            }
        });
    }
}

/// Shells without width or area have an outline too.
#[test]
fn flat_shells_have_an_outline() {
    let mut mesh = IndexedMesh::new();
    let ids = [0.0, 1.0, 3.0].map(|s| mesh.add_vertex_unique(turned([s, s, s]), Vector3r::zeros()));
    mesh.add_face(ids[0], ids[1], ids[2]);
    with_outline(&mesh, |surface, outline, _| {
        assert!(outline.width() < 1e-12);
        assert!(outline.holds(turned([2.0; 3]), 1e-12));
        let (_, area) = outline.landmarks(surface);
        assert!(outline
            .scatter(*surface, area, 10)
            .all(|point| outline.holds(point, 1e-12)));
    });
}
