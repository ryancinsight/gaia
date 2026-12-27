//! Booleans of solids whose faces should be coplanar and are so only up to the
//! rounding of their corners.
//!
//! Expected volumes are closed forms: boxes on an integer lattice, their volumes
//! by inclusion and exclusion, and for more than two of them the number of lattice
//! cells. The volumes are given in lattice units, so they do not depend on the
//! scale or motion that rounds the corners.

use gaia::application::csg::{csg_boolean, csg_boolean_nary, BooleanOp};
use gaia::domain::geometry::primitives::{Cube, PrimitiveMesh};
use gaia::domain::mesh::MeshBuilder;
use gaia::IndexedMesh;
use leto::geometry::Point3;

/// Origin and size.
type Block = ([u32; 3], [u32; 3]);

const OPS: [BooleanOp; 3] = [
    BooleanOp::Union,
    BooleanOp::Intersection,
    BooleanOp::Difference,
];

/// `origin + size` rounds for most of these, and differently for different blocks
/// that end in one plane.
const SCALES: [f64; 7] = [1.0, 0.1, 0.7, 3.3, 12.776, 1e-3, 1e3];

fn cube((origin, size): Block, scale: f64, offset: f64) -> IndexedMesh {
    let [x, y, z] = origin.map(|v| f64::from(v) * scale + offset);
    let [width, height, depth] = size.map(|v| f64::from(v) * scale);
    Cube {
        origin: Point3::new(x, y, z),
        width,
        height,
        depth,
    }
    .build()
    .expect("a cube of positive size")
}

/// A block after `motion`, with each corner rounded by itself.
fn moved((origin, size): Block, motion: impl Fn([f64; 3]) -> [f64; 3]) -> IndexedMesh {
    let mut mesh = MeshBuilder::<f64>::with_cell_size(1e-9);
    let corners: Vec<_> = (0..8)
        .map(|corner| {
            let along = [corner & 1, corner >> 1 & 1, corner >> 2];
            let [x, y, z] = motion([0, 1, 2].map(|k| f64::from(origin[k] + along[k] * size[k])));
            mesh.vertex_xyz(x, y, z)
        })
        .collect();
    for [a, b, c, d] in [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ] {
        mesh.triangle(corners[a], corners[b], corners[c]);
        mesh.triangle(corners[a], corners[c], corners[d]);
    }
    mesh.build()
}

fn volume((_, size): Block) -> u32 {
    size.iter().product()
}

/// Lengths that two blocks have in common along the axes, negative for a gap.
fn overlap(a: Block, b: Block) -> [i64; 3] {
    [0, 1, 2].map(|k| {
        let low = a.0[k].max(b.0[k]);
        let high = (a.0[k] + a.1[k]).min(b.0[k] + b.1[k]);
        i64::from(high) - i64::from(low)
    })
}

/// Volumes of the union, intersection and difference.
fn expected(a: Block, b: Block) -> [f64; 3] {
    let common: u32 = overlap(a, b)
        .into_iter()
        .map(|length| u32::try_from(length).unwrap_or(0))
        .product();
    [volume(a) + volume(b) - common, common, volume(a) - common].map(f64::from)
}

/// Check the three Booleans of two blocks, given their meshes and the volume of a
/// lattice cell. An empty result is an error.
fn check(a: Block, b: Block, meshes: &[IndexedMesh; 2], cell: f64, context: &str) {
    for (op, expected) in OPS.into_iter().zip(expected(a, b)) {
        let result = csg_boolean(op, &meshes[0], &meshes[1]);
        if expected == 0.0 {
            assert!(result.is_err(), "{op:?} of {a:?} and {b:?}, {context}");
            continue;
        }
        let mut mesh =
            result.unwrap_or_else(|error| panic!("{op:?} of {a:?} and {b:?}, {context}: {error}"));
        let got = mesh.signed_volume() / cell;
        assert!(
            (got - expected).abs() <= 1e-9 * expected,
            "{op:?} of {a:?} and {b:?}, {context}: {got}, not {expected}"
        );
        assert!(mesh.is_watertight(), "{op:?} of {a:?} and {b:?}, {context}");
    }
}

/// Xorshift, so that the blocks are the same everywhere.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        u32::try_from(self.0 % u64::from(bound)).expect("below a u32")
    }

    fn block(&mut self) -> Block {
        let origin = [0; 3].map(|_| self.below(6));
        (origin, [0; 3].map(|_| 1 + self.below(6)))
    }

    /// Two blocks that overlap or touch.
    fn pair(&mut self) -> [Block; 2] {
        loop {
            let pair = [self.block(), self.block()];
            if overlap(pair[0], pair[1]).iter().all(|&length| length >= 0) {
                return pair;
            }
        }
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.below(1 << 30)) / f64::from(1 << 30)
    }

    /// A rotation about a random axis by a random angle, as a matrix.
    fn rotation(&mut self) -> [[f64; 3]; 3] {
        let [w, x, y, z] = loop {
            let q = [0; 4].map(|_| 2.0 * self.unit() - 1.0);
            let length = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            if (0.1..=1.0).contains(&length) {
                break q.map(|v| v / length);
            }
        };
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }
}

/// The table of #425. The first union was 49.98, watertight, instead of 56.
#[test]
fn boxes_of_issue_425() {
    for (scale, a, b) in [
        (0.1, ([5, 5, 4], [2, 4, 5]), ([4, 5, 3], [3, 2, 6])),
        (3.3, ([1, 3, 3], [5, 4, 1]), ([4, 3, 1], [2, 5, 6])),
        (12.776, ([3, 1, 2], [4, 6, 3]), ([5, 1, 5], [4, 1, 5])),
        (0.7, ([1, 4, 2], [6, 3, 3]), ([2, 4, 4], [5, 2, 1])),
    ] {
        let meshes = [cube(a, scale, 0.0), cube(b, scale, 0.0)];
        check(a, b, &meshes, scale.powi(3), &format!("scale {scale}"));
    }
}

#[test]
fn boxes_have_closed_form_volumes_at_every_scale() {
    for scale in SCALES {
        let mut random = Random(425);
        for _ in 0..12 {
            let [a, b] = random.pair();
            let meshes = [cube(a, scale, 0.0), cube(b, scale, 0.0)];
            check(a, b, &meshes, scale.powi(3), &format!("scale {scale}"));
        }
    }
}

/// Blocks with a common part of an edge, a whole edge, or a corner. The union of the
/// first two, of #406, had volume 1.916667.
#[test]
fn boxes_that_touch_keep_their_volumes() {
    for (a, b) in [
        (([0, 0, 0], [1, 1, 1]), ([1, 1, 0], [1, 1, 1])),
        (([0, 0, 0], [2, 3, 5]), ([2, 3, 1], [4, 2, 2])),
        (([0, 0, 0], [2, 3, 5]), ([2, 3, 3], [4, 2, 4])),
        (([0, 0, 0], [1, 1, 1]), ([1, 1, 1], [1, 1, 1])),
    ] {
        for scale in SCALES {
            let meshes = [cube(a, scale, 0.0), cube(b, scale, 0.0)];
            check(a, b, &meshes, scale.powi(3), &format!("scale {scale}"));
        }
    }
}

/// Far from the origin the corners are rounded more, relative to the boxes.
#[test]
fn boxes_have_closed_form_volumes_away_from_the_origin() {
    // The intersection of the first two had 84 faces, along a diagonal, and was open.
    let mut pairs = vec![[([0, 1, 3], [5, 1, 1]), ([0, 0, 3], [2, 4, 1])]];
    let mut random = Random(4250);
    pairs.extend((0..12).map(|_| random.pair()));
    for [a, b] in pairs {
        let meshes = [cube(a, 0.1, 100.1), cube(b, 0.1, 100.1)];
        check(a, b, &meshes, 0.1_f64.powi(3), "at 100.1");
    }
}

/// After a rotation a face does not even hold its own four corners exactly.
#[test]
fn boxes_have_closed_form_volumes_after_any_rotation() {
    let mut random = Random(42500);
    let mut checked = 0;
    while checked < 24 {
        let [a, b] = random.pair();
        // One box inside the bounds of the other is taken for being inside it,
        // which is wrong for some rotated boxes (#292).
        let centred = |a: Block, b: Block| {
            [0, 1, 2].iter().all(|&k| {
                let centre = 2 * a.0[k] + a.1[k];
                (2 * b.0[k]..=2 * (b.0[k] + b.1[k])).contains(&centre)
            })
        };
        if centred(a, b) || centred(b, a) {
            continue;
        }
        checked += 1;
        let (matrix, scale) = (random.rotation(), 0.05 + 3.0 * random.unit());
        let shift = [0; 3].map(|_| 10.0 * random.unit());
        let motion = |p: [f64; 3]| {
            let p = p.map(|v| v * scale);
            [0, 1, 2]
                .map(|k| matrix[k][0] * p[0] + matrix[k][1] * p[1] + matrix[k][2] * p[2] + shift[k])
        };
        let meshes = [moved(a, motion), moved(b, motion)];
        check(
            a,
            b,
            &meshes,
            scale.powi(3),
            &format!("turned by {matrix:?}"),
        );
    }
}

/// Three blocks: a piece of a plane that two of them share can lie in the third, and
/// a corner of one block on the edge between two shared planes is in both.
/// The expected volume is the number of lattice cells in any of the blocks.
#[test]
fn a_shared_plane_may_run_through_a_third_box() {
    for blocks in [
        [
            ([4, 2, 5], [3, 6, 3]),
            ([5, 5, 2], [5, 1, 6]),
            ([3, 4, 4], [4, 6, 6]),
        ],
        [
            ([4, 4, 1], [4, 1, 4]),
            ([0, 0, 4], [4, 6, 5]),
            ([3, 4, 3], [6, 2, 5]),
        ],
        [
            ([2, 2, 5], [3, 3, 5]),
            ([1, 0, 4], [1, 5, 4]),
            ([1, 2, 3], [5, 4, 4]),
        ],
    ] {
        let holds = |(origin, size): Block, cell: [u32; 3]| {
            [0, 1, 2]
                .iter()
                .all(|&k| (origin[k]..origin[k] + size[k]).contains(&cell[k]))
        };
        let cells = (0..1728_u32)
            .map(|index| [index % 12, index / 12 % 12, index / 144])
            .filter(|&cell| blocks.iter().any(|&block| holds(block, cell)))
            .count();
        for scale in SCALES {
            let meshes = blocks.map(|block| cube(block, scale, 0.0));
            let mut union = csg_boolean_nary(BooleanOp::Union, &meshes).expect("a union");
            let got = union.signed_volume() / scale.powi(3);
            let expected = f64::from(u32::try_from(cells).expect("at most 1728"));
            assert!(
                (got - expected).abs() < 1e-9 * expected,
                "{blocks:?} at {scale}: {got}, not {expected}"
            );
            assert!(union.is_watertight());
        }
    }
}

/// The faces of the cube go through edges of the octahedron `|x| + |y| + |z| ≤ 1`,
/// of volume 4/3, and cut one of its eight equal parts off.
#[test]
fn a_solid_may_be_cut_along_its_edges() {
    for scale in SCALES {
        let mut octahedron = MeshBuilder::<f64>::with_cell_size(1e-9);
        let corners = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
        .map(|[x, y, z]: [f64; 3]| octahedron.vertex_xyz(x * scale, y * scale, z * scale));
        for [a, b, c] in [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ] {
            octahedron.triangle(corners[a], corners[b], corners[c]);
        }
        let octahedron = octahedron.build();
        let octant = cube(([0; 3], [2; 3]), scale, 0.0);
        let (whole, part) = (4.0 / 3.0, 1.0 / 6.0);
        for (op, expected) in OPS
            .into_iter()
            .zip([8.0 + whole - part, part, whole - part])
        {
            let result = csg_boolean(op, &octahedron, &octant).expect("a part of the octahedron");
            let got = result.signed_volume() / scale.powi(3);
            assert!(
                (got - expected).abs() < 1e-12,
                "{op:?} at {scale}: {got}, not {expected}"
            );
        }
    }
}

/// A plate much thinner than the box it stands on keeps its two planes.
#[test]
fn close_planes_stay_apart() {
    for scale in SCALES {
        let thickness = 1e-3;
        let plate = |bottom: f64| {
            moved(([1, 1, 0], [2, 2, 1]), |[x, y, z]| {
                [0.25 * x, 0.25 * y, bottom + thickness * z].map(|v| v * scale)
            })
        };
        let block = cube(([0; 3], [1; 3]), scale, 0.0);
        for (op, bottom, expected) in [
            (BooleanOp::Union, 1.0, 1.0 + 0.25 * thickness),
            (BooleanOp::Union, 1.0 + thickness, 1.0 + 0.25 * thickness),
            (BooleanOp::Intersection, 1.0 - thickness, 0.25 * thickness),
            (
                BooleanOp::Difference,
                1.0 - thickness,
                1.0 - 0.25 * thickness,
            ),
        ] {
            let result = csg_boolean(op, &block, &plate(bottom)).expect("a solid");
            let got = result.signed_volume() / scale.powi(3);
            assert!(
                (got - expected).abs() < 1e-12,
                "{op:?} with a plate at {bottom}, scale {scale}: {got}, not {expected}"
            );
        }
    }
}
