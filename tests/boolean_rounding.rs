//! Booleans of solids whose faces should be coplanar and are so only up to the
//! rounding of their corners.
//!
//! Expected volumes are closed forms: boxes on an integer lattice, their volumes
//! by inclusion and exclusion, and for more than two of them the number of lattice
//! cells. The volumes are given in lattice units, so they do not depend on the
//! scale or motion that rounds the corners.

use gaia::application::csg::{csg_boolean, csg_boolean_nary, BooleanOp};
use gaia::domain::core::error::MeshError;
use gaia::domain::geometry::primitives::{Cube, Cylinder, PrimitiveMesh};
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
/// lattice cell. An empty result is an error that says so.
fn check(a: Block, b: Block, meshes: &[IndexedMesh; 2], cell: f64, context: &str) {
    for (op, expected) in OPS.into_iter().zip(expected(a, b)) {
        let result = csg_boolean(op, &meshes[0], &meshes[1]);
        if expected == 0.0 {
            assert!(
                matches!(result, Err(MeshError::EmptyBooleanResult { .. })),
                "{op:?} of {a:?} and {b:?}, {context}: {:?}",
                result.err()
            );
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
    for _ in 0..48 {
        let [a, b] = random.pair();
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

/// A cylinder about a vertical axis, and its base.
#[derive(Clone, Copy, Debug)]
struct Column {
    centre: [f64; 2],
    radius: f64,
    segments: u32,
}

impl Column {
    fn mesh(self, bottom: f64, height: f64) -> IndexedMesh {
        Cylinder {
            base_center: Point3::new(self.centre[0], bottom, self.centre[1]),
            radius: self.radius,
            height,
            segments: usize::try_from(self.segments).expect("few segments"),
        }
        .build()
        .expect("a cylinder")
    }

    fn base(self) -> Vec<[f64; 2]> {
        (0..self.segments)
            .map(|index| {
                let turn = f64::from(index) / f64::from(self.segments);
                let (sin, cos) = (std::f64::consts::TAU * turn).sin_cos();
                [
                    self.centre[0] + self.radius * cos,
                    self.centre[1] + self.radius * sin,
                ]
            })
            .collect()
    }
}

fn area(polygon: &[[f64; 2]]) -> f64 {
    let next = polygon.iter().cycle().skip(1);
    let doubled: f64 = polygon
        .iter()
        .zip(next)
        .map(|(p, q)| p[0] * q[1] - p[1] * q[0])
        .sum();
    0.5 * doubled
}

/// What a polygon has in common with a convex one, both counterclockwise, by clipping
/// at each side (Sutherland and Hodgman 1974).
fn clipped(mut polygon: Vec<[f64; 2]>, by: &[[f64; 2]]) -> Vec<[f64; 2]> {
    for (from, to) in by.iter().zip(by.iter().cycle().skip(1)) {
        let depth = |p: [f64; 2]| {
            (to[0] - from[0]) * (p[1] - from[1]) - (to[1] - from[1]) * (p[0] - from[0])
        };
        let mut inside = Vec::new();
        for (&p, &q) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            let (at_p, at_q) = (depth(p), depth(q));
            if at_p >= 0.0 {
                inside.push(p);
            }
            if (at_p > 0.0 && at_q < 0.0) || (at_p < 0.0 && at_q > 0.0) {
                let part = at_p / (at_p - at_q);
                inside.push([p[0] + part * (q[0] - p[0]), p[1] + part * (q[1] - p[1])]);
            }
        }
        polygon = inside;
    }
    polygon
}

/// Check the Booleans of two upright prisms of one height, given their bases.
///
/// Where the outlines cross within `1e-4` of a corner, the crossing is welded to the
/// corner (#407), which moves less than `1e-6` of the area. Outside of that the areas
/// are right up to rounding.
fn check_prisms(meshes: &[IndexedMesh; 2], bases: [Vec<[f64; 2]>; 2], height: f64, context: &str) {
    let areas = bases.each_ref().map(|base| area(base));
    let [base, by] = bases;
    let common = area(&clipped(base, &by));
    let expected = [areas[0] + areas[1] - common, common, areas[0] - common];
    for (op, expected) in OPS.into_iter().zip(expected) {
        let mut mesh = csg_boolean(op, &meshes[0], &meshes[1])
            .unwrap_or_else(|error| panic!("{op:?} of {context}: {error}"));
        let got = mesh.signed_volume() / height;
        assert!(
            (got - expected).abs() < 1e-6,
            "{op:?} of {context}: {got}, not {expected}"
        );
        assert!(mesh.is_watertight(), "{op:?} of {context}");
    }
}

/// The caps of a cylinder and the faces of a box are in the same two planes, and the
/// upper one of the box is off by one unit in the last place. The centre of the box is
/// in the cylinder, one of its corners is not.
#[test]
fn a_box_may_stick_out_of_a_cylinder_of_its_height() {
    let column = Column {
        centre: [0.0; 2],
        radius: 1.0,
        segments: 64,
    };
    let square = vec![[-0.1, -0.1], [0.9, -0.1], [0.9, 0.9], [-0.1, 0.9]];
    for height in [0.3, 0.1 + 0.2] {
        let block = Cube {
            origin: Point3::new(-0.1, 0.0, -0.1),
            width: 1.0,
            height,
            depth: 1.0,
        }
        .build()
        .expect("a box");
        let round = column.mesh(0.0, 0.3);
        let context = format!("a cylinder and a box of height {height}");
        let bases = [column.base(), square.clone()];
        check_prisms(&[round.clone(), block.clone()], bases, 0.3, &context);
        let bases = [square.clone(), column.base()];
        check_prisms(&[block, round], bases, 0.3, &context);
    }
}

/// Both caps are lower or higher by a few units in the last place of the largest
/// coordinate, up to the bound that is taken for rounding.
#[test]
fn cylinders_with_flush_caps_may_be_displaced_by_rounding() {
    let column = |centre, radius| Column {
        centre,
        radius,
        segments: 32,
    };
    let round = column([0.0; 2], 1.0);
    for column in [
        column([0.45, -0.3], 0.5),
        column([0.7, 0.55], 1.0),
        column([1.4, 0.3], 2.0),
    ] {
        let largest =
            1.0_f64.max(column.centre[0].abs().max(column.centre[1].abs()) + column.radius);
        for roundings in [0.0, 1.0, 2.0, 8.0, 64.0] {
            for side in [-1.0, 1.0] {
                let shift = side * roundings * f64::EPSILON * largest;
                check_prisms(
                    &[round.mesh(0.0, 1.0), column.mesh(shift, 1.0)],
                    [round.base(), column.base()],
                    1.0,
                    &format!("a cylinder and {column:?} displaced by {roundings} of {side}"),
                );
            }
        }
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

/// Two blocks whose planes are apart by a number of roundings, on either side of the
/// bound for one plane and beyond. That moves the volumes by nothing that shows, but
/// some faces of a plane were taken for shared and others not: the first intersection
/// was 0.8026 at 160.
#[test]
fn planes_near_the_bound_are_shared_or_not_as_a_whole() {
    let mut pairs = vec![
        [([3, 5, 4], [3, 1, 1]), ([5, 5, 4], [1, 5, 3])],
        [([4, 4, 2], [2, 1, 5]), ([4, 4, 1], [3, 2, 6])],
    ];
    let mut random = Random(160);
    pairs.extend((0..10).map(|_| random.pair()));
    let [first, second] = [[1, 0, 0], [0, 1, 1]];
    for [a, b] in pairs {
        // A common edge or corner becomes a gap or a thin overlap.
        if overlap(a, b).iter().filter(|&&length| length == 0).count() > 1 {
            continue;
        }
        let largest = (0..3).fold(0, |largest: u32, k| {
            largest.max(a.0[k] + a.1[k]).max(b.0[k] + b.1[k])
        });
        for roundings in [60.0, 128.0, 160.0, 300.0, 1e3, 1e5, 1e7] {
            let gap = roundings * f64::EPSILON * f64::from(largest);
            for side in [-1.0, 1.0] {
                let near = moved(b, |p| {
                    [0, 1, 2].map(|k| {
                        let at_end = p[k] > f64::from(b.0[k]);
                        let shifts = if at_end { first[k] } else { second[k] };
                        p[k] + side * gap * f64::from(shifts)
                    })
                });
                let far = cube(a, 1.0, 0.0);
                for (op, expected) in OPS.into_iter().zip(expected(a, b)) {
                    let context = format!("{op:?} of {a:?} and {b:?}, {roundings} times {side}");
                    let got = match csg_boolean(op, &far, &near) {
                        Ok(mesh) => mesh.signed_volume(),
                        // A count of 0 tells of a part thinner than the weld distance.
                        Err(
                            MeshError::EmptyBooleanResult { .. }
                            | MeshError::NotWatertight { count: 0 },
                        ) => 0.0,
                        Err(error) => panic!("{context}: {error}"),
                    };
                    let bound = 1e-9 + 200.0 * gap;
                    assert!(
                        (got - expected).abs() < bound,
                        "{context}: {got}, not {expected}"
                    );
                }
            }
        }
    }
}

/// A block whose top has a corner next to its front edge, and with it a needle that is
/// 4e-12 wide or more. A smaller block has its front and its top in the same planes, or
/// stands on the top. The plane of a needle goes through any corner up to rounding if it
/// is turned about its long side, and made one plane of the front and the top.
#[test]
fn a_needle_at_an_edge_does_not_join_the_planes_there() {
    let corners = |low: [f64; 3], high: [f64; 3]| {
        [0, 1, 2, 3, 4, 5, 6, 7]
            .map(|i: usize| [0, 1, 2].map(|k| if i >> k & 1 == 1 { high[k] } else { low[k] }))
    };
    let sides = [
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 2, 3, 1],
    ];
    let block = |size: [f64; 3], width: f64| {
        let mut mesh = MeshBuilder::<f64>::with_cell_size(1e-15);
        let corner = corners([0.0; 3], size).map(|[x, y, z]| mesh.vertex_xyz(x, y, z));
        for [a, b, c, d] in sides {
            mesh.triangle(corner[a], corner[b], corner[c]);
            mesh.triangle(corner[a], corner[c], corner[d]);
        }
        let next_to_edge = mesh.vertex_xyz(0.5 * size[0], width, size[2]);
        for [a, b] in [[4, 5], [5, 7], [7, 6], [6, 4]] {
            mesh.triangle(corner[a], corner[b], next_to_edge);
        }
        mesh.build()
    };
    let small = |low: [f64; 3], size: [f64; 3]| {
        Cube {
            origin: Point3::new(low[0], low[1], low[2]),
            width: size[0],
            height: size[1],
            depth: size[2],
        }
        .build()
        .expect("a block")
    };
    let whole = [0.9, 0.75, 0.8];
    let volume = |size: [f64; 3]| size.iter().product::<f64>();
    for width in [4e-12, 6e-12, 1e-11, 4e-11, 1e-10] {
        let large = block(whole, width);
        for part in [[0.2, 0.15, 0.25], [0.05, 0.06, 0.04], [0.01, 0.012, 0.008]] {
            for x in [0.05, 0.2] {
                let within = small([x, 0.0, whole[2] - part[2]], part);
                let on_top = small([x, 0.0, whole[2]], part);
                for (op, other, expected) in [
                    (BooleanOp::Union, &within, volume(whole)),
                    (BooleanOp::Intersection, &within, volume(part)),
                    (BooleanOp::Difference, &within, volume(whole) - volume(part)),
                    (BooleanOp::Union, &on_top, volume(whole) + volume(part)),
                    (BooleanOp::Difference, &on_top, volume(whole)),
                ] {
                    let context = format!("{op:?} with a needle of {width}, {part:?} at {x}");
                    let mesh = csg_boolean(op, &large, other)
                        .unwrap_or_else(|error| panic!("{context}: {error}"));
                    let got = mesh.signed_volume();
                    assert!(
                        (got - expected).abs() < 1e-9,
                        "{context}: {got}, not {expected}"
                    );
                }
            }
        }
    }
}

/// Eight blocks, each with its top 60 roundings above that of the last one. Each top is
/// in one plane with the next, and the first is not with the last.
#[test]
fn a_chain_of_planes_is_one_plane() {
    let mut random = Random(8);
    for _ in 0..6 {
        let blocks: Vec<Block> = (0..8)
            .map(|index| {
                let [y, depth] = [random.below(3), 1 + random.below(3)];
                ([index, y, 0], [3, depth, 2])
            })
            .collect();
        let meshes: Vec<IndexedMesh> = (0..)
            .zip(&blocks)
            .map(|(index, &block)| {
                let rise = 60.0 * f64::EPSILON * 10.0 * f64::from(index);
                moved(block, |[x, y, z]| {
                    [x, y, if z > 0.0 { z + rise } else { z }]
                })
            })
            .collect();
        let columns: usize = (0..100_u32)
            .filter(|cell| {
                let (x, y) = (cell % 10, cell / 10);
                blocks.iter().any(|(origin, size)| {
                    (origin[0]..origin[0] + size[0]).contains(&x)
                        && (origin[1]..origin[1] + size[1]).contains(&y)
                })
            })
            .count();
        let expected = 2.0 * f64::from(u32::try_from(columns).expect("at most 100"));
        let mut union = csg_boolean_nary(BooleanOp::Union, &meshes).expect("a union");
        let got = union.signed_volume();
        assert!(
            (got - expected).abs() < 1e-9,
            "{blocks:?}: {got}, not {expected}"
        );
        assert!(union.is_watertight());
    }
}

/// Two prisms whose outlines cross next to their corners, where crossings of several
/// faces are within the weld distance of each other. This was an error for three open
/// edges. The volume is that of manifold3d, and the weld moves it by 1e-5 (#407).
#[test]
fn outlines_may_cross_next_to_their_corners() {
    let star = |centre: [f64; 2]| {
        let mut mesh = MeshBuilder::<f64>::with_cell_size(1e-9);
        let corners: Vec<[f64; 2]> = (0..24_u32)
            .map(|index| {
                let (sin, cos) = (f64::from(index) * std::f64::consts::PI / 12.0).sin_cos();
                let radius = if index % 2 == 0 { 1.0 } else { 0.8 };
                [centre[0] + radius * cos, centre[1] + radius * sin]
            })
            .collect();
        let mut at = |[x, y]: [f64; 2], z: f64| mesh.vertex_xyz(x / 3.0, y / 3.0, z / 3.0);
        let rings = [2.0, 4.0].map(|z| {
            let ring: Vec<_> = corners.iter().map(|&corner| at(corner, z)).collect();
            (at(centre, z), ring)
        });
        let [(low_centre, low), (high_centre, high)] = rings;
        for i in 0..24 {
            let j = (i + 1) % 24;
            mesh.triangle(low[i], low[j], high[j]);
            mesh.triangle(low[i], high[j], high[i]);
            mesh.triangle(low_centre, low[j], low[i]);
            mesh.triangle(high_centre, high[i], high[j]);
        }
        mesh.build()
    };
    let (a, b) = (
        star([0.172_444_428_054_100_82, -0.120_779_489_595_063_02]),
        star([-0.042_982_201_285_931_19, -0.073_209_978_078_087_6]),
    );
    let mut common = csg_boolean(BooleanOp::Intersection, &a, &b).expect("a solid");
    let got = common.signed_volume() * 27.0;
    assert!((got - 4.088_412_912_693_6).abs() < 1e-4, "volume {got}");
    assert!(common.is_watertight());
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
