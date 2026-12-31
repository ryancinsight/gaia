//! Continuation of the `boolean_rounding.rs` tests, split to keep each file under the size budget.

use super::*;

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
