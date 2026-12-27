//! Booleans of solids of which one is in the bounding box of the other, or in it, and
//! of results that consist of several solids.
//!
//! The expected volumes that are no closed form are those of manifold3d for the same
//! meshes.

use gaia::application::csg::{csg_boolean, csg_boolean_nary, BooleanOp};
use gaia::domain::core::error::MeshError;
use gaia::domain::geometry::primitives::{Cube, Cylinder, PrimitiveMesh, UvSphere};
use gaia::domain::mesh::MeshBuilder;
use gaia::IndexedMesh;
use leto::geometry::Point3;

fn cube(corner: [f64; 3], size: f64) -> IndexedMesh {
    let [x, y, z] = corner;
    Cube {
        origin: Point3::new(x, y, z),
        width: size,
        height: size,
        depth: size,
    }
    .build()
    .expect("a cube")
}

fn sphere(centre: [f64; 3], radius: f64, segments: usize, stacks: usize) -> IndexedMesh {
    let [x, y, z] = centre;
    UvSphere {
        center: Point3::new(x, y, z),
        radius,
        segments,
        stacks,
    }
    .build()
    .expect("a sphere")
}

/// Volumes of the union, intersection and difference. Zero stands for an empty result.
fn check(a: &IndexedMesh, b: &IndexedMesh, expected: [f64; 3]) {
    let ops = [
        BooleanOp::Union,
        BooleanOp::Intersection,
        BooleanOp::Difference,
    ];
    for (op, expected) in ops.into_iter().zip(expected) {
        let result = csg_boolean(op, a, b);
        if expected == 0.0 {
            assert!(
                matches!(result, Err(MeshError::EmptyBooleanResult { .. })),
                "{op:?} should be empty"
            );
            continue;
        }
        let mut mesh = result.unwrap_or_else(|error| panic!("{op:?}: {error}"));
        let volume = mesh.signed_volume();
        assert!(
            (volume - expected).abs() < 1e-9 * expected,
            "{op:?}: {volume}, not {expected}"
        );
        assert!(mesh.is_watertight(), "{op:?}");
    }
}

/// The corners of the cube stick out of the sphere, whose bounds hold it. The
/// intersection was the whole cube and the difference an error (#292).
#[test]
fn a_cube_may_stick_out_of_a_sphere_that_bounds_it() {
    let (cube, sphere) = (cube([-1.0; 3], 2.0), sphere([0.0; 3], 1.3, 32, 16));
    check(
        &cube,
        &sphere,
        [
            9.935_532_564_718_6,
            7.120_373_439_787_9,
            0.879_626_560_212_1,
        ],
    );
}

/// The centre of the small cube is in the sphere, and one of its corners is not (#292).
#[test]
fn a_small_cube_may_stick_out_of_a_sphere() {
    let (sphere, cube) = (sphere([0.0; 3], 1.0, 32, 16), cube([0.2; 3], 0.6));
    check(
        &sphere,
        &cube,
        [
            4.188_680_298_732_0,
            0.149_261_442_053_9,
            3.972_680_298_732_0,
        ],
    );
}

/// A cube of size 2 turned by 30° about (1, 2, 3), and one of size 1.5 that is not
/// (#405).
#[test]
fn a_cube_may_stick_out_of_a_turned_one() {
    let (sin, cos) = 30.0_f64.to_radians().sin_cos();
    let axis = [1.0, 2.0, 3.0].map(|v: f64| v / 14.0_f64.sqrt());
    let turn = |p: [f64; 3]| {
        // Rodrigues' formula.
        let along = axis[0] * p[0] + axis[1] * p[1] + axis[2] * p[2];
        [0, 1, 2].map(|k| {
            let (next, last) = ((k + 1) % 3, (k + 2) % 3);
            let across = axis[next] * p[last] - axis[last] * p[next];
            p[k] * cos + across * sin + axis[k] * along * (1.0 - cos)
        })
    };
    let straight = cube([-1.0; 3], 2.0);
    let mut turned = MeshBuilder::<f64>::with_cell_size(1e-9);
    for face in straight.faces.iter() {
        let [a, b, c] = face.vertices.map(|vertex| {
            let p = straight.vertices.position(vertex);
            let [x, y, z] = turn([p.x, p.y, p.z]);
            turned.vertex_xyz(x, y, z)
        });
        turned.triangle(a, b, c);
    }
    let common = 3.355_677_537_917_2;
    check(
        &turned.build(),
        &cube([-0.75; 3], 1.5),
        [8.0 + 3.375 - common, common, 8.0 - common],
    );
}

/// A sphere in a cube leaves a cavity. The difference was the sphere, because the cube
/// has so few faces (#404).
#[test]
fn a_cube_without_a_sphere_in_it_is_hollow() {
    let outer = cube([-1.5; 3], 3.0);
    for (centre, radius) in [([0.0; 3], 1.25), ([0.5, 0.25, 0.0], 1.0)] {
        let inner = sphere(centre, radius, 48, 32);
        let volume = inner.signed_volume();
        check(&outer, &inner, [27.0, volume, 27.0 - volume]);
        check(&inner, &outer, [27.0, volume, 0.0]);
    }
}

/// The cube was dropped, for having fewer than a twentieth of the faces of the sphere
/// (#296). The second one is a cavity, and its faces look inward.
#[test]
fn a_body_with_few_faces_is_kept() {
    let sphere = UvSphere::default().build().expect("a sphere");
    let volume = sphere.signed_volume();
    assert_eq!(sphere.face_count(), 960);

    let apart = cube([3.0; 3], 1.0);
    check(&sphere, &apart, [volume + 1.0, 0.0, volume]);
    let within = cube([-0.4; 3], 0.8);
    check(&sphere, &within, [volume, 0.512, volume - 0.512]);

    let mut union = csg_boolean_nary(BooleanOp::Union, &[sphere, apart, cube([5.0; 3], 0.01)])
        .expect("three bodies");
    assert!((union.signed_volume() - (volume + 1.0 + 1e-6)).abs() < 1e-12);
    assert!(union.is_watertight());
}

/// A cube that shares an edge with a prism of many sides, or touches it in the middle of
/// a face, is a body of its own. With 256 sides, the next corner of the prism is 3e-4
/// from the face of the cube, and was taken to lie on its edge.
#[test]
fn a_cube_that_touches_a_fine_cylinder_is_kept() {
    for segments in [64, 256] {
        let cylinder = Cylinder {
            base_center: Point3::new(0.0, 0.0, 0.0),
            radius: 1.0,
            height: 1.0,
            segments,
        }
        .build()
        .expect("a cylinder");
        let volume = cylinder.signed_volume();
        for corner in [[1.0, 0.0, 0.0], [1.0, 0.0, -0.5], [1.0, 1.0, 0.0]] {
            let cube = cube(corner, 1.0);
            check(&cylinder, &cube, [volume + 1.0, 0.0, volume]);
            check(&cube, &cylinder, [volume + 1.0, 0.0, 1.0]);
        }
    }
}

/// Solids that have a face, an edge or a corner in common have no volume in common,
/// and nothing is left of a solid without itself. These were `NotWatertight` with a
/// count of 0 (#408).
#[test]
fn a_result_without_volume_is_reported_as_empty() {
    let base = cube([0.0; 3], 1.0);
    for corner in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0; 3]] {
        let touching = cube(corner, 1.0);
        check(&base, &touching, [2.0, 0.0, 1.0]);
        let meshes = [base.clone(), touching, cube([0.0; 3], 2.0)];
        let result = csg_boolean_nary(BooleanOp::Intersection, &meshes);
        assert!(matches!(result, Err(MeshError::EmptyBooleanResult { .. })));
    }
    check(&base, &base, [1.0, 1.0, 0.0]);
    let round = sphere([0.0; 3], 1.0, 32, 16);
    let volume = round.signed_volume();
    check(&round, &round, [volume, volume, 0.0]);
}

/// Two blocks whose sides are flush overlap by a slab, or one stops short of the end of
/// the other. A layer thicker than the distance of 1e-4 within which corners are welded
/// keeps its volume, whatever the length of its edges. The final weld went by their mean
/// length and closed it up, which gave a mesh without volume.
#[test]
fn a_layer_above_the_weld_distance_keeps_its_volume() {
    let block = |low: [f64; 3], high: [f64; 3]| {
        Cube {
            origin: Point3::new(low[0], low[1], low[2]),
            width: high[0] - low[0],
            height: high[1] - low[1],
            depth: high[2] - low[2],
        }
        .build()
        .expect("a block")
    };
    for thickness in [
        1.05e-4, 1.1e-4, 1.2e-4, 1.35e-4, 1.5e-4, 1.8e-4, 2.2e-4, 3e-4, 5e-4, 1e-3, 3e-3, 1e-2,
    ] {
        for size in [[2.0, 2.0, 2.0], [1.13, 2.71, 1.92], [2.4, 1.3, 2.9]] {
            for axis in 0..3 {
                let start = size[axis] - thickness;
                let (mut low, mut high, mut short) = ([0.0; 3], size, size);
                low[axis] = start;
                high[axis] += 1.0;
                short[axis] = start;
                let (a, b) = (block([0.0; 3], size), block(low, high));
                let whole: f64 = size.iter().product();
                let slab = whole / size[axis] * thickness;
                let next = whole / size[axis] * (1.0 + thickness);
                check(&a, &b, [whole + next - slab, slab, whole - slab]);
                check(&b, &a, [whole + next - slab, slab, next - slab]);
                let short = block([0.0; 3], short);
                check(&a, &short, [whole, whole - slab, slab]);

                // The same without flush sides.
                for (at, &length) in size.iter().enumerate().filter(|&(at, _)| at != axis) {
                    low[at] = 0.2 * length;
                    high[at] = 0.7 * length;
                }
                let inner = csg_boolean(BooleanOp::Intersection, &a, &block(low, high));
                let volume = inner.expect("a slab").signed_volume();
                // Crossings with a diagonal may weld to a corner next to them.
                assert!(
                    (volume - 0.25 * slab).abs() < 1e-4 * slab,
                    "{volume} at {thickness}"
                );
            }
        }
    }
}

/// The tool of #407, 1.2e-4 thick, goes through the block. What it has in common with
/// the block, and what sticks out, keep their volumes.
#[test]
fn a_thin_tool_through_a_block_keeps_its_volume() {
    let half = 2.0_f64.powi(-14);
    let tool = Cube {
        origin: Point3::new(0.5, -0.5, 1.0 - half),
        width: 1.0,
        height: 3.0,
        depth: 2.0 * half,
    }
    .build()
    .expect("a plate");
    let slab = 4.0 * half;
    check(
        &cube([0.0; 3], 2.0),
        &tool,
        [8.0 + 0.5 * slab, slab, 8.0 - slab],
    );
}

/// A part of the result thinner than the weld distance is lost, but the result is not
/// empty. Without the overlap it is.
#[test]
fn a_part_that_was_lost_is_not_reported_as_empty() {
    let half = 2.0_f64.powi(-16);
    let tool = |bottom: f64, top: f64| {
        Cube {
            origin: Point3::new(0.5, -0.5, bottom),
            width: 1.0,
            height: 3.0,
            depth: top - bottom,
        }
        .build()
        .expect("a plate")
    };
    let block = cube([0.0; 3], 2.0);
    let inside = csg_boolean(
        BooleanOp::Intersection,
        &block,
        &tool(1.0 - half, 1.0 + half),
    );
    match inside {
        Ok(slab) => assert!((slab.signed_volume() - 4.0 * half).abs() < 1e-9),
        Err(error) => assert!(matches!(error, MeshError::NotWatertight { count: 0 })),
    }
    let on_top = csg_boolean(BooleanOp::Intersection, &block, &tool(2.0, 2.5));
    assert!(matches!(on_top, Err(MeshError::EmptyBooleanResult { .. })));

    // A cube smaller than the weld distance, across a face of the block and next to it.
    let speck = |x: f64| csg_boolean(BooleanOp::Intersection, &block, &cube([x, 1.0, 1.0], 5e-5));
    match speck(2.0 - 2e-5) {
        Ok(mesh) => assert!((mesh.signed_volume() - 2e-5 * 25e-10).abs() < 1e-15),
        Err(error) => assert!(matches!(error, MeshError::NotWatertight { count: 0 })),
    }
    let error = speck(2.1).err();
    assert!(matches!(error, Some(MeshError::EmptyBooleanResult { .. })));

    // Blocks that overlap by less than the weld distance, with corners in common once
    // welded and without.
    for (y, size) in [(0.0, 2.0), (0.5, 1.0)] {
        let behind = |x| cube([x, y, y], size);
        let overlapping = csg_boolean(BooleanOp::Intersection, &block, &behind(2.0 - 1e-5));
        match overlapping {
            Ok(slab) => assert!((slab.signed_volume() - 1e-5 * size * size).abs() < 1e-9),
            Err(error) => assert!(matches!(error, MeshError::NotWatertight { count: 0 })),
        }
        let touching = csg_boolean(BooleanOp::Intersection, &block, &behind(2.0));
        assert!(matches!(
            touching,
            Err(MeshError::EmptyBooleanResult { .. })
        ));
    }
}
