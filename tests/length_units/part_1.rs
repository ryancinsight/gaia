//! Continuation of the `length_units.rs` tests, split to keep each file under the size budget.

use super::*;

/// Every way gaia makes a mesh from one mesh keeps the unit and the vertices.
#[test]
fn a_derived_mesh_keeps_the_unit() {
    for unit in [MM, METRE, INCH] {
        let grid = fine_grid(unit);
        assert_eq!(grid.length_unit(), unit);
        assert_eq!(grid.vertex_count(), 27);

        let mut boundary = grid.extract_boundary_mesh();
        // All but the vertex in the middle.
        assert_eq!(boundary.vertex_count(), 26);
        assert!(boundary.is_watertight());

        // A fragment below 5% of the faces of the rest is dropped, and what
        // is left is rebuilt.
        let mut largest = P2MeshConverter::convert_to_p2(&boundary);
        let triangle = [0.0, 1.0, 2.0].map(|x| {
            let far = unit.value_of(mm(5.0 + x));
            largest.add_vertex_pos(Point3r::new(far, x * x * far, 0.0))
        });
        largest.add_face(triangle[0], triangle[1], triangle[2]);
        assert_eq!(largest.retain_largest_component(), 1);
        assert_eq!(largest.face_count(), 4 * boundary.face_count());

        let soup = reconstruct_mesh(boundary.faces.as_slice(), &boundary.vertices);
        assert_eq!(soup.vertex_count(), 26);

        let turned = CsgNode::Transform {
            node: Box::new(CsgNode::Leaf(Box::new(boundary.clone()))),
            iso: Isometry3::identity(),
        }
        .evaluate()
        .unwrap();
        assert_eq!(turned.vertex_count(), 26);

        let derived = [
            grid.clone(),
            grid.empty_clone(),
            grid.empty_clone_with_capacity(1, 1),
            HexToTetConverter::convert(&grid),
            P2MeshConverter::convert_to_p2(&grid),
            csg_boolean_nary(BooleanOp::Union, std::slice::from_ref(&boundary)).unwrap(),
            boundary,
            largest,
            soup,
            turned,
        ];
        for (index, mesh) in derived.iter().enumerate() {
            assert_eq!(mesh.length_unit(), unit, "mesh {index}");
            assert_near(
                mesh.vertices.cell_size().min(unit.value_of(mm(1e-4))),
                mesh.vertices.cell_size(),
            );
        }
    }
}

#[test]
fn a_builder_makes_a_mesh_in_the_unit_it_is_told() {
    let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .map(|corner| corner.map(|x: f64| METRE.value_of(mm(0.05 * x))));

    let mut surface = MeshBuilder::new().with_length_unit(METRE);
    surface.add_triangle_soup_arrays(&[(corners[0], corners[1], corners[2])]);
    let surface = surface.build();
    assert_eq!((surface.length_unit(), surface.vertex_count()), (METRE, 3));

    let mut volume = TetrahedralMeshBuilder::with_capacity(4, 1).with_length_unit(METRE);
    volume.tetrahedron_array(corners).unwrap();
    let volume = volume.build();
    assert_eq!((volume.length_unit(), volume.vertex_count()), (METRE, 4));
}

// ── Quality ───────────────────────────────────────────────────────────────

/// A cube of 1 mm is cut into a regular tetrahedron with edges of √2 mm, which is
/// a third of it, and four corners of a sixth each. Its 12 facets have a diagonal
/// of the cube's sides as their longest edge.
#[test]
fn a_cube_has_one_quality_in_every_unit() {
    let facet_limit = |millimetres| {
        BoundaryFacetQualityCriteria::<f64>::try_new(
            Angle::from_base(0.7),
            Dimensionless::from_base(0.7),
            Some(mm(millimetres)),
        )
        .unwrap()
    };
    let cell_limit = |cubic_millimetres| {
        let max_volume = Volume::from_unit::<CubicMillimeter>(cubic_millimetres);
        let half = Dimensionless::from_base(0.5);
        TetrahedralQualityCriteria::<f64>::try_new_typed(
            Dimensionless::from_base(1.0),
            Angle::from_base(0.5),
            half,
            Some(max_volume),
        )
        .unwrap()
    };
    for unit in [MM, METRE, INCH] {
        let mesh = StructuredGridBuilder::new(1, 1, 1)
            .with_spacing([unit.value_of(mm(1.0)); 3])
            .with_length_unit(unit)
            .build()
            .unwrap();
        for face in mesh.faces.iter() {
            let corners = face.vertices.map(|id| *mesh.vertices.position(id));
            let quality = boundary_facet_quality(corners, unit).unwrap();
            assert_near(
                quality.max_edge_length.in_unit::<Millimeter>(),
                std::f64::consts::SQRT_2,
            );
        }

        // (accepted, oversized) facets, of 12.
        for (limit, expected) in [(2.0, (12, 0)), (1.2, (0, 12))] {
            let result = cell_limit(1.0)
                .assess_boundary(&mesh, &facet_limit(limit))
                .unwrap();
            let facets = result.boundary_facet_acceptance;
            assert_eq!(
                (facets.accepted_facet_count, facets.oversized_facet_count),
                expected,
                "facets up to {limit} mm in a mesh in {unit}"
            );
            assert_eq!(result.passed(), expected.0 == 12);
        }

        // (accepted, oversized) cells, of 5.
        for (limit, expected) in [(0.4, (5, 0)), (0.2, (4, 1)), (0.1, (0, 5))] {
            let result = cell_limit(limit).assess(&mesh).unwrap();
            assert_eq!(
                (result.accepted_cell_count, result.oversized_cell_count),
                expected,
                "cells up to {limit} mm³ in a mesh in {unit}"
            );
        }

        let volume = tetrahedral_quality_report(&mesh).unwrap().volume.unwrap();
        let cubic_millimetres = |volume: Volume<f64>| volume.in_unit::<CubicMillimeter>();
        assert_near(cubic_millimetres(volume.min), 1.0 / 6.0);
        assert_near(cubic_millimetres(volume.max), 1.0 / 3.0);
        assert_near(cubic_millimetres(volume.mean), 0.2);
        assert_eq!(volume.count, 5);
    }
}

/// Corners of 1 mm³ stated in millimetres are exact, and so is the limit.
#[test]
fn a_cell_as_large_as_the_limit_is_not_larger() {
    let mut builder = TetrahedralMeshBuilder::new();
    builder
        .tetrahedron_array([[0.0; 3], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        .unwrap();
    let mesh: IndexedMesh = builder.build();
    let accepts = |cubic_millimetres| {
        let max_volume = Volume::from_unit::<CubicMillimeter>(cubic_millimetres);
        let ratio = Dimensionless::from_base;
        TetrahedralQualityCriteria::try_new_typed(
            ratio(10.0),
            Angle::from_base(0.0),
            ratio(0.0),
            Some(max_volume),
        )
        .unwrap()
        .assess(&mesh)
        .unwrap()
        .passed()
    };
    assert!(accepts(1.0));
    assert!(!accepts(1.0 - f64::EPSILON));
}

// ── Booleans ──────────────────────────────────────────────────────────────

/// Cubes `[0, 10]³` and `[5, 15]³` mm overlap in `[5, 10]³`.
#[test]
fn a_boolean_brings_its_operands_to_the_unit_of_the_first() {
    let first = cuboid([0.0; 3], [10.0; 3]);
    let second = cuboid([5.0; 3], [15.0; 3]);
    let cases = [
        (BooleanOp::Union, 1000.0 + 1000.0 - 125.0),
        (BooleanOp::Intersection, 125.0),
        (BooleanOp::Difference, 1000.0 - 125.0),
    ];
    for (op, cubic_millimetres) in cases {
        for unit in [MM, METRE, INCH] {
            let metres = unit.length(1.0_f64).into_base();
            let expected = cubic_millimetres * 1e-9 / metres.powi(3);
            for other in [MM, METRE, INCH] {
                let first = first.in_length_unit(unit);
                let second = second.in_length_unit(other);
                let result = csg_boolean(op, &first, &second).unwrap();
                assert_eq!(result.length_unit(), unit);
                assert_near(result.signed_volume(), expected);
            }
        }
    }
}

/// The third cube, of one inch, stands apart from the two of the test above.
#[test]
fn a_boolean_of_many_meshes_brings_them_to_the_unit_of_the_first() {
    let operands = [
        cuboid([0.0; 3], [10.0; 3]),
        cuboid([5.0; 3], [15.0; 3])
            .in_length_unit(METRE)
            .into_owned(),
        cuboid([20.0; 3], [45.4; 3])
            .in_length_unit(INCH)
            .into_owned(),
    ];
    let cubic_millimetres = 1875.0 + 25.4_f64.powi(3);
    let result = csg_boolean_nary(BooleanOp::Union, &operands).unwrap();
    assert_eq!(result.length_unit(), MM);
    assert_near(result.signed_volume(), cubic_millimetres);

    let [a, b, c] = operands;
    let leaf = |mesh| Box::new(CsgNode::Leaf(Box::new(mesh)));
    let tree = CsgNode::Union {
        left: Box::new(CsgNode::Union {
            left: leaf(b),
            right: leaf(c),
        }),
        right: leaf(a),
    };
    let result = tree.evaluate().unwrap();
    assert_eq!(result.length_unit(), METRE);
    assert_near(result.signed_volume(), cubic_millimetres * 1e-9);
}

/// Two boxes that make one box take a path of their own. These are 50 µm wide:
/// in metres that is less than 1e-4, at which a mesh in millimetres welds.
#[test]
fn boxes_that_make_a_box_keep_unit_and_size() {
    let left = cuboid([0.0; 3], [0.05; 3]);
    let right = cuboid([0.05, 0.0, 0.0], [0.1, 0.05, 0.05]);
    for unit in [MM, METRE] {
        let result = csg_boolean(BooleanOp::Union, &left.in_length_unit(unit), &right).unwrap();
        assert_eq!(result.length_unit(), unit);
        assert_eq!((result.vertex_count(), result.face_count()), (8, 12));
        let mut millimetres = result;
        millimetres.convert_to_length_unit(MM);
        assert_near(millimetres.signed_volume(), 0.1 * 0.05 * 0.05);
    }
}

/// The same two boxes with a gap between them are not one box in any unit.
#[test]
fn boxes_that_stand_apart_stay_apart() {
    let left = cuboid([0.0; 3], [0.01; 3]);
    let right = cuboid([0.03, 0.0, 0.0], [0.04, 0.01, 0.01]);
    for unit in [MM, METRE] {
        let mut union = csg_boolean(BooleanOp::Union, &left.in_length_unit(unit), &right).unwrap();
        assert_eq!(union.vertex_count(), 16);
        union.convert_to_length_unit(MM);
        assert_near(union.signed_volume(), 2.0 * 0.01_f64.powi(3));
    }
}

// ── Channel builders ──────────────────────────────────────────────────────

#[test]
fn channel_builders_make_metres_and_the_substrate_millimetres() {
    let branching = BranchingMeshBuilder::bifurcation_typed(
        mm(4.0),
        mm(20.0),
        mm(2.0),
        mm(15.0),
        Angle::from_base(0.5),
        4,
    )
    .build_surface();
    let venturi =
        VenturiMeshBuilder::new(0.010, 0.004, 0.020, 0.040, 0.010, 0.060, 0.020).build_surface();
    let substrate = SubstrateBuilder::well_plate_96(5.0).build_indexed();
    assert_eq!(branching.unwrap().length_unit(), METRE);
    assert_eq!(channel(mm(1.0)).length_unit(), METRE);
    let venturi = venturi.unwrap();
    assert_eq!(venturi.length_unit(), METRE);
    // The solver of CFDrs reads the numbers as metres.
    assert_near(size(&venturi.bounding_box())[0], 0.010);
    assert_near(size(&venturi.bounding_box())[2], 0.150);
    let substrate = substrate.unwrap();
    assert_eq!(substrate.length_unit(), MM);
    assert_eq!(size(&substrate.bounding_box()), [127.76, 85.47, 5.0]);
}

/// The table of #316: a ring of a channel of 1 mm kept 16 of 32 vertices and one
/// of 0.1 mm none but its centre, for 1e-4 mm was applied as 1e-4 m.
#[test]
fn a_channel_keeps_every_vertex_of_its_rings() {
    for diameter in [1.0, 0.5, 0.3, 0.1, 0.001] {
        for segments in [16, 32] {
            let serpentine =
                SerpentineMeshBuilder::from_quantities(mm(diameter), mm(5.0), mm(10.0))
                    .with_resolution(32, segments / 4)
                    .build_surface()
                    .unwrap();
            let [inlet, throat, length] = [mm(diameter), mm(0.5 * diameter), mm(1.0)];
            let venturi = VenturiMeshBuilder::from_quantities(
                inlet, throat, length, length, length, length, length,
            )
            .with_resolution(32, segments / 4)
            .build_surface()
            .unwrap();
            for mesh in [serpentine, venturi] {
                let at_inlet = mesh.vertices.positions().filter(|p| p.z == 0.0).count();
                assert_eq!(at_inlet, segments + 1, "{diameter} mm, {segments} segments");
                assert_eq!(mesh.vertex_count() % segments, 2);
            }
        }
    }
}

/// A profile is made of typed lengths, so it is 1 mm wide in whatever unit the
/// pool and the path are.
#[test]
fn a_swept_profile_takes_the_unit_of_the_pool() {
    let profile = ChannelProfile::Rectangular {
        width: mm(1.0),
        height: mm(0.5),
    };
    for unit in [MM, METRE] {
        let end = unit.value_of(mm(20.0));
        let path = ChannelPath::straight(Point3r::origin(), Point3r::new(end, 0.0, 0.0)).unwrap();
        let mut pool = VertexPool::default_millifluidic();
        pool.convert_to_length_unit(unit);
        let faces = SweepMesher::new().sweep(&profile, &path, &mut pool, RegionId::from_usize(0));
        let mesh = reconstruct_mesh(&faces, &pool);
        assert_eq!(mesh.length_unit(), unit);
        for (actual, millimetres) in size(&mesh.bounding_box()).into_iter().zip([20.0, 1.0, 0.5]) {
            assert_near(actual, unit.value_of(mm(millimetres)));
        }
    }
}

#[test]
fn a_substrate_is_converted_to_the_unit_of_the_pool() {
    let mut pool = VertexPool::default_millifluidic();
    pool.convert_to_length_unit(METRE);
    let faces = SubstrateBuilder::new(40.0, 30.0, 0.05).build(&mut pool, RegionId::from_usize(0));
    let mesh = reconstruct_mesh(&faces, &pool);
    assert_eq!(mesh.vertex_count(), 8);
    for (actual, metres) in size(&mesh.bounding_box())
        .into_iter()
        .zip([0.04, 0.03, 5e-5])
    {
        assert_near(actual, metres);
    }
}
