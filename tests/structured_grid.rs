//! Structured Cartesian placement and boundary contracts.
use gaia::domain::core::index::VertexId;
use gaia::domain::grid::{StructuredGridBuilder, TetDecomposition};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn translated_unit_box() {
    let _guard = trace();
    for split in [
        TetDecomposition::FiveTetAlternating,
        TetDecomposition::SixTetBodyDiagonal,
    ] {
        let builder = info_span!("arrange", ?split).in_scope(|| {
            StructuredGridBuilder::new(2, 1, 2)
                .with_origin([-2.0, 3.0, 8.0])
                .with_decomposition(split)
        });
        let mesh = info_span!("act", ?split).in_scope(|| builder.build().expect("translated grid"));
        let _span = info_span!("assert", ?split).entered();
        assert_eq!(mesh.vertex_count(), 18);
        let tetrahedra = match split {
            TetDecomposition::FiveTetAlternating => 20,
            TetDecomposition::SixTetBodyDiagonal => 24,
        };
        assert_eq!(mesh.cell_count(), tetrahedra);
        // The exterior has 32 triangles. Interior faces occur twice.
        assert_eq!(mesh.faces.len(), 2 * tetrahedra + 16);
        for k in 0..3 {
            for j in 0..2 {
                for i in 0..3 {
                    let p = mesh
                        .vertices
                        .position(VertexId::from_usize(i + 3 * (j + 2 * k)));
                    assert_eq!(
                        [p.x, p.y, p.z].map(f64::to_bits),
                        [[-2.0, -1.5, -1.0][i], [3.0, 4.0][j], [8.0, 8.5, 9.0][k]]
                            .map(f64::to_bits)
                    );
                }
            }
        }
        assert_labels(&mesh, 8.0, 9.0, [4, 4, 24]);
    }
}

fn assert_labels(mesh: &gaia::IndexedMesh<f64>, lo: f64, hi: f64, counts: [usize; 3]) {
    let mut seen = [0; 3];
    for id in mesh.boundary_faces() {
        let z = mesh
            .faces
            .get(id)
            .vertices
            .map(|v| mesh.vertices.position(v).z.to_bits());
        let index = if z == [lo.to_bits(); 3] {
            0
        } else if z == [hi.to_bits(); 3] {
            1
        } else {
            2
        };
        assert_eq!(
            mesh.boundary_label(id),
            Some(["inlet", "outlet", "wall"][index])
        );
        seen[index] += 1;
    }
    assert_eq!(seen, counts);
}

#[test]
fn thin_box_has_two_distinct_ports() {
    let _guard = trace();
    let builder = info_span!("arrange").in_scope(|| {
        StructuredGridBuilder::new(1, 1, 1).with_spacing([1_048_576.0, 1.0, 1.0 / 1024.0])
    });
    let mesh = info_span!("act").in_scope(|| builder.build().expect("thin box"));
    let _span = info_span!("assert").entered();
    assert_labels(&mesh, 0.0, 1.0 / 1024.0, [2, 2, 8]);
}

#[test]
fn impossible_lattice_is_rejected_before_allocation() {
    let _guard = trace();
    let builder = info_span!("arrange").in_scope(|| StructuredGridBuilder::new(usize::MAX, 1, 1));
    let result = info_span!("act").in_scope(|| builder.build());
    let _span = info_span!("assert").entered();
    assert!(result.is_err());
}

// Decode the x-fast IDs independently and measure each simplex in lattice
// units. The determinant is six times its signed volume, with no rounding.
fn lattice_determinant(ids: &[usize], nx: i32, ny: i32) -> i32 {
    let [base, first, second, third]: [usize; 4] = ids.try_into().expect("tetrahedron");
    let node = |id| {
        let index = i32::try_from(id).expect("small lattice");
        [index % nx, (index / nx) % ny, index / (nx * ny)]
    };
    let origin = node(base);
    let [u, v, w] = [first, second, third].map(|id| {
        let point = node(id);
        [
            point[0] - origin[0],
            point[1] - origin[1],
            point[2] - origin[2],
        ]
    });
    u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

#[test]
fn fine_grid_preserves_lattice_identity() {
    use aequitas::systems::si::units::{Meter, Millimeter};
    use gaia::LengthUnit;
    let _guard = trace();
    for (unit, step) in [
        (LengthUnit::of::<Meter>(), 5e-5_f64),
        (LengthUnit::of::<Millimeter>(), 5e-5),
        (LengthUnit::of::<Meter>(), 5e-8),
    ] {
        for split in [
            TetDecomposition::FiveTetAlternating,
            TetDecomposition::SixTetBodyDiagonal,
        ] {
            let _case = info_span!("grid", ?split, ?unit, step).entered();
            let builder = info_span!("arrange").in_scope(|| {
                StructuredGridBuilder::new(4, 4, 4)
                    .with_length_unit(unit)
                    .with_spacing([step; 3])
                    .with_decomposition(split)
            });
            let mut mesh =
                info_span!("act").in_scope(|| builder.build().expect("positive lattice spacing"));
            let _assert = info_span!("assert").entered();
            assert_eq!(mesh.length_unit(), unit);
            assert_eq!(mesh.vertex_count(), 125);
            let count = match split {
                TetDecomposition::FiveTetAlternating => 320,
                TetDecomposition::SixTetBodyDiagonal => 384,
            };
            assert_eq!(mesh.cell_count(), count);
            assert_eq!(mesh.faces.len(), 2 * count + 96);
            assert_labels(&mesh, 0.0, 4.0 * step, [32, 32, 128]);
            for id in 0..125_u32 {
                let point = mesh.vertices.position(VertexId::new(id));
                let expected =
                    [id % 5, id / 5 % 5, id / 25].map(|n| (f64::from(n) * step).to_bits());
                assert_eq!([point.x, point.y, point.z].map(f64::to_bits), expected);
            }
            let mut total = 0;
            for cell in mesh.cells() {
                let det = lattice_determinant(&cell.vertex_ids, 5, 5);
                assert!(det > 0);
                total += det;
            }
            assert_eq!(total, 6 * 64);
            // A subsequent explicit weld must see the first existing vertex.
            let first = VertexId::new(0);
            let origin = *mesh.vertices.position(first);
            assert_eq!(mesh.add_vertex_pos(origin), first);
        }
    }
}

#[test]
fn unrepresentable_spacing_does_not_create_a_cell() {
    let _guard = trace();
    let builder = info_span!("arrange").in_scope(|| {
        StructuredGridBuilder::new(1, 1, 1)
            .with_origin([1.0, 0.0, 0.0])
            .with_spacing([f64::EPSILON / 2.0, 1.0, 1.0])
    });
    let result = info_span!("act").in_scope(|| builder.build());
    info_span!("assert").in_scope(|| assert!(result.is_err()));
}

#[test]
fn imported_nodes_keep_identity_until_explicit_weld() {
    use gaia::TetrahedralMeshBuilder;
    use leto::geometry::Point3;
    let _guard = trace();
    let mut builder = info_span!("arrange").in_scope(TetrahedralMeshBuilder::<f64>::new);
    let point = Point3::new(0.0, 0.0, 0.0);
    let (first, other, welded, invalid, mesh) = info_span!("act").in_scope(|| {
        let first = builder.vertex_unique(point);
        let other = builder.vertex_unique(point);
        let welded = builder.vertex(point);
        let y = builder.vertex_xyz(0.0, 1.0, 0.0);
        let z = builder.vertex_xyz(0.0, 0.0, 1.0);
        let invalid = builder.tetrahedron([first, other, y, z]);
        (first, other, welded, invalid, builder.build())
    });
    info_span!("assert").in_scope(|| {
        assert_ne!(first, other);
        assert_eq!(first, welded);
        assert!(invalid.is_err());
        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.cell_count(), 0);
        assert!(mesh.faces.is_empty());
    });
}
