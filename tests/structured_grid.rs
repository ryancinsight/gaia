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
