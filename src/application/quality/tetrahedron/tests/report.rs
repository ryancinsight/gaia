//! Report assembly: invalid cells counted, never defaulted.

#[cfg(test)]
mod tests {
    use crate::application::quality::tetrahedron::tetrahedral_quality_report;
    use crate::domain::core::scalar::Scalar;
    use crate::domain::mesh::TetrahedralMeshBuilder;
    use aequitas::systems::si::quantities::Angle;

    #[test]
    fn report_counts_invalid_tetrahedra_without_defaulting_metrics() {
        let mut builder = TetrahedralMeshBuilder::<f64>::new();
        let a = builder.vertex_xyz(0.0, 0.0, 0.0);
        let b = builder.vertex_xyz(1.0, 0.0, 0.0);
        let c = builder.vertex_xyz(0.0, 1.0, 0.0);
        let d = builder.vertex_xyz(0.0, 0.0, 1.0);
        builder
            .tetrahedron([a, b, c, d])
            .expect("valid tetrahedron");
        let mut mesh = builder.build();
        mesh.cells
            .push(crate::domain::topology::Cell::tetrahedron(0, 0, 0, 0));
        let report = tetrahedral_quality_report(&mesh).expect("tetrahedral cells exist");
        assert_eq!(report.valid_cell_count, 1);
        assert_eq!(report.invalid_cell_count, 1);
        assert_eq!(report.volume.expect("valid metric").count, 1);
    }

    /// The face across the corner of a cube has the normal `(1, 1, 1) / √3`, so it
    /// meets the other three at `acos(1/√3)`, 54.74°. The faces of a regular
    /// tetrahedron meet at `acos(1/3)`, 70.53°.
    #[test]
    fn the_report_holds_the_smallest_dihedral_angles_of_the_cells() {
        fn check<T: Scalar>() {
            let corner = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
            let regular = [[9, 1, 1], [9, -1, -1], [7, 1, -1], [7, -1, 1]];
            let mut builder = TetrahedralMeshBuilder::<T>::new();
            for cell in [corner, regular] {
                builder
                    .tetrahedron_array(cell.map(|point| point.map(T::from_int)))
                    .expect("a cell with a volume");
            }
            let report = tetrahedral_quality_report(&builder.build()).expect("two cells");
            let found = report.min_dihedral_angle.expect("two cells");
            let (least, most) = (3.0_f64.sqrt().recip().acos(), 3.0_f64.recip().acos());
            let tolerance = 8.0 * T::EPSILON.to_f64();
            for (found, expected) in [
                (found.min, least),
                (found.max, most),
                (found.mean, f64::midpoint(least, most)),
            ] {
                let error = found - Angle::from_base(expected);
                assert!(error.into_base().abs() <= tolerance, "{found:?} {expected}");
            }
        }
        check::<f32>();
        check::<f64>();
    }
}
