//! Criteria classification, assessment, validation, and typed units.

#[cfg(test)]
mod tests {
    use crate::application::quality::tetrahedron::{
        tetrahedron_quality, TetrahedralQualityCriteria, TetrahedralQualityCriteriaError,
        TetrahedronQuality, TetrahedronQualityClass,
    };
    use crate::domain::core::length_unit::LengthUnit;
    use crate::domain::core::scalar::Scalar;
    use crate::domain::mesh::TetrahedralMeshBuilder;
    use aequitas::systems::si::quantities::{Angle, Dimensionless, Volume};
    use aequitas::systems::si::units::CubicMillimeter;
    use leto::geometry::{Point3, Vector3};

    fn cubic_millimetres<T: Scalar>(value: f64) -> Volume<T> {
        Volume::from_unit::<CubicMillimeter>(<T as Scalar>::from_f64(value))
    }

    /// Criteria from bare numbers, the angle in radians.
    fn in_radians<T: Scalar>(
        max_radius_edge_ratio: T,
        min_dihedral_angle: T,
        min_normalized_volume: T,
        max_volume: Option<Volume<T>>,
    ) -> Result<TetrahedralQualityCriteria<T>, TetrahedralQualityCriteriaError> {
        TetrahedralQualityCriteria::try_new_typed(
            Dimensionless::from_base(max_radius_edge_ratio),
            Angle::from_base(min_dihedral_angle),
            Dimensionless::from_base(min_normalized_volume),
            max_volume,
        )
    }

    #[test]
    fn criteria_distinguish_slivers_shape_failures_and_oversized_cells() {
        let criteria = in_radians::<f64>(2.0, 0.5, 0.5, Some(cubic_millimetres(1.0)))
            .expect("criteria are valid");
        let sliver = TetrahedronQuality {
            volume: cubic_millimetres(0.1),
            radius_edge_ratio: 1.5,
            min_dihedral_angle: Angle::from_base(0.25),
            normalized_volume: 0.25,
        };
        let poor_shape = TetrahedronQuality {
            volume: cubic_millimetres(0.1),
            radius_edge_ratio: 2.5,
            min_dihedral_angle: Angle::from_base(0.75),
            normalized_volume: 0.75,
        };
        let oversized = TetrahedronQuality {
            volume: cubic_millimetres(2.0),
            radius_edge_ratio: 1.5,
            min_dihedral_angle: Angle::from_base(0.75),
            normalized_volume: 0.75,
        };
        let invalid = TetrahedronQuality {
            volume: cubic_millimetres(0.1),
            radius_edge_ratio: 1.5,
            min_dihedral_angle: Angle::from_base(0.75),
            normalized_volume: 1.1,
        };

        assert_eq!(criteria.classify(sliver), TetrahedronQualityClass::Sliver);
        assert_eq!(
            criteria.classify(poor_shape),
            TetrahedronQualityClass::PoorShape
        );
        assert_eq!(
            criteria.classify(oversized),
            TetrahedronQualityClass::Oversized
        );
        assert_eq!(criteria.classify(invalid), TetrahedronQualityClass::Invalid);
    }

    /// Regular tetrahedra of any size, position and rotation. Their stored
    /// corners are rounded, and the metric, whose exact value is at most 1, came
    /// out above it for about 23% of them in `f64` and 40% in `f32`.
    fn regular_tetrahedra_are_accepted<T: Scalar>() {
        let criteria = in_radians::<T>(
            <T as Scalar>::from_f64(0.62),
            <T as Scalar>::from_f64(1.2),
            <T as Scalar>::from_f64(0.99),
            None,
        )
        .expect("criteria are valid");
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let high = u32::try_from(state >> 32).expect("32 bits");
            f64::from(high) / f64::from(u32::MAX) * 2.0 - 1.0
        };
        let mut above_one = 0;
        for round in 0..4000 {
            // Three orthonormal axes rotate the cell; the first cell is the one
            // with integer corners.
            let mut vector = || Vector3::new(uniform(), uniform(), uniform());
            let (first, second, shift) = if round == 0 {
                let zero = Vector3::zeros();
                (
                    Vector3::new(1.0, 0.0, 0.0),
                    Vector3::new(0.0, 1.0, 0.0),
                    zero,
                )
            } else {
                let first = vector().normalize();
                let second = first.cross(vector()).normalize();
                (first, second, vector() * 2.0)
            };
            let scale = if round == 0 {
                1.0
            } else {
                10.0_f64.powf(3.0 * uniform())
            };
            let third = first.cross(second);
            let corners = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]].map(|corner| {
                let [along, across, up] = corner.map(f64::from);
                let point = (first * along + second * across + third * up + shift) * scale;
                let at = |axis: usize| <T as Scalar>::from_f64(point[axis]);
                Point3::new(at(0), at(1), at(2))
            });
            let quality = tetrahedron_quality(corners, LengthUnit::METRE)
                .expect("a regular cell has a volume");
            above_one += usize::from(quality.normalized_volume > T::from_int(1));
            assert_eq!(
                criteria.classify(quality),
                TetrahedronQualityClass::Accepted,
                "{quality:?}"
            );
        }
        assert!(above_one > 400, "{above_one} of 4000 rounded above 1");
    }

    #[test]
    fn regular_tetrahedra_are_valid() {
        regular_tetrahedra_are_accepted::<f32>();
        regular_tetrahedra_are_accepted::<f64>();
    }

    /// The margin covers rounding and nothing else.
    #[test]
    fn a_volume_above_the_maximum_is_invalid() {
        fn check<T: Scalar>() {
            let one = T::from_int(1);
            let criteria = in_radians::<T>(one, T::EPSILON, one, None).expect("criteria are valid");
            let class = |ulps: i32| {
                criteria.classify(TetrahedronQuality {
                    volume: Volume::from_base(one),
                    radius_edge_ratio: one,
                    min_dihedral_angle: Angle::from_base(one),
                    normalized_volume: one + T::from_int(ulps) * T::EPSILON,
                })
            };
            assert_eq!(class(32), TetrahedronQualityClass::Accepted);
            assert_eq!(class(33), TetrahedronQualityClass::Invalid);
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn criteria_assessment_is_native_and_counts_invalid_cells() {
        fn exercise<T: Scalar>() {
            let scalar = |value| <T as Scalar>::from_f64(value);
            let mut builder = TetrahedralMeshBuilder::<T>::new();
            let valid = [
                builder.vertex_array([scalar(0.0), scalar(0.0), scalar(0.0)]),
                builder.vertex_array([scalar(1.0), scalar(0.0), scalar(0.0)]),
                builder.vertex_array([scalar(0.0), scalar(1.0), scalar(0.0)]),
                builder.vertex_array([scalar(0.0), scalar(0.0), scalar(1.0)]),
            ];
            builder
                .tetrahedron(valid)
                .expect("valid tetrahedron is inserted");
            let mut mesh = builder.build();
            mesh.cells
                .push(crate::domain::topology::Cell::tetrahedron(0, 0, 0, 0));

            let criteria = in_radians(
                scalar(2.0),
                scalar(0.5),
                scalar(0.5),
                Some(cubic_millimetres(1.0)),
            )
            .expect("criteria are valid");
            let acceptance = criteria.assess(&mesh).expect("tetrahedral cells exist");
            assert_eq!(acceptance.accepted_cell_count, 1);
            assert_eq!(acceptance.invalid_cell_count, 1);
            assert_eq!(acceptance.rejected_cell_count(), 1);
            assert!(!acceptance.passed());
        }

        exercise::<f32>();
        exercise::<f64>();
    }

    #[test]
    fn criteria_reject_non_finite_and_out_of_domain_bounds() {
        assert_eq!(
            in_radians::<f64>(0.0, 0.5, 0.5, None),
            Err(TetrahedralQualityCriteriaError::InvalidMaxRadiusEdgeRatio)
        );
        assert_eq!(
            in_radians::<f64>(2.0, -0.1, 0.5, None),
            Err(TetrahedralQualityCriteriaError::InvalidMinDihedralAngle)
        );
        assert_eq!(
            in_radians::<f64>(2.0, 0.5, 1.1, None),
            Err(TetrahedralQualityCriteriaError::InvalidMinNormalizedVolume)
        );
        assert_eq!(
            in_radians::<f64>(2.0, 0.5, 0.5, Some(cubic_millimetres(0.0))),
            Err(TetrahedralQualityCriteriaError::InvalidMaxVolume)
        );
    }

    /// The deprecated constructor and accessor take and return radians.
    #[test]
    #[expect(deprecated, reason = "the subject of the test")]
    fn typed_criteria_constructor_matches_scalar_constructor() {
        let max_volume = Some(cubic_millimetres(1.0));
        let typed = in_radians::<f64>(2.0, 0.5, 0.5, max_volume).expect("criteria are valid");
        let scalar = TetrahedralQualityCriteria::try_new(2.0, 0.5, 0.5, max_volume)
            .expect("scalar criteria are valid");
        assert_eq!(typed, scalar);
        assert_eq!(typed.max_radius_edge_ratio_quantity().into_base(), 2.0);
        assert_eq!(typed.min_dihedral_angle_quantity().into_base(), 0.5);
        assert_eq!(typed.min_dihedral_angle(), 0.5);
        assert_eq!(typed.min_normalized_volume_quantity().into_base(), 0.5);
    }
}
