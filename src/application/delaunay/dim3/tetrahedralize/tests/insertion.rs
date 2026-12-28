//! Engine insertion: every non-degenerate input point survives.

#[cfg(test)]
mod tests {
    use crate::application::delaunay::dim3::tetrahedralize::BowyerWatson3D;
    use leto::geometry::Point3;

    fn sample_points() -> [Point3<f64>; 6] {
        [
            Point3::new(0.1, 0.1, 0.1),
            Point3::new(0.9, 0.1, 0.1),
            Point3::new(0.1, 0.9, 0.1),
            Point3::new(0.1, 0.1, 0.9),
            Point3::new(0.72, 0.64, 0.58),
            Point3::new(0.38, 0.44, 0.31),
        ]
    }

    #[test]
    fn bowyer_watson_retains_all_non_degenerate_input_points() {
        let points = sample_points();
        let mut engine = BowyerWatson3D::with_capacity(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 1.0, 1.0),
            points.len(),
        );
        for &point in &points {
            engine.insert_point(point);
        }

        let (vertices, tetrahedra) = engine.finalize();

        assert_eq!(vertices.len(), points.len());
        assert!(!tetrahedra.is_empty());
        for tet in tetrahedra {
            assert!(tet.iter().all(|&index| index < vertices.len()));
            assert!(tet
                .iter()
                .enumerate()
                .all(|(index, vertex)| !tet[..index].contains(vertex)));
            let [a, b, c, d] = tet.map(|index| vertices[index]);
            let six_volume = (b - a).cross(c - a).dot(d - a);
            assert!(six_volume.abs() > 1e-12, "degenerate tetrahedron: {tet:?}");
        }
    }
}

#[cfg(test)]
mod hull {
    use crate::application::delaunay::dim3::tetrahedralize::BowyerWatson3D;
    use crate::domain::geometry::predicates::{orient_3d_pts, Orientation};
    use hashbrown::HashMap;
    use leto::geometry::Point3;

    /// The kept tetrahedra fill the convex hull: every boundary triangle has
    /// all points on one side. With the super corners at 5 box sizes, 200
    /// uniform points lost 0.5% of their hull to notches whose triangles had
    /// points on both sides.
    #[test]
    fn kept_tetrahedra_fill_the_convex_hull() {
        let mut state: u64 = 12_345;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f64::from(u32::try_from(state >> 40).unwrap()) / f64::from(1_u32 << 24)
        };
        let points: Vec<Point3<f64>> = (0..200)
            .map(|_| Point3::new(next(), next(), next()))
            .collect();
        let mut engine =
            BowyerWatson3D::new(Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0));
        for &point in &points {
            engine.insert_point(point);
        }
        let (vertices, tetrahedra) = engine.finalize();
        assert_eq!(vertices.len(), points.len());

        let mut faces: HashMap<[usize; 3], usize> = HashMap::new();
        for tet in &tetrahedra {
            for skip in 0..4 {
                let mut face: Vec<usize> = (0..4).filter(|&i| i != skip).map(|i| tet[i]).collect();
                face.sort_unstable();
                *faces.entry([face[0], face[1], face[2]]).or_default() += 1;
            }
        }
        let mut boundary = 0;
        for (face, count) in faces {
            assert!(count <= 2);
            if count == 2 {
                continue;
            }
            boundary += 1;
            let [a, b, c] = face.map(|i| &vertices[i]);
            let sides: Vec<Orientation> =
                vertices.iter().map(|p| orient_3d_pts(a, b, c, p)).collect();
            let positive = sides.iter().any(|side| side.is_positive());
            let negative = sides.iter().any(|side| side.is_negative());
            assert!(
                !(positive && negative),
                "boundary triangle {face:?} has points on both sides"
            );
        }
        assert!(boundary > 0);
    }
}
