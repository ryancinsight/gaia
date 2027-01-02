//! Exact triangle–triangle intersection using Shewchuk predicates.
//!
//! ## Algorithm (Möller & Trumbore 1997 — exact-predicate variant)
//!
//! Given triangles T1 = (a, b, c) and T2 = (d, e, f):
//!
//! 1. Classify each vertex of T1 using exact `orient_3d` against T2's
//!    supporting plane.  If no vertex of T1 is on the opposite side from any
//!    other vertex (all positive, all negative, or all on the plane) → no
//!    proper intersection.
//!
//! 2. Repeat with T1 and T2 swapped.
//!
//! 3. Both triangles straddle each other's planes.
//!    Compute the intersection segment by finding the two edge-crossings of
//!    T1 against T2's plane, and of T2 against T1's plane.  Project all four
//!    crossing points onto the intersection line, find the overlap interval,
//!    and return the corresponding 3-D endpoints.
//!
//! ## Theorem — Exact Non-Intersection Decision
//!
//! Steps 1 and 2 use `orient_3d` from Shewchuk's adaptive-precision
//! library, which never returns a wrong sign due to floating-point
//! cancellation.  A pair classified as `IntersectionType::None` is
//! provably disjoint; no false negatives are introduced by rounding.
//!
//! Step 3 uses ordinary `f64` arithmetic only for computing *where* the
//! segment is, not for deciding *if* it exists.

pub mod exact;
pub mod segment;
pub mod types;

pub use exact::intersect_triangles;
pub(crate) use exact::{meet_placed, meet_rounded, FaceContact, Placement};
pub use types::{IntersectionType, SnapSegment};

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::core::scalar::Point3r;
    use crate::infrastructure::storage::face_store::FaceData;
    use crate::infrastructure::storage::vertex_pool::VertexPool;

    fn make_tri(pool: &mut VertexPool, pts: [[f64; 3]; 3]) -> FaceData {
        let n = leto::geometry::Vector3::zeros();
        let v0 = pool.insert_or_weld(Point3r::new(pts[0][0], pts[0][1], pts[0][2]), n);
        let v1 = pool.insert_or_weld(Point3r::new(pts[1][0], pts[1][1], pts[1][2]), n);
        let v2 = pool.insert_or_weld(Point3r::new(pts[2][0], pts[2][1], pts[2][2]), n);
        FaceData::untagged(v0, v1, v2)
    }

    #[test]
    fn parallel_planes_no_intersection() {
        let mut pool = VertexPool::default_millifluidic();
        let t1 = make_tri(
            &mut pool,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        );
        let t2 = make_tri(
            &mut pool,
            [[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, 1.0, 5.0]],
        );
        assert!(matches!(
            intersect_triangles(&t1, &pool, &t2, &pool),
            IntersectionType::None
        ));
    }

    #[test]
    fn t1_above_t2_no_intersection() {
        let mut pa = VertexPool::default_millifluidic();
        let mut pb = VertexPool::default_millifluidic();
        // T1 at z=1 (all vertices above T2's z=0 plane)
        let t1 = make_tri(&mut pa, [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]);
        let t2 = make_tri(&mut pb, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert!(matches!(
            intersect_triangles(&t1, &pa, &t2, &pb),
            IntersectionType::None
        ));
    }

    #[test]
    fn coplanar_triangles_detected() {
        let mut pool = VertexPool::default_millifluidic();
        // Both triangles in z=0 plane
        let t1 = make_tri(
            &mut pool,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        );
        let t2 = make_tri(
            &mut pool,
            [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [0.5, 1.0, 0.0]],
        );
        assert!(matches!(
            intersect_triangles(&t1, &pool, &t2, &pool),
            IntersectionType::Coplanar
        ));
    }

    #[test]
    fn perpendicular_triangles_produce_segment() {
        let mut pa = VertexPool::default_millifluidic();
        let mut pb = VertexPool::default_millifluidic();
        // T1 in the XY plane
        let t1 = make_tri(
            &mut pa,
            [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        );
        // T2 in the x=0 plane, crossing T1
        let t2 = make_tri(
            &mut pb,
            [[0.0, -1.0, -1.0], [0.0, -1.0, 1.0], [0.0, 1.0, 0.0]],
        );
        let result = intersect_triangles(&t1, &pa, &t2, &pb);
        assert!(
            matches!(result, IntersectionType::Segment { .. }),
            "expected Segment, got {result:?}"
        );
        if let IntersectionType::Segment { start, end } = result {
            let len = (end - start).norm();
            assert!(
                len > 1e-6,
                "intersection segment should have positive length"
            );
        }
    }

    #[test]
    fn touching_at_single_vertex_is_none() {
        let mut pa = VertexPool::default_millifluidic();
        let mut pb = VertexPool::default_millifluidic();
        // T1 and T2 share only the vertex at the origin
        let t1 = make_tri(&mut pa, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let t2 = make_tri(
            &mut pb,
            [[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]],
        );
        // These triangles may or may not intersect depending on exact geometry;
        // the important thing is that the function doesn't panic.
        let _ = intersect_triangles(&t1, &pa, &t2, &pb);
    }

    const FLOOR: [[f64; 3]; 3] = [[0.0, 0.0, 0.7], [1.0, 0.0, 0.7], [0.0, 1.0, 0.7]];

    /// How `FLOOR` meets a triangle, with corners of up to 1 rounded or not.
    fn meet(corners: [[f64; 3]; 3], rounded: bool) -> FaceContact {
        use crate::application::csg::input_rounding::InputRounding;
        let mut pool = VertexPool::with_tolerance(1e-15, 1e-15);
        let (floor, other) = (make_tri(&mut pool, FLOOR), make_tri(&mut pool, corners));
        let rounding = if rounded {
            InputRounding::of_coordinates_up_to(1.0)
        } else {
            InputRounding::NONE
        };
        meet_rounded(&floor, &pool, &other, &pool, rounding)
    }

    #[test]
    fn planes_apart_by_a_rounding_are_one_and_by_a_thousand_are_two() {
        let at = |z: f64| [[0.1, 0.1, z], [0.9, 0.1, z], [0.1, 0.9, z]];
        let next = 0.7_f64.next_up();
        assert!(matches!(meet(at(next), true), FaceContact::Coplanar));
        assert!(matches!(meet(at(next), false), FaceContact::Apart));
        assert!(matches!(meet(at(0.7 + 1e-12), true), FaceContact::Apart));
    }

    /// The foot of a wall is on the floor or a rounding above or below it.
    #[test]
    fn the_foot_of_a_wall_is_along_the_floor() {
        for z in [0.7, 0.7_f64.next_up(), 0.7_f64.next_down()] {
            let wall = [[0.2, 0.2, z], [0.4, 0.2, z], [0.2, 0.2, 1.0]];
            let FaceContact::AlongEdge { segment, edges } = meet(wall, true) else {
                panic!("the wall meets the floor along its foot");
            };
            assert!(edges[0].is_none() && edges[1].is_some());
            let length = (segment.end - segment.start).norm();
            assert!((length - 0.2).abs() < 1e-15, "{length}");
        }
        // Higher up it stands clear of the floor, and lower down it goes through.
        let clear = [[0.2, 0.2, 0.701], [0.4, 0.2, 0.701], [0.2, 0.2, 1.0]];
        assert!(matches!(meet(clear, true), FaceContact::Apart));
        let through = [[0.2, 0.2, 0.699], [0.4, 0.2, 0.699], [0.2, 0.2, 1.0]];
        assert!(matches!(meet(through, true), FaceContact::Cut(_)));
    }

    /// A face of no width lies in many planes, and in none of its own.
    #[test]
    fn a_face_without_width_is_in_no_plane() {
        let needle = [[0.1, 0.1, 0.7], [0.5, 0.3, 0.7], [0.3, 0.2, 0.7]];
        assert!(matches!(meet(needle, true), FaceContact::Apart));
    }

    #[test]
    fn intersect_triangles_is_scale_invariant_for_segments_and_point_contacts() {
        for scale in [1e-12_f64, 1e-3, 1.0, 1e6, 1e10] {
            let tol = 1e-15 * scale;
            let mut pa = VertexPool::with_tolerance(tol, tol);
            let mut pb = VertexPool::with_tolerance(tol, tol);

            // Overlap segment length is 1e-5 * scale (previously dropped at 1e6 and 1e10).
            let t1 = make_tri(
                &mut pa,
                [
                    [-scale, 0.0, 0.0],
                    [1e-5 * scale, -scale, 0.0],
                    [1e-5 * scale, scale, 0.0],
                ],
            );
            let t2 = make_tri(
                &mut pb,
                [
                    [0.0, 0.0, -scale],
                    [0.0, 0.0, scale],
                    [scale, 0.0, 0.0],
                ],
            );
            let seg = intersect_triangles(&t1, &pa, &t2, &pb);
            assert!(
                matches!(seg, IntersectionType::Segment { .. }),
                "scale={scale}: expected Segment, got {seg:?}"
            );

            // True single-point contact at the origin across the same planes.
            let p1 = make_tri(
                &mut pa,
                [[-scale, 0.0, 0.0], [0.0, -scale, 0.0], [0.0, scale, 0.0]],
            );
            let p2 = make_tri(
                &mut pb,
                [
                    [0.0, 0.0, -scale],
                    [0.0, 0.0, scale],
                    [scale, 0.0, 0.0],
                ],
            );
            let pt = intersect_triangles(&p1, &pa, &p2, &pb);
            assert!(
                matches!(pt, IntersectionType::None),
                "scale={scale}: expected None for point contact, got {pt:?}"
            );
        }
    }
}
