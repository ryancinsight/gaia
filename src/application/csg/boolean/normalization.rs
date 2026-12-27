//! Operand-coordinate normalization for indexed Boolean operations.
//!
//! This leaf owns the coordinate-frame contract used by arrangement predicates.
//! Stable unit-scale operands keep their coordinates; out-of-band operands are
//! read through the transform as they are welded into the Boolean pool, and
//! only the reconstructed result is mapped back.

use crate::application::csg::input_rounding::InputRounding;
use crate::domain::core::index::VertexId;
use crate::domain::core::length_unit::LengthUnit;
use crate::domain::core::scalar::Point3r;
use crate::domain::geometry::aabb::Aabb;
use crate::domain::mesh::IndexedMesh;

/// Coordinate transform used when arrangement predicates need normalized coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CoordinateTransform {
    origin: Point3r,
    scale: f64,
}

impl CoordinateTransform {
    fn identity() -> Self {
        Self {
            origin: Point3r::origin(),
            scale: 1.0,
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "exact identity check: scale is set to exactly 1.0 by Self::identity(); any deviation from that construction value indicates a non-identity transform"
    )]
    fn is_identity(self) -> bool {
        self.origin == Point3r::origin() && self.scale == 1.0
    }

    /// Map a position into the normalized frame; the identity transform
    /// returns it untouched.
    #[inline]
    pub(super) fn apply(self, position: Point3r) -> Point3r {
        if self.is_identity() {
            return position;
        }
        Point3r::new(
            (position.x - self.origin.x) * self.scale,
            (position.y - self.origin.y) * self.scale,
            (position.z - self.origin.z) * self.scale,
        )
    }

    #[inline]
    fn inverse(self, position: Point3r) -> Point3r {
        let inverse_scale = 1.0 / self.scale;
        Point3r::new(
            self.origin.x + position.x * inverse_scale,
            self.origin.y + position.y * inverse_scale,
            self.origin.z + position.z * inverse_scale,
        )
    }
}

/// Normalize operand coordinates only outside the stable unit-scale band.
///
/// Arrangement predicates contain absolute guards calibrated for ordinary
/// unit-scale geometry. The `0.5..=10.0` band is the no-rescale contract for
/// common unit-scale inputs; scale-regression coverage exercises both sides of
/// these thresholds. Small and large operands are translated and scaled to a
/// unit diagonal so those guards remain meaningful. Common-scale inputs stay
/// in their original coordinates: this preserves exact decimal coplanarity in
/// axis-aligned solids instead of replacing it with a rounded irrational scale.
/// Operands are never copied: the Boolean remap reads each position through
/// [`CoordinateTransform::apply`] as it welds into the shared pool.
pub(super) fn normalization_transform<'a, I>(meshes: I) -> (CoordinateTransform, InputRounding)
where
    I: IntoIterator<Item = &'a IndexedMesh>,
{
    let mut combined_bb = Aabb::empty();
    for mesh in meshes {
        combined_bb = combined_bb.union(&mesh.bounding_box());
    }

    let extent = combined_bb.max - combined_bb.min;
    let diagonal = extent.norm();
    if !diagonal.is_finite() || diagonal <= 0.0 {
        return (CoordinateTransform::identity(), InputRounding::NONE);
    }
    let rounding = InputRounding::within(&combined_bb);

    let stable_diagonal_min = 0.5;
    let stable_diagonal_max = 10.0;
    if (stable_diagonal_min..=stable_diagonal_max).contains(&diagonal) {
        return (CoordinateTransform::identity(), rounding);
    }

    let transform = CoordinateTransform {
        origin: combined_bb.min,
        scale: 1.0 / diagonal,
    };
    (transform, rounding.scaled(transform.scale))
}

/// Map a result back to the coordinates of the operands, which are in `unit`.
///
/// Up to here the coordinates were those of the normalized frame, which are no
/// lengths, and so the mesh does not know its unit yet.
pub(super) fn denormalize_result(
    mut mesh: IndexedMesh,
    transform: CoordinateTransform,
    unit: LengthUnit,
) -> IndexedMesh {
    mesh.declare_length_unit(unit);
    if transform.is_identity() {
        return mesh;
    }

    let vertex_count = mesh.vertices.len();
    for index in 0..vertex_count {
        let vertex_id = VertexId::from_usize(index);
        let position = *mesh.vertices.position(vertex_id);
        mesh.vertices
            .set_position(vertex_id, transform.inverse(position));
    }
    mesh.vertices.rescale_spatial_hash(1.0 / transform.scale);
    mesh
}
