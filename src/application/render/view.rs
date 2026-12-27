//! What a frame is seen from: the sealed view contract and a free look-at camera.
//!
//! The rasteriser needs four facts about a viewpoint: where the eye is (for
//! back-face culling and the per-fragment view vector), which way it looks
//! (for the headlight), the near-plane distance (for clipping), and the
//! view-projection matrix. [`RenderView`] names exactly those four.
//!
//! Two cameras provide them:
//!
//! - [`OrbitCamera`] — the interactive orbit model, z-up, pitch-clamped.
//! - [`LookAtCamera`] — an explicit eye, target and up vector, for a host that
//!   computes its own viewpoint (a scripted preview, a medical viewer whose up
//!   vector follows the patient frame, or a camera at either pole, which the
//!   orbit model cannot reach).
//!
//! ## Why the trait is sealed
//!
//! The renderer clips against `w >= near` and uses `1/w` as its depth key, so
//! it relies on clip-space `w` being the eye-space distance in front of the
//! eye. Both cameras build their projection with
//! [`transform::perspective_projection`](super::transform::perspective_projection),
//! which guarantees that. An outside implementation with any other projection
//! would silently invert depth or clip the wrong geometry, so the trait cannot be
//! implemented outside this crate.

use aequitas::systems::si::quantities::Angle;

use crate::domain::core::scalar::{Point3r, Vector3r};

use super::camera::{OrbitCamera, DEFAULT_FIELD_OF_VIEW};
use super::transform::{look_at, perspective_projection, Mat4};

mod sealed {
    /// Seals [`super::RenderView`]; see the module documentation.
    pub trait Sealed {}
}

/// A perspective viewpoint the renderer can draw from.
///
/// Sealed: see the [module documentation](self) for the clip-space contract
/// that only this crate's cameras are known to satisfy.
pub trait RenderView: sealed::Sealed {
    /// The eye position in world space.
    fn eye(&self) -> Point3r;

    /// The unit view direction, from the eye towards what it looks at.
    fn forward(&self) -> Vector3r;

    /// The near clip-plane distance, positive, in world units.
    fn near(&self) -> f64;

    /// `projection * view` for `aspect` (`width / height`), or `None` when the
    /// camera or the aspect does not define one.
    fn view_projection(&self, aspect: f64) -> Option<Mat4>;
}

impl sealed::Sealed for OrbitCamera {}

impl RenderView for OrbitCamera {
    fn eye(&self) -> Point3r {
        OrbitCamera::eye(self)
    }

    fn forward(&self) -> Vector3r {
        OrbitCamera::forward(self)
    }

    fn near(&self) -> f64 {
        OrbitCamera::near(self)
    }

    fn view_projection(&self, aspect: f64) -> Option<Mat4> {
        OrbitCamera::view_projection(self, aspect)
    }
}

/// A pinhole perspective camera given by an eye, a target, and an up vector.
///
/// Unlike [`OrbitCamera`] this has no world-up convention and no pitch clamp:
/// the up vector is whatever the host supplies, so a camera can look straight
/// down any axis as long as `up` is not parallel to the view direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookAtCamera {
    eye: Point3r,
    target: Point3r,
    up: Vector3r,
    fov_y: f64,
    near: f64,
    far: f64,
}

impl LookAtCamera {
    /// A camera at `eye` looking at `target`, with `up` resolving the roll.
    ///
    /// The field of view starts at [`DEFAULT_FIELD_OF_VIEW`] and the clip planes at
    /// `[1e-3, 1e6]`, the same defaults as [`OrbitCamera::new`]. A degenerate
    /// basis (eye on the target, or `up` parallel to the view direction) is not
    /// rejected here; [`RenderView::view_projection`] reports it as `None`, and
    /// the renderer as [`RenderError::DegenerateCamera`](super::RenderError::DegenerateCamera).
    #[must_use]
    pub fn new(eye: Point3r, target: Point3r, up: Vector3r) -> Self {
        Self {
            eye,
            target,
            up,
            fov_y: DEFAULT_FIELD_OF_VIEW.into_base(),
            near: 1.0e-3,
            far: 1.0e6,
        }
    }

    /// Builder form of the vertical field of view.
    ///
    /// An angle outside `(0, pi)` is ignored, as in
    /// [`OrbitCamera::set_field_of_view`].
    #[must_use]
    pub fn with_field_of_view(mut self, field_of_view: Angle<f64>) -> Self {
        let fov_y = field_of_view.into_base();
        if fov_y > 0.0 && fov_y < core::f64::consts::PI {
            self.fov_y = fov_y;
        }
        self
    }

    /// Builder form of the near and far clip planes.
    ///
    /// Applied only when `0 < near < far` and both are finite, as in
    /// [`OrbitCamera::set_clip_planes`].
    #[must_use]
    pub fn with_clip_planes(mut self, near: f64, far: f64) -> Self {
        if near > 0.0 && far > near && far.is_finite() {
            self.near = near;
            self.far = far;
        }
        self
    }

    /// The point the camera looks at.
    #[must_use]
    pub const fn target(&self) -> Point3r {
        self.target
    }

    /// The up vector as supplied, before orthogonalisation.
    #[must_use]
    pub const fn up(&self) -> Vector3r {
        self.up
    }

    /// The vertical field of view.
    #[must_use]
    pub const fn field_of_view(&self) -> Angle<f64> {
        Angle::from_base(self.fov_y)
    }

    /// [`Self::with_field_of_view`] in radians.
    #[deprecated(
        since = "0.14.0",
        note = "use with_field_of_view, which takes an Angle"
    )]
    #[must_use]
    pub fn with_fov_y(self, fov_y: f64) -> Self {
        self.with_field_of_view(Angle::from_base(fov_y))
    }

    /// [`Self::field_of_view`] in radians.
    #[deprecated(since = "0.14.0", note = "use field_of_view, which returns an Angle")]
    #[must_use]
    pub const fn fov_y(&self) -> f64 {
        self.fov_y
    }

    /// The far clip-plane distance.
    #[must_use]
    pub const fn far(&self) -> f64 {
        self.far
    }
}

impl sealed::Sealed for LookAtCamera {}

impl RenderView for LookAtCamera {
    fn eye(&self) -> Point3r {
        self.eye
    }

    fn forward(&self) -> Vector3r {
        (self.target - self.eye).normalize()
    }

    fn near(&self) -> f64 {
        self.near
    }

    fn view_projection(&self, aspect: f64) -> Option<Mat4> {
        Some(
            perspective_projection(self.field_of_view(), aspect, self.near, self.far)?
                * look_at(&self.eye, &self.target, &self.up)?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::render::transform::{to_homogeneous, transform};

    /// A look-at camera placed where an orbit camera's eye is must produce the
    /// same view-projection, so the two are interchangeable in the renderer.
    #[test]
    fn look_at_camera_matches_the_orbit_camera_it_imitates() {
        let mut orbit = OrbitCamera::new(Point3r::new(0.5, -0.25, 0.75), 7.0);
        orbit.orbit_by(Angle::from_base(0.8), Angle::from_base(-0.3));
        orbit.set_clip_planes(0.05, 50.0);
        let look = LookAtCamera::new(orbit.eye(), orbit.target(), Vector3r::new(0.0, 0.0, 1.0))
            .with_clip_planes(0.05, 50.0);
        let a = RenderView::view_projection(&orbit, 1.5).expect("orbit projection");
        let b = RenderView::view_projection(&look, 1.5).expect("look-at projection");
        let p = to_homogeneous(&Point3r::new(0.3, 0.2, -0.1));
        let (pa, pb) = (transform(&a, &p), transform(&b, &p));
        for i in 0..4 {
            assert!(
                (pa[i] - pb[i]).abs() < 1e-12,
                "component {i}: {pa:?} vs {pb:?}"
            );
        }
        assert!((RenderView::forward(&look) - RenderView::forward(&orbit)).norm() < 1e-12);
    }

    /// Looking straight down the up axis has no basis and is reported, not
    /// rendered.
    #[test]
    fn a_look_at_camera_parallel_to_up_has_no_projection() {
        let cam = LookAtCamera::new(
            Point3r::new(0.0, 0.0, 5.0),
            Point3r::new(0.0, 0.0, 0.0),
            Vector3r::new(0.0, 0.0, 1.0),
        );
        assert!(RenderView::view_projection(&cam, 1.0).is_none());
        // The pole is reachable with an up vector off the view axis.
        let cam = LookAtCamera::new(
            Point3r::new(0.0, 0.0, 5.0),
            Point3r::new(0.0, 0.0, 0.0),
            Vector3r::new(0.0, 1.0, 0.0),
        );
        assert!(RenderView::view_projection(&cam, 1.0).is_some());
    }

    /// Invalid builder arguments keep the previous values.
    #[test]
    fn invalid_look_at_parameters_are_ignored() {
        let cam = LookAtCamera::new(
            Point3r::new(1.0, 0.0, 0.0),
            Point3r::new(0.0, 0.0, 0.0),
            Vector3r::new(0.0, 0.0, 1.0),
        )
        .with_field_of_view(Angle::from_base(-1.0))
        .with_clip_planes(2.0, 1.0);
        assert_eq!(cam.field_of_view(), DEFAULT_FIELD_OF_VIEW);
        assert_eq!(RenderView::near(&cam), 1.0e-3);
        assert_eq!(cam.far(), 1.0e6);
    }
}
