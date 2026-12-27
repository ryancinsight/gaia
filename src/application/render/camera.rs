//! An orbit camera: the model stays put, the camera swings around it.
//!
//! This is the interaction model a mesh viewer needs — drag to rotate, drag to
//! pan, scroll to dolly — expressed as *semantic* operations (`orbit_by`, `pan`,
//! `dolly`, `fit`) rather than as event handling. Mapping a host's mouse and
//! keyboard events onto those operations belongs to the host, so this type
//! never sees a window, a pixel coordinate space, or an event enum.
//!
//! ## Frame
//!
//! The world is z-up, matching the CFD and millifluidic meshes this crate
//! produces. The azimuth `a` (yaw) turns about the world z axis and the elevation
//! `e` (pitch) raises the eye above or below the target plane. The eye sits at
//!
//! ```text
//! eye = target + distance * (cos(e)cos(a), cos(e)sin(a), sin(e))
//! ```
//!
//! The elevation is clamped just short of ±90°: at exactly vertical the view
//! direction is parallel to the world up vector, the camera's right vector
//! vanishes, and the view matrix is undefined.

use aequitas::systems::si::quantities::Angle;

use crate::domain::core::scalar::{Point3r, Vector3r};
use crate::domain::geometry::aabb::Aabb;

use super::transform::{look_at, perspective_projection, Mat4};

/// Default vertical field of view, 45°.
pub const DEFAULT_FIELD_OF_VIEW: Angle<f64> = Angle::from_base(core::f64::consts::FRAC_PI_4);

/// Default vertical field of view in radians.
#[deprecated(since = "0.14.0", note = "use DEFAULT_FIELD_OF_VIEW")]
pub const DEFAULT_FOV_Y: f64 = *DEFAULT_FIELD_OF_VIEW.as_base();

/// Pitch is clamped this far short of vertical.
const PITCH_LIMIT: f64 = core::f64::consts::FRAC_PI_2 - 1.0e-3;

/// Nearest distance the camera may dolly to.
const MIN_DISTANCE: f64 = 1.0e-9;

/// Farthest distance the camera may dolly to.
const MAX_DISTANCE: f64 = 1.0e12;

/// Multiplier applied per dolly step, so zooming is geometric and reversible.
const DOLLY_STEP: f64 = 0.9;

/// An orbit camera looking at `target` from `distance` away.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    target: Point3r,
    distance: f64,
    // Radians: every use is a trigonometric kernel.
    yaw: f64,
    pitch: f64,
    fov_y: f64,
    near: f64,
    far: f64,
}

impl OrbitCamera {
    /// Create a camera at `target + distance * (1, 0, 0)`, looking down `-x` at
    /// `target`.
    ///
    /// `distance` is clamped into the camera's usable range; a non-finite or
    /// non-positive value falls back to the far end of that range rather than
    /// producing an unusable camera.
    #[must_use]
    pub fn new(target: Point3r, distance: f64) -> Self {
        Self {
            target,
            distance: clamp_distance(distance),
            yaw: 0.0,
            pitch: 0.0,
            fov_y: DEFAULT_FIELD_OF_VIEW.into_base(),
            near: 1.0e-3,
            far: 1.0e6,
        }
    }

    /// Set the vertical field of view.
    ///
    /// An angle outside `(0, pi)` is rejected and the previous field of view is
    /// kept, because a degenerate frustum has no projection to render with.
    ///
    /// # Example
    ///
    /// ```
    /// use aequitas::systems::si::{quantities::Angle, units::Degree};
    /// use gaia::application::render::OrbitCamera;
    /// use gaia::domain::core::scalar::Point3r;
    ///
    /// let mut camera = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 10.0);
    /// camera.set_field_of_view(Angle::from_unit::<Degree>(60.0));
    /// assert_eq!(camera.field_of_view(), Angle::from_base(60.0_f64.to_radians()));
    /// ```
    pub fn set_field_of_view(&mut self, field_of_view: Angle<f64>) {
        let fov_y = field_of_view.into_base();
        if fov_y > 0.0 && fov_y < core::f64::consts::PI {
            self.fov_y = fov_y;
        }
    }

    /// Builder form of [`Self::set_field_of_view`].
    #[must_use]
    pub fn with_field_of_view(mut self, field_of_view: Angle<f64>) -> Self {
        self.set_field_of_view(field_of_view);
        self
    }

    /// [`Self::set_field_of_view`] in radians.
    #[deprecated(since = "0.14.0", note = "use set_field_of_view, which takes an Angle")]
    pub fn set_fov_y(&mut self, fov_y: f64) {
        self.set_field_of_view(Angle::from_base(fov_y));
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

    /// Set the near and far clip planes.
    ///
    /// The pair is applied only when it is usable (`0 < near < far`, both
    /// finite); otherwise the previous planes are kept.
    pub fn set_clip_planes(&mut self, near: f64, far: f64) {
        if near > 0.0 && far > near && far.is_finite() {
            self.near = near;
            self.far = far;
        }
    }

    /// Builder form of [`Self::set_clip_planes`].
    #[must_use]
    pub fn with_clip_planes(mut self, near: f64, far: f64) -> Self {
        self.set_clip_planes(near, far);
        self
    }

    /// The point the camera looks at.
    #[must_use]
    pub const fn target(&self) -> Point3r {
        self.target
    }

    /// The eye's distance from the target.
    #[must_use]
    pub const fn distance(&self) -> f64 {
        self.distance
    }

    /// The angle of the eye about the world z axis, from +x towards +y (yaw), in
    /// `(-pi, pi]`.
    #[must_use]
    pub const fn azimuth(&self) -> Angle<f64> {
        Angle::from_base(self.yaw)
    }

    /// The angle of the eye above the target plane (pitch), clamped just short of
    /// vertical.
    #[must_use]
    pub const fn elevation(&self) -> Angle<f64> {
        Angle::from_base(self.pitch)
    }

    /// The vertical field of view.
    #[must_use]
    pub const fn field_of_view(&self) -> Angle<f64> {
        Angle::from_base(self.fov_y)
    }

    /// [`Self::azimuth`] in radians.
    #[deprecated(since = "0.14.0", note = "use azimuth, which returns an Angle")]
    #[must_use]
    pub const fn yaw(&self) -> f64 {
        self.yaw
    }

    /// [`Self::elevation`] in radians.
    #[deprecated(since = "0.14.0", note = "use elevation, which returns an Angle")]
    #[must_use]
    pub const fn pitch(&self) -> f64 {
        self.pitch
    }

    /// [`Self::field_of_view`] in radians.
    #[deprecated(since = "0.14.0", note = "use field_of_view, which returns an Angle")]
    #[must_use]
    pub const fn fov_y(&self) -> f64 {
        self.fov_y
    }

    /// The near clip plane.
    #[must_use]
    pub const fn near(&self) -> f64 {
        self.near
    }

    /// The far clip plane.
    #[must_use]
    pub const fn far(&self) -> f64 {
        self.far
    }

    /// The unit vector from the target towards the eye.
    #[must_use]
    pub fn offset_direction(&self) -> Vector3r {
        let cos_pitch = self.pitch.cos();
        Vector3r::new(
            cos_pitch * self.yaw.cos(),
            cos_pitch * self.yaw.sin(),
            self.pitch.sin(),
        )
    }

    /// The eye position.
    #[must_use]
    pub fn eye(&self) -> Point3r {
        self.target + self.offset_direction() * self.distance
    }

    /// The unit view direction, from the eye towards the target.
    #[must_use]
    pub fn forward(&self) -> Vector3r {
        -self.offset_direction()
    }

    /// The camera's right vector, parallel to the image plane.
    #[must_use]
    pub fn right(&self) -> Vector3r {
        self.forward()
            .cross(Vector3r::new(0.0, 0.0, 1.0))
            .normalize()
    }

    /// The camera's up vector, parallel to the image plane.
    #[must_use]
    pub fn up(&self) -> Vector3r {
        self.right().cross(self.forward())
    }

    /// The view matrix, or `None` if the basis is degenerate.
    #[must_use]
    pub fn view(&self) -> Option<Mat4> {
        look_at(&self.eye(), &self.target, &Vector3r::new(0.0, 0.0, 1.0))
    }

    /// The projection matrix for the given `aspect` (`width / height`).
    #[must_use]
    pub fn projection(&self, aspect: f64) -> Option<Mat4> {
        perspective_projection(self.field_of_view(), aspect, self.near, self.far)
    }

    /// The combined view-projection matrix for the given `aspect`.
    ///
    /// The projection is applied *after* the view, so this is
    /// `projection * view`. A point is transformed as `(P * V) * p`, which is
    /// `P * (V * p)` — world to eye, then eye to clip.
    #[must_use]
    pub fn view_projection(&self, aspect: f64) -> Option<Mat4> {
        Some(self.projection(aspect)? * self.view()?)
    }

    /// Set the azimuth, wrapped, and the elevation, clamped. An angle that is not
    /// finite leaves its old value.
    pub fn set_orientation(&mut self, azimuth: Angle<f64>, elevation: Angle<f64>) {
        let (yaw, pitch) = (azimuth.into_base(), elevation.into_base());
        if yaw.is_finite() {
            self.yaw = wrap_angle(yaw);
        }
        if pitch.is_finite() {
            self.pitch = pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        }
    }

    /// [`Self::set_orientation`] in radians.
    #[deprecated(since = "0.14.0", note = "use set_orientation, which takes two Angles")]
    pub fn set_angles(&mut self, yaw: f64, pitch: f64) {
        self.set_orientation(Angle::from_base(yaw), Angle::from_base(pitch));
    }

    /// Set the point the camera looks at. Non-finite coordinates are ignored.
    pub fn set_target(&mut self, target: Point3r) {
        if target.x.is_finite() && target.y.is_finite() && target.z.is_finite() {
            self.target = target;
        }
    }

    /// Set the eye distance from the target, clamped into the usable range.
    /// Non-finite or non-positive values are ignored.
    pub fn set_distance(&mut self, distance: f64) {
        if distance.is_finite() && distance > 0.0 {
            self.distance = clamp_distance(distance);
        }
    }

    /// Construct the world-space picking ray `(origin, unit_dir)` passing
    /// through viewport pixel `(px, py)` (top-down coordinates matching
    /// [`super::raster::Renderer`]).
    ///
    /// Returns `None` when the viewport is degenerate or the inputs are non-finite.
    #[must_use]
    pub fn pixel_ray(
        &self,
        px: f64,
        py: f64,
        width: u32,
        height: u32,
    ) -> Option<(Point3r, Vector3r)> {
        if width == 0 || height == 0 || !px.is_finite() || !py.is_finite() {
            return None;
        }
        let w = f64::from(width);
        let h = f64::from(height);
        let aspect = w / h;
        let ndc_x = (2.0 * px / w) - 1.0;
        let ndc_y = 1.0 - (2.0 * py / h);
        let tan_half_y = (self.fov_y * 0.5).tan();
        let tan_half_x = tan_half_y * aspect;
        let forward = self.forward();
        let right = self.right();
        let up = self.up();
        if !forward.x.is_finite() || !right.x.is_finite() || !up.x.is_finite() {
            return None;
        }
        let dir = (forward + right * (ndc_x * tan_half_x) + up * (ndc_y * tan_half_y)).normalize();
        if !dir.x.is_finite() || !dir.y.is_finite() || !dir.z.is_finite() {
            return None;
        }
        Some((self.eye(), dir))
    }

    /// Rotate the eye about the target by a change of azimuth and of elevation.
    ///
    /// The elevation is clamped; the azimuth wraps, and is kept in `(-pi, pi]` so
    /// a long drag cannot drift into accumulating rounding error. A change that is
    /// not finite is ignored.
    pub fn orbit_by(&mut self, azimuth: Angle<f64>, elevation: Angle<f64>) {
        let (delta_yaw, delta_pitch) = (azimuth.into_base(), elevation.into_base());
        if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
            return;
        }
        self.yaw = wrap_angle(self.yaw + delta_yaw);
        self.pitch = (self.pitch + delta_pitch).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// [`Self::orbit_by`] in radians.
    #[deprecated(since = "0.14.0", note = "use orbit_by, which takes two Angles")]
    pub fn orbit(&mut self, delta_yaw: f64, delta_pitch: f64) {
        self.orbit_by(Angle::from_base(delta_yaw), Angle::from_base(delta_pitch));
    }

    /// Translate the target within the camera's image plane.
    ///
    /// `right` and `up` are in world units.
    pub fn pan_world(&mut self, right: f64, up: f64) {
        if !right.is_finite() || !up.is_finite() {
            return;
        }
        self.target = self.target + self.right() * right + self.up() * up;
    }

    /// Translate the target so a mouse drag of `(dx, dy)` pixels tracks the
    /// model, for a viewport `viewport_height` pixels tall.
    ///
    /// Screen `y` grows downward, so a downward drag moves the target up in
    /// world space, which is what makes the model follow the cursor.
    pub fn pan_pixels(&mut self, dx: f64, dy: f64, viewport_height: u32) {
        if viewport_height == 0 {
            return;
        }
        let height = f64::from(viewport_height);
        // World units per pixel on the plane through the target.
        let units_per_pixel = 2.0 * self.distance * (self.fov_y * 0.5).tan() / height;
        self.pan_world(-dx * units_per_pixel, dy * units_per_pixel);
    }

    /// Multiply the eye distance by `factor`.
    ///
    /// Clamped to the camera's usable range; a non-finite factor is ignored.
    pub fn dolly(&mut self, factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        self.distance = clamp_distance(self.distance * factor);
    }

    /// Dolly by `steps` scroll notches; positive zooms in.
    pub fn zoom_steps(&mut self, steps: f64) {
        if !steps.is_finite() {
            return;
        }
        self.dolly(DOLLY_STEP.powf(steps));
    }

    /// Frame a sphere of `radius` about `center` from the current angles.
    ///
    /// This is the framing primitive. A box is framed through its circumscribed
    /// sphere (see [`Self::fit`]), and a caller holding a bounding sphere — a
    /// mesh's, or one fitted to a point set — can frame it without inventing a
    /// box around it.
    ///
    /// The clip planes are reset from the resulting distance, because a viewer
    /// that frames a small part after a large one needs a near plane tight
    /// enough to keep depth precision. The distance is chosen from the
    /// *narrower* of the horizontal and vertical half-angles, so a wide sphere
    /// in a tall viewport is still fully framed.
    ///
    /// A non-positive or non-finite radius, or an unusable `aspect`
    /// (non-finite or `<= 0`), leaves the camera unchanged.
    pub fn fit_sphere(&mut self, center: Point3r, radius: f64, aspect: f64) {
        if !radius.is_finite() || radius <= 0.0 || aspect.is_nan() || aspect <= 0.0 {
            return;
        }
        let half_fov_y = self.fov_y * 0.5;
        let half_fov_x = (half_fov_y.tan() * aspect).atan();
        let half_fov = half_fov_x.min(half_fov_y);
        let sin_half = half_fov.sin();
        if sin_half.is_nan() || sin_half <= 0.0 {
            return;
        }
        // A small margin keeps the silhouette off the viewport edge.
        let distance = clamp_distance(radius / sin_half * 1.1);
        self.target = center;
        self.distance = distance;
        self.near = (distance * 1.0e-3).max(1.0e-9);
        self.far = (distance + radius * 4.0).max(self.near * 1.0e3);
    }

    /// Frame `bounds` so the whole box is visible from the current angles.
    ///
    /// The box is framed through its circumscribed sphere, so this is
    /// [`Self::fit_sphere`] with the half-diagonal as the radius.
    ///
    /// An empty or degenerate box leaves the camera unchanged.
    pub fn fit(&mut self, bounds: &Aabb<f64>, aspect: f64) {
        let half = (bounds.max - bounds.min) * 0.5;
        self.fit_sphere(bounds.center(), half.norm(), aspect);
    }
}

/// Clamp a distance into the camera's usable range, mapping non-finite and
/// non-positive values to the far end rather than leaving a broken camera.
fn clamp_distance(distance: f64) -> f64 {
    if !distance.is_finite() || distance <= 0.0 {
        return MAX_DISTANCE;
    }
    distance.clamp(MIN_DISTANCE, MAX_DISTANCE)
}

/// Wrap an angle into `(-pi, pi]`.
fn wrap_angle(angle: f64) -> f64 {
    let two_pi = core::f64::consts::TAU;
    let mut wrapped = angle % two_pi;
    if wrapped > core::f64::consts::PI {
        wrapped -= two_pi;
    } else if wrapped <= -core::f64::consts::PI {
        wrapped += two_pi;
    }
    wrapped
}

#[cfg(test)]
mod tests;
