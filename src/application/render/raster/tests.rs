//! Frame-level tests for the renderer: coverage, culling, depth, and lifecycle.

use aequitas::systems::si::quantities::Angle;

use crate::domain::core::scalar::Point3r;
use crate::domain::mesh::indexed::IndexedMesh;

use super::super::camera::OrbitCamera;
use super::error::RenderError;
use super::renderer::Renderer;
use super::settings::{CullMode, RenderSettings};
use super::stats::RenderStats;
use super::tests_support::{
    assert_coverage_agrees, camera_facing_cube, cube, cube_between, quad_facing_camera,
};
use super::MAX_PIXELS;

#[test]
fn dimensions_over_the_pixel_limit_are_refused() {
    assert!(matches!(
        Renderer::new(MAX_PIXELS as u32, 2),
        Err(RenderError::DimensionsTooLarge { .. })
    ));
    assert!(Renderer::new(64, 64).is_ok());
    // A collapsed window is legal and simply draws nothing.
    assert!(Renderer::new(0, 0).is_ok());
}

#[test]
fn render_rejects_a_short_colour_buffer() {
    let mut renderer = Renderer::new(16, 16).expect("small viewport");
    let mut color = vec![0_u32; 16 * 16 - 1];
    let mesh = cube();
    let cam = camera_facing_cube();
    let settings = RenderSettings::default();
    assert!(matches!(
        renderer.render(&mesh, &cam, &mut color, &settings),
        Err(RenderError::ColorBufferTooSmall { .. })
    ));
}

#[test]
fn a_zero_sized_viewport_renders_nothing_without_error() {
    let mut renderer = Renderer::new(0, 0).expect("collapsed viewport");
    let mut color: Vec<u32> = Vec::new();
    let stats = renderer
        .render(
            &cube(),
            &camera_facing_cube(),
            &mut color,
            &RenderSettings::default(),
        )
        .expect("a collapsed viewport is not an error");
    assert_eq!(stats, RenderStats::default());
}

/// The cube must actually be drawn: pixels differ from the background and
/// the depth buffer is populated exactly where they do.
#[test]
fn a_framed_cube_covers_pixels_and_fills_depth() {
    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let mut color = vec![0_u32; 120 * 90];
    let settings = RenderSettings::default();
    let stats = renderer
        .render(&cube(), &camera_facing_cube(), &mut color, &settings)
        .expect("render");

    assert_eq!(stats.faces_considered, 12);
    assert_eq!(stats.degenerate_faces, 0);
    assert!(
        stats.fragments_passed > 1000,
        "the cube should cover a large area, got {}",
        stats.fragments_passed
    );
    assert!(stats.triangles_rasterized >= 3);
    assert_coverage_agrees(&renderer, &color, settings.background, stats);
}

/// Culling removes triangles, not pixels: on a closed convex surface every
/// back-facing triangle is behind a front-facing one, so the image must be
/// identical. Only the *write count* may differ, because an unculled
/// back-facing fragment is written and then overwritten by the nearer
/// front-facing one at the same pixel.
#[test]
fn culling_backfaces_removes_triangles_but_not_pixels() {
    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let cam = camera_facing_cube();
    let mut culled_color = vec![0_u32; 120 * 90];
    let mut unculled_color = vec![0_u32; 120 * 90];

    let culled = renderer
        .render(&cube(), &cam, &mut culled_color, &RenderSettings::default())
        .expect("render");
    let unculled = renderer
        .render(
            &cube(),
            &cam,
            &mut unculled_color,
            &RenderSettings {
                cull: CullMode::None,
                ..RenderSettings::default()
            },
        )
        .expect("render");

    assert_eq!(culled.backface_culled + culled.triangles_rasterized, 12);
    assert_eq!(unculled.backface_culled, 0);
    assert_eq!(unculled.triangles_rasterized, 12);
    assert!(
        unculled.triangles_rasterized > culled.triangles_rasterized,
        "culling should submit fewer triangles"
    );
    assert_eq!(
        culled_color, unculled_color,
        "culling must not change a single pixel"
    );
    // Every pixel the culled pass fills is also filled by the unculled pass,
    // so dropping back faces can never lower the write count. It is not an
    // equality: a back-facing fragment is only *written* when it is drawn
    // before the nearer front-facing one, so the excess depends on face
    // order.
    assert!(
        unculled.fragments_passed >= culled.fragments_passed,
        "unculled writes {} should be at least the culled {}",
        unculled.fragments_passed,
        culled.fragments_passed
    );
}

/// A face with three identical positions has no normal and must be skipped
/// rather than producing a NaN transform.
#[test]
fn a_degenerate_face_is_counted_and_skipped() {
    let mut mesh = IndexedMesh::new();
    let v = mesh.add_vertex_pos(Point3r::new(0.0, 0.0, 0.0));
    mesh.add_face(v, v, v);
    let mut renderer = Renderer::new(32, 32).expect("viewport");
    let mut color = vec![0_u32; 32 * 32];
    let stats = renderer
        .render(
            &mesh,
            &camera_facing_cube(),
            &mut color,
            &RenderSettings::default(),
        )
        .expect("render");
    assert_eq!(stats.degenerate_faces, 1);
    assert_eq!(stats.triangles_rasterized, 0);
    assert_eq!(stats.fragments_passed, 0);
}

/// A camera inside a closed mesh draws nothing while back-face culling is
/// on: every front-facing face is behind the eye, and every face in front of
/// the eye is back-facing. Pinned because it is the blank frame a host has
/// to be able to explain rather than report as a renderer failure, and
/// because the same scene drawn without culling is not blank.
#[test]
fn a_camera_inside_a_closed_mesh_draws_nothing_while_culling() {
    let mut cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 0.2);
    cam.orbit_by(Angle::from_base(0.6), Angle::from_base(0.4));
    cam.set_clip_planes(0.1, 100.0);
    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let mut color = vec![0_u32; 120 * 90];

    let culled = renderer
        .render(&cube(), &cam, &mut color, &RenderSettings::default())
        .expect("render");
    assert_eq!(
        culled.fragments_passed, 0,
        "inside the cube every face in front of the eye is back-facing"
    );

    // Without culling the far interior walls are visible. The walls between
    // the eye and the target are behind the eye, so this is also a
    // near-plane clipping case.
    let unculled = renderer
        .render(
            &cube(),
            &cam,
            &mut color,
            &RenderSettings {
                cull: CullMode::None,
                ..RenderSettings::default()
            },
        )
        .expect("render");
    assert!(
        unculled.near_plane_clipped > 0,
        "the walls behind the eye must be clipped"
    );
    assert!(
        unculled.fragments_passed > 0,
        "the far interior walls are in front of the eye"
    );
    assert_coverage_agrees(
        &renderer,
        &color,
        RenderSettings::default().background,
        unculled,
    );
}

/// Geometry entirely behind the eye has `w < near` at every vertex, so it
/// must be clipped away rather than projected through the origin.
#[test]
fn geometry_behind_the_camera_is_clipped_away() {
    let mut mesh = IndexedMesh::new();
    // The default camera sits at x = +6 looking towards -x, so a quad at
    // x = +10 is behind the eye.
    quad_facing_camera(&mut mesh, 10.0);
    let mut cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 6.0);
    cam.set_clip_planes(0.1, 100.0);

    let mut renderer = Renderer::new(64, 64).expect("viewport");
    let mut color = vec![0_u32; 64 * 64];
    let stats = renderer
        .render(
            &mesh,
            &cam,
            &mut color,
            &RenderSettings {
                cull: CullMode::None,
                ..RenderSettings::default()
            },
        )
        .expect("render");

    assert_eq!(stats.near_plane_clipped, 2, "both faces are behind the eye");
    assert_eq!(stats.triangles_rasterized, 0);
    assert_eq!(stats.fragments_passed, 0);
    assert!(color
        .iter()
        .all(|&p| p == RenderSettings::default().background.to_argb32()));
}

/// Geometry outside the frustum but in front of the camera must also draw
/// nothing, without being mistaken for a clipping failure.
#[test]
fn geometry_outside_the_frustum_draws_nothing() {
    let mut cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
    cam.set_clip_planes(0.1, 100.0);
    // Pan the target far along the camera's up vector so the cube leaves
    // the viewport entirely.
    cam.pan_world(0.0, 10_000.0);
    let mut renderer = Renderer::new(60, 60).expect("viewport");
    let mut color = vec![0_u32; 60 * 60];
    let stats = renderer
        .render(&cube(), &cam, &mut color, &RenderSettings::default())
        .expect("render");
    assert_eq!(stats.fragments_passed, 0);
    assert_eq!(
        stats.near_plane_clipped, 0,
        "the cube is in front of the camera, just off screen"
    );
}

/// A camera whose eye rounds to its target has no view direction, and that
/// must be reported rather than rendered as garbage.
#[test]
fn a_camera_with_no_view_direction_is_reported() {
    // At this magnitude a distance of 1e-9 is below the representable
    // offset from the target, so `eye` equals `target` exactly.
    let cam = OrbitCamera::new(Point3r::new(1.0e300, 0.0, 0.0), 1.0e-9);
    assert!(cam.view().is_none(), "the eye rounds onto the target");

    let mut renderer = Renderer::new(8, 8).expect("viewport");
    let mut color = vec![0_u32; 64];
    assert!(matches!(
        renderer.render(&cube(), &cam, &mut color, &RenderSettings::default()),
        Err(RenderError::DegenerateCamera)
    ));
}

/// Two coplanar quads at different depths must resolve by depth, not by
/// submission order: the nearer one wins.
#[test]
fn depth_resolves_occlusion_independently_of_submission_order() {
    let mut mesh = IndexedMesh::new();
    quad_facing_camera(&mut mesh, 0.0); // 6 units from the eye
    quad_facing_camera(&mut mesh, -1.0); // 7 units from the eye

    let mut cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 6.0);
    cam.set_clip_planes(0.1, 100.0);
    let mut renderer = Renderer::new(40, 40).expect("viewport");
    let mut color = vec![0_u32; 40 * 40];
    renderer
        .render(
            &mesh,
            &cam,
            &mut color,
            &RenderSettings {
                cull: CullMode::None,
                ..RenderSettings::default()
            },
        )
        .expect("render");

    // The centre pixel is covered by both quads; the nearer one must win,
    // so its depth key is the larger of 1/6 and 1/7.
    let centre = 20 * 40 + 20;
    let depth = renderer.depth()[centre];
    assert!(
        depth > 1.0 / 6.5 && depth < 1.0 / 5.5,
        "the centre should hold the near quad at 1/6, got {depth}"
    );
}

/// A mesh drawn twice must produce identical output: nothing in the
/// rasteriser may depend on previous frame state beyond the depth buffer,
/// which is cleared.
#[test]
fn rendering_is_deterministic_across_frames() {
    let mut renderer = Renderer::new(64, 48).expect("viewport");
    let cam = camera_facing_cube();
    let settings = RenderSettings::default();
    let mut first = vec![0_u32; 64 * 48];
    let mut second = vec![0_u32; 64 * 48];
    let a = renderer
        .render(&cube(), &cam, &mut first, &settings)
        .expect("render");
    let b = renderer
        .render(&cube(), &cam, &mut second, &settings)
        .expect("render");
    assert_eq!(a, b);
    assert_eq!(first, second);
}

/// Resizing must keep the frame consistent: the depth buffer is resized
/// with the colour buffer, so a stale pixel cannot survive a resize.
#[test]
fn resizing_reallocates_depth_and_clears_it() {
    let mut renderer = Renderer::new(32, 32).expect("viewport");
    let mut color = vec![0_u32; 32 * 32];
    renderer
        .render(
            &cube(),
            &camera_facing_cube(),
            &mut color,
            &RenderSettings::default(),
        )
        .expect("render");
    assert!(renderer.depth().iter().any(|&d| d > 0.0));

    renderer.resize(64, 48).expect("resize");
    assert_eq!(renderer.depth().len(), 64 * 48);
    assert!(
        renderer.depth().iter().all(|&d| d == 0.0),
        "a resize must not leave depth from the previous size"
    );

    let mut color = vec![0_u32; 64 * 48];
    let stats = renderer
        .render(
            &cube(),
            &camera_facing_cube(),
            &mut color,
            &RenderSettings::default(),
        )
        .expect("render");
    assert!(stats.fragments_passed > 0);
}

fn make_quad(x_depth: f64, half: f64) -> IndexedMesh<f64> {
    let mut mesh = IndexedMesh::new();
    let v0 = mesh.add_vertex_pos(Point3r::new(x_depth, -half, -half));
    let v1 = mesh.add_vertex_pos(Point3r::new(x_depth, half, -half));
    let v2 = mesh.add_vertex_pos(Point3r::new(x_depth, half, half));
    let v3 = mesh.add_vertex_pos(Point3r::new(x_depth, -half, half));
    mesh.add_face(v0, v1, v2);
    mesh.add_face(v0, v2, v3);
    mesh
}

#[test]
fn multi_mesh_shares_depth_buffer_for_occlusion() {
    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let mut color = vec![0_u32; 120 * 90];
    let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
    // Near red quad at x = +1.5 (closer to eye at +x), far blue quad at x = -1.5.
    let near_quad = make_quad(1.5, 1.0);
    let far_quad = make_quad(-1.5, 1.0);

    renderer
        .clear(&mut color, super::color::Rgba8::BLACK)
        .expect("clear");
    let far_opts = super::settings::DrawOptions::default()
        .with_color(super::color::Rgba8::rgb(0, 0, 255))
        .with_cull(CullMode::None);
    let near_opts = super::settings::DrawOptions::default()
        .with_color(super::color::Rgba8::rgb(255, 0, 0))
        .with_cull(CullMode::None);

    // Draw near first, then far — far must NOT overwrite near!
    renderer
        .draw_mesh(&near_quad, &cam, &mut color, &near_opts)
        .expect("near");
    renderer
        .draw_mesh(&far_quad, &cam, &mut color, &far_opts)
        .expect("far");

    let center = color[45 * 120 + 60];
    let r = (center >> 16) & 0xFF;
    let b = center & 0xFF;
    assert!(
        r > b,
        "near red quad must occlude far blue quad: 0x{center:08X}"
    );
}

#[test]
fn translucent_shell_blends_over_inner_mesh_without_depth_write() {
    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let mut color = vec![0_u32; 120 * 90];
    let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
    let inner_red = make_quad(0.0, 1.0);
    let shell_blue = make_quad(1.5, 1.5);
    let front_green = make_quad(3.0, 0.2);

    renderer
        .clear(&mut color, super::color::Rgba8::BLACK)
        .expect("clear");
    renderer
        .draw_mesh(
            &inner_red,
            &cam,
            &mut color,
            &super::settings::DrawOptions::default()
                .with_color(super::color::Rgba8::rgb(255, 0, 0))
                .with_cull(CullMode::None),
        )
        .expect("inner");
    let depth_after_opaque = renderer.depth().to_vec();

    renderer
        .draw_mesh(
            &shell_blue,
            &cam,
            &mut color,
            &super::settings::DrawOptions::translucent(super::color::Rgba8::rgba(0, 0, 255, 128))
                .with_cull(CullMode::None),
        )
        .expect("shell");
    assert_eq!(
        renderer.depth(),
        depth_after_opaque.as_slice(),
        "translucent pass must not write depth"
    );

    // Sample a pixel covered by both inner red and translucent blue shell (outside front green).
    let blended = color[36 * 120 + 60];
    let r = (blended >> 16) & 0xFF;
    let b = blended & 0xFF;
    assert!(
        r > 30 && b > 30,
        "expected blended red+blue pixel, got 0x{blended:08X}"
    );

    // Now draw an opaque green quad in front of the shell — depth test lets it win cleanly.
    renderer
        .draw_mesh(
            &front_green,
            &cam,
            &mut color,
            &super::settings::DrawOptions::default()
                .with_color(super::color::Rgba8::rgb(0, 255, 0))
                .with_cull(CullMode::None),
        )
        .expect("front");
    let center = color[45 * 120 + 60];
    let g = (center >> 8) & 0xFF;
    assert!(
        g > 150,
        "front opaque green quad must occlude shell/inner: 0x{center:08X}"
    );
}

#[test]
fn smooth_shading_varies_across_curved_normals() {
    use crate::domain::core::scalar::Vector3r;
    let mut mesh = IndexedMesh::new();
    let a = mesh.add_vertex(
        Point3r::new(0.0, -1.0, -1.0),
        Vector3r::new(0.5, -0.8, -0.2).normalize(),
    );
    let b = mesh.add_vertex(
        Point3r::new(0.0, 1.0, -1.0),
        Vector3r::new(1.0, 0.2, 0.0).normalize(),
    );
    let c = mesh.add_vertex(
        Point3r::new(0.0, 0.0, 1.0),
        Vector3r::new(0.3, 0.1, 0.95).normalize(),
    );
    mesh.add_face(a, b, c);

    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let mut color = vec![0_u32; 120 * 90];
    let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 4.0);
    let bg = super::color::Rgba8::BLACK;
    renderer.clear(&mut color, bg).expect("clear");
    renderer
        .draw_mesh(
            &mesh,
            &cam,
            &mut color,
            &super::settings::DrawOptions::default()
                .with_color(super::color::Rgba8::rgb(200, 220, 240))
                .with_cull(CullMode::None)
                .with_shading(super::settings::ShadingMode::Smooth),
        )
        .expect("smooth");

    let mut unique = std::collections::HashSet::new();
    let bg_word = bg.to_argb32();
    for &px in &color {
        if px != bg_word {
            unique.insert(px);
        }
    }
    assert!(
        unique.len() > 8,
        "smooth shading should produce a gradient, got {} unique shades",
        unique.len()
    );
}

#[test]
fn line_and_point_overlays_respect_depth_occlusion() {
    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let mut color = vec![0_u32; 120 * 90];
    let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
    let blocker = make_quad(1.5, 2.0);
    renderer
        .clear(&mut color, super::color::Rgba8::BLACK)
        .expect("clear");
    renderer
        .draw_mesh(
            &blocker,
            &cam,
            &mut color,
            &super::settings::DrawOptions::default()
                .with_color(super::color::Rgba8::rgb(40, 40, 40))
                .with_cull(CullMode::None),
        )
        .expect("blocker");

    // Line & point behind blocker (x = -1.0 < 1.5) must be occluded when depth_test = true.
    let hidden_lines = renderer
        .draw_lines(
            &[(Point3r::new(-1.0, -0.5, 0.0), Point3r::new(-1.0, 0.5, 0.0))],
            &cam,
            &mut color,
            super::color::Rgba8::rgb(0, 255, 255),
            2,
            true,
        )
        .expect("hidden line");
    assert_eq!(hidden_lines, 0, "line behind blocker must be occluded");

    let hidden_pts = renderer
        .draw_points(
            &[Point3r::new(-1.0, 0.0, 0.0)],
            &cam,
            &mut color,
            super::color::Rgba8::WHITE,
            Some(super::color::Rgba8::BLACK),
            3,
            true,
        )
        .expect("hidden pt");
    assert_eq!(hidden_pts, 0, "point behind blocker must be occluded");

    // Line & point in front of blocker (x = +2.5 > 1.5) must draw cleanly.
    let vis_lines = renderer
        .draw_lines(
            &[(Point3r::new(2.5, -0.5, 0.0), Point3r::new(2.5, 0.5, 0.0))],
            &cam,
            &mut color,
            super::color::Rgba8::rgb(0, 255, 255),
            2,
            true,
        )
        .expect("visible line");
    assert!(vis_lines > 0);
    let vis_pts = renderer
        .draw_points(
            &[Point3r::new(2.5, 0.0, 0.0)],
            &cam,
            &mut color,
            super::color::Rgba8::WHITE,
            Some(super::color::Rgba8::BLACK),
            3,
            true,
        )
        .expect("visible pt");
    assert!(vis_pts > 0);
}

#[test]
fn pick_mesh_hits_exact_surface_and_misses_background() {
    let quad = make_quad(1.5, 1.0);
    let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
    let hit = super::renderer::pick_mesh(&quad, &cam, 60.0, 45.0, 120, 90)
        .expect("center ray should hit quad");
    assert!((hit.point.x - 1.5).abs() < 1.0e-6, "x={}", hit.point.x);
    assert!(hit.point.y.abs() < 1.0e-6, "y={}", hit.point.y);
    assert!(hit.point.z.abs() < 1.0e-6, "z={}", hit.point.z);
    assert!(
        (hit.distance - 6.5).abs() < 1.0e-6,
        "distance={}",
        hit.distance
    );

    assert!(super::renderer::pick_mesh(&quad, &cam, 2.0, 2.0, 120, 90).is_none());
}

/// Regression for gaia#327. Under a perspective camera a face is front-facing
/// when the eye is on its outward side, not when its normal opposes the view
/// axis. A closed cube beside the view axis has a side face (`-y`) whose
/// normal is perpendicular to the view axis but which faces the eye; the old
/// `n · forward >= 0` test culled it and the background showed through 490 of
/// its pixels. On a closed, outward-wound mesh back-face culling must not
/// change a single pixel.
#[test]
fn culling_an_off_axis_closed_mesh_keeps_every_visible_face() {
    let mesh = cube_between([-1.0, 2.0, -1.0], [1.0, 4.0, 1.0]);
    let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 10.0);
    let mut renderer = Renderer::new(200, 200).expect("viewport");
    let mut culled_color = vec![0_u32; 200 * 200];
    let mut unculled_color = vec![0_u32; 200 * 200];

    let culled = renderer
        .render(&mesh, &cam, &mut culled_color, &RenderSettings::default())
        .expect("render");
    renderer
        .render(
            &mesh,
            &cam,
            &mut unculled_color,
            &RenderSettings {
                cull: CullMode::None,
                ..RenderSettings::default()
            },
        )
        .expect("render");

    let background = RenderSettings::default().background.to_argb32();
    let covered = |c: &[u32]| c.iter().filter(|&&p| p != background).count();
    assert_eq!(
        covered(&culled_color),
        covered(&unculled_color),
        "back-face culling uncovered pixels of a visible face"
    );
    // From (10, 0, 0) only the +x and -y faces face the eye.
    assert_eq!(
        culled.backface_culled, 8,
        "four faces (eight triangles) face away from the eye"
    );
    assert_eq!(
        culled_color, unculled_color,
        "culling must not change a single pixel of a closed mesh"
    );
}
