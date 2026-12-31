//! Continuation of the `tests.rs` tests, split to keep each file under the size budget.

use super::*;

#[test]
fn translucent_shell_blends_over_inner_mesh_without_depth_write() {
    let mut renderer = Renderer::new(120, 90).expect("viewport");
    let mut color = vec![0_u32; 120 * 90];
    let cam = OrbitCamera::new(Point3r::new(0.0, 0.0, 0.0), 8.0);
    let inner_red = make_quad(0.0, 1.0);
    let shell_blue = make_quad(1.5, 1.5);
    let front_green = make_quad(3.0, 0.2);

    renderer
        .clear(&mut color, super::super::color::Rgba8::BLACK)
        .expect("clear");
    renderer
        .draw_mesh(
            &inner_red,
            &cam,
            &mut color,
            &super::super::settings::DrawOptions::default()
                .with_color(super::super::color::Rgba8::rgb(255, 0, 0))
                .with_cull(CullMode::None),
        )
        .expect("inner");
    let depth_after_opaque = renderer.depth().to_vec();

    renderer
        .draw_mesh(
            &shell_blue,
            &cam,
            &mut color,
            &super::super::settings::DrawOptions::translucent(super::super::color::Rgba8::rgba(
                0, 0, 255, 128,
            ))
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
            &super::super::settings::DrawOptions::default()
                .with_color(super::super::color::Rgba8::rgb(0, 255, 0))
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
    let bg = super::super::color::Rgba8::BLACK;
    renderer.clear(&mut color, bg).expect("clear");
    renderer
        .draw_mesh(
            &mesh,
            &cam,
            &mut color,
            &super::super::settings::DrawOptions::default()
                .with_color(super::super::color::Rgba8::rgb(200, 220, 240))
                .with_cull(CullMode::None)
                .with_shading(super::super::settings::ShadingMode::Smooth),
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
        .clear(&mut color, super::super::color::Rgba8::BLACK)
        .expect("clear");
    renderer
        .draw_mesh(
            &blocker,
            &cam,
            &mut color,
            &super::super::settings::DrawOptions::default()
                .with_color(super::super::color::Rgba8::rgb(40, 40, 40))
                .with_cull(CullMode::None),
        )
        .expect("blocker");

    // Line & point behind blocker (x = -1.0 < 1.5) must be occluded when depth_test = true.
    let hidden_lines = renderer
        .draw_lines(
            &[(Point3r::new(-1.0, -0.5, 0.0), Point3r::new(-1.0, 0.5, 0.0))],
            &cam,
            &mut color,
            super::super::color::Rgba8::rgb(0, 255, 255),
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
            super::super::color::Rgba8::WHITE,
            Some(super::super::color::Rgba8::BLACK),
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
            super::super::color::Rgba8::rgb(0, 255, 255),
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
            super::super::color::Rgba8::WHITE,
            Some(super::super::color::Rgba8::BLACK),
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
    let hit = super::super::renderer::pick_mesh(&quad, &cam, 60.0, 45.0, 120, 90)
        .expect("center ray should hit quad");
    assert!((hit.point.x - 1.5).abs() < 1.0e-6, "x={}", hit.point.x);
    assert!(hit.point.y.abs() < 1.0e-6, "y={}", hit.point.y);
    assert!(hit.point.z.abs() < 1.0e-6, "z={}", hit.point.z);
    assert!(
        (hit.distance - 6.5).abs() < 1.0e-6,
        "distance={}",
        hit.distance
    );

    assert!(super::super::renderer::pick_mesh(&quad, &cam, 2.0, 2.0, 120, 90).is_none());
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
