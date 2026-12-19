//! Analytic checks of lit shading and the multi-draw frame.

use crate::domain::core::scalar::{Point3r, Real, Vector3r};
use crate::domain::mesh::indexed::IndexedMesh;

use super::super::view::{LookAtCamera, RenderView};
use super::color::Rgba8;
use super::frame::FrameSettings;
use super::lighting::{DirectionalLight, Interpolation, PhongMaterial, SpecularModel};
use super::renderer::Renderer;
use super::settings::CullMode;
use super::source::{SourceTriangle, TriangleSoup, TriangleSource};
use super::style::SurfaceStyle;
use super::target::{AlphaMode, RgbaBytes};
use super::tests_support::{
    brightest_centroid, cube_between, project, quad_facing_camera, red, uv_sphere,
};

const SIZE: u32 = 256;
const PIXELS: usize = (SIZE * SIZE) as usize;
const CENTRE: usize = (SIZE / 2 * SIZE + SIZE / 2) as usize;

/// Looking down `-x` from `(5, 0, 0)`, z up.
fn camera() -> LookAtCamera {
    LookAtCamera::new(
        Point3r::new(5.0, 0.0, 0.0),
        Point3r::new(0.0, 0.0, 0.0),
        Vector3r::new(0.0, 0.0, 1.0),
    )
    .with_clip_planes(0.1, 100.0)
}

fn distance(a: (Real, Real), b: (Real, Real)) -> Real {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// The blue channel of a packed `0xAARRGGBB` pixel.
const fn blue(pixel: u32) -> u32 {
    pixel & 0xFF
}

fn point(v: Vector3r) -> Point3r {
    Point3r::new(v.x, v.y, v.z)
}

/// Render `mesh` alone with `style` from `view` into a frame cleared to
/// transparent black.
fn render_from(
    view: &LookAtCamera,
    mesh: &IndexedMesh<Real>,
    style: &SurfaceStyle<'_>,
) -> Vec<u32> {
    let mut renderer = Renderer::new(SIZE, SIZE).expect("viewport");
    let mut color = vec![0_u32; PIXELS];
    let mut frame = renderer
        .begin_frame(view, color.as_mut_slice(), &FrameSettings::default())
        .expect("frame");
    frame.draw(mesh, style);
    color
}

/// On a lit unit sphere the diffuse term peaks where the normal equals the
/// light direction, which on a unit sphere is the point `l` itself. The
/// centroid of the brightest pixels must land on that point's projection.
#[test]
fn a_lit_sphere_is_brightest_where_its_normal_faces_the_light() {
    let sphere = uv_sphere(48, 96);
    let toward = Vector3r::new(1.0, 0.6, 0.5).normalize();
    let lights = [DirectionalLight::white(toward).expect("light")];
    let material = PhongMaterial {
        ambient: [0.0; 3],
        diffuse: [1.0; 3],
        specular: [0.0; 3],
        ..PhongMaterial::default()
    };
    let color = render_from(&camera(), &sphere, &SurfaceStyle::lit(material, &lights));

    let (centroid, best) = brightest_centroid(&color, SIZE, red);
    assert_eq!(best, 255, "n·l reaches 1 at the lit pole");
    let vp = camera().view_projection(1.0).expect("projection");
    let expected = project(&vp, point(toward), SIZE, SIZE);
    assert!(
        distance(centroid, expected) < 1.5,
        "brightest pixels centred at {centroid:?}, the lit pole projects to {expected:?}"
    );
}

/// The point on a unit sphere whose normal is the half vector between `l`
/// and its own direction to `eye`: the specular peak of both lobes, since
/// `r = v` and `n = h` describe the same mirror geometry.
fn specular_peak(toward: Vector3r, eye: Point3r) -> Point3r {
    let mut n = toward;
    for _ in 0..200 {
        n = (toward + (eye - point(n)).normalize()).normalize();
    }
    point(n)
}

/// With a purely specular material the highlight sits at the mirror point for
/// the per-pixel view vector, for both lobes. The per-pixel eye vector matters
/// here: under perspective the peak is not where a view-axis approximation
/// puts it.
#[test]
fn the_specular_highlight_sits_at_the_mirror_point() {
    let sphere = uv_sphere(64, 128);
    let toward = Vector3r::new(0.6, -0.5, 0.6).normalize();
    let lights = [DirectionalLight::white(toward).expect("light")];
    let cam = camera();
    let vp = cam.view_projection(1.0).expect("projection");
    let expected = project(&vp, specular_peak(toward, cam.eye()), SIZE, SIZE);
    // A view-axis ("infinite viewer") approximation would put it here.
    let infinite = project(
        &vp,
        point((toward + Vector3r::new(1.0, 0.0, 0.0)).normalize()),
        SIZE,
        SIZE,
    );
    let separation = distance(expected, infinite);
    assert!(
        separation > 2.0,
        "the scene must separate the per-pixel and view-axis peaks, got {separation}"
    );

    for (model, shininess) in [
        (SpecularModel::BlinnPhong, 120.0),
        (SpecularModel::Phong, 30.0),
    ] {
        let material = PhongMaterial {
            ambient: [0.0; 3],
            diffuse: [0.0; 3],
            specular: [1.0; 3],
            shininess,
            opacity: 1.0,
            specular_model: model,
        };
        let color = render_from(&cam, &sphere, &SurfaceStyle::lit(material, &lights));
        let (centroid, best) = brightest_centroid(&color, SIZE, red);
        assert!(
            best >= 254,
            "{model:?}: the lobe reaches 1 at its peak, got {best}"
        );
        let error = distance(centroid, expected);
        assert!(
            error < 0.25 * separation,
            "{model:?}: highlight centred at {centroid:?}, mirror point projects to \
             {expected:?} (view-axis estimate {infinite:?})"
        );
    }
}

/// Two meshes drawn into one frame share its depth buffer: the nearer wins
/// whatever the draw order, and pixels only the farther covers keep it.
#[test]
fn draws_in_one_frame_share_the_depth_buffer() {
    let mut near = IndexedMesh::new();
    quad_facing_camera(&mut near, 1.0); // four units from the eye
    let far = cube_between([-2.0, -2.0, -2.0], [-1.0, 2.0, 2.0]);
    let lights = [DirectionalLight::headlight(camera().forward()).expect("light")];
    let red_style = SurfaceStyle::lit(
        PhongMaterial::from_base_color(Rgba8::rgb(255, 0, 0), 0.0, 1.0, 0.0, 1.0),
        &lights,
    );
    let blue_style = SurfaceStyle::lit(
        PhongMaterial::from_base_color(Rgba8::rgb(0, 0, 255), 0.0, 1.0, 0.0, 1.0),
        &lights,
    );

    let mut renderer = Renderer::new(SIZE, SIZE).expect("viewport");
    let mut outputs = Vec::new();
    for near_first in [true, false] {
        let mut color = vec![0_u32; PIXELS];
        let mut frame = renderer
            .begin_frame(&camera(), color.as_mut_slice(), &FrameSettings::default())
            .expect("frame");
        let (first, second) = if near_first {
            ((&near, &red_style), (&far, &blue_style))
        } else {
            ((&far, &blue_style), (&near, &red_style))
        };
        let a = frame.draw(first.0, first.1);
        let b = frame.draw(second.0, second.1);
        let total = frame.finish();
        assert_eq!(
            total.faces_considered,
            a.faces_considered + b.faces_considered
        );
        assert_eq!(
            total.fragments_passed,
            a.fragments_passed + b.fragments_passed
        );
        outputs.push(color);
    }
    assert_eq!(outputs[0], outputs[1], "draw order must not matter");

    let pixel = outputs[0][CENTRE];
    assert!(
        red(pixel) > 200 && blue(pixel) == 0,
        "the near quad wins the centre: {pixel:#x}"
    );
    // Near the top edge only the taller far box is visible.
    let top = (SIZE / 8 * SIZE + SIZE / 2) as usize;
    let pixel = outputs[0][top];
    assert!(
        red(pixel) == 0 && blue(pixel) > 200,
        "the far box shows above the quad: {pixel:#x}"
    );
}

/// An open surface seen from behind: culled away by default, dark when drawn
/// single-sided (its normal faces away from the headlight), and lit exactly
/// like its front when drawn double-sided.
#[test]
fn a_double_sided_open_surface_is_lit_from_behind() {
    // The quad faces +x; `behind` looks at it from -x.
    let mut quad = IndexedMesh::new();
    quad_facing_camera(&mut quad, 0.0);
    let behind = LookAtCamera::new(
        Point3r::new(-5.0, 0.0, 0.0),
        Point3r::new(0.0, 0.0, 0.0),
        Vector3r::new(0.0, 0.0, 1.0),
    )
    .with_clip_planes(0.1, 100.0);
    let front = camera();
    let material = PhongMaterial::default();
    let behind_lights = [DirectionalLight::headlight(behind.forward()).expect("light")];
    let front_lights = [DirectionalLight::headlight(front.forward()).expect("light")];

    let mut renderer = Renderer::new(SIZE, SIZE).expect("viewport");
    let mut color = vec![0_u32; PIXELS];
    let mut frame = renderer
        .begin_frame(&behind, color.as_mut_slice(), &FrameSettings::default())
        .expect("frame");
    let culled = frame.draw(&quad, &SurfaceStyle::lit(material, &behind_lights));
    assert_eq!(culled.backface_culled, 2);
    assert_eq!(culled.fragments_passed, 0);

    let single = SurfaceStyle {
        cull: CullMode::None,
        ..SurfaceStyle::lit(material, &behind_lights)
    };
    let dark = render_from(&behind, &quad, &single);
    assert_eq!(red(dark[CENTRE]), 26, "ambient 0.1 only: round(0.1 * 255)");

    let lit_back = render_from(
        &behind,
        &quad,
        &SurfaceStyle::lit(material, &behind_lights).double_sided(),
    );
    let lit_front = render_from(&front, &quad, &SurfaceStyle::lit(material, &front_lights));
    assert_eq!(
        red(lit_back[CENTRE]),
        255,
        "head-on: 0.1 + 0.8 + 0.5 clamps to 1"
    );
    // The two views are mirror images, so compare mirrored rows.
    let mirrored: Vec<u32> = lit_back
        .chunks(SIZE as usize)
        .flat_map(|row| row.iter().rev().copied())
        .collect();
    assert_eq!(
        mirrored, lit_front,
        "the back of a double-sided surface is lit exactly like its front"
    );
}

/// Vertex normals are interpolated when present, and the face normal is used
/// when they are not.
#[test]
fn vertex_normals_are_interpolated_when_present() {
    // A quad facing +x whose vertex normals fan outwards like a dome.
    let positions: [[f64; 3]; 4] = [
        [0.0, -1.0, -1.0],
        [0.0, 1.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
    ];
    let normals = positions.map(|[_, y, z]| [1.0, 0.6 * y, 0.6 * z]);
    let triangles = [[0, 1, 2], [0, 2, 3]];
    let flat = TriangleSoup::new(&positions, &triangles).expect("soup");
    let domed = flat.with_normals(&normals).expect("normals");
    let lights = [DirectionalLight::white(Vector3r::new(1.0, 0.0, 0.0)).expect("light")];
    let material = PhongMaterial {
        ambient: [0.0; 3],
        diffuse: [1.0; 3],
        specular: [0.0; 3],
        ..PhongMaterial::default()
    };
    let style = SurfaceStyle::lit(material, &lights);
    let draw = |style: &SurfaceStyle<'_>, with_normals: bool| {
        let mut renderer = Renderer::new(SIZE, SIZE).expect("viewport");
        let mut color = vec![0_u32; PIXELS];
        let mut frame = renderer
            .begin_frame(&camera(), color.as_mut_slice(), &FrameSettings::default())
            .expect("frame");
        if with_normals {
            frame.draw(&domed, style);
        } else {
            frame.draw(&flat, style);
        }
        color
    };
    let covered = |c: &[u32]| {
        c.iter()
            .copied()
            .filter(|&p| p >> 24 != 0)
            .collect::<Vec<_>>()
    };

    assert!(
        covered(&draw(&style, false)).iter().all(|&p| red(p) == 255),
        "with only the face normal the quad is lit head-on everywhere"
    );
    let side = CENTRE + 40;
    let smooth = draw(&style, true);
    assert_eq!(
        red(smooth[CENTRE]),
        255,
        "the dome normal is (1, 0, 0) at the centre"
    );
    // Off-centre the normal tilts away from the light: cos(atan(0.6 y)) with
    // y about 0.65 here, about 0.93.
    assert!(
        (230..=242).contains(&red(smooth[side])),
        "got {}",
        red(smooth[side])
    );
    // Gouraud lights only the corners, where n·l = 1/sqrt(1.72) = 0.762 at all
    // four, so it interpolates a uniform 194 and misses the centre peak that
    // per-pixel lighting resolves: the textbook difference between the two.
    let gouraud = draw(&style.with_interpolation(Interpolation::Gouraud), true);
    assert_eq!(red(gouraud[CENTRE]), 194);
    assert_eq!(red(gouraud[side]), 194);
    let faceted = draw(&style.with_interpolation(Interpolation::Flat), true);
    assert!(
        covered(&faceted).iter().all(|&p| red(p) == 255),
        "flat interpolation ignores vertex normals"
    );
}

/// The byte target stores what the word target stores, channel for channel,
/// and premultiplied output is the premultiplication of straight output.
#[test]
fn the_byte_target_and_alpha_modes_agree_with_the_word_target() {
    let sphere = uv_sphere(24, 48);
    let lights = [DirectionalLight::default()];
    let material = PhongMaterial {
        opacity: 0.5,
        ..PhongMaterial::default()
    };
    let style = SurfaceStyle::lit(material, &lights);
    let words = render_from(&camera(), &sphere, &style);
    assert!(
        words.iter().any(|&w| w >> 24 == 128),
        "opacity 0.5 is alpha 128"
    );

    let mut renderer = Renderer::new(SIZE, SIZE).expect("viewport");
    for mode in [AlphaMode::Straight, AlphaMode::Premultiplied] {
        let mut bytes = vec![0_u8; PIXELS * 4];
        let mut target = RgbaBytes::new(&mut bytes);
        let settings = FrameSettings {
            alpha: mode,
            ..FrameSettings::default()
        };
        let mut frame = renderer
            .begin_frame(&camera(), &mut target, &settings)
            .expect("frame");
        frame.draw(&sphere, &style);
        for (word, px) in words.iter().zip(bytes.chunks_exact(4)) {
            let [a, r, g, b] = word.to_be_bytes();
            let want = mode.apply(Rgba8::rgba(r, g, b, a));
            assert_eq!(px, [want.r, want.g, want.b, want.a]);
        }
    }
}

/// A soup of the same triangles renders exactly as the indexed mesh does, and
/// a frame that keeps its clear colour draws over what is already there.
#[test]
fn a_triangle_soup_matches_the_indexed_mesh_and_frames_can_draw_over() {
    let sphere = uv_sphere(16, 32);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut triangles = Vec::new();
    for face in sphere.faces.as_slice() {
        let base = u32::try_from(positions.len()).expect("fits");
        for v in face.vertices {
            positions.push(*sphere.vertices.position(v));
            normals.push(*sphere.vertices.normal(v));
        }
        triangles.push([base, base + 1, base + 2]);
    }
    let soup = TriangleSoup::new(&positions, &triangles)
        .and_then(|s| s.with_normals(&normals))
        .expect("soup");
    let lights = [DirectionalLight::default()];
    let style = SurfaceStyle::lit(PhongMaterial::default(), &lights);

    let from_mesh = render_from(&camera(), &sphere, &style);
    let mut renderer = Renderer::new(SIZE, SIZE).expect("viewport");
    let mut from_soup = vec![0xDEAD_BEEF_u32; PIXELS];
    let mut frame = renderer
        .begin_frame(
            &camera(),
            from_soup.as_mut_slice(),
            &FrameSettings::default(),
        )
        .expect("frame");
    frame.draw(&soup, &style);
    assert_eq!(from_mesh, from_soup);

    // Draw over a filled target without clearing it.
    let mut over = vec![0xFF11_2233_u32; PIXELS];
    let keep = FrameSettings {
        clear_color: None,
        ..FrameSettings::default()
    };
    let mut frame = renderer
        .begin_frame(&camera(), over.as_mut_slice(), &keep)
        .expect("frame");
    frame.draw(&soup, &style);
    for (o, m) in over.iter().zip(&from_mesh) {
        let want = if *m == 0 { 0xFF11_2233 } else { *m };
        assert_eq!(*o, want);
    }
}

/// The same mesh with its vertex sharing hidden: no corner index is below the
/// vertex count, so a Gouraud draw lights every corner per face.
struct Unshared<'m>(&'m IndexedMesh<Real>);

impl TriangleSource for Unshared<'_> {
    fn vertex_count(&self) -> usize {
        0
    }

    fn visit_triangles<const WITH_NORMALS: bool, F: FnMut(&SourceTriangle)>(&self, visit: F) {
        self.0.visit_triangles::<WITH_NORMALS, _>(visit);
    }
}

/// Lighting each vertex once per draw is an exact cache: outside and inside
/// a two-sided sphere (where every visible face is a reversed back face), the
/// cached draw writes the same pixels and counts as lighting every corner of
/// every face, and a renderer reused for a smaller mesh keeps no stale entry.
#[test]
fn gouraud_vertex_lighting_is_cached_exactly() {
    let sphere = uv_sphere(24, 48);
    let lights = [
        DirectionalLight::headlight(camera().forward()).expect("light"),
        DirectionalLight::new(Vector3r::new(0.3, 1.0, 0.6), [0.9, 0.6, 0.4]).expect("light"),
    ];
    let style = SurfaceStyle::lit(PhongMaterial::default(), &lights)
        .with_interpolation(Interpolation::Gouraud)
        .double_sided();
    let inside = LookAtCamera::new(
        Point3r::new(0.3, 0.1, 0.0),
        Point3r::new(-1.0, 0.0, 0.2),
        Vector3r::new(0.0, 0.0, 1.0),
    )
    .with_clip_planes(0.01, 10.0);
    let mut renderer = Renderer::new(SIZE, SIZE).expect("viewport");
    let mut draw = |view: &LookAtCamera, mesh: &dyn Fn(&mut super::frame::Frame<'_, [u32]>)| {
        let mut color = vec![0_u32; PIXELS];
        let mut frame = renderer
            .begin_frame(view, color.as_mut_slice(), &FrameSettings::default())
            .expect("frame");
        mesh(&mut frame);
        let stats = frame.finish();
        (color, stats)
    };
    for view in [camera(), inside] {
        let cached = draw(&view, &|f| {
            f.draw(&sphere, &style);
        });
        let per_face = draw(&view, &|f| {
            f.draw(&Unshared(&sphere), &style);
        });
        assert!(cached.1.fragments_passed > 0);
        assert_eq!(cached, per_face);
    }
    // A smaller mesh after a larger one: the reused cache must start unlit.
    let small = uv_sphere(6, 12);
    let reused = draw(&camera(), &|f| {
        f.draw(&small, &style);
    });
    let fresh = render_from(&camera(), &small, &style);
    assert_eq!(reused.0, fresh);
}
