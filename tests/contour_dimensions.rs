//! Independent geometry and unit-boundary regressions for #466.
use aequitas::systems::si::units::Meter;
use gaia::domain::geometry::{
    contour::{IndexOffset, IndexPoint, IndexPosition, Length, Millimeter, Position, WorldPoint},
    isosurface::{
        marching_cubes, marching_squares, marching_squares_index, AffineGridFrame, Interior,
        IsoContourOptions, IsoSurfaceError, IsoSurfaceOptions, SampledField, SampledField2D,
    },
    simplify_polyline,
};
use gaia_cartesian::{AxisSpacing, WorldPosition};

fn close(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs()) < 1e-11
}

#[test]
fn physical_slice_matches_analytic_plane_and_extruded_mesh() {
    // f(i,j) = 4i. At level 1 the line is i = 1/4.
    // Origin (10,-20) mm, spacing (2,3) mm. Reflected shear:
    // X = 10 + 3j, Y = -20 + 2i + 0.75j.
    let mm = Length::<f64>::from_unit::<Millimeter>;
    let frame = AffineGridFrame::try_new(
        [2, 3],
        [mm(10.), mm(-20.)].map(WorldPosition::from_length),
        [mm(2.), mm(3.)].map(AxisSpacing::from_length),
        [[0., 1.], [1., 0.25]],
    )
    .expect("invertible");
    let values = [0., 4., 0., 4., 0., 4.];
    let opts = IsoContourOptions::new(1.);
    let field = SampledField2D::x_fastest(&values, frame).expect("dense");
    let paths: Vec<Vec<WorldPoint>> = marching_squares(&field, &opts).expect("contour");
    assert_eq!((paths.len(), paths[0].len()), (1, 3));
    let other = SampledField2D::x_slowest(&[0., 0., 0., 4., 4., 4.], frame).expect("transposed");
    let padded = SampledField2D::with_strides(&[0., 4., 99., 0., 4., 99., 0., 4.], frame, [1, 3])
        .expect("padded");
    for layout in [other, padded] {
        assert_eq!(marching_squares(&layout, &opts).expect("layout"), paths);
    }
    let got: Vec<_> = paths[0]
        .iter()
        .map(|p| p.map(|x| x.in_unit::<Millimeter>()))
        .collect();
    let expected = [[10., -19.5], [13., -18.75], [16., -18.]];
    for xy in expected {
        assert!(got.iter().any(|&v| close(v, xy)), "{got:?}");
    }
    let narrow = marching_squares::<_, f32>(&field, &opts).expect("narrow");
    for (p, q) in narrow[0].iter().zip(&got) {
        for (v, &reference) in p.iter().zip(q) {
            assert!((f64::from(v.in_unit::<Millimeter>()) - reference).abs() < 3e-6);
        }
    }
    let volume = AffineGridFrame::try_new(
        [2, 3, 2],
        [mm(10.), mm(-20.), mm(7.)].map(WorldPosition::from_length),
        [mm(2.), mm(3.), mm(4.)].map(AxisSpacing::from_length),
        [[0., 1., 0.], [1., 0.25, 0.], [0., 0., 1.]],
    )
    .expect("extrusion");
    let layers = [values, values].concat();
    let field3 = SampledField::x_fastest(&layers, volume).expect("volume");
    let mesh = marching_cubes::<_, f64>(&field3, &IsoSurfaceOptions::new(1.)).expect("mesh");
    assert_eq!(mesh.vertex_count(), 6);
    for xy in got {
        for z in [7., 11.] {
            assert!(mesh
                .vertices
                .positions()
                .any(|v| (v.z - z).abs() < 1e-11 && close([v.x, v.y], xy)));
        }
    }
}

#[test]
fn all_binary_cells_match_independent_edge_pairs_for_both_interiors() {
    // Label four midpoints clockwise. Isolated interior corners determine saddle connectivity.
    let midpoints = [[0.5, 0.], [1., 0.5], [0.5, 1.], [0., 0.5]];
    for bits in 0_u8..16 {
        let on = |k: u8| (bits >> k) & 1 == 1;
        let values = [0, 1, 3, 2].map(|k| u8::from(on(k)));
        for side in [Interior::Above, Interior::Below] {
            let inside = |k| on(k) == (side == Interior::Above);
            let crossed: Vec<_> = (0..4)
                .filter(|&k| inside(k) != inside((k + 1) % 4))
                .collect();
            let mut expected = match crossed.as_slice() {
                [] => vec![],
                &[a, b] => vec![[a, b]],
                _ => (0..4)
                    .filter(|&k| inside(k))
                    .map(|k| [k, (k + 3) % 4])
                    .collect(),
            };
            let paths: Vec<Vec<IndexPoint>> = marching_squares_index(
                &values,
                [2, 2],
                [1, 2],
                &IsoContourOptions::new(0.5).with_interior(side),
            )
            .expect("cell");
            let label = |p: IndexPoint| {
                u8::try_from(
                    midpoints
                        .iter()
                        .position(|&q| close(q, p.map(IndexPosition::into_base)))
                        .expect("midpoint"),
                )
                .expect("edge")
            };
            let mut actual: Vec<_> = paths
                .iter()
                .map(|p| {
                    assert_eq!(p.len(), 2);
                    [label(p[0]), label(p[1])]
                })
                .collect();
            for pairs in [&mut expected, &mut actual] {
                for pair in &mut *pairs {
                    pair.sort_unstable();
                }
                pairs.sort_unstable();
            }
            assert_eq!(actual, expected, "case {bits}, {side:?}");
        }
    }
}

#[test]
fn displacement_units_and_finite_segment_distance() {
    let xy = [[0., 0.], [1., 0.25], [2., 0.]];
    let physical = xy.map(|p| p.map(Position::<f64>::from_unit::<Millimeter>));
    let pixels = xy.map(|p| p.map(IndexPosition::from_base));
    for (tol, count) in [(0.20, 3), (0.30, 2)] {
        let mm = simplify_polyline(&physical, Length::from_unit::<Millimeter>(tol));
        let metres = simplify_polyline(&physical, Length::from_unit::<Meter>(tol / 1000.));
        assert_eq!(mm, metres);
        assert_eq!(mm.len(), count);
        assert_eq!(
            simplify_polyline(&pixels, IndexOffset::from_base(tol)).len(),
            count
        );
    }
    for x in [-1., 3.] {
        let points = [[0., 0.], [x, 0.], [2., 0.]].map(|p| p.map(IndexPosition::<f32>::from_base));
        assert_eq!(
            simplify_polyline(&points, IndexOffset::from_base(0.5)),
            points
        );
    }
    let ring = [pixels[0], pixels[1], pixels[2], pixels[0]];
    assert_eq!(simplify_polyline(&ring, IndexOffset::from_base(0.1)), ring);
}

#[test]
fn invalid_layout_and_empty_axis_are_rejected_before_reading() {
    for (shape, strides) in [
        ([0, 2], [1, 2]),
        ([2, 2], [0, 1]),
        ([2, 2], [1, usize::MAX]),
        ([3, 3], [1, 3]),
    ] {
        assert_eq!(
            marching_squares_index::<_, f64>(&[1.; 4], shape, strides, &IsoContourOptions::new(0.)),
            Err(IsoSurfaceError::InvalidStrides)
        );
    }
}

// Deliberately independent of Gaia's area comparison, mask and work stack.
fn reference(points: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    let [x, y] = points[0];
    let last = points.len() - 1;
    let dx = points[last][0] - x;
    let dy = points[last][1] - y;
    let norm = dx.hypot(dy);
    let mut best = eps;
    let mut split = 0;
    for (i, &[u, v]) in points.iter().enumerate().take(last).skip(1) {
        let t = if norm > 0. {
            (((u - x) * dx + (v - y) * dy) / norm.powi(2)).clamp(0., 1.)
        } else {
            0.
        };
        let error = (u - (x + t * dx)).hypot(v - (y + t * dy));
        if error > best {
            split = i;
            best = error;
        }
    }
    if split == 0 {
        return vec![points[0], points[last]];
    }
    let mut left = reference(&points[..=split], eps);
    left.pop();
    left.extend(reference(&points[split..], eps));
    left
}

#[test]
fn ordered_splits_match_clamped_projection_for_all_batch_tails() {
    for n in 3..=69 {
        let mut points: Vec<_> = (0..n)
            .map(|i| {
                let t = f64::from(i);
                [(t * 0.39).sin() * 5., (t * 0.67).cos() * 2.]
            })
            .collect();
        if n % 3 == 0 {
            let first = points[0];
            points.push(first);
        }
        let typed: Vec<_> = points
            .iter()
            .map(|v| v.map(IndexPosition::from_base))
            .collect();
        for eps in [0.011, 0.18, 0.8, 3.0] {
            let expected = reference(&points, eps);
            let got = simplify_polyline(&typed, IndexOffset::from_base(eps));
            assert!(
                got.iter()
                    .map(|p| p.map(IndexPosition::into_base))
                    .eq(expected),
                "n={n}, epsilon={eps}"
            );
        }
    }
}
