//! Sparse and fragmented 2-D extraction plus typed polyline simplification.
//! Run with `cargo bench -p gaia-mesh --bench contour_performance`.
//! Compare medians on a consistent host. CI correctness has no clock threshold.

use gaia::domain::geometry::{
    contour::{IndexOffset, IndexPosition, Length, Millimeter},
    isosurface::{marching_squares, marching_squares_index, IsoContourOptions, SampledField2D},
    simplify_polyline,
};
use gaia_cartesian::{AxisSpacing, OrthonormalGridFrame, WorldPosition};
use std::{hint::black_box, time::Instant};

fn report<T>(name: &str, f: impl Fn() -> T) {
    drop(black_box(f()));
    let mut elapsed = [0_u128; 21];
    for ns in &mut elapsed {
        let start = Instant::now();
        drop(black_box(f()));
        *ns = start.elapsed().as_nanos();
    }
    elapsed.sort_unstable();
    println!("{name} median {} ns", elapsed[10]);
}

fn main() {
    let mm = Length::<f64>::from_unit::<Millimeter>;
    let opts = IsoContourOptions::new(0.5);
    for (name, w, h) in [
        ("step", 256, 256),
        ("checkerboard", 96, 96),
        ("line", 2, 4096),
    ] {
        let values: Vec<u8> = (0..w * h)
            .map(|k| {
                let (x, y) = (k % w, k / w);
                u8::from(if name == "checkerboard" {
                    (x + y) % 2 == 0
                } else {
                    x >= w / 2
                })
            })
            .collect();
        let frame = OrthonormalGridFrame::try_new(
            [w, h],
            [mm(10.), mm(-20.)].map(WorldPosition::from_length),
            [mm(2.), mm(3.)].map(AxisSpacing::from_length),
            [[1., 0.], [0., 1.]],
        )
        .expect("valid frame");
        let field = SampledField2D::x_fastest(&values, frame).expect("dense");
        report(&format!("{name}/world"), || {
            marching_squares::<_, f64>(black_box(&field), &opts).expect("world")
        });
        report(&format!("{name}/index"), || {
            marching_squares_index::<_, f64>(black_box(&values), [w, h], [1, w], &opts)
                .expect("index")
        });
    }
    let points: Vec<_> = (0..4096)
        .map(|i| {
            let x = f64::from(i);
            [x, (x * 0.023).sin() * 20.].map(IndexPosition::from_base)
        })
        .collect();
    report("rdp/sine", || {
        simplify_polyline(black_box(&points), IndexOffset::from_base(0.2))
    });
}
