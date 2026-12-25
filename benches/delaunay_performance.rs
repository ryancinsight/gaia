//! Criterion performance benchmarks for the 2-D Delaunay pipeline.
//!
//! Each case comes in two sizes a factor of ten apart, so a cost that is not
//! close to linear in the number of vertices shows in the ratio.
#![allow(
    missing_docs,
    reason = "criterion_main! generates an undocumented public fn in this crate root"
)]

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::hint::black_box;

use gaia::application::delaunay::{Cdt, Pslg, RuppertRefiner};

const SIZES: [u32; 2] = [1_000, 10_000];

fn add_loop(pslg: &mut Pslg, points: impl IntoIterator<Item = (f64, f64)>) {
    let ids: Vec<_> = points
        .into_iter()
        .map(|(x, y)| pslg.add_vertex(x, y))
        .collect();
    for (i, &id) in ids.iter().enumerate() {
        pslg.add_segment(id, ids[(i + 1) % ids.len()]);
    }
}

fn unit_square() -> Pslg {
    let mut pslg = Pslg::new();
    add_loop(&mut pslg, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]);
    pslg
}

/// `n` random vertices in a square.
fn cloud(n: u32) -> Pslg {
    let mut rng = StdRng::seed_from_u64(1);
    let mut pslg = unit_square();
    for _ in 0..n {
        pslg.add_vertex(rng.random_range(0.01..0.99), rng.random_range(0.01..0.99));
    }
    pslg
}

/// [`cloud`] with nine segments that cross about `2√n` edges each.
fn long_segments(n: u32) -> Pslg {
    let mut pslg = cloud(n);
    for i in 1..10 {
        let y = f64::from(i) / 10.0;
        let a = pslg.add_vertex(0.001, y);
        let b = pslg.add_vertex(0.999, y + 0.005);
        pslg.add_segment(a, b);
    }
    pslg
}

/// A square with `n/4` square holes.
fn holes(n: u32) -> Pslg {
    let side = (n / 4).isqrt();
    let pitch = 1.0 / f64::from(side);
    let mut pslg = unit_square();
    for i in 0..side * side {
        let x = (f64::from(i / side) + 0.25) * pitch;
        let y = (f64::from(i % side) + 0.25) * pitch;
        let (far_x, far_y) = (x + 0.5 * pitch, y + 0.5 * pitch);
        add_loop(&mut pslg, [(x, y), (far_x, y), (far_x, far_y), (x, far_y)]);
        pslg.add_hole(x + 0.2 * pitch, y + 0.3 * pitch);
    }
    pslg
}

/// A disk with `n` boundary segments.
fn disk(n: u32) -> Pslg {
    let mut pslg = Pslg::new();
    add_loop(
        &mut pslg,
        (0..n).map(|i| {
            let (sin, cos) = (std::f64::consts::TAU * f64::from(i) / f64::from(n)).sin_cos();
            (cos, sin)
        }),
    );
    pslg
}

fn bench_construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("cdt");
    for n in SIZES {
        for (name, pslg) in [
            ("cloud", cloud(n)),
            ("long_segments", long_segments(n)),
            ("holes", holes(n)),
        ] {
            group.bench_with_input(BenchmarkId::new(name, n), &pslg, |b, pslg| {
                b.iter(|| black_box(Cdt::from_pslg(pslg)));
            });
        }
    }
    group.finish();
}

fn bench_refinement(c: &mut Criterion) {
    let mut group = c.benchmark_group("refine");
    for n in SIZES {
        // About n triangles.
        group.bench_with_input(BenchmarkId::new("area", n), &n, |b, &n| {
            b.iter(|| {
                let mut refiner = RuppertRefiner::new(Cdt::from_pslg(&unit_square()));
                refiner.set_max_area(1.4 / f64::from(n));
                black_box(refiner.refine())
            });
        });
        // A tenth of the vertices on the boundary, which grade the mesh.
        let pslg = disk(n / 10);
        group.bench_with_input(BenchmarkId::new("quality", n), &pslg, |b, pslg| {
            b.iter(|| black_box(RuppertRefiner::new(Cdt::from_pslg(pslg)).refine()));
        });
    }
    group.finish();
}

criterion_group!(benches, bench_construction, bench_refinement);
criterion_main!(benches);
