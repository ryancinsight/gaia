//! A right triangle with legs 2^k has exact area 2^(2k-1) in either winding.
use aequitas::systems::si::units::Meter;
use gaia::{
    domain::{core::scalar::Scalar, geometry::measure::triangle_area},
    IndexedMesh, LengthUnit,
};
use leto::geometry::{Point3, Vector3};
use mnemosyne::{
    counting::{measure, AllocationDelta, CountingAllocator},
    Mnemosyne,
};
use tracing::info_span;

#[global_allocator]
static ALLOCATOR: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn exact<T: Scalar>(leg: T, expected: T, reverse: bool) {
    let _trace = trace();
    let _case = info_span!(
        "triangle",
        precision = std::any::type_name::<T>(),
        ?leg,
        reverse
    )
    .entered();
    let (a, b, c, mesh) = info_span!("arrange").in_scope(|| {
        let z = <T as eunomia::NumericElement>::ZERO;
        let a = Point3::new(z, z, z);
        let b = Point3::new(leg, z, z);
        let c = Point3::new(z, leg, z);
        let (b, c) = if reverse { (c, b) } else { (b, c) };
        let mut mesh = IndexedMesh::<T>::new();
        mesh.convert_to_length_unit(LengthUnit::of::<Meter>());
        let [start, middle, end] =
            [a, b, c].map(|v| mesh.add_vertex_unique_deferred(v, Vector3::zeros()));
        mesh.add_face(start, middle, end);
        (a, b, c, mesh)
    });
    let actual = info_span!("act").in_scope(|| {
        [
            triangle_area(&a, &b, &c),
            mesh.surface_area(),
            mesh.area().into_base(),
        ]
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(
            actual, [expected; 3],
            "triangle_area, surface_area, SI area for leg={leg:?}, reverse={reverse}"
        );
    });
}

#[test]
fn ordinary() {
    exact(2.0_f32, 2., false);
    exact(2.0_f64, 2., true);
}
#[test]
fn below_boundary() {
    exact(2_f32.powi(63), 2_f32.powi(125), true);
    exact(2_f64.powi(511), 2_f64.powi(1021), false);
}
#[test]
fn single() {
    exact(2_f32.powi(64), 2_f32.powi(127), false);
}
#[test]
fn double() {
    exact(2_f64.powi(512), 2_f64.powi(1023), false);
}
#[test]
fn single_reverse() {
    exact(2_f32.powi(64), 2_f32.powi(127), true);
}
#[test]
fn double_reverse() {
    exact(2_f64.powi(512), 2_f64.powi(1023), true);
}

fn boundaries<T: Scalar>(leg: T, adjacent: T, max: T, tiny: T, ulp_area: T, unit: T) {
    let _trace = trace();
    let _case = info_span!("range", scalar = std::any::type_name::<T>()).entered();
    let zero = <T as eunomia::NumericElement>::ZERO;
    let origin = Point3::new(zero, zero, zero);
    let one = <T as eunomia::NumericElement>::ONE;
    let p = |x, y| Point3::new(x, y, zero);
    let step = adjacent - leg;
    let half = one / (one + one);
    let eta = tiny * T::EPSILON;
    let cases = info_span!("arrange").in_scope(|| {
        [
            // 2A = leg * (adjacent - leg), despite two overflowing products.
            (origin, p(leg, leg), p(leg, adjacent), ulp_area),
            (origin, p(leg, leg), p(leg, leg), zero),
            // Shoelace cancels the two MAX squared products exactly.
            (p(-max, -max), p(max, max), p(one, zero), max),
            (p(-max, -max), p(max, max), p(tiny, zero), unit),
            (p(-max, -max), p(max, max), p(eta, zero), unit * T::EPSILON),
            // The exact determinant is -step², carried by the product residual.
            (
                origin,
                p(leg, adjacent),
                p(adjacent, adjacent + step),
                (step * half) * step,
            ),
            // A 3-4-5 cross section with both cross components finite.
            (
                origin,
                p(leg, zero),
                Point3::new(
                    zero,
                    leg * T::from_int(7) / T::from_int(8),
                    leg * T::from_int(21) / T::from_int(32),
                ),
                (leg * T::from_int(35) / T::from_int(64)) * leg,
            ),
            // Base spans twice MAX. Its height has a different exponent.
            (p(-max, zero), p(max, zero), p(zero, one), max),
            (p(-max, zero), p(max, zero), p(zero, tiny), unit),
            (origin, p(max, zero), p(zero, one + one), max),
            // A true overflow must remain infinite.
            (
                origin,
                p(max, zero),
                p(zero, leg),
                <T as eunomia::RealField>::infinity(),
            ),
        ]
    });
    for (a, b, c, expected) in cases {
        let (result, traffic) = info_span!("act", ?a, ?b, ?c)
            .in_scope(|| measure(|| [triangle_area(&a, &b, &c), triangle_area(&a, &c, &b)]));
        info_span!("assert").in_scope(|| {
            assert_eq!(result, [expected; 2], "{a:?} {b:?} {c:?}");
            assert_eq!(traffic, AllocationDelta::default());
        });
    }
}
#[test]
fn exponent_extremes() {
    let a = 2_f32.powi(64);
    boundaries(
        a,
        a.next_up(),
        f32::MAX,
        f32::MIN_POSITIVE,
        2_f32.powi(104),
        4_f32.next_down(),
    );
    let b = 2_f64.powi(512);
    boundaries(
        b,
        b.next_up(),
        f64::MAX,
        f64::MIN_POSITIVE,
        2_f64.powi(971),
        4_f64.next_down(),
    );
}

/// The integer legs satisfy 16762032² + 713601² = (2²⁴ − 1)².
#[test]
fn exact_maximum_oblique_area() {
    let _trace = trace();
    let (origin, base, tip) = info_span!("arrange").in_scope(|| {
        let quantum = 2_f32.powi(104);
        (
            Point3::new(0., 0., 0.),
            Point3::new(2., 0., 0.),
            Point3::new(0., 16_762_032. * quantum, 713_601. * quantum),
        )
    });
    let area = info_span!("act").in_scope(|| triangle_area(&origin, &base, &tip));
    info_span!("assert").in_scope(|| assert_eq!(area.to_bits(), f32::MAX.to_bits()));
}
