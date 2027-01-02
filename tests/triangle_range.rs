//! Exact dyadic area oracles for range and cancellation at the mesh boundary.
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
    let points = info_span!("arrange").in_scope(|| {
        let z = <T as eunomia::NumericElement>::ZERO;
        let a = Point3::new(z, z, z);
        let b = Point3::new(leg, z, z);
        let c = Point3::new(z, leg, z);
        let (b, c) = if reverse { (c, b) } else { (b, c) };
        [a, b, c]
    });
    check_mesh(points, expected);
}

fn check_mesh<T: Scalar>([a, b, c]: [Point3<T>; 3], expected: T) {
    let mesh = info_span!("arrange", ?a, ?b, ?c).in_scope(|| {
        let mut mesh = IndexedMesh::<T>::new();
        mesh.convert_to_length_unit(LengthUnit::of::<Meter>());
        let [start, middle, end] =
            [a, b, c].map(|v| mesh.add_vertex_unique_deferred(v, Vector3::zeros()));
        mesh.add_face(start, middle, end);
        mesh
    });
    let (actual, traffic) = info_span!("act").in_scope(|| {
        measure(|| {
            [
                triangle_area(&a, &b, &c),
                mesh.surface_area(),
                mesh.area().into_base(),
            ]
        })
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(traffic, AllocationDelta::default());
        assert_eq!(
            actual, [expected; 3],
            "triangle_area, surface_area, SI area for {a:?} {b:?} {c:?}"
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

fn permutations<T: Scalar>(points: [Point3<T>; 3], expected: T) {
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let _span =
            info_span!("permutation", ?order, scalar = std::any::type_name::<T>()).entered();
        check_mesh(order.map(|i| points[i]), expected);
    }
}

fn cancellation<T: Scalar>(offset: i32) {
    let one = T::ONE;
    let step = T::EPSILON;
    let point = |x, y| Point3::new(x, y, T::ZERO);
    // det = (1+k*h) - (1+h)². k=2 leaves -h² and k=3 leaves h-h².
    let vertices = [
        point(T::ZERO, T::ZERO),
        point(one, one + step),
        point(one + step, one + T::from_int(offset) * step),
    ];
    let half_step = step / (one + one);
    let expected = if offset == 2 {
        half_step * step
    } else {
        half_step * (one - step)
    };
    permutations(vertices, expected);
}

#[test]
fn vanishing_minor() {
    let _trace = trace();
    cancellation::<f32>(2);
    cancellation::<f64>(2);
}
#[test]
fn rounded_nonzero_minor() {
    let _trace = trace();
    cancellation::<f32>(3);
    cancellation::<f64>(3);
}

fn straight<T: Scalar>() {
    // The three stored points lie on y=3x exactly. Subtraction at the
    // far corner rounds the two products differently.
    let points = [T::ONE / T::EPSILON, T::ONE, T::from_int(2)]
        .map(|x| Point3::new(x, T::from_int(3) * x, T::ZERO));
    permutations(points, T::ZERO);
}
#[test]
fn collinear_at_distant_origin() {
    let _trace = trace();
    straight::<f32>();
    straight::<f64>();
}

fn half_subnormal_products<T: Scalar>() {
    // η is the least subnormal. Rounding each product gives η and zero,
    // then η/2 ties to zero. The exact area is 5η/8 and rounds to η.
    let eta = T::ZERO.next_up();
    let half = T::ONE / T::from_int(2);
    let vertices = [
        Point3::new(T::ZERO, T::ZERO, T::ZERO),
        Point3::new(eta, -eta, T::ZERO),
        Point3::new(half, T::from_int(3) / T::from_int(4), T::ZERO),
    ];
    permutations(vertices, eta);
}
#[test]
fn subnormal_product_tie() {
    let _trace = trace();
    half_subnormal_products::<f32>();
    half_subnormal_products::<f64>();
}
