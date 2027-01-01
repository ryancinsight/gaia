//! Public normal reduction contracts across both Gaia scalar formats.
use aequitas::systems::si::quantities::Angle;
use gaia::domain::core::scalar::Scalar;
use gaia::domain::geometry::normal::{average_normal, normal_weighted_by_angle};
use gaia::domain::mesh::indexed::NormalWeighting;
use gaia::IndexedMesh;
use leto::geometry::{Point3, Vector3};
use mnemosyne::{
    counting::{measure, CountingAllocator},
    Mnemosyne,
};
use tracing::info_span;
#[global_allocator]
static GLOBAL: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

fn traced(test: impl FnOnce()) {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    test();
}

fn diagonal<T: Scalar>(large: T, tiny: T) {
    let zero = T::from_int(0);
    let one = T::from_int(1);
    let s = one / T::from_int(2).sqrt();
    for h in [large, -large, tiny, -tiny] {
        let v = info_span!("arrange", %h).in_scope(|| Vector3::new(h, zero, h));
        let (result, delta) =
            info_span!("act").in_scope(|| measure(|| average_normal(std::iter::repeat_n(&v, 6))));
        info_span!("assert").in_scope(|| {
            let k = if h < zero { -s } else { s };
            assert_eq!(result, Some(Vector3::new(k, zero, k)));
            assert_eq!(delta.allocations, 0);
        });
    }
}

#[test]
fn finite_components_with_unrepresentable_length() {
    traced(|| {
        diagonal(2.0_f64.powi(1021), f64::from_bits(1));
        diagonal(2.0_f32.powi(125), f32::from_bits(1));
    });
}

fn weighted<T: Scalar>(big: T, tiny: T) {
    let (zero, one) = (T::from_int(0), T::from_int(1));
    for (h, weight) in [(tiny, one / T::from_int(2)), (big, T::from_int(2))] {
        let pair = info_span!("arrange", %h)
            .in_scope(|| (Vector3::new(-h, zero, zero), Angle::from_base(weight)));
        let (actual, delta) = info_span!("act")
            .in_scope(|| measure(|| normal_weighted_by_angle(std::iter::once(pair))));
        info_span!("assert").in_scope(|| {
            assert_eq!(actual, Some(Vector3::new(-one, zero, zero)));
            assert_eq!(delta.allocations, 0);
        });
    }
}

#[test]
fn angle_product_outside_storage_range() {
    traced(|| {
        weighted(f64::MAX, f64::from_bits(1));
        weighted(f32::MAX, f32::from_bits(1));
    });
}

fn fan<T: Scalar>(h: T) {
    let (zero, one) = (T::from_int(0), T::from_int(1));
    let mesh = info_span!("arrange").in_scope(|| {
        let mut mesh = IndexedMesh::new();
        let t = h / T::from_int(2);
        let vertices = [
            [zero; 3],
            [zero, h, zero],
            [-t, h, t],
            [-t, zero, t],
            [zero, -h, zero],
            [t, -h, -t],
            [t, zero, -t],
        ]
        .map(|[x, y, z]| {
            mesh.add_vertex_unique(Point3::new(x, y, z), Vector3::new(zero, one, zero))
        });
        let ring = &vertices[1..];
        for (&first, &second) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            mesh.add_face(vertices[0], first, second);
        }
        mesh
    });
    let (normals, delta) = info_span!("act").in_scope(|| {
        measure(|| {
            mesh.vertex_normals(NormalWeighting::Area)
                .expect("valid six-face disk")
        })
    });
    info_span!("assert").in_scope(|| {
        let s = one / T::from_int(2).sqrt();
        assert_eq!(normals, [Vector3::new(s, zero, s); 7]);
        assert_eq!(delta.allocations, 1);
        assert_eq!(delta.bytes_allocated, size_of_val(normals.as_slice()));
    });
}

#[test]
fn area_weighted_disk_keeps_center_direction() {
    traced(|| {
        fan(2.0_f64.powi(511));
        fan(2.0_f32.powi(63));
    });
}

// For (h,0,0) and (-h,r,0), the second length rounds to h when
// r/h is adjacent to 4 epsilon. Thus n epsilon times total length
// is exactly 4 epsilon h, and equality belongs to cancellation.
fn boundary<T: Scalar>(h: T, residual: T, accepted: bool) {
    let z = T::from_int(0);
    let terms = info_span!("arrange", %h,%residual)
        .in_scope(|| [Vector3::new(h, z, z), Vector3::new(-h, residual, z)]);
    let result = info_span!("act").in_scope(|| average_normal(terms.iter()));
    info_span!("assert")
        .in_scope(|| assert_eq!(result, accepted.then(|| Vector3::new(z, T::from_int(1), z))));
}

#[test]
fn cancellation_boundary_includes_equality() {
    traced(|| {
        for h in [1., 2.0_f64.powi(1023)] {
            let r = 4. * f64::EPSILON * h;
            boundary(h, r.next_down(), false);
            boundary(h, r, false);
            boundary(h, r.next_up(), true);
        }
        for h in [1., 2.0_f32.powi(127)] {
            let r = 4. * f32::EPSILON * h;
            boundary(h, r.next_down(), false);
            boundary(h, r, false);
            boundary(h, r.next_up(), true);
        }
    });
}

#[test]
fn weighted_stream_rescales_both_orders() {
    traced(|| {
        let terms = info_span!("arrange").in_scope(|| {
            let h = 2.0_f64.powi(1022);
            [
                (Vector3::new(0., h, 0.), Angle::from_base(1.)),
                (Vector3::new(2. * h, 0., 0.), Angle::from_base(2.)),
                (Vector3::new(0., 2. * h, 0.), Angle::from_base(1.)),
            ]
        });
        let pair = info_span!("act").in_scope(|| {
            (
                normal_weighted_by_angle(terms.into_iter()),
                normal_weighted_by_angle(terms.into_iter().rev()),
            )
        });
        info_span!("assert").in_scope(|| {
            let expected = Some(Vector3::new(0.8, 0.6, 0.));
            assert_eq!(pair, (expected, expected));
        });
    });
}

// Start at the smallest positive subnormal and double exactly. This walks
// every power of two without using the implementation's exponent helpers.
fn sweep<T: Scalar>(mut h: T, count: usize) {
    let (z, one) = (T::from_int(0), T::from_int(1));
    for i in 0..count {
        let pair = info_span!("arrange",i,%h).in_scope(|| {
            [
                (Vector3::new(h, z, z), Angle::from_base(one)),
                (Vector3::new(z, -h, z), Angle::from_base(one)),
            ]
        });
        let result = info_span!("act").in_scope(|| normal_weighted_by_angle(pair.into_iter()));
        info_span!("assert").in_scope(|| {
            let s = one / T::from_int(2).sqrt();
            assert_eq!(result, Some(Vector3::new(s, -s, z)), "power index {i}");
        });
        if i + 1 < count {
            h += h;
        }
    }
}

#[test]
fn every_binary_scale_preserves_orientation() {
    traced(|| {
        sweep(f32::from_bits(1), 127 + 149 + 1);
        sweep(f64::from_bits(1), 1023 + 1074 + 1);
    });
}

#[test]
fn nonfinite_inputs_have_no_direction() {
    traced(|| {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (bad, unit) = info_span!("arrange", value)
                .in_scope(|| (Vector3::new(1., value, 0.), Vector3::new(1., 0., 0.)));
            let (plain, weighted) = info_span!("act").in_scope(|| {
                (
                    average_normal([unit, bad].iter()),
                    normal_weighted_by_angle(std::iter::once((unit, Angle::from_base(value)))),
                )
            });
            info_span!("assert").in_scope(|| assert_eq!((plain, weighted), (None, None)));
        }
    });
}
