use super::*;
use gaia::application::csg::boolean::{csg_boolean, BooleanOp};
use tracing::info_span;

fn traced(body: impl FnOnce()) {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    body();
}

#[test]
fn overlap_includes_both_caps() {
    traced(|| {
        let (mut sphere, mut cylinder) = info_span!("arrange").in_scope(inputs);
        for (radius, bore_radius) in [(1., 0.4), (5., 3.), (5., 4.)] {
            sphere.radius = radius;
            cylinder.radius = bore_radius;
            cylinder.height = 3. * radius;
            cylinder.base_center.y = -cylinder.height / 2.;
            let actual =
                info_span!("act", radius, bore_radius).in_scope(|| reference(&sphere, &cylinder));
            info_span!("assert").in_scope(|| {
                // Independent axial slices: one straight cylinder plus two
                // caps of height h. Compare at the CLI's four decimal places.
                let z = (radius.powi(2) - bore_radius.powi(2)).sqrt();
                let h = radius - z;
                let middle = 2. * std::f64::consts::PI * bore_radius.powi(2) * z;
                let cap = std::f64::consts::PI * h.powi(2) * (radius - h / 3.);
                let overlap = middle + 2. * cap;
                let rest = 4. * std::f64::consts::PI * radius.powi(3) / 3. - overlap;
                assert_eq!(
                    format!("{:.4}", actual.overlap.in_unit::<CubicMillimeter>()),
                    format!("{overlap:.4}")
                );
                assert_eq!(
                    format!("{:.4}", actual.remainder.in_unit::<CubicMillimeter>()),
                    format!("{rest:.4}")
                );
            });
        }
    });
}

#[test]
fn small_bore_survives_rounded_chord() {
    traced(|| {
        let (sphere, mut cylinder) = info_span!("arrange").in_scope(inputs);
        // At r = 2^-30 the subtraction 1 − r² rounds to one. The axial
        // extent differs from 2 by less than one ulp, so the leading
        // cylinder term gives the volume to the displayed precision below.
        cylinder.radius = 2_f64.powi(-30);
        let actual = info_span!("act").in_scope(|| reference(&sphere, &cylinder));
        info_span!("assert").in_scope(|| {
            let leading = 2. * std::f64::consts::PI * cylinder.radius.powi(2);
            assert_eq!(
                format!("{:.12e}", actual.overlap.in_unit::<CubicMillimeter>()),
                format!("{leading:.12e}")
            );
        });
    });
}

#[test]
fn through_hole_rejects_spherical_topology_and_wrong_volume() {
    traced(|| {
        let (sphere, cylinder) = info_span!("arrange").in_scope(inputs);
        let expected = reference(&sphere, &cylinder);
        let mut result = info_span!("act").in_scope(|| {
            csg_boolean(
                BooleanOp::Difference,
                &sphere.build().expect("sphere"),
                &cylinder.build().expect("cylinder"),
            )
            .expect("through-hole")
        });
        info_span!("assert").in_scope(|| {
            let measured = result.volume();
            let exact = Volume::from_base(0.);
            assert!(bore::report(&mut result, measured, exact, 1).is_ok());
            assert!(bore::report(&mut result, measured, exact, 0).is_err());
            assert!(bore::report(&mut result, expected.overlap, exact, 1).is_err());
        });
    });
}
