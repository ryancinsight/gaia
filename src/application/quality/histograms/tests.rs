use super::*;

#[test]
fn histogram_uniform_values_fills_all_bins() {
    let values: Vec<f64> = (0..100).map(f64::from).collect();
    let h = Histogram::compute(&values, 10).unwrap();
    assert_eq!(h.bins.len(), 10);
    for &count in &h.bins {
        assert!(count > 0, "all bins should be non-empty for uniform data");
    }
    assert_eq!(h.bins.iter().sum::<usize>(), 100);
}

/// The bins used to be 1 wide for equal values, whatever their unit, and the
/// last edge was put back to the largest value: 1, 2, 3, 4, 1.
#[test]
fn equal_values_have_bins_without_width() {
    for value in [1.0_f64, 42.0, -3.0, 0.0, 1e-12, 1e17] {
        for n_bins in [1, 2, 5] {
            let h = Histogram::compute(&[value; 50], n_bins).unwrap();
            assert!(h.edges.is_sorted(), "{:?}", h.edges);
            assert_eq!(h.edges.len(), n_bins + 1);
            assert_eq!(h.bins[n_bins - 1], 50);
            assert_eq!(h.bins.iter().sum::<usize>(), 50);
            for bin in 0..n_bins {
                assert!((h.midpoint(bin) - value).abs() <= f64::EPSILON);
            }
        }
    }
}

/// Each bin holds the values from its left edge up to its right edge, and the
/// last one the largest value too.
#[test]
fn bins_count_the_values_between_their_edges() {
    for values in [
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
        vec![1.0, 1.0, 1.0],
        vec![0.25, 0.25 + f64::EPSILON / 4.0, 0.25],
        vec![-2.0, -2.0, 6.0],
    ] {
        let h = Histogram::compute(&values, 4).unwrap();
        assert!(h.edges.is_sorted(), "{:?}", h.edges);
        for (bin, &count) in h.bins.iter().enumerate() {
            let is_last = bin == 3;
            let inside = values
                .iter()
                .filter(|&&v| h.edges[bin] <= v && (v < h.edges[bin + 1] || is_last && v == h.max));
            assert_eq!(count, inside.count(), "{values:?} in {:?}", h.edges);
        }
    }
}

#[test]
fn histogram_nan_is_skipped() {
    let values = vec![1.0, f64::NAN, 2.0, 3.0];
    let h = Histogram::compute(&values, 3).unwrap();
    assert_eq!(h.bins.iter().sum::<usize>(), 3);
}

#[test]
fn generic_histogram_accessors_work() {
    let h = HistogramT::compute(&[0.0_f64, 1.0, 2.0, 3.0], 3).unwrap();
    assert_eq!(h.n_bins(), 3);
    assert!(h.bin_width() > 0.0);
    assert!(h.midpoint(0) >= h.min);
    assert!(h.midpoint(0) <= h.max);
}

#[test]
fn histogram_empty_returns_none() {
    assert!(Histogram::compute(&[], 5).is_none());
}

#[test]
fn histogram_zero_bins_returns_none() {
    assert!(Histogram::compute(&[1.0, 2.0], 0).is_none());
}

#[test]
fn histogram_usize_max_bins_returns_none() {
    assert!(Histogram::compute(&[1.0, 2.0], usize::MAX).is_none());
}

#[test]
fn histogram_extreme_ranges_yield_finite_sorted_edges_and_end_bins() {
    let h64 = Histogram::compute(&[-1e308_f64, 1e308_f64], 4).unwrap();
    assert_eq!(h64.edges.len(), 5);
    assert!(h64.edges.iter().all(|e| e.is_finite()), "{:?}", h64.edges);
    assert!(h64.edges.is_sorted(), "{:?}", h64.edges);
    assert_eq!(h64.bins, vec![1, 0, 0, 1]);

    let h32 = HistogramT::compute(&[-1e38_f32, 1e38_f32], 4).unwrap();
    assert_eq!(h32.edges.len(), 5);
    assert!(h32.edges.iter().all(|e| e.is_finite()), "{:?}", h32.edges);
    assert!(h32.edges.is_sorted(), "{:?}", h32.edges);
    assert_eq!(h32.bins, vec![1, 0, 0, 1]);
}

#[test]
fn histogram_sub_epsilon_range_splits_and_f32_upper_edge_exceeds_max() {
    let h = Histogram::compute(&[0.0_f64, 1e-20_f64], 4).unwrap();
    assert!(h.edges.is_sorted(), "{:?}", h.edges);
    assert_eq!(h.bins, vec![1, 0, 0, 1]);

    let h32 = HistogramT::compute(&[1.0_f32, 1.0_f32], 2).unwrap();
    assert!(
        h32.edges[2] > h32.max,
        "expected f32 last edge > max, got {:?} vs {}",
        h32.edges[2],
        h32.max
    );
}

#[test]
fn exact_percentile_median_is_exact() {
    let values: Vec<f64> = (0..=100).map(f64::from).collect();
    let p50 = exact_percentile(&values, 0.5).unwrap();
    assert!(
        (p50 - 50.0).abs() < 1e-12,
        "exact median should be exactly 50, got {p50}"
    );
}

#[test]
fn histogram_generic_f32_and_f64_agree() {
    let values_f64: Vec<f64> = (0_u8..50).map(f64::from).collect();
    let values_f32: Vec<f32> = (0_u8..50).map(f32::from).collect();
    let h64 = HistogramT::compute(&values_f64, 5).unwrap();
    let h32 = HistogramT::compute(&values_f32, 5).unwrap();
    assert_eq!(
        h64.bins, h32.bins,
        "f32 and f64 histograms should agree on bin counts"
    );
    assert_eq!(h64.n_bins(), 5);
    assert_eq!(h32.n_bins(), 5);
}

#[test]
fn exact_percentile_scalar_f32_matches_f64() {
    let values_f64: Vec<f64> = (0_u8..=100).map(f64::from).collect();
    let values_f32: Vec<f32> = (0_u8..=100).map(f32::from).collect();
    let p50_f64 = exact_percentile_scalar::<f64>(&values_f64, 0.5).unwrap();
    let p50_f32 = exact_percentile_scalar::<f32>(&values_f32, 0.5).unwrap();
    assert!((p50_f64 - 50.0).abs() < 1e-10);
    assert!((f64::from(p50_f32) - 50.0).abs() < 1e-4);
}
