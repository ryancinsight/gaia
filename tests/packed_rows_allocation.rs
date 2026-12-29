//! Allocation-count regression for the shared packed-row provider.
//!
//! Counts allocation/reallocation requests on the current thread, not
//! allocator metadata or operating-system RSS. The test never counts fixture
//! preparation or comparison and uses exact pre-reservation for both layouts.

use gaia::domain::topology::PackedRowsBuilder;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

thread_local! {
    static EVENTS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn event() {
    let _ = EVENTS.try_with(|counter| {
        if let Some(count) = counter.get() {
            counter.set(Some(count + 1));
        }
    });
}

struct Counting;

// SAFETY: all requests are forwarded unchanged to System, with a
// const-initialized thread-local counter that cannot allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        event();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        event();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        event();
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn measure<T>(body: impl FnOnce() -> T) -> (usize, T) {
    EVENTS.with(|counter| counter.set(Some(0)));
    let result = black_box(body());
    let count = EVENTS.with(|counter| counter.take().expect("measurement active"));
    (count, result)
}

fn row(i: usize) -> &'static [u32] {
    if i.is_multiple_of(2) {
        &[4, 1, 2]
    } else {
        &[5, 3, 0, 2]
    }
}

#[test]
fn mixed_arity_exact_reservation_eliminates_per_row_allocations() {
    const ROWS: usize = 100_000;
    const VALUES: usize = ROWS * 7 / 2;

    let (nested_allocs, nested) = measure(|| {
        let mut rows = Vec::with_capacity(ROWS);
        for i in 0..ROWS {
            rows.push(black_box(row(i)).to_vec());
        }
        rows
    });
    let (packed_allocs, packed) = measure(|| {
        let mut builder = PackedRowsBuilder::try_with_capacity(ROWS, VALUES).expect("reserve");
        for i in 0..ROWS {
            builder.try_push_slice(black_box(row(i))).expect("row");
        }
        builder.finish()
    });
    assert_eq!(nested_allocs, ROWS + 1);
    // Two buffers; allow at most two additional reallocations for any
    // allocator-dependent shrink when converting Vec to boxed slices.
    assert!(
        (2..=4).contains(&packed_allocs),
        "packed allocation events: {packed_allocs}"
    );
    assert_eq!(packed.len(), ROWS);
    assert_eq!(packed.values().len(), VALUES);
    assert!(nested.iter().map(Vec::as_slice).eq(packed.iter()));
    let nested_bytes = ROWS * std::mem::size_of::<Vec<u32>>() + VALUES * std::mem::size_of::<u32>();
    let packed_bytes =
        std::mem::size_of_val(packed.offsets()) + std::mem::size_of_val(packed.values());
    assert!(packed_bytes < nested_bytes);
    println!(
        "{ROWS} rows: nested={nested_allocs} allocation events/{nested_bytes} logical bytes; packed={packed_allocs} allocation events/{packed_bytes} logical bytes"
    );
}

#[test]
fn streaming_unknown_row_count_grows_sublinearly() {
    const ROWS: usize = 100_000;
    let (allocs, packed) = measure(|| {
        let mut builder = PackedRowsBuilder::try_with_capacity(0, 0).expect("empty");
        for i in 0..ROWS {
            builder
                .try_push_row(black_box(row(i)).iter().copied())
                .expect("row");
        }
        builder.finish()
    });
    assert!(allocs < 64, "streaming allocation events: {allocs}");
    assert!(packed.iter().eq((0..ROWS).map(row)));
    println!("{ROWS} streamed rows: {allocs} allocation events");
}

#[test]
fn contour_storage_and_scratch_do_not_allocate_per_crossing() {
    const N: usize = 4096;
    use gaia::domain::geometry::{
        contour::{IndexPoint, Length, Millimeter, WorldPoint},
        isosurface::{marching_squares, marching_squares_index, IsoContourOptions, SampledField2D},
        simplify_polyline,
    };
    use gaia_cartesian::{AxisSpacing, OrthonormalGridFrame, WorldPosition};
    assert_eq!(size_of::<WorldPoint<f32>>(), size_of::<[f32; 2]>());
    assert_eq!(size_of::<IndexPoint<f32>>(), size_of::<[f32; 2]>());
    assert_eq!(size_of::<WorldPoint>(), size_of::<[f64; 2]>());
    assert_eq!(size_of::<IndexPoint>(), size_of::<[f64; 2]>());
    let data = [0_u8, 1].repeat(N);
    let mm = Length::<f64>::from_unit::<Millimeter>;
    let frame = OrthonormalGridFrame::try_new(
        [2, N],
        [WorldPosition::from_length(mm(0.)); 2],
        [AxisSpacing::from_length(mm(1.)); 2],
        [[1., 0.], [0., 1.]],
    )
    .expect("frame");
    let field = SampledField2D::x_fastest(&data, frame).expect("dense");
    let options = IsoContourOptions::new(0.5);
    let (index_allocs, index) = measure(|| {
        marching_squares_index::<_, f64>(&data, [2, N], [1, 2], &options).expect("index")
    });
    let (world_allocs, world) =
        measure(|| marching_squares::<_, f64>(&field, &options).expect("world"));
    assert_eq!((index.len(), index[0].len()), (1, N));
    assert_eq!((world.len(), world[0].len()), (1, N));
    assert!(index_allocs < 64, "{index_allocs}");
    assert_eq!(world_allocs, index_allocs);
    let (rdp_allocs, simple) = measure(|| simplify_polyline(&world[0], mm(0.1)));
    assert_eq!(simple, [world[0][0], world[0][N - 1]]);
    assert!(rdp_allocs <= 3, "{rdp_allocs}");
}
