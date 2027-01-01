//! Observe the address returned to an ordinary Rust collection in each binary.
use std::{cell::Cell, ffi::c_void, hint::black_box};
use tracing::info_span;

thread_local! {
    static ALLOCATION: Cell<Option<usize>> = const { Cell::new(None) };
    static RELEASE: Cell<Option<usize>> = const { Cell::new(None) };
}

const BYTES: usize = 4097;

unsafe extern "C" fn allocated(ptr: *mut c_void, bytes: usize) {
    if bytes == BYTES {
        let _ = ALLOCATION.try_with(|slot| slot.set(Some(ptr.addr())));
    }
}

unsafe extern "C" fn freed(ptr: *mut c_void, bytes: usize) {
    // The free hook reports the backing block, which may include padding.
    if bytes >= BYTES {
        let _ = RELEASE.try_with(|slot| slot.set(Some(ptr.addr())));
    }
}

struct Hooks;
impl Drop for Hooks {
    fn drop(&mut self) {
        mnemosyne::register_alloc_hook(None);
        mnemosyne::register_free_hook(None);
    }
}

#[test]
fn binary_buffers_return_to_the_same_provider() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _hooks = info_span!("arrange").in_scope(|| {
        mnemosyne::register_alloc_hook(Some(allocated));
        mnemosyne::register_free_hook(Some(freed));
        Hooks
    });
    let (address, acquired, released) = info_span!("act").in_scope(|| {
        ALLOCATION.set(None);
        RELEASE.set(None);
        // One byte past a page-sized power of two distinguishes the logical
        // request from a capacity rounded to an allocator size class.
        let buffer = black_box(vec![0x53_u8; BYTES]);
        let address = black_box(buffer.as_ptr()).addr();
        let acquired = ALLOCATION.get();
        drop(buffer);
        (address, acquired, RELEASE.get())
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(acquired, Some(address));
        assert_eq!(released, Some(address));
    });
}
