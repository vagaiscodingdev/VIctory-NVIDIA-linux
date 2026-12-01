use std::alloc::{GlobalAlloc, Layout};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

use libmimalloc_sys as mi;
use mimalloc::MiMalloc;
use windows_sys::Win32::System::Memory as mem;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const FLOOR: usize = crate::um::SPACE.1;
const CEILING: usize = 1 << 40;
const ARENA: usize = 8 << 30;
const SLICE: usize = 64 << 10;
const APART: usize = 1 << 30;

const UNSET: u8 = 0;
const BUSY: u8 = 1;
const ABOVE: u8 = 2;
const ANYWHERE: u8 = 3;

static PLACE: AtomicU8 = AtomicU8::new(UNSET);
static GROWING: AtomicBool = AtomicBool::new(false);
static ARENAS: AtomicUsize = AtomicUsize::new(0);
static FIRST: AtomicUsize = AtomicUsize::new(0);

pub(crate) struct PortHeap;

fn reserve(bytes: usize, align: usize, kind: u32, bounds: (usize, usize)) -> *mut c_void {
    let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: bounds.0 as *mut c_void,
        HighestEndingAddress: bounds.1.wrapping_sub(1) as *mut c_void,
        Alignment: if align > SLICE { align } else { 0 },
    };
    if bounds.1 == 0 {
        requirements.HighestEndingAddress = std::ptr::null_mut();
    }
    let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    unsafe {
        mem::VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null_mut(),
            bytes,
            kind,
            mem::PAGE_READWRITE,
            &mut parameter,
            1,
        )
    }
}

fn grow() -> bool {
    let at = reserve(ARENA, 0, mem::MEM_RESERVE, (FLOOR, CEILING));
    if at.is_null() {
        return false;
    }
    let managed = unsafe {
        mi::mi_manage_os_memory_ex(at, ARENA, false, false, true, -1, false, std::ptr::null_mut())
    };
    if !managed {
        unsafe { mem::VirtualFree(at, 0, mem::MEM_RELEASE) };
        return false;
    }
    let _ = FIRST.compare_exchange(0, at as usize, Ordering::Relaxed, Ordering::Relaxed);
    ARENAS.fetch_add(1, Ordering::Release);
    true
}

fn place() -> u8 {
    loop {
        match PLACE.compare_exchange_weak(UNSET, BUSY, Ordering::Acquire, Ordering::Acquire) {
            Ok(_) => {
                unsafe { mi::mi_option_set(mi::mi_option_limit_os_alloc, 1) };
                let place = if grow() {
                    ABOVE
                } else {
                    unsafe { mi::mi_option_set(mi::mi_option_limit_os_alloc, 0) };
                    ANYWHERE
                };
                PLACE.store(place, Ordering::Release);
                return place;
            }
            Err(UNSET | BUSY) => std::hint::spin_loop(),
            Err(place) => return place,
        }
    }
}

fn more(arenas: usize) -> bool {
    while GROWING.swap(true, Ordering::Acquire) {
        std::hint::spin_loop();
    }
    let grown = ARENAS.load(Ordering::Acquire) != arenas || grow();
    GROWING.store(false, Ordering::Release);
    grown
}

fn retried(make: impl Fn() -> *mut u8) -> *mut u8 {
    let above = match PLACE.load(Ordering::Relaxed) {
        ABOVE => true,
        ANYWHERE => false,
        _ => place() == ABOVE,
    };
    let arenas = ARENAS.load(Ordering::Acquire);
    let at = make();
    if at.is_null() && above && more(arenas) {
        make()
    } else {
        at
    }
}

fn apart(layout: Layout) -> bool {
    layout.size() > APART || layout.align() > SLICE
}

fn whole(layout: Layout) -> *mut u8 {
    let kind = mem::MEM_RESERVE | mem::MEM_COMMIT;
    let at = reserve(layout.size(), layout.align(), kind, (FLOOR, CEILING));
    if at.is_null() {
        reserve(layout.size(), layout.align(), kind, (0, 0)).cast()
    } else {
        at.cast()
    }
}

pub(crate) fn said() {
    let first = FIRST.load(Ordering::Relaxed);
    if place() == ABOVE {
        tracing::info!(
            at = format_args!("{first:#x}"),
            "port heap: our own memory lies above the title's address space"
        );
    } else {
        tracing::warn!(
            "port heap: no room above the title's address space; our own memory lies where the system puts it"
        );
    }
}

unsafe impl GlobalAlloc for PortHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if apart(layout) {
            return whole(layout);
        }
        retried(|| unsafe { MiMalloc.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if apart(layout) {
            return whole(layout);
        }
        retried(|| unsafe { MiMalloc.alloc_zeroed(layout) })
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if apart(layout) {
            unsafe { mem::VirtualFree(ptr.cast(), 0, mem::MEM_RELEASE) };
        } else {
            unsafe { MiMalloc.dealloc(ptr, layout) }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let new = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        if !apart(layout) && !apart(new) {
            return retried(|| unsafe { MiMalloc.realloc(ptr, layout, size) });
        }
        let moved = unsafe { self.alloc(new) };
        if !moved.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, moved, layout.size().min(size));
                self.dealloc(ptr, layout);
            }
        }
        moved
    }
}

#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: PortHeap = PortHeap;
