use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, Once, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{BOOL, HRESULT, Interface};

use super::Host;

type P = *mut c_void;

const QUERIES: usize = 1 << 17;
const FIRST: usize = 16;
const MOST: usize = 128;
const SLOTS: usize = 128;
const SHARDS: usize = 64;
const NONE: u32 = u32::MAX;

const BEGIN: u8 = 0;
const DRAW: u8 = 1;
const INDEXED: u8 = 2;
const DISPATCH: u8 = 3;
const MESH: u8 = 4;
const INDIRECT: u8 = 5;
const COPY_BUFFER: u8 = 6;
const COPY_TEXTURE: u8 = 7;
const COPY_RESOURCE: u8 = 8;
const RESOLVE: u8 = 9;
const BARRIER: u8 = 10;
const CLEAR_DEPTH: u8 = 11;
const CLEAR_TARGET: u8 = 12;
const CLEAR_UAV: u8 = 13;
const DISCARD: u8 = 14;
const TARGETS: u8 = 15;
const MARK: u8 = 16;
const END: u8 = 17;

const NEUTRAL: u8 = 0;
const GRAPHICS: u8 = 1;
const COMPUTE: u8 = 2;
const BY_PIPELINE: u8 = 3;

const COARSE: u8 = 1;
const FINE: u8 = 2;

pub(crate) const VERTEX: u8 = 1;
pub(crate) const INDEX: u8 = 2;
pub(crate) const ROOT_CONSTANT: u8 = 3;
pub(crate) const ROOT_READ: u8 = 4;
pub(crate) const ROOT_WRITE: u8 = 5;
pub(crate) const ROOT_ADDRESS: u8 = 6;
pub(crate) const CONSTANT: u8 = 7;
pub(crate) const READ: u8 = 8;
pub(crate) const WRITE: u8 = 9;
pub(crate) const STRUCTURE: u8 = 10;
pub(crate) const TEXTURE: u8 = 11;
pub(crate) const TEXTURE_WRITE: u8 = 12;
pub(crate) const PLACED_TEXTURE: u8 = 13;
pub(crate) const ARGUMENTS: u8 = 14;
pub(crate) const COUNT: u8 = 15;
pub(crate) const BY_ADDRESS: u8 = 16;
pub(crate) const BY_INDEX: u8 = 17;

const NOWHERE: u8 = 0;
const IN_PLACE: u8 = 1;
const COPIED: u8 = 2;
const HOSTED: u8 = 3;
const LOST: u8 = 4;
const NO_POOL: u32 = u32::MAX;
const ITEMS_KEPT: usize = 1 << 21;

struct Config {
    out: Mutex<std::io::BufWriter<std::fs::File>>,
    every: u64,
}

static CONFIG: OnceLock<Option<Config>> = OnceLock::new();

fn config() -> Option<&'static Config> {
    CONFIG
        .get_or_init(|| {
            let path = std::env::var_os("VICTORY_CARD_TILES")?;
            let file = std::fs::File::create(&path)
                .inspect_err(
                    |error| tracing::warn!(%error, ?path, "no file for the card's time by command"),
                )
                .ok()?;
            let every = std::env::var("VICTORY_CARD_TILES_EVERY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(60u64)
                .max(8);
            Some(Config {
                out: Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file)),
                every,
            })
        })
        .as_ref()
}

pub(crate) fn on() -> bool {
    config().is_some()
}

pub(crate) fn open() -> bool {
    OPEN.load(Relaxed) != 0
}

struct Ring {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    data: usize,
    frequency: u64,
}

unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

static RING: OnceLock<Option<Ring>> = OnceLock::new();
static NEXT: AtomicUsize = AtomicUsize::new(0);

fn ring() -> Option<&'static Ring> {
    RING.get()?.as_ref()
}

#[derive(Clone, Copy)]
struct Rec {
    kind: u8,
    scope: u8,
    width: u16,
    height: u16,
    query: u32,
    a: u32,
    b: u32,
    pso: usize,
    first: u32,
    count: u32,
    work: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Item {
    kind: u8,
    home: u8,
    pool: u32,
    extra: u32,
    at: u64,
    len: u64,
    card: u64,
}

#[derive(Default)]
struct Open {
    direct: bool,
    on: u8,
    begun: bool,
    frame: u64,
    seq: u64,
    chunks: Vec<(u32, u32)>,
    room: u32,
    recs: Vec<Rec>,
    pso: usize,
    pipeline: u8,
    class: u8,
    width: u16,
    height: u16,
    scope: u8,
    last: Option<u64>,
    ids: Vec<u32>,
    pending: Option<(u32, u32, u64)>,
}

struct Done {
    list: usize,
    seq: u64,
    frame: u64,
    mode: u8,
    recs: Vec<Rec>,
    ids: Vec<u32>,
}

type Pools = Vec<(usize, u64, bool, bool, u64, u64)>;

type Lists = Mutex<Option<HashMap<usize, Open>>>;

static LISTS: [Lists; SHARDS] = [const { Mutex::new(None) }; SHARDS];
static OPEN: AtomicUsize = AtomicUsize::new(0);
static UNSENT: AtomicUsize = AtomicUsize::new(0);
static SEQ: AtomicU64 = AtomicU64::new(0);
static BATCH: AtomicU64 = AtomicU64::new(0);
static ARMED: AtomicU64 = AtomicU64::new(u64::MAX);
static DONE: Mutex<Vec<Done>> = Mutex::new(Vec::new());
static SENT: Mutex<Vec<(u64, u64, u64, u32)>> = Mutex::new(Vec::new());
static TEXT: Mutex<String> = Mutex::new(String::new());
static CLASSES: Mutex<Option<HashMap<usize, u8>>> = Mutex::new(None);
static SCOPES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
static ITEMS: Mutex<Option<HashMap<Item, u32>>> = Mutex::new(None);
static ITEM: AtomicU32 = AtomicU32::new(0);
static POOLS: Mutex<Pools> = Mutex::new(Vec::new());
static ORIG: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static ORIG_QUEUE: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];

fn lists(list: usize) -> std::sync::MutexGuard<'static, Option<HashMap<usize, Open>>> {
    LISTS[(list >> 6) % SHARDS]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn phase(frame: u64) -> u8 {
    let armed = ARMED.load(Relaxed);
    if frame < armed {
        return 0;
    }
    match frame - armed {
        0 | 1 => COARSE,
        2 | 3 => FINE,
        _ => 0,
    }
}

fn take(n: usize) -> u32 {
    loop {
        let at = NEXT.fetch_add(n, Relaxed) % QUERIES;
        if at + n <= QUERIES {
            return at as u32;
        }
    }
}

unsafe fn stamp(this: P, o: &mut Open) -> u32 {
    let Some(ring) = ring() else {
        return NONE;
    };
    if o.room == 0 {
        let n = (FIRST << o.chunks.len().min(8)).min(MOST);
        let first = take(n);
        unsafe { std::ptr::write_bytes((ring.data + 8 * first as usize) as *mut u8, 0, 8 * n) };
        o.chunks.push((first, 0));
        o.room = n as u32;
    }
    let Some(chunk) = o.chunks.last_mut() else {
        return NONE;
    };
    let query = chunk.0 + chunk.1;
    chunk.1 += 1;
    o.room -= 1;
    if let Some(list) = unsafe { ID3D12GraphicsCommandList::from_raw_borrowed(&this) } {
        unsafe { list.EndQuery(&ring.heap, D3D12_QUERY_TYPE_TIMESTAMP, query) };
    }
    query
}

fn push(o: &mut Open, kind: u8, query: u32, a: u32, b: u32) {
    let (first, count, work) = if matches!(kind, DRAW | INDEXED | DISPATCH | MESH | INDIRECT) {
        o.pending.take().unwrap_or_default()
    } else {
        (0, 0, 0)
    };
    o.recs.push(Rec {
        kind,
        scope: o.scope,
        width: o.width,
        height: o.height,
        query,
        a,
        b,
        pso: o.pso,
        first,
        count,
        work,
    });
}

fn place(kind: u8, at: u64, len: u64) -> (u8, u32, u64) {
    if at == 0 || matches!(kind, BY_ADDRESS | BY_INDEX) {
        return (NOWHERE, NO_POOL, 0);
    }
    if matches!(kind, TEXTURE | TEXTURE_WRITE) {
        return (HOSTED, NO_POOL, 0);
    }
    let pool = crate::um::home(at as usize).map_or(NO_POOL, |home| home.pool);
    let card = crate::um::card_bytes(at as usize, len.max(1) as usize) as u64;
    let rooted = matches!(kind, ROOT_CONSTANT | ROOT_READ | ROOT_WRITE);
    let home = if kind == PLACED_TEXTURE {
        HOSTED
    } else if !rooted && crate::um::mirrored_at(at, len.max(1)) {
        IN_PLACE
    } else {
        match crate::shadow::peek(at, len) {
            Some(shadow) if shadow.in_place() => IN_PLACE,
            Some(_) => COPIED,
            None => LOST,
        }
    };
    (home, pool, card)
}

fn item(kind: u8, at: u64, len: u64, extra: u32) -> u32 {
    let (home, pool, card) = place(kind, at, len);
    let item = Item {
        kind,
        home,
        pool,
        extra,
        at,
        len,
        card,
    };
    let mut items = ITEMS.lock().unwrap_or_else(|e| e.into_inner());
    let items = items.get_or_insert_with(HashMap::new);
    if let Some(&id) = items.get(&item) {
        return id;
    }
    if items.len() >= ITEMS_KEPT {
        items.clear();
    }
    let id = ITEM.fetch_add(1, Relaxed) + 1;
    items.insert(item, id);
    let _ = writeln!(
        TEXT.lock().unwrap_or_else(|e| e.into_inner()),
        "I\t{id}\t{kind}\t{at:x}\t{len}\t{extra}\t{home}\t{}\t{card}",
        pool as i32
    );
    id
}

pub(crate) fn wanted(list: P) -> bool {
    if OPEN.load(Relaxed) == 0 {
        return false;
    }
    lists(list as usize)
        .as_ref()
        .and_then(|l| l.get(&(list as usize)))
        .is_some_and(|o| o.on == FINE)
}

pub(crate) fn reads(list: P, items: &[(u8, u64, u64, u32)], work: u64) {
    let ids: Vec<u32> = items
        .iter()
        .map(|&(kind, at, len, extra)| item(kind, at, len, extra))
        .collect();
    track(list, |o| {
        let first = o.ids.len() as u32;
        o.ids.extend_from_slice(&ids);
        o.pending = Some((first, ids.len() as u32, work));
    });
}

pub(crate) fn packed(at: u64, len: u64) {
    if !on() {
        return;
    }
    let (pool, card, span) = crate::um::home(at as usize)
        .map_or((NO_POOL, false, (0, 0)), |home| {
            (home.pool, home.vram, home.span)
        });
    let _ = writeln!(
        TEXT.lock().unwrap_or_else(|e| e.into_inner()),
        "K\t{}\t{at:x}\t{len}\t{}\t{}\t{:x}\t{}",
        crate::frame::current(),
        pool as i32,
        u8::from(card),
        span.0,
        span.1
    );
}

fn track(this: P, f: impl FnOnce(&mut Open)) {
    if OPEN.load(Relaxed) == 0 {
        return;
    }
    let mut lists = lists(this as usize);
    if let Some(o) = lists.as_mut().and_then(|l| l.get_mut(&(this as usize)))
        && o.on != 0
    {
        f(o);
    }
}

fn class_of(pso: usize) -> u8 {
    CLASSES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|c| c.get(&pso).copied())
        .unwrap_or(NEUTRAL)
}

unsafe fn before(this: P, class: u8) {
    track(this, |o| {
        if !o.begun {
            o.begun = true;
            let query = unsafe { stamp(this, o) };
            push(o, BEGIN, query, 0, 0);
        }
        let class = if class == BY_PIPELINE {
            o.pipeline
        } else {
            class
        };
        if class != NEUTRAL {
            if o.on == COARSE && o.class != NEUTRAL && o.class != class {
                let query = unsafe { stamp(this, o) };
                push(o, MARK, query, 0, 0);
            }
            o.class = class;
        }
    });
}

unsafe fn after(this: P, kind: u8, a: u32, b: u32) {
    track(this, |o| {
        let query = if o.on == FINE || kind == TARGETS {
            unsafe { stamp(this, o) }
        } else {
            NONE
        };
        push(o, kind, query, a, b);
    });
}

unsafe fn orig<F: Copy>(slot: usize) -> F {
    unsafe { std::mem::transmute_copy(&ORIG[slot].load(Relaxed)) }
}

macro_rules! slot {
    ($table:ident . $name:ident) => {
        std::mem::offset_of!($table, $name) / 8
    };
}

macro_rules! hook {
    ($name:ident, $table:ident . $method:ident, ($($arg:ident: $ty:ty),*), $class:expr, $kind:expr, $a:expr, $b:expr) => {
        unsafe extern "system" fn $name(this: P $(, $arg: $ty)*) {
            unsafe {
                before(this, $class);
                orig::<unsafe extern "system" fn(P $(, $ty)*)>(slot!($table.$method))(this $(, $arg)*);
                after(this, $kind, $a, $b);
            }
        }
    };
}

fn volume(x: u32, y: u32, z: u32) -> u32 {
    x.saturating_mul(y).saturating_mul(z)
}

unsafe fn barrier_bits(n: u32, barriers: *const D3D12_RESOURCE_BARRIER) -> u32 {
    if barriers.is_null() {
        return 0;
    }
    let drawn = D3D12_RESOURCE_STATE_RENDER_TARGET.0 | D3D12_RESOURCE_STATE_DEPTH_WRITE.0;
    let mut bits = 0;
    for i in 0..n as usize {
        let b = unsafe { &*barriers.add(i) };
        match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                bits |= 1;
                let t = unsafe { &b.Anonymous.Transition };
                if t.StateBefore.0 & drawn != 0 {
                    bits |= 8;
                }
                if t.StateBefore.0 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 != 0 {
                    bits |= 16;
                }
                if t.StateAfter.0 & drawn != 0 {
                    bits |= 32;
                }
            }
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => bits |= 2,
            D3D12_RESOURCE_BARRIER_TYPE_UAV => bits |= 4,
            _ => {}
        }
    }
    bits
}

hook!(
    draw,
    ID3D12GraphicsCommandList_Vtbl.DrawInstanced,
    (a: u32, b: u32, c: u32, d: u32),
    GRAPHICS,
    DRAW,
    a,
    b
);
hook!(
    indexed,
    ID3D12GraphicsCommandList_Vtbl.DrawIndexedInstanced,
    (a: u32, b: u32, c: u32, d: i32, e: u32),
    GRAPHICS,
    INDEXED,
    a,
    b
);
hook!(
    dispatch,
    ID3D12GraphicsCommandList_Vtbl.Dispatch,
    (x: u32, y: u32, z: u32),
    COMPUTE,
    DISPATCH,
    volume(x, y, z),
    x
);
hook!(
    mesh,
    ID3D12GraphicsCommandList6_Vtbl.DispatchMesh,
    (x: u32, y: u32, z: u32),
    GRAPHICS,
    MESH,
    volume(x, y, z),
    x
);
hook!(
    indirect,
    ID3D12GraphicsCommandList_Vtbl.ExecuteIndirect,
    (signature: P, most: u32, arguments: P, at: u64, count: P, count_at: u64),
    BY_PIPELINE,
    INDIRECT,
    most,
    u32::from(!count.is_null())
);
hook!(
    copy_buffer,
    ID3D12GraphicsCommandList_Vtbl.CopyBufferRegion,
    (to: P, at: u64, from: P, from_at: u64, bytes: u64),
    NEUTRAL,
    COPY_BUFFER,
    bytes.min(u64::from(u32::MAX)) as u32,
    0
);
hook!(
    copy_texture,
    ID3D12GraphicsCommandList_Vtbl.CopyTextureRegion,
    (
        to: *const D3D12_TEXTURE_COPY_LOCATION,
        x: u32,
        y: u32,
        z: u32,
        from: *const D3D12_TEXTURE_COPY_LOCATION,
        part: *const D3D12_BOX
    ),
    NEUTRAL,
    COPY_TEXTURE,
    0,
    0
);
hook!(
    copy_resource,
    ID3D12GraphicsCommandList_Vtbl.CopyResource,
    (to: P, from: P),
    NEUTRAL,
    COPY_RESOURCE,
    0,
    0
);
hook!(
    resolve,
    ID3D12GraphicsCommandList_Vtbl.ResolveSubresource,
    (to: P, to_part: u32, from: P, from_part: u32, format: DXGI_FORMAT),
    NEUTRAL,
    RESOLVE,
    0,
    0
);
hook!(
    barrier,
    ID3D12GraphicsCommandList_Vtbl.ResourceBarrier,
    (n: u32, barriers: *const D3D12_RESOURCE_BARRIER),
    NEUTRAL,
    BARRIER,
    n,
    barrier_bits(n, barriers)
);
hook!(
    targets,
    ID3D12GraphicsCommandList_Vtbl.OMSetRenderTargets,
    (
        n: u32,
        views: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        range: BOOL,
        depth: *const D3D12_CPU_DESCRIPTOR_HANDLE
    ),
    NEUTRAL,
    TARGETS,
    n,
    u32::from(!depth.is_null())
);
hook!(
    clear_depth,
    ID3D12GraphicsCommandList_Vtbl.ClearDepthStencilView,
    (
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        n: u32,
        rects: *const RECT
    ),
    NEUTRAL,
    CLEAR_DEPTH,
    flags.0 as u32,
    n
);
hook!(
    clear_target,
    ID3D12GraphicsCommandList_Vtbl.ClearRenderTargetView,
    (view: D3D12_CPU_DESCRIPTOR_HANDLE, colour: *const f32, n: u32, rects: *const RECT),
    NEUTRAL,
    CLEAR_TARGET,
    n,
    0
);
hook!(
    clear_uint,
    ID3D12GraphicsCommandList_Vtbl.ClearUnorderedAccessViewUint,
    (
        shown: D3D12_GPU_DESCRIPTOR_HANDLE,
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: P,
        values: *const u32,
        n: u32,
        rects: *const RECT
    ),
    NEUTRAL,
    CLEAR_UAV,
    n,
    0
);
hook!(
    clear_float,
    ID3D12GraphicsCommandList_Vtbl.ClearUnorderedAccessViewFloat,
    (
        shown: D3D12_GPU_DESCRIPTOR_HANDLE,
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: P,
        values: *const f32,
        n: u32,
        rects: *const RECT
    ),
    NEUTRAL,
    CLEAR_UAV,
    n,
    1
);
hook!(
    discard,
    ID3D12GraphicsCommandList_Vtbl.DiscardResource,
    (resource: P, region: *const D3D12_DISCARD_REGION),
    NEUTRAL,
    DISCARD,
    0,
    0
);

unsafe extern "system" fn pipeline(this: P, pso: P) {
    unsafe {
        orig::<unsafe extern "system" fn(P, P)>(slot!(
            ID3D12GraphicsCommandList_Vtbl.SetPipelineState
        ))(this, pso)
    };
    track(this, |o| {
        o.pso = pso as usize;
        o.pipeline = class_of(pso as usize);
    });
}

unsafe extern "system" fn viewports(this: P, n: u32, views: *const D3D12_VIEWPORT) {
    unsafe {
        orig::<unsafe extern "system" fn(P, u32, *const D3D12_VIEWPORT)>(slot!(
            ID3D12GraphicsCommandList_Vtbl.RSSetViewports
        ))(this, n, views)
    };
    if n > 0 && !views.is_null() {
        let (width, height) = unsafe { ((*views).Width, (*views).Height) };
        track(this, |o| {
            o.width = width as u16;
            o.height = height as u16;
        });
    }
}

fn direct(this: P) -> bool {
    unsafe { ID3D12GraphicsCommandList::from_raw_borrowed(&this) }
        .is_some_and(|list| unsafe { list.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT)
}

fn fresh(this: P, pso: usize) {
    let frame = crate::frame::current();
    let mut lists = lists(this as usize);
    let o = lists
        .get_or_insert_with(HashMap::new)
        .entry(this as usize)
        .or_insert_with(|| Open {
            direct: direct(this),
            ..Default::default()
        });
    if o.on != 0 {
        OPEN.fetch_sub(1, Relaxed);
    }
    if o.last.take().is_some() {
        UNSENT.fetch_sub(1, Relaxed);
    }
    o.on = if o.direct { phase(frame) } else { 0 };
    o.begun = false;
    o.frame = frame;
    o.seq = SEQ.fetch_add(1, Relaxed);
    o.chunks.clear();
    o.room = 0;
    o.recs.clear();
    o.pso = pso;
    o.pipeline = class_of(pso);
    o.class = NEUTRAL;
    o.width = 0;
    o.height = 0;
    o.scope = 0;
    o.ids.clear();
    o.pending = None;
    if o.on != 0 {
        OPEN.fetch_add(1, Relaxed);
    }
}

unsafe extern "system" fn reset(this: P, allocator: P, pso: P) -> HRESULT {
    let result = unsafe {
        orig::<unsafe extern "system" fn(P, P, P) -> HRESULT>(slot!(
            ID3D12GraphicsCommandList_Vtbl.Reset
        ))(this, allocator, pso)
    };
    if result.is_ok() {
        fresh(this, pso as usize);
    }
    result
}

unsafe fn finish(this: P) {
    if OPEN.load(Relaxed) == 0 {
        return;
    }
    let mut lists = lists(this as usize);
    let Some(o) = lists.as_mut().and_then(|l| l.get_mut(&(this as usize))) else {
        return;
    };
    if o.on == 0 {
        return;
    }
    if o.begun
        && let Some(ring) = ring()
    {
        let query = unsafe { stamp(this, o) };
        push(o, END, query, 0, 0);
        if let Some(list) = unsafe { ID3D12GraphicsCommandList::from_raw_borrowed(&this) } {
            for &(first, used) in &o.chunks {
                unsafe {
                    list.ResolveQueryData(
                        &ring.heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        first,
                        used,
                        &ring.back,
                        8 * u64::from(first),
                    )
                };
            }
        }
        DONE.lock().unwrap_or_else(|e| e.into_inner()).push(Done {
            list: this as usize,
            seq: o.seq,
            frame: o.frame,
            mode: o.on,
            recs: std::mem::take(&mut o.recs),
            ids: std::mem::take(&mut o.ids),
        });
        o.last = Some(o.seq);
        UNSENT.fetch_add(1, Relaxed);
    }
    o.on = 0;
    OPEN.fetch_sub(1, Relaxed);
}

unsafe extern "system" fn close(this: P) -> HRESULT {
    unsafe {
        finish(this);
        orig::<unsafe extern "system" fn(P) -> HRESULT>(slot!(
            ID3D12GraphicsCommandList_Vtbl.Close
        ))(this)
    }
}

unsafe extern "system" fn execute(this: P, n: u32, sent: *const P) {
    if UNSENT.load(Relaxed) != 0 && !sent.is_null() {
        let now = crate::timeline::ticks();
        let batch = BATCH.fetch_add(1, Relaxed);
        for i in 0..n as usize {
            let list = unsafe { *sent.add(i) } as usize;
            let seq = lists(list)
                .as_mut()
                .and_then(|l| l.get_mut(&list))
                .and_then(|o| o.last.take());
            if let Some(seq) = seq {
                UNSENT.fetch_sub(1, Relaxed);
                SENT.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((seq, now, batch, i as u32));
            }
        }
    }
    let run: unsafe extern "system" fn(P, u32, *const P) = unsafe {
        std::mem::transmute_copy(
            &ORIG_QUEUE[slot!(ID3D12CommandQueue_Vtbl.ExecuteCommandLists)].load(Relaxed),
        )
    };
    unsafe { run(this, n, sent) }
}

pub(crate) fn named(object: usize, compute: bool, name: &str) {
    if !on() {
        return;
    }
    let class = if compute { COMPUTE } else { GRAPHICS };
    CLASSES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(object, class);
    let _ = writeln!(
        TEXT.lock().unwrap_or_else(|e| e.into_inner()),
        "P\t{object:x}\t{class}\t{name}"
    );
}

pub(crate) struct Scope(usize, u8);

fn scope_id(label: &'static str) -> u8 {
    let mut scopes = SCOPES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(at) = scopes.iter().position(|s| std::ptr::eq(*s, label)) {
        return at as u8 + 1;
    }
    scopes.push(label);
    let _ = writeln!(
        TEXT.lock().unwrap_or_else(|e| e.into_inner()),
        "X\t{}\t{label}",
        scopes.len()
    );
    scopes.len() as u8
}

pub(crate) fn scope(list: &ID3D12GraphicsCommandList, label: &'static str) -> Option<Scope> {
    if OPEN.load(Relaxed) == 0 {
        return None;
    }
    let this = list.as_raw();
    let id = scope_id(label);
    let mut before = None;
    track(this, |o| {
        before = Some(o.scope);
        o.scope = id;
    });
    before.map(|b| Scope(this as usize, b))
}

impl Drop for Scope {
    fn drop(&mut self) {
        track(self.0 as P, |o| o.scope = self.1);
    }
}

unsafe fn patch(table: *mut usize, hooks: &[(usize, usize)], keep: &[AtomicUsize; SLOTS]) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let size = 8 * (hooks.iter().map(|h| h.0).max().unwrap_or(0) + 1);
    let mut old = 0;
    if unsafe { VirtualProtect(table.cast(), size, PAGE_READWRITE, &mut old) } == 0 {
        return false;
    }
    for &(slot, hook) in hooks {
        unsafe {
            keep[slot].store(table.add(slot).read(), Relaxed);
            table.add(slot).write(hook);
        }
    }
    unsafe { VirtualProtect(table.cast(), size, old, &mut old) };
    true
}

impl Host {
    fn make_tile_ring(&self) -> windows::core::Result<Ring> {
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: QUERIES as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let back = self
                .read_back_buffer(8 * QUERIES as u64)
                .ok_or_else(windows::core::Error::empty)?;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data))?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, 8 * QUERIES);
            Ok(Ring {
                heap,
                back,
                data: data as usize,
                frequency: self.queue.GetTimestampFrequency()?,
            })
        }
    }

    pub(super) fn tile(&self, list: &ID3D12GraphicsCommandList) {
        static ONCE: Once = Once::new();
        if !on() {
            return;
        }
        ONCE.call_once(|| {
            let ring = self
                .make_tile_ring()
                .inspect_err(|error| tracing::warn!(%error, "no stamps for the card's time by command"))
                .ok();
            let made = ring.is_some();
            let _ = RING.set(ring);
            if !made {
                return;
            }
            let hooks = [
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.Close),
                    close as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.Reset),
                    reset as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.DrawInstanced),
                    draw as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.DrawIndexedInstanced),
                    indexed as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.Dispatch),
                    dispatch as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList6_Vtbl.DispatchMesh),
                    mesh as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.ExecuteIndirect),
                    indirect as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.CopyBufferRegion),
                    copy_buffer as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.CopyTextureRegion),
                    copy_texture as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.CopyResource),
                    copy_resource as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.ResolveSubresource),
                    resolve as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.ResourceBarrier),
                    barrier as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.OMSetRenderTargets),
                    targets as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.ClearDepthStencilView),
                    clear_depth as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.ClearRenderTargetView),
                    clear_target as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.ClearUnorderedAccessViewUint),
                    clear_uint as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.ClearUnorderedAccessViewFloat),
                    clear_float as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.DiscardResource),
                    discard as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.SetPipelineState),
                    pipeline as *const () as usize,
                ),
                (
                    slot!(ID3D12GraphicsCommandList_Vtbl.RSSetViewports),
                    viewports as *const () as usize,
                ),
            ];
            let queue = [(
                slot!(ID3D12CommandQueue_Vtbl.ExecuteCommandLists),
                execute as *const () as usize,
            )];
            let patched = unsafe {
                patch(*(list.as_raw() as *const *mut usize), &hooks, &ORIG)
                    && patch(
                        *(self.queue.as_raw() as *const *mut usize),
                        &queue,
                        &ORIG_QUEUE,
                    )
            };
            tracing::info!(
                patched,
                "the card's time by command is recorded in sampled frames (VICTORY_CARD_TILES)"
            );
        });
    }
}

pub(crate) fn line() {
    write(crate::frame::current());
}

fn write(now: u64) {
    let (Some(config), Some(ring)) = (config(), ring()) else {
        return;
    };
    let ready: Vec<Done> = {
        let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
        let (ready, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut *done)
            .into_iter()
            .partition(|d| d.frame + 4 <= now);
        *done = wait;
        ready
    };
    let sent = std::mem::take(&mut *SENT.lock().unwrap_or_else(|e| e.into_inner()));
    let text = std::mem::take(&mut *TEXT.lock().unwrap_or_else(|e| e.into_inner()));
    let mut out = config.out.lock().unwrap_or_else(|e| e.into_inner());
    let _ = out.write_all(text.as_bytes());
    if let Some(host) = super::made_host()
        && let Ok((card, pc)) = super::stamps::calibration(&host.queue)
    {
        let before = crate::timeline::ticks();
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let after = crate::timeline::ticks();
        let _ = writeln!(
            out,
            "C\t{card}\t{pc}\t{}\t{}\t{now}\t{}\t{}\t{}\t{}\t{wall}",
            ring.frequency,
            crate::timeline::frequency(),
            NEXT.load(Relaxed),
            OPEN.load(Relaxed),
            UNSENT.load(Relaxed),
            before + (after - before) / 2
        );
    }
    for (seq, at, batch, index) in sent {
        let _ = writeln!(out, "S\t{seq}\t{at}\t{batch}\t{index}");
    }
    if !ready.is_empty() {
        let pools = crate::um::pools();
        let mut last = POOLS.lock().unwrap_or_else(|e| e.into_inner());
        if *last != pools {
            for &(id, bytes, card, dead, views, shown) in &pools {
                let _ = writeln!(
                    out,
                    "O\t{now}\t{id}\t{bytes}\t{}\t{}\t{views}\t{shown}",
                    u8::from(card),
                    u8::from(dead)
                );
            }
            *last = pools;
        }
    }
    let mut joined = String::new();
    for d in &ready {
        let _ = writeln!(
            out,
            "L\t{}\t{:x}\t{}\t{}\t{}",
            d.seq,
            d.list,
            d.frame,
            d.mode,
            d.recs.len()
        );
        for r in &d.recs {
            let tick = if r.query == NONE {
                0
            } else {
                unsafe { ((ring.data + 8 * r.query as usize) as *const u64).read_volatile() }
            };
            joined.clear();
            let ids = d
                .ids
                .get(r.first as usize..(r.first + r.count) as usize)
                .unwrap_or_default();
            for (n, id) in ids.iter().enumerate() {
                if n > 0 {
                    joined.push(',');
                }
                let _ = write!(joined, "{id}");
            }
            let _ = writeln!(
                out,
                "R\t{}\t{}\t{tick}\t{:x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.kind,
                u8::from(r.query != NONE),
                r.pso,
                r.a,
                r.b,
                r.width,
                r.height,
                r.scope,
                r.work,
                if joined.is_empty() { "-" } else { &joined }
            );
        }
    }
    let _ = out.flush();
    drop(out);
    let idle = DONE.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    let armed = ARMED.load(Relaxed);
    if idle && (armed == u64::MAX || now >= armed.saturating_add(config.every)) {
        ARMED.store(now + 2, Relaxed);
    }
}
