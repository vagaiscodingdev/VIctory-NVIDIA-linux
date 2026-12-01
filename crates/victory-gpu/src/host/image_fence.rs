use std::collections::HashMap;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{LazyLock, Mutex};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_BUFFER, ID3D12Resource};
use windows::core::Interface;

static AUDIT: LazyLock<bool> = LazyLock::new(|| crate::switch::on("VICTORY_IMAGE_FENCE_AUDIT"));
static SENT: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static LATEST: AtomicU64 = AtomicU64::new(0);
static BIRTH: LazyLock<[Mutex<HashMap<usize, u64>>; 32]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::default()));
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn sending(value: u64) {
    SENT.store(value, Release);
}

fn done(host: &super::Host) -> u64 {
    let value = unsafe { host.fence.GetCompletedValue() };
    if value == u64::MAX {
        super::fail(format_args!("device removed at image publication"));
    }
    DONE.fetch_max(value, AcqRel);
    value
}

fn shard(raw: usize) -> &'static Mutex<HashMap<usize, u64>> {
    &BIRTH[(raw >> 4 ^ raw >> 12) % BIRTH.len()]
}

pub(super) fn allocated(object: &impl Interface) {
    let cut = SENT.load(Acquire);
    if cut <= DONE.load(Acquire) {
        return;
    }
    let Some(host) = super::HOST.get().and_then(Option::as_ref) else {
        return;
    };
    let completed = done(host);
    if cut <= completed {
        return;
    }
    let Ok(texture) = object.cast::<ID3D12Resource>() else {
        return;
    };
    if unsafe { texture.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return;
    }
    let raw = texture.as_raw() as usize;
    let mut map = shard(raw).lock().unwrap_or_else(|e| e.into_inner());
    map.retain(|_, v| *v > completed);
    map.insert(raw, cut);
    LATEST.fetch_max(cut, Release);
    STATS[0].fetch_add(1, Relaxed);
}

fn pending(texture: &ID3D12Resource) -> Option<(&'static super::Host, u64)> {
    let last = DONE.load(Acquire);
    if LATEST.load(Acquire) <= last {
        return None;
    }
    let raw = texture.as_raw() as usize;
    let cut = shard(raw)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&raw)
        .copied()?;
    if cut <= last {
        return None;
    }
    let host = super::HOST.get()?.as_ref()?;
    (cut > done(host)).then_some((host, cut))
}

pub(crate) fn before(texture: &ID3D12Resource) {
    let Some((host, cut)) = pending(texture) else {
        return;
    };
    let at = std::time::Instant::now();
    if let Err(e) = unsafe { host.fence.SetEventOnCompletion(cut, HANDLE::default()) } {
        super::fail(format_args!("could not wait for image publication: {e}"));
    }
    if done(host) < cut {
        super::fail(format_args!("image publication fence incomplete"));
    }
    let us = at.elapsed().as_micros() as u64;
    STATS[1].fetch_add(1, Relaxed);
    STATS[2].fetch_add(us, Relaxed);
    STATS[3].fetch_max(us, Relaxed);
}

pub(crate) fn published(resource: Option<&ID3D12Resource>) {
    if !*AUDIT {
        return;
    }
    if let Some(texture) = resource {
        STATS[4].fetch_add(1, Relaxed);
        if pending(texture).is_some() {
            STATS[5].fetch_add(1, Relaxed);
        }
    }
}

pub(super) fn status() {
    if !*AUDIT {
        return;
    }
    let [births, waits, wait_us, max_us, observed, exposed] =
        STATS.each_ref().map(|x| x.load(Relaxed));
    tracing::info!(
        births,
        waits,
        wait_us,
        max_us,
        observed,
        exposed,
        "shared descriptor image fences"
    );
}
