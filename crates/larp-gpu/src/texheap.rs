//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_try_place(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
        grow_cost: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_grow_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        past_target: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
}

/// The size of a heap of the pools' (`16 MiB` keeps D3D12MA empty-block
/// slack and single-allocation pinning small on 4 GiB GPUs while textures above
/// it still get dedicated heaps cleanly).
pub(crate) const BLOCK: u64 = 16 << 20;

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), BLOCK, &mut allocator).ok()?;
                    Ok(Allocator(allocator))
                })()
            };
            match made {
                Ok(allocator) => {
                    tracing::info!(
                        "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                         layer's pools, a heap made while the card's budget allows",
                        BLOCK >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
fn record_placed(bytes: u64, how: u32, saved: u64) {
    if how & 3 == 1 {
        crate::cardmem::add(crate::cardmem::PAST_TARGET, 1);
    } else if how & 3 == 2 {
        crate::cardmem::add(crate::cardmem::OWN_HEAP, 1);
    } else if how & 3 == 3 {
        crate::cardmem::add(crate::cardmem::PAST_TARGET, 1);
        crate::cardmem::add(crate::cardmem::OWN_HEAP, 1);
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextureAllocError {
    /// Denied temporarily by card memory target/headroom policy or D3D12 `E_OUTOFMEMORY`.
    BudgetRefused,
    /// Permanent creation or descriptor error (never succeeds on retry).
    Permanent,
}

/// Soft ceiling for optional streamed texture heap growth past the global
/// DXGI target: keeps ~1/4 of target (bounded to 736–768 MiB) available so
/// tight card budgets don't starve visible character/world SRVs to NULL while
/// preventing `texheap` fragmentation from pinning excess VRAM on 4 GiB GPUs.
fn optional_past_target_cap(target: u64) -> u64 {
    (target / 4).clamp(736 << 20, 768 << 20)
}

fn should_allow_optional_past_target(
    optional: bool,
    current_heap_bytes: u64,
    grow_cost: u64,
    target: Option<u64>,
) -> bool {
    optional && target.is_some_and(|t| current_heap_bytes.saturating_add(grow_cost) <= optional_past_target_cap(t))
}

#[track_caller]
pub(crate) fn try_texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    optional: bool,
) -> Result<ID3D12Resource, TextureAllocError> {
    let allocator = allocator(host).ok_or(TextureAllocError::Permanent)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved, mut grow_cost) = (0u64, 0u32, 0u64, BLOCK);
    let try_existing = |texture: &mut *mut c_void,
                        bytes: &mut u64,
                        how: &mut u32,
                        saved: &mut u64,
                        grow_cost: &mut u64| unsafe {
        larp_d3d12ma_try_place(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            texture,
            bytes,
            how,
            saved,
            grow_cost,
        )
    };
    if try_existing(&mut texture, &mut bytes, &mut how, &mut saved, &mut grow_cost).is_ok()
        && !texture.is_null()
    {
        record_placed(bytes, how, saved);
        return Ok(unsafe { ID3D12Resource::from_raw(texture.cast()) });
    }
    let cost = grow_cost.max(BLOCK);
    let mut reservation = crate::cardmem::reserve_grow(cost, false);
    if reservation.is_none() {
        let heaps_before_reclaim = bytes_raw(allocator.0);
        crate::host::reap_completed();
        let reclaimed = crate::mips::reclaim_cold(cost);
        if reclaimed > 0 {
            crate::host::reap_completed();
        }
        let heaps_after_reclaim = bytes_raw(allocator.0);
        RECLAIM_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        RECLAIM_STATS[1].fetch_add(reclaimed, std::sync::atomic::Ordering::Relaxed);
        RECLAIM_STATS[2].fetch_add(heaps_before_reclaim.saturating_sub(heaps_after_reclaim), std::sync::atomic::Ordering::Relaxed);
        if try_existing(&mut texture, &mut bytes, &mut how, &mut saved, &mut grow_cost).is_ok()
            && !texture.is_null()
        {
            RECLAIM_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            record_placed(bytes, how, saved);
            return Ok(unsafe { ID3D12Resource::from_raw(texture.cast()) });
        }
        reservation = crate::cardmem::reserve_grow(cost, false);
    }
    let allow_optional_past_target = reservation.is_none()
        && optional
        && should_allow_optional_past_target(
            optional,
            bytes_raw(allocator.0),
            cost,
            crate::cardmem::figures().map(|f| f.target()),
        );
    let (guard, past_target) = match reservation {
        Some(g) => (g, false),
        None if optional && !allow_optional_past_target => {
            OPT_REFUSED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            OPT_REFUSED_STATS[1].fetch_add(cost, std::sync::atomic::Ordering::Relaxed);
            crate::cardmem::add(crate::cardmem::GROW_REFUSED, 1);
            return Err(TextureAllocError::BudgetRefused);
        }
        None => (crate::cardmem::reserve_grow(cost, true).ok_or(TextureAllocError::BudgetRefused)?, true),
    };
    let heaps_before = bytes_raw(allocator.0);
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_grow_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            past_target.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        drop(guard);
        let budget_err = made == windows::Win32::Foundation::E_OUTOFMEMORY;
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                budget_err,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return Err(if budget_err { TextureAllocError::BudgetRefused } else { TextureAllocError::Permanent });
    }
    let heaps_after = bytes_raw(allocator.0);
    let grown = heaps_after.saturating_sub(heaps_before);
    let committed = if how & 2 != 0 { cost.max(grown) } else { grown };
    if past_target {
        REQ_GROW_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        REQ_GROW_STATS[1].fetch_add(committed, std::sync::atomic::Ordering::Relaxed);
    }
    guard.commit(committed);
    record_placed(bytes, how, saved);
    // SAFETY: a reference `CreatePlacedResource` gave us.
    Ok(unsafe { ID3D12Resource::from_raw(texture.cast()) })
}

#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    optional: bool,
) -> Option<ID3D12Resource> {
    try_texture(host, desc, state, optional).ok()
}

fn bytes_raw(allocator: *mut c_void) -> u64 {
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: `allocator` is live for the process lifetime once initialized.
    unsafe { larp_d3d12ma_bytes(allocator, &mut heaps, &mut taken) };
    heaps
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

static REQ_GROW_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static OPT_REFUSED_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static RECLAIM_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn diag_snapshot() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        REQ_GROW_STATS[0].load(Relaxed),
        REQ_GROW_STATS[1].load(Relaxed),
        OPT_REFUSED_STATS[0].load(Relaxed),
        OPT_REFUSED_STATS[1].load(Relaxed),
        RECLAIM_STATS[0].load(Relaxed),
        RECLAIM_STATS[1].load(Relaxed),
        RECLAIM_STATS[2].load(Relaxed),
        RECLAIM_STATS[3].load(Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, optional_past_target_cap, should_allow_optional_past_target};

    #[test]
    fn optional_past_target_cap_is_clamped_to_safe_bounds() {
        assert_eq!(optional_past_target_cap(1500 << 20), 736 << 20);
        assert_eq!(optional_past_target_cap(2644 << 20), 736 << 20);
        assert_eq!(optional_past_target_cap(3000 << 20), 750 << 20);
        assert_eq!(optional_past_target_cap(3088 << 20), 768 << 20);
        assert_eq!(optional_past_target_cap(8192 << 20), 768 << 20);
    }

    #[test]
    fn optional_past_target_growth_stops_at_ceiling() {
        let target = Some(2644 << 20);
        let cap = optional_past_target_cap(2644 << 20);
        assert!(should_allow_optional_past_target(true, 704 << 20, BLOCK, target));
        assert!(should_allow_optional_past_target(true, cap - BLOCK, BLOCK, target));
        assert!(!should_allow_optional_past_target(true, cap, BLOCK, target));
        assert!(!should_allow_optional_past_target(false, 704 << 20, BLOCK, target));
        assert!(!should_allow_optional_past_target(true, 704 << 20, BLOCK, None));
    }
}
