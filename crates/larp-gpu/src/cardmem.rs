//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// Additional configurable headroom kept free under [`Figures::target`] on
/// low-VRAM GPUs (in bytes). Default: 128 MiB when budget <= 4 GiB, 0 on
/// larger GPUs. Override with `LARP_VRAM_HEADROOM_MB=<n>`.
const DEFAULT_LOW_VRAM_HEADROOM: u64 = 128 << 20;
const LOW_VRAM_BUDGET_CUTOFF: u64 = 4096 << 20;

fn parse_headroom_mb(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    Some(mb.min(1 << 20) << 20)
}

fn headroom_override() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let h = parse_headroom_mb(std::env::var("LARP_VRAM_HEADROOM_MB").ok().as_deref());
        if let Some(bytes) = h {
            tracing::info!(mb = bytes >> 20, "card memory headroom override (LARP_VRAM_HEADROOM_MB)");
        }
        h
    })
}

fn headroom_for(figures: Figures) -> u64 {
    headroom_for_with(figures.budget, figures.system, headroom_override())
}

fn headroom_for_with(budget: u64, system: u64, override_bytes: Option<u64>) -> u64 {
    if let Some(bytes) = override_bytes {
        return bytes;
    }
    if budget > 0 && budget <= LOW_VRAM_BUDGET_CUTOFF && system.saturating_sub(budget) < DEFAULT_LOW_VRAM_HEADROOM {
        DEFAULT_LOW_VRAM_HEADROOM
    } else {
        0
    }
}

/// The card's room under the target at the last look, with the count of
/// looks it is from, in one word ([`room`]): the count in the high 32 bits,
/// the room in the low 32 in [`ROOM_UNIT`]s, [`NO_FIGURES`] where the system
/// reports none. One word, so a reader never pairs one look's count with
/// another look's room. Before a look: count 0, no figures.
static ROOM_LOOK: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
/// Monotonic counter bumped whenever VRAM headroom recovers (larger DXGI look,
/// mip reclamation, texture retirement, or unplaced buffer release).
static RECOVERY_EPOCH: AtomicU64 = AtomicU64::new(0);
/// The room's unit in [`ROOM_LOOK`]: the pager's own (64 KiB). Rounded down
/// so never past what the look gave.
const ROOM_UNIT: u64 = 64 << 10;
const NO_FIGURES: u32 = u32::MAX;

pub(crate) fn recovery_epoch() -> u64 {
    RECOVERY_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

pub(crate) fn note_recovery() {
    RECOVERY_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn publish_room(word: &AtomicU64, room: Option<u64>) {
    let units = room.map_or(NO_FIGURES, |r| (r / ROOM_UNIT).min(u64::from(NO_FIGURES - 1)) as u32);
    let _ = word.fetch_update(std::sync::atomic::Ordering::Release, Relaxed, |w| {
        Some(((w >> 32).wrapping_add(1) & 0xFFFF_FFFF) << 32 | u64::from(units))
    });
}

fn read_room(word: &AtomicU64) -> (u64, Option<u64>) {
    let w = word.load(std::sync::atomic::Ordering::Acquire);
    let units = w as u32;
    (w >> 32, (units != NO_FIGURES).then(|| u64::from(units) * ROOM_UNIT))
}

/// The card's room under the target as of the last look ([`ROOM_LOOK`]),
/// `None` where the system reports no figures, with the count of looks it
/// is from: without a look, for a caller under a lock of the title's, which
/// a look must not be taken under (`crate::pager`'s loan).
pub(crate) fn room() -> (u64, Option<u64>) {
    read_room(&ROOM_LOOK)
}

/// A look at the card that gave `room` (`None`: no figures), for tests.
#[cfg(test)]
pub(crate) fn set_room(room: Option<u64>) {
    publish_room(&ROOM_LOOK, room);
}

#[derive(Clone, Copy, Default)]
struct BudgetLedger {
    epoch: u64,
    figures: Option<Figures>,
    headroom: u64,
    committed_grow: u64,
    placed_since: u64,
    in_flight_grow: u64,
}

impl BudgetLedger {
    fn refresh(&mut self, figures: Option<Figures>) {
        self.epoch = self.epoch.wrapping_add(1);
        self.figures = figures;
        self.headroom = figures.map_or(0, headroom_for);
        self.committed_grow = 0;
        self.placed_since = 0;
    }

    fn effective_target(&self) -> Option<u64> {
        self.figures.map(|f| f.target().saturating_sub(self.headroom))
    }

    fn projected_used(&self) -> u64 {
        let Some(f) = self.figures else { return 0 };
        f.used
            .saturating_add(self.committed_grow)
            .saturating_add(self.placed_since)
            .saturating_add(self.in_flight_grow)
    }

    fn remaining_room(&self) -> Option<u64> {
        self.effective_target().map(|t| t.saturating_sub(self.projected_used()))
    }

    fn try_reserve_grow(&mut self, bytes: u64, required: bool) -> Option<u64> {
        if let Some(avail) = self.remaining_room()
            && !required
        {
            if bytes > avail {
                return None;
            }
            // Under low-VRAM pressure (< 256 MiB free on <= 4 GiB cards), prevent a single
            // oversized dedicated (> 64 MiB) optional texture from consuming over half of
            // remaining headroom needed by foreground geometry and smaller mips.
            if self.figures.is_some_and(|f| f.budget <= LOW_VRAM_BUDGET_CUTOFF)
                && bytes > (64 << 20)
                && avail < (256 << 20)
                && bytes > avail / 2
            {
                return None;
            }
        }
        self.in_flight_grow = self.in_flight_grow.saturating_add(bytes);
        Some(self.epoch)
    }

    fn finish_grow(&mut self, epoch: u64, reserved: u64, committed: Option<u64>) {
        self.in_flight_grow = self.in_flight_grow.saturating_sub(reserved);
        if let Some(actual) = committed
            && self.epoch == epoch
        {
            self.committed_grow = self.committed_grow.saturating_add(actual);
        }
    }

    fn try_place(&mut self, bytes: u64) -> bool {
        let Some(f) = self.figures else {
            self.placed_since = self.placed_since.saturating_add(bytes);
            return true;
        };
        let half_or_80 = if f.budget <= LOW_VRAM_BUDGET_CUTOFF { f.budget / 2 } else { f.budget / 10 * 8 };
        let cap = f.target().saturating_sub(self.headroom).min(half_or_80);
        if self.projected_used().saturating_add(bytes) <= cap {
            self.placed_since = self.placed_since.saturating_add(bytes);
            true
        } else {
            false
        }
    }

    fn unplace(&mut self, bytes: u64) {
        self.placed_since = self.placed_since.saturating_sub(bytes);
    }
}

static LEDGER: Mutex<BudgetLedger> = Mutex::new(BudgetLedger {
    epoch: 0,
    figures: None,
    headroom: 0,
    committed_grow: 0,
    placed_since: 0,
    in_flight_grow: 0,
});

/// Shared reservation for an optional or required heap/dedicated allocation.
/// Dropping without calling [`GrowReservation::commit`] rolls back the reservation.
pub(crate) struct GrowReservation {
    epoch: u64,
    reserved: u64,
    active: bool,
}

impl GrowReservation {
    pub(crate) fn commit(mut self, actual_bytes: u64) {
        self.active = false;
        let mut ledger = LEDGER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        ledger.finish_grow(self.epoch, self.reserved, Some(actual_bytes));
        if ledger.figures.is_some() {
            publish_room(&ROOM_LOOK, ledger.remaining_room());
        }
    }
}

impl Drop for GrowReservation {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut ledger = LEDGER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        ledger.finish_grow(self.epoch, self.reserved, None);
        if ledger.figures.is_some() {
            publish_room(&ROOM_LOOK, ledger.remaining_room());
        }
    }
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
fn look() -> (Option<Figures>, u64) {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0);
    };
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    l.figures = host.video_memory().map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    let (prev_remaining, remaining) = {
        let mut ledger = LEDGER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = ledger.remaining_room();
        ledger.refresh(l.figures);
        (prev, ledger.remaining_room())
    };
    if matches!((prev_remaining, remaining), (Some(p), Some(n)) if n > p)
        || (prev_remaining.is_none() && remaining.is_some())
    {
        note_recovery();
    }
    publish_room(&ROOM_LOOK, remaining);
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    (l.figures, l.heaps)
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and 3
/// drops every band down to the coarsest (band 0) for 4 GB cards.
const MOST_TEXTURE_DROP: u32 = 3;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
/// Reserves `bytes` of expected GPU allocation growth against the shared live
/// DXGI budget and configured headroom policy. When `required` is true, allows
/// allocation even when over target while recording it in the shared ledger so
/// optional callers see reduced headroom.
pub(crate) fn reserve_grow(bytes: u64, required: bool) -> Option<GrowReservation> {
    let _ = look();
    let mut ledger = LEDGER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let epoch = ledger.try_reserve_grow(bytes, required)?;
    if ledger.figures.is_some() {
        publish_room(&ROOM_LOOK, ledger.remaining_room());
    }
    Some(GrowReservation { epoch, reserved: bytes, active: true })
}

/// In-flight GPU allocations reserved by workers and not yet reflected in `Figures`.
pub(crate) fn in_flight_bytes() -> u64 {
    let ledger = LEDGER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    ledger.in_flight_grow.saturating_add(ledger.committed_grow).saturating_add(ledger.placed_since)
}

/// Whether `bytes` may be placed in the card's memory (`shadow` copy buffer / mapped window).
pub(crate) fn may_place(bytes: u64) -> bool {
    let _ = look();
    let mut ledger = LEDGER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let ok = ledger.try_place(bytes);
    if ok {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
        if ledger.figures.is_some() {
            publish_room(&ROOM_LOOK, ledger.remaining_room());
        }
    }
    ok
}

/// Rolls back a prior [`may_place`] reservation when creating the card buffer fails.
pub(crate) fn unplace(bytes: u64) {
    let mut ledger = LEDGER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    ledger.unplace(bytes);
    let _ = PLACED_SINCE.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(bytes)));
    if ledger.figures.is_some() {
        publish_room(&ROOM_LOOK, ledger.remaining_room());
    }
    if bytes > 0 {
        note_recovery();
    }
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.


/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
pub(crate) const GROW_REFUSED: usize = 9;
const COUNTS: usize = 10;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {} MB in heaps of one texture",
            mb(crate::texheap::BLOCK),
            mb(all.saturating_sub(pooled))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own, {} optional grows refused; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[GROW_REFUSED],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Barrier};

    const MIB: u64 = 1 << 20;

    #[test]
    fn a_look_is_read_with_its_own_room() {
        let word = AtomicU64::new(NO_FIGURES as u64);
        assert_eq!(read_room(&word), (0, None));
        publish_room(&word, Some(300 * MIB));
        assert_eq!(read_room(&word), (1, Some(300 * MIB)));
        publish_room(&word, Some(MIB + 1));
        assert_eq!(read_room(&word), (2, Some(MIB)));
        publish_room(&word, None);
        assert_eq!(read_room(&word), (3, None));
        publish_room(&word, Some(u64::MAX));
        assert_eq!(read_room(&word), (4, Some(u64::from(NO_FIGURES - 1) * ROOM_UNIT)));
        word.store((0xFFFF_FFFF << 32) | u64::from(NO_FIGURES), Relaxed);
        publish_room(&word, Some(ROOM_UNIT));
        assert_eq!(read_room(&word), (0, Some(ROOM_UNIT)));
    }

    fn room_of(count: u64) -> u64 {
        (count % 4093 + 1) * ROOM_UNIT
    }

    #[test]
    fn a_reader_never_pairs_one_looks_count_with_anothers_room() {
        static WORD: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
        static DONE: AtomicBool = AtomicBool::new(false);
        let readers: Vec<_> = (0..3)
            .map(|_| {
                std::thread::spawn(|| {
                    let (mut reads, mut last) = (0u64, 0u64);
                    while !DONE.load(Relaxed) {
                        let (count, room) = read_room(&WORD);
                        if count == 0 {
                            assert_eq!(room, None);
                        } else {
                            assert_eq!(room, Some(room_of(count)));
                        }
                        assert!(count >= last);
                        last = count;
                        reads += 1;
                    }
                    reads
                })
            })
            .collect();
        for count in 1..=200_000 {
            publish_room(&WORD, Some(room_of(count)));
        }
        DONE.store(true, Relaxed);
        let reads: u64 = readers.into_iter().map(|r| r.join().unwrap()).sum();
        assert!(reads > 0);
        assert_eq!(read_room(&WORD), (200_000, Some(room_of(200_000))));
    }

    #[test]
    fn headroom_policy_protects_4gb_gpus_and_honours_override() {
        assert_eq!(headroom_for_with(3344 * MIB, 3344 * MIB, None), 128 * MIB);
        // When `--card-budget 2900` already keeps >= 128 MiB below system (3344 MiB), no extra deduction.
        assert_eq!(headroom_for_with(2900 * MIB, 3344 * MIB, None), 0);
        assert_eq!(headroom_for_with(8192 * MIB, 8192 * MIB, None), 0);
        assert_eq!(headroom_for_with(2900 * MIB, 3344 * MIB, Some(64 * MIB)), 64 * MIB);
        assert_eq!(headroom_for_with(8192 * MIB, 8192 * MIB, Some(256 * MIB)), 256 * MIB);
        assert_eq!(parse_headroom_mb(Some(" 192 ")), Some(192 * MIB));
        assert_eq!(parse_headroom_mb(Some("bad")), None);
    }

    #[test]
    fn budget_boundary_dedicated_guard_and_failure_rollback() {
        let mut ledger = BudgetLedger::default();
        // GTX 1650-like figures: budget 3344 MiB -> target 3088 MiB -> effective 2960 MiB.
        ledger.figures = Some(Figures { budget: 3344 * MIB, system: 3344 * MIB, used: 2800 * MIB });
        ledger.headroom = 128 * MIB;
        assert_eq!(ledger.effective_target(), Some(2960 * MIB));
        assert_eq!(ledger.remaining_room(), Some(160 * MIB));

        // Optional dedicated > 64 MiB allocation larger than avail/2 (80 MiB) is rejected under pressure.
        assert!(ledger.try_reserve_grow(96 * MIB, false).is_none());
        assert_eq!(ledger.in_flight_grow, 0);

        // Two pooled 64 MiB grows reserve atomically (128 MiB); a third (would hit 192 > 160) is refused.
        let e1 = ledger.try_reserve_grow(64 * MIB, false).unwrap();
        let e2 = ledger.try_reserve_grow(64 * MIB, false).unwrap();
        assert!(ledger.try_reserve_grow(64 * MIB, false).is_none());
        assert_eq!(ledger.remaining_room(), Some(32 * MIB));

        // Failure on e2 rolls back its 64 MiB cleanly; commit on e1 transitions to committed_grow.
        ledger.finish_grow(e2, 64 * MIB, None);
        assert_eq!(ledger.in_flight_grow, 64 * MIB);
        assert_eq!(ledger.remaining_room(), Some(96 * MIB));
        ledger.finish_grow(e1, 64 * MIB, Some(64 * MIB));
        assert_eq!(ledger.in_flight_grow, 0);
        assert_eq!(ledger.committed_grow, 64 * MIB);
        assert_eq!(ledger.remaining_room(), Some(96 * MIB));

        // Exact boundary fit (96 MiB in 96 MiB room).
        let e3 = ledger.try_reserve_grow(64 * MIB, false).unwrap();
        assert_eq!(ledger.remaining_room(), Some(32 * MIB));
        ledger.finish_grow(e3, 64 * MIB, Some(64 * MIB));

        // Required allocation still succeeds when out of target, and updates committed usage for others.
        let e_req = ledger.try_reserve_grow(64 * MIB, true).unwrap();
        ledger.finish_grow(e_req, 64 * MIB, Some(64 * MIB));
        assert_eq!(ledger.remaining_room(), Some(0));
    }

    #[test]
    fn concurrent_workers_share_reservations_without_overshoot() {
        let ledger = Arc::new(Mutex::new(BudgetLedger {
            epoch: 1,
            figures: Some(Figures { budget: 3344 * MIB, system: 3344 * MIB, used: 2832 * MIB }),
            headroom: 128 * MIB, // effective target = 2960 -> 128 MiB free (exactly 2 x 64 MiB)
            committed_grow: 0,
            placed_since: 0,
            in_flight_grow: 0,
        }));
        let barrier = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let l = ledger.clone();
                let b = barrier.clone();
                std::thread::spawn(move || {
                    b.wait();
                    let epoch = l.lock().unwrap().try_reserve_grow(64 * MIB, false);
                    if let Some(ep) = epoch {
                        // Simulate worker allocation work: even workers succeed, odd workers fail & roll back.
                        let ok = i % 2 == 0;
                        l.lock().unwrap().finish_grow(ep, 64 * MIB, ok.then_some(64 * MIB));
                        ok
                    } else {
                        false
                    }
                })
            })
            .collect();
        let succeeded: usize = handles.into_iter().map(|h| h.join().unwrap()).filter(|&ok| ok).count();
        assert!(succeeded <= 2);
        let final_state = ledger.lock().unwrap();
        assert_eq!(final_state.in_flight_grow, 0);
        assert!(final_state.committed_grow <= 128 * MIB);
    }
}
