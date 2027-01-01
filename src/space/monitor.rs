//! The **global exclusive monitor**: the shared half of a load-reserved /
//! store-conditional pair.
//!
//! # Why a space owns one
//!
//! A reservation is not a property of a core. It is a claim on a piece of
//! memory, and the whole point of the claim is that *somebody else* can
//! invalidate it. A monitor that lives inside one core can only ever be broken
//! by that core, so on a multiprocessor every `sc.d`/`stxr` succeeds and every
//! contended update is lost — which is exactly the defect this module exists
//! to close. The object all the cores of one coherent domain share is the
//! [`AddressSpace`], so that is where it lives.
//!
//! Both architectures describe the same two-part structure and this models
//! both parts:
//!
//! * **AArch64** (DDI 0487, B2.9 "Synchronization and semaphores") names a
//!   *local monitor* and a *global monitor* as separate state and requires a
//!   store-exclusive to pass both. The core's own `State::exclusive` is the
//!   local monitor; a slot here is its entry in the global one. Among the
//!   events that clear the global monitor is a store by another observer to
//!   the marked block: B2.9.2 states it as a guarantee — "Any successful write
//!   to the marked block by any other observer in the shareability domain of
//!   the memory location is guaranteed to clear the marking." The architecture
//!   also permits a monitor to be cleared **spuriously** (B2.9.5: "The
//!   Exclusives monitor can be cleared at any time without an
//!   application-related cause, provided that such clearing is not
//!   systematically repeated so as to prevent the forward progress in finite
//!   time of at least one of the threads") — a licence this module uses three
//!   times, and says so each time.
//! * **RISC-V** (Unprivileged ISA, `zalrsc`, "Load-Reserved/Store-Conditional
//!   Instructions") has a single *reservation set* rather than two monitors,
//!   but the same requirement, and it is a **must**: "The `sc` must fail if a
//!   store to the reservation set from another hart can be observed to occur
//!   between the `lr` and `sc`." Failing for no reason is permitted instead of
//!   required — "these definitions permit an implementation to fail an `sc`
//!   instruction occasionally for any reason, provided the aforementioned
//!   guarantee is not violated" — and that guarantee is the **eventuality**
//!   one: a constrained LR/SC loop must eventually see one of its four listed
//!   events, which is what stops this being implementable by clearing
//!   everything on every store.
//!
//! The asymmetry between those two — clearing on a *completed* store is
//! required, clearing for any other reason is merely permitted — is the whole
//! argument for the shape [`ExclusiveMonitor::note_store`] is called in, and
//! "The transfer is the window" below spends it.
//!
//! # The granule is architectural, and it differs
//!
//! A reservation covers a naturally aligned block, not one byte. Too small and
//! a store to the other half of the word the guest is protecting slips past;
//! too large and unrelated traffic breaks reservations forever, which is how
//! the eventuality guarantee is lost. RISC-V's set must contain at least the
//! naturally aligned word the `LR` read (8 bytes here); AArch64's granule is
//! `IMPLEMENTATION DEFINED` between 8 and 2048 bytes and this model uses 16,
//! because the 64-bit exclusive *pair* is a single 16-byte access that has to
//! fit inside one granule.
//!
//! So the granule is per participant, not per space, and it is carried in the
//! slot: a reservation is stored as its granule base with the shift packed
//! into the low bits, which are zero by definition because the base is aligned
//! to `1 << shift`. Three bits are always free (the smallest granule is 8
//! bytes) and they hold `shift - 3`, so shifts 3..=10 — granules of 8 bytes to
//! 1 KiB — round-trip through one `u64` and one atomic load.
//!
//! # What it costs on the store path
//!
//! With one registered CPU or none and no outstanding reservation, the
//! monitor checks one word before and after each store. When a reservation
//! is live, a short guard in that word orders notification against the
//! final reservation check and the RAM commit. Only live slots are visited.
//!
//! Register CPUs before starting the workers. As soon as two CPUs have
//! slots here, each individual RAM value store holds the guard for its
//! physical page through the write, even with no reservation outstanding.
//! Reservation and commit take that same guard. A store that begins before
//! the load-exclusive cannot overwrite one element during a paired commit.
//! The space keeps this mode after a CPU detaches.
//!
//! Sixteen cache-line-aligned locks cover the physical pages by stripe.
//! Different stripes can store concurrently. A collision serializes the
//! writes but never widens the granule. An unaligned store spanning two
//! pages acquires both locks in ascending index order. The slot table
//! guard always comes last, and is only needed when a claim may be live
//! or is being made. Topology lookup, translation, device access and external
//! callbacks happen outside it. Bursts and device writes still use
//! [`ExclusiveMonitor::note_store`] on both sides of the transfer.
//!
//! # What x86 needs, and why it is not this
//!
//! x86 has no reservation. `LOCK CMPXCHG` and the implicitly locked `XCHG` are
//! *pessimistic and unconditional*: the read-modify-write has to be indivisible
//! to every other observer, and there is no status flag with which to report a
//! failure, because there is no retry loop in the guest to catch one. This
//! object cannot serve that, and the reason is the same licence that makes it
//! cheap — a monitor that may be cleared spuriously would turn `LOCK XADD` into
//! a wrong answer rather than into a retry.
//!
//! The primitive that fits is a **bus lock**, and it is
//! [`BusLock`](super::BusLock), next door: exclusion held across the read *and*
//! the write of one locked instruction, taken by the core before it issues
//! either. It is on the [`AddressSpace`] too, because a space is the coherence
//! domain and that is the only thing the two mechanisms have to agree about —
//! but it is a different object, and its cost lands only on locked accesses
//! rather than on every store. It is ranked
//! [`LockRank::BUS_LOCK`](crate::sync::LockRank::BUS_LOCK), between
//! `BUS` and `DEVICE`: above `BUS` because the core takes it while holding its
//! own execution lock, and below `DEVICE` because a `LOCK`ed access to an MMIO
//! region reaches a device handler while it is held.
//!
//! The two compose without knowing about each other, which is the argument for
//! one owner rather than two subsystems: a locked write still goes out through
//! `SpaceView::write_span`, so it breaks reservations on its way past, and an
//! x86 core sharing a space with a core that has reservations gets that for
//! free without ever registering a slot here. No board in the tree is that
//! board yet — `machines/tests/heterogeneous.machine` is a RISC-V hart and a
//! 6502, and an earlier draft of this paragraph named it wrongly — so the
//! claim is pinned by `BusLock`'s own
//! `a_locked_write_still_breaks_a_sibling_reservation` instead.
//!
//! # The transfer is the window
//!
//! A store is not one event here. It tells this object, and it moves bytes,
//! and those are two acts with a gap between them — the gap is a few host
//! instructions for a four-byte guest store and a whole burst for a DMA
//! engine. Which side of the transfer the monitor is told on decides which
//! architectural rule the gap can break, and the two rules are not
//! interchangeable.
//!
//! **Before the transfer only**, which is what this was until it was measured:
//!
//! ```text
//! core 0: plain STR [no lock]      core 1: ldxr / stxr
//!   note_store: walks the live
//!     slots — core 1 has none yet
//!                                    ldxr: reserve, the slot goes live
//!                                    ldxr: read [x0] -> 5, not written yet
//!   write [x0] <- 6
//!                                    stxr: nothing broke the reservation, so
//!                                    it commits a value derived from 5 and
//!                                    core 0's store is gone
//! ```
//!
//! Core 1's `SC` succeeds after a store by another observer completed to its
//! granule. RISC-V: "The `sc` **must** fail if a store to the reservation set
//! from another hart can be observed to occur between the `lr` and `sc`."
//! AArch64: a successful write to the marked block by another observer "is
//! **guaranteed** to clear the marking". Neither is a permission; this is the
//! required direction, and it was open.
//!
//! What the early call bought instead was the *other* direction — a store that
//! faults has still broken the reservation. That one is only ever permitted:
//! RISC-V lets an `sc` fail "occasionally for any reason", and DDI 0487 B2.9.5
//! lets the monitor be cleared "at any time without an application-related
//! cause". So the old order paid for a licence with a requirement, and no
//! reading of either manual makes that trade a good one.
//!
//! **After the transfer only** closes the interleaving above and re-opens the
//! fault case, which is the trade the previous round of this file wrote down
//! and declined. It did not have to be a trade. The monitor is told **on both
//! sides**, and the fault case survives because the first call is still there
//! and still unconditional — including on the error path out of a split
//! transfer, where bytes may already have landed.
//!
//! The second call clears reservations taken *during* the transfer, which is a
//! spurious clear for one taken after the granule's own bytes went past and
//! the required clear for one taken before them. Telling the two apart would
//! cost a comparison per live slot to buy a reservation the guest's retry loop
//! takes again, so it does not.
//!
//! ## What is left
//!
//! A store's bytes and the clear that follows them are separate events.
//! A burst or device transfer that started *before* a reservation can
//! still be in flight during a store-conditional. The same applies to an
//! unregistered writer racing a lone CPU before the space has ever had a
//! second registration. The monitor cannot hold a guard over device
//! calls, which can issue further bus accesses.
//!
//! `core::space::tests` pins both halves deterministically rather than racing
//! for them, because a device at the head of a burst's span can be made to
//! claim the granule the rest of the same burst overwrites, which fixes every
//! ordering by construction. The closed part is
//! `a_reservation_taken_inside_a_store_does_not_survive_it` and its faulting
//! and value-store variants; the part that is not is
//! `a_store_conditional_inside_a_burst_can_still_see_a_written_granule`.
//!
//! # The reservation and the value
//!
//! A completed plain store through the space breaks a live reservation
//! even if it stored the same value or restored the original bytes.
//! A store-conditional that checks the slot afterwards fails. That is
//! why the CPU still needs this monitor when the RAM store supports a
//! host compare-exchange.
//!
//! [`SpaceView::store_exclusive_ram`](super::SpaceView::store_exclusive_ram)
//! and [`SpaceView::store_exclusive_pair_ram`](super::SpaceView::store_exclusive_pair_ram)
//! recheck the claim under the notification guard. A same-value store or
//! A → B → A sequence through this space's ordinary store path must either
//! invalidate the claim or wait for the commit. The CPU still supplies
//! the expected values to catch a changed word when the monitor has missed
//! a store. Writes through host pointers, another space or an alias at a
//! different physical address can bypass the relevant notifications.
//!
//! Without `ram-wide`, a multi-byte load-reserved racing a plain store
//! can itself tear. The loaded value is visible in the guest register
//! immediately. Invalidating the reservation can prevent the subsequent
//! store-conditional from committing, but cannot repair the load.
//!
//! # It is derived state and it is not serialized
//!
//! The architectural reservation stays where it always was: the core's own
//! chunk, in the field it always used, in the layout it always had. What is
//! *here* is the shared broadcast of it, and a snapshot restore brings it back
//! empty — a restored core whose reservation was outstanding at save time sees
//! its next store-conditional fail.
//!
//! That is deliberate and it is legal. AArch64 permits a spurious monitor
//! clear outright; RISC-V permits an `SC` to fail for implementation-specific
//! reasons, and its eventuality guarantee is not threatened by a one-off
//! event, because the guest's retry loop simply takes the reservation again.
//! The alternative — republishing a reservation whose *physical* address the
//! snapshot does not record — would mean re-walking a page table from inside
//! `load`, where a fault has nowhere to go, and would fail in the unsafe
//! direction if the mapping had changed since.

use ::core::fmt;
use ::core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use alloc::boxed::Box;
use alloc::sync::Arc;

use super::{AddressSpace, MemResult, RamStore};
use crate::value::{Endian, Width};

/// How many participants one space's monitor can watch at once.
///
/// One slot per core attached to the space, claimed when the core is given the
/// space and released when it is given another one or dropped. 256 is far more
/// than any board here has, and the ceiling that matters is
/// [`usermode`](https://docs.rs/rsemu-usermode/latest/rsemu_usermode/), where a guest thread *is* a core: a process
/// with more than 256 live threads gets slots for the first 256 and the rest
/// keep the core-local monitor they would have had anyway.
pub const MONITOR_SLOTS: usize = 256;

/// [`MONITOR_SLOTS`] bits, as `u64` words.
const WORDS: usize = MONITOR_SLOTS / 64;

/// The narrowest granule the slot packing admits: 8 bytes, which is RISC-V's.
pub const MIN_GRANULE_SHIFT: u32 = 3;

/// The widest: 1 KiB. AArch64 allows up to 2048 bytes, but the packing needs
/// three free low bits of the base and a shift of 11 would need four.
pub const MAX_GRANULE_SHIFT: u32 = 10;

/// One participant's registration in one space's [`ExclusiveMonitor`].
///
/// Carries the granule as well as the slot because the granule is fixed for
/// the life of the registration — it is a property of the core's architecture
/// — and packing it into the slot value is what lets a store consult a
/// reservation of any width with a single atomic load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorId {
    slot: u16,
    shift: u8,
}

impl MonitorId {
    /// Which slot this is, for tests and diagnostics.
    #[must_use]
    pub fn index(self) -> usize {
        self.slot as usize
    }

    /// The reservation granule, in bytes.
    #[must_use]
    pub fn granule(self) -> u64 {
        1u64 << self.shift
    }
}

/// The shared reservation table of one address space.
///
/// The `monitor` module documentation has the structure, what it costs, and
/// why it is not serialized.
pub struct ExclusiveMonitor {
    /// How many bits are set across `live`.
    ///
    /// The two high bits hold the commit guard and the shared flag. A
    /// single CPU with no outstanding reservation sees zero and touches
    /// nothing else.
    ///
    /// **First field, and the reason the tables are boxed.**
    /// An [`AddressSpace`] holds the monitor inline, so this word sits in the
    /// space's own allocation next to the fields the access path has already
    /// touched; behind a `Box` it was a second dependent load on every store in
    /// the machine, and measured as one.
    outstanding: AtomicU64,
    /// Which of those slots currently hold a reservation.
    live: [AtomicU64; WORDS],
    /// Which slots [`ExclusiveMonitor::register`] has handed out.
    claimed: [AtomicU64; WORDS],
    /// One allocation for the slot table and shared RAM guards.
    tables: Box<Tables>,
}

struct Tables {
    /// The reserved granule per slot, packed as `base | (shift - 3)`.
    /// Meaningful only while that slot's `live` bit is set.
    slots: [AtomicU64; MONITOR_SLOTS],
    stripes: [Stripe; STRIPES],
}

// A reservation fits in one naturally aligned 4 KiB page. Aliasing
// pages may serialize but cannot invalidate an unrelated reservation.
const PAGE_SHIFT: u32 = 12;
const STRIPES: usize = 16;
const _: () = assert!(MAX_GRANULE_SHIFT <= PAGE_SHIFT && STRIPES.is_power_of_two());

// Different pages should contend neither on the lock nor on its cache line.
#[repr(align(64))]
struct Stripe(AtomicBool);

struct StripeGuard<'a>(&'a AtomicBool);

impl Drop for StripeGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Stripe {
    fn acquire(&self) -> StripeGuard<'_> {
        loop {
            if self
                .0
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return StripeGuard(&self.0);
            }
            while self.0.load(Ordering::Relaxed) {
                ::core::hint::spin_loop();
            }
        }
    }
}

pub(super) struct StoreGuard<'a> {
    _first: StripeGuard<'a>,
    _second: Option<StripeGuard<'a>>,
}

/// Serialize notification with the final reservation check and the actual
/// RAM write. Keep the flag in the count's unused top bit so an unreserved
/// store still needs just one load. There are at most MONITOR_SLOTS claims.
const COMMIT: u64 = 1 << 62;
// Set before a second registered CPU starts. Keep the flag when CPUs
// detach, so a writer can never observe a transition back to unchecked
// stores. The low bits continue to count only live reservations.
const SHARED: u64 = 1 << 63;

struct CommitGuard<'a>(&'a AtomicU64);

impl Drop for CommitGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_and(!COMMIT, Ordering::Release);
    }
}

impl fmt::Debug for ExclusiveMonitor {
    /// The slot array is 256 entries and printing it would bury every `{:?}`
    /// of an [`AddressSpace`]; what a reader wants is how many reservations
    /// are outstanding.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExclusiveMonitor")
            .field("outstanding", &self.outstanding())
            .finish_non_exhaustive()
    }
}

impl Default for ExclusiveMonitor {
    fn default() -> Self {
        ExclusiveMonitor::new()
    }
}

impl ExclusiveMonitor {
    /// An empty monitor, every slot free.
    #[must_use]
    pub fn new() -> ExclusiveMonitor {
        #[expect(
            clippy::declare_interior_mutable_const,
            reason = "the initializer for an array of atomics; there is no other spelling"
        )]
        const ZERO: AtomicU64 = AtomicU64::new(0);
        ExclusiveMonitor {
            outstanding: AtomicU64::new(0),
            live: [ZERO; WORDS],
            claimed: [ZERO; WORDS],
            tables: Box::new(Tables {
                slots: [ZERO; MONITOR_SLOTS],
                stripes: [const { Stripe(AtomicBool::new(false)) }; STRIPES],
            }),
        }
    }

    /// Claim a slot for a core whose reservation granule is `1 << shift`
    /// bytes.
    ///
    /// `None` when every slot is taken, which is a core-count ceiling rather
    /// than an error: the caller keeps the core-local monitor it would have
    /// had anyway.
    ///
    /// # Panics
    ///
    /// If `shift` is outside [`MIN_GRANULE_SHIFT`]..=[`MAX_GRANULE_SHIFT`].
    /// That is a coding error in a CPU core, never a guest condition.
    #[must_use]
    pub fn register(&self, shift: u32) -> Option<MonitorId> {
        assert!(
            (MIN_GRANULE_SHIFT..=MAX_GRANULE_SHIFT).contains(&shift),
            "a reservation granule of 2^{shift} bytes does not fit a monitor slot"
        );
        for (w, word) in self.claimed.iter().enumerate() {
            let mut seen = word.load(Ordering::Relaxed);
            while seen != u64::MAX {
                let bit = (!seen).trailing_zeros();
                match word.compare_exchange_weak(
                    seen,
                    seen | (1u64 << bit),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let id = MonitorId {
                            slot: (w * 64 + bit as usize) as u16,
                            shift: shift as u8,
                        };
                        // A recycled slot must not start out live. `release`
                        // already clears it; doing it again here costs nothing
                        // and makes the invariant local to this function.
                        self.clear(id);
                        if w != 0 || seen != 0 {
                            self.outstanding.fetch_or(SHARED, Ordering::Release);
                        }
                        return Some(id);
                    }
                    Err(now) => seen = now,
                }
            }
        }
        None
    }

    /// Whether any slot is handed out — whether a store here could matter to
    /// anyone's reservation, now or later.
    ///
    /// A registration made directly through
    /// [`register`](ExclusiveMonitor::register) rather than
    /// [`MonitorSlot::new`] tells no filter forwarding into this space, so a
    /// cache that stores through one may already have decided it did not
    /// need to tell this monitor. Register through `MonitorSlot::new`.
    #[must_use]
    pub fn has_registrations(&self) -> bool {
        self.claimed
            .iter()
            .any(|word| word.load(Ordering::Acquire) != 0)
    }

    /// Whether this monitor has entered shared operation.
    ///
    /// A second simultaneous registration switches the monitor to guarded
    /// RAM writes. It stays in that mode even after all slots are released.
    /// A native engine must check this when offering direct memory accesses
    /// for a new run, since a cached mapping can outlive that transition.
    /// A false result says nothing about writers outside this monitor.
    #[inline]
    #[must_use]
    pub fn is_shared(&self) -> bool {
        self.outstanding.load(Ordering::Acquire) & SHARED != 0
    }

    /// Give a slot back. The reservation it held, if any, is dropped.
    pub fn release(&self, id: MonitorId) {
        self.clear(id);
        let (w, bit) = split(id.slot);
        self.claimed[w].fetch_and(!bit, Ordering::AcqRel);
    }

    /// Only held around the bounded slot walk and at most two RAM words.
    /// No MMIO, caller callbacks or lock acquisition under this guard.
    fn commit_guard(&self) -> CommitGuard<'_> {
        loop {
            let count = self.outstanding.load(Ordering::Relaxed);
            if count & COMMIT == 0
                && self
                    .outstanding
                    .compare_exchange_weak(
                        count,
                        count | COMMIT,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    )
                    .is_ok()
            {
                return CommitGuard(&self.outstanding);
            }
            ::core::hint::spin_loop();
        }
    }

    /// Lock order is ascending stripe index, then the slot table.
    /// A scalar store can straddle two pages. Reservations and aligned
    /// exclusive commits always fit one. No device callbacks here.
    #[inline]
    fn ram_guard(&self, addr: u64, len: u64) -> StoreGuard<'_> {
        // Only scalar stores, claims, and exclusive pairs get this far.
        // Bursts can span arbitrary regions and use notifications instead.
        debug_assert!((1..=16).contains(&len));
        let index = |a: u64| ((a >> PAGE_SHIFT) as usize) & (STRIPES - 1);
        let first = index(addr);
        let last = index(addr.wrapping_add(len - 1));
        let stripes = &self.tables.stripes;
        StoreGuard {
            _first: stripes[first.min(last)].acquire(),
            _second: (first != last).then(|| stripes[first.max(last)].acquire()),
        }
    }

    /// Leave the single-CPU store free of guard state across the write.
    #[inline(always)]
    pub(super) fn write_ram(
        &self,
        addr: u64,
        store: &RamStore,
        offset: u64,
        width: Width,
        endian: Endian,
        value: u64,
    ) -> MemResult {
        if self.outstanding.load(Ordering::Acquire) != 0 {
            return self.write_ram_slow(addr, store, offset, width, endian, value);
        }
        let result = store.write_value(offset, width, value, endian);
        self.note_store(addr, width.bytes());
        result
    }

    #[inline(never)]
    fn write_ram_slow(
        &self,
        addr: u64,
        store: &RamStore,
        offset: u64,
        width: Width,
        endian: Endian,
        value: u64,
    ) -> MemResult {
        let guard = self.begin_ram_store(addr, width.bytes());
        let result = store.write_value(offset, width, value, endian);
        self.end_ram_store(guard, addr, width.bytes());
        result
    }

    /// Individual ordinary stores must agree with reservation and commit
    /// even when the transfer begins before the claim. Acquire the stripe
    /// first and re-read the count after acquisition. A claim may have
    /// appeared since we checked the shared flag.
    #[inline(always)]
    pub(super) fn begin_ram_store(&self, addr: u64, len: u64) -> Option<StoreGuard<'_>> {
        let guard = self.is_shared().then(|| self.ram_guard(addr, len));
        self.note_store(addr, len);
        guard
    }

    /// An unguarded write still needs its trailing notification.
    #[inline(always)]
    pub(super) fn end_ram_store(&self, guard: Option<StoreGuard<'_>>, addr: u64, len: u64) {
        if guard.is_none() {
            self.note_store(addr, len);
        }
    }

    /// The caller has resolved the entire transfer to plain RAM in this
    /// space. A notifying store either breaks the claim before this test
    /// or cannot start moving its bytes until the write has finished.
    pub(super) fn commit_ram(
        &self,
        slot: &MonitorSlot,
        addr: u64,
        len: u64,
        store: impl FnOnce() -> MemResult<bool>,
    ) -> MemResult<bool> {
        let _ram = self.is_shared().then(|| self.ram_guard(addr, len));
        let _guard = self.commit_guard();
        let id = slot.id;
        if !::core::ptr::eq(self, slot.space.monitor()) || !self.holds(id) {
            return Ok(false);
        }
        let mask = id.granule() - 1;
        let reserved = self.tables.slots[id.index()].load(Ordering::Relaxed) & !mask;
        if addr & !mask != reserved || len > id.granule() - (addr & mask) {
            return Ok(false);
        }
        let result = store();
        if matches!(result, Ok(true)) {
            self.break_covering(addr, len);
        } else {
            self.clear(id);
        }
        result
    }

    /// Record that `id`'s core has reserved the granule containing
    /// guest-physical `addr`.
    ///
    /// Replaces whatever that slot held: a core has one reservation.
    pub fn reserve(&self, id: MonitorId, addr: u64) {
        let _ram = self.is_shared().then(|| self.ram_guard(addr, 1));
        let _guard = self.commit_guard();
        let (w, bit) = split(id.slot);
        // Dropped *first*, so that a concurrent `note_store` cannot read the
        // new slot value under the old reservation's live bit and clear a
        // reservation that had not been taken when its store was issued.
        self.clear(id);
        let shift = u32::from(id.shift);
        let mask = (1u64 << shift) - 1;
        let code = u64::from(id.shift) - u64::from(MIN_GRANULE_SHIFT);
        self.tables.slots[id.slot as usize].store((addr & !mask) | code, Ordering::Relaxed);
        // Release: the slot value has to be visible to anyone who sees the
        // bit, or a store would consult a stale granule.
        // Count the claim before making it live. A concurrent clear
        // must never subtract from a count which does not yet include it.
        self.outstanding.fetch_add(1, Ordering::Release);
        if self.live[w].fetch_or(bit, Ordering::Release) & bit != 0 {
            self.outstanding.fetch_sub(1, Ordering::Release);
        }
    }

    /// Whether `id`'s reservation is still standing.
    ///
    /// The address is not an argument: the *local* monitor — the core's own
    /// field — is what says which address was reserved, and this says whether
    /// anything has broken it since. Both have to agree for a
    /// store-conditional to succeed, which is exactly AArch64's two-monitor
    /// rule and, for RISC-V, two halves of one reservation set.
    #[must_use]
    pub fn holds(&self, id: MonitorId) -> bool {
        let (w, bit) = split(id.slot);
        self.live[w].load(Ordering::Acquire) & bit != 0
    }

    /// Drop `id`'s reservation, if it has one.
    pub fn clear(&self, id: MonitorId) {
        let (w, bit) = split(id.slot);
        if self.live[w].fetch_and(!bit, Ordering::AcqRel) & bit != 0 {
            self.outstanding.fetch_sub(1, Ordering::Release);
        }
    }

    /// Break every reservation covering any of the `bytes` bytes at `addr`.
    ///
    /// Called for every store that reaches the space, from any master —
    /// AArch64's "a store by another observer to the same granule", RISC-V's
    /// write to the reservation set. A store by the reserving core *itself* is
    /// included, which is what both architectures require and is also why the
    /// caller does not have to say who it is.
    ///
    /// Called on each side of an unguarded transfer. The module
    /// documentation's "The transfer is the window" says which architectural
    /// rule each call keeps and why one of them cannot do both jobs. Clearing
    /// twice is idempotent, so a caller that can only manage one call is
    /// correct in the direction that matters least.
    ///
    /// Addresses are **guest-physical**. Two harts with different page tables
    /// contending for one lock is the ordinary case, and a virtual key would
    /// miss it.
    #[inline]
    pub fn note_store(&self, addr: u64, bytes: u64) {
        // The whole hot path, on every board, in the state a machine is in
        // almost all of the time.
        if self.outstanding.load(Ordering::Acquire) & !SHARED == 0 {
            return;
        }
        let _guard = self.commit_guard();
        self.break_covering(addr, bytes);
    }

    /// The rest of [`ExclusiveMonitor::note_store`], out of line so the common
    /// case stays a load and a branch.
    fn break_covering(&self, addr: u64, bytes: u64) {
        // A zero-length transfer touches nothing and breaks nothing. It cannot
        // arrive from `SpaceView::write_span`, which returns before it gets
        // here, but the method is public and "no bytes" has exactly one
        // sensible answer.
        let end = addr.saturating_add(bytes);
        for (w, word) in self.live.iter().enumerate() {
            let mut set = word.load(Ordering::Acquire);
            while set != 0 {
                let bit = set.trailing_zeros();
                set &= set - 1;
                let index = w * 64 + bit as usize;
                let packed = self.tables.slots[index].load(Ordering::Relaxed);
                let shift = (packed & 7) + u64::from(MIN_GRANULE_SHIFT);
                let base = packed & !((1u64 << shift) - 1);
                let granule_end = base.saturating_add(1u64 << shift);
                if addr < granule_end && base < end {
                    self.clear(MonitorId {
                        slot: index as u16,
                        shift: shift as u8,
                    });
                }
            }
        }
    }

    /// How many reservations are outstanding across the whole space.
    ///
    /// Excludes the shared flag and commit guard in the summary word.
    #[must_use]
    pub fn outstanding(&self) -> u64 {
        self.outstanding.load(Ordering::Relaxed) & !(COMMIT | SHARED)
    }
}

/// The word and bit a slot index lands on.
#[inline]
fn split(slot: u16) -> (usize, u64) {
    let slot = slot as usize;
    (slot / 64, 1u64 << (slot % 64))
}

/// One core's registration in one space's monitor, released when dropped.
///
/// Held beside the `Arc<AddressSpace>` it belongs to, because a core that is
/// given a different space — or dropped — has to give its slot back, and doing
/// that by hand is how a 256-slot table leaks itself empty.
#[derive(Debug)]
pub struct MonitorSlot {
    space: Arc<AddressSpace>,
    id: MonitorId,
}

impl MonitorSlot {
    /// Register in `space`'s monitor with a granule of `1 << shift` bytes.
    ///
    /// `None` when the space's slots are all taken; see [`MONITOR_SLOTS`].
    #[must_use]
    pub fn new(space: Arc<AddressSpace>, shift: u32) -> Option<MonitorSlot> {
        let id = space.monitor().register(shift)?;
        // A space that stores reach through a filter's passage
        // (`core::space`'s `passage`) only lets them by its monitor while
        // nobody is registered there: from now on somebody is.
        space.notify_watchers();
        Some(MonitorSlot { space, id })
    }

    /// Reserve the granule containing guest-physical `addr`.
    #[inline]
    pub fn reserve(&self, addr: u64) {
        self.space.monitor().reserve(self.id, addr);
    }

    /// Whether this core's reservation is still standing.
    #[inline]
    #[must_use]
    pub fn holds(&self) -> bool {
        self.space.monitor().holds(self.id)
    }

    /// Drop this core's reservation.
    #[inline]
    pub fn clear(&self) {
        self.space.monitor().clear(self.id);
    }

    /// Whether this is the only registration in its address space.
    ///
    /// Unlike [`ExclusiveMonitor::is_shared`], this can become true again
    /// after a sibling detaches. It counts registrations even if no core
    /// has a reservation. Calling this never changes the monitor's store
    /// guards or the reservations themselves.
    ///
    /// Check at a scheduling boundary where registrations are stable.
    /// The words are read separately. The caller must keep registration
    /// changes synchronized with runs that depend on this answer, just
    /// as when starting a second CPU for the first time. This says
    /// nothing about writers that do not register with the monitor.
    #[inline]
    #[must_use]
    pub fn is_sole_registration(&self) -> bool {
        let (index, bit) = split(self.id.slot);
        self.space
            .monitor()
            .claimed
            .iter()
            .enumerate()
            .all(|(i, word)| word.load(Ordering::Acquire) == if i == index { bit } else { 0 })
    }

    /// The registration itself.
    #[must_use]
    pub fn id(&self) -> MonitorId {
        self.id
    }
}

impl Drop for MonitorSlot {
    fn drop(&mut self) {
        self.space.monitor().release(self.id);
    }
}

#[cfg(test)]
mod tests;
