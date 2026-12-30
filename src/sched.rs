//! Event queue, execution budgets, threading modes (`ROADMAP.md` §4.2).
//!
//! The scheduler owns time. A device never sleeps, never reads a wall clock and
//! never spawns anything to tick itself: it registers an event, or it declares
//! itself lazily advanced and gets caught up before it is touched.
//!
//! # The four pieces
//!
//! * **The event queue** is a hierarchical timing wheel for the dense near term
//!   plus a binary heap for the far future. Events carry a monotonically
//!   increasing sequence number, so two events at the same instant always fire
//!   in the order they were posted — ties break deterministically or the whole
//!   determinism claim is void.
//! * **Execution budgets.** A CPU is never "stepped one instruction". It is
//!   handed a [`Budget`] — *run until virtual time T, or N ticks, whichever
//!   comes first* — and reports back what it [`Consumed`]. That is what lets
//!   JIT block execution and per-access cycle accounting coexist: the block runs
//!   to its natural end and the tick count is the truth afterwards.
//! * **Rounds end where the machine says, not where the caller does.** One
//!   round of the round-robin runs to its *natural target*: the next point of
//!   an absolute quantum grid, the next queued event, or the next event a
//!   lazily-advanced device has of its own — whichever is first, and all three are functions of
//!   virtual time and machine state alone. A caller's deadline that falls
//!   *inside* a round does not shorten it; the round simply does not start, and
//!   runs whole when the caller asks for more time. That is what makes
//!   [`Machine::run_for`](crate::machine::Machine::run_for) additive (§11.6),
//!   and it is worth the one thing it costs: a run can return with up to one
//!   round of virtual time elapsed and not yet executed. Nothing is lost —
//!   budgets come from each tree's absolute position, so the next round hands
//!   out the ticks — but a caller that needs execution to track a fine deadline
//!   wants a shorter [`SchedulerConfig::quantum`], or
//!   [`Scheduler::step_quantum_until`], which is the debugger's.
//! * **Sync-on-access.** The queue handles *scheduled* behaviour, but not
//!   *sampled* behaviour: a 6502 reads `$2002` at an arbitrary cycle and the PPU
//!   has to be at exactly that dot, sprite-0 and vblank race included. So a
//!   device may register as a [`LazyDevice`]: it holds its own tick and gets
//!   [`LazyDevice::advance_to`] before any access is dispatched to it. Without
//!   this a 10 000-tick budget makes every status read thousands of cycles
//!   stale, and the split-screen status bar in nearly every NES game is wrong.
//!   Catch-up is bounded by the device's own next scheduled event, so it never
//!   simulates past a point where its behaviour would change, and a debug access
//!   ([`AccessKind::Debug`]) advances nothing at all. The trigger is a
//!   [`LazyHandle`] — see below.
//! * **Snapshots.** The scheduler is architectural state, not a cache
//!   (`ROADMAP.md` §4.5): [`Scheduler::snapshot`] and [`Scheduler::restore`]
//!   carry the pending events, virtual time, the tie-break counter and the
//!   round-robin cursor across a save/load, so a restored timer is the same
//!   number of ticks from firing as the saved one was.
//! * **Threading modes and rate control**, selected per machine.
//!   [`ThreadingMode::Deterministic`] round-robins every runnable on one
//!   thread and is the mode whose state hash is a golden.
//!   [`ThreadingMode::Parallel`] gives each runnable a job on the
//!   `core::sync` task pool and joins them at the round's boundary — that join
//!   is §4.2's rendezvous barrier — and gives up reproducibility for it,
//!   which is why [`Machine::state_hash`](crate::machine::Machine::state_hash)
//!   refuses in it. [`ThreadingMode::Accel`] is that same round with its
//!   *clock* replaced: virtual time is read off the injected [`HostClock`]
//!   rather than derived from what the runnables reported, because an engine
//!   whose guest runs on host silicon has no tick count to report. That is
//!   §4.2's "the scheduler becomes a deadline service", and it is what lets a
//!   stock kernel's delay loops mean something under acceleration.
//! * **Safe points.** [`SafePoint`] is §4.7's stop-the-world protocol: a
//!   generation counter and a per-runnable [`ExitFlag`], checked at block
//!   boundaries, never a host signal. [`Scheduler::stop_the_world`] raises it
//!   and waits out the pool, which is what a snapshot or a retopology needs.
//!
//! # Catch-up and the lock ladder
//!
//! Sync-on-access has to fire from inside `MemOps::read`, which takes `&self`
//! and runs with the bus's own lock held, well below the loop that owns the
//! scheduler. That rules out reaching back for a scheduler-ranked lock:
//! [`LockRank::SCHED`](crate::sync::LockRank::SCHED) is *above*
//! [`LockRank::BUS`](crate::sync::LockRank::BUS), so an access that
//! acquired one would invert the ladder, and two CPUs doing it on two buses is a
//! deadlock rather than a style violation.
//!
//! That deadlock is no longer hypothetical: under
//! [`ThreadingMode::Parallel`] two CPUs really are inside their own
//! [`LockRank::BUS`](crate::sync::LockRank::BUS)-ranked session locks at
//! the same instant, which is the first time the ladder has had to hold against
//! anything but one thread's own nesting.
//!
//! So catch-up never takes a scheduler lock. Each lazily-advanced device sits in
//! its own slot behind a leaf-ranked lock that is held across a move and nothing
//! else — the device is taken *out* of the slot, the guard is dropped, and only
//! then is [`LazyDevice::advance_to`] called, so the device is free to touch its
//! own bus and its own state while nothing is held. A [`LazyHandle`] is a shared
//! reference to one such slot, handed to the access path when the machine is
//! built. The one thing the slot needs from the clock forest — where the
//! device's domain has got to — is published into it every time the scheduler
//! advances virtual time.
//!
//! # What this module may not do
//!
//! Nothing here names `std::thread`, `std::sync`, or the host clock
//! (`ROADMAP.md` §15, invariant 4). Rate control genuinely needs wall time, so
//! it takes a [`HostClock`] **injected** at construction and implemented above
//! the `std` line. That keeps the `no_std` and wasm builds compiling and keeps
//! the clock mockable, which is what makes deterministic replay testable at all.
//! [`ThreadingMode::Accel`] uses the same injected clock for a second purpose
//! — as the *source* of elapsed time rather than as a throttle on it — and
//! that is the whole of its access to the host: one trait, one method, one
//! implementation, in `host/`.
//!
//! There is also no floating point, here or anywhere it reaches. Pacing
//! arithmetic is integer nanoseconds and fixed-point [`GlobalTime`].
//!
//! # Where virtual time sits relative to a tree
//!
//! [`Scheduler::now`] is the front of virtual time. An individual clock tree may
//! sit a little behind it — by strictly less than one tick of whichever domain
//! drives it — because of two rules that are both worth more than the
//! discrepancy:
//!
//! * A runnable is never let past a scheduled event. Stopping short is a
//!   rounding error; running past one is an interrupt handled too late.
//! * A tree only ever advances by whole ticks of a domain that drives it.
//!   Dragging a tree to an arbitrary instant mid-cycle would permanently shift
//!   that domain's phase against its own crystal, which is a far worse lie than
//!   a fractional cycle of lag.
//!
//! So an event posted for NES PPU dot 82181 fires at exactly the instant of that
//! dot, at which point the PPU's counter reads 82179 — the CPU cycle containing
//! that dot has not finished. A device delivering its own event advances itself
//! to the tick it asked for; it knows that tick, having scheduled it.
//!
//! The same goes for a lazily-advanced device's own event: a round that ends
//! on one leaves the device *on* it, a fraction of a driving tick ahead of its
//! domain's counter, rather than on the counter and short of it. Short of it,
//! the event is neither reached nor in the future, so nothing bounds the next
//! round by it and the device waits for somebody else's deadline —
//! [`Scheduler::sync_lazy_devices`] has the measured cost of that.
//!
//! A crystal that carries **two** runnables — two processors on one
//! oscillator, a processor and its DMA controllers — is the one place a domain
//! stands anywhere but on its tree's counter. Each runnable executes the round
//! from a position of its own, as the chips on one crystal all run at once, and
//! the counter stands at the slowest of them; the faster keeps its lead in its
//! own domain ([`Scheduler`]'s `advance_runnable` has the argument, and
//! [`ClockForest::lead`] the number).

use ::core::cmp::{Ordering, Reverse};
use ::core::fmt;
use alloc::boxed::Box;
use alloc::collections::{BTreeSet, BinaryHeap};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use crate::clock::{
    ClockControl, ClockError, ClockForest, DomainId, GlobalTime, OscillatorId, RateRequest,
    Rational, TickLines,
};
use crate::sync::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Handle, Mutex,
    Ordering as AtomicOrdering, Pool,
};

// ---------------------------------------------------------------------------
// errors
// ---------------------------------------------------------------------------

/// Everything the scheduler refuses to do.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SchedError {
    /// The clock forest rejected an operation.
    Clock(ClockError),
    /// The handle does not belong to this scheduler.
    UnknownRunnable(RunnableId),
    /// The handle does not belong to this scheduler.
    UnknownLazyDevice(LazyId),
    /// A runnable reported consuming more than it was given.
    ///
    /// Always a bug in the runnable, and always fatal: a CPU that overruns its
    /// budget has already executed past an event that should have interrupted
    /// it, and no later correction can put that back.
    BudgetExceeded {
        /// Who overran.
        runnable: RunnableId,
        /// What it was allowed.
        budget: u64,
        /// What it claimed.
        consumed: u64,
    },
    /// A lazily-advanced device went backwards.
    NonMonotonicDevice {
        /// Which device.
        device: LazyId,
        /// Where it was.
        from: u64,
        /// Where it claimed to be afterwards.
        to: u64,
    },
    /// A lazily-advanced device is already being advanced further up the stack.
    ///
    /// Catch-up takes the device out of its slot for the duration of
    /// [`LazyDevice::advance_to`], precisely so that no lock is held across
    /// that call (`ROADMAP.md` §4.7's re-entrancy contract). A second catch-up
    /// reaching the same device while the first is still running — a device
    /// that reads its own registers as it simulates — therefore finds the slot
    /// empty. Reporting it beats both alternatives: recursing would need two
    /// mutable borrows of one device, and waiting would be a deadlock.
    ///
    /// Under [`ThreadingMode::Deterministic`] one thread runs everything, so
    /// this can only mean re-entrancy, and it is reported immediately.
    /// [`ThreadingMode::Parallel`] also reaches the same emptiness when two
    /// CPUs touch one device inside one quantum, which is contention rather
    /// than a bug — so there it waits out a bounded spin first and this is what
    /// is left when the wait expires.
    LazyDeviceBusy(LazyId),
    /// Rate control, or [`ThreadingMode::Accel`], needs a host clock and none
    /// was injected.
    ///
    /// A policy failure for the first and a fatal one for the second:
    /// `Accel` has no other source of elapsed time, and the alternative to
    /// saying so would be a machine whose clocks run at a rate set by the
    /// quantum.
    NoHostClock,
    /// A snapshot could not be restored into this scheduler.
    InvalidSnapshot(&'static str),
}

impl fmt::Display for SchedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchedError::Clock(e) => write!(f, "clock: {e}"),
            SchedError::UnknownRunnable(id) => write!(f, "no runnable #{}", id.0),
            SchedError::UnknownLazyDevice(id) => write!(f, "no lazy device #{}", id.0),
            SchedError::BudgetExceeded {
                runnable,
                budget,
                consumed,
            } => write!(
                f,
                "runnable #{} consumed {consumed} ticks of a {budget}-tick budget",
                runnable.0
            ),
            SchedError::NonMonotonicDevice { device, from, to } => write!(
                f,
                "lazy device #{} went backwards, from tick {from} to {to}",
                device.0
            ),
            SchedError::LazyDeviceBusy(id) => write!(
                f,
                "lazy device #{} is already being advanced further up the stack",
                id.0
            ),
            SchedError::NoHostClock => f.write_str(
                "no host clock was injected: rate control and `accel` threading both need one",
            ),
            SchedError::InvalidSnapshot(why) => write!(f, "invalid scheduler snapshot: {why}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SchedError {}

impl From<ClockError> for SchedError {
    fn from(e: ClockError) -> Self {
        SchedError::Clock(e)
    }
}

impl From<SchedError> for crate::Error {
    /// Scheduler failures surface as configuration errors.
    ///
    /// As with [`ClockError`], `core::Error` has no dedicated variant yet; it is
    /// `#[non_exhaustive]` and one belongs there.
    fn from(e: SchedError) -> Self {
        use alloc::string::ToString;
        crate::Error::Config {
            at: String::from("scheduler"),
            message: e.to_string(),
        }
    }
}

/// Shorthand for a fallible scheduler operation.
pub type SchedResult<T> = ::core::result::Result<T, SchedError>;

// ---------------------------------------------------------------------------
// events
// ---------------------------------------------------------------------------

/// A handle to a queued event, usable to cancel it.
///
/// The value is the event's sequence number, which is also what breaks ties
/// between events at the same instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId(u64);

impl EventId {
    /// The raw sequence number.
    #[inline]
    pub const fn seq(self) -> u64 {
        self.0
    }

    /// Rebuilds a handle from a sequence number.
    ///
    /// For snapshot restore, and for nothing else: an event's identity *is* its
    /// tie-break, so a queue rebuilt from a snapshot has to carry the numbers it
    /// was saved with or two events at one instant swap places
    /// (`ROADMAP.md` §4.5). Minting a number here for a *fresh* event would
    /// collide with the queue's own counter; that is what
    /// [`EventQueue::schedule`] is for.
    #[inline]
    pub const fn from_seq(seq: u64) -> EventId {
        EventId(seq)
    }
}

/// Who an event is for.
///
/// An opaque handle the machine layer maps back to a device. The core stays
/// free of device types (`ROADMAP.md` §15, invariant 1), so this is deliberately
/// just a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct EventTarget(pub u32);

/// A queued event.
///
/// Ordering is `(time, seq)` and nothing else, which is what makes the fire
/// order a pure function of the posting order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    /// When it fires.
    pub time: GlobalTime,
    /// Its identity, and its tie-break.
    pub id: EventId,
    /// Who it is for.
    pub target: EventTarget,
    /// An opaque value handed back to the target — a timer index, a channel
    /// number, whatever the device put there.
    pub token: u64,
}

impl Ord for Event {
    fn cmp(&self, other: &Event) -> Ordering {
        self.time
            .cmp(&other.time)
            .then_with(|| self.id.0.cmp(&other.id.0))
    }
}

impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Event) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Levels in the timing wheel. Four levels of 256 slots span 2³² granules.
const WHEEL_LEVELS: usize = 4;
/// Bits of granule index consumed per wheel level.
const WHEEL_SLOT_BITS: u32 = 8;
/// Slots per level.
const WHEEL_SLOTS: usize = 1 << WHEEL_SLOT_BITS;

/// Nonempty buckets in one level. A bit stays set until the bucket is
/// drained, even if every entry in it has since been cancelled.
#[derive(Debug, Default, Clone, Copy)]
struct Occupied([u64; WHEEL_SLOTS / 64]);

impl Occupied {
    fn insert(&mut self, slot: usize) {
        self.0[slot / 64] |= 1 << (slot % 64);
    }

    fn remove(&mut self, slot: usize) {
        self.0[slot / 64] &= !(1 << (slot % 64));
    }

    /// Occupied slots among the next `steps` positions, in wheel order.
    /// Keep an unwrapped end so a partial last word cannot reach past it.
    /// Cascades can only move entries down, so a copy suffices for a sweep.
    #[inline]
    fn after(self, base: u128, steps: usize) -> impl Iterator<Item = usize> {
        let mut pos = base as usize % WHEEL_SLOTS + 1;
        let end = pos + steps;
        ::core::iter::from_fn(move || {
            while pos < end {
                let bit = pos % 64;
                let word = self.0[(pos % WHEEL_SLOTS) / 64] >> bit;
                if word != 0 {
                    pos += word.trailing_zeros() as usize;
                    let found = pos;
                    pos += 1;
                    return (found < end).then_some(found % WHEEL_SLOTS);
                }
                pos += 64 - bit;
            }
            None
        })
    }
}

/// The default granule, in [`GlobalTime`] bits: 2⁻³² s, about 233 ps.
///
/// Four levels of 256 slots then cover the next second of virtual time, which
/// is far more than any real machine queues densely, and everything beyond goes
/// to the far heap.
pub const DEFAULT_GRANULE_SHIFT: u32 = 32;

/// How many tombstones beyond twice the queue's length
/// [`EventQueue::cancel`] tolerates before sweeping them, so a short queue is
/// not swept on every call.
const TOMBSTONE_SLACK: usize = 64;

/// Where an event belongs right now.
enum Placement {
    /// At or before the current granule: it goes to the due heap, which filters
    /// on exact time.
    Due,
    /// Level and slot of the near wheel.
    Near(usize, usize),
    /// Beyond the wheel's span.
    Far,
}

/// The event queue: a hierarchical timing wheel plus a far-future heap.
///
/// # Why both
///
/// Emulated machines queue almost everything within the next few thousand
/// ticks — the next scanline, the next serial bit — where a wheel gives O(1)
/// insertion and expiry. But some events are genuinely distant (a watchdog, a
/// disk seek, an RTC alarm), and a wheel wide enough for those wastes memory on
/// slots nothing ever lands in. The heap takes those, and the wheel pulls them
/// back in as they come within range.
///
/// Advancing is bounded work regardless of how far time jumps: a level's index
/// can only move through 256 slots before it has swept the whole level, so a
/// jump of a second costs the same as a jump of a millisecond.
#[derive(Debug)]
pub struct EventQueue {
    now: GlobalTime,
    now_granule: u128,
    granule_shift: u32,
    /// `WHEEL_LEVELS × WHEEL_SLOTS` buckets, level-major.
    near: Vec<Vec<Event>>,
    /// Entries per level, so an empty level is skipped without scanning it.
    level_len: [usize; WHEEL_LEVELS],
    occupied: [Occupied; WHEEL_LEVELS],
    far: BinaryHeap<Reverse<Event>>,
    /// Events at or before `now_granule`, ordered; the exact-time filter is
    /// applied when popping.
    due: BinaryHeap<Reverse<Event>>,
    cancelled: BTreeSet<u64>,
    next_seq: u64,
}

impl Default for EventQueue {
    fn default() -> Self {
        EventQueue::new(DEFAULT_GRANULE_SHIFT)
    }
}

impl EventQueue {
    /// An empty queue whose wheel granule is `2^granule_shift` units of
    /// [`GlobalTime`] — that is, `2^(granule_shift − 64)` seconds.
    ///
    /// The shift is clamped to at most 96 so the granule arithmetic stays
    /// meaningful.
    pub fn new(granule_shift: u32) -> EventQueue {
        let mut near = Vec::with_capacity(WHEEL_LEVELS * WHEEL_SLOTS);
        near.resize_with(WHEEL_LEVELS * WHEEL_SLOTS, Vec::new);
        EventQueue {
            now: GlobalTime::ZERO,
            now_granule: 0,
            granule_shift: granule_shift.min(96),
            near,
            level_len: [0; WHEEL_LEVELS],
            occupied: [Occupied::default(); WHEEL_LEVELS],
            far: BinaryHeap::new(),
            due: BinaryHeap::new(),
            cancelled: BTreeSet::new(),
            next_seq: 0,
        }
    }

    /// The queue's current position.
    #[inline]
    pub const fn now(&self) -> GlobalTime {
        self.now
    }

    /// Posts an event and returns its handle.
    ///
    /// An event whose time is already past is not dropped: it fires at the next
    /// [`EventQueue::pop_due`], still in sequence order. Losing it silently
    /// would turn a one-tick scheduling slip into a missing interrupt.
    pub fn schedule(&mut self, time: GlobalTime, target: EventTarget, token: u64) -> EventId {
        let id = EventId(self.next_seq);
        self.next_seq += 1;
        self.push_entry(Event {
            time,
            id,
            target,
            token,
        });
        id
    }

    /// Cancels an event.
    ///
    /// The entry is tombstoned rather than hunted down: a queue that has to find
    /// an arbitrary element is a queue that cannot be a wheel. The memory is
    /// reclaimed when the event's instant is reached.
    ///
    /// Cancelling an event that has already fired — the ordinary shape of a
    /// timer that re-arms itself, "cancel the old one, post the new one" — is
    /// harmless, and its tombstone has no entry left to be reclaimed with. So
    /// the tombstones are swept against the queue whenever they outnumber it
    /// two to one, which keeps them bounded by the queue's own size at an
    /// amortised constant number of look-ups per cancel.
    pub fn cancel(&mut self, id: EventId) {
        if id.0 >= self.next_seq {
            // Never issued by this queue, so there is nothing it could match.
            return;
        }
        self.cancelled.insert(id.0);
        if self.cancelled.len() > 2 * self.len() + TOMBSTONE_SLACK {
            self.sweep_tombstones();
        }
    }

    /// Drops every tombstone whose event is no longer queued.
    fn sweep_tombstones(&mut self) {
        let cancelled = &self.cancelled;
        let queued = self
            .due
            .iter()
            .map(|Reverse(e)| e)
            .chain(self.near.iter().flatten())
            .chain(self.far.iter().map(|Reverse(e)| e))
            .map(|e| e.id.0)
            .filter(|seq| cancelled.contains(seq))
            .collect();
        self.cancelled = queued;
    }

    /// The earliest instant at which anything could fire, if anything is queued.
    ///
    /// Exact, not a hint. Within a level the slots are ordered, so its first
    /// non-empty slot holds its earliest entries — but the levels are *not*
    /// ordered against each other. An entry stays where it was placed until
    /// the position crosses a block boundary of its level, and meanwhile the
    /// window of the level below slides forward into that level's next block:
    /// an entry posted later can land lower and fire later. So a candidate
    /// found on one level is still checked against the next block of every
    /// level above. Only that one block can precede it — the block after
    /// starts a whole span of the lower level further on, past its window.
    pub fn next_deadline(&mut self) -> Option<GlobalTime> {
        if let Some(at) = Self::heap_deadline(&mut self.due, &mut self.cancelled) {
            return Some(at);
        }
        let mut best: Option<GlobalTime> = None;
        for level in 0..WHEEL_LEVELS {
            if self.level_len[level] == 0 {
                continue;
            }
            let shift = WHEEL_SLOT_BITS * level as u32;
            let base = self.now_granule >> shift;
            let reach = if best.is_some() { 1 } else { WHEEL_SLOTS - 1 };
            for slot in self.occupied[level].after(base, reach) {
                let bucket = &self.near[level * WHEEL_SLOTS + slot];
                let earliest = bucket
                    .iter()
                    .filter(|e| !self.cancelled.contains(&e.id.0))
                    .map(|e| e.time)
                    .min();
                if let Some(at) = earliest {
                    best = Some(best.map_or(at, |b| b.min(at)));
                    break;
                }
            }
        }
        // The far heap is re-examined on every advance, so unlike a wheel
        // level it is never stale: everything in it is beyond the wheel.
        best.or_else(|| Self::heap_deadline(&mut self.far, &mut self.cancelled))
    }

    /// Moves the queue's position forward, cascading the wheel.
    ///
    /// Never moves backwards: virtual time is monotone by definition.
    pub fn advance_to(&mut self, to: GlobalTime) {
        if to <= self.now {
            return;
        }
        let old_granule = self.now_granule;
        let new_granule = to.raw() >> self.granule_shift;
        self.now = to;
        if new_granule == old_granule {
            return;
        }
        self.now_granule = new_granule;

        // Level 0 first: everything in the granules just passed is due. Doing
        // this before the cascades is what keeps the two from colliding —
        // anything a cascade re-places is, by construction, strictly ahead of
        // the range swept here.
        //
        // An empty level has nothing to sweep, and that is the ordinary case:
        // a console's devices are lazily advanced and post no events at all,
        // while one scheduling round moves the position tens of thousands of
        // granules — so without this test every round walked all 256 slots
        // of every level to drain nothing.
        if self.level_len[0] != 0 {
            let steps = (new_granule - old_granule).min(WHEEL_SLOTS as u128);
            for slot in self.occupied[0].after(old_granule, steps as usize) {
                self.occupied[0].remove(slot);
                self.level_len[0] -= self.near[slot].len();
                let drained = ::core::mem::take(&mut self.near[slot]);
                for e in drained {
                    self.due.push(Reverse(e));
                }
            }
        }

        // Then the upper levels, each entry re-placed against the new position.
        for level in 1..WHEEL_LEVELS {
            let shift = WHEEL_SLOT_BITS * level as u32;
            let old_index = old_granule >> shift;
            let new_index = new_granule >> shift;
            if old_index == new_index || self.level_len[level] == 0 {
                continue;
            }
            let steps = (new_index - old_index).min(WHEEL_SLOTS as u128);
            for slot in self.occupied[level].after(old_index, steps as usize) {
                self.occupied[level].remove(slot);
                let idx = level * WHEEL_SLOTS + slot;
                self.level_len[level] -= self.near[idx].len();
                let drained = ::core::mem::take(&mut self.near[idx]);
                for e in drained {
                    self.push_entry(e);
                }
            }
        }

        // Finally pull anything that has come within the wheel's span. The heap
        // is ordered, so the first entry that does not qualify ends the sweep.
        while let Some(Reverse(top)) = self.far.peek() {
            if matches!(self.placement(top.time), Placement::Far) {
                break;
            }
            let Reverse(e) = self.far.pop().expect("just peeked");
            self.push_entry(e);
        }
    }

    /// Advances to `now` and returns the next event due at or before it, in
    /// `(time, sequence)` order.
    pub fn pop_due(&mut self, now: GlobalTime) -> Option<Event> {
        self.advance_to(now);
        loop {
            let due_now = matches!(self.due.peek(), Some(Reverse(e)) if e.time <= now);
            if !due_now {
                return None;
            }
            let Reverse(e) = self.due.pop().expect("just peeked");
            if self.cancelled.remove(&e.id.0) {
                continue;
            }
            return Some(e);
        }
    }

    /// The sequence number the next posted event will carry.
    ///
    /// Snapshot state, not a diagnostic. The number is the tie-break, so a
    /// restored queue that started counting again from zero would order events
    /// posted after the restore *before* the ones it restored — and two events
    /// at the same instant would fire in the wrong order for the rest of the
    /// run (`ROADMAP.md` §4.5).
    #[inline]
    pub const fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// Every live event, in the exact order it will fire.
    ///
    /// The queue is a wheel plus two heaps, so its internal layout is a
    /// function of the history of `advance_to` calls rather than of the events
    /// alone; enumerating it in `(time, sequence)` order — the same total order
    /// [`EventQueue::pop_due`] uses — is what makes the output a function of
    /// the queue's *contents* and therefore reproducible.
    ///
    /// Cancelled entries are omitted. A tombstone is bookkeeping for a queue
    /// that cannot delete from the middle of a wheel, not architectural state:
    /// an event that will never fire has no observable consequence, and
    /// cancelling its id again after a restore is harmless.
    pub fn events(&self) -> Vec<Event> {
        let mut out = Vec::with_capacity(self.len());
        let live = |e: &Event| !self.cancelled.contains(&e.id.0);
        out.extend(
            self.due
                .iter()
                .map(|Reverse(e)| e)
                .filter(|e| live(e))
                .cloned(),
        );
        out.extend(self.near.iter().flatten().filter(|e| live(e)).cloned());
        out.extend(
            self.far
                .iter()
                .map(|Reverse(e)| e)
                .filter(|e| live(e))
                .cloned(),
        );
        // Ids are unique, so `(time, seq)` is a total order and the sort needs
        // no stability to be deterministic.
        out.sort_unstable();
        out
    }

    /// Replaces the queue's whole contents and position.
    ///
    /// The inverse of [`EventQueue::events`] plus [`EventQueue::next_seq`]:
    /// restoring both is what makes a save/load round-trip fire the same events
    /// at the same instants in the same order. Re-deriving the queue by asking
    /// devices to re-register instead would lose sub-tick phase, and every
    /// timer would then fail its own round-trip test (`ROADMAP.md` §4.5).
    ///
    /// Events whose instant is already past are kept, not dropped: they fire at
    /// the next [`EventQueue::pop_due`], exactly as they would have without the
    /// save.
    ///
    /// # Errors
    ///
    /// [`SchedError::InvalidSnapshot`] if two events share a sequence number,
    /// or if any is at or above `next_seq` — either would let a later event
    /// win a tie against an earlier one.
    pub fn restore(&mut self, now: GlobalTime, next_seq: u64, events: &[Event]) -> SchedResult<()> {
        Self::validate_events(next_seq, events)?;
        self.install_events(now, next_seq, events);
        Ok(())
    }

    fn validate_events(next_seq: u64, events: &[Event]) -> SchedResult<()> {
        let mut seen = BTreeSet::new();
        for e in events {
            if e.id.0 >= next_seq {
                return Err(SchedError::InvalidSnapshot(
                    "an event's sequence number is not below the next sequence number",
                ));
            }
            if !seen.insert(e.id.0) {
                return Err(SchedError::InvalidSnapshot(
                    "two events share a sequence number",
                ));
            }
        }
        Ok(())
    }

    fn install_events(&mut self, now: GlobalTime, next_seq: u64, events: &[Event]) {
        for bucket in &mut self.near {
            bucket.clear();
        }
        self.level_len = [0; WHEEL_LEVELS];
        self.occupied = [Occupied::default(); WHEEL_LEVELS];
        self.far.clear();
        self.due.clear();
        self.cancelled.clear();
        self.now = now;
        self.now_granule = now.raw() >> self.granule_shift;
        self.next_seq = next_seq;
        for e in events {
            self.push_entry(e.clone());
        }
    }

    /// The number of queued events, cancelled-but-not-yet-reached ones included.
    pub fn len(&self) -> usize {
        let near: usize = self.level_len.iter().sum();
        near + self.far.len() + self.due.len()
    }

    /// Whether anything at all is queued.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Both heaps can have cancelled timers at the front. Discard those
    /// before choosing where the next scheduler round should end.
    fn heap_deadline(
        heap: &mut BinaryHeap<Reverse<Event>>,
        cancelled: &mut BTreeSet<u64>,
    ) -> Option<GlobalTime> {
        while let Some(Reverse(e)) = heap.peek() {
            if !cancelled.remove(&e.id.0) {
                return Some(e.time);
            }
            heap.pop();
        }
        None
    }

    /// Which bucket an instant belongs in, relative to the current position.
    ///
    /// A level holds entries whose *block index at that level* is 1..=255 ahead
    /// of the current one. Choosing by block index rather than by raw distance
    /// is what guarantees no two blocks ever share a slot. It orders the
    /// levels only at the moment of placement, not afterwards — see
    /// [`EventQueue::next_deadline`].
    fn placement(&self, time: GlobalTime) -> Placement {
        if time <= self.now {
            return Placement::Due;
        }
        let granule = time.raw() >> self.granule_shift;
        for level in 0..WHEEL_LEVELS {
            let shift = WHEEL_SLOT_BITS * level as u32;
            let delta = (granule >> shift) - (self.now_granule >> shift);
            if delta == 0 {
                return Placement::Due;
            }
            if delta < WHEEL_SLOTS as u128 {
                let slot = ((granule >> shift) & (WHEEL_SLOTS as u128 - 1)) as usize;
                return Placement::Near(level, slot);
            }
        }
        Placement::Far
    }

    fn push_entry(&mut self, e: Event) {
        match self.placement(e.time) {
            Placement::Due => self.due.push(Reverse(e)),
            Placement::Near(level, slot) => {
                self.near[level * WHEEL_SLOTS + slot].push(e);
                self.level_len[level] += 1;
                self.occupied[level].insert(slot);
            }
            Placement::Far => self.far.push(Reverse(e)),
        }
    }
}

// ---------------------------------------------------------------------------
// runnables and lazily-advanced devices
// ---------------------------------------------------------------------------

/// A handle to a registered [`Runnable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RunnableId(u32);

impl RunnableId {
    /// The handle's index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A handle to a registered [`LazyDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LazyId(u32);

impl LazyId {
    /// The handle's index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// What a runnable is allowed to do before it must return.
///
/// Both limits apply; whichever binds first wins. `ticks` is expressed in the
/// runnable's own clock domain and is derived exactly from `until`, so a
/// runnable may work in either currency without converting between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    /// The virtual instant not to run past.
    pub until: GlobalTime,
    /// The maximum number of ticks of the runnable's own domain to consume.
    pub ticks: u64,
}

impl Budget {
    /// A budget of `ticks` with no deadline.
    ///
    /// The level-3 form (`ROADMAP.md` §2.1): a guest thread's quantum is a
    /// count of executed ticks, because that is the currency that is the same
    /// on every host. There is no virtual instant to stop at, because a level-3
    /// run has no devices to keep an appointment with — so `until` is
    /// [`GlobalTime::MAX`] and `ticks` is the only limit that binds.
    #[must_use]
    pub const fn of(ticks: u64) -> Budget {
        Budget {
            until: GlobalTime::MAX,
            ticks,
        }
    }
}

/// What a runnable actually did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Consumed {
    /// Ticks of the runnable's own domain that were consumed.
    ///
    /// Never more than the budget: overrunning is a fatal error, because the
    /// overrun has already executed past an event that should have stopped it.
    /// Fewer is fine and normal — a halted CPU consumes nothing.
    pub ticks: u64,
}

impl Consumed {
    /// A run that consumed `ticks`.
    #[inline]
    pub const fn new(ticks: u64) -> Consumed {
        Consumed { ticks }
    }
}

// ---------------------------------------------------------------------------
// safe points and stop-the-world
// ---------------------------------------------------------------------------

/// The stop-the-world protocol: a generation counter and a per-runnable exit
/// flag (`ROADMAP.md` §4.7).
///
/// A TLB shootdown, a memory-topology change, a snapshot and a reset all need
/// every runnable quiescent. `ROADMAP.md` §4.7 fixes the mechanism and rules
/// out the obvious alternative in the same sentence: *"a generation counter
/// plus a per-CPU exit flag checked at translation-block boundaries — never a
/// host signal, because wasm has none and signals are miserable on Windows."*
///
/// # How the two halves fit
///
/// * [`SafePoint::request`] raises the world flag and bumps the generation. A
///   runnable sees [`ExitFlag::raised`] at its next block boundary, returns
///   what it consumed, and the scheduler collects it at the quantum's
///   rendezvous — which under [`ThreadingMode::Parallel`] is the join at the
///   end of [`Scheduler::run_quantum`] and under
///   [`ThreadingMode::Deterministic`] is simply the return of the round.
/// * The **generation** is what makes a stop distinguishable from the previous
///   one. A cache keyed on it — a TLB, a decoded page table, a host pointer —
///   is invalidated by the number changing rather than by a flag that has been
///   raised and lowered while nobody was looking.
///
/// A runnable that ignores its flag is not incorrect: it stops at the quantum
/// boundary instead of at the next block, so the stop takes up to one quantum
/// rather than up to one block. Honouring it is a latency optimisation with a
/// correctness consequence only for a machine whose quantum is long.
///
/// The cores that consult it today are **MOS 6502, SM83 and RISC-V**. x86
/// keeps the [`TickCursor`] the machine layer hands it, to publish its
/// position, but does not ask it to stop: a stop reaches that core at the end
/// of its budget, which is legitimate and a latency matter only. A core
/// opts in by implementing
/// [`Device::attach_cursor`](crate::device::Device::attach_cursor) — the
/// hook is already called for every runnable device — and asking
/// [`TickCursor::exit_requested`] where it would stop anyway.
///
/// # Determinism
///
/// Nothing raises a flag during an ordinary run, so a
/// [`ThreadingMode::Deterministic`] machine that nobody stops executes exactly
/// the sequence it executed before this existed. That is deliberate: the mode
/// whose state hash is a golden must not acquire a new way to diverge.
#[derive(Debug, Clone, Default)]
pub struct SafePoint {
    world: Arc<World>,
}

/// What every runnable on one machine shares.
#[derive(Debug, Default)]
struct World {
    /// Bumped by every request, so a stop is distinguishable from the one
    /// before it.
    generation: AtomicU64,
    /// How many stops are outstanding right now.
    ///
    /// A count and not a flag, because stops overlap: a snapshot taken under
    /// one [`StopGuard`] while a second holder — another guard, or a host
    /// thread that asked through its own [`SafePoint`] — still needs the
    /// world quiescent. With a flag, whichever let go first let the world run
    /// under the other.
    stops: AtomicU32,
}

impl World {
    /// Replace the outstanding-stop count with `f` of it, atomically.
    ///
    /// A compare-exchange loop because both directions clamp — a request
    /// saturates and a release stops at zero — and neither is a plain
    /// `fetch_add`. Cold: it runs once per stop, never per block.
    fn adjust_stops(&self, f: impl Fn(u32) -> u32) {
        let mut seen = self.stops.load(AtomicOrdering::Acquire);
        loop {
            match self.stops.compare_exchange_weak(
                seen,
                f(seen),
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            ) {
                Ok(_) => return,
                Err(now) => seen = now,
            }
        }
    }
}

impl SafePoint {
    /// A protocol with nothing requested.
    #[must_use]
    pub fn new() -> SafePoint {
        SafePoint::default()
    }

    /// Ask every runnable to unwind at its next block boundary.
    ///
    /// Returns the generation this request carries. A second request while one
    /// is outstanding still bumps the generation, because a second reason to
    /// stop is a second reason to invalidate — and it is a second *hold*: the
    /// world runs again when every request has been matched by a
    /// [`SafePoint::release`], not at the first.
    pub fn request(&self) -> u64 {
        let generation = self
            .world
            .generation
            .fetch_add(1, AtomicOrdering::AcqRel)
            .wrapping_add(1);
        // Saturating rather than wrapping: a holder that asks four billion
        // times without ever letting go must not find the world running.
        self.world.adjust_stops(|n| n.saturating_add(1));
        generation
    }

    /// Withdraw one request. The world runs again once none is outstanding.
    ///
    /// A release with nothing outstanding does nothing; it cannot bank a
    /// credit against a later request.
    pub fn release(&self) {
        self.world.adjust_stops(|n| n.saturating_sub(1));
    }

    /// Whether a stop is outstanding.
    #[inline]
    #[must_use]
    pub fn stop_requested(&self) -> bool {
        self.world.stops.load(AtomicOrdering::Acquire) != 0
    }

    /// The generation of the most recent request.
    ///
    /// Starts at zero and only ever rises, so a cache that remembers the value
    /// it was built under knows it is stale by comparing rather than by being
    /// told.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.world.generation.load(AtomicOrdering::Acquire)
    }

    /// A fresh per-runnable flag on this protocol.
    #[must_use]
    pub fn flag(&self) -> ExitFlag {
        ExitFlag {
            world: Arc::clone(&self.world),
            mine: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// One runnable's exit flag: *stop at your next block boundary*.
///
/// Handed to a core through its [`TickCursor`], which every runnable device
/// already receives, so honouring it costs a core one relaxed load per block
/// and no change to any signature. See [`SafePoint`] for the protocol.
#[derive(Debug, Clone)]
pub struct ExitFlag {
    world: Arc<World>,
    mine: Arc<AtomicBool>,
}

impl Default for ExitFlag {
    /// A flag on a protocol of its own — which is what a standalone
    /// [`TickCursor`] wants, and what a test fixture gets.
    fn default() -> ExitFlag {
        SafePoint::new().flag()
    }
}

impl ExitFlag {
    /// Whether this runnable should unwind to the scheduler now.
    ///
    /// Two relaxed loads, deliberately. The ordering that matters is the
    /// quantum's rendezvous — the pool join, or the return of the round — which
    /// is a real happens-before edge; this load only has to become visible
    /// *eventually*, and paying for an acquire at every block boundary to make
    /// it visible a few hundred cycles sooner would be paying in the one place
    /// the machine cannot afford it.
    #[inline]
    #[must_use]
    pub fn raised(&self) -> bool {
        self.world.stops.load(AtomicOrdering::Relaxed) != 0
            || self.mine.load(AtomicOrdering::Relaxed)
    }

    /// Ask this one runnable to unwind, leaving the rest running.
    ///
    /// What a debugger's single-step wants, and what a device that needs one
    /// particular CPU out of the way wants. A world stop is
    /// [`SafePoint::request`].
    pub fn raise(&self) {
        self.mine.store(true, AtomicOrdering::Release);
    }

    /// Clear this runnable's own flag. Does not clear a world stop.
    pub fn clear(&self) {
        self.mine.store(false, AtomicOrdering::Release);
    }

    /// The generation of the most recent world stop.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.world.generation.load(AtomicOrdering::Acquire)
    }

    /// The protocol this flag belongs to.
    #[must_use]
    pub fn safe_point(&self) -> SafePoint {
        SafePoint {
            world: Arc::clone(&self.world),
        }
    }
}

/// The world held stopped, released when this is dropped.
///
/// Returned by [`Scheduler::stop_the_world`]. While it is alive every runnable
/// that honours its [`ExitFlag`] declines to start another block, and the task
/// pool has been quiesced — so a snapshot, a remap or a reset taken here sees a
/// machine nobody is executing.
#[derive(Debug)]
pub struct StopGuard {
    safe: SafePoint,
    generation: u64,
}

impl StopGuard {
    /// The generation this stop carries.
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

impl Drop for StopGuard {
    fn drop(&mut self) {
        self.safe.release();
    }
}

/// Where a runnable has got to **inside** the quantum it is running.
///
/// A [`Runnable`] reports what it consumed only when it returns, so for the
/// length of one `run` call the clock forest still stands where the quantum
/// began. That is fine for a device nobody is looking at and wrong for one that
/// is sampled: a 6502 reading `$2002` on the ninth cycle of a budget needs the
/// PPU on the dot that cycle really is, not on the dot the quantum started at.
///
/// So a core publishes its own cycle counter here as it runs, and the scheduler
/// converts that into every lazily-advanced device's domain through the
/// oscillator tree they share -- exact integer arithmetic, never absolute time
/// (`ROADMAP.md` 4.2). This is the "letting a runnable report progress *as* it
/// runs" that [`LazyHandle`] names as the proper resolution of its own
/// staleness.
///
/// Publishing is optional: a core that never touches its cursor leaves catch-up
/// exactly where it was, bounded by the quantum.
#[derive(Debug, Clone, Default)]
pub struct TickCursor {
    inner: Arc<CursorInner>,
}

/// What a cursor shares between the runnable and the scheduler.
#[derive(Debug, Default)]
struct CursorInner {
    /// The runnable's own tick counter.
    ticks: AtomicU64,
    /// Zero, or the tick of the runnable's own domain that the access it is
    /// making holds it to: a target that answers only once something it is
    /// busy with has finished stalls the bus until then. Set by the device
    /// through [`LazyHandle::stall_requester`] and consumed by the core after
    /// the access ([`TickCursor::take_stall`]). Beside `ticks`, which the
    /// core has just written for the same access.
    stall: AtomicU64,
    /// The first tick at which some lazily-advanced device has an event of its
    /// own, in the *runnable's* ticks. `u64::MAX` when none has one.
    deadline: AtomicU64,
    /// The half of `deadline` that is a device's own event: `deadline` is
    /// the lower of this and `quiet`, so that publishing a position is still
    /// one comparison ([`TickCursor::set`]).
    event: AtomicU64,
    /// The first tick at which some device that was told it is caught up
    /// ([`LazyLink`]) no longer is: its domain reaches its next tick there.
    /// `u64::MAX` when no device is waiting on this runnable.
    quiet: AtomicU64,
    /// Which devices those are, one bit per [`LazyId`] as in `touched`.
    quiet_who: AtomicU64,
    /// The slots to catch up when that tick arrives.
    slots: Mutex<Option<Arc<[Arc<LazySlot>]>>>,
    /// Every lazily-advanced device in the machine, live view or not — what
    /// [`TickCursor::next_device_event`] asks whether anything at all is
    /// pending.
    every: Mutex<Option<Arc<[Arc<LazySlot>]>>>,
    /// *Unwind at your next block boundary* (`ROADMAP.md` §4.7). Carried here
    /// rather than on [`Budget`] because every runnable device is already
    /// handed a cursor and no core's signature has to change to consult one.
    exit: ExitFlag,
    /// Where this runnable stands in every lazily-advanced device's domain
    /// that asked to be read at its readers' positions, for the length of one
    /// `run` call. See [`TickCursor::tick_in`].
    ///
    /// Written by the scheduler only while the runnable is not executing, and
    /// read only from the runnable's own execution — its own `time` CSR, or a
    /// device answering one of its own accesses — so the lock is never
    /// contended. It is a lock rather than something cleverer because it is
    /// taken once per *read of a timer*, not once per instruction.
    view: Mutex<Option<Arc<ReadView>>>,
    /// How many times `view` has been replaced: what lets a [`LazyLink`]
    /// that copied a line out of one view know, without the lock, that the
    /// view is still the one installed ([`LazyLink::accessor_tick`]).
    views: AtomicU64,
    /// The requester id this runnable's accesses carry
    /// ([`MemAttrs::requester`](crate::space::MemAttrs)), or zero for
    /// none, which is what lets a device answering an access find the view of
    /// the runnable that made it. See [`Scheduler::bind_requester`].
    requester: AtomicU32,
    /// Where the forest stood in the runnable's own domain when the current
    /// `run` call began — the origin every view and every live position of
    /// this call is measured from. See [`TickCursor::anchor`].
    anchor: AtomicU64,
    /// The furthest any runnable **on this crystal** has read its
    /// free-running counter at. Shared by every cursor whose domain counts the
    /// same thing (`Scheduler::ticks_alike`); see
    /// [`TickCursor::shared_counter`].
    counter: Arc<AtomicU64>,
    /// Which lazily-advanced devices have been accessed since this was last
    /// cleared: one bit per [`LazyId`], shared by the scheduler, every lazy
    /// slot and every cursor on one machine. See [`TickCursor::settle`].
    touched: Arc<AtomicU64>,
    /// Whether this runnable ends its `run` call at an event that comes into
    /// existence while it executes ([`TickCursor::stop_at_new_events`]). Set
    /// at realize and never cleared.
    stops: AtomicBool,
    /// How a lazily-advanced device's event tick converts into this
    /// runnable's ticks, for the length of one `run` call. Written by the
    /// scheduler only while the runnable is not executing, and read only from
    /// the runnable's own execution, so the lock is never contended.
    stop_view: Mutex<Option<Arc<StopView>>>,
    /// The round's turn-taking state, shared by every cursor on the machine.
    turns: Arc<Turns>,
    /// Zero, or the slice this runnable asked to be coupled at
    /// ([`TickCursor::couple`]). Set at realize and never cleared.
    slice: AtomicU64,
    /// A deterministic round is under way and this coupled runnable has not
    /// started its turn in it: an input another runnable changes now is one
    /// it must not see before it has executed up to that instant.
    waiting: AtomicBool,
    /// It was asleep when that round began ([`Runnable::parked`]), so it
    /// stays asleep, executing nothing, until an input changes in a way
    /// that wakes it.
    asleep: AtomicBool,
    /// This runnable held an input back during the round under way.
    holding: AtomicBool,
    /// How it lets them go.
    release: Mutex<Option<Release>>,
    /// The other runnables on this one's crystal that are executing beside
    /// it, for the length of one dispatched round ([`TickCursor::peers`]).
    peers: Mutex<Option<Peers>>,
    /// Where this runnable has got to, in its own ticks, as it last said
    /// for its peers ([`TickCursor::progress`]). Nothing else reads it.
    progress: AtomicU64,
    /// [`PHASE_OUT`], [`PHASE_AWAKE`] or [`PHASE_ASLEEP`]: what a peer
    /// waiting on this runnable needs to know ([`Peers::sleep`]).
    phase: AtomicU8,
    /// The runnable is a processor that paces its sleep against its peers
    /// ([`TickCursor::pace_against_peers`]).
    paces: AtomicBool,
    /// The host thread this runnable is executing on, as
    /// [`thread_token`](crate::sync::thread_token) names it, for the
    /// length of one `run` call of a dispatched round; zero otherwise. What
    /// lets a device reached from inside that call say whose instruction
    /// reached it ([`Readers::on_this_thread`]) when several runnables are
    /// executing at once and the deterministic round's one record cannot.
    host: AtomicU64,
}

/// How many runnables a dispatched round has inside their `run` calls at
/// once ([`Scheduler::most_in_flight`]).
#[derive(Debug, Default)]
struct InFlight {
    now: AtomicUsize,
    most: AtomicUsize,
}

impl InFlight {
    /// `run`, counted in and out, with `cursor` recording the host thread
    /// it executes on for its length ([`TickCursor::on_thread`]).
    fn run_on_thread(
        &self,
        cursor: &TickCursor,
        runnable: &mut dyn Runnable,
        budget: Budget,
    ) -> Consumed {
        let now = self.now.fetch_add(1, AtomicOrdering::AcqRel) + 1;
        self.most.fetch_max(now, AtomicOrdering::AcqRel);
        cursor.on_thread();
        let used = runnable.run(budget);
        cursor.off_thread();
        self.now.fetch_sub(1, AtomicOrdering::AcqRel);
        used
    }
}

/// How many spin hints a sleeper waiting on its peers lets pass between two
/// looks at them ([`Peers::sleep`]): a few hundred nanoseconds.
const SLEEP_LOOK_EVERY: u32 = 16;

/// Not executing in a dispatched round: nobody waits for it.
const PHASE_OUT: u8 = 0;
/// Executing, and able to change a peer's inputs at any moment.
const PHASE_AWAKE: u8 = 1;
/// Executing, but asleep and waiting on its peers ([`Peers::sleep`]).
const PHASE_ASLEEP: u8 = 2;

/// The other runnables on one runnable's crystal executing beside it in a
/// dispatched round — what a processor asleep in a parallel round paces
/// itself against.
///
/// # What it is for
///
/// [`TickCursor::couple`] gives the deterministic round processors that hand
/// work to each other without a round of latency. The dispatched rounds run
/// the processors at once and cannot take turns, and a processor that goes to
/// sleep there used to step over the whole of the rest of its budget in no
/// host time at all: when the other one woke it a moment later, it had
/// already slept to the round's end and woke a round late, and whatever the
/// waker then spun on — a reply, a lock handed back — was a round of spinning.
/// Measured on `esp32` with Blockstream Jade's firmware, that costs a board
/// whose cores do this all the time six times its host time.
///
/// So a processor asleep in a dispatched round sleeps **no further than the
/// slowest peer that is awake**, as that peer says it has got
/// ([`TickCursor::progress`]), and waits for it in host time — one host
/// thread per processor is what the mode spends anyway. An input that wakes
/// it then lands where the waker stands, give or take how often the waker
/// says where that is. A peer asleep or finished holds nobody back, so two
/// sleepers never wait on each other, and a waiting sleeper never holds back
/// a peer — the round's end is still the barrier.
///
/// Only where it is safe to wait: every peer has a host thread of its own
/// this round. With fewer workers than runnables a peer may not start until
/// the sleeper has finished, and the scheduler hands out no peers at all.
/// Nothing of it exists in the deterministic round, which is why it changes
/// no state hash.
#[derive(Debug, Clone)]
pub struct Peers {
    others: Arc<[TickCursor]>,
}

impl Peers {
    /// The lowest position, in the asker's ticks, that a peer still awake
    /// has said it has reached — or `None` when no peer is awake, and a
    /// sleeper may sleep as far as it likes.
    #[must_use]
    pub fn awake_bound(&self) -> Option<u64> {
        self.others
            .iter()
            .filter(|c| c.inner.phase.load(AtomicOrdering::Acquire) == PHASE_AWAKE)
            .map(|c| c.inner.progress.load(AtomicOrdering::Acquire))
            .min()
    }

    /// The lowest position a peer that has already returned from its `run`
    /// call stands at, or `None` while none has.
    ///
    /// A peer that returns short of the round's planned end has stopped at
    /// an event it gave a device ([`TickCursor::settle`]), and the round
    /// will close there: a sleeper that slept past it would sleep through
    /// the event — a FIFO's interrupt, a timer just armed — that the close
    /// delivers, and wake a round late. One that returns at the planned end
    /// stands at or past anything a sleeper is sleeping to, and bounds
    /// nothing.
    #[must_use]
    pub fn gone_bound(&self) -> Option<u64> {
        self.others
            .iter()
            .filter(|c| c.inner.phase.load(AtomicOrdering::Acquire) == PHASE_OUT)
            .map(|c| c.inner.progress.load(AtomicOrdering::Acquire))
            .min()
    }

    /// Sleep from `from` towards `until`, both in the sleeper's own ticks,
    /// keeping no further ahead than the slowest awake peer
    /// ([`Peers::awake_bound`]), until `woken` says an input has woken the
    /// sleeper, the world is stopping, or `until` is reached.
    ///
    /// Returns where the sleeper got to, from `from` to `until`, and whether
    /// its `run` call should **end** there: a peer returned short of the
    /// round's end at or before it ([`Peers::gone_bound`]), so the round
    /// closes there, and a sleeper that went on would be ahead of the close
    /// that wakes it. The core ends the call as it ends one at a stop.
    ///
    /// Waits in host time, with the sleeper marked asleep so that nobody
    /// waits for it in turn.
    pub fn sleep(
        &self,
        me: &TickCursor,
        from: u64,
        until: u64,
        mut woken: impl FnMut() -> bool,
    ) -> (u64, bool) {
        me.inner.phase.store(PHASE_ASLEEP, AtomicOrdering::Release);
        let mut at = from;
        let mut ends = false;
        loop {
            let mut bound = self.awake_bound().map_or(until, |b| b.min(until));
            if let Some(gone) = self.gone_bound()
                && gone < until
            {
                bound = bound.min(gone);
                ends = true;
            }
            if bound > at {
                at = bound;
                me.progress(at);
            }
            if ends {
                // Nobody awake can move the close back out: stop here.
                if self.awake_bound().is_none_or(|b| b >= at) {
                    break;
                }
            }
            if at >= until || woken() || me.exit_requested() {
                break;
            }
            // Not every cycle: each look at a peer's progress takes the line
            // it writes away from it, and the writer pays for that.
            for _ in 0..SLEEP_LOOK_EVERY {
                ::core::hint::spin_loop();
            }
        }
        me.inner.phase.store(PHASE_AWAKE, AtomicOrdering::Release);
        (at, ends)
    }
}

impl TickCursor {
    /// A fresh cursor at zero, on a safe-point protocol of its own.
    #[must_use]
    pub fn new() -> TickCursor {
        TickCursor::with_exit(ExitFlag::default())
    }

    /// A fresh cursor at zero, sharing `exit`'s protocol.
    ///
    /// What [`Scheduler::add_runnable`] builds, so every runnable on one
    /// machine sees the same world stop.
    #[must_use]
    pub fn with_exit(exit: ExitFlag) -> TickCursor {
        TickCursor::with_exit_on(
            exit,
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)),
            Arc::new(Turns::default()),
        )
    }

    /// The same, reading the free-running counter `counter` rather than one of
    /// its own — which is what makes two runnables on one crystal share it
    /// ([`TickCursor::shared_counter`]) — looking for accesses in
    /// `touched`, the machine's own mark ([`TickCursor::settle`]), and taking
    /// turns by `turns`, the machine's own too.
    #[must_use]
    fn with_exit_on(
        exit: ExitFlag,
        counter: Arc<AtomicU64>,
        touched: Arc<AtomicU64>,
        turns: Arc<Turns>,
    ) -> TickCursor {
        TickCursor {
            inner: Arc::new(CursorInner {
                ticks: AtomicU64::new(0),
                stall: AtomicU64::new(0),
                deadline: AtomicU64::new(u64::MAX),
                event: AtomicU64::new(u64::MAX),
                quiet: AtomicU64::new(u64::MAX),
                quiet_who: AtomicU64::new(0),
                slots: Mutex::new(None),
                every: Mutex::new(None),
                exit,
                view: Mutex::new(None),
                views: AtomicU64::new(0),
                requester: AtomicU32::new(0),
                anchor: AtomicU64::new(0),
                counter,
                touched,
                stops: AtomicBool::new(false),
                stop_view: Mutex::new(None),
                turns,
                slice: AtomicU64::new(0),
                waiting: AtomicBool::new(false),
                asleep: AtomicBool::new(false),
                holding: AtomicBool::new(false),
                release: Mutex::new(None),
                peers: Mutex::new(None),
                progress: AtomicU64::new(0),
                phase: AtomicU8::new(PHASE_OUT),
                paces: AtomicBool::new(false),
                host: AtomicU64::new(0),
            }),
        }
    }

    /// Say that this runnable is a processor that paces its sleep against
    /// the others on its crystal that say the same ([`Peers`],
    /// [`TickCursor::peers`]). Asked at realize, like
    /// [`TickCursor::stop_at_new_events`]; it changes nothing in the
    /// deterministic round.
    ///
    /// It also says what a dispatched round's host threads are for: on a
    /// board with two or more such runnables on one crystal, they are the
    /// ones dispatched, and every other runnable takes its turn on the
    /// thread that drives the round.
    pub fn pace_against_peers(&self) {
        self.inner.paces.store(true, AtomicOrdering::Relaxed);
    }

    /// The runnables executing beside this one on its crystal, for a core
    /// that paces its sleep against them ([`Peers`]): `Some` only inside a
    /// `run` call of a dispatched round that gave every one of them a host
    /// thread. Taken once per call.
    #[must_use]
    pub fn peers(&self) -> Option<Peers> {
        self.inner.peers.lock().clone()
    }

    /// Say where this runnable has got to, in its own ticks, for a peer
    /// asleep beside it ([`Peers::sleep`]). One relaxed store, and no other
    /// effect: nothing is caught up, and nothing reads it outside a
    /// dispatched round. A core with peers says it every few instructions.
    #[inline]
    pub fn progress(&self, at: u64) {
        self.inner.progress.store(at, AtomicOrdering::Release);
    }

    /// This runnable's `run` call has returned, standing at `at`: nobody
    /// waits for it now, and a sleeper does not sleep past it
    /// ([`Peers::gone_bound`]).
    fn leave(&self, at: u64) {
        self.inner.progress.store(at, AtomicOrdering::Release);
        self.inner.phase.store(PHASE_OUT, AtomicOrdering::Release);
    }

    /// Say that this runnable's `run` call is executing on the calling host
    /// thread until [`TickCursor::off_thread`]: a dispatched round calls it
    /// on the thread that runs the call, immediately before it.
    fn on_thread(&self) {
        self.inner
            .host
            .store(crate::sync::thread_token(), AtomicOrdering::Release);
    }

    /// The `run` call [`TickCursor::on_thread`] began has returned.
    fn off_thread(&self) {
        self.inner.host.store(0, AtomicOrdering::Release);
    }

    /// Whether this runnable's `run` call is executing on the host thread
    /// that `token` names ([`TickCursor::on_thread`]).
    #[inline]
    fn runs_on(&self, token: u64) -> bool {
        self.inner.host.load(AtomicOrdering::Acquire) == token
    }

    /// Enter a dispatched round standing at `at`, with `peers` beside it.
    fn enter(&self, at: u64, peers: Option<Peers>) {
        self.inner.progress.store(at, AtomicOrdering::Release);
        self.inner.phase.store(PHASE_AWAKE, AtomicOrdering::Release);
        *self.inner.peers.lock() = peers;
    }

    /// The counter this cursor shares with the rest of its crystal.
    pub(crate) fn counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.inner.counter)
    }

    /// Read the crystal's **own** free-running counter, at the position `at`
    /// this runnable stands at in its domain, and never below the last value
    /// it gave anybody on that crystal.
    ///
    /// # Why a shared number, when every runnable has a position of its own
    ///
    /// A crystal has one counter and every chip on it reads the same one. Two
    /// runnables on one crystal take turns here, and each executes a whole
    /// round from its start before the next one does
    /// (`Scheduler::advance_runnable`), so the one that goes second spends its
    /// whole turn at positions the first has already passed. Each reading at
    /// its own position is right in isolation and wrong between them: the
    /// second runnable's guest code runs *after* the first's — it sees its
    /// stores, takes its locks — and would read a counter that had gone
    /// backwards since.
    ///
    /// That is not a rounding artefact, it is a guest-visible one. An x86
    /// kernel measures exactly this across its processors before it will trust
    /// the time-stamp counter (*Intel SDM* vol. 3B §17.17.1, an invariant TSC
    /// "synchronized across all processors in a system"), and one cycle of it
    /// costs the guest its clocksource.
    ///
    /// So the counter is a high-water mark: a reader that stands behind it is
    /// told what the crystal last said instead of what its own position says.
    /// Which readers that reaches is bounded by the guest's own curiosity —
    /// nothing but a read moves it — and the value is bounded above by where
    /// the round ends, because every reader caps its own position there.
    ///
    /// **A read moves no device and arms nothing.** This is the counter's own
    /// value, exactly as [`TickCursor::tick_in`] is a lazily advanced device's.
    #[must_use]
    pub fn shared_counter(&self, at: u64) -> u64 {
        self.inner
            .counter
            .fetch_max(at, AtomicOrdering::Relaxed)
            .max(at)
    }

    /// Whether this runnable has been asked to unwind to the scheduler.
    ///
    /// The block-boundary check of `ROADMAP.md` §4.7's safe-point protocol. A
    /// core consults it where it would naturally stop anyway — between
    /// instructions, at the end of a translation block — and returns what it
    /// has consumed so far. Returning less than the budget is always legal
    /// ([`Runnable::run`]), so this needs no new contract.
    ///
    /// Nothing raises it during an ordinary run, so a core that checks it is
    /// bit-identical to one that does not until somebody actually stops the
    /// world.
    #[inline]
    #[must_use]
    pub fn exit_requested(&self) -> bool {
        self.inner.exit.raised()
    }

    /// This runnable's exit flag, for a caller that wants to stop exactly one.
    #[must_use]
    pub fn exit_flag(&self) -> ExitFlag {
        self.inner.exit.clone()
    }

    /// Publish the runnable's own tick counter.
    ///
    /// Monotonic and free-running -- it is the core's ticks-since-power-on, not
    /// an offset into the budget, so nothing has to be reset between quanta and
    /// a core carrying cycle debt still reports the truth.
    ///
    /// **This is also where a lazily-advanced device's own event lands.** A
    /// vblank NMI is caused by nothing the core did, so nothing on the access
    /// path will ever ask for it; if the core is running a long stretch that
    /// touches no PPU register the flag would otherwise not be raised until the
    /// quantum ended, tens of cycles late. So the cursor knows the next tick at
    /// which some device has an event, and crossing it catches every one of
    /// them up right here — inside the cycle, before the core samples its pins.
    #[inline]
    pub fn set(&self, ticks: u64) {
        self.inner.ticks.store(ticks, AtomicOrdering::Relaxed);
        if ticks >= self.inner.deadline.load(AtomicOrdering::Relaxed) {
            self.reach(ticks);
        }
    }

    /// The tick [`TickCursor::set`] compares against: publishing any position
    /// below it stores the position and does nothing else, and publishing one
    /// at or past it catches devices up. `u64::MAX` when nothing is waiting.
    ///
    /// For a runnable that makes some of its accesses where it cannot publish
    /// ahead of them — a translated core serving plain RAM from generated
    /// code, which publishes just after — and so has to know that doing so
    /// cannot reorder an access against a device's catch-up. It moves only
    /// when the runnable publishes, accesses a device, or is between runs.
    #[inline]
    #[must_use]
    pub fn deadline(&self) -> u64 {
        self.inner.deadline.load(AtomicOrdering::Relaxed)
    }

    /// What was last published.
    #[inline]
    #[must_use]
    pub fn get(&self) -> u64 {
        self.inner.ticks.load(AtomicOrdering::Relaxed)
    }

    /// Hold the access this runnable is making until its own tick `until`:
    /// a **bus stall**, the target having made the access wait.
    ///
    /// The one way a device answering an access tells the processor that made
    /// it that the access took longer than the processor charges for it —
    /// a flash interface that does not answer a read of its array until the
    /// program or erase it is busy with has finished (ST RM0090 §3.5) is the
    /// case it was written for. A device reaches it through
    /// [`LazyHandle::stall_requester`], which converts from the device's
    /// domain; the core collects it with [`TickCursor::take_stall`] once the
    /// access returns and charges itself the difference, so the stall is
    /// per-access cycle accounting like every other cycle it spends
    /// (`CLAUDE.md`, "CPU cores"). Two stalls in one access keep the later.
    pub fn stall_until(&self, until: u64) {
        self.inner.stall.fetch_max(until, AtomicOrdering::Relaxed);
    }

    /// Only a wait that goes beyond this access adds a stall.
    #[inline]
    fn stall_if_ahead(&self, target: u64) {
        if target > self.get() {
            self.stall_until(target);
        }
    }

    /// The tick the access just made was held to ([`TickCursor::stall_until`]),
    /// clearing it, or zero for none.
    ///
    /// One relaxed load in the common case, on the line the core has just
    /// published its position on.
    #[inline]
    #[must_use]
    pub fn take_stall(&self) -> u64 {
        if self.inner.stall.load(AtomicOrdering::Relaxed) == 0 {
            return 0;
        }
        self.inner.stall.swap(0, AtomicOrdering::Relaxed)
    }

    /// The first tick, in the runnable's own domain, at which a
    /// lazily-advanced device has an event of its own, counting from `now`,
    /// or `u64::MAX` when none has one — recomputed from the devices as they
    /// stand, not the deadline cached when the call began: an event a device
    /// took on during the call (a frame a write started) is in it. A
    /// runnable skipping ahead ([`core::idle`](crate::idle)) stops
    /// short of it.
    ///
    /// "Event" here includes a change a device keeps from the scheduler
    /// because every read catches up to it by itself
    /// ([`LazyDevice::next_read_change_tick`]): no round ends there, but a
    /// skip of a loop that polls the device has to.
    #[must_use]
    pub fn next_device_event(&self, now: u64) -> u64 {
        // Cloned out, as in `reach`: the slot list's lock is a leaf, and so
        // is each slot's.
        let slots = self.inner.slots.lock().clone();
        let mut next = u64::MAX;
        for slot in slots.iter().flat_map(|s| s.iter()) {
            if let Some(at) = slot.read_change_deadline(now) {
                next = next.min(at.max(now));
            }
        }
        // A device this runnable has no live view of — one on a crystal
        // another runnable shares, or on a tree the forest cannot convert to
        // its ticks — is not caught up to the runnable's position at all:
        // within the call an access catches it up to the position the
        // scheduler last published (the round's start), and its own events
        // bound the round and are delivered at its end
        // (`Scheduler::arm_live_cursors`). So nothing the runnable can see of
        // it moves with the runnable's own time, and it bounds no skip —
        // unless it answers reads at each reader's own position
        // (`LazyHandle::read_at_readers`). Such a device may answer from
        // where the reader stands, so what the reader sees of it can change
        // when *the reader's own position* reaches the event's tick, and
        // that is a tick of the runnable's the read view converts exactly:
        // the first at which `tick_in` answers the event's tick or more
        // (`ReadLine::reach`, the inversion `TickCursor::settle` stops a
        // round with).
        //
        // This was `return now` — no skip at all while any such device had
        // an event anywhere ahead — which is safe and, on a board whose
        // system timer is such a device, means a core asleep until an alarm
        // skipped nothing and asked again every cycle.
        let every = self.inner.every.lock().clone();
        let view = self.inner.view.lock().clone();
        // Outside a `run` call, and where no device asked for read views,
        // there is no view, `tick_in` answers nothing and every reader is
        // given the published position, which does not move.
        if let (Some(every), Some(view)) = (every, view) {
            for (j, slot) in every.iter().enumerate() {
                // No line: the device's crystal is another runnable's, and
                // its readers are given the published position as well.
                let Some(line) = view.line(j) else {
                    continue;
                };
                if !slot.read_at_readers.load(AtomicOrdering::Relaxed) {
                    continue;
                }
                let Some(event) = slot.next_read_change_tick() else {
                    continue;
                };
                // A line that never reaches the event — it does not move,
                // or the event is past where the device's crystal ends the
                // round — shows this runnable nothing of it in this call.
                if let Some(elapsed) = line.reach(event) {
                    next = next.min(view.base_cursor.saturating_add(elapsed).max(now));
                }
            }
        }
        next
    }

    /// Hand the cursor the machine's every lazily-advanced device (see
    /// [`TickCursor::next_device_event`]).
    fn watch_every(&self, slots: Option<Arc<[Arc<LazySlot>]>>) {
        *self.inner.every.lock() = slots;
    }

    /// A device's event tick has arrived: catch every device up and work out
    /// where the next one is.
    ///
    /// Usually one relaxed load suffices. A device sampled every cycle
    /// (the NES PPU, for instance) needs this path on every tick.
    fn reach(&self, ticks: u64) {
        // Two things share the one deadline `set` compares against, and each
        // is acted on only when its own tick has come: a device's event is
        // reached exactly where it was before the second one existed.
        if ticks >= self.inner.quiet.load(AtomicOrdering::Relaxed) {
            self.end_quiet();
        }
        if ticks >= self.inner.event.load(AtomicOrdering::Relaxed) {
            self.reach_event(ticks);
        }
        self.join_deadlines();
    }

    /// `deadline` from its two halves.
    fn join_deadlines(&self) {
        let event = self.inner.event.load(AtomicOrdering::Relaxed);
        let quiet = self.inner.quiet.load(AtomicOrdering::Relaxed);
        self.inner
            .deadline
            .store(event.min(quiet), AtomicOrdering::Relaxed);
    }

    /// The event half of [`TickCursor::reach`].
    fn reach_event(&self, ticks: u64) {
        // Cloned out: the slot list is fixed after realize, and holding a leaf
        // lock across `LazySlot::sync` — which takes another leaf — is the
        // order violation `core::sync` exists to catch.
        let slots = self.inner.slots.lock().clone();
        let Some(slots) = slots else {
            self.inner.event.store(u64::MAX, AtomicOrdering::Relaxed);
            return;
        };
        let mut next = u64::MAX;
        let earliest = ticks.saturating_add(1);
        for slot in slots.iter() {
            // All slots still have to advance. Once the next cycle is
            // booked, another deadline cannot move it closer.
            if next == earliest {
                let _ = slot.sync(slot.id, None, AccessKind::Guest);
            } else if let Some(at) = slot.sync_deadline(ticks) {
                next = next.min(at.max(earliest));
            }
        }
        self.inner.event.store(next, AtomicOrdering::Relaxed);
    }

    /// Promise to tell `id`'s device when this runnable reaches `until`: the
    /// device has been told it is caught up (`LazySlot::freshen`) and stops
    /// being so there.
    ///
    /// Loads and stores, as `LazySlot::touch` and for its reason: only a
    /// round that runs one runnable at a time marks a device caught up.
    fn quiet_until(&self, until: u64, id: LazyId) {
        let inner = &*self.inner;
        let who = inner.quiet_who.load(AtomicOrdering::Relaxed);
        inner
            .quiet_who
            .store(who | touch_bit(id), AtomicOrdering::Relaxed);
        if until < inner.quiet.load(AtomicOrdering::Relaxed) {
            inner.quiet.store(until, AtomicOrdering::Relaxed);
        }
        if until < inner.deadline.load(AtomicOrdering::Relaxed) {
            inner.deadline.store(until, AtomicOrdering::Relaxed);
        }
    }

    /// Keep that promise: every device waiting on this runnable is caught up
    /// no longer, and the next access to it asks properly.
    ///
    /// All of them rather than only the ones whose tick has come. The first
    /// access to each afterwards works out its own next tick again, and a
    /// device nobody is polling costs nothing by being told early.
    fn end_quiet(&self) {
        let inner = &*self.inner;
        let mut who = inner.quiet_who.load(AtomicOrdering::Relaxed);
        inner.quiet_who.store(0, AtomicOrdering::Relaxed);
        inner.quiet.store(u64::MAX, AtomicOrdering::Relaxed);
        if who == 0 {
            return;
        }
        // Cloned out, as in `reach_event`.
        let slots = inner.slots.lock().clone();
        let Some(slots) = slots else {
            return;
        };
        while who != 0 {
            let bit = who.trailing_zeros() as usize;
            who &= who - 1;
            if bit < SHARED_TOUCH {
                if let Some(slot) = slots.get(bit) {
                    slot.stale();
                }
            } else {
                // The bit every device past the sixty-second shares.
                for slot in slots.iter().skip(SHARED_TOUCH) {
                    slot.stale();
                }
            }
        }
    }

    /// Ask for this runnable's `run` call to end at an event a
    /// lazily-advanced device takes on **while the call is under way**, and
    /// promise to honour the answer: the core calls [`TickCursor::settle`]
    /// after every access that may have reached such a device, and stops at
    /// the tick it is given exactly as it stops at the end of a budget.
    ///
    /// Opt-in, like [`LazyHandle::read_at_readers`], and for the same reason:
    /// the conversions behind it are built once per runnable per round, and a
    /// core that never asks should not pay for them. Asked at realize, so a
    /// machine rebuilt to take a snapshot asks for exactly what the saved one
    /// did. A runnable that never calls this is scheduled exactly as it was
    /// before it existed.
    pub fn stop_at_new_events(&self) {
        self.inner.stops.store(true, AtomicOrdering::Relaxed);
    }

    /// Whether the last access this runnable made changed where its `run`
    /// call has to end: the tick to stop at, in the runnable's own ticks —
    /// the same count [`TickCursor::set`] publishes — or `None` when nothing
    /// moved in.
    ///
    /// # What it is for
    ///
    /// A round's end is decided before any runnable executes, from the events
    /// the machine's devices had at that moment
    /// (`Scheduler::natural_target`). A guest write that *starts* something
    /// — a timer enabled, a comparator armed, a frame begun — gives a device
    /// an event the round was not bounded by, and a device is delivered its
    /// own events at a round's end. So a timer enabled five microseconds into
    /// a one-millisecond round was first looked at 995 µs later, and the
    /// periods that had gone by arrived as one update.
    ///
    /// The repair is to make that event the round's end. The core asks here
    /// after an access; if a device it touched now has an event inside the
    /// budget, the answer is that event's tick, the core lowers its allowance
    /// to it and returns at the first instruction boundary at or past it,
    /// reporting the tick as consumed and carrying the overrun as debt, and
    /// the scheduler ends the round at the instant the core stopped on.
    ///
    /// # Why the budget, and not the cursor's deadline
    ///
    /// Because every engine of a core compares its allowance at guest
    /// instruction boundaries, and nothing else is common to them. An
    /// interpreter that publishes its position at each fetch and a translated
    /// block that never fetches cross a cached deadline at different grains,
    /// so a device caught up *from the cursor* at a re-read deadline lands on
    /// a different instruction in each — the engines disagree, which the
    /// first attempt at this measured. A lowered allowance stops every engine
    /// on the same instruction, and the event is then delivered where every
    /// round delivers one: at its close, with the runnable standing on it.
    ///
    /// # What it costs
    ///
    /// One relaxed load when no lazily-advanced device was accessed since the
    /// last call, which is every RAM access. Otherwise each device accessed
    /// is asked for its next event, under its slot's leaf lock, and the
    /// arithmetic is done only when that event is not the one last seen.
    ///
    /// This method also takes the view's own lock on that second path. A
    /// core that asks after every access should take the view once per `run`
    /// call instead ([`TickCursor::stops`]) and ask that.
    ///
    /// `now` is the runnable's own position, as it would publish it. The
    /// answer is never below it — an event already behind the runnable ends
    /// the call at the next boundary — and never at or past the end of the
    /// budget, which already stops the core.
    ///
    /// `None`, always, outside a scheduled `run` call, for a runnable that
    /// did not call [`TickCursor::stop_at_new_events`], and under
    /// [`ThreadingMode::Accel`], whose round delivers a device's events at
    /// its end.
    #[inline]
    pub fn settle(&self, now: u64) -> Option<u64> {
        if self.inner.touched.load(AtomicOrdering::Relaxed) == 0 {
            return None;
        }
        self.stops()?.settle(now)
    }

    /// What [`TickCursor::settle`] answers from, for the `run` call under
    /// way: a core takes it once at the top of the call and asks it after
    /// each access, which saves the lock and the reference count
    /// [`TickCursor::settle`] pays to find it every time.
    ///
    /// `None` exactly where `settle` answers `None` always: outside a
    /// scheduled `run` call, for a runnable that did not call
    /// [`TickCursor::stop_at_new_events`], and under
    /// [`ThreadingMode::Accel`]. It belongs to the one call it was taken
    /// in; kept past it, it answers for a round that is over.
    #[must_use]
    pub fn stops(&self) -> Option<Stops> {
        // Cloned out, as everywhere: the view's lock is a leaf and so is
        // each slot's.
        let view = self.inner.stop_view.lock().clone()?;
        Some(Stops {
            touched: Arc::clone(&self.inner.touched),
            view,
            turns: Arc::clone(&self.inner.turns),
            coupled: self.slice() != 0,
        })
    }

    /// Ask for this runnable to be **coupled** to the others on its machine
    /// that ask the same: an input one of them changes reaches another at
    /// the instant it changed, and not at whichever end of a scheduling
    /// round the order of their turns happens to put it.
    ///
    /// # What it is for
    ///
    /// The deterministic round runs each runnable once, one after another,
    /// each from its own position to the round's target. So when processor A
    /// raises an interrupt line of processor B a third of the way through a
    /// round, B either has not run yet — and finds the line raised from the
    /// first instruction of *its* turn, a third of a round **before** A
    /// raised it — or has already run to the round's end and finds it there,
    /// two thirds of a round **late**. Which of the two depends on whose
    /// turn came first, and that alternates. A round is a millisecond by
    /// default; on the hardware the line is seen within a few cycles.
    /// Firmware built on two cores handing work to each other — an
    /// inter-core FIFO, a `SEV` after an unlock, a lock holder waking a
    /// waiter — measures every hand-off.
    ///
    /// # What a coupled runnable gets
    ///
    /// Four rules, all in the deterministic round and nowhere else:
    ///
    /// 1. **An input changed by another runnable's turn is held back** until
    ///    the round closes ([`TickCursor::hold_input`]), when this runnable
    ///    has not had its turn yet — and the runnable that changed it is
    ///    told to **end its turn at that instruction**, which ends the round
    ///    there. This one then executes up to that instant without the
    ///    change, and finds it at the first instruction after: where the
    ///    hardware would have shown it.
    /// 2. **A runnable that is asleep takes its turn last**
    ///    ([`Runnable::parked`]). It does nothing until an input changes, so
    ///    with rule 1 every change reaches it at its own instant, whoever
    ///    made it; and a sleeper's own next wake-up — a core timer — bounds
    ///    the round, so it is asleep for the whole of any round it was
    ///    asleep at the top of.
    /// 3. **A runnable that goes to sleep while another coupled, awake one
    ///    is still waiting for its turn ends the round there**
    ///    ([`Stops::park`]). Otherwise it would sleep on to the round's
    ///    target, ahead of the runnable that is about to wake it.
    /// 4. **While two coupled runnables on one crystal are both awake, a
    ///    round is at most `slice` of this runnable's ticks.** Two
    ///    processors both executing cannot be given each other's signals
    ///    exactly without running them in lock-step — and they see each
    ///    other's *memory* too, which no input rule reaches — so their
    ///    turns are interleaved finely enough instead: a hand-off from the
    ///    one that ran second to the one that ran first is at most a slice
    ///    late, and one the other way is exact by rule 1.
    ///
    /// `release` is called, with no lock of the scheduler's held, when the
    /// round closes after this runnable held something back: it makes the
    /// held inputs visible.
    ///
    /// # What it costs
    ///
    /// A round for every hand-off, and the rounds rule 4 adds while two
    /// coupled processors are both awake. Nothing while all but one are
    /// asleep and nobody signals, which is most of most firmware's life.
    ///
    /// Opt-in, asked at realize like [`TickCursor::stop_at_new_events`], and
    /// a machine none of whose runnables asks is scheduled exactly as it
    /// was. A `slice` of zero asks for nothing.
    /// [`ThreadingMode::Parallel`] ignores it: its runnables are in flight
    /// together, and what one does to another's inputs lands when the host
    /// says.
    pub fn couple(&self, slice: u64, release: Arc<dyn Fn() + Send + Sync>) {
        *self.inner.release.lock() = Some(Release(release));
        self.inner.slice.store(slice, AtomicOrdering::Relaxed);
    }

    /// The slice this runnable asked to be coupled at, or zero.
    fn slice(&self) -> u64 {
        self.inner.slice.load(AtomicOrdering::Relaxed)
    }

    /// Whether this runnable asked to be coupled ([`TickCursor::couple`]).
    #[must_use]
    pub fn is_coupled(&self) -> bool {
        self.slice() != 0
    }

    /// Whether an input of this runnable that is changing **now** must be
    /// held back rather than shown to it: asked by the runnable's own input
    /// pins, from whatever is driving them, before they apply a change.
    ///
    /// `true` only for a coupled runnable ([`TickCursor::couple`]) that is
    /// waiting for its turn in a deterministic round, which means the change
    /// comes out of another runnable's turn, at an instant this one has not
    /// executed up to. The caller keeps the change aside and applies it when
    /// its `release` is called, at the round's close. The first such change
    /// of a round also tells the runnable that made it to end its turn, so
    /// the close comes at the instant of the change.
    ///
    /// `wakes` says whether the change could end this runnable's sleep —
    /// the caller's own judgement, from what it told [`Runnable::parked`]
    /// it would wake on. A change that cannot, to a runnable that is asleep
    /// for this round, is held back **without** ending anybody's turn: the
    /// sleeper executes nothing until something does wake it, that
    /// something ends the round, and every held input is let go together
    /// there — so the sleeper wakes to exactly the inputs it would have
    /// had. An interrupt line a core has not enabled is the case: on a
    /// board that wires each peripheral's interrupt to both cores, the core
    /// that does not handle it sees every one rise and fall, and a round
    /// for each would be most of what the board spent its time on. For a
    /// runnable that is awake `wakes` is not consulted: it is executing,
    /// and any input is one it may look at.
    ///
    /// `false` — apply it now — everywhere else: outside a round, in this
    /// runnable's own turn or after it, and when the runnable that is
    /// executing cannot be told to stop (it took no stop view), in which
    /// case the change lands as it always did.
    ///
    /// One relaxed load when the answer is `false` for the first reason,
    /// which is every input of every runnable on a machine that couples
    /// nothing.
    #[inline]
    #[must_use]
    pub fn hold_input(&self, wakes: bool) -> bool {
        if !self.inner.waiting.load(AtomicOrdering::Relaxed) {
            return false;
        }
        self.hold_waiting(wakes)
    }

    /// The rest of [`TickCursor::hold_input`], for a runnable that is
    /// waiting for its turn.
    #[cold]
    fn hold_waiting(&self, wakes: bool) -> bool {
        let inner = &*self.inner;
        let turns = &*inner.turns;
        // Loads and stores throughout, as `LazySlot::touch` and for its
        // reason: only the deterministic round sets `waiting`, and it runs
        // one runnable at a time.
        if !turns.yielded.load(AtomicOrdering::Relaxed) {
            if !turns.can_yield.load(AtomicOrdering::Relaxed) {
                return false;
            }
            if !wakes && inner.asleep.load(AtomicOrdering::Relaxed) {
                inner.holding.store(true, AtomicOrdering::Relaxed);
                turns.held.store(true, AtomicOrdering::Relaxed);
                return true;
            }
            turns.yielded.store(true, AtomicOrdering::Relaxed);
            turns.yield_now.store(true, AtomicOrdering::Relaxed);
            let mark = inner.touched.load(AtomicOrdering::Relaxed);
            inner
                .touched
                .store(mark | YIELD_TOUCH, AtomicOrdering::Relaxed);
        }
        inner.holding.store(true, AtomicOrdering::Relaxed);
        turns.held.store(true, AtomicOrdering::Relaxed);
        true
    }

    /// Tell this runnable, which is executing, to end its turn at its next
    /// look at its stops ([`LazyHandle::yield_executing`]). The same request
    /// [`TickCursor::hold_input`] makes of a signaller, without the
    /// coupling: whether it can be made is `can_yield`, which the
    /// deterministic round sets for every turn that has a stop view.
    fn yield_turn(&self) -> bool {
        let inner = &*self.inner;
        let turns = &*inner.turns;
        // Loads and stores, as in `hold_waiting` and for its reason: only
        // the deterministic round sets `can_yield`, one runnable at a time.
        if !turns.can_yield.load(AtomicOrdering::Relaxed) {
            return false;
        }
        turns.yield_now.store(true, AtomicOrdering::Relaxed);
        let mark = inner.touched.load(AtomicOrdering::Relaxed);
        inner
            .touched
            .store(mark | YIELD_TOUCH, AtomicOrdering::Relaxed);
        true
    }

    /// End **this runnable's own turn** at `now`, the tick it has just
    /// finished an instruction on: the round closes at that instant, as it
    /// does at a stop [`TickCursor::settle`] hands out.
    ///
    /// For a core that has to hand control back to whoever drives the
    /// machine at one particular instruction and cannot say so through its
    /// return value, because [`Runnable::run`] reports only what was
    /// consumed: a core whose memory-access observer asked it to stop
    /// ([`Device::take_access_stop`](crate::device::Device::take_access_stop))
    /// is the case. The core calls this at the instruction boundary, stops
    /// executing, and reports the ticks up to `now` as consumed, carrying
    /// any overrun as it does for the end of a budget. Every runnable still
    /// to take its turn then executes up to that instant and no further,
    /// and the machine's boundary work happens there — what
    /// [`TurnEnder::end_executing`] does for a request filed from outside
    /// the runnable, asked by the runnable itself and without waiting for
    /// its next access.
    ///
    /// `now` is the runnable's own position, as it would publish it
    /// ([`TickCursor::settle`]'s `now`).
    ///
    /// Returns whether the round was told to end there. `false` — outside a
    /// deterministic round's `run` call, and for a runnable that did not
    /// call [`TickCursor::stop_at_new_events`] and so has no stop view to
    /// end a turn with — means the round ends where it was planned to: the core still returns
    /// short, the runnables after it run the round out, and the core makes
    /// up what it did not execute in the rounds that follow, as one that
    /// returned short for a raised [`ExitFlag`] does. `true` at or past the
    /// end of the budget ends the round where it was ending anyway.
    ///
    /// Costs nothing until it is called: a core calls it once, on the cold
    /// path it stops on. It takes the stop view's leaf locks, so a caller
    /// holds no [leaf](crate::sync::LockRank::LEAF) of its own across it —
    /// the rule [`TickCursor::stops`] already sets.
    #[cold]
    pub fn end_turn(&self, now: u64) -> bool {
        if !self.yield_turn() {
            return false;
        }
        // The request is taken at a look at the stops; make that look here,
        // so the turn ends on this instruction and not at the core's next
        // access.
        if let Some(stops) = self.stops() {
            let _ = stops.settle_touched(now);
        }
        true
    }

    /// End **this runnable's own turn** at `now`, the tick of an instruction
    /// it has **not executed**: [`TickCursor::end_turn`], for a core that
    /// stops *before* an instruction instead of after one — a core whose
    /// memory-access observer refused an access and that abandoned the
    /// instruction
    /// ([`ExitReason::WATCH_BEFORE`](crate::exec::ExitReason::WATCH_BEFORE)).
    ///
    /// The one difference is the turn that has consumed nothing. `end_turn`
    /// never ends a turn on the tick its call began on — the instruction it
    /// is called after has always moved the runnable on, and a round of no
    /// length is not something any other request may cause. A refused
    /// instruction may well be the first of the call, and the round has to
    /// close *there*: left to run out, every other runnable would execute
    /// on past an instruction the stopped core is still standing on, and a
    /// debugger stepping a tick at a time would find its core a tick behind
    /// the clock and owed two instructions by the step after. So this ends
    /// the turn at `now` exactly, and a round that ends where it began is
    /// what the caller asked for: nothing executes after it, virtual time
    /// does not move, and the machine hands the stop out
    /// ([`Machine::take_access_stops`](crate::machine::Machine::take_access_stops)).
    ///
    /// `now` is the runnable's own position — the boundary before the
    /// abandoned instruction. The core executes nothing more in the call
    /// and reports the ticks up to `now`, which may be none.
    ///
    /// Returns what [`TickCursor::end_turn`] returns, on the same
    /// conditions, and costs what it costs. A runnable that had already
    /// taken its turn in the round stands where the round was planned to
    /// end, as it does there.
    #[cold]
    pub fn end_turn_before(&self, now: u64) -> bool {
        if !self.yield_turn() {
            return false;
        }
        self.inner
            .turns
            .yield_exact
            .store(true, AtomicOrdering::Relaxed);
        if let Some(stops) = self.stops() {
            let _ = stops.settle_touched(now);
        }
        true
    }

    /// [`TickCursor::yield_turn`], for a clock change this runnable has just
    /// asked for ([`ClockControl::ending_turns`]): the instant its turn ends
    /// at is also the one the change is applied at.
    fn yield_for_clock(&self) {
        if self.yield_turn() {
            self.inner
                .turns
                .clock_asked
                .store(true, AtomicOrdering::Relaxed);
        }
    }

    /// Whether this runnable asked for [`TickCursor::settle`] to answer.
    fn wants_stops(&self) -> bool {
        self.inner.stops.load(AtomicOrdering::Relaxed)
    }

    /// Install the stop view for one `run` call, with nothing touched and no
    /// stop set.
    fn open_stops(&self, view: Option<Arc<StopView>>) {
        self.inner.touched.store(0, AtomicOrdering::Relaxed);
        *self.inner.stop_view.lock() = view;
    }

    /// Drop the stop view, and return the tick the runnable was told to stop
    /// at during the call, if it was told one.
    ///
    /// The view comes back too, for the scheduler to fill again next turn.
    fn close_stops(&self) -> (Option<u64>, Option<Arc<StopView>>) {
        let Some(view) = self.inner.stop_view.lock().take() else {
            return (None, None);
        };
        let stop = match view.stop.load(AtomicOrdering::Relaxed) {
            u64::MAX => None,
            at => Some(at),
        };
        (stop, Some(view))
    }

    /// Where this runnable stands in `lazy`'s clock domain when its own tick
    /// counter reads `ticks` — **without moving the device**.
    ///
    /// The read path for a register whose value is a pure function of time: a
    /// free-running counter such as RISC-V's `mtime`, which is what a hart's
    /// `time` CSR and a load of the CLINT's `MTIME` both return. Reading one at
    /// the reader's own position changes nothing and cannot show the reader
    /// anything from another runnable's future, so it needs none of the care a
    /// live *catch-up* needs — which is why it is available to every runnable,
    /// including two that share a crystal, where the scheduler gives out no
    /// live view at all (`Scheduler::arm_live_cursors`, *Not on a shared
    /// crystal*).
    ///
    /// What it deliberately does not do is advance the device. A comparator
    /// still fires at the device's own event, delivered where the scheduler
    /// delivers it, and never because somebody read the counter early.
    ///
    /// The answer is exact integer arithmetic through the oscillator forest
    /// (`ROADMAP.md` §4.2): within one crystal it is the forest's own tick
    /// count at the runnable's position, remainder and all; across two it is
    /// the nominal ratio of the two declared frequencies, bounded by where the
    /// device's crystal will stand when the round closes, so that a reader's
    /// last value in one round is never above its first in the next.
    ///
    /// `None` outside a `run` call, and for a device that did not ask to be
    /// read this way ([`LazyHandle::read_at_readers`]) or whose crystal
    /// another runnable drives — each of which the caller answers from where
    /// the device stands instead, which is what every read did before this
    /// existed.
    #[must_use]
    pub fn tick_in(&self, lazy: LazyId, ticks: u64) -> Option<u64> {
        let view = self.inner.view.lock().clone()?;
        let line = view.line(lazy.index())?;
        Some(line.at(ticks.saturating_sub(view.base_cursor)))
    }

    /// Install or drop the read view for one `run` call.
    /// Returns the view it replaced.
    fn set_view(&self, view: Option<Arc<ReadView>>) -> Option<Arc<ReadView>> {
        let old = ::core::mem::replace(&mut *self.inner.view.lock(), view);
        // Written only while the runnable is not executing, as the view is.
        let views = self.inner.views.load(AtomicOrdering::Relaxed);
        self.inner
            .views
            .store(views.wrapping_add(1), AtomicOrdering::Relaxed);
        old
    }

    /// `lazy`'s line in the read view installed now, with what
    /// [`TickCursor::tick_in`] measures it from and the count that says
    /// which view it came out of.
    fn line_in(&self, lazy: LazyId) -> Option<ReaderLine> {
        let view = self.inner.view.lock().clone()?;
        let line = view.line(lazy.index())?;
        Some(ReaderLine {
            cursor: self.clone(),
            views: self.inner.views.load(AtomicOrdering::Relaxed),
            base_cursor: view.base_cursor,
            line,
        })
    }

    /// Where the forest stood in this runnable's own domain when the current
    /// `run` call began: the tick count every live position and every read
    /// view of this call is measured from.
    ///
    /// # Why a core would need to be told
    ///
    /// What [`TickCursor::set`] publishes is compared against this number —
    /// `published − anchor` is how far into the call the runnable has got, and
    /// a core carrying cycle debt publishes ahead of it by exactly the debt.
    /// A core whose own cycle counter *is* the forest's count plus its debt,
    /// by construction — every bus access charged, nothing else — can publish
    /// that counter and never look here.
    ///
    /// A core whose counter is architectural cannot, and x86 is one: its only
    /// cycle counter is the time-stamp counter, which a guest overwrites with
    /// `WRMSR` (*Intel SDM* volume 3 §17.17.3), a hypervisor hand-over
    /// replaces wholesale, and which stops while `HLT` consumes a budget that
    /// the forest still counts. Published raw, one `WRMSR` would carry every
    /// lazily advanced device a guest's worth of arbitrary time into the
    /// future — a live position is not capped at the round — and one `HLT`
    /// would leave the core behind its own domain for the rest of the run.
    /// Such a core reads this at the top of each `run` call, adds the debt it
    /// carries, and publishes that plus what it has charged since: the
    /// scheduler's own accounting, re-anchored every call, which no guest
    /// write can reach.
    ///
    /// Zero outside a scheduled `run` call, and before the first.
    #[must_use]
    pub fn anchor(&self) -> u64 {
        self.inner.anchor.load(AtomicOrdering::Relaxed)
    }

    /// Record where this runnable's domain stands, immediately before a `run`
    /// call. Written only while the runnable is not executing.
    fn set_anchor(&self, ticks: u64) {
        self.inner.anchor.store(ticks, AtomicOrdering::Relaxed);
    }

    /// Whether `other` is this very cursor rather than another with the same
    /// reading.
    fn is_same(&self, other: &TickCursor) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// The requester id this cursor's runnable was bound to, or zero.
    fn requester(&self) -> u32 {
        self.inner.requester.load(AtomicOrdering::Relaxed)
    }

    /// Point the cursor at the devices it should keep in step, and recompute
    /// the first tick at which one of them has something to do.
    fn watch(&self, slots: Option<Arc<[Arc<LazySlot>]>>) {
        let mut next = u64::MAX;
        if let Some(slots) = &slots {
            let now = self.get();
            for slot in slots.iter() {
                if let Some(at) = slot.cursor_deadline(now) {
                    next = next.min(at.max(now));
                }
            }
        }
        self.watch_until(slots, next);
    }

    /// [`TickCursor::watch`] by a caller that has already asked every slot
    /// for its deadline and found the first of them to be `next`
    /// (`u64::MAX` for none).
    fn watch_until(&self, slots: Option<Arc<[Arc<LazySlot>]>>, next: u64) {
        // Nothing waits on a runnable across a change of what it watches:
        // arming and disarming a slot both end its being caught up, and this
        // is called beside one or the other. Said to the old list, before it
        // goes, in case one was missed.
        self.end_quiet();
        *self.inner.slots.lock() = slots;
        self.inner.event.store(next, AtomicOrdering::Relaxed);
        self.join_deadlines();
    }
}

/// A lazy slot's view of the runnable that is executing right now.
///
/// Armed by the scheduler immediately before a `run` call and disarmed after
/// it, so it exists only while there is a live position to convert. How the
/// conversion is done depends on the two domains' topology and on nothing else,
/// which is `ROADMAP.md` §4.2's whole point -- see [`Ratio`].
#[derive(Debug, Clone)]
struct Live {
    cursor: TickCursor,
    /// A runnable tick at which this slot's domain stood exactly on one of
    /// its own edges: the run call's first, or the last before it at which
    /// the slot's phase was zero ([`Scheduler::live_edge`]).
    ///
    /// Not simply the call's first tick. A round may begin between two of
    /// the slot's edges, and a view counted from the floor there drops that
    /// fraction for the whole round: the runnable read up to a slot tick
    /// short, and a device that aligns to its own clock edges — the APB
    /// bridge's wait, a timer's lazy catch-up — answered by where *rounds*
    /// started, which every other device on the board moves (rsemu#219).
    /// Anchoring on an edge keeps the view exact without a remainder in the
    /// conversion, which runs on every bus access.
    base_cursor: u64,
    /// This slot's domain position at that same instant: a whole tick, with
    /// nothing dropped.
    base_tick: u64,
    /// How the runnable's ticks convert into this slot's.
    ratio: Ratio,
}

/// How a runnable's ticks convert into a lazily-advanced slot's ticks:
/// `num` of this slot's per `den` of the runnable's, reduced.
///
/// **One shape for both of `ROADMAP.md` §4.2's two physical situations**, and
/// that is a claim about the arithmetic rather than about the physics. The
/// situations stay different — which one applies is decided by the machine's
/// topology and never by a preference — but they differ in *where the two
/// numbers come from and what error they carry*, not in what is done with them:
///
/// * **Within one oscillator's tree** the pair is the two domains'
///   units-per-tick, so `12/4` on a NES becomes `3/1` and the PPU advances
///   exactly three dots per 6502 cycle, forever. Exact by construction and
///   guest-visible; games depend on it absolutely.
/// * **Across two crystals** the pair is built from the domains' declared
///   rational frequencies. §4.2's cross-tree rule, stated there as *reciprocal
///   multiply plus a per-root residual*: the error is bounded below one of this
///   slot's ticks and does not accumulate, because [`Live::base_tick`] is
///   re-anchored from the forest — which carries the residual — at the top of
///   every round, and the conversion is recomputed from that anchor rather than
///   carried forward.
///
/// [`Scheduler::ratio_for`] is where the distinction lives, and it is the only
/// place that needs it. Keeping it in *this* type as a tagged enum cost the
/// NES 0.9% of a frame in a branch inside `LazySlot::sync`, which runs on every
/// bus access — for a discriminant nothing downstream reads.
///
/// Declining the cross-tree conversion altogether is not the conservative
/// choice it looks like. A `mtime` that only moves at a quantum boundary is a
/// whole quantum of error — ten thousand ticks on `riscv-virt` — where this is
/// less than one, and unlike this one it is not physically justified: no
/// crystal's tolerance makes a counter stand still for a millisecond and then
/// jump. Exactness is meaningless across cans; resolution is not.
#[derive(Debug, Clone, Copy)]
struct Ratio {
    /// Slot ticks per `den` runnable ticks.
    num: u64,
    /// Runnable ticks per `num` slot ticks. Never zero.
    den: u64,
}

impl Ratio {
    /// `elapsed` runnable ticks as this slot's, rounded down.
    ///
    /// `u64` and saturating, which is what this arithmetic has always been.
    /// Two reasons rather than one, because the second is what makes the first
    /// safe:
    ///
    /// * It runs on the **bus access path** — `LazySlot::sync` is 14% of a NES
    ///   frame, called nine and a half million times in twenty of them. A
    ///   `checked_mul` with an outlined cold arm measured *nine instructions a
    ///   call* worse than this, presumably in spills around the call it can no
    ///   longer prove is never made: +0.9% of a frame for an arm that never
    ///   runs.
    /// * The product **cannot overflow on a real machine**: `elapsed` is what
    ///   the runnable has published since the round began, so it is bounded by
    ///   the round's budget and therefore by
    ///   [`SchedulerConfig::max_ticks_per_quantum`], and `num` is reduced. A
    ///   machine that arranged otherwise gets a clamped tick rather than a
    ///   wrapped one, which is the same last resort the intra-tree conversion
    ///   has always had.
    #[inline]
    fn forward(self, elapsed: u64) -> u64 {
        elapsed.saturating_mul(self.num) / self.den
    }

    /// `ahead` slot ticks as the runnable's, rounded **up**: the runnable tick
    /// that *reaches* the slot's is the first one whose converted position is
    /// at or past it.
    fn backward(self, ahead: u64) -> u64 {
        match ahead.checked_mul(self.den) {
            Some(scaled) => scaled.div_ceil(self.num),
            None => {
                let scaled =
                    (u128::from(ahead) * u128::from(self.den)).div_ceil(u128::from(self.num));
                u64::try_from(scaled).unwrap_or(u64::MAX)
            }
        }
    }
}

impl Live {
    /// Where a view of a runnable standing at its tick `cursor_at` counts
    /// from, when the slot reads `tick` whole ticks and `rem_units` of its
    /// tree's units past them, with `per` units a slot tick:
    /// `(runnable tick, slot tick)` at the last of the slot's edges at or
    /// before the runnable's position.
    ///
    /// One always lies within `den` runnable ticks back: in reduced units the
    /// slot's phase after `e` runnable ticks is `rem + e·num` mod `den`, and
    /// `num` is invertible modulo `den` because the ratio is reduced, so
    /// `e ≡ −rem·num⁻¹` has a solution in `(−den, 0]`. From an edge `k` ticks
    /// back, at slot tick `t₀ = tick − (k·num − rem)/den` (an exact
    /// quotient), `t₀ + ⌊(e + k)·num / den⌋ = tick + ⌊(e·num + rem) / den⌋`
    /// for every `e ≥ 0`: the forest's own count, with nothing dropped and
    /// nothing added on the bus access path.
    ///
    /// The phase in reduced units: with `per = g × den`,
    /// `⌊(r + e·g·num) / (g·den)⌋ = ⌊(⌊r / g⌋ + e·num) / den⌋` for whole `e`,
    /// so dropping the part of `rem_units` below `g` loses nothing.
    ///
    /// `None` when the view counts from where it stands — the slot is on an
    /// edge, or there is no phase to keep — and when an edge cannot be placed
    /// (one before the runnable's first tick, which an aligned boot never
    /// has; the view then rounds down as it did before this existed).
    fn edge(
        cursor_at: u64,
        tick: u64,
        rem_units: u64,
        per: u64,
        ratio: Ratio,
    ) -> Option<(u64, u64)> {
        let (num, den) = (ratio.num, ratio.den);
        // `per` is `g × den` by construction ([`Scheduler::ratio_for`]); a
        // table out of step with the forest keeps the floor rather than guess.
        if den <= 1 || rem_units == 0 || per == 0 || num == 0 || !per.is_multiple_of(den) {
            return None;
        }
        let g = per / den;
        let rem = rem_units / g;
        if rem == 0 || rem >= den {
            return None;
        }
        // `k = rem · num⁻¹ mod den`: how many runnable ticks back the edge
        // is. With `num ≡ 1` — a slot an integer factor slower, an APB clock
        // under its AHB, or a Master System's VDP at 3/2 of its Z80 — that
        // is `rem` itself, and this runs at every turn on such a board.
        let k = match num % den {
            1 => rem,
            n => {
                let inv = inverse_mod(n, den)?;
                match rem.checked_mul(inv) {
                    Some(p) => p % den,
                    None => {
                        u64::try_from(u128::from(rem) * u128::from(inv) % u128::from(den)).ok()?
                    }
                }
            }
        };
        // `k·num − rem`, a multiple of `den`, in slot ticks.
        let whole = match k.checked_mul(num) {
            Some(p) => (p - rem) / den,
            None => {
                u64::try_from((u128::from(k) * u128::from(num) - u128::from(rem)) / u128::from(den))
                    .ok()?
            }
        };
        Some((cursor_at.checked_sub(k)?, tick.checked_sub(whole)?))
    }

    /// Where this slot's domain stands, given what the runnable has published.
    #[inline]
    fn present(&self) -> u64 {
        let elapsed = self.cursor.get().saturating_sub(self.base_cursor);
        self.base_tick.saturating_add(self.ratio.forward(elapsed))
    }

    /// The runnable tick at which this slot's domain first reads `tick`:
    /// [`Live::present`] inverted and rounded up. A tick at or behind the
    /// view's base is reached at the base.
    fn reach(&self, tick: u64) -> u64 {
        let ahead = tick.saturating_sub(self.base_tick);
        self.base_cursor.saturating_add(self.ratio.backward(ahead))
    }
}

/// `a⁻¹ mod m` for coprime `a` and `m > 1`, by the extended Euclidean
/// algorithm; `None` when they are not coprime.
fn inverse_mod(a: u64, m: u64) -> Option<u64> {
    let (mut r0, mut r1) = (i128::from(m), i128::from(a));
    let (mut t0, mut t1) = (0i128, 1i128);
    while r1 != 0 {
        let q = r0 / r1;
        (r0, r1) = (r1, r0 - q * r1);
        (t0, t1) = (t1, t0 - q * t1);
    }
    if r0 != 1 {
        return None;
    }
    u64::try_from(t0.rem_euclid(i128::from(m))).ok()
}

/// One runnable's position, expressed in one lazily-advanced slot's ticks, for
/// the length of one `run` call: the slot tick is
/// `min(base + (rem + elapsed × num) / den, cap)`, where `elapsed` is how many
/// ticks the runnable has executed since the call began.
///
/// The same shape as [`Live`] with two additions, and each exists to keep one
/// reader's successive values in order across the boundary where the scheduler
/// re-anchors the line at the top of the next round:
///
/// * `rem` carries the remainder the anchor's floor dropped. Within one crystal
///   the line is then exactly the forest's own count at the runnable's
///   position ([`ClockForest::tick_line`]), so the next round's anchor — the
///   same function, one round on — can never land below a value this one
///   produced. ([`Live`] gets the same exactness by anchoring on one of the
///   slot's edges instead, which keeps the remainder off the bus access
///   path.)
/// * `cap` bounds a line across two crystals, where there is no exact
///   relationship to preserve: nothing a reader sees this round exceeds where
///   the slot's crystal will stand when the round closes, and that is where
///   the next round's line starts. Without it a reader that ran a few cycles
///   past its budget — every core finishes the instruction it is in — could
///   see a value in one round a tick above its first in the next.
#[derive(Debug, Clone, Copy)]
struct ReadLine {
    base: u64,
    /// `< den`.
    rem: u64,
    num: u64,
    /// Never zero.
    den: u64,
    cap: u64,
}

impl ReadLine {
    /// A line that does not move: the slot is gated, or stands on its own
    /// ahead of the reader.
    const fn flat(at: u64) -> ReadLine {
        ReadLine {
            base: at,
            rem: 0,
            num: 0,
            den: 1,
            cap: at,
        }
    }

    /// The slot tick `elapsed` runnable ticks along the line.
    ///
    /// Per transfer on a timed bus. Use a single word for the common
    /// case and the full product when the scaled distance needs it.
    #[inline]
    fn at(self, elapsed: u64) -> u64 {
        let whole = match elapsed
            .checked_mul(self.num)
            .and_then(|n| n.checked_add(self.rem))
        {
            Some(scaled) => scaled / self.den,
            None => {
                let scaled = u128::from(self.rem) + u128::from(elapsed) * u128::from(self.num);
                u64::try_from(scaled / u128::from(self.den)).unwrap_or(u64::MAX)
            }
        };
        self.base.saturating_add(whole).min(self.cap)
    }
}

impl ReadLine {
    /// How many runnable ticks along the line the slot first reads `tick` —
    /// [`ReadLine::at`] inverted and rounded **up**: the runnable tick that
    /// *reaches* a slot tick is the first one whose position is at or past
    /// it, which is the rounding [`Ratio::backward`] has always applied to a
    /// live view's deadline.
    ///
    /// `None` for a line that never gets there: one that does not move, or a
    /// tick past where the slot's crystal will stand when the round closes.
    fn reach(self, tick: u64) -> Option<u64> {
        if self.num == 0 || tick > self.cap {
            return None;
        }
        let ahead = tick.saturating_sub(self.base);
        if let Some(scaled) = ahead.checked_mul(self.den) {
            return Some(scaled.saturating_sub(self.rem).div_ceil(self.num));
        }
        let ahead = u128::from(ahead);
        let need = (ahead * u128::from(self.den)).saturating_sub(u128::from(self.rem));
        Some(u64::try_from(need.div_ceil(u128::from(self.num))).unwrap_or(u64::MAX))
    }
}

/// A runnable's turn as [`Scheduler::turn_line`] places a device against it.
#[derive(Debug, Clone, Copy)]
struct TurnLines {
    index: usize,
    target: GlobalTime,
    /// The runnable's crystal, its position in that crystal's units, and its
    /// units per tick.
    osc: OscillatorId,
    here: u64,
    mul: u64,
}

/// What turns a lazily-advanced device's event tick into the tick a runnable
/// has to stop at, for the length of one `run` call: the same lines a
/// [`ReadView`] carries — the runnable's own position expressed in each
/// slot's ticks — built for every slot and read backwards
/// ([`ReadLine::reach`]). See [`TickCursor::settle`].
///
/// Anchored at the runnable's own position rather than at a live view, so it
/// exists on a crystal two runnables share, where the scheduler arms no live
/// view at all.
#[derive(Debug)]
struct StopView {
    /// The runnable's tick counter the lines are measured from.
    base_cursor: u64,
    /// The runnable's tick counter at the end of its budget. A stop at or
    /// past it is no stop: the budget already ends the call there.
    limit: u64,
    /// The machine's lazy slots, in registration order.
    slots: Arc<[Arc<LazySlot>]>,
    /// As [`ReadView`]'s.
    here: u64,
    mul: u64,
    /// Per slot, its line: an index into `srcs`, [`NO_LINE`] where the
    /// forest cannot place the runnable in the slot's domain.
    lines: Vec<u16>,
    /// What those lines are drawn from, one per clock domain.
    srcs: Vec<LineSrc>,
    /// Per slot, the event tick last converted, or `u64::MAX` for none yet.
    /// A device polled in a loop is touched thousands of times a round and
    /// its next event moves in almost none of them; an event that has not
    /// moved has already had its say.
    seen: Vec<AtomicU64>,
    /// The lowest tick the runnable has been told to stop at during this
    /// `run` call, or `u64::MAX` for none.
    stop: AtomicU64,
}

impl StopView {
    /// The tick a turn told to end *now* stops at: `now`, but never the
    /// tick the call began on — a turn that consumed nothing would end a
    /// round of no length, which a caller cannot tell from a machine that
    /// has stopped — and `u64::MAX`, no stop, at or past the budget's end.
    fn here(&self, now: u64) -> u64 {
        let at = now.max(self.base_cursor.saturating_add(1));
        if at < self.limit { at } else { u64::MAX }
    }

    /// The tick a turn told to end *before the instruction at* `now` stops
    /// at: `now` itself, the tick the call began on included
    /// ([`TickCursor::end_turn_before`]), and `u64::MAX` at or past the
    /// budget's end.
    fn exactly(&self, now: u64) -> u64 {
        let at = now.max(self.base_cursor);
        if at < self.limit { at } else { u64::MAX }
    }

    /// Look at one touched slot: lower `stop` to where its next event falls
    /// in the runnable's ticks, if that is inside the budget.
    fn look(&self, index: usize, now: u64, stop: &mut u64) {
        let Some(slot) = self.slots.get(index) else {
            return;
        };
        // Read through the slot's gate, so that a device with a
        // [`LazyLink`] knows which event has had its say here and marks
        // itself only when it has another one ([`LazyLink::settle`]).
        let event = slot.next_event_seen().unwrap_or(u64::MAX);
        let Some(seen) = self.seen.get(index) else {
            return;
        };
        // The line is fixed for this turn. Drawing it can cost two divisions
        // and is only useful when this slot has a different event to place.
        if event == seen.load(AtomicOrdering::Relaxed) {
            return;
        }
        let Some(line) = line_of(&self.lines, &self.srcs, index, self.here, self.mul) else {
            return;
        };
        seen.store(event, AtomicOrdering::Relaxed);
        let Some(elapsed) = line.reach(event) else {
            return;
        };
        let at = self.base_cursor.saturating_add(elapsed).max(now);
        if at < self.limit {
            *stop = (*stop).min(at);
        }
    }
}

/// One `run` call's answer to *did that access move where I have to stop?* —
/// [`TickCursor::settle`] for a core that asks after every access, taken once
/// per call with [`TickCursor::stops`].
#[derive(Debug, Clone)]
pub struct Stops {
    /// The machine's touch mark, beside the view so that the common answer
    /// is two loads away.
    touched: Arc<AtomicU64>,
    view: Arc<StopView>,
    /// The round's turn-taking state ([`TickCursor::couple`]).
    turns: Arc<Turns>,
    /// Whether this runnable is coupled.
    coupled: bool,
}

impl Stops {
    /// As [`TickCursor::settle`]: the tick to stop at, in the runnable's own
    /// ticks, if a device accessed since the last call now has an event
    /// inside the budget that is earlier than any stop already given.
    #[inline]
    pub fn settle(&self, now: u64) -> Option<u64> {
        if !self.touched() {
            return None;
        }
        self.settle_touched(now)
    }

    /// Whether any lazily-advanced device has been accessed since the last
    /// [`Stops::settle_touched`] — the whole of [`Stops::settle`]'s common
    /// path, for a core that would rather not work out its position until it
    /// knows the answer is wanted.
    #[inline]
    #[must_use]
    pub fn touched(&self) -> bool {
        self.touched.load(AtomicOrdering::Relaxed) != 0
    }

    /// The slow half of [`Stops::settle`]: some device was accessed. `now`
    /// and the answer are as there.
    #[cold]
    pub fn settle_touched(&self, now: u64) -> Option<u64> {
        // Cleared before the devices are read: an access that lands after
        // this is looked at by the next call. One swap, because under the
        // dispatched modes another runnable's access may set a bit in this
        // mark at any moment ([`TouchBoard`]), and a load and a store would
        // drop it.
        let mut touched = self.touched.swap(0, AtomicOrdering::Relaxed);
        let view = &*self.view;
        let before = view.stop.load(AtomicOrdering::Relaxed);
        let mut stop = before;
        if touched & YIELD_TOUCH != 0 {
            touched &= !YIELD_TOUCH;
            // An input of a coupled runnable that has yet to take its turn
            // changed because of something this one did
            // ([`TickCursor::hold_input`]): the round ends here, so that the
            // other executes up to this instant before it is shown the
            // change.
            if self.turns.yield_now.load(AtomicOrdering::Relaxed) {
                self.turns.yield_now.store(false, AtomicOrdering::Relaxed);
                // A turn that ends before an instruction it did not
                // execute may end where it began
                // ([`TickCursor::end_turn_before`]); no other may.
                let at = if self.turns.yield_exact.swap(false, AtomicOrdering::Relaxed) {
                    view.exactly(now)
                } else {
                    view.here(now)
                };
                stop = stop.min(at);
                // The instruction that asked for a clock change ends here,
                // and this is the instant the change belongs to — even when
                // the budget ends inside that instruction and the round
                // closes before it ([`Scheduler::apply_clock_requests`]).
                if self.turns.clock_asked.swap(false, AtomicOrdering::Relaxed) {
                    self.turns
                        .clock_at
                        .store(now.saturating_add(1), AtomicOrdering::Relaxed);
                }
            }
        }
        while touched != 0 {
            let bit = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            if bit < SHARED_TOUCH {
                view.look(bit, now, &mut stop);
            } else {
                // The bit every device past the sixty-second shares.
                for index in SHARED_TOUCH..view.slots.len() {
                    view.look(index, now, &mut stop);
                }
            }
        }
        if stop < before {
            view.stop.store(stop, AtomicOrdering::Relaxed);
            Some(stop)
        } else {
            None
        }
    }

    /// The runnable has just gone to sleep at `now`, in its own ticks:
    /// whether its turn has to end there, and at which tick if so.
    ///
    /// It does when the runnable is coupled ([`TickCursor::couple`]) and
    /// another coupled runnable that was awake when the round began has not
    /// had its turn. That one is the only thing in this round that can wake
    /// this one, and it would do so from an instant this one, sleeping on to
    /// the round's target, had already passed. Ending the round here puts
    /// the sleeper where every later round runs it last
    /// ([`Runnable::parked`]), so the wake reaches it on its own tick.
    ///
    /// The answer is acted on as [`Stops::settle`]'s is: the core lowers its
    /// allowance to it. `None` for a runnable that is not coupled, with one
    /// load for one that is and has nobody waiting.
    #[must_use]
    pub fn park(&self, now: u64) -> Option<u64> {
        if !self.coupled || self.turns.awake_waiting.load(AtomicOrdering::Relaxed) == 0 {
            return None;
        }
        let view = &*self.view;
        let at = view.here(now);
        if at >= view.stop.load(AtomicOrdering::Relaxed) {
            return None;
        }
        view.stop.store(at, AtomicOrdering::Relaxed);
        Some(at)
    }
}

/// The bit a runnable has in a round's idle set, or none past the
/// sixty-fourth (`Scheduler::idle_runnables`).
#[inline]
fn runnable_bit(index: usize) -> u64 {
    if index < 64 { 1 << index } else { 0 }
}

/// The bit a lazily-advanced device has in the machine's touch mark. Every
/// device past the sixty-second shares the last one of them, which costs a
/// board with that many a few needless looks and nothing else.
#[inline]
fn touch_bit(id: LazyId) -> u64 {
    1 << (id.0 as usize).min(SHARED_TOUCH)
}

/// The touch-mark bit every lazily-advanced device past the sixty-second
/// shares.
const SHARED_TOUCH: usize = 62;

/// The touch-mark bit that is no device's: *the running runnable is asked to
/// end its turn here* ([`TickCursor::hold_input`]). In the mark, rather than
/// beside it, so that a core which asks after every access
/// ([`Stops::settle`]) pays nothing for the question it almost never gets.
const YIELD_TOUCH: u64 = 1 << 63;

/// What the runnables of one machine share about the round under way, for
/// the ones that asked to be **coupled** ([`TickCursor::couple`]).
///
/// Derived state, like the touch mark: it means something only inside a
/// deterministic round, every flag is back at rest when the round closes,
/// and none of it is in a snapshot.
#[derive(Debug, Default)]
struct Turns {
    /// The runnable executing now took a stop view, so it can be told to end
    /// its turn ([`Stops::settle`]).
    can_yield: AtomicBool,
    /// It has been told to, and has not yet looked.
    yield_now: AtomicBool,
    /// That request came from [`TickCursor::end_turn_before`]: the turn
    /// ends on the tick it names even if that is the tick it began on.
    yield_exact: AtomicBool,
    /// Some runnable was told to during this round. The round then ends
    /// where that one stopped, and nothing later moves it in again on an
    /// input's account: inputs held after this are let go at the same close.
    yielded: AtomicBool,
    /// How many coupled runnables that were awake when the round began have
    /// not started their turn yet ([`Stops::park`]).
    awake_waiting: AtomicU32,
    /// Some runnable is holding inputs back ([`TickCursor::hold_input`]).
    held: AtomicBool,
    /// The runnable executing now was told to end its turn because it asked
    /// for a clock change ([`TickCursor::yield_for_clock`]), and has not yet
    /// looked.
    clock_asked: AtomicBool,
    /// Where it stood when it looked — its own tick, plus one — or zero for
    /// nowhere: the instant the change it asked for belongs to.
    clock_at: AtomicU64,
}

/// What the scheduler armed for the runnable whose turn it is (see
/// `Scheduler::turn`).
#[derive(Debug, Default)]
struct Turn {
    /// The record below describes the turn under way.
    known: bool,
    /// The armed slots were told the turn's stop view has seen nothing
    /// (`LazySlot::unsee`), as they were armed.
    unseen: bool,
    /// Per lazy slot, whether its live view was armed for this turn.
    armed: Vec<bool>,
}

impl Turn {
    /// Whether slot `index` was armed for the turn under way.
    fn armed(&self, index: usize) -> bool {
        self.armed.get(index).copied().unwrap_or(false)
    }
}

/// What a coupled runnable does when the scheduler lets go of the inputs it
/// held back: a closure, wrapped so that a cursor can still derive `Debug`.
struct Release(Arc<dyn Fn() + Send + Sync>);

impl fmt::Debug for Release {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Release")
    }
}

/// Every line one runnable carries for one `run` call, indexed by [`LazyId`].
#[derive(Debug)]
struct ReadView {
    /// The runnable's tick counter the lines are measured from: the forest's
    /// position for its domain, exactly as [`Scheduler::arm_live_cursors`]
    /// anchors a [`Live`] view, so that a core carrying cycle debt is placed
    /// at the cycles it has really executed.
    base_cursor: u64,
    /// The runnable's position in its crystal's units, and its units per
    /// tick: what a line on that crystal is drawn from.
    here: u64,
    mul: u64,
    /// As [`StopView`]'s.
    lines: Vec<u16>,
    srcs: Vec<LineSrc>,
}

impl ReadView {
    /// Slot `j`'s line, `None` where it has none.
    #[inline]
    fn line(&self, j: usize) -> Option<ReadLine> {
        line_of(&self.lines, &self.srcs, j, self.here, self.mul)
    }
}

/// A view's slot without a line.
const NO_LINE: u16 = u16::MAX;

/// Slot `j`'s line in a view whose slots index `srcs` through `lines`.
#[inline]
fn line_of(lines: &[u16], srcs: &[LineSrc], j: usize, here: u64, mul: u64) -> Option<ReadLine> {
    let k = *lines.get(j)?;
    if k == NO_LINE {
        return None;
    }
    srcs.get(usize::from(k))?.line(here, mul)
}

/// What one slot's line in a view is drawn from, kept rather than drawn:
/// most of a view's lines are never asked for in the `run` call they were
/// built for, and drawing one is two divisions.
#[derive(Debug, Clone, Copy)]
enum LineSrc {
    /// No line ([`Scheduler::read_line`]'s third case, or one the forest
    /// cannot give).
    None,
    /// A line on the runnable's own crystal: the forest's tick count there
    /// as [`ClockForest::tick_line`] draws it.
    Same(TickLines),
    /// A line across two crystals, drawn when the view was built.
    Drawn(ReadLine),
}

impl LineSrc {
    /// The line, for a runnable standing at `here` in its crystal's units
    /// with `mul` of them a tick: exactly what [`Scheduler::read_line`]
    /// returns.
    #[inline]
    fn line(self, here: u64, mul: u64) -> Option<ReadLine> {
        match self {
            LineSrc::None => None,
            LineSrc::Drawn(line) => Some(line),
            LineSrc::Same(lines) => {
                let (base, rem, per) = lines.at(here);
                if per == 0 || mul == 0 {
                    return Some(ReadLine::flat(base));
                }
                Some(ReadLine {
                    base,
                    rem,
                    num: mul,
                    den: per,
                    cap: u64::MAX,
                })
            }
        }
    }
}

/// The touch marks of a round that runs several runnables at once: one per
/// runnable, where the deterministic round has one for the machine.
///
/// The machine's mark is a load and a store, set by whichever device was
/// reached and cleared by the one runnable that is executing when it asks
/// ([`Stops::settle_touched`]). With several executing at once that is two
/// races: a device reached by one runnable is marked over another's mark, and
/// the runnable that asks first clears what the other has not looked at — the
/// runnable whose write *gave* the device its event can find the mark empty,
/// and run on past the event to the round's planned end. So here a device
/// sets its bit in **every** runnable's mark, with an atomic `or`, and each
/// runnable takes its own with a swap: whoever caused an event, every
/// runnable it falls inside the budget of hears of it, and each decides for
/// itself from its own stop view.
///
/// A fixed number of marks, so that a device reaches them without a lock: a
/// runnable past the last shares the last, which can cost it a look it did
/// not need or let another take one it did — a stop missed, which is an
/// event delivered at the round's close, as it was before any of this.
#[derive(Debug)]
struct TouchBoard {
    marks: [Arc<AtomicU64>; TOUCH_MARKS],
    /// How many of `marks` belong to a runnable.
    used: AtomicUsize,
}

/// How many runnables have a touch mark of their own ([`TouchBoard`]).
const TOUCH_MARKS: usize = 16;

impl TouchBoard {
    fn new() -> TouchBoard {
        TouchBoard {
            marks: ::core::array::from_fn(|_| Arc::new(AtomicU64::new(0))),
            used: AtomicUsize::new(0),
        }
    }

    /// The mark for the runnable registered `index`th.
    fn enlist(&self, index: usize) -> Arc<AtomicU64> {
        let at = index.min(TOUCH_MARKS - 1);
        self.used.fetch_max(at + 1, AtomicOrdering::Relaxed);
        Arc::clone(&self.marks[at])
    }

    /// Set `bit` in every runnable's mark.
    #[inline]
    fn touch(&self, bit: u64) {
        let used = self.used.load(AtomicOrdering::Relaxed);
        for mark in self.marks.iter().take(used) {
            mark.fetch_or(bit, AtomicOrdering::Relaxed);
        }
    }
}

/// Ends the turn of the runnable executing now, at the instruction it is on
/// ([`Scheduler::turn_ender`]).
///
/// [`LazyHandle::yield_executing`] without a lazy slot: the round closes at
/// the instant the runnable stopped on, every runnable still to take its turn
/// executes up to that instant, and the machine's boundary work — a reset
/// request taken there, for one — happens before anything executes past it.
/// The same conditions apply: it does something only inside a deterministic
/// round's `run` call, for a runnable that took a stop view.
#[derive(Debug, Clone)]
pub struct TurnEnder {
    readers: Arc<Readers>,
}

impl TurnEnder {
    /// End the executing runnable's turn at its next look at its stops.
    /// Returns whether a turn was asked to end. Takes no lock but the
    /// readers' leaf.
    pub fn end_executing(&self) -> bool {
        self.readers
            .executing()
            .is_some_and(|cursor| cursor.yield_turn())
    }
}

/// Every runnable's cursor, so a device answering an access can find the
/// runnable that made it by the requester id the access carries.
///
/// Shared by the scheduler and every lazy slot. Filled at registration and
/// never shrunk; a lookup is a scan of a handful of entries under a leaf lock,
/// once per timer read.
#[derive(Debug)]
struct Readers {
    cursors: Mutex<Vec<TickCursor>>,
    /// The index in `cursors` of the runnable inside its `run` call under
    /// [`ThreadingMode::Deterministic`], or [`NOBODY_EXECUTING`]: whose
    /// instruction an input reaching a device now came from
    /// ([`LazyHandle::input_tick`]). Never set by a dispatched round, where
    /// several execute at once and an input does not say whose it is.
    executing: AtomicUsize,
    /// Some device asked for the runnables on its crystal to take their
    /// turn after everyone else's ([`LazyHandle::trail`]). Set at realize
    /// and never cleared, so a machine rebuilt to take a snapshot orders
    /// its turns exactly as the saved one did; one load a round when false.
    trailing: AtomicBool,
}

/// [`Readers::executing`] between `run` calls.
const NOBODY_EXECUTING: usize = usize::MAX;

impl Default for Readers {
    fn default() -> Readers {
        Readers {
            cursors: Mutex::new(Vec::new()),
            executing: AtomicUsize::new(NOBODY_EXECUTING),
            trailing: AtomicBool::new(false),
        }
    }
}

impl Readers {
    /// The cursor of the runnable executing under the deterministic round,
    /// if one is ([`Readers::executing`]). Cloned out, as in
    /// [`Readers::cursor_of`].
    fn executing(&self) -> Option<TickCursor> {
        let index = self.executing.load(AtomicOrdering::Relaxed);
        if index == NOBODY_EXECUTING {
            return None;
        }
        self.cursors.lock().get(index).cloned()
    }

    /// The cursor of the runnable whose `run` call the calling host thread
    /// is inside, if any: the one [`Readers::executing`] names under the
    /// deterministic round, else the one a dispatched round recorded on
    /// this thread ([`TickCursor::on_thread`]). Cloned out, as in
    /// [`Readers::cursor_of`].
    ///
    /// `None` between `run` calls and on a thread that is running none —
    /// a host thread delivering an input while a dispatched round runs.
    fn on_this_thread(&self) -> Option<TickCursor> {
        let index = self.executing.load(AtomicOrdering::Relaxed);
        let cursors = self.cursors.lock();
        if index != NOBODY_EXECUTING {
            return cursors.get(index).cloned();
        }
        let token = crate::sync::thread_token();
        cursors.iter().find(|c| c.runs_on(token)).cloned()
    }

    /// The cursor of the runnable bound to `requester`, if any.
    ///
    /// Cloned out, so that nothing is held while the caller takes the cursor's
    /// own view lock — two leaves at once is the order violation `core::sync`
    /// exists to catch.
    fn cursor_of(&self, requester: u32) -> Option<TickCursor> {
        if requester == 0 {
            return None;
        }
        self.cursors
            .lock()
            .iter()
            .find(|c| c.requester() == requester)
            .cloned()
    }
}

/// `a/b` reduced by its greatest common divisor.
///
/// Runs once per `(runnable, slot)` pair per *topology change* — see
/// [`Scheduler::build_ratios`] — never per round and never per access.
/// Reducing does two things: it keeps the cross-tree products, which are up to
/// 128 bits wide, inside the two `u64`s [`Ratio`] has room for, and it keeps
/// `num` small enough that `Ratio::forward` stays on its `u64` path. It never
/// changes an answer: integer division is the floor of an exact rational, and
/// reducing does not move the rational.
fn reduce(a: u128, b: u128) -> (u128, u128) {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    // `x` is the greatest common divisor, and it is zero only when both inputs
    // were — a pair `ratio_for` has already refused. `checked_div` rather than
    // a branch so that the impossible case is written as *no reduction* rather
    // than as a fault waiting for someone to reach it.
    a.checked_div(x).zip(b.checked_div(x)).unwrap_or((a, b))
}

/// Something the scheduler gives execution budgets to: a CPU, a DMA engine, a
/// coprocessor.
///
/// `Send + Sync` from the first commit, because retrofitting it later is a
/// rewrite (`ROADMAP.md` §0, §4.7).
pub trait Runnable: Send + Sync {
    /// Runs until the budget is exhausted and reports what was consumed.
    ///
    /// Returning less than the budget is legitimate — a halt, a wait-for-
    /// interrupt, a natural block boundary, a raised [`ExitFlag`], or a stop
    /// [`TickCursor::settle`] handed out, which ends the round where the
    /// runnable stopped. Returning more is a bug and the scheduler treats it
    /// as one.
    ///
    /// # How many times this is called
    ///
    /// **Once per runnable per round, in every threading mode.** A runnable may
    /// therefore do per-call work — a UART that pumps its port once — without
    /// that number depending on how a caller sliced the run.
    /// [`ThreadingMode::Parallel`] submits one job per runnable and joins them
    /// at the round's end; it does not split a round into passes, which is the
    /// thing that used to make the count caller-dependent (§11.6).
    ///
    /// What it does not promise is *isolation*: under
    /// [`ThreadingMode::Parallel`] this runs while other runnables are running
    /// and while guest accesses to the same device are in flight. See
    /// [`Device::run`](crate::device::Device::run) for what that means
    /// for a device that is a runnable.
    fn run(&mut self, budget: Budget) -> Consumed;

    /// Whether this runnable has nothing to do, and will go on having
    /// nothing to do **until a guest write to it says otherwise**.
    ///
    /// A DMA controller with no channel enabled is the case: it is a bus
    /// master, so it is a runnable, and for nearly the whole life of most
    /// firmware it moves nothing. Being a runnable still put it on its
    /// processor's crystal as a second runnable, and a crystal two runnables
    /// share gives out no live view (`Scheduler::arm_live_cursors`, *Not on a
    /// shared crystal*) — so every lazily advanced device on the board was
    /// caught up only at round boundaries, to protect a second runnable that
    /// was not going to look at any of them.
    ///
    /// The deterministic round samples this once, before any runnable
    /// executes. A runnable that answers `true` is not run in that round —
    /// its domain moves on by its whole budget, which is what it would have
    /// reported — and is not counted as sharing its crystal. Sampled once
    /// and held for the round: a processor that enables it part-way through
    /// finds it at work from the next round on, in whichever order the two
    /// take their turns.
    ///
    /// The answer must be a pure function of the runnable's own registers
    /// that nothing but a bus write to it can turn from `true` to `false`.
    /// Anything else that could wake it — a wire, a timer of its own, a host
    /// port — would be an event this round has just agreed not to look for.
    /// It must also be what [`Runnable::run`] would have done anyway: a
    /// runnable that answers `true` and would have consumed less than its
    /// budget, or touched anything, changes the machine by being asked.
    fn idle(&self) -> bool {
        false
    }

    /// Whether this runnable is **asleep** — a processor in a wait-for-
    /// interrupt state with nothing pending — and if so for how many of its
    /// own ticks, counted from where its domain stands, it is certain to
    /// stay so *unless one of its inputs changes*: `u64::MAX` when nothing
    /// of its own will ever wake it, the ticks to a core timer's expiry when
    /// one will. `None` when it is awake, or cannot say.
    ///
    /// Asked only of a runnable that asked to be coupled
    /// ([`TickCursor::couple`]), once per deterministic round and before
    /// anything executes. A runnable that answers `Some` takes its turn
    /// after every one that did not, and the round ends no later than the
    /// tick it named. Both follow from what the answer promises: such a
    /// runnable executes nothing in the round, so it changes nobody's
    /// inputs, and running it last means every change to its own comes from
    /// a turn that is over — the scheduler holds each back and ends the
    /// round at it, so the sleeper is woken at the instant of the change
    /// rather than at the end of a round it had already slept through.
    ///
    /// Unlike [`Runnable::idle`] the runnable **is still run**: time passes
    /// in a sleeping processor, and its counters count it.
    ///
    /// The answer must be a pure function of the runnable's own state and of
    /// its inputs as they stand, must not change either, and must not depend
    /// on how the runnable would get through the sleep — a core that steps
    /// over it in one go and one that counts it a cycle at a time answer
    /// alike, or the two would be scheduled differently and end in
    /// different states. Answering `None` is always safe.
    fn parked(&self) -> Option<u64> {
        None
    }
}

/// What a deterministic round found when it asked its coupled runnables how
/// they stand ([`TickCursor::couple`]): one bit per runnable, in
/// registration order.
#[derive(Debug, Clone, Copy, Default)]
struct Coupled {
    /// Every coupled runnable.
    all: u64,
    /// The ones awake, and running, as the round begins.
    awake: u64,
    /// The ones asleep ([`Runnable::parked`]), which take their turns last.
    parked: u64,
}

/// A device that is advanced only when somebody looks at it.
///
/// The PPU is the motivating case: it is far cheaper to run it in bursts than
/// dot by dot, but a CPU read of a status register has to see the state at
/// exactly that dot. So the device keeps its own tick, and the access path
/// catches it up before dispatching an access to it — through a
/// [`LazyHandle`], which is reachable from a `&self` memory operation, or
/// through [`Scheduler::sync_for_access`] where the scheduler itself is in
/// hand.
pub trait LazyDevice: Send + Sync {
    /// The tick, in the device's own clock domain, that it has simulated up to.
    fn current_tick(&self) -> u64;

    /// Simulates forward to `tick`. Never called with a tick in the past.
    fn advance_to(&mut self, tick: u64);

    /// The device's own next internal event, if it has one.
    ///
    /// Catch-up never crosses it: past that tick the device's behaviour changes,
    /// and simulating through it in one step would compute the wrong answer.
    /// `None` means "nothing pending", and catch-up runs to the present.
    fn next_event_tick(&self) -> Option<u64> {
        None
    }

    /// The first tick at which a read of this device may answer differently,
    /// where that is before its next event: a change every read catches up
    /// to by itself, which bounds an idle skip
    /// ([`TickCursor::next_device_event`]) and not a round.
    ///
    /// See [`crate::device::Device::next_read_change_tick`], which is
    /// where this is documented and where a device declares it. The default
    /// is the next event.
    fn next_read_change_tick(&self) -> Option<u64> {
        self.next_event_tick()
    }

    /// The device itself, where it can be asked
    /// [`Device::next_read_change_tick`](crate::device::Device::next_read_change_tick)
    /// without this slot's lock — which that method, taking no lock and
    /// reading the device's own lock-free state, allows. What an idle skip's
    /// question ([`TickCursor::next_device_event`]) asks of every device, so
    /// that it costs a call each rather than a lock each. `None`, the
    /// default, keeps the question under the lock.
    fn peek(&self) -> Option<Arc<dyn crate::device::Device>> {
        None
    }

    /// Whether this device must be caught up on every tick of the runnable that
    /// is executing, rather than only at its own next event.
    ///
    /// See [`crate::device::Device::sampled_every_cycle`], which is where
    /// this is documented and where a device declares it.
    fn sampled_every_cycle(&self) -> bool {
        false
    }

    /// Whether a round's close may leave this device where it stands when
    /// nothing has reached it during the round and no event of its own is
    /// due — see [`Scheduler::sync_lazy_devices`], which states the contract,
    /// and [`crate::device::Device::quiet_between_events`], which is
    /// where a device declares it.
    ///
    /// Default false: such a device is caught up at every round's close, as
    /// every device always was.
    fn quiet_between_events(&self) -> bool {
        false
    }
}

/// Why a device is being accessed.
///
/// A debug access must not change anything — not a FIFO, not a status bit, and
/// not the clock (`ROADMAP.md` §15, invariant 5). Mapping
/// [`MemAttrs::debug`](crate::space::MemAttrs) onto this is the access
/// path's job: the scheduler takes the distinction directly rather than
/// depending on the address space, so that `core::sched` stays independent of
/// `core::space`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccessKind {
    /// A guest access. The device is caught up first.
    #[default]
    Guest,
    /// A debugger or monitor access. Nothing is advanced.
    Debug,
}

// ---------------------------------------------------------------------------
// threading modes and rate control
// ---------------------------------------------------------------------------

/// How guest execution is spread over host threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ThreadingMode {
    /// One host thread, round-robin over runnables with a fixed quantum.
    ///
    /// Required for record/replay and the regression suite, and the only mode
    /// implemented here.
    #[default]
    Deterministic,
    /// A thread per CPU with a rendezvous barrier per quantum.
    ///
    /// Fast, **non-deterministic**, and the intended default for interactive
    /// use. One job per runnable goes to the `core::sync` task pool at the
    /// start of a round and the round ends when every one of them has been
    /// joined — that join *is* the rendezvous barrier, and it is also the
    /// happens-before edge that makes the next round's bookkeeping see
    /// everything the last round's runnables wrote.
    ///
    /// What it gives up is stated rather than hedged: two CPUs that observe
    /// each other through memory observe each other at host-timing-dependent
    /// instants, so the state hash is **not** reproducible.
    /// [`ThreadingMode::is_deterministic`] is false here, and
    /// [`Machine::state_hash`](crate::machine::Machine::state_hash) refuses
    /// rather than returning a number a regression suite would then bless.
    ///
    /// Everything that is *not* given up: virtual time, the event queue, the
    /// per-tree tick counters and every budget still come from the same
    /// absolute grid the deterministic mode uses, so a machine does not run
    /// *faster* in guest time, only in host time.
    ///
    /// On a backend with no threads — the no-threads browser build, bare metal
    /// — the pool runs jobs inline and this degenerates to submission order.
    /// That is a supported configuration and not a fallback (§11.3): it is
    /// slower than [`ThreadingMode::Deterministic`] by one allocation per
    /// runnable per round and otherwise identical.
    ///
    /// # What it is actually worth, measured
    ///
    /// A round costs a dispatch per runnable — a queue push, a wake and a wait
    /// — of the order of a microsecond, and that is paid whether or not there
    /// is anything to overlap. So the mode is a **loss** below a work-per-round
    /// threshold and a win above it, and the threshold is not small.
    ///
    /// Measured on a 32-core x86-64 Linux host, `--release`, with runnables
    /// doing genuinely serial work of about 1.5 ns per tick, as a factor
    /// against [`ThreadingMode::Deterministic`]:
    ///
    /// | ticks/round | 2 runnables | 4 | 8 |
    /// | --- | --- | --- | --- |
    /// | 1 000 | 0.2–0.5× | 0.8× | 0.8–1.6× |
    /// | 10 000 | 0.83× | 1.5× | 2.5× |
    /// | 100 000 | 1.0–1.5× | 1.8–2.6× | 3.5–3.7× |
    /// | 1 000 000 | 1.5× | 2.5–3.3× | 3.7× |
    ///
    /// Two conclusions worth stating plainly rather than burying:
    ///
    /// * **Two CPUs at ten thousand ticks a round are slower in this mode
    ///   than in the deterministic one.** That was the shipped default when
    ///   these numbers were taken, and it is why the row is worth keeping now
    ///   that [`SchedulerConfig::max_ticks_per_quantum`] defaults to `None`:
    ///   an uncapped round is a round of whatever the board's oscillators owe
    ///   it, so a 1 GHz core at the 1 ms `DEFAULT_QUANTUM` is on the million
    ///   row and a 1 MHz one is below the thousand row. The mode's crossover
    ///   is a property of the *board*, not of a scheduler constant, and a slow
    ///   machine still wants a longer quantum before it asks for parallelism.
    /// * The speedup saturates near 4× however many runnables there are,
    ///   because the barrier is per round and the round is only as short as its
    ///   slowest runnable. This is a rendezvous design, not a free-running one,
    ///   and §4.2 chose it deliberately.
    ///
    /// `machines/tests/heterogeneous.machine` — a 100 MHz RISC-V hart and a
    /// 1 MHz 6502 — measures **1.05–1.10×**, which is what its work ratio
    /// allows: the 6502 is about a tenth of the round's work, so Amdahl caps
    /// the board at roughly 1.1× and the implementation reaches it.
    Parallel,
    /// CPUs run in hardware and virtual time is slaved to the host clock
    /// (§4.2).
    ///
    /// Structurally [`ThreadingMode::Parallel`] — one job per runnable, the
    /// same rendezvous at the round's end, the same non-reproducibility — with
    /// **one** difference, which is the whole mode: a round's elapsed virtual
    /// time is read off the injected [`HostClock`] instead of being computed
    /// from what the runnables reported.
    ///
    /// # Why an accelerated board needs it and a parallel one does not
    ///
    /// A runnable's [`Consumed`] is a count of guest ticks, and an accelerated
    /// core has none to give: a vCPU inside `KVM_RUN` executes an unknown
    /// number of instructions in a knowable amount of *host* time. So it
    /// returns its whole budget, which makes the board's clocks advance by one
    /// quantum per round no matter how long the round took. Under `Parallel`
    /// that is not a rounding error, it is a wall:
    ///
    /// * a guest that spins without exiting holds the round, and every clock
    ///   on the board stops for as long as it spins — Linux's `hpet_counting()`
    ///   reads the HPET counter twice inside one round and finds it unmoved,
    ///   and `timer_irq_works()` waits out an `mdelay()` that no tick can
    ///   interrupt, which panics `check_timer()`;
    /// * a guest that calibrates the host's time-stamp counter against a board
    ///   timer is measuring a real clock against a fictional one, and concludes
    ///   it is on a 176 THz processor.
    ///
    /// Here the wall measures the round, so both come out right, and
    /// `machines/q35-linux.machine` boots on its own command line.
    ///
    /// # What it requires, and what it gives up on top of `Parallel`
    ///
    /// * **A host clock must be injected** —
    ///   [`Machine::set_host_clock`](crate::machine::Machine::set_host_clock),
    ///   [`MonotonicClock`](crate::host::clock::MonotonicClock) — or every
    ///   round fails with [`SchedError::NoHostClock`]. There is no fallback,
    ///   because the fallback would be a guess.
    /// * **A caller's deadline no longer declines a round.** Under `Parallel`
    ///   a deadline falling inside a round defers the whole round, which is
    ///   what makes [`Machine::run_for`](crate::machine::Machine::run_for)
    ///   additive (§11.6). That property is not available once rounds are cut
    ///   by the host clock, and declining would mean not entering the guest at
    ///   all, so the deadline bounds the budgets instead.
    /// * **Reported tick counts stop moving the clock.** An interpreted
    ///   runnable sharing an accelerated board still gets a budget from its
    ///   own tree's absolute position, but its tree is then dragged to the
    ///   wall like everyone else's — so it executes at whatever rate the host
    ///   can manage rather than at its declared frequency. A board with an
    ///   interpreted core whose timing matters is a board to run in one of the
    ///   other two modes.
    Accel,
}

impl ThreadingMode {
    /// Whether a run in this mode is bit-reproducible.
    ///
    /// True only for [`ThreadingMode::Deterministic`]. `ROADMAP.md` §0 makes
    /// determinism a property of *the mode*, not of the thread count, and §4.2
    /// says parallel execution is non-deterministic in as many words — so this
    /// is the predicate everything that depends on reproducibility asks, rather
    /// than each caller re-deciding what "deterministic enough" means.
    #[inline]
    #[must_use]
    pub const fn is_deterministic(self) -> bool {
        matches!(self, ThreadingMode::Deterministic)
    }
}

impl fmt::Display for ThreadingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ThreadingMode::Deterministic => "deterministic",
            ThreadingMode::Parallel => "parallel",
            ThreadingMode::Accel => "accel",
        })
    }
}

/// How fast virtual time is allowed to run against wall time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum RateControl {
    /// As fast as the host can manage. The default, and the only one that needs
    /// no host clock.
    #[default]
    Unbounded,
    /// Throttled to wall time.
    Realtime {
        /// How far behind wall time the machine may fall before the debt is
        /// written off instead of chased.
        ///
        /// Without a limit, a host that stalls for a second leaves the guest
        /// owing a second of catch-up, which it then runs at maximum speed —
        /// audio breaks up and input lags. Forgiving the debt is the honest
        /// behaviour, and it is a policy the machine states rather than one the
        /// scheduler invents.
        max_catchup_nanos: u64,
    },
    /// A fixed fraction of wall time: `num/den`, so `1/2` is half speed for
    /// debugging and `2/1` is double.
    FixedRatio {
        /// Numerator of the virtual-to-real rate.
        num: u64,
        /// Denominator of the virtual-to-real rate. Must not be zero.
        den: u64,
    },
}

/// The host's monotonic clock, injected rather than named.
///
/// Nothing under `core/` may read the host clock directly (`ROADMAP.md` §15,
/// invariant 4): a real implementation lives above the `std` line, in `host/`.
/// Injecting it is also what makes rate control testable — a test hands in a
/// clock it controls and the result is deterministic.
pub trait HostClock: Send + Sync {
    /// Nanoseconds since some fixed, arbitrary origin. Must be monotonic.
    fn monotonic_nanos(&self) -> u64;
}

/// What the rate controller wants the caller to do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    /// Keep running.
    Run,
    /// Virtual time is ahead of the wall by this many nanoseconds.
    ///
    /// The scheduler does not sleep — it cannot, without naming a host facility
    /// — so it says how long and the host loop decides how to wait.
    Wait {
        /// How far ahead the machine is.
        nanos: u64,
    },
}

/// Throttles virtual time against wall time, in integers only.
///
/// Deliberately a pure function of `(host nanos, virtual instant)` plus its own
/// origin: the same inputs always produce the same decision, and the decision
/// never touches guest state.
#[derive(Debug, Clone)]
pub struct RateController {
    control: RateControl,
    origin_host: u64,
    origin_virtual: GlobalTime,
}

impl RateController {
    /// A controller with the given policy, not yet anchored.
    pub fn new(control: RateControl) -> RateController {
        RateController {
            control,
            origin_host: 0,
            origin_virtual: GlobalTime::ZERO,
        }
    }

    /// The policy in force.
    #[inline]
    pub const fn control(&self) -> RateControl {
        self.control
    }

    /// Replaces the policy and re-anchors.
    pub fn set_control(&mut self, control: RateControl, host_nanos: u64, now: GlobalTime) {
        self.control = control;
        self.reset(host_nanos, now);
    }

    /// Anchors the controller: from here, virtual and wall time are level.
    pub fn reset(&mut self, host_nanos: u64, now: GlobalTime) {
        self.origin_host = host_nanos;
        self.origin_virtual = now;
    }

    /// Decides whether to keep running.
    ///
    /// Integer nanoseconds throughout; the ratio is applied as a `u128` product
    /// so a long run cannot overflow into a wrong decision.
    pub fn pace(&mut self, host_nanos: u64, now: GlobalTime) -> Pace {
        let virtual_ns = now.saturating_sub(self.origin_virtual).as_nanos();
        let host_ns = host_nanos.saturating_sub(self.origin_host);
        let allowance = match self.control {
            RateControl::Unbounded => return Pace::Run,
            RateControl::Realtime { max_catchup_nanos } => {
                if host_ns.saturating_sub(virtual_ns) > max_catchup_nanos {
                    // Too far behind to chase: write the debt off rather than
                    // sprint through it.
                    self.origin_host = host_nanos;
                    self.origin_virtual = now;
                    return Pace::Run;
                }
                host_ns
            }
            RateControl::FixedRatio { num, den } => {
                if den == 0 {
                    return Pace::Run;
                }
                let scaled = (host_ns as u128) * (num as u128) / (den as u128);
                u64::try_from(scaled).unwrap_or(u64::MAX)
            }
        };
        if virtual_ns > allowance {
            Pace::Wait {
                nanos: virtual_ns - allowance,
            }
        } else {
            Pace::Run
        }
    }
}

// ---------------------------------------------------------------------------
// the scheduler
// ---------------------------------------------------------------------------

/// How a [`Scheduler`] is set up.
///
/// `#[non_exhaustive]`: start from `SchedulerConfig::default()` and set the
/// fields you need, so a new setting is not a breaking change.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SchedulerConfig {
    /// Threading mode.
    pub mode: ThreadingMode,
    /// How many worker threads [`ThreadingMode::Parallel`] asks the task pool
    /// for.
    ///
    /// Thread count is a machine property, never something a device decides
    /// (`ROADMAP.md` §4.7, "jobs, not threads"). Zero means *run jobs inline*,
    /// which is what a backend with no threads does anyway, and is a real
    /// answer rather than a missing one: a parallel machine on the no-threads
    /// browser build still runs.
    ///
    /// Ignored entirely by [`ThreadingMode::Deterministic`], which creates no
    /// pool at all.
    pub workers: usize,
    /// Rate control policy.
    pub rate: RateControl,
    /// The span of virtual time one round of the round-robin covers.
    ///
    /// Shorter means finer interleaving between runnables and more scheduler
    /// overhead; it does not affect correctness, because catch-up makes every
    /// access exact regardless.
    ///
    /// It *is* the grid a round ends on, though: rounds end on whole multiples
    /// of it counted from the origin, so a deadline that is a whole number of
    /// quanta lands exactly on a boundary and leaves nothing deferred. See
    /// [`Scheduler::run_quantum_until`].
    ///
    /// A machine file may state one (`quantum = 20us`), for a board whose
    /// chips wait on each other in real time; `RealizeOptions` in
    /// `crate::machine::realize` documents which of the run, the board and
    /// this field wins.
    pub quantum: GlobalTime,
    /// An explicit ceiling on the ticks handed out in one budget, in the
    /// runnable's own ticks. `None` — the default — leaves a budget bounded
    /// by the round itself: the span from where the runnable stands to the
    /// round's target (`Scheduler::ticks_until`).
    ///
    /// # Why this is not a number any more
    ///
    /// It was `10_000`, and a rate-blind constant cannot do this job: a 1 GHz
    /// core wants **a million** ticks out of a 1 ms quantum and got ten
    /// thousand, so `arm64-virt` and `riscv-virt` ran their processors at
    /// **one hundredth** of the rate their own machine files declare while
    /// every other clocked device on the board kept exact time. Measured from
    /// outside, before the change: `rsemu run arm64-virt --for 10s --trace
    /// clock` reported `clock.cpu.ticks 100000000` against the 10 000 000 000
    /// a 1 GHz oscillator owes ten seconds, beside a PL011 at exactly
    /// 15 000 000. A guest felt it as a clock that crawled — sixty seconds of
    /// `--for` reached a printk timestamp of 0.3 s.
    ///
    /// The deficit never came back, either. A budget is recomputed from the
    /// runnable's absolute position every round (see
    /// `Scheduler::ticks_until`), so the ticks a capped round left
    /// behind became a backlog that the next round re-capped: the core's
    /// effective rate was *`max_ticks_per_quantum` × rounds per second* and
    /// the machine file's `osc` statement had no bearing on it at all.
    ///
    /// # The two jobs it was doing, and where each went
    ///
    /// * **Making sure a sibling on the same crystal is scheduled at all.**
    ///   That job went away rather than moving: every runnable now has a
    ///   position of its own and is offered its own clock's whole span
    ///   (`Scheduler::advance_runnable`), so nothing one runnable consumes
    ///   can leave another with nothing.
    /// * **Bounding how late an exit is noticed.** It never did this one. The
    ///   safe-point protocol does: every core tests its [`ExitFlag`] at each
    ///   block boundary (`ROADMAP.md` §4.7), so a stop lands within one block
    ///   however long the budget is, and `jit::dispatch` tests it at each
    ///   linked boundary too. Interrupt latency is not it either — a queued
    ///   event pulls the round's target in through
    ///   `Scheduler::natural_target`, and one raised mid-round reaches the
    ///   core through [`TickCursor`].
    ///
    /// # What it is for now
    ///
    /// An override, and one that can only ever *lower* the derived allowance:
    /// a test that wants a deliberately starved runnable, or an embedder that
    /// wants to bound a round's work rather than its time. Raising it above
    /// the derived allowance does nothing, because the round's target bounds
    /// the budget anyway.
    pub max_ticks_per_quantum: Option<u64>,
    /// Wheel granularity, in [`GlobalTime`] bits.
    pub granule_shift: u32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig {
            mode: ThreadingMode::Deterministic,
            workers: 0,
            rate: RateControl::Unbounded,
            quantum: DEFAULT_QUANTUM,
            max_ticks_per_quantum: None,
            granule_shift: DEFAULT_GRANULE_SHIFT,
        }
    }
}

/// One millisecond: short enough that a machine feels responsive, long enough
/// that scheduling is not the bottleneck.
pub const DEFAULT_QUANTUM: GlobalTime = GlobalTime::from_nanos(1_000_000);

struct RunnableSlot {
    domain: DomainId,
    inner: Option<Box<dyn Runnable>>,
    /// The runnable's live position, if it publishes one.
    cursor: TickCursor,
    /// Cursor handles returned by this runnable's deterministic turn. Keep
    /// them here, outside the lazy slots, so that disarming still breaks
    /// the reference from a slot back to the cursor watching that slot.
    /// At most one handle per slot, with no clock or event data cached.
    spare_cursors: Vec<TickCursor>,
}

impl fmt::Debug for RunnableSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunnableSlot")
            .field("domain", &self.domain)
            .field("registered", &self.inner.is_some())
            .field("cursor", &self.cursor.get())
            .finish()
    }
}

/// What a lazy slot protects: the device, and where its domain has got to.
struct LazyState {
    device: Option<Box<dyn LazyDevice>>,
    /// The executing runnable's live position, while one is executing.
    live: Option<Live>,
    /// One live view per runnable that may speak for this device in a
    /// dispatched round, where several are executing at once and `live`
    /// can name only one of them ([`Scheduler::arm_parallel_cursors`]).
    /// A catch-up follows the view of the runnable executing on the thread
    /// that asks ([`LazyState::live_here`]). Empty whenever `live` is set,
    /// and outside a dispatched round.
    lives: Vec<Live>,
    /// A dispatched round is under way ([`Scheduler::arm_parallel_cursors`]),
    /// which arms every view before any runnable executes: `live`, when set,
    /// is the view of the runnable whose crystal the device is on, not
    /// necessarily of the one that asks, and with none set the device may
    /// still be reached by runnables executing at once. So the device's link
    /// keeps no target and is never told it is caught up
    /// ([`LazyLink::take_aim`], [`LazySlot::freshen`]), with workers or
    /// without. With none the round's jobs run inline, one after another,
    /// and a target copied from the owner's view answered every other
    /// runnable's accesses from a cursor that was not moving; and a device
    /// that asks [`LazyLink::target`] which kind of round it is in must get
    /// one answer for a dispatched round, however many threads run it.
    dispatched: bool,
    /// The tick of the slot's domain the scheduler last published.
    ///
    /// Catch-up reached from inside a memory access cannot read the clock
    /// forest — the forest belongs to whoever is driving the run loop — so the
    /// scheduler pushes each domain's position here whenever it advances time.
    present: u64,
    /// What the device's [`LazyLink`] reads without this lock, when it has
    /// one. Derived state: in no snapshot, and written only with this lock
    /// held.
    gate: Option<Arc<LazyGate>>,
}

impl LazyState {
    /// The catch-up target moved, or is about to: the device is no longer
    /// known to be at it. Called by everything that changes `present` or
    /// `live`.
    #[inline]
    fn stale(&self) {
        if let Some(gate) = &self.gate {
            gate.fresh.store(false, AtomicOrdering::Relaxed);
            gate.aimed.store(false, AtomicOrdering::Relaxed);
        }
    }

    /// The device is leaving the slot, for a catch-up or for good: what its
    /// link copied out of this state ([`LazyLink::target`]) says nothing
    /// about a slot with nobody in it, where an access is refused.
    #[inline]
    fn vacate(&self) {
        if let Some(gate) = &self.gate {
            gate.aimed.store(false, AtomicOrdering::Relaxed);
        }
    }

    /// Of a dispatched round's views ([`LazyState::lives`]), the one of the
    /// runnable executing on the calling host thread, if it has one.
    #[inline]
    fn live_here(&self) -> Option<&Live> {
        if self.lives.is_empty() {
            return None;
        }
        let token = crate::sync::thread_token();
        self.lives.iter().find(|live| live.cursor.runs_on(token))
    }

    /// The live view armed with `cursor`, whichever of the two places holds
    /// it.
    fn live_of(&self, cursor: &TickCursor) -> Option<&Live> {
        match &self.live {
            Some(live) if live.cursor.is_same(cursor) => Some(live),
            Some(_) => None,
            None => self.lives.iter().find(|live| live.cursor.is_same(cursor)),
        }
    }

    /// Where a catch-up now brings the device: the published position, or
    /// the position of the runnable it is caught up along when that is
    /// further — `live`'s, or in a dispatched round the view of the runnable
    /// executing on this thread.
    #[inline]
    fn target(&self) -> u64 {
        match &self.live {
            Some(live) => self.present.max(live.present()),
            None => match self.live_here() {
                Some(live) => self.present.max(live.present()),
                None => self.present,
            },
        }
    }
}

/// What a lazily-advanced device can know about its slot without taking the
/// slot's lock: owned by the device's [`LazyLink`] and shared with the slot
/// when the handle is attached. See [`LazyLink`] for what each half means and
/// what ends it.
#[derive(Debug, Default)]
struct LazyGate {
    /// The device is caught up: a [`LazyHandle::sync`] now would advance
    /// nothing, for as long as the device stands at or past `at`.
    fresh: AtomicBool,
    /// The device's tick when `fresh` was set.
    at: AtomicU64,
    /// `seen` holds what the stop view of the `run` call under way last read
    /// as this device's next event.
    seen_valid: AtomicBool,
    /// That event, `u64::MAX` for none.
    seen: AtomicU64,
    /// How many [`LazyLink::sync`] calls have not had their
    /// [`LazyLink::settle`] yet. A count rather than a flag: an access to a
    /// device can reach the same device again before it returns.
    owed: AtomicU32,
    /// The link's copy of what a catch-up takes its target from
    /// ([`LazyLink::target`]) is the slot's own: nothing has published a
    /// position, armed or dropped a live view, or taken the device out since
    /// it was copied.
    aimed: AtomicBool,
    /// That copy has a live view in it: the device is caught up along the
    /// cursor of the runnable that is executing. Meaningless while `aimed`
    /// is clear, and written with it.
    live: AtomicBool,
    /// What the device last told [`LazyLink::set_quiet`], inverted: set
    /// while it has work moving between its events. Kept here so that a
    /// device telling the same thing on every catch-up costs one load, and
    /// so that a word given before the handle is attached is not lost.
    loud: AtomicBool,
}

/// The shortest stretch, in the executing runnable's ticks, a device is worth
/// telling it is caught up for. Ending one costs a cold call out of
/// [`TickCursor::set`] and a full catch-up at the next access; a device whose
/// domain ticks faster than that is better asked every time, as it always
/// was.
const QUIET_MIN: u64 = 16;

/// What the caller needs in addition to the reached tick.
#[derive(Clone, Copy)]
enum AfterSync {
    Nothing,
    /// Round boundary, in the device's ticks.
    Event,
    /// Mid-round, in a runnable's ticks, given its current position.
    Deadline(u64),
}

/// One registered lazily-advanced device.
///
/// Behind an `Arc` so a [`LazyHandle`] can reach it from an access path that has
/// no route back to the scheduler, and behind a [`Mutex`] at the default
/// [`LockRank::LEAF`](crate::sync::LockRank::LEAF) because **nothing is
/// ever acquired while it is held**: catch-up takes the device *out* of the
/// slot, drops the guard, and only then calls
/// [`LazyDevice::advance_to`] — which is free to touch its own bus, its own
/// state lock, or a wire. A leaf that is only ever held across a `take` and a
/// put-back nests under every rank in the ladder, which is exactly what an
/// access already holding `BUS` needs.
struct LazySlot {
    /// This slot's own handle, so it can report which device an error is about
    /// from a path that was not given one.
    id: LazyId,
    domain: DomainId,
    state: Mutex<LazyState>,
    /// Whether finding the slot empty may mean *another thread is advancing
    /// it* rather than *I re-entered my own catch-up*.
    ///
    /// Set only under [`ThreadingMode::Parallel`] on a backend that really has
    /// threads. Under [`ThreadingMode::Deterministic`] an empty slot can only
    /// be re-entrancy, which is what
    /// [`SchedError::LazyDeviceBusy`] has always said — so this stays false
    /// there and that path keeps its exact behaviour, error and all.
    contended: AtomicBool,
    /// Whether the device reads some register at its readers' own positions
    /// ([`LazyHandle::read_at_readers`]), and so needs a line in every
    /// runnable's read view. Set at realize and never cleared, so a machine
    /// rebuilt from a snapshot asks for exactly the same views.
    read_at_readers: AtomicBool,
    /// Whether the runnables on this device's crystal take their turn after
    /// everyone else's ([`LazyHandle::trail`]). Set at realize and never
    /// cleared, as `read_at_readers` is and for its reason.
    trails: AtomicBool,
    /// Every runnable's cursor, for [`LazyHandle::reader_tick`].
    readers: Arc<Readers>,
    /// The machine's touch mark: this slot sets its own bit when a guest
    /// access reaches the device. See [`TickCursor::settle`].
    touched: Arc<AtomicU64>,
    /// Under the dispatched modes, every runnable's own mark instead
    /// ([`TouchBoard`]); `None` under [`ThreadingMode::Deterministic`], whose
    /// one runnable at a time needs only the machine's.
    board: Option<Arc<TouchBoard>>,
    /// Whether this scheduler's rounds build stop views at all
    /// ([`LazyHandle::ends_runs`]): the mode it was made in, which never
    /// changes.
    ends_runs: bool,
    /// The device said it may be left behind by a round's close
    /// ([`LazyDevice::quiet_between_events`]). Asked once, at registration.
    quiet: bool,
    /// The device said that for now it may not be
    /// ([`LazyHandle::set_quiet`]): it has work moving between its events.
    /// A round's close passes by a device that is `quiet` and not `loud`.
    /// Written by the device as its work starts and ends, which every load
    /// and reset of it does too, so it is in no snapshot.
    loud: AtomicBool,
    /// The device's next event as the scheduler last read it, `u64::MAX` for
    /// none: what a round's close and [`Scheduler::lazy_deadline`] go by for
    /// a quiet device nothing has reached since. Derived state, in no
    /// snapshot.
    event: AtomicU64,
    /// Something may have moved `event` since it was read: the device was
    /// reached by an access, a wire, a catch-up or a reset, or said its event
    /// moved ([`LazyHandle::event_moved`]). Set by everything that can, and
    /// cleared only by the round's close that reads the event again.
    dirty: AtomicBool,
    /// Whether the round being planned has two runnables on this device's
    /// crystal ([`LazyHandle::crowded`]). Derived, in no snapshot.
    crowded: AtomicBool,
    /// Flags the device keeps equal to `crowded`, for a
    /// [`LazyDevice::next_event_tick`] that may take no lock
    /// ([`LazyHandle::mirror_crowded`]). Written only when `crowded` moves.
    crowded_mirrors: Mutex<Vec<Arc<AtomicBool>>>,
    /// The device as [`LazyDevice::peek`] gave it at registration, asked
    /// without the lock under [`ThreadingMode::Deterministic`] only — where
    /// nothing advances the device while the one thread asks — and
    /// `sampled_every_cycle`, which never changes.
    ///
    /// Weak: the device holds this slot through its handle, and a strong
    /// reference here would be a cycle `Drop for Scheduler` cannot open —
    /// it empties `state.device`, and this is not under that lock. Every
    /// lazily-advanced device outlived its machine while it was strong
    /// (`tests/machine_teardown.rs`).
    peek: Option<Weak<dyn crate::device::Device>>,
    sampled: bool,
    /// A copy of the live view's numbers ([`Live`]), written with it under
    /// the lock, for [`LazySlot::read_change_deadline`] to convert a peeked
    /// tick without it: whether one is armed, its base tick, base cursor and
    /// ratio, and the requester id of the runnable it is armed for
    /// ([`LazyHandle::writer_tick`]).
    live_copy: [AtomicU64; 6],
}

impl LazySlot {
    /// Whether an event this device arms during `cursor`'s `run` call is
    /// placed from where that runnable stands: the device is caught up along
    /// that cursor (its only view, or its own among a dispatched round's),
    /// or it asked for read views.
    fn places_writes_for(&self, cursor: &TickCursor) -> bool {
        if self.read_at_readers.load(AtomicOrdering::Relaxed) {
            return true;
        }
        self.state.lock().live_of(cursor).is_some()
    }
}

/// How many spins a contended catch-up gives another thread before it decides
/// the emptiness is re-entrancy after all.
///
/// Generous rather than tight: the thread it is waiting for is inside
/// [`LazyDevice::advance_to`], which on a PPU is a burst of real work. Too
/// small and an honest contention becomes a spurious error under load; too
/// large and a genuine re-entrancy bug takes a visible pause before it is
/// reported. It only ever costs the pause in code that was already wrong.
const LAZY_CONTENDED_SPINS: u32 = 1 << 16;

impl fmt::Debug for LazySlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("LazySlot");
        s.field("domain", &self.domain);
        match self.state.try_lock() {
            Some(state) => s
                .field("registered", &state.device.is_some())
                .field("present", &state.present)
                .finish(),
            None => s.field("state", &"<in use>").finish(),
        }
    }
}

impl LazySlot {
    /// Note that the device was accessed, or that its next event moved for
    /// some other reason: the runnable that is executing looks at it the next
    /// time it asks ([`TickCursor::settle`]).
    ///
    /// A load and a store rather than one atomic `or`: under
    /// [`ThreadingMode::Deterministic`] exactly one runnable executes at a
    /// time, so there is nobody to race. The dispatched round, where several
    /// do, marks every runnable's own mark instead ([`TouchBoard`]).
    #[inline]
    fn touch(&self) {
        match &self.board {
            None => {
                let mark = self.touched.load(AtomicOrdering::Relaxed);
                self.touched
                    .store(mark | touch_bit(self.id), AtomicOrdering::Relaxed);
            }
            Some(board) => board.touch(touch_bit(self.id)),
        }
        self.dirty.store(true, AtomicOrdering::Relaxed);
    }

    /// Whether a round's close may pass this device by: it is quiet, nothing
    /// has reached it since its event was last read, and that event is not
    /// due by `reached` ([`Scheduler::sync_lazy_devices`]).
    fn may_pass(&self, forest: &ClockForest, reached: GlobalTime) -> bool {
        if !self.quiet_now() || self.dirty.load(AtomicOrdering::Relaxed) {
            return false;
        }
        let event = self.event.load(AtomicOrdering::Relaxed);
        event == u64::MAX
            || forest
                .global_time_of_tick(self.domain, event)
                .is_ok_and(|at| at > reached)
    }

    /// Whether the device is quiet between events at this moment: it
    /// declared so at registration and has not said otherwise since
    /// ([`LazyHandle::set_quiet`]).
    #[inline]
    fn quiet_now(&self) -> bool {
        self.quiet && !self.loud.load(AtomicOrdering::Relaxed)
    }

    /// [`LazyHandle::set_quiet`].
    fn set_quiet(&self, quiet: bool) {
        self.loud.store(!quiet, AtomicOrdering::Relaxed);
        if !quiet {
            // The event a close last read is no longer all there is to the
            // device: the next close catches it up and reads it again.
            self.dirty.store(true, AtomicOrdering::Relaxed);
        }
    }

    /// A round's close has read the device's next event, with nothing left
    /// to happen to it before the next round.
    fn closed(&self, event: Option<u64>) {
        self.event
            .store(event.unwrap_or(u64::MAX), AtomicOrdering::Relaxed);
        self.dirty.store(false, AtomicOrdering::Relaxed);
    }

    /// The invariant a quiet device that a round's close passed by is held
    /// to, checked in debug builds: its event is the one last read. A device
    /// that fails this changed its event without anything telling the
    /// scheduler — no access through its handle or link, no
    /// [`LazyHandle::event_moved`] — and would have its event delivered late,
    /// or not bound a round it should end.
    #[cfg(debug_assertions)]
    fn check_passed(&self) {
        let event = self
            .state
            .lock()
            .device
            .as_ref()
            .map(|d| d.next_event_tick().unwrap_or(u64::MAX));
        if let Some(event) = event {
            let cached = self.event.load(AtomicOrdering::Relaxed);
            assert_eq!(
                event, cached,
                "lazily advanced device {:?} declares itself quiet between events, and its next \
                 event moved from {cached} to {event} with nothing telling the scheduler: an \
                 access must reach it through its handle or link, or it must call \
                 `LazyHandle::event_moved`",
                self.id
            );
        }
    }

    /// Records where the slot's domain has got to.
    fn publish(&self, present: u64) {
        let mut state = self.state.lock();
        state.present = present;
        state.stale();
    }

    /// The device is not known to be caught up any more
    /// ([`TickCursor::end_quiet`]).
    fn stale(&self) {
        self.state.lock().stale();
    }

    /// The stop view of a new `run` call has seen none of this device's
    /// events yet ([`LazyLink::settle`]).
    fn unsee(&self) {
        if let Some(gate) = &self.state.lock().gate {
            gate.seen_valid.store(false, AtomicOrdering::Relaxed);
        }
    }

    /// A round's close has read `event` as the device's next one: a link
    /// marks the device again only when an access leaves it with another
    /// ([`LazyLink::settle`]), which is what keeps [`LazySlot::dirty`] true
    /// to its word for a device that is caught up through its link without
    /// the slot. The next `run` call that builds a stop view starts from
    /// nothing seen, as it always did.
    fn note_closed(state: &LazyState, event: Option<u64>) {
        if let Some(gate) = &state.gate {
            gate.seen
                .store(event.unwrap_or(u64::MAX), AtomicOrdering::Relaxed);
            gate.seen_valid.store(true, AtomicOrdering::Relaxed);
        }
    }

    /// [`LazySlot::next_event_tick`] for the stop view of the `run` call
    /// under way, which notes in the gate that this event has been looked
    /// at.
    fn next_event_seen(&self) -> Option<u64> {
        let state = self.state.lock();
        let event = state.device.as_ref().and_then(|d| d.next_event_tick());
        if let Some(gate) = &state.gate {
            gate.seen
                .store(event.unwrap_or(u64::MAX), AtomicOrdering::Relaxed);
            gate.seen_valid.store(true, AtomicOrdering::Relaxed);
        }
        event
    }

    /// After a catch-up that left the device at `tick`: tell the device's
    /// [`LazyLink`] it is caught up, if it is, and arrange for it to be told
    /// when it stops being so. `state` is this slot's, held by the caller.
    ///
    /// The target is worked out exactly as [`LazySlot::sync_as`] works it
    /// out. With no live view it is the published position, which stands
    /// until [`LazySlot::publish`]. With one it follows the executing
    /// runnable, and the device stays at or past it until the runnable
    /// reaches the tick that converts to the device's *next* one:
    /// `forward(e) <= k` exactly when `e < backward(k + 1)`, both being the
    /// same rational rounded down and up ([`Ratio`]). The runnable's cursor
    /// is told that tick ([`TickCursor::quiet_until`]) and ends the stretch
    /// on reaching it.
    ///
    /// Not under contention: a second thread's access races the clearing,
    /// and a dispatched round is not where an uncontended lock is the cost.
    fn freshen(&self, state: &LazyState, tick: u64) {
        let Some(gate) = &state.gate else {
            return;
        };
        if state.present > tick || state.dispatched || self.contended.load(AtomicOrdering::Relaxed)
        {
            return;
        }
        // Several views, and whose a catch-up follows depends on who asks:
        // nothing a plain load could be told stays true for the next one.
        if state.live.is_none() && !state.lives.is_empty() {
            return;
        }
        if let Some(live) = &state.live {
            // One of the device's ticks lasts `den / num` of the runnable's:
            // a device that fast is refused before the division below.
            if live.ratio.den < live.ratio.num.saturating_mul(QUIET_MIN) {
                return;
            }
            let Some(done) = tick.checked_sub(live.base_tick) else {
                return;
            };
            let until = live
                .base_cursor
                .saturating_add(live.ratio.backward(done.saturating_add(1)));
            // Which also refuses a device that is behind its target: the
            // runnable is then already at or past `until`.
            if until.saturating_sub(live.cursor.get()) < QUIET_MIN {
                return;
            }
            live.cursor.quiet_until(until, self.id);
        }
        gate.at.store(tick, AtomicOrdering::Relaxed);
        gate.fresh.store(true, AtomicOrdering::Relaxed);
    }

    /// Brings the device up to date, from `present` or from the last published
    /// position.
    ///
    /// The critical section covers reading the device's position and taking
    /// ownership of it, and stops there. `advance_to` runs with the device held
    /// exclusively by value and no lock held at all, which is `ROADMAP.md`
    /// §4.7's re-entrancy contract satisfied by construction rather than by
    /// good intentions.
    fn sync(&self, id: LazyId, present: Option<u64>, kind: AccessKind) -> SchedResult<u64> {
        self.sync_as::<false>(id, present, kind, AfterSync::Nothing)
            .map(|(tick, _)| tick)
    }

    /// [`LazySlot::sync`] for a guest access, which also answers what
    /// [`LazySlot::next_event_tick`] would answer immediately after it: the
    /// device's own next event as the catch-up left it.
    ///
    /// For the round boundary, which asks every device both questions
    /// ([`Scheduler::sync_lazy_devices`]) and was taking each slot's lock
    /// once for the tick, once for the event and once more for the tick to
    /// compare the event with. The event is read where the catch-up already
    /// has the device in hand, so the pair is what the three calls returned.
    fn sync_with_event(&self, id: LazyId, present: u64) -> SchedResult<(u64, Option<u64>)> {
        self.sync_as::<false>(id, Some(present), AccessKind::Guest, AfterSync::Event)
    }

    /// [`LazySlot::sync`] for a guest access from a device with a
    /// [`LazyLink`], which is told whether the catch-up left it caught up
    /// ([`LazySlot::freshen`]) inside the critical sections the catch-up
    /// takes anyway.
    fn sync_linked(&self, id: LazyId) -> SchedResult<u64> {
        self.sync_as::<true>(id, None, AccessKind::Guest, AfterSync::Nothing)
            .map(|(tick, _)| tick)
    }

    /// Catch up and ask for the next cursor deadline under the same
    /// lock. A failed catch-up still gets the ordinary deadline query.
    fn sync_deadline(&self, now: u64) -> Option<u64> {
        match self.sync_as::<false>(self.id, None, AccessKind::Guest, AfterSync::Deadline(now)) {
            Ok((_, deadline)) => deadline,
            Err(_) => self.cursor_deadline(now),
        }
    }

    /// Each caller supplies a constant query so ordinary bus accesses
    /// pay only for the catch-up. The deadline query shares its last
    /// critical section with the catch-up, never the advance itself.
    #[inline(always)]
    fn sync_as<const LINKED: bool>(
        &self,
        id: LazyId,
        present: Option<u64>,
        kind: AccessKind,
        query: AfterSync,
    ) -> SchedResult<(u64, Option<u64>)> {
        let mut spins = 0u32;
        let (mut device, from, target) = loop {
            let mut state = self.state.lock();
            if let Some(p) = present {
                state.present = p;
                state.stale();
            }
            // The executing runnable's live position, where there is one, is
            // ahead of what the forest has been told: the quantum has not ended
            // yet. It is the honest target -- see [`TickCursor`].
            let target = state.target();
            let Some(device) = state.device.as_ref() else {
                drop(state);
                self.wait_for_the_other_thread(id, &mut spins)?;
                continue;
            };
            let from = device.current_tick();
            if kind == AccessKind::Debug {
                return Ok((from, None));
            }
            if target <= from {
                let event = match query {
                    AfterSync::Nothing => None,
                    AfterSync::Event => {
                        let event = device.next_event_tick();
                        Self::note_closed(&state, event);
                        event
                    }
                    AfterSync::Deadline(now) => Self::deadline_in(&state, now),
                };
                if LINKED {
                    self.freshen(&state, from);
                }
                return Ok((from, event));
            }
            state.vacate();
            self.dirty.store(true, AtomicOrdering::Relaxed);
            let device = state.device.take().expect("borrowed successfully above");
            break (device, from, target);
        };
        // Never *through* the device's own next event in one step: beyond that
        // tick its behaviour changes. So walk to it, let it happen, and ask
        // again -- a target several events away still arrives, which a single
        // clamped step would not.
        let mut to = from;
        while to < target {
            let stop = target.min(device.next_event_tick().unwrap_or(u64::MAX));
            if stop <= to {
                break;
            }
            device.advance_to(stop);
            let reached = device.current_tick();
            if reached <= to {
                // No progress: an event tick that is not in the future, which
                // `Device::next_event_tick` forbids. Stop rather than spin.
                to = reached;
                break;
            }
            to = reached;
        }
        // The event can be read before returning the device. Converting
        // a deadline also needs the live cursor under the slot lock.
        let mut event = if matches!(query, AfterSync::Event) {
            device.next_event_tick()
        } else {
            None
        };
        {
            let mut state = self.state.lock();
            state.device = Some(device);
            match query {
                AfterSync::Nothing => {}
                AfterSync::Event => Self::note_closed(&state, event),
                AfterSync::Deadline(now) => event = Self::deadline_in(&state, now),
            }
            if LINKED {
                self.freshen(&state, to);
            }
        }
        if to < from {
            return Err(SchedError::NonMonotonicDevice {
                device: id,
                from,
                to,
            });
        }
        Ok((to, event))
    }

    /// An empty slot: either somebody else is inside this device's
    /// `advance_to`, or this thread is.
    ///
    /// Under [`ThreadingMode::Deterministic`] there is only one thread, so an
    /// empty slot is unambiguously re-entrancy and reporting it is right —
    /// recursing would need two mutable borrows of one device and waiting would
    /// be a deadlock. Under [`ThreadingMode::Parallel`] the same emptiness is
    /// ordinarily *contention*: two CPUs reached one PPU inside the same
    /// quantum, which is not a bug and must not be reported as one.
    ///
    /// Spinning rather than blocking, because there is nothing to block on: the
    /// seam has no condition variable (`core::sync` says why), the holder is
    /// running device code with no lock held, and the wait is bounded by one
    /// `advance_to`. The bound then keeps a genuine re-entrancy bug from
    /// hanging: past it the emptiness is reported exactly as it always was.
    fn wait_for_the_other_thread(&self, id: LazyId, spins: &mut u32) -> SchedResult<()> {
        if !self.contended.load(AtomicOrdering::Relaxed) || *spins >= LAZY_CONTENDED_SPINS {
            return Err(SchedError::LazyDeviceBusy(id));
        }
        *spins += 1;
        ::core::hint::spin_loop();
        Ok(())
    }

    /// Arm the live view of the runnable that is about to execute — in a
    /// dispatched round, of the runnable whose crystal the device is on,
    /// which that round has already said it is in
    /// ([`LazySlot::enter_dispatched`]).
    fn arm(&self, live: Live) {
        let mut state = self.state.lock();
        self.copy_live(Some(&live));
        state.live = Some(live);
        state.stale();
    }

    /// Keep [`LazySlot::live_copy`] equal to the live view, under the lock.
    fn copy_live(&self, live: Option<&Live>) {
        let c = &self.live_copy;
        match live {
            Some(live) => {
                c[1].store(live.base_tick, AtomicOrdering::Relaxed);
                c[2].store(live.base_cursor, AtomicOrdering::Relaxed);
                c[3].store(live.ratio.num, AtomicOrdering::Relaxed);
                c[4].store(live.ratio.den, AtomicOrdering::Relaxed);
                c[5].store(u64::from(live.cursor.requester()), AtomicOrdering::Relaxed);
                c[0].store(1, AtomicOrdering::Relaxed);
            }
            None => c[0].store(0, AtomicOrdering::Relaxed),
        }
    }

    /// [`LazySlot::arm`], then [`LazySlot::unsee`] if `unsee`, then
    /// [`LazySlot::cursor_deadline`] at `now` — under one acquisition of the
    /// slot's lock in place of three. What a deterministic round does to
    /// every slot before every turn, which on a board with thirty lazily
    /// advanced devices was sixty uncontended lock round trips a turn that
    /// bought nothing: nothing else runs between the three.
    fn arm_watched(&self, live: Live, now: u64, unsee: bool) -> Option<u64> {
        let mut state = self.state.lock();
        self.copy_live(Some(&live));
        state.live = Some(live);
        state.dispatched = false;
        state.stale();
        if unsee && let Some(gate) = &state.gate {
            gate.seen_valid.store(false, AtomicOrdering::Relaxed);
        }
        Self::deadline_in(&state, now)
    }

    /// The device's next event, expressed in the *running runnable's* ticks.
    ///
    /// `None` when the device has no event, or when no runnable is executing
    /// and there is therefore nothing to express it in.
    fn cursor_deadline(&self, now: u64) -> Option<u64> {
        Self::deadline_in(&self.state.lock(), now)
    }

    /// [`LazySlot::cursor_deadline`] of a slot whose lock the caller holds.
    fn deadline_in(state: &LazyState, now: u64) -> Option<u64> {
        Self::deadline_of(state, now, |d| d.next_event_tick())
    }

    /// Where a read of the device next answers differently
    /// ([`LazyDevice::next_read_change_tick`]), in the running runnable's
    /// ticks: [`LazySlot::cursor_deadline`] for a skip rather than a
    /// catch-up ([`TickCursor::next_device_event`]).
    fn read_change_deadline(&self, now: u64) -> Option<u64> {
        let Some(device) = self.peek.as_ref().and_then(Weak::upgrade) else {
            return Self::deadline_of(&self.state.lock(), now, |d| d.next_read_change_tick());
        };
        // Without the lock: the copy of the live view stands for the view,
        // and the device answers from its own lock-free state. Deterministic
        // only (`LazySlot::peek`), where the device is not out of its slot
        // being advanced while this thread asks.
        let c = &self.live_copy;
        if c[0].load(AtomicOrdering::Relaxed) == 0 {
            return None;
        }
        if self.sampled {
            return Some(now + 1);
        }
        let event = device.next_read_change_tick()?;
        let ratio = Ratio {
            num: c[3].load(AtomicOrdering::Relaxed),
            den: c[4].load(AtomicOrdering::Relaxed),
        };
        let ahead = event.saturating_sub(c[1].load(AtomicOrdering::Relaxed));
        Some(
            c[2].load(AtomicOrdering::Relaxed)
                .saturating_add(ratio.backward(ahead)),
        )
    }

    /// The tick `tick_of` names for the device, in the running runnable's
    /// ticks, from a slot whose lock the caller holds.
    fn deadline_of(
        state: &LazyState,
        now: u64,
        tick_of: impl FnOnce(&dyn LazyDevice) -> Option<u64>,
    ) -> Option<u64> {
        let live = state.live.as_ref()?;
        let device = state.device.as_ref()?;
        if device.sampled_every_cycle() {
            // Nothing to convert: this one is looked at every cycle, so the
            // next cycle is the deadline.
            return Some(now + 1);
        }
        let event = tick_of(device.as_ref())?;
        Some(live.reach(event))
    }

    /// Drop it again, so a sync between quanta uses the published position.
    fn disarm(&self) -> Option<TickCursor> {
        let mut state = self.state.lock();
        self.copy_live(None);
        let live = state.live.take();
        // Cleared in place: a board that arms them arms them every round.
        state.lives.clear();
        state.dispatched = false;
        state.stale();
        live.map(|view| view.cursor)
    }

    /// A dispatched round begins, and nothing is armed for this device yet
    /// ([`LazyState::dispatched`]).
    fn enter_dispatched(&self) {
        let mut state = self.state.lock();
        state.dispatched = true;
        state.stale();
    }

    /// Arm a dispatched round's views, one per runnable that may speak for
    /// the device ([`LazyState::lives`]), in place of any single one.
    fn arm_lives(&self, lives: impl Iterator<Item = Live>) {
        let mut state = self.state.lock();
        self.copy_live(None);
        state.live = None;
        state.lives.clear();
        state.lives.extend(lives);
        state.dispatched = true;
        state.stale();
    }

    /// Puts the device on a specific tick of its own domain.
    fn sync_to_tick(&self, id: LazyId, tick: u64) -> SchedResult<u64> {
        let mut spins = 0u32;
        let (mut device, from) = loop {
            let mut state = self.state.lock();
            let Some(device) = state.device.as_ref() else {
                drop(state);
                self.wait_for_the_other_thread(id, &mut spins)?;
                continue;
            };
            let from = device.current_tick();
            if tick <= from {
                return Ok(from);
            }
            state.vacate();
            self.dirty.store(true, AtomicOrdering::Relaxed);
            let device = state.device.take().expect("borrowed successfully above");
            break (device, from);
        };
        device.advance_to(tick);
        let to = device.current_tick();
        self.state.lock().device = Some(device);
        if to < from {
            return Err(SchedError::NonMonotonicDevice {
                device: id,
                from,
                to,
            });
        }
        Ok(to)
    }

    /// The device's own next event, if it has one and it is registered.
    ///
    /// Like [`LazySlot::current_tick`] this asks the device under the slot's
    /// leaf lock, which is why [`LazyDevice::next_event_tick`] may not take one
    /// of its own.
    fn next_event_tick(&self) -> Option<u64> {
        let state = self.state.lock();
        state.device.as_ref().and_then(|d| d.next_event_tick())
    }

    /// [`LazySlot::next_event_tick`] for
    /// [`LazyDevice::next_read_change_tick`].
    fn next_read_change_tick(&self) -> Option<u64> {
        if let Some(device) = self.peek.as_ref().and_then(Weak::upgrade) {
            return device.next_read_change_tick();
        }
        let state = self.state.lock();
        state
            .device
            .as_ref()
            .and_then(|d| d.next_read_change_tick())
    }

    /// Where the device has simulated up to, advancing nothing.
    fn current_tick(&self, id: LazyId) -> SchedResult<u64> {
        let state = self.state.lock();
        state
            .device
            .as_ref()
            .map(|d| d.current_tick())
            .ok_or(SchedError::LazyDeviceBusy(id))
    }
}

/// A device's own end of its [`LazyHandle`]: where the handle is kept, and
/// what lets an access that needs no catch-up find that out without a lock.
///
/// # What it replaces
///
/// A lazily-advanced device catches itself up before every guest access
/// ([`LazyHandle::sync`]), and it is handed its handle after it is built
/// ([`Device::attach_lazy`](crate::device::Device::attach_lazy)), so the
/// handle lives in a `Mutex<Option<LazyHandle>>` and each access pays for
/// that lock, a reference count up and down, the slot's own lock and a
/// virtual call to ask the device where it stands — and then, because the
/// access was noted ([`TickCursor::settle`]), for the slot's lock again when
/// the core asks whether the device's next event moved. On a status register
/// polled in a loop that is some three hundred host instructions an access to
/// learn, nearly every time, that nothing has to happen: a 32 768 Hz device
/// polled by a 64 MHz core has a new tick to reach on one access in several
/// hundred.
///
/// So the link keeps two facts the scheduler maintains and the device reads
/// with plain loads.
///
/// # *Caught up* — [`LazyLink::sync`]
///
/// Set after a catch-up that left the device at or past its target, and true
/// until something moves the target past where the device stands. Everything
/// that can is accounted for:
///
/// * the scheduler publishing a new position for the domain, which every
///   advance of virtual time does;
/// * a live view being armed or dropped around a runnable's `run` call;
/// * the executing runnable *reaching the tick that converts to the device's
///   next one* — worked out when the fact is set, and held by the runnable's
///   cursor as a second deadline beside the devices' own events, so that
///   publishing a position is still one comparison ([`TickCursor::set`]);
/// * the device standing somewhere earlier than it did — a restored
///   snapshot — which is why [`LazyLink::sync`] is given the device's tick.
///
/// A round that really runs two runnables at once never sets it.
///
/// # *Looked at* — [`LazyLink::settle`]
///
/// The core that made an access asks afterwards whether the device's next
/// event moved, and is answered from the events of the devices marked as
/// accessed. An event that has not changed since it was last looked at has
/// nothing to add — that is the first thing the look itself checks — so the
/// link remembers which event the stop view of the `run` call under way last
/// read, and the device marks itself only when the event it has *after* the
/// access is another one. A new `run` call has seen nothing, so the first
/// access of each is marked as it always was.
///
/// # Using it
///
/// ```ignore
/// fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
///     let res = self.read_register(offset, dst, attrs);
///     self.lazy.settle(self.next_event_tick());
///     res
/// }
///
/// fn read_register(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
///     // ... what is refused before the device is looked at ...
///     if !attrs.debug {
///         self.lazy.sync(self.current_tick());
///     }
///     // ... the access ...
/// }
/// ```
///
/// Both halves, for every guest access that used to call
/// [`LazyHandle::sync`]: `sync` alone would lose the rule that a device armed
/// in the middle of a round ends the round at its event. `settle` does
/// nothing unless a `sync` is owed one, so it goes at the end of the access
/// whichever way the access went, and it must be given exactly what the
/// device's [`next_event_tick`](crate::device::Device::next_event_tick)
/// answers. A catch-up that is not an access with an end — a wire's sink —
/// is [`LazyLink::sync_marked`], which is the handle's own `sync`.
///
/// # A device that can take itself there — [`LazyLink::sync_with`]
///
/// *Caught up* is no use to a device whose tick is about as long as the
/// runnable's: a timer on the core's own clock has a new tick to reach on
/// every access, so it is never told it is caught up and pays for the slot
/// every time. But such a device usually knows that nothing happens between
/// where it stands and its next event, and can put itself on any tick short
/// of that by arithmetic. All it lacks is the tick.
///
/// [`LazyLink::target`] is that tick: where a catch-up now would aim, worked
/// out from a copy of what the slot works it out from — the published
/// position, and the live view with the executing runnable's cursor — which
/// the link takes once and keeps until the slot says it has changed. And
/// [`LazyLink::sync_with`] is [`LazyLink::sync`] for a device with a way of
/// its own to get there: it hands the target to the device and goes to the
/// slot only when the device declines.
///
/// Derived state, all of it: nothing here is in a snapshot.
pub struct LazyLink {
    handle: Mutex<Option<LazyHandle>>,
    gate: Arc<LazyGate>,
    /// What [`LazySlot::sync_as`] takes its target from, as the slot had it
    /// when [`LazyGate::aimed`] was last set. Meaningless while that is clear.
    aim: Mutex<Option<Aim>>,
}

/// A link's copy of the two things a slot's catch-up target is made of.
#[derive(Debug, Clone)]
struct Aim {
    present: u64,
    live: Option<Live>,
    /// Where the runnable that last asked stands in the device's domain
    /// ([`LazyLink::accessor_tick`]), while its read view is the one this
    /// was copied out of. Only ever set with `live` empty.
    reader: Option<ReaderLine>,
}

/// One runnable's line through a device's domain, copied out of its read
/// view so that the device's link can follow it without the view's lock.
#[derive(Debug, Clone)]
struct ReaderLine {
    cursor: TickCursor,
    /// `cursor`'s count of views when the line was copied.
    views: u64,
    base_cursor: u64,
    line: ReadLine,
}

impl ReaderLine {
    #[inline]
    fn current(&self, requester: u32) -> bool {
        self.cursor.requester() == requester
            && self.cursor.inner.views.load(AtomicOrdering::Relaxed) == self.views
    }

    /// Convert a device deadline to an absolute requester tick. In
    /// particular, a capped read view cannot stall beyond the round.
    #[inline]
    fn reach(&self, until: u64) -> Option<u64> {
        Some(self.base_cursor.saturating_add(self.line.reach(until)?))
    }

    /// Where an access carrying `requester` stands now, if this line is that
    /// runnable's and its view has not been replaced since.
    #[inline]
    fn at(&self, requester: u32) -> Option<u64> {
        if !self.current(requester) {
            return None;
        }
        let elapsed = self.cursor.get().saturating_sub(self.base_cursor);
        Some(self.line.at(elapsed))
    }
}

impl Aim {
    /// The target, exactly as [`LazySlot::sync_as`] computes it.
    #[inline]
    fn target(&self) -> u64 {
        match &self.live {
            Some(live) => self.present.max(live.present()),
            None => self.present,
        }
    }

    /// Whether a device found standing at its target could be told it is
    /// *caught up* for a while ([`LazySlot::freshen`]): always between
    /// rounds, and inside one when its tick lasts long enough.
    #[inline]
    fn rests(&self) -> bool {
        match &self.live {
            Some(live) => live.ratio.den >= live.ratio.num.saturating_mul(QUIET_MIN),
            None => true,
        }
    }
}

impl fmt::Debug for LazyLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyLink")
            .field("gate", &self.gate)
            .finish_non_exhaustive()
    }
}

impl Default for LazyLink {
    fn default() -> LazyLink {
        LazyLink::new()
    }
}

impl LazyLink {
    /// A link with no handle yet: every [`LazyLink::sync`] is a no-op until
    /// one is attached, as it is for a device on a machine that does not
    /// advance it lazily.
    #[must_use]
    pub fn new() -> LazyLink {
        LazyLink::with_rank(crate::sync::LockRank::LEAF)
    }

    /// The same, keeping the handle under a lock of `rank` — for a device
    /// that takes the handle out while it holds another leaf.
    #[must_use]
    pub fn with_rank(rank: crate::sync::LockRank) -> LazyLink {
        LazyLink {
            handle: Mutex::with_rank(rank, None),
            gate: Arc::new(LazyGate::default()),
            aim: Mutex::with_rank(rank, None),
        }
    }

    /// Keep `handle`, and let its slot tell this link what it knows. What
    /// [`Device::attach_lazy`](crate::device::Device::attach_lazy)
    /// calls.
    pub fn attach(&self, handle: LazyHandle) {
        self.gate.owed.store(0, AtomicOrdering::Relaxed);
        self.gate.fresh.store(false, AtomicOrdering::Relaxed);
        self.gate.aimed.store(false, AtomicOrdering::Relaxed);
        self.gate.seen_valid.store(false, AtomicOrdering::Relaxed);
        handle
            .slot
            .set_quiet(!self.gate.loud.load(AtomicOrdering::Relaxed));
        handle.slot.state.lock().gate = Some(Arc::clone(&self.gate));
        *self.handle.lock() = Some(handle);
    }

    /// Whether a scheduler has attached a handle to this link.
    /// Use this when an unconnected device must skip an access charge.
    #[inline]
    #[must_use]
    pub fn is_attached(&self) -> bool {
        // A cached view can only come from an attached handle.
        self.gate.aimed.load(AtomicOrdering::Relaxed) || self.handle.lock().is_some()
    }

    /// The handle, if one was attached: for everything that is not the
    /// per-access catch-up.
    #[must_use]
    pub fn handle(&self) -> Option<LazyHandle> {
        self.handle.lock().clone()
    }

    /// [`LazyHandle::set_quiet`], for a device that says it every time it
    /// works out its next event: a word that repeats the last one costs a
    /// load, and one given before the handle is attached is handed to the
    /// slot by [`LazyLink::attach`].
    ///
    /// Takes the link's lock when the word changes, so call it with no lock
    /// of rank [`LockRank::LEAF`](crate::sync::LockRank::LEAF) or
    /// above held (the link's rank, if it was made
    /// [`LazyLink::with_rank`]). Calls that can race must be ordered by the
    /// device, as one under its own state lock is.
    pub fn set_quiet(&self, quiet: bool) {
        if self.gate.loud.load(AtomicOrdering::Relaxed) != quiet {
            return;
        }
        self.gate.loud.store(!quiet, AtomicOrdering::Relaxed);
        if let Some(handle) = self.handle.lock().as_ref() {
            handle.set_quiet(quiet);
        }
    }

    /// Whether a [`LazyHandle::sync`] now would advance nothing, for a
    /// device standing at `tick`.
    #[inline]
    #[must_use]
    pub fn caught_up(&self, tick: u64) -> bool {
        self.gate.fresh.load(AtomicOrdering::Relaxed)
            && tick >= self.gate.at.load(AtomicOrdering::Relaxed)
    }

    /// Bring the device up to date before a guest access:
    /// [`LazyHandle::sync`] with [`AccessKind::Guest`], skipped when it is
    /// known to advance nothing. `tick` is where the device stands, its
    /// [`current_tick`](crate::device::Device::current_tick).
    ///
    /// A refusal — catch-up for this device already running further up the
    /// stack — is dropped, as every caller of the handle dropped it: the
    /// access is answered from where the device stands.
    ///
    /// Follow the access with [`LazyLink::settle`], once per call of this:
    /// that is what notes the access, and until it is called the access is
    /// owed a note.
    #[inline]
    pub fn sync(&self, tick: u64) {
        let owed = self.gate.owed.load(AtomicOrdering::Relaxed);
        self.gate
            .owed
            .store(owed.saturating_add(1), AtomicOrdering::Relaxed);
        if !self.caught_up(tick) {
            self.sync_slow();
        }
    }

    /// [`LazyLink::sync`] when the device may be behind.
    #[cold]
    #[inline(never)]
    fn sync_slow(&self) {
        if let Some(handle) = self.handle() {
            let _ = handle.slot.sync_linked(handle.id);
        }
    }

    /// The tick a [`LazyLink::sync`] now would bring a device that is behind
    /// it to — the scheduler's published position for the device's domain,
    /// or where the executing runnable stands in it when that is further —
    /// **without bringing it there** and, after the first call since the
    /// slot's own numbers changed, without the slot's lock.
    ///
    /// `None` when nothing can say: no handle is attached, the round is a
    /// dispatched one ([`ThreadingMode::Parallel`] or
    /// [`ThreadingMode::Accel`], with workers or without: the runnables are
    /// entitled to execute at once, and a device asking which kind of round
    /// it is in gets the same answer either way), or the device is out of
    /// its slot
    /// because its own catch-up is running further up the stack — the case
    /// in which [`LazyLink::sync`] is refused and the access is answered
    /// from where the device stands.
    ///
    /// The answer is good for this instant only: the runnable moves.
    #[inline]
    #[must_use]
    pub fn target(&self) -> Option<u64> {
        self.aimed().map(|(target, _)| target)
    }

    /// [`LazyLink::target`], and whether a device already there could be
    /// told so ([`Aim::rests`]).
    #[inline]
    fn aimed(&self) -> Option<(u64, bool)> {
        if !self.gate.aimed.load(AtomicOrdering::Relaxed) {
            return self.take_aim();
        }
        let aim = self.aim.lock();
        aim.as_ref().map(|aim| (aim.target(), aim.rests()))
    }

    /// Copy the slot's numbers, when the copy held is not known to be them.
    #[cold]
    #[inline(never)]
    fn take_aim(&self) -> Option<(u64, bool)> {
        let handle = self.handle()?;
        // Not where two runnables execute at once: the copy would be read
        // while another thread's access replaced it. As [`LazySlot::freshen`].
        if handle.slot.contended.load(AtomicOrdering::Relaxed) {
            return None;
        }
        let aim = {
            let state = handle.slot.state.lock();
            state.device.as_ref()?;
            // Nor where a dispatched round armed the views: the target
            // depends on the thread that asks ([`LazyState::dispatched`]).
            if state.dispatched {
                return None;
            }
            // Under the slot's lock, so that whatever changes the numbers
            // next clears it after this has set it.
            self.gate
                .live
                .store(state.live.is_some(), AtomicOrdering::Relaxed);
            self.gate.aimed.store(true, AtomicOrdering::Relaxed);
            Aim {
                present: state.present,
                live: state.live.clone(),
                reader: None,
            }
        };
        let answer = (aim.target(), aim.rests());
        // The old copy is dropped outside the lock: it holds a cursor.
        let old = self.aim.lock().replace(aim);
        drop(old);
        Some(answer)
    }

    /// [`LazyLink::sync`] for a device that can bring itself up to date
    /// between two of its own events. `tick` is where it stands.
    ///
    /// When the device is behind, `coast` is handed the tick a catch-up
    /// would bring it to ([`LazyLink::target`]). It either puts the device
    /// on **exactly** that tick, in exactly the state
    /// [`advance_to`](crate::device::Device::advance_to) would have
    /// left it in, and returns `true` — or changes nothing and returns
    /// `false`, and the device is caught up through its slot as
    /// [`LazyLink::sync`] always did it. A device declines whenever
    /// something lies between it and the target that the slot's walk would
    /// have stopped at: its own next event, above all.
    ///
    /// Nothing else differs. The access is owed its [`LazyLink::settle`],
    /// the device's events are still delivered by the slot — the runnable's
    /// cursor catches every device up when it reaches one — and a device
    /// whose catch-up is already running further up the stack is left where
    /// it stands.
    ///
    /// `coast` is called with no lock of the link's held, and a `true` from
    /// it is the last thing that happens here: a device may come back from
    /// it holding the lock it coasted under, for the access that follows. A
    /// `false` is followed by the slot's catch-up, which calls into the
    /// device, so that one must have let go.
    #[inline]
    pub fn sync_with(&self, tick: u64, coast: impl FnOnce(u64) -> bool) {
        let owed = self.gate.owed.load(AtomicOrdering::Relaxed);
        self.gate
            .owed
            .store(owed.saturating_add(1), AtomicOrdering::Relaxed);
        if self.caught_up(tick) {
            return;
        }
        if let Some((target, rests)) = self.aimed() {
            if target <= tick {
                if rests {
                    // Nothing to advance, and the slot can say for how
                    // long: the accesses after this one are two loads.
                    self.sync_slow();
                }
                return;
            }
            if coast(target) {
                return;
            }
        }
        self.sync_slow();
    }

    /// Where the guest access carrying `requester` happens in this device's
    /// domain, when that is somewhere catch-up did not put the device —
    /// [`LazyHandle::writer_tick`], for a device that asks on **every**
    /// access and so cannot pay three locks for the answer.
    ///
    /// `None` is the answer on every round of a board whose processor has
    /// its crystal to itself: the device is live-armed with the accessor's
    /// own cursor and catch-up has already put it at the access. The link
    /// knows that from its copy of the slot's numbers ([`LazyLink::target`]),
    /// so there it costs two loads.
    ///
    /// `Some` is the answer on a crystal the accessor shares with another
    /// runnable, for a device that asked for read views
    /// ([`LazyHandle::read_at_readers`]): the accessor's own position, never
    /// below where the scheduler last published the device. The first such
    /// access of a `run` call finds the accessor's line the way the handle
    /// does — the slot's lock, the cursor's — and keeps a copy beside the
    /// slot's numbers; the accesses after it follow the copy under the
    /// link's own lock, which is the one [`LazyLink::sync_with`] takes. The
    /// copy is dropped with the slot's numbers, when a position is published
    /// or a live view armed, and is not used once the runnable's read view
    /// has been replaced.
    ///
    /// One case differs from the handle's method: a device that is out of its
    /// slot, because its own catch-up is running further up the stack, is
    /// answered `None`. Its position is in flight, and the access is answered
    /// from where the device stands — what [`LazyLink::sync`] does with the
    /// same refusal.
    ///
    /// `requester` is the raw value of
    /// [`MemAttrs::requester`](crate::space::MemAttrs). Call it with no
    /// lock of the device's held.
    #[inline]
    #[must_use]
    pub fn accessor_tick(&self, requester: u32) -> Option<u64> {
        if self.gate.aimed.load(AtomicOrdering::Relaxed) {
            if self.gate.live.load(AtomicOrdering::Relaxed) {
                return None;
            }
            let aim = self.aim.lock();
            if let Some(aim) = aim.as_ref()
                && let Some(seen) = aim.reader.as_ref().and_then(|r| r.at(requester))
            {
                return Some(seen.max(aim.present));
            }
        }
        self.accessor_slow(requester)
    }

    /// Hold an access until this device reaches `until` in its own
    /// clock domain, as [`LazyHandle::stall_requester`] does.
    ///
    /// A bridge charging every transfer can reuse the live view or the
    /// reader line established by [`LazyLink::accessor_tick`]. Without
    /// a current view for this requester, use the handle directly.
    /// Returns false when the access cannot be charged, including for
    /// anonymous accesses or a link without a handle. Call with no device
    /// lock held.
    pub fn stall_requester(&self, requester: u32, until: u64) -> bool {
        if requester == 0 {
            return false;
        }
        if self.gate.aimed.load(AtomicOrdering::Relaxed) {
            let aim = self.aim.lock();
            if let Some(aim) = aim.as_ref() {
                if let Some(live) = &aim.live
                    && live.cursor.requester() == requester
                    && live.ratio.num != 0
                {
                    live.cursor.stall_if_ahead(live.reach(until));
                    return true;
                }
                if let Some(reader) = &aim.reader
                    && reader.current(requester)
                {
                    let Some(target) = reader.reach(until) else {
                        return false;
                    };
                    reader.cursor.stall_if_ahead(target);
                    return true;
                }
            }
        }
        self.handle()
            .is_some_and(|handle| handle.stall_requester(requester, until))
    }

    /// [`LazyLink::accessor_tick`] when the link holds no line to follow.
    #[cold]
    #[inline(never)]
    fn accessor_slow(&self, requester: u32) -> Option<u64> {
        if !self.gate.aimed.load(AtomicOrdering::Relaxed) {
            // Refused where two runnables execute at once and for a device
            // out of its slot; the questions below are then asked of the
            // slot itself, every time.
            let _ = self.take_aim();
            if self.gate.aimed.load(AtomicOrdering::Relaxed)
                && self.gate.live.load(AtomicOrdering::Relaxed)
            {
                return None;
            }
        }
        let handle = self.handle()?;
        let cursor = handle.slot.readers.cursor_of(requester)?;
        let present = {
            let state = handle.slot.state.lock();
            state.device.as_ref()?;
            if state.live_of(&cursor).is_some() {
                return None;
            }
            state.present
        };
        let reader = cursor.line_in(handle.id)?;
        let seen = reader.at(requester)?;
        // Kept only beside numbers known to be the slot's: `aimed` says the
        // copy is, and is cleared by whatever changes them next.
        if self.gate.aimed.load(AtomicOrdering::Relaxed) {
            let old = self
                .aim
                .lock()
                .as_mut()
                .and_then(|aim| aim.reader.replace(reader));
            // Dropped outside the lock: it holds a cursor.
            drop(old);
        }
        Some(seen.max(present))
    }

    /// [`LazyHandle::sync`] with [`AccessKind::Guest`], whole: the catch-up,
    /// skipped when it is known to advance nothing, **and** the note that
    /// the device was reached. For a caller that is not an access with an
    /// end to call [`LazyLink::settle`] at — a wire's sink catching the
    /// device up before it applies a new level.
    pub fn sync_marked(&self, tick: u64) {
        let Some(handle) = self.handle() else {
            return;
        };
        handle.slot.touch();
        if !self.caught_up(tick) {
            let _ = handle.slot.sync_linked(handle.id);
        }
    }

    /// After a guest access: say what the device's next event now is, so
    /// that the runnable that made the access is asked to end its round
    /// there if the event is new ([`TickCursor::settle`]).
    ///
    /// `event` is the device's
    /// [`next_event_tick`](crate::device::Device::next_event_tick), as
    /// it stands once the access is done.
    ///
    /// Does nothing unless a [`LazyLink::sync`] is owed one, so it may be
    /// called at the end of an access whichever way the access went: an
    /// access refused before it caught the device up notes nothing, as it
    /// never did.
    #[inline]
    pub fn settle(&self, event: Option<u64>) {
        let owed = self.gate.owed.load(AtomicOrdering::Relaxed);
        if owed == 0 {
            return;
        }
        self.gate.owed.store(owed - 1, AtomicOrdering::Relaxed);
        let event = event.unwrap_or(u64::MAX);
        if self.gate.seen_valid.load(AtomicOrdering::Relaxed)
            && self.gate.seen.load(AtomicOrdering::Relaxed) == event
        {
            return;
        }
        self.settle_slow();
    }

    /// [`LazyLink::settle`] when the event has not been looked at.
    #[cold]
    #[inline(never)]
    fn settle_slow(&self) {
        if let Some(handle) = self.handle() {
            handle.event_moved();
        }
    }
}

/// A shared handle to one lazily-advanced device: sync-on-access from a path
/// that cannot reach the scheduler.
///
/// This is what makes `ROADMAP.md` §4.2's sync-on-access implementable. The
/// path that must trigger catch-up is `MemOps::read`, which takes `&self` and
/// runs with the bus's own lock held, several frames below the run loop that
/// owns the scheduler. A handle is cloned to the mapping when the machine is
/// realized, and thereafter the access path calls [`LazyHandle::sync`] with no
/// borrow of, and no lock shared with, the scheduler.
///
/// # Lock order
///
/// [`LockRank::SCHED`](crate::sync::LockRank::SCHED) sits **above**
/// [`LockRank::BUS`](crate::sync::LockRank::BUS): a bus access that
/// reached back for a scheduler-ranked lock would invert the ladder, and two
/// CPUs doing it on different buses is a textbook deadlock. So nothing on this
/// path takes one. The only lock involved is the slot's own leaf, held across a
/// move and nothing else.
///
/// # What it is not
///
/// The tick it catches up to is the one the scheduler last published, which it
/// does every time it advances virtual time. Within a quantum a runnable's own
/// progress is not yet in the clock forest — the forest is advanced from the
/// runnable's report, after it returns — so a handle used from inside a
/// runnable's execution sees that runnable's position at the start of the
/// quantum. Bounding the quantum by the next event is what keeps that honest;
/// resolving it properly means letting a runnable report progress *as* it runs,
/// which is a change to [`Runnable`] and not to this type.
#[derive(Debug, Clone)]
pub struct LazyHandle {
    id: LazyId,
    slot: Arc<LazySlot>,
}

impl LazyHandle {
    /// The device's handle in its scheduler.
    #[inline]
    pub const fn id(&self) -> LazyId {
        self.id
    }

    /// The clock domain the device is counted in.
    #[inline]
    pub fn domain(&self) -> DomainId {
        self.slot.domain
    }

    /// Brings the device up to date before an access, and returns the tick it
    /// is now at.
    ///
    /// [`AccessKind::Debug`] advances nothing — a debugger read must not move a
    /// device's clock any more than it may pop a FIFO (`ROADMAP.md` §15,
    /// invariant 5).
    ///
    /// # Errors
    ///
    /// [`SchedError::LazyDeviceBusy`] if catch-up for this device is already
    /// running further up the stack, or [`SchedError::NonMonotonicDevice`] if
    /// the device reports going backwards.
    pub fn sync(&self, kind: AccessKind) -> SchedResult<u64> {
        if kind == AccessKind::Guest {
            // The access this is for may give the device an event the round
            // was not bounded by; see [`TickCursor::settle`].
            self.slot.touch();
        }
        self.slot.sync(self.id, None, kind)
    }

    /// Say that this device's next event has moved **without an access to
    /// it**: a clock gate another device's register opened, a trigger input
    /// that started a counter.
    ///
    /// An access is what ordinarily gives a device an event in the middle of
    /// a round, and [`LazyHandle::sync`] notes one by itself. This is for the
    /// other way one appears — the write went to a different device, which
    /// then drove a wire — so that the runnable whose write it was still ends
    /// its round at the new event ([`TickCursor::settle`]) rather than at the
    /// end the round was given before the event existed. Called from the
    /// device's own sink, after its critical section; it takes no lock.
    pub fn event_moved(&self) {
        self.slot.touch();
    }

    /// Say whether the device is, **for now**, quiet between its events in
    /// the sense of [`LazyDevice::quiet_between_events`] — for a device that
    /// keeps that promise only while idle.
    ///
    /// A DMA engine moves memory between its events as its credit pays for
    /// it, and a core reading the memory does not catch it up: while a
    /// transfer runs it must be caught up at every round's close, as a device
    /// that never declared. Idle, nothing of it moves, and a close may pass
    /// it by. Such a device declares `quiet_between_events` and calls this
    /// with `false` when work starts and `true` when it ends — from wherever
    /// it works out its next event, since that is where it learns either.
    ///
    /// Turning quiet off notes the device as reached, so the next close
    /// catches it up and reads its event again; turning it on needs nothing,
    /// since a device that was caught up every round while loud is where a
    /// close left it. Says nothing for a device that did not declare: that
    /// one is caught up at every close regardless. Takes no lock.
    pub fn set_quiet(&self, quiet: bool) {
        self.slot.set_quiet(quiet);
    }

    /// Whether an event this device takes on in the middle of a round can
    /// end the `run` call of the runnable whose access caused it
    /// ([`TickCursor::settle`]): true under [`ThreadingMode::Deterministic`]
    /// and [`ThreadingMode::Parallel`], whose rounds build the view that
    /// answers, and false under [`ThreadingMode::Accel`], where the event is
    /// delivered at the round's end however early it fell.
    ///
    /// Under `Parallel` the runnable that caused the event stops there and
    /// the others, already in flight, run on to the round's planned end, so
    /// a change the device makes at the event reaches them at the round's
    /// close — what a change any one processor makes has always reached the
    /// others at in that mode.
    ///
    /// For a device that keeps derived state it must drop **before the next
    /// instruction** — a mapping that has just stopped being true — and so
    /// may only build that state where a stop is honoured. It says nothing
    /// about the runnable: one that never asked
    /// ([`TickCursor::stop_at_new_events`]) runs its budget out in any mode.
    #[must_use]
    pub fn ends_runs(&self) -> bool {
        self.slot.ends_runs
    }

    /// Whether the round being planned runs two or more runnables on this
    /// device's crystal, taking turns (`Scheduler::shared_crystals`).
    ///
    /// Then *where a round ends* is behaviour: each runnable executes the
    /// whole round before the next, so a round an edge long and a round a
    /// frame long interleave a processor and a DMA controller differently,
    /// and the guest can tell. A device that may let an instant pass without
    /// an event — because nothing could see it — asks this from
    /// [`next_event_tick`](crate::device::Device::next_event_tick) and
    /// keeps every instant an event while it is true. Set before a round's
    /// target is planned, from the same answer the round then runs with, so
    /// the two cannot disagree; false in the dispatched modes, which plan
    /// their rounds another way.
    #[inline]
    #[must_use]
    pub fn crowded(&self) -> bool {
        self.slot.crowded.load(AtomicOrdering::Relaxed)
    }

    /// Keep `flag` equal to [`LazyHandle::crowded`] from now on.
    ///
    /// For the device that needs the answer where it may take no lock —
    /// [`LazyDevice::next_event_tick`] is asked under the slot's — and so
    /// cannot reach its handle there. The device owns the flag and reads it;
    /// the scheduler writes it, before the round whose target it decides.
    pub fn mirror_crowded(&self, flag: Arc<AtomicBool>) {
        flag.store(self.crowded(), AtomicOrdering::Relaxed);
        self.slot.crowded_mirrors.lock().push(flag);
    }

    /// Advances the device to a specific tick of its own domain.
    ///
    /// What an event dispatcher calls when delivering a device its own
    /// scheduled event; see [`Scheduler::sync_to_tick`].
    ///
    /// # Errors
    ///
    /// As [`LazyHandle::sync`].
    pub fn sync_to_tick(&self, tick: u64) -> SchedResult<u64> {
        self.slot.sync_to_tick(self.id, tick)
    }

    /// The tick the device has simulated up to, advancing nothing.
    ///
    /// # Errors
    ///
    /// [`SchedError::LazyDeviceBusy`] if catch-up is running further up the
    /// stack, in which case the device's position is in flight and there is no
    /// answer to give.
    pub fn current_tick(&self) -> SchedResult<u64> {
        self.slot.current_tick(self.id)
    }

    /// The tick of the device's domain the scheduler last published — the
    /// target the next [`LazyHandle::sync`] will aim for.
    pub fn present_tick(&self) -> u64 {
        self.slot.state.lock().present
    }

    /// Where an input reaching the device **now** — a wire edge, a level a
    /// pin was driven to — happens in its domain: the position of the
    /// runnable whose instruction drove it, when the scheduler can say, and
    /// otherwise where it last published the device.
    ///
    /// # What it is for
    ///
    /// A sink that timestamps edges — a single-wire receiver measuring a
    /// pulse, a decoder telling a zero from a one by the gap between two
    /// falls — needs the instant each edge was driven. [`LazyHandle::sync`]
    /// gives that on a crystal the writer has to itself, where the device is
    /// caught up along the writer's live view, and this is then the device's
    /// own tick after the catch-up. On a crystal two runnables share — a
    /// processor and a DMA controller with a stream waiting on its request are
    /// enough — nothing is caught up past the round's start
    /// (`Scheduler::arm_live_cursors`, *Not on a shared crystal*), and every
    /// edge a core wrote in a round used to land on the round's first tick:
    /// a 60 µs wake read as 36 µs, five token edges on one tick (#201).
    ///
    /// # What a device does with it, and what it must not
    ///
    /// What [`LazyHandle::writer_tick`] says of a write that arms an interval,
    /// for the same reason: **fold it into the arithmetic; never advance to
    /// it.** Stamp the edge with `input_tick().max(own tick)` and keep the
    /// device's own tick where catch-up left it. An event the edge starts is
    /// then an absolute tick ahead of every runnable, which bounds a round,
    /// or ends this runnable's `run` call where it falls
    /// ([`TickCursor::settle`]: a device with a read view places its events
    /// from where its writer stood). Never from inside the device's own
    /// [`LazyDevice::advance_to`], whose present is the tick it is being
    /// advanced to and not the executing runnable's.
    ///
    /// # Where the answer comes from
    ///
    /// *The executing runnable* is the one whose `run` call the calling host
    /// thread is inside: the one the deterministic round records, or in a
    /// dispatched round, where several execute at once, the one the round
    /// recorded on this thread (`Readers::on_this_thread`) — an edge is
    /// driven by an instruction, and the instruction runs on its runnable's
    /// thread.
    ///
    /// * The device is caught up along the executing runnable's live view:
    ///   that view's position, which is where `sync` has just put it.
    /// * Otherwise the executing runnable's read view, which the device must
    ///   have asked for ([`LazyHandle::read_at_readers`]) — the line
    ///   [`LazyHandle::reader_tick`] reads, so the exact count on the
    ///   runnable's own crystal, lead included, and nothing on a crystal
    ///   another runnable drives.
    /// * Otherwise — between `run` calls, on a host thread inside none, or
    ///   with no line — the published position, which is what every edge
    ///   was stamped with before this existed. Between `run` calls that is
    ///   exact: the machine stands where its last round closed, and that is
    ///   what was published.
    ///
    /// Never below the published position. The answer depends on the
    /// executing runnable's own position and nothing else, so it is the same
    /// however the run was cut, and the same in both threading modes. That
    /// holds for the stamp; a device that **advances** to it on a crystal
    /// two runnables share carries itself past the other one, which in a
    /// dispatched round may be executing the start of the round at that
    /// instant. Folding it in, as above, is what keeps that from happening.
    pub fn input_tick(&self) -> u64 {
        // Asked first and cloned out: the readers' lock and the slot's are
        // both leaves.
        let writer = self.slot.readers.on_this_thread();
        let present = {
            let state = self.slot.state.lock();
            // A view armed with somebody else's cursor — a dispatched round,
            // with the edge driven from a runnable on another crystal — says
            // nothing about this one.
            let live = match &writer {
                Some(cursor) => state.live_of(cursor),
                None => state.live.as_ref(),
            };
            if let Some(live) = live {
                return state.present.max(live.present());
            }
            state.present
        };
        writer
            .and_then(|cursor| cursor.tick_in(self.id, cursor.get()))
            .map_or(present, |seen| seen.max(present))
    }

    /// Ask for this device's domain to be in every runnable's read view, so
    /// that [`LazyHandle::reader_tick`] and [`TickCursor::tick_in`] can answer
    /// for it.
    ///
    /// A device calls this from
    /// [`Device::attach_lazy`](crate::device::Device::attach_lazy) when it
    /// has a register whose value is a pure function of time — a free-running
    /// counter — and wants it read where the reader stands rather than where
    /// the device was last caught up to. Opt-in rather than universal because
    /// a line costs a little per runnable per round, and a board with no such
    /// register should not pay it. Asked at realize, so a machine rebuilt to
    /// take a snapshot asks for exactly what the saved one did.
    pub fn read_at_readers(&self) {
        self.slot
            .read_at_readers
            .store(true, AtomicOrdering::Relaxed);
    }

    /// Ask for the runnables on this device's crystal to take their turn
    /// **after** every other runnable in each deterministic round.
    ///
    /// # What it is for
    ///
    /// A device that is the near end of a link from another chip — the pads
    /// of a co-processor that a main processor bit-bangs (`i2c.bridge`) — is
    /// driven from a crystal that is not its own. The deterministic round
    /// runs each runnable from where it stands to the round's target, one
    /// after another, and the round-robin decides who goes first. When the
    /// co-processor goes first it executes the whole round before the main
    /// processor's first edge reaches it, and its answer to that edge — a
    /// clock stretch it ends once its firmware has looked — comes no sooner
    /// than the next round, up to a quantum after the edge. A bit-banging
    /// driver that gives up on a stretch after a few hundred microseconds
    /// gives up.
    ///
    /// Run last, the co-processor never stands ahead of a processor on
    /// another crystal while that one executes, so whatever reaches it can
    /// still be answered within the round: the device ends the sender's turn
    /// where the answer is needed ([`LazyHandle::yield_executing`]) and the
    /// co-processor executes up to that instant before anyone goes on.
    ///
    /// # What it costs
    ///
    /// Nothing on a machine where no device asks — one load a round. Where
    /// one does, the order of the others is the round-robin's as before; the
    /// trailing runnables follow them in the same rotation, and a runnable
    /// asleep still goes after both ([`Runnable::parked`]).
    /// [`ThreadingMode::Parallel`] and [`ThreadingMode::Accel`] ignore it:
    /// their runnables are in flight together.
    ///
    /// Asked at realize, from
    /// [`Device::attach_lazy`](crate::device::Device::attach_lazy), so
    /// a machine rebuilt to take a snapshot orders its turns exactly as the
    /// saved one did; the order is in no snapshot.
    pub fn trail(&self) {
        self.slot.trails.store(true, AtomicOrdering::Relaxed);
        self.slot
            .readers
            .trailing
            .store(true, AtomicOrdering::Relaxed);
    }

    /// End the turn of the runnable executing **now** at the instruction
    /// making this access, so that every runnable still to take its turn in
    /// this round — this device's own crystal's among them — executes up to
    /// that instant before anyone goes further. Returns whether a turn was
    /// asked to end.
    ///
    /// # What it is for
    ///
    /// Bringing this device's side of a link up to the time of the other
    /// side, when the other side has done something that only this side's
    /// firmware can answer and is about to wait for the answer: an I²C
    /// target that stretches SCL until its software has looked
    /// (`i2c.bridge`). Without it the sender's turn runs on to the round's
    /// end — up to a quantum — polling a line that nothing in the round can
    /// release, because what would release it has not had its turn. With
    /// [`LazyHandle::trail`] the device's own runnables are always among
    /// those still to come.
    ///
    /// The round then ends at the instant the sender stopped on, as it ends
    /// at an event a device takes on mid-round ([`TickCursor::settle`]),
    /// and the next round starts from there. Deterministic: where the turn
    /// ends is the sender's own instruction boundary.
    ///
    /// # When it does nothing
    ///
    /// `false` outside a deterministic round's `run` call (between rounds,
    /// from a round's close, under [`ThreadingMode::Parallel`] or
    /// [`ThreadingMode::Accel`]), and for a runnable that took no stop view
    /// ([`TickCursor::stop_at_new_events`]), which runs its budget out as it
    /// always did. A device calls it for an input from another crystal;
    /// called from its own crystal's runnable it only ends that turn early.
    /// Takes no lock but the readers' leaf.
    pub fn yield_executing(&self) -> bool {
        self.slot
            .readers
            .executing()
            .is_some_and(|cursor| cursor.yield_turn())
    }

    /// Where the runnable whose accesses carry `requester` stands in this
    /// device's domain, **without moving the device** — or where the scheduler
    /// last published the device, when that is further or when no runnable can
    /// answer.
    ///
    /// For a register that is a pure function of time, read through an access:
    /// `MTIME` in the CLINT's window is the case it exists for. The device
    /// answers from `max(its own tick, this)` and changes nothing, so two
    /// processors on one crystal each read the counter at their own position
    /// and neither can drag the device — or its comparators — into the other's
    /// future. [`TickCursor::tick_in`] has how the position is computed and
    /// why it never runs backwards from one round to the next.
    ///
    /// `requester` is the raw value of
    /// [`MemAttrs::requester`](crate::space::MemAttrs): this module stays
    /// independent of `core::space`, as [`AccessKind`] does. Zero — an
    /// anonymous access — finds nobody.
    pub fn reader_tick(&self, requester: u32) -> u64 {
        let present = self.slot.state.lock().present;
        self.slot
            .readers
            .cursor_of(requester)
            .and_then(|cursor| cursor.tick_in(self.id, cursor.get()))
            .map_or(present, |seen| seen.max(present))
    }

    /// Where a **write** from the runnable whose accesses carry `requester`
    /// happens in this device's domain, when that is somewhere catch-up could
    /// not put the device — or `None` when the write happens where the device
    /// already stands, which is where every write used to be applied.
    ///
    /// # What it is for
    ///
    /// A write that *arms* something — a local APIC's initial count, an 8254
    /// count, an HPET's enable bit — starts an interval, and an interval
    /// starts at the instruction that wrote it. On a crystal two runnables
    /// share, neither has a live view (`Scheduler::arm_live_cursors`, *Not on a
    /// shared crystal*), so the device stands where the round began while
    /// the writer may be most of a round further on, and a timer applied at
    /// the device's own tick fires up to a round **early** against the
    /// instruction that armed it. Measured from the arming instruction to the
    /// handler on `pc-apic`, a 12 500-cycle alarm arrived after 3 659 (APIC),
    /// 3 494 (HPET) and 3 565 (8254) cycles.
    ///
    /// # What a device does with it, and what it must not
    ///
    /// **Fold it into the arithmetic; never advance to it.** The answer is
    /// usually ahead of the device, and nothing may carry a device past a
    /// runnable that has not reached that point — the other processor on the
    /// crystal may still be executing the start of this round. So a device
    /// keeps its own tick and records that the interval *begins* at the
    /// writer's tick: the APIC adds the distance to its countdown, the 8254
    /// delays the clock pulse that loads the count, the HPET holds a counter
    /// it was told to start until then. The device's next event is then an
    /// absolute tick in the future of everyone — the writer's position plus
    /// the interval — which the scheduler already knows how to wait for: it
    /// bounds a later round there (`Scheduler::natural_target`) and
    /// delivers the event when that round closes, with every runnable at the
    /// instant. Nothing fires early for anyone, because nothing fires before
    /// the round that ends on its instant; and nothing moved in between.
    ///
    /// # When it is `None`
    ///
    /// * The device is live-armed with **this writer's own** cursor: catch-up
    ///   before the access already put it at the writer's cycle, which is how
    ///   a one-processor board has always applied a write. Answering there
    ///   too would round the same position a second way (the read line keeps
    ///   a remainder the live view drops) and could move an arming by a tick — on
    ///   exactly the boards whose arming was already exact.
    /// * The requester is anonymous or bound to nobody, there is no `run` call
    ///   in progress, or the device did not ask for read views
    ///   ([`LazyHandle::read_at_readers`]): nothing can say where the writer
    ///   stands, and the write lands where the device is.
    ///
    /// Otherwise it is the writer's position as [`LazyHandle::reader_tick`]
    /// computes it — the same line, the same cap at the round's end — and
    /// never below where the scheduler last published the device. The
    /// device may still stand a tick further than that (an event delivered at
    /// a round's close lands ahead of its tree by less than a tick), so it
    /// takes the larger of this and its own tick.
    ///
    /// The number depends on the writer's own position and nothing else, so it
    /// is the same in the deterministic and the dispatched round.
    pub fn writer_tick(&self, requester: u32) -> Option<u64> {
        // The common answer, without the lookup or the lock: the device is
        // armed live with the accessor's own cursor — a requester id names one
        // runnable's cursor — so catch-up has already put it at the access.
        let c = &self.slot.live_copy;
        if requester != 0
            && c[0].load(AtomicOrdering::Relaxed) != 0
            && c[5].load(AtomicOrdering::Relaxed) == u64::from(requester)
        {
            return None;
        }
        let cursor = self.slot.readers.cursor_of(requester)?;
        let present = {
            let state = self.slot.state.lock();
            // Its own view among a dispatched round's views counts too: the
            // access is the requester's, made on its own thread, so the
            // catch-up before it followed that view.
            if state.live_of(&cursor).is_some() {
                return None;
            }
            state.present
        };
        let seen = cursor.tick_in(self.id, cursor.get())?;
        Some(seen.max(present))
    }

    /// Stall the access the runnable whose accesses carry `requester` is
    /// making until this device's domain reaches `until` — the device has
    /// made the bus wait ([`TickCursor::stall_until`]).
    ///
    /// The device does whatever the wait was for at once, at the access, and
    /// this charges the time to the requester: catch-up has put the device at
    /// the requester's position, so the requester comes out of the access
    /// standing where the device's work ends, which is what a stalled bus
    /// does. The device's own tick is not moved; the requester's next access
    /// catches it up as any access does.
    ///
    /// Converted through the live view that catch-up used, or else the
    /// runnable's read view ([`LazyHandle::read_at_readers`]). Returns whether
    /// a stall could be charged: `false` for an anonymous requester, one
    /// outside a `run` call, or one with no line to this device — the access
    /// then completes without costing its requester anything, which is what
    /// it did before this existed. A tick the requester has already reached
    /// charges nothing and answers `true`.
    pub fn stall_requester(&self, requester: u32, until: u64) -> bool {
        let Some(cursor) = self.slot.readers.cursor_of(requester) else {
            return false;
        };
        let live = {
            let state = self.slot.state.lock();
            state
                .live_of(&cursor)
                .and_then(|live| (live.ratio.num != 0).then(|| live.reach(until)))
        };
        let target = match live {
            Some(target) => target,
            None => {
                let Some(line) = cursor.line_in(self.id) else {
                    return false;
                };
                let Some(target) = line.reach(until) else {
                    return false;
                };
                target
            }
        };
        cursor.stall_if_ahead(target);
        true
    }
}

/// A free-running counter that a lazily-advanced device keeps as **its own
/// tick plus an offset**, and that a runnable reads at its own position.
///
/// RISC-V's `mtime` is the case it exists for. The CLINT counts it, and a
/// hart's `time` CSR is architecturally a read-only view of it (*RISC-V
/// Privileged Architecture*, "Machine Timer Registers"). A CSR read never
/// reaches the bus, so the device cannot answer it the way it answers a load;
/// the hart answers it instead, from this: the device publishes its tick and
/// its offset here whenever either changes, and the hart combines them with
/// where *it* stands in the device's domain ([`TickCursor::tick_in`]).
///
/// The value is `max(device tick, reader's tick) + offset`. The `max` is what
/// keeps a reader that has no view — outside a `run` call, or on a crystal
/// whose position cannot be converted — on the value the device last
/// published, which is what `time` read before this existed; and it keeps
/// the counter monotonic for one reader, since neither half ever goes
/// backwards on its own.
///
/// Nothing here moves the device. A guest's comparator still fires at the
/// device's own event, delivered where the scheduler delivers it: a read of
/// the counter is not an access to anything that has side effects.
///
/// # The cell
///
/// [`LiveCounter::cell`] is the same number at the device's own tick, in the
/// shape [`Export::Cell`](crate::device::Export::Cell) consumers already
/// sample. A consumer that holds only the cell sees exactly what it saw before
/// this type existed.
///
/// # Parallel rounds
///
/// Two relaxed loads, not one, so a read that races a guest *write* of the
/// counter on another processor can pair the new offset with the old tick.
/// That is a race the guest wrote — two processors disagreeing about when the
/// other's store happened — and it can only arise under
/// [`ThreadingMode::Parallel`], which promises no ordering between them. The
/// device's own advances do not race a reader in either mode: a slot is caught
/// up only to its published position during a round on a shared crystal, and
/// that is where it already stands.
#[derive(Debug, Default)]
pub struct LiveCounter {
    /// `tick + offset`: the counter at the device's own tick.
    cell: Arc<AtomicU64>,
    tick: AtomicU64,
    offset: AtomicU64,
    /// The device's slot, plus one; zero until the device is registered.
    lazy: AtomicU32,
}

impl LiveCounter {
    /// A counter at zero, belonging to no device yet.
    #[must_use]
    pub fn new() -> LiveCounter {
        LiveCounter::default()
    }

    /// The counter at the device's own tick, as a shared cell.
    #[must_use]
    pub fn cell(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.cell)
    }

    /// The same cell, borrowed — for [`Export::cell`](crate::device::Export::cell).
    pub(crate) fn cell_ref(&self) -> &Arc<AtomicU64> {
        &self.cell
    }

    /// Say which lazily-advanced device keeps this counter. The device calls
    /// this from `attach_lazy`, along with [`LazyHandle::read_at_readers`].
    pub fn attach(&self, lazy: &LazyHandle) {
        self.lazy
            .store(lazy.id().0.saturating_add(1), AtomicOrdering::Relaxed);
    }

    /// The device has moved: the counter now reads `tick + offset` at its
    /// tick `tick`. Wrapping, because a guest may write the counter anywhere.
    pub fn publish(&self, tick: u64, offset: u64) {
        self.tick.store(tick, AtomicOrdering::Relaxed);
        self.offset.store(offset, AtomicOrdering::Relaxed);
        self.cell
            .store(tick.wrapping_add(offset), AtomicOrdering::Relaxed);
    }

    /// The counter at the device's own tick.
    #[inline]
    #[must_use]
    pub fn value(&self) -> u64 {
        self.cell.load(AtomicOrdering::Relaxed)
    }

    /// The counter as the runnable holding `reader` sees it with its own tick
    /// counter at `ticks`.
    ///
    /// Not inlined, and not meant for a per-instruction path: it takes the
    /// cursor's view lock. A hart calls it when an instruction actually reads
    /// `time`.
    #[must_use]
    pub fn read_at(&self, reader: &TickCursor, ticks: u64) -> u64 {
        let tick = self.tick.load(AtomicOrdering::Relaxed);
        let offset = self.offset.load(AtomicOrdering::Relaxed);
        let at = match self.lazy.load(AtomicOrdering::Relaxed) {
            0 => tick,
            n => reader
                .tick_in(LazyId(n - 1), ticks)
                .map_or(tick, |seen| seen.max(tick)),
        };
        at.wrapping_add(offset)
    }
}

/// Everything about a [`Scheduler`] that a snapshot has to carry
/// (`ROADMAP.md` §4.5).
///
/// The scheduler *is* architectural state. Re-deriving the queue after a load
/// by asking devices to re-register their events loses sub-tick phase — a timer
/// that was 40 cycles from firing comes back a whole period from firing — and
/// every timer then fails its own round-trip test. So the queue is enumerated
/// and rebuilt verbatim, sequence numbers included.
///
/// # What is here, and why each piece
///
/// * `now` — the front of virtual time. Without it a restored machine starts at
///   instant zero and every absolute deadline in the queue is already past.
/// * `events` — the pending events, in fire order.
/// * `next_seq` — the tie-break counter. Events posted after a restore must
///   lose ties against events restored from before it, which they only do if
///   the counter continues rather than restarts.
/// * `cursor` — where the round-robin resumes. It decides which CPU runs first
///   in the next quantum, so two machines that differ only in this diverge.
///
/// What is deliberately absent is the clock forest, which the layer above saves
/// (its tick counters are the authoritative time state and are shared with
/// devices), and the rate controller, which is anchored to a host clock and is
/// therefore host state rather than guest state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerSnapshot {
    /// The virtual instant the scheduler was at.
    pub now: GlobalTime,
    /// The instant the last executed round ran to ([`Scheduler::reached`]):
    /// `now`, unless that round ended early behind an instant a caller had
    /// already stopped at. Never after `now`.
    pub reached: GlobalTime,
    /// The instant the last round that executed ended at
    /// ([`Scheduler::frontier`]): `reached`, unless a round has been declined
    /// since. Never after `reached`.
    pub frontier: GlobalTime,
    /// The sequence number the next posted event will carry.
    pub next_seq: u64,
    /// Where the round-robin resumes, as an index into the runnables.
    pub cursor: usize,
    /// Every pending event, in the order it will fire.
    pub events: Vec<Event>,
}

/// `t` as a whole number of nanoseconds, when it is exactly one.
///
/// [`GlobalTime::from_nanos`] rounds down and so does
/// [`GlobalTime::as_nanos`], so the round trip can land a nanosecond low —
/// `from_nanos(1_000_000).as_nanos()` is 999 999. Both candidates are tried,
/// and the answer is the one that converts back to exactly `t`.
fn whole_nanos(t: GlobalTime) -> Option<u64> {
    let floor = t.as_nanos();
    [floor, floor.saturating_add(1)]
        .into_iter()
        .find(|n| *n != 0 && GlobalTime::from_nanos(*n) == t)
}

/// Whether a round may be cut short by the caller's deadline.
///
/// [`Cut::No`] is what a run loop wants: a deadline that falls inside a round
/// declines the round rather than splitting it, which is what makes
/// [`Machine::run_for`](crate::machine::Machine::run_for) additive (§11.6).
/// [`Cut::Yes`] is the debugger's, and is not additive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    /// Run the round whole or not at all.
    No,
    /// Run whatever fits before the deadline.
    Yes,
}

/// Where a round's elapsed virtual time comes from.
///
/// The single difference between [`ThreadingMode::Parallel`] and
/// [`ThreadingMode::Accel`], and the whole of §4.2's *"virtual time is slaved
/// to the host clock and the scheduler becomes a deadline service"*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// The machine's own grid: a round ends at its natural target and every
    /// tree advances by the ticks its runnable reported. What every mode but
    /// one does, and the only thing a deterministic run can do.
    Emulated,
    /// The host clock: a round ends wherever the wall says it ended, and every
    /// tree is dragged to that instant regardless of what anybody reported.
    ///
    /// For an engine whose progress is **not measurable in guest ticks**. A
    /// vCPU inside `KVM_RUN` executes an unknown number of instructions in a
    /// known amount of host time, so the host time is the only honest input —
    /// and a report of "the whole budget", which is what an accelerated core
    /// has to return, is fiction that would make the board's clocks run at a
    /// rate set by the quantum rather than by anything real.
    Host,
}

/// One runnable's job in flight: which slot it came out of, and the handle that
/// gives the box back with what it consumed.
///
/// Named because the round has to keep the box *and* its index together — the
/// scheduler owns the runnables and the job owns one for the length of the
/// round, so the index is what puts it back.
type Dispatched = (usize, Handle<(Box<dyn Runnable>, Consumed)>);

/// Why a scheduler round ended.
///
/// `Scheduler::natural_target` already chooses between exactly three
/// candidate end-instants and `Scheduler::decline_round` is a fourth path;
/// this is that choice given a name, so a caller can tell *allowance spent*
/// from *a timer edge* from *nothing was runnable*. Without it a round that
/// issued no budget is indistinguishable from a boundary the caller's deadline
/// fell inside, and `docs/testing/tracing.md` had to name its counter for what
/// was observable rather than for what was wanted.
///
/// A `#[repr(transparent)]` newtype with `pub const` variants rather than an
/// `enum`, per `CLAUDE.md`'s type conventions: a sixth reason must not break a
/// downstream `match`, and the value is also an index — `core::trace` counts
/// `Counter(8 + ended.0)`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ended(pub u16);

impl Ended {
    /// The round reached the quantum grid point: the allowance was spent.
    ///
    /// Also what an [`ThreadingMode::Accel`] round reports, where the quantum
    /// *is* the allowance and the wall decides the rest.
    pub const ALLOWANCE: Ended = Ended(0);

    /// A queued event came due before the grid point.
    pub const EVENT: Ended = Ended(1);

    /// A lazily advanced device's own deadline came first — one the round
    /// was planned with, or one the device took on while a runnable executed
    /// and that runnable stopped at ([`TickCursor::settle`]).
    pub const LAZY: Ended = Ended(2);

    /// [`Scheduler::run_quantum_until`] declined a boundary the caller's
    /// deadline fell inside: virtual time moved, nothing executed, and the
    /// round runs whole when the caller asks for more time.
    pub const DECLINED: Ended = Ended(3);

    /// A runnable was asked to unwind — a stop-the-world, a debugger, a host
    /// `SIGINT`. Reported in place of whichever of the four above the round
    /// would otherwise have named, because it is the one that explains a short
    /// round.
    pub const EXIT: Ended = Ended(4);

    /// How many reasons there are, which is the width `core::trace` reserves.
    ///
    /// There is deliberately **no** sixth for
    /// [`Scheduler::step_quantum_until`]'s fragment, which is the one place a
    /// round can stop at a caller's deadline having executed something: it
    /// reports the candidate it was aiming at. A debugger stepping a machine is
    /// not what these counters are for, and a reason only a debugger can
    /// produce would put a row in every trace that is always zero.
    pub const COUNT: u16 = 5;

    /// A short name, for a trace row or a monitor line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Ended::ALLOWANCE => "allowance",
            Ended::EVENT => "event",
            Ended::LAZY => "lazy",
            Ended::DECLINED => "declined",
            Ended::EXIT => "exit",
            _ => "?",
        }
    }
}

impl fmt::Display for Ended {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What one round of the round-robin did.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantumReport {
    /// Where virtual time started.
    pub from: GlobalTime,
    /// Where it ended. Virtual time, so the same instant as `from` for a
    /// round that ran behind it ([`Scheduler::reached`]).
    pub to: GlobalTime,
    /// Ticks consumed, per runnable, in registration order.
    pub consumed: Vec<(RunnableId, u64)>,
    /// Events that came due, in `(time, sequence)` order.
    pub fired: Vec<Event>,
    /// Why the round ended where it did.
    pub ended: Ended,
}

/// The machine's scheduler: virtual time, the event queue, and execution
/// budgets.
///
/// It owns the [`ClockForest`], because time and the things that consume it
/// cannot be kept consistent from two places.
pub struct Scheduler {
    forest: ClockForest,
    queue: EventQueue,
    now: GlobalTime,
    /// The instant the last executed round ran to. See
    /// [`Scheduler::reached`].
    reached: GlobalTime,
    /// The instant the last round that was *not* declined ended at. See
    /// [`Scheduler::frontier`].
    frontier: GlobalTime,
    config: SchedulerConfig,
    runnables: Vec<RunnableSlot>,
    lazy: Vec<Arc<LazySlot>>,
    /// Where the round-robin starts next round, so no runnable is permanently
    /// first.
    cursor: usize,
    /// The quantum as a whole number of nanoseconds, when it is one.
    ///
    /// The grid a round ends on is counted in these — see
    /// [`Scheduler::next_grid_point`] for why. Derived from the config, which
    /// is fixed at construction, so it is computed once rather than per round.
    quantum_nanos: Option<u64>,
    /// [`Scheduler::lazy`] as one shared slice, so arming a cursor does not
    /// allocate. Rebuilt when a device is registered, which happens at realize
    /// and nowhere else.
    lazy_snapshot: Option<Arc<[Arc<LazySlot>]>>,
    /// What [`Scheduler::arm_live_cursors`] did for the turn under way: per
    /// lazy slot, whether it armed the slot's live view; whether those slots
    /// were also told the turn's stop view has seen nothing; and whether
    /// this record is of the turn under way at all. Derived state, good from
    /// one `arm_live_cursors` to the `disarm_live_cursors` that follows it,
    /// so that [`Scheduler::stop_view`] does not take every slot's lock to
    /// ask what the scheduler did to it a moment before.
    turn: Turn,
    /// The lines of the turn under way, indexed by clock domain, `None`
    /// until one is asked for: what [`Scheduler::read_view`] and
    /// [`Scheduler::stop_view`] both build from. Every slot on one domain has
    /// the same line, and a board puts most of its devices on a handful of
    /// domains. Good for the `(runnable, target, position)` in `lines_for`,
    /// and emptied when that moves or a turn begins. Derived state.
    lines: Vec<u16>,
    /// What `lines` indexes, one per clock domain asked about this turn.
    srcs: Vec<LineSrc>,
    /// What `lines` was computed for.
    lines_for: Option<(usize, GlobalTime, u64)>,
    /// The read and stop views of the last turn, given back when it ended,
    /// so that the next turn fills them rather than allocating its own.
    spare_read: Option<Arc<ReadView>>,
    spare_stop: Option<Arc<StopView>>,
    /// Per `(runnable, lazy slot)` in row-major order, how the two domains
    /// convert. Derived state, rebuilt when `clock_epoch` moves.
    ///
    /// Cached because arming happens once per runnable per slot per *round*,
    /// and a round on a Game Boy is a few hundred dots: the reduction that
    /// builds a [`Ratio::Nominal`] is a 128-bit gcd and was 2.6% of a frame
    /// when it ran every time. Nothing in it depends on where the clocks have
    /// got to — only on the topology and the rates — so it is exactly the
    /// "derived state, invalidated by a generation counter" `CLAUDE.md` asks
    /// for.
    ratios: Vec<Option<Ratio>>,
    /// The `clock_epoch` `ratios` was built under, or `None` for never.
    ratios_epoch: Option<u64>,
    /// Bumped by anything that can change a domain's rate or its parent.
    ///
    /// The complete set of routes, which is what makes this a counter rather
    /// than a hope: a rate changes only through a `&mut ClockForest`, and
    /// [`Scheduler::forest_mut`] is the only one that leaves this module — so a
    /// guest write that reprograms a PLL, a snapshot restore and a test all
    /// arrive through it. Registration bumps it too, since it resizes the
    /// table.
    clock_epoch: u64,
    /// Per runnable, the lazy slots on its *own* oscillator tree — what
    /// [`ThreadingMode::Parallel`] arms, since two runnables cannot share one
    /// slot's live view. `None` until the first parallel round builds it, and
    /// dropped whenever the registration set changes.
    tree_slots: Option<Vec<Arc<[Arc<LazySlot>]>>>,
    /// The task pool [`ThreadingMode::Parallel`] submits to.
    ///
    /// Built at construction from [`SchedulerConfig::workers`], or handed in by
    /// an embedder with [`Scheduler::set_pool`] — which is the browser's case
    /// and the reason the seam exposes a pool rather than `spawn`
    /// (`ROADMAP.md` §4.7, §11.2).
    pool: Option<Arc<Pool>>,
    /// The stop-the-world protocol every runnable's [`ExitFlag`] hangs off.
    safe: SafePoint,
    rate: RateController,
    host_clock: Option<Box<dyn HostClock>>,
    /// Where virtual time was last pinned to the host clock, for
    /// [`ThreadingMode::Accel`]: the host reading and the virtual instant that
    /// were level at that moment.
    ///
    /// Every later instant is computed from this pair rather than accumulated
    /// round by round, so the two clocks cannot drift apart by more than one
    /// rounding of [`GlobalTime::from_nanos`] however long the machine runs.
    /// `None` until the first accelerated round, and cleared by
    /// [`Scheduler::restore`] — a restored machine is at whatever instant its
    /// snapshot says, and pinning it to a host reading taken before the load
    /// would make the first round jump.
    accel_anchor: Option<(u64, GlobalTime)>,
    /// The clock-control seam: what devices have asked the forest to become.
    ///
    /// Drained at every scheduling boundary and nowhere else — see
    /// [`Scheduler::apply_clock_requests`] for the rule and
    /// [`ClockControl`] for why a device cannot simply call the forest.
    clocks: Arc<ClockControl>,
    /// Where the clock requests waiting in `clocks` were made: the crystal
    /// of the processor that asked, and its position there, in units, at
    /// the instruction boundary after the write. `None` for requests made
    /// anywhere else — between rounds, by a device's own event — which land
    /// at the next boundary as they always did.
    ///
    /// The requests are applied with that crystal standing exactly there
    /// ([`Scheduler::apply_clock_requests`]): not before, and with the
    /// crystal brought up to it if the slowest runnable on it had not quite
    /// got there. When the point is past where the machine has been run to,
    /// the next round ends on it. Machine state while it lasts, in a
    /// snapshot with the requests it holds ([`Scheduler::clock_hold`]).
    clock_point: Option<(OscillatorId, u64)>,
    /// Every runnable's cursor, shared with every lazy slot so a device can
    /// find the runnable an access came from ([`LazyHandle::reader_tick`]).
    readers: Arc<Readers>,
    /// The touch mark: which lazily-advanced devices a guest access has
    /// reached, shared with every lazy slot (which sets it) and every
    /// runnable's cursor (which reads it in [`TickCursor::settle`]). Derived
    /// state: meaningful only inside a `run` call, and in no snapshot.
    touched: Arc<AtomicU64>,
    /// The touch marks of the dispatched modes, one per runnable
    /// ([`TouchBoard`]); `None` under [`ThreadingMode::Deterministic`].
    board: Option<Arc<TouchBoard>>,
    /// Per runnable, the stop view its last dispatched round handed back,
    /// to be filled again ([`Scheduler::spare_stop`]'s counterpart for a
    /// round that holds several at once).
    spare_stops: Vec<Option<Arc<StopView>>>,
    /// How many runnables are inside their `run` call right now, and the
    /// most that ever were at once ([`Scheduler::most_in_flight`]).
    in_flight: Arc<InFlight>,
    /// The turn-taking state of the round under way, shared with every
    /// runnable's cursor ([`TickCursor::couple`]). Derived state, as the
    /// touch mark is.
    turns: Arc<Turns>,
    /// How many rounds a runnable has ended early, at an event a device took
    /// on while it executed ([`Scheduler::mid_round_stops`]). A statistic of
    /// this scheduler's life, not machine state: in no snapshot.
    mid_round_stops: u64,
    /// How many deterministic rounds have executed, and per lazily-advanced
    /// device how many of them were planned to end on its event
    /// ([`Scheduler::round_stats`]). Statistics, as `mid_round_stops` is.
    rounds: u64,
    lazy_ends: Vec<u64>,
    /// The device whose event [`Scheduler::natural_target`] last planned a
    /// round's end on, for `lazy_ends`.
    planned_lazy: Option<usize>,
}

/// Break the reference cycle every lazily-advanced device is part of.
///
/// A `LazySlot` owns its device, and the device owns the slot back: the
/// [`LazyHandle`] it is given so that an access can ask for catch-up is an
/// `Arc` of that same slot. Neither edge can be weak without paying for an
/// upgrade on every access, and while the scheduler lives the cycle is
/// harmless. When it goes, though, nothing else would ever release the pair,
/// and a device holds a great deal — its regions, its wires, a ROM or a
/// megabyte of flash — so a machine with one lazy device in it was never
/// freed. A fuzz target that realizes a board per input found it as a leak of
/// every board it tried but one.
///
/// So the scheduler, which is the only thing that can advance a lazy device,
/// lets go of them on its way out. A device somebody else still holds keeps
/// working: its handle finds an empty slot, which is the answer it already
/// gets when the device is busy, and with no scheduler there is no later tick
/// to have caught up to.
impl Drop for Scheduler {
    fn drop(&mut self) {
        for slot in &self.lazy {
            // Taken under the lock and dropped outside it: a device's own
            // `Drop` may take locks of any rank.
            let device = {
                let mut state = slot.state.lock();
                state.vacate();
                state.device.take()
            };
            drop(device);
        }
        // The second cycle, with no device in it: a slot holds the readers'
        // registry, the registry holds every runnable's cursor, and a cursor
        // holds the slots it catches up, stops at and asks for events
        // (`CursorInner::slots`, `every`, `stop_view`). Emptying the registry
        // opens it. Taken out under the lock and dropped outside it, because
        // dropping a cursor can drop a slot.
        let cursors = ::core::mem::take(&mut *self.readers.cursors.lock());
        drop(cursors);
    }
}

impl fmt::Debug for Scheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scheduler")
            .field("now", &self.now)
            .field("config", &self.config)
            .field("runnables", &self.runnables)
            .field("lazy", &self.lazy)
            .field("queued", &self.queue.len())
            .field("host_clock", &self.host_clock.is_some())
            .finish()
    }
}

impl Scheduler {
    /// A scheduler driving `forest`.
    pub fn new(forest: ClockForest, config: SchedulerConfig) -> Scheduler {
        let queue = EventQueue::new(config.granule_shift);
        let rate = RateController::new(config.rate);
        let quantum_nanos = whole_nanos(config.quantum);
        // Only the modes that dispatch have anything to submit, and a pool of
        // workers nobody uses is a pool of threads nobody uses.
        let pool = matches!(config.mode, ThreadingMode::Parallel | ThreadingMode::Accel)
            .then(|| Arc::new(Pool::new(config.workers)));
        let config_deterministic = config.mode.is_deterministic();
        let readers = Arc::new(Readers::default());
        // A guest's request to re-rate a clock ends the turn of the processor
        // that made it, at that instruction, so the round closes there and
        // the request is applied at its own instant rather than at whatever
        // boundary the machine's other devices make next (see
        // [`ClockControl`]). Weak, because a device holds the controller and
        // the readers hold, through their cursors, the slots that hold the
        // devices.
        let clocks = {
            let readers: Weak<Readers> = Arc::downgrade(&readers);
            Arc::new(ClockControl::ending_turns(Arc::new(move || {
                if let Some(readers) = readers.upgrade()
                    && let Some(cursor) = readers.executing()
                {
                    cursor.yield_for_clock();
                }
            })))
        };
        Scheduler {
            forest,
            queue,
            now: GlobalTime::ZERO,
            reached: GlobalTime::ZERO,
            frontier: GlobalTime::ZERO,
            config,
            runnables: Vec::new(),
            lazy: Vec::new(),
            cursor: 0,
            quantum_nanos,
            lazy_snapshot: None,
            turn: Turn::default(),
            lines: Vec::new(),
            srcs: Vec::new(),
            lines_for: None,
            spare_read: None,
            spare_stop: None,
            ratios: Vec::new(),
            ratios_epoch: None,
            clock_epoch: 0,
            tree_slots: None,
            pool,
            safe: SafePoint::new(),
            rate,
            host_clock: None,
            accel_anchor: None,
            clocks,
            clock_point: None,
            readers,
            touched: Arc::new(AtomicU64::new(0)),
            board: (!config_deterministic).then(|| Arc::new(TouchBoard::new())),
            spare_stops: Vec::new(),
            in_flight: Arc::new(InFlight::default()),
            turns: Arc::new(Turns::default()),
            mid_round_stops: 0,
            rounds: 0,
            lazy_ends: Vec::new(),
            planned_lazy: None,
        }
    }

    /// Use `pool` instead of one of this scheduler's own.
    ///
    /// The embedder's entry point. A browser cannot create a Web Worker
    /// synchronously from arbitrary code, so the page builds the pool up front
    /// and hands it in; the same call lets a host share one pool between two
    /// machines rather than doubling its thread count (`ROADMAP.md` §4.7).
    pub fn set_pool(&mut self, pool: Arc<Pool>) {
        self.pool = Some(pool);
        self.republish_contention();
    }

    /// The most runnables that have been inside their `run` calls at one
    /// instant, over this scheduler's life: two or more is two host threads
    /// executing guest code at once, which only a dispatched round with a
    /// worker can make. A diagnostic, in no snapshot.
    #[must_use]
    pub fn most_in_flight(&self) -> usize {
        self.in_flight.most.load(AtomicOrdering::Acquire)
    }

    /// The task pool, if this scheduler has one.
    #[inline]
    #[must_use]
    pub fn pool(&self) -> Option<&Arc<Pool>> {
        self.pool.as_ref()
    }

    /// Whether an empty lazy slot can mean *another thread has it*.
    fn contended(&self) -> bool {
        matches!(
            self.config.mode,
            ThreadingMode::Parallel | ThreadingMode::Accel
        ) && self.pool.as_ref().is_some_and(|p| p.workers() > 0)
    }

    /// Re-derive [`LazySlot::contended`] after anything that can change the
    /// answer: a new pool, a new device.
    fn republish_contention(&self) {
        let contended = self.contended();
        for slot in &self.lazy {
            slot.contended.store(contended, AtomicOrdering::Relaxed);
            // What a link was told while the answer was the other one.
            slot.state.lock().stale();
        }
    }

    /// The stop-the-world protocol (`ROADMAP.md` §4.7).
    ///
    /// Clone it to anything that may need to stop the machine — a host thread,
    /// a device that remaps memory from inside its own write path. See
    /// [`SafePoint`].
    #[inline]
    #[must_use]
    pub fn safe_point(&self) -> SafePoint {
        self.safe.clone()
    }

    /// One runnable's exit flag.
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownRunnable`] if the handle is not from this
    /// scheduler.
    pub fn exit_flag(&self, id: RunnableId) -> SchedResult<ExitFlag> {
        self.runnables
            .get(id.index())
            .map(|slot| slot.cursor.exit_flag())
            .ok_or(SchedError::UnknownRunnable(id))
    }

    /// Stop the world and hold it stopped until the guard is dropped.
    ///
    /// Raises every runnable's exit flag, bumps the generation, and waits for
    /// the task pool to go idle — the barrier of `ROADMAP.md` §4.7. What comes
    /// back is a machine nobody is executing: safe to snapshot, to retopologise,
    /// to reset.
    ///
    /// Calling it between rounds is the ordinary case and costs the quiesce.
    /// Calling it from another thread while a parallel round is in flight is
    /// the interesting one: the runnables unwind at their next block boundary
    /// and the round's own join is the rendezvous.
    ///
    /// It does **not** take the scheduler's borrow away from whoever is driving
    /// the run loop; a caller that wants to stop a machine another thread is
    /// running holds a [`SafePoint`] rather than a `&Scheduler`.
    #[must_use = "the world runs again when the guard is dropped"]
    pub fn stop_the_world(&self) -> StopGuard {
        let generation = self.safe.request();
        if let Some(pool) = self.pool.as_ref() {
            pool.quiesce();
        }
        StopGuard {
            safe: self.safe.clone(),
            generation,
        }
    }

    /// Injects the host clock used by rate control.
    ///
    /// Without one, [`RateControl::Unbounded`] still works and every other
    /// policy reports [`SchedError::NoHostClock`] rather than silently running
    /// unthrottled.
    pub fn set_host_clock(&mut self, clock: Box<dyn HostClock>) {
        self.host_clock = Some(clock);
    }

    /// The clock forest.
    #[inline]
    pub fn forest(&self) -> &ClockForest {
        &self.forest
    }

    /// The clock forest, mutably — for building the machine and for guest
    /// writes that re-rate a domain.
    #[inline]
    pub fn forest_mut(&mut self) -> &mut ClockForest {
        // Pessimistic on purpose: the caller may re-rate, reparent or gate, and
        // this module cannot see which. Handing out the `&mut` is the cold
        // path — building a machine, a guest reprogramming a divider, a restore
        // — so recomputing a handful of ratios afterwards costs nothing, and
        // *not* invalidating would leave a device converting against a rate it
        // no longer has.
        self.clock_epoch = self.clock_epoch.wrapping_add(1);
        &mut self.forest
    }

    /// The clock-control seam, for handing to a device that drives a clock.
    ///
    /// A device holds one of these from registration onwards and asks it for a
    /// new rating whenever the guest reprograms a PLL or a prescaler. The
    /// scheduler is what applies the request, at a scheduling boundary — see
    /// [`Scheduler::apply_clock_requests`].
    #[inline]
    pub fn clock_control(&self) -> Arc<ClockControl> {
        Arc::clone(&self.clocks)
    }

    /// Applies whatever devices have asked of the clock forest.
    ///
    /// **This is the only place a requested re-rating takes effect.** The
    /// scheduler calls it at the head of a round, which catches anything asked
    /// for between rounds, and at the moment a round closes, which is where a
    /// guest write made *inside* the round lands.
    /// [`Machine`](crate::machine::Machine) calls it twice more, at instants of
    /// the same kind: after a quantum's lazily advanced devices have been
    /// caught up, and after a reset or a snapshot load. Nothing is ever applied
    /// while a round is in flight.
    ///
    /// # Why the boundary, and what it buys
    ///
    /// A re-rating rescales a tree's unit position and every domain's
    /// `units_per_tick`. The per-runnable-per-slot ratio table this module caches, the
    /// live cursors a parallel round arms, and the budgets already handed out
    /// are all derived from those numbers; changing them under a running round
    /// would be a torn read of the time model, and in
    /// [`ThreadingMode::Parallel`] a genuine race.
    ///
    /// The boundary is not left to chance, though: a request made by a
    /// processor's own access ends that processor's turn at the instruction
    /// that made it ([`ClockControl::ending_turns`], which [`Scheduler::new`]
    /// wires to the executing runnable's cursor), so under
    /// [`ThreadingMode::Deterministic`] the round closes at the write and
    /// this applies it there. Where a clock change lands is then a function
    /// of the guest's own instruction stream, and not of which unrelated
    /// device happened to end a round next. The request carries no
    /// timestamp; a second request for the same domain replaces the first;
    /// the batch is sorted by domain.
    ///
    /// # What happens to the ticks already counted
    ///
    /// [`ClockForest::set_ratings`] materializes every counter in each changed
    /// subtree before any rating moves, so ticks counted at the old rate stay
    /// counted and counting continues at the new one:
    /// [`ClockForest::ticks`] is continuous across the change, with no tick
    /// lost and none duplicated. The sub-tick fraction in flight is discarded —
    /// a relocked PLL starts a new edge — which is why a request that would not
    /// change a domain's rating is **dropped** here rather than applied: it
    /// would reset that domain's phase for nothing.
    ///
    /// The whole batch is applied in one call, so a tree's unit multiplier
    /// takes the lcm of the ratios the machine ends up with rather than of
    /// every intermediate a loop would pass through.
    ///
    /// # Errors
    ///
    /// [`SchedError::Clock`] if the forest refuses the batch — typically
    /// [`ClockError::LcmUnavailable`], a guest having asked for a ratio that
    /// admits no exact common unit tick. The forest is left exactly as it was;
    /// the failure is reported rather than approximated, because a timing model
    /// that quietly degrades is worse than one that refuses.
    pub fn apply_clock_requests(&mut self) -> SchedResult<()> {
        if !self.clocks.is_pending() {
            self.clock_point = None;
            return Ok(());
        }
        if let Some((osc, units)) = self.clock_point {
            if self.reached < self.forest.global_time_of_units(osc, units)? {
                return Ok(());
            }
            self.clock_point = None;
            // The crystal stands where its slowest runnable stands, and a
            // runnable that took no part in the write — an idle DMA
            // controller, handed a budget rounded down from the round's end —
            // can leave it a tick or two short of the instruction that
            // asked. The rating changes *there*, for every domain on the
            // crystal, whatever the rounding left behind.
            if self.forest.unit_position(osc)? < units {
                self.forest.advance_tree_to(osc, units)?;
            }
        }
        let batch = self.clocks.take();
        let gates = self.clocks.take_gates();
        let mut changes: Vec<RateRequest> = Vec::with_capacity(batch.len());
        for r in batch {
            let Ok(d) = self.forest.domain(r.domain) else {
                // An unknown handle is the requester's bug, not a reason to
                // stop the machine: it cannot have changed anything.
                continue;
            };
            let (now, want) = (Rational::new(d.mul(), d.div()), Rational::new(r.mul, r.div));
            if now.is_ok() && now == want {
                continue;
            }
            changes.push(r);
        }
        // Gates after rates, so that a domain started and re-rated at one
        // boundary resumes at its new rate from where it stood. A request
        // that would not change a domain is dropped, as a rate's is.
        let gates: Vec<(DomainId, bool)> = gates
            .into_iter()
            .filter(|&(d, gated)| self.forest.is_gated(d).is_ok_and(|now| now != gated))
            .collect();
        if changes.is_empty() && gates.is_empty() {
            return Ok(());
        }
        if !changes.is_empty() {
            self.forest.set_ratings(&changes)?;
        }
        for (domain, gated) in gates {
            self.forest.set_gated(domain, gated)?;
        }
        // Every cached conversion in this module is now stale, and the lazy
        // slots' published positions were taken at the old `units_per_tick`.
        self.clock_epoch = self.clock_epoch.wrapping_add(1);
        self.publish_lazy_positions();
        self.clocks.note_applied();
        Ok(())
    }

    /// The instant the clock requests now waiting belong to, when that is
    /// after where the machine has been run to — and the requests, in the
    /// order [`ClockControl::take`] and [`ClockControl::take_gates`] would
    /// give them. `None` almost always.
    ///
    /// A processor asked for a clock change from an instruction its round's
    /// budget ended inside, so the round closed a few cycles short of the
    /// write; nothing is applied before the write's own instant, and the
    /// next round ends there ([`Scheduler::apply_clock_requests`]). It is
    /// machine state for as long as it lasts — a snapshot taken in between
    /// has to carry it, or the restored machine would apply the change at
    /// the load, or never — so a saver writes this and a loader hands it to
    /// [`Scheduler::restore_clock_hold`].
    ///
    /// The point is a crystal and a position on it, in units
    /// ([`ClockForest::unit_position`]).
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn clock_hold(
        &self,
    ) -> Option<((OscillatorId, u64), Vec<RateRequest>, Vec<(DomainId, bool)>)> {
        let (osc, units) = self.clock_point?;
        let at = self.forest.global_time_of_units(osc, units).ok()?;
        if self.reached >= at {
            return None;
        }
        let (rates, gates) = self.clocks.pending();
        Some(((osc, units), rates, gates))
    }

    /// Put back what [`Scheduler::clock_hold`] returned, after
    /// [`Scheduler::restore`]: whatever was waiting is dropped, and the saved
    /// requests wait for the saved instant.
    pub fn restore_clock_hold(
        &mut self,
        at: (OscillatorId, u64),
        rates: &[RateRequest],
        gates: &[(DomainId, bool)],
    ) {
        let _ = self.clocks.take();
        let _ = self.clocks.take_gates();
        for r in rates {
            self.clocks.request(r.domain, r.mul, r.div);
        }
        for &(domain, gated) in gates {
            self.clocks.request_gate(domain, gated);
        }
        self.clock_point = Some(at);
    }

    /// Stop waiting for the instant held clock requests belong to
    /// ([`Scheduler::clock_hold`]): the next
    /// [`Scheduler::apply_clock_requests`] applies them. For a reset, which
    /// is a boundary every request lands at whatever was asked before it.
    pub fn release_clock_hold(&mut self) {
        self.clock_point = None;
    }

    /// The event queue.
    #[inline]
    pub fn queue(&self) -> &EventQueue {
        &self.queue
    }

    /// The current virtual instant.
    #[inline]
    pub const fn now(&self) -> GlobalTime {
        self.now
    }

    /// The instant the last executed round ran to.
    ///
    /// Equal to [`Scheduler::now`] except in one situation, and that one is
    /// why it exists. A caller's deadline that falls inside a round declines
    /// it (`Scheduler::decline_round`): virtual time moves to the deadline
    /// and nothing executes. When that round is then run and a runnable ends
    /// it early, at an event that came into existence while it executed
    /// ([`TickCursor::settle`]), the round closes **before** the instant
    /// virtual time was already moved to. Virtual time does not go backwards
    /// for that — a caller was told it had reached the deadline — but the
    /// machine's own clocks stand at the round's end, and that is where the
    /// next round has to be planned from: a device's event between the two is
    /// still ahead of every runnable. So what is *due* is measured against
    /// this instant — [`Scheduler::lazy_deadline`], the delivery
    /// [`Scheduler::sync_lazy_devices`] makes, and the queued events a
    /// round's close pops — and it is what keeps a run
    /// taken in pieces identical to the same run taken whole when a round is
    /// shortened to an instant before one a caller had stopped at.
    ///
    /// A declined round brings it up to [`Scheduler::now`] with virtual time:
    /// nothing was due in the interval it skips, or the round would have
    /// ended there instead. It is therefore not monotonic — it moves *back*
    /// when the declined round is finally run and ends early, and when input
    /// delivered on the frontier reopens the interval
    /// ([`Scheduler::reopen_declined`]) — and a run loop that tests for
    /// progress compares it for change, not for order.
    #[inline]
    pub const fn reached(&self) -> GlobalTime {
        self.reached
    }

    /// The instant the last round that was not declined ended at: where
    /// the machine's own timeline stands, and so where the next round to
    /// execute begins.
    ///
    /// Equal to [`Scheduler::reached`] except after a declined round.
    /// Declining moves virtual time, and `reached` with it, to the caller's
    /// deadline (`Scheduler::decline_round`) while nothing executes, so
    /// several round tops can follow one another with the processors
    /// standing still — as many as the caller makes calls before the round
    /// fits. Those tops exist only because of how the caller sliced the run;
    /// a run taken whole has one of them. This instant is the same at all of
    /// them, and it is the same in every slicing of one run: it moves only
    /// when a round executes, and which rounds execute, and where they end,
    /// does not depend on the slicing (`Scheduler::run_quantum_until`).
    ///
    /// That is what the record/replay seam keys on
    /// ([`Machine`](crate::machine::Machine)'s round tops drain the recorder
    /// and stamp the input with it). Keyed on virtual
    /// time instead, an input taken at a top a declined round had moved
    /// virtual time to was stamped with the caller's deadline, and a replay
    /// sliced differently first reached that stamp *after* executing the
    /// round the recording had delivered it before.
    ///
    /// Never after `reached`, and never moves back.
    #[must_use]
    #[inline]
    pub const fn frontier(&self) -> GlobalTime {
        self.frontier
    }

    /// How much virtual time has elapsed that no processor has executed:
    /// [`Scheduler::now`] less [`Scheduler::frontier`]. Zero when the
    /// machine stands where its clock says.
    ///
    /// Not zero after a round was declined — a caller's deadline fell
    /// inside it, virtual time moved to the deadline and nothing ran
    /// ([`Scheduler::run_quantum_until`]) — and after a declined round was
    /// then run and ended early, short of that deadline
    /// ([`Scheduler::reached`]). The rounds that follow hand the difference
    /// out, so an ordinary run loop never needs to ask. A debugger does:
    /// the next fragment it steps ([`Scheduler::step_quantum_until`])
    /// would run all of this before the one tick it asked for.
    /// [`Machine::settle`](crate::machine::Machine::settle) runs exactly
    /// this much and no more.
    ///
    /// What it does not count is a runnable that stands behind its own
    /// clock for a reason of its own — a core that returned short of its
    /// budget, for a stop or a raised [`ExitFlag`]. No round was declined
    /// for that, and the core makes it up in the rounds that follow.
    ///
    /// Always zero under [`ThreadingMode::Accel`], which never declines a
    /// round: virtual time there is the host's.
    #[must_use]
    #[inline]
    pub const fn deferred(&self) -> GlobalTime {
        self.now.saturating_sub(self.frontier)
    }

    /// Something has just reached the machine at [`Scheduler::frontier`]
    /// from outside it — input delivered at a round top — so the interval a
    /// declined round skipped is open again: [`Scheduler::reached`] goes back
    /// to the frontier.
    ///
    /// A declined round moved `reached` to the caller's deadline on the
    /// grounds that nothing was due in between (`Scheduler::decline_round`),
    /// and that was true of the machine as it stood. Input delivered at a
    /// later top on the same frontier can change it: a key that starts a
    /// debounce, a byte that starts a frame, each an event of a device's own
    /// that may fall before the deadline. Measured from the deadline it
    /// would count as gone by (`Scheduler::lazy_deadline_of`) and be
    /// delivered at the next close, late; measured from the frontier it ends
    /// the next round where it falls, which is where a run that delivered
    /// the same input at the first top on this frontier — before the round
    /// was declined — ends it. Virtual time is not touched. A no-op unless
    /// the last round was declined.
    pub fn reopen_declined(&mut self) {
        self.reached = self.frontier;
    }

    /// How many deterministic rounds have ended early because a runnable
    /// stopped at an event a device took on while it executed
    /// ([`TickCursor::settle`]) — a timer enabled, a comparator armed, a
    /// transfer started in the middle of a round.
    ///
    /// Such a round reports [`Ended::LAZY`], as does a round planned to end
    /// on a device's event from the start, so the report cannot tell the two
    /// apart and this is what can. It exists so that a test of something that
    /// should hold *across* such stops — record and replay, a run cut in
    /// pieces — can show the stops were taken rather than pass on a run that
    /// never took one.
    ///
    /// Counted over this scheduler's life and not machine state: no snapshot
    /// carries it and a load leaves it alone, so two machines that reach one
    /// state hash by different routes may disagree on it.
    #[must_use]
    pub const fn mid_round_stops(&self) -> u64 {
        self.mid_round_stops
    }

    /// How many deterministic rounds this scheduler has executed, and how
    /// many of them each lazily-advanced device's own event was planned to
    /// end, indexed by [`LazyId`]'s index.
    ///
    /// Where a machine spends its host time when rounds are short is in the
    /// rounds themselves, and the second figure names the device that keeps
    /// them short (#219). A round a runnable then ended earlier still counts
    /// against the device it was planned on; [`Scheduler::mid_round_stops`]
    /// counts those. Over this scheduler's life and not machine state, as
    /// `mid_round_stops` is.
    #[must_use]
    pub fn round_stats(&self) -> (u64, &[u64]) {
        (self.rounds, &self.lazy_ends)
    }

    /// The configuration in force.
    #[inline]
    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Registers something to hand budgets to, running in `domain`.
    pub fn add_runnable(&mut self, domain: DomainId, runnable: Box<dyn Runnable>) -> RunnableId {
        let id = RunnableId(self.runnables.len() as u32);
        // One free-running counter per crystal: a runnable that ticks at the
        // same rate off the same oscillator as one already registered reads
        // the counter that one reads (`TickCursor::shared_counter`). Two
        // processors of a multiprocessor board are exactly that, and they have
        // a *domain* each — a position of their own on one crystal — which is
        // why this is not simply keyed on the domain.
        let counter = self
            .runnables
            .iter()
            .find(|slot| self.ticks_alike(slot.domain, domain))
            .map_or_else(|| Arc::new(AtomicU64::new(0)), |slot| slot.cursor.counter());
        // Under the dispatched modes each runnable looks for its own
        // accesses in a mark of its own ([`TouchBoard`]).
        let touched = match &self.board {
            Some(board) => board.enlist(self.runnables.len()),
            None => Arc::clone(&self.touched),
        };
        let cursor =
            TickCursor::with_exit_on(self.safe.flag(), counter, touched, Arc::clone(&self.turns));
        self.readers.cursors.lock().push(cursor.clone());
        self.runnables.push(RunnableSlot {
            domain,
            inner: Some(runnable),
            cursor,
            spare_cursors: Vec::new(),
        });
        self.tree_slots = None;
        self.clock_epoch = self.clock_epoch.wrapping_add(1);
        id
    }

    /// Registers a lazily-advanced device clocked by `domain`.
    pub fn add_lazy_device(&mut self, domain: DomainId, device: Box<dyn LazyDevice>) -> LazyId {
        let id = LazyId(self.lazy.len() as u32);
        // An unknown domain is reported by the first sync rather than here,
        // which keeps this call infallible; zero is the honest starting
        // position either way, since nothing has been simulated yet.
        let present = self.forest.ticks(domain).unwrap_or(0);
        let contended = self.contended();
        let quiet = device.quiet_between_events();
        let sampled = device.sampled_every_cycle();
        let peek = if self.config.mode == ThreadingMode::Deterministic {
            device.peek().map(|d| Arc::downgrade(&d))
        } else {
            None
        };
        self.lazy.push(Arc::new(LazySlot {
            id,
            domain,
            state: Mutex::new(LazyState {
                gate: None,
                device: Some(device),
                live: None,
                lives: Vec::new(),
                dispatched: false,
                present,
            }),
            contended: AtomicBool::new(contended),
            read_at_readers: AtomicBool::new(false),
            trails: AtomicBool::new(false),
            readers: Arc::clone(&self.readers),
            touched: Arc::clone(&self.touched),
            board: self.board.clone(),
            ends_runs: self.config.mode != ThreadingMode::Accel,
            quiet,
            loud: AtomicBool::new(false),
            event: AtomicU64::new(u64::MAX),
            dirty: AtomicBool::new(true),
            crowded: AtomicBool::new(false),
            crowded_mirrors: Mutex::new(Vec::new()),
            peek,
            sampled,
            live_copy: [const { AtomicU64::new(0) }; 6],
        }));
        self.lazy_snapshot = None;
        self.tree_slots = None;
        self.clock_epoch = self.clock_epoch.wrapping_add(1);
        id
    }

    /// A shared handle to a registered lazily-advanced device.
    ///
    /// The machine layer clones one of these onto every mapping that routes to
    /// the device, so `MemOps::read` can catch it up through `&self` without a
    /// route back to the scheduler and without taking a scheduler-ranked lock.
    /// See [`LazyHandle`] for why that matters.
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownLazyDevice`] if the handle is not from this
    /// scheduler.
    pub fn lazy_handle(&self, id: LazyId) -> SchedResult<LazyHandle> {
        self.lazy
            .get(id.index())
            .map(|slot| LazyHandle {
                id,
                slot: Arc::clone(slot),
            })
            .ok_or(SchedError::UnknownLazyDevice(id))
    }

    /// The live-position cursor of a registered runnable.
    ///
    /// A core publishes its own tick counter into this as it executes, so that
    /// a lazily-advanced device sampled from inside the core's `run` call is
    /// caught up to the tick the access really happened on rather than to the
    /// start of the quantum. See [`TickCursor`].
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownRunnable`] if the handle is not from this
    /// scheduler.
    pub fn runnable_cursor(&self, id: RunnableId) -> SchedResult<TickCursor> {
        self.runnables
            .get(id.index())
            .map(|slot| slot.cursor.clone())
            .ok_or(SchedError::UnknownRunnable(id))
    }

    /// Say which requester id a runnable's accesses carry, so that a device
    /// answering one can find where that runnable stands
    /// ([`LazyHandle::reader_tick`]).
    ///
    /// The machine layer allocates one per object and calls this when it
    /// registers a runnable; `requester` is the raw value of
    /// [`MemAttrs::requester`](crate::space::MemAttrs). Zero unbinds.
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownRunnable`] if the handle is not from this
    /// scheduler.
    pub fn bind_requester(&self, id: RunnableId, requester: u32) -> SchedResult<()> {
        let slot = self
            .runnables
            .get(id.index())
            .ok_or(SchedError::UnknownRunnable(id))?;
        slot.cursor
            .inner
            .requester
            .store(requester, AtomicOrdering::Relaxed);
        Ok(())
    }

    /// The clock domain a lazily-advanced device is registered in.
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownLazyDevice`] if the handle is not from this
    /// scheduler.
    pub fn lazy_domain(&self, id: LazyId) -> SchedResult<DomainId> {
        self.lazy
            .get(id.index())
            .map(|slot| slot.domain)
            .ok_or(SchedError::UnknownLazyDevice(id))
    }

    /// The clock domain a runnable is registered in.
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownRunnable`] if the handle is not from this scheduler.
    pub fn runnable_domain(&self, id: RunnableId) -> SchedResult<DomainId> {
        self.runnables
            .get(id.index())
            .map(|s| s.domain)
            .ok_or(SchedError::UnknownRunnable(id))
    }

    // -- scheduling ---------------------------------------------------------

    /// Posts an event at an absolute virtual instant.
    pub fn schedule_at(&mut self, time: GlobalTime, target: EventTarget, token: u64) -> EventId {
        self.queue.schedule(time, target, token)
    }

    /// Posts an event at a given tick of a clock domain.
    ///
    /// The tick is converted to the timeline through that domain's own tree, so
    /// the deadline lands exactly where the device means it to — the NES PPU
    /// asks for "dot 241×341" and gets that dot, not a rounded neighbourhood of
    /// it.
    ///
    /// # Errors
    ///
    /// [`SchedError::Clock`] if the domain is unknown or the conversion
    /// overflows.
    pub fn schedule_at_tick(
        &mut self,
        domain: DomainId,
        tick: u64,
        target: EventTarget,
        token: u64,
    ) -> SchedResult<EventId> {
        let time = self.forest.global_time_of_tick(domain, tick)?;
        Ok(self.queue.schedule(time, target, token))
    }

    /// Posts an event `ticks` ticks of `domain` from that domain's current
    /// position.
    ///
    /// # Errors
    ///
    /// [`SchedError::Clock`] if the domain is unknown or the conversion
    /// overflows.
    pub fn schedule_after_ticks(
        &mut self,
        domain: DomainId,
        ticks: u64,
        target: EventTarget,
        token: u64,
    ) -> SchedResult<EventId> {
        let at = self.forest.ticks(domain)?.saturating_add(ticks);
        self.schedule_at_tick(domain, at, target, token)
    }

    /// Cancels a posted event.
    pub fn cancel(&mut self, id: EventId) {
        self.queue.cancel(id);
    }

    // -- catch-up -----------------------------------------------------------

    /// Brings a lazily-advanced device up to date before an access, and returns
    /// the tick it is now at.
    ///
    /// The target is computed **inside the device's own clock tree** — the
    /// domain's tick count at the tree's current position — so a PPU catching up
    /// to its CPU never goes near absolute time (`ROADMAP.md` §15, invariant 2).
    /// It is then clamped to the device's own next event, so catch-up never
    /// simulates past a point where the device's behaviour would change.
    ///
    /// [`AccessKind::Debug`] advances nothing.
    ///
    /// Takes `&self`, not `&mut self`: the caller is `MemOps::read`, which has
    /// a shared borrow and is several frames below whoever owns the scheduler.
    /// A device reached from inside a *running* quantum has no route back here
    /// at all and uses a [`LazyHandle`] instead; this method is the same
    /// operation for a caller that does hold the scheduler — a monitor, a
    /// dispatcher between quanta, a test — and it reads the forest directly, so
    /// it is exact even if virtual time moved since the last publish.
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownLazyDevice`], [`SchedError::Clock`],
    /// [`SchedError::LazyDeviceBusy`], or [`SchedError::NonMonotonicDevice`] if
    /// the device reports going backwards.
    pub fn sync_for_access(&self, id: LazyId, kind: AccessKind) -> SchedResult<u64> {
        let slot = self
            .lazy
            .get(id.index())
            .ok_or(SchedError::UnknownLazyDevice(id))?;
        let present = self.forest.ticks(slot.domain)?;
        slot.sync(id, Some(present), kind)
    }

    /// Advances a lazily-advanced device to a specific tick of its own domain.
    ///
    /// This is what an event dispatcher calls when delivering a device its own
    /// scheduled event: the device asked to be at that tick, and this puts it
    /// there. It may be up to one tick of the tree's driving domain ahead of the
    /// domain's own counter, for the reason set out in the module documentation
    /// — the CPU stopped at the cycle boundary before the event's instant.
    ///
    /// Going backwards is refused rather than obeyed.
    ///
    /// # Errors
    ///
    /// [`SchedError::UnknownLazyDevice`], [`SchedError::LazyDeviceBusy`], or
    /// [`SchedError::NonMonotonicDevice`] if the device reports going
    /// backwards.
    pub fn sync_to_tick(&self, id: LazyId, tick: u64) -> SchedResult<u64> {
        self.lazy
            .get(id.index())
            .ok_or(SchedError::UnknownLazyDevice(id))?
            .sync_to_tick(id, tick)
    }

    /// Catches every lazily-advanced device up to the present.
    ///
    /// The other half of sync-on-access, and the half without which a mapped
    /// PPU is worse than no PPU: a device nobody reads still has to reach the
    /// dot it is standing on, or it never raises the NMI that the game is
    /// waiting for. A run loop calls this at every quantum boundary.
    ///
    /// Each device is advanced repeatedly until it reaches the present or stops
    /// making progress, because a single [`LazyHandle::sync`] stops at the
    /// device's own next event and a quantum may contain several of them.
    ///
    /// # The event a round ended on
    ///
    /// Then every event of a device's own whose instant has arrived is
    /// delivered, even where that is **ahead of the tree**. A round that
    /// [`Scheduler::lazy_deadline`] ended on a device's event stops at that
    /// event's instant, but the tree it is counted on only advances by whole
    /// ticks of the runnables that drive it (see the module documentation), so
    /// the domain's counter can read one tick short of the event — a colour
    /// clock short on an Amiga, where the last runnable of a round counts in
    /// colour clocks and the round ended mid-way through one. Catching up to
    /// that counter alone leaves the event unreached; and the next round cannot
    /// be bounded by it either, because its instant is no longer in the future,
    /// so it would wait for whatever deadline came next — on an A500, the
    /// quantum grid, a millisecond on. Measured there under Kickstart 2.04,
    /// Agnus had to be caught up by more than a scanline at a round boundary
    /// 5 526 times in eight virtual seconds, by a median 3 410 colour clocks
    /// and at most 3 547 — the whole quantum. Paula, caught up first, ran that
    /// far past audio slots Agnus had not served, and a fifth of the words of a
    /// steady tone played twice (`tests/amiga_a500_audio_dma.rs`). That is a
    /// device skipping a scheduled event, which a run loop exists to prevent;
    /// delivering it here is what an event dispatcher already does for a
    /// queued one ([`Scheduler::sync_to_tick`]), for the same reason.
    ///
    /// # A device with no business at the close is passed by
    ///
    /// Not every device is caught up here. One that **declared itself quiet
    /// between events** ([`LazyDevice::quiet_between_events`]) is left where
    /// it stands when all three hold:
    ///
    /// * nothing reached it since its event was last read here — no guest
    ///   access through its handle or link, no wire into it, no catch-up from
    ///   a runnable's cursor, no [`LazyHandle::event_moved`], no reset or
    ///   restored snapshot;
    /// * its next event, as last read, is not due by [`Scheduler::reached`];
    /// * it did not decline (the default declines), and has not said that for
    ///   now it is not quiet ([`LazyHandle::set_quiet`]).
    ///
    /// It is caught up instead by whatever reaches it next — an access, its
    /// event bounding a round, [`Scheduler::sync_every_lazy_device`] before a
    /// snapshot, a reset or a flush — over the whole interval in one walk where it
    /// would have taken one a round. What a device promises by declaring is
    /// what makes that the same thing:
    ///
    /// 1. **Nothing outside it moves between its events.** `advance_to` to a
    ///    tick short of its next event drives no wire and no pin it was not
    ///    already driving, touches no memory and no other device, asks for no
    ///    clock, and changes nothing another component reads without
    ///    catching it up first. A part that nothing but this device can reach,
    ///    and that every reader reaches only through a catch-up of it, counts
    ///    as part of the device here: an SPI master may carry a frame into a
    ///    flash chip during `advance_to` when every part on its link says so
    ///    (`SpiSlave::seen_only_through_master`).
    /// 2. **Advancing composes.** Two catch-ups to `a` and then `b` leave it
    ///    exactly as one to `b` does, when no event of its own lies between:
    ///    no remainder rounded per call, nothing sampled from outside at the
    ///    moment of the call.
    /// 3. **Its event moves only through the scheduler.** An access reaches
    ///    it through its [`LazyHandle`] or [`LazyLink`] (whose
    ///    [`LazyLink::settle`] reports an event that changed), a wire through
    ///    [`LazyLink::sync_marked`], anything else through
    ///    [`LazyHandle::event_moved`].
    ///
    /// The third is checked: a debug build asserts, for every device the
    /// close passes by, that its event is still the one last read. The first
    /// two are the device's word, given per class after reading what its
    /// `advance_to` does; a device that has not given it is caught up here
    /// every round as every device always was, so a new device cannot break
    /// this by saying nothing.
    ///
    /// # Errors
    ///
    /// [`SchedError::Clock`] for a domain the forest does not know,
    /// [`SchedError::LazyDeviceBusy`] if catch-up is already running further up
    /// the stack, or [`SchedError::NonMonotonicDevice`].
    pub fn sync_lazy_devices(&self) -> SchedResult<()> {
        for (index, slot) in self.lazy.iter().enumerate() {
            if slot.may_pass(&self.forest, self.reached) {
                #[cfg(debug_assertions)]
                slot.check_passed();
                continue;
            }
            self.visit_lazy(LazyId(index as u32), slot)?;
        }
        Ok(())
    }

    /// [`Scheduler::sync_lazy_devices`] passing nobody by: every
    /// lazily-advanced device caught up to the present.
    ///
    /// What a snapshot is taken after and what a reset starts from, so that
    /// a device a round's close left behind is saved, hashed and reset where
    /// one caught up every round would be.
    ///
    /// # Errors
    ///
    /// As [`Scheduler::sync_lazy_devices`].
    pub fn sync_every_lazy_device(&self) -> SchedResult<()> {
        for (index, slot) in self.lazy.iter().enumerate() {
            self.visit_lazy(LazyId(index as u32), slot)?;
        }
        Ok(())
    }

    /// A handle that ends the turn of whichever runnable is executing when
    /// it is used ([`TurnEnder::end_executing`]) — what
    /// [`LazyHandle::yield_executing`] does, for something that is not a
    /// lazily advanced device: the machine's reset request.
    pub fn turn_ender(&self) -> TurnEnder {
        TurnEnder {
            readers: Arc::clone(&self.readers),
        }
    }

    /// Something outside the scheduler's sight may have moved every
    /// lazily-advanced device's next event — a machine reset, a restored
    /// snapshot — so the next round's close reads all of them again.
    pub fn lazy_events_moved(&self) {
        for slot in &self.lazy {
            slot.dirty.store(true, AtomicOrdering::Relaxed);
        }
    }

    /// One device at a round's close: caught up to the present, then through
    /// every event of its own that is due, and its next event noted.
    fn visit_lazy(&self, id: LazyId, slot: &LazySlot) -> SchedResult<()> {
        let present = self.forest.ticks(slot.domain)?;
        let mut last = None;
        let stands = loop {
            let (at, event) = slot.sync_with_event(id, present)?;
            if at >= present || Some(at) == last {
                break (at, event);
            }
            last = Some(at);
        };
        let event = self.deliver_due_events(id, slot, stands)?;
        slot.closed(event);
        Ok(())
    }

    /// Advance one device through every event of its own whose instant is not
    /// after [`Scheduler::reached`] — the instant the round ran to, which is
    /// [`Scheduler::now`] unless the round ended early behind an instant a
    /// caller had already stopped at. See [`Scheduler::sync_lazy_devices`].
    ///
    /// Bounded by the instant, not by a count: past the tree's position there
    /// is less than one tick of the domain that drives it, so this is one event
    /// in practice, and a device that reports an event it cannot reach stops
    /// the walk rather than spinning it.
    ///
    /// `stands` is where the catch-up that came immediately before left the
    /// device, and its next event there ([`LazySlot::sync_with_event`]):
    /// what the first turn of the walk would otherwise take the slot's lock
    /// twice to ask again. Nearly every device has no event due, so nearly
    /// every walk ends on that answer.
    ///
    /// Returns the device's next event as the walk leaves it.
    fn deliver_due_events(
        &self,
        id: LazyId,
        slot: &LazySlot,
        stands: (u64, Option<u64>),
    ) -> SchedResult<Option<u64>> {
        let mut known = Some(stands);
        let mut walked = false;
        let last = loop {
            let (from, event) = match known.take() {
                Some(stands) => stands,
                None => {
                    let event = slot.next_event_tick();
                    if event.is_none() {
                        break None;
                    }
                    (slot.current_tick(id)?, event)
                }
            };
            let Some(tick) = event else {
                break None;
            };
            if tick <= from || self.forest.global_time_of_tick(slot.domain, tick)? > self.reached {
                break event;
            }
            walked = true;
            if slot.sync_to_tick(id, tick)? <= from {
                break slot.next_event_tick();
            }
        };
        if walked {
            // The catch-up noted the event it left; the walk has moved it.
            LazySlot::note_closed(&slot.state.lock(), last);
        }
        Ok(last)
    }

    /// The earliest instant at which some lazily-advanced device's own next
    /// event falls, if any device has one.
    ///
    /// What a run loop bounds its next quantum by. Without it a CPU handed a
    /// 10 000-cycle budget runs thousands of cycles past the dot the PPU raised
    /// vblank on, and the NMI lands that late — the scheduled half of §4.2,
    /// where [`LazyHandle::sync`] is the sampled half.
    ///
    /// A device whose next event has already gone by is not reported: the
    /// caller cannot un-run the cycles that passed it, and clamping a quantum
    /// to an instant that is not in the future would stall the machine instead.
    ///
    /// *Gone by* is measured against [`Scheduler::reached`], the instant the
    /// machine has actually been run to, not against [`Scheduler::now`]: an
    /// event between the two is one no runnable has reached yet.
    pub fn lazy_deadline(&self) -> Option<GlobalTime> {
        self.lazy_deadline_of().map(|(at, _)| at)
    }

    /// [`Scheduler::lazy_deadline`], with the index of the device whose
    /// event it is (the first, on a tie).
    fn lazy_deadline_of(&self) -> Option<(GlobalTime, usize)> {
        let mut best: Option<(GlobalTime, usize)> = None;
        for (index, slot) in self.lazy.iter().enumerate() {
            // A quiet device nothing has reached since the last close is
            // where that close read it ([`Scheduler::sync_lazy_devices`]).
            let event = if slot.quiet_now() && !slot.dirty.load(AtomicOrdering::Relaxed) {
                Some(slot.event.load(AtomicOrdering::Relaxed)).filter(|&e| e != u64::MAX)
            } else {
                slot.next_event_tick()
            };
            let Some(tick) = event else {
                continue;
            };
            let Ok(at) = self.forest.global_time_of_tick(slot.domain, tick) else {
                continue;
            };
            // Gone by, or never: a gated domain's event waits for its clock.
            if at <= self.reached || at == GlobalTime::MAX {
                continue;
            }
            if best.is_none_or(|(b, _)| at < b) {
                best = Some((at, index));
            }
        }
        best
    }

    /// Publishes every lazy device's domain position, for the handles.
    ///
    /// Called after each advance of virtual time. Cheap — there are as many
    /// slots as there are lazily-advanced devices, which is a handful — and
    /// recomputed rather than tracked incrementally, because a guest write that
    /// re-rates or gates a domain moves its tick counter without anything
    /// having advanced.
    fn publish_lazy_positions(&self) {
        for slot in &self.lazy {
            if let Ok(present) = self.forest.ticks(slot.domain) {
                slot.publish(present);
            }
        }
    }

    // -- running ------------------------------------------------------------

    /// Runs one quantum.
    ///
    /// # Errors
    ///
    /// [`SchedError::BudgetExceeded`] if a runnable overran,
    /// [`SchedError::NoHostClock`] under [`ThreadingMode::Accel`] with no
    /// clock injected, or [`SchedError::Clock`].
    pub fn run_quantum(&mut self) -> SchedResult<QuantumReport> {
        self.run_quantum_until(GlobalTime::MAX)
    }

    /// Runs one quantum, but never past `limit`.
    ///
    /// A round ends at its *natural target*: the next point of the quantum
    /// grid, the next queued event, or the next event a lazily-advanced device
    /// has of its own — an instant that depends on virtual time and the
    /// machine's own state and on nothing else.
    /// If `limit` falls *before* that instant the round is not started: virtual
    /// time moves to `limit` with nothing executed, and the round runs whole
    /// when the caller asks for more time.
    ///
    /// That is what makes running for a span and running for the same span in
    /// pieces reach the same state (§11.6). A deadline is an arbitrary instant
    /// chosen by whoever is driving the machine — a frame in a browser, a span
    /// on a command line — and letting it cut a round short would hand every
    /// runnable a budget the unsliced run never handed out, permanently.
    ///
    /// The price is that a caller whose deadlines are finer than the machine's
    /// own boundaries gets its work in bursts rather than a little at a time.
    /// Nothing is lost — budgets come from each tree's absolute position, so a
    /// deferred tick is handed out by the round that owns it — but a caller
    /// that needs execution to track a fine deadline should shorten
    /// [`SchedulerConfig::quantum`], which is what it is for.
    ///
    /// # Errors
    ///
    /// As [`Scheduler::run_quantum`].
    pub fn run_quantum_until(&mut self, limit: GlobalTime) -> SchedResult<QuantumReport> {
        self.run_quantum_bounded(limit, Cut::No)
    }

    /// Runs one quantum, cutting it short at `limit` rather than declining it.
    ///
    /// **Not additive, and that is the point.** A debugger stepping one CPU
    /// cycle at a time cannot wait for a round to end — that is thousands of
    /// cycles, and every breakpoint between here and there would be stepped
    /// over. So this hands out the fragment of a round that fits before
    /// `limit`, which is exactly the scheduling boundary
    /// [`Scheduler::run_quantum_until`] refuses to create.
    ///
    /// Use it for stepping and for nothing else. A run loop that reaches for it
    /// gives up §11.6: two sessions that stop at different instants stop being
    /// comparable, permanently.
    ///
    /// # Errors
    ///
    /// As [`Scheduler::run_quantum`].
    pub fn step_quantum_until(&mut self, limit: GlobalTime) -> SchedResult<QuantumReport> {
        self.run_quantum_bounded(limit, Cut::Yes)
    }

    fn run_quantum_bounded(&mut self, limit: GlobalTime, cut: Cut) -> SchedResult<QuantumReport> {
        // Anything asked for between rounds — a monitor, a reset, a device
        // loaded from a snapshot — lands here, before a single budget is
        // computed from a rate that is about to change. A round's own requests
        // are applied by its tail; this is almost always one atomic load.
        self.apply_clock_requests()?;
        match self.config.mode {
            ThreadingMode::Deterministic => self.run_quantum_deterministic(limit, cut),
            ThreadingMode::Parallel => self.run_quantum_dispatched(limit, cut, Source::Emulated),
            ThreadingMode::Accel => self.run_quantum_dispatched(limit, cut, Source::Host),
        }
    }

    /// Runs quanta until virtual time reaches `deadline`.
    ///
    /// # Errors
    ///
    /// As [`Scheduler::run_quantum`].
    pub fn run_until(&mut self, deadline: GlobalTime) -> SchedResult<()> {
        while self.now < deadline {
            let before = (self.now, self.reached);
            let report = self.run_quantum_until(deadline)?;
            // A round that ended early behind `now` moves `reached` and not
            // virtual time, and is progress all the same.
            if self.now <= before.0 && self.reached == before.1 && report.fired.is_empty() {
                // Nothing moved and nothing fired: jump to the deadline rather
                // than spin on a machine with no runnables and no events. A
                // quantum that stood still *because* an event was due at this
                // very instant is progress, and must not end the loop.
                self.advance_idle_to(deadline)?;
                return Ok(());
            }
        }
        Ok(())
    }

    /// The next instant a round would naturally end at, ignoring the caller.
    ///
    /// Three candidates, and every one of them is an *absolute* instant rather
    /// than an offset from wherever the last round happened to stop:
    ///
    /// * the next point of the quantum grid — a multiple of
    ///   [`SchedulerConfig::quantum`], not `now + quantum`;
    /// * the next queued event, because a CPU that executes through its own NMI
    ///   has already got the answer wrong;
    /// * the next instant a lazily-advanced device has an event of its own, so
    ///   the PPU reaches the dot it raises vblank on even while the CPU is busy
    ///   elsewhere (§4.2, the scheduled half of sync-on-access).
    ///
    /// Being a pure function of virtual time and machine state — never of how
    /// the caller sliced the run — is the whole point. See
    /// [`Scheduler::run_quantum_until`] for what it buys.
    ///
    /// # The end a round is planned with, not always the end it has
    ///
    /// The third candidate is computed from the events devices have *now*,
    /// before any runnable executes. A guest write can give a device an
    /// event inside the round — a timer enabled, a comparator armed — and
    /// that event then ends the round too, through the runnable that caused
    /// it: [`TickCursor::settle`] tells the core where to stop, and the
    /// deterministic round moves its target in to where the core stopped.
    /// The target only ever moves in, and what moves it is machine state at
    /// a guest instruction boundary, so the property above survives.
    fn natural_target(&mut self) -> (GlobalTime, Ended) {
        let mut target = self.next_grid_point();
        let mut why = Ended::ALLOWANCE;
        if let Some(deadline) = self.queue.next_deadline()
            && deadline < target
        {
            target = deadline;
            why = Ended::EVENT;
        }
        self.planned_lazy = None;
        if let Some((at, index)) = self.lazy_deadline_of()
            && at < target
        {
            target = at;
            why = Ended::LAZY;
            self.planned_lazy = Some(index);
        }
        // Clock requests waiting for the instant they were made at: that
        // instant is a boundary, as a queued event's is.
        if let Some((osc, units)) = self.clock_point
            && let Ok(at) = self.forest.global_time_of_units(osc, units)
            && at < target
        {
            target = at;
            why = Ended::EVENT;
        }
        // An event already in the past pulls the target below where the
        // machine has been run to; running backwards is worse than firing it
        // late, so the round stands still and the tail of
        // `run_quantum_deterministic` pops it. The reason survives the clamp:
        // what ended the round is still the thing that was due.
        //
        // The floor is `reached`, which is `now` except after a round that
        // ended early behind an instant a caller had stopped at
        // ([`Scheduler::reached`]): a device's event between the two is ahead
        // of every runnable, and is exactly where the next round has to end.
        (target.max(self.reached), why)
    }

    /// The first multiple of the quantum strictly after `now`.
    ///
    /// A grid anchored at the origin rather than at `now` is what makes an
    /// interrupted run resume on the boundaries it would have used anyway: two
    /// instants in the same cell have the same next boundary, so a caller's
    /// deadline landing mid-cell cannot shift every later one.
    ///
    /// Counted in **nanoseconds** rather than in raw 2⁻⁶⁴-second units,
    /// whenever the quantum is a whole number of them, because that is the unit
    /// callers name deadlines in. A nanosecond is not a dyadic fraction of a
    /// second, so `k` raw quanta drift below `k` quanta-worth of nanoseconds by
    /// up to `k` units — enough that a run of one virtual second would stop a
    /// hair before the second and leave the cycle beginning there for the next
    /// call. Counting the grid the way the caller counts the deadline puts the
    /// two on the same points: [`GlobalTime::from_nanos`] rounds once, the same
    /// way, on both sides.
    ///
    /// A zero quantum returns `now`, which stalls the machine — deliberately,
    /// because [`Machine::run_until`](crate::machine::Machine::run_until)
    /// reports that as the configuration error it is rather than spinning.
    fn next_grid_point(&self) -> GlobalTime {
        if let Some(nanos) = self.quantum_nanos {
            let here = self.now.as_nanos() / nanos;
            // At most twice: `from_nanos` rounds down, so the boundary that
            // `now`'s own nanosecond count names can land at or before `now`
            // itself. The one after it cannot, a quantum being a whole
            // nanosecond or more.
            for cell in [here.saturating_add(1), here.saturating_add(2)] {
                let at = GlobalTime::from_nanos(cell.saturating_mul(nanos));
                if at > self.now {
                    return at;
                }
            }
        }
        let quantum = self.config.quantum.raw();
        if quantum == 0 {
            return self.now;
        }
        let cell = self.now.raw() / quantum;
        GlobalTime::from_raw(cell.saturating_add(1).saturating_mul(quantum))
    }

    fn run_quantum_deterministic(
        &mut self,
        limit: GlobalTime,
        cut: Cut,
    ) -> SchedResult<QuantumReport> {
        let from = self.now;
        // Which runnables have nothing to do this round, asked once and
        // before any of them executes ([`Runnable::idle`]).
        let idle = self.idle_runnables();
        // Crystals two runnables share this round. Nothing on one is given a
        // live view — see [`Scheduler::shared_crystals`] — and a device on
        // one is told so before the round's target is read from it
        // ([`LazyHandle::crowded`]).
        let shared = self.shared_crystals(idle);
        self.mark_crowded(&shared);
        let (mut natural, mut why) = self.natural_target();
        // How the coupled runnables stand, asked the same way, and what
        // that does to where the round ends ([`TickCursor::couple`]).
        // Nothing, with nothing asked, on a machine that couples none.
        let coupled = self.coupled_runnables(idle, &mut natural, &mut why);
        // `mut`: a runnable that ends its call at an event which came into
        // existence while it executed pulls the round's end in to where it
        // stopped. The target only ever moves in.
        let mut target = match cut {
            // A debugger's fragment. See [`Scheduler::step_quantum_until`] for
            // why this exists and why nothing else may use it.
            Cut::Yes => natural.min(limit),
            Cut::No => natural,
        };
        if target > limit {
            return self.decline_round(from, limit);
        }

        let mut consumed = Vec::with_capacity(self.runnables.len());
        let count = self.runnables.len();
        self.open_turns(coupled);
        // The round-robin's order, with every runnable on a crystal a device
        // asked to trail ([`LazyHandle::trail`]) moved behind the rest, and
        // every sleeper behind both — which on a machine with no sleeper and
        // no trailing crystal, and on one that couples nothing, is the
        // round-robin's order.
        let first = self.cursor;
        let trailing = self.trailing_runnables() & !coupled.parked;
        // The runnable that ended its turn because it changed a waiting
        // runnable's input, if one did: it goes first in the next round.
        let mut signaller = None;
        // The earliest instant a turn asked for a clock change at
        // ([`TickCursor::yield_for_clock`]).
        let mut clock_mark = None;
        let rotation = move || (0..count).map(move |i| (first + i) % count);
        let order = rotation()
            .filter(|index| (coupled.parked | trailing) & runnable_bit(*index) == 0)
            .chain(rotation().filter(|index| trailing & runnable_bit(*index) != 0))
            .chain(rotation().filter(|index| coupled.parked & runnable_bit(*index) != 0));
        for index in order {
            let id = RunnableId(index as u32);
            let domain = self.runnables[index].domain;
            if coupled.all != 0 {
                self.begin_turn(index, coupled);
            }
            let span = self.ticks_until(domain, target)?;
            let allowed = self.cap(span);
            if allowed == 0 {
                consumed.push((id, 0));
                continue;
            }
            if idle & runnable_bit(index) != 0 {
                // Not run, and moved on by the whole of what it was owed:
                // exactly what its `run` would have reported, without the
                // call and without a second runnable on the crystal.
                self.advance_runnable(domain, allowed)?;
                consumed.push((id, allowed));
                continue;
            }
            let budget = Budget {
                until: target,
                ticks: allowed,
            };
            let Some(mut runnable) = self.runnables[index].inner.take() else {
                consumed.push((id, 0));
                continue;
            };
            // Everything sampled while this runnable executes must see where it
            // has got to, not where the quantum began (see [`TickCursor`]).
            let cursor = self.runnables[index].cursor.clone();
            let anchor = self.forest.ticks(domain).ok();
            if let Some(at) = anchor {
                cursor.set_anchor(at);
            }
            let armed = self.arm_live_cursors(index, &cursor, &shared);
            cursor.set_view(self.read_view(index, target));
            let stops = cursor.wants_stops();
            if stops {
                let view = self.stop_view(index, target, allowed);
                // A runnable with a stop view can be told to end its turn
                // where it changes a waiting runnable's input
                // ([`TickCursor::hold_input`]), or where a device on
                // another crystal needs its own side to catch up
                // ([`LazyHandle::yield_executing`]).
                self.turns
                    .can_yield
                    .store(view.is_some(), AtomicOrdering::Relaxed);
                cursor.open_stops(view);
            }
            // Whose instructions an input a device receives during this
            // call comes from ([`LazyHandle::input_tick`]).
            self.readers.executing.store(index, AtomicOrdering::Relaxed);
            let used = runnable.run(budget);
            self.readers
                .executing
                .store(NOBODY_EXECUTING, AtomicOrdering::Relaxed);
            let stop = if stops {
                let (stop, view) = cursor.close_stops();
                self.spare_stop = view;
                stop
            } else {
                None
            };
            if stops {
                self.turns.can_yield.store(false, AtomicOrdering::Relaxed);
                self.turns.yield_now.store(false, AtomicOrdering::Relaxed);
                self.turns.yield_exact.store(false, AtomicOrdering::Relaxed);
                self.turns.clock_asked.store(false, AtomicOrdering::Relaxed);
            }
            let clock_at = self.turns.clock_at.swap(0, AtomicOrdering::Relaxed);
            if coupled.all != 0
                && signaller.is_none()
                && self.turns.yielded.load(AtomicOrdering::Relaxed)
            {
                signaller = Some(index);
            }
            self.spare_read = cursor.set_view(None);
            self.disarm_live_cursors(index, armed);
            self.runnables[index].inner = Some(runnable);
            if used.ticks > allowed {
                return Err(SchedError::BudgetExceeded {
                    runnable: id,
                    budget: allowed,
                    consumed: used.ticks,
                });
            }
            if used.ticks > 0 {
                self.advance_runnable(domain, used.ticks)?;
            }
            consumed.push((id, used.ticks));
            // The runnable was told to stop at a device's new event and did:
            // it reports the stop as consumed, short of its budget. The
            // round now ends at the instant it stands on — never below it,
            // which is what keeps the event from being delivered ahead of
            // the runnable that caused it. A runnable that returned short
            // for another reason (an exit, a core with nowhere to run) has
            // not reached its stop and moves nothing, as it never did.
            if let (Some(stop), Some(anchor)) = (stop, anchor)
                && used.ticks < allowed
                && anchor.saturating_add(used.ticks) >= stop
            {
                let osc = self.forest.root_of(domain)?;
                let here = self
                    .forest
                    .global_time_of_units(osc, self.forest.position(domain)?)?;
                if here < target {
                    target = here;
                    why = Ended::LAZY;
                    self.mid_round_stops += 1;
                }
            }
            // A clock change this runnable asked for belongs to the
            // instruction boundary after the write: its position there, in
            // its crystal's units, is where the change is applied. Its turn
            // ended there and so, as a rule, did the round. When the budget
            // ran out inside that instruction instead — the round's end was
            // an event somewhere in its cycles — the round closes short of
            // the write, and the change waits for it rather than land a few
            // cycles early, by an amount that depends on where some other
            // device put its event. Either way the point, and not the
            // round's end or where rounding left the crystal, decides it.
            if clock_at != 0 {
                let point = self.unit_point(domain, clock_at - 1)?;
                let at = self.forest.global_time_of_units(point.0, point.1)?;
                if clock_mark.is_none_or(|(_, mark)| at < mark) {
                    clock_mark = Some((point, at));
                }
            }
        }
        if let Some((point, _)) = clock_mark {
            self.clock_point = Some(point);
        }
        self.rounds += 1;
        if let Some(index) = self.planned_lazy {
            if self.lazy_ends.len() <= index {
                self.lazy_ends.resize(index + 1, 0);
            }
            self.lazy_ends[index] += 1;
        }
        if count > 0 {
            // A runnable that has just signalled another goes first in the
            // next round, in place of the round-robin's choice. What a
            // processor does after it has woken another is, nearly always,
            // wait for the answer: run first, it goes to sleep within a few
            // instructions and ends that round too ([`Stops::park`]), and
            // the answer then reaches it asleep, on its own cycle. Run
            // second it would instead execute those instructions *behind*
            // the processor it woke, and read the answer out of memory
            // before, in its own time, the answer had been given.
            //
            // The round-robin's position is the one piece of turn-taking
            // state a snapshot carries, so this is in it and a resumed run
            // takes the same turns.
            self.cursor = signaller.unwrap_or((self.cursor + 1) % count);
        }
        if self.exit_was_requested() {
            why = Ended::EXIT;
        }
        if coupled.all != 0 {
            self.release_held_inputs();
        }

        self.close_round(from, target, consumed, why)
    }

    /// Ask every coupled runnable how it stands as a round begins
    /// ([`TickCursor::couple`]), and move the round's planned end in for
    /// what they answer:
    ///
    /// * to the first tick at which a sleeper wakes of its own accord
    ///   ([`Runnable::parked`]), so that a runnable asleep at the top of a
    ///   round is asleep for all of it;
    /// * to a slice past the hindmost of two coupled runnables that are
    ///   awake on one crystal, so that neither runs further ahead of the
    ///   other than that.
    ///
    /// Before the round is declined or not, because where it ends is what
    /// decides that — and asking changes nothing, so a declined round has
    /// still aged nobody.
    ///
    /// # Why a slice is counted from where the runnables stand
    ///
    /// The quantum's grid is anchored at the origin so that a caller's
    /// deadline cannot shift it ([`Scheduler::next_grid_point`]). A slice
    /// needs no such anchor: it is measured from positions, and a declined
    /// round moves no position, so the same rounds come out however the run
    /// was cut. Counting from the hindmost runnable rather than on a grid
    /// also keeps a round from being a tick long because one of the two
    /// stood just short of a grid line the other had passed.
    fn coupled_runnables(&self, idle: u64, target: &mut GlobalTime, why: &mut Ended) -> Coupled {
        let mut coupled = Coupled::default();
        // The awake ones, by crystal: `(crystal, position in its units,
        // slice in its units)` each.
        let mut awake: Vec<(OscillatorId, u64, u64)> = Vec::new();
        for (index, slot) in self.runnables.iter().enumerate().take(64) {
            let slice = slot.cursor.slice();
            if slice == 0 {
                continue;
            }
            let bit = runnable_bit(index);
            coupled.all |= bit;
            // Neither awake nor asleep: one is not run at all this round
            // and the other's clock is stopped.
            if idle & bit != 0 {
                continue;
            }
            let Some(osc) = self.active_root(slot.domain) else {
                continue;
            };
            let Some(runnable) = slot.inner.as_ref() else {
                continue;
            };
            let (Ok(here), Ok(per_tick)) = (
                self.forest.position(slot.domain),
                self.forest.domain(slot.domain).map(|d| d.units_per_tick()),
            ) else {
                continue;
            };
            let instant = |ticks: u64| {
                let units = here.checked_add(ticks.checked_mul(per_tick)?)?;
                self.forest.global_time_of_units(osc, units).ok()
            };
            match runnable.parked() {
                Some(u64::MAX) => coupled.parked |= bit,
                Some(ticks) => match instant(ticks) {
                    // It wakes at an instant this round can end on: asleep
                    // until then.
                    Some(wake) if wake > self.reached => {
                        coupled.parked |= bit;
                        if wake < *target {
                            *target = wake;
                            *why = Ended::LAZY;
                        }
                    }
                    // It wakes now, as near as an instant can say: awake.
                    Some(_) => {
                        coupled.awake |= bit;
                        awake.push((osc, here, slice.saturating_mul(per_tick)));
                    }
                    // Too far off to name: nothing of its own wakes it in
                    // any round that matters.
                    None => coupled.parked |= bit,
                },
                None => {
                    coupled.awake |= bit;
                    awake.push((osc, here, slice.saturating_mul(per_tick)));
                }
            }
        }
        for (i, (osc, ..)) in awake.iter().enumerate() {
            if awake[..i].iter().any(|(other, ..)| other == osc) {
                continue;
            }
            let mut sharing = awake.iter().filter(|(other, ..)| other == osc);
            let (Some(a), Some(b)) = (sharing.next(), sharing.next()) else {
                continue;
            };
            let (hindmost, slice) = sharing.fold(
                (a.1.min(b.1), a.2.min(b.2)),
                |(hindmost, slice), (_, here, units)| (hindmost.min(*here), slice.min(*units)),
            );
            let Some(end) = hindmost.checked_add(slice) else {
                continue;
            };
            if let Ok(end) = self.forest.global_time_of_units(*osc, end)
                && end > self.reached
                && end < *target
            {
                *target = end;
                *why = Ended::ALLOWANCE;
            }
        }
        coupled
    }

    /// Put the round's turn-taking state at its start: every coupled
    /// runnable waiting for its turn, nobody told to end theirs.
    fn open_turns(&self, coupled: Coupled) {
        if coupled.all == 0 {
            return;
        }
        let turns = &*self.turns;
        turns.can_yield.store(false, AtomicOrdering::Relaxed);
        turns.yield_now.store(false, AtomicOrdering::Relaxed);
        turns.yielded.store(false, AtomicOrdering::Relaxed);
        turns.held.store(false, AtomicOrdering::Relaxed);
        turns
            .awake_waiting
            .store(coupled.awake.count_ones(), AtomicOrdering::Relaxed);
        for (index, slot) in self.runnables.iter().enumerate().take(64) {
            let bit = runnable_bit(index);
            if coupled.all & bit != 0 {
                let inner = &*slot.cursor.inner;
                inner.waiting.store(true, AtomicOrdering::Relaxed);
                inner
                    .asleep
                    .store(coupled.parked & bit != 0, AtomicOrdering::Relaxed);
            }
        }
    }

    /// Runnable `index`'s turn has come: from here on a change to its
    /// inputs is its own doing, or comes from a turn after its own, and is
    /// shown to it as it happens.
    fn begin_turn(&self, index: usize, coupled: Coupled) {
        let bit = runnable_bit(index);
        if coupled.all & bit == 0 {
            return;
        }
        self.runnables[index]
            .cursor
            .inner
            .waiting
            .store(false, AtomicOrdering::Relaxed);
        if coupled.awake & bit != 0 {
            let turns = &*self.turns;
            let waiting = turns.awake_waiting.load(AtomicOrdering::Relaxed);
            turns
                .awake_waiting
                .store(waiting.saturating_sub(1), AtomicOrdering::Relaxed);
        }
    }

    /// Let go of every input a coupled runnable held back during the round
    /// that has just run ([`TickCursor::hold_input`]): every runnable now
    /// stands at or past the instant each one changed.
    fn release_held_inputs(&self) {
        let turns = &*self.turns;
        if !turns.held.load(AtomicOrdering::Relaxed) {
            return;
        }
        turns.held.store(false, AtomicOrdering::Relaxed);
        for slot in &self.runnables {
            let inner = &*slot.cursor.inner;
            if !inner.holding.load(AtomicOrdering::Relaxed) {
                continue;
            }
            inner.holding.store(false, AtomicOrdering::Relaxed);
            // Cloned out: the callback takes the runnable's own locks.
            let release = inner.release.lock().as_ref().map(|r| Arc::clone(&r.0));
            if let Some(release) = release {
                release();
            }
        }
    }

    /// Whether any runnable was asked to unwind during the round that just
    /// ended.
    ///
    /// A handful of relaxed loads once per round — not per tick — so it is
    /// below the noise of anything else the round does. It reads the flags
    /// *after* the runnables returned, which is the only place the answer is
    /// known: a flag raised mid-round is exactly the thing that made the round
    /// short.
    fn exit_was_requested(&self) -> bool {
        self.runnables
            .iter()
            .any(|slot| slot.cursor.exit_requested())
    }

    /// A round the caller's deadline falls inside: virtual time moves to the
    /// deadline, nothing executes, and the round runs whole when the caller
    /// asks for more time.
    ///
    /// Running the fragment instead — which is what this did, and what made
    /// `run_for` non-additive — hands every runnable a budget the unsliced run
    /// never handed out, and then hands out the remainder in a second pass. Two
    /// runnables that observe each other diverge there and never converge
    /// again. `riscv-virt` is the measured case: its 16550 pumps its port once
    /// per call, so an extra pass is an extra character. Rotating the
    /// round-robin only on a completed round fixes the ordering but not that.
    ///
    /// Nothing is lost by waiting. Budgets come from each tree's absolute
    /// position (see [`Scheduler::ticks_until`]), so the ticks this defers are
    /// handed out by the round that ends up owning them. No event can fall in
    /// the skipped interval either: one at or before `limit` would have been
    /// the natural target.
    ///
    /// # Nobody ran, so nobody ages
    ///
    /// Virtual time is the only thing that moves here, **on a machine that has
    /// a runnable**. A crystal no runnable drives — a Game Boy cartridge's
    /// real-time clock, a CLINT's `mtime`, a PC's 8254 — is then *not* carried
    /// to the deadline, and that is the whole of the difference between this
    /// and [`Scheduler::advance_idle_to`]. A machine with **no** runnable at
    /// all keeps the old behaviour, and the body says why.
    ///
    /// Carrying it would age it through an interval no processor executed
    /// through, so a guest that reads such a counter against its own cycle
    /// count is told that time passed while it did nothing. It is repaid to
    /// everyone together instead: the next round's close converts every
    /// passive tree from absolute time
    /// ([`Scheduler::advance_undriven_trees`]), so the tree lands on exactly
    /// the tick it would have had anyway, and in between the machine's
    /// crystals stay at one instant.
    ///
    /// Measured, before this rule: a 100 ms `riscv-virt` run left `cpu0` at
    /// 99 ms and the CLINT at 99.9999 ms — a passive crystal a whole round
    /// ahead of the processor whose `time` CSR is a view of it. On a PC driven
    /// in one-millisecond calls, which is how `tests/x86boot` drives a kernel,
    /// a guest measuring the 8254 against its own time-stamp counter saw
    /// 20.418 cycles per tick where the two crystals fix 20.952 — 2.6%, and
    /// worse the more finely the caller sliced. `tests/run_for_additive.rs`
    /// holds both halves.
    fn decline_round(&mut self, from: GlobalTime, limit: GlobalTime) -> SchedResult<QuantumReport> {
        if self.runnables.is_empty() {
            // Nothing here has a processor to wait for, and a declined round is
            // the only way a clock ever moves on such a machine: a bare device
            // on a bench — `dev::stm32::tim`'s board is a timer and a RAM and
            // asks for half a millisecond at a time — or a board whose cores
            // have all been taken away. Carrying the passive trees is then not
            // running ahead of anybody; it is the whole of time passing.
            self.advance_idle_to(limit)?;
        } else if limit > self.now {
            self.now = limit;
            // Nothing is due in the interval skipped — a queued event or a
            // device's own at or before `limit` would have been the round's
            // target, and the round would not have been declined — so
            // measuring what is due from `limit` loses nothing, and it is
            // what every snapshot taken here has always recorded as the one
            // instant it carries. See [`Scheduler::reached`].
            self.reached = limit;
            // The frontier stays where it is: nothing executed, and the next
            // round to run still begins where the last one ended
            // ([`Scheduler::frontier`]).
            //
            // The positions are republished although no tree moved: a lazy
            // slot's `present` is derived from its tree, so this is a no-op
            // that keeps the "virtual time changed, so republish" rule in one
            // piece rather than a special case to remember.
            self.publish_lazy_positions();
        }
        let mut fired = Vec::new();
        while let Some(e) = self.queue.pop_due(self.now) {
            fired.push(e);
        }
        Ok(QuantumReport {
            from,
            to: self.now,
            consumed: Vec::new(),
            fired,
            ended: Ended::DECLINED,
        })
    }

    /// The tail every round shares: passive crystals, virtual time, the
    /// positions lazily-advanced devices are caught up to, and the events that
    /// became due.
    fn close_round(
        &mut self,
        from: GlobalTime,
        target: GlobalTime,
        consumed: Vec<(RunnableId, u64)>,
        ended: Ended,
    ) -> SchedResult<QuantumReport> {
        // Trees nothing drives — a bare RTC crystal — still have to reach the
        // present, and the only way there is through absolute time. This is a
        // legitimate cross-tree conversion: there is no intra-tree alternative.
        self.advance_undriven_trees(target)?;

        // Where the machine has been run to, and virtual time — which is the
        // same instant unless this round ended early, behind an instant a
        // caller's deadline had already moved virtual time to
        // ([`Scheduler::reached`]). Virtual time never goes back.
        self.reached = target;
        self.frontier = target;
        self.now = self.now.max(target);
        // After every tree has been carried to `target` at the rate it ran the
        // round at, and before anything reads a position: this is the boundary
        // a guest write made inside the round takes effect at.
        self.apply_clock_requests()?;
        // Before the events are popped, so a handler reached through a handle
        // sees the position the event fired at rather than the previous one.
        self.publish_lazy_positions();
        // Due at the instant the machine was run to, not at virtual time. The
        // two are one instant unless this round ended behind an instant a
        // caller had stopped at ([`Scheduler::reached`]), and then a queued
        // event between them belongs to a round that has not run yet: popped
        // here it would fire with every runnable short of it, which is the
        // thing a queued event bounds a round to prevent.
        let mut fired = Vec::new();
        while let Some(e) = self.queue.pop_due(self.reached) {
            fired.push(e);
        }
        Ok(QuantumReport {
            from,
            to: self.now,
            consumed,
            fired,
            ended,
        })
    }

    /// One round with a thread per runnable and a rendezvous barrier at the end
    /// (`ROADMAP.md` §4.2's `parallel`) — **and, with `source` set to
    /// [`Source::Host`], §4.2's `accel`.**
    ///
    /// The two modes are one function because they differ in exactly one
    /// thing: where the round's elapsed virtual time comes from. Everything
    /// else — the budgets, the submission, the barrier, the overrun check,
    /// the cursor arming — is the same code, and
    /// writing it twice is how the two would drift apart. [`Source`] is the
    /// difference, stated once.
    ///
    /// # What is the same as the deterministic round, and why
    ///
    /// Everything except *where the work runs*. The round's target is the same
    /// natural target — the quantum grid, the next queued event, the next event
    /// a lazily-advanced device has of its own — and every budget still comes
    /// from its tree's absolute position through
    /// [`Scheduler::ticks_until`]. So a parallel machine executes the same
    /// number of guest ticks in the same number of rounds as a deterministic
    /// one; what differs is only the order in which two runnables' memory
    /// effects interleave, which is exactly the thing §4.2 says this mode gives
    /// up and nothing more.
    ///
    /// A deadline inside a round still declines the round, so
    /// [`Machine::run_for`](crate::machine::Machine::run_for) keeps its shape
    /// here too — not its state hash, which no mode can promise once two CPUs
    /// race, but the property that the *set of rounds* does not depend on how
    /// the caller sliced the run.
    ///
    /// # The barrier
    ///
    /// `submit` for every runnable **but one**, that one on this thread, then
    /// `join` for each submitted job. The joins are the barrier: nothing is put
    /// back in its slot, no domain is advanced and no event is popped until
    /// every job has finished, and `join` is a happens-before edge, so the
    /// bookkeeping below reads everything the jobs wrote. Submitting in
    /// registration order and joining in registration order also means the
    /// *bookkeeping* is deterministic given the consumed counts — the
    /// non-determinism is confined to what those counts are and to what the
    /// guests saw of each other.
    ///
    /// Keeping one runnable here is not a micro-optimisation, it is what
    /// decides whether the mode is worth using on a two-CPU machine. A round
    /// costs roughly a couple of microseconds per *dispatched* job — a queue
    /// push, a wake, and a wait — against which a round's actual work must be
    /// measured. Two CPUs at ten thousand ticks a round — what
    /// [`SchedulerConfig::max_ticks_per_quantum`] used to impose on every
    /// board, and what a slow one still lands on — is well inside the
    /// region where two dispatches cost more than the second core saves;
    /// one dispatch and a driver thread that works instead of blocking roughly
    /// halves that overhead. It is still a real cost, and
    /// [`ThreadingMode::Parallel`]'s own documentation says where the crossover
    /// lies rather than claiming there is not one.
    ///
    /// # An event that appears mid-round ends the round there
    ///
    /// As in the deterministic round, a runnable that gives a device an
    /// event while it executes — a write that starts a timer or a DMA
    /// transfer — is told to stop at it ([`TickCursor::settle`]), and the
    /// round closes at the instant it stopped on. The others are already in
    /// flight towards the target the round was planned with and cannot be
    /// pulled in: they run on to it and stand ahead of the round's close,
    /// in positions of their own ([`Scheduler::advance_runnable`]), until
    /// the crystal catches up. Each runnable's stop view and touch mark are
    /// its own ([`TouchBoard`]), so it is the runnable whose access made the
    /// event that is sure to hear of it.
    ///
    /// This is not a refinement. Without it a processor that started a DMA
    /// transfer and polled for its end polled to the end of a round planned
    /// before the transfer existed — a whole quantum per transfer — and
    /// `m5stickv`'s MaixPy, formatting its SPIFFS with thousands of them,
    /// took most of a minute of guest time to get through a format the
    /// deterministic round finishes in a tenth of a second.
    ///
    /// Not under [`Source::Host`], where a round's end is the wall's to say.
    ///
    /// # Which runnables get a thread
    ///
    /// Every one, on a board none of whose processors asks to be paced
    /// against its peers ([`TickCursor::pace_against_peers`]) — and on one
    /// whose processors do, those processors, two or more on one crystal;
    /// everything else (a UART's pump, a DMA engine) takes its turn on the
    /// thread that drives the round, which is cheaper than a dispatch. A
    /// processor asleep then sleeps no further ahead than the slowest peer
    /// awake, and waits for it ([`Peers`]), when every one of them has a
    /// thread.
    ///
    /// # The round-robin cursor
    ///
    /// Not rotated: there is no "first" runnable to rotate away from. It is
    /// still carried through a snapshot, so a machine saved in parallel mode
    /// and restored in deterministic mode resumes its round-robin where the
    /// last deterministic round left it rather than at zero.
    fn run_quantum_dispatched(
        &mut self,
        limit: GlobalTime,
        cut: Cut,
        source: Source,
    ) -> SchedResult<QuantumReport> {
        let from = self.now;
        // Not computed under `Source::Host`: it is unused there, and it walks
        // every lazy slot on a path that now runs once per guest exit.
        // `why` starts at the allowance because that is what a `Source::Host`
        // round always ends on: the quantum sizes the budgets and the wall
        // decides the rest, so neither a queued event nor a lazy deadline can
        // be the thing that ended it.
        let (natural, mut why) = match source {
            Source::Emulated => self.natural_target(),
            Source::Host => (from, Ended::ALLOWANCE),
        };
        let target = match (source, cut) {
            // Under acceleration the target is **only** an allowance: it sizes
            // the budgets and nothing else, because where the round ends is
            // read off the host clock afterwards. So it is a whole quantum
            // ahead of `now`, and neither the natural target nor the caller's
            // deadline may pull it in.
            //
            // Both would pull it all the way to `now`, and that is fatal
            // rather than conservative. An event already due clamps
            // [`Scheduler::natural_target`] to the present; a budget of zero
            // ticks takes the runnable out of the round entirely; and a round
            // that runs nothing still advances virtual time to the wall, so
            // the device whose event was late reschedules into the past again
            // and the machine never enters the guest a second time. The same
            // goes for a deadline falling inside a round: declining it is what
            // makes [`Machine::run_for`](crate::machine::Machine::run_for)
            // additive (§11.6), and additivity is not on offer once rounds are
            // cut by the wall — while *not entering the guest* is a machine
            // that has stopped. The caller's deadline is honoured by the run
            // loop above, which compares it against a `now` that is the wall.
            // A zero quantum leaves this round with nothing to hand out. The
            // other modes report that through their caller — a round that
            // moves no virtual time is what
            // [`Machine::run_until`](crate::machine::Machine::run_until) turns
            // into "the scheduler quantum is zero" — and this one must reach
            // the same place rather than spin the guest on an empty budget for
            // ever, so it declines to move the clock too.
            (Source::Host, _) if self.config.quantum.raw() == 0 => {
                return self.close_round(from, from, Vec::new(), Ended::ALLOWANCE);
            }
            (Source::Host, _) => from.saturating_add(self.config.quantum),
            (Source::Emulated, Cut::Yes) => natural.min(limit),
            (Source::Emulated, Cut::No) => natural,
        };
        if source == Source::Emulated && target > limit {
            return self.decline_round(from, limit);
        }

        let count = self.runnables.len();
        let mut allowed = Vec::with_capacity(count);
        // Every runnable from its own position to the target, exactly as the
        // deterministic round hands it out: two on one crystal each get the
        // whole span, and neither is reserved against the other
        // ([`Scheduler::advance_runnable`]).
        for index in 0..count {
            let domain = self.runnables[index].domain;
            let span = self.ticks_until(domain, target)?;
            allowed.push(self.cap(span));
        }

        // The host reading that opens the round. Taken before anything runs so
        // that the span it measures is exactly the span the guests were given.
        let opened = match source {
            Source::Host => {
                let at = self.host_nanos()?;
                // Anchored *here* rather than at the close, or the very first
                // round would measure its own length as zero and virtual time
                // would start one round behind the wall for ever.
                if self.accel_anchor.is_none() {
                    self.accel_anchor = Some((at, self.now));
                }
                Some(at)
            }
            Source::Emulated => None,
        };

        self.arm_parallel_cursors();
        // Every runnable's read view, built before any of them runs, from the
        // same forest the deterministic round builds them from: a read of a
        // counter at the reader's own position involves nobody else, which is
        // why this — unlike the live views above — needs no rule about who
        // shares a crystal.
        //
        // And its stop view, for the same reason: what it converts is a
        // device's event into *this* runnable's ticks, from this runnable's
        // own position. See "An event that appears mid-round" above.
        let mut anchors: Vec<Option<u64>> = alloc::vec![None; count];
        let mut stopping: Vec<bool> = alloc::vec![false; count];
        // What `stop_view` asks of a slot is whether it is caught up along
        // this runnable's cursor, and nothing here records a turn: the slot
        // itself is asked (`LazySlot::places_writes_for`).
        self.turn.known = false;
        if self.spare_stops.len() != count {
            self.spare_stops.resize_with(count, || None);
        }
        for index in 0..count {
            let anchor = self.forest.ticks(self.runnables[index].domain).ok();
            if let Some(at) = anchor {
                self.runnables[index].cursor.set_anchor(at);
            }
            anchors[index] = anchor;
            let view = self.read_view(index, target);
            self.runnables[index].cursor.set_view(view);
            let cursor = self.runnables[index].cursor.clone();
            if source == Source::Emulated
                && cursor.wants_stops()
                && allowed[index] > 0
                && self.runnables[index].inner.is_some()
            {
                self.spare_stop = self.spare_stops[index].take();
                let view = self.stop_view(index, target, allowed[index]);
                self.spare_stops[index] = self.spare_stop.take();
                stopping[index] = view.is_some();
                cursor.open_stops(view);
            }
        }

        let mut used_by: Vec<Option<Consumed>> = alloc::vec![None; count];

        // Which runnables actually have work. The last of them stays on this
        // thread: the driver would otherwise submit every job and then block,
        // which wastes a core and pays a queue round trip for a runnable that
        // is already here. One less dispatch per round is the difference
        // between a two-CPU machine being faster in this mode and being
        // slower — see the module docs on what the barrier costs.
        let mut work: Vec<usize> = allowed
            .iter()
            .zip(&self.runnables)
            .enumerate()
            .filter(|(_, (ticks, slot))| **ticks > 0 && slot.inner.is_some())
            .map(|(index, _)| index)
            .collect();

        // Cloned out of `self` so the submission loop can borrow the runnables
        // mutably while it holds the pool.
        let pool = self.pool.clone();
        let threads = pool.as_ref().map_or(0, |p| p.workers());
        // The processors of a multiprocessor: runnables that pace themselves
        // against their peers ([`TickCursor::pace_against_peers`]) and share
        // a crystal, at one rate, with another that does and has work this
        // round. On a board that
        // has them, they are what the host threads are for, and everything
        // else — a UART's pump, a DMA engine's few ticks — runs on this thread
        // before this thread's own processor: a dispatch costs more than such
        // a runnable's whole turn, and a board with three UARTs paid three of
        // them a round. A board with none (two processors on two crystals)
        // dispatches every runnable, as it always did.
        let paces = |i: usize| {
            self.runnables[i]
                .cursor
                .inner
                .paces
                .load(AtomicOrdering::Relaxed)
        };
        let crowd: Vec<usize> = work
            .iter()
            .copied()
            .filter(|&i| {
                let domain = self.runnables[i].domain;
                paces(i)
                    && work.iter().any(|&j| {
                        j != i && paces(j) && self.ticks_alike(domain, self.runnables[j].domain)
                    })
            })
            .collect();
        let mut first: Vec<usize> = Vec::new();
        if crowd.len() > 1 && threads > 0 {
            first = work
                .iter()
                .copied()
                .filter(|i| !crowd.contains(i))
                .collect();
            work = crowd;
        }
        let here = work.pop();
        // Who paces a sleep against whom ([`Peers`]): the processors of one
        // crystal, all executing — and only when every one of them has a host
        // thread, since a sleeper waiting on a peer that is queued behind it
        // would wait for ever.
        let running: Vec<usize> = work.iter().copied().chain(here).collect();
        let paced = source == Source::Emulated && running.len() > 1 && work.len() <= threads;
        for &index in first.iter().chain(&running) {
            let peers = if paced && paces(index) {
                let domain = self.runnables[index].domain;
                let others: Vec<TickCursor> = running
                    .iter()
                    .filter(|&&j| {
                        j != index && paces(j) && self.ticks_alike(domain, self.runnables[j].domain)
                    })
                    .map(|&j| self.runnables[j].cursor.clone())
                    .collect();
                (!others.is_empty()).then(|| Peers {
                    others: Arc::from(others),
                })
            } else {
                None
            };
            let at = anchors[index].unwrap_or(0);
            self.runnables[index].cursor.enter(at, peers);
        }
        let mut handles: Vec<Dispatched> = Vec::with_capacity(work.len());
        for index in work {
            let budget = Budget {
                until: target,
                ticks: allowed[index],
            };
            let mut runnable = self.runnables[index]
                .inner
                .take()
                .expect("checked just above");
            let cursor = self.runnables[index].cursor.clone();
            let in_flight = Arc::clone(&self.in_flight);
            let anchor = anchors[index].unwrap_or(0);
            match pool.as_ref() {
                // The job owns the runnable for the length of the round, which
                // is what makes `&mut self` on `Runnable::run` reachable from a
                // worker thread at all: the box moves there and comes back.
                //
                // It leaves the round itself, on its own thread, the moment
                // its call returns: a peer asleep and waiting on it must not
                // wait for the barrier, which waits for that peer.
                Some(pool) => handles.push((
                    index,
                    pool.submit(move || {
                        let used = in_flight.run_on_thread(&cursor, &mut *runnable, budget);
                        cursor.leave(anchor.saturating_add(used.ticks));
                        (runnable, used)
                    }),
                )),
                // No pool at all: run it here, in registration order. A
                // parallel machine on a backend with no threads is still a
                // machine that runs (§11.3).
                None => {
                    let used = in_flight.run_on_thread(&cursor, &mut *runnable, budget);
                    cursor.leave(anchor.saturating_add(used.ticks));
                    self.runnables[index].inner = Some(runnable);
                    used_by[index] = Some(used);
                }
            }
        }

        // This thread's share, running alongside everything submitted above:
        // the runnables that are not a multiprocessor's, then its own.
        for index in first.iter().copied().chain(here) {
            let budget = Budget {
                until: target,
                ticks: allowed[index],
            };
            let mut runnable = self.runnables[index]
                .inner
                .take()
                .expect("checked just above");
            let used =
                self.in_flight
                    .run_on_thread(&self.runnables[index].cursor, &mut *runnable, budget);
            let at = anchors[index].unwrap_or(0).saturating_add(used.ticks);
            self.runnables[index].cursor.leave(at);
            self.runnables[index].inner = Some(runnable);
            used_by[index] = Some(used);
        }

        // The rendezvous.
        for (index, handle) in handles {
            let (runnable, used) = handle.join();
            self.runnables[index].inner = Some(runnable);
            used_by[index] = Some(used);
        }
        for &index in first.iter().chain(&running) {
            self.runnables[index].cursor.enter(0, None);
            self.runnables[index].cursor.leave(0);
        }
        let mut stops: Vec<Option<u64>> = alloc::vec![None; count];
        for index in 0..count {
            if !stopping[index] {
                continue;
            }
            let (stop, view) = self.runnables[index].cursor.close_stops();
            stops[index] = stop;
            self.spare_stops[index] = view;
        }
        self.disarm_parallel_cursors();

        let mut consumed = Vec::with_capacity(count);
        let mut target = target;
        for index in 0..count {
            let used = used_by[index].unwrap_or_default();
            match source {
                Source::Emulated => self.record_consumption(index, allowed[index], used)?,
                // The overrun check still applies — a runnable that claims more
                // than it was given is a bug in either mode — but the count is
                // not what moves the clock here. See [`Source::Host`].
                Source::Host => self.check_consumption(index, allowed[index], used)?,
            }
            consumed.push((RunnableId(index as u32), used.ticks));
            // A runnable told to stop at a device's new event, which did: the
            // round ends where it stands, exactly as the deterministic round
            // ends at the first such stop. The others ran on to the planned
            // target, and stand ahead of it — the position a runnable has of
            // its own ([`Scheduler::advance_runnable`]) — so they sit out the
            // rounds that bring the crystal's counter up to them.
            if let (Some(stop), Some(anchor)) = (stops[index], anchors[index])
                && used.ticks < allowed[index]
                && anchor.saturating_add(used.ticks) >= stop
            {
                let domain = self.runnables[index].domain;
                let osc = self.forest.root_of(domain)?;
                let here = self
                    .forest
                    .global_time_of_units(osc, self.forest.position(domain)?)?;
                if here < target {
                    target = here;
                    why = Ended::LAZY;
                    self.mid_round_stops += 1;
                }
            }
        }
        if self.exit_was_requested() {
            why = Ended::EXIT;
        }

        match opened {
            Some(opened) => self.close_round_slaved(from, opened, consumed, why),
            None => self.close_round(from, target, consumed, why),
        }
    }

    /// Check a runnable's report and advance its domain by what it consumed.
    ///
    /// Split out because the parallel round has to do it after the barrier
    /// rather than immediately after the call, and doing it twice by hand is
    /// how the two rounds would drift apart.
    fn record_consumption(
        &mut self,
        index: usize,
        allowed: u64,
        used: Consumed,
    ) -> SchedResult<()> {
        self.check_consumption(index, allowed, used)?;
        if used.ticks > 0 {
            self.advance_runnable(self.runnables[index].domain, used.ticks)?;
        }
        Ok(())
    }

    /// The half of [`Scheduler::record_consumption`] that is a *check* rather
    /// than a clock advance.
    ///
    /// [`Source::Host`] keeps this and drops the other half: a runnable that
    /// claims more than it was given is a bug whichever clock is in charge,
    /// but under acceleration the count it returns is not the thing that moves
    /// time.
    fn check_consumption(&self, index: usize, allowed: u64, used: Consumed) -> SchedResult<()> {
        if used.ticks > allowed {
            return Err(SchedError::BudgetExceeded {
                runnable: RunnableId(index as u32),
                budget: allowed,
                consumed: used.ticks,
            });
        }
        Ok(())
    }

    /// The injected host clock's reading.
    ///
    /// # Errors
    ///
    /// [`SchedError::NoHostClock`] if none was injected. Under
    /// [`ThreadingMode::Accel`] that is fatal rather than a degraded mode:
    /// there is no other source of elapsed time, and a machine that guessed
    /// would be the very thing this mode exists to stop.
    fn host_nanos(&self) -> SchedResult<u64> {
        Ok(self
            .host_clock
            .as_ref()
            .ok_or(SchedError::NoHostClock)?
            .monotonic_nanos())
    }

    /// Where virtual time stands, given a reading of the host clock.
    ///
    /// Computed from a single anchor rather than accumulated per round, so
    /// nothing drifts: the answer is always
    /// `anchor_virtual + (host − anchor_host)`, scaled by the rate policy.
    /// [`RateControl::FixedRatio`] is honoured — a machine asked to run at
    /// half speed does, because its clocks are told half as much time passed —
    /// and every other policy is one-to-one, which is what makes a guest's own
    /// calibration of the host's time-stamp counter against a board timer come
    /// out right.
    fn slaved_now(&mut self, host_nanos: u64) -> GlobalTime {
        let (origin_host, origin_at) = match self.accel_anchor {
            Some(anchor) => anchor,
            None => {
                let anchor = (host_nanos, self.now);
                self.accel_anchor = Some(anchor);
                anchor
            }
        };
        let host_ns = host_nanos.saturating_sub(origin_host);
        let virtual_ns = match self.rate.control() {
            RateControl::FixedRatio { num, den } if den != 0 => {
                u64::try_from((host_ns as u128) * (num as u128) / (den as u128)).unwrap_or(u64::MAX)
            }
            _ => host_ns,
        };
        origin_at.saturating_add(GlobalTime::from_nanos(virtual_ns))
    }

    /// The tail of an accelerated round: virtual time is whatever the host
    /// clock says, and every tree is dragged there.
    ///
    /// Three things differ from [`Scheduler::close_round`], and each is the
    /// mode's definition rather than an approximation:
    ///
    /// * **The target comes from the wall**, read after the guests ran rather
    ///   than computed before them. Nothing else can measure what a vCPU did.
    /// * **Every active tree is advanced absolutely**, not only the undriven
    ///   ones. A tree whose runnable is a hypervisor client has no honest tick
    ///   count to advance by, so its position comes from the same place as
    ///   everyone else's. This is a cross-tree conversion, and it is the one
    ///   §4.2 sanctions: there is no intra-tree alternative when the driving
    ///   engine cannot count.
    /// * **The round is never empty.** A host clock whose resolution swallowed
    ///   the round would leave `now` where it was, and a run loop reads that as
    ///   *virtual time did not advance* and stops. One nanosecond is below
    ///   anything a guest can observe and is bounded by the anchor, which the
    ///   next round measures from unchanged.
    fn close_round_slaved(
        &mut self,
        from: GlobalTime,
        opened: u64,
        consumed: Vec<(RunnableId, u64)>,
        ended: Ended,
    ) -> SchedResult<QuantumReport> {
        let closed = self.host_nanos()?;
        let target = self
            .slaved_now(closed.max(opened))
            .max(from.saturating_add(GlobalTime::from_nanos(1)));
        let oscillators: Vec<OscillatorId> = self.forest.oscillators().collect();
        for osc in oscillators {
            if !self.forest.is_active(osc)? {
                continue;
            }
            // A no-op for a tree already past `target`, which is how a
            // runnable that *can* count keeps whatever it counted.
            self.forest.advance_to_global(osc, target)?;
        }
        self.now = target;
        self.reached = target;
        self.frontier = target;
        // The same boundary [`Scheduler::close_round`] applies requests at.
        self.apply_clock_requests()?;
        self.publish_lazy_positions();
        let mut fired = Vec::new();
        while let Some(e) = self.queue.pop_due(self.now) {
            fired.push(e);
        }
        Ok(QuantumReport {
            from,
            to: self.now,
            consumed,
            fired,
            ended,
        })
    }

    /// Arm each runnable's cursor over the lazily-advanced devices it can
    /// honestly speak for, for a round in which every runnable executes at
    /// once.
    ///
    /// The difference from [`Scheduler::arm_live_cursors`] is forced, and it is
    /// one thing rather than two: **a slot holds one live view, and this round
    /// has several runnables in flight at the same instant.** The deterministic
    /// round never has to choose, because exactly one runnable is inside its
    /// `run` call at a time. Here the choice has to be made before anything
    /// starts, and it can only be made where it is unambiguous:
    ///
    /// * A tree driven by more than one runnable has no single live position at
    ///   all, so no runnable on it arms anything — not even a device on its own
    ///   tree. Arming from whichever of two CPUs was registered first would
    ///   make a device's dot depend on registration order.
    /// * A device on its own runnable's tree gets [`Ratio::Exact`], as always.
    /// * A device with **no** runnable on its tree — an RTC crystal, a timer
    ///   can — can be converted from any tree at all through
    ///   [`Ratio::Nominal`]. When exactly one runnable in the machine is
    ///   entitled to speak, that one arms it, as above; that covers the
    ///   uniprocessor board. When several are, one slot cannot hold all of
    ///   them, and each gets a view of its own beside the others
    ///   ([`Scheduler::arm_parallel_lives`]), which a catch-up chooses
    ///   between by the host thread that asks.
    ///
    /// Whatever is left unarmed is caught up to the position the scheduler last
    /// published — what every device had before [`TickCursor`] existed, and
    /// bounded by the round rather than wrong.
    fn arm_parallel_cursors(&mut self) {
        self.build_tree_slots();
        self.build_ratios();
        let Some(trees) = self.tree_slots.clone() else {
            return;
        };
        if self.lazy_snapshot.is_none() {
            self.lazy_snapshot = Some(self.lazy.iter().cloned().collect());
        }
        for slot in &self.lazy {
            slot.enter_dispatched();
        }
        // A tree driven by more than one runnable has no single live position.
        let mut runnables_on: Vec<(OscillatorId, usize)> = Vec::new();
        for slot in &self.runnables {
            if let Ok(osc) = self.forest.root_of(slot.domain) {
                match runnables_on.iter_mut().find(|(o, _)| *o == osc) {
                    Some((_, n)) => *n += 1,
                    None => runnables_on.push((osc, 1)),
                }
            }
        }
        // Who, if anyone, may speak for a tree no runnable drives. `Some(i)`
        // only when `i` is the one and only candidate in the whole machine.
        let mut sole: Option<usize> = None;
        let mut candidates = 0usize;
        for (index, slot) in self.runnables.iter().enumerate() {
            if self
                .forest
                .root_of(slot.domain)
                .is_ok_and(|osc| runnables_on.iter().any(|(o, n)| *o == osc && *n == 1))
            {
                candidates += 1;
                sole = Some(index);
            }
        }
        if candidates != 1 {
            sole = None;
        }
        for (index, slots) in trees.iter().enumerate() {
            let domain = self.runnables[index].domain;
            let cursor = self.runnables[index].cursor.clone();
            let (Ok(osc), Ok(base_cursor), Ok(here)) = (
                self.forest.root_of(domain),
                self.forest.ticks(domain),
                self.forest.position(domain),
            ) else {
                cursor.watch(None);
                continue;
            };
            if !runnables_on.iter().any(|(o, n)| *o == osc && *n == 1) {
                cursor.watch(None);
                continue;
            }
            // Its own tree always; every slot on a tree no runnable drives too
            // when nobody else could have armed it. Walking the whole slot
            // list either way and skipping what is not this runnable's keeps
            // one loop and one indexing rule rather than two.
            //
            // Never a slot on a tree another runnable drives, alone or not:
            // that runnable executes the round from its own position at the
            // same time, and a view along this one's cursor would carry the
            // device past it — or, with the round's jobs run inline, answer
            // that runnable's accesses from a cursor that is not moving. The
            // deterministic round never arms such a slot for anybody but the
            // runnable executing, one at a time.
            let all = sole == Some(index);
            for (j, slot) in self.lazy.iter().enumerate() {
                if !slots.iter().any(|s| Arc::ptr_eq(s, slot))
                    && (!all
                        || self
                            .forest
                            .root_of(slot.domain)
                            .is_ok_and(|slot_osc| runnables_on.iter().any(|(o, _)| *o == slot_osc)))
                {
                    continue;
                }
                // The same placement the deterministic round makes
                // ([`Scheduler::arm_live_cursors`]): on the runnable's own
                // crystal, at its exact position, phase included.
                let Some(ratio) = self.ratios_of(index).get(j).copied().flatten() else {
                    continue;
                };
                let same = self.forest.root_of(slot.domain) == Ok(osc);
                let Ok(base_tick) = self.forest.ticks(slot.domain) else {
                    continue;
                };
                let (from, base_tick) = if ratio.den != 1 && same {
                    self.live_edge(slot.domain, here, base_cursor, base_tick, ratio)
                } else {
                    (base_cursor, base_tick)
                };
                slot.arm(Live {
                    cursor: cursor.clone(),
                    base_cursor: from,
                    base_tick,
                    ratio,
                });
            }
            if sole == Some(index) {
                cursor.watch(self.lazy_snapshot.clone());
            } else {
                cursor.watch(Some(Arc::clone(slots)));
            }
        }
        if candidates > 1 {
            self.arm_parallel_lives(&runnables_on);
        }
    }

    /// Give every device on a crystal no runnable drives one live view per
    /// runnable entitled to speak for it — every runnable that has its own
    /// crystal to itself, the same set the deterministic round arms such a
    /// device for turn by turn ([`Scheduler::arm_live_cursors`]) — when
    /// there are several and so no sole speaker.
    ///
    /// # Why this is not the race it used to be
    ///
    /// A slot holds one live view, and with several runnables executing at
    /// once whichever was armed last would have caught the device up to
    /// *its* position on every access, the others' included. So such a
    /// device stayed at the round's start, and an access to it was answered
    /// from there: a counter read up to a round stale, and an event a write
    /// gave it placed from there too, so early that no stop could be
    /// offered at it (`Scheduler::stop_view`) and the event waited for the
    /// round's close — up to a quantum late (`tests/arm_midround_timer.rs`,
    /// `raspi0`).
    ///
    /// The views here are kept side by side and the catch-up chooses: an
    /// access is made by an instruction, the instruction runs on its
    /// runnable's host thread, and the round records which runnable that
    /// is ([`TickCursor::on_thread`], [`LazyState::live_here`]). So every
    /// access catches the device up to where *its own* runnable stands,
    /// converted exactly as the deterministic round converts it.
    ///
    /// # What it does not change
    ///
    /// * **A shared crystal** gets nothing, as before: its devices are on a
    ///   tree, not undriven, and no runnable on one is a speaker. A device
    ///   there is never carried past either of the runnables executing it.
    /// * **Two runnables reaching one device** in one round see it as the
    ///   deterministic round's turns do: the one that reaches it second may
    ///   find it ahead of itself, never further than the round's end, and
    ///   the device never runs backwards. The deterministic round decides
    ///   who is first by turn order; this one, by which access lands first.
    ///   A dispatched round reproduces nothing anyway ([`ThreadingMode`]),
    ///   and a single access is no less exact for it.
    /// * **A host thread** inside no `run` call — an input delivered while
    ///   the round runs — finds no view of its own and catches up to the
    ///   published position, as every access did.
    /// * The device's link is told nothing it could keep ([`LazyLink`]): its
    ///   target depends on who asks, so every access asks the slot.
    fn arm_parallel_lives(&mut self, runnables_on: &[(OscillatorId, usize)]) {
        let speakers: Vec<usize> = self
            .runnables
            .iter()
            .enumerate()
            .filter(|(_, slot)| {
                self.forest
                    .root_of(slot.domain)
                    .is_ok_and(|osc| runnables_on.iter().any(|(o, n)| *o == osc && *n == 1))
            })
            .map(|(index, _)| index)
            .collect();
        for (j, slot) in self.lazy.iter().enumerate() {
            let Ok(slot_osc) = self.forest.root_of(slot.domain) else {
                continue;
            };
            if runnables_on.iter().any(|(o, _)| *o == slot_osc) {
                continue;
            }
            let Ok(base_tick) = self.forest.ticks(slot.domain) else {
                continue;
            };
            let lives = speakers.iter().filter_map(|&index| {
                let ratio = self.ratios_of(index).get(j).copied().flatten()?;
                let base_cursor = self.forest.ticks(self.runnables[index].domain).ok()?;
                Some(Live {
                    cursor: self.runnables[index].cursor.clone(),
                    base_cursor,
                    base_tick,
                    ratio,
                })
            });
            slot.arm_lives(lives);
        }
    }

    /// Where a live view of `slot`, slower than the runnable on the
    /// runnable's own crystal, counts from: `(runnable tick, slot tick)` at
    /// the last of the slot's edges at or before the runnable's position —
    /// `base_cursor` in its ticks, `here` in the crystal's units — where the
    /// slot's count is `base_tick` ([`Live::edge`]).
    ///
    /// Out of line: every slot is armed at every turn, and a Game Boy ends a
    /// turn every few cycles with every one of its slots at least as fast as
    /// its core. Kept beside the plain placement rather than inside it, that
    /// placement compiles exactly as it did before phases were kept.
    #[inline(never)]
    fn live_edge(
        &self,
        slot: DomainId,
        here: u64,
        base_cursor: u64,
        base_tick: u64,
        ratio: Ratio,
    ) -> (u64, u64) {
        match self.forest.tick_line(slot, here) {
            Ok((whole, rem_units, per)) if whole == base_tick && rem_units != 0 => {
                Live::edge(base_cursor, whole, rem_units, per, ratio)
                    .unwrap_or((base_cursor, base_tick))
            }
            _ => (base_cursor, base_tick),
        }
    }

    /// Drop every live view and every watch a parallel round installed.
    fn disarm_parallel_cursors(&self) {
        for slot in &self.runnables {
            slot.cursor.watch(None);
            slot.cursor.set_view(None);
        }
        for slot in &self.lazy {
            slot.disarm();
        }
    }

    /// Per runnable, the lazy slots that share its oscillator tree.
    ///
    /// Derived state keyed on the registration set, which changes at realize
    /// and nowhere else.
    fn build_tree_slots(&mut self) {
        if self.tree_slots.is_some() {
            return;
        }
        let mut trees = Vec::with_capacity(self.runnables.len());
        for slot in &self.runnables {
            let osc = self.forest.root_of(slot.domain);
            let mine: Arc<[Arc<LazySlot>]> = self
                .lazy
                .iter()
                .filter(|lazy| osc.is_ok() && self.forest.root_of(lazy.domain) == osc)
                .cloned()
                .collect();
            trees.push(mine);
        }
        self.tree_slots = Some(trees);
    }

    /// Rebuild the `(runnable, slot)` ratio table if the clocks have moved
    /// under it.
    ///
    /// One pass over a table that is runnables × lazy devices — single digits
    /// by single digits on every board in the tree — and it runs when the
    /// topology changes rather than when time passes.
    fn build_ratios(&mut self) {
        if self.ratios_epoch == Some(self.clock_epoch) {
            return;
        }
        let lazy = self.lazy.len();
        self.ratios.clear();
        self.ratios.reserve(self.runnables.len() * lazy);
        for index in 0..self.runnables.len() {
            let domain = self.runnables[index].domain;
            let looked_up = (
                self.forest.root_of(domain),
                self.forest.domain(domain).map(|d| d.units_per_tick()),
            );
            let (Ok(osc), Ok(mul)) = looked_up else {
                self.ratios.extend(::core::iter::repeat_n(None, lazy));
                continue;
            };
            let run_freq = self.forest.domain_frequency(domain).ok();
            for j in 0..lazy {
                let to = self.lazy[j].domain;
                self.ratios.push(self.ratio_for(to, osc, mul, run_freq));
            }
        }
        self.ratios_epoch = Some(self.clock_epoch);
    }

    /// This runnable's row of the ratio table.
    ///
    /// Empty when the runnable's own domain is not one the forest can answer
    /// for, which leaves every slot unarmed — the position the scheduler last
    /// published, which is what a device had before any of this existed.
    fn ratios_of(&self, index: usize) -> &[Option<Ratio>] {
        let lazy = self.lazy.len();
        self.ratios
            .get(index * lazy..(index + 1) * lazy)
            .unwrap_or(&[])
    }

    /// How a lazily-advanced device on `slot` converts against the runnable
    /// that is about to execute, given what the caller has already looked up
    /// about that runnable: its oscillator `osc`, its `mul` tree units per
    /// tick, and its rational frequency.
    ///
    /// `ROADMAP.md` §4.2's *topology decides which situation applies* rule,
    /// written once so the deterministic round and the parallel one cannot
    /// answer it differently. `None` means the forest cannot express the
    /// conversion at all — a gated or unknown domain, a zero divisor, a
    /// reduced ratio too wide for two `u64`s — and the slot is then left on the
    /// position the scheduler last published rather than on a rounded guess.
    fn ratio_for(
        &self,
        slot: DomainId,
        osc: OscillatorId,
        mul: u64,
        run_freq: Option<Rational>,
    ) -> Option<Ratio> {
        // Within one tree: the two domains' units-per-tick. Small integers off
        // the divisors, and exact regardless of what the crystal's frequency is
        // believed to be — which is the property §4.2 says games depend on and
        // absolute frequency is not.
        let (num, den) = if self.forest.root_of(slot) == Ok(osc) {
            let div = self.forest.domain(slot).map(|d| d.units_per_tick()).ok()?;
            if div == 0 || mul == 0 {
                return None;
            }
            (u128::from(mul), u128::from(div))
        } else {
            // Across two: the declared rational frequencies. `fs/fr` is slot
            // ticks per runnable tick.
            let fr = run_freq?;
            let fs = self.forest.domain_frequency(slot).ok()?;
            // Both products are two `u64`s wide and cannot overflow a `u128`.
            (
                u128::from(fs.num()) * u128::from(fr.den()),
                u128::from(fs.den()) * u128::from(fr.num()),
            )
        };
        if num == 0 || den == 0 {
            return None;
        }
        let (num, den) = reduce(num, den);
        Some(Ratio {
            num: u64::try_from(num).ok()?,
            den: u64::try_from(den).ok()?,
        })
    }

    /// Point every lazily-advanced device at the cursor of the runnable that is
    /// about to execute, each through the ratio its own topology dictates.
    ///
    /// A device on `domain`'s tree gets [`Ratio::Exact`] — the intra-tree
    /// relationship, exact by construction and the one games depend on. A
    /// device on another crystal gets [`Ratio::Nominal`], built from the two
    /// domains' declared rational frequencies.
    ///
    /// Note what the second arm is *not*. It does not route the intra-tree
    /// relationship through absolute time — that path is untouched, and it is
    /// the thing `ROADMAP.md` §4.2 forbids. It is §4.2's own prescription for
    /// the cross-tree case, one line up in the same table: reciprocal multiply
    /// plus a residual, bounded below one unit and non-accumulating. An earlier
    /// revision skipped the cross-tree slot entirely and left it on the
    /// quantum-boundary position, which is not a smaller error than a
    /// sub-tick ratio but a much larger one.
    ///
    /// # Not on a shared crystal
    ///
    /// A runnable on a crystal another runnable also drives arms nothing, and
    /// no runnable arms a device that sits on such a crystal. Both execute the
    /// whole round from their own positions, one after the other, so a live
    /// view is exactly what would let the second of them read a device the
    /// first has already carried past it — a timer from its future, an
    /// interrupt raised before it reached the instant it belongs to. Left
    /// unarmed, those devices are caught up to the position the scheduler
    /// last published, which is the round's start and so at or behind every
    /// runnable on the crystal; their own events still bound the round
    /// ([`Scheduler::natural_target`]) and are delivered at its end. That is
    /// the rule [`Scheduler::arm_parallel_cursors`] has always applied to a
    /// tree driven by more than one runnable, so the two modes agree on it.
    ///
    /// An event such a device takes on *during* the round is the case that
    /// rule cannot reach by itself — nothing bounded the round by it, and
    /// nothing catches the device up before the round's end — and it is what
    /// [`Scheduler::stop_view`] is for: the runnable whose access created
    /// the event ends the round on it ([`TickCursor::settle`]). A runnable
    /// that already had its turn this round ran to the end the round was
    /// planned with and keeps that lead, so it sees the event late; that is
    /// what taking turns costs, and it is bounded by one round.
    ///
    /// What that rule costs is *resolution*, and for a register that is a pure
    /// function of time it need not cost even that: a **read** at the reader's
    /// own position advances nothing and can show it nothing from the other
    /// runnable's future. [`Scheduler::read_view`] is that path, and every
    /// runnable gets one whatever crystal it is on — see [`TickCursor::tick_in`]
    /// and [`LazyHandle::reader_tick`]. Catch-up is what this method arms, and
    /// catch-up is what stays off a shared crystal.
    ///
    /// A **write** that arms a comparator reads the same line, for the same
    /// reason and with the same restraint: [`LazyHandle::writer_tick`] says
    /// where the writer stands and the device folds that into the interval it
    /// is starting, keeping its own tick. The event that comes out is at an
    /// absolute instant ahead of every runnable, so nothing is carried past
    /// anybody and nothing fires early.
    ///
    /// Returns whether any slot was armed, which is what
    /// [`Scheduler::disarm_live_cursors`] has to undo.
    fn arm_live_cursors(
        &mut self,
        index: usize,
        cursor: &TickCursor,
        shared: &[OscillatorId],
    ) -> bool {
        if self.lazy_snapshot.is_none() {
            self.lazy_snapshot = Some(self.lazy.iter().cloned().collect());
        }
        cursor.watch_every(self.lazy_snapshot.clone());
        self.build_ratios();
        // A new turn, with nothing armed for it yet.
        self.turn.known = true;
        self.turn.unseen = false;
        self.turn.armed.clear();
        self.turn.armed.resize(self.lazy.len(), false);
        let domain = self.runnables[index].domain;
        let Ok(osc) = self.forest.root_of(domain) else {
            return false;
        };
        if shared.contains(&osc) {
            cursor.watch(None);
            return false;
        }
        // The forest's position for the runnable's own domain, **not** what the
        // cursor currently reads. A core that overran its last budget has
        // already executed cycles the forest has not been told about and
        // carries them as debt; its cursor is ahead by exactly that much. Using
        // the cursor here would cancel the debt out and leave every lazy device
        // three dots per owed cycle behind — and, because the debt varies from
        // quantum to quantum, behind by a different amount each time.
        let (Ok(base_cursor), Ok(here)) = (self.forest.ticks(domain), self.forest.position(domain))
        else {
            return false;
        };
        let mut armed = false;
        // Each slot is armed, told that the stop view this turn is about to
        // be given has seen nothing ([`Scheduler::stop_view`], which is
        // built whenever the runnable asked for one), and asked where its
        // next event falls in the runnable's own ticks — which is what the
        // cursor needs in order to catch the devices up from inside a cycle
        // ([`TickCursor::watch`]) — in one visit.
        let unsee = cursor.wants_stops();
        let now = cursor.get();
        let mut next = u64::MAX;
        let mut marks = ::core::mem::take(&mut self.turn.armed);
        let mut spares = ::core::mem::take(&mut self.runnables[index].spare_cursors);
        for (j, (slot, ratio)) in self.lazy.iter().zip(self.ratios_of(index)).enumerate() {
            // A slot that is not armed is still asked, as `watch` asks it.
            let unarmed = |next: &mut u64| {
                if let Some(at) = slot.cursor_deadline(now) {
                    *next = (*next).min(at.max(now));
                }
            };
            let Ok(slot_osc) = self.forest.root_of(slot.domain) else {
                unarmed(&mut next);
                continue;
            };
            if shared.contains(&slot_osc) {
                unarmed(&mut next);
                continue;
            }
            // On the runnable's own crystal a device is placed against the
            // runnable's own position, which a runnable that has had the
            // crystal to itself since it last shared it may hold ahead of the
            // tree's counter. Anywhere else, where the device's tree stands.
            let base_tick = if slot_osc == osc {
                self.forest.ticks_at_units(slot.domain, here)
            } else {
                self.forest.ticks(slot.domain)
            };
            let (Some(ratio), Ok(base_tick)) = (*ratio, base_tick) else {
                unarmed(&mut next);
                continue;
            };
            // A slot slower than the runnable on its crystal may stand between
            // two of its edges, and the view then counts from the last one.
            let (from, base_tick) = if ratio.den != 1 && slot_osc == osc {
                self.live_edge(slot.domain, here, base_cursor, base_tick, ratio)
            } else {
                (base_cursor, base_tick)
            };
            let live = Live {
                cursor: spares.pop().unwrap_or_else(|| cursor.clone()),
                base_cursor: from,
                base_tick,
                ratio,
            };
            if let Some(at) = slot.arm_watched(live, now, unsee) {
                next = next.min(at.max(now));
            }
            if let Some(mark) = marks.get_mut(j) {
                *mark = true;
            }
            armed = true;
        }
        self.turn.armed = marks;
        self.runnables[index].spare_cursors = spares;
        self.turn.unseen = unsee;
        cursor.watch_until(self.lazy_snapshot.clone(), next);
        armed
    }

    /// The read view runnable `index` carries through a `run` call that ends
    /// at `target` — what [`TickCursor::tick_in`] answers from.
    ///
    /// `None`, with nothing allocated, when no lazily-advanced device asked to
    /// be read this way ([`LazyHandle::read_at_readers`]), which is every board
    /// without a free-running counter on a lazily-advanced device.
    ///
    /// # Why every runnable gets one, shared crystal or not
    ///
    /// [`Scheduler::arm_live_cursors`] gives a runnable on a shared crystal no
    /// live view, and that rule stands: a live view *catches devices up*, and
    /// the runnable that executes a round first would drag a device past the
    /// one that executes it second. A read view catches nothing up. It answers
    /// one question — where does *this* runnable stand in that domain — whose
    /// answer depends on nobody else's position, so it cannot show a runnable
    /// anything from another's future, and it is built for every runnable from
    /// the forest as it stood when the round began. That also makes it the
    /// same in both threading modes: the parallel round builds all of them
    /// before anything runs, and the deterministic round builds each one
    /// before its runnable runs, from positions the runnables before it did
    /// not move — a runnable moves only its own domain and its crystal's
    /// counter, and a crystal's counter stands at its slowest runnable.
    ///
    /// # One line per device, and topology decides its shape
    ///
    /// `ROADMAP.md` §4.2's rule, as [`Scheduler::ratio_for`] applies it:
    ///
    /// * **The runnable's own crystal**: the forest's exact tick count at the
    ///   runnable's own position ([`ClockForest::tick_line`]), lead included —
    ///   a runnable on a shared crystal may stand ahead of the crystal's
    ///   counter, and a counter on that crystal read by it is where *it* is.
    /// * **A crystal no runnable drives** — an RTC can, a timer's own
    ///   oscillator: the nominal ratio of the two declared frequencies from
    ///   where that tree stands, capped where it will stand at `target`, so
    ///   nothing a reader sees in this round is ahead of where the next round
    ///   starts it.
    /// * **A crystal another runnable drives**: no line. Where that tree ends
    ///   the round depends on a runnable that may not have run yet, so there
    ///   is no cap that is both honest and a bound, and the device is read
    ///   where it was last published — what every read was before this
    ///   existed.
    fn read_view(&mut self, index: usize, target: GlobalTime) -> Option<Arc<ReadView>> {
        // A new turn: what the last one worked out is not this one's, even
        // where runnable, target and position are the same — a round of no
        // length can apply a clock request at its close.
        self.lines_for = None;
        if !self
            .lazy
            .iter()
            .any(|slot| slot.read_at_readers.load(AtomicOrdering::Relaxed))
        {
            return None;
        }
        self.build_ratios();
        let domain = self.runnables[index].domain;
        let base_cursor = self.forest.ticks(domain).ok()?;
        let mut view = match self.spare_read.take() {
            Some(spare) if Arc::strong_count(&spare) == 1 && Arc::weak_count(&spare) == 0 => spare,
            _ => Arc::new(ReadView {
                base_cursor,
                here: 0,
                mul: 0,
                lines: Vec::new(),
                srcs: Vec::new(),
            }),
        };
        let mut lines = ::core::mem::take(
            &mut Arc::get_mut(&mut view)
                .expect("a view nobody else holds")
                .lines,
        );
        lines.clear();
        let Some(turn) = self.turn_lines(index, target) else {
            self.spare_read = Some(view);
            return None;
        };
        for j in 0..self.lazy.len() {
            let line = if self.lazy[j].read_at_readers.load(AtomicOrdering::Relaxed) {
                self.turn_line(turn, j)
            } else {
                NO_LINE
            };
            lines.push(line);
        }
        let fill = Arc::get_mut(&mut view).expect("a view nobody else holds");
        fill.base_cursor = base_cursor;
        fill.here = turn.here;
        fill.mul = turn.mul;
        fill.lines = lines;
        fill.srcs.clear();
        fill.srcs.extend_from_slice(&self.srcs);
        Some(view)
    }

    /// Slot `j`'s line for runnable `index`'s turn towards `target`:
    /// [`Scheduler::read_line`], asked once per clock domain in a turn.
    /// The outer `None` is a runnable whose own position the forest cannot
    /// give, where neither view is built.
    fn turn_line(&mut self, turn: TurnLines, j: usize) -> u16 {
        let slot = self.lazy[j].domain;
        let known = self.lines.get(slot.index()).copied().unwrap_or(NO_LINE);
        if known != NO_LINE {
            return known;
        }
        let ratio = self.ratios_of(turn.index).get(j).copied().flatten();
        let src = self.read_line(slot, turn.osc, ratio, turn.target);
        let Ok(k) = u16::try_from(self.srcs.len()) else {
            return NO_LINE;
        };
        if k == NO_LINE {
            return NO_LINE;
        }
        self.srcs.push(src);
        if let Some(memo) = self.lines.get_mut(slot.index()) {
            *memo = k;
        }
        k
    }

    /// What [`Scheduler::turn_line`] needs of runnable `index`'s turn towards
    /// `target`, and the memo set for it: kept when it is already this
    /// turn's — the stop view follows the read view — and emptied when not.
    /// `None` for a runnable the forest cannot place, where neither view is
    /// built.
    fn turn_lines(&mut self, index: usize, target: GlobalTime) -> Option<TurnLines> {
        let domain = self.runnables[index].domain;
        let here = self.forest.position(domain).ok()?;
        let osc = self.forest.root_of(domain).ok()?;
        let mul = self.forest.domain(domain).ok()?.units_per_tick();
        if self.lines_for != Some((index, target, here)) {
            self.lines.clear();
            self.lines.resize(self.forest.domain_count(), NO_LINE);
            self.srcs.clear();
            self.lines_for = Some((index, target, here));
        }
        Some(TurnLines {
            index,
            target,
            osc,
            here,
            mul,
        })
    }

    /// The stop view runnable `index` carries through a `run` call that was
    /// handed `allowed` ticks towards `target` — what
    /// [`TickCursor::settle`] converts a device's new event with.
    ///
    /// The lines are [`Scheduler::read_view`]'s, built the same way from the
    /// same forest, for **every** lazily-advanced device rather than only
    /// those that asked to be read at their readers' positions: the
    /// runnable's own position expressed in the device's ticks, which read
    /// backwards says which of the runnable's ticks reaches a given tick of
    /// the device. The three cases are the same three, and so is the reason
    /// for the last: a device on a crystal *another* runnable drives has no
    /// line, because where that crystal stands depends on a runnable that may
    /// not have run yet, and such a device's event ends a round the way it
    /// always did — at the instant the round was planned with.
    ///
    /// Built in both regimes of [`Scheduler::arm_live_cursors`]. A crystal
    /// two runnables share has no live view, and it needs this the most: its
    /// devices are caught up only at a round's end, so the round's end is the
    /// only place an event can be delivered on time.
    fn stop_view(
        &mut self,
        index: usize,
        target: GlobalTime,
        allowed: u64,
    ) -> Option<Arc<StopView>> {
        // A new view has looked at nothing, whatever the last one saw
        // ([`LazyLink::settle`]) — which a slot armed for this turn was told
        // as it was armed.
        let told = self.turn.known && self.turn.unseen;
        for (j, slot) in self.lazy.iter().enumerate() {
            if !(told && self.turn.armed(j)) {
                slot.unsee();
            }
        }
        // `arm_live_cursors` has run for this runnable, so the slice exists
        // whenever the machine has a lazily-advanced device at all.
        let slots = self.lazy_snapshot.clone()?;
        self.build_ratios();
        let domain = self.runnables[index].domain;
        self.forest.root_of(domain).ok()?;
        let base_cursor = self.forest.ticks(domain).ok()?;
        self.forest.position(domain).ok()?;
        self.forest.domain(domain).ok()?;
        let cursor = self.runnables[index].cursor.clone();
        let mut view = match self.spare_stop.take() {
            Some(spare) if Arc::strong_count(&spare) == 1 && Arc::weak_count(&spare) == 0 => spare,
            _ => Arc::new(StopView {
                base_cursor,
                here: 0,
                mul: 0,
                limit: 0,
                slots: Arc::clone(&slots),
                lines: Vec::new(),
                srcs: Vec::new(),
                seen: Vec::new(),
                stop: AtomicU64::new(u64::MAX),
            }),
        };
        let mut lines = ::core::mem::take(
            &mut Arc::get_mut(&mut view)
                .expect("a view nobody else holds")
                .lines,
        );
        lines.clear();
        let Some(turn) = self.turn_lines(index, target) else {
            self.spare_stop = Some(view);
            return None;
        };
        for j in 0..self.lazy.len() {
            let slot = &self.lazy[j];
            let places = {
                // An event is worth stopping at only when the device armed
                // it from where this runnable stood. Two kinds of device
                // can: one caught up along this runnable's own cursor, and
                // one that asked for read views and so can place a write at
                // its writer (`LazyHandle::writer_tick`). Any other device
                // on a crystal this runnable shares took the write where the
                // round began, and its event is that much early: stopping
                // there would end a frame, a transfer or a count sooner
                // than the guest could have seen it end. Such a device
                // waits for the round's close, as it did before a round
                // could end early.
                //
                // *Caught up along this runnable's cursor* is "armed for
                // this turn": the scheduler arms a slot for the runnable
                // about to execute and disarms it when that one returns, so
                // a slot holds this cursor exactly when this turn armed it.
                // The record of that is asked where there is one, and the
                // slot itself — under its lock — where there is not: a
                // dispatched round, whose slots may hold this runnable's
                // view among several (`Scheduler::arm_parallel_lives`).
                if self.turn.known {
                    slot.read_at_readers.load(AtomicOrdering::Relaxed) || self.turn.armed(j)
                } else {
                    slot.places_writes_for(&cursor)
                }
            };
            let line = if places {
                self.turn_line(turn, j)
            } else {
                NO_LINE
            };
            lines.push(line);
        }
        let fill = Arc::get_mut(&mut view).expect("a view nobody else holds");
        fill.base_cursor = base_cursor;
        fill.limit = base_cursor.saturating_add(allowed);
        fill.here = turn.here;
        fill.mul = turn.mul;
        fill.lines = lines;
        fill.srcs.clear();
        fill.srcs.extend_from_slice(&self.srcs);
        fill.seen
            .resize_with(slots.len(), || AtomicU64::new(u64::MAX));
        fill.seen.truncate(slots.len());
        for seen in &mut fill.seen {
            *seen.get_mut() = u64::MAX;
        }
        *fill.stop.get_mut() = u64::MAX;
        fill.slots = slots;
        Some(view)
    }

    /// One device's line in a runnable's read view. See
    /// [`Scheduler::read_view`] for the three cases.
    ///
    /// `osc` is the runnable's crystal and `ratio` its row of the cached
    /// cross-tree table for this device. A line on the runnable's own
    /// crystal is kept as what it is drawn from, and drawn where it is used
    /// ([`LineSrc::line`]), at the runnable's position in that crystal's
    /// units and its units per tick.
    fn read_line(
        &self,
        slot: DomainId,
        osc: OscillatorId,
        ratio: Option<Ratio>,
        target: GlobalTime,
    ) -> LineSrc {
        self.line_src(slot, osc, ratio, target)
            .unwrap_or(LineSrc::None)
    }

    fn line_src(
        &self,
        slot: DomainId,
        osc: OscillatorId,
        ratio: Option<Ratio>,
        target: GlobalTime,
    ) -> Option<LineSrc> {
        let slot_osc = self.forest.root_of(slot).ok()?;
        if slot_osc == osc {
            return Some(LineSrc::Same(self.forest.tick_lines(slot).ok()?));
        }
        // The same test [`Scheduler::advance_undriven_trees`] makes, so that
        // a tree this calls undriven is one the round's close really does
        // carry to `target`.
        if !self.forest.is_active(slot_osc).unwrap_or(false)
            || self
                .runnables
                .iter()
                .any(|r| self.active_root(r.domain) == Some(slot_osc))
        {
            return None;
        }
        let ratio = ratio?;
        let base = self.forest.ticks(slot).ok()?;
        let end = self.forest.units_at_global(slot_osc, target).ok()?;
        let cap = self.forest.ticks_at_units(slot, end).ok()?.max(base);
        Some(LineSrc::Drawn(ReadLine {
            base,
            rem: 0,
            num: ratio.num,
            den: ratio.den,
            cap,
        }))
    }

    /// Drop every live view. Between runnables the published position is the
    /// only honest one.
    ///
    /// `armed` is what [`Scheduler::arm_live_cursors`] returned for this
    /// runnable. A live view exists only between that call and this one — the
    /// dispatched round arms and disarms its own, inside itself — so when it
    /// armed nothing there is nothing to drop, and a board whose runnables
    /// share one crystal does not take every slot's lock once per runnable
    /// per round to store the `None` already there.
    fn disarm_live_cursors(&mut self, index: usize, armed: bool) {
        let runnable = &mut self.runnables[index];
        runnable.cursor.watch(None);
        // The turn is over, and so is what was recorded of it.
        self.turn.known = false;
        if !armed {
            return;
        }
        // Reuse this runnable's handles on its next turn. Otherwise each
        // slot increments and decrements the same Arc on every round.
        for slot in &self.lazy {
            if let Some(cursor) = slot.disarm() {
                debug_assert!(Arc::ptr_eq(&cursor.inner, &runnable.cursor.inner));
                runnable.spare_cursors.push(cursor);
            }
        }
    }

    /// Moves an idle machine forward without running anything.
    fn advance_idle_to(&mut self, to: GlobalTime) -> SchedResult<()> {
        if to <= self.now {
            return Ok(());
        }
        self.advance_undriven_trees(to)?;
        self.now = to;
        self.reached = to;
        self.frontier = to;
        self.publish_lazy_positions();
        Ok(())
    }

    /// Advances every tree that no runnable drives, so a machine's passive
    /// crystals keep time.
    ///
    /// Recomputed each quantum rather than cached, because reparenting can move
    /// a domain between trees at runtime. When the topology generation counter
    /// exists (`ROADMAP.md` §15, invariant 3) this becomes derived state keyed
    /// on it, like every other cache.
    fn advance_undriven_trees(&mut self, to: GlobalTime) -> SchedResult<()> {
        // Every round closes here, so nothing is allocated: a board has a
        // handful of runnables, and asking each for its root is cheaper than
        // the table this used to build.
        let count = self.forest.oscillators().count();
        for n in 0..count {
            let Some(osc) = self.forest.oscillators().nth(n) else {
                break;
            };
            // A gated runnable drives nothing: a crystal whose every runnable
            // is stopped is carried with the rest, or its tree — and every
            // device on it that is still clocked — would stand still with
            // them, and run the whole gap in a burst when they start again.
            let driven = self
                .runnables
                .iter()
                .any(|slot| self.active_root(slot.domain) == Some(osc));
            if driven || !self.forest.is_active(osc)? {
                continue;
            }
            self.forest.advance_to_global(osc, to)?;
        }
        Ok(())
    }

    /// Tell every lazily advanced device whether its crystal is in `shared`
    /// ([`LazyHandle::crowded`]). A slot whose answer moved is marked as
    /// reached, so a close that would pass it by reads its event again.
    fn mark_crowded(&self, shared: &[OscillatorId]) {
        for slot in &self.lazy {
            let crowded = !shared.is_empty()
                && self
                    .forest
                    .root_of(slot.domain)
                    .is_ok_and(|osc| shared.contains(&osc));
            if slot.crowded.swap(crowded, AtomicOrdering::Relaxed) != crowded {
                for mirror in slot.crowded_mirrors.lock().iter() {
                    mirror.store(crowded, AtomicOrdering::Relaxed);
                }
                slot.dirty.store(true, AtomicOrdering::Relaxed);
            }
        }
    }

    /// The crystals two or more runnables drive this round.
    ///
    /// Gated domains are not counted — a stopped processor shares nothing —
    /// and neither is a runnable in `idle`, which this round does not run
    /// ([`Runnable::idle`]): a runnable that executes nothing reads no device,
    /// so there is nothing for the other one to carry a device past. The
    /// answer is recomputed every round, because what is gated is runtime
    /// state a guest changes through a PLL and what is idle is a register.
    /// Empty, without allocating, on a board with fewer than two runnables,
    /// which is what keeps this off the bill of a uniprocessor board's round.
    fn shared_crystals(&self, idle: u64) -> Vec<OscillatorId> {
        let mut shared: Vec<OscillatorId> = Vec::new();
        if self.runnables.len() < 2 {
            return shared;
        }
        let root = |index: usize, slot: &RunnableSlot| {
            if idle & runnable_bit(index) != 0 {
                return None;
            }
            self.active_root(slot.domain)
        };
        for (i, a) in self.runnables.iter().enumerate() {
            let Some(osc) = root(i, a) else {
                continue;
            };
            if shared.contains(&osc) {
                continue;
            }
            if self.runnables[i + 1..]
                .iter()
                .enumerate()
                .any(|(j, b)| root(i + 1 + j, b) == Some(osc))
            {
                shared.push(osc);
            }
        }
        shared
    }

    /// Which runnables say they have nothing to do ([`Runnable::idle`]), one
    /// bit each in registration order. Asked once per round, before anything
    /// executes, and only on a board with more than one runnable: a runnable
    /// alone on its board shares nothing whether it is idle or not, and is
    /// run as it always was.
    ///
    /// A runnable past the sixty-fourth is never reported idle, which costs
    /// such a board the skip and nothing else.
    fn idle_runnables(&self) -> u64 {
        if self.runnables.len() < 2 {
            return 0;
        }
        let mut idle = 0;
        for (index, slot) in self.runnables.iter().enumerate().take(64) {
            if slot.inner.as_ref().is_some_and(|r| r.idle()) {
                idle |= runnable_bit(index);
            }
        }
        idle
    }

    /// Which runnables take their turn after the others this round, one bit
    /// each in registration order: those on a crystal a device asked to
    /// trail ([`LazyHandle::trail`]). Zero after one load on a machine where
    /// no device asked. Asked every round, because which crystal a domain
    /// runs from is runtime state a clock mux changes.
    fn trailing_runnables(&self) -> u64 {
        if self.runnables.len() < 2 || !self.readers.trailing.load(AtomicOrdering::Relaxed) {
            return 0;
        }
        let mut crystals: Vec<OscillatorId> = Vec::new();
        for slot in &self.lazy {
            if slot.trails.load(AtomicOrdering::Relaxed)
                && let Ok(osc) = self.forest.root_of(slot.domain)
                && !crystals.contains(&osc)
            {
                crystals.push(osc);
            }
        }
        let mut trailing = 0;
        for (index, slot) in self.runnables.iter().enumerate().take(64) {
            if self
                .active_root(slot.domain)
                .is_some_and(|osc| crystals.contains(&osc))
            {
                trailing |= runnable_bit(index);
            }
        }
        trailing
    }

    /// Whether two domains count the same thing: the same oscillator at the
    /// same rate, so that a tick of one is a tick of the other and a position
    /// in one is a position in the other.
    ///
    /// What [`TickCursor::shared_counter`] is shared by. Fixed when a runnable
    /// is registered, as a domain's root is; a board that re-rated one of two
    /// processors after realize would leave them sharing a counter they no
    /// longer both count, and no board does that — a divider between a
    /// processor and its crystal is a property of the package.
    fn ticks_alike(&self, a: DomainId, b: DomainId) -> bool {
        let (Ok(ra), Ok(rb)) = (self.forest.root_of(a), self.forest.root_of(b)) else {
            return false;
        };
        let (Ok(fa), Ok(fb)) = (
            self.forest.domain_frequency(a),
            self.forest.domain_frequency(b),
        ) else {
            return false;
        };
        ra == rb && fa == fb
    }

    /// The crystal a runnable's domain is on, when the domain is running.
    fn active_root(&self, domain: DomainId) -> Option<OscillatorId> {
        if self.forest.is_gated(domain).unwrap_or(true) {
            return None;
        }
        self.forest.root_of(domain).ok()
    }

    /// Where `domain` stands on its crystal, in units, when its tick count
    /// reads `tick`: its own position, moved on by whole ticks. A tick
    /// behind it answers the position itself.
    fn unit_point(&self, domain: DomainId, tick: u64) -> SchedResult<(OscillatorId, u64)> {
        let osc = self.forest.root_of(domain)?;
        let here = self.forest.position(domain)?;
        let ahead = tick.saturating_sub(self.forest.ticks(domain)?);
        let per_tick = self.forest.domain(domain)?.units_per_tick();
        Ok((osc, here.saturating_add(ahead.saturating_mul(per_tick))))
    }

    /// Move a runnable's domain on by what it consumed, and its crystal on to
    /// the slowest runnable it carries.
    ///
    /// # Each runnable has a position of its own
    ///
    /// A crystal clocks every chip on it **at the same time**. Two processors
    /// on one oscillator each execute its whole rate — a 68000 on an A500
    /// retires `clk / 4` cycles a second whatever else is on the crystal, and
    /// so does each of two CPUs sharing one. So every runnable is offered the
    /// whole span from where *it* stands to the round's target
    /// ([`Scheduler::ticks_until`]), and moves on by what it consumed without
    /// moving anyone else ([`ClockForest::advance_alone`]).
    ///
    /// The tree's own counter — what every lazily-advanced device on the
    /// crystal is published at, and what a snapshot's unit position is — then
    /// stands at the **slowest** of the running runnables on it. That is the
    /// one position every runnable on the crystal has reached, so no device is
    /// ever published ahead of a processor that has yet to get there, and a
    /// runnable that is ahead keeps its lead in its own domain
    /// ([`ClockForest::lead`]) until the tree catches up. The deterministic
    /// round advances runnable by runnable and the dispatched one after its
    /// barrier; the result is the same, since each runnable's position depends
    /// on nothing but what it consumed.
    ///
    /// # What this replaced
    ///
    /// A share. A tree has one counter, and the rule was that two runnables on
    /// one crystal spend one span between them: the first was offered half the
    /// round, the second the other half, and the counter moved once. The
    /// hardware does not do that, and every board with two runnables on a
    /// crystal ran each at a fraction of its declared rate — `amiga-a500`'s
    /// 68000 at 50.2 % beside Paula's serial poll, the four `-smp` boards'
    /// processors at 50 %, `stm32f407`'s Cortex-M4 at 33.3 % beside two DMA
    /// controllers. The share's one real job, keeping a slow runnable on a
    /// fast crystal from starving, is done by the arithmetic now: a runnable
    /// is offered everything its own clock owes, so an 8042 at 1 193 Hz beside
    /// an 8086 (`tests/vnc_input.rs`) gets its tick whenever one is due.
    ///
    /// # What the tree's counter still cannot say
    ///
    /// A runnable that stops consuming holds its crystal back: a tree stands
    /// at the slowest runnable on it, exactly as a tree with one runnable has
    /// always stood wherever that runnable stopped. Every core here consumes
    /// its whole budget when it is halted, waiting for an interrupt or
    /// switched off, so what this takes is a core that returns *nothing* for
    /// ever — which on a crystal of its own stops the crystal too.
    fn advance_runnable(&mut self, domain: DomainId, ticks: u64) -> SchedResult<()> {
        self.forest.advance_alone(domain, ticks)?;
        let osc = self.forest.root_of(domain)?;
        let mut slowest: Option<u64> = None;
        for slot in &self.runnables {
            if self.active_root(slot.domain) != Some(osc) {
                continue;
            }
            let at = self.forest.position(slot.domain)?;
            slowest = Some(slowest.map_or(at, |s| s.min(at)));
        }
        if let Some(units) = slowest {
            self.forest.advance_tree_to(osc, units)?;
        }
        Ok(())
    }

    /// A budget, lowered by [`SchedulerConfig::max_ticks_per_quantum`] if a
    /// caller asked for an explicit ceiling.
    fn cap(&self, span: u64) -> u64 {
        match self.config.max_ticks_per_quantum {
            Some(cap) => span.min(cap),
            None => span,
        }
    }

    /// How many ticks of `domain` fit between where it stands and `target`.
    ///
    /// *Where it stands* is the domain's own position, which is its tree's
    /// unless the domain has run ahead of it on a crystal it shares
    /// ([`Scheduler::advance_runnable`]). Recomputed from the absolute target
    /// every quantum rather than carried forward, so the rounding in the
    /// cross-tree step is bounded by one tick and cannot accumulate, and ticks
    /// a round could not spend are handed out by the round that owns them.
    fn ticks_until(&self, domain: DomainId, target: GlobalTime) -> SchedResult<u64> {
        if self.forest.is_gated(domain)? {
            return Ok(0);
        }
        let osc = self.forest.root_of(domain)?;
        let here = self.forest.position(domain)?;
        let there = self.forest.units_at_global(osc, target)?;
        if there <= here {
            return Ok(0);
        }
        let per_tick = self.forest.domain(domain)?.units_per_tick();
        Ok((there - here) / per_tick)
    }

    // -- rate control -------------------------------------------------------

    /// Asks the rate controller whether to keep running.
    ///
    /// The only method that touches the injected host clock, and it never
    /// changes guest state: pacing decides *when* the host loop continues, not
    /// what the machine computes.
    ///
    /// # Errors
    ///
    /// [`SchedError::NoHostClock`] if the policy needs wall time and no clock
    /// was injected.
    pub fn pace(&mut self) -> SchedResult<Pace> {
        if matches!(self.rate.control(), RateControl::Unbounded) {
            return Ok(Pace::Run);
        }
        let clock = self.host_clock.as_ref().ok_or(SchedError::NoHostClock)?;
        let host_nanos = clock.monotonic_nanos();
        Ok(self.rate.pace(host_nanos, self.now))
    }

    /// The rate controller, for policy changes at runtime.
    #[inline]
    pub fn rate_controller_mut(&mut self) -> &mut RateController {
        &mut self.rate
    }

    // -- snapshots ----------------------------------------------------------

    /// Everything a snapshot has to carry about this scheduler (§4.5).
    ///
    /// See [`SchedulerSnapshot`] for what is in it and what is deliberately
    /// not.
    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            now: self.now,
            reached: self.reached,
            frontier: self.frontier,
            next_seq: self.queue.next_seq(),
            cursor: self.cursor,
            events: self.queue.events(),
        }
    }

    /// Restores what [`Scheduler::snapshot`] returned.
    ///
    /// The queue is replaced wholesale, virtual time is set to the saved
    /// instant, and the tie-break counter resumes where it left off — so the
    /// restored machine fires exactly the events the saved one would have, at
    /// exactly the same instants, in exactly the same order.
    ///
    /// Rate control re-anchors if a host clock is present: virtual time has
    /// just jumped, and an anchor from before the jump would have the machine
    /// either sprint or stall for however far it moved. Pacing is not guest
    /// state, so this is a re-anchoring rather than a restore.
    ///
    /// # Errors
    ///
    /// [`SchedError::InvalidSnapshot`] if the round-robin cursor does not name
    /// a registered runnable, or if the event set is not internally consistent
    /// — see [`EventQueue::restore`].
    pub fn restore(&mut self, snapshot: &SchedulerSnapshot) -> SchedResult<()> {
        self.validate_snapshot(snapshot)?;
        self.install_snapshot(snapshot);
        Ok(())
    }

    /// Check before a machine restore hands any chunk to a device.
    pub(crate) fn validate_snapshot(&self, snapshot: &SchedulerSnapshot) -> SchedResult<()> {
        let count = self.runnables.len();
        if (count == 0 && snapshot.cursor != 0) || (count > 0 && snapshot.cursor >= count) {
            return Err(SchedError::InvalidSnapshot(
                "the round-robin cursor does not name a registered runnable",
            ));
        }
        if snapshot.reached > snapshot.now {
            return Err(SchedError::InvalidSnapshot(
                "the machine cannot have been run past the instant virtual time is at",
            ));
        }
        if snapshot.frontier > snapshot.reached {
            return Err(SchedError::InvalidSnapshot(
                "the last executed round cannot have ended past the instant the machine was run to",
            ));
        }
        EventQueue::validate_events(snapshot.next_seq, &snapshot.events)
    }

    /// Install a snapshot already checked against these runnables. The
    /// machine has restored the device state and clock positions by now.
    pub(crate) fn install_snapshot(&mut self, snapshot: &SchedulerSnapshot) {
        self.queue
            .install_events(snapshot.now, snapshot.next_seq, &snapshot.events);
        self.now = snapshot.now;
        self.reached = snapshot.reached;
        self.frontier = snapshot.frontier;
        self.cursor = snapshot.cursor;
        // Held clock requests are put back separately, when the snapshot
        // has any ([`Scheduler::restore_clock_hold`]).
        self.clock_point = None;
        self.publish_lazy_positions();
        // Every device has just been loaded from the snapshot.
        self.lazy_events_moved();
        // A restored machine is at whatever instant its snapshot says. Keeping
        // the old anchor would make the first accelerated round jump by the
        // difference between the two, in whichever direction.
        self.accel_anchor = None;
        if let Some(clock) = self.host_clock.as_ref() {
            let host_nanos = clock.monotonic_nanos();
            self.rate.reset(host_nanos, self.now);
        }
    }
}

#[cfg(test)]
mod tests;
