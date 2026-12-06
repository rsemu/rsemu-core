//! Skipping a processor's idle loop without changing what it computes.
//!
//! # The problem
//!
//! Firmware spends most of its life waiting: a poll on a status register a
//! link sets when its next byte lands, a loop on a flag an interrupt handler
//! raises, a `while` around a counter another bus master moves. Interpreting
//! every iteration of such a loop is exact and pointless — a long real-time
//! wait (a two-minute timeout, a 100 ms ticker) costs host seconds that buy
//! nothing.
//!
//! # What makes a skip exact
//!
//! One iteration of a loop, from a **head** PC back to the same PC, is a
//! **fixed point** when, over that iteration:
//!
//! * the processor's whole architectural register state (everything an
//!   instruction can read, the cycle counter apart — and the exception
//!   state a system call moves) is the same at the end as at the start;
//! * every load read a location whose value cannot change *with the passage
//!   of time alone* — RAM and ROM, and device registers that say so
//!   ([`MemOps::steady_read`](crate::core::space::MemOps::steady_read)):
//!   reading them has no side effect, and their value moves only through a
//!   write on the bus, a scheduler event, or a lazily-advanced device's own
//!   event;
//! * every store went to RAM, or to a device register whose write only
//!   stores ([`MemOps::plain_write`](crate::core::space::MemOps::plain_write))
//!   — and every location written holds, back at the head, what it held
//!   when the iteration began: a stack frame pushed and popped, a protection
//!   region switched off and on around a call. Memory is as it was;
//! * no exception was taken but the iteration's own system calls, and nothing
//!   else outside the register file moved (a private-peripheral-bus access, a
//!   sleep, a reset all disqualify).
//!
//! Then the next iteration starts from the same state and reads the same
//! values, so it does exactly the same thing and costs exactly the same
//! cycles — and so does every iteration after it, **until something outside
//! the processor changes**: an event fires, a lazily-advanced device reaches
//! its own next event, a core-local timer (SysTick) wraps, or the caller's
//! budget ends. Up to the first of those, running `k` more iterations and
//! adding `k` iterations' cycles to the cycle counter are the same thing.
//! The processor's owner computes that bound — it is the one that knows
//! where the next event is — and asks for the iterations that fit.
//!
//! So a skip leaves the processor exactly where spinning would have: the same
//! registers, the same memory, the cycle counter and every counter that runs
//! off it (SysTick, `DWT_CYCCNT`) advanced by the cycles the iterations would
//! have charged. Nothing here guesses, so there is nothing to tune and
//! nothing that can make two runs differ.
//!
//! # How a loop is found
//!
//! A taken backward branch (a `b` up the page, a return to a lower address)
//! names a candidate head. The tracker snapshots the register state there and
//! records one iteration: the cycles of each instruction, each load's address
//! and whether it was steady, and the old value of each location it wrote.
//! Back at the head with an unchanged snapshot, a clean record and every
//! written location holding its old value again, the loop is **confirmed**.
//! An iteration that comes back clean but not to the state it started from
//! is given a few more tries from where it ended — the first after a while
//! away may overwrite a stale frame an interrupt left below the stack
//! pointer, or one a call made on a path the loop no longer takes. Anything
//! else abandons the candidate and backs off for an exponentially growing
//! number of steps, so loops that do real work — a `memcpy`, a delay counting
//! down a register, a CRC — cost a recorded iteration now and then and
//! nothing more.
//!
//! # Once confirmed: back at the head
//!
//! A confirmation is recorded once and then **kept**. The tracker holds,
//! with it, the value of every location the confirmed iteration read before
//! writing it, and what every location it wrote held. Whenever the processor
//! next reaches the head — having stored only to RAM and plain registers
//! outside the loop's own code on the way, taken nothing but system calls,
//! within an iteration's length — and its snapshot, every such location's
//! value (and steadiness), and every written location's old value are what
//! they were, the next iteration *is* the confirmed one: the same inputs
//! into the same code. So it is confirmed again without being recorded
//! again. The argument is about the state at the head and nothing else, so
//! it does not matter how the processor came there:
//!
//! * **stepping on from the head.** A skip stops short of its bound and the
//!   iterations up to the bound are run; an owner with no room to skip runs
//!   them all. Each ends at the head, and is checked there.
//! * **across a restart.** The owner restarts the tracker whenever the world
//!   outside the processor may have moved — every scheduler budget, every
//!   slice of a hand-stepped core. The confirmation is not thrown away
//!   there; the processor finishes the iteration the budget cut and the
//!   head decides.
//!
//! A head that finds something changed records the next iteration afresh,
//! from there. An exception on the way, or a store with an effect of its
//! own, drops the confirmation, and the loop is found again as a candidate.
//!
//! # What it costs when it buys nothing
//!
//! Recording is the expensive part — a hook on every load, every store and
//! every step, about the price of the instruction again — so the tracker is
//! built not to do it where it cannot pay:
//!
//! * the way back to a kept head costs the store hook and a counter, and the
//!   head a check of what the iteration read and wrote, RAM by the run;
//! * a candidate a restart cuts short is a failed candidate, and backs off
//!   like one. A loop longer than its owner's budgets is never recorded
//!   whole, and trying again at each budget would record everything the
//!   processor runs. A restart does not end a back-off either: real work is
//!   real work on both sides of a budget;
//! * a confirmation found at its head again and again with no skip made of
//!   it — the owner's budgets hold fewer than two iterations, or an event is
//!   always about to fire — is **shelved**: dropped, and not looked for
//!   until a wait has passed that doubles each time and starts over at the
//!   first skip.
//!
//! Otherwise a step pays one branch and a countdown. None of this touches
//! what a skip is allowed to do, only how often the tracker looks.
//!
//! # Determinism
//!
//! The tracker is not architectural state: it is not saved, not hashed, and a
//! restore starts it afresh (a resumed confirmation is checked against the
//! restored state like any other). A skip changes nothing a non-skipping run
//! would not also have produced, which is the whole of its determinism
//! argument — and the property its tests check, by running the same program
//! both ways.

use alloc::vec::Vec;

/// The longest iteration recorded, in instructions. A longer loop is real
/// work, not a wait.
pub const MAX_INSNS: usize = 1024;

/// The longest iteration recorded, in loads.
pub const MAX_LOADS: usize = 256;

/// The most locations an iteration may write and restore, counting RAM
/// bytewise and device registers one each.
pub const MAX_WRITES: usize = 512;

/// How many more iterations a candidate that came back clean, but not to
/// the state it started from, is given to settle.
const RETRIES: u32 = 3;

/// The first back-off after a failed candidate, in steps; it doubles up to
/// [`MAX_BACKOFF`] on each failure and drops back on a confirmation.
const MIN_BACKOFF: u32 = 16;

/// The longest back-off, in steps.
const MAX_BACKOFF: u32 = 1 << 16;

/// How many times in a row a confirmation may be found again at its head
/// with no skip made of it before it is shelved: the owner has no room to
/// skip (its budgets are shorter than two iterations, an event is always
/// about to fire), and keeping the confirmation costs a check an iteration.
/// A loop being skipped is found unused once or twice between skips — the
/// last iteration before a bound always runs.
const UNUSED: u32 = 8;

/// The width of the head fetch a kept confirmation asks about again
/// ([`Memory::steady_fetch`]): a halfword, the unit a Thumb core fetches in,
/// and the smallest instruction of any processor this tracks.
const HEAD_FETCH: u8 = 2;

/// A diagnostic tally: `(address, how many times)` pairs, in address order.
pub type Counts = Vec<(u64, u64)>;

/// A confirmed idle loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdleLoop {
    /// The head: the processor is here, at the start of an iteration.
    pub head: u64,
    /// Cycles one iteration costs.
    pub cycles: u64,
    /// The cycles each of the iteration's steps charged, in order.
    pub steps: Vec<u64>,
    /// Every address the iteration loaded from, in order.
    pub loads: Vec<u64>,
}

/// What a store's target is, for [`Tracker::store`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    /// Plain RAM: nothing but a later read sees the write.
    Ram,
    /// A device register whose write only stores the value
    /// ([`MemOps::plain_write`](crate::core::space::MemOps::plain_write)):
    /// a debug read of the same bytes says everything the device holds.
    Register,
    /// Anything else — a write with an effect of its own.
    Other,
}

/// A location an iteration wrote, and what it held before: an iteration
/// that leaves every one holding its old value has changed no memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restore {
    /// The address written.
    pub addr: u64,
    /// Its width in bytes: one for RAM, the access width for a register.
    pub width: u8,
    /// What it held when the iteration began.
    pub old: u64,
    /// A device register ([`StoreKind::Register`]), not RAM.
    pub register: bool,
}

/// A location an iteration loaded from, and what it read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seen {
    /// The address read.
    pub addr: u64,
    /// The width in bytes.
    pub width: u8,
    /// The value, as a side-effect-free read of it answered.
    pub value: u64,
    /// Read before the iteration wrote any of it: what it held at the head
    /// is an input of the iteration. (A location the iteration wrote first
    /// reads what the iteration put there.)
    pub input: bool,
}

/// The memory a tracker asks about: the processor's address space, as the
/// processor sees it now.
pub trait Memory {
    /// What `width` bytes at `addr` hold, read without side effect; `None`
    /// when that cannot be done.
    fn value(&self, addr: u64, width: u8) -> Option<u64>;
    /// Whether a load of `width` bytes at `addr` is steady now
    /// ([`MemOps::steady_read`](crate::core::space::MemOps::steady_read)).
    fn steady(&self, addr: u64, width: u8) -> bool;
    /// Whether an instruction fetch of `width` bytes at `addr` is steady now
    /// ([`MemOps::steady_fetch`](crate::core::space::MemOps::steady_fetch)).
    /// [`steady`](Memory::steady)'s answer unless the memory tells a fetch
    /// from a load.
    fn steady_fetch(&self, addr: u64, width: u8) -> bool {
        self.steady(addr, width)
    }
    /// What a store of `width` bytes at `addr` would hit now.
    fn kind(&self, addr: u64, width: u8) -> StoreKind;
    /// Whether the bytes from `addr` up are plain RAM ([`StoreKind::Ram`])
    /// holding `bytes`, in address order: what [`kind`](Memory::kind) and
    /// [`value`](Memory::value) say byte by byte. An implementation may
    /// answer for the run at once, and may then answer `false` for a run it
    /// would have to take apart (one crossing from one mapping into the
    /// next) though every byte of it would pass alone — never `true` for
    /// one that would not.
    fn ram_holds(&self, addr: u64, bytes: &[u8]) -> bool {
        bytes.iter().zip(addr..).all(|(b, at)| {
            self.kind(at, 1) == StoreKind::Ram && self.value(at, 1) == Some(u64::from(*b))
        })
    }
}

/// Why a candidate idle loop was not confirmed (diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Failure {
    /// A load from this address was not steady.
    Unsteady(u64),
    /// A store to this address changed something.
    Store(u64),
    /// An exception, a sleep, a reset or another outside move.
    Taint,
    /// More instructions, loads or writes than an idle loop records.
    Long,
    /// The registers at the head differed after the iteration.
    Moved,
    /// The owner restarted the tracker ([`Tracker::restart`]) before the
    /// iteration came back to its head: the budget is shorter than the loop.
    Cut,
    /// Not a failed candidate but a confirmed loop shelved: found at its
    /// head again and again with no skip made of it.
    Unused,
}

/// Diagnostics: how many skips covered loops of each kind — what the
/// iteration did besides loading steady locations. A skip counts under
/// every kind its loop has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Kinds {
    /// Wrote RAM and put it back (a stack frame, a flag set and cleared).
    pub ram: u64,
    /// Wrote a device register whose write only stores
    /// ([`StoreKind::Register`]) and put it back.
    pub register: u64,
    /// Made a system call ([`Tracker::call`]).
    pub call: u64,
    /// Skips whose confirmation was found again at its head — once round
    /// from it, or across a restart — rather than recorded.
    pub resumed: u64,
}

/// Diagnostics: the work a tracker has done — what idle skipping costs the
/// host, as against what [`Tracker::stats`] says it saved.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// [`Tracker::restart`] calls.
    pub restarts: u64,
    /// Iterations begun being recorded (a candidate, a retry, or the
    /// iteration stepped past a confirmed head).
    pub begun: u64,
    /// Steps taken while recording: each pays the load and store hooks.
    pub recorded: u64,
    /// Steps taken on the way back to a kept head: each pays the store
    /// hook.
    pub resuming: u64,
    /// Iterations confirmed by recording them.
    pub confirmed: u64,
    /// Confirmations found again at the head — once round from it, or
    /// across a restart — and not recorded.
    pub resumed: u64,
    /// Arrivals at a kept head that found its inputs changed.
    pub missed: u64,
    /// Kept confirmations dropped on the way back to the head (an
    /// interrupt, a store with an effect, too many steps).
    pub dropped: u64,
    /// Candidates abandoned.
    pub failed: u64,
    /// Confirmations shelved because no skip was made of them
    /// ([`Failure::Unused`]).
    pub shelved: u64,
}

const KIND_RAM: u8 = 1;
const KIND_REGISTER: u8 = 2;
const KIND_CALL: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Waiting for a candidate head (after `wait` more steps).
    Watching,
    /// Recording one iteration from `head`.
    Recording,
    /// The last iteration was a fixed point and the processor is at its head.
    Confirmed,
    /// On the way back to the head of the kept confirmation
    /// (`Tracker::kept`) — from the head itself, or from wherever a restart
    /// found the processor — `resume` steps so far.
    Resuming,
}

/// The longest run of RAM bytes a kept confirmation checks in one question
/// ([`Memory::ram_holds`]).
const RUN: usize = 64;

/// A confirmed iteration, kept to be found again at its head: what it is,
/// and what must hold there for the next iteration to be the same one —
/// packed, because that is asked every time the processor comes round.
#[derive(Debug, Clone)]
struct Record<S> {
    head: u64,
    snap: S,
    steps: Vec<u64>,
    loads: Vec<u64>,
    /// What it read, each distinct load once; the value of one that is not
    /// an input (the iteration wrote it first) is not kept.
    seen: Vec<Seen>,
    /// The device registers it wrote, and what they held.
    registers: Vec<Restore>,
    /// The RAM it wrote, as runs of adjacent bytes: an address and a range
    /// of `bytes`, what the run held.
    ram: Vec<(u64, core::ops::Range<usize>)>,
    bytes: Vec<u8>,
    flags: u8,
    /// The addresses its instructions were fetched from, `[lo, hi)`.
    code: (u64, u64),
}

/// One processor's idle-loop tracker, over its snapshot type `S` — the
/// register state that must repeat.
#[derive(Debug, Clone)]
pub struct Tracker<S> {
    enabled: bool,
    phase: Phase,
    /// Steps still to wait before watching for a head again.
    wait: u32,
    /// The back-off the next failure waits.
    backoff: u32,
    head: u64,
    snap: Option<S>,
    steps: Vec<u64>,
    loads: Vec<u64>,
    /// What the iteration read, with the values.
    seen: Vec<Seen>,
    /// Every location the iteration wrote, with its value at the head.
    writes: Vec<Restore>,
    /// The `KIND_*` the iteration has shown.
    flags: u8,
    /// The lowest and highest PC the iteration has stepped from.
    code: (u64, u64),
    /// The last confirmation, kept to be found again at its head.
    kept: Option<Record<S>>,
    /// Steps taken on the way back to the kept head.
    resume: usize,
    /// The confirmation the processor sits at was resumed (diagnostics).
    resumed: bool,
    /// How many times running the kept confirmation has been found again at
    /// its head since the last skip.
    unused: u32,
    /// The wait after the next shelving; it doubles up to [`MAX_BACKOFF`]
    /// each time and drops back on a skip.
    lull: u32,
    /// How many iterations of the candidate came back clean but not to the
    /// state they started from.
    retried: u32,
    /// Nothing has disqualified the iteration being recorded.
    clean: bool,
    /// Diagnostics: the last load that disqualified a candidate.
    unsteady: Option<u64>,
    /// Diagnostics: skips made and the cycles they covered.
    skips: u64,
    skipped: u64,
    kinds: Kinds,
    work: Work,
    last: Option<(u64, u64, u64, Vec<u64>)>,
    /// Diagnostics: how often each unsteady load address disqualified a
    /// candidate, and each candidate head failed for anything else.
    why: alloc::collections::BTreeMap<u64, u64>,
    heads: alloc::collections::BTreeMap<u64, u64>,
    /// Diagnostics: what disqualified the iteration being recorded, and
    /// how often each head failed for each cause.
    cause: Option<Failure>,
    causes: alloc::collections::BTreeMap<(u64, Failure), u64>,
}

impl<S> Default for Tracker<S> {
    fn default() -> Self {
        Tracker {
            enabled: false,
            phase: Phase::Watching,
            wait: 0,
            backoff: MIN_BACKOFF,
            head: 0,
            snap: None,
            steps: Vec::new(),
            loads: Vec::new(),
            seen: Vec::new(),
            writes: Vec::new(),
            flags: 0,
            code: (u64::MAX, 0),
            kept: None,
            resume: 0,
            resumed: false,
            unused: 0,
            lull: MIN_BACKOFF,
            retried: 0,
            clean: true,
            unsteady: None,
            skips: 0,
            skipped: 0,
            kinds: Kinds::default(),
            work: Work::default(),
            last: None,
            why: alloc::collections::BTreeMap::new(),
            heads: alloc::collections::BTreeMap::new(),
            cause: None,
            causes: alloc::collections::BTreeMap::new(),
        }
    }
}

impl<S: Clone + PartialEq> Tracker<S> {
    /// A disabled tracker.
    #[must_use]
    pub fn new() -> Tracker<S> {
        Tracker::default()
    }

    /// Turn tracking on or off. Off, every hook is one branch.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        self.reset();
    }

    /// Whether tracking is on.
    #[inline]
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// The world outside the processor may have moved (a scheduler round
    /// began, the processor was reset or restored): forget any candidate,
    /// and resume the last confirmation, if there is one, at its head.
    ///
    /// A candidate cut short here is a failed one, and backs off like any
    /// other: a loop longer than its owner's budgets can never be recorded
    /// whole, and trying at every budget would record — at a load, a store
    /// and a step hook an instruction — everything the processor runs. Nor
    /// does a restart end a back-off under way, for the same reason: real
    /// work is real work on both sides of a budget.
    pub fn restart(&mut self) {
        self.work.restarts += 1;
        match self.phase {
            Phase::Recording => {
                self.disqualify(Failure::Cut);
                self.fail();
            }
            // At the head: the way back to it starts here.
            Phase::Confirmed if self.kept.is_some() => {
                self.phase = Phase::Resuming;
                self.resume = 0;
            }
            // On the way back already, and `resume` goes on counting: the
            // way is an iteration long however many budgets it is cut into,
            // and a processor that has left the loop for good must not be
            // watched for ever because each budget is short.
            Phase::Resuming if self.kept.is_some() => {}
            _ => self.phase = Phase::Watching,
        }
        self.snap = None;
    }

    /// [`restart`](Tracker::restart), and forget everything learnt: the
    /// kept confirmation and the back-off. For a processor that is somewhere
    /// else entirely — reset, restored from a snapshot.
    pub fn reset(&mut self) {
        self.kept = None;
        self.restart();
        self.wait = 0;
        self.backoff = MIN_BACKOFF;
        self.unused = 0;
        self.lull = MIN_BACKOFF;
    }

    /// Locations for which `changed` answers `true` were changed from outside
    /// the processor (a timer its owner advanced): forget a candidate or a
    /// confirmation whose iteration loaded from one of them — its next
    /// iteration may read something new. Any other is kept: what it read is
    /// as it was.
    pub fn invalidate(&mut self, changed: impl Fn(u64) -> bool) {
        if self
            .kept
            .as_ref()
            .is_some_and(|k| k.loads.iter().any(|&a| changed(a)))
        {
            self.kept = None;
            if self.phase == Phase::Resuming {
                self.phase = Phase::Watching;
            }
        }
        if matches!(self.phase, Phase::Recording | Phase::Confirmed)
            && self.loads.iter().any(|&a| changed(a))
        {
            self.restart();
        }
    }

    /// Whether an iteration is being recorded, so the load hooks have work
    /// to do.
    #[inline]
    #[must_use]
    pub fn recording(&self) -> bool {
        self.phase == Phase::Recording
    }

    /// Whether the store hook has work to do: recording, or on the way back
    /// to a kept head (from a restart, or from the head itself).
    #[inline]
    #[must_use]
    pub fn watching_stores(&self) -> bool {
        matches!(
            self.phase,
            Phase::Recording | Phase::Confirmed | Phase::Resuming
        )
    }

    /// A hook fired at a confirmed head: the processor is stepping on past a
    /// confirmation — nobody used it, or the skip it allowed is done — into
    /// the next iteration. That iteration is not recorded again: the
    /// confirmation is kept, and checked when the processor is back at the
    /// head ([`resume_at`](Tracker::resume_at)), exactly as after a restart.
    #[inline]
    fn wake(&mut self) {
        if self.phase == Phase::Confirmed {
            self.phase = if self.kept.is_some() {
                Phase::Resuming
            } else {
                Phase::Watching
            };
            self.resume = 0;
        }
    }

    /// The candidate head (diagnostics).
    #[must_use]
    pub fn head(&self) -> u64 {
        self.head
    }

    /// The iteration loads from `addr`, before the load; `steady` says
    /// whether the location is one only events change, and the load has no
    /// side effect.
    #[inline]
    pub fn load(&mut self, addr: u64, steady: bool) {
        self.wake();
        if self.phase != Phase::Recording {
            return;
        }
        if !steady || self.loads.len() >= MAX_LOADS {
            if !steady {
                self.unsteady = Some(addr);
                if self.why.len() < 1024 || self.why.contains_key(&addr) {
                    *self.why.entry(addr).or_default() += 1;
                }
            }
            self.disqualify(if steady {
                Failure::Long
            } else {
                Failure::Unsteady(addr)
            });
            return;
        }
        self.loads.push(addr);
    }

    /// The iteration has loaded `width` bytes at `addr` from the address
    /// space (after a steady [`load`](Tracker::load)): keep what it read, for
    /// a confirmation to be resumed. A load the snapshot covers (the
    /// processor's own registers) is not reported here.
    #[inline]
    pub fn loaded(&mut self, addr: u64, width: u8, mem: &dyn Memory) {
        self.wake();
        if self.phase != Phase::Recording || !self.clean {
            return;
        }
        let Some(value) = mem.value(addr, width) else {
            return self.disqualify(Failure::Unsteady(addr));
        };
        self.keep_loaded(addr, width, value);
    }

    /// [`Tracker::loaded`] for a load whose value the processor has in hand:
    /// `value`, the `width` bytes at `addr` as memory holds them, which a
    /// steady load ([`Tracker::load`]) read without side effect and so is
    /// what reading them again would answer. Saves that second read — a
    /// device register's whole access path, every recorded iteration of a
    /// poll.
    #[inline]
    pub fn loaded_value(&mut self, addr: u64, width: u8, value: u64) {
        self.wake();
        if self.phase != Phase::Recording || !self.clean {
            return;
        }
        self.keep_loaded(addr, width, value);
    }

    /// What [`Tracker::loaded`] keeps of a load.
    fn keep_loaded(&mut self, addr: u64, width: u8, value: u64) {
        let input = !self.overlaps(addr, width);
        if self.seen.len() >= MAX_LOADS {
            return self.disqualify(Failure::Long);
        }
        self.seen.push(Seen {
            addr,
            width,
            value,
            input,
        });
    }

    /// The iteration stores `width` bytes at `addr`, a target of `kind`,
    /// before the store. The first write of each location keeps its old
    /// value (read through `mem`), for [`step`](Tracker::step) to check that
    /// the iteration put it back: an iteration may scribble on its stack or
    /// a register as long as it leaves memory as it found it.
    #[inline]
    pub fn store(&mut self, addr: u64, width: u8, kind: StoreKind, mem: &dyn Memory) {
        self.wake();
        if self.phase == Phase::Resuming {
            // On the way back to a kept head: RAM and plain registers are
            // checked there — but not the loop's own code, and not anything
            // else, which might change what the loop does.
            let code = self.kept.as_ref().map_or((0, 0), |k| k.code);
            if kind == StoreKind::Other || (addr < code.1 && code.0 < addr + u64::from(width)) {
                self.drop_kept();
            }
            return;
        }
        if self.phase != Phase::Recording || !self.clean {
            return;
        }
        match kind {
            StoreKind::Other => self.disqualify(Failure::Store(addr)),
            StoreKind::Ram => {
                self.flags |= KIND_RAM;
                for at in addr..addr + u64::from(width) {
                    if self.writes.iter().any(|w| !w.register && w.addr == at) {
                        continue;
                    }
                    if self.overlaps(at, 1) {
                        return self.disqualify(Failure::Store(addr));
                    }
                    let Some(old) = mem.value(at, 1) else {
                        return self.disqualify(Failure::Store(addr));
                    };
                    self.remember(Restore {
                        addr: at,
                        width: 1,
                        old,
                        register: false,
                    });
                }
            }
            StoreKind::Register => {
                self.flags |= KIND_REGISTER;
                if self
                    .writes
                    .iter()
                    .any(|w| w.register && w.width == width && w.addr == addr)
                {
                    return;
                }
                if self.overlaps(addr, width) {
                    return self.disqualify(Failure::Store(addr));
                }
                let Some(old) = mem.value(addr, width) else {
                    return self.disqualify(Failure::Store(addr));
                };
                self.remember(Restore {
                    addr,
                    width,
                    old,
                    register: true,
                });
            }
        }
    }

    /// The iteration made a system call — a synchronous exception of its
    /// own, taken the same way every iteration. (An exception from outside
    /// is a [`taint`](Tracker::taint).)
    #[inline]
    pub fn call(&mut self) {
        self.wake();
        if self.phase == Phase::Recording {
            self.flags |= KIND_CALL;
        }
    }

    /// Something outside the register file moved, or the processor took an
    /// exception: the iteration is no fixed point.
    #[inline]
    pub fn taint(&mut self) {
        match self.phase {
            Phase::Watching => {}
            Phase::Resuming => self.drop_kept(),
            Phase::Recording => self.disqualify(Failure::Taint),
            Phase::Confirmed => {
                self.phase = Phase::Resuming;
                self.drop_kept();
            }
        }
    }

    /// One step has finished. `before` and `after` are the PC around it,
    /// `charged` its cycles, and `snap` builds the state snapshot (called only
    /// when one is needed); `mem` answers for memory. Returns whether the
    /// processor now sits at the head of a confirmed idle loop.
    #[inline]
    pub fn step(
        &mut self,
        before: u64,
        after: u64,
        charged: u64,
        snap: impl FnOnce() -> S,
        mem: &dyn Memory,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        // Backing off from a candidate that failed, which is what nearly
        // every step of a processor doing real work is: answered before
        // anything else is looked at. (`wake` below does nothing unless the
        // phase is `Confirmed`, so this is the `Watching` arm's own first
        // test, made first.)
        if self.phase == Phase::Watching && self.wait > 0 {
            self.wait -= 1;
            return false;
        }
        // From a confirmed head, with no hook fired: the first step of the
        // next iteration, on its way back to the head.
        self.wake();
        match self.phase {
            Phase::Watching => {
                if self.wait > 0 {
                    self.wait -= 1;
                    return false;
                }
                if after <= before {
                    self.kept = None;
                    self.retried = 0;
                    self.begin(after, snap());
                }
                false
            }
            Phase::Resuming => {
                self.resume += 1;
                self.work.resuming += 1;
                let Some(head) = self.kept.as_ref().map(|k| k.head) else {
                    self.phase = Phase::Watching;
                    return false;
                };
                if after == head {
                    let now = snap();
                    return self.resume_at(now, mem);
                }
                if self.resume >= MAX_INSNS {
                    self.drop_kept();
                }
                false
            }
            // `wake` left this one behind.
            Phase::Confirmed => false,
            Phase::Recording => {
                self.work.recorded += 1;
                self.steps.push(charged);
                // No instruction here is 16 bytes long; the range is only
                // compared with stores, so a bound past its end is safe.
                self.code = (self.code.0.min(before), self.code.1.max(before + 16));
                if after == self.head {
                    return self.close(snap(), mem);
                }
                if self.steps.len() >= MAX_INSNS || !self.clean {
                    if self.clean {
                        self.disqualify(Failure::Long);
                    }
                    self.fail();
                }
                false
            }
        }
    }

    /// How many [`step`](Tracker::step)s from here are certain to be nothing
    /// but the back-off after a failed candidate — they read neither their
    /// arguments nor the processor's state, and only count down — or
    /// `u32::MAX` with the tracker off, where no step does anything.
    ///
    /// For an owner that retires a run of instructions between two points at
    /// which anything could be observed, and would tell the tracker about
    /// each: if the run is no longer than this, [`pass`](Tracker::pass) is
    /// every one of those calls.
    #[inline]
    #[must_use]
    pub fn quiet(&self) -> u32 {
        if !self.enabled {
            u32::MAX
        } else if self.phase == Phase::Watching {
            self.wait
        } else {
            0
        }
    }

    /// `n` [`step`](Tracker::step)s, no more than [`quiet`](Tracker::quiet)
    /// said, taken at once.
    #[inline]
    pub fn pass(&mut self, n: u32) {
        if self.enabled {
            debug_assert!(
                self.phase == Phase::Watching && n <= self.wait,
                "a pass longer than the back-off"
            );
            self.wait = self.wait.saturating_sub(n);
        }
    }

    /// Whether [`step`](Tracker::step) for a step from `before` to `after`
    /// would build a snapshot — and so whether it can only be asked once the
    /// processor's state is where `after` says it is.
    ///
    /// For an owner that runs several instructions before its registers are
    /// written back — a translated block keeps them in temporaries — and
    /// tells the tracker about each step as it goes: a step this answers
    /// `false` for reads nothing but its arguments and memory, and one it
    /// answers `true` for has to wait until the state is written back. The
    /// arms are [`step`](Tracker::step)'s, in its order, so the two cannot
    /// disagree about which steps look.
    #[inline]
    #[must_use]
    pub fn needs_state(&self, before: u64, after: u64) -> bool {
        if !self.enabled {
            return false;
        }
        if self.phase == Phase::Watching && self.wait > 0 {
            return false;
        }
        // What `wake` would leave a confirmed head as.
        let phase = match self.phase {
            Phase::Confirmed if self.kept.is_some() => Phase::Resuming,
            Phase::Confirmed => Phase::Watching,
            phase => phase,
        };
        match phase {
            Phase::Watching => self.wait == 0 && after <= before,
            Phase::Resuming => self.kept.as_ref().is_some_and(|k| k.head == after),
            Phase::Recording => after == self.head,
            Phase::Confirmed => false,
        }
    }

    /// The confirmed loop, if the processor sits at its head.
    #[must_use]
    pub fn confirmed(&self) -> Option<IdleLoop> {
        (self.phase == Phase::Confirmed).then(|| IdleLoop {
            head: self.head,
            cycles: self.steps.iter().sum(),
            steps: self.steps.clone(),
            loads: self.loads.clone(),
        })
    }

    /// Cycles one iteration of the confirmed loop costs.
    #[must_use]
    pub fn period(&self) -> Option<u64> {
        (self.phase == Phase::Confirmed).then(|| self.steps.iter().sum())
    }

    /// Record a skip of `cycles` (diagnostics only).
    pub fn note_skip(&mut self, cycles: u64) {
        self.unused = 0;
        self.lull = MIN_BACKOFF;
        self.skips += 1;
        self.skipped += cycles;
        let k = &mut self.kinds;
        for (bit, n) in [
            (KIND_RAM, &mut k.ram),
            (KIND_REGISTER, &mut k.register),
            (KIND_CALL, &mut k.call),
        ] {
            if self.flags & bit != 0 {
                *n += 1;
            }
        }
        if self.resumed {
            k.resumed += 1;
        }
        self.last = Some((
            self.head,
            self.steps.iter().sum(),
            cycles,
            self.loads.clone(),
        ));
    }

    /// Diagnostics: how many skips covered loops of each kind.
    #[must_use]
    pub fn kinds(&self) -> Kinds {
        self.kinds
    }

    /// Diagnostics: the work done so far.
    #[must_use]
    pub fn work(&self) -> Work {
        self.work
    }

    /// Diagnostics: how often each candidate head failed, by cause.
    #[must_use]
    pub fn failures(&self) -> Vec<(u64, Failure, u64)> {
        self.causes.iter().map(|((h, f), n)| (*h, *f, *n)).collect()
    }

    /// Diagnostics: the unsteady load addresses that disqualified candidates
    /// and the heads of candidates that failed, with their counts.
    #[must_use]
    pub fn rejections(&self) -> (Counts, Counts) {
        (
            self.why.iter().map(|(a, n)| (*a, *n)).collect(),
            self.heads.iter().map(|(a, n)| (*a, *n)).collect(),
        )
    }

    /// Diagnostics: the last skip — head, period, cycles skipped, loads.
    #[must_use]
    pub fn last_skip(&self) -> Option<(u64, u64, u64, Vec<u64>)> {
        self.last.clone()
    }

    /// Diagnostics: `(skips, cycles skipped, last load that disqualified a
    /// candidate)`.
    #[must_use]
    pub fn stats(&self) -> (u64, u64, Option<u64>) {
        (self.skips, self.skipped, self.unsteady)
    }

    /// Whether the processor, at `pc` with state `now`, still sits at the
    /// head of the confirmed loop exactly as it was confirmed — nothing has
    /// poked its registers since.
    #[must_use]
    pub fn holds(&self, pc: u64, now: &S) -> bool {
        self.phase == Phase::Confirmed && pc == self.head && self.snap.as_ref() == Some(now)
    }

    /// Empty the record of the iteration under way.
    fn clear(&mut self) {
        self.steps.clear();
        self.loads.clear();
        self.seen.clear();
        self.writes.clear();
        self.flags = 0;
        self.code = (u64::MAX, 0);
        self.clean = true;
        self.cause = None;
    }

    fn begin(&mut self, head: u64, snap: S) {
        self.work.begun += 1;
        self.phase = Phase::Recording;
        self.head = head;
        self.snap = Some(snap);
        self.resumed = false;
        self.clear();
    }

    /// The iteration being recorded is no fixed point, for `why`.
    #[inline]
    fn disqualify(&mut self, why: Failure) {
        if self.clean {
            self.cause = Some(why);
        }
        self.clean = false;
    }

    /// Whether a recorded write overlaps `[addr, addr + width)`.
    fn overlaps(&self, addr: u64, width: u8) -> bool {
        let end = addr + u64::from(width);
        self.writes
            .iter()
            .any(|w| w.addr < end && addr < w.addr + u64::from(w.width))
    }

    fn remember(&mut self, w: Restore) {
        if self.writes.len() >= MAX_WRITES {
            self.disqualify(Failure::Long);
        } else {
            self.writes.push(w);
        }
    }

    fn drop_kept(&mut self) {
        self.work.dropped += u64::from(self.kept.is_some());
        self.kept = None;
        if self.phase == Phase::Resuming {
            self.phase = Phase::Watching;
        }
    }

    /// The first written location that does not hold its old value now.
    fn moved(writes: &[Restore], mem: &dyn Memory) -> Option<u64> {
        writes
            .iter()
            .find(|w| mem.value(w.addr, w.width) != Some(w.old))
            .map(|w| w.addr)
    }

    /// Back at the head: a fixed point, or a fresh start from here.
    fn close(&mut self, now: S, mem: &dyn Memory) -> bool {
        if !self.clean {
            self.fail();
            return false;
        }
        let regs = self.snap.as_ref() == Some(&now);
        let memory = if regs {
            Self::moved(&self.writes, mem)
        } else {
            None
        };
        if regs && memory.is_none() && self.steps.iter().sum::<u64>() > 0 {
            self.work.confirmed += 1;
            self.phase = Phase::Confirmed;
            self.unused = 0;
            self.backoff = MIN_BACKOFF;
            self.retried = 0;
            self.kept = Some(self.keep(now, mem));
            return true;
        }
        // Clean, but the registers moved (an induction variable, a counter)
        // or memory did (a counter in RAM — or only the first iteration
        // settling: overwriting a stale frame an interrupt left below the
        // stack pointer, or a call's frame from a path the loop no longer
        // takes). A few more tries from this state, then back off.
        if self.retried < RETRIES {
            self.retried += 1;
            self.begin(self.head, now);
            return false;
        }
        self.cause = Some(memory.map_or(Failure::Moved, Failure::Store));
        self.fail();
        false
    }

    /// The iteration just confirmed, in state `now` at its head, as a
    /// [`Record`]. Every written location holds its old value (`close`
    /// checked), so `mem` can be asked whether it will answer for a run of
    /// RAM whole; one it will not answer for is kept byte by byte.
    fn keep(&self, now: S, mem: &dyn Memory) -> Record<S> {
        let mut seen: Vec<Seen> = self
            .seen
            .iter()
            .map(|s| Seen {
                value: if s.input { s.value } else { 0 },
                ..*s
            })
            .collect();
        seen.sort_unstable_by_key(|s| (s.addr, s.width, s.input, s.value));
        seen.dedup();
        let registers = self.writes.iter().filter(|w| w.register).copied().collect();
        let mut olds: Vec<(u64, u8)> = self
            .writes
            .iter()
            .filter(|w| !w.register)
            .map(|w| (w.addr, w.old as u8))
            .collect();
        olds.sort_unstable();
        let bytes: Vec<u8> = olds.iter().map(|o| o.1).collect();
        let mut ram = Vec::new();
        let mut at = 0;
        while at < olds.len() {
            let mut end = at + 1;
            while end < olds.len() && end - at < RUN && olds[end].0 == olds[end - 1].0 + 1 {
                end += 1;
            }
            if mem.ram_holds(olds[at].0, &bytes[at..end]) {
                ram.push((olds[at].0, at..end));
            } else {
                ram.extend((at..end).map(|k| (olds[k].0, k..k + 1)));
            }
            at = end;
        }
        Record {
            head: self.head,
            snap: now,
            steps: self.steps.clone(),
            loads: self.loads.clone(),
            seen,
            registers,
            ram,
            bytes,
            flags: self.flags,
            code: self.code,
        }
    }

    /// Back at the kept head — after a restart, or once round from the head
    /// itself — in state `now`: if the next iteration's every input is what
    /// the kept one's was, it is the kept one — confirmed. Else record it
    /// afresh from here.
    fn resume_at(&mut self, now: S, mem: &dyn Memory) -> bool {
        let Some(k) = self.kept.take() else {
            self.phase = Phase::Watching;
            return false;
        };
        // The head's own fetch is asked again too. Every fetch of the
        // confirmed iteration was steady when it was recorded, but one that
        // a device answers may not be now: a bus filter that judges where
        // the processor executes can have been opened or closed on the way
        // back, with no store to say so. `MemOps::steady_fetch` is held to
        // making such a change visible at a loop's head, which is the one
        // fetch the next iteration is sure to make.
        let same = k.snap == now
            && mem.steady_fetch(k.head, HEAD_FETCH)
            && k.seen.iter().all(|s| {
                mem.steady(s.addr, s.width)
                    && (!s.input || mem.value(s.addr, s.width) == Some(s.value))
            })
            && k.registers.iter().all(|w| {
                mem.kind(w.addr, w.width) == StoreKind::Register
                    && mem.value(w.addr, w.width) == Some(w.old)
            })
            && k.ram
                .iter()
                .all(|(addr, run)| mem.ram_holds(*addr, &k.bytes[run.clone()]));
        if same && self.unused >= UNUSED {
            // Still the confirmed loop, and still nobody skipping it: stop
            // checking for a while. A candidate found after the wait is
            // recorded and confirmed like any other.
            self.work.shelved += 1;
            self.unused = 0;
            self.head = k.head;
            self.cause = Some(Failure::Unused);
            self.note_failure();
            self.phase = Phase::Watching;
            self.wait = self.lull;
            self.lull = (self.lull * 2).min(MAX_BACKOFF);
            return false;
        }
        if same {
            self.unused += 1;
            self.work.resumed += 1;
            self.phase = Phase::Confirmed;
            self.head = k.head;
            self.snap = Some(now);
            self.steps.clone_from(&k.steps);
            self.loads.clone_from(&k.loads);
            // What the iteration read and wrote is the record's from here
            // on; the tracker's own lists are for one being recorded.
            self.seen.clear();
            self.writes.clear();
            self.flags = k.flags;
            self.code = k.code;
            self.clean = true;
            self.cause = None;
            self.resumed = true;
            self.kept = Some(k);
            return true;
        }
        self.work.missed += 1;
        self.retried = 0;
        self.begin(k.head, now);
        false
    }

    /// Tally `cause` against the head (diagnostics).
    fn note_failure(&mut self) {
        if self.heads.len() < 1024 || self.heads.contains_key(&self.head) {
            *self.heads.entry(self.head).or_default() += 1;
        }
        if let Some(why) = self.cause.take()
            && (self.causes.len() < 4096 || self.causes.contains_key(&(self.head, why)))
        {
            *self.causes.entry((self.head, why)).or_default() += 1;
        }
    }

    fn fail(&mut self) {
        self.work.failed += 1;
        self.note_failure();
        self.phase = Phase::Watching;
        self.wait = self.backoff;
        self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
        self.snap = None;
        self.kept = None;
        self.retried = 0;
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Memory for the tests: every location holds the low byte of its
    /// address, unless `over` says otherwise; RAM below `0x4000_0000`.
    struct Mem {
        over: alloc::vec::Vec<(u64, u64)>,
        steady: bool,
    }

    /// [`Mem`], with a fetch from `head` no longer steady: a bus filter
    /// that has changed its mind about the loop's code.
    struct Fenced(Mem, u64);

    impl Memory for Fenced {
        fn value(&self, addr: u64, width: u8) -> Option<u64> {
            self.0.value(addr, width)
        }
        fn steady(&self, addr: u64, width: u8) -> bool {
            self.0.steady(addr, width)
        }
        fn steady_fetch(&self, addr: u64, width: u8) -> bool {
            addr != self.1 && self.0.steady(addr, width)
        }
        fn kind(&self, addr: u64, width: u8) -> StoreKind {
            self.0.kind(addr, width)
        }
    }

    impl Memory for Mem {
        fn value(&self, addr: u64, _width: u8) -> Option<u64> {
            Some(
                self.over
                    .iter()
                    .find(|o| o.0 == addr)
                    .map_or(addr & 0xff, |o| o.1),
            )
        }
        fn steady(&self, _addr: u64, _width: u8) -> bool {
            self.steady
        }
        fn kind(&self, addr: u64, _width: u8) -> StoreKind {
            if addr < 0x4000_0000 {
                StoreKind::Ram
            } else {
                StoreKind::Register
            }
        }
    }

    fn mem() -> Mem {
        Mem {
            over: alloc::vec::Vec::new(),
            steady: true,
        }
    }

    #[test]
    fn a_fixed_point_is_confirmed_on_its_first_repeat() {
        let m = mem();
        let mut t: Tracker<u32> = Tracker::new();
        t.set_enabled(true);
        // pc 10 -> 12 -> 14 -> back to 10, registers unchanged.
        assert!(!t.step(14, 10, 2, || 7, &m));
        t.load(0x2000, true);
        t.loaded(0x2000, 4, &m);
        assert!(!t.step(10, 12, 2, || 7, &m));
        assert!(!t.step(12, 14, 1, || 7, &m));
        assert!(t.step(14, 10, 2, || 7, &m));
        let l = t.confirmed().unwrap();
        assert_eq!(
            (l.head, l.cycles, l.loads.clone()),
            (10, 5, alloc::vec![0x2000])
        );
    }

    #[test]
    fn a_counting_loop_is_never_confirmed() {
        let m = mem();
        let mut t: Tracker<u32> = Tracker::new();
        t.set_enabled(true);
        let mut hits = 0;
        for r in 1..=10_000 {
            if t.step(12, 10, 3, || r, &m) {
                hits += 1;
            }
            t.step(10, 12, 1, || r, &m);
        }
        assert_eq!(hits, 0);
    }

    #[test]
    fn an_unsteady_load_or_a_store_with_an_effect_disqualifies() {
        let m = mem();
        for bad in 0..2 {
            let mut t: Tracker<u32> = Tracker::new();
            t.set_enabled(true);
            t.step(12, 10, 1, || 0, &m);
            if bad == 0 {
                t.load(0x4000_0000, false);
            } else {
                t.store(0x4000_0000, 4, StoreKind::Other, &m);
            }
            assert!(!t.step(10, 12, 1, || 0, &m));
            assert!(!t.step(12, 10, 1, || 0, &m));
            assert!(t.confirmed().is_none());
        }
    }

    #[test]
    fn a_write_counts_only_if_memory_does_not_come_back() {
        for back in [true, false] {
            let m = mem();
            let mut t: Tracker<u32> = Tracker::new();
            t.set_enabled(true);
            t.step(12, 10, 1, || 0, &m);
            // A word to RAM, a byte of it again; a register once.
            t.store(0x2000_0000, 4, StoreKind::Ram, &m);
            t.store(0x2000_0002, 1, StoreKind::Ram, &m);
            t.store(0x4000_0010, 4, StoreKind::Register, &m);
            assert_eq!(t.writes.len(), 5);
            assert_eq!(
                t.writes[2],
                Restore {
                    addr: 0x2000_0002,
                    width: 1,
                    old: 2,
                    register: false
                }
            );
            assert!(!t.step(10, 12, 1, || 0, &m));
            // Back at the head: the byte at 0x2000_0001 holds 0x55 now, or
            // its old value.
            let after = Mem {
                over: if back {
                    alloc::vec::Vec::new()
                } else {
                    alloc::vec![(0x2000_0001, 0x55)]
                },
                steady: true,
            };
            // The first try settles; the retries see the same thing.
            let mut got = t.step(12, 10, 1, || 0, &after);
            for _ in 0..RETRIES {
                if got {
                    break;
                }
                t.store(0x2000_0000, 4, StoreKind::Ram, &after);
                t.step(10, 12, 1, || 0, &after);
                let again = Mem {
                    over: if back {
                        alloc::vec::Vec::new()
                    } else {
                        alloc::vec![(0x2000_0001, 0x56)]
                    },
                    steady: true,
                };
                got = t.step(12, 10, 1, || 0, &again);
            }
            assert_eq!(got, back);
        }
    }

    #[test]
    fn a_register_written_at_two_widths_disqualifies() {
        let m = mem();
        let mut t: Tracker<u32> = Tracker::new();
        t.set_enabled(true);
        t.step(12, 10, 1, || 0, &m);
        t.store(0x4000_0010, 4, StoreKind::Register, &m);
        t.store(0x4000_0012, 2, StoreKind::Register, &m);
        assert!(!t.step(10, 12, 1, || 0, &m));
        assert!(!t.step(12, 10, 1, || 0, &m));
        assert!(t.confirmed().is_none());
    }

    /// Confirm the loop 10 -> 12 -> 10 that reads 0x2000 and returns.
    fn confirmed(m: &Mem) -> Tracker<u32> {
        let mut t: Tracker<u32> = Tracker::new();
        t.set_enabled(true);
        t.step(12, 10, 1, || 0, m);
        t.load(0x2000, true);
        t.loaded(0x2000, 4, m);
        t.step(10, 12, 1, || 0, m);
        assert!(t.step(12, 10, 1, || 0, m));
        t
    }

    #[test]
    fn a_confirmation_resumes_across_a_restart_only_if_its_inputs_hold() {
        let m = mem();
        // Same inputs: confirmed at the head without a recorded iteration.
        let mut t = confirmed(&m);
        t.restart();
        assert!(!t.step(10, 12, 1, || 0, &m));
        assert!(t.step(12, 10, 1, || 0, &m));
        assert!(t.confirmed().is_some());
        // The location it read moved: recorded again.
        let moved = Mem {
            over: alloc::vec![(0x2000, 9)],
            steady: true,
        };
        let mut t = confirmed(&m);
        t.restart();
        t.step(10, 12, 1, || 0, &moved);
        assert!(!t.step(12, 10, 1, || 0, &moved));
        // ... it is no longer steady, or the registers moved.
        let unsteady = Mem {
            over: alloc::vec::Vec::new(),
            steady: false,
        };
        let mut t = confirmed(&m);
        t.restart();
        t.step(10, 12, 1, || 0, &unsteady);
        assert!(!t.step(12, 10, 1, || 0, &unsteady));
        let mut t = confirmed(&m);
        t.restart();
        t.step(10, 12, 1, || 0, &m);
        assert!(!t.step(12, 10, 1, || 1, &m));
        // ... or a fetch of its head is no longer steady, though every load
        // still is: the next iteration's first fetch would not be the one
        // that was recorded.
        let fenced = Fenced(mem(), 10);
        let mut t = confirmed(&m);
        t.restart();
        t.step(10, 12, 1, || 0, &fenced);
        assert!(!t.step(12, 10, 1, || 0, &fenced));
        let elsewhere = Fenced(mem(), 12);
        let mut t = confirmed(&m);
        t.restart();
        t.step(10, 12, 1, || 0, &elsewhere);
        assert!(t.step(12, 10, 1, || 0, &elsewhere));
        // An exception or a store with an effect on the way back drops it.
        let mut t = confirmed(&m);
        t.restart();
        t.taint();
        t.step(10, 12, 1, || 0, &m);
        assert!(!t.step(12, 10, 1, || 0, &m));
        let mut t = confirmed(&m);
        t.restart();
        t.store(0x4000_0000, 4, StoreKind::Other, &m);
        t.step(10, 12, 1, || 0, &m);
        assert!(!t.step(12, 10, 1, || 0, &m));
        // So does a store into the loop's own code, even to RAM.
        let mut t = confirmed(&m);
        t.restart();
        t.store(0x11, 1, StoreKind::Ram, &m);
        t.step(10, 12, 1, || 0, &m);
        assert!(!t.step(12, 10, 1, || 0, &m));
        // So does a restart that invalidates what it read.
        let mut t = confirmed(&m);
        t.restart();
        t.invalidate(|a| a == 0x2000);
        t.step(10, 12, 1, || 0, &m);
        assert!(!t.step(12, 10, 1, || 0, &m));
    }

    #[test]
    fn stepping_on_from_a_confirmed_head_is_checked_there_not_recorded_again() {
        let m = mem();
        let mut t = confirmed(&m);
        let recorded = t.work();
        // A thousand times round, the owner skipping from the head each
        // time and the processor running the iteration after the skip.
        for _ in 0..1000 {
            t.note_skip(2);
            assert!(!t.recording());
            assert!(!t.step(10, 12, 1, || 0, &m));
            assert!(t.step(12, 10, 1, || 0, &m));
            assert!(t.confirmed().is_some());
        }
        let w = t.work();
        assert_eq!(
            (w.begun, w.recorded, w.confirmed),
            (recorded.begun, recorded.recorded, recorded.confirmed)
        );
        assert_eq!(w.resumed, 1000);
        // A restart in the middle changes nothing either.
        t.step(10, 12, 1, || 0, &m);
        t.restart();
        assert!(t.step(12, 10, 1, || 0, &m));
        assert_eq!(t.work().recorded, recorded.recorded);

        // What it read moves while it spins: the head sees it, and the next
        // iteration is recorded like any candidate's.
        let moved = Mem {
            over: alloc::vec![(0x2000, 9)],
            steady: true,
        };
        t.step(10, 12, 1, || 0, &moved);
        assert!(!t.step(12, 10, 1, || 0, &moved));
        assert!(t.recording());
        assert_eq!(t.work().missed, 1);
        // ... and confirmed afresh if it is a fixed point on the new value.
        t.load(0x2000, true);
        t.loaded(0x2000, 4, &moved);
        t.step(10, 12, 1, || 0, &moved);
        assert!(t.step(12, 10, 1, || 0, &moved));
        assert_eq!(t.work().confirmed, recorded.confirmed + 1);

        // An exception at the head, or on the way round, drops it: the
        // processor is back at the head and nothing is confirmed.
        for at_head in [true, false] {
            let mut t = confirmed(&m);
            if !at_head {
                t.step(10, 12, 1, || 0, &m);
            }
            t.taint();
            assert!(t.confirmed().is_none());
            t.step(12, 10, 1, || 0, &m);
            assert!(t.confirmed().is_none());
            assert_eq!(t.work().resumed, 0);
        }
        // So does a store with an effect of its own.
        let mut t = confirmed(&m);
        t.store(0x4000_0000, 4, StoreKind::Other, &m);
        t.step(10, 12, 1, || 0, &m);
        assert!(!t.step(12, 10, 1, || 0, &m));
        assert_eq!(t.work().resumed, 0);
    }

    #[test]
    fn a_confirmation_nobody_skips_from_is_shelved_for_longer_each_time() {
        let m = mem();
        let mut t = confirmed(&m);
        // Round and round with no skip: found at its head `UNUSED` times,
        // then not looked for until a wait has passed — and then recorded
        // and confirmed like a new candidate, and shelved again for twice
        // as long.
        let mut confirmed_at = alloc::vec::Vec::new();
        for k in 0..2_000u32 {
            t.load(0x2000, true);
            t.loaded(0x2000, 4, &m);
            t.step(10, 12, 1, || 0, &m);
            if t.step(12, 10, 1, || 0, &m) {
                confirmed_at.push(k);
            }
        }
        let w = t.work();
        let unused = u64::from(UNUSED);
        assert!(w.shelved >= 4, "{w:?}");
        assert!(
            (unused * w.shelved..=unused * (w.shelved + 1)).contains(&w.resumed),
            "{w:?}"
        );
        assert!(w.resumed + w.confirmed < 100, "{w:?}");
        assert_eq!(confirmed_at.len() as u64, w.resumed + w.confirmed - 1);
        assert!(t.failures().iter().any(|f| f.1 == Failure::Unused));
        // The gaps between one shelving and the next confirmation grow.
        let gaps: alloc::vec::Vec<u32> = confirmed_at
            .windows(2)
            .map(|p| p[1] - p[0])
            .filter(|g| *g > 1)
            .collect();
        assert!(gaps.windows(2).all(|g| g[1] > g[0]), "{gaps:?}");

        // A skip is a use: the count and the wait start over.
        let mut t = confirmed(&m);
        for _ in 0..100 {
            for _ in 0..UNUSED {
                t.step(10, 12, 1, || 0, &m);
                assert!(t.step(12, 10, 1, || 0, &m));
            }
            t.note_skip(2);
        }
        assert_eq!(t.work().shelved, 0);
    }

    #[test]
    fn a_kept_confirmation_checks_ram_by_the_run_and_by_the_byte_alike() {
        // A memory that answers for runs itself, and gives up on any run
        // crossing 0x2000_0008 — as an address space does at the edge of a
        // mapping.
        struct Split(Mem, bool);
        impl Memory for Split {
            fn value(&self, addr: u64, width: u8) -> Option<u64> {
                self.0.value(addr, width)
            }
            fn steady(&self, addr: u64, width: u8) -> bool {
                self.0.steady(addr, width)
            }
            fn kind(&self, addr: u64, width: u8) -> StoreKind {
                self.0.kind(addr, width)
            }
            fn ram_holds(&self, addr: u64, bytes: &[u8]) -> bool {
                let edge = 0x2000_0008;
                !(self.1 && addr < edge && edge < addr + bytes.len() as u64)
                    && self.0.ram_holds(addr, bytes)
            }
        }
        for split in [false, true] {
            // Twelve bytes of RAM written and put back, across the edge and
            // out of order, then a hole and one more byte.
            let run = |over: alloc::vec::Vec<(u64, u64)>| {
                let was = Split(mem(), split);
                let now = Split(Mem { over, steady: true }, split);
                let mut t: Tracker<u32> = Tracker::new();
                t.set_enabled(true);
                t.step(12, 10, 1, || 0, &was);
                t.store(0x2000_0008, 4, StoreKind::Ram, &was);
                t.store(0x2000_0000, 8, StoreKind::Ram, &was);
                t.store(0x2000_0010, 1, StoreKind::Ram, &was);
                t.step(10, 12, 1, || 0, &was);
                assert!(t.step(12, 10, 1, || 0, &was));
                // Once round, and what does the head find?
                t.step(10, 12, 1, || 0, &now);
                t.step(12, 10, 1, || 0, &now)
            };
            assert!(run(alloc::vec::Vec::new()), "split {split}");
            for at in [
                0x2000_0000,
                0x2000_0007,
                0x2000_0008,
                0x2000_000b,
                0x2000_0010,
            ] {
                assert!(!run(alloc::vec![(at, 0x55)]), "split {split}, {at:#x}");
            }
            // Bytes it never wrote are none of its business.
            assert!(run(alloc::vec![(0x2000_000c, 0x55)]), "split {split}");
        }
    }

    #[test]
    fn a_loop_longer_than_its_budgets_is_not_recorded_at_every_one() {
        // 10 -> 12 -> 14 -> 16 -> 10, restarted every three steps: no
        // recording ever sees the whole iteration.
        let m = mem();
        let mut t: Tracker<u32> = Tracker::new();
        t.set_enabled(true);
        let mut pc = 10u64;
        let rounds = 100_000u64;
        for _ in 0..rounds {
            t.restart();
            for _ in 0..3 {
                let next = if pc == 16 { 10 } else { pc + 2 };
                assert!(!t.step(pc, next, 1, || 0, &m));
                pc = next;
            }
        }
        let w = t.work();
        assert_eq!(w.confirmed, 0);
        // Each cut candidate doubled the wait, up to MAX_BACKOFF steps.
        let steps = 3 * rounds;
        let most = u64::from(MAX_BACKOFF.ilog2()) + steps / u64::from(MAX_BACKOFF) + 2;
        assert!(w.failed <= most, "{w:?}");
        assert!(w.recorded <= 3 * most, "{w:?}");
        assert!(
            t.failures().iter().any(|f| f.1 == Failure::Cut),
            "{:?}",
            t.failures()
        );
    }
}
