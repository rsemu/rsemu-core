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
//! # Across a restart
//!
//! The owner restarts the tracker whenever the world outside the processor
//! may have moved — every scheduler budget, every slice of a hand-stepped
//! core. A confirmation is not thrown away there: it is **resumed**. The
//! tracker kept, with it, the value of every location the confirmed
//! iteration read before writing it. When the processor next reaches the
//! head — having stored only to RAM and plain registers on the way, taken
//! nothing but system calls, within an iteration's length — and its
//! snapshot, every such location's value (and steadiness), and every written
//! location's old value are what they were, the next iteration *is* the
//! confirmed one: the same inputs into the same code. So it is confirmed
//! again without being recorded again.
//!
//! The recording is per-step bookkeeping only while a candidate is being
//! recorded or resumed; otherwise a step pays one branch.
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
    /// What a store of `width` bytes at `addr` would hit now.
    fn kind(&self, addr: u64, width: u8) -> StoreKind;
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
    /// Skips whose confirmation was resumed across a restart rather than
    /// recorded again.
    pub resumed: u64,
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
    /// After a restart, on the way back to the head of the kept confirmation
    /// (`Tracker::kept`), `resume` steps so far.
    Resuming,
}

/// One iteration's record.
#[derive(Debug, Clone)]
struct Record<S> {
    head: u64,
    snap: S,
    steps: Vec<u64>,
    loads: Vec<u64>,
    seen: Vec<Seen>,
    writes: Vec<Restore>,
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
    /// The last confirmation, kept across a restart to be resumed.
    kept: Option<Record<S>>,
    /// Steps taken while resuming.
    resume: usize,
    /// The confirmation the processor sits at was resumed (diagnostics).
    resumed: bool,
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
            retried: 0,
            clean: true,
            unsteady: None,
            skips: 0,
            skipped: 0,
            kinds: Kinds::default(),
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
        self.kept = None;
        self.restart();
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
    pub fn restart(&mut self) {
        self.clear();
        self.wait = 0;
        self.snap = None;
        self.resume = 0;
        self.phase = if self.kept.is_some() {
            Phase::Resuming
        } else {
            Phase::Watching
        };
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

    /// Whether an iteration is being recorded — or is about to be, the
    /// processor stepping on from a confirmed head — so the load hooks have
    /// work to do.
    #[inline]
    #[must_use]
    pub fn recording(&self) -> bool {
        matches!(self.phase, Phase::Recording | Phase::Confirmed)
    }

    /// Whether the store hook has work to do: recording, or resuming.
    #[inline]
    #[must_use]
    pub fn watching_stores(&self) -> bool {
        matches!(
            self.phase,
            Phase::Recording | Phase::Confirmed | Phase::Resuming
        )
    }

    /// A hook fired at a confirmed head: the processor is stepping on past a
    /// confirmation nobody used, and this step is the first of the next
    /// iteration, which is recorded from here — its loads and stores with
    /// the rest.
    #[inline]
    fn wake(&mut self) {
        if self.phase == Phase::Confirmed {
            self.phase = Phase::Recording;
            self.resumed = false;
            self.clear();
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
                self.disqualify(Failure::Taint);
                self.phase = Phase::Watching;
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
            Phase::Confirmed | Phase::Recording => {
                // From a confirmed head, with no hook fired: the processor
                // stepped on past a confirmation nobody used, and the next
                // iteration is recorded from here (`wake`).
                self.wake();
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
            self.phase = Phase::Confirmed;
            self.backoff = MIN_BACKOFF;
            self.retried = 0;
            self.kept = Some(Record {
                head: self.head,
                snap: now,
                steps: self.steps.clone(),
                loads: self.loads.clone(),
                seen: self.seen.clone(),
                writes: self.writes.clone(),
                flags: self.flags,
                code: self.code,
            });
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

    /// Back at the kept head after a restart, in state `now`: if the next
    /// iteration's every input is what the kept one's was, it is the kept
    /// one — confirmed. Else record it afresh from here.
    fn resume_at(&mut self, now: S, mem: &dyn Memory) -> bool {
        let Some(k) = self.kept.take() else {
            self.phase = Phase::Watching;
            return false;
        };
        let same = k.snap == now
            && k.seen.iter().all(|s| {
                mem.steady(s.addr, s.width)
                    && (!s.input || mem.value(s.addr, s.width) == Some(s.value))
            })
            && k.writes.iter().all(|w| {
                let want = if w.register {
                    StoreKind::Register
                } else {
                    StoreKind::Ram
                };
                mem.kind(w.addr, w.width) == want
            })
            && Self::moved(&k.writes, mem).is_none();
        if same {
            self.phase = Phase::Confirmed;
            self.head = k.head;
            self.snap = Some(now);
            self.steps.clone_from(&k.steps);
            self.loads.clone_from(&k.loads);
            self.seen.clone_from(&k.seen);
            self.writes.clone_from(&k.writes);
            self.flags = k.flags;
            self.code = k.code;
            self.clean = true;
            self.cause = None;
            self.resumed = true;
            self.kept = Some(k);
            return true;
        }
        self.retried = 0;
        self.begin(k.head, now);
        false
    }

    fn fail(&mut self) {
        if self.heads.len() < 1024 || self.heads.contains_key(&self.head) {
            *self.heads.entry(self.head).or_default() += 1;
        }
        if let Some(why) = self.cause.take()
            && (self.causes.len() < 4096 || self.causes.contains_key(&(self.head, why)))
        {
            *self.causes.entry((self.head, why)).or_default() += 1;
        }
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
}
