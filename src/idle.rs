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
//!   instruction can read, the cycle counter apart) is the same at the end as
//!   at the start;
//! * every load read a location whose value cannot change *with the passage
//!   of time alone* — RAM and ROM, and device registers that say so
//!   ([`MemOps::steady_read`](crate::core::space::MemOps::steady_read)):
//!   reading them has no side effect, and their value moves only through a
//!   write on the bus, a scheduler event, or a lazily-advanced device's own
//!   event;
//! * every store wrote RAM with the value already there (a `push` of the same
//!   registers to the same stack, a flag set to what it is), so memory is
//!   unchanged;
//! * no exception was taken and nothing else outside the register file moved
//!   (a private-peripheral-bus access, a sleep, a reset all disqualify).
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
//! and whether it was steady, whether every store was idempotent. Back at the
//! head with an unchanged snapshot and a clean record, the loop is
//! **confirmed**. Anything else abandons the candidate and backs off for an
//! exponentially growing number of steps, so loops that do real work — a
//! `memcpy`, a delay counting down a register, a CRC — cost a recorded
//! iteration now and then and nothing more.
//!
//! The recording is per-step bookkeeping only while a candidate is being
//! recorded; otherwise a step pays one branch.
//!
//! # Determinism
//!
//! The tracker is not architectural state: it is not saved, not hashed, and a
//! restore starts it afresh. A skip changes nothing a non-skipping run would
//! not also have produced, which is the whole of its determinism argument —
//! and the property its tests check, by running the same program both ways.

use alloc::vec::Vec;

/// The longest iteration recorded, in instructions. A longer loop is real
/// work, not a wait.
pub const MAX_INSNS: usize = 256;

/// The longest iteration recorded, in loads.
pub const MAX_LOADS: usize = 64;

/// The first back-off after a failed candidate, in steps; it doubles up to
/// [`MAX_BACKOFF`] on each failure and drops back on a confirmation.
const MIN_BACKOFF: u32 = 16;

/// The longest back-off, in steps.
const MAX_BACKOFF: u32 = 1 << 16;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Waiting for a candidate head (after `wait` more steps).
    Watching,
    /// Recording one iteration from `head`.
    Recording,
    /// The last iteration was a fixed point and the processor is at its head.
    Confirmed,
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
    /// Nothing has disqualified the iteration being recorded.
    clean: bool,
    /// Diagnostics: the last load that disqualified a candidate.
    unsteady: Option<u64>,
    /// Diagnostics: skips made and the cycles they covered.
    skips: u64,
    skipped: u64,
    last: Option<(u64, u64, u64, Vec<u64>)>,
    /// Diagnostics: how often each unsteady load address disqualified a
    /// candidate, and each candidate head failed for anything else.
    why: alloc::collections::BTreeMap<u64, u64>,
    heads: alloc::collections::BTreeMap<u64, u64>,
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
            clean: true,
            unsteady: None,
            skips: 0,
            skipped: 0,
            last: None,
            why: alloc::collections::BTreeMap::new(),
            heads: alloc::collections::BTreeMap::new(),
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
        self.restart();
    }

    /// Whether tracking is on.
    #[inline]
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Forget any candidate: the world outside the processor may have moved
    /// (a scheduler round began, the processor was reset or restored).
    pub fn restart(&mut self) {
        self.phase = Phase::Watching;
        self.wait = 0;
        self.snap = None;
        self.steps.clear();
        self.loads.clear();
        self.clean = true;
    }

    /// Whether an iteration is being recorded, so the hooks have work to do.
    #[inline]
    #[must_use]
    pub fn recording(&self) -> bool {
        self.phase == Phase::Recording
    }

    /// The iteration loaded from `addr`; `steady` says whether the location
    /// is one only events change, and the load had no side effect.
    #[inline]
    pub fn load(&mut self, addr: u64, steady: bool) {
        if self.phase != Phase::Recording {
            return;
        }
        if !steady || self.loads.len() >= MAX_LOADS {
            if !steady {
                self.unsteady = Some(addr);
                if self.why.len() < 64 || self.why.contains_key(&addr) {
                    *self.why.entry(addr).or_default() += 1;
                }
            }
            self.clean = false;
            return;
        }
        self.loads.push(addr);
    }

    /// The iteration stored; `idempotent` says it wrote RAM with the value
    /// already there.
    #[inline]
    pub fn store(&mut self, idempotent: bool) {
        if self.phase == Phase::Recording && !idempotent {
            self.clean = false;
        }
    }

    /// Something outside the register file moved, or the processor took an
    /// exception: the iteration is no fixed point.
    #[inline]
    pub fn taint(&mut self) {
        if self.phase != Phase::Watching {
            self.clean = false;
            if self.phase == Phase::Confirmed {
                self.phase = Phase::Watching;
            }
        }
    }

    /// One step has finished. `before` and `after` are the PC around it,
    /// `charged` its cycles, and `snap` builds the state snapshot (called only
    /// when one is needed). Returns whether the processor now sits at the
    /// head of a confirmed idle loop.
    #[inline]
    pub fn step(
        &mut self,
        before: u64,
        after: u64,
        charged: u64,
        snap: impl FnOnce() -> S,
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
                    self.begin(after, snap());
                }
                false
            }
            Phase::Confirmed => {
                // The processor stepped on past a confirmation nobody used:
                // record the next iteration from here.
                self.phase = Phase::Recording;
                self.steps.clear();
                self.loads.clear();
                self.clean = true;
                self.steps.push(charged);
                if after == self.head {
                    return self.close(snap());
                }
                false
            }
            Phase::Recording => {
                self.steps.push(charged);
                if after == self.head {
                    return self.close(snap());
                }
                if self.steps.len() >= MAX_INSNS || !self.clean {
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
        self.last = Some((
            self.head,
            self.steps.iter().sum(),
            cycles,
            self.loads.clone(),
        ));
    }

    /// Diagnostics: the unsteady load addresses that disqualified candidates
    /// and the heads of candidates that failed, with their counts.
    #[must_use]
    pub fn rejections(&self) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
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

    fn begin(&mut self, head: u64, snap: S) {
        self.phase = Phase::Recording;
        self.head = head;
        self.snap = Some(snap);
        self.steps.clear();
        self.loads.clear();
        self.clean = true;
    }

    /// Back at the head: a fixed point, or a fresh start from here.
    fn close(&mut self, now: S) -> bool {
        if self.clean && self.snap.as_ref() == Some(&now) && self.steps.iter().sum::<u64>() > 0 {
            self.phase = Phase::Confirmed;
            self.backoff = MIN_BACKOFF;
            return true;
        }
        if !self.clean {
            self.fail();
            return false;
        }
        // Clean but the registers moved (an induction variable, a counter):
        // one more try from this state, then back off.
        if self.snap.is_some() && self.wait == 0 && self.backoff == MIN_BACKOFF {
            self.backoff = MIN_BACKOFF * 2;
            self.begin(self.head, now);
            return false;
        }
        self.fail();
        false
    }

    fn fail(&mut self) {
        if self.heads.len() < 64 || self.heads.contains_key(&self.head) {
            *self.heads.entry(self.head).or_default() += 1;
        }
        self.phase = Phase::Watching;
        self.wait = self.backoff;
        self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
        self.snap = None;
        self.steps.clear();
        self.loads.clear();
        self.clean = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_point_is_confirmed_on_its_first_repeat() {
        let mut t: Tracker<u32> = Tracker::new();
        t.set_enabled(true);
        // pc 10 -> 12 -> 14 -> back to 10, registers unchanged.
        assert!(!t.step(14, 10, 2, || 7));
        t.load(0x2000, true);
        assert!(!t.step(10, 12, 2, || 7));
        assert!(!t.step(12, 14, 1, || 7));
        assert!(t.step(14, 10, 2, || 7));
        let l = t.confirmed().unwrap();
        assert_eq!(
            (l.head, l.cycles, l.loads.clone()),
            (10, 5, alloc::vec![0x2000])
        );
    }

    #[test]
    fn a_counting_loop_is_never_confirmed() {
        let mut t: Tracker<u32> = Tracker::new();
        t.set_enabled(true);
        let mut r = 0;
        let mut hits = 0;
        for _ in 0..10_000 {
            r += 1;
            if t.step(12, 10, 3, || r) {
                hits += 1;
            }
            t.step(10, 12, 1, || r);
        }
        assert_eq!(hits, 0);
    }

    #[test]
    fn an_unsteady_load_or_a_changing_store_disqualifies() {
        for bad in 0..2 {
            let mut t: Tracker<u32> = Tracker::new();
            t.set_enabled(true);
            t.step(12, 10, 1, || 0);
            if bad == 0 {
                t.load(0x4000_0000, false);
            } else {
                t.store(false);
            }
            assert!(!t.step(10, 12, 1, || 0));
            assert!(!t.step(12, 10, 1, || 0));
            assert!(t.confirmed().is_none());
        }
    }
}
