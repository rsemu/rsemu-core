//! Rewind: periodic snapshots plus replay from the nearest one
//! (`ROADMAP.md` §4.5, and phase 9's third gate item).
//!
//! Rewind is not a separate mechanism. It is
//! [`Machine::load`](crate::machine::Machine::load) and
//! [`core::record`](crate::record) used together, and this module is the
//! bookkeeping that makes the pair usable: keep a snapshot every so often,
//! keep the input log, and to reach an earlier instant restore the newest
//! snapshot at or before it and replay forward.
//!
//! ```text
//!   snapshots   S0        S1        S2        S3
//!               │         │         │         │
//!   timeline ───●─────────●─────────●─────────●──────────►  now
//!                              ▲
//!                   rewind_to(t) restores S1 and replays the
//!                   log from S1's instant up to t
//! ```
//!
//! # Cadence is a memory/latency trade and nothing else
//!
//! The snapshot interval decides two numbers and no others: how much memory a
//! session costs (one snapshot per interval), and how long a rewind takes (up
//! to one interval of re-execution). [`DEFAULT_CADENCE`] is one virtual second,
//! which on the boards in this tree is a handful of milliseconds of host time
//! to replay and a snapshot small enough to keep hundreds of. A machine with
//! gigabytes of RAM wants a different answer and will want §4.5's page-indexed
//! incremental encoding first — this module deliberately has no opinion about
//! what is inside a snapshot, only about when one is taken.
//!
//! A snapshot is taken **on a round boundary**, because that is where the
//! machine is a complete architectural state and where inputs are delivered.
//! Taking one mid-round would restore to an instant no input log entry can be
//! aligned against.
//!
//! # The replay cursor is derived, not saved
//!
//! The piece that makes a rewind land where it says it does, and it is
//! deliberately *not* in the snapshot.
//! [`Machine::load`](crate::machine::Machine::load) calls
//! [`Recorder::rewind_to`](crate::record::Recorder::rewind_to), which
//! seeks the log to the restored instant by binary search. A cursor kept in the
//! snapshot would be a second copy of a number the log already implies, and
//! `CLAUDE.md` is explicit that derived state is rebuilt rather than saved; a
//! cursor kept nowhere would restart the recording from the beginning and hand
//! the guest every keystroke of the run a second time. Seeking is the third
//! option, and it is the one that also works for a debugger loading a snapshot
//! with no timeline in sight.
//!
//! Live recordings also remember the first log index of each batch
//! posted after a declined round. Two stops can share a guest frontier.
//! Rewinding between them keeps only the batches received before that
//! stop. This extra timing is local to the session. Exported logs keep
//! the guest frontier, so replay is independent of host scheduling.
//!
//! # What a rewind does to host state that cannot be rewound
//!
//! The interesting half, and it is not solvable — only decidable. Three kinds
//! of host state exist on the other side of the seam, and the timeline treats
//! them differently on purpose:
//!
//! * **Queued input the guest has not consumed yet.** Rewindable, and rewound:
//!   [`Recorder::rewind_to`](crate::record::Recorder::rewind_to) calls
//!   [`InputSink::on_rewind`](crate::record::InputSink::on_rewind) on
//!   every channel so a port drops what it is holding, and the log re-delivers
//!   the same bytes on the way forward. Without this the bytes arrive twice.
//!
//! * **Output the guest has already emitted.** *Not* rewindable, and the
//!   timeline says so rather than pretending: characters printed to a terminal,
//!   bytes written to a socket, samples already in a sound card's ring have
//!   left. A rewound machine will emit them again, and the host sees them
//!   twice. That is the correct behaviour for a debugger — the guest really did
//!   do it twice — and the wrong behaviour for anything that treats the output
//!   as a side effect on the world. A frontend that cares suppresses output
//!   between the rewind target and the point it rewound from; it has the two
//!   instants, and the machine does not have the frontend's policy.
//!
//! * **Host handles: an open file, a socket, a disk image.** Neither rewound
//!   nor rewindable *by this module* — but this used to say "a limitation of
//!   the storage layer that moves when §7.1's cache-flush contract lands", and
//!   half of it has now moved. What replaced it is better than a limitation: a
//!   **policy**, chosen per drive, whose three positions a rewind treats
//!   differently and visibly.
//!
//!   §4.5's atomicity rule is that storage is snapshotted with the machine or
//!   not at all, and the failure it names is a snapshot taken while dirty
//!   blocks are held. That failure is gone: a drive whose medium snapshots by
//!   *reference* flushes it inside its own `save`, so the image on disk is
//!   consistent with the instant a keyframe was taken, and `Machine::flush`
//!   closes the same window at the end of a run. A `qcow2` L2 table that lives
//!   in RAM until `sync` is exactly what that buys.
//!
//!   What a **rewind** does is then decided by the policy and not by this
//!   module:
//!
//!   | policy | a rewind is |
//!   | --- | --- |
//!   | *capture* | **sound**, and it writes — the bytes are inside the keyframe, and the restore puts them back over the medium, host file included |
//!   | *refuse* | **impossible, loudly** — the first [`Timeline::snapshot`] fails, before any history exists to rewind through |
//!   | *reference*, medium read-only | **sound** — the guest could not have changed the image, because every write to it was `BusError::Protected` |
//!   | *reference*, medium writable | **unsound, silently** — the image is outside the snapshot, and the restore checks an identity string rather than the contents |
//!
//!   The table used to have three rows, and splitting the last one is not a
//!   quibble: *reference* is the default for **every** file-backed image, and
//!   `--drive cd0=install.iso,ro` — an installer medium, which is a large share
//!   of the images anyone attaches — is in the row that is fine, because
//!   `dev::blk::Image` refuses a guest write outright when it is read-only
//!   rather than merely declining to persist one. What is left in the unsound
//!   row is a writable image, which
//!   is narrower than "the default", and it is worth saying which one a caller
//!   is in before they reach for *capture*. A caller who does reach for it pays
//!   the capacity per keyframe **and** accepts that a restore rewrites the host
//!   file — `ata.disk`'s load is a `write_at(0, …)` over the whole medium, so
//!   *capture* is sound for the machine at the price of being destructive to
//!   the file. Closing the writable row properly needs copy-on-write overlays —
//!   an image snapshot taken with the machine snapshot — which §7.1 still lists
//!   as outstanding and which is `fstool` work rather than rsemu-on-top work.
//!
//!   The unsound row is one row wide but not one *shape* wide, and the
//!   difference matters to anyone debugging a rewind. For `ata.disk` and
//!   `dev-nvme` the file **is** the storage, so a rewind simply does not move
//!   it: the guest reads the disk of the future. For `dev-flash-cfi` the array
//!   is a RAM copy of the file, and a referencing load calls
//!   `reload_from_medium` — so the rewind actively refills the bank from the
//!   file as it stands *now*, which reaches the same wrong answer by writing
//!   rather than by omitting.
//!
//!   [`Timeline`] cannot check which row a machine is in, and that is
//!   deliberate rather than missing: a `Snapshot` lives behind the
//!   `dev-medium` feature and a timeline is a machine-layer object that links
//!   no device at all. §15's first invariant — no device type in a framework
//!   signature — is the reason, and asking a `Timeline` to know what a disk is
//!   would be a worse trade than the caller checking a policy it chose. What
//!   *does* reach here is the loud case: a `refuse` medium makes
//!   [`Machine::save`](crate::machine::Machine::save) fail, so the first
//!   snapshot refuses and no history is silently unrewindable.
//!
//! # Which machines can be rewound at all
//!
//! Narrower than it looks, and the narrowing is structural rather than a gap.
//! A [`Timeline`] holds a [`Recorder`] and refuses a machine driven by a
//! different one ([`Timeline::run_until`]), so rewind is available exactly
//! where [`Machine::set_recorder`](crate::machine::Machine::set_recorder) is —
//! and that refuses any machine whose threading mode is not
//! [`ThreadingMode::Deterministic`](crate::sched::ThreadingMode::Deterministic).
//! So:
//!
//! * **`deterministic`** — rewindable, whatever the processor count. A
//!   two-processor board is no harder than a one-processor one here, because
//!   the whole machine is one snapshot and one log.
//! * **`parallel`** — not rewindable, and it cannot be: two CPU threads
//!   interleave inside a round in an order no input log records
//!   ([`core::record`](crate::record)). `Machine::save` still works —
//!   `tests/parallel_threading.rs` snapshots under `stop_the_world` — so a
//!   *snapshot* of a parallel machine is a real thing and a *rewind* of one is
//!   not.
//! * **`accel`** — likewise not rewindable, by the same refusal. A KVM board's
//!   chunk is the interpreter's own, byte for byte
//!   (`tests/kvm_smp.rs`), so an accelerated machine snapshots and migrates to
//!   an interpreted one; what it cannot have is a timeline over it.
//!
//! Two further limits worth stating where the reader is:
//!
//! * The keyframes are **in memory and unbounded** until
//!   [`Timeline::forget_before`] is called. [`Timeline::bytes_held`] is the
//!   number to watch; nothing here caps it.
//! * **Nothing that ships reaches this module.** `rsemu run` can record and
//!   replay an input log (`--record-input`, `--replay-input`) but has no
//!   subcommand that writes a snapshot, reads one back, or rewinds; the browser
//!   build has save states (`rsemu_save`/`rsemu_load`, §11.7) and no rewind.
//!   Phase 9's "rewind demo" is a library call today, in neither front end.
//!
//! # Example
//!
//! ```no_run
//! # use std::sync::Arc;
//! # use rsemu_core::clock::GlobalTime;
//! # use rsemu_core::record::Recorder;
//! # use rsemu_core::machine::{Machine, Timeline};
//! # fn demo(machine: &mut Machine) -> rsemu_core::Result<()> {
//! let recorder = Arc::new(Recorder::recording());
//! machine.set_recorder(Arc::clone(&recorder))?;
//!
//! let mut timeline = Timeline::new(recorder, GlobalTime::from_nanos(1_000_000));
//! timeline.run_for(machine, GlobalTime::from_nanos(50_000_000))?;
//!
//! let landed = timeline.rewind_to(machine, GlobalTime::from_nanos(20_000_000))?;
//! assert!(landed <= GlobalTime::from_nanos(20_000_000));
//! # Ok(())
//! # }
//! ```

use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::clock::GlobalTime;
use crate::error::{Error, Result};
use crate::machine::machine::Machine;
use crate::record::Recorder;

/// The default interval between snapshots: one virtual second.
///
/// See the module docs for what the number buys. It is a `GlobalTime` rather
/// than a count of rounds because a round is not a fixed length of virtual
/// time — a quantum interrupted by an event is shorter — and a cadence that
/// drifted with event density would make rewind latency unpredictable for no
/// reason.
pub const DEFAULT_CADENCE: GlobalTime = GlobalTime::from_nanos(1_000_000_000);

/// How many bytes of snapshots a timeline holds before it thins its history.
///
/// A board with a gigabyte of RAM snapshots a gigabyte a second: an unbounded
/// history held tens of gigabytes within a minute of virtual time. Past the
/// budget every other keyframe goes, so the history keeps its reach and loses
/// resolution — a rewind takes longer, and nothing runs out of memory.
pub const DEFAULT_BUDGET: usize = 1 << 30;

/// One snapshot and the instant it was taken at.
#[derive(Debug)]
struct Keyframe {
    at: GlobalTime,
    bytes: Vec<u8>,
}

/// A machine's history: periodic snapshots beside the input log.
///
/// Holds the recorder rather than the machine, so a caller keeps ownership of
/// the machine and can do anything else with it between calls. Every method
/// that needs the machine takes it, which also makes it impossible to point a
/// timeline at a machine other than the one whose recorder it holds without
/// noticing — the shape check on the snapshot catches it.
#[derive(Debug)]
pub struct Timeline {
    recorder: Arc<Recorder>,
    cadence: GlobalTime,
    keyframes: Vec<Keyframe>,
    /// The next instant at or after which a snapshot is due.
    due: GlobalTime,
    /// The most snapshot bytes held before the history is thinned.
    budget: usize,
}

impl Timeline {
    /// A timeline over `recorder`, snapshotting every `cadence` of virtual
    /// time.
    ///
    /// A zero cadence means "snapshot at every round boundary", which is
    /// legitimate for a short deterministic test and ruinous for anything else.
    #[must_use]
    pub fn new(recorder: Arc<Recorder>, cadence: GlobalTime) -> Timeline {
        Timeline {
            recorder,
            cadence,
            keyframes: Vec::new(),
            due: GlobalTime::ZERO,
            budget: DEFAULT_BUDGET,
        }
    }

    /// The same, holding at most `budget` bytes of snapshots (see
    /// [`DEFAULT_BUDGET`]). The newest snapshot is always kept, whatever its
    /// size.
    #[must_use]
    pub fn with_budget(mut self, budget: usize) -> Timeline {
        self.budget = budget;
        self.thin();
        self
    }

    /// Drop every other keyframe, oldest first and never the newest, until
    /// the history fits its budget.
    fn thin(&mut self) {
        while self.bytes_held() > self.budget && self.keyframes.len() > 1 {
            let newest = self.keyframes.len() - 1;
            let mut i = 0;
            self.keyframes.retain(|_| {
                let keep = i % 2 == 0 || i == newest;
                i += 1;
                keep
            });
            if self.keyframes.len() == 2 && self.bytes_held() > self.budget {
                self.keyframes.remove(0);
            }
        }
    }

    /// A timeline at [`DEFAULT_CADENCE`].
    #[must_use]
    pub fn with_default_cadence(recorder: Arc<Recorder>) -> Timeline {
        Timeline::new(recorder, DEFAULT_CADENCE)
    }

    /// The recorder this timeline drives.
    #[must_use]
    pub fn recorder(&self) -> &Arc<Recorder> {
        &self.recorder
    }

    /// The snapshot interval.
    #[must_use]
    pub fn cadence(&self) -> GlobalTime {
        self.cadence
    }

    /// How many snapshots are held.
    #[must_use]
    pub fn keyframes(&self) -> usize {
        self.keyframes.len()
    }

    /// The instants snapshots were taken at, oldest first.
    #[must_use]
    pub fn instants(&self) -> Vec<GlobalTime> {
        self.keyframes.iter().map(|k| k.at).collect()
    }

    /// The total size of the snapshots held, in bytes.
    ///
    /// The number a cadence is chosen against.
    #[must_use]
    pub fn bytes_held(&self) -> usize {
        self.keyframes.iter().map(|k| k.bytes.len()).sum()
    }

    /// Take a snapshot now, whatever the cadence says.
    ///
    /// Call it before the first run so a rewind to the beginning has somewhere
    /// to land; [`Timeline::run_until`] does that for you when the timeline is
    /// empty.
    ///
    /// # Errors
    ///
    /// Whatever [`Machine::save`] reports.
    pub fn snapshot(&mut self, machine: &Machine) -> Result<()> {
        let at = machine.now();
        let bytes = machine.save()?;
        // Replacing rather than appending when the instant repeats: a caller
        // that snapshots twice without running must not grow the history, and a
        // zero cadence would otherwise do exactly that every round.
        match self.keyframes.last_mut() {
            Some(last) if last.at == at => last.bytes = bytes,
            _ => self.keyframes.push(Keyframe { at, bytes }),
        }
        self.thin();
        self.due = at.saturating_add(self.cadence);
        Ok(())
    }

    /// Load an external snapshot and begin a new rewind history there.
    ///
    /// Use this for a debugger or monitor loading a snapshot outside the
    /// current history. A successful load discards every old keyframe,
    /// preserving the recorder, cadence and memory budget. The bytes
    /// become the first keyframe directly. [`Machine::load_with_rollback`]
    /// holds a temporary backup of the current machine during the load,
    /// and positions the recorder only on success.
    ///
    /// # Errors
    ///
    /// A different recorder, or any error from [`Machine::load_with_rollback`]. On
    /// failure the timeline keeps its keyframes and next snapshot time.
    pub fn load_snapshot(&mut self, machine: &mut Machine, bytes: Vec<u8>) -> Result<()> {
        self.check_attached(machine)?;
        machine.load_with_rollback(&bytes)?;
        let at = machine.now();
        self.keyframes.clear();
        self.keyframes.push(Keyframe { at, bytes });
        self.due = at.saturating_add(self.cadence);
        Ok(())
    }

    /// The smallest interval the cadence can actually be honoured at.
    ///
    /// A snapshot is taken between rounds, so a cadence finer than a round is
    /// not a finer cadence — it is a request that cannot be met, and asking for
    /// one must not make the loop stand still. The scheduler's own quantum is
    /// the floor, and a raw unit is the floor of *that* for a machine whose
    /// quantum is degenerate.
    fn step(&self, machine: &Machine) -> GlobalTime {
        let quantum = machine.scheduler().config().quantum;
        self.cadence.max(quantum).max(GlobalTime::from_raw(1))
    }

    /// Run `machine` to `deadline`, taking snapshots on the cadence.
    ///
    /// The run is broken at the cadence points and nowhere else, so the
    /// trajectory is the one
    /// [`Machine::run_until`](crate::machine::Machine::run_until) would have
    /// taken on its own: that call is additive (§11.6), a snapshot is taken
    /// *between* rounds, and a snapshot observes nothing.
    ///
    /// A round that will not fit before the next cadence point is not split —
    /// splitting one is exactly what costs `run_for` its additivity — so a
    /// snapshot can land a round late. The cadence is a budget, not a
    /// guarantee, and saying so here is cheaper than a caller discovering it
    /// from a keyframe list with a gap in it.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if the machine has no recorder or a different one from
    /// this timeline's; otherwise whatever a round or a save reports.
    pub fn run_until(&mut self, machine: &mut Machine, deadline: GlobalTime) -> Result<()> {
        self.check_attached(machine)?;
        if self.keyframes.is_empty() {
            self.snapshot(machine)?;
        }
        let step = self.step(machine);
        while machine.now() < deadline {
            let before = machine.now();
            // Always strictly beyond `before`, so the loop cannot stand still
            // even when the cadence point is already behind us.
            let target = deadline.min(self.due.max(before.saturating_add(step)));
            machine.run_until(target)?;
            if machine.now() <= before {
                if target >= deadline {
                    // The next round would overrun the caller's deadline.
                    // `Machine::run_until` declines it rather than splitting
                    // it, so a run legitimately ends with time left over; the
                    // next call executes it and nothing is lost.
                    break;
                }
                // It would overrun the cadence point instead. Push the point
                // out and take the round: a late snapshot beats a split round.
                self.due = target.saturating_add(step);
                continue;
            }
            if machine.now() >= self.due {
                self.snapshot(machine)?;
            }
        }
        Ok(())
    }

    /// [`Timeline::run_until`], relative to where the machine is now.
    ///
    /// # Errors
    ///
    /// As [`Timeline::run_until`].
    pub fn run_for(&mut self, machine: &mut Machine, span: GlobalTime) -> Result<()> {
        let deadline = machine.now().saturating_add(span);
        self.run_until(machine, deadline)
    }

    /// Rewind to `at`, returning the instant actually reached.
    ///
    /// Restores the newest snapshot at or before `at`, rewinds the recorder to
    /// that snapshot's instant, and replays forward. The instant returned is
    /// the machine's own after the replay, which is at or a little before `at`
    /// for the same reason [`Machine::run_until`](crate::machine::Machine::run_until)
    /// can stop short: a round that would overrun the target is declined rather
    /// than split.
    ///
    /// Both modes replay the logged inputs between the keyframe and
    /// the point reached. In record mode the consumed events stay in the
    /// log, the old future is discarded and recording resumes there.
    /// Replay mode retains the complete log. A plain [`Machine::load`]
    /// without a timeline still truncates a recording at the snapshot.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if there is no snapshot at or before `at` — a rewind
    /// target older than the oldest keyframe cannot be reached and says so —
    /// or if the machine has a different recorder; otherwise whatever the load
    /// or the forward run reports.
    pub fn rewind_to(&mut self, machine: &mut Machine, at: GlobalTime) -> Result<GlobalTime> {
        self.check_attached(machine)?;
        let index = self
            .keyframes
            .partition_point(|k| k.at <= at)
            .checked_sub(1)
            .ok_or_else(|| Error::Config {
                at: machine.name().to_string(),
                message: match self.keyframes.first() {
                    Some(first) => alloc::format!(
                        "cannot rewind to {}: the oldest snapshot is at {}",
                        at.raw(),
                        first.at.raw()
                    ),
                    None => alloc::string::String::from(
                        "cannot rewind: this timeline holds no snapshots",
                    ),
                },
            })?;

        // Machine::load positions the input cursor at the keyframe.
        // Hold on to the old future until we know how much of it was
        // delivered, even if a round ends short of the requested target.
        let recorder = Arc::clone(&self.recorder);
        let keyframe = &self.keyframes[index];
        let restored = keyframe.at;
        let _replay = recorder.replay_history(at);
        machine.load(&keyframe.bytes)?;
        debug_assert_eq!(machine.now(), restored);
        // Everything after the restored keyframe is a future that no longer
        // exists. Keeping it would let a later rewind land on a snapshot of a
        // run that has been replaced.
        self.keyframes.truncate(index + 1);
        self.due = restored.saturating_add(self.cadence);

        if at > restored {
            self.run_until(machine, at)?;
        }
        Ok(machine.now())
    }

    /// Drop every snapshot older than `at`, keeping the one that covers it.
    ///
    /// The bounded-history knob: an interactive session that offers ten seconds
    /// of rewind calls this with `now - 10s` after each run. The keyframe *at
    /// or before* `at` is kept, because dropping it would make `at` itself
    /// unreachable.
    pub fn forget_before(&mut self, at: GlobalTime) {
        let keep = self.keyframes.partition_point(|k| k.at <= at);
        let drop = keep.saturating_sub(1);
        if drop > 0 {
            self.keyframes.drain(..drop);
        }
    }

    /// Refuse a machine that is not driven by this timeline's recorder.
    ///
    /// Cheap and worth it: a timeline pointed at the wrong machine would take
    /// snapshots of one and rewind the input of another, and the failure would
    /// look like a determinism bug rather than a wiring mistake.
    fn check_attached(&self, machine: &Machine) -> Result<()> {
        match machine.recorder() {
            Some(attached) if Arc::ptr_eq(attached, &self.recorder) => Ok(()),
            Some(_) => Err(Error::Config {
                at: machine.name().to_string(),
                message: alloc::string::String::from(
                    "this machine is driven by a different recorder than the timeline holds",
                ),
            }),
            None => Err(Error::Config {
                at: machine.name().to_string(),
                message: alloc::string::String::from(
                    "a timeline needs the machine's recorder attached: call \
                     `Machine::set_recorder` first",
                ),
            }),
        }
    }
}

#[cfg(test)]
mod tests;
