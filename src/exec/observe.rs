//! Observing the guest's own memory accesses: which bytes an instruction
//! loaded or stored, where, and from which program counter.
//!
//! A core already knows all of that at the moment it makes a data access and
//! throws it away. Three consumers want it kept:
//!
//! * **a store log** — an ordered record of every store into a few armed
//!   ranges, diffed byte for byte against another implementation of the same
//!   code. Same-value stores and the exact width matter, so comparing memory
//!   before and after a step is not a substitute;
//! * **write coverage** — every stored byte, compared afterwards with the
//!   executed addresses to find code that was written and then run. A dirty
//!   *page* finds the page and not the bytes;
//! * **a debugger's read and access watchpoints**, which cannot be polled at
//!   all: a read leaves nothing behind to poll for.
//!
//! One seam serves all three. A consumer hands a core an [`AccessWatch`] — an
//! [`AccessObserver`] to call and a [`WatchSet`] saying which addresses and
//! which [kinds](MemAccessKind) it is called for — through
//! [`ExitingCore::set_access_watch`]. The core then reports each covered
//! access as a [`MemAccess`]. An observer that wants the core to stop answers
//! [`Verdict::Stop`], and the core leaves with
//! [`ExitReason::WATCH`](super::ExitReason::WATCH) once the instruction is
//! complete; one that only records answers [`Verdict::Continue`] and the
//! guest never notices. A watch can also ask to be consulted *before* an
//! access, and stop the core with the access not made: see [Stopping before
//! an access](#stopping-before-an-access).
//!
//! ```
//! use rsemu_core::exec::observe::{AccessKinds, AccessLog, AccessWatch, WatchSet};
//! use rsemu_core::exec::ExitingCore;
//! use std::sync::Arc;
//!
//! fn log_stores_into(core: &dyn ExitingCore, buffer: core::ops::Range<u64>) -> Option<Arc<AccessLog>> {
//!     if !core.observable_accesses().contains(AccessKinds::STORE) {
//!         return None; // this core, or this engine, cannot report stores
//!     }
//!     let log = Arc::new(AccessLog::new());
//!     let mut set = WatchSet::new();
//!     set.watch(AccessKinds::STORE, buffer);
//!     assert!(core.set_access_watch(Some(AccessWatch::new(set, log.clone()))));
//!     Some(log) // run the core, then `log.take()`
//! }
//! ```
//!
//! # What is reported
//!
//! The **data accesses an instruction makes for its operands**, explicit and
//! implicit: a `mov` to memory, both halves of a read-modify-write, a string
//! instruction's elements, the pushes of a `call` and the pops of a `ret`,
//! and the frame an exception pushes when it is delivered inside the guest.
//!
//! **Not** reported, because none of them is the guest program touching
//! memory: instruction fetches; the processor's accesses to its own
//! structures — translation tables and their accessed and dirty bits,
//! descriptor tables, task state; anything a device does by DMA; and anything
//! the host does through the address space, a debugger's reads and the
//! consumer's own syscall emulation included.
//!
//! # The contract a core keeps
//!
//! * **A store is reported once it has happened.** The record is made after
//!   the bytes are in memory, so a store that faults is never reported. An
//!   instruction that stores twice and faults on the second has reported the
//!   first, which is what memory holds; restarted, it stores and reports
//!   again. A load is reported after it has returned its bytes.
//! * **A conditional store that does not write is not a store.** A failed
//!   store-exclusive reports nothing; a compare-and-exchange that does not
//!   match reports its load and no store.
//! * **In program order**, on the thread that runs the core, one core at a
//!   time: the n-th record from a core is the n-th covered access its guest
//!   made. Several cores each keep their own order; a consumer that wants one
//!   global order gives every core the same observer and numbers the records
//!   as they arrive — reproducibly under [`ThreadingMode::Deterministic`].
//! * **[`MemAccess::pc`] is the instruction's address**, with the meaning of
//!   [`Exit::pc`](super::Exit::pc) — where the instruction starts, not where
//!   the core resumes. For an exception frame it is the instruction that was
//!   interrupted or that faulted.
//! * **[`MemAccess::address`] is the address the guest program used** after
//!   everything the architecture adds to it — the *linear* address on x86,
//!   segment base included, and the virtual address elsewhere, with any
//!   ignored top byte as the architecture's own fault address would report
//!   it. [`MemAccess::physical`] is where translation put the first byte,
//!   when the core translated and knows.
//! * **The width is the instruction's.** A sixteen-byte vector store is one
//!   record of sixteen bytes however the core issues it to the bus, and an
//!   access the core splits at a page boundary is still one record. An
//!   instruction that transfers several separate items reports each: one
//!   record per register of a load- or store-pair and of a multiple push,
//!   one per element of a string instruction's every iteration. Only an
//!   access wider than [`MemAccess::MAX_WIDTH`] — a 64-byte cache-line zero,
//!   a 512-byte state save — is cut up, into consecutive records in
//!   ascending address order.
//! * **The bytes are memory's.** [`MemAccess::bytes`] is what was stored or
//!   what was loaded, lowest address first, before any sign extension —
//!   whatever the guest's byte order.
//!
//! # What an engine has to do
//!
//! Every engine reports the same records in the same order as the
//! interpreter, or does not report at all — [`ExitingCore::observable_accesses`]
//! is an engine's place to say which. There are two honest ways to get there:
//!
//! * **Decline.** While a watch is attached the core interprets, the way a
//!   core already does for a debug register or a breakpoint it cannot honour
//!   inside a block. Attaching and detaching throw away translations made
//!   under the other answer.
//! * **Route.** A translating engine keeps its blocks and sends every access
//!   the set could cover through the call that reports it: no inlined fast
//!   path for a page [`WatchSet::hits`] any byte of, for a kind the set
//!   names. This is what the set being *data* — ranges a core can ask about
//!   a page at a time — rather than a predicate behind a virtual call is for.
//!
//! A hardware-accelerated core can do neither and keeps the default: it
//! observes nothing and says so.
//!
//! **When nothing is attached the cost is the question itself** — one test of
//! a field the core already has in hand, on the access path — and a
//! translating engine pays nothing at all, because a block is never built
//! with the report in it.
//!
//! # What an observer may do
//!
//! Record, and return. [`AccessObserver::access`] is called in the middle of
//! an instruction with the core's own state locked: calling back into the
//! core deadlocks, and reaching into the address space from there is an
//! access the guest did not make. A lock the observer takes is a
//! [leaf](crate::sync::LockRank::LEAF). An observer never changes what the
//! guest computes, so a run with one attached is the run without it, and a
//! replayed run reports the records it reported the first time. The same
//! holds for [`AccessObserver::before`], with one thing added: refusing an
//! access stops the guest short of it, and whether the guest then ever
//! makes it is the consumer's decision.
//!
//! The watch is *configuration*, like the [exit mask](super::ExitMask): a
//! reset does not detach it and a snapshot does not carry it, because the
//! consumer that attached it is the one still there afterwards.
//!
//! # Stopping before an access
//!
//! Everything above reports an access that has happened, and
//! [`Verdict::Stop`] from [`AccessObserver::access`] stops the core with the
//! instruction complete — a *trap*, the convention of an x86 data
//! breakpoint. Two consumers need the other convention, the stop taken
//! **in place of** the access with the program counter still on the
//! instruction: a debugger whose client expects an Arm watchpoint, which is
//! reported before the instruction takes effect and stepped over by the
//! client itself; and an embedder that wants to *refuse* an access — a
//! region it write-protects and decides about one access at a time.
//!
//! That is a second, independent set on the same watch, the **before-set**
//! ([`AccessWatch::with_before_set`]), and a second method on the same
//! observer, [`AccessObserver::before`]:
//!
//! ```
//! use rsemu_core::exec::observe::{AccessKinds, AccessLog, AccessWatch, WatchSet};
//! use rsemu_core::exec::{ExitReason, ExitingCore};
//! use rsemu_core::sched::Budget;
//! use std::sync::Arc;
//!
//! /// Run to the first store into `page`, stopping before it is made, and
//! /// then let that one instruction through.
//! fn first_store_into(core: &dyn ExitingCore, page: core::ops::Range<u64>) -> Option<u64> {
//!     if !core.refusable_accesses().contains(AccessKinds::STORE) {
//!         return None; // this core can only say so afterwards
//!     }
//!     let mut before = WatchSet::new();
//!     before.watch(AccessKinds::STORE, page);
//!     // `AccessLog` keeps the default `before`, which refuses everything
//!     // the before-set covers.
//!     let watch = AccessWatch::new(WatchSet::new(), Arc::new(AccessLog::new()));
//!     assert!(core.set_access_watch(Some(watch.with_before_set(before))));
//!     loop {
//!         match core.run_to_exit(Budget::of(1_000_000)).exit {
//!             Some(exit) if exit.reason == ExitReason::WATCH_BEFORE => {
//!                 assert_eq!(core.pc(), exit.pc); // nothing of it has happened
//!                 assert!(core.set_access_pass(true)); // let this one through
//!                 return Some(exit.address);
//!             }
//!             Some(_) => return None,
//!             None => {}
//!         }
//!     }
//! }
//! ```
//!
//! ## The two sets
//!
//! | | the set ([`AccessWatch::set`]) | the before-set ([`AccessWatch::before_set`]) |
//! | --- | --- | --- |
//! | the observer is called | after the access, [`access`](AccessObserver::access) | before it, [`before`](AccessObserver::before) |
//! | with | a [`MemAccess`] | a [`PendingAccess`] — a load has no bytes yet |
//! | [`Verdict::Stop`] means | finish the instruction, then stop | do not make the access; stop now |
//! | the exit | [`WATCH`], core past the instruction | [`WATCH_BEFORE`], core on the instruction |
//! | a core says it can with | [`observable_accesses`] | [`refusable_accesses`] |
//!
//! The choice is per address and per kind, because each set is a
//! [`WatchSet`] of its own, and **both may cover the same access**: it is
//! then offered to `before`, and — if it is let through — made, and reported
//! to `access` like any other. A watch built by [`AccessWatch::new`] has an
//! empty before-set and behaves exactly as it always did.
//!
//! ## What a core does with the before-set
//!
//! * **An access is offered at the moment the core would make it**, and
//!   only if it would: every check the core makes before it moves a byte —
//!   translation, permission, alignment, a segment limit — has passed, and
//!   a conditional store that is not going to write (a failed
//!   store-exclusive, a compare-and-exchange that did not match) is not
//!   offered. An access that faults takes its fault and is never offered.
//!   So [`PendingAccess::physical`] is known where the core translates, and
//!   a store's [`bytes`](PendingAccess::bytes) are the bytes it is about to
//!   write. A load's bytes are not known and the core does not peek: a peek
//!   at a device register is an access the guest did not make.
//! * **The offer is one call per record.** What would be one [`MemAccess`]
//!   is one [`PendingAccess`], with the same instruction address, address,
//!   physical address and width, in the same order. An access wider than
//!   [`MemAccess::MAX_WIDTH`] is offered as its consecutive pieces, in
//!   ascending order, **all of them before any byte of it moves**.
//! * **A refused access is not made, and the instruction is abandoned** as
//!   the core abandons one for a synchronous data fault at that access that
//!   it does not deliver — a data abort, a page fault with
//!   [`FAULT`](super::ExitReason::FAULT) in the mask. The core leaves with
//!   [`WATCH_BEFORE`]; its program counter is **on** the instruction
//!   ([`ExitingCore::pc`] equals [`Exit::pc`](super::Exit::pc)); every
//!   register is as that fault would leave it, which is restartable by the
//!   architecture's own rule — no writeback, no flags, no link register;
//!   and nothing the refused access or any later one of the instruction
//!   would have done has been done. The attempt costs what the core
//!   charges an instruction it abandons for that fault — nothing, on a core
//!   that counts retired instructions — so the core's position in time is
//!   the boundary before the instruction.
//! * **Which access the exit names.** The one that was refused: the first
//!   access of the instruction, in program order, that the before-set
//!   covers and the observer answered [`Verdict::Stop`] for.
//!   [`Exit::address`](super::Exit::address),
//!   [`Exit::access`](super::Exit::access) and
//!   [`Exit::detail`](super::Exit::detail) (its width) describe it, as they
//!   do for [`WATCH`]; the whole [`PendingAccess`] went to the observer.
//! * **Earlier accesses of the same instruction have happened**, exactly as
//!   they have when the instruction faults part way: a pair's first
//!   register is in memory when its second is refused, the load of a
//!   read-modify-write has been made when its store is refused. They were
//!   reported to [`access`](AccessObserver::access) if the set covers them,
//!   and the instruction, restarted, makes and reports them again — the
//!   rule the contract above already has for a fault. A
//!   [`Verdict::Stop`] one of them drew from `access` is dropped, as it is
//!   when the instruction ends in a fault: the `WATCH_BEFORE` exit is the
//!   one the core takes. A **single-access instruction — nearly all of
//!   them — is refused with nothing changed at all.**
//! * **A repeated string instruction is refused an iteration at a time.**
//!   The iterations already made stay made, the count and index registers
//!   say so, and the program counter is on the instruction — the state the
//!   architecture leaves when one iteration faults.
//! * **What cannot be refused is offered anyway, and says so.** The frame an
//!   exception or interrupt pushes as it is delivered inside the guest is
//!   not an instruction the core can abandon. Its accesses are offered with
//!   [`PendingAccess::can_refuse`] `false`; for those `Stop` means *stop as
//!   soon as you can*, the delivery completes, and the exit is an ordinary
//!   [`WATCH`] — after the fact, program counter at the handler. Nothing a
//!   before-set covers goes unseen, and the reason of the exit always says
//!   which convention a particular stop used. A core marks nothing else
//!   this way.
//! * **Determinism.** Whether an access is refused is a function of the
//!   guest's state at that instruction and of what the observer answers,
//!   never of where a budget ended or how a run was cut into calls: the
//!   same run stops before the same instruction, on the same tick, whether
//!   it is taken whole or a tick at a time.
//!
//! ## Letting the instruction through
//!
//! Resumed as it stands, the core offers the same access again and is
//! refused again — having executed nothing, which is the contract and not a
//! hang: every call returns. A consumer that wants the instruction to
//! happen arms a **pass**, [`ExitingCore::set_access_pass`]:
//!
//! * **One unit, the next one.** While a pass is armed the core offers
//!   nothing to [`before`](AccessObserver::before) that can be refused. It
//!   is spent — disarmed by the core — when the core next **retires an
//!   instruction** (or one iteration of a repeated string instruction), and
//!   so covers that instruction's every access and nothing after it. The
//!   next instruction is offered as usual: report, pass, run, and the watch
//!   is armed again without having been touched.
//! * **A delivery that comes first takes it.** If what the core does next is
//!   deliver an interrupt, or the passed instruction raises an exception
//!   that is delivered inside the guest, the pass is spent by that delivery
//!   — whose frame is offered regardless, being unrefusable — and the
//!   instruction, when the handler returns to it, is offered again. A pass
//!   never reaches an instruction it was not armed for.
//! * **An exit that leaves the core on the instruction keeps it.** A fault
//!   that leaves the core (the consumer maps the page and resumes), a
//!   breakpoint, the end of a budget before the instruction ran: nothing
//!   retired, the pass is still armed, and the instruction goes through
//!   when it finally runs.
//! * **Only refusals are suspended.** [`access`](AccessObserver::access) is
//!   called for the passed instruction's accesses as for any other, a
//!   `Stop` from it is honoured, and so is one for an unrefusable access.
//! * **It is the consumer's, and transient.** [`ExitingCore::access_pass`]
//!   says whether one is armed; `set_access_pass(false)` takes it back.
//!   Attaching, replacing or detaching a watch leaves it alone. It is not
//!   guest state — no snapshot carries it — and a reset or a snapshot load
//!   **disarms** it, because the instruction it was armed for is gone.
//!
//! ## A core that cannot stop early
//!
//! [`ExitingCore::refusable_accesses`] is the question, asked as
//! [`observable_accesses`] is and answering for the core *and its engine as
//! configured now*. A core that reports stores after the fact and cannot
//! abandon an instruction says [`AccessKinds::NONE`] — the default, and the
//! answer of every core written before this section — and a consumer then
//! uses the trap convention for it, or none. **The answer is binding on the
//! consumer**: a before-set is armed only for kinds the core named.
//! [`set_access_watch`] refuses a watch whose before-set arms a kind the
//! core cannot refuse, as it refuses one whose set arms a kind it cannot
//! observe; a core older than the before-set does not know to look, which
//! is why the consumer asks first and why
//! [`Machine::attach_access_watch`](crate::machine::Machine::attach_access_watch)
//! asks on its behalf.
//!
//! A core may refuse more than it observes or less: the two answers are
//! independent. An engine has the two honest choices it has for the set —
//! **decline**, interpreting while a before-set is attached, or **route**,
//! sending every access a page of the before-set could cover through the
//! path that offers it — and a translating engine that does neither says
//! `NONE`. Either way the stop is the interpreter's stop, on the
//! interpreter's tick. A hardware-accelerated core keeps the default.
//!
//! When no before-set is attached the cost is the one test the set already
//! costs.
//!
//! # Stopping a core the machine runs
//!
//! Everything above is said of a core its consumer drives itself, through
//! [`ExitingCore::run_to_exit`](super::ExitingCore::run_to_exit), which
//! returns the [`WATCH`](super::ExitReason::WATCH) exit. A core inside a
//! [`Machine`](crate::machine::Machine) is driven by the scheduler through
//! [`Device::run`](crate::device::Device::run), which returns a tick count,
//! and its host holds it as a `dyn Device`. Three defaulted methods on
//! [`Device`](crate::device::Device) carry the seam across —
//! [`access_watch_kinds`](crate::device::Device::access_watch_kinds),
//! [`attach_access_watch`](crate::device::Device::attach_access_watch) and
//! [`take_access_stop`](crate::device::Device::take_access_stop) — and
//! [`Machine::attach_access_watch`](crate::machine::Machine::attach_access_watch)
//! is what a host calls.
//!
//! ## What a CPU crate does
//!
//! A core that already implements the seam on
//! [`ExitingCore`](super::ExitingCore) adds this to its `Device` impl, and
//! nothing to its access path:
//!
//! 1. **Forward the two configuration methods** to the `ExitingCore` ones:
//!    `access_watch_kinds` to
//!    [`observable_accesses`](super::ExitingCore::observable_accesses),
//!    `attach_access_watch` to
//!    [`set_access_watch`](super::ExitingCore::set_access_watch).
//! 2. **Stop inside `Device::run` where `run_to_exit` would have returned.**
//!    The loop behind `run` reaches the same instruction boundary with the
//!    same `WATCH` exit in hand, and until now had nowhere to put it. There,
//!    and only there — on the path that is already cold:
//!    * keep the [`Exit`](super::Exit), replacing one not yet taken;
//!    * call [`TickCursor::end_turn`](crate::sched::TickCursor::end_turn)
//!      with the core's own position after that instruction, on the cursor
//!      [`Device::attach_cursor`](crate::device::Device::attach_cursor)
//!      handed it. This is what closes the scheduling round on the
//!      instruction; a core with no cursor skips it. It takes leaf locks,
//!      as [`TickCursor::stops`](crate::sched::TickCursor::stops) does, so
//!      it is called where that one may be;
//!    * execute nothing more in this call, **whatever `end_turn` answered**:
//!      report the ticks consumed up to and including that instruction,
//!      never more than the budget, and carry an overrun exactly as the
//!      core does when a budget ends inside an instruction.
//! 3. **Hand the exit out once** from `take_access_stop`, clearing it.
//!
//! The stop is not a halt: the next `run` call carries on from the next
//! instruction with no stop pending, and stops again only if an observer
//! asks again. Nothing here is guest state — the kept exit is not saved,
//! and a reset neither detaches the watch nor needs to clear the exit.
//! Exits `run` cannot deliver for other reasons are not this method's
//! business; a `WATCH` is the only one raised without being asked for in
//! the mask.
//!
//! ```text
//! // Inside the loop behind `Device::run`; `used` counts this call's ticks.
//! let (ticks, exit) = self.step(allowance - used);
//! used += ticks;
//! if let Some(exit) = exit.filter(|exit| exit.reason == ExitReason::WATCH) {
//!     self.access_stop = Some(exit);                 // for take_access_stop
//!     if let Some(cursor) = &self.cursor {
//!         let _ = cursor.end_turn(self.position());  // close the round here
//!     }
//!     break;                                         // and execute no more
//! }
//! ```
//!
//! ### Stopping before, inside `Device::run`
//!
//! A core that can refuse adds three more forwards —
//! [`access_refuse_kinds`](crate::device::Device::access_refuse_kinds) to
//! [`refusable_accesses`](super::ExitingCore::refusable_accesses),
//! [`arm_access_pass`](crate::device::Device::arm_access_pass) to
//! [`set_access_pass`](super::ExitingCore::set_access_pass) — and treats a
//! [`WATCH_BEFORE`] exit in the same place and the same way as a `WATCH`
//! one, with the one difference the convention makes: **the turn ends on
//! the boundary before the instruction**, which is where the core stands.
//! It keeps the exit for `take_access_stop`, calls
//! [`TickCursor::end_turn_before`](crate::sched::TickCursor::end_turn_before)
//! — not `end_turn`, which cannot end a turn that consumed nothing — with
//! its position there, executes nothing more, and reports the ticks
//! consumed up to, and not including, that instruction: zero, when it was
//! the first of the call.
//!
//! ```text
//! if let Some(exit) = exit.filter(|exit| exit.reason.is_access_stop()) {
//!     self.access_stop = Some(exit);                 // for take_access_stop
//!     if let Some(cursor) = &self.cursor {
//!         let _ = if exit.reason == ExitReason::WATCH_BEFORE {
//!             cursor.end_turn_before(self.position()) // on the instruction
//!         } else {
//!             cursor.end_turn(self.position())        // past it
//!         };
//!     }
//!     break;
//! }
//! ```
//!
//! [`Device::reset`](crate::device::Device::reset) and
//! [`Device::load`](crate::device::Device::load) disarm the pass; neither
//! touches the watch.
//!
//! ## What a machine-level host does
//!
//! ```
//! use rsemu_core::clock::GlobalTime;
//! use rsemu_core::exec::observe::{AccessKinds, AccessObserver, AccessWatch, WatchSet};
//! use rsemu_core::machine::{AccessStop, Machine};
//! use std::sync::Arc;
//!
//! /// Arm a write watchpoint on `range` of every processor that can
//! /// report stores. `observer` answers `Verdict::Stop` for the accesses
//! /// it wants the machine to stop on.
//! fn arm(machine: &mut Machine, observer: Arc<dyn AccessObserver>, range: core::ops::Range<u64>) {
//!     let mut set = WatchSet::new();
//!     set.watch(AccessKinds::STORE, range);
//!     for index in 0..machine.devices().len() {
//!         let device = machine.devices()[index].device();
//!         if device.access_watch_kinds().contains(set.kinds()) {
//!             let watch = AccessWatch::new(set.clone(), observer.clone());
//!             assert!(machine.attach_access_watch(index, Some(watch)));
//!         }
//!     }
//! }
//!
//! /// Run to `deadline`, or to the first watchpoint.
//! fn resume(machine: &mut Machine, deadline: GlobalTime) -> rsemu_core::Result<Vec<AccessStop>> {
//!     machine.run_until(deadline)?; // returns early when a core stopped
//!     Ok(machine.take_access_stops())
//! }
//! ```
//!
//! Each [`AccessStop`](crate::machine::AccessStop) names the device and
//! carries its exit: the instruction's address and length, the address,
//! direction and width of the first access the observer stopped on. The
//! bytes went to the observer, which is the host's own and can keep the
//! whole [`MemAccess`]. The processor's program counter is past the
//! instruction, so a debugger reports the stop and resumes with no step
//! over. To change the armed ranges, attach again; to disarm, attach `None`.
//! [`Machine::attach_access_watch`](crate::machine::Machine::attach_access_watch)
//! says precisely where the rest of the machine stands when the call
//! returns.
//!
//! ### With a before-set
//!
//! A host that wants the stop taken before the access asks
//! [`Device::access_refuse_kinds`](crate::device::Device::access_refuse_kinds)
//! per processor, arms the before-set where the answer allows and the set
//! where it does not, and reads the convention of each stop off the stop
//! itself — [`AccessStop::is_before`](crate::machine::AccessStop::is_before):
//!
//! ```
//! use rsemu_core::clock::GlobalTime;
//! use rsemu_core::machine::Machine;
//!
//! /// Resume after stops were reported: let every processor that was
//! /// stopped *before* its access make it, then run on.
//! fn resume_past(
//!     machine: &mut Machine,
//!     reported: &[rsemu_core::machine::AccessStop],
//!     deadline: GlobalTime,
//! ) -> rsemu_core::Result<()> {
//!     for stop in reported.iter().filter(|stop| stop.is_before()) {
//!         // One instruction of that processor goes through unrefused;
//!         // the watch itself is not touched and is armed again after it.
//!         assert!(machine.pass_access_stop(stop.device, true));
//!     }
//!     machine.run_until(deadline) // or one `step_until`, for a client's step
//! }
//! ```
//!
//! A processor stopped before its access stands on the boundary **before**
//! the instruction, with virtual time and the rest of the machine where
//! [`Machine::attach_access_watch`](crate::machine::Machine::attach_access_watch)
//! says they are for a stop — that instant, under a deterministic round.
//! The run call that returns for it may have moved nothing at all, when the
//! refused instruction was the next one; that is a return, not a stall.
//!
//! [`ExitingCore::set_access_watch`]: super::ExitingCore::set_access_watch
//! [`ExitingCore::refusable_accesses`]: super::ExitingCore::refusable_accesses
//! [`ExitingCore::set_access_pass`]: super::ExitingCore::set_access_pass
//! [`ExitingCore::access_pass`]: super::ExitingCore::access_pass
//! [`ExitingCore::pc`]: super::ExitingCore::pc
//! [`observable_accesses`]: super::ExitingCore::observable_accesses
//! [`refusable_accesses`]: super::ExitingCore::refusable_accesses
//! [`set_access_watch`]: super::ExitingCore::set_access_watch
//! [`WATCH`]: super::ExitReason::WATCH
//! [`WATCH_BEFORE`]: super::ExitReason::WATCH_BEFORE
//! [`ExitingCore::observable_accesses`]: super::ExitingCore::observable_accesses
//! [`ThreadingMode::Deterministic`]: crate::sched::ThreadingMode::Deterministic

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{Bound, RangeBounds, RangeInclusive};

use super::Access;
use crate::sync::Mutex;

/// Whether an observed access read memory or wrote it.
///
/// A real enum, for [`Access`]'s reason: the list is closed and a consumer
/// branches on it. It is not [`Access`] itself because that one also says
/// *fetch* and *nothing*, and neither is ever observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemAccessKind {
    /// The instruction read these bytes.
    Load,
    /// The instruction wrote these bytes.
    Store,
}

impl MemAccessKind {
    /// Whether this access modified memory.
    #[must_use]
    pub const fn is_store(self) -> bool {
        matches!(self, MemAccessKind::Store)
    }

    /// The same thing as an [`Exit`](super::Exit) says it: [`Access::Read`]
    /// or [`Access::Write`].
    #[must_use]
    pub const fn access(self) -> Access {
        match self {
            MemAccessKind::Load => Access::Read,
            MemAccessKind::Store => Access::Write,
        }
    }
}

/// A set of [`MemAccessKind`]s: what a watch is armed for, and what a core is
/// able to report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct AccessKinds(u8);

impl AccessKinds {
    /// Neither. What a core that observes nothing reports. The default.
    pub const NONE: AccessKinds = AccessKinds(0);
    /// Loads only.
    pub const LOAD: AccessKinds = AccessKinds(1);
    /// Stores only.
    pub const STORE: AccessKinds = AccessKinds(2);
    /// Loads and stores.
    pub const ALL: AccessKinds = AccessKinds(3);

    /// The set holding exactly `kind`.
    #[must_use]
    pub const fn of(kind: MemAccessKind) -> AccessKinds {
        match kind {
            MemAccessKind::Load => AccessKinds::LOAD,
            MemAccessKind::Store => AccessKinds::STORE,
        }
    }

    /// Both sets together.
    #[must_use]
    pub const fn union(self, other: AccessKinds) -> AccessKinds {
        AccessKinds(self.0 | other.0)
    }

    /// Whether every kind in `other` is in this set. Everything contains
    /// [`NONE`](AccessKinds::NONE).
    #[must_use]
    pub const fn contains(self, other: AccessKinds) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether `kind` is in this set.
    #[must_use]
    pub const fn has(self, kind: MemAccessKind) -> bool {
        self.0 & AccessKinds::of(kind).0 != 0
    }

    /// Whether the set is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl core::ops::BitOr for AccessKinds {
    type Output = AccessKinds;

    fn bitor(self, other: AccessKinds) -> AccessKinds {
        self.union(other)
    }
}

impl From<MemAccessKind> for AccessKinds {
    fn from(kind: MemAccessKind) -> AccessKinds {
        AccessKinds::of(kind)
    }
}

/// One data access the guest made: what a core hands an [`AccessObserver`].
///
/// Plain data — `Copy`, no allocation, no lifetime — so a log of them is a
/// `Vec` and nothing more. The module docs say exactly what each part means
/// and when a core makes one.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemAccess {
    kind: MemAccessKind,
    width: u8,
    pc: u64,
    address: u64,
    physical: Option<u64>,
    bytes: [u8; MemAccess::MAX_WIDTH],
}

impl MemAccess {
    /// The widest access one record carries, in bytes: a 256-bit vector.
    /// A core cuts anything wider into consecutive records.
    pub const MAX_WIDTH: usize = 32;

    /// A record of `bytes` loaded from or stored at `address` by the
    /// instruction at `pc`, lowest address first.
    ///
    /// `bytes` is one to [`MAX_WIDTH`](MemAccess::MAX_WIDTH) bytes. More is a
    /// core's bug — it was meant to split the access — and the record keeps
    /// the first `MAX_WIDTH` of them.
    #[must_use]
    #[inline]
    pub fn new(kind: MemAccessKind, pc: u64, address: u64, bytes: &[u8]) -> MemAccess {
        debug_assert!(
            !bytes.is_empty() && bytes.len() <= MemAccess::MAX_WIDTH,
            "an observed access is 1..={} bytes, not {}",
            MemAccess::MAX_WIDTH,
            bytes.len()
        );
        let width = if bytes.len() > MemAccess::MAX_WIDTH {
            MemAccess::MAX_WIDTH
        } else {
            bytes.len()
        };
        let mut held = [0u8; MemAccess::MAX_WIDTH];
        held[..width].copy_from_slice(&bytes[..width]);
        MemAccess {
            kind,
            width: width as u8,
            pc,
            address,
            physical: None,
            bytes: held,
        }
    }

    /// A record of an access of up to eight bytes whose value a core holds
    /// as an integer of a **little-endian** guest: the low `width` bytes of
    /// `value`, least significant at `address`.
    ///
    /// A big-endian core hands [`new`](MemAccess::new) the bytes in memory
    /// order instead. `width` above eight is a core's bug and is held to
    /// eight.
    #[must_use]
    #[inline]
    pub fn scalar(kind: MemAccessKind, pc: u64, address: u64, width: u8, value: u64) -> MemAccess {
        debug_assert!(
            (1..=8).contains(&width),
            "a scalar access is 1..=8 bytes, not {width}"
        );
        let width = if width > 8 { 8 } else { width };
        let mut held = [0u8; MemAccess::MAX_WIDTH];
        let value = value.to_le_bytes();
        held[..width as usize].copy_from_slice(&value[..width as usize]);
        MemAccess {
            kind,
            width,
            pc,
            address,
            physical: None,
            bytes: held,
        }
    }

    /// The same record carrying the physical address of its first byte.
    #[must_use]
    #[inline]
    pub const fn with_physical(mut self, physical: u64) -> MemAccess {
        self.physical = Some(physical);
        self
    }

    /// Whether the guest loaded or stored.
    #[must_use]
    pub const fn kind(&self) -> MemAccessKind {
        self.kind
    }

    /// Whether this is a store.
    #[must_use]
    pub const fn is_store(&self) -> bool {
        self.kind.is_store()
    }

    /// The address of the instruction that made the access — the meaning
    /// [`Exit::pc`](super::Exit::pc) has.
    #[must_use]
    pub const fn pc(&self) -> u64 {
        self.pc
    }

    /// The address of the first byte, as the guest program addressed it:
    /// virtual, and on x86 linear. What a [`WatchSet`] is matched against.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// The physical address of the first byte, where the core translated the
    /// access and knows it.
    ///
    /// `None` is "not reported", never "the same": a core with no
    /// translation in force may say `Some(address)` or nothing. The later
    /// bytes of an access that crosses a page are wherever *their* page is,
    /// which this does not say.
    #[must_use]
    pub const fn physical(&self) -> Option<u64> {
        self.physical
    }

    /// How many bytes, `1..=`[`MAX_WIDTH`](MemAccess::MAX_WIDTH).
    #[must_use]
    pub const fn width(&self) -> u8 {
        self.width
    }

    /// The bytes loaded or stored, lowest address first:
    /// [`width`](MemAccess::width) of them.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.width as usize]
    }

    /// The bytes as a little-endian integer, for an access of at most eight
    /// bytes; `None` for a wider one.
    #[must_use]
    pub fn value(&self) -> Option<u64> {
        if self.width > 8 {
            return None;
        }
        let mut le = [0u8; 8];
        le.copy_from_slice(&self.bytes[..8]);
        Some(u64::from_le_bytes(le))
    }

    /// The bytes as a little-endian integer, for an access of at most
    /// sixteen bytes; `None` for a wider one.
    #[must_use]
    pub fn value_wide(&self) -> Option<u128> {
        if self.width > 16 {
            return None;
        }
        let mut le = [0u8; 16];
        le.copy_from_slice(&self.bytes[..16]);
        Some(u128::from_le_bytes(le))
    }
}

impl fmt::Debug for MemAccess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // By hand, so a log prints addresses in hexadecimal and only the
        // bytes the access had.
        let mut out = f.debug_struct("MemAccess");
        out.field("kind", &self.kind)
            .field("pc", &format_args!("{:#x}", self.pc))
            .field("address", &format_args!("{:#x}", self.address));
        if let Some(physical) = self.physical {
            out.field("physical", &format_args!("{physical:#x}"));
        }
        out.field("bytes", &format_args!("{:02x?}", self.bytes()))
            .finish()
    }
}

/// One data access the guest is **about to** make: what a core hands
/// [`AccessObserver::before`] for an access the
/// [before-set](AccessWatch::before_set) covers.
///
/// A [`MemAccess`] that has not happened yet, and it says the same things
/// the record will — the instruction, the address, the physical address,
/// the width — with one difference: **a load has no bytes**, because
/// nothing has been read. A store carries the bytes it is going to write.
///
/// Plain data, like the record. The [module
/// docs](self#stopping-before-an-access) say when a core makes one and
/// what refusing it does.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PendingAccess {
    /// The record this access becomes, its bytes zero for a load.
    access: MemAccess,
    refusable: bool,
}

impl PendingAccess {
    /// A load of `width` bytes at `address` that the instruction at `pc` is
    /// about to make.
    ///
    /// `width` is one to [`MemAccess::MAX_WIDTH`]; a core offers anything
    /// wider as consecutive pieces, as it reports it. Outside that range is
    /// a core's bug and is held to it.
    #[must_use]
    #[inline]
    pub fn load(pc: u64, address: u64, width: u8) -> PendingAccess {
        debug_assert!(
            width >= 1 && width as usize <= MemAccess::MAX_WIDTH,
            "a pending load is 1..={} bytes, not {width}",
            MemAccess::MAX_WIDTH
        );
        let width = width.clamp(1, MemAccess::MAX_WIDTH as u8);
        PendingAccess {
            access: MemAccess {
                kind: MemAccessKind::Load,
                width,
                pc,
                address,
                physical: None,
                bytes: [0; MemAccess::MAX_WIDTH],
            },
            refusable: true,
        }
    }

    /// A store of `bytes` at `address`, lowest address first, that the
    /// instruction at `pc` is about to make — [`MemAccess::new`]'s
    /// arguments, and its rule for the length.
    #[must_use]
    #[inline]
    pub fn store(pc: u64, address: u64, bytes: &[u8]) -> PendingAccess {
        PendingAccess {
            access: MemAccess::new(MemAccessKind::Store, pc, address, bytes),
            refusable: true,
        }
    }

    /// A store of up to eight bytes whose value a **little-endian** core
    /// holds as an integer — [`MemAccess::scalar`]'s arguments.
    #[must_use]
    #[inline]
    pub fn store_scalar(pc: u64, address: u64, width: u8, value: u64) -> PendingAccess {
        PendingAccess {
            access: MemAccess::scalar(MemAccessKind::Store, pc, address, width, value),
            refusable: true,
        }
    }

    /// The access `record` describes, before it is made: for a core that
    /// builds the record of a store first. A load's bytes are dropped —
    /// a pending load has none.
    #[must_use]
    #[inline]
    pub fn of(record: &MemAccess) -> PendingAccess {
        let mut access = *record;
        if !access.kind.is_store() {
            access.bytes = [0; MemAccess::MAX_WIDTH];
        }
        PendingAccess {
            access,
            refusable: true,
        }
    }

    /// The same access carrying the physical address of its first byte.
    #[must_use]
    #[inline]
    pub const fn with_physical(mut self, physical: u64) -> PendingAccess {
        self.access.physical = Some(physical);
        self
    }

    /// The same access marked as one the core **cannot refuse**: part of
    /// the frame an exception or interrupt pushes as it is delivered. See
    /// [`can_refuse`](PendingAccess::can_refuse).
    #[must_use]
    #[inline]
    pub const fn unrefusable(mut self) -> PendingAccess {
        self.refusable = false;
        self
    }

    /// Whether the guest is about to load or to store.
    #[must_use]
    pub const fn kind(&self) -> MemAccessKind {
        self.access.kind
    }

    /// Whether this is a store.
    #[must_use]
    pub const fn is_store(&self) -> bool {
        self.access.kind.is_store()
    }

    /// The address of the instruction about to make the access —
    /// [`MemAccess::pc`]'s meaning.
    #[must_use]
    pub const fn pc(&self) -> u64 {
        self.access.pc
    }

    /// The address of the first byte, as the guest program addresses it —
    /// [`MemAccess::address`]'s meaning, and what the before-set is matched
    /// against.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.access.address
    }

    /// The physical address of the first byte, where the core translated
    /// and knows — [`MemAccess::physical`]'s meaning.
    #[must_use]
    pub const fn physical(&self) -> Option<u64> {
        self.access.physical
    }

    /// How many bytes, `1..=`[`MemAccess::MAX_WIDTH`].
    #[must_use]
    pub const fn width(&self) -> u8 {
        self.access.width
    }

    /// The bytes a store is about to write, lowest address first; `None`
    /// for a load, whose bytes nobody has read yet.
    #[must_use]
    pub fn bytes(&self) -> Option<&[u8]> {
        self.is_store().then(|| self.access.bytes())
    }

    /// A store's bytes as a little-endian integer, for one of at most eight
    /// bytes; `None` for a wider one and for a load.
    #[must_use]
    pub fn value(&self) -> Option<u64> {
        if self.is_store() {
            self.access.value()
        } else {
            None
        }
    }

    /// Whether [`Verdict::Stop`] refuses this access.
    ///
    /// `true` for everything an instruction does. `false` for an access
    /// the core cannot abandon its work for — the frame an exception or
    /// interrupt pushes as it is delivered. Such an access is going to
    /// happen whatever the observer answers; `Stop` then stops the core
    /// once the delivery is complete, with
    /// [`ExitReason::WATCH`](super::ExitReason::WATCH), exactly as a `Stop`
    /// from [`AccessObserver::access`] for the same access would.
    #[must_use]
    pub const fn can_refuse(&self) -> bool {
        self.refusable
    }

    /// The record of this access once it has been made: itself, for a
    /// store; for a load, with the `bytes` that were read (as
    /// [`MemAccess::new`] takes them).
    #[must_use]
    pub fn made(&self, loaded: &[u8]) -> MemAccess {
        if self.is_store() {
            return self.access;
        }
        let mut record = MemAccess::new(
            MemAccessKind::Load,
            self.access.pc,
            self.access.address,
            loaded,
        );
        record.physical = self.access.physical;
        record
    }
}

impl fmt::Debug for PendingAccess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = f.debug_struct("PendingAccess");
        out.field("kind", &self.access.kind)
            .field("pc", &format_args!("{:#x}", self.access.pc))
            .field("address", &format_args!("{:#x}", self.access.address));
        if let Some(physical) = self.access.physical {
            out.field("physical", &format_args!("{physical:#x}"));
        }
        match self.bytes() {
            Some(bytes) => out.field("bytes", &format_args!("{bytes:02x?}")),
            None => out.field("width", &self.access.width),
        };
        if !self.refusable {
            out.field("can_refuse", &false);
        }
        out.finish()
    }
}

/// What an observer wants the core to do about an access it was shown.
///
/// The same two answers serve both of an observer's methods, and
/// [`Stop`](Verdict::Stop) means what the method it is returned from says:
/// from [`AccessObserver::access`], stop once the instruction is complete;
/// from [`AccessObserver::before`], do not make the access and stop now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verdict {
    /// Carry on. The guest never notices it was observed.
    #[default]
    Continue,
    /// Stop.
    ///
    /// **From [`AccessObserver::access`]:** stop when this instruction is
    /// complete, with [`ExitReason::WATCH`](super::ExitReason::WATCH).
    ///
    /// The instruction is not undone and not cut short: its remaining
    /// accesses happen and are reported. If it ends some other way — a fault,
    /// a syscall — that exit is the one the core takes and this request is
    /// dropped; the observer has already seen the access either way.
    ///
    /// **From [`AccessObserver::before`]:** refuse the access. It is not
    /// made, the instruction is abandoned with the program counter on it,
    /// and the core leaves with
    /// [`ExitReason::WATCH_BEFORE`](super::ExitReason::WATCH_BEFORE) — or,
    /// for an access that [cannot be refused](PendingAccess::can_refuse),
    /// carries on to the end of the delivery and leaves with `WATCH`. The
    /// [module docs](self#stopping-before-an-access) have the whole of it.
    Stop,
}

impl Verdict {
    /// Whether the core should stop.
    #[must_use]
    pub const fn is_stop(self) -> bool {
        matches!(self, Verdict::Stop)
    }

    /// [`Stop`](Verdict::Stop) if either says so.
    #[must_use]
    pub const fn or(self, other: Verdict) -> Verdict {
        if self.is_stop() { self } else { other }
    }
}

/// Something that is shown the guest's memory accesses as a core makes them.
///
/// `Send + Sync + Debug` with a `&self` method, like every other shared
/// object on this surface: one observer may be attached to several cores and
/// called from each core's thread. The module docs say what it may and may
/// not do from inside the call.
pub trait AccessObserver: Send + Sync + fmt::Debug {
    /// The guest made `access`. Called after the access has happened, for
    /// every access the [`WatchSet`] it was attached with covers.
    fn access(&self, access: &MemAccess) -> Verdict;

    /// The guest is about to make `access`. Called before it happens, for
    /// every access the watch's [before-set](AccessWatch::before_set)
    /// covers — never, for a watch that has none.
    ///
    /// [`Verdict::Stop`] refuses the access: it is not made and the core
    /// stops on the instruction
    /// ([`ExitReason::WATCH_BEFORE`](super::ExitReason::WATCH_BEFORE)).
    /// [`Verdict::Continue`] lets it happen, after which it is reported to
    /// [`access`](AccessObserver::access) if the set covers it too. The
    /// [module docs](self#stopping-before-an-access) are the contract.
    ///
    /// **The default refuses everything it is asked about**, so arming a
    /// before-set is by itself the request to stop before those accesses
    /// and an observer written for [`access`](AccessObserver::access)
    /// alone — an [`AccessLog`] — serves. Override it to decide access by
    /// access: by the value a store is about to write, by the instruction,
    /// by a count.
    fn before(&self, access: &PendingAccess) -> Verdict {
        let _ = access;
        Verdict::Stop
    }
}

/// The inclusive form of a range argument, or `None` for an empty one.
fn bounds(range: impl RangeBounds<u64>) -> Option<(u64, u64)> {
    let first = match range.start_bound() {
        Bound::Included(&first) => first,
        Bound::Excluded(&before) => before.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let last = match range.end_bound() {
        Bound::Included(&last) => last,
        Bound::Excluded(&end) => end.checked_sub(1)?,
        Bound::Unbounded => u64::MAX,
    };
    (first <= last).then_some((first, last))
}

/// Inclusive address ranges: sorted, disjoint, and merged where they touch.
#[derive(Clone, PartialEq, Eq, Default)]
struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    fn insert(&mut self, mut first: u64, mut last: u64) {
        // Everything from the first range that reaches `first - 1` to the
        // last one that starts by `last + 1` becomes one range.
        let from = self.0.partition_point(|r| r.1 < first.saturating_sub(1));
        let to = self.0.partition_point(|r| r.0 <= last.saturating_add(1));
        if from < to {
            first = first.min(self.0[from].0);
            last = last.max(self.0[to - 1].1);
        }
        self.0.splice(from..to, [(first, last)]);
    }

    fn remove(&mut self, first: u64, last: u64) {
        let from = self.0.partition_point(|r| r.1 < first);
        let to = self.0.partition_point(|r| r.0 <= last);
        if from >= to {
            return;
        }
        // What sticks out either side of the hole stays.
        let below = (self.0[from].0 < first).then(|| (self.0[from].0, first - 1));
        let above = (self.0[to - 1].1 > last).then(|| (last + 1, self.0[to - 1].1));
        self.0.splice(from..to, below.into_iter().chain(above));
    }

    #[inline]
    fn overlaps(&self, first: u64, last: u64) -> bool {
        let at = self.0.partition_point(|r| r.1 < first);
        self.0.get(at).is_some_and(|r| r.0 <= last)
    }
}

/// Which addresses a watch is armed on, for loads and for stores separately.
///
/// The filter between a core and its observer, and deliberately *data*
/// rather than a predicate: a core can ask it about an access before
/// building a record, and a translating engine can ask it about a whole page
/// before deciding whether that page keeps its inlined fast path.
///
/// Addresses are the ones [`MemAccess::address`] reports — virtual, linear
/// on x86 — and an access is covered when **any** of its bytes is in an
/// armed range. An empty set covers nothing.
///
/// A set is a value: to change what a running core watches, build the new
/// set and attach it ([`ExitingCore::set_access_watch`]), which is also
/// where an engine learns that its translations are stale.
///
/// [`ExitingCore::set_access_watch`]: super::ExitingCore::set_access_watch
#[derive(Clone, PartialEq, Eq, Default)]
pub struct WatchSet {
    loads: Ranges,
    stores: Ranges,
}

impl WatchSet {
    /// A set with nothing armed.
    #[must_use]
    pub const fn new() -> WatchSet {
        WatchSet {
            loads: Ranges(Vec::new()),
            stores: Ranges(Vec::new()),
        }
    }

    /// A set with the whole address space armed for `kinds`: what always-on
    /// coverage attaches.
    #[must_use]
    pub fn everything(kinds: AccessKinds) -> WatchSet {
        let mut set = WatchSet::new();
        set.watch(kinds, ..);
        set
    }

    /// Arm `range` for `kinds`. Any range form works — `a..b`, `a..=b`, `..`;
    /// an empty one arms nothing. Arming what is already armed changes
    /// nothing.
    pub fn watch(&mut self, kinds: AccessKinds, range: impl RangeBounds<u64>) {
        let Some((first, last)) = bounds(range) else {
            return;
        };
        if kinds.has(MemAccessKind::Load) {
            self.loads.insert(first, last);
        }
        if kinds.has(MemAccessKind::Store) {
            self.stores.insert(first, last);
        }
    }

    /// Disarm `range` for `kinds`: exactly those addresses, whatever ranges
    /// they were armed as. Disarming the middle of an armed range leaves both
    /// ends armed.
    pub fn unwatch(&mut self, kinds: AccessKinds, range: impl RangeBounds<u64>) {
        let Some((first, last)) = bounds(range) else {
            return;
        };
        if kinds.has(MemAccessKind::Load) {
            self.loads.remove(first, last);
        }
        if kinds.has(MemAccessKind::Store) {
            self.stores.remove(first, last);
        }
    }

    /// Disarm everything.
    pub fn clear(&mut self) {
        self.loads.0.clear();
        self.stores.0.clear();
    }

    /// Whether nothing is armed. A core treats an attached watch with an
    /// empty set as no watch at all.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.loads.0.is_empty() && self.stores.0.is_empty()
    }

    /// The kinds with at least one address armed. A core that is only asked
    /// about stores keeps its load path untouched.
    #[must_use]
    #[inline]
    pub fn kinds(&self) -> AccessKinds {
        let mut kinds = AccessKinds::NONE;
        if !self.loads.0.is_empty() {
            kinds = kinds.union(AccessKinds::LOAD);
        }
        if !self.stores.0.is_empty() {
            kinds = kinds.union(AccessKinds::STORE);
        }
        kinds
    }

    /// Whether an access of `len` bytes at `address` touches an armed
    /// address for `kind`.
    ///
    /// The one question a core asks: with an access's width before it
    /// reports, and with a page's size before a translating engine inlines
    /// accesses to that page. `len` zero touches nothing. An access that
    /// runs off the top of the address space continues at zero, as a 64-bit
    /// guest's does; a core whose addresses wrap sooner — a 32-bit linear
    /// address — asks about the two pieces.
    #[must_use]
    #[inline]
    pub fn hits(&self, kind: MemAccessKind, address: u64, len: u64) -> bool {
        let ranges = match kind {
            MemAccessKind::Load => &self.loads,
            MemAccessKind::Store => &self.stores,
        };
        if ranges.0.is_empty() || len == 0 {
            return false;
        }
        let last = address.wrapping_add(len - 1);
        if last < address {
            return ranges.overlaps(address, u64::MAX) || ranges.overlaps(0, last);
        }
        ranges.overlaps(address, last)
    }

    /// The armed ranges for `kind`, in address order, disjoint and merged.
    pub fn ranges(&self, kind: MemAccessKind) -> impl Iterator<Item = RangeInclusive<u64>> + '_ {
        let ranges = match kind {
            MemAccessKind::Load => &self.loads,
            MemAccessKind::Store => &self.stores,
        };
        ranges.0.iter().map(|&(first, last)| first..=last)
    }
}

impl fmt::Debug for Ranges {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hexadecimal, and inclusive as they are held.
        let mut list = f.debug_list();
        for &(first, last) in &self.0 {
            list.entry(&format_args!("{first:#x}..={last:#x}"));
        }
        list.finish()
    }
}

impl fmt::Debug for WatchSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WatchSet")
            .field("loads", &self.loads)
            .field("stores", &self.stores)
            .finish()
    }
}

/// An observer and the set of accesses it is called for: what a consumer
/// attaches to a core with [`ExitingCore::set_access_watch`].
///
/// A core keeps it and, on its access path, asks [`wants`](AccessWatch::wants)
/// and then [`report`](AccessWatch::report)s. Cloning shares the observer.
///
/// [`ExitingCore::set_access_watch`]: super::ExitingCore::set_access_watch
#[derive(Debug, Clone)]
pub struct AccessWatch {
    set: WatchSet,
    /// The accesses offered to [`AccessObserver::before`]. Empty unless
    /// [`AccessWatch::with_before_set`] put something in it.
    before: WatchSet,
    observer: Arc<dyn AccessObserver>,
}

impl AccessWatch {
    /// `observer`, called for the accesses `set` covers.
    #[must_use]
    ///
    /// The before-set is empty: nothing is offered to
    /// [`AccessObserver::before`] and the core never stops ahead of an
    /// access. [`with_before_set`](AccessWatch::with_before_set) arms one.
    pub fn new(set: WatchSet, observer: Arc<dyn AccessObserver>) -> AccessWatch {
        AccessWatch {
            set,
            before: WatchSet::new(),
            observer,
        }
    }

    /// `observer`, called for every access of `kinds` anywhere.
    #[must_use]
    pub fn everything(kinds: AccessKinds, observer: Arc<dyn AccessObserver>) -> AccessWatch {
        AccessWatch::new(WatchSet::everything(kinds), observer)
    }

    /// Which accesses the observer is called for.
    #[must_use]
    #[inline]
    pub fn set(&self) -> &WatchSet {
        &self.set
    }

    /// The observer.
    #[must_use]
    pub fn observer(&self) -> &Arc<dyn AccessObserver> {
        &self.observer
    }

    /// The same observer with a different set — how a consumer re-arms:
    /// `core.set_access_watch(Some(watch.with_set(new_set)))`. The
    /// before-set is kept.
    #[must_use]
    pub fn with_set(&self, set: WatchSet) -> AccessWatch {
        AccessWatch {
            set,
            before: self.before.clone(),
            observer: self.observer.clone(),
        }
    }

    /// The same observer and set with `before` as the **before-set**: the
    /// accesses offered to [`AccessObserver::before`] ahead of being made,
    /// which that method can refuse. An empty one — what a new watch has —
    /// offers nothing.
    ///
    /// Independent of [`set`](AccessWatch::set): an address may be in
    /// either, both or neither, for loads and for stores separately. Arm
    /// only kinds the core says it can refuse
    /// ([`ExitingCore::refusable_accesses`](super::ExitingCore::refusable_accesses));
    /// the [module docs](self#stopping-before-an-access) say what a core
    /// does with it.
    #[must_use]
    pub fn with_before_set(&self, before: WatchSet) -> AccessWatch {
        AccessWatch {
            set: self.set.clone(),
            before,
            observer: self.observer.clone(),
        }
    }

    /// Which accesses are offered to [`AccessObserver::before`] ahead of
    /// being made.
    #[must_use]
    #[inline]
    pub fn before_set(&self) -> &WatchSet {
        &self.before
    }

    /// Whether neither set arms anything: a watch that asks nothing of a
    /// core, which a core treats as no watch at all.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.set.is_empty() && self.before.is_empty()
    }

    /// Whether an access of `len` bytes at `address` is one to offer before
    /// making it — [`WatchSet::hits`] on the before-set. The one test a
    /// core's access path makes for it.
    #[must_use]
    #[inline]
    pub fn wants_before(&self, kind: MemAccessKind, address: u64, len: u64) -> bool {
        self.before.hits(kind, address, len)
    }

    /// Offer the observer `access` if the before-set covers it, and say
    /// what it answered; [`Verdict::Continue`] for an access the before-set
    /// does not cover.
    #[inline]
    pub fn offer(&self, access: &PendingAccess) -> Verdict {
        if self
            .before
            .hits(access.kind(), access.address(), u64::from(access.width()))
        {
            self.observer.before(access)
        } else {
            Verdict::Continue
        }
    }

    /// Offer the observer `access` without asking the before-set: for a
    /// core that has just asked [`wants_before`](AccessWatch::wants_before)
    /// itself.
    #[inline]
    pub fn offer_wanted(&self, access: &PendingAccess) -> Verdict {
        self.observer.before(access)
    }

    /// Whether an access of `len` bytes at `address` is one to report —
    /// [`WatchSet::hits`], asked before a core goes to the trouble of
    /// gathering the bytes.
    #[must_use]
    #[inline]
    pub fn wants(&self, kind: MemAccessKind, address: u64, len: u64) -> bool {
        self.set.hits(kind, address, len)
    }

    /// Show the observer `access` if the set covers it, and say what it
    /// answered; [`Verdict::Continue`] for an access the set does not cover.
    ///
    /// The whole of a core's duty on its access path when it has not already
    /// asked [`wants`](AccessWatch::wants).
    #[inline]
    pub fn report(&self, access: &MemAccess) -> Verdict {
        if self
            .set
            .hits(access.kind, access.address, u64::from(access.width))
        {
            self.observer.access(access)
        } else {
            Verdict::Continue
        }
    }

    /// Show the observer `access` without asking the set: for a core that
    /// has just asked [`wants`](AccessWatch::wants) itself.
    #[inline]
    pub fn report_wanted(&self, access: &MemAccess) -> Verdict {
        self.observer.access(access)
    }
}

/// The plainest observer: keeps every access it is shown, in order.
///
/// The ordered store log and the write-coverage record are both this, and so
/// is the fixture a core's own tests want. It never asks the core to stop
/// on an access it is shown — and, keeping the default
/// [`before`](AccessObserver::before), refuses every access a before-set
/// offers it, without logging it: what it holds is what happened.
#[derive(Debug, Default)]
pub struct AccessLog {
    seen: Mutex<Vec<MemAccess>>,
}

impl AccessLog {
    /// An empty log.
    #[must_use]
    pub const fn new() -> AccessLog {
        AccessLog {
            seen: Mutex::new(Vec::new()),
        }
    }

    /// How many accesses are held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.seen.lock().len()
    }

    /// Whether nothing has been logged since the log was last taken.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.seen.lock().is_empty()
    }

    /// Everything logged so far, oldest first, leaving the log empty.
    #[must_use]
    pub fn take(&self) -> Vec<MemAccess> {
        core::mem::take(&mut *self.seen.lock())
    }

    /// A copy of everything logged so far, oldest first.
    #[must_use]
    pub fn snapshot(&self) -> Vec<MemAccess> {
        self.seen.lock().clone()
    }
}

impl AccessObserver for AccessLog {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.seen.lock().push(*access);
        Verdict::Continue
    }
}

#[cfg(test)]
mod tests;
