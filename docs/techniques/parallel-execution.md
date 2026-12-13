# Parallel guest execution, and what "correct" means without a state hash

The [scheduler](../../src/sched.rs) dispatches each round using the mode
the [machine](../../src/machine/) requests. The [integration tests](https://github.com/rsemu/rsemu/tree/master/tests)
exercise the threading modes on SMP and multicore boards.
`memory_model_litmus.rs` checks which outcomes the guest can observe. See
[memory models](https://github.com/rsemu/rsemu-ir/blob/master/docs/techniques/memory-models.md)
for the ordering rules a parallel run must preserve.

## The contradiction, stated plainly

[The rsemu roadmap](https://github.com/rsemu/rsemu/blob/master/ROADMAP.md) §0 makes determinism a non-negotiable: run for N virtual units,
hash the state, compare. Every golden in this tree, every conformance ledger,
record/replay and rewind all rest on that one sentence.

Section 4.2 also wants SMP boards whose processors execute at the same
instant, because a two-core board whose cores take turns is not an SMP board —
it is a single-core board with extra bookkeeping, and no atomicity bug, no
barrier omission and no lock-free algorithm in a guest kernel can be observed
on it.

Those two cannot both be properties of one run. Two host threads inside two
guest cores interleave at instants the *host's* scheduler picks, so a run
records a sample of a distribution and not a value.

## The reconciliation: determinism is a property of the mode

The project's premise is not "every run is reproducible". It is **"a
reproducible run is always available, and it is the default"**. That is what
[`ThreadingMode`](../../src/sched.rs) encodes, and
`ThreadingMode::is_deterministic` is the one predicate everything that depends
on reproducibility asks, rather than each caller re-deciding what "deterministic
enough" means.

| | `deterministic` | `parallel` | `accel` |
| --- | --- | --- | --- |
| host threads | one | one per runnable | one per vCPU, in hardware |
| finest interleaving | one whole guest instruction | the host's, inside a round | the host's silicon |
| virtual time comes from | the board's oscillators | the board's oscillators | the wall clock |
| `Machine::state_hash` | a number | **refused** | **refused** |
| record / replay | yes | **refused** | **refused** |
| the default | **yes** | opt-in | `--accel <backend>` |

The refusals are the load-bearing part and they are structural, not advisory:
`Machine::state_hash` returns an error outside a deterministic mode, so a
conformance suite, a frame-hash golden or a replay trace **cannot** be blessed
against a parallel run by accident, because the call that would produce the
number does not produce one. `Machine::nondeterministic_state_hash` is the
escape hatch for the one legitimate use — both sides of a comparison coming
from a single run, such as a snapshot taken and restored inside it — and its
name is its documentation.

`Machine::set_recorder` refuses for a narrower and more interesting reason,
worth repeating here because "parallel is non-deterministic" is not it. A
parallel round *does* join every job before it returns, so the round boundaries
the record/replay seam timestamps against are reproducible under `parallel`
too. What is not reproducible is what happens **inside** a round. No input log
can recover that, so a recording taken from a parallel run would replay into a
different machine while looking entirely valid.

## So what does `parallel` promise?

Everything except the interleaving, and the list is worth being exact about
because "non-deterministic" is usually read as "anything may happen".

**Guest time is unchanged.** Budgets, the event queue, every tree's tick
counters and the quantum grid all come from the same absolute grid the
deterministic mode uses. A machine does not run *faster in guest time* under
`parallel`, only in host time. A board's declared frequencies still mean what
they say; that is the difference between this mode and `accel`, where virtual
time is slaved to the wall.

**Every round is a rendezvous.** One job per runnable goes to the `core::sync`
task pool at the start of a round; the round ends when every one of them has
been joined. That join is both the barrier and the happens-before edge that
makes the next round's bookkeeping see everything the last round's runnables
wrote. So the machine's state *at a round boundary* is a legal state of the
board — not a torn snapshot of one — and everything that runs between rounds
(event dispatch, lazy-device catch-up, the deferred queue) runs with nothing
executing.

**Stopping the world still works.** `SafePoint` is a generation counter and a
per-runnable `ExitFlag` checked at block boundaries — never a host signal,
because wasm has none. A snapshot taken under `Machine::stop_the_world`
restores and continues, and `rsemu/tests/parallel_threading.rs` asserts it on real
CPU interpreters.

**No threads are spawned behind anyone's back.** Work is submitted to the
seam's pool, and a pool with zero workers runs jobs inline. That is the
no-threads browser build and every `no_std` host, and it is a supported
configuration rather than a fallback (§11.3).

## What "correct" means here, since it cannot mean "the hash matched"

A parallel run is checked by **refutable architectural claims** instead of by a
golden. The distinction that makes this work, and it is the same one
`rsemu-cpu-riscv/tests/riscv_amo_atomicity.rs` and `rsemu-cpu-arm/tests/a64_lse_atomicity.rs` both turn on:

> **A lost update is not a reordering.** It is a value that *no* interleaving of
> the two guest programs could have produced. So any host that runs the two
> threads at once shows it, the assertion can be an equality rather than a
> printed count, and a run that fails is a defect rather than a bad sample.

That gives four kinds of check, in descending order of how much they prove.

1. **Equalities that no interleaving permits.** Two cores each performing *N*
   atomic increments of one word must leave `2N`. Two store-conditionals
   against one reservation granule must not both succeed. A naturally aligned
   load must return a value that was in memory at some instant. These are
   gates: any violation is a bug, and the test asserts equality.
2. **Outcomes a barrier forbids.** The store-buffer litmus test — both loads
   returning zero — is what `MFENCE`, `DMB` and `FENCE` exist to prevent. These
   are **not** gates on an x86-64 host, and `rsemu/tests/memory_model_litmus.rs` says
   so at length: a host strong enough to hide the reordering hides it before
   and after the fix. They gate on a weak host, which is why an AArch64 CI leg
   exists. On a *machine* they are weaker still, and the measurements below say
   by how much: an interpreted guest instruction between the store and the load
   is about as wide as the host's whole store-buffer window, so the machine-level
   rows check that the barrier is executed rather than discriminate between
   having one and not.
3. **A real guest kernel that boots and stays up.** An SMP kernel's own
   spinlocks, IPIs, per-CPU areas and RCU are an atomics stress suite somebody
   else wrote and debugged. See the measurements below.
4. **A witness that the cores actually collided.** Every one of the above is
   worthless in a run where the host scheduler never let the two threads
   overlap, so the tests carry a *plain* counter beside the atomic one — three
   instructions on a word the architecture promises nothing about. A run in
   which the plain counter reaches its full `2N` is a run whose atomic result
   is not evidence, and the test says so out loud rather than passing quietly.

**How a regression is caught without a state hash**, in one sentence: the
deterministic mode keeps the goldens, and the parallel mode is gated on
equalities plus a collision witness — so a change that breaks atomicity fails a
`==`, and a change that breaks timing fails a hash in the other mode.

## What a machine file may say

```
machine "smp-parallel" {
  threading parallel
  …
}
```

`threading` is a statement about the **hardware**: these processors execute at
the same instant, the way an SMP board's do and the way a NES's CPU and PPU do
not — there, one drives the oscillator tree and the other is computed from it.
It takes `deterministic` or `parallel` and nothing else. `accel` is refused
with a message, because that word does not describe a board at all: it says the
host's own silicon is executing the guest, and `rsemu run … --accel <backend>`
is what selects it.

Three things it deliberately cannot say:

* **A worker count.** How many host threads to spend is a property of the run.
  `--threading parallel:4` sets it; the file has no spelling for it.
* **The last word.** `--threading` on the command line, and
  `RealizeOptions::threading` in Rust, override the file. The regression suite
  depends on being able to put any board back into `deterministic`, and
  `rsemu/tests/parallel_smp_boards.rs` asserts that it can.
* **Anything, in a shipped board.** The shipped SMP boards leave the
  threading mode to the caller, as explained below.

A library caller that builds a file-selected `parallel` machine still gets
`SchedulerConfig::workers == 0`, which runs jobs inline: `realize` will not
spawn threads a caller did not ask for. `rsemu run` sizes the pool itself.

## Why the shipped SMP boards do not declare it

`pc-at-smp`, `q35-linux-smp`, `arm64-virt-smp` and `riscv-virt-smp` are real
two-processor boards and they stay `deterministic` by default. The argument is
short: a state hash is refused outside a deterministic mode, so a shipped board
that declared `parallel` would take *itself* out of the regression suite for
everybody who builds it — including the snapshot round-trip, the reproducibility
check and every future golden. That is a permanent cost paid for a default
nobody asked for.

What the boards get instead is honesty and a one-line switch. `--threading
parallel` runs any of them concurrently today; a user's own copy of the file
takes one added line. `rsemu/machines/tests/smp-parallel.machine` is the in-tree
board that *does* declare it, and it exists so the path is exercised by the
suite rather than only documented.

## One crystal, two processors

All four shipped `-smp` files put both processors on **one** oscillator, and so
does the fixture, deliberately: it is what the hardware has. That configuration
was outside the clock model for a long time, because a tree has one unit
counter and the round measured every budget from it. It is not any more — each
runnable now has a position of its own, and the counter stands at the slowest
of them (*[What replaced the share](#what-replaced-the-share-a-position-per-runnable)*
below) — but how it got there is worth keeping, because each step was a
measured defect.

### What used to keep it working, and why that had to go

A cap, and a rate-blind one. The parallel round hands out every budget before
anything runs, so it used to *reserve*: each runnable on a tree was offered the
span its predecessors could not have used, and the first one would take all of it
were it not for `SchedulerConfig::max_ticks_per_quantum`. On a 100 MHz board
with a 1 ms quantum the round's span was 100 000 ticks and the cap was 10 000,
so both processors got 10 000 and both ran. Raise that constant past the
round's whole span and **the second processor was handed a budget of zero,
every round, for ever** — which
`rsemu/tests/parallel_smp_boards.rs::one_oscillator_and_no_tick_cap_starves_the_second_hart`
asserted, so that the limitation was a fact in the suite rather than a
paragraph.

The constant could not stay, because it was doing this job by accident while
doing damage everywhere else. Ten thousand ticks is a *hundredth* of what a
1 GHz core is owed by a 1 ms quantum, and a budget is recomputed from the
tree's absolute position every round, so the ticks a capped round left behind
became a backlog the next round re-capped. `arm64-virt` and `riscv-virt` ran
their processors at one percent of the rate their own machine files declare,
for ever, beside devices that kept exact time — measurable from outside as
`rsemu run arm64-virt --for 10s --trace clock` reporting `clock.cpu.ticks
100000000` where a 1 GHz oscillator owes ten seconds 10 000 000 000, next to a
PL011 at exactly 15 000 000. `pc64` reported about a fifth rather than a
hundredth, for the arithmetic reason that its rounds are cut short by its
lazily-advanced devices and a shorter round is a *fuller* one.

### The share, and the half it left

`Scheduler::tree_shares` and `Scheduler::take_share` replaced the cap with *the
span the tree has left, divided by however many runnables still have a turn in
this round*. Both processors ran with no cap at all, and the deterministic and
parallel rounds agreed by construction — but each processor executed **half**
the rate its board declares, because the rule was that two runnables on one
crystal spend one span between them. Measured before the change, as cycles
consumed against what the clock owes over 200 ms: 50.0 % for each CPU of
`arm64-virt-smp`, `riscv-virt-smp`, `pc-at-smp`, `pc-apic` and
`q35-linux-smp`; 33.3 % for each of `stm32f407`'s Cortex-M4 and two DMA
controllers; and 50.2 % for `amiga-a500`'s 68000, whose crystal carried Paula's
serial poll as a runnable (that one was a device that should never have been a
runnable, and it no longer is).

The share's documentation said the remedy was two oscillators, one per
processor. It was not: a crystal clocks every chip on it *at the same time*,
and a board with two CPUs on one oscillator is an ordinary board.

### What replaced the share: a position per runnable

`Scheduler::advance_runnable`. Every runnable is offered the whole span from
its own position to the round's target (`Scheduler::ticks_until`) and moves
on by what it consumed without moving anyone else
(`ClockForest::advance_alone`). The tree's counter then stands at the
**slowest** running runnable on it, and a faster one keeps its lead in its own
domain until the tree catches up. The parallel round no longer reserves
anything: it hands out the same budgets the deterministic one does and applies
the same advances after its barrier, so the two still agree by construction.

The invariant that keeps this correct: **no lazily-advanced device a runnable
on a shared crystal can observe is ever carried past that runnable's position
during a round.** The counter is published at the slowest runnable, so a
device caught up to it is at or behind all of them; and a runnable on a shared
crystal arms no live view, nor does anyone arm a device that sits on one
(`Scheduler::arm_live_cursors`), so no processor that executes the round first
can drag a device into the future of one that executes it second. This is the
rule `Scheduler::arm_parallel_cursors` below has always applied to a tree
driven by more than one runnable; the deterministic round now applies it too.
The price is resolution inside a round for the devices those processors reach:
on `riscv-virt-smp` the CLINT is caught up at round boundaries and at its own
events, not at each hart's cycle.

**A read of a free-running counter does not pay that price**, and it is worth
being exact about why not. Catch-up is what the rule above restricts, because
catch-up *moves* a device: a comparator crossed, a FIFO drained, a line raised
somewhere a processor that has not reached that instant can see it. A register
whose value is a pure function of time — RISC-V's `mtime` and the `time` CSR
that shadows it; on the x86 boards the 8254's counters, the HPET's main
counter, the ACPI power-management timer and the local APIC's current count;
and the same shape wherever else it turns up — moves nothing
when it is read, and the answer at a reader's own position is a function of
that reader's position alone. So every runnable carries a **read view** for the
length of a `run` call (`Scheduler::read_view`, `TickCursor::tick_in`,
`LazyHandle::reader_tick`): the exact tick count its own position corresponds
to in each such device's domain, built before anything runs and from nobody
else's position. Two harts on one crystal each read their own `mtime`; neither
can see the other's future, no comparator fires early, and the numbers are the
same in both threading modes because a read at one's own position is not an
interleaving. `rsemu-dev-platform/tests/smp_counter_resolution.rs` is the proof, with
`rsemu-dev-pc/tests/x86_counter_resolution.rs` for the x86 boards, and `core::sched`'s own
tests carry the arithmetic.

Before it, every printk timestamp Linux wrote on `riscv-virt-smp` was a whole
millisecond — the length of a round — because `time` could not move inside
one.

**One counter needs more than the reader's own position, and it is the one the
guest compares between processors.** An x86 time-stamp counter is inside the
processor rather than on the bus, so each reads its own — and a kernel checks
the two against each other under a lock before it will trust either (*Intel
SDM* vol. 3B §17.17.1, an invariant TSC "synchronized across all processors").
The processor that takes the second turn in a round reads at positions the
first has already been past, while its guest code runs *after* the first's and
can order the two reads; each reading at its own position is right in isolation
and a warp between them. So the crystal keeps one counter
(`TickCursor::shared_counter`) and a read never returns less than the last
value it gave anybody on that crystal. It is raised by nothing but a guest
reading the counter, and no read may pass the end of the round, so a reader
that is behind is told what its neighbour read and nothing else changes: no
device moves, no comparator fires, and every other counter above is still a
function of the reader's position alone.

**A write that arms a comparator is the other half, and it needs more care.**
A read moves nothing; a write schedules a future event, and the interval it
names starts at the instruction that made it. Applied where the device stands
— the round's start, since nothing on a shared crystal is caught up inside a
round — a timer fires up to a round *early* against its own arming
instruction: a 12 500-cycle alarm on `pc-apic` interrupted after 3 659 cycles
(local APIC), 3 494 (HPET) and 3 565 (8254).

The repair is **not** to catch the device up to the writer, which is the one
thing the invariant above forbids. `LazyHandle::writer_tick` hands the device
the writer's position — the same line a read is answered from, computed from
nobody else's position, so it is the same in both threading modes — and the
device folds it into its own arithmetic while keeping its own tick: the APIC
lengthens its countdown by the distance, the 8254 delays the clock pulse that
loads a count, the HPET holds a counter it was told to start until then and
refuses a comparator match before the tick the comparator was written on. The
device's next event is then an absolute instant ahead of *every* runnable on
the board, a later round ends exactly there
(`Scheduler::natural_target`), and the round's close delivers it with both
processors standing at the instant. Nothing fires early for either of them and
no device moved past either of them; the measurements above become 12 646,
12 646 and 12 651, which is the one-processor board's own column.
`writer_tick` answers `None` when the writer's own live view is armed on the
device, so a one-processor board applies a write exactly where it always did.

Which timers needed it is a property of how they are armed rather than of the
board: a *relative* arm (an APIC initial count, an 8254 count, ARM's `TVAL`)
starts an interval at the write, an *absolute* comparator names an instant the
guest computed from a counter it read at its own position. So `riscv-virt-smp`'s
CLINT never had the defect — `mtimecmp` is compared against `mtime` — and
`arm64-virt-smp`'s generic timer never had it either, because its comparator
lives inside the core and is evaluated against the core's own cycle count,
with no lazily-advanced device in the path at all.

What the counter still cannot say is a runnable that returns *nothing* for
ever: the tree stands at the slowest runnable, so such a runnable holds its
crystal back, exactly as a lone runnable that stops holds back its own. Every
core here consumes its whole budget when halted or switched off.

### Where a dispatched round places catch-ups, writer ticks and wire edges

A deterministic round runs one runnable at a time, so a device reached from
inside a `run` call can tell whose instruction reached it: the round records
the runnable it is executing. A dispatched round runs several at once and that
one record cannot say, so each dispatched `run` call records the host thread
it executes on in the runnable's cursor (`TickCursor::on_thread`, through
`core::sync::thread_token`). An access is made by an instruction, and the
instruction runs on its runnable's thread, so the thread names the runnable.
Three things follow from that.

* **Catch-up.** A device on a crystal no runnable drives (raspi0's system
  timer) that several runnables are entitled to see holds one live view per
  runnable (`LazyState::lives`, armed by `Scheduler::arm_parallel_lives`), and
  a catch-up follows the view of the runnable executing on the thread that
  asks. `writer_tick`, `stall_requester` and `LazyLink::accessor_tick` count
  that view as the runnable's own. The link caches no target for such a slot,
  because the answer depends on who asks, so `LazyLink::target` answers `None`
  in a dispatched round. A host thread inside no `run` call finds no view and
  gets the published position, as before.
* **Writer ticks.** `LazyHandle::writer_tick` and `accessor_tick` answer from
  the requester's own line, as they always did. A write is placed at the
  position of the runnable that made it, converted exactly as the
  deterministic round converts it.
* **Wire edges.** A wire carries no requester, so `LazyHandle::input_tick`
  names the writer the same way (`Readers::on_this_thread`): the deterministic
  round's record, or else the runnable recorded on this thread. An edge driven
  in a dispatched round is stamped from that runnable's live or read view
  rather than from the published position. Between `run` calls the published
  position is the answer, and it is exact: the machine stands where its last
  round closed.

On a crystal two runnables share, nothing is caught up inside the round, so no
device there is carried past either of them. That rule is the one *What
replaced the share* states, and the three answers above leave it intact as
long as a device does not move itself to the answer.

**The rule for a device: record, then apply.** A writer tick or an input tick
says *where something happened*. It never says where to move. A write that
arms an interval folds the writer's position into its own arithmetic (the
APIC, the 8254 and the HPET above). An input edge that changes what the
device's ticks mean, such as a clock gate opening or closing, a trigger
starting a counter or a reset line, is **recorded** at `input_tick` and
applied when the device's own catch-up reaches that tick:

1. Keep the edge, with its tick and its level, in the device's state, in
   arrival order. Never record one before an edge already held.
2. Report the earliest held tick as one of the device's events
   (`next_event_tick`), so the scheduler reaches it by the round's close at
   the latest.
3. Call `LazyHandle::event_moved` when recording moves the next event. A
   device that declares `quiet_between_events` promises exactly that, and a
   debug build asserts it.
4. In the advance, stop at a held edge as at any other event: run the
   arithmetic up to its tick, apply the level there, and go on. The result is
   the device a catch-up to the edge followed by the edge would have left.
   While an edge is held, read the level at the device's own tick from the
   held edge, not from the wire. The wire's sink already holds the latest
   level.
5. Save the held edges. A runnable on a shared crystal may stand ahead of the
   crystal's counter when a round closes, and an edge it drove there is still
   ahead of the device at the snapshot.

In a deterministic round nothing else is executing, so moving the device to
the edge is allowed, and a device may keep doing it there. `LazyLink::target`
answering is the sign that it may. `st.tim` (`Shared::take_input`: `TIMxEN`,
`TIMxRST`, `TRGO` on `itr`, `ti`, `etr`) and `usb.dwc2` (`Dwc2::gate_edge`:
`enable`, `reset`) do exactly this, and record only when `target` is `None`.
`rsemu-dev-stm32/tests/stm32_timer_position.rs` and `rsemu-dev-stm32/tests/stm32l4_poll_timing.rs` hold both to
the deterministic numbers in dispatched rounds.

`target` answers `None` in every dispatched round, workers or not. With
`SchedulerConfig::workers` at zero the round runs its jobs inline, one after
another, and nothing is contended, but the views were armed for the whole
round before any of them ran: a view in a slot is its owner's, not
necessarily the asker's, so the link keeps no target there
(`LazyState::dispatched`). Inline rounds therefore exercise the record path
too, and a program reads the same counters in deterministic rounds and in
dispatched ones with and without workers (`rsemu-dev-stm32/tests/stm32_timer_position.rs`).
What only real workers exercise is contention itself, so the tests run both:
two workers, asserting the pool has them, and none. They do not assert
`Scheduler::most_in_flight`: whether two `run` calls overlap in a short run
is the host's to decide, and a check on it failed most runs at a 1 ms
quantum.

## Boards whose processors hand work to each other

`k210` and `m5stickv` (two RV64 harts), `esp32` and `esp32s3` (two Xtensa
cores) and `rp2350a` and `rp2350a-riscv` (two Cortex-M33s or two Hazard3s)
couple their processors in `deterministic` (`interleave`,
`TickCursor::couple`): a signal from one reaches the other on its own cycle,
and two awake cores take turns a few hundred cycles long. Realize used to
refuse those boards under `parallel`, because nothing there could do the same
and the boards ran slowly without it. They run under `parallel` now, each
processor a job of its own, and three things had to change for that to be
worth doing rather than merely allowed.

**A device's new event ends a parallel round too.** The dispatched round
used to deliver an event a processor's access started — a timer enabled, a
DMA transfer begun — at the end of a round planned before the event existed.
A processor that started a transfer and polled for its end therefore polled
to the end of the quantum, every transfer: `m5stickv`'s MaixPy formatting its
SPIFFS took most of a minute of guest time to get through what the
deterministic round finishes in a tenth of a second, and never reached
Krux. The parallel round now builds every processor a stop view, as the
deterministic one does, and closes at the first stop; the processors already
in flight run on to the planned end and stand ahead of the close, which the
position each runnable has of its own (above) already allows. What made that
safe with several processors executing at once is the touch mark: the
machine-wide mark is a load and a store, and two processors clearing it in
turn lose each other's bits, so the dispatched modes keep one mark per
runnable and a device sets its bit in all of them (`TouchBoard`).

**A processor asleep paces itself against the one awake.** What coupling
bought the deterministic round is that a sleeper is never ahead of the
processor that is about to wake it. In a dispatched round a sleeper used to
step over the rest of its budget in no host time at all, so a wake-up a
moment later found it a round ahead, and whatever the waker spun on next — a
reply, a lock handed back — was a round of spinning. Measured on `esp32` with
Blockstream Jade's firmware, the board spends six times the host time
uncoupled that it spends coupled. So a processor that asks
(`TickCursor::pace_against_peers` — the RISC-V harts that run as stretches,
the Xtensa cores and `cpu.arm.v7m`) sleeps no further than the slowest peer
on its crystal that is awake, as that peer says it has got
(`TickCursor::progress`, every few dozen instructions), and waits for it in
host time; a sleeping peer or one that has returned holds nobody back, so two
sleepers never wait on each other. Waiting is only safe when every peer has a
host thread, so the round hands out peers only then. A core in an idle loop
rather than asleep skips no further than the peer has got either, and steps
the rest. None of it exists in the deterministic round.

A peer that returns short of the round's planned end has stopped at a device's
event, and the round closes there, so the others follow it as the turns after
a stop do in the deterministic round: a sleeper stops sleeping at the
stopper's position and ends its call there (`Peers::gone_bound`), and a core
that is awake ends its call the next time it says where it has got to.
Without that a core spinning on a lock the stopper held spun to the end of a
quantum for every hand-off. And a sleeper wakes on any change to its inputs
since its core last sampled them, not since it started waiting: a signal that
landed in between was otherwise slept through, a round late.

**The host threads go to the processors.** On a board whose processors pace
themselves, the round dispatches those processors and runs every other
runnable — a UART's pump, a DMA engine's few ticks — on the thread that
drives it, before its own processor: a dispatch costs more than such a
runnable's whole turn. A board none of whose processors asks dispatches every
runnable, as before.

And one thing that was not the scheduler's at all. Every instruction an
Espressif core runs from flash comes through the cache MMU (`esp32.cache`),
which took three locks a byte, and every access through a device region takes
the address space's topology guard. In `parallel` both cores took the same
locks on every fetch and bounced their lines between them: the board ran
*slower* on two threads than on one. The cache is now a filter onto spaces of
its own that alias the array page by page where the PRO and APP CPUs' tables
agree (`core::space::passage`), so a core reads flash and PSRAM through its
own `AccessCache` without the guard — and so does the deterministic round,
which is four times faster for it on Jade's boot.

So does the bus lock (`core::space::BusLock`), which every atomic
read-modify-write of a RISC-V hart takes: a master that finds it held looks
again for a while before it waits in the host's kernel. Two harts on a pico-sdk
spinlock in guest RAM handed it over through a futex on every `AMOSWAP`.

**The bus lock and the RAM operation have different jobs.** The lock
serializes other locked instructions on a space. A kernel can take a
spinlock with an atomic instruction and release it with a plain store.
If the release lands between a waiter's read and write, the waiter can
overwrite the release and both processors can spin forever.

On supported plain RAM, `SpaceView::update_ram` and
`SpaceView::compare_exchange_ram` use host compare-exchange to prevent a
changed word from being overwritten. RISC-V AMOs retry on the current
value. A64 LSE instructions and x86 locked instructions also check the
word and retry as needed. A mismatching store-exclusive on Arm or
store-conditional on RISC-V fails the guest's attempt. The guest's
reservation still matters because a store of the same value must also
break it.

`SpaceView::store_exclusive_ram` and `store_exclusive_pair_ram` recheck
the physical reservation under the same guard as store notification.
Register CPUs before starting workers. Once two CPUs have registered,
ordinary RAM value stores through the space or its access cache hold
a guard for the physical page while moving the bytes. Reservations and
commits acquire the same guard. A store to the reserved granule
either clears the slot before the check or waits until the commit
finishes. Even a store that starts before the load-exclusive cannot
land in the middle of its commit. This covers same-value stores and
A → B → A changes. Translation, mapping checks and device callbacks
all run outside the guard.

Sixteen cache-line-aligned locks add 1 KiB to the monitor's boxed
tables. The low four bits of the 4 KiB physical page number select
the lock. Pages with the same index can contend, but a collision never
widens a reservation. The largest reservation granule fits within a
page. A scalar write crossing a page boundary acquires both locks in
ascending index order, even across the wrap from 15 to 0. The slot
table guard always comes last. The space keeps this mode after a CPU
detaches. Bursts retain notifications before and after the transfer.

Both halves of a pair must resolve to one naturally aligned writable
RAM mapping. The commit compares both elements before storing either.
Two 32-bit elements can use one host doubleword compare-exchange.
For larger pairs the store publishes an odd sequence number while the
two writes are in progress, then publishes the next even number.
RAM readers validate the sequence and retry on a concurrent pair. This
covers scalar accesses and slice reads up to 16 bytes. A scalar reader
takes its usual path until the first paired update on that backing store.
Separate guest load instructions remain separate observations.

With one CPU and no live reservation the monitor still checks one word
before and after each store. On an x86-64 host, Callgrind on the STM32
cases in `space_access` with `ram-wide` measured 75 → 79 host instructions
for an access-cache RAM load and 106 → 120 for a store before any paired
update. Direct address-space stores stayed at 219. These counts compare
against 0.2.5 with opt-level 2 and 32 codegen units. After a paired
update, RAM reads also pay for sequence validation.

A byte is a single host atomic in every build. With `ram-wide`, naturally
aligned two- and four-byte accesses are single host operations too. Eight
bytes require a 64-bit host or wasm32. The frontend enables `ram-wide` by
default. A consumer of `rsemu-core` alone must opt in.

The guest tests cover different parts of this contract.

* `rsemu-cpu-arm/tests/a64_lse_atomicity.rs` checks a lock taken by a swap
  and released by a plain store at every supported width. The A-profile
  ticket-lock test checks the ticket count in every build and the plain
  halfword owner update with `ram-wide`.
* `rsemu-cpu-riscv/tests/riscv_amo_atomicity.rs` counts acquisitions of a
  lock released by plain `SW`. It also races a no-op `LR.W`/`SC.W` against
  a writer that reads back each word. Both tests use a fixed attempt
  count. The RV64 and A64 exclusive-loop tests require retries under a
  fixed interleaving and allow sequential host scheduling on two threads.
* `rsemu-cpu-x86/tests/smp_single_copy_atomicity.rs` requires intact
  aligned dword reads by both `MOV` and `LOCK XADD` in wide RAM. The same
  tests report the observed tear count for byte-backed RAM.

The pool helps too. Its workers sleep on a condition variable when they have
nothing to do, and a rendezvous per round paid a wake-up through the host's
scheduler and another for the join; they now look again for some tens of
microseconds first (`core::sync`'s `SPIN`), which is a round on these boards.

## Measured

Everything below is an x86-64 Linux host, `--release`, and is a measurement
rather than a promise.

**The boards that couple their cores**, host seconds for a run of guest time,
median of three, on a 192-thread x86-64 host (`rsemu run … -q --headless`,
`--threading parallel` with the CLI's default pool). "Before" is the tree
before the changes described above, where these boards refused `parallel`:

| board, firmware, guest time | before, `deterministic` | `deterministic` | `parallel` |
| --- | --- | --- | --- |
| `m5stickv`, Krux 26.11 (Kboot → MaixPy → Krux), 6 s | 81.0 s | 82.4 s | 40.0 s |
| `esp32`, Blockstream Jade v1.1, 15 s | 30.8 s | 7.1 s | 7.1 s |
| `esp32s3`, Jade Plus, 15 s | 20.7 s | 4.8 s | 4.9 s |
| `rp2350a`, pico-sdk `multicore` fixture to `done` | 0.23 s | 0.24 s | 0.25 s |
| `rp2350a-riscv`, the same | 0.36 s | 0.33 s | 0.38 s |

Every deterministic state hash in the table is the one the "before" column
ends on. The Krux row is the mode's win: its second hart spends the boot in
an idle loop, which `deterministic` couples at 300-cycle turns for the whole
run, and `parallel` runs beside the first. The Espressif rows are a draw —
their rounds are ended every 65 µs of guest time by the boards' own devices,
and a rendezvous that often costs what the second core saves; what made them
fast is the cache's direct path, in both modes. The RP2350 fixture is too
short to time; what it shows is that every hand-off completes, at 0.6–2 µs
a FIFO round trip against 0.2 µs coupled. Krux reaches its disclaimer and
Jade its "Set Up Jade" screen in `parallel` as in `deterministic`.

**A real SMP kernel boots on both processors under `parallel`.** Debian's
`arm64` installer kernel on `rsemu-dev-platform/machines/arm64-virt-smp.machine`, `--threading
parallel`, 1 GiB, with a busybox ramdisk:

```text
[    0.022103] smp: Bringing up secondary CPUs ...
[    0.022611] Detected PIPT I-cache on CPU1
[    0.022637] CPU1: Booted secondary processor 0x0000000001 [0x410fd034]
[    0.022746] smp: Brought up 1 node, 2 CPUs
```

The same run in `deterministic` reaches the same four lines at `0.022736`
rather than `0.022746` — a ten-microsecond difference in guest time that is
precisely the non-determinism this mode buys, and the reason a hash from it
would be a sample.

**And it is slower.** 90 seconds of virtual time on that board: **137 s** of
wall in `deterministic`, **187 s** in `parallel`. That is not a surprise and it
is not a regression — `ThreadingMode::Parallel`'s own documentation has a table
saying two runnables at a ten-thousand-tick budget are *slower* in this mode,
because a round costs a dispatch per runnable and the barrier is per round. The
mode's speedup is a four-processor-and-up proposition.

Both numbers predate the tick cap's removal and both are now measurements of a
board doing a hundredth of the guest work per virtual second that the same
command does today — the *ratio* is what that paragraph is about and it is not
obviously changed, but the seconds are not comparable to a run of the current
tree and are kept as what they were rather than restated. What *has* changed in
this mode's favour is the denominator: a round now carries a full quantum of
guest work rather than ten thousand ticks of it, so the per-round dispatch and
barrier are amortised over a hundred times as much on a 1 GHz board. Where the
crossover now lies wants re-measuring.

**`AMOADD` loses nothing through a whole machine.** `rsemu/tests/parallel_smp_boards.rs`,
two RV64 harts, 20 000 atomic increments each:

```text
two harts, 20000 increments each: the plain counter lost 9596 of 40000,
the atomic one lost 0
```

The first number is the witness: nearly a quarter of the *plain*
read-modify-writes were lost to the other hart landing inside them, so the two
programs demonstrably overlapped and the zero beside it means something. This
is `rsemu-cpu-riscv/tests/riscv_amo_atomicity.rs`'s claim moved from two hand-spawned host
threads onto a board a user can run, which is a strictly stronger statement:
the machine file, the realizer, the scheduler's dispatch, the address space and
the RAM store are all in the picture now.

**The litmus tests run against a machine now, and they are a blunter
instrument there.** `rsemu/tests/memory_model_litmus.rs`'s `machine` module runs two
litmus shapes as guest programs on two boards that declare `threading
parallel` — `rsemu/machines/tests/smp-parallel.machine` (two RV64 harts) and
`rsemu/machines/tests/smp-parallel-a64.machine` (two Neoverse-N1-class cores, added
for this). Ten ordering rows cover store-buffering and message-passing with
a barrier, with `STLR`/`LDAR` on A64, and with neither.

The harness is *in the guest*, and it has to be. A host-thread litmus stops
both threads after every round and resets the flags; a machine cannot be
stopped that finely without spending a whole quantum per litmus round, so both
processors instead run a self-refereeing program that paces itself against the
other with monotone counters, writes one byte per round saying what it
observed, and parks. Rust joins the two records afterwards. Nothing in the
guest ever reads a word the other processor wrote in order to decide an
outcome, which is the one thing a memory-model test may not do.

| row, 20 000 rounds, x86-64 release | forbidden outcome | rounds where one load was stale |
| --- | --- | --- |
| rv, SB, `fence rw,rw` | **0** | 111–1 698 |
| rv, SB, neither | **0** | 1 050–8 365 |
| a64, SB, `DMB ISH` | **0** | 889–2 763 |
| a64, SB, `STLR`/`LDAR` | **0** | 3 793–6 230 |
| a64, SB, neither | **0** | 4 376–6 463 |
| rv, MP, `fence w,w` / `fence r,r` | **0** | — |
| rv, MP, neither | **0** | — |
| a64, MP, `DMB ISH` | **0** | — |
| a64, MP, `STLR`/`LDAR` | **0** | — |
| a64, MP, neither | **0** | — |

Ranges over 31 runs — 25 sequential and two batches of six in parallel, 310
row-runs in all — every one of which passed. The collision witness (a plain
non-atomic increment both processors perform every round) lost 1 447–19 656 of
40 000 across every row and every run, and never zero, so no run in that set
was vacuous. Fifty to a hundred and thirty machine rounds per row-run, so the
scheduler's rendezvous falls inside the litmus loop hundreds of times rather
than around it.

**The unfenced arm is zero too, and that is the finding.** On x86-64 the same
is true of the host-thread rows, so it says nothing there; what is new is that
it stays true of the *machine* rows for a reason that will not go away on a
weakly ordered host. Between the guest's store and the guest's load sit a whole
interpreted instruction and the scheduler's per-access cycle accounting —
`rsemu-cpu-x86/tests/memory_model_costs.rs` puts the host's store-buffer window at about forty
nanoseconds, and one interpreted guest instruction is the same order. So the
machine-level store-buffer rows are a *check that the machine still executes
the barrier*, not a discriminator between having one and not. The AArch64 CI
job says so in its own comment rather than claiming the pair it cannot have.

The third column is the closest thing to a signal: with a barrier, far fewer
rounds saw *either* load stale — 111–1 698 against 1 050–8 365 on RISC-V — which
is the fence delaying the load until the other processor's store is visible.
The ranges nearly touch for the A64 acquire/release pair, so it is suggestive
rather than a discriminator, and nothing gates on it.

**MP was the shape that found something, and what it found was the torn load.**
Message-passing needs no tight rendezvous — the reader is already spinning when
the writer stores — so it is the row that could plausibly fail on a machine, and
on the first release run of twenty thousand rounds the fenced RISC-V row
reported one violation on an *x86-64* host, where store-store reordering cannot
happen at all. It was a byte-backed `RamStore` load. The reader
spins on the flag while the writer stores it, and a four-byte load that mixes
the old word with the new returns a value larger than either. Eleven
occurrences in two million RISC-V rounds and thirteen in two million A64 ones
(25 invocations of the search, four runs of 20 000 apiece), and **every single
recorded pair was a byte-carry boundary** —

```text
flag=8959  payload=8704   (0x22ff under 0x2200)
flag=4095  payload=3840   (0x0fff under 0x0f00)
flag=19967 payload=19712  (0x4dff under 0x4d00)
```

— each the low byte of the previous round's value wearing the high bytes of
this one. Only one round in 256 crosses such a boundary, so the rate among
rounds that could tear is about 1 500 per million.

The ordering rows compare the payload to the reader's round number. The
ping-pong protocol makes that the expected flag value. The two
`a_torn_flag_load_is_visible_through_a_whole_machine` tests instead compare
against the actual flag that the guest read. With `ram-wide` both boards
must report zero violations. With byte-backed RAM the repeated search is
opt-in and checks that any recorded violation matches the byte-carry
pattern above. A host that schedules the two threads in sequence can
produce zero tears in either build.

Run the two checks from the `rsemu` frontend repository.

```sh
cargo test --release --no-default-features --features std,cpu-riscv,cpu-arm-a64,ram-wide \
    --test memory_model_litmus -- --nocapture a_torn_flag_load
cargo test --release --no-default-features --features std,cpu-riscv,cpu-arm-a64 \
    --test memory_model_litmus -- --ignored --nocapture a_torn_flag_load
```

## What does not work yet

* **Byte-backed RAM can still tear.** A multi-byte load can see a mixture of
  a writer's old and new words, even when aligned. A word-sized atomic
  operation relying on the bus lock alone can still overwrite a plain
  release. The same limits apply to unsupported widths and unaligned
  accesses in wide RAM. In particular, an unaligned x86 access within
  one cache line can tear despite the guarantee in Intel SDM vol. 3 §9.1.1.
* **Exclusive commits have a coherence boundary.** The guard covers
  ordinary stores that notify the same space at the same physical
  granule. Direct host-pointer accesses, inlined stores that notify only
  after writing, a second space or a different physical alias can bypass
  the leading notification. Before a second CPU registers, a store by an
  unregistered writer may already be in progress when the load claims
  its reservation. Comparing the data catches a changed word but cannot
  detect every same-value write through those paths. MMIO, split mappings
  and byte bursts have no paired RAM guarantee.
* **The ordering measurements above are from x86-64.** A64 `LDAR` and
  `STLR` issue host fences. The frontend's `aarch64 (weak memory)` job
  runs the litmus tests with overlap required. Inspect the counts because
  the machine-level store-buffer rows can read zero even without a fence.
* **The frontend's threaded wasm selection covers only the A64 board.**
  Its `WASM_THREADS_FEATURES` omits `cpu-riscv`. The CPU repositories also
  run their own RISC-V and A64 atomicity tests on
  `wasm32-wasip1-threads`.
* **CPU and board coverage differ.** The CPU tests use two host threads
  over an `AddressSpace` to maximize collisions. The board tests cover
  RISC-V `AMOADD` in `rsemu/tests/parallel_smp_boards.rs` and aligned
  flag loads on both RV64 and A64 in `rsemu/tests/memory_model_litmus.rs`.
  The CPU-specific mixed atomic and plain-store races still run directly
  against the address space.
* **One oscillator, two processors** — see above. Every shipped `-smp` board is
  in this configuration.
* **An event a device takes on mid-round waits for the round's end.** The
  deterministic round lets the runnable whose write created the event end the
  round on it (`TickCursor::settle`,
  [`execution-budgets.md`](execution-budgets.md#an-event-that-appears-mid-round-ends-the-round)).
  The dispatched round does not: every runnable is already in flight towards
  the target the round was planned with, so there is no instant to pull the
  others in to that some of them have not passed. No stop view is built,
  `settle` answers `None`, and a timer enabled inside a round is first caught
  up at that round's close — up to one quantum late, which is what both modes
  did before. The dispatched round does not skip an idle runnable
  (`Runnable::idle`) either; its rule for a tree driven by more than one
  runnable is `arm_parallel_cursors`'s own and was left alone.
* **Coupling is the deterministic round's alone.** A processor that asked to
  be coupled (`TickCursor::couple`, `interleave` on `cpu.arm.v7m`,
  [`execution-budgets.md`](execution-budgets.md#what-one-processor-does-to-another))
  has its inputs held back and its turns ordered only where one runnable
  executes at a time. In the dispatched round nothing waits for a turn, so
  nothing is held: what one processor does to another's interrupt line lands
  when the host's threads say, as it always did there.
* **No `parallel` board is in the frame-hash regression**, and cannot be: the
  goldens are state hashes.
