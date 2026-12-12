# Execution budgets: what a scheduler round hands a processor

Consumed by: `core/sched` (both rounds), every CPU core's `Runnable::run`,
`machines/*.machine` (whose `osc` statements this decides the meaning of),
`tests/engine_longrun.rs` and `scripts/check.sh`'s `long` stage (whose budgets
are written in guest time), `benches/*_linux_boot.rs`. Companion to
[`parallel-execution.md`](https://github.com/rsemu/rsemu/blob/master/docs/techniques/parallel-execution.md), which is about what happens
when two runnables share a round; this file is about how much a round hands out
in the first place.

`ROADMAP.md` §4.2 states the contract in one sentence: *"a CPU is never
'stepped one instruction' by the scheduler; it is handed a budget ('run until
virtual time T or 10 000 ticks, whichever first') and reports back how much it
consumed."* This file is about the second half of that parenthesis, which was
a literal constant in the code for a long time and should not have been.

## How a budget is derived

A round has a **target**, and the target is a pure function of virtual time and
machine state: the next point on the quantum grid, or the next queued event, or
the next event a lazily-advanced device has of its own, whichever is soonest
(`Scheduler::natural_target`). Everything else follows from it. That is the
end a round is *planned* with; a device that takes on an event while the round
is running can pull it in, which is *[An event that appears mid-round ends the
round](#an-event-that-appears-mid-round-ends-the-round)* below.

For each runnable, in turn:

1. **`Scheduler::ticks_until`** asks how many ticks of the runnable's own
   clock domain fit between where it actually stands and the target. *Actually stands*, not where the target's own conversion says it
   should: a runnable stops on a tick boundary (§4.2, "stop at the cycle
   boundary before"), so a tree lags the exact conversion by whatever fraction
   of a tick the last round could not spend, and a round that was declined
   outright leaves a whole round's worth behind. Measuring from the real
   position is what hands those back.
2. **`SchedulerConfig::max_ticks_per_quantum`**, if a caller set one, lowers it.
   It is `None` by default.

The runnable reports what it consumed and its domain moves on by that. A
runnable on a crystal another runnable shares measures from its **own**
position, not the tree's — see *[Two runnables on one
crystal](#two-runnables-on-one-crystal)*.

Two properties fall out, and both are load-bearing:

* **A budget is recomputed from the tree's absolute position every round**, so
  the rounding in any cross-tree step is bounded by one tick and cannot
  accumulate.
* **Ticks a round could not spend are handed out by the round that ends up
  owning them.** `Scheduler::decline_round` depends on this — it is what makes
  `Machine::run_for` additive (§11.6), and `tests/run_for_additive.rs` is the
  board-level statement of it.

## The constant that used to be step 2, and what it cost

`max_ticks_per_quantum` was **10 000**, against a `DEFAULT_QUANTUM` of **1 ms**.

A 1 GHz core is owed a million ticks by a millisecond. It got ten thousand —
one percent — and because a budget is recomputed from the tree's absolute
position, the 990 000 it did not get became a backlog that the next round
re-capped. The core's effective rate was therefore
*`max_ticks_per_quantum` × rounds per virtual second* and **the board's `osc`
statement had no bearing on it at all**.

That is measurable from outside, and it was measured three times independently
before anyone changed it. On the tree as it stood:

```console
$ rsemu run arm64-virt --media kernel=… --initrd … --for 10s --headless --trace clock
ran to 10000000000 ns of virtual time
  cpu      100000000 ticks      # a 1 GHz oscillator owes ten seconds 10 000 000 000
  uart     15000000 ticks       # 24 MHz / 16, for ten seconds: exact
```

| board | core | ticks in 10 guest seconds | share of what the machine file declares |
| --- | --- | --- | --- |
| `arm64-virt` | 1 GHz | 100 000 000 | 1/100 |
| `riscv-virt` | 1 GHz | 100 000 000 | 1/100 |
| `pc64` | 100 MHz | 201 600 000 | 1/4.96 |

Every *other* clocked device in those summaries was exact — the PL011 at
1.5 MHz, the CLINT's `mtime` at 10 MHz, the 8254, the MC146818, the 16550 —
because nothing but a `Runnable` is bounded by a budget. So the defect was not
"the machine runs slow"; it was "**the processor runs slow against every clock
on its own board**", which a guest feels directly: sixty seconds of `--for` on
`arm64-virt` reached a printk timestamp of 0.3 s.

The same command after the change, and it is the shortest statement of what
this was worth:

```console
$ rsemu run arm64-virt --media kernel=… --initrd … --for 1s --capture console
[    0.689553] evm: HMAC attrs: 0x1
ran to 1000000000 ns of virtual time
  cpu      1000000000 ticks
  uart     1500000 ticks
```

One second of `--for`, one billion ticks of a 1 GHz core, and a kernel whose own
printk clock reads 0.69 s — the rest being the idle the boot actually spends.
Sixty seconds used to reach 0.3.

`pc64`'s 1/4.96 rather than 1/10 is the arithmetic working exactly as
described. Its rounds are cut short by its lazily-advanced devices, and a round
cut short is a round that still hands out up to the full cap — so *more* rounds
per guest second meant *more* ticks per guest second. The cap made a board's
processor speed a function of how many devices interrupted its scheduler.

### What it cost in host instructions

Round-boundary work is real, so the cap also meant paying for roughly a hundred
times more scheduler rounds per unit of guest work than necessary. The size of
that was measured rather than assumed, under callgrind, with **guest work held
constant**: the cap was varied and the virtual span divided by the same factor,
so every run in a column retires the same guest instructions to the digit
(15 548 846 on `arm64-virt`, 11 464 564 on `riscv-virt`).

```console
$ valgrind --tool=callgrind --smc-check=all-non-file --cache-sim=no \
      target/release/deps/a64_linux_boot-… --nanos $((2000000000 * 10000 / CAP)) --cap $CAP --reps 1
```

`--smc-check=all-non-file` is not optional: the generated code is an anonymous
mapping this process writes and then executes.

| cap | `a64_linux_boot` | vs 10 000 | `riscv_linux_boot` | vs 10 000 |
| --- | --- | --- | --- | --- |
| 10 000 | 5 123 812 894 | — | 3 477 740 409 | — |
| 20 000 | 5 084 830 486 | −0.76% | 3 414 757 576 | −1.81% |
| 50 000 | 5 038 555 330 | −1.66% | 3 365 277 255 | −3.23% |
| 100 000 | 5 027 442 153 | −1.88% | 3 339 249 126 | −3.98% |
| 200 000 | 5 013 993 979 | −2.15% | 3 307 628 887 | −4.89% |
| 1 000 000 | 5 003 904 798 | **−2.34%** | 3 290 609 674 | **−5.38%** |

A million is where the curve stops: a 1 GHz core on a 1 ms quantum cannot use
more than a million ticks a round, so `--cap 1000000` and no cap at all produce
the identical state hash and the identical instruction count.

Net of `RamStore::fill` — 1 481 880 746 and 833 552 748 host instructions,
identical in every run, zeroing the board's guest RAM at reset — the emulation
itself falls by **3.29%** and **7.08%**. Per round: 1 980 fewer rounds saved
119 908 096 and 187 130 735 host instructions, so **a scheduler round costs
about 61 000 host instructions on `arm64-virt` and 95 000 on `riscv-virt`**.

**That curve is a result that kills a hypothesis.** Three separate profiles had
found the dispatch loop dominating a boot — 29.5% of a RISC-V one, 18.6% of an
a64 one — and round boundaries were the suspected multiplier. They are not: a
round boundary is 2-7% of a boot, because there are three orders of magnitude
more *block* entries than *round* entries (1.5 million against 2 000 in the
window above). The per-block costs are where that 18.6% lives and the
block-length work in `cpu::arm::a64::lift` is what moves it.

What did come out of the profile is one row worth chasing on its own:
`EventQueue::advance_to` was 43 043 776 host instructions — 1.24% of the whole
`riscv-virt` run and 23% of everything the cap's removal saved — at 2 000
rounds, which is **21 500 host instructions per round**. The timing wheel
sweeps `WHEEL_LEVELS × WHEEL_SLOTS` cells on any round long enough to cross a
level, whether or not a single event is queued. Removing the cap amortised it a
hundredfold and left it standing.

## Two runnables on one crystal

The cap was doing a second job, and that one is real: **making sure the
second runnable on a crystal is scheduled at all.** A tree has one unit
counter, and the round used to measure every budget from it: offer the first
of two runnables the whole span, advance the counter by what it consumed, and
the second finds nothing left. All four shipped `-smp` boards are in that
configuration; on a 100 MHz board the cap of 10 000 against a 100 000-tick
round was what left the second processor anything.

### The share, and why it was wrong

`Scheduler::tree_shares` replaced the cap with *the span the tree has left,
divided by however many runnables still have a turn in this round*: the first
of two got half, the second the other half, and the counter moved once. Both
processors ran with no cap at all — but each at **half** the rate its board
declares, and a board with three runnables on a crystal at a third. The
premise was that two runnables on one crystal spend one span between them.
The hardware does not work that way: a crystal clocks every chip on it at the
same time, so a 68000 on an A500 retires `clk / 4` cycles a second whatever
else is on the crystal, and so does each of two CPUs sharing one oscillator.
Measured over 200 ms of virtual time before the change, as cycles each
runnable *consumed* against what its clock owes:

| board | runnables on one crystal | each executed |
| --- | --- | --- |
| `amiga-a500` | 68000, Paula (a serial poll) | 50.2 %, 49.8 % |
| `arm64-virt-smp`, `riscv-virt-smp`, `pc-at-smp`, `pc-apic`, `q35-linux-smp` | two CPUs | 50.0 % each |
| `stm32f407` | Cortex-M4, two DMA controllers | 33.3 % each |

Every other board in `machines/` has at most one runnable per crystal and ran
at 100 %.

### Each runnable has a position of its own

`Scheduler::advance_runnable` is what replaced the share. Every runnable is
offered the whole span from **its own position** to the round's target, and
moves on by what it consumed *without moving anyone else*
(`ClockForest::advance_alone`). The tree's counter then stands at the
**slowest** running runnable on it (`ClockForest::advance_tree_to`), and a
runnable that is ahead keeps its lead in its own domain — `max(tree, own)`, in
units, so no phase inside a tick is lost — until the tree catches up.

The counter standing at the slowest is the invariant that makes this correct
rather than merely fast. The counter is what every lazily-advanced device on
the crystal is published at, so no device is ever published ahead of a
processor that has yet to reach it. And during a round, a runnable on a shared
crystal arms **no** live view, and nothing arms a device that sits on one
(`Scheduler::arm_live_cursors`): two processors that each execute the round
from its start, one after the other, would otherwise let the second read a
device the first had already carried past it. That is the rule the parallel
round has always applied to a tree driven by more than one runnable, so the
two modes agree on it. What it costs is resolution inside a round for the
devices those processors reach — `riscv-virt-smp`'s CLINT is caught up at
round boundaries and at its own events rather than at each hart's cycle.

It does **not** cost resolution in a register that is a pure function of time.
Catch-up is what the rule restricts, because catch-up moves a device; reading a
free-running counter moves nothing, and the answer at a reader's own position
depends on that reader alone. So every runnable also carries a *read view* for
the length of a `run` call — the exact tick its own position corresponds to in
each such device's domain (`Scheduler::read_view`, `TickCursor::tick_in`,
`LazyHandle::reader_tick`) — and `mtime`, the `time` CSR that shadows it, and
anything else of that shape are read there. Comparators and interrupts are
untouched: they still fire at the device's own events, where the scheduler
delivers them.

That was not an optimisation. Without it every printk timestamp Linux wrote on
`riscv-virt-smp` was a whole millisecond, the length of a round, because a
guest's clock could not move inside one; a `udelay` spun to the next round and
anything that measured an interval between two nearby reads measured zero.

**Which boards that reaches, and which were never affected.** A guest's clock
is the board's, so the answer is per architecture rather than per scheduler
rule:

| board | what a guest reads time from | inside a round |
| --- | --- | --- |
| `riscv-virt`, `riscv-virt-smp` | the `time` CSR and `MTIME`, both the CLINT's `mtime` | now the reader's own position, on both |
| `arm64-virt`, `arm64-virt-smp` | `CNTPCT_EL0`/`CNTVCT_EL0` | never affected: the generic timer is the core's own cycle counter divided by an integer, per processor, inside the core |
| `pc-at-smp`, `pc-apic`, `q35-linux-smp` | the TSC | the reader's own position all along, and since *[Two processors, one counter](#two-processors-one-counter)* the position rather than the charge count — which is what made two of them agree |
| every x86 board | the HPET, the ACPI PM timer, the 8254 and the local APIC's current count | now the reader's own position, on one processor and on two |

The last row was a *different* defect with a different cause, and it is worth
keeping separate: `cpu.x86` published no `TickCursor` position at all, so those
devices were caught up to a round boundary on a one-processor board exactly as
on a two-processor one. A guest latching the 8254 in a loop read the same pair
of counts and then a jump of up to 1 193 — one millisecond — on `q35` and
`pc-apic` alike, and the HPET, the PM timer and the APIC's current count stood
still for a round and jumped the same way
(`tests/x86_counter_resolution.rs`). It took two pieces, one per cause:

* **The core publishes its position** (`cpu::x86::Exec::publish_position`),
  at the four bus entry points every engine reaches, so a device reached from
  an access is caught up to the cycle the access is on. That is what fixes a
  one-processor board, through ordinary catch-up.
* **The four devices answer a read at the reader's position**, through the read
  view, because on a crystal two processors share catch-up stops at the round
  boundary by design — the same rule that made `riscv-virt-smp`'s CLINT need
  one.

The number the core publishes is **not** its cycle counter, and that is the
part most likely to be got wrong next time. x86's only cycle counter is the
TSC, which a guest overwrites with `WRMSR`, a hypervisor hand-over replaces,
and a `HLT` stops while the forest goes on counting the budget it consumed. A
live position is not capped at the round, so publishing the TSC would let one
`WRMSR` carry every device on the board arbitrarily far into the future. The
scheduler therefore records where each runnable's domain stands before every
`run` call (`TickCursor::anchor`), and the core publishes that plus the debt it
carries plus what it has charged since — the scheduler's own accounting,
re-anchored every call, which no guest instruction can reach
(`cpu::x86::exec::Position`).

Moving the published position moved something besides reads, and on purpose:
on a one-processor board **a write** now lands at the writer's cycle too, so a
timer armed mid-round starts counting where the instruction that armed it ran.
Before, it started where the round began and fired up to a round early:
measured from the arming instruction to the handler on `q35`, for a
half-millisecond alarm (12 500 cycles), APIC 3 615 → 12 646, HPET 3 450 →
12 646, 8254 3 532 → 12 662. On a crystal two processors share, nothing is
caught up inside a round, so that left the arming write landing at the round's
start and the timer still firing up to a round early — `pc-apic`: 3 659, 3 494
and 3 565 cycles. *A write view* below is what closed that.

### A write view: arming from where the writer stands

A **read** at the reader's own position moves nothing, which is why it is
allowed on a shared crystal. A **write that arms a comparator** is a different
thing: it schedules a future event, and the interval it names starts at the
instruction that wrote it. Applied at the device's own tick — the round's
start, on a shared crystal — a half-millisecond alarm fired a third of the way
into its interval.

The device may not be *moved* to the writer, and that rule is not negotiable:
the other processor on the crystal may still be at the round's beginning, and
carrying the device past it is exactly what
[`parallel-execution.md`](https://github.com/rsemu/rsemu/blob/master/docs/techniques/parallel-execution.md) forbids. So the writer's
position is carried **into** the device instead, by the same read line the
reader uses (`LazyHandle::writer_tick`, `TickCursor::tick_in`), and each device
folds it into its own arithmetic while keeping its own tick:

* the local APIC lengthens the countdown by the distance from its tick to the
  writer's, so the count expires `initial × divisor` ticks after the write
  (*Intel SDM* vol. 3A §10.5.4: "writing to the initial count register starts
  the timer");
* the 8254 delays the clock pulse that loads the counting element until the
  writer's tick, which is the "next CLK pulse" the datasheet loads a written
  count on;
* the HPET holds a counter it was told to start (`ENABLE_CNF`, §2.3.5) at its
  value until the writer's tick and counts from there, stops one it was told to
  halt at the value the writer reads, and refuses a comparator match before the
  tick the comparator was written on — a comparator is evaluated on each
  increment (§2.3.8), so one written into the counter's past waits for a wrap
  rather than matching on the way from the round's start to the writer.

What comes out is an event at an **absolute instant** ahead of every runnable
on the board, which the scheduler already knows how to wait for: a later round
ends exactly there (`Scheduler::natural_target`), every runnable executes to
it, and the round's close delivers it. Nothing fires early for anybody, because
nothing is delivered before the round that ends on its instant, and nothing was
moved in between. `writer_tick` answers `None` — the write lands at the
device's own tick, as it always did — when the writer's *own* live view is
armed on the device, which is every write on a board whose processor has its
crystal to itself; that is what keeps a one-processor board bit for bit
unchanged rather than rounding the same position a second way.

From the arming instruction to the handler on `pc-apic`, both processors on one
crystal, a 12 500-cycle alarm, before → after: **APIC 3 659 → 12 646, HPET
3 494 → 12 646, 8254 3 565 → 12 651**, which is `q35`'s one-processor column to
within the phase of the 8254's own crystal. The deterministic and the
dispatched round agree to the cycle, and `q35`'s own numbers do not move
(`tests/x86_counter_resolution.rs`, and `core::sched`'s
`an_alarm_armed_on_a_shared_crystal_fires_its_whole_interval_after_the_write`
for the arithmetic). The same program waiting for its interrupt **halted**
rather than spinning reads 12 639, 12 638 and 12 650, so the two ways of
waiting still agree to within the one `jmp $` a spinning processor is inside —
this moves where the interrupt lands, not what the counter says about it (*[A
halted processor's time-stamp counter counts the
halt](#a-halted-processors-time-stamp-counter-counts-the-halt)*).

**Which timers this was about, and which never were.** A *relative* arm is the
shape that has the defect: a countdown, a count, a `TVAL`. An *absolute*
comparator does not, because the instant it names is computed by the guest from
a counter it read at its own position, and comparing it against a counter is
the same answer wherever it is evaluated.

| board | timer | armed how | affected |
| --- | --- | --- | --- |
| `pc-apic`, `pc-at-smp`, `q35-linux-smp` | local APIC timer | initial count, relative | yes — fixed here |
| the same | 8254 counters | a count, loaded on the next clock | yes — fixed here |
| the same | HPET | comparator absolute, but `ENABLE_CNF` starts the counter | yes — fixed here |
| `riscv-virt-smp` | CLINT `mtimecmp` | absolute against `mtime` | **no**: never fired early, and `tests/smp_counter_resolution.rs` measures a mid-round arm landing on its own tick |
| `arm64-virt-smp` | generic timer `TVAL`/`CVAL` | relative, but `CNTPCT_EL0` is the core's own tick counter | **no**: the comparator lives inside the core and is evaluated against the core's own count, so an arm is at the writer's position by construction and no shared-crystal device is involved |

One bound was left standing by all of that, because it is a property of rounds
rather than of writes: **an interval that expires inside the round it was armed
in is delivered when that round closes**, on one processor as on two. The
round's target was fixed before the write, a device may not be caught up past a
runnable that has not reached the instant, and no core publishes a position
while it spins without touching the bus. `tests/smp_counter_resolution.rs` has
said so since the read view landed, and the alarm tests arm intervals that
cross a round boundary for that reason.

That bound now depends on the core. One that asks the scheduler after its
accesses ends the round on the new event instead — *[An event that appears
mid-round ends the round](#an-event-that-appears-mid-round-ends-the-round)* —
and `cpu.arm.v7m` does. `cpu.riscv` and `cpu.x86` do not ask yet, so the
paragraph above is still exactly true of every board in those tables.

What a Linux guest made of it. **Every figure names its kernel and how the
machine was driven**, because both change the answer and a figure without them
is not a figure: `rsemu run … --for 150s` is one `run_for` call, and
`tests/x86boot` — which is what `cargo test` runs — drives the same board in
one-millisecond calls. `before` is the base of this work with neither change;
`after` is both. Each board's core is declared at 100 MHz, so 100.000 is the
right answer everywhere.

| board | kernel | driven | before | after |
| --- | --- | --- | --- | --- |
| `pc64` | Debian installer (`testdata/x86/bzImage`) | `tests/pc64_linux.rs`, 1 ms calls | `tsc: Detected 99.470 MHz`, `lpj=397880` | **`100.002 MHz`**, `lpj=400008` |
| `pc64` | Gentoo `6.6.67` | `tests/pc64_linux.rs`, 1 ms calls | `97.530 MHz`, `lpj=325100` | **`100.004 MHz`**, `lpj=333346` |
| `pc64` | Debian installer | `rsemu run`, one call | `96.868 MHz`, `lpj=387472` | **`99.990 MHz`**, `lpj=399960` |
| `pc64` | Gentoo `6.6.67` | `rsemu run`, one call | `96.780 MHz`, `lpj=322600` | **`100.004 MHz`**, `lpj=333346` |
| `q35-linux` | Gentoo `6.6.67` | `rsemu run`, one call | `99.641 MHz`, `lpj=332136`, refined to `99.952 MHz`, then *"Marking TSC unstable due to clocksource watchdog"* — skewed −691 803 ns over the HPET's 480 ms — and `Switched to clocksource hpet` | **`100.004 MHz`**, `lpj=333346`, refined to `99.999 MHz`, and the TSC stays the clocksource |
| `q35-linux-smp` | Gentoo `6.6.67` | `rsemu run`, one call | `97.915 MHz`, `lpj=326383` | **`99.999 MHz`**, `lpj=333330` |

Two things in that table are worth naming rather than leaving to the reader.

**The Gentoo kernel now reads the same under both driving patterns** —
`100.004 MHz`, `lpj=333346`, to the digit — where before it read `97.530`
sliced and `96.780` whole. That is the additivity §11.6 claims, arriving at the
guest: how a caller cut its run had been worth 0.8% of the guest's idea of its
own clock.

**Each change alone was not enough, and one alone made a configuration worse.**
Publishing the core's position without *"a declined round ages nobody"* left
the sliced cells at `90.003` and `111.649` MHz — worse than the base, because
live reads inside a round expose a passive crystal that had aged through the
fragments at every call boundary, where the old round-grained reads had
averaged it away. That is why the two land as separate commits with the
scheduler one first.

The watchdog line in the `q35-linux` row is the read defect seen from inside: a
TSC that counts every cycle, checked against an HPET that moved once per round,
disagrees, and the kernel believes the HPET. `q35-linux-smp` still marked
`tsc-early` unstable at 7.5 s after both changes, skewed by about 100 ms in
508 ms — which is not a round's worth of anything, and was a different defect:
the halted counter the section below is about, now fixed.

## A halted processor's time-stamp counter counts the halt

`X86::run_budget` consumes its whole budget when `HLT` has stopped the core —
it must, or the scheduler never reaches the timer that would wake it — and it
used to charge no cycles. `State::cycles` is what `RDTSC` reads, so a guest's
TSC stood still while the board's clocks went on, and the *Intel SDM* volume 3B
§17.17.1 says the opposite: an invariant TSC "will run at a constant rate in
all ACPI P-, C-. and T-states", and `HLT` is C1. §17.17 gives this core's
family — 06H, model 0FH, which is what leaf 1 reports — a counter that
"increments at a constant rate" whatever the core is doing.

**The counter is charged the rest of the budget in one addition, where the
processor stopped executing.** A halted processor is not made to spin: the
value is computed from where the processor stands in time rather than
incremented an idle clock at a time, which is one `wrapping_add` per round that
ends halted. The same addition covers every other state that charges nothing —
wait-for-SIPI, INIT held, a shutdown after a triple fault, a core with no
address space — because Vol 3A Table 9-1 has an INIT leave the counter
"unchanged", and a counter that runs at a constant rate goes on running while
an application processor waits to be started. It is *not* the published
position: the scheduler's anchor still carries that, so a counter a guest's
`WRMSR` (§17.17.3) or an accel hand-over has moved counts on from wherever it
was put, and the budget reported to the scheduler is unchanged.

`CPUID.80000007H:EDX[8]` says so as of the same commit. It had answered zero —
the leaf did not exist — and now reports the invariant-TSC bit on any
long-mode configuration, because the claim the bit makes is one this core keeps
in every state it models. What a Linux guest on `pc64` makes of it, from its
own `/proc/cpuinfo` at a shell prompt, before and after:

```text
flags : … lm constant_tsc rep_good nopl cpuid pti
flags : … lm constant_tsc rep_good nopl nonstop_tsc cpuid pti
```

`constant_tsc` was already there — the kernel infers that from the family and
model in leaf 1 — and `nonstop_tsc` is the bit, which is the guest saying back
exactly what was fixed.

Measured on `pc-apic`, a guest halting twenty times and waking on the 8254:
the HPET moved 199 744 ticks — 499 360 cycles of that board's 25 MHz core —
while the guest's time-stamp counter moved **2 926** before and **499 481**
after. Against a timer armed for a known interval, cycles from the arming
access to the handler, 12 500 of them programmed:

| board | source | spinning | halted, before | halted, after |
| --- | --- | --- | --- | --- |
| `q35` | APIC | 12 646 | 143 | 12 639 |
| `q35` | HPET | 12 646 | 143 | 12 637 |
| `q35` | 8254 | 12 662 | 137 | 12 654 |
| `pc-apic` | APIC | 12 646 | 143 | 12 639 |
| `pc-apic` | HPET | 12 646 | 143 | 12 638 |
| `pc-apic` | 8254 | 12 651 | 137 | 12 650 |

The spinning column is the reference: a processor that spins through the wait
charges every cycle by executing it, and a halted one now agrees with it to
within the one `jmp $` the spinning processor is in when the interrupt arrives.
**`pc-apic`'s two columns were 3 659, 3 494, 3 565 and 3 650, 3 487, 3 562 when
this was measured**, and both moved for the reason *[A write view](#a-write-view-arming-from-where-the-writer-stands)*
above gives: on a crystal two processors share the arming write used to land
where the round began, so the interval was short by wherever in its round it
was armed. That moved the interrupt rather than the counter, which is why
halting agreed with spinning on those rows before and agrees with it now. An
application processor's first `RDTSC` after its Start-Up read **28** before and
1 220 717 against the bootstrap processor's 1 200 272 after. All three are in `tests/x86_counter_resolution.rs`; the ledger
entry that asserted the old answer is gone with them.

### The `tsc-early` watchdog skew was this, and it is gone

The previous section left this as *plausible but unproven*, on the evidence
that charging the TSC through `HLT` left one `pc64` boot byte-identical. That
evidence was sound and the conclusion drawn from it was too narrow: **`pc64`
is the one board here that cannot show the defect**, because it is the one
board with no HPET. Its watchdog is `refined-jiffies`, which counts the
guest's own timer ticks — a reference the guest derives from inside itself,
and one that a tickless guest reconstructs on waking rather than being
interrupted for. A board with an HPET gives the kernel a counter *outside* the
processor to check against, and there the halt shows at once.

What was measured is that division, not a mechanism: the skew appears on
`q35-linux-smp` and not on `pc64`, on the same kernel, with only this change
between the two columns. Why the jiffies reference moves with a stopped TSC
rather than against it is an inference from that; no kernel source was read
(`ROADMAP.md` §1).

`rsemu run q35-linux-smp --media kernel=… --media initrd=… --for 150s`, one
call, the halted-TSC change the only difference:

| kernel | before | after |
| --- | --- | --- |
| Gentoo `6.6.67` | `Clocksource 'tsc-early' skewed -105614925 ns (-105 ms) over watchdog 'hpet' interval of 507122600 ns (507 ms)`, `Marking TSC unstable due to clocksource watchdog`, `Switched to clocksource hpet` | no watchdog line; `Refined TSC clocksource calibration: 99.999 MHz`, `Switched to clocksource tsc` |
| Debian `6.12.94` | `skewed -343554052 ns (-343 ms) over watchdog 'hpet' interval of 479135700 ns (479 ms)`, TSC marked unstable | no watchdog line |

The skew is the halt, to the fraction. The marking lands at 7.5 s of guest
time, two lines after `smpboot: x86: Booting SMP configuration: #1` — the
bootstrap processor was, at the time these runs were made, waiting for an
application processor that never reported alive — and −105 ms in 507 ms is a
processor that was halted 21% of that window. The Debian kernel idles harder
in the same window and lost 343 ms of 479.

One thing those runs print that is **not** this and was not fixed by it:
`CPU1 failed to report alive state`, ten seconds later, identically before and
after. It was recorded here because these runs are where it was seen, not
because it belongs to this section — and it has since been **found and fixed
somewhere else entirely**: `EFLAGS.ID`, bit 21, had no storage in `cpu::x86`,
so the identification probe of *Intel SDM* Vol 1 §3.4.3.3 — push the flags,
flip bit 21, pop, push, compare — answered *this part has no `CPUID`*. A Linux
application-processor trampoline asks that question in the real mode a Start-Up
leaves a processor in, and the bootstrap processor's own path never asks, so
one processor booted fine and the second halted four kilobytes into its own
trampoline with `EAX` holding a no-long-mode return. The board
now prints `smp: Brought up 1 node, 2 CPUs` interpreted;
`tests/pc_apic_smp.rs`'s
`the_started_processor_finds_its_own_cpuid_and_long_mode` is the ROM-free
statement of it and `docs/platforms/q35-linux.md` has the hunt.

`pc64` is byte-identical before and after, to a shell prompt and 400 seconds of
guest time idling at it, on both kernels — for the reason above, not for want
of halting: the register dump at the end shows a TSC-derived register holding
`0x1d498c8f00` before and `0x42e4e42b00` after, which is the idle time the
counter had been dropping.

### What counting the halt cost

**On a workload that never halts, nothing.** `publishing_cost_workload` on
`q35` under callgrind, the interpreted load/add/store loop that reaches no
clock and runs to the same state hash `0xad8ee3eed4080384` on both builds:
1 552 215 024 → 1 552 786 417 host instructions, **+0.04%** — the halted branch
is never reached and what is left is where the compiler put the code.

**On one that halts constantly, it is not separable from the guest.** `pc64`
with the Gentoo kernel to a shell prompt and 400 guest seconds idling at it,
the two builds run side by side so they share the host: 237.7 s → 240.2 s of
user CPU in one pair and 229.6 s → 232.1 s in the second, **+1.1%** both times.
The addition is one `wrapping_add` per idle round — a round is a millisecond of
guest time, so that is nowhere near 1% of anything — and the same runs show the
guest itself doing about 1% different work: the console is byte-identical, but
a loop counter in the final register dump reads `0x23284` before and `0x22ce4`
after. A guest whose clock no longer stops while it idles does not idle
identically, which is the point of the change rather than a cost of it.

## Two processors, one counter

The row above says the time-stamp counter was "never affected" by the reads
defect, and that was true of *resolution*: `State::cycles` moved with every
charge, so a guest reading it twice a few cycles apart saw it move. It was not
true of **agreement**. The first `q35-linux-smp` boot that brought both
processors up interpreted printed:

```text
[   25.059111] TSC synchronization [CPU#0 -> CPU#1]:
[   25.059111] Measured 22 cycles TSC warp between CPUs, turning off TSC clock.
[   25.059653] tsc: Marking TSC unstable due to check_tsc_sync_source failed
[   37.056250] clocksource: Switched to clocksource hpet
```

A kernel will not use the counter until its processors have read it against
each other under a lock, and *Intel SDM* volume 3B §17.17.1 is what entitles it
to expect them to agree: an invariant TSC is driven by the crystal and
"synchronized across all processors". One cycle backwards costs the
clocksource, and `sched_clock` with it — which is why `printk` timestamps
freeze at the switch.

### The two causes are both the scheduler's

**The overrun.** A processor is charged whole instructions, so the last one of
a round runs past the end of its grant. The scheduler is told the grant was
spent and carries the rest into the next round as `State::debt` — but `RDTSC`
read the raw charge count, which had it. A running processor therefore stood
up to one instruction ahead of its own clock domain while a parked one, charged
its budget exactly, stood where the domain did. That is the 22.

**The turn.** Two runnables on one crystal take turns: each is offered the
whole round *from its own position* and executes it before the next one starts
(*[Each runnable has a position of its own](#each-runnable-has-a-position-of-its-own)*),
so the one that goes second spends its turn at positions the first has already
passed. Its guest code runs after the first's — it sees its stores and takes
the lock it released — and read a counter that had gone backwards since, by up
to a whole round. Logging every `RDTSC` this board executes around that line
shows both sizes in the same twelve milliseconds: 5, 4, 3, 22, 1 and 20 cycles
from the first cause, 24 170, 47 116 and 80 455 from the second.

The first is a counter that is not its processor's position. The second is a
position that is not a time — the guest ordered two reads that virtual time
does not order the same way, which no per-processor counter can answer.

### What the counter is now

```text
RDTSC = max(own position, the crystal's counter) + what a WRMSR moved it by
```

* **Own position** is where this processor stands in its clock domain: its
  charge count less the debt it carries, capped where the round's grant ends
  (`cpu::x86::exec::State::tsc`, `Position::ceiling`). Neither end of an
  instruction that overran shows, so at every round boundary the counter reads
  the domain's own count and two processors on one crystal are equal by
  construction. A halted processor is unchanged: it is charged the budget it
  did not execute, exactly as before, so its counter counts the halt
  (§17.17.1).
* **The crystal's counter** is one number per crystal, shared by every runnable
  that ticks at the same rate off the same oscillator
  (`core::sched::TickCursor::shared_counter`, `Scheduler::ticks_alike`). A read
  never returns less than the last value that counter gave anybody on it, so
  the processor that is behind reads what its neighbour read. Nothing but a
  guest reading the counter moves the mark and no read can pass the end of the
  round, so what this distorts is bounded by what the guest has looked at and
  by one round — and a processor's own reads stay monotone, since the mark only
  grows.
* **A `WRMSR`** (§17.17.3) and an engine hand-over (`X86::set_cycles`) move the
  counter and not the processor: both go through the same position, so the
  value written is the value read back and counting goes on from there at the
  crystal's rate.

`State::cycles` keeps its old meaning — clocks charged — because that is what
the cycle tables, the differential harness and `X86::cycles` measure against.
The counter a guest reads is now a function of it rather than it.

### What it cost, and what moved

`rsemu run q35-linux-smp --media kernel=… --media initrd=… --for 150s`, Gentoo
`6.6.67`, one call, this change the only difference:

| | before | after |
| --- | --- | --- |
| synchronisation | `Measured 22 cycles TSC warp between CPUs, turning off TSC clock`, `Marking TSC unstable due to check_tsc_sync_source failed` | no line at all |
| clocksource | `Switched to clocksource hpet` | `Switched to clocksource tsc-early`, and at `--for 400s` — where this board's refinement lands, four guest seconds to the kernel's one — `Refined TSC clocksource calibration: 100.000 MHz` and `Switched to clocksource tsc` |

`tests/x86_counter_resolution.rs`'s
`two_processors_on_one_crystal_read_one_time_stamp_counter` is the ROM-free
version of the kernel's own check, hand-assembled on `pc-apic`: both processors
take a spinlock, read `RDTSC` and compare with what the last holder read. The
worst backward step is **24 188 cycles** without the change and **0** with it,
over a run in which the lock changes hands twenty-eight times, and neither
processor's own reads ever move backwards.

Under callgrind, on workloads that retire identical guest work:

| workload | before | after | |
| --- | --- | --- | --- |
| `publishing_cost_workload` — a load/add/store loop that reads no clock, same state hash `0xb8ce224db26ec796` on both | 1 568 218 174 | 1 568 509 522 | **+0.019 %** |
| `counter_read_cost_workload` — two million `RDTSC`s and nothing else | 10 805 670 240 | 10 867 859 481 | **+0.58 %**, 31 host instructions a read |

The first is the hot path, and nothing in the change is on it: what an
instruction which is neither `RDTSC` nor `RDMSR` pays is one more store per
scheduler round. The second is the counter path itself, paying for the cap, the
subtraction and one `fetch_max` on the crystal's counter.

One measured figure in the tests moved. The alarm table — cycles from the
instruction that arms a timer to the handler's `RDTSC`, against 12 500
programmed — had a *spinning* processor reading seven to nine cycles more than
a *halted* one, and the two now agree to the cycle: `q35` APIC 12 646 → 12 639
against 12 639 halted, HPET 12 646 → 12 637 against 12 637, 8254 12 662 →
12 654 against 12 654, and the same on `pc-apic`. The interrupt ends the round
it is delivered in and the spinning processor is inside a `jmp $` when it
arrives; the cycles of that jump charged past the grant used to show in its
counter and no longer do. `ONE_JUMP` is still the slack the test asserts
within — it is the bound on what a spinning processor can be inside, not a
number that was measured.

## What publishing a position cost

The cost, measured under callgrind on `publishing_cost_workload` in
`tests/x86_counter_resolution.rs` — an interpreted load/add/store loop on `q35`
that reads no clock, so both builds execute the same guest instructions to the
same state hash, `0xad8ee3eed4080384` — is 294 587 629 → 297 447 645 host
instructions for the scheduled run, **+0.97%**: +0.72% in the core, publishing
at the loop's two data accesses and advancing the origin once per step, and
+0.26% in the scheduler, which now builds read views because four devices ask
for them. Instruction fetches do not publish (`Exec::fetch_read`); the first
cut did, and cost +6.4%.

*"A declined round ages nobody"* costs nothing measurable on the same
workload — 294 589 389 host instructions at the base against 294 587 629 with
it, which is noise — because it removes work rather than adding any: a
declined round now converts no trees at all.

Three things follow:

* **Every runnable executes the rate its board declares**, on every board,
  in both modes; the table above reads 100 % in every row.
* **A tree with one runnable is unchanged to the bit.** The runnable moves,
  the tree follows it to the same unit, and every committed frame hash of a
  uniprocessor board is identical.
* **A slow runnable on a fast crystal needs no floor.** The share needed one:
  an 8042 at 1 193 Hz beside an 8086 (`tests/vnc_input.rs`) was offered half
  of the 1.19 ticks a 1 ms round owes it, which is zero, and a one-tick floor
  was the repair. Offered its own clock's whole span, it gets every tick in
  the round that owes it.

A lead survives a snapshot: `save_clocks` writes the domain's tick count as
always and, only when some domain has one, a trailing section with the lead in
units. A machine with at most one runnable per crystal never has one, so its
bytes — and every committed state hash — are what they were.

### What the counter still cannot say

A runnable that *stops consuming* holds its crystal back, since the tree
stands at the slowest runnable on it — exactly as a tree with one runnable has
always stood wherever that runnable stopped. Every core here consumes its whole
budget when halted, waiting for an interrupt or switched off, so what this
takes is a core that returns nothing for ever.

## An event that appears mid-round ends the round

A round's target is fixed before any runnable executes, from the events the
machine's devices have at that moment. A guest write that *starts* something —
`CR1.CEN` on a timer, a comparator, a frame — gives a device an event the round
was not bounded by, and a lazily advanced device is delivered its own events at
a round's end. So the event waited for the end of the round it was created in.

Measured on `stm32l476`, whose firmware in `tests/stm32l4_board.rs` enables
TIM2 for an update every 250 µs six microseconds after reset — its
twenty-fourth core clock at 4 MHz — inside the first one-millisecond round — update interrupts handled, counted from reset,
with the machine run to each instant by `Machine::run_until`:

| after | an update every 250 µs from the write | before | now |
| --- | --- | --- | --- |
| 1 ms | 3 | **0** | 3 |
| 2 ms | 7 | **4** | 7 |
| 3 ms | 11 | **8** | 11 |
| each ms after | +4 | +4 | +4 |

Zero in the first millisecond because TIM2 was first caught up when the round
ended, and three short for ever after because the four periods that had
elapsed by then arrived as *one* update: a timer's flag is a level, and four
overflows set it once. The rate was right from the second millisecond, since
by then each update was an event the scheduler knew about before the round
began; the count never recovered. Any lazily advanced device armed in the
middle of a round behaved this way, on every board.

(The same firmware driven a millisecond at a time by `Machine::run_for` read
0, 3, 7, 11 before. That is the same defect seen a quarter of a millisecond
earlier: a span is rounded to the timeline's unit before it is added, so the
*n*-th call's deadline falls a few units short of the *n*-th grid point and
declines the round that ends on it.)

### The mechanism: a stop the core honours through its budget

One rule: **an event that comes into existence during a round becomes that
round's end**, and it gets there through the one thing every engine of a core
already agrees on.

1. A guest access to a lazily advanced device sets that device's bit in a
   **touch mark** (`LazyHandle::sync`). A device whose event moves without an
   access to it — a clock gate another device's register opened — sets its own
   (`LazyHandle::event_moved`).
2. After every access that left for the address space, the core asks
   **`TickCursor::settle`** — or, as `cpu.arm.v7m` does, the `Stops` it took
   from `TickCursor::stops` at the top of the `run` call, which is the same
   question without finding the view again each time. With the mark clear,
   which is every RAM access, that is two loads and a branch. Otherwise the
   touched devices are asked for their next event, each one that has moved
   since it was last looked at is converted into the core's own ticks through
   a **stop view** — the lines a read view carries, the core's own position
   expressed in each device's ticks, read backwards and rounded up — and the
   earliest one that falls inside the budget is the answer.
3. The core **lowers its allowance** to that tick and carries on. It stops at
   the first instruction boundary at or past it, exactly as at a budget's end:
   it reports the stop as consumed and carries the overrun as debt.
   (`cpu.arm.v7m` keeps the allowance in the step itself, `Exec::room`, so
   that the rare path can lower it and the stretch loop tests nothing new.)
4. The scheduler sees a runnable that was told to stop and did, and **moves
   the round's target in** to the instant that runnable stands on
   (`Scheduler::run_quantum_deterministic`). The target only ever moves in and
   never below the stopping runnable's position. The round closes there and
   the event is delivered where every round delivers one.

**The budget test is what stops the core, and that is the whole point.** An
earlier attempt re-read the cached deadline from inside `TickCursor::set` after
an access, so the device was caught up from the cursor at the new instant. It
fixed the timer and broke `tests/engine_longrun.rs`: an interpreter publishes
its position at every fetch and a translated block never fetches, so where the
re-read landed was not the same instruction in each. Every engine compares its
allowance at guest instruction boundaries — it is the pattern
`cpu::arm::a64::engine` uses for its timer edge, and the invariant
`cpu::x86::exec` states for a deadline: it is engine-safe only because the
round ends no later than it. So the *access* is where the stop is computed and
the *budget* is what acts on it.

A core that never calls `TickCursor::stop_at_new_events` is given no stop
view, `settle` answers `None`, and it is scheduled exactly as it was. That is
`cpu.riscv` and `cpu.x86` today, and every other core in the tree.

### Two runnables on one crystal

The stop view is built on a shared crystal too, where there is no live view,
and that is where it matters most: such a crystal's devices are caught up only
at round boundaries, so a round boundary is the only place an event can be
delivered on time. What it cannot do is un-run a runnable. Two runnables take
turns, each executing the round from its own position, so the one whose turn
came *before* the processor that created the event has already run to the end
the round was planned with. It keeps that lead in its own domain — it is
offered nothing until the machine reaches it — and it sees the event late.
That is inherent in taking turns and bounded by one round;
`core::sched`'s `a_timer_started_on_a_shared_crystal_ends_the_round_in_either_order`
holds both rotation orders. (Two processors that are *coupled* are bounded
by a slice instead — *[What one processor does to
another](#what-one-processor-does-to-another)*.)

`ThreadingMode::Parallel` is unchanged: every runnable is already in flight
towards the planned target, there is no instant to pull the others in to that
some have not passed, and no stop view is built. An event that appears
mid-round is delivered at the round's close there, as it was in both modes.

### `reached`: a round can end before an instant virtual time is already at

`Machine::run_until` declines a round its deadline falls inside (*[A declined
round ages nobody](#a-declined-round-ages-nobody)*): virtual time moves to the
deadline and nothing executes. When that round then runs and ends early, it
closes *before* the instant virtual time already stands at. Virtual time does
not go back — a caller was told it had got there — but the machine's clocks
stand at the round's end, and a device's event between the two instants is
still ahead of every runnable.

So the scheduler keeps **`reached`**, the instant the last executed round ran
to, beside `now`: a round's close sets `reached` to its target and `now` to the
later of the two, and what is *due* — `Scheduler::lazy_deadline`, the delivery
`sync_lazy_devices` makes, the queued events a round's close pops — is
measured against `reached`. A declined round
brings `reached` up to `now` with it, which loses nothing: no event lies in the
interval a decline skips, or the round would have ended there. That is what
makes a run cut at 300 µs, inside the round TIM2 starts in, reach the state
hash of the same run taken whole
(`a_run_cut_inside_the_round_tim2_starts_in_is_the_run_taken_whole`).

Two consequences, both handled and both worth knowing:

* **Snapshots.** `reached` is written to the scheduler chunk only when it
  differs from `now`, the way a lead is written to the clock chunk only when
  there is one, so every snapshot taken anywhere else keeps its bytes and its
  hash. Stops, stop views and the touch mark exist only inside a `run` call and
  are in no snapshot. The `frontier` below is written after it, only when it
  differs from `reached`.
* **Record/replay.** An input is stamped at the round top that drains it and
  replayed at the first top that has reached its stamp, so the stamp has to be
  an instant every slicing of the run agrees on, and virtual time is not one: a
  declined round moves it to the caller's deadline with nothing executed, so a
  finely sliced run has round tops a run taken whole does not. Stamped with
  virtual time, a byte posted at such a top was replayed by a coarser slicing
  one round late — measured on the `stm32l476` with TIM2 re-arming itself in
  one-pulse mode, where a run replayed at one call per 250 µs diverged from its
  5 µs recording at the first byte posted inside a declined round. The
  scheduler therefore keeps **`frontier`**, where the last round that executed
  ended (`Scheduler::frontier`): `reached`, except that a declined round leaves
  it alone. The machine drains the recorder **once per frontier** and stamps
  the input with it (`Machine::pump_inputs`): input posted while the machine
  stands still waits for the next round to execute. `tests/stm32l4_replay.rs`
  records at 5 µs slices across a run that takes a mid-round stop nearly every
  period (`Scheduler::mid_round_stops` counts them) and replays at 5 µs, 7 µs
  and 250 µs to one timeline. A recording made before this, of a run that was
  stopped inside a round, carries stamps no top reaches the same way and will
  not replay.

### An idle runnable does not share its crystal

Stopping on the event fixes *when it is delivered*. On an STM32 board it did
not yet fix *where the timer started counting from*, and the reason is the
section above this one: `st.dma` is a bus master and therefore a runnable, on
the processor's crystal, so every STM32 board had two or three runnables on
one crystal and no live view of anything. A register write landed at the tick
the device was last caught up to — the round's start — and `st.tim` counted
its period from there, up to a round early against the instruction that set
`CEN`.

A DMA controller with no channel enabled is not a second processor. It reads
nothing, and nothing but a write to its own `CCRx`/`SxCR` can change that. So
a runnable may say it is idle (`Runnable::idle`, `Device::run_idle`): the
deterministic round asks once, before anything executes, leaves such a runnable
out of the crystals it counts as shared, and moves its domain on by its whole
budget without calling it — which is what its `run` reported anyway. Sampled
once and held: a processor that sets `EN` part-way through a round finds the
controller at work from the next round on, whichever of them the round-robin
ran first.

With no channel enabled the processor has its crystal to itself, its accesses
catch each device up to the cycle they happen on, and TIM2's first update on
`stm32l476` lands 1 000 timer clocks after the `str` that enabled it rather
than 1 000 after the round began
(`tim2_counts_its_first_period_from_the_instruction_that_enables_it`). While a
channel *is* enabled — a circular receive buffer under a UART, say — the board
is back on a shared crystal for as long as it stays enabled, with the arming
phase that implies; `LazyHandle::writer_tick` is the route out of that, and
`st.tim` does not take it yet.

### What it cost

Measured against the tree before any of it, on `benches/board_realtime` and
`rsemu-cpu-arm/benches/v7m_dispatch`, release builds, both binaries kept and run side by
side.

**Host instructions, under callgrind** — the number that does not depend on
what else the host is doing. For the board rows it is taken *by difference*:
the run at 130 ms of virtual time less the run at 30 ms, so start-up and
warm-up cancel and what is left is 100 ms of steady state. That matters here
more than usual, because these boards now boot differently: over the first
50 ms a `stm32wb55` row retires about 6 % more guest instructions than before
— every function of the interpreter grows by the same 6.1 % — which is what
the firmware's clock switches each landing a round earlier would look like,
`st.rcc`'s oscillator and PLL deadlines being events it takes on mid-round.
That cause is inferred from the profile and was not isolated. Either way a
whole-run count would have charged it to the scheduler.

| row | before | after | |
| --- | --- | --- | --- |
| `stm32f407` `busy` | 4 260 019 524 | 4 299 802 841 | **+0.93 %** |
| `stm32wb55` `systick` | 1 746 111 624 | 1 761 492 889 | **+0.88 %** |
| `stm32wb55` `tim` | 1 763 484 334 | 1 789 300 966 | **+1.46 %** |
| `stm32wb55` `poll` | 2 214 707 858 | 2 370 263 592 | **+7.02 %** |
| `stm32f407` `poll` | 5 731 702 675 | 6 135 858 312 | **+7.05 %** |
| `stm32wb55` `busy-msi`, per 1 000 ms (1 100 less 100) | 1 063 766 566 | 1 079 523 900 | **+1.48 %** |

The bare core, with no scheduler behind it and so nothing to ask
(`v7m_dispatch --guest … --insns`, 3 M less 1 M, both doors together): `alu`
+0.46 %, `mem` +0.46 %, `call` +0.55 %, `mmio` +0.50 %, `systick` +0.45 %,
`fp` +0.26 %. That benchmark's three `stm32wb55` rows together, 130 ms less
30 ms: 8 044 216 341 → 7 992 410 959, **−0.64 %** — its `poll` reads a GPIO
port, which is not lazily advanced and so is never asked about, and the two
DMA controllers are no longer called. By wall clock, five alternating passes
of five runs, the medians: `busy` 91.29 → 90.59 M cycles a second, `poll`
75.47 → 74.84, `busy-ram` 91.63 → 90.45, about one per cent each with the
ranges overlapping.

So a row that reaches no device pays about one per cent, which is the two
loads and a branch after each data access — and one and a half on the 4 MHz
`busy-msi` row, where a round is sixteen times fewer guest cycles and the
view built for it each round is a larger share. **The `poll` rows pay seven**, and
that is the mechanism rather than an accident of it: the loop is two device
reads, and after each one the device is asked for its next event under its
slot's lock (`Stops::settle_touched` 2.4 % of the run, `LazySlot::next_event_tick`
1.3 %, the core's own out-of-line half 0.6 %). Nothing is converted — the
event has not moved, and the view remembers that — but the question has to be
put, because a read is allowed to move it.

**Wall clock**, `board_realtime --runs 5 --millis 500`, three interleaved
passes of each binary: the median of the three pass medians, in millions of
guest cycles a wall second, with the lowest and highest of all fifteen runs.
The host was shared, and the spread says so; read these beside the table
above, not instead of it.

| row | before | after | |
| --- | --- | --- | --- |
| `stm32wb55` `busy-msi` | 90.57 (88.55–91.02), 22.64× | 82.12 (52.51–85.22), 20.53× | −9.3 % |
| `stm32wb55` `busy` | 94.70 (90.93–95.53), 1.480× | 95.38 (92.71–96.41), 1.490× | +0.7 % |
| `stm32wb55` `systick` | 94.48 (93.85–98.73), 1.476× | 93.88 (90.44–96.64), 1.467× | −0.6 % |
| `stm32wb55` `tim` | 91.33 (90.79–92.82), 1.427× | 90.95 (85.89–93.21), 1.421× | −0.4 % |
| `stm32wb55` `poll` | 47.22 (44.27–47.58), 0.738× | 43.54 (41.79–44.31), 0.680× | **−7.8 %** |
| `stm32f407` `busy` | 104.07 (95.88–104.67), 0.619× | 101.01 (96.83–102.63), 0.601× | −2.9 % |
| `stm32f407` `systick` | 99.40 (95.05–101.93), 0.592× | 97.02 (94.53–99.52), 0.578× | −2.4 % |
| `stm32f407` `tim` | 99.14 (97.81–100.01), 0.590× | 94.85 (85.00–96.33), 0.565× | −4.3 % |
| `stm32f407` `poll` | 46.97 (45.91–47.10), 0.280× | 42.38 (41.52–43.60), 0.252× | **−9.8 %** |

Against the bar — a 64 MHz `stm32wb55` at or above real time — `busy`,
`systick` and `tim` are where they were, about 1.4–1.5×. `poll` was below it
and is further below it: 0.74× to 0.68×.

**`busy-msi` is slower by more than its instructions say, and why was not
found.** The row is a 4 MHz core, so a round is 4 000 guest cycles rather than
64 000 and whatever a round costs is sixteen times the share. Its instruction
count moved by 1.5 %, which is some 15 800 host instructions a round. Its
wall clock, measured on that row alone — ten alternating passes of
`--runs 3 --millis 3000`, the ten medians of each binary, taken twice an hour
apart — read 89.10–95.82 and 93.63–98.86 before (medians 93.8 and 97.8) and
83.59–88.63 and 85.53–91.45 after (medians 86.8 and 89.9): **−7.5 % and
−8.1 %**, some three and a half microseconds a round.

A build with everything but the last of the changes above (the stop view
taken once per call) sat between them both times: 79.79–91.83 and
90.62–94.04, medians 89.4 and 93.1. Its instruction count for the row was
*higher* than the final one — +3.98 % over the base against +1.48 % — so the
last change removed 2.4 % of the row's instructions and cost it three per
cent of its speed. Part of the whole, then, arrived with the live view: a
round on this board now arms and disarms seventeen lazily advanced devices,
each under its own lock, where before it armed none, and lock-prefixed
operations weigh more in time than in a count of instructions. The part that
arrived with a change which removed instructions a count cannot explain at
all; code placement is the usual suspect and was not shown to be it. At 22×
real time the row is nowhere near the bar; it is recorded because it is the
row a board with many short rounds would resemble.

**The `tim` row changed character, slightly.** Its rounds were bounded by
TIM2's updates before and are now; what moved is their phase. `--census`, over
200 ms:

| | rounds per virtual second | ended by the grid | ended by TIM2 | smallest core budget |
| --- | --- | --- | --- | --- |
| before | 10 845 | 200 | 1 969 | 0 ticks |
| after | 11 000 | 200 | 2 000 | 632 ticks |

TIM2 is programmed for 10 kHz, so 2 000 updates fall in the window. Before,
1 969 of them ended a round and some rounds were issued with an empty budget;
now every one of the 2 000 ends a round of its own and the smallest budget is
632 ticks — 155 more rounds a virtual second. What the timer counts from
moved, from the start of the round it was enabled in to the instruction that
set `CEN`, and with it where its updates fall against the scheduler's grid;
which of those accounts for the 31 was not worked out. The extra rounds, and
the views now built for each round, are where the row's 1.5 % is expected to
be; it was not broken down further.

## What one processor does to another

Everything above is about a processor and a *device*. Between two
**processors** on one board the round had nothing to say, and what happened
followed from taking turns: each runnable executes a round in one turn, from
its own position, one after the other. A wire is not a lazily advanced
device — it is delivered the moment it is driven — so when processor A
raises an interrupt line of processor B a third of the way into a round,

* B, if its turn comes **after** A's, finds the line raised from the first
  instruction of a turn that starts where the round did: a third of a round
  *before* A raised it;
* B, if its turn came **first**, has already executed to the round's end and
  finds it there: two thirds of a round *late*.

Which of the two alternates with the round-robin. That is how every
multiprocessor board here delivers an inter-processor interrupt — a GIC SGI
on `arm64-virt-smp` and `alphard-navi`, a local-APIC IPI on the x86 boards,
a CLINT `MSIP` on `riscv-virt-smp` — and a kernel boots on all of them,
because an operating system's IPIs are asynchronous requests with no
deadline a millisecond could miss. Firmware on a two-core microcontroller is
different: an RP2350's cores hand work to each other through an inter-core
FIFO, wake each other with `SEV` after every unlock, and time what comes
back. Measured on `rp2350a`, pico-sdk 2.2.0, a millisecond round
(`tests/fixtures/rp2350-sdk/multicore.c`):

| | uncoupled | coupled, a 300-cycle slice |
| --- | --- | --- |
| a round trip through the inter-core FIFO | 1 331 840 ns | 312 ns |
| an item through a `queue_t`, blocking at both ends | 333 478 ns | 1 123 ns |
| a semaphore released to a core blocked on it | −1 to 73 µs | 0 µs |
| a mutex, the same | −1 to 36 µs | 0 µs |
| `multicore_lockout_start_blocking`, victim asleep | 1 800 µs | 3 µs |
| the same, victim executing | 673 µs | 3 µs |
| core 1's `sleep_us(700)`, worst overrun | 1 300 µs | 0 µs |

(The last row is two hops: core 1's alarm lives in core 0's pool, so it
forces an interrupt on core 0 to arm it and is woken by core 0's `SEV` when
it fires. A negative time is a waiter that read the clock before, on the
releaser's clock, the lock was released.)

### Coupling

A runnable asks to be **coupled** at realize (`TickCursor::couple`), and the
deterministic round then applies four rules to the ones that asked. A
machine none of whose runnables asks is scheduled exactly as before.

1. **An input another runnable changes is held back, and the round ends
   there.** While a coupled runnable waits for its turn, its input pins ask
   before they apply a change (`TickCursor::hold_input`). The answer is
   *hold*: the change is kept aside, and the runnable that drove the wire is
   told to end its turn — through the stop it already honours, a bit in the
   touch mark that `Stops::settle` reads after every access, so a core pays
   nothing new for the question. The round's target moves in to where it
   stopped, the waiting runnable executes up to that instant on the inputs
   it had, and the held ones are let go as the round closes. It finds them
   at its first instruction after: where the hardware shows them.
2. **A sleeper takes its turn last** (`Runnable::parked`). A processor in
   `WFI`/`WFE` with nothing pending executes nothing until an input changes,
   so running it after everybody else means every change to its inputs comes
   out of a turn that is over, and rule 1 delivers each on its own cycle. A
   sleeper says when it will wake of its own accord — SysTick's interrupt —
   and that bounds the round, so a runnable asleep at the top of a round is
   asleep for all of it. A change that cannot wake it (an interrupt it has
   not enabled, a line falling) is held without ending anybody's turn: it is
   let go with whatever does wake it, at the same close.
3. **Going to sleep ends the round, if somebody awake has yet to run**
   (`Stops::park`). Otherwise the processor would sleep on to the round's
   target, past the instant at which the one waiting for its turn is about
   to wake it. From the next round on it is a sleeper and rule 2 applies.
4. **Two coupled runnables awake on one crystal are at most a slice apart.**
   The round ends a slice past the hindmost of them. This is the rule that
   costs something, and it is there for what the first three cannot reach.
   A signal to a processor that is executing and has already had its turn
   arrives a slice late at most. And memory is not an input: a spin lock, a
   queue's read pointer, a flag one core stores and the other polls are seen
   by whichever core's turn comes second as they will be up to a slice into
   its own future. Two processors that both execute can be made exact only
   by running them in lock-step, and a slice is how near to that is paid
   for.

Two refinements that are not rules of their own. A runnable that has just
signalled another **goes first in the next round**, in place of the
round-robin's choice: what a processor does after waking another is, nearly
always, wait for the answer, and run first it goes to sleep within a few
instructions (rule 3) and is then woken exactly (rule 2); run second it
would read the answer out of memory before, on its own clock, it had been
given. The round-robin's position is the one piece of turn-taking state a
snapshot carries, so a resumed run takes the same turns. And what is held
back is where each input **stands**, not the writes that got it there
(`cpu::arm::v7m::Gate`): a device is not held back with its wire, so the
waiting core may pop the FIFO whose interrupt was on its way, and a queued
"raise" replayed after that would leave the line high with nothing driving
it.

None of this needs a rollback, and none of it is a guess. Every decision is
a function of machine state at the top of a round or at a guest instruction
boundary, so the same inputs give the same rounds and the same state hash —
with idle skipping on or off, because `parked` is asked about the core's
state and not about how it gets through a sleep
(`tests/rp2350_crosscore.rs`, which holds all of it on an inline two-core
board; `benches/rp2350_realtime.rs` on the real one).

### What it achieves, in cycles

`tests/rp2350_crosscore.rs`, two Cortex-M33 cores at 150 MHz whose SysTicks
were started together, the sender logging its own just before it signals and
the receiver its own as soon as it notices; 48 signals each, from either
core, at phases all over a round:

| | uncoupled | coupled |
| --- | --- | --- |
| `SEV` to a core in `WFE` | 5 925 – 281 961, or before it was sent | 5, every time |
| FIFO write to the handler of a core in `WFI` | the same spread | 26, every time |
| `TIMER.INTF` written by one core, handled by the other | the same spread | 27, every time |
| either interrupt, to a core that is executing | the same spread | 26 – 317 |
| a word in RAM, to a core polling it | | 270 before to 302 after |

Five cycles is the sender's `stmia` and `sev` and the receiver's wake and
load; twenty-six adds exception entry. A round is 150 000.

### What it costs

A round for every hand-off, and a round a slice while two coupled
processors are both awake. `benches/rp2350_realtime.rs`, host seconds for
ten seconds of guest time, idle skipping on, the board with its flash
mapped (`rp.qmi`'s fast path), uncoupled (`--interleave 0`) and as shipped:

| row | uncoupled | coupled at 300 |
| --- | --- | --- |
| `hello`, both cores asleep | 0.031 | 0.031 |
| `system` | 0.042 | 0.043 |
| `timing`, core 1 in `sleep_us(700)` bursts | 0.37 | 0.82 |
| `perf_sleep` | 0.11 | 0.15 |
| `perf_pwm`, a 10 kHz interrupt on core 0 | 0.22 | 0.28 |
| `perf_busy` | 20.8 | 20.7 |
| `perf_compute`, core 1 never launched | 14.2 | 14.3 |
| `perf_dual`, both cores computing | 27.9 | 34.8 |
| `perf_pingpong`, a word round the FIFO for ever | 0.037, for 7 500 trips | 218, for 30 million |

(`perf_busy` and `perf_compute` are from runs taken back to back, three
seconds each, scaled; a shared host moved single runs of them by a tenth.)

A core computing beside one that sleeps pays nothing. The rows that sleep
pay for the rounds their hand-offs now end — `timing`, whose core 1 goes
through core 0's alarm pool and back seven hundred times a second, the most
— and stay many times faster than the hardware.

**The slice is what `perf_dual` pays for, and it is a quarter of that row.**
A round costs about two microseconds of host time on this board whatever
the interpreter does with it, and two cores at 150 MHz in 300-cycle slices
are half a million rounds a guest second. Against the uncoupled board, over
three seconds: a slice of 1 500 cycles +9 %, 600 +11 %, 300 +23 % (+25 %
over ten), 150 +49 %. Before the flash was mapped the interpreter was a
third as fast and the same rounds were a third of the share — 300 measured
under a tenth. What the slice buys is the `queue_t` row of the first table
— 2 705 ns an item at 1 500, 1 123 at 300, 927 at 150, converging on what
lock-step would say — and the lock hand-offs, which at 1 500 read up to
5 µs *before* the release and at 300 read zero. It is one number in the
machine file, and firmware whose cores both compute and seldom meet can
have it larger.

`perf_pingpong` is not the same program in its two columns: uncoupled it
made a trip every 1.33 ms and slept in between; coupled it makes one every
47 cycles, three million a guest second, each of them four scheduling
rounds. That row is what a round costs, most of it the per-device
bookkeeping every round does for some forty lazily advanced devices, and it
is the place to look next: it is `perf_dual`'s quarter too.

### What a snapshot needed

Nothing of coupling's own: what is held back, who was told to stop and who
waits for a turn last no longer than the round they happen in, a round is
never cut by a caller, and who goes first is the round-robin position the
scheduler chunk already carried. `tests/rp2350_crosscore.rs` restores the
inline board from snapshots taken every few microseconds across rounds of
every kind and compares it with the machine that was never stopped.

What coupling did was **end rounds where nothing had ended one before**,
and that found a hole in the clock chunk. pico-sdk enables the timer's tick
generator early in its start-up; uncoupled, the round that happens in ends
on the millisecond grid, a whole number of microsecond ticks, and coupled
it ends where one core signalled the other — 3 600 units into a 7 200-unit
tick. A domain re-rated or ungated part-way through a tick counts from
there, the chunk carried only the count, and a restored board's timer was
82 processor cycles early from then on. The chunk now carries a domain's
phase when it has one of its own (`ClockForest::tick_phase`,
`machine::machine`'s `save_clocks`), absent otherwise, so no other
machine's bytes or hash moved.

### What it does not do

* **Two processors both executing are a slice apart, not zero.** Above.
* **A sender that cannot be told to stop is not waited for.** Ending a turn
  goes through the stop view, which only a core that calls
  `TickCursor::stop_at_new_events` has. An input changed by any other
  runnable — a DMA engine, a core that never asked — is applied as it
  always was, at once.
* **A pulse shorter than a hold is seen as its ends.** What is held is the
  level, so a line that rises and falls while its receiver's inputs are held
  back never shows it high. A latch (`rxev`, a reset request) is kept.
* **Only `cpu.arm.v7m` asks**, through its `interleave` property, and only
  `rp2350a` sets it. The seam is the scheduler's and any core can use it:
  hold its input pins through `hold_input`, answer `parked`, call `park`
  where it goes to sleep.
* **`ThreadingMode::Parallel` is unchanged**
  ([`parallel-execution.md`](https://github.com/rsemu/rsemu/blob/master/docs/techniques/parallel-execution.md#what-does-not-work-yet)).

## The job the cap was never doing

It looks like a latency bound — "how late can an interrupt or an exit flag be
noticed" — and it is not, in either direction:

* **An exit.** Every core tests its `ExitFlag` at each block boundary
  (`ROADMAP.md` §4.7's safe-point protocol) and `jit::dispatch` tests it at
  each *linked* boundary too, so a stop lands within one block however long the
  budget is. `jit::dispatch`'s
  `a_raised_exit_flag_stops_within_one_block_however_long_the_block_is` is that
  claim's own gate.
* **A queued interrupt.** A queued event pulls the round's target in through
  `natural_target`, so no budget can run past it.
* **An interrupt raised mid-round.** `TickCursor` is that path: a runnable
  publishes its own tick as it goes and a lazily-advanced device is caught up
  from inside a cycle.

The knob that *does* bound a round in time is `SchedulerConfig::quantum`, and
it always was.

## Guest seconds are now what they say

The consequence for anything that budgets in guest time: **a guest second of a
1 GHz board is a hundred times the work it used to be**, and 4.96 times on
`pc64`. Every budget in the tree written in guest seconds was divided by that
ratio when the cap went, so each covers the same guest work in the same wall
clock:

| where | was | is |
| --- | --- | --- |
| `check.sh long`, arm64 kernel leg | 120 s | 1 200 ms |
| `check.sh long`, synthetic legs | 30 s | 300 ms |
| `check.sh long`, x86 kernel leg | 900 s | 200 000 ms |
| `engine_longrun` a64/riscv synthetic default | 2 s | 20 ms |
| `engine_longrun` x86 synthetic default | 6 000 quanta | 1 200 quanta |
| `benches/{a64,riscv}_linux_boot` default | 20 s | 200 000 000 ns |

`RSEMU_LONGRUN_MS` and `RSEMU_X86_LONGRUN_MS` are the knobs; the `_SECONDS`
spellings still work and still mean whole seconds, so an old command line does
what it always said and simply costs a hundred times the wall clock.

`scripts/check.sh long` with those budgets, all three legs green on this host
(contended, so these are upper bounds):

| leg | wall |
| --- | --- |
| synthetic, 300 ms, three architectures, two engines each | 40.7 s |
| `arm64-virt` kernel, 1 200 ms — 1 200 quanta, `jit` 154 s and `jit-host` 117 s | 273.2 s |
| `pc64` kernel, 200 000 ms — 440 082 quanta, `jit` 418 s and `jit-host` 310 s | 729.4 s |

The x86 leg's own documentation budgeted "about sixteen minutes for the two
engines together" at 900 guest seconds, and 200 covers **more** guest work than
that did — 2.0e10 processor ticks against 1.81e10 — in twelve.

The bench default is the sharpest check available that the two spans really are
the same run: `rsemu-dev-platform/benches/a64_linux_boot` at its new 200 000 000 ns default
reports the same **154 233 793** guest instructions retired and the same 10.8
per block that `docs/testing/` records for the old `--seconds 20`.

One number is *not* preserved and is worth naming: a leg's coverage of
**guest-time-driven events** falls with its guest-time budget. The synthetic
x86 workload's 2 800 timer interrupts become about 560, because the 8254 fires
on guest time while the code rewrites and page-table walks it also counts fire
per pass. `engine_longrun`'s `DEFAULT_QUANTA` is a fifth rather than a tenth of
what it was for exactly that reason, and it is a trade rather than a wash.

## A declined round ages nobody

A caller's deadline that falls inside a round **declines** it rather than
splitting it (`Scheduler::run_quantum_until`), because a boundary invented by
how a caller sliced its run is a boundary the unsliced run never had — §11.6
and `tests/run_for_additive.rs` are the long form. Nothing executes in that
fragment.

So nothing may *age* in it either, and that half was missing. Virtual time
moved to the deadline and every **crystal no runnable drives** was carried
along with it — a Game Boy cartridge's real-time clock, a CLINT's `mtime`, a
PC's 8254 — while the processors stayed where the last whole round left them.
A passive crystal therefore ran ahead of the processors by up to a round every
time a caller stopped, and a guest that reads one of those counters against
its own cycle count was told that time had passed while it did nothing.

Measured before the rule changed:

| | | |
| --- | --- | --- |
| `riscv-virt`, 100 ms, run whole | `cpu0` at 99 ms | the CLINT at 99.9999 ms |
| `q35`, 20 ms in 1 ms calls | the 8254 at 20.000 ms | `cpu0` at 19.531 ms |

The second row is what a guest sees: the same program measuring the 8254
against its own time-stamp counter read **20.418 cycles per tick** where the
two crystals fix 20.952 — 2.6% — and the error grew the more finely the caller
sliced, because each call ends on a declined fragment. `tests/x86boot` drives
a kernel in one-millisecond calls, so this reached every Linux boot the test
suite runs: a calibration that measures across one such fragment is wrong by
the fragment over its own window, which for a 5 ms calibration window is ten
per cent.

`decline_round` now moves virtual time and nothing else — on a machine that
has a runnable. With **no** runnable at all it still carries the passive trees,
because there is then no processor for them to run ahead of and a declined
round is the only way any clock on such a machine ever moves: a bare device on
a bench, like the timer-and-a-RAM board `dev::stm32::tim` asks for half a
millisecond at a time, would otherwise stand still for ever.

The fragment is repaid to everyone together, because the next round's close
converts every passive tree from absolute time (`advance_undriven_trees`), so a
tree lands on exactly the tick it would have had and no drift accumulates —
`tests/run_for_additive.rs`'s
`every_crystal_stands_at_the_same_instant_when_a_run_returns` is the
assertion, exact integer arithmetic on the declared rationals with a tolerance
of one tick of each crystal compared.

Two Game Boy state hashes moved and no picture did
(`tests/goldens/frame-hashes.txt`): `machines/gameboy.machine` is the only
shipped board with a crystal nothing drives — `osc rtc = 32768 Hz`, the MBC3
cartridge clock — and a domain's tick count is in the state hash, so the
checkpoints at 15 and 60 frames record an RTC that no longer ages through the
frame boundaries. The frame hashes at all four checkpoints are byte-identical,
which is the right answer: the cartridge clock drives no pixel.
