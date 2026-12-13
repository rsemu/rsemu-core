# Clock control: how a device re-rates a clock domain

[ClockControl](../../src/clock.rs) lets a device request a new rate for
a clock domain. The [scheduler](../../src/sched.rs) applies the request
between rounds. The [machine layer](../../src/machine/builtin.rs) provides
the `clock` class and hands each [device](../../src/device.rs) its control
handle. The [STM32 RCC](https://github.com/rsemu/rsemu-dev-stm32/blob/master/src/rcc.rs) uses
this interface to model a guest switching clocks. See [execution
budgets](execution-budgets.md) for how the scheduler converts rates into
work per round.

[The rsemu roadmap](https://github.com/rsemu/rsemu/blob/master/ROADMAP.md) §4.2 gives every domain an exact rating against its parent and
`ClockForest::set_rating` has always been able to change one. What did not
exist was a route to it from a device: `RealizeCtx` and `BindCtx` hand out a
`DomainId` and no forest, and a device learns the new rate from inside
`MemOps::write`, several frames below whoever owns the scheduler. So `st.rcc`
computed a perfectly exact 168 MHz and **nothing in the machine ran any
faster**.

## The shape

A device holds an `Arc<ClockControl>` — handed to it by the machine layer at
registration, through `Device::attach_clock_control`, the same way a lazily
advanced device gets its `LazyHandle`. It calls `request_ratio(domain, ratio)`
with the requested rate expressed as a fraction of the parent rate.
The scheduler drains the queue at a boundary.

It is a queue and not a call for a reason that is not plumbing. Re-rating
rescales a whole tree's unit position and every domain's `units_per_tick`, and
those numbers are the input to the ratio table `Scheduler::build_ratios`
caches, to the live cursors a parallel round arms in its workers, and to every
budget already handed out. Changing them under a running round is a torn read
of the time model, and under `ThreadingMode::Parallel` a real data race.

## The rule, in full

1. **A request is applied at the scheduling boundary at or after it, never
   inside a round.** There are four such boundaries and they are all the same
   instant-with-nothing-in-flight: the head of a round (`run_quantum_bounded`),
   the tail of one (`close_round`, `close_round_slaved`), the tail of
   `Machine::run_quantum`/`advance_to` after lazily advanced devices have been
   caught up, and `Machine::reset`.
2. **A processor's request makes its own boundary, at the write.** The
   scheduler builds its `ClockControl` with `ClockControl::ending_turns`: a
   request made from inside a deterministic round ends the executing
   processor's turn at the instruction that made it, exactly as a device's
   new event does (`TickCursor::settle`), and the round closes there. The
   change is applied with the processor's crystal standing at that
   instruction's boundary — brought up to it if an idle runnable sharing the
   crystal left it a tick short — and runs at the new rate from the next
   instruction. That is the hardware's answer: RM0090 §7.3.3 has a prescaler
   dividing by its new factor 1 to 16 AHB cycles after the write, `SWS`
   follows `SW` once the switch has synchronised, and a PLL is selected only
   after the guest has seen it lock. Before this rule a request waited for the
   *next* boundary, wherever an unrelated device happened to put it: an
   unwatched PWM timer ending rounds every ten cycles made Foundation
   Passport's clock changes land at once, and the same firmware without it
   ran up to a millisecond at the old rate (rsemu#219).

   When the round's end falls *inside* the writing instruction — another
   device's event lands among its cycles — the round closes a few cycles short
   of the write, and the change is held for the write's own point
   (`Scheduler::clock_hold`); the next round ends on it. A snapshot taken in
   that gap carries the held requests in the scheduler chunk.

   Requests made while no processor executes (from a round's close, a
   device's own event, between rounds), under the dispatched threading modes,
   or from a core that takes no stop view land at the next boundary as
   before. A request carries no timestamp, several requests for one domain
   coalesce to the last, and the batch is sorted by `DomainId` before it is
   applied, so the result is a function of *what* was asked for and of the
   instruction that asked, not of the order two devices wrote their registers
   in. `where_a_re_rating_lands_does_not_depend_on_other_devices` (in
   [scheduler tests](../../src/sched/tests.rs)) and the [STM32 clock
   change test](https://github.com/rsemu/rsemu-dev-stm32/blob/master/tests/stm32_clock_change_instant.rs)
   exercise this rule.
3. **Counters are continuous.** `ClockForest::set_ratings` materializes every
   counter in each changed subtree *before* any rating moves, so ticks counted
   at the old rate stay counted at the old rate and counting continues at the
   new one. No tick is lost; none is duplicated. `ticks()` reads the same value
   on both sides of the change.
4. **The sub-tick fraction in flight is discarded** for the re-rated subtree,
   and *only* for it. A domain three quarters of the way through a tick starts
   a fresh edge at the new rate, which is what a PLL that relocks does. A
   domain that is not below a re-rated one keeps its phase exactly — its
   anchor and its `units_per_tick` are both scaled by the same integer factor,
   so `(units − base_unit) % units_per_tick` is preserved.
5. **A request that would not change the rating is dropped**, because applying
   it would perform rule 4's phase reset for nothing. A device is free to ask
   on every register write, and `st.rcc` does.
6. **A refusal is a refusal.** If the forest cannot represent the batch — the
   tree's internal lcm does not fit in 64 bits — the forest is left exactly as
   it was and `SchedError::Clock` comes out of `run_quantum`. Nothing degrades
   to an approximation.

## Why the batch is one call and not a loop

A tree's unit multiplier `A` is the lcm of its domains' ratio numerators and is
**monotonically non-decreasing**, which is what makes each rescale an exact
integer multiplication of the unit position. The cost of that is that every
intermediate state a sequence of single re-ratings passes through leaves its
numerator in `A` for ever — including states the hardware never had. Re-rating
`PCLK1` before `SYSCLK` on a part that has just switched to its PLL folds in
the lcm of a ratio that never existed, and the tree's unit rate, and with it
the headroom in its `u64` unit counter, pays for it permanently.
`ClockForest::set_ratings` applies the whole batch and recomputes each affected
tree once, so `A` takes the lcm of the ratios the machine *ends up with*.

The headroom is still finite, and this is the seam's known limit: a guest that
repeatedly programs PLL ratios with coprime numerators grows `A` without bound
and eventually gets `ClockError::Overflow` on the unit position. Real firmware
configures its tree once or twice. An F407 at HSI 16 MHz and then PLL 168 MHz
off an 8 MHz can reaches `A = 42`, a 336 MHz unit tick, and about 1700 years of
`u64`.

## What it does not do

* **It gates only on request.** An output whose source has stopped leaves its
  domain at the rate it had; nothing infers a stop from a rating. A controller
  that knows a domain has stopped says so with `ClockControl::request_gate`,
  which, like a rate change, takes effect at the boundary rule 2 gives it
  (`ClockForest::set_gated` underneath). The RP2350's `WAKE_EN`/`SLEEP_EN`
  gates and DORMANT are the worked example: a closed gate stops the block's
  domain, so the block itself never consults a gate on its hot path.
* **It does not reparent.** A rating is measured against the domain's *parent*,
  so a controller cannot say which crystal an output came from. A board with
  one declared high-speed oscillator models its internal RC and its PLL as
  exact ratios of that oscillator: the rate a guest measures is exactly right,
  and the physical independence of two cans is not modelled. Saying that
  properly means `reparent` across trees at the moment `SWS` changes.
* **It does not move events already posted.** `EventQueue` holds absolute
  instants; `Scheduler::schedule_at_tick` converts a tick to one at posting
  time and the result stays where it was converted to. Nothing in the tree
  posts a tick-anchored event — every clocked device is either a `Runnable` or
  a `LazyDevice` — and a lazily advanced device needs nothing at all, because
  `Scheduler::lazy_deadline` asks it for its next event **in its own ticks**
  and reconverts through the live forest every round. A device that both posts
  queue events in domain ticks and sits on a re-rated domain would have to
  repost them; when one exists, the anchor belongs in the event and in the
  snapshot chunk beside it.

## Writing a board that uses it

A machine file names a clock domain by naming an object, which left `SYSCLK`,
`HCLK` and `PCLK1` — nodes of the tree that are not peripherals — with nothing
to be named by. `src/machine/builtin.rs`'s `clock` class is a node and nothing else:
no registers, no state, no ports.

```text
param hse-hz = 8000000
osc hse = hse-hz Hz

object sysclk "clock" { clock = hse * 16000000 / hse-hz }   # the reset rate: HSI, 16 MHz
object hclk   "clock" { clock = sysclk }
object pclk1  "clock" { clock = hclk }
object pclk2  "clock" { clock = hclk }
object timclk1 "clock" { clock = pclk1 }
object timclk2 "clock" { clock = pclk2 }

object rcc "st.rcc" {
  clock = hse, variant = "f4",
  sysclk = "sysclk", hclk = "hclk", pclk1 = "pclk1", pclk2 = "pclk2",
  timclk1 = "timclk1", timclk2 = "timclk2"
}

object cpu  "cpu.arm.v7m" { clock = hclk, … }
object tim2 "st.tim"      { clock = timclk1, … }
```

Two things this asks of the author:

* **The crystal has to be the truth, and it is written once.** The HSE is the
  reference every rating is measured against. With no `hse` property `st.rcc`
  reads it at bind from its own clock domain — `clock = hse` is the board's
  `osc` — and whichever way it arrives, bind refuses a top-level output
  (`sysclk`, or `rtcclk` against the LSE) whose parent domain runs at anything
  else, because that would scale every rate the guest programs (rsemu#238).
  The STM32 machine files take the crystal as one parameter, `hse-hz` (`hse`
  on the H747/H757, whose `osc` is `hse-osc`), and
  write every fixed domain that is not physically the HSE — MSIS, HSI48, a
  pixel clock — as `hse * RATE / hse-hz`, an exact rate that does not move
  when a board fits another crystal.
* **The chain has to be the chain.** Each output is rated against the nearest
  output above it that this instance was given, falling through to the HSE. A
  board that names only `pclk1` gets `pclk1 / hse`, which is right if that is
  how it wired the domain and wrong if it is not.

An output the board omits keeps its declared clock ratio. The
[STM32F407 machine](https://github.com/rsemu/rsemu-dev-stm32/blob/master/machines/stm32f407.machine)
names `sysclk`, `hclk`, both APB clocks and both timer clocks. It starts on
the 16 MHz HSI. Firmware can then configure the PLL and prescalers, and
the RCC updates those domains as the configuration takes effect.
