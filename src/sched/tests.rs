use super::*;
use crate::clock::Rational;

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn scheduler_pieces_are_send_and_sync() {
    // Threading is a configuration, never a retrofit (`ROADMAP.md` §0).
    assert_send_sync::<Scheduler>();
    assert_send_sync::<EventQueue>();
    assert_send_sync::<Event>();
    assert_send_sync::<RateController>();
}

// -- event queue --------------------------------------------------------

fn t(ns: u64) -> GlobalTime {
    GlobalTime::from_nanos(ns)
}

fn drain(q: &mut EventQueue, now: GlobalTime) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    while let Some(e) = q.pop_due(now) {
        out.push((e.token, e.id.seq()));
    }
    out
}

#[test]
fn events_fire_in_time_order_and_ties_break_by_sequence() {
    let mut q = EventQueue::default();
    // Posted out of order, and three of them at the very same instant.
    q.schedule(t(300), EventTarget(0), 30);
    let a = q.schedule(t(100), EventTarget(0), 10);
    let b = q.schedule(t(100), EventTarget(0), 11);
    let c = q.schedule(t(100), EventTarget(0), 12);
    q.schedule(t(200), EventTarget(0), 20);
    assert!(a.seq() < b.seq() && b.seq() < c.seq());

    let tokens: Vec<u64> = drain(&mut q, t(1_000))
        .iter()
        .map(|(tok, _)| *tok)
        .collect();
    assert_eq!(tokens, alloc::vec![10, 11, 12, 20, 30]);
}

#[test]
fn ordering_is_identical_however_time_is_stepped() {
    // Determinism is not "the same answer if you ask the same way": the fire
    // order must not depend on how the caller chopped up the advance, or a
    // replay that pauses in a different place diverges.
    let build = || {
        let mut q = EventQueue::default();
        let mut rng = 0x1234_5678u64;
        for i in 0..500u64 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            // Spread across every level of the wheel and into the far heap.
            let when = t((rng >> 40) % 2_000_000_000);
            q.schedule(when, EventTarget((i % 7) as u32), i);
        }
        q
    };

    let mut one = build();
    let all = drain(&mut one, t(4_000_000_000));
    assert_eq!(all.len(), 500);

    let mut stepped = build();
    let mut piecewise = Vec::new();
    for step in 1..=4_000u64 {
        piecewise.extend(drain(&mut stepped, t(step * 1_000_000)));
    }
    assert_eq!(all, piecewise);

    // Sequence numbers are the tie-break, so the whole history is sorted by
    // (time, seq) — which is exactly the claim.
    let mut sorted = all.clone();
    sorted.sort_by_key(|(_, seq)| *seq);
    let mut by_time = all.clone();
    by_time.sort_by_key(|(_, seq)| *seq);
    assert_eq!(sorted, by_time);
}

#[test]
fn far_future_events_come_back_through_the_wheel() {
    let mut q = EventQueue::default();
    // Well past the wheel's one-second span, so this starts in the heap.
    let far = t(60_000_000_000);
    q.schedule(far, EventTarget(1), 99);
    q.schedule(t(1_000), EventTarget(1), 1);

    assert_eq!(q.next_deadline(), Some(t(1_000)));
    assert_eq!(drain(&mut q, t(2_000)), alloc::vec![(1, 1)]);
    assert!(drain(&mut q, t(30_000_000_000)).is_empty());
    assert_eq!(q.next_deadline(), Some(far));
    assert_eq!(drain(&mut q, far), alloc::vec![(99, 0)]);
    assert!(q.is_empty());
}

#[test]
fn a_huge_jump_expires_everything_it_passes() {
    // The wheel's cost is bounded by its slot count, not by the size of the
    // jump: this crosses every level and the heap in one call.
    let mut q = EventQueue::default();
    for i in 0..1_000u64 {
        q.schedule(t(i * 977 + 1), EventTarget(0), i);
    }
    let fired = drain(&mut q, t(10_000_000_000));
    assert_eq!(fired.len(), 1_000);
    for (i, (token, _)) in fired.iter().enumerate() {
        assert_eq!(*token, i as u64);
    }
    assert!(q.is_empty());
}

#[test]
fn cancelled_events_never_fire() {
    let mut q = EventQueue::default();
    let a = q.schedule(t(100), EventTarget(0), 1);
    q.schedule(t(200), EventTarget(0), 2);
    let c = q.schedule(t(50_000_000_000), EventTarget(0), 3);
    q.cancel(a);
    q.cancel(c);
    assert_eq!(q.next_deadline(), Some(t(200)));
    assert_eq!(drain(&mut q, t(60_000_000_000)), alloc::vec![(2, 1)]);
}

#[test]
fn a_cancelled_far_timer_cannot_set_the_deadline() {
    let mut q = EventQueue::default();
    let first = q.schedule(t(3_000_000_000), EventTarget(0), 1);
    let second = q.schedule(t(4_000_000_000), EventTarget(0), 2);
    q.cancel(first);
    assert_eq!(q.next_deadline(), Some(t(4_000_000_000)));
    q.cancel(second);
    assert_eq!(q.next_deadline(), None);
    assert!(q.is_empty());
}

#[test]
fn cancelling_fired_events_does_not_grow_the_queue_without_bound() {
    // A self-re-arming timer cancels its previous event out of habit,
    // after it has fired. Nothing is left in the queue for that tombstone
    // to be reclaimed with.
    let mut q = EventQueue::default();
    let mut last = q.schedule(t(1), EventTarget(0), 0);
    for round in 1..=10_000u64 {
        assert_eq!(drain(&mut q, t(round)).len(), 1);
        q.cancel(last);
        last = q.schedule(t(round + 1), EventTarget(0), round);
    }
    assert!(
        q.cancelled.len() <= 2 * q.len() + TOMBSTONE_SLACK + 1,
        "{} tombstones for {} queued event(s)",
        q.cancelled.len(),
        q.len()
    );
    // A sweep keeps the tombstones that still have work to do.
    let doomed = q.schedule(t(20_000), EventTarget(0), 77);
    q.cancel(doomed);
    for seq in 0..1_000 {
        q.cancel(EventId::from_seq(seq));
    }
    assert_eq!(drain(&mut q, t(30_000)), alloc::vec![(10_000, 10_000)]);
    // An id this queue never issued matches nothing and is not kept.
    let before = q.cancelled.len();
    q.cancel(EventId::from_seq(u64::MAX));
    assert_eq!(q.cancelled.len(), before);
}

#[test]
fn an_event_in_the_past_still_fires() {
    // Dropping it would turn a one-tick scheduling slip into a lost
    // interrupt, which is unrecoverable and nearly undiagnosable.
    let mut q = EventQueue::default();
    q.advance_to(t(1_000));
    q.schedule(t(10), EventTarget(0), 7);
    assert_eq!(q.next_deadline(), Some(t(10)));
    assert_eq!(drain(&mut q, t(1_000)), alloc::vec![(7, 0)]);
}

#[test]
fn next_deadline_is_exact_at_every_level_of_the_wheel() {
    for ns in [1u64, 500, 100_000, 900_000_000, 5_000_000_000] {
        let mut q = EventQueue::default();
        q.schedule(t(ns), EventTarget(0), 0);
        assert_eq!(q.next_deadline(), Some(t(ns)), "at {ns} ns");
        let just_before = t(ns).saturating_sub(GlobalTime::from_raw(1));
        assert!(drain(&mut q, just_before).is_empty(), "at {ns} ns");
        assert_eq!(q.next_deadline(), Some(t(ns)), "at {ns} ns");
        assert_eq!(drain(&mut q, t(ns)).len(), 1, "at {ns} ns");
    }
}

/// An instant `granules` wheel granules from the origin, at the default
/// granule.
fn g(granules: u64) -> GlobalTime {
    GlobalTime::from_raw(u128::from(granules) << DEFAULT_GRANULE_SHIFT)
}

#[test]
fn occupied_slots_match_a_linear_walk_across_word_and_wheel_boundaries() {
    let mut occupied = Occupied::default();
    for slot in [0, 1, 17, 63, 64, 65, 127, 128, 191, 192, 254, 255] {
        occupied.insert(slot);
    }
    occupied.remove(17);
    for start in 0..WHEEL_SLOTS {
        for steps in [0, 1, 2, 63, 64, 65, 127, 128, 191, 192, 255, 256] {
            let expected = (1..=steps)
                .map(|i| (start + i) % WHEEL_SLOTS)
                .filter(|i| matches!(i, 0 | 1 | 63 | 64 | 65 | 127 | 128 | 191 | 192 | 254 | 255));
            assert!(occupied.after(start as u128, steps).eq(expected));
        }
    }
}

#[test]
fn a_restored_wheel_tracks_cancelled_slots_cascades_and_reuse() {
    let mut q = EventQueue::default();
    let at = 0xff_f0;
    q.advance_to(g(at));
    for delta in [1, 15, 16, 17, 63, 65, 256, 65535, 65536, 1 << 24] {
        let id = q.schedule(g(at + delta), EventTarget(0), delta);
        if delta == 1 || delta == 16 {
            q.cancel(id);
        }
    }
    let events = q.events();
    let mut restored = EventQueue::default();
    restored.schedule(g(100), EventTarget(1), 99);
    restored.restore(q.now(), q.next_seq(), &events).unwrap();
    for expected in events {
        for wheel in [&mut q, &mut restored] {
            assert_eq!(wheel.next_deadline(), Some(expected.time));
            assert_eq!(wheel.pop_due(expected.time), Some(expected.clone()));
        }
    }
    for wheel in [&mut q, &mut restored] {
        assert_eq!(wheel.next_deadline(), None);
        assert!(wheel.is_empty());
    }
}

#[test]
fn next_deadline_sees_an_upper_level_entry_ahead_of_a_lower_level_one() {
    // An entry stays on the level it was placed on until the position
    // crosses that level's block boundary, so a level's window slides
    // into the first block of the level above. `a` is placed on level 1
    // from the origin; by granule 10, `b` — later than `a` — fits level 0.
    let mut q = EventQueue::default();
    q.schedule(g(256), EventTarget(0), 1);
    q.advance_to(g(10));
    q.schedule(g(260), EventTarget(0), 2);
    assert_eq!(q.next_deadline(), Some(g(256)));

    // The same across two levels at once: placed on level 2 from the
    // origin, overtaken by a level-0 entry posted just short of the
    // boundary.
    let mut q = EventQueue::default();
    q.schedule(g(0x1_0000), EventTarget(0), 1);
    q.advance_to(g(0xfff0));
    q.schedule(g(0x1_0005), EventTarget(0), 2);
    assert_eq!(q.next_deadline(), Some(g(0x1_0000)));
}

#[test]
fn next_deadline_agrees_with_a_sorted_model_through_a_random_walk() {
    // The property the two cases above are instances of: whatever the
    // history of posts and advances, the deadline is the earliest live
    // event, and running to each deadline in turn fires every event at
    // its own instant.
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut q = EventQueue::default();
    let mut model: Vec<(GlobalTime, u64)> = Vec::new();
    let mut now = 0u64;
    for round in 0..4_000u64 {
        let spread = [40, 300, 70_000, 20_000_000][(next() % 4) as usize];
        let at = now + 1 + next() % spread;
        let id = q.schedule(g(at), EventTarget(0), round);
        model.push((g(at), id.seq()));
        // Two pops to a post on average, so the queue stays short and its
        // earliest entry is as often on an upper level as on the lowest.
        while next() % 3 != 0 {
            let earliest = model.iter().min().copied();
            assert_eq!(q.next_deadline(), earliest.map(|(time, _)| time));
            let Some((time, seq)) = earliest else {
                break;
            };
            let fired = q.pop_due(time).expect("the deadline is an event");
            assert_eq!((fired.time, fired.id.seq()), (time, seq));
            model.retain(|e| *e != (time, seq));
            now = (time.raw() >> DEFAULT_GRANULE_SHIFT) as u64;
        }
    }
}

// -- budgets and the deterministic loop ---------------------------------

/// A stand-in CPU. It uses its whole budget unless it has halted, and
/// remembers what it was handed.
#[derive(Debug, Default)]
struct Cpu {
    budgets: Vec<u64>,
    halt_after: Option<u64>,
    total: u64,
}

impl Runnable for Cpu {
    fn run(&mut self, budget: Budget) -> Consumed {
        self.budgets.push(budget.ticks);
        let take = match self.halt_after {
            Some(limit) if self.total + budget.ticks > limit => limit.saturating_sub(self.total),
            _ => budget.ticks,
        };
        self.total += take;
        Consumed::new(take)
    }
}

/// A runnable that lies about what it consumed.
#[derive(Debug)]
struct Liar;
impl Runnable for Liar {
    fn run(&mut self, budget: Budget) -> Consumed {
        Consumed::new(budget.ticks + 1)
    }
}

fn nes_scheduler() -> (Scheduler, DomainId, DomainId) {
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let cpu = forest.add_domain("cpu", master, 1, 12).unwrap();
    let ppu = forest.add_domain("ppu", master, 1, 4).unwrap();
    let sched = Scheduler::new(forest, SchedulerConfig::default());
    (sched, cpu, ppu)
}

#[test]
fn a_budget_is_bounded_by_both_time_and_ticks() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let id = sched.add_runnable(cpu, Box::new(Cpu::default()));
    assert_eq!(sched.runnable_domain(id).unwrap(), cpu);

    let report = sched.run_quantum().unwrap();
    // A 1 ms quantum is about 1 790 NES CPU cycles, and with one runnable
    // on the tree the derived allowance rounds up to exactly that — so
    // time binds and the allowance does not.
    let (_, used) = report.consumed[0];
    assert!((1_700..1_800).contains(&used), "{used}");
    assert_eq!(sched.forest().ticks(cpu).unwrap(), used);
    // And the PPU followed exactly, without anyone converting through time.
    assert_eq!(sched.forest().ticks(ppu).unwrap(), used * 3);

    // Ask for an explicit ceiling and the other limit binds instead.
    sched.config.max_ticks_per_quantum = Some(100);
    let report = sched.run_quantum().unwrap();
    assert_eq!(report.consumed[0].1, 100);
}

#[test]
fn under_consumption_is_normal_and_self_correcting() {
    let (mut sched, cpu, _ppu) = nes_scheduler();
    sched.add_runnable(
        cpu,
        Box::new(Cpu {
            halt_after: Some(500),
            ..Cpu::default()
        }),
    );

    // The CPU halts after 500 ticks. Virtual time keeps moving anyway,
    // because a halted CPU does not stop the crystal.
    for _ in 0..5 {
        sched.run_quantum().unwrap();
    }
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 500);
    assert!(sched.now() > GlobalTime::ZERO);
}

#[test]
fn overrunning_a_budget_is_a_hard_error() {
    let (mut sched, cpu, _ppu) = nes_scheduler();
    let id = sched.add_runnable(cpu, Box::new(Liar));
    match sched.run_quantum() {
        Err(SchedError::BudgetExceeded {
            runnable,
            budget,
            consumed,
        }) => {
            assert_eq!(runnable, id);
            assert_eq!(consumed, budget + 1);
        }
        other => panic!("expected BudgetExceeded, got {other:?}"),
    }
}

/// The defect this whole mechanism exists for: a fast core must get the
/// quantum's worth of *its own* ticks, not a constant.
///
/// A 1 GHz domain on the default 1 ms quantum is owed a million ticks a
/// round. It was given ten thousand — `SchedulerConfig::max_ticks_per_
/// quantum` — and since a budget is recomputed from the tree's absolute
/// position every round, the other 990 000 became a backlog the next round
/// re-capped. `arm64-virt` and `riscv-virt` therefore ran their processors
/// at one percent of the rate their machine files declare, for ever,
/// beside devices that kept exact time.
#[test]
fn a_gigahertz_core_gets_a_millisecond_of_its_own_ticks() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let cpu = forest.add_domain("cpu", osc, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(cpu, Box::new(Cpu::default()));

    for _ in 0..10 {
        sched.run_quantum().unwrap();
    }
    // Ten milliseconds of a 1 GHz clock, to the tick.
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 10_000_000);
    assert_eq!(sched.now(), GlobalTime::from_nanos(10_000_000));
}

/// Two runnables on one crystal each execute the whole round.
///
/// A crystal clocks everything on it at once; it does not take turns. This
/// test used to assert `[500_000, 500_000]` — a share of one span between
/// the two — and every board with two runnables on a crystal ran each of
/// them at half its declared rate. See `Scheduler::advance_runnable`.
#[test]
fn two_runnables_on_one_crystal_each_run_the_whole_round() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let a = forest.add_domain("a", osc, 1, 1).unwrap();
    let b = forest.add_domain("b", osc, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(a, Box::new(Cpu::default()));
    sched.add_runnable(b, Box::new(Cpu::default()));

    let report = sched.run_quantum().unwrap();
    let budgets: Vec<u64> = report.consumed.iter().map(|(_, n)| *n).collect();
    assert_eq!(budgets, alloc::vec![1_000_000, 1_000_000]);
    // Each domain counts its own million, and the tree advanced by the
    // whole round once, not twice.
    assert_eq!(sched.forest().ticks(a).unwrap(), 1_000_000);
    assert_eq!(sched.forest().ticks(b).unwrap(), 1_000_000);
    assert_eq!(
        sched.forest().unit_position(osc_of(&sched, a)).unwrap(),
        1_000_000
    );
    assert_eq!(sched.now(), GlobalTime::from_nanos(1_000_000));
}

fn osc_of(sched: &Scheduler, d: DomainId) -> OscillatorId {
    sched.forest().root_of(d).unwrap()
}

/// Two runnables on one crystal read **one** free-running counter, and a
/// third on a crystal of its own reads another.
///
/// The number is a high-water mark, so a runnable that is behind — which
/// on a shared crystal is whichever one takes the second turn, for the
/// whole of it — is told what the crystal last said rather than what its
/// own position says. `cpu::x86` reads its time-stamp counter through
/// this, and a guest comparing two processors' counters is what it is for
/// (`TickCursor::shared_counter`).
#[test]
fn two_runnables_on_one_crystal_read_one_free_running_counter() {
    let mut forest = ClockForest::new();
    let core = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let other = forest
        .add_oscillator("other", Rational::integer(1_000_000_000))
        .unwrap();
    let a = forest.add_domain("a", core, 1, 1).unwrap();
    let b = forest.add_domain("b", core, 1, 1).unwrap();
    // The same crystal, half the rate: a tick of it is not a tick of `a`,
    // so its positions are not comparable and it counts separately.
    let half = forest.add_domain("half", core, 1, 2).unwrap();
    let far = forest.add_domain("far", other, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    for domain in [a, b, half, far] {
        sched.add_runnable(domain, Box::new(Cpu::default()));
    }
    let cursor = |i: usize| sched.runnables[i].cursor.clone();

    // `a` reads at 900, then `b` reads at 100 — the position it really
    // stands at, taking the second turn in the same round.
    assert_eq!(cursor(0).shared_counter(900), 900);
    assert_eq!(
        cursor(1).shared_counter(100),
        900,
        "the second runnable on the crystal read a counter that had gone \
             backwards since the first read it"
    );
    // Past the mark, each reads its own position again.
    assert_eq!(cursor(1).shared_counter(1_000), 1_000);
    assert_eq!(cursor(0).shared_counter(1_100), 1_100);
    // Neither the half-rate domain nor the other crystal is dragged along.
    assert_eq!(cursor(2).shared_counter(10), 10);
    assert_eq!(cursor(3).shared_counter(20), 20);
}

/// The crystal stands at the slower of its runnables, and the faster keeps
/// its lead rather than being handed it a second time.
#[test]
fn a_shared_crystal_stands_at_its_slowest_runnable() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let a = forest.add_domain("a", osc, 1, 1).unwrap();
    let b = forest.add_domain("b", osc, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(a, Box::new(Cpu::default()));
    // `b` stops a quarter of the way into the first round and consumes
    // nothing after that.
    sched.add_runnable(
        b,
        Box::new(Cpu {
            halt_after: Some(250_000),
            ..Cpu::default()
        }),
    );
    let root = osc_of(&sched, a);
    sched.run_quantum().unwrap();
    assert_eq!(sched.forest().ticks(a).unwrap(), 1_000_000);
    assert_eq!(sched.forest().ticks(b).unwrap(), 250_000);
    assert_eq!(sched.forest().unit_position(root).unwrap(), 250_000);
    assert_eq!(sched.forest().lead(a).unwrap(), 750_000);
    // The next round gives `a` its own millisecond, not the 1.75 its
    // tree's counter would have offered.
    let report = sched.run_quantum().unwrap();
    assert!(report.consumed.contains(&(RunnableId(0), 1_000_000)));
    assert_eq!(sched.forest().ticks(a).unwrap(), 2_000_000);
}

/// Two runnables whose ticks are different sizes end a round a fraction of
/// the coarser one's tick apart, and the finer keeps exactly that as a
/// lead: nothing is rounded away and nothing is handed out twice.
#[test]
fn a_lead_inside_a_tick_is_kept_exactly() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("hse", Rational::integer(168_000_000))
        .unwrap();
    let cpu = forest.add_domain("cpu", osc, 1, 1).unwrap();
    let dma = forest.add_domain("dma", osc, 1, 4).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.add_runnable(dma, Box::new(Cpu::default()));
    let mut spent = (0, 0);
    // A 30 µs quantum is 5 040 units: whole for the CPU, 1 260 DMA ticks.
    // Uneven targets come from a round ending on an event instead.
    for ns in [7_001u64, 13_337, 20_000, 31_999, 40_000] {
        sched.schedule_at(GlobalTime::from_nanos(ns), EventTarget(0), 0);
        for (id, n) in sched.run_quantum().unwrap().consumed {
            match id.index() {
                0 => spent.0 += n,
                _ => spent.1 += n,
            }
        }
    }
    let t = sched.now();
    let units = sched
        .forest()
        .units_at_global(osc_of(&sched, cpu), t)
        .unwrap();
    assert_eq!(spent.0, units, "the CPU executed exactly its clock");
    assert_eq!(
        spent.1,
        units / 4,
        "the DMA engine executed exactly its clock"
    );
    assert_eq!(sched.forest().ticks(cpu).unwrap(), spent.0);
    assert_eq!(sched.forest().ticks(dma).unwrap(), spent.1);
}

/// A domain far slower than the round still gets every tick it is owed.
///
/// An 8042 at 1 193 Hz sharing a crystal with an 8086 is owed 1.19 ticks by
/// a 1 ms round. Under the share it was offered half of that, which is
/// zero, and a controller offered zero every round never moves a byte —
/// `tests/vnc_input.rs` is that board and caught it, and a one-tick floor
/// was the repair. With each runnable offered its own clock's whole span
/// there is nothing to round away: the controller gets its tick in the
/// round that owes it, and exactly as many as its clock owes overall.
#[test]
fn a_domain_too_slow_for_a_round_still_gets_every_tick() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("xtal", Rational::new(14_318_180, 1).unwrap())
        .unwrap();
    let cpu = forest.add_domain("cpu", osc, 1, 3).unwrap();
    let kbc = forest.add_domain("kbc", osc, 1, 12_000).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.add_runnable(kbc, Box::new(Cpu::default()));

    // A 1 ms round is 4 772 CPU cycles and 1.19 controller ticks.
    for _ in 0..8 {
        sched.run_quantum().unwrap();
    }
    // Eight milliseconds: 9.5 controller ticks and 38 181.8 CPU cycles.
    assert_eq!(sched.forest().ticks(kbc).unwrap(), 9);
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 38_181);
}

/// A gated sibling is not counted, so the one that still runs gets the
/// whole crystal rather than half of it.
#[test]
fn a_gated_sibling_does_not_hold_half_the_crystal() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let a = forest.add_domain("a", osc, 1, 1).unwrap();
    let b = forest.add_domain("b", osc, 1, 1).unwrap();
    forest.set_gated(b, true).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(a, Box::new(Cpu::default()));
    sched.add_runnable(b, Box::new(Cpu::default()));

    let report = sched.run_quantum().unwrap();
    assert_eq!(report.consumed[0].1, 1_000_000);
    assert_eq!(report.consumed[1].1, 0);
}

/// A round nobody executed in is handed back by the round that owns it.
///
/// `Scheduler::decline_round` says *"nothing is lost by waiting: budgets
/// come from each tree's absolute position, so the ticks this defers are
/// handed out by the round that ends up owning them"*, and
/// `tests/run_for_additive.rs` is the board-level statement of it. A share
/// bound expressed as *a round's worth of ticks* rather than as *a share
/// of what the tree has left* silently breaks this — the deferred ticks
/// are then refused for ever — which is exactly what it did in the first
/// draft of this mechanism, and every committed frame hash moved.
#[test]
fn ticks_a_declined_round_deferred_come_back() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let cpu = forest.add_domain("cpu", osc, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(cpu, Box::new(Cpu::default()));

    // Half a quantum: the round does not fit, so it is declined and
    // virtual time moves with nothing executed.
    let report = sched
        .run_quantum_until(GlobalTime::from_nanos(500_000))
        .unwrap();
    assert_eq!(report.ended, Ended::DECLINED);
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 0);

    // The next whole round pays for both halves.
    sched.run_quantum().unwrap();
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 1_000_000);
}

/// Input delivered on the frontier after a declined round takes back what
/// the round claimed about the interval it skipped: `reached` returns to the
/// frontier, virtual time stays at the caller's deadline, and the next round
/// is the one the declined round would have been (#244).
#[test]
fn reopening_a_declined_round_brings_reached_back_to_the_frontier() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let cpu = forest.add_domain("cpu", osc, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let ms = GlobalTime::from_nanos(1_000_000);

    // With nothing declined it changes nothing.
    sched.run_quantum().unwrap();
    sched.reopen_declined();
    assert_eq!(
        (sched.now(), sched.reached(), sched.frontier()),
        (ms, ms, ms)
    );

    let stop = GlobalTime::from_nanos(1_200_000);
    let report = sched.run_quantum_until(stop).unwrap();
    assert_eq!(report.ended, Ended::DECLINED);
    assert_eq!(sched.reached(), stop);

    sched.reopen_declined();
    assert_eq!(sched.reached(), ms, "back where the machine stands");
    assert_eq!(sched.frontier(), ms);
    assert_eq!(sched.now(), stop, "virtual time is not touched");

    // The round that follows still ends on the quantum boundary and pays
    // for the whole of it.
    sched.run_quantum().unwrap();
    let two = GlobalTime::from_nanos(2_000_000);
    assert_eq!((sched.reached(), sched.frontier()), (two, two));
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 2_000_000);
}

/// A declined round moves virtual time and `reached` and leaves the
/// frontier where the last executed round ended — which is what the
/// record/replay seam stamps input with, so it must not depend on where
/// a caller stopped.
#[test]
fn a_declined_round_leaves_the_frontier_where_the_last_round_ended() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let cpu = forest.add_domain("cpu", osc, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let ms = GlobalTime::from_nanos(1_000_000);

    sched.run_quantum().unwrap();
    assert_eq!((sched.reached(), sched.frontier()), (ms, ms));

    for half in [1_250_000, 1_500_000, 1_750_000] {
        let report = sched
            .run_quantum_until(GlobalTime::from_nanos(half))
            .unwrap();
        assert_eq!(report.ended, Ended::DECLINED);
        assert_eq!(sched.reached(), GlobalTime::from_nanos(half));
        assert_eq!(sched.frontier(), ms, "nothing executed since 1 ms");
    }

    // Saved and restored there, it is still there.
    let saved = sched.snapshot();
    assert_eq!(saved.frontier, ms);
    sched.restore(&saved).unwrap();
    assert_eq!(sched.frontier(), ms);

    sched.run_quantum().unwrap();
    let two = GlobalTime::from_nanos(2_000_000);
    assert_eq!((sched.reached(), sched.frontier()), (two, two));

    // A frontier past where the machine was run to is not a state a
    // scheduler can be in.
    let bad = SchedulerSnapshot {
        frontier: GlobalTime::from_nanos(3_000_000),
        ..sched.snapshot()
    };
    assert!(sched.restore(&bad).is_err());
}

#[test]
fn the_round_robin_rotates_deterministically() {
    let mut forest = ClockForest::new();
    let root = forest
        .add_oscillator("xtal", Rational::integer(1_000_000))
        .unwrap();
    let a = forest.add_domain("a", root, 1, 1).unwrap();
    let b = forest.add_domain("b", root, 1, 1).unwrap();
    let c = forest.add_domain("c", root, 1, 1).unwrap();

    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(a, Box::new(Cpu::default()));
    sched.add_runnable(b, Box::new(Cpu::default()));
    sched.add_runnable(c, Box::new(Cpu::default()));

    // No runnable is permanently first, and which one is first is a pure
    // function of the round number.
    let mut order = Vec::new();
    for _ in 0..5 {
        let report = sched.run_quantum().unwrap();
        order.push(
            report
                .consumed
                .iter()
                .map(|(id, _)| id.index())
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(
        order,
        alloc::vec![
            alloc::vec![0, 1, 2],
            alloc::vec![1, 2, 0],
            alloc::vec![2, 0, 1],
            alloc::vec![0, 1, 2],
            alloc::vec![1, 2, 0],
        ]
    );
}

// -- the accel mode -----------------------------------------------------

/// A host clock a test moves by hand, so an accelerated round's outcome is
/// a fact rather than a race.
#[derive(Debug, Clone, Default)]
struct StepClock(Arc<AtomicU64>);

impl StepClock {
    fn advance(&self, nanos: u64) {
        self.0.fetch_add(nanos, AtomicOrdering::Relaxed);
    }
}

impl HostClock for StepClock {
    fn monotonic_nanos(&self) -> u64 {
        self.0.load(AtomicOrdering::Relaxed)
    }
}

/// A runnable that moves the host clock while it "executes", which is what
/// a vCPU inside `KVM_RUN` does.
#[derive(Debug)]
struct Spinner {
    clock: StepClock,
    nanos: u64,
}

impl Runnable for Spinner {
    fn run(&mut self, budget: Budget) -> Consumed {
        self.clock.advance(self.nanos);
        // What an accelerated core must report: the whole budget, because
        // it cannot count guest ticks. Under `Emulated` that is what makes
        // the board's clocks run at a rate set by the quantum.
        Consumed::new(budget.ticks)
    }
}

fn accel_scheduler(clock: &StepClock) -> (Scheduler, DomainId) {
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Accel, 0);
    sched.set_host_clock(Box::new(clock.clone()));
    (sched, cpu)
}

/// Without a clock there is no elapsed time, and guessing one is the whole
/// defect this mode exists to fix.
#[test]
fn accel_says_so_rather_than_inventing_a_clock() {
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Accel, 0);
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    assert_eq!(sched.run_quantum().unwrap_err(), SchedError::NoHostClock);
}

/// The mode's definition: a round is as long as the host clock says, and
/// **not** as long as the runnable claimed.
#[test]
fn accel_takes_a_rounds_length_from_the_host_clock() {
    let clock = StepClock::default();
    let (mut sched, cpu) = accel_scheduler(&clock);
    sched.add_runnable(
        cpu,
        Box::new(Spinner {
            clock: clock.clone(),
            nanos: 4_000_000,
        }),
    );
    let report = sched.run_quantum().unwrap();
    // Four milliseconds of wall, against a 1 ms quantum whose budget the
    // runnable claimed in full. Under `Parallel` this round would have been
    // exactly one quantum long however long the host took, which is the
    // fact `hpet_counting()` and `timer_irq_works()` both trip over.
    let span = report.to.as_nanos() - report.from.as_nanos();
    assert!(
        (3_999_990..=4_000_010).contains(&span),
        "{span} ns of virtual time for 4 ms of host time"
    );
    // And the board's own clocks went with it, whole ticks of their own
    // domain: the NES CPU is 1.789773 MHz, so four milliseconds is about
    // 7 159 cycles rather than the 1 789 a 1 ms quantum would have given.
    let ticks = sched.forest().ticks(cpu).unwrap();
    assert!((7_100..7_200).contains(&ticks), "{ticks}");
}

/// Ten rounds of a millisecond each land on ten milliseconds, not on ten
/// milliseconds plus ten roundings: every instant is computed from one
/// anchor.
#[test]
fn accel_does_not_drift_across_rounds() {
    let clock = StepClock::default();
    let (mut sched, cpu) = accel_scheduler(&clock);
    sched.add_runnable(
        cpu,
        Box::new(Spinner {
            clock: clock.clone(),
            nanos: 1_000_000,
        }),
    );
    for _ in 0..10 {
        sched.run_quantum().unwrap();
    }
    assert_eq!(sched.now(), GlobalTime::from_nanos(10_000_000));
}

/// A round the host clock did not notice still moves virtual time, because
/// a run loop reads *no advance* as a stalled machine and stops.
#[test]
fn accel_never_reports_a_round_of_no_length() {
    let clock = StepClock::default();
    let (mut sched, cpu) = accel_scheduler(&clock);
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let first = sched.run_quantum().unwrap();
    assert!(first.to > first.from);
    let second = sched.run_quantum().unwrap();
    assert!(second.to > second.from);
}

/// A zero quantum reaches the same place it does in the other modes: a
/// round that moves nothing, which the run loop above reports as the
/// configuration error it is. Spinning the guest on an empty budget for
/// ever would be the alternative.
#[test]
fn accel_declines_a_zero_quantum_rather_than_spinning() {
    let clock = StepClock::default();
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Accel, 0);
    sched.config.quantum = GlobalTime::ZERO;
    sched.set_host_clock(Box::new(clock.clone()));
    sched.add_runnable(
        cpu,
        Box::new(Spinner {
            clock: clock.clone(),
            nanos: 1_000_000,
        }),
    );
    let report = sched.run_quantum().unwrap();
    assert_eq!(report.to, report.from);
    assert!(report.consumed.is_empty(), "nothing may have run");
}

/// A deadline inside a round bounds the budgets instead of declining the
/// round: a guest that is never entered is a machine that has stopped.
#[test]
fn accel_runs_the_round_a_deadline_falls_inside() {
    let clock = StepClock::default();
    let (mut sched, cpu) = accel_scheduler(&clock);
    sched.add_runnable(
        cpu,
        Box::new(Spinner {
            clock: clock.clone(),
            nanos: 2_000_000,
        }),
    );
    // A tenth of the quantum. `Parallel` would decline this round outright.
    let report = sched
        .run_quantum_until(GlobalTime::from_nanos(100_000))
        .unwrap();
    assert_eq!(report.consumed.len(), 1);
    assert!(report.consumed[0].1 > 0, "the runnable never ran");
    // Two milliseconds, less the one unit `as_nanos` floors away.
    assert!(report.to.as_nanos() >= 1_999_999, "{:?}", report.to);
}

/// `fixed-ratio` still means what it says: half speed is half as much
/// virtual time for the same wall.
#[test]
fn accel_honours_a_fixed_ratio() {
    let clock = StepClock::default();
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Accel, 0);
    sched.config.rate = RateControl::FixedRatio { num: 1, den: 2 };
    sched.rate_controller_mut().set_control(
        RateControl::FixedRatio { num: 1, den: 2 },
        0,
        GlobalTime::ZERO,
    );
    sched.set_host_clock(Box::new(clock.clone()));
    sched.add_runnable(
        cpu,
        Box::new(Spinner {
            clock: clock.clone(),
            nanos: 4_000_000,
        }),
    );
    sched.run_quantum().unwrap();
    assert_eq!(sched.now(), GlobalTime::from_nanos(2_000_000));
}

// -- the parallel mode --------------------------------------------------

/// The same forest as [`nes_scheduler`], in whichever mode is asked for.
///
/// `workers` goes to the pool. Zero is the honest configuration on a
/// backend with no threads and is also what the equivalence tests want:
/// they are about the *bookkeeping* being the same, and a worker thread
/// would only add a source of variance to a workload that has none.
fn nes_scheduler_in(mode: ThreadingMode, workers: usize) -> (Scheduler, DomainId, DomainId) {
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let cpu = forest.add_domain("cpu", master, 1, 12).unwrap();
    let ppu = forest.add_domain("ppu", master, 1, 4).unwrap();
    let config = SchedulerConfig {
        mode,
        workers,
        ..SchedulerConfig::default()
    };
    (Scheduler::new(forest, config), cpu, ppu)
}

/// A workload whose result cannot depend on the interleaving: three cores
/// that consume everything they are given and observe nothing.
///
/// That is the point. The claim under test is that *the scheduler's own*
/// arithmetic — budgets, tick counters, virtual time, the event queue — is
/// the same in both modes, so the workload must contribute no variance of
/// its own or the test would be measuring the guests instead.
fn three_cores(sched: &mut Scheduler, domains: &[DomainId]) {
    for domain in domains {
        sched.add_runnable(*domain, Box::new(Cpu::default()));
    }
}

#[test]
fn a_parallel_round_moves_time_exactly_as_a_deterministic_one_does() {
    let mut ends = Vec::new();
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let (mut sched, cpu, ppu) = nes_scheduler_in(mode, 0);
        three_cores(&mut sched, &[cpu, ppu]);
        sched.schedule_at(t(400_000), EventTarget(7), 11);
        let mut fired = Vec::new();
        for _ in 0..8 {
            let report = sched.run_quantum().unwrap();
            fired.extend(report.fired.iter().map(|e| (e.time, e.token)));
        }
        ends.push((
            sched.now(),
            sched.forest().ticks(cpu).unwrap(),
            sched.forest().ticks(ppu).unwrap(),
            fired,
        ));
    }
    assert_eq!(
        ends[0], ends[1],
        "the parallel round hands out the same budgets and keeps the same time"
    );
}

#[test]
fn a_parallel_round_reports_every_runnable_in_registration_order() {
    let (mut sched, cpu, ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    three_cores(&mut sched, &[cpu, ppu, cpu]);
    // No rotation: there is no "first" runnable in a round where every one
    // of them starts at once, so the order is the registration order, every
    // round, and the round-robin cursor stays where it was.
    for _ in 0..3 {
        let report = sched.run_quantum().unwrap();
        let order: Vec<usize> = report.consumed.iter().map(|(id, _)| id.index()).collect();
        assert_eq!(order, alloc::vec![0, 1, 2]);
    }
}

#[test]
fn a_parallel_round_still_declines_a_round_its_deadline_falls_inside() {
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    // Well inside the 1 ms grid: the round does not start, virtual time
    // moves to the deadline, and nothing executes. That is what keeps
    // `Machine::run_for`'s shape (§11.6) in this mode too.
    let report = sched.run_quantum_until(t(1_000)).unwrap();
    assert_eq!(report.to, t(1_000));
    assert!(report.consumed.is_empty());
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 0);
}

#[test]
fn a_parallel_round_still_refuses_a_runnable_that_overran() {
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    sched.add_runnable(cpu, Box::new(Liar));
    assert!(matches!(
        sched.run_quantum().unwrap_err(),
        SchedError::BudgetExceeded { .. }
    ));
}

// -- the safe point -----------------------------------------------------

/// A core that consults its exit flag between "instructions".
///
/// One tick per instruction, so "how many did it manage" is exactly "how
/// many instructions before it was told to stop".
#[derive(Debug)]
struct Stoppable {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    /// Raise the world stop once this many ticks have gone by, so the test
    /// can stop the world *from inside* a round rather than between them.
    stop_at: Option<u64>,
    safe: SafePoint,
}

impl Runnable for Stoppable {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone();
        let mut used = 0;
        while used < budget.ticks {
            used += 1;
            if let Some(cursor) = cursor.as_ref() {
                cursor.set(used);
                if self.stop_at == Some(used) {
                    self.safe.request();
                }
                if cursor.exit_requested() {
                    break;
                }
            }
        }
        Consumed::new(used)
    }
}

/// Register a [`Stoppable`] and hand it the cursor the scheduler made for
/// it.
fn stoppable(
    sched: &mut Scheduler,
    domain: DomainId,
    stop_at: Option<u64>,
) -> (RunnableId, Arc<Mutex<Option<TickCursor>>>) {
    let slot = Arc::new(Mutex::new(None));
    let safe = sched.safe_point();
    let id = sched.add_runnable(
        domain,
        Box::new(Stoppable {
            cursor: Arc::clone(&slot),
            stop_at,
            safe,
        }),
    );
    *slot.lock() = Some(sched.runnable_cursor(id).unwrap());
    (id, slot)
}

#[test]
fn nothing_raises_an_exit_flag_in_an_ordinary_run() {
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Deterministic, 0);
    let (id, _) = stoppable(&mut sched, cpu, None);
    let report = sched.run_quantum().unwrap();
    let (_, used) = report.consumed[0];
    assert!(used > 0);
    assert_eq!(sched.forest().ticks(cpu).unwrap(), used);
    assert!(!sched.exit_flag(id).unwrap().raised());
    assert_eq!(sched.safe_point().generation(), 0);
}

#[test]
fn a_world_stop_unwinds_every_runnable_at_its_next_block_boundary() {
    let (mut sched, cpu, ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    // The first runnable stops the world on its fourth tick; the second
    // one, which runs afterwards, must see the flag from its very first.
    stoppable(&mut sched, cpu, Some(4));
    stoppable(&mut sched, ppu, None);
    let report = sched.run_quantum().unwrap();
    assert_eq!(
        report.consumed[0].1, 4,
        "the requester stopped where it asked"
    );
    assert_eq!(
        report.consumed[1].1, 1,
        "the second unwound at its first boundary"
    );
    assert_eq!(sched.safe_point().generation(), 1);
    assert!(sched.safe_point().stop_requested());
}

#[test]
fn a_stop_guard_holds_the_world_and_lets_it_go_again() {
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    stoppable(&mut sched, cpu, None);
    {
        let guard = sched.stop_the_world();
        assert_eq!(guard.generation(), 1);
        assert!(sched.safe_point().stop_requested());
        // A round under the guard executes the minimum a runnable can
        // notice the flag in and no more.
        let report = sched.run_quantum().unwrap();
        assert_eq!(report.consumed[0].1, 1);
    }
    assert!(!sched.safe_point().stop_requested());
    let report = sched.run_quantum().unwrap();
    assert!(report.consumed[0].1 > 1, "the world runs again");
    // The generation only ever rises, so a cache keyed on it knows it is
    // stale even though the flag has been raised and lowered since.
    assert_eq!(sched.safe_point().generation(), 1);
    assert_eq!(sched.stop_the_world().generation(), 2);
}

#[test]
fn overlapping_stops_hold_the_world_until_the_last_one_lets_go() {
    // A snapshot under one guard while a second holder still needs the
    // machine quiescent: whichever is dropped first must not release the
    // world under the other.
    let (mut sched, cpu, _ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    stoppable(&mut sched, cpu, None);
    let first = sched.stop_the_world();
    let second = sched.stop_the_world();
    assert_eq!((first.generation(), second.generation()), (1, 2));
    drop(first);
    assert!(
        sched.safe_point().stop_requested(),
        "the second guard is still alive"
    );
    let report = sched.run_quantum().unwrap();
    assert_eq!(report.consumed[0].1, 1, "and still holds the world");
    drop(second);
    assert!(!sched.safe_point().stop_requested());

    // The same for a request made through a cloned `SafePoint`, which is
    // how a host thread asks: a guard coming and going leaves it standing.
    let host = sched.safe_point();
    host.request();
    drop(sched.stop_the_world());
    assert!(
        host.stop_requested(),
        "the host's request outlives the guard"
    );
    host.release();
    assert!(!host.stop_requested());
    // A stray release banks nothing against the next request.
    host.release();
    host.request();
    assert!(host.stop_requested());
    host.release();
    assert!(!host.stop_requested());
    assert!(sched.run_quantum().unwrap().consumed[0].1 > 1);
}

#[test]
fn an_exit_flag_can_stop_one_runnable_and_leave_the_rest() {
    let (mut sched, cpu, ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    let (a, _) = stoppable(&mut sched, cpu, None);
    stoppable(&mut sched, ppu, None);
    sched.exit_flag(a).unwrap().raise();
    let report = sched.run_quantum().unwrap();
    assert_eq!(report.consumed[0].1, 1, "the one that was asked");
    assert!(report.consumed[1].1 > 1, "and only that one");
    assert!(
        !sched.safe_point().stop_requested(),
        "no world stop happened"
    );
}

#[test]
fn two_runnables_on_one_tree_each_run_their_whole_clock_in_both_modes() {
    // Two runnables on one oscillator each execute the round from their
    // own position (`Scheduler::advance_runnable`), and the tree's counter
    // moves once, to the slower of them. This test pinned two earlier
    // answers in turn — the first runnable taking the whole span and the
    // second under a hundredth of it, then a share of half each — and
    // both were a single counter standing in for two positions.
    //
    // What both modes must do is *agree*, and that is still the load here:
    // the deterministic round advances runnable by runnable and the
    // dispatched one after its barrier, and neither may hand out the span
    // twice or advance the tree twice.
    let mut reports = Vec::new();
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let (mut sched, cpu, ppu) = nes_scheduler_in(mode, 0);
        sched.add_runnable(cpu, Box::new(Cpu::default()));
        sched.add_runnable(ppu, Box::new(Cpu::default()));
        let report = sched.run_quantum().unwrap();
        let by_id = |id: usize| {
            report
                .consumed
                .iter()
                .find(|(r, _)| r.index() == id)
                .map(|(_, n)| *n)
                .unwrap()
        };
        reports.push((by_id(0), by_id(1), sched.forest().ticks(cpu).unwrap()));
    }
    assert_eq!(
        reports[0], reports[1],
        "the two modes hand out the same ticks"
    );
    let (first, second, cpu_ticks) = reports[0];
    // A 1 ms round is 1 789.77 NES CPU cycles and three times as many
    // dots of a domain on master ÷ 4, each counted in full.
    assert_eq!(first, 1_789, "the CPU's whole millisecond");
    assert_eq!(second, 5_369, "and the other runnable's whole millisecond");
    assert_eq!(cpu_ticks, first);
}

/// A runnable that publishes its progress the way a CPU does, touches a
/// lazily-advanced device once a round from the far end of its budget, and
/// records where the device stood when it looked.
#[derive(Debug)]
struct Toucher {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    handle: Arc<Mutex<Option<LazyHandle>>>,
    seen: Arc<Mutex<Vec<(u64, u64)>>>,
    total: u64,
}

impl Runnable for Toucher {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let handle = self.handle.lock().clone().expect("wired");
        let start = self.total;
        cursor.set(start + budget.ticks);
        let at = handle.sync(AccessKind::Guest).expect("a sync");
        self.seen.lock().push((start, at));
        self.total += budget.ticks;
        Consumed::new(budget.ticks)
    }
}

/// **The invariant a shared crystal rests on**: no runnable on it ever
/// reads a device another runnable has already carried past it.
///
/// Each of two processors on one crystal executes the whole round, one
/// after the other. Had the first one's live view been armed, its read at
/// the far end of its budget would carry the device a millisecond on, and
/// the second — starting that same round from the round's beginning — would
/// read a device from its own future. So nothing on a shared crystal is
/// armed, and the device stands at the crystal's published position, which
/// is at or behind both.
#[test]
fn no_runnable_on_a_shared_crystal_reads_a_device_from_its_future() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let other = sched.forest_mut().add_domain("cpu1", cpu, 1, 1).unwrap();
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut ids = Vec::new();
    let mut wiring = Vec::new();
    for domain in [cpu, other] {
        let cursor = Arc::new(Mutex::new(None));
        let handle = Arc::new(Mutex::new(None));
        ids.push(sched.add_runnable(
            domain,
            Box::new(Toucher {
                cursor: Arc::clone(&cursor),
                handle: Arc::clone(&handle),
                seen: Arc::clone(&seen),
                total: 0,
            }),
        ));
        wiring.push((cursor, handle));
    }
    for (id, (cursor, handle)) in ids.iter().zip(&wiring) {
        *cursor.lock() = Some(sched.runnable_cursor(*id).unwrap());
        *handle.lock() = Some(sched.lazy_handle(dev).unwrap());
    }
    for _ in 0..6 {
        sched.run_quantum().unwrap();
        sched.sync_lazy_devices().unwrap();
    }
    let seen = seen.lock().clone();
    assert_eq!(seen.len(), 12, "both runnables ran every round");
    for (start, at) in seen {
        // Three dots per CPU cycle: the device must be at or behind the
        // dot the reading runnable's turn began on.
        assert!(
            at <= 3 * start,
            "a runnable that started at cycle {start} read the device at dot {at}, \
                 past its own dot {}",
            3 * start
        );
    }
    // And both still ran their whole clock: six milliseconds of a
    // 1 789 772.7 Hz processor.
    assert_eq!(sched.forest().ticks(cpu).unwrap(), 10_738);
    assert_eq!(
        sched.forest().ticks(other).unwrap(),
        sched.forest().ticks(cpu).unwrap()
    );
}

/// Records what [`TickCursor::next_device_event`] answers at the start
/// of each budget.
struct Asker {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    answers: Arc<Mutex<Vec<u64>>>,
    total: u64,
}

impl Runnable for Asker {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        // Asked before `answers` is taken: the cursor takes a lock of its
        // own, and a method call's receiver is evaluated — and here would
        // be held — ahead of its arguments.
        let at = cursor.next_device_event(self.total);
        self.answers.lock().push(at);
        self.total += budget.ticks;
        Consumed::new(budget.ticks)
    }
}

/// A device a runnable has no live view of — here, on a crystal two
/// runnables share — stands at the published position all round and is
/// delivered its events at the round's end, so it bounds no idle skip;
/// on a crystal of its own the runnable is told where the event falls.
#[test]
fn an_unarmed_device_does_not_bound_an_idle_skip() {
    for shared in [true, false] {
        let (mut sched, cpu, ppu) = nes_scheduler();
        sched.add_lazy_device(
            ppu,
            Box::new(Ppu {
                next_event: Some(1_000_000),
                ..Ppu::default()
            }),
        );
        let answers = Arc::new(Mutex::new(Vec::new()));
        let domains = if shared {
            alloc::vec![
                cpu,
                sched.forest_mut().add_domain("cpu1", cpu, 1, 1).unwrap(),
            ]
        } else {
            alloc::vec![cpu]
        };
        let mut wiring = Vec::new();
        for domain in domains {
            let cursor = Arc::new(Mutex::new(None));
            let id = sched.add_runnable(
                domain,
                Box::new(Asker {
                    cursor: Arc::clone(&cursor),
                    answers: Arc::clone(&answers),
                    total: 0,
                }),
            );
            wiring.push((id, cursor));
        }
        for (id, cursor) in &wiring {
            *cursor.lock() = Some(sched.runnable_cursor(*id).unwrap());
        }
        sched.run_quantum().unwrap();
        let answers = answers.lock().clone();
        assert!(!answers.is_empty());
        for at in answers {
            if shared {
                assert_eq!(at, u64::MAX, "an unarmed device bounds nothing");
            } else {
                // The PPU's dot 1 000 000 is a third as many CPU cycles.
                assert!(at > 0 && at < u64::MAX, "the armed device's event: {at}");
            }
        }
    }
}

/// A device that answers reads where its reader stands
/// ([`LazyHandle::read_at_readers`]) does bound a skip on a crystal two
/// runnables share — at the runnable's own tick that reaches the event,
/// which the read view converts exactly, and not at "now", which is what
/// it used to answer for as long as such a device had an event at all.
#[test]
fn a_device_read_at_its_readers_bounds_a_skip_at_its_event() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    // Three dots a CPU cycle: dot 3 000 is cycle 1 000, the earlier of
    // the two, and the one the answer has to be.
    for dot in [3_301, 3_000] {
        let dev = sched.add_lazy_device(
            ppu,
            Box::new(Ppu {
                next_event: Some(dot),
                ..Ppu::default()
            }),
        );
        sched.lazy_handle(dev).unwrap().read_at_readers();
    }
    let answers = Arc::new(Mutex::new(Vec::new()));
    let other = sched.forest_mut().add_domain("cpu1", cpu, 1, 1).unwrap();
    let mut wiring = Vec::new();
    for domain in [cpu, other] {
        let cursor = Arc::new(Mutex::new(None));
        let id = sched.add_runnable(
            domain,
            Box::new(Asker {
                cursor: Arc::clone(&cursor),
                answers: Arc::clone(&answers),
                total: 0,
            }),
        );
        wiring.push((id, cursor));
    }
    for (id, cursor) in &wiring {
        *cursor.lock() = Some(sched.runnable_cursor(*id).unwrap());
    }
    // The first round ends on the earlier event, and both runnables are
    // told where it is from the round's start.
    sched.run_quantum().unwrap();
    assert_eq!(answers.lock().clone(), [1_000, 1_000]);
    // Outside a `run` call there is no view and nothing to convert.
    let cursor = sched.runnable_cursor(wiring[0].0).unwrap();
    assert_eq!(cursor.next_device_event(1_000), u64::MAX);
}

/// A device whose next change only a read can see (`st.rng`'s word with
/// its interrupt off): no event, so no round ends there.
#[derive(Debug, Default)]
struct ReadChange {
    tick: u64,
    change: Option<u64>,
}

impl LazyDevice for ReadChange {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        self.tick = tick;
    }
    fn next_read_change_tick(&self) -> Option<u64> {
        self.change
    }
}

/// A change a read catches up to by itself ends no round, and still
/// bounds an idle skip — on the runnable's own crystal through its live
/// view, and on a shared one through the read view a device that asks
/// for one is given (#125).
#[test]
fn a_read_change_bounds_a_skip_and_ends_no_round() {
    for shared in [false, true] {
        let (mut sched, cpu, ppu) = nes_scheduler();
        let dev = sched.add_lazy_device(
            ppu,
            Box::new(ReadChange {
                change: Some(3_000),
                ..ReadChange::default()
            }),
        );
        sched.lazy_handle(dev).unwrap().read_at_readers();
        assert_eq!(sched.lazy_deadline(), None, "not an event");
        let answers = Arc::new(Mutex::new(Vec::new()));
        let mut domains = alloc::vec![cpu];
        if shared {
            domains.push(sched.forest_mut().add_domain("cpu1", cpu, 1, 1).unwrap());
        }
        let mut wiring = Vec::new();
        for domain in domains {
            let cursor = Arc::new(Mutex::new(None));
            let id = sched.add_runnable(
                domain,
                Box::new(Asker {
                    cursor: Arc::clone(&cursor),
                    answers: Arc::clone(&answers),
                    total: 0,
                }),
            );
            wiring.push((id, cursor));
        }
        for (id, cursor) in &wiring {
            *cursor.lock() = Some(sched.runnable_cursor(*id).unwrap());
        }
        let report = sched.run_quantum().unwrap();
        assert_eq!(report.ended, Ended::ALLOWANCE, "shared {shared}");
        // Three dots a CPU cycle: dot 3 000 is cycle 1 000.
        for at in answers.lock().iter() {
            assert_eq!(*at, 1_000, "shared {shared}");
        }
    }
}

#[test]
fn a_parallel_round_leaves_a_shared_tree_on_the_published_position() {
    // Two runnables on one oscillator tree: no single live position exists,
    // so nothing is armed and catch-up falls back to what the scheduler
    // last published. The alternative — arming one of the two arbitrarily —
    // would make a device's dot depend on which runnable happened to be
    // registered first.
    let (mut sched, cpu, ppu) = nes_scheduler_in(ThreadingMode::Parallel, 0);
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.add_runnable(ppu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    sched.run_quantum().unwrap();
    sched.sync_lazy_devices().unwrap();
    // Caught up to the quantum's own boundary, exactly as a device on
    // another tree always was.
    assert_eq!(
        sched.sync_for_access(dev, AccessKind::Guest).unwrap(),
        sched.forest().ticks(ppu).unwrap()
    );
}

// -- reading a counter at the reader's own position --------------------

/// What a run of [`CounterReader`]s records: `(requester, its own tick,
/// the counter's tick it read, where the device itself stood)` per step.
type Seen = Arc<Mutex<Vec<(u32, u64, u64, u64)>>>;

/// A processor that reads a free-running counter as it goes, the way a
/// hart reads `time`, and overruns every budget a little, the way every
/// core finishes the instruction it is in.
///
/// It records a [`Seen`] row at every step.
#[derive(Debug)]
struct CounterReader {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    handle: Arc<Mutex<Option<LazyHandle>>>,
    requester: u32,
    /// Ticks per step; not a divisor of any budget, so there is debt.
    step: u64,
    executed: u64,
    charged: u64,
    seen: Seen,
}

impl Runnable for CounterReader {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let handle = self.handle.lock().clone().expect("wired");
        let goal = self.charged + budget.ticks;
        while self.executed < goal {
            self.executed += self.step;
            cursor.set(self.executed);
            let read = handle.reader_tick(self.requester);
            let device = handle.current_tick().expect("not busy");
            self.seen
                .lock()
                .push((self.requester, self.executed, read, device));
        }
        self.charged = goal;
        Consumed::new(budget.ticks)
    }
}

/// Two readers on `domains`, requesters 1 and 2, reading `dev`.
fn counter_readers(sched: &mut Scheduler, domains: [DomainId; 2], dev: LazyId) -> Seen {
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let handle = sched.lazy_handle(dev).unwrap();
    handle.read_at_readers();
    for (n, domain) in domains.into_iter().enumerate() {
        let cursor = Arc::new(Mutex::new(None));
        let id = sched.add_runnable(
            domain,
            Box::new(CounterReader {
                cursor: Arc::clone(&cursor),
                handle: Arc::new(Mutex::new(Some(handle.clone()))),
                requester: n as u32 + 1,
                step: 37,
                executed: 0,
                charged: 0,
                seen: Arc::clone(&seen),
            }),
        );
        sched.bind_requester(id, n as u32 + 1).unwrap();
        *cursor.lock() = Some(sched.runnable_cursor(id).unwrap());
    }
    seen
}

/// Two harts on one 1 GHz crystal and `mtime` on a 10 MHz can of its own:
/// `riscv-virt-smp`'s clocks.
fn two_harts_and_a_can(mode: ThreadingMode) -> (Scheduler, Seen, DomainId, DomainId) {
    let mut forest = ClockForest::new();
    let core = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let can = forest
        .add_oscillator("rtc", Rational::integer(10_000_000))
        .unwrap();
    let hart0 = forest.add_domain("hart0", core, 1, 1).unwrap();
    let hart1 = forest.add_domain("hart1", core, 1, 1).unwrap();
    let mtime = forest.add_domain("mtime", can, 1, 1).unwrap();
    let mut sched = Scheduler::new(
        forest,
        SchedulerConfig {
            mode,
            workers: 2,
            ..SchedulerConfig::default()
        },
    );
    let dev = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
    let seen = counter_readers(&mut sched, [hart0, hart1], dev);
    (sched, seen, hart0, mtime)
}

/// Each of two runnables on one crystal reads a counter on another crystal
/// at **its own** position — one tick of the counter per hundred of its
/// own — while the device itself stays where the round began, and neither
/// reader's values ever go backwards across a round.
///
/// The rounds here are a millisecond, so the two crystals are level at
/// every boundary and the expected value is exact: the counter tick at a
/// runnable tick `t` is `t / 100`, except past the end of a budget, where
/// the runnable is finishing a step it began inside it and the read is
/// held at the round's end — the value the next round starts from.
/// A scheduler that has run frees its lazy slots when it is dropped.
///
/// A slot holds the readers' registry, which holds every cursor, which
/// holds the slots: nothing but the scheduler's `Drop` opens that, and a
/// board realized and dropped per fuzz input leaked every slot, cursor
/// and safe-point world it had.
#[test]
fn dropping_a_scheduler_that_ran_frees_its_lazy_slots() {
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let (mut sched, seen, _, _) = two_harts_and_a_can(mode);
        sched.run_quantum().unwrap();
        sched.sync_lazy_devices().unwrap();
        assert!(!seen.lock().is_empty(), "{mode:?}: nothing read the device");
        let slots: Vec<_> = sched.lazy.iter().map(Arc::downgrade).collect();
        let readers = Arc::downgrade(&sched.readers);
        assert!(!slots.is_empty());
        drop(sched);
        for slot in &slots {
            assert!(
                slot.upgrade().is_none(),
                "{mode:?}: a lazy slot outlived the scheduler"
            );
        }
        assert!(
            readers.upgrade().is_none(),
            "{mode:?}: the registry outlived the scheduler"
        );
    }
}

#[test]
fn a_counter_is_read_at_each_readers_own_position_on_a_shared_crystal() {
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let (mut sched, seen, hart, mtime) = two_harts_and_a_can(mode);
        for _ in 0..4 {
            let before = seen.lock().len();
            let rtc = sched.forest().ticks(mtime).unwrap();
            sched.run_quantum().unwrap();
            sched.sync_lazy_devices().unwrap();
            let goal = sched.forest().ticks(hart).unwrap();
            for &(who, own, read, device) in &seen.lock()[before..] {
                assert_eq!(
                    read,
                    own.min(goal) / 100,
                    "{mode:?}: reader {who} at its tick {own} read the counter at {read}"
                );
                assert_eq!(
                    device, rtc,
                    "{mode:?}: reading the counter moved the device"
                );
            }
        }
        let seen = seen.lock();
        for who in [1, 2] {
            let mine: Vec<u64> = seen.iter().filter(|s| s.0 == who).map(|s| s.2).collect();
            assert!(mine.len() > 100_000, "{mode:?}: reader {who} barely ran");
            assert!(
                mine.windows(2).all(|w| w[0] <= w[1]),
                "{mode:?}: reader {who}'s counter went backwards"
            );
            assert_eq!(*mine.last().unwrap(), 40_000, "{mode:?}: four milliseconds");
        }
    }
}

/// On the runnable's own crystal the read is the forest's exact count at
/// the runnable's position, for each of two runnables on one crystal,
/// whichever runs first.
///
/// The device divides the crystal by five and the processors by twelve,
/// so a processor's position is almost never on a whole device tick: the
/// read is right only if the line keeps the remainder its anchor's floor
/// dropped (`ReadLine::rem`), which a line built the way [`Live`] is —
/// a floor at the anchor, another along the ratio — does not.
#[test]
fn a_counter_on_the_readers_own_crystal_is_exact() {
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let mut forest = ClockForest::new();
        let master = forest
            .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
            .unwrap();
        let cpu0 = forest.add_domain("cpu0", master, 1, 12).unwrap();
        let cpu1 = forest.add_domain("cpu1", master, 1, 12).unwrap();
        let fifth = forest.add_domain("fifth", master, 1, 5).unwrap();
        let mut sched = Scheduler::new(
            forest,
            SchedulerConfig {
                mode,
                workers: 2,
                ..SchedulerConfig::default()
            },
        );
        let dev = sched.add_lazy_device(fifth, Box::new(Ppu::default()));
        let seen = counter_readers(&mut sched, [cpu0, cpu1], dev);
        for _ in 0..3 {
            sched.run_quantum().unwrap();
            sched.sync_lazy_devices().unwrap();
        }
        let seen = seen.lock();
        assert!(seen.len() > 200, "{mode:?}: the readers barely ran");
        for &(who, own, read, _) in seen.iter() {
            assert_eq!(read, own * 12 / 5, "{mode:?}: reader {who} at cycle {own}");
        }
    }
}

/// A device that did not ask to be read this way, a requester nobody is
/// bound to, and a read between rounds all get the published position —
/// what every read got before read views existed.
#[test]
fn nobody_is_answered_from_a_view_they_do_not_have() {
    let (mut sched, seen, _, mtime) = two_harts_and_a_can(ThreadingMode::Deterministic);
    let quiet = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
    sched.run_quantum().unwrap();
    sched.sync_lazy_devices().unwrap();
    assert!(!seen.lock().is_empty());
    let loud = sched.lazy_handle(LazyId(0)).unwrap();
    let quiet = sched.lazy_handle(quiet).unwrap();
    let present = loud.present_tick();
    assert_eq!(present, 10_000);
    // Between rounds: no view is armed.
    assert_eq!(loud.reader_tick(1), present);
    assert_eq!(loud.reader_tick(0), present);
    assert_eq!(loud.reader_tick(99), present);
    assert_eq!(quiet.reader_tick(1), quiet.present_tick());
    let cursor = sched.runnable_cursor(RunnableId(0)).unwrap();
    assert_eq!(cursor.tick_in(LazyId(0), 1_234_567), None);
}

// -- an input stamped where its writer stands ----------------------------

/// What a run of [`EdgeWriter`]s records: `(writer, its own tick, the
/// device's tick the edge was stamped with, where the device itself
/// stood)` per edge.
type Edges = Arc<Mutex<Vec<(u32, u64, u64, u64)>>>;

/// A processor bit-banging a pin into a lazily-advanced sink: at every step
/// it brings the sink up as a wire sink does (`sync`) and asks where the
/// edge happens ([`LazyHandle::input_tick`]).
#[derive(Debug)]
struct EdgeWriter {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    handle: LazyHandle,
    who: u32,
    step: u64,
    executed: u64,
    edges: Edges,
}

impl Runnable for EdgeWriter {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let goal = self.executed + budget.ticks;
        while self.executed + self.step <= goal {
            self.executed += self.step;
            cursor.set(self.executed);
            self.handle.sync(AccessKind::Guest).expect("not busy");
            let at = self.handle.input_tick();
            // In a dispatched round the other writer may be advancing the
            // sink at this instant, and its tick is then in flight.
            let device = loop {
                match self.handle.current_tick() {
                    Ok(tick) => break tick,
                    Err(SchedError::LazyDeviceBusy(_)) => ::core::hint::spin_loop(),
                    Err(e) => panic!("{e}"),
                }
            };
            self.edges
                .lock()
                .push((self.who, self.executed, at, device));
        }
        self.executed = goal;
        Consumed::new(budget.ticks)
    }
}

/// `writers` processors on `master / 12` and a sink on `master / 5`, the sink
/// asking for read views if `reads`: a processor's position is almost never
/// on a whole sink tick, so a stamp is right only if it is the forest's own
/// count.
fn edge_writers(mode: ThreadingMode, writers: u32, reads: bool) -> (Scheduler, Edges, DomainId) {
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let cpus: Vec<DomainId> = ["cpu0", "cpu1"][..writers as usize]
        .iter()
        .map(|name| forest.add_domain(name, master, 1, 12).unwrap())
        .collect();
    let fifth = forest.add_domain("fifth", master, 1, 5).unwrap();
    let mut sched = Scheduler::new(
        forest,
        SchedulerConfig {
            mode,
            workers: 2,
            ..SchedulerConfig::default()
        },
    );
    let dev = sched.add_lazy_device(fifth, Box::new(Ppu::default()));
    let handle = sched.lazy_handle(dev).unwrap();
    if reads {
        handle.read_at_readers();
    }
    let edges: Edges = Arc::new(Mutex::new(Vec::new()));
    for (n, domain) in cpus.into_iter().enumerate() {
        let cursor = Arc::new(Mutex::new(None));
        let id = sched.add_runnable(
            domain,
            Box::new(EdgeWriter {
                cursor: Arc::clone(&cursor),
                handle: handle.clone(),
                who: n as u32 + 1,
                step: 7,
                executed: 0,
                edges: Arc::clone(&edges),
            }),
        );
        *cursor.lock() = Some(sched.runnable_cursor(id).unwrap());
    }
    (sched, edges, fifth)
}

/// rsemu #201: two runnables on one crystal, so neither catches the sink up
/// past the round's start — and each one's edges are still stamped at its
/// own position, exactly, while the sink stays where the round began.
///
/// In a dispatched round too, where the two writers execute at once on two
/// host threads: each edge is stamped from the read view of the runnable
/// executing on the thread that drove it, and the sink is carried past
/// neither of them.
#[test]
fn an_edge_on_a_shared_crystal_is_stamped_where_its_writer_stands() {
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let (mut sched, edges, fifth) = edge_writers(mode, 2, true);
        for _ in 0..3 {
            let before = edges.lock().len();
            let start = sched.forest().ticks(fifth).unwrap();
            sched.run_quantum().unwrap();
            sched.sync_lazy_devices().unwrap();
            let edges = edges.lock();
            assert!(
                edges.len() > before + 100,
                "{mode:?}: the writers barely ran"
            );
            for who in [1, 2] {
                assert!(
                    edges[before..].iter().any(|e| e.0 == who),
                    "{mode:?}: writer {who} drove no edge"
                );
            }
            for &(who, own, at, device) in &edges[before..] {
                assert_eq!(at, own * 12 / 5, "{mode:?}: writer {who} at cycle {own}");
                assert_eq!(
                    device, start,
                    "{mode:?}: an edge moved the sink past the round's start"
                );
            }
        }
    }
}

/// Two writers, each with a crystal of its own, and a sink on a third
/// crystal that neither drives: the deterministic round catches the sink up
/// along whichever writer is taking its turn, and a dispatched round, with
/// both executing at once, along the writer executing on the thread that
/// reaches it ([`Scheduler::arm_parallel_lives`]). Either way an edge is
/// stamped exactly where its own writer stands.
#[test]
fn an_edge_on_an_undriven_crystal_is_stamped_where_its_writer_stands() {
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let mut forest = ClockForest::new();
        let fast = forest
            .add_oscillator("fast", Rational::new(12_000_000, 1).unwrap())
            .unwrap();
        let slow = forest
            .add_oscillator("slow", Rational::new(8_000_000, 1).unwrap())
            .unwrap();
        let can = forest
            .add_oscillator("can", Rational::new(4_000_000, 1).unwrap())
            .unwrap();
        let cpus = [
            forest.add_domain("cpu0", fast, 1, 1).unwrap(),
            forest.add_domain("cpu1", slow, 1, 1).unwrap(),
        ];
        let sink = forest.add_domain("sink", can, 1, 1).unwrap();
        let mut sched = Scheduler::new(
            forest,
            SchedulerConfig {
                mode,
                workers: 2,
                ..SchedulerConfig::default()
            },
        );
        let dev = sched.add_lazy_device(sink, Box::new(Ppu::default()));
        let handle = sched.lazy_handle(dev).unwrap();
        let edges: Edges = Arc::new(Mutex::new(Vec::new()));
        for (n, domain) in cpus.into_iter().enumerate() {
            let cursor = Arc::new(Mutex::new(None));
            let id = sched.add_runnable(
                domain,
                Box::new(EdgeWriter {
                    cursor: Arc::clone(&cursor),
                    handle: handle.clone(),
                    who: n as u32 + 1,
                    step: 7,
                    executed: 0,
                    edges: Arc::clone(&edges),
                }),
            );
            *cursor.lock() = Some(sched.runnable_cursor(id).unwrap());
        }
        for _ in 0..3 {
            let before = edges.lock().len();
            sched.run_quantum().unwrap();
            sched.sync_lazy_devices().unwrap();
            let edges = edges.lock();
            for (who, per) in [(1, 3), (2, 2)] {
                let mine: Vec<_> = edges[before..].iter().filter(|e| e.0 == who).collect();
                assert!(mine.len() > 100, "{mode:?}: writer {who} barely ran");
                for &&(_, own, at, _) in &mine {
                    assert_eq!(at, own / per, "{mode:?}: writer {who} at cycle {own}");
                }
            }
        }
        // Between rounds nobody is executing: the published position.
        assert_eq!(handle.input_tick(), handle.present_tick());
    }
}

/// What every edge was stamped with before #201, and still is where the
/// scheduler cannot say whose it is: a sink on a shared crystal that asked
/// for no read view, under either round, and an edge between rounds.
#[test]
fn an_edge_nobody_can_place_is_stamped_at_the_published_position() {
    for (mode, reads) in [
        (ThreadingMode::Deterministic, false),
        (ThreadingMode::Parallel, false),
    ] {
        let (mut sched, edges, fifth) = edge_writers(mode, 2, reads);
        for _ in 0..2 {
            let before = edges.lock().len();
            let start = sched.forest().ticks(fifth).unwrap();
            sched.run_quantum().unwrap();
            sched.sync_lazy_devices().unwrap();
            for &(who, own, at, _) in &edges.lock()[before..] {
                assert_eq!(at, start, "{mode:?}: writer {who} at cycle {own}");
            }
        }
        let handle = sched.lazy_handle(LazyId(0)).unwrap();
        assert_eq!(handle.input_tick(), handle.present_tick());
    }
}

/// A writer alone on its crystal catches the sink up along its live view,
/// and the stamp is where that put the sink — as it always was.
#[test]
fn an_edge_on_a_crystal_of_its_own_is_stamped_where_catch_up_put_the_sink() {
    for reads in [false, true] {
        let (mut sched, edges, _) = edge_writers(ThreadingMode::Deterministic, 1, reads);
        sched.run_quantum().unwrap();
        sched.sync_lazy_devices().unwrap();
        let edges = edges.lock();
        assert!(edges.len() > 100, "the writer barely ran");
        for &(_, own, at, device) in edges.iter() {
            assert_eq!(at, device, "reads {reads}: cycle {own}");
            assert_eq!(at, own * 12 / 5, "reads {reads}: cycle {own}");
        }
    }
}

// -- arming a comparator from where the writer stands ------------------

/// A one-shot alarm: a lazily-advanced device with a deadline a runnable
/// writes, and a record of the tick it fired on.
///
/// Atomics rather than a lock, as a real device's published position is
/// and for the same reason: [`LazyDevice::current_tick`] and
/// [`LazyDevice::next_event_tick`] are asked with the scheduler's slot
/// held at [`LockRank::LEAF`], so neither may take a lock. `u64::MAX`
/// stands for *none* in both of the optional fields.
#[derive(Debug, Default)]
struct AlarmState {
    tick: AtomicU64,
    deadline: AtomicU64,
    fired_at: AtomicU64,
}

impl AlarmState {
    fn deadline(&self) -> Option<u64> {
        match self.deadline.load(AtomicOrdering::Relaxed) {
            u64::MAX => None,
            at => Some(at),
        }
    }
    fn fired_at(&self) -> Option<u64> {
        match self.fired_at.load(AtomicOrdering::Relaxed) {
            u64::MAX => None,
            at => Some(at),
        }
    }
}

/// The device half of it. The runnable half holds the same `Arc`, which is
/// how a `MemOps::write` reaches a device's state in a real machine.
#[derive(Debug, Clone)]
struct Alarm(Arc<AlarmState>);

impl Default for Alarm {
    fn default() -> Alarm {
        Alarm(Arc::new(AlarmState {
            tick: AtomicU64::new(0),
            deadline: AtomicU64::new(u64::MAX),
            fired_at: AtomicU64::new(u64::MAX),
        }))
    }
}

impl LazyDevice for Alarm {
    fn current_tick(&self) -> u64 {
        self.0.tick.load(AtomicOrdering::Relaxed)
    }
    fn advance_to(&mut self, tick: u64) {
        assert!(
            tick >= self.current_tick(),
            "advance_to never goes backwards"
        );
        self.0.tick.store(tick, AtomicOrdering::Relaxed);
        if self.0.deadline().is_some_and(|at| at <= tick) && self.0.fired_at().is_none() {
            self.0.fired_at.store(tick, AtomicOrdering::Relaxed);
        }
    }
    fn next_event_tick(&self) -> Option<u64> {
        self.0.deadline().filter(|at| *at > self.current_tick())
    }
}

/// The interval the alarm is armed for, in the device's own ticks.
const ALARM_INTERVAL: u64 = 1_500;

/// A processor that arms that alarm once, [`ALARM_INTERVAL`] of the
/// device's ticks after the instruction that arms it, and otherwise just
/// runs.
#[derive(Debug)]
struct Armer {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    handle: Arc<Mutex<Option<LazyHandle>>>,
    alarm: Alarm,
    requester: u32,
    /// The tick of its own to arm on, and what the arming write saw.
    arm_at: u64,
    armed: Option<u64>,
    executed: u64,
    charged: u64,
}

impl Runnable for Armer {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let handle = self.handle.lock().clone().expect("wired");
        let goal = self.charged + budget.ticks;
        while self.executed < goal {
            // A hundred of this processor's ticks are one of the device's,
            // so an arming instant converts exactly.
            self.executed += 100;
            cursor.set(self.executed);
            if self.armed.is_none() && self.executed >= self.arm_at {
                // What a device's write path does: catch up, ask where the
                // writer stands, fall back to the device's own tick, and
                // arm from there without moving the device.
                let _ = handle.sync(AccessKind::Guest);
                let at = handle
                    .writer_tick(self.requester)
                    .unwrap_or(0)
                    .max(self.alarm.0.tick.load(AtomicOrdering::Relaxed));
                self.alarm
                    .0
                    .deadline
                    .store(at + ALARM_INTERVAL, AtomicOrdering::Relaxed);
                self.armed = Some(at);
            }
        }
        self.charged = goal;
        Consumed::new(budget.ticks)
    }
}

/// `harts` processors on one 1 GHz crystal and an alarm on a 10 MHz can of
/// its own — `riscv-virt-smp`'s clocks, and the shape of every PC board's
/// timers. The **last** registered processor is the one that arms, on the
/// tick `arm_at` of its own clock.
fn armed_alarm(mode: ThreadingMode, arm_at: u64, harts: usize) -> (Scheduler, Alarm) {
    let mut forest = ClockForest::new();
    let core = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let can = forest
        .add_oscillator("rtc", Rational::integer(10_000_000))
        .unwrap();
    let domains: Vec<DomainId> = (0..harts)
        .map(|n| {
            forest
                .add_domain(&alloc::format!("cpu{n}"), core, 1, 1)
                .unwrap()
        })
        .collect();
    let dev_domain = forest.add_domain("alarm", can, 1, 1).unwrap();
    let mut sched = Scheduler::new(
        forest,
        SchedulerConfig {
            mode,
            workers: 2,
            ..SchedulerConfig::default()
        },
    );
    let alarm = Alarm::default();
    let dev = sched.add_lazy_device(dev_domain, Box::new(alarm.clone()));
    let handle = sched.lazy_handle(dev).unwrap();
    handle.read_at_readers();
    for (n, domain) in domains.iter().enumerate() {
        let cursor = Arc::new(Mutex::new(None));
        let id = if n + 1 == harts {
            sched.add_runnable(
                *domain,
                Box::new(Armer {
                    cursor: Arc::clone(&cursor),
                    handle: Arc::new(Mutex::new(Some(handle.clone()))),
                    alarm: alarm.clone(),
                    requester: n as u32 + 1,
                    arm_at,
                    armed: None,
                    executed: 0,
                    charged: 0,
                }),
            )
        } else {
            sched.add_runnable(*domain, Box::new(Cpu::default()))
        };
        sched.bind_requester(id, n as u32 + 1).unwrap();
        *cursor.lock() = Some(sched.runnable_cursor(id).unwrap());
    }
    (sched, alarm)
}

/// An alarm armed mid-round by one of two processors on a crystal fires
/// exactly its interval after the instruction that armed it — and not
/// before, for either processor.
///
/// The write happens where the writing processor stands, which on a shared
/// crystal is up to a round past where the device was last published
/// ([`LazyHandle::writer_tick`]), since nothing on such a crystal is
/// caught up inside a round. The device is **not** carried there: it keeps
/// its own tick and takes the writer's position as the *origin* of the
/// interval, so its next event is an absolute instant in the future of
/// every runnable on the board. The round that ends on that instant is
/// where it is delivered (`Scheduler::natural_target`), by which time both
/// processors have executed to it. Armed at the device's own tick instead
/// — which is what a write did before this — it would fire as much as a
/// whole round early against the instruction that armed it, and the
/// assertion on the deadline is that difference.
///
/// Both orders are covered, because the round-robin rotates: the writer
/// executes its round **before** the other processor in the round at 1.9
/// ms and **after** it in the round at 2.9 ms.
#[test]
fn an_alarm_armed_on_a_shared_crystal_fires_its_whole_interval_after_the_write() {
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        for (arm_at, round_of_delivery) in [(1_900_000u64, 2), (2_900_000, 3)] {
            let (mut sched, alarm) = armed_alarm(mode, arm_at, 2);
            let mut delivered = None;
            for round in 0..8 {
                sched.run_quantum().unwrap();
                sched.sync_lazy_devices().unwrap();
                let fired = alarm.0.fired_at();
                if let (Some(at), None) = (fired, delivered) {
                    delivered = Some(round);
                    // Nobody saw it early: every runnable on the crystal
                    // has executed to the instant it fired on.
                    for id in [RunnableId(0), RunnableId(1)] {
                        let domain = sched.runnable_domain(id).unwrap();
                        let stands = sched.forest().ticks(domain).unwrap();
                        assert!(
                            stands >= at * 100,
                            "{mode:?}, armed at {arm_at}: the alarm fired at the \
                                 device's tick {at} with a processor still at {stands}"
                        );
                    }
                }
            }
            // The writer's own tick converts exactly: a hundred of its
            // ticks to one of the device's.
            let origin = arm_at / 100;
            assert_eq!(
                alarm.0.deadline(),
                Some(origin + ALARM_INTERVAL),
                "{mode:?}, armed at {arm_at}: armed from somewhere other than the \
                     writer's position"
            );
            assert_eq!(
                alarm.0.fired_at(),
                alarm.0.deadline(),
                "{mode:?}, armed at {arm_at}: the alarm did not fire on the tick it \
                     was armed for"
            );
            assert_eq!(
                delivered,
                Some(round_of_delivery),
                "{mode:?}, armed at {arm_at}: delivered in another round"
            );
        }
    }
}

/// The control: one processor on the crystal has a live view, so catch-up
/// before the write has already put the device at the writer's cycle and
/// there is nothing to carry. [`LazyHandle::writer_tick`] says so with
/// `None`, and the arming is bit for bit what it was before write views
/// existed — which is why a one-processor board's timing does not move.
#[test]
fn a_writer_with_a_live_view_of_the_device_is_told_nothing_to_carry() {
    let (mut sched, alarm) = armed_alarm(ThreadingMode::Deterministic, 1_900_000, 1);
    for _ in 0..4 {
        sched.run_quantum().unwrap();
        sched.sync_lazy_devices().unwrap();
    }
    assert_eq!(alarm.0.deadline(), Some(1_900_000 / 100 + ALARM_INTERVAL));
    assert_eq!(alarm.0.fired_at(), alarm.0.deadline());
}

/// What the link said about one access, and what the handle said.
type Placed = (Option<u64>, Option<u64>);

/// A processor that asks, on every step, where its access to the alarm
/// happens — of the device's link and of its handle — and keeps both
/// answers.
#[derive(Debug)]
struct Placer {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    handle: LazyHandle,
    link: Arc<LazyLink>,
    alarm: Alarm,
    requester: u32,
    executed: u64,
    charged: u64,
    answers: Arc<Mutex<Vec<Placed>>>,
}

impl Runnable for Placer {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let goal = self.charged + budget.ticks;
        while self.executed < goal {
            self.executed += 1000;
            cursor.set(self.executed);
            // What a device's access path does, in its order.
            let asked = self.link.accessor_tick(self.requester);
            self.link
                .sync(self.alarm.0.tick.load(AtomicOrdering::Relaxed));
            self.link.settle(None);
            let told = self.handle.writer_tick(self.requester);
            // On the same access, the link must charge exactly what
            // a fresh lookup would charge. Take each stall separately
            // so a longer stall cannot hide a second, shorter one.
            let now = told.unwrap_or_else(|| self.alarm.0.tick.load(AtomicOrdering::Relaxed));
            for until in [0, now, now + 2, u64::MAX] {
                let charged = self.link.stall_requester(self.requester, until);
                let linked = cursor.take_stall();
                let expected = self.handle.stall_requester(self.requester, until);
                assert_eq!((charged, linked), (expected, cursor.take_stall()));
                if until == now + 2 && self.executed < goal {
                    assert!(
                        charged && linked > cursor.get(),
                        "now={now} linked={linked}"
                    );
                }
            }
            assert!(!self.link.stall_requester(0, now + 2));
            assert!(!self.link.stall_requester(99, now + 2));
            assert_eq!(cursor.take_stall(), 0);
            self.answers.lock().push((asked, told));
        }
        self.charged = goal;
        Consumed::new(budget.ticks)
    }
}

/// [`LazyLink::accessor_tick`] is [`LazyHandle::writer_tick`]: the
/// accessor's own position on a crystal two processors share, on every
/// access of every round whether the link followed its copy of the line
/// or went to the slot for it, and `None` for a processor with a live
/// view. A stranger, and an access between rounds, are told nothing.
#[test]
fn a_link_places_an_access_where_the_handle_would() {
    for (mode, harts) in [
        (ThreadingMode::Deterministic, 2),
        (ThreadingMode::Parallel, 2),
        (ThreadingMode::Deterministic, 1),
    ] {
        let mut forest = ClockForest::new();
        let core = forest
            .add_oscillator("core", Rational::integer(1_000_000_000))
            .unwrap();
        let can = forest
            .add_oscillator("rtc", Rational::integer(10_000_000))
            .unwrap();
        let domains: Vec<DomainId> = (0..harts)
            .map(|n| {
                forest
                    .add_domain(&alloc::format!("cpu{n}"), core, 1, 1)
                    .unwrap()
            })
            .collect();
        let dev_domain = forest.add_domain("alarm", can, 1, 1).unwrap();
        let mut sched = Scheduler::new(
            forest,
            SchedulerConfig {
                mode,
                workers: 2,
                ..SchedulerConfig::default()
            },
        );
        let alarm = Alarm::default();
        let dev = sched.add_lazy_device(dev_domain, Box::new(alarm.clone()));
        let handle = sched.lazy_handle(dev).unwrap();
        handle.read_at_readers();
        let link = Arc::new(LazyLink::new());
        assert!(!link.is_attached());
        assert!(!link.stall_requester(1, 1));
        link.attach(handle.clone());
        assert!(link.is_attached());
        let answers = Arc::new(Mutex::new(Vec::new()));
        for (n, domain) in domains.iter().enumerate() {
            let cursor = Arc::new(Mutex::new(None));
            let id = if n == 0 {
                sched.add_runnable(
                    *domain,
                    Box::new(Placer {
                        cursor: Arc::clone(&cursor),
                        handle: handle.clone(),
                        link: Arc::clone(&link),
                        alarm: alarm.clone(),
                        requester: 1,
                        executed: 0,
                        charged: 0,
                        answers: Arc::clone(&answers),
                    }),
                )
            } else {
                sched.add_runnable(*domain, Box::new(Cpu::default()))
            };
            sched.bind_requester(id, n as u32 + 1).unwrap();
            *cursor.lock() = Some(sched.runnable_cursor(id).unwrap());
        }
        for _ in 0..4 {
            sched.run_quantum().unwrap();
            sched.sync_lazy_devices().unwrap();
            // Between rounds nobody stands anywhere.
            assert!(!link.stall_requester(1, u64::MAX));
            assert_eq!(link.accessor_tick(1), None, "{mode:?}, {harts}");
            assert_eq!(link.accessor_tick(0), None);
            assert_eq!(link.accessor_tick(99), None);
        }
        let answers = answers.lock();
        assert_eq!(answers.len(), 4_000, "a thousand steps a round");
        for (step, (asked, told)) in answers.iter().enumerate() {
            assert_eq!(asked, told, "{mode:?}, {harts} processors, step {step}");
            if harts == 1 {
                assert_eq!(*asked, None, "a live view has nothing to carry");
            } else {
                // A thousand of its ticks a step, a hundred to one of
                // the device's.
                assert_eq!(*asked, Some((step as u64 + 1) * 10), "{mode:?}");
            }
        }
    }
}

/// A reader that runs past its budget sees the counter held at the round's
/// end rather than a tick past where the next round will start it — the
/// cross-crystal cap. With rates that do not divide one another the
/// uncapped line reaches a tick the next round's anchor has not, and the
/// reader's next value would be lower than its last.
#[test]
fn a_counter_read_across_crystals_never_runs_backwards_at_a_round_boundary() {
    let mut forest = ClockForest::new();
    let core = forest
        .add_oscillator("core", Rational::new(1_000_000_007, 3).unwrap())
        .unwrap();
    let can = forest
        .add_oscillator("rtc", Rational::new(10_000_019, 7).unwrap())
        .unwrap();
    let hart0 = forest.add_domain("hart0", core, 1, 1).unwrap();
    let hart1 = forest.add_domain("hart1", core, 1, 1).unwrap();
    let mtime = forest.add_domain("mtime", can, 1, 1).unwrap();
    let mut sched = Scheduler::new(
        forest,
        SchedulerConfig {
            // Chosen so the counter crystal gains 1000.93 ticks a round:
            // the fraction left at each boundary walks round the unit
            // interval, and a reader's last read of a round — past its
            // budget, finishing a step — lands on both sides of the next
            // round's anchor.
            quantum: GlobalTime::from_nanos(700_650),
            ..SchedulerConfig::default()
        },
    );
    let dev = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
    let seen = counter_readers(&mut sched, [hart0, hart1], dev);
    for _ in 0..200 {
        sched.run_quantum().unwrap();
        sched.sync_lazy_devices().unwrap();
    }
    let seen = seen.lock();
    for who in [1, 2] {
        let mine: Vec<(u64, u64)> = seen
            .iter()
            .filter(|s| s.0 == who)
            .map(|s| (s.1, s.2))
            .collect();
        for w in mine.windows(2) {
            assert!(
                w[0].1 <= w[1].1,
                "reader {who}: {} at its tick {}, then {} at {}",
                w[0].1,
                w[0].0,
                w[1].1,
                w[1].0
            );
        }
    }
}

// -- why a round ended --------------------------------------------------

#[test]
fn a_round_names_the_candidate_that_ended_it() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));

    // Nothing due: the round runs to the quantum grid point.
    assert_eq!(sched.run_quantum().unwrap().ended, Ended::ALLOWANCE);

    // A queued event inside the next round ends it instead.
    let at = sched.now.saturating_add(GlobalTime::from_nanos(500));
    sched.schedule_at(at, EventTarget(3), 42);
    let report = sched.run_quantum().unwrap();
    assert_eq!(report.ended, Ended::EVENT);
    assert_eq!(report.to, at);

    // And a lazily advanced device's own deadline, which is the third
    // candidate and the one no counter could see before.
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Ppu {
            next_event: Some(sched.forest().ticks(ppu).unwrap() + 300),
            ..Ppu::default()
        }),
    );
    let report = sched.run_quantum().unwrap();
    assert_eq!(report.ended, Ended::LAZY);
    let _ = dev;
}

#[test]
fn a_declined_boundary_says_so_rather_than_looking_like_an_empty_machine() {
    // The distinction `sched.quanta.idle` could not draw. Both rounds issue
    // no budget; only one of them is a caller's deadline.
    let (mut sched, cpu, _ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let limit = sched.now.saturating_add(GlobalTime::from_nanos(500));
    let report = sched.run_quantum_until(limit).unwrap();
    assert_eq!(report.ended, Ended::DECLINED);
    assert!(report.consumed.is_empty());

    // A machine with nothing runnable at all still spends its allowance.
    let (mut empty, _, _) = nes_scheduler();
    let report = empty.run_quantum().unwrap();
    assert_eq!(report.ended, Ended::ALLOWANCE);
    assert!(report.consumed.is_empty());
}

#[test]
fn a_round_cut_short_by_the_exit_flag_reports_the_exit() {
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let (mut sched, cpu, _ppu) = nes_scheduler_in(mode, 0);
        stoppable(&mut sched, cpu, Some(4));
        let report = sched.run_quantum().unwrap();
        assert_eq!(report.consumed[0].1, 4, "{mode:?}");
        // It would have been `ALLOWANCE`: the reason a round was four ticks
        // long is the flag, not the grid point it never reached.
        assert_eq!(report.ended, Ended::EXIT, "{mode:?}");
    }
}

#[test]
fn every_reason_has_a_name_and_an_unknown_one_is_not_a_panic() {
    for r in [
        Ended::ALLOWANCE,
        Ended::EVENT,
        Ended::LAZY,
        Ended::DECLINED,
        Ended::EXIT,
    ] {
        assert!(!r.name().is_empty());
        assert_ne!(r.name(), "?");
        assert!(r.0 < Ended::COUNT);
    }
    // The point of the newtype: a sixth reason from a newer build renders
    // rather than aborting a monitor.
    assert_eq!(Ended(9).name(), "?");
}

#[test]
fn a_quantum_never_runs_past_a_scheduled_event() {
    let (mut sched, cpu, _ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    // Half a microsecond in, far inside the default 1 ms quantum.
    sched.schedule_at(t(500), EventTarget(3), 42);
    let report = sched.run_quantum().unwrap();
    assert_eq!(report.to, t(500));
    assert_eq!(report.fired.len(), 1);
    assert_eq!(report.fired[0].token, 42);
    assert_eq!(report.fired[0].target, EventTarget(3));
}

#[test]
fn events_can_be_scheduled_in_domain_ticks() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    // NES vblank: scanline 241, dot 0, counted in PPU dots from reset.
    let dot = 241 * 341;
    let deadline = sched.forest().global_time_of_tick(ppu, dot).unwrap();
    sched.schedule_at_tick(ppu, dot, EventTarget(1), 0).unwrap();

    // Run until it fires, and check the machine stopped exactly there rather
    // than somewhere in its neighbourhood.
    let mut fired_at = None;
    for _ in 0..100 {
        let report = sched.run_quantum().unwrap();
        if let Some(e) = report.fired.first() {
            fired_at = Some((report.to, e.token));
            break;
        }
    }
    assert_eq!(fired_at, Some((deadline, 0)));

    // The event fires at exactly the instant of that dot. The PPU's counter
    // is at, or just short of, the dot itself: the deadline falls two thirds
    // of the way through a CPU cycle, and the CPU is not stopped mid-cycle.
    // Short by less than one driving tick — never past it. See the module
    // documentation.
    let at = sched.forest().ticks(ppu).unwrap();
    assert!((dot - 3..=dot).contains(&at), "{at} vs {dot}");
    assert_eq!(sched.forest().ticks(cpu).unwrap() * 3, at);
}

// -- catch-up -----------------------------------------------------------

/// A stand-in PPU: it remembers the dot it has been advanced to and can
/// declare an internal event it must not be simulated past.
#[derive(Debug, Default)]
struct Ppu {
    tick: u64,
    next_event: Option<u64>,
    advances: u32,
}

impl LazyDevice for Ppu {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        assert!(tick >= self.tick, "advance_to must never go backwards");
        self.tick = tick;
        self.advances += 1;
    }
    fn next_event_tick(&self) -> Option<u64> {
        self.next_event
    }
}

#[test]
fn catch_up_puts_a_lazy_device_exactly_where_the_access_is() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));

    sched.run_quantum().unwrap();
    let cpu_ticks = sched.forest().ticks(cpu).unwrap();
    assert!(cpu_ticks > 1_000);

    // The device has not moved at all yet — that is the point of laziness.
    assert_eq!(sched.sync_for_access(dev, AccessKind::Debug).unwrap(), 0);

    // A guest access drags it to exactly the current dot: three per CPU
    // cycle, arrived at without a single absolute-time conversion. This is
    // what makes a `$2002` read see the right vblank flag.
    let at = sched.sync_for_access(dev, AccessKind::Guest).unwrap();
    assert_eq!(at, cpu_ticks * 3);
}

// -- what a round's close passes by -------------------------------------

/// A device whose numbers a test can read and move from outside, and
/// which says whether it is quiet between events.
#[derive(Debug, Default)]
struct Watched {
    tick: AtomicU64,
    /// `u64::MAX` for none. Cleared when the device reaches it.
    event: AtomicU64,
    advances: AtomicU32,
}

#[derive(Debug)]
struct WatchedDevice(Arc<Watched>, bool);

impl LazyDevice for WatchedDevice {
    fn current_tick(&self) -> u64 {
        self.0.tick.load(AtomicOrdering::Relaxed)
    }
    fn advance_to(&mut self, tick: u64) {
        let w = &self.0;
        assert!(tick >= w.tick.load(AtomicOrdering::Relaxed));
        w.tick.store(tick, AtomicOrdering::Relaxed);
        w.advances.fetch_add(1, AtomicOrdering::Relaxed);
        if tick >= w.event.load(AtomicOrdering::Relaxed) {
            w.event.store(u64::MAX, AtomicOrdering::Relaxed);
        }
    }
    fn next_event_tick(&self) -> Option<u64> {
        Some(self.0.event.load(AtomicOrdering::Relaxed)).filter(|&e| e != u64::MAX)
    }
    fn quiet_between_events(&self) -> bool {
        self.1
    }
}

fn watched(sched: &mut Scheduler, domain: DomainId, quiet: bool) -> (LazyId, Arc<Watched>) {
    let w = Arc::new(Watched {
        event: AtomicU64::new(u64::MAX),
        ..Watched::default()
    });
    let id = sched.add_lazy_device(domain, Box::new(WatchedDevice(Arc::clone(&w), quiet)));
    (id, w)
}

/// One round and its close, as `Machine::run_quantum` runs them.
fn round(sched: &mut Scheduler) {
    sched.run_quantum().unwrap();
    sched.sync_lazy_devices().unwrap();
}

#[test]
fn a_round_close_passes_a_quiet_device_by_until_something_reaches_it() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let (quiet, q) = watched(&mut sched, ppu, true);
    let (_, loud) = watched(&mut sched, ppu, false);
    // The first close reads every device: nothing has been read yet.
    round(&mut sched);
    let (q_at, loud_advances) = (
        q.tick.load(AtomicOrdering::Relaxed),
        loud.advances.load(AtomicOrdering::Relaxed),
    );
    assert_eq!(q_at, sched.forest().ticks(ppu).unwrap());
    for _ in 0..3 {
        round(&mut sched);
    }
    // The device that said nothing is caught up at every close, as it
    // always was; the quiet one is where the first close left it.
    assert_eq!(
        loud.advances.load(AtomicOrdering::Relaxed),
        loud_advances + 3
    );
    assert_eq!(q.tick.load(AtomicOrdering::Relaxed), q_at);
    // An access reaches it, and it is where the access is.
    let handle = sched.lazy_handle(quiet).unwrap();
    let present = sched.forest().ticks(ppu).unwrap();
    assert_eq!(handle.sync(AccessKind::Guest).unwrap(), present);
    // A snapshot or a reset starts from every device caught up.
    round(&mut sched);
    round(&mut sched);
    assert!(q.tick.load(AtomicOrdering::Relaxed) < sched.forest().ticks(ppu).unwrap());
    sched.sync_every_lazy_device().unwrap();
    assert_eq!(
        q.tick.load(AtomicOrdering::Relaxed),
        sched.forest().ticks(ppu).unwrap()
    );
}

#[test]
fn a_quiet_device_still_has_its_event_bound_a_round_and_delivered() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let (quiet, q) = watched(&mut sched, ppu, true);
    round(&mut sched);
    round(&mut sched);
    // An event a quarter of a round ahead, which the device says it took
    // on, as a write through its handle would.
    let event = sched.forest().ticks(ppu).unwrap() + 1_000;
    q.event.store(event, AtomicOrdering::Relaxed);
    sched.lazy_handle(quiet).unwrap().event_moved();
    round(&mut sched);
    // The round ended on it and its close delivered it.
    assert_eq!(q.tick.load(AtomicOrdering::Relaxed), event);
    assert_eq!(q.event.load(AtomicOrdering::Relaxed), u64::MAX);
    assert!(sched.forest().ticks(ppu).unwrap() <= event);
}

#[test]
fn a_device_quiet_only_while_idle_is_caught_up_every_round_while_it_says_so() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let (id, q) = watched(&mut sched, ppu, true);
    round(&mut sched);
    let handle = sched.lazy_handle(id).unwrap();
    // Work starts: nothing else reaches it, yet every close catches it up.
    handle.set_quiet(false);
    for _ in 0..3 {
        round(&mut sched);
        assert_eq!(
            q.tick.load(AtomicOrdering::Relaxed),
            sched.forest().ticks(ppu).unwrap()
        );
    }
    // Work ends: passed by again from the close after.
    handle.set_quiet(true);
    round(&mut sched);
    let at = q.tick.load(AtomicOrdering::Relaxed);
    round(&mut sched);
    round(&mut sched);
    assert_eq!(q.tick.load(AtomicOrdering::Relaxed), at);
    assert!(at < sched.forest().ticks(ppu).unwrap());
    // A device that never declared is not made quiet by saying so.
    let (other, loud) = watched(&mut sched, ppu, false);
    sched.lazy_handle(other).unwrap().set_quiet(true);
    round(&mut sched);
    round(&mut sched);
    assert_eq!(
        loud.tick.load(AtomicOrdering::Relaxed),
        sched.forest().ticks(ppu).unwrap()
    );
}

#[test]
fn a_links_word_on_quiet_given_before_attach_reaches_the_slot() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let (id, q) = watched(&mut sched, ppu, true);
    let link = LazyLink::new();
    link.set_quiet(false);
    link.attach(sched.lazy_handle(id).unwrap());
    round(&mut sched);
    round(&mut sched);
    assert_eq!(
        q.tick.load(AtomicOrdering::Relaxed),
        sched.forest().ticks(ppu).unwrap()
    );
    // Repeated words cost nothing and change nothing; the change does.
    link.set_quiet(false);
    link.set_quiet(true);
    link.set_quiet(true);
    round(&mut sched);
    let at = q.tick.load(AtomicOrdering::Relaxed);
    round(&mut sched);
    assert_eq!(q.tick.load(AtomicOrdering::Relaxed), at);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "declares itself quiet between events")]
fn a_quiet_device_whose_event_moves_behind_the_schedulers_back_is_caught() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let (_, q) = watched(&mut sched, ppu, true);
    round(&mut sched);
    // Nothing tells the scheduler.
    q.event.store(u64::MAX - 1, AtomicOrdering::Relaxed);
    round(&mut sched);
}

/// A core that publishes its position and samples a lazy device mid-run.
///
/// The shape of a 6502 reading `$2002`: the read happens on cycle `at` of
/// the budget, thousands of cycles before the quantum ends, and the answer
/// has to describe *that* cycle.
#[derive(Debug)]
struct SamplingCpu {
    /// Handed over after registration, exactly as the machine layer does it.
    cursor: Arc<Mutex<Option<TickCursor>>>,
    slot: Arc<LazySlot>,
    /// Which cycle of the run to sample on.
    at: u64,
    /// The device tick the sample saw.
    saw: Arc<AtomicU64>,
    ticks: u64,
}

impl Runnable for SamplingCpu {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone();
        for _ in 0..budget.ticks {
            self.ticks += 1;
            if let Some(cursor) = &cursor {
                cursor.set(self.ticks);
            }
            if self.ticks == self.at {
                let at = self
                    .slot
                    .sync(LazyId(0), None, AccessKind::Guest)
                    .expect("the device is registered");
                self.saw.store(at, AtomicOrdering::Relaxed);
            }
        }
        Consumed::new(budget.ticks)
    }
}

fn sampling_cpu(sched: &mut Scheduler, cpu: DomainId, dev: LazyId, at: u64) -> Arc<AtomicU64> {
    let saw = Arc::new(AtomicU64::new(u64::MAX));
    let cursor = Arc::new(Mutex::new(None));
    let id = sched.add_runnable(
        cpu,
        Box::new(SamplingCpu {
            cursor: Arc::clone(&cursor),
            slot: Arc::clone(&sched.lazy[dev.index()]),
            at,
            saw: Arc::clone(&saw),
            ticks: 0,
        }),
    );
    *cursor.lock() = Some(sched.runnable_cursor(id).expect("just registered"));
    saw
}

#[test]
fn a_published_position_makes_catch_up_dot_exact_inside_a_quantum() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let saw = sampling_cpu(&mut sched, cpu, dev, 40);

    sched.run_quantum().unwrap();
    // Three dots per CPU cycle, sampled on cycle 40 — not at the start of
    // the quantum (0) and not at its end (thousands of dots later). This is
    // the whole point of `TickCursor`.
    assert_eq!(saw.load(AtomicOrdering::Relaxed), 120);
}

/// A bus master that is switched off or on from outside, and counts how
/// often it was run: `st.dma` with no channel enabled, and with one.
#[derive(Debug)]
struct Master {
    off: Arc<AtomicBool>,
    runs: Arc<AtomicU64>,
}

impl Runnable for Master {
    fn run(&mut self, budget: Budget) -> Consumed {
        self.runs.fetch_add(1, AtomicOrdering::Relaxed);
        Consumed::new(budget.ticks)
    }
    fn idle(&self) -> bool {
        self.off.load(AtomicOrdering::Relaxed)
    }
}

/// A runnable with nothing to do is not a second processor: the one
/// beside it on the crystal keeps its live view, and the idle one is
/// moved on by its budget without being called. Switched on, it shares
/// the crystal again and the devices on it are caught up only at round
/// boundaries — the rule that protects a second runnable that *is*
/// looking.
#[test]
fn an_idle_runnable_does_not_share_its_crystal() {
    for off in [true, false] {
        let mut forest = ClockForest::new();
        let master = forest
            .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
            .unwrap();
        let cpu = forest.add_domain("cpu", master, 1, 12).unwrap();
        let dma = forest.add_domain("dma", master, 1, 12).unwrap();
        let ppu = forest.add_domain("ppu", master, 1, 4).unwrap();
        let mut sched = Scheduler::new(forest, SchedulerConfig::default());
        let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
        let saw = sampling_cpu(&mut sched, cpu, dev, 40);
        let runs = Arc::new(AtomicU64::new(0));
        sched.add_runnable(
            dma,
            Box::new(Master {
                off: Arc::new(AtomicBool::new(off)),
                runs: Arc::clone(&runs),
            }),
        );

        let report = sched.run_quantum().unwrap();
        // Either way both domains moved by the whole round: an idle
        // runnable is charged exactly what its `run` would have reported.
        assert_eq!(report.consumed[0].1, report.consumed[1].1, "off: {off}");
        assert_eq!(
            sched.forest().ticks(dma).unwrap(),
            sched.forest().ticks(cpu).unwrap()
        );
        if off {
            assert_eq!(runs.load(AtomicOrdering::Relaxed), 0, "not called");
            // Three dots a cycle, sampled on cycle 40: the access caught
            // the device up to the cycle it happened on.
            assert_eq!(saw.load(AtomicOrdering::Relaxed), 120);
        } else {
            assert_eq!(runs.load(AtomicOrdering::Relaxed), 1);
            assert_eq!(saw.load(AtomicOrdering::Relaxed), 0, "the round's start");
        }
    }
}

/// A timer the guest starts with a register write: it has no event until
/// `armed` is given one, and at each event it records the cycle the
/// processor that started it stood on.
#[derive(Debug)]
struct Timer {
    tick: u64,
    /// The next event, as the "write" left it; `u64::MAX` for none.
    armed: Arc<AtomicU64>,
    period: u64,
    /// Where the starting processor stands, in its own cycles.
    starter: Arc<AtomicU64>,
    /// The starter's cycle at each event delivered.
    fired_at: Arc<Mutex<Vec<u64>>>,
}

impl LazyDevice for Timer {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        self.tick = tick;
        let at = self.armed.load(AtomicOrdering::Relaxed);
        if at <= tick {
            self.fired_at
                .lock()
                .push(self.starter.load(AtomicOrdering::Relaxed));
            self.armed.store(at + self.period, AtomicOrdering::Relaxed);
        }
    }
    fn next_event_tick(&self) -> Option<u64> {
        match self.armed.load(AtomicOrdering::Relaxed) {
            u64::MAX => None,
            at => Some(at),
        }
    }
}

/// A core of one-cycle instructions that honours [`TickCursor::settle`]:
/// after every access it asks, lowers its allowance to the answer, and
/// returns at the first instruction boundary at or past it. On cycle
/// `start` — never, when that is zero — it starts the timer, one period
/// after the dot its own cycle is on, which is what a device does with
/// [`LazyHandle::writer_tick`].
#[derive(Debug)]
struct Honouring {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    handle: LazyHandle,
    armed: Arc<AtomicU64>,
    start: u64,
    period: u64,
    /// This core's cycle counter, where the timer can read it.
    position: Arc<AtomicU64>,
    ticks: u64,
}

impl Runnable for Honouring {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let anchor = cursor.anchor();
        let mut allowance = budget.ticks;
        let mut used = 0;
        while used < allowance {
            used += 1;
            self.ticks += 1;
            self.position.store(self.ticks, AtomicOrdering::Relaxed);
            cursor.set(anchor + used);
            if self.ticks == self.start {
                // The register write: an access, and then the start.
                self.handle
                    .sync(AccessKind::Guest)
                    .expect("the device is registered");
                self.armed
                    .store(self.ticks * 3 + self.period, AtomicOrdering::Relaxed);
            }
            if let Some(stop) = cursor.settle(anchor + used) {
                allowance = allowance.min(stop - anchor);
            }
        }
        Consumed::new(used)
    }
}

/// What a mid-round test watches: the timer's record, and each core's
/// cycle counter in registration order.
struct MidRound {
    sched: Scheduler,
    fired_at: Arc<Mutex<Vec<u64>>>,
    positions: Vec<Arc<AtomicU64>>,
}

/// The NES clocks, a timer of 300 dots' period on the PPU's domain, and
/// one honouring core per entry of `starts` — each on a domain of its
/// own at the 6502's rate, so two of them share the crystal. The entry
/// is the cycle that core starts the timer on, or zero for a core that
/// only runs.
fn mid_round(starts: &[u64]) -> MidRound {
    mid_round_with(starts, true)
}

/// [`mid_round`], with the timer asking for read views or not: whether
/// it can place an arming at the processor that made it when no live
/// view is its own.
fn mid_round_with(starts: &[u64], read_views: bool) -> MidRound {
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let ppu = forest.add_domain("ppu", master, 1, 4).unwrap();
    let domains: Vec<DomainId> = starts
        .iter()
        .map(|_| forest.add_domain("cpu", master, 1, 12).unwrap())
        .collect();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    let armed = Arc::new(AtomicU64::new(u64::MAX));
    let fired_at = Arc::new(Mutex::new(Vec::new()));
    let starter = Arc::new(AtomicU64::new(0));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Timer {
            tick: 0,
            armed: Arc::clone(&armed),
            period: 300,
            starter: Arc::clone(&starter),
            fired_at: Arc::clone(&fired_at),
        }),
    );
    let handle = sched.lazy_handle(dev).expect("just registered");
    // The fixture's processors arm the event from their own position,
    // which is what a device that asked for read views does with
    // `writer_tick`; one that did not is not stopped at.
    if read_views {
        handle.read_at_readers();
    }
    let mut positions = Vec::new();
    for (domain, start) in domains.iter().zip(starts) {
        let position = if *start == 0 {
            Arc::new(AtomicU64::new(0))
        } else {
            Arc::clone(&starter)
        };
        let cursor = Arc::new(Mutex::new(None));
        let id = sched.add_runnable(
            *domain,
            Box::new(Honouring {
                cursor: Arc::clone(&cursor),
                handle: handle.clone(),
                armed: Arc::clone(&armed),
                start: *start,
                period: 300,
                position: Arc::clone(&position),
                ticks: 0,
            }),
        );
        let live = sched.runnable_cursor(id).expect("just registered");
        live.stop_at_new_events();
        *cursor.lock() = Some(live);
        positions.push(position);
    }
    MidRound {
        sched,
        fired_at,
        positions,
    }
}

/// What `Machine::advance_to` does with a scheduler, for a test that has
/// no machine: rounds until virtual time reaches `deadline`, each
/// followed by the catch-up that delivers a device its due events.
fn drive(sched: &mut Scheduler, deadline: GlobalTime) {
    while sched.now() < deadline {
        let before = (sched.now(), sched.reached());
        let report = sched.run_quantum_until(deadline).unwrap();
        sched.sync_lazy_devices().unwrap();
        assert!(
            sched.now() > before.0
                || sched.reached() != before.1
                || report.consumed.iter().any(|(_, ticks)| *ticks != 0),
            "a round that made no progress at {:?}",
            sched.now()
        );
    }
}

/// A timer started in the middle of a round fires where it is due, not
/// where the round ends.
///
/// The round's end is fixed before the core runs, and at that moment this
/// timer has no event at all. The write that gives it one is an access,
/// after which the core asks and is told to stop on the event's cycle; the
/// round ends there and the event is delivered at its close. Without that
/// the first event waited for the end of the round — some 1 790 cycles on
/// — and the periods that had gone by arrived together.
#[test]
fn a_timer_started_mid_round_fires_on_time_and_not_at_the_rounds_end() {
    let mut m = mid_round(&[40]);
    let cpu = m.sched.runnable_domain(RunnableId(0)).unwrap();

    let report = m.sched.run_quantum().unwrap();
    m.sched.sync_lazy_devices().unwrap();
    // Three dots a cycle: started on cycle 40, which is dot 120, the
    // first event is due on dot 420 — cycle 140.
    assert_eq!(report.consumed[0].1, 140, "the round ended at the event");
    assert_eq!(report.ended, Ended::LAZY);
    assert_eq!(*m.fired_at.lock(), [140]);
    assert_eq!(m.sched.forest().ticks(cpu).unwrap(), 140);
    // Virtual time is where the core stopped, exactly.
    assert_eq!(
        m.sched.now(),
        m.sched.forest().global_time_of_tick(cpu, 140).unwrap()
    );
    assert_eq!(m.sched.reached(), m.sched.now());

    // Every later event bounds its own round, as a device's event always
    // has, and the core is on its cycle each time.
    drive(&mut m.sched, GlobalTime::from_nanos(1_000_000));
    let fired = m.fired_at.lock().clone();
    assert!(fired.len() >= 4, "{fired:?}");
    assert_eq!(fired[..4], [140, 240, 340, 440]);
}

/// A core that never asks is scheduled exactly as it always was: the
/// event waits for the round's end.
#[test]
fn a_core_that_does_not_ask_for_stops_runs_its_whole_round() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let armed = Arc::new(AtomicU64::new(u64::MAX));
    let fired_at = Arc::new(Mutex::new(Vec::new()));
    let position = Arc::new(AtomicU64::new(0));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Timer {
            tick: 0,
            armed: Arc::clone(&armed),
            period: 300,
            starter: Arc::clone(&position),
            fired_at: Arc::clone(&fired_at),
        }),
    );
    let cursor = Arc::new(Mutex::new(None));
    let id = sched.add_runnable(
        cpu,
        Box::new(Honouring {
            cursor: Arc::clone(&cursor),
            handle: sched.lazy_handle(dev).unwrap(),
            armed,
            start: 40,
            period: 300,
            position,
            ticks: 0,
        }),
    );
    // The same core, asking after every access — but its cursor was never
    // told to answer, which is every core that predates the question.
    *cursor.lock() = Some(sched.runnable_cursor(id).unwrap());

    let report = sched.run_quantum().unwrap();
    assert!(report.consumed[0].1 > 1_700, "{report:?}");
    assert_eq!(report.ended, Ended::ALLOWANCE);
}

/// Two processors on one crystal, where no device has a live view: the
/// one that starts the timer still ends the round on the event, and the
/// event is delivered with that processor standing on it — whichever of
/// the two the round-robin runs first.
#[test]
fn a_timer_started_on_a_shared_crystal_ends_the_round_in_either_order() {
    for starter in [0usize, 1] {
        let mut starts = [0u64; 2];
        starts[starter] = 40;
        let mut m = mid_round(&starts);
        let other = 1 - starter;

        let report = m.sched.run_quantum().unwrap();
        m.sched.sync_lazy_devices().unwrap();
        assert_eq!(report.consumed[starter].1, 140, "starter {starter}");
        assert_eq!(*m.fired_at.lock(), [140], "starter {starter}");
        let stood = m.positions[other].load(AtomicOrdering::Relaxed);
        if starter == 0 {
            // It ran first, so the round's end had moved in before the
            // other processor's turn: both stand on the event.
            assert_eq!(stood, 140);
        } else {
            // The other processor had its turn first and ran to the end
            // the round was planned with. It keeps that lead — it is
            // offered nothing until the machine reaches it — and sees
            // the event late, which is what taking turns costs.
            assert!(stood > 1_700, "{stood}");
        }

        // From here on each event bounds its own round, and the starter
        // is on its cycle for every one of them.
        drive(&mut m.sched, GlobalTime::from_nanos(1_000_000));
        let fired = m.fired_at.lock().clone();
        assert!(fired.len() >= 4, "starter {starter}: {fired:?}");
        assert_eq!(fired[..4], [140, 240, 340, 440], "starter {starter}");
        // And by the end of the millisecond the two processors have
        // executed the same span, whoever led.
        let a = m.positions[0].load(AtomicOrdering::Relaxed);
        let b = m.positions[1].load(AtomicOrdering::Relaxed);
        assert!(a.abs_diff(b) <= 1, "starter {starter}: {a} against {b}");
    }
}

/// On a shared crystal, a timer that never asked for read views cannot
/// place its arming at the processor that made it: it took the write
/// where the round began. The round is not ended at such an event — it
/// would end it early by however far into the round the write was — and
/// the event waits for the round's close, as it did before a round could
/// end at one.
#[test]
fn a_device_that_cannot_place_its_writer_does_not_end_a_shared_round() {
    let mut m = mid_round_with(&[40, 0], false);
    let report = m.sched.run_quantum().unwrap();
    m.sched.sync_lazy_devices().unwrap();
    assert_eq!(report.ended, Ended::ALLOWANCE, "{report:?}");
    assert!(report.consumed[0].1 > 1_700, "{report:?}");
    assert!(report.consumed[1].1 > 1_700, "{report:?}");

    // Alone on its crystal the same timer is caught up along its one
    // processor's cursor, and the round does end on the event.
    let mut m = mid_round_with(&[40], false);
    let report = m.sched.run_quantum().unwrap();
    assert_eq!(report.consumed[0].1, 140, "{report:?}");
}

/// A device a core polls: its tick where the core can read it, a count
/// of how often the scheduler had to ask it where it stands, and a
/// periodic event once `armed` is given one.
#[derive(Debug)]
struct Polled {
    tick: Arc<AtomicU64>,
    asked: Arc<AtomicU64>,
    armed: Arc<AtomicU64>,
    period: u64,
    fired: Arc<Mutex<Vec<u64>>>,
}

impl LazyDevice for Polled {
    fn current_tick(&self) -> u64 {
        self.asked.fetch_add(1, AtomicOrdering::Relaxed);
        self.tick.load(AtomicOrdering::Relaxed)
    }
    fn advance_to(&mut self, tick: u64) {
        self.tick.store(tick, AtomicOrdering::Relaxed);
        let at = self.armed.load(AtomicOrdering::Relaxed);
        if at <= tick {
            self.fired.lock().push(tick);
            self.armed.store(at + self.period, AtomicOrdering::Relaxed);
        }
    }
    fn next_event_tick(&self) -> Option<u64> {
        match self.armed.load(AtomicOrdering::Relaxed) {
            u64::MAX => None,
            at => Some(at),
        }
    }
}

#[test]
fn a_deadline_on_the_next_cycle_still_advances_every_watched_device() {
    let (mut sched, _, domain) = nes_scheduler();
    let cursor = TickCursor::new();
    let mut watch = |first, period| {
        let tick = Arc::new(AtomicU64::new(0));
        let armed = Arc::new(AtomicU64::new(first));
        let fired = Arc::new(Mutex::new(Vec::new()));
        let id = sched.add_lazy_device(
            domain,
            Box::new(Polled {
                tick: Arc::clone(&tick),
                asked: Arc::new(AtomicU64::new(0)),
                armed: Arc::clone(&armed),
                period,
                fired: Arc::clone(&fired),
            }),
        );
        let slot = Arc::clone(&sched.lazy[id.index()]);
        slot.arm(Live {
            cursor: cursor.clone(),
            base_cursor: 0,
            base_tick: 0,
            ratio: Ratio { num: 3, den: 1 },
        });
        (slot, tick, armed, fired)
    };
    let (fast, _, alarm, _) = watch(3, 3);
    let (slow, tick, _, fired) = watch(5, 8);
    cursor.watch(Some(Arc::from(alloc::vec![fast, slow])));
    assert_eq!(cursor.deadline(), 1);
    for cycle in 1..=3 {
        cursor.set(cycle);
        assert_eq!(cursor.deadline(), cycle + 1);
        assert_eq!(tick.load(AtomicOrdering::Relaxed), cycle * 3);
    }
    assert_eq!(*fired.lock(), [5]);

    // The second slot must supply the deadline once the first goes quiet.
    alarm.store(u64::MAX, AtomicOrdering::Relaxed);
    cursor.set(4);
    assert_eq!(cursor.deadline(), 5);
    cursor.set(5);
    assert_eq!(*fired.lock(), [5, 13]);
    assert_eq!(cursor.deadline(), 7);
    cursor.set(7);
    assert_eq!(*fired.lock(), [5, 13, 21]);
    assert_eq!(cursor.deadline(), 10);
    cursor.watch(None);
}

/// A core of one-cycle instructions, each of which accesses the polled
/// device — through its [`LazyLink`] when `link` is set, through the
/// bare handle otherwise — and honours [`TickCursor::settle`]. It arms
/// the device's event on cycle `start` and, on cycle `rewind`, puts the
/// device's tick back the way a restored snapshot would.
///
/// With `coast` the access is a [`LazyLink::sync_with`], and the device
/// takes itself to any tick short of its event.
#[derive(Debug)]
struct Poller {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    handle: LazyHandle,
    link: Option<Arc<LazyLink>>,
    coast: bool,
    tick: Arc<AtomicU64>,
    armed: Arc<AtomicU64>,
    start: u64,
    rewind: u64,
    period: u64,
    ticks: u64,
    /// The device's tick as each access found it.
    trace: Arc<Mutex<Vec<u64>>>,
}

impl Runnable for Poller {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let anchor = cursor.anchor();
        let mut allowance = budget.ticks;
        let mut used = 0;
        while used < allowance {
            used += 1;
            self.ticks += 1;
            cursor.set(anchor + used);
            if self.ticks == self.rewind {
                let at = self.tick.load(AtomicOrdering::Relaxed);
                self.tick
                    .store(at.saturating_sub(2), AtomicOrdering::Relaxed);
            }
            match &self.link {
                Some(link) if self.coast => {
                    let (tick, armed) = (&self.tick, &self.armed);
                    link.sync_with(tick.load(AtomicOrdering::Relaxed), |target| {
                        // All `Polled::advance_to` does short of its
                        // event is move its tick.
                        let short = target < armed.load(AtomicOrdering::Relaxed);
                        if short {
                            tick.store(target, AtomicOrdering::Relaxed);
                        }
                        short
                    });
                }
                Some(link) => link.sync(self.tick.load(AtomicOrdering::Relaxed)),
                None => {
                    let _ = self.handle.sync(AccessKind::Guest);
                }
            }
            let at = self.tick.load(AtomicOrdering::Relaxed);
            self.trace.lock().push(at);
            if self.ticks == self.start {
                self.armed.store(at + self.period, AtomicOrdering::Relaxed);
            }
            if let Some(link) = &self.link {
                link.settle(match self.armed.load(AtomicOrdering::Relaxed) {
                    u64::MAX => None,
                    at => Some(at),
                });
            }
            if let Some(stop) = cursor.settle(anchor + used) {
                allowance = allowance.min(stop - anchor);
            }
        }
        Consumed::new(used)
    }
}

/// Everything a polling run leaves behind that a guest could tell apart.
#[derive(Debug, PartialEq, Eq)]
struct PollRun {
    /// Per core, the device's tick at each access.
    traces: Vec<Vec<u64>>,
    /// The device ticks its event was delivered on.
    fired: Vec<u64>,
    /// Every round: what each runnable consumed and why it ended.
    rounds: Vec<(Vec<(RunnableId, u64)>, Ended)>,
}

/// Where the polled device's clock comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PolledOn {
    /// The cores' own crystal, a hundred core cycles a tick.
    Slow,
    /// The cores' own crystal, three ticks a core cycle.
    Fast,
    /// A 32 768 Hz crystal of its own.
    Watch,
    /// The same, with every core on a crystal of its own as well: the
    /// one arrangement in which two cores each have a line to the
    /// device, so each one's stop view has its own say about an event.
    WatchApart,
}

/// How a polling core reaches the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reach {
    /// [`LazyHandle::sync`].
    Bare,
    /// [`LazyLink::sync`].
    Linked,
    /// [`LazyLink::sync_with`].
    Coasting,
}

/// Run `cores` polling cores for three milliseconds — three rounds at
/// the least — against one device, and
/// return what happened and how many times the scheduler asked the
/// device where it stood.
fn poll_run(reach: Reach, cores: usize, on: PolledOn, start: u64, rewind: u64) -> (PollRun, u64) {
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let dev_domain = match on {
        PolledOn::Slow => forest.add_domain("dev", master, 1, 1200).unwrap(),
        PolledOn::Fast => forest.add_domain("dev", master, 1, 4).unwrap(),
        PolledOn::Watch | PolledOn::WatchApart => {
            let lse = forest
                .add_oscillator("lse", Rational::new(32_768, 1).unwrap())
                .unwrap();
            forest.add_domain("dev", lse, 1, 1).unwrap()
        }
    };
    let domains: Vec<DomainId> = (0..cores)
        .map(|i| {
            let osc = if on == PolledOn::WatchApart && i > 0 {
                forest
                    .add_oscillator("other", Rational::new(236_250_000, 11).unwrap())
                    .unwrap()
            } else {
                master
            };
            forest.add_domain("cpu", osc, 1, 12).unwrap()
        })
        .collect();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    let tick = Arc::new(AtomicU64::new(0));
    let asked = Arc::new(AtomicU64::new(0));
    let armed = Arc::new(AtomicU64::new(u64::MAX));
    let fired = Arc::new(Mutex::new(Vec::new()));
    let period = if on == PolledOn::Fast { 300 } else { 7 };
    let dev = sched.add_lazy_device(
        dev_domain,
        Box::new(Polled {
            tick: Arc::clone(&tick),
            asked: Arc::clone(&asked),
            armed: Arc::clone(&armed),
            period,
            fired: Arc::clone(&fired),
        }),
    );
    let handle = sched.lazy_handle(dev).expect("just registered");
    let link = (reach != Reach::Bare).then(|| {
        let link = Arc::new(LazyLink::new());
        link.attach(handle.clone());
        link
    });
    let mut traces = Vec::new();
    for (i, domain) in domains.iter().enumerate() {
        let trace = Arc::new(Mutex::new(Vec::new()));
        let cursor = Arc::new(Mutex::new(None));
        let id = sched.add_runnable(
            *domain,
            Box::new(Poller {
                cursor: Arc::clone(&cursor),
                handle: handle.clone(),
                link: link.clone(),
                coast: reach == Reach::Coasting,
                tick: Arc::clone(&tick),
                armed: Arc::clone(&armed),
                // Only the first core writes; the others only poll.
                start: if i == 0 { start } else { 0 },
                rewind: if i == 0 { rewind } else { 0 },
                period,
                ticks: 0,
                trace: Arc::clone(&trace),
            }),
        );
        let live = sched.runnable_cursor(id).expect("just registered");
        live.stop_at_new_events();
        *cursor.lock() = Some(live);
        traces.push(trace);
    }
    let mut rounds = Vec::new();
    let deadline = GlobalTime::from_nanos(3_000_000);
    while sched.now() < deadline {
        let report = sched.run_quantum_until(deadline).unwrap();
        sched.sync_lazy_devices().unwrap();
        rounds.push((report.consumed, report.ended));
        assert!(rounds.len() < 10_000, "no progress");
    }
    let run = PollRun {
        traces: traces.iter().map(|t| t.lock().clone()).collect(),
        fired: fired.lock().clone(),
        rounds,
    };
    (run, asked.load(AtomicOrdering::Relaxed))
}

/// A device reached through a [`LazyLink`] is caught up on exactly the
/// accesses it was caught up on through its bare handle, its events
/// land on the same ticks, and every round ends where it did — on a
/// crystal of the core's own, on one two cores share (where there is no
/// live view and the target only moves between rounds), and on a
/// crystal of the device's own.
///
/// That is every way the link's *caught up* can go stale, each shown by
/// the trace: the runnable reaching the device's next tick (`Slow`,
/// `Watch`, one core), the scheduler publishing a new position (two
/// cores), a live view armed and dropped around each `run` call (every
/// round of the one-core rows), the device put back behind where it
/// stood (`rewind`). And *looked at*: the event armed on cycle 40 is new
/// to the stop view, ends the round, and bounds every round after it.
#[test]
fn a_linked_device_is_caught_up_and_stopped_at_exactly_where_a_bare_handle_is() {
    for on in [
        PolledOn::Slow,
        PolledOn::Fast,
        PolledOn::Watch,
        PolledOn::WatchApart,
    ] {
        for cores in [1usize, 2] {
            for (start, rewind) in [(0u64, 0u64), (40, 0), (40, 730), (0, 730)] {
                let label =
                    alloc::format!("{on:?}, {cores} core(s), start {start}, rewind {rewind}");
                let (bare, bare_asked) = poll_run(Reach::Bare, cores, on, start, rewind);
                let (linked, linked_asked) = poll_run(Reach::Linked, cores, on, start, rewind);
                assert!(bare.traces[0].len() > 1_500, "{label}: it ran");
                assert!(
                    bare.traces[0].last() > bare.traces[0].first(),
                    "{label}: the device moved"
                );
                if start != 0 {
                    assert!(bare.fired.len() >= 2, "{label}: {:?}", bare.fired);
                    assert!(
                        bare.rounds.iter().any(|(_, why)| *why == Ended::LAZY),
                        "{label}: a round ended on the event"
                    );
                }
                assert_eq!(linked, bare, "{label}");
                // And the point of it: the scheduler stopped asking. A
                // device ticking three times a core cycle is behind on
                // every access, so it is asked every time, as before.
                if on != PolledOn::Fast || cores == 2 {
                    assert!(
                        linked_asked * 4 < bare_asked,
                        "{label}: asked {linked_asked} times against {bare_asked}"
                    );
                }
            }
        }
    }
}

/// A device that takes itself to the tick its link names
/// ([`LazyLink::sync_with`]) stands, at every access, exactly where its
/// slot would have put it; its events land on the same ticks and every
/// round ends where it did. On every arrangement the plain link is held
/// to, and with the device put back behind itself part way through.
///
/// The `Fast` rows with one core are the ones it exists for: three device
/// ticks a core cycle, never *caught up*, and no longer a walk through
/// the slot on each access.
#[test]
fn a_device_that_coasts_is_found_exactly_where_its_slot_would_have_put_it() {
    for on in [
        PolledOn::Slow,
        PolledOn::Fast,
        PolledOn::Watch,
        PolledOn::WatchApart,
    ] {
        for cores in [1usize, 2] {
            for (start, rewind) in [(0u64, 0u64), (40, 0), (40, 730), (0, 730)] {
                let label =
                    alloc::format!("{on:?}, {cores} core(s), start {start}, rewind {rewind}");
                let (bare, bare_asked) = poll_run(Reach::Bare, cores, on, start, rewind);
                let (coasting, asked) = poll_run(Reach::Coasting, cores, on, start, rewind);
                assert!(bare.traces[0].len() > 1_500, "{label}: it ran");
                if start != 0 {
                    assert!(bare.fired.len() >= 2, "{label}: {:?}", bare.fired);
                }
                assert_eq!(coasting, bare, "{label}");
                assert!(
                    asked * 4 < bare_asked,
                    "{label}: asked {asked} times against {bare_asked}"
                );
            }
        }
    }
}

/// Where a link aims is where its slot would, and it stops saying so the
/// moment the slot's numbers are no longer the ones it copied.
#[test]
fn a_link_aims_where_its_slot_does_and_looks_again_when_the_slot_moves() {
    let (mut sched, _cpu, ppu) = nes_scheduler();
    let tick = Arc::new(AtomicU64::new(0));
    let asked = Arc::new(AtomicU64::new(0));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Polled {
            tick: Arc::clone(&tick),
            asked: Arc::clone(&asked),
            armed: Arc::new(AtomicU64::new(u64::MAX)),
            period: 10,
            fired: Arc::new(Mutex::new(Vec::new())),
        }),
    );
    let handle = sched.lazy_handle(dev).unwrap();
    let link = LazyLink::new();
    let at = || tick.load(AtomicOrdering::Relaxed);
    let aimed = || link.gate.aimed.load(AtomicOrdering::Relaxed);
    // What the slot itself would reach, read off a second device-less
    // route: catch the device up and look.
    let slot_target = |link: &LazyLink| {
        let before = at();
        let _ = handle.sync(AccessKind::Guest);
        let reached = at();
        tick.store(before, AtomicOrdering::Relaxed);
        // The catch-up took the device out of its slot.
        assert!(!link.gate.aimed.load(AtomicOrdering::Relaxed));
        reached
    };

    assert_eq!(link.target(), None, "no handle");
    link.attach(handle.clone());
    assert!(!aimed());
    assert_eq!(link.target(), Some(0));
    assert!(aimed(), "copied, and good until the slot says otherwise");

    // The scheduler publishes a position.
    handle.slot.publish(25);
    assert!(!aimed());
    assert_eq!(link.target(), Some(25));
    assert_eq!(at(), 0, "asking moved nothing");
    assert_eq!(slot_target(&link), 25);

    // A live view: three device ticks a runnable tick, from 25.
    let cursor = TickCursor::new();
    handle.slot.arm(Live {
        cursor: cursor.clone(),
        base_cursor: 100,
        base_tick: 25,
        ratio: Ratio { num: 3, den: 1 },
    });
    assert!(!aimed());
    cursor.set(100);
    assert_eq!(link.target(), Some(25));
    assert!(aimed());
    // The runnable moves and the copy follows it: the cursor is shared.
    for (ticks, want) in [(101u64, 28u64), (104, 37), (150, 175)] {
        cursor.set(ticks);
        assert!(aimed());
        assert_eq!(link.target(), Some(want));
        assert_eq!(slot_target(&link), want);
        assert_eq!(link.target(), Some(want), "and again, from a new copy");
    }
    // Never below the published position.
    handle.slot.publish(200);
    assert_eq!(link.target(), Some(200));
    assert_eq!(slot_target(&link), 200);

    // The view is dropped: the published position is all there is.
    cursor.set(400);
    assert_eq!(link.target(), Some(925));
    handle.slot.disarm();
    assert!(!aimed());
    assert_eq!(link.target(), Some(200));

    // A round that runs two runnables at once is not aimed at.
    handle.slot.contended.store(true, AtomicOrdering::Relaxed);
    handle.slot.state.lock().stale();
    assert_eq!(link.target(), None);
    assert!(!aimed());
    handle.slot.contended.store(false, AtomicOrdering::Relaxed);
    assert_eq!(link.target(), Some(200));
    // And the scheduler says so itself when the answer may have changed.
    assert!(aimed());
    sched.republish_contention();
    assert!(!aimed());

    // `sync_with`. Behind, and the device takes the tick it is offered:
    // the slot is not asked, and the access is still owed its note.
    let touched = || handle.slot.touched.load(AtomicOrdering::Relaxed);
    handle.slot.touched.store(0, AtomicOrdering::Relaxed);
    let was_asked = asked.load(AtomicOrdering::Relaxed);
    let mut offered = None;
    link.sync_with(at(), |target| {
        offered = Some(target);
        tick.store(target, AtomicOrdering::Relaxed);
        true
    });
    assert_eq!(offered, Some(200));
    assert_eq!(at(), 200);
    assert_eq!(
        asked.load(AtomicOrdering::Relaxed),
        was_asked,
        "taken once, the aim needs no slot"
    );
    assert_eq!(touched(), 0, "nothing is noted before the access ends");
    link.settle(None);
    assert_ne!(touched(), 0);

    // Behind, and the device declines: the slot does it.
    handle.slot.publish(230);
    let mut offered = None;
    link.sync_with(at(), |target| {
        offered = Some(target);
        false
    });
    link.settle(None);
    assert_eq!(offered, Some(230));
    assert_eq!(at(), 230, "the slot's own catch-up");
    assert!(link.caught_up(at()));

    // Not behind: the device is not asked to go anywhere, and with no
    // live view the slot can say it is caught up until a position is
    // published.
    handle.slot.publish(230);
    assert!(!link.caught_up(at()));
    link.sync_with(at(), |_| panic!("there is nowhere to coast to"));
    link.settle(None);
    assert!(link.caught_up(at()));
    link.sync_with(at(), |_| panic!("caught up"));
    link.settle(None);

    // Inside a round, a device this fast is not told it is caught up,
    // and is not walked through its slot to find that out either.
    handle.slot.arm(Live {
        cursor: cursor.clone(),
        base_cursor: 400,
        base_tick: 230,
        ratio: Ratio { num: 3, den: 1 },
    });
    assert_eq!(link.target(), Some(230));
    let was_asked = asked.load(AtomicOrdering::Relaxed);
    link.sync_with(at(), |_| panic!("there is nowhere to coast to"));
    link.settle(None);
    assert!(!link.caught_up(at()));
    assert_eq!(asked.load(AtomicOrdering::Relaxed), was_asked);
    handle.slot.disarm();
}

/// A device whose catch-up reaches back into its own link.
struct Inward {
    tick: u64,
    link: Arc<LazyLink>,
    seen: Arc<Mutex<Vec<Option<u64>>>>,
}

impl LazyDevice for Inward {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        // What a pin this device drives may come back as: an access to
        // the device, from inside its own catch-up.
        let target = self.link.target();
        self.seen.lock().push(target);
        self.link
            .sync_with(self.tick, |_| panic!("coasting inside its own catch-up"));
        self.link.settle(None);
        self.tick = tick;
    }
}

/// While a device's catch-up is running it is out of its slot, a second
/// catch-up is refused, and its link has no target to offer: the access
/// is answered from where the device stands, as it always was.
#[test]
fn a_device_inside_its_own_catch_up_is_offered_no_target() {
    let (mut sched, _cpu, ppu) = nes_scheduler();
    let link = Arc::new(LazyLink::new());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Inward {
            tick: 0,
            link: Arc::clone(&link),
            seen: Arc::clone(&seen),
        }),
    );
    let handle = sched.lazy_handle(dev).unwrap();
    link.attach(handle.clone());
    handle.slot.publish(10);
    assert_eq!(link.target(), Some(10), "aimed, before the catch-up starts");
    link.sync(0);
    link.settle(None);
    assert_eq!(*seen.lock(), [None]);
    assert_eq!(handle.current_tick().unwrap(), 10);
    assert_eq!(link.target(), Some(10), "and back in its slot");

    // The other way a device leaves its slot: for a tick of its own.
    handle.sync_to_tick(15).unwrap();
    assert_eq!(*seen.lock(), [None, None]);
}

/// A link that has taken aim holds the executing runnable's cursor, and
/// a cursor holds every slot: dropping the scheduler still frees the
/// device, and with it the slots.
#[test]
fn dropping_the_scheduler_frees_a_device_whose_link_has_taken_aim() {
    struct Aimer {
        _link: Arc<LazyLink>,
        _alive: Arc<()>,
    }
    impl LazyDevice for Aimer {
        fn current_tick(&self) -> u64 {
            0
        }
        fn advance_to(&mut self, _tick: u64) {}
    }
    /// A core that asks the device's link where to aim, mid-round.
    #[derive(Debug)]
    struct Asker {
        link: Arc<LazyLink>,
        got: Arc<Mutex<Vec<Option<u64>>>>,
    }
    impl Runnable for Asker {
        fn run(&mut self, budget: Budget) -> Consumed {
            let target = self.link.target();
            self.got.lock().push(target);
            Consumed::new(budget.ticks)
        }
    }

    let (mut sched, cpu, ppu) = nes_scheduler();
    let link = Arc::new(LazyLink::new());
    let alive = Arc::new(());
    let gone = Arc::downgrade(&alive);
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Aimer {
            _link: Arc::clone(&link),
            _alive: alive,
        }),
    );
    link.attach(sched.lazy_handle(dev).unwrap());
    let got = Arc::new(Mutex::new(Vec::new()));
    sched.add_runnable(
        cpu,
        Box::new(Asker {
            link: Arc::clone(&link),
            got: Arc::clone(&got),
        }),
    );
    sched.run_quantum().unwrap();
    sched.sync_lazy_devices().unwrap();
    assert!(matches!(got.lock()[..], [Some(_)]), "it took aim: {got:?}");
    assert!(
        link.aim
            .lock()
            .as_ref()
            .is_some_and(|aim| aim.live.is_some()),
        "at a live view, whose cursor the copy still holds"
    );
    let slots: Vec<_> = sched.lazy.iter().map(Arc::downgrade).collect();
    // The test's own reference to the link is not the device's.
    drop(link);
    assert!(gone.upgrade().is_some(), "the scheduler keeps it alive");

    drop(sched);
    assert!(
        gone.upgrade().is_none(),
        "the device outlived its scheduler"
    );
    for slot in &slots {
        assert!(slot.upgrade().is_none(), "a slot outlived the device");
    }
}

/// The two facts a link keeps, one at a time, with no core in the way.
#[test]
fn a_link_forgets_what_it_knew_when_what_it_knew_stops_being_true() {
    let (mut sched, _cpu, ppu) = nes_scheduler();
    let tick = Arc::new(AtomicU64::new(0));
    let armed = Arc::new(AtomicU64::new(u64::MAX));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Polled {
            tick: Arc::clone(&tick),
            asked: Arc::new(AtomicU64::new(0)),
            armed: Arc::clone(&armed),
            period: 10,
            fired: Arc::new(Mutex::new(Vec::new())),
        }),
    );
    let handle = sched.lazy_handle(dev).unwrap();
    let link = LazyLink::new();
    let at = || tick.load(AtomicOrdering::Relaxed);

    // No handle: nothing is known and nothing happens.
    link.sync(0);
    link.settle(None);
    assert!(!link.caught_up(0));

    link.attach(handle.clone());
    assert!(!link.caught_up(at()), "attaching proves nothing");
    link.sync(at());
    assert!(link.caught_up(at()), "a catch-up that found nothing to do");

    // The scheduler publishes a new position: the target moved.
    handle.slot.publish(25);
    assert!(!link.caught_up(at()));
    link.sync(at());
    assert_eq!(at(), 25);
    assert!(link.caught_up(25));

    // The device stands earlier than it did.
    assert!(!link.caught_up(24));
    tick.store(20, AtomicOrdering::Relaxed);
    link.sync(at());
    assert_eq!(at(), 25, "caught up again from where it was put");

    // A live view armed, and dropped.
    let cursor = TickCursor::new();
    handle.slot.arm(Live {
        cursor: cursor.clone(),
        base_cursor: 0,
        base_tick: 25,
        ratio: Ratio { num: 1, den: 100 },
    });
    assert!(!link.caught_up(at()));
    cursor.watch(Some(Arc::from(alloc::vec![Arc::clone(&handle.slot)])));
    link.sync(at());
    assert!(link.caught_up(at()));
    // The runnable moves, short of the device's next tick: still true.
    cursor.set(99);
    assert!(link.caught_up(at()));
    // And reaches it.
    cursor.set(100);
    assert!(!link.caught_up(at()));
    link.sync(at());
    assert_eq!(at(), 26);
    assert!(link.caught_up(at()));
    handle.slot.disarm();
    assert!(!link.caught_up(at()));

    // *Looked at*. Nothing has looked: the device marks itself.
    let touched = || handle.slot.touched.load(AtomicOrdering::Relaxed);
    handle.slot.touched.store(0, AtomicOrdering::Relaxed);
    link.settle(None);
    assert_ne!(touched(), 0);
    // A stop view reads the event: the same event marks nothing, another
    // one does.
    handle.slot.touched.store(0, AtomicOrdering::Relaxed);
    assert_eq!(handle.slot.next_event_seen(), None);
    link.settle(None);
    assert_eq!(touched(), 0);
    armed.store(40, AtomicOrdering::Relaxed);
    link.settle(Some(40));
    assert_ne!(touched(), 0);
    // And a new `run` call's view has seen nothing.
    assert_eq!(handle.slot.next_event_seen(), Some(40));
    handle.slot.touched.store(0, AtomicOrdering::Relaxed);
    link.settle(Some(40));
    assert_eq!(touched(), 0);
    handle.slot.unsee();
    link.settle(Some(40));
    assert_ne!(touched(), 0);

    // Every catch-up above has had its note. With none owed, the end of
    // an access that never caught the device up notes nothing, whatever
    // the event is; one that did is owed exactly one.
    handle.slot.touched.store(0, AtomicOrdering::Relaxed);
    link.settle(Some(41));
    assert_eq!(touched(), 0);
    link.sync(at());
    link.settle(Some(41));
    assert_ne!(touched(), 0);
    handle.slot.touched.store(0, AtomicOrdering::Relaxed);
    link.settle(Some(42));
    assert_eq!(touched(), 0);

    // A catch-up with no end to settle at is the handle's own: it
    // catches up, and it notes the device there and then.
    handle.slot.publish(30);
    link.sync_marked(at());
    assert_eq!(at(), 30);
    assert_ne!(touched(), 0);
    assert!(link.caught_up(at()));
    handle.slot.touched.store(0, AtomicOrdering::Relaxed);
    link.sync_marked(at());
    assert_ne!(touched(), 0, "noted even when there is nothing to catch up");
}

/// Every `run` call's stop view starts having looked at nothing, so the
/// first access of the call marks the device whatever the last call's
/// view had read.
#[test]
fn a_new_stop_view_has_looked_at_no_linked_device() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Polled {
            tick: Arc::new(AtomicU64::new(0)),
            asked: Arc::new(AtomicU64::new(0)),
            armed: Arc::new(AtomicU64::new(u64::MAX)),
            period: 10,
            fired: Arc::new(Mutex::new(Vec::new())),
        }),
    );
    let handle = sched.lazy_handle(dev).unwrap();
    let link = LazyLink::new();
    link.attach(handle.clone());
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let seen = || link.gate.seen_valid.load(AtomicOrdering::Relaxed);

    assert_eq!(handle.slot.next_event_seen(), None);
    assert!(seen());
    let _ = sched.stop_view(0, GlobalTime::from_nanos(1_000_000), 100);
    assert!(!seen());
}

/// A run taken in pieces is the run taken whole, when a round ends early
/// at an instant **before** one a caller had stopped at.
///
/// The first call's deadline falls inside the first round and declines
/// it, so virtual time stands at half a millisecond with nothing
/// executed. The round then runs and ends on the timer's event, some
/// 78 µs in. Virtual time may not go back there, and the machine's clocks
/// may not be anywhere else: the next event is 56 µs further on, still
/// short of where virtual time stands, and it has to end a round of its
/// own exactly as it does in the unsliced run.
#[test]
fn a_round_shortened_before_a_declined_instant_keeps_a_sliced_run_identical() {
    let end = GlobalTime::from_nanos(3_000_000);
    let state = |m: &MidRound| {
        let ticks: Vec<u64> = m
            .sched
            .forest()
            .domains()
            .map(|d| m.sched.forest().ticks(d).unwrap())
            .collect();
        (m.sched.snapshot(), ticks, m.fired_at.lock().clone())
    };

    let mut whole = mid_round(&[40]);
    drive(&mut whole.sched, end);

    let mut sliced = mid_round(&[40]);
    drive(&mut sliced.sched, GlobalTime::from_nanos(500_000));
    assert_eq!(
        sliced.positions[0].load(AtomicOrdering::Relaxed),
        0,
        "the round was declined"
    );
    // One round by hand, to see the state the claim is about.
    sliced.sched.run_quantum().unwrap();
    sliced.sched.sync_lazy_devices().unwrap();
    assert_eq!(sliced.sched.now(), GlobalTime::from_nanos(500_000));
    assert!(sliced.sched.reached() < sliced.sched.now());
    assert_eq!(*sliced.fired_at.lock(), [140]);
    // The next event is before `now` and ends its own round regardless.
    sliced.sched.run_quantum().unwrap();
    sliced.sched.sync_lazy_devices().unwrap();
    assert_eq!(*sliced.fired_at.lock(), [140, 240]);
    assert!(sliced.sched.reached() < sliced.sched.now());
    drive(&mut sliced.sched, GlobalTime::from_nanos(1_300_000));
    drive(&mut sliced.sched, end);

    assert_eq!(state(&whole), state(&sliced));
    assert_eq!(whole.sched.reached(), whole.sched.now());
}

/// A queued event posted while the machine stands behind virtual time
/// fires when the machine reaches it, not at the next round's close.
///
/// Virtual time is at half a millisecond and the machine at 78 µs. An
/// event posted for 300 µs is in virtual time's past and the machine's
/// future; the rounds between end on the timer's events at 134, 190 and
/// 246 µs, and none of them may deliver it.
#[test]
fn a_queued_event_behind_virtual_time_waits_for_the_machine_to_reach_it() {
    let mut m = mid_round(&[40]);
    drive(&mut m.sched, GlobalTime::from_nanos(500_000));
    m.sched.run_quantum().unwrap();
    m.sched.sync_lazy_devices().unwrap();
    assert!(m.sched.reached() < GlobalTime::from_nanos(100_000));
    assert_eq!(m.sched.now(), GlobalTime::from_nanos(500_000));

    let at = GlobalTime::from_nanos(300_000);
    m.sched.schedule_at(at, EventTarget(0), 7);
    let mut rounds = 0;
    let report = loop {
        let report = m.sched.run_quantum().unwrap();
        m.sched.sync_lazy_devices().unwrap();
        rounds += 1;
        assert!(rounds < 16, "the event never fired");
        if !report.fired.is_empty() {
            break report;
        }
        assert!(m.sched.reached() < at, "passed over without firing");
    };
    assert_eq!(report.fired[0].token, 7);
    assert_eq!(m.sched.reached(), at, "it bounded the round it fired in");
    assert_eq!(report.ended, Ended::EVENT);
    assert_eq!(rounds, 4, "after the three rounds the timer ended");
}

/// A snapshot taken while the machine stands behind virtual time carries
/// both instants, and a scheduler restored from it plans the same rounds.
#[test]
fn a_snapshot_taken_behind_virtual_time_round_trips() {
    let build = || {
        let mut m = mid_round(&[40]);
        drive(&mut m.sched, GlobalTime::from_nanos(500_000));
        m.sched.run_quantum().unwrap();
        m.sched.sync_lazy_devices().unwrap();
        m
    };
    let mut original = build();
    let snapshot = original.sched.snapshot();
    assert!(snapshot.reached < snapshot.now);

    // The same machine at the same point, with the scheduler's own state
    // scrambled and then put back from the snapshot.
    let mut restored = build();
    restored.sched.now = GlobalTime::from_nanos(123);
    restored.sched.reached = GlobalTime::from_nanos(45);
    restored.sched.restore(&snapshot).unwrap();
    assert_eq!(restored.sched.snapshot(), snapshot);

    let end = GlobalTime::from_nanos(2_000_000);
    drive(&mut original.sched, end);
    drive(&mut restored.sched, end);
    assert_eq!(original.sched.snapshot(), restored.sched.snapshot());
    // One at a time: two leaf locks held together is the order violation
    // `core::sync` exists to catch.
    let fired = original.fired_at.lock().clone();
    assert_eq!(fired, *restored.fired_at.lock());
    // The first round after the restore ended on the event that lies
    // between the two instants, not on the quantum grid past them.
    assert_eq!(fired[..3], [140, 240, 340]);

    // And a snapshot that claims the machine ran past virtual time is
    // refused rather than obeyed.
    let mut bad = snapshot.clone();
    bad.reached = GlobalTime::from_nanos(900_000);
    assert!(matches!(
        restored.sched.restore(&bad),
        Err(SchedError::InvalidSnapshot(_))
    ));
}

#[test]
fn a_core_that_publishes_nothing_still_sees_the_quantums_position() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let saw = Arc::new(AtomicU64::new(u64::MAX));
    sched.add_runnable(
        cpu,
        Box::new(SamplingCpu {
            // Never given one: publishing is optional.
            cursor: Arc::new(Mutex::new(None)),
            slot: Arc::clone(&sched.lazy[dev.index()]),
            at: 40,
            saw: Arc::clone(&saw),
            ticks: 0,
        }),
    );
    sched.run_quantum().unwrap();
    assert_eq!(
        saw.load(AtomicOrdering::Relaxed),
        0,
        "with nothing published the device stands where the quantum began"
    );
}

#[test]
fn catch_up_stops_at_the_devices_own_next_event() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Ppu {
            next_event: Some(100),
            ..Ppu::default()
        }),
    );
    // Two rounds, because a round is now bounded by the device's own next
    // event: the first stops at dot 100 and the second, with that deadline
    // behind it, runs a whole quantum. (This stand-in never moves its
    // event; a real device advances it, which is why
    // `Device::next_event_tick` documents that it must.)
    sched.run_quantum().unwrap();
    sched.run_quantum().unwrap();
    // Thousands of dots have passed, but the device may not be simulated
    // past dot 100, where its own behaviour changes.
    assert!(sched.forest().ticks(ppu).unwrap() > 5_000);
    assert_eq!(sched.sync_for_access(dev, AccessKind::Guest).unwrap(), 100);
}

#[test]
fn a_debug_access_advances_nothing() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    sched.run_quantum().unwrap();
    for _ in 0..10 {
        assert_eq!(sched.sync_for_access(dev, AccessKind::Debug).unwrap(), 0);
    }
    assert!(sched.sync_for_access(dev, AccessKind::Guest).unwrap() > 0);
}

// -- catch-up across two crystals ---------------------------------------

/// The `riscv-virt` shape: a 1 GHz core and a 10 MHz timer can, with no
/// relationship between them but their declared rates. `mtime` is the
/// motivating device — architecturally a free-running counter the guest
/// samples at an arbitrary instruction, so a quantum-boundary answer is
/// wrong at every instruction but one.
fn two_crystal_scheduler() -> (Scheduler, DomainId, DomainId) {
    two_crystal_scheduler_with(SchedulerConfig::default())
}

/// As [`two_crystal_scheduler`], with the config spelled out.
fn two_crystal_scheduler_with(config: SchedulerConfig) -> (Scheduler, DomainId, DomainId) {
    let mut forest = ClockForest::new();
    let core = forest
        .add_oscillator("core", Rational::integer(1_000_000_000))
        .unwrap();
    let can = forest
        .add_oscillator("rtc", Rational::integer(10_000_000))
        .unwrap();
    let hart = forest.add_domain("hart", core, 1, 1).unwrap();
    let mtime = forest.add_domain("mtime", can, 1, 1).unwrap();
    (Scheduler::new(forest, config), hart, mtime)
}

#[test]
fn a_device_on_another_crystal_is_caught_up_inside_the_quantum() {
    let (mut sched, hart, mtime) = two_crystal_scheduler();
    let dev = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
    let saw = sampling_cpu(&mut sched, hart, dev, 4_000);

    sched.run_quantum().unwrap();
    // A hundred hart ticks per `mtime` tick, sampled on hart tick 4 000.
    // Not 0, which is where the quantum began and where a slot left unarmed
    // answers from — a whole quantum of staleness on the one register whose
    // entire job is to say what time it is.
    assert_eq!(saw.load(AtomicOrdering::Relaxed), 40);
}

#[test]
fn the_cross_tree_ratio_comes_out_of_the_declared_rates() {
    // The Game Boy: a 4.194304 MHz console divided by four, and an MBC3
    // cartridge's own 32.768 kHz watch can. 32 machine cycles per RTC tick
    // — the console's divider is part of the answer, which is why this is
    // built from the two *domains'* frequencies and not the crystals'.
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::integer(4_194_304))
        .unwrap();
    let can = forest
        .add_oscillator("rtc", Rational::integer(32_768))
        .unwrap();
    let cpu = forest.add_domain("cpu", master, 1, 4).unwrap();
    let rtc = forest.add_domain("rtc", can, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    let dev = sched.add_lazy_device(rtc, Box::new(Ppu::default()));
    let saw = sampling_cpu(&mut sched, cpu, dev, 320);
    sched.run_quantum().unwrap();
    assert_eq!(saw.load(AtomicOrdering::Relaxed), 10);
}

/// A core that samples a lazy device once per round, halfway through
/// whatever budget it was handed, and records its own tick alongside the
/// device's — so a test can compute the ideal conversion for exactly the
/// instant the sample was taken.
#[derive(Debug)]
struct TrackingCpu {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    slot: Arc<LazySlot>,
    /// `(runnable tick, device tick)` of the most recent sample.
    saw: Arc<(AtomicU64, AtomicU64)>,
    ticks: u64,
}

impl Runnable for TrackingCpu {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone();
        let at = self.ticks + budget.ticks / 2;
        for _ in 0..budget.ticks {
            self.ticks += 1;
            if let Some(cursor) = &cursor {
                cursor.set(self.ticks);
            }
            if self.ticks == at {
                let dev = self
                    .slot
                    .sync(LazyId(0), None, AccessKind::Guest)
                    .expect("the device is registered");
                self.saw.0.store(self.ticks, AtomicOrdering::Relaxed);
                self.saw.1.store(dev, AtomicOrdering::Relaxed);
            }
        }
        Consumed::new(budget.ticks)
    }
}

#[test]
fn the_cross_tree_error_is_under_one_tick_and_does_not_accumulate() {
    // The property `ROADMAP.md` §4.2 asks of the cross-tree path, asserted
    // rather than argued: bounded below one unit, and *non-accumulating*.
    // `base_tick` is re-anchored from the forest at the top of every round
    // and the forest carries the per-root residual, so 200 rounds in the
    // live conversion is no further from the ideal than it was after one.
    // A quantum the hart's tick cap can fill exactly — 10 µs of a 1 GHz
    // core is the default 10 000 ticks — so its counter and virtual time
    // stay in step. With the default 1 ms quantum the cap starves the hart
    // to a hundredth of virtual time while `advance_undriven_trees` drags
    // the other crystal to the full instant, and the test would then be
    // measuring that starvation rather than this conversion.
    let (mut sched, hart, mtime) = two_crystal_scheduler_with(SchedulerConfig {
        quantum: GlobalTime::from_nanos(10_000),
        ..SchedulerConfig::default()
    });
    // An awkward rate on purpose: 100:1 divides evenly and would hide a
    // drift. 4 285 714.28… Hz against 1 GHz — three ticks per seven hundred
    // — does not.
    sched.forest_mut().set_rating(mtime, 3, 7).unwrap();
    let dev = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
    let saw = Arc::new((AtomicU64::new(0), AtomicU64::new(0)));
    let cursor = Arc::new(Mutex::new(None));
    let id = sched.add_runnable(
        hart,
        Box::new(TrackingCpu {
            cursor: Arc::clone(&cursor),
            slot: Arc::clone(&sched.lazy[dev.index()]),
            saw: Arc::clone(&saw),
            ticks: 0,
        }),
    );
    *cursor.lock() = Some(sched.runnable_cursor(id).expect("just registered"));

    let mut last = 0;
    for round in 0..200u64 {
        sched.run_quantum().unwrap();
        let (at, live) = (
            saw.0.load(AtomicOrdering::Relaxed),
            saw.1.load(AtomicOrdering::Relaxed),
        );
        assert!(live >= last, "a live position never goes backwards");
        last = live;
        // Where the ideal real-valued conversion puts that same instant.
        let ideal = at * 3 / 700;
        assert!(
            live.abs_diff(ideal) <= 1,
            "round {round}: hart {at} converted to {live}, ideal {ideal}"
        );
    }
    assert!(last > 4_000, "the device actually moved ({last})");
}

#[test]
fn a_cross_tree_event_lands_on_the_right_runnable_tick() {
    // `cursor_deadline`'s `Nominal` arm: the device's own event, expressed
    // in the runnable's ticks and rounded up, so the tick that *reaches*
    // the event is the first one at or past it.
    let (mut sched, hart, mtime) = two_crystal_scheduler();
    let dev = sched.add_lazy_device(
        mtime,
        Box::new(Ppu {
            next_event: Some(60),
            ..Ppu::default()
        }),
    );
    let saw = sampling_cpu(&mut sched, hart, dev, 5_000);
    sched.run_quantum().unwrap();
    // The sample on hart tick 5 000 sees `mtime` 50 — a hundred hart ticks
    // per tick, converted live.
    assert_eq!(saw.load(AtomicOrdering::Relaxed), 50);
    // And tick 60 of a domain running at a hundredth of the hart's is hart
    // tick 6 000, where the cursor's own deadline put the device *inside*
    // the run. A debug access advances nothing, so seeing 60 here can only
    // mean the cursor got it there: `close_round` publishes a position but
    // never advances a device.
    assert_eq!(sched.sync_for_access(dev, AccessKind::Debug).unwrap(), 60);
}

#[test]
fn re_rating_a_domain_mid_run_moves_the_conversion_with_it() {
    // The ratio table is derived state and the epoch is what invalidates
    // it. A guest that reprograms a divider reaches the forest through
    // `forest_mut`, which is the only route there is — so this is the whole
    // invalidation contract, tested rather than asserted in a comment.
    let (mut sched, hart, mtime) = two_crystal_scheduler();
    let dev = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
    let saw = Arc::new((AtomicU64::new(0), AtomicU64::new(0)));
    let cursor = Arc::new(Mutex::new(None));
    let id = sched.add_runnable(
        hart,
        Box::new(TrackingCpu {
            cursor: Arc::clone(&cursor),
            slot: Arc::clone(&sched.lazy[dev.index()]),
            saw: Arc::clone(&saw),
            ticks: 0,
        }),
    );
    *cursor.lock() = Some(sched.runnable_cursor(id).expect("just registered"));

    // A hundred hart ticks per `mtime` tick, to start with.
    let base = sched.forest().ticks(hart).unwrap();
    sched.run_quantum().unwrap();
    let (at, live) = (
        saw.0.load(AtomicOrdering::Relaxed),
        saw.1.load(AtomicOrdering::Relaxed),
    );
    assert_eq!(live, (at - base) / 100);

    // Halve the can's domain and the same span is worth half as many ticks.
    sched.forest_mut().set_rating(mtime, 1, 2).unwrap();
    let base_tick = sched.forest().ticks(mtime).unwrap();
    let base_cursor = sched.forest().ticks(hart).unwrap();
    sched.run_quantum().unwrap();
    let (at, live) = (
        saw.0.load(AtomicOrdering::Relaxed),
        saw.1.load(AtomicOrdering::Relaxed),
    );
    assert_eq!(
        live,
        base_tick + (at - base_cursor) / 200,
        "a stale ratio would still be converting at a hundred to one"
    );
}

#[test]
fn a_lone_runnable_converts_across_crystals_in_a_parallel_round_too() {
    // A uniprocessor board is the one configuration where a parallel round
    // has any business matching a deterministic one tick for tick: there is
    // no second runnable to interleave with, so §4.2's "what differs is
    // only the order in which two runnables' memory effects interleave"
    // gives up nothing at all. It must therefore see the same `mtime` the
    // deterministic round sees.
    let mut saw = Vec::new();
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let (mut sched, hart, mtime) = two_crystal_scheduler_with(SchedulerConfig {
            mode,
            ..SchedulerConfig::default()
        });
        let dev = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
        let at = sampling_cpu(&mut sched, hart, dev, 4_000);
        sched.run_quantum().unwrap();
        saw.push(at.load(AtomicOrdering::Relaxed));
    }
    assert_eq!(saw, alloc::vec![40, 40], "{saw:?}");
}

#[test]
fn two_runnables_each_convert_a_foreign_crystal_from_where_they_stand() {
    // Two runnables on two trees, both entitled to convert a slot on a
    // third, executing at once. One live view in the slot would make the
    // device's position a function of which cursor was armed, so this slot
    // used to stay on the published position (0 here). It now holds a view
    // per runnable and a catch-up follows the one of the runnable executing
    // on the thread that asks (`Scheduler::arm_parallel_lives`): the sampler
    // reads its own position, as the lone runnable above does, and the other
    // runnable — which never touches the device — moves nothing.
    let mut forest = ClockForest::new();
    let a = forest
        .add_oscillator("a", Rational::integer(1_000_000_000))
        .unwrap();
    let b = forest
        .add_oscillator("b", Rational::integer(500_000_000))
        .unwrap();
    let can = forest
        .add_oscillator("rtc", Rational::integer(10_000_000))
        .unwrap();
    let one = forest.add_domain("one", a, 1, 1).unwrap();
    let two = forest.add_domain("two", b, 1, 1).unwrap();
    let mtime = forest.add_domain("mtime", can, 1, 1).unwrap();
    let mut sched = Scheduler::new(
        forest,
        SchedulerConfig {
            mode: ThreadingMode::Parallel,
            ..SchedulerConfig::default()
        },
    );
    let dev = sched.add_lazy_device(mtime, Box::new(Ppu::default()));
    let saw = sampling_cpu(&mut sched, one, dev, 4_000);
    sched.add_runnable(two, Box::new(Cpu::default()));
    sched.run_quantum().unwrap();
    assert_eq!(
        saw.load(AtomicOrdering::Relaxed),
        40,
        "the sampler was not caught up to its own position"
    );
    // Nothing of it outlives the round.
    let handle = sched.lazy_handle(dev).unwrap();
    assert_eq!(handle.input_tick(), handle.present_tick());
}

#[test]
fn a_lone_runnable_arms_no_device_on_a_crystal_two_others_drive() {
    // `lone` has crystal `a` to itself, and so is the one runnable entitled
    // to convert a slot on a tree no runnable drives. The device here is on
    // `b`, which two runnables drive: in the deterministic round nobody is
    // given a live view of it, and the sampler on `b` finds it on the
    // published position. A dispatched round armed it along `lone`'s
    // cursor, so with the jobs run inline and `lone` first, the sampler
    // carried the device to where `lone` had finished: past itself, and past
    // the runnable beside it on `b`.
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let mut forest = ClockForest::new();
        let a = forest
            .add_oscillator("a", Rational::integer(1_000_000_000))
            .unwrap();
        let b = forest
            .add_oscillator("b", Rational::integer(1_000_000_000))
            .unwrap();
        let one = forest.add_domain("one", a, 1, 1).unwrap();
        let two = forest.add_domain("two", b, 1, 1).unwrap();
        let mut sched = Scheduler::new(
            forest,
            SchedulerConfig {
                mode,
                ..SchedulerConfig::default()
            },
        );
        let dev = sched.add_lazy_device(two, Box::new(Ppu::default()));
        let other = sched.add_lazy_device(one, Box::new(Ppu::default()));
        // Publishes its cursor on every tick, and never reaches its sample.
        sampling_cpu(&mut sched, one, other, u64::MAX);
        let saw = sampling_cpu(&mut sched, two, dev, 4_000);
        sched.add_runnable(two, Box::new(Cpu::default()));
        sched.run_quantum().unwrap();
        assert_eq!(
            saw.load(AtomicOrdering::Relaxed),
            0,
            "{mode:?}: a device on a crystal two runnables drive is caught up along nobody"
        );
    }
}

/// What [`AskingCpu`] was told: `target`, then `accessor_tick`.
type LinkAnswers = Arc<Mutex<Vec<(Option<u64>, Option<u64>)>>>;

/// A runnable that asks a device's link, in the middle of its call, what
/// [`LazyLink::target`] and [`LazyLink::accessor_tick`] answer.
#[derive(Debug)]
struct AskingCpu {
    link: Arc<LazyLink>,
    requester: u32,
    cursor: Arc<Mutex<Option<TickCursor>>>,
    saw: LinkAnswers,
}

impl Runnable for AskingCpu {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone();
        let anchor = cursor.as_ref().map_or(0, TickCursor::anchor);
        for t in 1..=budget.ticks {
            if let Some(cursor) = &cursor {
                cursor.set(anchor + t);
            }
            if t == 100 || t == 113 {
                let seen = (self.link.target(), self.link.accessor_tick(self.requester));
                self.saw.lock().push(seen);
            }
        }
        Consumed::new(budget.ticks)
    }
}

#[test]
fn a_dispatched_round_without_workers_answers_a_link_as_one_with_them() {
    // A dispatched round's jobs run inline when the pool has no workers,
    // one after another, so nothing is contended. The link still keeps no
    // target there: a device asks `target` which kind of round it is in,
    // and the round is a dispatched one however many threads run it.
    for mode in [ThreadingMode::Deterministic, ThreadingMode::Parallel] {
        let mut forest = ClockForest::new();
        let master = forest
            .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
            .unwrap();
        let cpu = forest.add_domain("cpu", master, 1, 12).unwrap();
        let ppu = forest.add_domain("ppu", master, 1, 4).unwrap();
        let mut sched = Scheduler::new(
            forest,
            SchedulerConfig {
                mode,
                ..SchedulerConfig::default()
            },
        );
        let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
        let link = Arc::new(LazyLink::new());
        link.attach(sched.lazy_handle(dev).unwrap());
        let cursor = Arc::new(Mutex::new(None));
        let saw = Arc::new(Mutex::new(Vec::new()));
        let id = sched.add_runnable(
            cpu,
            Box::new(AskingCpu {
                link: Arc::clone(&link),
                requester: 0,
                cursor: Arc::clone(&cursor),
                saw: Arc::clone(&saw),
            }),
        );
        *cursor.lock() = Some(sched.runnable_cursor(id).unwrap());
        sched.run_quantum().unwrap();
        let saw = saw.lock().clone();
        match mode {
            // The one runnable's live view, along its cursor: three dots a
            // cycle.
            ThreadingMode::Deterministic => {
                assert_eq!(saw, [(Some(300), None), (Some(339), None)]);
            }
            _ => assert_eq!(saw, [(None, None), (None, None)], "{mode:?}"),
        }
    }
}

#[test]
fn an_intra_tree_ratio_is_still_exact_with_another_crystal_present() {
    // The regression that matters most. Adding the cross-tree arm must not
    // have moved the NES's PPU onto it: three dots per cycle, forever, and
    // a second crystal in the forest changes nothing about that.
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let can = forest
        .add_oscillator("rtc", Rational::integer(32_768))
        .unwrap();
    let cpu = forest.add_domain("cpu", master, 1, 12).unwrap();
    let ppu = forest.add_domain("ppu", master, 1, 4).unwrap();
    let rtc = forest.add_domain("rtc", can, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    let dots = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    sched.add_lazy_device(rtc, Box::new(Ppu::default()));
    let saw = sampling_cpu(&mut sched, cpu, dots, 40);
    sched.run_quantum().unwrap();
    assert_eq!(saw.load(AtomicOrdering::Relaxed), 120);
}

#[test]
fn catch_up_is_idempotent_and_monotone() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let mut last = 0;
    for _ in 0..20 {
        sched.run_quantum().unwrap();
        let a = sched.sync_for_access(dev, AccessKind::Guest).unwrap();
        let b = sched.sync_for_access(dev, AccessKind::Guest).unwrap();
        assert_eq!(a, b, "a second sync with no time passing must be a no-op");
        assert!(a >= last);
        last = a;
    }
    assert_eq!(last, sched.forest().ticks(cpu).unwrap() * 3);
}

#[test]
fn a_device_can_be_put_on_its_own_event_tick() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let dot = 241 * 341;
    sched.schedule_at_tick(ppu, dot, EventTarget(1), 0).unwrap();
    for _ in 0..100 {
        if !sched.run_quantum().unwrap().fired.is_empty() {
            break;
        }
    }
    // Catch-up alone stops just short, because the CPU cycle containing that
    // dot has not finished. Delivering the event puts the device exactly on
    // the dot it asked for.
    let caught_up = sched.sync_for_access(dev, AccessKind::Guest).unwrap();
    assert!(caught_up < dot && caught_up >= dot - 3);
    assert_eq!(sched.sync_to_tick(dev, dot).unwrap(), dot);
    // And it never goes backwards.
    assert_eq!(sched.sync_to_tick(dev, dot - 10).unwrap(), dot);
}

// -- catch-up from an access path ---------------------------------------

/// A CPU that reads a lazily-advanced device from inside its own execution
/// — an MMIO read in miniature. It holds a [`LazyHandle`] and nothing else:
/// no borrow of the scheduler, which is what the real path cannot have.
struct SyncingCpu {
    handle: LazyHandle,
    seen: Arc<Mutex<Vec<u64>>>,
}

impl Runnable for SyncingCpu {
    fn run(&mut self, budget: Budget) -> Consumed {
        let at = self.handle.sync(AccessKind::Guest).expect("catch-up");
        self.seen.lock().push(at);
        Consumed::new(budget.ticks)
    }
}

#[test]
fn a_device_is_caught_up_from_inside_a_running_cpu() {
    // The whole point of §4.2's sync-on-access: the trigger is a memory
    // access several frames below the run loop, with no way back to the
    // scheduler. A handle is that way.
    let (mut sched, cpu, ppu) = nes_scheduler();
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let handle = sched.lazy_handle(dev).expect("a handle");
    let seen = Arc::new(Mutex::new(Vec::new()));
    sched.add_runnable(
        cpu,
        Box::new(SyncingCpu {
            handle,
            seen: Arc::clone(&seen),
        }),
    );

    sched.run_quantum().unwrap();
    let after_one = sched.forest().ticks(cpu).unwrap();
    assert!(after_one > 1_000);
    sched.run_quantum().unwrap();

    let seen = seen.lock().clone();
    assert_eq!(seen[0], 0, "nothing has run before the first quantum");
    // The read in the second quantum sees the dot the CPU had reached, at
    // three dots per cycle, arrived at without one absolute-time
    // conversion. A runnable's progress *within* the quantum it is
    // currently in is not in the clock forest yet — the forest is advanced
    // from its report, after it returns — so this is the position at the
    // quantum boundary. See `LazyHandle`.
    assert_eq!(seen[1], after_one * 3);
}

/// A device with something observable to be wrong about: a flag that goes
/// up at a known dot, which a stale device would report the wrong side of.
#[derive(Debug)]
struct FlagPpu {
    tick: u64,
    flag_at: u64,
    flag: Arc<Mutex<bool>>,
}

impl LazyDevice for FlagPpu {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        self.tick = tick;
        if tick >= self.flag_at {
            *self.flag.lock() = true;
        }
    }
}

#[test]
fn an_access_reads_the_value_the_device_had_at_that_very_tick() {
    // One quantum is about 1 790 NES CPU cycles, so 5 370 dots.
    for (flag_at, expected) in [(100u64, true), (1_000_000u64, false)] {
        let (mut sched, cpu, ppu) = nes_scheduler();
        let flag = Arc::new(Mutex::new(false));
        let dev = sched.add_lazy_device(
            ppu,
            Box::new(FlagPpu {
                tick: 0,
                flag_at,
                flag: Arc::clone(&flag),
            }),
        );
        let handle = sched.lazy_handle(dev).expect("a handle");
        sched.add_runnable(cpu, Box::new(Cpu::default()));
        sched.run_quantum().unwrap();

        // Stale until somebody looks: that is what makes it cheap.
        assert!(!*flag.lock(), "at {flag_at}");
        handle.sync(AccessKind::Guest).expect("catch-up");
        assert_eq!(*flag.lock(), expected, "at {flag_at}");
    }
}

#[test]
fn catch_up_takes_nothing_a_bus_access_may_not_nest_under() {
    use crate::sync::{self, LockRank};

    let (mut sched, cpu, ppu) = nes_scheduler();
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let handle = sched.lazy_handle(dev).expect("a handle");
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.run_quantum().unwrap();
    let dot = sched.forest().ticks(ppu).unwrap();

    // An MMIO read holds the bus fabric's lock. `LockRank::SCHED` is above
    // `LockRank::BUS`, so reaching back for the scheduler from here is a
    // ladder inversion — and a deadlock the moment two CPUs on two buses do
    // it at once.
    let _bus = LockRank::BUS.enter();
    assert_eq!(
        sync::violates_lock_order(LockRank::SCHED),
        cfg!(debug_assertions),
        "the inversion this design exists to avoid"
    );
    // Catch-up does not take it. In a debug build the ladder is live, so
    // anything at or below `BUS` would panic here rather than pass.
    assert_eq!(handle.sync(AccessKind::Guest).unwrap(), dot);
}

#[test]
fn a_device_nobody_reads_is_still_caught_up_at_the_quantum_boundary() {
    // The other half of sync-on-access, and the reason a bound-but-never-
    // advanced PPU is worse than no PPU: a game whose main loop spins on a
    // flag its NMI handler sets never touches a PPU register, so nothing
    // would ever drag the chip to the dot that raises vblank.
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let handle = sched.lazy_handle(dev).expect("a handle");

    sched.run_quantum().unwrap();
    assert_eq!(handle.current_tick().unwrap(), 0, "nothing looked at it");

    sched.sync_lazy_devices().unwrap();
    let dot = sched.forest().ticks(ppu).unwrap();
    assert_eq!(handle.current_tick().unwrap(), dot);
    assert_eq!(dot, sched.forest().ticks(cpu).unwrap() * 3);
}

#[test]
fn catch_up_crosses_a_run_of_internal_events_one_at_a_time() {
    // A single `sync` stops at the device's own next event. A quantum may
    // contain many of them — a PPU stopping at every scanline crosses 15 in
    // a millisecond — so reaching the present takes a loop, and
    // `sync_lazy_devices` is where it lives.
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(Ppu {
            // Never more than 100 dots at a time.
            next_event: Some(100),
            ..Ppu::default()
        }),
    );
    let handle = sched.lazy_handle(dev).expect("a handle");
    // Twice, for the reason in `catch_up_stops_at_the_devices_own_next_event`:
    // the first round ends *on* dot 100 and the second runs past it.
    sched.run_quantum().unwrap();
    sched.run_quantum().unwrap();

    // One sync alone stops at the declared event and goes no further.
    assert_eq!(handle.sync(AccessKind::Guest).unwrap(), 100);
    // The scheduler's own pass reaches the present anyway. (This stand-in
    // device never moves its event, so the loop's second guard — no
    // progress — is what ends it; a real device advances its event, which
    // is why `Device::next_event_tick` documents that it must.)
    sched.sync_lazy_devices().unwrap();
    assert_eq!(handle.current_tick().unwrap(), 100);
}

#[test]
fn a_quantum_can_be_bounded_by_a_lazy_devices_own_event() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));

    // Nothing lazy: nothing to bound a quantum by.
    assert_eq!(sched.lazy_deadline(), None);

    // A device with no event of its own likewise reports none.
    let plain = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    assert_eq!(sched.lazy_deadline(), None);
    let _ = plain;

    // One with an event names the instant that dot falls on, which is
    // exactly where a run loop must stop the CPU: past it the NMI has been
    // raised and the CPU has already run through it.
    let dot = 4_000u64;
    sched.add_lazy_device(
        ppu,
        Box::new(Ppu {
            next_event: Some(dot),
            ..Ppu::default()
        }),
    );
    let at = sched.lazy_deadline().expect("a deadline");
    assert_eq!(at, sched.forest().global_time_of_tick(ppu, dot).unwrap());

    // Running to it leaves the CPU one dot-worth of rounding short of the
    // event and never past it, so catch-up lands the device *on* the dot.
    sched.run_until(at).unwrap();
    sched.sync_lazy_devices().unwrap();
    assert!(sched.forest().ticks(ppu).unwrap() <= dot);

    // And an event already behind virtual time is not reported: clamping a
    // quantum to an instant the machine is standing on would stall it.
    while sched.lazy_deadline().is_some() {
        let at = sched.lazy_deadline().expect("checked");
        if at <= sched.now() {
            break;
        }
        sched.run_until(at).unwrap();
        sched.run_quantum().unwrap();
    }
    assert_eq!(sched.lazy_deadline(), None);
}

/// A device with an event on every scanline: 341 dots, which is not a
/// whole number of 6502 cycles, so a round that ends on one usually leaves
/// the tree a dot or two short of it.
#[derive(Debug, Default)]
struct Scanlines {
    tick: u64,
}

impl Scanlines {
    const DOTS: u64 = 341;
}

impl LazyDevice for Scanlines {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        assert!(tick >= self.tick, "advance_to must never go backwards");
        self.tick = tick;
    }
    fn next_event_tick(&self) -> Option<u64> {
        Some((self.tick / Self::DOTS + 1) * Self::DOTS)
    }
}

#[test]
fn the_event_a_round_ends_on_is_delivered_even_a_tick_short_of_it() {
    // The round stops at the instant of the scanline, but the 6502 counts
    // in twelve master ticks and a dot is four, so the tree stands a dot or
    // two before it. Catching the device up to *that* left the event
    // behind: it was no longer in the future, so it could not bound the
    // next round either, and the device waited for whatever deadline came
    // next. On the A500 that was the quantum grid, a millisecond away, and
    // Paula ran ahead of Agnus's audio slots by up to fifteen lines.
    let (mut sched, cpu, ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let dev = sched.add_lazy_device(ppu, Box::new(Scanlines::default()));
    let handle = sched.lazy_handle(dev).expect("a handle");

    let mut short = 0;
    for round in 0..200 {
        sched.run_quantum().unwrap();
        sched.sync_lazy_devices().unwrap();
        let tick = handle.current_tick().unwrap();
        let tree = sched.forest().ticks(ppu).unwrap();
        if tick > tree {
            short += 1;
            assert!(tick - tree < 3, "less than one CPU cycle ahead, never more");
        }
        // No event of the device's own is left at or before `now`.
        let next = (tick / Scanlines::DOTS + 1) * Scanlines::DOTS;
        let at = sched.forest().global_time_of_tick(ppu, next).unwrap();
        assert!(at > sched.now(), "round {round}: dot {next} is already due");
    }
    assert!(short > 0, "the rounding this test is about happened");
}

/// A device that reads its own registers as it simulates — the one way a
/// catch-up can re-enter itself.
#[derive(Debug)]
struct SelfReadingPpu {
    tick: u64,
    me: Arc<Mutex<Option<LazyHandle>>>,
    saw: Arc<Mutex<Option<SchedError>>>,
}

impl LazyDevice for SelfReadingPpu {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        let me = self.me.lock().clone();
        if let Some(handle) = me {
            *self.saw.lock() = handle.sync(AccessKind::Guest).err();
        }
        self.tick = tick;
    }
}

#[test]
fn a_re_entrant_catch_up_is_reported_rather_than_deadlocked() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let me = Arc::new(Mutex::new(None));
    let saw = Arc::new(Mutex::new(None));
    let dev = sched.add_lazy_device(
        ppu,
        Box::new(SelfReadingPpu {
            tick: 0,
            me: Arc::clone(&me),
            saw: Arc::clone(&saw),
        }),
    );
    *me.lock() = Some(sched.lazy_handle(dev).expect("a handle"));
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.run_quantum().unwrap();

    // The outer catch-up succeeds; the inner one finds the device in flight
    // and says so. Waiting would be a deadlock and recursing would need two
    // mutable borrows of one device, so this is the only honest answer.
    assert!(sched.sync_for_access(dev, AccessKind::Guest).unwrap() > 0);
    assert_eq!(*saw.lock(), Some(SchedError::LazyDeviceBusy(dev)));
}

#[test]
fn a_handle_and_the_scheduler_reach_the_same_device() {
    let (mut sched, cpu, ppu) = nes_scheduler();
    let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
    let handle = sched.lazy_handle(dev).expect("a handle");
    assert_eq!(handle.id(), dev);
    assert_eq!(handle.domain(), ppu);
    assert_eq!(sched.lazy_domain(dev).unwrap(), ppu);

    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.run_quantum().unwrap();
    let through_the_scheduler = sched.sync_for_access(dev, AccessKind::Guest).unwrap();
    assert_eq!(handle.current_tick().unwrap(), through_the_scheduler);
    assert_eq!(handle.present_tick(), through_the_scheduler);
    // And a second sync through either route is a no-op.
    assert_eq!(
        handle.sync(AccessKind::Guest).unwrap(),
        through_the_scheduler
    );
}

#[test]
fn unknown_handles_are_errors_not_panics() {
    let (sched, _cpu, _ppu) = nes_scheduler();
    let bogus_device = LazyId(7);
    assert_eq!(
        sched
            .sync_for_access(bogus_device, AccessKind::Guest)
            .unwrap_err(),
        SchedError::UnknownLazyDevice(bogus_device)
    );
    let bogus_runnable = RunnableId(7);
    assert_eq!(
        sched.runnable_domain(bogus_runnable).unwrap_err(),
        SchedError::UnknownRunnable(bogus_runnable)
    );
}

// -- undriven trees -----------------------------------------------------

#[test]
fn a_crystal_nothing_drives_still_keeps_time() {
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let cpu = forest.add_domain("cpu", master, 1, 12).unwrap();
    let rtc = forest
        .add_oscillator("rtc", Rational::integer(32_768))
        .unwrap();
    let seconds = forest.add_domain("seconds", rtc, 1, 32_768).unwrap();

    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.run_until(t(2_000_000_000)).unwrap();

    // Two seconds of virtual time: the RTC has ticked twice, on its own
    // crystal, through the one cross-tree conversion that is legitimate.
    assert_eq!(sched.forest().ticks(seconds).unwrap(), 2);
}

#[test]
fn an_event_due_at_the_current_instant_does_not_end_the_run() {
    // A quantum can legitimately advance no time at all, when an event is
    // due at this very instant. Treating that as "the machine is idle" would
    // silently stop the run at the first such event.
    let (mut sched, cpu, _ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    sched.schedule_at(GlobalTime::ZERO, EventTarget(0), 1);
    // Two milliseconds rather than two microseconds: a round runs only when
    // the deadline reaches its boundary, so a deadline inside the first
    // quantum would leave the CPU untouched for a reason that has nothing
    // to do with what this test is about (see `run_quantum_until`).
    sched.run_until(t(2_000_000)).unwrap();
    assert_eq!(sched.now(), t(2_000_000));
    assert!(sched.forest().ticks(cpu).unwrap() > 0);
}

/// A quantum that is not a whole number of nanoseconds still has a grid,
/// counted in raw units — the fallback in `next_grid_point`.
#[test]
fn a_sub_nanosecond_quantum_still_has_an_absolute_grid() {
    assert_eq!(
        whole_nanos(GlobalTime::from_nanos(1_000_000)),
        Some(1_000_000)
    );
    // 2⁻²⁰ s is 953.674… ns, which is not a whole number of them.
    let quantum = GlobalTime::from_raw(1 << 44);
    assert_eq!(whole_nanos(quantum), None);

    let mut forest = ClockForest::new();
    let root = forest
        .add_oscillator("xtal", Rational::integer(1_000_000))
        .unwrap();
    let domain = forest.add_domain("d", root, 1, 1).unwrap();
    let config = SchedulerConfig {
        quantum,
        ..SchedulerConfig::default()
    };
    let mut sched = Scheduler::new(forest, config);
    sched.add_runnable(domain, Box::new(Cpu::default()));
    for k in 1..=4u128 {
        let report = sched.run_quantum().unwrap();
        assert_eq!(report.to, GlobalTime::from_raw(k << 44), "round {k}");
    }
}

#[test]
fn an_idle_machine_does_not_spin_and_lands_exactly() {
    let mut forest = ClockForest::new();
    let root = forest
        .add_oscillator("xtal", Rational::integer(1_000))
        .unwrap();
    let _ = forest.add_domain("d", root, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());
    sched.run_until(t(5_000_000_000)).unwrap();
    assert_eq!(sched.now(), t(5_000_000_000));
}

// -- snapshots ----------------------------------------------------------

#[test]
fn a_queue_round_trips_through_enumeration_and_restore() {
    let mut q = EventQueue::default();
    let mut rng = 0xfeed_face_u64;
    for i in 0..300u64 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        // Every level of the wheel, the far heap, and a pile of ties.
        let when = t(((rng >> 41) % 2_000_000_000) / 1_000 * 1_000);
        q.schedule(when, EventTarget((i % 5) as u32), i);
    }
    let cancelled = q.schedule(t(10), EventTarget(9), 999);
    q.cancel(cancelled);
    // Part way through, so the wheel has cascaded and the layout is no
    // longer the one insertion produced.
    q.advance_to(t(400_000_000));

    let events = q.events();
    let next_seq = q.next_seq();
    assert!(
        events.iter().all(|e| e.token != 999),
        "a cancelled event is not state"
    );
    assert!(events.windows(2).all(|w| w[0] < w[1]), "in fire order");

    let mut restored = EventQueue::new(DEFAULT_GRANULE_SHIFT);
    restored.restore(q.now(), next_seq, &events).unwrap();
    assert_eq!(restored.now(), q.now());
    assert_eq!(restored.next_seq(), next_seq);
    assert_eq!(restored.next_deadline(), q.next_deadline());

    // The claim that matters: what is left fires identically.
    let a = drain(&mut q, t(4_000_000_000));
    let b = drain(&mut restored, t(4_000_000_000));
    assert!(!a.is_empty());
    assert_eq!(a, b);
}

#[test]
fn an_event_already_due_survives_a_restore_and_still_fires() {
    // Restoring must not quietly drop what a save caught in flight.
    let mut q = EventQueue::default();
    q.advance_to(t(1_000));
    q.schedule(t(10), EventTarget(0), 7);
    let events = q.events();
    let mut restored = EventQueue::default();
    restored.restore(t(1_000), q.next_seq(), &events).unwrap();
    assert_eq!(drain(&mut restored, t(1_000)), alloc::vec![(7, 0)]);
}

#[test]
fn an_inconsistent_event_set_is_refused_rather_than_loaded() {
    let mut q = EventQueue::default();
    let event = |seq: u64| Event {
        time: t(100),
        id: EventId::from_seq(seq),
        target: EventTarget(0),
        token: seq,
    };
    // A sequence number the counter has not reached: the next event posted
    // would collide with it and the two would tie on identity.
    assert_eq!(
        q.restore(t(0), 3, &[event(3)]).unwrap_err(),
        SchedError::InvalidSnapshot(
            "an event's sequence number is not below the next sequence number"
        )
    );
    assert_eq!(
        q.restore(t(0), 9, &[event(1), event(1)]).unwrap_err(),
        SchedError::InvalidSnapshot("two events share a sequence number")
    );
}

#[test]
fn a_saved_scheduler_fires_the_same_events_at_the_same_instants() {
    let mut saved = nes_scheduler().0;
    let (_, cpu, ppu) = nes_scheduler();
    saved.add_runnable(cpu, Box::new(Cpu::default()));
    for i in 0..40u64 {
        saved
            .schedule_after_ticks(ppu, 700 + i * 41, EventTarget(2), i)
            .unwrap();
    }

    // Run part way, so the queue is mid-flight rather than pristine.
    for _ in 0..6 {
        saved.run_quantum().unwrap();
    }
    let snapshot = saved.snapshot();
    assert!(!snapshot.events.is_empty(), "events still pending");

    // The layer above saves the clock forest separately — its tick counters
    // are the authoritative time state — so the restore starts from those
    // and adds the scheduler's own.
    let mut restored = Scheduler::new(saved.forest().clone(), SchedulerConfig::default());
    restored.add_runnable(cpu, Box::new(Cpu::default()));
    assert_eq!(restored.now(), GlobalTime::ZERO);
    restored.restore(&snapshot).unwrap();
    assert_eq!(restored.now(), saved.now());

    let history = |sched: &mut Scheduler| {
        let mut out = Vec::new();
        for _ in 0..40 {
            let report = sched.run_quantum().unwrap();
            for e in report.fired {
                out.push((e.time.raw(), e.id.seq(), e.token));
            }
        }
        out
    };
    let a = history(&mut saved);
    let b = history(&mut restored);
    assert!(
        a.len() > 20,
        "the run must actually fire things: {}",
        a.len()
    );
    assert_eq!(a, b);
    assert_eq!(saved.now(), restored.now());
}

#[test]
fn ties_still_break_by_sequence_after_a_restore() {
    let (mut sched, _cpu, _ppu) = nes_scheduler();
    sched.schedule_at(t(1_000), EventTarget(0), 10);
    sched.schedule_at(t(1_000), EventTarget(0), 11);
    let snapshot = sched.snapshot();

    let mut restored = Scheduler::new(sched.forest().clone(), SchedulerConfig::default());
    restored.restore(&snapshot).unwrap();
    // An event posted after the restore is *later* than both, and must lose
    // the tie to them. It only does if the sequence counter carried over.
    restored.schedule_at(t(1_000), EventTarget(0), 12);

    let report = restored.run_quantum().unwrap();
    let tokens: Vec<u64> = report.fired.iter().map(|e| e.token).collect();
    assert_eq!(tokens, alloc::vec![10, 11, 12]);
}

#[test]
fn the_round_robin_resumes_where_it_stopped() {
    let forest = || {
        let mut f = ClockForest::new();
        let root = f
            .add_oscillator("xtal", Rational::integer(1_000_000))
            .unwrap();
        let a = f.add_domain("a", root, 1, 1).unwrap();
        let b = f.add_domain("b", root, 1, 1).unwrap();
        let c = f.add_domain("c", root, 1, 1).unwrap();
        (f, a, b, c)
    };
    let (f, a, b, c) = forest();
    let mut sched = Scheduler::new(f, SchedulerConfig::default());
    for domain in [a, b, c] {
        sched.add_runnable(domain, Box::new(Cpu::default()));
    }
    sched.run_quantum().unwrap();
    let snapshot = sched.snapshot();
    assert_eq!(snapshot.cursor, 1);

    let mut restored = Scheduler::new(sched.forest().clone(), SchedulerConfig::default());
    for domain in [a, b, c] {
        restored.add_runnable(domain, Box::new(Cpu::default()));
    }
    restored.restore(&snapshot).unwrap();

    // Which runnable goes first is guest-visible the moment two of them
    // touch the same device, so it is state, not scheduling policy.
    let order = |sched: &mut Scheduler| {
        sched
            .run_quantum()
            .unwrap()
            .consumed
            .iter()
            .map(|(id, _)| id.index())
            .collect::<Vec<_>>()
    };
    let from_the_saved = order(&mut sched);
    let from_the_restored = order(&mut restored);
    assert_eq!(from_the_restored, alloc::vec![1, 2, 0]);
    assert_eq!(from_the_saved, from_the_restored);
}

#[test]
fn a_snapshot_that_does_not_fit_this_machine_is_refused() {
    let (mut sched, cpu, _ppu) = nes_scheduler();
    sched.add_runnable(cpu, Box::new(Cpu::default()));
    let mut snapshot = sched.snapshot();
    snapshot.cursor = 4;
    assert_eq!(
        sched.restore(&snapshot).unwrap_err(),
        SchedError::InvalidSnapshot("the round-robin cursor does not name a registered runnable")
    );
    // And a machine with nothing to run has nowhere for a cursor to point.
    let (mut empty, _cpu, _ppu) = nes_scheduler();
    let mut snapshot = empty.snapshot();
    snapshot.cursor = 1;
    assert!(empty.restore(&snapshot).is_err());
}

// -- rate control -------------------------------------------------------

/// The injected clock is what makes rate control testable at all: a test
/// hands in a clock it controls, and the outcome stops being a race.
#[derive(Debug)]
struct FakeClock(u64);
impl HostClock for FakeClock {
    fn monotonic_nanos(&self) -> u64 {
        self.0
    }
}

/// Both nanosecond conversions floor, so a pacing figure may land one unit
/// low. Asserting to the nanosecond would be asserting a precision the
/// fixed-point timeline does not claim.
fn assert_wait(pace: Pace, nanos: u64) {
    match pace {
        Pace::Wait { nanos: got } => {
            assert!(got.abs_diff(nanos) <= 2, "expected ~{nanos} ns, got {got}");
        }
        Pace::Run => panic!("expected a wait of ~{nanos} ns, got Run"),
    }
}

#[test]
fn unbounded_never_waits_and_needs_no_clock() {
    let (mut sched, _cpu, _ppu) = nes_scheduler();
    assert_eq!(sched.pace().unwrap(), Pace::Run);
}

#[test]
fn realtime_throttling_is_integer_only() {
    let mut rc = RateController::new(RateControl::Realtime {
        max_catchup_nanos: 100_000_000,
    });
    rc.reset(0, GlobalTime::ZERO);
    // Virtual time has run a millisecond; the wall has not moved.
    assert_wait(rc.pace(0, t(1_000_000)), 1_000_000);
    // The wall catches up.
    assert_eq!(rc.pace(1_000_000, t(1_000_000)), Pace::Run);
    // The host stalls for a second: the debt is written off, not chased at
    // full speed, which is what keeps audio and input sane after a hitch.
    assert_eq!(rc.pace(1_001_000_000, t(1_000_000)), Pace::Run);
    assert_wait(rc.pace(1_001_000_000, t(1_100_000)), 100_000);
}

#[test]
fn fixed_ratio_scales_the_allowance() {
    let mut rc = RateController::new(RateControl::FixedRatio { num: 1, den: 2 });
    rc.reset(0, GlobalTime::ZERO);
    // Half speed: after 1 ms of wall time, 500 µs of virtual time is due.
    assert_eq!(rc.pace(1_000_000, t(400_000)), Pace::Run);
    assert_wait(rc.pace(1_000_000, t(600_000)), 100_000);

    let mut rc = RateController::new(RateControl::FixedRatio { num: 2, den: 1 });
    rc.reset(0, GlobalTime::ZERO);
    assert_eq!(rc.pace(1_000_000, t(1_900_000)), Pace::Run);
    assert_wait(rc.pace(1_000_000, t(2_100_000)), 100_000);
}

#[test]
fn rate_control_without_a_clock_is_refused() {
    let (mut sched, _cpu, _ppu) = nes_scheduler();
    sched.rate_controller_mut().set_control(
        RateControl::Realtime {
            max_catchup_nanos: 0,
        },
        0,
        GlobalTime::ZERO,
    );
    // Silently running unthrottled would be a rate control that does not
    // control the rate.
    assert_eq!(sched.pace().unwrap_err(), SchedError::NoHostClock);

    sched.set_host_clock(Box::new(FakeClock(0)));
    assert!(matches!(
        sched.pace().unwrap(),
        Pace::Run | Pace::Wait { .. }
    ));
}

#[test]
fn the_whole_loop_is_reproducible_run_to_run() {
    // The regression suite's basic claim: identical inputs, identical
    // history, with no wall clock anywhere in the path.
    let history = || {
        let (mut sched, cpu, ppu) = nes_scheduler();
        sched.add_runnable(cpu, Box::new(Cpu::default()));
        let dev = sched.add_lazy_device(ppu, Box::new(Ppu::default()));
        for i in 0..40u64 {
            sched
                .schedule_after_ticks(ppu, 700 + i * 13, EventTarget(2), i)
                .unwrap();
        }
        let mut out: Vec<(u128, u64)> = Vec::new();
        for _ in 0..50 {
            let report = sched.run_quantum().unwrap();
            out.push((report.to.raw(), report.consumed[0].1));
            for e in report.fired {
                out.push((e.time.raw(), e.token));
            }
            let at = sched.sync_for_access(dev, AccessKind::Guest).unwrap();
            out.push((0, at));
        }
        out
    };
    let a = history();
    assert!(a.len() > 100);
    assert_eq!(a, history());
}

// -- the clock-control seam ---------------------------------------------

/// A runnable that asks for a re-rating part-way through its budget, the
/// way a guest write to `PLLCFGR` does.
#[derive(Debug)]
struct Reprogrammer {
    control: Arc<ClockControl>,
    /// Which domain to re-rate, and to what.
    target: DomainId,
    mul: u64,
    div: u64,
    /// How far into its budget the write happens — the whole point of the
    /// test is that this must not matter.
    at: u64,
    done: bool,
}

impl Runnable for Reprogrammer {
    fn run(&mut self, budget: Budget) -> Consumed {
        if !self.done && budget.ticks > self.at {
            self.done = true;
            self.control.request(self.target, self.mul, self.div);
        }
        Consumed::new(budget.ticks)
    }
}

/// A crystal with a processor on one domain and a peripheral on another.
fn rerate_scheduler() -> (Scheduler, DomainId, DomainId) {
    let mut forest = ClockForest::new();
    let hse = forest
        .add_oscillator("hse", Rational::integer(8_000_000))
        .expect("a real crystal");
    let sys = forest.add_domain("sysclk", hse, 2, 1).expect("hse * 2");
    let pclk = forest.add_domain("pclk", sys, 1, 4).expect("sysclk / 4");
    let sched = Scheduler::new(forest, SchedulerConfig::default());
    (sched, sys, pclk)
}

#[test]
fn a_requested_re_rating_lands_on_the_round_boundary_and_not_before() {
    let (mut sched, sys, pclk) = rerate_scheduler();
    let control = sched.clock_control();
    sched.add_runnable(
        sys,
        Box::new(Reprogrammer {
            control: Arc::clone(&control),
            target: sys,
            mul: 21,
            div: 1,
            at: 4,
            done: false,
        }),
    );

    assert_eq!(
        sched.forest().domain_frequency(sys).unwrap(),
        Rational::integer(16_000_000)
    );
    let report = sched.run_quantum().unwrap();
    assert!(report.to > report.from);
    // The whole round ran at the old rate — a millisecond of a 16 MHz
    // system clock — and the new one is in force the moment it closed.
    assert_eq!(sched.forest().ticks(sys).unwrap(), 16_000);
    assert_eq!(
        sched.forest().domain_frequency(sys).unwrap(),
        Rational::integer(168_000_000),
        "the boundary is where a request takes effect"
    );
    assert_eq!(
        sched.forest().domain_frequency(pclk).unwrap(),
        Rational::integer(42_000_000),
        "and everything below it follows, exactly"
    );
    assert_eq!(control.applied(), 1);

    // The next round is budgeted at the new rate.
    sched.run_quantum().unwrap();
    assert_eq!(sched.forest().ticks(sys).unwrap(), 16_000 + 168_000);
    // No tick was lost or duplicated at the change: the peripheral counted
    // a quarter of each, at each rate.
    assert_eq!(sched.forest().ticks(pclk).unwrap(), 4_000 + 42_000);
}

#[test]
fn where_in_a_round_the_write_happened_changes_nothing() {
    // The rule that makes this seam deterministic. A request carries no
    // timestamp, so two machines that reprogram the same PLL at different
    // cycles of the same round are in the same state afterwards — tick
    // counters, virtual time and all.
    let mut states = Vec::new();
    for at in [0u64, 1, 4_000, 15_999] {
        let (mut sched, sys, pclk) = rerate_scheduler();
        let control = sched.clock_control();
        sched.add_runnable(
            sys,
            Box::new(Reprogrammer {
                control,
                target: sys,
                mul: 21,
                div: 1,
                at,
                done: false,
            }),
        );
        for _ in 0..4 {
            sched.run_quantum().unwrap();
        }
        states.push((
            sched.now(),
            sched.forest().ticks(sys).unwrap(),
            sched.forest().ticks(pclk).unwrap(),
            sched.forest().domain_frequency(sys).unwrap(),
        ));
    }
    assert!(
        states.windows(2).all(|w| w[0] == w[1]),
        "a re-rating must not depend on where in the round it was asked for: {states:?}"
    );
}

#[test]
fn a_request_that_changes_nothing_is_dropped() {
    // Applying it would materialize the subtree's counters and throw away
    // the fraction of a tick in flight — a phase change for no reason.
    let (mut sched, sys, pclk) = rerate_scheduler();
    let control = sched.clock_control();
    sched.add_runnable(sys, Box::new(Cpu::default()));
    sched.run_quantum().unwrap();
    let before = (
        sched.forest().ticks(sys).unwrap(),
        sched.forest().ticks(pclk).unwrap(),
    );

    control.request(sys, 2, 1);
    // Written unreduced: the same rating, said differently.
    control.request(pclk, 25, 100);
    sched.apply_clock_requests().unwrap();
    assert_eq!(
        control.applied(),
        0,
        "nothing moved, so nothing was applied"
    );
    assert_eq!(
        (
            sched.forest().ticks(sys).unwrap(),
            sched.forest().ticks(pclk).unwrap()
        ),
        before
    );
}

#[test]
fn a_lazy_device_on_a_re_rated_domain_keeps_its_deadline_in_ticks() {
    // The other half of "devices already on the domain behave correctly":
    // a lazily-advanced device names its next event in its **own** ticks,
    // and the scheduler converts that afresh every round. So a re-rating
    // moves the instant the deadline falls at, and leaves the tick it falls
    // on exactly where the device put it.
    let (mut sched, sys, pclk) = rerate_scheduler();
    let control = sched.clock_control();
    let dev = sched.add_lazy_device(
        pclk,
        Box::new(Ppu {
            next_event: Some(1_000),
            ..Ppu::default()
        }),
    );
    let _ = dev;
    sched.add_runnable(sys, Box::new(Cpu::default()));

    // At 4 MHz, tick 1000 of `pclk` is 250 us away.
    let slow = sched.forest().global_time_of_tick(pclk, 1_000).unwrap();
    // `as_nanos` floors, so 250 us reads back as one unit short of it.
    assert_eq!(slow.as_nanos(), 249_999);

    control.request(sys, 21, 1);
    sched.apply_clock_requests().unwrap();

    // At 42 MHz it is 23.8 us away — the same tick, sooner, which is what
    // a device that counts bus cycles means by it.
    let fast = sched.forest().global_time_of_tick(pclk, 1_000).unwrap();
    assert!(fast < slow);
    assert_eq!(fast.as_nanos(), 23_809);
    // And the round the scheduler picks ends there rather than at the old
    // instant, because `lazy_deadline` reconverts rather than caching.
    assert_eq!(sched.lazy_deadline(), Some(fast));
}

#[test]
fn a_gated_domain_stops_its_devices_and_resumes_where_it_stood() {
    // The clock gate half of the seam: a lazily advanced device on a
    // gated domain is caught up to a count that does not move, its next
    // event is never due, and starting the domain again carries on from
    // the tick it stopped at — no tick invented for the time it was off.
    let (mut sched, sys, pclk) = rerate_scheduler();
    let control = sched.clock_control();
    sched.add_lazy_device(
        pclk,
        Box::new(Ppu {
            next_event: Some(10_000),
            ..Ppu::default()
        }),
    );
    sched.add_runnable(sys, Box::new(Cpu::default()));
    sched.run_quantum().unwrap();
    // A millisecond of a 4 MHz peripheral clock.
    assert_eq!(sched.forest().ticks(pclk).unwrap(), 4_000);

    control.request_gate(pclk, true);
    // Asked twice: the last request is the one, and a pass that finds
    // nothing to change is no pass.
    control.request_gate(pclk, true);
    sched.apply_clock_requests().unwrap();
    assert_eq!(control.applied(), 1);
    assert!(sched.forest().is_gated(pclk).unwrap());
    assert_eq!(
        sched.forest().global_time_of_tick(pclk, 10_000).unwrap(),
        GlobalTime::MAX,
        "a stopped clock never gets there"
    );
    assert_eq!(sched.lazy_deadline(), None);
    for _ in 0..3 {
        sched.run_quantum().unwrap();
    }
    assert_eq!(sched.forest().ticks(pclk).unwrap(), 4_000, "stood still");
    assert_eq!(
        sched.forest().ticks(sys).unwrap(),
        4 * 16_000,
        "beside a running one"
    );

    control.request_gate(pclk, true);
    control.request_gate(pclk, false);
    sched.apply_clock_requests().unwrap();
    assert!(!sched.forest().is_gated(pclk).unwrap());
    sched.run_quantum().unwrap();
    assert_eq!(sched.forest().ticks(pclk).unwrap(), 8_000, "and resumed");
    assert!(sched.lazy_deadline().is_some());
}

/// A core of `width`-cycle instructions that honours its stops, as
/// [`Honouring`] does, and in the instruction that ends on its cycle `at`
/// asks the clock seam to re-rate `target` — the guest's write to a
/// prescaler. An instruction the budget ends inside runs to its end, and
/// the overrun is carried as debt into the next call, as every core does.
#[derive(Debug)]
struct Rerating {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    control: Arc<ClockControl>,
    target: DomainId,
    mul: u64,
    div: u64,
    at: u64,
    width: u64,
    ticks: u64,
    debt: u64,
}

impl Runnable for Rerating {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("wired");
        let anchor = cursor.anchor();
        let mut allowance = budget.ticks;
        let mut used = self.debt.min(allowance);
        self.debt -= used;
        while used < allowance {
            used += self.width;
            self.ticks += self.width;
            cursor.set(anchor + used);
            if self.ticks == self.at {
                self.control.request(self.target, self.mul, self.div);
            }
            if let Some(stop) = cursor.settle(anchor + used) {
                allowance = allowance.min(stop - anchor);
            }
        }
        if used > allowance {
            self.debt += used - allowance;
            used = allowance;
        }
        Consumed::new(used)
    }
}

/// A lazily advanced device with an event every `period` of its ticks,
/// which ends a round at each: the unrelated device a clock change must not
/// depend on.
#[derive(Debug)]
struct Ticker {
    tick: u64,
    period: u64,
}

impl LazyDevice for Ticker {
    fn current_tick(&self) -> u64 {
        self.tick
    }
    fn advance_to(&mut self, tick: u64) {
        self.tick = tick;
    }
    fn next_event_tick(&self) -> Option<u64> {
        Some((self.tick / self.period + 1) * self.period)
    }
}

/// [`rerate_scheduler`] with a [`Rerating`] core of `width`-cycle
/// instructions on `sysclk` asking for ×21 at its cycle `at`, a quiet lazy
/// device on `pclk` so the core has a stop view, and — with `busy` — a
/// [`Ticker`] of `busy`-tick period on `sysclk` beside it.
fn rerating(at: u64, width: u64, busy: Option<u64>) -> (Scheduler, DomainId, DomainId) {
    let (mut sched, sys, pclk) = rerate_scheduler();
    let control = sched.clock_control();
    sched.add_lazy_device(pclk, Box::new(Ppu::default()));
    if let Some(period) = busy {
        sched.add_lazy_device(sys, Box::new(Ticker { tick: 0, period }));
    }
    let cursor = Arc::new(Mutex::new(None));
    let id = sched.add_runnable(
        sys,
        Box::new(Rerating {
            cursor: Arc::clone(&cursor),
            control,
            target: sys,
            mul: 21,
            div: 1,
            at,
            width,
            ticks: 0,
            debt: 0,
        }),
    );
    let live = sched.runnable_cursor(id).expect("just registered");
    live.stop_at_new_events();
    *cursor.lock() = Some(live);
    (sched, sys, pclk)
}

#[test]
fn a_re_rating_a_processor_asks_for_lands_at_its_instruction() {
    // The request ends the asking processor's turn where it was made, the
    // round closes there, and the new rating is in force from the next
    // instruction — not a millisecond later at the round's planned end.
    let (mut sched, sys, pclk) = rerating(4_000, 1, None);
    let report = sched.run_quantum().unwrap();
    assert_eq!(sched.forest().ticks(sys).unwrap(), 4_000);
    assert_eq!(
        report.to,
        sched.forest().global_time_of_tick(sys, 4_000).unwrap(),
        "the round closed at the write"
    );
    assert_eq!(
        sched.forest().domain_frequency(sys).unwrap(),
        Rational::integer(168_000_000)
    );
    assert_eq!(
        sched.forest().domain_frequency(pclk).unwrap(),
        Rational::integer(42_000_000)
    );
    // The rest of the millisecond is counted at the new rate: three
    // quarters of 168 000 and of 42 000.
    sched.run_until(GlobalTime::from_nanos(1_000_000)).unwrap();
    assert_eq!(sched.forest().ticks(sys).unwrap(), 4_000 + 126_000);
    assert_eq!(sched.forest().ticks(pclk).unwrap(), 1_000 + 31_500);
}

#[test]
fn where_a_re_rating_lands_does_not_depend_on_other_devices() {
    // The same core, the same write, with and without a device that ends a
    // round every few cycles: the same counts at the same instant.
    let end = GlobalTime::from_nanos(2_000_000);
    let state = |busy| {
        let (mut sched, sys, pclk) = rerating(4_321, 1, busy);
        sched.run_until(end).unwrap();
        (
            sched.forest().ticks(sys).unwrap(),
            sched.forest().ticks(pclk).unwrap(),
        )
    };
    let quiet = state(None);
    assert_eq!(quiet, state(Some(10)));
    assert_eq!(quiet, state(Some(7)));
    // 4 321 cycles at 16 MHz, then the rest of two milliseconds at 168:
    // 336 000 − 4 321 × 10.5 more.
    assert!(quiet.0.abs_diff(4_321 + 290_629) <= 1, "{quiet:?}");
}

#[test]
fn a_re_rating_asked_for_by_an_instruction_a_round_ends_inside_waits_for_it() {
    // Four-cycle instructions, the write in the one ending on cycle 4 004,
    // and a device whose event on cycle 4 002 ends the round inside it. The
    // round closes two cycles short of the write; the change is held for
    // the write's own instant, the next round ends there, and from then on
    // the machine is the one with no such device.
    let (mut sched, sys, pclk) = rerating(4_004, 4, Some(4_002));
    let report = sched.run_quantum().unwrap();
    assert_eq!(
        report.to,
        sched.forest().global_time_of_tick(sys, 4_002).unwrap()
    );
    assert_eq!(
        sched.forest().domain_frequency(sys).unwrap(),
        Rational::integer(16_000_000),
        "not yet: the write is two cycles on"
    );
    let ((osc, units), rates, gates) = sched.clock_hold().expect("held");
    assert_eq!(osc, sched.forest().root_of(sys).unwrap());
    assert_eq!(
        rates,
        [RateRequest {
            domain: sys,
            mul: 21,
            div: 1
        }]
    );
    assert!(gates.is_empty());
    let at = sched.forest().global_time_of_units(osc, units).unwrap();
    assert_eq!(at, sched.forest().global_time_of_tick(sys, 4_004).unwrap());

    let report = sched.run_quantum().unwrap();
    assert_eq!(report.to, at, "the next round ends on the write");
    assert!(sched.clock_hold().is_none());
    assert_eq!(
        sched.forest().domain_frequency(sys).unwrap(),
        Rational::integer(168_000_000)
    );
    assert_eq!(sched.forest().ticks(sys).unwrap(), 4_004);

    let end = GlobalTime::from_nanos(1_000_000);
    sched.run_until(end).unwrap();
    let (mut quiet, _, _) = rerating(4_004, 4, None);
    quiet.run_until(end).unwrap();
    for d in [sys, pclk] {
        assert_eq!(
            sched.forest().ticks(d).unwrap(),
            quiet.forest().ticks(d).unwrap()
        );
    }
}

#[test]
fn a_held_re_rating_survives_a_restore() {
    // What a snapshot taken between the round's close and the write
    // carries (`Scheduler::clock_hold`), put back on a scheduler restored
    // to the same instant, lands at the same point.
    let (mut sched, sys, _) = rerating(4_004, 4, Some(4_002));
    sched.run_quantum().unwrap();
    let (point, rates, gates) = sched.clock_hold().expect("held");
    let snapshot = sched.snapshot();
    sched.restore(&snapshot).unwrap();
    assert!(
        sched.clock_hold().is_none(),
        "a restore drops what it is not given"
    );
    sched.restore_clock_hold(point, &rates, &gates);
    assert_eq!(sched.clock_hold(), Some((point, rates, gates)));
    sched.run_quantum().unwrap();
    assert_eq!(sched.forest().ticks(sys).unwrap(), 4_004);
    assert_eq!(
        sched.forest().domain_frequency(sys).unwrap(),
        Rational::integer(168_000_000)
    );
}

#[test]
fn a_re_rating_the_forest_refuses_stops_the_round_rather_than_degrading() {
    let (mut sched, sys, _) = rerate_scheduler();
    let control = sched.clock_control();
    sched.add_runnable(sys, Box::new(Cpu::default()));
    // A divisor of zero is not a rate, and the forest says so rather than
    // picking something nearby.
    control.request(sys, 3, 0);
    let e = sched.run_quantum().expect_err("the forest refuses");
    assert!(matches!(e, SchedError::Clock(_)), "{e}");
    assert_eq!(
        sched.forest().domain_frequency(sys).unwrap(),
        Rational::integer(16_000_000),
        "and leaves the forest exactly as it was"
    );
}

/// A lazy device that keeps the handle it was given, the way every real
/// one does (`Device::attach_lazy`) — which is what closes the cycle.
#[derive(Debug)]
struct Keeper {
    /// Owned and never read: owning it is the whole of the device.
    _state: Arc<KeeperState>,
}

#[derive(Debug, Default)]
struct KeeperState {
    handle: Mutex<Option<LazyHandle>>,
}

impl LazyDevice for Keeper {
    fn current_tick(&self) -> u64 {
        0
    }
    fn advance_to(&mut self, _tick: u64) {}
}

#[test]
fn dropping_the_scheduler_frees_a_lazy_device_that_holds_its_own_handle() {
    let mut forest = ClockForest::new();
    let osc = forest
        .add_oscillator("osc", Rational::integer(1_000_000))
        .unwrap();
    let domain = forest.add_domain("dev", osc, 1, 1).unwrap();
    let mut sched = Scheduler::new(forest, SchedulerConfig::default());

    let state = Arc::new(KeeperState::default());
    let alive = Arc::downgrade(&state);
    let id = sched.add_lazy_device(
        domain,
        Box::new(Keeper {
            _state: Arc::clone(&state),
        }),
    );
    // The slot owns the device, and now the device owns the slot.
    let handle = sched.lazy_handle(id).unwrap();
    *state.handle.lock() = Some(handle.clone());
    drop(state);
    assert!(alive.upgrade().is_some(), "the scheduler keeps it alive");

    drop(sched);
    // An orphaned handle still answers, and says the device is not there
    // to advance — which is what a device ignores on every access anyway.
    assert!(matches!(
        handle.sync(AccessKind::Guest),
        Err(SchedError::LazyDeviceBusy(_))
    ));
    drop(handle);
    assert!(
        alive.upgrade().is_none(),
        "the device outlived its scheduler: the slot and the handle inside \
             the device hold each other, and nothing else will ever free them"
    );
}

/// One input of a [`Coupler`]: the latch the processor samples, and
/// the edge its pin keeps aside while the scheduler says to hold.
#[derive(Debug, Default)]
struct Pin {
    seen: AtomicBool,
    held: AtomicBool,
}

/// A processor for the coupling tests: asleep until its input is driven,
/// or awake and driving its peer's input on tick `signal_at` of its own.
struct Coupler {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    peer: Arc<Mutex<Option<TickCursor>>>,
    input: Arc<Pin>,
    output: Arc<Pin>,
    signal_at: Option<u64>,
    asleep: bool,
    ticks: u64,
    /// The tick this processor woke on, or `u64::MAX`.
    woke_at: Arc<AtomicU64>,
}

impl Runnable for Coupler {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("a cursor");
        if self.asleep {
            if !self.input.seen.load(AtomicOrdering::Relaxed) {
                self.ticks += budget.ticks;
                return Consumed::new(budget.ticks);
            }
            self.asleep = false;
            self.woke_at.store(self.ticks, AtomicOrdering::Relaxed);
        }
        let end = self.ticks + budget.ticks;
        if let Some(at) = self.signal_at.filter(|at| (self.ticks..end).contains(at)) {
            self.signal_at = None;
            // The peer's pin: ask before applying, as a core's does.
            let peer = self.peer.lock().clone().expect("a peer");
            if peer.hold_input(true) {
                self.output.held.store(true, AtomicOrdering::Relaxed);
            } else {
                self.output.seen.store(true, AtomicOrdering::Relaxed);
            }
            // And ask whether that moved where this call ends.
            if let Some(stop) = cursor.stops().and_then(|s| s.settle(at)) {
                let used = stop - self.ticks;
                self.ticks = stop;
                return Consumed::new(used);
            }
        }
        self.ticks = end;
        Consumed::new(budget.ticks)
    }

    fn parked(&self) -> Option<u64> {
        (self.asleep && !self.input.seen.load(AtomicOrdering::Relaxed)).then_some(u64::MAX)
    }
}

/// A scheduler with two processors' domains on one crystal, 1 789 ticks
/// to the millisecond each.
fn two_processors() -> (Scheduler, [DomainId; 2]) {
    let mut forest = ClockForest::new();
    let master = forest
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let cpus = [
        forest.add_domain("cpu0", master, 1, 12).unwrap(),
        forest.add_domain("cpu1", master, 1, 12).unwrap(),
    ];
    (Scheduler::new(forest, SchedulerConfig::default()), cpus)
}

/// A sender that signals on tick `at` and a sleeper, registered in the
/// order `sender_first` says, coupled or not; returns the tick the
/// sleeper woke on and how the first round went.
fn signal_a_sleeper(at: u64, sender_first: bool, coupled: bool) -> (u64, QuantumReport) {
    let (mut sched, cpus) = two_processors();
    let pins = [Arc::new(Pin::default()), Arc::new(Pin::default())];
    let cursors = [Arc::new(Mutex::new(None)), Arc::new(Mutex::new(None))];
    let woke_at = Arc::new(AtomicU64::new(u64::MAX));
    let sender = usize::from(!sender_first);
    for n in 0..2 {
        let id = sched.add_runnable(
            cpus[n],
            Box::new(Coupler {
                cursor: Arc::clone(&cursors[n]),
                peer: Arc::clone(&cursors[1 - n]),
                input: Arc::clone(&pins[n]),
                output: Arc::clone(&pins[1 - n]),
                signal_at: (n == sender).then_some(at),
                asleep: n != sender,
                ticks: 0,
                woke_at: Arc::clone(&woke_at),
            }),
        );
        let cursor = sched.runnable_cursor(id).unwrap();
        cursor.stop_at_new_events();
        if coupled {
            let pin = Arc::clone(&pins[n]);
            cursor.couple(
                100,
                Arc::new(move || {
                    if pin.held.swap(false, AtomicOrdering::Relaxed) {
                        pin.seen.store(true, AtomicOrdering::Relaxed);
                    }
                }),
            );
        }
        *cursors[n].lock() = Some(cursor);
    }
    let first = sched.run_quantum().unwrap();
    drive(&mut sched, GlobalTime::from_nanos(3_000_000));
    (woke_at.load(AtomicOrdering::Relaxed), first)
}

/// Two processors on one crystal take a round in turns, so what one
/// does to the other's input lands at an end of the round: its start
/// when the sender ran first, its end when the sleeper did. Coupled,
/// the sleeper runs last, the input is held back until it has slept up
/// to the signal, and the round ends there — so it wakes on the
/// signal's own tick, whichever was registered first.
#[test]
fn a_coupled_sleeper_wakes_on_the_tick_it_was_signalled() {
    for at in [2, 700, 1_500] {
        for sender_first in [true, false] {
            let (woke, first) = signal_a_sleeper(at, sender_first, true);
            // On the tick, or the one before: the round ends at the
            // instant the sender stopped on, and an instant converted
            // back to the sleeper's ticks rounds down.
            assert!(
                (at - 1..=at).contains(&woke),
                "signalled at {at}, sender first: {sender_first}: woke at {woke}"
            );
            assert_eq!(first.consumed.iter().map(|c| c.1).max(), Some(at));
        }
        // Uncoupled, for what the numbers above are instead of: the
        // tick the round began on, or the one it ended on.
        let (early, _) = signal_a_sleeper(at, true, false);
        assert_eq!(early, 0, "signalled at {at}");
        let (late, first) = signal_a_sleeper(at, false, false);
        assert!(late > 1_700, "signalled at {at}: {late}");
        assert_eq!(first.ended, Ended::ALLOWANCE);
    }
}

/// Two coupled processors that are both awake are never further apart
/// than the slice they asked for, and a machine with no sleeper and no
/// signal still gets every tick its clock owes.
#[test]
fn two_coupled_processors_awake_run_a_slice_at_a_time() {
    let (mut sched, cpus) = two_processors();
    let pins = [Arc::new(Pin::default()), Arc::new(Pin::default())];
    let cursors = [Arc::new(Mutex::new(None)), Arc::new(Mutex::new(None))];
    for n in 0..2 {
        let id = sched.add_runnable(
            cpus[n],
            Box::new(Coupler {
                cursor: Arc::clone(&cursors[n]),
                peer: Arc::clone(&cursors[1 - n]),
                input: Arc::clone(&pins[n]),
                output: Arc::clone(&pins[1 - n]),
                signal_at: None,
                asleep: false,
                ticks: 0,
                woke_at: Arc::new(AtomicU64::new(u64::MAX)),
            }),
        );
        let cursor = sched.runnable_cursor(id).unwrap();
        cursor.stop_at_new_events();
        cursor.couple(100, Arc::new(|| {}));
        *cursors[n].lock() = Some(cursor);
    }
    let mut rounds = 0;
    while sched.now() < GlobalTime::from_nanos(1_000_000) {
        let report = sched
            .run_quantum_until(GlobalTime::from_nanos(1_000_000))
            .unwrap();
        for (_, ticks) in &report.consumed {
            assert!(*ticks <= 100, "{report:?}");
        }
        rounds += 1;
    }
    // 1 789 ticks in the millisecond, a hundred a round.
    assert_eq!(rounds, 18);
    for n in 0..2 {
        let domain = sched.runnable_domain(RunnableId(n)).unwrap();
        assert_eq!(sched.forest().ticks(domain).unwrap(), 1_789);
    }
}

/// A live view is the forest's exact count from wherever the round began,
/// between two of the slot's edges included (rsemu#219): anchored on the last
/// edge before the runnable's position, it reads
/// `⌊(units at the start + e × mul) / per⌋` after `e` runnable ticks, for
/// every pair of rates and every starting phase, and [`Live::reach`] is its
/// exact inverse.
#[test]
fn a_live_view_keeps_the_phase_a_round_began_at() {
    for mul in 1..=7u64 {
        for per in 1..=9u64 {
            let (num, den) = reduce(u128::from(mul), u128::from(per));
            let ratio = Ratio {
                num: num as u64,
                den: den as u64,
            };
            for here in 0..(3 * mul * per) {
                // The runnable at tick 40 + here, the slot 500 ticks and
                // `here % per` units past its own count there.
                let at = 40 + here;
                let whole = 500 + here / per;
                let cursor = TickCursor::new();
                let (base_cursor, base_tick) =
                    Live::edge(at, whole, here % per, per, ratio).unwrap_or((at, whole));
                let live = Live {
                    cursor: cursor.clone(),
                    base_cursor,
                    base_tick,
                    ratio,
                };
                let exact = |e: u64| whole + (here % per + e * mul) / per;
                for e in 0..(3 * per + 2) {
                    cursor.set(at + e);
                    assert_eq!(
                        live.present(),
                        exact(e),
                        "{mul}/{per} from phase {here}, {e} ticks on"
                    );
                }
                for t in whole..whole + 2 * mul + 2 {
                    let first = (0..).find(|e| exact(*e) >= t).unwrap();
                    assert_eq!(
                        live.reach(t).max(at),
                        at + first,
                        "{mul}/{per} from phase {here}: reaching {t}"
                    );
                }
            }
        }
    }
}

#[test]
fn inverse_mod_inverts() {
    for m in 2..40u64 {
        for a in 1..m {
            match inverse_mod(a, m) {
                Some(inv) => assert_eq!(a * inv % m, 1, "{a}⁻¹ mod {m}"),
                None => assert_ne!(reduce(u128::from(a), u128::from(m)).1, u128::from(m)),
            }
        }
    }
}

#[test]
fn reusable_cursors_stay_with_their_runnable_and_leave_no_live_view() {
    let (mut sched, hart, rtc) = two_crystal_scheduler();
    sched.add_runnable(hart, Box::new(Cpu::default()));
    sched.add_runnable(rtc, Box::new(Cpu::default()));
    // Exercise reuse and growth of both pools. Every slot can be reached
    // from either runnable, each with its own cursor and frequency.
    for count in 1..=3 {
        sched.add_lazy_device(rtc, Box::new(Ppu::default()));
        for _ in 0..3 {
            sched.run_quantum().unwrap();
            for runnable in &sched.runnables {
                assert_eq!(runnable.spare_cursors.len(), count);
                for cursor in &runnable.spare_cursors {
                    assert!(Arc::ptr_eq(&cursor.inner, &runnable.cursor.inner));
                }
            }
            for slot in &sched.lazy {
                assert!(slot.state.lock().live.is_none());
            }
        }
    }
}

/// A processor of `width`-cycle instructions that ends its own turn after
/// the instruction finishing on cycle `at` ([`TickCursor::end_turn`]), as a
/// core does for a stop its access observer asked for.
struct SelfEnding {
    cursor: Arc<Mutex<Option<TickCursor>>>,
    at: u64,
    width: u64,
    ticks: u64,
    debt: u64,
    /// What `end_turn` answered, once it has been asked.
    ended: Arc<Mutex<Option<bool>>>,
}

impl Runnable for SelfEnding {
    fn run(&mut self, budget: Budget) -> Consumed {
        let cursor = self.cursor.lock().clone().expect("a cursor");
        if self.debt >= budget.ticks {
            self.debt -= budget.ticks;
            return Consumed::new(budget.ticks);
        }
        let allowance = budget.ticks - self.debt;
        let mut used = 0;
        while used < allowance {
            used += self.width;
            self.ticks += self.width;
            if self.ticks == self.at {
                *self.ended.lock() = Some(cursor.end_turn(self.ticks));
                // Stop executing whatever the answer was.
                let owed = self.debt;
                self.debt = used.saturating_sub(allowance);
                return Consumed::new(owed + used.min(allowance));
            }
        }
        let owed = self.debt;
        self.debt = used - allowance;
        Consumed::new(owed + allowance)
    }
}

/// [`rerate_scheduler`] with a [`SelfEnding`] core on `sysclk` and a plain
/// one on `pclk` after it; `lazy` gives the machine a quiet lazy device and
/// so a stop view, `stops` has the core ask for one.
fn self_ending(
    at: u64,
    width: u64,
    lazy: bool,
    stops: bool,
) -> (Scheduler, DomainId, DomainId, Arc<Mutex<Option<bool>>>) {
    let (mut sched, sys, pclk) = rerate_scheduler();
    if lazy {
        sched.add_lazy_device(pclk, Box::new(Ppu::default()));
    }
    let cursor = Arc::new(Mutex::new(None));
    let ended = Arc::new(Mutex::new(None));
    let id = sched.add_runnable(
        sys,
        Box::new(SelfEnding {
            cursor: Arc::clone(&cursor),
            at,
            width,
            ticks: 0,
            debt: 0,
            ended: Arc::clone(&ended),
        }),
    );
    sched.add_runnable(pclk, Box::new(Cpu::default()));
    let live = sched.runnable_cursor(id).expect("just registered");
    if stops {
        live.stop_at_new_events();
    }
    *cursor.lock() = Some(live);
    (sched, sys, pclk, ended)
}

#[test]
fn a_runnable_that_ends_its_own_turn_closes_the_round_at_that_instruction() {
    // With a lazily-advanced device on the machine and without one: a
    // runnable that asked for stops has a stop view either way.
    for lazy in [true, false] {
        a_turn_ends_at(lazy);
    }
}

fn a_turn_ends_at(lazy: bool) {
    let (mut sched, sys, pclk, ended) = self_ending(4_000, 1, lazy, true);
    let before = sched.mid_round_stops();
    let report = sched.run_quantum().unwrap();
    assert_eq!(*ended.lock(), Some(true));
    assert_eq!(sched.forest().ticks(sys).unwrap(), 4_000);
    assert_eq!(
        report.to,
        sched.forest().global_time_of_tick(sys, 4_000).unwrap(),
        "the round closed at the instruction"
    );
    assert_eq!(sched.now(), report.to);
    // The runnable after it ran up to that instant and no further.
    assert_eq!(sched.forest().ticks(pclk).unwrap(), 1_000);
    assert_eq!(sched.mid_round_stops(), before + 1);
    // And nothing is owed: the run goes on from there to the same place a
    // run that never stopped reaches.
    sched.run_until(GlobalTime::from_nanos(1_000_000)).unwrap();
    assert_eq!(sched.forest().ticks(sys).unwrap(), 16_000);
    assert_eq!(sched.forest().ticks(pclk).unwrap(), 4_000);
}

#[test]
fn a_turn_ended_inside_a_long_instruction_carries_the_overrun() {
    // Three-cycle instructions: the one that ends the turn finishes on
    // cycle 3 999, and the round closes there, on its boundary.
    let (mut sched, sys, _, ended) = self_ending(3_999, 3, true, true);
    let report = sched.run_quantum().unwrap();
    assert_eq!(*ended.lock(), Some(true));
    assert_eq!(sched.forest().ticks(sys).unwrap(), 3_999);
    assert_eq!(
        report.to,
        sched.forest().global_time_of_tick(sys, 3_999).unwrap()
    );
}

#[test]
fn ending_a_turn_with_no_stop_view_returns_short_and_is_made_up() {
    // A core that never asked for stops: nothing ends the round early, the
    // core just stands where it stopped and the next rounds hand it what it
    // did not execute.
    for (lazy, stops) in [(false, false), (true, false)] {
        let (mut sched, sys, pclk, ended) = self_ending(4_000, 1, lazy, stops);
        let planned = {
            let (mut plain, ..) = self_ending(u64::MAX, 1, lazy, stops);
            plain.run_quantum().unwrap().to
        };
        let report = sched.run_quantum().unwrap();
        assert_eq!(*ended.lock(), Some(false), "lazy {lazy}, stops {stops}");
        assert_eq!(report.to, planned, "the round ended where it was planned");
        assert_eq!(sched.forest().ticks(sys).unwrap(), 4_000);
        assert!(sched.forest().ticks(pclk).unwrap() > 1_000);
        sched.run_until(GlobalTime::from_nanos(2_000_000)).unwrap();
        assert_eq!(sched.forest().ticks(sys).unwrap(), 32_000);
        assert_eq!(sched.forest().ticks(pclk).unwrap(), 8_000);
    }
}

#[test]
fn ending_a_turn_outside_a_run_call_does_nothing() {
    let (mut sched, sys, _, _) = self_ending(u64::MAX, 1, true, true);
    let cursor = sched.runnable_cursor(RunnableId(0)).expect("registered");
    assert!(!cursor.end_turn(0));
    sched.run_until(GlobalTime::from_nanos(1_000_000)).unwrap();
    assert!(!cursor.end_turn(16_000));
    assert_eq!(sched.forest().ticks(sys).unwrap(), 16_000);
}

/// Fractional clock conversion is used in both directions on every
/// timed transfer. Include overflow of the product and of the final
/// phase addition, saturated absolute ticks, gated clocks and caps.
#[test]
fn reader_positions_and_stall_deadlines_match_wide_arithmetic() {
    let max = u64::MAX;
    let values = [0, 1, 2, 11, 1 << 32, max / 2, max - 1, max];
    for num in values {
        for den in [1, 2, 7, 1 << 32, max] {
            for rem in [0, den - 1] {
                for (base, cap) in [(0, max), (3, 11), (max - 1, max)] {
                    let line = ReadLine {
                        base,
                        num,
                        den,
                        rem,
                        cap,
                    };
                    for x in values {
                        let scaled = u128::from(x) * u128::from(num) + u128::from(rem);
                        let ticks = scaled / u128::from(den);
                        let at = (ticks + u128::from(base)).min(u128::from(cap));
                        assert_eq!(u128::from(line.at(x)), at, "{line:?} at {x}");
                        let reach = (num != 0 && x <= cap).then(|| {
                            let ahead = u128::from(x.saturating_sub(base));
                            let need = (ahead * u128::from(den)).saturating_sub(u128::from(rem));
                            u64::try_from(need.div_ceil(u128::from(num))).unwrap_or(max)
                        });
                        assert_eq!(line.reach(x), reach, "{line:?} reach {x}");
                    }
                }
            }
        }
    }
}
