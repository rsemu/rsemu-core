use super::*;
use alloc::string::ToString;

/// The NES master crystal: 236250000/11 Hz, which is not an integer, which
/// is the whole reason frequencies are rational.
fn nes() -> (ClockForest, DomainId, DomainId, DomainId) {
    let mut f = ClockForest::new();
    let master = f
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let cpu = f.add_domain("cpu", master, 1, 12).unwrap();
    let ppu = f.add_domain("ppu", master, 1, 4).unwrap();
    (f, master, cpu, ppu)
}

/// A deterministic pseudo-random generator, so "irregular" chunk sizes are
/// reproducible on every host. Numerical Recipes' 64-bit LCG.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
}

/// `ticks × den × 2⁶⁴ / num`, computed independently of the implementation
/// through a 192-bit intermediate. This is the reference the accumulator is
/// checked against.
fn exact_time(units: u64, num: u64, den: u64) -> u128 {
    let shifted = U192::mul_u128_u64(units as u128, den)
        .shl64()
        .expect("test inputs must fit");
    let (q, _) = shifted.div_u64(num);
    q.to_u128().expect("test inputs must fit")
}

#[test]
fn rationals_reduce_and_compare_exactly() {
    let r = Rational::new(236_250_000, 11).unwrap();
    assert_eq!(r.num(), 236_250_000);
    assert_eq!(r.den(), 11);
    assert_eq!(Rational::new(4, 8).unwrap(), Rational::new(1, 2).unwrap());
    assert!(Rational::new(1, 3).unwrap() < Rational::new(1, 2).unwrap());
    assert_eq!(
        Rational::new(1, 0).unwrap_err(),
        ClockError::ZeroDenominator
    );
    assert_eq!(Rational::new(3, 6).unwrap().to_string(), "1/2");
}

#[test]
fn u192_arithmetic_is_exact() {
    let p = U192::mul_u128_u64(u128::MAX, u64::MAX);
    let (q, r) = p.div_u64(u64::MAX);
    assert_eq!(r, 0);
    assert_eq!(q, U192([0, (u128::MAX >> 64) as u64, u128::MAX as u64]));
    assert_eq!(U192([0, 0, 1]).dec(), U192([0, 0, 0]));
    assert_eq!(U192([1, 0, 0]).dec(), U192([0, u64::MAX, u64::MAX]));
    assert_eq!(U192([0, 1, 0]).shr64(), U192([0, 0, 1]));
    assert_eq!(U192([0, 0, 1]).shl64(), Some(U192([0, 1, 0])));
    assert_eq!(U192([1, 0, 0]).shl64(), None);
}

#[test]
fn nes_domains_derive_the_master_tick() {
    let (f, master, cpu, ppu) = nes();
    let osc = f.root_of(cpu).unwrap();
    // Every numerator is 1, so the tree's unit tick is the master tick and
    // the per-domain factors are the divisors themselves.
    assert_eq!(f.unit_rate(osc).unwrap(), f.frequency(osc).unwrap());
    assert_eq!(f.domain(master).unwrap().units_per_tick(), 1);
    assert_eq!(f.domain(cpu).unwrap().units_per_tick(), 12);
    assert_eq!(f.domain(ppu).unwrap().units_per_tick(), 4);
    assert_eq!(
        f.domain_frequency(cpu).unwrap(),
        Rational::new(236_250_000, 132).unwrap()
    );
}

/// The invariant every NES game depends on, asserted at every step rather
/// than sampled: three dots per CPU cycle, for over 10⁹ CPU ticks.
#[test]
fn nes_cpu_ppu_ratio_is_exactly_three_to_one_forever() {
    let (mut f, _master, cpu, ppu) = nes();

    // Tick by tick for the first stretch: the ratio holds at every single
    // CPU cycle, not merely at chunk boundaries.
    for i in 1..=2_000_000u64 {
        f.advance_domain(cpu, 1).unwrap();
        assert_eq!(f.ticks(cpu).unwrap(), i);
        assert_eq!(f.ticks(ppu).unwrap(), 3 * i);
    }

    // Then in irregular chunks out past 10⁹ CPU ticks, asserting after every
    // advance. Nothing here samples: every state the forest passes through
    // is a state this checks.
    let mut rng = Lcg(0x5eed_1234_dead_beef);
    let mut cpu_ticks = 2_000_000u64;
    while cpu_ticks < 2_000_000_000 {
        let n = (rng.next() % 5_000) + 1;
        f.advance_domain(cpu, n).unwrap();
        cpu_ticks += n;
        assert_eq!(f.ticks(cpu).unwrap(), cpu_ticks);
        assert_eq!(f.ticks(ppu).unwrap(), 3 * cpu_ticks);
        // And the exact conversion agrees, without touching absolute time.
        assert_eq!(f.convert_ticks(cpu, ppu, cpu_ticks).unwrap(), 3 * cpu_ticks);
        assert_eq!(f.convert_ticks(ppu, cpu, 3 * cpu_ticks).unwrap(), cpu_ticks);
    }
    assert!(cpu_ticks > 1_000_000_000);
}

#[test]
fn intra_tree_conversion_never_touches_absolute_time() {
    // A tree whose absolute frequency is deliberately absurd: the ratios are
    // still exact, because they are a property of the divisors, not the Hz.
    let mut f = ClockForest::new();
    let root = f
        .add_oscillator("odd", Rational::new(3, 7_919).unwrap())
        .unwrap();
    let a = f.add_domain("a", root, 1, 12).unwrap();
    let b = f.add_domain("b", root, 1, 4).unwrap();
    assert_eq!(f.convert_ticks(a, b, 1_000_003).unwrap(), 3_000_009);
}

#[test]
fn cross_tree_conversion_is_refused_not_approximated() {
    let (mut f, _m, cpu, _ppu) = nes();
    let spc = f
        .add_oscillator("spc700", Rational::integer(24_576_000))
        .unwrap();
    let dsp = f.add_domain("dsp", spc, 1, 768).unwrap();
    assert_eq!(
        f.convert_ticks(cpu, dsp, 1).unwrap_err(),
        ClockError::CrossTree(cpu, dsp)
    );
}

/// The cross-tree claim: bounded below one unit, and non-accumulating over
/// 10¹² ticks. Proven three ways at once — the incremental accumulator, the
/// closed form, and an independent 192-bit reference all agree exactly.
#[test]
fn cross_tree_drift_is_bounded_and_non_accumulating() {
    let mut f = ClockForest::new();
    let master = f
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let rtc = f.add_oscillator("rtc", Rational::integer(32_768)).unwrap();
    let cpu = f.add_domain("cpu", master, 1, 12).unwrap();
    let _ = f.add_domain("sec", rtc, 1, 32_768).unwrap();
    let m_osc = f.root_of(master).unwrap();
    let r_osc = f.root_of(rtc).unwrap();
    let (m_num, m_den) = {
        let r = f.unit_rate(m_osc).unwrap();
        (r.num(), r.den())
    };

    let mut rng = Lcg(0x1234_5678_9abc_def0);
    let mut cpu_ticks = 0u64;
    // 12 unit ticks per CPU tick, so this is >10¹² master ticks.
    while cpu_ticks < 100_000_000_000 {
        let n = (rng.next() % 1_000_000) + 1;
        f.advance_domain(cpu, n).unwrap();
        cpu_ticks += n;

        let units = f.unit_position(m_osc).unwrap();
        assert_eq!(units, cpu_ticks * 12);

        // The accumulator matches the closed form, which matches the
        // independent reference. Error against true time is therefore the
        // truncation of a single floor: < 1 unit, and it never grows.
        let acc = f.global_time(m_osc).unwrap().raw();
        let closed = f.global_time_of_units(m_osc, units).unwrap().raw();
        assert_eq!(acc, closed);
        assert_eq!(acc, exact_time(units, m_num, m_den));
    }
    assert!(f.unit_position(m_osc).unwrap() > 1_000_000_000_000);

    // The independent crystal is untouched by any of that; advancing it to
    // the same instant is the only cross-tree operation, and it round-trips
    // to within the same single unit.
    let now = f.global_time(m_osc).unwrap();
    f.advance_to_global(r_osc, now).unwrap();
    let back = f
        .global_time_of_units(r_osc, f.unit_position(r_osc).unwrap())
        .unwrap();
    assert!(back <= now);
    // One RTC unit tick is 1/32768 s; landing within one tick of the target
    // is the whole claim, and it is a floor, not a drift.
    let one_tick = GlobalTime::from_raw((1u128 << 64) / 32_768);
    assert!(now.saturating_sub(back) < one_tick);
}

#[test]
fn timeline_error_stays_below_one_unit_per_step() {
    // A frequency chosen so the per-tick step has a large remainder: 3 Hz
    // divides 2⁶⁴ with remainder 1, so a naive multiply-by-a-truncated-step
    // would lose a full unit every three ticks.
    let mut f = ClockForest::new();
    let osc_root = f.add_oscillator("awkward", Rational::integer(3)).unwrap();
    let osc = f.root_of(osc_root).unwrap();
    for n in 1..=3_000u64 {
        f.advance_units(osc, 1).unwrap();
        let t = f.global_time(osc).unwrap().raw();
        let exact = ((n as u128) << 64) / 3;
        assert_eq!(t, exact, "at tick {n}");
    }
}

#[test]
fn lcm_failure_is_reported_and_names_the_domains() {
    // A guest programs a PLL to an arbitrary ratio: lcm(3, p) for a large
    // prime p does not fit in 64 bits, so no exact common unit tick exists.
    const P: u64 = 18_446_744_073_709_551_557; // largest prime < 2^64
    let mut f = ClockForest::new();
    let root = f.add_oscillator("xtal", Rational::integer(1_000)).unwrap();
    let a = f.add_domain("pll_a", root, 3, 1).unwrap();
    let err = f.add_domain("pll_b", root, P, 1).unwrap_err();
    match &err {
        ClockError::LcmUnavailable { domains } => {
            assert!(domains.iter().any(|d| d == "xtal"));
            assert!(domains.iter().any(|d| d == "pll_a"));
            assert!(domains.iter().any(|d| d == "pll_b"));
        }
        other => panic!("expected LcmUnavailable, got {other:?}"),
    }
    let text = err.to_string();
    assert!(text.contains("pll_a") && text.contains("pll_b"));

    // Nothing degraded silently: the forest is exactly as it was.
    assert_eq!(f.domain_count(), 2);
    assert_eq!(f.domain(a).unwrap().units_per_tick(), 1);

    // The same failure through a runtime re-rating, which is the case that
    // actually matters: a write handler must be able to refuse.
    let b = f.add_domain("pll_b", root, 5, 1).unwrap();
    let before = f.domain(b).unwrap().units_per_tick();
    assert!(matches!(
        f.set_rating(b, P, 1),
        Err(ClockError::LcmUnavailable { .. })
    ));
    assert_eq!(f.domain(b).unwrap().units_per_tick(), before);
    assert_eq!(f.domain(b).unwrap().mul(), 5);
}

#[test]
fn re_rating_preserves_history_and_keeps_the_tree_exact() {
    let (mut f, master, cpu, ppu) = nes();
    f.advance_domain(cpu, 1_000).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 1_000);
    assert_eq!(f.ticks(ppu).unwrap(), 3_000);

    // A guest halves the CPU divider: past ticks stay counted at the old
    // rate, and the new ratio is exact from here on.
    f.set_rating(cpu, 1, 6).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 1_000);
    f.advance_domain(master, 60).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 1_010);
    assert_eq!(f.ticks(ppu).unwrap(), 3_015);
}

#[test]
fn a_finer_domain_refines_the_unit_without_disturbing_counters() {
    let (mut f, master, cpu, ppu) = nes();
    f.advance_domain(cpu, 500).unwrap();
    let osc = f.root_of(cpu).unwrap();
    let unit_rate_before = f.unit_rate(osc).unwrap();

    // A PLL at 5/2 of the master forces A = 5: the unit tick gets five times
    // finer and every existing counter is untouched.
    let pll = f.add_domain("pll", master, 5, 2).unwrap();
    assert_eq!(
        f.unit_rate(osc).unwrap(),
        unit_rate_before.checked_mul(Rational::integer(5)).unwrap()
    );
    assert_eq!(f.ticks(cpu).unwrap(), 500);
    assert_eq!(f.ticks(ppu).unwrap(), 1_500);
    assert_eq!(f.domain(cpu).unwrap().units_per_tick(), 60);
    assert_eq!(f.domain(ppu).unwrap().units_per_tick(), 20);
    assert_eq!(f.domain(pll).unwrap().units_per_tick(), 2);

    f.advance_domain(cpu, 10).unwrap();
    assert_eq!(f.ticks(ppu).unwrap(), 1_530);
    assert_eq!(f.ticks(pll).unwrap(), 300);
}

/// A domain moved on alone stands ahead of its tree, reads its own count,
/// and loses its lead only by the tree catching up — exactly, through a
/// re-rating that refines the unit, and not at all through a gate.
#[test]
fn a_domain_can_run_ahead_of_its_tree_and_the_tree_catches_up() {
    let (mut f, master, cpu, ppu) = nes();
    let osc = f.root_of(master).unwrap();
    let other = f.add_domain("cpu1", master, 1, 12).unwrap();
    f.advance_alone(cpu, 10).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 10);
    assert_eq!(f.ticks(other).unwrap(), 0, "a sibling does not move");
    assert_eq!(f.ticks(ppu).unwrap(), 0, "nor does anything on the tree");
    assert_eq!(f.lead(cpu).unwrap(), 120);
    assert_eq!(f.ticks_at_units(ppu, f.position(cpu).unwrap()).unwrap(), 30);

    f.advance_alone(other, 4).unwrap();
    f.advance_tree_to(osc, 48).unwrap();
    assert_eq!(f.unit_position(osc).unwrap(), 48);
    assert_eq!((f.ticks(cpu).unwrap(), f.ticks(other).unwrap()), (10, 4));
    assert_eq!(f.lead(cpu).unwrap(), 72);
    assert_eq!(f.ticks(ppu).unwrap(), 12);

    // A finer unit rescales the lead with everything else.
    let fine = f.add_domain("fine", master, 2, 1).unwrap();
    assert_eq!(
        f.domain(cpu).unwrap().units_per_tick(),
        24,
        "the unit halved"
    );
    assert_eq!(f.ticks(cpu).unwrap(), 10);
    assert_eq!(f.ticks(fine).unwrap(), 0);
    let lead = f.lead(cpu).unwrap();
    assert_eq!(lead * 12 / f.domain(cpu).unwrap().units_per_tick(), 72);

    // The tree passing it retires the lead; the count keeps going.
    let cur = f.unit_position(osc).unwrap();
    f.advance_tree_to(osc, cur + lead + f.domain(cpu).unwrap().units_per_tick())
        .unwrap();
    assert_eq!(f.lead(cpu).unwrap(), 0);
    assert_eq!(f.ticks(cpu).unwrap(), 11);

    // A gate keeps the count and drops the lead; ungating resumes from
    // the tree.
    f.advance_alone(cpu, 5).unwrap();
    f.set_gated(cpu, true).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 16);
    assert_eq!(f.lead(cpu).unwrap(), 0);
    f.set_gated(cpu, false).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 16);
    assert!(f.advance_alone(cpu, 1).is_ok());
}

#[test]
fn gating_stops_a_domain_without_stopping_its_tree() {
    let (mut f, _m, cpu, ppu) = nes();
    f.advance_domain(cpu, 100).unwrap();
    f.set_gated(cpu, true).unwrap();
    assert!(f.is_gated(cpu).unwrap());
    assert!(matches!(
        f.advance_domain(cpu, 1),
        Err(ClockError::Gated(_))
    ));

    // The PPU keeps running on the same crystal while the CPU is halted.
    f.advance_domain(ppu, 300).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 100);
    assert_eq!(f.ticks(ppu).unwrap(), 600);

    f.set_gated(cpu, false).unwrap();
    f.advance_domain(cpu, 10).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 110);
}

#[test]
fn locking_an_oscillator_makes_the_relationship_exact() {
    let mut f = ClockForest::new();
    let master = f
        .add_oscillator("master", Rational::new(236_250_000, 11).unwrap())
        .unwrap();
    let cpu = f.add_domain("cpu", master, 1, 12).unwrap();
    let spc_root = f
        .add_oscillator("spc700", Rational::integer(24_576_000))
        .unwrap();
    let spc = f.root_of(spc_root).unwrap();
    let dsp = f.add_domain("dsp", spc_root, 1, 2).unwrap();

    // Loose by default: the two crystals are unrelated.
    assert!(f.convert_ticks(cpu, dsp, 1).is_err());

    // The machine declares a lock, and from then on the ratio is exact by
    // the same construction as any other intra-tree ratio.
    f.lock_oscillator(spc, master, 32, 21).unwrap();
    assert!(!f.is_active(spc).unwrap());
    assert_eq!(f.root_of(dsp).unwrap(), f.root_of(cpu).unwrap());
    let n = f.convert_ticks(cpu, dsp, 21).unwrap();
    assert_eq!(n, 21 * 12 * 16 / 21);
}

#[test]
fn reparenting_rejects_cycles() {
    let (mut f, master, cpu, _ppu) = nes();
    assert!(matches!(
        f.reparent(master, cpu, 1, 1),
        Err(ClockError::Cycle(_))
    ));
    assert!(matches!(
        f.reparent(cpu, cpu, 1, 1),
        Err(ClockError::Cycle(_))
    ));
}

#[test]
fn unknown_handles_are_errors_not_panics() {
    let (f, _m, _c, _p) = nes();
    let bogus = DomainId(99);
    assert_eq!(
        f.ticks(bogus).unwrap_err(),
        ClockError::UnknownDomain(bogus)
    );
    let bogus_osc = OscillatorId(99);
    assert_eq!(
        f.frequency(bogus_osc).unwrap_err(),
        ClockError::UnknownOscillator(bogus_osc)
    );
}

#[test]
fn clock_errors_convert_into_the_crate_error() {
    let e: crate::core::Error = ClockError::LcmUnavailable {
        domains: alloc::vec!["cpu".to_string(), "ppu".to_string()],
    }
    .into();
    let text = alloc::format!("{e}");
    assert!(text.contains("cpu") && text.contains("ppu"));
}

#[test]
fn a_restored_forest_is_identical_not_merely_close() {
    let (mut f, _m, cpu, ppu) = nes();
    f.advance_domain(cpu, 1_234_567).unwrap();
    let osc = f.root_of(cpu).unwrap();
    let saved_units = f.unit_position(osc).unwrap();
    let saved_cpu = f.ticks(cpu).unwrap();
    let saved_ppu = f.ticks(ppu).unwrap();
    let saved_time = f.global_time(osc).unwrap();

    // A fresh forest of the same topology, restored from the counters alone.
    let (mut g, _m2, cpu2, ppu2) = nes();
    let osc2 = g.root_of(cpu2).unwrap();
    g.restore_unit_position(osc2, saved_units).unwrap();
    g.restore_ticks(cpu2, saved_cpu).unwrap();
    g.restore_ticks(ppu2, saved_ppu).unwrap();

    assert_eq!(g.ticks(cpu2).unwrap(), saved_cpu);
    assert_eq!(g.ticks(ppu2).unwrap(), saved_ppu);
    // The timeline is derived, and it comes back exactly — not within a
    // unit, exactly.
    assert_eq!(g.global_time(osc2).unwrap(), saved_time);

    // And it stays exact afterwards: the residual was restored too.
    f.advance_domain(cpu, 99_991).unwrap();
    g.advance_domain(cpu2, 99_991).unwrap();
    assert_eq!(g.global_time(osc2).unwrap(), f.global_time(osc).unwrap());
    assert_eq!(g.ticks(ppu2).unwrap(), f.ticks(ppu).unwrap());
}

/// A restore keeps the *phase* inside a tick, not only the tick count.
///
/// The test the one above is not.
/// [`a_restored_forest_is_identical_not_merely_close`] advances the CPU
/// domain, so the tree lands on a multiple of 12 and every domain is
/// exactly on a tick boundary — the one arrangement in which throwing the
/// phase away is invisible. Advancing the *PPU* instead leaves the CPU four
/// units into a twelve-unit tick, and a restore that anchored the counter
/// at the restored tree position made the next CPU tick arrive twelve units
/// later rather than eight. On `pc-at` that was the VGA adapter one tick
/// behind 200 µs after a snapshot, for the rest of the run.
#[test]
fn a_restore_keeps_the_phase_inside_a_tick() {
    let (mut f, _m, cpu, ppu) = nes();
    f.advance_domain(ppu, 1).unwrap();
    let osc = f.root_of(cpu).unwrap();
    assert_eq!(f.unit_position(osc).unwrap() % 12, 4, "mid-tick, by design");

    let (mut g, _m2, cpu2, ppu2) = nes();
    let osc2 = g.root_of(cpu2).unwrap();
    g.restore_unit_position(osc2, f.unit_position(osc).unwrap())
        .unwrap();
    g.restore_ticks(cpu2, f.ticks(cpu).unwrap()).unwrap();
    g.restore_ticks(ppu2, f.ticks(ppu).unwrap()).unwrap();
    assert_eq!(g.ticks(cpu2).unwrap(), f.ticks(cpu).unwrap());

    // Eight more units carries the CPU over its first tick. The restored
    // forest has to agree, and used not to.
    f.advance_domain(ppu, 2).unwrap();
    g.advance_domain(ppu2, 2).unwrap();
    assert_eq!(f.ticks(cpu).unwrap(), 1, "the original crossed a tick");
    assert_eq!(
        g.ticks(cpu2).unwrap(),
        f.ticks(cpu).unwrap(),
        "the restored forest lost the phase it was part way through"
    );
}

/// A restore keeps the conversion anchor of a tree re-rated since it
/// started, not only its counters.
///
/// The re-rating rescales the tree's units and starts a conversion
/// segment at the instant already reached, which is itself a floor; the
/// instants of the segment are counted from it. A restore from the
/// counters alone counts them from zero instead, and lands up to a unit
/// away — which put a device's event on the other side of a round
/// boundary, and a restored STM32WB one round ahead of the machine it was
/// saved from.
#[test]
fn a_restore_keeps_the_conversion_anchor_of_a_re_rated_tree() {
    // Run, re-rate (2/3 rescales the tree's units), run on.
    let original = |before: u64| {
        let (mut f, _m, cpu, ppu) = nes();
        f.advance_domain(ppu, before).unwrap();
        f.set_rating(cpu, 2, 3).unwrap();
        f.advance_domain(ppu, 1_000_003).unwrap();
        (f, cpu, ppu)
    };
    let restore = |(f, cpu, ppu): &(ClockForest, DomainId, DomainId), anchor: bool| {
        let osc = f.root_of(*cpu).unwrap();
        let (mut g, _m2, cpu2, ppu2) = nes();
        let osc2 = g.root_of(cpu2).unwrap();
        // What a machine's load does first: its devices ask for the
        // ratings the snapshot was taken with.
        g.set_rating(cpu2, 2, 3).unwrap();
        g.restore_unit_position(osc2, f.unit_position(osc).unwrap())
            .unwrap();
        g.restore_ticks(cpu2, f.ticks(*cpu).unwrap()).unwrap();
        g.restore_ticks(ppu2, f.ticks(*ppu).unwrap()).unwrap();
        if anchor {
            let (units, time) = f.conversion_anchor(osc).unwrap();
            g.restore_conversion_anchor(osc2, units, time).unwrap();
        }
        (g, osc2, cpu2, ppu2)
    };
    // A run whose anchor's floor a restore from the counters alone gets
    // wrong: its timeline comes back a unit off.
    let before = (1..2_000)
        .find(|&n| {
            let o = original(n);
            let (g, osc2, _, _) = restore(&o, false);
            g.global_time(osc2).unwrap() != o.0.global_time(o.0.root_of(o.1).unwrap()).unwrap()
        })
        .expect("a re-rated tree that a restore from its counters gets wrong");
    let o = original(before);
    let (mut g, osc2, cpu2, ppu2) = restore(&o, true);
    let (mut f, cpu, ppu) = o;
    let osc = f.root_of(cpu).unwrap();
    assert_ne!(
        f.conversion_anchor(osc).unwrap(),
        (0, 0),
        "re-rated: a segment of its own"
    );
    assert_eq!(
        g.conversion_anchor(osc2).unwrap(),
        f.conversion_anchor(osc).unwrap()
    );
    assert_eq!(g.global_time(osc2).unwrap(), f.global_time(osc).unwrap());
    // A domain that was not re-rated has its phase from the tree (the
    // re-rated one's is `restore_phase`'s: see
    // `a_restore_keeps_the_phase_of_a_re_rated_domain`).
    let next = f.ticks(ppu).unwrap() + 1_001;
    assert_eq!(
        g.global_time_of_tick(ppu2, next).unwrap(),
        f.global_time_of_tick(ppu, next).unwrap()
    );
    // And it stays exact: the residual came back with it.
    let mut rng = Lcg(7);
    for _ in 0..1_000 {
        let n = rng.next() % 4_099;
        f.advance_domain(ppu, n).unwrap();
        g.advance_domain(ppu2, n).unwrap();
        assert_eq!(g.global_time(osc2).unwrap(), f.global_time(osc).unwrap());
        assert_eq!(g.ticks(ppu2).unwrap(), f.ticks(ppu).unwrap());
    }
    let _ = (cpu2, cpu);
    assert!(
        g.restore_conversion_anchor(osc2, u64::MAX, 0).is_err(),
        "an anchor past the tree"
    );
}

#[test]
fn global_time_round_trips_through_ticks() {
    let (mut f, _m, cpu, _p) = nes();
    f.advance_domain(cpu, 1_789_773).unwrap();
    let osc = f.root_of(cpu).unwrap();
    let t = f.global_time(osc).unwrap();
    // About one second of NES CPU time.
    let ns = t.as_nanos();
    assert!((999_000_000..=1_001_000_000).contains(&ns), "{ns}");
    assert_eq!(
        f.units_at_global(osc, t).unwrap(),
        f.unit_position(osc).unwrap()
    );
    assert_eq!(f.global_time_of_tick(cpu, 1_789_773).unwrap(), t);
}

#[test]
fn nanosecond_conversions_are_integer_and_never_overshoot() {
    assert_eq!(GlobalTime::from_nanos(0), GlobalTime::ZERO);
    assert_eq!(
        GlobalTime::from_nanos(1_000_000_000),
        GlobalTime::from_raw(1u128 << 64)
    );
    // Both directions floor, so a round trip can land one nanosecond low and
    // never one high. Rate control only ever needs the "not yet due" side of
    // that, which is why flooring is the right choice in both directions.
    for ns in [1u64, 999, 123_456_789, 4_000_000_000] {
        let back = GlobalTime::from_nanos(ns).as_nanos();
        assert!(back == ns || back == ns - 1, "{ns} -> {back}");
    }
    assert_eq!(GlobalTime::MAX.as_nanos(), u64::MAX);
}

#[test]
fn the_nearest_nanosecond_is_the_one_that_was_asked_for() {
    // What a status line prints. `as_nanos` floors a value `from_nanos`
    // already floored, so `--for 1ms` was reported as `ran to 999999 ns`.
    for ns in [0u64, 1, 999, 1_000_000, 123_456_789, 4_000_000_000] {
        assert_eq!(GlobalTime::from_nanos(ns).as_nanos_nearest(), ns);
    }
    assert_eq!(GlobalTime::from_nanos(1_000_000).as_nanos(), 999_999);
    // A sum of spans is a unit short per addend, and still reads right.
    let ms = GlobalTime::from_nanos(1_000_000);
    let ten = (0..10).fold(GlobalTime::ZERO, |t, _| t.saturating_add(ms));
    assert_eq!(ten.as_nanos(), 9_999_999);
    assert_eq!(ten.as_nanos_nearest(), 10_000_000);
    // Nearest, not up: half a nanosecond short stays where it is.
    let half = GlobalTime::from_raw((1u128 << 64) / 2_000_000_000);
    assert_eq!(GlobalTime::from_raw(half.raw() - 1).as_nanos_nearest(), 0);
    assert_eq!(GlobalTime::from_raw(half.raw() + 1).as_nanos_nearest(), 1);
    assert_eq!(GlobalTime::MAX.as_nanos_nearest(), u64::MAX);
}

// -- the clock-control seam ---------------------------------------------

/// An STM32-shaped tree: one crystal, a system clock under it, a bus clock
/// under that, and two peripheral clocks under *that*.
fn stm32() -> (ClockForest, DomainId, DomainId, DomainId, DomainId) {
    let mut f = ClockForest::new();
    let hse = f
        .add_oscillator("hse", Rational::integer(8_000_000))
        .unwrap();
    // The reset state of an F4: SYSCLK is the 16 MHz internal RC, which a
    // board with one declared crystal writes as `hse * 2`.
    let sys = f.add_domain("sysclk", hse, 2, 1).unwrap();
    let hclk = f.add_domain("hclk", sys, 1, 1).unwrap();
    let pclk1 = f.add_domain("pclk1", hclk, 1, 4).unwrap();
    let pclk2 = f.add_domain("pclk2", hclk, 1, 2).unwrap();
    (f, sys, hclk, pclk1, pclk2)
}

#[test]
fn a_division_of_rationals_is_exact() {
    // The operation a clock controller does on every register write: it
    // knows an output is 168 MHz and that the parent is an 8 MHz can, and
    // what the forest wants is the 21/1 between them.
    let a = Rational::integer(168_000_000);
    let b = Rational::integer(8_000_000);
    assert_eq!(a.checked_div(b).unwrap(), Rational::integer(21));
    // 42 MHz off a 168 MHz parent is a quarter, exactly.
    assert_eq!(
        Rational::integer(42_000_000)
            .checked_div(Rational::integer(168_000_000))
            .unwrap(),
        Rational::new(1, 4).unwrap()
    );
    // The NES master is not an integer and the answer is still exact.
    let master = Rational::new(236_250_000, 11).unwrap();
    assert_eq!(
        master.checked_div(Rational::integer(12)).unwrap(),
        Rational::new(236_250_000, 132).unwrap()
    );
    assert_eq!(a.checked_div(Rational::integer(0)), None);
}

#[test]
fn a_batch_re_rating_is_continuous_in_every_counter() {
    // The rule the seam promises: ticks counted before the change stay
    // counted, at the rate they were counted at, and counting continues at
    // the new one. No tick is lost and none is duplicated.
    let (mut f, sys, hclk, pclk1, pclk2) = stm32();
    // A millisecond at the reset rate: 16 000 SYSCLK ticks.
    f.advance_domain(sys, 16_000).unwrap();
    let before = [
        f.ticks(sys).unwrap(),
        f.ticks(hclk).unwrap(),
        f.ticks(pclk1).unwrap(),
        f.ticks(pclk2).unwrap(),
    ];
    assert_eq!(before, [16_000, 16_000, 4_000, 8_000]);

    // `SystemClock_Config`: the PLL at 168 MHz, HPRE 1, PPRE1 4, PPRE2 2.
    f.set_ratings(&[
        RateRequest {
            domain: sys,
            mul: 21,
            div: 1,
        },
        RateRequest {
            domain: hclk,
            mul: 1,
            div: 1,
        },
        RateRequest {
            domain: pclk1,
            mul: 1,
            div: 4,
        },
        RateRequest {
            domain: pclk2,
            mul: 1,
            div: 2,
        },
    ])
    .unwrap();

    let after = [
        f.ticks(sys).unwrap(),
        f.ticks(hclk).unwrap(),
        f.ticks(pclk1).unwrap(),
        f.ticks(pclk2).unwrap(),
    ];
    assert_eq!(before, after, "a re-rating must not move a tick counter");
    assert_eq!(
        f.domain_frequency(sys).unwrap(),
        Rational::integer(168_000_000)
    );
    assert_eq!(
        f.domain_frequency(pclk1).unwrap(),
        Rational::integer(42_000_000)
    );
    assert_eq!(
        f.domain_frequency(pclk2).unwrap(),
        Rational::integer(84_000_000)
    );

    // And the next millisecond is counted at the new rate, exactly.
    f.advance_domain(sys, 168_000).unwrap();
    assert_eq!(f.ticks(sys).unwrap(), 16_000 + 168_000);
    assert_eq!(f.ticks(pclk1).unwrap(), 4_000 + 42_000);
    assert_eq!(f.ticks(pclk2).unwrap(), 8_000 + 84_000);
    // The intra-tree ratio is exact from the change onwards, not merely
    // close: four PCLK1 ticks per HCLK tick, for ever.
    assert_eq!(f.convert_ticks(hclk, pclk1, 4_000).unwrap(), 1_000);
}

#[test]
fn a_batch_costs_less_lcm_than_the_same_changes_one_at_a_time() {
    // Why `set_ratings` is not a loop. A tree's unit multiplier only ever
    // grows, so every intermediate ratio a sequence passes through is paid
    // for for ever — including ones the machine never actually had.
    let batched = {
        let (mut f, sys, hclk, pclk1, pclk2) = stm32();
        f.set_ratings(&[
            RateRequest {
                domain: sys,
                mul: 21,
                div: 1,
            },
            RateRequest {
                domain: hclk,
                mul: 1,
                div: 1,
            },
            RateRequest {
                domain: pclk1,
                mul: 1,
                div: 4,
            },
            RateRequest {
                domain: pclk2,
                mul: 1,
                div: 2,
            },
        ])
        .unwrap();
        f.unit_rate(f.root_of(sys).unwrap()).unwrap()
    };
    let looped = {
        let (mut f, sys, hclk, pclk1, pclk2) = stm32();
        // Bottom-up, which is the order a register write arrives in as
        // often as not.
        f.set_rating(pclk1, 1, 4).unwrap();
        f.set_rating(pclk2, 1, 2).unwrap();
        f.set_rating(hclk, 1, 1).unwrap();
        f.set_rating(sys, 21, 1).unwrap();
        f.unit_rate(f.root_of(sys).unwrap()).unwrap()
    };
    assert!(
        batched <= looped,
        "batching must never cost more unit rate than looping: {batched} vs {looped}"
    );
}

#[test]
fn a_refused_batch_leaves_the_forest_exactly_as_it_was() {
    let (mut f, sys, hclk, pclk1, _) = stm32();
    f.advance_domain(sys, 1_234).unwrap();
    let before = (
        f.ticks(sys).unwrap(),
        f.ticks(pclk1).unwrap(),
        f.domain_frequency(sys).unwrap(),
        f.unit_position(f.root_of(sys).unwrap()).unwrap(),
    );
    // The second entry is illegal, so none of the batch may land.
    let e = f
        .set_ratings(&[
            RateRequest {
                domain: sys,
                mul: 21,
                div: 1,
            },
            RateRequest {
                domain: hclk,
                mul: 1,
                div: 0,
            },
        ])
        .expect_err("a zero divisor");
    assert!(matches!(e, ClockError::ZeroRate(_)), "{e}");
    assert_eq!(
        (
            f.ticks(sys).unwrap(),
            f.ticks(pclk1).unwrap(),
            f.domain_frequency(sys).unwrap(),
            f.unit_position(f.root_of(sys).unwrap()).unwrap(),
        ),
        before
    );
}

#[test]
fn a_domain_outside_the_change_keeps_its_phase() {
    // A re-rating materializes the counters *in the changed subtree* and
    // leaves everything else alone — including the fraction of a tick a
    // sibling was part-way through, which decides when its next tick falls.
    let mut f = ClockForest::new();
    let root = f
        .add_oscillator("root", Rational::integer(1_000_000))
        .unwrap();
    let a = f.add_domain("a", root, 1, 4).unwrap();
    let b = f.add_domain("b", root, 1, 4).unwrap();
    // Three units in: both `a` and `b` are three quarters through a tick.
    f.advance_units(f.root_of(a).unwrap(), 3).unwrap();
    assert_eq!((f.ticks(a).unwrap(), f.ticks(b).unwrap()), (0, 0));

    f.set_rating(a, 1, 2).unwrap();
    // One more unit: `b` completes the tick it was three quarters through.
    f.advance_units(f.root_of(b).unwrap(), 1).unwrap();
    assert_eq!(
        f.ticks(b).unwrap(),
        1,
        "an untouched domain keeps its phase"
    );
    // `a` restarted on a fresh edge at the change, so its half-rate tick is
    // still two units away.
    assert_eq!(
        f.ticks(a).unwrap(),
        0,
        "a re-rated domain starts a new edge"
    );
}

#[test]
fn a_controller_coalesces_and_orders_what_it_is_asked_for() {
    let (f, sys, hclk, _, _) = stm32();
    let _ = &f;
    let control = ClockControl::new();
    assert!(!control.is_pending());
    assert!(control.take().is_empty());

    // Requested out of order, and `sysclk` twice: the last value wins and
    // the batch comes back in domain order, so what the forest sees does
    // not depend on the order the guest wrote its registers in.
    control.request(hclk, 1, 2);
    control.request(sys, 2, 1);
    control.request(sys, 21, 1);
    assert!(control.is_pending());
    let batch = control.take();
    assert_eq!(
        batch,
        alloc::vec![
            RateRequest {
                domain: sys,
                mul: 21,
                div: 1
            },
            RateRequest {
                domain: hclk,
                mul: 1,
                div: 2
            },
        ]
    );
    assert!(!control.is_pending());
    assert!(control.take().is_empty());

    // A ratio of zero is not a rating, and is dropped rather than queued.
    control.request_ratio(sys, Rational::integer(0));
    assert!(!control.is_pending());
    control.request_ratio(sys, Rational::new(21, 2).unwrap());
    assert_eq!(control.take()[0].ratio(), Rational::new(21, 2).unwrap());

    assert_eq!(control.applied(), 0);
    control.note_applied();
    assert_eq!(control.applied(), 1);
}

/// What `machine::machine`'s `load_clocks` does with what its
/// `save_clocks` wrote, on a forest of the same shape as `f` that may
/// have any history of its own.
fn restore_as_a_machine_does(f: &ClockForest, g: &mut ClockForest) {
    let ratings: Vec<RateRequest> = f
        .domains()
        .filter_map(|id| {
            f.rerating(id).unwrap().map(|(mul, div)| RateRequest {
                domain: id,
                mul,
                div,
            })
        })
        .collect();
    g.restore_ratings(&ratings).unwrap();
    for osc in f.oscillators() {
        g.restore_unit_multiplier(osc, f.unit_multiplier(osc).unwrap())
            .unwrap();
        g.restore_unit_position(osc, f.unit_position(osc).unwrap())
            .unwrap();
    }
    for id in f.domains() {
        g.restore_ticks(id, f.ticks(id).unwrap()).unwrap();
    }
    for id in f.domains() {
        let lead = f.lead(id).unwrap();
        if lead != 0 {
            g.restore_lead(id, lead).unwrap();
        }
        if let Some(phase) = f.phase(id).unwrap() {
            g.restore_phase(id, phase).unwrap();
        }
    }
    for osc in f.oscillators() {
        let (units, time) = f.conversion_anchor(osc).unwrap();
        g.restore_conversion_anchor(osc, units, time).unwrap();
    }
}

/// Two forests that are in the same state go on in the same state.
fn assert_they_run_alike(f: &mut ClockForest, g: &mut ClockForest, drive: DomainId) {
    let osc = f.root_of(drive).unwrap();
    let ids: Vec<DomainId> = f.domains().collect();
    let mut rng = Lcg(11);
    for step in 0..2_000 {
        let n = rng.next() % 97;
        f.advance_domain(drive, n).unwrap();
        g.advance_domain(drive, n).unwrap();
        assert_eq!(
            g.unit_position(osc).unwrap(),
            f.unit_position(osc).unwrap(),
            "step {step}"
        );
        assert_eq!(g.global_time(osc).unwrap(), f.global_time(osc).unwrap());
        for id in &ids {
            assert_eq!(g.ticks(*id).unwrap(), f.ticks(*id).unwrap(), "step {step}");
            let next = f.ticks(*id).unwrap() + 3;
            assert_eq!(
                g.global_time_of_tick(*id, next).unwrap(),
                f.global_time_of_tick(*id, next).unwrap(),
                "step {step}: when the next ticks fall"
            );
        }
    }
}

/// A tree's unit is the least common multiple of every ratio it has
/// **had**, so one that was re-rated and put back counts in a finer unit
/// than one freshly built — and its unit position is a count of that
/// unit. The `rp2350a` after a watchdog reboot is this: clk_sys back on
/// the ring oscillator, the unit still the one 150 MHz needed. A restore
/// that took the position and not the unit read it as an instant 25
/// times later and ran on at a different rate against the timeline, from
/// a snapshot whose bytes and hash were the saved machine's.
#[test]
fn a_restore_keeps_the_unit_of_a_tree_re_rated_and_put_back() {
    let (mut f, _m, cpu, ppu) = nes();
    let osc = f.root_of(cpu).unwrap();
    f.advance_domain(ppu, 1_001).unwrap();
    f.set_rating(cpu, 25, 7).unwrap();
    f.advance_domain(ppu, 1_003).unwrap();
    f.set_rating(cpu, 1, 12).unwrap();
    f.advance_domain(ppu, 1_007).unwrap();
    assert_eq!(f.rerating(cpu).unwrap(), None, "the declared rating again");
    assert_eq!(f.unit_multiplier(osc).unwrap(), 25);
    assert_eq!(
        f.canonical_unit_multiplier(osc).unwrap(),
        1,
        "which alone would not need the finer unit"
    );

    // What a restore without the multiplier did: the same numbers, read
    // in the fresh forest's unit.
    let (mut wrong, _m, _c, ppu_w) = nes();
    wrong
        .restore_unit_position(osc, f.unit_position(osc).unwrap())
        .unwrap();
    for id in f.domains() {
        wrong.restore_ticks(id, f.ticks(id).unwrap()).unwrap();
    }
    assert_eq!(
        wrong.unit_position(osc).unwrap(),
        f.unit_position(osc).unwrap()
    );
    assert_eq!(wrong.ticks(ppu_w).unwrap(), f.ticks(ppu).unwrap());
    assert_ne!(
        wrong.global_time(osc).unwrap(),
        f.global_time(osc).unwrap(),
        "identical counters, a different instant"
    );

    let (mut g, _m, _c, _p) = nes();
    restore_as_a_machine_does(&f, &mut g);
    assert_eq!(g.unit_rate(osc).unwrap(), f.unit_rate(osc).unwrap());
    assert_eq!(g.global_time(osc).unwrap(), f.global_time(osc).unwrap());
    assert_they_run_alike(&mut f, &mut g, ppu);

    // And the other way about: a forest that has been through all that
    // restores a freshly built one's state, coarser unit and all.
    let (mut fresh, _m, _c, _p) = nes();
    fresh.advance_domain(ppu, 77).unwrap();
    restore_as_a_machine_does(&fresh, &mut f);
    assert_eq!(f.unit_multiplier(osc).unwrap(), 1);
    assert_they_run_alike(&mut fresh, &mut f, ppu);
}

/// A re-rated domain starts its first tick where the tree stood when the
/// change was applied, so its phase is not its position modulo its tick
/// and [`ClockForest::restore_ticks`] cannot recover it. Left out, the
/// domain's every later tick fell up to one tick away from where the
/// saved machine had it.
#[test]
fn a_restore_keeps_the_phase_of_a_re_rated_domain() {
    let (mut f, _m, cpu, ppu) = nes();
    assert_eq!(f.phase(cpu).unwrap(), None);
    f.advance_domain(ppu, 2).unwrap();
    assert_eq!(
        f.phase(cpu).unwrap(),
        None,
        "mid-tick, but where its position says"
    );
    // Eight units into a twelve-unit tick, the CPU becomes a divide by
    // 16: its ticks are now counted from unit 8.
    f.set_rating(cpu, 1, 16).unwrap();
    f.advance_domain(ppu, 5).unwrap();
    let osc = f.root_of(cpu).unwrap();
    assert_eq!(f.unit_position(osc).unwrap(), 28);
    assert_eq!(f.phase(cpu).unwrap(), Some(4), "(28 - 8) % 16, not 28 % 16");
    assert_eq!(f.phase(ppu).unwrap(), None);
    assert_eq!(f.rerating(cpu).unwrap(), Some((1, 16)));

    // From the counters alone the CPU's next tick is 4 units away; it
    // is 12.
    let (mut wrong, _m, cpu_w, ppu_w) = nes();
    wrong.set_rating(cpu_w, 1, 16).unwrap();
    wrong.restore_unit_position(osc, 28).unwrap();
    wrong.restore_ticks(cpu_w, f.ticks(cpu).unwrap()).unwrap();
    wrong.restore_ticks(ppu_w, f.ticks(ppu).unwrap()).unwrap();
    let next = f.ticks(cpu).unwrap() + 1;
    assert_ne!(
        wrong.global_time_of_tick(cpu_w, next).unwrap(),
        f.global_time_of_tick(cpu, next).unwrap()
    );

    let (mut g, _m, _c, _p) = nes();
    restore_as_a_machine_does(&f, &mut g);
    assert_eq!(g.phase(cpu).unwrap(), Some(4));
    assert_eq!(g.ticks(cpu).unwrap(), f.ticks(cpu).unwrap());
    assert_they_run_alike(&mut f, &mut g, ppu);

    assert!(g.restore_phase(cpu, 16).is_err(), "not inside one tick");
}

/// A rating is kept by the forest and asked for by a device, and a
/// device that has stopped asking leaves it in no register: a restore
/// sets every rating, the ones a snapshot names and — to the declared
/// one — every one it does not.
#[test]
fn a_restore_sets_every_rating_including_the_ones_nobody_asks_for() {
    let (mut f, _m, cpu, ppu) = nes();
    let osc = f.root_of(cpu).unwrap();
    f.advance_domain(ppu, 500).unwrap();
    f.set_rating(ppu, 3, 5).unwrap();
    f.advance_domain(ppu, 500).unwrap();

    // Into a forest whose *other* domain was left re-rated by its own
    // past, as a machine rewound to before the change is.
    let (mut g, _m, _c, _p) = nes();
    g.advance_domain(ppu, 9).unwrap();
    g.set_rating(cpu, 7, 9).unwrap();
    g.advance_domain(ppu, 9).unwrap();
    restore_as_a_machine_does(&f, &mut g);
    assert_eq!(g.rerating(cpu).unwrap(), None, "back to the declared 1/12");
    assert_eq!(g.rerating(ppu).unwrap(), Some((3, 5)));
    assert_eq!(g.unit_multiplier(osc).unwrap(), 3, "and off the 7 it had");
    assert_they_run_alike(&mut f, &mut g, ppu);

    let before = g.clone();
    assert!(
        g.restore_ratings(&[RateRequest {
            domain: cpu,
            mul: 0,
            div: 1
        }])
        .is_err()
    );
    let master = g.domains().next().unwrap();
    assert!(
        g.restore_ratings(&[RateRequest {
            domain: master,
            mul: 1,
            div: 2
        }])
        .is_err(),
        "a root has no rating"
    );
    assert_eq!(g.ticks(ppu).unwrap(), before.ticks(ppu).unwrap());
    assert_eq!(g.rerating(ppu).unwrap(), Some((3, 5)), "refused whole");

    // A multiplier some ratio does not divide is another tree's.
    assert!(g.restore_unit_multiplier(osc, 2).is_err());
    assert!(g.restore_unit_multiplier(osc, 0).is_err());
    assert_eq!(g.unit_multiplier(osc).unwrap(), 3);
    g.restore_unit_multiplier(osc, 6).unwrap();
    assert_eq!(g.unit_multiplier(osc).unwrap(), 6);
}

/// `ClockControl` stays `UnwindSafe` and, over the std-backed locks,
/// `RefUnwindSafe` with a turn-ending callback in it: the split crates are
/// released under semver, and losing an auto trait is a breaking change there.
/// (Over the `single` backend its `Mutex` is a bare `UnsafeCell`, which was
/// never `RefUnwindSafe`.)
#[test]
fn clock_control_keeps_its_auto_traits() {
    fn unwind_safe<T: Send + Sync + ::core::panic::UnwindSafe>() {}
    unwind_safe::<ClockControl>();
    #[cfg(all(
        feature = "std",
        any(not(target_family = "wasm"), feature = "wasm-threads")
    ))]
    {
        fn ref_unwind_safe<T: ::core::panic::RefUnwindSafe>() {}
        ref_unwind_safe::<ClockControl>();
    }
}
