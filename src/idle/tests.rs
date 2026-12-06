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
