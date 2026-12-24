use super::*;
use crate::exec::{Exit, ExitMask, ExitReason, ExitingCore, Run};
use crate::sched::{Budget, Consumed};
use alloc::vec;

const LOAD: MemAccessKind = MemAccessKind::Load;
const STORE: MemAccessKind = MemAccessKind::Store;

fn armed(set: &WatchSet, kind: MemAccessKind) -> Vec<(u64, u64)> {
    set.ranges(kind).map(|r| (*r.start(), *r.end())).collect()
}

#[test]
fn an_empty_set_covers_nothing_and_says_so() {
    let set = WatchSet::new();
    assert!(set.is_empty());
    assert!(set.kinds().is_empty());
    assert!(!set.hits(STORE, 0, u64::MAX));
    assert!(!set.hits(LOAD, 0x1000, 8));
    assert_eq!(set, WatchSet::default());
}

#[test]
fn an_access_is_covered_when_any_byte_of_it_is_armed() {
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x1000..0x1010);
    // Wholly inside, straddling each end, and just outside each end.
    assert!(set.hits(STORE, 0x1004, 4));
    assert!(set.hits(STORE, 0x0ffd, 4));
    assert!(set.hits(STORE, 0x100f, 32));
    assert!(!set.hits(STORE, 0x0ffc, 4));
    assert!(!set.hits(STORE, 0x1010, 4));
    // A wide access that swallows the whole range.
    assert!(set.hits(STORE, 0x0ff0, 0x100));
    // Nothing is zero bytes wide.
    assert!(!set.hits(STORE, 0x1004, 0));
}

#[test]
fn loads_and_stores_are_armed_separately() {
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x1000..0x2000);
    assert_eq!(set.kinds(), AccessKinds::STORE);
    assert!(!set.hits(LOAD, 0x1800, 1));

    set.watch(AccessKinds::LOAD, 0x8000..=0x8003);
    assert_eq!(set.kinds(), AccessKinds::ALL);
    assert!(set.hits(LOAD, 0x8003, 1));
    assert!(!set.hits(STORE, 0x8003, 1));

    set.watch(AccessKinds::ALL, 0x9000..0x9001);
    assert!(set.hits(LOAD, 0x9000, 1) && set.hits(STORE, 0x9000, 1));
}

#[test]
fn every_range_form_arms_what_it_says() {
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x10..0x10);
    #[allow(clippy::reversed_empty_ranges)]
    set.watch(AccessKinds::STORE, 0x20..0x10);
    set.watch(AccessKinds::STORE, ..0);
    assert!(set.is_empty(), "an empty range arms nothing");

    set.watch(AccessKinds::STORE, ..=0xf);
    set.watch(AccessKinds::STORE, 0xffff_ffff_ffff_fff0..);
    assert_eq!(
        armed(&set, STORE),
        vec![(0, 0xf), (0xffff_ffff_ffff_fff0, u64::MAX)]
    );
    assert!(set.hits(STORE, u64::MAX, 1));

    let all = WatchSet::everything(AccessKinds::LOAD);
    assert_eq!(armed(&all, LOAD), vec![(0, u64::MAX)]);
    assert!(armed(&all, STORE).is_empty());
}

#[test]
fn an_access_off_the_top_of_the_address_space_continues_at_zero() {
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x2..0x4);
    assert!(set.hits(STORE, u64::MAX - 1, 8), "bytes 2 and 3 are armed");
    assert!(!set.hits(STORE, u64::MAX - 1, 4), "it ends at byte 1");

    let mut top = WatchSet::new();
    top.watch(AccessKinds::STORE, u64::MAX..);
    assert!(top.hits(STORE, u64::MAX - 1, 8));
    assert!(!top.hits(STORE, 0, 8));
}

#[test]
fn overlapping_and_touching_ranges_merge() {
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x300..0x400);
    set.watch(AccessKinds::STORE, 0x100..0x200);
    set.watch(AccessKinds::STORE, 0x500..0x600);
    assert_eq!(
        armed(&set, STORE),
        vec![(0x100, 0x1ff), (0x300, 0x3ff), (0x500, 0x5ff)]
    );
    // Touching on the left, overlapping on the right.
    set.watch(AccessKinds::STORE, 0x200..0x350);
    assert_eq!(armed(&set, STORE), vec![(0x100, 0x3ff), (0x500, 0x5ff)]);
    // Arming what is armed changes nothing.
    set.watch(AccessKinds::STORE, 0x180..0x280);
    assert_eq!(armed(&set, STORE), vec![(0x100, 0x3ff), (0x500, 0x5ff)]);
    // One range over the lot, to both ends of the space.
    set.watch(AccessKinds::STORE, ..);
    assert_eq!(armed(&set, STORE), vec![(0, u64::MAX)]);
    set.watch(AccessKinds::STORE, 0..=0);
    set.watch(AccessKinds::STORE, u64::MAX..);
    assert_eq!(armed(&set, STORE), vec![(0, u64::MAX)]);
}

#[test]
fn disarming_cuts_exactly_the_addresses_named() {
    let mut set = WatchSet::new();
    set.watch(AccessKinds::ALL, 0x100..0x200);
    set.watch(AccessKinds::ALL, 0x300..0x400);

    // The middle of one range: both ends stay, and only for that kind.
    set.unwatch(AccessKinds::STORE, 0x140..0x180);
    assert_eq!(
        armed(&set, STORE),
        vec![(0x100, 0x13f), (0x180, 0x1ff), (0x300, 0x3ff)]
    );
    assert_eq!(armed(&set, LOAD), vec![(0x100, 0x1ff), (0x300, 0x3ff)]);

    // Across a gap, taking a whole range and part of another.
    set.unwatch(AccessKinds::STORE, 0x130..0x380);
    assert_eq!(armed(&set, STORE), vec![(0x100, 0x12f), (0x380, 0x3ff)]);

    // Where nothing is armed, and an empty range: no change.
    set.unwatch(AccessKinds::STORE, 0x200..0x300);
    set.unwatch(AccessKinds::STORE, 0x110..0x110);
    assert_eq!(armed(&set, STORE), vec![(0x100, 0x12f), (0x380, 0x3ff)]);

    set.unwatch(AccessKinds::STORE, ..);
    assert_eq!(set.kinds(), AccessKinds::LOAD);
    set.clear();
    assert!(set.is_empty());
}

/// The set against a bitmap of a small address space, over a few thousand
/// arm and disarm operations from a fixed generator.
#[test]
fn the_set_agrees_with_a_bitmap() {
    const SPACE: u64 = 96;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |below: u64| {
        // xorshift64: a fixed sequence, so a failure reproduces.
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % below
    };
    let mut set = WatchSet::new();
    let mut model = [false; SPACE as usize];
    for _ in 0..4000 {
        let first = next(SPACE);
        let len = next(12);
        let arm = next(3) != 0;
        let end = (first + len).min(SPACE);
        if arm {
            set.watch(AccessKinds::STORE, first..end);
        } else {
            set.unwatch(AccessKinds::STORE, first..end);
        }
        for at in first..end {
            model[at as usize] = arm;
        }

        let ranges = armed(&set, STORE);
        for pair in ranges.windows(2) {
            assert!(pair[0].1 + 1 < pair[1].0, "sorted, disjoint, merged");
        }
        let mut seen = [false; SPACE as usize];
        for &(a, b) in &ranges {
            assert!(a <= b);
            for at in a..=b {
                seen[at as usize] = true;
            }
        }
        assert_eq!(seen, model);

        let (at, width) = (next(SPACE), 1 + next(8));
        let expect = (at..(at + width).min(SPACE)).any(|b| model[b as usize]);
        assert_eq!(set.hits(STORE, at, width), expect);
        assert!(!set.hits(LOAD, at, width));
    }
}

#[test]
fn a_record_keeps_its_bytes_in_memory_order() {
    let wide: Vec<u8> = (1..=32).collect();
    let access = MemAccess::new(STORE, 0x40_1000, 0x7fff_0000, &wide);
    assert_eq!(access.kind(), STORE);
    assert!(access.is_store());
    assert_eq!(access.pc(), 0x40_1000);
    assert_eq!(access.address(), 0x7fff_0000);
    assert_eq!(access.width(), 32);
    assert_eq!(access.bytes(), &wide[..]);
    assert_eq!(access.physical(), None);
    assert_eq!(access.value(), None);
    assert_eq!(access.value_wide(), None);

    let sixteen = MemAccess::new(LOAD, 0, 0, &wide[..16]);
    assert_eq!(sixteen.value(), None);
    assert_eq!(
        sixteen.value_wide(),
        Some(0x100f_0e0d_0c0b_0a09_0807_0605_0403_0201)
    );
    assert!(!sixteen.is_store());
}

#[test]
fn a_scalar_record_is_the_low_bytes_least_significant_first() {
    let access = MemAccess::scalar(STORE, 0x1000, 0x2000, 2, 0xdead_beef_1234_5678);
    assert_eq!(access.width(), 2);
    assert_eq!(access.bytes(), &[0x78, 0x56]);
    assert_eq!(access.value(), Some(0x5678));
    assert_eq!(access.value_wide(), Some(0x5678));

    let full = MemAccess::scalar(LOAD, 0, 0, 8, 0x0102_0304_0506_0708);
    assert_eq!(full.bytes(), &[8, 7, 6, 5, 4, 3, 2, 1]);
    assert_eq!(full.value(), Some(0x0102_0304_0506_0708));

    // The same access, however the core came by the bytes.
    assert_eq!(access, MemAccess::new(STORE, 0x1000, 0x2000, &[0x78, 0x56]));
    // A same-value store of a different width is a different record.
    assert_ne!(
        MemAccess::scalar(STORE, 0, 0, 1, 0),
        MemAccess::scalar(STORE, 0, 0, 2, 0)
    );
}

#[test]
fn a_record_says_its_physical_address_only_when_told() {
    let access = MemAccess::scalar(STORE, 0, 0xffff_8000_0000_1000, 4, 1);
    assert_eq!(access.physical(), None);
    let access = access.with_physical(0x1000);
    assert_eq!(access.physical(), Some(0x1000));
    assert_eq!(access.address(), 0xffff_8000_0000_1000);

    let text = alloc::format!("{access:?}");
    assert!(text.contains("address: 0xffff800000001000"), "{text}");
    assert!(text.contains("physical: 0x1000"), "{text}");
    assert!(text.contains("[01, 00, 00, 00]"), "{text}");
}

#[test]
fn kinds_combine_and_convert() {
    assert_eq!(AccessKinds::LOAD | AccessKinds::STORE, AccessKinds::ALL);
    assert_eq!(AccessKinds::default(), AccessKinds::NONE);
    assert!(AccessKinds::ALL.contains(AccessKinds::STORE));
    assert!(!AccessKinds::LOAD.contains(AccessKinds::STORE));
    assert!(AccessKinds::NONE.contains(AccessKinds::NONE));
    assert!(AccessKinds::STORE.has(STORE) && !AccessKinds::STORE.has(LOAD));
    assert_eq!(AccessKinds::from(LOAD), AccessKinds::LOAD);
    assert_eq!(LOAD.access(), Access::Read);
    assert_eq!(STORE.access(), Access::Write);
    assert!(STORE.access().is_write());
}

#[test]
fn a_verdict_stops_if_either_does() {
    assert_eq!(Verdict::default(), Verdict::Continue);
    assert!(Verdict::Continue.or(Verdict::Stop).is_stop());
    assert!(Verdict::Stop.or(Verdict::Continue).is_stop());
    assert!(!Verdict::Continue.or(Verdict::Continue).is_stop());
}

/// Stops on a store of one particular value: a debugger's conditional
/// watchpoint, in four lines.
#[derive(Debug)]
struct StopOn(u64);

impl AccessObserver for StopOn {
    fn access(&self, access: &MemAccess) -> Verdict {
        if access.value() == Some(self.0) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

#[test]
fn a_watch_shows_its_observer_only_what_its_set_covers() {
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x1000..0x1008);
    let watch = AccessWatch::new(set, log.clone());

    let inside = MemAccess::scalar(STORE, 0x10, 0x1004, 4, 7);
    let same_value_again = MemAccess::scalar(STORE, 0x14, 0x1004, 4, 7);
    let outside = MemAccess::scalar(STORE, 0x18, 0x1008, 4, 7);
    let a_load = MemAccess::scalar(LOAD, 0x1c, 0x1004, 4, 7);
    for access in [&inside, &same_value_again, &outside, &a_load] {
        assert_eq!(watch.report(access), Verdict::Continue);
    }
    assert!(watch.wants(STORE, 0x1007, 1));
    assert!(!watch.wants(STORE, 0x1008, 1));
    assert!(!watch.wants(LOAD, 0x1004, 4));

    // In order, and a store of the value already there is still a store.
    assert_eq!(log.len(), 2);
    assert_eq!(log.snapshot(), vec![inside, same_value_again]);
    assert_eq!(log.take(), vec![inside, same_value_again]);
    assert!(log.is_empty());

    // `report_wanted` is for a core that already asked.
    assert_eq!(watch.report_wanted(&outside), Verdict::Continue);
    assert_eq!(log.take(), vec![outside]);
}

#[test]
fn a_watch_hands_back_its_observers_verdict() {
    let watch = AccessWatch::everything(AccessKinds::STORE, Arc::new(StopOn(0xdead)));
    assert_eq!(
        watch.report(&MemAccess::scalar(STORE, 0, 0x10, 2, 0xbeef)),
        Verdict::Continue
    );
    assert_eq!(
        watch.report(&MemAccess::scalar(STORE, 0, 0x10, 2, 0xdead)),
        Verdict::Stop
    );
    // Not armed for loads, so the observer is never asked.
    assert_eq!(
        watch.report(&MemAccess::scalar(LOAD, 0, 0x10, 2, 0xdead)),
        Verdict::Continue
    );
}

#[test]
fn re_arming_keeps_the_observer() {
    let log = Arc::new(AccessLog::new());
    let watch = AccessWatch::everything(AccessKinds::ALL, log.clone());
    let narrowed = watch.with_set(WatchSet::new());
    assert!(narrowed.set().is_empty());
    assert!(!watch.set().is_empty());
    assert!(Arc::ptr_eq(watch.observer(), narrowed.observer()));

    let access = MemAccess::scalar(LOAD, 0, 0, 1, 0);
    assert_eq!(narrowed.report(&access), Verdict::Continue);
    assert!(log.is_empty());
    let _ = watch.clone().report(&access);
    assert_eq!(log.len(), 1);
}

/// A core written before this module existed: the seven required methods and
/// nothing else.
#[derive(Debug)]
struct Unaware;

impl ExitingCore for Unaware {
    fn exit_mask(&self) -> ExitMask {
        ExitMask::NONE
    }
    fn set_exit_mask(&self, _: ExitMask) {}
    fn run_to_exit(&self, _: Budget) -> Run {
        Run::completed(Consumed::new(0))
    }
    fn pc(&self) -> u64 {
        0
    }
    fn set_pc(&self, _: u64) {}
    fn sp(&self) -> u64 {
        0
    }
    fn set_sp(&self, _: u64) {}
}

#[test]
fn a_core_that_knows_nothing_of_this_refuses_a_watch() {
    let core: &dyn ExitingCore = &Unaware;
    assert_eq!(core.observable_accesses(), AccessKinds::NONE);
    assert!(core.access_watch().is_none());

    let log = Arc::new(AccessLog::new());
    assert!(!core.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::STORE,
        log.clone()
    ))));
    assert!(core.access_watch().is_none());
    // Nothing to honour is honoured.
    assert!(core.set_access_watch(None));
    assert!(core.set_access_watch(Some(AccessWatch::new(WatchSet::new(), log))));
}

/// A core that does implement it, the way the module docs tell one to: ask
/// the set, report after the store, stop once the instruction is complete.
#[derive(Debug, Default)]
struct Scripted {
    watch: Mutex<Option<AccessWatch>>,
    pc: Mutex<u64>,
    memory: Mutex<alloc::collections::BTreeMap<u64, u8>>,
}

impl Scripted {
    /// One instruction at the current `pc`, four bytes long, that stores
    /// `value` to `address` — or faults there and stores nothing.
    fn step(&self, address: u64, value: u16, faults: bool) -> Option<Exit> {
        let pc = *self.pc.lock();
        if faults {
            return Some(Exit::new(ExitReason::FAULT, pc, 4).with_access(address, Access::Write));
        }
        for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
            self.memory.lock().insert(address + i as u64, byte);
        }
        let watch = self.watch.lock().clone();
        let mut stop = None;
        if let Some(watch) = watch
            && watch.wants(MemAccessKind::Store, address, 2)
        {
            let access = MemAccess::scalar(MemAccessKind::Store, pc, address, 2, value.into());
            if watch.report_wanted(&access).is_stop() {
                stop = Some(
                    Exit::new(ExitReason::WATCH, pc, 4)
                        .with_access(address, access.kind().access())
                        .with_detail(access.width().into()),
                );
            }
        }
        *self.pc.lock() = pc + 4;
        stop
    }
}

impl ExitingCore for Scripted {
    fn exit_mask(&self) -> ExitMask {
        ExitMask::NONE
    }
    fn set_exit_mask(&self, _: ExitMask) {}
    fn run_to_exit(&self, _: Budget) -> Run {
        Run::completed(Consumed::new(0))
    }
    fn pc(&self) -> u64 {
        *self.pc.lock()
    }
    fn set_pc(&self, pc: u64) {
        *self.pc.lock() = pc;
    }
    fn sp(&self) -> u64 {
        0
    }
    fn set_sp(&self, _: u64) {}

    fn observable_accesses(&self) -> AccessKinds {
        AccessKinds::STORE
    }
    fn set_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        let watch = watch.filter(|watch| !watch.set().is_empty());
        if let Some(watch) = &watch
            && !self.observable_accesses().contains(watch.set().kinds())
        {
            return false;
        }
        *self.watch.lock() = watch;
        true
    }
    fn access_watch(&self) -> Option<AccessWatch> {
        self.watch.lock().clone()
    }
}

#[test]
fn a_core_reports_stores_that_happened_and_none_that_faulted() {
    let core = Scripted::default();
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x2000..0x2010);
    assert!(core.set_access_watch(Some(AccessWatch::new(set, log.clone()))));
    assert!(core.access_watch().is_some());

    core.set_pc(0x400);
    assert_eq!(core.step(0x2000, 0x1111, false), None);
    assert_eq!(core.step(0x3000, 0x2222, false), None, "not armed");
    let fault = core.step(0x2002, 0x3333, true).expect("it faults");
    assert_eq!(fault.reason, ExitReason::FAULT);
    assert_eq!(core.step(0x2002, 0x3333, false), None, "restarted");
    assert_eq!(core.step(0x200f, 0x4444, false), None, "one byte inside");

    assert_eq!(
        log.take(),
        vec![
            MemAccess::scalar(STORE, 0x400, 0x2000, 2, 0x1111),
            MemAccess::scalar(STORE, 0x408, 0x2002, 2, 0x3333),
            MemAccess::scalar(STORE, 0x40c, 0x200f, 2, 0x4444),
        ]
    );

    // This core cannot see loads, and says so instead of reporting nothing.
    assert!(!core.set_access_watch(Some(AccessWatch::everything(AccessKinds::ALL, log.clone()))));
    // Refused means unchanged.
    assert_eq!(core.step(0x2004, 0x5555, false), None);
    assert_eq!(log.len(), 1);

    assert!(core.set_access_watch(None));
    assert!(core.access_watch().is_none());
    assert_eq!(core.step(0x2006, 0x6666, false), None);
    assert_eq!(log.len(), 1, "detached");
}

#[test]
fn a_stop_is_a_watch_exit_after_the_instruction() {
    let core = Scripted::default();
    assert!(core.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::STORE,
        Arc::new(StopOn(0xbeef)),
    ))));
    core.set_pc(0x1000);
    assert_eq!(core.step(0x80, 0x1234, false), None);
    let exit = core.step(0x80, 0xbeef, false).expect("the observer stops");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!((exit.pc, exit.len), (0x1004, 4));
    assert_eq!((exit.address, exit.access), (0x80, Access::Write));
    assert_eq!(exit.detail, 2);
    // The store happened and the core is past the instruction.
    assert_eq!(core.memory.lock().get(&0x80), Some(&0xef));
    assert_eq!(core.pc(), 0x1008);
}

#[test]
fn the_watch_reason_is_named_and_needs_no_mask_bit() {
    assert_eq!(ExitReason::WATCH.name(), Some("watch"));
    assert_eq!(alloc::format!("{}", ExitReason::WATCH), "watch");
    assert_ne!(ExitReason::WATCH, ExitReason::INTERNAL);
    assert!(!ExitMask::USER.contains(ExitReason::WATCH));
}

#[test]
fn everything_here_crosses_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<AccessWatch>();
    shared::<AccessLog>();
    shared::<WatchSet>();
    shared::<MemAccess>();
}

// -----------------------------------------------------------------
// stopping before an access
// -----------------------------------------------------------------

#[test]
fn a_pending_access_says_what_the_record_will_and_a_load_has_no_bytes() {
    let store = PendingAccess::store_scalar(0x400, 0x2000, 2, 0xbeef).with_physical(0x9000);
    assert_eq!(store.kind(), STORE);
    assert!(store.is_store() && store.can_refuse());
    assert_eq!(
        (store.pc(), store.address(), store.width()),
        (0x400, 0x2000, 2)
    );
    assert_eq!(store.physical(), Some(0x9000));
    assert_eq!(store.bytes(), Some(&[0xef, 0xbe][..]));
    assert_eq!(store.value(), Some(0xbeef));
    assert_eq!(
        store,
        PendingAccess::store(0x400, 0x2000, &[0xef, 0xbe]).with_physical(0x9000)
    );
    // Made, it is the record a core would have built anyway.
    let record = MemAccess::scalar(STORE, 0x400, 0x2000, 2, 0xbeef).with_physical(0x9000);
    assert_eq!(store.made(&[]), record);
    assert_eq!(PendingAccess::of(&record), store);

    let load = PendingAccess::load(0x404, 0x3000, 4);
    assert_eq!(load.kind(), LOAD);
    assert_eq!(load.width(), 4);
    assert_eq!(load.bytes(), None);
    assert_eq!(load.value(), None);
    assert_eq!(load.physical(), None);
    let loaded = load.with_physical(0x7000).made(&[1, 2, 3, 4]);
    assert_eq!(
        loaded,
        MemAccess::new(LOAD, 0x404, 0x3000, &[1, 2, 3, 4]).with_physical(0x7000)
    );
    // The bytes a record loaded are not something a pending load has.
    assert_eq!(PendingAccess::of(&loaded), load.with_physical(0x7000));

    // A frame push is offered, and says it will happen regardless.
    let frame = store.unrefusable();
    assert!(!frame.can_refuse());
    assert_ne!(frame, store);
    let text = alloc::format!("{load:?} {frame:?}");
    assert!(
        text.contains("address: 0x3000") && text.contains("width: 4"),
        "{text}"
    );
    assert!(
        text.contains("[ef, be]") && text.contains("can_refuse: false"),
        "{text}"
    );
}

#[test]
fn a_watch_has_two_sets_and_a_new_one_offers_nothing() {
    let log = Arc::new(AccessLog::new());
    let plain = AccessWatch::everything(AccessKinds::STORE, log.clone());
    assert!(plain.before_set().is_empty());
    assert!(!plain.wants_before(STORE, 0x10, 1));
    let store = PendingAccess::store_scalar(0, 0x10, 1, 1);
    assert_eq!(
        plain.offer(&store),
        Verdict::Continue,
        "not covered, not asked"
    );

    let mut before = WatchSet::new();
    before.watch(AccessKinds::LOAD, 0x100..0x200);
    let both = plain.with_before_set(before.clone());
    assert_eq!(both.before_set(), &before);
    assert_eq!(both.set(), plain.set());
    assert!(Arc::ptr_eq(both.observer(), plain.observer()));
    assert!(both.wants_before(LOAD, 0x1ff, 4) && !both.wants_before(STORE, 0x100, 4));
    // The default `before` refuses whatever the before-set covers.
    assert_eq!(both.offer(&PendingAccess::load(0, 0x100, 4)), Verdict::Stop);
    assert_eq!(
        both.offer(&PendingAccess::load(0, 0x200, 4)),
        Verdict::Continue
    );
    assert_eq!(both.offer(&store), Verdict::Continue);
    assert_eq!(
        both.offer_wanted(&store),
        Verdict::Stop,
        "the core already asked"
    );
    // Refusing is not logging: the log holds what happened.
    assert!(log.is_empty());

    // Re-arming one set keeps the other.
    let rearmed = both.with_set(WatchSet::new());
    assert_eq!(rearmed.before_set(), &before);
    assert!(rearmed.set().is_empty() && !rearmed.is_empty());
    assert!(rearmed.with_before_set(WatchSet::new()).is_empty());
    assert!(!plain.is_empty());
}

#[test]
fn the_two_watch_exits_are_told_apart_by_reason() {
    assert_eq!(ExitReason::WATCH_BEFORE.name(), Some("watch-before"));
    assert_ne!(ExitReason::WATCH_BEFORE, ExitReason::WATCH);
    assert!(ExitReason::WATCH.is_access_stop() && ExitReason::WATCH_BEFORE.is_access_stop());
    assert!(!ExitReason::FAULT.is_access_stop() && !ExitReason::NONE.is_access_stop());
    assert!(!ExitMask::USER.contains(ExitReason::WATCH_BEFORE));
    // The core is left on the instruction.
    assert_eq!(
        Exit::new(ExitReason::WATCH_BEFORE, 0x1000, 4).resume_pc(),
        0x1000
    );
}

#[test]
fn a_core_that_cannot_refuse_says_so_and_has_no_pass() {
    let core: &dyn ExitingCore = &Unaware;
    assert_eq!(core.refusable_accesses(), AccessKinds::NONE);
    assert!(!core.set_access_pass(true));
    assert!(core.set_access_pass(false));
    assert!(!core.access_pass());
    // A watch that only has a before-set is not an empty watch.
    let before = AccessWatch::new(WatchSet::new(), Arc::new(AccessLog::new()))
        .with_before_set(WatchSet::everything(AccessKinds::STORE));
    assert!(!core.set_access_watch(Some(before)));
}

/// One thing an instruction of [`Reference`] does to memory.
#[derive(Debug, Clone, Copy)]
enum Op {
    Load(u64),
    Store(u64, u16),
}

const INSN: u64 = 4;
const HANDLER: u64 = 0x8000;
const FRAME: u64 = 0xf000;

#[derive(Debug, Default)]
struct RefState {
    pc: u64,
    program: alloc::collections::BTreeMap<u64, Vec<Op>>,
    memory: alloc::collections::BTreeMap<u64, u8>,
    /// Addresses whose access faults, until the consumer maps them.
    unmapped: Vec<u64>,
    /// An interrupt waiting to be delivered at the next boundary.
    interrupt: bool,
    watch: Option<AccessWatch>,
    pass: bool,
    retired: u64,
}

/// The reference implementor: a core that keeps every clause of "Stopping
/// before an access". Each instruction is four bytes, costs one tick, and
/// makes its two-byte accesses in order; an interrupt pushes the return
/// address at [`FRAME`] and enters [`HANDLER`].
///
/// Its state is behind a device-ranked lock, held across the observer's
/// calls as a real core holds its own: what an observer takes is a leaf.
#[derive(Debug)]
struct Reference(Mutex<RefState>);

impl Default for Reference {
    fn default() -> Reference {
        Reference(Mutex::with_rank(
            crate::sync::LockRank::DEVICE,
            RefState::default(),
        ))
    }
}

impl Reference {
    fn with(program: &[(u64, &[Op])]) -> Reference {
        let core = Reference::default();
        {
            let mut state = core.0.lock();
            for (pc, ops) in program {
                state.program.insert(*pc, ops.to_vec());
            }
            state.pc = program[0].0;
        }
        core
    }

    fn word(&self, address: u64) -> Option<u16> {
        let state = self.0.lock();
        let lo = *state.memory.get(&address)?;
        let hi = *state.memory.get(&(address + 1))?;
        Some(u16::from_le_bytes([lo, hi]))
    }

    fn retired(&self) -> u64 {
        self.0.lock().retired
    }

    fn watch_exit(reason: ExitReason, pc: u64, kind: MemAccessKind, address: u64) -> Exit {
        Exit::new(reason, pc, INSN as u8)
            .with_access(address, kind.access())
            .with_detail(2)
    }

    /// One unit: an interrupt delivery, or the instruction at `pc`. `Err`
    /// is an exit that left the core where it was, with nothing retired.
    fn unit(state: &mut RefState) -> Result<Option<Exit>, Exit> {
        let pc = state.pc;
        let watch = state.watch.clone();
        let mut stop: Option<Exit> = None;
        if state.interrupt {
            state.interrupt = false;
            let bytes = (pc as u16).to_le_bytes();
            // The frame cannot be refused: offered as such, whatever the
            // pass says, and a `Stop` is taken after the delivery.
            let pending = PendingAccess::store(pc, FRAME, &bytes).unrefusable();
            if let Some(watch) = &watch
                && watch.offer(&pending).is_stop()
            {
                stop = Some(Self::watch_exit(ExitReason::WATCH, pc, STORE, FRAME));
            }
            state.memory.insert(FRAME, bytes[0]);
            state.memory.insert(FRAME + 1, bytes[1]);
            if let Some(watch) = &watch
                && watch.report(&pending.made(&[])).is_stop()
                && stop.is_none()
            {
                stop = Some(Self::watch_exit(ExitReason::WATCH, pc, STORE, FRAME));
            }
            state.pc = HANDLER;
            // A delivery that comes first takes the pass.
            state.pass = false;
            return Ok(stop);
        }
        let Some(ops) = state.program.get(&pc).cloned() else {
            return Err(Exit::new(ExitReason::HALT, pc, 0));
        };
        for op in ops {
            let (kind, address) = match op {
                Op::Load(address) => (LOAD, address),
                Op::Store(address, _) => (STORE, address),
            };
            // Everything that can fault the access comes first: a faulting
            // access is never offered.
            if state.unmapped.contains(&address) {
                return Err(Exit::new(ExitReason::FAULT, pc, INSN as u8)
                    .with_access(address, kind.access()));
            }
            let pending = match op {
                Op::Load(_) => PendingAccess::load(pc, address, 2),
                Op::Store(_, value) => PendingAccess::store_scalar(pc, address, 2, value.into()),
            };
            if !state.pass
                && let Some(watch) = &watch
                && watch.wants_before(kind, address, 2)
                && watch.offer_wanted(&pending).is_stop()
            {
                // Abandoned: the program counter stays, nothing retires,
                // and a stop an earlier access of this instruction asked
                // for is dropped with it.
                return Err(Self::watch_exit(
                    ExitReason::WATCH_BEFORE,
                    pc,
                    kind,
                    address,
                ));
            }
            let record = match op {
                Op::Load(_) => {
                    let byte = |at| state.memory.get(&at).copied().unwrap_or(0);
                    pending.made(&[byte(address), byte(address + 1)])
                }
                Op::Store(_, value) => {
                    let bytes = value.to_le_bytes();
                    state.memory.insert(address, bytes[0]);
                    state.memory.insert(address + 1, bytes[1]);
                    pending.made(&[])
                }
            };
            if let Some(watch) = &watch
                && watch.report(&record).is_stop()
                && stop.is_none()
            {
                stop = Some(Self::watch_exit(ExitReason::WATCH, pc, kind, address));
            }
        }
        state.pc = pc + INSN;
        state.retired += 1;
        // Retired: this is what spends a pass.
        state.pass = false;
        Ok(stop)
    }
}

impl ExitingCore for Reference {
    fn exit_mask(&self) -> ExitMask {
        ExitMask::USER
    }
    fn set_exit_mask(&self, _: ExitMask) {}
    fn run_to_exit(&self, budget: Budget) -> Run {
        let mut state = self.0.lock();
        let mut used = 0;
        while used < budget.ticks {
            match Reference::unit(&mut state) {
                Ok(stop) => {
                    used += 1;
                    if let Some(exit) = stop {
                        return Run::exited(Consumed::new(used), exit);
                    }
                }
                Err(exit) => return Run::exited(Consumed::new(used), exit),
            }
        }
        Run::completed(Consumed::new(used))
    }
    fn pc(&self) -> u64 {
        self.0.lock().pc
    }
    fn set_pc(&self, pc: u64) {
        self.0.lock().pc = pc;
    }
    fn sp(&self) -> u64 {
        FRAME
    }
    fn set_sp(&self, _: u64) {}

    fn observable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }
    fn refusable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }
    fn set_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        let watch = watch.filter(|watch| !watch.is_empty());
        if let Some(watch) = &watch
            && !(self.observable_accesses().contains(watch.set().kinds())
                && self
                    .refusable_accesses()
                    .contains(watch.before_set().kinds()))
        {
            return false;
        }
        self.0.lock().watch = watch;
        true
    }
    fn access_watch(&self) -> Option<AccessWatch> {
        self.0.lock().watch.clone()
    }
    fn set_access_pass(&self, armed: bool) -> bool {
        self.0.lock().pass = armed;
        true
    }
    fn access_pass(&self) -> bool {
        self.0.lock().pass
    }
}

/// Keeps what it is offered and what it is shown; refuses the addresses in
/// `refuse` — only a store of `only`, if that is set — and stops after the
/// fact on the addresses in `stop`.
#[derive(Debug, Default)]
struct Gate {
    refuse: Vec<u64>,
    only: Option<u64>,
    stop: Vec<u64>,
    offered: Mutex<Vec<PendingAccess>>,
    seen: Mutex<Vec<MemAccess>>,
}

impl AccessObserver for Gate {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.seen.lock().push(*access);
        if self.stop.contains(&access.address()) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
    fn before(&self, access: &PendingAccess) -> Verdict {
        self.offered.lock().push(*access);
        let value = self.only.is_none_or(|only| access.value() == Some(only));
        if self.refuse.contains(&access.address()) && value {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// Attach `gate` to `core` with the before-set over `before` and the set
/// over `after`, both for loads and stores.
fn gated(
    core: &Reference,
    gate: Gate,
    before: core::ops::Range<u64>,
    after: core::ops::Range<u64>,
) -> Arc<Gate> {
    let gate = Arc::new(gate);
    let (mut set, mut first) = (WatchSet::new(), WatchSet::new());
    set.watch(AccessKinds::ALL, after);
    first.watch(AccessKinds::ALL, before);
    let watch = AccessWatch::new(set, gate.clone()).with_before_set(first);
    assert!(core.set_access_watch(Some(watch)));
    gate
}

fn run(core: &Reference, ticks: u64) -> Run {
    core.run_to_exit(Budget::of(ticks))
}

#[test]
fn a_refused_store_is_not_made_and_the_core_stays_on_the_instruction() {
    let core = Reference::with(&[
        (0x1000, &[Op::Store(0x100, 1)]),
        (0x1004, &[Op::Store(0x200, 0xbeef)]),
        (0x1008, &[Op::Store(0x202, 3)]),
        (0x100c, &[Op::Store(0x300, 4)]),
    ]);
    let gate = gated(
        &core,
        Gate {
            refuse: vec![0x200, 0x202],
            ..Gate::default()
        },
        0x200..0x204,
        0..0,
    );

    let stopped = run(&core, 100);
    let exit = stopped.exit.expect("refused");
    assert_eq!(exit.reason, ExitReason::WATCH_BEFORE);
    assert_eq!((exit.pc, exit.len), (0x1004, 4));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (0x200, Access::Write, 2)
    );
    // One instruction retired before it, and the refused one cost nothing.
    assert_eq!(stopped.consumed, Consumed::new(1));
    assert_eq!(core.pc(), exit.pc);
    assert_eq!(core.pc(), exit.resume_pc());
    assert_eq!(core.word(0x200), None, "nothing was written");
    // The observer was offered the store, bytes and all.
    assert_eq!(
        gate.offered.lock()[..],
        [PendingAccess::store_scalar(0x1004, 0x200, 2, 0xbeef)]
    );

    // Resumed as it stands: refused again, nothing executed. Not a hang.
    for _ in 0..3 {
        let again = run(&core, 100);
        assert_eq!(again.exit, Some(exit));
        assert_eq!(again.consumed, Consumed::new(0));
    }
    assert_eq!(core.retired(), 1);

    // A pass lets that instruction through and no other: the next is
    // refused, the watch untouched.
    assert!(core.set_access_pass(true));
    assert!(core.access_pass());
    let next = run(&core, 100);
    assert_eq!(core.word(0x200), Some(0xbeef));
    assert!(
        !core.access_pass(),
        "spent by the instruction it let through"
    );
    let exit = next.exit.expect("the next one is refused");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::WATCH_BEFORE, 0x1008, 0x202)
    );
    assert_eq!(next.consumed, Consumed::new(1));
    assert_eq!(core.word(0x202), None);

    // Disarmed again before it is used, a pass lets nothing through.
    assert!(core.set_access_pass(true));
    assert!(core.set_access_pass(false));
    assert_eq!(run(&core, 100).exit, Some(exit));
    assert_eq!(core.retired(), 2);
}

#[test]
fn a_refused_load_is_offered_without_bytes_and_reads_nothing() {
    let core = Reference::with(&[(0x1000, &[Op::Load(0x500)]), (0x1004, &[Op::Load(0x600)])]);
    let gate = gated(
        &core,
        Gate {
            refuse: vec![0x600],
            ..Gate::default()
        },
        0..0x1000,
        0..0x1000,
    );
    let exit = run(&core, 100).exit.expect("refused");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH_BEFORE, 0x1004));
    assert_eq!((exit.address, exit.access), (0x600, Access::Read));
    // Both loads were offered, neither with bytes; only the first was made
    // and so only the first was reported.
    assert_eq!(
        gate.offered.lock()[..],
        [
            PendingAccess::load(0x1000, 0x500, 2),
            PendingAccess::load(0x1004, 0x600, 2)
        ]
    );
    assert_eq!(
        gate.seen.lock()[..],
        [MemAccess::new(LOAD, 0x1000, 0x500, &[0, 0])]
    );
}

#[test]
fn the_exit_names_the_refused_access_and_earlier_ones_of_the_instruction_stand() {
    // A pair: two stores, the second refused.
    let core = Reference::with(&[
        (
            0x1000,
            &[Op::Store(0x100, 0x1111), Op::Store(0x102, 0x2222)],
        ),
        (0x1004, &[Op::Store(0x104, 0x3333)]),
    ]);
    let gate = gated(
        &core,
        Gate {
            refuse: vec![0x102],
            // A stop the first store asks for after the fact is dropped
            // when the instruction is abandoned.
            stop: vec![0x100],
            ..Gate::default()
        },
        0x100..0x200,
        0x100..0x200,
    );
    let stopped = run(&core, 100);
    let exit = stopped.exit.expect("refused");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::WATCH_BEFORE, 0x1000, 0x102)
    );
    assert_eq!(stopped.consumed, Consumed::new(0));
    assert_eq!(core.pc(), 0x1000);
    // As when an instruction faults on its second store: the first is in
    // memory and was reported; the refused one is not.
    assert_eq!(core.word(0x100), Some(0x1111));
    assert_eq!(core.word(0x102), None);
    let first = MemAccess::scalar(STORE, 0x1000, 0x100, 2, 0x1111);
    let second = MemAccess::scalar(STORE, 0x1000, 0x102, 2, 0x2222);
    assert_eq!(gate.seen.lock()[..], [first]);
    // Offered in program order: the first was let through.
    assert_eq!(
        gate.offered.lock()[..],
        [PendingAccess::of(&first), PendingAccess::of(&second)]
    );

    // Passed, the instruction restarts: it stores and reports the first
    // again, makes the second, and — the pass suspends refusals only —
    // stops after the fact as its observer asked.
    assert!(core.set_access_pass(true));
    let passed = run(&core, 100);
    let exit = passed.exit.expect("the stop after the fact is honoured");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::WATCH, 0x1000, 0x100)
    );
    assert_eq!(passed.consumed, Consumed::new(1));
    assert_eq!(core.pc(), 0x1004, "past the instruction this time");
    assert_eq!(core.word(0x102), Some(0x2222));
    assert_eq!(gate.seen.lock()[..], [first, first, second]);
    assert_eq!(
        gate.offered.lock().len(),
        2,
        "nothing is offered under a pass"
    );
}

#[test]
fn an_observer_refuses_by_the_value_a_store_is_about_to_write() {
    let core = Reference::with(&[
        (0x1000, &[Op::Store(0x100, 7)]),
        (0x1004, &[Op::Store(0x100, 0xdead)]),
        (0x1008, &[Op::Store(0x100, 9)]),
    ]);
    let _gate = gated(
        &core,
        Gate {
            refuse: vec![0x100],
            only: Some(0xdead),
            ..Gate::default()
        },
        0x100..0x102,
        0..0,
    );
    let exit = run(&core, 100).exit.expect("refused");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH_BEFORE, 0x1004));
    assert_eq!(core.word(0x100), Some(7), "the veto kept the old value");
    // The consumer decides the store is not to happen at all: step over it.
    core.set_pc(exit.pc + u64::from(exit.len));
    assert_eq!(
        run(&core, 100).exit.map(|exit| exit.reason),
        Some(ExitReason::HALT)
    );
    assert_eq!(core.word(0x100), Some(9));
}

#[test]
fn an_access_that_faults_is_never_offered_and_the_fault_keeps_the_pass() {
    let core = Reference::with(&[
        (0x1000, &[Op::Store(0x100, 5)]),
        (0x1004, &[Op::Store(0x104, 6)]),
    ]);
    core.0.lock().unmapped.push(0x100);
    let gate = gated(
        &core,
        Gate {
            refuse: vec![0x100, 0x104],
            ..Gate::default()
        },
        0x100..0x200,
        0..0,
    );
    // The fault outranks the refusal.
    assert_eq!(
        run(&core, 100).exit.map(|exit| exit.reason),
        Some(ExitReason::FAULT)
    );
    assert!(gate.offered.lock().is_empty());
    // Mapped, it is offered and refused.
    core.0.lock().unmapped.clear();
    assert_eq!(
        run(&core, 100).exit.map(|exit| exit.reason),
        Some(ExitReason::WATCH_BEFORE)
    );

    // A pass armed for an instruction that then faults out of the core is
    // still armed when the instruction finally runs...
    core.0.lock().unmapped.push(0x100);
    assert!(core.set_access_pass(true));
    assert_eq!(
        run(&core, 100).exit.map(|exit| exit.reason),
        Some(ExitReason::FAULT)
    );
    assert!(core.access_pass(), "nothing retired");
    // ...and so is one a budget ran out under.
    assert_eq!(run(&core, 0).exit, None);
    assert!(core.access_pass());
    core.0.lock().unmapped.clear();
    let exit = run(&core, 100)
        .exit
        .expect("the next instruction is refused");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH_BEFORE, 0x1004));
    assert_eq!(core.word(0x100), Some(5));
    assert!(!core.access_pass());
}

#[test]
fn a_frame_push_cannot_be_refused_and_stops_the_core_after_the_delivery() {
    let core = Reference::with(&[
        (0x1000, &[Op::Store(0x100, 1)]),
        (HANDLER, &[Op::Store(0x100, 2)]),
    ]);
    let gate = gated(
        &core,
        Gate {
            refuse: vec![FRAME, 0x100],
            ..Gate::default()
        },
        0..0x1_0000,
        0..0,
    );
    let exit = run(&core, 100).exit.expect("refused");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH_BEFORE, 0x1000));

    // The consumer passes the instruction — and an interrupt arrives first.
    assert!(core.set_access_pass(true));
    core.0.lock().interrupt = true;
    let stopped = run(&core, 100);
    // Its frame was offered, as something that will happen regardless; the
    // stop the observer asked for is taken after the fact.
    let frame = PendingAccess::store(0x1000, FRAME, &[0x00, 0x10]).unrefusable();
    assert_eq!(gate.offered.lock().last(), Some(&frame));
    let exit = stopped.exit.expect("stopped after the delivery");
    assert_eq!(
        (exit.reason, exit.pc, exit.address),
        (ExitReason::WATCH, 0x1000, FRAME)
    );
    assert_eq!(stopped.consumed, Consumed::new(1));
    assert_eq!(core.pc(), HANDLER);
    assert_eq!(core.word(FRAME), Some(0x1000));
    // The delivery took the pass: it never reaches the handler's first
    // instruction, which it was not armed for...
    assert!(!core.access_pass());
    let exit = run(&core, 100).exit.expect("refused");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH_BEFORE, HANDLER));
    // ...and the instruction it was armed for is offered again when the
    // guest comes back to it.
    core.set_pc(0x1000);
    let exit = run(&core, 100).exit.expect("refused again");
    assert_eq!((exit.reason, exit.pc), (ExitReason::WATCH_BEFORE, 0x1000));
    assert_eq!(core.word(0x100), None);
}

/// Report, pass, run, for a whole program: the stops and the tick each
/// lands on do not depend on how the run is cut into calls.
#[test]
fn the_stops_are_the_same_whole_or_a_tick_at_a_time() {
    let program: &[(u64, &[Op])] = &[
        (0x1000, &[Op::Store(0x300, 1)]),
        (0x1004, &[Op::Load(0x100), Op::Store(0x102, 2)]),
        (0x1008, &[Op::Store(0x300, 3)]),
        (0x100c, &[Op::Store(0x100, 4), Op::Load(0x102)]),
        (0x1010, &[Op::Load(0x300)]),
    ];
    let drive = |budget: u64| {
        let core = Reference::with(program);
        let _gate = gated(
            &core,
            Gate::default_refusing(0x100..0x104),
            0x100..0x104,
            0..0,
        );
        let (mut stops, mut ticks) = (Vec::new(), 0);
        loop {
            let ran = run(&core, budget);
            ticks += ran.consumed.ticks;
            match ran.exit {
                Some(exit) if exit.reason == ExitReason::WATCH_BEFORE => {
                    stops.push((ticks, exit));
                    assert!(core.set_access_pass(true));
                }
                Some(exit) => {
                    assert_eq!(exit.reason, ExitReason::HALT);
                    break (stops, ticks, core.0.lock().memory.clone());
                }
                None => {}
            }
        }
    };
    let whole = drive(1_000);
    assert_eq!(
        whole
            .0
            .iter()
            .map(|(tick, exit)| (*tick, exit.pc, exit.address))
            .collect::<Vec<_>>(),
        // One stop an instruction: a pass covers every access of it.
        [(1, 0x1004, 0x100), (3, 0x100c, 0x100)]
    );
    assert_eq!(whole.1, 5);
    assert_eq!(drive(1), whole);
    assert_eq!(drive(2), whole);
}

impl Gate {
    fn default_refusing(range: core::ops::Range<u64>) -> Gate {
        Gate {
            refuse: range.collect(),
            ..Gate::default()
        }
    }
}

#[test]
fn a_core_refuses_a_before_set_it_cannot_honour() {
    /// Refuses stores only.
    #[derive(Debug, Default)]
    struct StoresOnly(Reference);
    impl ExitingCore for StoresOnly {
        fn exit_mask(&self) -> ExitMask {
            ExitMask::NONE
        }
        fn set_exit_mask(&self, _: ExitMask) {}
        fn run_to_exit(&self, budget: Budget) -> Run {
            self.0.run_to_exit(budget)
        }
        fn pc(&self) -> u64 {
            self.0.pc()
        }
        fn set_pc(&self, pc: u64) {
            self.0.set_pc(pc);
        }
        fn sp(&self) -> u64 {
            0
        }
        fn set_sp(&self, _: u64) {}
        fn observable_accesses(&self) -> AccessKinds {
            AccessKinds::ALL
        }
        fn refusable_accesses(&self) -> AccessKinds {
            AccessKinds::STORE
        }
        fn set_access_watch(&self, watch: Option<AccessWatch>) -> bool {
            if watch.as_ref().is_some_and(|watch| {
                !self
                    .refusable_accesses()
                    .contains(watch.before_set().kinds())
            }) {
                return false;
            }
            self.0.set_access_watch(watch)
        }
    }
    let core = StoresOnly::default();
    let log: Arc<dyn AccessObserver> = Arc::new(AccessLog::new());
    let watch = AccessWatch::everything(AccessKinds::ALL, log);
    assert!(
        core.set_access_watch(Some(watch.clone())),
        "it observes both"
    );
    let stores = watch.with_before_set(WatchSet::everything(AccessKinds::STORE));
    assert!(core.set_access_watch(Some(stores)));
    let loads = watch.with_before_set(WatchSet::everything(AccessKinds::LOAD));
    assert!(
        !core.set_access_watch(Some(loads)),
        "it cannot stop before a load"
    );
}
