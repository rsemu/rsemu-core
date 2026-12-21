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
