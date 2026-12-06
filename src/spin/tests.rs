use super::*;
use crate::core::space::{Mapping as SpaceMapping, RamStore, Region};
use alloc::format;
use alloc::vec;

/// A space with `ram` at zero and a two-level container above it, so the
/// naming walk has something to walk.
fn space() -> AddressSpace {
    let space = AddressSpace::new("mem", 32);
    let ram = Region::ram("ram", Arc::new(RamStore::new(0x1000)));
    space.topology().map(ram, 0).expect("maps");
    let inner = Region::ram("rcc", Arc::new(RamStore::new(0x400)));
    let periph = Region::container("periph", 0x1000, vec![SpaceMapping::new(inner, 0x800)]);
    space.topology().map(periph, 0x4000_0000).expect("maps");
    space
}

fn armed(threshold: u64) -> (Watch, Arc<Detector>) {
    let detector = Detector::new(threshold);
    let mut watch = Watch::new(RequesterId(3));
    watch.attach(3, Some(Arc::clone(&detector)));
    (watch, detector)
}

#[test]
fn a_streak_trips_exactly_at_the_threshold_and_once() {
    let space = space();
    let (mut watch, detector) = armed(4);
    for _ in 0..100 {
        watch.load(&space, 0x100, 0x40, 0x40, 0);
    }
    let events = detector.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].count, 4, "the count is the threshold, exactly");
    assert_eq!(events[0].cpu, 3, "the index it was attached with");
    assert_eq!(events[0].kind, EventKind::SPIN);
}

#[test]
fn a_change_of_pc_address_or_value_starts_a_new_streak() {
    let space = space();
    for (pc, addr, value) in [
        (0x104u64, 0x40u64, 0u64),
        (0x100, 0x44, 0),
        (0x100, 0x40, 1),
    ] {
        let (mut watch, detector) = armed(4);
        for _ in 0..3 {
            watch.load(&space, 0x100, 0x40, 0x40, 0);
        }
        // The fourth load would have tripped it; this one differs, so the
        // streak restarts and four more are needed.
        watch.load(&space, pc, addr, addr, value);
        assert!(detector.events().is_empty());
        for _ in 0..3 {
            watch.load(&space, pc, addr, addr, value);
        }
        assert_eq!(detector.events().len(), 1);
    }
}

#[test]
fn a_store_or_an_interrupt_ends_the_streak() {
    let space = space();
    for reset in [Watch::store as fn(&mut Watch), Watch::interrupt] {
        let (mut watch, detector) = armed(4);
        for _ in 0..1000 {
            watch.load(&space, 0x100, 0x40, 0x40, 0);
            reset(&mut watch);
        }
        assert!(detector.events().is_empty());
    }
}

#[test]
fn a_disarmed_watch_counts_nothing() {
    let space = space();
    let mut watch = Watch::default();
    assert!(!watch.is_armed());
    for _ in 0..1000 {
        watch.load(&space, 0x100, 0x40, 0x40, 0);
    }
    // And a detector at zero is the same thing said the other way.
    let (mut watch, detector) = armed(0);
    assert!(!watch.is_armed());
    for _ in 0..1000 {
        watch.load(&space, 0x100, 0x40, 0x40, 0);
    }
    assert!(detector.events().is_empty());
}

#[test]
fn a_threshold_change_is_picked_up_at_the_next_refresh_and_not_before() {
    let space = space();
    let (mut watch, detector) = armed(0);
    detector.set_threshold(4);
    for _ in 0..1000 {
        watch.load(&space, 0x100, 0x40, 0x40, 0);
    }
    assert!(detector.events().is_empty(), "the copy is still zero");
    watch.refresh();
    for _ in 0..4 {
        watch.load(&space, 0x100, 0x40, 0x40, 0);
    }
    assert_eq!(detector.events().len(), 1);
}

#[test]
fn a_report_names_the_deepest_region_covering_the_address() {
    let space = space();
    let (mut watch, detector) = armed(2);
    watch.load(&space, 0x100, 0x4000_0800, 0x4000_0800, 0);
    watch.load(&space, 0x100, 0x4000_0800, 0x4000_0800, 0);
    assert_eq!(detector.events()[0].region.as_deref(), Some("rcc"));

    // And an address nothing covers says nothing rather than guessing.
    let (mut watch, detector) = armed(2);
    watch.load(&space, 0x100, 0xdead_0000, 0xdead_0000, 0);
    watch.load(&space, 0x100, 0xdead_0000, 0xdead_0000, 0);
    assert_eq!(detector.events()[0].region, None);
}

#[test]
fn events_are_capped_and_the_overflow_is_counted() {
    let space = space();
    let (mut watch, detector) = armed(2);
    for n in 0..(MAX_EVENTS as u64 + 10) {
        watch.load(&space, 0x100, 0x40, 0x40, n);
        watch.load(&space, 0x100, 0x40, 0x40, n);
    }
    assert_eq!(detector.events().len(), MAX_EVENTS);
    assert_eq!(detector.dropped(), 10);
}

#[test]
fn events_come_back_grouped_by_processor_whatever_order_they_arrived_in() {
    // The determinism property: two cores interleaving under parallel
    // threading must still produce one reading order.
    let space = space();
    let detector = Detector::new(2);
    let mut cpus: Vec<Watch> = (0..3)
        .map(|n| {
            let mut w = Watch::new(RequesterId(0));
            w.attach(2 - n, Some(Arc::clone(&detector)));
            w
        })
        .collect();
    for _ in 0..2 {
        for w in &mut cpus {
            w.load(&space, 0x100, 0x40, 0x40, 0);
        }
    }
    let order: Vec<u32> = detector.events().iter().map(|e| e.cpu).collect();
    assert_eq!(order, vec![0, 1, 2]);
}

#[test]
fn clearing_forgets_the_findings_and_leaves_the_arming_alone() {
    let space = space();
    let (mut watch, detector) = armed(2);
    watch.load(&space, 0x100, 0x40, 0x40, 0);
    watch.load(&space, 0x100, 0x40, 0x40, 0);
    assert_eq!(detector.events().len(), 1);
    detector.clear();
    assert!(detector.events().is_empty());
    assert_eq!(detector.dropped(), 0);
    assert!(detector.is_armed());
}

#[test]
fn a_threshold_wider_than_the_counter_is_clamped_rather_than_wrapped() {
    // The atomic is a `u32` because not every target `core::sync` supports
    // has a 64-bit one. Wrapping would turn an absurd threshold into a
    // small one, which is the failure worth refusing.
    let detector = Detector::new(u64::from(u32::MAX) + 1000);
    assert_eq!(detector.threshold(), u64::from(u32::MAX));
}

#[test]
fn an_event_renders_as_a_sentence() {
    let event = Event {
        kind: EventKind::SPIN,
        cpu: 0,
        pc: 0x0800_1234,
        addr: 0x4002_3800,
        value: 0x83,
        count: 100_000,
        region: Some(String::from("rcc")),
    };
    assert_eq!(
        format!("{event}"),
        "cpu0 spinning at 0x08001234 reading 0x40023800 (rcc) = 0x00000083 \
             for 100000 iterations"
    );
    // The same finding with nothing to name it drops the parenthesis
    // rather than printing an empty one.
    let event = Event {
        region: None,
        ..event
    };
    assert!(!format!("{event}").contains("()"));
}
