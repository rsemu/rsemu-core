use super::*;
use crate::space::AddressSpace;

fn space() -> Arc<AddressSpace> {
    Arc::new(AddressSpace::new("mon", 32))
}

#[test]
fn a_sibling_store_into_the_granule_breaks_the_reservation() {
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    let b = m.register(3).expect("a free slot");
    m.reserve(a, 0x1000);
    m.reserve(b, 0x2000);
    assert_eq!(m.outstanding(), 2);
    // B's store lands in A's granule — the whole point of the object.
    m.note_store(0x1004, 4);
    assert!(!m.holds(a), "a store into the granule breaks it");
    assert!(m.holds(b), "and leaves an unrelated one alone");
}

#[test]
fn a_store_outside_the_granule_leaves_it_alone() {
    // The eventuality guarantee lives here: clearing too eagerly is how a
    // constrained LR/SC sequence never completes.
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    m.reserve(a, 0x1000);
    m.note_store(0x1008, 8);
    m.note_store(0x0ff8, 8);
    assert!(m.holds(a));
}

#[test]
fn sole_registration_tracks_detach_without_changing_store_guards() {
    let space = space();
    let a = MonitorSlot::new(space.clone(), 3).unwrap();
    assert!(a.is_sole_registration());
    let b = MonitorSlot::new(space.clone(), 4).unwrap();
    assert!(!a.is_sole_registration());
    assert!(!b.is_sole_registration());
    b.reserve(0x1230);
    drop(a);
    assert!(b.is_sole_registration());
    assert!(space.monitor().is_shared());
    assert!(b.holds());
    let recycled = MonitorSlot::new(space.clone(), 5).unwrap();
    assert!(!b.is_sole_registration());
    drop(recycled);
    assert!(b.is_sole_registration());
    space.monitor().note_store(0x1234, 1);
    assert!(!b.holds());
}

#[test]
fn sole_registration_checks_every_word_of_the_table() {
    let space = space();
    let mut slots: alloc::vec::Vec<_> = (0..MONITOR_SLOTS)
        .map(|_| MonitorSlot::new(space.clone(), 3).unwrap())
        .collect();
    let last = slots.pop().unwrap();
    slots.truncate(1);
    assert!(!last.is_sole_registration());
    assert!(!slots[0].is_sole_registration());
    drop(slots);
    assert!(last.is_sole_registration());
    let raw = space.monitor().register(3).unwrap();
    assert!(!last.is_sole_registration());
    space.monitor().release(raw);
    assert!(last.is_sole_registration());
}

#[test]
fn shared_mode_survives_releasing_all_slots() {
    let m = ExclusiveMonitor::new();
    assert!(!m.is_shared());
    let first = m.register(3).unwrap();
    m.reserve(first, 0x1000);
    assert!(!m.is_shared());
    m.release(first);
    let next = m.register(4).unwrap();
    assert!(!m.is_shared(), "a single recycled slot still runs alone");

    let other = m.register(3).unwrap();
    assert_eq!(m.outstanding(), 0);
    assert!(m.is_shared());
    m.release(next);
    m.release(other);
    assert!(!m.has_registrations());
    assert!(m.is_shared());
}

#[test]
fn the_granule_is_the_reserving_cores_own_width() {
    // Two participants with different granules in one table, which is what
    // the packed shift is for.
    let m = ExclusiveMonitor::new();
    let rv = m.register(3).expect("a free slot");
    let a64 = m.register(4).expect("a free slot");
    m.reserve(rv, 0x2000);
    m.reserve(a64, 0x2000);
    // 8 bytes past the base: outside RISC-V's granule, inside AArch64's.
    m.note_store(0x2008, 8);
    assert!(m.holds(rv), "8 bytes on is a different RISC-V granule");
    assert!(!m.holds(a64), "but the same 16-byte AArch64 one");
}

#[test]
fn an_unaligned_reservation_is_taken_on_its_granule() {
    let m = ExclusiveMonitor::new();
    let a = m.register(4).expect("a free slot");
    m.reserve(a, 0x1234);
    m.note_store(0x1230, 1);
    assert!(!m.holds(a), "0x1230 and 0x1234 are one 16-byte granule");
}

#[test]
fn an_unaligned_reservation_does_not_widen_its_granule() {
    // The packing puts `shift - 3` in the low bits of the base *because
    // the base is aligned and they are free*. Storing the address
    // unmasked would let its own low bits be read back as a granule code,
    // and the reservation would silently cover up to 1 KiB — legal on
    // paper, and a forward-progress hazard in practice, because unrelated
    // traffic anywhere in that kilobyte would fail the store-conditional.
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    m.reserve(a, 0x1005);
    m.note_store(0x1080, 8);
    assert!(
        m.holds(a),
        "0x1080 is 128 bytes away from an eight-byte granule"
    );
    m.note_store(0x1000, 8);
    assert!(!m.holds(a), "and 0x1000 is inside it");
}

#[test]
fn a_zero_length_transfer_breaks_nothing() {
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    m.reserve(a, 0x1000);
    m.note_store(0x1000, 0);
    assert!(m.holds(a), "no bytes were written, so nothing was broken");
}

#[test]
fn a_store_that_straddles_the_granule_breaks_it() {
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    m.reserve(a, 0x1000);
    // A bulk write ending inside the granule, starting well before it.
    m.note_store(0x0f00, 0x104);
    assert!(!m.holds(a));
}

#[test]
fn the_fast_path_is_a_no_op_with_nothing_outstanding() {
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    assert_eq!(m.outstanding(), 0);
    m.note_store(0x1000, 8);
    assert!(!m.holds(a));
    m.reserve(a, 0x1000);
    assert_eq!(m.outstanding(), 1);
    m.clear(a);
    assert_eq!(m.outstanding(), 0, "the count follows the bits exactly");
    m.clear(a);
    assert_eq!(m.outstanding(), 0, "and a second clear does not underflow");
}

#[test]
fn a_released_slot_comes_back_free_and_empty() {
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    m.reserve(a, 0x1000);
    m.release(a);
    assert_eq!(m.outstanding(), 0, "release drops the reservation");
    let b = m.register(4).expect("the slot is free again");
    assert_eq!(b.index(), a.index());
    assert!(!m.holds(b));
}

#[test]
fn the_table_has_a_ceiling_and_says_so_rather_than_wrapping() {
    let m = ExclusiveMonitor::new();
    let ids: alloc::vec::Vec<_> = (0..MONITOR_SLOTS)
        .map(|_| m.register(3).expect("a free slot"))
        .collect();
    assert_eq!(m.register(3), None, "the 257th core gets no slot");
    // Every slot is distinct, which is what makes `holds` a per-core
    // question.
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(id.index(), i);
    }
}

#[test]
fn a_dropped_slot_gives_itself_back() {
    let space = space();
    {
        let slot = MonitorSlot::new(Arc::clone(&space), 4).expect("a free slot");
        slot.reserve(0x40);
        assert!(slot.holds());
        assert_eq!(space.monitor().outstanding(), 1);
    }
    assert_eq!(
        space.monitor().outstanding(),
        0,
        "dropping the registration drops the reservation with it"
    );
    // And the slot itself is back in the pool.
    let again = MonitorSlot::new(Arc::clone(&space), 3).expect("a free slot");
    assert_eq!(again.id().index(), 0);
}

#[test]
fn granule_bytes_round_trip_through_the_id() {
    let m = ExclusiveMonitor::new();
    assert_eq!(m.register(3).expect("free").granule(), 8);
    assert_eq!(m.register(4).expect("free").granule(), 16);
    assert_eq!(m.register(10).expect("free").granule(), 1024);
}

#[test]
#[should_panic(expected = "does not fit a monitor slot")]
fn a_granule_the_packing_cannot_carry_is_a_coding_error() {
    let m = ExclusiveMonitor::new();
    let _ = m.register(11);
}

#[test]
fn every_slot_index_packs_and_unpacks() {
    // `split` is the only arithmetic between a slot number and the bit it
    // owns, and an off-by-one there would silently alias two cores.
    for slot in 0..MONITOR_SLOTS {
        let (w, bit) = split(slot as u16);
        assert_eq!(w, slot / 64);
        assert_eq!(bit.trailing_zeros() as usize, slot % 64);
    }
}

#[test]
fn a_reserve_replaces_the_previous_granule() {
    let m = ExclusiveMonitor::new();
    let a = m.register(3).expect("a free slot");
    m.reserve(a, 0x1000);
    m.reserve(a, 0x2000);
    assert_eq!(m.outstanding(), 1, "one core, one reservation");
    m.note_store(0x1000, 8);
    assert!(m.holds(a), "the old granule is no longer watched");
    m.note_store(0x2000, 8);
    assert!(!m.holds(a));
}

#[test]
fn a_bulk_write_breaks_a_reservation_it_only_reaches_its_end_of() {
    // The length the space reports has to be the transfer's, not one
    // byte: a DMA burst that starts below a reserved granule and runs
    // through it is an observer's store to that granule, and a monitor
    // told only about the first byte would let it past.
    use crate::space::{MemAttrs, RamStore, Region};
    use alloc::vec;
    let space = space();
    let store = Arc::new(RamStore::new(0x1000));
    space
        .topology()
        .map(Region::ram("ram", store), 0)
        .expect("the map fits");
    let slot = MonitorSlot::new(Arc::clone(&space), 3).expect("a free slot");
    slot.reserve(0x100);
    space
        .write_bytes(0x80, &vec![0xab; 0x100], MemAttrs::DEFAULT)
        .expect("the burst lands");
    assert!(
        !slot.holds(),
        "the burst covered 0x80..0x180, and the reservation is at 0x100"
    );
}

#[test]
fn a_debug_read_of_the_space_does_not_break_a_reservation() {
    // `MemAttrs::debug` must have no side effects, and a cleared
    // reservation is one. The write path is where that is enforced; this
    // pins the direction the enforcement has to take.
    use crate::space::{MemAttrs, RamStore, Region};
    use crate::value::Width;
    let space = space();
    let store = Arc::new(RamStore::new(0x1000));
    space
        .topology()
        .map(Region::ram("ram", store), 0)
        .expect("the map fits");
    let slot = MonitorSlot::new(Arc::clone(&space), 3).expect("a free slot");
    slot.reserve(0x40);
    space
        .write(0x40, Width::U64, 1, MemAttrs::DEBUG)
        .expect("the write lands");
    assert!(slot.holds(), "a debug write is not an observer's store");
    space
        .write(0x40, Width::U64, 2, MemAttrs::DEFAULT)
        .expect("the write lands");
    assert!(!slot.holds(), "an ordinary one is");
}

#[test]
fn a_second_cpu_guards_plain_ram_stores_even_before_a_reservation() {
    for (first, second) in [(3, 4), (4, 3)] {
        let space = space();
        let monitor = space.monitor();
        let guarded = || {
            let guard = monitor.begin_ram_store(8, 4);
            let held = monitor.tables.stripes[0].0.load(Ordering::Relaxed);
            monitor.end_ram_store(guard, 8, 4);
            held
        };
        assert!(!guarded(), "no CPU needs no stripe");
        let first = MonitorSlot::new(space.clone(), first).unwrap();
        assert!(!guarded(), "one core keeps the unreserved store path");
        let second = MonitorSlot::new(space.clone(), second).unwrap();
        assert!(guarded(), "even a store that starts before LR is ordered");
        assert_eq!(monitor.outstanding(), 0);

        first.reserve(0);
        second.reserve(0);
        assert!(guarded());
        for slot in [&first, &second] {
            assert_eq!(slot.holds(), slot.id.granule() == 8);
        }
        assert_eq!(monitor.outstanding(), 1);
        drop(second);
        assert!(guarded(), "detachment never weakens the ordering");
    }
}

#[test]
fn straddling_stores_take_both_stripes_in_order_even_at_wraparound() {
    let space = space();
    let low = MonitorSlot::new(space.clone(), MIN_GRANULE_SHIFT).unwrap();
    let high = MonitorSlot::new(space.clone(), MAX_GRANULE_SHIFT).unwrap();
    let other = MonitorSlot::new(space.clone(), 4).unwrap();
    let monitor = space.monitor();
    let stripes = &monitor.tables.stripes;
    for page in [1, STRIPES] {
        let boundary = (page as u64) << PAGE_SHIFT;
        for len in [2, 4, 8] {
            low.reserve(boundary - 1);
            high.reserve(boundary + high.id.granule() - 1);
            other.reserve(boundary + ((STRIPES as u64) << PAGE_SHIFT));
            let guard = monitor.begin_ram_store(boundary - 1, len).unwrap();
            let upper = (page - 1).max(page % STRIPES);
            assert!(::core::ptr::eq(guard._first.0, &stripes[0].0));
            assert!(::core::ptr::eq(
                guard._second.as_ref().unwrap().0,
                &stripes[upper].0
            ));
            assert!(
                stripes[0].0.load(Ordering::Relaxed) && stripes[upper].0.load(Ordering::Relaxed)
            );
            assert!(
                !stripes[2].0.load(Ordering::Relaxed),
                "unrelated page is free"
            );
            assert_eq!(monitor.outstanding.load(Ordering::Relaxed), SHARED | 1);
            assert!(!low.holds() && !high.holds());
            assert!(other.holds(), "same stripe does not imply same granule");
            monitor.end_ram_store(Some(guard), boundary - 1, len);
            assert!(
                stripes
                    .iter()
                    .all(|stripe| !stripe.0.load(Ordering::Relaxed))
            );
        }
    }
}

#[test]
fn a_pair_uses_one_stripe_and_a_burst_can_span_many_pages() {
    use crate::space::{MemAttrs, RamStore, Region};
    use alloc::vec;

    const PAGE: u64 = 1 << PAGE_SHIFT;
    let space = space();
    let ram = Arc::new(RamStore::new(4 * PAGE));
    space.topology().map(Region::ram("ram", ram), 0).unwrap();
    let slot = MonitorSlot::new(space.clone(), 4).unwrap();
    let other = MonitorSlot::new(space.clone(), 3).unwrap();
    let monitor = space.monitor();
    let addr = 2 * PAGE - 16;
    slot.reserve(addr);
    let result = monitor.commit_ram(&slot, addr, 16, || {
        for (index, stripe) in monitor.tables.stripes.iter().enumerate() {
            assert_eq!(stripe.0.load(Ordering::Relaxed), index == 1);
        }
        Ok(true)
    });
    assert_eq!(result, Ok(true));
    slot.reserve(addr);
    other.reserve(3 * PAGE);
    space
        .write_bytes(1, &vec![1; (3 * PAGE) as usize], MemAttrs::DEFAULT)
        .unwrap();
    assert!(!slot.holds() && !other.holds());
    assert_eq!(monitor.outstanding(), 0);
}
