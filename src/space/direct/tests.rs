use super::*;
use crate::space::{
    AddressSpace, MemAttrs, MemOps, MemResult, Region, RegionRef, RomWrite, UnassignedPolicy,
};
use alloc::vec::Vec;

const PAGE: u64 = 0x1000;

#[derive(Debug)]
struct Dev;

impl MemOps for Dev {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0x5a);
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        Ok(())
    }
}

fn space() -> AddressSpace {
    AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::FAULT)
}

fn patterned_ram(len: u64) -> Arc<RamStore> {
    let ram = Arc::new(RamStore::new(len));
    for i in 0..len {
        ram.write_u8(i, (i.wrapping_mul(7) ^ (i >> 8)) as u8)
            .unwrap();
    }
    ram
}

#[test]
fn a_span_reads_exactly_what_the_space_reads() {
    let space = space();
    let ram = patterned_ram(4 * PAGE);
    // Mapped at an offset that is not the store's zero, so a span that
    // forgot the base reads the wrong page rather than the right one.
    space
        .topology()
        .map(Region::ram("ram", ram), 0x8000)
        .unwrap();
    let span = space
        .direct_span(0x8000 + PAGE, PAGE, Perms::READ)
        .expect("plain RAM is direct");
    assert_eq!(span.len(), PAGE);
    assert_eq!(span.generation(), space.generation());
    for at in 0..PAGE {
        let addr = 0x8000 + PAGE + at;
        assert_eq!(
            span.read_u8(at).map(u64::from),
            space.read(addr, Width::U8, MemAttrs::DEFAULT).ok(),
            "byte {at:#x}"
        );
    }
    for width in [Width::U16, Width::U32, Width::U64] {
        for at in [0, 1, 7, PAGE - width.bytes()] {
            assert_eq!(
                span.read_value(at, width),
                space
                    .read(0x8000 + PAGE + at, width, MemAttrs::DEFAULT)
                    .ok(),
                "{width:?} at {at:#x}"
            );
        }
    }
    // Past the end is the caller's slow path, not a read of the next page.
    assert_eq!(span.read_u8(PAGE), None);
    assert_eq!(span.read_value(PAGE - 1, Width::U16), None);
    assert_eq!(span.read_value(u64::MAX, Width::U16), None);
}

#[test]
fn a_span_sees_a_store_made_after_it_was_taken() {
    // The bytes are read live, never copied: self-modifying code needs no
    // invalidation because there is nothing to invalidate.
    let space = space();
    space
        .topology()
        .map(Region::ram("ram", Arc::new(RamStore::new(PAGE))), 0)
        .unwrap();
    let span = space.direct_span(0, PAGE, Perms::READ).unwrap();
    assert_eq!(span.read_u8(0x10), Some(0));
    space
        .write(0x10, Width::U8, 0xc3, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(span.read_u8(0x10), Some(0xc3));
}

#[test]
fn rom_is_direct_and_keeps_its_byte_order() {
    let space = space();
    let image: Vec<u8> = (0..=255u8).collect();
    let rom = Arc::new(RomStore::new(image));
    space
        .topology()
        .map(Region::rom("rom", rom, RomWrite::Ignore), 0xf000)
        .unwrap();
    let span = space.direct_span(0xf000, 0x100, Perms::READ).unwrap();
    assert_eq!(span.read_u8(0x42), Some(0x42));
    assert_eq!(
        span.read_value(0x10, Width::U32),
        space.read(0xf010, Width::U32, MemAttrs::DEFAULT).ok()
    );
    assert_eq!(span.endian(), space.endian_at(0xf000));
}

#[test]
fn a_retopology_moves_the_generation_a_span_carries() {
    let space = space();
    space
        .topology()
        .map(Region::ram("a", Arc::new(RamStore::new(PAGE))), 0)
        .unwrap();
    let span = space.direct_span(0, PAGE, Perms::READ).unwrap();
    space
        .topology()
        .map(Region::ram("b", Arc::new(RamStore::new(PAGE))), PAGE)
        .unwrap();
    assert_ne!(
        span.generation(),
        space.generation(),
        "the holder's one validity test must fail after a remap"
    );
}

#[test]
fn everything_the_slow_path_still_has_to_decide_is_refused() {
    let space = space();
    let ram = patterned_ram(2 * PAGE);
    let region: RegionRef = Region::ram("ram", Arc::clone(&ram)).into();
    let window = Region::alias("bank", region.clone(), 0, PAGE).unwrap();
    let mirror = Region::mirror("mirror", region.clone(), 4 * PAGE).unwrap();
    {
        let mut t = space.topology();
        t.map(region, 0).unwrap();
        t.map(window, 0x1_0000).unwrap();
        t.map(mirror, 0x2_0000).unwrap();
        t.map(Region::io("dev", PAGE, Arc::new(Dev)), 0x3_0000)
            .unwrap();
        t.map_with_perms(
            Region::ram("wo", Arc::new(RamStore::new(PAGE))),
            0x4_0000,
            Perms::WRITE,
        )
        .unwrap();
        t.map_with_perms(
            Region::ram("rw", Arc::new(RamStore::new(PAGE))),
            0x5_0000,
            Perms::RW,
        )
        .unwrap();
    }
    // The control: the same store, mapped plainly.
    assert!(space.direct_span(0, PAGE, Perms::READ).is_some());
    // A span that runs off the end of its entry.
    assert!(space.direct_span(PAGE, 2 * PAGE, Perms::READ).is_none());
    // Nothing mapped.
    assert!(space.direct_span(0x8_0000, PAGE, Perms::READ).is_none());
    // A bank-switched window slides without moving the generation.
    assert!(space.direct_span(0x1_0000, PAGE, Perms::READ).is_none());
    // A mirror wraps its offset every period — two pages here, four
    // pages of window — and a span that crosses a wrap is refused. One
    // that lies inside a period is plain memory, and reads as the space.
    assert!(
        space
            .direct_span(0x2_0000 + PAGE, 2 * PAGE, Perms::READ)
            .is_none()
    );
    assert!(space.direct_span(0x2_0000, 4 * PAGE, Perms::READ).is_none());
    for (at, len) in [
        (0, PAGE),
        (PAGE, PAGE),
        (2 * PAGE, 2 * PAGE),
        (3 * PAGE, PAGE),
    ] {
        let span = space
            .direct_span(0x2_0000 + at, len, Perms::READ)
            .unwrap_or_else(|| panic!("{len:#x} at {at:#x} is inside one period"));
        for off in [0, 1, 0x7fd, len - 8, len - 1] {
            assert_eq!(
                span.read_u8(off).map(u64::from),
                space
                    .read(0x2_0000 + at + off, Width::U8, MemAttrs::DEFAULT)
                    .ok(),
                "byte {off:#x} of the span at {at:#x}"
            );
        }
        assert_eq!(
            span.read_value(len - 8, Width::U64),
            space
                .read(0x2_0000 + at + len - 8, Width::U64, MemAttrs::DEFAULT)
                .ok()
        );
    }
    // A device is a call, every time.
    assert!(space.direct_span(0x3_0000, PAGE, Perms::READ).is_none());
    // A mapping that does not grant the direction.
    assert!(space.direct_span(0x4_0000, PAGE, Perms::READ).is_none());
    // A fetch is checked for EXEC and nothing else.
    assert!(space.direct_span(0x5_0000, PAGE, Perms::READ).is_some());
    assert!(space.direct_span(0x5_0000, PAGE, Perms::EXEC).is_none());
    // And the span cannot write, so it will not pretend to have checked.
    assert!(space.direct_span(0, PAGE, Perms::RW).is_none());
    assert!(space.direct_span(0, 0, Perms::READ).is_none());
    assert!(space.direct_span(u64::MAX, 2, Perms::READ).is_none());
}

/// A space with one of everything a read can land on: RAM, a ROM, a
/// device, a read-protected page, a banked window and a hole. The window
/// is handed back so a test can slide it.
fn mixed() -> (AddressSpace, RegionRef) {
    let space = space();
    let ram: RegionRef = Region::ram("ram", patterned_ram(4 * PAGE)).into();
    let window: RegionRef = Region::alias("bank", ram.clone(), PAGE, PAGE)
        .unwrap()
        .into();
    let image: Vec<u8> = (0..2 * PAGE).map(|i| (i * 13) as u8).collect();
    {
        let mut t = space.topology();
        t.map(ram, 0).unwrap();
        t.map(
            Region::rom("rom", Arc::new(RomStore::new(image)), RomWrite::Ignore),
            0x1_0000,
        )
        .unwrap();
        t.map(Region::io("dev", PAGE, Arc::new(Dev)), 0x2_0000)
            .unwrap();
        t.map_with_perms(
            Region::ram("wo", Arc::new(RamStore::new(PAGE))),
            0x3_0000,
            Perms::WRITE,
        )
        .unwrap();
        t.map(window.clone(), 0x4_0000).unwrap();
        // Readable and not executable: a load is served and a fetch of
        // the same page is the space's to refuse.
        t.map_with_perms(Region::ram("rw", patterned_ram(PAGE)), 0x5_0000, Perms::RW)
            .unwrap();
    }
    (space, window)
}

/// Every address the cache is asked about, at every width, against the
/// space itself — values and errors both.
fn agree(cache: &mut ReadCache, space: &AddressSpace) {
    // Several of these share a set: pages 0, 32, 64 and 128.
    let bases = [
        0, PAGE, 0x1_0000, 0x2_0000, 0x3_0000, 0x4_0000, 0x5_0000, 0x8_0000,
    ];
    // A fetch is checked for a different permission and must not be
    // answered from a slot a load filled.
    let fetch = MemAttrs::DEFAULT.with_purpose(crate::space::AccessPurpose::FETCH);
    for attrs in [MemAttrs::DEFAULT, fetch] {
        for base in bases {
            // The page's first bytes, its last ones, and the widths that
            // run off its end into whatever is next.
            for at in [0, 1, 0x7fd, PAGE - 8, PAGE - 4, PAGE - 2, PAGE - 1] {
                for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
                    let addr = base + at;
                    assert_eq!(
                        cache.read(space, addr, width, attrs),
                        space.read(addr, width, attrs),
                        "{width:?} at {addr:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_cache_reads_what_the_space_reads_errors_included() {
    let (space, _) = mixed();
    let mut cache = ReadCache::new();
    // Twice: once filling, once answering from what was filled.
    agree(&mut cache, &space);
    agree(&mut cache, &space);
}

#[test]
fn the_cache_follows_a_store_a_remap_and_a_bank_switch() {
    let (space, window) = mixed();
    let mut cache = ReadCache::new();
    agree(&mut cache, &space);
    // A store is seen because nothing was copied.
    space
        .write(0x10, Width::U32, 0xdead_beef, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        cache.read(&space, 0x10, Width::U32, MemAttrs::DEFAULT),
        Ok(0xdead_beef)
    );
    // A bank switch moves no generation at all, which is why a banked
    // page was never cached in the first place.
    let generation = space.generation();
    let before = cache.read(&space, 0x4_0000, Width::U32, MemAttrs::DEFAULT);
    space.rebase(&window, 2 * PAGE).unwrap();
    assert_eq!(space.generation(), generation);
    let after = cache.read(&space, 0x4_0000, Width::U32, MemAttrs::DEFAULT);
    assert_ne!(
        before, after,
        "the window slid and the cache did not see it"
    );
    agree(&mut cache, &space);
    // A remap moves the generation every slot is checked against.
    space
        .topology()
        .map_with_priority(Region::ram("over", patterned_ram(PAGE)), 0x1_0000, 1)
        .unwrap();
    assert_ne!(space.generation(), generation);
    agree(&mut cache, &space);
}

/// The two patterns that used to refill a slot on every access, and no
/// longer fill one at all once the pages are in: a fetch and a load of
/// one page, and two pages that share an index.
#[test]
fn a_page_is_filled_once_for_fetches_and_loads_and_two_share_a_set() {
    let (space, _) = mixed();
    let fetch = MemAttrs::DEFAULT.with_purpose(crate::space::AccessPurpose::FETCH);
    let load = MemAttrs::DEFAULT;
    let mut cache = ReadCache::new();
    let same = |cache: &mut ReadCache, addr: u64, attrs: MemAttrs| {
        assert_eq!(
            cache.read(&space, addr, Width::U32, attrs),
            space.read(addr, Width::U32, attrs),
            "{addr:#x}, {attrs:?}"
        );
    };

    // Code and the literal pool beside it.
    for i in 0..64 {
        same(&mut cache, i * 4, fetch);
        same(&mut cache, 0x800 + i * 8, load);
    }
    assert_eq!(cache.fills, 1, "one page, asked for two permissions");

    // A page that grants the one and not the other is still one fill:
    // the refusal is the space's, every time, and is not a miss.
    for _ in 0..8 {
        same(&mut cache, 0x5_0010, load);
        same(&mut cache, 0x5_0010, fetch);
    }
    assert!(space.read(0x5_0010, Width::U32, fetch).is_err());
    assert_eq!(cache.fills, 2);

    // Pages 0, 32 and 64 index one set. Two of them by turns stay put...
    for _ in 0..8 {
        same(&mut cache, 0x10, fetch);
        same(&mut cache, 0x2_0010, load);
    }
    assert_eq!(cache.fills, 3, "page 32 came in beside page 0");
    // ...and a third takes the place of the one found longest ago, which
    // is page 0: page 32 is still there, and page 0 has to come back.
    same(&mut cache, 0x4_0010, load);
    assert_eq!(cache.fills, 4);
    same(&mut cache, 0x2_0010, load);
    assert_eq!(cache.fills, 4, "the newer of the two was kept");
    same(&mut cache, 0x10, fetch);
    assert_eq!(cache.fills, 5, "the older was the one evicted");

    // A span is never handed out for a request that includes a write,
    // whatever the mapping grants.
    assert!(cache.span_at(&space, 0x10, Perms::READ).is_some());
    assert!(cache.span_at(&space, 0x10, Perms::EXEC).is_some());
    assert!(cache.span_at(&space, 0x10, Perms::RW).is_none());
    assert!(cache.span_at(&space, 0x10, Perms::WRITE).is_none());
    assert!(cache.span_at(&space, 0x5_0010, Perms::EXEC).is_none());
    assert!(cache.span_at(&space, 0x3_0010, Perms::READ).is_none());
}

/// Both ways of a set are checked against the generation, so a remap is
/// seen by a page in the second as by one in the first.
#[test]
fn a_remap_is_seen_by_both_ways_of_a_set() {
    let space = space();
    let fill = |byte: u8| {
        let ram = Arc::new(RamStore::new(PAGE));
        ram.fill(0, PAGE, byte).unwrap();
        ram
    };
    let ids: Vec<_> = {
        let mut t = space.topology();
        [(0u64, 0x11u8), (0x2_0000, 0x22)]
            .into_iter()
            .map(|(at, byte)| t.map(Region::ram("ram", fill(byte)), at).unwrap())
            .collect()
    };
    let at = MemAttrs::DEFAULT;
    let mut cache = ReadCache::new();
    assert_eq!(cache.read(&space, 0, Width::U8, at), Ok(0x11));
    assert_eq!(cache.read(&space, 0x2_0000, Width::U8, at), Ok(0x22));
    assert_eq!(cache.fills, 2);
    // Swap the stores behind both pages in one retopology.
    {
        let mut t = space.topology();
        for id in ids {
            t.unmap(id).unwrap();
        }
        t.map(Region::ram("ram", fill(0x33)), 0).unwrap();
        t.map(Region::ram("ram", fill(0x44)), 0x2_0000).unwrap();
    }
    // Second way first: it is the one a one-way check would have missed.
    assert_eq!(cache.read(&space, 0, Width::U8, at), Ok(0x33));
    assert_eq!(cache.read(&space, 0x2_0000, Width::U8, at), Ok(0x44));
    assert_eq!(cache.fills, 4);
}

#[test]
fn a_cloned_or_cleared_cache_is_empty_and_still_right() {
    let (space, _) = mixed();
    let mut cache = ReadCache::new();
    agree(&mut cache, &space);
    let mut copy = cache.clone();
    assert!(copy.slots.is_empty(), "derived state is not copied");
    agree(&mut copy, &space);
    cache.clear();
    assert!(cache.slots.is_empty());
    agree(&mut cache, &space);
}

fn exclusive_space() -> (Arc<AddressSpace>, Arc<RamStore>, MonitorSlot) {
    let space = Arc::new(space());
    let ram = Arc::new(RamStore::new(PAGE));
    {
        let mut map = space.topology();
        map.map(Region::ram("ram", ram.clone()), 0).unwrap();
        map.map(Region::io("device", PAGE, Arc::new(Dev)), PAGE)
            .unwrap();
    }
    let slot = MonitorSlot::new(space.clone(), 4).unwrap();
    (space, ram, slot)
}

#[test]
fn an_exclusive_commit_rechecks_the_slot_even_if_the_value_matches() {
    let (space, ram, slot) = exclusive_space();
    let sibling = MonitorSlot::new(space.clone(), 4).unwrap();
    for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
        for first in [0, 5] {
            slot.reserve(0);
            assert!(slot.holds());
            // A successful speculative check in the CPU followed by a
            // same-value store or A -> B -> A before the actual commit.
            space.write(0, width, first, MemAttrs::DEFAULT).unwrap();
            if first != 0 {
                space.write(0, width, 0, MemAttrs::DEFAULT).unwrap();
            }
            let _bus = space.bus_lock().acquire();
            assert_eq!(
                space.view().store_exclusive_ram(&slot, 0, width, 0, 9),
                Some(Ok(false))
            );
            assert_eq!(ram.read_u8(0), Ok(0));
        }
        slot.reserve(0);
        sibling.reserve(8);
        let _bus = space.bus_lock().acquire();
        assert_eq!(
            space.view().store_exclusive_ram(&slot, 0, width, 0, 9),
            Some(Ok(true))
        );
        assert!(!slot.holds() && !sibling.holds());
        assert_eq!(ram.read_u8(0), Ok(9));
        ram.write_u8(0, 0).unwrap();
    }
}

#[test]
fn a_pair_checks_both_elements_and_its_entire_mapping_before_storing() {
    let (space, ram, slot) = exclusive_space();
    let other = Arc::new(AddressSpace::new("other", 32));
    let foreign = MonitorSlot::new(other, 4).unwrap();
    let _bus = space.bus_lock().acquire();
    let view = space.view();
    for width in [Width::U32, Width::U64] {
        let pair = |slot, addr, old| view.store_exclusive_pair_ram(slot, addr, width, old, [3, 4]);
        foreign.reserve(0);
        slot.reserve(0);
        assert_eq!(pair(&foreign, 0, [0, 0]), Some(Ok(false)));
        assert_eq!(pair(&slot, 16, [0, 0]), Some(Ok(false)));
        assert_eq!(pair(&slot, 1, [0, 0]), None);
        assert_eq!(pair(&slot, PAGE, [0, 0]), None);
        assert_eq!(pair(&slot, PAGE - width.bytes(), [0, 0]), None);
        for old in [[0, 1], [1, 0]] {
            slot.reserve(0);
            assert_eq!(pair(&slot, 0, old), Some(Ok(false)));
            assert!(!slot.holds());
            assert_eq!(ram.dirty_page_count(), 0);
        }
        slot.reserve(0);
        assert_eq!(pair(&slot, 0, [0, 0]), Some(Ok(true)));
        assert!(!slot.holds());
        assert_eq!(ram.read_value(0, width, Endian::Little), Ok(3));
        assert_eq!(ram.read_value(width.bytes(), width, Endian::Little), Ok(4));
        assert_eq!(ram.dirty_page_count(), 1);
        ram.fill(0, 16, 0).unwrap();
        ram.clear_dirty();
    }
}

#[cfg(all(feature = "std", not(target_family = "wasm")))]
#[test]
fn a_reader_never_observes_a_partially_committed_pair() {
    const N: usize = 50_000;
    let (space, ram, slot) = exclusive_space();
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for _ in 0..N {
                let mut buf = [0; 16];
                ram.read_at(0, &mut buf).unwrap();
                assert!(buf == [0; 16] || buf == [0xff; 16]);
            }
        });
        start.wait();
        let mut old = 0;
        for _ in 0..N {
            let _bus = space.bus_lock().acquire();
            slot.reserve(0);
            assert_eq!(
                space
                    .view()
                    .store_exclusive_pair_ram(&slot, 0, Width::U64, [old; 2], [!old; 2],),
                Some(Ok(true))
            );
            old = !old;
        }
    });
}

/// Release a waiting plain writer after the monitor's final check. Its
/// leading notification must wait for this commit. Recording the order by
/// the final value also covers the case where the plain store writes zero,
/// the value the load-exclusive saw.
#[cfg(all(feature = "std", not(target_family = "wasm")))]
#[test]
fn a_same_value_store_after_the_final_check_lands_after_the_commit() {
    let (space, ram, slot) = exclusive_space();
    let start = std::sync::Barrier::new(2);
    slot.reserve(0);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            space.write(0, Width::U32, 0, MemAttrs::DEFAULT).unwrap();
        });
        let monitor = space.monitor();
        let result = monitor.commit_ram(&slot, 0, 4, || {
            start.wait();
            ram.write_value(0, Width::U32, 1, Endian::Little)?;
            Ok(true)
        });
        assert_eq!(result, Ok(true));
    });
    assert_eq!(ram.read_value(0, Width::U32, Endian::Little), Ok(0));
    assert_eq!(space.monitor().outstanding(), 0);
}

#[test]
fn an_atomic_update_declines_a_mapping_with_a_separate_write_target() {
    use crate::space::Mapping;

    let space = Arc::new(space());
    let read = Arc::new(RamStore::new(PAGE));
    let write = Arc::new(RamStore::new(PAGE));
    {
        let mut map = space.topology();
        map.map(Region::ram("read", read.clone()), 0).unwrap();
        map.map_with(
            Mapping::new(Arc::new(Region::ram("write", write.clone())), 0)
                .with_priority(1)
                .with_perms(Perms::WRITE),
        )
        .unwrap();
    }
    let slot = MonitorSlot::new(space.clone(), 4).unwrap();
    slot.reserve(0);
    let _bus = space.bus_lock().acquire();
    let view = space.view();
    let entry = view.flat_view().entry(view.locate(0).unwrap()).unwrap();
    assert!(entry.write_to().is_some());
    assert_eq!(view.update_ram(0, Width::U8, |_| 1), None);
    assert_eq!(view.store_exclusive_ram(&slot, 0, Width::U8, 0, 1), None);
    assert_eq!(
        view.store_exclusive_pair_ram(&slot, 0, Width::U32, [0, 0], [1, 1]),
        None
    );
    assert!(slot.holds());
    assert_eq!(read.read_u8(0), Ok(0));
    assert_eq!(write.read_u8(0), Ok(0));
}
