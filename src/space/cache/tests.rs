use super::*;
use crate::core::BusError;
use crate::core::space::{AccessPurpose, MemOps, Region, RomWrite};

const AT: MemAttrs = MemAttrs::DEFAULT;

fn fetch() -> MemAttrs {
    AT.with_purpose(AccessPurpose::FETCH)
}

fn filled(len: u64, byte: u8) -> Arc<RamStore> {
    let store = Arc::new(RamStore::new(len));
    store.fill(0, len, byte).unwrap();
    store.clear_dirty();
    store
}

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

/// Load, fetch and store at `addr` until each kind's memo is on the span
/// there, and say so.
fn warm(cache: &mut AccessCache, space: &AddressSpace, addr: u64) {
    for _ in 0..2 {
        cache.read(space, addr, Width::U32, AT).unwrap();
        cache.read(space, addr, Width::U32, fetch()).unwrap();
        let v = cache.read(space, addr, Width::U8, AT).unwrap();
        cache.write(space, addr, Width::U8, v, AT).unwrap();
    }
    for (kind, last) in [
        ("load", &cache.loads[0]),
        ("fetch", &cache.fetches),
        ("store", &cache.stores),
    ] {
        assert!(last.holds(addr), "the {kind} memo is not on {addr:#x}");
    }
}

/// Every address near `base`, at every width, as a load and as a fetch:
/// the cache against the space it fronts, values and errors both.
fn agree(cache: &mut AccessCache, space: &AddressSpace, base: u64, span: u64) {
    for attrs in [AT, fetch(), MemAttrs::DEBUG] {
        for addr in base.saturating_sub(9)..base + span + 9 {
            for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
                assert_eq!(
                    cache.read(space, addr, width, attrs),
                    space.read(addr, width, attrs),
                    "{width:?} at {addr:#x}, {attrs:?}"
                );
                // And through the entry point that is told the kind.
                let typed = if attrs.read_perm().contains(Perms::EXEC) {
                    cache.fetch(space, addr, width, attrs)
                } else {
                    cache.load(space, addr, width, attrs)
                };
                assert_eq!(
                    typed,
                    space.read(addr, width, attrs),
                    "typed, {width:?} at {addr:#x}, {attrs:?}"
                );
            }
        }
    }
}

/// A register block that counts what reaches it and keeps the last
/// bytes written, and honours a debug access.
#[derive(Debug, Default)]
struct Counted {
    reads: ::core::sync::atomic::AtomicU32,
    writes: ::core::sync::atomic::AtomicU32,
    last: ::core::sync::atomic::AtomicU64,
}

impl Counted {
    fn reads(&self) -> u32 {
        self.reads.load(::core::sync::atomic::Ordering::Relaxed)
    }

    fn writes(&self) -> u32 {
        self.writes.load(::core::sync::atomic::Ordering::Relaxed)
    }

    fn last(&self) -> u64 {
        self.last.load(::core::sync::atomic::Ordering::Relaxed)
    }
}

impl MemOps for Counted {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        use ::core::sync::atomic::Ordering::Relaxed;
        if !attrs.debug {
            self.reads.fetch_add(1, Relaxed);
        }
        for (i, b) in dst.iter_mut().enumerate() {
            *b = (offset as u8).wrapping_add(i as u8);
        }
        Ok(())
    }

    fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        use ::core::sync::atomic::Ordering::Relaxed;
        if !attrs.debug {
            self.writes.fetch_add(1, Relaxed);
            let mut v = offset << 32;
            for (i, b) in src.iter().enumerate().take(4) {
                v |= u64::from(*b) << (8 * i);
            }
            self.last.store(v, Relaxed);
        }
        Ok(())
    }
}

/// RAM at `0x1000`, three devices at `0x2000`, `0x3000` and `0x4000`,
/// and RAM again at `0x5000`, each `0x100` bytes.
fn seated() -> (
    Arc<AddressSpace>,
    [Arc<Counted>; 3],
    super::super::MappingId,
) {
    let space = Arc::new(AddressSpace::new("mem", 32));
    let devs = [
        Arc::new(Counted::default()),
        Arc::new(Counted::default()),
        Arc::new(Counted::default()),
    ];
    let first = {
        let mut t = space.topology();
        t.map(Region::ram("low", filled(0x100, 0x11)), 0x1000)
            .unwrap();
        let first = t
            .map(Region::io("a", 0x100, devs[0].clone()), 0x2000)
            .unwrap();
        t.map(Region::io("b", 0x100, devs[1].clone()), 0x3000)
            .unwrap();
        t.map(Region::io("c", 0x100, devs[2].clone()), 0x4000)
            .unwrap();
        t.map(Region::ram("high", filled(0x100, 0x22)), 0x5000)
            .unwrap();
        first
    };
    (space, devs, first)
}

/// What a seat is for: the second access of a kind to a device goes
/// straight to its entry, and is the access the space would have made —
/// the device sees each one once, a debug access not at all, and a kind
/// of access has its own seats.
#[test]
fn a_seat_takes_an_access_to_its_device_and_each_kind_has_its_own() {
    let (space, devs, _) = seated();
    let mut cache = AccessCache::new();

    // Nothing seated until the space has answered.
    assert!(!cache.load_seats[0].holds(0x2000));
    for k in 0..3u32 {
        assert_eq!(cache.read(&space, 0x2010, Width::U16, AT), Ok(0x1110));
        assert_eq!(devs[0].reads(), k + 1);
    }
    let seat = cache.load_seats[0];
    assert_eq!((seat.start, seat.len), (0x2000, 0x100));
    assert_eq!(space.locate(0x2000), Some(seat.index));
    assert!(seat.holds(0x2000) && seat.holds(0x20ff));
    assert!(!seat.holds(0x1fff) && !seat.holds(0x2100));

    // A debug access through the seat is still a debug access.
    assert_eq!(
        cache.read(&space, 0x2010, Width::U16, MemAttrs::DEBUG),
        Ok(0x1110)
    );
    assert_eq!(devs[0].reads(), 3);

    // A fetch and a store are seated on their own, and move no other
    // kind's seat.
    assert!(!cache.fetch_seat.holds(0x3000) && !cache.store_seats[0].holds(0x4000));
    for _ in 0..2 {
        assert_eq!(cache.read(&space, 0x3004, Width::U8, fetch()), Ok(4));
        cache
            .write(&space, 0x4008, Width::U32, 0xdead_beef, AT)
            .unwrap();
    }
    assert_eq!((devs[1].reads(), devs[2].writes()), (2, 2));
    assert_eq!(devs[2].last(), (8 << 32) | 0xdead_beef);
    assert!(cache.fetch_seat.holds(0x3000) && cache.store_seats[0].holds(0x4000));
    assert!(cache.load_seats[0].holds(0x2000) && !cache.load_seats[0].holds(0x3000));
    assert_eq!(cache.load_seats[1].len, 0);
    assert_eq!(cache.store_seats[1].len, 0);

    // The typed entry points use the same seats.
    assert_eq!(cache.load(&space, 0x2010, Width::U16, AT), Ok(0x1110));
    assert_eq!(cache.fetch(&space, 0x3004, Width::U8, fetch()), Ok(4));
    assert_eq!((devs[0].reads(), devs[1].reads()), (4, 3));

    // Two devices by turns settle in the two seats and neither moves; a
    // third pushes the older one out.
    for _ in 0..3 {
        cache.read(&space, 0x2000, Width::U8, AT).unwrap();
        cache.read(&space, 0x3000, Width::U8, AT).unwrap();
    }
    assert!(cache.load_seats[0].holds(0x3000) && cache.load_seats[1].holds(0x2000));
    cache.read(&space, 0x4000, Width::U8, AT).unwrap();
    assert!(cache.load_seats[0].holds(0x4000) && cache.load_seats[1].holds(0x3000));
    for _ in 0..3 {
        cache.write(&space, 0x2000, Width::U8, 1, AT).unwrap();
        cache.write(&space, 0x4000, Width::U8, 2, AT).unwrap();
    }
    assert!(cache.store_seats[0].holds(0x2000) && cache.store_seats[1].holds(0x4000));

    // A span is not offered where a seat says a device is, and plain
    // memory is unaffected by any of it.
    assert!(cache.fetch_span(&space, 0x3000).is_none());
    assert!(cache.load_span(&space, 0x4000).is_none());
    assert!(cache.span_at(&space, 0x4000, Perms::RX).is_none());
    assert!(cache.load_span(&space, 0x1000).is_some());
    for base in [0x1000, 0x2000, 0x3000, 0x4000, 0x5000] {
        agree(&mut cache, &space, base, 0x100);
    }
}

/// A seat's invalidation, both halves of it. It goes with the map, on
/// the generation compare every access makes first; and the space
/// believes one only under its own guard, so a seat that outlived its
/// topology — or was never true — costs the shortcut and nothing else.
#[test]
fn a_seat_does_not_outlive_the_topology_it_indexes() {
    let (space, devs, first) = seated();
    let mut cache = AccessCache::new();
    for _ in 0..2 {
        cache.read(&space, 0x2000, Width::U8, AT).unwrap();
        cache.read(&space, 0x2000, Width::U8, fetch()).unwrap();
        cache.write(&space, 0x2000, Width::U8, 0, AT).unwrap();
    }
    let stale = cache.load_seats[0];
    assert!(stale.holds(0x2000) && cache.fetch_seat.holds(0x2000));
    assert!(cache.store_seats[0].holds(0x2000));
    let seen = (devs[0].reads(), devs[0].writes());

    // While a retopology holds the space the seat answers what the space
    // answers, and the device is not reached.
    {
        let _open = space.topology();
        assert_eq!(
            cache.read(&space, 0x2000, Width::U8, AT),
            Err(BusError::Retry)
        );
        assert_eq!(
            cache.write(&space, 0x2000, Width::U8, 0, AT),
            Err(BusError::Retry)
        );
        assert_eq!(
            space.read_in(&stale, 0x2000, Width::U8, AT),
            Err(BusError::Retry)
        );
    }
    assert_eq!((devs[0].reads(), devs[0].writes()), seen);

    // RAM where the device was: every index after it has moved, and the
    // seat's own now names something else.
    let ram = filled(0x100, 0x77);
    {
        let mut t = space.topology();
        t.unmap(first).unwrap();
        t.map(Region::ram("was-a-device", ram.clone()), 0x2000)
            .unwrap();
        t.map(Region::ram("below", filled(0x100, 0x66)), 0x800)
            .unwrap();
    }
    assert_ne!(space.locate(0x2000), Some(stale.index));
    assert_eq!(cache.read(&space, 0x2000, Width::U8, AT), Ok(0x77));
    assert_eq!(cache.read(&space, 0x2000, Width::U8, fetch()), Ok(0x77));
    cache.write(&space, 0x2001, Width::U8, 0x78, AT).unwrap();
    assert_eq!(ram.read_u8(1), Ok(0x78));
    assert_eq!((devs[0].reads(), devs[0].writes()), seen);
    // Dropped, not merely unused.
    assert_eq!(cache.load_seats[0].len, 0);
    assert_eq!(cache.fetch_seat.len, 0);
    assert_eq!(cache.store_seats[0].len, 0);

    // Handed to the space all the same, the stale seat is the plain
    // access: the entry it names does not hold the address.
    assert_eq!(space.read_in(&stale, 0x2000, Width::U8, AT), Ok(0x77));
    space.write_in(&stale, 0x2002, Width::U8, 0x79, AT).unwrap();
    assert_eq!(ram.read_u8(2), Ok(0x79));
    assert_eq!((devs[0].reads(), devs[0].writes()), seen);

    // So is a seat on any entry at all, for any address: nothing along
    // the way trusts the address to be in the entry it was handed.
    let view = space.view();
    for wrong in 0..view.flat_view().len() {
        let entry = view.flat_view().entry(wrong).unwrap();
        let forged = Seat::of(entry, wrong);
        for addr in [0x0fff, 0x1000, 0x2000, 0x3000, 0x30ff, 0x5000, 0x9000] {
            for width in [Width::U8, Width::U32] {
                assert_eq!(
                    space.read_in(&forged, addr, width, MemAttrs::DEBUG),
                    space.read(addr, width, MemAttrs::DEBUG),
                    "entry {wrong} for {addr:#x}"
                );
                // A store, to whichever of the devices and RAMs it is,
                // read back through the space.
                let wrote = space.write_in(&forged, addr, width, wrong as u64 + 1, AT);
                assert_eq!(wrote.is_ok(), space.read(addr, width, AT).is_ok());
                if (0x1000..0x1100).contains(&addr) || (0x5000..0x5100).contains(&addr) {
                    assert_eq!(space.read(addr, width, AT), Ok(wrong as u64 + 1));
                }
            }
        }
    }
    drop(view);
    assert_eq!(devs[1].writes(), 4 * view_len(&space));
    let forged = Seat {
        index: usize::MAX,
        ..cache.load_seats[0]
    };
    assert_eq!(space.read_in(&forged, 0x3000, Width::U8, AT), Ok(0));
    let before = devs[1].writes();
    space.write_in(&forged, 0x3000, Width::U8, 5, AT).unwrap();
    assert_eq!(devs[1].writes(), before + 1);
}

fn view_len(space: &AddressSpace) -> u32 {
    space.view().flat_view().len() as u32
}

/// A seat is taken only where the map has nothing: an access the map
/// turned away for its own reasons — it runs off the end of a region,
/// the mapping withholds the permission — must not send the accesses
/// the map does serve there round by the space.
#[test]
fn a_seat_is_not_taken_on_memory_the_map_serves() {
    let space = AddressSpace::new("mem", 32);
    let dev = Arc::new(Counted::default());
    {
        let mut t = space.topology();
        t.map(Region::ram("ram", filled(0x100, 0x11)), 0x1000)
            .unwrap();
        t.map(Region::io("dev", 0x100, dev.clone()), 0x1100)
            .unwrap();
        t.map_with_perms(Region::ram("ro", filled(0x100, 0x22)), 0x2000, Perms::READ)
            .unwrap();
    }
    let mut cache = AccessCache::new();
    // Out of RAM into the device: the space splits it, and it starts in
    // a span.
    assert_eq!(
        cache.read(&space, 0x10fe, Width::U32, AT),
        space.read(0x10fe, Width::U32, AT)
    );
    assert!(cache.read(&space, 0x10fe, Width::U32, AT).is_ok());
    // A store and a fetch the mapping refuses.
    assert_eq!(
        cache.write(&space, 0x2000, Width::U8, 0, AT),
        Err(BusError::Protected)
    );
    assert_eq!(
        cache.read(&space, 0x2000, Width::U8, fetch()),
        Err(BusError::Protected)
    );
    for seat in [
        &cache.fetch_seat,
        &cache.load_seats[0],
        &cache.load_seats[1],
        &cache.store_seats[0],
        &cache.store_seats[1],
    ] {
        assert_eq!(seat.len, 0, "{seat:?}");
    }
    // The device proper is seated, and an access that starts in it and
    // runs off its end into nothing is the space's refusal.
    cache.read(&space, 0x1100, Width::U8, AT).unwrap();
    assert!(cache.load_seats[0].holds(0x11ff));
    assert_eq!(
        cache.read(&space, 0x11fe, Width::U32, AT),
        space.read(0x11fe, Width::U32, AT)
    );
    assert!(cache.read(&space, 0x11fe, Width::U32, AT).is_err());
    for base in [0x1000, 0x1100, 0x2000] {
        agree(&mut cache, &space, base, 0x100);
    }
}

/// A bank-switched window is not in the map — its offset moves without
/// a new generation — so it is seated, and a seat must see every rebase:
/// the offset is read under the guard at each access, never copied out.
#[test]
fn a_seat_on_a_banked_window_follows_every_rebase() {
    use crate::core::space::RegionRef;
    let bytes: alloc::vec::Vec<u8> = (0..4u8)
        .flat_map(|bank| ::core::iter::repeat_n(bank, 0x100))
        .collect();
    let rom: RegionRef =
        Region::rom("prg", Arc::new(RomStore::new(bytes)), RomWrite::Ignore).into();
    let window: RegionRef = Region::alias("bank", rom, 0, 0x100).unwrap().into();
    let ram: RegionRef = Region::ram("banked-ram", Arc::new(RamStore::new(0x400))).into();
    let ram_window: RegionRef = Region::alias("ram-bank", ram, 0, 0x100).unwrap().into();
    let space = AddressSpace::new("cpu", 16);
    {
        let mut t = space.topology();
        t.map(Region::ram("zp", filled(0x100, 0xee)), 0).unwrap();
        t.map(window.clone(), 0x8000).unwrap();
        t.map(ram_window.clone(), 0x9000).unwrap();
    }
    let mut cache = AccessCache::new();
    let generation = space.generation();
    for round in 0..3u64 {
        for bank in 0..4u64 {
            space.rebase(&window, bank * 0x100).unwrap();
            space.rebase(&ram_window, bank * 0x100).unwrap();
            assert_eq!(cache.read(&space, 0x8010, Width::U8, AT), Ok(bank));
            assert_eq!(cache.read(&space, 0x8010, Width::U8, fetch()), Ok(bank));
            let value = round * 4 + bank + 1;
            cache.write(&space, 0x9020, Width::U8, value, AT).unwrap();
            assert_eq!(cache.read(&space, 0x9020, Width::U8, AT), Ok(value));
            assert_eq!(space.read(0x9020, Width::U8, AT), Ok(value));
        }
    }
    assert_eq!(space.generation(), generation);
    assert!(cache.fetch_seat.holds(0x8010) && cache.store_seats[0].holds(0x9020));
    assert!(cache.load_seats.iter().any(|s| s.holds(0x8010)));
}

/// A store through a seat tells the exclusive monitor what a store
/// through the space tells it: a reservation over the bytes is gone
/// afterwards, and a debug store leaves it alone.
#[test]
fn a_store_through_a_seat_breaks_a_reservation_and_a_debug_one_does_not() {
    use crate::core::space::MonitorSlot;
    let (space, devs, _) = seated();
    let slot = MonitorSlot::new(Arc::clone(&space), 4).unwrap();
    let mut cache = AccessCache::new();
    cache.write(&space, 0x2000, Width::U32, 1, AT).unwrap();
    assert!(cache.store_seats[0].holds(0x2000));

    slot.reserve(0x2040);
    cache
        .write(&space, 0x2040, Width::U32, 2, MemAttrs::DEBUG)
        .unwrap();
    assert!(slot.holds(), "a debug store dropped a reservation");
    assert_eq!(devs[0].writes(), 1);
    cache.write(&space, 0x2080, Width::U32, 3, AT).unwrap();
    assert!(slot.holds(), "a store elsewhere dropped a reservation");
    cache.write(&space, 0x2040, Width::U32, 4, AT).unwrap();
    assert!(!slot.holds(), "a store over a reservation kept it");
    assert_eq!(devs[0].writes(), 3);
}

/// The invalidation a memo has: it goes with the map, on the generation
/// compare. Each retopology here leaves the stale memo *wrong* in a
/// different way — its index names another store, its reach covers bytes
/// that are gone, its permission has been withdrawn — so an access that
/// trusted it would be seen.
#[test]
fn a_memo_does_not_outlive_the_map_it_indexes() {
    let space = AddressSpace::new("mem", 32);
    let (a, low) = (filled(0x100, 0xaa), filled(0x100, 0x11));
    let mut cache = AccessCache::new();
    let id = space
        .topology()
        .map(Region::ram("a", a.clone()), 0x1000)
        .unwrap();
    warm(&mut cache, &space, 0x1010);

    // A store mapped *below*: the span at 0x1000 is now the map's second,
    // and index 0 is another store altogether.
    let low_id = space
        .topology()
        .map(Region::ram("low", low.clone()), 0x800)
        .unwrap();
    assert_eq!(cache.read(&space, 0x1010, Width::U16, AT), Ok(0xaaaa));
    assert_eq!(cache.read(&space, 0x1010, Width::U16, fetch()), Ok(0xaaaa));
    cache.write(&space, 0x1010, Width::U8, 0x77, AT).unwrap();
    assert_eq!(a.read_u8(0x10), Ok(0x77));
    assert_eq!(low.read_u8(0x10), Ok(0x11), "the store went to index 0");
    assert_eq!(low.dirty_page_count(), 0);
    warm(&mut cache, &space, 0x1010);

    // The same address over a shorter store: the old reach runs past it.
    let short = filled(0x10, 0xcc);
    let id = {
        let mut t = space.topology();
        t.unmap(id).unwrap();
        t.unmap(low_id).unwrap();
        t.map(Region::ram("short", short), 0x1000).unwrap()
    };
    for attrs in [AT, fetch()] {
        assert_eq!(
            cache.read(&space, 0x1010, Width::U16, attrs),
            Err(BusError::Unassigned)
        );
    }
    assert_eq!(
        cache.write(&space, 0x1010, Width::U8, 1, AT),
        Err(BusError::Unassigned)
    );
    assert_eq!(a.read_u8(0x10), Ok(0x77), "the unmapped store was written");
    warm(&mut cache, &space, 0x1000);

    // The same store, read-only: each memo was filled under a permission
    // the mapping no longer grants.
    space.topology().reprotect(id, Perms::READ).unwrap();
    assert_eq!(cache.read(&space, 0x1000, Width::U8, AT), Ok(0xcc));
    assert_eq!(
        cache.read(&space, 0x1000, Width::U8, fetch()),
        space.read(0x1000, Width::U8, fetch())
    );
    assert!(space.read(0x1000, Width::U8, fetch()).is_err());
    assert_eq!(
        cache.write(&space, 0x1000, Width::U8, 2, AT),
        Err(BusError::Protected)
    );
    agree(&mut cache, &space, 0x1000, 0x10);
}

/// The other two things that replace the map: being handed another space
/// that stands at the same generation, and being cleared. A clone starts
/// with nothing.
#[test]
fn a_memo_is_dropped_on_another_space_a_clear_and_a_clone() {
    let make = |byte: u8, at: u64| {
        let space = AddressSpace::new("mem", 32);
        let store = filled(0x100, byte);
        let mut t = space.topology();
        // A second store, on the far side in each, so the spans the two
        // spaces have at `0x1000` do not share an index either.
        t.map(Region::ram("pad", filled(0x100, 0xee)), at).unwrap();
        t.map(Region::ram("ram", store.clone()), 0x1000).unwrap();
        drop(t);
        (space, store)
    };
    let ((one, s1), (two, s2)) = (make(0x11, 0x800), make(0x22, 0x1800));
    assert_eq!(one.generation(), two.generation());
    let mut cache = AccessCache::new();
    for round in 0..3u8 {
        warm(&mut cache, &one, 0x1040);
        assert_eq!(cache.read(&two, 0x1040, Width::U8, AT), Ok(0x22));
        assert_eq!(cache.read(&two, 0x1040, Width::U8, fetch()), Ok(0x22));
        cache
            .write(&two, 0x1041 + u64::from(round), Width::U8, 0x33, AT)
            .unwrap();
        assert_eq!(s2.read_u8(0x41 + u64::from(round)), Ok(0x33));
        assert_eq!(s1.read_u8(0x41 + u64::from(round)), Ok(0x11));
    }
    warm(&mut cache, &one, 0x1040);
    let copy = cache.clone();
    for c in [&copy, &{
        cache.clear();
        cache
    }] {
        assert!(c.map.is_none() && c.held.is_empty() && c.generation == 0);
        for last in [&c.loads[0], &c.loads[1], &c.fetches, &c.stores] {
            assert_eq!(last.reach, 0, "a memo survived");
        }
        assert_eq!(c.gap.len, 0, "a gap survived");
    }
}

/// A memo answers for the span's interior and turns away its last seven
/// bytes, which the map then serves exactly: the access that fits is
/// made, the one that runs off the end is the space's to refuse, and a
/// span too short for a memo at all is still served.
#[test]
fn the_end_of_a_span_is_served_by_the_map_not_the_memo() {
    let space = AddressSpace::new("mem", 32);
    {
        let mut t = space.topology();
        let ram = Arc::new(RamStore::new(0x40));
        for i in 0..0x40 {
            ram.write_u8(i, 0x80 | i as u8).unwrap();
        }
        t.map(Region::ram("ram", ram), 0x1000).unwrap();
        // Hard against it: a device, so a straddle has a far side.
        t.map(Region::io("dev", 0x40, Arc::new(Dev)), 0x1040)
            .unwrap();
        // And a store no doubleword fits in.
        t.map(Region::ram("tiny", filled(5, 0x3c)), 0x2000).unwrap();
    }
    let mut cache = AccessCache::new();
    warm(&mut cache, &space, 0x1010);
    assert!(cache.loads[0].holds(0x1038) && !cache.loads[0].holds(0x1039));
    assert!(!cache.loads[0].holds(0xfff), "below the span");
    for _ in 0..2 {
        agree(&mut cache, &space, 0x1000, 0x80);
        agree(&mut cache, &space, 0x2000, 5);
    }
    assert_eq!(cache.read(&space, 0x103c, Width::U32, AT), Ok(0xbfbe_bdbc));
    assert_eq!(cache.read(&space, 0x2001, Width::U32, AT), Ok(0x3c3c_3c3c));
    assert_eq!(cache.loads[0].reach, 0, "a five-byte span has no reach");
    // Stores too: the last byte of each, and one that would straddle.
    cache.write(&space, 0x103f, Width::U8, 0x01, AT).unwrap();
    cache.write(&space, 0x2004, Width::U8, 0x02, AT).unwrap();
    assert_eq!(space.read(0x103f, Width::U8, AT), Ok(0x01));
    assert_eq!(space.read(0x2004, Width::U8, AT), Ok(0x02));
    assert_eq!(
        cache.write(&space, 0x2004, Width::U16, 0, AT),
        space.write(0x2004, Width::U16, 0, AT)
    );
}

/// Two regions loaded from by turns keep a memo each and stop moving; a
/// third takes the place of whichever was found longest ago; and none of
/// that is visible in what is read.
#[test]
fn loads_from_two_regions_by_turns_settle_in_the_two_memos() {
    let space = AddressSpace::new("mem", 32);
    {
        let mut t = space.topology();
        for (i, byte) in [0x11u8, 0x22, 0x33].into_iter().enumerate() {
            let at = 0x1000 * (i as u64 + 1);
            t.map(Region::ram("ram", filled(0x100, byte)), at).unwrap();
        }
    }
    let mut cache = AccessCache::new();
    let on = |cache: &AccessCache| cache.loads.map(|l| l.start);
    assert_eq!(cache.read(&space, 0x1010, Width::U8, AT), Ok(0x11));
    assert_eq!(cache.read(&space, 0x2010, Width::U8, AT), Ok(0x22));
    assert_eq!(on(&cache), [0x2000, 0x1000]);
    for _ in 0..4 {
        assert_eq!(cache.read(&space, 0x1020, Width::U16, AT), Ok(0x1111));
        assert_eq!(cache.read(&space, 0x2020, Width::U16, AT), Ok(0x2222));
        assert_eq!(on(&cache), [0x2000, 0x1000], "a hit moved a memo");
    }
    // A third region: the newer of the two stays, as the older.
    assert_eq!(cache.read(&space, 0x3010, Width::U8, AT), Ok(0x33));
    assert_eq!(on(&cache), [0x3000, 0x2000]);
    assert_eq!(cache.read(&space, 0x1010, Width::U8, AT), Ok(0x11));
    assert_eq!(on(&cache), [0x1000, 0x3000]);
    // The last bytes of the newer one's span are the map's to serve, and
    // serving them leaves the older memo alone.
    assert_eq!(cache.read(&space, 0x10fc, Width::U32, AT), Ok(0x1111_1111));
    assert_eq!(on(&cache), [0x1000, 0x3000]);
    // An access the map cannot serve moves neither.
    assert!(cache.read(&space, 0x8000, Width::U8, AT).is_err());
    assert!(cache.read(&space, 0x10fe, Width::U32, AT).is_err());
    assert_eq!(on(&cache), [0x1000, 0x3000]);
    for base in [0x1000, 0x2000, 0x3000] {
        agree(&mut cache, &space, base, 0x100);
    }
}

/// A span is the reads the space would make, from the address it was
/// taken at to the end of the region and no further, over RAM and ROM,
/// for a load and for a fetch; and it is refused wherever a read has
/// something left to decide.
#[test]
fn a_span_reads_what_the_space_reads_and_stops_at_the_region() {
    let space = AddressSpace::new("mem", 32);
    let ram = Arc::new(RamStore::new(0x40));
    for i in 0..0x40 {
        ram.write_u8(i, 0x80 | i as u8).unwrap();
    }
    let image: alloc::vec::Vec<u8> = (0..0x30u8).map(|i| i.wrapping_mul(7)).collect();
    let ro = filled(0x20, 0x44);
    let id = {
        let mut t = space.topology();
        let id = t.map(Region::ram("ram", ram), 0x1000).unwrap();
        t.map(Region::io("dev", 0x40, Arc::new(Dev)), 0x1040)
            .unwrap();
        let rom = Region::rom("rom", Arc::new(RomStore::new(image)), RomWrite::Ignore);
        t.map(rom, 0x2000).unwrap();
        t.map_with_perms(Region::ram("ro", ro), 0x3000, Perms::READ)
            .unwrap();
        id
    };
    let mut cache = AccessCache::new();
    let mut values = 0u32;
    for _ in 0..2 {
        for (base, len) in [(0x1000u64, 0x40u64), (0x2000, 0x30)] {
            for (need, attrs) in [(Perms::READ, AT), (Perms::EXEC, fetch())] {
                for addr in base..base + len {
                    let span = cache
                        .span_at(&space, addr, need)
                        .unwrap_or_else(|| panic!("no span at {addr:#x}"));
                    assert_eq!(span.len(), base + len - addr, "at {addr:#x}");
                    assert!(!span.is_empty());
                    assert_eq!(span.endian(), space.endian_at(addr));
                    let first = span.read_u8(0);
                    let typed = if need.contains(Perms::EXEC) {
                        cache.fetch_span(&space, addr)
                    } else {
                        cache.load_span(&space, addr)
                    }
                    .unwrap_or_else(|| panic!("no typed span at {addr:#x}"));
                    assert_eq!(typed.len(), base + len - addr, "typed, at {addr:#x}");
                    assert_eq!(typed.read_u8(0), first, "typed, at {addr:#x}");
                    let span = typed;
                    for at in 0..span.len() + 3 {
                        for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
                            let want = (at + width.bytes() <= span.len())
                                .then(|| space.read(addr + at, width, attrs).unwrap());
                            assert_eq!(
                                span.read_value(at, width),
                                want,
                                "{width:?}, {at:#x} into the span at {addr:#x}"
                            );
                            values += u32::from(want.is_some());
                        }
                        assert_eq!(
                            span.read_u8(at).map(u64::from),
                            span.read_value(at, Width::U8)
                        );
                    }
                    assert_eq!(span.read_value(u64::MAX, Width::U16), None);
                }
            }
        }
        // Interleaved with ordinary reads, which use the same memos.
        agree(&mut cache, &space, 0x1000, 0x80);
        agree(&mut cache, &space, 0x2000, 0x30);
    }
    assert!(values > 10_000, "{values} values compared");

    // Refused: a device, a hole, a permission the mapping withholds, and
    // the two requests a span cannot honour.
    assert!(cache.span_at(&space, 0x1040, Perms::READ).is_none());
    assert!(cache.span_at(&space, 0x8000, Perms::READ).is_none());
    assert!(cache.span_at(&space, 0x3000, Perms::READ).is_some());
    assert!(cache.span_at(&space, 0x3000, Perms::EXEC).is_none());
    assert!(cache.load_span(&space, 0x3000).is_some());
    assert!(cache.fetch_span(&space, 0x3000).is_none());
    assert!(cache.fetch_span(&space, 0x1040).is_none());
    assert!(cache.load_span(&space, 0x8000).is_none());
    assert!(cache.span_at(&space, 0x3000, Perms::RX).is_none());
    assert!(cache.span_at(&space, 0x1000, Perms::RX).is_some());
    for need in [Perms::WRITE, Perms::RW, Perms::RWX, Perms::NONE] {
        assert!(cache.span_at(&space, 0x1000, need).is_none(), "{need:?}");
    }
    // And it follows the topology like every other access.
    assert!(cache.span_at(&space, 0x1010, Perms::READ).is_some());
    space.topology().unmap(id).unwrap();
    assert!(cache.span_at(&space, 0x1010, Perms::READ).is_none());
    assert!(cache.span_at(&space, 0x1010, Perms::EXEC).is_none());
}

/// The stretch between spans is remembered exactly: from the end of one
/// span to the start of the next, to the bottom and to the top; never
/// for an address a span covers; and it goes with the map, so memory
/// mapped into what was a gap is found.
#[test]
fn a_gap_is_the_stretch_between_two_spans_and_goes_with_the_map() {
    let space = AddressSpace::new("mem", 64);
    {
        let mut t = space.topology();
        t.map(Region::ram("a", filled(0x100, 0x11)), 0x1000)
            .unwrap();
        t.map(Region::io("dev", 0x100, Arc::new(Dev)), 0x1800)
            .unwrap();
        t.map_with_perms(Region::ram("ro", filled(0x100, 0x22)), 0x2000, Perms::READ)
            .unwrap();
    }
    let mut cache = AccessCache::new();
    let gap = |cache: &AccessCache| (cache.gap.start, cache.gap.len);

    // Below the first span.
    assert_eq!(
        cache.read(&space, 0x800, Width::U8, AT),
        Err(BusError::Unassigned)
    );
    assert_eq!(gap(&cache), (0, 0x1000));
    // Between the two, where a device is: one stretch, device and holes.
    assert_eq!(cache.read(&space, 0x1800, Width::U8, AT), Ok(0x5a));
    assert_eq!(gap(&cache), (0x1100, 0xf00));
    assert!(cache.gap.holds(0x1100) && cache.gap.holds(0x1fff));
    assert!(!cache.gap.holds(0x10ff) && !cache.gap.holds(0x2000));
    // Above the last, to the top of the address space.
    assert_eq!(
        cache.write(&space, u64::MAX, Width::U8, 0, AT),
        Err(BusError::Unassigned)
    );
    assert_eq!(gap(&cache), (0x2100, 0u64.wrapping_sub(0x2100)));
    assert!(cache.gap.holds(u64::MAX) && !cache.gap.holds(0x20ff));

    // Turned away *inside* a span — a store to read-only memory, a
    // straddle off its end — is about that access, and remembers nothing.
    assert_eq!(
        cache.write(&space, 0x2010, Width::U8, 0, AT),
        Err(BusError::Protected)
    );
    assert_eq!(gap(&cache), (0, 0));
    assert_eq!(cache.read(&space, 0x2010, Width::U8, AT), Ok(0x22));
    assert!(cache.read(&space, 0x20fe, Width::U32, AT).is_err());
    assert_eq!(gap(&cache), (0, 0));

    // Every address around every edge, with the gap warm from each side.
    for _ in 0..2 {
        agree(&mut cache, &space, 0x1000, 0x100);
        agree(&mut cache, &space, 0x1800, 0x100);
        agree(&mut cache, &space, 0x2000, 0x100);
    }

    // Memory mapped into the stretch the gap is on.
    assert_eq!(
        cache.read(&space, 0x1400, Width::U8, AT),
        Err(BusError::Unassigned)
    );
    assert!(cache.gap.holds(0x1400));
    let new = filled(0x100, 0x33);
    space
        .topology()
        .map(Region::ram("new", new.clone()), 0x1400)
        .unwrap();
    assert_eq!(cache.read(&space, 0x1400, Width::U8, AT), Ok(0x33));
    cache.write(&space, 0x1401, Width::U8, 0x44, AT).unwrap();
    assert_eq!(new.read_u8(1), Ok(0x44));
    assert_eq!(cache.read(&space, 0x1800, Width::U8, AT), Ok(0x5a));
    assert_eq!(gap(&cache), (0x1500, 0xb00));

    // A map with no span at all has no stretch to remember, and a clear
    // forgets the one there was.
    cache.clear();
    assert_eq!(gap(&cache), (0, 0));
    let empty = AddressSpace::new("empty", 32);
    assert!(cache.read(&empty, 0x10, Width::U8, AT).is_err());
    assert_eq!(gap(&cache), (0, 0));
}

/// A window that repeats, three ways, each held to the space at every
/// address and width — the accesses that straddle a wrap among them —
/// for loads, fetches and stores:
///
/// * exactly one period long, which is not a repeat at all and is
///   flattened as the plain mapping it is;
/// * four periods of RAM, which the map keeps as four spans;
/// * more periods than the map keeps, which stays the space's.
#[test]
fn a_repeating_window_is_served_a_period_at_a_time() {
    let patterned = |len: u64, seed: u8| {
        let store = Arc::new(RamStore::new(len));
        for i in 0..len {
            store
                .write_u8(i, seed ^ (i as u8).wrapping_mul(29))
                .unwrap();
        }
        store.clear_dirty();
        store
    };
    let (one, four, many) = (patterned(0x100, 1), patterned(0x40, 2), patterned(8, 3));
    let image: alloc::vec::Vec<u8> = (0..0x40u8).map(|i| i.wrapping_mul(13)).collect();
    let build = || {
        let space = AddressSpace::new("mem", 32);
        let mut t = space.topology();
        let mirror = |name: &'static str, store: &Arc<RamStore>, len: u64| {
            Region::mirror(name, Region::ram("unit", Arc::clone(store)), len).unwrap()
        };
        t.map(mirror("one", &one, 0x100), 0x1000).unwrap();
        t.map(mirror("four", &four, 0x100), 0x2000).unwrap();
        t.map(mirror("many", &many, 0x400), 0x3000).unwrap();
        let rom = Region::rom(
            "rom",
            Arc::new(RomStore::new(image.clone())),
            RomWrite::Ignore,
        );
        t.map(Region::mirror("rom-twice", rom, 0x80).unwrap(), 0x4000)
            .unwrap();
        drop(t);
        space
    };
    let space = build();

    // What the flat view and the map made of them.
    {
        let view = space.view();
        let period = |a: u64| {
            let entry = view.flat_view().entry(view.locate(a).unwrap()).unwrap();
            entry.leaf().unwrap().period()
        };
        assert_eq!(period(0x1000), None, "one period is no repeat");
        assert_eq!(period(0x2000), Some(0x40));
        assert_eq!(period(0x3000), Some(8));
        assert_eq!(view.flat_view().len(), 4, "still one entry each");
    }
    let mut cache = AccessCache::new();
    for _ in 0..2 {
        agree(&mut cache, &space, 0x1000, 0x100);
        agree(&mut cache, &space, 0x2000, 0x100);
        agree(&mut cache, &space, 0x3000, 0x400);
        agree(&mut cache, &space, 0x4000, 0x80);
    }
    let map = cache.map.as_deref().unwrap();
    let spans: alloc::vec::Vec<(u64, u64, u64)> = map
        .spans
        .iter()
        .map(|s| (s.start, s.len, s.offset))
        .collect();
    assert_eq!(
        spans,
        [
            (0x1000, 0x100, 0),
            (0x2000, 0x40, 0),
            (0x2040, 0x40, 0),
            (0x2080, 0x40, 0),
            (0x20c0, 0x40, 0),
            (0x4000, 0x40, 0),
            (0x4040, 0x40, 0),
        ],
        "one span, four, none for 128 periods, and two of ROM"
    );
    // Inside a period the map serves; across a wrap it does not.
    assert!(map.find(0x203c, Width::U32, Perms::READ).is_some());
    assert!(map.find(0x203d, Width::U32, Perms::READ).is_none());
    assert!(map.find(0x207f, Width::U16, Perms::WRITE).is_none());
    assert!(map.find(0x403e, Width::U32, Perms::EXEC).is_none());
    assert!(map.find(0x4040, Width::U32, Perms::WRITE).is_none(), "ROM");

    // A span handle stops at the wrap, not at the window.
    let span = cache.span_at(&space, 0x2050, Perms::READ).unwrap();
    assert_eq!(span.len(), 0x30);
    assert_eq!(
        span.read_value(0x2e, Width::U16),
        space.read(0x207e, Width::U16, AT).ok()
    );
    assert_eq!(span.read_value(0x2f, Width::U16), None);

    // Stores, against a twin written through the space: the same result,
    // the same bytes everywhere the unit shows, the same dirty pages.
    let (one2, four2, many2) = (patterned(0x100, 1), patterned(0x40, 2), patterned(8, 3));
    let twin = {
        let space = AddressSpace::new("mem", 32);
        let mut t = space.topology();
        let mirror = |name: &'static str, store: &Arc<RamStore>, len: u64| {
            Region::mirror(name, Region::ram("unit", Arc::clone(store)), len).unwrap()
        };
        t.map(mirror("one", &one2, 0x100), 0x1000).unwrap();
        t.map(mirror("four", &four2, 0x100), 0x2000).unwrap();
        t.map(mirror("many", &many2, 0x400), 0x3000).unwrap();
        drop(t);
        space
    };
    let mut seq = 0u64;
    for (base, len) in [(0x1000u64, 0x100u64), (0x2000, 0x100), (0x3000, 0x40)] {
        for addr in base.saturating_sub(2)..base + len + 2 {
            for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
                seq += 1;
                let value = seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                assert_eq!(
                    cache.write(&space, addr, width, value, AT),
                    twin.write(addr, width, value, AT),
                    "{width:?} at {addr:#x}"
                );
            }
        }
        for (a, b) in [(&one, &one2), (&four, &four2), (&many, &many2)] {
            for i in 0..a.len() {
                assert_eq!(a.read_u8(i), b.read_u8(i), "byte {i:#x} after {base:#x}");
            }
            assert_eq!(a.dirty_page_count(), b.dirty_page_count());
        }
    }
    // And what was stored through one copy is read through another.
    cache
        .write(&space, 0x2044, Width::U32, 0xdead_beef, AT)
        .unwrap();
    assert_eq!(cache.read(&space, 0x20c4, Width::U32, AT), Ok(0xdead_beef));
    assert_eq!(space.read(0x2004, Width::U32, AT), Ok(0xdead_beef));
    assert_eq!(
        four.read_value(4, Width::U32, Endian::Little),
        Ok(0xdead_beef)
    );
}

/// A memo is per kind and is filled only by an access of its kind that
/// was served, so a span that grants one permission never answers for
/// another through it.
#[test]
fn a_memo_answers_only_for_the_kind_that_filled_it() {
    let space = AddressSpace::new("mem", 32);
    let (ro, rx) = (filled(0x100, 0x44), filled(0x100, 0x55));
    {
        let mut t = space.topology();
        t.map_with_perms(Region::ram("ro", ro.clone()), 0x1000, Perms::READ)
            .unwrap();
        t.map_with_perms(Region::ram("rx", rx.clone()), 0x2000, Perms::RX)
            .unwrap();
    }
    let mut cache = AccessCache::new();
    for _ in 0..3 {
        // Loaded, so the load memo is on it — and neither other kind may
        // use that.
        assert_eq!(cache.read(&space, 0x1020, Width::U8, AT), Ok(0x44));
        assert!(cache.loads.iter().any(|l| l.holds(0x1020)));
        assert_eq!(
            cache.read(&space, 0x1020, Width::U8, fetch()),
            Err(BusError::Protected)
        );
        assert_eq!(
            cache.write(&space, 0x1020, Width::U8, 0, AT),
            Err(BusError::Protected)
        );
        // A debug fetch is a read, and takes the load memo.
        let debug_fetch = MemAttrs::DEBUG.with_purpose(AccessPurpose::FETCH);
        assert_eq!(cache.read(&space, 0x1020, Width::U8, debug_fetch), Ok(0x44));
        // Fetched and loaded; still not stored.
        assert_eq!(cache.read(&space, 0x2020, Width::U8, fetch()), Ok(0x55));
        assert_eq!(cache.read(&space, 0x2020, Width::U8, AT), Ok(0x55));
        assert!(cache.fetches.holds(0x2020) && cache.loads[0].holds(0x2020));
        assert_eq!(
            cache.write(&space, 0x2020, Width::U8, 0, AT),
            Err(BusError::Protected)
        );
    }
    assert_eq!(cache.stores.reach, 0, "nothing here takes a store");
    assert!(!cache.fetches.holds(0x1020));
    assert_eq!((ro.read_u8(0x20), rx.read_u8(0x20)), (Ok(0x44), Ok(0x55)));
    assert_eq!(ro.dirty_page_count() + rx.dirty_page_count(), 0);
}
