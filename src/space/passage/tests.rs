use super::*;

#[test]
fn grants_is_the_intersection_over_every_byte() {
    let clear = [
        Clear::new(0x100, 0x100, Perms::RWX),
        Clear::new(0x200, 0x100, Perms::RW),
        Clear::new(0x400, 0x100, Perms::RWX),
    ];
    assert_eq!(grants(&clear, 0x100, 4), Perms::RWX);
    assert_eq!(grants(&clear, 0x1fe, 4), Perms::RW);
    assert_eq!(grants(&clear, 0x2fe, 4), Perms::NONE, "runs into a hole");
    assert_eq!(grants(&clear, 0x0fe, 4), Perms::NONE, "starts in one");
    assert_eq!(grants(&clear, 0x4fc, 4), Perms::RWX);
    assert_eq!(grants(&clear, 0x4fd, 4), Perms::NONE, "off the end");
    assert_eq!(grants(&clear, 0x100, 0), Perms::NONE);
}

#[test]
fn publishing_the_same_ranges_bumps_nothing() {
    let space = AddressSpace::new("up", 32).into_shared();
    let t = Arc::new(Transparency::new());
    t.adopt(&Arc::downgrade(&space));
    let g = space.generation();
    t.publish(alloc::vec![Clear::new(0, 0x1000, Perms::RW)]);
    assert_eq!(space.generation(), g + 1);
    t.publish(alloc::vec![Clear::new(0, 0x1000, Perms::RW)]);
    assert_eq!(space.generation(), g + 1, "nothing changed");
    t.publish(alloc::vec![Clear::new(0, 0x1000, Perms::RWX)]);
    assert_eq!(space.generation(), g + 2);
}

use crate::core::BusError;
use crate::core::space::{
    AccessCache, MemAttrs, MemOps, MemResult, RamStore, ReadCache, Region, RegionRef,
};
use crate::core::sync::AtomicU64;
use crate::core::value::Width;

/// A filter that forwards everything and counts what it was asked: the
/// smallest thing that keeps the contract.
#[derive(Debug)]
struct Counting {
    through: Arc<Transparency>,
    down: Weak<AddressSpace>,
    calls: AtomicU64,
}

impl MemOps for Counting {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let down = self.down.upgrade().ok_or(BusError::Unassigned)?;
        down.read_bytes(offset, dst, attrs)
    }

    fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let down = self.down.upgrade().ok_or(BusError::Unassigned)?;
        down.write_bytes(offset, src, attrs)
    }

    fn constraints(&self) -> crate::core::space::AccessConstraints {
        crate::core::space::AccessConstraints::ANY
    }

    fn transparency(&self) -> Option<Arc<Transparency>> {
        Some(Arc::clone(&self.through))
    }
}

/// RAM at `0x1000` and a device at `0x3000` behind a counting filter
/// mapped at `0x1_0000` in a space of its own.
fn rig(shared: bool) -> (Arc<AddressSpace>, Arc<AddressSpace>, Arc<Counting>) {
    let mem = AddressSpace::new("mem", 32).into_shared();
    let ram = Arc::new(RamStore::new(0x1000));
    ram.write_u8(0x10, 0x5a).unwrap();
    {
        let mut topo = mem.topology();
        topo.map(Arc::new(Region::ram("ram", ram)) as RegionRef, 0x1000)
            .unwrap();
    }
    let through = Arc::new(Transparency::new());
    through.attach(&mem);
    let filter = Arc::new(Counting {
        through: Arc::clone(&through),
        down: Arc::downgrade(&mem),
        calls: AtomicU64::new(0),
    });
    let up = AddressSpace::new("up", 32);
    let up = if shared {
        up.into_shared()
    } else {
        Arc::new(up)
    };
    {
        let mut topo = up.topology();
        let region = Region::io("filter", 0x8000, Arc::clone(&filter) as Arc<dyn MemOps>);
        topo.map(Arc::new(region) as RegionRef, 0x1_0000).unwrap();
    }
    (up, mem, filter)
}

#[test]
fn a_cache_reads_through_a_clear_passage_and_not_otherwise() {
    let (up, mem, filter) = rig(true);
    let calls = || filter.calls.load(Ordering::Relaxed);
    let mut cache = AccessCache::new();
    let at = 0x1_1010;
    // Nothing published: the filter is asked.
    assert_eq!(cache.load(&up, at, Width::U8, MemAttrs::DEFAULT), Ok(0x5a));
    assert_eq!(calls(), 1);
    // Published: the filter is not, and the answer is the same.
    filter
        .through
        .publish(alloc::vec![Clear::new(0x1000, 0x1000, Perms::RW)]);
    assert_eq!(cache.load(&up, at, Width::U8, MemAttrs::DEFAULT), Ok(0x5a));
    cache
        .write(&up, at, Width::U8, 0xa5, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(calls(), 1);
    assert_eq!(mem.read(0x1010, Width::U8, MemAttrs::DEBUG), Ok(0xa5));
    // Not for a fetch, which the range does not grant.
    let fetch = MemAttrs {
        purpose: crate::core::space::AccessPurpose::FETCH,
        ..MemAttrs::DEFAULT
    };
    assert_eq!(cache.fetch(&up, at, Width::U8, fetch), Ok(0xa5));
    assert_eq!(calls(), 2);
    // A device outside every span is still the filter's, and the seat
    // the cache keeps for it does not swallow the memory beside it.
    assert!(
        cache
            .load(&up, 0x1_3000, Width::U8, MemAttrs::DEFAULT)
            .is_err()
    );
    assert_eq!(calls(), 3);
    assert_eq!(cache.load(&up, at, Width::U8, MemAttrs::DEFAULT), Ok(0xa5));
    assert_eq!(calls(), 3);
    // Withdrawn: asked again.
    filter.through.publish(Vec::new());
    assert_eq!(cache.load(&up, at, Width::U8, MemAttrs::DEFAULT), Ok(0xa5));
    assert_eq!(calls(), 4);
}

#[test]
fn a_page_cache_resolves_through_a_clear_passage() {
    let (up, _mem, filter) = rig(true);
    filter
        .through
        .publish(alloc::vec![Clear::new(0x1000, 0x1000, Perms::RWX)]);
    let mut pages = ReadCache::new();
    assert_eq!(
        pages.read(&up, 0x1_1010, Width::U8, MemAttrs::DEFAULT),
        Ok(0x5a)
    );
    assert_eq!(filter.calls.load(Ordering::Relaxed), 0);
    assert!(up.direct_span(0x1_1000, 0x1000, Perms::EXEC).is_some());
    assert!(
        up.direct_span(0x1_1000, 0x1001, Perms::READ).is_none(),
        "runs past"
    );
}

#[test]
fn a_space_shared_without_its_handle_always_asks_the_filter() {
    let (up, _mem, filter) = rig(false);
    filter
        .through
        .publish(alloc::vec![Clear::new(0x1000, 0x1000, Perms::RWX)]);
    let mut cache = AccessCache::new();
    assert_eq!(
        cache.load(&up, 0x1_1010, Width::U8, MemAttrs::DEFAULT),
        Ok(0x5a)
    );
    assert_eq!(filter.calls.load(Ordering::Relaxed), 1);
    assert!(up.direct_span(0x1_1000, 4, Perms::READ).is_none());
}

#[test]
fn dropping_the_space_behind_a_passage_invalidates_what_was_built_on_it() {
    let (up, mem, filter) = rig(true);
    filter
        .through
        .publish(alloc::vec![Clear::new(0x1000, 0x1000, Perms::RW)]);
    let mut cache = AccessCache::new();
    assert_eq!(
        cache.load(&up, 0x1_1010, Width::U8, MemAttrs::DEFAULT),
        Ok(0x5a)
    );
    let g = up.generation();
    drop(mem);
    assert_ne!(up.generation(), g);
    assert_eq!(
        cache.load(&up, 0x1_1010, Width::U8, MemAttrs::DEFAULT),
        Err(BusError::Unassigned),
        "the filter's answer, as a cache-less master gets"
    );
}
