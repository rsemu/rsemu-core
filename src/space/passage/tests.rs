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

/// A decoder forwarding a window: an access at offset `o` is made in the
/// space behind at `o + base` — the STM32 boot alias's shape.
#[derive(Debug)]
struct Window {
    through: Arc<Transparency>,
    down: Weak<AddressSpace>,
    base: AtomicU64,
    calls: AtomicU64,
}

impl MemOps for Window {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let down = self.down.upgrade().ok_or(BusError::Unassigned)?;
        down.read_bytes(offset + self.base.load(Ordering::Relaxed), dst, attrs)
    }

    fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let down = self.down.upgrade().ok_or(BusError::Unassigned)?;
        down.write_bytes(offset + self.base.load(Ordering::Relaxed), src, attrs)
    }

    fn constraints(&self) -> crate::core::space::AccessConstraints {
        crate::core::space::AccessConstraints::ANY
    }

    fn transparency(&self) -> Option<Arc<Transparency>> {
        Some(Arc::clone(&self.through))
    }
}

/// RAM at `0x2000` and a window onto it at zero, in one space — the window
/// forwarding into a private space that maps the same RAM at the same
/// address, and a second RAM, full of `0x77`, at `0x8000` for the window to
/// be moved onto. The private space is returned for the caller to keep.
fn window_rig() -> (Arc<AddressSpace>, Arc<Window>, Arc<AddressSpace>) {
    let ram: RegionRef = Arc::new(Region::ram("ram", Arc::new(RamStore::new(0x1000))));
    let other = Arc::new(RamStore::new(0x1000));
    other.fill(0, 0x1000, 0x77).unwrap();
    let private = AddressSpace::new("sources", 32).into_shared();
    {
        let mut topo = private.topology();
        topo.map(Arc::clone(&ram), 0x2000).unwrap();
        topo.map(Arc::new(Region::ram("other", other)) as RegionRef, 0x8000)
            .unwrap();
    }
    let through = Arc::new(Transparency::new());
    through.attach(&private);
    let window = Arc::new(Window {
        through,
        down: Arc::downgrade(&private),
        base: AtomicU64::new(0x2000),
        calls: AtomicU64::new(0),
    });
    let mem = AddressSpace::new("mem", 32).into_shared();
    {
        let mut topo = mem.topology();
        topo.map(ram, 0x2000).unwrap();
        let region = Region::io("window", 0x1000, Arc::clone(&window) as Arc<dyn MemOps>);
        topo.map(Arc::new(region) as RegionRef, 0).unwrap();
    }
    (mem, window, private)
}

#[test]
fn a_shifted_passage_reaches_the_window_and_names_its_ram_twice() {
    let (mem, window, _private) = window_rig();
    let calls = || window.calls.load(Ordering::Relaxed);
    mem.write(0x2010, Width::U8, 0x5a, MemAttrs::DEFAULT)
        .unwrap();
    assert!(mem.aliasing().unwrap().is_empty(), "nothing published yet");
    window
        .through
        .publish_shifted(0x2000, alloc::vec![Clear::new(0, 0x1000, Perms::RWX)]);
    let mut cache = AccessCache::new();
    assert_eq!(
        cache.load(&mem, 0x10, Width::U8, MemAttrs::DEFAULT),
        Ok(0x5a)
    );
    cache
        .write(&mem, 0x11, Width::U8, 0xa5, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(calls(), 0, "both through the passage");
    assert_eq!(mem.read(0x2011, Width::U8, MemAttrs::DEBUG), Ok(0xa5));
    assert!(mem.direct_span(0, 0x1000, Perms::EXEC).is_some());

    // Two names for one RAM, each the other's.
    let aliasing = mem.aliasing().unwrap();
    assert_eq!(aliasing.generation(), mem.generation());
    let others = |lo, hi| {
        let mut v = Vec::new();
        aliasing.each_other(lo, hi, |a, b| v.push((a, b)));
        v
    };
    assert_eq!(others(0x10, 0x14), alloc::vec![(0x2010, 0x2014)]);
    assert_eq!(others(0x2ffe, 0x3002), alloc::vec![(0xffe, 0x1000)]);
    assert!(others(0x4000, 0x4004).is_empty());

    // Moved onto the other RAM: a new generation, a different answer, and
    // the first RAM with one name again.
    let g = mem.generation();
    window.base.store(0x8000, Ordering::Relaxed);
    window
        .through
        .publish_shifted(0x8000, alloc::vec![Clear::new(0, 0x1000, Perms::RWX)]);
    assert_ne!(mem.generation(), g);
    assert_eq!(
        cache.load(&mem, 0x10, Width::U8, MemAttrs::DEFAULT),
        Ok(0x77)
    );
    assert_eq!(calls(), 0);
    assert!(mem.aliasing().unwrap().is_empty());
}

#[test]
fn a_bump_behind_a_passage_reaches_a_passage_onto_it() {
    // `top` sees `mid` through a filter, and `mid` holds a window of its
    // own: what the window publishes moves `top`'s generation too.
    let (mid, window, _private) = window_rig();
    let through = Arc::new(Transparency::new());
    through.attach(&mid);
    let filter = Arc::new(Counting {
        through: Arc::clone(&through),
        down: Arc::downgrade(&mid),
        calls: AtomicU64::new(0),
    });
    let top = AddressSpace::new("top", 32).into_shared();
    {
        let mut topo = top.topology();
        let region = Region::io("filter", 0x1_0000, Arc::clone(&filter) as Arc<dyn MemOps>);
        topo.map(Arc::new(region) as RegionRef, 0).unwrap();
    }
    through.publish(alloc::vec![Clear::new(0, 0x1_0000, Perms::RWX)]);
    window
        .through
        .publish_shifted(0x2000, alloc::vec![Clear::new(0, 0x1000, Perms::RWX)]);
    mid.write(0x2010, Width::U8, 0x5a, MemAttrs::DEFAULT)
        .unwrap();
    let mut cache = AccessCache::new();
    assert_eq!(
        cache.load(&top, 0x10, Width::U8, MemAttrs::DEFAULT),
        Ok(0x5a)
    );
    assert_eq!(filter.calls.load(Ordering::Relaxed), 0);
    let g = top.generation();
    window.base.store(0x8000, Ordering::Relaxed);
    window
        .through
        .publish_shifted(0x8000, alloc::vec![Clear::new(0, 0x1000, Perms::RWX)]);
    assert_ne!(top.generation(), g, "the bump went through the filter");
    assert_eq!(
        cache.load(&top, 0x10, Width::U8, MemAttrs::DEFAULT),
        Ok(0x77)
    );
}
