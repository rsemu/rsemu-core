//! Filter regions an access may pass straight through.
//!
//! Some devices sit *in* a bus path rather than beside it. The STM32
//! Firewall is the case that made this necessary: it has to see every fetch
//! the processor makes, so the processor's space holds nothing but one I/O
//! region — the filter — which judges each access and forwards it, unchanged,
//! to the memory map behind it. That costs every access a call into the
//! filter and a second walk of a second space, and it costs the master its
//! direct path: an [`AccessCache`](super::AccessCache) and a
//! [`ReadCache`](super::ReadCache) hold plain stores, and a space whose only
//! region is a device has none. Issue #87 measured a core behind the filter
//! at about a quarter of the speed of the same core on the memory map, with
//! the firewall switched off.
//!
//! Nearly every one of those judgements has a fixed answer: the firewall is
//! disabled, or the access is nowhere near a protected segment. A
//! [`Transparency`] is how a filter says so, once, rather than on every
//! access.
//!
//! # The contract
//!
//! A [`MemOps`](super::MemOps) whose
//! [`transparency`](super::MemOps::transparency) returns `Some` is a
//! **filter** onto the space the transparency is
//! [attached](Transparency::attach) to, and promises three things:
//!
//! 1. **It forwards.** An access it lets through is made in the attached
//!    space at the *same* offset it was handed, with the same bytes and the
//!    same [`MemAttrs`](super::MemAttrs) — exactly what
//!    [`AddressSpace::read_bytes`](super::AddressSpace::read_bytes) and
//!    `write_bytes` of that space would do.
//! 2. **What it publishes is exact.** For every range it marks
//!    [`Clear`] with a permission, an access wholly inside the range that
//!    needs only that permission — [`Perms::READ`] for a load,
//!    [`Perms::EXEC`] for a fetch, [`Perms::WRITE`] for a store — is one the
//!    filter would let through **and that would change nothing in it**: no
//!    verdict that depends on anything but the range, no state moved, no
//!    side effect. The filter is not asked; skipping it must be
//!    unobservable.
//! 3. **It publishes before it changes.** Any change that would make a
//!    published range false — a register write, a state transition, a reset,
//!    a snapshot load — is [published](Transparency::publish) by the filter
//!    before the access or call that caused it returns. Publishing bumps the
//!    topology generation of every space the filter is mapped in, so each
//!    cache built on the old answer fails its next generation check and asks
//!    again.
//!
//! A filter that cannot keep 2 or 3 for some range simply does not publish
//! it: an access there goes to the filter as it always did. Publishing
//! nothing is always correct.
//!
//! # What a space does with one
//!
//! When it is flattened, a space notes each flat entry that is one such
//! filter — a single leaf, not rebasable, not repeating, accepting every
//! width from every master — as a **passage**. Then, and only for a space
//! that knows its own handle ([`AddressSpace::into_shared`]):
//!
//! * the plain stores it hands an [`AccessCache`](super::AccessCache) include,
//!   for each passage, the attached space's plain stores where they lie
//!   inside a clear range, with the permission the range, the passage's own
//!   mapping and the store all grant; and
//! * [`SpaceView::direct_span`](super::SpaceView::direct_span) — and so
//!   [`ReadCache`](super::ReadCache) — resolves an address in a passage
//!   through to the store behind it when the whole span is clear.
//!
//! Every other access is the filter's, unchanged. Nothing here changes what
//! [`AddressSpace::read`](super::AddressSpace::read) and `write` do: they
//! still call the filter for everything, so a master without a cache, a debug
//! access through the space and a test that asks the space directly all see
//! the filter judge as before.
//!
//! # Generations
//!
//! A cache keeps one number — the space's [`AddressSpace::generation`] — and
//! a passage adds two more reasons for it to move, both bumping it the way a
//! retopology does:
//!
//! * the filter publishes a different set of clear ranges; and
//! * the attached space is retopologised, or gains an exclusive-monitor
//!   registration ([`MonitorSlot::new`](super::MonitorSlot::new)), or is
//!   dropped — it notifies the transparencies watching it, which bump their
//!   spaces in turn.
//!
//! So every existing holder of a generation — an `AccessCache`, a
//! `ReadCache` slot, a kept [`DirectSpan`](super::DirectSpan), a JIT's
//! software TLB — stays exact with no change of its own. That is also the
//! contract a new access path (an IR lift's memory helpers) inherits: compare
//! the generation as every cache does, and a span from a passage is as good
//! as any other span for exactly as long as the generation stands.
//!
//! The order of operations is what makes one compare enough. A filter stores
//! its new ranges and *then* bumps; a space reads its generation, with
//! acquire ordering, *before* it reads the ranges or the attached space. So a
//! cache tagged with generation `g` was built from ranges at least as new as
//! the publication that produced `g`, and anything published later has moved
//! the generation past `g`.
//!
//! # The exclusive monitor
//!
//! A store through the filter tells two monitors: this space's, which the
//! cache tells as for any store, and the attached space's, which the filter's
//! forwarded write tells. A cache has no handle on the second, so a passage
//! grants [`Perms::WRITE`] only while the attached space's monitor has no
//! registration at all — there is nobody for the second note to reach — and
//! a registration made through [`MonitorSlot::new`](super::MonitorSlot::new)
//! bumps the generation so the next build takes `WRITE` away.
//!
//! # Not serialized
//!
//! A transparency is derived from the filter's state, and the filter
//! publishes it again from that state on a load. A passage is derived from
//! the topology. Neither appears in a snapshot.

use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use super::cache::QuickMap;
use super::flat::FlatLeaf;
use super::{AddressSpace, Perms};
use crate::core::sync::Mutex;
use crate::core::value::{Endian, Width};

/// One range a filter lets through untouched, in the filter's own offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Clear {
    /// First offset covered.
    pub start: u64,
    /// How many bytes.
    pub len: u64,
    /// Which accesses pass untouched: [`Perms::READ`] for loads,
    /// [`Perms::EXEC`] for fetches, [`Perms::WRITE`] for stores.
    pub perms: Perms,
}

impl Clear {
    /// The `len` bytes from `start`, clear for `perms`.
    #[must_use]
    pub const fn new(start: u64, len: u64, perms: Perms) -> Clear {
        Clear { start, len, perms }
    }

    /// The offset one past the last byte, saturating at the top.
    fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }
}

/// What a filter region publishes about the accesses it would let through
/// unjudged, and where it forwards them. See the module documentation for
/// the contract.
///
/// Owned by the filter, shared with the spaces it is mapped into through
/// [`MemOps::transparency`](super::MemOps::transparency).
#[derive(Debug, Default)]
pub struct Transparency {
    /// The clear ranges, sorted and not overlapping.
    clear: Mutex<Arc<[Clear]>>,
    /// The space accesses are forwarded to.
    ///
    /// Weak, for the reason the STM32 Firewall gives for its own handle: the
    /// filter is commonly reachable from that space, and a strong handle
    /// would be a cycle.
    downstream: Mutex<Weak<AddressSpace>>,
    /// The spaces that have built caches on this: bumped on every change.
    upstreams: Mutex<Vec<Weak<AddressSpace>>>,
}

impl Transparency {
    /// Nothing clear and nothing attached: every access goes to the filter.
    #[must_use]
    pub fn new() -> Transparency {
        Transparency::default()
    }

    /// Say which space the filter forwards to. A space that is retopologised
    /// afterwards, or dropped, invalidates what was built on it.
    pub fn attach(self: &Arc<Self>, downstream: &Arc<AddressSpace>) {
        *self.downstream.lock() = Arc::downgrade(downstream);
        downstream.watch(Arc::downgrade(self));
        self.invalidate();
    }

    /// Replace the clear ranges with `clear`, and invalidate every cache built
    /// on the old ones — unless they are the same, which costs nothing.
    ///
    /// Call it *before* the change it describes is visible to the next
    /// access: see the module documentation, "The contract".
    ///
    /// # Panics
    ///
    /// In debug builds, if two ranges overlap.
    pub fn publish(&self, mut clear: Vec<Clear>) {
        clear.retain(|c| c.len != 0 && !c.perms.is_none());
        clear.sort_by_key(|c| c.start);
        debug_assert!(
            clear.windows(2).all(|w| w[0].end() <= w[1].start),
            "overlapping clear ranges: {clear:?}"
        );
        {
            let mut current = self.clear.lock();
            if **current == *clear {
                return;
            }
            *current = Arc::from(clear);
        }
        self.invalidate();
    }

    /// The clear ranges as they stand.
    #[must_use]
    pub fn clear(&self) -> Arc<[Clear]> {
        Arc::clone(&self.clear.lock())
    }

    /// What every byte of `[start, start + len)` is clear for: the
    /// intersection of the ranges covering it, and [`Perms::NONE`] if any
    /// byte is in none of them.
    #[must_use]
    pub fn grants(&self, start: u64, len: u64) -> Perms {
        grants(&self.clear(), start, len)
    }

    /// The space accesses are forwarded to, while it exists.
    #[must_use]
    pub fn downstream(&self) -> Option<Arc<AddressSpace>> {
        self.downstream.lock().upgrade()
    }

    /// Bump the generation of every space built on this, so that their
    /// caches ask again.
    pub fn invalidate(&self) {
        // Handles taken under the lock and used — and dropped — outside it.
        let ups: Vec<Arc<AddressSpace>> = {
            let mut list = self.upstreams.lock();
            list.retain(|w| w.strong_count() != 0);
            list.iter().filter_map(Weak::upgrade).collect()
        };
        for up in &ups {
            // Release: a space that reads the new generation with acquire
            // reads the ranges stored before it.
            up.generation.fetch_add(1, Ordering::Release);
        }
    }

    /// Remember `upstream` as a space to bump. Idempotent.
    fn adopt(&self, upstream: &Weak<AddressSpace>) {
        let mut list = self.upstreams.lock();
        if !list.iter().any(|w| w.ptr_eq(upstream)) {
            list.push(Weak::clone(upstream));
        }
    }
}

/// [`Transparency::grants`] over a list of ranges.
fn grants(clear: &[Clear], start: u64, len: u64) -> Perms {
    if len == 0 {
        return Perms::NONE;
    }
    let Some(end) = start.checked_add(len) else {
        return Perms::NONE;
    };
    let mut at = start;
    let mut perms = Perms::RWX;
    // The first range that ends past `start`.
    let first = clear.partition_point(|c| c.end() <= start);
    for c in clear.get(first..).unwrap_or(&[]) {
        if c.start > at {
            return Perms::NONE;
        }
        perms = perms.intersect(c.perms);
        at = c.end();
        if at >= end {
            return perms;
        }
    }
    Perms::NONE
}

/// One flat entry of a space that is a filter with a [`Transparency`].
///
/// Derived from the flat view at every retopology and never serialized.
#[derive(Debug)]
pub(super) struct Passage {
    /// The entry's first address.
    pub(super) start: u64,
    /// How many addresses it covers.
    pub(super) len: u64,
    /// Which entry of the flat view.
    pub(super) index: usize,
    /// The filter's offset at `start`: the attached space's address of it.
    pub(super) offset: u64,
    /// What the mapping grants.
    pub(super) perms: Perms,
    /// The leaf's byte order — the one the filtered access is decoded in.
    pub(super) endian: Endian,
    /// What the filter publishes.
    pub(super) through: Arc<Transparency>,
    /// Whether this space has adopted the transparency yet.
    adopted: AtomicBool,
}

impl Passage {
    /// The passage a flat entry is, if it is one: one leaf that is a filter,
    /// with a fixed offset, no period, and constraints that leave nothing to
    /// check.
    pub(super) fn of(leaf: &FlatLeaf, start: u64, len: u64, index: usize) -> Option<Passage> {
        let super::FlatTarget::Io(ops, _) = leaf.target() else {
            return None;
        };
        let through = ops.transparency()?;
        let c = leaf.constraints();
        let permissive =
            c.min == Width::U8 && c.max == Width::U64 && !c.natural_alignment && c.any_master();
        if !permissive || leaf.is_rebasable() || leaf.period().is_some() || leaf.perms().is_none() {
            return None;
        }
        Some(Passage {
            start,
            len,
            index,
            offset: leaf.offset(),
            perms: leaf.perms(),
            endian: c.endian,
            through,
            adopted: AtomicBool::new(false),
        })
    }

    /// Have `this` — the space the passage is in — bumped by the
    /// transparency from now on. Must happen before the space reads its
    /// generation to build anything from the passage.
    pub(super) fn adopt(&self, this: &Weak<AddressSpace>) {
        if !self.adopted.load(Ordering::Acquire) {
            self.through.adopt(this);
            self.adopted.store(true, Ordering::Release);
        }
    }

    /// The attached space's address of `addr`, an address in the entry.
    pub(super) fn down(&self, addr: u64) -> u64 {
        self.offset.wrapping_add(addr.wrapping_sub(self.start))
    }
}

/// Where an access of `need` to `[addr, addr + len)` goes when the flat
/// entry holding it is a passage the whole range is clear through: the
/// space behind it, at which address, decoded in which byte order — under
/// which generation of this space.
///
/// What [`SpaceView::through_passage`] answers, for a cache that resolves
/// the memory behind a filter itself and keeps it by generation (a JIT's
/// software TLB, which wants a store and an addend rather than a
/// [`DirectSpan`](super::DirectSpan)).
#[derive(Debug)]
#[non_exhaustive]
#[doc(hidden)]
pub struct Through {
    /// The space the filter forwards to.
    pub down: Arc<AddressSpace>,
    /// `addr` in that space.
    pub addr: u64,
    /// The byte order the filtered access is decoded in: the passage's.
    pub endian: Endian,
    /// This space's generation, read after the passage was adopted and
    /// before the ranges were: what makes the answer exact is that it is
    /// still the generation when the answer is used.
    pub generation: u64,
}

impl super::SpaceView<'_> {
    /// The memory behind the passage that flat entry `index` is, for an
    /// access of `need` — [`Perms::READ`], [`Perms::WRITE`] or
    /// [`Perms::EXEC`] — to every byte of `[addr, addr + len)`, if the
    /// filter publishes all of it clear for that and the passage's mapping
    /// grants it.
    ///
    /// The same rules a cache built by the space keeps (`passing_map`,
    /// `passage_resolve`): only in a space that knows its own handle, the
    /// passage adopted before the generation is read and the generation read
    /// (acquire) before the ranges, and [`Perms::WRITE`] only while the space
    /// behind has no exclusive-monitor registration — a store served from
    /// the memory behind cannot tell that monitor.
    ///
    /// `None` is "the filter's", never an error. The caller resolves the
    /// address in [`Through::down`] itself, and keeps the answer exactly as
    /// long as this space's generation is [`Through::generation`].
    #[doc(hidden)]
    #[must_use]
    pub fn through_passage(
        &self,
        index: usize,
        addr: u64,
        len: u64,
        need: Perms,
    ) -> Option<Through> {
        let p = self.topo.passages.iter().find(|p| p.index == index)?;
        let end = addr.checked_add(len)?;
        if addr < p.start || end > p.start.checked_add(p.len)? {
            return None;
        }
        let this = &self.space().this;
        if this.strong_count() == 0 {
            return None;
        }
        p.adopt(this);
        let generation = self.space().generation.load(Ordering::Acquire);
        let down_addr = p.down(addr);
        if !p
            .through
            .grants(down_addr, len)
            .intersect(p.perms)
            .contains(need)
        {
            return None;
        }
        let down = p.through.downstream()?;
        if need.contains(Perms::WRITE) && down.monitor().has_registrations() {
            return None;
        }
        Some(Through {
            down,
            addr: down_addr,
            endian: p.endian,
            generation,
        })
    }
}

/// The plain stores of a space with passages: its own, and for each passage
/// the attached space's where they are clear.
pub(super) fn passing_map(own: &QuickMap, passages: &[Passage]) -> QuickMap {
    let mut map = own.clone_spans();
    for p in passages {
        let Some(down) = p.through.downstream() else {
            continue;
        };
        let clear = p.through.clear();
        if clear.is_empty() {
            continue;
        }
        // Mid-retopology: nothing consistent there, and the retopology will
        // bump this space when it closes.
        let Some((dmap, _)) = down.quick_map() else {
            continue;
        };
        let writable = !down.monitor().has_registrations();
        let window_end = p.offset.saturating_add(p.len);
        for c in clear.iter() {
            let lo = c.start.max(p.offset);
            let hi = c.end().min(window_end);
            if lo >= hi {
                continue;
            }
            let mut perms = c.perms.intersect(p.perms);
            if !writable {
                perms = perms.without(Perms::WRITE);
            }
            if perms.is_none() {
                continue;
            }
            dmap.each_within(lo, hi, |down_start, len, span| {
                let start = p.start.wrapping_add(down_start - p.offset);
                map.push_through(span, down_start, start, len, perms, p.endian);
            });
        }
    }
    map.finish()
}

#[cfg(test)]
mod tests {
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
}
