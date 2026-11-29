//! A master's own way to its plain stores, without the topology guard.
//!
//! [`AddressSpace::read`] and [`AddressSpace::write`] take the topology read
//! guard on every access, and once the lookup and the leaf had been made cheap
//! that guard *was* the access: a locked compare-exchange to take it and a
//! locked add to drop it, on one word, cost 7.7 ns a pair on the host this was
//! measured on, of an 11.5 ns fetch whose every other part came to under four.
//! No rearrangement inside the guard can get under it.
//!
//! The guard cannot simply go. It is what lets a retopology exclude every
//! access, and a space is shared — a cache of "where I looked last" kept *in*
//! the space would be written by every master at once. What a master can
//! legally own is its **own** copy of the answer, and that is what this is:
//!
//! * a [`QuickMap`] — the space's plain stores and nothing else, built once
//!   per retopology beside the flat view and shared out by `Arc`; and
//! * an [`AccessCache`] — one master's handle on the current map, with the
//!   topology generation it was taken under.
//!
//! An access through the cache compares that generation with
//! [`AddressSpace::generation`] — one relaxed load, no write to anything
//! shared — and, if the address is in the map, goes straight to the store.
//! Everything else is handed to the space unchanged. `ROADMAP.md` §4.1 puts a
//! software TLB *above* the address space for exactly this reason;
//! [`ReadCache`](super::ReadCache) is the page-granular, read-only form of it,
//! and this is the form that also stores and has no pages to collide.
//!
//! # Exactness
//!
//! An access through the cache is **the access the space would have made**:
//! the same value, the same error, the same bytes stored, the same dirty page,
//! the same call to the exclusive monitor on both sides of a store and — for a
//! [`MemAttrs::debug`] store — the same absence of one. That holds because the
//! map contains only what [`FlatEntry::quick_load`] and
//! [`FlatEntry::quick_store`] already answer without consulting anything but
//! the leaf, and makes the same final call they make. Concretely an entry is
//! in the map only if it is a single leaf that is RAM or ROM, whose window
//! does not repeat, whose constraints accept every width at any alignment
//! from any master, and — the one condition the in-space quick path does not
//! need — which is **not rebasable**: a bank switch slides a leaf's offset
//! and deliberately bumps no generation (see the module docs of
//! [`space`](super), "Two kinds of change"), so an offset copied out of one
//! would go stale with nothing to notice it. A device is never in the map, so
//! no side effect can be skipped and requester-based access control, which is
//! a device's to enforce, is always reached.
//!
//! # What "current" means
//!
//! An access is linearised at its generation check. A retopology on another
//! thread that completes after the check and before the store is one the
//! access is deemed to have preceded: it lands in the store that was mapped
//! when it was issued, which the cache holds alive. That is the contract every
//! derived cache in the tree already has (`ROADMAP.md` §15, invariant 3), and
//! it is weaker than the guard's in one way worth stating: while a
//! [`TopologyGuard`](super::TopologyGuard) is *open*, [`AddressSpace::read`]
//! answers [`BusError::Retry`](crate::core::BusError::Retry) and a cache whose
//! generation still matches answers from the map as it stood. A retopology is
//! made at a safe point, with the CPUs it could race stopped, so no guest can
//! observe the difference; a caller that needs the guard's exclusion — a
//! snapshot — takes the guard.
//!
//! # No `unsafe`
//!
//! Stores are reached by offset through their own bounds-checked accessors,
//! never through a host pointer (`ROADMAP.md` §11.2).
//!
//! [`AddressSpace::read`]: super::AddressSpace::read
//! [`AddressSpace::write`]: super::AddressSpace::write
//! [`AddressSpace::generation`]: super::AddressSpace::generation
//! [`FlatEntry::quick_load`]: super::FlatEntry
//! [`FlatEntry::quick_store`]: super::FlatEntry
//! [`MemAttrs::debug`]: super::MemAttrs::debug

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::flat::{Buckets, Spanned};
use super::{AddressSpace, FlatTarget, FlatView, MemAttrs, MemResult, Perms, RamStore, RomStore};
use crate::core::value::{Endian, Width};

/// The memory behind one [`Span`].
#[derive(Debug)]
enum Store {
    /// Writable memory.
    Ram(Arc<RamStore>),
    /// Read-only memory. Never reached by a store: a span over ROM does not
    /// carry [`Perms::WRITE`].
    Rom(Arc<RomStore>),
}

/// One flat entry that is a plain store, as a master may keep it.
#[derive(Debug)]
struct Span {
    /// First guest address covered.
    start: u64,
    /// How many bytes.
    len: u64,
    /// Offset in the store of the byte at `start`. Fixed: a rebasable leaf is
    /// not in the map.
    offset: u64,
    /// The permissions under which this span answers — the leaf's
    /// `FlatLeaf::quick`, so already less whatever the mapping withheld, and
    /// less [`Perms::WRITE`] where writes go to another chip.
    perms: Perms,
    endian: Endian,
    store: Store,
}

impl Spanned for Span {
    #[inline(always)]
    fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }
}

/// The plain stores of one space at one topology generation.
///
/// Derived state (`CLAUDE.md`, *Devices*): rebuilt from the flat view on every
/// retopology, never serialized, and immutable once built — which is what
/// lets it be shared by `Arc` and read with no lock at all.
///
/// It holds stores and never a device, deliberately. A map that kept the
/// whole flat view would keep every [`MemOps`](super::MemOps) of the machine
/// alive from inside every CPU, and a device that holds its CPU would then be
/// a cycle nothing ever collects.
#[derive(Debug, Default)]
pub(super) struct QuickMap {
    spans: Vec<Span>,
    buckets: Buckets,
}

impl QuickMap {
    /// The plain stores of `flat`.
    pub(super) fn build(flat: &FlatView) -> QuickMap {
        let spans: Vec<Span> = flat
            .entries()
            .iter()
            .filter_map(|e| {
                let leaf = e.leaf()?;
                let perms = leaf.quick();
                if perms.is_none() || leaf.is_rebasable() {
                    return None;
                }
                let store = match leaf.target() {
                    FlatTarget::Ram(s) => Store::Ram(Arc::clone(s)),
                    FlatTarget::Rom { store, .. } => Store::Rom(Arc::clone(store)),
                    FlatTarget::Io(..) => return None,
                };
                Some(Span {
                    start: e.start(),
                    len: e.len(),
                    offset: leaf.offset(),
                    perms,
                    endian: leaf.constraints().endian,
                    store,
                })
            })
            .collect();
        let buckets = Buckets::build(&spans);
        QuickMap { spans, buckets }
    }

    /// The span holding all `width` bytes at `addr`, and how far in.
    #[inline(always)]
    fn at(&self, addr: u64, width: Width) -> Option<(&Span, u64)> {
        let span = self.spans.get(self.buckets.find(&self.spans, addr)?)?;
        let rel = addr.wrapping_sub(span.start);
        (span.len.saturating_sub(rel) >= width.bytes()).then_some((span, rel))
    }

    /// `FlatEntry::quick_load`, from the map: the load, or `None` for
    /// anything the space has to decide.
    #[inline(always)]
    pub(super) fn load(&self, addr: u64, width: Width, attrs: MemAttrs) -> Option<MemResult<u64>> {
        let (span, rel) = self.at(addr, width)?;
        if !span.perms.contains(attrs.read_perm()) {
            return None;
        }
        let off = span.offset.wrapping_add(rel);
        Some(match &span.store {
            Store::Ram(s) => s.read_value(off, width, span.endian),
            Store::Rom(s) => s.read_value(off, width, span.endian),
        })
    }

    /// `FlatEntry::quick_store`, from the map: where the store lands, or
    /// `None` for anything the space has to decide.
    #[inline(always)]
    pub(super) fn store(&self, addr: u64, width: Width) -> Option<(&RamStore, u64, Endian)> {
        let (span, rel) = self.at(addr, width)?;
        if !span.perms.contains(Perms::WRITE) {
            return None;
        }
        match &span.store {
            Store::Ram(s) => Some((s, span.offset.wrapping_add(rel), span.endian)),
            Store::Rom(_) => None,
        }
    }
}

/// One master's guard-free path to a space's plain stores.
///
/// [`AccessCache::read`] is [`AddressSpace::read`] and [`AccessCache::write`]
/// is [`AddressSpace::write`] — the same result and the same effects, as the
/// header of `core/space/cache.rs` argues — for a master that issues many of
/// them: a CPU core's fetches, loads and stores. What a hit skips is the
/// topology guard.
/// What a miss costs is the generation compare and one failed lookup before
/// the space is asked exactly as it would have been.
///
/// # Holding one
///
/// Per master, and not shared: it is `&mut self` on every access, and it
/// belongs beside the `Arc<AddressSpace>` it is used with. It checks that it
/// is being handed the space it last looked at, by address, so two spaces
/// that happen to be at the same generation are not confused; a holder that
/// is moved to a new space should still [`clear`](AccessCache::clear) it, so
/// that the old space's stores are not kept alive by a core that has left.
///
/// Derived state: never serialized, and [`Clone`] yields an **empty** cache
/// rather than a copy — the one reason a core's state is cloned is to
/// snapshot it, and a snapshot carries no derived state.
///
/// [`AddressSpace::read`]: super::AddressSpace::read
/// [`AddressSpace::write`]: super::AddressSpace::write
#[derive(Debug, Default)]
pub struct AccessCache {
    /// The map as of `generation`, or `None` before the first access and
    /// after one that found the space mid-retopology.
    pub(super) map: Option<Arc<QuickMap>>,
    /// The generation `map` was taken under. Zero is never a space's
    /// generation, so an empty cache matches nothing.
    pub(super) generation: u64,
    /// The address of the space `map` belongs to.
    space: usize,
}

impl Clone for AccessCache {
    fn clone(&self) -> AccessCache {
        AccessCache::new()
    }
}

impl AccessCache {
    /// An empty cache.
    #[must_use]
    pub const fn new() -> AccessCache {
        AccessCache {
            map: None,
            generation: 0,
            space: 0,
        }
    }

    /// Forget everything, and let go of the stores. Never needed for
    /// correctness while the holder stays on one space.
    pub fn clear(&mut self) {
        *self = AccessCache::new();
    }

    /// [`AddressSpace::read`](super::AddressSpace::read), served from the
    /// store where `addr` is plain memory.
    ///
    /// # Errors
    ///
    /// Exactly those of the read it replaces.
    ///
    /// # `inline(always)`
    ///
    /// On this, [`write`](AccessCache::write) and the lookups under them, for
    /// the reason [`ReadCache::read`](super::ReadCache::read) gives: with a
    /// plain `#[inline]` LLVM inlines the hit path while there is one caller
    /// and stops when a second core adopts it, so the first adopter's fast
    /// path would get slower each time another core gained one.
    #[inline(always)]
    pub fn read(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        if let Some(map) = self.map(space)
            && let Some(res) = map.load(addr, width, attrs)
        {
            return res;
        }
        // A device, a region with rules, a hole, a straddle, a refused
        // permission — or a space in the middle of a retopology.
        space.read(addr, width, attrs)
    }

    /// [`AddressSpace::write`](super::AddressSpace::write), made straight
    /// into the store where `addr` is plain RAM.
    ///
    /// The exclusive monitor hears of it on both sides, as it does from the
    /// space, and a [`MemAttrs::debug`](super::MemAttrs::debug) store tells
    /// it nothing, as there. What the caller owes any *other* observer of its
    /// stores — a translation cache to invalidate — it owes exactly as it did
    /// when it called the space.
    ///
    /// # Errors
    ///
    /// Exactly those of the write it replaces.
    #[inline(always)]
    pub fn write(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        if let Some(map) = self.map(space)
            && let Some((store, off, endian)) = map.store(addr, width)
        {
            if attrs.debug {
                return store.write_value(off, width, value, endian);
            }
            let total = width.bytes();
            space.monitor().note_store(addr, total);
            let res = store.write_value(off, width, value, endian);
            space.monitor().note_store(addr, total);
            return res;
        }
        space.write(addr, width, value, attrs)
    }

    /// The current map of `space`, refreshed if the space has been
    /// retopologised — or is not the one this cache last saw.
    #[inline(always)]
    fn map(&mut self, space: &AddressSpace) -> Option<&QuickMap> {
        if self.generation != space.generation() || self.space != core::ptr::from_ref(space).addr()
        {
            self.refill(space);
        }
        self.map.as_deref()
    }

    /// Out of line on purpose: this is the miss, taken once per retopology.
    #[inline(never)]
    fn refill(&mut self, space: &AddressSpace) {
        match space.quick_map() {
            Some((map, generation)) => {
                self.map = Some(map);
                self.generation = generation;
                self.space = core::ptr::from_ref(space).addr();
            }
            // Mid-retopology: nothing consistent to keep. The access goes to
            // the space, which answers `Retry`, and the next one asks again.
            None => self.clear(),
        }
    }
}
