//! A span of a space resolved once to the memory behind it, for a master
//! that reads the same page again and again.
//!
//! [`AddressSpace::read`] takes the topology read guard, walks the dispatch
//! table to a [`FlatEntry`](super::FlatEntry), checks permissions and
//! constraints, and only then reads a byte out of a store. For an interpreter
//! fetching an instruction stream that is the same answer several times per
//! guest instruction: the bytes of one instruction nearly always sit in one
//! page, and so do the bytes of the next. A [`DirectSpan`] is that answer kept
//! — *which store, at what offset* — together with the topology generation it
//! was taken under, which is the one thing that can make it wrong
//! (`ROADMAP.md` §15, invariant 3).
//!
//! # Exactness
//!
//! A read through a span must be **bit-identical** to the read
//! [`AddressSpace::read`] would have made, errors included, or the cache is a
//! source of divergence rather than speed. So a span exists only where the
//! slow path cannot fail and has nothing left to decide, and each refusal in
//! [`SpaceView::direct_span`] is one of those decisions:
//!
//! * One flat entry covers the **whole** span, and it is a single leaf — a
//!   combined (wired-or) range has several responders and no one store.
//! * The leaf is RAM or ROM. A device is a call, every time.
//! * The leaf is not **rebasable**. A bank switch slides its offset and
//!   deliberately bumps no generation (see the module docs of
//!   [`space`](super), "Two kinds of change"), so an offset taken from one
//!   would go stale with nothing to notice it.
//! * The span does not cross a **wrap**: a mirrored window starts its offset
//!   again every period, and one offset cannot express that. A span that
//!   lies inside one period is the plain memory it looks like.
//! * The mapping grants the permission asked for.
//! * The constraints are permissive — every width, any alignment, no
//!   secure-only or privileged-only rule — so there is no check left that
//!   depends on the access.
//! * The store really holds every byte of the span.
//!
//! These are the conditions `jit::Tlb::fill` already caches a page under,
//! less the one it needs and a reader does not: a *directed* entry, whose
//! writes go somewhere other than its reads, is still one store to read from.
//!
//! # Read-only on purpose
//!
//! A store is more than its bytes: it marks the dirty bitmap, it ends other
//! masters' exclusive reservations ([`Monitor`](super::Monitor)), and a
//! translation cache has to hear about it. Nothing here writes, so none of
//! that can be skipped by accident.
//!
//! # No `unsafe`
//!
//! The bytes are reached by offset through the store's own bounds-checked
//! accessors, never through a host pointer — which is what keeps this working
//! when guest RAM lives in a `SharedArrayBuffer` (`ROADMAP.md` §11.2).
//!
//! [`AddressSpace::read`]: super::AddressSpace::read

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::{
    AddressSpace, EntryKind, FlatTarget, MemAttrs, MemResult, MonitorSlot, Perms, RamStore,
    RomStore, SpaceView,
};
use crate::value::{Endian, Width};
use ::core::sync::atomic::Ordering;

/// The memory behind a [`DirectSpan`].
#[derive(Debug, Clone)]
enum Backing {
    /// Writable memory, read with relaxed atomic loads — the same loads
    /// [`RamStore::read_value`] makes, so a store by another master is seen
    /// exactly as early as the slow path would see it.
    Ram(Arc<RamStore>),
    /// Read-only memory.
    Rom(Arc<RomStore>),
}

/// A contiguous span of a space, resolved to the store that backs it.
///
/// Valid for exactly as long as [`AddressSpace::generation`] still answers
/// [`DirectSpan::generation`]; the holder compares the two before every use
/// and throws the span away when they differ. It holds its store alive, so a
/// span that outlives its mapping is merely stale, never dangling.
///
/// [`AddressSpace::generation`]: super::AddressSpace::generation
#[derive(Debug, Clone)]
pub struct DirectSpan {
    backing: Backing,
    /// Offset in the store of the span's first byte.
    offset: u64,
    /// How many bytes the span covers.
    len: u64,
    endian: Endian,
    generation: u64,
}

impl DirectSpan {
    /// The topology generation this resolution was taken under.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// How many bytes the span covers.
    #[inline]
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the span covers nothing. Never true of one
    /// [`SpaceView::direct_span`] returned.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The byte order of the region behind the span.
    #[inline]
    #[must_use]
    pub fn endian(&self) -> Endian {
        self.endian
    }

    /// The byte `at` bytes into the span, or `None` past its end.
    #[inline]
    #[must_use]
    pub fn read_u8(&self, at: u64) -> Option<u8> {
        if at >= self.len {
            return None;
        }
        // `offset + at` cannot wrap: `direct_span` proved `offset + len` is
        // inside the store.
        let off = self.offset + at;
        match &self.backing {
            Backing::Ram(s) => s.read_u8(off).ok(),
            Backing::Rom(s) => s
                .read_value(off, Width::U8, Endian::Little)
                .ok()
                .map(|v| v as u8),
        }
    }

    /// The `width`-byte value `at` bytes into the span, in the region's byte
    /// order, or `None` if it does not lie wholly inside the span.
    // The width is constant at instruction fetch sites. Keep the
    // bounds test, backing selection and load in that caller so they
    // specialize together, as for `AccessSpan::read_value`.
    #[inline(always)]
    #[must_use]
    pub fn read_value(&self, at: u64, width: Width) -> Option<u64> {
        let end = at.checked_add(width.bytes())?;
        if end > self.len {
            return None;
        }
        let off = self.offset + at;
        match &self.backing {
            Backing::Ram(s) => s.read_value(off, width, self.endian).ok(),
            Backing::Rom(s) => s.read_value(off, width, self.endian).ok(),
        }
    }
}

/// One remembered page of a [`ReadCache`].
#[derive(Debug)]
struct Slot {
    /// The page's address, or [`Slot::EMPTY`].
    page: u64,
    /// The topology generation the answer was taken under.
    generation: u64,
    /// What a read of the page may be checked for and still be served from
    /// `span`: the permissions of the mapping behind it, less
    /// [`Perms::WRITE`] — the span cannot write — and nothing at all for a
    /// page with no span.
    ///
    /// Not "the permission the slot was filled for", which is what this was:
    /// a page then had one answer for a fetch and another for a load, and a
    /// literal pool beside the code that reads it refilled the slot on every
    /// access. Whether a page is plain memory does not depend on who asks;
    /// only whether they may read it does, and that is this one test.
    grants: Perms,
    /// The store behind the page, or `None` for a page that has to keep
    /// taking [`AddressSpace::read`](super::AddressSpace::read) — which is
    /// worth remembering too, or every access to a device page would probe
    /// the flat view twice.
    span: Option<DirectSpan>,
}

impl Slot {
    /// No page address equals this: its low twelve bits are set.
    const EMPTY: u64 = u64::MAX;
}

/// A master's own cache of [`DirectSpan`]s, one per page it has read lately.
///
/// The software TLB `ROADMAP.md` §4.1 puts *above* the address space, in its
/// plainest form: direct-mapped on the page number, read-only, and exact.
/// [`ReadCache::read`] is [`AddressSpace::read`] — the same value and the same
/// errors, because a page is served from here only under the conditions in the
/// module docs and everything else is handed to the space unchanged.
/// What a hit skips is the topology read guard, the dispatch table, the flat
/// entry and the checks, which is most of what a load from RAM costs.
///
/// # The table
///
/// [`ReadCache::SLOTS`] slots in sets of two, the set chosen by the low bits
/// of the page number, and a slot keyed on the page alone. Both halves of
/// that are the repair of a pattern that used to make this cache several
/// times dearer than not having one — a refill is a guarded probe of the
/// space, 290 host instructions against 70 for a hit and 170 for a plain
/// [`AddressSpace::read`] — and both patterns are ordinary:
///
/// * **Two hot pages with one index.** A microcontroller's flash and RAM
///   both start on a large power-of-two boundary, so its program counter and
///   its stack are in pages that differ only above the index bits. Direct
///   mapped, each evicted the other on every access; with two ways they sit
///   side by side. A third such page takes the place of the one found
///   longest ago.
/// * **A fetch and a load of the same page.** A literal pool is *loaded*
///   from the page the code beside it is *fetched* from. A slot used to be
///   filled for one permission; it now records what the mapping grants and
///   serves either.
///
/// [`AccessCache`](super::AccessCache) keeps whole regions rather than pages,
/// so it has no table to collide in at all, and it also stores; it is what a
/// new adopter should reach for. This type stays for the holder that wants
/// the [`DirectSpan`] itself, as something to keep.
///
/// Per master and not shared: the holder passes the same space every time.
/// A cache that has been used with one space and is handed another would
/// answer from the first for as long as the two generations happened to
/// agree, so a core that is attached to a new space starts a new cache.
///
/// Derived state (`CLAUDE.md`, *Devices*): never serialized, and
/// [`Clone`] yields an **empty** cache rather than a copy — the one reason a
/// core's state is cloned is to snapshot it, and a snapshot carries no
/// derived state.
///
/// [`AddressSpace::read`]: super::AddressSpace::read
#[derive(Debug, Default)]
pub struct ReadCache {
    /// Empty until the first read, so constructing a core allocates nothing.
    slots: Vec<Slot>,
    /// How many times a slot has been filled, for the tests that pin which
    /// access patterns do not refill.
    #[cfg(test)]
    fills: u32,
}

impl Clone for ReadCache {
    fn clone(&self) -> ReadCache {
        ReadCache::new()
    }
}

impl ReadCache {
    /// The granule: 4 KiB, the smallest page any guest in the tree maps.
    pub const PAGE: u64 = 0x1000;

    /// How many pages are remembered. A power of two, because the index is a
    /// mask.
    pub const SLOTS: usize = 64;

    /// How many sets the slots are in: two slots each.
    const SETS: usize = Self::SLOTS / 2;

    /// An empty cache.
    #[must_use]
    pub const fn new() -> ReadCache {
        ReadCache {
            slots: Vec::new(),
            #[cfg(test)]
            fills: 0,
        }
    }

    /// Forget everything. Never needed for correctness within one space — a
    /// stale slot fails its own generation test — and required when the
    /// holder is moved to another.
    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// [`AddressSpace::read`](super::AddressSpace::read), served from a
    /// remembered store where the page allows it.
    ///
    /// # Errors
    ///
    /// Exactly those of the read it replaces.
    ///
    /// # `inline(always)`
    ///
    /// `CLAUDE.md` allows `#[inline]` on a hot-path accessor and nothing
    /// stronger, so the stronger form owes a reason, and it is the one
    /// [`RamStore::read_value`] gives: with a plain `#[inline]` LLVM inlines
    /// this into its caller while there is one caller and into none of them
    /// once there are two. Every core that adopts the cache is another call
    /// site, so the first adopter's fast path got slower each time another
    /// core gained one — measured on a riscv64 Linux boot, the interpreter
    /// went from 760 to 800 host instructions per guest instruction when
    /// `cpu::arm::a64` became the second, and is at 773 with this.
    #[inline(always)]
    pub fn read(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        if let Some(span) = self.span_at(space, addr, attrs.read_perm())
            && let Some(value) = span.read_value(addr & (Self::PAGE - 1), width)
        {
            return Ok(value);
        }
        // A page that is not plain memory, or an access that runs off the end
        // of the one that is.
        space.read(addr, width, attrs)
    }

    /// The store behind the page holding `addr`, for reads checked against
    /// `need`, if that page is one a [`DirectSpan`] can describe. The span
    /// starts at the page, not at `addr`.
    ///
    /// For a holder that reads many bytes of one page in a row and would
    /// rather index the span itself than come back through
    /// [`read`](ReadCache::read) for each.
    ///
    /// `inline(always)` with [`read`](ReadCache::read), and for its reason:
    /// this is the whole of that function's fast path.
    #[inline(always)]
    pub fn span_at(&mut self, space: &AddressSpace, addr: u64, need: Perms) -> Option<&DirectSpan> {
        let page = addr & !(Self::PAGE - 1);
        let set = ((page >> 12) as usize & (Self::SETS - 1)) * 2;
        let generation = space.generation();
        let fresh = |s: &Slot| s.page == page && s.generation == generation;
        // The slot found most recently is the set's first, and a hit on the
        // second leaves both where they are: two pages used by turns stay
        // put, which is the case two ways exist for.
        let way = if self.slots.get(set).is_some_and(fresh) {
            set
        } else if self.slots.get(set + 1).is_some_and(fresh) {
            set + 1
        } else {
            self.fill(space, set, page, generation);
            set
        };
        let slot = self.slots.get(way)?;
        // A page with no span grants nothing, so this is also the test that
        // there is one.
        if slot.grants.contains(need) {
            slot.span.as_ref()
        } else {
            None
        }
    }

    /// Out of line on purpose: this is the miss, and its probe of the flat
    /// view has no business in the hit's code.
    ///
    /// The new answer goes in the set's first slot and what was there moves
    /// to the second, so the page evicted is the one found longest ago.
    #[inline(never)]
    fn fill(&mut self, space: &AddressSpace, set: usize, page: u64, generation: u64) {
        if self.slots.is_empty() {
            self.slots.resize_with(Self::SLOTS, || Slot {
                page: Slot::EMPTY,
                generation: 0,
                grants: Perms::NONE,
                span: None,
            });
        }
        #[cfg(test)]
        {
            self.fills += 1;
        }
        let found = space
            .try_view()
            .and_then(|view| view.direct_resolve(page, Self::PAGE));
        if set + 1 < self.slots.len() {
            self.slots.swap(set, set + 1);
        }
        let Some(slot) = self.slots.get_mut(set) else {
            return;
        };
        // The span's own generation where there is one: it was read under the
        // guard that walked the map. Otherwise the one read before the probe,
        // which is the older of the two a racing retopology could leave and so
        // the one that makes the next use probe again.
        slot.generation = found
            .as_ref()
            .map_or(generation, |(span, _)| span.generation());
        slot.page = page;
        // The span cannot write, and says so by never granting it.
        slot.grants = found
            .as_ref()
            .map_or(Perms::NONE, |(_, perms)| perms.without(Perms::WRITE));
        slot.span = found.map(|(span, _)| span);
    }
}

impl SpaceView<'_> {
    /// Resolve the `len` bytes at `addr` to the store behind them, if a read
    /// of any width anywhere in that span is one this view could not refuse.
    ///
    /// `need` is the permission the reads will be checked for —
    /// [`MemAttrs::read_perm`](super::MemAttrs::read_perm) of the attributes
    /// they would have carried, so a master that marks its fetches asks for
    /// [`Perms::EXEC`] and one that does not asks for [`Perms::READ`]. A
    /// request that includes [`Perms::WRITE`] is refused: the span cannot
    /// write.
    ///
    /// `None` is "take the slow path", never an error; see the
    /// module docs for each condition.
    #[must_use]
    pub fn direct_span(&self, addr: u64, len: u64, need: Perms) -> Option<DirectSpan> {
        if need.contains(Perms::WRITE) {
            return None;
        }
        let (span, perms) = self.direct_resolve(addr, len)?;
        perms.contains(need).then_some(span)
    }

    /// Resolve a writable plain RAM span. The span can contain two
    /// elements, so validate the access constraints at the element width.
    fn writable_ram(&self, addr: u64, width: Width, len: u64) -> Option<(&RamStore, u64, Endian)> {
        let end = addr.checked_add(len)?;
        let index = self.locate(addr)?;
        let entry = self.flat_view().entry(index)?;
        if entry.start() > addr || entry.end() < end || entry.write_to().is_some() {
            return None;
        }
        let EntryKind::Single(leaf) = entry.kind() else {
            return None;
        };
        let FlatTarget::Ram(store) = leaf.target() else {
            return None;
        };
        let c = leaf.constraints();
        let offset = leaf.offset_of(addr - entry.start());
        // The checks a write through the space makes of this access
        // (`FlatLeaf::write_value`), for any master: one it would refuse is
        // the slow path's to refuse.
        let fits = c.any_master()
            && (c.min.bytes()..=c.max.bytes()).contains(&width.bytes())
            && (!c.natural_alignment || offset.is_multiple_of(width.bytes()));
        if leaf.is_rebasable() || !fits || !leaf.perms().contains(Perms::WRITE) {
            return None;
        }
        if let Some(period) = leaf.period()
            && offset.checked_add(len).is_none_or(|end| end > period)
        {
            return None;
        }
        Some((store, offset, c.endian))
    }

    /// Commit a single store-conditional or store-exclusive after checking
    /// the physical reservation under the same guard as store notification.
    /// The caller holds the bus lock. The value compared is the unextended
    /// value read by the matching load-exclusive. A completed store of the
    /// same value still invalidates the reservation.
    ///
    /// Returns `None` for non-RAM and inaccessible or misaligned spans.
    /// The caller performs the device access and clears its reservation in
    /// that case. A supported attempt consumes the matching claim.
    #[must_use]
    pub fn store_exclusive_ram(
        &self,
        slot: &MonitorSlot,
        addr: u64,
        width: Width,
        expected: u64,
        value: u64,
    ) -> Option<MemResult<bool>> {
        let len = width.bytes();
        let (store, offset, endian) = self.writable_ram(addr, width, len)?;
        if !addr.is_multiple_of(len) || !offset.is_multiple_of(len) {
            return None;
        }
        Some(self.space().monitor().commit_ram(slot, addr, len, || {
            if store.read_value(offset, width, endian)? != expected {
                return Ok(false);
            }
            if let Some(old) = store.update_value(offset, width, endian, |old| {
                if old == expected { value } else { old }
            })? {
                return Ok(old == expected);
            }
            // No native atomic at this width. The notification guard
            // still protects against stores through this space.
            store.write_value(offset, width, value, endian)?;
            Ok(true)
        }))
    }

    /// Commit two elements as one exclusive operation on an aligned RAM
    /// span. Elements are in increasing address order, each in the region's
    /// byte order. The caller holds the bus lock. The slot must cover both
    /// elements. A mismatching element leaves both untouched.
    ///
    /// Returns `None` if the pair cannot be resolved to one writable RAM
    /// region, so the caller can use its device path. As with
    /// [`Self::store_exclusive_ram`], raw host-pointer writes and writes
    /// through other address spaces bypass this space's monitor.
    #[must_use]
    pub fn store_exclusive_pair_ram(
        &self,
        slot: &MonitorSlot,
        addr: u64,
        width: Width,
        expected: [u64; 2],
        values: [u64; 2],
    ) -> Option<MemResult<bool>> {
        let len = width.bytes() * 2;
        let (store, offset, endian) = self.writable_ram(addr, width, len)?;
        if !addr.is_multiple_of(len) || !offset.is_multiple_of(len) {
            return None;
        }
        Some(self.space().monitor().commit_ram(slot, addr, len, || {
            store.store_exclusive_pair(offset, width, endian, expected, values)
        }))
    }

    /// Replace the naturally aligned `width`-byte value at `addr` with `f` of
    /// it as one host atomic read-modify-write, when `addr` is plain RAM this
    /// view lets any master write: the old value, telling the exclusive
    /// monitor of the store as a write through the space does.
    ///
    /// `None` is "do it the old way" — anything that is not such RAM, or a
    /// store that cannot make it one host operation
    /// ([`RamStore::update_value`](super::RamStore::update_value)) — and
    /// nothing has been touched. The caller holds the bus lock, as for any
    /// atomic read-modify-write; this is what makes the operation atomic
    /// against a sibling's *plain* store too, which the lock does not.
    #[must_use]
    pub fn update_ram(
        &self,
        addr: u64,
        width: Width,
        f: impl FnMut(u64) -> u64,
    ) -> Option<MemResult<u64>> {
        let len = width.bytes();
        let (store, offset, endian) = self.writable_ram(addr, width, len)?;
        // The monitor is told on both sides of the store, as a write through
        // the space tells it (`Access::write`).
        let monitor = self.space().monitor();
        monitor.note_store(addr, len);
        let done = match store.update_value(offset, width, endian, f) {
            Ok(None) => return None,
            Ok(Some(old)) => Some(Ok(old)),
            Err(e) => Some(Err(e)),
        };
        monitor.note_store(addr, len);
        done
    }

    /// Store `new` over the naturally aligned `width`-byte value at `addr` if
    /// it still holds `expected`, as one host compare-exchange, when `addr`
    /// is plain RAM ([`SpaceView::update_ram`]): whether it did.
    ///
    /// For a locked read-modify-write whose value is computed by the
    /// instruction rather than by a closure — an x86 `LOCK` instruction, an
    /// a64 store-exclusive — and which has read `expected` under the bus lock:
    /// `false` is a sibling's plain store landing in between, and the caller
    /// does the instruction again. `None`, with nothing touched, where
    /// `update_ram` answers `None`.
    #[must_use]
    pub fn compare_exchange_ram(
        &self,
        addr: u64,
        width: Width,
        expected: u64,
        new: u64,
    ) -> Option<MemResult<bool>> {
        self.update_ram(addr, width, |cur| if cur == expected { new } else { cur })
            .map(|done| done.map(|old| old == expected))
    }

    /// [`direct_span`](SpaceView::direct_span) less its one question about
    /// the reader: the store behind the span, with the permissions its
    /// mapping grants, for a caller that will put that question per read —
    /// [`ReadCache`], whose slot serves fetches and loads alike.
    ///
    /// Every other condition is a fact about the span and is tested here.
    fn direct_resolve(&self, addr: u64, len: u64) -> Option<(DirectSpan, Perms)> {
        if len == 0 {
            return None;
        }
        let end = addr.checked_add(len)?;
        let index = self.locate(addr)?;
        let entry = self.flat_view().entry(index)?;
        if entry.start() > addr || entry.end() < end {
            return None;
        }
        let EntryKind::Single(leaf) = entry.kind() else {
            return None;
        };
        if let FlatTarget::Io(..) = leaf.target() {
            return self.passage_resolve(index, addr, len);
        }
        if leaf.is_rebasable() {
            return None;
        }
        let c = leaf.constraints();
        let permissive =
            c.min == Width::U8 && c.max == Width::U64 && !c.natural_alignment && c.any_master();
        if !permissive {
            return None;
        }
        let offset = leaf.offset_of(addr - entry.start());
        // A window that repeats wraps its offset every period, and one
        // offset cannot say that — but a span that ends at or before the
        // wrap never meets it. `offset` is already reduced into the period.
        if let Some(period) = leaf.period()
            && offset.checked_add(len).is_none_or(|end| end > period)
        {
            return None;
        }
        let (backing, store_len) = match leaf.target() {
            FlatTarget::Ram(s) => (Backing::Ram(Arc::clone(s)), s.len()),
            FlatTarget::Rom { store, .. } => (Backing::Rom(Arc::clone(store)), store.len()),
            _ => return None,
        };
        if offset.checked_add(len)? > store_len {
            return None;
        }
        let span = DirectSpan {
            backing,
            offset,
            len,
            endian: c.endian,
            // Read under the view's guard, which excludes the retopology that
            // would bump it: this is the generation of what was just walked.
            generation: self.space().generation(),
        };
        Some((span, leaf.perms()))
    }

    /// [`direct_resolve`](SpaceView::direct_resolve) for a span inside entry
    /// `index`, a device: the memory behind it, if the entry is a passage
    /// (`passage`) and the whole span is clear.
    ///
    /// The span is tagged with this space's generation, read after the
    /// passage is adopted and before the transparency and the attached space
    /// are — `passage`, "Generations" — and decoded in the passage's byte
    /// order, which is the one the filtered access is decoded in.
    #[inline(never)]
    fn passage_resolve(&self, index: usize, addr: u64, len: u64) -> Option<(DirectSpan, Perms)> {
        let p = self.topo.passages.iter().find(|p| p.index == index)?;
        let this = &self.space().this;
        if this.strong_count() == 0 {
            return None;
        }
        p.adopt(this);
        let generation = self.space().generation.load(Ordering::Acquire);
        let published = p.through.published();
        let at = p.filter_offset(addr);
        let clear = published.grants(at, len).intersect(p.perms);
        if clear.is_none() {
            return None;
        }
        let down = p.through.downstream()?;
        let (mut span, perms) = down.try_view()?.direct_resolve(published.down(at), len)?;
        span.generation = generation;
        span.endian = p.endian;
        Some((span, perms.intersect(clear)))
    }
}

#[cfg(test)]
mod tests;
