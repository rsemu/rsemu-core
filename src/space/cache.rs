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
//! the leaf, and makes the same final call they make
//! (`RamStore::read_value` or `write_value`, at the leaf's offset plus the
//! distance into the entry, in the leaf's byte order). Concretely an entry is
//! in the map only if it is a single leaf that is RAM or ROM, whose
//! constraints accept every width at any alignment from any master, whose
//! window does not repeat — or does, and is then in the map as one span *per
//! period*, each of which is a window that does not — and — the one condition the in-space quick path does not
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
//! # The span an access hit last
//!
//! Finding the span is a table lookup and a scan, and a master asks for the
//! same one again and again: every fetch lands in the store the last fetch
//! did, and nearly every load in the store the last load did. So the cache
//! remembers, **per kind of access** — fetch, load, store — where the last
//! one landed ([`Last`]), and an access that falls inside that span again is
//! one subtract and one compare away from its store. A memo per kind rather
//! than one because the kinds interleave: an instruction is fetched from
//! flash and then loads from RAM, and one memo for both would miss on every
//! access.
//!
//! Loads get **two**, the newer tried first. Loads interleave among
//! themselves in a way fetches and stores do not: a microcontroller's code
//! takes a literal from the pool beside it — flash — and then a variable
//! from RAM, by turns, and with one memo each of those was a full lookup
//! (`benches/space_access.rs`, `access cache: fetch+literal+load`). A hit on
//! the older one is left where it is, so two regions used by turns settle
//! with one in each and neither moves again.
//!
//! A memo is filled only by an access of its own kind that the map *served*,
//! so it never has a permission left to check, and it names a span of the map
//! this cache holds and nothing else — it is dropped with that map, on the
//! generation compare every access makes first. It can therefore be wrong
//! only as the map can, which is the next section.
//!
//! # The entry the space answered for last
//!
//! Everything the map does not hold is the space's: a device above all. The
//! cache cannot make that access — it holds no device and takes no guard —
//! but it can spare the space the search for it. A firmware polls one status
//! register in a loop, and each of those reads used to walk the cache's
//! memos, fail a lookup in the map, and then have the space find the same
//! flat entry it found the time before: on a microcontroller's map, with
//! forty register blocks crowded into a few buckets, 53 host instructions of
//! the search alone.
//!
//! So the space is asked to say where an access landed
//! (`AddressSpace::read_seating`), and the cache keeps the answer: a
//! [`Seat`], **per kind of access** as the memos are and for their reason —
//! code that is itself fetched through a device model polls a peripheral, and
//! one seat for both would be wrong every time. Loads and stores get two
//! each, for the two register blocks a loop reads by turns. The next access
//! of that kind that starts in the seat's entry is handed to the space with
//! the entry's index (`AddressSpace::read_in`), and the space, under its
//! guard as ever, makes the access there.
//!
//! A seat is consulted after the memos, so plain memory never pays for it,
//! and taken only at an address outside every span of the map, so it never
//! stands in front of memory the map serves. What it is worth is in
//! `benches/space_access.rs`, the `access cache: mmio` cases.
//!
//! Still the access the space would have made: it is the space that makes
//! it, with the attributes it was given — the permission, the region's own
//! rules, the counting hook, the device's method under the topology guard,
//! the monitor on both sides of a store. [`Seat`] says why one that has
//! outlived its topology changes none of that.
//!
//! # No `unsafe`
//!
//! Stores are reached by offset through their own bounds-checked accessors,
//! never through a host pointer (`ROADMAP.md` §11.2). A memo is an index into
//! the map's spans, bounds-checked like any other, not a reference into it.
//!
//! That index is why each cache also keeps its own handle on every store of
//! the map (`AccessCache::held`), taken once per refill. Through the shared
//! map a hit was three dependent loads from the cache to the store — the map,
//! its span list, the span — and a test that there was a map at all; through
//! the cache's own list it is one. Remembering the store *in* the memo would
//! be one fewer still, and would make every change of span a pair of locked
//! reference-count updates on a word every other master shares, which is the
//! cost this type exists to remove.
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
use super::{
    AddressSpace, FlatEntry, FlatTarget, FlatView, MemAttrs, MemResult, Perms, RamStore, RomStore,
};
use crate::core::value::{Endian, Width};

/// The memory behind one [`Span`].
#[derive(Debug, Clone)]
enum Store {
    /// Writable memory.
    Ram(Arc<RamStore>),
    /// Read-only memory. Never reached by a store: a span over ROM does not
    /// carry [`Perms::WRITE`].
    Rom(Arc<RomStore>),
}

/// One flat entry that is a plain store, as a master may keep it.
#[derive(Debug, Clone)]
pub(super) struct Span {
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

/// Where one kind of access landed last: a span of the [`QuickMap`] its
/// [`AccessCache`] holds, with what an access needs of it copied out.
///
/// Derived twice over — from a map that is itself derived — and valid for
/// exactly as long as that map is the cache's: [`AccessCache::refill`] and
/// [`AccessCache::clear`] drop every one.
#[derive(Debug, Clone, Copy)]
pub(super) struct Last {
    /// First guest address of the span.
    start: u64,
    /// At how many addresses, counted from `start`, an access of the widest
    /// width fits whole: the span's length less seven. Zero for a memo that
    /// remembers nothing, and for a span shorter than a doubleword.
    ///
    /// The length would do, and cost a subtract, a clamp and a compare per
    /// access where this costs the compare — see [`Last::holds`].
    reach: u64,
    /// How many bytes it covers: what [`AccessSpan`] bounds itself by. No
    /// access reads it.
    len: u64,
    /// The span's store offset less its guest address, so that the offset of
    /// a byte is its address plus this — in wrapping arithmetic, where it is
    /// the same sum as `offset + (addr - start)`.
    bias: u64,
    /// Which span of the map.
    index: usize,
    endian: Endian,
}

impl Last {
    /// Nothing remembered.
    const NONE: Last = Last {
        start: 0,
        reach: 0,
        len: 0,
        bias: 0,
        index: 0,
        endian: Endian::Little,
    };
}

impl Default for Last {
    fn default() -> Last {
        Last::NONE
    }
}

impl Last {
    /// Remember `span`, which is number `index` of its map.
    #[inline(always)]
    fn of(span: &Span, index: usize) -> Last {
        Last {
            start: span.start,
            reach: span.len.saturating_sub(Width::U64.bytes() - 1),
            len: span.len,
            bias: span.offset.wrapping_sub(span.start),
            index,
            endian: span.endian,
        }
    }

    /// Whether an access of **any** width at `addr` is inside the span.
    ///
    /// Deliberately not "whether *this* access is": that needs the width,
    /// and so a subtract and a clamp before the compare, on every access, to
    /// serve the last seven bytes of a region. This is one subtract and one
    /// compare — an address below `start` wraps past any reach — and what it
    /// turns away is looked up in the map as a first access would be, which
    /// is where the exact test lives ([`QuickMap::find`]).
    #[inline(always)]
    fn holds(&self, addr: u64) -> bool {
        addr.wrapping_sub(self.start) < self.reach
    }
}

/// Where the last access the map could not serve landed, when that was
/// between two of its spans: the whole stretch of addresses no span covers.
///
/// An access that starts in such a stretch is the space's whatever its kind,
/// width or permission — a device, a hole, a region with rules — so the
/// next one that starts there need not look the map up to find that out
/// again. A device's registers are read in a loop far more often than once,
/// and a machine's devices sit together between its memories: without this
/// every one of those reads paid the table lookup and the scan on its way to
/// the same answer.
///
/// Dropped with the map, like the memos it sits beside.
#[derive(Debug, Clone, Copy)]
struct Gap {
    /// First address of the stretch.
    start: u64,
    /// How many addresses. Zero for "none remembered".
    len: u64,
}

impl Gap {
    /// Nothing remembered.
    const NONE: Gap = Gap { start: 0, len: 0 };

    /// Whether `addr` is in the stretch.
    #[inline(always)]
    fn holds(&self, addr: u64) -> bool {
        addr.wrapping_sub(self.start) < self.len
    }
}

impl Default for Gap {
    fn default() -> Gap {
        Gap::NONE
    }
}

/// Where the last access of one kind that the map could not serve landed,
/// when that was in a flat entry: which entry, and what it covers.
///
/// Three numbers and nothing else. It does not hold the device — a cache
/// that did would keep every [`MemOps`](super::MemOps) it had touched alive
/// from inside a CPU, and a device that holds its CPU would be a cycle — and
/// it does not let an access skip the topology guard: the space takes the
/// guard and looks at the entry `index` names *in the flat view it is then
/// reading* (`AddressSpace::read_in`). What it saves is the search.
///
/// # Why a stale one is harmless
///
/// Dropped with the map, like the memos it sits beside, on the generation
/// compare every access makes first. And believed by the space only as far
/// as it can be checked: flat entries do not overlap, so whatever entry
/// `index` names under the guard, the access is made there only if it lies
/// inside it — and then that entry *is* the one a search would have found.
/// An index that names some other entry, or none, costs the shortcut.
#[derive(Debug, Clone, Copy)]
pub(super) struct Seat {
    /// First guest address of the entry.
    start: u64,
    /// How many addresses it covers. Zero for "none remembered".
    len: u64,
    /// Which entry of the flat view.
    pub(super) index: usize,
}

impl Seat {
    /// Nothing remembered.
    pub(super) const NONE: Seat = Seat {
        start: 0,
        len: 0,
        index: 0,
    };

    /// Entry number `index` of a flat view.
    #[inline(always)]
    pub(super) fn of(entry: &FlatEntry, index: usize) -> Seat {
        Seat {
            start: entry.start(),
            len: entry.len(),
            index,
        }
    }

    /// Whether an access that starts at `addr` starts in the entry. One that
    /// runs off its end is the space's to split, and the space does.
    #[inline(always)]
    fn holds(&self, addr: u64) -> bool {
        addr.wrapping_sub(self.start) < self.len
    }

    /// The part of the seat inside `gap`, which holds the address the seat
    /// was taken at.
    ///
    /// An entry and the map's spans do not overlap — except where the entry
    /// is a passage (`passage::Passage`) and the map holds the memory behind
    /// it. A seat on such an entry must not stand in front of that memory, so
    /// it is cut down to the stretch no span covers. Where the entry is not a
    /// passage the cut takes nothing away: the gap is at least the entry.
    #[inline]
    fn within(self, gap: Gap) -> Seat {
        if gap.len == 0 {
            return self;
        }
        let end = |start: u64, len: u64| u128::from(start) + u128::from(len);
        let lo = self.start.max(gap.start);
        let hi = end(self.start, self.len).min(end(gap.start, gap.len));
        if u128::from(lo) >= hi {
            return Seat::NONE;
        }
        Seat {
            start: lo,
            // At most the seat's own length, so it fits.
            len: (hi - u128::from(lo)) as u64,
            index: self.index,
        }
    }

    /// Make `seat` the newer of `seats`, keeping the one it displaces unless
    /// that is the same entry.
    #[inline(always)]
    fn keep(seats: &mut [Seat; 2], seat: Seat) {
        if seat.start != seats[0].start {
            seats[1] = seats[0];
        }
        seats[0] = seat;
    }
}

impl Default for Seat {
    fn default() -> Seat {
        Seat::NONE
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
    /// The most periods of one repeating window that are kept, as a span
    /// each. A 128 KiB ROM answering through four megabytes is thirty-two; a
    /// window that repeats more often than this is small memory seen many
    /// times, and stays the space's.
    const REPEATS: u64 = 64;

    /// The plain stores of `flat`.
    ///
    /// A window that **repeats** — a ROM smaller than the select that decodes
    /// it, main memory with address lines left undecoded — is kept as one
    /// span per period. Inside a period it is a plain store at a fixed
    /// offset like any other; the one access it is not, the one that runs
    /// across a wrap, lies in no single span and so goes to the space, which
    /// is where a straddle goes anyway.
    pub(super) fn build(flat: &FlatView) -> QuickMap {
        let mut spans: Vec<Span> = Vec::new();
        for e in flat.entries() {
            let Some(leaf) = e.leaf() else { continue };
            if leaf.is_rebasable() {
                continue;
            }
            let store = || match leaf.target() {
                FlatTarget::Ram(s) => Some(Store::Ram(Arc::clone(s))),
                FlatTarget::Rom { store, .. } => Some(Store::Rom(Arc::clone(store))),
                FlatTarget::Io(..) => None,
            };
            let endian = leaf.constraints().endian;
            let Some(period) = leaf.period() else {
                let perms = leaf.quick();
                if perms.is_none() {
                    continue;
                }
                let Some(store) = store() else { continue };
                spans.push(Span {
                    start: e.start(),
                    len: e.len(),
                    offset: leaf.offset(),
                    perms,
                    endian,
                    store,
                });
                continue;
            };
            // What `quick` would have been but for the period, with the one
            // thing the entry takes away from it: a write that belongs to
            // another chip.
            let mut perms = leaf.plain_perms();
            if e.write_to().is_some() {
                perms = perms.without(Perms::WRITE);
            }
            if perms.is_none() || e.len().div_ceil(period) > Self::REPEATS {
                continue;
            }
            let mut rel = 0u64;
            while rel < e.len() {
                let offset = leaf.offset_of(rel);
                // To the wrap, or to the end of the window.
                let len = (period - offset).min(e.len() - rel);
                let Some(store) = store() else { break };
                spans.push(Span {
                    start: e.start() + rel,
                    len,
                    offset,
                    perms,
                    endian,
                    store,
                });
                rel += len;
            }
        }
        let buckets = Buckets::build(&spans);
        QuickMap { spans, buckets }
    }

    /// The span holding all `width` bytes at `addr`, if it answers an access
    /// that needs `need` — as a memo, for the accesses that follow this one.
    /// `None` for anything the space has to decide.
    ///
    /// [`FlatEntry::quick_load`](super::FlatEntry) and `quick_store`, from the
    /// map: the same three tests — one plain store, the whole access inside
    /// it, the permission granted — on the same numbers, since a span *is*
    /// its entry's `start`, `len`, `quick` permissions and fixed offset.
    #[inline(always)]
    pub(super) fn find(&self, addr: u64, width: Width, need: Perms) -> Option<Last> {
        let index = self.buckets.find(&self.spans, addr)?;
        let span = self.spans.get(index)?;
        let rel = addr.wrapping_sub(span.start);
        if span.len.saturating_sub(rel) < width.bytes() || !span.perms.contains(need) {
            return None;
        }
        Some(Last::of(span, index))
    }

    /// A copy of this map's spans, for a space that adds its passages'
    /// to them ([`passage::passing_map`](super::passage::passing_map)).
    pub(super) fn clone_spans(&self) -> Passing {
        Passing {
            spans: self.spans.clone(),
        }
    }

    /// Call `f` with each span's part inside `[lo, hi)`: its first address,
    /// its length, and the span.
    pub(super) fn each_within(&self, lo: u64, hi: u64, mut f: impl FnMut(u64, u64, &Span)) {
        let first = self
            .spans
            .partition_point(|s| s.start.saturating_add(s.len) <= lo);
        for s in self.spans.get(first..).unwrap_or(&[]) {
            if s.start >= hi {
                break;
            }
            let a = s.start.max(lo);
            let b = s.start.saturating_add(s.len).min(hi);
            if a < b {
                f(a, b - a, s);
            }
        }
    }

    /// The stretch of addresses around `addr` that no span covers, or
    /// [`Gap::NONE`] if a span does cover it — in which case whatever turned
    /// the access away was about that access (its width, its permission) and
    /// says nothing about the next.
    ///
    /// Out of line and unhurried: a binary search, made when an access goes
    /// to the space from an address the last such access did not share a
    /// stretch with.
    #[inline(never)]
    fn gap_at(&self, addr: u64) -> Gap {
        let next = self.spans.partition_point(|s| s.start <= addr);
        let start = match next.checked_sub(1).and_then(|i| self.spans.get(i)) {
            Some(prev) if addr.wrapping_sub(prev.start) < prev.len => return Gap::NONE,
            // A span that reaches the top of the address space has nothing
            // above it, so `addr` was inside it and this is not reached; the
            // check is for the arithmetic, not the case.
            Some(prev) => match prev.start.checked_add(prev.len) {
                Some(end) => end,
                None => return Gap::NONE,
            },
            None => 0,
        };
        // Up to the next span, or to the top: `0 - start` is the count of
        // addresses from `start` through `u64::MAX`, and is zero — nothing
        // remembered — only for a map with no spans at all.
        let end = self.spans.get(next).map_or(0, |s| s.start);
        Gap {
            start,
            len: end.wrapping_sub(start),
        }
    }
}

/// A [`QuickMap`] being extended with spans seen through passages.
#[derive(Debug)]
pub(super) struct Passing {
    spans: Vec<Span>,
}

impl Passing {
    /// Add the `len` bytes of `span` from `from`, an address in the space
    /// `span` belongs to, as this space's `at`: answering on `perms` as
    /// well as on the span's own, in `endian`.
    pub(super) fn push_through(
        &mut self,
        span: &Span,
        from: u64,
        at: u64,
        len: u64,
        perms: Perms,
        endian: Endian,
    ) {
        let perms = perms.intersect(span.perms);
        if perms.is_none() || len == 0 {
            return;
        }
        self.spans.push(Span {
            start: at,
            len,
            offset: span.offset.wrapping_add(from.wrapping_sub(span.start)),
            perms,
            endian,
            store: span.store.clone(),
        });
    }

    /// The map: sorted, as a [`QuickMap`]'s spans are.
    pub(super) fn finish(mut self) -> QuickMap {
        self.spans.sort_by_key(|s| s.start);
        let buckets = Buckets::build(&self.spans);
        QuickMap {
            spans: self.spans,
            buckets,
        }
    }
}

/// A run of plain memory as an [`AccessCache`] found it: the bytes from one
/// address to the end of the region holding it, for a holder that is about
/// to read several values there and would rather not look the address up for
/// each — both halfwords of an instruction, a variable-length instruction a
/// byte at a time, a descriptor and its neighbour.
///
/// [`AccessCache::span_at`] hands one out; it starts **at the address
/// asked for**, so `read_value(0, ..)` is the value at that address.
///
/// # What a read through it is
///
/// The read [`AddressSpace::read`](super::AddressSpace::read) would make of
/// the same bytes with attributes whose
/// [`read_perm`](super::MemAttrs::read_perm) is the permission the span was
/// taken for — the same value, in the region's byte order — or `None`, which
/// is "ask the space" and never an error: for a value that does not lie
/// wholly inside the span, the holder makes the ordinary read, and that is
/// what decides whether the bytes past the end are a device, a hole or the
/// next region.
///
/// # How long it is good for
///
/// It borrows the cache, so it cannot be kept across another access through
/// it, and it is not meant to be kept at all: it answers from the topology
/// the cache saw when [`span_at`](AccessCache::span_at) was called, which is
/// where every read through it is linearised (see the module documentation,
/// "What current means"). Take one, read from it, drop it, inside one guest
/// instruction.
///
/// Read-only, for the reason [`DirectSpan`](super::DirectSpan) is: a store
/// owes the dirty bitmap and the exclusive monitor, and
/// [`AccessCache::write`] is where those are paid.
#[derive(Debug, Clone, Copy)]
pub struct AccessSpan<'a> {
    store: &'a Store,
    /// Offset in the store of the span's first byte.
    offset: u64,
    /// How many bytes the span covers.
    len: u64,
    endian: Endian,
}

impl AccessSpan<'_> {
    /// How many bytes the span covers: from the address it was taken at to
    /// the end of the region. At least one.
    #[inline]
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the span covers nothing. Never true of one
    /// [`AccessCache::span_at`] returned.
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
    #[inline(always)]
    #[must_use]
    pub fn read_u8(&self, at: u64) -> Option<u8> {
        self.read_value(at, Width::U8).map(|v| v as u8)
    }

    /// The `width`-byte value `at` bytes into the span, in the region's byte
    /// order, or `None` if it does not lie wholly inside the span.
    ///
    /// `inline(always)` for [`AccessCache::read`]'s reason: this is that
    /// function's last step, for a holder that has taken the first ones once.
    #[inline(always)]
    #[must_use]
    pub fn read_value(&self, at: u64, width: Width) -> Option<u64> {
        if self.len.saturating_sub(at) < width.bytes() {
            return None;
        }
        // No wrap: `at < len`, and `offset + len` is the store offset of the
        // region's end.
        let off = self.offset.wrapping_add(at);
        match self.store {
            Store::Ram(s) => s.read_value(off, width, self.endian).ok(),
            Store::Rom(s) => s.read_value(off, width, self.endian).ok(),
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
/// What an access to anything else costs is the generation compare and the
/// memos that do not match; after the first of its kind to a given device,
/// the space is then told which entry to make it in rather than left to find
/// it. [`load`](AccessCache::load), [`fetch`](AccessCache::fetch),
/// [`fetch_span`](AccessCache::fetch_span) and
/// [`load_span`](AccessCache::load_span) are the same accesses for a caller
/// that knows the kind when it is compiled.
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
    /// The store behind each span of `map`, in the map's order: what a memo's
    /// index is an index into. Empty exactly when `map` is `None`.
    held: Vec<Store>,
    /// Where the last two loads `map` served from different spans landed,
    /// the more recently found first.
    loads: [Last; 2],
    /// The same for the last fetch: a span that grants [`Perms::EXEC`].
    fetches: Last,
    /// The same for the last store: a span of RAM that grants
    /// [`Perms::WRITE`].
    stores: Last,
    /// Where the last access `map` could not serve landed, if that was
    /// outside every span.
    gap: Gap,
    /// The flat entry the last fetch the space had to make landed in.
    fetch_seat: Seat,
    /// The same for the last two loads that landed in different entries,
    /// the more recently found first.
    load_seats: [Seat; 2],
    /// The same for the last two stores.
    store_seats: [Seat; 2],
    /// The span [`span_at`](AccessCache::span_at) last found for a
    /// permission that is neither exactly a load's nor exactly a fetch's.
    /// Never consulted as a memo: it is somewhere for that answer to live
    /// while the caller reads through it.
    other: Last,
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
            held: Vec::new(),
            loads: [Last::NONE; 2],
            fetches: Last::NONE,
            stores: Last::NONE,
            gap: Gap::NONE,
            fetch_seat: Seat::NONE,
            load_seats: [Seat::NONE; 2],
            store_seats: [Seat::NONE; 2],
            other: Last::NONE,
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
        // The kind is decided once, here, and each arm is then the read of
        // a kind known when it was compiled. Handed down as a value it was
        // tested again at every memo and every seat, and kept in a register
        // across all of them to be tested.
        if attrs.read_perm().contains(Perms::EXEC) {
            self.read_as(space, addr, width, attrs, Perms::EXEC)
        } else {
            self.read_as(space, addr, width, attrs, Perms::READ)
        }
    }

    /// [`read`](AccessCache::read) for a caller that knows the access is a
    /// **data load**: one whose attributes ask for [`Perms::READ`], which is
    /// every read not marked as a fetch and every debug read.
    ///
    /// `read` works the kind out from the attributes on every access — a
    /// compare of the purpose, a test of the debug flag and a select, and
    /// then a branch on the answer at each memo. A core knows which of its
    /// reads are loads when it is compiled; said here, all of that folds
    /// away and the load memos are tried with nothing in front of them.
    ///
    /// `attrs` must agree: [`MemAttrs::read_perm`] of it has to be
    /// [`Perms::READ`], which a debug build asserts. Attributes that say
    /// otherwise get a read checked as a load where the address is plain
    /// memory and as `attrs` describes it everywhere else.
    ///
    /// # Errors
    ///
    /// Exactly those of the read it replaces.
    #[inline(always)]
    pub fn load(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        debug_assert!(
            attrs.read_perm().0 == Perms::READ.0,
            "`load` handed the attributes of a fetch"
        );
        self.read_as(space, addr, width, attrs, Perms::READ)
    }

    /// [`read`](AccessCache::read) for a caller that knows the access is an
    /// **instruction fetch**: one whose attributes ask for [`Perms::EXEC`]
    /// — marked [`AccessPurpose::FETCH`](super::AccessPurpose::FETCH) and
    /// not a debug access. The counterpart of [`load`](AccessCache::load),
    /// under the same rule: `attrs` must agree, and a debug build asserts
    /// it.
    ///
    /// # Errors
    ///
    /// Exactly those of the read it replaces.
    #[inline(always)]
    pub fn fetch(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        debug_assert!(
            attrs.read_perm().0 == Perms::EXEC.0,
            "`fetch` handed attributes that are not a fetch's"
        );
        self.read_as(space, addr, width, attrs, Perms::EXEC)
    }

    /// [`read`](AccessCache::read), [`load`](AccessCache::load) and
    /// [`fetch`](AccessCache::fetch): a read whose attributes ask for
    /// `need`, which is exactly [`Perms::READ`] or exactly [`Perms::EXEC`].
    /// A constant from the typed entry points, so that every test of it
    /// below is decided where they are compiled.
    #[inline(always)]
    fn read_as(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
        need: Perms,
    ) -> MemResult<u64> {
        self.validate(space);
        // A memo of this access's kind, or the map — and then nothing moves
        // unless the map served it. Written out rather than shared with
        // `span_as`, because a memo handed back by value was four or five
        // instructions on every load and fetch.
        let fetch = need.contains(Perms::EXEC);
        let last = if fetch && self.fetches.holds(addr) {
            &self.fetches
        } else if !fetch && self.loads[0].holds(addr) {
            &self.loads[0]
        } else if !fetch && self.loads[1].holds(addr) {
            &self.loads[1]
        } else {
            // Not where plain memory was last found. Where the space last
            // answered an access of this kind, then: one compare, and the
            // space is handed the entry instead of being asked to find it.
            //
            // The newer seat of the kind and then, for a load, the older: two
            // calls in the text so that the first is one compare away. One
            // call fed by a choice of seat was eight instructions more on
            // every access to a device.
            let seat = if fetch {
                &self.fetch_seat
            } else {
                &self.load_seats[0]
            };
            if seat.holds(addr) {
                return space.read_in(seat, addr, width, attrs);
            }
            if !fetch && self.load_seats[1].holds(addr) {
                return space.read_in(&self.load_seats[1], addr, width, attrs);
            }
            let Some(found) = self.find(addr, width, need) else {
                return self.read_missed(space, addr, width, attrs, fetch);
            };
            Self::remember(&mut self.fetches, &mut self.loads, found, need)
        };
        let off = addr.wrapping_add(last.bias);
        match self.held.get(last.index) {
            Some(Store::Ram(s)) => s.read_value(off, width, last.endian),
            Some(Store::Rom(s)) => s.read_value(off, width, last.endian),
            // Unreachable — a memo names a span of this map — and answered
            // rather than asserted: the space is always right.
            None => space.read(addr, width, attrs),
        }
    }

    /// Whether a seat for reads of this kind holds `addr` — which says the
    /// address is in an entry the map does not have.
    #[inline(always)]
    fn seated(&self, addr: u64, fetch: bool) -> bool {
        if fetch {
            self.fetch_seat.holds(addr)
        } else {
            self.load_seats[0].holds(addr) || self.load_seats[1].holds(addr)
        }
    }

    /// A read the map did not serve and no seat held: make it through the
    /// space, and remember the entry it lands in.
    ///
    /// Only for an address **outside every span of the map**, which is what
    /// [`find`](AccessCache::find) has just left in `gap`. One the map
    /// covers was turned away for something about that access — its width
    /// at the end of a region, a permission — and a seat on that entry
    /// would send the accesses the map *does* serve there round by the
    /// space.
    ///
    /// Out of line: the first access to a device, not the ones after it.
    #[inline(never)]
    fn read_missed(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
        fetch: bool,
    ) -> MemResult<u64> {
        if !self.gap.holds(addr) {
            return space.read(addr, width, attrs);
        }
        let mut seat = Seat::NONE;
        let res = space.read_seating(&mut seat, addr, width, attrs);
        let seat = seat.within(self.gap);
        // Nothing landed on: a hole, or a space in the middle of a
        // retopology.
        if seat.len != 0 {
            if fetch {
                self.fetch_seat = seat;
            } else {
                Seat::keep(&mut self.load_seats, seat);
            }
        }
        res
    }

    /// The plain memory at `addr`, for reads checked against `need`, from
    /// `addr` to the end of its region — or `None` if `addr` is not plain
    /// memory that grants `need`, in which case the holder reads through
    /// [`read`](AccessCache::read) or the space as it would have.
    ///
    /// `need` is [`MemAttrs::read_perm`](super::MemAttrs::read_perm) of the
    /// attributes the reads would have carried: [`Perms::EXEC`] for a
    /// master that marks its fetches, [`Perms::READ`] otherwise. One that
    /// includes [`Perms::WRITE`], or asks for nothing, is refused — the span
    /// cannot write, and a span checked against no permission would be a
    /// read of a mapping that grants none.
    ///
    /// The lookup is the one [`read`](AccessCache::read) makes — the same
    /// memos, moved the same way — so alternating between the two costs
    /// nothing. See [`AccessSpan`] for what a read through the result is and
    /// how long it may be held.
    ///
    /// A caller that knows `need` when it is compiled should say so, with
    /// [`fetch_span`](AccessCache::fetch_span) or
    /// [`load_span`](AccessCache::load_span): here it is a value, and the
    /// two refusals above and the choice of memo are worked out per call.
    #[inline(always)]
    pub fn span_at(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        need: Perms,
    ) -> Option<AccessSpan<'_>> {
        if need.contains(Perms::WRITE) || need.is_none() {
            return None;
        }
        self.span_as(space, addr, need)
    }

    /// [`span_at`](AccessCache::span_at) for instruction fetches — reads
    /// that ask for [`Perms::EXEC`] — with the permission a constant: both
    /// halfwords of an instruction, or a variable-length one a byte at a
    /// time, out of one lookup.
    #[inline(always)]
    pub fn fetch_span(&mut self, space: &AddressSpace, addr: u64) -> Option<AccessSpan<'_>> {
        self.span_as(space, addr, Perms::EXEC)
    }

    /// [`span_at`](AccessCache::span_at) for data loads — reads that ask
    /// for [`Perms::READ`] — with the permission a constant.
    #[inline(always)]
    pub fn load_span(&mut self, space: &AddressSpace, addr: u64) -> Option<AccessSpan<'_>> {
        self.span_as(space, addr, Perms::READ)
    }

    /// [`span_at`](AccessCache::span_at) once `need` is known to be a
    /// read's.
    ///
    /// The memo is used where it lies, by reference, as
    /// [`read_as`](AccessCache::read_as) uses it: copied out — six words —
    /// it was what made both halfwords of an instruction through this span
    /// dearer than through a page cache's.
    #[inline(always)]
    fn span_as(&mut self, space: &AddressSpace, addr: u64, need: Perms) -> Option<AccessSpan<'_>> {
        self.validate(space);
        // Exactly `EXEC` and exactly `READ` are what `MemAttrs::read_perm`
        // answers, and what a memo was filled under; any other request is
        // not one a memo vouches for, and moves none.
        let fetch = need.0 == Perms::EXEC.0;
        let load = need.0 == Perms::READ.0;
        let last = if fetch && self.fetches.holds(addr) {
            &self.fetches
        } else if load && self.loads[0].holds(addr) {
            &self.loads[0]
        } else if load && self.loads[1].holds(addr) {
            &self.loads[1]
        } else {
            // An entry the space has had to answer for is not in the map,
            // whatever is asked of it.
            if self.seated(addr, fetch) {
                return None;
            }
            let found = self.find(addr, Width::U8, need)?;
            if fetch || load {
                Self::remember(&mut self.fetches, &mut self.loads, found, need)
            } else {
                self.other = found;
                &self.other
            }
        };
        Some(AccessSpan {
            store: self.held.get(last.index)?,
            offset: addr.wrapping_add(last.bias),
            // The memo holds `addr`, or the map has just found `addr`
            // inside the span, so this is at least one.
            len: last.len.wrapping_sub(addr.wrapping_sub(last.start)),
            endian: last.endian,
        })
    }

    /// Make `found`, which the map has just served a read needing `need`
    /// from, the memo for reads of that kind, and hand back the memo.
    ///
    /// On the memos rather than on the cache, so that the caller still has
    /// the rest of the cache to reach the store with.
    #[inline(always)]
    fn remember<'a>(
        fetches: &'a mut Last,
        loads: &'a mut [Last; 2],
        found: Last,
        need: Perms,
    ) -> &'a Last {
        if need.contains(Perms::EXEC) {
            *fetches = found;
            fetches
        } else {
            // The end of the span the newer memo is already on — its last
            // seven bytes, which no memo admits — must not push the older
            // one out for a second copy of the same span.
            if found.start != loads[0].start {
                loads[1] = loads[0];
            }
            loads[0] = found;
            &loads[0]
        }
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
        self.validate(space);
        let total = width.bytes();
        if !self.stores.holds(addr) {
            if self.store_seats[0].holds(addr) {
                return space.write_in(&self.store_seats[0], addr, width, value, attrs);
            }
            if self.store_seats[1].holds(addr) {
                return space.write_in(&self.store_seats[1], addr, width, value, attrs);
            }
            let Some(found) = self.find(addr, width, Perms::WRITE) else {
                return self.write_missed(space, addr, width, value, attrs);
            };
            self.stores = found;
        }
        let last = &self.stores;
        // A span that grants `WRITE` is RAM: `FlatLeaf::quick_perms` takes
        // the permission away from a ROM.
        let Some(Store::Ram(store)) = self.held.get(last.index) else {
            return space.write(addr, width, value, attrs);
        };
        let off = addr.wrapping_add(last.bias);
        if attrs.debug {
            return store.write_value(off, width, value, last.endian);
        }
        space.monitor().note_store(addr, total);
        let res = store.write_value(off, width, value, last.endian);
        space.monitor().note_store(addr, total);
        res
    }

    /// A store the map did not serve and no seat held, as
    /// [`read_missed`](AccessCache::read_missed) is a read: through the
    /// space, remembering the entry if the address is outside the map.
    #[inline(never)]
    fn write_missed(
        &mut self,
        space: &AddressSpace,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        if !self.gap.holds(addr) {
            return space.write(addr, width, value, attrs);
        }
        let mut seat = Seat::NONE;
        let res = space.write_seating(&mut seat, addr, width, value, attrs);
        let seat = seat.within(self.gap);
        if seat.len != 0 {
            Seat::keep(&mut self.store_seats, seat);
        }
        res
    }

    /// [`QuickMap::find`] in the map this cache holds: what a memo that does
    /// not match falls back on.
    ///
    /// Inlined, though it is the miss. Out of line it was tried, on the
    /// argument that the table lookup and scan are most of the code of an
    /// access and none of its traffic: a hit was one to three instructions
    /// shorter for a load and **six longer for a store**, and an access to a
    /// device — every one of which comes through here first — went from 377
    /// host instructions to 401, the price of handing a five-word memo back
    /// through memory. A firmware's idle loop is a poll of a status register.
    ///
    /// An address in the stretch the last such miss fell in is answered
    /// without the lookup ([`Gap`]), and a miss outside every span remembers
    /// its stretch.
    #[inline(always)]
    fn find(&mut self, addr: u64, width: Width, need: Perms) -> Option<Last> {
        if self.gap.holds(addr) {
            return None;
        }
        let map = self.map.as_deref()?;
        let found = map.find(addr, width, need);
        if found.is_none() {
            self.gap = map.gap_at(addr);
        }
        found
    }

    /// Make the map — and so every memo — the current one of `space`: a
    /// refill if the space has been retopologised, or is not the one this
    /// cache last saw. The check every access is linearised at.
    #[inline(always)]
    fn validate(&mut self, space: &AddressSpace) {
        if self.generation != space.generation() || self.space != core::ptr::from_ref(space).addr()
        {
            self.refill(space);
        }
    }

    /// Out of line on purpose: this is the miss, taken once per retopology.
    #[inline(never)]
    fn refill(&mut self, space: &AddressSpace) {
        match space.quick_map() {
            Some((map, generation)) => {
                // Every memo names a span of the map being replaced.
                self.clear();
                self.held = map.spans.iter().map(|s| s.store.clone()).collect();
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

#[cfg(test)]
mod tests {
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
        reads: core::sync::atomic::AtomicU32,
        writes: core::sync::atomic::AtomicU32,
        last: core::sync::atomic::AtomicU64,
    }

    impl Counted {
        fn reads(&self) -> u32 {
            self.reads.load(core::sync::atomic::Ordering::Relaxed)
        }

        fn writes(&self) -> u32 {
            self.writes.load(core::sync::atomic::Ordering::Relaxed)
        }

        fn last(&self) -> u64 {
            self.last.load(core::sync::atomic::Ordering::Relaxed)
        }
    }

    impl MemOps for Counted {
        fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
            use core::sync::atomic::Ordering::Relaxed;
            if !attrs.debug {
                self.reads.fetch_add(1, Relaxed);
            }
            for (i, b) in dst.iter_mut().enumerate() {
                *b = (offset as u8).wrapping_add(i as u8);
            }
            Ok(())
        }

        fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
            use core::sync::atomic::Ordering::Relaxed;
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
            .flat_map(|bank| core::iter::repeat_n(bank, 0x100))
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
}
