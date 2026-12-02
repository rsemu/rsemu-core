//! Flattening: turning the region tree into a sorted, non-overlapping view.
//!
//! The tree is what the machine file describes; the flat view is a derived
//! cache, rebuilt on retopology and never on rebase (`ROADMAP.md` §4.1, and
//! §15 invariant 3 — it must be reconstructible from architectural state
//! alone, and it is: [`FlatView::build`] is a pure function of the region
//! tree).
//!
//! # Where a rebase lands
//!
//! Each flat leaf keeps its offset into the backing store in an
//! [`AtomicU64`], computed as a fixed part plus the current value of every
//! alias cell the flattening walked through. Sliding an alias therefore costs
//! *one atomic store per affected flat entry* and touches nothing else: not
//! the entry list, not its ordering, not the dispatch table, not the
//! generation counter.
//!
//! # Two winners, and why there is no third
//!
//! `resolve_overlaps` scans the active candidates twice: once for
//! [`Perms::READ`] and once for [`Perms::WRITE`]. It does **not** scan for
//! [`Perms::EXEC`], so an execute-only mapping stacked under a higher-priority
//! readable one loses the fetch to the readable one and the fetch is then
//! refused. That is deliberate, it was re-opened and measured, and this is the
//! record — because "we did not get to it" and "we decided against it" are
//! different sentences and only one of them should survive.
//!
//! **There is no `/FETCH` pin.** The read/write split exists because `/RD` and
//! `/WR` are separate signals and real chipsets route them to different
//! targets: Intel's PAM registers map a shadow window *write-only* over the
//! ROM so that a POST can copy a ROM into the DRAM behind it
//! (`dev::pc::pmc`, `dev::q35::mch`), and a Master System's slot 2 reads a
//! ROM bank while writing the cartridge RAM. No bus this crate models
//! qualifies a *decode* by fetch-versus-data. [`Perms::EXEC`] is a property of
//! a **translation** — a page table, an MPU region, `mprotect(PROT_EXEC)` —
//! and a translation resolves to exactly one entry; it never stacks by
//! priority. A third winner scan would be inventing a decode rule that no
//! hardware implements.
//!
//! **Nothing produces the shape.** No shipped machine file overlaps two
//! mappings with complementary permissions (`spi-flash` and `stm32f407` are
//! the only two that mention `perms` at all, both `r-x`, neither overlapping);
//! the PAM windows and the PCI BAR windows are each a single mapping whose
//! permissions change; and `usermode` unmaps a range before it maps over it,
//! so two VMAs never overlap and a `PROT_EXEC` range is one leaf.
//!
//! **Where the shape does occur by accident, falling through would be wrong.**
//! A PCI memory BAR decodes with [`Perms::RW`] at priority 2. A guest that
//! programs one over RAM gets [`BusError::Protected`] on a fetch today, which on
//! `arm64-virt` is the right answer — that window is Device memory and XN by
//! architecture. A fetch that fell through to the next mapping down would
//! silently execute the RAM *underneath* the BAR instead, turning a
//! diagnosable refusal into the wrong instruction stream.
//!
//! **And it is not free.** Measured on this tree, not inherited. The cheapest
//! shape that works is an `exec_to: Option<Box<FlatLeaf>>` beside
//! [`FlatEntry::write_to`], restricted to a single leaf with no repeat period
//! so that [`FlatEntry::read_run_len`] need not consult it, selected in
//! [`FlatEntry::read`] before the call so the tail call survives:
//!
//! | | baseline | with a fetch winner |
//! | --- | --- | --- |
//! | `AddressSpace::read`, four bytes from a `Region::ram`, host instructions under callgrind | 312 | 319 (**+2.2%**) |
//! | the same, wall clock, interleaved and pinned, best of 21 | 13.785 ns | 13.972 ns (**+1.4%**) |
//! | `nes-ntsc`, 60 frames, total host instructions under callgrind | 14,224,685,694 | 14,312,414,939 (**+0.62%**) |
//! | `riscv-virt`, 30 frames, the same | 9,699,559,667 | 9,859,873,440 (**+1.65%**) |
//! | `size_of::<FlatEntry>()` | 120 B | 128 B |
//!
//! The obvious cheaper-looking shape is worse: resolving the fetch winner
//! *lazily*, only when the read winner has already refused, costs **+18**
//! instructions per read rather than +7 (312 → 330, **+5.8%**), because
//! matching on the result of `FlatLeaf::read` to retry it is what stops that
//! call being a tail call. The read path pays either way, for a shape it never
//! has.
//!
//! Even then it would not be complete. [`FlatEntry::endian`],
//! [`FlatEntry::drives_data_bus`] and [`FlatEntry::read_run_len`] all answer
//! from the read winner, so a fetch routed to a third side would take its byte
//! order and its bus-drive answer from a different chip — the exact asymmetry
//! [`FlatEntry::write_endian`] exists to keep off the write side. Making those
//! three answer per direction is a third arm on each, which is where the +4%
//! in [`FlatEntry::write_to`]'s note came from.
//!
//! A board that genuinely wants split instruction and data decodes should say
//! so the way the hardware does: **two address spaces**, which is what a
//! Harvard machine is.

use super::attrs::{AccessConstraints, Masters, MemAttrs, MemOps, MemResult, Perms};
use super::region::{AliasId, CombinePolicy, Mapping, RegionKind, RegionRef, RomWrite};
use super::store::{RamStore, RomStore};
use crate::core::error::{BusError, Error};
use crate::core::value::{Endian, Width};
use alloc::collections::BTreeMap;
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

/// How deep the region tree may nest before flattening gives up.
///
/// Cycles are impossible by construction, so this only bounds absurd
/// descriptions — and bounds the recursion, which matters on a small wasm
/// stack.
pub(super) const MAX_DEPTH: u32 = 64;

/// Which MMIO aperture a flat leaf dispatches to, as a dense index into the
/// per-region counters of [`crate::core::trace`].
///
/// The identity the dispatch site never had. [`MemOps`] is a trait object and
/// the human-readable name lives on a [`Region`](super::Region) one layer up,
/// so an MMIO access could be counted per *machine* and never per device; a
/// dense index assigned once, when the view is flattened, is what makes that a
/// counter-array subscript rather than a map lookup on a guest access.
///
/// It is a number and not a name deliberately, and it costs nothing: it rides
/// in padding [`FlatTarget`] already had, so `size_of::<FlatTarget>()`,
/// `FlatLeaf` and `FlatEntry` are all exactly the size they were —
/// `docs/testing/tracing.md` has the measurement, including the callgrind
/// numbers showing the RAM read and store paths unmoved to the instruction.
///
/// Ids are handed out by [`crate::core::trace::mmio_intern`] in the order a
/// flatten meets apertures, which is mapping order in the description, so two
/// flattenings of one tree agree and a trace of a deterministic run is
/// reproducible. Two mappings of the same [`MemOps`] — a mirror, an aperture
/// windowed twice, the same device in a second address space — share an id,
/// because they are one device answering.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionId(pub u16);

impl RegionId {
    /// The id an MMIO leaf gets when the process has interned more apertures
    /// than [`crate::core::trace::MMIO_REGIONS`] — and the id every leaf has in
    /// a build without the `trace` feature, which interns nothing.
    ///
    /// It is out of range of the counter array by construction, so a hook on
    /// it counts nothing rather than adding to some other region's total —
    /// which is the failure a dense index has to get right.
    pub const NONE: RegionId = RegionId(u16::MAX);
}

/// Where a flat entry ultimately sends an access.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum FlatTarget {
    /// Writable memory. This is the fast path.
    Ram(Arc<RamStore>),
    /// Read-only memory.
    Rom {
        /// The contents.
        store: Arc<RomStore>,
        /// What a write does.
        on_write: RomWrite,
    },
    /// MMIO: a call, every time — and the aperture that answers it.
    Io(Arc<dyn MemOps>, RegionId),
}

/// One resolved leaf: a backing store plus the offset the entry starts at.
#[derive(Debug)]
pub struct FlatLeaf {
    target: FlatTarget,
    /// Cached `fixed + sum(terms)`. Updated in place by a rebase.
    offset: AtomicU64,
    fixed: u64,
    terms: Vec<(AliasId, Arc<AtomicU64>)>,
    /// For a repeating window, the number of bytes the offset wraps at; 0 for
    /// a window that does not repeat.
    ///
    /// A sentinel rather than an `Option<u64>`, which costs eight bytes of
    /// padding here — enough, with `perms` beside it, to make a `FlatLeaf`
    /// wider than it was and the whole flat view a cache line worse. A period
    /// of zero is not a thing that exists: [`Region::mirror`] refuses to
    /// repeat an empty region, which is what would produce one.
    ///
    /// [`Region::mirror`]: super::Region::mirror
    period: u64,
    constraints: AccessConstraints,
    /// The terms the mapping path imposed: every [`Mapping::perms`] the
    /// flattening passed through, intersected.
    perms: Perms,
    /// The subset of `perms` under which a width-typed access to this leaf has
    /// **nothing left to decide**: it is a store, and every check between the
    /// entry and that store is known at flatten time to pass. See
    /// [`FlatEntry::quick_load`].
    ///
    /// One byte, in padding `perms` left, so a leaf and an entry are exactly
    /// the size they were.
    quick: Perms,
}

impl FlatLeaf {
    /// What [`FlatLeaf::quick`] should be for this leaf standing alone as its
    /// entry's read *and* write side.
    ///
    /// A leaf is quick when [`read_value`](FlatLeaf::read_value) and
    /// [`write_value`](FlatLeaf::write_value) reduce to their last line:
    ///
    /// * its window does not repeat, so `offset_of` is a plain add;
    /// * its constraints accept every width at any alignment from any master,
    ///   so [`AccessConstraints::check`] cannot fail;
    /// * it is RAM — or ROM, for a read: a write to ROM is a policy, not a
    ///   store.
    ///
    /// A *rebasable* leaf qualifies. That is the difference from
    /// [`SpaceView::direct_span`](super::SpaceView::direct_span), which hands
    /// out an offset to keep: here the offset is read at the access, under the
    /// view, exactly where the general path reads it.
    fn quick_perms(&self) -> Perms {
        if self.period != 0 {
            return Perms::NONE;
        }
        self.plain_perms()
    }

    /// [`quick_perms`](FlatLeaf::quick_perms) less its first condition: the
    /// permissions under which an access is one plain store *provided it
    /// stays inside one period* of a window that repeats. For a window that
    /// does not, this is `quick_perms`.
    ///
    /// For the per-master caches, which keep a repeating window as one span
    /// per period and so have that proviso by construction. The path under
    /// the view does not use it: there the offset is a modulus per access,
    /// and `quick` stays empty.
    pub(super) fn plain_perms(&self) -> Perms {
        let c = &self.constraints;
        let permissive =
            c.min == Width::U8 && c.max == Width::U64 && !c.natural_alignment && c.any_master();
        if !permissive {
            return Perms::NONE;
        }
        match &self.target {
            FlatTarget::Ram(_) => self.perms,
            FlatTarget::Rom { .. } => self.perms.without(Perms::WRITE),
            FlatTarget::Io(..) => Perms::NONE,
        }
    }

    /// The backing store this leaf resolves to.
    #[must_use]
    pub fn target(&self) -> &FlatTarget {
        &self.target
    }

    /// What the mapping path permits here.
    #[inline]
    #[must_use]
    pub fn perms(&self) -> Perms {
        self.perms
    }

    /// The offset into the backing store corresponding to the entry's start
    /// address.
    #[inline]
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.offset.load(Ordering::Relaxed)
    }

    /// What this leaf accepts.
    #[inline]
    #[must_use]
    pub fn constraints(&self) -> AccessConstraints {
        self.constraints
    }

    /// Whether any alias offset feeds into this leaf's offset.
    #[must_use]
    pub fn is_rebasable(&self) -> bool {
        !self.terms.is_empty()
    }

    /// The permissions under which an access to this leaf is one plain store
    /// with nothing left to check — the set [`FlatEntry::quick_load`] and
    /// [`FlatEntry::quick_store`] test, as its entry left it.
    #[inline]
    pub(super) fn quick(&self) -> Perms {
        self.quick
    }

    /// The repeat period, if this leaf is reached through a repeating window.
    #[inline]
    #[must_use]
    pub fn period(&self) -> Option<u64> {
        (self.period != 0).then_some(self.period)
    }

    /// The offset in the backing store for a byte `rel` past the entry start.
    #[inline]
    #[must_use]
    pub fn offset_of(&self, rel: u64) -> u64 {
        let raw = self.offset().wrapping_add(rel);
        if self.period == 0 {
            raw
        } else {
            raw % self.period
        }
    }

    /// How many bytes may be transferred from `rel` in one call before the
    /// window wraps.
    #[inline]
    #[must_use]
    pub fn run_len(&self, rel: u64) -> u64 {
        if self.period == 0 {
            u64::MAX
        } else {
            self.period - self.offset_of(rel) % self.period
        }
    }

    /// Recompute the cached offset from the alias cells. One relaxed store.
    ///
    /// Relaxed is deliberate. Making a rebase visible to another CPU thread at
    /// a defined point is the safe-point protocol's job (`ROADMAP.md` §4.7);
    /// paying for an acquire on every guest load to half-solve it here would
    /// buy nothing.
    #[inline]
    pub(super) fn recompute(&self) {
        let mut v = self.fixed;
        for (_, cell) in &self.terms {
            v = v.wrapping_add(cell.load(Ordering::Relaxed));
        }
        self.offset.store(v, Ordering::Relaxed);
    }

    #[inline]
    fn check(&self, off: u64, len: u64, width: Option<Width>, attrs: MemAttrs) -> MemResult {
        match width {
            Some(w) => self.constraints.check(off, w, attrs),
            None => self.constraints.check_bulk(off, len, attrs),
        }
    }

    /// Read from this leaf, `rel` bytes past the entry's start.
    #[inline]
    pub fn read(
        &self,
        rel: u64,
        dst: &mut [u8],
        attrs: MemAttrs,
        width: Option<Width>,
    ) -> MemResult {
        // One `and`-and-compare against a byte already in the leaf's own cache
        // line, on a value that is `RWX` for every mapping that never mentioned
        // permission. A branch, not an indirection — which is the budget
        // `ROADMAP.md` §4.1's dispatch section allows.
        //
        // `read_perm` picks `EXEC` over `READ` for a read the master marked as
        // an instruction fetch, and never for a debug access. Both inputs are
        // bytes of an `attrs` already in registers, so what this adds to the
        // load path is a compare and a conditional move, not a second lookup.
        if !self.perms.contains(attrs.read_perm()) {
            return Err(BusError::Protected);
        }
        let off = self.offset_of(rel);
        self.check(off, dst.len() as u64, width, attrs)?;
        match &self.target {
            FlatTarget::Ram(s) => s.read_at(off, dst),
            FlatTarget::Rom { store, .. } => store.read_at(off, dst),
            FlatTarget::Io(ops, id) => {
                // The one counting hook on a per-access path (`core::trace`).
                // It is inside this arm rather than around the whole `match`
                // because that is what keeps it off the RAM and ROM arms,
                // which is the entire cost argument: a store into guest memory
                // does not execute a single instruction of it. Without the
                // `trace` feature the call has an empty body and vanishes.
                //
                // **A debug access is counted like any other**, which is a
                // measured decision rather than an oversight. Skipping one
                // wants `attrs.debug` here, and asking for it costs this arm
                // nine host instructions per access however it is spelled —
                // a test at the call site, a parameter to the hook, and a
                // branchless `RegionId::NONE` all measured the same 16 against
                // 7, tripling what a `trace` build pays when it is not even
                // tracing. `docs/testing/tracing.md` records the numbers and
                // what it means for a row: a monitor that polls a device
                // aperture is in the count with the guest.
                crate::core::trace::mmio(id.0, false);
                ops.read(off, dst, attrs)
            }
        }
    }

    /// [`read`](FlatLeaf::read) for a width-typed access, producing the value
    /// rather than filling a byte slice.
    ///
    /// The read side of [`write_value`](FlatLeaf::write_value), and identical
    /// to [`read`](FlatLeaf::read) in every check it makes — the same
    /// [`MemAttrs::read_perm`], which asks for [`Perms::EXEC`] on a fetch, and
    /// the same [`AccessConstraints::check`]. Only the transfer differs: the
    /// byte order is this leaf's own and is applied *at* the store, from the
    /// constraints this call reads anyway, so the value never passes through a
    /// stack buffer. See [`FlatEntry::read_value`] for the shape that keeps
    /// the byte path and why.
    #[inline]
    pub fn read_value(&self, rel: u64, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        if !self.perms.contains(attrs.read_perm()) {
            return Err(BusError::Protected);
        }
        let off = self.offset_of(rel);
        self.constraints.check(off, width, attrs)?;
        match &self.target {
            FlatTarget::Ram(s) => s.read_value(off, width, self.constraints.endian),
            FlatTarget::Rom { store, .. } => store.read_value(off, width, self.constraints.endian),
            // A device answers in bytes, as `write_value` explains: `MemOps` is
            // a slice interface because a device access is not width-bounded.
            // The buffer is materialised here, where the call that fills it
            // dwarfs it.
            FlatTarget::Io(ops, id) => {
                crate::core::trace::mmio(id.0, false);
                let n = width.bytes() as usize;
                let mut buf = [0u8; 8];
                ops.read(off, &mut buf[..n], attrs)?;
                Ok(value_of(&buf, width, self.constraints.endian))
            }
        }
    }

    /// Write to this leaf, `rel` bytes past the entry's start.
    #[inline]
    pub fn write(&self, rel: u64, src: &[u8], attrs: MemAttrs, width: Option<Width>) -> MemResult {
        // Enforced for a debug access too. A refused write changes nothing at
        // all, which is exactly what `MemAttrs::debug` asks for: a monitor must
        // not be the thing that breaks a copy-on-write share or moves a
        // mapping. A consumer that legitimately must write anyway reaches its
        // own store, as `usermode`'s loader path does.
        if !self.perms.contains(Perms::WRITE) {
            return Err(BusError::Protected);
        }
        let off = self.offset_of(rel);
        self.check(off, src.len() as u64, width, attrs)?;
        match &self.target {
            FlatTarget::Ram(s) => s.write_at(off, src),
            FlatTarget::Rom { on_write, .. } => match on_write {
                RomWrite::Ignore => Ok(()),
                RomWrite::Fault => Err(BusError::BadAccess),
            },
            FlatTarget::Io(ops, id) => {
                crate::core::trace::mmio(id.0, true);
                ops.write(off, src, attrs)
            }
        }
    }

    /// [`write`](FlatLeaf::write) for a width-typed access, carrying the value
    /// rather than bytes.
    ///
    /// The byte order is this leaf's own, taken from the [`AccessConstraints`]
    /// this call reads anyway — so the conversion happens *after* the leaf is
    /// resolved rather than before it, which is the whole point. See
    /// [`FlatEntry::write_value`] for what that saves and where it does not
    /// apply.
    #[inline]
    pub fn write_value(&self, rel: u64, width: Width, value: u64, attrs: MemAttrs) -> MemResult {
        // Identical to `write` up to the transfer, including enforcing the
        // permission for a debug access.
        if !self.perms.contains(Perms::WRITE) {
            return Err(BusError::Protected);
        }
        let off = self.offset_of(rel);
        self.constraints.check(off, width, attrs)?;
        match &self.target {
            FlatTarget::Ram(s) => s.write_value(off, width, value, self.constraints.endian),
            FlatTarget::Rom { on_write, .. } => match on_write {
                RomWrite::Ignore => Ok(()),
                RomWrite::Fault => Err(BusError::BadAccess),
            },
            // A device takes bytes: `MemOps` is a slice interface because a
            // device access is not width-bounded. Materialise them here, where
            // the call that follows dwarfs the buffer.
            FlatTarget::Io(ops, id) => {
                crate::core::trace::mmio(id.0, true);
                let buf = Bytes::of(value, self.constraints.endian);
                ops.write(off, buf.of_width(width), attrs)
            }
        }
    }

    /// [`read_value`](FlatLeaf::read_value) for a leaf already known to be
    /// the device `ops`, at the store offset `off` already worked out: every
    /// check that function makes, in its order, and its device arm.
    #[inline(always)]
    fn device_read(
        &self,
        ops: &Arc<dyn MemOps>,
        id: RegionId,
        off: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        if !self.perms.contains(attrs.read_perm()) {
            return Err(BusError::Protected);
        }
        self.constraints.check_here(off, width, attrs)?;
        crate::core::trace::mmio(id.0, false);
        let n = width.bytes() as usize;
        let mut buf = [0u8; 8];
        ops.read(off, &mut buf[..n], attrs)?;
        Ok(value_of(&buf, width, self.constraints.endian))
    }

    /// [`write_value`](FlatLeaf::write_value) for a leaf already known to be
    /// the device `ops`, at the store offset `off` already worked out — what
    /// [`FlatEntry::device_store`] resolved.
    #[inline(always)]
    pub(super) fn device_write(
        &self,
        ops: &Arc<dyn MemOps>,
        id: RegionId,
        off: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        if !self.perms.contains(Perms::WRITE) {
            return Err(BusError::Protected);
        }
        self.constraints.check_here(off, width, attrs)?;
        crate::core::trace::mmio(id.0, true);
        let buf = Bytes::of(value, self.constraints.endian);
        ops.write(off, buf.of_width(width), attrs)
    }
}

/// The value of the first `width` bytes of `buf` in `endian` order — what
/// [`Endian::load`] makes of `&buf[..width.bytes()]`.
///
/// `Endian::load` is given a length it cannot see through, and builds the
/// value a byte and a variable shift at a time: 46 host instructions for
/// four bytes, of a device read that is 260 before the device runs. Here the
/// width picks one load of exactly that many bytes and a byte swap or none.
///
/// # One load of the width, not one of the whole buffer
///
/// The buffer is eight zero bytes with the access at the front, so read
/// whole as a doubleword it *is* the value, and that is a shorter function
/// still. It is also slower than the loop it replaced. The device has just
/// stored `width` bytes into the front of that buffer — one four-byte store,
/// from nearly every register block in the tree — and a load of eight bytes
/// that needs four of them from that store and four from the zeroing before
/// it cannot be forwarded from either: the processor waits for both to
/// reach the cache. Under callgrind the whole-buffer read was 52
/// instructions cheaper than the loop; on the clock a device read through
/// `AddressSpace::read` went from 18.6 ns to 19.8 with it. A load of the
/// width the device stored is forwarded like any other.
#[inline(always)]
pub(super) fn value_of(buf: &[u8; 8], width: Width, endian: Endian) -> u64 {
    match (width, endian) {
        (Width::U8, _) => u64::from(buf[0]),
        (Width::U16, Endian::Little) => u64::from(u16::from_le_bytes([buf[0], buf[1]])),
        (Width::U16, Endian::Big) => u64::from(u16::from_be_bytes([buf[0], buf[1]])),
        (Width::U32, Endian::Little) => {
            u64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
        }
        (Width::U32, Endian::Big) => {
            u64::from(u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]))
        }
        (Width::U64, Endian::Little) => u64::from_le_bytes(*buf),
        (Width::U64, Endian::Big) => u64::from_be_bytes(*buf),
    }
}

/// A value laid out for a device: its eight bytes in one byte order, of which
/// a `width`-byte access hands over the `width` that carry its low bytes —
/// what [`Endian::store`] writes into a `width`-byte slice.
///
/// Little-endian those are the first `width.bytes()`, and big-endian the
/// last: the low bytes of a big-endian doubleword are at its end, already in
/// order. So the conversion is one byte swap or none, whatever the width, and
/// the width only chooses where the slice starts.
#[derive(Debug, Clone, Copy)]
pub(super) struct Bytes {
    bytes: [u8; 8],
    endian: Endian,
}

impl Bytes {
    /// `value` in `endian` order.
    #[inline(always)]
    pub(super) fn of(value: u64, endian: Endian) -> Bytes {
        Bytes {
            bytes: match endian {
                Endian::Little => value.to_le_bytes(),
                Endian::Big => value.to_be_bytes(),
            },
            endian,
        }
    }

    /// The bytes of a `width`-byte access, in ascending address order.
    #[inline(always)]
    pub(super) fn of_width(&self, width: Width) -> &[u8] {
        let n = width.bytes() as usize;
        match self.endian {
            Endian::Little => &self.bytes[..n],
            Endian::Big => &self.bytes[8 - n..],
        }
    }
}

/// What a flat entry dispatches to: one leaf, or several that combine.
#[derive(Debug)]
#[non_exhaustive]
pub enum EntryKind {
    /// Exactly one region covers this range — the [`CombinePolicy::Priority`]
    /// outcome, and the only shape a machine that is not an open-bus system
    /// ever produces.
    Single(FlatLeaf),
    /// Several regions cover this range and the container asked for them to be
    /// combined rather than ranked.
    Combine {
        /// How to combine them.
        policy: CombinePolicy,
        /// Members, highest priority first.
        members: Vec<FlatLeaf>,
    },
}

/// One range of the flat view: contiguous, non-overlapping, sorted by
/// `start`.
#[derive(Debug)]
pub struct FlatEntry {
    start: u64,
    len: u64,
    /// What answers here — and, unless `write_to` says otherwise, in both
    /// directions.
    kind: EntryKind,
    /// Where a *write* goes, when that is not `kind`.
    ///
    /// Set when the highest-priority mapping covering this range that permits
    /// reads is not the one that permits writes — an incompletely decoded
    /// board with two chips on one aperture, one on `/RD` and one on `/WR`. A
    /// Master System's slot 2 reads a ROM bank and writes the on-cartridge RAM
    /// that `$FFFC` bit 3 switched in; the NES's `$4017` is the same shape one
    /// layer down. It is not a region kind and not a second
    /// [`Region::split`](super::Region::split): it falls out of per-mapping
    /// permissions, because "reads go there, writes go here" is two
    /// overlapping mappings, one without [`Perms::WRITE`] and one without
    /// [`Perms::READ`].
    ///
    /// A field beside `kind` rather than a third [`EntryKind`] variant, and
    /// that is a measurement rather than a preference. Every read consults
    /// `kind` four times — the target, the run length, the byte order, whether
    /// the data bus was driven — and a third **variant**, putting an arm on
    /// each of those four matches, cost 4% of a whole emulated frame, on every
    /// machine, for a shape almost none of them contains. Here the read path is
    /// exactly what it was and only the write path tests an `Option`.
    ///
    /// The 4% prices *that* shape and nothing else, which is worth saying
    /// because it has been quoted since as the price of "a third leaf per
    /// entry" — a different design, priced separately in this module's header
    /// under *Two winners, and why there is no third*, and much cheaper.
    ///
    /// Boxed for the same reason: `EntryKind` is stored inline in every entry,
    /// and a second leaf's worth of padding in each would make the flat view a
    /// cache line worse for nothing.
    write_to: Option<alloc::boxed::Box<FlatLeaf>>,
    conflicts: AtomicU64,
}

impl FlatEntry {
    /// First address covered.
    #[inline]
    #[must_use]
    pub fn start(&self) -> u64 {
        self.start
    }

    /// Length in bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the entry is zero-sized. It never is; the accessor exists
    /// because `len` without `is_empty` is a lint.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// One past the last address covered.
    #[inline]
    #[must_use]
    pub fn end(&self) -> u64 {
        self.start.wrapping_add(self.len)
    }

    /// What this entry dispatches to.
    #[must_use]
    pub fn kind(&self) -> &EntryKind {
        &self.kind
    }

    /// The single leaf, when there is one.
    #[inline]
    #[must_use]
    pub fn leaf(&self) -> Option<&FlatLeaf> {
        match &self.kind {
            EntryKind::Single(l) => Some(l),
            EntryKind::Combine { .. } => None,
        }
    }

    /// Byte order for a width-typed access here.
    ///
    /// A combined entry answers with its highest-priority member: mixing byte
    /// orders inside one wired-or range is not a configuration the core tries
    /// to make sense of.
    #[inline]
    #[must_use]
    pub fn endian(&self) -> Endian {
        match &self.kind {
            EntryKind::Single(l) => l.constraints.endian,
            EntryKind::Combine { members, .. } => members
                .first()
                .map_or(Endian::Little, |m| m.constraints.endian),
        }
    }

    /// Byte order for a width-typed *write* here.
    ///
    /// [`FlatEntry::endian`] answers for the read side, and for every entry but
    /// one that is the same answer. An entry with a distinct
    /// [`write_to`](FlatEntry::write_to) side is two decodes onto two chips,
    /// and nothing makes them agree about byte order: a big-endian aperture
    /// that reads a ROM bank and a little-endian one that writes the cartridge
    /// RAM behind it is the same board that motivated the split in the first
    /// place, one attribute further on. So the write side answers for itself.
    ///
    /// A combined entry still answers with its highest-priority member, and
    /// deliberately: a write to a wired-or broadcasts *identical bytes* to
    /// members that may disagree, so there is one order and it has to be
    /// picked. That is a property of the wire, not an oversight.
    #[inline]
    #[must_use]
    pub fn write_endian(&self) -> Endian {
        match &self.write_to {
            Some(l) => l.constraints.endian,
            None => self.endian(),
        }
    }

    /// Whether a read of this entry drives the master's external data bus.
    ///
    /// A combined entry answers with its highest-priority member, the same way
    /// [`FlatEntry::endian`] does: a wired-or of an on-die register and an external
    /// one is not a board the core tries to make sense of.
    #[inline]
    #[must_use]
    pub fn drives_data_bus(&self) -> bool {
        match &self.kind {
            EntryKind::Single(l) => l.constraints.drives_data_bus,
            EntryKind::Combine { members, .. } => members
                .first()
                .is_none_or(|m| m.constraints.drives_data_bus),
        }
    }

    /// Whether this entry is plain RAM, with no combining — the case the
    /// dispatch table flags as its fast path.
    #[inline]
    #[must_use]
    pub fn is_direct_ram(&self) -> bool {
        self.write_to.is_none()
            && matches!(&self.kind, EntryKind::Single(l) if matches!(l.target, FlatTarget::Ram(_)))
    }

    /// How many bytes may be transferred in one call starting `rel` bytes
    /// into this entry.
    ///
    /// The entry's remaining length, unless a repeating window wraps sooner: a
    /// transfer that crossed the wrap would have to be split, and splitting it
    /// silently inside a device call is not something the device could see.
    #[inline]
    #[must_use]
    pub fn run_len(&self, rel: u64) -> u64 {
        self.read_run_len(rel).min(self.write_run_len(rel))
    }

    /// [`run_len`](FlatEntry::run_len) for a read, which never consults the
    /// write side. The read path's own bound, and kept separate from the
    /// write's so that the common direction tests one thing.
    #[inline]
    #[must_use]
    pub fn read_run_len(&self, rel: u64) -> u64 {
        let avail = self.len.saturating_sub(rel);
        let bound = match &self.kind {
            EntryKind::Single(l) => l.run_len(rel),
            EntryKind::Combine { members, .. } => members
                .iter()
                .map(|m| m.run_len(rel))
                .min()
                .unwrap_or(u64::MAX),
        };
        avail.min(bound)
    }

    /// [`run_len`](FlatEntry::run_len) for a write, which follows
    /// [`FlatEntry::write_to`] when there is one.
    #[inline]
    #[must_use]
    pub fn write_run_len(&self, rel: u64) -> u64 {
        match &self.write_to {
            Some(l) => self.len.saturating_sub(rel).min(l.run_len(rel)),
            None => self.read_run_len(rel),
        }
    }

    /// Where a write to this entry goes, when that is not where a read goes.
    #[inline]
    #[must_use]
    pub fn write_to(&self) -> Option<&FlatLeaf> {
        self.write_to.as_deref()
    }

    /// [`read_value`](FlatEntry::read_value) for the access that has nothing
    /// to decide: `width` bytes, `rel` bytes into an entry that is one plain
    /// store. `None` for everything else, which then takes
    /// [`read_value`](FlatEntry::read_value) or the span loop exactly as
    /// before — including an access the mapping does not permit, so that the
    /// refusal is still raised in one place.
    ///
    /// # Why it exists
    ///
    /// A load from RAM went `SpaceView::read` → `FlatEntry::read_value` →
    /// `FlatLeaf::read_value` → the store, and compiled as written: two real
    /// calls, the attributes passed by reference and re-read from memory for
    /// each of five checks, the result returned through a pointer, and the
    /// width — a constant at every fetch — dispatched through a jump table
    /// because by then it was a variable. Every one of those checks is a
    /// property of the *leaf*, fixed when the view is flattened;
    /// [`FlatLeaf::quick`] is their conjunction, computed once. What is left
    /// per access is one test of that byte, the run length, and the store's
    /// own read, small enough to inline into the caller with the width still a
    /// constant.
    ///
    /// # Why it is the same read
    ///
    /// For a leaf whose `quick` contains the permission asked for,
    /// [`FlatLeaf::read_value`] is: the permission test (passes — `quick` is a
    /// subset of `perms`), `offset_of` (a plain add — the window does not
    /// repeat), [`AccessConstraints::check`] (cannot fail — see
    /// `FlatLeaf::quick_perms`), and the store's `read_value` at that offset
    /// in the leaf's byte order. This makes that last call with the same three
    /// arguments, so the value and every error the store can raise are
    /// identical. A device is never quick, so no side effect is skipped and
    /// [`MemAttrs::debug`] has nothing to change here.
    #[inline(always)]
    pub(super) fn quick_load(
        &self,
        rel: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> Option<MemResult<u64>> {
        let EntryKind::Single(l) = &self.kind else {
            return None;
        };
        if !l.quick.contains(attrs.read_perm()) || self.len.saturating_sub(rel) < width.bytes() {
            return None;
        }
        let off = l.offset().wrapping_add(rel);
        match &l.target {
            FlatTarget::Ram(s) => Some(s.read_value(off, width, l.constraints.endian)),
            FlatTarget::Rom { store, .. } => {
                Some(store.read_value(off, width, l.constraints.endian))
            }
            FlatTarget::Io(..) => None,
        }
    }

    /// The store a `width`-byte write `rel` bytes into this entry lands in,
    /// with the offset and byte order to hand it — when the entry is plain
    /// RAM with no separate write side and nothing to check. The write
    /// counterpart of [`quick_load`](FlatEntry::quick_load), and `None` under
    /// the same rule: everything else takes
    /// [`write_value`](FlatEntry::write_value) as before.
    ///
    /// It resolves the target instead of performing the store because the
    /// caller has to bracket the store with the exclusive monitor, and must
    /// know there is a store to bracket before it does.
    #[inline(always)]
    pub(super) fn quick_store(&self, rel: u64, width: Width) -> Option<(&RamStore, u64, Endian)> {
        let EntryKind::Single(l) = &self.kind else {
            return None;
        };
        if !l.quick.contains(Perms::WRITE) || self.len.saturating_sub(rel) < width.bytes() {
            return None;
        }
        let FlatTarget::Ram(s) = &l.target else {
            return None;
        };
        Some((s, l.offset().wrapping_add(rel), l.constraints.endian))
    }

    /// [`read_value`](FlatEntry::read_value) for the access that is one call
    /// into one device: `width` bytes, `rel` bytes into an entry that is a
    /// single device leaf whose window does not repeat, and all of them
    /// inside it. `None` for everything else — a combined entry, a store
    /// with rules, a repeating window, an access that runs off the end —
    /// which is then made as it always was.
    ///
    /// # Why it is the same read
    ///
    /// The general path asks [`read_run_len`](FlatEntry::read_run_len)
    /// whether the access fits and then calls
    /// [`FlatLeaf::read_value`]. For this shape the run length is the
    /// entry's remaining length (no period to wrap at), which is the test
    /// made here, and `FlatLeaf::read_value` is `device_read` at
    /// `offset_of(rel)`, which without a period is the plain sum handed over
    /// here: the permission, the constraints, the counting hook and the call,
    /// in that order, so a refusal is the same refusal. A device is never
    /// [quick](FlatEntry::quick_load), so asking this first skips nothing
    /// that would have answered.
    ///
    /// For an access that arrives already knowing its entry
    /// (`AddressSpace::read_in`). The path that has to find the entry does
    /// not use it: there it was measured, and came to two host instructions
    /// more for a device and three more for RAM.
    #[inline(always)]
    pub(super) fn device_load(
        &self,
        rel: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> Option<MemResult<u64>> {
        let EntryKind::Single(l) = &self.kind else {
            return None;
        };
        let FlatTarget::Io(ops, id) = &l.target else {
            return None;
        };
        if l.period != 0 || self.len.saturating_sub(rel) < width.bytes() {
            return None;
        }
        Some(l.device_read(ops, *id, l.offset().wrapping_add(rel), width, attrs))
    }

    /// The device a `width`-byte write `rel` bytes into this entry lands in
    /// whole, as the leaf that carries its rules, its handler, its trace id
    /// and the offset to hand it — the write counterpart of
    /// [`device_load`](FlatEntry::device_load), and `None` under the same
    /// rule. An entry with a separate write side answers with that side, as
    /// [`write_value`](FlatEntry::write_value) does.
    ///
    /// It resolves the target instead of performing the write for
    /// [`quick_store`](FlatEntry::quick_store)'s reason: the caller brackets
    /// the write with the exclusive monitor, and then makes it with
    /// [`FlatLeaf::device_write`].
    #[inline(always)]
    pub(super) fn device_store(
        &self,
        rel: u64,
        width: Width,
    ) -> Option<(&FlatLeaf, &Arc<dyn MemOps>, RegionId, u64)> {
        let l = match &self.write_to {
            Some(l) => &**l,
            None => match &self.kind {
                EntryKind::Single(l) => l,
                EntryKind::Combine { .. } => return None,
            },
        };
        let FlatTarget::Io(ops, id) = &l.target else {
            return None;
        };
        if l.period != 0 || self.len.saturating_sub(rel) < width.bytes() {
            return None;
        }
        Some((l, ops, *id, l.offset().wrapping_add(rel)))
    }

    /// How many times a [`CombinePolicy::Conflict`] range saw more than one
    /// responder.
    #[must_use]
    pub fn conflicts(&self) -> u64 {
        self.conflicts.load(Ordering::Relaxed)
    }

    /// Read `dst.len()` bytes starting `rel` bytes into this entry.
    pub fn read(
        &self,
        rel: u64,
        dst: &mut [u8],
        attrs: MemAttrs,
        width: Option<Width>,
    ) -> MemResult {
        match &self.kind {
            EntryKind::Single(l) => l.read(rel, dst, attrs, width),
            EntryKind::Combine { policy, members } => {
                let fill = if matches!(policy, CombinePolicy::WiredAnd) {
                    0xffu8
                } else {
                    0x00
                };
                dst.fill(fill);
                let mut scratch = alloc::vec![0u8; dst.len()];
                let mut responders = 0u32;
                let mut first_err = None;
                for m in members {
                    match m.read(rel, &mut scratch, attrs, width) {
                        Ok(()) => {
                            responders += 1;
                            for (d, s) in dst.iter_mut().zip(scratch.iter()) {
                                *d = match policy {
                                    CombinePolicy::WiredAnd => *d & *s,
                                    _ => *d | *s,
                                };
                            }
                        }
                        // A retry once another member has already been read is
                        // a retry after a side effect, and is rejected.
                        Err(BusError::Retry) if responders > 0 => {
                            return Err(BusError::BadAccess);
                        }
                        Err(e) => first_err = first_err.or(Some(e)),
                    }
                }
                if responders == 0 {
                    return Err(first_err.unwrap_or(BusError::Unassigned));
                }
                if responders > 1 && matches!(policy, CombinePolicy::Conflict) {
                    self.conflicts.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            }
        }
    }

    /// Read `width` bytes starting `rel` bytes into this entry, in the
    /// entry's byte order.
    ///
    /// [`FlatEntry::read`] with the value carried out instead of a byte slice
    /// filled in, and the exact counterpart of
    /// [`write_value`](FlatEntry::write_value): the byte order comes from the
    /// leaf that answers rather than from a second lookup ahead of it.
    ///
    /// The read side never consults [`write_to`](FlatEntry::write_to) — a
    /// directed entry's write leaf answers `/WR` and nothing else — so unlike
    /// the write there is only one shape to resolve, and only one that keeps
    /// the byte path: a **combined** entry, which wired-ors several members
    /// into one set of wires and therefore has one byte order for all of them.
    /// [`FlatEntry::endian`] answers for the highest-priority member and the
    /// combination has to happen in bytes before it is applied.
    pub fn read_value(&self, rel: u64, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        if let EntryKind::Single(l) = &self.kind {
            return l.read_value(rel, width, attrs);
        }
        let n = width.bytes() as usize;
        let mut buf = [0u8; 8];
        self.read(rel, &mut buf[..n], attrs, Some(width))?;
        Ok(value_of(&buf, width, self.endian()))
    }

    /// Write `src` starting `rel` bytes into this entry.
    ///
    /// A combined entry broadcasts: every member sees the write, and the
    /// first error is reported once they all have. That is what a wired bus
    /// does, and stopping halfway would leave the members disagreeing.
    pub fn write(&self, rel: u64, src: &[u8], attrs: MemAttrs, width: Option<Width>) -> MemResult {
        if let Some(l) = &self.write_to {
            return l.write(rel, src, attrs, width);
        }
        match &self.kind {
            EntryKind::Single(l) => l.write(rel, src, attrs, width),
            EntryKind::Combine { members, .. } => {
                let mut accepted = 0u32;
                let mut first_err = None;
                for m in members {
                    match m.write(rel, src, attrs, width) {
                        Ok(()) => accepted += 1,
                        Err(BusError::Retry) if accepted > 0 => return Err(BusError::BadAccess),
                        Err(e) => first_err = first_err.or(Some(e)),
                    }
                }
                if accepted == 0 {
                    return Err(first_err.unwrap_or(BusError::Unassigned));
                }
                Ok(())
            }
        }
    }

    /// Write the low `width` bytes of `value` starting `rel` bytes into this
    /// entry, in the entry's byte order.
    ///
    /// [`FlatEntry::write`] with the value carried instead of a byte slice, so
    /// that the caller does not have to know the byte order before it knows
    /// the target. On the fast path — one leaf, no separate write side, which
    /// is every ordinary store — that removes a lookup and a stack round trip
    /// from between the two: `SpaceView::write` used to load
    /// [`endian`](FlatEntry::endian) out of the entry, materialise four bytes
    /// into a buffer, and hand the buffer back to this entry to walk again.
    ///
    /// One shape keeps the byte path, and it is the only one that should: a
    /// **combined entry** broadcasts the *same bytes* to every member, and
    /// members may disagree about byte order. [`FlatEntry::endian`] answers for
    /// the highest-priority one and that is what the write must use, so the
    /// conversion has to happen here rather than per leaf. That is a property
    /// of a wired bus — one set of wires, one order — not an approximation.
    ///
    /// An entry with a distinct [`write_to`](FlatEntry::write_to) side used to
    /// keep it too, and took its byte order from [`FlatEntry::endian`] — the
    /// *read* side. That was a defect, not a wire: the two sides are two
    /// decodes onto two chips and every other property of the write already
    /// came from the write leaf. It now goes straight to that leaf, which
    /// converts from its own [`AccessConstraints`], and
    /// [`FlatEntry::write_endian`] is what a caller that has to know the order
    /// before it has the bytes should ask.
    #[inline]
    pub fn write_value(&self, rel: u64, width: Width, value: u64, attrs: MemAttrs) -> MemResult {
        // Both single-destination shapes take the value straight to the leaf,
        // and the leaf converts from the constraints it reads anyway.
        //
        // Resolved to one leaf and then called **once**. Two `return`s — one
        // per shape — reads better and costs five host instructions per store,
        // because the second call site stops `FlatLeaf::write_value` being
        // inlined into either: 231.9 to 236.9 million for a million four-byte
        // stores under callgrind, on a path last round took from 25.4 to
        // 21.0 ns. In this shape it is 231.9 million, which is what it was
        // before the write side answered for its own byte order.
        let single = match &self.write_to {
            Some(l) => Some(&**l),
            None => match &self.kind {
                EntryKind::Single(l) => Some(l),
                EntryKind::Combine { .. } => None,
            },
        };
        if let Some(l) = single {
            return l.write_value(rel, width, value, attrs);
        }
        let buf = Bytes::of(value, self.endian());
        self.write(rel, buf.of_width(width), attrs, Some(width))
    }

    fn for_each_leaf(&self, mut f: impl FnMut(usize, &FlatLeaf)) {
        match &self.kind {
            EntryKind::Single(l) => f(0, l),
            EntryKind::Combine { members, .. } => {
                for (i, m) in members.iter().enumerate() {
                    f(i, m);
                }
            }
        }
        if let Some(l) = &self.write_to {
            f(WRITE_SIDE, l);
        }
    }

    fn leaf_at(&self, index: usize) -> Option<&FlatLeaf> {
        if index == WRITE_SIDE {
            return self.write_to.as_deref();
        }
        match &self.kind {
            EntryKind::Single(l) if index == 0 => Some(l),
            EntryKind::Single(_) => None,
            EntryKind::Combine { members, .. } => members.get(index),
        }
    }
}

/// The member index [`FlatEntry::write_to`] is filed under in the rebase
/// index. Not a member of `kind`, so it needs an index no member can have.
const WRITE_SIDE: usize = u32::MAX as usize;

impl FlatEntry {
    /// Turn a resolved piece into the entry the dispatcher uses.
    fn from_piece(p: Piece, ids: &IoIds) -> FlatEntry {
        let mut leaves = p.leaves.into_iter();
        let (kind, write_to) = match (p.directed, leaves.len()) {
            (true, 2) => {
                let mut read = leaves.next().expect("len 2").into_leaf(ids);
                let write = leaves.next().expect("len 2").into_leaf(ids);
                // The quick path looks at `kind` and nowhere else, so the read
                // side of a directed entry must not offer to take a write that
                // belongs to the other chip.
                read.quick = read.quick.without(Perms::WRITE);
                (EntryKind::Single(read), Some(alloc::boxed::Box::new(write)))
            }
            (_, 1) => (
                EntryKind::Single(leaves.next().expect("len 1").into_leaf(ids)),
                None,
            ),
            _ => (
                EntryKind::Combine {
                    policy: p.combine,
                    members: leaves.map(|leaf| leaf.into_leaf(ids)).collect(),
                },
                None,
            ),
        };
        FlatEntry {
            start: p.start,
            len: p.len,
            kind,
            write_to,
            conflicts: AtomicU64::new(0),
        }
    }
}

/// Which flat leaves an alias's offset feeds into.
///
/// A `BTreeMap` rather than a hash map because iteration order of anything
/// that can affect guest-visible state has to be deterministic (`CLAUDE.md`).
pub(super) type RebaseIndex = BTreeMap<AliasId, Vec<(u32, u32)>>;

/// The flattened, sorted, non-overlapping view of an address space.
#[derive(Debug, Default)]
pub struct FlatView {
    entries: Vec<FlatEntry>,
    /// Where [`find`](FlatView::find) starts looking. Derived from `entries`
    /// and rebuilt with them.
    buckets: Buckets,
}

/// A coarse index over the entry list: the address range cut into equal
/// power-of-two **buckets**, each remembering which run of entries can cover
/// an address inside it.
///
/// [`FlatView::find`] used to be a binary search over the whole list — six
/// dependent probes for an STM32's fifty-odd entries, each landing on a
/// different pair of cache lines because a [`FlatEntry`] is 120 bytes and the
/// search reads eight of them. That was 5.4 ns of a 14 ns fetch, on every
/// access of every machine without a dense [`Dispatch`](super::Dispatch) table,
/// which is every machine in `machines/`.
///
/// A bucket is one load, and what it yields for the entries a guest actually
/// lives in — a flash array, a RAM — is a run of **one**: a region much larger
/// than a bucket is alone in every bucket it spans. Only where many small
/// apertures share a bucket (a peripheral bus) is there still a search, over
/// that run alone.
///
/// The table is small on purpose — sixty-four eight-byte slots per entry,
/// between [`Buckets::MIN`] and [`Buckets::MAX`] of them, so 2 KiB to 32 KiB a
/// space and not the sixteen megabytes [`DispatchPolicy::Dense`] budgets — and
/// it is not a page table: it never says what an address *is*, only where to
/// look, so it has no sub-page case and no alignment requirement.
///
/// Sixty-four per entry rather than sixteen is measured. An arm64 `virt` map
/// has its UART and thirty-two virtio transports within 32 MiB of each other;
/// at sixteen they shared one bucket and an MMIO load there was 1.6 ns
/// *slower* than the plain search (18.96 to 20.54 ns), at sixty-four it is
/// level and the store is 2.9 ns faster.
///
/// [`DispatchPolicy::Dense`]: super::DispatchPolicy::Dense
///
/// Generic over what it indexes — anything sorted, non-overlapping and able
/// to say where it starts and how long it is ([`Spanned`]) — because the
/// per-master [`AccessCache`](super::AccessCache) keeps a second, smaller
/// list of the same shape and should not have a second copy of the search.
#[derive(Debug, Default)]
pub(super) struct Buckets {
    /// `addr >> shift` is the bucket.
    shift: u32,
    /// Per bucket, the half-open run `[lo, hi)` of entry indices that
    /// intersect it. Empty for a bucket nothing is mapped in, and the table
    /// stops at the last mapped byte.
    ///
    /// A crowded bucket that has a second-level table holds
    /// `[table, Buckets::FINE]` instead: its own run is never wanted again,
    /// and [`Buckets::FINE`] is no run's end.
    runs: Vec<[u32; 2]>,
    /// The second-level tables, end to end, `1 << fine_bits` slots each: a
    /// crowded bucket cut into equal parts, each with its run of entries as
    /// `runs` has them. See [`Buckets::FINE_BITS`].
    fine: Vec<[u32; 2]>,
    /// How many times finer a second-level slot is than a bucket, as a shift.
    fine_bits: u32,
}

/// Something a [`Buckets`] can index: a range of guest addresses.
pub(super) trait Spanned {
    /// First address covered, and how many bytes.
    fn span(&self) -> (u64, u64);
}

impl Spanned for FlatEntry {
    #[inline(always)]
    fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }
}

impl Buckets {
    /// The fewest buckets worth having: below this the table is smaller than
    /// the entries it indexes.
    const MIN: u64 = 256;

    /// The most. Eight bytes each, so 32 KiB for the largest view.
    const MAX: u64 = 4096;

    /// The longest run [`Buckets::find`] scans rather than searches.
    const SCAN: usize = 4;

    /// A bucket whose run is longer than [`Buckets::SCAN`] is **crowded** — a
    /// peripheral bus, dozens of kilobyte apertures inside one megabyte — and
    /// gets a second table of `1 << FINE_BITS` slots over itself, so that the
    /// lookup there is a second load and a scan rather than a binary search:
    /// five dependent probes for an STM32's APB, each a compare the processor
    /// cannot predict, where the device call it leads to is the same one
    /// every iteration of a polling loop.
    ///
    /// Eight bits because that is what an STM32 needs and no more: its buckets
    /// are a megabyte, its apertures a kilobyte apart, and a 4 KiB slot holds
    /// at most the four a scan takes.
    const FINE_BITS: u32 = 8;

    /// The most second-level tables one list gets; a crowded bucket past this
    /// keeps the search. 2 KiB each, so 64 KiB at the outside.
    const FINE_MAX: usize = 32;

    /// In place of a run's end: the slot's first word is a second-level table
    /// rather than an entry index. No run ends here — [`Buckets::build`]
    /// declines a list this long.
    const FINE: u32 = u32::MAX;

    /// Index `entries`, which are sorted and do not overlap.
    pub(super) fn build<T: Spanned>(entries: &[T]) -> Buckets {
        // The last byte of an entry, inclusive, so that one reaching the top
        // of a 64-bit space does not need the 65th bit.
        let end = |e: &T| {
            let (start, len) = e.span();
            start.saturating_add(len.saturating_sub(1))
        };
        let Some(last) = entries.last() else {
            return Buckets::default();
        };
        // An index is a `u32`; a view with more entries than that keeps the
        // plain search, which `find` falls back to for an empty table.
        if u32::try_from(entries.len()).map_or(true, |n| n == Self::FINE) {
            return Buckets::default();
        }
        let top = end(last);
        let want = (entries.len() as u64)
            .saturating_mul(64)
            .next_power_of_two()
            .clamp(Self::MIN, Self::MAX);
        // The smallest shift at which `[0, top]` fits in `want` buckets.
        let mut shift = 0u32;
        while (top >> shift) >= want {
            shift += 1;
        }
        let count = (top >> shift) + 1;
        // Every bucket starts as the empty run, and then each entry writes
        // itself into the buckets it reaches. The entries are sorted and do
        // not overlap, so the ones reaching any one bucket arrive in order
        // and are consecutive: the first sets the run and the rest extend it.
        //
        // Walking the *buckets* instead and asking each which entries reach
        // it builds the same table and was how this was first written. It
        // visits all four thousand slots to fill in the fifty that are not
        // empty, on every retopology, and it made one cost twice what it had
        // (4.6 us to 9.8 for an STM32's map) — a price a board that moves a
        // BAR or a process that calls `mmap` pays every time, for a lookup
        // it may make only a few of. This way it is 5.5.
        let mut runs = alloc::vec![[0u32; 2]; count as usize];
        // The buckets whose run outgrew a scan, noted as it happens — for the
        // reason above: finding them afterwards is a walk over every slot.
        let mut crowded = Vec::new();
        for (i, e) in entries.iter().enumerate() {
            let (start, len) = e.span();
            if len == 0 {
                continue;
            }
            let i = i as u32;
            let first = (start >> shift) as usize;
            let reached = first..=(end(e) >> shift) as usize;
            for (k, run) in runs.get_mut(reached).into_iter().flatten().enumerate() {
                if run[0] == run[1] {
                    *run = [i, i + 1];
                } else {
                    // Once, as the run passes a scan's length. Not a test
                    // for one length: an empty entry is skipped, so a run
                    // can grow by more than one.
                    let was = (run[1] - run[0]) as usize;
                    run[1] = i + 1;
                    if was <= Self::SCAN && (run[1] - run[0]) as usize > Self::SCAN {
                        crowded.push(first + k);
                    }
                }
            }
        }
        let mut buckets = Buckets {
            shift,
            runs,
            fine: Vec::new(),
            fine_bits: Self::FINE_BITS.min(shift),
        };
        buckets.refine(entries, &crowded);
        buckets
    }

    /// Build the second-level tables: one for each of the `crowded` buckets,
    /// in the order given, until [`Buckets::FINE_MAX`] of them exist.
    fn refine<T: Spanned>(&mut self, entries: &[T], crowded: &[usize]) {
        let bits = self.fine_bits;
        if bits == 0 {
            // A bucket is one byte: nothing to cut.
            return;
        }
        let slots = 1usize << bits;
        let fine_shift = self.shift - bits;
        let crowded = crowded.get(..Self::FINE_MAX).unwrap_or(crowded);
        self.fine.reserve_exact(crowded.len() * slots);
        for &b in crowded {
            let Some(&[lo, hi]) = self.runs.get(b) else {
                continue;
            };
            // The bucket's own first and last byte; an entry is clipped to
            // them, since it may begin before the bucket or run on past it.
            let first = (b as u64) << self.shift;
            let last = first | ((1u64 << self.shift) - 1);
            let base = self.fine.len();
            self.fine.resize(base + slots, [0u32; 2]);
            for i in lo..hi {
                let Some((start, len)) = entries.get(i as usize).map(Spanned::span) else {
                    continue;
                };
                if len == 0 {
                    continue;
                }
                let end = start.saturating_add(len - 1);
                if end < first || start > last {
                    continue;
                }
                let from = ((start.max(first) - first) >> fine_shift) as usize;
                let to = ((end.min(last) - first) >> fine_shift) as usize;
                // Sorted and non-overlapping, so the entries reaching one
                // slot are consecutive, as they are for a bucket.
                for run in self.fine[base..].get_mut(from..=to).into_iter().flatten() {
                    if run[0] == run[1] {
                        *run = [i, i + 1];
                    } else {
                        run[1] = i + 1;
                    }
                }
            }
            // At most `FINE_MAX` tables, so the index is nowhere near a
            // `u32`'s end.
            if let Some(run) = self.runs.get_mut(b) {
                *run = [(base >> bits) as u32, Self::FINE];
            }
        }
    }

    /// The slot for `addr` in second-level table `table`: a narrower run of
    /// the entries its bucket holds.
    #[inline(always)]
    fn fine_run(&self, table: u32, addr: u64) -> Option<[u32; 2]> {
        let slot = (addr >> (self.shift - self.fine_bits)) as usize & ((1 << self.fine_bits) - 1);
        self.fine
            .get(((table as usize) << self.fine_bits) | slot)
            .copied()
    }

    /// The index in `entries` — the list this was built over — of the one
    /// covering `addr`.
    ///
    /// One load from the table, and then the few entries that bucket can
    /// hold.
    ///
    /// # A short run is scanned, not searched
    ///
    /// A run of up to [`Buckets::SCAN`] entries is tested one after another
    /// with the compare that decides the answer anyway. A binary search over
    /// two or three entries is no fewer compares and is a chain of dependent
    /// loads ending in a conditional move, which the processor cannot guess
    /// its way through; a scan is branches, and a guest that keeps hitting
    /// the same RAM is predicted straight to it. An STM32's three RAMs sit
    /// within 256 KiB of each other and share a bucket: a load from the first
    /// under a held view was 8.5 ns searched and 4.9 scanned, where a fetch
    /// from the flash array, alone in its bucket, was 4.2 either way.
    ///
    /// `inline(always)` for the reason given at `Topology::locate` in
    /// [`space`](super), which is this function's hot caller.
    #[inline(always)]
    pub(super) fn find<T: Spanned>(&self, entries: &[T], addr: u64) -> Option<usize> {
        let Some(&[mut lo, mut hi]) = usize::try_from(addr >> self.shift)
            .ok()
            .and_then(|i| self.runs.get(i))
        else {
            // Above the last mapped byte — or a list too large to index,
            // which has no table at all.
            return if self.runs.is_empty() {
                Self::search(entries, addr)
            } else {
                None
            };
        };
        if hi.wrapping_sub(lo) as usize > Self::SCAN {
            // A crowded bucket: its second-level table, where it has one,
            // names the few of its entries that reach `addr`'s part of it.
            if hi == Self::FINE {
                [lo, hi] = self.fine_run(lo, addr)?;
            }
            if hi.wrapping_sub(lo) as usize > Self::SCAN {
                let lo = lo as usize;
                let run = entries.get(lo..hi as usize)?;
                return Self::search(run, addr).map(|i| lo + i);
            }
        }
        let lo = lo as usize;
        let run = entries.get(lo..hi as usize)?;
        // `wrapping_sub` folds "starts at or below `addr`" and "ends above
        // it" into one compare: an entry that starts above `addr` wraps to
        // something no length reaches.
        for (i, e) in run.iter().enumerate() {
            let (start, len) = e.span();
            if addr.wrapping_sub(start) < len {
                return Some(lo + i);
            }
        }
        None
    }

    /// The entry of `run` covering `addr`, by binary search: a bucket shared
    /// by many small apertures.
    ///
    /// Inlined with [`find`](Buckets::find), which was tried the other way
    /// first on the argument that an access that reaches this loop is on its
    /// way to a device call anyway. The call cost an MMIO load 0.5 to 0.6 ns
    /// (18.7 to 19.3) and bought a RAM access nothing measurable.
    #[inline(always)]
    fn search<T: Spanned>(run: &[T], addr: u64) -> Option<usize> {
        let i = run.partition_point(|e| e.span().0 <= addr).checked_sub(1)?;
        let (start, len) = run.get(i)?.span();
        (addr.wrapping_sub(start) < len).then_some(i)
    }
}

impl FlatView {
    /// Flatten `children` — the root container's mappings — into a view
    /// covering `[0, limit)`.
    ///
    /// # Errors
    ///
    /// If the tree nests deeper than the flattener will walk.
    pub fn build(
        children: &[Mapping],
        limit: u64,
        combine: CombinePolicy,
    ) -> Result<(FlatView, RebaseIndex), Error> {
        let mut pieces = Vec::new();
        resolve_children(
            children,
            limit,
            0,
            limit,
            combine,
            Descent {
                depth: 0,
                perms: Perms::RWX,
                masters: Masters::ALL,
            },
            &mut pieces,
        )?;

        // The dense id each aperture answers under comes from a walk of the
        // *tree*: that is the only place a `MemOps` still has a name attached.
        // Skipped entirely without the `trace` feature, where there is nothing
        // to name it for and every leaf keeps `RegionId::NONE`.
        let mut ids = IoIds::default();
        if cfg!(feature = "trace") {
            ids.collect(children, 0);
        }
        let entries: Vec<FlatEntry> = pieces
            .into_iter()
            .map(|piece| FlatEntry::from_piece(piece, &ids))
            .collect();

        let mut index: RebaseIndex = BTreeMap::new();
        for (e, entry) in entries.iter().enumerate() {
            entry.for_each_leaf(|m, leaf| {
                for (id, _) in &leaf.terms {
                    index
                        .entry(*id)
                        .or_default()
                        .push((e as u32, u32::try_from(m).unwrap_or(u32::MAX)));
                }
            });
        }
        let buckets = Buckets::build(&entries);
        Ok((FlatView { entries, buckets }, index))
    }

    /// The entries, sorted by start address.
    #[must_use]
    pub fn entries(&self) -> &[FlatEntry] {
        &self.entries
    }

    /// How many entries the view has.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is mapped.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entry covering `addr`, by index.
    ///
    /// The only path for a space with no dense dispatch table, which is every
    /// board in `machines/`: the view's bucket index, which says what a
    /// lookup costs and why.
    ///
    /// `inline(always)` for the reason given at `Topology::locate` in
    /// [`space`](super), which is this function's hot caller.
    #[inline(always)]
    #[must_use]
    pub fn find(&self, addr: u64) -> Option<usize> {
        self.buckets.find(&self.entries, addr)
    }

    /// The entry at `index`.
    #[inline]
    #[must_use]
    pub fn entry(&self, index: usize) -> Option<&FlatEntry> {
        self.entries.get(index)
    }

    /// One past the highest mapped address.
    #[must_use]
    pub fn extent(&self) -> u64 {
        self.entries.last().map_or(0, FlatEntry::end)
    }

    /// Apply a rebase: refresh every leaf that `id`'s offset feeds.
    pub(super) fn rebase(&self, index: &RebaseIndex, id: AliasId) {
        let Some(targets) = index.get(&id) else {
            return;
        };
        for (e, m) in targets {
            if let Some(entry) = self.entries.get(*e as usize)
                && let Some(leaf) = entry.leaf_at(*m as usize)
            {
                leaf.recompute();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Flattening
// ---------------------------------------------------------------------------

/// The MMIO apertures a region tree contains, and the [`RegionId`] each
/// answers under.
///
/// Identity is the [`MemOps`] the aperture dispatches to, by address, because
/// that is what a flat leaf still holds — a region's *name* is gone by the time
/// leaves exist. Two mappings of one device therefore share an id, which is
/// what a reader wants: a mirrored aperture is not a second chip.
///
/// The ids themselves come from [`crate::core::trace::mmio_intern`], which is
/// process-wide rather than per-view, and deliberately: a flat view is derived
/// state that a retopology throws away, so a count kept per view would be reset
/// by a guest storing to a BAR, and two address spaces on one machine — an x86
/// board has a memory space *and* an I/O space, both full of apertures — would
/// each hand out an id 0 to a different device. Interning by device fixes both.
///
/// This map is keyed by an address but **nothing is ordered by one**; it exists
/// only so that the leaves of one flatten resolve their ids without taking the
/// interner's lock once per leaf.
#[derive(Debug, Default)]
struct IoIds {
    by_ops: BTreeMap<usize, RegionId>,
}

impl IoIds {
    /// Walk `children` and every region under them, interning each aperture.
    fn collect(&mut self, children: &[Mapping], depth: u32) {
        if depth > MAX_DEPTH {
            return;
        }
        for mapping in children {
            self.collect_region(&mapping.region, depth);
        }
    }

    fn collect_region(&mut self, region: &RegionRef, depth: u32) {
        if depth > MAX_DEPTH {
            return;
        }
        match region.kind() {
            RegionKind::Io(ops) => {
                let key = Self::key(ops);
                if let alloc::collections::btree_map::Entry::Vacant(slot) = self.by_ops.entry(key) {
                    slot.insert(RegionId(crate::core::trace::mmio_intern(
                        key,
                        region.name(),
                    )));
                }
            }
            RegionKind::Alias(alias) => self.collect_region(alias.target(), depth + 1),
            RegionKind::Container(c) => self.collect(c.children(), depth + 1),
            RegionKind::Ram(_) | RegionKind::Rom { .. } => {}
        }
    }

    /// The identity token an aperture is interned under: the address of the
    /// `MemOps` behind the trait object, which is what both the tree walk and
    /// the finished leaf can still name.
    fn key(ops: &Arc<dyn MemOps>) -> usize {
        Arc::as_ptr(ops).cast::<()>() as usize
    }

    /// The id `ops` was interned under.
    fn of(&self, ops: &Arc<dyn MemOps>) -> RegionId {
        self.by_ops
            .get(&Self::key(ops))
            .copied()
            .unwrap_or(RegionId::NONE)
    }
}

/// A leaf under construction, before its atomic offset cell exists.
#[derive(Debug, Clone)]
struct LeafSpec {
    target: FlatTarget,
    fixed: u64,
    terms: Vec<(AliasId, Arc<AtomicU64>)>,
    period: u64,
    constraints: AccessConstraints,
    perms: Perms,
}

impl LeafSpec {
    fn offset(&self) -> u64 {
        let mut v = self.fixed;
        for (_, cell) in &self.terms {
            v = v.wrapping_add(cell.load(Ordering::Relaxed));
        }
        v
    }

    fn into_leaf(self, ids: &IoIds) -> FlatLeaf {
        let offset = AtomicU64::new(self.offset());
        // The one place an id is attached: the spec carried `RegionId::NONE`
        // from `resolve_region`, which has no allocator in hand and no reason
        // to grow one.
        let target = match self.target {
            FlatTarget::Io(ops, _) => {
                let id = ids.of(&ops);
                FlatTarget::Io(ops, id)
            }
            other => other,
        };
        let mut leaf = FlatLeaf {
            target,
            offset,
            fixed: self.fixed,
            terms: self.terms,
            period: self.period,
            constraints: self.constraints,
            perms: self.perms,
            quick: Perms::NONE,
        };
        leaf.quick = leaf.quick_perms();
        leaf
    }

    /// Whether two specs are the same store at continuing offsets, so the
    /// pieces they back can be merged into one entry.
    fn continues(&self, next: &LeafSpec, len: u64) -> bool {
        // A repeating window is already one piece; never fuse one with
        // anything, because "the offsets continue" is not true across a wrap.
        if self.period != 0 || next.period != 0 {
            return false;
        }
        let same_target = match (&self.target, &next.target) {
            (FlatTarget::Ram(a), FlatTarget::Ram(b)) => Arc::ptr_eq(a, b),
            (
                FlatTarget::Rom {
                    store: a,
                    on_write: wa,
                },
                FlatTarget::Rom {
                    store: b,
                    on_write: wb,
                },
            ) => Arc::ptr_eq(a, b) && wa == wb,
            (FlatTarget::Io(a, ia), FlatTarget::Io(b, ib)) => Arc::ptr_eq(a, b) && ia == ib,
            _ => false,
        };
        same_target
            && self.constraints == next.constraints
            && self.perms == next.perms
            && self.terms.len() == next.terms.len()
            && self
                .terms
                .iter()
                .zip(next.terms.iter())
                .all(|(a, b)| a.0 == b.0 && Arc::ptr_eq(&a.1, &b.1))
            && self.fixed.wrapping_add(len) == next.fixed
    }
}

/// A resolved, non-overlapping range, relative to the window that was asked
/// for.
#[derive(Debug, Clone)]
struct Piece {
    start: u64,
    len: u64,
    leaves: Vec<LeafSpec>,
    combine: CombinePolicy,
    /// Set when `leaves` is `[read winner, write winner]` rather than a
    /// combining group — the [`EntryKind::Directed`] shape.
    directed: bool,
}

/// A candidate placement inside a container, before overlaps are resolved.
///
/// Carries the whole piece's leaf list rather than one leaf, so that a nested
/// combining container survives being placed in a parent.
#[derive(Debug, Clone)]
struct Cand {
    start: u64,
    len: u64,
    priority: i32,
    seq: usize,
    leaves: Vec<LeafSpec>,
    combine: CombinePolicy,
    directed: bool,
}

impl Cand {
    /// One past the last address this candidate covers, saturating.
    fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }

    /// Whether anything under this candidate answers `want`.
    fn answers(&self, want: Perms) -> bool {
        self.leaves.iter().any(|l| l.perms.contains(want))
    }
}

/// What a flatten carries down the tree, as opposed to across it.
///
/// Two things travel with the recursion rather than with the range being
/// resolved: how deep it is, and what the mappings above have narrowed the
/// terms to. One struct because they always travel together.
#[derive(Debug, Clone, Copy)]
struct Descent {
    depth: u32,
    perms: Perms,
    /// Every master filter on the way down, combined.
    masters: Masters,
}

impl Descent {
    /// One level further in, through a mapping permitting `perms` to
    /// `masters`.
    fn into_child(self, perms: Perms, masters: Masters) -> Descent {
        Descent {
            depth: self.depth + 1,
            perms: self.perms.intersect(perms),
            masters: self.masters.and(masters),
        }
    }
}

/// The backing store of a leaf region, or `None` if it is a tree.
fn leaf_target(region: &RegionRef) -> Option<FlatTarget> {
    match region.kind() {
        RegionKind::Ram(store) => Some(FlatTarget::Ram(store.clone())),
        RegionKind::Rom { store, on_write } => Some(FlatTarget::Rom {
            store: store.clone(),
            on_write: *on_write,
        }),
        RegionKind::Io(ops) => Some(FlatTarget::Io(ops.clone(), RegionId::NONE)),
        RegionKind::Alias(_) | RegionKind::Container(_) => None,
    }
}

fn resolve_region(
    region: &RegionRef,
    off: u64,
    len: u64,
    d: Descent,
    out: &mut Vec<Piece>,
) -> Result<(), Error> {
    let perms = d.perms;
    if d.depth > MAX_DEPTH {
        return Err(Error::Config {
            at: region.name().to_string(),
            message: "region tree nests too deeply".to_string(),
        });
    }
    // Never look past the region's own end: a container decoded larger than
    // its contents leaves a hole, it does not wrap.
    let avail = region.len().saturating_sub(off);
    let len = len.min(avail);
    if len == 0 {
        return Ok(());
    }
    // The filters the mappings above put in front of this region are folded
    // into the leaf's own copy of its constraints, which every access path
    // already checks: a filter costs no path a second test, and two pieces
    // under different filters are different constraints and do not merge.
    let mut constraints = region.constraints();
    constraints.masters = constraints.masters.and(d.masters);
    match region.kind() {
        RegionKind::Ram(store) => out.push(Piece {
            start: 0,
            len,
            leaves: alloc::vec![LeafSpec {
                target: FlatTarget::Ram(store.clone()),
                fixed: off,
                terms: Vec::new(),
                period: 0,
                constraints,
                perms,
            }],
            combine: CombinePolicy::Priority,
            directed: false,
        }),
        RegionKind::Rom { store, on_write } => out.push(Piece {
            start: 0,
            len,
            leaves: alloc::vec![LeafSpec {
                target: FlatTarget::Rom {
                    store: store.clone(),
                    on_write: *on_write,
                },
                fixed: off,
                terms: Vec::new(),
                period: 0,
                constraints,
                perms,
            }],
            combine: CombinePolicy::Priority,
            directed: false,
        }),
        RegionKind::Io(ops) => out.push(Piece {
            start: 0,
            len,
            leaves: alloc::vec![LeafSpec {
                target: FlatTarget::Io(ops.clone(), RegionId::NONE),
                fixed: off,
                terms: Vec::new(),
                period: 0,
                constraints,
                perms,
            }],
            combine: CombinePolicy::Priority,
            directed: false,
        }),
        RegionKind::Alias(alias) if alias.repeats() => {
            // A repeating window is one entry with a modulus, not `len/period`
            // entries: the NES would otherwise flatten to 1024 PPU mirrors.
            let period = alias.period().expect("a repeating alias has a period");
            let target = leaf_target(alias.target()).ok_or_else(|| Error::Config {
                at: region.name().to_string(),
                message: "a repeating window's target must be a leaf".to_string(),
            })?;
            // A window that never reaches its own wrap does not repeat, and
            // is flattened as the plain mapping it is: a mirror exactly one
            // period long, which is how a machine says "this ROM, here" when
            // the same statement would repeat a smaller one. With a period
            // it would be refused by everything that keeps an offset — the
            // quick path, a direct span, the software TLB, a hypervisor's
            // memory slot — to guard against a wrap that cannot happen. The
            // bytes are the same either way: `(fixed + rel) % period` is
            // `fixed + rel` for every `rel` below `len`.
            let fixed = off % period;
            let wraps = fixed.checked_add(len).is_none_or(|end| end > period);
            let period = if wraps { period } else { 0 };
            out.push(Piece {
                start: 0,
                len,
                leaves: alloc::vec![LeafSpec {
                    target,
                    fixed,
                    terms: Vec::new(),
                    period,
                    constraints,
                    perms,
                }],
                combine: CombinePolicy::Priority,
                directed: false,
            });
        }
        RegionKind::Alias(alias) => {
            let cur = alias.offset();
            let mut sub = Vec::new();
            resolve_region(
                alias.target(),
                cur.wrapping_add(off),
                len,
                d.into_child(Perms::RWX, Masters::ALL),
                &mut sub,
            )?;
            if constraints != alias.target().constraints() {
                // The window was given constraints of its own — a narrower
                // aperture onto a wider device — so they replace the target's.
                for piece in &mut sub {
                    for leaf in &mut piece.leaves {
                        leaf.constraints = constraints;
                    }
                }
            }
            if alias.is_rebasable() {
                // The alias's current offset is already inside every `fixed`;
                // move it out into a term so that sliding the cell moves the
                // window without a reflatten. Safe only because a rebasable
                // alias resolves to a leaf, so which store a piece points at
                // cannot depend on the offset.
                for piece in &mut sub {
                    for leaf in &mut piece.leaves {
                        leaf.fixed = leaf.fixed.wrapping_sub(cur);
                        leaf.terms.push((alias.id(), alias.cell().clone()));
                    }
                }
            }
            out.append(&mut sub);
        }
        RegionKind::Container(container) => {
            resolve_children(
                container.children(),
                region.len(),
                off,
                len,
                container.combine(),
                d,
                out,
            )?;
        }
    }
    Ok(())
}

fn resolve_children(
    children: &[Mapping],
    limit: u64,
    off: u64,
    len: u64,
    combine: CombinePolicy,
    d: Descent,
    out: &mut Vec<Piece>,
) -> Result<(), Error> {
    let want_end = off.saturating_add(len);
    let mut cands: Vec<Cand> = Vec::new();
    for (seq, m) in children.iter().enumerate() {
        let child_start = m.base;
        let child_end = m.end().min(limit);
        let a = child_start.max(off);
        let b = child_end.min(want_end);
        if a >= b {
            continue;
        }
        let mut sub = Vec::new();
        // Intersecting rather than replacing: a permission is a *narrowing*
        // made by the decode in front of a region, and a child cannot widen
        // what its container already refused.
        resolve_region(
            &m.region,
            a - child_start,
            b - a,
            d.into_child(m.perms, m.masters),
            &mut sub,
        )?;
        for p in sub {
            cands.push(Cand {
                start: a - off + p.start,
                len: p.len,
                priority: m.priority,
                seq,
                leaves: p.leaves,
                combine: p.combine,
                directed: p.directed,
            });
        }
    }
    resolve_overlaps(cands, combine, out);
    Ok(())
}

/// Sweep-line: cut the candidate set at every boundary, decide each elementary
/// interval, then merge the cuts that did not actually change anything.
///
/// The active set is carried across intervals rather than recomputed from the
/// whole candidate list at each one. That is the difference between
/// `O(cands × bounds)` and `O(cands log cands + Σ|active|)`, and it is not
/// academic: an incompletely decoded port map spells its missing decode out as
/// a mapping per page, so a Master System arrives here with 1280 candidates and
/// 2560 boundaries. The old form did four million interval tests to flatten a
/// board with five chips on it.
fn resolve_overlaps(cands: Vec<Cand>, combine: CombinePolicy, out: &mut Vec<Piece>) {
    if cands.is_empty() {
        return;
    }
    let mut bounds: Vec<u64> = Vec::with_capacity(cands.len() * 2);
    for c in &cands {
        bounds.push(c.start);
        bounds.push(c.end());
    }
    bounds.sort_unstable();
    bounds.dedup();

    // Candidate indices in start order, so the sweep can admit them in one
    // pass; ties keep mapping order, which the priority sort relies on.
    let mut arrivals: Vec<usize> = (0..cands.len()).collect();
    arrivals.sort_by_key(|&i| cands[i].start);
    let mut arrived = 0usize;

    // Kept ordered highest priority first, a later mapping winning a tie —
    // the rule a machine file can reason about — so the winners are a scan
    // from the front rather than a sort per interval.
    let mut active: Vec<usize> = Vec::new();

    let mut pieces: Vec<Piece> = Vec::new();
    for w in bounds.windows(2) {
        let (a, b) = (w[0], w[1]);
        while arrived < arrivals.len() && cands[arrivals[arrived]].start <= a {
            let i = arrivals[arrived];
            arrived += 1;
            let rank = |j: usize| {
                use core::cmp::Reverse;
                (
                    Reverse(cands[j].priority),
                    Reverse(cands[j].seq),
                    Reverse(j),
                )
            };
            let at = active.partition_point(|&j| rank(j) < rank(i));
            active.insert(at, i);
        }
        // A candidate whose end is behind this interval can never cover a
        // later one either, because `b` only grows.
        active.retain(|&i| cands[i].end() >= b);
        if active.is_empty() {
            continue;
        }

        // Reads and writes are resolved *separately*: the highest-priority
        // mapping that permits reads need not be the one that permits writes.
        // With every mapping `Perms::RWX` — every machine that has never
        // mentioned permission — both scans stop at the same candidate on the
        // first element, and the outcome is exactly what it always was.
        let winner = |want: Perms| active.iter().copied().find(|&i| cands[i].answers(want));
        let (read_win, write_win) = (winner(Perms::READ), winner(Perms::WRITE));

        let cut = |i: usize| {
            let c = &cands[i];
            c.leaves.iter().map(move |leaf| {
                let mut leaf = leaf.clone();
                leaf.fixed = leaf.fixed.wrapping_add(a - c.start);
                leaf
            })
        };

        let combining = !matches!(combine, CombinePolicy::Priority);
        let split = !combining
            && match (read_win, write_win) {
                (Some(r), Some(w)) => {
                    // A directed split's two sides are single leaves. A nested
                    // wired-or under one is not a board, and pretending to
                    // support it would mean guessing which member answers.
                    r != w && cands[r].leaves.len() == 1 && cands[w].leaves.len() == 1
                }
                _ => false,
            };

        let (leaves, policy, directed) = if combining {
            let leaves: Vec<LeafSpec> = active.iter().copied().flat_map(cut).collect();
            (leaves, combine, false)
        } else if split {
            let (r, w) = (read_win.expect("split"), write_win.expect("split"));
            let mut leaves: Vec<LeafSpec> = cut(r).collect();
            leaves.extend(cut(w));
            (leaves, CombinePolicy::Priority, true)
        } else {
            // One winner serves both directions, or only one direction has a
            // winner at all — in which case that leaf's own permissions refuse
            // the other, which is the same answer by a shorter route.
            let i = read_win.or(write_win).unwrap_or(active[0]);
            (cut(i).collect(), cands[i].combine, cands[i].directed)
        };

        let piece = Piece {
            start: a,
            len: b - a,
            leaves,
            combine: policy,
            directed,
        };
        match pieces.last_mut() {
            Some(prev)
                if prev.start.wrapping_add(prev.len) == piece.start
                    && prev.combine == piece.combine
                    && prev.directed == piece.directed
                    && prev.leaves.len() == piece.leaves.len()
                    && prev
                        .leaves
                        .iter()
                        .zip(piece.leaves.iter())
                        .all(|(x, y)| x.continues(y, prev.len)) =>
            {
                prev.len += piece.len;
            }
            _ => pieces.push(piece),
        }
    }
    out.append(&mut pieces);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A span, for indexing without a flat view around it.
    struct At(u64, u64);

    impl Spanned for At {
        fn span(&self) -> (u64, u64) {
            (self.0, self.1)
        }
    }

    /// What `Buckets::find` has to answer: the entry covering `addr`, found
    /// the slow way.
    fn covering(entries: &[At], addr: u64) -> Option<usize> {
        entries.iter().position(|e| addr.wrapping_sub(e.0) < e.1)
    }

    #[test]
    fn a_crowded_bucket_is_found_through_its_second_table_as_by_search() {
        // A peripheral bus: two large memories far apart, and between them
        // apertures of every size from a few bytes to several slots, some
        // adjacent, some with holes, one straddling a bucket boundary — more
        // than a scan's worth in one bucket, so the second level is what
        // answers. Every address around every edge has to find what a linear
        // search finds.
        let mut entries = alloc::vec![At(0x0800_0000, 0x10_0000), At(0x2000_0000, 0x3_0000)];
        let mut at = 0x4000_0000u64;
        for n in 0..90u64 {
            let len = [0x400, 0x20, 0x1000, 0x3400, 0x8, 0x400][n as usize % 6];
            entries.push(At(at, len));
            // Adjacent every third time, otherwise a hole of varying size.
            at += len + [0, 0x400, 0x1c00][n as usize % 3];
        }
        entries.push(At(0x400f_f000, 0x2000));
        entries.push(At(0xe000_0000, 0x10_0000));
        entries.sort_by_key(|e| e.0);
        let buckets = Buckets::build(&entries);
        assert!(
            !buckets.fine.is_empty(),
            "the map is meant to have a crowded bucket"
        );
        for e in &entries {
            for edge in [e.0, e.0 + e.1] {
                for addr in edge.saturating_sub(3)..edge + 3 {
                    assert_eq!(
                        buckets.find(&entries, addr),
                        covering(&entries, addr),
                        "{addr:#x}"
                    );
                }
            }
        }
        // And a sweep across the crowded range at an odd stride.
        let mut addr = 0x3fff_f000u64;
        while addr < 0x4012_0000 {
            assert_eq!(
                buckets.find(&entries, addr),
                covering(&entries, addr),
                "{addr:#x}"
            );
            addr += 0x1d3;
        }
    }

    #[test]
    fn more_crowded_buckets_than_tables_keep_the_search() {
        // Past `FINE_MAX` crowded buckets the rest have no second table and
        // are searched as before; both kinds have to answer alike.
        let mut entries = Vec::new();
        for bucket in 0..(Buckets::FINE_MAX as u64 + 8) {
            for n in 0..6u64 {
                entries.push(At((bucket << 24) + n * 0x1000, 0x800));
            }
        }
        let buckets = Buckets::build(&entries);
        assert_eq!(
            buckets.fine.len(),
            Buckets::FINE_MAX << buckets.fine_bits,
            "the cap is reached"
        );
        for e in &entries {
            for addr in [e.0, e.0 + e.1 - 1, e.0 + e.1, e.0.wrapping_sub(1)] {
                assert_eq!(
                    buckets.find(&entries, addr),
                    covering(&entries, addr),
                    "{addr:#x}"
                );
            }
        }
    }

    #[test]
    fn a_device_write_is_laid_out_as_endian_store_lays_it_out() {
        // `Bytes` replaces `Endian::store` on the device arm; the bytes a
        // device is handed have to be the same for every width and both
        // orders.
        let value = 0x0123_4567_89ab_cdefu64;
        for endian in [Endian::Little, Endian::Big] {
            for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
                let n = width.bytes() as usize;
                let mut want = [0u8; 8];
                endian.store(&mut want[..n], width, value).unwrap();
                let got = Bytes::of(value, endian);
                assert_eq!(got.of_width(width), &want[..n], "{endian:?} {width:?}");
            }
        }
    }

    #[test]
    fn a_device_read_is_valued_as_endian_load_values_it() {
        // `value_of` replaces `Endian::load` wherever a read was assembled
        // in an eight-byte buffer with the access at its front — whatever is
        // behind the access, which a narrow read must not look at.
        let filled = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
        for endian in [Endian::Little, Endian::Big] {
            for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
                let n = width.bytes() as usize;
                let mut buf = [0xa5u8; 8];
                buf[..n].copy_from_slice(&filled[..n]);
                assert_eq!(
                    value_of(&buf, width, endian),
                    endian.load(&buf[..n], width).unwrap(),
                    "{endian:?} {width:?}"
                );
            }
        }
    }
}
