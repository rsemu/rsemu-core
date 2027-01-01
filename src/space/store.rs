//! Backing stores for memory regions: guest RAM and ROM.
//!
//! # Why RAM is a `Vec<AtomicU8>` and not a `Vec<u8>`
//!
//! `RamStore` is addressed **by byte offset, never by handing out
//! `&mut [u8]`** (`ROADMAP.md` §4.7). That is not a stylistic choice: the same
//! store is reachable from several CPU threads at once, and on wasm it has to
//! be able to live in a shared linear memory. Handing out a slice would either
//! require a lock on the hottest path in the emulator or an aliasing `unsafe`.
//!
//! A `Vec<AtomicU8>` gives byte-offset addressing that is `Sync`, and the byte
//! is the unit every access can fall back on. Relaxed byte loads and stores
//! compile to ordinary `mov` on x86-64 and `ldrb`/`strb` on AArch64 — the
//! atomicity is in the type system, not in the instruction stream. What a byte
//! at a time costs is every access wider than one: a four-byte load was four
//! loads and the shifts to assemble them, an eight-byte one twice that, and a
//! page was a byte loop rather than a `memcpy`. So a group of cells that sits
//! at a naturally aligned host address is reached as the one wider atomic
//! that occupies the same bytes — the private `wide` module below. That is the
//! sanctioned "RAM host-pointer fast path" `unsafe` (`ROADMAP.md` §0), it is
//! the only `unsafe` under `core::space` but one, and it went in *behind this
//! same API* without touching a single caller, which is what this paragraph
//! used to promise of it.
//!
//! The one is the same allowance's other shape, behind its own feature,
//! `ram-host`: the private `cells` module, which lets
//! `RamStore::from_host` put guest RAM in memory an embedder owns. It too
//! hands out only `&[AtomicU8]`, so the accessors cannot tell the two
//! backings apart.
//!
//! Ordinary loads and stores use `Relaxed` ordering. A byte is always a
//! single host access. With `ram-wide`, naturally aligned two- and four-byte
//! values are single host accesses too, as are eight-byte values on 64-bit
//! hosts and wasm32. [`RamStore::update_value`] uses a `SeqCst` compare-
//! exchange loop at those widths. Guest barriers remain the CPU's job.
//!
//! # Single-copy atomicity, and where it stops
//!
//! Every architecture in the tree forbids a naturally aligned access up to its
//! register width from being seen in pieces: *Intel SDM* volume 3 §9.1.1, ARM
//! DDI 0487 B2.2.1 ("single-copy atomicity"), RISC-V Unprivileged ISA §1.4. A
//! guest that publishes a pointer with an ordinary store and reads it with an
//! ordinary load — which is every `WRITE_ONCE`/`READ_ONCE` pair in a Linux
//! kernel — is relying on exactly that guarantee.
//!
//! In the byte-backed configuration a four-byte guest store is four
//! independent byte stores. A concurrent guest load can return a mixture
//! of the old and new words. In `rsemu-cpu-x86/tests/smp_single_copy_atomicity.rs`
//! two host threads observed 117 to 361 tears in sixty thousand aligned
//! loads. On a single host thread no guest instruction runs between those
//! byte stores. The race needs parallel execution.
//!
//! ## What is kept
//!
//! The frontend enables **`ram-wide`** by default. The library leaves it
//! off. At a supported width and alignment [`RamStore::write_value`] and
//! [`RamStore::write_at`] perform a single host store. [`RamStore::read_value`]
//! and [`RamStore::read_at`] use the corresponding load. The slice calls
//! must cover exactly one value. The test
//! `an_aligned_store_is_never_seen_in_pieces` races both pairs of accessors
//! and requires every load to see an entire word.
//!
//! A read followed by a write can still lose an intervening plain store.
//! [`RamStore::update_value`] retries the operation when the value changes
//! and reports `Ok(None)` without invoking the callback for an unsupported
//! width or alignment.
//!
//! "Naturally aligned" is decided on the **host address**, by testing it. The
//! allocation is [`HOST_PAGE`] aligned (below), so an offset into the store is
//! aligned exactly when its host address is, and a region mapped at an aligned
//! guest address gives an aligned guest access an aligned offset.
//!
//! It is also the access the JIT backends have always emitted for an inlined
//! store — one host store of the guest's width, refused unless it is naturally
//! aligned — and that used to be the *only* store in the tree that could not
//! be seen in halves. Inlining exists only where a core publishes
//! `FastMem::store_plan`, so the same word was atomic or not depending on the
//! guest architecture, the engine, and whether the block had ended one
//! instruction earlier: the shape a differential test between engines is least
//! likely to catch, because each engine was self-consistent. At supported
//! widths `ram-wide` gives the interpreter the same aligned access.
//!
//! ## What is not
//!
//! * **An access that is not naturally aligned** is the byte loop it always
//!   was, and can be seen in pieces. ARM and RISC-V promise nothing else. x86
//!   does — *Intel SDM* volume 3 §9.1.1 also makes an unaligned access atomic
//!   when it fits inside one cache line — and that part of an x86 guest's
//!   contract is still not kept.
//! * **Eight bytes on a 32-bit host** that has no 64-bit store are two
//!   four-byte halves (`store_u64`). wasm32 has one and is not affected.
//! * **A transfer of any other length**, and [`RamStore::fill`], are many
//!   accesses and no architecture says otherwise.
//! * **A reservation spanning two instructions** also needs the CPU's
//!   monitors and bus lock. A compare-exchange alone cannot detect a store
//!   of the same value or a value that changed and changed back.
//!
//! ## What the three shapes cost, measured
//!
//! Three shapes are built and timed by `rsemu-cpu-x86/tests/memory_model_costs.rs` (release,
//! best of five, four million operations, nanoseconds per access). The first
//! row is what this file was, the third is the shape it has now, and the
//! table is the one the decision was made from:
//!
//! | | store 1 B | 2 B | 4 B | 8 B | load 1 B | 2 B | 4 B | 8 B |
//! | --- | --- | --- | --- | --- | --- | --- | --- | --- |
//! | `Vec<AtomicU8>`, a byte loop | 0.74 | 0.89 | 1.25 | 1.99 | 0.67 | 0.90 | 1.30 | 2.12 |
//! | `Vec<AtomicU64>`, sub-word writes by CAS | 3.86 | 4.05 | 4.24 | 1.55 | 0.65 | 0.72 | 1.03 | 1.53 |
//! | `Vec<AtomicU8>` + a wide aligned atomic through a cast pointer | 1.34 | 1.34 | 1.40 | 1.40 | 1.22 | 1.27 | 1.31 | 1.35 |
//!
//! Read the third row **per width**, not as an average. "Roughly cost-neutral"
//! was the wrong summary: it is one instruction whatever the width, so it is
//! dearer than the byte loop at one and two bytes and *cheaper* at four and eight —
//! and at eight bytes it is cheaper by a third on a store and by 40% on a load.
//! For a 64-bit guest, whose stores are mostly four and eight bytes wide, the
//! wide shape is a **speed-up** that happens to also be correct.
//!
//! The store here does better than the model in that third row at one byte,
//! because a one-byte access never asks whether it is aligned, and
//! `benches/ram_cells.rs` prices the real thing rather than a model of it. A
//! random naturally aligned access inside the host's first-level cache, the
//! byte loop against the wide path, in host instructions (about ten of them
//! the benchmark's own loop) and nanoseconds:
//!
//! | | byte loop | wide |
//! | --- | --- | --- |
//! | load 2 B | 29, 0.76 ns | 28, 0.74 ns |
//! | load 4 B | 37, 1.06 ns | 26, 0.65 ns |
//! | load 8 B | 53, 1.71 ns | 26, 0.65 ns |
//! | store 2 B | 47, 1.22 ns | 47, 1.27 ns |
//! | store 4 B | 53, 1.55 ns | 46, 1.37 ns |
//! | store 8 B | 65, 1.87 ns | 46, 1.37 ns |
//!
//! What it charges is the test: an access that is *not* aligned pays three
//! more instructions to find that out before taking the byte loop it took
//! anyway — 38 to 41 for a four-byte load, 1.15 ns to 1.40.
//!
//! ### And the denominator, which was quoted rather than measured
//!
//! "+3 ns is +12% of the hottest path in the emulator" divides by the wrong
//! thing. `SpaceView::write_span` is not a path a guest executes; it is a piece
//! of one, and the same test file now measures both:
//!
//! | | ns |
//! | --- | --- |
//! | the byte loop, four bytes | 1.3 |
//! | one whole `AddressSpace::write`, four bytes | 11.9 |
//! | one whole `AddressSpace::read`, four bytes | 11.3 |
//! | one interpreted `mov [bx], eax` | 117 |
//! | one interpreted `mov [bx], al` | 101 |
//! | one interpreted `nop`, for scale | 56 |
//!
//! Against the instruction, the byte loop is ~1% and the CAS shape's +3 ns is
//! **+2 to +3%** — not +12% of anything a guest runs. Both candidate fixes are
//! affordable here, which was the thing in doubt.
//!
//! The second row read 24.8 until the round that priced
//! [`mark_dirty`](RamStore::mark_dirty)'s locked instruction and gave
//! `SpaceView::write` a value-typed path into the leaf, and 20.4 until the
//! round that moved `write_span`'s run loop out of line so that a value store
//! stopped carrying an inlined copy of it (`SpaceView::transfer`); the other
//! rows did not move, and the ratios above survive both changes unaltered. The denominator
//! shrinking is not an argument against either candidate — a store that no
//! longer serialises on a `lock or` is a store the byte loop can overlap with,
//! which is the direction that makes a wide aligned atomic *more* attractive
//! rather than less.
//!
//! **The read row is new, and it is new because for three rounds it was the
//! larger of the two and nobody had it.** A four-byte read cost 356 host
//! instructions against the store's 256 — on a path with strictly less to do,
//! since a read consults no monitor and marks nothing dirty. All of the
//! difference was shape: the store had had [`RamStore::write_value`] since the
//! round above, and the read still filled a stack buffer through the span loop
//! and read it back through `Endian::load`, whose length is a *runtime* value
//! and whose shift is therefore a variable. [`RamStore::read_value`] is the
//! answer and it is the same answer. Interleaved and pinned, best of nine,
//! 1/2/4/8 bytes: **14.28/14.69/15.13/16.33 ns to 12.59/12.58/12.95/13.35**,
//! against a store that moved 13.56/13.77/13.72/14.10 to
//! 13.17/13.36/13.42/13.85 in the same run. The read is now the cheaper of the
//! two, which is the order the work says it should have been in all along.
//!
//! ## Why the safe-looking shape is not the safe one
//!
//! `Vec<AtomicU64>` with sub-word writes by compare-exchange reads as the
//! option with no `unsafe` in it, and inside this file it is. Two things are
//! wrong with that reading.
//!
//! **It charges the most to the access that needed the fix least.** A one-byte
//! store is already single-copy atomic and always was; under word cells it
//! becomes a `lock cmpxchg` costing five times a byte store, spent entirely on not
//! disturbing seven neighbours the byte representation kept apart for free.
//!
//! **It does not remove the mixed-size assumption, it hides it.** The JIT's
//! inlined store writes one to eight bytes straight into the allocation
//! through [`RamStore::host_ptr`]. Make the cells `AtomicU64` and that becomes
//! a *narrow* machine store landing inside a cell the interpreter is
//! read-modify-writing whole — mixed size, exactly as before, but now stated
//! nowhere and reviewed by nobody, because one of the two accesses is machine
//! code the compiler never sees. `jit::x86::rt`'s own `// SAFETY:` says "those
//! bytes are `AtomicU8` … the emitted `mov` is the instruction a relaxed
//! atomic byte store compiles to", and that sentence stops being true. Whoever
//! takes this route owes `jit/` a re-review in the same change; it is not a
//! `core/`-local edit.
//!
//! (The word CAS is at least not *lost-update* prone against that narrow
//! store: a compare-exchange compares the whole word, so a neighbouring byte
//! written between its load and its swap fails the compare and it retries.
//! That was worth checking and it holds.)
//!
//! ## The `unsafe` question, and how it was answered
//!
//! The wide shape needs one `unsafe` expression and it is in `wide`: take a
//! `&[AtomicU8; N]`, test its address, and reborrow it as the
//! `AtomicU16`/`U32`/`U64` that occupies the same bytes. `CLAUDE.md` says an
//! eighth sanctioned subsystem is a design review rather than a commit, so
//! here is the case both ways, as it was weighed.
//!
//! **It is the first subsystem rather than an eighth.** `ROADMAP.md` §0
//! sanctions "the RAM host-pointer fast path"; [`RamStore::host_ptr`] is that
//! seam and it is *in this file*. The operation is the one the sanction names,
//! on the bytes the sanction is about, and its obligations are easier to
//! discharge here than in a backend, because the store owns the allocation and
//! can see the bounds. The tree already performed this exact access:
//! `jit::x86` stores an aligned host word of the guest's width to these same
//! bytes on every inlined store. Subsystems are counted by seam and not by
//! file — `accel/sys.rs` and `accel/kvm.rs` are one subsystem across two files
//! and seventeen sites.
//!
//! Two details make the reborrow sound and neither is obvious. **The alignment
//! is tested, not inferred.** A `Vec<AtomicU8>` has layout alignment 1, so a
//! naturally aligned *guest offset* says nothing by itself about the host
//! address; the [`HOST_PAGE`] slack is what makes the two agree, but nothing
//! `unsafe` leans on that — `wide` asks the pointer. And **the reference is
//! made from a slice of exactly the cells it covers**, which carries
//! provenance for all of them, rather than from `&cells[i]`, which carries one
//! byte's; reading eight bytes through the latter is what would make the cast
//! wrong rather than merely unusual.
//!
//! **What the language does not define, stated rather than hidden.** The seven
//! sanctioned sites are all "this pointer, lifetime or thread invariant is
//! upheld by construction", and so is the reborrow. A *race* through it is
//! different in kind. Eight `AtomicU8`s and one `AtomicU64` covering the same
//! bytes are different memory locations that overlap; `core::sync::atomic`
//! follows C++ in requiring non-synchronised conflicting atomic accesses to be
//! disjoint, the same size, or both reads, so a byte store racing a wide load
//! of the word around it is outside the model. The hardware defines mixed-size
//! access and the models decline to. What the optimiser does with it is
//! checkable and was checked — one machine access per atomic access, no
//! splitting, no merging, no forwarding across them —
//! `a_wide_load_racing_byte_stores_sees_only_stored_bytes` below and
//! `memory_model_costs`'s mixed-size litmus find no value that was never
//! written, and the JIT has been making the same pair against these cells from
//! generated code all along. "What it does today" is the whole guarantee on
//! offer for that race, and it is not the same thing as a guarantee.
//!
//! How far that reaches: it needs two host threads in the same word at the
//! same time with different widths. `Deterministic` runs every guest core on
//! one host thread and cannot produce it; a guest that keeps its own accesses
//! to a location one size — which is what every atomic and every
//! `READ_ONCE`/`WRITE_ONCE` is — cannot either. And this file is `core/`:
//! never feature-gated, compiled for every target in the matrix including
//! both wasm profiles, and on the path of every store of every board. On
//! threaded wasm an atomic access must be aligned or it traps, which is one
//! more reason the test is on the host address.
//!
//! **What refusing cost, which is what changed the answer.** An earlier round
//! declined this, on the ground that the tear was a specification violation
//! no shipped configuration could observe, and that an exemption should not be
//! spent on one. That weighed the wide shape as a *fix* and not as the thing
//! the roadmap named it for. The byte loop was not only a conformance gap
//! under `Parallel`; it was eleven extra host instructions on every four-byte
//! load and twenty-seven on every eight-byte one, in every mode, on every
//! board — an interpreter's instruction fetch is a four-byte load — and the
//! table above is what refusing was costing. `CLAUDE.md`'s question is "what
//! exactly is lost by refusing it?", and that is the answer.
//!
//! **What safe code could not give.** The only wide access safe Rust offers
//! over shared memory is a wider *cell*, and the section above is why that is
//! not the safe option it reads as: every access narrower than the cell
//! becomes a compare-exchange, five times the price of a byte store, charged
//! to the access that never tore. There is no safe way to see four
//! `AtomicU8`s as an `AtomicU32`, in either direction.
//!
//! # Why the allocation is host-page aligned
//!
//! A hypervisor is handed guest RAM as a *host address*, and both KVM's
//! `KVM_SET_USER_MEMORY_REGION` and Hypervisor.framework's `hv_vm_map` reject
//! one that is not page aligned. A `Vec<AtomicU8>` from the global allocator
//! has layout alignment **1**, so before this it was structurally impossible
//! for a board's declared `ram` to be a memory slot — `ROADMAP.md` phase 7's
//! gate ("the phase-6 machines boot under KVM") was blocked on an allocator
//! detail.
//!
//! The fix is deliberately the smallest one that could work: allocate
//! [`HOST_PAGE`]` - 1` extra bytes and remember the offset at which the
//! allocation first crosses a page boundary. [`RamStore::host_addr`] reports
//! that address and it is page aligned by construction.
//!
//! What this **does not** do is as important as what it does:
//!
//! * It is not an `mmap`. There is no new syscall, nothing target-specific,
//!   and no `unsafe` — `Vec::as_ptr` is safe, and the value is reported as a
//!   `u64`, never as a pointer or a slice. `core/` stays `no_std`, and a wasm
//!   build gets the identical code path (see below for what it costs there).
//! * It does not change the API by one function. Guest RAM is still addressed
//!   **by byte offset and never handed out as `&mut [u8]`** (`CLAUDE.md`,
//!   "Targets"), so the store can still live in a `SharedArrayBuffer`; that
//!   rule is about the *shape of the accessors*, and the accessors are
//!   untouched.
//! * It does not add a second RAM type or make the store a property of the
//!   machine. Two stores would mean two code paths, boards that are
//!   accelerable and boards that are not, and a `Region::ram` arm per backing
//!   — for a property every allocation can simply have.
//!
//! The costs, stated rather than discovered: **up to [`HOST_PAGE`]` - 1` wasted
//! bytes per store**, which on a wasm build (where the address is a linear
//! memory offset that no hypervisor will ever read) buys nothing at all. A
//! machine with a dozen RAM objects loses under 48 KiB. The alternative —
//! aligning only when some feature is on — would make the *offset arithmetic*
//! differ between builds, which is precisely the kind of thing that makes a
//! state hash target-dependent.

use super::attrs::MemResult;
use crate::error::{BusError, Error, Result};
use crate::value::{Endian, Width};
use ::core::fmt;
use ::core::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use alloc::format;
use alloc::vec::Vec;

/// Default dirty-tracking granularity: 4 KiB, the page size everything else
/// assumes.
pub const DEFAULT_PAGE_BITS: u32 = 12;

/// The alignment every backing store's allocation is given, in bytes.
///
/// 4 KiB, because that is the granularity a hypervisor's second-dimension page
/// tables work in: `KVM_SET_USER_MEMORY_REGION` requires a page-aligned
/// `userspace_addr`, and 4 KiB is the base page on every architecture this
/// crate can accelerate on. It is a constant rather than a query of the host,
/// because it is a property of the *guest* interface being satisfied — a host
/// with 16 KiB pages still accepts a 4 KiB-aligned address, it just needs the
/// value rounded further, and that is the accelerator's business, not the
/// store's.
///
/// Deliberately separate from [`DEFAULT_PAGE_BITS`], which is dirty-tracking
/// granularity and is allowed to differ.
pub const HOST_PAGE: u64 = 4096;

/// The offset, from `addr`, of the first [`HOST_PAGE`]-aligned byte at or
/// after it.
#[inline]
const fn align_gap(addr: usize) -> usize {
    // `HOST_PAGE` is a power of two, so the gap is `(-addr) mod HOST_PAGE`.
    addr.wrapping_neg() % (HOST_PAGE as usize)
}

/// The one place guest RAM is reached more than a byte at a time.
///
/// This is `ROADMAP.md` §0's "RAM host-pointer fast path", and with `cells`
/// below the only `unsafe` under `core::space`. It hands out *references to atomics*, never a
/// pointer and never a `&[u8]`: a group of [`AtomicU8`] cells that happens to
/// sit at a naturally aligned host address, seen as the one wider atomic that
/// occupies the same bytes. Everything a caller then does with it is an
/// ordinary safe `load` or `store`, so the bounds, the lifetime and the
/// `Sync`-ness are still the type system's, and guest RAM is still addressed
/// by byte offset and can still live in a `SharedArrayBuffer`.
///
/// # What is and is not guaranteed
///
/// The cast is sound as far as the language can say: the layouts match, the
/// alignment is tested rather than assumed, both types are interior-mutable,
/// and the borrow keeps the cells alive. What the language does **not** define
/// is a *racing* pair of atomic accesses of different sizes to overlapping
/// bytes — `core::sync::atomic` inherits C++'s rule that non-synchronised
/// conflicting atomic accesses must be disjoint, the same size, or both
/// reads. One host thread cannot race itself, so nothing here is reachable in
/// `ThreadingMode::Deterministic`. Under `Parallel` a guest that stores a byte
/// into a word another core is loading whole performs exactly that pair, and
/// what it gets is what the *hardware* defines — each byte of the load is the
/// old one or the new one, which is all the byte loop ever promised — on every
/// host this crate targets (*Intel SDM* volume 3 §9.1.1, ARM DDI 0487 B2.2.1,
/// the WebAssembly threads proposal's memory model). `jit::x86` and
/// `jit::arm64` have always made the same pair, from generated code, against
/// these same cells. The module documentation's "The `unsafe` question" has
/// the argument both ways.
///
/// # The `ram-wide` feature
///
/// All of the above is behind the Cargo feature `ram-wide`, which is in the
/// binary's defaults and out of the library's baseline. Without it this
/// module is the safe stand-in below: every view answers "not aligned", every
/// run is all head, and each caller takes the byte loop it already has for
/// those answers — so wide accesses need no `unsafe`, cost what the
/// byte loop costs, and keep the byte loop's guarantee and no more (an
/// aligned store may be seen in pieces by another host thread).
#[cfg(feature = "ram-wide")]
#[allow(unsafe_code)]
mod wide {
    use ::core::mem::{align_of, size_of};
    use ::core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize};

    // The layouts the casts below rely on. An atomic integer is documented to
    // have the size and bit validity of the integer it wraps; these make the
    // build fail, rather than the cast lie, on a target where that is not so.
    const _: () = assert!(size_of::<AtomicU8>() == 1 && align_of::<AtomicU8>() == 1);
    const _: () = assert!(size_of::<AtomicU16>() == 2);
    const _: () = assert!(size_of::<AtomicU32>() == 4);
    const _: () = assert!(size_of::<AtomicU64>() == 8);

    macro_rules! wide {
        ($(#[$doc:meta])* $name:ident, $atomic:ty, $n:literal) => {
            $(#[$doc])*
            ///
            /// `None` when the cells do not start at a host address aligned
            /// for it, and the caller takes the byte loop.
            #[inline(always)]
            pub(super) fn $name(cells: &[AtomicU8; $n]) -> Option<&$atomic> {
                let p = cells.as_ptr().cast::<$atomic>();
                if !p.is_aligned() {
                    return None;
                }
                // SAFETY: `p` comes from a live `&[AtomicU8; N]`, so it is
                // non-null, carries provenance for all N bytes, and those
                // bytes stay allocated for the borrow the returned reference
                // inherits. The const assertions above make the wide atomic
                // exactly N bytes; its alignment was tested on the line above;
                // every bit pattern is valid for both types and neither has
                // padding. Both are `UnsafeCell`s inside, so a shared
                // reference to each may coexist and nothing is ever mutated
                // except through an atomic operation. Upheld here, by this
                // function alone — a caller cannot break any of it.
                Some(unsafe { &*p })
            }
        };
    }

    wide!(
        /// Two cells as one [`AtomicU16`].
        u16,
        AtomicU16,
        2
    );
    wide!(
        /// Four cells as one [`AtomicU32`].
        u32,
        AtomicU32,
        4
    );
    wide!(
        /// Eight cells as one [`AtomicU64`].
        ///
        /// Unused on a 32-bit host with no 64-bit access to make, where
        /// `load_u64` and `store_u64` go by halves; kept compiled there so
        /// the layout assertions and this body are checked on every target.
        #[cfg_attr(
            not(any(target_pointer_width = "64", target_arch = "wasm32")),
            allow(dead_code)
        )]
        u64,
        AtomicU64,
        8
    );

    /// A run of cells as the cells before its first machine-word boundary,
    /// the whole words, and the cells after the last one.
    ///
    /// For the bulk paths — a fill, a burst copy — which have many bytes to
    /// move and no value to keep whole. The word is the host's own, so it is
    /// one plain instruction on every target, 32-bit ones included.
    ///
    /// **Nothing may depend on how much lands in the middle.** `align_to` is
    /// allowed to return everything as the head, and a caller that handles the
    /// three parts the same way a byte loop would is right whatever it does.
    #[inline]
    pub(super) fn words(cells: &[AtomicU8]) -> (&[AtomicU8], &[AtomicUsize], &[AtomicU8]) {
        // SAFETY: `align_to` regroups `size_of::<usize>()` adjacent
        // `AtomicU8`s as one `AtomicUsize` and is sound when that regrouping
        // is a valid transmute: an `AtomicUsize` has the size and bit validity
        // of a `usize`, for which every bit pattern is valid, and neither type
        // has padding. The method itself guarantees the middle is aligned, in
        // bounds of `cells` and disjoint from the head and tail, and the
        // returned borrows inherit `cells`' lifetime. Both types are
        // interior-mutable and only ever touched by atomic operations, as in
        // the reborrow above. Upheld here; a caller cannot break it.
        unsafe { cells.align_to::<AtomicUsize>() }
    }
}

/// The safe stand-in for the wide views, when `ram-wide` is off.
///
/// Same four functions, same signatures, no `unsafe`: no chunk is ever viewed
/// as a wider atomic and no run has a middle, which are answers every caller
/// already handles — they are what the real module gives for an unaligned
/// chunk and for a run shorter than a word.
#[cfg(not(feature = "ram-wide"))]
mod wide {
    use ::core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize};

    #[inline(always)]
    pub(super) fn u16(_cells: &[AtomicU8; 2]) -> Option<&AtomicU16> {
        None
    }

    #[inline(always)]
    pub(super) fn u32(_cells: &[AtomicU8; 4]) -> Option<&AtomicU32> {
        None
    }

    #[cfg_attr(
        not(any(target_pointer_width = "64", target_arch = "wasm32")),
        allow(dead_code)
    )]
    #[inline(always)]
    pub(super) fn u64(_cells: &[AtomicU8; 8]) -> Option<&AtomicU64> {
        None
    }

    #[inline]
    pub(super) fn words(cells: &[AtomicU8]) -> (&[AtomicU8], &[AtomicUsize], &[AtomicU8]) {
        (cells, &[], &[])
    }
}

/// The bytes behind a [`RamStore`]: its own allocation, or — with the
/// `ram-host` feature — memory an embedder lent it
/// ([`RamStore::from_host`]).
///
/// Every accessor reaches the bytes as `&[AtomicU8]`, through `Deref`, so
/// nothing past this module can tell the two apart or pays a branch for the
/// difference: an owned store is a pointer and a length into its own
/// allocation, exactly as a borrowed one is.
///
/// This is the RAM host-pointer fast path's `unsafe` allowance again
/// (`ROADMAP.md` §0, `CLAUDE.md`'s first subsystem), for the second shape the
/// roadmap names it for: guest RAM *at a host address*, which is the whole of
/// what an embedder mapping its own memory pool needs. Without the feature
/// this module is a type alias for the vector it always was, and the store
/// has no `unsafe` beyond `wide`'s.
#[cfg(feature = "ram-host")]
#[allow(unsafe_code)]
mod cells {
    use ::core::ops::Deref;
    use ::core::ptr::NonNull;
    use ::core::sync::atomic::AtomicU8;
    use alloc::vec::Vec;

    /// A pointer and a length, and the allocation they point into when the
    /// store owns one.
    pub(super) struct Cells {
        ptr: NonNull<AtomicU8>,
        len: usize,
        /// The store's own allocation, never resized or touched after
        /// construction, so `ptr` into it stays valid for as long as this
        /// field is alive. `None` for borrowed memory.
        _owned: Option<Vec<AtomicU8>>,
    }

    // SAFETY: a `Cells` is, by its construction invariant, a `[AtomicU8]`
    // that lives at least as long as the `Cells` — either its own `Vec` or
    // memory `RamStore::from_host`'s caller promised for the store's whole
    // life. `[AtomicU8]` is `Send + Sync` (every access is atomic), and the
    // raw pointer is the only thing that makes the compiler unable to see it.
    // Upheld by the two constructors below.
    unsafe impl Send for Cells {}
    // SAFETY: as for `Send`.
    unsafe impl Sync for Cells {}

    impl Cells {
        /// Cells that own their allocation.
        pub(super) fn owned(cells: Vec<AtomicU8>) -> Cells {
            let len = cells.len();
            // `as_ptr` of a `Vec` is non-null even when it is empty (it is
            // dangling and aligned then), which is what `from_raw_parts`
            // asks of a zero-length slice too.
            let ptr = NonNull::from(cells.as_slice()).cast::<AtomicU8>();
            Cells {
                ptr,
                len,
                _owned: Some(cells),
            }
        }

        /// Cells in memory the store does not own.
        ///
        /// # Safety
        ///
        /// [`RamStore::from_host`](super::RamStore::from_host)'s contract:
        /// `ptr` is valid for reads and writes of `len` bytes for as long as
        /// the returned value lives, and not reached through a Rust reference
        /// meanwhile. A null `ptr` is accepted only with `len == 0`.
        pub(super) unsafe fn borrowed(ptr: *mut u8, len: usize) -> Cells {
            let ptr = match NonNull::new(ptr.cast::<AtomicU8>()) {
                Some(ptr) => ptr,
                None => {
                    assert!(len == 0, "a null host pointer with {len} bytes behind it");
                    NonNull::dangling()
                }
            };
            Cells {
                ptr,
                len,
                _owned: None,
            }
        }
    }

    impl Deref for Cells {
        type Target = [AtomicU8];

        #[inline(always)]
        fn deref(&self) -> &[AtomicU8] {
            // SAFETY: `ptr` is non-null and aligned (an `AtomicU8` has
            // alignment 1), and valid for `len` cells for as long as `self`
            // lives: the owned `Vec` is held in `self` and never resized, and
            // borrowed memory is `from_host`'s caller's promise. `AtomicU8`
            // has the layout of `u8` and every bit pattern is valid for it,
            // so any bytes there are a valid `[AtomicU8]`; the cells are
            // interior-mutable and only ever touched by atomic operations, so
            // a shared reference to them may coexist with other threads'
            // accesses. `len` bytes from one allocation, so the slice is no
            // larger than `isize::MAX`. Upheld by the constructors and by
            // `from_host`'s caller.
            unsafe { ::core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

/// [`Cells`](cells::Cells) without the `ram-host` feature: the vector itself,
/// no `unsafe`, and no way to borrow memory.
#[cfg(not(feature = "ram-host"))]
mod cells {
    use ::core::sync::atomic::AtomicU8;
    use alloc::vec::Vec;

    pub(super) struct Cells(Vec<AtomicU8>);

    impl Cells {
        pub(super) fn owned(cells: Vec<AtomicU8>) -> Cells {
            Cells(cells)
        }
    }

    impl ::core::ops::Deref for Cells {
        type Target = [AtomicU8];

        #[inline(always)]
        fn deref(&self) -> &[AtomicU8] {
            &self.0
        }
    }
}

/// Set one bit of a dirty word.
///
/// Out of line and cold: [`RamStore::mark_dirty`] tests before it sets, and
/// in the steady state the test is all that runs.
#[cold]
#[inline(never)]
fn set_dirty_bit(word: &AtomicU64, bit: u64) {
    word.fetch_or(1u64 << bit, Ordering::Relaxed);
}

/// Bytes in a machine word, the unit the bulk paths move.
const WORD: usize = ::core::mem::size_of::<usize>();

/// Whether every cell already holds `value`, with no early exit: a straight
/// loop, for the short ragged ends of a fill.
#[inline]
fn cells_hold(cells: &[AtomicU8], value: u8) -> bool {
    cells.iter().fold(true, |same, cell| {
        same & (cell.load(Ordering::Relaxed) == value)
    })
}

/// Whether every word already holds `word`, with no early exit.
///
/// Zero has its own loop because it is the case a reset is — and without the
/// comparison each word is one `or` from memory.
#[inline]
fn words_hold(words: &[AtomicUsize], word: usize) -> bool {
    if word == 0 {
        words
            .iter()
            .fold(0, |acc, w| acc | w.load(Ordering::Relaxed))
            == 0
    } else {
        words
            .iter()
            .fold(0, |acc, w| acc | (w.load(Ordering::Relaxed) ^ word))
            == 0
    }
}

/// Copy cells out to plain bytes of the same length, one relaxed load each.
#[inline]
fn copy_out_cells(cells: &[AtomicU8], dst: &mut [u8]) {
    for (b, cell) in dst.iter_mut().zip(cells) {
        *b = cell.load(Ordering::Relaxed);
    }
}

/// Copy plain bytes into cells of the same length, one relaxed store each.
#[inline]
fn copy_in_cells(cells: &[AtomicU8], src: &[u8]) {
    for (b, cell) in src.iter().zip(cells) {
        cell.store(*b, Ordering::Relaxed);
    }
}

/// Copy cells out to plain bytes of the same length, a machine word at a
/// time where the cells are whole words.
///
/// Memory holds the bytes in address order and so does `dst`, so a word goes
/// across in the host's own byte order and nothing is swapped on any host.
/// A transfer too short to hold a whole word, and the ragged ends of a longer
/// one, are the byte loop.
fn copy_out(cells: &[AtomicU8], dst: &mut [u8]) {
    if cells.len() < 2 * WORD {
        return copy_out_cells(cells, dst);
    }
    let (head, body, tail) = wide::words(cells);
    // The three parts of `cells` partition it, so the same lengths partition
    // `dst`; a `dst` of some other length is a caller's bug and gets the
    // byte loop's answer rather than a panic.
    let Some((dst_head, rest)) = dst.split_at_mut_checked(head.len()) else {
        return copy_out_cells(cells, dst);
    };
    let Some((dst_body, dst_tail)) = rest.split_at_mut_checked(body.len() * WORD) else {
        return copy_out_cells(cells, dst);
    };
    copy_out_cells(head, dst_head);
    for (w, out) in body.iter().zip(dst_body.as_chunks_mut::<WORD>().0) {
        *out = w.load(Ordering::Relaxed).to_ne_bytes();
    }
    copy_out_cells(tail, dst_tail);
}

/// Copy plain bytes into cells of the same length, a machine word at a time
/// where the cells are whole words — [`copy_out`] in the other direction.
fn copy_in(cells: &[AtomicU8], src: &[u8]) {
    if cells.len() < 2 * WORD {
        return copy_in_cells(cells, src);
    }
    let (head, body, tail) = wide::words(cells);
    let Some((src_head, rest)) = src.split_at_checked(head.len()) else {
        return copy_in_cells(cells, src);
    };
    let Some((src_body, src_tail)) = rest.split_at_checked(body.len() * WORD) else {
        return copy_in_cells(cells, src);
    };
    copy_in_cells(head, src_head);
    for (w, bytes) in body.iter().zip(src_body.as_chunks::<WORD>().0) {
        w.store(usize::from_ne_bytes(*bytes), Ordering::Relaxed);
    }
    copy_in_cells(tail, src_tail);
}

/// Set every cell to `value` a host page at a time, leaving a page that
/// already holds it unwritten — [`RamStore::fill`]'s contract, a byte at a
/// time, for the ends of a fill that are not whole words.
fn fill_cells(cells: &[AtomicU8], value: u8) {
    for chunk in cells.chunks(HOST_PAGE as usize) {
        if !cells_hold(chunk, value) {
            for cell in chunk {
                cell.store(value, Ordering::Relaxed);
            }
        }
    }
}

/// The same a machine word at a time.
fn fill_words(words: &[AtomicUsize], value: u8) {
    let word = usize::from_ne_bytes([value; WORD]);
    // Chunks are cut on host page boundaries rather than every so many words
    // from wherever the fill began, so that a page nobody has written is
    // never stored to on account of its neighbour.
    let page = HOST_PAGE as usize;
    let lead = (words.as_ptr() as usize).wrapping_neg() % page / WORD;
    let (first, rest) = words.split_at(lead.min(words.len()));
    for chunk in ::core::iter::once(first).chain(rest.chunks(page / WORD)) {
        if !words_hold(chunk, word) {
            for w in chunk {
                w.store(word, Ordering::Relaxed);
            }
        }
    }
}

/// `N` cells, assembled least-significant byte first, one relaxed load each.
///
/// `N` is a constant at every call site — one per [`Width`] — so the loop is
/// unrolled and each shift is an immediate. This is the path for an access
/// that is not naturally aligned, and the whole path at one byte.
#[inline(always)]
fn le_cells<const N: usize>(chunk: &[AtomicU8; N]) -> u64 {
    let mut v = 0u64;
    for (i, cell) in chunk.iter().enumerate() {
        v |= u64::from(cell.load(Ordering::Relaxed)) << (8 * i);
    }
    v
}

/// The first two cells, least-significant byte first: one host load where
/// they are naturally aligned, two byte loads where they are not.
///
/// `None` when the slice is shorter than the value, which is a caller that
/// did not bound-check; the callers here have, and the check is what makes
/// that provable rather than asserted.
#[inline(always)]
fn load_u16(cells: &[AtomicU8]) -> Option<u64> {
    let chunk: &[AtomicU8; 2] = cells.first_chunk()?;
    Some(match wide::u16(chunk) {
        // `from_le`: memory holds the bytes in address order, so the host's
        // reading of them is the little-endian value on a little-endian host
        // and its byte-swap on a big-endian one.
        Some(w) => u64::from(u16::from_le(w.load(Ordering::Relaxed))),
        None => le_cells(chunk),
    })
}

/// The first four cells, as [`load_u16`].
#[inline(always)]
fn load_u32(cells: &[AtomicU8]) -> Option<u64> {
    let chunk: &[AtomicU8; 4] = cells.first_chunk()?;
    Some(match wide::u32(chunk) {
        Some(w) => u64::from(u32::from_le(w.load(Ordering::Relaxed))),
        None => le_cells(chunk),
    })
}

/// The first eight cells, as [`load_u16`].
///
/// One host load only where the host has a 64-bit one. A 32-bit host's
/// `AtomicU64` is a `cmpxchg8b` loop or a lock table, either of which is
/// dearer than what it would replace, so there the value is two four-byte
/// halves — each of them one load where it is aligned.
#[inline(always)]
fn load_u64(cells: &[AtomicU8]) -> Option<u64> {
    let chunk: &[AtomicU8; 8] = cells.first_chunk()?;
    #[cfg(any(target_pointer_width = "64", target_arch = "wasm32"))]
    {
        Some(match wide::u64(chunk) {
            Some(w) => u64::from_le(w.load(Ordering::Relaxed)),
            None => le_cells(chunk),
        })
    }
    #[cfg(not(any(target_pointer_width = "64", target_arch = "wasm32")))]
    {
        let (lo, hi) = chunk.split_at(4);
        Some(load_u32(lo)? | (load_u32(hi)? << 32))
    }
}

/// Store the low `N` bytes of `raw` into `N` cells, least-significant byte
/// first, one relaxed store each — [`le_cells`] in the other direction,
/// unrolled for the same reason and taken in the same cases.
#[inline(always)]
fn put_le_cells<const N: usize>(chunk: &[AtomicU8; N], raw: u64) {
    for (i, cell) in chunk.iter().enumerate() {
        cell.store((raw >> (8 * i)) as u8, Ordering::Relaxed);
    }
}

/// Store the low two bytes of `raw` into the first two cells,
/// least-significant byte first: one host store where they are naturally
/// aligned — which no observer can see half of — and two byte stores where
/// they are not. `None`, with nothing stored, when the slice is shorter than
/// the value.
#[inline(always)]
fn store_u16(cells: &[AtomicU8], raw: u64) -> Option<()> {
    let chunk: &[AtomicU8; 2] = cells.first_chunk()?;
    match wide::u16(chunk) {
        Some(w) => w.store((raw as u16).to_le(), Ordering::Relaxed),
        None => put_le_cells(chunk, raw),
    }
    Some(())
}

/// The low four bytes of `raw` into the first four cells, as [`store_u16`].
#[inline(always)]
fn store_u32(cells: &[AtomicU8], raw: u64) -> Option<()> {
    let chunk: &[AtomicU8; 4] = cells.first_chunk()?;
    match wide::u32(chunk) {
        Some(w) => w.store((raw as u32).to_le(), Ordering::Relaxed),
        None => put_le_cells(chunk, raw),
    }
    Some(())
}

/// All of `raw` into the first eight cells, as [`store_u16`] — in two
/// four-byte halves on a host with no 64-bit store, for the reason
/// [`load_u64`] gives, so an eight-byte guest store can be seen in halves
/// there and nowhere else.
#[inline(always)]
fn store_u64(cells: &[AtomicU8], raw: u64) -> Option<()> {
    let chunk: &[AtomicU8; 8] = cells.first_chunk()?;
    #[cfg(any(target_pointer_width = "64", target_arch = "wasm32"))]
    {
        match wide::u64(chunk) {
            Some(w) => w.store(raw.to_le(), Ordering::Relaxed),
            None => put_le_cells(chunk, raw),
        }
        Some(())
    }
    #[cfg(not(any(target_pointer_width = "64", target_arch = "wasm32")))]
    {
        let (lo, hi) = chunk.split_at(4);
        store_u32(lo, raw)?;
        store_u32(hi, raw >> 32)
    }
}

/// The same for a plain byte slice, which may be read in one host load.
#[inline(always)]
fn le_bytes<const N: usize>(bytes: &[u8]) -> Option<u64> {
    let chunk: &[u8; N] = bytes.first_chunk()?;
    let mut v = 0u64;
    for (i, b) in chunk.iter().enumerate() {
        v |= u64::from(*b) << (8 * i);
    }
    Some(v)
}

/// Put a value assembled least-significant byte first into `endian` order.
///
/// A big-endian region wants the byte at the lowest address to be the *most*
/// significant one, which for a value narrower than 64 bits is a swap and a
/// shift back down.
#[inline]
const fn order(raw: u64, width: Width, endian: Endian) -> u64 {
    match endian {
        Endian::Little => raw,
        Endian::Big => raw.swap_bytes() >> (64 - width.bits()),
    }
}

/// Writable guest memory, addressed by byte offset and shareable across
/// threads.
///
/// Carries its own dirty-page bitmap, because the write path is the only place
/// dirty state can be recorded: host signals are forbidden (wasm has none), so
/// there is no way to trap a write after the fact (`ROADMAP.md` §4.1).
pub struct RamStore {
    /// `len` bytes of guest RAM, preceded by `base` bytes of alignment slack
    /// and followed by nothing: `cells.len() == base + len`, which
    /// [`tail`](RamStore::tail) relies on to refuse an access past the end.
    ///
    /// Never resized after construction — a hypervisor holds
    /// [`host_addr`](RamStore::host_addr) until its memory slot is removed, so
    /// a reallocation would hand the guest a window onto whatever the
    /// allocator did next. Every method takes `&self`, which is what makes
    /// that unrepresentable rather than merely intended.
    ///
    /// Or, for `from_host`, memory the store does not
    /// own, with `base` zero: the same `[AtomicU8]` either way.
    cells: cells::Cells,
    /// Index of guest byte zero: chosen so `cells.as_ptr() + base` is
    /// [`HOST_PAGE`] aligned.
    base: usize,
    dirty: Vec<AtomicU64>,
    page_bits: u32,
    len: u64,
    /// `len.div_ceil(1 << page_bits)`, kept rather than recomputed.
    ///
    /// [`mark_dirty`](RamStore::mark_dirty) needs it to bound its loop and runs
    /// on every store in the machine, and the divisor is a shift the compiler
    /// cannot see is a power of two: it got the rounding right without a
    /// `div`, but spent eight instructions of `cmp`/`sbb`/`cmp`/`adc` doing
    /// it. Computed once in [`with_page_bits`](RamStore::with_page_bits),
    /// which had it already.
    pages: u64,
    /// Even between paired stores and odd while two halves are being
    /// committed. Per backing store so cached spans and aliases agree.
    pair_sequence: AtomicU64,
}

/// `n` zeroed atomics, or `None` if the allocator will not hand them over.
///
/// Two things the obvious `resize_with(n, || Atomic::new(0))` got wrong.
///
/// **It could not fail.** A length the allocator refuses was an *abort* —
/// `memory allocation of 1099511631871 bytes failed` and a core dump, from one
/// digit too many in a machine file. So the request is put to the allocator
/// first, fallibly, as a reservation that touches no page and is given
/// straight back. The window between that and the allocation below is a race
/// against the rest of this process, not against whoever chose `n`; closing
/// it needs `alloc_zeroed` called by hand, which is an `unsafe` of a different
/// kind from the reborrow in `wide` — an allocation and a deallocation to get
/// right — and one this file has so far done without.
///
/// **It wrote every byte.** A gigabyte of guest RAM was a gigabyte of resident
/// host memory before the guest had run an instruction, and a board that maps
/// far more than it touches paid for all of it. `vec![0; n]` asks the
/// allocator for *zeroed* memory instead, which for anything large is fresh
/// pages from the kernel that cost nothing until they are written. The `map`
/// that follows turns integers into atomics of the same layout in the same
/// allocation — `Vec`'s in-place `collect` — and storing back the value just
/// loaded is a loop the optimiser deletes. If either of those ever stops
/// being true the result is the old cost, never a wrong answer: the contents
/// are zero either way.
fn zeroed<T: Clone + Default, A>(n: usize, wrap: fn(T) -> A) -> Option<Vec<A>> {
    let mut probe: Vec<T> = Vec::new();
    probe.try_reserve_exact(n).ok()?;
    drop(probe);
    Some(alloc::vec![T::default(); n].into_iter().map(wrap).collect())
}

impl fmt::Debug for RamStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RamStore")
            .field("len", &self.len)
            .field("page_size", &self.page_size())
            .field("host_addr", &format_args!("{:#x}", self.host_addr()))
            .finish_non_exhaustive()
    }
}

impl RamStore {
    /// Allocate `len` zeroed bytes with the default dirty-page granularity.
    ///
    /// For a length the *program* chose — a console's work RAM, a test's
    /// scratch page. A length that came from a property, a file or a guest
    /// register goes through [`try_new`](RamStore::try_new) instead, which
    /// answers a number the host cannot back with an error.
    ///
    /// # Panics
    ///
    /// If this host cannot allocate `len` bytes — a 4 GiB guest cannot be
    /// backed by a 32-bit host allocation, and pretending otherwise only moves
    /// the failure somewhere less obvious.
    #[must_use]
    pub fn new(len: u64) -> Self {
        Self::with_page_bits(len, DEFAULT_PAGE_BITS)
    }

    /// Allocate `len` zeroed bytes with the default dirty-page granularity, or
    /// say that this host cannot.
    ///
    /// # Errors
    ///
    /// [`Error::Property`] if `len` does not fit this host's address space or
    /// its allocator refuses the request. The sentence names the length and
    /// not a property, because the store does not know which one it came
    /// from; a caller that does can prefix it.
    pub fn try_new(len: u64) -> Result<Self> {
        Self::try_with_page_bits(len, DEFAULT_PAGE_BITS)
    }

    /// Allocate `len` zeroed bytes, tracking dirtiness at `1 << page_bits`
    /// granularity.
    ///
    /// # Panics
    ///
    /// If this host cannot allocate `len` bytes, or `page_bits` is 0 or >= 64.
    #[must_use]
    pub fn with_page_bits(len: u64, page_bits: u32) -> Self {
        match Self::try_with_page_bits(len, page_bits) {
            Ok(store) => store,
            Err(e) => panic!("{e}"),
        }
    }

    /// Allocate `len` zeroed bytes, tracking dirtiness at `1 << page_bits`
    /// granularity, or say that this host cannot.
    ///
    /// # Errors
    ///
    /// As [`try_new`](RamStore::try_new).
    ///
    /// # Panics
    ///
    /// If `page_bits` is 0 or >= 64, which is a caller's constant rather than
    /// anybody's input.
    pub fn try_with_page_bits(len: u64, page_bits: u32) -> Result<Self> {
        assert!(page_bits > 0 && page_bits < 64, "implausible page size");
        let refused = || {
            Error::Property(format!(
                "this host cannot allocate {len} bytes ({len:#x}) of guest memory"
            ))
        };
        let pages = len.div_ceil(1u64 << page_bits);
        // The slack that buys a page-aligned `host_addr`. A zero-length store
        // has no bytes to align, and allocating a page for it to say so would
        // be worse than admitting it has no address.
        let pad = if len == 0 { 0 } else { HOST_PAGE as usize - 1 };
        // `checked_add`: `len` is very often a number somebody typed, and
        // `u64::MAX` is one they can type.
        let total = usize::try_from(len)
            .ok()
            .and_then(|n| n.checked_add(pad))
            .ok_or_else(refused)?;
        let words = usize::try_from(pages.div_ceil(64)).map_err(|_| refused())?;
        let mut cells = zeroed(total, AtomicU8::new).ok_or_else(refused)?;
        let dirty = zeroed(words, AtomicU64::new).ok_or_else(refused)?;
        let base = if len == 0 {
            0
        } else {
            align_gap(cells.as_ptr() as usize)
        };
        // Drop the slack *after* the last guest byte from the vector's length
        // (never from its allocation: `truncate` does not reallocate, and the
        // cells have no destructor). The vector then ends exactly where guest
        // RAM does, which is what lets `tail` bound a value access with the
        // slice's own length instead of checking it twice.
        cells.truncate(base + (total - pad));
        Ok(RamStore {
            cells: cells::Cells::owned(cells),
            base,
            dirty,
            page_bits,
            len,
            pages,
            pair_sequence: AtomicU64::new(0),
        })
    }

    /// Guest RAM in `len` bytes of host memory at `ptr`, which the store
    /// neither owns nor frees.
    ///
    /// For an embedder that keeps its own memory pool and wants it mapped
    /// into an address space as RAM — with every core's direct-store fast
    /// path, the access cache, the inlined JIT stores and the RAM
    /// compare-exchange — rather than as an I/O region, which costs a virtual
    /// call and a copy per access. Everything else about the store is as for
    /// one [`new`](RamStore::new) allocates, with three differences:
    ///
    /// * **No dirty tracking.** The dirty bitmap is empty:
    ///   [`is_page_dirty`](RamStore::is_page_dirty) is always `false` and
    ///   [`for_each_dirty_page`](RamStore::for_each_dirty_page) visits
    ///   nothing, and [`page_count`](RamStore::page_count) is zero. The embedder writes this memory behind the store's back,
    ///   so a log of the store's own writes would be a partial answer
    ///   presented as a whole one.
    /// * **No snapshot.** A machine snapshot holds RAM through the `ram`
    ///   object (`machine::builtin::Ram`), which always allocates its own
    ///   store; a host-backed store is mapped by the embedder outside the
    ///   device tree, so no `save` ever reads it and no `load` ever writes
    ///   it. Its contents are the embedder's to keep, alongside whatever
    ///   else in the pool they belong with.
    /// * **[`host_addr`](RamStore::host_addr) is `ptr`**, aligned however
    ///   the embedder aligned it, rather than [`HOST_PAGE`] aligned. A
    ///   hypervisor memory slot needs page alignment, so give it a pool that
    ///   has it.
    ///
    /// # Safety
    ///
    /// For as long as the returned store — and every `Arc` and region that
    /// holds it — is alive:
    ///
    /// * `ptr` is valid for reads and writes of `len` bytes, and those bytes
    ///   are not freed, unmapped or remapped. `ptr` may be null only when
    ///   `len` is zero.
    /// * No Rust reference (`&[u8]`, `&mut [u8]`, or one to any type
    ///   overlapping them) to those bytes is alive. The store reaches them
    ///   as `AtomicU8` cells — wider atomics where aligned — from any number
    ///   of host threads; the embedder's own accesses are plain memory
    ///   racing with them, which the store promises nothing about. Use
    ///   atomic, `read_volatile` or raw-pointer accesses, and the bytes you
    ///   see are each old or new, as for any other observer of guest RAM.
    ///
    /// # Panics
    ///
    /// If `len` does not fit this host's address space, or `ptr` is null
    /// with a non-zero `len`.
    #[cfg(feature = "ram-host")]
    #[allow(unsafe_code)]
    #[must_use]
    pub unsafe fn from_host(ptr: *mut u8, len: u64) -> RamStore {
        let n = usize::try_from(len)
            .ok()
            .filter(|&n| isize::try_from(n).is_ok())
            .unwrap_or_else(|| panic!("{len} bytes ({len:#x}) of host memory cannot exist here"));
        RamStore {
            // SAFETY: the caller's, forwarded: `Cells::borrowed` asks exactly
            // what this function's `# Safety` section requires.
            cells: unsafe { cells::Cells::borrowed(ptr, n) },
            base: 0,
            dirty: Vec::new(),
            page_bits: DEFAULT_PAGE_BITS,
            len,
            // No page is tracked, so `page_count` says so and `mark_dirty`
            // stops at its first test.
            pages: 0,
            pair_sequence: AtomicU64::new(0),
        }
    }

    /// The host address of guest byte zero, as an integer.
    ///
    /// [`HOST_PAGE`] aligned, and stable for the life of the store — which
    /// together are exactly the contract a hypervisor's memory-slot call makes
    /// of a `userspace_addr`. Meaningless for a zero-length store, which has
    /// no bytes to point at.
    ///
    /// **A `u64`, not a pointer and not a slice**, and that is the whole
    /// design: this hands out a *fact about the allocation*, not a way to
    /// alias it. Reading these bytes from Rust still goes through the
    /// byte-offset accessors below; the only consumer that dereferences the
    /// address is a kernel that was handed it, in one of `ROADMAP.md` §0's
    /// sanctioned subsystems. On a target with no hypervisor the value is a
    /// linear-memory offset and nothing asks for it.
    #[inline]
    #[must_use]
    pub fn host_addr(&self) -> u64 {
        (self.cells.as_ptr() as usize + self.base) as u64
    }

    /// Size in bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the store is zero-sized.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Dirty-tracking granularity in bytes.
    #[inline]
    #[must_use]
    pub fn page_size(&self) -> u64 {
        1u64 << self.page_bits
    }

    /// Number of dirty-tracked pages.
    #[inline]
    #[must_use]
    pub fn page_count(&self) -> u64 {
        self.pages
    }

    #[inline]
    fn range(&self, offset: u64, len: u64) -> MemResult<usize> {
        let end = offset.checked_add(len).ok_or(BusError::BadAccess)?;
        if end > self.len {
            return Err(BusError::BadAccess);
        }
        // `self.len` fits in a usize by construction, so `offset` does too.
        let at = usize::try_from(offset).map_err(|_| BusError::BadAccess)?;
        Ok(self.base + at)
    }

    /// The cells from guest byte `offset` to the end of the store.
    ///
    /// The bound of a value access, made once. [`range`](RamStore::range)
    /// proves `offset + n <= len` and the slicing that follows then proves it
    /// again against the vector, because the compiler cannot see that the two
    /// lengths are the same number. Here only the *start* is checked against
    /// `len` — which also keeps `base + offset` from wrapping — and the
    /// caller's `first_chunk::<N>()` is the one test of the end: the vector
    /// stops at the last guest byte, so a chunk that fits is a chunk inside
    /// the store and one that does not is [`BusError::BadAccess`].
    #[inline(always)]
    fn tail(&self, offset: u64) -> MemResult<&[AtomicU8]> {
        if offset > self.len {
            return Err(BusError::BadAccess);
        }
        // `self.len` fits in a usize by construction, so `offset` does too.
        let at = usize::try_from(offset).map_err(|_| BusError::BadAccess)?;
        self.cells.get(self.base + at..).ok_or(BusError::BadAccess)
    }

    /// A paired store changes the sequence before and after writing its
    /// two elements. The cells themselves are atomic. The acquire fence
    /// pairs with the writer's release fence through any cell whose new
    /// value we read, so validation cannot miss the odd publication.
    #[inline(always)]
    fn read_consistent<T>(&self, mut read: impl FnMut() -> T) -> T {
        loop {
            let before = self.pair_sequence.load(Ordering::Acquire);
            if before & 1 == 0 {
                let value = read();
                ::core::sync::atomic::fence(Ordering::Acquire);
                if self.pair_sequence.load(Ordering::Relaxed) == before {
                    return value;
                }
            }
            ::core::hint::spin_loop();
        }
    }

    /// The exclusive monitor serializes notifying writers. Keep the two
    /// direct RAM writes indivisible to readers, including cached readers
    /// that do not go through the monitor. Never call a device under this
    /// guard. A competing pair on an alias through another space may fail
    /// spuriously, as any store-exclusive may.
    pub(super) fn store_exclusive_pair(
        &self,
        offset: u64,
        width: Width,
        endian: Endian,
        expected: [u64; 2],
        new: [u64; 2],
    ) -> MemResult<bool> {
        let bytes = width.bytes();
        self.range(offset, 2 * bytes)?;
        let seq = self.pair_sequence.load(Ordering::Relaxed);
        if seq & 1 != 0
            || self
                .pair_sequence
                .compare_exchange(
                    seq,
                    seq.wrapping_add(1),
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            return Ok(false);
        }
        ::core::sync::atomic::fence(Ordering::Release);
        let result = (|| {
            if self.read_raw(offset, width, endian)? != expected[0]
                || self.read_raw(offset + bytes, width, endian)? != expected[1]
            {
                return Ok(false);
            }
            // A pair of words fits one 64-bit host compare-exchange on
            // wide RAM. A concurrent scalar doubleword load sees one
            // complete pair even on the first transition to paired RAM.
            if width == Width::U32 {
                let pack = |[a, b]: [u64; 2]| {
                    let (lo, hi) = match endian {
                        Endian::Little => (a, b),
                        Endian::Big => (b, a),
                    };
                    (lo & 0xffff_ffff) | (hi << 32)
                };
                let prior = pack(expected);
                if let Some(old) = self.update_value(offset, Width::U64, endian, |cur| {
                    if cur == prior { pack(new) } else { cur }
                })? {
                    return Ok(old == prior);
                }
            }
            self.write_value(offset, width, new[0], endian)?;
            self.write_value(offset + bytes, width, new[1], endian)?;
            Ok(true)
        })();
        self.pair_sequence
            .store(seq.wrapping_add(2), Ordering::Release);
        result
    }

    /// Copy `dst.len()` bytes from `offset` into `dst`.
    ///
    /// Never has a side effect, so [`MemAttrs::debug`](super::MemAttrs::debug)
    /// needs no special case here.
    #[inline]
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> MemResult {
        if dst.len() <= 16 {
            self.read_consistent(|| self.read_slice(offset, dst))
        } else {
            self.read_slice(offset, dst)
        }
    }

    fn read_slice(&self, offset: u64, dst: &mut [u8]) -> MemResult {
        let base = self.range(offset, dst.len() as u64)?;
        // Sliced once, rather than indexed per byte: the indexed form
        // re-checked the bound on every iteration, though `range` has already
        // proved the whole span is inside the allocation. It is the bulk path
        // that pays for that — a 16 KiB DMA transfer through
        // `AddressSpace::write_bytes` was 32 872 host instructions and 11 363
        // once sliced — and every value access goes through `read_value`
        // below. `copy_out` then moves the whole words of it as words.
        let cells = self
            .cells
            .get(base..base + dst.len())
            .ok_or(BusError::BadAccess)?;
        // A value-sized transfer is a value access that arrived as bytes — a
        // master that reads through the span loop rather than `read_value` —
        // and takes the same one host load where it is aligned.
        let raw = match dst.len() {
            2 => load_u16(cells),
            4 => load_u32(cells),
            8 => load_u64(cells),
            _ => None,
        };
        if let Some(raw) = raw {
            let bytes = raw.to_le_bytes();
            for (b, v) in dst.iter_mut().zip(bytes) {
                *b = v;
            }
            return Ok(());
        }
        copy_out(cells, dst);
        Ok(())
    }

    /// Copy `src` into the store at `offset`, marking the pages it touches
    /// dirty.
    #[inline]
    pub fn write_at(&self, offset: u64, src: &[u8]) -> MemResult {
        let base = self.range(offset, src.len() as u64)?;
        let cells = self
            .cells
            .get(base..base + src.len())
            .ok_or(BusError::BadAccess)?;
        // A value-sized transfer is a guest store that arrived as bytes, and
        // owes the same single-copy atomicity `write_value` gives one: one
        // host store where it is aligned.
        let stored = match src.len() {
            2 => le_bytes::<2>(src).and_then(|raw| store_u16(cells, raw)),
            4 => le_bytes::<4>(src).and_then(|raw| store_u32(cells, raw)),
            8 => le_bytes::<8>(src).and_then(|raw| store_u64(cells, raw)),
            _ => None,
        };
        if stored.is_none() {
            copy_in(cells, src);
        }
        self.mark_dirty(offset, src.len() as u64);
        Ok(())
    }

    /// Read one byte.
    #[inline]
    pub fn read_u8(&self, offset: u64) -> MemResult<u8> {
        let cell = self.tail(offset)?.first().ok_or(BusError::BadAccess)?;
        if self.pair_sequence.load(Ordering::Relaxed) == 0 {
            return Ok(cell.load(Ordering::Relaxed));
        }
        Ok(self.read_consistent(|| cell.load(Ordering::Relaxed)))
    }

    /// Write one byte, marking its page dirty.
    #[inline]
    pub fn write_u8(&self, offset: u64, value: u8) -> MemResult {
        let cell = self.tail(offset)?.first().ok_or(BusError::BadAccess)?;
        cell.store(value, Ordering::Relaxed);
        self.mark_stored(offset, 1);
        Ok(())
    }

    /// Read `width` bytes at `offset` in `endian` order, as a value.
    ///
    /// The mirror of [`write_value`](RamStore::write_value), and it exists for
    /// the same reason: nobody wanted the buffer. `read_at` into a stack array
    /// followed by [`Endian::load`] is a store-to-load round trip on the
    /// hottest path in the emulator, and it is the *worse* half of the pair,
    /// because `Endian::load` takes a **runtime** length. That makes its shift
    /// amount a variable — `shl %cl` per byte, from a count computed in the
    /// loop — where a width known at this call is an immediate.
    ///
    /// With `ram-wide` a naturally aligned value is one host load at a
    /// supported width. Eight bytes on a 32-bit host other than wasm32
    /// use two four-byte loads. The fallback assembles the value from bytes.
    #[inline(always)]
    pub fn read_value(&self, offset: u64, width: Width, endian: Endian) -> MemResult<u64> {
        // Zero is the initial state. Keep the common case (no guest
        // has ever issued a pair to this RAM) out of the retry loop.
        if self.pair_sequence.load(Ordering::Relaxed) == 0 {
            return self.read_raw(offset, width, endian);
        }
        self.read_paired(offset, width, endian)
    }

    fn read_paired(&self, offset: u64, width: Width, endian: Endian) -> MemResult<u64> {
        self.read_consistent(|| self.read_raw(offset, width, endian))
    }

    #[inline(always)]
    fn read_raw(&self, offset: u64, width: Width, endian: Endian) -> MemResult<u64> {
        let cells = self.tail(offset)?;
        // One arm per width, so each is a constant trip count and every shift
        // below is an immediate.
        let raw = match width {
            Width::U8 => cells.first_chunk::<1>().map(le_cells),
            Width::U16 => load_u16(cells),
            Width::U32 => load_u32(cells),
            Width::U64 => load_u64(cells),
        }
        .ok_or(BusError::BadAccess)?;
        Ok(order(raw, width, endian))
    }

    /// Write the low `width` bytes of `value` at `offset` in `endian` order,
    /// marking the pages they touch dirty.
    ///
    /// The value-typed store, and the reason it exists rather than being
    /// spelled `write_at(off, &buf)` at every call site: the bytes are shifted
    /// out of the register that already holds them. The byte-slice form makes a
    /// caller stage the value in a stack buffer and this loop read it straight
    /// back, which is a store-to-load round trip on the hottest path in the
    /// emulator and buys nothing — nobody wanted the buffer, it was only ever
    /// the shape the API had.
    ///
    /// # `inline(always)`, on this and on [`read_value`](RamStore::read_value)
    ///
    /// `CLAUDE.md` allows `#[inline]` on a hot-path accessor and nothing
    /// stronger, so the stronger form owes a reason. There are **two** call
    /// sites for each of these — the flat leaf and the software TLB — and with
    /// a plain `#[inline]` LLVM declines both rather than duplicating the byte
    /// loop, exactly the way a second call site once stopped
    /// `FlatLeaf::write_value` being inlined into `FlatEntry::write_value`.
    /// Measured on a four-byte `AddressSpace::write` into a `Region::ram`:
    /// 256 host instructions with one call site, **277** when the TLB became a
    /// second, and 255 with this attribute and both. The read is the same
    /// shape, 190 against 198.
    ///
    /// # One arm per width
    ///
    /// The mirror of [`read_value`](RamStore::read_value)'s `match`, and it
    /// was missing here for exactly as long as it took someone to measure the
    /// store alone. The loop this replaces ran a *runtime* trip count and
    /// chose its byte per iteration by comparing `endian`, so a four-byte
    /// store was four trips round a loop with a branch and a variable shift
    /// in it. Putting the value into address order once (`order` is its own
    /// inverse on the low `width` bytes) and unrolling per width makes it four
    /// stores at immediate shifts.
    ///
    /// # One store where it is aligned
    ///
    /// With `ram-wide` a naturally aligned value is one host store at the
    /// same widths as [`RamStore::read_value`]. The byte fallback stores
    /// each byte independently, lowest address first.
    #[inline(always)]
    pub fn write_value(&self, offset: u64, width: Width, value: u64, endian: Endian) -> MemResult {
        let bytes = width.bytes();
        let cells = self.tail(offset)?;
        let raw = order(value, width, endian);
        match width {
            Width::U8 => cells
                .first_chunk::<1>()
                .map(|chunk| put_le_cells(chunk, raw)),
            Width::U16 => store_u16(cells, raw),
            Width::U32 => store_u32(cells, raw),
            Width::U64 => store_u64(cells, raw),
        }
        .ok_or(BusError::BadAccess)?;
        self.mark_stored(offset, bytes);
        Ok(())
    }

    /// Replace the naturally aligned `width`-byte value at `offset`, in
    /// `endian` order, with `f` of it, as **one host atomic
    /// read-modify-write**, marking the page dirty; returns the old value.
    ///
    /// What an atomic memory operation needs and a bus lock cannot give it:
    /// the lock excludes other locked instructions, not another processor's
    /// plain store, and a plain store landing between an AMO's read and its
    /// write is lost — a spinlock released by `sw zero` while the other core
    /// is in the middle of an `AMOSWAP` on it stays taken for ever. A host
    /// compare-exchange on the word itself orders the two.
    ///
    /// `Ok(None)` where this store cannot make it one host operation: a
    /// value wider than a byte that is not naturally aligned in the host's
    /// memory, an eight-byte value on a 32-bit host other than wasm32, or
    /// any multi-byte value without `ram-wide`. In those cases `f` is never
    /// called. Otherwise it may run more than once and must tolerate retries.
    ///
    /// # Errors
    ///
    /// [`BusError::BadAccess`] past the end of the store.
    pub fn update_value(
        &self,
        offset: u64,
        width: Width,
        endian: Endian,
        mut f: impl FnMut(u64) -> u64,
    ) -> MemResult<Option<u64>> {
        let cells = self.tail(offset)?;
        // One compare-exchange loop per width, on the cells seen as one host
        // atomic of that width. The value is put into the guest's byte order
        // and back on each trip (`order` is its own inverse), so `f` sees and
        // returns values exactly as `read_value` and `write_value` do.
        macro_rules! rmw {
            ($w:expr, $t:ty) => {{
                let w = $w;
                let mut raw = w.load(Ordering::SeqCst);
                loop {
                    let value = order(u64::from(<$t>::from_le(raw)), width, endian);
                    let next = (order(f(value), width, endian) as $t).to_le();
                    match w.compare_exchange_weak(raw, next, Ordering::SeqCst, Ordering::SeqCst) {
                        Ok(_) => break,
                        Err(now) => raw = now,
                    }
                }
                order(u64::from(<$t>::from_le(raw)), width, endian)
            }};
        }
        let old = match width {
            // A byte is one cell, and so one host atomic in every build.
            Width::U8 => rmw!(cells.first().ok_or(BusError::BadAccess)?, u8),
            Width::U16 => {
                let chunk: &[AtomicU8; 2] = cells.first_chunk().ok_or(BusError::BadAccess)?;
                let Some(w) = wide::u16(chunk) else {
                    return Ok(None);
                };
                rmw!(w, u16)
            }
            Width::U32 => {
                let chunk: &[AtomicU8; 4] = cells.first_chunk().ok_or(BusError::BadAccess)?;
                let Some(w) = wide::u32(chunk) else {
                    return Ok(None);
                };
                rmw!(w, u32)
            }
            #[cfg(any(target_pointer_width = "64", target_arch = "wasm32"))]
            Width::U64 => {
                let chunk: &[AtomicU8; 8] = cells.first_chunk().ok_or(BusError::BadAccess)?;
                let Some(w) = wide::u64(chunk) else {
                    return Ok(None);
                };
                rmw!(w, u64)
            }
            #[cfg(not(any(target_pointer_width = "64", target_arch = "wasm32")))]
            Width::U64 => {
                // Only an in-bounds update can fall back to two word accesses.
                cells.first_chunk::<8>().ok_or(BusError::BadAccess)?;
                return Ok(None);
            }
        };
        self.mark_stored(offset, width.bytes());
        Ok(Some(old))
    }

    /// Set `len` bytes at `offset` to `value`, marking them dirty.
    ///
    /// A stretch that already holds `value` is **read and left alone**. The
    /// result is the same bytes and the same dirty bits; what differs is what
    /// the host pays. The commonest fill in the tree is a board's power-on
    /// reset zeroing RAM that was allocated zeroed a moment earlier, and
    /// storing those zeroes made the kernel back every page of it: a gigabyte
    /// of guest RAM was a gigabyte resident before the first instruction. A
    /// load of a page nobody has written costs no memory at all.
    ///
    /// Compared a host page at a time, and without an early exit inside the
    /// page, so the comparison is a straight loop. A concurrent writer changes
    /// nothing about the contract: a store that lands between the compare and
    /// the (skipped) fill is a store that landed after the fill.
    ///
    /// # A machine word at a time
    ///
    /// Atomic loads are not something a compiler widens, so "a straight loop"
    /// was still a load, a compare and an `and` per **byte** — 4.8 host
    /// instructions a byte to find that a page was already clear, 6.1 to
    /// clear it. The whole words of the range are compared and stored as
    /// words (`wide::words`), which is 0.31 a byte to find zeroes, 0.48 to
    /// find any other value and 0.66 to write one; the few bytes before the
    /// first word boundary and after the last keep the byte loop. Sixty-four
    /// megabytes that already hold the value went from 10.7 ms to 1.9, and
    /// what is left of a reset's fill over fresh memory is the kernel mapping
    /// its zero page, not this loop. The bytes and the dirty bits that result
    /// are the ones the byte loop left, and the pages left unwritten are the
    /// same pages or more: chunks are cut on host page boundaries now, rather
    /// than every 4 KiB from wherever the fill happened to start.
    pub fn fill(&self, offset: u64, len: u64, value: u8) -> MemResult {
        let base = self.range(offset, len)?;
        let n = usize::try_from(len).map_err(|_| BusError::BadAccess)?;
        let cells = self.cells.get(base..base + n).ok_or(BusError::BadAccess)?;
        let (head, body, tail) = wide::words(cells);
        fill_cells(head, value);
        fill_words(body, value);
        fill_cells(tail, value);
        self.mark_dirty(offset, len);
        Ok(())
    }

    /// Set `len` bytes at `offset` from a function of the store's own
    /// 8-byte-aligned words, marking them dirty.
    ///
    /// Byte `o` of the store takes byte `o % 8`, least significant first, of
    /// `word(o / 8)` — so the content is a function of the *offset* alone and
    /// not of where the fill started, how long it was, or how the host
    /// allocation happens to be aligned. `word` is called once per word the
    /// range touches, in ascending order; a word the range only partly covers
    /// contributes just the bytes inside it.
    ///
    /// The fill for content that is not one repeated byte — a RAM's power-on
    /// pattern (`core::rand::draw`) is the case it was written for. A whole
    /// word is one host store where the store's word is host-aligned, which
    /// it is wherever `ram-wide` is on (guest byte zero is host-page aligned),
    /// and eight byte stores where it is not. Unlike [`fill`](RamStore::fill)
    /// nothing is compared first: content that varies word to word is
    /// written, and every page it covers becomes resident.
    pub fn fill_with(&self, offset: u64, len: u64, mut word: impl FnMut(u64) -> u64) -> MemResult {
        let base = self.range(offset, len)?;
        let n = usize::try_from(len).map_err(|_| BusError::BadAccess)?;
        let mut cells = self.cells.get(base..base + n).ok_or(BusError::BadAccess)?;
        let mut at = offset;
        while !cells.is_empty() {
            let skip = (at % 8) as usize;
            let take = (8 - skip).min(cells.len());
            let (now, later) = cells.split_at(take);
            let raw = word(at / 8);
            if take != 8 || store_u64(now, raw).is_none() {
                for (i, cell) in now.iter().enumerate() {
                    cell.store((raw >> (8 * (skip + i))) as u8, Ordering::Relaxed);
                }
            }
            cells = later;
            at += take as u64;
        }
        self.mark_dirty(offset, len);
        Ok(())
    }

    /// Mark the pages covering `[offset, offset + len)` dirty.
    ///
    /// Public because a device that writes its own backing store through some
    /// other path (a framebuffer blit, a DMA engine) still owes the dirty bit.
    ///
    /// # Why this tests before it sets
    ///
    /// An unconditional `fetch_or(Relaxed)` was the most expensive instruction
    /// on the store path. `Relaxed` says it needs no ordering and on an x86-64
    /// host it got one anyway — a `fetch_or` is `lock or`, a full barrier —
    /// and it was not free and not small. Measured under an interleaved pinned
    /// A/B, a whole four-byte store through the space cost 25.4 ns and
    /// **3.6 ns of that was this line**: the largest single component, larger
    /// than locating the target. It cost no *instructions* — callgrind puts the
    /// test-before-set two host instructions **above** the unconditional form,
    /// 320 against 318 for a four-byte `AddressSpace::write` — it cost
    /// *overlap*, serialising a loop that otherwise retires several stores
    /// deep. In the steady state, which is every store after the first to a
    /// page, the bit is already one and the branch is not taken.
    ///
    /// So this is a change no instruction count can see and only a clock can,
    /// which is worth saying out loud: anyone who re-derives the 318 and
    /// concludes the branch made things worse has measured the wrong thing.
    ///
    /// # What that gave up, which is less than it looks
    ///
    /// The locked instruction ordered a guest store against a *concurrent*
    /// reader of the dirty log: the byte stores above drained before the bit
    /// appeared, so a consumer that saw the bit clear had already seen the
    /// bytes. Testing first drops that, and a producer can now write bytes
    /// after another thread has read the bit clear and copied the page — a lost
    /// dirty bit.
    ///
    /// That ordering was **x86-only and accidental**. `fetch_or(Relaxed)` on
    /// AArch64 is `ldsetr`, which orders nothing; nothing in the language model
    /// promised it; and the consumer side has no acquire anywhere and never
    /// did. So a concurrent consumer was already unsound on any host with a
    /// weak model, and keeping the `lock or` would not have bought a guarantee,
    /// only the appearance of one on the author's laptop — the worst outcome,
    /// because the first consumer to need the ordering would have been written
    /// against a host that hid its absence.
    ///
    /// # The condition, which is the safe-point protocol and nothing weaker
    ///
    /// **Every consumer of the dirty log must run at a safe point**
    /// (`ROADMAP.md` §4.7), which is where the roadmap already puts snapshot.
    /// Under that condition the test-before-set is not merely as correct as the
    /// unconditional set, it is *exactly equivalent*, on every architecture:
    ///
    /// * Bits are only ever cleared at a safe point, so between two safe points
    ///   the bitmap is **monotone**. A producer that finds its bit set is
    ///   looking at a bit nobody can clear before the window ends, so skipping
    ///   the set loses nothing. `dirty_bits_are_monotone_between_clears` in
    ///   `tests.rs` pins that.
    /// * The happens-before edge comes from the protocol rather than from this
    ///   line. `Scheduler::stop_the_world` ends in `Pool::quiesce`, which waits
    ///   on the pool mutex a worker released after finishing; every store a
    ///   vCPU made is ordered before the consumer's first read by that
    ///   release/acquire pair. That argument is architecture-independent, which
    ///   the `lock or` never was.
    ///
    /// The consumers say so in their own documentation, because that is where
    /// the next person looks: see [`for_each_dirty_page`](RamStore::for_each_dirty_page).
    /// A consumer that reads the log while a vCPU runs — a display refresh
    /// polled from a host thread is the tempting one — is a defect on every
    /// host, and no ordering that can be afforded here would fix it.
    ///
    /// # Readers
    ///
    /// Built-in RAM reports its dirty count when the machine samples
    /// diagnostics under the stop guard. This leaves the log intact.
    /// Snapshots still copy whole stores. The JIT tracks self-modifying
    /// code with its own `DirtyPages` list and VNC compares frames.
    ///
    /// # A fourth: remembering the page, measured and not adopted
    ///
    /// What is left of marking is sixteen host instructions of a store's
    /// thirty: two shifts by the page size and a compare to find that the
    /// store stays in one page, a shift and a bounds check to find the word,
    /// a load and a bit test. None of it can go while the answer is a bit in
    /// a shared table.
    ///
    /// So the answer was moved: each master's
    /// [`AccessCache`](super::AccessCache) remembered the page its last store
    /// had marked, and this store counted its clears — an epoch every clear
    /// moved — so that a store to the same page under the same epoch could
    /// skip the mark, soundly, on the safe-point argument above. Six
    /// instructions in place of sixteen when it hit; sixteen and ten more to
    /// move the memo when it missed. `benches/space_access.rs` has both ends
    /// (`access cache: store, one page` 104 to 95, `access cache: ram store`
    /// over eight pages 107 to 120) and a whole interpreter decides between
    /// them: `benches/arm32_dispatch.rs`, host instructions for the same
    /// guest run, `mem` −0.32%, `mmu-v5` and `mmu-v7` +0.28% and +0.27%,
    /// every other row within 0.06%. A push and a pop hit; a loop striding
    /// over pages never does; and a real program is some of each. It bought
    /// nothing and it cost an invariant — *whatever clears a bit moves the
    /// epoch* — so it is not here. The mark stays in the store, where every
    /// path makes it, including while no diagnostic client is attached.
    pub fn mark_dirty(&self, offset: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first = offset >> self.page_bits;
        let last = offset.saturating_add(len - 1) >> self.page_bits;
        // **One page is the case, not a case.** A guest access is at most
        // eight bytes and a dirty page is at least one; the multi-page arm
        // exists for `fill`, a DMA burst and a store that straddles a
        // boundary. Splitting it out is what lets the common call be a shift,
        // a compare and a bit test — the loop below cost a range set-up, a
        // clamp against the page count and a per-iteration carry chain, all of
        // it to run exactly once.
        //
        // This is the third round to touch this line and the reason is always
        // the same: it is on the inlined store's path, where the whole point
        // is that the store itself is four instructions. `jit::Tlb::`
        // `note_fast_store` calls it for every store a compiled block makes.
        if first == last {
            self.mark_page(first);
            return;
        }
        self.mark_pages(first, last);
    }

    /// Set one page's dirty bit, testing before setting.
    ///
    /// The test is [`mark_dirty`](RamStore::mark_dirty)'s, and its long
    /// argument — why a locked read-modify-write here bought nothing, and what
    /// the safe-point protocol supplies instead — is written there.
    #[inline]
    fn mark_page(&self, page: u64) {
        if page >= self.pages {
            return;
        }
        self.mark_tracked_page(page);
    }

    /// [`mark_page`](RamStore::mark_page) for a page the caller has already
    /// shown to be one of this store's, which is every page a bounds-checked
    /// store touched.
    ///
    /// The bit is *tested* here and *set* out of line. Setting it is the rare
    /// half — once per page per clear — and inlining it put the mask it needs
    /// (a load of one, a copy of the page number, a variable shift) on the
    /// path of every store that did not need it.
    #[inline(always)]
    fn mark_tracked_page(&self, page: u64) {
        let (word, bit) = (page / 64, page % 64);
        let Some(w) = self.dirty.get(word as usize) else {
            return;
        };
        if (w.load(Ordering::Relaxed) >> bit) & 1 == 0 {
            set_dirty_bit(w, bit);
        }
    }

    /// Mark the pages a store of `bytes` bytes at `offset` touched, after
    /// [`range`](RamStore::range) has accepted exactly that store.
    ///
    /// [`mark_dirty`](RamStore::mark_dirty) without the two things a public
    /// entry point has to allow for and this one has had proved for it:
    /// `bytes` is not zero, and no page of the range is past the last one, so
    /// neither test is made. `inline(always)` for the reason
    /// [`write_value`](RamStore::write_value) gives — it is that function's
    /// last line.
    #[inline(always)]
    fn mark_stored(&self, offset: u64, bytes: u64) {
        let first = offset >> self.page_bits;
        // No overflow: `offset + bytes <= self.len`.
        let last = (offset + (bytes - 1)) >> self.page_bits;
        if first == last {
            self.mark_tracked_page(first);
        } else {
            self.mark_pages(first, last);
        }
    }

    /// The store that straddles a page boundary: rare, and kept out of the
    /// code of the one that does not.
    #[cold]
    #[inline(never)]
    fn mark_pages(&self, first: u64, last: u64) {
        // Clip public marks before iterating. A borrowed store has no
        // log, and even a saturating range can only touch our pages.
        if first >= self.pages {
            return;
        }
        let last = last.min(self.pages - 1);
        let start = (first / 64) as usize;
        let end = (last / 64) as usize;
        let mut mask = u64::MAX << (first % 64);
        for (i, word) in self.dirty[start..=end].iter().enumerate() {
            if i == end - start {
                mask &= u64::MAX >> (63 - last % 64);
            }
            // As for a single page, avoid a locked operation on a
            // repeat. Merge concurrent writers' bits on partial words.
            if word.load(Ordering::Relaxed) & mask != mask {
                word.fetch_or(mask, Ordering::Relaxed);
            }
            mask = u64::MAX;
        }
    }

    /// Whether `page` has been written since the last clear.
    ///
    /// Read [`for_each_dirty_page`](RamStore::for_each_dirty_page)'s safe-point
    /// requirement first; it governs every reader of this log.
    #[must_use]
    pub fn is_page_dirty(&self, page: u64) -> bool {
        let (word, bit) = (page / 64, page % 64);
        self.dirty
            .get(word as usize)
            .is_some_and(|w| w.load(Ordering::Relaxed) & (1u64 << bit) != 0)
    }

    /// Test and clear one page's dirty bit.
    ///
    /// Read [`for_each_dirty_page`](RamStore::for_each_dirty_page)'s safe-point
    /// requirement first. This is the *clearing* half, and it is the half that
    /// makes a concurrent call unsound rather than merely stale.
    pub fn take_page_dirty(&self, page: u64) -> bool {
        let (word, bit) = (page / 64, page % 64);
        match self.dirty.get(word as usize) {
            Some(w) => w.fetch_and(!(1u64 << bit), Ordering::Relaxed) & (1u64 << bit) != 0,
            None => false,
        }
    }

    /// Clear every dirty bit.
    ///
    /// Read [`for_each_dirty_page`](RamStore::for_each_dirty_page)'s safe-point
    /// requirement first. As with [`take_page_dirty`](RamStore::take_page_dirty),
    /// clearing is the operation that must not race a running vCPU.
    pub fn clear_dirty(&self) {
        for w in &self.dirty {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// Call `f` with each dirty page index, in ascending order.
    ///
    /// Ascending order is a determinism requirement, not a convenience: a
    /// framebuffer refresh or a live snapshot that visited pages in a
    /// hash-ordered sequence would produce run-dependent output.
    ///
    /// # Call this at a safe point
    ///
    /// Not advice — the contract every reader of this log is written against,
    /// and the one [`mark_dirty`](RamStore::mark_dirty) buys its speed from.
    /// Stop the world (`ROADMAP.md` §4.7: `Scheduler::stop_the_world`, or
    /// `Machine::stop_the_world`, which is what a snapshot already has to hold)
    /// and read the log inside the guard.
    ///
    /// Off a safe point the log is **unsound, on every host**. A producer skips
    /// the bit it finds already set, so a store can land after a concurrent
    /// reader has taken the bit and copied the page, and there is no ordering
    /// anywhere on either side that would prevent it — the producer's stores
    /// are relaxed and this loop's loads are relaxed. That is not a regression
    /// a stronger ordering here could fix: the missing edge is on the *store*
    /// side, one guest access away, and paying for it there is the cost the
    /// safe-point protocol exists to avoid. Poll this from a display thread and
    /// the display will miss writes.
    pub fn for_each_dirty_page(&self, mut f: impl FnMut(u64)) {
        for (i, w) in self.dirty.iter().enumerate() {
            let mut bits = w.load(Ordering::Relaxed);
            while bits != 0 {
                let bit = bits.trailing_zeros() as u64;
                bits &= bits - 1;
                let page = (i as u64) * 64 + bit;
                if page < self.page_count() {
                    f(page);
                }
            }
        }
    }

    /// Visit contiguous ranges of dirty RAM in ascending byte order.
    ///
    /// Each range starts at the first dirty page in a run and ends just
    /// past the last, clipped to the length of the store. For example,
    /// writing one byte in each of two adjacent 4 KiB pages at the start
    /// of a 6 KiB store yields a single range, `0..6144`.
    ///
    /// Hold the same safe point as for [`Self::for_each_dirty_page`]
    /// throughout the visit. Leave the bitmap unchanged in the callback.
    /// The visit itself allocates nothing and clears no bits. A consumer
    /// can copy the ranges and [`clear_dirty`](Self::clear_dirty) only
    /// after every copy has succeeded, still at the same safe point.
    pub fn for_each_dirty_range(&self, mut f: impl FnMut(::core::ops::Range<u64>)) {
        // A run can span multiple bitmap words. Defer emitting it
        // until a gap or the end of the store.
        let (mut begin, mut end) = (0u64, 0u64);
        let mut extend = |start, limit| {
            if start != end {
                if begin < end {
                    f((begin << self.page_bits)..(end << self.page_bits));
                }
                begin = start;
            }
            end = limit;
        };
        for (i, word) in self.dirty.iter().enumerate() {
            let base = (i as u64) * 64;
            let bits = word.load(Ordering::Relaxed);
            if bits == 0 {
                continue;
            }
            // A set bit preceded by zero starts a run. If none of
            // the pages touch, each run is exactly one page.
            let mut starts = bits & !(bits << 1);
            if starts == bits {
                while starts != 0 {
                    let start = base + u64::from(starts.trailing_zeros());
                    extend(start, start + 1);
                    starts &= starts - 1;
                }
            } else {
                // A set bit followed by zero ends a run. The two
                // masks have the same population, even for full words.
                let mut ends = bits & !(bits >> 1);
                while starts != 0 {
                    let start = base + u64::from(starts.trailing_zeros());
                    extend(start, base + u64::from(ends.trailing_zeros()) + 1);
                    starts &= starts - 1;
                    ends &= ends - 1;
                }
            }
        }
        if begin < end {
            // Only the final run can reach a short last page.
            let stop = if end == self.pages {
                self.len
            } else {
                end << self.page_bits
            };
            f((begin << self.page_bits)..stop);
        }
    }

    /// The host address of the byte at `offset`, if `len` bytes follow it
    /// inside this store.
    ///
    /// **The seam `ROADMAP.md` §0's "RAM host-pointer fast path" is for**, and
    /// the module docs above predicted it: *"it can be added later behind this
    /// same API without touching a single caller"*. Nothing in this crate
    /// dereferences the result from Rust — the one consumer is the x86-64 JIT
    /// backend, which bakes the address into generated machine code so that a
    /// guest access becomes a mask, a compare, an add and a `mov`
    /// (`ROADMAP.md` §9.1's first mechanism, *"inlined into generated code"*).
    ///
    /// That is a `mov` in **both** directions now: `jit::x86::compile`'s
    /// `store` writes through the address and pays the dirty bit afterwards
    /// through `FastMem::note_fast_store`. "Read-only" below is a rule about
    /// this Rust API, not a description of what the generated code does — and
    /// the inlined store being one aligned host instruction of the guest's
    /// width is exactly why an inlined store, unlike an interpreted one, cannot
    /// be seen in halves (see the module documentation's "It is the *store*
    /// side that decides").
    ///
    /// Returning a raw pointer is itself safe; every obligation is on whoever
    /// reads through it, and there are three:
    ///
    /// * The pointer is valid only while this store is alive. The backing
    ///   allocation is made once in [`RamStore::with_page_bits`] and never
    ///   grows, so it does not move — but a caller must keep its
    ///   `Arc<RamStore>` for as long as the address is live.
    /// * Only the `len` bytes this call was asked about are in range.
    /// * The bytes are [`AtomicU8`], written by other threads with relaxed
    ///   stores — a byte at a time, or as one wider store where a value is
    ///   naturally aligned. A reader must be a plain machine load of the same
    ///   kind — the instruction a relaxed atomic load compiles to — and must never
    ///   form a Rust reference to them, or a concurrent guest write is a data
    ///   race rather than the relaxed traffic the type promises.
    ///
    /// **Read-only on purpose.** A write through a host pointer would skip
    /// [`RamStore::mark_dirty`], and the dirty bitmap is the only record a
    /// framebuffer refresh or a live snapshot has (§4.1). A backend that wants
    /// to inline stores owes that bit first.
    #[inline]
    #[must_use]
    pub fn host_ptr(&self, offset: u64, len: u64) -> Option<*const AtomicU8> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        // `self.base` is the alignment slack that precedes guest byte zero, so
        // a guest offset is *not* an index into `cells` — every other accessor
        // goes through `self.base + at` and this one must too. Getting it wrong
        // is silent: the compiled fast path reads a valid, wrong address inside
        // the same allocation, and only a differential against the interpreter
        // says so.
        let base = self.base.checked_add(usize::try_from(offset).ok()?)?;
        // Indexing, then a reference-to-pointer cast: both safe, and the index
        // is in range because `self.len` bounds it and fits a `usize` by
        // construction. A zero-length request at the very end of the store
        // would index one past, so it is refused rather than special-cased.
        let cell = self.cells.get(base)?;
        Some(::core::ptr::from_ref(cell))
    }

    /// How many pages are dirty. Call at a safe point, as for
    /// [`for_each_dirty_page`](RamStore::for_each_dirty_page).
    #[must_use]
    pub fn dirty_page_count(&self) -> u64 {
        // Neither marking path sets padding bits in the last word.
        self.dirty
            .iter()
            .map(|word| u64::from(word.load(Ordering::Relaxed).count_ones()))
            .sum()
    }
}

/// Read-only backing store.
///
/// Immutable once built, so it needs no interior mutability and no dirty
/// tracking. What happens to a *write* is a property of the region, not of the
/// store — see [`RomWrite`](super::RomWrite).
pub struct RomStore {
    /// `len` bytes of ROM, preceded by `base` bytes of alignment slack.
    bytes: Vec<u8>,
    base: usize,
    len: usize,
}

impl fmt::Debug for RomStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RomStore")
            .field("len", &self.len)
            .field("host_addr", &format_args!("{:#x}", self.host_addr()))
            .finish_non_exhaustive()
    }
}

impl RomStore {
    /// Take ownership of `bytes` as ROM contents.
    ///
    /// The image is **copied** into a host-page-aligned allocation, for the
    /// reason [`RamStore`] carries one: firmware is the one region a guest must
    /// be able to *fetch* from, and a hypervisor cannot fetch from a region
    /// that is not a memory slot — KVM's instruction emulator declines a fetch
    /// that would come back as an MMIO exit. A ROM that cannot be a slot is a
    /// board that cannot boot under acceleration, so the copy is the price.
    #[must_use]
    pub fn new(bytes: Vec<u8>) -> Self {
        Self::from_slice(&bytes)
    }

    /// The same, from a borrowed image.
    #[must_use]
    pub fn from_slice(image: &[u8]) -> Self {
        let mut store = RomStore::zeroed(image.len() as u64);
        let base = store.base;
        store.bytes[base..base + image.len()].copy_from_slice(image);
        store
    }

    /// A ROM of `len` zero bytes, for tests and for a socket with no cartridge
    /// in it.
    ///
    /// # Panics
    ///
    /// If `len` does not fit in a host `usize`.
    #[must_use]
    pub fn zeroed(len: u64) -> Self {
        let n = usize::try_from(len).expect("ROM larger than the host address space");
        let pad = if n == 0 { 0 } else { HOST_PAGE as usize - 1 };
        let bytes = alloc::vec![0u8; n + pad];
        let base = if n == 0 {
            0
        } else {
            align_gap(bytes.as_ptr() as usize)
        };
        RomStore {
            bytes,
            base,
            len: n,
        }
    }

    /// Size in bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len as u64
    }

    /// Whether the ROM is zero-sized.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The host address of ROM byte zero, as an integer.
    ///
    /// [`HOST_PAGE`] aligned and stable for the life of the store — the
    /// read-only twin of [`RamStore::host_addr`], and documented there. A
    /// hypervisor installs it as a read-only slot, so a guest *write* still
    /// leaves hardware and arrives at [`RomWrite`](super::RomWrite) the way it
    /// already does under the interpreter.
    #[inline]
    #[must_use]
    pub fn host_addr(&self) -> u64 {
        (self.bytes.as_ptr() as usize + self.base) as u64
    }

    /// The contents, for hashing and snapshotting.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[self.base..self.base + self.len]
    }

    /// Copy `dst.len()` bytes from `offset` into `dst`.
    #[inline]
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> MemResult {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or(BusError::BadAccess)?;
        if end > self.len() {
            return Err(BusError::BadAccess);
        }
        let at = usize::try_from(offset).map_err(|_| BusError::BadAccess)? + self.base;
        dst.copy_from_slice(&self.bytes[at..at + dst.len()]);
        Ok(())
    }

    /// Read `width` bytes at `offset` in `endian` order, as a value.
    ///
    /// [`RamStore::read_value`]'s read-only twin, and the cheaper of the two:
    /// these bytes are not atomic, so nothing stops the compiler folding the
    /// per-byte assembly below into one host load of the whole width.
    #[inline]
    pub fn read_value(&self, offset: u64, width: Width, endian: Endian) -> MemResult<u64> {
        let end = offset
            .checked_add(width.bytes())
            .ok_or(BusError::BadAccess)?;
        if end > self.len() {
            return Err(BusError::BadAccess);
        }
        let at = usize::try_from(offset).map_err(|_| BusError::BadAccess)? + self.base;
        let bytes = self.bytes.get(at..).ok_or(BusError::BadAccess)?;
        let raw = match width {
            Width::U8 => le_bytes::<1>(bytes),
            Width::U16 => le_bytes::<2>(bytes),
            Width::U32 => le_bytes::<4>(bytes),
            Width::U64 => le_bytes::<8>(bytes),
        }
        .ok_or(BusError::BadAccess)?;
        Ok(order(raw, width, endian))
    }
}

#[cfg(test)]
mod tests;
