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
//! the only `unsafe` under `core::space`, and it went in *behind this same
//! API* without touching a single caller, which is what this paragraph used
//! to promise of it.
//!
//! Ordering is `Relaxed` throughout. Guest atomicity and guest barriers are
//! the IR lifter's job (§4.7). The store provides single-copy atomicity for a
//! naturally aligned access of two, four or eight bytes, per-byte atomicity
//! for everything else, and nothing more.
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
//! For as long as every access here was a byte loop, the store did not keep
//! it. A four-byte guest store was **four independent byte stores**, and a
//! four-byte guest load that overlapped one came back holding a mixture of the
//! old and the new word — a value that was never in memory.
//! `tests/smp_single_copy_atomicity.rs` reached it: sixty thousand aligned
//! four-byte loads racing sixty thousand aligned four-byte stores tore **117
//! to 361 times** on two host threads, and tear **none** now, with eight
//! thousand of the loads seeing the other value to prove the two overlapped.
//! On **one** host thread it never tore however finely the two programs were
//! interleaved, because nothing runs between the bytes of a store — so this
//! was only ever a `ThreadingMode::Parallel` property, and `Parallel` is
//! opt-in (`--threading parallel`, or a `threading` statement in a machine
//! file; no board in `machines/` asks for it, and `usermode`'s `ThreadSet`
//! runs every guest thread on one host thread by design).
//!
//! ## What is kept
//!
//! **Tearing is a property of the *store*, not of the access.** A store made
//! in four pieces can be seen in halves by any observer, and no care on the
//! loading side un-tears it. So the guarantee is made where the bytes are
//! written: [`RamStore::write_value`], and [`RamStore::write_at`] when it is
//! handed exactly two, four or eight bytes, perform **one host store of that
//! width** whenever the offset is naturally aligned. The loads take the same
//! one access, which is where most of the speed is.
//! `an_aligned_store_is_never_seen_in_pieces` at the bottom of this file is
//! the gate, and it is an equality rather than a printed count.
//!
//! That is with the **`ram-wide`** feature, which the binary's defaults turn
//! on and the library's baseline leaves off. Without it every access is the
//! byte loop: no `unsafe` anywhere in this file, and an aligned store may be
//! seen in pieces by another host thread, as before the wide path existed.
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
//! likely to catch, because each engine was self-consistent. Every aligned
//! store now performs the access the inlined one does.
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
//! * **Anything made of two accesses** — a read-modify-write, a load-reserved
//!   pair — is the lifter's, the bus lock's and the monitor's
//!   (`docs/techniques/memory-models.md`), not this file's.
//!
//! ## What the three shapes cost, measured
//!
//! Three shapes are built and timed by `tests/memory_model_costs.rs` (release,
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
use crate::core::error::{BusError, Error, Result};
use crate::core::value::{Endian, Width};
use alloc::format;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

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
/// This is `ROADMAP.md` §0's "RAM host-pointer fast path", and the only
/// `unsafe` under `core::space`. It hands out *references to atomics*, never a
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
/// those answers — so the store contains no `unsafe` at all, costs what the
/// byte loop costs, and keeps the byte loop's guarantee and no more (an
/// aligned store may be seen in pieces by another host thread).
#[cfg(feature = "ram-wide")]
#[allow(unsafe_code)]
mod wide {
    use core::mem::{align_of, size_of};
    use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize};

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
    use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize};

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
const WORD: usize = core::mem::size_of::<usize>();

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
    for chunk in core::iter::once(first).chain(rest.chunks(page / WORD)) {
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
    cells: Vec<AtomicU8>,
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
            cells,
            base,
            dirty,
            page_bits,
            len,
            pages,
        })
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

    /// Copy `dst.len()` bytes from `offset` into `dst`.
    ///
    /// Never has a side effect, so [`MemAttrs::debug`](super::MemAttrs::debug)
    /// needs no special case here.
    #[inline]
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> MemResult {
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
        Ok(cell.load(Ordering::Relaxed))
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
    /// A naturally aligned value is **one host load of its width**; anything
    /// else is read a byte at a time and assembled in the register that
    /// returns it, at constant shifts. The compiler may not make that choice —
    /// the cells are [`AtomicU8`] and nothing merges two atomic loads into a
    /// wider one — so it is made here, by `wide`, and the module documentation
    /// says what it rests on.
    #[inline(always)]
    pub fn read_value(&self, offset: u64, width: Width, endian: Endian) -> MemResult<u64> {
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
    /// A naturally aligned value is **one host store of its width**, so no
    /// observer on another thread can see part of it — the single-copy
    /// atomicity every architecture in the tree promises its guests, and the
    /// module documentation's subject. An unaligned one is still stored a
    /// byte at a time, lowest address first.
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
    /// # What the audit found, so the next round does not repeat it
    ///
    /// There are **no** production consumers of this log today: `is_page_dirty`,
    /// `take_page_dirty`, `clear_dirty`, `for_each_dirty_page` and
    /// `dirty_page_count` are called only from tests. `Machine::save` copies
    /// whole stores, `VideoScanout::capture` re-renders every cell, and VNC
    /// computes damage by comparing frames (`docs/system/remote-display.md`).
    /// The roadmap's three promised consumers — framebuffer refresh,
    /// self-modifying-code detection, live snapshot — either do not exist yet
    /// or, in the JIT's case, use its own `DirtyPages` list and not this
    /// bitmap. So the condition above is what a future consumer must satisfy,
    /// not a description of one that does.
    ///
    /// Three rounds have now found this line — as a fence nobody asked for, as
    /// a cost nobody had priced, and as a guarantee nobody had checked — so the
    /// whole argument is written here rather than rediscovered a fourth time.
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
    /// path makes it, and the audit stands: no production reader, so the
    /// cheap version of this is not a cleverer mark but a store that is told
    /// nobody is reading, which is a decision for whoever assembles the
    /// machine.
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
        for page in first..=last {
            self.mark_page(page);
        }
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
        for page in first..=last {
            self.mark_page(page);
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
        Some(core::ptr::from_ref(cell))
    }

    /// How many pages are dirty.
    #[must_use]
    pub fn dirty_page_count(&self) -> u64 {
        let mut n = 0;
        self.for_each_dirty_page(|_| n += 1);
        n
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
mod tests {
    use super::*;
    use alloc::vec;

    const WIDTHS: [Width; 4] = [Width::U8, Width::U16, Width::U32, Width::U64];
    const ENDIANS: [Endian; 2] = [Endian::Little, Endian::Big];

    /// A length that is not a multiple of anything, so the last value access
    /// of every width ends on the store's final byte at an odd host address.
    const LEN: u64 = 0x1000 + 67;

    /// Every byte of `ram`, read one cell at a time — the path that has never
    /// been anything but a byte load, and so the witness for the wide ones.
    fn bytes_of(ram: &RamStore) -> Vec<u8> {
        (0..ram.len())
            .map(|i| ram.read_u8(i).expect("in range"))
            .collect()
    }

    /// The bytes `value` occupies at `width` in `endian` order, lowest address
    /// first, by the definition rather than by the code under test.
    fn spelled(value: u64, width: Width, endian: Endian) -> Vec<u8> {
        let n = width.bytes() as usize;
        (0..n)
            .map(|i| {
                let shift = match endian {
                    Endian::Little => 8 * i,
                    Endian::Big => 8 * (n - 1 - i),
                };
                (value >> shift) as u8
            })
            .collect()
    }

    /// A value whose every byte differs, and differs per call site.
    fn pattern(seed: u64) -> u64 {
        0x0102_0408_1020_4080u64
            .wrapping_mul(seed | 1)
            .rotate_left(seed as u32 % 64)
            ^ 0xa5c3_e1f0_9687_b4d2
    }

    #[test]
    fn a_value_store_spells_the_same_bytes_at_every_alignment() {
        // Offsets 0..40 put each width at every residue of its own alignment
        // several times over; the tail puts it flush against the end.
        let offsets = (0..40).chain(LEN - 24..LEN);
        for offset in offsets {
            for width in WIDTHS {
                for endian in ENDIANS {
                    if offset + width.bytes() > LEN {
                        continue;
                    }
                    let ram = RamStore::new(LEN);
                    ram.fill(0, LEN, 0x77).expect("in range");
                    let mut model = vec![0x77u8; LEN as usize];
                    let value = pattern(offset * 8 + width.bytes());
                    ram.write_value(offset, width, value, endian)
                        .expect("in range");
                    let at = offset as usize;
                    model[at..at + width.bytes() as usize]
                        .copy_from_slice(&spelled(value, width, endian));
                    assert_eq!(
                        bytes_of(&ram),
                        model,
                        "{width:?} {endian:?} at {offset:#x}: the bytes, and no neighbour"
                    );
                    let mask = u64::MAX >> (64 - width.bits());
                    assert_eq!(
                        ram.read_value(offset, width, endian),
                        Ok(value & mask),
                        "{width:?} {endian:?} at {offset:#x} reads back"
                    );
                }
            }
        }
    }

    #[test]
    fn a_value_load_assembles_the_same_bytes_at_every_alignment() {
        let ram = RamStore::new(LEN);
        for i in 0..LEN {
            ram.write_u8(i, (i as u8).wrapping_mul(29) ^ (i >> 5) as u8)
                .expect("in range");
        }
        let model = bytes_of(&ram);
        for offset in (0..40).chain(LEN - 24..LEN) {
            for width in WIDTHS {
                for endian in ENDIANS {
                    let n = width.bytes();
                    if offset + n > LEN {
                        assert_eq!(
                            ram.read_value(offset, width, endian),
                            Err(BusError::BadAccess),
                            "{width:?} at {offset:#x} runs off the end"
                        );
                        continue;
                    }
                    let at = offset as usize;
                    let mut want = 0u64;
                    for (i, b) in model[at..at + n as usize].iter().enumerate() {
                        let shift = match endian {
                            Endian::Little => 8 * i,
                            Endian::Big => 8 * (n as usize - 1 - i),
                        };
                        want |= u64::from(*b) << shift;
                    }
                    assert_eq!(
                        ram.read_value(offset, width, endian),
                        Ok(want),
                        "{width:?} {endian:?} at {offset:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_value_access_off_the_end_is_refused_and_stores_nothing() {
        let ram = RamStore::new(LEN);
        for width in WIDTHS {
            let n = width.bytes();
            for offset in [LEN - n + 1, LEN, LEN + 1, u64::MAX - n + 1, u64::MAX] {
                assert_eq!(
                    ram.read_value(offset, width, Endian::Little),
                    Err(BusError::BadAccess),
                    "{width:?} at {offset:#x}"
                );
                assert_eq!(
                    ram.write_value(offset, width, u64::MAX, Endian::Little),
                    Err(BusError::BadAccess),
                    "{width:?} at {offset:#x}"
                );
            }
        }
        assert!(bytes_of(&ram).iter().all(|&b| b == 0));
        assert_eq!(ram.dirty_page_count(), 0, "a refused store dirties nothing");
        assert_eq!(ram.read_u8(LEN), Err(BusError::BadAccess));
        assert_eq!(ram.write_u8(LEN, 1), Err(BusError::BadAccess));
        assert_eq!(ram.read_u8(u64::MAX), Err(BusError::BadAccess));
        assert_eq!(ram.write_u8(u64::MAX, 1), Err(BusError::BadAccess));

        // Stores smaller than the value, down to none at all: the slack that
        // aligns the allocation is not guest memory, on either side of it.
        for len in 0..8u64 {
            let ram = RamStore::new(len);
            for width in WIDTHS {
                for offset in 0..=len {
                    let fits = offset + width.bytes() <= len;
                    assert_eq!(
                        ram.write_value(offset, width, u64::MAX, Endian::Big)
                            .is_ok(),
                        fits,
                        "{width:?} at {offset} of {len}"
                    );
                    assert_eq!(
                        ram.read_value(offset, width, Endian::Big).is_ok(),
                        fits,
                        "{width:?} at {offset} of {len}"
                    );
                }
            }
            assert_eq!(ram.read_u8(len), Err(BusError::BadAccess));
        }
    }

    #[test]
    fn a_transfer_moves_the_same_bytes_at_every_alignment_and_length() {
        // Lengths through 41 cross the value-sized cases (2, 4, 8), the
        // lengths around them, and several whole words with a ragged head and
        // tail on both sides.
        for offset in (0..17).chain([LEN - 41]) {
            for len in 0..=41usize {
                let ram = RamStore::new(LEN);
                ram.fill(0, LEN, 0x33).expect("in range");
                let mut model = vec![0x33u8; LEN as usize];
                let src: Vec<u8> = (0..len)
                    .map(|i| (i as u8).wrapping_mul(37) ^ offset as u8 ^ 0x80)
                    .collect();
                ram.write_at(offset, &src).expect("in range");
                let at = offset as usize;
                model[at..at + len].copy_from_slice(&src);
                assert_eq!(bytes_of(&ram), model, "{len} bytes at {offset:#x}");
                let mut back = vec![0u8; len];
                ram.read_at(offset, &mut back).expect("in range");
                assert_eq!(back, src, "{len} bytes at {offset:#x} read back");
            }
        }
        let ram = RamStore::new(LEN);
        let mut buf = [0u8; 8];
        assert_eq!(ram.read_at(LEN - 7, &mut buf), Err(BusError::BadAccess));
        assert_eq!(ram.write_at(LEN - 7, &buf), Err(BusError::BadAccess));
        assert_eq!(ram.dirty_page_count(), 0);
    }

    #[test]
    fn a_fill_sets_the_same_bytes_at_every_alignment_and_length() {
        // Ragged heads and tails round a word boundary, whole words, a chunk
        // that ends on a host page and ones that straddle one or two.
        let lens = [
            0u64, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 0xfff, 0x1000, 0x1001, 0x2003,
        ];
        const SIZE: u64 = 0x4000 + 5;
        for offset in [0u64, 1, 7, 8, 9, 0xff8, 0xfff, 0x1000, 0x1001] {
            for len in lens {
                for value in [0u8, 0xa5] {
                    let ram = RamStore::new(SIZE);
                    for i in 0..SIZE {
                        ram.write_u8(i, (i as u8) | 1).expect("in range");
                    }
                    let mut model = bytes_of(&ram);
                    ram.clear_dirty();
                    ram.fill(offset, len, value).expect("in range");
                    let (at, n) = (offset as usize, len as usize);
                    model[at..at + n].fill(value);
                    assert_eq!(bytes_of(&ram), model, "{len:#x} at {offset:#x}");
                    let want: Vec<u64> = if len == 0 {
                        Vec::new()
                    } else {
                        (offset >> 12..=(offset + len - 1) >> 12).collect()
                    };
                    let mut pages = Vec::new();
                    ram.for_each_dirty_page(|p| pages.push(p));
                    assert_eq!(pages, want, "{len:#x} at {offset:#x}: dirty pages");

                    // Again, over memory that now holds the value: the same
                    // bytes and the same dirty bits, stored or not.
                    ram.clear_dirty();
                    ram.fill(offset, len, value).expect("in range");
                    assert_eq!(bytes_of(&ram), model, "{len:#x} at {offset:#x} twice");
                    let mut pages = Vec::new();
                    ram.for_each_dirty_page(|p| pages.push(p));
                    assert_eq!(pages, want, "{len:#x} at {offset:#x}: dirty twice");
                }
            }
        }
        let ram = RamStore::new(SIZE);
        assert_eq!(ram.fill(SIZE - 3, 4, 1), Err(BusError::BadAccess));
        assert_eq!(ram.fill(u64::MAX, 2, 1), Err(BusError::BadAccess));
        assert!(bytes_of(&ram).iter().all(|&b| b == 0));
    }

    /// One odd byte anywhere in a page is enough to have the page rewritten:
    /// the comparison has no blind spot at a word or a chunk boundary.
    #[test]
    fn a_fill_finds_the_one_byte_that_differs() {
        for at in [
            0u64, 1, 7, 8, 0xff7, 0xff8, 0xfff, 0x1000, 0x1007, 0x1fff, 0x2000,
        ] {
            for value in [0u8, 0x5a] {
                let ram = RamStore::new(0x3000);
                ram.fill(0, 0x3000, value).expect("in range");
                ram.write_u8(at, value ^ 0x10).expect("in range");
                ram.fill(0, 0x3000, value).expect("in range");
                assert_eq!(ram.read_u8(at), Ok(value), "the odd byte at {at:#x}");
                assert!(bytes_of(&ram).iter().all(|&b| b == value));
            }
        }
    }

    #[test]
    fn a_store_dirties_exactly_the_pages_it_touches() {
        for width in WIDTHS {
            let n = width.bytes();
            // Wholly inside page 1, flush against its end, and — for anything
            // wider than a byte — straddling into page 2.
            for (offset, want) in [
                (0x1000, vec![1u64]),
                (0x2000 - n, vec![1]),
                (0x2000 - 1, if n == 1 { vec![1] } else { vec![1, 2] }),
            ] {
                let ram = RamStore::new(0x4000);
                ram.write_value(offset, width, u64::MAX, Endian::Little)
                    .expect("in range");
                let mut pages = Vec::new();
                ram.for_each_dirty_page(|p| pages.push(p));
                assert_eq!(pages, want, "{width:?} at {offset:#x}");
            }
        }
    }

    /// The claim the wide path exists to make: a naturally aligned store is
    /// one host store, so a naturally aligned load racing it sees the old
    /// value or the new one and never a mixture. Before the wide path this
    /// tore a few hundred times in sixty thousand
    /// (`tests/smp_single_copy_atomicity.rs` has the guest-level reproducer).
    ///
    /// An equality rather than a printed count, because it is not a property
    /// of the host's scheduler: a host that never overlaps the two threads
    /// passes for the wrong reason, and no host can fail for one.
    #[cfg(all(feature = "std", feature = "ram-wide", not(target_family = "wasm")))]
    #[test]
    fn an_aligned_store_is_never_seen_in_pieces() {
        use core::sync::atomic::AtomicBool;

        const ROUNDS: u64 = 200_000;
        // Eight bytes are one access only where the host has one.
        let widths: &[Width] = if cfg!(target_pointer_width = "64") {
            &[Width::U16, Width::U32, Width::U64]
        } else {
            &[Width::U16, Width::U32]
        };
        for &width in widths {
            for endian in ENDIANS {
                let ram = RamStore::new(0x1000);
                let ones = u64::MAX >> (64 - width.bits());
                let done = AtomicBool::new(false);
                let torn = std::thread::scope(|scope| {
                    let reader = scope.spawn(|| {
                        let mut torn = 0u64;
                        while !done.load(Ordering::Relaxed) {
                            let v = ram.read_value(0x40, width, endian).expect("in range");
                            torn += u64::from(v != 0 && v != ones);
                        }
                        torn
                    });
                    for _ in 0..ROUNDS {
                        ram.write_value(0x40, width, ones, endian)
                            .expect("in range");
                        ram.write_value(0x40, width, 0, endian).expect("in range");
                    }
                    done.store(true, Ordering::Relaxed);
                    reader.join().expect("the reader does not panic")
                });
                assert_eq!(torn, 0, "{width:?} {endian:?}: a load saw half a store");
            }
        }
    }

    /// The other half of the wide path's contract: a wide load racing *byte*
    /// stores into the same word is a mixed-size race, and what it returns is
    /// what the byte loop returned — every byte is one somebody stored.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    #[test]
    fn a_wide_load_racing_byte_stores_sees_only_stored_bytes() {
        use core::sync::atomic::AtomicBool;

        const ROUNDS: u64 = 100_000;
        let ram = RamStore::new(0x1000);
        let done = AtomicBool::new(false);
        let strange = std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut strange = 0u64;
                while !done.load(Ordering::Relaxed) {
                    let v = ram
                        .read_value(0x80, Width::U64, Endian::Little)
                        .expect("in range");
                    strange += u64::from(v.to_le_bytes().iter().any(|&b| b != 0 && b != 0xff));
                }
                strange
            });
            for round in 0..ROUNDS {
                let byte = if round & 1 == 0 { 0xff } else { 0 };
                ram.write_u8(0x80 + (round % 8), byte).expect("in range");
            }
            done.store(true, Ordering::Relaxed);
            reader.join().expect("the reader does not panic")
        });
        assert_eq!(strange, 0, "a byte nobody stored");
    }
}
