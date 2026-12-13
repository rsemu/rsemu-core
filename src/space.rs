//! Address spaces, memory regions, flat views and dispatch (`ROADMAP.md`
//! §4.1).
//!
//! The single most important abstraction in the crate. Everything else — every
//! CPU core, every device, every bus — reaches memory through here, so the
//! shape of this module is the shape of the emulator.
//!
//! # The model
//!
//! A **region tree** flattened into a **dispatch table**. A tree because that
//! is how real hardware composes: a chipset contains a bridge contains a
//! device, each with its own window. A flat table because a tree walk per
//! access would be ruinous. The tree is what a machine description writes and
//! what a human reasons about; [`FlatView`] is a derived cache
//! (`ROADMAP.md` §15, invariant 3) rebuilt whenever the topology changes.
//!
//! ```text
//!   Region tree                FlatView (sorted, non-overlapping)  Dispatch
//!   ───────────                ──────────────────────────────────  ────────
//!   root                       $0000 +$2000  RAM  wrap $800        page 0: Direct(0)
//!    ├ wram-mirror @$0000 ───► $2000 +$2000  IO   wrap $8          page 1: Direct(0)
//!    ├ ppu-mirror  @$2000      $4000 +$0020  IO                    page 2: Mapped(1)
//!    ├ apu         @$4000      $8000 +$8000  ROM  +bank offset     page 4: SubPage
//!    └ prg-bank    @$8000                                          page 6: Unassigned
//! ```
//!
//! # Two kinds of change, and only one is expensive
//!
//! This distinction is load-bearing, and the API enforces it in the type
//! system:
//!
//! | | Rebase | Retopology |
//! | --- | --- | --- |
//! | Method | [`AddressSpace::rebase`] — a **read** guard | [`AddressSpace::topology`] then [`map`](TopologyGuard::map) / [`unmap`](TopologyGuard::unmap) / [`remap`](TopologyGuard::remap) — a **write** guard |
//! | What changed | an alias's offset slides; the region *set* is identical | regions added, removed, resized, re-prioritized |
//! | Examples | cartridge bank switching | BAR enable/disable, hotplug, ROM shadowing toggle |
//! | Cost | one atomic store per affected flat entry | full flatten + table rebuild, **once per guard** |
//! | Generation counter | untouched | bumped |
//!
//! A retopology's flatten is deferred to the moment the guard closes, so a
//! batch of mappings costs one rebuild rather than one each — see
//! [`TopologyGuard`] for the board that made that the difference between 354 ms
//! and 2 ms.
//!
//! An MMC3 cartridge rebanks ~15 000 times a second. If that rebuilt the flat
//! view and bumped the generation — invalidating every TLB and translation
//! block — the NES would be a slideshow. So a rebase touches the alias's
//! atomic offset cell and the cached offsets of the flat entries that read it,
//! and nothing else: not the entry list, not its ordering, not the dispatch
//! table, not the generation counter.
//!
//! # The mapping layer: what answers, and on what terms
//!
//! A region list says *what answers an address*. A [`Mapping`] says *under what
//! terms* — [`Perms`], carried on the placement rather than on the region,
//! because a ROM chip is a ROM chip and whether this bus may write to it is a
//! property of the decode in front of it. Permissions intersect down the tree,
//! so a child of a read-only container is read-only however it was mapped.
//!
//! Three things that look like separate features are this one mechanism:
//!
//! * **A mapping that faults.** A write to a mapping without [`Perms::WRITE`]
//!   raises [`BusError::Protected`] — distinct from [`BusError::BadAccess`],
//!   which is the difference between "you cannot do that here" and "you cannot
//!   do that at all".
//! * **Copy-on-write.** Two spaces map one store, both without
//!   [`Perms::WRITE`]. The first store faults; whoever is driving the machine
//!   gives that side a private copy, [`replace`](TopologyGuard::replace)s the
//!   mapping, and reissues. Nothing here knows what a process is —
//!   [`usermode`](https://docs.rs/rsemu-usermode/latest/rsemu_usermode/) builds `fork` out of exactly this.
//! * **One address, two chips.** The flattener resolves reads and writes
//!   **separately**: the highest-priority mapping that permits reads need not
//!   be the one that permits writes. A Master System's slot 2 reads a ROM bank
//!   and writes the on-cartridge RAM `$FFFC` bit 3 switched in — two
//!   overlapping mappings with complementary permissions, and no new region
//!   kind. [`Region::split`] remains the terser spelling for the narrower case
//!   where the two halves are two [`MemOps`] at one address rather than two
//!   stores.
//!
//! With every mapping [`Perms::RWX`] — every machine that has never mentioned
//! permission — both directions resolve to the same winner, and every entry is
//! the shape it always was.
//!
//! ## And for whom
//!
//! [`Perms`] is *what* may be done at an address. The other half of a
//! mapping's terms is *by whom*: [`Masters`], a filter on the security state,
//! privilege level and identity an access was made with. It is what a bus
//! fabric's access-control block is — the RP2350's ACCESSCTRL, a TrustZone
//! peripheral bridge — and it lives where permissions do and for their
//! reason: the device behind it is the same device whoever may reach it.
//!
//! [`Mapping::with_masters`] states it, [`TopologyGuard::admit`] changes it,
//! and flattening folds every filter between the root and a leaf into that
//! leaf's own [`AccessConstraints`], which each access path checked already
//! for "secure only" and "privileged only". So a filter costs an access
//! nothing it was not paying, a refused access is [`BusError::BadAccess`]
//! before the region is called, and memory behind one stops being host
//! memory until the filter is lifted. Changing one is a retopology.
//!
//! # A fetch is not a load, and [`Perms::EXEC`] is where that matters
//!
//! [`Perms::EXEC`] was carried and unenforced for a long time, and the reason
//! was never cost: by the time an access arrived here it was *a read of some
//! width at some address*, and nothing in that tuple said which of the guest's
//! two reasons for reading had produced it. So the master says.
//! [`MemAttrs::purpose`] carries an [`AccessPurpose`], a read marked
//! [`AccessPurpose::FETCH`] is checked for [`Perms::EXEC`] instead of
//! [`Perms::READ`], and everything else is unchanged.
//!
//! Three decisions are worth stating rather than reading back out of the code.
//!
//! * **A purpose, not a `fetch: bool`.** The distinction the permission check
//!   needs today is fetch-or-not, but the field's neighbours are already
//!   architectural: a hardware page-table walk and a cache-maintenance
//!   operation are separate rows in AArch64's `ESR` and x86's page-fault error
//!   code, and both are reads that a region may legitimately answer
//!   differently. Those are values of one field. Two bools would make
//!   `fetch && walk` a thing you could write.
//! * **`EXEC`, not `RX`.** An execute-only mapping is real — AArch64 permits
//!   `--x` at EL0 and `mprotect(PROT_EXEC)` asks for exactly it — so a fetch
//!   asks for `EXEC` alone. A text segment is [`Perms::RX`], which contains
//!   it, so the ordinary case is unaffected either way.
//! * **A debug access is always a data read.** A monitor disassembling a range
//!   that does not permit execution is a debugger doing its job, and
//!   [`MemAttrs::read_perm`] will not ask for `EXEC` when [`MemAttrs::debug`]
//!   is set. That is the opposite of the write side, where a refused write
//!   *prevents* a side effect and is therefore enforced against a debugger too.
//!
//! **Which masters mark a fetch** — the honest boundary, because a refusal is
//! only worth raising by a core that can deliver it to the guest:
//!
//! | Core | Marks a fetch | Where a refusal lands |
//! | --- | --- | --- |
//! | `cpu-arm-a64` | yes | instruction abort, `ESR_ELx.EC = 0x20/0x21` |
//! | `cpu-arm` (A-profile) | yes | prefetch abort, external fault |
//! | `cpu-arm-v7m` | yes | `BusFault`, escalating to `HardFault` |
//! | `cpu-mips` | yes | `IBE` — bus error (instruction fetch) |
//! | `cpu-riscv` | yes | instruction access fault, cause 1 |
//! | `cpu-x86` | **no** | nowhere: an x86 has no bus-error input, so a refused fetch would silently become open bus rather than a fault. Execute permission on x86 is `NX` in the page tables, which `cpu::x86::paging` already enforces, and adding a bus-level refusal it could not report would trade a missing check for a wrong instruction stream. |
//! | 6502, Z80, SM83, m68k | **no** | nowhere, and nothing asks: no MMU, no execute permission, and a refused access on those buses is open bus. Their boards use [`Perms`] for ROM write protection only. |
//!
//! One limitation, recorded rather than papered over: the flattener resolves a
//! read winner with [`Perms::READ`], so an *execute-only* mapping stacked under
//! a higher-priority readable one loses the fetch to the readable one and the
//! fetch then fails. `flat`'s *Two winners, and why there is no third* has the
//! decision, which was measured rather than inherited: a fetch winner costs
//! +2.2% of a four-byte read, +0.62% of an `nes-ntsc` run and +1.65% of a
//! `riscv-virt` one, and resolving it lazily after a refusal is worse at +5.8%
//! because it stops the read being a tail call. The 4% quoted here before
//! belonged to a different design — a third `EntryKind` variant, not a third
//! leaf.
//!
//! The cost is not why it was declined. There is no `/FETCH` pin: the read and
//! write winners exist because `/RD` and `/WR` are separate signals that real
//! chipsets route separately, while `Perms::EXEC` is a *translation* attribute
//! and a translation resolves to one entry. Falling through would be actively
//! wrong where the shape arises by accident — a PCI memory BAR landed over RAM
//! decodes `Perms::RW`, and a fetch that fell past it would execute the RAM
//! underneath. A board that wants split I/D wants two address spaces.
//!
//! # Three paths ask this question, and they are held together by a test
//!
//! A fetch reaches the permission check three different ways, and only the
//! first of them is an actual access:
//!
//! * **The interpreter's fetch.** A read carrying [`AccessPurpose::FETCH`],
//!   answered from the leaf it lands on. It is the oracle. (Since the access
//!   path was shortened the leaf is consulted in one of three places — its
//!   precomputed quick set for a plain store, `FlatLeaf::read_value` for
//!   everything else, or a copy of that quick set in a master's
//!   [`AccessCache`] — and all three ask [`MemAttrs::read_perm`] of
//!   permissions that come from the one `FlatLeaf::perms`, so this is still
//!   one path for the purpose of this list.
//!   `a_quick_load_is_the_load_the_span_loop_makes` and
//!   `an_access_cache_is_the_space_to_its_master` hold them to each other,
//!   refused fetches included.)
//! * **The JIT's software TLB.** `jit::Tlb::fill` caches a page's resolution
//!   and the slow path then never sees it again, so its fetch set is filled
//!   only for a leaf that carries [`Perms::EXEC`]. (Nothing fills that set
//!   today — neither `Exec::refresh_shadow` caches a fetch, because no backend
//!   inlines one — so the arm is there to be correct when one does.)
//! * **A translating engine's lifter.** This is the one that is not obvious. An
//!   engine admits a block on the *MMU* translation — `Exec::translate_fetch`
//!   on a64, `Exec::translate(.., Access::Fetch, ..)` on RISC-V — and then
//!   reads the instruction words with [`MemAttrs::DEBUG`], because a lift reads
//!   up to sixty-four instructions ahead of the guest and must not pop a FIFO
//!   on the way. A debug read is a data read by design ([`MemAttrs::read_perm`]
//!   ignores the purpose when [`MemAttrs::debug`] is set), so neither half of
//!   that asks about [`Perms::EXEC`], and a block once ran out of a mapping
//!   whose fetch the interpreter refused. The two questions are now asked
//!   separately: `jit::executable_run` says whether the bytes may be fetched
//!   and the read still says nothing about it. A refusal ends the lift at that
//!   word, which leaves the interpreter standing on the instruction it would
//!   have aborted on — so the abort, the PC and the syndrome are the
//!   interpreter's rather than a second implementation of them.
//!
//!   It costs nothing per block *entry*: the probe happens once per
//!   translation, memoised over the flat entry, and a cached block re-enters
//!   without touching it. That is sound because a permission change is a
//!   retopology, and `Frontend::epoch` already drops every block lifted before
//!   it.
//!
//! Nothing in the type system makes the three agree, so
//! `jit::tlb`'s `the_three_paths_that_gate_a_fetch_agree_page_for_page` asks
//! all three about one fixture, and each engine has a differential fixture
//! that runs a non-executable mapping under the interpreter and under both
//! translating engines and compares every architectural column.
//!
//! **The fault does not resolve itself.** It cannot: the access holds the
//! space's read guard and resolving means a retopology, which is the lock
//! inversion this module's ladder exists to forbid. So a permission fault
//! leaves the space, exactly as a page fault leaves a CPU, and comes back as a
//! reissued access once whoever handled it is somewhere a
//! [`TopologyGuard`] may be taken.
//!
//! # Why a guard, and not `&mut self`
//!
//! Topology used to take `&mut self`, which made the distinction above
//! borrow-checker enforced for free. It also made the design unusable: a PCI
//! BAR write remaps memory *from inside the device's own MMIO write handler*
//! (`ROADMAP.md` §4.7), device methods take `&self`, and once a machine has
//! wrapped a space in an `Arc` and handed clones to its bus masters (§4.4's
//! `Initiator`) nothing can ever borrow it mutably again. Hot-plug and BAR
//! moves were impossible by construction.
//!
//! The mutable half of a space therefore lives behind one [`RwLock`] at
//! [`LockRank::TOPOLOGY`], and the rebase/retopology distinction stays in the
//! type system as *which guard* the caller has to be holding:
//!
//! - [`AddressSpace::rebase`] and every access take a **read** guard
//!   ([`SpaceView`]), so a cheap window slide still provably cannot touch
//!   topology — a `SpaceView` has no method that can.
//! - [`AddressSpace::topology`] takes the **write** guard
//!   ([`TopologyGuard`]) and is the only route to
//!   [`map`](TopologyGuard::map), [`unmap`](TopologyGuard::unmap),
//!   [`remap`](TopologyGuard::remap) and [`rebuild`](TopologyGuard::rebuild).
//!   One acquisition covers a whole batch of maps.
//!
//! `map` is reachable only by naming `topology()`, so a retopology is as
//! explicit and as greppable as `&mut self` was — and callable from `&self`.
//!
//! # A remap from a write handler goes through `Deferred`
//!
//! [`LockRank::TOPOLOGY`] sits **above** [`LockRank::BUS`] and
//! [`LockRank::DEVICE`], because the ladder runs in the direction calls travel:
//! a retopology may call down into buses and devices, never the reverse. A CPU
//! holds a `BUS`-ranked lock across the accesses it issues, and the access path
//! itself holds this space's topology lock for reading — so a handler that
//! reached back for the *write* guard would invert the ladder and, on a
//! threaded backend, deadlock against a concurrent retopology that is waiting
//! for that same `BUS` lock.
//!
//! That is not left to good intentions. Acquiring the write guard while an
//! access is in flight is a lock-order violation, and
//! [`LockRank::enter`](crate::sync::LockRank::enter) panics on it in
//! debug builds naming both ranks — whether or not a CPU's `BUS` lock is also
//! held, because the access path's own read guard is already recorded at
//! `TOPOLOGY` and `TOPOLOGY <= TOPOLOGY` fails the strictly-increasing rule.
//! Under the `single` backend the lock itself catches the re-entry in release
//! builds too.
//!
//! The supported spelling is [`Deferred`](crate::device::Deferred): the
//! handler pushes the remap and returns, its critical section is released, and
//! whoever drove the access drains the queue.
//!
//! ```
//! use std::sync::Arc;
//!
//! use rsemu_core::device::Deferred;
//! use rsemu_core::space::{AddressSpace, MappingId};
//!
//! // Inside a BAR write handler: queue the remap, do not perform it.
//! fn bar_written(space: &Arc<AddressSpace>, bar: MappingId, base: u64, q: &mut Deferred) {
//!     let space = Arc::clone(space);
//!     q.push(move || {
//!         // Runs after the handler returned and the access released its
//!         // read guard, so `TOPOLOGY` is the outermost lock again.
//!         let _ = space.topology().remap(bar, base);
//!     });
//! }
//! ```
//!
//! Two *different* spaces cannot have their topology guards open at once
//! either: the same rank twice is a violation, so a cross-space retopology is
//! two sequential guards rather than one atomic step. That is a real
//! limitation and it is deliberate — the alternative is a rank per space, which
//! is no ladder at all.
//!
//! # What one access costs, and which master should not pay it
//!
//! `benches/space_access.rs` times this module alone, in the shapes the
//! interpreters call it. An [`AddressSpace::read`] of plain memory is four
//! things in a row, and on the host that benchmark was written on they cost:
//!
//! | | ns |
//! | --- | --- |
//! | the topology read guard, taken and dropped | 7.7 |
//! | finding the entry ([`FlatView::find`]'s bucket index) | under 1 |
//! | deciding there is nothing to decide (the leaf's quick set) | about 1 |
//! | the store's own bounds check and byte loads | about 2 |
//!
//! The guard is two thirds of it and is not negotiable for a *shared* path:
//! it is what a retopology excludes accesses with (see "Why a guard", above),
//! it is a locked instruction pair on one word whatever is done between them,
//! and a last-hit cache kept in the space to avoid it would be one word
//! written by every master at once. So the rest of the path was shortened
//! until the guard was what remained — 14 ns a fetch to 11.7 — and the
//! guard is avoided where it legally can be, which is in state a master owns:
//!
//! * [`AccessCache`] — the space's plain stores, as of one generation, held by
//!   one master. `cache.read(space, ..)` and `cache.write(space, ..)` are
//!   [`AddressSpace::read`] and [`AddressSpace::write`], result for result and
//!   effect for effect, at 2.4 ns a fetch, 2.6 a load and 3.5 a store where
//!   the space's own are 11.5, 11.6 and 11.1; anything that is not a plain
//!   store is handed to the space unchanged, for about a nanosecond.
//!   **A CPU core should hold one, and one is enough**: it remembers where
//!   each kind of access landed last, so fetches, loads and stores do not
//!   disturb one another, and [`AccessCache::span_at`] hands out the region
//!   itself ([`AccessSpan`]) to a holder that will read several values of it.
//!   `cache`'s module docs have the argument for why it is the same access
//!   and what "current" means for it.
//! * [`ReadCache`] — the older, page-granular, read-only form, for a holder
//!   that wants a [`DirectSpan`] to keep. A hit costs what an `AccessCache`'s
//!   does; what it adds is a table that three hot pages can still collide
//!   in, which its docs describe.
//! * [`SpaceView`] — one guard held across a burst (a DMA transfer, a dump):
//!   4.1 ns a fetch with the guard amortised away.
//!
//! ## Through a filter
//!
//! A master whose space is nothing but one device that judges every access
//! and forwards it to a second space — the STM32 Firewall's `bus` region is
//! the case — has no plain store in its space, so neither cache has anything
//! to hold. A filter can say where its judgement is a formality: its
//! [`MemOps::transparency`] publishes the ranges ([`Clear`]) in which it
//! would let an access through and change nothing, and in a space made with
//! [`AddressSpace::into_shared`] both caches then reach the memory behind the
//! filter directly there. A change of what is clear, a retopology behind the
//! filter and a monitor registration there all bump this space's generation,
//! so a holder of a generation — every cache, a kept [`DirectSpan`], a JIT's
//! TLB, an IR lift's memory helpers — needs nothing new to stay exact. The
//! `passage` module has the contract both sides keep.
//!
//! # Where this module's time actually goes
//!
//! `benches/a64_linux_boot.rs`'s profile has had a row reading *"the address
//! space and the software TLB — 18.4%"* since the first one was taken, and
//! three rounds fixed things inside it without ever splitting it. Split, over
//! twenty guest seconds of an arm64 Linux boot, `engine = "jit-host"`,
//! callgrind with `--smc-check=all-non-file`, against 154 233 793 guest
//! instructions retired:
//!
//! | | host instructions | share | per guest instruction |
//! | --- | --- | --- | --- |
//! | **the whole profile** | 44 177 938 181 | 100% | 286.4 |
//! | the value-typed **read** path (`AddressSpace::read` → `read_span_driven` → `FlatLeaf::read`) | 3 823 506 005 | 8.65% | 24.8 |
//! | the inlined store's bookkeeping (`jit::Tlb::note_fast_store`, mostly `RamStore::mark_dirty`) | 1 100 637 360 | 2.49% | 7.1 |
//! | the **bulk** transfer path (`FlatLeaf::write`, under `write_bytes`) | 635 354 676 | 1.44% | 4.1 |
//! | the per-block TLB resync (`jit::Tlb::sync`) | 634 833 473 | 1.44% | 4.1 |
//! | filling a TLB entry (`jit::Tlb::fill`, the flat-view probe) | 368 655 475 | 0.83% | 2.4 |
//! | the value-typed **write** path (`AddressSpace::write` → `FlatEntry::write_value`) | 353 418 649 | 0.80% | 2.3 |
//! | everything else in `space` and `jit::tlb` | 14 270 610 | 0.03% | 0.1 |
//! | **the row, as a rate** | **6 930 676 248** | **15.69%** | **44.9** |
//! | zeroing a gigabyte of guest RAM at reset (`RamStore::fill`) | 1 481 356 471 | 3.35% | *not a rate* |
//!
//! Five things in that are worth stating rather than leaving to be re-derived.
//!
//! **The inlined fast path is not in this row at all, and it is a tenth of
//! it.** A load or store the backend inlines runs inside the generated block,
//! which callgrind attributes to the anonymous mapping: 3 544 286 628 host
//! instructions, 8.02% of the profile, for *all* the code the JIT emitted.
//! `jit::x86::compile`'s `probe` is **twenty-two** of those instructions
//! before the `mov` that is the access — the roadmap's "mask, compare, add,
//! load" plus an alignment test, a tag to build and three ways out to the slow
//! path — so 32 704 857 inlined accesses are on the order of 750 million, a
//! fifth of the generated code and **1.7% of the profile**.
//!
//! Against that, the two calls each inlined access still makes are in this
//! row, and the store's is the expensive one: 13 757 967 inlined stores
//! against 1 100 637 360 host instructions in [`jit::Tlb::note_fast_store`] is
//! **eighty host instructions of bookkeeping per twenty-three-instruction
//! store**. Most of it was [`RamStore::mark_dirty`] rounding out a page count
//! it keeps re-deriving and setting up a range loop that runs exactly once. So
//! the interesting number is not the inlined path's length; it is that
//! everything arranged around it costs several times what it does, and that is
//! where a round aimed at *this* row has to look.
//!
//! **The read cost more than the write, on a path with strictly less to do.**
//! The store had had a value-typed route into the leaf since the round that
//! found `SpaceView::write` locating its target twice; the load had not, so it
//! still filled a stack buffer through the span loop and read it back through
//! [`Endian::load`] — which takes a *runtime* length, and therefore a variable
//! shift per byte. Like for like, against a `Region::ram`, four bytes: **356
//! host instructions to read and 256 to write**, and 15.1 ns against 13.7. The
//! read now takes the same shape: 190 instructions and 13.0 ns.
//!
//! **The reads are not the guest's loads.** 18.9 million of those were served
//! inline. What arrives here is what a plan cannot cover, and on this board
//! that is dominated by the **page-table walk**: `cpu::arm::a64::mmu::walk`
//! reads eight-byte descriptors through this module, which is why an
//! eight-byte read is worth its own arm.
//!
//! **A row's name is not its cost.** Two of these are called far more often
//! than the thing they are named after happens, and the call counts are what
//! say so — 12 023 254 value reads, 1 301 179 value writes, 13 757 967 inlined
//! stores, and **30 075 820** resyncs, which is *twice per block*. So the
//! resync row is 21 instructions per call for a function whose body is
//! usually a sixteen-byte compare, and almost none of it is the flush its
//! name suggests; [`jit::Tlb::sync`] has the number that settles that. By the
//! same count the write row is not the guest's stores either: 1.3 million
//! value writes against 19 328 calls to
//! [`AddressSpace::write_bytes`](AddressSpace::write_bytes) that moved 300-odd
//! megabytes between them, and it was the *bulk* path that dominated.
//!
//! **[`RamStore::fill`] is a startup cost and is excluded from the rate.** It
//! is one call: the board zeroing a gigabyte of guest RAM, a byte at a time,
//! because the cells are [`AtomicU8`](core::sync::atomic::AtomicU8) and
//! nothing may widen an atomic store. It is the largest single number in the
//! table and it happens once.
//!
//! ## What the round that took that measurement then did
//!
//! Four changes, each aimed at a row above and at nothing else. The same
//! twenty guest seconds, the same 154 233 793 guest instructions retired, the
//! same 14 284 095 blocks and the same `Machine::state_hash`:
//!
//! | | before | after |
//! | --- | --- | --- |
//! | **the whole profile** | 44 177 938 181 | **41 013 034 205** (−7.16%) |
//! | the read path, per read (12 023 254 of them) | 318 | **217** |
//! | `jit::Tlb::note_fast_store`, per inlined store (13 757 967) | 80.0 | **62.0** |
//! | the bulk write path (`FlatLeaf::write`, 19 328 transfers) | 635 354 676 | **219 625 356** |
//! | the per-block resync (`jit::Tlb::sync`, 30 075 820 calls) | 634 833 473 | **4 877 397** |
//! | **the row, as a rate** | 44.9 per guest instruction | **28.5** |
//!
//! * [`RamStore::read_value`] and the leaf and entry paths that carry a width
//!   down to it, so a load stops staging bytes on the stack. Four bytes
//!   through a `Region::ram`: 356 host instructions to 190.
//! * [`RamStore::read_at`] and `write_at` sliced once rather than indexed per
//!   byte, which is what the bulk row is: a 16 KiB DMA transfer was paying a
//!   bounds check per byte.
//! * [`RamStore::mark_dirty`] split so the one-page case — every guest store —
//!   is a shift, a compare and a bit test, with the page count kept rather
//!   than divided for.
//! * [`jit::Tlb::sync`]'s equal case inlined, leaving the flush out of line.
//!
//! In wall clock the whole boot went from 2.426 s to 2.309 s, interleaved and
//! pinned on one core, best of nine — **−4.8%**. Three such runs on a machine
//! with five other agents on it gave −3.5%, −4.0% and −4.8%, so the effect is
//! about four per cent and the spread is the host, not the change; a fourth
//! run taken while a callgrind and a long run were competing for the same box
//! measured −1.4% and is worth nothing. Either way it is less than the −7.16%
//! of host instructions, which is the ordinary gap between an instruction
//! count and a workload whose limit is branches and memory rather than issue
//! width.
//!
//! ## What is left, with its number, so the next round starts here
//!
//! * **[`RamStore::fill`], 1 481 356 471 host instructions.** The largest
//!   single number in the whole table and it is one call. It is also the one
//!   place the sanctioned RAM host-pointer `unsafe` would plainly buy
//!   something — a `memset` instead of a gigabyte of relaxed byte stores — and
//!   it is a startup cost, so it never shows up in a rate. Whoever wants it
//!   should say which of those two facts they are acting on.
//! * **[`jit::Tlb::fill`], 368 655 475 over 1 509 220 fills — 244 each.** A
//!   flat-view probe, then a linear `Arc::ptr_eq` scan of the store table to
//!   intern the store. Amortised over roughly ten accesses per fill, which is
//!   why it was not touched.
//! * **The flush that this board does not do.** `jit::Tlb::sync`'s note has
//!   the argument: the stamp window is 128 guest translation generations and
//!   an arm64 Linux boot leaves it only a few hundred times in twenty seconds,
//!   so the flush is 4 877 397 instructions in total. A RISC-V supervisor
//!   moves its translation generation on every `SRET`; nobody has profiled
//!   `riscv-virt` for this, and the answer there could be completely
//!   different.
//! * **30 075 820 calls to [`AddressSpace::generation`]** — one atomic load
//!   each, made by `cpu::arm::a64::exec`'s `mem_plan` to build the [`Epoch`]
//!   it then compares. The comparison is now inlined and nearly free; the
//!   argument to it is not, and it is read afresh twice per block from outside
//!   this module.
//!
//! [`Epoch`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Epoch.html
//! [`jit::Tlb::fill`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Tlb.html#method.fill
//!
//! [`Endian::load`]: crate::value::Endian::load
//! [`jit::Tlb::note_fast_store`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Tlb.html#method.note_fast_store
//! [`jit::Tlb::sync`]: https://docs.rs/rsemu-jit/latest/rsemu_jit/struct.Tlb.html#method.sync
//!
//! # `unsafe`
//!
//! None. `ROADMAP.md` §0 sanctions "the RAM host-pointer fast path" as one of
//! six places `unsafe` may be re-enabled; this module does not spend it. See
//! [`RamStore`] for what is used instead and what it costs.
//!
//! # What is deliberately not here yet
//!
//! - **The software TLB** (§4.1's last paragraph). It sits *above* this module,
//!   between a CPU and its space, because it is per-CPU state and this is not.
//!   Everything it needs exists: [`AddressSpace::generation`] to invalidate on,
//!   [`AddressSpace::locate`] to fill from, and a write path that records dirty
//!   pages rather than relying on host signals, which wasm does not have.
//! - **Guest-physical / guest-virtual newtypes.** `CLAUDE.md` wants them
//!   distinct, and they will be — but which of the two a given space is
//!   addressed by is a property of the master, not of the space, so the newtypes
//!   belong with the MMU that translates between them. Addresses here are plain
//!   `u64`.
//! - **A retopology that reaches for the safe point on its own.** The protocol
//!   itself now exists — [`Scheduler::stop_the_world`] is §4.7's generation
//!   counter and per-CPU exit flag — but nothing in this module calls it, so a
//!   retopology racing a running CPU still costs that CPU a
//!   [`BusError::Retry`] rather than a stall. The lock is what makes that
//!   *correct*; stopping the world first is what would make it free. A caller
//!   that cares can already take the guard around its own remap, which is what
//!   a snapshot does.
//!
//! [`Scheduler::stop_the_world`]: crate::sched::Scheduler::stop_the_world
//!
//! [`LockRank::TOPOLOGY`]: crate::sync::LockRank::TOPOLOGY
//! [`LockRank::BUS`]: crate::sync::LockRank::BUS
//! [`LockRank::DEVICE`]: crate::sync::LockRank::DEVICE

mod attrs;
mod bridge;
mod buslock;
mod cache;
mod direct;
mod dispatch;
mod flat;
mod monitor;
mod passage;
mod region;
mod store;

/// The memory an idle-loop tracker asks about ([`core::idle`](crate::idle)),
/// read without side effect.
impl crate::idle::Memory for AddressSpace {
    fn value(&self, addr: u64, width: u8) -> Option<u64> {
        Width::from_bytes(u64::from(width)).and_then(|w| self.read(addr, w, MemAttrs::DEBUG).ok())
    }

    fn steady(&self, addr: u64, width: u8) -> bool {
        Width::from_bytes(u64::from(width)).is_some_and(|w| self.steady_read(addr, w))
    }

    fn steady_fetch(&self, addr: u64, width: u8) -> bool {
        Width::from_bytes(u64::from(width)).is_some_and(|w| self.steady_fetch(addr, w))
    }

    fn kind(&self, addr: u64, width: u8) -> crate::idle::StoreKind {
        Width::from_bytes(u64::from(width))
            .map_or(crate::idle::StoreKind::Other, |w| self.store_kind(addr, w))
    }

    fn ram_holds(&self, addr: u64, bytes: &[u8]) -> bool {
        self.try_view().is_some_and(|v| v.ram_holds(addr, bytes))
    }
}

#[cfg(test)]
mod tests;

pub use attrs::{
    AccessConstraints, AccessPurpose, EraseBlocks, FlashLayout, Masters, MemAttrs, MemOps,
    MemResult, Perms, RequesterId,
};
pub use bridge::{BridgePort, BridgeTiming};
pub use buslock::{BusLock, BusLockGuard};
pub use cache::{AccessCache, AccessSpan, Aliasing};
pub use direct::{DirectSpan, ReadCache};
pub use dispatch::{Dispatch, DispatchEntry, DispatchPolicy};
pub use flat::{EntryKind, FlatEntry, FlatLeaf, FlatTarget, FlatView, RegionId};
pub use monitor::{
    ExclusiveMonitor, MAX_GRANULE_SHIFT, MIN_GRANULE_SHIFT, MONITOR_SLOTS, MonitorId, MonitorSlot,
};
pub use passage::{Clear, Through, Transparency};
pub use region::{
    Alias, AliasId, CombinePolicy, Container, Mapping, MappingId, Region, RegionKind, RegionRef,
    RomWrite,
};
pub use store::{DEFAULT_PAGE_BITS, HOST_PAGE, RamStore, RomStore};

use crate::error::{BusError, Error};
use crate::sync::{LockRank, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use crate::value::{Endian, Width};
use ::core::sync::atomic::{AtomicU64, Ordering};
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use flat::RebaseIndex;

/// What an access to an address with nothing mapped at it does.
///
/// Not a style preference: a 6502 reading unmapped space sees the last value
/// on the bus, an ARM system bus raises an abort, and a PC ISA read returns
/// `0xFF`. Guessing `0xFF` everywhere is exactly the guesswork this type
/// exists to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UnassignedAction {
    /// Raise [`BusError::Unassigned`], which the CPU turns into an exception.
    #[default]
    Fault,
    /// Reads return all-ones; writes are discarded.
    ReadAsOnes,
    /// Reads return zero; writes are discarded.
    ReadAsZeros,
    /// Reads return the last byte the *master* drove
    /// ([`MemAttrs::bus`](crate::space::MemAttrs::bus)); writes are
    /// discarded.
    ///
    /// What a board with no bus-error line and no pull-ups actually does. On a
    /// NES this is load-bearing rather than cosmetic: software reads `$4000`
    /// expecting `$40` back, and a DMC DMA that steals a cycle changes the
    /// answer.
    OpenBus,
}

/// The per-space unassigned-access policy: what happens, and whether it is
/// counted.
///
/// `ROADMAP.md` §4.1 lists "fault / read-as-ones / read-as-zeros / log". Log is
/// treated here as orthogonal to the other three rather than a fourth
/// alternative — "read as ones, and tell me about it" is the configuration
/// anyone debugging a machine actually wants, and "log, and then do what?" has
/// no answer otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct UnassignedPolicy {
    /// What the access does.
    pub action: UnassignedAction,
    /// Whether to record it in the space's [`UnassignedLog`].
    pub log: bool,
}

impl UnassignedPolicy {
    /// Fault, silently.
    pub const FAULT: UnassignedPolicy = UnassignedPolicy {
        action: UnassignedAction::Fault,
        log: false,
    };
    /// Read as all-ones — an open bus with pull-ups, and the ISA convention.
    pub const ONES: UnassignedPolicy = UnassignedPolicy {
        action: UnassignedAction::ReadAsOnes,
        log: false,
    };
    /// Read as zero.
    pub const ZEROS: UnassignedPolicy = UnassignedPolicy {
        action: UnassignedAction::ReadAsZeros,
        log: false,
    };
    /// Read back whatever the master last drove — a bus with nothing on it.
    pub const OPEN_BUS: UnassignedPolicy = UnassignedPolicy {
        action: UnassignedAction::OpenBus,
        log: false,
    };

    /// The same policy, counted in the space's log.
    #[must_use]
    pub const fn logged(mut self) -> Self {
        self.log = true;
        self
    }
}

/// How many distinct pages [`AddressSpace::unassigned_pages`] remembers.
pub const UNASSIGNED_PAGES_KEPT: usize = 1024;

/// A running tally of accesses that hit nothing.
///
/// Debug accesses are deliberately excluded: a monitor walking a machine's
/// address space must not move a counter that a person is reading
/// (`ROADMAP.md` §15, invariant 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct UnassignedLog {
    /// How many unassigned accesses have been made.
    pub count: u64,
    /// The address of the most recent one.
    pub last_addr: u64,
    /// Whether the most recent one was a write.
    pub last_was_write: bool,
}

/// Everything about a space that a retopology changes, under one lock.
///
/// One struct so that one acquisition covers all of it: a flat view that
/// disagreed with the mapping list it was built from, or a dispatch table that
/// indexed a flat view it had never seen, is precisely the derived-cache bug
/// invariant 3 exists to prevent.
#[derive(Debug)]
struct Topology {
    root: Vec<(MappingId, Mapping)>,
    next_id: u64,
    flat: FlatView,
    /// The part of `flat` a master may keep: its plain stores, and nothing
    /// that could be a device. Shared out by [`AddressSpace::quick_map`] to
    /// each [`AccessCache`], and replaced — never edited — on a retopology.
    quick: Arc<cache::QuickMap>,
    /// The entries of `flat` that are filters publishing a [`Transparency`]
    /// (`passage`), in entry order. Almost always empty, and then the space
    /// is exactly what it was without them.
    passages: Vec<passage::Passage>,
    dispatch: Option<Dispatch>,
    rebase_index: RebaseIndex,
    /// Set when `root` has changed and the derived state has not caught up.
    ///
    /// Only ever true *while a [`TopologyGuard`] is open*, which is the whole
    /// point: the guard excludes every reader, so nothing can observe the
    /// disagreement, and the flatten happens once when the guard closes rather
    /// than once per mapping. See [`TopologyGuard`] for why that matters.
    dirty: bool,
}

impl Topology {
    /// [`SpaceView::locate`], on the topology itself, so that the access path
    /// can ask it of a bare `&Topology` — see [`Access`] for why it runs on
    /// one.
    ///
    /// `inline(always)`, and [`FlatView::find`] under it: `CLAUDE.md` allows
    /// `#[inline]` on a hot-path accessor and nothing stronger, so the
    /// stronger form owes a reason, and it is the one [`RamStore::read_value`]
    /// gives. This is the first half of every access; with a plain `#[inline]`
    /// LLVM made it a call or not according to how many callers the *binary*
    /// had, and the same source measured 11.3 ns a fetch in one benchmark
    /// build and 14.2 in the next, which had three more cases in it.
    #[inline(always)]
    fn locate(&self, addr: u64) -> Option<usize> {
        if let Some(d) = &self.dispatch {
            match d.lookup(addr) {
                Some(DispatchEntry::Unassigned) => return None,
                Some(DispatchEntry::Mapped(i) | DispatchEntry::Direct(i)) => {
                    return Some(i as usize);
                }
                // Sub-page, or above the table's reach: fall through.
                Some(DispatchEntry::SubPage) | None => {}
            }
        }
        self.flat.find(addr)
    }
}

/// One address space: the view of memory that one bus master has.
///
/// Per-master, deliberately. The CPU's view is not the DMA engine's view is not
/// the GPU's view, and a machine whose devices share one global "memory" cannot
/// express an IOMMU, a bridge window, or a cartridge that sees a different bus
/// than the CPU does.
///
/// `Send + Sync`, and *every* method takes `&self`: a space is meant to be
/// shared through an `Arc` between the CPUs that execute from it and the
/// devices that initiate accesses on it, and to stay retopologisable
/// afterwards. Topology lives behind an [`RwLock`] at
/// [`LockRank::TOPOLOGY`](crate::sync::LockRank::TOPOLOGY) — see the
/// [module docs](self) for which guard does what, and why a remap from inside
/// an MMIO handler has to be deferred.
#[derive(Debug)]
pub struct AddressSpace {
    // Immutable after construction: set only by the `with_*` builders, which
    // take `self` by value, so no lock guards them and the access path can read
    // them without one.
    name: String,
    bits: u32,
    endian: Endian,
    unassigned: UnassignedPolicy,
    combine: CombinePolicy,
    dispatch_policy: DispatchPolicy,
    topo: RwLock<Topology>,
    /// The reservation table every core on this space shares.
    ///
    /// Inline rather than boxed: the store path reads its first word on every
    /// store in the machine, and behind a `Box` that was a second dependent
    /// load worth about a nanosecond a store. The two kilobytes of slot table
    /// are boxed *inside* it instead, because a store with nothing outstanding
    /// never reads them.
    monitor: ExclusiveMonitor,
    // Outside the lock on purpose: a derived cache validating itself wants the
    // generation *without* acquiring anything, which is the whole point of
    // having a generation counter.
    generation: AtomicU64,
    unassigned_count: AtomicU64,
    unassigned_last: AtomicU64,
    unassigned_last_write: AtomicU64,
    /// Every 4 KiB page an unassigned access touched, with how many, when
    /// logging is on: what a board's bring-up needs is the *list* of holes,
    /// not the last one.
    unassigned_pages: Mutex<alloc::collections::BTreeMap<u64, u64>>,
    /// The bus lock every master on this space contends for.
    ///
    /// **Last, deliberately.** Nothing on the read or write path reads it, so
    /// its only possible cost to an ordinary access is having moved a field
    /// that *is* on that path — `monitor`'s summary word above all — onto a
    /// different cache line. At the end of the struct it moves nothing.
    bus_lock: BusLock,
    /// This space's own handle, when it was made shared by
    /// [`AddressSpace::into_shared`]; empty otherwise.
    ///
    /// What a [`Transparency`] needs to bump this space's generation when
    /// it changes, so a space without it never builds anything from a
    /// passage (`passage`). After `bus_lock`, for `bus_lock`'s reason.
    this: Weak<AddressSpace>,
    /// The transparencies forwarding into this space, told when it is
    /// retopologised, gains a monitor registration, or is dropped.
    watchers: Mutex<Vec<Weak<Transparency>>>,
    /// The last map [`quick_map`](AddressSpace::quick_map) built from this
    /// space's passages, with the generation it was built under. Derived.
    passing: Mutex<Option<(u64, Arc<cache::QuickMap>)>>,
}

impl AddressSpace {
    /// A new, empty space of `bits` address bits.
    ///
    /// # Panics
    ///
    /// If `bits` is 0 or greater than 64.
    #[must_use]
    pub fn new(name: impl Into<String>, bits: u32) -> Self {
        assert!(bits > 0 && bits <= 64, "address width out of range");
        AddressSpace {
            name: name.into(),
            bits,
            endian: Endian::Little,
            unassigned: UnassignedPolicy::FAULT,
            combine: CombinePolicy::Priority,
            dispatch_policy: DispatchPolicy::Flat,
            topo: RwLock::with_rank(
                LockRank::TOPOLOGY,
                Topology {
                    root: Vec::new(),
                    next_id: 1,
                    flat: FlatView::default(),
                    quick: Arc::default(),
                    passages: Vec::new(),
                    dispatch: None,
                    rebase_index: RebaseIndex::new(),
                    dirty: false,
                },
            ),
            monitor: ExclusiveMonitor::new(),
            generation: AtomicU64::new(1),
            unassigned_count: AtomicU64::new(0),
            unassigned_last: AtomicU64::new(0),
            unassigned_last_write: AtomicU64::new(0),
            unassigned_pages: Mutex::with_rank(LockRank::LEAF, alloc::collections::BTreeMap::new()),
            bus_lock: BusLock::new(),
            this: Weak::new(),
            watchers: Mutex::with_rank(LockRank::LEAF, Vec::new()),
            passing: Mutex::with_rank(LockRank::LEAF, None),
        }
    }

    /// Share the space, as a machine does: an `Arc` that also knows itself.
    ///
    /// Equivalent to `Arc::new(space)` in every respect but one. A filter
    /// region whose accesses can pass straight through to the memory behind
    /// it ([`Transparency`]) has to be able to bump the generation of the
    /// spaces it is mapped in, and for that it needs their handles; a space
    /// made shared this way can hand its own over, and so lets its masters'
    /// caches serve the memory behind such a filter directly. A space shared
    /// with `Arc::new` still sends every access through the filter, which is
    /// always correct and only slower.
    #[must_use]
    pub fn into_shared(self) -> Arc<AddressSpace> {
        Arc::new_cyclic(|this| {
            let mut space = self;
            space.this = Weak::clone(this);
            space
        })
    }

    /// Tell `watcher` when this space's plain stores change: on every
    /// retopology, on a monitor registration through [`MonitorSlot::new`],
    /// and when the space is dropped.
    pub(crate) fn watch(&self, watcher: Weak<Transparency>) {
        let mut list = self.watchers.lock();
        list.retain(|w| w.strong_count() != 0);
        if !list.iter().any(|w| w.ptr_eq(&watcher)) {
            list.push(watcher);
        }
    }

    /// Invalidate whatever the watching transparencies' spaces built on
    /// this one.
    fn notify_watchers(&self) {
        self.notify_watchers_at(0);
    }

    /// [`notify_watchers`](AddressSpace::notify_watchers), `depth` passages
    /// down a chain of them (`passage`, "Generations").
    fn notify_watchers_at(&self, depth: u32) {
        let watchers: Vec<Arc<Transparency>> = self
            .watchers
            .lock()
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        for w in &watchers {
            w.invalidate_at(depth);
        }
    }

    /// Set what happens on an access to an unmapped address.
    #[must_use]
    pub fn with_unassigned(mut self, policy: UnassignedPolicy) -> Self {
        self.unassigned = policy;
        self
    }

    /// Set the byte order used to decode an access that hit nothing.
    ///
    /// Mapped accesses always use their own region's byte order; this is only
    /// the fallback.
    #[must_use]
    pub fn with_endian(mut self, endian: Endian) -> Self {
        self.endian = endian;
        self
    }

    /// Set how overlapping root-level mappings are resolved.
    ///
    /// [`CombinePolicy::Priority`] unless the machine is an open-bus system
    /// that genuinely wire-ORs.
    #[must_use]
    pub fn with_combine(mut self, combine: CombinePolicy) -> Self {
        self.combine = combine;
        self
    }

    /// Opt in to (or out of) a dense page-granular dispatch table.
    ///
    /// Opt-in per space because the table is real memory: `ROADMAP.md` §4.1
    /// budgets 16 MiB per space for the low 4 GiB, a dozen masters is 200 MiB,
    /// and on `wasm32` it is a chunk of a 32-bit linear memory. See
    /// [`dispatch`](DispatchPolicy) for what this implementation spends
    /// instead.
    ///
    /// Takes effect on the next retopology; use [`TopologyGuard::rebuild`] to
    /// force one.
    #[must_use]
    pub fn with_dispatch(mut self, policy: DispatchPolicy) -> Self {
        self.dispatch_policy = policy;
        self
    }

    /// The space's name, as the machine description gave it.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The **global exclusive monitor**: the reservation table every core on
    /// this space shares.
    ///
    /// A space is one coherence domain, so it is the object that knows what a
    /// sibling's store did to this core's `LR`/`LDXR`. Cores register a slot
    /// through [`MonitorSlot::new`] when they are given the space; every store
    /// that reaches this space consults it, which is where an ordinary store by
    /// another observer breaks a reservation.
    #[inline]
    #[must_use]
    pub fn monitor(&self) -> &ExclusiveMonitor {
        &self.monitor
    }

    /// The **bus lock**: exclusion across the read *and* the write of one
    /// indivisible read-modify-write, for the masters of this space.
    ///
    /// A space is one coherence domain, so it owns this for the same reason it
    /// owns [`monitor`](AddressSpace::monitor) — and it is a different object
    /// for the reason [`BusLock`] opens with:
    /// x86's `LOCK` is pessimistic and unconditional, and cannot be served by
    /// a reservation that is licensed to fail spuriously.
    ///
    /// `space.bus_lock().acquire()` at an instruction boundary, before the
    /// instruction has issued any access; hold the guard until it ends. That
    /// ordering is not advice — it is the invariant that keeps
    /// [`LockRank::BUS_LOCK`] a rank rather than a cycle, because it means no
    /// finer-ranked lock is ever held by a master waiting for the bus.
    ///
    /// Nothing on the access path consults it, so an unlocked store pays
    /// nothing.
    #[inline]
    #[must_use]
    pub fn bus_lock(&self) -> &BusLock {
        &self.bus_lock
    }

    /// Address width in bits.
    #[inline]
    #[must_use]
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// Size of the space in bytes, saturating at [`u64::MAX`] for a 64-bit
    /// space.
    #[inline]
    #[must_use]
    pub fn size(&self) -> u64 {
        if self.bits >= 64 {
            u64::MAX
        } else {
            1u64 << self.bits
        }
    }

    /// The topology generation.
    ///
    /// Every derived cache in the emulator — TLB entries, translation blocks,
    /// direct pointers — records this and throws itself away when it changes
    /// (`ROADMAP.md` §15, invariant 3). A rebase does **not** change it.
    ///
    /// Lock-free on purpose: a cache checking whether it is still valid must
    /// not queue behind the retopology that invalidated it.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    /// Unassigned accesses seen so far, when the policy asks for them to be
    /// logged.
    #[must_use]
    pub fn unassigned_log(&self) -> UnassignedLog {
        UnassignedLog {
            count: self.unassigned_count.load(Ordering::Relaxed),
            last_addr: self.unassigned_last.load(Ordering::Relaxed),
            last_was_write: self.unassigned_last_write.load(Ordering::Relaxed) != 0,
        }
    }

    /// The 4 KiB pages unassigned accesses have touched, lowest first, with
    /// how many accesses each — when the policy logs them. At most
    /// [`UNASSIGNED_PAGES_KEPT`] pages are kept; later new ones are counted in
    /// [`UnassignedLog::count`] only.
    #[must_use]
    pub fn unassigned_pages(&self) -> Vec<(u64, u64)> {
        self.unassigned_pages
            .lock()
            .iter()
            .map(|(page, n)| (*page, *n))
            .collect()
    }

    // -----------------------------------------------------------------
    // The two guards
    // -----------------------------------------------------------------

    /// Open the space for **retopology**: the only route to
    /// [`map`](TopologyGuard::map), [`map_with`](TopologyGuard::map_with),
    /// [`map_with_priority`](TopologyGuard::map_with_priority),
    /// [`unmap`](TopologyGuard::unmap), [`remap`](TopologyGuard::remap) and
    /// [`rebuild`](TopologyGuard::rebuild).
    ///
    /// Takes the write guard, so a batch of maps costs one acquisition and is
    /// atomic with respect to every reader.
    ///
    /// # Where this may be called from
    ///
    /// Machine assembly, a safe point, or a
    /// [`Deferred`](crate::device::Deferred) action — anywhere no access
    /// is in flight. **Not** from inside an MMIO handler: the access that
    /// reached that handler holds this same lock for reading and a CPU holds a
    /// `BUS`-ranked lock above it, so acquiring `TOPOLOGY` there inverts the
    /// ladder. See the [module docs](self) for the deferred spelling.
    ///
    /// # Panics
    ///
    /// In debug builds, if the lock order would be violated — which covers the
    /// inline-remap-from-a-handler mistake, and also a second space's topology
    /// guard opened while this one is held. Under the `single` backend the
    /// lock catches a re-entrant acquisition in release builds too.
    #[must_use]
    pub fn topology(&self) -> TopologyGuard<'_> {
        TopologyGuard {
            space: self,
            topo: self.topo.write(),
        }
    }

    /// [`topology`](AddressSpace::topology), but `None` rather than blocking
    /// when the space is in use.
    ///
    /// For a caller with somewhere else to be — a monitor offering to hot-plug,
    /// a test asserting that a retopology is impossible right now. A failed
    /// try-lock cannot join a deadlock cycle, so this is order-exempt and never
    /// trips the rank check.
    #[must_use]
    pub fn try_topology(&self) -> Option<TopologyGuard<'_>> {
        Some(TopologyGuard {
            space: self,
            topo: self.topo.try_write()?,
        })
    }

    /// Open the space for reading: accesses, lookups, the flattened view.
    ///
    /// Hold one across a burst — a DMA transfer, a debugger dump, a
    /// disassembly — and every access in it sees one consistent topology
    /// instead of re-acquiring per byte and possibly straddling a remap.
    ///
    /// # Panics
    ///
    /// If a retopology holds the space. The read side is acquired
    /// *non-blocking* on purpose: a reader that waited here while holding a
    /// `BUS`-ranked lock would be the other half of the deadlock the ladder
    /// exists to prevent, since a retopology is allowed to take `BUS` locks
    /// underneath `TOPOLOGY`. Access-path callers use [`AddressSpace::read`]
    /// and friends, which turn the same condition into [`BusError::Retry`];
    /// this method is for setup, tests and monitors, where a concurrent
    /// retopology means someone skipped the safe point.
    #[must_use]
    pub fn view(&self) -> SpaceView<'_> {
        self.try_view()
            .expect("address space is being retopologised; use `read`/`try_view` on an access path")
    }

    /// [`view`](AddressSpace::view), but `None` rather than panicking while a
    /// retopology holds the space.
    #[must_use]
    pub fn try_view(&self) -> Option<SpaceView<'_>> {
        Some(SpaceView {
            space: self,
            topo: self.topo.try_read()?,
        })
    }

    /// [`read`](AddressSpace::read) for a master that remembers which flat
    /// entry its last such access landed in: the same read, without the
    /// search for the entry.
    ///
    /// `seat` names an entry by index, and the index is looked up **under
    /// the guard**, in the flat view as it then stands. Nothing checks that
    /// it is the entry the master meant, because nothing needs to: flat
    /// entries do not overlap, so if the entry found holds the access it is
    /// the entry a search for `addr` would have found, and if it does not —
    /// the topology has moved on, the seat was never true — every test on
    /// the way declines it and the read is made as `read` makes it
    /// ([`Access::read_seated`]). A stale seat costs the shortcut.
    ///
    /// Everything `read` does is done: the topology guard is held across the
    /// device's method, which is what keeps a retopology out of a handler
    /// and what the lock order is stated against, and
    /// [`BusError::Retry`] is answered while a retopology holds the space.
    ///
    /// Out of line: the caller is an [`AccessCache`] written into a core's
    /// own load, and this is the part of it that is a call anyway.
    #[inline(never)]
    fn read_in(
        &self,
        seat: &cache::Seat,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        let topo = self.topo.try_read().ok_or(BusError::Retry)?;
        let access = Access {
            space: self,
            topo: &topo,
        };
        if let Some(e) = topo.flat.entry(seat.index) {
            return access.read_seated(e, addr, width, attrs);
        }
        access.read_unseated(addr, width, attrs)
    }

    /// [`read`](AddressSpace::read), also leaving in `seat` the entry the
    /// access landed in — if it landed in one — for
    /// [`read_in`](AddressSpace::read_in) to start from next time. One guard
    /// and one search for both.
    #[inline(never)]
    fn read_seating(
        &self,
        seat: &mut cache::Seat,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        let topo = self.topo.try_read().ok_or(BusError::Retry)?;
        let access = Access {
            space: self,
            topo: &topo,
        };
        if let Some(i) = topo.locate(addr)
            && let Some(e) = topo.flat.entry(i)
        {
            *seat = cache::Seat::of(e, i);
            return access.read_seated(e, addr, width, attrs);
        }
        access.read_straddling(addr, width, attrs)
    }

    /// [`write`](AddressSpace::write) from a remembered entry, as
    /// [`read_in`](AddressSpace::read_in) is `read` from one, and under the
    /// same checks. The exclusive monitor brackets ordinary stores
    /// and skips debug accesses exactly as in `write`.
    #[inline(never)]
    fn write_in(
        &self,
        seat: &cache::Seat,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        let topo = self.topo.try_read().ok_or(BusError::Retry)?;
        let access = Access {
            space: self,
            topo: &topo,
        };
        if let Some(e) = topo.flat.entry(seat.index) {
            return access.write_seated(e, addr, width, value, attrs);
        }
        access.write_unseated(addr, width, value, attrs)
    }

    /// [`write`](AddressSpace::write), also leaving in `seat` the entry the
    /// access landed in, as [`read_seating`](AddressSpace::read_seating)
    /// does for a read.
    #[inline(never)]
    fn write_seating(
        &self,
        seat: &mut cache::Seat,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        let topo = self.topo.try_read().ok_or(BusError::Retry)?;
        let access = Access {
            space: self,
            topo: &topo,
        };
        if let Some(i) = topo.locate(addr)
            && let Some(e) = topo.flat.entry(i)
        {
            *seat = cache::Seat::of(e, i);
            return access.write_seated(e, addr, width, value, attrs);
        }
        access.write_straddling(None, addr, width, value, attrs)
    }

    /// The plain stores of this space as they stand, and the generation they
    /// stand under — what an [`AccessCache`] keeps. `None` while a retopology
    /// holds the space, when there is nothing consistent to hand out.
    ///
    /// The pair is read under one guard, so the generation is the map's own:
    /// a cache that compares it with [`AddressSpace::generation`] and finds
    /// them equal is holding the current map.
    fn quick_map(&self) -> Option<(Arc<cache::QuickMap>, u64)> {
        let topo = self.topo.try_read()?;
        if topo.passages.is_empty() || self.this.strong_count() == 0 {
            return Some((Arc::clone(&topo.quick), self.generation()));
        }
        Some(self.passing_map(&topo))
    }

    /// Where this space's plain RAM answers at more than one address, and
    /// the generation that is true under ([`Aliasing`]). `None` while a
    /// retopology holds the space, when there is nothing consistent to say.
    ///
    /// Not cheap — a walk of the map — and meant to be asked once per
    /// generation by a holder that keeps the answer.
    #[must_use]
    pub fn aliasing(&self) -> Option<Aliasing> {
        let (map, generation) = self.quick_map()?;
        Some(Aliasing::of(&map, generation))
    }

    /// [`quick_map`](AddressSpace::quick_map) for a space with passages:
    /// its own stores and the clear ones behind each passage, built once per
    /// generation and shared by every cache that asks under it.
    ///
    /// The generation is read *after* the passages are adopted and *before*
    /// anything is read through them — see `passage`, "Generations" — so a
    /// change made during the build leaves the map tagged with a generation
    /// that is already stale.
    #[inline(never)]
    fn passing_map(&self, topo: &Topology) -> (Arc<cache::QuickMap>, u64) {
        for p in &topo.passages {
            p.adopt(&self.this);
        }
        let generation = self.generation.load(Ordering::Acquire);
        if let Some((built, map)) = &*self.passing.lock()
            && *built == generation
        {
            return (Arc::clone(map), generation);
        }
        // Not under `passing`: the build takes the attached spaces' guards.
        let map = Arc::new(passage::passing_map(&topo.quick, &topo.passages));
        *self.passing.lock() = Some((generation, Arc::clone(&map)));
        (map, generation)
    }

    // -----------------------------------------------------------------
    // Rebase — the cheap kind of change
    // -----------------------------------------------------------------

    /// Slide an alias's window to `offset`. **Rebase.**
    ///
    /// Takes a *read* guard: this is the operation a cartridge mapper performs
    /// from inside its own MMIO write handler, ~15 000 times a second, while
    /// the CPU thread is running. It stores the new offset in the alias's
    /// atomic cell and refreshes the cached offset of every flat entry that
    /// reads it — one relaxed store each. The flat view, the dispatch table and
    /// the generation counter are untouched, so no TLB and no translation block
    /// is invalidated, and no retopology can be smuggled in this way.
    ///
    /// # Errors
    ///
    /// - If `region` is not an alias.
    /// - If it is not rebasable — its target is a container, so sliding the
    ///   window would change *which* regions appear in it, which is a
    ///   retopology however it is spelled.
    /// - If the window would run off the end of the target. That too changes
    ///   the region set; rebuild instead.
    /// - [`BusError::Retry`] if a retopology holds the space, in which case the
    ///   window is about to be rebuilt anyway.
    pub fn rebase(&self, region: &RegionRef, offset: u64) -> Result<(), Error> {
        self.try_view()
            .ok_or(Error::Bus(BusError::Retry))?
            .rebase(region, offset)
    }

    // -----------------------------------------------------------------
    // Access
    // -----------------------------------------------------------------

    /// Locate the flat entry covering `addr`, consulting the dispatch table
    /// first when there is one.
    ///
    /// The index is into [`SpaceView::flat_view`] and means nothing outside the
    /// generation it was obtained in.
    ///
    /// # Panics
    ///
    /// As [`AddressSpace::view`].
    #[inline]
    #[must_use]
    pub fn locate(&self, addr: u64) -> Option<usize> {
        self.view().locate(addr)
    }

    /// The byte order a value-typed access at `addr` would use.
    ///
    /// # Panics
    ///
    /// As [`AddressSpace::view`].
    #[inline]
    #[must_use]
    pub fn endian_at(&self, addr: u64) -> Endian {
        self.view().endian_at(addr)
    }

    /// Resolve the `len` bytes at `addr` to the store behind them, for a
    /// master that will read them many times — [`SpaceView::direct_span`]
    /// with the guard taken for you.
    ///
    /// `None` while a retopology holds the space as well as for every span
    /// that has to keep taking [`AddressSpace::read`]; either way the caller
    /// does exactly that.
    #[must_use]
    pub fn direct_span(&self, addr: u64, len: u64, need: Perms) -> Option<DirectSpan> {
        self.try_view()?.direct_span(addr, len, need)
    }

    /// Whether a `width` read at `addr` is *steady*: RAM or ROM, or a device
    /// register its [`MemOps::steady_read`] vouches for — no side effect, and
    /// a value only a bus write or an event can change. `false` for anything
    /// unmapped, straddling, combined, or held by a retopology. What
    /// [`core::idle`](crate::idle) asks of a poll loop's loads.
    #[must_use]
    pub fn steady_read(&self, addr: u64, width: Width) -> bool {
        self.try_view().is_some_and(|v| v.steady_read(addr, width))
    }

    /// [`steady_read`](AddressSpace::steady_read) for an instruction fetch:
    /// the same, but a device is asked [`MemOps::steady_fetch`]. What
    /// [`core::idle`](crate::idle) asks of a poll loop's fetches from
    /// anything that is not plain memory.
    #[must_use]
    pub fn steady_fetch(&self, addr: u64, width: Width) -> bool {
        self.try_view().is_some_and(|v| v.steady_fetch(addr, width))
    }

    /// Whether writing `value` (`width` bytes) at `addr` would change
    /// nothing: the target is plain RAM that already holds it. What
    /// [`core::idle`](crate::idle) asks of a poll loop's stores — a
    /// `push` of unchanged registers to the same stack slots is no work.
    #[must_use]
    pub fn steady_store(&self, addr: u64, width: Width, value: u64) -> bool {
        self.try_view()
            .is_some_and(|v| v.steady_store(addr, width, value))
    }

    /// What a `width` store at `addr` would hit, for
    /// [`core::idle`](crate::idle): plain RAM, a device register whose
    /// [`MemOps::plain_write`] vouches the write only stores, or anything
    /// else (unmapped, straddling, combined, redirected, held by a
    /// retopology).
    #[must_use]
    pub fn store_kind(&self, addr: u64, width: Width) -> crate::idle::StoreKind {
        self.try_view()
            .map_or(crate::idle::StoreKind::Other, |v| v.store_kind(addr, width))
    }

    /// Read `width` bytes at `addr` and assemble them into a value using the
    /// target region's byte order.
    ///
    /// # Errors
    ///
    /// [`BusError::Unassigned`] if nothing is mapped and the policy faults,
    /// [`BusError::BadAccess`] if the region rejects the width or alignment,
    /// [`BusError::Retry`] if the target is busy — or if a retopology holds the
    /// space, in which case nothing has happened yet and the access may be
    /// reissued.
    #[inline]
    pub fn read(&self, addr: u64, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        // [`SpaceView::read`] without the view: the guard, and the access path
        // run on what it guards. [`Access`] says what that is worth.
        let topo = self.topo.try_read().ok_or(BusError::Retry)?;
        Access {
            space: self,
            topo: &topo,
        }
        .read(addr, width, attrs)
    }

    /// Read, and say whether anything on the far side of the master's pins
    /// drove the data bus.
    ///
    /// `false` means the value came from an unmapped address or from a
    /// register on the master's own die, and a master that models an open-bus
    /// latch must leave that latch alone. Everything else can use
    /// [`AddressSpace::read`] and ignore the question.
    ///
    /// # Errors
    ///
    /// As [`AddressSpace::read`].
    #[inline]
    pub fn read_driven(&self, addr: u64, width: Width, attrs: MemAttrs) -> MemResult<(u64, bool)> {
        self.try_view()
            .ok_or(BusError::Retry)?
            .read_driven(addr, width, attrs)
    }

    /// Write the low `width` bytes of `value` at `addr`, in the target
    /// region's byte order.
    ///
    /// # Errors
    ///
    /// As [`AddressSpace::read`].
    #[inline]
    pub fn write(&self, addr: u64, width: Width, value: u64, attrs: MemAttrs) -> MemResult {
        // [`SpaceView::write`] without the view, for [`AddressSpace::read`]'s
        // reason.
        let topo = self.topo.try_read().ok_or(BusError::Retry)?;
        Access {
            space: self,
            topo: &topo,
        }
        .write(addr, width, value, attrs)
    }

    /// Read raw bytes in ascending address order — a DMA burst, a debugger
    /// dump, a snapshot.
    ///
    /// No byte-order conversion is applied: these are bytes, not a value.
    /// Regions that do not accept bulk transfers reject this
    /// ([`AccessConstraints::allow_bulk`]).
    ///
    /// # Errors
    ///
    /// As [`AddressSpace::read`].
    pub fn read_bytes(&self, addr: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        self.try_view()
            .ok_or(BusError::Retry)?
            .read_bytes(addr, dst, attrs)
    }

    /// Write raw bytes in ascending address order.
    ///
    /// # Errors
    ///
    /// As [`AddressSpace::read`].
    pub fn write_bytes(&self, addr: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        self.try_view()
            .ok_or(BusError::Retry)?
            .write_bytes(addr, src, attrs)
    }

    fn note_unassigned(&self, addr: u64, is_write: bool, attrs: MemAttrs) {
        // A debug access must not move a counter someone is watching.
        if !self.unassigned.log || attrs.debug {
            return;
        }
        self.unassigned_count.fetch_add(1, Ordering::Relaxed);
        self.unassigned_last.store(addr, Ordering::Relaxed);
        {
            let mut pages = self.unassigned_pages.lock();
            let page = addr & !0xfff;
            if let Some(n) = pages.get_mut(&page) {
                *n += 1;
            } else if pages.len() < UNASSIGNED_PAGES_KEPT {
                pages.insert(page, 1);
            }
        }
        self.unassigned_last_write
            .store(u64::from(is_write), Ordering::Relaxed);
    }

    fn unassigned_read(&self, addr: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        self.note_unassigned(addr, false, attrs);
        match self.unassigned.action {
            UnassignedAction::Fault => Err(BusError::Unassigned),
            UnassignedAction::ReadAsOnes => {
                dst.fill(0xff);
                Ok(())
            }
            UnassignedAction::ReadAsZeros => {
                dst.fill(0x00);
                Ok(())
            }
            UnassignedAction::OpenBus => {
                // Every byte of a wide read floats the same way: the master
                // drove one byte last and there is nothing else on the wires.
                dst.fill(attrs.bus);
                Ok(())
            }
        }
    }

    fn unassigned_write(&self, addr: u64, attrs: MemAttrs) -> MemResult {
        self.note_unassigned(addr, true, attrs);
        match self.unassigned.action {
            UnassignedAction::Fault => Err(BusError::Unassigned),
            UnassignedAction::ReadAsOnes
            | UnassignedAction::ReadAsZeros
            | UnassignedAction::OpenBus => Ok(()),
        }
    }

    /// Everything about a mapping that has to be true before it may be added.
    ///
    /// Two things, and the second is here rather than in the flattener for a
    /// structural reason: [`TopologyGuard`] defers its flatten to the end of a
    /// batch, so by the time the tree is walked there is no caller left to
    /// return an error to. Depth is the only way flattening can fail, and
    /// [`Region::depth`] is maintained at construction, so the check is O(1)
    /// and lands where the mistake was made.
    ///
    /// Reads only immutable fields, so it is callable with either guard held.
    fn check_mapping(&self, mapping: &Mapping) -> Result<(), Error> {
        self.check_fits(mapping)?;
        if mapping.region.depth() > flat::MAX_DEPTH {
            return Err(Error::Config {
                at: self.name.clone(),
                message: alloc::format!(
                    "region `{}` nests {} deep and the limit is {}",
                    mapping.region.name(),
                    mapping.region.depth(),
                    flat::MAX_DEPTH
                ),
            });
        }
        Ok(())
    }

    /// Whether `mapping` lies inside the space.
    fn check_fits(&self, mapping: &Mapping) -> Result<(), Error> {
        // A 64-bit space reports its size as `u64::MAX`, so a region that ends
        // exactly at 2^64 is rejected. Nothing real is mapped there, and the
        // alternative is an off-by-one in every bounds check downstream.
        let fits = mapping
            .base
            .checked_add(mapping.region.len())
            .is_some_and(|e| e <= self.size());
        if !fits {
            return Err(Error::Config {
                at: self.name.clone(),
                message: alloc::format!(
                    "region `{}` at {:#x} (+{:#x}) does not fit in a {}-bit space",
                    mapping.region.name(),
                    mapping.base,
                    mapping.region.len(),
                    self.bits
                ),
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The read guard
// ---------------------------------------------------------------------------

/// A consistent view of one [`AddressSpace`]: accesses, lookups, the flat view,
/// and rebase.
///
/// Holds the space's topology lock for **reading**, which is what keeps the
/// rebase/retopology distinction a type-level fact rather than a convention. A
/// `SpaceView` can slide an alias window ([`rebase`](SpaceView::rebase)) and
/// touch every byte in the space, and it has no method that can add, remove or
/// move a region — for that a caller must name [`AddressSpace::topology`].
///
/// Not `Send`: a lock guard belongs to the thread that took it.
#[derive(Debug)]
pub struct SpaceView<'a> {
    space: &'a AddressSpace,
    topo: RwLockReadGuard<'a, Topology>,
}

impl SpaceView<'_> {
    /// The space this view is of.
    #[inline]
    #[must_use]
    pub fn space(&self) -> &AddressSpace {
        self.space
    }

    /// The flattened view. Derived state; valid for the current generation.
    #[inline]
    #[must_use]
    pub fn flat_view(&self) -> &FlatView {
        &self.topo.flat
    }

    /// The dense dispatch table, if this space has one.
    #[inline]
    #[must_use]
    pub fn dispatch(&self) -> Option<&Dispatch> {
        self.topo.dispatch.as_ref()
    }

    /// The root mappings, in mapping order.
    pub fn mappings(&self) -> impl Iterator<Item = (MappingId, &Mapping)> {
        self.topo.root.iter().map(|(id, m)| (*id, m))
    }

    /// Locate the flat entry covering `addr`, consulting the dispatch table
    /// first when there is one.
    #[inline]
    #[must_use]
    pub fn locate(&self, addr: u64) -> Option<usize> {
        self.topo.locate(addr)
    }

    /// The byte order a value-typed access at `addr` would use.
    #[inline]
    #[must_use]
    pub fn endian_at(&self, addr: u64) -> Endian {
        self.locate(addr)
            .and_then(|i| self.topo.flat.entry(i))
            .map_or(self.space.endian, FlatEntry::endian)
    }

    /// Slide an alias's window to `offset`. **Rebase.**
    ///
    /// [`AddressSpace::rebase`] is this with the guard taken for you; use this
    /// form when a mapper rebanks several windows at once.
    ///
    /// # Errors
    ///
    /// As [`AddressSpace::rebase`], less the `Retry` case: this view already
    /// holds the lock.
    pub fn rebase(&self, region: &RegionRef, offset: u64) -> Result<(), Error> {
        let Some(alias) = region.as_alias() else {
            return Err(Error::Config {
                at: region.name().to_string(),
                message: "not an alias".to_string(),
            });
        };
        if !alias.is_rebasable() {
            return Err(Error::Config {
                at: region.name().to_string(),
                message: "alias targets a container; sliding it is a retopology".to_string(),
            });
        }
        let end = offset.checked_add(region.len());
        if end.is_none_or(|e| e > alias.target().len()) {
            return Err(Error::Config {
                at: region.name().to_string(),
                message: alloc::format!(
                    "offset {offset:#x} (+{:#x}) runs off the end of `{}`",
                    region.len(),
                    alias.target().name()
                ),
            });
        }
        alias.cell().store(offset, Ordering::Relaxed);
        self.topo.flat.rebase(&self.topo.rebase_index, alias.id());
        Ok(())
    }

    /// [`AddressSpace::steady_read`] under this view.
    #[must_use]
    pub fn steady_read(&self, addr: u64, width: Width) -> bool {
        self.steady(addr, width, false)
    }

    /// [`AddressSpace::steady_fetch`] under this view.
    #[must_use]
    pub fn steady_fetch(&self, addr: u64, width: Width) -> bool {
        self.steady(addr, width, true)
    }

    fn steady(&self, addr: u64, width: Width, fetch: bool) -> bool {
        let Some(i) = self.locate(addr) else {
            return false;
        };
        let Some(e) = self.topo.flat.entry(i) else {
            return false;
        };
        let rel = addr - e.start();
        if e.read_run_len(rel) < width.bytes() {
            return false;
        }
        let Some(leaf) = e.leaf() else { return false };
        match leaf.target() {
            FlatTarget::Ram(_) | FlatTarget::Rom { .. } => true,
            FlatTarget::Io(ops, _) if fetch => ops.steady_fetch(leaf.offset_of(rel), width.bytes()),
            FlatTarget::Io(ops, _) => ops.steady_read(leaf.offset_of(rel), width.bytes()),
        }
    }

    /// [`AddressSpace::steady_store`] under this view.
    #[must_use]
    pub fn steady_store(&self, addr: u64, width: Width, value: u64) -> bool {
        let Some(i) = self.locate(addr) else {
            return false;
        };
        let Some(e) = self.topo.flat.entry(i) else {
            return false;
        };
        let rel = addr - e.start();
        if !e.is_direct_ram() || e.run_len(rel) < width.bytes() {
            return false;
        }
        let mask = if width.bytes() >= 8 {
            u64::MAX
        } else {
            (1u64 << (8 * width.bytes())) - 1
        };
        e.read_value(rel, width, MemAttrs::DEBUG)
            .is_ok_and(|old| old == value & mask)
    }

    /// Whether the bytes from `addr` up are one run of plain RAM — what
    /// [`store_kind`](SpaceView::store_kind) calls
    /// [`StoreKind::Ram`](crate::idle::StoreKind::Ram) — holding
    /// `bytes`, read without side effect. `false` for a run that crosses
    /// from one mapping into the next, RAM or not: the caller asks byte by
    /// byte then ([`core::idle`](crate::idle), checking that what an
    /// idle loop wrote is as the loop left it).
    #[must_use]
    pub fn ram_holds(&self, addr: u64, bytes: &[u8]) -> bool {
        let Some(e) = self.locate(addr).and_then(|i| self.topo.flat.entry(i)) else {
            return false;
        };
        let rel = addr - e.start();
        if !e.is_direct_ram() || e.run_len(rel) < bytes.len() as u64 {
            return false;
        }
        let mut held = [0u8; 64];
        bytes
            .chunks(held.len())
            .zip((rel..).step_by(held.len()))
            .all(|(want, at)| {
                let got = &mut held[..want.len()];
                e.read(at, got, MemAttrs::DEBUG, None).is_ok() && got == want
            })
    }

    /// [`AddressSpace::store_kind`] under this view.
    #[must_use]
    pub fn store_kind(&self, addr: u64, width: Width) -> crate::idle::StoreKind {
        use crate::idle::StoreKind;
        let Some(i) = self.locate(addr) else {
            return StoreKind::Other;
        };
        let Some(e) = self.topo.flat.entry(i) else {
            return StoreKind::Other;
        };
        let rel = addr - e.start();
        if e.write_to().is_some() || e.run_len(rel) < width.bytes() {
            return StoreKind::Other;
        }
        if e.is_direct_ram() {
            return StoreKind::Ram;
        }
        let Some(leaf) = e.leaf() else {
            return StoreKind::Other;
        };
        match leaf.target() {
            FlatTarget::Io(ops, _) if ops.plain_write(leaf.offset_of(rel), width.bytes()) => {
                StoreKind::Register
            }
            _ => StoreKind::Other,
        }
    }

    /// Read `width` bytes at `addr` and assemble them into a value using the
    /// target region's byte order.
    ///
    /// # Errors
    ///
    /// As [`AddressSpace::read`], less the retopology `Retry` case.
    #[inline]
    pub fn read(&self, addr: u64, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        self.access().read(addr, width, attrs)
    }

    /// Read, and say whether anything actually drove the master's data bus.
    ///
    /// # Errors
    ///
    /// As [`SpaceView::read`].
    pub fn read_driven(&self, addr: u64, width: Width, attrs: MemAttrs) -> MemResult<(u64, bool)> {
        let n = width.bytes() as usize;
        let mut buf = [0u8; 8];
        let mut driven = true;
        let endian = self.read_span_driven(addr, &mut buf[..n], attrs, Some(width), &mut driven)?;
        Ok((flat::value_of(&buf, width, endian), driven))
    }

    /// Write the low `width` bytes of `value` at `addr`, in the target
    /// region's byte order.
    ///
    /// # Errors
    ///
    /// As [`SpaceView::read`].
    #[inline]
    pub fn write(&self, addr: u64, width: Width, value: u64, attrs: MemAttrs) -> MemResult {
        self.access().write(addr, width, value, attrs)
    }

    /// Read raw bytes in ascending address order.
    ///
    /// # Errors
    ///
    /// As [`SpaceView::read`].
    pub fn read_bytes(&self, addr: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        self.read_span(addr, dst, attrs, None).map(|_| ())
    }

    /// Write raw bytes in ascending address order.
    ///
    /// # Errors
    ///
    /// As [`SpaceView::read`].
    pub fn write_bytes(&self, addr: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        self.write_span(addr, src, attrs, None)
    }

    /// [`Access::read_span`] under this view.
    fn read_span(
        &self,
        addr: u64,
        dst: &mut [u8],
        attrs: MemAttrs,
        width: Option<Width>,
    ) -> MemResult<Endian> {
        self.access().read_span(addr, dst, attrs, width)
    }

    /// [`Access::read_span_driven`] under this view.
    fn read_span_driven(
        &self,
        addr: u64,
        dst: &mut [u8],
        attrs: MemAttrs,
        width: Option<Width>,
        driven: &mut bool,
    ) -> MemResult<Endian> {
        self.access()
            .read_span_driven(addr, dst, attrs, width, driven)
    }

    /// The span store every write in the machine funnels through:
    /// [`Access::write_span`] under this view, which is where the monitor is
    /// told and why it is told twice.
    fn write_span(
        &self,
        addr: u64,
        src: &[u8],
        attrs: MemAttrs,
        width: Option<Width>,
    ) -> MemResult {
        self.access().write_span(addr, src, attrs, width)
    }

    /// This view as the pair of plain references the access path runs on.
    #[inline]
    fn access(&self) -> Access<'_> {
        Access {
            space: self.space,
            topo: &self.topo,
        }
    }
}

// ---------------------------------------------------------------------------
// The access path
// ---------------------------------------------------------------------------

/// The access path proper: a space, and the topology it is being read under,
/// as two plain references.
///
/// Every access a [`SpaceView`] or an [`AddressSpace`] makes runs here, and
/// both delegate to it. It is a separate type for one reason, and the reason
/// is measured: [`AddressSpace::read`] holds a read *guard*, not a view, and
/// when the access path was written against `SpaceView` it had to build one
/// around the guard for every call. The standard library's guard is assembled
/// in memory a byte at a time and the callee reads it back whole, which is a
/// store-forwarding stall — the first cut of the quick path below was written
/// that way and took a two-byte fetch from 11.9 ns to 19.0. Two plain
/// references travel in registers.
#[derive(Debug, Clone, Copy)]
struct Access<'a> {
    space: &'a AddressSpace,
    topo: &'a Topology,
}

impl Access<'_> {
    /// [`SpaceView::locate`].
    #[inline]
    fn locate(&self, addr: u64) -> Option<usize> {
        self.topo.locate(addr)
    }

    /// [`SpaceView::read`] and [`AddressSpace::read`], both.
    ///
    /// Three outcomes, in the order a guest produces them: a load that lands
    /// whole in one plain store and is answered here
    /// ([`FlatEntry::quick_load`]); one that lands whole in one entry of any
    /// other kind, which is one call into it; and the hole or the straddle,
    /// out of line.
    ///
    /// `inline(always)` for [`Topology::locate`]'s reason — there are exactly
    /// two callers, and each is itself the function a core calls.
    #[inline(always)]
    fn read(self, addr: u64, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        // The same fast path [`SpaceView::write`] takes, and it was missing
        // here for exactly as long as it took someone to profile the other
        // direction. The general path below locates the target, fills a stack
        // buffer a byte at a time inside `read_span_driven`'s run loop, and
        // then reads that buffer straight back through `Endian::load` — which
        // takes a **runtime** length, so its shift amount is a variable rather
        // than an immediate and each byte costs a `shl %cl`.
        //
        // Carrying the width down to the leaf instead lets the store assemble
        // the value in the register it returns. Under callgrind, against a
        // `Region::ram`, `AddressSpace::read` of 1/2/4/8 bytes: 313/334/356/408
        // host instructions to **178/181/190/206**, and in wall clock,
        // interleaved and pinned, best of nine, 14.28/14.69/15.13/16.33 ns to
        // 12.59/12.58/12.95/13.35. The four-byte read was 100 instructions
        // dearer than the four-byte store it mirrors and is now 49 cheaper,
        // which is about what the monitor pair and the dirty bit cost a store.
        //
        // The fast path is the whole access landing in one entry — every
        // ordinary load, since a value-typed access crosses a region boundary
        // only on a bus that permits one. `read_driven` keeps the general path
        // whatever it is given: the bit it reports is per *run*, and it is the
        // 6502's, which has no MMU and does not come through here hot.
        if let Some(i) = self.topo.locate(addr)
            && let Some(e) = self.topo.flat.entry(i)
        {
            let rel = addr.wrapping_sub(e.start());
            if let Some(res) = e.quick_load(rel, width, attrs) {
                return res;
            }
            if e.read_run_len(rel) >= width.bytes() {
                return e.read_value(rel, width, attrs);
            }
        }
        self.read_straddling(addr, width, attrs)
    }

    /// [`read`](Access::read) for a caller that has `e` in hand and believes
    /// `addr` is in it: [`AddressSpace::read_in`], which was told so by a
    /// seat, and [`AddressSpace::read_seating`], which has just found it.
    ///
    /// The device's read first, written in ([`FlatEntry::device_load`]) —
    /// a caller that comes here with a seat comes for that — and everything
    /// else a call away, so that the function around this keeps two values
    /// across the device's method and saves registers for those alone.
    ///
    /// Nothing here trusts `addr` to be inside `e`. An address outside it is
    /// a distance past the entry's length or wrapped far beyond it, which no
    /// access of any width fits in: `device_load` declines it, and so does
    /// each test in [`read_general`](Access::read_general) until the span
    /// loop, which looks the address up for itself.
    #[inline(always)]
    fn read_seated(
        self,
        e: &FlatEntry,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        let rel = addr.wrapping_sub(e.start());
        if let Some(res) = e.device_load(rel, width, attrs) {
            return res;
        }
        self.read_general(e, addr, width, attrs)
    }

    /// [`read`](Access::read) from its entry on, for an entry that is not
    /// one plain device or an access that does not fit it: the same three
    /// outcomes in the same order.
    #[inline(never)]
    fn read_general(
        self,
        e: &FlatEntry,
        addr: u64,
        width: Width,
        attrs: MemAttrs,
    ) -> MemResult<u64> {
        let rel = addr.wrapping_sub(e.start());
        if let Some(res) = e.quick_load(rel, width, attrs) {
            return res;
        }
        if e.read_run_len(rel) >= width.bytes() {
            return e.read_value(rel, width, attrs);
        }
        self.read_straddling(addr, width, attrs)
    }

    /// [`read`](Access::read), out of line: for a seat whose index names no
    /// entry at all.
    #[inline(never)]
    fn read_unseated(self, addr: u64, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        self.read(addr, width, attrs)
    }

    /// The rest of [`read`](Access::read): nothing is mapped at `addr`, or
    /// the access straddles two entries. Out of line because it is the span
    /// loop, which is most of the code and none of the traffic.
    #[inline(never)]
    fn read_straddling(self, addr: u64, width: Width, attrs: MemAttrs) -> MemResult<u64> {
        let n = width.bytes() as usize;
        let mut buf = [0u8; 8];
        let endian = self.read_span(addr, &mut buf[..n], attrs, Some(width))?;
        Ok(flat::value_of(&buf, width, endian))
    }

    /// [`SpaceView::write`] and [`AddressSpace::write`], both, in
    /// [`read`](Access::read)'s three outcomes and inlined for its reason.
    #[inline(always)]
    fn write(self, addr: u64, width: Width, value: u64, attrs: MemAttrs) -> MemResult {
        let total = width.bytes();
        // Byte order has to be known before the bytes exist, and the target has
        // to be known to put them anywhere; both answers come from one entry,
        // so it is found **once**. The general path below finds it twice —
        // `endian_at`, then again inside `write_span` — and that second lookup
        // plus the span loop's scaffolding was 85 host instructions of 389 for
        // a four-byte store.
        //
        // Finding it once left the entry being *walked* twice: `endian()` read
        // the byte order out of it, the bytes were materialised into `buf`, and
        // the entry was then handed that buffer to resolve its leaf and read
        // the bytes straight back. `FlatEntry::write_value` carries the value
        // down instead and converts at the leaf, from the constraints the leaf
        // reads anyway. Under callgrind, four-byte `AddressSpace::write`
        // against a `Region::ram`: **318 → 262 host instructions**, a sixth of
        // the path. In wall clock, interleaved against the same binary without
        // the change, pinned, best of seven: 25.40 → 24.55 ns, with the read
        // path unmoved at 14.87 either way as the control.
        //
        // The saving scales with the access width, which is the signature of
        // the thing it removes — a stack buffer written whole and read back a
        // byte at a time. On a separate build of the same four arms: 0.24 ns at
        // one byte, 1.18 at four, 1.96 at eight.
        //
        // Why instruction count and wall clock disagree by so much used to be
        // the interesting half of this comment: `RamStore::mark_dirty` ended
        // every store with a locked read-modify-write, consecutive stores could
        // not overlap, and shortening the *dependency chain* bought more than
        // deleting instructions did. `mark_dirty` tests before it sets now, so
        // that is no longer true and this path's instruction count means
        // roughly what it says again.
        //
        // The fast path is the whole access landing in one entry, which is
        // every ordinary store: a value-typed access crosses a region boundary
        // only on a bus that permits one, and then it takes the loop below.
        if let Some(i) = self.topo.locate(addr)
            && let Some(e) = self.topo.flat.entry(i)
        {
            let rel = addr.wrapping_sub(e.start());
            // Plain RAM is resolved here — the same store `write_value` would
            // reach, minus everything in between (`FlatEntry::quick_store`).
            // Everything else that is mapped is `write_entry`'s.
            let Some((store, off, endian)) = e.quick_store(rel, width) else {
                return self.write_entry(e, addr, width, value, attrs);
            };
            if attrs.debug {
                return store.write_value(off, width, value, endian);
            }
            let guard = self.space.monitor.begin_ram_store(addr, total);
            let res = store.write_value(off, width, value, endian);
            self.space.monitor.end_ram_store(guard, addr, total);
            return res;
        }
        self.write_straddling(None, addr, width, value, attrs)
    }

    /// Tell the exclusive monitor of a store of `total` bytes at `addr` —
    /// unless it is a debug access, which tells it nothing. Called on
    /// **both** sides of an unguarded value store, for the reasons
    /// [`write_span`](Access::write_span) states at length.
    #[inline(always)]
    fn note_store(self, addr: u64, total: u64, attrs: MemAttrs) {
        if !attrs.debug {
            self.space.monitor.note_store(addr, total);
        }
    }

    /// [`write`](Access::write) for a caller that has `e` in hand, as
    /// [`read_seated`](Access::read_seated) is `read` for one: the device's
    /// write first, bracketed for the monitor, and everything else a call
    /// away. As there, an `addr` outside `e` is declined by every test on
    /// the way to the span loop.
    #[inline(always)]
    fn write_seated(
        self,
        e: &FlatEntry,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        let rel = addr.wrapping_sub(e.start());
        if let Some((leaf, ops, id, off)) = e.device_store(rel, width) {
            self.note_store(addr, width.bytes(), attrs);
            let res = leaf.device_write(ops, id, off, width, value, attrs);
            self.note_store(addr, width.bytes(), attrs);
            return res;
        }
        self.write_mapped(e, addr, width, value, attrs)
    }

    /// [`write`](Access::write) from its entry on, for an entry that is not
    /// one plain device: plain RAM bracketed and stored into, or
    /// [`write_general`](Access::write_general).
    #[inline(never)]
    fn write_mapped(
        self,
        e: &FlatEntry,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        let rel = addr.wrapping_sub(e.start());
        let Some((store, off, endian)) = e.quick_store(rel, width) else {
            return self.write_general(e, addr, width, value, attrs);
        };
        if attrs.debug {
            return store.write_value(off, width, value, endian);
        }
        let guard = self.space.monitor.begin_ram_store(addr, width.bytes());
        let res = store.write_value(off, width, value, endian);
        self.space.monitor.end_ram_store(guard, addr, width.bytes());
        res
    }

    /// [`write`](Access::write), out of line, for
    /// [`read_unseated`](Access::read_unseated)'s caller's other half.
    #[inline(never)]
    fn write_unseated(self, addr: u64, width: Width, value: u64, attrs: MemAttrs) -> MemResult {
        self.write(addr, width, value, attrs)
    }

    /// The rest of [`write`](Access::write) for an address that is mapped
    /// and is not plain RAM: the write that is one call into one device
    /// ([`FlatEntry::device_store`]), bracketed for the monitor, and a
    /// second call for everything else.
    ///
    /// Out of line, and starting again from the entry, on purpose. `write`
    /// used to ask the entry how long a run it had, bracket a call to
    /// [`FlatEntry::write_value`], and keep the address, the length and the
    /// space across that call for the second half of the bracket — in the
    /// function every store to RAM runs through, which saved registers and
    /// spilled values for a call it did not make. Under callgrind a
    /// four-byte store to RAM through `AddressSpace::write` went from 197
    /// host instructions to 188 and one to a device from 255 to 251
    /// (`benches/space_access.rs`, the benchmark's loop included).
    ///
    /// The same was tried for reads and is not here: the device's read moved
    /// out of [`read`](Access::read) into a function of its own came to two
    /// instructions *more* for a device and three more for RAM, because a
    /// read has no bracket to keep anything across.
    #[inline(never)]
    fn write_entry(
        self,
        e: &FlatEntry,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        let rel = addr.wrapping_sub(e.start());
        if let Some((leaf, ops, id, off)) = e.device_store(rel, width) {
            self.note_store(addr, width.bytes(), attrs);
            let res = leaf.device_write(ops, id, off, width, value, attrs);
            self.note_store(addr, width.bytes(), attrs);
            return res;
        }
        self.write_general(e, addr, width, value, attrs)
    }

    /// [`write_entry`](Access::write_entry) for an entry that is not a plain
    /// device: one call into `e`, bracketed for the monitor, or the span
    /// loop — which brackets itself — if the access runs off the entry's
    /// end.
    #[inline(never)]
    fn write_general(
        self,
        e: &FlatEntry,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        let rel = addr.wrapping_sub(e.start());
        let total = width.bytes();
        if e.write_run_len(rel) >= total {
            if !attrs.debug
                && let EntryKind::Single(leaf) = e.kind()
                && e.write_to().is_none()
                && matches!(leaf.target(), FlatTarget::Ram(_))
            {
                let guard = self.space.monitor.begin_ram_store(addr, total);
                let res = e.write_value(rel, width, value, attrs);
                self.space.monitor.end_ram_store(guard, addr, total);
                return res;
            }
            self.note_store(addr, total, attrs);
            let res = e.write_value(rel, width, value, attrs);
            self.note_store(addr, total, attrs);
            return res;
        }
        self.write_straddling(Some(e), addr, width, value, attrs)
    }

    /// The rest of [`write`](Access::write): nothing is mapped at `addr`, or
    /// the access straddles two entries — the general path, which has to
    /// locate per run in any case. `at` is the entry holding `addr`, if one
    /// does. Out of line for
    /// [`read_straddling`](Access::read_straddling)'s reason.
    #[inline(never)]
    fn write_straddling(
        self,
        at: Option<&FlatEntry>,
        addr: u64,
        width: Width,
        value: u64,
        attrs: MemAttrs,
    ) -> MemResult {
        // The byte order is the **write** side's, which is not what
        // `endian_at` answers. A directed entry decodes reads and writes
        // separately and nothing says the two chips agree: `FlatEntry::endian`
        // is the read leaf's, and using it here laid a big-endian write out
        // little-endian whenever the pair disagreed. `endian_at` itself stays
        // read-side — it is public API, `cpu::arm::aprofile::exec` and
        // `cpu::arm::v7m::exec` ask it about loads, and it is right for those.
        let endian = at.map_or(self.space.endian, FlatEntry::write_endian);
        let buf = flat::Bytes::of(value, endian);
        self.write_span(addr, buf.of_width(width), attrs, Some(width))
    }

    /// The distance from `addr` to the next mapped byte, capped at `max`.
    fn gap_len(&self, addr: u64, max: u64) -> u64 {
        let entries = self.topo.flat.entries();
        let i = entries.partition_point(|e| e.start() <= addr);
        match entries.get(i) {
            Some(e) => (e.start() - addr).min(max),
            None => max,
        }
    }

    fn read_span(
        &self,
        addr: u64,
        dst: &mut [u8],
        attrs: MemAttrs,
        width: Option<Width>,
    ) -> MemResult<Endian> {
        let mut driven = true;
        self.read_span_driven(addr, dst, attrs, width, &mut driven)
    }

    /// [`SpaceView::read_span`], also reporting whether anything on the far
    /// side of the master's pins drove the data bus.
    fn read_span_driven(
        &self,
        addr: u64,
        dst: &mut [u8],
        attrs: MemAttrs,
        width: Option<Width>,
        driven: &mut bool,
    ) -> MemResult<Endian> {
        let total = dst.len() as u64;
        if total == 0 {
            return Ok(self.space.endian);
        }
        addr.checked_add(total - 1).ok_or(BusError::BadAccess)?;
        let mut endian = None;
        let mut done = 0u64;
        let mut committed = false;
        while done < total {
            let a = addr + done;
            let remaining = total - done;
            let (n, res) = match self.locate(a) {
                Some(i) => {
                    let e = self.topo.flat.entry(i).expect("index came from locate");
                    let rel = a - e.start();
                    let n = e.read_run_len(rel).min(remaining);
                    if endian.is_none() {
                        endian = Some(e.endian());
                    }
                    let piece = &mut dst[usize_of(done)..usize_of(done + n)];
                    let w = if n == total { width } else { None };
                    *driven &= e.drives_data_bus();
                    (n, e.read(rel, piece, attrs, w))
                }
                None => {
                    let n = self.gap_len(a, remaining);
                    let piece = &mut dst[usize_of(done)..usize_of(done + n)];
                    // Nothing answered, so nothing drove the wires either: the
                    // byte the master reads back is the byte it left there.
                    *driven = false;
                    (n, self.space.unassigned_read(a, piece, attrs))
                }
            };
            // `Retry` is only legal before any side effect or partial
            // transfer. Re-running a half-completed multi-region access would
            // read a FIFO twice; the dispatcher refuses instead.
            match res {
                Err(BusError::Retry) if committed => return Err(BusError::BadAccess),
                Err(e) => return Err(e),
                Ok(()) => {}
            }
            committed = true;
            done += n;
        }
        Ok(endian.unwrap_or(self.space.endian))
    }

    fn write_span(
        &self,
        addr: u64,
        src: &[u8],
        attrs: MemAttrs,
        width: Option<Width>,
    ) -> MemResult {
        let total = src.len() as u64;
        if total == 0 {
            return Ok(());
        }
        addr.checked_add(total - 1).ok_or(BusError::BadAccess)?;
        // Every store in the machine funnels through here, so this is where an
        // ordinary store by any observer breaks a reservation covering the
        // bytes it touches — AArch64's global monitor rule, RISC-V's write to
        // the reservation set. One acquire load with nothing outstanding; see
        // `monitor` for the shape, the cost, and why it is told **twice**.
        //
        // Not for a debug access. `MemAttrs::debug` promises no side effects,
        // and a reservation a debugger silently dropped is one
        // (`ROADMAP.md` §15, invariant 5).
        if attrs.debug {
            return self.transfer(addr, src, attrs, width);
        }
        self.space.monitor.note_store(addr, total);
        let res = self.transfer(addr, src, attrs, width);
        // And again, whatever the transfer returned. The first call is what
        // makes a store that *faults* break the reservation anyway — a
        // licensed spurious clear, and the reason the call was there alone.
        // The second is what makes a store that *completes* break one taken
        // while it was in flight, which is not spurious and not optional.
        // `monitor`'s "the transfer is the window" has the interleaving.
        //
        // This path can call a device, so it cannot guard the whole
        // transfer as we do for a single RAM value in a shared space.
        self.space.monitor.note_store(addr, total);
        res
    }

    /// [`SpaceView::write_span`] without the monitor: the bytes, run by run.
    ///
    /// A separate function because [`SpaceView::write_span`] has to bracket it,
    /// and then **because it is faster**. `write` and `write_span` are both
    /// `#[inline]`, so this loop used to be inlined into every caller of a
    /// value store — where it is dead code, since a value store that fits one
    /// entry never reaches it — and the caller paid for it in code size and
    /// register pressure. Interleaved, pinned, best of five: `AddressSpace::`
    /// `write` of one, two, four and eight bytes into RAM went from
    /// 19.2/19.2/19.2/19.3 ns to 11.9/11.9/11.9/12.3, with the read path
    /// unmoved at 13.4/13.8/14.3/15.4 either way as the control. Callgrind sees
    /// none of it — 277 → 278 host instructions for the four-byte store, the
    /// one extra being the second monitor consult — which is the signature of a
    /// front-end effect rather than of work removed.
    ///
    /// The caller has already rejected a zero-length span and an address range
    /// that wraps, so neither is checked again.
    fn transfer(&self, addr: u64, src: &[u8], attrs: MemAttrs, width: Option<Width>) -> MemResult {
        let total = src.len() as u64;
        let mut done = 0u64;
        let mut committed = false;
        while done < total {
            let a = addr + done;
            let remaining = total - done;
            let (n, res) = match self.locate(a) {
                Some(i) => {
                    let e = self.topo.flat.entry(i).expect("index came from locate");
                    let rel = a - e.start();
                    let n = e.write_run_len(rel).min(remaining);
                    let piece = &src[usize_of(done)..usize_of(done + n)];
                    let w = if n == total { width } else { None };
                    (n, e.write(rel, piece, attrs, w))
                }
                None => {
                    let n = self.gap_len(a, remaining);
                    (n, self.space.unassigned_write(a, attrs))
                }
            };
            match res {
                Err(BusError::Retry) if committed => return Err(BusError::BadAccess),
                Err(e) => return Err(e),
                Ok(()) => {}
            }
            committed = true;
            done += n;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The write guard
// ---------------------------------------------------------------------------

/// Exclusive access to one [`AddressSpace`]'s topology: the only way to change
/// its region set.
///
/// Obtained from [`AddressSpace::topology`], which is where the rules about
/// when it may be taken are written down. Holding it excludes every reader —
/// every access, on every thread — so keep it short, and keep it out of MMIO
/// handlers, which are readers by definition.
///
/// Every mutating method here is a **retopology**: between them they reflatten
/// the tree, rebuild the dispatch table and bump the generation, invalidating
/// every derived cache in the machine.
///
/// # One rebuild per guard, not one per call
///
/// The flatten is **deferred to the moment the guard closes**. A `map` marks
/// the topology dirty and returns; the tree is walked once, when the last
/// mutation is in.
///
/// That is not a micro-optimisation. An incompletely decoded bus has to spell
/// its missing decode out as a mapping per repeat unit — a Master System's
/// A8-A15 go nowhere, so the same four chips answer at 256 different 16-bit
/// port addresses and the machine file says so 1280 times. Rebuilding per call
/// made realizing that board quadratic: 354 ms in release and 3 s in debug, for
/// a board with five chips on it. Deferring makes it linear in the batch.
///
/// The consequence a caller sees is that [`flat_view`](TopologyGuard::flat_view)
/// and [`dispatch`](TopologyGuard::dispatch) take `&mut self`: reading derived
/// state through an open guard has to catch it up first. Everything outside
/// this module reads them through a [`SpaceView`] instead, where they are
/// always current — the guard is closed by then.
///
/// A deferred flatten cannot fail, because the only way flattening *can* fail
/// is an over-deep region tree and [`map`](TopologyGuard::map) rejects one
/// eagerly. See [`Region::depth`].
#[derive(Debug)]
pub struct TopologyGuard<'a> {
    space: &'a AddressSpace,
    topo: RwLockWriteGuard<'a, Topology>,
}

/// A space that goes takes the memory behind every passage into it with it:
/// whatever a cache built on that memory is invalidated.
impl Drop for AddressSpace {
    fn drop(&mut self) {
        // Without the lock — a space is dropped wherever its last handle
        // goes, which may be under a lock of any rank — and so nothing at
        // all for the space nothing forwards into, which is nearly every one.
        let watchers = ::core::mem::take(self.watchers.get_mut());
        for w in watchers.iter().filter_map(Weak::upgrade) {
            w.invalidate();
        }
    }
}

impl Drop for TopologyGuard<'_> {
    fn drop(&mut self) {
        self.sync();
    }
}

impl TopologyGuard<'_> {
    /// The space this guard is open on.
    #[inline]
    #[must_use]
    pub fn space(&self) -> &AddressSpace {
        self.space
    }

    /// The flattened view as it stands. Derived state.
    ///
    /// Takes `&mut self` because it may have to perform the deferred flatten
    /// first — see the type's docs.
    #[inline]
    pub fn flat_view(&mut self) -> &FlatView {
        self.sync();
        &self.topo.flat
    }

    /// The dense dispatch table, if this space has one.
    ///
    /// Takes `&mut self` for the same reason as
    /// [`flat_view`](TopologyGuard::flat_view).
    #[inline]
    pub fn dispatch(&mut self) -> Option<&Dispatch> {
        self.sync();
        self.topo.dispatch.as_ref()
    }

    /// The root mappings, in mapping order.
    pub fn mappings(&self) -> impl Iterator<Item = (MappingId, &Mapping)> {
        self.topo.root.iter().map(|(id, m)| (*id, m))
    }

    /// Map `region` at `base` with priority 0 and no restriction on what it
    /// permits. **Retopology.**
    ///
    /// # Errors
    ///
    /// If the region does not fit in the space, or nests too deeply to
    /// flatten.
    pub fn map(&mut self, region: impl Into<RegionRef>, base: u64) -> Result<MappingId, Error> {
        self.map_with(Mapping::new(region, base))
    }

    /// Map `region` at `base` on the terms `perms` allows. **Retopology.**
    ///
    /// A read-only mapping over writable memory, a write-only aperture over a
    /// ROM: the store is untouched and only this placement is narrowed. A
    /// write to a mapping without [`Perms::WRITE`] raises
    /// [`BusError::Protected`], which a consumer can tell apart from a bad
    /// width and act on — break a copy-on-write share, widen the permission —
    /// and then reissue. See [`Perms`].
    ///
    /// # Errors
    ///
    /// As [`TopologyGuard::map`].
    pub fn map_with_perms(
        &mut self,
        region: impl Into<RegionRef>,
        base: u64,
        perms: Perms,
    ) -> Result<MappingId, Error> {
        self.map_with(Mapping::new(region, base).with_perms(perms))
    }

    /// Map `region` at `base` with an explicit priority, higher winning where
    /// regions overlap. **Retopology.**
    ///
    /// This is how a PCI BAR sits over RAM, how a boot ROM shadows the reset
    /// vector, and how a cartridge mapper puts a window over the open bus.
    ///
    /// # Errors
    ///
    /// As [`TopologyGuard::map`].
    pub fn map_with_priority(
        &mut self,
        region: impl Into<RegionRef>,
        base: u64,
        priority: i32,
    ) -> Result<MappingId, Error> {
        self.map_with(Mapping::new(region, base).with_priority(priority))
    }

    /// Add a prepared [`Mapping`]. **Retopology.**
    ///
    /// # Errors
    ///
    /// As [`TopologyGuard::map`].
    pub fn map_with(&mut self, mapping: Mapping) -> Result<MappingId, Error> {
        self.space.check_mapping(&mapping)?;
        let id = MappingId(self.topo.next_id);
        self.topo.next_id += 1;
        self.topo.root.push((id, mapping));
        self.topo.dirty = true;
        Ok(id)
    }

    /// Remove a mapping. **Retopology.**
    ///
    /// # Errors
    ///
    /// If `id` is not a mapping of this space.
    pub fn unmap(&mut self, id: MappingId) -> Result<(), Error> {
        let Some(pos) = self.topo.root.iter().position(|(i, _)| *i == id) else {
            return Err(self.no_such_mapping(id));
        };
        self.topo.root.remove(pos);
        self.topo.dirty = true;
        Ok(())
    }

    /// Move a mapping to a new base address. **Retopology.**
    ///
    /// A PCI BAR address change lands here, and `ROADMAP.md` §4.1 files that
    /// under "rebase". It is not one, and cannot be: moving a mapping changes
    /// the *addresses* in the flat view, not an offset behind an entry, so the
    /// sorted view has to be rebuilt and every cache keyed on the old address
    /// has to be invalidated. The roadmap's cheap case is real, but it is the
    /// one where a fixed aperture's *contents* slide — [`AddressSpace::rebase`].
    ///
    /// # Errors
    ///
    /// If `id` is not a mapping of this space, or the region no longer fits.
    pub fn remap(&mut self, id: MappingId, base: u64) -> Result<(), Error> {
        let Some(pos) = self.topo.root.iter().position(|(i, _)| *i == id) else {
            return Err(self.no_such_mapping(id));
        };
        let old = self.topo.root[pos].1.base;
        self.topo.root[pos].1.base = base;
        let mapping = self.topo.root[pos].1.clone();
        if let Err(e) = self.space.check_mapping(&mapping) {
            self.topo.root[pos].1.base = old;
            return Err(e);
        }
        self.topo.dirty = true;
        Ok(())
    }

    /// Change the terms a mapping answers on, leaving everything else alone.
    /// **Retopology.**
    ///
    /// This is `mprotect(2)`'s shape, and it is a retopology rather than a
    /// rebase on purpose: a permission change has to invalidate every TLB
    /// entry and translation block that recorded the old terms, and the
    /// generation counter is how that is announced (`ROADMAP.md` §4.1). It is
    /// cheap in the sense that matters — one flatten for a whole batch under
    /// one guard — not in the sense that nothing is invalidated.
    ///
    /// # Errors
    ///
    /// If `id` is not a mapping of this space.
    pub fn reprotect(&mut self, id: MappingId, perms: Perms) -> Result<(), Error> {
        let Some(pos) = self.topo.root.iter().position(|(i, _)| *i == id) else {
            return Err(self.no_such_mapping(id));
        };
        self.topo.root[pos].1.perms = perms;
        self.topo.dirty = true;
        Ok(())
    }

    /// Change which masters a mapping answers. **Retopology.**
    ///
    /// [`reprotect`](TopologyGuard::reprotect)'s sibling, for the other half
    /// of a mapping's terms: `perms` is *what* may be done here, this is *by
    /// whom* ([`Masters`]). It is how a bus fabric's access filter is
    /// modelled — the filter is a narrowing made by the decode in front of a
    /// region, and the register that programs it re-admits the mapping. A
    /// refused access is [`BusError::BadAccess`] and never reaches the
    /// region.
    ///
    /// Like `reprotect`, a retopology and not a rebase: memory behind a
    /// filter is no longer host memory a master may hold a pointer to, so
    /// the generation is bumped and every cached translation dropped. A
    /// register that is written a handful of times in a boot is what this is
    /// for; batch the writes under one guard.
    ///
    /// # Errors
    ///
    /// If `id` is not a mapping of this space.
    pub fn admit(&mut self, id: MappingId, masters: Masters) -> Result<(), Error> {
        let Some(pos) = self.topo.root.iter().position(|(i, _)| *i == id) else {
            return Err(self.no_such_mapping(id));
        };
        if self.topo.root[pos].1.masters != masters {
            self.topo.root[pos].1.masters = masters;
            self.topo.dirty = true;
        }
        Ok(())
    }

    /// The masters a mapping currently answers.
    #[must_use]
    pub fn masters_of(&self, id: MappingId) -> Option<Masters> {
        self.topo
            .root
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, m)| m.masters)
    }

    /// Swap what a mapping places, keeping its identity and its position in
    /// the overlap order. **Retopology.**
    ///
    /// The operation a copy-on-write fault resolves itself with: the same
    /// address, the same priority, a private store behind it and
    /// [`Perms::WRITE`] restored. Doing it as `unmap` + `map` would work but
    /// would move the mapping to the back of the tie-breaking order, which is
    /// a guest-visible change nobody asked for.
    ///
    /// # Errors
    ///
    /// If `id` is not a mapping of this space, or the new mapping does not fit
    /// or nests too deeply.
    pub fn replace(&mut self, id: MappingId, mapping: Mapping) -> Result<(), Error> {
        let Some(pos) = self.topo.root.iter().position(|(i, _)| *i == id) else {
            return Err(self.no_such_mapping(id));
        };
        self.space.check_mapping(&mapping)?;
        self.topo.root[pos].1 = mapping;
        self.topo.dirty = true;
        Ok(())
    }

    /// The permissions a mapping currently answers on.
    #[must_use]
    pub fn perms_of(&self, id: MappingId) -> Option<Perms> {
        self.topo
            .root
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, m)| m.perms)
    }

    /// Reflatten and rebuild the dispatch table, bumping the generation.
    /// **Retopology.**
    ///
    /// Every mutation on this guard defers to here, and the guard performs it
    /// when it closes, so a caller almost never needs this. It stays public
    /// because a container's contents can be rebuilt out from under a space
    /// and a machine may need to say so.
    pub fn rebuild(&mut self) {
        self.topo.dirty = true;
        self.sync();
    }

    /// Perform the deferred flatten, if there is one.
    ///
    /// Infallible, and that is a property of [`map_with`](TopologyGuard::map_with)
    /// rather than of this function: nesting depth is the only way flattening
    /// can fail and a mapping too deep to flatten is rejected when it is added.
    /// If that invariant were ever broken the space would be left answering
    /// nothing — loudly wrong rather than quietly stale, which is the only
    /// defensible choice this far from the caller.
    fn sync(&mut self) {
        if !self.topo.dirty {
            return;
        }
        self.topo.dirty = false;
        let children: Vec<Mapping> = self.topo.root.iter().map(|(_, m)| m.clone()).collect();
        let (flat, index) = match FlatView::build(&children, self.space.size(), self.space.combine)
        {
            Ok(built) => built,
            Err(_) => {
                debug_assert!(false, "`map` accepted a mapping that cannot be flattened");
                (FlatView::default(), RebaseIndex::new())
            }
        };
        self.topo.dispatch = Dispatch::build(&flat, self.space.dispatch_policy);
        self.topo.quick = Arc::new(cache::QuickMap::build(&flat));
        self.topo.passages = flat
            .entries()
            .iter()
            .enumerate()
            .filter_map(|(i, e)| match e.kind() {
                EntryKind::Single(leaf) if e.write_to().is_none() => {
                    passage::Passage::of(leaf, e.start(), e.len(), i)
                }
                _ => None,
            })
            .collect();
        self.topo.flat = flat;
        self.topo.rebase_index = index;
        // The write guard excludes every reader, so this cannot race;
        // `fetch_add` for the ordering, not for the atomicity.
        self.space.generation.fetch_add(1, Ordering::Relaxed);
        // And whatever another space built on this one's stores, through a
        // filter forwarding here, is stale with it.
        self.space.notify_watchers();
    }

    fn no_such_mapping(&self, id: MappingId) -> Error {
        Error::Config {
            at: self.space.name.clone(),
            message: alloc::format!("no mapping {id:?} in this space"),
        }
    }
}

/// Narrow a transfer offset to a host index.
///
/// Offsets inside a single access are bounded by the buffer the caller
/// supplied, which is already a host slice, so this cannot truncate.
#[inline]
fn usize_of(v: u64) -> usize {
    v as usize
}
