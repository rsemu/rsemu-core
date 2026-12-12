//! What one guest memory access costs in `core::space`, in nanoseconds, in the
//! shapes the interpreters actually issue them.
//!
//! Every CPU core in the tree pays `AddressSpace::read` on every fetch and
//! every load and `AddressSpace::write` on every store, so this path is the
//! denominator under all of them. The other benchmarks time a whole core, where
//! the bus is one term among several; this one times the bus alone, so that a
//! change to it can be priced before any core is asked to care.
//!
//! # The call shapes, and where they come from
//!
//! * `cpu::arm::v7m::exec` fetches with `space.read(addr, U16, attrs)` carrying
//!   [`AccessPurpose::FETCH`], loads with `space.read(addr, width, attrs)` and
//!   stores with `space.write(..)`, all on the `&AddressSpace` itself — one
//!   topology read guard per access — with a requester id and the privileged
//!   bit set in the attributes. `cpu::arm::aprofile::exec` is the same shape
//!   after its translation.
//! * `cpu::arm::a64` reads through its own [`ReadCache`]s (fetches and
//!   loads) and stores through an [`AccessCache`]; the `cached` cases are the
//!   first of those, the two patterns that used to refill a slot on every
//!   access among them.
//! * The `access cache` cases are the same accesses through a master's own
//!   [`AccessCache`], which is what a core adopts to stop paying the topology
//!   guard on its plain memory: `cache.read(space, ..)` for
//!   `space.read(..)` and `cache.write(space, ..)` for `space.write(..)`.
//!   One cache serves all three kinds of access, and the mixed cases are
//!   there to show that they do not disturb one another. The `typed` and
//!   `fetch_span` cases are the entry points that are told the kind
//!   (`cache.load`, `cache.fetch_span`), beside an `opaque` case each: the
//!   untyped call with its attributes or its permission read at run time, as
//!   a core reads them out of its own state.
//! * The two `span` cases read both halfwords of an instruction out of one
//!   lookup, as `cpu::arm::v7m` does: through [`ReadCache::span_at`] and
//!   through [`AccessCache::span_at`].
//!
//! # The three topologies
//!
//! * **`stm32`** — `machines/stm32wb55.machine`'s map: a 1 MiB flash array as a
//!   *directed* entry (reads and fetches land on a store, writes on a device,
//!   which is how `dev::stm32::flash` builds it), three RAMs, two of them
//!   mapped a second time at the CPU1 mirror, and some forty small MMIO
//!   apertures spread over five bus bases. No dense dispatch table, as on the
//!   board.
//! * **`mac`** — a compact 68000 machine's map: RAM and ROM that are both
//!   smaller than the windows their selects decode, so both *repeat*, and a
//!   few devices. What a per-master cache is worth where nothing is mapped
//!   plainly.
//! * **`virt`** — an arm64 `virt`-shaped map: a boot flash, a GIC, a UART, a
//!   run of thirty-two virtio-mmio transports, and one large RAM.
//!
//! # Reading the numbers
//!
//! Each case is timed `--runs` times (default 7) and reported as the median
//! with the minimum and maximum beside it; the cases are interleaved run by
//! run so that a noisy neighbour lands on all of them rather than one. The
//! random cases walk a precomputed table of addresses confined to a few
//! tens of kilobytes -- inside the host's first-level cache -- so that what is
//! measured is the dispatch and not the host's cache hierarchy.
//!
//! ```text
//! cargo bench --bench space_access
//! cargo bench --bench space_access -- --runs 9 --only stm32
//! cargo bench --bench space_access -- --case "ram store"   # cases by substring
//! cargo bench --bench space_access -- --case "=mmio load"  # exactly that one
//! cargo bench --bench space_access -- --smoke        # CI: does it still work
//! ```
//!
//! For host instructions rather than nanoseconds, run one case under
//! `valgrind --tool=callgrind` at two `--iters` with `--runs 1` and divide the
//! difference in instructions by the difference in accesses: the set-up and
//! the untimed first pass cancel, and what is left is the case's loop.
//!
//! # Where an access to a device goes
//!
//! `mmio load` and `mmio store` on the `stm32` map, four bytes, under
//! callgrind with `--dump-instr=yes`, every instruction of the three
//! functions between the caller and the device's own `MemOps` method put
//! against the source line it came from. The device and the benchmark's loop
//! are not in these numbers (61 and 26 instructions of the load's 347).
//!
//! | a four-byte load: 260 | host instructions |
//! | --- | ---: |
//! | `AddressSpace::read`: frame, seven registers saved and restored | 18 |
//! | the topology read guard, taken and released | 16 |
//! | "is there a dense table": there is not | 6 |
//! | `Buckets::find`: a crowded bucket, so its second table, then a scan | 53 |
//! | the entry, and the distance into it | 7 |
//! | `quick_load`, which a device declines: the entry's kind, `read_perm` | 13 |
//! | `read_run_len`: the kind again, the period, two clamps, the width's length | 14 |
//! | the call to `FlatEntry::read_value` | 6 |
//! | its frame, five registers | 15 |
//! | the kind a third time, `read_perm` a second, the permission | 12 |
//! | `offset_of`: the period a second time | 6 |
//! | `AccessConstraints::check` | 12 |
//! | which target | 3 |
//! | the `trace` counting hook, off | 7 |
//! | the width's length again, the buffer | 4 |
//! | the device: its address inside the `Arc<dyn MemOps>`, four arguments, the call, the result | 15 |
//! | the call to `Endian::load` | 7 |
//! | `Endian::load`: the length a third time, a bounds check, a byte loop with a variable shift | 46 |
//!
//! | a four-byte store: 227 | host instructions |
//! | --- | ---: |
//! | `AddressSpace::write`: frame | 20 |
//! | the guard | 16 |
//! | the width's length, "is there a dense table" | 9 |
//! | `Buckets::find` | 55 |
//! | the entry, and the distance into it | 7 |
//! | `quick_store`, declined | 4 |
//! | `write_run_len`: the write side, the kind, the period, two clamps | 17 |
//! | not a debug access, the exclusive monitor before and after: nothing outstanding | 10 |
//! | values kept across the call, the call to `FlatEntry::write_value` | 15 |
//! | its frame | 13 |
//! | the write side and the kind again, the permission | 9 |
//! | `offset_of`, `AccessConstraints::check`, which target | 19 |
//! | the `trace` hook, off | 7 |
//! | the bytes: byte order, and the width through a jump table | 10 |
//! | the device: its address, four arguments, the call | 13 |
//!
//! So a fifth of each is finding the entry, which only a memo in front of the
//! space removes; a sixth of the load is turning four bytes into a value; and
//! most of the rest is one question asked two or three times because three
//! functions each need the answer — the entry's kind, the period, the
//! permission, the width's length — and the frames those functions cost. The
//! monitor is six instructions of a store when nothing is reserved, and a
//! device has no dirty bit to set.
//!
//! Those tables are the path as it was, and were taken with a device that
//! stored its answer a byte at a time (61 instructions; it is 10 now that it
//! stores the register whole). What became of the two totals, the device and
//! the loop left out as before:
//!
//! | | load | store |
//! | --- | ---: | ---: |
//! | `AddressSpace::read` / `write`, as profiled above | 260 | 227 |
//! | the same call now | 212 | 222 |
//! | through an `AccessCache`, then: the space's and the cache's in front | 288 | 243 |
//! | through an `AccessCache` now, a seat on the device | 152 | 142 |
//!
//! The space's own path lost the byte loop and little else: the search is
//! still there, because nothing shared can remember where an access went. A
//! master's cache can, and a seated access is the guard (16), the entry by
//! its index, the device's checks made once each, and the call.
//!
//! **The count is not the clock here.** The first replacement for the byte
//! loop read the whole eight-byte buffer back in one load, was 52
//! instructions shorter, and was *slower*: 17.4 ns to 18.7 for `mmio load`,
//! a load that could not be forwarded from the four-byte store the device
//! had just made. Reading back at the width took it to 16.5. And of what a
//! device access costs on the clock most is two things no count shows: the
//! locked pair that takes and releases the topology guard, and whatever the
//! device does under its own.
//!
//! After each table comes one line for the other half of the price of any
//! lookup structure: what a retopology costs, since that is what rebuilds
//! them.
//!
//! **`cargo bench` only**: under `cargo test` the lock-rank tracker is in every
//! guard and the numbers mean nothing.

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use rsemu_core::BusError;
use rsemu_core::space::{
    AccessCache, AccessPurpose, AddressSpace, Mapping, MemAttrs, MemOps, MemResult, Perms,
    RamStore, ReadCache, Region, RegionRef, RequesterId,
};
use rsemu_core::value::Width;

/// A register block that behaves the way `CLAUDE.md` requires of one: a debug
/// read changes nothing, an ordinary read counts.
#[derive(Debug, Default)]
struct Regs {
    reads: AtomicU32,
    last: AtomicU32,
}

impl MemOps for Regs {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        if !attrs.debug {
            self.reads.fetch_add(1, Ordering::Relaxed);
        }
        let v = self.last.load(Ordering::Relaxed) ^ offset as u32;
        // The register in one store when it is asked for whole, which is
        // how a register block answers and what the bus then reads back.
        if let Ok(word) = <&mut [u8; 4]>::try_from(&mut *dst) {
            *word = v.to_le_bytes();
        } else {
            for (i, b) in dst.iter_mut().enumerate() {
                *b = (v >> (8 * (i & 3))) as u8;
            }
        }
        Ok(())
    }

    fn write(&self, _offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        self.last.store(
            u32::from(src.first().copied().unwrap_or(0)),
            Ordering::Relaxed,
        );
        Ok(())
    }
}

fn io(name: &str, len: u64) -> RegionRef {
    Arc::new(Region::io(
        name,
        len,
        Arc::new(Regs::default()) as Arc<dyn MemOps>,
    ))
}

fn ram(name: &str, len: u64) -> (RegionRef, Arc<RamStore>) {
    let store = Arc::new(RamStore::new(len));
    (Arc::new(Region::ram(name, Arc::clone(&store))), store)
}

const FLASH: u64 = 0x0800_0000;
const SRAM1: u64 = 0x2000_0000;
const MIRROR: u64 = 0x1000_0000;
const RCC: u64 = 0x5800_0000;
/// The boot aperture: a megabyte of device at zero, below every memory.
const BOOT: u64 = 0;
const HOLE: u64 = 0x6000_0000;

/// `machines/stm32wb55.machine`'s memory map.
fn stm32() -> AddressSpace {
    let space = AddressSpace::new("mem", 32);
    {
        let mut t = space.topology();
        // The boot alias at zero is a device on the board (`st.syscfg`).
        t.map(io("boot", 1 << 20), BOOT).unwrap();
        // The flash array: `dev::stm32::flash`'s directed split.
        let (array, store) = ram("flash.array", 1 << 20);
        for i in 0..(1u64 << 20) {
            store.write_u8(i, (i as u8).wrapping_mul(31)).unwrap();
        }
        let flash: RegionRef = Arc::new(Region::container(
            "flash",
            1 << 20,
            vec![
                Mapping::new(array, 0).with_perms(Perms::RX),
                Mapping::new(io("flash.program", 1 << 20), 0).with_perms(Perms::WRITE),
            ],
        ));
        t.map(flash, FLASH).unwrap();
        let (sram1, _) = ram("sram1", 192 << 10);
        let (sram2a, _) = ram("sram2a", 32 << 10);
        let (sram2b, _) = ram("sram2b", 32 << 10);
        t.map(sram1, SRAM1).unwrap();
        t.map(Arc::clone(&sram2a), 0x2003_0000).unwrap();
        t.map(Arc::clone(&sram2b), 0x2003_8000).unwrap();
        t.map(sram2a, MIRROR).unwrap();
        t.map(sram2b, MIRROR + 0x8000).unwrap();
        t.map(io("otp", 0x400), 0x1fff_7000).unwrap();
        t.map(io("devinfo", 0xe2), 0x1fff_7500).unwrap();
        // The peripherals, at the board's own offsets and sizes.
        let blocks: [(u64, &[(u64, u64)]); 5] = [
            (
                0x4000_0000,
                &[
                    (0x0000, 0x64),
                    (0x2800, 0xd0),
                    (0x2c00, 0x0c),
                    (0x3000, 0x14),
                    (0x3800, 0x400),
                    (0x5400, 0x2c),
                    (0x5c00, 0x2c),
                    (0x6800, 0x60),
                    (0x6c00, 0x400),
                    (0x8000, 0x34),
                ],
            ),
            (
                0x4001_0000,
                &[
                    (0x0000, 0x114),
                    (0x2c00, 0x64),
                    (0x3000, 0x400),
                    (0x3800, 0x34),
                    (0x4400, 0x64),
                    (0x4800, 0x64),
                ],
            ),
            (
                0x4002_0000,
                &[
                    (0x0000, 0xac),
                    (0x0400, 0xac),
                    (0x0800, 0x148),
                    (0x3000, 0x18),
                ],
            ),
            (
                0x4800_0000,
                &[
                    (0x0000, 0x2c),
                    (0x0400, 0x2c),
                    (0x0800, 0x2c),
                    (0x0c00, 0x2c),
                    (0x1000, 0x2c),
                    (0x1c00, 0x2c),
                ],
            ),
            (
                RCC,
                &[
                    (0x0000, 0x188),
                    (0x0400, 0x8c),
                    (0x0800, 0x400),
                    (0x0c00, 0x400),
                    (0x1000, 0x0c),
                    (0x1400, 0x400),
                    (0x4000, 0x88),
                ],
            ),
        ];
        for (base, regs) in blocks {
            for (off, len) in regs {
                t.map(io("periph", *len), base + off).unwrap();
            }
        }
        t.map(io("dbgmcu", 0x54), 0xe004_2000).unwrap();
    }
    space
}

const MAC_ROM: u64 = 0x0040_0000;
const MAC_VIA: u64 = 0x00ef_e000;
const MAC_SCC: u64 = 0x009f_f000;
const MAC_HOLE: u64 = 0x00a0_0000;

/// A compact 68000 machine's map, where nothing is mapped plainly: one
/// megabyte of RAM answering through the four its select decodes, and a
/// 128 KiB ROM answering through the four of its own — each a repeating
/// window, because the part gets only the address lines its depth needs.
fn mac() -> AddressSpace {
    let space = AddressSpace::new("mem", 24);
    {
        let mut t = space.topology();
        let (dram, _) = ram("dram", 1 << 20);
        t.map(
            Arc::new(Region::mirror("dram-mirror", dram, 4 << 20).unwrap()),
            0,
        )
        .unwrap();
        let (rom, store) = ram("rom", 128 << 10);
        for i in 0..(128u64 << 10) {
            store.write_u8(i, (i as u8).wrapping_mul(17)).unwrap();
        }
        t.map_with_perms(
            Arc::new(Region::mirror("rom-mirror", rom, 4 << 20).unwrap()),
            MAC_ROM,
            Perms::RX,
        )
        .unwrap();
        t.map(io("scc", 0x1000), MAC_SCC).unwrap();
        t.map(io("iwm", 0x1000), 0x00df_f000).unwrap();
        t.map(io("via", 0x2000), MAC_VIA).unwrap();
    }
    space
}

const VIRT_RAM: u64 = 0x4000_0000;
const VIRT_UART: u64 = 0x0900_0000;
const VIRT_GIC: u64 = 0x0800_0000;
const VIRT_HOLE: u64 = 0x2000_0000;

/// An arm64 `virt`-shaped map: little I/O, one large RAM.
fn virt() -> AddressSpace {
    let space = AddressSpace::new("mem", 48);
    {
        let mut t = space.topology();
        let (flash, _) = ram("flash", 64 << 20);
        t.map(flash, 0).unwrap();
        t.map(io("gic.dist", 0x1_0000), VIRT_GIC).unwrap();
        t.map(io("gic.redist", 0x20_0000), 0x080a_0000).unwrap();
        t.map(io("uart", 0x1000), VIRT_UART).unwrap();
        t.map(io("rtc", 0x1000), 0x0901_0000).unwrap();
        t.map(io("fw-cfg", 0x18), 0x0902_0000).unwrap();
        for i in 0..32u64 {
            t.map(io("virtio", 0x200), 0x0a00_0000 + i * 0x200).unwrap();
        }
        t.map(io("ecam", 0x1000_0000), 0x10_0000_0000).unwrap();
        let (dram, _) = ram("dram", 256 << 20);
        t.map(dram, VIRT_RAM).unwrap();
    }
    space
}

/// Word-aligned offsets inside `span` bytes, deterministic.
fn offsets(span: u64, seed: u64) -> Vec<u64> {
    let mut x = seed | 1;
    (0..4096)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % span) & !7
        })
        .collect()
}

type Case<'a> = (&'static str, Box<dyn FnMut(u64) -> u64 + 'a>);

/// The attributes `cpu::arm::v7m::exec` carries: a requester, privileged.
fn data_attrs() -> MemAttrs {
    MemAttrs::DEFAULT
        .with_requester(RequesterId(1))
        .with_privileged(true)
}

fn ok(r: MemResult<u64>) -> u64 {
    match r {
        Ok(v) => v,
        Err(BusError::Unassigned) => 1,
        Err(_) => 2,
    }
}

/// The cases over one topology. `code`, `data` and `mmio` are the bases of an
/// executable store, a RAM and a register block; `dev` is a second device
/// elsewhere in the map; `hole` is unmapped.
#[allow(clippy::too_many_lines)]
fn cases<'a>(
    space: &'a AddressSpace,
    code: u64,
    data: u64,
    alt: u64,
    [mmio, dev]: [u64; 2],
    hole: u64,
    wide: Width,
) -> Vec<Case<'a>> {
    let rnd = offsets(32 << 10, 0x9e37_79b9_7f4a_7c15);
    let rnd2 = offsets(16 << 10, 0xdead_beef_cafe_f00d);
    let fetch = data_attrs().with_purpose(AccessPurpose::FETCH);
    let attrs = data_attrs();
    let debug = MemAttrs::DEBUG;
    let mut v: Vec<Case<'a>> = Vec::new();

    v.push((
        "fetch16 sequential",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = code + ((i * 2) & 0xffff);
                sum = sum.wrapping_add(ok(space.read(black_box(a), Width::U16, fetch)));
            }
            sum
        }),
    ));
    v.push((
        "fetch32 sequential",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = code + ((i * 4) & 0xffff);
                sum = sum.wrapping_add(ok(space.read(black_box(a), Width::U32, fetch)));
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "ram load random",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(space.read(black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "ram store random",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum += u64::from(space.write(black_box(a), wide, i, attrs).is_ok());
            }
            sum
        }),
    ));
    let r = rnd2.clone();
    v.push((
        "ram load, second ram",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = alt + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(space.read(black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "fetch16 + ram load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 2) & 0xffff);
                sum = sum.wrapping_add(ok(space.read(black_box(pc), Width::U16, fetch)));
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(space.read(black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "fetch16 + ram store",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 2) & 0xffff);
                sum = sum.wrapping_add(ok(space.read(black_box(pc), Width::U16, fetch)));
                let a = data + r[(i & 4095) as usize];
                sum += u64::from(space.write(black_box(a), wide, i, attrs).is_ok());
            }
            sum
        }),
    ));
    v.push((
        "mmio load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = mmio + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(space.read(black_box(a), Width::U32, attrs)));
            }
            sum
        }),
    ));
    v.push((
        "mmio store",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = mmio + ((i * 4) & 0x7c);
                sum += u64::from(space.write(black_box(a), Width::U32, i, attrs).is_ok());
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "ram load / mmio load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(space.read(black_box(a), wide, attrs)));
                let m = mmio + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(space.read(black_box(m), Width::U32, attrs)));
            }
            sum
        }),
    ));
    v.push((
        "miss (bus fault)",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = hole + ((i * 4) & 0xffff);
                sum = sum.wrapping_add(ok(space.read(black_box(a), Width::U32, attrs)));
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "debug ram load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(space.read(black_box(a), wide, debug)));
            }
            sum
        }),
    ));
    v.push((
        "debug mmio load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = mmio + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(space.read(black_box(a), Width::U32, debug)));
            }
            sum
        }),
    ));
    // A burst under one guard — a DMA transfer, a debugger dump — which is
    // the access path with the lock taken out of it.
    v.push((
        "held view: fetch16",
        Box::new(move |n| {
            let view = space.view();
            let mut sum = 0u64;
            for i in 0..n {
                let a = code + ((i * 2) & 0xffff);
                sum = sum.wrapping_add(ok(view.read(black_box(a), Width::U16, fetch)));
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "held view: ram load",
        Box::new(move |n| {
            let view = space.view();
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(view.read(black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let r = rnd.clone();
    v.push((
        "held view: ram store",
        Box::new(move |n| {
            let view = space.view();
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum += u64::from(view.write(black_box(a), wide, i, attrs).is_ok());
            }
            sum
        }),
    ));
    // `cpu::arm::a64`'s read shape: the master's own page cache in front.
    let mut cache = ReadCache::new();
    v.push((
        "cached fetch32 sequential",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = code + ((i * 4) & 0xffff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), Width::U32, fetch)));
            }
            sum
        }),
    ));
    let mut cache = ReadCache::new();
    let r = rnd.clone();
    v.push((
        "cached ram load random",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let mut cache = ReadCache::new();
    let r = rnd.clone();
    v.push((
        "cached fetch32 + ram load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 4) & 0xffff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U32, fetch)));
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    // The page cache's worst case, which an MCU hits by construction: flash
    // and RAM both start on a 256 KiB boundary, so a program counter in the
    // first page of one and a stack in the first page of the other want the
    // same direct-mapped slot.
    let mut cache = ReadCache::new();
    v.push((
        "cached fetch32 + load, 1 slot",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 4) & 0xfff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U32, fetch)));
                let a = data + ((i * 8) & 0xff8);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    // Its other one, which every Thumb and A64 program hits: a literal pool
    // is *loaded* from the page the instructions beside it are *fetched*
    // from, and a slot remembers which of the two it was filled for.
    let mut cache = ReadCache::new();
    v.push((
        "cached fetch32 + literal load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 4) & 0x7fc);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U32, fetch)));
                let a = code + 0x800 + ((i * 8) & 0x7f8);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));

    // A master's own `AccessCache` in front: no guard on plain memory.
    let mut cache = AccessCache::new();
    v.push((
        "access cache: fetch16",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = code + ((i * 2) & 0xffff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), Width::U16, fetch)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    v.push((
        "access cache: fetch32",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = code + ((i * 4) & 0xffff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), Width::U32, fetch)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: ram load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: ram store",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                sum += u64::from(cache.write(space, black_box(a), wide, i, attrs).is_ok());
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: fetch16 + load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 2) & 0xffff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U16, fetch)));
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: fetch16 + store",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 2) & 0xffff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U16, fetch)));
                let a = data + r[(i & 4095) as usize];
                sum += u64::from(cache.write(space, black_box(a), wide, i, attrs).is_ok());
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    v.push((
        "access cache: fetch + load, pg 0",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 4) & 0xfff);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U32, fetch)));
                let a = data + ((i * 8) & 0xff8);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    v.push((
        "access cache: fetch + literal",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = code + ((i * 4) & 0x7fc);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U32, fetch)));
                let a = code + 0x800 + ((i * 8) & 0x7f8);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    // Stores the way a stack takes them: a few hundred bytes, written over
    // and over. The random case above spreads its stores over eight pages,
    // which is a heap's shape rather than a frame's.
    let mut cache = AccessCache::new();
    v.push((
        "access cache: store, one page",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + 0x800 + ((i * 8) & 0xf8);
                sum += u64::from(cache.write(space, black_box(a), wide, i, attrs).is_ok());
            }
            sum
        }),
    ));
    // The pattern that moves the load memo: an instruction, a literal from
    // the pool beside it, and a load from RAM, so that consecutive loads are
    // in different regions.
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: fetch+literal+load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 3 {
                let pc = code + ((i * 4) & 0x7fc);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U32, fetch)));
                let a = code + 0x800 + ((i * 8) & 0x7f8);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
            }
            sum
        }),
    ));
    // `cpu::arm::v7m`'s fetch: both halfwords of an instruction out of one
    // lookup of the page, through the span the page cache hands out.
    let mut cache = ReadCache::new();
    v.push((
        "cached span: fetch 2x16",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = black_box(code + ((i * 4) & 0xffff));
                let at = pc & (ReadCache::PAGE - 1);
                if let Some(span) = cache.span_at(space, pc, Perms::EXEC) {
                    sum = sum.wrapping_add(span.read_value(at, Width::U16).unwrap_or(1));
                    sum = sum.wrapping_add(span.read_value(at + 2, Width::U16).unwrap_or(1));
                }
            }
            sum
        }),
    ));
    // The same through an `AccessCache`'s span, which starts at the address.
    let mut cache = AccessCache::new();
    v.push((
        "access cache: span fetch 2x16",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = black_box(code + ((i * 4) & 0xffff));
                if let Some(span) = cache.span_at(space, pc, Perms::EXEC) {
                    sum = sum.wrapping_add(span.read_value(0, Width::U16).unwrap_or(1));
                    sum = sum.wrapping_add(span.read_value(2, Width::U16).unwrap_or(1));
                }
            }
            sum
        }),
    ));
    // What the cache costs an access it cannot serve: the compare and a
    // failed lookup in front of the same `space.read`.
    let mut cache = AccessCache::new();
    v.push((
        "access cache: mmio load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = mmio + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), Width::U32, attrs)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    v.push((
        "access cache: mmio store",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = mmio + ((i * 4) & 0x7c);
                let res = cache.write(space, black_box(a), Width::U32, i, attrs);
                sum += u64::from(res.is_ok());
            }
            sum
        }),
    ));
    // A firmware's poll loop: a variable from RAM, then a status register.
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: ram + mmio load",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let a = data + r[(i & 4095) as usize];
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, attrs)));
                let m = mmio + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(m), Width::U32, attrs)));
            }
            sum
        }),
    ));
    // Two devices by turns.
    let mut cache = AccessCache::new();
    v.push((
        "access cache: mmio load, 2 devs",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let a = mmio + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), Width::U32, attrs)));
                let b = dev + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(b), Width::U32, attrs)));
            }
            sum
        }),
    ));
    // Code that is itself behind a device -- a flash whose read side is a
    // model -- polling a peripheral: a fetch and a load, neither plain
    // memory, in different parts of the map.
    let mut cache = AccessCache::new();
    v.push((
        "access cache: dev fetch + mmio",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = dev + ((i * 2) & 0x7e);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(pc), Width::U16, fetch)));
                let m = mmio + ((i * 4) & 0x7c);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(m), Width::U32, attrs)));
            }
            sum
        }),
    ));
    // The two the typed entry points are measured against: the attributes
    // and the permission as a core has them, in a field it reads at run
    // time, so that nothing about the kind of access folds away.
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: load, attrs opaque",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                let at = black_box(attrs);
                sum = sum.wrapping_add(ok(cache.read(space, black_box(a), wide, at)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    v.push((
        "access cache: span 2x16, opaque",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = black_box(code + ((i * 4) & 0xffff));
                if let Some(span) = cache.span_at(space, pc, black_box(Perms::EXEC)) {
                    sum = sum.wrapping_add(span.read_value(0, Width::U16).unwrap_or(1));
                    sum = sum.wrapping_add(span.read_value(2, Width::U16).unwrap_or(1));
                }
            }
            sum
        }),
    ));
    // Stores to two RAMs by turns: one store memo, so each is found in the
    // map again. What the path behind a memo that missed costs when the
    // address is plain memory after all.
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    let r2 = rnd2.clone();
    v.push((
        "access cache: store, 2 rams",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let a = data + r[(i & 4095) as usize];
                sum += u64::from(cache.write(space, black_box(a), wide, i, attrs).is_ok());
                let b = alt + r2[(i & 4095) as usize];
                sum += u64::from(cache.write(space, black_box(b), wide, i, attrs).is_ok());
            }
            sum
        }),
    ));
    // The same two through the entry points that are told the kind.
    let mut cache = AccessCache::new();
    let r = rnd.clone();
    v.push((
        "access cache: typed load, opaque",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = data + r[(i & 4095) as usize];
                let at = black_box(attrs);
                sum = sum.wrapping_add(ok(cache.load(space, black_box(a), wide, at)));
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    v.push((
        "access cache: fetch_span 2x16",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let pc = black_box(code + ((i * 4) & 0xffff));
                if let Some(span) = cache.fetch_span(space, pc) {
                    sum = sum.wrapping_add(span.read_value(0, Width::U16).unwrap_or(1));
                    sum = sum.wrapping_add(span.read_value(2, Width::U16).unwrap_or(1));
                }
            }
            sum
        }),
    ));
    let mut cache = AccessCache::new();
    v.push((
        "access cache: mmio store, 2 devs",
        Box::new(move |n| {
            let mut sum = 0u64;
            for i in 0..n / 2 {
                let a = mmio + ((i * 4) & 0x7c);
                let res = cache.write(space, black_box(a), Width::U32, i, attrs);
                sum += u64::from(res.is_ok());
                let b = dev + ((i * 4) & 0x7c);
                let res = cache.write(space, black_box(b), Width::U32, i, attrs);
                sum += u64::from(res.is_ok());
            }
            sum
        }),
    ));
    v
}

fn bench(title: &str, mut cases: Vec<Case<'_>>, runs: usize, iters: u64, case: Option<&str>) {
    if let Some(want) = case {
        // `=name` is that one case and nothing else, which is what an
        // instruction count under callgrind wants: several of the names are
        // prefixes of others.
        match want.strip_prefix('=') {
            Some(exact) => cases.retain(|(name, _)| *name == exact),
            None => cases.retain(|(name, _)| name.contains(want)),
        }
    }
    println!("{title}");
    println!(
        "  {:<32} {:>8} {:>8} {:>8}   ns per access, {runs} run(s) of {iters}",
        "case", "median", "min", "max"
    );
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); cases.len()];
    let mut sums = vec![0u64; cases.len()];
    // One untimed pass, so the first timed run is not the one that faults the
    // stores in.
    for (_, f) in &mut cases {
        black_box(f(iters.min(1 << 16)));
    }
    for _ in 0..runs {
        for (k, (_, f)) in cases.iter_mut().enumerate() {
            let t = Instant::now();
            let sum = f(iters);
            let ns = t.elapsed().as_nanos() as f64;
            sums[k] = black_box(sum);
            samples[k].push(ns / iters as f64);
        }
    }
    for (k, (name, _)) in cases.iter().enumerate() {
        let s = &mut samples[k];
        s.sort_by(f64::total_cmp);
        println!(
            "  {:<32} {:>8.2} {:>8.2} {:>8.2}   [{:016x}]",
            name,
            s[s.len() / 2],
            s[0],
            s[s.len() - 1],
            sums[k]
        );
    }
    println!();
}

/// What a retopology costs: one small region mapped and unmapped again, each
/// under its own guard, so each pays one flatten and one rebuild of every
/// index derived from it. The other half of every lookup structure's price —
/// a faster access bought with a slower remap is a trade, and this is where
/// it would show.
fn retopology(title: &str, space: &AddressSpace, at: u64, runs: usize, smoke: bool) {
    let rounds = if smoke { 8 } else { 2000 };
    let mut samples = Vec::new();
    for _ in 0..runs {
        let t = Instant::now();
        for _ in 0..rounds {
            let id = space.topology().map(io("hotplug", 0x100), at).unwrap();
            space.topology().unmap(id).unwrap();
        }
        samples.push(t.elapsed().as_nanos() as f64 / f64::from(rounds * 2));
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "  {title}: retopology {:.0} ns each (min {:.0}, max {:.0}), {} entries",
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
        space.view().flat_view().len()
    );
    println!();
}

fn main() {
    let mut runs = 7usize;
    let mut iters = 1u64 << 22;
    let mut only: Option<String> = None;
    let mut case: Option<String> = None;
    let mut smoke = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--runs" => runs = args.next().and_then(|v| v.parse().ok()).unwrap_or(runs),
            "--iters" => iters = args.next().and_then(|v| v.parse().ok()).unwrap_or(iters),
            "--only" => only = args.next(),
            "--case" => case = args.next(),
            "--smoke" => {
                smoke = true;
                runs = 1;
                iters = 1 << 12;
            }
            // `cargo bench` passes `--bench`; nothing else is recognised.
            _ => {}
        }
    }
    let runs = runs.max(1);
    println!("rsemu address-space access benchmark");
    println!(
        "  profile   {}",
        if cfg!(debug_assertions) {
            "debug assertions ON: these numbers mean nothing"
        } else {
            "optimised, debug assertions off"
        }
    );
    println!();

    let want = |name: &str| only.as_deref().is_none_or(|o| o == name);
    if want("stm32") {
        let space = stm32();
        let c = cases(&space, FLASH, SRAM1, MIRROR, [RCC, BOOT], HOLE, Width::U32);
        bench(
            "stm32 (stm32wb55 map: directed flash, 3 RAMs + mirror, ~40 MMIO apertures)",
            c,
            runs,
            iters,
            case.as_deref(),
        );
        if case.is_none() {
            retopology("stm32", &space, HOLE, runs, smoke);
        }
    }
    if want("mac") {
        let space = mac();
        // Code in the ROM's second copy and data in the RAM's third, as a
        // program that was linked for the top of each would have them.
        let c = cases(
            &space,
            MAC_ROM + (128 << 10),
            2 << 20,
            64 << 10,
            [MAC_VIA, MAC_SCC],
            MAC_HOLE,
            Width::U16,
        );
        bench(
            "mac (68000 map: 1 MiB RAM and a 128 KiB ROM, each repeating through 4 MiB)",
            c,
            runs,
            iters,
            case.as_deref(),
        );
        if case.is_none() {
            retopology("mac", &space, MAC_HOLE, runs, smoke);
        }
    }
    if want("virt") {
        let space = virt();
        let c = cases(
            &space,
            VIRT_RAM + (32 << 20),
            VIRT_RAM + (64 << 20),
            VIRT_RAM + (128 << 20),
            [VIRT_UART, VIRT_GIC],
            VIRT_HOLE,
            Width::U64,
        );
        bench(
            "virt (arm64 virt-shaped map: one large RAM, ~40 MMIO apertures)",
            c,
            runs,
            iters,
            case.as_deref(),
        );
        if case.is_none() {
            retopology("virt", &space, VIRT_HOLE, runs, smoke);
        }
    }
}
