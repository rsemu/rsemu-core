//! Tests for the address-space module.
//!
//! The last one builds the NES memory map. It lives here rather than in
//! `tests/` because it exercises the same public API an integration test
//! would, and `CLAUDE.md` puts tests beside the module they cover — but it is
//! an integration test in shape: it is the real memory map of a real machine,
//! and it is the thing that says whether this design works.

use super::*;
use crate::core::device::Deferred;
use crate::core::sync;
use ::core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;

// ---------------------------------------------------------------------------
// Test devices
// ---------------------------------------------------------------------------

/// A FIFO whose read pointer advances — unless the access is a debug access.
#[derive(Debug)]
struct Fifo {
    data: Vec<u8>,
    pos: AtomicUsize,
}

impl Fifo {
    fn new(data: &[u8]) -> Self {
        Fifo {
            data: data.to_vec(),
            pos: AtomicUsize::new(0),
        }
    }
}

impl MemOps for Fifo {
    fn read(&self, _offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        for b in dst.iter_mut() {
            let p = self.pos.load(Ordering::Relaxed);
            *b = self.data.get(p).copied().unwrap_or(0);
            if !attrs.debug {
                self.pos.store(p + 1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], attrs: MemAttrs) -> MemResult {
        if !attrs.debug {
            self.pos.store(0, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// A register block that accepts 32-bit accesses and nothing else.
#[derive(Debug, Default)]
struct Reg32 {
    value: AtomicU64,
    writes: AtomicU64,
}

impl MemOps for Reg32 {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        let v = self.value.load(Ordering::Relaxed) as u32;
        dst.copy_from_slice(&v.to_le_bytes()[..dst.len()]);
        Ok(())
    }

    fn write(&self, _offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        let mut b = [0u8; 4];
        b.copy_from_slice(src);
        self.value
            .store(u64::from(u32::from_le_bytes(b)), Ordering::Relaxed);
        self.writes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::word(Width::U32, Endian::Little)
    }
}

/// A big-endian 16-bit register.
#[derive(Debug, Default)]
struct BeReg {
    value: AtomicU64,
}

impl MemOps for BeReg {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        let v = self.value.load(Ordering::Relaxed) as u16;
        dst.copy_from_slice(&v.to_be_bytes()[..dst.len()]);
        Ok(())
    }

    fn write(&self, _offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        let mut b = [0u8; 2];
        b.copy_from_slice(src);
        self.value
            .store(u64::from(u16::from_be_bytes(b)), Ordering::Relaxed);
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::word(Width::U16, Endian::Big)
    }
}

/// Always busy.
#[derive(Debug)]
struct Busy;

impl MemOps for Busy {
    fn read(&self, _offset: u64, _dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        Err(BusError::Retry)
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        Err(BusError::Retry)
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
}

/// A byte-addressable scratch device, for the cases that need I/O semantics
/// but not I/O behaviour.
#[derive(Debug)]
struct Scratch {
    cells: Vec<AtomicU64>,
    reads: AtomicU64,
}

impl Scratch {
    fn new(len: usize) -> Self {
        let mut cells = Vec::new();
        cells.resize_with(len, || AtomicU64::new(0));
        Scratch {
            cells,
            reads: AtomicU64::new(0),
        }
    }
}

impl MemOps for Scratch {
    fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        self.reads.fetch_add(1, Ordering::Relaxed);
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self
                .cells
                .get(offset as usize + i)
                .ok_or(BusError::BadAccess)?
                .load(Ordering::Relaxed) as u8;
        }
        Ok(())
    }

    fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        for (i, b) in src.iter().enumerate() {
            self.cells
                .get(offset as usize + i)
                .ok_or(BusError::BadAccess)?
                .store(u64::from(*b), Ordering::Relaxed);
        }
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
}

fn ram(name: &str, len: u64) -> (Arc<RamStore>, Region) {
    let store = Arc::new(RamStore::new(len));
    let region = Region::ram(name, store.clone());
    (store, region)
}

// ---------------------------------------------------------------------------
// Basics
// ---------------------------------------------------------------------------

#[test]
fn a_split_sends_reads_and_writes_to_different_devices() {
    // One address, two registers: the NES puts controller two at $4017 on a
    // read and the APU's frame counter there on a write, and a mapping routes
    // both halves of an access to one region.
    #[derive(Debug, Default)]
    struct Recorder {
        answer: u8,
        seen: sync::Mutex<Vec<u8>>,
    }

    impl MemOps for Recorder {
        fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
            for byte in dst.iter_mut() {
                *byte = self.answer;
            }
            Ok(())
        }

        fn write(&self, _offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
            self.seen.lock().extend_from_slice(src);
            Ok(())
        }

        fn constraints(&self) -> AccessConstraints {
            AccessConstraints::word(Width::U8, Endian::Little)
        }
    }

    let reader = Arc::new(Recorder {
        answer: 0x5a,
        ..Recorder::default()
    });
    let writer = Arc::new(Recorder::default());
    let space = AddressSpace::new("bus", 16);
    let split = Region::split(
        "port",
        Arc::new(Region::io(
            "reads",
            1,
            Arc::clone(&reader) as Arc<dyn MemOps>,
        )),
        Arc::new(Region::io(
            "writes",
            1,
            Arc::clone(&writer) as Arc<dyn MemOps>,
        )),
    )
    .expect("both sides are plain I/O of the same size");
    space.topology().map(Arc::new(split), 0x4017).expect("maps");

    assert_eq!(
        space.read(0x4017, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x5a,
        "the read reaches the read side"
    );
    space
        .write(0x4017, Width::U8, 0xc3, MemAttrs::DEFAULT)
        .expect("writes");
    assert_eq!(
        writer.seen.lock().as_slice(),
        &[0xc3],
        "and the write reaches the write side"
    );
    assert!(
        reader.seen.lock().is_empty(),
        "the read side never sees a write"
    );

    // A window is not something with a single `MemOps` to split.
    let err = Region::split(
        "bad",
        Arc::new(Region::io("reads", 1, reader as Arc<dyn MemOps>)),
        Arc::new(
            Region::mirror(
                "m",
                Arc::new(Region::io("writes", 1, writer as Arc<dyn MemOps>)),
                2,
            )
            .expect("mirrors"),
        ),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("plain I/O region"), "{err}");
}

#[test]
fn ram_round_trips_through_the_space() {
    let space = AddressSpace::new("mem", 32);
    let (store, region) = ram("ram", 0x1000);
    space.topology().map(region, 0x1000).unwrap();

    space
        .write(0x1004, Width::U32, 0xdead_beef, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        space.read(0x1004, Width::U32, MemAttrs::DEFAULT).unwrap(),
        0xdead_beef
    );
    // The bytes landed at the right offset in the store, not just at the right
    // address in the space.
    let mut raw = [0u8; 4];
    store.read_at(4, &mut raw).unwrap();
    assert_eq!(raw, 0xdead_beefu32.to_le_bytes());
    // Byte-granular views of the same word.
    assert_eq!(
        space.read(0x1004, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xef
    );
    assert_eq!(
        space.read(0x1007, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xde
    );
}

#[test]
fn a_region_that_does_not_fit_is_refused_at_map_time() {
    let space = AddressSpace::new("small", 16);
    let (_, region) = ram("big", 0x1_0000);
    assert!(space.topology().map(region, 0x8000).is_err());
    assert!(space.view().flat_view().is_empty());
}

// ---------------------------------------------------------------------------
// Priority
// ---------------------------------------------------------------------------

#[test]
fn a_bar_at_higher_priority_covers_the_ram_under_it() {
    let space = AddressSpace::new("mem", 32);
    let (ram_store, ram_region) = ram("ram", 0x4000);
    let bar_ops = Arc::new(Scratch::new(0x100));
    let bar = Region::io("bar", 0x100, bar_ops.clone());

    space.topology().map(ram_region, 0).unwrap();
    space.topology().map_with_priority(bar, 0x1000, 1).unwrap();

    // The RAM underneath still exists and is untouched by a write to the BAR.
    ram_store.write_at(0x1000, &[0xaa]).unwrap();
    space
        .write(0x1000, Width::U8, 0x5a, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        space.read(0x1000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x5a
    );
    assert_eq!(ram_store.read_u8(0x1000).unwrap(), 0xaa);

    // Either side of the window is RAM again.
    assert_eq!(
        space.read(0x0fff, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x00
    );
    ram_store.write_at(0x1100, &[0x77]).unwrap();
    assert_eq!(
        space.read(0x1100, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x77
    );

    // Three entries: RAM, BAR, RAM.
    assert_eq!(space.view().flat_view().len(), 3);
}

#[test]
fn equal_priority_is_broken_by_mapping_order() {
    let space = AddressSpace::new("mem", 16);
    let (first, a) = ram("a", 0x100);
    let (second, b) = ram("b", 0x100);
    first.write_at(0, &[1]).unwrap();
    second.write_at(0, &[2]).unwrap();
    space.topology().map(a, 0).unwrap();
    space.topology().map(b, 0).unwrap();
    // Later wins, so a machine file reads top to bottom with overrides last.
    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT).unwrap(), 2);
}

#[test]
fn priority_inside_a_container_does_not_leak_out_of_it() {
    // A low-priority container whose child has a huge priority must still lose
    // to the sibling mapped over the container.
    let (inner_store, inner) = ram("inner", 0x100);
    let (outer_store, outer) = ram("outer", 0x100);
    inner_store.write_at(0, &[0x11]).unwrap();
    outer_store.write_at(0, &[0x22]).unwrap();

    let container = Region::container(
        "bridge",
        0x100,
        vec![Mapping::new(inner, 0).with_priority(1000)],
    );

    let space = AddressSpace::new("mem", 16);
    space.topology().map_with_priority(container, 0, 0).unwrap();
    space.topology().map_with_priority(outer, 0, 1).unwrap();
    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT).unwrap(), 0x22);
}

// ---------------------------------------------------------------------------
// Aliases and mirrors
// ---------------------------------------------------------------------------

#[test]
fn an_alias_is_the_same_memory_seen_twice() {
    let space = AddressSpace::new("mem", 16);
    let (store, region) = ram("ram", 0x800);
    let region: RegionRef = region.into();
    let mirror = Region::alias("mirror", region.clone(), 0, 0x800).unwrap();
    space.topology().map(region, 0).unwrap();
    space.topology().map(mirror, 0x800).unwrap();

    space
        .write(0x0004, Width::U16, 0x1234, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        space.read(0x0804, Width::U16, MemAttrs::DEFAULT).unwrap(),
        0x1234
    );
    // And back the other way.
    space
        .write(0x0806, Width::U8, 0x99, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        space.read(0x0006, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x99
    );
    assert_eq!(store.read_u8(6).unwrap(), 0x99);
}

#[test]
fn an_alias_window_must_fit_inside_its_target() {
    let (_, region) = ram("ram", 0x800);
    let region: RegionRef = region.into();
    assert!(Region::alias("bad", region.clone(), 0x400, 0x800).is_err());
    assert!(Region::alias("ok", region, 0x400, 0x400).is_ok());
}

#[test]
fn a_repeating_window_is_one_entry_however_many_times_it_mirrors() {
    let space = AddressSpace::new("mem", 16);
    let (store, region) = ram("ram", 0x800);
    let region: RegionRef = region.into();
    let mirrored = Region::mirror("ram-mirror", region, 0x2000).unwrap();
    space.topology().map(mirrored, 0).unwrap();

    assert_eq!(
        space.view().flat_view().len(),
        1,
        "a mirror is one flat entry"
    );

    store.write_at(0x10, &[0x5a]).unwrap();
    for base in [0x0000u64, 0x0800, 0x1000, 0x1800] {
        assert_eq!(
            space
                .read(base + 0x10, Width::U8, MemAttrs::DEFAULT)
                .unwrap(),
            0x5a,
            "mirror at {base:#x}"
        );
    }
    space
        .write(0x1810, Width::U8, 0xa5, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(store.read_u8(0x10).unwrap(), 0xa5);

    // A transfer is cut at the wrap rather than running off the end of the
    // store.
    let mut buf = [0u8; 4];
    space
        .read_bytes(0x07fe, &mut buf, MemAttrs::DEFAULT)
        .unwrap();
    store.write_at(0x7fe, &[1, 2]).unwrap();
    store.write_at(0x000, &[3, 4]).unwrap();
    space
        .read_bytes(0x07fe, &mut buf, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(buf, [1, 2, 3, 4]);
}

// ---------------------------------------------------------------------------
// Rebase versus retopology
// ---------------------------------------------------------------------------

#[test]
fn a_rebase_slides_a_window_without_bumping_the_generation() {
    // The MMC3 case: a 8 KiB window onto a 128 KiB PRG ROM, rebanked.
    let mut rom = Vec::new();
    for bank in 0..16u8 {
        rom.extend(::core::iter::repeat_n(bank, 0x2000));
    }
    let rom = Arc::new(RomStore::new(rom));
    let prg: RegionRef = Region::rom("prg", rom, RomWrite::Ignore).into();
    let window: RegionRef = Region::alias("prg-bank", prg, 0, 0x2000).unwrap().into();

    let space = AddressSpace::new("cpu", 16);
    space.topology().map(window.clone(), 0x8000).unwrap();

    let gen_before = space.generation();
    let entries_before = space.view().flat_view().len();

    for bank in 0..16u64 {
        space.rebase(&window, bank * 0x2000).unwrap();
        assert_eq!(
            space.read(0x8000, Width::U8, MemAttrs::DEFAULT).unwrap(),
            bank,
            "bank {bank}"
        );
        assert_eq!(
            space.read(0x9fff, Width::U8, MemAttrs::DEFAULT).unwrap(),
            bank
        );
    }

    assert_eq!(
        space.generation(),
        gen_before,
        "a rebase must not invalidate a single translation block"
    );
    assert_eq!(space.view().flat_view().len(), entries_before);
}

#[test]
fn a_retopology_bumps_the_generation() {
    let space = AddressSpace::new("mem", 16);
    let (_, a) = ram("a", 0x100);
    let (_, b) = ram("b", 0x100);

    let g0 = space.generation();
    let id = space.topology().map(a, 0).unwrap();
    let g1 = space.generation();
    assert!(g1 > g0, "map is a retopology");

    space.topology().map(b, 0x100).unwrap();
    let g2 = space.generation();
    assert!(g2 > g1);

    space.topology().remap(id, 0x200).unwrap();
    let g3 = space.generation();
    assert!(g3 > g2, "moving a mapping is a retopology, not a rebase");

    space.topology().unmap(id).unwrap();
    assert!(space.generation() > g3);
}

#[test]
fn a_rebase_through_two_aliases_composes() {
    let store = Arc::new(RomStore::new((0..64u8).collect()));
    let rom: RegionRef = Region::rom("rom", store, RomWrite::Ignore).into();
    let inner: RegionRef = Region::alias("inner", rom, 0, 32).unwrap().into();
    let outer: RegionRef = Region::alias("outer", inner.clone(), 0, 16).unwrap().into();

    let space = AddressSpace::new("mem", 16);
    space.topology().map(outer.clone(), 0).unwrap();

    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT).unwrap(), 0);
    space.rebase(&inner, 16).unwrap();
    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT).unwrap(), 16);
    space.rebase(&outer, 8).unwrap();
    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT).unwrap(), 24);
    space.rebase(&inner, 0).unwrap();
    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT).unwrap(), 8);
}

#[test]
fn a_rebase_that_is_really_a_retopology_is_refused() {
    let (_, inner) = ram("inner", 0x100);
    let container: RegionRef =
        Region::container("bridge", 0x100, vec![Mapping::new(inner, 0)]).into();
    let window: RegionRef = Region::alias("win", container, 0, 0x80).unwrap().into();

    let space = AddressSpace::new("mem", 16);
    space.topology().map(window.clone(), 0).unwrap();
    // Sliding a window onto a container changes which regions appear in it.
    assert!(space.rebase(&window, 0x80).is_err());

    // And a window cannot be slid off the end of what it looks at.
    let (_, leaf) = ram("leaf", 0x100);
    let leaf: RegionRef = leaf.into();
    let ok: RegionRef = Region::alias("ok", leaf, 0, 0x80).unwrap().into();
    space.topology().map(ok.clone(), 0x100).unwrap();
    assert!(space.rebase(&ok, 0x80).is_ok());
    assert!(space.rebase(&ok, 0x81).is_err());
    // Not an alias at all.
    let (_, plain) = ram("plain", 0x10);
    assert!(space.rebase(&plain.into(), 0).is_err());
}

// ---------------------------------------------------------------------------
// Constraints
// ---------------------------------------------------------------------------

#[test]
fn a_32_bit_only_register_rejects_a_byte_write() {
    let ops = Arc::new(Reg32::default());
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map(Region::io("reg", 4, ops.clone()), 0x100)
        .unwrap();

    assert_eq!(
        space.write(0x100, Width::U8, 0x12, MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );
    assert_eq!(
        space.read(0x100, Width::U16, MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );
    // Rejected before the device saw anything.
    assert_eq!(ops.writes.load(Ordering::Relaxed), 0);

    space
        .write(0x100, Width::U32, 0xcafe_f00d, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        space.read(0x100, Width::U32, MemAttrs::DEFAULT).unwrap(),
        0xcafe_f00d
    );
    assert_eq!(ops.writes.load(Ordering::Relaxed), 1);

    // Misaligned, and a bulk burst, are both rejected too.
    space
        .topology()
        .map(Region::io("reg2", 8, Arc::new(Reg32::default())), 0x200)
        .unwrap();
    assert_eq!(
        space.write(0x202, Width::U32, 0, MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );
    let mut buf = [0u8; 8];
    assert_eq!(
        space.read_bytes(0x200, &mut buf, MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );
}

#[test]
fn secure_and_privileged_regions_reject_the_wrong_master() {
    let (_, region) = ram("secure-ram", 0x100);
    let region = region.with_constraints(AccessConstraints::ANY.with_secure_only(true));
    let space = AddressSpace::new("mem", 16);
    space.topology().map(region, 0).unwrap();

    assert_eq!(
        space.read(0, Width::U8, MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );
    assert!(
        space
            .read(0, Width::U8, MemAttrs::DEFAULT.with_secure(true))
            .is_ok()
    );
    // A debug access is a secure one, so a monitor can still see the machine.
    assert!(space.read(0, Width::U8, MemAttrs::DEBUG).is_ok());
}

#[test]
fn per_region_endianness_is_honoured() {
    let be = Arc::new(BeReg::default());
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map(Region::io("be", 2, be.clone()), 0x10)
        .unwrap();
    let (store, le) = ram("le", 2);
    space.topology().map(le, 0x20).unwrap();

    space
        .write(0x10, Width::U16, 0x1234, MemAttrs::DEFAULT)
        .unwrap();
    space
        .write(0x20, Width::U16, 0x1234, MemAttrs::DEFAULT)
        .unwrap();

    // Same value, opposite byte order on the wire.
    let mut wire = [0u8; 2];
    be.read(0, &mut wire, MemAttrs::DEFAULT).unwrap();
    assert_eq!(wire, [0x12, 0x34]);
    store.read_at(0, &mut wire).unwrap();
    assert_eq!(wire, [0x34, 0x12]);

    // And the value round-trips through the space in both.
    assert_eq!(
        space.read(0x10, Width::U16, MemAttrs::DEFAULT).unwrap(),
        0x1234
    );
    assert_eq!(
        space.read(0x20, Width::U16, MemAttrs::DEFAULT).unwrap(),
        0x1234
    );
}

// ---------------------------------------------------------------------------
// Debug attribute
// ---------------------------------------------------------------------------

#[test]
fn a_debug_read_does_not_pop_a_fifo() {
    let fifo = Arc::new(Fifo::new(&[0x11, 0x22, 0x33]));
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map(Region::io("fifo", 1, fifo.clone()), 0x40)
        .unwrap();

    // The monitor can look as often as it likes.
    for _ in 0..5 {
        assert_eq!(space.read(0x40, Width::U8, MemAttrs::DEBUG).unwrap(), 0x11);
    }
    assert_eq!(fifo.pos.load(Ordering::Relaxed), 0);

    // The guest pops.
    assert_eq!(
        space.read(0x40, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x11
    );
    assert_eq!(space.read(0x40, Width::U8, MemAttrs::DEBUG).unwrap(), 0x22);
    assert_eq!(
        space.read(0x40, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x22
    );
    assert_eq!(fifo.pos.load(Ordering::Relaxed), 2);
}

#[test]
fn a_debug_access_does_not_move_the_unassigned_log() {
    let space = AddressSpace::new("mem", 16).with_unassigned(UnassignedPolicy::ONES.logged());
    space.read(0x1234, Width::U8, MemAttrs::DEBUG).unwrap();
    assert_eq!(space.unassigned_log().count, 0);
    space.read(0x1234, Width::U8, MemAttrs::DEFAULT).unwrap();
    let log = space.unassigned_log();
    assert_eq!(log.count, 1);
    assert_eq!(log.last_addr, 0x1234);
    assert!(!log.last_was_write);
    space
        .write(0x4321, Width::U8, 0, MemAttrs::DEFAULT)
        .unwrap();
    let log = space.unassigned_log();
    assert_eq!(log.count, 2);
    assert!(log.last_was_write);
}

#[test]
fn the_unassigned_log_keeps_every_page_it_saw() {
    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::ZEROS.logged());
    for addr in [0x1830_0000u64, 0x1830_0004, 0xffd0_1000, 0x1830_0ff0] {
        space.read(addr, Width::U32, MemAttrs::DEFAULT).unwrap();
    }
    space.read(0x9999_0000, Width::U8, MemAttrs::DEBUG).unwrap();
    assert_eq!(
        space.unassigned_pages(),
        [(0x1830_0000, 3), (0xffd0_1000, 1)],
        "pages, lowest first, debug reads not counted"
    );
}

// ---------------------------------------------------------------------------
// Unassigned policy
// ---------------------------------------------------------------------------

#[test]
fn unassigned_policies() {
    for (policy, expected) in [
        (UnassignedPolicy::FAULT, Err(BusError::Unassigned)),
        (UnassignedPolicy::ONES, Ok(0xffff)),
        (UnassignedPolicy::ZEROS, Ok(0)),
        // `OPEN_BUS` answers with `MemAttrs::bus`, which `DEFAULT` leaves at 0.
        (UnassignedPolicy::OPEN_BUS, Ok(0)),
    ] {
        let space = AddressSpace::new("mem", 16).with_unassigned(policy);
        assert_eq!(
            space.read(0x1000, Width::U16, MemAttrs::DEFAULT),
            expected,
            "{policy:?}"
        );
        let write = space.write(0x1000, Width::U16, 0, MemAttrs::DEFAULT);
        assert_eq!(
            write.is_err(),
            policy.action == UnassignedAction::Fault,
            "{policy:?}"
        );
    }
}

#[test]
fn open_bus_answers_with_whatever_the_master_last_drove() {
    let space = AddressSpace::new("mem", 16).with_unassigned(UnassignedPolicy::OPEN_BUS);
    for byte in [0x00u8, 0x40, 0xa5, 0xff] {
        let attrs = MemAttrs::DEFAULT.with_bus(byte);
        assert_eq!(space.read(0x1000, Width::U8, attrs), Ok(u64::from(byte)));
        // Every byte of a wide read floats the same way: one byte was driven
        // last and there is nothing else on the wires.
        assert_eq!(
            space.read(0x1000, Width::U16, attrs),
            Ok(u64::from(byte) << 8 | u64::from(byte))
        );
    }
    // And a write to nothing is still discarded rather than faulting.
    assert!(space.write(0x1000, Width::U8, 0, MemAttrs::DEFAULT).is_ok());
}

#[test]
fn an_unassigned_read_reports_that_nothing_drove_the_bus() {
    let space = AddressSpace::new("mem", 16).with_unassigned(UnassignedPolicy::OPEN_BUS);
    let (store, region) = ram("a", 2);
    store.write_at(0, &[0x11, 0x22]).unwrap();
    space.topology().map(region, 0).unwrap();
    assert_eq!(
        space.read_driven(0, Width::U8, MemAttrs::DEFAULT),
        Ok((0x11, true)),
        "RAM is on the far side of the pins"
    );
    assert_eq!(
        space.read_driven(0x1000, Width::U8, MemAttrs::DEFAULT.with_bus(0x5a)),
        Ok((0x5a, false)),
        "a hole drives nothing"
    );
}

#[test]
fn an_internal_region_answers_without_driving_the_bus() {
    // The 2A03's `$4015` shape: a register on the master's own die, whose read
    // must leave the master's data-bus latch alone.
    #[derive(Debug)]
    struct OnDie;
    impl MemOps for OnDie {
        fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
            dst.fill(0x5a);
            Ok(())
        }
        fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
            Ok(())
        }
        fn constraints(&self) -> AccessConstraints {
            AccessConstraints::word(Width::U8, Endian::Little).internal()
        }
    }
    let space = AddressSpace::new("mem", 16).with_unassigned(UnassignedPolicy::OPEN_BUS);
    space
        .topology()
        .map(Arc::new(Region::io("ondie", 1, Arc::new(OnDie))), 0x4015)
        .unwrap();
    assert_eq!(
        space.read_driven(0x4015, Width::U8, MemAttrs::DEFAULT),
        Ok((0x5a, false))
    );
}

#[test]
fn a_hole_between_two_regions_follows_the_policy() {
    let space = AddressSpace::new("mem", 16).with_unassigned(UnassignedPolicy::ONES);
    let (a_store, a) = ram("a", 2);
    let (b_store, b) = ram("b", 2);
    a_store.write_at(0, &[1, 2]).unwrap();
    b_store.write_at(0, &[3, 4]).unwrap();
    space.topology().map(a, 0).unwrap();
    space.topology().map(b, 6).unwrap();

    let mut buf = [0u8; 8];
    space.read_bytes(0, &mut buf, MemAttrs::DEFAULT).unwrap();
    assert_eq!(buf, [1, 2, 0xff, 0xff, 0xff, 0xff, 3, 4]);
}

// ---------------------------------------------------------------------------
// Retry
// ---------------------------------------------------------------------------

#[test]
fn retry_is_returned_before_a_commit_and_refused_after_one() {
    let space = AddressSpace::new("mem", 16);
    let (_, region) = ram("ram", 4);
    space.topology().map(region, 0).unwrap();
    space
        .topology()
        .map(Region::io("busy", 4, Arc::new(Busy)), 4)
        .unwrap();

    // Nothing has happened yet: the caller may retry.
    let mut buf = [0u8; 4];
    assert_eq!(
        space.read_bytes(4, &mut buf, MemAttrs::DEFAULT),
        Err(BusError::Retry)
    );

    // The RAM half already transferred, so re-running the access would read it
    // twice. That is a correctness bug, so the retry is refused.
    let mut buf = [0u8; 8];
    assert_eq!(
        space.read_bytes(0, &mut buf, MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );
    assert_eq!(
        space.write_bytes(0, &[0; 8], MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );

    // A value-typed write reaches the busy region through `SpaceView::write`'s
    // single-entry fast path rather than the span loop, and `Retry` is still
    // the right answer there: one region, nothing transferred, nothing to
    // re-run twice.
    assert_eq!(
        space.write(4, Width::U32, 0, MemAttrs::DEFAULT),
        Err(BusError::Retry)
    );
}

/// The byte order a value-typed write lays a value out in, on the fast path,
/// at every width.
///
/// `SpaceView::write` carries the *value* into the leaf now and converts it
/// there, so the byte order comes from the leaf's own `AccessConstraints`
/// rather than from a `FlatEntry::endian` read before the leaf was resolved.
/// Those agree for a single-leaf entry, which is what this asserts — and
/// asserts at all four widths, because the conversion is now a shift whose
/// amount depends on the width and the direction together, which is exactly
/// the shape that is wrong at one width and right at the others.
#[test]
fn a_value_write_lays_the_bytes_out_in_the_leafs_own_order() {
    const V: u64 = 0x1122_3344_5566_7788;
    for (endian, want) in [
        (
            Endian::Little,
            [0x88u8, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11],
        ),
        (
            Endian::Big,
            [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
        ),
    ] {
        for (width, n) in [
            (Width::U8, 1usize),
            (Width::U16, 2),
            (Width::U32, 4),
            (Width::U64, 8),
        ] {
            let space = AddressSpace::new("mem", 16);
            let store = Arc::new(RamStore::new(8));
            space
                .topology()
                .map(
                    Region::ram("ram", store.clone())
                        .with_constraints(AccessConstraints::ANY.with_endian(endian)),
                    0,
                )
                .unwrap();
            space.write(0, width, V, MemAttrs::DEFAULT).unwrap();
            let mut buf = [0u8; 8];
            store.read_at(0, &mut buf).unwrap();
            // The low `n` bytes of `V`, in `endian` order — so the big-endian
            // arm starts from the *low* half, not from the top of the value.
            let expect = &want[if endian == Endian::Big { 8 - n } else { 0 }..][..n];
            assert_eq!(&buf[..n], expect, "{endian:?} {width:?}");
            assert_eq!(
                space.read(0, width, MemAttrs::DEFAULT).unwrap(),
                V & (u64::MAX >> (64 - 8 * n as u32)),
                "and it reads back, {endian:?} {width:?}"
            );
            assert!(store.is_page_dirty(0), "and it marked the page");
        }
    }
}

/// A value-typed write that does not fit in one flat entry.
///
/// [`SpaceView::write`] resolves the target once and transfers inline when the
/// whole access lands in one entry, which is every ordinary store. This is the
/// case that fast path has to decline, in the two shapes that produce it: a
/// mirror, where one entry cannot carry a run across its own wrap, and two
/// adjacent regions. Both must behave exactly as the span loop always did —
/// the byte order is the entry the access *starts* in, and the bytes are split
/// in ascending address order.
#[test]
fn a_value_write_across_two_entries_splits_and_keeps_the_first_entrys_order() {
    // A mirror: one flat entry, but a run that stops at the wrap.
    let space = AddressSpace::new("mem", 16);
    let (store, region) = ram("ram", 0x800);
    let mirrored = Region::mirror("ram-mirror", region, 0x2000).unwrap();
    space.topology().map(mirrored, 0).unwrap();
    space
        .write(0x07fe, Width::U32, 0x1234_5678, MemAttrs::DEFAULT)
        .unwrap();
    let mut buf = [0u8; 2];
    store.read_at(0x7fe, &mut buf).unwrap();
    assert_eq!(buf, [0x78, 0x56], "the low half lands before the wrap");
    store.read_at(0x000, &mut buf).unwrap();
    assert_eq!(buf, [0x34, 0x12], "and the high half after it");
    assert_eq!(
        space.read(0x07fe, Width::U32, MemAttrs::DEFAULT).unwrap(),
        0x1234_5678,
        "and it reads back as the value that was written"
    );

    // Two regions, the first big-endian. Which order the value is laid out in
    // is decided by the entry at `addr`, and that is unchanged by locating it
    // once instead of twice.
    let space = AddressSpace::new("mem", 16);
    let be_store = Arc::new(RamStore::new(2));
    space
        .topology()
        .map(
            Region::ram("be", be_store.clone())
                .with_constraints(AccessConstraints::ANY.with_endian(Endian::Big)),
            0x100,
        )
        .unwrap();
    let (le_store, le) = ram("le", 2);
    space.topology().map(le, 0x102).unwrap();
    space
        .write(0x100, Width::U32, 0x1122_3344, MemAttrs::DEFAULT)
        .unwrap();
    be_store.read_at(0, &mut buf).unwrap();
    assert_eq!(
        buf,
        [0x11, 0x22],
        "big-endian, from the entry the write started in"
    );
    le_store.read_at(0, &mut buf).unwrap();
    assert_eq!(
        buf,
        [0x33, 0x44],
        "and the second region takes the rest of that same wire order"
    );
}

/// The read fast path and the span loop must agree — everywhere, at every
/// width, under every attribute.
///
/// [`SpaceView::read`] resolves the target once and takes the value out of the
/// leaf when the whole access lands in one entry.
/// [`SpaceView::read_driven`] is what `read` **was**: `read_span_driven` into a
/// stack buffer, then `Endian::load` over it. So the second is an oracle for
/// the first, and the two must answer identically — the same value *and* the
/// same error — over a map with one of every shape in it.
///
/// The devices below are deliberately side-effect-free. A `Fifo` would make
/// the two calls differ for a reason that is not a defect, and the shape that
/// answer belongs to is `a_debug_read_does_not_pop_a_fifo`.
#[test]
fn a_value_read_agrees_with_the_span_loop_everywhere() {
    let space = AddressSpace::new("mem", 32);
    let (le_store, le) = ram("le", 0x40);
    let be_store = Arc::new(RamStore::new(0x40));
    let (mirror_store, mirror_src) = ram("mirror-src", 0x10);
    let (guarded_store, guarded) = ram("guarded", 0x40);
    let (or_a_store, or_a) = ram("or-a", 0x40);
    let (or_b_store, or_b) = ram("or-b", 0x40);
    let rom = Arc::new(RomStore::from_slice(
        &(0..0x40u8).map(|b| b ^ 0x5a).collect::<Vec<_>>(),
    ));
    for (i, store) in [&le_store, &be_store, &guarded_store, &or_a_store]
        .into_iter()
        .enumerate()
    {
        for off in 0..0x40u64 {
            store
                .write_u8(off, (off as u8).wrapping_mul(7).wrapping_add(i as u8 * 31))
                .unwrap();
        }
    }
    for off in 0..0x10u64 {
        mirror_store.write_u8(off, 0xa0 | off as u8).unwrap();
    }
    for off in 0..0x40u64 {
        or_b_store.write_u8(off, 0x80 >> (off % 8)).unwrap();
    }

    {
        let mut t = space.topology();
        // Plain little-endian RAM.
        t.map(le, 0x000).unwrap();
        // A big-endian region: the byte order now comes from the leaf.
        t.map(
            Region::ram("be", be_store.clone())
                .with_constraints(AccessConstraints::ANY.with_endian(Endian::Big)),
            0x040,
        )
        .unwrap();
        // ROM, whose value path is separate from RAM's.
        t.map(Region::rom("rom", rom, RomWrite::Ignore), 0x080)
            .unwrap();
        // A mirror: one entry, but a run that stops at every wrap — the case
        // the fast path has to decline.
        t.map(Region::mirror("mirror", mirror_src, 0x40).unwrap(), 0x0c0)
            .unwrap();
        // A device that accepts 32-bit accesses and nothing else, so the
        // constraint check has something to refuse.
        t.map(Region::io("reg32", 0x40, Arc::new(Reg32::default())), 0x100)
            .unwrap();
        // A big-endian 16-bit device: the I/O arm still materialises bytes.
        t.map(Region::io("be16", 0x40, Arc::new(BeReg::default())), 0x140)
            .unwrap();
        // 0x180 is left unmapped.
        // A mapping that permits neither writes nor execution, so
        // `MemAttrs::read_perm` has a leaf that refuses a fetch and answers a
        // load.
        t.map_with_perms(guarded, 0x1c0, Perms::READ).unwrap();
        // Reads and writes to two different chips at one address.
        t.map(
            Region::split(
                "split",
                Region::io("split-rd", 0x40, Arc::new(Scratch::new(0x40))),
                Region::io("split-wr", 0x40, Arc::new(Scratch::new(0x40))),
            )
            .unwrap(),
            0x200,
        )
        .unwrap();
        // A wired-or, which is the one entry shape that keeps the byte path.
        t.map(
            Region::container_with(
                "open-bus",
                0x40,
                vec![Mapping::new(or_a, 0), Mapping::new(or_b, 0)],
                CombinePolicy::WiredOr,
            ),
            0x240,
        )
        .unwrap();
    }

    let attrs = [
        MemAttrs::DEFAULT,
        MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH),
        MemAttrs::DEBUG,
        MemAttrs::DEFAULT.with_privileged(true),
        MemAttrs::DEFAULT.with_bus(0xa5),
    ];
    let mut faults = 0u32;
    let mut protected = 0u32;
    for addr in 0..0x290u64 {
        for width in [Width::U8, Width::U16, Width::U32, Width::U64] {
            for a in attrs {
                let fast = space.read(addr, width, a);
                let span = space.read_driven(addr, width, a).map(|(v, _)| v);
                assert_eq!(fast, span, "{addr:#06x} {width:?} {a:?}");
                match fast {
                    Err(BusError::BadAccess) => faults += 1,
                    Err(BusError::Protected) => protected += 1,
                    _ => {}
                }
            }
        }
    }
    // The map has to actually contain the refusals, or the loop above is
    // asserting that two paths agree about nothing.
    assert!(faults > 0, "no width or alignment refusal was reached");
    assert!(protected > 0, "no permission refusal was reached");
}

/// A fetch of a page without [`Perms::EXEC`] is refused, and the value path is
/// the one refusing it.
///
/// `FlatLeaf::read_value` asks [`MemAttrs::read_perm`] exactly as
/// `FlatLeaf::read` does, and this is the assertion that stops it quietly
/// asking for `READ` instead — which would be a mapping that becomes
/// executable the moment it got hot enough to take the fast path.
#[test]
fn the_value_read_path_refuses_a_fetch_of_a_non_executable_mapping() {
    let space = AddressSpace::new("mem", 16);
    let (_store, region) = ram("text", 0x10);
    space
        .topology()
        .map_with_perms(region, 0, Perms::RW)
        .unwrap();
    let fetch = MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH);
    assert!(space.read(0, Width::U32, MemAttrs::DEFAULT).is_ok());
    assert_eq!(
        space.read(0, Width::U32, fetch),
        Err(BusError::Protected),
        "a fetch wants EXEC, and this mapping has none"
    );
    // And a debug read is a data read however it is marked, which is the one
    // asymmetry between the two directions.
    assert!(space.read(0, Width::U32, MemAttrs::DEBUG).is_ok());
}

// ---------------------------------------------------------------------------
// Dirty tracking
// ---------------------------------------------------------------------------

#[test]
fn writes_mark_pages_dirty_and_reads_do_not() {
    let space = AddressSpace::new("mem", 32);
    let store = Arc::new(RamStore::with_page_bits(0x4000, 12));
    space
        .topology()
        .map(Region::ram("fb", store.clone()), 0)
        .unwrap();

    assert_eq!(store.dirty_page_count(), 0);
    space.read(0x2000, Width::U32, MemAttrs::DEFAULT).unwrap();
    assert_eq!(store.dirty_page_count(), 0, "a read is not a write");

    space
        .write(0x2004, Width::U32, 1, MemAttrs::DEFAULT)
        .unwrap();
    assert!(store.is_page_dirty(2));
    assert!(!store.is_page_dirty(1));

    let mut pages = Vec::new();
    store.for_each_dirty_page(|p| pages.push(p));
    assert_eq!(pages, vec![2]);

    assert!(store.take_page_dirty(2));
    assert!(!store.take_page_dirty(2));

    // A write that straddles a page boundary dirties both.
    space
        .write_bytes(0x0ffe, &[0; 4], MemAttrs::DEFAULT)
        .unwrap();
    let mut pages = Vec::new();
    store.for_each_dirty_page(|p| pages.push(p));
    assert_eq!(pages, vec![0, 1]);

    store.clear_dirty();
    assert_eq!(store.dirty_page_count(), 0);

    // A debug *write* still dirties: the bytes really did change, and a
    // framebuffer that missed it would show stale pixels.
    space
        .write(0x3000, Width::U8, 0xff, MemAttrs::DEBUG)
        .unwrap();
    assert!(store.is_page_dirty(3));
}

/// The invariant `RamStore::mark_dirty`'s test-before-set rests on: between two
/// clears the bitmap only ever gains bits, and a clear is always seen by the
/// next mark.
///
/// `mark_dirty` skips the `fetch_or` when the bit is already set, which is
/// sound *because* nothing clears a bit except a consumer at a safe point. Two
/// ways to get that wrong would both pass the neighbouring test: caching the
/// bitmap word across marks, and testing a bit other than the one about to be
/// set. This walks a page repeatedly to drive the skip path, then clears
/// underneath and writes again to prove the skip did not become permanent.
#[test]
fn dirty_bits_are_monotone_between_clears() {
    let space = AddressSpace::new("mem", 32);
    let store = Arc::new(RamStore::with_page_bits(0x4000, 12));
    space
        .topology()
        .map(Region::ram("ram", store.clone()), 0)
        .unwrap();

    // Every page, several times over, in an order that revisits an
    // already-dirty page and then a fresh one — so a mark that skipped must
    // still set the *next* page's bit.
    for round in 0..4u64 {
        for page in 0..4u64 {
            let addr = page * 0x1000 + round * 8;
            space
                .write(addr, Width::U32, round, MemAttrs::DEFAULT)
                .unwrap();
            // Monotone: nothing written so far has lost its bit.
            for seen in 0..=page {
                assert!(
                    store.is_page_dirty(seen),
                    "page {seen} lost its bit in round {round}"
                );
            }
        }
    }
    assert_eq!(store.dirty_page_count(), 4);

    // The clear a consumer performs at a safe point. Every page must dirty
    // again afterwards, which is the half a cached or stale test would break.
    store.clear_dirty();
    assert_eq!(store.dirty_page_count(), 0);
    for page in 0..4u64 {
        space
            .write(page * 0x1000, Width::U8, 0xa5, MemAttrs::DEFAULT)
            .unwrap();
        assert!(store.is_page_dirty(page), "page {page} did not re-dirty");
    }

    // And the same through the single-page clear, which is the shape a
    // page-at-a-time snapshot uses.
    assert!(store.take_page_dirty(1));
    assert!(!store.is_page_dirty(1));
    space
        .write(0x1000, Width::U8, 0x5a, MemAttrs::DEFAULT)
        .unwrap();
    assert!(store.is_page_dirty(1), "a taken page did not re-dirty");
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

#[test]
fn a_dense_table_agrees_with_the_flat_view_everywhere() {
    let build = |policy: DispatchPolicy| {
        let space = AddressSpace::new("mem", 32).with_dispatch(policy);
        let store = Arc::new(RamStore::new(0x8000));
        for i in 0..0x8000u64 {
            store.write_u8(i, (i & 0xff) as u8).unwrap();
        }
        space
            .topology()
            .map(Region::ram("ram", store), 0x1_0000)
            .unwrap();
        space
            .topology()
            .map(Region::io("io", 0x20, Arc::new(Scratch::new(0x20))), 0x4000)
            .unwrap();
        space
            .topology()
            .map(Region::io("io2", 0x8, Arc::new(Scratch::new(0x8))), 0x4100)
            .unwrap();
        space.with_unassigned(UnassignedPolicy::ONES)
    };
    let flat = build(DispatchPolicy::Flat);
    let dense = build(DispatchPolicy::Dense {
        page_bits: 12,
        cover: 0x2_0000,
    });
    assert!(flat.view().dispatch().is_none());
    let dense_view = dense.view();
    let table = dense_view.dispatch().expect("dense table asked for");
    assert_eq!(table.len(), 0x20);

    // The 32-byte I/O window is a sub-page entry; a full RAM page is direct.
    assert_eq!(table.lookup(0x4000), Some(DispatchEntry::SubPage));
    assert_eq!(table.lookup(0x1_1000), {
        let i = dense.view().flat_view().find(0x1_1000).unwrap() as u32;
        Some(DispatchEntry::Direct(i))
    });
    assert_eq!(table.lookup(0x3000), Some(DispatchEntry::Unassigned));
    // Above the table's reach, lookups fall through to the flat view.
    assert_eq!(table.lookup(0x2_0000), None);

    for addr in [
        0u64,
        0x3fff,
        0x4000,
        0x4001,
        0x401f,
        0x4020,
        0x4100,
        0x4108,
        0xffff,
        0x1_0000,
        0x1_0001,
        0x1_7fff,
        0x1_8000,
        0x2_0000,
        0xffff_ffff,
    ] {
        assert_eq!(
            flat.read(addr, Width::U8, MemAttrs::DEFAULT),
            dense.read(addr, Width::U8, MemAttrs::DEFAULT),
            "{addr:#x}"
        );
        assert_eq!(flat.locate(addr), dense.locate(addr), "{addr:#x}");
    }
}

#[test]
fn auto_dispatch_declines_a_tiny_map() {
    let space = AddressSpace::new("mem", 16).with_dispatch(DispatchPolicy::Auto);
    let (_, region) = ram("ram", 0x800);
    space.topology().map(region, 0).unwrap();
    assert!(
        space.view().dispatch().is_none(),
        "one entry needs no table"
    );
}

// ---------------------------------------------------------------------------
// Combine policies
// ---------------------------------------------------------------------------

#[test]
fn a_wired_or_container_combines_its_children() {
    let (a_store, a) = ram("a", 1);
    let (b_store, b) = ram("b", 1);
    a_store.write_at(0, &[0b1010_0000]).unwrap();
    b_store.write_at(0, &[0b0000_0101]).unwrap();
    let bus = Region::container_with(
        "open-bus",
        1,
        vec![Mapping::new(a, 0), Mapping::new(b, 0)],
        CombinePolicy::WiredOr,
    );

    let space = AddressSpace::new("mem", 16);
    space.topology().map(bus, 0).unwrap();
    assert_eq!(
        space.read(0, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0b1010_0101
    );
    // A write reaches every responder, which is what a wired bus does.
    space.write(0, Width::U8, 0x0f, MemAttrs::DEFAULT).unwrap();
    assert_eq!(a_store.read_u8(0).unwrap(), 0x0f);
    assert_eq!(b_store.read_u8(0).unwrap(), 0x0f);
}

// ---------------------------------------------------------------------------
// The NES memory map — the shape this design has to support
// ---------------------------------------------------------------------------

/// PPU register file: eight registers, and reading `$2002` clears the vblank
/// flag unless the access is a debug access.
#[derive(Debug, Default)]
struct PpuRegs {
    status: AtomicU64,
    latch: AtomicU64,
}

impl MemOps for PpuRegs {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        let v = match offset {
            2 => {
                let v = self.status.load(Ordering::Relaxed);
                if !attrs.debug {
                    self.status.store(v & 0x7f, Ordering::Relaxed);
                }
                v
            }
            _ => self.latch.load(Ordering::Relaxed),
        };
        dst[0] = v as u8;
        Ok(())
    }

    fn write(&self, _offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        self.latch.store(u64::from(src[0]), Ordering::Relaxed);
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::word(Width::U8, Endian::Little)
    }
}

#[test]
fn the_nes_memory_map() {
    // $0000-$07FF  2 KiB internal RAM, mirrored through $1FFF
    // $2000-$2007  PPU registers, mirrored every 8 bytes through $3FFF
    // $4000-$401F  APU and I/O registers
    // $8000-$FFFF  cartridge PRG ROM, an 8 KiB switchable bank at $8000
    let wram = Arc::new(RamStore::new(0x800));
    let wram_region: RegionRef = Region::ram("wram", wram.clone()).into();
    let ppu_ops = Arc::new(PpuRegs::default());
    let ppu_region: RegionRef = Region::io("ppu", 8, ppu_ops.clone()).into();
    let apu_ops = Arc::new(Scratch::new(0x20));
    let mut prg = Vec::new();
    for bank in 0..8u8 {
        prg.extend(::core::iter::repeat_n(bank, 0x2000));
    }
    let prg: RegionRef = Region::rom("prg", Arc::new(RomStore::new(prg)), RomWrite::Ignore).into();
    let bank_lo: RegionRef = Region::alias("prg-lo", prg.clone(), 0, 0x2000)
        .unwrap()
        .into();
    let bank_hi: RegionRef = Region::alias("prg-hi", prg, 0xc000, 0x4000).unwrap().into();

    // The 6502 sees an open bus: unmapped reads return the last thing on it,
    // which for our purposes is all-ones, and we want them counted.
    let cpu = AddressSpace::new("cpu", 16)
        .with_unassigned(UnassignedPolicy::ONES.logged())
        .with_dispatch(DispatchPolicy::Dense {
            page_bits: 12,
            cover: 0x1_0000,
        });

    cpu.topology()
        .map(
            Region::mirror("wram-mirror", wram_region, 0x2000).unwrap(),
            0,
        )
        .unwrap();
    cpu.topology()
        .map(
            Region::mirror("ppu-mirror", ppu_region, 0x2000).unwrap(),
            0x2000,
        )
        .unwrap();
    cpu.topology()
        .map(Region::io("apu-io", 0x20, apu_ops.clone()), 0x4000)
        .unwrap();
    cpu.topology().map(bank_lo.clone(), 0x8000).unwrap();
    cpu.topology().map(bank_hi, 0xc000).unwrap();

    // Five regions, five flat entries plus the two holes are not entries.
    assert_eq!(cpu.view().flat_view().len(), 5);

    // --- RAM, mirrored four times -------------------------------------
    cpu.write(0x0000, Width::U8, 0x42, MemAttrs::DEFAULT)
        .unwrap();
    for base in [0x0000u64, 0x0800, 0x1000, 0x1800] {
        assert_eq!(
            cpu.read(base, Width::U8, MemAttrs::DEFAULT).unwrap(),
            0x42,
            "RAM mirror at {base:#x}"
        );
    }
    cpu.write(0x1fff, Width::U8, 0x37, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(wram.read_u8(0x7ff).unwrap(), 0x37);
    assert_eq!(
        cpu.read(0x07ff, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x37
    );

    // The 6502 stack lives at $0100-$01FF and is ordinary RAM.
    cpu.write(0x01fd, Width::U8, 0x80, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(wram.read_u8(0x1fd).unwrap(), 0x80);

    // --- PPU registers, mirrored every eight bytes ---------------------
    ppu_ops.status.store(0x80, Ordering::Relaxed);
    // A debugger may look at $2002 without clearing vblank.
    assert_eq!(cpu.read(0x2002, Width::U8, MemAttrs::DEBUG).unwrap(), 0x80);
    assert_eq!(ppu_ops.status.load(Ordering::Relaxed), 0x80);
    // The guest reads it, at the last mirror in the range, and it clears.
    assert_eq!(
        cpu.read(0x3ffa, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x80
    );
    assert_eq!(ppu_ops.status.load(Ordering::Relaxed), 0x00);
    // $2000 and $3FF8 are the same register.
    cpu.write(0x3ff8, Width::U8, 0x1e, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        cpu.read(0x2000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x1e
    );
    // The PPU is byte-only; a 16-bit access to it is a bus error, not two
    // silent register reads.
    assert_eq!(
        cpu.read(0x2000, Width::U16, MemAttrs::DEFAULT),
        Err(BusError::BadAccess)
    );

    // --- APU and controller ports at $4000, 32 bytes -------------------
    cpu.write(0x4016, Width::U8, 0x01, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        cpu.read(0x4016, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x01
    );
    // $4020 is past the end of the block: open bus, and counted.
    assert_eq!(
        cpu.read(0x4020, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xff
    );
    assert_eq!(cpu.unassigned_log().count, 1);
    assert_eq!(cpu.unassigned_log().last_addr, 0x4020);
    // So is the cartridge expansion area at $6000 with no WRAM fitted.
    assert_eq!(
        cpu.read(0x6000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xff
    );

    // --- PRG ROM, and a mapper rebanking it ----------------------------
    assert_eq!(cpu.read(0x8000, Width::U8, MemAttrs::DEFAULT).unwrap(), 0);
    assert_eq!(cpu.read(0xc000, Width::U8, MemAttrs::DEFAULT).unwrap(), 6);
    assert_eq!(cpu.read(0xfffc, Width::U8, MemAttrs::DEFAULT).unwrap(), 7);
    // Writing ROM is swallowed, not faulted: that is how a mapper register is
    // written on most boards.
    cpu.write(0x8000, Width::U8, 0xff, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(cpu.read(0x8000, Width::U8, MemAttrs::DEFAULT).unwrap(), 0);

    let gen_before = cpu.generation();
    for bank in 0..6u64 {
        cpu.rebase(&bank_lo, bank * 0x2000).unwrap();
        assert_eq!(
            cpu.read(0x8000, Width::U8, MemAttrs::DEFAULT).unwrap(),
            bank
        );
    }
    assert_eq!(
        cpu.generation(),
        gen_before,
        "an MMC3 rebanks 15000 times a second; none of them may be a retopology"
    );

    // --- The dispatch table over a 64 KiB space ------------------------
    let cpu_view = cpu.view();
    let table = cpu_view.dispatch().expect("dense table asked for");
    assert_eq!(table.len(), 16);
    // RAM pages are the fast path.
    assert!(matches!(
        table.lookup(0x0000),
        Some(DispatchEntry::Direct(_))
    ));
    assert!(matches!(
        table.lookup(0x1000),
        Some(DispatchEntry::Direct(_))
    ));
    // The APU's 32 bytes at $4000 cannot be described by a 4 KiB page.
    assert_eq!(table.lookup(0x4000), Some(DispatchEntry::SubPage));
    // $6000-$6FFF has nothing in it at all.
    assert_eq!(table.lookup(0x6000), Some(DispatchEntry::Unassigned));
    // ROM pages are mapped, but not the RAM fast path.
    assert!(matches!(
        table.lookup(0x8000),
        Some(DispatchEntry::Mapped(_))
    ));

    // --- A DMA-shaped bulk transfer: OAM DMA copies a page of RAM ------
    for i in 0..0x100u64 {
        wram.write_u8(0x200 + i, i as u8).unwrap();
    }
    let mut oam = [0u8; 0x100];
    cpu.read_bytes(0x0200, &mut oam, MemAttrs::DEFAULT).unwrap();
    assert_eq!(oam[0x42], 0x42);
}

// ---------------------------------------------------------------------------
// Nesting
// ---------------------------------------------------------------------------

#[test]
fn a_bridge_window_translates_addresses_through_two_levels() {
    // A container standing in for a bridge: a device sits at $40 inside it,
    // and the bridge's aperture is at $1000 in the space. The device must see
    // its own register offsets, not the space's addresses.
    let ops = Arc::new(Scratch::new(0x10));
    let inner = Region::container(
        "bridge",
        0x100,
        vec![Mapping::new(Region::io("dev", 0x10, ops.clone()), 0x40)],
    );
    let outer = Region::container("root-bus", 0x1000, vec![Mapping::new(inner, 0x200)]);

    let space = AddressSpace::new("mem", 32).with_unassigned(UnassignedPolicy::ZEROS);
    space.topology().map(outer, 0x1000).unwrap();

    // $1000 + $200 + $40 + 3
    space
        .write(0x1243, Width::U8, 0xab, MemAttrs::DEFAULT)
        .unwrap();
    let mut seen = [0u8; 1];
    ops.read(3, &mut seen, MemAttrs::DEFAULT).unwrap();
    assert_eq!(seen[0], 0xab, "the device sees its own register offset");

    // Only the device's 16 bytes are mapped; the rest of the bridge is a hole.
    assert_eq!(space.view().flat_view().len(), 1);
    assert_eq!(space.view().flat_view().entries()[0].start(), 0x1240);
    assert_eq!(space.view().flat_view().entries()[0].len(), 0x10);
}

#[test]
fn an_alias_onto_a_container_exposes_its_children_shifted() {
    let (store, region) = ram("ram", 0x100);
    store.write_at(0x80, &[0x5a]).unwrap();
    let container: RegionRef =
        Region::container("bus", 0x100, vec![Mapping::new(region, 0)]).into();
    // The top half of the container, seen at $2000.
    let window = Region::alias("upper-half", container, 0x80, 0x80).unwrap();

    let space = AddressSpace::new("mem", 16);
    space.topology().map(window, 0x2000).unwrap();
    assert_eq!(
        space.read(0x2000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x5a
    );
}

#[test]
fn a_container_does_not_decode_past_its_own_end() {
    let (store, region) = ram("ram", 0x100);
    store.write_at(0xff, &[0x11]).unwrap();
    // The container is only $80 wide, so the top half of the RAM inside it is
    // simply not decoded — a window does not wrap.
    let container = Region::container("narrow", 0x80, vec![Mapping::new(region, 0)]);
    let space = AddressSpace::new("mem", 16).with_unassigned(UnassignedPolicy::ONES);
    space.topology().map(container, 0).unwrap();

    assert_eq!(space.view().flat_view().extent(), 0x80);
    assert_eq!(space.read(0x7f, Width::U8, MemAttrs::DEFAULT).unwrap(), 0);
    assert_eq!(
        space.read(0x80, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xff
    );
}

// ---------------------------------------------------------------------------
// Sharing, and the topology guard
// ---------------------------------------------------------------------------
//
// The blocking flaw these cover, stated once: topology used to take `&mut
// self`, so as soon as a machine wrapped a space in an `Arc` and handed clones
// to its bus masters (§4.4's `Initiator`), nothing could borrow it mutably
// again and a BAR move or a hot-plug was unrepresentable.

/// A device that moves its own aperture when written — a PCI BAR in miniature.
///
/// `inline` selects the *wrong* way to do it, which the lock ladder must catch
/// rather than merely discourage.
#[derive(Debug)]
struct Bar {
    /// Filled in once the mapping exists. `Weak`, so the region the space holds
    /// does not keep that space alive.
    link: sync::Mutex<Option<(Weak<AddressSpace>, MappingId)>>,
    /// Where a handler that plays by the rules puts its remap.
    queue: sync::Mutex<Deferred>,
    inline: bool,
}

impl Bar {
    fn new(inline: bool) -> Bar {
        Bar {
            link: sync::Mutex::new(None),
            queue: sync::Mutex::new(Deferred::new()),
            inline,
        }
    }

    fn attach(&self, space: &Arc<AddressSpace>, id: MappingId) {
        *self.link.lock() = Some((Arc::downgrade(space), id));
    }

    /// Run whatever the last write deferred, with no lock of ours held.
    fn drain(&self) -> usize {
        // The queue is taken out rather than drained under the lock: the
        // actions reach back into the space, and holding a lock across an
        // outward call is the mistake this whole exercise is about.
        let mut pending = ::core::mem::take(&mut *self.queue.lock());
        pending.drain()
    }
}

impl MemOps for Bar {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, _offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        // Read the link into a local so the `link` lock is released before
        // anything outward happens — including before the deliberate mistake,
        // so what that asserts is TOPOLOGY-under-TOPOLOGY rather than an
        // artefact of holding a leaf.
        let link = self.link.lock().clone();
        let Some((space, id)) = link else {
            return Ok(());
        };
        let base = u64::from(src[0]) << 12;
        if self.inline {
            // Wrong: this handler was reached *through* the space's read guard,
            // so taking the write guard here inverts the ladder.
            if let Some(space) = space.upgrade() {
                let _ = space.topology().remap(id, base);
            }
        } else {
            // Right: queue it, and let the caller run it once we have returned
            // and the access has released its guard.
            self.queue.lock().push(move || {
                if let Some(space) = space.upgrade() {
                    let _ = space.topology().remap(id, base);
                }
            });
        }
        Ok(())
    }
}

/// A space with a one-byte BAR register at $0000 and 4 KiB of RAM at $8000.
fn bar_machine(inline: bool) -> (Arc<AddressSpace>, Arc<Bar>, MappingId) {
    let (store, ram_region) = ram("bar-ram", 0x1000);
    store.write_at(0, &[0xa5]).unwrap();
    let bar = Arc::new(Bar::new(inline));

    let space = Arc::new(AddressSpace::new("mem", 20).with_unassigned(UnassignedPolicy::ONES));
    let id = {
        let mut topo = space.topology();
        topo.map(Region::io("bar-reg", 1, bar.clone()), 0).unwrap();
        topo.map(ram_region, 0x8000).unwrap()
    };
    bar.attach(&space, id);
    (space, bar, id)
}

#[test]
fn a_shared_space_can_still_be_retopologised() {
    let (store, region) = ram("ram", 0x100);
    store.write_at(0, &[0x77]).unwrap();
    let space = Arc::new(AddressSpace::new("mem", 16).with_unassigned(UnassignedPolicy::ONES));

    // Two more holders, exactly as a CPU and a DMA engine would be.
    let cpu_view = Arc::clone(&space);
    let dma_view = Arc::clone(&space);
    assert_eq!(Arc::strong_count(&space), 3);

    // Every line below goes through `&AddressSpace`.
    let id = space.topology().map(region, 0x1000).unwrap();
    assert_eq!(
        cpu_view.read(0x1000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x77
    );

    // A BAR move, from a shared handle.
    space.topology().remap(id, 0x4000).unwrap();
    assert_eq!(
        cpu_view.read(0x1000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xff,
        "the old aperture is gone"
    );
    assert_eq!(
        dma_view.read(0x4000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0x77
    );

    // And a hot-unplug.
    space.topology().unmap(id).unwrap();
    assert_eq!(
        dma_view.read(0x4000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xff
    );
}

#[test]
fn a_rebase_through_a_shared_space_still_leaves_the_generation_alone() {
    // The property the guard had to preserve: `rebase` takes a read guard and a
    // retopology takes the write guard, so the cheap case provably cannot touch
    // the topology even now that both are callable from `&self`.
    let mut rom = Vec::new();
    for bank in 0..4u8 {
        rom.extend(::core::iter::repeat_n(bank, 0x2000));
    }
    let prg: RegionRef = Region::rom("prg", Arc::new(RomStore::new(rom)), RomWrite::Ignore).into();
    let window: RegionRef = Region::alias("prg-bank", prg, 0, 0x2000).unwrap().into();

    let space = Arc::new(AddressSpace::new("cpu", 16));
    let mapper = Arc::clone(&space);
    let id = space.topology().map(window.clone(), 0x8000).unwrap();

    let gen_after_map = space.generation();
    let entries = space.view().flat_view().len();
    for bank in 0..4u64 {
        mapper.rebase(&window, bank * 0x2000).unwrap();
        assert_eq!(
            space.read(0x8000, Width::U8, MemAttrs::DEFAULT).unwrap(),
            bank
        );
    }
    assert_eq!(
        space.generation(),
        gen_after_map,
        "a rebase must not invalidate a single TLB entry"
    );
    assert_eq!(space.view().flat_view().len(), entries);

    // The retopology next door does bump it, so the counter is not simply dead.
    space.topology().remap(id, 0xa000).unwrap();
    assert!(space.generation() > gen_after_map);
}

#[test]
fn a_remap_from_a_write_handler_goes_through_deferred() {
    let (space, bar, id) = bar_machine(false);

    // The BAR write reaches the handler through the space's *read* guard, so
    // the handler queues the move instead of making it.
    space.write(0, Width::U8, 0x04, MemAttrs::DEFAULT).unwrap();
    assert_eq!(
        space.read(0x8000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xa5,
        "nothing observable happens until the queue is drained"
    );

    // The caller drains once the handler has returned and the guard is gone.
    assert_eq!(bar.drain(), 1);
    assert_eq!(
        space.read(0x8000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xff,
        "the aperture moved"
    );
    assert_eq!(
        space.read(0x4000, Width::U8, MemAttrs::DEFAULT).unwrap(),
        0xa5
    );

    // And it really was the mapping the device was handed, not a new one.
    let view = space.view();
    assert!(view.mappings().any(|(i, m)| i == id && m.base == 0x4000));
}

#[test]
#[cfg(debug_assertions)]
fn a_topology_lock_under_a_bus_lock_is_a_ladder_violation() {
    // A CPU holds a BUS-ranked lock across every access it issues (see
    // `Mos6502`), and TOPOLOGY sits *above* BUS because a retopology calls down
    // into buses. Taking one under the other is the inversion that deadlocks a
    // threaded backend, and the rank check reports it without having to try.
    let cpu_session = sync::Mutex::with_rank(sync::LockRank::BUS, ());
    assert!(!sync::violates_lock_order(sync::LockRank::TOPOLOGY));
    let held = cpu_session.lock();
    assert!(
        sync::violates_lock_order(sync::LockRank::TOPOLOGY),
        "TOPOLOGY under BUS must be reported as an inversion"
    );
    drop(held);
    assert!(!sync::violates_lock_order(sync::LockRank::TOPOLOGY));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "lock order violation")]
fn opening_topology_under_a_bus_lock_panics() {
    let space = AddressSpace::new("mem", 16);
    let cpu_session = sync::Mutex::with_rank(sync::LockRank::BUS, ());
    let _held = cpu_session.lock();
    // Not "discouraged": this is a panic naming both ranks.
    let _topo = space.topology();
}

#[test]
#[cfg(any(debug_assertions, not(feature = "std")))]
#[should_panic(expected = "TOPOLOGY")]
fn an_inline_remap_from_a_write_handler_panics() {
    // The same device as the deferred test, wired the wrong way. No CPU lock is
    // involved here at all: the access path's own read guard is already
    // recorded at TOPOLOGY and the ladder is strictly increasing, so
    // TOPOLOGY-under-TOPOLOGY is caught on its own.
    //
    // Two independent mechanisms catch it, which is why the `cfg` is wider than
    // the other ladder tests and the expected text is just the rank's name: the
    // rank check in any debug build ("lock order violation: acquiring TOPOLOGY
    // while holding TOPOLOGY"), and the `single` backend's own re-entrancy
    // assert in a release one ("write of a `single` RwLock (TOPOLOGY) that is
    // already held"). A release `native-std` build has neither and would
    // deadlock instead — which is the deal the ladder makes everywhere else in
    // this crate, not a gap peculiar to spaces.
    let (space, _bar, _id) = bar_machine(true);
    let _ = space.write(0, Width::U8, 0x04, MemAttrs::DEFAULT);
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "lock order violation")]
fn two_spaces_cannot_have_their_topology_open_at_once() {
    // Same rank twice is a violation, so a cross-space retopology is two
    // sequential guards. Asserted rather than merely documented, because it is
    // the one thing about this design that surprises people — see `Nrom`.
    let cpu = AddressSpace::new("cpu", 16);
    let ppu = AddressSpace::new("ppu", 14);
    let _a = cpu.topology();
    let _b = ppu.topology();
}

#[test]
fn an_access_during_a_retopology_retries_rather_than_deadlocking() {
    // A reader never *blocks* on the topology lock: waiting there while holding
    // a BUS lock is the other half of the deadlock the ladder forbids, since a
    // retopology is allowed to take BUS locks underneath TOPOLOGY. It reports
    // `Retry` instead, which is legal precisely because nothing has happened.
    let (_store, region) = ram("ram", 0x100);
    let space = AddressSpace::new("mem", 16);
    space.topology().map(region, 0).unwrap();

    let topo = space.topology();
    assert_eq!(
        space.read(0, Width::U8, MemAttrs::DEFAULT),
        Err(BusError::Retry)
    );
    assert_eq!(
        space.write(0, Width::U8, 1, MemAttrs::DEFAULT),
        Err(BusError::Retry)
    );
    assert!(space.try_view().is_none());
    assert!(
        space.try_topology().is_none(),
        "and a second writer is told so rather than waiting"
    );
    drop(topo);

    assert!(space.read(0, Width::U8, MemAttrs::DEFAULT).is_ok());
}

// ---------------------------------------------------------------------------
// The mapping layer: permissions, direction, and one flatten per batch
// ---------------------------------------------------------------------------

#[test]
fn a_read_only_mapping_refuses_a_write_and_says_why() {
    // The store is perfectly writable. What refuses is the *mapping*, which is
    // the whole point: permission is a property of the decode in front of a
    // region, not of the region.
    let (store, region) = ram("ram", 0x100);
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map_with_perms(region, 0, Perms::RX)
        .unwrap();

    assert!(space.read(0x10, Width::U8, MemAttrs::DEFAULT).is_ok());
    assert_eq!(
        space.write(0x10, Width::U8, 0xaa, MemAttrs::DEFAULT),
        Err(BusError::Protected),
        "a write must be refused, and told apart from a bad width"
    );
    // Refused, not partly performed.
    assert_eq!(store.read_u8(0x10), Ok(0));

    // And a debug write is refused the same way: a monitor must not be the
    // thing that breaks a share or moves a mapping.
    assert_eq!(
        space.write(0x10, Width::U8, 0xaa, MemAttrs::DEBUG),
        Err(BusError::Protected)
    );
    assert_eq!(store.read_u8(0x10), Ok(0));
}

#[test]
fn a_write_only_mapping_refuses_a_read() {
    let (_store, region) = ram("ram", 0x100);
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map_with_perms(region, 0, Perms::WRITE)
        .unwrap();

    assert!(space.write(0, Width::U8, 0x5a, MemAttrs::DEFAULT).is_ok());
    assert_eq!(
        space.read(0, Width::U8, MemAttrs::DEFAULT),
        Err(BusError::Protected)
    );
}

#[test]
fn permissions_intersect_down_the_tree() {
    // A read-only container makes its children read-only however they were
    // mapped inside it: the container's decode is in front of them.
    let (_store, region) = ram("ram", 0x100);
    let inner = Mapping::new(Arc::new(region), 0).with_perms(Perms::RWX);
    let container = Region::container("board", 0x100, vec![inner]);
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map_with_perms(container, 0, Perms::READ)
        .unwrap();

    assert!(space.read(0, Width::U8, MemAttrs::DEFAULT).is_ok());
    assert_eq!(
        space.write(0, Width::U8, 1, MemAttrs::DEFAULT),
        Err(BusError::Protected)
    );
}

#[test]
fn reads_and_writes_resolve_to_different_mappings_when_the_terms_differ() {
    // A Master System's slot 2 with `$FFFC` bit 3 set: the same address reads
    // the ROM bank and writes the on-cartridge RAM. Two overlapping mappings
    // with complementary permissions, and no new region kind.
    let rom_store = Arc::new(RomStore::new(vec![0xb2; 0x100]));
    let rom = Region::rom("bank", rom_store, RomWrite::Ignore);
    let (ram_store, ram_region) = ram("cart-ram", 0x100);

    let space = AddressSpace::new("mem", 16);
    {
        let mut topo = space.topology();
        topo.map_with_perms(rom, 0x8000, Perms::RX).unwrap();
        topo.map_with(
            Mapping::new(Arc::new(ram_region), 0x8000)
                .with_priority(1)
                .with_perms(Perms::WRITE),
        )
        .unwrap();
    }

    assert_eq!(
        space.read(0x8000, Width::U8, MemAttrs::DEFAULT),
        Ok(0xb2),
        "the higher-priority mapping cannot answer a read, so the ROM does"
    );
    space
        .write(0x8000, Width::U8, 0x5a, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        ram_store.read_u8(0),
        Ok(0x5a),
        "and the write reached the RAM, not the ROM"
    );
    assert_eq!(
        space.read(0x8000, Width::U8, MemAttrs::DEFAULT),
        Ok(0xb2),
        "which the read still cannot see"
    );

    let view = space.view();
    let entry = view
        .flat_view()
        .entry(view.locate(0x8000).unwrap())
        .unwrap();
    assert!(
        entry.write_to().is_some(),
        "one entry, two destinations — not two entries"
    );
    assert!(!entry.is_direct_ram(), "and not the dispatch fast path");
}

/// The pair that says what enforcing [`Perms::EXEC`] means: the fetch is
/// refused and the data read of the *same bytes* is not.
///
/// The second half is the load-bearing one. Checking `EXEC` on the read path
/// is one line away from checking it on every read, which would break every
/// board in the catalogue at once, so the assertion that a plain load still
/// works is what distinguishes "enforced" from "broken".
#[test]
fn a_fetch_from_a_mapping_that_forbids_execution_is_refused_and_a_load_is_not() {
    let (store, region) = ram("ram", 0x100);
    store.write_u8(0x10, 0x5a).unwrap();
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map_with_perms(region, 0, Perms::RW)
        .unwrap();

    let fetch = MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH);
    assert_eq!(
        space.read(0x10, Width::U8, fetch),
        Err(BusError::Protected),
        "rw- does not permit execution, and a refusal is a bus fault — not a \
         silent 0xff and not a panic"
    );
    assert_eq!(
        space.read(0x10, Width::U8, MemAttrs::DEFAULT),
        Ok(0x5a),
        "and the same bytes are still readable as data"
    );
    assert!(
        space
            .write(0x10, Width::U8, 0xaa, MemAttrs::DEFAULT)
            .is_ok(),
        "and still writable: only the fetch changed"
    );

    // A debugger disassembling the range still gets the bytes, even if it says
    // it is looking at instructions (`ROADMAP.md` §15, invariant 5).
    assert_eq!(
        space.read(0x10, Width::U8, MemAttrs::DEBUG),
        Ok(0xaa),
        "a debug read is a data read"
    );
    assert_eq!(
        space.read(
            0x10,
            Width::U8,
            MemAttrs::DEBUG.with_purpose(AccessPurpose::FETCH)
        ),
        Ok(0xaa),
        "and stays one even when it is a disassembler asking"
    );
}

#[test]
fn an_execute_only_mapping_answers_a_fetch_and_refuses_a_load() {
    // AArch64 permits `--x` at EL0 and `mprotect(PROT_EXEC)` asks for exactly
    // it, so a fetch is checked for `EXEC` *instead of* `READ` rather than for
    // `RX`. Getting this wrong is invisible on a text segment, which is `RX`
    // either way, and breaks the one mapping the distinction exists for.
    let (store, region) = ram("text", 0x100);
    store.write_u8(0, 0x77).unwrap();
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map_with_perms(region, 0, Perms::EXEC)
        .unwrap();

    assert_eq!(
        space.read(
            0,
            Width::U8,
            MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH)
        ),
        Ok(0x77)
    );
    assert_eq!(
        space.read(0, Width::U8, MemAttrs::DEFAULT),
        Err(BusError::Protected),
        "and a load of an execute-only mapping is the one that faults"
    );
}

#[test]
fn a_text_segment_permits_both_and_a_fetch_costs_it_nothing() {
    // `Perms::RX` contains `EXEC`, so the ordinary shape — every ROM and every
    // loaded text segment — is unaffected by the distinction existing.
    let rom_store = Arc::new(RomStore::new(vec![0xea; 0x100]));
    let space = AddressSpace::new("mem", 16);
    space
        .topology()
        .map_with_perms(
            Region::rom("bios", rom_store, RomWrite::Ignore),
            0,
            Perms::RX,
        )
        .unwrap();

    for attrs in [
        MemAttrs::DEFAULT,
        MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH),
        MemAttrs::DEBUG,
    ] {
        assert_eq!(space.read(0, Width::U8, attrs), Ok(0xea), "{attrs:?}");
    }
}

#[test]
fn the_default_attributes_are_a_data_access() {
    // A master that has never heard of `AccessPurpose` reads exactly as it
    // did before the field existed — which is the whole reason `DATA` is zero.
    assert_eq!(MemAttrs::DEFAULT.purpose, AccessPurpose::DATA);
    assert_eq!(MemAttrs::default().purpose, AccessPurpose::DATA);
    assert_eq!(MemAttrs::DEBUG.purpose, AccessPurpose::DATA);
    assert!(!MemAttrs::DEFAULT.is_fetch());
    assert_eq!(MemAttrs::DEFAULT.read_perm(), Perms::READ);
    assert_eq!(
        MemAttrs::DEFAULT
            .with_purpose(AccessPurpose::FETCH)
            .read_perm(),
        Perms::EXEC
    );
    assert_eq!(
        MemAttrs::DEBUG
            .with_purpose(AccessPurpose::FETCH)
            .read_perm(),
        Perms::READ,
        "debug outranks purpose on the read path"
    );
}

#[test]
fn nothing_changes_for_a_machine_that_never_mentions_permission() {
    // The direction-resolving flattener has to be invisible when every mapping
    // permits everything, which is every machine in the catalog.
    let (_store, region) = ram("ram", 0x100);
    let space = AddressSpace::new("mem", 16);
    space.topology().map(region, 0).unwrap();
    let view = space.view();
    let entry = view.flat_view().entry(0).unwrap();
    assert!(entry.write_to().is_none());
    assert!(entry.is_direct_ram());
}

#[test]
fn reprotect_changes_the_terms_and_bumps_the_generation() {
    let (_store, region) = ram("ram", 0x100);
    let space = AddressSpace::new("mem", 16);
    let id = space.topology().map(region, 0).unwrap();
    let before = space.generation();
    space.write(0, Width::U8, 1, MemAttrs::DEFAULT).unwrap();

    space.topology().reprotect(id, Perms::READ).unwrap();
    assert_eq!(
        space.write(0, Width::U8, 2, MemAttrs::DEFAULT),
        Err(BusError::Protected)
    );
    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT), Ok(1));
    assert!(
        space.generation() > before,
        "a permission change invalidates every cache that recorded the old terms"
    );
    assert_eq!(space.topology().perms_of(id), Some(Perms::READ));
}

#[test]
fn replace_keeps_a_mappings_identity_and_its_place_in_the_overlap_order() {
    // What a copy-on-write break does: same address, same priority, a private
    // store behind it. `unmap` + `map` would move it to the back of the
    // tie-breaking order, which is guest-visible.
    let (shared, low) = ram("shared", 0x100);
    let (over, high) = ram("over", 0x100);
    let (private, replacement) = ram("private", 0x100);
    shared.write_u8(0, 0x11).unwrap();
    over.write_u8(0, 0x33).unwrap();
    private.write_u8(0, 0x22).unwrap();

    let space = AddressSpace::new("mem", 16);
    let id = {
        let mut topo = space.topology();
        let id = topo.map(low, 0).unwrap();
        // Mapped later, so it wins the tie and hides `low` entirely...
        topo.map(high, 0).unwrap();
        id
    };
    assert_eq!(space.read(0, Width::U8, MemAttrs::DEFAULT), Ok(0x33));

    space
        .topology()
        .replace(id, Mapping::new(Arc::new(replacement), 0))
        .unwrap();
    assert_eq!(
        space.read(0, Width::U8, MemAttrs::DEFAULT),
        Ok(0x33),
        "...and still does, because the replacement kept the loser's place"
    );
}

#[test]
fn a_batch_of_mappings_costs_one_flatten_and_one_generation() {
    // The reason realizing an incompletely decoded board stopped being
    // quadratic. Not a timing assertion — the generation counter is the
    // observable that says how many rebuilds happened.
    let space = AddressSpace::new("mem", 16);
    let before = space.generation();
    {
        let mut topo = space.topology();
        for i in 0..64u64 {
            let (_s, region) = ram("page", 0x100);
            topo.map(region, i * 0x100).unwrap();
        }
    }
    assert_eq!(
        space.generation(),
        before + 1,
        "64 mappings, one flatten, one invalidation"
    );
    assert_eq!(space.view().flat_view().len(), 64);
    assert!(space.read(0x1000, Width::U8, MemAttrs::DEFAULT).is_ok());
}

#[test]
fn a_view_taken_after_the_guard_closes_sees_every_mapping_of_the_batch() {
    // The deferred flatten must never be observable: the guard excludes every
    // reader and performs it before releasing.
    let space = AddressSpace::new("mem", 16);
    {
        let mut topo = space.topology();
        let (_s, region) = ram("a", 0x100);
        topo.map(region, 0).unwrap();
        // Reading derived state through the open guard catches it up first.
        assert_eq!(topo.flat_view().len(), 1);
        let (_s2, region2) = ram("b", 0x100);
        topo.map(region2, 0x100).unwrap();
        assert_eq!(topo.flat_view().len(), 2);
    }
    assert_eq!(space.view().flat_view().len(), 2);
}

#[test]
fn a_region_too_deep_to_flatten_is_refused_when_it_is_mapped() {
    // The flatten happens where no caller is left to hear an error, so the one
    // thing that can make it fail is checked eagerly, in constant time.
    let (_store, leaf) = ram("leaf", 0x10);
    let mut region: RegionRef = Arc::new(leaf);
    for i in 0..80 {
        region = Arc::new(Region::alias(alloc::format!("w{i}"), region, 0, 0x10).unwrap());
    }
    let space = AddressSpace::new("mem", 16);
    let err = space.topology().map(region, 0).unwrap_err();
    assert!(
        alloc::format!("{err}").contains("nests"),
        "{err} should name the nesting"
    );
    assert!(
        space.view().flat_view().is_empty(),
        "and the space is left as it was, not half-changed"
    );
}

// ---------------------------------------------------------------------------
// host-page alignment
// ---------------------------------------------------------------------------

#[test]
fn a_backing_store_is_host_page_aligned() {
    // The property a hypervisor's memory-slot call requires of a host address,
    // and the reason a board's declared `ram` can be one at all (`ROADMAP.md`
    // phase 7). Several sizes, including ones smaller than a page and ones
    // that are not a multiple of it, because the global allocator's own
    // alignment for these element types is 1 and the padding is what buys it.
    for len in [1u64, 7, 0x800, HOST_PAGE, HOST_PAGE + 1, 3 * HOST_PAGE - 3] {
        let ram = RamStore::new(len);
        assert_eq!(
            ram.host_addr() % HOST_PAGE,
            0,
            "a {len}-byte RamStore is not page aligned"
        );
        assert_eq!(ram.len(), len, "and its length is what was asked for");

        let rom = RomStore::zeroed(len);
        assert_eq!(rom.host_addr() % HOST_PAGE, 0);
        assert_eq!(rom.len(), len);
    }
}

#[test]
fn alignment_does_not_move_a_single_byte_of_the_store() {
    // The regression this guards: the slack sits *before* byte zero, so an
    // off-by-one in the base index would shift every access — and every state
    // hash — by one byte, silently.
    let ram = RamStore::new(0x30);
    for i in 0..0x30u64 {
        ram.write_u8(i, (i as u8) ^ 0x5a).expect("in range");
    }
    for i in 0..0x30u64 {
        assert_eq!(ram.read_u8(i).expect("in range"), (i as u8) ^ 0x5a);
    }
    // And one past the end is still a fault rather than a read of the slack.
    assert_eq!(ram.read_u8(0x30), Err(BusError::BadAccess));
    assert_eq!(ram.write_u8(0x30, 1), Err(BusError::BadAccess));

    let rom = RomStore::new(alloc::vec![0u8, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(rom.as_bytes(), &[0u8, 1, 2, 3, 4, 5, 6, 7]);
    let mut buf = [0u8; 3];
    rom.read_at(5, &mut buf).expect("in range");
    assert_eq!(buf, [5, 6, 7]);
    assert_eq!(rom.read_at(6, &mut buf), Err(BusError::BadAccess));
}

#[test]
fn a_zero_length_store_allocates_no_slack() {
    // A store with no bytes has no address worth aligning, and reserving a
    // whole page to say so would be worse than admitting it.
    let ram = RamStore::new(0);
    assert!(ram.is_empty());
    assert_eq!(ram.len(), 0);
    assert_eq!(ram.read_u8(0), Err(BusError::BadAccess));

    let rom = RomStore::zeroed(0);
    assert!(rom.is_empty());
    assert!(rom.as_bytes().is_empty());
}

/// A directed entry's *write* takes its byte order from the write side.
///
/// The read side and the write side are two different windows onto two
/// different chips, and nothing says they agree about byte order — the whole
/// point of the shape is that they are separate decodes. Every other property
/// of a directed write already comes from the write leaf: its permissions, its
/// width constraints, its offset, its run length. Byte order used to be the one
/// exception, because [`FlatEntry::write_value`] reached for
/// [`FlatEntry::endian`], which answers for the read side.
#[test]
fn a_directed_writes_byte_order_is_the_write_sides_and_not_the_reads() {
    let rom_store = Arc::new(RomStore::new(vec![0; 0x100]));
    // The read side is a big-endian aperture; the write side is little-endian.
    let rom = Region::rom("be-bank", rom_store, RomWrite::Ignore).with_endian(Endian::Big);
    let (ram_store, ram_region) = ram("le-cart-ram", 0x100);

    let space = AddressSpace::new("mem", 16);
    {
        let mut topo = space.topology();
        topo.map_with_perms(rom, 0x8000, Perms::READ).unwrap();
        topo.map_with(
            Mapping::new(Arc::new(ram_region), 0x8000)
                .with_priority(1)
                .with_perms(Perms::WRITE),
        )
        .unwrap();
    }

    let view = space.view();
    let entry = view
        .flat_view()
        .entry(view.locate(0x8000).unwrap())
        .unwrap();
    assert!(entry.write_to().is_some(), "the shape under test");
    assert_eq!(entry.endian(), Endian::Big, "the read side is big-endian");
    assert_eq!(
        entry.write_endian(),
        Endian::Little,
        "and the write side is not"
    );
    drop(view);

    // The whole access lands in one entry, so this takes the value-typed fast
    // path.
    space
        .write(0x8000, Width::U32, 0x1122_3344, MemAttrs::DEFAULT)
        .unwrap();
    let mut wire = [0u8; 4];
    ram_store.read_at(0, &mut wire).unwrap();
    assert_eq!(
        wire,
        [0x44, 0x33, 0x22, 0x11],
        "little-endian, because that is what the RAM the write reached says"
    );

    // The same value through `write_bytes`, which is a byte path: the caller
    // supplies the order, and these bytes are already in the write side's.
    ram_store.write_at(0, &[0; 4]).unwrap();
    space
        .write_bytes(0x8000, &[0x44, 0x33, 0x22, 0x11], MemAttrs::DEFAULT)
        .unwrap();
    ram_store.read_at(0, &mut wire).unwrap();
    assert_eq!(wire, [0x44, 0x33, 0x22, 0x11]);
}

/// The same rule on the **straddling** path, which is a different line of code.
///
/// `SpaceView::write`'s fast path handles an access that lands in one entry;
/// anything crossing an entry boundary falls through to a general path that
/// materialises the bytes itself and hands them to `write_span`. That
/// materialisation used `endian_at`, which answers for the *read* side, so a
/// directed pair whose two chips disagreed laid a straddling write out in the
/// wrong order while the fast path next to it got it right.
///
/// Four bytes at `0x8000` with a two-byte directed pair there and RAM after it:
/// a little-endian write side must put `0x11223344` down as `44 33` in the pair
/// and `22 11` in the RAM behind it.
#[test]
fn a_straddling_writes_byte_order_is_also_the_write_sides() {
    let rom_store = Arc::new(RomStore::new(vec![0; 2]));
    let rom = Region::rom("be-bank", rom_store, RomWrite::Ignore).with_endian(Endian::Big);
    let (pair_store, pair_region) = ram("le-write-side", 2);
    let (tail_store, tail_region) = ram("tail", 2);

    let space = AddressSpace::new("mem", 16);
    {
        let mut topo = space.topology();
        topo.map_with_perms(rom, 0x8000, Perms::READ).unwrap();
        topo.map_with(
            Mapping::new(Arc::new(pair_region), 0x8000)
                .with_priority(1)
                .with_perms(Perms::WRITE),
        )
        .unwrap();
        topo.map(Arc::new(tail_region), 0x8002).unwrap();
    }

    let view = space.view();
    let entry = view
        .flat_view()
        .entry(view.locate(0x8000).unwrap())
        .unwrap();
    assert!(entry.write_to().is_some(), "the shape under test");
    assert_eq!(entry.endian(), Endian::Big);
    assert_eq!(entry.write_endian(), Endian::Little);

    view.write(0x8000, Width::U32, 0x1122_3344, MemAttrs::DEFAULT)
        .expect("the write lands across the boundary");

    let mut got = [0u8; 2];
    pair_store.read_at(0, &mut got).unwrap();
    assert_eq!(
        got,
        [0x44, 0x33],
        "the write side is little-endian, so the low bytes go first"
    );
    tail_store.read_at(0, &mut got).unwrap();
    assert_eq!(got, [0x22, 0x11], "and the rest continues in that order");
}

/// The flattener has two winners and no third, and this is what that costs the
/// one shape that would want one.
///
/// `flat`'s module header has the argument and the measurement; this is the
/// assertion, because a limitation nothing pins is a limitation that changes by
/// accident. An execute-only mapping under a higher-priority readable one loses
/// the fetch to the readable one, and the readable one refuses it.
///
/// The second half is the part that makes the first half a decision rather than
/// a defect: falling through to the mapping underneath is *not* the right
/// answer either. A PCI memory BAR decodes with [`Perms::RW`] at a priority
/// above RAM, and a guest that lands one on RAM must not have its fetches
/// silently served by the RAM the BAR is covering.
#[test]
fn an_execute_only_mapping_under_a_readable_one_loses_the_fetch_and_does_not_fall_through() {
    let (under, under_region) = ram("execute-only", 0x100);
    let (over, over_region) = ram("readable", 0x100);
    under.write_u8(0, 0x5a).unwrap();
    over.write_u8(0, 0xaa).unwrap();

    let space = AddressSpace::new("mem", 16);
    {
        let mut topo = space.topology();
        topo.map_with_perms(under_region, 0, Perms::EXEC).unwrap();
        topo.map_with(
            Mapping::new(Arc::new(over_region), 0)
                .with_priority(1)
                .with_perms(Perms::RW),
        )
        .unwrap();
    }

    let fetch = MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH);
    assert_eq!(
        space.read(0, Width::U8, MemAttrs::DEFAULT),
        Ok(0xaa),
        "the read winner is the higher-priority readable mapping"
    );
    assert_eq!(
        space.read(0, Width::U8, fetch),
        Err(BusError::Protected),
        "and it answers the fetch too, which it cannot permit — in particular \
         the fetch does not fall through to the `0x5a` below, because a decode \
         a fetch resolves differently from a read is not a bus any board in \
         this crate has"
    );

    // One entry, one read destination. Nothing was added beside `write_to`.
    let view = space.view();
    let entry = view.flat_view().entry(view.locate(0).unwrap()).unwrap();
    assert!(entry.write_to().is_none());
    assert!(matches!(entry.kind(), EntryKind::Single(_)));
}

// ---------------------------------------------------------------------------
// A reservation taken inside a store's own transfer
// ---------------------------------------------------------------------------

/// A device that stands in for **another core taking a reservation while this
/// store is in flight**.
///
/// The window `SpaceView::write_span` closes cannot be reached from one
/// thread by luck and cannot be reached reliably from two, because it is a
/// handful of host instructions wide. So it is reached on purpose: this sits
/// at the head of the span a burst covers, and its `write` handler claims the
/// granule that the *rest* of that same burst is about to overwrite. Every
/// ordering the race needs is then fixed by construction — the claim is after
/// the store told the monitor and before the store wrote the bytes — and the
/// question the test asks is the architectural one:
///
/// > once this store has completed, may that reservation still stand?
///
/// It may not. DDI 0487 B2.9.2: "Any successful write to the marked block by
/// any other observer in the shareability domain of the memory location is
/// guaranteed to clear the marking." RISC-V Unprivileged ISA, `zalrsc`: "The
/// `sc` must fail if a store to the reservation set from another hart can be
/// observed to occur between the `lr` and the `sc`."
#[derive(Debug)]
struct Sibling {
    /// Filled in once the mapping exists; `Weak` so the region does not keep
    /// the space alive.
    link: sync::Mutex<Option<(Weak<AddressSpace>, MonitorId)>>,
    /// The guest-physical granule base the stand-in core claims.
    granule: u64,
    /// How many bursts have reached it.
    hits: AtomicU64,
}

impl Sibling {
    fn new(granule: u64) -> Sibling {
        Sibling {
            link: sync::Mutex::new(None),
            granule,
            hits: AtomicU64::new(0),
        }
    }

    fn attach(&self, space: &Arc<AddressSpace>, id: MonitorId) {
        *self.link.lock() = Some((Arc::downgrade(space), id));
    }
}

impl MemOps for Sibling {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], attrs: MemAttrs) -> MemResult {
        // A debug write must not make the machine do anything, this included.
        if attrs.debug {
            return Ok(());
        }
        // Copied out before anything outward happens, per the re-entrancy
        // contract — `Bar` above has the long form of why.
        let link = self.link.lock().clone();
        if let Some((space, id)) = link
            && let Some(space) = space.upgrade()
        {
            space.monitor().reserve(id, self.granule);
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
}

/// Head region: the stand-in core. Tail region: the RAM whose first granule it
/// claims. One burst across both is one store whose transfer contains a
/// sibling's `LR`.
fn sibling_machine(ram_len: u64, granule: u64) -> (Arc<AddressSpace>, Arc<Sibling>, MonitorId) {
    const HEAD: u64 = 0x100;
    let space = Arc::new(AddressSpace::new("race", 32));
    let sibling = Arc::new(Sibling::new(granule));
    let (_store, ram_region) = ram("ram", ram_len);
    {
        let mut topo = space.topology();
        topo.map(Region::io("sibling", HEAD, sibling.clone()), 0)
            .unwrap();
        topo.map(ram_region, HEAD).unwrap();
    }
    // The RAM store is dropped here on purpose: the region holds it.
    let id = space.monitor().register(3).expect("a free slot");
    sibling.attach(&space, id);
    (space, sibling, id)
}

#[test]
fn a_reservation_taken_inside_a_store_does_not_survive_it() {
    let (space, sibling, id) = sibling_machine(0x1000, 0x100);
    let buf = vec![0xa5u8; 0x1100];

    space.write_bytes(0, &buf, MemAttrs::DEFAULT).unwrap();

    assert_eq!(sibling.hits.load(Ordering::Relaxed), 1, "the hook ran");
    assert!(
        !space.monitor().holds(id),
        "the burst overwrote the granule after the reservation was claimed, so \
         the reservation is not allowed to stand — a store-conditional against \
         it would commit a value read before this store landed"
    );
    assert_eq!(space.monitor().outstanding(), 0);
}

#[test]
fn a_reservation_taken_inside_a_store_that_then_faults_does_not_survive_it() {
    // Same burst, run off the end of the mapping. The bytes that landed before
    // the fault include the granule, so the same rule applies — and this is
    // the path that would be missed by clearing only on the way out of a
    // transfer that succeeded.
    let (space, sibling, id) = sibling_machine(0x1000, 0x100);
    let buf = vec![0xa5u8; 0x1800];

    assert!(space.write_bytes(0, &buf, MemAttrs::DEFAULT).is_err());

    assert_eq!(sibling.hits.load(Ordering::Relaxed), 1, "the hook ran");
    assert!(!space.monitor().holds(id), "a partial store still stores");
}

#[test]
fn a_store_that_faults_before_it_transfers_still_breaks_a_reservation() {
    // The other half of the trade, and the reason the monitor is told on the
    // way *in* as well: this store writes nothing at all, and the reservation
    // is dropped anyway. Both architectures permit that — DDI 0487 B2.9.5,
    // "The Exclusives monitor can be cleared at any time without an
    // application-related cause"; RISC-V's `sc` "may fail ... occasionally for
    // any reason" — and neither requires it, so it is a choice, made because a
    // store that faults halfway is indistinguishable from here.
    let (space, _sibling, id) = sibling_machine(0x1000, 0x100);
    // Nothing is mapped at 0x2000, so this store writes no byte anywhere.
    space.monitor().reserve(id, 0x2000);
    assert!(space.monitor().holds(id));

    assert!(
        space
            .write(0x2000, Width::U32, 0xdead_beef, MemAttrs::DEFAULT)
            .is_err()
    );
    assert!(!space.monitor().holds(id));
}

#[test]
fn a_debug_store_breaks_nothing_on_either_side_of_its_transfer() {
    // `MemAttrs::debug` promises no side effects and a dropped reservation is
    // one, so neither call may happen — including the one after the bytes.
    let (space, sibling, id) = sibling_machine(0x1000, 0x100);
    space.monitor().reserve(id, 0x100);
    assert!(space.monitor().holds(id));

    let buf = vec![0x5au8; 0x1100];
    space.write_bytes(0, &buf, MemAttrs::DEBUG).unwrap();

    assert_eq!(sibling.hits.load(Ordering::Relaxed), 0);
    assert!(space.monitor().holds(id), "a debugger is not an observer");
    // And the value form of the same access, which has its own fast path.
    space
        .write(0x100, Width::U32, 0x1234_5678, MemAttrs::DEBUG)
        .unwrap();
    assert!(space.monitor().holds(id));
}

#[test]
fn a_store_that_misses_the_granule_leaves_it_alone_both_times() {
    // The eventuality guarantee is what stops this being implemented by
    // clearing everything on every store, and telling the monitor twice must
    // not widen what one store breaks.
    let (space, _sibling, id) = sibling_machine(0x1000, 0x100);
    space.monitor().reserve(id, 0x800);

    let buf = vec![0u8; 0x400];
    space.write_bytes(0x200, &buf, MemAttrs::DEFAULT).unwrap();
    assert!(space.monitor().holds(id), "0x200..0x600 misses 0x800");
    space.write_bytes(0x808, &buf, MemAttrs::DEFAULT).unwrap();
    assert!(space.monitor().holds(id), "0x808 is the next granule up");
    space
        .write(0x804, Width::U32, 0, MemAttrs::DEFAULT)
        .unwrap();
    assert!(!space.monitor().holds(id), "0x804 is inside it");
}

#[test]
fn the_value_fast_path_closes_the_same_window() {
    // `SpaceView::write` does not go through `write_span` when the whole
    // access lands in one entry, which is every ordinary guest store — so it
    // carries its own copy of the rule and needs its own evidence. The
    // stand-in core claims the granule this store is *in*, from inside the
    // handler the store is calling.
    let (space, sibling, id) = sibling_machine(0x1000, 0);

    space
        .write(0, Width::U32, 0xdead_beef, MemAttrs::DEFAULT)
        .unwrap();

    assert_eq!(sibling.hits.load(Ordering::Relaxed), 1, "the hook ran");
    assert!(
        !space.monitor().holds(id),
        "the store wrote the granule after the reservation was claimed"
    );
}

// ---------------------------------------------------------------------------
// The residual, reached on purpose
// ---------------------------------------------------------------------------

/// A device that stands in for **another core consulting the monitor while
/// this store is still in flight** — the `SC` half, where [`Sibling`] is the
/// `LR` half.
///
/// It records the answer rather than asserting it, because the answer is the
/// thing under test.
#[derive(Debug)]
struct LateObserver {
    /// Filled in once the mapping exists; `Weak` so the region does not keep
    /// the space alive.
    link: sync::Mutex<Option<(Weak<AddressSpace>, MonitorId)>>,
    /// Whether the reservation still stood the last time this was written.
    stood: AtomicU64,
    /// How many bursts have reached it.
    hits: AtomicU64,
}

impl LateObserver {
    fn new() -> LateObserver {
        LateObserver {
            link: sync::Mutex::new(None),
            stood: AtomicU64::new(0),
            hits: AtomicU64::new(0),
        }
    }

    fn attach(&self, space: &Arc<AddressSpace>, id: MonitorId) {
        *self.link.lock() = Some((Arc::downgrade(space), id));
    }
}

impl MemOps for LateObserver {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], attrs: MemAttrs) -> MemResult {
        // A debug write must not make the machine do anything, this included.
        if attrs.debug {
            return Ok(());
        }
        // Copied out before anything outward happens, per the re-entrancy
        // contract.
        let link = self.link.lock().clone();
        if let Some((space, id)) = link
            && let Some(space) = space.upgrade()
        {
            self.stood
                .store(u64::from(space.monitor().holds(id)), Ordering::Relaxed);
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
}

#[test]
fn a_store_conditional_inside_a_burst_can_still_see_a_written_granule() {
    // **This test asserts a residual, not a guarantee**, and it is the only
    // one in the file that does. `docs/techniques/memory-models.md`, "Not kept:
    // a plain store against another master's atomic", is the authoritative
    // account: a plain store takes no lock and asks no question, so its bytes
    // and the `note_store` that follows them are two events, and an `SC` that
    // consults the monitor between them commits against a granule that has
    // just been written.
    //
    // Racing for that window is hopeless — for a value store it is a couple of
    // nanoseconds wide — so it is fixed by construction instead, in the same
    // way `Sibling` fixes the window that *is* closed. One burst crosses three
    // regions: a stand-in core that claims a granule in the RAM behind it
    // (after the leading `note_store`, so the claim survives it), the RAM
    // itself (whose bytes overwrite that granule), and a second stand-in that
    // asks whether the reservation still stands — which is what an `SC` on
    // another host thread would be doing at that instant, and it is before the
    // trailing `note_store` has run.
    //
    // If this ever starts failing, the residual is closed: delete the test and
    // the ledger entry it names, do not weaken the assertion.
    const HEAD: u64 = 0x100;
    const RAM: u64 = 0x1000;
    let space = Arc::new(AddressSpace::new("residual", 32));
    let sibling = Arc::new(Sibling::new(HEAD));
    let observer = Arc::new(LateObserver::new());
    let (_store, ram_region) = ram("ram", RAM);
    {
        let mut topo = space.topology();
        topo.map(Region::io("sibling", HEAD, sibling.clone()), 0)
            .unwrap();
        topo.map(ram_region, HEAD).unwrap();
        topo.map(Region::io("observer", 0x100, observer.clone()), HEAD + RAM)
            .unwrap();
    }
    // The RAM store is dropped here on purpose: the region holds it.
    let id = space.monitor().register(3).expect("a free slot");
    sibling.attach(&space, id);
    observer.attach(&space, id);

    let buf = vec![0xa5u8; (HEAD + RAM + 0x100) as usize];
    space.write_bytes(0, &buf, MemAttrs::DEFAULT).unwrap();

    assert_eq!(sibling.hits.load(Ordering::Relaxed), 1, "the `LR` hook ran");
    assert_eq!(
        observer.hits.load(Ordering::Relaxed),
        1,
        "the `SC` hook ran"
    );
    assert_eq!(
        observer.stood.load(Ordering::Relaxed),
        1,
        "the reservation still stood when the store-conditional consulted it, \
         after this same store had already written the granule — the residual"
    );
    // And it is gone by the time the store returns, which is the half that is
    // closed and the reason the window is the tail of a transfer rather than
    // the whole of a machine's execution.
    assert!(!space.monitor().holds(id));
}

#[test]
fn a_debug_burst_reaches_no_hook_on_either_side() {
    // The `MemAttrs::debug` promise has to survive the pair of hooks above as
    // well: a debugger's burst may not claim, break, or even *observe* through
    // a device handler, because the handler is what would have side effects.
    const HEAD: u64 = 0x100;
    const RAM: u64 = 0x1000;
    let space = Arc::new(AddressSpace::new("residual", 32));
    let sibling = Arc::new(Sibling::new(HEAD));
    let observer = Arc::new(LateObserver::new());
    let (_store, ram_region) = ram("ram", RAM);
    {
        let mut topo = space.topology();
        topo.map(Region::io("sibling", HEAD, sibling.clone()), 0)
            .unwrap();
        topo.map(ram_region, HEAD).unwrap();
        topo.map(Region::io("observer", 0x100, observer.clone()), HEAD + RAM)
            .unwrap();
    }
    let id = space.monitor().register(3).expect("a free slot");
    sibling.attach(&space, id);
    observer.attach(&space, id);
    space.monitor().reserve(id, HEAD);

    let buf = vec![0xa5u8; (HEAD + RAM + 0x100) as usize];
    space.write_bytes(0, &buf, MemAttrs::DEBUG).unwrap();

    assert_eq!(sibling.hits.load(Ordering::Relaxed), 0);
    assert_eq!(observer.hits.load(Ordering::Relaxed), 0);
    assert!(space.monitor().holds(id), "a debugger is not an observer");
}

/// A length this host cannot back is an error, from the constructor itself.
///
/// `RamStore` had only the infallible form, whose `n + pad` overflowed `usize`
/// for a length near the top of the address space and whose allocation aborted
/// the process for one the allocator refuses: `rsemu run pc-at -p
/// hd0size=1024G` died with `memory allocation of 1099511631871 bytes failed`.
/// Each caller that took a size from a user had to probe for itself, and most
/// did not.
#[test]
fn a_store_the_host_cannot_back_is_an_error_not_an_abort() {
    use crate::core::error::Error;
    // Every one of these is a number a property can carry. The first two do
    // not fit `usize` once the alignment slack is added; the third fits and is
    // refused by the allocator (it is past `isize::MAX`, which no allocation
    // may exceed).
    for len in [u64::MAX, u64::MAX - 4094, (isize::MAX as u64) + 1] {
        match RamStore::try_new(len) {
            Err(Error::Property(message)) => {
                assert!(
                    message.contains(&alloc::format!("{len}")),
                    "the refusal names the length: {message}"
                );
            }
            other => panic!("{len:#x}: expected a refusal, got {other:?}"),
        }
    }
    // And the ordinary case is unchanged: zeroed, aligned, the length asked,
    // nothing dirty.
    let ram = RamStore::try_new(0x3000).expect("three pages");
    assert_eq!(ram.len(), 0x3000);
    assert_eq!(ram.host_addr() % HOST_PAGE, 0);
    let mut buf = vec![0xffu8; 0x3000];
    ram.read_at(0, &mut buf).expect("in range");
    assert!(buf.iter().all(|&b| b == 0));
    assert_eq!(ram.dirty_page_count(), 0);
}

/// A fill leaves the same bytes and the same dirty bits whether or not the
/// store already held the value — the skip is a cost, never a result.
#[test]
fn a_fill_that_changes_nothing_still_fills_and_still_dirties() {
    let ram = RamStore::new(0x5000);
    // Fresh, so every byte is already zero: nothing is stored, and the pages
    // are dirty all the same, as a snapshot taken after a reset expects.
    ram.fill(0, 0x5000, 0).expect("in range");
    assert_eq!(ram.dirty_page_count(), 5);
    ram.clear_dirty();

    // One byte in the middle of a page, and a fill that straddles pages at
    // both ends without being aligned to either.
    ram.write_u8(0x2345, 0x99).expect("in range");
    ram.write_u8(0x0fff, 0x11).expect("in range");
    ram.write_u8(0x4001, 0x22).expect("in range");
    ram.clear_dirty();
    ram.fill(0x1001, 0x2fff, 0).expect("in range");
    assert_eq!(
        ram.read_u8(0x2345),
        Ok(0),
        "the odd byte out is overwritten"
    );
    assert_eq!(ram.read_u8(0x0fff), Ok(0x11), "below the fill");
    assert_eq!(ram.read_u8(0x4001), Ok(0x22), "above the fill");
    let mut pages = Vec::new();
    ram.for_each_dirty_page(|p| pages.push(p));
    assert_eq!(
        pages,
        [1, 2, 3],
        "every page the fill covers, changed or not"
    );

    // And a value that is not there is written everywhere.
    ram.fill(0x1001, 0x2fff, 0xa5).expect("in range");
    let mut buf = vec![0u8; 0x2fff];
    ram.read_at(0x1001, &mut buf).expect("in range");
    assert!(buf.iter().all(|&b| b == 0xa5));
    assert_eq!(ram.read_u8(0x1000), Ok(0));
    assert_eq!(ram.read_u8(0x4000), Ok(0));
}

// ---------------------------------------------------------------------------
// The bucket index under `FlatView::find`
// ---------------------------------------------------------------------------

/// What `FlatView::find` was before it had an index: a binary search over the
/// whole list. The oracle the index is held to.
fn find_plain(view: &FlatView, addr: u64) -> Option<usize> {
    let entries = view.entries();
    let i = entries.partition_point(|e| e.start() <= addr);
    let e = entries.get(i.checked_sub(1)?)?;
    (addr < e.end()).then_some(i - 1)
}

/// Every address worth asking a view about: both sides of every entry edge,
/// both sides of a spread of power-of-two boundaries (wherever the buckets
/// happen to fall), and a pseudo-random scatter.
fn probe_addresses(view: &FlatView, bits: u32) -> Vec<u64> {
    let top = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut out = vec![0, 1, top, top - 1, top / 2];
    for e in view.entries() {
        for a in [e.start(), e.end() - 1, e.start() + e.len() / 2] {
            out.extend([a.wrapping_sub(1), a, a.wrapping_add(1)]);
        }
    }
    for shift in 0..bits {
        for k in [1u64, 2, 3, 5, 7, 255, 4095] {
            let a = k.wrapping_shl(shift);
            out.extend([a.wrapping_sub(1), a, a.wrapping_add(1)]);
        }
    }
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..20_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push(x);
        // Biased towards where the entries are, or a sparse 64-bit map is
        // probed almost entirely in its holes.
        if let Some(e) = view.entry((x % view.len().max(1) as u64) as usize) {
            out.push(e.start() + (x >> 20) % e.len());
        }
    }
    out.retain(|a| *a <= top);
    out
}

fn assert_index_agrees(space: &AddressSpace) {
    let view = space.view();
    let flat = view.flat_view();
    for a in probe_addresses(flat, space.bits()) {
        assert_eq!(
            flat.find(a),
            find_plain(flat, a),
            "{}: find({a:#x}) disagrees with the plain search over {} entries",
            space.name(),
            flat.len()
        );
    }
}

#[test]
fn the_bucket_index_finds_what_a_plain_search_finds() {
    // Nothing mapped at all.
    assert_index_agrees(&AddressSpace::new("empty", 16));

    // A page at the very top of a 64-bit space: the inclusive arithmetic.
    let top = AddressSpace::new("top", 64);
    top.topology()
        .map(ram("r", 0x1000).1, u64::MAX - 0x1000)
        .unwrap();
    assert_index_agrees(&top);

    // An MCU: big stores alone in their buckets, a peripheral bus where many
    // small apertures share one, and holes between all of them.
    let mcu = AddressSpace::new("mcu", 32);
    {
        let mut t = mcu.topology();
        t.map(ram("flash", 1 << 20).1, 0x0800_0000).unwrap();
        t.map(ram("sram1", 192 << 10).1, 0x2000_0000).unwrap();
        t.map(ram("sram2a", 32 << 10).1, 0x2003_0000).unwrap();
        t.map(ram("sram2b", 32 << 10).1, 0x2003_8000).unwrap();
        for i in 0..40u64 {
            let len = 0x0c + (i * 37) % 0x3f0;
            t.map(ram("periph", len).1, 0x4000_0000 + i * 0x400)
                .unwrap();
        }
        t.map(ram("dbg", 0x54).1, 0xe004_2000).unwrap();
    }
    assert_index_agrees(&mcu);

    // A sixteen-bit bus decoded a few bytes at a time: more entries than the
    // smallest table has buckets, so the bucket count scales, and entries
    // smaller than a bucket, so runs are long.
    let small = AddressSpace::new("io", 16);
    {
        let mut t = small.topology();
        for i in 0..1280u64 {
            t.map(ram("port", 3).1, i * 51).unwrap();
        }
    }
    assert_eq!(small.view().flat_view().len(), 1280);
    assert_index_agrees(&small);

    // Entries scattered over all sixty-four bits, at every scale at once.
    let wide = AddressSpace::new("wide", 64);
    {
        let mut t = wide.topology();
        let mut at = 0u64;
        for i in 0..60u32 {
            let len = 1u64 << (i % 13);
            t.map(ram("r", len).1, at).unwrap();
            at = at.wrapping_add(len).wrapping_add(1u64 << i);
        }
    }
    assert_index_agrees(&wide);

    // And the index follows a retopology: map somewhere new, ask again, unmap
    // it, ask again.
    let id = mcu
        .topology()
        .map(ram("late", 0x100).1, 0x3000_0000)
        .unwrap();
    assert_index_agrees(&mcu);
    assert!(mcu.view().flat_view().find(0x3000_0000).is_some());
    mcu.topology().unmap(id).unwrap();
    assert_index_agrees(&mcu);
    assert_eq!(mcu.view().flat_view().find(0x3000_0000), None);
}

// ---------------------------------------------------------------------------
// The quick path against the general one
// ---------------------------------------------------------------------------

/// A map with one of every shape the quick path has to take or to decline,
/// each `0x40` bytes at a `0x100` stride, and the bases worth probing.
///
/// Built twice by the tests below, identically, so that one copy can be
/// driven through the public accessors and the other through the span loop.
fn quick_zoo() -> (Arc<AddressSpace>, Vec<u64>, RegionRef, Vec<Arc<RamStore>>) {
    // Every RAM in the zoo, in construction order, so that a test can ask
    // each one what it thinks was written.
    let stores = ::core::cell::RefCell::new(Vec::new());
    let filled = |len: u64, salt: u8| -> Arc<RamStore> {
        let store = Arc::new(RamStore::new(len));
        for off in 0..len {
            store
                .write_u8(off, (off as u8).wrapping_mul(13).wrapping_add(salt))
                .unwrap();
        }
        store.clear_dirty();
        stores.borrow_mut().push(Arc::clone(&store));
        store
    };
    let plain = |name: &str, salt: u8| Region::ram(name, filled(0x40, salt));
    let ruled = |name: &str, salt: u8, c: AccessConstraints| {
        Region::ram(name, filled(0x40, salt)).with_constraints(c)
    };
    let rom = |salt: u8| {
        Arc::new(RomStore::from_slice(
            &(0..0x40u8).map(|b| b ^ salt).collect::<Vec<_>>(),
        ))
    };
    let any = AccessConstraints::ANY;

    let space = Arc::new(AddressSpace::new("zoo", 32));
    let window: RegionRef = Arc::new(
        Region::alias(
            "window",
            Region::ram("banked", filled(0x100, 9)),
            0x20,
            0x40,
        )
        .unwrap(),
    );
    {
        let mut t = space.topology();
        // Quick in both directions.
        t.map(plain("le", 1), 0x000).unwrap();
        t.map(ruled("be", 2, any.with_endian(Endian::Big)), 0x100)
            .unwrap();
        // Quick to read; a write is a policy.
        t.map(
            Region::rom("rom-ignore", rom(0x5a), RomWrite::Ignore),
            0x200,
        )
        .unwrap();
        t.map(Region::rom("rom-fault", rom(0xa5), RomWrite::Fault), 0x300)
            .unwrap();
        // Quick for some permissions and refused for the rest.
        t.map_with_perms(plain("r--", 3), 0x400, Perms::READ)
            .unwrap();
        t.map_with_perms(plain("r-x", 4), 0x500, Perms::RX).unwrap();
        // RAM with a rule the access has to be checked against: never quick.
        t.map(ruled("secure", 5, any.with_secure_only(true)), 0x600)
            .unwrap();
        t.map(
            ruled("privileged", 6, any.with_privileged_only(true)),
            0x700,
        )
        .unwrap();
        t.map(
            ruled(
                "words",
                7,
                any.with_widths(Width::U16, Width::U32)
                    .with_natural_alignment(true),
            ),
            0x800,
        )
        .unwrap();
        // An aperture decoded larger than its store: quick, and the store
        // itself refuses the far half.
        t.map(Region::ram("short", filled(0x20, 8)).with_len(0x40), 0x900)
            .unwrap();
        // A flash array: reads on a store, writes on a device.
        t.map(
            Region::container(
                "directed",
                0x40,
                vec![
                    Mapping::new(plain("array", 10), 0).with_perms(Perms::RX),
                    Mapping::new(Region::io("program", 0x40, Arc::new(Scratch::new(0x40))), 0)
                        .with_perms(Perms::WRITE),
                ],
            ),
            0xa00,
        )
        .unwrap();
        // A repeating window, a rebasable one, a device, and a wired-or.
        t.map(
            Region::mirror("mirror", Region::ram("unit", filled(0x10, 11)), 0x40).unwrap(),
            0xb00,
        )
        .unwrap();
        t.map(Arc::clone(&window), 0xc00).unwrap();
        t.map(
            Region::io("device", 0x40, Arc::new(Scratch::new(0x40))),
            0xd00,
        )
        .unwrap();
        t.map(
            Region::container_with(
                "wired-or",
                0x40,
                vec![
                    Mapping::new(plain("or-a", 12), 0),
                    Mapping::new(plain("or-b", 13), 0),
                ],
                CombinePolicy::WiredOr,
            ),
            0xe00,
        )
        .unwrap();
        // 0xf00 is a hole. Then two quick entries of opposite byte order,
        // touching, for the access that straddles them.
        t.map(Region::ram("left", filled(0x10, 14)), 0x1000)
            .unwrap();
        t.map(
            Region::ram("right", filled(0x30, 15)).with_constraints(any.with_endian(Endian::Big)),
            0x1010,
        )
        .unwrap();
        // A PAM-style shadow: a write-only device decoded *over* ordinary RAM.
        // The read side is a leaf that would take a write if asked, and the
        // write belongs to the device.
        t.map(
            Region::container(
                "shadowed",
                0x40,
                vec![
                    Mapping::new(plain("under", 16), 0),
                    Mapping::new(Region::io("shadow", 0x40, Arc::new(Scratch::new(0x40))), 0)
                        .with_perms(Perms::WRITE)
                        .with_priority(1),
                ],
            ),
            0x1100,
        )
        .unwrap();
    }
    let bases = (0..=0x11u64).map(|i| i * 0x100).collect();
    (space, bases, window, stores.into_inner())
}

/// The offsets worth probing inside one `0x40`-byte region: the start, the
/// unaligned, the middle (where `short` runs out of store and `left` meets
/// `right`), and every way of running off the end.
const ZOO_OFFSETS: [u64; 17] = [
    0, 1, 2, 3, 4, 8, 0x0c, 0x0e, 0x0f, 0x10, 0x1c, 0x1e, 0x20, 0x38, 0x3c, 0x3e, 0x3f,
];

fn zoo_attrs() -> [MemAttrs; 7] {
    [
        MemAttrs::DEFAULT,
        MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH),
        MemAttrs::DEBUG,
        MemAttrs::DEBUG.with_purpose(AccessPurpose::FETCH),
        MemAttrs::DEFAULT.with_privileged(true),
        MemAttrs::DEFAULT.with_secure(true).with_exclusive(true),
        MemAttrs::DEFAULT
            .with_secure(true)
            .with_privileged(true)
            .with_requester(RequesterId(7)),
    ]
}

const ZOO_WIDTHS: [Width; 4] = [Width::U8, Width::U16, Width::U32, Width::U64];

/// Every byte of the zoo, read without side effect, errors included.
fn zoo_image(space: &AddressSpace) -> Vec<MemResult<u8>> {
    let view = space.view();
    (0..0x1200u64)
        .map(|a| {
            let mut b = [0u8];
            view.read_bytes(a, &mut b, MemAttrs::DEBUG).map(|()| b[0])
        })
        .collect()
}

/// `read` is the quick path, then one call into the entry, then the span
/// loop; the span loop alone is fully general, so it is the oracle for the
/// other two. The same value **and** the same error, from the space and from
/// a view, for every shape, offset, width and attribute — before and after a
/// rebase, which moves a quick leaf's offset without telling anyone.
#[test]
fn a_quick_load_is_the_load_the_span_loop_makes() {
    let (space, bases, window, _) = quick_zoo();
    let mut answered = 0u32;
    let mut refused = 0u32;
    for pass in 0..2 {
        for &base in &bases {
            for off in ZOO_OFFSETS {
                for width in ZOO_WIDTHS {
                    for attrs in zoo_attrs() {
                        let addr = base + off;
                        let view = space.view();
                        let want = view.access().read_straddling(addr, width, attrs);
                        assert_eq!(
                            view.read(addr, width, attrs),
                            want,
                            "view.read({addr:#x}, {width:?}, {attrs:?}), pass {pass}"
                        );
                        drop(view);
                        assert_eq!(
                            space.read(addr, width, attrs),
                            want,
                            "space.read({addr:#x}, {width:?}, {attrs:?}), pass {pass}"
                        );
                        match want {
                            Ok(_) => answered += 1,
                            Err(_) => refused += 1,
                        }
                    }
                }
            }
        }
        space.rebase(&window, 0x80).unwrap();
    }
    // Not a tautology: the zoo answers and refuses in quantity.
    assert!(answered > 4000, "{answered} answered");
    assert!(refused > 2000, "{refused} refused");
    // And the quick path is really being taken where it should be.
    let view = space.view();
    let entry = |a: u64| view.flat_view().entry(view.locate(a).unwrap()).unwrap();
    let quick = |a: u64| entry(a).quick_load(0, Width::U32, MemAttrs::DEFAULT);
    for a in [
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x900, 0xa00, 0xc00, 0x1100,
    ] {
        assert!(quick(a).is_some(), "{a:#x} should be a quick load");
    }
    for a in [0x600, 0x700, 0x800, 0xb00, 0xd00, 0xe00] {
        assert!(quick(a).is_none(), "{a:#x} must not be a quick load");
    }
    let fetch = MemAttrs::DEFAULT.with_purpose(AccessPurpose::FETCH);
    assert!(entry(0x400).quick_load(0, Width::U16, fetch).is_none());
    assert!(entry(0x500).quick_load(0, Width::U16, fetch).is_some());
    for a in [0x000, 0x100, 0x900, 0xc00] {
        assert!(entry(a).quick_store(0, Width::U32).is_some(), "{a:#x}");
    }
    for a in [
        0x200, 0x300, 0x400, 0x500, 0x600, 0xa00, 0xb00, 0xd00, 0xe00, 0x1100,
    ] {
        assert!(entry(a).quick_store(0, Width::U32).is_none(), "{a:#x}");
    }
}

/// The write half. Two identical zoos: one is written through
/// [`AddressSpace::write`] and [`SpaceView::write`], the other through the
/// span loop, and after every store the two must have returned the same
/// thing, hold the same bytes, have marked the same pages dirty — and have
/// done the same thing to a reservation standing on the address, which is
/// how a quick store that forgot the monitor, or told it for a debug access,
/// would show.
#[test]
fn a_quick_store_is_the_store_the_span_loop_makes() {
    let (fast, bases, fast_window, fast_stores) = quick_zoo();
    let (slow, _, slow_window, slow_stores) = quick_zoo();
    let dirty = |stores: &[Arc<RamStore>]| -> Vec<bool> {
        stores.iter().map(|s| s.take_page_dirty(0)).collect()
    };
    let fast_slot = MonitorSlot::new(Arc::clone(&fast), 4).unwrap();
    let slow_slot = MonitorSlot::new(Arc::clone(&slow), 4).unwrap();
    let mut seq = 0u64;
    let mut broke = 0u32;
    let mut kept = 0u32;
    let mut dirtied = 0u32;
    for pass in 0..2 {
        for &base in &bases {
            for off in ZOO_OFFSETS {
                for width in ZOO_WIDTHS {
                    for attrs in zoo_attrs() {
                        let addr = base + off;
                        seq += 1;
                        let value = seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        fast_slot.reserve(addr);
                        slow_slot.reserve(addr);
                        // Alternate the two public entry points.
                        let got = if seq.is_multiple_of(2) {
                            fast.write(addr, width, value, attrs)
                        } else {
                            fast.view().write(addr, width, value, attrs)
                        };
                        let want = {
                            let view = slow.view();
                            view.access().write_straddling(
                                view.locate(addr).and_then(|i| view.flat_view().entry(i)),
                                addr,
                                width,
                                value,
                                attrs,
                            )
                        };
                        let what = alloc::format!(
                            "write({addr:#x}, {width:?}, {value:#x}, {attrs:?}), pass {pass}"
                        );
                        assert_eq!(got, want, "{what}");
                        assert_eq!(fast_slot.holds(), slow_slot.holds(), "{what}");
                        // Every store is one page, so this is the whole dirty
                        // log, taken (and so reset) after each write.
                        let marked = dirty(&fast_stores);
                        assert_eq!(marked, dirty(&slow_stores), "dirty pages after {what}");
                        if got.is_ok() {
                            dirtied += u32::from(marked.contains(&true));
                        }
                        if attrs.debug {
                            assert!(
                                fast_slot.holds(),
                                "a debug store broke a reservation: {what}"
                            );
                        }
                        if fast_slot.holds() {
                            kept += 1;
                        } else {
                            broke += 1;
                        }
                        // The bytes around the store, every time; the whole
                        // image at the end of each pass.
                        let (f, s) = (fast.view(), slow.view());
                        for a in addr.saturating_sub(8)..addr + 16 {
                            let (mut x, mut y) = ([0u8], [0u8]);
                            let rx = f.read_bytes(a, &mut x, MemAttrs::DEBUG);
                            let ry = s.read_bytes(a, &mut y, MemAttrs::DEBUG);
                            assert_eq!((rx, x), (ry, y), "byte {a:#x} after {what}");
                        }
                    }
                }
            }
        }
        assert_eq!(zoo_image(&fast), zoo_image(&slow), "pass {pass}");
        fast.rebase(&fast_window, 0x80).unwrap();
        slow.rebase(&slow_window, 0x80).unwrap();
    }
    assert!(broke > 3000, "{broke} stores broke the reservation");
    assert!(kept > 1000, "{kept} left it standing");
    assert!(dirtied > 1000, "{dirtied} stores marked a page");
}

// ---------------------------------------------------------------------------
// The per-master access cache
// ---------------------------------------------------------------------------

/// An [`AccessCache`] is the space, to the master holding it: every load and
/// every store over the whole zoo, through a cache on one copy and through
/// [`AddressSpace::read`] and [`AddressSpace::write`] on the other, with the
/// same result, the same bytes, the same dirty pages and the same effect on a
/// reservation — including for the debug accesses that must have none.
#[test]
fn an_access_cache_is_the_space_to_its_master() {
    let (cached, bases, cached_window, cached_stores) = quick_zoo();
    let (plain, _, plain_window, plain_stores) = quick_zoo();
    let cached_slot = MonitorSlot::new(Arc::clone(&cached), 4).unwrap();
    let plain_slot = MonitorSlot::new(Arc::clone(&plain), 4).unwrap();
    let dirty = |stores: &[Arc<RamStore>]| -> Vec<bool> {
        stores.iter().map(|s| s.take_page_dirty(0)).collect()
    };
    let mut cache = AccessCache::new();
    let mut seq = 0u64;
    let (mut loads, mut stores, mut refused) = (0u32, 0u32, 0u32);
    for pass in 0..2 {
        for &base in &bases {
            for off in ZOO_OFFSETS {
                for width in ZOO_WIDTHS {
                    for attrs in zoo_attrs() {
                        let addr = base + off;
                        let what = alloc::format!("{addr:#x}, {width:?}, {attrs:?}, pass {pass}");

                        let got = cache.read(&cached, addr, width, attrs);
                        assert_eq!(got, plain.read(addr, width, attrs), "read({what})");
                        match got {
                            Ok(_) => loads += 1,
                            Err(_) => refused += 1,
                        }

                        seq += 1;
                        let value = seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        cached_slot.reserve(addr);
                        plain_slot.reserve(addr);
                        let got = cache.write(&cached, addr, width, value, attrs);
                        assert_eq!(got, plain.write(addr, width, value, attrs), "write({what})");
                        stores += u32::from(got.is_ok());
                        assert_eq!(cached_slot.holds(), plain_slot.holds(), "monitor: {what}");
                        if attrs.debug {
                            assert!(cached_slot.holds(), "a debug store broke one: {what}");
                        }
                        assert_eq!(
                            dirty(&cached_stores),
                            dirty(&plain_stores),
                            "dirty pages: {what}"
                        );
                        let (c, p) = (cached.view(), plain.view());
                        for a in addr.saturating_sub(8)..addr + 16 {
                            let (mut x, mut y) = ([0u8], [0u8]);
                            let rx = c.read_bytes(a, &mut x, MemAttrs::DEBUG);
                            let ry = p.read_bytes(a, &mut y, MemAttrs::DEBUG);
                            assert_eq!((rx, x), (ry, y), "byte {a:#x} after write({what})");
                        }
                    }
                }
            }
        }
        assert_eq!(zoo_image(&cached), zoo_image(&plain), "pass {pass}");
        // A rebase bumps no generation, so the cache is not told. It does not
        // need to be: a rebasable window is not something it keeps.
        cached.rebase(&cached_window, 0x80).unwrap();
        plain.rebase(&plain_window, 0x80).unwrap();
    }
    assert!(loads > 4000 && stores > 3000 && refused > 2000);

    // And it is the *cache* answering where it should be, not the fallback
    // being right behind it: the map holds exactly the plain stores.
    let map = cache.map.as_deref().expect("the cache was used");
    let serves = |a: u64, width: Width, need: Perms| map.find(a, width, need).is_some();
    for a in [
        0x000, 0x100, 0x200, 0x300, 0x400, 0x500, 0x900, 0xa00, 0xb00, 0x1100,
    ] {
        assert!(serves(a, Width::U32, Perms::READ), "{a:#x} is a store");
    }
    for a in [0x600, 0x700, 0x800, 0xc00, 0xd00, 0xe00, 0xf00] {
        assert!(!serves(a, Width::U32, Perms::READ), "{a:#x} is not");
    }
    // The repeating window is there a period at a time: served inside each
    // sixteen bytes, and not across the wrap between two of them.
    for a in [0xb00, 0xb0c, 0xb10, 0xb3c] {
        assert!(serves(a, Width::U32, Perms::WRITE), "{a:#x}, in a period");
    }
    for a in [0xb0d, 0xb0f, 0xb2e, 0xb3d] {
        assert!(!serves(a, Width::U32, Perms::READ), "{a:#x}, over a wrap");
    }
    assert!(!serves(0x400, Width::U16, Perms::EXEC), "r-- fetched");
    assert!(serves(0x500, Width::U16, Perms::EXEC), "r-x fetched");
    assert!(!serves(0x03d, Width::U32, Perms::READ), "a straddle");
    for a in [0x000, 0x100, 0x900] {
        assert!(serves(a, Width::U32, Perms::WRITE), "{a:#x} takes a store");
    }
    for a in [0x200, 0x400, 0x500, 0x600, 0xa00, 0xc00, 0xd00, 0x1100] {
        assert!(!serves(a, Width::U32, Perms::WRITE), "{a:#x} does not");
    }
}

/// A cache is derived state and the generation is what invalidates it: every
/// kind of retopology — a swap, an unmap, a device mapped where RAM was, a
/// reprotect — is seen by the very next access.
#[test]
fn an_access_cache_follows_every_retopology() {
    let space = AddressSpace::new("mem", 32);
    let at = MemAttrs::DEFAULT;
    let filled = |byte: u8| {
        let store = Arc::new(RamStore::new(0x100));
        store.fill(0, 0x100, byte).unwrap();
        store
    };
    let (a, b) = (filled(0xaa), filled(0xbb));
    let mut cache = AccessCache::new();

    let id = space
        .topology()
        .map(Region::ram("a", a.clone()), 0x1000)
        .unwrap();
    assert_eq!(cache.read(&space, 0x1000, Width::U16, at), Ok(0xaaaa));
    cache.write(&space, 0x1004, Width::U8, 0x01, at).unwrap();
    assert_eq!(a.read_u8(4), Ok(0x01));

    // Swapped for another store at the same address, in one guard.
    let id = {
        let mut t = space.topology();
        t.unmap(id).unwrap();
        t.map(Region::ram("b", b.clone()), 0x1000).unwrap()
    };
    assert_eq!(cache.read(&space, 0x1000, Width::U16, at), Ok(0xbbbb));
    cache.write(&space, 0x1008, Width::U8, 0x02, at).unwrap();
    assert_eq!(b.read_u8(8), Ok(0x02));
    assert_eq!(
        a.read_u8(8),
        Ok(0xaa),
        "the store that was unmapped is left alone"
    );

    // Write-protected: the store is refused, by the space, and nothing moves.
    space.topology().reprotect(id, Perms::READ).unwrap();
    assert_eq!(
        cache.write(&space, 0x1010, Width::U8, 0x03, at),
        Err(BusError::Protected)
    );
    assert_eq!(b.read_u8(0x10), Ok(0xbb));
    assert_eq!(cache.read(&space, 0x1010, Width::U8, at), Ok(0xbb));

    // Unmapped.
    space.topology().unmap(id).unwrap();
    assert_eq!(
        cache.read(&space, 0x1000, Width::U16, at),
        Err(BusError::Unassigned)
    );
    assert_eq!(
        cache.write(&space, 0x1000, Width::U16, 0, at),
        Err(BusError::Unassigned)
    );

    // A device where the RAM was: a call every time, exactly once per access,
    // and a debug read still pops nothing.
    space
        .topology()
        .map(
            Region::io("fifo", 0x100, Arc::new(Fifo::new(&[1, 2, 3, 4]))),
            0x1000,
        )
        .unwrap();
    assert_eq!(cache.read(&space, 0x1000, Width::U8, at), Ok(1));
    assert_eq!(
        cache.read(&space, 0x1000, Width::U8, MemAttrs::DEBUG),
        Ok(2)
    );
    assert_eq!(
        cache.read(&space, 0x1000, Width::U8, MemAttrs::DEBUG),
        Ok(2)
    );
    assert_eq!(cache.read(&space, 0x1000, Width::U8, at), Ok(2));
    assert_eq!(cache.read(&space, 0x1000, Width::U8, at), Ok(3));
}

/// What "current" means while a retopology is *open*: a cache whose
/// generation still matches answers from the map as it stood — the access is
/// deemed to precede the retopology — and one with nothing to go on asks the
/// space, which says `Retry`. Once the guard closes both see the new map.
#[test]
fn an_access_cache_linearises_at_its_generation_check() {
    let space = AddressSpace::new("mem", 32);
    let at = MemAttrs::DEFAULT;
    let (old, new) = (
        Arc::new(RamStore::new(0x100)),
        Arc::new(RamStore::new(0x100)),
    );
    old.fill(0, 0x100, 0x11).unwrap();
    new.fill(0, 0x100, 0x22).unwrap();
    let id = space
        .topology()
        .map(Region::ram("old", old), 0x1000)
        .unwrap();
    let mut warm = AccessCache::new();
    assert_eq!(warm.read(&space, 0x1000, Width::U8, at), Ok(0x11));
    let mut cold = AccessCache::new();
    {
        let mut t = space.topology();
        t.unmap(id).unwrap();
        t.map(Region::ram("new", new), 0x1000).unwrap();
        assert_eq!(space.read(0x1000, Width::U8, at), Err(BusError::Retry));
        assert_eq!(
            cold.read(&space, 0x1000, Width::U8, at),
            Err(BusError::Retry)
        );
        assert_eq!(warm.read(&space, 0x1000, Width::U8, at), Ok(0x11));
    }
    assert_eq!(warm.read(&space, 0x1000, Width::U8, at), Ok(0x22));
    assert_eq!(cold.read(&space, 0x1000, Width::U8, at), Ok(0x22));
}

/// Two spaces at the same generation are still two spaces; a clone and a
/// cleared cache hold nothing.
#[test]
fn an_access_cache_tells_two_spaces_apart_and_clones_empty() {
    let at = MemAttrs::DEFAULT;
    let make = |byte: u8| {
        let space = AddressSpace::new("mem", 32);
        let store = Arc::new(RamStore::new(0x100));
        store.fill(0, 0x100, byte).unwrap();
        space
            .topology()
            .map(Region::ram("ram", store), 0x1000)
            .unwrap();
        space
    };
    let (one, two) = (make(0x11), make(0x22));
    assert_eq!(one.generation(), two.generation());
    let mut cache = AccessCache::new();
    for _ in 0..3 {
        assert_eq!(cache.read(&one, 0x1000, Width::U8, at), Ok(0x11));
        assert_eq!(cache.read(&two, 0x1000, Width::U8, at), Ok(0x22));
        cache.write(&one, 0x1001, Width::U8, 0x33, at).unwrap();
        assert_eq!(two.read(0x1001, Width::U8, at), Ok(0x22));
        assert_eq!(one.read(0x1001, Width::U8, at), Ok(0x33));
    }
    assert!(cache.map.is_some());
    let copy = cache.clone();
    assert!(copy.map.is_none() && copy.generation == 0);
    cache.clear();
    assert!(cache.map.is_none() && cache.generation == 0);
    assert_eq!(cache.read(&one, 0x1000, Width::U8, at), Ok(0x11));
}

/// The cache holds stores and never a device: a master that keeps one cannot
/// be what keeps a device — or, through it, itself — alive.
#[test]
fn an_access_cache_keeps_stores_alive_and_devices_not() {
    let space = AddressSpace::new("mem", 32);
    let store = Arc::new(RamStore::new(0x100));
    let device: Arc<dyn MemOps> = Arc::new(Scratch::new(0x100));
    let weak_device = Arc::downgrade(&device);
    let (ram_id, dev_id) = {
        let mut t = space.topology();
        (
            t.map(Region::ram("ram", store.clone()), 0x1000).unwrap(),
            t.map(Region::io("dev", 0x100, device), 0x2000).unwrap(),
        )
    };
    let mut cache = AccessCache::new();
    cache
        .read(&space, 0x1000, Width::U8, MemAttrs::DEFAULT)
        .unwrap();
    cache
        .read(&space, 0x2000, Width::U8, MemAttrs::DEFAULT)
        .unwrap();
    {
        let mut t = space.topology();
        t.unmap(ram_id).unwrap();
        t.unmap(dev_id).unwrap();
    }
    // The stale map still holds the store — merely stale, never dangling —
    // and never held the device. Two handles beside this test's own: the
    // map's, and the one the cache keeps for itself so that a hit does not
    // go through the map.
    assert!(
        weak_device.upgrade().is_none(),
        "the cache kept a device alive"
    );
    assert_eq!(Arc::strong_count(&store), 3);
    cache.clear();
    assert_eq!(Arc::strong_count(&store), 1);
}

/// One thread retopologises under a master that is reading and storing
/// through its cache on another. Every load must see one whole store or the
/// other, or an honest refusal — never a mixture, and never a store that was
/// not mapped at that address at any time — and when the dust settles the
/// cache and the space agree.
#[cfg(all(feature = "std", not(target_family = "wasm")))]
#[test]
fn an_access_cache_survives_a_concurrent_retopology() {
    use ::core::sync::atomic::AtomicBool;

    let space = Arc::new(AddressSpace::new("mem", 32));
    let at = MemAttrs::DEFAULT;
    let stores: Vec<Arc<RamStore>> = [0x11u8, 0x22]
        .into_iter()
        .map(|byte| {
            let store = Arc::new(RamStore::new(0x1000));
            store.fill(0, 0x1000, byte).unwrap();
            store
        })
        .collect();
    // A third store nothing ever maps: the canary for a stale answer.
    let reads = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    let mut seen = [0u64; 4];
    std::thread::scope(|scope| {
        let master = scope.spawn(|| {
            let mut cache = AccessCache::new();
            let mut seen = [0u64; 4];
            let mut k = 0u64;
            while !done.load(Ordering::Acquire) {
                k += 1;
                match cache.read(&space, 0x1000 + (k % 64) * 8, Width::U64, at) {
                    Ok(0x1111_1111_1111_1111) => seen[0] += 1,
                    Ok(0x2222_2222_2222_2222) => seen[1] += 1,
                    Err(BusError::Unassigned) => seen[2] += 1,
                    Err(BusError::Retry) => seen[3] += 1,
                    other => panic!("a load through the cache saw {other:x?}"),
                }
                // A store well away from the bytes being checked: it must
                // land, or be refused, and must not disturb them.
                match cache.write(&space, 0x1800, Width::U32, k, at) {
                    Ok(()) | Err(BusError::Unassigned | BusError::Retry) => {}
                    other => panic!("a store through the cache answered {other:?}"),
                }
                reads.fetch_add(1, Ordering::Release);
            }
            // Quiescent now: the cache and the space must agree.
            for off in (0..0x800).step_by(8) {
                assert_eq!(
                    cache.read(&space, 0x1000 + off, Width::U64, at),
                    space.read(0x1000 + off, Width::U64, at)
                );
            }
            seen
        });
        let mut mapped = None;
        for round in 0..3000u64 {
            {
                let mut t = space.topology();
                if let Some(id) = mapped.take() {
                    t.unmap(id).unwrap();
                }
                // Every third round leaves the address unmapped for a while.
                if round % 3 != 2 {
                    let store = stores[(round % 2) as usize].clone();
                    mapped = Some(t.map(Region::ram("ram", store), 0x1000).unwrap());
                }
            }
            // Early on, wait for the master to get an access in under each
            // topology, so that the transitions are really exercised however
            // the host schedules the two threads.
            if round < 64 {
                let before = reads.load(Ordering::Acquire);
                while reads.load(Ordering::Acquire) < before + 2 {
                    std::thread::yield_now();
                }
            }
        }
        done.store(true, Ordering::Release);
        seen = master.join().expect("the master thread panicked");
    });
    assert!(
        seen[0] > 0 && seen[1] > 0,
        "both stores were read: {seen:?}"
    );
    assert!(seen[2] > 0, "the unmapped interval was seen: {seen:?}");
}

// ---------------------------------------------------------------------------
// Masters: who a mapping answers
// ---------------------------------------------------------------------------

/// The four states, the requesters and the debugger, each on its own.
#[test]
fn a_master_filter_refuses_by_state_by_requester_and_by_debugger() {
    let nsu = MemAttrs::DEFAULT;
    let nsp = MemAttrs::DEFAULT.with_privileged(true);
    let su = MemAttrs::DEFAULT.with_secure(true);
    let sp = su.with_privileged(true);

    assert!(Masters::ALL.is_all());
    for attrs in [nsu, nsp, su, sp, MemAttrs::DEBUG] {
        assert!(Masters::ALL.admits(attrs));
        assert!(!Masters::NONE.admits(attrs));
    }

    let secure = Masters::ALL.secure_only();
    assert_eq!(
        [nsu, nsp, su, sp].map(|a| secure.admits(a)),
        [false, false, true, true]
    );
    let privileged = Masters::ALL.privileged_only();
    assert_eq!(
        [nsu, nsp, su, sp].map(|a| privileged.admits(a)),
        [false, true, false, true]
    );
    // One state at a time, which the two booleans this replaced could not
    // say: Non-secure privileged code and nobody below it.
    let no_nsu = Masters::ALL.without_state(false, false);
    assert_eq!(
        [nsu, nsp, su, sp].map(|a| no_nsu.admits(a)),
        [false, true, true, true]
    );

    // By requester, whatever state it is in. The anonymous master is never
    // one of them.
    let two = Masters::ALL
        .without_requester(RequesterId(7))
        .without_requester(RequesterId(200));
    assert!(!two.admits(sp.with_requester(RequesterId(7))));
    assert!(!two.admits(nsu.with_requester(RequesterId(200))));
    assert!(two.admits(sp.with_requester(RequesterId(8))));
    assert!(two.admits(sp));
    assert!(two.admits(sp.with_requester(RequesterId(7 + 256))));
    assert_eq!(two.without_requester(RequesterId(7)), two, "named once");

    // A debugger is the Secure, privileged access it presents, is never
    // refused by requester, and has a bit of its own.
    assert!(two.admits(MemAttrs::DEBUG.with_requester(RequesterId(7))));
    assert!(secure.admits(MemAttrs::DEBUG));
    assert!(!Masters::ALL.without_debug().admits(MemAttrs::DEBUG));
    assert!(Masters::ALL.without_debug().admits(sp));
    assert!(
        !Masters::ALL
            .without_state(true, true)
            .admits(MemAttrs::DEBUG)
    );

    // Combining takes every refusal.
    let both = secure.and(two).and(Masters::ALL.without_debug());
    assert!(!both.admits(nsp));
    assert!(!both.admits(sp.with_requester(RequesterId(200))));
    assert!(!both.admits(MemAttrs::DEBUG));
    assert!(both.admits(sp.with_requester(RequesterId(9))));
    assert_eq!(Masters::ALL.and(Masters::ALL), Masters::ALL);
}

/// A master judged Non-secure (`FORCE_CORE_NS`) is held to the Non-secure
/// bits at its own privilege level, whatever state it presents; everybody
/// else to the bits of their own state; and a refusal of the same master wins.
#[test]
fn a_master_judged_non_secure_is_held_to_the_non_secure_bits() {
    let nsu = MemAttrs::DEFAULT;
    let nsp = MemAttrs::DEFAULT.with_privileged(true);
    let su = MemAttrs::DEFAULT.with_secure(true);
    let sp = su.with_privileged(true);
    let core1 = RequesterId(9);
    let at = |a: MemAttrs| a.with_requester(core1);

    // NSP open, NSU closed, the Secure states closed.
    let f = Masters::ALL
        .without_state(false, false)
        .without_state(true, false)
        .without_state(true, true)
        .judging_non_secure(core1);
    assert_eq!(
        [nsu, nsp, su, sp].map(|a| f.admits(at(a))),
        [false, true, false, true]
    );
    assert_eq!(
        [nsu, nsp, su, sp].map(|a| f.admits(a)),
        [false, true, false, false]
    );
    // Secure open, Non-secure closed: core 1 is refused in every state.
    let g = Masters::ALL.secure_only().judging_non_secure(core1);
    assert!([nsu, nsp, su, sp].iter().all(|a| !g.admits(at(*a))));
    assert!(g.admits(sp));
    // Refusal wins, in either order and through `and`.
    let refused = Masters::ALL.without_requester(core1);
    assert!(!f.without_requester(core1).admits(at(nsp)));
    assert!(!refused.judging_non_secure(core1).admits(at(nsp)));
    assert!(!f.and(refused).admits(at(nsp)));
    assert!(!refused.and(f).admits(at(nsp)));
    assert!(Masters::ALL.and(f).admits(at(sp)));
    assert_eq!(Masters::ALL.and(f), f);
}

/// More masters than a filter can name, or one it cannot name, is a filter
/// that refuses everybody rather than one that lets somebody through.
#[test]
fn a_master_filter_that_cannot_hold_what_it_was_told_fails_closed() {
    let three = Masters::ALL
        .without_requester(RequesterId(1))
        .without_requester(RequesterId(2))
        .without_requester(RequesterId(3));
    assert_ne!(three, Masters::NONE);
    assert_eq!(three.without_requester(RequesterId(4)), Masters::NONE);
    assert_eq!(
        three.and(Masters::ALL.without_requester(RequesterId(4))),
        Masters::NONE
    );
    assert_eq!(three.and(three), three);
    assert_eq!(
        Masters::ALL.without_requester(RequesterId::ANONYMOUS),
        Masters::NONE
    );
    assert_eq!(
        Masters::ALL.without_requester(RequesterId(256)),
        Masters::NONE
    );
}

/// The filter of a placement: admitted to Secure masters only, a device and
/// a RAM both refuse the Non-secure access without being reached, and both
/// answer again when the mapping is re-admitted.
#[test]
fn a_mapping_admits_the_masters_it_was_told_to_and_can_be_readmitted() {
    let space = AddressSpace::new("mem", 16);
    let dev = Arc::new(Reg32::default());
    let (store, memory) = ram("ram", 0x100);
    let (io, mem) = {
        let mut t = space.topology();
        (
            t.map(Region::io("dev", 4, dev.clone()), 0x100).unwrap(),
            t.map(memory, 0x200).unwrap(),
        )
    };
    let ns = MemAttrs::DEFAULT.with_privileged(true);
    let s = ns.with_secure(true);
    space.write(0x200, Width::U32, 0x1234_5678, ns).unwrap();
    assert!(space.direct_span(0x200, 4, Perms::READ).is_some());

    let before = space.generation();
    {
        let mut t = space.topology();
        assert_eq!(t.masters_of(io), Some(Masters::ALL));
        t.admit(io, Masters::ALL.secure_only()).unwrap();
        t.admit(mem, Masters::ALL.secure_only()).unwrap();
        assert_eq!(t.masters_of(mem), Some(Masters::ALL.secure_only()));
    }
    assert_ne!(space.generation(), before, "a retopology");

    // The device is not reached: nothing is written and nothing is read.
    assert_eq!(
        space.write(0x100, Width::U32, 0xdead_beef, ns),
        Err(BusError::BadAccess)
    );
    assert_eq!(space.read(0x100, Width::U32, ns), Err(BusError::BadAccess));
    assert_eq!(dev.writes.load(Ordering::Relaxed), 0);
    space.write(0x100, Width::U32, 0xcafe_f00d, s).unwrap();
    assert_eq!(space.read(0x100, Width::U32, s), Ok(0xcafe_f00d));
    assert_eq!(dev.writes.load(Ordering::Relaxed), 1);

    // Memory behind a filter is checked on every access, by every path, and
    // is no longer anybody's host pointer.
    assert_eq!(space.read(0x200, Width::U32, ns), Err(BusError::BadAccess));
    assert_eq!(
        space.write(0x200, Width::U8, 0xff, ns),
        Err(BusError::BadAccess)
    );
    let mut buf = [0u8; 16];
    assert_eq!(
        space.read_bytes(0x200, &mut buf, ns),
        Err(BusError::BadAccess)
    );
    assert_eq!(space.write_bytes(0x200, &buf, ns), Err(BusError::BadAccess));
    assert_eq!(space.read(0x200, Width::U32, s), Ok(0x1234_5678));
    assert!(space.read_bytes(0x200, &mut buf, s).is_ok());
    assert_eq!(
        store.read_value(0, Width::U32, Endian::Little),
        Ok(0x1234_5678),
        "and nothing was stored"
    );
    assert!(space.direct_span(0x200, 4, Perms::READ).is_none());
    assert_eq!(
        space.read(0x200, Width::U32, MemAttrs::DEBUG),
        Ok(0x1234_5678)
    );

    // Admitting what it already admits is not a retopology.
    let before = space.generation();
    space
        .topology()
        .admit(io, Masters::ALL.secure_only())
        .unwrap();
    assert_eq!(space.generation(), before);

    {
        let mut t = space.topology();
        t.admit(io, Masters::ALL).unwrap();
        t.admit(mem, Masters::ALL).unwrap();
    }
    assert_eq!(space.read(0x100, Width::U32, ns), Ok(0xcafe_f00d));
    assert_eq!(space.read(0x200, Width::U32, ns), Ok(0x1234_5678));
    assert!(space.direct_span(0x200, 4, Perms::READ).is_some());

    assert!(
        space
            .topology()
            .admit(MappingId(u64::MAX), Masters::ALL)
            .is_err()
    );
}

/// Filters combine down the tree and with the region's own, and two halves
/// of one store under different filters stay two entries.
#[test]
fn master_filters_combine_down_the_tree() {
    let space = AddressSpace::new("mem", 16);
    let (_, lower) = ram("lower", 0x100);
    let (_, upper) = ram("upper", 0x100);
    let upper = upper.with_constraints(AccessConstraints::ANY.with_privileged_only(true));
    let bridge = Region::container(
        "bridge",
        0x200,
        vec![
            Mapping::new(lower, 0),
            Mapping::new(upper, 0x100).with_masters(Masters::ALL.without_requester(RequesterId(5))),
        ],
    );
    space
        .topology()
        .map_with(Mapping::new(bridge, 0x1000).with_masters(Masters::ALL.secure_only()))
        .unwrap();

    let nsp = MemAttrs::DEFAULT.with_privileged(true);
    let su = MemAttrs::DEFAULT.with_secure(true);
    let sp = su.with_privileged(true);
    // The container's filter reaches both children.
    assert_eq!(space.read(0x1000, Width::U8, nsp), Err(BusError::BadAccess));
    assert_eq!(space.read(0x1100, Width::U8, nsp), Err(BusError::BadAccess));
    assert!(space.read(0x1000, Width::U8, su).is_ok());
    // The upper child adds its mapping's and its region's.
    assert_eq!(space.read(0x1100, Width::U8, su), Err(BusError::BadAccess));
    assert!(space.read(0x1100, Width::U8, sp).is_ok());
    assert_eq!(
        space.read(0x1100, Width::U8, sp.with_requester(RequesterId(5))),
        Err(BusError::BadAccess)
    );
    assert!(
        space
            .read(0x1000, Width::U8, sp.with_requester(RequesterId(5)))
            .is_ok()
    );
    // A transfer across the boundary is held to each side's terms.
    let mut buf = [0u8; 4];
    assert_eq!(
        space.read_bytes(0x10fe, &mut buf, su),
        Err(BusError::BadAccess)
    );
    assert!(space.read_bytes(0x10fe, &mut buf, sp).is_ok());
}

/// `RamStore::from_host`: the only way to put guest RAM in memory the caller
/// owns, and so the one `unsafe` call in these tests (the RAM host-pointer
/// fast path, `CLAUDE.md`'s first sanctioned subsystem).
#[cfg(feature = "ram-host")]
#[allow(unsafe_code)]
#[test]
fn a_host_backed_store_is_ram_in_the_hosts_memory() {
    const LEN: u64 = 0x3000;
    let mut pool = vec![0u8; LEN as usize];
    pool[0x1234] = 0x77;
    let ptr = pool.as_mut_ptr();
    {
        // SAFETY: `pool` outlives the store and the space, both dropped at
        // the end of this block before `pool` is touched again, and nothing
        // forms a reference to its bytes meanwhile.
        let store = Arc::new(unsafe { RamStore::from_host(ptr, LEN) });
        assert_eq!(store.len(), LEN);
        assert_eq!(store.host_addr(), ptr as u64, "the address is the host's");
        assert_eq!(store.page_count(), 0, "no page is tracked");
        assert_eq!(
            store.read_u8(0x1234),
            Ok(0x77),
            "it starts as the host left it"
        );

        let space = AddressSpace::new("host", 32);
        space
            .topology()
            .map(Region::ram("pool", Arc::clone(&store)), 0x1_0000)
            .expect("the pool maps");
        space
            .write(0x1_0010, Width::U32, 0xdead_beef, MemAttrs::DEFAULT)
            .expect("a store lands");
        space
            .write_bytes(0x1_2ffe, &[1, 2], MemAttrs::DEFAULT)
            .expect("so does a burst at the very end");
        assert!(
            space
                .write(0x1_3000, Width::U8, 0, MemAttrs::DEFAULT)
                .is_err(),
            "and nothing past it"
        );
        let view = space.try_view().expect("a view");
        assert_eq!(
            view.compare_exchange_ram(0x1_0010, Width::U32, 0xdead_beef, 0x0bad_f00d),
            Some(Ok(true)),
            "a store-exclusive's compare-exchange reaches it"
        );
        assert_eq!(store.dirty_page_count(), 0, "and no write was logged");
    }
    assert_eq!(pool[0x10..0x14], 0x0bad_f00du32.to_le_bytes());
    assert_eq!(pool[0x2ffe..], [1, 2]);
}

#[cfg(feature = "ram-host")]
#[allow(unsafe_code)]
#[test]
fn a_host_backed_store_of_nothing_may_have_no_address() {
    // SAFETY: zero bytes at a null pointer is the one null the contract
    // admits, and there is nothing to read or write.
    let store = unsafe { RamStore::from_host(::core::ptr::null_mut(), 0) };
    assert!(store.is_empty());
    assert_eq!(store.read_u8(0), Err(BusError::BadAccess));
}

#[cfg(feature = "ram-host")]
#[allow(unsafe_code)]
#[test]
#[should_panic(expected = "null host pointer")]
fn a_null_host_pointer_with_bytes_behind_it_is_refused() {
    // SAFETY: refused before anything is dereferenced, which is the claim.
    let _ = unsafe { RamStore::from_host(::core::ptr::null_mut(), 16) };
}
