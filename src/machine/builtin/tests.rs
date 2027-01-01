use super::*;
use crate::props::Value;
use crate::state::{MachineShape, Migrations, StateReader, StateWriter};
use alloc::string::ToString;

fn ram(size: u64) -> Ram {
    Ram::new(&Props::new().with("size", Value::Size(size))).expect("a size is all it takes")
}

#[test]
fn reading_ram_diagnostics_does_not_clear_the_dirty_log() {
    let ram = ram(8193);
    ram.store().write_u8(8192, 13).unwrap();
    let before = ram.diagnostics();
    assert_eq!(before[0], crate::Diagnostic::new("bytes", 8193));
    assert_eq!(
        before[1],
        crate::Diagnostic::new("page_bytes", ram.store().page_size())
    );
    assert_eq!(before[2], crate::Diagnostic::new("dirty_pages", 1));
    assert_eq!(ram.diagnostics(), before);
    ram.store().clear_dirty();
    assert_eq!(ram.diagnostics()[2].value, "0");
    assert_eq!(before[2].value, "1");
}

#[test]
fn a_rom_without_an_image_holds_its_fill() {
    let zero = Rom::new(&Props::new().with("size", Value::Size(16))).unwrap();
    assert!(
        zero.store().as_bytes().iter().all(|&b| b == 0),
        "zero by default"
    );
    let blank = Rom::new(
        &Props::new()
            .with("size", Value::Size(16))
            .with("fill", 0xffu64),
    )
    .unwrap();
    assert!(
        blank.store().as_bytes().iter().all(|&b| b == 0xff),
        "an unprogrammed part"
    );
    let too_wide = Props::new()
        .with("size", Value::Size(16))
        .with("fill", 0x100u64);
    assert!(Rom::new(&too_wide).is_err(), "a fill is one byte");
}

#[test]
fn a_size_is_required_and_must_be_usable() {
    assert!(Ram::new(&Props::new()).is_err(), "no size at all");
    // A size no host can back is a property error, not an abort. Both of
    // these used to take the process down inside the allocator: the first
    // overflows the store's own page padding, the second is a petabyte-
    // scale request every allocator refuses.
    for size in [u64::MAX, 1u64 << 60] {
        let e = Ram::new(&Props::new().with("size", Value::Size(size)))
            .expect_err("more RAM than any host has")
            .to_string();
        assert!(e.contains("cannot allocate"), "{e}");
    }
    let e = Ram::new(&Props::new().with("size", Value::Size(0)))
        .expect_err("zero bytes")
        .to_string();
    assert!(e.contains("no bytes"), "{e}");
    // A typo'd property is an afternoon lost if it is silently ignored.
    let props = Props::new().with("size", Value::Size(16)).with("sze", 1u64);
    assert!(Ram::new(&props).is_err(), "unknown property");
}

#[test]
fn the_whole_block_is_the_only_region() {
    let wram = ram(2048);
    assert_eq!(wram.len(), 2048);
    assert!(!wram.is_empty());
    assert!(wram.region("").is_some());
    assert!(wram.region("bank0").is_none());
}

#[test]
fn power_clears_memory_and_a_reset_line_does_not() {
    let wram = ram(64);
    wram.store().write_u8(3, 0xa5).unwrap();
    wram.reset(ResetKind::Warm);
    assert_eq!(wram.store().read_u8(3).unwrap(), 0xa5);
    wram.reset(ResetKind::Cold);
    assert_eq!(wram.store().read_u8(3).unwrap(), 0);
    // Nor does power coming *back*: a wake from a powered-down state has
    // lost the RAM as surely as the first power-on had none.
    wram.store().write_u8(3, 0xa5).unwrap();
    wram.reset(ResetKind::Wake);
    assert_eq!(wram.store().read_u8(3).unwrap(), 0);
}

#[test]
fn a_snapshot_round_trips_to_identical_bytes() {
    let saved = ram(256);
    for i in 0..256u64 {
        saved.store().write_u8(i, (i as u8) ^ 0x5a).unwrap();
    }

    let mut shape = MachineShape::new();
    shape.add_device("wram", RAM_CLASS.name).unwrap();
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("wram", RAM_CLASS.name, RAM_CLASS.version).unwrap();
        saved.save(&mut chunk).unwrap();
    }
    let bytes = w.to_vec().unwrap();

    let restored = ram(256);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader
        .load(
            "wram",
            RAM_CLASS.name,
            RAM_CLASS.version,
            &Migrations::new(),
        )
        .unwrap();
    restored.load(&mut chunk.reader()).unwrap();
    for i in 0..256u64 {
        assert_eq!(restored.store().read_u8(i).unwrap(), (i as u8) ^ 0x5a);
    }
}

#[test]
fn a_snapshot_from_a_differently_sized_object_is_refused() {
    let big = ram(256);
    let mut shape = MachineShape::new();
    shape.add_device("wram", RAM_CLASS.name).unwrap();
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("wram", RAM_CLASS.name, RAM_CLASS.version).unwrap();
        big.save(&mut chunk).unwrap();
    }
    let bytes = w.to_vec().unwrap();

    let small = ram(128);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader
        .load(
            "wram",
            RAM_CLASS.name,
            RAM_CLASS.version,
            &Migrations::new(),
        )
        .unwrap();
    let e = small
        .load(&mut chunk.reader())
        .expect_err("128 is not 256")
        .to_string();
    assert!(e.contains("256") && e.contains("128"), "{e}");
}

fn patterned(size: u64, seed: u64) -> Ram {
    Ram::new(
        &Props::new()
            .with("size", Value::Size(size))
            .with("power-on", "pattern")
            .with("seed", seed),
    )
    .expect("a patterned ram")
}

fn contents(ram: &Ram) -> alloc::vec::Vec<u8> {
    let mut bytes = alloc::vec![0u8; ram.len() as usize];
    ram.store().read_at(0, &mut bytes).unwrap();
    bytes
}

#[test]
fn a_patterned_ram_is_noise_that_replays() {
    let a = patterned(4096 + 3, 7);
    a.seed_from_path("dtcm");
    a.reset(ResetKind::Cold);
    let bytes = contents(&a);
    // Not zero, and not one byte repeated: a firmware reading it sees noise.
    assert!(
        bytes.iter().filter(|&&b| b == 0).count() < 64,
        "mostly non-zero"
    );
    assert!(bytes.windows(2).any(|w| w[0] != w[1]));
    // Word `n` of the stream, least significant byte first, at byte `8n`.
    let seed = derive_seed(7, "dtcm");
    assert_eq!(bytes[..8], draw(seed, 0).to_le_bytes());
    assert_eq!(bytes[4096..], draw(seed, 512).to_le_bytes()[..3]);

    // The same seed and path: the same bytes.
    let again = patterned(4096 + 3, 7);
    again.seed_from_path("dtcm");
    again.reset(ResetKind::Cold);
    assert_eq!(contents(&again), bytes);
    // Another seed, or another object on the same board: different bytes.
    let reseeded = patterned(4096 + 3, 8);
    reseeded.seed_from_path("dtcm");
    reseeded.reset(ResetKind::Cold);
    assert_ne!(contents(&reseeded), bytes);
    let neighbour = patterned(4096 + 3, 7);
    neighbour.seed_from_path("itcm");
    neighbour.reset(ResetKind::Cold);
    assert_ne!(contents(&neighbour), bytes);
}

#[test]
fn a_warm_reset_keeps_a_patterned_ram_and_power_repatterns_it() {
    let sram = patterned(64, 1);
    sram.reset(ResetKind::Cold);
    let fresh = contents(&sram);
    sram.store().write_u8(3, !fresh[3]).unwrap();
    sram.reset(ResetKind::Warm);
    assert_eq!(
        sram.store().read_u8(3).unwrap(),
        !fresh[3],
        "SRAM survives a system reset"
    );
    sram.reset(ResetKind::Cold);
    assert_eq!(contents(&sram), fresh, "power-on is the same pattern again");
    sram.store().write_u8(3, !fresh[3]).unwrap();
    sram.reset(ResetKind::Wake);
    assert_eq!(contents(&sram), fresh, "so is power coming back");
}

#[test]
fn zero_is_the_default_and_spelled_out_changes_nothing() {
    let spelled = Ram::new(
        &Props::new()
            .with("size", Value::Size(64))
            .with("power-on", "zero")
            .with("seed", 99u64),
    )
    .unwrap();
    for wram in [ram(64), spelled] {
        wram.store().write_u8(9, 0x5a).unwrap();
        wram.reset(ResetKind::Cold);
        assert!(contents(&wram).iter().all(|&b| b == 0));
    }
    let bad = Props::new()
        .with("size", Value::Size(64))
        .with("power-on", "random");
    let e = Ram::new(&bad).expect_err("not a power-on word").to_string();
    assert!(e.contains("power-on"), "{e}");
}

#[test]
fn a_patterned_ram_round_trips_through_a_snapshot() {
    let saved = patterned(256, 3);
    saved.reset(ResetKind::Cold);
    saved.store().write_u8(17, 0xc3).unwrap();
    let want = contents(&saved);

    let mut shape = MachineShape::new();
    shape.add_device("sram", RAM_CLASS.name).unwrap();
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("sram", RAM_CLASS.name, RAM_CLASS.version).unwrap();
        saved.save(&mut chunk).unwrap();
    }
    let bytes = w.to_vec().unwrap();

    // A restore over a differently seeded object: the snapshot's bytes win.
    let restored = patterned(256, 4);
    restored.reset(ResetKind::Cold);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader
        .load(
            "sram",
            RAM_CLASS.name,
            RAM_CLASS.version,
            &Migrations::new(),
        )
        .unwrap();
    restored.load(&mut chunk.reader()).unwrap();
    assert_eq!(contents(&restored), want);
}

/// A board with two patterned SRAMs and a plain one, `seed` a param.
fn seeded_board(seed: u64) -> crate::machine::Machine {
    let text = alloc::format!(
        "machine \"m\" {{\n\
           param seed = {seed}\n\
           space bus {{ width = 32 }}\n\
           object dtcm  \"ram\" {{ size = 4K, power-on = \"pattern\", seed = seed }}\n\
           object itcm  \"ram\" {{ size = 4K, power-on = \"pattern\", seed = seed }}\n\
           object plain \"ram\" {{ size = 4K }}\n\
           map bus 0x0000 size 4K = dtcm\n\
           map bus 0x1000 size 4K = itcm\n\
           map bus 0x2000 size 4K = plain\n\
         }}\n"
    );
    let mut options = crate::machine::BuildOptions::new();
    for s in schemas() {
        options.classes.insert(s);
    }
    bind(&mut options.bindings).unwrap();
    let mut registry = Registry::new();
    register(&mut registry).unwrap();
    match crate::machine::build("m.machine", &text, &registry, &options) {
        Ok(m) => m,
        Err(e) => panic!("{e}"),
    }
}

/// 4 KiB of the board's bus, read the way a guest would.
fn window(m: &crate::machine::Machine, at: u64) -> alloc::vec::Vec<u8> {
    let space = m.space("bus").unwrap();
    (at..at + 0x1000)
        .map(|a| {
            space
                .read(a, crate::value::Width::U8, crate::space::MemAttrs::DEFAULT)
                .unwrap() as u8
        })
        .collect()
}

/// The property as a machine file writes it, through the parser, the
/// validator and the realizer, with the board's `seed` param.
#[test]
fn a_machine_file_patterns_its_sram_from_the_board_seed() {
    let mut m = seeded_board(1);
    let dtcm = window(&m, 0);
    assert_eq!(dtcm[..8], draw(derive_seed(1, "dtcm"), 0).to_le_bytes());
    assert_ne!(window(&m, 0x1000), dtcm, "two objects, two patterns");
    assert!(
        window(&m, 0x2000).iter().all(|&b| b == 0),
        "zero by default"
    );
    assert_eq!(window(&seeded_board(1), 0), dtcm, "the same seed replays");
    assert_ne!(window(&seeded_board(2), 0), dtcm, "another seed does not");

    // A guest store survives a warm reset and not a cold one.
    let w8 = crate::value::Width::U8;
    let attrs = crate::space::MemAttrs::DEFAULT;
    m.space("bus")
        .unwrap()
        .write(4, w8, u64::from(!dtcm[4]), attrs)
        .unwrap();
    m.reset(ResetKind::Warm);
    assert_eq!(window(&m, 0)[4], !dtcm[4]);
    let hash = m.state_hash().unwrap();
    let snap = m.save().unwrap();
    m.reset(ResetKind::Cold);
    assert_eq!(window(&m, 0), dtcm);
    m.load(&snap).unwrap();
    assert_eq!(
        m.state_hash().unwrap(),
        hash,
        "a snapshot carries the bytes"
    );
    assert_eq!(window(&m, 0)[4], !dtcm[4]);
}
