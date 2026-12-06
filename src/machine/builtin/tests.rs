use super::*;
use crate::core::props::Value;
use crate::core::state::{MachineShape, Migrations, StateReader, StateWriter};
use alloc::string::ToString;

fn ram(size: u64) -> Ram {
    Ram::new(&Props::new().with("size", Value::Size(size))).expect("a size is all it takes")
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
