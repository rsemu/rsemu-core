use super::*;
use alloc::vec;

/// A machine shape used by most tests: two devices, one region.
fn demo_shape() -> MachineShape {
    let mut shape = MachineShape::new();
    shape.add_device("/cpu0", "cpu.demo").unwrap();
    shape.add_device("/mem/ram", "mem.ram").unwrap();
    shape.add_region("mem", "ram", 0x0000, 0x0800);
    shape.add_feature("std");
    shape.add_arch("demo16");
    shape
}

/// A snapshot with two chunks, written in whatever order `reversed` says.
fn demo_snapshot(reversed: bool) -> Vec<u8> {
    let mut w = StateWriter::new(demo_shape());
    let order: [&str; 2] = if reversed {
        ["/mem/ram", "/cpu0"]
    } else {
        ["/cpu0", "/mem/ram"]
    };
    for path in order {
        match path {
            "/cpu0" => {
                let mut c = w.chunk("/cpu0", "cpu.demo", 1).unwrap();
                c.write_u16(0xfffc).unwrap();
                c.write_u8(0b0010_0100).unwrap();
            }
            _ => {
                let mut c = w.chunk("/mem/ram", "mem.ram", 1).unwrap();
                c.write_bytes(&[0xa5; 16]).unwrap();
            }
        }
    }
    w.to_vec().unwrap()
}

// -- primitives ---------------------------------------------------------

#[test]
fn every_primitive_round_trips() {
    let mut buf: Vec<u8> = Vec::new();

    buf.write_u8(u8::MAX).unwrap();
    buf.write_u16(u16::MAX).unwrap();
    buf.write_u32(u32::MAX).unwrap();
    buf.write_u64(u64::MAX).unwrap();
    buf.write_u128(u128::MAX).unwrap();
    buf.write_i8(i8::MIN).unwrap();
    buf.write_i16(i16::MIN).unwrap();
    buf.write_i32(i32::MIN).unwrap();
    buf.write_i64(i64::MIN).unwrap();
    buf.write_i128(i128::MIN).unwrap();
    buf.write_u8(0).unwrap();
    buf.write_i32(-1).unwrap();
    buf.write_i64(0x0123_4567_89ab_cdef).unwrap();
    buf.write_bool(true).unwrap();
    buf.write_bool(false).unwrap();
    buf.write_bytes(&[]).unwrap();
    buf.write_bytes(&[0xde, 0xad, 0xbe, 0xef]).unwrap();
    buf.write_str("").unwrap();
    buf.write_str("/pci@0/nvme@1 — ünïcode ✓").unwrap();
    buf.write_seq_len(3).unwrap();
    for i in 0..3u32 {
        buf.write_u32(i).unwrap();
    }

    let mut r = SliceSource::new(&buf);
    assert_eq!(r.read_u8().unwrap(), u8::MAX);
    assert_eq!(r.read_u16().unwrap(), u16::MAX);
    assert_eq!(r.read_u32().unwrap(), u32::MAX);
    assert_eq!(r.read_u64().unwrap(), u64::MAX);
    assert_eq!(r.read_u128().unwrap(), u128::MAX);
    assert_eq!(r.read_i8().unwrap(), i8::MIN);
    assert_eq!(r.read_i16().unwrap(), i16::MIN);
    assert_eq!(r.read_i32().unwrap(), i32::MIN);
    assert_eq!(r.read_i64().unwrap(), i64::MIN);
    assert_eq!(r.read_i128().unwrap(), i128::MIN);
    assert_eq!(r.read_u8().unwrap(), 0);
    assert_eq!(r.read_i32().unwrap(), -1);
    assert_eq!(r.read_i64().unwrap(), 0x0123_4567_89ab_cdef);
    assert!(r.read_bool().unwrap());
    assert!(!r.read_bool().unwrap());
    assert_eq!(r.read_bytes().unwrap(), &[] as &[u8]);
    assert_eq!(r.read_bytes().unwrap(), &[0xde, 0xad, 0xbe, 0xef]);
    assert_eq!(r.read_str().unwrap(), "");
    assert_eq!(r.read_str().unwrap(), "/pci@0/nvme@1 — ünïcode ✓");
    assert_eq!(r.read_seq_len(4).unwrap(), 3);
    for i in 0..3u32 {
        assert_eq!(r.read_u32().unwrap(), i);
    }
    assert_eq!(r.remaining(), 0);
}

#[test]
fn integers_are_little_endian_whatever_the_host_is() {
    // The wire order is a format decision, not a host property: a snapshot
    // has to move between hosts of either endianness.
    let mut buf: Vec<u8> = Vec::new();
    buf.write_u32(0x1234_5678).unwrap();
    buf.write_i16(-2).unwrap();
    assert_eq!(buf, vec![0x78, 0x56, 0x34, 0x12, 0xfe, 0xff]);
}

#[test]
fn a_bool_has_exactly_one_encoding() {
    let mut buf: Vec<u8> = Vec::new();
    buf.write_bool(true).unwrap();
    assert_eq!(buf, vec![1]);
    // Anything else is corruption, not a truthy value.
    for byte in [2u8, 0x80, 0xff] {
        let bytes = [byte];
        let err = SliceSource::new(&bytes).read_bool().unwrap_err();
        assert!(matches!(err, Error::State(_)), "{err:?}");
    }
}

#[test]
fn a_sequence_count_is_bounded_by_the_bytes_present() {
    // The anti-OOM rule: a corrupt count must be refused before anything
    // allocates in proportion to it.
    let mut bytes: Vec<u8> = Vec::new();
    bytes.write_u64(u64::MAX).unwrap();
    let err = SliceSource::new(&bytes).read_seq_len(1).unwrap_err();
    assert!(matches!(err, Error::State(_)));

    let mut bytes: Vec<u8> = Vec::new();
    bytes.write_u64(1 << 62).unwrap();
    // 2^62 * 8 overflows u64: caught as an impossible encoding.
    let err = SliceSource::new(&bytes).read_seq_len(8).unwrap_err();
    assert!(matches!(err, Error::State(_)));
}

#[test]
fn a_short_read_is_an_error_not_a_panic() {
    let bytes = [1u8, 2, 3];
    let mut src = SliceSource::new(&bytes);
    assert!(src.read_u64().is_err());
    assert_eq!(src.remaining(), 3, "a failed read consumes nothing");
    assert!(src.take(usize::MAX).is_err());
}

#[test]
fn invalid_utf8_in_a_string_is_rejected() {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.write_bytes(&[0xff, 0xfe]).unwrap();
    let err = SliceSource::new(&bytes).read_str().unwrap_err();
    assert!(matches!(err, Error::State(_)));
}

// -- determinism --------------------------------------------------------

#[test]
fn repeated_writes_are_byte_identical() {
    let mut w = StateWriter::new(demo_shape());
    w.chunk("/cpu0", "cpu.demo", 1)
        .unwrap()
        .write_u64(0x0123_4567_89ab_cdef)
        .unwrap();
    assert_eq!(w.to_vec().unwrap(), w.to_vec().unwrap());
}

#[test]
fn save_order_is_not_observable_in_the_output() {
    // The whole point of buffering and sorting: a parallel or reordered
    // save must not produce a different snapshot of the same state.
    assert_eq!(demo_snapshot(false), demo_snapshot(true));
}

#[test]
fn shape_building_order_is_not_observable_either() {
    let mut a = MachineShape::new();
    a.add_device("/b", "class.b").unwrap();
    a.add_device("/a", "class.a").unwrap();
    a.add_region("mem", "rom", 0x8000, 0x8000);
    a.add_region("mem", "ram", 0x0000, 0x0800);
    a.add_feature("z");
    a.add_feature("a");

    let mut b = MachineShape::new();
    b.add_device("/a", "class.a").unwrap();
    b.add_device("/b", "class.b").unwrap();
    b.add_region("mem", "ram", 0x0000, 0x0800);
    b.add_region("mem", "rom", 0x8000, 0x8000);
    b.add_feature("a");
    b.add_feature("z");
    // Adding the same region twice must not change the fingerprint.
    b.add_region("mem", "ram", 0x0000, 0x0800);

    assert_eq!(a, b);
    assert_eq!(
        StateWriter::new(a).to_vec().unwrap(),
        StateWriter::new(b).to_vec().unwrap()
    );
}

#[test]
fn decoding_and_re_encoding_reproduces_the_bytes() {
    // The canonical-form claim: exactly one valid encoding per snapshot.
    let bytes = demo_snapshot(false);
    let r = StateReader::new(&bytes).unwrap();
    let mut w = StateWriter::new(r.shape().clone());
    for info in r.chunks() {
        let (class, version, data) = r.load_raw(info.path).unwrap();
        w.raw_chunk(info.path, class, version, data).unwrap();
    }
    assert_eq!(w.to_vec().unwrap(), bytes);
}

/// A committed fixture: a v1 snapshot, byte for byte.
///
/// This pins the wire format. If a change to this module alters it, this
/// test fails and the change becomes a deliberate format decision — with a
/// [`FORMAT_VERSION`] bump — rather than a silent break of every snapshot
/// anyone has saved. It is also the fixture the cross-version load test
/// reads, per `ROADMAP.md` §4.5: a round-trip test can never exercise
/// migration, because it only ever writes what it can already read.
const FIXTURE_V1: &[u8] = &[
    0x52, 0x53, 0x45, 0x4d, 0x55, 0x53, 0x4e, 0x50, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x2f, 0x63, 0x70, 0x75, 0x30, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x63, 0x70, 0x75,
    0x2e, 0x64, 0x65, 0x6d, 0x6f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x05, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2f, 0x63, 0x70, 0x75, 0x30, 0x08, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x63, 0x70, 0x75, 0x2e, 0x64, 0x65, 0x6d, 0x6f, 0x01, 0x00, 0x00, 0x00, 0x03,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfc, 0xff, 0x24, 0x00,
];

/// The state the fixture holds, written the way v1 of `cpu.demo` wrote it:
/// a 16-bit PC and a flags byte.
fn write_fixture_v1() -> Vec<u8> {
    let mut shape = MachineShape::new();
    shape.add_device("/cpu0", "cpu.demo").unwrap();
    let mut w = StateWriter::new(shape);
    let mut c = w.chunk("/cpu0", "cpu.demo", 1).unwrap();
    c.write_u16(0xfffc).unwrap();
    c.write_u8(0x24).unwrap();
    w.to_vec().unwrap()
}

#[test]
fn the_wire_format_matches_its_committed_fixture() {
    assert_eq!(write_fixture_v1(), FIXTURE_V1);
}

// -- shape checking -----------------------------------------------------

#[test]
fn a_matching_shape_loads() {
    let bytes = demo_snapshot(false);
    let r = StateReader::new(&bytes).unwrap();
    r.check_shape(&demo_shape()).unwrap();
    assert!(r.diff_shape(&demo_shape()).is_empty());
}

#[test]
fn a_mismatched_shape_fails_with_a_diff_that_names_what_differs() {
    let bytes = demo_snapshot(false);
    let r = StateReader::new(&bytes).unwrap();

    // A machine that differs in every way the diff can describe.
    let mut machine = MachineShape::new();
    machine.add_device("/cpu0", "cpu.other").unwrap(); // class changed
    machine.add_device("/ppu", "nes.ppu").unwrap(); // extra device
    machine.add_region("mem", "ram", 0x2000, 0x0800); // region moved
    machine.add_region("io", "ports", 0x00, 0x100); // extra region
    machine.add_arch("demo16");
    // `/mem/ram` is missing, and feature `std` is missing.

    let diff = r.diff_shape(&machine);
    assert_eq!(diff.len(), 6, "{diff}");
    assert!(
        diff.differences()
            .contains(&ShapeDifference::DeviceMissing {
                path: "/mem/ram".to_string(),
                class: "mem.ram".to_string(),
            })
    );
    assert!(
        diff.differences()
            .contains(&ShapeDifference::DeviceClassChanged {
                path: "/cpu0".to_string(),
                snapshot_class: "cpu.demo".to_string(),
                machine_class: "cpu.other".to_string(),
            })
    );

    let err = r.check_shape(&machine).unwrap_err();
    let Error::State(text) = err else {
        panic!("wrong error variant");
    };
    // The message has to name the things, not just count them.
    assert!(text.contains("/mem/ram"), "{text}");
    assert!(text.contains("/ppu"), "{text}");
    assert!(text.contains("cpu.other"), "{text}");
    assert!(text.contains("mem/ram"), "{text}");
    assert!(text.contains("0x2000"), "{text}");
    assert!(text.contains("std"), "{text}");
    assert!(text.contains("io/ports"), "{text}");
}

#[test]
fn a_moved_region_reads_as_a_move_not_a_disappearance() {
    let mut snapshot = MachineShape::new();
    snapshot.add_region("mem", "ram", 0x0000, 0x0800);
    let mut machine = MachineShape::new();
    machine.add_region("mem", "ram", 0x1000, 0x0800);

    let diff = snapshot.diff(&machine);
    assert_eq!(diff.len(), 1);
    assert!(matches!(
        diff.differences()[0],
        ShapeDifference::RegionMoved { .. }
    ));
}

#[test]
fn a_long_diff_is_summarised_rather_than_dumped() {
    let mut machine = MachineShape::new();
    for i in 0..(MAX_DIFF_LINES + 10) {
        machine.add_device(&format!("/dev{i:03}"), "d").unwrap();
    }
    let diff = MachineShape::new().diff(&machine);
    let text = diff.to_string();
    assert_eq!(diff.len(), MAX_DIFF_LINES + 10);
    assert!(text.contains("and 10 more"), "{text}");
    assert_eq!(text.lines().count(), MAX_DIFF_LINES + 2);
}

#[test]
fn a_duplicate_instance_path_is_refused_by_the_shape() {
    let mut shape = MachineShape::new();
    shape.add_device("/cpu0", "cpu.demo").unwrap();
    assert!(shape.add_device("/cpu0", "cpu.other").is_err());
}

// -- chunks -------------------------------------------------------------

#[test]
fn a_buffered_snapshot_matches_its_encoding_without_copying_payloads() {
    let mut w = StateWriter::new(demo_shape());
    assert_eq!(w.encoded_len().unwrap(), w.to_vec().unwrap().len());
    w.raw_chunk("/mem/ram", "mem.ram", 1, &[0xab; 4096])
        .unwrap();
    w.raw_chunk("/cpu0", "cpu.demo", 1, &[]).unwrap();
    let bytes = w.to_vec().unwrap();
    assert_eq!(w.encoded_len().unwrap(), bytes.len());
    let buffered = w.reader();
    let parsed = StateReader::new(&bytes).unwrap();
    assert_eq!(buffered.shape(), parsed.shape());
    assert!(buffered.chunks().eq(parsed.chunks()));
    for info in buffered.chunks() {
        let load = |reader: &StateReader<'_>| {
            reader
                .load(info.path, info.class, info.version, &Migrations::new())
                .unwrap()
                .data()
                .to_vec()
        };
        assert_eq!(load(&buffered), load(&parsed));
        let chunk = buffered
            .load(info.path, info.class, info.version, &Migrations::new())
            .unwrap();
        assert_eq!(chunk.data().as_ptr(), w.chunks[info.path].data.as_ptr());
    }
}

#[test]
fn direct_payload_fills_match_write_bytes_and_undo_failed_appends() {
    let mut bytes = Vec::new();
    let mut expected = Vec::new();
    let mut w = ChunkWriter { buffer: &mut bytes };
    for len in [4097, 0, 3] {
        let data = alloc::vec![0x5a; len];
        w.write_bytes_with(len, |dst| {
            assert!(dst.iter().all(|&b| b == 0));
            dst.copy_from_slice(&data);
            Ok(())
        })
        .unwrap();
        expected.write_bytes(&data).unwrap();
        assert!(
            w.write_bytes_with(len, |dst| {
                dst.fill(0xff);
                Err(state_error("failed read".to_string()))
            })
            .is_err()
        );
        assert_eq!(w.len(), expected.len());
    }
    assert!(w.write_bytes_with(usize::MAX, |_| unreachable!()).is_err());
    assert_eq!(bytes, expected);
}

#[test]
fn chunks_round_trip_by_path() {
    let bytes = demo_snapshot(false);
    let r = StateReader::new(&bytes).unwrap();
    let keys: Vec<(&str, &str, u32)> = r.chunks().map(|c| (c.path, c.class, c.version)).collect();
    assert_eq!(
        keys,
        vec![("/cpu0", "cpu.demo", 1), ("/mem/ram", "mem.ram", 1)]
    );

    let chunk = r.load("/cpu0", "cpu.demo", 1, &Migrations::new()).unwrap();
    assert!(!chunk.migrated());
    assert!(matches!(chunk.data, Cow::Borrowed(_)), "no needless copy");
    let mut cr = chunk.reader();
    assert_eq!(cr.read_u16().unwrap(), 0xfffc);
    assert_eq!(cr.read_u8().unwrap(), 0b0010_0100);
    cr.end().unwrap();
}

#[test]
fn a_loader_that_stops_early_is_caught() {
    // Invariant 6's cheapest detector: a field added to `save` and
    // forgotten in `load` leaves bytes behind.
    let bytes = demo_snapshot(false);
    let r = StateReader::new(&bytes).unwrap();
    let chunk = r.load("/cpu0", "cpu.demo", 1, &Migrations::new()).unwrap();
    let mut cr = chunk.reader();
    assert_eq!(cr.read_u16().unwrap(), 0xfffc);
    let err = cr.end().unwrap_err();
    assert!(matches!(err, Error::State(_)));
}

#[test]
fn a_second_chunk_for_one_path_is_refused() {
    let mut w = StateWriter::new(demo_shape());
    w.chunk("/cpu0", "cpu.demo", 1).unwrap();
    assert!(w.chunk("/cpu0", "cpu.demo", 1).is_err());
    assert!(w.chunk("", "cpu.demo", 1).is_err());
}

#[test]
fn a_missing_chunk_says_what_is_there_instead() {
    let bytes = demo_snapshot(false);
    let r = StateReader::new(&bytes).unwrap();
    let err = r
        .load("/apu", "apu.demo", 1, &Migrations::new())
        .unwrap_err();
    let Error::State(text) = err else {
        panic!("wrong error variant");
    };
    assert!(text.contains("/apu"), "{text}");
    assert!(text.contains("/cpu0"), "{text}");
}

#[test]
fn a_chunk_written_by_a_different_class_is_refused() {
    let bytes = demo_snapshot(false);
    let r = StateReader::new(&bytes).unwrap();
    let err = r
        .load("/cpu0", "cpu.mos6502", 1, &Migrations::new())
        .unwrap_err();
    let Error::State(text) = err else {
        panic!("wrong error variant");
    };
    assert!(text.contains("cpu.mos6502"), "{text}");
    assert!(text.contains("cpu.demo"), "{text}");
}

#[test]
fn an_empty_snapshot_round_trips() {
    let w = StateWriter::new(MachineShape::new());
    assert!(w.is_empty());
    let bytes = w.to_vec().unwrap();
    let r = StateReader::new(&bytes).unwrap();
    assert_eq!(r.chunks().count(), 0);
    assert!(r.shape().is_empty());
    r.check_shape(&MachineShape::new()).unwrap();
}

// -- migration ----------------------------------------------------------

/// `cpu.demo` v1 -> v2: a cycle counter was added; old snapshots start at 0.
fn demo_v1_to_v2(src: &mut ChunkReader<'_>, dst: &mut Vec<u8>) -> Result<()> {
    let pc = src.read_u16()?;
    let flags = src.read_u8()?;
    dst.write_u16(pc)?;
    dst.write_u8(flags)?;
    dst.write_u32(0)?;
    Ok(())
}

/// `cpu.demo` v2 -> v3: the PC was widened to 32 bits.
fn demo_v2_to_v3(src: &mut ChunkReader<'_>, dst: &mut Vec<u8>) -> Result<()> {
    let pc = src.read_u16()?;
    let flags = src.read_u8()?;
    let cycles = src.read_u32()?;
    dst.write_u32(u32::from(pc))?;
    dst.write_u8(flags)?;
    dst.write_u32(cycles)?;
    Ok(())
}

fn demo_migrations() -> Migrations {
    let mut m = Migrations::new();
    m.register("cpu.demo", 1, demo_v1_to_v2).unwrap();
    m.register("cpu.demo", 2, demo_v2_to_v3).unwrap();
    m
}

#[test]
fn a_v1_fixture_loads_into_a_v2_build() {
    // The cross-version load §4.5 asks for, from the committed fixture.
    let r = StateReader::new(FIXTURE_V1).unwrap();
    let mut migrations = Migrations::new();
    migrations.register("cpu.demo", 1, demo_v1_to_v2).unwrap();

    let chunk = r.load("/cpu0", "cpu.demo", 2, &migrations).unwrap();
    assert!(chunk.migrated());
    assert_eq!(chunk.stored_version(), 1);
    assert_eq!(chunk.version(), 2);

    let mut cr = chunk.reader();
    assert_eq!(cr.read_u16().unwrap(), 0xfffc);
    assert_eq!(cr.read_u8().unwrap(), 0x24);
    assert_eq!(cr.read_u32().unwrap(), 0, "new field defaults");
    cr.end().unwrap();
}

#[test]
fn a_v1_fixture_walks_the_whole_chain_to_v3() {
    let r = StateReader::new(FIXTURE_V1).unwrap();
    let chunk = r.load("/cpu0", "cpu.demo", 3, &demo_migrations()).unwrap();
    assert_eq!((chunk.stored_version(), chunk.version()), (1, 3));
    let mut cr = chunk.reader();
    assert_eq!(cr.read_u32().unwrap(), 0x0000_fffc, "PC widened");
    assert_eq!(cr.read_u8().unwrap(), 0x24);
    assert_eq!(cr.read_u32().unwrap(), 0);
    cr.end().unwrap();
}

#[test]
fn a_hole_in_the_chain_names_the_gap_and_the_steps_that_exist() {
    let r = StateReader::new(FIXTURE_V1).unwrap();
    let mut migrations = Migrations::new();
    migrations.register("cpu.demo", 1, demo_v1_to_v2).unwrap();
    // No v2 -> v3 step registered.
    let err = r.load("/cpu0", "cpu.demo", 3, &migrations).unwrap_err();
    let Error::State(text) = err else {
        panic!("wrong error variant");
    };
    assert!(text.contains("v2 to v3"), "{text}");
    assert!(text.contains("v1->v2"), "{text}");
    assert!(text.contains("cpu.demo"), "{text}");
}

#[test]
fn a_chunk_from_a_newer_build_is_refused_rather_than_guessed_at() {
    let r = StateReader::new(FIXTURE_V1).unwrap();
    let err = r
        .load("/cpu0", "cpu.demo", 0, &demo_migrations())
        .unwrap_err();
    let Error::State(text) = err else {
        panic!("wrong error variant");
    };
    assert!(text.contains("never downgraded"), "{text}");
}

#[test]
fn a_migration_step_cannot_be_registered_twice() {
    let mut m = Migrations::new();
    m.register("cpu.demo", 1, demo_v1_to_v2).unwrap();
    assert!(m.register("cpu.demo", 1, demo_v1_to_v2).is_err());
    assert!(m.register("cpu.demo", u32::MAX, demo_v1_to_v2).is_err());
    assert_eq!(m.steps_for("cpu.demo"), vec![1]);
    assert!(m.steps_for("cpu.unknown").is_empty());
}

#[test]
fn a_migration_that_hits_truncated_input_fails_instead_of_panicking() {
    // Migrations are parsers too: they run on bytes from the same file.
    let mut shape = MachineShape::new();
    shape.add_device("/cpu0", "cpu.demo").unwrap();
    let mut w = StateWriter::new(shape);
    w.raw_chunk("/cpu0", "cpu.demo", 1, &[0x01]).unwrap(); // half a u16
    let bytes = w.to_vec().unwrap();
    let r = StateReader::new(&bytes).unwrap();
    let err = r.load("/cpu0", "cpu.demo", 2, &demo_migrations());
    assert!(matches!(err, Err(Error::State(_))));
}

// -- hostile input ------------------------------------------------------

#[test]
fn every_truncation_is_rejected_without_panicking() {
    // Fuzz-shaped: feed the parser every prefix of a valid snapshot. None
    // of them is a valid snapshot, and none may panic.
    let bytes = demo_snapshot(false);
    for len in 0..bytes.len() {
        let result = StateReader::new(&bytes[..len]);
        assert!(
            result.is_err(),
            "prefix of {len} byte(s) parsed as a snapshot"
        );
    }
    assert!(StateReader::new(&bytes).is_ok());
}

#[test]
fn every_single_byte_corruption_is_survived() {
    // Some corruptions land in a payload or a name and stay valid; the
    // requirement is not that they fail, it is that nothing panics and that
    // whatever comes back can be walked without panicking either.
    let original = demo_snapshot(false);
    for i in 0..original.len() {
        for mask in [0x01u8, 0x40, 0x80, 0xff] {
            let mut bytes = original.clone();
            bytes[i] ^= mask;
            let Ok(reader) = StateReader::new(&bytes) else {
                continue;
            };
            // Walk everything a caller would: keys, raw payloads, loads,
            // a shape diff, and a read off the front of each chunk.
            let _ = reader.diff_shape(&demo_shape()).to_string();
            for info in reader.chunks() {
                let _ = reader.load_raw(info.path).unwrap();
                let loaded = reader
                    .load(info.path, info.class, info.version, &Migrations::new())
                    .unwrap();
                let mut cr = loaded.reader();
                let _ = cr.read_u64();
                let _ = cr.read_str();
                let _ = cr.read_bool();
            }
        }
    }
}

#[test]
fn truncations_of_a_corrupt_snapshot_are_survived_too() {
    // Truncation and corruption combined, which is what a half-written file
    // on a full disk actually looks like.
    let original = demo_snapshot(false);
    for i in (0..original.len()).step_by(3) {
        let mut bytes = original.clone();
        bytes[i] ^= 0xff;
        for len in 0..bytes.len() {
            let _ = StateReader::new(&bytes[..len]);
        }
    }
}

#[test]
fn arbitrary_bytes_are_never_mistaken_for_a_snapshot() {
    assert!(StateReader::new(&[]).is_err());
    assert!(StateReader::new(&[0u8; 64]).is_err());
    assert!(StateReader::new(&[0xffu8; 4096]).is_err());
    let mut counting = Vec::new();
    for i in 0..1024u32 {
        counting.push((i % 251) as u8);
    }
    assert!(StateReader::new(&counting).is_err());
}

/// Hand-build a header so the tests can produce inputs the writer cannot.
fn handcrafted_header(format: u32, codec: u16, integrity: u16) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.write_all(&MAGIC).unwrap();
    bytes.write_u32(format).unwrap();
    bytes.write_u16(codec).unwrap();
    bytes.write_u16(integrity).unwrap();
    // An empty shape: no devices, regions, features or arches.
    for _ in 0..4 {
        bytes.write_seq_len(0).unwrap();
    }
    bytes
}

#[test]
fn the_header_is_checked_field_by_field() {
    let mut wrong_magic = handcrafted_header(FORMAT_VERSION, 0, 0);
    wrong_magic[0] = b'Q';
    wrong_magic.write_u8(TAG_END).unwrap();
    let Err(Error::State(text)) = StateReader::new(&wrong_magic) else {
        panic!("bad magic accepted");
    };
    assert!(text.contains("not a snapshot"), "{text}");

    let mut future = handcrafted_header(FORMAT_VERSION + 1, 0, 0);
    future.write_u8(TAG_END).unwrap();
    let Err(Error::State(text)) = StateReader::new(&future) else {
        panic!("future format accepted");
    };
    assert!(text.contains("container format"), "{text}");

    // The compcol seam: an old reader must say so, not parse garbage.
    let mut compressed = handcrafted_header(FORMAT_VERSION, Codec::ZSTD.0, 0);
    compressed.write_u8(TAG_END).unwrap();
    let Err(Error::State(text)) = StateReader::new(&compressed) else {
        panic!("unknown codec accepted");
    };
    assert!(text.contains("compcol"), "{text}");

    // The purecrypto seam, likewise.
    let mut signed = handcrafted_header(FORMAT_VERSION, 0, Integrity::BLAKE3.0);
    signed.write_u8(TAG_END).unwrap();
    let Err(Error::State(text)) = StateReader::new(&signed) else {
        panic!("unknown integrity scheme accepted");
    };
    assert!(text.contains("purecrypto"), "{text}");
}

#[test]
fn non_canonical_encodings_are_rejected() {
    // Chunks out of path order.
    let mut bytes = handcrafted_header(FORMAT_VERSION, 0, 0);
    for path in ["/b", "/a"] {
        bytes.write_u8(TAG_CHUNK).unwrap();
        bytes.write_str(path).unwrap();
        bytes.write_str("c").unwrap();
        bytes.write_u32(1).unwrap();
        bytes.write_bytes(&[]).unwrap();
    }
    bytes.write_u8(TAG_END).unwrap();
    let Err(Error::State(text)) = StateReader::new(&bytes) else {
        panic!("out-of-order chunks accepted");
    };
    assert!(text.contains("out of order"), "{text}");

    // The same path twice is the same rule: ascending means strictly.
    let mut bytes = handcrafted_header(FORMAT_VERSION, 0, 0);
    for _ in 0..2 {
        bytes.write_u8(TAG_CHUNK).unwrap();
        bytes.write_str("/a").unwrap();
        bytes.write_str("c").unwrap();
        bytes.write_u32(1).unwrap();
        bytes.write_bytes(&[]).unwrap();
    }
    bytes.write_u8(TAG_END).unwrap();
    assert!(StateReader::new(&bytes).is_err());

    // An unknown framing tag.
    let mut bytes = handcrafted_header(FORMAT_VERSION, 0, 0);
    bytes.write_u8(0x7f).unwrap();
    let Err(Error::State(text)) = StateReader::new(&bytes) else {
        panic!("unknown tag accepted");
    };
    assert!(text.contains("unknown chunk tag"), "{text}");

    // Trailing bytes after the end marker.
    let mut bytes = handcrafted_header(FORMAT_VERSION, 0, 0);
    bytes.write_u8(TAG_END).unwrap();
    bytes.write_all(b"junk").unwrap();
    let Err(Error::State(text)) = StateReader::new(&bytes) else {
        panic!("trailing bytes accepted");
    };
    assert!(text.contains("trailing"), "{text}");
}

#[test]
fn out_of_order_header_entries_are_rejected() {
    let mut bytes = Vec::new();
    bytes.write_all(&MAGIC).unwrap();
    bytes.write_u32(FORMAT_VERSION).unwrap();
    bytes.write_u16(0).unwrap();
    bytes.write_u16(0).unwrap();
    bytes.write_seq_len(2).unwrap();
    bytes.write_str("/b").unwrap();
    bytes.write_str("c").unwrap();
    bytes.write_str("/a").unwrap();
    bytes.write_str("c").unwrap();
    let Err(Error::State(text)) = StateReader::new(&bytes) else {
        panic!("out-of-order devices accepted");
    };
    assert!(text.contains("out of order"), "{text}");

    // Features, same rule.
    let mut bytes = Vec::new();
    bytes.write_all(&MAGIC).unwrap();
    bytes.write_u32(FORMAT_VERSION).unwrap();
    bytes.write_u16(0).unwrap();
    bytes.write_u16(0).unwrap();
    bytes.write_seq_len(0).unwrap();
    bytes.write_seq_len(0).unwrap();
    bytes.write_seq_len(2).unwrap();
    bytes.write_str("z").unwrap();
    bytes.write_str("a").unwrap();
    assert!(StateReader::new(&bytes).is_err());
}

#[test]
fn an_absurd_length_field_is_refused_before_anything_allocates() {
    let mut bytes = handcrafted_header(FORMAT_VERSION, 0, 0);
    bytes.write_u8(TAG_CHUNK).unwrap();
    bytes.write_str("/a").unwrap();
    bytes.write_str("c").unwrap();
    bytes.write_u32(1).unwrap();
    bytes.write_u64(u64::MAX).unwrap(); // payload length
    assert!(StateReader::new(&bytes).is_err());

    // A device count no input could satisfy.
    let mut bytes = Vec::new();
    bytes.write_all(&MAGIC).unwrap();
    bytes.write_u32(FORMAT_VERSION).unwrap();
    bytes.write_u16(0).unwrap();
    bytes.write_u16(0).unwrap();
    bytes.write_u64(u64::MAX / 2).unwrap();
    assert!(StateReader::new(&bytes).is_err());
}

#[test]
fn the_slice_source_reports_progress_honestly() {
    let bytes = [0u8; 8];
    let mut src = SliceSource::new(&bytes);
    assert_eq!((src.position(), src.remaining()), (0, 8));
    src.read_u32().unwrap();
    assert_eq!((src.position(), src.remaining()), (4, 4));
    assert!(src.read_u64().is_err());
    assert_eq!((src.position(), src.remaining()), (4, 4));
}

#[test]
fn a_sink_reference_is_a_sink() {
    // So a caller can keep its buffer and still pass it to `write_to`.
    let mut buf: Vec<u8> = Vec::new();
    let w = StateWriter::new(MachineShape::new());
    w.write_to(&mut &mut buf).unwrap();
    assert_eq!(buf, w.to_vec().unwrap());
}

#[test]
fn a_chunk_writer_reports_its_size() {
    let mut w = StateWriter::new(MachineShape::new());
    let mut c = w.chunk("/a", "c", 1).unwrap();
    assert!(c.is_empty());
    c.write_u32(0).unwrap();
    assert_eq!(c.len(), 4);
    assert_eq!(w.len(), 1);
}

#[test]
fn errors_are_all_the_state_variant() {
    // §4.5 errors go through `Error::State`, so a caller can match on one
    // thing rather than guess.
    let bytes = demo_snapshot(false);
    let candidates = [
        StateReader::new(&bytes[..4]).err(),
        StateReader::new(&bytes)
            .unwrap()
            .check_shape(&MachineShape::new())
            .err(),
        StateReader::new(&bytes)
            .unwrap()
            .load("/nope", "c", 1, &Migrations::new())
            .err(),
        MachineShape::new()
            .add_device("", "")
            .ok()
            .and(None::<Error>),
    ];
    for candidate in candidates.into_iter().flatten() {
        assert!(matches!(candidate, Error::State(_)), "{candidate:?}");
    }
}
