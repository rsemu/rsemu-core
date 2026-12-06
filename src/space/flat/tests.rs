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
