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
            assert_eq!(
                ram.update_value(offset, width, Endian::Little, |_| panic!("out of bounds")),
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

/// The word fill puts byte `o` of `word(o / 8)` at every offset `o`, however
/// the range is cut, and dirties exactly the pages it covers.
#[test]
fn a_word_fill_is_a_function_of_the_offset_alone() {
    const SIZE: u64 = 0x2000 + 5;
    let word = |k: u64| k.wrapping_mul(0x0101_0101_0101_0101) ^ 0x8040_2010_0804_0201;
    let byte = |o: u64| (word(o / 8) >> (8 * (o % 8))) as u8;
    for offset in [0u64, 1, 7, 8, 9, 0xff8, 0xfff, 0x1000, 0x1001] {
        for len in [0u64, 1, 7, 8, 9, 15, 16, 17, 0xfff, 0x1000, 0x1003] {
            let ram = RamStore::new(SIZE);
            ram.fill(0, SIZE, 0xee).expect("in range");
            ram.clear_dirty();
            let mut calls = Vec::new();
            ram.fill_with(offset, len, |k| {
                calls.push(k);
                word(k)
            })
            .expect("in range");
            let got = bytes_of(&ram);
            for (o, b) in got.iter().enumerate() {
                let o = o as u64;
                let want = if (offset..offset + len).contains(&o) {
                    byte(o)
                } else {
                    0xee
                };
                assert_eq!(*b, want, "byte {o:#x} of {len:#x} at {offset:#x}");
            }
            let want_calls: Vec<u64> = if len == 0 {
                Vec::new()
            } else {
                (offset / 8..=(offset + len - 1) / 8).collect()
            };
            assert_eq!(
                calls, want_calls,
                "{len:#x} at {offset:#x}: words asked for"
            );
            let want: Vec<u64> = if len == 0 {
                Vec::new()
            } else {
                (offset >> 12..=(offset + len - 1) >> 12).collect()
            };
            let mut pages = Vec::new();
            ram.for_each_dirty_page(|p| pages.push(p));
            assert_eq!(pages, want, "{len:#x} at {offset:#x}: dirty pages");
        }
    }
    let ram = RamStore::new(SIZE);
    assert_eq!(ram.fill_with(SIZE - 3, 4, word), Err(BusError::BadAccess));
    assert_eq!(ram.fill_with(u64::MAX, 2, word), Err(BusError::BadAccess));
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

/// Inject a plain store between the host load and compare-exchange. The
/// first attempt must lose and the callback must see the replacement on
/// retry. Unsupported updates must leave the fallback entirely to the caller.
#[test]
fn an_atomic_update_retries_or_leaves_the_word_untouched() {
    for width in WIDTHS {
        let mask = u64::MAX >> (64 - width.bits());
        let initial = 0x1234_5678_9abc_def0 & mask;
        let replacement = 0xfedc_ba98_7654_3210 & mask;
        for endian in ENDIANS {
            for offset in [0x40, 0x41] {
                let ram = RamStore::new(0x1000);
                ram.write_value(offset, width, initial, endian).unwrap();
                ram.clear_dirty();
                let mut attempts = 0;
                let old = ram
                    .update_value(offset, width, endian, |value| {
                        attempts += 1;
                        if attempts == 1 {
                            assert_eq!(value, initial);
                            ram.write_value(offset, width, replacement, endian).unwrap();
                            // Check the update's dirty mark independently.
                            ram.clear_dirty();
                        } else {
                            assert_eq!(value, replacement);
                        }
                        value + 1
                    })
                    .unwrap();
                let supported = width == Width::U8
                    || (cfg!(feature = "ram-wide")
                        && offset == 0x40
                        && (width != Width::U64
                            || cfg!(any(target_pointer_width = "64", target_arch = "wasm32"))));
                if supported {
                    assert_eq!(
                        old,
                        Some(replacement),
                        "{width:?} {endian:?} at {offset:#x}"
                    );
                    assert!(attempts >= 2);
                    assert_eq!(ram.read_value(offset, width, endian), Ok(replacement + 1));
                    assert!(ram.is_page_dirty(0));
                } else {
                    assert_eq!(old, None, "{width:?} {endian:?} at {offset:#x}");
                    assert_eq!(attempts, 0);
                    assert_eq!(ram.read_value(offset, width, endian), Ok(initial));
                    assert!(!ram.is_page_dirty(0));
                }
            }
        }
    }
}

/// Race both the value and slice APIs at each supported width. Each load
/// must see either the old or the new word. Start both threads together
/// and give the reader a fixed workload, so it cannot skip all its loads
/// even when the host runs the writer to completion first.
#[cfg(all(feature = "std", feature = "ram-wide", not(target_family = "wasm")))]
#[test]
fn an_aligned_store_is_never_seen_in_pieces() {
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
            let start = std::sync::Barrier::new(2);
            let torn = std::thread::scope(|scope| {
                let reader = scope.spawn(|| {
                    let mut torn = 0u64;
                    start.wait();
                    for _ in 0..ROUNDS {
                        let v = ram.read_value(0x40, width, endian).expect("in range");
                        torn += u64::from(v != 0 && v != ones);
                        let mut bytes = [0u8; 8];
                        let word = &mut bytes[..width.bytes() as usize];
                        ram.read_at(0x40, word).expect("in range");
                        torn += u64::from(
                            !word.iter().all(|&b| b == 0) && !word.iter().all(|&b| b == 0xff),
                        );
                    }
                    torn
                });
                start.wait();
                for _ in 0..ROUNDS {
                    ram.write_value(0x40, width, ones, endian)
                        .expect("in range");
                    ram.write_at(0x40, &[0; 8][..width.bytes() as usize])
                        .expect("in range");
                }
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
    const ROUNDS: u64 = 100_000;
    let ram = RamStore::new(0x1000);
    let start = std::sync::Barrier::new(2);
    let strange = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut strange = 0u64;
            start.wait();
            for _ in 0..ROUNDS {
                let v = ram
                    .read_value(0x80, Width::U64, Endian::Little)
                    .expect("in range");
                strange += u64::from(v.to_le_bytes().iter().any(|&b| b != 0 && b != 0xff));
            }
            strange
        });
        start.wait();
        for round in 0..ROUNDS {
            let byte = if round & 1 == 0 { 0xff } else { 0 };
            ram.write_u8(0x80 + (round % 8), byte).expect("in range");
        }
        reader.join().expect("the reader does not panic")
    });
    assert_eq!(strange, 0, "a byte nobody stored");
}

#[test]
fn paired_exclusives_keep_address_order_in_both_byte_orders() {
    for endian in ENDIANS {
        for width in [Width::U32, Width::U64] {
            let ram = RamStore::new(16);
            let first = [0x0123_4567, 0x89ab_cdef];
            let second = [0xaabb_ccdd, 0x1020_3040];
            assert_eq!(
                ram.store_exclusive_pair(0, width, endian, [0; 2], first),
                Ok(true)
            );
            assert_eq!(
                ram.store_exclusive_pair(0, width, endian, first, second),
                Ok(true)
            );
            let expected = second
                .into_iter()
                .flat_map(|value| spelled(value, width, endian))
                .collect::<Vec<_>>();
            assert_eq!(&bytes_of(&ram)[..expected.len()], expected);
        }
    }
}

#[test]
fn bulk_dirty_ranges_merge_at_word_edges_and_clip_to_the_store() {
    for pages in [0u64, 1, 63, 64, 65, 127, 128, 129, 247] {
        let ram = RamStore::with_page_bits((pages * 2).saturating_sub(1), 1);
        for first in [0u64, 1, 63, 64, 65, 127, 128, 191, 257, u64::MAX] {
            for len in [0u64, 1, 2, 63, 64, 65, 130, u64::MAX] {
                ram.clear_dirty();
                ram.mark_dirty(35, 2);
                ram.mark_dirty(first.saturating_mul(2), len.saturating_mul(2));
                ram.mark_dirty(first.saturating_mul(2), len.saturating_mul(2));
                let expected: Vec<_> = (0..pages)
                    .filter(|&page| {
                        (17..19).contains(&page) || (page >= first && page - first < len)
                    })
                    .collect();
                let mut marked = Vec::new();
                ram.for_each_dirty_page(|page| marked.push(page));
                assert_eq!(marked, expected, "{pages} pages, {first}+{len}");
                assert_eq!(ram.dirty_page_count(), expected.len() as u64);
                assert!(!ram.is_page_dirty(pages), "padding bit");
            }
        }
    }
}

#[test]
fn dirty_ranges_are_maximal_byte_intervals_and_a_visit_is_read_only() {
    for pages in [0u64, 1, 2, 63, 64, 65, 128, 129, 319, 320, 321] {
        let len = (pages * 8).saturating_sub(3);
        let ram = RamStore::with_page_bits(len, 3);
        for mask in [
            0,
            1,
            3,
            0xaaaa_aaaa_aaaa_aaaa,
            u64::MAX,
            0xf080_001f_ffff_0007,
        ] {
            ram.clear_dirty();
            for p in 0..pages {
                if mask & (1u64 << (p % 64)) != 0 {
                    ram.mark_dirty(p * 8 + 1, 1);
                }
            }
            // Leave a whole empty word and one more clean page between runs.
            for p in 128..193 {
                ram.take_page_dirty(p);
            }
            let mut expected: Vec<::core::ops::Range<u64>> = Vec::new();
            ram.for_each_dirty_page(|p| {
                let start = p * 8;
                let end = (start + 8).min(len);
                match expected.last_mut() {
                    Some(run) if run.end == start => run.end = end,
                    _ => expected.push(start..end),
                }
            });
            for _ in 0..2 {
                let mut got = Vec::new();
                ram.for_each_dirty_range(|range| got.push(range));
                assert_eq!(got, expected, "{pages} pages, mask {mask:#x}");
            }
        }
    }
    let ram = RamStore::with_page_bits(6144, 12);
    ram.mark_dirty(4095, 2);
    let mut ranges = Vec::new();
    ram.for_each_dirty_range(|range| ranges.push(range));
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0], 0..6144);
    ram.clear_dirty();
    ram.for_each_dirty_range(|_| panic!("cleared log yielded bytes"));
}

#[test]
fn dirty_ranges_match_all_twelve_bit_patterns_across_a_word_boundary() {
    let ram = RamStore::with_page_bits(139, 1);
    for mask in 0..4096u64 {
        ram.clear_dirty();
        for bit in 0..12 {
            if mask & (1 << bit) != 0 {
                ram.mark_dirty((58 + bit) * 2, 1);
            }
        }
        let mut seen = 0;
        let mut last_end = 0;
        ram.for_each_dirty_range(|run| {
            assert!(last_end < run.start && run.start < run.end);
            assert!(run.start >= 116 && run.end <= 139);
            last_end = run.end;
            assert_eq!(run.start % 2, 0);
            assert!(run.end.is_multiple_of(2) || run.end == 139);
            for offset in run.step_by(2) {
                seen |= 1 << (offset / 2 - 58);
            }
        });
        assert_eq!(seen, mask);
    }
}
