use super::*;

#[test]
fn width_sizes_and_masks_agree() {
    for w in [Width::U8, Width::U16, Width::U32, Width::U64] {
        assert_eq!(w.bits(), (w.bytes() * 8) as u32);
        assert_eq!(Width::from_bytes(w.bytes()), Some(w));
    }
    assert_eq!(Width::from_bytes(3), None);
    assert_eq!(Width::U8.mask(), 0xff);
    assert_eq!(Width::U64.mask(), u64::MAX);
}

#[test]
fn alignment() {
    assert!(Width::U32.is_aligned(0x1000));
    assert!(!Width::U32.is_aligned(0x1002));
    // Every address is aligned for a byte access.
    assert!(Width::U8.is_aligned(0x1001));
}

#[test]
fn load_respects_byte_order() {
    let bytes = [0x78, 0x56, 0x34, 0x12];
    assert_eq!(
        Endian::Little.load(&bytes, Width::U32).unwrap(),
        0x1234_5678
    );
    assert_eq!(Endian::Big.load(&bytes, Width::U32).unwrap(), 0x7856_3412);
    assert_eq!(Endian::Little.load(&bytes, Width::U16).unwrap(), 0x5678);
}

#[test]
fn store_round_trips_through_load() {
    for endian in [Endian::Little, Endian::Big] {
        for (width, value) in [
            (Width::U8, 0xa5u64),
            (Width::U16, 0xbeef),
            (Width::U32, 0xdead_beef),
            (Width::U64, 0x0123_4567_89ab_cdef),
        ] {
            let mut buf = [0u8; 8];
            endian.store(&mut buf, width, value).unwrap();
            assert_eq!(
                endian.load(&buf, width).unwrap(),
                value,
                "{endian:?} {width:?}"
            );
        }
    }
}

#[test]
fn a_short_buffer_is_a_bus_fault_not_a_panic() {
    let bytes = [0u8; 2];
    assert_eq!(
        Endian::Little.load(&bytes, Width::U32),
        Err(BusError::BadAccess)
    );
    let mut small = [0u8; 1];
    assert_eq!(
        Endian::Big.store(&mut small, Width::U64, 0),
        Err(BusError::BadAccess)
    );
}
