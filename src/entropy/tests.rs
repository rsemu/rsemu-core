use super::*;

#[test]
fn each_kind_of_draw_moves_its_own_counts() {
    let m = EntropyMeter::new();
    m.deliver(4);
    m.deliver(4);
    m.consume(32);
    m.record(32, 32);
    assert_eq!(
        m.read(),
        EntropyReading {
            draws: 4,
            delivered: 40,
            internal: 64
        }
    );
}

#[test]
fn eight_bits_make_one_delivered_byte() {
    let m = EntropyMeter::new();
    for n in 1..=17u64 {
        m.deliver_bit();
        assert_eq!(m.draws(), n);
        assert_eq!(m.delivered(), n / 8);
    }
    assert_eq!(m.internal(), 0);
}

#[test]
fn the_export_round_trips_and_answers_only_its_own_id() {
    let m = Arc::new(EntropyMeter::new());
    let export = m.answer(ExportId::ENTROPY_METER).expect("published");
    let back = EntropyMeter::from_export(&export).expect("an entropy meter");
    assert!(Arc::ptr_eq(&m, &back), "the same meter, not a copy");
    back.deliver(4);
    assert_eq!(m.delivered(), 4);
    assert!(m.answer(ExportId::TIMEBASE).is_none());
    assert!(EntropyMeter::from_export(&Export::Cell(Arc::new(AtomicU64::new(0)))).is_none());
}
