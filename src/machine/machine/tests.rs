use super::*;

#[test]
fn the_machine_chunk_paths_cannot_collide_with_a_device() {
    // Object names come from the resolver's identifier grammar, which has
    // no `/`. That is the whole reason the machine's own chunks are spelled
    // with one.
    assert!(CLOCK_PATH.starts_with('/'));
    assert!(WIRE_PATH.starts_with('/'));
}

/// The scheduler chunk grows by one instant when the machine stands
/// behind virtual time and by two after a declined round, so a snapshot
/// taken anywhere else keeps the bytes — and the state hash — it has
/// always had.
#[test]
fn the_scheduler_chunk_carries_where_the_machine_ran_to_only_when_it_differs() {
    use crate::sched::SchedulerConfig;
    use crate::state::SliceSource;

    let scheduler = || Scheduler::new(ClockForest::new(), SchedulerConfig::default());
    let at = |now: u64, reached: u64| SchedulerSnapshot {
        now: GlobalTime::from_nanos(now),
        reached: GlobalTime::from_nanos(reached),
        frontier: GlobalTime::from_nanos(reached),
        next_seq: 7,
        cursor: 0,
        events: Vec::new(),
    };
    let bytes = |snapshot: &SchedulerSnapshot| {
        let mut sched = scheduler();
        sched.restore(snapshot).unwrap();
        let mut out: Vec<u8> = Vec::new();
        save_sched(&sched, &mut out).unwrap();
        out
    };

    let level = bytes(&at(500_000, 500_000));
    let behind = bytes(&at(500_000, 78_000));
    // Sixteen bytes of instant, eight of sequence, eight of cursor, and an
    // empty event list: what this chunk was before the instant existed.
    assert_eq!(behind.len(), level.len() + 16);
    assert_eq!(behind[..level.len()], level[..]);

    // After a declined round: `reached` is level with `now` and the last
    // executed round ended before both (`Scheduler::frontier`). Both
    // instants are written, so the reader never has to guess which one a
    // lone trailing instant is.
    let declined_at = SchedulerSnapshot {
        frontier: GlobalTime::from_nanos(78_000),
        ..at(500_000, 500_000)
    };
    let declined = bytes(&declined_at);
    assert_eq!(declined.len(), level.len() + 32);
    assert_eq!(declined[..level.len()], level[..]);

    for (saved, snapshot) in [
        (&level, at(500_000, 500_000)),
        (&behind, at(500_000, 78_000)),
        (&declined, declined_at),
    ] {
        let mut sched = scheduler();
        let read = read_sched(sched.forest(), &mut SliceSource::new(saved)).unwrap();
        sched.validate_snapshot(&read.snapshot).unwrap();
        load_sched(&mut sched, read);
        assert_eq!(sched.snapshot(), snapshot);
    }
}

#[test]
fn the_state_hash_is_a_function_of_the_bytes() {
    let fnv1a = |bytes: &[u8]| {
        let mut hash = StateHash(0xcbf2_9ce4_8422_2325);
        hash.write_all(bytes).unwrap();
        hash.0
    };
    assert_eq!(fnv1a(b"abc"), 0xe71f_a219_0541_574b);
    assert_ne!(fnv1a(b"abc"), fnv1a(b"abd"));
    // An empty snapshot still hashes to the FNV offset basis rather than 0,
    // so "no state" and "hash not computed" are distinguishable.
    assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
}
