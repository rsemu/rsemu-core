use super::*;

#[test]
fn it_starts_near_zero_and_never_goes_backwards() {
    let clock = MonotonicClock::new();
    let first = clock.monotonic_nanos();
    // A second of slack: the assertion is "the origin is construction", not
    // a timing measurement, and a loaded CI box is allowed to be slow.
    assert!(first < 1_000_000_000, "{first}");
    let second = clock.monotonic_nanos();
    assert!(second >= first);
}

#[test]
fn it_is_the_trait_the_scheduler_asks_for() {
    fn takes(_: Box<dyn HostClock>) {}
    takes(Box::new(MonotonicClock::new()));
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MonotonicClock>();
}
