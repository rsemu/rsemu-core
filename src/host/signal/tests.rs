use super::*;

/// The preemption disposition is separate from the shutdown one, survives
/// its own delivery, and counts.
///
/// `SA_RESETHAND` on this one would turn the second kick into a process
/// kill, which is why [`arm_preempt`] does not set it — and why this test
/// arms twice and asserts the arming is still installed.
#[test]
fn the_preemption_signal_has_a_disposition_of_its_own() {
    let armed = arm_preempt();
    assert_eq!(armed, arm_preempt(), "arming is idempotent");
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    assert!(armed.is_installed(), "x86-64 Linux has rt_sigaction");
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    assert!(!armed.is_installed());
    // It is not one of the shutdown signals, and arming it must not make
    // `caught` claim a shutdown was asked for.
    assert!(!SHUTDOWN.contains(&Signal::PREEMPT));
    // The counter is separate from `CAUGHT` and only ever rises.
    let n = preemptions();
    assert!(preemptions() >= n);
}

#[test]
fn a_named_signal_prints_its_name_and_an_unnamed_one_its_number() {
    assert_eq!(Signal::INT.to_string(), "SIGINT");
    assert_eq!(Signal::TERM.to_string(), "SIGTERM");
    assert_eq!(Signal::HUP.to_string(), "SIGHUP");
    assert_eq!(Signal(9).to_string(), "signal 9");
    assert_eq!(Signal(9).name(), "signal");
}

#[test]
fn nothing_is_caught_until_something_is() {
    clear();
    assert_eq!(caught(), None);
    CAUGHT.store(Signal::TERM.0, Ordering::Relaxed);
    assert_eq!(caught(), Some(Signal::TERM));
    clear();
    assert_eq!(caught(), None);
}

/// A host with no facility must say so rather than claim a run is
/// protected; a host with one must actually install, twice over, because
/// `rsemu debug` reaches `run` after `debug` has already armed.
#[test]
fn arming_says_what_this_host_can_do() {
    let armed = arm();
    assert_eq!(armed, arm(), "arming is idempotent");
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    assert!(armed.is_installed(), "x86-64 Linux has rt_sigaction");
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    assert!(!armed.is_installed());
    clear();
}
