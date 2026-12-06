use super::*;
use alloc::sync::Arc;
use alloc::vec::Vec;

// The harness links `std` whatever the feature set says, and two tests here
// need it whatever the feature set says too: the one that puts a `static
// Global` under real thread pressure, and the one that reads the crate's
// own source. Both exist because *tests* are threaded — the mistake they
// guard is invisible to a build that only ever runs a machine — so naming
// `std::thread` here is the seam testing itself, not `core/` reaching for
// the host.
#[cfg(not(feature = "std"))]
extern crate std;

#[cfg(all(
    feature = "std",
    any(not(target_family = "wasm"), feature = "wasm-threads")
))]
use ::core::sync::atomic::{AtomicUsize, Ordering};

/// Every core type is `Send + Sync` from phase 1 (`ROADMAP.md` §0). This is
/// a compile-time claim, so the test body is the instantiation.
fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn the_seam_is_send_and_sync_on_every_backend() {
    assert_send_sync::<Global<u64>>();
    assert_send_sync::<single::Mutex<u64>>();
    assert_send_sync::<single::RwLock<u64>>();
    assert_send_sync::<single::Once>();
    assert_send_sync::<single::Pool>();
    assert_send_sync::<single::Handle<u64>>();
    #[cfg(all(
        feature = "std",
        any(not(target_family = "wasm"), feature = "wasm-threads")
    ))]
    {
        assert_send_sync::<native_std::Mutex<u64>>();
        assert_send_sync::<native_std::RwLock<u64>>();
        assert_send_sync::<native_std::Once>();
        assert_send_sync::<native_std::Pool>();
        assert_send_sync::<native_std::Handle<u64>>();
    }
}

#[test]
fn the_selected_backend_names_itself() {
    // A build that cannot say which backend it is cannot report a
    // determinism divergence usefully.
    assert_eq!(BACKEND.is_threaded(), BACKEND != Backend::Single);
    #[cfg(all(
        feature = "std",
        any(not(target_family = "wasm"), feature = "wasm-threads")
    ))]
    assert_eq!(BACKEND, Backend::NativeStd);
    #[cfg(not(all(
        feature = "std",
        any(not(target_family = "wasm"), feature = "wasm-threads")
    )))]
    assert_eq!(BACKEND, Backend::Single);
}

/// The runtime probe, as a tripwire rather than as the selector.
///
/// Nothing stable tells the compiler whether a wasm target has threads, so
/// `wasm-threads` is a claim the build makes and a claim can be wrong in
/// two directions. One direction is harmless: claim threads on a host that
/// has none and the pool spawns nothing, reports zero workers and runs jobs
/// inline, which is `single` by another name. The other direction is the
/// defect this test exists for — a host that really does hand back a
/// thread, running the backend that treats a contended lock as a deadlock
/// and panics inside `BusLock::acquire` the moment two guest cores meet.
/// That went unnoticed for the whole life of the target because nothing
/// ever ran on it.
///
/// Asking is the only way to know, and asking is cheap and total:
/// `Builder::spawn` returns `Err(Unsupported)` on `wasm32-wasip1` and
/// `Ok` on `wasm32-wasip1-threads`. It never panics, so the probe is safe
/// to run anywhere — and it runs *here*, in a test, rather than in `Pool`,
/// because CI is the enforcement and a shipped build should not spend a
/// thread proving a `cfg`.
#[cfg(all(feature = "std", target_family = "wasm"))]
#[test]
fn a_threaded_wasm_host_must_not_be_running_single() {
    let spawned = std::thread::Builder::new().spawn(|| ()).map(|h| h.join());
    if spawned.is_ok() {
        assert!(
            BACKEND.is_threaded(),
            "this host spawned a thread and this build selected `{BACKEND}`: \
                 build it with the `wasm-threads` feature, or two guest cores \
                 will panic in `single::Mutex::lock` the first time they \
                 contend for a bus lock"
        );
    }
}

// -- Lock ranks ---------------------------------------------------------

#[test]
fn the_ladder_is_strictly_ordered_outermost_first() {
    // The ladder is a claim about the machine's call graph; if the numbers
    // ever stop agreeing with the documented order, the assertion it drives
    // is enforcing something nobody meant.
    let ladder = [
        LockRank::MACHINE,
        LockRank::TOPOLOGY,
        LockRank::SCHED,
        LockRank::BUS,
        LockRank::BUS_LOCK,
        LockRank::DEVICE,
        LockRank::WIRE,
        LockRank::POOL,
        LockRank::LEAF,
    ];
    for pair in ladder.windows(2) {
        assert!(
            pair[0] < pair[1],
            "{:?} must precede {:?}",
            pair[0],
            pair[1]
        );
    }
    assert!(LockRank::UNCHECKED < LockRank::MACHINE);
    assert!(ladder.iter().all(|rank| rank.name().is_some()));
    assert!(LockRank::new(0x1234).name().is_none());
    // A name is how a violation panic identifies the rung it caught, so
    // two rungs answering to one name is a diagnostic that misleads —
    // which is easy to write by accident when a rung is inserted between
    // two existing ones by copying the line above it.
    for (i, a) in ladder.iter().enumerate() {
        for b in &ladder[i + 1..] {
            assert_ne!(a.name(), b.name(), "{a:?} and {b:?} share a name");
        }
    }
}

#[cfg(debug_assertions)]
#[test]
fn holding_a_rank_forbids_that_rank_and_every_coarser_one() {
    assert_eq!(held_rank(), None);
    let outer = LockRank::TOPOLOGY.enter();

    assert!(violates_lock_order(LockRank::MACHINE), "coarser");
    assert!(violates_lock_order(LockRank::TOPOLOGY), "the same rank");
    assert!(!violates_lock_order(LockRank::DEVICE), "finer");
    assert!(!violates_lock_order(LockRank::UNCHECKED), "exempt");
    assert_eq!(held_rank(), Some(LockRank::TOPOLOGY));

    let inner = LockRank::DEVICE.enter();
    assert_eq!(held_rank(), Some(LockRank::DEVICE));

    // Guards may be released out of order: dropping the *outer* one first
    // must leave the inner rank held, not the other way round.
    drop(outer);
    assert_eq!(held_rank(), Some(LockRank::DEVICE));
    drop(inner);
    assert_eq!(held_rank(), None);
}

#[cfg(debug_assertions)]
#[test]
fn a_leaf_holds_nothing_under_it_not_even_another_leaf() {
    // The default rank is a leaf precisely so that nesting has to be
    // declared. Two unrelated `Mutex::new` locks held at once is the mistake
    // this catches.
    let leaf = LockRank::LEAF.enter();
    assert!(violates_lock_order(LockRank::LEAF));
    assert!(violates_lock_order(LockRank::DEVICE));
    drop(leaf);
}

#[cfg(debug_assertions)]
#[test]
fn unchecked_ranks_neither_record_nor_check() {
    let a = LockRank::UNCHECKED.enter();
    assert_eq!(held_rank(), None, "an exempt rank is not recorded");
    let b = LockRank::UNCHECKED.enter();
    assert_eq!(held_rank(), None);
    drop((a, b));
}

#[cfg(debug_assertions)]
#[test]
fn a_try_lock_records_its_rank_without_checking_the_order() {
    // A non-blocking acquisition cannot join a deadlock cycle, so it is
    // allowed out of order — but a blocking acquire underneath it must
    // still be checked, which requires it to have been recorded.
    let fine = LockRank::DEVICE.enter();
    let out_of_order = LockRank::BUS.enter_nonblocking();
    assert_eq!(held_rank(), Some(LockRank::DEVICE));
    assert!(violates_lock_order(LockRank::BUS));
    drop((out_of_order, fine));
    assert_eq!(held_rank(), None);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "lock order violation")]
fn acquiring_out_of_order_panics_naming_both_ranks() {
    let _device = LockRank::DEVICE.enter();
    let _bus = LockRank::BUS.enter();
}

#[cfg(not(debug_assertions))]
#[test]
fn rank_tracking_costs_nothing_in_release() {
    let _held = LockRank::DEVICE.enter();
    assert_eq!(held_rank(), None);
    assert!(!violates_lock_order(LockRank::MACHINE));
}

/// One suite, run against every backend compiled into this build.
///
/// `ROADMAP.md` §4.7 requires `single` and `native-std` to be observably
/// identical; the only way to hold that line is to write the observations
/// once. Everything in here is single-threaded on purpose — that is the
/// intersection where both backends must agree exactly.
macro_rules! backend_suite {
    ($name:ident, $backend:path) => {
        mod $name {
            use super::assert_send_sync;
            use ::core::sync::atomic::{AtomicUsize, Ordering};
            use alloc::sync::Arc;
            use alloc::vec::Vec;
            use $backend as sync;
            use $crate::core::sync::{LockRank, held_rank, violates_lock_order};

            #[test]
            fn a_guard_is_exclusive_and_releases_on_drop() {
                let cell = sync::Mutex::new(7u32);
                {
                    let mut guard = cell.lock();
                    *guard += 1;
                    assert!(
                        cell.try_lock().is_none(),
                        "a held lock must refuse a second acquisition"
                    );
                }
                assert_eq!(*cell.lock(), 8);
                assert_eq!(cell.into_inner(), 8);
            }

            #[test]
            fn try_lock_is_the_portable_reentrancy_probe() {
                // The re-entrancy contract needs a way to ask "am I already
                // inside my own critical section?" that neither blocks nor
                // panics, on every backend. This is it.
                let state = sync::Mutex::new(0u8);
                let outer = state.try_lock().expect("uncontended");
                assert!(state.try_lock().is_none());
                drop(outer);
                assert!(state.try_lock().is_some());
            }

            #[test]
            fn rwlock_shares_readers_and_excludes_a_writer() {
                let cell = sync::RwLock::new(5u32);
                {
                    // Two readers at once, from one thread: `try_read` so
                    // that the rank check (which forbids re-entering a
                    // blocking acquire) is not what is under test.
                    let a = cell.try_read().expect("first reader");
                    let b = cell.try_read().expect("second reader");
                    assert_eq!(*a + *b, 10);
                    assert!(cell.try_write().is_none(), "a reader excludes a writer");
                }
                {
                    let mut w = cell.try_write().expect("uncontended");
                    *w = 6;
                    assert!(cell.try_read().is_none(), "a writer excludes a reader");
                }
                assert_eq!(*cell.read(), 6);
            }

            #[test]
            fn once_runs_exactly_once() {
                let once = sync::Once::new();
                let mut runs = 0u32;
                assert!(!once.is_completed());
                once.call_once(|| runs += 1);
                once.call_once(|| runs += 1);
                assert_eq!(runs, 1);
                assert!(once.is_completed());
            }

            #[test]
            fn joining_in_submission_order_is_deterministic() {
                // Completion order is a property of the thread count;
                // *join* order is a property of the caller. Only the second
                // may be relied on, and it must be identical on every
                // backend or no state hash ever matches.
                let pool = sync::Pool::new(4);
                let handles: Vec<_> = (0..16u64).map(|i| pool.submit(move || i * i)).collect();
                let results: Vec<u64> = handles.into_iter().map(|h| h.join()).collect();
                let expected: Vec<u64> = (0..16u64).map(|i| i * i).collect();
                assert_eq!(results, expected);
            }

            #[test]
            fn dropped_handles_still_run_and_quiesce_waits_for_them() {
                // Fire-and-forget is the common case for background work
                // (tier-up, snapshot compression). Dropping the handle
                // detaches the job; it does not cancel it.
                let pool = sync::Pool::new(3);
                let done = Arc::new(AtomicUsize::new(0));
                for _ in 0..32 {
                    let done = Arc::clone(&done);
                    // The handle dies at the end of this statement.
                    pool.submit(move || done.fetch_add(1, Ordering::SeqCst));
                }
                pool.quiesce();
                assert_eq!(done.load(Ordering::SeqCst), 32);
            }

            #[test]
            fn a_zero_worker_pool_runs_jobs_inline() {
                // The deterministic threading mode, available without
                // changing backend: `workers()` reports what really exists,
                // and zero means "on the caller's thread".
                let pool = sync::Pool::new(0);
                assert_eq!(pool.workers(), 0);
                assert_eq!(pool.requested_workers(), 0);
                let handle = pool.submit(|| 42u8);
                assert!(
                    handle.is_finished(),
                    "an inline job is done before submit returns"
                );
                assert_eq!(handle.join(), 42);
            }

            #[test]
            fn ranked_locks_nest_in_ladder_order() {
                let outer = sync::Mutex::with_rank(LockRank::TOPOLOGY, 1u32);
                let inner = sync::Mutex::with_rank(LockRank::DEVICE, 2u32);
                let a = outer.lock();
                let b = inner.lock();
                assert_eq!(*a + *b, 3);
                assert_eq!(outer.rank(), LockRank::TOPOLOGY);
                assert_eq!(inner.rank(), LockRank::DEVICE);
                #[cfg(debug_assertions)]
                assert_eq!(held_rank(), Some(LockRank::DEVICE));
            }

            #[cfg(debug_assertions)]
            #[test]
            #[should_panic(expected = "lock order violation")]
            fn nesting_against_the_ladder_panics() {
                let bus = sync::Mutex::with_rank(LockRank::BUS, 0u32);
                let sched = sync::Mutex::with_rank(LockRank::SCHED, 0u32);
                let _inner = bus.lock();
                let _outer = sched.lock();
            }

            #[cfg(debug_assertions)]
            #[test]
            #[should_panic(expected = "lock order violation")]
            fn recursive_locking_is_caught_as_an_order_violation() {
                // Uniform across backends: `single` would panic on the flag
                // and `native-std` would deadlock, but the rank check fires
                // first on both, so the diagnosis is the same everywhere.
                let device = sync::Mutex::with_rank(LockRank::DEVICE, 0u32);
                let _first = device.lock();
                let _second = device.lock();
            }

            #[test]
            fn a_lock_releases_its_rank_when_the_guard_drops() {
                let device = sync::Mutex::with_rank(LockRank::DEVICE, 0u32);
                {
                    let _held = device.lock();
                    assert!(violates_lock_order(LockRank::DEVICE) == cfg!(debug_assertions));
                }
                assert!(!violates_lock_order(LockRank::DEVICE));
                assert_eq!(held_rank(), None);
            }

            #[test]
            fn the_state_hash_does_not_depend_on_the_worker_count() {
                // `ROADMAP.md` §0: whatever the thread count, background
                // work never changes guest-visible results. A workload
                // whose answer moved with `workers` would be reporting a
                // race, and this is the cheapest place to notice one.
                let baseline = state_hash(0);
                for workers in [1, 2, 4, 7] {
                    assert_eq!(state_hash(workers), baseline, "with {workers} workers");
                }
            }

            #[test]
            fn types_are_send_and_sync() {
                assert_send_sync::<sync::Mutex<u64>>();
                assert_send_sync::<sync::RwLock<u64>>();
                assert_send_sync::<sync::Pool>();
            }

            /// A miniature machine: shared state, background jobs, and a
            /// one-time init, reduced to a state hash.
            ///
            /// The equivalence test below runs this under both backends and
            /// compares. Nothing in it may depend on completion order —
            /// that is exactly the discipline `ROADMAP.md` §4.7 demands of
            /// a device that wants to keep its state hash.
            pub(super) fn state_hash(workers: usize) -> u64 {
                let ready = sync::Once::new();
                let seed = sync::RwLock::with_rank(LockRank::MACHINE, 0u64);
                ready.call_once(|| *seed.write() = 0x9e37_79b9_7f4a_7c15);
                let base = *seed.read();

                let pool = sync::Pool::new(workers);
                let accumulator = Arc::new(sync::Mutex::with_rank(LockRank::DEVICE, 0u64));

                let handles: Vec<_> = (0..24u64)
                    .map(|i| {
                        let accumulator = Arc::clone(&accumulator);
                        pool.submit(move || {
                            let step = base.wrapping_mul(i.wrapping_add(1)) ^ (i << 7);
                            // Commutative under the lock, so the result does
                            // not depend on which worker got there first.
                            let mut acc = accumulator.lock();
                            *acc = acc.wrapping_add(step);
                            step
                        })
                    })
                    .collect();

                let mut hash = base;
                for handle in handles {
                    hash = hash.rotate_left(7) ^ handle.join();
                }
                pool.quiesce();
                hash ^ *accumulator.lock()
            }
        }
    };
}

backend_suite!(single_backend, crate::core::sync::single);
#[cfg(all(
    feature = "std",
    any(not(target_family = "wasm"), feature = "wasm-threads")
))]
backend_suite!(native_std_backend, crate::core::sync::native_std);

/// The §4.7 requirement, in miniature: the same workload, the same answer,
/// under both backends in the same binary.
#[cfg(all(
    feature = "std",
    any(not(target_family = "wasm"), feature = "wasm-threads")
))]
#[test]
fn single_and_native_std_agree_on_the_state_hash() {
    for workers in [0, 1, 4] {
        assert_eq!(
            single_backend::state_hash(workers),
            native_std_backend::state_hash(workers),
            "backends diverged with {workers} workers"
        );
    }
}

// -- `single`-specific reference semantics ------------------------------

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "lock order violation"))]
#[cfg_attr(not(debug_assertions), should_panic(expected = "recursive lock"))]
fn single_reports_a_recursive_lock_instead_of_hanging() {
    // The reason `single` is the reference: a threaded backend can only
    // hang here, and a hang is not a test failure anyone can read.
    let device = single::Mutex::new(0u32);
    let _first = device.lock();
    let _second = device.lock();
}

#[test]
#[should_panic(expected = "recursive lock")]
fn single_catches_a_job_that_re_enters_its_submitters_critical_section() {
    // The re-entrancy contract, enforced: the job runs inline at `submit`,
    // so taking the lock the submitter still holds is caught here rather
    // than becoming a rare deadlock on a threaded host. `UNCHECKED` keeps
    // the rank machinery out of it so the *inline execution* is what the
    // test is about.
    let pool = single::Pool::new(0);
    let state = Arc::new(single::Mutex::with_rank(LockRank::UNCHECKED, 0u32));
    let held = state.lock();
    let inner = Arc::clone(&state);
    let _ = pool.submit(move || *inner.lock());
    drop(held);
}

#[test]
fn single_serialises_submissions_completely() {
    // Under `single` the pool is a strict evaluator: submission order *is*
    // execution order, which is what makes it the deterministic runner.
    let pool = single::Pool::new(8);
    assert_eq!(pool.workers(), 0, "`single` has no workers to report");
    assert_eq!(pool.requested_workers(), 8, "but it remembers the request");
    let order = Arc::new(single::Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for i in 0..8u64 {
        let order = Arc::clone(&order);
        handles.push(pool.submit(move || {
            order.lock().push(i);
            i
        }));
    }
    assert_eq!(*order.lock(), (0..8u64).collect::<Vec<_>>());
    assert!(handles.iter().all(single::Handle::is_finished));
}

// -- `native-std`-specific threading ------------------------------------

#[cfg(all(
    feature = "std",
    any(not(target_family = "wasm"), feature = "wasm-threads")
))]
mod threaded {
    use super::*;
    use std::thread;

    #[test]
    fn a_mutex_actually_excludes_across_worker_threads() {
        let pool = native_std::Pool::new(4);
        assert_eq!(pool.workers(), 4);
        let counter = Arc::new(native_std::Mutex::new(0u64));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let counter = Arc::clone(&counter);
                pool.submit(move || {
                    for _ in 0..2_000 {
                        *counter.lock() += 1;
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join();
        }
        assert_eq!(*counter.lock(), 16_000);
    }

    /// A holder that keeps the lock far longer than a waiter spins, so
    /// that every waiter goes to sleep — the path an uncontended run never
    /// takes — and every one of them must be woken.
    #[test]
    fn waiters_that_went_to_sleep_are_all_woken() {
        let counter = Arc::new(native_std::Mutex::new(0u64));
        for _ in 0..20 {
            let held = counter.lock();
            let waiters: Vec<_> = (0..4)
                .map(|_| {
                    let counter = Arc::clone(&counter);
                    thread::spawn(move || {
                        for _ in 0..100 {
                            *counter.lock() += 1;
                        }
                    })
                })
                .collect();
            thread::sleep(std::time::Duration::from_millis(2));
            drop(held);
            for waiter in waiters {
                waiter.join().expect("a waiter panicked");
            }
        }
        assert_eq!(*counter.lock(), 20 * 4 * 100);
    }

    #[test]
    fn jobs_run_off_the_submitting_thread_when_there_are_workers() {
        let here = thread::current().id();
        let pool = native_std::Pool::new(2);
        assert_ne!(pool.submit(move || thread::current().id()).join(), here);

        // ...and on it when there are none, which is the whole reason
        // `workers() == 0` is a supported configuration rather than a bug.
        let inline = native_std::Pool::new(0);
        assert_eq!(inline.submit(move || thread::current().id()).join(), here);
    }

    // `catch_unwind` catches nothing where there is no unwinding, and the
    // process aborts instead of the assertion failing. Every wasm target is
    // `panic = "abort"`, and until `wasm-threads` this module never
    // compiled for one, so this gate is new rather than newly needed. It is
    // a `cfg` rather than a row in `check.sh`'s skip list because the test
    // is *inapplicable* there, not failing: `Pool` still delivers a
    // panicking job's fate at `join`, there is simply no fate to deliver
    // when the panic took the process with it.
    #[cfg(panic = "unwind")]
    #[test]
    fn a_panicking_job_is_reported_at_join_and_the_pool_survives() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let pool = native_std::Pool::new(1);
        let handle = pool.submit(|| panic!("job exploded"));
        let caught = catch_unwind(AssertUnwindSafe(move || handle.join()));
        assert!(
            caught.is_err(),
            "the panic must surface at join, not vanish"
        );
        // The worker that ran it is still there.
        assert_eq!(pool.submit(|| 5u32).join(), 5);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn rank_tracking_is_per_thread() {
        // Two threads holding the same rank at once is normal; only nesting
        // *within* a thread is a violation. A global tracker would fail
        // this, which is why the std path uses thread-local storage.
        let outer = LockRank::MACHINE.enter();
        let pool = native_std::Pool::new(1);
        let observed = pool
            .submit(|| {
                let inner = LockRank::MACHINE.enter();
                let seen = held_rank();
                drop(inner);
                seen
            })
            .join();
        assert_eq!(observed, Some(LockRank::MACHINE));
        assert_eq!(held_rank(), Some(LockRank::MACHINE));
        drop(outer);
    }

    #[test]
    fn quiesce_waits_for_work_already_in_flight() {
        let pool = native_std::Pool::new(2);
        let done = Arc::new(AtomicUsize::new(0));
        for _ in 0..8 {
            let done = Arc::clone(&done);
            // The handle dies at the end of this statement, so `quiesce` is
            // the only thing left that knows the job is outstanding.
            pool.submit(move || {
                // Busy work rather than a sleep: the seam has no clock, and
                // `core/` may not read the host's one (CLAUDE.md).
                let mut acc = 0u64;
                for i in 0..200_000u64 {
                    acc = acc.wrapping_add(i);
                }
                ::core::hint::black_box(acc);
                done.fetch_add(1, Ordering::SeqCst);
            });
        }
        pool.quiesce();
        assert_eq!(done.load(Ordering::SeqCst), 8);
    }
}

// -- process-wide state ------------------------------------------------

#[test]
fn a_global_guard_is_exclusive_and_releases_on_drop() {
    let cell = Global::new(7u32);
    {
        let mut guard = cell.lock();
        *guard += 1;
        assert!(
            cell.try_lock().is_none(),
            "a held lock must refuse a second acquisition"
        );
    }
    assert_eq!(*cell.lock(), 8);
    assert_eq!(cell.rank(), LockRank::LEAF);
    let mut owned = Global::with_rank(LockRank::MACHINE, 1u8);
    assert_eq!(owned.rank(), LockRank::MACHINE);
    *owned.get_mut() = 2;
    assert_eq!(owned.into_inner(), 2);
    assert_eq!(cell.into_inner(), 8);
}

/// Process-wide state under the pressure that produced [`Global`].
///
/// This is the workload that broke: `cargo test --no-default-features
/// --features machine-nes` selects `single`, libtest runs its tests on
/// parallel threads, and the `static Mutex` behind `dev::nes::pads` was
/// reached from two of them about one run in three. It surfaced as a tidy
/// "recursive lock" panic, but the flag reporting it was a `Cell<bool>`
/// read and written from two threads, so the diagnostic was itself the
/// undefined behaviour. Same shape here, against the type that is allowed
/// to have it, on whichever backend this build selected.
///
/// `dev::nes::pads` is no longer a `static` at all — a pad port belongs to
/// the build that opened it now (`core::hosts`) — so this test carries the
/// pressure that found the bug rather than pointing at live code.
#[test]
fn a_static_global_survives_the_whole_harness_hammering_it() {
    use alloc::collections::BTreeMap;
    use alloc::format;
    use alloc::string::String;

    // Deliberately a `static`: a `Global` on the stack would prove nothing,
    // since the bug is exactly that a `static` outlives and escapes the one
    // thread that made it.
    static TABLE: Global<BTreeMap<String, u64>> = Global::new(BTreeMap::new());

    const THREADS: u64 = 8;
    const KEYS: u64 = 250;

    // A host that refuses a thread has no pressure to apply and nothing
    // here to find. Ask before assuming, because `thread::scope`'s `spawn`
    // *panics* on a refusal rather than reporting it, and on
    // `wasm32-wasip1` — std present, `wasi:thread-spawn` absent — the
    // refusal is certain. Nothing ran `core::sync`'s unit tests on that
    // target until the `wasm-threads` work, so this aborted latently for as
    // long as the test has existed; `scripts/check.sh crosshost` runs
    // `--lib` filtered to `core::state::` and `machine::`.
    if std::thread::Builder::new()
        .spawn(|| ())
        .map(|joining| joining.join())
        .is_err()
    {
        return;
    }

    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                for key in 0..KEYS {
                    // Every thread visits every key, so they collide on the
                    // table rather than politely partitioning it.
                    let mut table = TABLE.lock();
                    *table.entry(format!("k{key}")).or_insert(0) += 1;
                }
            });
        }
    });

    let table = TABLE.lock();
    assert_eq!(table.len() as u64, KEYS);
    assert!(
        table.values().all(|&seen| seen == THREADS),
        "every key must have been incremented once per thread"
    );
}

/// The rule that makes [`Global`] worth having: **if it lives in a
/// `static`, it is a `Global`.**
///
/// Checked by reading the crate's own source, because review is what let
/// eleven of these through. A `static` holding a [`Mutex`] or an [`RwLock`]
/// is not a style preference: on the `single` backend those report
/// contention as a deadlock, so the first `cargo test` that happens to
/// schedule two tests over the same table fails somewhere unrelated. A grep
/// is a crude instrument, but it fails on the line that caused it, which is
/// the property that matters.
#[test]
fn no_static_in_this_crate_holds_a_lock_meant_for_machine_state() {
    use alloc::format;
    use alloc::string::String;
    use std::path::Path;

    /// The type in `static NAME: TYPE`, or `None` if this is not one.
    fn declared_type(line: &str) -> Option<&str> {
        let line = line.trim_start();
        if line.starts_with("//") {
            return None;
        }
        let rest = ["pub ", "pub(crate) ", "pub(super) ", "pub(in crate) "]
            .iter()
            .find_map(|vis| line.strip_prefix(vis))
            .unwrap_or(line);
        let rest = rest.strip_prefix("static ")?;
        // The type runs from the colon to the initialiser, which may be on
        // a later line — the caller hands us a small window for that.
        let (_, ty) = rest.split_once(':')?;
        Some(ty.split('=').next().unwrap_or(ty))
    }

    fn scan(dir: &Path, found: &mut Vec<String>) {
        let entries = std::fs::read_dir(dir).expect("the crate's own source is readable");
        for entry in entries {
            let path = entry.expect("a readable directory entry").path();
            if path.is_dir() {
                scan(&path, found);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a readable source file");
            let lines: Vec<&str> = text.lines().collect();
            for (at, line) in lines.iter().enumerate() {
                if declared_type(line).is_none() {
                    continue;
                }
                // Three lines, so a declaration whose type wrapped onto the
                // next one is still seen whole.
                let window = lines[at..lines.len().min(at + 3)].join(" ");
                let Some(ty) = declared_type(&window) else {
                    continue;
                };
                if ty.contains("Mutex<") || ty.contains("RwLock<") {
                    found.push(format!("{}:{}:{}", path.display(), at + 1, line.trim()));
                }
            }
        }
    }

    let mut found = Vec::new();
    scan(
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")),
        &mut found,
    );
    assert!(
        found.is_empty(),
        "a `static` may not hold a lock meant for machine state; use \
             `core::sync::Global`, which waits for another thread instead of \
             reporting it as a deadlock:\n  {}",
        found.join("\n  ")
    );
}
