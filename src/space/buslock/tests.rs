use alloc::sync::Arc;

use super::*;
use crate::core::space::{AddressSpace, MemAttrs, MonitorSlot, RamStore, Region};
use crate::core::value::Width;

fn space() -> Arc<AddressSpace> {
    let space = Arc::new(AddressSpace::new("bus", 32));
    space
        .topology()
        .map(Region::ram("ram", Arc::new(RamStore::new(0x1000))), 0)
        .expect("the map fits");
    space
}

#[test]
fn a_bus_lock_starts_free_and_reports_itself_held() {
    let lock = BusLock::new();
    assert!(!lock.held());
    assert_eq!(lock.taken(), 0);
    {
        let _g = lock.acquire();
        assert!(lock.held(), "a transaction is in flight");
        assert_eq!(lock.taken(), 1);
    }
    assert!(!lock.held(), "and the guard gave it back");
    assert_eq!(lock.taken(), 1, "the count is transactions, not holders");
}

#[test]
fn a_second_acquire_is_refused_rather_than_waited_for() {
    let lock = BusLock::new();
    let held = lock.acquire();
    assert!(
        lock.try_acquire().is_none(),
        "the bus is taken; a try must say so"
    );
    assert_eq!(
        lock.taken(),
        1,
        "and a refused try is not a transaction: the bookkeeping belongs \
             after the exclusion, not before it"
    );
    assert!(lock.held(), "nor does it disturb the holder's flag");
    drop(held);
    assert!(lock.try_acquire().is_some(), "and free again afterwards");
}

#[test]
fn ordinary_accesses_run_underneath_it() {
    // The point of the rank: the access path takes the space's topology
    // guard *under* the bus lock, and that is legal only because it is a
    // try-lock. If this ever stops holding, every locked instruction
    // panics on the rank check in a debug build.
    let space = space();
    let _bus = space.bus_lock().acquire();
    space
        .write(0x40, Width::U64, 0x1234, MemAttrs::DEFAULT)
        .expect("the write lands");
    assert_eq!(
        space.read(0x40, Width::U64, MemAttrs::DEFAULT),
        Ok(0x1234),
        "and reads back under the same lock"
    );
}

#[test]
fn a_locked_write_still_breaks_a_sibling_reservation() {
    // The composition claim: the two objects do not know about each other
    // and do not have to, because a locked write is still a write.
    let space = space();
    let slot = MonitorSlot::new(Arc::clone(&space), 3).expect("a free slot");
    slot.reserve(0x40);
    {
        let _bus = space.bus_lock().acquire();
        space
            .write(0x40, Width::U64, 7, MemAttrs::DEFAULT)
            .expect("the write lands");
    }
    assert!(!slot.holds(), "a locked store is an observer's store");
}

/// The rank claim, checked rather than asserted in prose.
///
/// `BUS_LOCK` has to be **above** `BUS` — a core takes it holding its own
/// execution lock — and **below** every bus fabric in the `0x4000`-`0x5000`
/// band, because a locked access reaches one of those while it is held.
/// The lowest of them is `spi::FABRIC_RANK` at `0x4400`, which is why the
/// number is `0x4100` and not the round `0x4800` that would have collided
/// with `spi::SHIFTER_RANK`.
#[cfg(debug_assertions)]
#[test]
fn the_rank_sits_above_bus_and_below_every_fabric() {
    use crate::core::sync::{held_rank, violates_lock_order};

    let lock = BusLock::new();
    // A CPU's session mutex, which is what a core is holding when it takes
    // the bus.
    let _session = LockRank::BUS.enter();
    let _bus = lock.acquire();
    assert_eq!(
        held_rank(),
        Some(LockRank::BUS_LOCK),
        "the bus lock records itself; `UNCHECKED` here would silence every \
             inversion underneath it"
    );
    assert!(
        !violates_lock_order(LockRank::new(0x4400)),
        "the lowest bus fabric rank must still be takeable under the bus lock"
    );
    assert!(
        !violates_lock_order(LockRank::DEVICE),
        "and so must a device handler's own lock"
    );
    assert!(
        violates_lock_order(LockRank::BUS),
        "while the fabric rank itself is above it, not below"
    );
}

#[test]
fn a_bus_lock_is_one_coherence_domains_and_not_the_process_wide_one() {
    let a = space();
    let b = space();
    let _held = a.bus_lock().acquire();
    assert!(a.bus_lock().held());
    assert!(
        !b.bus_lock().held(),
        "another space's bus is untouched by this one's"
    );
    assert!(
        b.bus_lock().try_acquire().is_some(),
        "and can still be taken"
    );
}
