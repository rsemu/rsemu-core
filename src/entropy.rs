//! How much randomness a device has handed out: a per-instance, observation-only
//! meter.
//!
//! # Why this exists
//!
//! A board can carry several random sources — a Coldcard Mk4 has an STM32
//! `RNG`, an ATECC608 and a DS28C36B — and the question a firmware evaluation
//! asks is *which* of them the firmware drew its seed from, when, and how much.
//! [`core::trace`](crate::core::trace) cannot answer it: its counters are
//! process-wide statics, so they cannot tell two generators on one board apart,
//! and they are not compiled into a default build. Putting a trace on each
//! device's register window works for one device class at a time and not at
//! all for a secure element whose randomness crosses an I²C bus inside a
//! command response.
//!
//! So every device with a random source owns one [`EntropyMeter`] and
//! publishes it as [`ExportId::ENTROPY_METER`]. A front end reads it through
//! [`Machine::entropy_meter`](crate::machine::Machine::entropy_meter) by device
//! path, or walks every meter in the machine with
//! [`Machine::entropy_meters`](crate::machine::Machine::entropy_meters).
//!
//! # The three counts
//!
//! * **draws** — accesses that drew on the generator: a data-register read that
//!   popped a word, a command that consumed randomness whether or not any of it
//!   left the chip.
//! * **delivered** — random bytes that crossed a bus to the requester: an RNG's
//!   data register, a secure element's `Random` response, a nonce returned to
//!   the host.
//! * **internal** — random bytes the device consumed for itself and the
//!   requester never sees: a generated private key, an ECDSA `k`.
//!
//! The counts are bumped where the device produces the randomness, not where a
//! bus finally carries the response out, so a secure element's `Random` counts
//! when the command executes.
//!
//! # Observation only
//!
//! The same rules [`core::trace`](crate::core::trace) states, for the same
//! reason — a meter must not change what the guest does or when:
//!
//! 1. **Not guest-readable.** No register reads a meter back.
//! 2. **In no snapshot chunk, and not in `Machine::state_hash`.** A meter
//!    describes *the run*, not the machine: restoring a snapshot does not
//!    rewind it, and a device reset does not clear it. Both are monotonic for
//!    the life of the device object.
//! 3. **Never read by device logic.** A device only ever adds to its meter.
//! 4. **Debug reads do not count.** A debugger's memory window, `peek` and the
//!    monitor reach a data register with
//!    [`MemAttrs::debug`](crate::core::space::MemAttrs) set, and that access
//!    must not pop a FIFO (`CLAUDE.md`, "Devices") — so there is no draw to
//!    count either.
//!
//! Unlike `trace` it is per instance and always compiled in. Each count is a
//! relaxed `fetch_add` on a path that has just computed random bytes, which
//! costs nothing anyone can measure.

use alloc::sync::Arc;
use core::any::Any;

use crate::core::device::{Export, ExportId};
use crate::core::sync::{AtomicU64, Ordering};

/// A device's running count of the randomness it has produced.
///
/// Shared as an `Arc`: the device adds to it, a front end reads it. See the
/// [module documentation](self) for what each count means and the rules that
/// keep it out of the guest's sight.
#[derive(Debug, Default)]
pub struct EntropyMeter {
    draws: AtomicU64,
    delivered: AtomicU64,
    internal: AtomicU64,
}

/// One consistent-enough reading of an [`EntropyMeter`].
///
/// The three loads are independent relaxed loads, so a reading taken while the
/// device is drawing may see one count updated and not the next. Each count is
/// monotonic on its own, which is all a display or a test needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct EntropyReading {
    /// Accesses that drew on the generator.
    pub draws: u64,
    /// Random bytes handed across a bus to the requester.
    pub delivered: u64,
    /// Random bytes the device consumed for itself.
    pub internal: u64,
}

impl EntropyMeter {
    /// A meter that has counted nothing.
    #[must_use]
    pub const fn new() -> EntropyMeter {
        EntropyMeter {
            draws: AtomicU64::new(0),
            delivered: AtomicU64::new(0),
            internal: AtomicU64::new(0),
        }
    }

    /// One draw whose `bytes` went to the requester: a data-register pop, a
    /// `Random` command's response.
    #[inline]
    pub fn deliver(&self, bytes: u64) {
        self.draws.fetch_add(1, Ordering::Relaxed);
        self.delivered.fetch_add(bytes, Ordering::Relaxed);
    }

    /// One draw whose `bytes` the device kept: a generated key, an ECDSA `k`.
    #[inline]
    pub fn consume(&self, bytes: u64) {
        self.draws.fetch_add(1, Ordering::Relaxed);
        self.internal.fetch_add(bytes, Ordering::Relaxed);
    }

    /// One draw that both delivered and kept random bytes — a command that
    /// returns a nonce and also generates a key, say.
    #[inline]
    pub fn record(&self, delivered: u64, internal: u64) {
        self.draws.fetch_add(1, Ordering::Relaxed);
        self.delivered.fetch_add(delivered, Ordering::Relaxed);
        self.internal.fetch_add(internal, Ordering::Relaxed);
    }

    /// One draw of a single random **bit**, for a source that hands them out
    /// one at a time (the RP2350 ring oscillator's `RANDOMBIT`).
    ///
    /// `delivered` counts bytes, so it rises by one on every eighth bit: after
    /// `n` bit draws it reads `n / 8`, with no extra state to keep.
    #[inline]
    pub fn deliver_bit(&self) {
        let before = self.draws.fetch_add(1, Ordering::Relaxed);
        if before % 8 == 7 {
            self.delivered.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// How many accesses have drawn on the generator.
    #[must_use]
    pub fn draws(&self) -> u64 {
        self.draws.load(Ordering::Relaxed)
    }

    /// How many random bytes have crossed a bus to the requester.
    #[must_use]
    pub fn delivered(&self) -> u64 {
        self.delivered.load(Ordering::Relaxed)
    }

    /// How many random bytes the device consumed for itself.
    #[must_use]
    pub fn internal(&self) -> u64 {
        self.internal.load(Ordering::Relaxed)
    }

    /// All three counts.
    #[must_use]
    pub fn read(&self) -> EntropyReading {
        EntropyReading {
            draws: self.draws(),
            delivered: self.delivered(),
            internal: self.internal(),
        }
    }

    /// This meter as the handle a device publishes for
    /// [`ExportId::ENTROPY_METER`].
    ///
    /// The one line every publisher's [`Device::export`](crate::core::Device::export)
    /// needs, written once.
    #[must_use]
    pub fn export(self: &Arc<Self>) -> Export {
        Export::Opaque(Arc::clone(self) as Arc<dyn Any + Send + Sync>)
    }

    /// `which`, answered from this meter: the meter when `which` is
    /// [`ExportId::ENTROPY_METER`], `None` otherwise. For a publisher with no
    /// other export, this *is* its `Device::export`.
    #[must_use]
    pub fn answer(self: &Arc<Self>, which: ExportId) -> Option<Export> {
        (which == ExportId::ENTROPY_METER).then(|| self.export())
    }

    /// The meter inside `export`, if that is what it carries.
    #[must_use]
    pub fn from_export(export: &Export) -> Option<Arc<EntropyMeter>> {
        export.opaque()?.clone().downcast::<EntropyMeter>().ok()
    }
}

#[cfg(test)]
mod tests {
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
}
