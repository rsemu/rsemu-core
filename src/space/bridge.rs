//! A bus bridge on the way to a region: what crossing it costs.
//!
//! On a microcontroller the processor does not reach every peripheral at its
//! own clock. An STM32F4's APB peripherals sit behind AHB-to-APB bridges
//! (ST RM0090 §2.1.11, Figure 1), and an APB transfer takes two cycles of the
//! *APB* clock at the least, `SETUP` then `ACCESS` (ARM IHI 0024, *AMBA APB
//! Protocol Specification*, §3.1 "Write transfers" and §3.3 "Read
//! transfers"). With `PCLK1` at a quarter of `HCLK`, a load of a status
//! register holds the core for many of its own cycles, and firmware that
//! bounds a hardware wait by counting polls is tuned to that cost.
//!
//! The cost is neither the processor's nor the peripheral's: it is the
//! fabric's, and the same peripheral costs a different amount behind a
//! different prescaler. So it is a property of the **mapping**: a `map`
//! statement that names a bridge (`{ bridge = "apb1" }`) puts the region
//! behind [`Region::bridged`], and every access that crosses it is reported
//! to the bridge's [`BridgeTiming`] once the region has answered it. The
//! bridge charges the access's master through the scheduler's per-access
//! stall ([`TickCursor::stall_until`](crate::core::sched::TickCursor::stall_until)),
//! so the cost lands where every other cycle a processor spends does, and a
//! core's interpreter and its translated engines, which make their device
//! accesses through the same code, agree on it.
//!
//! A [`MemAttrs::debug`] access crosses for free: a debugger's read takes no
//! time on the target.

use alloc::string::String;
use alloc::sync::Arc;
use core::fmt;

use super::attrs::{AccessConstraints, MemAttrs, MemOps, MemResult};
use super::region::{Region, RegionKind, RegionRef};
use crate::core::error::{Error, Result};

/// What crossing a bridge costs the master of an access.
///
/// Implemented by the bridge device; called with no lock of the region's
/// held, after the region behind the bridge has answered.
pub trait BridgeTiming: fmt::Debug + Send + Sync {
    /// Charge the master of the access `attrs` describes, a write when
    /// `write`, for its transfer across the bridge.
    ///
    /// Never called for a [`MemAttrs::debug`] access, nor for one the
    /// region refused.
    fn charge(&self, attrs: MemAttrs, write: bool);
}

/// A bridge, as a device publishes it under
/// [`ExportId::BUS_BRIDGE`](crate::core::device::ExportId::BUS_BRIDGE) for
/// the machine layer to put a mapping behind.
#[derive(Debug, Clone)]
pub struct BridgePort(pub Arc<dyn BridgeTiming>);

/// An I/O region's operations, with each access reported to a bridge.
#[derive(Debug)]
struct Bridged {
    inner: Arc<dyn MemOps>,
    /// Where the window starts inside `inner`: zero, or the offset of the
    /// alias a `map` statement clipped the region with.
    base: u64,
    timing: Arc<dyn BridgeTiming>,
}

impl MemOps for Bridged {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        self.inner.read(self.base + offset, dst, attrs)?;
        if !attrs.debug {
            self.timing.charge(attrs, false);
        }
        Ok(())
    }

    fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        self.inner.write(self.base + offset, src, attrs)?;
        if !attrs.debug {
            self.timing.charge(attrs, true);
        }
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        self.inner.constraints()
    }

    // The bridge changes when an access completes, never what it returns or
    // leaves behind, so what the region says about its accesses holds
    // through it.
    fn steady_read(&self, offset: u64, len: u64) -> bool {
        self.inner.steady_read(self.base + offset, len)
    }

    fn steady_fetch(&self, offset: u64, len: u64) -> bool {
        self.inner.steady_fetch(self.base + offset, len)
    }

    fn plain_write(&self, offset: u64, len: u64) -> bool {
        self.inner.plain_write(self.base + offset, len)
    }
}

impl Region {
    /// `inner` behind the bridge `port`: the same accesses with the same
    /// results, each one charged for crossing (the module docs).
    ///
    /// # Errors
    ///
    /// If `inner` is not an I/O region, or a plain window onto part of one
    /// (the alias a `map` statement clips a region with). A bridge stands in
    /// front of peripherals; memory, mirrors and containers have no single
    /// set of operations to put behind one.
    pub fn bridged(name: impl Into<String>, inner: &RegionRef, port: &BridgePort) -> Result<Self> {
        let io = match inner.kind() {
            RegionKind::Io(ops) => Some((ops, 0)),
            RegionKind::Alias(alias) if !alias.repeats() => match alias.target().kind() {
                RegionKind::Io(ops) => Some((ops, alias.offset())),
                _ => None,
            },
            _ => None,
        };
        let Some((ops, base)) = io else {
            return Err(Error::Config {
                at: String::from(inner.name()),
                message: String::from(
                    "only an I/O region can be put behind a bus bridge; this one is memory, \
                     a mirror or a container",
                ),
            });
        };
        let ops: Arc<dyn MemOps> = Arc::new(Bridged {
            base,
            inner: Arc::clone(ops),
            timing: Arc::clone(&port.0),
        });
        Ok(Region::io(name, inner.len(), ops).with_constraints(inner.constraints()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::error::BusError;
    use crate::core::space::RamStore;
    use crate::core::sync::{LockRank, Mutex};
    use alloc::vec::Vec;

    /// A register file of one word.
    #[derive(Debug)]
    struct Word(Mutex<[u8; 4]>);

    impl MemOps for Word {
        fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
            let word = self.0.lock();
            let at = offset as usize;
            dst.copy_from_slice(word.get(at..at + dst.len()).ok_or(BusError::BadAccess)?);
            Ok(())
        }

        fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
            let mut word = self.0.lock();
            let at = offset as usize;
            word.get_mut(at..at + src.len())
                .ok_or(BusError::BadAccess)?
                .copy_from_slice(src);
            Ok(())
        }

        fn steady_read(&self, _offset: u64, _len: u64) -> bool {
            true
        }
    }

    /// A bridge that writes down what it was asked to charge.
    #[derive(Debug, Default)]
    struct Ledger(Mutex<Vec<bool>>);

    impl BridgeTiming for Ledger {
        fn charge(&self, _attrs: MemAttrs, write: bool) {
            self.0.lock().push(write);
        }
    }

    fn word() -> Arc<Word> {
        Arc::new(Word(Mutex::with_rank(LockRank::DEVICE, [0; 4])))
    }

    #[test]
    fn a_bridged_region_answers_as_before_and_charges_each_access_once() {
        let inner: RegionRef = Arc::new(Region::io("reg", 4, word()));
        let ledger = Arc::new(Ledger::default());
        let port = BridgePort(Arc::clone(&ledger) as Arc<dyn BridgeTiming>);
        let bridged = Region::bridged("reg@apb", &inner, &port).expect("an I/O region");
        assert_eq!(bridged.len(), 4);
        let RegionKind::Io(ops) = bridged.kind() else {
            panic!("a bridged region is I/O");
        };
        ops.write(0, &[1, 2, 3, 4], MemAttrs::DEFAULT)
            .expect("a write");
        let mut got = [0u8; 4];
        ops.read(0, &mut got, MemAttrs::DEFAULT).expect("a read");
        assert_eq!(got, [1, 2, 3, 4]);
        assert_eq!(*ledger.0.lock(), [true, false], "a write, then a read");
        assert!(ops.steady_read(0, 4), "what the region says holds through");
    }

    #[test]
    fn a_debug_access_and_a_refused_one_cost_nothing() {
        let inner: RegionRef = Arc::new(Region::io("reg", 4, word()));
        let ledger = Arc::new(Ledger::default());
        let port = BridgePort(Arc::clone(&ledger) as Arc<dyn BridgeTiming>);
        let bridged = Region::bridged("reg@apb", &inner, &port).expect("an I/O region");
        let RegionKind::Io(ops) = bridged.kind() else {
            panic!("a bridged region is I/O");
        };
        let mut got = [0u8; 4];
        ops.read(0, &mut got, MemAttrs::DEBUG)
            .expect("a debug read");
        assert!(ops.read(2, &mut got, MemAttrs::DEFAULT).is_err());
        assert!(ledger.0.lock().is_empty());
    }

    #[test]
    fn memory_cannot_be_put_behind_a_bridge() {
        let ram: RegionRef = Arc::new(Region::ram("ram", Arc::new(RamStore::new(16))));
        let port = BridgePort(Arc::new(Ledger::default()) as Arc<dyn BridgeTiming>);
        assert!(Region::bridged("ram@apb", &ram, &port).is_err());
    }
}
