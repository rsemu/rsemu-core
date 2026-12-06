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
