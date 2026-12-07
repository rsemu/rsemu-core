use super::*;
use crate::core::space::{MemOps, RamStore, Region};

/// A describer with nothing behind it, for the table's own tests.
#[derive(Debug)]
struct Fake;

impl DtSource for Fake {
    fn dt_spec(&self) -> NodeSpec {
        NodeSpec::peripheral("fake", &["rsemu,fake"])
    }
}

impl MemOps for Fake {
    fn read(
        &self,
        _offset: u64,
        _dst: &mut [u8],
        _attrs: crate::core::space::MemAttrs,
    ) -> crate::core::space::MemResult {
        Ok(())
    }
    fn write(
        &self,
        _offset: u64,
        _src: &[u8],
        _attrs: crate::core::space::MemAttrs,
    ) -> crate::core::space::MemResult {
        Ok(())
    }
    fn constraints(&self) -> crate::core::space::AccessConstraints {
        crate::core::space::AccessConstraints::IO
    }
}

fn published(dt: &Publications) -> (RegionRef, Arc<Fake>) {
    let ops = Arc::new(Fake);
    let region: RegionRef = Arc::new(Region::io(
        "fake",
        0x100,
        Arc::clone(&ops) as Arc<dyn MemOps>,
    ));
    dt.publish(&region, Arc::downgrade(&ops) as Weak<dyn DtSource>);
    (region, ops)
}

#[test]
fn a_published_region_finds_its_describer_again() {
    let dt = Publications::new();
    let (region, _ops) = published(&dt);
    let found = dt.lookup(&region).expect("published");
    assert_eq!(found.dt_spec().name, "fake");

    // A region nobody published is not in the table, and asking is not an
    // error — most regions in a machine are ordinary memory.
    let other: RegionRef = Arc::new(Region::ram("ram", Arc::new(RamStore::new(0x100))));
    assert!(dt.lookup(&other).is_none());

    // And another machine's table knows nothing about this region, which is
    // what stops one board describing another's peripherals.
    assert!(Publications::new().lookup(&region).is_none());
}

#[test]
fn an_entry_dies_with_its_device() {
    let dt = Publications::new();
    let key = {
        let (region, _ops) = published(&dt);
        let key = key_of(&region);
        assert!(dt.lookup(&region).is_some());
        key
    };
    // Publishing anything prunes, which is when the dead entry goes.
    let (_region, _ops) = published(&dt);
    assert!(
        !dt.entries.lock().iter().any(|e| e.key == key),
        "a dropped device leaves nothing behind"
    );
    assert_eq!(dt.len(), 1, "and only the live publication is kept");
}

#[test]
fn a_builds_table_is_opened_once_and_shared() {
    let hosts = crate::core::HostObjects::new();
    let a = table(&hosts).expect("a fresh table");
    let b = table(&hosts).expect("the same one");
    assert!(Arc::ptr_eq(&a, &b));
    assert!(a.is_empty());

    let elsewhere = crate::core::HostObjects::new();
    assert!(!Arc::ptr_eq(
        &a,
        &table(&elsewhere).expect("another build's")
    ));
}
