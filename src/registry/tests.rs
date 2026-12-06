use super::*;
use crate::core::device::{Device, DeviceClass, RealizeCtx, ResetKind};
use crate::core::props::{Props, Value};

#[derive(Debug)]
struct Dummy;

impl Device for Dummy {
    fn class(&self) -> &'static DeviceClass {
        &DUMMY
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {}
}

static DUMMY: DeviceClass = DeviceClass {
    name: "test.dummy",
    version: 1,
    summary: "a device that does nothing",
    properties: &[],
    construct: |_props| Ok(Box::new(Dummy)),
};

static OTHER: DeviceClass = DeviceClass {
    name: "pci.nvme",
    version: 1,
    summary: "another",
    properties: &[],
    construct: |_props| Ok(Box::new(Dummy)),
};

fn registry() -> Registry {
    let mut r = Registry::new();
    r.add(&DUMMY).unwrap();
    r.add(&OTHER).unwrap();
    r
}

#[test]
fn a_registered_class_can_be_constructed() {
    let r = registry();
    let d = r.create("test.dummy", &Props::new()).unwrap();
    assert_eq!(d.class().name, "test.dummy");
}

#[test]
fn registering_a_name_twice_is_refused() {
    let mut r = Registry::new();
    r.add(&DUMMY).unwrap();
    // Silent replacement would make the machine depend on feature ordering.
    let e = r.add(&DUMMY).unwrap_err().to_string();
    assert!(e.contains("twice"), "{e}");
}

#[test]
fn an_unknown_class_blames_the_feature_first() {
    let r = registry();
    let e = r
        .create("dev.missing", &Props::new())
        .unwrap_err()
        .to_string();
    assert!(e.contains("dev.missing"), "{e}");
    assert!(e.contains("feature"), "{e}");
}

#[test]
fn a_bare_name_suggests_its_qualified_class() {
    // The mistake people actually make: writing `nvme` for `pci.nvme`.
    let r = registry();
    let e = r.create("nvme", &Props::new()).unwrap_err().to_string();
    assert!(e.contains("did you mean `pci.nvme`?"), "{e}");
}

#[test]
fn a_typo_in_the_tail_is_suggested() {
    let r = registry();
    let e = r.create("pci.nvne", &Props::new()).unwrap_err().to_string();
    assert!(e.contains("did you mean `pci.nvme`?"), "{e}");
}

#[test]
fn an_unrelated_name_gets_no_suggestion() {
    // A wrong guess is worse than none: it sends the reader down a path
    // that was never going to work.
    let r = registry();
    let e = r
        .create("completely.different", &Props::new())
        .unwrap_err()
        .to_string();
    assert!(!e.contains("did you mean"), "{e}");
}

#[test]
fn a_name_too_short_to_mean_anything_gets_no_suggestion() {
    // `contains("")` is true of every class, so an empty name — or a
    // single letter, or a lone dot — was answered with the first class
    // in the registry: "did you mean `ahci.hba`?", of nothing at all.
    let r = registry();
    for name in ["", ".", "e", "nv"] {
        let e = r.create(name, &Props::new()).unwrap_err().to_string();
        assert!(!e.contains("did you mean"), "`{name}`: {e}");
    }
    // Three letters of a real class still find it.
    let e = r.create("nvm", &Props::new()).unwrap_err().to_string();
    assert!(e.contains("did you mean `pci.nvme`?"), "{e}");
}

#[test]
fn classes_iterate_in_name_order() {
    let r = registry();
    let names: Vec<&str> = r.classes().map(|c| c.name).collect();
    assert_eq!(names, ["pci.nvme", "test.dummy"]);
    assert_eq!(r.len(), 2);
    assert!(!r.is_empty());
}

#[test]
fn properties_reach_the_constructor() {
    static TAKES: DeviceClass = DeviceClass {
        name: "test.sized",
        version: 1,
        summary: "wants a size",
        properties: &[],
        construct: |props| {
            let mut r = props.reader();
            let n: u64 = r.require("size")?;
            assert_eq!(n, 2048);
            Ok(Box::new(Dummy))
        },
    };
    let mut reg = Registry::new();
    reg.add(&TAKES).unwrap();
    let props = Props::new().with("size", Value::Size(2048));
    assert!(reg.create("test.sized", &props).is_ok());
}
