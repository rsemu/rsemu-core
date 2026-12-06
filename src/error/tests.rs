use super::*;
use alloc::string::ToString;

#[test]
fn unknown_class_hints_at_the_likely_cause() {
    // The common case is a disabled Cargo feature, not a typo, so the
    // message has to say so or every report becomes a support round-trip.
    let e = Error::UnknownClass("pci.nvme".to_string());
    let text = e.to_string();
    assert!(text.contains("pci.nvme"));
    assert!(text.contains("feature"));
}

#[test]
fn config_errors_lead_with_their_location() {
    let e = Error::Config {
        at: "nes.machine:12:5".to_string(),
        message: "unknown property `clok`".to_string(),
    };
    assert!(e.to_string().starts_with("nes.machine:12:5: "));
}

#[test]
fn bus_errors_convert() {
    let e: Error = BusError::Unassigned.into();
    assert_eq!(e, Error::Bus(BusError::Unassigned));
}
