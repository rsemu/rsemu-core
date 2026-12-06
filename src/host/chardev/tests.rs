use super::*;
use alloc::sync::Arc;

#[test]
fn bytes_cross_in_both_directions_without_meeting() {
    let port = CharPort::new();
    assert_eq!(port.feed(b"hi"), 2);
    assert_eq!(port.write(b"there"), 5);

    // The guest reads what the host fed, not what the guest wrote.
    let mut buf = [0u8; 8];
    assert_eq!(port.read(&mut buf), 2);
    assert_eq!(&buf[..2], b"hi");
    assert_eq!(
        port.read(&mut buf),
        0,
        "nothing left, and it does not block"
    );

    // And the host reads what the guest wrote.
    assert_eq!(port.drain(), b"there".to_vec());
    assert!(port.drain().is_empty());
}

#[test]
fn a_byte_at_a_time_is_the_same_stream() {
    let port = CharPort::new();
    port.feed(b"AB");
    assert_eq!(port.read_byte(), Some(b'A'));
    assert_eq!(port.read_byte(), Some(b'B'));
    assert_eq!(port.read_byte(), None);
    assert!(port.write_byte(b'C'));
    assert_eq!(port.drain(), b"C".to_vec());
}

#[test]
fn a_full_port_pushes_back_rather_than_growing() {
    let port = CharPort::new();
    let flood = alloc::vec![b'x'; PORT_CAPACITY + 10];
    assert_eq!(port.write(&flood), PORT_CAPACITY, "the write is short");
    assert!(!port.writable(), "and it says so");
    assert_eq!(port.write(b"y"), 0);
    assert_eq!(port.pending_output(), PORT_CAPACITY);
    // Draining makes room again.
    assert_eq!(port.drain().len(), PORT_CAPACITY);
    assert!(port.writable());
    assert_eq!(port.feed(&flood), PORT_CAPACITY, "input pushes back too");
}

#[test]
fn clearing_a_port_empties_both_queues() {
    let port = CharPort::new();
    port.feed(b"in");
    port.write(b"out");
    port.clear();
    assert_eq!(port.pending_input(), 0);
    assert_eq!(port.pending_output(), 0);
}

#[test]
fn a_name_reaches_the_same_port_from_both_ends() {
    // The whole point of the table: two callers that never meet.
    let hosts = crate::core::hosts::HostObjects::new();
    let device_end: Arc<dyn CharDevice> = ports::open(&hosts, "console").unwrap();
    let host_end = ports::open(&hosts, "console").unwrap();
    host_end.feed(b"Q");
    assert_eq!(device_end.read_byte(), Some(b'Q'));
    device_end.write_byte(b'R');
    assert_eq!(host_end.drain(), b"R".to_vec());

    assert_eq!(ports::names(&hosts), ["console"]);
    assert!(ports::close(&hosts, "console"));
    assert!(ports::get(&hosts, "console").unwrap().is_none());
    // The Arc outlives the table entry, and a re-open is a fresh port.
    host_end.feed(b"S");
    assert_eq!(ports::open(&hosts, "console").unwrap().pending_input(), 0);
}

#[test]
fn two_builds_with_one_port_name_are_two_ports() {
    // What the process-wide `static` this replaced could not do.
    let left = crate::core::hosts::HostObjects::new();
    let right = crate::core::hosts::HostObjects::new();
    let a = ports::open(&left, "console").unwrap();
    let b = ports::open(&right, "console").unwrap();
    assert!(!Arc::ptr_eq(&a, &b));
    a.feed(b"only mine");
    assert_eq!(b.pending_input(), 0);
}
