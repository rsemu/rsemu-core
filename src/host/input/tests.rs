use super::*;
use alloc::string::ToString;
use alloc::vec;

#[test]
fn an_event_survives_its_own_encoding() {
    for event in [
        InputEvent::Key {
            keysym: Keysym::from_ascii(b'a'),
            down: true,
        },
        InputEvent::Key {
            keysym: Keysym::DELETE,
            down: false,
        },
        InputEvent::Pointer {
            x: 719,
            y: 399,
            buttons: 0b101,
        },
    ] {
        let bytes = event.encode();
        assert_eq!(InputEvent::decode(&bytes), Some(event), "{event:?}");
    }
}

#[test]
fn an_unknown_event_kind_is_none_not_a_panic() {
    let mut bytes = [0u8; EVENT_BYTES];
    bytes[0] = 0xfe;
    assert_eq!(InputEvent::decode(&bytes), None);
}

/// A sink that remembers what it was given.
#[derive(Debug, Default)]
struct Seen(Mutex<Vec<InputEvent>>);

impl InputSink for Seen {
    fn deliver(&self, event: InputEvent) {
        self.0.lock().push(event);
    }
}

#[test]
fn a_feed_decodes_a_payload_and_hands_it_to_every_sink() {
    let seen = Arc::new(Seen::default());
    let feed = Arc::new(Feed::new());
    feed.attach(Arc::clone(&seen) as Arc<dyn InputSink>);
    feed.attach(Arc::clone(&seen) as Arc<dyn InputSink>);
    assert_eq!(feed.len(), 2);
    assert!(!feed.is_empty());

    // Two events in one payload: the common case, and the tie-break the
    // seam gets for free by keeping them in one record.
    let mut payload = Vec::new();
    payload.extend_from_slice(
        &InputEvent::Key {
            keysym: Keysym::SHIFT_L,
            down: true,
        }
        .encode(),
    );
    payload.extend_from_slice(
        &InputEvent::Key {
            keysym: Keysym::from_ascii(b'a'),
            down: true,
        }
        .encode(),
    );
    RecordSink::deliver(&*feed, &payload);

    let got = seen.0.lock().clone();
    assert_eq!(got.len(), 4, "two events, two sinks");
    assert_eq!(
        got[0],
        InputEvent::Key {
            keysym: Keysym::SHIFT_L,
            down: true
        },
        "and in the order they were posted"
    );
}

#[test]
fn a_feed_ignores_a_record_it_cannot_read() {
    let seen = Arc::new(Seen::default());
    let feed = Arc::new(Feed::new());
    feed.attach(Arc::clone(&seen) as Arc<dyn InputSink>);

    // A kind from a newer rsemu, then a good record, then three bytes that
    // are not a record at all. The reader takes what it understands and
    // never panics — this is somebody else's file.
    let mut payload = vec![0xfeu8; EVENT_BYTES];
    payload.extend_from_slice(
        &InputEvent::Pointer {
            x: 1,
            y: 2,
            buttons: 4,
        }
        .encode(),
    );
    payload.extend_from_slice(&[0, 0, 0]);
    RecordSink::deliver(&*feed, &payload);
    assert_eq!(
        seen.0.lock().as_slice(),
        [InputEvent::Pointer {
            x: 1,
            y: 2,
            buttons: 4
        }]
    );
}

#[test]
fn a_channel_names_the_stream() {
    assert_eq!(channel(DEFAULT_STREAM).to_string(), "input:vnc");
    assert!(channel("x").is_kind(KIND));
}

/// The set-2 table here and `dev::pc::kbc`'s set-2-to-set-1 translation
/// table come from the same manual. If they disagree, one of them is wrong
/// — and this is the cheapest possible way to find out.
#[cfg(feature = "dev-pc")]
#[test]
fn the_scan_codes_agree_with_the_controllers_translation_table() {
    use crate::dev::pc::kbc::TRANSLATE;
    // (keysym, the set-1 code the IBM technical reference prints)
    let expected: &[(Keysym, u8)] = &[
        (Keysym::from_ascii(b'a'), 0x1e),
        (Keysym::from_ascii(b'z'), 0x2c),
        (Keysym::from_ascii(b'1'), 0x02),
        (Keysym::from_ascii(b' '), 0x39),
        (Keysym::RETURN, 0x1c),
        (Keysym::ESCAPE, 0x01),
        (Keysym::BACKSPACE, 0x0e),
        (Keysym::TAB, 0x0f),
        (Keysym::SHIFT_L, 0x2a),
        (Keysym::CONTROL_L, 0x1d),
        (Keysym::F1, 0x3b),
        (Keysym::F12, 0x58),
        (Keysym::UP, 0x48),
        (Keysym::LEFT, 0x4b),
    ];
    for (keysym, set1) in expected {
        let sc = set2(*keysym).unwrap_or_else(|| panic!("{keysym} is on an AT keyboard"));
        assert_eq!(
            TRANSLATE[sc.code as usize], *set1,
            "{keysym}: set-2 {:#04x} should translate to set-1 {set1:#04x}",
            sc.code
        );
    }
}

#[test]
fn a_shifted_character_gets_a_shift_the_client_did_not_send() {
    let mut map = KeyMap::new();
    let mut out = Vec::new();
    map.encode(Keysym::from_ascii(b'A'), true, &mut out);
    assert_eq!(out, [SET2_LSHIFT, 0x1c], "shift make, then A make");
    out.clear();
    map.encode(Keysym::from_ascii(b'A'), false, &mut out);
    assert_eq!(
        out,
        [SET2_BREAK, 0x1c, SET2_BREAK, SET2_LSHIFT],
        "A break, then shift break"
    );
}

#[test]
fn a_client_holding_shift_does_not_get_a_second_one() {
    let mut map = KeyMap::new();
    let mut out = Vec::new();
    map.encode(Keysym::SHIFT_L, true, &mut out);
    assert_eq!(out, [SET2_LSHIFT]);
    assert!(map.shift_held());
    out.clear();
    map.encode(Keysym::from_ascii(b'A'), true, &mut out);
    assert_eq!(out, [0x1c], "no synthesised shift on top of a held one");
    map.reset();
    assert!(!map.shift_held());
}

#[test]
fn an_extended_key_carries_its_prefix_both_ways() {
    let mut map = KeyMap::new();
    let mut out = Vec::new();
    map.encode(Keysym::UP, true, &mut out);
    assert_eq!(out, [SET2_EXTEND, 0x75]);
    out.clear();
    map.encode(Keysym::UP, false, &mut out);
    assert_eq!(out, [SET2_EXTEND, SET2_BREAK, 0x75]);
}

#[test]
fn a_key_this_keyboard_does_not_have_produces_nothing() {
    let mut map = KeyMap::new();
    let mut out = Vec::new();
    assert!(
        !map.encode(Keysym(0xfe03), true, &mut out),
        "ISO_Level3_Shift is not on a 101-key board"
    );
    assert!(out.is_empty());
}

#[test]
fn typing_at_a_port_puts_scan_codes_in_it() {
    let port = Arc::new(CharPort::new());
    let sink = KeyboardSink::new(port.clone());
    sink.deliver(InputEvent::Key {
        keysym: Keysym::from_ascii(b'a'),
        down: true,
    });
    sink.deliver(InputEvent::Key {
        keysym: Keysym::from_ascii(b'a'),
        down: false,
    });
    // What the guest would read off the keyboard's data line.
    let mut got = [0u8; 8];
    let n = crate::host::chardev::CharDevice::read(&*port, &mut got);
    assert_eq!(&got[..n], &[0x1c, SET2_BREAK, 0x1c]);
    // A pointer event is not a keystroke and must not become one.
    sink.deliver(InputEvent::Pointer {
        x: 1,
        y: 1,
        buttons: 1,
    });
    assert_eq!(port.pending_input(), 0);
}

#[test]
fn every_sink_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<KeyboardSink>();
    assert_send_sync::<Feed>();
    assert_send_sync::<PadPortSink>();
}

/// The seam's own pad sink, over a port that is not any console: it holds a
/// level, and hands the port the whole held mask on every change.
#[test]
fn a_pad_port_sink_holds_a_level() {
    #[derive(Debug, Default)]
    struct Seen(crate::core::sync::Mutex<alloc::vec::Vec<(usize, u16)>>);
    impl PadPort for Seen {
        fn set(&self, port: usize, mask: u16) {
            self.0.lock().push((port, mask));
        }
    }
    let seen = Arc::new(Seen::default());
    let sink = PadPortSink::new(Arc::clone(&seen) as Arc<dyn PadPort>, 1);
    for (key, down) in [(b'x', true), (b'z', true), (b'x', false), (b'k', true)] {
        sink.deliver(InputEvent::Key {
            keysym: Keysym::from_ascii(key),
            down,
        });
    }
    // `k` is no button, so it changes nothing and is not passed on.
    assert_eq!(
        *seen.0.lock(),
        vec![
            (1, buttons::A),
            (1, buttons::A | buttons::B),
            (1, buttons::B)
        ]
    );
    assert_eq!(sink.held(), buttons::B);

    let hook = PadHook::new("seen", |_| None);
    assert!(take_pad(&[hook], &crate::core::HostObjects::new()).is_none());
}
