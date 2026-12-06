use super::*;
use alloc::vec;

#[test]
fn a_ram_store_is_a_capturing_medium() {
    let store = RamStore::new(1024);
    assert_eq!(Medium::capacity(&store), 1024);
    assert_eq!(store.snapshot(), Snapshot::Capture);
    assert!(!store.is_read_only());
    assert!(store.describe().is_empty());
    assert!(Medium::write_at(&store, 512, &[1, 2, 3]).is_ok());
    let mut got = vec![0u8; 3];
    assert!(Medium::read_at(&store, 512, &mut got).is_ok());
    assert_eq!(got, vec![1, 2, 3]);
    assert!(store.flush().is_ok());
}

#[test]
fn a_read_past_the_end_is_bad_access_not_a_silent_zero() {
    let store = RamStore::new(512);
    let mut got = vec![0u8; 8];
    assert_eq!(
        Medium::read_at(&store, 510, &mut got),
        Err(BusError::BadAccess)
    );
}

#[test]
fn a_slot_hands_its_medium_over_exactly_once() {
    let store: Arc<dyn Medium> = Arc::new(RamStore::new(512));
    let slot = MediumSlot::new();
    assert!(!slot.is_occupied());
    assert!(slot.fit(Arc::clone(&store)));
    assert!(slot.is_occupied());
    assert!(!slot.fit(Arc::clone(&store)));
    assert!(slot.take().is_some());
    assert!(slot.take().is_none());
}

#[test]
fn a_policy_round_trips_through_its_name() {
    for policy in [Snapshot::Capture, Snapshot::Reference, Snapshot::Refuse] {
        assert_eq!(Snapshot::from_name(policy.as_str()), Some(policy));
    }
    assert_eq!(Snapshot::from_name("maybe"), None);
}

#[test]
fn a_host_installs_a_medium_under_a_slot_name() {
    let hosts = HostObjects::new();
    let store: Arc<dyn Medium> = Arc::new(RamStore::new(512));
    assert!(install(&hosts, "hd0", Arc::clone(&store)).expect("installed"));
    assert!(!install(&hosts, "hd0", store).expect("a second refused"));
    assert_eq!(names(&hosts), vec![String::from("hd0")]);
    let slot = get(&hosts, "hd0").expect("no type clash").expect("a slot");
    assert!(slot.take().is_some());
    assert!(get(&hosts, "hd1").expect("no type clash").is_none());
}

/// A drive with two bays, which nothing in the tree has yet and which the
/// seam has to support anyway: the naming rule a front end uses falls
/// apart the moment a device has more than one, and a test is cheaper than
/// finding that out from the first two-drive controller.
#[derive(Debug)]
struct TwoBay {
    held: Mutex<[Option<Arc<dyn Medium>>; 2]>,
    protected: Mutex<[bool; 2]>,
}

impl TwoBay {
    fn new() -> Arc<TwoBay> {
        Arc::new(TwoBay {
            held: Mutex::with_rank(MEDIUM_RANK, [const { None }; 2]),
            protected: Mutex::with_rank(LockRank::LEAF, [false; 2]),
        })
    }

    fn index(name: &str) -> Result<usize> {
        match name {
            "a" => Ok(0),
            "b" => Ok(1),
            _ => Err(Error::Config {
                at: name.to_string(),
                message: String::from("two bays, `a` and `b`"),
            }),
        }
    }
}

impl Removable for TwoBay {
    fn bays(&self) -> alloc::vec::Vec<MediaBay> {
        let held = self.held.lock();
        let protected = *self.protected.lock();
        ["a", "b"]
            .iter()
            .enumerate()
            .map(|(i, name)| MediaBay {
                name: String::from(*name),
                summary: alloc::format!("bay {name}"),
                medium: held[i].as_ref().map(|m| MediumInfo {
                    describe: m.describe(),
                    capacity: m.capacity(),
                    write_protected: protected[i] || m.is_read_only(),
                }),
            })
            .collect()
    }

    fn insert(&self, name: &str, medium: Arc<dyn Medium>, write_protect: bool) -> Result<()> {
        let i = TwoBay::index(name)?;
        self.held.lock()[i] = Some(medium);
        self.protected.lock()[i] = write_protect;
        Ok(())
    }

    fn eject(&self, name: &str) -> Result<()> {
        let i = TwoBay::index(name)?;
        self.held.lock()[i] = None;
        self.protected.lock()[i] = false;
        Ok(())
    }
}

#[test]
fn a_port_answers_three_questions_and_takes_two_commands() {
    let port = MediaPort::new(TwoBay::new() as Arc<dyn Removable>);
    assert_eq!(port.bays().len(), 2);
    assert!(port.bays().iter().all(|b| b.medium.is_none()));
    assert!(port.bay("a").is_some());
    assert!(port.bay("c").is_none(), "a bay nothing has");

    port.insert("b", from_bytes(&[1, 2, 3, 4]), true)
        .expect("bay b");
    let b = port.bay("b").expect("bay b").medium.expect("held");
    assert_eq!(b.capacity, 4);
    assert!(b.write_protected, "the host said so");
    assert!(port.bay("a").expect("bay a").medium.is_none(), "not both");

    port.eject("b").expect("bay b");
    assert!(port.bay("b").expect("bay b").medium.is_none());
    // Ejecting an empty bay is the state the caller asked for, not an
    // error: a front end that has to look first has a race.
    port.eject("b").expect("still fine");

    assert!(port.insert("c", from_bytes(&[0]), false).is_err());
    assert!(port.eject("c").is_err());
}

#[test]
fn a_port_travels_as_the_export_a_host_downcasts() {
    // The handle is `Opaque` because it names `Medium`, which lives behind
    // `dev-medium`, and `core/` is never feature-gated. So the cast has to
    // come back, and this is the assertion that it does.
    let port = MediaPort::new(TwoBay::new() as Arc<dyn Removable>);
    let export = port.export();
    let back = export
        .opaque()
        .expect("an opaque handle")
        .clone()
        .downcast::<MediaPort>()
        .expect("and it is a MediaPort");
    back.insert("a", from_bytes(&[7; 16]), false)
        .expect("through the handle");
    assert_eq!(
        port.bay("a").expect("bay a").medium.expect("held").capacity,
        16,
        "the handle and the port are one drive"
    );
}

#[test]
fn slurping_a_medium_reads_all_of_it_and_names_what_refused() {
    let store: Arc<dyn Medium> = Arc::new(RamStore::new(64));
    Medium::write_at(&*store, 0, &[9u8; 64]).expect("in range");
    assert_eq!(slurp("x", &store).expect("it reads"), alloc::vec![9u8; 64]);

    // An empty medium is empty rather than an error — a drive with a
    // zero-length image is a drive with nothing in it.
    let empty: Arc<dyn Medium> = Arc::new(RamStore::new(0));
    assert!(slurp("x", &empty).expect("nothing to read").is_empty());
}
