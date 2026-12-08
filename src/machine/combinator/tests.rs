use super::*;
use crate::core::state::{MachineShape, Migrations, StateReader, StateWriter};
use crate::core::wire::{Wire, WireIdAllocator};
use ::core::sync::atomic::{AtomicU32, Ordering};

/// A pin that remembers its level and counts every transition, so a pulse
/// is distinguishable from a line that merely ended up back where it was.
#[derive(Debug, Default)]
struct Probe {
    level: AtomicU32,
    edges: AtomicU32,
}

impl WireSink for Probe {
    fn set_level(&self, _src: WireId, _line: u32, level: Level) {
        self.level
            .store(u32::from(level.is_high()), Ordering::Relaxed);
        self.edges.fetch_add(1, Ordering::Relaxed);
    }
}

impl Probe {
    fn high(&self) -> bool {
        self.level.load(Ordering::Relaxed) == 1
    }

    fn edges(&self) -> u32 {
        self.edges.load(Ordering::Relaxed)
    }
}

/// Wire `port` of `dev` to a fresh probe and announce it, as the realize
/// sweep does.
fn probe(dev: &dyn Device, port: &str) -> Arc<Probe> {
    let id = WireIdAllocator::new().alloc();
    let p = Arc::new(Probe::default());
    let wire = Wire::builder()
        .source(id)
        .sink(Arc::clone(&p) as Arc<dyn WireSink>, 0)
        .build_shared();
    dev.connect(port, WireSource::new(wire, id))
        .expect("the pin exists");
    dev.announce(port);
    p
}

/// A driver for one input pin: the sink, and the id to drive it with.
struct Driver {
    sink: Arc<dyn WireSink>,
    src: WireId,
    line: u32,
}

impl Driver {
    fn set(&self, level: Level) {
        self.sink.set_level(self.src, self.line, level);
    }
}

fn driver(dev: &dyn Device, port: &str) -> Driver {
    let src = WireIdAllocator::new().alloc();
    let pin = dev.sink(port, &[src]).expect("the pin exists");
    Driver {
        sink: pin.sink,
        src,
        line: pin.line,
    }
}

fn props(pairs: &[(&str, u64)]) -> Props {
    let mut p = Props::new();
    for (k, v) in pairs {
        p = p.with(*k, *v);
    }
    p
}

#[test]
fn an_inverter_idles_high_and_says_so_at_realize() {
    let not = Combinator::not(&Props::new()).expect("no properties");
    let out = probe(&not, "out");
    assert!(
        out.high(),
        "an undriven net sits low, which contradicts an inverter's idle \
             output — announcing it is exactly what the realize sweep is for"
    );
    let a = driver(&not, "in");
    a.set(Level::High);
    assert!(!out.high());
    a.set(Level::Low);
    assert!(out.high());
}

#[test]
fn an_and_gate_needs_every_input() {
    let and = Combinator::and(&props(&[("inputs", 3)])).expect("three is legal");
    let out = probe(&and, "out");
    let pins: Vec<Driver> = (0..3)
        .map(|i| driver(&and, &alloc::format!("in{i}")))
        .collect();
    assert!(!out.high());
    pins[0].set(Level::High);
    pins[1].set(Level::High);
    assert!(!out.high(), "two of three");
    pins[2].set(Level::High);
    assert!(out.high(), "and the third");
    pins[1].set(Level::Low);
    assert!(!out.high());
}

#[test]
fn an_or_gate_needs_only_one() {
    let or = Combinator::or(&Props::new()).expect("two by default");
    let out = probe(&or, "out");
    let (a, b) = (driver(&or, "in0"), driver(&or, "in1"));
    assert!(!out.high());
    b.set(Level::High);
    assert!(out.high());
    a.set(Level::High);
    b.set(Level::Low);
    assert!(out.high(), "the other source still asserts");
    a.set(Level::Low);
    assert!(!out.high());
}

#[test]
fn a_split_drives_every_output() {
    let split = Combinator::split(&props(&[("outputs", 3)])).expect("three is legal");
    let outs: Vec<Arc<Probe>> = (0..3)
        .map(|i| probe(&split, &alloc::format!("out{i}")))
        .collect();
    driver(&split, "in").set(Level::High);
    for (i, out) in outs.iter().enumerate() {
        assert!(out.high(), "output {i}");
    }
}

#[test]
fn a_gate_is_combinational_and_a_detector_is_not() {
    let and = Combinator::and(&Props::new()).expect("two by default");
    assert!(
        Device::combinational(&and),
        "§4.3's cycle rule rests on this"
    );
    let edge = Edge::new(&Props::new()).expect("rising by default");
    assert!(
        !Device::combinational(&edge),
        "an edge detector holds a bit, so a cycle through it is a handshake"
    );
}

#[test]
fn an_edge_detector_pulses_on_the_transition_it_was_asked_for() {
    for (edge, rising, falling) in [("rising", 1, 0), ("falling", 0, 1), ("both", 1, 1)] {
        let dev = Edge::new(&Props::new().with("edge", edge)).expect("a legal edge");
        let out = probe(&dev, "out");
        let a = driver(&dev, "in");
        let before = out.edges();
        a.set(Level::High);
        // A pulse is two notifications: up, then back down.
        assert_eq!(
            out.edges() - before,
            rising * 2,
            "{edge}: the rising transition"
        );
        let mid = out.edges();
        a.set(Level::Low);
        assert_eq!(
            out.edges() - mid,
            falling * 2,
            "{edge}: the falling transition"
        );
        assert!(!out.high(), "{edge}: a pulse does not stay high");
    }
}

#[test]
fn a_repeated_level_is_not_an_edge() {
    let dev = Edge::new(&Props::new()).expect("rising by default");
    let out = probe(&dev, "out");
    let a = driver(&dev, "in");
    a.set(Level::High);
    let after = out.edges();
    a.set(Level::High);
    assert_eq!(
        out.edges(),
        after,
        "the same level twice is not a transition"
    );
}

#[test]
fn the_detector_remembers_its_level_across_a_snapshot() {
    let saved = Edge::new(&Props::new()).expect("rising by default");
    let _out = probe(&saved, "out");
    driver(&saved, "in").set(Level::High);
    assert!(saved.input_high());

    let image = |dev: &Edge| {
        let mut shape = MachineShape::new();
        shape.add_device("gate", EDGE_CLASS.name).unwrap();
        let mut w = StateWriter::new(shape);
        {
            let mut chunk = w
                .chunk("gate", EDGE_CLASS.name, EDGE_CLASS.version)
                .unwrap();
            Device::save(dev, &mut chunk).unwrap();
        }
        w.to_vec().unwrap()
    };
    let first = image(&saved);

    let restored = Edge::new(&Props::new()).expect("rising by default");
    let out = probe(&restored, "out");
    let a = driver(&restored, "in");
    let reader = StateReader::new(&first).unwrap();
    let chunk = reader
        .load(
            "gate",
            EDGE_CLASS.name,
            EDGE_CLASS.version,
            &Migrations::new(),
        )
        .unwrap();
    Device::load(&restored, &mut chunk.reader()).unwrap();
    assert_eq!(image(&restored), first, "the two images are identical");

    // And the restored detector behaves: the line it thinks is already high
    // is re-announced by the load sweep, and that must not be an edge.
    let before = out.edges();
    a.set(Level::High);
    assert_eq!(
        out.edges(),
        before,
        "a re-announced level turned into a fabricated pulse"
    );
    a.set(Level::Low);
    a.set(Level::High);
    assert!(out.edges() > before, "and a real one still fires");
}

#[test]
fn a_pin_count_out_of_range_is_refused_and_so_is_a_typo() {
    assert!(
        Combinator::and(&props(&[("inputs", 1)])).is_err(),
        "one input"
    );
    assert!(
        Combinator::and(&props(&[("inputs", 17)])).is_err(),
        "too many"
    );
    assert!(Combinator::and(&props(&[("inpts", 2)])).is_err(), "a typo");
    assert!(Combinator::split(&props(&[("outputs", 0)])).is_err());
    assert!(
        Combinator::not(&props(&[("inputs", 2)])).is_err(),
        "no pins to pick"
    );
    assert!(
        Edge::new(&Props::new().with("edge", "sideways")).is_err(),
        "an edge that is neither"
    );
}

#[test]
fn a_pin_a_gate_does_not_have_is_a_configuration_error() {
    let and = Combinator::and(&Props::new()).expect("two by default");
    let id = WireIdAllocator::new().alloc();
    let wire = Wire::builder().source(id).build_shared();
    assert!(
        Device::connect(&and, "in0", WireSource::new(wire, id)).is_err(),
        "an input is not an output"
    );
    assert!(Device::sink(&and, "in2", &[]).is_none(), "only two inputs");
    assert!(Device::sink(&and, "out", &[]).is_none());
    let not = Combinator::not(&Props::new()).expect("no properties");
    assert!(
        Device::sink(&not, "in0", &[]).is_none(),
        "one input, named `in`"
    );
    assert!(Device::sink(&not, "in", &[]).is_some());
}

#[test]
fn every_combinator_has_a_class_a_binding_and_a_schema() {
    use crate::machine::validate::Classes;
    let mut reg = crate::core::registry::Registry::new();
    register(&mut reg).expect("nothing else claims these names");
    let mut b = Bindings::new();
    bind(&mut b).expect("nothing else binds them");
    let mut table = crate::machine::ClassTable::new();
    for schema in schemas() {
        table.insert(schema);
    }
    for name in [
        NOT_CLASS_NAME,
        AND_CLASS_NAME,
        OR_CLASS_NAME,
        SPLIT_CLASS_NAME,
        EDGE_CLASS_NAME,
    ] {
        assert!(table.get(name).is_some(), "{name} has no schema");
    }
    // And `WireCombinators` is what a caller with no registry asks, which
    // was an empty list until these existed — so §4.3's gates were
    // documented and unbuildable at the same time.
    let stock = crate::machine::validate::WireCombinators::new();
    assert!(stock.get(AND_CLASS_NAME).is_some());
    assert_eq!(stock.names().len(), 5);
}
