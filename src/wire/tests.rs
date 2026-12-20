use super::*;
use alloc::vec;

const A: WireId = WireId::new(1);
const B: WireId = WireId::new(2);
const C: WireId = WireId::new(3);
const GATE: WireId = WireId::new(100);
const GATE2: WireId = WireId::new(101);

fn stage_id(n: u64) -> WireId {
    WireId::new(200 + n)
}

/// A sink that does what §4.3 says a sink must do: track which sources are
/// asserting and resolve them itself.
#[derive(Debug)]
struct Irq {
    inputs: FanIn,
    asserted: AtomicBool,
    changes: AtomicUsize,
    calls: AtomicUsize,
    last_line: AtomicUsize,
}

impl Irq {
    fn new(sources: &[WireId]) -> Arc<Self> {
        Arc::new(Irq {
            inputs: FanIn::new(sources),
            asserted: AtomicBool::new(false),
            changes: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            last_line: AtomicUsize::new(0),
        })
    }
    fn level(&self) -> Level {
        Level::from_bool(self.asserted.load(SeqCst))
    }
    fn changes(&self) -> usize {
        self.changes.load(SeqCst)
    }
}

impl WireSink for Irq {
    fn set_level(&self, src: WireId, line: u32, level: Level) {
        self.calls.fetch_add(1, SeqCst);
        self.last_line.store(line as usize, SeqCst);
        if self.inputs.set(src, level) {
            let now = self.inputs.resolve(Resolve::Or).as_bool();
            if self.asserted.swap(now, SeqCst) != now {
                self.changes.fetch_add(1, SeqCst);
            }
        }
    }
}

/// A sink that only remembers the last level it was told, ignoring `src`.
/// Fine on a single-source net, which is all it is used for here.
#[derive(Debug)]
struct Probe {
    level: AtomicBool,
    calls: AtomicUsize,
}

impl Probe {
    fn new() -> Arc<Self> {
        Arc::new(Probe {
            level: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        })
    }
    fn level(&self) -> Level {
        Level::from_bool(self.level.load(SeqCst))
    }
    fn calls(&self) -> usize {
        self.calls.load(SeqCst)
    }
}

impl WireSink for Probe {
    fn set_level(&self, _src: WireId, _line: u32, level: Level) {
        self.level.store(level.as_bool(), SeqCst);
        self.calls.fetch_add(1, SeqCst);
    }
}

/// A gate that reaches its target through a `Weak`, so a feedback loop can
/// be built at all: the strong-reference wiring in this module is
/// deliberately acyclic.
#[derive(Debug)]
struct WeakGate {
    inputs: FanIn,
    target: Weak<Wire>,
    id: WireId,
    invert: bool,
}

impl WireSink for WeakGate {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        if !self.inputs.set(src, level) {
            return;
        }
        let out = self.inputs.resolve(Resolve::Or);
        let out = if self.invert { out.inverted() } else { out };
        if let Some(wire) = self.target.upgrade() {
            wire.set(self.id, out);
        }
    }
}

fn is_send_sync<T: Send + Sync>() {}

#[test]
fn core_types_are_send_and_sync() {
    // Threading is a configuration, not a later port (ROADMAP.md §0).
    is_send_sync::<Wire>();
    is_send_sync::<FanIn>();
    is_send_sync::<WireSource>();
    is_send_sync::<WireSplit>();
    is_send_sync::<WireOr>();
    is_send_sync::<WireAnd>();
    is_send_sync::<WireNot>();
    is_send_sync::<LevelToEdge>();
    is_send_sync::<EdgeLatch>();
    is_send_sync::<WireIdAllocator>();
}

// ---- the bug this design exists to prevent ----------------------------

#[test]
fn wired_or_holds_the_line_when_one_source_deasserts() {
    // The APU deasserts its IRQ while the cartridge is still asserting. A
    // sink that only knew "someone said low" would drop the line here.
    let cpu = Irq::new(&[A, B]);
    let wire = Wire::builder()
        .sources(&[A, B])
        .sink(cpu.clone(), 0)
        .build();

    assert_eq!(cpu.level(), Level::Low);

    wire.set(A, Level::High);
    assert_eq!(cpu.level(), Level::High);

    wire.set(B, Level::High);
    assert_eq!(cpu.level(), Level::High);

    wire.set(A, Level::Low);
    assert_eq!(
        cpu.level(),
        Level::High,
        "the line must stay high while another source asserts"
    );
    assert_eq!(wire.resolve(Resolve::Or), Level::High);

    // Only when the last source deasserts does the line drop.
    wire.set(B, Level::Low);
    assert_eq!(cpu.level(), Level::Low);

    // Two transitions of the resolved line, not four.
    assert_eq!(cpu.changes(), 2);
}

#[test]
fn wired_or_through_an_explicit_or_device() {
    // The same again, with the fan-in made explicit as the DSL's resolver
    // would expand it.
    let probe = Probe::new();
    let out = Wire::builder()
        .source(GATE)
        .sink(probe.clone(), 0)
        .build_shared();
    let gate = Arc::new(WireOr::new(&[A, B], WireSource::new(out, GATE)));
    let net = Wire::builder()
        .sources(&[A, B])
        .sink(gate.clone(), 0)
        .build();

    net.set(A, Level::High);
    net.set(B, Level::High);
    assert_eq!(probe.level(), Level::High);
    net.set(A, Level::Low);
    assert_eq!(probe.level(), Level::High);
    assert_eq!(gate.level(), Level::High);
    net.set(B, Level::Low);
    assert_eq!(probe.level(), Level::Low);
}

#[test]
fn a_source_that_was_never_declared_changes_nothing() {
    // The resolver rejects such a graph; the runtime must not corrupt the
    // net's state on the way to that diagnosis.
    let cpu = Irq::new(&[A]);
    let wire = Wire::builder().source(A).sink(cpu.clone(), 0).build();
    wire.set(A, Level::High);
    assert!(!wire.set(C, Level::Low));
    assert_eq!(cpu.level(), Level::High);
    assert_eq!(wire.level_of(C), None);
    assert!(!wire.inputs().contains(C));
}

#[test]
fn repeating_a_level_delivers_nothing() {
    // Devices assert unconditionally every cycle; that must be free.
    let probe = Probe::new();
    let wire = Wire::builder().source(A).sink(probe.clone(), 0).build();
    assert!(wire.set(A, Level::High));
    assert!(!wire.set(A, Level::High));
    assert!(!wire.set(A, Level::High));
    assert_eq!(probe.calls(), 1);
}

// ---- fan-in and fan-out ------------------------------------------------

#[test]
fn wired_and_needs_every_source() {
    let probe = Probe::new();
    let out = Wire::builder()
        .source(GATE)
        .sink(probe.clone(), 0)
        .build_shared();
    let gate = Arc::new(WireAnd::new(&[A, B], WireSource::new(out, GATE)));
    let net = Wire::builder()
        .sources(&[A, B])
        .sink(gate.clone(), 0)
        .build();

    net.set(A, Level::High);
    assert_eq!(probe.level(), Level::Low);
    net.set(B, Level::High);
    assert_eq!(probe.level(), Level::High);
    net.set(A, Level::Low);
    assert_eq!(probe.level(), Level::Low);
    assert_eq!(gate.level(), Level::Low);
}

#[test]
fn an_and_with_no_sources_reads_as_a_pull_up() {
    let idle = FanIn::new(&[]);
    assert_eq!(idle.resolve(Resolve::And), Level::High);
    assert_eq!(idle.resolve(Resolve::Or), Level::Low);
}

#[test]
fn one_wire_fans_out_to_several_sinks() {
    let a = Probe::new();
    let b = Probe::new();
    let c = Irq::new(&[A]);
    let wire = Wire::builder()
        .source(A)
        .sink(a.clone(), 0)
        .sink(b.clone(), 7)
        .sink(c.clone(), 3)
        .build();
    assert_eq!(wire.sink_count(), 3);

    wire.set(A, Level::High);
    assert_eq!(a.level(), Level::High);
    assert_eq!(b.level(), Level::High);
    assert_eq!(c.level(), Level::High);
    assert_eq!(b.calls(), 1);
    assert_eq!(c.last_line.load(SeqCst), 3, "each sink gets its own line");

    wire.set(A, Level::Low);
    assert_eq!(a.level(), Level::Low);
    assert_eq!(b.level(), Level::Low);
    assert_eq!(c.level(), Level::Low);
}

#[test]
fn a_weak_sink_is_skipped_once_it_is_dropped() {
    let probe = Probe::new();
    let weak: Weak<dyn WireSink> = Arc::downgrade(&(probe.clone() as Arc<dyn WireSink>));
    let wire = Wire::builder().source(A).sink_weak(weak, 0).build();
    wire.set(A, Level::High);
    assert_eq!(probe.level(), Level::High);

    drop(probe);
    // The sink is gone; delivery must be a no-op rather than a panic.
    assert!(wire.set(A, Level::Low));
}

#[test]
fn split_forwards_to_every_output() {
    let x = Probe::new();
    let y = Probe::new();
    let out_x = Wire::builder()
        .source(GATE)
        .sink(x.clone(), 0)
        .build_shared();
    let out_y = Wire::builder()
        .source(GATE)
        .sink(y.clone(), 0)
        .build_shared();
    let split = Arc::new(WireSplit::new(
        &[A],
        vec![WireSource::new(out_x, GATE), WireSource::new(out_y, GATE)],
    ));
    let net = Wire::builder().source(A).sink(split.clone(), 0).build();

    net.set(A, Level::High);
    assert_eq!(x.level(), Level::High);
    assert_eq!(y.level(), Level::High);
    assert_eq!(split.level(), Level::High);
    net.set(A, Level::Low);
    assert_eq!(x.level(), Level::Low);
    assert_eq!(y.level(), Level::Low);
}

#[test]
fn not_inverts_and_nors_multiple_inputs() {
    let probe = Probe::new();
    let out = Wire::builder()
        .source(GATE)
        .sink(probe.clone(), 0)
        .build_shared();
    let inv = Arc::new(WireNot::new(&[A, B], WireSource::new(out, GATE)));
    let net = Wire::builder()
        .sources(&[A, B])
        .sink(inv.clone(), 0)
        .build();

    // Nothing has been driven yet, so the probe has seen nothing; the
    // inverter's own view is correct from the start, and announcing it
    // puts the idle high onto the wire.
    assert_eq!(inv.level(), Level::High);
    assert_eq!(probe.level(), Level::Low);
    inv.announce();
    assert_eq!(probe.level(), Level::High);

    net.set(A, Level::High);
    assert_eq!(probe.level(), Level::Low);
    net.set(B, Level::High);
    assert_eq!(probe.level(), Level::Low);
    net.set(A, Level::Low);
    assert_eq!(probe.level(), Level::Low, "NOR: B still asserts");
    net.set(B, Level::Low);
    assert_eq!(probe.level(), Level::High);
    assert_eq!(inv.level(), Level::High);
}

// ---- edges -------------------------------------------------------------

fn edge_rig(trigger: EdgeTrigger) -> (Wire, Arc<LevelToEdge>, Arc<EdgeLatch>) {
    let latch = Arc::new(EdgeLatch::new(Level::High));
    let out = Wire::builder()
        .source(GATE)
        .sink(latch.clone(), 0)
        .build_shared();
    let det = Arc::new(LevelToEdge::new(&[A], trigger, WireSource::new(out, GATE)));
    let net = Wire::builder().source(A).sink(det.clone(), 0).build();
    (net, det, latch)
}

#[test]
fn rising_edges_only() {
    let (net, det, latch) = edge_rig(EdgeTrigger::Rising);

    net.set(A, Level::High);
    assert!(latch.take(), "a rising edge is latched");
    assert!(!latch.take(), "and taking it clears the latch");
    assert_eq!(det.edge_count(), 1);

    net.set(A, Level::Low);
    assert!(
        !latch.peek(),
        "a falling edge does not fire a rising trigger"
    );
    assert_eq!(det.edge_count(), 1);

    net.set(A, Level::High);
    assert!(latch.take());
    assert_eq!(det.edge_count(), 2);
    assert_eq!(latch.count(), 2);
}

#[test]
fn falling_edges_only() {
    let (net, det, latch) = edge_rig(EdgeTrigger::Falling);

    net.set(A, Level::High);
    assert!(!latch.peek());
    assert_eq!(det.last_level(), Level::High);
    net.set(A, Level::Low);
    assert!(latch.take(), "a falling edge is latched");
    assert_eq!(det.edge_count(), 1);
}

#[test]
fn both_edges() {
    let (net, det, latch) = edge_rig(EdgeTrigger::Both);
    net.set(A, Level::High);
    assert!(latch.take());
    net.set(A, Level::Low);
    assert!(latch.take());
    assert_eq!(det.edge_count(), 2);
}

#[test]
fn an_edge_detector_resolves_its_inputs_before_detecting() {
    // Two sources on one detector: a second source asserting while the
    // first already does is not a new edge, and the first deasserting while
    // the second holds is not a falling edge either.
    let latch = Arc::new(EdgeLatch::new(Level::High));
    let out = Wire::builder()
        .source(GATE)
        .sink(latch.clone(), 0)
        .build_shared();
    let det = Arc::new(LevelToEdge::new(
        &[A, B],
        EdgeTrigger::Both,
        WireSource::new(out, GATE),
    ));
    let net = Wire::builder()
        .sources(&[A, B])
        .sink(det.clone(), 0)
        .build();

    net.set(A, Level::High);
    assert_eq!(det.edge_count(), 1);
    net.set(B, Level::High);
    assert_eq!(det.edge_count(), 1);
    net.set(A, Level::Low);
    assert_eq!(det.edge_count(), 1);
    net.set(B, Level::Low);
    assert_eq!(det.edge_count(), 2);
    assert!(latch.take());
}

#[test]
fn a_pulse_leaves_the_line_where_it_started() {
    // The transient means something only to something that latches it.
    let probe = Probe::new();
    let latch = Arc::new(EdgeLatch::new(Level::High));
    let out = Wire::builder()
        .source(GATE)
        .sink(probe.clone(), 0)
        .sink(latch.clone(), 0)
        .build_shared();
    WireSource::new(out, GATE).pulse(Level::High);
    assert_eq!(probe.level(), Level::Low);
    assert_eq!(probe.calls(), 2, "both transitions are delivered");
    assert!(latch.take());
}

// ---- depth, re-entrancy, cycles ---------------------------------------

#[test]
fn propagation_survives_a_deep_chain() {
    // Sixteen inverters in series: an even number, so the far end follows
    // the near end. Also the stack-depth check.
    const STAGES: u64 = 16;
    let probe = Probe::new();

    // Built from the far end backwards, so each stage can be handed the
    // wire it drives.
    let mut wire = Wire::builder()
        .source(stage_id(STAGES))
        .sink(probe.clone(), 0)
        .build_shared();
    let mut stages: Vec<Arc<WireNot>> = Vec::new();
    for stage in (0..STAGES).rev() {
        let inv = Arc::new(WireNot::new(
            &[stage_id(stage)],
            WireSource::new(wire, stage_id(stage + 1)),
        ));
        stages.push(inv.clone());
        wire = Wire::builder()
            .source(stage_id(stage))
            .sink(inv, 0)
            .build_shared();
    }
    // Bring the chain up as a reset would: announce in topological order,
    // otherwise every stage's undriven output disagrees with its input.
    for inv in stages.iter().rev() {
        inv.announce();
    }
    assert_eq!(probe.level(), Level::Low, "an even chain follows its input");

    wire.set(stage_id(0), Level::High);
    assert_eq!(probe.level(), Level::High);
    wire.set(stage_id(0), Level::Low);
    assert_eq!(probe.level(), Level::Low);
    assert_eq!(wire.unsettled(), 0);
}

/// A sink that mirrors source `A` onto source `B` of the very wire that is
/// notifying it: re-entrancy that settles, because its own change is
/// idempotent.
#[derive(Debug)]
struct Mirror {
    target: Weak<Wire>,
    calls: AtomicUsize,
}

impl WireSink for Mirror {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.calls.fetch_add(1, SeqCst);
        if src == A
            && let Some(wire) = self.target.upgrade()
        {
            wire.set(B, level);
        }
    }
}

#[test]
fn a_sink_may_drive_the_wire_that_is_notifying_it() {
    let mut sink: Option<Arc<Mirror>> = None;
    let wire = Arc::new_cyclic(|me: &Weak<Wire>| {
        let m = Arc::new(Mirror {
            target: me.clone(),
            calls: AtomicUsize::new(0),
        });
        sink = Some(m.clone());
        Wire::builder().sources(&[A, B]).sink(m, 0).build()
    });
    let sink = sink.expect("built");

    wire.set(A, Level::High);
    assert_eq!(wire.level_of(B), Some(Level::High), "B mirrored A");
    assert_eq!(
        sink.calls.load(SeqCst),
        2,
        "the re-entrant change is delivered by the outer pass, once"
    );
    assert_eq!(
        wire.unsettled(),
        0,
        "a settling feedback path is not a loop"
    );

    wire.set(A, Level::Low);
    assert_eq!(wire.level_of(B), Some(Level::Low));
    assert_eq!(wire.unsettled(), 0);
}

#[test]
fn a_combinational_loop_is_bounded_rather_than_fatal() {
    // An inverter wired back into its own input oscillates forever in
    // hardware and would recurse forever in a naive implementation. Here it
    // costs SETTLE_LIMIT passes and a diagnostic.
    let wire = Arc::new_cyclic(|me: &Weak<Wire>| {
        let gate = Arc::new(WeakGate {
            inputs: FanIn::new(&[A, GATE]),
            target: me.clone(),
            id: GATE,
            invert: true,
        });
        Wire::builder().sources(&[A, GATE]).sink(gate, 0).build()
    });

    // A high: the NOR output is low, which is where it already sits, so the
    // loop is stable.
    wire.set(A, Level::High);
    assert_eq!(wire.unsettled(), 0);

    // A low: the output must flip, which flips the input, which flips the
    // output — the classic ring oscillator.
    wire.set(A, Level::Low);
    assert!(
        wire.unsettled() > 0,
        "an oscillating loop must be reported, not hang or overflow"
    );
    // The wire is still usable afterwards; state is not corrupted.
    assert!(wire.level_of(GATE).is_some());
}

#[test]
fn a_two_wire_loop_is_also_bounded() {
    // The cycle runs through two wires, so no single wire's guard catches
    // the re-entry on its first pass. The outer wire's settle limit still
    // ends it, and the stack stays two wires deep.
    let mut inner: Option<Arc<Wire>> = None;
    let w1 = Arc::new_cyclic(|w1: &Weak<Wire>| {
        // Non-inverting relay from w2 back onto w1's GATE2 source.
        let relay = Arc::new(WeakGate {
            inputs: FanIn::new(&[GATE]),
            target: w1.clone(),
            id: GATE2,
            invert: false,
        });
        let w2 = Wire::builder().source(GATE).sink(relay, 0).build_shared();
        inner = Some(w2.clone());
        // One inversion in the loop, so it cannot settle.
        let inv = Arc::new(WireNot::new(&[A, GATE2], WireSource::new(w2, GATE)));
        Wire::builder().sources(&[A, GATE2]).sink(inv, 0).build()
    });
    assert!(inner.is_some());

    w1.set(A, Level::High);
    w1.set(A, Level::Low);
    assert!(w1.unsettled() > 0, "an odd-inversion loop must be bounded");
}

// ---- state -------------------------------------------------------------

#[test]
fn wire_state_round_trips() {
    let cpu = Irq::new(&[A, B]);
    let wire = Wire::builder()
        .sources(&[A, B])
        .sink(cpu.clone(), 0)
        .build();
    wire.set(A, Level::High);
    let saved = wire.snapshot();
    assert_eq!(saved, vec![(A, Level::High), (B, Level::Low)]);

    wire.set(A, Level::Low);
    wire.set(B, Level::High);
    assert_ne!(wire.snapshot(), saved);

    wire.restore(&saved);
    assert_eq!(wire.snapshot(), saved);
    // Restore is silent, so the sink is stale until refreshed: that is the
    // contract, because on a real load the sink restores itself.
    assert_eq!(cpu.inputs.level_of(B), Some(Level::High));
    wire.refresh();
    assert_eq!(cpu.inputs.level_of(A), Some(Level::High));
    assert_eq!(cpu.inputs.level_of(B), Some(Level::Low));
    assert_eq!(cpu.level(), Level::High);
}

#[test]
fn edge_detector_state_round_trips_without_inventing_an_edge() {
    let (net, det, latch) = edge_rig(EdgeTrigger::Rising);
    net.set(A, Level::High);
    assert!(latch.take());
    let saved = det.snapshot();
    assert_eq!(saved.last, Level::High);

    // Later in the timeline the line drops and rises again.
    net.set(A, Level::Low);
    net.set(A, Level::High);
    assert!(latch.take());
    assert_eq!(det.edge_count(), 2);

    // Loading the snapshot back must emit nothing, and must not re-arm the
    // detector for a level that was already high.
    det.restore(&saved);
    latch.clear();
    assert_eq!(det.snapshot(), saved);
    assert!(!latch.peek(), "restoring state emits nothing");
    net.set(A, Level::High);
    assert!(!latch.peek(), "already high: no edge");
}

#[test]
fn latch_state_round_trips() {
    let latch = EdgeLatch::new(Level::High);
    latch.set_level(A, 0, Level::High);
    assert!(latch.snapshot());
    latch.clear();
    latch.restore(true);
    assert!(latch.take());
    assert!(!latch.peek());
}

#[test]
fn fan_in_tracks_and_resolves() {
    let f = FanIn::new(&[B, A, A]);
    assert_eq!(f.sources(), &[A, B], "sorted and deduplicated");
    assert!(f.set(A, Level::High));
    assert!(!f.set(A, Level::High));
    assert_eq!(f.level_of(A), Some(Level::High));
    assert_eq!(f.resolve(Resolve::Or), Level::High);
    assert_eq!(f.resolve(Resolve::And), Level::Low);
    assert!(f.set(B, Level::High));
    assert!(f.all_high());
    assert_eq!(f.resolve(Resolve::And), Level::High);
    f.clear();
    assert!(!f.any_high());
    assert_eq!(f.resolve(Resolve::Or), Level::Low);
    assert!(!f.set(C, Level::High), "an untracked source is ignored");
}

#[test]
fn ids_are_allocated_per_machine_and_never_zero() {
    let alloc = WireIdAllocator::new();
    let first = alloc.alloc();
    let second = alloc.alloc();
    assert_ne!(first, WireId::NONE);
    assert_ne!(first, second);
    assert_eq!(first.raw(), 1);
    // A second machine numbers its wires exactly the same way.
    let other = WireIdAllocator::default();
    assert_eq!(other.alloc(), first);
}

#[test]
fn level_and_edge_helpers() {
    assert_eq!(Level::default(), Level::Low);
    assert_eq!(Level::High.inverted(), Level::Low);
    assert!(Level::from_bool(true).is_high());
    assert!(Level::from_bool(false).is_low());
    assert!(bool::from(Level::High));
    assert_eq!(Level::from(true), Level::High);
    assert_eq!(Edge::between(Level::Low, Level::High), Some(Edge::Rising));
    assert_eq!(Edge::between(Level::High, Level::Low), Some(Edge::Falling));
    assert_eq!(Edge::between(Level::High, Level::High), None);
    assert!(EdgeTrigger::Both.matches(Edge::Falling));
    assert!(!EdgeTrigger::Rising.matches(Edge::Falling));
    assert_eq!(Resolve::And.idle(), Level::High);
    assert_eq!(Resolve::default(), Resolve::Or);
}

#[test]
fn source_port_drives_and_reads_back() {
    let probe = Probe::new();
    let wire = Wire::builder()
        .source(A)
        .sink(probe.clone(), 0)
        .build_shared();
    let port = WireSource::new(wire.clone(), A);
    assert_eq!(port.id(), A);
    assert_eq!(port.level(), Level::Low);
    assert!(port.raise());
    assert_eq!(port.level(), Level::High);
    assert_eq!(probe.level(), Level::High);
    assert!(port.lower());
    assert_eq!(port.level(), Level::Low);
    assert!(Arc::ptr_eq(port.wire(), &wire));
}
// -----------------------------------------------------------------------
// The acknowledge cycle
// -----------------------------------------------------------------------

/// A controller that claims one level, or every cycle when it has no level
/// of its own — the two shapes a real one comes in.
#[derive(Debug)]
struct Claiming {
    level: Option<u8>,
    answer: IntAckResponse,
    asked: AtomicUsize,
}

impl Claiming {
    fn new(level: Option<u8>, answer: IntAckResponse) -> Arc<Claiming> {
        Arc::new(Claiming {
            level,
            answer,
            asked: AtomicUsize::new(0),
        })
    }

    fn asked(&self) -> usize {
        self.asked.load(SeqCst)
    }
}

impl IntAck for Claiming {
    fn acknowledge(&self, cycle: IntAckCycle) -> IntAckResponse {
        self.asked.fetch_add(1, SeqCst);
        match self.level {
            Some(level) if cycle.level() != Some(level) => IntAckResponse::Declined,
            _ => self.answer,
        }
    }
}

#[test]
fn a_cycle_carries_only_what_its_kind_presents() {
    let level = IntAckCycle::at_level(5);
    assert_eq!(level.kind(), IntAckKind::LEVEL);
    assert_eq!(level.level(), Some(5));
    assert_eq!(level.mode(), None);

    // The distinction a bare integer could not make: "no level" is not
    // "level zero".
    let plain = IntAckCycle::vector_only();
    assert_eq!(plain.kind(), IntAckKind::VECTOR);
    assert_eq!(plain.level(), None);
    assert_ne!(plain, IntAckCycle::at_level(0));

    let z80 = IntAckCycle::data_bus(2);
    assert_eq!(z80.mode(), Some(2));
    assert_eq!(z80.level(), None);
    assert_eq!(z80.detail(), 2);
}

#[test]
fn declining_passes_the_cycle_on_and_answering_ends_it() {
    let handlers = IntAckHandlers::new();
    assert!(handlers.is_empty());
    assert_eq!(
        handlers.run(IntAckCycle::at_level(1)),
        IntAckResponse::Declined,
        "nothing attached declines"
    );

    let low = Claiming::new(Some(2), IntAckResponse::Vector(80));
    let high = Claiming::new(Some(5), IntAckResponse::Vector(96));
    handlers.attach(Arc::downgrade(&low) as Weak<dyn IntAck>);
    handlers.attach(Arc::downgrade(&high) as Weak<dyn IntAck>);
    assert_eq!(handlers.len(), 2);

    assert_eq!(
        handlers.run(IntAckCycle::at_level(5)),
        IntAckResponse::Vector(96)
    );
    assert_eq!(low.asked(), 1, "asked, and declined");
    assert_eq!(high.asked(), 1);

    assert_eq!(
        handlers.run(IntAckCycle::at_level(2)),
        IntAckResponse::Vector(80)
    );
    assert_eq!(low.asked(), 2);
    assert_eq!(high.asked(), 1, "a cycle that was taken is not passed on");

    // `VPA` is an answer, not a decline: it ends the cycle too.
    let vpa = Claiming::new(Some(3), IntAckResponse::Autovector);
    let behind = Claiming::new(None, IntAckResponse::Vector(112));
    let chain = IntAckHandlers::new();
    chain.attach(Arc::downgrade(&vpa) as Weak<dyn IntAck>);
    chain.attach(Arc::downgrade(&behind) as Weak<dyn IntAck>);
    assert_eq!(
        chain.run(IntAckCycle::at_level(3)),
        IntAckResponse::Autovector
    );
    assert_eq!(behind.asked(), 0);
    // And when the first one declines, the one behind it answers whatever
    // level it is asked at.
    assert_eq!(
        chain.run(IntAckCycle::at_level(4)),
        IntAckResponse::Vector(112)
    );
    assert_eq!(behind.asked(), 1);
}

#[test]
fn the_same_controller_offered_twice_is_kept_once() {
    let handlers = IntAckHandlers::new();
    let pic = Claiming::new(None, IntAckResponse::Vector(8));
    handlers.attach(Arc::downgrade(&pic) as Weak<dyn IntAck>);
    handlers.attach(Arc::downgrade(&pic) as Weak<dyn IntAck>);
    assert_eq!(handlers.len(), 1, "one controller, two nets");
    assert_eq!(
        handlers.run(IntAckCycle::vector_only()),
        IntAckResponse::Vector(8)
    );
    assert_eq!(pic.asked(), 1);
}

#[test]
fn a_notice_starts_raised_and_is_lowered_only_by_being_taken() {
    let notice = Notice::new();
    assert!(notice.is_raised(), "nothing has been asked yet");
    assert!(notice.is_raised(), "and looking does not lower it");
    assert!(notice.take(), "the first look asks");
    assert!(!notice.is_raised());
    assert!(!notice.take(), "and it is taken once");
    notice.raise();
    notice.raise();
    assert!(notice.take(), "two raises are one ask");
    assert!(!notice.take());
    assert!(Notice::default().is_raised(), "the default is the same one");
}

#[test]
fn a_raise_that_lands_after_the_take_is_still_standing_at_the_next_look() {
    // The order the type's documentation argues from, acted out: the
    // reader takes, the writer changes its answer and raises, the reader
    // asks. Whether or not that ask saw the change, the next look asks
    // again -- which is what makes an ask that raced the change harmless.
    let notice = Notice::new();
    assert!(notice.take());
    notice.raise();
    assert!(notice.is_raised());
    assert!(notice.take());
}

#[test]
fn a_controller_that_makes_no_promise_keeps_no_notice() {
    #[derive(Debug)]
    struct Silent;
    impl LocalController for Silent {
        fn take_startup(&self) -> Startup {
            Startup::NONE
        }
    }
    let notice = Arc::new(Notice::new());
    assert!(notice.take());
    assert!(!Silent.watch(&notice), "the default promises nothing");
    assert!(!notice.is_raised(), "and touches nothing");
    assert_eq!(Arc::strong_count(&notice), 1, "and keeps nothing");
}

#[test]
fn a_controller_the_machine_has_dropped_is_skipped() {
    let handlers = IntAckHandlers::new();
    let gone = Claiming::new(None, IntAckResponse::Vector(1));
    let live = Claiming::new(None, IntAckResponse::Vector(2));
    handlers.attach(Arc::downgrade(&gone) as Weak<dyn IntAck>);
    handlers.attach(Arc::downgrade(&live) as Weak<dyn IntAck>);
    drop(gone);
    assert_eq!(
        handlers.run(IntAckCycle::vector_only()),
        IntAckResponse::Vector(2),
        "the weak edge is the point: a dead controller answers nothing"
    );
    handlers.clear();
    assert!(handlers.is_empty());
}

#[test]
fn a_response_reports_what_it_supplied() {
    assert_eq!(IntAckResponse::Vector(0x40).vector(), Some(0x40));
    assert_eq!(IntAckResponse::Autovector.vector(), None);
    assert!(IntAckResponse::Autovector.answered());
    assert!(!IntAckResponse::Declined.answered());
}

// -- tri-state and per-net resolution ---------------------------------

/// An open-drain stage: it pulls low or it lets go, nothing else.
fn open_drain(wire: &Arc<Wire>, src: WireId, low: bool) {
    wire.drive(src, if low { Drive::Low } else { Drive::HiZ });
}

#[test]
fn a_drive_says_which_of_three_things_a_stage_is_doing() {
    assert_eq!(Drive::strong(Level::High), Drive::High);
    assert_eq!(Drive::weak(Level::Low), Drive::WeakLow);
    assert_eq!(Drive::open_drain(Level::Low), Drive::Low);
    assert_eq!(
        Drive::open_drain(Level::High),
        Drive::HiZ,
        "an open-drain stage asked for a one lets go; that is the whole point"
    );
    assert_eq!(Drive::HiZ.level(), None);
    assert_eq!(Drive::WeakHigh.level(), Some(Level::High));
    assert!(Drive::Low.is_strong() && !Drive::WeakLow.is_strong());
    assert!(Drive::WeakLow.is_weak() && !Drive::Low.is_weak());
    assert!(Drive::HiZ.is_hiz());
    // `Low` and `High` keep codes 0 and 1, which is what lets a snapshot
    // written before tri-state existed still decode.
    assert_eq!(Drive::Low.code(), 0);
    assert_eq!(Drive::High.code(), 1);
    for d in [
        Drive::HiZ,
        Drive::WeakLow,
        Drive::WeakHigh,
        Drive::Low,
        Drive::High,
    ] {
        assert_eq!(Drive::from_code(d.code()), Some(d));
    }
    assert_eq!(Drive::from_code(5), None);
}

#[test]
fn a_pull_up_holds_a_net_nobody_is_driving() {
    let probe = Probe::new();
    let wire = Wire::builder()
        .sources(&[A, B])
        .sink(probe.clone() as Arc<dyn WireSink>, 0)
        .resolved(Pull::Up)
        .build_shared();
    // Nothing has driven anything: every source starts Hi-Z, not low, which
    // is the distinction the mode exists for.
    assert_eq!(wire.drive_of(A), Some(Drive::HiZ));
    assert_eq!(wire.resolve_net(), Level::High);
    wire.refresh();
    assert_eq!(probe.level(), Level::High);
    // One open-drain stage pulls the whole net down...
    open_drain(&wire, A, true);
    assert_eq!(probe.level(), Level::Low);
    // ...and while it holds, the other letting go changes nothing.
    open_drain(&wire, B, false);
    assert_eq!(probe.level(), Level::Low);
    open_drain(&wire, A, false);
    assert_eq!(probe.level(), Level::High);
    assert_eq!(wire.contention(), 0);
}

#[test]
fn a_pull_down_is_the_same_arrangement_upside_down() {
    let probe = Probe::new();
    let wire = Wire::builder()
        .sources(&[A])
        .sink(probe.clone() as Arc<dyn WireSink>, 0)
        .resolved(Pull::Down)
        .build_shared();
    wire.refresh();
    assert_eq!(probe.level(), Level::Low);
    wire.drive(A, Drive::High);
    assert_eq!(
        probe.level(),
        Level::High,
        "a strong driver beats a resistor"
    );
    wire.drive(A, Drive::HiZ);
    assert_eq!(probe.level(), Level::Low);
}

#[test]
fn strength_beats_polarity_and_a_resistor_never_wins() {
    let wire = Wire::builder()
        .sources(&[A, B])
        .resolved(Pull::Up)
        .build_shared();
    wire.drive(A, Drive::WeakLow);
    assert_eq!(
        wire.resolve_net(),
        Level::Low,
        "two resistors in opposition is a divider, not a level; the model \
             answers low and counts it"
    );
    assert!(wire.contention() > 0);
    let before = wire.contention();
    wire.drive(B, Drive::High);
    assert_eq!(
        wire.resolve_net(),
        Level::High,
        "a stage overrules both resistors"
    );
    assert_eq!(
        wire.contention(),
        before,
        "one strong driver is not a fight"
    );
    wire.drive(A, Drive::Low);
    assert_eq!(wire.resolve_net(), Level::Low);
    assert!(
        wire.contention() > before,
        "two stages in opposition is a short"
    );
}

#[test]
fn a_supply_contact_beats_an_output_until_it_opens() {
    for (rail, pad) in [(Level::High, Level::Low), (Level::Low, Level::High)] {
        let probe = Probe::new();
        let wire = Wire::builder()
            .sources(&[A, B])
            .sink(probe.clone() as Arc<dyn WireSink>, 0)
            .resolved(Pull::None)
            .build_shared();
        let contact = WireSource::new(Arc::clone(&wire), A);
        assert!(contact.mark_supply());
        wire.set(B, pad);
        assert_eq!(probe.level(), pad);
        contact.drive(Drive::weak(rail));
        assert_eq!(probe.level(), pad);
        contact.set(rail);
        assert_eq!(probe.level(), rail);
        assert_eq!(wire.resolve_net(), rail);
        assert_eq!(wire.drive_of(B), Some(Drive::strong(pad)));
        contact.release();
        assert_eq!(probe.level(), pad);
        assert_eq!(wire.contention(), 0);
    }
}

#[test]
fn opposing_supplies_contend_even_with_an_output_present() {
    let wire = Wire::builder()
        .sources(&[A, B, C])
        .resolved(Pull::Down)
        .build_shared();
    let vdd = WireSource::new(Arc::clone(&wire), A);
    let gnd = WireSource::new(Arc::clone(&wire), C);
    assert!(vdd.mark_supply() && gnd.mark_supply());
    wire.drive(B, Drive::High);
    gnd.lower();
    assert_eq!(wire.resolve_net(), Level::Low);
    assert_eq!(wire.contention(), 0);
    vdd.raise();
    assert_eq!(wire.resolve_net(), Level::Low);
    assert_eq!(wire.contention(), 1);
    gnd.release();
    assert_eq!(wire.resolve_net(), Level::High);
    assert_eq!(wire.contention(), 1);
}

#[test]
fn supply_strength_comes_from_the_wiring_across_reset_and_restore() {
    let make = || {
        Wire::builder()
            .sources(&[A, B])
            .resolved(Pull::Down)
            .build_shared()
    };
    let original = make();
    assert!(WireSource::new(Arc::clone(&original), B).mark_supply());
    original.drive(A, Drive::Low);
    original.drive(B, Drive::High);
    let saved = original.snapshot_drives();
    assert_eq!(saved, [(A, Drive::Low), (B, Drive::High)]);
    let restored = make();
    assert!(WireSource::new(Arc::clone(&restored), B).mark_supply());
    restored.inputs().clear_to(Drive::HiZ);
    restored.restore_drives(&saved);
    assert_eq!(
        restored.inputs().resolve_drives(Pull::Down),
        (Level::High, false)
    );
    let ordinary = make();
    ordinary.restore_drives(&saved);
    assert_eq!(
        ordinary.inputs().resolve_drives(Pull::Down),
        (Level::Low, true)
    );
}

#[test]
fn only_an_undriven_declared_source_on_a_resolved_wire_can_be_marked() {
    let plain = Wire::builder().sources(&[A]).build_shared();
    assert!(!WireSource::new(plain, A).mark_supply());
    let wire = Wire::builder()
        .sources(&[A])
        .resolved(Pull::Down)
        .build_shared();
    assert!(!WireSource::new(Arc::clone(&wire), B).mark_supply());
    let output = WireSource::new(wire, A);
    output.raise();
    assert!(!output.mark_supply());
}

#[test]
fn a_net_with_no_driver_and_no_resistor_is_reported_rather_than_guessed() {
    let wire = Wire::builder()
        .sources(&[A])
        .resolved(Pull::None)
        .build_shared();
    assert_eq!(wire.resolve_net(), Level::Low);
    wire.refresh();
    assert!(
        wire.contention() > 0,
        "a floating net has no level; answering low is a choice, and the \
             counter is how a machine description finds out it made it"
    );
}

#[test]
fn the_resolution_does_not_depend_on_the_order_drivers_registered_in() {
    // The same three drives, declared both ways round, must resolve alike.
    let forward = Wire::builder()
        .sources(&[A, B, C])
        .resolved(Pull::Up)
        .build_shared();
    let backward = Wire::builder()
        .sources(&[C, B, A])
        .resolved(Pull::Up)
        .build_shared();
    for wire in [&forward, &backward] {
        wire.drive(A, Drive::WeakHigh);
        wire.drive(B, Drive::HiZ);
        wire.drive(C, Drive::Low);
    }
    assert_eq!(forward.resolve_net(), backward.resolve_net());
    assert_eq!(forward.resolve_net(), Level::Low);
    assert_eq!(forward.snapshot_drives(), backward.snapshot_drives());
}

#[test]
fn a_fan_in_keeping_sink_stays_correct_on_a_resolved_net() {
    // The compatibility claim in `deliver_resolved`, asserted: a sink that
    // wired-ORs its sources — which is every non-test sink in the tree —
    // reports the net's resolved level without knowing tri-state exists.
    let irq = Irq::new(&[A, B]);
    let wire = Wire::builder()
        .sources(&[A, B])
        .sink(irq.clone() as Arc<dyn WireSink>, 0)
        .resolved(Pull::Up)
        .build_shared();
    wire.refresh();
    assert_eq!(
        irq.level(),
        Level::High,
        "the pull-up, through an OR-ing sink"
    );
    open_drain(&wire, B, true);
    assert_eq!(
        irq.level(),
        Level::Low,
        "an OR of all-low entries is low, which is what the net says"
    );
    open_drain(&wire, B, false);
    assert_eq!(irq.level(), Level::High);
}

#[test]
fn a_per_sink_net_is_untouched_by_any_of_this() {
    // The default, and what every interrupt line in the tree is: the wire
    // delivers the driver's own level and the sink resolves.
    let irq = Irq::new(&[A, B]);
    let wire = Wire::builder()
        .sources(&[A, B])
        .sink(irq.clone() as Arc<dyn WireSink>, 0)
        .build_shared();
    assert_eq!(wire.mode(), NetMode::PerSink);
    assert_eq!(wire.drive_of(A), Some(Drive::Low), "still low, not Hi-Z");
    wire.set(A, Level::High);
    wire.set(B, Level::High);
    assert_eq!(irq.level(), Level::High);
    wire.set(A, Level::Low);
    assert_eq!(
        irq.level(),
        Level::High,
        "the shared-interrupt case: B still asserts"
    );
    assert_eq!(
        wire.contention(),
        0,
        "a per-sink net cannot express a short"
    );
}

#[test]
fn a_resolved_net_says_nothing_when_a_driver_moves_without_moving_it() {
    let probe = Probe::new();
    let wire = Wire::builder()
        .sources(&[A, B])
        .sink(probe.clone() as Arc<dyn WireSink>, 0)
        .resolved(Pull::Up)
        .build_shared();
    open_drain(&wire, A, true);
    open_drain(&wire, B, true);
    let calls = probe.calls();
    // B letting go while A still holds the net down is not news.
    open_drain(&wire, B, false);
    assert_eq!(probe.calls(), calls);
    assert_eq!(probe.level(), Level::Low);
}

#[test]
fn a_resolved_nets_drives_round_trip_through_a_snapshot() {
    let wire = Wire::builder()
        .sources(&[A, B])
        .resolved(Pull::Up)
        .build_shared();
    wire.drive(A, Drive::Low);
    wire.drive(B, Drive::WeakHigh);
    let saved = wire.snapshot_drives();
    assert_eq!(saved, vec![(A, Drive::Low), (B, Drive::WeakHigh)]);
    let restored = Wire::builder()
        .sources(&[A, B])
        .resolved(Pull::Up)
        .build_shared();
    restored.restore_drives(&saved);
    assert_eq!(
        restored.resolve_net(),
        wire.resolve_net(),
        "a level flattened to two states would have brought the net back \
             at the wrong rail"
    );
    assert_eq!(restored.snapshot_drives(), saved);
}

#[test]
fn a_pull_is_spelled_the_way_a_machine_file_writes_it() {
    assert_eq!(Pull::from_name("up"), Some(Pull::Up));
    assert_eq!(Pull::from_name("down"), Some(Pull::Down));
    assert_eq!(Pull::from_name("none"), Some(Pull::None));
    assert_eq!(Pull::from_name("float"), Some(Pull::None));
    assert_eq!(Pull::from_name("pullup"), None);
    assert_eq!(Pull::Up.name(), "up");
    assert_eq!(Pull::Up.drive(), Drive::WeakHigh);
    assert_eq!(Pull::None.drive(), Drive::HiZ);
    assert_eq!(NetMode::Resolved(Pull::Down).pull(), Pull::Down);
    assert!(!NetMode::PerSink.is_resolved());
}

#[test]
fn a_source_handle_can_let_go_and_read_the_net_back() {
    let wire = Wire::builder()
        .sources(&[A, B])
        .resolved(Pull::Up)
        .build_shared();
    let a = WireSource::new(Arc::clone(&wire), A);
    let b = WireSource::new(Arc::clone(&wire), B);
    a.drive(Drive::Low);
    assert_eq!(a.drive_state(), Drive::Low);
    assert_eq!(
        b.net_level(),
        Level::Low,
        "a pin reads the net, not its own stage — which is how an \
             open-drain bus is sensed at all"
    );
    assert_eq!(b.drive_state(), Drive::HiZ);
    a.release();
    assert_eq!(b.net_level(), Level::High);
}
