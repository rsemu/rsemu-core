//! The assembled machine: what [`realize`](mod@crate::machine::realize) produces
//! and what a run loop drives (`ROADMAP.md` §4).
//!
//! A [`Machine`] owns the four things a running machine is made of — the
//! address spaces (§4.1), the clock forest and scheduler (§4.2), the wire nets
//! (§4.3) and the device instances (§4.4) — plus the one piece of bookkeeping
//! that ties them to a snapshot: a **stable instance path** per device, which
//! is the chunk key §4.5 keys state by.
//!
//! Everything here is `no_std + alloc` and nothing names `std::sync`,
//! `std::thread` or the host clock: rate control takes a [`HostClock`]
//! injected from above the `std` line (invariant 4).
//!
//! [`HostClock`]: crate::sched::HostClock
//!
//! # The run loop
//!
//! ```text
//! run_quantum ─► Scheduler::run_quantum ─► Runnable::run per CPU (budgeted)
//!                                       └► events that came due
//!                    ─► Scheduler::sync_lazy_devices  (catch-up, §4.2)
//!                    ─► Instance::event per fired event
//!                    ─► Deferred::drain  after every handler
//! ```
//!
//! A quantum is bounded by the next event a **lazily advanced** device has of
//! its own, and every such device is caught up at the boundary. That is the
//! *scheduled* half of §4.2's sync-on-access; the *sampled* half fires from
//! inside the device's own `MemOps::read`, through a
//! [`LazyHandle`](crate::sched::LazyHandle) the realizer hands it.
//!
//! [`Machine::run_for`] is **additive** — a span taken whole and the same span
//! taken in pieces reach the same state (§11.6) — because that bound, and every
//! other instant a round may end on, is a function of virtual time and the
//! machine's state rather than of the caller's deadline. A deadline that falls
//! inside a round declines the round instead of splitting it, so a run can
//! return with up to one round's worth of time elapsed and not yet executed.
//! [`Machine::step_until`] is the one path that does split a round, for a
//! debugger, and says so.
//!
//! Which of §4.2's threading modes runs is a `core::sched` concern and the
//! loop above is the same either way:
//! [`Deterministic`](crate::sched::ThreadingMode::Deterministic) is the
//! mode §4.2 requires for record/replay and for the regression suite,
//! [`Parallel`](crate::sched::ThreadingMode::Parallel) runs one job per
//! runnable on the task pool and joins them at the round's boundary, and
//! [`Accel`](crate::sched::ThreadingMode::Accel) is that same round with
//! its elapsed time read off the host clock instead.
//!
//! *Which* one a machine gets is settled in `realize`, and there are three
//! voices: the run (`--threading`, `RealizeOptions::threading`) outranks the
//! board (a `threading` statement in the machine file), which outranks the
//! caller's fallback (`SchedulerConfig::mode`). A board is entitled to say
//! whether its processors are genuinely concurrent, because that is a fact
//! about the hardware; how many host threads to spend on it is not, and stays
//! out of the grammar. `docs/techniques/parallel-execution.md` has the whole
//! argument.
//!
//! What differs above this line is one thing: [`Machine::state_hash`] refuses
//! outside a deterministic mode, because a number a parallel run produces is a
//! sample rather than a baseline and must not be able to become a golden by
//! accident.
//!
//! Events are dispatched **after** the quantum that made them due rather than
//! from inside it, because `Scheduler::run_quantum` collects them into its
//! report. That is not a loss of precision: a quantum never runs past the next
//! deadline, so the machine is standing exactly at the event's instant when the
//! handler runs.
//!
//! # Snapshots
//!
//! [`Machine::save`] writes one chunk per device keyed by instance path, plus
//! three chunks of machine-level state: [`CLOCK_PATH`] for the oscillator
//! forest, [`SCHED_PATH`] for virtual time and the event queue, and
//! [`WIRE_PATH`] for the levels every wire source is driving. A fourth chunk
//! (`/chardev`) saves unread input and the cursor within a declined round.
//! Their paths begin with `/`, which no object name can.
//!
//! The scheduler chunk is there because §4.5 says the scheduler *is*
//! architectural state: the pending events, the front of virtual time and the
//! tie-break sequence counter all have to survive a load, or a restored timer
//! comes back a whole period from firing instead of the forty cycles it was
//! actually at. It is written after the clocks and read back after them too,
//! since the positions it republishes to lazily-advanced devices are derived
//! from the forest's tick counters.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::clock::{ClockForest, DomainId, GlobalTime, OscillatorId, RateRequest};
use crate::device::{Deferred, Device, DeviceClass, ExportId, ResetKind};
use crate::entropy::EntropyMeter;
use crate::error::{Error, Result};
use crate::exec::Exit;
use crate::exec::observe::AccessWatch;
use crate::host::chardev::{CharPort, PORT_CAPACITY};
use crate::machine::builtin::Rail;
use crate::machine::realize::Instance;
use crate::nvram::BatteryRam;
use crate::record::{Mode, Recorder};
use crate::sched::{
    Budget, Consumed, Event, EventId, EventTarget, HostClock, LazyDevice, LazyId, QuantumReport,
    Runnable, RunnableId, Scheduler, SchedulerSnapshot,
};
use crate::space::{AddressSpace, RequesterId};
use crate::spin::Detector as SpinDetector;
use crate::state::{LoadedChunk, MachineShape, Migrations, Sink, Source, StateReader, StateWriter};
use crate::wire::{Drive, Wire, WireId};

/// The snapshot chunk holding the oscillator forest's tick counters.
pub const CLOCK_PATH: &str = "/clock";

/// The class name recorded on the [`CLOCK_PATH`] chunk.
pub const CLOCK_CLASS: &str = "machine.clock";

/// The snapshot chunk holding what every wire source is driving.
pub const WIRE_PATH: &str = "/wires";

/// The class name recorded on the [`WIRE_PATH`] chunk.
pub const WIRE_CLASS: &str = "machine.wires";

/// The snapshot chunk holding the scheduler: virtual time and the event queue.
pub const SCHED_PATH: &str = "/sched";

/// The class name recorded on the [`SCHED_PATH`] chunk.
pub const SCHED_CLASS: &str = "machine.sched";

const INPUT_PATH: &str = "/chardev";
const INPUT_CLASS: &str = "machine.chardev";

/// The version of the machine-level chunks written by this build.
pub const MACHINE_STATE_VERSION: u32 = 1;

/// One address space, with the name the machine description gave it.
///
/// The space is behind an `Arc` because devices that initiate accesses need to
/// hold their own view of it (§4.4's `Initiator`). The topology is *not* frozen
/// by that: every `AddressSpace` method takes `&self`, and a retopology goes
/// through `AddressSpace::topology()`, so a BAR move or a hot-plug can still
/// remap a space this entry has already handed out.
#[derive(Debug)]
pub struct SpaceEntry {
    name: String,
    space: Arc<AddressSpace>,
}

impl SpaceEntry {
    /// The space's name, as the `space` statement spelled it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The space itself.
    pub fn space(&self) -> &Arc<AddressSpace> {
        &self.space
    }
}

/// One device instance and everything the machine knows about it.
#[derive(Debug)]
pub struct DeviceEntry {
    pub(crate) path: String,
    pub(crate) class: &'static DeviceClass,
    pub(crate) device: Arc<dyn Device>,
    pub(crate) instance: Option<Arc<dyn Instance>>,
    pub(crate) domain: Option<DomainId>,
    pub(crate) space: Option<usize>,
    pub(crate) requester: RequesterId,
    pub(crate) runnable: Option<RunnableId>,
    pub(crate) lazy: Option<LazyId>,
}

impl DeviceEntry {
    /// The instance path — the snapshot chunk key (§4.5), stable for the life
    /// of the machine.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The class this instance was built from.
    pub fn class(&self) -> &'static DeviceClass {
        self.class
    }

    /// The device.
    pub fn device(&self) -> &Arc<dyn Device> {
        &self.device
    }

    /// The device's machine-layer view, when its class is bound (see
    /// [`Bindings`](crate::machine::realize::Bindings)).
    pub fn instance(&self) -> Option<&Arc<dyn Instance>> {
        self.instance.as_ref()
    }

    /// The clock domain it runs in, if it declared one.
    pub fn domain(&self) -> Option<DomainId> {
        self.domain
    }

    /// The address space it declared, as an index into [`Machine::spaces`].
    pub fn space_index(&self) -> Option<usize> {
        self.space
    }

    /// Its requester id, as it appears in `MemAttrs` for accesses it initiates.
    pub fn requester(&self) -> RequesterId {
        self.requester
    }

    /// Its scheduler handle, if it takes execution budgets.
    pub fn runnable(&self) -> Option<RunnableId> {
        self.runnable
    }

    /// Its catch-up handle, if it declared itself lazily advanced (§4.2).
    pub fn lazy(&self) -> Option<LazyId> {
        self.lazy
    }
}

/// One wire net: a set of pins that are the same piece of copper.
#[derive(Debug)]
pub struct Net {
    pub(crate) wire: Arc<Wire>,
    pub(crate) sources: Vec<PinRef>,
    /// The supply rail the net is tied to, and the id it drives the net with.
    /// A rail is no device's pin, so it is not among `sources`.
    pub(crate) rail: Option<(Rail, WireId)>,
}

impl Net {
    /// The net itself.
    pub fn wire(&self) -> &Arc<Wire> {
        &self.wire
    }

    /// The device pins driving it, in the order their ids were allocated.
    pub fn sources(&self) -> &[PinRef] {
        &self.sources
    }

    /// The supply rail it is tied to (`wire gnd -> …`), if any. A net with one
    /// has no device among its [`sources`](Net::sources): the validator and
    /// the realizer both refuse a second driver on a rail's copper.
    pub fn rail(&self) -> Option<Rail> {
        self.rail.map(|(rail, _)| rail)
    }
}

/// One end of a wire: a device and one of its pins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinRef {
    /// Index into [`Machine::devices`].
    pub device: usize,
    /// The pin's name, as the device knows it.
    pub port: String,
    /// The id this pin drives the net with, for a source pin.
    pub id: WireId,
}

/// Whether a run may split the scheduling round its deadline lands in.
///
/// [`Stepping::Whole`] is what a run loop wants and what keeps
/// [`Machine::run_for`] additive; [`Stepping::Fragment`] is the debugger's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stepping {
    /// Stop at the deadline, having run only whole rounds.
    Whole,
    /// Run whatever fits before the deadline.
    Fragment,
}

/// The `Runnable` the scheduler sees, wrapping the `Instance` the machine owns.
///
/// The shim exists because the two halves disagree about mutability: §4.6's
/// `Cpu::run` takes `&self` (a device is shared — it is `Send + Sync` with
/// interior mutability), while [`Runnable::run`] takes `&mut self` and the
/// scheduler takes ownership of the box. Forwarding through an `Arc` is the
/// only way to satisfy both without the machine giving up ownership of its own
/// device.
pub(crate) struct RunAdapter {
    inner: Arc<dyn Instance>,
}

impl RunAdapter {
    /// Wrap `inner` so the scheduler can hand it budgets.
    pub(crate) fn new(inner: Arc<dyn Instance>) -> RunAdapter {
        RunAdapter { inner }
    }
}

impl Runnable for RunAdapter {
    fn run(&mut self, budget: Budget) -> Consumed {
        self.inner.run(budget)
    }

    fn idle(&self) -> bool {
        self.inner.run_idle()
    }

    fn parked(&self) -> Option<u64> {
        self.inner.run_parked()
    }
}

/// The [`LazyDevice`] the scheduler sees, wrapping the device the machine owns.
///
/// The same shim as [`RunAdapter`] and for the same reason: a `Device` declares
/// itself lazily advanced through `&self` methods, because a device is shared
/// and holds its state behind interior mutability, while
/// [`LazyDevice::advance_to`] takes `&mut self`. Forwarding through an `Arc` is
/// what satisfies both.
///
/// The `&mut` is not wasted. The scheduler takes the box *out* of its slot for
/// the duration of the call (`core::sched`), so the exclusive borrow is what
/// makes a device that re-enters its own catch-up get
/// [`SchedError::LazyDeviceBusy`](crate::sched::SchedError::LazyDeviceBusy)
/// rather than a deadlock.
pub(crate) struct LazyAdapter {
    inner: Arc<dyn Device>,
    /// Whether the device may be passed by at a round's close when it says
    /// it may: false under
    /// [`RealizeOptions::catch_up_every_round`](crate::machine::RealizeOptions::catch_up_every_round).
    quiet: bool,
}

impl LazyAdapter {
    /// Wrap `inner` so the scheduler can catch it up, letting it be passed
    /// by at a round's close if it declares itself quiet and `quiet` allows.
    pub(crate) fn new(inner: Arc<dyn Device>, quiet: bool) -> LazyAdapter {
        LazyAdapter { inner, quiet }
    }
}

impl LazyDevice for LazyAdapter {
    fn current_tick(&self) -> u64 {
        self.inner.current_tick()
    }

    fn advance_to(&mut self, tick: u64) {
        // `&self` on the device side: `&mut self` here is the scheduler's
        // exclusivity, not the device's.
        self.inner.advance_to(tick);
    }

    fn next_event_tick(&self) -> Option<u64> {
        self.inner.next_event_tick()
    }

    fn next_read_change_tick(&self) -> Option<u64> {
        self.inner.next_read_change_tick()
    }

    fn sampled_every_cycle(&self) -> bool {
        self.inner.sampled_every_cycle()
    }

    fn quiet_between_events(&self) -> bool {
        self.quiet && self.inner.quiet_between_events()
    }

    fn peek(&self) -> Option<Arc<dyn Device>> {
        Some(Arc::clone(&self.inner))
    }
}

/// A realized machine: spaces, clocks, wires and devices, ready to run.
///
/// Built by [`realize`](crate::machine::realize::realize). Nothing observable
/// happens before that call returns, so a description that fails half way
/// leaves no half-wired machine behind (§4.4).
#[derive(Debug)]
pub struct Machine {
    name: String,
    spaces: Vec<SpaceEntry>,
    sched: Scheduler,
    devices: Vec<DeviceEntry>,
    by_path: BTreeMap<String, usize>,
    nets: Vec<Net>,
    sweep: Vec<PinRef>,
    shape: MachineShape,
    deferred: Deferred,
    /// See [`MachineParts::reset_request`].
    reset_request: Option<Arc<crate::device::MachineReset>>,
    /// How many resets this machine has carried out because a device asked
    /// ([`Machine::requested_resets`]), and the kind of the last one. An
    /// embedder's bookkeeping, not machine state: in no snapshot, and not in
    /// the state hash.
    requested_resets: u64,
    last_requested_reset: Option<ResetKind>,
    /// The record/replay seam, if one is attached (§4.5).
    ///
    /// `None` is the ordinary case and costs one `Option` test per scheduling
    /// round, which is nothing against a round. It is deliberately *not* part
    /// of [`MachineParts`]: a recorder is a property of the run, like the
    /// threading mode, and attaching one has to be able to fail — see
    /// [`Machine::set_recorder`].
    recorder: Option<Arc<Recorder>>,
    /// Input accepted before the checkpoint but not yet read by a device
    /// cannot be recovered from the replay cursor alone.
    char_ports: BTreeMap<String, Arc<CharPort>>,
    /// Whether a debugger currently has the machine stopped (§4.3).
    ///
    /// Not machine state and never snapshotted: it belongs to whatever is
    /// debugging, and a snapshot loaded by a plain `rsemu run` is not halted.
    /// It is kept here only so a device realized — or a debugger attached —
    /// after the fact can be told what it missed.
    debug_halted: bool,
    /// The spin detector, if one is armed (`core::spin`).
    ///
    /// `None` is the ordinary case and costs one `Option` test per scheduling
    /// round. Like the recorder it is a property of the *run* rather than of
    /// the description, so it is not in [`MachineParts`] — a caller arms it
    /// after realize and can disarm it again.
    spin: Option<Arc<SpinDetector>>,
    /// How many of the detector's findings the run loop has already turned into
    /// an [`Error::Spin`], so a resumed run reports the next one rather than the
    /// same one for ever.
    spin_reported: usize,
    /// The upgrade steps [`Machine::load`] runs: the
    /// [`BuildOptions::migrations`](crate::machine::BuildOptions::migrations)
    /// the machine was built with. Shared, because a front end building many
    /// machines builds the table once; not machine state, never snapshotted.
    migrations: Arc<Migrations>,
    /// The devices a host attached an access watch to through
    /// [`Machine::attach_access_watch`], by index, ascending: the ones a
    /// round's close asks for a stop.
    ///
    /// Empty is the ordinary case and costs one test per scheduling round.
    /// A property of the run, like the spin detector: not in
    /// [`MachineParts`], in no snapshot, and not in the state hash.
    watched: Vec<usize>,
    /// The stops taken from those devices and not yet handed to the host
    /// ([`Machine::take_access_stops`]).
    access_stops: Vec<AccessStop>,
}

/// A processor that stopped because an
/// [observer](crate::exec::observe::AccessObserver) asked it to: what
/// [`Machine::take_access_stops`] hands a host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AccessStop {
    /// The device that stopped, as an index into [`Machine::devices`].
    pub device: usize,
    /// Its [`WATCH`](crate::exec::ExitReason::WATCH) exit: the instruction
    /// and the first access the observer stopped on, exactly as
    /// [`ExitingCore::run_to_exit`](crate::exec::ExitingCore::run_to_exit)
    /// would have returned it. The instruction is complete.
    ///
    /// Or its [`WATCH_BEFORE`](crate::exec::ExitReason::WATCH_BEFORE) exit,
    /// for a stop taken ahead of the access: the instruction and the access
    /// an observer refused, with nothing of that access made and the
    /// processor still on the instruction.
    /// [`is_before`](AccessStop::is_before) says which.
    pub exit: Exit,
}

impl AccessStop {
    /// Which convention this stop used: `true` when the processor was
    /// stopped **before** the access
    /// ([`WATCH_BEFORE`](crate::exec::ExitReason::WATCH_BEFORE)) and stands
    /// on the instruction, which has not made it; `false` when the
    /// instruction is complete ([`WATCH`](crate::exec::ExitReason::WATCH))
    /// and the processor is past it.
    ///
    /// A host reports the first with the program counter as it is and
    /// resumes through
    /// [`Machine::pass_access_stop`]; it resumes from the second with
    /// nothing to step over. One processor can produce both, for different
    /// accesses — an access it [cannot
    /// refuse](crate::exec::observe::PendingAccess::can_refuse) stops it
    /// afterwards — so this is asked of each stop and not of the device.
    #[must_use]
    pub fn is_before(&self) -> bool {
        self.exit.reason == crate::exec::ExitReason::WATCH_BEFORE
    }
}

/// The parts a realizer hands to [`Machine::assemble`].
///
/// A struct rather than eight positional arguments: every one of them is a
/// `Vec` or a name, and swapping two at a call site would compile.
#[derive(Debug)]
pub(crate) struct MachineParts {
    pub(crate) name: String,
    pub(crate) char_ports: BTreeMap<String, Arc<CharPort>>,
    pub(crate) spaces: Vec<(String, Arc<AddressSpace>)>,
    pub(crate) sched: Scheduler,
    pub(crate) devices: Vec<DeviceEntry>,
    pub(crate) nets: Vec<Net>,
    pub(crate) sweep: Vec<PinRef>,
    pub(crate) shape: MachineShape,
    pub(crate) deferred: Deferred,
    /// This machine's own reset request, which devices file warm resets on.
    pub(crate) reset_request: Option<Arc<crate::device::MachineReset>>,
}

impl Machine {
    /// Assemble a machine from parts. Called by the realizer, and by nothing
    /// else — every field has an invariant the realizer establishes.
    pub(crate) fn assemble(parts: MachineParts) -> Machine {
        let by_path = parts
            .devices
            .iter()
            .enumerate()
            .map(|(i, d)| (d.path.clone(), i))
            .collect();
        // A reset a device asks for mid-round ends the round at the asking
        // instruction (`MachineReset::request`).
        if let Some(request) = &parts.reset_request {
            request.end_turns_with(parts.sched.turn_ender());
        }
        Machine {
            name: parts.name,
            spaces: parts
                .spaces
                .into_iter()
                .map(|(name, space)| SpaceEntry { name, space })
                .collect(),
            sched: parts.sched,
            devices: parts.devices,
            by_path,
            nets: parts.nets,
            sweep: parts.sweep,
            shape: parts.shape,
            deferred: parts.deferred,
            reset_request: parts.reset_request,
            watched: Vec::new(),
            access_stops: Vec::new(),
            requested_resets: 0,
            last_requested_reset: None,
            recorder: None,
            char_ports: parts.char_ports,
            debug_halted: false,
            spin: None,
            spin_reported: 0,
            migrations: Arc::new(Migrations::new()),
        }
    }

    /// The machine's name, as `machine "nes"` wrote it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Every address space, in declaration order.
    pub fn spaces(&self) -> &[SpaceEntry] {
        &self.spaces
    }

    /// One address space by name.
    pub fn space(&self, name: &str) -> Option<&Arc<AddressSpace>> {
        self.spaces
            .iter()
            .find(|s| s.name == name)
            .map(SpaceEntry::space)
    }

    /// Every device instance, in declaration order — which is also reset order.
    pub fn devices(&self) -> &[DeviceEntry] {
        &self.devices
    }

    /// Sample every device's [diagnostics](Device::diagnostics) at one
    /// safe point, in declaration order. Each field is paired with its
    /// device path. The stop guard is released before formatting or I/O
    /// by the caller.
    #[must_use]
    pub fn diagnostics(&self) -> Vec<(&str, crate::Diagnostic)> {
        let _guard = self.stop_the_world();
        let mut fields = Vec::new();
        for entry in self.devices() {
            fields.extend(
                entry
                    .device()
                    .diagnostics()
                    .into_iter()
                    .map(|field| (entry.path(), field)),
            );
        }
        fields
    }

    /// One device by instance path.
    pub fn device(&self, path: &str) -> Option<&DeviceEntry> {
        self.by_path.get(path).and_then(|i| self.devices.get(*i))
    }

    /// The entropy meter the device at `path` publishes, if there is such a
    /// device and it has a random source.
    ///
    /// Observation only ([`core::entropy`](crate::entropy)): reading it
    /// changes nothing about the run, and it is in no snapshot and not in
    /// [`Machine::state_hash`].
    #[must_use]
    pub fn entropy_meter(&self, path: &str) -> Option<Arc<EntropyMeter>> {
        let export = self
            .device(path)?
            .device()
            .export(ExportId::ENTROPY_METER)?;
        EntropyMeter::from_export(&export)
    }

    /// Every device that publishes an entropy meter, with its instance path,
    /// in declaration order.
    ///
    /// What a front end that shows one indicator per random source walks. A
    /// machine with no random source answers with an empty list.
    #[must_use]
    pub fn entropy_meters(&self) -> Vec<(&str, Arc<EntropyMeter>)> {
        self.devices
            .iter()
            .filter_map(|entry| {
                let export = entry.device().export(ExportId::ENTROPY_METER)?;
                Some((entry.path(), EntropyMeter::from_export(&export)?))
            })
            .collect()
    }

    /// Every device that publishes battery-backed RAM, with its instance path,
    /// in declaration order.
    ///
    /// What a front end walks to keep a cartridge's save between runs
    /// ([`core::nvram`](crate::nvram)): read each one when the run ends
    /// or the contents change, and write the kept bytes back after the build
    /// and before the first instruction. A machine with no battery answers
    /// with an empty list.
    #[must_use]
    pub fn battery_rams(&self) -> Vec<(&str, Arc<BatteryRam>)> {
        self.devices
            .iter()
            .filter_map(|entry| {
                let export = entry.device().export(ExportId::BATTERY_RAM)?;
                Some((entry.path(), BatteryRam::from_export(&export)?))
            })
            .collect()
    }

    /// The index of the device at `path`, for scheduling events against it.
    pub fn device_index(&self, path: &str) -> Option<usize> {
        self.by_path.get(path).copied()
    }

    /// Every wire net, in the order the realizer built them.
    pub fn nets(&self) -> &[Net] {
        &self.nets
    }

    /// The scheduler, which owns virtual time and the clock forest.
    pub fn scheduler(&self) -> &Scheduler {
        &self.sched
    }

    /// The scheduler, mutably — for posting events and changing rate control.
    pub fn scheduler_mut(&mut self) -> &mut Scheduler {
        &mut self.sched
    }

    /// The oscillator forest (§4.2).
    pub fn clocks(&self) -> &ClockForest {
        self.sched.forest()
    }

    /// The current virtual instant.
    pub fn now(&self) -> GlobalTime {
        self.sched.now()
    }

    /// The machine's structural fingerprint, which a snapshot is checked
    /// against (§4.5).
    pub fn shape(&self) -> &MachineShape {
        &self.shape
    }

    /// Inject the host's monotonic clock, for rate control.
    ///
    /// Nothing below `host/` may read a wall clock (invariant 4), so the
    /// machine is handed one rather than reaching for it.
    pub fn set_host_clock(&mut self, clock: Box<dyn HostClock>) {
        self.sched.set_host_clock(clock);
    }

    // -----------------------------------------------------------------
    // reset and the realize sweep
    // -----------------------------------------------------------------

    /// Reset every device, then re-announce every wire source (§4.3).
    ///
    /// Devices are reset in **declaration order** — the order the machine file
    /// names them — because a reset order that depends on a hash or on the
    /// wiring is a reset order that changes between runs, and §0 does not allow
    /// that. A device that must be reset after another says so by being
    /// declared after it.
    ///
    /// The deferred queue is drained after each device, so an action a reset
    /// handler pushes runs before the next device is touched, in the order it
    /// was pushed.
    ///
    /// A power-on kind also drops whatever reset a device had asked for and
    /// the machine had not yet carried out
    /// ([`reset_request`](Machine::reset_request)): the power cycle
    /// subsumes it, and carrying it out at the next boundary would reset the
    /// freshly powered board a second time, warm, mid-boot.
    pub fn reset(&mut self, kind: ResetKind) {
        if kind.is_power_on()
            && let Some(request) = &self.reset_request
        {
            let _ = request.take_scopes();
            let _ = request.take();
        }
        self.reset_where(kind, |_| true);
    }

    /// [`reset`](Machine::reset), over the devices whose path `pick` accepts.
    fn reset_where(&mut self, kind: ResetKind, pick: impl Fn(&str) -> bool) {
        // Every lazily advanced device from where a round's close that left
        // none behind would have it (`Scheduler::sync_lazy_devices`): a reset
        // that keeps a counter running counts on from there. Ignored for the
        // reason the clock requests below are.
        let _ = self.sched.sync_every_lazy_device();
        for i in 0..self.devices.len() {
            if !pick(&self.devices[i].path) {
                continue;
            }
            let device = Arc::clone(&self.devices[i].device);
            device.reset(kind);
            self.deferred.drain();
        }
        // A reset is a scheduling boundary like any other: a clock controller
        // that came out of reset on its internal RC has already asked for the
        // rating that says so, and the forest reflects it before the next round
        // computes a budget from it. Ignored rather than propagated because
        // `reset` cannot fail, and a rating the forest refuses leaves it
        // exactly as it was — the first round then reports the same refusal
        // where a caller can see it. Nothing waits for the instant a request
        // was made at, either: a reset lands every one of them here.
        self.sched.release_clock_hold();
        let _ = self.sched.apply_clock_requests();
        self.sweep();
        self.sched.lazy_events_moved();
    }

    /// Tell every device that a debugger has stopped the machine, or let it go.
    ///
    /// The producing end of [`Device::debug_halt`], and the only one. A gdb
    /// stub halts a machine by *not calling the run loop* — there is no flag
    /// anywhere below `host/` that says so, and there is no wire to drive
    /// because nothing inside the machine knows. So the host that stopped it
    /// says so here, and the board's debug unit turns that into the freeze
    /// lines its `DBGMCU_APB1_FZ` bits ask for.
    ///
    /// Broadcast in **declaration order**, like [`reset`](Machine::reset) and
    /// for the same reason, with the deferred queue drained after each device.
    /// Idempotent: telling a machine twice that it is halted changes nothing,
    /// which is what lets a session loop call this every turn from whatever it
    /// already knows rather than having to detect an edge.
    pub fn set_debug_halted(&mut self, halted: bool) {
        if self.debug_halted == halted {
            return;
        }
        self.debug_halted = halted;
        for i in 0..self.devices.len() {
            let device = Arc::clone(&self.devices[i].device);
            device.debug_halt(halted);
            self.deferred.drain();
        }
    }

    /// Whether a debugger has the machine stopped.
    #[must_use]
    pub fn debug_halted(&self) -> bool {
        self.debug_halted
    }

    /// Push every device's host-visible state out to the host.
    ///
    /// What a run ends with. A drive that took a write and has not been asked
    /// to flush it is entitled to hold it — that is a write cache, and it is
    /// what the hardware does — but the entitlement lasts as long as the
    /// machine does, and nothing else in this process is going to write those
    /// bytes. So the machine says so once, here, when it stops.
    ///
    /// Every device is asked even after one fails, because a failure on `hd0`
    /// is no reason to lose `hd1`; the first error is what comes back. The
    /// order is the machine description's, as [`reset`](Machine::reset)'s is
    /// and for the same reason.
    ///
    /// **Not** part of a snapshot: a device whose medium is snapshotted by
    /// reference flushes it in its own `save`, because that reference is only
    /// worth something if the file holds what the guest had written by the
    /// moment the snapshot was taken.
    ///
    /// # Errors
    ///
    /// The first [`Device::flush`] that refused, or the scheduler's refusal to
    /// catch the lazily advanced devices up, which comes first and still
    /// leaves every device asked.
    pub fn flush(&self) -> Result<()> {
        // A round's close may leave a device that declared itself quiet where
        // it stands (`Device::quiet_between_events`), and not every way out of
        // a run brings it to the present: `run_quantum` does not, nor does a
        // run that stops on an error. What such a device holds for the host —
        // a page a program operation finishes writing, a byte a transmitter
        // has yet to shift out — is only there once it has been caught up, so
        // the flush starts from where a device caught up every round would be.
        let mut first = self.sched.sync_every_lazy_device().err().map(Error::from);
        for entry in &self.devices {
            if let Err(e) = entry.device.flush()
                && first.is_none()
            {
                first = Some(e);
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// The realize sweep: walk wire sources in topological order and announce
    /// the level each drives (§4.3).
    ///
    /// Without it a freshly realized — or freshly restored — machine is
    /// inconsistent: an undriven wire sits low, which contradicts an inverter
    /// whose output idles high, and the interrupt line comes up wrong on some
    /// machines and only on some paths. The order is
    /// [`realize_order`](crate::machine::validate::realize_order)'s, so a
    /// source announces before anything that forwards its level.
    pub fn sweep(&mut self) {
        // The rails first: nothing drives them, so they are the roots of every
        // order, and a combinator a rail feeds must see the rail before it
        // announces its own output. Driven on every sweep rather than once at
        // build because it costs nothing — a drive that does not move delivers
        // nothing — and the refresh is what tells a sink that reset its own
        // view of its inputs where the rail still is.
        for net in &self.nets {
            if let Some((rail, id)) = net.rail {
                net.wire.drive(id, rail.drive());
                net.wire.refresh();
            }
        }
        for pin in &self.sweep {
            if let Some(instance) = self.devices[pin.device].instance.as_ref() {
                instance.announce(&pin.port);
            }
        }
        // A net that resolves itself has a level of its own — its
        // [`Pull`](crate::wire::Pull) — which no device announces and
        // which is exactly the level a keypad column or an I²C line idles at
        // while nothing is driving. Announcing drives only move such a net when
        // a driver leaves Hi-Z, so without this the sinks would come up
        // believing a pulled-up line was low. Idempotent; per-sink nets have no
        // level of their own and are left alone.
        for net in &self.nets {
            if net.wire.mode().is_resolved() {
                net.wire.refresh();
            }
        }
        self.deferred.drain();
    }

    // -----------------------------------------------------------------
    // running
    // -----------------------------------------------------------------

    /// Run one scheduler quantum and dispatch whatever came due.
    ///
    /// # Errors
    ///
    /// Whatever the scheduler refuses — an overrun budget, an unimplemented
    /// threading mode — or an event addressed to a device that does not exist.
    pub fn run_quantum(&mut self) -> Result<QuantumReport> {
        self.pump_inputs()?;
        let report = self.sched.run_quantum_until(GlobalTime::MAX)?;
        self.sched.sync_lazy_devices()?;
        // Catching a device up is where it notices its own deadline passed —
        // an `st.rcc` whose PLL has just locked, say — so a clock request can
        // appear here, at the boundary, with nothing in flight. Applying it now
        // rather than one round later is what keeps "the forest says what the
        // registers say" true the moment a caller gets control back.
        self.sched.apply_clock_requests()?;
        self.dispatch(&report)?;
        crate::trace::quantum_report(&report);
        self.collect_access_stops();
        self.take_reset_request();
        Ok(report)
    }

    /// Run until virtual time reaches `deadline`.
    ///
    /// The loop is here rather than in `Scheduler::run_until` because that one
    /// discards the per-quantum report, and the report is where fired events
    /// are: driving it from above is what keeps them from being dropped.
    ///
    /// # Errors
    ///
    /// As [`Machine::run_quantum`], plus a machine whose configuration cannot
    /// advance virtual time at all.
    pub fn run_until(&mut self, deadline: GlobalTime) -> Result<()> {
        self.advance_to(deadline, Stepping::Whole)
    }

    /// Advance to `deadline`, cutting the round it lands in.
    ///
    /// **For a debugger, and not additive.** [`Machine::run_until`] declines a
    /// round the deadline falls inside, because splitting one is the scheduling
    /// boundary that made `run_for` non-additive (§11.6). A debugger stepping a
    /// cycle at a time cannot afford that: waiting for the round to end would
    /// step over every breakpoint between here and its boundary. So this asks
    /// for the fragment, explicitly, at the cost of the property `run_until`
    /// exists to keep.
    ///
    /// # Errors
    ///
    /// As [`Machine::run_quantum`].
    pub fn step_until(&mut self, deadline: GlobalTime) -> Result<()> {
        self.advance_to(deadline, Stepping::Fragment)
    }

    /// Carry out a whole-board reset a device asked for during the quantum
    /// that just ended; the boundary is where nothing is in flight.
    ///
    /// A reset of one chip on the board (`MachineReset::request_scope`) is
    /// carried out here too, warm and in declaration order like the whole
    /// board's, but only over the devices under its instance prefix. It is
    /// not counted by [`requested_resets`](Machine::requested_resets), which
    /// counts the whole board's.
    fn take_reset_request(&mut self) {
        let Some(request) = self.reset_request.clone() else {
            return;
        };
        let scopes = request.take_scopes();
        if let Some(kind) = request.take() {
            // The whole board, which every scoped reset is part of.
            self.reset(kind);
            self.requested_resets += 1;
            self.last_requested_reset = Some(kind);
            return;
        }
        for scope in scopes {
            self.reset_where(ResetKind::Warm, |path| path.starts_with(scope.as_str()));
        }
    }

    /// How many whole-machine resets a device has asked for and this machine
    /// has carried out — an SoC's reset controller latching a cause, a
    /// supervisor's watchdog, a power controller bringing the supply back
    /// ([`MachineReset`](crate::device::MachineReset)).
    ///
    /// The request is taken at a quantum boundary *inside*
    /// [`run_for`](Machine::run_for), so a caller whose one call spans many
    /// rounds cannot see it happen: by the time the call returns the request
    /// is gone and the core has already run its reset sequence. Read this
    /// before and after instead. A board that has work of its own to do when
    /// the chip resets — power-cycle a companion part, drop a pull-up — does
    /// it when the count has moved, without owning the reset.
    ///
    /// Resets a caller performs itself through [`reset`](Machine::reset) are
    /// not counted: the caller already knows about those.
    #[must_use]
    pub fn requested_resets(&self) -> u64 {
        self.requested_resets
    }

    /// The kind of the last reset counted by
    /// [`requested_resets`](Machine::requested_resets): `Warm` for a reset
    /// cause, `Wake` for a return from a powered-down state. `None` until
    /// there has been one.
    #[must_use]
    pub fn last_requested_reset(&self) -> Option<ResetKind> {
        self.last_requested_reset
    }

    /// This machine's reset request: the handle its devices file whole-machine
    /// and per-chip resets on, which the machine takes at its next quantum
    /// boundary. A host holds it to do what a device would — a reset button
    /// wired to the supervisor rather than to one core.
    ///
    /// Every built machine has its own, so a request reaches the machine it
    /// was made on and no other, whatever options the two were built from.
    /// `None` only for a machine assembled without the realizer.
    #[must_use]
    pub fn reset_request(&self) -> Option<&Arc<crate::device::MachineReset>> {
        self.reset_request.as_ref()
    }

    /// One scheduling round towards `limit` and everything a round's close
    /// owes: the report dispatched, the stops and the reset request taken.
    /// The report, and whether a processor stopped for an access watch.
    ///
    /// # Errors
    ///
    /// As [`Machine::run_quantum`], and a spin the detector was told to
    /// stop the run for.
    fn round(&mut self, limit: GlobalTime, stepping: Stepping) -> Result<(QuantumReport, bool)> {
        self.pump_inputs()?;
        let report = match stepping {
            Stepping::Whole => self.sched.run_quantum_until(limit)?,
            Stepping::Fragment => self.sched.step_quantum_until(limit)?,
        };
        // Before the events are dispatched: a handler that reads a lazily
        // advanced device must see it standing on the instant that fired,
        // not on the one the previous quantum ended at.
        self.sched.sync_lazy_devices()?;
        // As in [`Machine::run_quantum`]: the catch-up above is a boundary
        // and a clock controller may have just asked for something at it.
        self.sched.apply_clock_requests()?;
        self.dispatch(&report)?;
        // The scheduler channel's only hook (`core::trace`). It returns
        // before reading the report when nothing is tracing, and is deleted
        // outright in a build without the `trace` feature, so this loop is
        // unchanged for everybody who is not asking a question.
        crate::trace::quantum_report(&report);
        // The same boundary `run_quantum` honours a board reset at: a run
        // driven by `run_until`/`run_for` -- the CLI's, a frontend's --
        // must reboot when the board says so too.
        // A processor an observer stopped has ended its turn, and with
        // it the round: taken here, before a reset the same round asked
        // for can run over the core that stopped.
        let stopped = self.collect_access_stops();
        self.take_reset_request();
        // Budget mode. One `Option` test per round when nothing is armed,
        // which is the same price the recorder already pays.
        if let Some(stuck) = self.spin_stop() {
            return Err(stuck);
        }
        Ok((report, stopped))
    }

    fn advance_to(&mut self, deadline: GlobalTime, stepping: Stepping) -> Result<()> {
        while self.sched.now() < deadline {
            let before = (self.sched.now(), self.sched.reached());
            let (report, stopped) = self.round(deadline, stepping)?;
            if stopped {
                // Short of the deadline, and with every device on the
                // present, as at the bottom of this function: the host is
                // about to look.
                self.sched.sync_every_lazy_device()?;
                return Ok(());
            }
            // A round that ended early behind an instant an earlier call
            // stopped at moves where the machine has been run to and not
            // virtual time (`Scheduler::reached`); it executed, so it is
            // progress, and the rounds after it bring the two level again.
            let ran = self.sched.reached() != before.1
                || report.consumed.iter().any(|(_, ticks)| *ticks != 0);
            if self.sched.now() <= before.0 && !ran {
                // A quantum ends either at its natural boundary or, when the
                // deadline falls before that, at the deadline itself — and the
                // deadline is above `now` or this loop would not have run. So
                // this can only mean a zero quantum, whose grid has every point
                // on top of every other. Reporting it is the only honest
                // option: spinning would hang, and jumping to the deadline
                // through `Scheduler::run_until` would fire events into a
                // report nobody reads.
                return Err(Error::Config {
                    at: self.name.clone(),
                    message: "virtual time did not advance: the scheduler quantum is zero"
                        .to_string(),
                });
            }
        }
        // A round's close may leave a device that declared itself quiet
        // where it stands (`Device::quiet_between_events`), and a host's
        // look between two calls — a debugger's read, a monitor's dump — is
        // a debug access, which advances nothing. So the call hands the
        // machine back with every device on the present, as it always did;
        // the promise a quiet device made is what makes the catch-up here
        // change nothing the next call would not have.
        self.sched.sync_every_lazy_device()?;
        Ok(())
    }

    /// How much virtual time has elapsed that no processor has executed —
    /// [`Scheduler::deferred`]. Zero when every processor stands where
    /// [`Machine::now`] says; [`settle`](Machine::settle) makes it so.
    #[must_use]
    pub fn deferred(&self) -> GlobalTime {
        self.sched.deferred()
    }

    /// Execute what a run left deferred, **without advancing virtual
    /// time**: afterwards every processor stands at [`Machine::now`], on an
    /// instruction boundary, and [`deferred`](Machine::deferred) is zero.
    /// Returns whether anything was deferred; `false` means the machine
    /// already stood there and nothing was done to it.
    ///
    /// # What is deferred, and why a debugger cares
    ///
    /// [`run_until`](Machine::run_until) does not split a scheduling round.
    /// A deadline that falls inside one declines it: virtual time moves to
    /// the deadline, nothing executes, and the round runs whole when more
    /// time is asked for ([`Scheduler::run_quantum_until`]). That is what
    /// makes [`run_for`](Machine::run_for) additive, and it costs a run
    /// loop nothing. It costs a debugger its single step: the processors
    /// stand up to one round behind the clock, so the
    /// [`step_until`](Machine::step_until) of one tick that should retire
    /// one instruction first runs everything deferred — a round's worth of
    /// instructions for one `stepi`.
    ///
    /// The one way round it used to be never to defer: end every free run
    /// on an instant no round straddles, which meant knowing the rule
    /// rounds end by. A multiple of [`SchedulerConfig::quantum`] counted
    /// from the origin is such an instant and stays one —
    /// that much is contract, written on that field — but it is not the
    /// whole rule (a quantum that is a whole number of nanoseconds has its
    /// grid counted in nanoseconds), and a host should not have to repeat
    /// it. So: run to whatever deadline suits, and call this before
    /// stepping.
    ///
    /// # What it does
    ///
    /// Runs the fragment of the declined round that lies before
    /// [`Machine::now`], as [`step_until`](Machine::step_until) would run
    /// it if it could be asked for a deadline of *now* — the same budgets,
    /// the same boundary work, events dispatched, stops and reset requests
    /// taken — and repeats while a fragment ends early, at an event a
    /// device took on inside it, until the processors are level with the
    /// clock. Virtual time does not move. Like `step_until` it puts a
    /// scheduling boundary where the caller stood rather than where the
    /// machine would have put one, so it is **for a debugger, and not
    /// additive**: a run that is settled part way is not comparable,
    /// instruction for instruction, with one that is not. A run that is
    /// never stepped has no reason to call it.
    ///
    /// # When it returns early
    ///
    /// A processor an access watch stops inside the fragment ends it, as it
    /// ends any run: this returns `true` with
    /// [`take_access_stops`](Machine::take_access_stops) holding the stop
    /// and, when the stop closed the round short of the clock,
    /// [`deferred`](Machine::deferred) still above zero. Calling it again
    /// carries on.
    ///
    /// # What it does not do
    ///
    /// Bring level a processor that stands behind its clock for a reason of
    /// its own: one that returned short for a stop in a round that could
    /// not end there (see
    /// [`attach_access_watch`](Machine::attach_access_watch)). No round was
    /// declined for that, [`deferred`](Machine::deferred) does not count it,
    /// and running such a core on is resuming it, which is the caller's
    /// decision. Under
    /// [`ThreadingMode::Accel`](crate::sched::ThreadingMode::Accel) nothing
    /// is ever deferred and this always answers `false`.
    ///
    /// # Errors
    ///
    /// As [`Machine::run_quantum`].
    ///
    /// [`SchedulerConfig::quantum`]: crate::sched::SchedulerConfig::quantum
    pub fn settle(&mut self) -> Result<bool> {
        if self.sched.deferred() == GlobalTime::ZERO {
            return Ok(false);
        }
        let now = self.sched.now();
        while self.sched.deferred() != GlobalTime::ZERO {
            let before = self.sched.frontier();
            let (report, stopped) = self.round(now, Stepping::Fragment)?;
            debug_assert_eq!(self.sched.now(), now, "settling moves no clock");
            // A fragment that neither moved the frontier nor fired anything
            // has nothing more to give: stop rather than spin. Not reached
            // by a scheduler that keeps its own rules — a fragment ends at
            // `now` or, early, further on than it began.
            let moved = self.sched.frontier() != before || !report.fired.is_empty();
            if stopped || !moved {
                break;
            }
        }
        // The host is about to look, as after any run.
        self.sched.sync_every_lazy_device()?;
        Ok(true)
    }

    // -----------------------------------------------------------------
    // watching the guest's memory accesses
    // -----------------------------------------------------------------

    /// Attach `watch` to the device at index `device` of
    /// [`Machine::devices`], replacing any other, or detach with `None` —
    /// [`Device::attach_access_watch`], and its return value: whether the
    /// request is now in force. `false` for a device that cannot observe a
    /// kind the set arms ([`Device::access_watch_kinds`]) and for an index
    /// that names no device; the device then reports nothing.
    ///
    /// This is how a machine-level host — a debugger serving write, read and
    /// access watchpoints — reaches the [access-watch
    /// seam](crate::exec::observe). The observer is called for each covered
    /// access as [`observe`](crate::exec::observe) describes, and one that
    /// answers [`Verdict::Stop`](crate::exec::observe::Verdict::Stop) stops
    /// the run:
    ///
    /// * the processor finishes the instruction, ends its turn there, and
    ///   the scheduling round closes at that instant;
    /// * [`run_until`](Machine::run_until), [`run_for`](Machine::run_for)
    ///   and [`step_until`](Machine::step_until) **return `Ok` at that
    ///   round's close, short of their deadline**, with every device caught
    ///   up to it; [`run_quantum`](Machine::run_quantum) returns as it
    ///   always does;
    /// * [`take_access_stops`](Machine::take_access_stops) says which
    ///   processor stopped and on what.
    ///
    /// So a host that attached a watch asks `take_access_stops` after every
    /// run call, and a host that attached none sees no difference at all:
    /// nothing is asked of any device while no watch is attached here.
    ///
    /// # Where exactly the machine stops
    ///
    /// The processor that stopped stands on the boundary after the
    /// instruction that made the access — that much holds in every threading
    /// mode and is a function of the machine and the watch alone. The rest of
    /// the machine stands where the round closed. Under
    /// [`ThreadingMode::Deterministic`](crate::sched::ThreadingMode::Deterministic),
    /// for a core that ends its turn
    /// ([`TickCursor::end_turn`](crate::sched::TickCursor::end_turn) answered
    /// `true`), that is the same instant: virtual time, every device and
    /// every processor still to take its turn in that round are there, and
    /// only a processor that had *already* taken its turn stands at the end
    /// of the round as it was planned, up to one quantum further on. Where
    /// the core could not end its turn — a round under
    /// [`ThreadingMode::Parallel`](crate::sched::ThreadingMode::Parallel),
    /// a core that takes no stop view — the round runs out as planned, so
    /// virtual time and every other processor are up to one quantum past the
    /// stop and the stopped core makes the difference up when it is run
    /// again. A host that needs every processor on the stopping instruction
    /// steps a tick at a time ([`step_until`](Machine::step_until)), as it
    /// does for a breakpoint; one processor then retires at most one
    /// instruction per call.
    ///
    /// A watch a host attaches to the device directly still stops the core,
    /// but the machine does not look for the stop and its run calls do not
    /// return for it.
    ///
    /// # Stopping before the access
    ///
    /// A watch with a
    /// [before-set](crate::exec::observe::AccessWatch::before_set) asks for
    /// the other convention: the processor stops **on** the instruction,
    /// the access an observer refused not made. Everything above holds with
    /// "the boundary after the instruction" read as "the boundary before
    /// it": the stop is an [`AccessStop`] whose
    /// [`is_before`](AccessStop::is_before) is `true`, and
    /// [`pass_access_stop`](Machine::pass_access_stop) is how the host lets
    /// the instruction happen. Such a watch is accepted only by a device
    /// that says it can refuse every kind the before-set arms
    /// ([`Device::access_refuse_kinds`]) — asked here, before the device
    /// sees the watch — and a refusal leaves the device with no watch at
    /// all. A run call that returns for such a stop may have executed
    /// nothing, when the refused instruction was the next one, and returns
    /// again at once if it is resumed with neither a pass nor a change to
    /// the watch.
    ///
    /// Stepped a tick at a time, the round such a stop closes is the one
    /// tick: the processors whose turn came before the stopped one's have
    /// executed it and stand one tick on, virtual time and everything else
    /// stand on the instruction, and the tick the stopped processor is
    /// then passed through is one instruction of its own.
    ///
    /// Wiring, like the spin detector: a reset does not detach a watch, a
    /// snapshot does not carry one, and a restore leaves it attached.
    /// Detaching discards a stop the device was still holding.
    #[must_use = "a device that cannot observe refuses, and then reports nothing"]
    pub fn attach_access_watch(&mut self, device: usize, watch: Option<AccessWatch>) -> bool {
        let Some(entry) = self.devices.get(device) else {
            return false;
        };
        let armed = watch.as_ref().is_some_and(|w| !w.is_empty());
        // Asked here and not left to the device: a core written before the
        // before-set existed does not know to look at it, and would accept
        // a watch it then never stops for.
        let refusable = watch.as_ref().is_none_or(|w| {
            entry
                .device
                .access_refuse_kinds()
                .contains(w.before_set().kinds())
        });
        let accepted = if refusable {
            entry.device.attach_access_watch(watch)
        } else {
            // Refused means the device reports nothing, as when it refuses
            // for itself.
            let _ = entry.device.attach_access_watch(None);
            false
        };
        let slot = self.watched.binary_search(&device);
        match (armed && accepted, slot) {
            (true, Err(at)) => self.watched.insert(at, device),
            (false, Ok(at)) => {
                self.watched.remove(at);
                // Whatever it stopped on belonged to the watch that is gone.
                let _ = entry.device.take_access_stop();
            }
            _ => {}
        }
        accepted
    }

    /// Arm (`true`) or disarm (`false`) the **pass** of the device at index
    /// `device` of [`Machine::devices`] — [`Device::arm_access_pass`], and
    /// its return value: whether the request is in force. `false` for
    /// arming a device that refuses no access, and for an index that names
    /// no device.
    ///
    /// This is how a host resumes a processor it was handed an
    /// [`AccessStop`] for with [`is_before`](AccessStop::is_before) set.
    /// The next instruction that processor retires is one no observer can
    /// refuse an access of, so the access it was stopped ahead of is made;
    /// the pass is then spent and the watch, never touched, covers the
    /// instruction after. A client's single step is `pass_access_stop`
    /// and one [`step_until`](Machine::step_until) of a tick; its continue
    /// is `pass_access_stop` and [`run_until`](Machine::run_until).
    /// [`exec::observe`](crate::exec::observe#letting-the-instruction-through)
    /// says exactly what spends a pass and what does not.
    ///
    /// The processor's accesses are still reported after the fact while it
    /// passes, so a watch that arms both of its sets over one address hears
    /// of the access twice: refused, and then — let through — made.
    #[must_use = "a device that cannot refuse an access has no pass to arm"]
    pub fn pass_access_stop(&mut self, device: usize, armed: bool) -> bool {
        self.devices
            .get(device)
            .is_some_and(|entry| entry.device.arm_access_pass(armed))
    }

    /// The processors an observer has stopped since this was last called,
    /// oldest first, leaving none.
    ///
    /// One entry per processor per scheduling round at most; several
    /// processors can stop in one round, in the order of
    /// [`Machine::devices`]. See
    /// [`attach_access_watch`](Machine::attach_access_watch).
    pub fn take_access_stops(&mut self) -> Vec<AccessStop> {
        ::core::mem::take(&mut self.access_stops)
    }

    /// Ask every watched device whether its turn ended on a stop, and keep
    /// what they answer. Whether any did.
    fn collect_access_stops(&mut self) -> bool {
        if self.watched.is_empty() {
            return false;
        }
        let before = self.access_stops.len();
        for &device in &self.watched {
            if let Some(exit) = self.devices[device].device.take_access_stop() {
                self.access_stops.push(AccessStop { device, exit });
            }
        }
        self.access_stops.len() != before
    }

    // -----------------------------------------------------------------
    // the spin detector
    // -----------------------------------------------------------------

    /// Watch every processor for a load that repeats `threshold` times without
    /// its value changing, and report it (`core::spin`).
    ///
    /// Returns the detector, which is where the findings go and what
    /// [`Detector::set_stops_the_run`](crate::spin::Detector::set_stops_the_run)
    /// is set on. Arming an already-armed machine changes the threshold and
    /// keeps the same detector, its findings and this run's place in them — so
    /// a caller reaching for this to *adjust* a threshold mid-run neither loses
    /// what has been found already nor has it reported a second time.
    /// [`Machine::disarm_spin_detector`] is how to start over.
    ///
    /// Processors are numbered in [`Machine::devices`] order — declaration
    /// order — and only devices that actually take the detector consume a
    /// number, so `cpu0` in a report is the first processor the description
    /// declares. That numbering is a property of the description and not of the
    /// run, which is what makes two runs of one machine report the same names.
    ///
    /// A threshold of zero disarms — see [`Machine::disarm_spin_detector`],
    /// which is the same thing said out loud.
    pub fn arm_spin_detector(&mut self, threshold: u64) -> Arc<SpinDetector> {
        let detector = match &self.spin {
            Some(existing) => {
                existing.set_threshold(threshold);
                Arc::clone(existing)
            }
            None => {
                let detector = SpinDetector::new(threshold);
                self.spin = Some(Arc::clone(&detector));
                self.spin_reported = 0;
                detector
            }
        };
        self.hand_out_spin_detector();
        detector
    }

    /// Stop watching, and forget what was found.
    ///
    /// The detector is detached from every processor, so a caller still holding
    /// one from [`Machine::arm_spin_detector`] keeps a live handle to an object
    /// nothing reports to any more — which is the honest outcome, and why this
    /// clears it as well.
    pub fn disarm_spin_detector(&mut self) {
        if let Some(detector) = self.spin.take() {
            detector.disarm();
            detector.clear();
        }
        self.spin_reported = 0;
        self.hand_out_spin_detector();
    }

    /// The armed spin detector, if there is one.
    #[must_use]
    pub fn spin_detector(&self) -> Option<&Arc<SpinDetector>> {
        self.spin.as_ref()
    }

    /// Give — or take away — the detector, numbering the runnables as it goes.
    fn hand_out_spin_detector(&self) {
        let mut cpu = 0u32;
        for entry in &self.devices {
            if entry
                .device
                .set_spin_detector(cpu, self.spin.as_ref().map(Arc::clone))
            {
                cpu += 1;
            }
        }
    }

    /// The next finding the run has not already reported, if the detector is
    /// armed and set to stop the run.
    ///
    /// Checked at a round boundary rather than inside one: a processor reports
    /// while it is executing, and unwinding a half-finished round to say so
    /// would need a scheduling boundary this machine does not have. Waiting for
    /// the boundary costs at most one round of virtual time and keeps
    /// `run_for`'s additivity (§11.6) intact.
    ///
    /// A **watermark** rather than clearing the detector, because a caller who
    /// resumes after an error wants the *next* loop rather than the same one
    /// again — and because a machine with three stuck processors has three
    /// findings, and throwing two of them away to avoid repeating the first is
    /// the wrong trade. Nothing is lost: [`Detector::events`] still holds
    /// everything afterwards.
    fn spin_stop(&mut self) -> Option<Error> {
        // Cloned out of the `Option` so the borrow ends before the watermark
        // is moved.
        let detector = Arc::clone(self.spin.as_ref()?);
        if !detector.stops_the_run() {
            return None;
        }
        let event = detector.events().get(self.spin_reported)?.clone();
        self.spin_reported += 1;
        Some(Error::Spin(event))
    }

    /// Run for `span` of virtual time from wherever the machine is now.
    ///
    /// Additive: running for a span and running for the same span in pieces
    /// reach the same state (§11.6). What that costs is that the run stops on
    /// the machine's own scheduling boundaries, so it can return with up to one
    /// round of virtual time elapsed but not yet executed — the next call
    /// executes it, and nothing is lost.
    ///
    /// # Errors
    ///
    /// As [`Machine::run_quantum`].
    pub fn run_for(&mut self, span: GlobalTime) -> Result<()> {
        let deadline = self.sched.now().saturating_add(span);
        self.run_until(deadline)
    }

    /// Post an event for the device at `path`, `ticks` of its own clock domain
    /// from now.
    ///
    /// `token` is handed back to the device untouched: it is a timer index, a
    /// channel number, whatever the device put there.
    ///
    /// # Errors
    ///
    /// If no device is at `path`, if it has no clock domain, or if the clock
    /// conversion overflows.
    pub fn schedule_after_ticks(&mut self, path: &str, ticks: u64, token: u64) -> Result<EventId> {
        let index = self.device_index(path).ok_or_else(|| Error::Config {
            at: path.to_string(),
            message: "no device at this instance path".to_string(),
        })?;
        let domain = self.devices[index].domain.ok_or_else(|| Error::Config {
            at: path.to_string(),
            message: "cannot post an event for a device with no clock domain".to_string(),
        })?;
        let target = EventTarget(u32::try_from(index).unwrap_or(u32::MAX));
        Ok(self
            .sched
            .schedule_after_ticks(domain, ticks, target, token)?)
    }

    /// Deliver every event in `report` to its device, draining the deferred
    /// queue after each handler.
    ///
    /// The drain is per handler, not per quantum: an action a device defers is
    /// meant to run *after that handler returns* and before anything else
    /// observes the machine (§4.7's re-entrancy contract). Batching them to the
    /// end of the quantum would reorder them against the next event.
    fn dispatch(&mut self, report: &QuantumReport) -> Result<()> {
        for event in &report.fired {
            let index = event.target.0 as usize;
            let Some(instance) = self
                .devices
                .get(index)
                .map(|d| d.instance.clone())
                .ok_or_else(|| Error::Config {
                    at: self.name.clone(),
                    message: format!(
                        "event {} is addressed to device {index}, which does not exist",
                        event.id.seq()
                    ),
                })?
            else {
                // A device with no machine-layer view cannot have posted an
                // event, so this is a stale target rather than a lost handler.
                continue;
            };
            instance.event(event.token, &mut self.deferred);
            self.deferred.drain();
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // snapshots
    // -----------------------------------------------------------------

    /// Serialize the whole machine: one chunk per device, keyed by instance
    /// path, plus the clock forest, the scheduler and the wire levels (§4.5).
    /// Includes unread character input on the build's named ports. Host
    /// output and events still waiting to be delivered stay outside the file.
    ///
    /// # Errors
    ///
    /// Whatever a device's `save` reports, or a duplicate instance path.
    pub fn save(&self) -> Result<Vec<u8>> {
        self.save_buffered()?.to_vec()
    }

    /// Capture the same chunks as [`Machine::save`] without assembling
    /// them into a second contiguous buffer. Emit them to a [`Sink`] with
    /// [`StateWriter::write_to`] or inspect them via [`StateWriter::reader`].
    /// The returned snapshot is independent of subsequent machine activity.
    ///
    /// # Errors
    ///
    /// As [`Machine::save`].
    pub fn save_buffered(&self) -> Result<StateWriter> {
        let mut w = self.guest_state()?;
        // During a declined round several posts may share one guest
        // time. Even an empty queue can precede a later post at that
        // time. A replay needs to know where to resume in that group.
        let delivered = self
            .recorder
            .as_ref()
            .filter(|_| {
                !self.char_ports.is_empty() && self.sched.reached() != self.sched.frontier()
            })
            .map(|r| r.delivered_len());
        let mut input = self
            .char_ports
            .iter()
            .map(|(name, port)| (name, port.saved_input()))
            .filter(|(_, bytes)| !bytes.is_empty())
            .peekable();
        if delivered.is_some() || input.peek().is_some() {
            let mut chunk = w.chunk(INPUT_PATH, INPUT_CLASS, MACHINE_STATE_VERSION)?;
            chunk.write_u64(delivered.map_or(u64::MAX, |n| n as u64))?;
            for (name, bytes) in input {
                chunk.write_str(name)?;
                chunk.write_bytes(&bytes)?;
            }
        }
        Ok(w)
    }

    fn guest_state(&self) -> Result<StateWriter> {
        // A device a round's close passed by is saved where one caught up at
        // every close would stand (`Scheduler::sync_lazy_devices`).
        self.sched.sync_every_lazy_device()?;
        let mut w = StateWriter::new(self.shape.clone());
        for entry in &self.devices {
            let mut chunk = w.chunk(&entry.path, entry.class.name, entry.class.version)?;
            entry.device.save(&mut chunk)?;
        }
        {
            let mut chunk = w.chunk(CLOCK_PATH, CLOCK_CLASS, MACHINE_STATE_VERSION)?;
            save_clocks(self.sched.forest(), &mut chunk)?;
        }
        {
            let mut chunk = w.chunk(SCHED_PATH, SCHED_CLASS, MACHINE_STATE_VERSION)?;
            save_sched(&self.sched, &mut chunk)?;
        }
        {
            let mut chunk = w.chunk(WIRE_PATH, WIRE_CLASS, MACHINE_STATE_VERSION)?;
            save_wires(&self.nets, &mut chunk)?;
        }
        Ok(w)
    }

    /// Restore what [`Machine::save`] wrote, upgrading older chunks.
    ///
    /// The migrations are the ones the machine was built with
    /// ([`BuildOptions::migrations`](crate::machine::BuildOptions::migrations),
    /// see [`Machine::migrations`]). A catalog build carries every step the
    /// classes in this build register. For external files consider
    /// [`Machine::load_with_rollback`] to recover from late load errors.
    ///
    /// A chunk already at this build's version costs nothing;
    /// [`Migrations::upgrade`] returns the borrowed bytes untouched when the
    /// versions agree, which is every chunk of a snapshot this build wrote and
    /// so every rewind keyframe.
    ///
    /// # Errors
    ///
    /// As [`Machine::load_with`].
    pub fn load(&mut self, bytes: &[u8]) -> Result<()> {
        let migrations = Arc::clone(&self.migrations);
        self.load_with(bytes, &migrations)
    }

    /// Restore an external snapshot and try to recover the current
    /// machine if a device or its clock settings reject the new state.
    ///
    /// Preflight runs before the backup. A candidate that passes it costs
    /// one additional [`Machine::save_buffered`] of the current state, including RAM.
    /// Use [`Machine::load`] for trusted keyframes when memory is tight.
    ///
    /// Recovery covers serialized state. It cannot undo host output,
    /// changes to external media or other effects outside the snapshot.
    /// The recorder moves only after a successful load.
    ///
    /// # Errors
    ///
    /// Returns the original load error after successful recovery. If
    /// saving the backup fails the candidate is never applied. If recovery
    /// itself fails, the error reports both failures and the machine may
    /// be partially restored.
    pub fn load_with_rollback(&mut self, bytes: &[u8]) -> Result<()> {
        let candidate = self.prepare_load(StateReader::new(bytes)?, &self.migrations)?;
        let backup = self.save_buffered()?;
        if let Err(load) = self.apply_snapshot(candidate, true) {
            // Loading the backup is not a rewind. In particular, keep
            // input that was queued but not delivered before the failure.
            let previous = self.prepare_load(backup.reader(), &self.migrations);
            if let Err(restore) = previous.and_then(|saved| self.apply_snapshot(saved, false)) {
                return Err(Error::State(format!(
                    "load failed ({load}) and rollback failed ({restore}). The machine may be partially restored"
                )));
            }
            return Err(load);
        }
        Ok(())
    }

    /// The upgrade steps [`Machine::load`] runs.
    ///
    /// What [`BuildOptions::migrations`](crate::machine::BuildOptions::migrations)
    /// held when the machine was built; empty for a machine
    /// [`realize`](crate::machine::realize())d directly.
    pub fn migrations(&self) -> &Migrations {
        &self.migrations
    }

    /// Replace the upgrade steps [`Machine::load`] runs.
    pub fn set_migrations(&mut self, migrations: Arc<Migrations>) {
        self.migrations = migrations;
    }

    /// Restore a snapshot, migrating device chunks through `migrations`.
    ///
    /// The table is used **as given**: a caller that wants the build's own
    /// steps as well must start from [`Machine::migrations`] and add to it,
    /// or an old chunk of a class that *does* have a step will be refused.
    /// [`Machine::load`] is that call, and is what almost everything wants.
    ///
    /// The machine's shape is checked first, so a snapshot taken from a
    /// differently-shaped machine fails with a diff naming what moved rather
    /// than by loading nonsense into the wrong device (§4.5).
    ///
    /// The loader resolves all chunks and migrations, checks the scheduler
    /// and parses the clock and wire tables before touching a device.
    /// Device-specific payloads and clock settings that depend on loaded
    /// registers are applied in place. An error during that phase can leave
    /// a partially restored machine. [`Machine::load_with_rollback`] offers
    /// recovery for external snapshots using the machine's migrations.
    ///
    /// The realize sweep runs afterwards: a restored machine is as inconsistent
    /// as a fresh one until every gate drives what its inputs imply.
    ///
    /// # Errors
    ///
    /// A shape mismatch, a missing or mis-classed chunk, a migration hole, or
    /// whatever a device's `load` reports.
    pub fn load_with(&mut self, bytes: &[u8], migrations: &Migrations) -> Result<()> {
        let saved = self.prepare_load(StateReader::new(bytes)?, migrations)?;
        self.apply_snapshot(saved, true)
    }

    fn prepare_load<'a>(
        &self,
        reader: StateReader<'a>,
        migrations: &Migrations,
    ) -> Result<PreparedSnapshot<'a>> {
        reader.check_shape(&self.shape)?;
        // Keep the staged chunks borrowed unless a migration actually
        // rewrites one. In particular, preflight does not copy guest RAM.
        let mut devices = Vec::with_capacity(self.devices.len());
        for entry in &self.devices {
            devices.push(reader.load(
                &entry.path,
                entry.class.name,
                entry.class.version,
                migrations,
            )?);
        }
        let sched = reader.load(SCHED_PATH, SCHED_CLASS, MACHINE_STATE_VERSION, migrations)?;
        let saved_sched = read_sched(self.sched.forest(), &mut sched.reader())?;
        self.sched.validate_snapshot(&saved_sched.snapshot)?;
        let clocks = reader.load(CLOCK_PATH, CLOCK_CLASS, MACHINE_STATE_VERSION, migrations)?;
        let saved_clocks = read_clocks(self.sched.forest(), &mut clocks.reader())?;
        let wires = reader.load(WIRE_PATH, WIRE_CLASS, MACHINE_STATE_VERSION, migrations)?;
        let drives = read_wires(&self.nets, &mut wires.reader())?;
        let mut input = BTreeMap::new();
        let mut delivered = None;
        if reader.find(INPUT_PATH).is_some() {
            let chunk = reader.load(INPUT_PATH, INPUT_CLASS, MACHINE_STATE_VERSION, migrations)?;
            let mut src = chunk.reader();
            let cursor = src.read_u64()?;
            if cursor != u64::MAX {
                delivered = Some(usize::try_from(cursor).map_err(|_| {
                    Error::State("input cursor exceeds the host address range".to_string())
                })?);
            }
            while src.remaining() != 0 {
                let name = src.read_str()?;
                let bytes = src.read_bytes()?;
                if !self.char_ports.contains_key(name) {
                    return Err(Error::State(format!("no character port named {name:?}")));
                }
                if bytes.is_empty() || bytes.len() > PORT_CAPACITY || input.contains_key(name) {
                    return Err(Error::State(format!(
                        "invalid queued input for port {name:?}"
                    )));
                }
                input.insert(name.to_string(), bytes.to_vec());
            }
        }

        Ok(PreparedSnapshot {
            devices,
            saved_sched,
            saved_clocks,
            drives,
            delivered,
            input,
        })
    }

    fn apply_snapshot(&mut self, saved: PreparedSnapshot<'_>, rewind: bool) -> Result<()> {
        let PreparedSnapshot {
            devices,
            saved_sched,
            saved_clocks,
            drives,
            delivered,
            mut input,
        } = saved;
        for (entry, chunk) in self.devices.iter().zip(devices) {
            entry.device.load(&mut chunk.reader())?;
        }
        // Before the clocks, and that order is load-bearing. A rating is
        // asked for by whichever device drives the domain: a controller that
        // has just loaded a configured `PLLCFGR` has asked for the tree the
        // snapshot was taken with, and the unit position about to be restored
        // is counted in that tree's units. Restoring the position first and
        // re-rating afterwards would rescale it a second time.
        //
        // From the board as built, not from whatever this machine's forest
        // had been doing: a device asks only for what its registers imply,
        // and a rating nobody asks for must not be left over from the run
        // being replaced. The clock chunk then has the last word on every
        // rating, where it has one (`save_clocks`): what the devices ask for
        // here is all that a snapshot older than that section brings.
        //
        // Except when the snapshot holds clock requests back for the instant
        // a processor made them at (`Scheduler::clock_hold`): then the
        // registers already say what the forest is only about to become, and
        // the saved forest is the one to restore — the held requests come
        // back with the scheduler and land where they would have.
        self.sched.forest_mut().restore_ratings(&[])?;
        if saved_sched.hold.is_some() {
            let control = self.sched.clock_control();
            let _ = control.take();
            let _ = control.take_gates();
        } else {
            self.sched.apply_clock_requests()?;
        }
        load_clocks(self.sched.forest_mut(), saved_clocks)?;
        // After the clocks: the scheduler's restore republishes every lazily
        // advanced device's domain position, which is only right once the tick
        // counters those positions come from are back.
        load_sched(&mut self.sched, saved_sched);
        load_wires(&self.nets, drives);
        self.deferred.drain();
        // Every input any device has is the saved machine's from here on.
        for entry in &self.devices {
            entry.device.after_load();
            self.deferred.drain();
        }
        self.sweep();
        // A reset a device asked for while it was being put back is not the
        // saved machine's — a snapshot carries none; requests live in the
        // build's host objects, not in the state. A reset pad another device
        // restores low ahead of the controller that remembers it was already
        // low is a falling edge that never happened.
        if let Some(request) = &self.reset_request {
            let _ = request.take();
            let _ = request.take_scopes();
        }
        if rewind {
            self.reposition_recorder(delivered);
        }
        // Seek first: a recorder tells its sinks to discard their queues.
        // Events before the cursor won't play again, even if the guest
        // had only consumed the first byte of a multi-byte event.
        for (name, port) in &self.char_ports {
            port.restore_input(input.remove(name).unwrap_or_default());
        }
        Ok(())
    }

    fn reposition_recorder(&self, delivered: Option<usize>) {
        // A load moves virtual time, so the input seam has to move with it or
        // the next round delivers against an instant the machine has left. This
        // is what makes `Machine::load` sound on its own rather than only
        // inside [`Timeline::rewind_to`](crate::machine::Timeline::rewind_to):
        // a debugger restoring a snapshot gets the same treatment.
        if let Some(recorder) = &self.recorder {
            // Input is stamped with the frontier (`Machine::pump_inputs`).
            let at = self.sched.frontier();
            if self.sched.reached() != at {
                // The snapshot was taken after a declined round
                // (`Scheduler::frontier`), and a round is declined at a round
                // top: the top standing on this frontier has already been and
                // gone, and the input stamped with it is part of the state
                // just loaded. Delivering it again would be delivering it
                // twice.
                recorder.rewind_declined(at, self.sched.now(), delivered);
            } else {
                // The last round executed and nothing has stood on where it
                // ended since: its input is still to come.
                recorder.rewind_to(at);
            }
        }
    }

    /// A hash of the machine's serialized state.
    ///
    /// The regression method of §0 in one call: run deterministically for N
    /// virtual units and compare this number. This hashes the canonical
    /// snapshot without the host's character queues. A replay can already
    /// have queued more input for the same upcoming round than a live
    /// recording at a stop before that round. Hashing streams from the
    /// buffered chunks without assembling another copy of guest RAM.
    ///
    /// # Only in a deterministic machine, and that is structural
    ///
    /// This **refuses** on a machine whose threading mode is not
    /// [`ThreadingMode::Deterministic`]. `ROADMAP.md` §0 makes reproducibility
    /// a property of the mode rather than of the thread count, and §4.2 calls
    /// [`ThreadingMode::Parallel`] non-deterministic in as many words — so a
    /// number taken from a parallel run is not a regression baseline, it is a
    /// sample. Refusing here is what makes that structural instead of a comment
    /// somebody has to have read: a conformance suite, a frame-hash golden or a
    /// replay trace cannot be blessed against a parallel run by accident,
    /// because the call that would produce the number returns an error.
    ///
    /// [`Machine::nondeterministic_state_hash`] is for the caller that wants
    /// the number anyway — a snapshot round-trip inside one run, where both
    /// sides come from the same execution and no golden is being written. Its
    /// name is the documentation.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if the machine is not in a deterministic threading
    /// mode; otherwise as [`Machine::save`].
    ///
    /// [`ThreadingMode`]: crate::sched::ThreadingMode
    /// [`ThreadingMode::Deterministic`]: crate::sched::ThreadingMode::Deterministic
    /// [`ThreadingMode::Parallel`]: crate::sched::ThreadingMode::Parallel
    pub fn state_hash(&self) -> Result<u64> {
        let mode = self.sched.config().mode;
        if !mode.is_deterministic() {
            return Err(Error::Config {
                at: self.name.clone(),
                message: format!(
                    "a state hash from `{mode}` threading is not reproducible and must not \
                     become a golden (ROADMAP.md 4.2); run the machine in `deterministic` \
                     threading, or say `nondeterministic_state_hash` and mean it"
                ),
            });
        }
        self.nondeterministic_state_hash()
    }

    /// A hash of the machine's serialized state, whatever the threading mode.
    ///
    /// The escape hatch [`Machine::state_hash`] describes. Legitimate when both
    /// sides of the comparison come from **one run** — a snapshot taken and
    /// restored inside the same execution, a device's state before and after a
    /// reset. Never legitimate as a value checked into a test, a ledger or a
    /// golden file, because a parallel run does not produce the same one twice.
    ///
    /// # Errors
    ///
    /// As [`Machine::save`].
    pub fn nondeterministic_state_hash(&self) -> Result<u64> {
        let mut hash = StateHash(0xcbf2_9ce4_8422_2325);
        self.guest_state()?.write_to(&mut hash)?;
        Ok(hash.0)
    }

    /// Compute the same regression hash as [`Machine::state_hash`] from
    /// a parsed snapshot, before migrations and without loading a machine.
    /// This omits host character queues. Compare the full files to include
    /// them. A file alone cannot establish deterministic execution.
    ///
    /// # Errors
    ///
    /// Reports an error if the snapshot shape cannot be encoded.
    pub fn snapshot_hash(snapshot: &StateReader<'_>) -> Result<u64> {
        let mut hash = StateHash(0xcbf2_9ce4_8422_2325);
        snapshot.write_without(&mut hash, INPUT_PATH)?;
        Ok(hash.0)
    }

    // -----------------------------------------------------------------
    // record / replay (§4.5)
    // -----------------------------------------------------------------

    /// Attach the record/replay seam.
    ///
    /// From here on, the top of every scheduling round drains the recorder:
    /// in [`Mode::Record`] whatever the host has posted since the last round is
    /// stamped with the round's own instant ([`Scheduler::frontier`]), logged
    /// and delivered; in
    /// [`Mode::Replay`] the logged events due at that instant are delivered and
    /// the host is ignored. [`core::record`](crate::record) argues why
    /// delivery has to happen there and nowhere else.
    ///
    /// The machine's [`MachineShape`] is written onto the log, so a recording
    /// taken here and replayed into a different board fails with a diff.
    ///
    /// # Only in a deterministic machine, and that is structural
    ///
    /// This **refuses** on a machine whose threading mode is not
    /// [`ThreadingMode::Deterministic`], exactly as [`Machine::state_hash`]
    /// does and for the same reason. `ROADMAP.md` §4.2 makes
    /// [`ThreadingMode::Deterministic`] a requirement of record/replay in as
    /// many words, and the honest reason is narrower than "parallel is
    /// non-deterministic": `Scheduler::run_quantum` *does* join every job
    /// before a round returns, so the round boundaries this seam timestamps
    /// against are reproducible under `parallel` too. What is not reproducible
    /// is what happens **inside** a round — two CPU threads interleaving their
    /// accesses to shared memory in an order the host picks, and reporting back
    /// tick counts that depend on what they read. No input log can recover
    /// that, so a recording taken from a parallel run would replay into a
    /// different machine while looking entirely valid. Refusing here is what
    /// makes that impossible rather than merely documented.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if the machine is not in a deterministic threading
    /// mode.
    ///
    /// [`Mode::Record`]: crate::record::Mode::Record
    /// [`Mode::Replay`]: crate::record::Mode::Replay
    /// [`ThreadingMode`]: crate::sched::ThreadingMode
    /// [`ThreadingMode::Deterministic`]: crate::sched::ThreadingMode::Deterministic
    pub fn set_recorder(&mut self, recorder: Arc<Recorder>) -> Result<()> {
        let mode = self.sched.config().mode;
        if !mode.is_deterministic() {
            return Err(Error::Config {
                at: self.name.clone(),
                message: format!(
                    "a recording of a `{mode}` run cannot be replayed: the round boundaries \
                     are reproducible but what happens inside a round is not, so no input log \
                     can restore it (ROADMAP.md 4.2). Run the machine in `deterministic` \
                     threading to record it"
                ),
            });
        }
        // A replaying recorder arrived carrying the shape of the board its
        // recording was taken from, and until now the line below simply
        // overwrote it — so a recording of one machine replayed into another
        // delivered its input to whatever device answered to the same channel
        // name, which is the failure §4.5 says must be a diff. An empty shape
        // is unknown provenance (a log built by hand) rather than a mismatch,
        // and is not checked.
        if recorder.mode() == Mode::Replay {
            let recorded = recorder.shape();
            if !recorded.is_empty() {
                let diff = recorded.diff(&self.shape);
                if !diff.is_empty() {
                    return Err(Error::State(format!(
                        "this recording was taken from a differently shaped machine: {diff}"
                    )));
                }
            }
        }
        recorder.set_shape(self.shape.clone());
        self.recorder = Some(recorder);
        Ok(())
    }

    /// Detach the seam, returning whatever was attached.
    pub fn take_recorder(&mut self) -> Option<Arc<Recorder>> {
        self.recorder.take()
    }

    /// The attached seam, if there is one.
    #[inline]
    pub fn recorder(&self) -> Option<&Arc<Recorder>> {
        self.recorder.as_ref()
    }

    /// Deliver the input due at this round top.
    ///
    /// Called at the top of every scheduling round, which is the only place a
    /// non-deterministic input may enter a machine. Standing exactly on a round
    /// boundary is what makes the instant a function of the guest's timeline
    /// rather than of the host thread that posted.
    ///
    /// # Once per frontier, and stamped with it
    ///
    /// An input is stamped with an instant, and a replay delivers it at the
    /// first round top that has reached the stamp. For that to be the top the
    /// recording delivered it at, the instant has to be one every slicing of
    /// the run agrees on, and virtual time is not: a caller's deadline inside
    /// a round declines the round and moves virtual time to the deadline
    /// with nothing executed, so a run sliced finely has round tops — one per
    /// call — that a run taken whole does not, all of them before the round
    /// that finally executes. Stamped with virtual time, an input taken at one
    /// of those was stamped with the caller's deadline; a replay sliced more
    /// coarsely first stood on that instant only *after* executing the round
    /// the recording had delivered it before, and the guest saw it one round
    /// late.
    ///
    /// The instant every slicing agrees on is where the last executed round
    /// ended ([`Scheduler::frontier`]): it moves only when a round executes,
    /// and the same rounds execute however the run is cut. Every top that
    /// shares a frontier comes before the same round, with nothing executed
    /// between them, so the recorder is drained at **each** of them: input
    /// the host posts while the machine stands on a frontier is delivered
    /// there and stamped with it, and a replay that delivers it at the first
    /// top on that frontier hands the guest the same thing before the same
    /// round. A declined round between two tops moves no device past the
    /// frontier — it ages nobody (`Scheduler::decline_round`) — and what it
    /// did claim, that nothing is due before the caller's deadline, is taken
    /// back when input arrives ([`Scheduler::reopen_declined`]), since the
    /// input may have made something due.
    ///
    /// This used to drain once per frontier, so input posted after a
    /// declined round waited for the next round to execute and reached the
    /// guest at that round's **end**: a button released 0.2 ms into a
    /// millisecond was seen after the timer interrupt at the end of it,
    /// rather than where the machine stood (#244). Applied directly — a
    /// keypad's `Keys::press` from the host — the same release had always
    /// landed on the frontier.
    fn pump_inputs(&mut self) -> Result<()> {
        if let Some(recorder) = &self.recorder
            && recorder.deliver_at(self.sched.frontier(), self.sched.now())? != 0
        {
            self.sched.reopen_declined();
        }
        Ok(())
    }

    /// The threading mode this machine runs in (§4.2).
    #[inline]
    pub fn threading_mode(&self) -> crate::sched::ThreadingMode {
        self.sched.config().mode
    }

    /// The stop-the-world protocol (§4.7).
    ///
    /// Clone it to whatever may need the machine quiescent — a host thread
    /// wanting a snapshot, a device that remaps memory from inside its own
    /// write path. See [`SafePoint`](crate::sched::SafePoint).
    #[inline]
    pub fn safe_point(&self) -> crate::sched::SafePoint {
        self.sched.safe_point()
    }

    /// Stop the world and hold it stopped until the guard is dropped.
    ///
    /// Every runnable that honours its exit flag declines to start another
    /// block, and the task pool is quiesced. What comes back is a machine
    /// nobody is executing, which is what a snapshot, a retopology or a reset
    /// needs (§4.7). Under [`ThreadingMode::Deterministic`] it is nearly free
    /// and still correct: there was never anybody else to stop.
    ///
    /// [`ThreadingMode::Deterministic`]: crate::sched::ThreadingMode::Deterministic
    #[must_use = "the world runs again when the guard is dropped"]
    pub fn stop_the_world(&self) -> crate::sched::StopGuard {
        self.sched.stop_the_world()
    }
}

/// FNV-1a over the snapshot bytes.
///
/// Not a cryptographic hash and not meant to be: `purecrypto`'s BLAKE3 is the
/// integrity seam (§4.5), and this is a test and regression comparison that has
/// to work in a dependency-free `no_std` build.
struct StateHash(u64);

impl Sink for StateHash {
    fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Ok(())
    }
}

/// Write every oscillator's unit position and every domain's tick counter.
///
/// The tick counters are the authoritative architectural state (§4.2); the
/// global timeline is derived from them and is recomputed on restore.
///
/// Both sequences come from the forest's own enumeration, in creation order, so
/// the writer and the reader agree without either of them having to have kept a
/// list of handles.
///
/// # What follows the counters, and only when there is something to say
///
/// Five optional sections, in this order, each written only when the machine
/// has what it describes — and every earlier one written (empty, or with the
/// values that mean "nothing") whenever a later one is, so a reader knows
/// which section it is looking at: the **leads**, the **conversion anchors**,
/// the **unit multipliers**, the **tick phases** and the **ratings**. A board
/// whose clocks nothing re-rates and with one runnable a crystal writes none
/// of them, so its bytes and its state hash are what they were before any of
/// the five existed, and a snapshot that ends early reads as one of those.
///
/// The last three are what a clock tree a guest re-rates needs
/// ([`ClockControl`](crate::clock::ClockControl)), and were for a while
/// the three things this chunk did not carry:
///
/// * A domain's **rating** is asked for by a device and kept by the forest,
///   and a device does not always go on asking: an `rp.clocks` generator
///   that is switched off requests nothing and its domain keeps the rate it
///   last had, which a watchdog reboot then leaves in no register anywhere.
///   Written for each domain whose rating is not the machine description's
///   ([`ClockForest::rerating`]); a domain not listed has the declared one.
///   [`Machine::load_with`] still lets the loaded devices ask first, which is
///   all a snapshot from before this section has, and then this decides.
/// * A tree's **unit multiplier** is the least common multiple of every ratio
///   its domains have *ever* had, not of the ones they have, so it is history
///   ([`ClockForest::unit_multiplier`]). Every position in this chunk is a
///   count of the unit it defines. Without it a board restored after a
///   watchdog reboot — clk_sys back on the ring oscillator, the unit still
///   the one 150 MHz needed — read the saved positions in a unit 25 times
///   coarser and ran its crystal at a different speed against the timeline
///   from the first round on, with a state hash identical to the saved one.
///   Written when it is not the multiplier those ratings alone would give
///   ([`ClockForest::canonical_unit_multiplier`]), which is also what its
///   absence restores.
/// * A re-rated domain's **phase** is where the tree stood when the change
///   was applied, not its position modulo its tick, so
///   [`ClockForest::restore_ticks`] cannot reconstruct it
///   ([`ClockForest::phase`]). Written for the domains where the two differ.
fn save_clocks(forest: &ClockForest, sink: &mut impl Sink) -> Result<()> {
    let oscillators: Vec<_> = forest.oscillators().collect();
    sink.write_seq_len(oscillators.len() as u64)?;
    for osc in oscillators {
        sink.write_u64(forest.unit_position(osc)?)?;
    }
    let domains: Vec<_> = forest.domains().collect();
    sink.write_seq_len(domains.len() as u64)?;
    for id in &domains {
        sink.write_u64(forest.ticks(*id)?)?;
    }
    // Leads, only when there is one. A runnable on a crystal another runnable
    // shares may stand ahead of its tree at a round's end
    // (`Scheduler::advance_runnable`), and its tick count above already says
    // how many ticks ahead — but not where inside the tick the tree is, which
    // a restored machine needs to hand out the next round's budgets exactly.
    // Absent is *no lead anywhere*, which is every machine with at most one
    // runnable per crystal and every snapshot a build before this one wrote,
    // so neither their bytes nor their hashes change.
    let leads: Vec<(u64, u64)> = domains
        .iter()
        .enumerate()
        .filter_map(|(index, id)| match forest.lead(*id) {
            Ok(0) => None,
            Ok(lead) => Some(Ok((index as u64, lead))),
            Err(e) => Some(Err(e)),
        })
        .collect::<::core::result::Result<_, _>>()?;
    // Conversion anchors, only when a tree has one: where each tree's current
    // unit rate took effect (`ClockForest::conversion_anchor`). The timeline
    // instant of every tick is counted from it, and a restore that anchored
    // the tree at zero would place a device's event up to a 2⁻⁶⁴-second unit
    // away from where the saved machine had it — across a round boundary,
    // now and then, so that the two plan different rounds. Absent is *every
    // tree anchored at zero*: a machine whose clocks were never re-rated, and
    // every snapshot a build before this one wrote. The lead section comes
    // first, written empty when there are anchors and no leads, so a reader
    // knows which section it is looking at.
    let anchors: Vec<(u64, u128)> = forest
        .oscillators()
        .map(|osc| forest.conversion_anchor(osc))
        .collect::<::core::result::Result<_, _>>()?;
    let anchored = anchors.iter().any(|&a| a != (0, 0));
    // Unit multipliers, only when a tree's is not the one its present ratings
    // alone would give it (`ClockForest::unit_multiplier`): the unit every
    // position above is counted in, which a tree that has been re-rated and
    // re-rated back keeps finer than a freshly built one has it.
    let mut multipliers: Vec<u64> = Vec::new();
    let mut historic = false;
    for osc in forest.oscillators() {
        let mul = forest.unit_multiplier(osc)?;
        historic |= mul != forest.canonical_unit_multiplier(osc)?;
        multipliers.push(mul);
    }
    // Tick phases, only for a domain whose phase is not its position modulo
    // its tick (`ClockForest::phase`): one a guest has re-rated.
    let phases: Vec<(u64, u64)> = domains
        .iter()
        .enumerate()
        .filter_map(|(index, id)| match forest.phase(*id) {
            Ok(None) => None,
            Ok(Some(phase)) => Some(Ok((index as u64, phase))),
            Err(e) => Some(Err(e)),
        })
        .collect::<::core::result::Result<_, _>>()?;
    let phased = !phases.is_empty();
    // Ratings, only for a domain something has re-rated
    // (`ClockForest::rerating`).
    let ratings: Vec<(u64, u64, u64)> = domains
        .iter()
        .enumerate()
        .filter_map(|(index, id)| match forest.rerating(*id) {
            Ok(None) => None,
            Ok(Some((mul, div))) => Some(Ok((index as u64, mul, div))),
            Err(e) => Some(Err(e)),
        })
        .collect::<::core::result::Result<_, _>>()?;
    let rerated = !ratings.is_empty();
    let (historic, phased) = (historic || phased || rerated, phased || rerated);
    let anchored = anchored || historic;
    if !leads.is_empty() || anchored {
        sink.write_seq_len(leads.len() as u64)?;
        for (index, lead) in leads {
            sink.write_u64(index)?;
            sink.write_u64(lead)?;
        }
    }
    if anchored {
        sink.write_seq_len(anchors.len() as u64)?;
        for (units, time) in anchors {
            sink.write_u64(units)?;
            sink.write_u128(time)?;
        }
    }
    if historic {
        sink.write_seq_len(multipliers.len() as u64)?;
        for mul in multipliers {
            sink.write_u64(mul)?;
        }
    }
    if phased {
        sink.write_seq_len(phases.len() as u64)?;
        for (index, phase) in phases {
            sink.write_u64(index)?;
            sink.write_u64(phase)?;
        }
    }
    if rerated {
        sink.write_seq_len(ratings.len() as u64)?;
        for (index, mul, div) in ratings {
            sink.write_u64(index)?;
            sink.write_u64(mul)?;
            sink.write_u64(div)?;
        }
    }
    Ok(())
}

/// Structural checks and migrations are complete. Each device still
/// checks its own payload when the snapshot is applied.
struct PreparedSnapshot<'a> {
    devices: Vec<LoadedChunk<'a>>,
    saved_sched: SavedSched,
    saved_clocks: SavedClocks,
    drives: SavedDrives,
    delivered: Option<usize>,
    input: BTreeMap<String, Vec<u8>>,
}

/// Restore what [`save_clocks`] wrote.
/// Parsed before any device loads. Applying the counters must wait for
/// devices that rebuild a clock tree from their saved registers.
struct SavedClocks {
    oscillators: Vec<OscillatorId>,
    domains: Vec<DomainId>,
    positions: Vec<u64>,
    ticks: Vec<u64>,
    leads: Vec<(DomainId, u64)>,
    anchors: Vec<(u64, u128)>,
    multipliers: Vec<u64>,
    phases: Vec<(DomainId, u64)>,
    ratings: Option<Vec<RateRequest>>,
}

fn read_clocks<'a>(forest: &ClockForest, src: &mut impl Source<'a>) -> Result<SavedClocks> {
    let domains: Vec<_> = forest.domains().collect();
    let oscillators: Vec<_> = forest.oscillators().collect();
    let domain_named = |index: u64| {
        usize::try_from(index)
            .ok()
            .and_then(|i| domains.get(i).copied())
            .ok_or_else(|| {
                Error::State(format!(
                    "snapshot names clock domain {index}, which this machine has not got"
                ))
            })
    };
    // The whole chunk is read before any of it is applied, because the order
    // it is applied in is not the order it is written in: the unit a position
    // is counted in comes last in the chunk and has to be set first.
    let count = src.read_seq_len(8)? as usize;
    if count != oscillators.len() {
        return Err(Error::State(format!(
            "snapshot has {count} oscillators, this machine has {}",
            oscillators.len()
        )));
    }
    let mut positions = Vec::with_capacity(count);
    for _ in 0..count {
        positions.push(src.read_u64()?);
    }
    let count = src.read_seq_len(8)? as usize;
    if count != domains.len() {
        return Err(Error::State(format!(
            "snapshot has {count} clock domains, this machine has {}",
            domains.len()
        )));
    }
    let mut ticks = Vec::with_capacity(count);
    for _ in 0..count {
        ticks.push(src.read_u64()?);
    }
    // The optional sections `save_clocks` describes: each present only when
    // the saved machine had what it holds, and every one before it then.
    let mut leads = Vec::new();
    if src.remaining() > 0 {
        for _ in 0..src.read_seq_len(16)? {
            let id = domain_named(src.read_u64()?)?;
            leads.push((id, src.read_u64()?));
        }
    }
    let mut anchors = Vec::new();
    if src.remaining() > 0 {
        let count = src.read_seq_len(24)? as usize;
        if count != oscillators.len() {
            return Err(Error::State(format!(
                "snapshot anchors {count} oscillators, this machine has {}",
                oscillators.len()
            )));
        }
        for _ in 0..count {
            let units = src.read_u64()?;
            anchors.push((units, src.read_u128()?));
        }
    }
    let mut multipliers = Vec::new();
    if src.remaining() > 0 {
        let count = src.read_seq_len(8)? as usize;
        if count != oscillators.len() {
            return Err(Error::State(format!(
                "snapshot has unit multipliers for {count} oscillators, this machine has {}",
                oscillators.len()
            )));
        }
        for _ in 0..count {
            multipliers.push(src.read_u64()?);
        }
    }
    let mut phases = Vec::new();
    if src.remaining() > 0 {
        for _ in 0..src.read_seq_len(16)? {
            let id = domain_named(src.read_u64()?)?;
            phases.push((id, src.read_u64()?));
        }
    }
    let mut ratings = None;
    if src.remaining() > 0 {
        let mut list = Vec::new();
        for _ in 0..src.read_seq_len(24)? {
            let domain = domain_named(src.read_u64()?)?;
            let mul = src.read_u64()?;
            list.push(crate::clock::RateRequest {
                domain,
                mul,
                div: src.read_u64()?,
            });
        }
        ratings = Some(list);
    }

    Ok(SavedClocks {
        oscillators,
        domains,
        positions,
        ticks,
        leads,
        anchors,
        multipliers,
        phases,
        ratings,
    })
}

fn load_clocks(forest: &mut ClockForest, saved: SavedClocks) -> Result<()> {
    let SavedClocks {
        oscillators,
        domains,
        positions,
        ticks,
        leads,
        anchors,
        multipliers,
        phases,
        ratings,
    } = saved;
    // The ratings before the unit, which is a multiple of their numerators.
    // A snapshot without the section is of a forest whose every rating was
    // the declared one — or is from a build that did not write it, and the
    // devices loaded before this have asked for what they could.
    if let Some(ratings) = ratings {
        forest.restore_ratings(&ratings)?;
    }
    // Then the unit: every number below is a count of it. A snapshot that
    // does not say is of a tree on the multiplier its ratings alone give —
    // which is not necessarily the one this forest is on, if this machine has
    // run and the saved one had not.
    for (n, osc) in oscillators.iter().enumerate() {
        let mul = match multipliers.get(n) {
            Some(mul) => *mul,
            None => forest.canonical_unit_multiplier(*osc)?,
        };
        forest.restore_unit_multiplier(*osc, mul)?;
    }
    // Unit positions before the counters: §4.2's tick counters are anchored
    // to them, so restoring in the other order rebases every counter onto the
    // old front.
    for (osc, units) in oscillators.iter().zip(positions) {
        forest.restore_unit_position(*osc, units)?;
    }
    for (id, ticks) in domains.iter().zip(ticks) {
        forest.restore_ticks(*id, ticks)?;
    }
    for (id, lead) in leads {
        forest.restore_lead(id, lead)?;
    }
    // After the leads: a phase is measured back from where the domain
    // stands, lead included.
    for (id, phase) in phases {
        forest.restore_phase(id, phase)?;
    }
    for (osc, (units, time)) in oscillators.iter().zip(anchors) {
        forest.restore_conversion_anchor(*osc, units, time)?;
    }
    Ok(())
}

/// Write the scheduler's own architectural state (§4.5).
///
/// Virtual time, every pending event in fire order, the tie-break sequence
/// counter and the round-robin cursor. Re-deriving the queue by asking devices
/// to re-register would lose sub-tick phase — a timer 40 cycles from firing
/// would come back a whole period from firing — so the queue is written
/// verbatim.
fn save_sched(sched: &Scheduler, sink: &mut impl Sink) -> Result<()> {
    let snapshot = sched.snapshot();
    sink.write_u128(snapshot.now.raw())?;
    sink.write_u64(snapshot.next_seq)?;
    sink.write_u64(snapshot.cursor as u64)?;
    sink.write_seq_len(snapshot.events.len() as u64)?;
    for event in &snapshot.events {
        sink.write_u128(event.time.raw())?;
        sink.write_u64(event.id.seq())?;
        sink.write_u32(event.target.0)?;
        sink.write_u64(event.token)?;
    }
    // Where the machine has been run to, only when that is not `now`. The
    // two differ in one situation — a round that ended early, at a device's
    // new event, behind an instant a caller's deadline had already moved
    // virtual time to (`Scheduler::reached`) — and absent means *the same
    // instant*, which is every snapshot a build before this one wrote and
    // every one taken anywhere else, so neither their bytes nor their hashes
    // change. The precedent is `save_clocks`'s lead section.
    let hold = sched.clock_hold();
    if snapshot.reached != snapshot.now || snapshot.frontier != snapshot.reached || hold.is_some() {
        sink.write_u128(snapshot.reached.raw())?;
    }
    // And where the last executed round ended, only when that is not
    // `reached`: after a declined round (`Scheduler::frontier`). Absent
    // means the same instant, by the same rule, and is read back as such.
    if snapshot.frontier != snapshot.reached || hold.is_some() {
        sink.write_u128(snapshot.frontier.raw())?;
    }
    // Clock requests waiting for the instant a processor made them at
    // (`Scheduler::clock_hold`), only when there are any: a snapshot taken
    // in the few cycles between a round that closed inside the writing
    // instruction and the write itself. Both instants above are then
    // written whatever they are, so a reader knows this section follows.
    // Absent is *nothing held*, which is every other snapshot.
    if let Some(((osc, units), rates, gates)) = hold {
        sink.write_u64(osc.index() as u64)?;
        sink.write_u64(units)?;
        sink.write_seq_len(rates.len() as u64)?;
        for r in &rates {
            sink.write_u64(r.domain.index() as u64)?;
            sink.write_u64(r.mul)?;
            sink.write_u64(r.div)?;
        }
        sink.write_seq_len(gates.len() as u64)?;
        for (domain, gated) in &gates {
            sink.write_u64(domain.index() as u64)?;
            sink.write_u8(u8::from(*gated))?;
        }
    }
    Ok(())
}

/// Clock requests a snapshot holds for the instant they were made at
/// (`Scheduler::clock_hold`): the point, the rates and the gates.
type HeldClocks = ((OscillatorId, u64), Vec<RateRequest>, Vec<(DomainId, bool)>);

/// What [`save_sched`] wrote, read and not yet applied.
struct SavedSched {
    snapshot: SchedulerSnapshot,
    hold: Option<HeldClocks>,
}

/// Restore what [`read_sched`] read.
fn load_sched(sched: &mut Scheduler, saved: SavedSched) {
    sched.install_snapshot(&saved.snapshot);
    if let Some((at, rates, gates)) = saved.hold {
        sched.restore_clock_hold(at, &rates, &gates);
    }
}

/// Read what [`save_sched`] wrote, against `forest` for the crystals and
/// domains a held clock request names.
fn read_sched<'a>(forest: &ClockForest, src: &mut impl Source<'a>) -> Result<SavedSched> {
    let now = GlobalTime::from_raw(src.read_u128()?);
    let next_seq = src.read_u64()?;
    let cursor = usize::try_from(src.read_u64()?)
        .map_err(|_| Error::State(String::from("scheduler cursor does not fit this host")))?;
    // Sixteen bytes of instant, eight of sequence, four of target, eight of
    // token: an event cannot encode in fewer, so a corrupt count is caught
    // before anything is reserved.
    let count = src.read_seq_len(36)? as usize;
    let mut events = Vec::with_capacity(count.min(src.remaining()));
    for _ in 0..count {
        events.push(Event {
            time: GlobalTime::from_raw(src.read_u128()?),
            id: EventId::from_seq(src.read_u64()?),
            target: EventTarget(src.read_u32()?),
            token: src.read_u64()?,
        });
    }
    // The optional trailing instant `save_sched` writes only when it differs.
    let reached = if src.remaining() > 0 {
        GlobalTime::from_raw(src.read_u128()?)
    } else {
        now
    };
    let frontier = if src.remaining() > 0 {
        GlobalTime::from_raw(src.read_u128()?)
    } else {
        reached
    };
    // The held clock requests `save_sched` writes only when there are any.
    let hold = if src.remaining() > 0 {
        let osc = src.read_u64()?;
        let osc = forest
            .oscillators()
            .find(|o| o.index() as u64 == osc)
            .ok_or_else(|| Error::State(String::from("held clock requests name no crystal")))?;
        let at = (osc, src.read_u64()?);
        let domain = |index: u64| {
            forest
                .domains()
                .find(|d| d.index() as u64 == index)
                .ok_or_else(|| Error::State(String::from("a held clock request names no domain")))
        };
        // Three words a rate, nine bytes a gate.
        let count = src.read_seq_len(24)? as usize;
        let mut rates = Vec::with_capacity(count.min(src.remaining()));
        for _ in 0..count {
            rates.push(RateRequest {
                domain: domain(src.read_u64()?)?,
                mul: src.read_u64()?,
                div: src.read_u64()?,
            });
        }
        let count = src.read_seq_len(9)? as usize;
        let mut gates = Vec::with_capacity(count.min(src.remaining()));
        for _ in 0..count {
            gates.push((domain(src.read_u64()?)?, src.read_u8()? != 0));
        }
        Some((at, rates, gates))
    } else {
        None
    };
    Ok(SavedSched {
        snapshot: SchedulerSnapshot {
            now,
            reached,
            frontier,
            next_seq,
            cursor,
            events,
        },
        hold,
    })
}

/// Write each net's per-source drives.
///
/// A *drive*, not a level, since tri-state arrived: "nobody is driving" is not
/// "everybody is driving low" and a snapshot that flattened the two would bring
/// a pulled-up net back at the wrong rail. The encoding is
/// [`Drive::code`](crate::wire::Drive::code), whose `0` and `1` are still
/// `Low` and `High`, so a snapshot written when this byte meant a bare level
/// still loads. The net's own *resolved* level is not written at all: it is
/// derived from these (`ROADMAP.md` §4.5).
fn save_wires(nets: &[Net], sink: &mut impl Sink) -> Result<()> {
    sink.write_seq_len(nets.len() as u64)?;
    for net in nets {
        let drives = net.wire.snapshot_drives();
        sink.write_seq_len(drives.len() as u64)?;
        for (id, drive) in drives {
            sink.write_u64(id.raw())?;
            sink.write_u8(drive.code())?;
        }
    }
    Ok(())
}

type SavedDrives = Vec<Vec<(WireId, Drive)>>;

/// Decode all nets before changing the drive of any source.
fn read_wires<'a>(nets: &[Net], src: &mut impl Source<'a>) -> Result<SavedDrives> {
    // A net encodes at least its own source count.
    let count = src.read_seq_len(8)? as usize;
    if count != nets.len() {
        return Err(Error::State(format!(
            "snapshot has {count} wire nets, this machine has {}",
            nets.len()
        )));
    }
    let mut saved = Vec::with_capacity(count);
    for _ in 0..count {
        // Nine bytes per source: a `u64` id and a drive byte.
        let sources = src.read_seq_len(9)? as usize;
        let mut drives = Vec::with_capacity(sources.min(src.remaining()));
        for _ in 0..sources {
            let id = WireId::new(src.read_u64()?);
            let byte = src.read_u8()?;
            let drive = Drive::from_code(byte)
                .ok_or_else(|| Error::State(format!("wire drive {byte} is not a drive code")))?;
            drives.push((id, drive));
        }
        saved.push(drives);
    }
    Ok(saved)
}

fn load_wires(nets: &[Net], saved: SavedDrives) {
    for (net, drives) in nets.iter().zip(saved) {
        net.wire.restore_drives(&drives);
    }
    // Restoring a level does not *deliver* it, and a sink's own fan-in is
    // derived state that nothing else rebuilds — so a re-announce is what
    // makes the sinks agree with the wires again. It has to come after every
    // net is restored: a sink that re-drives its output would otherwise write
    // over a net whose saved levels had not been put back yet.
    for net in nets {
        net.wire.refresh();
    }
}

#[cfg(test)]
mod tests;
