use super::*;
use crate::clock::GlobalTime;
use crate::device::{DeviceClass, PropertySpec};
use crate::hosts::HostKind;
use crate::machine::{BuildOptions, build};
use crate::props::ValueKind;
use crate::record::{Channel, FnSink, InputSink};
use crate::sched::{Budget, Consumed};
use crate::space::{MemAttrs, MemOps, MemResult, RamStore};
use crate::state::{ChunkReader, ChunkWriter, Migrations, Sink, Source, StateReader};
use crate::sync::Mutex;
use crate::value::Width;
use crate::wire::{Drive, FanIn, Level, Resolve, WireSink};
use ::core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

// -----------------------------------------------------------------
// test.ram — memory, and the region a `map` statement names
// -----------------------------------------------------------------

#[derive(Debug)]
struct Ram {
    store: Arc<RamStore>,
    region: RegionRef,
}

impl Ram {
    fn new(props: &Props) -> Result<Ram> {
        let mut r = props.reader();
        let size = r.require_size("size")?;
        r.finish()?;
        let store = Arc::new(RamStore::new(size));
        let region = Arc::new(Region::ram("ram", Arc::clone(&store)));
        Ok(Ram { store, region })
    }
}

impl Device for Ram {
    fn class(&self) -> &'static DeviceClass {
        &RAM_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, kind: ResetKind) {
        // A warm reset leaves memory alone: that is what makes a reset
        // vector's "did we come from power-on?" check work.
        if kind == ResetKind::Cold {
            let _ = self.store.fill(0, self.store.len(), 0);
        }
    }
    fn diagnostics(&self) -> Vec<crate::Diagnostic> {
        alloc::vec![crate::Diagnostic::new("bytes", self.store.len())]
    }
    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        let mut bytes = alloc::vec![0u8; self.store.len() as usize];
        self.store.read_at(0, &mut bytes)?;
        w.write_bytes(&bytes)
    }
    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        let bytes = r.read_bytes()?;
        self.store.write_at(0, bytes)?;
        Ok(())
    }
    fn region(&self, name: &str) -> Option<RegionRef> {
        name.is_empty().then(|| Arc::clone(&self.region))
    }
}

impl Instance for Ram {}

static RAM_CLASS: DeviceClass = DeviceClass {
    name: "test.ram",
    version: 1,
    summary: "test-only read/write memory",
    properties: &[PropertySpec {
        name: "size",
        kind: ValueKind::Size,
        required: true,
        summary: "how many bytes",
    }],
    construct: |props| Ok(Box::new(Ram::new(props)?)),
};

fn make_ram(props: &Props) -> Result<Arc<dyn Instance>> {
    Ok(Arc::new(Ram::new(props)?))
}

// -----------------------------------------------------------------
// test.timer — MMIO registers, an event handler, a deferred action
// -----------------------------------------------------------------

/// The timer's registers, shared between the device and its MMIO region.
///
/// Four `u32`s: fire count, deferred-action count, output level, and the
/// token of the last event. The test reads them the way a guest would,
/// through the address space, rather than reaching into the device.
#[derive(Debug, Default)]
struct TimerRegs {
    fires: AtomicU32,
    deferred: AtomicU32,
    level: AtomicU32,
    token: AtomicU32,
}

impl TimerRegs {
    fn image(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, v) in [
            self.fires.load(Relaxed),
            self.deferred.load(Relaxed),
            self.level.load(Relaxed),
            self.token.load(Relaxed),
        ]
        .into_iter()
        .enumerate()
        {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

impl MemOps for TimerRegs {
    fn read(&self, offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        // No side effects at all, so `MemAttrs::debug` needs no special
        // case: a debug read of these registers is the same read.
        let image = self.image();
        let start = offset as usize;
        let end = start
            .checked_add(dst.len())
            .filter(|e| *e <= image.len())
            .ok_or(crate::BusError::BadAccess)?;
        dst.copy_from_slice(&image[start..end]);
        Ok(())
    }

    fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        // Only the token register is writable; the counters are the
        // device's own state.
        if offset == 12 && src.len() == 4 {
            let mut b = [0u8; 4];
            b.copy_from_slice(src);
            self.token.store(u32::from_le_bytes(b), Relaxed);
            return Ok(());
        }
        Err(crate::BusError::BadAccess)
    }
}

#[derive(Debug)]
struct Timer {
    regs: Arc<TimerRegs>,
    region: RegionRef,
    out: Mutex<Option<WireSource>>,
    /// Published as [`ExportId::TIMEBASE`], and counted up on every event —
    /// the fixture's stand-in for a CLINT's `mtime`.
    ticks: Arc<AtomicU64>,
}

impl Timer {
    fn new(props: &Props) -> Result<Timer> {
        props.reader().finish()?;
        let regs = Arc::new(TimerRegs::default());
        let ops: Arc<dyn MemOps> = Arc::clone(&regs) as Arc<dyn MemOps>;
        let region = Arc::new(Region::io("timer.regs", 16, ops));
        Ok(Timer {
            regs,
            region,
            out: Mutex::new(None),
            ticks: Arc::new(AtomicU64::new(0)),
        })
    }
}

impl Device for Timer {
    fn class(&self) -> &'static DeviceClass {
        &TIMER_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {
        self.regs.fires.store(0, Relaxed);
        self.regs.deferred.store(0, Relaxed);
        self.regs.level.store(0, Relaxed);
        self.regs.token.store(0, Relaxed);
        // The line itself is driven by the sweep that follows reset, which
        // is the whole point of the sweep.
    }
    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        for v in self.regs.image() {
            w.write_u8(v)?;
        }
        Ok(())
    }
    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        let mut image = [0u8; 16];
        for slot in &mut image {
            *slot = r.read_u8()?;
        }
        let word = |i: usize| {
            let mut b = [0u8; 4];
            b.copy_from_slice(&image[i * 4..i * 4 + 4]);
            u32::from_le_bytes(b)
        };
        self.regs.fires.store(word(0), Relaxed);
        self.regs.deferred.store(word(1), Relaxed);
        self.regs.level.store(word(2), Relaxed);
        self.regs.token.store(word(3), Relaxed);
        Ok(())
    }
    fn region(&self, name: &str) -> Option<RegionRef> {
        (name == "regs").then(|| Arc::clone(&self.region))
    }

    fn connect(&self, port: &str, source: WireSource) -> Result<()> {
        if port != "out" {
            return Err(config("test.timer", "no such output pin"));
        }
        *self.out.lock() = Some(source);
        Ok(())
    }

    fn announce(&self, port: &str) {
        if port == "out" {
            let level = Level::from_bool(self.regs.level.load(Relaxed) != 0);
            // Take the handle, release the lock, then drive: an outward
            // call under a lock is what the re-entrancy contract forbids.
            let out = self.out.lock().clone();
            if let Some(out) = out {
                out.set(level);
            }
        }
    }

    fn export(&self, which: ExportId) -> Option<Export> {
        (which == ExportId::TIMEBASE).then(|| Export::Cell(Arc::clone(&self.ticks)))
    }

    fn event(&self, token: u64, deferred: &mut Deferred) {
        self.ticks.fetch_add(1, Relaxed);
        self.regs.fires.fetch_add(1, Relaxed);
        self.regs.token.store(token as u32, Relaxed);
        self.regs.level.store(1, Relaxed);
        let out = self.out.lock().clone();
        if let Some(out) = out {
            out.raise();
        }
        // The queue exists so a handler can act outward *after* it returns.
        let regs = Arc::clone(&self.regs);
        deferred.push(move || {
            regs.deferred.fetch_add(1, Relaxed);
        });
    }
}

impl Instance for Timer {}

static TIMER_CLASS: DeviceClass = DeviceClass {
    name: "test.timer",
    version: 1,
    summary: "test-only timer with four registers and an output line",
    properties: &[],
    construct: |props| Ok(Box::new(Timer::new(props)?)),
};

fn make_timer(props: &Props) -> Result<Arc<dyn Instance>> {
    Ok(Arc::new(Timer::new(props)?))
}

// -----------------------------------------------------------------
// test.not — a combinational inverter, the reason the sweep exists
// -----------------------------------------------------------------

/// The inverter's input pin: a fan-in plus the output it recomputes.
#[derive(Debug)]
struct Inverter {
    fan: Mutex<Option<FanIn>>,
    out: Mutex<Option<WireSource>>,
}

impl Inverter {
    fn level(&self) -> Level {
        self.fan
            .lock()
            .as_ref()
            .map_or(Level::Low, |f| f.resolve(Resolve::Or))
    }
}

impl WireSink for Inverter {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        // Mutate own state in a short critical section...
        let resolved = {
            let fan = self.fan.lock();
            fan.as_ref().map(|f| {
                f.set(src, level);
                f.resolve(Resolve::Or)
            })
        };
        // ...release it, and only then act outward.
        let out = self.out.lock().clone();
        if let (Some(resolved), Some(out)) = (resolved, out) {
            out.set(resolved.inverted());
        }
    }
}

#[derive(Debug)]
struct Not {
    pin: Arc<Inverter>,
}

impl Device for Not {
    fn class(&self) -> &'static DeviceClass {
        &NOT_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {}
    fn combinational(&self) -> bool {
        true
    }

    fn sink(&self, port: &str, sources: &[WireId]) -> Option<SinkPin> {
        if port != "in" {
            return None;
        }
        // The fan-in can only be built now: it is told its sources at
        // construction, and no `WireId` existed when this device was made.
        *self.pin.fan.lock() = Some(FanIn::new(sources));
        Some(SinkPin {
            // The machine keeps only a weak reference; this `Arc` is a
            // clone of one the device owns.
            sink: Arc::clone(&self.pin) as Arc<dyn WireSink>,
            line: 0,
        })
    }

    fn connect(&self, port: &str, source: WireSource) -> Result<()> {
        if port != "out" {
            return Err(config("test.not", "no such output pin"));
        }
        *self.pin.out.lock() = Some(source);
        Ok(())
    }

    fn announce(&self, port: &str) {
        if port == "out" {
            let level = self.pin.level().inverted();
            let out = self.pin.out.lock().clone();
            if let Some(out) = out {
                out.set(level);
            }
        }
    }
}

impl Instance for Not {}

fn new_not() -> Not {
    Not {
        pin: Arc::new(Inverter {
            fan: Mutex::new(None),
            out: Mutex::new(None),
        }),
    }
}

static NOT_CLASS: DeviceClass = DeviceClass {
    name: "test.not",
    version: 1,
    summary: "test-only inverter: idles high, which is why realize sweeps",
    properties: &[],
    construct: |_props| Ok(Box::new(new_not())),
};

fn make_not(_props: &Props) -> Result<Arc<dyn Instance>> {
    Ok(Arc::new(new_not()))
}

// -----------------------------------------------------------------
// test.cpu — a stub that takes budgets and reaches its address space
// -----------------------------------------------------------------

/// The CPU's interrupt input.
#[derive(Debug)]
struct IrqPin {
    fan: Mutex<Option<FanIn>>,
}

impl IrqPin {
    fn level(&self) -> Level {
        self.fan
            .lock()
            .as_ref()
            .map_or(Level::Low, |f| f.resolve(Resolve::Or))
    }
}

impl WireSink for IrqPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        if let Some(fan) = self.fan.lock().as_ref() {
            fan.set(src, level);
        }
    }
}

#[derive(Debug)]
struct Cpu {
    pc: AtomicU64,
    sum: AtomicU64,
    cycles: AtomicU64,
    irq: Arc<IrqPin>,
    space: Mutex<Option<Arc<AddressSpace>>>,
    requester: Mutex<RequesterId>,
    /// The instance named by `timer = …`, validated here and resolved at
    /// bind. Two-phase construction: `new` may not reach a sibling.
    timer: Option<String>,
    /// The cell that instance published, if any. Wiring rather than state,
    /// so `reset` leaves it alone.
    time: Mutex<Option<Arc<AtomicU64>>>,
}

impl Cpu {
    fn new(props: &Props) -> Result<Cpu> {
        let mut r = props.reader();
        // Accepted so the fixture can carry §5's `engine = "interp"`.
        let _ = r.or_str("engine", "interp")?;
        let timer = r.optional_link("timer")?.map(|l| String::from(l.as_str()));
        r.finish()?;
        Ok(Cpu {
            pc: AtomicU64::new(0),
            sum: AtomicU64::new(0),
            cycles: AtomicU64::new(0),
            irq: Arc::new(IrqPin {
                fan: Mutex::new(None),
            }),
            space: Mutex::new(None),
            requester: Mutex::new(RequesterId::ANONYMOUS),
            timer,
            time: Mutex::new(None),
        })
    }

    /// What the timer it was pointed at currently reads.
    fn now(&self) -> u64 {
        self.time
            .lock()
            .as_ref()
            .map_or(0, |cell| cell.load(Relaxed))
    }
}

impl Device for Cpu {
    fn class(&self) -> &'static DeviceClass {
        &CPU_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {
        self.pc.store(0, Relaxed);
        self.sum.store(0, Relaxed);
        self.cycles.store(0, Relaxed);
    }
    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        w.write_u64(self.pc.load(Relaxed))?;
        w.write_u64(self.sum.load(Relaxed))?;
        w.write_u64(self.cycles.load(Relaxed))
    }
    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        self.pc.store(r.read_u64()?, Relaxed);
        self.sum.store(r.read_u64()?, Relaxed);
        self.cycles.store(r.read_u64()?, Relaxed);
        Ok(())
    }
    fn sink(&self, port: &str, sources: &[WireId]) -> Option<SinkPin> {
        if port != "irq" {
            return None;
        }
        *self.irq.fan.lock() = Some(FanIn::new(sources));
        Some(SinkPin {
            sink: Arc::clone(&self.irq) as Arc<dyn WireSink>,
            line: 0,
        })
    }

    fn is_runnable(&self) -> bool {
        true
    }

    fn run(&self, budget: Budget) -> Consumed {
        let space = self.space.lock().clone();
        let Some(space) = space else {
            return Consumed::default();
        };
        let attrs = MemAttrs::DEFAULT.with_requester(*self.requester.lock());
        let mut pc = self.pc.load(Relaxed);
        let mut sum = self.sum.load(Relaxed);
        for _ in 0..budget.ticks {
            if let Ok(v) = space.read(pc, Width::U8, attrs) {
                sum = sum.wrapping_add(v);
            }
            // Guest arithmetic wraps by definition; the mask is the guest's
            // width, applied after the add rather than before.
            pc = pc.wrapping_add(1) & 0x7f;
        }
        let cycles = self.cycles.load(Relaxed).wrapping_add(budget.ticks);
        self.pc.store(pc, Relaxed);
        self.sum.store(sum, Relaxed);
        self.cycles.store(cycles, Relaxed);
        // Two effects a test can read back through the bus: how far the CPU
        // has run, and whether its interrupt line is asserted.
        let _ = space.write(0x0100, Width::U32, cycles & 0xffff_ffff, attrs);
        let _ = space.write(
            0x0104,
            Width::U8,
            u64::from(self.irq.level().is_high()),
            attrs,
        );
        // …and, when a machine file pointed it at one, what the timer it
        // was handed reads. That is the export seam, end to end.
        let _ = space.write(0x0108, Width::U32, self.now() & 0xffff_ffff, attrs);
        Consumed::new(budget.ticks)
    }
}

impl Instance for Cpu {
    fn bind(&self, ctx: &BindCtx<'_>) -> Result<()> {
        let space = ctx
            .space()
            .ok_or_else(|| config(ctx.path(), "a cpu needs an address space (`space = …`)"))?;
        *self.space.lock() = Some(Arc::clone(space));
        *self.requester.lock() = ctx.requester();
        if let Some(path) = &self.timer {
            *self.time.lock() = Some(ctx.export_cell(path, ExportId::TIMEBASE)?);
        }
        Ok(())
    }
}

static CPU_CLASS: DeviceClass = DeviceClass {
    name: "test.cpu",
    version: 1,
    summary: "test-only runnable that reads its own address space",
    properties: &[
        PropertySpec {
            name: "engine",
            kind: ValueKind::Str,
            required: false,
            summary: "which execution engine",
        },
        PropertySpec {
            name: "timer",
            kind: ValueKind::Link,
            required: false,
            summary: "the object publishing the timebase this core samples",
        },
    ],
    construct: |props| Ok(Box::new(Cpu::new(props)?)),
};

fn make_cpu(props: &Props) -> Result<Arc<dyn Instance>> {
    Ok(Arc::new(Cpu::new(props)?))
}

// -----------------------------------------------------------------
// test.cart — a class whose whole configuration is host-supplied bytes
// -----------------------------------------------------------------

/// A device that exists only to have a media property.
///
/// It publishes the bound bytes as a read-only region, which is what a
/// cartridge or a firmware ROM does and is the only way a test can prove
/// the *right* bytes arrived rather than merely some.
#[derive(Debug)]
struct Cart {
    region: RegionRef,
}

impl Cart {
    fn new(props: &Props) -> Result<Cart> {
        let mut r = props.reader();
        let image = r.require_media("image")?;
        r.finish()?;
        let store = Arc::new(RamStore::new(image.len()));
        store.write_at(0, image.bytes())?;
        Ok(Cart {
            region: Arc::new(Region::ram("cart.image", store)),
        })
    }
}

impl Device for Cart {
    fn class(&self) -> &'static DeviceClass {
        &CART_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {}
    fn region(&self, name: &str) -> Option<RegionRef> {
        name.is_empty().then(|| Arc::clone(&self.region))
    }
}

impl Instance for Cart {}

static CART_CLASS: DeviceClass = DeviceClass {
    name: "test.cart",
    version: 1,
    summary: "test-only device configured entirely by host-supplied bytes",
    properties: &[PropertySpec {
        name: "image",
        kind: ValueKind::Media,
        required: true,
        summary: "the image, as the name of a media slot",
    }],
    construct: |props| Ok(Box::new(Cart::new(props)?)),
};

// -----------------------------------------------------------------
// test.witness / test.explode — the failed-realize path
// -----------------------------------------------------------------

/// How many times a witness has been unrealized.
///
/// A `static` is safe here because exactly one test uses these two classes.
static UNREALIZED: AtomicU32 = AtomicU32::new(0);

#[derive(Debug)]
struct Witness;

impl Device for Witness {
    fn class(&self) -> &'static DeviceClass {
        &WITNESS_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn unrealize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        UNREALIZED.fetch_add(1, Relaxed);
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {}
}

impl Instance for Witness {}

static WITNESS_CLASS: DeviceClass = DeviceClass {
    name: "test.witness",
    version: 1,
    summary: "test-only device that records being unrealized",
    properties: &[],
    construct: |_props| Ok(Box::new(Witness)),
};

#[derive(Debug)]
struct Explode;

impl Device for Explode {
    fn class(&self) -> &'static DeviceClass {
        &EXPLODE_CLASS
    }
    fn realize(&self, ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Err(ctx.error("this device always fails to realize"))
    }
    fn reset(&self, _kind: ResetKind) {}
}

impl Instance for Explode {}

static EXPLODE_CLASS: DeviceClass = DeviceClass {
    name: "test.explode",
    version: 1,
    summary: "test-only device that fails to realize",
    properties: &[],
    construct: |_props| Ok(Box::new(Explode)),
};

// -----------------------------------------------------------------
// fixtures
// -----------------------------------------------------------------

fn registry() -> Registry {
    let mut r = Registry::new();
    for class in [
        &RAM_CLASS,
        &TIMER_CLASS,
        &NOT_CLASS,
        &CPU_CLASS,
        &CART_CLASS,
        &WITNESS_CLASS,
        &EXPLODE_CLASS,
    ] {
        r.add(class).expect("distinct class names");
    }
    r
}

fn bindings() -> Bindings {
    Bindings::new()
        .with("test.ram", make_ram)
        .with("test.timer", make_timer)
        .with("test.not", make_not)
        .with("test.cpu", make_cpu)
        .with("test.cart", |props| Ok(Arc::new(Cart::new(props)?)))
        .with("test.witness", |_props| Ok(Arc::new(Witness)))
        .with("test.explode", |_props| Ok(Arc::new(Explode)))
}

/// One crystal, two domains at an exact 2:1 ratio, RAM mirrored into a
/// 16-bit space, an MMIO aperture, and an inverter between the timer and
/// the CPU's interrupt input.
const TOY: &str = r#"
machine "toy" {
  osc master = 1000000 Hz

  space cpubus { width = 16, unassigned = read-as-ones }

  object wram  "test.ram"   { size = 2K }
  object cpu   "test.cpu"   { clock = master / 4, space = cpubus, engine = "interp" }
  object timer "test.timer" { clock = master / 8 }
  object inv   "test.not"   { }

  map cpubus 0x0000 size 0x2000 = mirror(wram)
  map cpubus 0x4000 size 0x0010 = timer.regs

  # The timer drives the inverter, which drives the CPU. Nothing has driven
  # anything yet at realize time, so `inv.out` must come up high on its own.
  wire timer.out -> inv.in
  wire inv.out   -> cpu.irq
}
"#;

fn toy() -> Machine {
    let options = BuildOptions::new().with_bindings(bindings());
    match build("toy.machine", TOY, &registry(), &options) {
        Ok(m) => m,
        Err(e) => panic!("{e}"),
    }
}

/// One millisecond of virtual time.
fn a_millisecond() -> crate::clock::GlobalTime {
    crate::clock::GlobalTime::from_nanos(1_000_000)
}

/// Read a byte the way a guest would.
fn peek(machine: &Machine, addr: u64) -> u64 {
    machine
        .space("cpubus")
        .expect("cpubus")
        .read(addr, Width::U8, MemAttrs::DEFAULT)
        .expect("mapped")
}

/// Read one of the timer's registers through the bus.
fn timer_reg(machine: &Machine, index: u64) -> u64 {
    machine
        .space("cpubus")
        .expect("cpubus")
        .read(0x4000 + index * 4, Width::U32, MemAttrs::DEFAULT)
        .expect("mapped")
}

// -----------------------------------------------------------------
// tests
// -----------------------------------------------------------------

/// The media dance in one file: a slot named in the description, bytes
/// bound by the caller, and a region a `map` statement can place.
const WITH_MEDIA: &str = r#"
machine "handheld" {
  space bus { width = 16, unassigned = read-as-ones }
  object cart "test.cart" { image = "rom" }
  map bus 0x8000 size 4 = cart
}
"#;

fn build_with_media(source: &str, media: MediaTable) -> Result<Machine> {
    let mut options = BuildOptions::new().with_bindings(bindings());
    options.realize.media = media;
    build("handheld.machine", source, &registry(), &options)
}

#[test]
fn bound_media_reaches_the_device_as_bytes() {
    let image: &[u8] = &[0xde, 0xad, 0xbe, 0xef];
    let machine =
        build_with_media(WITH_MEDIA, MediaTable::new().with("rom", image)).expect("a bound slot");
    // Read back through the bus: the bytes travelled from the caller,
    // through the property system, into a region, into the memory map.
    let space = machine.space("bus").expect("bus");
    for (i, want) in image.iter().enumerate() {
        let got = space
            .read(0x8000 + i as u64, Width::U8, MemAttrs::DEFAULT)
            .expect("mapped");
        assert_eq!(got, u64::from(*want), "byte {i}");
    }
}

#[test]
fn an_unbound_media_slot_names_itself_and_what_is_bound() {
    // The failure a user actually hits: they forgot `--cart`. The message
    // has to name the slot the file asked for *and* what was bound, or the
    // reader cannot tell a typo from an omission.
    let e = build_with_media(WITH_MEDIA, MediaTable::new())
        .expect_err("nothing bound")
        .to_string();
    assert!(e.contains("rom"), "{e}");
    assert!(e.contains("cart"), "{e}");

    let e = build_with_media(WITH_MEDIA, MediaTable::new().with("disk", &[0u8][..]))
        .expect_err("the wrong slot")
        .to_string();
    assert!(e.contains("`disk`"), "{e}");
}

#[test]
fn the_slots_a_description_names_can_be_asked_for_before_it_is_built() {
    // Three objects, one of them naming a slot another already named: the
    // answer is each slot once, in the order the file names them, and it
    // is exactly the set `realize` then refuses to build without.
    let source = r#"
machine "handheld" {
  space bus { width = 16, unassigned = read-as-ones }
  object cart "test.cart" { image = "rom" }
  object save "test.cart" { image = "battery" }
  object twin "test.cart" { image = "rom" }
}
"#;
    let resolved = crate::machine::resolve_file(
        "handheld.machine",
        source,
        &crate::machine::ResolveOptions::new(),
    )
    .expect("it resolves");
    assert_eq!(media_slots(&resolved, &registry()), ["rom", "battery"]);

    // One short of that set is refused, and exactly that set builds.
    let image: &[u8] = &[1, 2, 3, 4];
    build_with_media(source, MediaTable::new().with("rom", image))
        .expect_err("`battery` is named and unbound");
    build_with_media(
        source,
        MediaTable::new().with("rom", image).with("battery", image),
    )
    .expect("every named slot is bound");
}

#[test]
fn an_optional_slot_binds_if_bound_and_drops_its_property_if_not() {
    let source = r#"
machine "handheld" {
  space bus { width = 16, unassigned = read-as-ones }
  object cart "test.cart" { image = "rom?" }
  map bus 0x8000 size 4 = cart
}
"#;
    let resolved = crate::machine::resolve_file(
        "handheld.machine",
        source,
        &crate::machine::ResolveOptions::new(),
    )
    .expect("it resolves");
    assert!(
        media_slots(&resolved, &registry()).is_empty(),
        "nothing has to be bound"
    );
    assert_eq!(optional_media_slots(&resolved, &registry()), ["rom"]);

    // Bound under its name without the `?`, it is an ordinary slot.
    let image: &[u8] = &[0xde, 0xad, 0xbe, 0xef];
    let machine = build_with_media(source, MediaTable::new().with("rom", image))
        .expect("a bound optional slot");
    let space = machine.space("bus").expect("bus");
    assert_eq!(
        space
            .read(0x8000, Width::U8, MemAttrs::DEFAULT)
            .expect("mapped"),
        0xde
    );

    // Unbound, the property is gone, so this class — which requires it —
    // says so, rather than naming an unbound slot.
    let e = build_with_media(source, MediaTable::new())
        .expect_err("`test.cart` requires an image")
        .to_string();
    assert!(e.contains("missing required property `image`"), "{e}");
}

#[test]
fn a_media_property_that_is_not_a_slot_name_is_refused() {
    let source = r#"
machine "handheld" {
  space bus { width = 16, unassigned = read-as-ones }
  object cart "test.cart" { image = 4096 }
}
"#;
    let e = build_with_media(source, MediaTable::new().with("rom", &[0u8][..]))
        .expect_err("a number is not a slot")
        .to_string();
    assert!(e.contains("image"), "{e}");
}

#[test]
fn media_bound_directly_as_a_value_skips_the_slot_dance() {
    // An embedder assembling `Props` itself — a wasm host, a test — puts
    // the bytes straight in, and realize leaves them alone.
    let props = Props::new().with("image", Media::new("inline", &[1u8, 2, 3][..]));
    let cart = Cart::new(&props).expect("bytes are bytes");
    assert_eq!(cart.region("").expect("a region").len(), 3);
}

#[test]
fn a_class_with_no_media_property_clones_nothing() {
    // The common path: every object in the toy machine has no media, so
    // the substitution pass must not touch their properties at all. Proven
    // by the toy machine building with an empty media table, which it
    // would not if an absent slot were an error.
    let machine = toy();
    assert_eq!(machine.devices().len(), 4);
}

#[test]
fn a_machine_is_built_from_source_text() {
    let machine = toy();
    assert_eq!(machine.name(), "toy");
    assert_eq!(machine.spaces().len(), 1);
    assert_eq!(machine.devices().len(), 4);
    // Instance paths are the names the file gave, in declaration order —
    // and they are the snapshot chunk keys.
    let paths: Vec<&str> = machine.devices().iter().map(DeviceEntry::path).collect();
    assert_eq!(paths, ["wram", "cpu", "timer", "inv"]);
    assert!(machine.shape().devices().contains_key("wram"));
}

#[test]
fn machine_diagnostics_keep_device_paths_and_declaration_order() {
    let source = TOY.replace(
        "object inv",
        "object aux \"test.ram\" { size = 4K }\n  object inv",
    );
    let options = BuildOptions::new().with_bindings(bindings());
    let machine = build("toy.machine", &source, &registry(), &options).unwrap();
    let expected = [
        ("wram", crate::Diagnostic::new("bytes", 2048)),
        ("aux", crate::Diagnostic::new("bytes", 4096)),
    ];
    assert_eq!(machine.diagnostics(), expected);
    assert_eq!(machine.diagnostics(), expected);
}

#[test]
fn regions_are_mapped_where_the_file_says() {
    let machine = toy();
    let space = machine.space("cpubus").expect("cpubus");
    space
        .write(0x0003, Width::U8, 0xa5, MemAttrs::DEFAULT)
        .expect("ram is writable");
    // 2 KiB mirrored four times across $0000-$1FFF.
    for base in [0x0000u64, 0x0800, 0x1000, 0x1800] {
        assert_eq!(peek(&machine, base + 3), 0xa5, "mirror at {base:#06x}");
    }
    // And the MMIO aperture is a different region entirely.
    assert_eq!(timer_reg(&machine, 0), 0, "no events have fired");
}

#[test]
fn the_realize_sweep_brings_an_idle_inverter_up_high() {
    // The bug §4.3 exists to prevent: nothing has driven anything, so an
    // undriven net sits low — but an inverter's output is high while its
    // input is low, and a machine that skips the sweep comes up with the
    // CPU's interrupt line wrong.
    let machine = toy();
    let nets = machine.nets();
    assert_eq!(nets.len(), 2, "timer→inv and inv→cpu are two nets");
    assert_eq!(nets[0].wire().resolve(Resolve::Or), Level::Low);
    assert_eq!(
        nets[1].wire().resolve(Resolve::Or),
        Level::High,
        "the inverter must have announced its idle level"
    );
}

#[test]
fn a_cpu_runs_against_its_own_address_space() {
    let mut machine = toy();
    machine.run_for(a_millisecond()).expect("the machine runs");

    // The CPU wrote its cycle count into RAM through the bus, so a
    // non-zero value here proves the whole path: budget → run → space →
    // region → store.
    let cycles = machine
        .space("cpubus")
        .expect("cpubus")
        .read(0x0100, Width::U32, MemAttrs::DEFAULT)
        .expect("ram");
    // 1 ms at master/4 = 250 kHz is 250 ticks.
    assert_eq!(cycles, 250);
    // And it saw the interrupt line the sweep left asserted.
    assert_eq!(peek(&machine, 0x0104), 1);
}

#[test]
fn domains_sharing_a_crystal_keep_an_exact_ratio() {
    // §4.2's whole claim, at machine level: master/4 and master/8 are 2:1
    // forever, and the timer's counter advances even though nothing drives
    // it, because it descends from the same crystal.
    let mut machine = toy();
    machine.run_for(a_millisecond()).expect("runs");
    let cpu = machine.device("cpu").and_then(DeviceEntry::domain).unwrap();
    let timer = machine
        .device("timer")
        .and_then(DeviceEntry::domain)
        .unwrap();
    let cpu_ticks = machine.clocks().ticks(cpu).unwrap();
    let timer_ticks = machine.clocks().ticks(timer).unwrap();
    assert_eq!(cpu_ticks, 250);
    assert_eq!(timer_ticks, 125);
    assert_eq!(cpu_ticks, timer_ticks * 2);
}

#[test]
fn an_event_reaches_its_device_and_the_deferred_queue_drains() {
    let mut machine = toy();
    machine
        .schedule_after_ticks("timer", 10, 0x2a)
        .expect("the timer has a clock domain");
    machine.run_for(a_millisecond()).expect("runs");

    assert_eq!(timer_reg(&machine, 0), 1, "the event fired once");
    assert_eq!(timer_reg(&machine, 1), 1, "the deferred action ran");
    assert_eq!(timer_reg(&machine, 2), 1, "the output went high");
    assert_eq!(timer_reg(&machine, 3), 0x2a, "the token came back");

    // The inverter followed its input down, and the CPU saw it.
    assert_eq!(
        machine.nets()[1].wire().resolve(Resolve::Or),
        Level::Low,
        "the inverter must drop its output when its input rises"
    );
}

#[test]
fn an_event_for_an_unknown_device_is_refused() {
    let mut machine = toy();
    let e = machine
        .schedule_after_ticks("nosuch", 1, 0)
        .expect_err("no such device");
    assert!(e.to_string().contains("nosuch"), "{e}");
    // `inv` has no clock, so it cannot have a deadline either.
    let e = machine
        .schedule_after_ticks("inv", 1, 0)
        .expect_err("no clock");
    assert!(e.to_string().contains("clock domain"), "{e}");
}

#[test]
fn unread_character_input_survives_the_recorders_rewind_hook() {
    use crate::host::chardev::{CharDevice, ports};

    let mut options = BuildOptions::new().with_bindings(bindings());
    let recorder = Arc::new(Recorder::recording());
    options.realize.recorder = Some(Arc::clone(&recorder));
    let console = ports::open(&options.realize.hosts, "console").unwrap();
    let aux = ports::open(&options.realize.hosts, "aux").unwrap();
    let mut machine = build("toy.machine", TOY, &registry(), &options).unwrap();
    let empty = machine.save().unwrap();
    assert!(StateReader::new(&empty).unwrap().find("/chardev").is_none());
    recorder.post(&ports::channel("console"), b"abcd").unwrap();
    machine.run_for(a_millisecond()).unwrap();
    assert_eq!(console.read_byte(), Some(b'a'));
    aux.feed(b"xy");
    let saved = machine.save().unwrap();
    console.write_byte(b'!');
    assert_eq!(machine.save().unwrap(), saved, "host output is external");
    aux.clear();
    console.feed(b"later");
    machine.load_with_rollback(&saved).unwrap();
    assert_eq!(machine.save().unwrap(), saved);
    assert_eq!(aux.read_byte(), Some(b'x'));
    assert_eq!(console.read_byte(), Some(b'b'));
    assert_eq!(console.pending_input(), 2);
    assert_eq!(console.pending_output(), 0);
    machine.load(&empty).unwrap();
    assert_eq!(console.pending_input(), 0);
    assert_eq!(aux.pending_input(), 0);
    let mut other = toy();
    let before = other.save().unwrap();
    assert!(
        other
            .load(&saved)
            .unwrap_err()
            .to_string()
            .contains("character port")
    );
    assert_eq!(other.save().unwrap(), before);
}

/// Two posts can reach the same guest instant on different host calls.
/// A replay sees them both at once. Checkpoints from either run must
/// resume at the correct byte, including a stop before the first post.
#[test]
fn character_queues_split_a_declined_round_without_changing_guest_hashes() {
    use crate::host::chardev::{CharDevice, ports};
    let board = |recorder: &Arc<Recorder>| {
        let mut options = BuildOptions::new().with_bindings(bindings());
        options.realize.recorder = Some(Arc::clone(recorder));
        let port = ports::open(&options.realize.hosts, "console").unwrap();
        let source = TOY.replace(
            "osc master = 1000000 Hz",
            "osc master = 1000000 Hz\n  quantum = 1ms\n  threading deterministic",
        );
        (
            build("toy.machine", &source, &registry(), &options).unwrap(),
            port,
        )
    };
    let us = |n| GlobalTime::from_nanos(n * 1_000u64);
    let recorder = Arc::new(Recorder::recording());
    let (mut live, port) = board(&recorder);
    let channel = ports::channel("console");
    live.run_until(us(100)).unwrap();
    let empty = live.save().unwrap();
    recorder.post(&channel, b"a").unwrap();
    live.run_until(us(250)).unwrap();
    let first = live.save().unwrap();
    let hash = live.state_hash().unwrap();
    assert_eq!(
        Machine::snapshot_hash(&StateReader::new(&first).unwrap()).unwrap(),
        hash
    );
    assert_eq!(port.pending_input(), 1);
    recorder.post(&channel, b"bc").unwrap();
    live.run_until(us(1000)).unwrap();
    let end = live.save().unwrap();
    let replay = Arc::new(Recorder::replaying(recorder.log()));
    let (mut other, fresh) = board(&replay);
    other.run_until(us(250)).unwrap();
    assert_eq!(fresh.pending_input(), 3);
    let both = other.save().unwrap();
    assert_ne!(both, first);
    assert_eq!(other.state_hash().unwrap(), hash);
    for (checkpoint, cursor, pending) in [(&empty, 0, 0), (&first, 1, 1), (&both, 2, 3)] {
        other.load(checkpoint).unwrap();
        assert_eq!(replay.cursor(), cursor);
        assert_eq!(fresh.pending_input(), pending);
        assert_eq!(other.save().unwrap(), *checkpoint);
        other.run_until(us(1000)).unwrap();
        assert_eq!(other.save().unwrap(), end);
        for byte in b"abc" {
            assert_eq!(fresh.read_byte(), Some(*byte));
        }
        assert_eq!(fresh.pending_input(), 0);
    }
}

#[test]
fn invalid_character_queues_are_rejected_before_changing_the_machine() {
    use crate::host::chardev::{PORT_CAPACITY, ports};

    let options = BuildOptions::new().with_bindings(bindings());
    let console = ports::open(&options.realize.hosts, "console").unwrap();
    let mut machine = build("toy.machine", TOY, &registry(), &options).unwrap();
    machine.run_for(a_millisecond()).unwrap();
    console.feed(b"live input");
    let before = machine.save().unwrap();
    for sizes in [&[0][..], &[1, 2], &[PORT_CAPACITY + 1]] {
        let mut state = toy().save_buffered().unwrap();
        {
            let mut chunk = state.chunk("/chardev", "machine.chardev", 1).unwrap();
            chunk.write_u64(u64::MAX).unwrap();
            for &size in sizes {
                chunk.write_str("console").unwrap();
                chunk.write_bytes(&alloc::vec![0; size]).unwrap();
            }
        }
        machine.load(&state.to_vec().unwrap()).unwrap_err();
        assert_eq!(machine.save().unwrap(), before);
    }
}

#[test]
fn a_snapshot_round_trips_to_an_identical_state_hash() {
    let mut machine = toy();
    machine.schedule_after_ticks("timer", 10, 7).unwrap();
    machine.run_for(a_millisecond()).expect("runs");

    let saved = machine.save().expect("saves");
    let hash = machine.state_hash().expect("hashes");
    let expected = saved.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    assert_eq!(hash, expected);
    assert_eq!(machine.nondeterministic_state_hash().unwrap(), expected);

    // Into a second machine built from the same description, which is the
    // case that matters: a save state is loaded by a fresh process.
    let mut restored = toy();
    assert_ne!(
        restored.state_hash().expect("hashes"),
        hash,
        "a fresh machine must not already match a run one"
    );
    restored.load(&saved).expect("loads");
    assert_eq!(restored.state_hash().expect("hashes"), hash);
    assert_eq!(restored.save().expect("saves"), saved);

    // The state is really there, not just its hash: the timer's event
    // count, and the RAM the cpu wrote through the bus.
    assert_eq!(timer_reg(&restored, 0), 1);
    assert_eq!(
        restored
            .space("cpubus")
            .unwrap()
            .read(0x0100, Width::U32, MemAttrs::DEFAULT)
            .unwrap(),
        250
    );
}

#[test]
fn a_snapshot_carries_the_clock_and_the_wires() {
    let mut machine = toy();
    machine.run_for(a_millisecond()).expect("runs");
    let saved = machine.save().expect("saves");

    let reader = StateReader::new(&saved).expect("well formed");
    let migrations = Migrations::new();
    let clocks = reader
        .load(
            crate::machine::machine::CLOCK_PATH,
            crate::machine::machine::CLOCK_CLASS,
            crate::machine::machine::MACHINE_STATE_VERSION,
            &migrations,
        )
        .expect("a clock chunk");
    let mut r = clocks.reader();
    assert_eq!(r.read_seq_len(8).expect("count"), 1, "one crystal");
    assert_eq!(r.read_u64().expect("units"), 1_000, "1 ms of master ticks");

    assert!(reader.find(crate::machine::machine::WIRE_PATH).is_some());
    assert!(reader.find(crate::machine::machine::SCHED_PATH).is_some());
}

#[test]
fn a_snapshot_carries_the_scheduler_and_the_events_it_was_holding() {
    // §4.5: the scheduler is architectural state. Before it was in the
    // snapshot, a restored machine came back at virtual time zero with an
    // empty queue, and a pending timer simply never fired again.
    let mut machine = toy();
    // The timer runs at 125 kHz, so this is 8 ms out — still pending after
    // the millisecond below, which is the case that matters.
    machine.schedule_after_ticks("timer", 1_000, 7).unwrap();
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(timer_reg(&machine, 0), 0, "not due yet");

    let saved = machine.save().expect("saves");
    let now = machine.now();
    assert!(now > crate::clock::GlobalTime::ZERO);

    let mut restored = toy();
    restored.load(&saved).expect("loads");
    assert_eq!(
        restored.now(),
        now,
        "virtual time is state, not a fresh start"
    );

    // Run both machines past the deadline. The restored one fires the event
    // it was saved holding, at the same instant, and ends in the same state.
    let deadline = crate::clock::GlobalTime::from_nanos(20_000_000);
    machine.run_until(deadline).expect("runs");
    restored.run_until(deadline).expect("runs");
    assert_eq!(timer_reg(&machine, 0), 1, "the saved machine fired it");
    assert_eq!(timer_reg(&restored, 0), 1, "and so did the restored one");
    assert_eq!(
        restored.state_hash().expect("hashes"),
        machine.state_hash().expect("hashes")
    );
}

#[test]
fn a_snapshot_from_another_machine_is_a_diff_not_a_crash() {
    let machine = toy();
    let saved = machine.save().expect("saves");
    let options = BuildOptions::new().with_bindings(bindings());
    let mut small = build(
        "small.machine",
        "machine \"toy\" { object wram \"test.ram\" { size = 1K } }",
        &registry(),
        &options,
    )
    .expect("builds");
    let e = small.load(&saved).expect_err("different shape");
    assert!(e.to_string().contains("cpu"), "{e}");
}

#[test]
fn reset_returns_a_run_machine_to_its_cold_state() {
    let mut machine = toy();
    let cold = machine.state_hash().expect("hashes");
    machine.schedule_after_ticks("timer", 10, 7).unwrap();
    machine.run_for(a_millisecond()).expect("runs");
    assert_ne!(machine.state_hash().expect("hashes"), cold);

    machine.reset(ResetKind::Cold);
    // Virtual time is not device state and keeps running across a reset,
    // so the comparison is over the devices and the wires.
    assert_eq!(timer_reg(&machine, 0), 0);
    assert_eq!(peek(&machine, 0x0100), 0, "cold reset clears memory");
    assert_eq!(
        machine.nets()[1].wire().resolve(Resolve::Or),
        Level::High,
        "the sweep runs after every reset, not only the first"
    );
}

#[test]
fn a_warm_reset_leaves_memory_alone() {
    let mut machine = toy();
    machine
        .space("cpubus")
        .unwrap()
        .write(0x0010, Width::U8, 0x5a, MemAttrs::DEFAULT)
        .unwrap();
    machine.reset(ResetKind::Warm);
    assert_eq!(peek(&machine, 0x0010), 0x5a);
    machine.reset(ResetKind::Cold);
    assert_eq!(peek(&machine, 0x0010), 0x00);
}

#[test]
fn two_sources_on_one_pin_are_a_wired_or() {
    // §4.3's classic bug: the APU deasserts IRQ while the cartridge still
    // asserts it. A sink that only knows "someone said low" drops a line
    // that must stay high.
    const TWO: &str = r#"
machine "two" {
  osc master = 1000000 Hz
  space cpubus { width = 16 }
  object cpu "test.cpu"   { clock = master / 4, space = cpubus }
  object a   "test.timer" { clock = master / 4 }
  object b   "test.timer" { clock = master / 4 }
  wire a.out -> cpu.irq
  wire b.out -> cpu.irq
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let machine = build("two.machine", TWO, &registry(), &options).expect("builds");
    assert_eq!(machine.nets().len(), 1, "one pin, one net, two drivers");
    let net = &machine.nets()[0];
    assert_eq!(net.sources().len(), 2);
    let (a, b) = (net.sources()[0].id, net.sources()[1].id);
    let wire = net.wire();

    wire.set(a, Level::High);
    assert_eq!(wire.resolve(Resolve::Or), Level::High);
    wire.set(b, Level::High);
    wire.set(a, Level::Low);
    assert_eq!(
        wire.resolve(Resolve::Or),
        Level::High,
        "b is still asserting"
    );
    wire.set(b, Level::Low);
    assert_eq!(wire.resolve(Resolve::Or), Level::Low);
}

#[test]
fn a_combinational_wire_cycle_is_refused_by_realize() {
    // The validator rejects this too, but realize must not depend on
    // having been validated: the sweep needs an order and there is none.
    const RING: &str = r#"
machine "ring" {
  object x "test.not" { }
  object y "test.not" { }
  wire x.out -> y.in
  wire y.out -> x.in
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let e = build("ring.machine", RING, &registry(), &options).expect_err("a ring");
    assert!(e.to_string().contains("cycle"), "{e}");
}

#[test]
fn a_class_the_registry_does_not_have_is_named() {
    const M: &str = r#"machine "m" { object d "test.nope" { } }"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let e = build("m.machine", M, &registry(), &options).expect_err("unknown class");
    let text = e.to_string();
    assert!(text.contains("test.nope"), "{text}");
    assert!(text.contains("feature"), "{text}");
}

#[test]
fn an_unbound_class_cannot_be_mapped() {
    // Constructed, reset and snapshotted — but it publishes no regions, so
    // naming one is an error that says exactly that rather than a silent
    // empty mapping.
    const M: &str = r#"
machine "m" {
  space s { width = 16 }
  object w "test.witness" { }
  map s 0 size 16 = w
}
"#;
    let options = BuildOptions::new(); // no bindings at all
    let e = build("m.machine", M, &registry(), &options).expect_err("unbound");
    assert!(e.to_string().contains("publishes no regions"), "{e}");
}

#[test]
fn a_failed_realize_unrealizes_what_it_already_did() {
    const M: &str = r#"
machine "m" {
  object w "test.witness" { }
  object boom "test.explode" { }
}
"#;
    let before = UNREALIZED.load(Relaxed);
    let options = BuildOptions::new().with_bindings(bindings());
    let e = build("m.machine", M, &registry(), &options).expect_err("explodes");
    assert!(e.to_string().contains("always fails"), "{e}");
    assert!(
        UNREALIZED.load(Relaxed) > before,
        "the witness must have been unrealized"
    );
}

#[test]
fn a_mapping_priority_decides_an_overlap() {
    // PCI BAR over RAM, boot-ROM shadowing, a cartridge window: §4.1's
    // overlap rule, spelled in the machine file.
    const M: &str = r#"
machine "m" {
  space s { width = 16 }
  object low  "test.ram" { size = 0x200 }
  object high "test.ram" { size = 0x100 }
  map s 0x0000 size 0x200 = low
  map s 0x0000 size 0x100 = high { priority = 1 }
  map s 0x1000 size 0x100 = high
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let machine = build("m.machine", M, &registry(), &options).expect("builds");
    let space = machine.space("s").expect("s");
    space
        .write(0x0000, Width::U8, 0xaa, MemAttrs::DEFAULT)
        .expect("writable");
    // 0x1000 is `high` and nothing else, so this says which store the
    // write landed in.
    assert_eq!(
        space
            .read(0x1000, Width::U8, MemAttrs::DEFAULT)
            .expect("mapped"),
        0xaa,
        "the higher priority mapping must win the overlap"
    );
    // And past `high`'s 0x100 bytes, `low` is still there.
    space
        .write(0x0150, Width::U8, 0x55, MemAttrs::DEFAULT)
        .expect("writable");
    assert_eq!(
        space
            .read(0x0150, Width::U8, MemAttrs::DEFAULT)
            .expect("mapped"),
        0x55
    );
}

#[test]
fn a_mapping_may_be_narrowed_to_one_direction() {
    // The board decides what the bus may do to a chip, not the chip. Both
    // stores here are ordinary RAM; the decode in front of them is what
    // sends reads to one and writes to the other — a Master System's
    // slot 2 with `$FFFC` bit 3 set, in three lines.
    const M: &str = r#"
machine "m" {
  space s { width = 16 }
  object rom "test.ram" { size = 0x100 }
  object sram "test.ram" { size = 0x100 }
  map s 0x8000 size 0x100 = rom  { perms = "r-x" }
  map s 0x8000 size 0x100 = sram { perms = "-w-", priority = 1 }
  map s 0x9000 size 0x100 = sram
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let machine = build("m.machine", M, &registry(), &options).expect("builds");
    let space = machine.space("s").expect("s");

    space
        .write(0x8000, Width::U8, 0x5a, MemAttrs::DEFAULT)
        .expect("the write half is permitted");
    assert_eq!(
        space
            .read(0x9000, Width::U8, MemAttrs::DEFAULT)
            .expect("mapped"),
        0x5a,
        "the write reached `sram`, which is also visible on its own"
    );
    assert_eq!(
        space
            .read(0x8000, Width::U8, MemAttrs::DEFAULT)
            .expect("the read half is permitted"),
        0x00,
        "and the read still sees `rom`, which nothing wrote"
    );
}

#[test]
fn an_unspellable_permission_set_is_diagnosed() {
    const M: &str = r#"
machine "m" {
  space s { width = 16 }
  object r "test.ram" { size = 0x100 }
  map s 0x0000 size 0x100 = r { perms = "rwe" }
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let e = build("m.machine", M, &registry(), &options).expect_err("not a permission set");
    assert!(e.to_string().contains("rwx"), "{e}");
}

#[test]
fn a_mapping_may_reverse_the_byte_order_it_is_seen_through() {
    // A big-endian device on a little-endian bus is normal, not exotic
    // (§4.1) — and the same bytes seen through two windows is the test.
    const M: &str = r#"
machine "m" {
  space s { width = 16 }
  object r "test.ram" { size = 0x100 }
  map s 0x0000 size 0x100 = r
  map s 0x1000 size 0x100 = r { endian = "big" }
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let machine = build("m.machine", M, &registry(), &options).expect("builds");
    let space = machine.space("s").expect("s");
    space
        .write(0x0000, Width::U16, 0x1234, MemAttrs::DEFAULT)
        .expect("writable");
    assert_eq!(
        space
            .read(0x1000, Width::U16, MemAttrs::DEFAULT)
            .expect("mapped"),
        0x3412,
        "the same two bytes, read the other way round"
    );
}

#[test]
fn an_unknown_mapping_attribute_says_what_is_accepted() {
    const M: &str = r#"
machine "m" {
  space s { width = 16 }
  object r "test.ram" { size = 0x100 }
  map s 0 size 0x100 = r { prority = 1 }
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let e = build("m.machine", M, &registry(), &options).expect_err("typo");
    let text = e.to_string();
    assert!(text.contains("prority"), "{text}");
    assert!(text.contains("priority"), "{text}");
}

#[test]
fn a_mapping_larger_than_its_region_says_to_mirror() {
    const M: &str = r#"
machine "m" {
  space s { width = 16 }
  object r "test.ram" { size = 1K }
  map s 0 size 0x2000 = r
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let e = build("m.machine", M, &registry(), &options).expect_err("too big");
    assert!(e.to_string().contains("mirror()"), "{e}");
}

#[test]
fn a_clock_may_hang_off_another_objects_domain() {
    const M: &str = r#"
machine "m" {
  osc master = 1000000 Hz
  space s { width = 16 }
  object cpu "test.cpu" { clock = master / 4, space = s }
  object t   "test.timer" { clock = cpu / 2 }
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let mut machine = build("m.machine", M, &registry(), &options).expect("builds");
    machine.run_for(a_millisecond()).expect("runs");
    let cpu = machine.device("cpu").and_then(DeviceEntry::domain).unwrap();
    let t = machine.device("t").and_then(DeviceEntry::domain).unwrap();
    assert_eq!(machine.clocks().ticks(cpu).unwrap(), 250);
    assert_eq!(machine.clocks().ticks(t).unwrap(), 125);
}

#[derive(Debug, Default)]
struct Sampler {
    source: Mutex<Option<DomainId>>,
    tick: AtomicU64,
}

impl Device for Sampler {
    fn class(&self) -> &'static DeviceClass {
        &SAMPLER_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {
        self.tick.store(0, Relaxed);
    }
    fn is_lazy(&self) -> bool {
        true
    }
    fn lazy_domain(&self) -> Option<DomainId> {
        *self.source.lock()
    }
    fn current_tick(&self) -> u64 {
        self.tick.load(Relaxed)
    }
    fn advance_to(&self, tick: u64) {
        self.tick.store(tick, Relaxed);
    }
}

impl Instance for Sampler {
    fn bind(&self, ctx: &BindCtx<'_>) -> Result<()> {
        *self.source.lock() = ctx.peer("timer")?.domain();
        Ok(())
    }
}

static SAMPLER_CLASS: DeviceClass = DeviceClass {
    name: "test.sampler",
    version: 1,
    summary: "sample on the timer's clock unless given a dedicated clock",
    properties: &[],
    construct: |_| Ok(Box::<Sampler>::default()),
};

#[test]
fn lazy_devices_share_a_clock_unless_they_declare_one() {
    const M: &str = r#"
machine "m" {
  osc master = 1000000 Hz
  object timer "test.timer" { clock = master / 4 }
  object shared "test.sampler" { }
  object dedicated "test.sampler" { clock = master / 8 }
}
"#;
    let mut classes = registry();
    classes.add(&SAMPLER_CLASS).unwrap();
    let options = BuildOptions::new()
        .with_bindings(bindings().with("test.sampler", |_| Ok(Arc::new(Sampler::default()))));
    let mut machine = build("m.machine", M, &classes, &options).unwrap();
    assert_eq!(machine.clocks().domain_count(), 3);
    let shared = machine.device("shared").unwrap();
    assert!(shared.domain().is_none());
    assert_eq!(
        machine
            .scheduler()
            .lazy_domain(shared.lazy().unwrap())
            .unwrap(),
        machine.device("timer").unwrap().domain().unwrap()
    );
    machine.run_for(a_millisecond()).unwrap();
    machine.scheduler().sync_every_lazy_device().unwrap();
    for (name, ticks) in [("shared", 250), ("dedicated", 125)] {
        assert_eq!(machine.device(name).unwrap().device().current_tick(), ticks);
    }

    let missing = M.replace("clock = master / 4", "");
    let err = build("m.machine", &missing, &classes, &options).unwrap_err();
    assert!(err.to_string().contains("needs a clock domain"), "{err}");
}

#[test]
fn a_cpu_with_no_address_space_is_refused_at_bind() {
    const M: &str = r#"
machine "m" {
  osc master = 1000000 Hz
  object cpu "test.cpu" { clock = master / 4 }
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let e = build("m.machine", M, &registry(), &options).expect_err("no space");
    assert!(e.to_string().contains("address space"), "{e}");
}

#[test]
fn realize_takes_a_bare_registry() {
    // The signature the CLI reaches for: no bindings, so nothing maps and
    // nothing wires, but the devices are constructed, reset and
    // snapshotted like any others.
    const M: &str = r#"
machine "bare" {
  object w "test.witness" { }
  object x "test.witness" { }
}
"#;
    let mut map = crate::machine::SourceMap::new();
    let root = map.add("bare.machine", M).expect("fits");
    let resolved = crate::machine::resolve(
        &mut map,
        root,
        &mut crate::machine::sources::NoIncludes,
        &crate::machine::ResolveOptions::new(),
    )
    .expect("resolves");
    let machine = realize(&resolved, &registry()).expect("realizes");
    assert_eq!(machine.devices().len(), 2);
    assert!(machine.devices().iter().all(|d| d.instance().is_none()));
    assert!(machine.nets().is_empty());
    assert!(!machine.save().expect("saves").is_empty());
}

#[test]
fn a_scheduler_that_cannot_advance_is_reported_rather_than_hanging() {
    let mut map = crate::machine::SourceMap::new();
    let root = map.add("toy.machine", TOY).expect("fits");
    let resolved = crate::machine::resolve(
        &mut map,
        root,
        &mut crate::machine::sources::NoIncludes,
        &crate::machine::ResolveOptions::new(),
    )
    .expect("resolves");
    let mut options = RealizeOptions::new();
    options.scheduler.quantum = crate::clock::GlobalTime::ZERO;
    let mut machine = realize_with(&resolved, &registry(), &bindings(), &options)
        .expect("a zero quantum is legal to build");

    // One quantum is a no-op rather than an error: it is the run *loop*
    // that would spin.
    let report = machine.run_quantum().expect("a quantum runs");
    assert_eq!(report.from, report.to);
    let e = machine
        .run_for(a_millisecond())
        .expect_err("cannot advance");
    assert!(e.to_string().contains("quantum is zero"), "{e}");
}

// -----------------------------------------------------------------
// exports: one device's handle in another device's hand
// -----------------------------------------------------------------

/// The toy machine with the CPU pointed at the timer's timebase.
///
/// Note the declaration order: the consumer is declared *before* the
/// publisher, which is the case that would break if exports were resolved
/// during realize rather than during bind.
const EXPORTS: &str = r#"
machine "exports" {
  osc master = 1000000 Hz
  space cpubus { width = 16, unassigned = read-as-ones }

  object wram  "test.ram"   { size = 2K }
  object cpu   "test.cpu"   { clock = master / 4, space = cpubus, timer = timer }
  object timer "test.timer" { clock = master / 8 }

  map cpubus 0x0000 size 0x2000 = mirror(wram)
  map cpubus 0x4000 size 0x0010 = timer.regs
}
"#;

fn build_exports(source: &str) -> Result<Machine> {
    let options = BuildOptions::new().with_bindings(bindings());
    build("exports.machine", source, &registry(), &options)
}

#[test]
fn a_device_reaches_a_siblings_handle_at_bind_time() {
    let mut machine = build_exports(EXPORTS).expect("builds");
    machine
        .schedule_after_ticks("timer", 10, 0)
        .expect("the timer has a clock domain");
    machine.run_for(a_millisecond()).expect("a millisecond");
    // The CPU writes what its timer reads to 0x0108 at the end of every
    // budget, so a non-zero value there is the publisher's own counter
    // arriving in the consumer's hand.
    let seen = machine
        .space("cpubus")
        .expect("cpubus")
        .read(0x0108, Width::U32, MemAttrs::DEFAULT)
        .expect("mapped");
    assert!(seen > 0, "the CPU sampled the timer's cell, got {seen}");
}

#[test]
fn a_handle_survives_a_reset() {
    // The rule the seam has to keep: a handle is wiring, not guest state.
    // Rebooting must not unplug the clock, which is the bug this whole
    // mechanism exists to make impossible rather than merely unlikely.
    let mut machine = build_exports(EXPORTS).expect("builds");
    machine
        .schedule_after_ticks("timer", 10, 0)
        .expect("the timer has a clock domain");
    machine.run_for(a_millisecond()).expect("a millisecond");
    machine.reset(ResetKind::Cold);
    machine
        .schedule_after_ticks("timer", 10, 0)
        .expect("the timer still has a clock domain");
    machine
        .run_for(a_millisecond())
        .expect("another millisecond");
    let seen = machine
        .space("cpubus")
        .expect("cpubus")
        .read(0x0108, Width::U32, MemAttrs::DEFAULT)
        .expect("mapped");
    assert!(seen > 0, "still sampling after a cold reset, got {seen}");
}

#[test]
fn naming_an_object_that_does_not_exist_is_an_error() {
    // Caught by the resolver, before realize ever sees it — a link is a
    // name in the file's own scope, so this is a `file:line:col` error
    // rather than a realize-time one.
    let source = EXPORTS.replace("timer = timer", "timer = nosuch");
    let e = build_exports(&source).expect_err("no such object");
    assert!(e.to_string().contains("nosuch"), "{e}");
}

#[test]
fn naming_an_object_that_publishes_nothing_is_an_error() {
    let source = EXPORTS.replace("timer = timer", "timer = wram");
    let e = build_exports(&source).expect_err("ram publishes no timebase");
    let text = e.to_string();
    // The message has to name all three: who asked, who was asked, and for
    // what. "no such export" in a forty-device machine is unactionable.
    for want in ["cpu", "wram", "test.ram", "timebase"] {
        assert!(text.contains(want), "{want} missing from {text}");
    }
}

/// The three shapes share one id space and one method, so asking for the
/// wrong one has to be a configuration error naming both sides rather than
/// a panic or a silent `None`. A machine file that links two devices which
/// do not understand each other is a thing a person can fix.
#[test]
fn asking_for_the_wrong_shape_says_which_shape_it_is() {
    let cell: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
    let export = Export::Cell(Arc::clone(&cell));

    assert!(export.cell().is_some());
    assert!(export.gate().is_none(), "a cell is not a gate");
    assert!(export.opaque().is_none(), "a cell is not an opaque handle");
    assert_eq!(export.shape(), "a 64-bit cell");

    let opaque = Export::Opaque(Arc::new(7u32));
    assert!(opaque.cell().is_none());
    assert_eq!(opaque.shape(), "an opaque handle");
    assert!(
        Arc::clone(opaque.opaque().expect("opaque"))
            .downcast::<u32>()
            .is_ok(),
        "the payload survives the round trip"
    );
    assert!(
        Arc::clone(opaque.opaque().expect("opaque"))
            .downcast::<u8>()
            .is_err(),
        "and the wrong type is refused rather than reinterpreted"
    );
}

/// Every id this crate defines names itself, so an error can say what was
/// asked for instead of printing a bare number. An embedder's own ids
/// (`0x8000` and above) legitimately do not.
#[test]
fn every_crate_export_id_names_itself() {
    for id in [
        ExportId::TIMEBASE,
        ExportId::CYCLE_GATE,
        ExportId::DMC_FETCH,
        ExportId::PORT_PASSTHROUGH,
        ExportId::CLOCK_TREE,
        ExportId::SNES_PPU_BEAM,
        ExportId::NRF_EVENTS,
    ] {
        assert!(id.name().is_some(), "{id:?} has no name");
    }
    assert!(ExportId(0x8000).name().is_none(), "an embedder's id");
}

#[test]
fn bindings_refuse_a_duplicate_class() {
    let mut b = Bindings::new();
    b.bind("test.ram", make_ram).expect("first");
    let e = b.bind("test.ram", make_ram).expect_err("second");
    assert!(e.to_string().contains("twice"), "{e}");
    assert_eq!(b.len(), 1);
    assert!(!b.is_empty());
    assert_eq!(b.classes().collect::<Vec<_>>(), ["test.ram"]);
}

/// `two.machine` with a `pull` attribute on one of its two wires.
const PULLED: &str = r#"
machine "two" {
  osc master = 1000000 Hz
  space cpubus { width = 16 }
  object cpu "test.cpu"   { clock = master / 4, space = cpubus }
  object a   "test.timer" { clock = master / 4 }
  object b   "test.timer" { clock = master / 4 }
  wire a.out -> cpu.irq { pull = "up" }
  wire b.out -> cpu.irq
}
"#;

#[test]
fn a_pull_on_one_wire_puts_the_whole_net_in_resolved_mode() {
    // A net is a connected component, not a statement, so the resistor is
    // declared once and covers both drivers.
    let options = BuildOptions::new().with_bindings(bindings());
    let machine = build("pulled.machine", PULLED, &registry(), &options).expect("builds");
    assert_eq!(machine.nets().len(), 1);
    let wire = machine.nets()[0].wire();
    assert_eq!(wire.mode(), NetMode::Resolved(Pull::Up));
    let (a, b) = (
        machine.nets()[0].sources()[0].id,
        machine.nets()[0].sources()[1].id,
    );
    assert_eq!(
        wire.resolve_net(),
        Level::Low,
        "the realize sweep announced two push-pull outputs idling low, and \
             a stage overrules a resistor; putting a part that does not know \
             about tri-state on a pulled net is exactly that"
    );
    // Both stages let go, and the resistor is all that is left.
    wire.drive(a, Drive::HiZ);
    wire.drive(b, Drive::HiZ);
    assert_eq!(wire.resolve_net(), Level::High);
    wire.drive(a, Drive::Low);
    assert_eq!(wire.resolve_net(), Level::Low);
    wire.drive(b, Drive::Low);
    wire.drive(a, Drive::HiZ);
    assert_eq!(wire.resolve_net(), Level::Low, "b still holds it down");
    wire.drive(b, Drive::HiZ);
    assert_eq!(wire.resolve_net(), Level::High);
}

#[test]
fn a_net_cannot_carry_two_different_resistors() {
    const CONTRADICTORY: &str = r#"
machine "two" {
  osc master = 1000000 Hz
  space cpubus { width = 16 }
  object cpu "test.cpu"   { clock = master / 4, space = cpubus }
  object a   "test.timer" { clock = master / 4 }
  object b   "test.timer" { clock = master / 4 }
  wire a.out -> cpu.irq { pull = "up" }
  wire b.out -> cpu.irq { pull = "down" }
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let err = build("bad.machine", CONTRADICTORY, &registry(), &options)
        .expect_err("one piece of copper cannot have two resistors on it");
    let text = err.to_string();
    assert!(text.contains("pull"), "{text}");
    assert!(text.contains("contradicts"), "{text}");
}

#[test]
fn a_net_with_no_pull_block_is_the_wire_model_that_was_always_there() {
    const PLAIN: &str = r#"
machine "two" {
  osc master = 1000000 Hz
  space cpubus { width = 16 }
  object cpu "test.cpu"   { clock = master / 4, space = cpubus }
  object a   "test.timer" { clock = master / 4 }
  wire a.out -> cpu.irq
}
"#;
    let options = BuildOptions::new().with_bindings(bindings());
    let machine = build("plain.machine", PLAIN, &registry(), &options).expect("builds");
    assert_eq!(machine.nets()[0].wire().mode(), NetMode::PerSink);
}

/// Two inverters, one on each rail: one drives a CPU interrupt input, the
/// other a third inverter.
const RAILS: &str = r#"
machine "rails" {
  osc master = 1000000 Hz
  space cpubus { width = 16 }
  object cpu "test.cpu" { clock = master / 4, space = cpubus }
  object lo  "test.not" { }
  object hi  "test.not" { }
  object end "test.not" { }
  wire gnd    -> lo.in
  wire vcc    -> hi.in
  wire lo.out -> cpu.irq
  wire hi.out -> end.in
}
"#;

/// The net `object.port` drives.
fn net_driven_by<'m>(machine: &'m Machine, object: &str, port: &str) -> &'m Net {
    let device = machine
        .devices()
        .iter()
        .position(|d| d.path() == object)
        .expect("the object");
    machine
        .nets()
        .iter()
        .find(|n| {
            n.sources()
                .iter()
                .any(|p| p.device == device && p.port == port)
        })
        .expect("a net it drives")
}

#[test]
fn a_rail_drives_its_net_for_ever_and_through_whatever_it_feeds() {
    let options = BuildOptions::new().with_bindings(bindings());
    let mut machine = build("rails.machine", RAILS, &registry(), &options).expect("builds");
    let rails: Vec<_> = machine.nets().iter().filter_map(Net::rail).collect();
    assert_eq!(
        rails,
        [Rail::Gnd, Rail::Vcc],
        "one net per rail, in file order"
    );
    for net in machine.nets().iter().filter(|n| n.rail().is_some()) {
        assert!(net.sources().is_empty(), "a rail is no device's pin");
        let want = match net.rail() {
            Some(Rail::Vcc) => Level::High,
            _ => Level::Low,
        };
        assert_eq!(net.wire().resolve_net(), want);
    }
    // The sweep drove the rails before the inverters announced, so each
    // inverter's output is the opposite of its rail from the first instant.
    assert_eq!(
        net_driven_by(&machine, "lo", "out").wire().resolve_net(),
        Level::High
    );
    assert_eq!(
        net_driven_by(&machine, "hi", "out").wire().resolve_net(),
        Level::Low
    );

    // And a reset, and a snapshot load, leave it so.
    machine.reset(ResetKind::Cold);
    let saved = machine.save().expect("a snapshot");
    let mut restored = build("rails.machine", RAILS, &registry(), &options).expect("builds twice");
    restored.load(&saved).expect("it loads");
    assert_eq!(
        restored.state_hash().expect("a hash"),
        machine.state_hash().expect("a hash")
    );
    assert_eq!(
        net_driven_by(&restored, "lo", "out").wire().resolve_net(),
        Level::High
    );
}

#[test]
fn realize_refuses_a_driver_on_a_rail_net_without_the_validator() {
    // The validator says this first, with a caret; `realize` must not
    // depend on having been validated, so it says it too.
    let resolve = |text: &str| {
        crate::machine::resolve_file("short.machine", text, &Default::default())
            .expect("it resolves")
    };
    let options = RealizeOptions::new();
    let driven = resolve(
        r#"
machine "short" {
  object a "test.not" { }
  object b "test.not" { }
  wire gnd   -> b.in
  wire a.out -> b.in
}
"#,
    );
    let e = realize_with(&driven, &registry(), &bindings(), &options)
        .expect_err("a push-pull output on ground")
        .to_string();
    assert!(e.contains("tied to `gnd`"), "{e}");

    let shorted = resolve(
        r#"
machine "short" {
  object b "test.not" { }
  wire gnd -> b.in
  wire vcc -> b.in
}
"#,
    );
    let e = realize_with(&shorted, &registry(), &bindings(), &options)
        .expect_err("both rails on one net")
        .to_string();
    assert!(e.contains("shorted together"), "{e}");
}

// -----------------------------------------------------------------
// input posted between runs (#244)
// -----------------------------------------------------------------

/// The toy with a 1 ms quantum, run deterministically so it can record.
fn toy_with_a_millisecond_quantum() -> Machine {
    let source = TOY.replacen(
        "osc master = 1000000 Hz",
        "osc master = 1000000 Hz\n  quantum = 1ms\n  threading deterministic",
        1,
    );
    let options = BuildOptions::new().with_bindings(bindings());
    match build("toy.machine", &source, &registry(), &options) {
        Ok(m) => m,
        Err(e) => panic!("{e}"),
    }
}

/// Attach `recorder` with one channel whose sink is guest-visible: it
/// copies the cycle count the cpu last stored (0x0100) into the RAM the cpu
/// sums (0x0040), so where the input landed shows in what the cpu reads
/// next and in the state hash.
fn attach_keys(machine: &mut Machine, recorder: Recorder) -> (Arc<Recorder>, Channel) {
    let space = Arc::clone(machine.space("cpubus").expect("cpubus"));
    let channel = Channel::new(HostKind::new("keys"), "keys");
    let sink = FnSink::new("keys", move |payload: &[u8]| {
        let cycles = space
            .read(0x0100, Width::U32, MemAttrs::DEFAULT)
            .expect("mapped");
        space
            .write(0x0040, Width::U32, cycles, MemAttrs::DEFAULT)
            .expect("mapped");
        space
            .write(0x0044, Width::U8, u64::from(payload[0]), MemAttrs::DEFAULT)
            .expect("mapped");
    });
    let recorder = Arc::new(recorder);
    recorder
        .register(channel.clone(), Arc::new(sink) as Arc<dyn InputSink>)
        .expect("a fresh recorder takes a channel");
    machine
        .set_recorder(Arc::clone(&recorder))
        .expect("the toy runs deterministically");
    (recorder, channel)
}

/// Run `machine` on to exactly `at`: a span made of rounded microseconds
/// would stop just short of a quantum boundary and decline the round there.
fn run_to(machine: &mut Machine, at: GlobalTime) {
    let left = at.raw() - machine.scheduler().now().raw();
    machine.run_for(GlobalTime::from_raw(left)).expect("runs");
}

/// Input posted after a run stopped inside a round reaches the guest where
/// the machine stands — the frontier, 1 ms — and not at the end of the next
/// round to execute, and a replay taken whole puts it in the same place.
/// Before the fix the recorder was drained once per frontier, at a round top
/// that had already gone by, and the key reached the guest at 2 ms.
#[test]
fn input_posted_after_a_declined_round_lands_on_the_frontier() {
    let ms = a_millisecond();
    let two_ms = GlobalTime::from_raw(ms.raw() * 2);
    let us = |n: u64| GlobalTime::from_nanos(n * 1_000);

    let mut machine = toy_with_a_millisecond_quantum();
    let (recorder, channel) = attach_keys(&mut machine, Recorder::recording());
    machine.run_for(ms).expect("runs");
    // A stop inside the next round declines it: time moves, nothing runs.
    machine.run_for(us(200)).expect("runs");
    assert_eq!(machine.scheduler().frontier(), ms);
    assert_eq!(machine.scheduler().now(), us(1_200));

    assert!(recorder.post(&channel, &[0x5a]).expect("posts"));
    run_to(&mut machine, two_ms);
    assert_eq!(
        peek(&machine, 0x0044),
        0x5a,
        "the key reached the guest within the run it was posted before"
    );
    let at_delivery = machine
        .space("cpubus")
        .unwrap()
        .read(0x0040, Width::U32, MemAttrs::DEFAULT)
        .unwrap();
    assert_eq!(
        at_delivery, 250,
        "delivered where the machine stood, after one millisecond of cpu"
    );
    let log = recorder.log();
    assert_eq!(log.len(), 1);
    assert_eq!(log.events()[0].at, ms, "stamped with the frontier");
    let hash = machine.state_hash().expect("hashes");

    // Replayed whole, and in slices that decline rounds of their own, the
    // log reproduces the run.
    for slice in [two_ms, us(250), us(7)] {
        let mut replay = toy_with_a_millisecond_quantum();
        let _ = attach_keys(&mut replay, Recorder::replaying(log.clone()));
        while replay.scheduler().now() < two_ms {
            let left = two_ms.raw() - replay.scheduler().now().raw();
            let step = GlobalTime::from_raw(slice.raw().min(left));
            replay.run_for(step).expect("replays");
        }
        assert_eq!(
            replay.state_hash().expect("hashes"),
            hash,
            "replayed at {slice:?} slices"
        );
    }
}

// -----------------------------------------------------------------
// the access watch, from a machine (`exec::observe`)
// -----------------------------------------------------------------

use crate::exec::observe::{
    AccessKinds, AccessObserver, AccessWatch, MemAccess, MemAccessKind, PendingAccess, Verdict,
    WatchSet,
};
use crate::exec::{Access, Exit, ExitReason};
use crate::machine::AccessStop;
use crate::sched::TickCursor;

/// A core as `exec::observe` asks a CPU crate to write one, reduced to what
/// the seam needs: every tick is one instruction, the instruction at `pc`
/// stores one byte at address `pc`, and `pc` starts at zero — so the
/// instruction count, the program counter and the core's own tick are one
/// number.
#[derive(Debug, Default)]
struct WatchedCpu {
    pc: AtomicU64,
    watch: Mutex<Option<AccessWatch>>,
    stop: Mutex<Option<Exit>>,
    cursor: Mutex<Option<TickCursor>>,
    /// Whether this core can stop before a store. `false` is a core
    /// written before the before-set existed: it never looks at one.
    refuses: bool,
    /// The pass: the next instruction is not offered to `before`.
    pass: crate::sync::AtomicBool,
}

impl Device for WatchedCpu {
    fn class(&self) -> &'static DeviceClass {
        &WATCHED_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {
        // Guest state only: the watch and a stop it asked for stay. The
        // pass goes: the instruction it was armed for is gone.
        self.pc.store(0, Relaxed);
        self.pass.store(false, Relaxed);
    }
    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        w.write_u64(self.pc.load(Relaxed))
    }
    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        self.pc.store(r.read_u64()?, Relaxed);
        self.pass.store(false, Relaxed);
        Ok(())
    }
    fn is_runnable(&self) -> bool {
        true
    }
    fn attach_cursor(&self, cursor: TickCursor) {
        cursor.stop_at_new_events();
        *self.cursor.lock() = Some(cursor);
    }

    fn run(&self, budget: Budget) -> Consumed {
        let watch = self.watch.lock().clone();
        let mut pc = self.pc.load(Relaxed);
        let mut used = 0;
        while used < budget.ticks {
            let access = MemAccess::scalar(MemAccessKind::Store, pc, pc, 1, pc & 0xff);
            // Offered before it is made, unless this instruction has a
            // pass. Refused: keep the exit, end the turn on the boundary
            // *before* the instruction, and charge nothing for it.
            if self.refuses
                && !self.pass.load(Relaxed)
                && let Some(watch) = &watch
                && watch.offer(&PendingAccess::of(&access)).is_stop()
            {
                *self.stop.lock() = Some(
                    Exit::new(ExitReason::WATCH_BEFORE, pc, 1)
                        .with_detail(u64::from(access.width()))
                        .with_access(access.address(), access.kind().access()),
                );
                let cursor = self.cursor.lock().clone();
                if let Some(cursor) = cursor {
                    let _ = cursor.end_turn_before(pc);
                }
                break;
            }
            pc += 1;
            used += 1;
            // Retired: a pass is spent by exactly this.
            self.pass.store(false, Relaxed);
            let verdict = watch
                .as_ref()
                .map_or(Verdict::Continue, |watch| watch.report(&access));
            if verdict.is_stop() {
                // The recipe, in order: keep the exit, end the turn at this
                // instruction's boundary, execute no more.
                *self.stop.lock() = Some(
                    Exit::new(ExitReason::WATCH, access.pc(), 1)
                        .with_detail(u64::from(access.width()))
                        .with_access(access.address(), access.kind().access()),
                );
                // Cloned out: `end_turn` takes leaf locks of its own.
                let cursor = self.cursor.lock().clone();
                if let Some(cursor) = cursor {
                    let _ = cursor.end_turn(pc);
                }
                break;
            }
        }
        self.pc.store(pc, Relaxed);
        Consumed::new(used)
    }

    fn access_watch_kinds(&self) -> AccessKinds {
        AccessKinds::STORE
    }
    fn attach_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        if !self.refuses {
            // The core as it was written before the before-set existed,
            // unchanged: it asks about the one set it knows.
            let watch = watch.filter(|watch| !watch.set().is_empty());
            if watch
                .as_ref()
                .is_some_and(|watch| !AccessKinds::STORE.contains(watch.set().kinds()))
            {
                *self.watch.lock() = None;
                return false;
            }
            *self.watch.lock() = watch;
            return true;
        }
        let watch = watch.filter(|watch| !watch.is_empty());
        if watch.as_ref().is_some_and(|watch| {
            !AccessKinds::STORE.contains(watch.set().kinds())
                || !self
                    .access_refuse_kinds()
                    .contains(watch.before_set().kinds())
        }) {
            *self.watch.lock() = None;
            return false;
        }
        *self.watch.lock() = watch;
        true
    }
    fn access_refuse_kinds(&self) -> AccessKinds {
        if self.refuses {
            AccessKinds::STORE
        } else {
            AccessKinds::NONE
        }
    }
    fn arm_access_pass(&self, armed: bool) -> bool {
        if !self.refuses {
            return !armed;
        }
        self.pass.store(armed, Relaxed);
        true
    }
    fn take_access_stop(&self) -> Option<Exit> {
        self.stop.lock().take()
    }
}

impl Instance for WatchedCpu {}

static WATCHED_CLASS: DeviceClass = DeviceClass {
    name: "test.watched",
    version: 1,
    summary: "test-only core that reports its stores to an access watch",
    properties: &[],
    construct: |_| Ok(Box::<WatchedCpu>::default()),
};

/// Stops the core on a store to one of `at` — after it, and before it if a
/// before-set offers it — and keeps what it was shown.
#[derive(Debug, Default)]
struct StopOn {
    at: Vec<u64>,
    seen: Mutex<Vec<MemAccess>>,
    offered: Mutex<Vec<PendingAccess>>,
}

impl AccessObserver for StopOn {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.seen.lock().push(*access);
        if self.at.contains(&access.address()) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
    fn before(&self, access: &PendingAccess) -> Verdict {
        self.offered.lock().push(*access);
        if self.at.contains(&access.address()) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// Two watchable cores, `a` then `b`, each at 250 kHz, and a 1 ms quantum:
/// 250 instructions a round.
fn watched(extra: &str) -> Machine {
    watched_cores(extra, true)
}

/// [`watched`], with cores that can stop before a store (`refuses`) or
/// cores written before that was possible.
fn watched_cores(extra: &str, refuses: bool) -> Machine {
    let source = alloc::format!(
        r#"
machine "w" {{
  osc master = 1000000 Hz
  quantum = 1ms
  {extra}
  object a "test.watched" {{ clock = master / 4 }}
  object b "test.watched" {{ clock = master / 4 }}
}}
"#
    );
    let mut classes = registry();
    classes.add(&WATCHED_CLASS).unwrap();
    let options = BuildOptions::new().with_bindings(bindings().with("test.watched", move |_| {
        Ok(Arc::new(WatchedCpu {
            refuses,
            ..WatchedCpu::default()
        }))
    }));
    match build("w.machine", &source, &classes, &options) {
        Ok(m) => m,
        Err(e) => panic!("{e}"),
    }
}

/// Watch stores to `range` on the device at `path`, stopping on `at`.
fn watch_stores(
    machine: &mut Machine,
    path: &str,
    range: ::core::ops::Range<u64>,
    at: &[u64],
) -> Arc<StopOn> {
    let observer = Arc::new(StopOn {
        at: at.to_vec(),
        ..StopOn::default()
    });
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, range);
    let index = machine.device_index(path).expect("the device");
    assert!(machine.attach_access_watch(index, Some(AccessWatch::new(set, observer.clone()))));
    observer
}

fn instructions(machine: &Machine, path: &str) -> u64 {
    let entry = machine.device(path).expect("the device");
    machine.clocks().ticks(entry.domain().unwrap()).unwrap()
}

fn the_stop(device: usize, pc: u64) -> AccessStop {
    AccessStop {
        device,
        exit: Exit::new(ExitReason::WATCH, pc, 1)
            .with_detail(1)
            .with_access(pc, Access::Write),
    }
}

#[test]
fn a_device_that_is_not_a_watchable_core_refuses_a_watch_and_stops_for_nothing() {
    let mut machine = toy();
    let cpu = machine.device_index("cpu").unwrap();
    let device = Arc::clone(machine.devices()[cpu].device());
    assert_eq!(device.access_watch_kinds(), AccessKinds::NONE);
    assert_eq!(device.take_access_stop(), None);
    let observer: Arc<dyn AccessObserver> = Arc::new(StopOn::default());
    let armed = AccessWatch::everything(AccessKinds::STORE, observer.clone());
    assert!(!device.attach_access_watch(Some(armed.clone())));
    assert!(!machine.attach_access_watch(cpu, Some(armed.clone())));
    // Detaching and an empty set are always accepted: they watch nothing.
    assert!(machine.attach_access_watch(cpu, None));
    assert!(machine.attach_access_watch(cpu, Some(armed.with_set(WatchSet::new()))));
    // An index that names no device is refused, not a panic.
    assert!(!machine.attach_access_watch(usize::MAX, Some(armed)));
    assert!(!machine.attach_access_watch(usize::MAX, None));

    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.now(), a_millisecond());
    assert!(machine.take_access_stops().is_empty());
}

#[test]
fn a_stop_an_observer_asks_for_ends_the_run_at_that_instruction() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let observer = watch_stores(&mut machine, "a", 90..110, &[100]);

    // Two milliseconds asked for; the store to 100 is the 101st instruction.
    machine
        .run_for(a_millisecond().saturating_add(a_millisecond()))
        .expect("runs");
    assert_eq!(machine.take_access_stops(), [the_stop(a, 100)]);
    assert_eq!(instructions(&machine, "a"), 101);
    let domain = machine.device("a").unwrap().domain().unwrap();
    assert_eq!(
        machine.now(),
        machine.clocks().global_time_of_tick(domain, 101).unwrap(),
        "the round closed on the instruction boundary"
    );
    // `b` had its turn after `a`, and ran to that instant and no further.
    assert_eq!(instructions(&machine, "b"), 101);
    // The observer saw the armed range up to the stop, and nothing else.
    let seen: Vec<u64> = observer
        .seen
        .lock()
        .iter()
        .map(MemAccess::address)
        .collect();
    assert_eq!(seen, (90..=100).collect::<Vec<_>>());

    // Taken once; and resuming carries on from the next instruction with
    // nothing pending, to exactly where an unwatched machine gets to.
    assert!(machine.take_access_stops().is_empty());
    machine.run_until(a_millisecond()).expect("resumes");
    assert_eq!(machine.now(), a_millisecond());
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(instructions(&machine, "a"), 250);
    assert_eq!(instructions(&machine, "b"), 250);
    assert_eq!(observer.seen.lock().len(), 20);
}

#[test]
fn a_core_that_already_took_its_turn_stands_at_the_planned_end_of_the_round() {
    let mut machine = watched("");
    let b = machine.device_index("b").unwrap();
    let _observer = watch_stores(&mut machine, "b", 100..101, &[100]);
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.take_access_stops(), [the_stop(b, 100)]);
    // `b` is on its instruction and so is virtual time; `a` ran first and
    // is where the round was going to end.
    assert_eq!(instructions(&machine, "b"), 101);
    let domain = machine.device("b").unwrap().domain().unwrap();
    assert_eq!(
        machine.now(),
        machine.clocks().global_time_of_tick(domain, 101).unwrap()
    );
    // Nothing is lost or run twice: the millisecond ends where it always did.
    machine.run_until(a_millisecond()).expect("resumes");
    assert_eq!(machine.now(), a_millisecond());
    assert_eq!(instructions(&machine, "a"), 250);
    assert_eq!(instructions(&machine, "b"), 250);
}

#[test]
fn two_cores_that_stop_in_one_round_are_both_reported_in_device_order() {
    let mut machine = watched("");
    let (a, b) = (
        machine.device_index("a").unwrap(),
        machine.device_index("b").unwrap(),
    );
    let _first = watch_stores(&mut machine, "a", 0..300, &[100]);
    let _second = watch_stores(&mut machine, "b", 0..300, &[40]);
    machine.run_for(a_millisecond()).expect("runs");
    // `a` closed the round at its 101st instruction; `b`, running up to
    // there, stopped at its 41st.
    assert_eq!(
        machine.take_access_stops(),
        [the_stop(a, 100), the_stop(b, 40)]
    );
    assert_eq!(instructions(&machine, "a"), 101);
    assert_eq!(instructions(&machine, "b"), 41);
    machine.run_until(a_millisecond()).expect("resumes");
    assert_eq!(instructions(&machine, "a"), 250);
    assert_eq!(instructions(&machine, "b"), 250);
}

#[test]
fn every_stop_is_its_own_return_and_run_quantum_reports_them_too() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let _observer = watch_stores(&mut machine, "a", 0..1000, &[10, 11, 300]);
    let mut stops = Vec::new();
    let mut calls = 0;
    while machine.now() < a_millisecond() {
        machine.run_until(a_millisecond()).expect("runs");
        stops.extend(machine.take_access_stops());
        calls += 1;
    }
    assert_eq!(stops, [the_stop(a, 10), the_stop(a, 11)]);
    assert_eq!(calls, 3, "two stops, then the rest of the millisecond");
    // The same through `run_quantum`, which returns every round anyway.
    machine.run_quantum().expect("runs");
    assert_eq!(machine.take_access_stops(), [the_stop(a, 300)]);
    assert_eq!(instructions(&machine, "a"), 301);
}

#[test]
fn stepping_a_tick_at_a_time_stops_every_core_on_the_instruction() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let _observer = watch_stores(&mut machine, "a", 100..101, &[100]);
    let domain = machine.device("a").unwrap().domain().unwrap();
    let mut steps = 0u64;
    let stops = loop {
        // The next tick of the cores' clock, as a debugger asks for it.
        let next = machine
            .clocks()
            .global_time_of_tick(domain, instructions(&machine, "a") + 1)
            .unwrap();
        machine.step_until(next).expect("steps");
        steps += 1;
        let stops = machine.take_access_stops();
        if !stops.is_empty() {
            break stops;
        }
    };
    assert_eq!(stops, [the_stop(a, 100)]);
    assert_eq!(steps, 101, "one instruction a step");
    assert_eq!(instructions(&machine, "a"), 101);
    assert_eq!(instructions(&machine, "b"), 101);
}

#[test]
fn a_watch_survives_a_reset_and_a_restore_and_detaching_ends_it() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let observer = watch_stores(&mut machine, "a", 100..101, &[100]);
    let saved = machine.save().expect("saves");

    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.take_access_stops(), [the_stop(a, 100)]);

    // Configuration, not guest state: still attached after a reset…
    machine.reset(ResetKind::Cold);
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.take_access_stops(), [the_stop(a, 100)]);
    // …and after a snapshot taken before any of it is loaded back.
    machine.load(&saved).expect("loads");
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.take_access_stops(), [the_stop(a, 100)]);
    assert_eq!(observer.seen.lock().len(), 3);

    // Detached, the machine runs as if it had never been watched, and a
    // stop the core was still holding is discarded with the watch.
    let device = Arc::clone(machine.devices()[a].device());
    machine.reset(ResetKind::Cold);
    let _ = device.run(Budget::of(200));
    assert!(machine.attach_access_watch(a, None));
    assert_eq!(device.take_access_stop(), None);
    let before = machine.now();
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.now(), before.saturating_add(a_millisecond()));
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(observer.seen.lock().len(), 4);
}

#[test]
fn a_watch_attached_behind_the_machines_back_stops_the_core_and_not_the_run() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let device = Arc::clone(machine.devices()[a].device());
    let observer: Arc<dyn AccessObserver> = Arc::new(StopOn {
        at: alloc::vec![100],
        ..StopOn::default()
    });
    assert!(
        device.attach_access_watch(Some(AccessWatch::everything(AccessKinds::STORE, observer)))
    );
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.now(), a_millisecond());
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(device.take_access_stop(), Some(the_stop(a, 100).exit));
    assert_eq!(instructions(&machine, "a"), 250);
}

#[test]
fn a_stop_in_a_parallel_round_holds_the_core_and_lets_the_round_run_out() {
    let mut machine = watched("threading parallel");
    let a = machine.device_index("a").unwrap();
    let _observer = watch_stores(&mut machine, "a", 100..101, &[100]);
    machine.run_for(a_millisecond()).expect("runs");
    // The core is on its instruction; nothing could end the round there, so
    // the machine is at the round's planned end and still returns the stop.
    assert_eq!(machine.take_access_stops(), [the_stop(a, 100)]);
    assert_eq!(machine.now(), a_millisecond());
    assert_eq!(instructions(&machine, "a"), 101);
    assert_eq!(instructions(&machine, "b"), 250);
    // What it did not execute is made up by the round it is next run in.
    machine.run_quantum().expect("resumes");
    assert_eq!(instructions(&machine, "a"), 500);
    assert_eq!(instructions(&machine, "b"), 500);
}

// -----------------------------------------------------------------
// stopping before the access (`exec::observe`, "Stopping before an access")
// -----------------------------------------------------------------

/// Arm the before-set of the device at `path` over `range`, refusing the
/// stores to `at`; and the set over `seen`, stopping on nothing.
fn refuse_stores(
    machine: &mut Machine,
    path: &str,
    range: ::core::ops::Range<u64>,
    seen: ::core::ops::Range<u64>,
    at: &[u64],
) -> Arc<Refuser> {
    let observer = Arc::new(Refuser(StopOn {
        at: at.to_vec(),
        ..StopOn::default()
    }));
    let (mut set, mut before) = (WatchSet::new(), WatchSet::new());
    set.watch(AccessKinds::STORE, seen);
    before.watch(AccessKinds::STORE, range);
    let index = machine.device_index(path).expect("the device");
    let watch = AccessWatch::new(set, observer.clone()).with_before_set(before);
    assert!(machine.attach_access_watch(index, Some(watch)));
    observer
}

/// Refuses in `before` what [`StopOn`] lists and stops on nothing after
/// the fact, so one observer can be armed with both sets.
#[derive(Debug)]
struct Refuser(StopOn);

impl AccessObserver for Refuser {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.0.seen.lock().push(*access);
        Verdict::Continue
    }
    fn before(&self, access: &PendingAccess) -> Verdict {
        self.0.before(access)
    }
}

impl Refuser {
    fn offered(&self) -> Vec<u64> {
        let offered = self.0.offered.lock();
        offered.iter().map(PendingAccess::address).collect()
    }
    fn seen(&self) -> Vec<u64> {
        self.0.seen.lock().iter().map(MemAccess::address).collect()
    }
}

fn the_refusal(device: usize, pc: u64) -> AccessStop {
    AccessStop {
        device,
        exit: Exit::new(ExitReason::WATCH_BEFORE, pc, 1)
            .with_detail(1)
            .with_access(pc, Access::Write),
    }
}

fn tick_of(machine: &Machine, path: &str, tick: u64) -> crate::clock::GlobalTime {
    let domain = machine.device(path).unwrap().domain().unwrap();
    machine.clocks().global_time_of_tick(domain, tick).unwrap()
}

#[test]
fn a_refused_access_ends_the_run_on_the_boundary_before_the_instruction() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    assert_eq!(
        machine.devices()[a].device().access_refuse_kinds(),
        AccessKinds::STORE
    );
    let observer = refuse_stores(&mut machine, "a", 90..110, 0..1000, &[100]);

    machine
        .run_for(a_millisecond().saturating_add(a_millisecond()))
        .expect("runs");
    let stops = machine.take_access_stops();
    assert_eq!(stops, [the_refusal(a, 100)]);
    assert!(stops[0].is_before());
    // A hundred instructions retired, and the hundred-and-first — the one
    // at 100 — not: the store was offered and never made.
    assert_eq!(instructions(&machine, "a"), 100);
    assert_eq!(machine.now(), tick_of(&machine, "a", 100));
    assert_eq!(instructions(&machine, "b"), 100);
    assert_eq!(observer.offered(), (90..=100).collect::<Vec<_>>());
    assert_eq!(observer.seen(), (0..100).collect::<Vec<_>>());

    // Resumed as it stands, it is refused again having executed nothing:
    // a return, each time, and not a stall.
    for _ in 0..3 {
        machine.run_until(a_millisecond()).expect("returns");
        assert_eq!(machine.take_access_stops(), [the_refusal(a, 100)]);
        assert_eq!(instructions(&machine, "a"), 100);
        assert_eq!(machine.now(), tick_of(&machine, "a", 100));
    }
    assert_eq!(observer.offered().len(), 11 + 3);

    // With a pass, that one instruction goes through — reported after the
    // fact, since the set covers it too — and the ones after it are
    // offered again without the watch having been touched.
    assert!(machine.pass_access_stop(a, true));
    machine.run_until(a_millisecond()).expect("resumes");
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(machine.now(), a_millisecond());
    assert_eq!(instructions(&machine, "a"), 250);
    assert_eq!(instructions(&machine, "b"), 250);
    assert_eq!(observer.seen(), (0..250).collect::<Vec<_>>());
    let offered = observer.offered();
    assert_eq!(offered[14..], (101..110).collect::<Vec<_>>()[..]);
}

#[test]
fn report_pass_step_retires_exactly_the_refused_instruction() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let _observer = refuse_stores(&mut machine, "a", 0..1000, 0..0, &[100, 101, 103]);
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 100)]);

    // A debugger's `stepi` off the watchpoint: pass, one tick.
    assert!(machine.pass_access_stop(a, true));
    let next = tick_of(&machine, "a", 101);
    machine.step_until(next).expect("steps");
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(instructions(&machine, "a"), 101);
    assert_eq!(instructions(&machine, "b"), 101);

    // The pass was for that instruction and no other: the very next one is
    // refused, on a step...
    let next = tick_of(&machine, "a", 102);
    machine.step_until(next).expect("steps");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 101)]);
    assert_eq!(instructions(&machine, "a"), 101);
    // ...and a continue off it runs to the one after.
    assert!(machine.pass_access_stop(a, true));
    machine.run_until(a_millisecond()).expect("continues");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 103)]);
    assert_eq!(instructions(&machine, "a"), 103);

    // A pass can be taken back, and then nothing got through.
    assert!(machine.pass_access_stop(a, true));
    assert!(machine.pass_access_stop(a, false));
    machine.run_until(a_millisecond()).expect("returns");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 103)]);
    assert_eq!(instructions(&machine, "a"), 103);
}

#[test]
fn the_instruction_a_run_starts_on_can_be_refused_with_nothing_executed() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let _observer = refuse_stores(&mut machine, "a", 0..1, 0..0, &[0]);
    machine.run_for(a_millisecond()).expect("returns");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 0)]);
    assert_eq!(machine.now(), crate::clock::GlobalTime::ZERO);
    assert_eq!(instructions(&machine, "a"), 0);
    assert_eq!(instructions(&machine, "b"), 0);
    assert!(machine.pass_access_stop(a, true));
    machine.run_until(a_millisecond()).expect("resumes");
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(instructions(&machine, "a"), 250);
}

/// The stop is where the guest is, not where a call ended: whole, in
/// tenths of a millisecond, and a tick at a time.
#[test]
fn a_refusal_lands_on_the_same_instruction_however_the_run_is_cut() {
    let refused = |drive: &dyn Fn(&mut Machine)| {
        let mut machine = watched("");
        let _observer = refuse_stores(&mut machine, "b", 0..1000, 0..0, &[137]);
        let mut stops = Vec::new();
        while stops.is_empty() {
            drive(&mut machine);
            stops = machine.take_access_stops();
        }
        // The core that stopped is on its instruction, and the machine has
        // been run to that instant and no further.
        assert_eq!(instructions(&machine, "b"), 137);
        assert_eq!(machine.scheduler().reached(), tick_of(&machine, "b", 137));
        (stops, instructions(&machine, "a"))
    };
    let whole = refused(&|machine| machine.run_for(a_millisecond()).expect("runs"));
    let b = whole.0[0].device;
    assert_eq!(whole.0, [the_refusal(b, 137)]);
    // `a` takes its turn first, and had run the round out.
    assert_eq!(whole.1, 250);

    let slice = crate::clock::GlobalTime::from_nanos(100_000);
    let sliced = refused(&|machine| machine.run_for(slice).expect("runs"));
    assert_eq!(sliced, whole);

    // A tick at a time the round is one instruction long, and it closes
    // where it began. `b` had the first turn of that round, so nothing
    // executed in it at all and `a` stands on the same instant.
    let stepped = refused(&|machine| {
        let next = tick_of(machine, "b", instructions(machine, "b") + 1);
        machine.step_until(next).expect("steps");
    });
    assert_eq!(stepped.0, whole.0);
    assert_eq!(stepped.1, 137);
}

#[test]
fn one_core_stops_before_and_the_other_after_and_each_stop_says_which() {
    let mut machine = watched("");
    let (a, b) = (
        machine.device_index("a").unwrap(),
        machine.device_index("b").unwrap(),
    );
    let _before = refuse_stores(&mut machine, "a", 0..300, 0..0, &[100]);
    let _after = watch_stores(&mut machine, "b", 0..300, &[40]);
    machine.run_for(a_millisecond()).expect("runs");
    let stops = machine.take_access_stops();
    assert_eq!(stops, [the_refusal(a, 100), the_stop(b, 40)]);
    assert_eq!(
        stops.iter().map(AccessStop::is_before).collect::<Vec<_>>(),
        [true, false]
    );
    // `a` is on its instruction, `b` past its own.
    assert_eq!(instructions(&machine, "a"), 100);
    assert_eq!(instructions(&machine, "b"), 41);
}

#[test]
fn a_core_that_cannot_refuse_is_never_handed_a_before_set() {
    // Cores written before the before-set existed: they would accept the
    // watch — its set is empty — and never stop for it.
    let mut machine = watched_cores("", false);
    let a = machine.device_index("a").unwrap();
    let device = Arc::clone(machine.devices()[a].device());
    assert_eq!(device.access_watch_kinds(), AccessKinds::STORE);
    assert_eq!(device.access_refuse_kinds(), AccessKinds::NONE);
    let observer: Arc<dyn AccessObserver> = Arc::new(StopOn::default());
    let before = AccessWatch::new(WatchSet::new(), observer.clone())
        .with_before_set(WatchSet::everything(AccessKinds::STORE));
    assert!(!before.is_empty());
    assert!(
        device.attach_access_watch(Some(before.clone())),
        "it cannot know"
    );
    // The machine asks first, refuses, and leaves the core watching nothing.
    assert!(!machine.attach_access_watch(a, Some(before.clone())));
    assert!(!machine.pass_access_stop(a, true));
    assert!(machine.pass_access_stop(a, false));
    assert!(!machine.pass_access_stop(usize::MAX, true));
    assert!(!machine.pass_access_stop(usize::MAX, false));
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.now(), a_millisecond());
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(device.take_access_stop(), None);

    // What it can do, it still does: the same watch after the fact.
    let _after = watch_stores(&mut machine, "a", 0..1000, &[300]);
    let ms = crate::clock::GlobalTime::from_nanos;
    machine.run_until(ms(2_000_000)).expect("runs");
    let stops = machine.take_access_stops();
    assert_eq!(stops, [the_stop(a, 300)]);
    assert!(!stops[0].is_before());
    // A refused before-set takes the watch that was there with it.
    assert!(!machine.attach_access_watch(a, Some(before)));
    machine.run_until(ms(3_000_000)).expect("runs");
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(instructions(&machine, "a"), 750);
}

#[test]
fn a_pass_does_not_outlive_a_reset_or_a_restore() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let _observer = refuse_stores(&mut machine, "a", 0..1000, 0..0, &[0]);
    let saved = machine.save().expect("saves");
    assert!(machine.pass_access_stop(a, true));
    machine.reset(ResetKind::Cold);
    machine.run_for(a_millisecond()).expect("returns");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 0)]);
    assert!(machine.pass_access_stop(a, true));
    machine.load(&saved).expect("loads");
    machine.run_for(a_millisecond()).expect("returns");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 0)]);
    assert_eq!(instructions(&machine, "a"), 0);
}

#[test]
fn a_refusal_in_a_parallel_round_holds_the_core_on_its_instruction() {
    let mut machine = watched("threading parallel");
    let a = machine.device_index("a").unwrap();
    let _observer = refuse_stores(&mut machine, "a", 0..1000, 0..0, &[100]);
    machine.run_for(a_millisecond()).expect("runs");
    assert_eq!(machine.take_access_stops(), [the_refusal(a, 100)]);
    // The core is on the instruction; the round could not end there.
    assert_eq!(machine.now(), a_millisecond());
    assert_eq!(instructions(&machine, "a"), 100);
    assert_eq!(instructions(&machine, "b"), 250);
    assert!(machine.pass_access_stop(a, true));
    machine.run_quantum().expect("resumes");
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(instructions(&machine, "a"), 500);
    assert_eq!(instructions(&machine, "b"), 500);
}

// -----------------------------------------------------------------
// settling a machine a run left behind its clock (`Machine::settle`)
// -----------------------------------------------------------------

fn four_tenths() -> crate::clock::GlobalTime {
    crate::clock::GlobalTime::from_nanos(400_000)
}

fn settles_what_a_declined_round_deferred(threading: &str) {
    let mut machine = watched(threading);
    assert_eq!(machine.deferred(), crate::clock::GlobalTime::ZERO);
    assert!(!machine.settle().expect("nothing to do"));

    // Four tenths of a one-millisecond round: declined. The clock moved
    // and no processor did.
    machine.run_until(four_tenths()).expect("runs");
    assert_eq!(machine.now(), four_tenths());
    assert_eq!(instructions(&machine, "a"), 0);
    assert_eq!(machine.deferred(), four_tenths());

    // Settled: every processor is where the clock says, the clock where
    // it was.
    assert!(machine.settle().expect("settles"));
    assert_eq!(machine.now(), four_tenths());
    assert_eq!(machine.deferred(), crate::clock::GlobalTime::ZERO);
    assert_eq!(instructions(&machine, "a"), 100);
    assert_eq!(instructions(&machine, "b"), 100);
    // Idempotent, and it says so.
    let hash = machine.nondeterministic_state_hash().expect("hashes");
    assert!(!machine.settle().expect("nothing to do"));
    assert_eq!(machine.nondeterministic_state_hash().expect("hashes"), hash);

    // The point of it: the step that follows is one instruction.
    let next = tick_of(&machine, "a", 101);
    machine.step_until(next).expect("steps");
    assert_eq!(instructions(&machine, "a"), 101);
    assert_eq!(instructions(&machine, "b"), 101);

    // And nothing is lost or run twice by having settled.
    machine.run_until(a_millisecond()).expect("resumes");
    assert_eq!(machine.now(), a_millisecond());
    assert_eq!(machine.deferred(), crate::clock::GlobalTime::ZERO);
    assert_eq!(instructions(&machine, "a"), 250);
    assert_eq!(instructions(&machine, "b"), 250);
}

#[test]
fn settling_runs_the_deferred_fragment_and_moves_no_clock() {
    settles_what_a_declined_round_deferred("");
}

#[test]
fn settling_does_the_same_under_parallel_threading() {
    settles_what_a_declined_round_deferred("threading parallel");
}

/// What `settle` is for, shown by leaving it out.
#[test]
fn unsettled_a_single_step_runs_everything_that_was_deferred() {
    for threading in ["", "threading parallel"] {
        let mut machine = watched(threading);
        machine.run_until(four_tenths()).expect("runs");
        let next = tick_of(&machine, "a", 101);
        machine.step_until(next).expect("steps");
        assert_eq!(
            instructions(&machine, "a"),
            101,
            "a hundred and one for one step"
        );
    }
}

#[test]
fn a_run_that_ends_on_a_round_boundary_defers_nothing() {
    let mut machine = watched("");
    machine.run_until(a_millisecond()).expect("runs");
    assert_eq!(machine.deferred(), crate::clock::GlobalTime::ZERO);
    assert!(!machine.settle().expect("nothing to do"));
    // Past a boundary and into the next round: only the tail is deferred.
    let later = tick_of(&machine, "a", 350);
    machine.run_until(later).expect("runs");
    assert_eq!(machine.deferred(), later.saturating_sub(a_millisecond()));
    assert_eq!(instructions(&machine, "a"), 250);
    assert!(machine.settle().expect("settles"));
    assert_eq!(instructions(&machine, "a"), 350);
    assert_eq!(instructions(&machine, "b"), 350);
}

#[test]
fn a_watch_that_stops_a_core_inside_the_fragment_ends_the_settle_there() {
    let mut machine = watched("");
    let a = machine.device_index("a").unwrap();
    let _observer = watch_stores(&mut machine, "a", 0..1000, &[50]);
    machine.run_until(four_tenths()).expect("runs");
    assert!(machine.take_access_stops().is_empty());

    assert!(machine.settle().expect("settles as far as the stop"));
    assert_eq!(machine.take_access_stops(), [the_stop(a, 50)]);
    assert_eq!(machine.now(), four_tenths());
    assert_eq!(instructions(&machine, "a"), 51);
    assert_eq!(instructions(&machine, "b"), 51);
    assert_eq!(
        machine.deferred(),
        four_tenths().saturating_sub(tick_of(&machine, "a", 51))
    );

    // Asked again, it carries on to the clock.
    assert!(machine.settle().expect("settles"));
    assert!(machine.take_access_stops().is_empty());
    assert_eq!(machine.deferred(), crate::clock::GlobalTime::ZERO);
    assert_eq!(instructions(&machine, "a"), 100);
    assert_eq!(instructions(&machine, "b"), 100);
}

/// On a board with lazily-advanced devices, events and a wire between
/// them: settling leaves the clock alone, levels the machine with it, and
/// costs no tick of any domain by the time the run is over.
#[test]
fn settling_a_board_with_devices_and_events_loses_no_time() {
    let at = crate::clock::GlobalTime::from_nanos;
    let ticks = |machine: &Machine| {
        let clocks = machine.clocks();
        let domains = machine.devices().iter().filter_map(DeviceEntry::domain);
        domains
            .map(|domain| clocks.ticks(domain).unwrap())
            .collect::<Vec<_>>()
    };
    let mut plain = toy_with_a_millisecond_quantum();
    plain.run_until(at(3_000_000)).expect("runs");

    let mut settled = toy_with_a_millisecond_quantum();
    for deadline in [at(400_000), at(1_700_000), at(2_050_000)] {
        settled.run_until(deadline).expect("runs");
        assert_ne!(settled.deferred(), crate::clock::GlobalTime::ZERO);
        assert!(settled.settle().expect("settles"));
        assert_eq!(settled.now(), deadline);
        assert_eq!(settled.deferred(), crate::clock::GlobalTime::ZERO);
        assert!(!settled.settle().expect("nothing left"));
    }
    settled.run_until(at(3_000_000)).expect("runs");
    assert_eq!(settled.now(), plain.now());
    assert_eq!(settled.deferred(), crate::clock::GlobalTime::ZERO);
    assert_eq!(ticks(&settled), ticks(&plain));
}

/// A recording can fork in the middle of a keyframe interval. The
/// history before the fork must be played back, then remain available
/// for another rewind. Only events in the replaced future disappear.
#[test]
fn a_recording_replays_input_between_the_keyframe_and_the_fork() {
    let mut machine = toy_with_a_millisecond_quantum();
    let (recorder, channel) = attach_keys(&mut machine, Recorder::recording());
    let ms = a_millisecond();
    let mut timeline =
        crate::machine::Timeline::new(Arc::clone(&recorder), GlobalTime::from_nanos(10_000_000));
    timeline.run_for(&mut machine, ms).unwrap();
    recorder.post(&channel, &[0x42]).unwrap();
    recorder.post(&channel, &[0x43]).unwrap();
    let target = GlobalTime::from_nanos(2_000_000);
    timeline.run_until(&mut machine, target).unwrap();
    assert_eq!(machine.scheduler().frontier(), target);
    let saved = machine.save().unwrap();
    let prefix = recorder.log();

    // The input stamped exactly at the target belongs to its next round.
    recorder.post(&channel, &[0x44]).unwrap();
    timeline.run_for(&mut machine, ms).unwrap();
    assert_eq!(peek(&machine, 0x0044), 0x44);
    assert_eq!(timeline.keyframes(), 1);
    for replacement in [0x55, 0x66] {
        recorder.post(&channel, &[0xff]).unwrap(); // queued, never delivered
        assert_eq!(timeline.rewind_to(&mut machine, target).unwrap(), target);
        assert_eq!(peek(&machine, 0x0044), 0x43);
        assert_eq!(machine.save().unwrap(), saved);
        assert_eq!(recorder.log(), prefix);
        recorder.post(&channel, &[replacement]).unwrap();
        timeline.run_for(&mut machine, ms).unwrap();
        assert_eq!(peek(&machine, 0x0044), u64::from(replacement));
        assert_eq!(recorder.log().len(), 3);
        assert_eq!(recorder.log().events()[2].at, target);
    }

    let mut replay = toy_with_a_millisecond_quantum();
    let (replaying, _) = attach_keys(&mut replay, Recorder::replaying(recorder.log()));
    let mut branch = crate::machine::Timeline::with_default_cadence(Arc::clone(&replaying));
    branch.run_until(&mut replay, machine.now()).unwrap();
    assert_eq!(machine.state_hash().unwrap(), replay.state_hash().unwrap());
    branch.rewind_to(&mut replay, target).unwrap();
    assert_eq!(replay.save().unwrap(), saved);
    assert_eq!(replaying.log().len(), 3, "replay keeps the future");
}

/// Several run calls can stop before the same round. Each press is
/// stamped at the same guest frontier but only one was present at 1.4 ms.
#[test]
fn a_recording_can_branch_between_posts_on_one_frontier() {
    let us = |n: u64| GlobalTime::from_nanos(n * 1_000);
    for intermediate in [false, true] {
        let mut machine = toy_with_a_millisecond_quantum();
        let (recorder, channel) = attach_keys(&mut machine, Recorder::recording());
        let mut timeline = crate::machine::Timeline::new(Arc::clone(&recorder), us(10_000));
        timeline.run_until(&mut machine, us(1200)).unwrap();
        recorder.post(&channel, &[1]).unwrap();
        timeline.run_until(&mut machine, us(1400)).unwrap();
        let first = machine.save().unwrap();
        if intermediate {
            timeline.snapshot(&machine).unwrap();
        }
        recorder.post(&channel, &[2]).unwrap();
        timeline.run_until(&mut machine, us(1600)).unwrap();
        let second = machine.save().unwrap();
        recorder.post(&channel, &[3]).unwrap();
        timeline.run_until(&mut machine, us(3000)).unwrap();
        assert!(recorder.log().events().iter().all(|e| e.at == us(1000)));

        timeline.rewind_to(&mut machine, us(1600)).unwrap();
        assert_eq!(peek(&machine, 0x0044), 2);
        assert_eq!(recorder.log().len(), 2);
        assert_eq!(machine.save().unwrap(), second);
        timeline.rewind_to(&mut machine, us(1400)).unwrap();
        assert_eq!(peek(&machine, 0x0044), 1);
        assert_eq!(recorder.log().len(), 1);
        assert_eq!(machine.save().unwrap(), first);
    }
}

#[test]
fn loading_a_declined_round_drops_later_posts_at_its_frontier() {
    let mut machine = toy_with_a_millisecond_quantum();
    let (recorder, channel) = attach_keys(&mut machine, Recorder::recording());
    for byte in 1..=2 {
        recorder.post(&channel, &[byte]).unwrap();
        run_to(
            &mut machine,
            GlobalTime::from_nanos(200_000 * u64::from(byte)),
        );
    }
    let saved = machine.save().unwrap();
    let kept = recorder.log();
    recorder.post(&channel, &[3]).unwrap();
    run_to(&mut machine, a_millisecond());
    assert_eq!(recorder.log().len(), 3);
    machine.load(&saved).unwrap();
    assert_eq!(recorder.log(), kept);
    assert_eq!(peek(&machine, 0x0044), 2);
}

#[test]
fn an_extra_oscillator_rejects_a_snapshot_before_loading_ram() {
    let mut source = toy();
    source.run_for(a_millisecond()).unwrap();
    let mut target = build(
        "toy.machine",
        &TOY.replace("osc master", "osc spare = 1 Hz\n  osc master"),
        &registry(),
        &BuildOptions::new().with_bindings(bindings()),
    )
    .unwrap();
    let original = target.save().unwrap();
    let error = target.load(&source.save().unwrap()).unwrap_err();
    assert!(error.to_string().contains("oscillators"), "{error}");
    assert!(
        target.save().unwrap() == original,
        "rejected snapshot changed the machine"
    );
}

/// Keep valid framing so the error reaches the scheduler, wire decoder,
/// or device lookup. Each failure used to leave the earlier devices loaded.
#[test]
fn bad_machine_chunks_leave_devices_clocks_and_wires_alone() {
    use crate::machine::machine::{CLOCK_PATH, SCHED_PATH, WIRE_PATH};
    use crate::state::StateWriter;
    let mut source = toy();
    source.schedule_after_ticks("timer", 10, 7).unwrap();
    source.run_for(a_millisecond()).unwrap();
    let bytes = source.save().unwrap();
    let reader = StateReader::new(&bytes).unwrap();
    for bad in [SCHED_PATH, WIRE_PATH, CLOCK_PATH, "timer"] {
        let mut writer = StateWriter::new(source.shape().clone());
        for c in reader.chunks() {
            if bad == c.path && bad == "timer" {
                continue;
            }
            let mut out = writer.chunk(c.path, c.class, c.version).unwrap();
            let loaded = reader
                .load(c.path, c.class, c.version, &Migrations::new())
                .unwrap();
            let mut data = loaded.data().to_vec();
            if bad == c.path {
                if bad == SCHED_PATH {
                    data[24..32].copy_from_slice(&42u64.to_le_bytes()); // invalid cursor
                } else {
                    data.pop(); // short list
                }
            }
            out.write_all(&data).unwrap();
        }
        let mut target = toy();
        let before = target.save().unwrap();
        target.load(&writer.to_vec().unwrap()).expect_err(bad);
        assert!(
            target.save().unwrap() == before,
            "changed state on rejecting {bad}"
        );
    }
}

#[test]
fn an_external_snapshot_starts_a_new_history_only_on_success() {
    let mut machine = toy_with_a_millisecond_quantum();
    let (recorder, _) = attach_keys(&mut machine, Recorder::recording());
    let mut timeline = crate::machine::Timeline::new(recorder, a_millisecond());
    let at = GlobalTime::from_nanos(2_000_000);
    let later = GlobalTime::from_nanos(5_000_000);
    timeline.run_until(&mut machine, at).unwrap();
    let bytes = machine.save().unwrap();
    timeline.run_until(&mut machine, later).unwrap();
    let instants = timeline.instants();
    assert!(instants.len() > 2);
    timeline
        .load_snapshot(&mut machine, alloc::vec![0; 9])
        .unwrap_err();
    assert_eq!(timeline.instants(), instants);
    assert_eq!(machine.now(), later);

    timeline.load_snapshot(&mut machine, bytes.clone()).unwrap();
    assert_eq!(timeline.instants(), [at]);
    assert_eq!(timeline.bytes_held(), bytes.len());
    assert!(timeline.rewind_to(&mut machine, GlobalTime::ZERO).is_err());
    timeline.run_until(&mut machine, later).unwrap();
    assert!(timeline.keyframes() > 1);
    timeline.rewind_to(&mut machine, at).unwrap();
    assert_eq!(machine.save().unwrap(), bytes);
}

/// A valid container and matching topology can still carry a bad device
/// payload. The timer loads after RAM and the CPU. Recover those devices
/// without treating recovery as a fork that discards queued host input.
#[test]
fn a_late_device_load_error_preserves_the_live_timeline_and_queued_input() {
    use crate::state::StateWriter;
    let mut machine = toy_with_a_millisecond_quantum();
    let (recorder, channel) = attach_keys(&mut machine, Recorder::recording());
    let ms = a_millisecond();
    let mut timeline = crate::machine::Timeline::new(Arc::clone(&recorder), ms);
    let initial = machine.save().unwrap();
    let reader = StateReader::new(&initial).unwrap();
    let mut broken = StateWriter::new(machine.shape().clone());
    for c in reader.chunks() {
        let chunk = reader
            .load(c.path, c.class, c.version, &Migrations::new())
            .unwrap();
        let data = chunk.data();
        let payload = if c.path == "timer" { &data[..1] } else { data };
        broken
            .chunk(c.path, c.class, c.version)
            .unwrap()
            .write_all(payload)
            .unwrap();
    }
    timeline.run_for(&mut machine, ms).unwrap();
    recorder.post(&channel, &[0x43]).unwrap();
    timeline.run_for(&mut machine, ms).unwrap();
    assert_eq!(peek(&machine, 0x44), 0x43);
    let before = machine.save().unwrap();
    let instants = timeline.instants();
    let log = recorder.log();
    recorder.post(&channel, &[0x55]).unwrap();
    timeline
        .load_snapshot(&mut machine, broken.to_vec().unwrap())
        .unwrap_err();
    assert!(
        before == machine.save().unwrap(),
        "device state changed on error"
    );
    assert_eq!(timeline.instants(), instants);
    assert_eq!(recorder.log(), log);
    timeline.run_for(&mut machine, ms).unwrap();
    assert_eq!(peek(&machine, 0x44), 0x55, "pending input lost");
    assert_eq!(recorder.log().len(), 2);
}
