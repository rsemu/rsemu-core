//! The device trait, its lifecycle, and the re-entrancy contract.
//!
//! A device is anything a machine is built from: RAM, a CPU, an interrupt
//! controller, a whole chipset. `ROADMAP.md` §4.4 fixes the shape; this module
//! is where the pieces built separately — [`space`](crate::space),
//! [`wire`](crate::wire), [`clock`](crate::clock),
//! [`props`](crate::props), [`state`](crate::state) — meet.
//!
//! # Two-phase construction
//!
//! `DeviceClass::construct` validates properties and allocates. [`Device::realize`]
//! performs every outward action: mapping regions, connecting wires, attaching
//! to buses. **Nothing observable happens before realize**, which is what lets a
//! resolver build the whole graph and then fail cleanly without having half-wired
//! a machine.
//!
//! # The re-entrancy contract
//!
//! Device methods take `&self`, so state lives behind interior mutability. The
//! naive rule — "never hold a lock across a call into another device" — is
//! unimplementable: an MMIO write to a DMA controller's GO register *must* issue
//! reads while the handler runs, and a PCI config write that moves a BAR remaps
//! memory from inside the device's own write path. Forbidding that forbids the
//! NES.
//!
//! The rule instead: mutate your own state in a short critical section, release
//! it, and *then* act outward — or push the action onto a [`Deferred`] queue and
//! let the caller run it once your handler has returned. See [`Deferred`].

use ::core::any::Any;
use ::core::fmt;
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use crate::clock::{ClockControl, DomainId};
use crate::error::{Error, Result};
use crate::exec::Exit;
use crate::exec::observe::{AccessKinds, AccessWatch};
use crate::hosts::HostObjects;
use crate::props::{Props, ValueKind};
use crate::sched::{Budget, Consumed, LazyHandle, LiveCounter, TickCursor};
use crate::space::{RegionRef, RequesterId};
use crate::spin::Detector as SpinDetector;
use crate::state::{ChunkReader, ChunkWriter};
use crate::sync::AtomicU64;
use crate::wire::{DmaPeripheral, IntAck, LocalController, WireId, WireSink, WireSource};

/// How deep a reset goes.
///
/// Distinct kinds because devices genuinely differ: an RTC keeps time across a
/// warm reset but not a cold one, and a bus reset touches only what hangs off
/// that bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResetKind {
    /// Power-on. Every register returns to its documented reset value.
    Cold,
    /// A reset line pulse. Battery-backed and always-on state survives.
    Warm,
    /// A bus-level reset affecting only devices on that bus.
    Bus,
    /// The main supply coming back after a powered-down low-power state: an
    /// STM32 leaving Standby or Shutdown, a board resuming from soft-off.
    ///
    /// Everything [`Cold`](ResetKind::Cold) resets is reset, memory included,
    /// **except** state on a supply that never dropped — a real-time clock
    /// and its backup registers, a battery-backed RAM, the wake-up logic, the
    /// record of why the part reset. Neither of the other two says this:
    /// `Warm` keeps the RAM a power-down loses, and `Cold` wipes the clock
    /// that was running all along and is often what ended the sleep.
    ///
    /// A device with no such supply treats this exactly as `Cold`, and
    /// [`is_power_on`](ResetKind::is_power_on) is the question it asks. A
    /// device that *is* the always-on part keeps comparing against `Cold`.
    Wake,
}

impl ResetKind {
    /// Whether the main supply came up: [`Cold`](ResetKind::Cold) or
    /// [`Wake`](ResetKind::Wake).
    ///
    /// What a device on that supply tests before it clears what only a loss
    /// of power clears — RAM, a core's registers, a latch a reset line does
    /// not reach.
    #[must_use]
    pub fn is_power_on(self) -> bool {
        matches!(self, ResetKind::Cold | ResetKind::Wake)
    }
}

/// One declared property of a device class.
///
/// The class declares these once; the registry uses them for `rsemu describe`,
/// and the machine-description validator uses them to reject a typo'd property
/// before the device is ever constructed.
#[derive(Debug, Clone, Copy)]
pub struct PropertySpec {
    /// Property name as it appears in a `.machine` file.
    pub name: &'static str,
    /// What kind of value it takes.
    pub kind: ValueKind,
    /// Whether omitting it is an error.
    pub required: bool,
    /// One line explaining what it does, for `rsemu describe`.
    pub summary: &'static str,
}

/// The static description of a kind of device, plus its constructor.
///
/// Held by value in a `static`, so a class costs nothing at runtime and the
/// registry is a list of references rather than an allocation per class.
pub struct DeviceClass {
    /// Dotted name used in machine files and by the registry (`pci.nvme`).
    pub name: &'static str,
    /// Snapshot version for this class's chunk encoding.
    ///
    /// Bump when `save`/`load` change shape, and register a migration step
    /// (`state::Migrations`) — a version bump with no migration makes every
    /// existing snapshot unloadable.
    pub version: u32,
    /// One line for `rsemu devices`.
    pub summary: &'static str,
    /// Every property this class accepts.
    pub properties: &'static [PropertySpec],
    /// Validate properties and allocate. Performs no outward action.
    pub construct: fn(&Props) -> Result<Box<dyn Device>>,
}

impl fmt::Debug for DeviceClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The `construct` fn pointer is not Debug and would be noise anyway.
        f.debug_struct("DeviceClass")
            .field("name", &self.name)
            .field("version", &self.version)
            .field("properties", &self.properties.len())
            .finish()
    }
}

/// A device's input pin: the sink to deliver to, and the line the device knows
/// it by.
///
/// The `Arc` is the device's own — **a net holds only a weak reference to its
/// sinks**, because the machine owns devices and a wire merely refers to them.
/// That is `ROADMAP.md` §4.3's weak edge, and it is what stops an IRQ/ack loop
/// leaking.
pub struct SinkPin {
    /// The sink to deliver to.
    pub sink: Arc<dyn WireSink>,
    /// Which of the device's own input lines this is.
    pub line: u32,
}

impl fmt::Debug for SinkPin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `WireSink` is a behaviour, not data; the line number is the part
        // worth printing.
        f.debug_struct("SinkPin").field("line", &self.line).finish()
    }
}

// ---------------------------------------------------------------------------
// exports: a typed handle one device publishes and another holds
// ---------------------------------------------------------------------------

/// Which handle a device is being asked for.
///
/// An open id space rather than an enum, the `pktkit` `EtherType` pattern
/// (`CLAUDE.md`, *Type conventions*): a new kind of handle is a `pub const`
/// somewhere in the tree, not a variant every `match` in the crate has to grow.
///
/// The ids are what a *consumer* names in its own code — a hart asks for
/// [`TIMEBASE`](ExportId::TIMEBASE) — so unlike [`Device::region`] and
/// [`Device::sink`], whose names a human writes in a machine file, a typed
/// constant is the right selector here rather than a string.
///
/// A device with several handles *of one kind* — a two-head display
/// controller — publishes them from child devices with their own instance
/// paths (§4.4's composition). The consumer selects the publisher by path and
/// the kind by id, and those two together are already enough.
///
/// Ids below `0x8000` are this crate's; `0x8000` and above are free for an
/// embedder that adds device classes of its own.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExportId(pub u16);

impl ExportId {
    /// The publisher's free-running time counter, counted in the publisher's
    /// own timebase. Transported as [`Export::Cell`], or as
    /// [`Export::Counter`] by a publisher whose counter a consumer can read at
    /// its own position — which [`Export::cell`] still answers for.
    ///
    /// The RISC-V case is the motivating one: `mtime` belongs to the CLINT, and
    /// a hart's `time` CSR is architecturally a *view of the platform timer*
    /// rather than a counter the hart owns. Handing the hart the same cell the
    /// CLINT stores into is what makes the two agree, and nothing else in the
    /// framework can express that — a wire carries a level and an address space
    /// carries an access, neither of which is a shared counter.
    pub const TIMEBASE: ExportId = ExportId(1);

    /// The publisher's `/RDY`-style cycle arbiter. Transported as
    /// [`Export::Gate`].
    ///
    /// How a cycle-stealing DMA unit reaches the core it halts without either
    /// naming the other's type. The RP2A03's is the motivating case: OAM DMA
    /// and the DMC's sample fetch are one arbiter, and what it does to the bus
    /// on each stolen cycle is guest-visible.
    pub const CYCLE_GATE: ExportId = ExportId(2);

    /// The APU's DMC sample-fetch seam. Transported as [`Export::Opaque`].
    ///
    /// A contract between two device classes that `core` deliberately does not
    /// learn the type of — the id is named here so an error message can say
    /// what was asked for, and nothing more.
    pub const DMC_FETCH: ExportId = ExportId(3);

    /// A window of I/O space one chip decodes *inside* another chip's window.
    /// Transported as [`Export::Opaque`].
    ///
    /// An address space decodes by address, and real chipsets sometimes do not:
    /// a PC's `CONFADD` is four bytes at `0xcf8` that the north bridge claims
    /// only for a Dword access, while the south bridge claims the single byte
    /// at `0xcf9` only for a byte access. One owner has to hold the four bytes
    /// here, so the one that needs all four holds them and hands the rest on —
    /// which is what the 82441FX datasheet §3.1.1 calls "pass through", and it
    /// is a fact about the fabric rather than about either chip.
    pub const PORT_PASSTHROUGH: ExportId = ExportId(4);

    /// A clock controller's output rates. Transported as [`Export::Opaque`].
    ///
    /// A peripheral's clock is a *rate*, and neither of the other two shapes
    /// carries one: a wire is a level and a cell is a counter. An STM32's RCC
    /// is the motivating case — `PCLK1` is whatever the PLL factors and the
    /// APB prescaler currently say, a USART's baud divisor is computed against
    /// it, and both change the instant the guest writes `RCC_CFGR`.
    ///
    /// The payload's type is a contract between the controller and the
    /// peripherals of its own family, so it is opaque here.
    pub const CLOCK_TREE: ExportId = ExportId(5);

    /// The Amiga custom-chip register bus. Transported as [`Export::Opaque`].
    ///
    /// `amiga.custom` owns the decode of the 512-byte window at `$DFF000` and
    /// the table that says which of Agnus, Denise and Paula answers at each
    /// offset; a chip model subscribes to it rather than mapping a scatter of
    /// sub-windows of its own. The handle's type is a contract between those
    /// classes and not `core`'s business, which is what `Opaque` is for.
    pub const CUSTOM_BUS: ExportId = ExportId(6);

    /// Paula's side of the Amiga chipset's private seams. Transported as
    /// [`Export::Opaque`].
    ///
    /// Two consumers, neither of which the register window can serve: Agnus's
    /// DMA, which moves disk and audio words between chip RAM and Paula through
    /// *early-read* and DMA-only addresses the processor never reads, and a
    /// floppy drive, whose raw bit cells arrive far too fast to be a wire. The
    /// handle's type is a contract among `dev::amiga`'s classes.
    pub const PAULA: ExportId = ExportId(7);
    /// A video chip's line input: the handle the chip that counts the beam
    /// pushes each finished line and field into, and hands its beam position
    /// to.
    ///
    /// The Amiga's Denise publishes it and Agnus holds it — on the silicon
    /// that is the strobe addresses and the bitplane DMA writes Agnus puts on
    /// Denise's register bus once per line, carried a line at a time rather
    /// than a word at a time. The handle's type is a contract between those
    /// two classes, so it travels as `Opaque`.
    pub const AMIGA_VIDEO: ExportId = ExportId(8);

    /// Amiga chip-RAM direct memory access as Agnus sees it: chip RAM,
    /// `DMACON`, the disk and audio pointers and the beam position. Transported
    /// as [`Export::Opaque`].
    ///
    /// Every DMA pointer on an Amiga is an Agnus register and `DMACON` gates
    /// every channel. `amiga.agnus` keeps that state where it can be reached
    /// without its own lock, and publishes it for a test or a monitor to look
    /// at. Like [`CUSTOM_BUS`](ExportId::CUSTOM_BUS), the handle's type is a
    /// contract among the Amiga classes.
    ///
    /// Nine: seven is Paula's seam and eight Denise's line input, both
    /// allocated on branches of their own in the same round.
    pub const CHIP_DMA: ExportId = ExportId(9);

    /// A CD-ROM mechanism as its controller sees it: whether a disc is in the
    /// tray, how many sectors it has, and a sector read. Transported as
    /// [`Export::Opaque`].
    ///
    /// `amiga.cd` publishes it and `amiga.akiko` holds it. A drive is not an
    /// address space and not a wire — a controller asks it questions and gets
    /// bytes back — and the handle's type is a contract between those two
    /// classes, which is what `Opaque` is for.
    pub const CD_DRIVE: ExportId = ExportId(10);

    /// A SCSI bus interface controller as the board around it sees it: the
    /// two register addresses, the interrupt line, and somewhere to attach a
    /// DMA port. Transported as [`Export::Opaque`].
    ///
    /// `wd.33c93` publishes it and `amiga.sdmac` holds it. The controller's
    /// registers are *inside* the DMA controller's address space on an A3000
    /// (A3000+ System Specification, Table 2-5), so the two parts have to meet
    /// as objects rather than as a map statement, and the handle's type is a
    /// contract between those two classes — which is what `Opaque` is for.
    pub const SCSI_CONTROLLER: ExportId = ExportId(11);

    /// A drive whose medium a person can change while the machine runs: which
    /// bays it has, what is in each, and the two commands that alter that.
    /// Transported as [`Export::Opaque`].
    ///
    /// Unlike every id above it, the consumer is not another device — it is a
    /// **host**: the monitor console's `media`, `insert` and `eject`, and the
    /// listing `rsemu run --describe` prints. That is what makes it worth an
    /// id at all. The three doors that existed before it were host objects of
    /// three unrelated types (`dev::pc::fdc::drives::Drive`,
    /// `dev::amiga::floppy::Floppy`, `dev::sd::slots::Slot`), so a `media`
    /// command could work on one board and not the rest; asking every device
    /// the same question is the whole point.
    ///
    /// The handle's type is `dev::medium::MediaPort`,
    /// and it travels as `Opaque` for a reason this file cannot fix: it names
    /// `dev::medium::Medium`, which lives behind the
    /// `dev-medium` feature, and `core/` is never feature-gated
    /// (`CLAUDE.md`, *Crate shape*). A typed variant here would drag a
    /// device-layer trait into the framework to spare four downcasts on a
    /// cold path.
    pub const REMOVABLE_MEDIA: ExportId = ExportId(12);

    /// Where a core starts when it leaves reset, for a board that decides:
    /// an SoC whose secondary cores begin at an address software wrote into a
    /// boot-address register, not at the architectural vector. Published by
    /// the core, written by the board's register. Transported as
    /// [`Export::Cell`]; `u64::MAX` means the architectural vector.
    pub const RESET_ADDRESS: ExportId = ExportId(13);

    /// A multi-core machine's global exclusive monitor, which every core's
    /// `LDREX`/`STREX` consults. Its type is the architecture's business
    /// (`cpu::arm::aprofile::monitor::SharedMonitor`), so it travels as
    /// [`Export::Opaque`].
    pub const EXCLUSIVE_MONITOR: ExportId = ExportId(14);

    /// A processor's prioritised interrupt-request input, for an
    /// architecture whose interrupt controller hands the core a *level and a
    /// vector code* rather than one line per source — the SuperH's
    /// `IMASK`/`INTEVT` boundary. Published by the core, stored into by the
    /// controller whenever its highest pending request changes. Transported
    /// as [`Export::Cell`]; the packing is the core's (for the SH-4A,
    /// `cpu::sh4a::pack_request`), and zero means nothing is pending.
    pub const INTERRUPT_REQUEST: ExportId = ExportId(15);

    /// How many clocks each bus cycle of a processor costs, decided by the
    /// board's address decoder rather than by the processor. Transported as
    /// [`Export::Opaque`]; the payload is the consuming core's own type
    /// (for the 65C816, `cpu::w65c816::TimingPort`).
    ///
    /// The SNES is the case it exists for: its 65C816 runs each cycle in 6,
    /// 8 or 12 master clocks depending on the address it drives, and only the
    /// board knows the map.
    pub const ACCESS_TIMING: ExportId = ExportId(16);

    /// The SNES S-PPU's beam: the H/V position and interlace field, the
    /// counter latch the S-CPU's `WRIO` bit 7 drives, the television region
    /// and the frame counter. Transported as [`Export::Opaque`].
    ///
    /// `snes.ppu` publishes it and the S-CPU's on-chip registers hold it:
    /// `HVBJOY`, the H/V timer IRQ and the `$4201` latch are all questions
    /// about where the beam is, and the beam belongs to the PPU. The handle's
    /// type (`dev::snes::ppu::SnesPpuBeam`) is a contract between those
    /// classes. Ids 16-18 are allocated to the other SNES chips.
    pub const SNES_PPU_BEAM: ExportId = ExportId(19);

    /// A device's running count of the randomness it has produced: draws,
    /// bytes delivered to the requester and bytes consumed internally.
    /// Transported as [`Export::Opaque`] carrying
    /// [`EntropyMeter`](crate::entropy::EntropyMeter).
    ///
    /// Published by every device with a random source, and read by a front
    /// end or a test rather than by another device — observation only, under
    /// the rules [`core::entropy`](crate::entropy) states. Twenty is
    /// the v7-M coprocessor port.
    pub const ENTROPY_METER: ExportId = ExportId(21);

    /// A Nordic nRF52's event fabric: the PPI controller as the peripherals
    /// that publish events into it see it. Transported as [`Export::Opaque`].
    ///
    /// Every nRF52 peripheral raises events by address, and the PPI decides at
    /// run time which of them start which task anywhere on the chip — a
    /// routing a wire cannot express, because the firmware writes it. `nrf.ppi`
    /// publishes it and every `nrf.*` peripheral that names it (`ppi = ppi`)
    /// holds it. The handle's type (`dev::nrf52::ppi::Fabric`) is a contract
    /// among those classes.
    ///
    /// Twenty is the v7-M coprocessor port and 21 the entropy meter.
    pub const NRF_EVENTS: ExportId = ExportId(22);

    /// An STM32 flash interface's door for the system bootloader in the same
    /// chip: program, erase and read the array under the interface's own
    /// rules. Transported as [`Export::Opaque`]; the handle's type
    /// (`dev::stm32::flash::FlashPort`) is a contract between `st.flash` and
    /// `st.sysboot`, and lives behind their features.
    pub const FLASH_PORT: ExportId = ExportId(23);

    /// A MIPI DSI peripheral as the host controller on the far end of its
    /// link sees it: a packet in, a response out, and the video stream.
    /// Transported as [`Export::Opaque`]; the handle's type
    /// (`bus::dsi::DsiPort`) is a contract between a DSI host (`st.dsi`) and
    /// the panel controllers on its link, and lives behind `bus-dsi`.
    pub const DSI_PERIPHERAL: ExportId = ExportId(24);

    /// A display controller's pixel output as a link that carries it on
    /// sees it: the active area, a row of it, and a frame counter.
    /// Transported as [`Export::Opaque`]; the handle's type
    /// (`bus::dsi::SourcePort`) is a contract between an LTDC and the DSI
    /// host it feeds, and lives behind `bus-dsi`.
    pub const PIXEL_SOURCE: ExportId = ExportId(25);

    /// Where a board installs native code that runs in place of a ROM it
    /// models rather than ships. Transported as [`Export::Opaque`]; the
    /// handle's type (`cpu::xtensa::native::NativeSlot`) is a contract
    /// between `cpu.xtensa` and `esp32.boot`, and lives behind `cpu-xtensa`.
    pub const NATIVE_CODE: ExportId = ExportId(26);

    /// A bus bridge a `map` statement can put a region behind (`{ bridge =
    /// "apb1" }`), charging the master of each access that crosses it.
    /// Transported as [`Export::Opaque`] carrying
    /// [`BridgePort`](crate::space::BridgePort), which the machine
    /// layer wraps the mapped region with ([`Region::bridged`]).
    ///
    /// [`Region::bridged`]: crate::space::Region::bridged
    pub const BUS_BRIDGE: ExportId = ExportId(27);

    /// A device's battery-backed RAM, which a front end keeps between runs —
    /// a cartridge's save. Transported as [`Export::Opaque`] carrying
    /// [`BatteryRam`](crate::nvram::BatteryRam).
    ///
    /// Like [`ENTROPY_METER`](ExportId::ENTROPY_METER), read by a front end
    /// rather than by another device, through
    /// [`Machine::battery_rams`](crate::machine::Machine::battery_rams).
    /// Published only by a device whose board really has a battery: RAM that
    /// a power cycle clears is not a save, and keeping it would hand a game
    /// cells the hardware would have lost.
    pub const BATTERY_RAM: ExportId = ExportId(28);

    /// The bit-band alias windows a core decodes: which addresses it turns
    /// into single bits of other addresses before the bus is reached.
    /// Transported as [`Export::Opaque`] carrying
    /// [`BitBands`](crate::bitband::BitBands), which is plain data.
    ///
    /// Published by a core that has the windows — an ARM M-profile part with
    /// bit-banding is the case it exists for — and by nothing else, so the
    /// absence of an answer is the answer "no alias here". Read by a
    /// debugger stub or a monitor, which hold a `dyn Device` and name no CPU
    /// family ([`BitBands::of`](crate::bitband::BitBands::of)): a core
    /// reports an access through an alias at the alias address, and a
    /// watchpoint on the byte behind it has to be armed on, and reported
    /// back from, the alias words. [`core::bitband`](crate::bitband) states
    /// the semantics.
    pub const BIT_BAND: ExportId = ExportId(29);

    /// The name this id is known by, for an error message.
    ///
    /// `None` for an id nothing in this crate defines, which an embedder's own
    /// ids are.
    #[must_use]
    pub fn name(self) -> Option<&'static str> {
        match self {
            ExportId::TIMEBASE => Some("timebase"),
            ExportId::CYCLE_GATE => Some("cycle gate"),
            ExportId::DMC_FETCH => Some("DMC sample fetch"),
            ExportId::PORT_PASSTHROUGH => Some("I/O port pass-through"),
            ExportId::CLOCK_TREE => Some("clock tree"),
            ExportId::CUSTOM_BUS => Some("custom-chip register bus"),
            ExportId::PAULA => Some("Paula's DMA and disk seam"),
            ExportId::AMIGA_VIDEO => Some("Amiga video line input"),
            ExportId::CHIP_DMA => Some("chip-RAM DMA"),
            ExportId::CD_DRIVE => Some("CD-ROM drive"),
            ExportId::SCSI_CONTROLLER => Some("SCSI bus interface controller"),
            ExportId::REMOVABLE_MEDIA => Some("removable media"),
            ExportId::RESET_ADDRESS => Some("reset address"),
            ExportId::EXCLUSIVE_MONITOR => Some("global exclusive monitor"),
            ExportId::INTERRUPT_REQUEST => Some("interrupt request"),
            ExportId::ACCESS_TIMING => Some("bus access timing"),
            ExportId::SNES_PPU_BEAM => Some("S-PPU beam position and counter latch"),
            ExportId::ENTROPY_METER => Some("entropy meter"),
            ExportId::NRF_EVENTS => Some("nRF52 PPI event fabric"),
            ExportId::FLASH_PORT => Some("flash bootloader port"),
            ExportId::DSI_PERIPHERAL => Some("DSI peripheral"),
            ExportId::PIXEL_SOURCE => Some("pixel source"),
            ExportId::NATIVE_CODE => Some("native code hook"),
            ExportId::BUS_BRIDGE => Some("bus bridge"),
            ExportId::BATTERY_RAM => Some("battery-backed RAM"),
            ExportId::BIT_BAND => Some("bit-band alias windows"),
            _ => None,
        }
    }
}

impl fmt::Display for ExportId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => write!(f, "export #{}", self.0),
        }
    }
}

/// A handle a device publishes for another device to hold.
///
/// # Why a closed enum of transports
///
/// [`Device`] has no `Any` in its supertrait chain and is not going to grow
/// one, so there is no route from a `dyn Device` to a concrete device type. The
/// three consumers that have wanted one — a debugger reaching a core's
/// registers, a display reaching a frame buffer, a hart reaching a platform
/// timer — do not actually want the *device*; each wants one narrow, shareable
/// thing it holds. So the **kind** of handle is open ([`ExportId`]) and the
/// **shape** it travels in is closed, which is what keeps the core generic:
/// `core` must never name `NesPpu` (`ROADMAP.md` §0), and it does not have to,
/// because a frame buffer and a register file are shapes long before they are
/// devices.
///
/// # Why only one shape so far
///
/// A variant with no implementor is a guess, and this project's own rule is
/// that an unexecuted design is a plausible-looking guess. The other two
/// consumers are converted separately, and each brings its variant with it:
///
/// * **A frame buffer** — `host::display` today intercepts the `nes.ppu`
///   constructor to keep an `Arc<NesPpu>` of its own. It becomes a `Frames`
///   variant carrying a pull-model view: geometry, a frame serial, and a
///   copy-into-the-caller's-buffer call. That is the `Scanout` trait
///   `host::display` already defines, minus its `std` types — the trait is
///   already the right shape, and only the *acquisition* is a hack.
/// * **A register file** — `host::gdb` today reads byte offsets into the
///   device's snapshot chunk, each table pinned to the class version it was
///   verified against. It becomes a `Regs` variant carrying a descriptor table
///   plus indexed get and set. gdb writes registers as well as reading them, so
///   that shape is read/write where the two above are read-only, and it is why
///   the enum cannot collapse into "a shared buffer".
///
/// Neither is added here: an unused variant fixes its shape before the code
/// that has to live with it exists, which is the mistake this seam is being
/// built to correct.
///
/// The enum is `#[non_exhaustive]`, so adding those variants breaks no
/// downstream `match`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Export {
    /// A shared 64-bit cell: the publisher stores into it, the consumer samples
    /// it, and neither takes a lock to do so.
    ///
    /// Deliberately a *cell* rather than a monotonic counter — a guest can
    /// write RISC-V's `mtime` backwards, and a shape promising monotonicity
    /// would be lying about the one case it exists for.
    Cell(Arc<AtomicU64>),

    /// A cycle arbiter, for a publisher that can halt a core between bus
    /// cycles. Typed, because [`CycleGate`] is `core`'s own trait.
    Gate(Arc<dyn CycleGate>),

    /// A free-running counter the consumer reads **at its own position**
    /// rather than at the publisher's.
    ///
    /// What a lazily-advanced device publishes as
    /// [`TIMEBASE`](ExportId::TIMEBASE) when the consumer is a processor that
    /// reads the counter without an access — RISC-V's `time` CSR against the
    /// CLINT's `mtime`. A [`Cell`](Export::Cell) can only carry the value the
    /// publisher was last caught up to, and on a crystal two processors share
    /// that is where the round began. [`Export::cell`] still answers for this
    /// shape, with the same number the cell always held.
    Counter(Arc<LiveCounter>),

    /// A handle whose type is a contract between the two device classes and
    /// not `core`'s business.
    ///
    /// The escape hatch, and deliberately the least convenient of the three:
    /// the consumer downcasts through
    /// [`BindCtx::export_as`](crate::machine::BindCtx::export_as), and a
    /// mismatch is a configuration error naming both sides. Reach for it only
    /// when the handle's type genuinely cannot live in `core` — the RP2A03's
    /// DMC sample fetch is the case it exists for. A shape that turns up twice
    /// should become a variant of its own instead.
    Opaque(Arc<dyn Any + Send + Sync>),
}

impl Export {
    /// The cycle arbiter, if that is the shape this handle came back in.
    #[must_use]
    pub fn gate(&self) -> Option<&Arc<dyn CycleGate>> {
        match self {
            Export::Gate(g) => Some(g),
            _ => None,
        }
    }

    /// The opaque handle, if that is the shape this handle came back in.
    #[must_use]
    pub fn opaque(&self) -> Option<&Arc<dyn Any + Send + Sync>> {
        match self {
            Export::Opaque(h) => Some(h),
            _ => None,
        }
    }

    /// The cell, if that is the shape this handle came back in — or the
    /// cell behind a [`Counter`](Export::Counter), which holds the same
    /// number at the publisher's own tick.
    #[must_use]
    pub fn cell(&self) -> Option<&Arc<AtomicU64>> {
        match self {
            Export::Cell(cell) => Some(cell),
            Export::Counter(counter) => Some(counter.cell_ref()),
            _ => None,
        }
    }

    /// The live counter, if that is the shape this handle came back in.
    #[must_use]
    pub fn counter(&self) -> Option<&Arc<LiveCounter>> {
        match self {
            Export::Counter(counter) => Some(counter),
            _ => None,
        }
    }

    /// What shape this handle came back in, for an error that has to say so.
    #[must_use]
    pub fn shape(&self) -> &'static str {
        match self {
            Export::Cell(_) => "a 64-bit cell",
            Export::Counter(_) => "a live counter",
            Export::Gate(_) => "a cycle gate",
            Export::Opaque(_) => "an opaque handle",
        }
    }
}

/// Where a guest-virtual address lives, as [`Device::debug_translate`] answers
/// it.
///
/// Three answers rather than `Option<u64>`, because "this device does not
/// translate" and "this device translates and the tables map nothing here" are
/// different facts and a debugger reports them differently: the first is a
/// machine with no MMU, the second is a listing that has run off the end of a
/// mapped page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugTranslation {
    /// Nothing translates here: the address is already guest-physical.
    ///
    /// What every device that is not a CPU answers, and what a CPU with no MMU
    /// — or one whose MMU is switched off — answers.
    Identity,
    /// The tables map it to this guest-physical address.
    Mapped(u64),
    /// The tables map nothing there.
    Unmapped,
}

impl DebugTranslation {
    /// The physical address to access, given the virtual address that was
    /// asked about.
    ///
    /// `None` is [`DebugTranslation::Unmapped`], and a caller that turns it
    /// into a bus fault is saying the right thing: there is no physical
    /// address to refuse.
    #[must_use]
    pub const fn phys(self, va: u64) -> Option<u64> {
        match self {
            DebugTranslation::Identity => Some(va),
            DebugTranslation::Mapped(pa) => Some(pa),
            DebugTranslation::Unmapped => None,
        }
    }
}

/// One read-only observation about a device at a safe point.
///
/// Names are local to the device class. The value is text so a device
/// can report a count, a symbolic state or a reason it stopped. Use
/// the fields for programmatic access. Display prints `name=value`
/// with control characters escaped for a terminal.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Diagnostic {
    /// A short, stable name such as `dirty_pages`.
    pub name: &'static str,
    /// The original text, without terminal escaping.
    pub value: String,
}

impl Diagnostic {
    /// Capture the current value. The observation owns its text and
    /// requires no lock on the device once returned.
    #[must_use]
    pub fn new(name: &'static str, value: impl fmt::Display) -> Self {
        Self {
            name,
            value: value.to_string(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}={}",
            self.name.escape_debug(),
            self.value.escape_debug()
        )
    }
}

/// Anything a machine is built from.
///
/// `Send + Sync` from the first commit rather than once threading "is needed":
/// retrofitting it is a rewrite, and the threading mode is a machine property
/// (`ROADMAP.md` §0).
pub trait Device: Send + Sync + fmt::Debug {
    /// The class this device is an instance of.
    fn class(&self) -> &'static DeviceClass;

    /// Perform every outward action: map regions, connect wires, attach to buses.
    ///
    /// Nothing observable may happen before this is called.
    fn realize(&self, ctx: &mut RealizeCtx<'_>) -> Result<()>;

    /// Undo [`realize`](Device::realize): unmap, disconnect, cancel pending work.
    ///
    /// Defaults to doing nothing, which is correct for a device that maps and
    /// wires nothing. A device that *does* must override it or hot-unplug leaks
    /// a mapping (`ROADMAP.md` §4.4).
    fn unrealize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }

    /// Return to a documented reset state.
    fn reset(&self, kind: ResetKind);

    /// A debugger has stopped the machine, or let it go again.
    ///
    /// Defaults to doing nothing, which is right for every device but the one
    /// or two on a board that model the **debug unit** — an STM32's `DBGMCU`,
    /// a Cortex-A's `EDSCR`. Those exist to answer one question the guest
    /// cannot: *is the core halted right now*, so that the peripherals whose
    /// freeze bits are set can stop counting. A watchdog that resets the board
    /// while somebody sits at a breakpoint is the defect this exists to fix.
    ///
    /// This is the **only** seam that carries it. "Halted" is not guest state,
    /// so it is not a register a device can read; it is not a wire, because
    /// nothing inside the machine drives it; and it is not
    /// [`MemAttrs::debug`](crate::space::MemAttrs), which says *this
    /// access* came from a debugger rather than *the machine is stopped*. A
    /// host that stops the machine says so with
    /// [`Machine::set_debug_halted`](crate::machine::Machine::set_debug_halted),
    /// which broadcasts here.
    ///
    /// Called at a scheduling boundary with the machine stopped, in
    /// declaration order, exactly as [`reset`](Device::reset) is — so an
    /// implementation may take its own locks and may drive wires. It is a
    /// *level*, not an edge: the same value may arrive twice.
    fn debug_halt(&self, _halted: bool) {}

    /// Push everything already accepted from the guest out to the host.
    ///
    /// Defaults to doing nothing, which is right for a device that holds no
    /// host-visible state — most of them.
    ///
    /// **Not a guest-visible operation.** A drive's cache-flush command is the
    /// guest asking, and it is answered where the command is decoded; this is
    /// the *machine* saying the run is over, so a write the guest issued and
    /// the device accepted is not lost because the process is about to exit.
    /// The two are different questions: a guest that never issued `FLUSH
    /// CACHE` has promised nothing, but the write it made still happened, and
    /// on a qcow2 the metadata that finds those bytes is in the same layer as
    /// the bytes. Losing it leaves an image that is not merely stale but
    /// inconsistent.
    ///
    /// Called with the machine stopped: no runnable is executing and no
    /// scheduler round is in progress, so an implementation may take its own
    /// locks and do host I/O. Idempotent — flushing twice must be harmless.
    ///
    /// # Errors
    ///
    /// Whatever the host refused, named well enough to say which device and
    /// which offset. A machine keeps going after one and reports the first
    /// (`Machine::flush`).
    fn flush(&self) -> Result<()> {
        Ok(())
    }

    /// Serialize architectural state — never derived caches (invariant 3).
    ///
    /// Defaults to writing nothing, for a genuinely stateless device. Anything
    /// with state must override this *and* [`load`](Device::load), and ship the
    /// round-trip test that proves they agree (invariant 6).
    fn save(&self, _w: &mut ChunkWriter<'_>) -> Result<()> {
        Ok(())
    }

    /// Restore what [`save`](Device::save) wrote.
    ///
    /// Called while the rest of the machine is still whatever it was: the
    /// devices are restored one after another, then the clocks, the scheduler
    /// and last the wires, whose levels are delivered again to every sink.
    /// So anything that reaches this device from another one during a load —
    /// a level on an input pin above all — may be the old machine's, the new
    /// one's, or a mixture, until [`after_load`](Device::after_load).
    fn load(&self, _r: &mut ChunkReader<'_>) -> Result<()> {
        Ok(())
    }

    /// The whole machine has been restored: every device's
    /// [`load`](Device::load) has run, the clocks and the scheduler are back,
    /// and every wire carries the saved level and has delivered it.
    ///
    /// For a device that **acts on a change** of something another device
    /// gives it and cannot restore that input itself, because it is derived
    /// from the wires: a pin bank that latches edges must not make edges of
    /// the levels that pass over its pins while its neighbours are being
    /// restored one by one, and has no other way to know when they have
    /// stopped. Such a device suspends the acting in `load` and resumes it
    /// here, from inputs that are now the saved machine's. Most devices have
    /// nothing to do, which is the default.
    ///
    /// `Machine::load_with` calls it on every device, in instance order. A
    /// caller that loads devices by hand calls it when it has finished.
    fn after_load(&self) {}

    // ---------------------------------------------------------------------
    // How this device connects to the rest of the machine.
    //
    // These live on `Device` rather than in a second trait beside it. The
    // machine layer originally had to invent one, because there is no route
    // from a `dyn Device` to another trait object without `Any` in the
    // supertrait chain — and the cost was that every class had to be
    // registered twice, once for construction and once for connection, with
    // nothing keeping the two tables in step. Every method below is defaulted,
    // so a device implements only what it actually has.
    // ---------------------------------------------------------------------

    /// A region a `map` statement may name.
    ///
    /// `""` is the device's whole aperture, which is what
    /// `map cpubus 0 size 2K = wram` asks for.
    fn region(&self, _name: &str) -> Option<RegionRef> {
        None
    }

    /// Attach, replace or remove the spin detector this device reports to, and
    /// tell it which processor it is.
    ///
    /// Defaulted to ignoring both, which is right for everything that is not a
    /// CPU core: only something that issues loads has a streak to watch. A core
    /// that implements it hands the detector to its
    /// [`spin::Watch`](crate::spin::Watch).
    ///
    /// `cpu` is the index the machine is offering, and **the return value is
    /// what makes that number mean something**: a device that takes the
    /// detector returns `true` and consumes the index, one that ignores it
    /// returns `false` and the machine offers the same index to the next
    /// device. So `cpu0` is the first device that can actually report, not the
    /// first runnable — a board whose UART takes execution budgets does not
    /// push its processor to `cpu1`.
    ///
    /// It is deliberately *not* the device's
    /// [`RequesterId`], which is `ANONYMOUS`
    /// on most boards and would name every core `cpu0`.
    ///
    /// Like [`export`](Device::export), this is wiring rather than guest state:
    /// it survives [`reset`](Device::reset), it is never serialized, and a
    /// snapshot restore must not drop it.
    fn set_spin_detector(&self, _cpu: u32, _detector: Option<Arc<SpinDetector>>) -> bool {
        false
    }

    /// A small set of device-specific observations for a monitor.
    ///
    /// Call at a safe point, preferably through
    /// [`Machine::diagnostics`](crate::machine::Machine::diagnostics).
    /// Inspect local state only. Reading a diagnostic must never advance
    /// a device, consume input, clear a counter or change guest state.
    /// Return fields in stable order with distinct names. A device with
    /// nothing to report returns an empty vector without allocating.
    ///
    /// Diagnostics are separate from a checkpoint. Device-local counters
    /// can continue across a reset or restore.
    fn diagnostics(&self) -> Vec<Diagnostic> {
        Vec::new()
    }

    /// The exceptions and interrupts this device has taken, by vector, for
    /// the `exc` trace channel ([`crate::trace::Exceptions`]).
    ///
    /// `None` — the default — means *this device does not count exceptions*,
    /// which is everything that is not a processor and any processor that has
    /// not been taught to. `Some(empty)` is a different answer: a core that
    /// counts and took nothing, or one whose build has the counters compiled
    /// out. The collector keeps the two apart for the reason the `cpu` channel
    /// does: "zero page faults" and "nothing here counts page faults" are
    /// different facts.
    ///
    /// Read once, after the run, by `host::trace`. Like
    /// [`set_spin_detector`](Device::set_spin_detector) it is about wiring
    /// rather than guest state: never serialized, and not reset by
    /// [`reset`](Device::reset).
    fn exceptions(&self) -> Option<Vec<crate::trace::ExceptionCount>> {
        None
    }

    /// Which of its guest's memory accesses this device can report to an
    /// [observer](crate::exec::observe::AccessObserver) while the machine
    /// runs it, as it is configured now.
    ///
    /// [`AccessKinds::NONE`] — the default — is the answer of everything
    /// that is not a processor and of a processor that cannot observe, and
    /// means [`attach_access_watch`](Device::attach_access_watch) refuses.
    /// A core that implements
    /// [`ExitingCore`](crate::exec::ExitingCore) forwards to its
    /// [`observable_accesses`](crate::exec::ExitingCore::observable_accesses).
    ///
    /// This and the four methods after it are the route from a machine to the
    /// [access-watch seam](crate::exec::observe), for the host that holds a
    /// [`Machine`](crate::machine::Machine) and reaches its processors only
    /// as `dyn Device` — a debugger serving read and access watchpoints.
    /// They are on `Device` for the reason
    /// [`set_spin_detector`](Device::set_spin_detector) is, and are the
    /// same shape: a host hands every processor something to report to. An
    /// [`Export`] is a handle one *device* takes from another at bind time,
    /// and an accessor to the whole `ExitingCore` would hand a machine-level
    /// host `run_to_exit` and `set_pc` on a core the scheduler is running.
    /// The names differ from `ExitingCore`'s on purpose: a core implements
    /// both traits, and one name on both would make every existing
    /// `core.set_access_watch(..)` ambiguous.
    fn access_watch_kinds(&self) -> AccessKinds {
        AccessKinds::NONE
    }

    /// Attach `watch` to this device's guest, replacing any other, or detach
    /// with `None`:
    /// [`ExitingCore::set_access_watch`](crate::exec::ExitingCore::set_access_watch)
    /// for a core the machine runs, with that method's contract and return
    /// value. The default refuses anything that arms an address.
    ///
    /// A host goes through
    /// [`Machine::attach_access_watch`](crate::machine::Machine::attach_access_watch),
    /// which also has the machine's run loop return when an observer stops
    /// a core.
    ///
    /// Like [`set_spin_detector`](Device::set_spin_detector), wiring rather
    /// than guest state: it survives [`reset`](Device::reset) and a snapshot
    /// restore, and it is never serialized.
    ///
    /// A watch whose [before-set](AccessWatch::before_set) arms a kind
    /// outside [`access_refuse_kinds`](Device::access_refuse_kinds) is
    /// refused the same way.
    #[must_use = "a device that cannot observe refuses, and then reports nothing"]
    fn attach_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        watch.is_none_or(|watch| watch.is_empty())
    }

    /// Which of its guest's memory accesses this device can stop **before**
    /// while the machine runs it, as it is configured now: the kinds a
    /// watch's [before-set](AccessWatch::before_set) may arm.
    ///
    /// [`AccessKinds::NONE`] — the default — is the answer of everything
    /// that is not a processor and of a processor that can only report an
    /// access once it has happened: its stops all have the instruction
    /// complete. A core that implements
    /// [`ExitingCore`](crate::exec::ExitingCore) forwards to its
    /// [`refusable_accesses`](crate::exec::ExitingCore::refusable_accesses),
    /// whose documentation is the contract. This is the question a host
    /// asks to choose, per processor, which convention its watchpoints use.
    fn access_refuse_kinds(&self) -> AccessKinds {
        AccessKinds::NONE
    }

    /// Arm or disarm this device's **pass**: one instruction of its guest
    /// that no observer can refuse an access of —
    /// [`ExitingCore::set_access_pass`](crate::exec::ExitingCore::set_access_pass)
    /// for a core the machine runs, with that method's contract and return
    /// value. How a host lets a processor make the access it was stopped
    /// before ([`ExitReason::WATCH_BEFORE`](crate::exec::ExitReason::WATCH_BEFORE)).
    ///
    /// A host goes through
    /// [`Machine::pass_access_stop`](crate::machine::Machine::pass_access_stop).
    /// The default has nothing to arm: `false` for `true`, `true` for
    /// `false`.
    ///
    /// Neither guest state nor wiring: never serialized, untouched by a
    /// watch being attached or detached, and disarmed by
    /// [`reset`](Device::reset) and by [`load`](Device::load).
    #[must_use = "a device that cannot refuse an access has no pass to arm"]
    fn arm_access_pass(&self, armed: bool) -> bool {
        !armed
    }

    /// The [`WATCH`](crate::exec::ExitReason::WATCH) or
    /// [`WATCH_BEFORE`](crate::exec::ExitReason::WATCH_BEFORE) exit this
    /// device's last [`run`](Device::run) call ended on, **clearing it**:
    /// the stop an observer asked for with
    /// [`Verdict::Stop`](crate::exec::observe::Verdict::Stop).
    ///
    /// [`ExitingCore::run_to_exit`](crate::exec::ExitingCore::run_to_exit)
    /// returns that exit; `run` returns a tick count and nothing else, so
    /// this is where the exit goes instead. The [module
    /// docs](crate::exec::observe#stopping-a-core-the-machine-runs) say
    /// exactly what a core does inside `run` to honour a stop; in short it
    /// keeps the exit for this method, ends its turn at that instruction
    /// ([`TickCursor::end_turn`]) and returns. The exit is the one
    /// `run_to_exit` would have returned: [`Exit::pc`] names the instruction,
    /// which is complete, and the core stands wherever it left it — or,
    /// for `WATCH_BEFORE`, which has not made the access it names, and the
    /// core stands on it, its turn ended on the boundary before
    /// ([`TickCursor::end_turn_before`]).
    ///
    /// A stop nobody takes is replaced by the next. Neither guest state nor
    /// configuration: not serialized, and a stop still held when the watch
    /// is detached is the caller's to discard.
    ///
    /// `None` — the default — for a device that has not stopped for one.
    fn take_access_stop(&self) -> Option<Exit> {
        None
    }

    /// The sink for input pin `port`, and the line the device knows it by.
    ///
    /// `sources` is every id a `wire` statement points at **this pin**. §4.3
    /// requires a sink to track *which* sources are asserting — that is what
    /// makes wired-OR correct when one source deasserts — and a `FanIn` is told
    /// its sources at construction, while a device is constructed long before
    /// any `WireId` exists. This call is the only moment both are known.
    ///
    /// This pin's drivers, not the net's, and the distinction only appears on a
    /// net whose component is larger than its statements: one driver wired to
    /// two inputs merges both inputs' nets, and the other input's drivers are
    /// then on this pin's net without ever having been wired to it. The wire
    /// still delivers them here — the net is one `Wire` — and a `FanIn` built
    /// from this list ignores them, which is the OR gate the silicon has on
    /// each input.
    fn sink(&self, _port: &str, _sources: &[WireId]) -> Option<SinkPin> {
        None
    }

    /// A typed handle this device publishes, for another device to hold.
    ///
    /// Answerable from the moment the device is constructed and for the rest of
    /// its life: the machine layer resolves these while binding, in declaration
    /// order, so a device must not require that it has been bound, realized or
    /// reset first. In practice the handle is allocated in `new` and handed out
    /// by `Arc::clone`.
    ///
    /// A handle is **wiring, not guest state**. It is never serialized, and it
    /// must survive [`reset`](Device::reset). A consumer that keeps one beside
    /// its address space rather than inside its architectural state gets that
    /// right by construction; one that keeps it in the state it replaces on
    /// reset silently unplugs itself the first time the machine reboots.
    ///
    /// This is the **only** route from one device to another's handle. Nearly
    /// every connection between two devices is a region, a wire or a clock
    /// domain, and those stay the way to do it; this covers the few that are
    /// none of the three — a shared counter, a cycle arbiter, a sample fetch.
    /// There were briefly three separate mechanisms for that job and they have
    /// been merged into this one, so a fourth is a design review rather than a
    /// commit.
    ///
    /// Defaults to publishing nothing.
    fn export(&self, _which: ExportId) -> Option<Export> {
        None
    }

    /// Take the output port for pin `port`.
    ///
    /// Called once per net the pin drives; a pin driving two nets is handed two
    /// sources and must drive both.
    ///
    /// # Errors
    ///
    /// If the device drives no such pin.
    fn connect(&self, port: &str, _source: WireSource) -> Result<()> {
        Err(Error::Config {
            at: port.to_string(),
            message: "this device drives no such pin".to_string(),
        })
    }

    /// The acknowledge handler this device offers on output pin `port`.
    ///
    /// **The device must own the `Arc`**, exactly as it owns the one behind a
    /// [`SinkPin`]: what reaches the sink is a `Weak`, so a handler built on
    /// the fly would arrive already dead.
    ///
    /// An interrupt controller returns one here; everything else returns
    /// `None`, which is the answer for a line that carries a level and nothing
    /// more. The realizer asks every driver on a net and hands what it gets to
    /// that net's sinks — see [`IntAck`] for why the vector travels with the
    /// wire rather than through a device handle.
    fn int_ack(&self, _port: &str) -> Option<Arc<dyn IntAck>> {
        None
    }

    /// Told what answers the acknowledge cycle on input pin `port`.
    ///
    /// A CPU with a vectored interrupt input keeps this and calls
    /// [`IntAck::acknowledge`] when it takes the interrupt. The reference is
    /// **weak**: the machine owns both devices, and a CPU that kept its
    /// controller alive would close a cycle nothing could drop.
    ///
    /// Called once per driver on the net, before reset and before the realize
    /// sweep — so a device may be handed **several**, and must keep them all:
    /// two 68000 controllers on different `IPL` pins are two calls, and one
    /// controller driving two pins of the same encoding is two calls naming the
    /// same object. [`IntAckHandlers`](crate::wire::IntAckHandlers) is
    /// that list, ready made.
    fn attach_int_ack(&self, _port: &str, _ack: Weak<dyn IntAck>) {}

    /// The DMA transfer interface this device offers on output pin `port`.
    ///
    /// A peripheral that raises `DRQ` returns one here; the realizer hands it
    /// to the controller that is the sink on that net. As with
    /// [`int_ack`](Device::int_ack), **the device must own the `Arc`** — what
    /// reaches the controller is a `Weak`.
    fn dma_peripheral(&self, _port: &str) -> Option<Arc<dyn DmaPeripheral>> {
        None
    }

    /// Told which peripheral raises `DRQ` on input pin `port`.
    ///
    /// A DMA controller keeps this and moves bytes through it when the channel
    /// is unmasked and the request arrives. Weak, for the same reason
    /// [`attach_int_ack`](Device::attach_int_ack) is.
    fn attach_dma_peripheral(&self, _port: &str, _peer: Weak<dyn DmaPeripheral>) {}

    /// The processor-side interface this device offers on output pin `port`.
    ///
    /// A controller that is *part of* a processor — an x86 local APIC, a GIC
    /// CPU interface — returns one here, and the realizer hands it to every
    /// sink on that net exactly as it hands out an
    /// [`int_ack`](Device::int_ack). [`LocalController`] says what travels
    /// along it and why a wire cannot carry it. As with `int_ack`, **the device
    /// must own the `Arc`**: what reaches the processor is a `Weak`.
    fn local_controller(&self, _port: &str) -> Option<Arc<dyn LocalController>> {
        None
    }

    /// Told which controller belongs to this processor, on input pin `port`.
    ///
    /// A CPU keeps this and asks it at each instruction boundary whether it has
    /// been sent an INIT or a Start-Up. Weak, for the same reason
    /// [`attach_int_ack`](Device::attach_int_ack) is.
    fn attach_local_controller(&self, _port: &str, _peer: Weak<dyn LocalController>) {}

    /// Announce the level `port` idles at — the realize sweep (§4.3).
    ///
    /// A device whose outputs idle low may ignore this, since a fresh net is
    /// already low. An inverter, or anything whose output is a function of its
    /// inputs, must drive here or the machine comes up inconsistent.
    fn announce(&self, _port: &str) {}

    /// Where a guest-virtual address lives, as a debugger asks it.
    ///
    /// Defaults to [`DebugTranslation::Identity`], which is the truth for every
    /// device that does not translate — including a CPU with no MMU and a CPU
    /// whose MMU is switched off. A core that *does* translate overrides this,
    /// and is then the only place in the machine that knows how.
    ///
    /// # This is a question, never an action
    ///
    /// A debugger read must not have side effects (`ROADMAP.md` §15 invariant
    /// 5), and that applies to the **table walk** as much as to the load it
    /// leads to. An implementation therefore must not set an accessed or dirty
    /// bit, must not fill the core's TLB, must not latch a fault status or a
    /// fault address, and must issue every descriptor read it makes with
    /// [`MemAttrs::DEBUG`](crate::space::MemAttrs::DEBUG) — a page table
    /// can sit under an MMIO region, and a walk that read it as the guest would
    /// is a debugger changing what it came to look at.
    ///
    /// It is a distinct entry point rather than a flag on the ordinary
    /// translation path precisely because a flag is a thing a caller forgets.
    ///
    /// # It answers "where", not "may I"
    ///
    /// The question is which physical address a virtual one is mapped to, and
    /// **nothing else**: no privilege level, no access kind, no permission
    /// check. A debugger is not the guest. One that could not show a page the
    /// guest may not read would be useless for exactly the cases people attach
    /// a debugger for, and one that could not write a read-only page could not
    /// patch a variable. Whether the resulting *physical* access is allowed
    /// stays the address space's business, which is where a refusal a debugger
    /// should respect actually lives.
    ///
    /// That is why this takes no [`MemAttrs`](crate::space::MemAttrs) and
    /// no access kind: there is no answer for them to change.
    fn debug_translate(&self, _va: u64) -> DebugTranslation {
        DebugTranslation::Identity
    }

    /// Whether this device forwards a level within one instant, with no state.
    ///
    /// Feeds the realize ordering: a cycle of *combinational* devices has no
    /// topological order and is rejected, while a cycle through a stateful one
    /// is an ordinary handshake (§4.3). A device is sequential until it says
    /// otherwise, which is the safe default — claiming to be combinational
    /// when you are not turns a legitimate handshake into a rejected machine.
    fn combinational(&self) -> bool {
        false
    }

    /// Whether the scheduler should hand this device execution budgets.
    ///
    /// True for a CPU, a DMA engine, a coprocessor. Such a device needs a clock
    /// domain, and realize refuses one without.
    fn is_runnable(&self) -> bool {
        false
    }

    /// Run until the budget is exhausted, and report what was consumed (§4.2).
    ///
    /// Takes `&self`: a device is shared, and holds its state behind interior
    /// mutability.
    ///
    /// # Per-call work, and what the threading modes do about it
    ///
    /// Several devices here do a fixed amount of work *per call* rather than
    /// per tick — a 16550 pumps its port once, an Apple 1 PIA releases one
    /// character — because the budget is not the currency the work is measured
    /// in. That makes **the number of scheduler calls guest-visible**, which is
    /// legitimate only for as long as that number is a function of the machine
    /// and not of the caller.
    ///
    /// Both facts still hold:
    ///
    /// * A round calls `run` **exactly once per runnable**, in every threading
    ///   mode. `ThreadingMode::Parallel` submits one job per runnable and joins
    ///   them; it does not slice a round into two passes. So the call count is
    ///   the same as `ThreadingMode::Deterministic`'s, and the additivity of
    ///   [`Machine::run_for`](crate::machine::Machine::run_for) (§11.6) — which
    ///   is exactly the property a second pass destroyed — is untouched.
    /// * A round's boundaries are a function of virtual time and machine state
    ///   alone, so the *set* of rounds does not depend on how a caller sliced
    ///   the run.
    ///
    /// What parallel mode does change is that this call may overlap a guest
    /// access to the same device. That is not a soundness problem — the
    /// critical sections here are the ordinary ones and the re-entrancy
    /// contract still applies — but the *interleaving* between the two is host
    /// timing, so the byte a UART hands over lands on a different guest cycle
    /// from run to run. That is the non-determinism §4.2 says this mode buys
    /// speed with, and it is confined to exactly the devices whose input was
    /// never deterministic in the first place: a host keystroke's arrival
    /// instant is a record/replay input (§4.5), not a computed one.
    ///
    /// A device whose per-call work is *not* of that kind — one where the call
    /// count is arithmetic the guest can observe, rather than the arrival of
    /// something from outside — should do the work per tick instead. There is
    /// no mode in which "how many times was I called" is a safe quantity to
    /// compute with.
    ///
    /// [`ThreadingMode::Parallel`]: crate::sched::ThreadingMode::Parallel
    /// [`ThreadingMode::Deterministic`]: crate::sched::ThreadingMode::Deterministic
    fn run(&self, _budget: Budget) -> Consumed {
        Consumed::default()
    }

    /// Whether this runnable device has nothing to do until a guest write to
    /// it says otherwise — see
    /// [`Runnable::idle`](crate::sched::Runnable::idle), which is where
    /// the contract is and what this answers for.
    ///
    /// A device that says `true` is not run in the round it was asked in and
    /// does not count as a second runnable on its crystal, so the processor
    /// beside it keeps its live view of the board's lazily advanced devices.
    /// `false` is always a correct answer.
    fn run_idle(&self) -> bool {
        false
    }

    /// Whether this runnable device is asleep, and for how many of its own
    /// ticks it is certain to stay so unless one of its inputs changes —
    /// see [`Runnable::parked`](crate::sched::Runnable::parked), which
    /// is where the contract is and what this answers for.
    ///
    /// Asked only of a device that coupled its cursor
    /// ([`TickCursor::couple`]). `None` is always a correct answer.
    fn run_parked(&self) -> Option<u64> {
        None
    }

    /// Told where to publish its own tick counter as it runs.
    ///
    /// A core that is sampled mid-budget — every CPU on a machine with a
    /// lazily-advanced PPU — writes its cycle count here on each cycle, so
    /// catch-up aims at the tick the access really happened on rather than at
    /// the start of the quantum (`ROADMAP.md` §4.2, and
    /// [`TickCursor`]). Called once, by the
    /// machine layer, for every runnable device; ignoring it is legitimate and
    /// costs only accuracy inside one quantum.
    fn attach_cursor(&self, cursor: TickCursor) {
        let _ = cursor;
    }

    /// An event this device posted has come due.
    ///
    /// Outward actions — driving a wire, starting a burst — go on `deferred`,
    /// which the caller drains the moment this returns (§4.7).
    fn event(&self, _token: u64, _deferred: &mut Deferred) {}

    // ---------------------------------------------------------------------
    // Lazily advanced devices — sync-on-access (`ROADMAP.md` §4.2).
    //
    // The queue handles *scheduled* behaviour; it cannot handle *sampled*
    // behaviour. A 6502 reads `$2002` at an arbitrary cycle and the PPU has to
    // be at exactly that dot. So a device may declare that it holds its own
    // tick and is caught up before it is touched, and the machine layer
    // registers it with the scheduler on its clock domain.
    //
    // Every method here takes `&self`, like the rest of the surface: a device
    // is shared and its state lives behind interior mutability. The scheduler's
    // `LazyDevice` takes `&mut self` instead, and the machine layer adapts
    // between the two — which is also where the `&mut` exclusivity that makes
    // `advance_to` non-re-entrant comes from.
    //
    // # What an implementation must guarantee
    //
    // [`current_tick`](Device::current_tick) and
    // [`next_event_tick`](Device::next_event_tick) are called with the
    // scheduler's slot lock held, at
    // [`LockRank::LEAF`](crate::sync::LockRank::LEAF) — the rank nothing
    // nests under. **Neither may take a lock**: publish the two numbers into
    // atomics as the device advances. `advance_to` is called with no lock held
    // at all, so it is free to take its own and to reach its own bus.
    // ---------------------------------------------------------------------

    /// Whether this device advances only when somebody looks at it.
    ///
    /// A device that says yes needs a clock domain, and realize refuses one
    /// without — its tick is counted in that domain and catch-up has no target
    /// otherwise.
    fn is_lazy(&self) -> bool {
        false
    }

    /// An existing domain for lazy catch-up when the device has no clock
    /// declaration of its own. The realizer asks once after binding.
    ///
    /// A peripheral may count ticks on a shared oscillator or a sibling's
    /// clock without adding a domain to the machine's saved clock tree.
    /// Return a handle from this machine's clock forest. A declared clock
    /// always takes precedence. This choice only affects lazy scheduling.
    fn lazy_domain(&self) -> Option<DomainId> {
        None
    }

    /// The tick, in the device's own clock domain, that it has simulated up to.
    ///
    /// Must not take a lock — see the note above.
    fn current_tick(&self) -> u64 {
        0
    }

    /// Simulate forward until [`current_tick`](Device::current_tick) reaches
    /// `tick`.
    ///
    /// Never called with a tick in the past, and never with any lock held, so
    /// an implementation may take its own state lock and reach its own bus.
    /// Running backwards is a no-op, not an error.
    fn advance_to(&self, tick: u64) {
        let _ = tick;
    }

    /// The device's own next internal event, if it has one.
    ///
    /// Catch-up never crosses it: past that tick the device's behaviour
    /// changes, and simulating through it in one step would compute the wrong
    /// answer. It is also what the scheduler bounds a round by, so that a
    /// CPU is not let run thousands of cycles past the dot an NMI was raised
    /// on. `None` means "nothing pending" and catch-up runs to the present.
    ///
    /// **Must be strictly greater than [`current_tick`](Device::current_tick)**
    /// or catch-up makes no progress and the device stalls where it stands.
    /// Must not take a lock — see the note above.
    fn next_event_tick(&self) -> Option<u64> {
        None
    }

    /// The first tick at which a read of this device may answer differently
    /// with no access made in between, if that comes **before**
    /// [`next_event_tick`](Device::next_event_tick): a change nothing needs
    /// the scheduler to stop at, because every read catches the device up
    /// to its reader first (and `advance_to` may cross it in one step).
    ///
    /// `st.rng` is the case: its next word only sets `SR.DRDY` while its
    /// interrupt is off, so it is no event, and a round need not end at
    /// every word. But a register a device calls steady
    /// ([`MemOps::steady_read`](crate::space::MemOps::steady_read))
    /// stays so only until this tick, and an idle skip of a loop polling it
    /// ([`core::idle`](crate::idle)) stops short of it, as it stops
    /// short of an event — `TickCursor::next_device_event`.
    ///
    /// The default is the next event, which is right for every device
    /// whose every change is one. Must not take a lock, as above.
    fn next_read_change_tick(&self) -> Option<u64> {
        self.next_event_tick()
    }

    /// Whether this device has to be caught up on **every** cycle of whatever
    /// is running, rather than only at its own next event.
    ///
    /// [`next_event_tick`](Device::next_event_tick) is enough for a device
    /// whose outputs change only at instants it can name. It is not enough for
    /// one whose output is *sampled* continuously by a core it does not know
    /// about: the NES PPU drives `/NMI`, the 6502 looks at that pin once per
    /// CPU cycle, and whether the pin was up or down on a given cycle is a
    /// question with a different answer three dots later. A device that says
    /// yes is caught up from inside the core's own cycle loop
    /// ([`TickCursor`]), which costs a catch-up
    /// per cycle and buys dot-exact sampling.
    ///
    /// Default false, because most lazily-advanced devices are read rather than
    /// watched, and the ones that are read are caught up by the access itself.
    fn sampled_every_cycle(&self) -> bool {
        false
    }

    /// Whether a scheduler round's close may leave this device where it
    /// stands while nothing reaches it and no event of its own is due,
    /// rather than catch it up every round.
    ///
    /// Saying yes is three promises, which
    /// [`Scheduler::sync_lazy_devices`](crate::sched::Scheduler::sync_lazy_devices)
    /// spells out: `advance_to` short of the next event changes nothing
    /// outside the device that anything can see without catching it up
    /// first; two catch-ups compose into one; and the next event
    /// moves only through the device's own handle or link, or
    /// [`LazyHandle::event_moved`]. The third is asserted in debug builds.
    ///
    /// Default false — caught up at every round's close, as every device
    /// always was — so a device that says nothing keeps that behaviour.
    fn quiet_between_events(&self) -> bool {
        false
    }

    /// Told the handle that catches this device up.
    ///
    /// This is how sync-on-access reaches the code that answers an access:
    /// `MemOps::read` takes `&self` and runs several frames below whoever owns
    /// the scheduler, so the device keeps the handle and calls
    /// [`LazyHandle::sync`] at the top of its own read and write paths. Called
    /// once, by the machine layer, after the device is registered.
    ///
    /// A device that is not lazy never gets one.
    fn attach_lazy(&self, handle: LazyHandle) {
        let _ = handle;
    }

    /// Told how to re-rate a clock domain — the clock-control seam.
    ///
    /// A clock controller — `st.rcc`, and every PLL after it — computes what
    /// its outputs are worth from inside `MemOps::write`, several frames below
    /// whoever owns the forest. This is the route from there to the time model:
    /// the device keeps the handle, asks it for a new rating whenever its
    /// outputs move, and the scheduler applies the request at its next
    /// boundary. See [`ClockControl`] for the rule and for what happens to the
    /// ticks already counted.
    ///
    /// Handed to every device the machine registers, because a device that does
    /// not override this never learns it exists. Overriding it is the whole of
    /// opting in; a device that drives a clock must also be told **which**
    /// domains are its outputs, and that is the machine file's business, not
    /// this method's.
    ///
    /// Called once, by the machine layer, after the device is registered — so
    /// after `bind`, which is where a device learns its peers' domains.
    fn attach_clock_control(&self, control: Arc<ClockControl>) {
        let _ = control;
    }
}

/// What a `/RDY`-style arbiter does with the cycle *after* the one a core has
/// just charged.
///
/// The three outcomes are the three things a halted 6502's bus can be doing,
/// and keeping them apart is the whole point: a stolen cycle is invisible to
/// the core's own address, while a held one repeats the core's read on the bus
/// where devices can see it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arbitration {
    /// Nothing is pending. The core keeps the bus.
    Release,
    /// The arbiter is holding the core but is not driving the bus itself, so
    /// the core's own read happens again and is externally visible — which is
    /// how a DMA's halt and alignment cycles clock a NES controller port or
    /// advance `$2007`.
    Hold,
    /// The arbiter held the core for the cycle it has just charged and is
    /// letting go now.
    ///
    /// The difference from [`Arbitration::Release`] is one cycle: the read the
    /// core just made was a *halt* cycle, so it has to make it again, and the
    /// core loses exactly one cycle and no more. A DMA that is scheduled and
    /// then withdrawn before it can do anything — the NES's aborted DMC fetch —
    /// costs precisely this.
    Halted,
    /// The arbiter drove the bus this cycle, leaving this byte on it. The core
    /// charges a cycle, makes no access of its own, and takes the byte into its
    /// own data-bus latch — a DMA cycle is a bus cycle, and the next open-bus
    /// read the core makes answers with whatever the DMA left there.
    Steal(u8),
}

/// A bus master that can stop a core mid-instruction: the `/RDY` pin.
///
/// A cycle-stealing DMA unit is not a device that runs on its own schedule —
/// it runs *instead of* the core, cycle by cycle, and what it does to the bus
/// on each of those cycles is guest-visible. So the core consults its arbiter
/// after every bus cycle it charges, and the arbiter answers with what happens
/// to the next one.
///
/// The core may only be halted on a **read**: that is a property of the 6502's
/// `/RDY` input and of every part that copies it, and it is why `write` is a
/// parameter rather than something the arbiter has to infer. An arbiter that
/// wants the bus during a write cycle says [`Arbitration::Release`] and asks
/// again next cycle.
///
/// # Sources
///
/// NESdev wiki, [DMA](https://www.nesdev.org/wiki/DMA): "the 6502 core repeats
/// the last read cycle indefinitely, making no forward progress nor handling
/// interrupts", and "the CPU only permits halting during read cycles".
pub trait CycleGate: Send + Sync + fmt::Debug {
    /// Consulted after every bus cycle a core charges.
    ///
    /// `cycle` is the core's own cycle counter *after* that cycle, `held` is
    /// the address the core is driving, `bus` is the byte the core last left on
    /// the data bus — an arbiter that reads an undecoded address gets it back —
    /// and `write` says whether the cycle was a write.
    fn arbitrate(&self, cycle: u64, held: u64, bus: u8, write: bool) -> Arbitration;
}

/// A device that performs its own accesses: DMA engines, bus masters, host
/// controllers, and every CPU.
///
/// A device that can only *respond* cannot model NES OAM DMA, an 8237, a PCI
/// bus master, virtio descriptor fetch, or a USB controller walking transfer
/// rings — which is most devices from the PC phase onward, and two in the NES.
/// The requester id travels in `MemAttrs` so an IOMMU can translate it.
pub trait Initiator {
    /// This initiator's identity, as it appears in `MemAttrs::requester`.
    fn requester(&self) -> RequesterId;
}

/// An action a device wants performed *after* its handler returns.
///
/// The payload is deliberately a closure rather than an enum of known actions:
/// the core must not know what devices exist (invariant 1), and a DMA burst, a
/// wire change and a remap have nothing in common but their timing.
type Action = Box<dyn FnOnce() + Send>;

/// The deferred-action queue that makes the re-entrancy contract workable.
///
/// A handler that needs to act outward — start a DMA burst, drop an interrupt
/// line, remap a BAR — pushes the action here instead of doing it inline. The
/// caller drains the queue once the handler has returned and its critical
/// section is released.
///
/// This is what turns re-entrancy from an accident into a decision. Without it,
/// the same code deadlocks under the `native-std` sync backend and panics under
/// `single`, which is a miserable way to discover a design problem.
#[derive(Default)]
pub struct Deferred {
    actions: Vec<Action>,
    /// Set while [`drain`](Deferred::drain) is running, so an action that
    /// defers further work is queued rather than recursing.
    draining: bool,
}

impl fmt::Debug for Deferred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Deferred")
            .field("pending", &self.actions.len())
            .field("draining", &self.draining)
            .finish()
    }
}

impl Deferred {
    /// An empty queue.
    pub fn new() -> Deferred {
        Deferred {
            actions: Vec::new(),
            draining: false,
        }
    }

    /// Queue an action to run once the current handler has returned.
    pub fn push(&mut self, action: impl FnOnce() + Send + 'static) {
        self.actions.push(Box::new(action));
    }

    /// Whether anything is queued.
    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    /// How many actions are queued.
    pub fn len(&self) -> usize {
        self.actions.len()
    }

    /// Run every queued action, in the order they were pushed.
    ///
    /// Actions queued *by* an action run in the same drain, after the ones
    /// already present — the queue is drained iteratively rather than
    /// recursively, so a device that defers work from a deferred action costs
    /// no stack. Returns the number of actions run.
    ///
    /// Re-entering `drain` is a no-op returning zero, which keeps a nested call
    /// from running actions out of order.
    pub fn drain(&mut self) -> usize {
        if self.draining {
            return 0;
        }
        self.draining = true;
        let mut ran = 0;
        // Not a `for` over `actions`: an action may push more, and those must
        // run in this drain rather than being stranded until the next one.
        while !self.actions.is_empty() {
            let batch = ::core::mem::take(&mut self.actions);
            for action in batch {
                action();
                ran += 1;
            }
        }
        self.draining = false;
        ran
    }
}

/// A request to reset the whole machine, warm.
///
/// Most boards reset a processor by pulsing its reset pin, and that is right
/// for a reset button wired to one core. It is wrong for the chip that resets
/// a whole SoC — a supervisor, a companion microcontroller, a watchdog on the
/// board — because on silicon every peripheral goes back to its reset state
/// with the processor while memory keeps its contents, and a pin reaches only
/// the core. A device that is such a chip takes this handle from
/// [`RealizeCtx::machine_reset`] and calls [`request`](MachineReset::request);
/// the machine resets every device with [`ResetKind::Warm`] — or, for a power
/// controller bringing the supply back
/// ([`request_wake`](MachineReset::request_wake)), [`ResetKind::Wake`] — at the
/// next quantum boundary, in declaration order, exactly as
/// [`Machine::reset`](crate::machine::Machine::reset) does. A request filed by
/// a processor's own instruction ends that processor's round there, so the
/// boundary is the instant it was asked for
/// ([`request`](MachineReset::request)).
///
/// It meets the machine through the table private to that one machine
/// ([`RealizeCtx::machine_objects`]) as a
/// [rendezvous](crate::hosts::HostKind::rendezvous): nothing
/// non-deterministic crosses it, and the boundary it acts at is a function of
/// virtual time alone. Not the build's host-object table: two machines built
/// from one set of options share that one, and a reset one of them asked for
/// would be taken by whichever ran its quantum boundary first.
#[derive(Debug, Default)]
pub struct MachineReset {
    /// The deepest reset owed: 0 none, 1 warm, 2 wake.
    pending: crate::sync::AtomicU32,
    /// Warm resets owed to one chip of the machine rather than all of it,
    /// as instance-path prefixes, in the order they were asked for.
    scopes: crate::sync::Mutex<Vec<String>>,
    /// What ends the executing runnable's turn when a request is filed, so
    /// the reset lands at the instruction that asked for it rather than up
    /// to a quantum later. Installed by the machine once it has a scheduler
    /// ([`MachineReset::end_turns_with`]); `None` for a request nobody runs.
    ender: crate::sync::Mutex<Option<crate::sched::TurnEnder>>,
}

impl MachineReset {
    /// The kind the request is filed under.
    pub const KIND: crate::hosts::HostKind = crate::hosts::HostKind::rendezvous("machine-reset");

    /// The one request filed in `hosts`, creating it on first mention.
    ///
    /// A device reaches its machine's through [`RealizeCtx::machine_reset`];
    /// this is for a test that holds the table it built a device against.
    ///
    /// # Errors
    ///
    /// If another kind of host object holds the name.
    pub fn open(hosts: &HostObjects) -> Result<Arc<MachineReset>> {
        hosts.open(Self::KIND, "machine", MachineReset::default)
    }

    /// Ask for a warm reset of the whole machine at the next quantum boundary.
    ///
    /// Asked from inside a deterministic round — a reset controller's input
    /// pulsed by the instruction that wrote `SYSRESETREQ` — the round ends
    /// at that instruction, so the boundary the reset is taken at is the
    /// instant it was asked for: no processor executes past a reset of the
    /// whole part, and none fetches a reset vector before every device,
    /// the boot-mapping ones among them, has been reset.
    pub fn request(&self) {
        self.pending.fetch_max(1, crate::sync::Ordering::AcqRel);
        self.end_turn();
    }

    /// Ask for a [`ResetKind::Wake`] of the whole machine at the next quantum
    /// boundary: what a power controller raises when the supply it switched
    /// off comes back. It outranks a warm request made in the same quantum —
    /// a part that both lost power and was asked to reset has lost power.
    pub fn request_wake(&self) {
        self.pending.fetch_max(2, crate::sync::Ordering::AcqRel);
        self.end_turn();
    }

    /// Ask for a warm reset of one chip at the next quantum boundary: every
    /// device whose instance path begins with `scope`, and nothing else.
    ///
    /// What a pin that resets a whole chip raises when the chip is one of
    /// several on the board — an STM32's NRST pad, driven by the other
    /// microcontroller — where [`request`](MachineReset::request) would reset
    /// the chip doing the driving as well. `scope` is the instance prefix
    /// with its dot (`"gpu."`, `"board.copro."`); a device gets its own from
    /// [`RealizeCtx::path`] with [`scope_of`](MachineReset::scope_of). An
    /// empty scope is the whole machine and is filed as
    /// [`request`](MachineReset::request).
    ///
    /// A whole-machine request taken at the same boundary covers it; scoped
    /// ones otherwise run in the order they were asked for.
    pub fn request_scope(&self, scope: &str) {
        if scope.is_empty() {
            self.request();
            return;
        }
        {
            let mut scopes = self.scopes.lock();
            if !scopes.iter().any(|s| s == scope) {
                scopes.push(String::from(scope));
            }
        }
        self.end_turn();
    }

    /// Have every request end the turn of the runnable executing when it is
    /// filed ([`TurnEnder`](crate::sched::TurnEnder)), so the
    /// boundary that takes it is the instant it was asked for. The machine
    /// installs its scheduler's when it is assembled.
    pub fn end_turns_with(&self, ender: crate::sched::TurnEnder) {
        *self.ender.lock() = Some(ender);
    }

    /// End the executing turn, if the machine installed the means. Cloned
    /// out first, so the readers' leaf is never taken under this lock.
    fn end_turn(&self) {
        let ender = self.ender.lock().clone();
        if let Some(ender) = ender {
            ender.end_executing();
        }
    }

    /// The scope a device at instance path `path` belongs to: everything up
    /// to and including the last dot, or `""` at the top level.
    ///
    /// `gpu.rcc` is in `gpu.`, `board.copro.rcc` in `board.copro.`, and
    /// `rcc` — a chip that is the whole machine — in the machine itself.
    #[must_use]
    pub fn scope_of(path: &str) -> &str {
        path.rfind('.').map_or("", |dot| &path[..=dot])
    }

    /// The scoped resets owed, clearing them. The machine's side; see
    /// [`request_scope`](MachineReset::request_scope).
    pub fn take_scopes(&self) -> Vec<String> {
        ::core::mem::take(&mut *self.scopes.lock())
    }

    /// The reset owed, clearing it. The machine's side.
    pub fn take(&self) -> Option<ResetKind> {
        match self.pending.swap(0, crate::sync::Ordering::AcqRel) {
            0 => None,
            1 => Some(ResetKind::Warm),
            _ => Some(ResetKind::Wake),
        }
    }
}

/// What a device is handed during [`Device::realize`].
///
/// Holds the instance's identity and its deferred queue. Access to address
/// spaces, the clock forest and wires is added as the machine assembly layer
/// lands; realize is where those connections are made, so this is the type that
/// grows.
#[derive(Debug)]
pub struct RealizeCtx<'a> {
    path: &'a str,
    requester: RequesterId,
    deferred: &'a mut Deferred,
    hosts: &'a HostObjects,
    /// The table private to the machine being built; `None` falls back to
    /// `hosts`.
    machine: Option<&'a HostObjects>,
}

impl<'a> RealizeCtx<'a> {
    /// Build a context for the instance at `path`.
    pub fn new(
        path: &'a str,
        requester: RequesterId,
        deferred: &'a mut Deferred,
        hosts: &'a HostObjects,
    ) -> Self {
        RealizeCtx {
            path,
            requester,
            deferred,
            hosts,
            machine: None,
        }
    }

    /// Realize as part of the machine whose private table is `machine`.
    ///
    /// The realizer makes one such table per build and hands it to every
    /// context; see [`RealizeCtx::machine_objects`].
    #[must_use]
    pub fn with_machine_objects(mut self, machine: &'a HostObjects) -> Self {
        self.machine = Some(machine);
        self
    }

    /// The instance path of the device being realized (`cpu`, `pci.0.nvme`).
    ///
    /// This is the snapshot chunk key (`ROADMAP.md` §4.5), so it is stable for
    /// the life of the machine.
    pub fn path(&self) -> &str {
        self.path
    }

    /// This device's requester id, for accesses it initiates.
    pub fn requester(&self) -> RequesterId {
        self.requester
    }

    /// The build's host objects.
    ///
    /// The same table `new(props)` acquired ports and pads from
    /// ([`core::hosts`](crate::hosts)), reachable here for the other half
    /// of the problem: **announcing** yourself into something a sibling will
    /// read. That is an outward action and belongs in this phase, which is why
    /// `dev::riscv::dt` publishes its device-tree describer from here and not
    /// from a constructor.
    pub fn hosts(&self) -> &'a HostObjects {
        self.hosts
    }

    /// The table private to the machine being realized: what its devices
    /// share with each other and with nothing outside it — the machine's reset
    /// request, its device-tree publications. The counterpart of
    /// [`Props::machine_host`](crate::props::Props::machine_host).
    ///
    /// A context built without one ([`RealizeCtx::new`] alone, as a unit test
    /// does) answers with [`hosts`](RealizeCtx::hosts), so a test holding one
    /// table meets the device from both ends.
    pub fn machine_objects(&self) -> &'a HostObjects {
        self.machine.unwrap_or(self.hosts)
    }

    /// The machine's reset request: what a device holds to reset the **whole
    /// machine** rather than one processor. Each built machine has its own.
    ///
    /// # Errors
    ///
    /// If another kind of host object holds the name, which is a bug in this
    /// file.
    pub fn machine_reset(&self) -> Result<Arc<MachineReset>> {
        MachineReset::open(self.machine_objects())
    }

    /// Queue an action to run after realize completes.
    pub fn defer(&mut self, action: impl FnOnce() + Send + 'static) {
        self.deferred.push(action);
    }

    /// A realize-time failure that names the instance.
    ///
    /// "cannot map at 0x2000" is unactionable in a machine with forty devices;
    /// the path is what makes it a bug report.
    pub fn error(&self, message: impl Into<String>) -> Error {
        Error::Config {
            at: String::from(self.path),
            message: message.into(),
        }
    }
}

#[cfg(test)]
mod tests;
