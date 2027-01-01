//! Device classes the description language ships with.
//!
//! CPU and device crates provide feature-gated models. The framework
//! provides the classes needed by every machine description. For example,
//! `ram` is a block of bytes with an address, and every machine in
//! every catalog needs one. `ROADMAP.md` §5's own worked example opens with
//! `object wram "ram" { size = 2K }`, so a build that can parse that example
//! and then cannot realize it has a hole in it.
//!
//! `rom` is the same argument for read-only memory. Boards that ship one today
//! each carry their own class — `beneater.rom` under `dev-wdc`, `riscv.loader`
//! under `dev-riscv` — because each does something board-specific with the
//! image. A board that wants nothing board-specific, just "these bytes, at this
//! address, that the guest cannot write", had to invent a class to say so, and
//! that is ceremony of exactly the kind this module exists to avoid.
//!
//! `clock` is the same argument again, for time rather than for bytes. A
//! machine file names a clock domain by naming an object, which leaves
//! `SYSCLK`, `HCLK` and `PCLK1` — nodes of the tree that are not peripherals —
//! with nothing to be named by, and so leaves a clock controller's `sysclk = …`
//! with nothing to point at.
//!
//! `gnd` and `vcc` ([`Rail`]) go one step further: they are not even classes.
//! Ground is the far side of every push-button on every board and nothing
//! drives it, so it is a net the language has rather than an object a file
//! declares.
//!
//! These live here rather than in `dev/` for two reasons: they are always
//! compiled, like the language itself, and they are described entirely by
//! `core::space` and `core::clock` — no device model is involved, and inventing
//! a `dev-memory` feature to hold one region would be ceremony.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::device::{Device, DeviceClass, PropertySpec, RealizeCtx, ResetKind};
use crate::error::{Error, Result};
use crate::machine::realize::{BindCtx, Bindings, Instance};
use crate::machine::validate::{ClassSchema, PropSchema};
use crate::props::{Props, ValueKind};
use crate::rand::{derive_seed, draw};
use crate::registry::Registry;
use crate::space::{RamStore, Region, RegionRef, RomStore, RomWrite};
use crate::state::{ChunkReader, ChunkWriter, Source};
use crate::sync::{AtomicU64, Ordering};

/// The class name a machine file writes.
const RAM_CLASS_NAME: &str = "ram";

/// And the one for read-only memory.
const ROM_CLASS_NAME: &str = "rom";

/// And the one for a bare node in the clock forest.
const CLOCK_CLASS_NAME: &str = "clock";

/// What a `ram` object holds when power comes up.
///
/// Configuration rather than state: a snapshot carries the bytes, and the
/// machine file says which of these produced them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PowerOn {
    /// Every byte zero — the default, and what every board had before there
    /// was a choice.
    Zero,
    /// A deterministic pseudo-random pattern from the board's `seed` and this
    /// object's instance path.
    Pattern,
}

/// The words `power-on` accepts, in the order a diagnostic lists them.
const POWER_ON_VALUES: &[&str] = &["zero", "pattern"];

/// Read/write memory: `size` bytes, mapped wherever a `map` statement puts it.
///
/// Not a device model — there is no chip called "RAM" — but it is a device as
/// far as the machine graph is concerned: it publishes one region, it is
/// snapshotted, and a power-on reset sets its content; a warm reset leaves it
/// alone.
///
/// # Power-on content
///
/// `power-on = "zero"` (the default) clears it. `power-on = "pattern"` fills
/// it instead with a SplitMix64 stream ([`crate::rand::draw`]) seeded
/// from `seed` mixed with the instance path
/// ([`crate::rand::derive_seed`]), so a run replays exactly and two
/// objects on one board hold different bytes. That is the hardware-faithful
/// choice for an SRAM: a cell's power-up state is not defined (RM0433 gives
/// the STM32H7's SRAMs no reset value, and its RAMECC chapter has software
/// initialise a RAM before reading it), and firmware that reads memory it
/// never wrote sees zeroes on a zero-filled model and something else on a
/// unit. Word `n` of the stream lands at byte `8 * n`, least significant byte
/// first, whatever the guest's endianness — the pattern is noise, not a value.
///
/// The fill happens at every power-on reset (cold, and a wake from a state
/// that removed power), never at a warm one — an SRAM keeps its content
/// across a system reset, which is what lets a guest's reset handler tell the
/// two apart. A patterned object writes every byte, so all of it becomes
/// resident on the host; a zero-filled one costs nothing until touched.
#[derive(Debug)]
pub struct Ram {
    store: Arc<RamStore>,
    region: RegionRef,
    power_on: PowerOn,
    /// The board's `seed` property, as written.
    seed: u64,
    /// `seed` mixed with the instance path at realize; until then (a test
    /// that never realizes) with the empty path.
    pattern_seed: AtomicU64,
}

impl Ram {
    /// Allocate `size` bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Property`] if `size` is missing, is not a byte count, if
    /// `power-on` is not one of its words, or if a property nothing here
    /// accepts was given.
    pub fn new(props: &Props) -> Result<Ram> {
        let mut r = props.reader();
        let size = r.require_size("size")?;
        let power_on = match r.or_enum("power-on", "zero", POWER_ON_VALUES)? {
            "pattern" => PowerOn::Pattern,
            _ => PowerOn::Zero,
        };
        let seed: u64 = r.or("seed", 0u64)?;
        r.finish()?;
        if size == 0 {
            return Err(Error::Property(alloc::string::String::from(
                "property `size`: a ram object with no bytes in it cannot be mapped",
            )));
        }
        // Fallibly: `size` is the user's number, and one digit too many in a
        // machine file is a mistyped property, not a reason to abort.
        let store = RamStore::try_new(size)
            .map_err(|e| Error::Property(alloc::format!("property `size`: {e}")))?;
        let store = Arc::new(store);
        let region = Arc::new(Region::ram("ram", Arc::clone(&store)));
        Ok(Ram {
            store,
            region,
            power_on,
            seed,
            pattern_seed: AtomicU64::new(derive_seed(seed, "")),
        })
    }

    /// Mix `seed` with the instance path `path`, as [`Device::realize`] does;
    /// a test that is not building a machine calls it directly. Takes effect
    /// at the next power-on reset.
    pub fn seed_from_path(&self, path: &str) {
        self.pattern_seed
            .store(derive_seed(self.seed, path), Ordering::Relaxed);
    }

    /// The backing store, for a test or a debugger that wants the bytes.
    #[must_use]
    pub fn store(&self) -> &Arc<RamStore> {
        &self.store
    }

    /// How many bytes it holds.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.store.len()
    }

    /// Whether it holds none — it never does; `new` refuses a zero size.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store.len() == 0
    }
}

impl Device for Ram {
    fn class(&self) -> &'static DeviceClass {
        &RAM_CLASS
    }

    fn realize(&self, ctx: &mut RealizeCtx<'_>) -> Result<()> {
        // Nothing outward: a `map` statement places the region, and the
        // realizer does that after every device has realized. The path is
        // what makes two patterned objects on one board differ.
        self.seed_from_path(ctx.path());
        Ok(())
    }

    fn reset(&self, kind: ResetKind) {
        // Power sets memory; a reset line does not. That is what makes a
        // "did we come from power-on?" check in a guest's reset handler work.
        if kind.is_power_on() {
            let _ = match self.power_on {
                PowerOn::Zero => self.store.fill(0, self.store.len(), 0),
                PowerOn::Pattern => {
                    let seed = self.pattern_seed.load(Ordering::Relaxed);
                    self.store.fill_with(0, self.store.len(), |n| draw(seed, n))
                }
            };
        }
    }

    fn diagnostics(&self) -> alloc::vec::Vec<crate::Diagnostic> {
        alloc::vec![
            crate::Diagnostic::new("bytes", self.len()),
            crate::Diagnostic::new("page_bytes", self.store.page_size()),
            crate::Diagnostic::new("dirty_pages", self.store.dirty_page_count()),
        ]
    }

    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        let len = usize::try_from(self.store.len())
            .map_err(|_| Error::State(alloc::string::String::from("ram larger than this host")))?;
        w.write_bytes_with(len, |dst| Ok(self.store.read_at(0, dst)?))
    }

    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        let bytes: &[u8] = r.read_bytes()?;
        if bytes.len() as u64 != self.store.len() {
            return Err(Error::State(alloc::format!(
                "snapshot has {} byte(s) of ram, this object has {}",
                bytes.len(),
                self.store.len()
            )));
        }
        self.store.write_at(0, bytes)?;
        Ok(())
    }

    fn region(&self, name: &str) -> Option<RegionRef> {
        // Only the whole thing: `map cpubus 0 size 2K = wram`, or
        // `mirror(wram)`. A named sub-window is what `alias()` is for.
        name.is_empty().then(|| Arc::clone(&self.region))
    }
}

impl Instance for Ram {}

// ---------------------------------------------------------------------------
// rom
// ---------------------------------------------------------------------------

/// Read-only memory: `size` bytes, optionally initialised from a media slot.
///
/// The generic counterpart to [`Ram`], and the reason a board with a firmware
/// image no longer needs a class of its own. `image` names a media slot the
/// caller binds (`--media firmware=fw.bin`), exactly as `rom = "cart"` does for
/// a NES cartridge; an unbound `image` is legal and leaves the ROM filled
/// with `fill` (zero unless the board says otherwise), which is a board whose
/// socket is empty. `fill = 0xff` is an erased or unprogrammed part — an OTP
/// block, a blank EPROM — and the part of the ROM an image too short for it
/// leaves uncovered reads the same.
///
/// A write is **dropped**, not faulted: that is what a ROM on a bus does, and a
/// guest that stores to one gets no bus error from real silicon either. A board
/// that wants a fault maps it into a space whose `unassigned` policy says so.
#[derive(Debug)]
pub struct Rom {
    store: Arc<RomStore>,
    region: RegionRef,
}

impl Rom {
    /// Allocate `size` bytes and copy in whatever `image` was bound to.
    ///
    /// # Errors
    ///
    /// [`Error::Property`] if `size` is missing or a property nothing here
    /// accepts was given; [`Error::Config`] if the bound image does not fit.
    pub fn new(props: &Props) -> Result<Rom> {
        let mut r = props.reader();
        let size = r.require_size("size")?;
        let image = r
            .optional_media("image")?
            .map(crate::props::Media::to_bytes);
        let fill = r.or_range("fill", 0u64, 0..=0xff)? as u8;
        r.finish()?;
        if size == 0 {
            return Err(Error::Property(alloc::string::String::from(
                "property `size`: a rom object with no bytes in it cannot be mapped",
            )));
        }
        let mut bytes = alloc::vec![fill; usize::try_from(size).map_err(|_| {
            Error::Property(alloc::string::String::from(
                "property `size`: a rom larger than this host's address space",
            ))
        })?];
        if let Some(image) = image {
            if image.len() as u64 > size {
                return Err(Error::Config {
                    at: alloc::string::String::from(ROM_CLASS_NAME),
                    message: alloc::format!(
                        "the bound image is {} byte(s) and the rom is {size}",
                        image.len()
                    ),
                });
            }
            bytes[..image.len()].copy_from_slice(&image);
        }
        let store = Arc::new(RomStore::new(bytes));
        // `RomWrite::Ignore`: a store to a ROM is dropped on the bus, which is
        // what the hardware does and what a guest's own diagnostics expect.
        let region = Arc::new(Region::rom("rom", Arc::clone(&store), RomWrite::Ignore));
        Ok(Rom { store, region })
    }

    /// The backing store, for a test or a debugger that wants the bytes.
    #[must_use]
    pub fn store(&self) -> &Arc<RomStore> {
        &self.store
    }

    /// How many bytes it holds.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.store.len()
    }

    /// Whether it holds none — it never does; `new` refuses a zero size.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store.len() == 0
    }
}

impl Device for Rom {
    fn class(&self) -> &'static DeviceClass {
        &ROM_CLASS
    }

    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }

    fn reset(&self, _kind: ResetKind) {
        // Nothing to do: the contents never change.
    }

    // No `save`/`load`, deliberately. The contents are the image the caller
    // bound, and a snapshot that carried them would store the ROM in every save
    // state (`ROADMAP.md` §4.5) — the same reasoning `dev::wdc::rom` gives.

    fn region(&self, name: &str) -> Option<RegionRef> {
        name.is_empty().then(|| Arc::clone(&self.region))
    }
}

impl Instance for Rom {}

/// The `rom` device class.
pub static ROM_CLASS: DeviceClass = DeviceClass {
    name: ROM_CLASS_NAME,
    version: 1,
    summary: "read-only memory: a block of bytes from a media slot, writes dropped",
    properties: &[
        PropertySpec {
            name: "size",
            kind: ValueKind::Size,
            required: true,
            summary: "how many bytes, as in `size = 64K`",
        },
        PropertySpec {
            name: "image",
            kind: ValueKind::Media,
            required: false,
            summary: "the media slot holding the contents, as in `image = \"firmware\"`",
        },
        PropertySpec {
            name: "fill",
            kind: ValueKind::Uint,
            required: false,
            summary: "the byte every location holds that `image` does not cover (default 0; \
                      `0xff` for an erased or unprogrammed part)",
        },
    ],
    construct: |props| Ok(Box::new(Rom::new(props)?)),
};

/// What the validator should know about `rom`.
#[must_use]
pub fn rom_schema() -> ClassSchema {
    ClassSchema::new(ROM_CLASS_NAME)
        .prop(PropSchema::new("size", ValueKind::Size).required())
        .prop(PropSchema::new("image", ValueKind::Media))
        .prop(PropSchema::new("fill", ValueKind::Uint).range(0, 0xff))
        .region("")
}

/// The `ram` device class.
pub static RAM_CLASS: DeviceClass = DeviceClass {
    name: RAM_CLASS_NAME,
    version: 1,
    summary: "read/write memory: a block of bytes a `map` statement places",
    properties: &[
        PropertySpec {
            name: "size",
            kind: ValueKind::Size,
            required: true,
            summary: "how many bytes, as in `size = 2K`",
        },
        PropertySpec {
            name: "power-on",
            kind: ValueKind::Str,
            required: false,
            summary: "what a power-on reset leaves in it: \"zero\" (default) or \"pattern\", \
                      a deterministic pseudo-random fill from `seed` and the instance path — \
                      the hardware-faithful choice for an SRAM, whose power-up content is \
                      undefined. A warm reset keeps the content either way",
        },
        PropertySpec {
            name: "seed",
            kind: ValueKind::Uint,
            required: false,
            summary: "the board's seed, as in `seed = seed`, for `power-on = \"pattern\"` \
                      (default 0)",
        },
    ],
    construct: |props| Ok(Box::new(Ram::new(props)?)),
};

/// What the validator should know about `ram`.
#[must_use]
pub fn ram_schema() -> ClassSchema {
    ClassSchema::new(RAM_CLASS_NAME)
        .prop(PropSchema::new("size", ValueKind::Size).required())
        .prop(PropSchema::new("power-on", ValueKind::Str).values(POWER_ON_VALUES))
        .prop(PropSchema::new("seed", ValueKind::Uint))
        .region("")
}

// ---------------------------------------------------------------------------
// clock — a named node in the oscillator forest
// ---------------------------------------------------------------------------

/// A node in the clock forest and nothing else.
///
/// A machine file names a clock domain by naming an object: `clock = hse * 21`
/// creates a domain, and `clock = cpu / 4` hangs one off another object's. That
/// is enough while every rate is fixed at build time, and not enough the moment
/// a controller has to *drive* a rate: `SYSCLK`, `HCLK` and `PCLK1` are not
/// peripherals, so there was no object to name them with and nothing for
/// `st.rcc`'s `sysclk = …` to point at.
///
/// This is that object. It has no registers, no state, no reset behaviour and
/// no ports — it exists so a tree can be written the way the reference manual
/// draws it:
///
/// ```text
/// object sysclk "clock" { clock = hse * 21 }
/// object hclk   "clock" { clock = sysclk }
/// object pclk1  "clock" { clock = hclk / 4 }
/// object tim2   "st.tim" { clock = pclk1 * 2 }
/// ```
///
/// and so that a controller can then re-rate `sysclk` and have every one of
/// them follow, exactly, by integer ratio.
///
/// It lives here for the reason `ram` does: it is not a model of anything, it
/// is described entirely by `core::clock`, and inventing a feature to hold a
/// device with no body would be ceremony.
#[derive(Debug)]
struct ClockNode;

impl ClockNode {
    /// Validate `props` — of which there are none — and build the node.
    fn new(props: &Props) -> Result<ClockNode> {
        props.reader().finish()?;
        Ok(ClockNode)
    }
}

impl Device for ClockNode {
    fn class(&self) -> &'static DeviceClass {
        &CLOCK_CLASS
    }

    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        // Nothing outward. The domain itself is the realizer's doing.
        Ok(())
    }

    fn reset(&self, _kind: ResetKind) {
        // A wire has no state to clear. The *rate* is the controller's, and a
        // controller restores it from its own reset.
    }
}

impl Instance for ClockNode {
    fn bind(&self, ctx: &BindCtx<'_>) -> Result<()> {
        // The one thing that can be wrong about one of these, said where the
        // machine file's author can act on it: an object whose entire purpose
        // is to be a clock domain, with no `clock =` on it, is a typo.
        if ctx.domain().is_none() {
            return Err(Error::Config {
                at: alloc::string::String::from(ctx.path()),
                message: alloc::string::String::from(
                    "a `clock` object is a node in the oscillator forest and needs a rate: \
                     write `clock = <oscillator or object> * m / n`",
                ),
            });
        }
        Ok(())
    }
}

/// The `clock` device class.
pub static CLOCK_CLASS: DeviceClass = DeviceClass {
    name: CLOCK_CLASS_NAME,
    version: 1,
    summary: "a named node in the clock forest: no registers, no state, just a domain \
              other objects hang off and a controller can re-rate",
    properties: &[],
    construct: |props| Ok(Box::new(ClockNode::new(props)?)),
};

/// What the validator should know about `clock`.
#[must_use]
pub fn clock_schema() -> ClassSchema {
    ClassSchema::new(CLOCK_CLASS_NAME)
}

// ---------------------------------------------------------------------------
// gnd and vcc
// ---------------------------------------------------------------------------

/// A supply rail: `gnd` or `vcc`, the two nets every board has and no part
/// drives.
///
/// The commonest input circuit there is — a push-button between a pin and
/// ground, read through the pad's own pull-up — is a switch whose far side is
/// *ground*, and ground is not a device: nothing on a board drives it, it has
/// no registers, it does not reset, and there is nothing in it to snapshot. So
/// it is not a class either. A machine file names it bare, as the source of a
/// wire:
///
/// ```text
/// object buttons "keypad.matrix" { rows = 1, cols = 2, layout = "left,right" }
/// wire gnd -> buttons.row0          # the switches' common side is ground
/// ```
///
/// and the realizer gives the net one more driver, at [`Rail::drive`], for
/// ever. A rail is a source only: `wire x.out -> gnd` is refused, and so is a
/// net with a rail on it that anything else drives, because on a board that is
/// a short (or, for a driver that only ever pulls the same way, a driver that
/// can do nothing). Both names are reserved — an object called `gnd` is an
/// error rather than a shadow.
///
/// `vcc` is the same thing at the other rail, for a strap that ties a pin
/// high.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rail {
    /// Ground: [`Drive::Low`](crate::wire::Drive::Low), for ever.
    Gnd,
    /// The supply: [`Drive::High`](crate::wire::Drive::High), for ever.
    Vcc,
}

impl Rail {
    /// Every rail, in the order a diagnostic lists them.
    pub const ALL: [Rail; 2] = [Rail::Gnd, Rail::Vcc];

    /// The rail a machine file means by `name`, if it names one.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Rail> {
        Rail::ALL.into_iter().find(|r| r.name() == name)
    }

    /// The word a machine file writes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Rail::Gnd => "gnd",
            Rail::Vcc => "vcc",
        }
    }

    /// What it presents on every net it is wired to: a strong drive, because a
    /// rail is the strongest thing on a board and a pull resistor loses to it.
    #[must_use]
    pub const fn drive(self) -> crate::wire::Drive {
        match self {
            Rail::Gnd => crate::wire::Drive::Low,
            Rail::Vcc => crate::wire::Drive::High,
        }
    }

    /// What a diagnostic calls it.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Rail::Gnd => "the ground rail",
            Rail::Vcc => "the supply rail",
        }
    }
}

impl ::core::fmt::Display for Rail {
    fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        f.write_str(self.name())
    }
}

/// Add every built-in class to a registry.
///
/// # Errors
///
/// [`Error::Config`] if something already claimed one of the names.
pub fn register(registry: &mut Registry) -> Result<()> {
    registry.add(&RAM_CLASS)?;
    registry.add(&ROM_CLASS)?;
    registry.add(&CLOCK_CLASS)?;
    super::combinator::register(registry)
}

/// Bind every built-in class into the machine graph.
///
/// # Errors
///
/// [`Error::Config`] if a name is already bound.
pub fn bind(bindings: &mut Bindings) -> Result<()> {
    bindings.bind(RAM_CLASS_NAME, |props| Ok(Arc::new(Ram::new(props)?)))?;
    bindings.bind(ROM_CLASS_NAME, |props| Ok(Arc::new(Rom::new(props)?)))?;
    bindings.bind(CLOCK_CLASS_NAME, |props| {
        Ok(Arc::new(ClockNode::new(props)?))
    })?;
    super::combinator::bind(bindings)
}

/// Every built-in class's validator schema, in registration order.
#[must_use]
pub fn schemas() -> Vec<ClassSchema> {
    let mut out = alloc::vec![ram_schema(), rom_schema(), clock_schema()];
    out.extend(super::combinator::schemas());
    out
}

#[cfg(test)]
mod tests;
