//! Realize: turn a resolved description into a running [`Machine`]
//! (`ROADMAP.md` §5's last stage, over §4's core).
//!
//! ```text
//! lex → parse → resolve → validate → realize → run
//!                                    ^^^^^^^
//! ```
//!
//! # What realize does, in order
//!
//! The order is not arbitrary — each step needs the one before it:
//!
//! 1. **Address spaces** (§4.1), from the `space` statements. Empty so far.
//! 2. **The oscillator forest** (§4.2): every `osc`, then every object's
//!    domain. A domain may hang off another object's domain (`cpu / 2`), so
//!    domains are added in dependency order and a cycle is an error naming the
//!    objects in it.
//! 3. **Construct** every device through the registry. Two-phase construction
//!    (§4.4): this validates properties and allocates, and does nothing
//!    observable.
//! 4. **Seal** the host-object table, if a
//!    [recorder](RealizeOptions::recorder) was given: every input door the
//!    devices opened is wired to it, and one that cannot be fails the build.
//!    Here and nowhere else, because this is the only point at which the doors
//!    are open and nothing has acted yet —
//!    [`core::record`](crate::record) has the argument.
//! 5. **Realize** every device, in declaration order, draining its deferred
//!    actions after each. A failure here unrealizes what was already realized
//!    and returns — a half-wired machine never escapes this function.
//! 6. **Map** every `map` statement into its space, through
//!    [`AddressSpace::topology`](crate::space::AddressSpace::topology).
//!    Nothing about this step is final any more: a space stays retopologisable
//!    after realize, which is what hot-plug and a BAR move need.
//! 7. **Bind**: hand each device its clock domain and its address space.
//! 8. **Wire** (§4.3): build one [`Wire`] per net, connect sinks weakly, hand
//!    each driving pin its [`WireSource`].
//! 9. **Reset** cold, then **sweep**: walk wire sources in topological order
//!    and announce their levels, or the machine comes up with an inverter
//!    idling low. The order is
//!    [`validate::realize_order`](crate::machine::validate::realize_order)'s —
//!    the same computation that rejects combinational wire cycles, so the
//!    check and the order can never disagree.
//!
//! # The `Instance` seam, and why it exists
//!
//! `core::device::Device` describes a device's *lifecycle* — realize, reset,
//! save, load — but nothing about its *connections*: there is no way to ask a
//! `dyn Device` for the region a `map` statement names, for the sink a `wire`
//! statement drives, or to hand it the source it drives. §4.4 says
//! `RealizeCtx` is where that happens, but `RealizeCtx` carries only a path, a
//! requester id and a deferred queue, and there is no route from `dyn Device`
//! to any other trait object without `Any` in the supertrait chain.
//!
//! So the connection half lives here, as [`Instance`], and a class opts in by
//! registering a constructor in [`Bindings`] beside its registry entry. The
//! registry stays the class table of record — a class with a binding but no
//! registry entry is rejected — so `rsemu devices` and the validator keep
//! seeing one list. When `core::device` grows either an accessor for a second
//! trait object or a `RealizeCtx` with space, wire and clock handles,
//! [`Bindings`] collapses into the registry and nothing else here changes.
//!
//! # Seams this layer ran into
//!
//! Recorded here because they are load-bearing and invisible from inside any
//! one module:
//!
//! * **`AddressSpace` topology used to take `&mut self`,** which meant a space
//!   handed out as an `Arc` (§4.4's `Initiator` needs one) could never be
//!   retopologised again. It now lives behind a `core::sync::RwLock` at
//!   `LockRank::TOPOLOGY` and `AddressSpace::topology()` hands out the write
//!   guard, so mapping before or after realize is the same operation and
//!   hot-plug is expressible. The order below is unchanged only because a
//!   machine still wants its memory map complete before the first access.
//! * **Catch-up reaches a device, not the scheduler.** Sync-on-access (§4.2)
//!   has to fire from `MemOps::read`, which has `&self` and runs with the bus
//!   lock held. `core::sched` answers that with
//!   [`LazyHandle`](crate::sched::LazyHandle): a shared handle to one
//!   lazily-advanced device that catches it up without taking any
//!   scheduler-ranked lock — `LockRank::SCHED` is *above* `LockRank::BUS`, so
//!   an access that reached back for one would invert the ladder. A class says
//!   so with [`Device::is_lazy`], and the realizer registers it on its clock
//!   domain and hands the handle straight back to the device through
//!   [`Device::attach_lazy`] — the device syncs at the top of its own read and
//!   write paths, because it is the only thing that knows which of its
//!   registers are sampled and it may publish several windows into one space.
//! * **A deferred action carries no context.** `Deferred`'s payload is
//!   `FnOnce() + Send` with no arguments, so an action can only touch what it
//!   captured — and it cannot capture the machine, which owns the queue. It
//!   works for a device acting on its own state; a deferred remap needs the
//!   drain to pass something in.
//! * **Realize-time errors lose the caret.** [`Resolved`] carries a span on
//!   every node, but realize returns [`Error`], not a `Diagnostic`, so the
//!   `file:line:col` §5 promises "always" stops at validate. The spans are
//!   there; a `realize` that returned `Diagnostic` would keep them.
//! * **A device needs things a text file cannot hold.** A `port = "console"`
//!   is a *name*, and the `CharPort` behind it used to come from a `static` —
//!   which meant two machines built in one process shared it. It now comes from
//!   [`RealizeOptions::hosts`], one table per build, carried into every
//!   constructor by [`Props`] and readable by whoever owns the options
//!   afterwards. [`core::hosts`](crate::hosts) has the argument and
//!   `tests/two_machines.rs` has the assertion.
//! * **An [`InstanceCtor`] used to be a bare `fn`,** which captures nothing, so
//!   a host that wanted a handle on what it constructed had to leave it in a
//!   `static` too. It is an `Arc<dyn Fn>` now, and the capture tables that
//!   needed the statics are per-build values a closure holds.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use crate::clock::{ClockForest, DomainId, Rational as ClockRational};
pub use crate::device::SinkPin;
use ::core::any::Any;
use ::core::fmt;

use crate::device::{
    CycleGate, Deferred, Device, DeviceClass, Export, ExportId, RealizeCtx, ResetKind,
};
use crate::error::{Error, Result};
use crate::hosts::HostObjects;
use crate::machine::builtin::Rail;
use crate::machine::machine::{
    DeviceEntry, LazyAdapter, Machine, MachineParts, Net, PinRef, RunAdapter,
};
use crate::machine::resolver::{
    Clock, ClockParent, MapTarget, Mapping, ObjectId, Resolved, SpaceId,
};
use crate::machine::validate::{ClassSchema, ClassTable, realize_order};
use crate::props::{Media, Props, Value, ValueKind};
use crate::record::Recorder;
use crate::registry::Registry;
use crate::sched::{Scheduler, SchedulerConfig};
use crate::space::{
    AddressSpace, BridgePort, Mapping as SpaceMapping, Perms, Region, RegionRef, RequesterId,
    UnassignedPolicy,
};
use crate::state::MachineShape;
use crate::sync::AtomicU64;
use crate::value::Endian;
use crate::wire::{NetMode, Pull, Wire, WireId, WireIdAllocator, WireSource};

// ---------------------------------------------------------------------------
// the Instance seam
// ---------------------------------------------------------------------------

/// What a device is told when the machine binds it to the rest of the machine.
#[derive(Debug)]
pub struct BindCtx<'a> {
    path: &'a str,
    requester: RequesterId,
    domain: Option<DomainId>,
    space: Option<&'a Arc<AddressSpace>>,
    spaces: &'a [(String, Arc<AddressSpace>)],
    /// Every device in the machine, so a `bind` can reach a sibling's
    /// [`Export`] or its [`Instance`]. Private, and reached only through
    /// [`export`](BindCtx::export) and [`peer`](BindCtx::peer) — a device gets
    /// a named handle or a named neighbour, never the device table.
    peers: &'a [Built],
    /// The machine's clock forest, as the file declared it: read-only, and
    /// only until the scheduler takes it over.
    clocks: &'a ClockForest,
}

impl<'a> BindCtx<'a> {
    /// This instance's path — its snapshot chunk key (§4.5).
    pub fn path(&self) -> &'a str {
        self.path
    }

    /// The requester id accesses this device initiates should carry.
    pub fn requester(&self) -> RequesterId {
        self.requester
    }

    /// The sibling device at `path`, as much of one as the machine layer shows.
    ///
    /// The companion to [`export`](BindCtx::export): that answers "give me the
    /// handle `path` publishes", this answers "who *is* `path`". The fact on a
    /// [`Peer`] that cannot be had any other way is its
    /// [requester id](Peer::requester) — every object is allocated one at
    /// realize time, **by declaration order**, so a machine file cannot write
    /// the number down and a device that has to recognise another initiator's
    /// accesses has nowhere else to learn it.
    ///
    /// A per-processor register window is the case that asked for it: one page,
    /// decoded to a different device depending on which processor is reading,
    /// which [`MemAttrs::requester`](crate::space::MemAttrs::requester)
    /// has always carried to the leaf and nothing had yet read back.
    ///
    /// # Errors
    ///
    /// If nothing in the machine is called `path`. The message lists what the
    /// machine does have, for the reason [`export`](BindCtx::export)'s does.
    pub fn peer(&self, path: &str) -> Result<Peer<'a>> {
        let Some(peer) = self.peers.iter().find(|b| b.path == path) else {
            let names: Vec<&str> = self.peers.iter().map(|b| b.path.as_str()).collect();
            return Err(config(
                self.path,
                format!(
                    "names `{path}`, but this machine has no object called `{path}`; it has {}",
                    list(&names)
                ),
            ));
        };
        Ok(Peer {
            path: &peer.path,
            class: peer.class,
            requester: peer.requester,
            domain: peer.domain,
        })
    }

    /// The clock domain the machine file gave it, if any.
    pub fn domain(&self) -> Option<DomainId> {
        self.domain
    }

    /// The machine's clock forest, read-only, as the machine file declared
    /// it — every oscillator at its declared frequency and every domain at
    /// its declared ratio, before anything has run or re-rated one.
    ///
    /// The route a device takes to the *rate* of a domain rather than its
    /// handle: a clock controller learns the crystal it is clocked from with
    /// [`ClockForest::domain_frequency`] of its own [`domain`](BindCtx::domain)
    /// instead of a property that has to repeat the `osc`, and checks that an
    /// output it drives hangs off the reference it rates against
    /// ([`ClockDomain::parent`](crate::clock::ClockDomain::parent)).
    pub fn clocks(&self) -> &'a ClockForest {
        self.clocks
    }

    /// The address space it declared with `space = …` — *its* view, which is
    /// not necessarily the CPU's (§4.1).
    pub fn space(&self) -> Option<&'a Arc<AddressSpace>> {
        self.space
    }

    /// Any address space by name, for a device that reaches more than one.
    pub fn space_named(&self, name: &str) -> Option<&'a Arc<AddressSpace>> {
        self.spaces.iter().find(|(n, _)| n == name).map(|(_, s)| s)
    }

    /// The handle `which` published by the sibling device at `path`.
    ///
    /// The route from one device to another's [`Export`] (`ROADMAP.md` §4.4),
    /// and the first thing `RealizeCtx` will carry when it grows the machine
    /// graph.
    ///
    /// **The consumer names its source explicitly**, in the machine file, as a
    /// link-valued property — `timer = clint` on a hart. The machine never
    /// scans for "the timer": a machine with two of anything would then depend
    /// on which one iteration reached first, which `ROADMAP.md` §0 forbids
    /// outright, and the failure would be a silently mis-wired board rather
    /// than an error.
    ///
    /// Every device is constructed and realized before any is bound, and
    /// [`Device::export`] is answerable from construction, so this works
    /// regardless of the order the two objects appear in the file.
    ///
    /// # Errors
    ///
    /// If nothing in the machine is called `path`, or if it publishes no such
    /// handle. Both name the consumer, the source and the kind, because
    /// "no such export" in a machine with forty devices is unactionable.
    pub fn export(&self, path: &str, which: ExportId) -> Result<Export> {
        let Some(peer) = self.peers.iter().find(|b| b.path == path) else {
            let names: Vec<&str> = self.peers.iter().map(|b| b.path.as_str()).collect();
            return Err(config(
                self.path,
                format!(
                    "names `{path}` as its {which}, but this machine has no object called \
                     `{path}`; it has {}",
                    list(&names)
                ),
            ));
        };
        peer.device.export(which).ok_or_else(|| {
            config(
                self.path,
                format!(
                    "names `{path}` as its {which}, but `{path}` is a `{}` and publishes no \
                     {which}",
                    peer.class.name
                ),
            )
        })
    }

    /// The 64-bit cell `path` publishes as `which`.
    ///
    /// The shape is fixed by the [`ExportId`], so a handle that comes back in
    /// another one is a bug in the publisher rather than in the machine file —
    /// which is exactly why the check lives here and not in every consumer.
    ///
    /// # Errors
    ///
    /// As [`export`](BindCtx::export), plus a handle of the wrong shape.
    pub fn export_cell(&self, path: &str, which: ExportId) -> Result<Arc<AtomicU64>> {
        let export = self.export(path, which)?;
        export.cell().cloned().ok_or_else(|| {
            config(
                self.path,
                format!(
                    "`{path}` publishes its {which} as {}, which is not a 64-bit cell",
                    export.shape()
                ),
            )
        })
    }

    /// The cycle arbiter `path` publishes as `which`.
    ///
    /// # Errors
    ///
    /// As [`export`](BindCtx::export), plus a handle of the wrong shape.
    pub fn export_gate(&self, path: &str, which: ExportId) -> Result<Arc<dyn CycleGate>> {
        let export = self.export(path, which)?;
        export.gate().cloned().ok_or_else(|| {
            config(
                self.path,
                format!(
                    "`{path}` publishes its {which} as {}, which is not a cycle gate",
                    export.shape()
                ),
            )
        })
    }

    /// The opaque handle `path` publishes as `which`, downcast to `T`.
    ///
    /// The escape hatch for a handle whose type is a contract between two
    /// device classes rather than `core`'s business. A wrong `T` is a
    /// configuration error naming both sides, not a panic — the machine file
    /// linked two devices that do not understand each other, and that is a
    /// thing a person can fix.
    ///
    /// # Errors
    ///
    /// As [`export`](BindCtx::export), plus a handle of the wrong shape or a
    /// payload that is not a `T`.
    pub fn export_as<T: Any + Send + Sync>(&self, path: &str, which: ExportId) -> Result<Arc<T>> {
        let export = self.export(path, which)?;
        let Some(handle) = export.opaque() else {
            return Err(config(
                self.path,
                format!(
                    "`{path}` publishes its {which} as {}, which is not an opaque handle",
                    export.shape()
                ),
            ));
        };
        Arc::clone(handle).downcast::<T>().map_err(|_| {
            config(
                self.path,
                format!("`{path}`'s {which} is not the type this device expects"),
            )
        })
    }

    /// The region called `name` on the sibling device at `path` — what a `map`
    /// statement naming `path.name` would place.
    ///
    /// For a **decoder**: a device whose own region answers at an address and
    /// forwards each access into somebody else's region, choosing where by a
    /// pin level, a bit in a register or the address itself. The Amiga has two
    /// on one board — the `OVL` overlay, which answers at zero out of the
    /// Kickstart ROM or chip RAM, and the CIA decode, which spreads each 8520's
    /// sixteen back-to-back registers 256 bytes apart on one data-bus lane —
    /// and neither of their targets can be found any other way.
    ///
    /// The route `st.syscfg`'s boot alias takes is to name the *address* a
    /// source is mapped at and copy that mapping. It fails in exactly these
    /// cases: chip RAM's only address is the one the overlay itself claims, and
    /// a CIA register block is not mapped anywhere at all until something
    /// decodes it.
    ///
    /// This is not a fourth handle mechanism beside [`export`](BindCtx::export).
    /// It reaches nothing a machine file cannot already name: a region is what
    /// `map` statements are made of, and the device publishes it through the
    /// same [`Device::region`] the realizer maps from. A consumer gets a region
    /// — never a device, and never bytes — so it can only reach the contents by
    /// mapping it into a space of its own.
    ///
    /// # Errors
    ///
    /// If nothing in the machine is called `path`, or if it has no region
    /// `name`. Both name the consumer and the source.
    pub fn region(&self, path: &str, name: &str) -> Result<RegionRef> {
        let Some(peer) = self.peers.iter().find(|b| b.path == path) else {
            let names: Vec<&str> = self.peers.iter().map(|b| b.path.as_str()).collect();
            return Err(config(
                self.path,
                format!(
                    "names `{path}`, but this machine has no object called `{path}`; it has {}",
                    list(&names)
                ),
            ));
        };
        peer.device.region(name).ok_or_else(|| {
            let what = if name.is_empty() {
                String::from("no region of its own")
            } else {
                format!("no region `{name}`")
            };
            config(
                self.path,
                format!(
                    "names `{path}`, but `{path}` is a `{}` and has {what}",
                    peer.class.name
                ),
            )
        })
    }
}

/// A named neighbour, as much of one as the machine layer shows a device.
///
/// What [`BindCtx::peer`] answers with. Deliberately not the device itself: a
/// `bind` gets a named handle ([`Export`]) or these three facts, never the
/// device table, because a device that could reach into a sibling would be a
/// machine graph nobody could read out of the file.
#[derive(Debug, Clone, Copy)]
pub struct Peer<'a> {
    path: &'a str,
    class: &'static DeviceClass,
    requester: RequesterId,
    domain: Option<DomainId>,
}

impl<'a> Peer<'a> {
    /// Its path — the name the machine file gave it.
    pub fn path(&self) -> &'a str {
        self.path
    }

    /// Its class, for a consumer that wants to say "that is not a processor".
    pub fn class(&self) -> &'static DeviceClass {
        self.class
    }

    /// The requester id its accesses carry in
    /// [`MemAttrs`](crate::space::MemAttrs).
    pub fn requester(&self) -> RequesterId {
        self.requester
    }

    /// The clock domain the machine file gave it, if any.
    ///
    /// The route a clock controller takes to its own outputs: `st.rcc`'s
    /// `sysclk = "sysclk"` names an object, and what the device needs is that
    /// object's [`DomainId`] so it can ask
    /// [`ClockControl`](crate::clock::ClockControl) to re-rate it. There
    /// is no other way to get one — handles are minted by the realizer and a
    /// machine file cannot write one down.
    pub fn domain(&self) -> Option<DomainId> {
        self.domain
    }
}

/// The machine-layer half of a device: how it connects to everything else.
///
/// Implemented beside [`Device`], never instead of it. Every method has a
/// default that answers "I have none of those", so a device that only responds
/// to MMIO implements [`Device::region`] and nothing more.
///
/// See the module docs for why this is not on `Device` itself.
pub trait Instance: Device {
    /// Told which clock domain and address space it belongs to.
    ///
    /// Runs after every region is mapped, so a device may read through its
    /// space from here.
    ///
    /// This is the one connection method that is *not* on
    /// [`Device`]: the rest were folded there so a
    /// class registers once instead of twice. `bind` stays because
    /// [`BindCtx`] is a machine-layer type — it disappears when `RealizeCtx`
    /// grows the space and clock handles `ROADMAP.md` §4.4 implies, and then
    /// `Instance` disappears with it.
    ///
    /// # Errors
    ///
    /// If the device needs something the machine file did not give it — a CPU
    /// with no address space, say.
    fn bind(&self, ctx: &BindCtx<'_>) -> Result<()> {
        let _ = ctx;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// bindings
// ---------------------------------------------------------------------------

/// Constructs a device and its machine-layer view together.
///
/// The same shape as `DeviceClass::construct`, returning an `Arc<dyn Instance>`
/// instead of a `Box<dyn Device>`. A class should implement one function and
/// have both entry points call it, so the two can never disagree.
///
/// # Why this is a closure and not a `fn`
///
/// It was a bare `fn`, and a bare `fn` **captures nothing** - so anything that
/// wanted a handle on what it constructed had to leave that handle in a
/// `static`. Five modules did, and a `static` is process-wide: two machines of
/// the same kind built in one process wrote into one table, and the second one
/// took the first one's devices. The tests were serialised against each other,
/// which is what kept it looking like it worked.
///
/// A capturing constructor is what makes a per-build capture table possible, so
/// [`Bindings::replace`] takes one and each `capture` module is a few lines
/// instead of a table plus an interception loop. `Send + Sync` because
/// [`Bindings`] travels with the rest of the build options.
pub type InstanceCtor = Arc<dyn Fn(&Props) -> Result<Arc<dyn Instance>> + Send + Sync>;

/// Class name to [`InstanceCtor`], for the classes that participate in the
/// machine graph.
///
/// Ordered by class name: iteration reaches error messages, and hash order is
/// forbidden anywhere it can be observed.
///
/// Cloning shares the constructors rather than copying them, so a host that
/// wants to intercept one class clones the table and calls
/// [`replace`](Bindings::replace).
#[derive(Clone, Default)]
pub struct Bindings {
    entries: BTreeMap<&'static str, InstanceCtor>,
}

impl fmt::Debug for Bindings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // A constructor has no useful `Debug`; which classes are bound is what
        // the reader of a failing build wants.
        f.debug_struct("Bindings")
            .field("classes", &self.entries.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Bindings {
    /// No bindings: every device is constructed through the registry alone and
    /// participates in reset and snapshots but not in the memory map or the
    /// wire graph.
    pub fn new() -> Bindings {
        Bindings {
            entries: BTreeMap::new(),
        }
    }

    /// Bind `class`.
    ///
    /// # Errors
    ///
    /// If the class is bound twice - two features claiming one name would make
    /// the machine depend on registration order, exactly as it would in the
    /// registry.
    pub fn bind<F>(&mut self, class: &'static str, ctor: F) -> Result<()>
    where
        F: Fn(&Props) -> Result<Arc<dyn Instance>> + Send + Sync + 'static,
    {
        if self.entries.contains_key(class) {
            return Err(Error::Config {
                at: class.to_string(),
                message: "device class bound twice".to_string(),
            });
        }
        self.entries.insert(class, Arc::new(ctor));
        Ok(())
    }

    /// Builder form of [`Bindings::bind`], panicking on a duplicate.
    ///
    /// # Panics
    ///
    /// If `class` is already bound.
    #[must_use]
    pub fn with<F>(mut self, class: &'static str, ctor: F) -> Bindings
    where
        F: Fn(&Props) -> Result<Arc<dyn Instance>> + Send + Sync + 'static,
    {
        self.bind(class, ctor).expect("class bound twice");
        self
    }

    /// Bind `class` to `ctor`, replacing whatever was there.
    ///
    /// This is the interception a host installs to keep a handle on what it
    /// builds. Unlike [`bind`](Bindings::bind) it cannot fail: replacing is the
    /// point, and binding a class the machine turns out not to use costs
    /// nothing.
    pub fn replace<F>(&mut self, class: &'static str, ctor: F)
    where
        F: Fn(&Props) -> Result<Arc<dyn Instance>> + Send + Sync + 'static,
    {
        self.entries.insert(class, Arc::new(ctor));
    }

    /// The constructor for `class`, if it has one.
    pub fn get(&self, class: &str) -> Option<InstanceCtor> {
        self.entries.get(class).cloned()
    }

    /// Every bound class, in name order.
    pub fn classes(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.entries.keys().copied()
    }

    /// How many classes are bound.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is bound.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ---------------------------------------------------------------------------
// media
// ---------------------------------------------------------------------------

/// The blobs bound to a machine's media slots: ROM images, disk images,
/// firmware.
///
/// # How media reaches a device
///
/// A device needs bytes, and nothing below `host/` may open a file — the core
/// is `no_std` and `CLAUDE.md` gives file access to the caller. So the loop is
/// closed by *name*:
///
/// ```text
/// machine file:  object cart "nes.nrom" { rom = "cart" }   # names a slot
/// caller:        rsemu run nes.machine --cart smb.nes      # binds the slot
/// realize:       rom = "cart"  ──►  Value::Media(40976 bytes)
/// device:        r.require_media("rom")?                   # sees only bytes
/// ```
///
/// The substitution happens before `construct`, so two-phase construction is
/// untouched: `new(props)` still validates and allocates everything, including
/// parsing the image, and nothing observable happens until realize. A class
/// opts in by declaring a [`PropertySpec`](crate::PropertySpec) of kind
/// [`ValueKind::Media`]; the realizer looks at nothing else.
///
/// A slot nothing is bound to is an error naming the slot, not a device that
/// quietly comes up empty — unless the machine file says the slot is
/// **optional** by ending its name with `?`:
///
/// ```text
/// object sysmem "rom" { size = 28K, fill = 0xff, image = "sysmem?" }
/// ```
///
/// binds `sysmem` if the caller bound it, and otherwise drops the property, so
/// the device builds as if the file had not written it (here: a `rom` holding
/// its fill). The `?` is the file's, never the caller's: `--media
/// sysmem=dump.bin` names the slot without it. [`media_slots`] leaves
/// optional slots out, because nothing has to bind them;
/// [`optional_media_slots`] lists them.
#[derive(Debug, Clone, Default)]
pub struct MediaTable {
    entries: BTreeMap<String, Media>,
}

impl MediaTable {
    /// No media bound.
    pub fn new() -> MediaTable {
        MediaTable::default()
    }

    /// Bind `slot` to `bytes`, replacing anything already there.
    ///
    /// Replacing rather than refusing: a caller that passes `--cart` twice
    /// means the second one, the way every other command-line option works.
    pub fn insert(&mut self, slot: impl Into<String>, bytes: impl Into<Arc<[u8]>>) {
        let slot = slot.into();
        let media = Media::new(slot.clone(), bytes);
        self.entries.insert(slot, media);
    }

    /// Builder form of [`MediaTable::insert`].
    #[must_use]
    pub fn with(mut self, slot: impl Into<String>, bytes: impl Into<Arc<[u8]>>) -> MediaTable {
        self.insert(slot, bytes);
        self
    }

    /// What is bound to `slot`.
    pub fn get(&self, slot: &str) -> Option<&Media> {
        self.entries.get(slot)
    }

    /// Every bound slot, in name order.
    pub fn slots(&self) -> impl Iterator<Item = &str> + '_ {
        self.entries.keys().map(String::as_str)
    }

    /// How many slots are bound.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is bound.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// The media slots `machine` names: what a caller has to bind before
/// [`realize()`] will build it.
///
/// Each slot once, in the order the description's objects name them. It reads
/// what [`realize()`] reads and nothing else — an object whose class declares a
/// property of kind [`ValueKind::Media`], holding the slot's name as a string —
/// so the answer cannot drift from what the build then asks for.
///
/// This is what lets a host tell its user *before* a build that `--cart` is
/// missing, or that the `--media kernal=…` they typed names a slot no device
/// in the machine has. An object of a class this registry lacks contributes
/// nothing: that is [`realize()`]'s error to report, with the near-miss
/// suggestion the registry composes.
#[must_use]
pub fn media_slots(machine: &Resolved, registry: &Registry) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for object in &machine.objects {
        let Some(class) = registry.get(&object.class) else {
            continue;
        };
        for spec in class
            .properties
            .iter()
            .filter(|p| p.kind == ValueKind::Media)
        {
            if let Some(Value::Str(slot)) = object.props.get(spec.name)
                && !slot.ends_with(OPTIONAL_SLOT)
                && !out.iter().any(|had| had == slot)
            {
                out.push(slot.clone());
            }
        }
    }
    out
}

/// The suffix that makes a media slot optional (see [`MediaTable`]).
const OPTIONAL_SLOT: char = '?';

/// The optional media slots `machine` names, without their `?`: what a
/// caller *may* bind, where [`media_slots`] is what it must.
///
/// Each slot once, in the order the description's objects name them, read as
/// [`media_slots`] reads the required ones.
#[must_use]
pub fn optional_media_slots(machine: &Resolved, registry: &Registry) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for object in &machine.objects {
        let Some(class) = registry.get(&object.class) else {
            continue;
        };
        for spec in class
            .properties
            .iter()
            .filter(|p| p.kind == ValueKind::Media)
        {
            if let Some(Value::Str(slot)) = object.props.get(spec.name)
                && let Some(slot) = slot.strip_suffix(OPTIONAL_SLOT)
                && !out.iter().any(|had| had == slot)
            {
                out.push(String::from(slot));
            }
        }
    }
    out
}

/// What realize needs beyond the description itself.
///
/// Cloning shares the host objects rather than copying them: two builds from
/// one `RealizeOptions` are deliberately the *same* set of ports and pads, and
/// a caller that wants two isolated machines makes two `RealizeOptions`. See
/// [`hosts`](RealizeOptions::hosts).
///
/// `#[non_exhaustive]`: start from [`RealizeOptions::new`] (or `default()`)
/// and set the fields you need, so a new option is not a breaking change.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct RealizeOptions {
    /// How the scheduler is configured: threading mode, worker count, quantum,
    /// rate control.
    ///
    /// [`SchedulerConfig::mode`] here is the **fallback**, not the last word:
    /// a machine file's own `threading` statement overrides it, and
    /// [`threading`](RealizeOptions::threading) overrides them both. A caller
    /// that means "this run is deterministic whatever the board asked for"
    /// must say so in `threading`; setting `scheduler.mode` alone is a default
    /// for a file that declares nothing.
    ///
    /// [`SchedulerConfig::quantum`] is a fallback in the same way: a machine
    /// file's `quantum` statement overrides it, and
    /// [`quantum`](RealizeOptions::quantum) overrides them both.
    ///
    /// The worker count and the rate control are *only* here, because those
    /// are properties of the run and never of the board.
    pub scheduler: SchedulerConfig,
    /// The threading mode this **run** insists on, whatever the machine file
    /// declares.
    ///
    /// `--threading parallel` on the command line sets it, and so does a
    /// caller assembling a machine in Rust that has a reason of its own — the
    /// regression suite, which must stay deterministic even if the board it is
    /// running would rather not be.
    ///
    /// `None`, the default, is "let the board decide": a file with a
    /// `threading` statement gets what it asked for, and a file without one
    /// gets [`SchedulerConfig::mode`].
    ///
    /// # Why the split exists at all
    ///
    /// It was once written here that threading is *deliberately* not in the
    /// `.machine` grammar, because a machine file is portable data describing
    /// a board and how many host threads to spend on it is a property of the
    /// run. Half of that survives and is the reason the worker count is still
    /// not in the grammar. The other half was wrong, and
    /// `docs/techniques/parallel-execution.md` has the argument: whether a
    /// board's processors are **genuinely concurrent** is a fact about the
    /// board. An SMP machine's cores execute at the same instant; a NES's CPU
    /// and PPU do not, because one drives the oscillator tree and the other is
    /// computed from it. A board is entitled to say which of those it is.
    pub threading: Option<crate::sched::ThreadingMode>,
    /// The scheduler quantum this **run** insists on, whatever the machine
    /// file declares.
    ///
    /// Three voices, as for [`threading`](RealizeOptions::threading), and in
    /// the same order: this, when it is `Some`, beats a `quantum` statement
    /// in the machine file
    /// ([`Resolved::quantum`](crate::machine::resolver::Resolved::quantum)),
    /// which beats [`SchedulerConfig::quantum`] in
    /// [`scheduler`](RealizeOptions::scheduler). The last is a field rather
    /// than an option, so it cannot say whether a caller set it on purpose:
    /// a caller who must have a quantum on a board that may declare its own
    /// says so here.
    ///
    /// A board gets a say because on a board whose chips wait for each other
    /// in real time, how finely their turns interleave is something the
    /// firmware can see (`Resolved::quantum` has the argument). `None`, the
    /// default, lets it.
    pub quantum: Option<crate::clock::GlobalTime>,
    /// The bytes bound to the machine's media slots. See [`MediaTable`].
    pub media: MediaTable,
    /// The host objects this build's devices open by name: character ports,
    /// pads, power signals, buses, and the capture tables a host installs.
    ///
    /// Beside [`MediaTable`] and for the same reason — a machine file can hand
    /// a device a *name*, never an object. The difference is direction: media
    /// is bytes the caller supplies, and a host object is a rendezvous either
    /// end may create. [`core::hosts`](crate::hosts) has the argument.
    ///
    /// One table per build is what stops two machines of the same kind sharing
    /// a keyboard. It reaches a device through
    /// [`Props::host`](crate::props::Props::host), and it is still here
    /// afterwards for the host that wants the other end.
    pub hosts: Arc<HostObjects>,
    /// The record/replay seam to build this machine **onto**, if the caller is
    /// recording or replaying one.
    ///
    /// This is what engages the enforcement rather than merely offering it.
    /// Given one, realize seals [`hosts`](RealizeOptions::hosts) against it
    /// once every device has been constructed and attaches it to the finished
    /// machine, so:
    ///
    /// * every input door a device opened is wired to the recorder, whether or
    ///   not the caller knew the board had one — which is how `rsemu run …
    ///   --record-input` records a console whose port name comes out of the
    ///   machine file;
    /// * a door whose module ships no `sink()` **fails the build**, naming it,
    ///   instead of producing a recording that is quietly missing a stream;
    /// * and a board that is not in a deterministic threading mode fails too,
    ///   because [`Machine::set_recorder`](crate::machine::Machine::set_recorder)
    ///   refuses one.
    ///
    /// `None` is the escape hatch and the default: a machine nobody is
    /// recording is built exactly as it always was, with an open table. The
    /// alternative — sealing unconditionally — would refuse every board in the
    /// tree the moment a device grew an input, for a run that had no interest
    /// in replaying.
    pub recorder: Option<Arc<Recorder>>,
    /// Catch every lazily advanced device up at every scheduler round's
    /// close, whatever it declares
    /// ([`Device::quiet_between_events`]).
    ///
    /// The reference a test holds a device's word against: a quiet device
    /// promises that being left behind by a round's close changes nothing,
    /// so the same board built with and without this must be the same
    /// machine at every instant either is looked at. `false`, the default,
    /// lets every device that declared itself quiet be passed by.
    pub catch_up_every_round: bool,
}

impl RealizeOptions {
    /// Defaults: deterministic threading, unbounded rate, a 1 ms quantum, no
    /// media bound, and an empty host-object table of this build's own.
    pub fn new() -> RealizeOptions {
        RealizeOptions::default()
    }

    /// Bind a media slot, as `rsemu run … --cart smb.nes` does.
    #[must_use]
    pub fn with_media(mut self, slot: impl Into<String>, bytes: impl Into<Arc<[u8]>>) -> Self {
        self.media.insert(slot, bytes);
        self
    }

    /// Share `hosts` rather than using a table of this build's own.
    ///
    /// For a caller that deliberately wants two machines to meet — a machine
    /// and a debug console, a link cable between two Game Boys. Two machines
    /// that should *not* share need nothing: that is the default.
    #[must_use]
    pub fn with_hosts(mut self, hosts: Arc<HostObjects>) -> Self {
        self.hosts = hosts;
        self
    }

    /// Build onto `recorder`: seal the host-object table against it and attach
    /// it to the machine. See [`recorder`](RealizeOptions::recorder).
    #[must_use]
    pub fn with_recorder(mut self, recorder: Arc<Recorder>) -> Self {
        self.recorder = Some(recorder);
        self
    }

    /// Insist on `mode` whatever the machine file declares.
    ///
    /// See [`threading`](RealizeOptions::threading). Use it when the run has a
    /// reason of its own; leave it alone to let the board choose.
    #[must_use]
    pub fn with_threading(mut self, mode: crate::sched::ThreadingMode) -> Self {
        self.threading = Some(mode);
        self
    }

    /// Insist on `quantum` whatever the machine file declares.
    ///
    /// See [`quantum`](RealizeOptions::quantum).
    #[must_use]
    pub fn with_quantum(mut self, quantum: crate::clock::GlobalTime) -> Self {
        self.quantum = Some(quantum);
        self
    }
}

// ---------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------

/// Realize a validated machine description.
///
/// Devices are constructed through `registry`; none of them takes part in the
/// memory map or the wire graph, because that needs [`Bindings`]. A description
/// with a `map` or `wire` statement therefore fails here with a message saying
/// which class is unbound — which is the honest answer, not a silent no-op.
///
/// # Errors
///
/// Anything wrong that only building the machine can find: an unknown class, a
/// region that does not fit, a clock that cannot be rated, a pin no device has.
pub fn realize(machine: &Resolved, registry: &Registry) -> Result<Machine> {
    realize_with(machine, registry, &Bindings::new(), &RealizeOptions::new())
}

/// Realize with class bindings and explicit options.
///
/// # Errors
///
/// As [`realize`].
pub fn realize_with(
    machine: &Resolved,
    registry: &Registry,
    bindings: &Bindings,
    options: &RealizeOptions,
) -> Result<Machine> {
    realize_located(machine, registry, bindings, options).map_err(|(e, _)| e)
}

/// [`realize_with`], also saying which object a failed construction was of.
///
/// The index is into [`Resolved::objects`], and it is there only when a
/// device's own constructor refused its properties. That is the one failure
/// here that belongs to a line of the description — the caller that still
/// holds the source ([`crate::machine::build`]) puts the caret under it; this
/// layer has only the names, which it has already written into the error.
pub(crate) fn realize_located(
    machine: &Resolved,
    registry: &Registry,
    bindings: &Bindings,
    options: &RealizeOptions,
) -> ::core::result::Result<Machine, (Error, Option<usize>)> {
    let failed = ::core::cell::Cell::new(None);
    Realizer::new(machine, registry, bindings, options, &failed)
        .run()
        .map_err(|e| (e, failed.get()))
}

/// Say whose constructor an error came out of.
///
/// A device is handed its properties and nothing else, so what it says about
/// a bad one — "this host cannot allocate 1099511627776 bytes" — names
/// neither the object nor the class, and a board with four drives on it left
/// the reader to guess which. The machine layer is the one that knows.
fn in_object(object: &crate::machine::resolver::Object, e: Error) -> Error {
    match e {
        Error::Property(message) => Error::Property(format!(
            "object `{}` (class `{}`): {message}",
            object.name, object.class
        )),
        // A device that builds its own `Config` has, by convention, put its
        // class in `at`; the object is the half that is missing.
        Error::Config { at, message } => Error::Config {
            at,
            message: format!("object `{}`: {message}", object.name),
        },
        other => other,
    }
}

// ---------------------------------------------------------------------------
// the realizer
// ---------------------------------------------------------------------------

/// One device under construction.
#[derive(Debug)]
struct Built {
    path: String,
    class: &'static DeviceClass,
    device: Arc<dyn Device>,
    instance: Option<Arc<dyn Instance>>,
    domain: Option<DomainId>,
    space: Option<usize>,
    requester: RequesterId,
}

/// The realizer's working state.
struct Realizer<'a> {
    machine: &'a Resolved,
    registry: &'a Registry,
    bindings: &'a Bindings,
    options: &'a RealizeOptions,
    spaces: Vec<(String, AddressSpace)>,
    forest: ClockForest,
    /// The domain each object was given, indexed like `Resolved::objects`.
    assigned: Vec<Option<DomainId>>,
    built: Vec<Built>,
    /// How many devices have been realized, so a failure unrealizes exactly
    /// those and not the ones that never acted.
    realized: usize,
    shape: MachineShape,
    deferred: Deferred,
    /// The table private to this one machine
    /// ([`RealizeCtx::machine_objects`]): its reset request and whatever else
    /// its devices share with each other alone. Made here, per build, because
    /// [`RealizeOptions::hosts`] is shared by every machine built from one set
    /// of options, and a reset request filed there was taken by whichever of
    /// them reached a quantum boundary first.
    machine_objects: Arc<HostObjects>,
    /// Set to the index of the object whose constructor failed, for
    /// [`realize_located`].
    failed: &'a ::core::cell::Cell<Option<usize>>,
}

impl<'a> Realizer<'a> {
    fn new(
        machine: &'a Resolved,
        registry: &'a Registry,
        bindings: &'a Bindings,
        options: &'a RealizeOptions,
        failed: &'a ::core::cell::Cell<Option<usize>>,
    ) -> Realizer<'a> {
        Realizer {
            failed,
            machine,
            registry,
            bindings,
            options,
            spaces: Vec::new(),
            forest: ClockForest::new(),
            assigned: Vec::new(),
            built: Vec::new(),
            realized: 0,
            shape: MachineShape::new(),
            deferred: Deferred::new(),
            machine_objects: Arc::new(HostObjects::new()),
        }
    }

    fn run(mut self) -> Result<Machine> {
        self.build_spaces()?;
        self.build_clocks()?;
        self.construct()?;
        // The record/replay seal, and the one step that happens *between* the
        // two construction phases. It has to be after `construct`, because that
        // is when a device opens the host objects it wants and the seal wires
        // the doors among them to the recorder; and it has to be before
        // `assemble`, because nothing observable may have happened when it
        // refuses. Two-phase construction is what makes that window exist.
        if let Some(recorder) = &self.options.recorder {
            self.options.hosts.seal(Arc::clone(recorder))?;
        }
        // From here on a failure has to undo what realize already did, so the
        // rest is wrapped: nothing observable may survive a failed realize.
        let built = self.assemble().and_then(|mut machine| {
            if let Some(recorder) = &self.options.recorder {
                // Refuses a non-deterministic threading mode, and diffs the
                // shape a replayed recording was taken from.
                machine.set_recorder(Arc::clone(recorder))?;
            }
            Ok(machine)
        });
        match built {
            Ok(machine) => Ok(machine),
            Err(e) => {
                self.unrealize_all();
                Err(e)
            }
        }
    }

    /// Everything after the point where devices start acting outward.
    fn assemble(&mut self) -> Result<Machine> {
        self.realize_devices()?;
        let mut spaces = self.map_regions()?;
        let shared: Vec<(String, Arc<AddressSpace>)> = ::core::mem::take(&mut spaces)
            .into_iter()
            .map(|(name, space)| (name, space.into_shared()))
            .collect();
        self.bind_devices(&shared)?;
        let (nets, sweep) = self.build_wires()?;

        // The run wins over the board, the board wins over the caller's
        // fallback. `RealizeOptions::threading` argues why a board gets a say
        // at all and why it only gets this one.
        let mut config = self.options.scheduler.clone();
        if let Some(mode) = self.options.threading.or(self.machine.threading) {
            config.mode = mode;
        }
        // The same three voices for the quantum (`RealizeOptions::quantum`).
        if let Some(quantum) = self.options.quantum.or(self.machine.quantum) {
            config.quantum = quantum;
        }
        let mut sched = Scheduler::new(::core::mem::take(&mut self.forest), config);
        // `ThreadingMode::Accel` reads a round's elapsed virtual time off an
        // injected `core::sched::HostClock` and has **no other source of
        // it**: a machine realized in that mode with no clock fails
        // every round with `SchedError::NoHostClock`, which is deliberate
        // where the alternative would be guessing. It is not deliberate that
        // every caller had to know the rule and say so — that is the mode
        // being unusable by anything but a test.
        //
        // So the default is installed here, where the mode is already known.
        // There is exactly one implementation of the trait in the tree
        // (`host::clock::MonotonicClock`, and its own documentation says a
        // second reading of the wall anywhere else is the bug the injection
        // exists to prevent), and the mode is std-only anyway because the
        // acceleration backends are. A front end that wants a different clock
        // still overrides this with `Machine::set_host_clock` after the build.
        #[cfg(feature = "std")]
        if sched.config().mode == crate::sched::ThreadingMode::Accel {
            sched.set_host_clock(Box::new(crate::host::clock::MonotonicClock::new()));
        }
        let devices = self.register_with_scheduler(&mut sched)?;

        // Retain the same port endpoints as the devices, even if the
        // host later removes a name from the rendezvous table.
        use crate::host::chardev::ports;
        let mut char_ports = BTreeMap::new();
        for name in ports::names(&self.options.hosts) {
            if let Some(port) = ports::get(&self.options.hosts, &name)? {
                char_ports.insert(name, port);
            }
        }
        let mut machine = Machine::assemble(MachineParts {
            name: self.machine.name.clone(),
            spaces: shared,
            sched,
            devices,
            char_ports,
            nets,
            sweep,
            shape: ::core::mem::take(&mut self.shape),
            deferred: ::core::mem::take(&mut self.deferred),
            reset_request: crate::device::MachineReset::open(&self.machine_objects).ok(),
        });
        // A machine is born cold, and the sweep that follows a reset is what
        // makes its wire graph consistent (§4.3).
        machine.reset(ResetKind::Cold);
        Ok(machine)
    }

    // -- spaces ------------------------------------------------------------

    fn build_spaces(&mut self) -> Result<()> {
        for space in &self.machine.spaces {
            let at = || format!("space `{}`", space.name);
            let mut r = space.props.reader();
            let bits: u32 = r
                .require_range("width", 1..=64)
                .map_err(|e| config(at(), e.to_string()))?;
            let unassigned = r
                .or_str("unassigned", "fault")
                .map_err(|e| config(at(), e.to_string()))?;
            let endian = r
                .or_str("endian", "little")
                .map_err(|e| config(at(), e.to_string()))?;
            let log = r
                .or("log-unassigned", false)
                .map_err(|e| config(at(), e.to_string()))?;
            // Realize does not assume it was validated: a machine built
            // straight from a `Resolved` still gets told about `unassigend`.
            r.finish().map_err(|e| config(at(), e.to_string()))?;

            let policy = match unassigned {
                "fault" => UnassignedPolicy::FAULT,
                // `open-bus` really is open bus: the read answers with the
                // byte the master last drove (`MemAttrs::bus`). Not the same
                // thing as read-as-ones, which is a bus with pull-ups.
                "open-bus" => UnassignedPolicy::OPEN_BUS,
                "read-as-ones" => UnassignedPolicy::ONES,
                "read-as-zeros" => UnassignedPolicy::ZEROS,
                other => {
                    return Err(config(at(), format!("unknown unassigned policy `{other}`")));
                }
            };
            let policy = if log { policy.logged() } else { policy };
            let endian = match endian {
                "little" => Endian::Little,
                "big" => Endian::Big,
                other => return Err(config(at(), format!("unknown byte order `{other}`"))),
            };
            self.spaces.push((
                space.name.clone(),
                AddressSpace::new(space.name.clone(), bits)
                    .with_unassigned(policy)
                    .with_endian(endian),
            ));
        }
        Ok(())
    }

    // -- clocks ------------------------------------------------------------

    fn build_clocks(&mut self) -> Result<()> {
        let mut osc_roots = Vec::with_capacity(self.machine.oscillators.len());
        for osc in &self.machine.oscillators {
            let hz = to_clock_rational(&osc.hz).ok_or_else(|| {
                config(
                    format!("osc `{}`", osc.name),
                    "frequency is not a positive rational that fits in 64 bits",
                )
            })?;
            let root = self.forest.add_oscillator(&osc.name, hz)?;
            osc_roots.push(root);
        }

        // An object's domain may hang off another object's domain, so the
        // order is a dependency order rather than declaration order. The graph
        // is tiny; repeated passes are simpler than a topological sort and give
        // a better error, because whatever is left when progress stops is
        // exactly the cycle.
        let mut assigned: Vec<Option<DomainId>> = alloc::vec![None; self.machine.objects.len()];
        let mut pending: Vec<usize> = self
            .machine
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| o.clock.is_some())
            .map(|(i, _)| i)
            .collect();

        while !pending.is_empty() {
            let mut progress = false;
            let mut next = Vec::new();
            for i in pending {
                let object = &self.machine.objects[i];
                let clock = object.clock.expect("filtered to objects with a clock");
                let parent = match parent_of(&clock, &osc_roots, &assigned) {
                    ParentLookup::Ready(id) => id,
                    ParentLookup::Waiting => {
                        next.push(i);
                        continue;
                    }
                    ParentLookup::Missing(name) => {
                        return Err(config(
                            object.name.clone(),
                            format!("clock parent `{name}` has no clock domain of its own"),
                        ));
                    }
                };
                let id = self
                    .forest
                    .add_domain(&object.name, parent, clock.mul, clock.div)?;
                assigned[i] = Some(id);
                progress = true;
            }
            if !progress {
                let names: Vec<&str> = next
                    .iter()
                    .map(|i| self.machine.objects[*i].name.as_str())
                    .collect();
                return Err(config(
                    self.machine.name.clone(),
                    format!(
                        "clock domains form a cycle: {}; one of them must divide an oscillator",
                        list(&names)
                    ),
                ));
            }
            pending = next;
        }
        self.assigned = assigned;
        Ok(())
    }

    // -- devices -----------------------------------------------------------

    fn construct(&mut self) -> Result<()> {
        for (i, object) in self.machine.objects.iter().enumerate() {
            // The registry is the class table of record even for a bound
            // class: `rsemu devices` and the validator read it, and a class
            // that exists only in a binding would be invisible to both.
            let Some(class) = self.registry.get(&object.class) else {
                // `create` composes the "is its feature enabled?" message and
                // the near-miss suggestion; `get` cannot, and reproducing them
                // here would be a second copy to keep in step.
                return Err(self
                    .registry
                    .create(&object.class, &object.props)
                    .err()
                    .unwrap_or_else(|| Error::UnknownClass(object.class.clone())));
            };
            // Requester ids are 1-based: `RequesterId::ANONYMOUS` is 0 and
            // means "nobody in particular", which no device is.
            let requester = RequesterId(u32::try_from(i + 1).unwrap_or(u32::MAX));
            // Media slots become bytes here, before construction, so a device
            // is fully built by `new(props)` (§4.4) and never has to reach out
            // for its own image.
            let bound = self.bind_media(object, class)?;
            // Every device is read against this build's host objects, so
            // `port = "console"` reaches a `CharPort` nothing outside this
            // machine can also reach (`core::hosts`). One `Props` clone per
            // device at build time, and nothing in the run path.
            let props = bound
                .unwrap_or_else(|| object.props.clone())
                .with_hosts(Arc::clone(&self.options.hosts))
                .with_machine_objects(Arc::clone(&self.machine_objects));
            let (device, instance) = match self.bindings.get(&object.class) {
                Some(ctor) => {
                    let instance = ctor(&props).map_err(|e| {
                        self.failed.set(Some(i));
                        in_object(object, e)
                    })?;
                    check_class(&object.name, class.name, instance.class().name)?;
                    let device: Arc<dyn Device> = instance.clone();
                    (device, Some(instance))
                }
                None => {
                    let device: Arc<dyn Device> =
                        Arc::from(self.registry.create(&object.class, &props).map_err(|e| {
                            self.failed.set(Some(i));
                            in_object(object, e)
                        })?);
                    check_class(&object.name, class.name, device.class().name)?;
                    (device, None)
                }
            };
            self.shape.add_device(&object.name, class.name)?;
            self.built.push(Built {
                path: object.name.clone(),
                class,
                device,
                instance,
                domain: self.assigned[i],
                space: object.space.map(|SpaceId(id)| id as usize),
                requester,
            });
        }
        Ok(())
    }

    /// Substitute bound bytes for every media slot `object` names.
    ///
    /// Returns `None` when the object has no media property at all, which is
    /// every object in most machines — the common path clones nothing.
    fn bind_media(
        &self,
        object: &crate::machine::resolver::Object,
        class: &'static DeviceClass,
    ) -> Result<Option<Props>> {
        let mut out: Option<Props> = None;
        for spec in class
            .properties
            .iter()
            .filter(|p| p.kind == ValueKind::Media)
        {
            let slot = match object.props.get(spec.name) {
                // Already bytes: a caller built the `Props` itself, which is
                // how a test or an embedder skips the slot dance entirely.
                None | Some(Value::Media(_)) => continue,
                Some(Value::Str(slot)) => slot,
                Some(other) => {
                    return Err(config(
                        object.name.clone(),
                        format!(
                            "`{}` takes the name of a media slot, not {} {other}",
                            spec.name,
                            other.kind()
                        ),
                    ));
                }
            };
            let (slot, optional) = match slot.strip_suffix(OPTIONAL_SLOT) {
                Some(name) => (name, true),
                None => (slot.as_str(), false),
            };
            if optional && self.options.media.get(slot).is_none() {
                // Nothing bound to an optional slot: the device builds as if
                // the file had not named one.
                out.get_or_insert_with(|| object.props.clone())
                    .remove(spec.name);
                continue;
            }
            let media = self.options.media.get(slot).ok_or_else(|| {
                let bound: Vec<&str> = self.options.media.slots().collect();
                config(
                    object.name.clone(),
                    format!(
                        "`{}` names the media slot `{slot}`, which nothing is bound to; bound \
                         slots are {}",
                        spec.name,
                        list(&bound)
                    ),
                )
            })?;
            out.get_or_insert_with(|| object.props.clone())
                .insert(spec.name, Value::Media(media.clone()));
        }
        Ok(out)
    }

    fn realize_devices(&mut self) -> Result<()> {
        for i in 0..self.built.len() {
            let device = Arc::clone(&self.built[i].device);
            let path = self.built[i].path.clone();
            let requester = self.built[i].requester;
            let mut ctx =
                RealizeCtx::new(&path, requester, &mut self.deferred, &self.options.hosts)
                    .with_machine_objects(&self.machine_objects);
            let outcome = device.realize(&mut ctx);
            // Drain whatever the handler queued before deciding what to do
            // with its result: an action pushed by a realize that then failed
            // still has to run, or the device is left mid-operation.
            self.deferred.drain();
            outcome?;
            self.realized += 1;
        }
        Ok(())
    }

    /// Undo realize, in reverse order, on the way out of a failure.
    ///
    /// Errors from `unrealize` are dropped: the machine is being abandoned and
    /// there is nothing left to report them to. The first failure is what the
    /// caller wanted to know.
    fn unrealize_all(&mut self) {
        for i in (0..self.realized).rev() {
            let device = Arc::clone(&self.built[i].device);
            let path = self.built[i].path.clone();
            let requester = self.built[i].requester;
            let mut ctx =
                RealizeCtx::new(&path, requester, &mut self.deferred, &self.options.hosts)
                    .with_machine_objects(&self.machine_objects);
            let _ = device.unrealize(&mut ctx);
        }
        self.deferred.drain();
    }

    /// Hand each device its clock domain, its address space, a route to a
    /// sibling's [`Export`], and a route to a sibling [`Instance`].
    ///
    /// Takes `&self`: every device is already built, and the context borrows
    /// the same table this loop walks, which is what lets one device reach
    /// another here. A link is not a dependency edge, so file order does not
    /// matter.
    fn bind_devices(&self, spaces: &[(String, Arc<AddressSpace>)]) -> Result<()> {
        for built in &self.built {
            let Some(instance) = built.instance.as_ref() else {
                continue;
            };
            let ctx = BindCtx {
                path: &built.path,
                requester: built.requester,
                domain: built.domain,
                space: built.space.and_then(|i| spaces.get(i)).map(|(_, s)| s),
                spaces,
                peers: &self.built,
                clocks: &self.forest,
            };
            instance.bind(&ctx)?;
        }
        Ok(())
    }

    /// Hand every runnable device — and every lazily-advanced one — to the
    /// scheduler, and produce the machine's device table.
    ///
    /// Borrows rather than consumes `self.built`: a failure here still has to
    /// be able to unrealize what was realized, and a device table that has been
    /// moved out cannot be walked back.
    ///
    /// # Lazily advanced devices (§4.2)
    ///
    /// A class that says [`Device::is_lazy`] is registered on its clock domain
    /// and handed the [`LazyHandle`](crate::sched::LazyHandle) back, so
    /// that its own `MemOps::read` can catch it up. The handle rather than a
    /// wrapper around the region, for two reasons: a device knows which of its
    /// registers are sampled and which are not, and a `map` statement may name
    /// several windows of one device (the APU names three), which a per-mapping
    /// wrapper would have to reproduce and keep in step.
    fn register_with_scheduler(&self, sched: &mut Scheduler) -> Result<Vec<DeviceEntry>> {
        let mut out = Vec::with_capacity(self.built.len());
        for built in &self.built {
            let mut runnable = None;
            if let Some(instance) = built.instance.as_ref()
                && instance.is_runnable()
            {
                let domain = built.domain.ok_or_else(|| {
                    config(
                        built.path.clone(),
                        "a device that takes execution budgets needs a clock domain",
                    )
                })?;
                let id =
                    sched.add_runnable(domain, Box::new(RunAdapter::new(Arc::clone(instance))));
                let cursor = sched
                    .runnable_cursor(id)
                    .and_then(|cursor| {
                        // So a device answering one of this runnable's
                        // accesses can find where it stands
                        // (`LazyHandle::reader_tick`).
                        sched.bind_requester(id, built.requester.0)?;
                        Ok(cursor)
                    })
                    .map_err(|e| config(built.path.clone(), e.to_string()))?;
                built.device.attach_cursor(cursor.clone());
                // Coupling (`TickCursor::couple`, `interleave`) is the
                // deterministic round's, and the dispatched rounds run without
                // it: two processors in flight at once see each other's
                // signals when the host lets them, which is what `parallel`
                // promises. A coupled board is not refused there: it runs
                // each processor on a thread of its own, a processor asleep
                // keeps no further ahead than the one awake and waits for it
                // (`core::sched::Peers`) — which is what coupling bought the
                // deterministic round — and a device's event that a
                // processor's access starts still ends the round where it
                // falls (`Scheduler::run_quantum_dispatched`).
                runnable = Some(id);
            }
            let mut lazy = None;
            if built.device.is_lazy() {
                let domain = built
                    .domain
                    .or_else(|| built.device.lazy_domain())
                    .ok_or_else(|| {
                        config(
                            built.path.clone(),
                            "a device that is advanced on access needs a clock domain: its tick is \
                             counted in one, and catch-up has no target without it",
                        )
                    })?;
                sched
                    .forest()
                    .domain(domain)
                    .map_err(|e| config(built.path.clone(), e.to_string()))?;
                let id = sched.add_lazy_device(
                    domain,
                    Box::new(LazyAdapter::new(
                        Arc::clone(&built.device),
                        !self.options.catch_up_every_round,
                    )),
                );
                let handle = sched
                    .lazy_handle(id)
                    .map_err(|e| config(built.path.clone(), e.to_string()))?;
                built.device.attach_lazy(handle);
                lazy = Some(id);
            }
            // The clock-control seam, handed to everything: a device that does
            // not drive a clock never overrides the method and never learns it
            // exists. After `bind`, so a controller already knows which of its
            // peers' domains are its outputs.
            built.device.attach_clock_control(sched.clock_control());
            out.push(DeviceEntry {
                path: built.path.clone(),
                class: built.class,
                device: Arc::clone(&built.device),
                instance: built.instance.clone(),
                domain: built.domain,
                space: built.space,
                requester: built.requester,
                runnable,
                lazy,
            });
        }
        Ok(out)
    }

    // -- the memory map ----------------------------------------------------

    fn map_regions(&mut self) -> Result<Vec<(String, AddressSpace)>> {
        let spaces = ::core::mem::take(&mut self.spaces);
        // Built in statement order, then applied one space at a time. Two
        // passes rather than one because a topology guard is where a batch of
        // maps becomes a single flatten, and two guards at once is a lock-order
        // violation — so consecutive statements naming different spaces would
        // otherwise reopen a guard per statement. Order *within* a space is
        // preserved, which is the only order the overlap tie-break reads.
        let mut queued: Vec<(usize, SpaceMapping)> = Vec::new();
        for mapping in &self.machine.maps {
            let index = mapping.space.0 as usize;
            let Some((name, _)) = spaces.get(index) else {
                return Err(config(
                    self.machine.name.clone(),
                    format!("mapping names address space {index}, which does not exist"),
                ));
            };
            let at = format!("map {} {:#x}", name, mapping.base);
            let region = self.window(&mapping.target, mapping.size, &at)?;
            let (priority, endian, perms, bridge) = mapping_attrs(mapping, &at)?;
            let region = match bridge {
                // A bus bridge between the space and the region charges the
                // master of every access for crossing it (`core::space`'s
                // `bridge` module); the region answers as it did.
                Some(name) => {
                    let port = self.bridge(&name, &at)?;
                    Arc::new(Region::bridged(
                        format!("{}@{name}", region.name()),
                        &region,
                        &port,
                    )?)
                }
                None => region,
            };
            let region = match endian {
                // Per-mapping byte order is a property of the *window*, not of
                // the target — a 16-bit big-endian aperture onto a
                // little-endian device is an ordinary thing (§4.1) — so it
                // takes an alias to carry it.
                Some(e) => {
                    let order = match e {
                        Endian::Little => "little",
                        Endian::Big => "big",
                    };
                    Arc::new(
                        Region::alias(
                            format!("{}@{order}-endian", region.name()),
                            region,
                            0,
                            mapping.size,
                        )?
                        .with_endian(e),
                    )
                }
                None => region,
            };
            self.shape
                .add_region(name, region.name(), mapping.base, mapping.size);
            queued.push((
                index,
                SpaceMapping::new(region, mapping.base)
                    .with_priority(priority)
                    .with_perms(perms),
            ));
        }
        for (index, (_, space)) in spaces.iter().enumerate() {
            if !queued.iter().any(|(i, _)| *i == index) {
                continue;
            }
            let mut topo = space.topology();
            for (i, m) in &queued {
                if *i == index {
                    topo.map_with(m.clone())?;
                }
            }
        }
        Ok(spaces)
    }

    /// The region a `map` statement puts at its base, clipped to `size`.
    fn window(&self, target: &MapTarget, size: u64, at: &str) -> Result<RegionRef> {
        match target {
            MapTarget::Region { .. } => {
                let region = self.base_region(target, at)?;
                match size.cmp(&region.len()) {
                    ::core::cmp::Ordering::Equal => Ok(region),
                    ::core::cmp::Ordering::Less => Ok(Arc::new(Region::alias(
                        format!("{}[{size:#x}]", region.name()),
                        region,
                        0,
                        size,
                    )?)),
                    ::core::cmp::Ordering::Greater => Err(config(
                        at.to_string(),
                        format!(
                            "`{}` is {:#x} bytes but the mapping is {size:#x}; use mirror() to \
                             repeat it",
                            region.name(),
                            region.len()
                        ),
                    )),
                }
            }
            MapTarget::Mirror { inner, .. } => {
                let region = self.base_region(inner, at)?;
                Ok(Arc::new(Region::mirror(
                    format!("mirror({})", region.name()),
                    region,
                    size,
                )?))
            }
            MapTarget::Alias { inner, offset, .. } => {
                let region = self.base_region(inner, at)?;
                Ok(Arc::new(Region::alias(
                    format!("alias({}+{offset:#x})", region.name()),
                    region,
                    *offset,
                    size,
                )?))
            }
            MapTarget::Split { .. } => {
                let region = self.base_region(target, at)?;
                if region.len() == size {
                    return Ok(region);
                }
                Err(config(
                    at.to_string(),
                    format!(
                        "`{}` is {:#x} bytes but the mapping is {size:#x}",
                        region.name(),
                        region.len()
                    ),
                ))
            }
        }
    }

    /// The region a target names, at its natural size.
    fn base_region(&self, target: &MapTarget, at: &str) -> Result<RegionRef> {
        match target {
            MapTarget::Region { object, region, .. } => {
                let built = self.device(*object, at)?;
                let name = region.as_deref().unwrap_or("");
                let instance = built.instance.as_ref().ok_or_else(|| {
                    config(
                        at.to_string(),
                        format!(
                            "`{}` is class `{}`, which publishes no regions to this build",
                            built.path, built.class.name
                        ),
                    )
                })?;
                instance.region(name).ok_or_else(|| {
                    config(
                        at.to_string(),
                        if name.is_empty() {
                            format!("`{}` has no region of its own", built.path)
                        } else {
                            format!("`{}` has no region `{name}`", built.path)
                        },
                    )
                })
            }
            MapTarget::Split { reads, writes, .. } => {
                let reads = self.base_region(reads, at)?;
                let writes = self.base_region(writes, at)?;
                Ok(Arc::new(Region::split(
                    format!("split({}, {})", reads.name(), writes.name()),
                    reads,
                    writes,
                )?))
            }
            // A window with no size of its own is just its target; the outer
            // window is what carries the size.
            MapTarget::Mirror { inner, .. } => self.base_region(inner, at),
            MapTarget::Alias { inner, offset, .. } => {
                let region = self.base_region(inner, at)?;
                let len = region.len().checked_sub(*offset).ok_or_else(|| {
                    config(
                        at.to_string(),
                        format!(
                            "alias offset {offset:#x} is past the end of `{}`",
                            region.name()
                        ),
                    )
                })?;
                Ok(Arc::new(Region::alias(
                    format!("alias({}+{offset:#x})", region.name()),
                    region,
                    *offset,
                    len,
                )?))
            }
        }
    }

    // -- wires -------------------------------------------------------------

    /// Build one net per connected group of pins, then hand out the sources.
    ///
    /// A net is a *connected component* of the wire statements, not one
    /// statement: `a.out -> c.in` and `b.out -> c.in` are one piece of copper
    /// with two drivers, which is exactly what §4.3's wired-OR is and what
    /// `Wire`'s per-source state exists for.
    fn build_wires(&mut self) -> Result<(Vec<Net>, Vec<PinRef>)> {
        let mut pins = Pins::default();
        // A `pull` is written on a wire statement but is a property of the
        // *net*, so it is collected against a pin here and folded onto that
        // pin's component once every union has happened.
        let mut pulls: Vec<(usize, Pull, usize)> = Vec::new();
        // The statements themselves, kept because a component is coarser than
        // they are: which drivers reach *this* input pin is a per-pin fact, and
        // the union-find has thrown it away by the time the net is built. See
        // `drivers_of`.
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for (index, wire) in self.machine.wires.iter().enumerate() {
            let from = pins.intern(wire.from.object, &wire.from.port);
            let to = pins.intern(wire.to.object, &wire.to.port);
            pins.drives[from] = true;
            pins.receives[to] = true;
            pins.union(from, to);
            edges.push((from, to));
            if let Some(value) = wire.props.get("pull") {
                let word = value.as_str().unwrap_or_default();
                let pull = Pull::from_name(word).ok_or_else(|| {
                    // The validator says this first and with a caret; realize
                    // must not depend on having been validated.
                    let object = self
                        .machine
                        .object(wire.from.object)
                        .map_or("?", |o| o.name.as_str());
                    config(
                        format!("wire {object}.{}", wire.from.port),
                        format!(
                            "`pull = \"{word}\"` is not a resistor; expected `\"up\"`, \
                             `\"down\"` or `\"none\"`"
                        ),
                    )
                })?;
                pulls.push((from, pull, index));
            }
        }
        // `wire gnd -> keypad.row0`: the rail is one more driver of the net,
        // interned under a key no object can have. Its statements are numbered
        // after the wires' in a `pull` diagnostic, which is the order the
        // resolver keeps them in.
        for (offset, tie) in self.machine.ties.iter().enumerate() {
            let index = self.machine.wires.len() + offset;
            let from = pins.intern_rail(tie.rail);
            let to = pins.intern(tie.to.object, &tie.to.port);
            pins.drives[from] = true;
            pins.receives[to] = true;
            pins.union(from, to);
            edges.push((from, to));
            if let Some(value) = tie.props.get("pull") {
                let word = value.as_str().unwrap_or_default();
                let pull = Pull::from_name(word).ok_or_else(|| {
                    config(
                        format!("wire {} -> {}", tie.rail, tie.to.port),
                        format!(
                            "`pull = \"{word}\"` is not a resistor; expected `\"up\"`, \
                             `\"down\"` or `\"none\"`"
                        ),
                    )
                })?;
                pulls.push((from, pull, index));
            }
        }

        let allocator = WireIdAllocator::new();
        let mut nets: Vec<Net> = Vec::new();
        let mut ids: Vec<WireId> = alloc::vec![WireId::NONE; pins.len()];

        // Group pins by their root, in first-appearance order, so two runs over
        // one file build the nets and allocate the ids identically.
        let mut members: Vec<(usize, Vec<usize>)> = Vec::new();
        for pin in 0..pins.len() {
            let root = pins.find(pin);
            match members.iter_mut().find(|(r, _)| *r == root) {
                Some((_, group)) => group.push(pin),
                None => members.push((root, alloc::vec![pin])),
            }
        }

        for (root, group) in members {
            let sources: Vec<usize> = group.iter().copied().filter(|p| pins.drives[*p]).collect();
            let rail = self.rail_of(&pins, &sources)?;
            for pin in &sources {
                ids[*pin] = allocator.alloc();
            }
            let source_ids: Vec<WireId> = sources.iter().map(|p| ids[*p]).collect();
            // One net, one answer. A `pull` written anywhere on the component
            // decides the whole of it, and two statements that disagree are a
            // description error rather than a race — the copper cannot carry
            // two different resistors.
            let mut mode = NetMode::PerSink;
            let mut declared_at: Option<usize> = None;
            for (pin, pull, index) in pulls.iter().copied() {
                if pins.find(pin) != root {
                    continue;
                }
                match declared_at {
                    Some(first) if mode.pull() != pull => {
                        let (object, port) = pins.pin(pin);
                        let at = self.device(object, "wire")?.path.clone();
                        return Err(config(
                            at,
                            format!(
                                "this net already has `pull = \"{}\"` from the wire statement \
                                 declaring `{port}`'s net (statement {}), and `pull = \"{}\"` on \
                                 statement {} contradicts it",
                                mode.pull().name(),
                                first + 1,
                                pull.name(),
                                index + 1,
                            ),
                        ));
                    }
                    _ => {
                        mode = NetMode::Resolved(pull);
                        declared_at = Some(index);
                    }
                }
            }
            let mut builder = Wire::builder().sources(&source_ids).mode(mode);
            let receivers: Vec<usize> = group
                .iter()
                .copied()
                .filter(|p| pins.receives[*p])
                .collect();
            for pin in receivers.iter().copied() {
                let (object, port) = pins.pin(pin);
                let built = self.device(object, "wire")?;
                let instance = built.instance.as_ref().ok_or_else(|| {
                    config(
                        built.path.clone(),
                        format!(
                            "class `{}` publishes no pins to this build, so `{port}` cannot be \
                             driven",
                            built.class.name
                        ),
                    )
                })?;
                // **The pin's own drivers, not the net's.** A component grows
                // by sharing a pin, so one `st.dma` request line wired to two
                // streams merges every other request on those streams' nets
                // into one blob; handing each sink the whole blob would have a
                // stream served by a peripheral no `wire` statement ever
                // connected to it. On the silicon each input has its own OR
                // gate over the lines that reach it, and this is that gate.
                // For a net where every driver does reach every receiver —
                // which is every shared-interrupt line in this tree — the two
                // lists are the same.
                let mine = drivers_of(&edges, &ids, pin);
                let sink = instance.sink(port, &mine).ok_or_else(|| {
                    config(
                        built.path.clone(),
                        format!("no input pin `{port}` on this device"),
                    )
                })?;
                // Weak, always: the machine owns devices and a wire merely
                // refers to them, which is the weak edge §4.3 requires so an
                // IRQ/ack loop does not leak.
                builder = builder.sink_weak(Arc::downgrade(&sink.sink), sink.line);
            }
            let wire = builder.build_shared();

            let mut refs = Vec::with_capacity(sources.len());
            for pin in sources {
                // A rail has no device to hand its source to: the machine
                // holds the id and drives it in the sweep.
                if pins.rails[pin].is_some() {
                    continue;
                }
                let (object, port) = pins.pin(pin);
                let built = self.device(object, "wire")?;
                let instance = built.instance.as_ref().ok_or_else(|| {
                    config(
                        built.path.clone(),
                        format!(
                            "class `{}` publishes no pins to this build, so `{port}` cannot drive",
                            built.class.name
                        ),
                    )
                })?;
                instance
                    .connect(port, WireSource::new(Arc::clone(&wire), ids[pin]))
                    .map_err(|e| config(built.path.clone(), e.to_string()))?;
                // The reverse half of a vectored interrupt (`core::wire`'s
                // `IntAck`): a controller that answers an acknowledge cycle
                // offers a handler here, and every CPU on the same net is told
                // about it. Weak, for the same reason the sinks are: the
                // machine owns devices and the wire only refers to them.
                if let Some(ack) = instance.int_ack(port) {
                    let weak = Arc::downgrade(&ack);
                    for sink_pin in receivers.iter().copied() {
                        let (sink_object, sink_port) = pins.pin(sink_pin);
                        let sink_built = self.device(sink_object, "wire")?;
                        if let Some(sink_instance) = sink_built.instance.as_ref() {
                            sink_instance.attach_int_ack(sink_port, Weak::clone(&weak));
                        }
                    }
                    // Nothing here keeps `ack` alive: the driving device owns
                    // it, exactly as it owns the `Arc` behind a `SinkPin`. A
                    // device that built one on the fly would hand out a weak
                    // reference that is already dead, which is the same
                    // contract `Device::sink` has.
                    drop(ack);
                }
                // The data half of a DMA request line, by the same route: the
                // peripheral drives `DRQ`, and the controller on the other end
                // of that net is what moves its bytes.
                if let Some(peer) = instance.dma_peripheral(port) {
                    let weak = Arc::downgrade(&peer);
                    for sink_pin in receivers.iter().copied() {
                        let (sink_object, sink_port) = pins.pin(sink_pin);
                        let sink_built = self.device(sink_object, "wire")?;
                        if let Some(sink_instance) = sink_built.instance.as_ref() {
                            sink_instance.attach_dma_peripheral(sink_port, Weak::clone(&weak));
                        }
                    }
                    drop(peer);
                }
                // And the half of a *local* interrupt controller that no level
                // can carry: the INIT/Start-Up pair that starts a second
                // processor, and the base register the processor reads through
                // its own `RDMSR` (`core::wire`'s `LocalController`). It
                // travels the same net as the interrupt it drives, because on
                // the hardware it *is* the same connection — the controller is
                // inside the processor it interrupts.
                if let Some(peer) = instance.local_controller(port) {
                    let weak = Arc::downgrade(&peer);
                    for sink_pin in receivers.iter().copied() {
                        let (sink_object, sink_port) = pins.pin(sink_pin);
                        let sink_built = self.device(sink_object, "wire")?;
                        if let Some(sink_instance) = sink_built.instance.as_ref() {
                            sink_instance.attach_local_controller(sink_port, Weak::clone(&weak));
                        }
                    }
                    drop(peer);
                }
                refs.push(PinRef {
                    device: object.0 as usize,
                    port: port.to_string(),
                    id: ids[pin],
                });
            }
            nets.push(Net {
                wire,
                sources: refs,
                rail: rail.map(|(rail, pin)| (rail, ids[pin])),
            });
        }

        Ok((nets, self.sweep_order(&pins, &ids)?))
    }

    /// The supply rail a net's drivers include, and which of them it is.
    ///
    /// A rail is the only driver a net tied to it may have. The validator says
    /// so first and points at both statements; this is the same rule, because
    /// realize must not depend on having been validated, and it is what keeps a
    /// short out of a built machine rather than leaving it to a contention
    /// count.
    fn rail_of(&self, pins: &Pins, sources: &[usize]) -> Result<Option<(Rail, usize)>> {
        let mut rail: Option<(Rail, usize)> = None;
        for pin in sources.iter().copied() {
            if let Some(this) = pins.rails[pin] {
                match rail {
                    Some((first, _)) if first != this => {
                        return Err(config(
                            format!("wire {this}"),
                            format!(
                                "a net tied to `{first}` is also tied to `{this}`: the two \
                                 rails are shorted together"
                            ),
                        ));
                    }
                    Some(_) => {}
                    None => rail = Some((this, pin)),
                }
            }
        }
        let Some((rail, _)) = rail else {
            return Ok(None);
        };
        if let Some(other) = sources.iter().copied().find(|p| pins.rails[*p].is_none()) {
            let (object, port) = pins.pin(other);
            let at = self.device(object, "wire")?.path.clone();
            return Err(config(
                at,
                format!(
                    "`{port}` drives a net that is tied to `{rail}`; a rail is the only driver a \
                     net tied to it may have"
                ),
            ));
        }
        Ok(sources
            .iter()
            .copied()
            .find(|p| pins.rails[*p].is_some())
            .map(|p| (rail, p)))
    }

    /// The order the sweep announces levels in (§4.3), as pins.
    fn sweep_order(&self, pins: &Pins, ids: &[WireId]) -> Result<Vec<PinRef>> {
        let mut table = ClassTable::new();
        for built in &self.built {
            if let Some(instance) = built.instance.as_ref()
                && instance.combinational()
            {
                table.insert(ClassSchema::new(built.class.name).combinational());
            }
        }
        // `realize_order` is the one computation: it returns the order *and*
        // rejects the combinational cycles that would have no order. Recomputing
        // it here would be two rules that could disagree.
        let order = realize_order(self.machine, &table).map_err(|d| Error::Config {
            at: self.machine.name.clone(),
            message: d.message,
        })?;

        let mut seen = alloc::vec![false; pins.len()];
        let mut out = Vec::new();
        for index in order {
            let Some(wire) = self.machine.wires.get(index) else {
                continue;
            };
            let Some(pin) = pins.lookup(wire.from.object, &wire.from.port) else {
                continue;
            };
            if ::core::mem::replace(&mut seen[pin], true) {
                continue;
            }
            out.push(PinRef {
                device: wire.from.object.0 as usize,
                port: wire.from.port.clone(),
                id: ids[pin],
            });
        }
        Ok(out)
    }

    /// The bridge the object called `name` publishes, for a mapping's
    /// `bridge` attribute.
    fn bridge(&self, name: &str, at: &str) -> Result<BridgePort> {
        let Some(built) = self.built.iter().find(|b| b.path == name) else {
            return Err(config(
                at.to_string(),
                format!(
                    "names `{name}` as its bridge, but this machine has no object called `{name}`"
                ),
            ));
        };
        let not_one = || {
            config(
                at.to_string(),
                format!(
                    "names `{name}` as its bridge, but `{name}` is a `{}` and publishes no {}",
                    built.class.name,
                    ExportId::BUS_BRIDGE
                ),
            )
        };
        let export = built
            .device
            .export(ExportId::BUS_BRIDGE)
            .ok_or_else(not_one)?;
        let handle = export.opaque().ok_or_else(not_one)?;
        Arc::clone(handle)
            .downcast::<BridgePort>()
            .map(|port| (*port).clone())
            .map_err(|_| not_one())
    }

    fn device(&self, id: ObjectId, at: &str) -> Result<&Built> {
        self.built
            .get(id.0 as usize)
            .ok_or_else(|| config(at.to_string(), format!("object {} does not exist", id.0)))
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// The wire ids of the sources a `wire` statement points at `pin`.
///
/// Sorted and deduplicated, so a [`FanIn`](crate::wire::FanIn) built from
/// it is identical across runs and two statements naming the same driver twice
/// collapse — which is what `wire a.out -> b.in` written twice means.
fn drivers_of(edges: &[(usize, usize)], ids: &[WireId], pin: usize) -> Vec<WireId> {
    let mut out: Vec<WireId> = edges
        .iter()
        .filter(|(_, to)| *to == pin)
        .map(|(from, _)| ids[*from])
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Interned wire pins with a union-find over them.
#[derive(Debug, Default)]
struct Pins {
    names: Vec<(ObjectId, String)>,
    index: BTreeMap<(u32, String), usize>,
    parent: Vec<usize>,
    drives: Vec<bool>,
    receives: Vec<bool>,
    /// Which pins are a supply rail rather than a device's pin.
    rails: Vec<Option<Rail>>,
}

impl Pins {
    fn intern(&mut self, object: ObjectId, port: &str) -> usize {
        let key = (object.0, port.to_string());
        if let Some(i) = self.index.get(&key) {
            return *i;
        }
        let i = self.names.len();
        self.names.push((object, port.to_string()));
        self.index.insert(key, i);
        self.parent.push(i);
        self.drives.push(false);
        self.receives.push(false);
        self.rails.push(None);
        i
    }

    /// A supply rail, as one pin however many statements name it.
    ///
    /// Keyed past every object id the resolver can hand out, so it cannot
    /// collide with a device's pin; [`Pins::rails`] is what says it is not one.
    fn intern_rail(&mut self, rail: Rail) -> usize {
        let i = self.intern(ObjectId(u32::MAX), rail.name());
        self.rails[i] = Some(rail);
        i
    }

    fn lookup(&self, object: ObjectId, port: &str) -> Option<usize> {
        self.index.get(&(object.0, port.to_string())).copied()
    }

    fn len(&self) -> usize {
        self.names.len()
    }

    fn pin(&self, i: usize) -> (ObjectId, &str) {
        let (object, port) = &self.names[i];
        (*object, port.as_str())
    }

    fn find(&self, mut x: usize) -> usize {
        // No path compression: `&self` keeps the caller's borrows simple and a
        // machine's wire graph is a handful of pins deep.
        while self.parent[x] != x {
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            // The lower index wins, so the net's identity is its
            // first-appearing pin whatever order the statements merge in.
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[hi] = lo;
        }
    }
}

/// Where a clock's parent domain came from.
enum ParentLookup {
    /// The parent exists.
    Ready(DomainId),
    /// The parent is another object that has not been given its domain yet.
    Waiting,
    /// The parent is an object with no clock of its own.
    Missing(String),
}

fn parent_of(clock: &Clock, osc_roots: &[DomainId], assigned: &[Option<DomainId>]) -> ParentLookup {
    match clock.parent {
        ClockParent::Osc(id) => match osc_roots.get(id.0 as usize) {
            Some(root) => ParentLookup::Ready(*root),
            None => ParentLookup::Missing(format!("oscillator {}", id.0)),
        },
        ClockParent::Object(id) => match assigned.get(id.0 as usize) {
            Some(Some(domain)) => ParentLookup::Ready(*domain),
            Some(None) => ParentLookup::Waiting,
            None => ParentLookup::Missing(format!("object {}", id.0)),
        },
    }
}

/// `priority`, `endian`, `perms` and `bridge` off a `map` statement's
/// trailing block.
fn mapping_attrs(
    mapping: &Mapping,
    at: &str,
) -> Result<(i32, Option<Endian>, Perms, Option<String>)> {
    let mut r = mapping.props.reader();
    let priority: i32 = r
        .or("priority", 0i32)
        .map_err(|e| config(at.to_string(), e.to_string()))?;
    // Written the way `/proc/*/maps` and `ls` write it, with `-` for a
    // permission the decode withholds: `perms = "r-x"` is a mapping this bus
    // may read and fetch from but not write.
    let perms = match r
        .optional_str("perms")
        .map_err(|e| config(at.to_string(), e.to_string()))?
    {
        Some(text) => parse_perms(text, at)?,
        None => Perms::RWX,
    };
    let endian = match r
        .optional_str("endian")
        .map_err(|e| config(at.to_string(), e.to_string()))?
    {
        Some("little") => Some(Endian::Little),
        Some("big") => Some(Endian::Big),
        Some(other) => {
            return Err(config(
                at.to_string(),
                format!("unknown byte order `{other}`; expected `little` or `big`"),
            ));
        }
        None => None,
    };
    let bridge = r
        .optional_str("bridge")
        .map_err(|e| config(at.to_string(), e.to_string()))?
        .map(String::from);
    let unused = r.unused();
    if !unused.is_empty() {
        return Err(config(
            at.to_string(),
            format!(
                "unknown mapping attribute {}; a mapping takes `priority`, `endian`, `perms` and \
                 `bridge`",
                list(&unused)
            ),
        ));
    }
    Ok((priority, endian, perms, bridge))
}

/// `rwx`, with `-` for a permission this mapping withholds.
fn parse_perms(text: &str, at: &str) -> Result<Perms> {
    let mut perms = Perms::NONE;
    let mut chars = text.chars();
    for (want, present) in [(Perms::READ, 'r'), (Perms::WRITE, 'w'), (Perms::EXEC, 'x')] {
        match chars.next() {
            Some(c) if c == present => perms = perms.union(want),
            Some('-') => {}
            _ => {
                return Err(config(
                    at.to_string(),
                    format!(
                        "`{text}` is not a permission set; write three characters from `rwx`, \
                         with `-` where the mapping withholds one — `r-x`, `rw-`, `---`"
                    ),
                ));
            }
        }
    }
    if chars.next().is_some() {
        return Err(config(
            at.to_string(),
            format!("`{text}` is longer than the three characters `rwx` takes"),
        ));
    }
    Ok(perms)
}

/// A machine-file frequency as a clock-forest one.
///
/// The two `Rational`s are different types on purpose: the description's is
/// signed and 128-bit because an expression can produce anything, and the
/// forest's is unsigned and 64-bit because a frequency is neither negative nor
/// astronomically large. This is the check between them.
fn to_clock_rational(hz: &crate::machine::rational::Rational) -> Option<ClockRational> {
    let num = u64::try_from(hz.numerator()).ok()?;
    let den = u64::try_from(hz.denominator()).ok()?;
    ClockRational::new(num, den).ok()
}

fn check_class(instance: &str, wanted: &str, got: &str) -> Result<()> {
    if wanted == got {
        return Ok(());
    }
    Err(config(
        instance.to_string(),
        format!("class `{wanted}` constructed a device of class `{got}`"),
    ))
}

fn config(at: impl Into<String>, message: impl Into<String>) -> Error {
    Error::Config {
        at: at.into(),
        message: message.into(),
    }
}

/// `` `a`, `b` `` — the same shape the validator's messages use.
fn list(names: &[&str]) -> String {
    let mut out = String::new();
    for (i, name) in names.iter().enumerate() {
        if i != 0 {
            out.push_str(", ");
        }
        out.push('`');
        out.push_str(name);
        out.push('`');
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

#[cfg(test)]
mod tests;
