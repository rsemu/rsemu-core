//! Access attributes, region-level access constraints, and the [`MemOps`]
//! trait every I/O region is driven through (`ROADMAP.md` §4.1).

use crate::error::BusError;
use crate::value::{Endian, Width};
use ::core::fmt;

/// The result of a guest access.
///
/// Three outcomes, never two: `Ok`, a bus fault ([`BusError::Unassigned`] or
/// [`BusError::BadAccess`]), and [`BusError::Retry`]. `Retry` is only legal
/// *before* any side effect or partial transfer; the dispatcher downgrades a
/// late one to [`BusError::BadAccess`] rather than re-running a half-completed
/// access.
pub type MemResult<T = ()> = ::core::result::Result<T, BusError>;

/// The terms on which a mapping answers: which directions of access it
/// permits.
///
/// A bit set rather than an enumeration, because the three genuinely combine
/// and every one of the eight combinations is something a real system asks
/// for. The spelling is the one `/proc/*/maps` and `mprotect(2)` use, because
/// level 3's `Prot` **is** this type ([`usermode::Prot`] is an alias): a
/// process's page permissions and a board's decode are the same question asked
/// twice, and answering it twice is how the two drift apart.
///
/// # Where it lives, and why not on the region
///
/// Permission is a property of the **mapping**, not of the region it places. A
/// ROM chip is a ROM chip; whether *this* bus may write to it is a property of
/// the decode in front of it. The same `Arc<RamStore>` can legitimately be
/// read-write in one space and read-only in another, and that is exactly what
/// makes copy-on-write expressible — see [`Mapping::with_perms`].
///
/// Permissions **intersect** down the region tree: a child of a read-only
/// container is read-only however it was mapped, because the container's
/// decode is in front of it.
///
/// [`Mapping::with_perms`]: super::Mapping::with_perms
/// [`usermode::Prot`]: https://docs.rs/rsemu-usermode/latest/rsemu_usermode/struct.Prot.html
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Perms(pub u8);

impl Perms {
    /// Nothing at all. Both directions raise [`BusError::Protected`].
    pub const NONE: Perms = Perms(0);
    /// The mapping may be read.
    pub const READ: Perms = Perms(1);
    /// The mapping may be written.
    pub const WRITE: Perms = Perms(2);
    /// Instructions may be fetched from the mapping.
    ///
    /// **Enforced against a read that says it is a fetch**, and only that: a
    /// master marks one by carrying [`AccessPurpose::FETCH`] in
    /// [`MemAttrs::purpose`], and a read that does not is checked for
    /// [`Perms::READ`] exactly as before. A fetch is checked for `EXEC`
    /// *instead of* `READ`, not as well as it — an execute-only mapping is a
    /// real thing (AArch64 permits `--x` at EL0, and `mprotect(PROT_EXEC)`
    /// asks for it), so requiring [`Perms::RX`] would refuse a mapping the
    /// hardware allows.
    ///
    /// Which cores mark their fetches is written down in the module header of
    /// [`space`](super); the ones that do not are the ones with nowhere to
    /// deliver the fault, and they read exactly as they always did.
    pub const EXEC: Perms = Perms(4);
    /// Readable and writable — ordinary memory.
    pub const RW: Perms = Perms(3);
    /// Readable and executable — a text segment.
    pub const RX: Perms = Perms(5);
    /// Everything, and the default: a mapping that says nothing about
    /// permission permits everything, so a machine that has never heard of
    /// this type behaves exactly as it did before it existed.
    pub const RWX: Perms = Perms(7);

    /// Whether every bit of `other` is set here.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Perms) -> bool {
        self.0 & other.0 == other.0
    }

    /// The union of two permission sets.
    #[must_use]
    pub const fn union(self, other: Perms) -> Perms {
        Perms(self.0 | other.0)
    }

    /// The intersection — what survives passing through a narrower mapping in
    /// front of this one.
    #[inline]
    #[must_use]
    pub const fn intersect(self, other: Perms) -> Perms {
        Perms(self.0 & other.0)
    }

    /// The same permissions, less `other`.
    #[must_use]
    pub const fn without(self, other: Perms) -> Perms {
        Perms(self.0 & !other.0)
    }

    /// Whether this is [`Perms::NONE`].
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

impl Default for Perms {
    /// [`Perms::RWX`] — see the constant for why the permissive value is the
    /// default rather than the restrictive one.
    fn default() -> Self {
        Perms::RWX
    }
}

impl fmt::Display for Perms {
    /// The `rwx` form `/proc/*/maps` uses, so a consumer that prints one does
    /// not have to reinvent the spelling.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bit = |set: bool, c: char| if set { c } else { '-' };
        write!(
            f,
            "{}{}{}",
            bit(self.contains(Perms::READ), 'r'),
            bit(self.contains(Perms::WRITE), 'w'),
            bit(self.contains(Perms::EXEC), 'x'),
        )
    }
}

/// Identifies the bus master behind an access.
///
/// Opaque to the core: a PCI requester ID, an AXI master ID, or a CPU index —
/// whatever the machine assigns. It exists so an IOMMU or a per-master filter
/// has something to key on without the core knowing what a PCI device is
/// (`ROADMAP.md` §15, invariant 1).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct RequesterId(pub u32);

impl RequesterId {
    /// The master that did not identify itself — the default for a CPU access
    /// in a machine with no IOMMU.
    pub const ANONYMOUS: RequesterId = RequesterId(0);
}

impl fmt::Display for RequesterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "requester#{}", self.0)
    }
}

/// What an access is *for*, as opposed to which direction it goes.
///
/// Direction is not here, and deliberately: an access reaches a region through
/// [`MemOps::read`] or [`MemOps::write`], so a `DataRead`/`DataWrite`/`Fetch`
/// enumeration would state the direction a second time and create a value — a
/// write carrying `DataRead` — that means nothing and that some region would
/// eventually believe. What is *not* already implied by the method is what the
/// master wanted the bytes for, and that is what this says.
///
/// A `#[repr(transparent)]` newtype with `pub const` variants rather than the
/// `fetch: bool` the first sketch of this asked for, for the reason the crate
/// prefers that shape generally: it grows. The purposes after `FETCH` are already visible — a
/// hardware page-table walk (which both AArch64's `ESR` and x86's `PFEC`
/// report separately from the access that provoked it), a cache-maintenance
/// operation, a speculative prefetch — and each of those is a *different value
/// of one field* rather than another bool, which would make `fetch && walk`
/// expressible and meaningless.
///
/// Only `FETCH` is enforced. The rest is room, not a promise.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AccessPurpose(pub u8);

impl AccessPurpose {
    /// An ordinary load or store, and the default. A master that has never
    /// heard of this type behaves exactly as it did before it existed.
    pub const DATA: AccessPurpose = AccessPurpose(0);
    /// An instruction fetch: the bytes are going to a decoder.
    ///
    /// Checked against [`Perms::EXEC`] rather than [`Perms::READ`] on the way
    /// through a mapping. A master sets it only if it can turn the resulting
    /// [`BusError::Protected`] into something the guest can see.
    pub const FETCH: AccessPurpose = AccessPurpose(1);

    /// Whether this is [`AccessPurpose::FETCH`].
    #[inline]
    #[must_use]
    pub const fn is_fetch(self) -> bool {
        self.0 == AccessPurpose::FETCH.0
    }
}

impl Default for AccessPurpose {
    /// [`AccessPurpose::DATA`].
    fn default() -> Self {
        AccessPurpose::DATA
    }
}

impl fmt::Display for AccessPurpose {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            AccessPurpose::DATA => f.write_str("data"),
            AccessPurpose::FETCH => f.write_str("fetch"),
            AccessPurpose(n) => write!(f, "purpose#{n}"),
        }
    }
}

/// Everything about an access that is not its address, width, or direction.
///
/// Carried on every access because retrofitting it is a rewrite of every
/// device signature. Constructed from [`MemAttrs::DEFAULT`] (or
/// [`MemAttrs::DEBUG`]) plus `with_*` builders, so adding an attribute later
/// does not break callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct MemAttrs {
    /// Which bus master is asking.
    pub requester: RequesterId,
    /// The access is made in a secure world (ARM TrustZone, and anything
    /// shaped like it).
    pub secure: bool,
    /// The access is made from a privileged mode rather than user code.
    pub privileged: bool,
    /// Part of an exclusive/atomic sequence (`LDREX`/`STREX`, LR/SC).
    ///
    /// A **region-level** attribute, and only that. It says what kind of access
    /// this is so that a region may answer differently — real hardware does:
    /// an exclusive to Device memory is `CONSTRAINED UNPREDICTABLE` on AArch64,
    /// and a bus that cannot carry an exclusive transaction is entitled to say
    /// so rather than to pretend.
    ///
    /// **It is not how the reservation is implemented, and it never was.** The
    /// monitor that a multiprocessor needs is
    /// [`AddressSpace::monitor`](super::AddressSpace::monitor) — a table on the
    /// space, keyed by a slot each core registers, consulted by *every* store
    /// through `SpaceView::write_span` whether or not it carries this flag.
    /// That is what a sibling's ordinary store has to break, and an ordinary
    /// store does not set this bit.
    ///
    /// The distinction is load-bearing enough to be worth the paragraph. This
    /// field once carried a note saying a global monitor "does not exist yet",
    /// and the hypothesis attached to it — that such a monitor would read this
    /// flag back — turned out to be the wrong shape twice over: the interesting
    /// direction is the *unflagged* store, and the identity a monitor needs is
    /// per core, which [`RequesterId`] cannot supply (two `usermode` threads
    /// over one map are two cores with one requester id).
    pub exclusive: bool,
    /// What the master wants the bytes for.
    ///
    /// [`AccessPurpose::FETCH`] on a read is the one thing that makes
    /// [`Perms::EXEC`] mean anything: the permission check asks for `EXEC`
    /// instead of `READ`. Ignored on a write — nothing fetches a store.
    pub purpose: AccessPurpose,
    /// The access comes from a debugger, a monitor, or a snapshot, and **must
    /// have no side effects** — no FIFO pop, no status-bit clear, no pointer
    /// advance (`ROADMAP.md` §15, invariant 5).
    ///
    /// The core honours this by never charging an access to the unassigned
    /// log; every MMIO device is required to honour it in its own handler.
    pub debug: bool,
    /// The last byte this master drove on its data bus.
    ///
    /// A bus is wires, not a function: nothing pulls an unanswered line to a
    /// defined level, so the charge the master itself last put there is what
    /// it reads back. Every machine that decodes fewer addresses than it has
    /// depends on this — a 6502 reading `$4000` gets `$40`, the high byte of
    /// its own operand — and so does every write-only register, which answers
    /// a read by not driving the bus at all.
    ///
    /// Carried on the access rather than remembered by the space because it
    /// belongs to the *master*: two masters on one bus have two latches, and
    /// a DMA cycle updates the one that drove it. A master with no such latch
    /// leaves it zero, which is what a bus with a pull-down does.
    pub bus: u8,
    /// The last byte on the master's **own, on-die** data bus.
    ///
    /// Usually the same byte as [`MemAttrs::bus`], and deliberately not always.
    /// A master with registers on its own die has two buses: the pins, and the
    /// wires inside it. A cycle *another* master ran — a DMA that stole the bus
    /// — moves the pins and not the inside; a read of an on-die register moves
    /// the inside and not the pins.
    ///
    /// The RP2A03 is the case that needs it. `$4015` is on the CPU's die, its
    /// bit 5 comes from the internal bus, and AccuracyCoin's "Internal Data
    /// Bus" test lands a DMC DMA in the middle of a `LDA $4015` to prove the
    /// sample byte does *not* reach it.
    pub core_bus: u8,
}

impl MemAttrs {
    /// An ordinary non-secure, unprivileged, non-debug access.
    pub const DEFAULT: MemAttrs = MemAttrs {
        requester: RequesterId::ANONYMOUS,
        secure: false,
        privileged: false,
        exclusive: false,
        purpose: AccessPurpose::DATA,
        debug: false,
        bus: 0,
        core_bus: 0,
    };

    /// A side-effect-free access, as issued by a debugger or a snapshot.
    ///
    /// Also privileged and secure: a monitor looks at the whole machine, and a
    /// debugger that could not read secure memory would be useless.
    pub const DEBUG: MemAttrs = MemAttrs {
        requester: RequesterId::ANONYMOUS,
        secure: true,
        privileged: true,
        exclusive: false,
        // A debugger disassembling a page reads it; it does not execute it.
        // `MemAttrs::read_perm` refuses to ask for `EXEC` on a debug access
        // whatever this field says, and this field says the same thing anyway.
        purpose: AccessPurpose::DATA,
        debug: true,
        bus: 0,
        core_bus: 0,
    };

    /// Same attributes, from `id`.
    #[must_use]
    pub const fn with_requester(mut self, id: RequesterId) -> Self {
        self.requester = id;
        self
    }

    /// Same attributes, with the secure flag set to `secure`.
    #[must_use]
    pub const fn with_secure(mut self, secure: bool) -> Self {
        self.secure = secure;
        self
    }

    /// Same attributes, with the privileged flag set to `privileged`.
    #[must_use]
    pub const fn with_privileged(mut self, privileged: bool) -> Self {
        self.privileged = privileged;
        self
    }

    /// Same attributes, with the exclusive flag set to `exclusive`.
    #[must_use]
    pub const fn with_exclusive(mut self, exclusive: bool) -> Self {
        self.exclusive = exclusive;
        self
    }

    /// Same attributes, carrying `bus` as the master's last driven byte.
    #[must_use]
    pub const fn with_bus(mut self, bus: u8) -> Self {
        self.bus = bus;
        self
    }

    /// Same attributes, carrying `bus` as the master's own on-die bus value.
    #[must_use]
    pub const fn with_core_bus(mut self, bus: u8) -> Self {
        self.core_bus = bus;
        self
    }

    /// Same attributes, with the debug flag set to `debug`.
    #[must_use]
    pub const fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Same attributes, made for `purpose`.
    ///
    /// The one call a CPU core's fetch path makes that its load path does not.
    #[must_use]
    pub const fn with_purpose(mut self, purpose: AccessPurpose) -> Self {
        self.purpose = purpose;
        self
    }

    /// Whether this access is an instruction fetch.
    #[inline]
    #[must_use]
    pub const fn is_fetch(self) -> bool {
        self.purpose.is_fetch()
    }

    /// The permission a **read** carrying these attributes has to find in the
    /// mapping it lands on.
    ///
    /// One place, because two would drift: the flat view's leaf check and the
    /// JIT's software TLB both ask this question, and an answer that differed
    /// would make a page executable exactly when it got hot.
    ///
    /// A debug access is a data read whatever its purpose says. A monitor
    /// disassembling a range that does not permit execution is doing the one
    /// thing a debugger exists for, and refusing it would buy nothing —
    /// unlike a refused *write*, which prevents a real side effect and is
    /// therefore enforced against a debugger too (`ROADMAP.md` §15,
    /// invariant 5).
    #[inline]
    #[must_use]
    pub const fn read_perm(self) -> Perms {
        if self.purpose.is_fetch() && !self.debug {
            Perms::EXEC
        } else {
            Perms::READ
        }
    }
}

/// Which bus masters a region answers: a filter on *who is asking*, by what
/// [`MemAttrs`] says of them.
///
/// The filter a bus fabric puts in front of a destination — an Arm
/// TrustZone-aware peripheral bridge, the RP2350's ACCESSCTRL, a firewall
/// block — refuses an access by the security state and privilege level it
/// was made with and by which master made it. It is a property of the decode
/// in front of a region as much as of the region, so it can be stated in
/// either place: [`AccessConstraints::masters`] for a region that is built
/// that way, [`Mapping::masters`](super::Mapping::masters) for a placement,
/// which [`TopologyGuard::admit`](super::TopologyGuard::admit) changes at run
/// time. Flattening combines the two, and everything above a region in the
/// tree, by taking every refusal.
///
/// # Cost
///
/// One 32-bit word, [`Masters::ALL`] being zero, held in the leaf's own copy
/// of its constraints: a region nobody filters pays one load and one branch
/// where it used to pay for two booleans, and a filtered one a few compares
/// more. A filter changes by retopology, which is expensive and rare, rather
/// than by something every access would have to look up.
///
/// A filtered region is never handed out as host memory. RAM behind a filter
/// that is not [`Masters::ALL`] takes the general path, where the check is —
/// so filtering memory costs every access to it, which is the price of the
/// filter depending on who asks.
///
/// # What can be said
///
/// * Each of the four combinations of security state and privilege level,
///   separately ([`Masters::without_state`]). "Secure only" is two of them
///   and "privileged only" another two.
/// * Up to [`Masters::REQUESTERS`] masters by [`RequesterId`]
///   ([`Masters::without_requester`]), for ids from 1 to 255. A machine
///   numbers its masters from 1 in the order it builds them, so that is
///   every master of every machine short of one with hundreds.
/// * Debug accesses ([`Masters::without_debug`]). A debug access is otherwise
///   treated as the Secure, privileged access [`MemAttrs::DEBUG`] is, and is
///   never refused by requester: a debugger is not one of the machine's
///   masters.
/// * A master whose accesses the fabric presents as Non-secure whatever
///   state it was in ([`Masters::judging_non_secure`]) — the RP2350's
///   `FORCE_CORE_NS` — in one of the same slots, judged by the Non-secure
///   state bits at its own privilege level.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Masters(u32);

impl Masters {
    /// Everybody: no filter.
    pub const ALL: Masters = Masters(0);
    /// Nobody at all: every state refused, and the debugger.
    pub const NONE: Masters = Masters(Masters::STATES | Masters::DEBUG);
    /// How many masters one filter can refuse by id.
    pub const REQUESTERS: usize = 3;

    /// The four state bits: bit `secure << 1 | privileged` set is that state
    /// refused.
    const STATES: u32 = 0xf;
    const DEBUG: u32 = 1 << 4;
    const ID_SHIFT: u32 = 8;

    #[inline]
    const fn state(secure: bool, privileged: bool) -> u32 {
        1 << (((secure as u32) << 1) | privileged as u32)
    }

    /// Whether nothing is refused.
    #[inline]
    #[must_use]
    pub const fn is_all(self) -> bool {
        self.0 == 0
    }

    /// The same filter, also refusing accesses made in this security state at
    /// this privilege level.
    #[must_use]
    pub const fn without_state(self, secure: bool, privileged: bool) -> Masters {
        Masters(self.0 | Masters::state(secure, privileged))
    }

    /// The same filter, also refusing every Non-secure access.
    #[must_use]
    pub const fn secure_only(self) -> Masters {
        self.without_state(false, false).without_state(false, true)
    }

    /// The same filter, also refusing every unprivileged access.
    #[must_use]
    pub const fn privileged_only(self) -> Masters {
        self.without_state(false, false).without_state(true, false)
    }

    /// The same filter, also refusing debug accesses.
    #[must_use]
    pub const fn without_debug(self) -> Masters {
        Masters(self.0 | Masters::DEBUG)
    }

    /// The same filter, also refusing the master `id`.
    ///
    /// A filter names at most [`Masters::REQUESTERS`] masters, and only ids
    /// from 1 to 255: [`RequesterId::ANONYMOUS`] is every master that did not
    /// say who it was and cannot be singled out. Asking for more than it can
    /// hold **fails closed** — the result is [`Masters::NONE`] — because a
    /// filter that silently let through a master it was told to refuse is
    /// the one way this can be wrong that nobody would notice.
    #[must_use]
    pub const fn without_requester(self, id: RequesterId) -> Masters {
        self.name(id, false)
    }

    /// The same filter, with the master `id`'s accesses judged as
    /// Non-secure ones at whatever privilege level they carry — what a bus
    /// fabric does for a processor it presents as Non-secure whatever its
    /// own state (the RP2350's `ACCESSCTRL.FORCE_CORE_NS`).
    ///
    /// It takes one of the [`Masters::REQUESTERS`] slots, fails closed the
    /// same way, and yields to a refusal: a master both refused and judged
    /// Non-secure is refused, whichever was said first.
    #[must_use]
    pub const fn judging_non_secure(self, id: RequesterId) -> Masters {
        self.name(id, true)
    }

    /// The flag that says slot `slot`'s master is judged Non-secure rather
    /// than refused.
    #[inline]
    const fn forced(slot: u32) -> u32 {
        1 << (5 + slot)
    }

    /// Put `id` in a slot: refused, or (`judged`) judged Non-secure.
    const fn name(self, id: RequesterId, judged: bool) -> Masters {
        if id.0 == 0 || id.0 > 0xff {
            return Masters::NONE;
        }
        let mut slot = 0;
        while slot < Masters::REQUESTERS as u32 {
            let shift = Masters::ID_SHIFT * (slot + 1);
            let held = (self.0 >> shift) & 0xff;
            if held == id.0 {
                // A refusal wins over a judgement.
                return if judged {
                    self
                } else {
                    Masters(self.0 & !Masters::forced(slot))
                };
            }
            if held == 0 {
                let flag = if judged { Masters::forced(slot) } else { 0 };
                return Masters(self.0 | (id.0 << shift) | flag);
            }
            slot += 1;
        }
        Masters::NONE
    }

    /// Both filters at once: everything either refuses.
    ///
    /// What flattening does with the filters between the root and a leaf.
    /// Fails closed like [`Masters::without_requester`] when the two name
    /// more masters than one filter holds.
    #[must_use]
    pub const fn and(self, other: Masters) -> Masters {
        let mut out = Masters(self.0 | (other.0 & (Masters::STATES | Masters::DEBUG)));
        let mut slot = 0;
        while slot < Masters::REQUESTERS as u32 {
            let id = (other.0 >> (Masters::ID_SHIFT * (slot + 1))) & 0xff;
            if id != 0 {
                out = out.name(RequesterId(id), other.0 & Masters::forced(slot) != 0);
            }
            slot += 1;
        }
        out
    }

    /// Whether an access with these attributes is answered.
    ///
    /// Written so that the two answers that are nearly every access are
    /// decided here, in the caller: no filter at all, and a filter that
    /// only refuses states this access is not in — a Secure-only peripheral
    /// read by Secure code. That is one load, the state's bit and one test.
    /// Anything that names a master or the debugger goes out of line.
    #[inline(always)]
    #[must_use]
    pub const fn admits(self, attrs: MemAttrs) -> bool {
        let quarrel = Masters::state(attrs.secure, attrs.privileged) | !Masters::STATES;
        self.0 & quarrel == 0 || self.admits_filtered(attrs)
    }

    /// [`Masters::admits`] for a filter that may have something to say
    /// about this access.
    #[inline(never)]
    const fn admits_filtered(self, attrs: MemAttrs) -> bool {
        if attrs.debug {
            return self.0 & Masters::state(attrs.secure, attrs.privileged) == 0
                && self.0 & Masters::DEBUG == 0;
        }
        let id = attrs.requester.0;
        // An id above 255 matches no slot: a slot holds eight bits of it.
        if id != 0 && id <= 0xff {
            let mut slot = 0;
            while slot < Masters::REQUESTERS as u32 {
                if (self.0 >> (Masters::ID_SHIFT * (slot + 1))) & 0xff == id {
                    // Refused outright, or judged as the Non-secure access
                    // the fabric turns it into.
                    return self.0 & Masters::forced(slot) != 0
                        && self.0 & Masters::state(false, attrs.privileged) == 0;
                }
                slot += 1;
            }
        }
        self.0 & Masters::state(attrs.secure, attrs.privileged) == 0
    }
}

impl fmt::Debug for Masters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_all() {
            return f.write_str("Masters(all)");
        }
        f.write_str("Masters(not")?;
        for (bit, name) in [(0, "NSU"), (1, "NSP"), (2, "SU"), (3, "SP"), (4, "debug")] {
            if self.0 & (1 << bit) != 0 {
                write!(f, " {name}")?;
            }
        }
        for slot in 1..=Masters::REQUESTERS as u32 {
            let id = (self.0 >> (Masters::ID_SHIFT * slot)) & 0xff;
            if id != 0 && self.0 & Masters::forced(slot - 1) != 0 {
                write!(f, " #{id}-as-NS")?;
            } else if id != 0 {
                write!(f, " #{id}")?;
            }
        }
        f.write_str(")")
    }
}

/// What a region will accept: widths, alignment, byte order, and which
/// masters it answers.
///
/// This is a **fast reject**, not the whole guarantee (`ROADMAP.md` §4.1). A
/// register block with per-register rules still enforces its own inside
/// [`MemOps`]; what this catches is the byte write to a 32-bit-only aperture,
/// before a virtual call is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AccessConstraints {
    /// Narrowest single access accepted.
    pub min: Width,
    /// Widest single access accepted.
    pub max: Width,
    /// Require natural alignment of the *region-relative* offset.
    ///
    /// Region-relative rather than absolute: a device with 32-bit registers
    /// cares where the access lands in its register file, which is not the
    /// same question as where the aperture happens to sit in the space.
    pub natural_alignment: bool,
    /// Byte order of this region. A big-endian device on a little-endian bus
    /// is normal, not exotic.
    pub endian: Endian,
    /// Whether a transfer that is not a single legal width (a DMA burst, a ROM
    /// load, a debugger dump) may be handed to the region in one call.
    ///
    /// True for memory, false by default for I/O: a device that wants bursts
    /// says so, rather than being handed a 4096-byte "register write".
    pub allow_bulk: bool,
    /// Which masters the region answers, by security state, privilege level
    /// and identity. [`Masters::ALL`] unless somebody says otherwise.
    pub masters: Masters,
    /// Whether a read of this region drives the master's external data bus.
    ///
    /// True for anything on the far side of the pins, which is nearly
    /// everything. False for a register on the *master's own die*: the 2A03's
    /// `$4015` is read straight into the core, so the external bus keeps
    /// whatever was on it and the next open-bus read still sees the old byte
    /// (NESdev wiki, "APU": "this register is internal to the CPU and so the
    /// external CPU data bus is disconnected when reading it").
    ///
    /// Only a master that models an open-bus latch looks at it.
    pub drives_data_bus: bool,
}

impl AccessConstraints {
    /// `self` with [`min`](Self::min) set: how another crate builds
    /// one of these, the struct being `#[non_exhaustive]`.
    #[must_use]
    pub const fn with_min(mut self, min: Width) -> Self {
        self.min = min;
        self
    }

    /// `self` with [`max`](Self::max) set: how another crate builds
    /// one of these, the struct being `#[non_exhaustive]`.
    #[must_use]
    pub const fn with_max(mut self, max: Width) -> Self {
        self.max = max;
        self
    }

    /// `self` with [`allow_bulk`](Self::allow_bulk) set: how another crate builds
    /// one of these, the struct being `#[non_exhaustive]`.
    #[must_use]
    pub const fn with_allow_bulk(mut self, allow_bulk: bool) -> Self {
        self.allow_bulk = allow_bulk;
        self
    }

    /// `self` with [`drives_data_bus`](Self::drives_data_bus) set: how another crate builds
    /// one of these, the struct being `#[non_exhaustive]`.
    #[must_use]
    pub const fn with_drives_data_bus(mut self, drives_data_bus: bool) -> Self {
        self.drives_data_bus = drives_data_bus;
        self
    }
}

impl AccessConstraints {
    /// Anything goes: any width, any alignment, little-endian, bursts allowed.
    pub const ANY: AccessConstraints = AccessConstraints {
        min: Width::U8,
        max: Width::U64,
        natural_alignment: false,
        endian: Endian::Little,
        allow_bulk: true,
        masters: Masters::ALL,
        drives_data_bus: true,
    };

    /// The default for an I/O region: any width, but no bulk bursts.
    pub const IO: AccessConstraints = AccessConstraints {
        allow_bulk: false,
        ..AccessConstraints::ANY
    };

    /// Exactly one width, naturally aligned, in `endian` byte order — the
    /// common shape of a hardware register block.
    #[must_use]
    pub const fn word(width: Width, endian: Endian) -> Self {
        AccessConstraints {
            min: width,
            max: width,
            natural_alignment: true,
            endian,
            allow_bulk: false,
            masters: Masters::ALL,
            drives_data_bus: true,
        }
    }

    /// Same constraints, but a read of this region leaves the master's data
    /// bus alone — the register is on the master's own die.
    #[must_use]
    pub const fn internal(mut self) -> Self {
        self.drives_data_bus = false;
        self
    }

    /// Same constraints, in `endian` byte order.
    #[must_use]
    pub const fn with_endian(mut self, endian: Endian) -> Self {
        self.endian = endian;
        self
    }

    /// Same constraints, accepting widths from `min` to `max` inclusive.
    #[must_use]
    pub const fn with_widths(mut self, min: Width, max: Width) -> Self {
        self.min = min;
        self.max = max;
        self
    }

    /// Same constraints, requiring (or not) natural alignment.
    #[must_use]
    pub const fn with_natural_alignment(mut self, require: bool) -> Self {
        self.natural_alignment = require;
        self
    }

    /// Same constraints, allowing (or not) bulk transfers.
    #[must_use]
    pub const fn with_bulk(mut self, allow: bool) -> Self {
        self.allow_bulk = allow;
        self
    }

    /// Same constraints, rejecting non-secure accesses when `secure_only`.
    ///
    /// Only ever narrows: `false` leaves the filter as it was. Start from
    /// [`AccessConstraints::with_masters`] to widen one.
    #[must_use]
    pub const fn with_secure_only(mut self, secure_only: bool) -> Self {
        if secure_only {
            self.masters = self.masters.secure_only();
        }
        self
    }

    /// Same constraints, rejecting unprivileged accesses when
    /// `privileged_only`. Only ever narrows, as
    /// [`with_secure_only`](AccessConstraints::with_secure_only).
    #[must_use]
    pub const fn with_privileged_only(mut self, privileged_only: bool) -> Self {
        if privileged_only {
            self.masters = self.masters.privileged_only();
        }
        self
    }

    /// Same constraints, answering exactly `masters`.
    #[must_use]
    pub const fn with_masters(mut self, masters: Masters) -> Self {
        self.masters = masters;
        self
    }

    /// Whether the region answers every master: nothing about an access's
    /// attributes can make it fail.
    #[inline]
    #[must_use]
    pub const fn any_master(&self) -> bool {
        self.masters.is_all()
    }

    /// Check a single width-typed access at region-relative `offset`.
    ///
    /// Returns [`BusError::BadAccess`] rather than silently widening or
    /// splitting: a 32-bit-only register must *reject* a byte write.
    #[inline]
    pub fn check(&self, offset: u64, width: Width, attrs: MemAttrs) -> MemResult {
        self.check_here(offset, width, attrs)
    }

    /// [`check`](AccessConstraints::check), written into its caller.
    ///
    /// For the one caller that is a device access and nothing else
    /// (`FlatLeaf::device_read` and `device_write`). `check` is `#[inline]`
    /// and has enough callers that it is a call from there all the same: 15
    /// host instructions of its own, the attributes handed over by copy and
    /// a result to test, for a dozen compares.
    #[inline(always)]
    pub(super) fn check_here(&self, offset: u64, width: Width, attrs: MemAttrs) -> MemResult {
        self.check_attrs(attrs)?;
        if width < self.min || width > self.max {
            return Err(BusError::BadAccess);
        }
        if self.natural_alignment && !width.is_aligned(offset) {
            return Err(BusError::BadAccess);
        }
        Ok(())
    }

    /// Check a transfer of `len` bytes at region-relative `offset`.
    ///
    /// A transfer whose length happens to be a legal access width is checked
    /// as one; anything else needs [`AccessConstraints::allow_bulk`].
    #[inline]
    pub fn check_bulk(&self, offset: u64, len: u64, attrs: MemAttrs) -> MemResult {
        if let Some(width) = Width::from_bytes(len)
            && self.check(offset, width, attrs).is_ok()
        {
            return Ok(());
        }
        self.check_attrs(attrs)?;
        if self.allow_bulk {
            Ok(())
        } else {
            Err(BusError::BadAccess)
        }
    }

    #[inline]
    fn check_attrs(&self, attrs: MemAttrs) -> MemResult {
        if self.masters.admits(attrs) {
            Ok(())
        } else {
            Err(BusError::BadAccess)
        }
    }
}

impl Default for AccessConstraints {
    fn default() -> Self {
        AccessConstraints::ANY
    }
}

/// The behaviour of an I/O region: a call, every time.
///
/// Offsets are region-relative and in bytes, and buffers are byte slices in
/// ascending address order — the region's own [`AccessConstraints::endian`]
/// decides how a guest word maps onto them, and the dispatcher has already
/// done that conversion.
///
/// Implementors are `Send + Sync` from the first commit (`ROADMAP.md` §0) and
/// `Debug` so that a machine's memory map can be printed without every
/// container needing a hand-written formatter.
///
/// **Every implementation must honour [`MemAttrs::debug`]**: a debug read may
/// not pop a FIFO, clear a status bit, or advance a pointer
/// (`ROADMAP.md` §15, invariant 5).
pub trait MemOps: fmt::Debug + Send + Sync {
    /// Read `dst.len()` bytes from region-relative `offset`.
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult;

    /// Write `src` to region-relative `offset`.
    fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult;

    /// What this region accepts. Defaults to [`AccessConstraints::IO`].
    ///
    /// Used as the region's constraints when one is built with
    /// [`Region::io`](super::Region::io), so a device declares its rules once.
    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::IO
    }

    /// The erase geometry a *loader* programs this region through, if it has
    /// one. `None` — the default — for everything that is not a programmable
    /// array.
    ///
    /// Returning `Some` is a promise about [`MemAttrs::debug`] writes, and it
    /// is the only way anything outside the device knows it can make one:
    ///
    /// * A debug write to this region **lands in the array**, whatever the
    ///   controller's own rules would have said about it. That is the side
    ///   door a part's programming interface is, and a device that would
    ///   rather refuse a debug write (`dev::flash::cfi` does, because a write
    ///   there advances a command state machine) says so by leaving this
    ///   `None`.
    /// * A debug write of [`FlashLayout::erased`] over a whole block is what
    ///   that block reads as after an erase. So an eraser has no second entry
    ///   point to call: it writes the erased byte.
    ///
    /// This exists because `core::space` refuses a write to a read-only
    /// mapping *including a debug one*, on purpose — see
    /// [`FlatLeaf::write`](super::FlatLeaf::write) — so a loader cannot get
    /// into an array by being told it is a debugger. It gets in because the
    /// device opened a door and described it.
    fn flash_layout(&self) -> Option<FlashLayout> {
        None
    }

    /// Whether a read of the `len` bytes at region-relative `offset`, made
    /// **now**, is *steady*: it has no side effect (it pops no FIFO, clears
    /// no flag, starts or serves nothing), and the value it returns can only
    /// change through a write on the bus, a scheduler event, or a
    /// lazily-advanced device's own event — never with the mere passage of
    /// time between those (a free-running counter is not steady).
    ///
    /// What [`core::idle`](crate::idle) asks before it lets a
    /// processor's poll loop be skipped: a loop whose loads are all steady,
    /// and that leaves its registers as it found them, does the same thing
    /// every iteration until the next event. `false` — the default — keeps
    /// every loop that touches the register interpreted, which is always
    /// correct; a device says `true` only for registers it has checked.
    fn steady_read(&self, offset: u64, len: u64) -> bool {
        let _ = (offset, len);
        false
    }

    /// [`steady_read`](MemOps::steady_read) for an instruction **fetch** of
    /// the `len` bytes at region-relative `offset`, made now.
    ///
    /// A separate question because a fetch and a load of one address need not
    /// be the same access to everything on the bus: a filter that watches
    /// where the processor executes (the STM32 Firewall leaves its protected
    /// code on the first fetch outside it) moves its own state on a fetch
    /// that a load of the same bytes leaves alone. The default is
    /// `steady_read`'s answer, which is right for every region that does not
    /// tell the two apart.
    ///
    /// [`core::idle`](crate::idle) asks this of every fetch while it
    /// records an iteration, and of the loop's **head** alone before it lets
    /// a kept confirmation stand. So an implementation whose answer can
    /// change other than through a write on the bus — a filter whose state
    /// the processor's own fetches move — has to answer so that any such
    /// change is visible at the head of every loop whose fetches it called
    /// steady. `st.firewall`'s filter makes that argument in its docs.
    fn steady_fetch(&self, offset: u64, len: u64) -> bool {
        self.steady_read(offset, len)
    }

    /// Whether a write of the `len` bytes at region-relative `offset`, made
    /// **now**, is *plain*: it only stores the value — no side effect, nothing
    /// started, cleared or sent — a side-effect-free read of the same bytes
    /// (`MemAttrs::DEBUG`) then answers everything the write changed in the
    /// device, and the value has no say in how the device moves with time
    /// (its rate, its events), so nothing outside the processor sees it while
    /// it stands. So writes that leave the register reading what it read
    /// before have changed nothing.
    ///
    /// What [`core::idle`](crate::idle) asks of a poll loop's stores to
    /// a device: a loop that writes a configuration register and puts it back
    /// every iteration (a kernel switching its protection on and off around
    /// a system call) is as idle as one that never wrote it. `false` — the
    /// default — disqualifies the loop.
    fn plain_write(&self, offset: u64, len: u64) -> bool {
        let _ = (offset, len);
        false
    }

    /// For a **filter** — a region that judges each access and forwards it,
    /// unchanged, to another space — what it publishes about the accesses
    /// it would let through untouched. `None`, the default, for everything
    /// else.
    ///
    /// Returning `Some` is a promise, and `core::space`'s module
    /// `passage` states it in full: accesses are forwarded at the same
    /// offset with the same bytes and attributes to the space the
    /// [`Transparency`](super::Transparency) is attached to; every range it
    /// marks clear is one where skipping the filter is unobservable; and a
    /// change that would falsify a range is published before it takes
    /// effect. A space may then let its masters' caches reach the memory
    /// behind the filter directly where it is clear.
    ///
    /// Asked once per retopology, so the answer has to be fixed for the
    /// region's lifetime: what changes is the transparency's contents.
    fn transparency(&self) -> Option<alloc::sync::Arc<super::Transparency>> {
        None
    }
}

/// One run of equally sized erase blocks inside a programmable region.
///
/// Runs exist because the blocks are not always equal: an STM32F4 bank is four
/// sectors of 16 KiB, one of 64 KiB and seven of 128 KiB (ST RM0090 Table 5),
/// which is three runs. A part with uniform pages is one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EraseBlocks {
    /// Region-relative offset of the first block of the run.
    pub offset: u64,
    /// How many bytes the run covers. A whole number of blocks.
    pub length: u64,
    /// The erase granularity: the smallest range the part can erase.
    pub blocksize: u64,
}

/// What a loader needs in order to program a region: where its erase blocks
/// are, and what an erased cell reads as.
///
/// The offsets are **region-relative**, because that is what a device knows —
/// where the region is mapped is the board's business and can be two places at
/// once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashLayout {
    /// The erase geometry, in ascending offset order, without gaps or
    /// overlaps.
    pub blocks: alloc::vec::Vec<EraseBlocks>,
    /// The byte an erased cell reads as: `0xff` for NOR flash, and stated
    /// rather than assumed because it is a property of the part.
    pub erased: u8,
}

impl FlashLayout {
    /// A layout of uniform `blocksize` blocks covering `length` bytes from
    /// offset zero, erasing to `0xff`.
    ///
    /// # Panics
    ///
    /// Never: a `length` that is not a whole number of blocks is truncated to
    /// one, and a zero `blocksize` produces no runs at all.
    #[must_use]
    pub fn uniform(length: u64, blocksize: u64) -> FlashLayout {
        let blocks = if blocksize == 0 || length < blocksize {
            alloc::vec::Vec::new()
        } else {
            alloc::vec![EraseBlocks {
                offset: 0,
                length: length - length % blocksize,
                blocksize,
            }]
        };
        FlashLayout {
            blocks,
            erased: 0xff,
        }
    }
}
