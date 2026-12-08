//! Register maps for a debugger, and the target descriptions generated from
//! them.
//!
//! This is the *descriptor* half of the gdb stub (`docs/split/design.md`
//! §2.3): the types a register map is written in, and the lookup over a set of
//! maps. The maps themselves live with their cores — `cpu::<x>::gdb`, behind
//! the core's own feature — and each core's `register` adds its maps to a
//! [`Catalog`](crate::machine::Catalog) with
//! [`add_gdb_arch`](crate::machine::Catalog::add_gdb_arch). The stub
//! (`host::gdb`) serves whatever slice of maps it is handed, so it names no
//! core.
//!
//! `qXfer:features:read` is how a debugger learns a register file it was not
//! compiled knowing: the stub hands it an XML description, and the client builds
//! `info registers`, `$pc` and the `g` packet layout from that. Generating the
//! XML from the same table the `g` packet is built from means the two cannot
//! disagree, which is the classic gdbstub bug.
//!
//! # A description is not a port
//!
//! It is worth being exact about what this buys, because the usual claim —
//! "target descriptions let GDB debug any architecture" — is half true. A
//! description gives GDB the *registers*. GDB still needs a **gdbarch** for the
//! machine itself: its disassembler, its frame unwinder, its breakpoint
//! encoding. Where upstream has one ([`Arch::architecture`] names it), a new
//! core or a new register layout genuinely costs a debugger nothing. Where it
//! does not — the MOS 6502, the 8086 in real mode — stock GDB prints
//! *"Architecture rejected target-supplied description"* and `target remote`
//! fails, and no gdbstub can change that from this side. The description is
//! still correct and still complete, and a client that trusts it (rsemu's own,
//! in `tests/gdb_session.rs`; a GDB built with a port for that CPU) drives the
//! whole session.
//!
//! # Naming a feature `org.gnu.gdb.*` is a promise
//!
//! A feature called `org.gnu.gdb.<arch>.core` is a claim that it contains
//! exactly the registers GDB's gdbarch for that architecture expects, in its
//! order and at its widths. A map that cannot make that claim uses an
//! `org.rsemu.*` name instead, which is why GDB rejects its description and
//! falls back to a built-in layout.
//!
//! Six maps in the tree **can** make it, and do: `A64`, `AMD64`, `I386`,
//! `I8086`, `V7M` and `M68K`. GDB's AArch64 gdbarch wants `x0`-`x30`,
//! `sp`, `pc` and `cpsr` and nothing else in `org.gnu.gdb.aarch64.core`; its
//! x86 gdbarch wants the integer file *and* the eight x87 registers with their
//! eight control words in `org.gnu.gdb.i386.core`; its M-profile gdbarch wants
//! `r0`-`r12`, `sp`, `lr`, `pc` and `xpsr` in `org.gnu.gdb.arm.m-profile`; its
//! m68k gdbarch wants `d0`-`d7`, `a0`-`a5`, `fp`, `sp`, `ps` and `pc` in
//! `org.gnu.gdb.m68k.core`. Each of those is supplied exactly, so each claims
//! the `<architecture>` with it and the description is *accepted* rather than
//! rejected. That is the shape to aim at; `org.rsemu.*` is the honest fallback,
//! not the house style.
//!
//! # One map, several features
//!
//! GDB's numbering is flat and its *grouping* is not. A register's number is
//! its position in the whole description, across every `<feature>`; which
//! feature it is in decides whether GDB's gdbarch finds it at all, because a
//! gdbarch looks each register up by name **inside** the feature it expects it
//! in. So [`Arch::regs`] is one slice in `g`-packet order, and
//! [`Arch::features`] says where the boundaries fall in it.
//!
//! `V7M` is the only map that needs more than one today, and it needs it
//! badly: `msp`, `psp`, `primask`, `basepri`, `faultmask` and `control` belong
//! to `org.gnu.gdb.arm.m-system`, and the same six declared inside
//! `org.gnu.gdb.arm.m-profile` would be six registers GDB never finds — while
//! also breaking that feature's promise to contain exactly the seventeen.
//!
//! # Where the register values come from
//!
//! There is **no route from a `dyn Device` to a concrete CPU type**:
//! [`Device`](crate::core::device::Device) deliberately keeps `Any` out of its
//! supertrait chain, and the core exposes no register accessor. What it does
//! expose is the surface `ROADMAP.md` §4.5 already promises — a device's
//! snapshot chunk, which by invariant 3 *is* its architectural state, caches
//! excluded. So a register here is a byte offset into that chunk, and reading
//! the register file is [`Device::save`](crate::core::device::Device::save) into a scratch chunk; writing it is
//! [`Device::load`](crate::core::device::Device::load) of a patched one.
//!
//! A chunk is flat little-endian, so for almost everything a register is a
//! slice of it and an offset is the whole story. Two things break that and
//! [`Computed`] is the answer to both: a **banked** register, where which
//! bytes are the register depends on the value of another one, and a register
//! **assembled** out of several fields — AArch64's `SP` and `PSTATE`
//! respectively. On that core they also sit behind a *variable-length* field,
//! so the arithmetic that would find them is not constant either.
//!
//! That is a seam, and it is marked as one. The layout of a chunk is private to
//! the core that wrote it, so each entry records the class state **version** its
//! offsets were verified against and refuses to decode a different one
//! ([`Arch::check`]) rather than hand GDB plausible nonsense. When `core::device`
//! grows a register view, every map collapses into a call to it and
//! nothing else in this module changes.
//!
//! # Sources
//!
//! GDB manual, "Target Descriptions" appendix, for the XML shape; and each
//! core's own `save` for the offsets.

use ::core::fmt::Write as _;
use alloc::string::String;
use alloc::vec::Vec;

use crate::core::device::DeviceClass;

/// How GDB should present a register.
///
/// The predefined type names from the target-description DTD. `int` with an
/// explicit `bitsize` covers everything rsemu has; the two pointer types exist
/// so `$pc` and `$sp` print as addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegType {
    /// A plain integer.
    Int,
    /// An address in the instruction space.
    CodePtr,
    /// An address in the data space.
    DataPtr,
    /// An x87 80-bit extended-precision value.
    ///
    /// `i387_ext` is one of the target-description DTD's predefined types, and
    /// it is the only thing GDB will accept for `st0`-`st7` in
    /// `org.gnu.gdb.i386.core`. Ten bytes on the wire, and ten contiguous
    /// little-endian bytes in `cpu.x86`'s chunk — the 64-bit significand
    /// followed by the sign-and-exponent halfword, which is the in-memory
    /// layout of the 80-bit format itself (Intel SDM Vol. 1 §4.2.2).
    F80,
}

impl RegType {
    /// The name this type has in a target description.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            RegType::Int => "int",
            RegType::CodePtr => "code_ptr",
            RegType::DataPtr => "data_ptr",
            RegType::F80 => "i387_ext",
        }
    }
}

/// One register: what GDB calls it, and where it lives in the core's state
/// chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegDesc {
    /// The name GDB shows, and the one `$name` resolves.
    pub name: &'static str,
    /// Width in bytes, both on the wire and in the chunk.
    pub bytes: usize,
    /// Byte offset of the register inside the device's state chunk. The chunk
    /// encoding is flat little-endian (`core::state`), so this is a slice.
    pub offset: usize,
    /// How GDB should present it.
    pub ty: RegType,
}

impl RegDesc {
    /// The offset of a register whose bytes are **not** a fixed slice of the
    /// chunk, and which [`Computed`] answers for instead.
    ///
    /// Two things in the tree need it. `cpu.arm.a64`'s `SP` is one of two
    /// banked registers chosen by `PSTATE`, and its `PSTATE` is assembled out
    /// of four separate fields; and both of them sit *after* a field whose
    /// width depends on the value in it (the exclusive monitor's address is
    /// written only when the monitor is armed), so even the arithmetic that
    /// would find them is not constant. A sentinel rather than an `Option` in
    /// the struct, so that the ordinary entries below keep reading as tables.
    pub const COMPUTED: usize = usize::MAX;

    /// A general-purpose integer register.
    #[must_use]
    pub const fn int(name: &'static str, bytes: usize, offset: usize) -> RegDesc {
        RegDesc {
            name,
            bytes,
            offset,
            ty: RegType::Int,
        }
    }
}

/// A counter that only moves when an instruction retires.
///
/// Single-stepping needs to know when *one instruction* has finished, and a
/// program counter cannot answer that: a two-byte branch to itself never moves
/// it, and a multi-cycle instruction has not moved it yet. Every rsemu core
/// keeps a cycle counter in its chunk, and that counter changing is the exact
/// signal wanted (`ROADMAP.md` §6: cycle accounting is per access, so it ticks
/// once work is actually done).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetireCounter {
    /// Byte offset in the state chunk.
    pub offset: usize,
    /// Width in bytes.
    pub bytes: usize,
}

/// What a [`Computed`] hook did with a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Not this hook's business: the register is an ordinary slice of the
    /// chunk at [`RegDesc::offset`].
    Slice,
    /// Answered.
    Done,
    /// The hook is the right one and refused — a `PSTATE` naming an exception
    /// level this core does not have, say. The stub replies `E22` rather than
    /// writing something the core would reject on `load`.
    Refused,
}

/// How a core answers for a register a byte offset cannot name.
///
/// The register map is a table of byte offsets into a snapshot chunk, and for
/// almost everything that is enough: a chunk is flat little-endian, so a
/// register is a slice. Two things break it, and both are AArch64's:
///
/// * a **banked** register — `SP` is `SP_EL0` or `SP_EL1` depending on
///   `PSTATE.EL` and `PSTATE.SPSel`, so which slice it is depends on the
///   contents of another one;
/// * an **assembled** register — AArch64 has no `PSTATE` field; gdb's `cpsr`
///   is `NZCV`, `DAIF`, `EL` and `SPSel` composed into one word, which is
///   four slices rather than none.
///
/// And on that core they sit behind a **variable-length field**: the exclusive
/// monitor writes its address only when it is armed, so everything after it
/// moves by eight bytes depending on a byte. `reach` is therefore a function
/// of the chunk too.
///
/// A hook returning [`Access::Slice`] leaves the register to its static
/// offset, so a map only writes the entries it has to.
#[derive(Debug)]
pub struct Computed {
    /// Append register `index`'s little-endian bytes to `out`.
    pub read: fn(chunk: &[u8], index: usize, out: &mut Vec<u8>) -> Access,
    /// Patch register `index` into `chunk` from `data`.
    pub write: fn(chunk: &mut [u8], index: usize, data: &[u8]) -> Access,
    /// The shortest chunk this map can decode at all.
    ///
    /// A constant rather than a function of the chunk: it is the *minimum*
    /// over every value the variable-length fields can take, so a chunk that
    /// reaches it is long enough for the hooks to look at the bytes that say
    /// how long it really is.
    pub reach: usize,
    /// Computed registers that **select where the others live**, and so have
    /// to be written before them.
    ///
    /// A whole-register-file write (`G`) hands over every register at once, in
    /// `g`-packet order, and that order is GDB's rather than this map's: on
    /// AArch64 `sp` is register 31 and the `cpsr` that says which of the two
    /// banked stack pointers `sp` *is* is register 33. Writing them in the
    /// packet's order would put the user's stack pointer in the bank the old
    /// `PSTATE` selected and then change the selection, so `G` would appear to
    /// lose it — and a "fix" that simply wrote it twice would have changed
    /// both banks, which is two registers the user did not ask for.
    ///
    /// So the write is ordered instead: everything named here goes in first.
    /// Empty for a map whose computed registers do not interact.
    pub selects: &'static [usize],
}

/// One `<feature>` element of a target description.
///
/// A feature is a *named group* of registers, and the name is the whole of its
/// meaning to GDB: `org.gnu.gdb.arm.m-profile` tells GDB's ARM gdbarch that
/// this target is M-profile, and `org.gnu.gdb.arm.m-system` tells it where to
/// find `MSP`, `PSP` and the mask registers. Putting a register in the wrong
/// one is not cosmetic — the gdbarch looks for each register *in* the feature
/// it belongs to, and finds nothing if it is elsewhere.
///
/// The registers themselves stay in [`Arch::regs`], one flat slice in
/// `g`-packet order. A feature names the index its registers **start** at, and
/// runs to the start of the next one (or to the end of the map). That way the
/// common single-feature case states no count that could drift out of step
/// with the table beside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Feature {
    /// The `name` attribute, which is what GDB matches on.
    ///
    /// `org.rsemu.*` rather than `org.gnu.gdb.*` on purpose where a map cannot
    /// keep the promise: an `org.gnu.gdb.…` name asserts that the feature
    /// contains exactly the registers GDB's own gdbarch expects for it, in its
    /// order.
    pub name: &'static str,
    /// Index into [`Arch::regs`] of this feature's first register.
    pub first: usize,
}

impl Feature {
    /// The whole register map as one feature — every core but ARMv7-M.
    #[must_use]
    pub const fn whole(name: &'static str) -> Feature {
        Feature { name, first: 0 }
    }

    /// A feature starting at register `first`.
    #[must_use]
    pub const fn at(name: &'static str, first: usize) -> Feature {
        Feature { name, first }
    }
}

/// Everything the stub needs to debug one kind of CPU.
#[derive(Debug)]
pub struct Arch {
    /// The device class this describes.
    pub class: &'static DeviceClass,
    /// The class state version whose chunk layout [`Arch::regs`]'s offsets were
    /// read off. A different version means the layout may have moved and the
    /// offsets are no longer trustworthy — see [`Arch::check`].
    pub verified_version: u32,
    /// The `<feature>` elements the description is split into, in order.
    ///
    /// Almost every core has one, and [`Feature::whole`] writes that case. A
    /// core has more than one when GDB's own gdbarch splits the register file:
    /// ARMv7-M's system registers live in `org.gnu.gdb.arm.m-system` rather
    /// than in `org.gnu.gdb.arm.m-profile`, and a description that put them in
    /// the core feature would be claiming that feature contains registers GDB
    /// does not expect to find there.
    ///
    /// [`Arch::regs`] stays one flat slice in `g`-packet order whatever the
    /// split, because that order is the protocol's rather than the
    /// description's: a register's number is its index here, across features.
    pub features: &'static [Feature],
    /// The `<architecture>` element, when upstream GDB has a gdbarch by that
    /// name.
    ///
    /// `None` means it does not, and stock GDB will refuse the whole
    /// description — see the module docs. Every other client, and every GDB
    /// carrying a port for that CPU, reads the register map and works.
    pub architecture: Option<&'static str>,
    /// The registers, in `g`-packet order.
    pub regs: &'static [RegDesc],
    /// Which of [`Arch::regs`] is the program counter.
    pub pc: usize,
    /// The instruction-retirement signal, if this core has one.
    pub retire: Option<RetireCounter>,
    /// The hook for registers [`RegDesc::COMPUTED`] marks, if this map has
    /// any.
    pub computed: Option<&'static Computed>,
}

impl Arch {
    /// Total width of the `g` packet, in bytes.
    #[must_use]
    pub fn packet_len(&self) -> usize {
        self.regs.iter().map(|r| r.bytes).sum()
    }

    /// The last byte of the chunk this map reaches, exclusive.
    ///
    /// A chunk shorter than this cannot be the one the map was written for.
    #[must_use]
    pub fn chunk_reach(&self) -> usize {
        let regs = self
            .regs
            .iter()
            .filter(|r| r.offset != RegDesc::COMPUTED)
            .map(|r| r.offset + r.bytes)
            .max()
            .unwrap_or(0);
        let regs = match self.retire {
            Some(c) => regs.max(c.offset + c.bytes),
            None => regs,
        };
        match self.computed {
            Some(c) => regs.max(c.reach),
            None => regs,
        }
    }

    /// Read register `index`, if a hook owns it.
    ///
    /// `None` means the caller should take [`RegDesc::offset`]'s slice, which
    /// is the answer for every register on every core but one.
    #[must_use]
    pub fn read_computed(&self, chunk: &[u8], index: usize) -> Option<Option<Vec<u8>>> {
        let hook = self.computed?;
        let mut out = Vec::new();
        match (hook.read)(chunk, index, &mut out) {
            Access::Slice => None,
            Access::Done => Some(Some(out)),
            Access::Refused => Some(None),
        }
    }

    /// Write register `index`, if a hook owns it. See
    /// [`read_computed`](Arch::read_computed).
    #[must_use]
    pub fn write_computed(&self, chunk: &mut [u8], index: usize, data: &[u8]) -> Option<bool> {
        let hook = self.computed?;
        match (hook.write)(chunk, index, data) {
            Access::Slice => None,
            Access::Done => Some(true),
            Access::Refused => Some(false),
        }
    }

    /// Whether this map still matches the class it describes.
    ///
    /// The one thing that can silently corrupt a debug session is a core
    /// changing its chunk layout under a table of byte offsets. A class
    /// version bump is exactly the event `ROADMAP.md` §4.5 requires for that,
    /// so it is the thing checked.
    #[must_use]
    pub fn check(&self) -> bool {
        self.class.version == self.verified_version
    }

    /// Which `<feature>` register `index` is declared in.
    ///
    /// `None` for an index past the end of the map. A register's *number* is
    /// its position in [`Arch::regs`] whatever feature it is in — that is the
    /// protocol's numbering, and the description's `regnum` attribute says so
    /// explicitly — so this is for diagnostics and for the tests that hold the
    /// split where GDB expects it, not for anything on the packet path.
    #[must_use]
    pub fn feature_of(&self, index: usize) -> Option<&'static str> {
        if index >= self.regs.len() {
            return None;
        }
        self.features
            .iter()
            .rev()
            .find(|f| f.first <= index)
            .map(|f| f.name)
    }

    /// The target description GDB reads through `qXfer:features:read`.
    #[must_use]
    pub fn target_xml(&self) -> String {
        let mut xml = String::with_capacity(256 + self.regs.len() * 80);
        xml.push_str("<?xml version=\"1.0\"?>\n");
        xml.push_str("<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n");
        xml.push_str("<target version=\"1.0\">\n");
        if let Some(arch) = self.architecture {
            let _ = writeln!(xml, "  <architecture>{arch}</architecture>");
        }
        for (n, feature) in self.features.iter().enumerate() {
            // A feature runs to the next one's first register, or to the end.
            let end = self
                .features
                .get(n + 1)
                .map_or(self.regs.len(), |next| next.first);
            let _ = writeln!(xml, "  <feature name=\"{}\">", feature.name);
            for (i, reg) in self.regs.iter().enumerate().take(end).skip(feature.first) {
                let _ = writeln!(
                    xml,
                    "    <reg name=\"{}\" bitsize=\"{}\" type=\"{}\" regnum=\"{}\"/>",
                    reg.name,
                    reg.bytes * 8,
                    reg.ty.as_str(),
                    i
                );
            }
            xml.push_str("  </feature>\n");
        }
        xml.push_str("</target>\n");
        xml
    }
}

/// A little-endian field of a chunk, widened; `None` if the chunk is too
/// short to hold it.
///
/// Shared by every [`Computed`] hook, because a chunk is flat little-endian
/// whatever the guest's byte order is (`core::state`) and every hook that has
/// to *assemble* a register rather than slice one needs the same three lines.
#[must_use]
pub fn field(chunk: &[u8], offset: usize, bytes: usize) -> Option<u64> {
    let slice = chunk.get(offset..offset.checked_add(bytes)?)?;
    let mut value = 0u64;
    for (i, byte) in slice.iter().enumerate() {
        value |= u64::from(*byte) << (i * 8);
    }
    Some(value)
}

// ---------------------------------------------------------------------------
// Looking a map up
// ---------------------------------------------------------------------------

/// The register map for a device class, out of `arches`.
///
/// `arches` is whatever set of maps the caller has — a catalog's
/// ([`Hooks::gdb_arches`](crate::machine::compose::Hooks::gdb_arches)), or the
/// umbrella's `host::gdb::arch::all()`. The first map for `class` wins.
///
/// One class has **two** maps: `cpu.x86` is a 16-bit 8088 and an x86-64 part
/// depending on how the machine file configured it, and those are different
/// register files. Its core registers the narrow one first, so this answers
/// with the one that is safe for a caller that knows nothing about the
/// instance; [`for_cpu`] is what a debugger with a machine in front of it
/// should call.
#[must_use]
pub fn for_class(arches: &[&'static Arch], class: &str) -> Option<&'static Arch> {
    arches.iter().copied().find(|a| a.class.name == class)
}

/// The register map for one *instance* of a CPU class, out of `arches`.
///
/// `space_bits` is the width of the address space that CPU runs on, as the
/// machine file declared it, and `None` means it has none.
///
/// When a class has more than one map, the first (in `arches`' order) whose
/// program counter can address the whole space is chosen, and the first map
/// for the class when none can or the CPU has no space. Only `cpu.x86` has two
/// today — `I386`, then `AMD64` — so that is "the 64-bit view on a space wider
/// than thirty-two bits, the 32-bit one otherwise".
///
/// # Why the address space decides the x86 register view
///
/// `cpu.x86` is one class covering an 8088 and an x86-64 part, and GDB needs to
/// be told which: a 64-bit guest debugged through the 32-bit window cannot show
/// `R8`-`R15`, the high halves of `RAX`-`RDI`, or an `RIP` above four gigabytes,
/// and a real-mode guest presented as x86-64 gets disassembled as x86-64. The
/// register file is per instance and the map is per class, so something has to
/// choose.
///
/// The instance's `variant` property is what one would *like* to ask, and there
/// is no route to it: `Machine`'s `DeviceEntry` carries the class, the clock
/// domain, the requester and the space, and not the properties the class was
/// constructed from. What it does carry is the **address space**, and its width
/// is the same decision written down by the same person: every board in
/// `machines/` that says `variant = "x86-64"` gives its core a 64-bit space
/// (`q35`, `q35-uefi`, `q35-linux`, `q35-linux-smp`, `pc64`), and every board
/// that does not gives it thirty-two bits or fewer (`pc-at`, `pc-at-smp`,
/// `pc-apic`, and the 20-bit `x86-mini` fixture). A core on a bus wider than
/// thirty-two bits is one whose board was built for a 64-bit part.
///
/// It is a proxy and it is named as one. The fix that removes it is a register
/// view — or merely a variant accessor — on `Device`, which is the gdb stub's
/// standing "what is not here"; until then this is the honest approximation,
/// and `tests/gdb_x86_64.rs` pins both halves of it.
#[must_use]
pub fn for_cpu(
    arches: &[&'static Arch],
    class: &str,
    space_bits: Option<u32>,
) -> Option<&'static Arch> {
    let first = for_class(arches, class)?;
    let Some(bits) = space_bits else {
        return Some(first);
    };
    let reaches = |arch: &Arch| {
        arch.regs.get(arch.pc).is_some_and(|pc| {
            pc.bytes.saturating_mul(8) >= usize::try_from(bits).unwrap_or(usize::MAX)
        })
    };
    if reaches(first) {
        return Some(first);
    }
    Some(
        arches
            .iter()
            .copied()
            .filter(|a| a.class.name == class)
            .find(|a| reaches(a))
            .unwrap_or(first),
    )
}
