//! The resolver: an AST becomes a machine a realizer can build.
//!
//! Third stage of §5's pipeline — `lex → parse → **resolve** → validate →
//! realize → run`. It does the five things §5 asks a machine description to
//! support, in this order:
//!
//! 1. **`include`** — load, parse, splice, with cycle detection.
//! 2. **`param`** — defaults, overridden from outside (`-p ram=8G`).
//! 3. **`template` / `for`** — instantiate and unroll, substituting parameters
//!    into expressions and into `cpu$i`-style names.
//! 4. **Declaration tables** — one namespace for oscillators, spaces and
//!    objects, with duplicates rejected.
//! 5. **Links** — `space = cpubus` and `wire ppu.nmi -> cpu.nmi` become
//!    [`SpaceId`]s and [`Pin`]s pointing at real declarations.
//!
//! What comes out is [`Resolved`]: no names left to look up, no expressions
//! left to evaluate, and a [`Span`] on everything so [`validate`] and the
//! realizer can still say `file:line:col` (`ROADMAP.md` §5).
//!
//! [`validate`]: mod@crate::machine::validate
//!
//! # The rules §5 leaves open
//!
//! §5 shows a language; it does not define one. Where the example under-
//! determines the semantics, this module picks, and each choice is written
//! down here because the next person to read a `.machine` file needs to know
//! them.
//!
//! ## A bare identifier is a link, a keyword, or a parameter — decided here
//!
//! `space = cpubus` and `unassigned = open-bus` are the same token shape. The
//! parser deliberately produces the same neutral [`Expr::Path`] for both, and
//! the resolver decides, in this order:
//!
//! 1. **A binding wins.** Loop variables, template arguments and `param`s are
//!    substituted *before* anything else looks at the name — they are the only
//!    names with a lexical scope, so an inner one must shadow.
//! 2. **A declared name is a link.** If the identifier names a declared `osc`,
//!    `space` or `object` — searching the enclosing template instances
//!    outwards — it becomes a [`Value::Link`].
//! 3. **Anything else is a string.** `open-bus` names no declaration, so it is
//!    `Value::Str("open-bus")`, and whether that is a legal spelling is the
//!    validator's question, answered against the property's own enumeration.
//!
//! The interesting case is 1 versus 2. A file where `ram` means the parameter
//! on one line and the RAM chip on the next is a file nobody can read, so
//! rather than silently preferring either, a name declared as *both* a `param`
//! and an `osc`/`space`/`object` is an **ambiguous** diagnostic naming both
//! declarations. Rename one. (Template arguments and loop variables do shadow,
//! because they are the one construct whose whole purpose is to be local.)
//!
//! A dotted name (`ppu.regs`) is always a link — no parameter can be dotted.
//!
//! ## Everything else this module had to decide
//!
//! * **`clock` and `space` on an object are structural**, not device
//!   properties. They name a clock domain (§4.2) and an address space (§4.1),
//!   both of which the *machine* owns, so they are lifted out of the property
//!   bag and resolved here; a device never sees them.
//! * **A clock is a scaled reference to one oscillator**, as in
//!   `master / 12`. §4.2 is explicit that a domain's root is a declared
//!   crystal, so a bare frequency (`clock = 5 MHz`) is refused with a message
//!   saying to declare an `osc`. The scale is exact rational arithmetic and is
//!   stored as `mul`/`div`, never as hertz — that is the whole point of §4.2.
//! * **Template instances namespace with `.`** — `instance core0 =
//!   cpu_complex(…)` declaring `cpu` gives `core0.cpu`. §4.4's device
//!   composition already reads `parent.child`, and a reference resolves by
//!   trying the innermost namespace first, so a template body naming `plic`
//!   finds its own `plic` if it has one and the outer one otherwise.
//! * **`include` is include-once.** Two files pulling in `pci-common.machine`
//!   splice it once, keyed on the canonical name the loader returns. The
//!   alternative is a duplicate-declaration error for the ordinary case, which
//!   would force include guards on a language that has no `#ifdef`.
//! * **File-scope statements are the machine's prelude.** An `include`d
//!   fragment is a list of `template`s and objects (§5); everything at file
//!   scope other than the `machine` block itself is spliced in ahead of the
//!   machine's own body, in file order.
//! * **`extends` stacks one machine on another.** `machine "seedsigner"
//!   extends "raspi0" { … }` is raspi0's body followed by its own: the board
//!   and the add-on plugged into it, without a second copy of the board to
//!   drift. A machine another one extends is a base, so a description that
//!   `include`s the base's file and declares one leaf resolves the leaf
//!   without being told; parameters stay one namespace across the chain.
//!   A board may re-declare a `param` its base declared, which sets that
//!   parameter's default for the board (`param sd-size = 32M` in a machine
//!   that `extends "samd51j20a"`): the board cannot reach into its base's
//!   objects, so the base's knobs are how it changes them. Declaring one
//!   twice anywhere else is still an error, and `-p` still wins.
//! * **`drop object` and `replace object` edit what came before them.** A
//!   board that `extends` another and lacks one of its parts writes `drop
//!   object atecc`; one with a different part in the same place writes
//!   `replace object oled "solomon.ssd1306" { … }`. Both are legal only
//!   directly in a `machine` body and act, in order, on the expanded
//!   statements *before* them — the prelude, the bases, and anything earlier
//!   in the same body — never on what follows. The object must be declared
//!   there, by its fully qualified name (`core0.cpu` for one a template
//!   instance made), or the edit is an error: an edit that silently did
//!   nothing would be a typo nobody finds.
//!   - `drop` removes the object, every `wire` with a pin on it (a rail tied
//!     to one of its pins included) and every `map` whose target is it or a
//!     region of it. A property, clock or map bound before it that still
//!     names the object is an error pointing there, because a link to nothing
//!     would otherwise resolve to a plain string. The name is free afterwards:
//!     `drop` then `object` under the same name declares a new part, with
//!     wires of its own.
//!   - `replace` swaps the declaration where it stands — same position, so
//!     the same [`ObjectId`] — for the new class and properties, nothing
//!     merged from the old; links in it resolve from the scope the original
//!     was declared in. Wires and maps naming it now name the replacement.
//! * **`param` is machine-wide.** One namespace, whichever file declared it,
//!   because `-p ram=8G` names one knob and a scoped parameter would make that
//!   ambiguous. `param` and `template` are declarations, not statements, so
//!   writing either inside a `for` or a `template` body is an error rather
//!   than a repetition.
//! * **Fan-in is not rewritten.** §4.3 offers two ways to make wired-OR work
//!   and says rsemu takes the first: a sink tracks which sources assert, which
//!   [`core::wire::FanIn`] implements. So two `wire`s naming one destination
//!   resolve to two edges on one pin, and no combiner is synthesised.
//!
//! [`core::wire::FanIn`]: crate::core::wire::FanIn
//!
//! # Bounds
//!
//! Every recursion and every repetition is capped by [`ResolveOptions`], and
//! all arithmetic is checked: a machine file is untrusted input, so this
//! module returns diagnostics where it might otherwise recurse forever,
//! allocate a terabyte, or panic.

use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::core::clock::GlobalTime;
use crate::core::props::{Duration, Link, Props, Value};
use crate::core::sched::ThreadingMode;
use crate::machine::ast::{
    BinOp, DropStmt, Expr, ForStmt, InstanceStmt, MapStmt, Name, NamePart, ObjectDecl, OscDecl,
    ParamDecl, Path, Property, QuantumStmt, ReplaceStmt, SpaceDecl, Stmt, TemplateDecl,
    ThreadingStmt, UnOp, WireStmt,
};
use crate::machine::builtin::Rail;
use crate::machine::diag::Diagnostic;
use crate::machine::lexer::{NumLit, NumUnit, Radix};
use crate::machine::rational::Rational;
use crate::machine::sources::{FileId, IncludeLoader, SourceMap};
use crate::machine::span::{Span, Spanned};

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Knobs and limits for one resolution.
///
/// The limits are not tuning: they are what makes `for i in 0..2**40` a
/// diagnostic instead of an out-of-memory kill. Raise them for a genuinely
/// enormous machine, but raise them deliberately.
#[derive(Debug, Clone)]
pub struct ResolveOptions {
    /// Parameter overrides, as `-p name=text` pairs, in command-line order.
    ///
    /// The text is parsed with
    /// [`Value::parse_scalar`](crate::core::props::Value::parse_scalar), which
    /// is the same guesser the CLI would have to use anyway. A name that no
    /// `param` declares is an error, not a silent no-op.
    pub params: Vec<(String, String)>,
    /// Which `machine` block to resolve, when a file declares several.
    pub machine: Option<String>,
    /// How deep `include`, `template` and `for` may nest, together.
    pub max_depth: u32,
    /// How many statements the expansion may produce in total.
    pub max_statements: u32,
    /// How many times one `for` may repeat.
    pub max_iterations: u64,
    /// How many expression nodes substitution may produce in total.
    ///
    /// The limit a template bomb hits: substituting a parameter splices the
    /// argument's whole expression, so `t(a = a + a)` nested *n* deep is 2ⁿ
    /// nodes even though the file is *n* lines long.
    pub max_expr_nodes: u32,
}

impl Default for ResolveOptions {
    fn default() -> Self {
        ResolveOptions {
            params: Vec::new(),
            machine: None,
            max_depth: 32,
            max_statements: 65_536,
            max_iterations: 4_096,
            max_expr_nodes: 1_000_000,
        }
    }
}

impl ResolveOptions {
    /// Default options.
    pub fn new() -> ResolveOptions {
        ResolveOptions::default()
    }

    /// Add a parameter override, as `-p name=value` would.
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.push((name.into(), value.into()));
        self
    }

    /// Choose which `machine` block to resolve.
    #[must_use]
    pub fn with_machine(mut self, name: impl Into<String>) -> Self {
        self.machine = Some(name.into());
        self
    }
}

// ---------------------------------------------------------------------------
// The resolved machine
// ---------------------------------------------------------------------------

/// An oscillator's index in [`Resolved::oscillators`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OscId(pub u32);

/// An address space's index in [`Resolved::spaces`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpaceId(pub u32);

/// An object's index in [`Resolved::objects`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId(pub u32);

/// Where each property was written, kept beside the [`Props`] it describes.
///
/// [`Props`] is the device-facing bag and deliberately holds no spans; the
/// validator still has to put a caret under `clok = master / 12`. Ordered like
/// the properties themselves, so iteration is deterministic.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PropSpans {
    entries: Vec<(String, Span)>,
}

impl PropSpans {
    /// An empty set.
    pub fn new() -> PropSpans {
        PropSpans {
            entries: Vec::new(),
        }
    }

    /// Record where `name` was written, replacing any earlier record.
    pub fn insert(&mut self, name: impl Into<String>, span: Span) {
        let name = name.into();
        for entry in &mut self.entries {
            if entry.0 == name {
                entry.1 = span;
                return;
            }
        }
        self.entries.push((name, span));
    }

    /// Where `name` was written.
    pub fn get(&self, name: &str) -> Option<Span> {
        self.entries
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, s)| *s)
    }

    /// Where `name` was written, or `fallback` when it was not written at all
    /// — a default has no span of its own.
    pub fn get_or(&self, name: &str, fallback: Span) -> Span {
        self.get(name).unwrap_or(fallback)
    }

    /// The properties and their spans, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, Span)> {
        self.entries.iter().map(|(n, s)| (n.as_str(), *s))
    }
}

/// A declared crystal (`ROADMAP.md` §4.2): the root of one clock domain tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Oscillator {
    /// Its fully qualified name.
    pub name: String,
    /// Its frequency in hertz, exactly — `236250000/11` is not an integer and
    /// is never rounded.
    pub hz: Rational,
    /// Where the name was written.
    pub name_span: Span,
    /// The whole declaration.
    pub span: Span,
}

/// A declared address space (`ROADMAP.md` §4.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Space {
    /// Its fully qualified name.
    pub name: String,
    /// Its properties, evaluated.
    pub props: Props,
    /// Where each property was written.
    pub prop_spans: PropSpans,
    /// Where the name was written.
    pub name_span: Span,
    /// The whole declaration.
    pub span: Span,
}

/// Which clock domain another domain hangs from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockParent {
    /// A declared crystal.
    Osc(OscId),
    /// Another object's domain, so that `cpu / 2` tracks the CPU exactly.
    Object(ObjectId),
}

/// An object's clock domain: a parent and an exact rational scale.
///
/// `mul`/`div` rather than a frequency, because §4.2's exactness is a property
/// of the *ratio*: `master / 12` and `master / 4` give exactly 3 PPU dots per
/// CPU cycle whatever the crystal turns out to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clock {
    /// What this domain divides.
    pub parent: ClockParent,
    /// Numerator of the scale, in lowest terms.
    pub mul: u64,
    /// Denominator of the scale, in lowest terms; never zero.
    pub div: u64,
    /// Where the expression was written.
    pub span: Span,
}

/// A declared device (`ROADMAP.md` §4.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
    /// Its fully qualified name, template prefix included.
    pub name: String,
    /// Its registry class, as written in quotes.
    pub class: String,
    /// Its clock domain, if it declared one.
    pub clock: Option<Clock>,
    /// The address space it sees, if it declared one.
    pub space: Option<SpaceId>,
    /// Its properties, evaluated, with `clock` and `space` removed.
    pub props: Props,
    /// Where each property was written.
    pub prop_spans: PropSpans,
    /// Where the class was written.
    pub class_span: Span,
    /// Where the name was written.
    pub name_span: Span,
    /// The whole declaration.
    pub span: Span,
}

/// What a `map` statement puts into an address space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MapTarget {
    /// An object, or one named region of it: `apu.regs`.
    Region {
        /// The object.
        object: ObjectId,
        /// The region within it, or `None` for the object's whole region.
        region: Option<String>,
        /// Where it was written.
        span: Span,
    },
    /// `mirror(x)` — a window that repeats its target to fill the mapping.
    Mirror {
        /// What is mirrored.
        inner: Box<MapTarget>,
        /// Where it was written.
        span: Span,
    },
    /// `alias(x)` or `alias(x, offset)` — a non-repeating window.
    Alias {
        /// What is aliased.
        inner: Box<MapTarget>,
        /// Offset into the target.
        offset: u64,
        /// Where it was written.
        span: Span,
    },
    /// `split(reads, writes)` — one address, two devices.
    Split {
        /// Where a read goes.
        reads: Box<MapTarget>,
        /// Where a write goes.
        writes: Box<MapTarget>,
        /// Where it was written.
        span: Span,
    },
}

impl MapTarget {
    /// Where the target was written.
    pub fn span(&self) -> Span {
        match self {
            MapTarget::Region { span, .. }
            | MapTarget::Mirror { span, .. }
            | MapTarget::Alias { span, .. }
            | MapTarget::Split { span, .. } => *span,
        }
    }

    /// The object at the bottom of the target, past any windows.
    pub fn object(&self) -> ObjectId {
        match self {
            MapTarget::Region { object, .. } => *object,
            MapTarget::Mirror { inner, .. } | MapTarget::Alias { inner, .. } => inner.object(),
            // The read side is the one an access is most likely to be about,
            // and a target only reports one object.
            MapTarget::Split { reads, .. } => reads.object(),
        }
    }
}

/// One `map` statement, resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapping {
    /// The space mapped into.
    pub space: SpaceId,
    /// The base address in that space.
    pub base: u64,
    /// The size of the window, in bytes.
    pub size: u64,
    /// What is mapped there.
    pub target: MapTarget,
    /// Per-mapping attributes from the trailing block (§4.1).
    pub props: Props,
    /// Where each attribute was written.
    pub prop_spans: PropSpans,
    /// Where the base address was written.
    pub base_span: Span,
    /// Where the size was written.
    pub size_span: Span,
    /// The whole statement.
    pub span: Span,
}

/// One end of a wire: an object and one of its pins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pin {
    /// The object.
    pub object: ObjectId,
    /// The pin's name, as the device knows it.
    pub port: String,
    /// Where the endpoint was written.
    pub span: Span,
}

/// One `wire` statement, resolved (`ROADMAP.md` §4.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wire {
    /// The driving pin.
    pub from: Pin,
    /// The driven pin. Several wires may share one — that is wired-OR, and the
    /// sink tracks its sources.
    pub to: Pin,
    /// Attributes of the **net**, evaluated: `pull`, today.
    ///
    /// The net is the connected component these statements build, so a value
    /// written on one wire covers every pin in that component; the realizer is
    /// what unifies them and what refuses a component that says two things.
    pub props: Props,
    /// Where each of those attributes was written.
    pub prop_spans: PropSpans,
    /// The whole statement.
    pub span: Span,
}

/// `wire gnd -> keypad.row0`: a pin tied to a supply rail ([`Rail`]).
///
/// Kept apart from [`Wire`] because a rail is not an object: it has no
/// [`ObjectId`], no class and no pins, and every consumer of [`Resolved::wires`]
/// may go on assuming both ends of a wire are devices. The realizer folds ties
/// into the same nets as the wires, so a tie and a wire that share a pin are one
/// piece of copper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tie {
    /// The rail driving the net.
    pub rail: Rail,
    /// Where the rail was named.
    pub rail_span: Span,
    /// The pin it is tied to.
    pub to: Pin,
    /// Attributes of the net, exactly as on a [`Wire`].
    pub props: Props,
    /// Where each of those attributes was written.
    pub prop_spans: PropSpans,
    /// The whole statement.
    pub span: Span,
}

/// A machine description with every name resolved and every value evaluated.
///
/// The realizer's input. Ids index the vectors directly, and the vectors are
/// in declaration order, so two runs over one file produce identical output
/// (`CLAUDE.md`, determinism).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    /// The machine's name, as written in `machine "nes"`.
    pub name: String,
    /// Parameter values after overrides, in declaration order.
    pub params: Props,
    /// Where each parameter was declared.
    pub param_spans: PropSpans,
    /// The oscillators, in declaration order.
    pub oscillators: Vec<Oscillator>,
    /// The address spaces, in declaration order.
    pub spaces: Vec<Space>,
    /// The objects, in declaration order.
    pub objects: Vec<Object>,
    /// The memory map, in file order.
    pub maps: Vec<Mapping>,
    /// The wires, in file order.
    pub wires: Vec<Wire>,
    /// The `wire` statements whose source is a supply rail, in file order.
    pub ties: Vec<Tie>,
    /// Where the machine's name was written.
    pub name_span: Span,
    /// The threading mode the board declared with a `threading` statement, if
    /// it declared one.
    ///
    /// # What a board is allowed to say, and what it is not
    ///
    /// `ROADMAP.md` §4.2 splits the question in two, and this field is only
    /// the half that belongs to the hardware. Whether a board's processors are
    /// **genuinely concurrent** is a fact about the board: an SMP machine's
    /// cores really do execute at the same instant, and a NES's CPU and PPU
    /// really do not — one drives the tree and the other is computed from it.
    /// How many host threads to spend, and whether this particular run wants
    /// reproducibility more than speed, are facts about the *run*, so
    /// [`RealizeOptions::threading`](crate::machine::realize::RealizeOptions::threading)
    /// overrides this and the worker count is not in the grammar at all.
    ///
    /// So a file that says `threading parallel` is stating a **default**, not
    /// a requirement, and `rsemu run … --threading deterministic` still wins.
    /// No file shipped in `machines/` declares one: the default has to stay
    /// [`ThreadingMode::Deterministic`] for the regression suite, and a board
    /// that quietly took itself out of it would be the worst of both.
    pub threading: Option<ThreadingMode>,
    /// Where the `threading` statement was written, for a diagnostic that
    /// wants to point at it.
    pub threading_span: Option<Span>,
    /// The scheduler quantum the board declared with a `quantum` statement
    /// (`quantum = 20us`), if it declared one.
    ///
    /// # Why a board may say it
    ///
    /// [`SchedulerConfig::quantum`](crate::core::sched::SchedulerConfig::quantum)
    /// is how far apart two processors' turns may land, and on most boards
    /// that is a matter of speed only: catch-up makes every access exact
    /// whatever it is. On a board whose chips talk to each other in real
    /// time — two MCUs on a bit-banged bus, each waiting for the other within
    /// a few hundred microseconds — it is a fact the firmware can see, so
    /// the board is entitled to state the interleaving it needs, as it is
    /// entitled to state its threading mode.
    ///
    /// Like [`Resolved::threading`] it is a **default**:
    /// [`RealizeOptions::quantum`](crate::machine::realize::RealizeOptions::quantum)
    /// overrides it, and it overrides
    /// [`RealizeOptions::scheduler`](crate::machine::realize::RealizeOptions::scheduler)'s
    /// quantum, which is the fallback for a board that says nothing.
    pub quantum: Option<GlobalTime>,
    /// Where the `quantum` statement was written.
    pub quantum_span: Option<Span>,
    /// The whole `machine` block.
    pub span: Span,
}

impl Resolved {
    /// An oscillator by id.
    pub fn oscillator(&self, id: OscId) -> Option<&Oscillator> {
        self.oscillators.get(id.0 as usize)
    }

    /// An address space by id.
    pub fn space(&self, id: SpaceId) -> Option<&Space> {
        self.spaces.get(id.0 as usize)
    }

    /// An object by id.
    pub fn object(&self, id: ObjectId) -> Option<&Object> {
        self.objects.get(id.0 as usize)
    }

    /// An object by fully qualified name.
    pub fn object_named(&self, name: &str) -> Option<(ObjectId, &Object)> {
        self.objects
            .iter()
            .enumerate()
            .find(|(_, o)| o.name == name)
            .map(|(i, o)| (ObjectId(u32::try_from(i).unwrap_or(u32::MAX)), o))
    }

    /// How many wires drive `pin`'s object and port — the fan-in §4.3 expects a
    /// sink to resolve.
    pub fn fan_in(&self, object: ObjectId, port: &str) -> usize {
        self.wires
            .iter()
            .filter(|w| w.to.object == object && w.to.port == port)
            .count()
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Resolve a machine description.
///
/// `root` must already be in `map`; `loader` supplies any `include`d file (use
/// [`NoIncludes`](crate::machine::sources::NoIncludes) when there is no search
/// path). Included files are added to `map` as they are read, so the returned
/// diagnostic renders against it whichever file it points into.
///
/// ```
/// use rsemu_core::machine::resolver::{ResolveOptions, resolve};
/// use rsemu_core::machine::sources::{NoIncludes, SourceMap};
///
/// let mut map = SourceMap::new();
/// let root = map.add(
///     "nes.machine",
///     r#"machine "nes" {
///          osc master = 236250000/11 Hz
///          object cpu "mos6502" { clock = master / 12 }
///          object ppu "nes.ppu" { clock = master / 4 }
///          wire ppu.nmi -> cpu.nmi
///        }"#,
/// )
/// .expect("fits");
/// let machine = resolve(&mut map, root, &mut NoIncludes, &ResolveOptions::new())
///     .map_err(|d| map.to_error(&d))?;
///
/// // The CPU:PPU ratio is exact, and it is 3 whatever the crystal is.
/// assert_eq!(machine.objects.len(), 2);
/// assert_eq!(machine.wires.len(), 1);
/// # Ok::<(), rsemu_core::Error>(())
/// ```
pub fn resolve(
    map: &mut SourceMap,
    root: FileId,
    loader: &mut dyn IncludeLoader,
    options: &ResolveOptions,
) -> Result<Resolved, Diagnostic> {
    Resolver::new(options).run(map, root, loader)
}

// ---------------------------------------------------------------------------
// Stage 1: includes
// ---------------------------------------------------------------------------

/// One frame of the include stack: which file, and the `include` that pulled
/// it in.
#[derive(Debug, Clone)]
struct IncludeFrame {
    name: String,
    at: Span,
}

/// A statement plus the template-instance namespace it was expanded into.
#[derive(Debug, Clone)]
struct Scoped {
    /// `""` at machine level, `"core0."` inside an instance, and so on.
    scope: String,
    stmt: Stmt,
}

/// What a name refers to. One namespace for all three, so a link never has to
/// guess which table to look in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decl {
    Osc(OscId),
    Space(SpaceId),
    Object(ObjectId),
}

impl Decl {
    fn what(self) -> &'static str {
        match self {
            Decl::Osc(_) => "oscillator",
            Decl::Space(_) => "address space",
            Decl::Object(_) => "object",
        }
    }
}

/// The resolver's working state.
struct Resolver<'a> {
    options: &'a ResolveOptions,
    /// Templates by name, from every file.
    templates: BTreeMap<String, TemplateDecl>,
    /// Parameter bindings, as expressions ready to substitute.
    params: BTreeMap<String, Binding>,
    /// Parameters in declaration order, for messages and for `Resolved`.
    param_order: Vec<String>,
    /// Declared names, in declaration order.
    decl_order: Vec<(String, Decl, Span)>,
    /// The same, indexed. `BTreeMap` rather than a hash map: nothing here may
    /// depend on iteration order (`CLAUDE.md`).
    decls: BTreeMap<String, usize>,
    /// How many statements the expansion has produced.
    produced: u32,
    /// How many loop iterations and template instantiations have produced
    /// nothing at all. See [`Resolver::spend_barren`].
    barren: u32,
    /// How many expression nodes substitution has produced.
    ///
    /// A `Cell` because substitution runs behind `&self`, and the count has to
    /// be global: `template t(a) { instance i = t2(a = a + a) }` doubles its
    /// argument at every level, so a per-statement limit would not see the
    /// bomb until it had already been built.
    nodes: ::core::cell::Cell<u32>,
}

/// A name bound to an expression, and where the binding came from.
#[derive(Debug, Clone)]
struct Binding {
    expr: Expr,
    /// Where the binding was declared, for the "ambiguous name" note.
    span: Span,
    /// How many nodes `expr` has, so substituting it costs O(1) to charge.
    nodes: u32,
}

impl Binding {
    /// Bind `expr`, counting it once.
    fn new(expr: Expr, span: Span) -> Binding {
        let nodes = count_nodes(&expr);
        Binding { expr, span, nodes }
    }
}

/// How many nodes an expression has, saturating rather than overflowing.
fn count_nodes(expr: &Expr) -> u32 {
    let mut n: u32 = 1;
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Path(_) => {}
        Expr::Call { args, .. } => {
            for a in args {
                n = n.saturating_add(count_nodes(a));
            }
        }
        Expr::Unary { operand, .. } => n = n.saturating_add(count_nodes(operand)),
        Expr::Binary { lhs, rhs, .. } => {
            n = n
                .saturating_add(count_nodes(lhs))
                .saturating_add(count_nodes(rhs));
        }
        Expr::List { items, .. } => {
            for i in items {
                n = n.saturating_add(count_nodes(i));
            }
        }
        Expr::Map { entries, .. } => {
            for e in entries {
                n = n.saturating_add(count_nodes(&e.value));
            }
        }
    }
    n
}

impl<'a> Resolver<'a> {
    fn new(options: &'a ResolveOptions) -> Resolver<'a> {
        Resolver {
            options,
            templates: BTreeMap::new(),
            params: BTreeMap::new(),
            param_order: Vec::new(),
            decl_order: Vec::new(),
            decls: BTreeMap::new(),
            produced: 0,
            barren: 0,
            nodes: ::core::cell::Cell::new(0),
        }
    }

    fn run(
        mut self,
        map: &mut SourceMap,
        root: FileId,
        loader: &mut dyn IncludeLoader,
    ) -> Result<Resolved, Diagnostic> {
        // 1. Read the whole include tree into one flat statement list.
        let root_name = map.name(root).unwrap_or("<root>").to_owned();
        let mut seen = BTreeSet::new();
        seen.insert(root_name.clone());
        let mut stack = alloc::vec![IncludeFrame {
            name: root_name,
            at: map.file_span(root).unwrap_or(Span::at(0)),
        }];
        let unit = map.parse(root)?;
        let stmts = self.splice(unit.stmts, map, loader, &mut stack, &mut seen)?;

        // 2. Pick the machine block and build its statement list: file-scope
        //    statements first (that is what an `include`d fragment is), then
        //    the machine's own body (its bases' first, if it `extends` one).
        let (machine, own, body, depth) = self.select_machine(&stmts)?;

        // 3. Templates and parameters, from both scopes.
        self.collect_templates(&stmts)?;
        self.collect_templates(&own)?;
        self.collect_params(&stmts, &own, &depth, machine.name.span)?;

        // 4. Expand instances and loops into a flat list of declarations.
        let mut expanded = Vec::new();
        let mut env = Env::new();
        let mut trail = Vec::new();
        self.expand(&body, "", &mut env, &mut trail, 0, &mut expanded)?;

        // 5. `drop object` and `replace object`, in order, each on what
        //    precedes it.
        let expanded = apply_edits(expanded)?;

        // 6. Tables, then values and links.
        self.build_tables(&expanded)?;
        self.finish(machine, &expanded)
    }

    /// Depth-first `include` splicing, in place and in order.
    fn splice(
        &mut self,
        stmts: Vec<Stmt>,
        map: &mut SourceMap,
        loader: &mut dyn IncludeLoader,
        stack: &mut Vec<IncludeFrame>,
        seen: &mut BTreeSet<String>,
    ) -> Result<Vec<Stmt>, Diagnostic> {
        let mut out = Vec::new();
        for stmt in stmts {
            match stmt {
                Stmt::Include(inc) => {
                    let from = stack.last().map_or("", |f| f.name.as_str()).to_owned();
                    if u32::try_from(stack.len()).unwrap_or(u32::MAX) > self.options.max_depth {
                        return Err(Diagnostic::new(
                            inc.span,
                            format!(
                                "`include` nests more than {} levels deep",
                                self.options.max_depth
                            ),
                        ));
                    }
                    let loaded = loader
                        .load(&inc.path.node, &from)
                        .map_err(|message| Diagnostic::new(inc.path.span, message))?;

                    // A cycle names the whole loop, which is the only form of
                    // the message that tells you where to cut it.
                    if let Some(frame) = stack.iter().find(|f| f.name == loaded.name) {
                        let mut path = String::new();
                        for f in stack.iter().skip_while(|f| f.name != loaded.name) {
                            path.push_str(&format!("`{}` → ", f.name));
                        }
                        path.push_str(&format!("`{}`", loaded.name));
                        let note = frame.at;
                        return Err(Diagnostic::new(
                            inc.path.span,
                            format!("include cycle: {path}"),
                        )
                        .with_note(note, "the cycle starts here"));
                    }
                    // Include-once: a fragment two files both need is spliced
                    // once, not twice with duplicate declarations.
                    if !seen.insert(loaded.name.clone()) {
                        continue;
                    }
                    let id = map.add(loaded.name.clone(), loaded.text)?;
                    let unit = map.parse(id)?;
                    stack.push(IncludeFrame {
                        name: loaded.name,
                        at: inc.span,
                    });
                    let inner = self.splice(unit.stmts, map, loader, stack, seen)?;
                    stack.pop();
                    out.extend(inner);
                }
                Stmt::Machine(mut m) => {
                    m.body = self.splice(m.body, map, loader, stack, seen)?;
                    out.push(Stmt::Machine(m));
                }
                Stmt::Template(mut t) => {
                    t.body = self.splice(t.body, map, loader, stack, seen)?;
                    out.push(Stmt::Template(t));
                }
                Stmt::For(mut f) => {
                    f.body = self.splice(f.body, map, loader, stack, seen)?;
                    out.push(Stmt::For(f));
                }
                other => out.push(other),
            }
        }
        Ok(out)
    }

    /// Find the `machine` block to resolve, and the statements that make it up.
    ///
    /// The fourth list is parallel to the second (the machines' own bodies):
    /// how far down the `extends` chain each statement was written, zero for
    /// the root base, so `collect_params` can tell a board re-declaring its
    /// base's parameter from a machine declaring one twice.
    #[allow(clippy::type_complexity)]
    fn select_machine<'s>(
        &self,
        stmts: &'s [Stmt],
    ) -> Result<
        (
            &'s crate::machine::ast::MachineDecl,
            Vec<Stmt>,
            Vec<Stmt>,
            Vec<usize>,
        ),
        Diagnostic,
    > {
        let machines: Vec<&crate::machine::ast::MachineDecl> = stmts
            .iter()
            .filter_map(|s| match s {
                Stmt::Machine(m) => Some(m),
                _ => None,
            })
            .collect();
        let Some(first) = machines.first() else {
            let span = stmts.first().map_or(Span::at(0), Stmt::span);
            return Err(Diagnostic::new(
                span,
                "no `machine` block: a description must declare one, as in `machine \"nes\" { … }`",
            ));
        };
        let chosen = match &self.options.machine {
            Some(want) => match machines.iter().find(|m| &m.name.node == want) {
                Some(m) => *m,
                None => {
                    let names = list(machines.iter().map(|m| m.name.node.as_str()));
                    return Err(Diagnostic::new(
                        first.name.span,
                        format!("no machine named `{want}`; this description declares {names}"),
                    ));
                }
            },
            None => {
                // A machine another one `extends` is a base, not a candidate:
                // `include "raspi0.machine"` beside `machine "seedsigner"
                // extends "raspi0"` describes one board, the leaf.
                let leaves: Vec<&crate::machine::ast::MachineDecl> = machines
                    .iter()
                    .copied()
                    .filter(|m| {
                        !machines
                            .iter()
                            .any(|other| other.base.as_ref().is_some_and(|b| b.node == m.name.node))
                    })
                    .collect();
                match leaves.as_slice() {
                    [only] => *only,
                    _ => {
                        let names = list(machines.iter().map(|m| m.name.node.as_str()));
                        let second = leaves.get(1).copied().unwrap_or(machines[0]);
                        return Err(Diagnostic::new(
                            second.name.span,
                            format!(
                                "this description declares several machines ({names}); say which \
                                 one to resolve"
                            ),
                        )
                        .with_note(first.name.span, "the first one is declared here"));
                    }
                }
            }
        };

        // The `extends` chain, base first. Bounded by the number of machine
        // blocks, so a loop is a diagnostic rather than a hang.
        let mut chain = alloc::vec![chosen];
        while let Some(base) = &chain[chain.len() - 1].base {
            let Some(found) = machines.iter().copied().find(|m| m.name.node == base.node) else {
                let names = list(machines.iter().map(|m| m.name.node.as_str()));
                return Err(Diagnostic::new(
                    base.span,
                    format!(
                        "no machine named `{}` to extend; this description declares {names} (an \
                         `include` brings a base machine's file in)",
                        base.node
                    ),
                ));
            };
            if chain.iter().any(|m| ::core::ptr::eq(*m, found)) {
                return Err(Diagnostic::new(
                    base.span,
                    format!(
                        "machine `{}` extends itself through its bases",
                        chosen.name.node
                    ),
                ));
            }
            chain.push(found);
        }

        // Prelude first: an `include`d fragment declares objects and templates
        // that the machine is expected to already have. Then each machine of
        // the chain, the base's body before the board built on it.
        let mut body = Vec::new();
        for stmt in stmts {
            match stmt {
                Stmt::Machine(_) | Stmt::Param(_) | Stmt::Template(_) | Stmt::Include(_) => {}
                other => body.push(other.clone()),
            }
        }
        let mut own = Vec::new();
        let mut depth = Vec::new();
        for (level, m) in chain.iter().rev().enumerate() {
            own.extend(m.body.iter().cloned());
            depth.resize(own.len(), level);
        }
        body.extend(own.iter().cloned());
        Ok((chosen, own, body, depth))
    }

    /// Collect `template` declarations, rejecting duplicates.
    fn collect_templates(&mut self, stmts: &[Stmt]) -> Result<(), Diagnostic> {
        for stmt in stmts {
            let Stmt::Template(t) = stmt else { continue };
            let name = literal_name(&t.name, "a template name")?;
            if let Some(prev) = self.templates.get(&name) {
                return Err(Diagnostic::new(
                    t.name.span,
                    format!("template `{name}` is declared twice"),
                )
                .with_note(prev.name.span, "first declared here"));
            }
            self.templates.insert(name, t.clone());
        }
        Ok(())
    }

    /// Collect `param` declarations and apply the caller's overrides.
    ///
    /// `depth` is parallel to `machine`: how far down the `extends` chain
    /// each statement sits. A machine that re-declares a parameter one of
    /// its *bases* declared sets that parameter's default for itself — the
    /// one way a board built on another changes a knob the base exposes,
    /// since it cannot reach into the base's objects. Anything else declared
    /// twice is still an error, and a caller's `-p` still wins over both.
    ///
    /// `scope` is where the machine is named, which is where an override that
    /// matches nothing is reported when there is no better place.
    fn collect_params(
        &mut self,
        file: &[Stmt],
        machine: &[Stmt],
        depth: &[usize],
        scope: Span,
    ) -> Result<(), Diagnostic> {
        let mut decls: Vec<&ParamDecl> = Vec::new();
        // Where each name was first declared, at which chain depth (`None`
        // at file scope), and its index in `decls`.
        let mut seen: BTreeMap<String, Span> = BTreeMap::new();
        let mut owner: BTreeMap<String, (Option<usize>, usize)> = BTreeMap::new();
        let levels = file
            .iter()
            .map(|_| None)
            .chain(depth.iter().copied().map(Some));
        for (stmt, level) in file.iter().chain(machine.iter()).zip(levels) {
            let Stmt::Param(p) = stmt else { continue };
            let name = literal_name(&p.name, "a parameter name")?;
            if let Some(prev) = seen.get(&name) {
                match owner.get(&name) {
                    Some(&(Some(base), at)) if level.is_some_and(|l| l > base) => {
                        // A board re-declaring its base's knob: the new
                        // default replaces the old, in the base's order.
                        decls[at] = p;
                        owner.insert(name, (level, at));
                        continue;
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            p.name.span,
                            format!("parameter `{name}` is declared twice"),
                        )
                        .with_note(*prev, "first declared here"));
                    }
                }
            }
            seen.insert(name.clone(), p.name.span);
            owner.insert(name.clone(), (level, decls.len()));
            self.param_order.push(name);
            decls.push(p);
        }
        // A `param` anywhere else is refused: `-p` names one knob, and a knob
        // that exists once per loop iteration is not one knob.
        reject_nested_params(file)?;
        reject_nested_params(machine)?;

        for (i, decl) in decls.iter().enumerate() {
            let name = &self.param_order[i];
            let override_text = self
                .options
                .params
                .iter()
                .rev()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.as_str());
            let expr = match (override_text, &decl.default) {
                (Some(text), _) => value_expr(&Value::parse_scalar(text), decl.name.span)
                    .ok_or_else(|| {
                        Diagnostic::new(
                            decl.name.span,
                            format!("`-p {name}={text}` cannot be used as a value here"),
                        )
                    })?,
                (None, Some(default)) => default.clone(),
                (None, None) => {
                    return Err(Diagnostic::new(
                        decl.span,
                        format!(
                            "parameter `{name}` has no default and was not given a value (pass \
                             `-p {name}=…`)"
                        ),
                    ));
                }
            };
            self.params
                .insert(name.clone(), Binding::new(expr, decl.name.span));
        }

        // An override nobody declared is a typo, and silently ignoring it is
        // how an afternoon disappears.
        //
        // An override was written on a command line, so there is no place in
        // the file that is *it*. The caret used to go under the first `param`
        // the machine declares, whatever that was — `-p hd0siez=1` pointed at
        // `param basemem = 640K`, which reads as though `basemem` were the
        // problem. It goes under the parameter that was probably meant when
        // one is close, and otherwise under the machine's own name, which is
        // at least the subject of the sentence.
        for (name, _) in &self.options.params {
            if !self.params.contains_key(name) {
                let known = list(self.param_order.iter().map(String::as_str));
                let names: Vec<&str> = self.param_order.iter().map(String::as_str).collect();
                let near = crate::core::props::suggest(name, &names);
                let span = near.and_then(|n| seen.get(n).copied()).unwrap_or(scope);
                let hint = near.map_or_else(String::new, |n| format!(" (did you mean `{n}`?)"));
                return Err(Diagnostic::new(
                    span,
                    format!("no parameter named `{name}`{hint}; this machine declares {known}"),
                ));
            }
        }
        Ok(())
    }
}

/// `param` is only legal at file scope or directly inside a `machine`.
fn reject_nested_params(stmts: &[Stmt]) -> Result<(), Diagnostic> {
    for stmt in stmts {
        match stmt {
            Stmt::For(f) => {
                nested_param(&f.body)?;
                reject_nested_params(&f.body)?;
            }
            Stmt::Template(t) => {
                nested_param(&t.body)?;
                reject_nested_params(&t.body)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn nested_param(body: &[Stmt]) -> Result<(), Diagnostic> {
    for stmt in body {
        // Both are declarations rather than statements: repeating one per loop
        // iteration has no meaning, and silently ignoring it would surface as
        // "no template named …" pointing at the use rather than the mistake.
        let (span, what) = match stmt {
            Stmt::Param(p) => (p.span, "param"),
            Stmt::Template(t) => (t.span, "template"),
            _ => continue,
        };
        return Err(Diagnostic::new(
            span,
            format!("`{what}` must be declared at file scope or directly inside a `machine` block"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Stage 2: expansion
// ---------------------------------------------------------------------------

/// Lexically scoped bindings: parameters at the bottom, then one frame per
/// template instantiation or loop iteration.
#[derive(Debug)]
struct Env {
    frames: Vec<BTreeMap<String, Binding>>,
}

impl Env {
    fn new() -> Env {
        Env { frames: Vec::new() }
    }

    fn get<'e>(&'e self, name: &str, params: &'e BTreeMap<String, Binding>) -> Option<&'e Binding> {
        for frame in self.frames.iter().rev() {
            if let Some(b) = frame.get(name) {
                return Some(b);
            }
        }
        params.get(name)
    }
}

impl Resolver<'_> {
    /// Expand instances and loops, substituting bindings as it goes.
    ///
    /// `trail` is the stack of template names currently being instantiated, so
    /// recursion can be named rather than merely stopped.
    fn expand(
        &mut self,
        stmts: &[Stmt],
        scope: &str,
        env: &mut Env,
        trail: &mut Vec<(String, Span)>,
        depth: u32,
        out: &mut Vec<Scoped>,
    ) -> Result<(), Diagnostic> {
        if depth > self.options.max_depth {
            let span = stmts.first().map_or(Span::at(0), Stmt::span);
            return Err(Diagnostic::new(
                span,
                format!(
                    "`template` and `for` nest more than {} levels deep",
                    self.options.max_depth
                ),
            ));
        }
        for stmt in stmts {
            match stmt {
                // Already collected, or already spliced.
                Stmt::Param(_) | Stmt::Template(_) | Stmt::Include(_) => {}
                Stmt::Machine(m) => {
                    return Err(Diagnostic::new(
                        m.span,
                        "a `machine` block cannot appear inside another statement",
                    ));
                }
                Stmt::For(f) => self.expand_for(f, scope, env, trail, depth, out)?,
                Stmt::Instance(i) => self.expand_instance(i, scope, env, trail, depth, out)?,
                // The parser only accepts these directly in a machine body; a
                // tree built by hand gets the same answer here.
                Stmt::Drop(_) | Stmt::Replace(_) if depth > 0 => {
                    return Err(Diagnostic::new(
                        stmt.span(),
                        "`drop` and `replace` only appear directly inside a `machine` block",
                    ));
                }
                other => {
                    self.produced = self.produced.saturating_add(1);
                    if self.produced > self.options.max_statements {
                        return Err(Diagnostic::new(
                            other.span(),
                            format!(
                                "expansion produced more than {} statements",
                                self.options.max_statements
                            ),
                        ));
                    }
                    out.push(Scoped {
                        scope: scope.to_owned(),
                        stmt: self.substitute(other, env)?,
                    });
                }
            }
        }
        Ok(())
    }

    fn expand_for(
        &mut self,
        f: &ForStmt,
        scope: &str,
        env: &mut Env,
        trail: &mut Vec<(String, Span)>,
        depth: u32,
        out: &mut Vec<Scoped>,
    ) -> Result<(), Diagnostic> {
        let var = literal_name(&f.var, "a loop variable")?;
        let start = self.const_int(&f.start, env)?;
        let end = self.const_int(&f.end, env)?;
        // Widened, because `for i in i64::MIN..i64::MAX` must be a diagnostic
        // rather than an overflow panic in a debug build.
        let last = i128::from(end) - i128::from(!f.inclusive);
        if last < i128::from(start) {
            // An empty range is not an error — `for i in 0..0` is how a
            // parameterised count of zero has to spell itself.
            return Ok(());
        }
        let count = (last - i128::from(start) + 1).unsigned_abs();
        if count > u128::from(self.options.max_iterations) {
            return Err(Diagnostic::new(
                f.start.span().join(f.end.span()),
                format!(
                    "this loop runs {count} times; the limit is {}",
                    self.options.max_iterations
                ),
            ));
        }
        let mut value = i128::from(start);
        while value <= last {
            let Ok(index) = i64::try_from(value) else {
                return Ok(());
            };
            let mut frame = BTreeMap::new();
            frame.insert(
                var.clone(),
                Binding::new(int_expr(index, f.var.span), f.var.span),
            );
            env.frames.push(frame);
            let before = self.produced;
            let result = self.expand(&f.body, scope, env, trail, depth + 1, out);
            env.frames.pop();
            result?;
            if self.produced == before {
                self.spend_barren(f.span)?;
            }
            value += 1;
        }
        Ok(())
    }

    /// Charge one expansion that produced no statement against the budget.
    ///
    /// Every other limit here counts something that was *made*: statements,
    /// expression nodes. An expansion that makes nothing is invisible to all
    /// of them, and it nests — four empty `for i in 0..4096` loops inside one
    /// another are 2^48 iterations, and thirty argument-less templates that
    /// each instantiate the one below twice are 2^30 instantiations. Both are
    /// a few hundred bytes of file, both pass the per-loop and the depth
    /// limits, and both used to keep the resolver busy for longer than anyone
    /// would wait, with no diagnostic at the end of it.
    ///
    /// The budget is [`ResolveOptions::max_statements`] again rather than a
    /// number of its own: an expansion that produces a statement is already
    /// bounded by that limit, so charging the ones that do not against the
    /// same figure bounds the total work at twice it, and no description that
    /// resolved before can fail now unless it spent more than sixty-five
    /// thousand expansions on nothing.
    fn spend_barren(&mut self, span: Span) -> Result<(), Diagnostic> {
        self.barren = self.barren.saturating_add(1);
        if self.barren > self.options.max_statements {
            return Err(Diagnostic::new(
                span,
                format!(
                    "expansion ran more than {} loop iterations and template instances that \
                     produced nothing",
                    self.options.max_statements
                ),
            ));
        }
        Ok(())
    }

    fn expand_instance(
        &mut self,
        inst: &InstanceStmt,
        scope: &str,
        env: &mut Env,
        trail: &mut Vec<(String, Span)>,
        depth: u32,
        out: &mut Vec<Scoped>,
    ) -> Result<(), Diagnostic> {
        let template_name = literal_name(&inst.template, "a template name")?;
        let Some(template) = self.templates.get(&template_name).cloned() else {
            let known = list(self.templates.keys().map(String::as_str));
            return Err(Diagnostic::new(
                inst.template.span,
                format!("no template named `{template_name}`; declared templates are {known}"),
            ));
        };
        if let Some((_, at)) = trail.iter().find(|(n, _)| *n == template_name) {
            let mut path = String::new();
            for (n, _) in trail.iter().skip_while(|(n, _)| *n != template_name) {
                path.push_str(&format!("`{n}` → "));
            }
            path.push_str(&format!("`{template_name}`"));
            return Err(
                Diagnostic::new(inst.template.span, format!("template recursion: {path}"))
                    .with_note(*at, "the cycle starts here"),
            );
        }

        // Bind arguments in the *caller's* environment, so a template body
        // never sees a name from the call site by accident.
        let mut frame: BTreeMap<String, Binding> = BTreeMap::new();
        let mut positional = 0usize;
        let mut bound: Vec<String> = Vec::new();
        for arg in &inst.args {
            let (name, span) = match &arg.name {
                Some(n) => (literal_name(n, "an argument name")?, n.span),
                None => {
                    let Some(param) = template.params.get(positional) else {
                        return Err(Diagnostic::new(
                            arg.span,
                            format!(
                                "template `{template_name}` takes {} argument(s)",
                                template.params.len()
                            ),
                        ));
                    };
                    positional += 1;
                    (literal_name(&param.name, "a parameter name")?, arg.span)
                }
            };
            if !template
                .params
                .iter()
                .any(|p| p.name.as_literal() == Some(name.as_str()))
            {
                let known = list(template.params.iter().filter_map(|p| p.name.as_literal()));
                return Err(Diagnostic::new(
                    span,
                    format!(
                        "template `{template_name}` has no parameter `{name}`; it takes {known}"
                    ),
                ));
            }
            if bound.contains(&name) {
                return Err(Diagnostic::new(
                    span,
                    format!("argument `{name}` is given twice"),
                ));
            }
            bound.push(name.clone());
            frame.insert(
                name,
                Binding::new(self.substitute_expr(&arg.value, env)?, arg.span),
            );
        }
        for param in &template.params {
            let name = literal_name(&param.name, "a parameter name")?;
            if frame.contains_key(&name) {
                continue;
            }
            let Some(default) = &param.default else {
                return Err(Diagnostic::new(
                    inst.span,
                    format!(
                        "template `{template_name}` needs an argument for `{name}`, which has no \
                         default"
                    ),
                ));
            };
            // A default is evaluated in the template's own frame, so one
            // parameter may be defined in terms of another declared before it.
            let expr = {
                env.frames.push(frame.clone());
                let out = self.substitute_expr(default, env);
                env.frames.pop();
                out?
            };
            frame.insert(name, Binding::new(expr, param.span));
        }

        let instance = self.expand_name(&inst.name, env)?;
        let inner_scope = format!("{scope}{instance}.");
        env.frames.push(frame);
        trail.push((template_name, inst.template.span));
        let before = self.produced;
        let result = self.expand(&template.body, &inner_scope, env, trail, depth + 1, out);
        trail.pop();
        env.frames.pop();
        result?;
        if self.produced == before {
            self.spend_barren(inst.span)?;
        }
        Ok(())
    }

    /// Substitute bindings through one declaration statement.
    fn substitute(&self, stmt: &Stmt, env: &Env) -> Result<Stmt, Diagnostic> {
        Ok(match stmt {
            Stmt::Osc(o) => Stmt::Osc(OscDecl {
                name: self.expanded_name(&o.name, env)?,
                freq: self.substitute_expr(&o.freq, env)?,
                unit: o.unit.clone(),
                span: o.span,
            }),
            Stmt::Space(s) => Stmt::Space(SpaceDecl {
                name: self.expanded_name(&s.name, env)?,
                props: self.substitute_props(&s.props, env)?,
                span: s.span,
            }),
            Stmt::Object(o) => Stmt::Object(ObjectDecl {
                name: self.expanded_name(&o.name, env)?,
                class: o.class.clone(),
                props: self.substitute_props(&o.props, env)?,
                span: o.span,
            }),
            Stmt::Map(m) => Stmt::Map(MapStmt {
                space: self.expanded_name(&m.space, env)?,
                base: self.substitute_expr(&m.base, env)?,
                size: self.substitute_expr(&m.size, env)?,
                target: self.substitute_expr(&m.target, env)?,
                props: self.substitute_props(&m.props, env)?,
                span: m.span,
            }),
            Stmt::Wire(w) => Stmt::Wire(WireStmt {
                from: self.substitute_path(&w.from, env)?,
                to: self.substitute_path(&w.to, env)?,
                props: self.substitute_props(&w.props, env)?,
                span: w.span,
            }),
            Stmt::Quantum(q) => Stmt::Quantum(QuantumStmt {
                value: self.substitute_expr(&q.value, env)?,
                span: q.span,
            }),
            Stmt::Drop(d) => Stmt::Drop(DropStmt {
                target: self.substitute_path(&d.target, env)?,
                span: d.span,
            }),
            Stmt::Replace(r) => Stmt::Replace(ReplaceStmt {
                target: self.substitute_path(&r.target, env)?,
                class: r.class.clone(),
                props: self.substitute_props(&r.props, env)?,
                span: r.span,
            }),
            other => other.clone(),
        })
    }

    fn substitute_props(&self, props: &[Property], env: &Env) -> Result<Vec<Property>, Diagnostic> {
        let mut out = Vec::with_capacity(props.len());
        for p in props {
            out.push(Property {
                name: self.expanded_name(&p.name, env)?,
                value: self.substitute_expr(&p.value, env)?,
                span: p.span,
            });
        }
        Ok(out)
    }

    fn substitute_path(&self, path: &Path, env: &Env) -> Result<Path, Diagnostic> {
        let mut segments = Vec::with_capacity(path.segments.len());
        for seg in &path.segments {
            segments.push(self.expanded_name(seg, env)?);
        }
        Ok(Path {
            segments,
            span: path.span,
        })
    }

    /// Replace bound single-segment paths with what they are bound to.
    ///
    /// Only single-segment: a parameter cannot be dotted, so `ppu.regs` is
    /// never touched even if a parameter happens to be called `ppu`.
    fn substitute_expr(&self, expr: &Expr, env: &Env) -> Result<Expr, Diagnostic> {
        self.charge(1, expr.span())?;
        Ok(match expr {
            Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) => expr.clone(),
            Expr::Path(p) => {
                if p.segments.len() == 1
                    && let Some(name) = p.segments[0].as_literal()
                    && let Some(binding) = env.get(name, &self.params)
                {
                    self.charge(binding.nodes, expr.span())?;
                    return Ok(binding.expr.clone());
                }
                Expr::Path(self.substitute_path(p, env)?)
            }
            Expr::Call { callee, args, span } => {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.substitute_expr(a, env)?);
                }
                Expr::Call {
                    callee: self.substitute_path(callee, env)?,
                    args: out,
                    span: *span,
                }
            }
            Expr::Unary { op, operand, span } => Expr::Unary {
                op: *op,
                operand: Box::new(self.substitute_expr(operand, env)?),
                span: *span,
            },
            Expr::Binary { op, lhs, rhs, span } => Expr::Binary {
                op: *op,
                lhs: Box::new(self.substitute_expr(lhs, env)?),
                rhs: Box::new(self.substitute_expr(rhs, env)?),
                span: *span,
            },
            Expr::List { items, span } => {
                let mut out = Vec::with_capacity(items.len());
                for i in items {
                    out.push(self.substitute_expr(i, env)?);
                }
                Expr::List {
                    items: out,
                    span: *span,
                }
            }
            Expr::Map { entries, span } => Expr::Map {
                entries: self.substitute_props(entries, env)?,
                span: *span,
            },
        })
    }

    /// Charge `n` expression nodes against the expansion budget.
    fn charge(&self, n: u32, span: Span) -> Result<(), Diagnostic> {
        let total = self.nodes.get().saturating_add(n);
        self.nodes.set(total);
        if total > self.options.max_expr_nodes {
            return Err(Diagnostic::new(
                span,
                format!(
                    "expansion produced more than {} expression nodes",
                    self.options.max_expr_nodes
                ),
            ));
        }
        Ok(())
    }

    /// A [`Name`] with its `$` substitutions evaluated, as text.
    fn expand_name(&self, name: &Name, env: &Env) -> Result<String, Diagnostic> {
        if let Some(text) = name.as_literal() {
            return Ok(text.to_owned());
        }
        let mut out = String::new();
        for part in &name.parts {
            match part {
                NamePart::Literal(text) => out.push_str(text),
                NamePart::Substitution(expr) => {
                    let expr = self.substitute_expr(expr, env)?;
                    out.push_str(&self.name_text(&expr)?);
                }
            }
        }
        // `bank${1/2}` would otherwise produce a name no reference can spell.
        if out.is_empty()
            || !out
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(Diagnostic::new(
                name.span,
                format!("`{out}` is not a valid name once substituted"),
            ));
        }
        Ok(out)
    }

    /// The same, wrapped back into a literal [`Name`] so the AST stays an AST.
    fn expanded_name(&self, name: &Name, env: &Env) -> Result<Name, Diagnostic> {
        let text = self.expand_name(name, env)?;
        Ok(Name {
            parts: alloc::vec![NamePart::Literal(text)],
            span: name.span,
        })
    }

    /// What a substitution contributes to a name.
    fn name_text(&self, expr: &Expr) -> Result<String, Diagnostic> {
        match expr {
            Expr::Str(s) => Ok(s.node.clone()),
            Expr::Bool(b) => Ok(b.node.to_string()),
            Expr::Path(p) if p.as_literal().is_some() => Ok(p.as_literal().unwrap_or_default()),
            other => {
                let value = other.eval_rational()?;
                match value.to_integer() {
                    Some(n) => Ok(n.to_string()),
                    None => Err(Diagnostic::new(
                        other.span(),
                        format!(
                            "`{}/{}` is not a whole number, so it cannot be part of a name",
                            value.numerator(),
                            value.denominator()
                        ),
                    )),
                }
            }
        }
    }

    /// A loop bound: an integer, after substitution.
    fn const_int(&self, expr: &Expr, env: &Env) -> Result<i64, Diagnostic> {
        let expr = self.substitute_expr(expr, env)?;
        let value = expr.eval_rational()?;
        match value.to_integer().and_then(|n| i64::try_from(n).ok()) {
            Some(n) => Ok(n),
            None => Err(Diagnostic::new(
                expr.span(),
                "a loop bound must be a whole number that fits in 64 bits",
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2½: edits
// ---------------------------------------------------------------------------

/// Apply every `drop object` and `replace object`, in order, each to the
/// statements before it. See the module documentation for the rules.
fn apply_edits(stmts: Vec<Scoped>) -> Result<Vec<Scoped>, Diagnostic> {
    let mut out: Vec<Scoped> = Vec::with_capacity(stmts.len());
    for Scoped { scope, stmt } in stmts {
        match stmt {
            Stmt::Drop(d) => drop_object(&d, &scope, &mut out)?,
            Stmt::Replace(r) => replace_object(r, &scope, &mut out)?,
            stmt => out.push(Scoped { scope, stmt }),
        }
    }
    Ok(out)
}

/// The fully qualified name of every object in `stmts`.
fn object_names(stmts: &[Scoped]) -> BTreeSet<String> {
    stmts
        .iter()
        .filter_map(|s| match &s.stmt {
            Stmt::Object(o) => Some(format!("{}{}", s.scope, o.name.as_literal()?)),
            _ => None,
        })
        .collect()
}

/// Which statement of `out` declares the object an edit names, and that
/// object's fully qualified name.
fn edit_target(
    target: &Path,
    scope: &str,
    verb: &str,
    out: &[Scoped],
) -> Result<(usize, String), Diagnostic> {
    let Some(text) = target.as_literal() else {
        return Err(Diagnostic::new(
            target.span,
            "this name was never substituted",
        ));
    };
    for prefix in scopes(scope) {
        let full = format!("{prefix}{text}");
        let found = out.iter().position(|s| match &s.stmt {
            Stmt::Object(o) => o
                .name
                .as_literal()
                .is_some_and(|n| format!("{}{n}", s.scope) == full),
            _ => false,
        });
        if let Some(i) = found {
            return Ok((i, full));
        }
    }
    // Something else of that name gets a message that says what it is.
    for s in out {
        let (name, what) = match &s.stmt {
            Stmt::Osc(o) => (&o.name, "an oscillator"),
            Stmt::Space(sp) => (&sp.name, "an address space"),
            _ => continue,
        };
        if name
            .as_literal()
            .is_some_and(|n| format!("{}{n}", s.scope) == text)
        {
            return Err(Diagnostic::new(
                target.span,
                format!("`{text}` is {what}, and only an object can be {verb}"),
            )
            .with_note(name.span, "declared here"));
        }
    }
    let names = object_names(out);
    let candidates: Vec<&str> = names.iter().map(String::as_str).collect();
    let hint = crate::core::props::suggest(&text, &candidates)
        .map_or_else(String::new, |n| format!(" (did you mean `{n}`?)"));
    Err(Diagnostic::new(
        target.span,
        format!(
            "no object named `{text}` to be {verb}{hint}: an edit acts on what the machine's \
             base, or an earlier statement, declared"
        ),
    ))
}

/// `drop object x`: the object, its wires and its maps go; anything else
/// before the `drop` that still names it is an error.
fn drop_object(stmt: &DropStmt, scope: &str, out: &mut Vec<Scoped>) -> Result<(), Diagnostic> {
    let (at, full) = edit_target(&stmt.target, scope, "dropped", out)?;
    // References resolve against what was declared when the edit was
    // written, the dropped object included.
    let names = object_names(out);
    out.remove(at);
    let names_it = |path: &Path, scope: &str| {
        object_named_by(path, scope, &names, true) == Some(full.as_str())
    };
    out.retain(|s| match &s.stmt {
        Stmt::Wire(w) => !(names_it(&w.from, &s.scope) || names_it(&w.to, &s.scope)),
        Stmt::Map(m) => find_reference(&m.target, &s.scope, &names, &full, 0).is_none(),
        _ => true,
    });
    for s in out.iter() {
        let (exprs, props): (Vec<&Expr>, &[Property]) = match &s.stmt {
            Stmt::Object(o) => (Vec::new(), &o.props),
            Stmt::Space(sp) => (Vec::new(), &sp.props),
            Stmt::Map(m) => (alloc::vec![&m.base, &m.size], &m.props),
            Stmt::Wire(w) => (Vec::new(), &w.props),
            Stmt::Osc(o) => (alloc::vec![&o.freq], &[]),
            _ => continue,
        };
        for expr in exprs.into_iter().chain(props.iter().map(|p| &p.value)) {
            if let Some(span) = find_reference(expr, &s.scope, &names, &full, 0) {
                return Err(Diagnostic::new(
                    span,
                    format!(
                        "this still names `{full}`, which a `drop` removes; drop or replace what \
                         names it as well"
                    ),
                )
                .with_note(stmt.span, "dropped here"));
            }
        }
    }
    Ok(())
}

/// `replace object x "class" { … }`: a new declaration in the old one's place.
fn replace_object(stmt: ReplaceStmt, scope: &str, out: &mut [Scoped]) -> Result<(), Diagnostic> {
    let (at, _) = edit_target(&stmt.target, scope, "replaced", out)?;
    let Some(slot) = out.get_mut(at) else {
        return Ok(());
    };
    let Stmt::Object(old) = &slot.stmt else {
        return Ok(());
    };
    // The name keeps its own text (the object's, without the scope the
    // statement carries) and takes the edit's span, which is where a later
    // diagnostic about the replacement should point.
    let name = Name {
        parts: old.name.parts.clone(),
        span: stmt.target.span,
    };
    slot.stmt = Stmt::Object(ObjectDecl {
        name,
        class: stmt.class,
        props: stmt.props,
        span: stmt.span,
    });
    Ok(())
}

/// The object a dotted path names among `names`, searched the way
/// [`Resolver::object_path`] searches: innermost namespace first, longest
/// object name first.
fn object_named_by<'n>(
    path: &Path,
    scope: &str,
    names: &'n BTreeSet<String>,
    want_port: bool,
) -> Option<&'n str> {
    let mut segments = Vec::with_capacity(path.segments.len());
    for seg in &path.segments {
        segments.push(seg.as_literal()?);
    }
    let limit = if want_port {
        segments.len().saturating_sub(1)
    } else {
        segments.len()
    };
    for prefix in scopes(scope) {
        for take in (1..=limit).rev() {
            let candidate = format!("{prefix}{}", segments.get(..take)?.join("."));
            if let Some(found) = names.get(&candidate) {
                return Some(found.as_str());
            }
        }
    }
    None
}

/// Where `expr` names the object `full`, if it does anywhere.
fn find_reference(
    expr: &Expr,
    scope: &str,
    names: &BTreeSet<String>,
    full: &str,
    depth: u32,
) -> Option<Span> {
    // Substitution splices whole expressions, so a tree can be deeper than
    // the parser's cap; past this, give up looking rather than recurse on.
    if depth > 4 * crate::machine::parser::MAX_DEPTH {
        return None;
    }
    let walk = |e: &Expr| find_reference(e, scope, names, full, depth + 1);
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) => None,
        Expr::Path(p) => (object_named_by(p, scope, names, false) == Some(full)).then_some(p.span),
        Expr::Call { args, .. } => args.iter().find_map(walk),
        Expr::Unary { operand, .. } => walk(operand),
        Expr::Binary { lhs, rhs, .. } => walk(lhs).or_else(|| walk(rhs)),
        Expr::List { items, .. } => items.iter().find_map(walk),
        Expr::Map { entries, .. } => entries.iter().find_map(|p| walk(&p.value)),
    }
}

// ---------------------------------------------------------------------------
// Stage 3: declaration tables
// ---------------------------------------------------------------------------

impl Resolver<'_> {
    fn build_tables(&mut self, stmts: &[Scoped]) -> Result<(), Diagnostic> {
        let (mut oscs, mut spaces, mut objects) = (0u32, 0u32, 0u32);
        for Scoped { scope, stmt } in stmts {
            let (name, span, decl) = match stmt {
                Stmt::Osc(o) => {
                    let d = Decl::Osc(OscId(oscs));
                    oscs += 1;
                    (o.name.as_literal().unwrap_or_default(), o.name.span, d)
                }
                Stmt::Space(s) => {
                    let d = Decl::Space(SpaceId(spaces));
                    spaces += 1;
                    (s.name.as_literal().unwrap_or_default(), s.name.span, d)
                }
                Stmt::Object(o) => {
                    let d = Decl::Object(ObjectId(objects));
                    objects += 1;
                    (o.name.as_literal().unwrap_or_default(), o.name.span, d)
                }
                _ => continue,
            };
            if matches!(decl, Decl::Object(_))
                && let Some(rail) = Rail::from_name(name)
            {
                return Err(Diagnostic::new(
                    span,
                    format!(
                        "`{rail}` is a reserved name: it is {}, which every machine has and a \
                         `wire` statement names bare (`wire {rail} -> keypad.row0`); call this \
                         object something else",
                        rail.describe()
                    ),
                ));
            }
            let full = format!("{scope}{name}");
            // One name cannot mean two things. A parameter and a declaration
            // sharing a name is the case §5 leaves open; it is refused here
            // rather than resolved by precedence at every use.
            if let Some(binding) = self.params.get(name) {
                return Err(Diagnostic::new(
                    span,
                    format!(
                        "`{name}` is ambiguous: it is declared both as a parameter and as {} \
                         `{full}`",
                        article(decl.what())
                    ),
                )
                .with_note(binding.span, "the parameter is declared here"));
            }
            if let Some(prev) = self.decls.get(&full).and_then(|i| self.decl_order.get(*i)) {
                return Err(Diagnostic::new(
                    span,
                    format!(
                        "`{full}` is declared twice, as {} and as {}",
                        prev.1.what(),
                        decl.what()
                    ),
                )
                .with_note(prev.2, "first declared here"));
            }
            self.decls.insert(full.clone(), self.decl_order.len());
            self.decl_order.push((full, decl, span));
        }
        Ok(())
    }

    /// The declaration `name` refers to from `scope`, innermost namespace
    /// first.
    fn lookup(&self, scope: &str, name: &str) -> Option<(String, Decl)> {
        for prefix in scopes(scope) {
            let full = format!("{prefix}{name}");
            if let Some(i) = self.decls.get(&full)
                && let Some((n, d, _)) = self.decl_order.get(*i)
            {
                return Some((n.clone(), *d));
            }
        }
        None
    }

    /// Where a declaration was written, for a note.
    fn decl_span(&self, name: &str) -> Option<Span> {
        self.decls
            .get(name)
            .and_then(|i| self.decl_order.get(*i))
            .map(|(_, _, s)| *s)
    }

    /// Names of a given kind, in declaration order, for "what was in scope".
    fn names_of(&self, want: fn(Decl) -> bool) -> Vec<&str> {
        self.decl_order
            .iter()
            .filter(|(_, d, _)| want(*d))
            .map(|(n, _, _)| n.as_str())
            .collect()
    }
}

/// The rail a wire endpoint names, when it is one bare word that names one.
///
/// Only the bare word: `gnd` is the rail, and a longer path is a pin of some
/// object, which [`Resolver::pin`] refuses with a hint when it starts with a
/// rail's name.
fn bare_rail(path: &Path) -> Option<Rail> {
    match path.segments.as_slice() {
        [only] => only.as_literal().and_then(Rail::from_name),
        _ => None,
    }
}

/// The namespaces a reference in `scope` searches, innermost first.
///
/// `"a.b."` searches `a.b.`, then `a.`, then the machine's own namespace.
fn scopes(scope: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = scope;
    while !rest.is_empty() {
        out.push(rest.to_owned());
        match rest.trim_end_matches('.').rfind('.') {
            Some(i) => rest = &rest[..=i],
            None => break,
        }
    }
    out.push(String::new());
    out
}

// ---------------------------------------------------------------------------
// Stage 4: values and links
// ---------------------------------------------------------------------------

impl Resolver<'_> {
    fn finish(
        &self,
        machine: &crate::machine::ast::MachineDecl,
        stmts: &[Scoped],
    ) -> Result<Resolved, Diagnostic> {
        let mut out = Resolved {
            name: machine.name.node.clone(),
            params: Props::new(),
            param_spans: PropSpans::new(),
            oscillators: Vec::new(),
            spaces: Vec::new(),
            objects: Vec::new(),
            maps: Vec::new(),
            wires: Vec::new(),
            ties: Vec::new(),
            name_span: machine.name.span,
            threading: None,
            threading_span: None,
            quantum: None,
            quantum_span: None,
            span: machine.span,
        };

        for name in &self.param_order {
            let Some(binding) = self.params.get(name) else {
                continue;
            };
            out.params
                .insert(name.clone(), self.value(&binding.expr, "")?);
            out.param_spans.insert(name.clone(), binding.span);
        }

        // Declarations first: a link may name an object declared later, and
        // §5's example does exactly that (`cart.irq` before any `cart`).
        for Scoped { scope, stmt } in stmts {
            match stmt {
                Stmt::Osc(o) => out.oscillators.push(self.oscillator(o, scope)?),
                Stmt::Space(s) => out.spaces.push(self.space_decl(s, scope)?),
                _ => {}
            }
        }
        for Scoped { scope, stmt } in stmts {
            if let Stmt::Object(o) = stmt {
                let object = self.object(o, scope)?;
                out.objects.push(object);
            }
        }
        for Scoped { scope, stmt } in stmts {
            match stmt {
                Stmt::Map(m) => out.maps.push(self.mapping(m, scope)?),
                Stmt::Wire(w) => match self.rail_source(w, scope)? {
                    Some(tie) => out.ties.push(tie),
                    None => out.wires.push(self.wire(w, scope)?),
                },
                Stmt::Threading(t) => self.threading(t, &mut out)?,
                Stmt::Quantum(q) => self.quantum(q, scope, &mut out)?,
                _ => {}
            }
        }

        self.check_clock_cycles(&out)?;
        Ok(out)
    }

    fn oscillator(&self, decl: &OscDecl, scope: &str) -> Result<Oscillator, Diagnostic> {
        let name = decl.name.as_literal().unwrap_or_default();
        let hz = decl.frequency_hz()?;
        if hz.numerator() <= 0 {
            return Err(Diagnostic::new(
                decl.freq.span(),
                "an oscillator's frequency must be greater than zero",
            ));
        }
        Ok(Oscillator {
            name: format!("{scope}{name}"),
            hz,
            name_span: decl.name.span,
            span: decl.span,
        })
    }

    fn space_decl(&self, decl: &SpaceDecl, scope: &str) -> Result<Space, Diagnostic> {
        let name = decl.name.as_literal().unwrap_or_default();
        let (props, prop_spans) = self.props(&decl.props, scope)?;
        Ok(Space {
            name: format!("{scope}{name}"),
            props,
            prop_spans,
            name_span: decl.name.span,
            span: decl.span,
        })
    }

    fn object(&self, decl: &ObjectDecl, scope: &str) -> Result<Object, Diagnostic> {
        let name = decl.name.as_literal().unwrap_or_default();
        let mut clock = None;
        let mut space = None;
        let mut rest = Vec::new();
        for p in &decl.props {
            match p.name.as_literal() {
                // `clock` and `space` belong to the machine, not the device.
                Some("clock") => clock = Some(self.clock(&p.value, scope)?),
                Some("space") => space = Some(self.space_link(&p.value, scope)?),
                _ => rest.push(p.clone()),
            }
        }
        let (props, prop_spans) = self.props(&rest, scope)?;
        Ok(Object {
            name: format!("{scope}{name}"),
            class: decl.class.node.clone(),
            clock,
            space,
            props,
            prop_spans,
            class_span: decl.class.span,
            name_span: decl.name.span,
            span: decl.span,
        })
    }

    fn mapping(&self, stmt: &MapStmt, scope: &str) -> Result<Mapping, Diagnostic> {
        let space_name = stmt.space.as_literal().unwrap_or_default();
        let space = match self.lookup(scope, space_name) {
            Some((_, Decl::Space(id))) => id,
            Some((full, other)) => {
                return Err(Diagnostic::new(
                    stmt.space.span,
                    format!(
                        "`{space_name}` is {} `{full}`, not an address space",
                        article(other.what())
                    ),
                )
                .with_note(
                    self.decl_span(&full).unwrap_or(stmt.space.span),
                    "declared here",
                ));
            }
            None => {
                let known = list(self.names_of(|d| matches!(d, Decl::Space(_))).into_iter());
                return Err(Diagnostic::new(
                    stmt.space.span,
                    format!("no address space named `{space_name}`; declared spaces are {known}"),
                ));
            }
        };
        let base = self
            .value(&stmt.base, scope)?
            .to_addr("map base")
            .map_err(|e| Diagnostic::new(stmt.base.span(), e.to_string()))?;
        let size = self
            .value(&stmt.size, scope)?
            .to_size("map size")
            .map_err(|e| Diagnostic::new(stmt.size.span(), e.to_string()))?;
        if size == 0 {
            return Err(Diagnostic::new(
                stmt.size.span(),
                "a mapping's size must be greater than zero",
            ));
        }
        if base.checked_add(size).is_none() {
            return Err(Diagnostic::new(
                stmt.base.span().join(stmt.size.span()),
                "this mapping runs past the end of a 64-bit address space",
            ));
        }
        let target = self.map_target(&stmt.target, scope, 0)?;
        let (mut props, prop_spans) = self.props(&stmt.props, scope)?;
        self.scope_bridge(&mut props, scope);
        Ok(Mapping {
            space,
            base,
            size,
            target,
            props,
            prop_spans,
            base_span: stmt.base.span(),
            size_span: stmt.size.span(),
            span: stmt.span,
        })
    }

    /// Qualify a mapping's `bridge` name in the scope the `map` was written
    /// in.
    ///
    /// `bridge = "apb"` inside a template names that instance's own `apb`,
    /// as a bare `clock = pclk` names its own `pclk`: the string is looked
    /// up innermost namespace first and replaced by the object's full name.
    /// A bare `bridge = apb` is a link the value stage has already qualified,
    /// and is turned into the string the realizer reads. A name that matches
    /// no object is left as written, for the realizer to refuse with the
    /// list of what there is.
    fn scope_bridge(&self, props: &mut Props, scope: &str) {
        let full = match props.get("bridge") {
            Some(Value::Str(name)) => match self.lookup(scope, name) {
                Some((full, Decl::Object(_))) => full,
                _ => return,
            },
            Some(Value::Link(link)) => link.as_str().to_owned(),
            _ => return,
        };
        props.insert("bridge", Value::Str(full));
    }

    fn map_target(&self, expr: &Expr, scope: &str, depth: u32) -> Result<MapTarget, Diagnostic> {
        if depth > 8 {
            return Err(Diagnostic::new(
                expr.span(),
                "a `map` target nests more than 8 levels deep",
            ));
        }
        match expr {
            Expr::Path(p) => {
                let (object, region) = self.object_path(p, scope, false)?;
                Ok(MapTarget::Region {
                    object,
                    region,
                    span: p.span,
                })
            }
            Expr::Call { callee, args, span } => {
                let name = callee.as_literal().unwrap_or_default();
                match name.as_str() {
                    "mirror" => {
                        let [inner] = args.as_slice() else {
                            return Err(Diagnostic::new(
                                *span,
                                "`mirror` takes exactly one argument: `mirror(wram)`",
                            ));
                        };
                        Ok(MapTarget::Mirror {
                            inner: Box::new(self.map_target(inner, scope, depth + 1)?),
                            span: *span,
                        })
                    }
                    "alias" => {
                        let (inner, offset) = match args.as_slice() {
                            [inner] => (inner, 0),
                            [inner, off] => {
                                let value = self.value(off, scope)?;
                                let off = value
                                    .to_addr("alias offset")
                                    .map_err(|e| Diagnostic::new(off.span(), e.to_string()))?;
                                (inner, off)
                            }
                            _ => {
                                return Err(Diagnostic::new(
                                    *span,
                                    "`alias` takes a target and an optional offset: \
                                     `alias(rom, 0x4000)`",
                                ));
                            }
                        };
                        Ok(MapTarget::Alias {
                            inner: Box::new(self.map_target(inner, scope, depth + 1)?),
                            offset,
                            span: *span,
                        })
                    }
                    "split" => {
                        let [reads, writes] = args.as_slice() else {
                            return Err(Diagnostic::new(
                                *span,
                                "`split` takes the read side and the write side: \
                                 `split(ports.port2, apu.frame)`",
                            ));
                        };
                        Ok(MapTarget::Split {
                            reads: Box::new(self.map_target(reads, scope, depth + 1)?),
                            writes: Box::new(self.map_target(writes, scope, depth + 1)?),
                            span: *span,
                        })
                    }
                    other => Err(Diagnostic::new(
                        callee.span,
                        format!(
                            "no map function named `{other}`; the map functions are `mirror`, \
                             `alias` and `split`"
                        ),
                    )),
                }
            }
            other => Err(Diagnostic::new(
                other.span(),
                "a `map` target must name an object, a region, or \
                 `mirror(…)`/`alias(…)`/`split(…)`",
            )),
        }
    }

    /// A `wire` statement that starts at a supply rail, as a [`Tie`]; `None`
    /// for one that starts at a pin.
    ///
    /// Also where a rail written as a *destination* is refused: nothing on a
    /// board drives ground, and a wire into it would be a short the machine
    /// file had asked for.
    fn rail_source(&self, stmt: &WireStmt, scope: &str) -> Result<Option<Tie>, Diagnostic> {
        if let Some(rail) = bare_rail(&stmt.to) {
            let hint = match bare_rail(&stmt.from) {
                Some(_) => String::from("two rails wired together are a short"),
                None => format!(
                    "to tie a pin to it, write the rail as the source: `wire {rail} -> {}`",
                    stmt.from.as_literal().unwrap_or_default()
                ),
            };
            return Err(Diagnostic::new(
                stmt.to.span,
                format!(
                    "`{rail}` is {}: it drives every net it is wired to and nothing drives it, \
                     so it cannot be a wire's destination; {hint}",
                    rail.describe()
                ),
            ));
        }
        let Some(rail) = bare_rail(&stmt.from) else {
            return Ok(None);
        };
        let (props, prop_spans) = self.props(&stmt.props, scope)?;
        Ok(Some(Tie {
            rail,
            rail_span: stmt.from.span,
            to: self.pin(&stmt.to, scope)?,
            props,
            prop_spans,
            span: stmt.span,
        }))
    }

    fn wire(&self, stmt: &WireStmt, scope: &str) -> Result<Wire, Diagnostic> {
        let (props, prop_spans) = self.props(&stmt.props, scope)?;
        Ok(Wire {
            from: self.pin(&stmt.from, scope)?,
            to: self.pin(&stmt.to, scope)?,
            props,
            prop_spans,
            span: stmt.span,
        })
    }

    /// Resolve one `threading` statement into [`Resolved::threading`].
    ///
    /// Two statements that agree are allowed, because a template or a `for`
    /// body can legitimately produce the same declaration twice; two that
    /// disagree are refused, because there is no defensible way to pick. The
    /// diagnostic points at the second one and names both words, which is the
    /// one thing the reader needs.
    ///
    /// `accel` is not a word a board may say. It is not a way of running a
    /// board, it is a statement that the *host* is executing the guest, and
    /// `--accel <backend>` is what selects it — a machine file that asked for
    /// it would slave an interpreted board's clocks to the wall and call that
    /// acceleration (see `rsemu run --threading`).
    fn threading(&self, stmt: &ThreadingStmt, out: &mut Resolved) -> Result<(), Diagnostic> {
        let mode = match stmt.mode.node.as_str() {
            "deterministic" => ThreadingMode::Deterministic,
            "parallel" => ThreadingMode::Parallel,
            "accel" => {
                return Err(Diagnostic::new(
                    stmt.mode.span,
                    "`threading accel` is not a property of a board: it says the host's own \
                     silicon is executing the guest, which `rsemu run … --accel <backend>` \
                     selects. A board can only say whether its processors are concurrent",
                ));
            }
            other => {
                return Err(Diagnostic::new(
                    stmt.mode.span,
                    format!(
                        "`threading {other}` is not a mode; expected `deterministic` or \
                         `parallel`"
                    ),
                ));
            }
        };
        match out.threading {
            Some(first) if first != mode => Err(Diagnostic::new(
                stmt.mode.span,
                format!(
                    "this machine already declared `threading {first}`, and `threading {mode}` \
                     here contradicts it"
                ),
            )),
            _ => {
                out.threading = Some(mode);
                out.threading_span = Some(stmt.span);
                Ok(())
            }
        }
    }

    /// `quantum = 20us`: a positive duration, said once — or said again
    /// with the same value, as `threading` may be.
    fn quantum(
        &self,
        stmt: &QuantumStmt,
        scope: &str,
        out: &mut Resolved,
    ) -> Result<(), Diagnostic> {
        let nanos = match self.value(&stmt.value, scope)? {
            Value::Duration(d) => d.as_nanos(),
            _ => {
                return Err(Diagnostic::new(
                    stmt.value.span(),
                    "a quantum is a duration, written with its unit: `quantum = 20us`",
                ));
            }
        };
        if nanos == 0 {
            return Err(Diagnostic::new(
                stmt.value.span(),
                "a quantum of zero would never end a round; it must be longer than that",
            ));
        }
        let quantum = GlobalTime::from_nanos(nanos);
        match out.quantum {
            Some(first) if first != quantum => Err(Diagnostic::new(
                stmt.value.span(),
                format!(
                    "this machine already declared `quantum = {}ns`, and `quantum = {nanos}ns` \
                     here contradicts it",
                    first.as_nanos_nearest()
                ),
            )),
            _ => {
                out.quantum = Some(quantum);
                out.quantum_span = Some(stmt.span);
                Ok(())
            }
        }
    }

    fn pin(&self, path: &Path, scope: &str) -> Result<Pin, Diagnostic> {
        // A rail with a pin after it — `gnd.out` — would otherwise get "no
        // object named `gnd`", which says nothing about what to write.
        if let Some(rail) = path
            .segments
            .first()
            .and_then(Name::as_literal)
            .and_then(Rail::from_name)
        {
            return Err(Diagnostic::new(
                path.span,
                format!(
                    "`{rail}` is {} and has no pins; write it bare, as in `wire {rail} -> \
                     keypad.row0`",
                    rail.describe()
                ),
            ));
        }
        if path.segments.len() < 2 {
            return Err(Diagnostic::new(
                path.span,
                "a wire endpoint must name a pin, as in `cpu.nmi`",
            ));
        }
        let (object, port) = self.object_path(path, scope, true)?;
        let Some(port) = port else {
            return Err(Diagnostic::new(
                path.span,
                "a wire endpoint must name a pin, as in `cpu.nmi`",
            ));
        };
        Ok(Pin {
            object,
            port,
            span: path.span,
        })
    }

    /// Split a dotted path into the object it names and whatever follows.
    ///
    /// Tries the innermost namespace first and, within one namespace, the
    /// longest object name first — so `core0.plic.in0` finds `core0.plic` in
    /// preference to a top-level `core0`.
    fn object_path(
        &self,
        path: &Path,
        scope: &str,
        want_port: bool,
    ) -> Result<(ObjectId, Option<String>), Diagnostic> {
        let mut segments = Vec::with_capacity(path.segments.len());
        for seg in &path.segments {
            match seg.as_literal() {
                Some(text) => segments.push(text),
                None => {
                    return Err(Diagnostic::new(seg.span, "this name was never substituted"));
                }
            }
        }
        let limit = if want_port {
            segments.len().saturating_sub(1)
        } else {
            segments.len()
        };
        for prefix in scopes(scope) {
            for take in (1..=limit).rev() {
                let candidate = format!("{prefix}{}", segments[..take].join("."));
                match self
                    .decls
                    .get(&candidate)
                    .and_then(|i| self.decl_order.get(*i))
                {
                    Some((full, Decl::Object(id), _)) => {
                        let rest = segments[take..].join(".");
                        let _ = full;
                        return Ok((*id, if rest.is_empty() { None } else { Some(rest) }));
                    }
                    Some((full, other, span)) if take == segments.len() => {
                        return Err(Diagnostic::new(
                            path.span,
                            format!(
                                "`{}` is {} `{full}`, not an object",
                                segments.join("."),
                                article(other.what())
                            ),
                        )
                        .with_note(*span, "declared here"));
                    }
                    _ => {}
                }
            }
        }
        let known = list(self.names_of(|d| matches!(d, Decl::Object(_))).into_iter());
        Err(Diagnostic::new(
            path.span,
            format!(
                "no object named `{}`; objects in scope are {known}",
                segments[..limit.max(1).min(segments.len())].join(".")
            ),
        ))
    }

    /// `space = cpubus`: a link that must land on an address space.
    fn space_link(&self, expr: &Expr, scope: &str) -> Result<SpaceId, Diagnostic> {
        let Expr::Path(p) = expr else {
            return Err(Diagnostic::new(
                expr.span(),
                "`space` must name a declared address space",
            ));
        };
        let name = p.as_literal().unwrap_or_default();
        match self.lookup(scope, &name) {
            Some((_, Decl::Space(id))) => Ok(id),
            Some((full, other)) => Err(Diagnostic::new(
                p.span,
                format!(
                    "`{name}` is {} `{full}`, not an address space",
                    article(other.what())
                ),
            )
            .with_note(self.decl_span(&full).unwrap_or(p.span), "declared here")),
            None => {
                let known = list(self.names_of(|d| matches!(d, Decl::Space(_))).into_iter());
                Err(Diagnostic::new(
                    p.span,
                    format!("no address space named `{name}`; declared spaces are {known}"),
                ))
            }
        }
    }

    /// `clock = master / 12`: one oscillator or domain, exactly scaled.
    fn clock(&self, expr: &Expr, scope: &str) -> Result<Clock, Diagnostic> {
        let (parent, ratio) = self.clock_parts(expr, scope)?;
        let Some(parent) = parent else {
            return Err(Diagnostic::new(
                expr.span(),
                "a `clock` must be derived from a declared oscillator, as in `master / 12`; a \
                 bare frequency needs an `osc` declaration of its own",
            ));
        };
        let num = ratio.numerator();
        let den = ratio.denominator();
        if num <= 0 {
            return Err(Diagnostic::new(
                expr.span(),
                "a clock scale must be greater than zero",
            ));
        }
        let (Ok(mul), Ok(div)) = (u64::try_from(num), u64::try_from(den)) else {
            return Err(Diagnostic::new(
                expr.span(),
                "this clock ratio does not fit in 64 bits",
            ));
        };
        Ok(Clock {
            parent,
            mul,
            div,
            span: expr.span(),
        })
    }

    /// The (parent, scale) pair of a clock expression. `None` parent means the
    /// expression is a pure number so far.
    fn clock_parts(
        &self,
        expr: &Expr,
        scope: &str,
    ) -> Result<(Option<ClockParent>, Rational), Diagnostic> {
        match expr {
            Expr::Path(p) => {
                // `cpu.clock` reads better than `cpu` when the intent is "the
                // same domain as the CPU", so both are accepted.
                let mut segments: Vec<&str> = Vec::new();
                for seg in &p.segments {
                    segments.push(seg.as_literal().unwrap_or_default());
                }
                if segments.last() == Some(&"clock") && segments.len() > 1 {
                    segments.pop();
                }
                let name = segments.join(".");
                match self.lookup(scope, &name) {
                    Some((_, Decl::Osc(id))) => {
                        Ok((Some(ClockParent::Osc(id)), Rational::from_int(1)))
                    }
                    Some((_, Decl::Object(id))) => {
                        Ok((Some(ClockParent::Object(id)), Rational::from_int(1)))
                    }
                    Some((full, Decl::Space(_))) => Err(Diagnostic::new(
                        p.span,
                        format!("`{full}` is an address space, not a clock"),
                    )),
                    None => {
                        let known = list(
                            self.names_of(|d| matches!(d, Decl::Osc(_) | Decl::Object(_)))
                                .into_iter(),
                        );
                        Err(Diagnostic::new(
                            p.span,
                            format!("no oscillator or object named `{name}`; in scope are {known}"),
                        ))
                    }
                }
            }
            Expr::Num(_) | Expr::Unary { .. } => Ok((None, expr.eval_rational()?)),
            Expr::Binary { op, lhs, rhs, span } => {
                let (lp, lr) = self.clock_parts(lhs, scope)?;
                let (rp, rr) = self.clock_parts(rhs, scope)?;
                if lp.is_some() && rp.is_some() {
                    return Err(Diagnostic::new(
                        *span,
                        "a clock may reference only one oscillator or domain",
                    ));
                }
                let parent = lp.or(rp);
                let scale = match op {
                    BinOp::Mul => lr.checked_mul(rr),
                    BinOp::Div => {
                        if rr == Rational::ZERO {
                            return Err(Diagnostic::new(rhs.span(), "division by zero"));
                        }
                        if rp.is_some() {
                            return Err(Diagnostic::new(
                                *span,
                                "a clock cannot be divided *by* another domain; write \
                                 `parent / 12`",
                            ));
                        }
                        lr.checked_div(rr)
                    }
                    // `master + 1` has no meaning: a domain is a ratio of its
                    // parent, not an offset from it.
                    BinOp::Add | BinOp::Sub | BinOp::Rem if parent.is_none() => {
                        return Ok((None, expr.eval_rational()?));
                    }
                    other => {
                        return Err(Diagnostic::new(
                            *span,
                            format!(
                                "`{}` cannot be applied to a clock; a domain is its parent \
                                 multiplied and divided by whole numbers",
                                other.as_str()
                            ),
                        ));
                    }
                };
                match scale {
                    Some(scale) => Ok((parent, scale)),
                    None => Err(Diagnostic::new(*span, "this clock ratio is out of range")),
                }
            }
            other => Err(Diagnostic::new(
                other.span(),
                "a `clock` must be a declared oscillator or domain, optionally scaled",
            )),
        }
    }

    /// The oscillator forest must be a forest (`ROADMAP.md` §4.2).
    fn check_clock_cycles(&self, out: &Resolved) -> Result<(), Diagnostic> {
        // 0 = unvisited, 1 = on the stack, 2 = done.
        let mut state = alloc::vec![0u8; out.objects.len()];
        for start in 0..out.objects.len() {
            if state[start] != 0 {
                continue;
            }
            let mut path: Vec<usize> = Vec::new();
            let mut at = start;
            // Every index below is bounds-checked: a resolved id always points
            // at an object, but a diagnostic pass must never be the thing that
            // panics.
            while let (Some(&mark), Some(object)) = (state.get(at), out.objects.get(at)) {
                if mark == 1 {
                    let from = path.iter().position(|i| *i == at).unwrap_or(0);
                    let mut names = String::new();
                    for i in path.iter().skip(from) {
                        names.push_str(&format!(
                            "`{}` → ",
                            out.objects.get(*i).map_or("?", |o| o.name.as_str())
                        ));
                    }
                    names.push_str(&format!("`{}`", object.name));
                    let head = path.get(from).and_then(|i| out.objects.get(*i));
                    let span = head.map_or(object.span, |o| o.clock.map_or(o.span, |c| c.span));
                    return Err(Diagnostic::new(
                        span,
                        format!("clock cycle: {names}; every domain must descend from an `osc`"),
                    ));
                }
                if mark == 2 {
                    break;
                }
                state[at] = 1;
                path.push(at);
                match object.clock.map(|c| c.parent) {
                    Some(ClockParent::Object(ObjectId(next))) => at = next as usize,
                    _ => break,
                }
            }
            for i in path {
                state[i] = 2;
            }
        }
        Ok(())
    }

    /// Evaluate a property block.
    fn props(&self, props: &[Property], scope: &str) -> Result<(Props, PropSpans), Diagnostic> {
        let mut out = Props::new();
        let mut spans = PropSpans::new();
        for p in props {
            let name = p.name.as_literal().unwrap_or_default().to_owned();
            if let Some(prev) = spans.get(&name) {
                return Err(Diagnostic::new(
                    p.name.span,
                    format!("property `{name}` is set twice"),
                )
                .with_note(prev, "first set here"));
            }
            out.insert(name.clone(), self.value(&p.value, scope)?);
            spans.insert(name, p.name.span);
        }
        Ok((out, spans))
    }

    /// Evaluate one expression to a [`Value`].
    fn value(&self, expr: &Expr, scope: &str) -> Result<Value, Diagnostic> {
        match expr {
            Expr::Num(n) => num_value(n),
            Expr::Str(s) => Ok(Value::Str(s.node.clone())),
            Expr::Bool(b) => Ok(Value::Bool(b.node)),
            Expr::Path(p) => self.path_value(p, scope),
            Expr::List { items, span } => {
                let mut out = Vec::with_capacity(items.len());
                for i in items {
                    out.push(self.value(i, scope)?);
                }
                let _ = span;
                Ok(Value::List(out))
            }
            Expr::Map { entries, .. } => Ok(Value::Map(self.props(entries, scope)?.0)),
            Expr::Unary {
                op: UnOp::Neg,
                operand,
                span,
            } => {
                let v = self.value(operand, scope)?;
                arith(BinOp::Sub, &Value::Int(0), &v, *span)
            }
            Expr::Binary { op, lhs, rhs, span } => {
                let a = self.value(lhs, scope)?;
                let b = self.value(rhs, scope)?;
                arith(*op, &a, &b, *span)
            }
            Expr::Call { callee, span, .. } => Err(Diagnostic::new(
                *span,
                format!(
                    "`{}(…)` is only meaningful as a `map` target",
                    callee.as_literal().unwrap_or_default()
                ),
            )),
        }
    }

    /// The bare-identifier rule: a declared name is a link, anything else is a
    /// string, and a name that is both a parameter and a declaration is an
    /// error rather than a guess.
    fn path_value(&self, path: &Path, scope: &str) -> Result<Value, Diagnostic> {
        let Some(text) = path.as_literal() else {
            return Err(Diagnostic::new(
                path.span,
                "this name was never substituted",
            ));
        };
        if path.segments.len() == 1 {
            // Bindings never reach here: substitution replaced them, and a
            // name that is both a binding and a declaration was rejected when
            // the tables were built.
            return match self.lookup(scope, &text) {
                Some((full, _)) => link(&full, path.span),
                // Not a declaration and not a binding: an enumeration keyword
                // such as `open-bus`, whose spelling the validator checks
                // against the property's own list.
                None => Ok(Value::Str(text)),
            };
        }
        // A dotted name is always a link; no binding can be dotted.
        let (object, rest) = self.object_path(path, scope, false)?;
        let name = self
            .decl_order
            .iter()
            .find(|(_, d, _)| *d == Decl::Object(object))
            .map(|(n, _, _)| n.clone())
            .unwrap_or(text);
        match rest {
            Some(rest) => link(&format!("{name}.{rest}"), path.span),
            None => link(&name, path.span),
        }
    }
}

/// Wrap a resolved name as a [`Value::Link`].
fn link(name: &str, span: Span) -> Result<Value, Diagnostic> {
    Link::new(name)
        .map(Value::Link)
        .map_err(|e| Diagnostic::new(span, e.to_string()))
}

/// `an oscillator` / `a space`, for a sentence.
fn article(what: &str) -> String {
    let first = what.chars().next().unwrap_or('x');
    if matches!(first, 'a' | 'e' | 'i' | 'o' | 'u') {
        format!("an {what}")
    } else {
        format!("a {what}")
    }
}

/// A literal name, or a diagnostic — used where a substitution makes no sense.
fn literal_name(name: &Name, what: &str) -> Result<String, Diagnostic> {
    match name.as_literal() {
        Some(text) => Ok(text.to_owned()),
        None => Err(Diagnostic::new(
            name.span,
            format!("{what} cannot contain a `$` substitution"),
        )),
    }
}

/// `` `a`, `b`, `c` `` — the candidate list every "what was in scope" message
/// ends with.
fn list<'i>(names: impl Iterator<Item = &'i str>) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for name in names {
        if count == 8 {
            out.push_str(", …");
            break;
        }
        if count != 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("`{name}`"));
        count += 1;
    }
    if count == 0 {
        out.push_str("none");
    }
    out
}

/// A literal integer expression, for a loop variable's binding.
fn int_expr(value: i64, span: Span) -> Expr {
    if value < 0 {
        return Expr::Unary {
            op: UnOp::Neg,
            operand: Box::new(int_expr(value.saturating_neg(), span)),
            span,
        };
    }
    let digits = value.unsigned_abs();
    Expr::Num(Spanned::new(
        NumLit {
            value: digits,
            digits,
            radix: Radix::Dec,
            unit: NumUnit::None,
        },
        span,
    ))
}

/// A literal expression for a [`Value`], for a command-line override.
///
/// Scalars only: `-p` carries text, and a list or a map is not something a
/// shell word can honestly be.
fn value_expr(value: &Value, span: Span) -> Option<Expr> {
    let lit = |value: u64, unit: NumUnit| {
        Some(Expr::Num(Spanned::new(
            NumLit {
                value,
                digits: value,
                radix: Radix::Dec,
                unit,
            },
            span,
        )))
    };
    match value {
        Value::Bool(b) => Some(Expr::Bool(Spanned::new(*b, span))),
        Value::Str(s) => Some(Expr::Str(Spanned::new(s.clone(), span))),
        Value::Uint(u) => lit(*u, NumUnit::None),
        Value::Addr(a) => lit(*a, NumUnit::None),
        Value::Size(n) => lit(*n, NumUnit::Size(crate::machine::lexer::SizeUnit::Byte)),
        Value::Int(i) if *i >= 0 => lit(i.unsigned_abs(), NumUnit::None),
        Value::Int(i) => Some(Expr::Unary {
            op: UnOp::Neg,
            operand: Box::new(lit(i.unsigned_abs(), NumUnit::None)?),
            span,
        }),
        // A duration is stored in picoseconds and written in nanoseconds, so
        // anything finer than a nanosecond cannot round-trip through the DSL.
        Value::Duration(d) => {
            let picos = d.as_picos();
            if picos % 1_000 != 0 {
                return None;
            }
            lit(
                picos / 1_000,
                NumUnit::Duration(crate::machine::lexer::DurationUnit::Nanos),
            )
        }
        // Media is bound at realize time and has no literal form at all, so
        // it can never come back out as one.
        Value::List(_) | Value::Map(_) | Value::Link(_) | Value::Media(_) => None,
    }
}

/// A numeric literal's value, kinded by the suffix the user wrote.
///
/// A hexadecimal number with no suffix is an address: that is what `0x2000`
/// means in every machine file ever written, and it is the distinction
/// `rsemu describe` prints back (§4.4).
fn num_value(lit: &Spanned<NumLit>) -> Result<Value, Diagnostic> {
    Ok(match lit.node.unit {
        NumUnit::Size(_) => Value::Size(lit.node.value),
        NumUnit::Duration(_) => Value::Duration(
            Duration::from_nanos(lit.node.value)
                .ok_or_else(|| Diagnostic::new(lit.span, "this duration is out of range"))?,
        ),
        NumUnit::None if lit.node.radix == Radix::Hex => Value::Addr(lit.node.value),
        NumUnit::None => Value::Uint(lit.node.value),
    })
}

/// Arithmetic over [`Value`]s, keeping the most specific kind.
///
/// `4M / 2` is a size, `0x1000 + 0x20` is an address, and `2 + 3` is a plain
/// number. Mixing a duration with a size is refused rather than silently
/// producing one of them.
fn arith(op: BinOp, a: &Value, b: &Value, span: Span) -> Result<Value, Diagnostic> {
    let (Some(x), Some(y)) = (numeric(a), numeric(b)) else {
        return Err(Diagnostic::new(
            span,
            format!(
                "`{}` needs numbers on both sides, but found {} and {}",
                op.as_str(),
                a.kind(),
                b.kind()
            ),
        ));
    };
    let (l, r) = (kind_rank(a).unwrap_or(0), kind_rank(b).unwrap_or(0));
    // A size added to an address is ordinary address arithmetic; a duration
    // added to either is a category error, and silently picking one of the two
    // units is exactly the kind of guess §5's error messages exist to avoid.
    if (l == 3) != (r == 3) && l.min(r) > 0 {
        return Err(Diagnostic::new(
            span,
            format!(
                "`{}` cannot combine {} and {}",
                op.as_str(),
                a.kind(),
                b.kind()
            ),
        ));
    }
    let kind = l.max(r);
    let out = match op {
        BinOp::Add => x.checked_add(y),
        BinOp::Sub => x.checked_sub(y),
        BinOp::Mul => x.checked_mul(y),
        BinOp::Div => {
            if y == 0 {
                return Err(Diagnostic::new(span, "division by zero"));
            }
            x.checked_div(y)
        }
        BinOp::Rem => {
            if y == 0 {
                return Err(Diagnostic::new(span, "division by zero"));
            }
            x.checked_rem(y)
        }
    };
    let Some(out) = out else {
        return Err(Diagnostic::new(span, "this value is out of range"));
    };
    match kind {
        0 if out < 0 => i64::try_from(out)
            .map(Value::Int)
            .map_err(|_| Diagnostic::new(span, "this value is out of range")),
        0 => u64::try_from(out)
            .map(Value::Uint)
            .map_err(|_| Diagnostic::new(span, "this value is out of range")),
        rank => {
            let Ok(n) = u64::try_from(out) else {
                return Err(Diagnostic::new(
                    span,
                    format!("a {} cannot be negative or out of range", a.kind()),
                ));
            };
            Ok(match rank {
                1 => Value::Addr(n),
                2 => Value::Size(n),
                _ => Value::Duration(
                    Duration::from_nanos(n)
                        .ok_or_else(|| Diagnostic::new(span, "this duration is out of range"))?,
                ),
            })
        }
    }
}

/// A value as an integer for arithmetic; durations count in nanoseconds so the
/// result can be written back as one.
fn numeric(v: &Value) -> Option<i128> {
    match v {
        Value::Int(i) => Some(i128::from(*i)),
        Value::Uint(u) | Value::Size(u) | Value::Addr(u) => Some(i128::from(*u)),
        Value::Duration(d) => Some(i128::from(d.as_nanos())),
        _ => None,
    }
}

/// How specific a numeric kind is: a plain number yields to an address, which
/// yields to a size, which yields to a duration.
fn kind_rank(v: &Value) -> Option<u8> {
    Some(match v {
        Value::Int(_) | Value::Uint(_) => 0,
        Value::Addr(_) => 1,
        Value::Size(_) => 2,
        Value::Duration(_) => 3,
        _ => return None,
    })
}

#[cfg(test)]
mod tests;
