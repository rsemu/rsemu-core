//! The machine description language (`ROADMAP.md` §5).
//!
//! A `.machine` file is how a person describes a machine to rsemu: oscillators,
//! address spaces, devices, the memory map and the wires between them. It is
//! the framework's user interface, and §5 is blunt about why that matters —
//! most people meet rsemu through a syntax error.
//!
//! # What is here
//!
//! The whole front end, and the layer that turns its output into a machine:
//!
//! ```text
//! lex → parse (spans preserved) → resolve → validate → realize → run
//! ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//!                          all of it, ending in [`build`]
//! ```
//!
//! | Module | Role |
//! | --- | --- |
//! | [`builtin`] | what the language ships with: `ram`, `rom`, `clock`, and the `gnd`/`vcc` rails |
//! | [`Catalog`] | what this build can emulate: classes, bindings, machines |
//! | [`compose`] | [`Catalog`], the same answer assembled family by family |
//! | [`span`] | byte-offset spans, and mapping them to `file:line:col` |
//! | [`diag`] | one precise error, rendered with the line and a caret |
//! | [`lexer`] | hand-written tokenizer, no generator and no regex |
//! | [`ast`] | the syntax tree, with a span on every node |
//! | [`parser`] | recursive descent, depth-guarded |
//! | [`rational`] | exact frequencies, because 236250000/11 Hz is not an integer |
//! | [`sources`] | several files in one span space, and the `include` seam |
//! | [`resolver`] | params, includes, templates, loops, links, cycles |
//! | [`mod@validate`] | classes, properties, pins, address ranges, wire cycles |
//! | [`mod@realize`] | construct, map, wire, bind, reset, sweep |
//! | [`mod@machine`] | the assembled [`Machine`], its snapshot and its run loop |
//!
//! # What is not here, and where it plugs in
//!
//! * **The device registry as a validator input.** [`validate()`] takes a
//!   [`ClassTable`] rather than reaching for `core::registry`, and [`build`]
//!   passes whatever the caller put in
//!   [`BuildOptions::classes`]. It cannot derive one: `DeviceClass` declares a
//!   class's *properties* but not its pins or its mappable regions, so a table
//!   built from the registry would reject every `map x = dev.regs` as naming a
//!   region the class does not have.
//! * **The JSON projection** (`rsemu convert`, §2) uses these AST spans
//!   in the frontend crate's `rsemu::machine::projection` module.
//! * **File loading.** This module is `no_std` and never touches a
//!   filesystem. An `include` goes through
//!   [`sources::IncludeLoader`], so the caller owns the search
//!   path and the sandbox.
//!
//! # Example
//!
//! ```
//! use rsemu_core::machine::resolver::ResolveOptions;
//! use rsemu_core::machine::resolve_file;
//!
//! let text = r#"
//! machine "nes" {
//!   param region = "ntsc"
//!   osc master = 236250000/11 Hz     # not an integer number of hertz
//!   space cpubus { width = 16, unassigned = open-bus }
//!   object cpu "mos6502" { clock = master / 12, space = cpubus }
//!   object ppu "nes.ppu" { clock = master / 4 }
//!   wire ppu.nmi -> cpu.nmi
//! }
//! "#;
//! let machine = resolve_file("nes.machine", text, &ResolveOptions::new())?;
//!
//! // The crystal stays rational; the ratios are exact integers (§4.2).
//! assert_eq!(machine.oscillators[0].hz.denominator(), 11);
//! let cpu = machine.objects[0].clock.expect("a clock");
//! let ppu = machine.objects[1].clock.expect("a clock");
//! assert_eq!((cpu.div, ppu.div), (12, 4));
//! assert_eq!(machine.wires[0].to.port, "nmi");
//! # Ok::<(), rsemu_core::Error>(())
//! ```

pub mod ast;
pub mod builtin;
pub mod combinator;
pub mod compose;
pub mod diag;
pub mod lexer;
// `machine::machine` reads oddly, but the type it holds is `Machine` and the
// module is where a reader looks for it.
#[allow(clippy::module_inception)]
pub mod machine;
pub mod parser;
pub mod rational;
pub mod realize;
pub mod resolver;
pub mod sources;
pub mod span;
pub mod timeline;
pub mod validate;

#[cfg(test)]
mod tests;

pub use crate::machine::ast::SourceUnit;
pub use crate::machine::compose::{BuiltinImage, Catalog, CatalogEntry, GeneratedFirmware};
pub use crate::machine::diag::Diagnostic;
pub use crate::machine::machine::{AccessStop, Machine};
pub use crate::machine::parser::parse;
pub use crate::machine::rational::Rational;
pub use crate::machine::realize::{
    BindCtx, Bindings, Instance, MediaTable, Peer, RealizeOptions, SinkPin, media_slots,
    optional_media_slots, realize, realize_with,
};
pub use crate::machine::resolver::{ResolveOptions, Resolved, resolve};
pub use crate::machine::sources::{IncludeLoader, Includes, SourceMap};
pub use crate::machine::span::{SourceFile, Span, Spanned};
pub use crate::machine::timeline::{DEFAULT_CADENCE, Timeline};
pub use crate::machine::validate::{ClassTable, ValidateOptions, validate};

/// Parse a machine description, reporting failures as [`Error::Config`].
///
/// The convenience entry point for everything above the front end: the error
/// carries `file:line:col` in `at` and the message plus a caret in `message`,
/// so a CLI can print it with `eprintln!("{err}")` and be done
/// (`ROADMAP.md` §5: errors carry file:line:col and a caret, always).
///
/// Use [`parse`] directly when the caller wants the [`Diagnostic`] itself — to
/// render it differently, or to attach it to a larger report.
///
/// [`Error::Config`]: crate::Error::Config
pub fn parse_file(name: &str, text: &str) -> crate::Result<SourceUnit> {
    let src = SourceFile::new(name, text);
    parse(&src).map_err(|d| d.to_error(&src))
}

/// Parse and resolve a self-contained machine description.
///
/// The whole pipeline short of validation, for a description that needs no
/// search path — the common case for a test, a fixture or an embedded string.
/// Every `include` is refused; a description that includes others wants
/// [`resolve_file_with`] and a loader, such as the [`Includes`] a
/// [`BuildOptions`] carries. One that should be checked against a device
/// registry wants [`SourceMap`] plus [`resolve`] and [`validate()`] directly,
/// so that diagnostics can name whichever file they point into.
///
/// # Errors
///
/// [`Error::Config`] for a syntax error, an unresolved name or an `include`.
///
/// [`Error::Config`]: crate::Error::Config
pub fn resolve_file(name: &str, text: &str, options: &ResolveOptions) -> crate::Result<Resolved> {
    resolve_file_with(name, text, &mut sources::NoIncludes, options)
}

/// [`resolve_file`], with `loader` answering the description's `include`s.
///
/// `&options.includes` of the [`BuildOptions`] the machine will be built with
/// is the loader that resolves a description exactly as [`build`] will.
///
/// # Errors
///
/// As [`resolve_file`], plus whatever the loader refuses.
pub fn resolve_file_with(
    name: &str,
    text: &str,
    loader: &mut dyn IncludeLoader,
    options: &ResolveOptions,
) -> crate::Result<Resolved> {
    Ok(MachinePlan::resolve_with(name, text, loader, options)?.resolved)
}

/// Everything the pipeline needs beyond the source text and the registry.
///
/// A struct rather than eight arguments, and owned rather than borrowed, so a
/// caller can build one once and reuse it for every machine it loads.
#[derive(Debug, Default)]
pub struct BuildOptions {
    /// Parameter overrides and expansion limits.
    pub resolve: ResolveOptions,
    /// What the validator insists on beyond its always-on checks.
    pub validate: ValidateOptions,
    /// Scheduler configuration.
    pub realize: realize::RealizeOptions,
    /// Class descriptions for the validator. Empty skips the class-specific
    /// checks; see the module docs for why the registry cannot supply this.
    pub classes: ClassTable,
    /// The classes that take part in the memory map and the wire graph.
    pub bindings: Bindings,
    /// The descriptions an `include` may name. Empty refuses every
    /// `include`; `catalog::build_options()` fills it with the descriptions
    /// and chip templates the build ships.
    pub includes: Includes,
    /// The snapshot upgrade steps a machine built with these options runs on
    /// [`Machine::load`]. Empty means a snapshot loads only if every chunk is
    /// already at its class's current version; `catalog::build_options()`
    /// fills it with every step the build's classes register.
    pub migrations: alloc::sync::Arc<crate::state::Migrations>,
}

impl BuildOptions {
    /// Defaults: no parameter overrides, no class table, no bindings.
    pub fn new() -> BuildOptions {
        BuildOptions::default()
    }

    /// Use `bindings` for the classes that connect to the machine graph.
    #[must_use]
    pub fn with_bindings(mut self, bindings: Bindings) -> BuildOptions {
        self.bindings = bindings;
        self
    }

    /// Validate against `classes`.
    #[must_use]
    pub fn with_classes(mut self, classes: ClassTable) -> BuildOptions {
        self.classes = classes;
        self
    }

    /// Let an `include` reach the descriptions in `includes`.
    #[must_use]
    pub fn with_includes(mut self, includes: Includes) -> BuildOptions {
        self.includes = includes;
        self
    }

    /// Give machines built with these options `migrations` for
    /// [`Machine::load`].
    #[must_use]
    pub fn with_migrations(
        mut self,
        migrations: impl Into<alloc::sync::Arc<crate::state::Migrations>>,
    ) -> BuildOptions {
        self.migrations = migrations.into();
        self
    }

    /// Bind a media slot, as `rsemu run … --cart smb.nes` would.
    ///
    /// The bytes reach whichever object's machine file names the slot; see
    /// [`MediaTable`].
    #[must_use]
    pub fn with_media(
        mut self,
        slot: impl Into<alloc::string::String>,
        bytes: impl Into<alloc::sync::Arc<[u8]>>,
    ) -> BuildOptions {
        self.realize.media.insert(slot, bytes);
        self
    }

    /// Override a `param`, as `rsemu run … -p ram=4M` would.
    #[must_use]
    pub fn with_param(
        mut self,
        name: impl Into<alloc::string::String>,
        value: impl Into<alloc::string::String>,
    ) -> BuildOptions {
        self.resolve = ::core::mem::take(&mut self.resolve).with_param(name, value);
        self
    }
}

/// The whole pipeline: source text to a machine that can run.
///
/// ```text
/// lex → parse → resolve → validate → realize
/// ```
///
/// Front-end failures are rendered against the source, so the error carries
/// `file:line:col` and a caret (§5). Realize-time failures name the instance
/// instead — see [`mod@realize`] for why that is a seam rather than a choice.
///
/// An `include` names one of the descriptions in
/// [`BuildOptions::includes`], by file name (`include "raspi0.machine"`):
/// that is how a board that `extends` another is assembled, and
/// `catalog::build_options()` carries every description the build ships.
/// Anything else needs [`build_with_includes`] and a loader of the caller's.
///
/// The machine keeps [`BuildOptions::migrations`] for [`Machine::load`].
///
/// ```
/// use rsemu_core::Registry;
/// use rsemu_core::machine::{BuildOptions, build};
///
/// // No device features are enabled in this build, so the machine this
/// // registry can assemble is one with no devices in it — which still has
/// // spaces, a scheduler and a snapshot.
/// let machine = build(
///     "empty.machine",
///     r#"machine "empty" { space cpubus { width = 16, unassigned = read-as-ones } }"#,
///     &Registry::new(),
///     &BuildOptions::new(),
/// )?;
/// assert_eq!(machine.name(), "empty");
/// assert_eq!(machine.spaces().len(), 1);
/// assert!(machine.devices().is_empty());
/// # Ok::<(), rsemu_core::Error>(())
/// ```
///
/// # Errors
///
/// A syntax error, an unresolved name, a failed validation, or anything
/// [`realize()`] refuses.
pub fn build(
    name: &str,
    text: &str,
    registry: &crate::Registry,
    options: &BuildOptions,
) -> crate::Result<Machine> {
    build_with_includes(name, text, &mut &options.includes, registry, options)
}

/// [`build`], for a description that `include`s other files.
///
/// `loader` is the search path: a [`MemoryLoader`](sources::MemoryLoader) for
/// files already in memory — which is how a board that carries
/// `machines/stm32c011-chip.machine` beside another chip is assembled — or
/// whatever an embedder's filesystem is. Diagnostics name whichever file they
/// point into.
///
/// # Errors
///
/// As [`build`], plus whatever the loader refuses.
///
/// `options.includes` is not consulted: `loader` is the whole search path.
pub fn build_with_includes(
    name: &str,
    text: &str,
    loader: &mut dyn IncludeLoader,
    registry: &crate::Registry,
    options: &BuildOptions,
) -> crate::Result<Machine> {
    MachinePlan::resolve_with(name, text, loader, &options.resolve)?.build(registry, options)
}

/// A resolved machine and the source files needed to locate diagnostics.
///
/// A frontend can inspect parameter-dependent media slots before it binds
/// the media, then build from the same expansion. Includes are read once.
/// The plan owns its sources and borrows neither the loader nor the catalog.
///
/// ```
/// use rsemu_core::machine::{Catalog, MachinePlan, media_slots};
/// let catalog = Catalog::new();
/// let registry = catalog.registry();
/// let options = catalog.build_options();
/// let plan = MachinePlan::resolve("demo", r#"machine "demo" {
///     space mem { width = 16 }
///     object ram "ram" { size = 4K }
///     map mem 0 size 4K = ram
/// }"#, &options)?;
/// assert!(media_slots(plan.resolved(), registry).is_empty());
/// let machine = plan.build(registry, &options)?;
/// assert!(machine.space("mem").is_some());
/// # Ok::<(), rsemu_core::Error>(())
/// ```
#[derive(Debug)]
pub struct MachinePlan {
    sources: SourceMap,
    resolved: Resolved,
}

impl MachinePlan {
    /// Expand a machine with the include table and parameters in `options`.
    /// To change them later, resolve a new plan.
    ///
    /// # Errors
    ///
    /// Reports syntax and resolution errors against their source files.
    pub fn resolve(name: &str, text: &str, options: &BuildOptions) -> crate::Result<Self> {
        Self::resolve_with(name, text, &mut &options.includes, &options.resolve)
    }

    /// Like [`Self::resolve`], with a caller-supplied include loader.
    ///
    /// # Errors
    ///
    /// As [`Self::resolve`], plus any include refused by the loader.
    pub fn resolve_with(
        name: &str,
        text: &str,
        loader: &mut dyn IncludeLoader,
        options: &ResolveOptions,
    ) -> crate::Result<Self> {
        let mut sources = SourceMap::new();
        let root = sources.add(name, text).map_err(|d| sources.to_error(&d))?;
        let resolved =
            resolve(&mut sources, root, loader, options).map_err(|d| sources.to_error(&d))?;
        Ok(Self { sources, resolved })
    }

    /// The expanded description, including objects, maps and wires.
    #[must_use]
    pub fn resolved(&self) -> &Resolved {
        &self.resolved
    }

    /// Source locations for spans in [`Self::resolved`].
    #[must_use]
    pub fn sources(&self) -> &SourceMap {
        &self.sources
    }

    /// Run the static checks of [`build`] without constructing devices or
    /// requiring media. Device-specific checks in constructors still run
    /// only at realization. Uses `options.classes` and `options.validate`.
    ///
    /// # Errors
    ///
    /// Returns the first validation error or unknown class with its location.
    pub fn validate(
        &self,
        registry: &crate::Registry,
        options: &BuildOptions,
    ) -> crate::Result<()> {
        let map = &self.sources;
        let resolved = &self.resolved;
        validate(resolved, &options.classes, &options.validate).map_err(|d| map.to_error(&d))?;
        // A class the registry lacks is the one mistake `realize` would report
        // with no location at all — `registry: unknown device class …` — and it is
        // also the commonest one, since a machine is a feature set and a typo in a
        // class name looks exactly like a missing feature. The validator cannot
        // say it: its class table is deliberately partial (see the module docs).
        // But this function holds both the registry and the spans, so it can put
        // the caret under the name §5 promises one for. The wording is still the
        // registry's, near-miss suggestion included.
        for object in &resolved.objects {
            if registry.get(&object.class).is_none() {
                let message = match registry.create(&object.class, &object.props) {
                    Err(crate::Error::Config { message, .. }) => message,
                    _ => alloc::format!("unknown device class `{}`", object.class),
                };
                return Err(map.to_error(&Diagnostic::new(object.class_span, message)));
            }
        }
        Ok(())
    }

    /// Validate against the supplied catalog and realize a machine.
    ///
    /// Parameters and includes were fixed at resolution. All other build
    /// options apply here. For repeated builds use fresh host objects when
    /// devices register ports or consume resources during construction.
    ///
    /// # Errors
    ///
    /// Reports the same validation and realization errors as [`build`].
    pub fn build(
        &self,
        registry: &crate::Registry,
        options: &BuildOptions,
    ) -> crate::Result<Machine> {
        self.validate(registry, options)?;
        let map = &self.sources;
        let resolved = &self.resolved;
        let mut machine =
            realize::realize_located(resolved, registry, &options.bindings, &options.realize)
                .map_err(
                    |(e, object)| match (e, object.and_then(|i| resolved.objects.get(i))) {
                        // A property a device's own constructor refused. The validator
                        // catches a wrong *kind* with a caret; a wrong *value* — a size
                        // the host cannot allocate, a geometry the part does not come in
                        // — is only known to the device, which has no spans. This
                        // function has both, so the refusal gets the location §5
                        // promises every config error: under the property when the
                        // device named one that was written, and otherwise under the
                        // object.
                        (crate::Error::Property(message), Some(object)) => {
                            let span = named_property(&message)
                                .and_then(|name| object.prop_spans.get(name))
                                .unwrap_or(object.name_span);
                            map.to_error(&Diagnostic::new(span, message))
                        }
                        (e, _) => e,
                    },
                )?;
        machine.set_migrations(options.migrations.clone());
        Ok(machine)
    }
}

/// The property a device's refusal is about, if it said: the name inside
/// the first ``property `…` `` of the message, which is how every reader in
/// `core::props` and every hand-written check spells it.
fn named_property(message: &str) -> Option<&str> {
    let rest = message.split_once("property `")?.1;
    Some(rest.split_once('`')?.0)
}
