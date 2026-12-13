//! A catalog that is *composed*: what one build can emulate, assembled from
//! the families that contribute to it (`docs/split/design.md` §2.1).
//!
//! [`catalog`](crate::machine::catalog) answers "what can this binary run?"
//! for the whole build, with one `#[cfg]` arm per component. A [`Catalog`] is
//! the same answer as a value: a registry, the bindings, the validator's class
//! table, the snapshot migrations, the shipped boards and chip templates, the
//! built-in images and generated firmware, each family adding its part. That
//! is what lets an embedder depend on the framework plus one family and run
//! that family's boards — with no global list that names every device.
//!
//! # Registration is idempotent per family
//!
//! A family registers through [`Catalog::versioned_family`] or the unversioned
//! [`Catalog::family`] under a key. The first call
//! runs the registration; any later one with the same key is a no-op. That is
//! what lets a board's family register the families its description names —
//! an STM32 board that carries a USB controller registers the USB family — while
//! the composition at the top registers it too. A class that two *different*
//! families register is still an error: the registry refuses the second.
//!
//! # Nothing here names a device
//!
//! The type lives beside the builder so that it can travel with it; the
//! classes in it come from whoever calls [`Catalog::family`].

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::core::debug::Arch;
use crate::core::error::{Error, Result};
use crate::core::hosts::HostObjects;
use crate::core::registry::Registry;
use crate::core::state::Migrations;
use crate::core::trace::cpu::TraceHook;
use crate::host::audio::AudioHook;
use crate::host::display::DisplayHook;
use crate::host::input::{InputHook, PadHook};
use crate::machine::builtin;
use crate::machine::realize::Bindings;
use crate::machine::sources::Includes;
use crate::machine::validate::{ClassSchema, ClassTable};
use crate::machine::{BuildOptions, Machine};

/// One machine description a catalog ships.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogEntry {
    /// The name `rsemu run <name>` takes, and the file's stem under
    /// `machines/`.
    pub name: &'static str,
    /// One line for `rsemu machines`.
    pub summary: &'static str,
    /// The media slots the machine's description names, by slot name.
    ///
    /// `rsemu run … --media <slot>=<file>` binds any of them, and the common
    /// ones have a flag of their own (`--cart`, `--bios`, `--hd0`). Not every
    /// one is required: a host may bind an empty image to a drive bay or an
    /// option-ROM socket, and the CLI does so when the slot is left unnamed.
    pub media: &'static [&'static str],
    /// The description text itself.
    pub source: &'static str,
}

/// An image a catalog carries for one of a machine's media slots.
///
/// A machine that has one demonstrates itself with **nothing downloaded and no
/// licence question** (`ROADMAP.md` §1): rsemu's own monitors, and the 1976 Woz
/// Monitor, which is public domain (`dev::wdc::wozmon` records the
/// determination). It is what `rsemu run beneater-6502` binds when no `--rom`
/// is given and what `--monitor wozmon` selects instead, and — because the wasm
/// ABI has no command line — it is the only way a browser visitor can run one
/// of these at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinImage {
    /// How a host names it: `rsmon`, `wozmon`, the CLI's `--monitor <name>`.
    pub name: &'static str,
    /// One line about what it is, for a picker or a listing.
    pub summary: &'static str,
    /// Which of the machine's media slots it belongs in.
    pub slot: &'static str,
    /// The bytes themselves, compiled in.
    pub bytes: &'static [u8],
}

/// Firmware a catalog assembles for a machine's slot when the user left it
/// unbound — the PC/AT's generated BIOS, whose tables describe the board it
/// is about to run in.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct GeneratedFirmware {
    /// The media slot the image goes in.
    pub slot: &'static str,
    /// Assemble the image for the description being built: `(file, text)`.
    /// A description the generator cannot read should still get an image.
    pub generate: fn(&str, &str) -> Vec<u8>,
}

impl GeneratedFirmware {
    /// Firmware for `slot`, made by `generate(file, text)`.
    #[must_use]
    pub const fn new(slot: &'static str, generate: fn(&str, &str) -> Vec<u8>) -> GeneratedFirmware {
        GeneratedFirmware { slot, generate }
    }
}

/// The frontend hook tables: what a display, audio, input, gdb or trace
/// frontend iterates instead of naming device types (design §2.3).
///
/// The tables arrive with the adapters they index, one kind at a time: the
/// console pads ([`pads`](Hooks::pads)), the debugger's register maps
/// ([`gdb_arches`](Hooks::gdb_arches)), the trace's per-CPU collectors
/// ([`traces`](Hooks::traces)), the displays ([`display`](Hooks::display)),
/// the sound chips ([`audio`](Hooks::audio)) and the other input devices
/// ([`input`](Hooks::input)).
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct Hooks {
    pads: Vec<PadHook>,
    gdb_arches: Vec<&'static Arch>,
    traces: Vec<TraceHook>,
    display: Vec<DisplayHook>,
    audio: Vec<AudioHook>,
    input: Vec<InputHook>,
}

impl Hooks {
    /// Every family's display hook, in rank order (ties in registration
    /// order): what [`take_scanout`](crate::host::display::take_scanout)
    /// asks.
    #[must_use]
    pub fn display(&self) -> &[DisplayHook] {
        &self.display
    }

    /// Every family's audio hook, in registration order: what
    /// [`take_source`](crate::host::audio::take_source) asks.
    #[must_use]
    pub fn audio(&self) -> &[AudioHook] {
        &self.audio
    }

    /// Every family's input hook, in rank order (ties in registration
    /// order): what [`open_sinks`](crate::host::input::open_sinks) asks.
    #[must_use]
    pub fn input(&self) -> &[InputHook] {
        &self.input
    }

    /// Every family's pad hook, in registration order: what
    /// [`take_pad`](crate::host::input::take_pad) asks.
    #[must_use]
    pub fn pads(&self) -> &[PadHook] {
        &self.pads
    }

    /// Every register map the registered cores carry, in registration order:
    /// the slice a gdb stub serves (see [`core::debug`](crate::core::debug)).
    #[must_use]
    pub fn gdb_arches(&self) -> &[&'static Arch] {
        &self.gdb_arches
    }

    /// Every core family's trace hook, in registration order: what
    /// `host::trace::install_hooks` installs and the `cpu` channel collects
    /// through (see [`core::trace::cpu`](crate::core::trace::cpu)).
    #[must_use]
    pub fn traces(&self) -> &[TraceHook] {
        &self.traces
    }
}

/// What one build can emulate, assembled family by family.
///
/// ```
/// use rsemu_core::machine::{Catalog, CatalogEntry};
///
/// static TINY: CatalogEntry = CatalogEntry {
///     name: "tiny",
///     summary: "64 KiB of RAM and nothing else",
///     media: &[],
///     source: r#"machine "tiny" {
///         space bus { width = 16 }
///         object ram "ram" { size = 0x10000 }
///         map bus 0x0000 size 0x10000 = ram
///     }"#,
/// };
///
/// let mut catalog = Catalog::new();
/// let mut runs = 0;
/// for _ in 0..2 {
///     // The second registration of a family is a no-op.
///     catalog.family("tiny", |c| {
///         runs += 1;
///         c.add_machine(&TINY)
///     })?;
/// }
/// assert_eq!(runs, 1);
/// let (machine, _hosts) = catalog.build("tiny", &[])?;
/// assert_eq!(machine.name(), "tiny");
/// # Ok::<(), rsemu_core::Error>(())
/// ```
#[derive(Debug)]
pub struct Catalog {
    registry: Registry,
    bindings: Bindings,
    classes: ClassTable,
    migrations: Arc<Migrations>,
    machines: Vec<&'static CatalogEntry>,
    templates: Vec<(&'static str, &'static str)>,
    builtins: BTreeMap<&'static str, &'static [BuiltinImage]>,
    firmware: BTreeMap<&'static str, GeneratedFirmware>,
    families: BTreeMap<&'static str, Option<&'static str>>,
    hooks: Hooks,
}

impl Default for Catalog {
    fn default() -> Catalog {
        Catalog::new()
    }
}

impl Catalog {
    /// A catalog holding only what the language itself ships: `ram`, `rom`,
    /// `clock`, the `gnd`/`vcc` rails and `wire.or` (see
    /// [`builtin`]). No boards, no families.
    ///
    /// # Panics
    ///
    /// Never in practice: the builtins are registered into empty tables, and
    /// a collision among them would be a bug in `machine::builtin` caught by
    /// its own tests.
    #[must_use]
    pub fn new() -> Catalog {
        let mut registry = Registry::new();
        let mut bindings = Bindings::new();
        let mut classes = ClassTable::new();
        builtin::register(&mut registry).expect("the builtins do not collide");
        builtin::bind(&mut bindings).expect("the builtins do not collide");
        for schema in builtin::schemas() {
            classes.insert(schema);
        }
        Catalog {
            registry,
            bindings,
            classes,
            migrations: Arc::new(Migrations::new()),
            machines: Vec::new(),
            templates: Vec::new(),
            builtins: BTreeMap::new(),
            firmware: BTreeMap::new(),
            families: BTreeMap::new(),
            hooks: Hooks::default(),
        }
    }

    /// Run `register` once for the family `key`; a second call with the same
    /// key is a no-op.
    ///
    /// The key is marked before `register` runs, so a family that (through
    /// the families it registers) reaches itself again does not recurse. If
    /// `register` fails the key is unmarked again, though whatever it added
    /// before failing stays: a failed registration leaves a catalog fit only
    /// for reporting the error.
    ///
    /// # Errors
    ///
    /// Whatever `register` returns.
    pub fn family(
        &mut self,
        key: &'static str,
        register: impl FnOnce(&mut Catalog) -> Result<()>,
    ) -> Result<()> {
        self.register_family(key, None, register)
    }

    /// Register a family and record its package version for [`Self::family_versions`].
    /// As in [`Self::family`], the first registration wins, even if it had no version.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if the same key names two known versions, or
    /// the error returned by `register`.
    pub fn versioned_family(
        &mut self,
        key: &'static str,
        version: &'static str,
        register: impl FnOnce(&mut Catalog) -> Result<()>,
    ) -> Result<()> {
        self.register_family(key, Some(version), register)
    }

    fn register_family(
        &mut self,
        key: &'static str,
        version: Option<&'static str>,
        register: impl FnOnce(&mut Catalog) -> Result<()>,
    ) -> Result<()> {
        if let Some(&previous) = self.families.get(key) {
            if let (Some(first), Some(next)) = (previous, version)
                && first != next
            {
                return Err(Error::Config {
                    at: String::from("catalog"),
                    message: alloc::format!("family `{key}` has versions `{first}` and `{next}`"),
                });
            }
            return Ok(());
        }
        self.families.insert(key, version);
        let result = register(self);
        if result.is_err() {
            self.families.remove(key);
        }
        result
    }

    /// Whether the family `key` has been registered.
    #[must_use]
    pub fn has_family(&self, key: &str) -> bool {
        self.families.contains_key(key)
    }

    /// Every family registered so far, in key order.
    pub fn families(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.families.keys().copied()
    }

    /// Every registered family and its package version, sorted by family key.
    /// Families registered through [`Self::family`] have no known version.
    /// Record these pairs alongside [`crate::VERSION`] to identify the framework
    /// and families used to create a snapshot. Device state versions still
    /// govern whether a snapshot can be loaded.
    ///
    /// ```
    /// use rsemu_core::machine::Catalog;
    /// let mut catalog = Catalog::new();
    /// catalog.versioned_family("tiny", "1.2.3", |_| Ok(())).unwrap();
    /// assert_eq!(catalog.family_versions().next(), Some(("tiny", Some("1.2.3"))));
    /// ```
    pub fn family_versions(
        &self,
    ) -> impl Iterator<Item = (&'static str, Option<&'static str>)> + '_ {
        self.families.iter().map(|(&key, &version)| (key, version))
    }

    /// Every device class the catalog can construct.
    #[must_use]
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// The registry, for a family adding its classes.
    pub fn registry_mut(&mut self) -> &mut Registry {
        &mut self.registry
    }

    /// The classes that take part in the memory map and the wire graph.
    #[must_use]
    pub fn bindings(&self) -> &Bindings {
        &self.bindings
    }

    /// The bindings, for a family adding its classes.
    pub fn bindings_mut(&mut self) -> &mut Bindings {
        &mut self.bindings
    }

    /// What the validator checks a description against.
    #[must_use]
    pub fn classes(&self) -> &ClassTable {
        &self.classes
    }

    /// The class table, for a family adding its schemas.
    pub fn classes_mut(&mut self) -> &mut ClassTable {
        &mut self.classes
    }

    /// Every snapshot upgrade step the registered classes ship.
    #[must_use]
    pub fn migrations(&self) -> &Migrations {
        &self.migrations
    }

    /// The migration table, for a family adding its steps.
    pub fn migrations_mut(&mut self) -> &mut Migrations {
        Arc::make_mut(&mut self.migrations)
    }

    /// Add one component's classes to all three tables at once: `register`
    /// into the registry, `bind` into the bindings, and every one of
    /// `schemas` into the class table.
    ///
    /// The per-component trio every device and CPU module already exports
    /// (`register`, `bind`, `schema`/`schemas`), taken as it is, so a
    /// family's `register` is one line per component:
    ///
    /// ```ignore
    /// c.add_classes(nrom::register, nrom::bind, [nrom::schema()])?;
    /// ```
    ///
    /// # Errors
    ///
    /// Whatever `register` or `bind` returns — a class name another
    /// component already claimed.
    pub fn add_classes(
        &mut self,
        register: fn(&mut Registry) -> Result<()>,
        bind: fn(&mut Bindings) -> Result<()>,
        schemas: impl IntoIterator<Item = ClassSchema>,
    ) -> Result<()> {
        register(&mut self.registry)?;
        bind(&mut self.bindings)?;
        for schema in schemas {
            self.classes.insert(schema);
        }
        Ok(())
    }

    /// Add a board.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if a different board of the same name is already
    /// in the catalog. The same entry twice is accepted.
    pub fn add_machine(&mut self, entry: &'static CatalogEntry) -> Result<()> {
        match self.machines.iter().find(|m| m.name == entry.name) {
            Some(existing) if **existing == *entry => Ok(()),
            Some(_) => Err(clash("board", entry.name)),
            None => {
                self.machines.push(entry);
                Ok(())
            }
        }
    }

    /// Put the boards in a chosen order: those `order` names first, in its
    /// order, then every other one in the order it was added.
    ///
    /// Registration order is composition order — family by family — which is
    /// an accident of how the families happen to be listed. A composition
    /// that wants a listing, a picker or an index that stays put when a family
    /// is added or moves says so here. A name `order` lists that the catalog
    /// does not have is skipped.
    pub fn order_machines(&mut self, order: &[&str]) {
        let place = |m: &&'static CatalogEntry| {
            order
                .iter()
                .position(|name| *name == m.name)
                .unwrap_or(order.len())
        };
        // Stable, so the boards `order` does not name keep their order.
        self.machines.sort_by_key(place);
    }

    /// Every board, in the order they were added (or as
    /// [`order_machines`](Catalog::order_machines) last arranged them).
    #[must_use]
    pub fn machines(&self) -> &[&'static CatalogEntry] {
        &self.machines
    }

    /// One board by name, with or without its `.machine` suffix.
    #[must_use]
    pub fn machine(&self, name: &str) -> Option<&'static CatalogEntry> {
        let stem = name.strip_suffix(".machine").unwrap_or(name);
        self.machines.iter().copied().find(|m| m.name == stem)
    }

    /// Add a chip template — a description that is not a board of its own
    /// but that a board `include`s — under its file stem.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if a different text is already filed under `name`.
    pub fn add_template(&mut self, name: &'static str, source: &'static str) -> Result<()> {
        match self.templates.iter().find(|(n, _)| *n == name) {
            Some((_, existing)) if *existing == source => Ok(()),
            Some(_) => Err(clash("template", name)),
            None => {
                self.templates.push((name, source));
                Ok(())
            }
        }
    }

    /// Every chip template, as `(stem, text)`, in the order they were added.
    #[must_use]
    pub fn templates(&self) -> &[(&'static str, &'static str)] {
        &self.templates
    }

    /// One chip template's text, by stem.
    #[must_use]
    pub fn template(&self, name: &str) -> Option<&'static str> {
        self.templates
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, text)| *text)
    }

    /// Carry `images` for the board `machine`, the first being its default.
    pub fn add_builtins(&mut self, machine: &'static str, images: &'static [BuiltinImage]) {
        self.builtins.insert(machine, images);
    }

    /// The images the catalog carries for `machine` (name or `.machine` file
    /// name), the first being its default; empty for a board that has none.
    #[must_use]
    pub fn builtins(&self, machine: &str) -> &'static [BuiltinImage] {
        let stem = machine.strip_suffix(".machine").unwrap_or(machine);
        self.builtins.get(stem).copied().unwrap_or(&[])
    }

    /// Generate firmware for `machine`'s slot when the user leaves it unbound.
    pub fn add_generated_firmware(&mut self, machine: &'static str, firmware: GeneratedFirmware) {
        self.firmware.insert(machine, firmware);
    }

    /// The firmware generator for `machine`, if it has one. `machine` is a
    /// board name or the path of a `.machine` file of that name.
    #[must_use]
    pub fn generated_firmware(&self, machine: &str) -> Option<GeneratedFirmware> {
        let file = machine.rsplit('/').next().unwrap_or(machine);
        let stem = file.strip_suffix(".machine").unwrap_or(file);
        self.firmware.get(stem).copied()
    }

    /// The frontend hook tables.
    #[must_use]
    pub fn hooks(&self) -> &Hooks {
        &self.hooks
    }

    /// Register a family's pad hook. A second hook with the same name is
    /// ignored: two families that both register a console's pads (one through
    /// the other) mean the same thing.
    pub fn add_pad_hook(&mut self, hook: PadHook) {
        if !self.hooks.pads.iter().any(|h| h.name == hook.name) {
            self.hooks.pads.push(hook);
        }
    }

    /// Register a core's register map for the debugger. The same map twice
    /// is kept once.
    ///
    /// Order matters where one class has two maps (`cpu.x86`'s 32-bit and
    /// 64-bit views): the first is what
    /// [`debug::for_class`](crate::core::debug::for_class) answers with.
    pub fn add_gdb_arch(&mut self, arch: &'static Arch) {
        if !self
            .hooks
            .gdb_arches
            .iter()
            .any(|a| ::core::ptr::eq(*a, arch))
        {
            self.hooks.gdb_arches.push(arch);
        }
    }

    /// Register a core family's trace hook. A second hook with the same name
    /// is ignored, as for [`add_pad_hook`](Catalog::add_pad_hook).
    pub fn add_trace_hook(&mut self, hook: TraceHook) {
        if !self.hooks.traces.iter().any(|h| h.name == hook.name) {
            self.hooks.traces.push(hook);
        }
    }

    /// Register a display adapter's hook, keeping the table in rank order. A
    /// second hook with the same name is ignored, as for
    /// [`add_pad_hook`](Catalog::add_pad_hook).
    pub fn add_display_hook(&mut self, hook: DisplayHook) {
        let table = &mut self.hooks.display;
        if table.iter().any(|h| h.name == hook.name) {
            return;
        }
        let at = table.partition_point(|h| h.rank <= hook.rank);
        table.insert(at, hook);
    }

    /// Register a sound chip adapter's hook. A second hook with the same name
    /// is ignored, as for [`add_pad_hook`](Catalog::add_pad_hook).
    pub fn add_audio_hook(&mut self, hook: AudioHook) {
        if !self.hooks.audio.iter().any(|h| h.name == hook.name) {
            self.hooks.audio.push(hook);
        }
    }

    /// Register an input sink's hook, keeping the table in rank order. A
    /// second hook with the same name is ignored, as for
    /// [`add_pad_hook`](Catalog::add_pad_hook).
    pub fn add_input_hook(&mut self, hook: InputHook) {
        let table = &mut self.hooks.input;
        if table.iter().any(|h| h.name == hook.name) {
            return;
        }
        let at = table.partition_point(|h| h.rank <= hook.rank);
        table.insert(at, hook);
    }

    /// Every board and chip template as an `include` table: the boards first,
    /// then the templates.
    #[must_use]
    pub fn includes(&self) -> Includes {
        let mut table = Includes::new();
        for m in &self.machines {
            table.insert(m.name, m.source);
        }
        for (name, source) in &self.templates {
            table.insert(*name, *source);
        }
        table
    }

    /// [`BuildOptions`] wired to this catalog: its classes, bindings,
    /// includes and migrations. The caller adds media and parameter overrides.
    #[must_use]
    pub fn build_options(&self) -> BuildOptions {
        BuildOptions::new()
            .with_classes(self.classes.clone())
            .with_bindings(self.bindings.clone())
            .with_includes(self.includes())
            .with_migrations(Arc::clone(&self.migrations))
    }

    /// Build one of the catalog's boards, and keep the host objects its
    /// devices opened (the far end of every character port, pad and signal;
    /// see [`core::hosts`](crate::core::hosts)).
    ///
    /// `media` binds the slots the description names: for the NES that is
    /// `[("cart", &image)]`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] if the catalog has no board of that name, or
    /// anything [`build`](crate::machine::build) refuses — including a media
    /// slot the caller did not bind.
    pub fn build(
        &self,
        name: &str,
        media: &[(&str, &[u8])],
    ) -> Result<(Machine, Arc<HostObjects>)> {
        let entry = self.machine(name).ok_or_else(|| self.unknown(name))?;
        let mut options = self.build_options();
        for (slot, bytes) in media {
            options.realize.media.insert(*slot, *bytes);
        }
        let machine = crate::machine::build(entry.name, entry.source, &self.registry, &options)?;
        Ok((machine, options.realize.hosts))
    }

    /// The error for a board the catalog does not have.
    fn unknown(&self, name: &str) -> Error {
        let mut message = String::from("no machine named `");
        message.push_str(name);
        message.push_str("` in this catalog; it has ");
        if self.machines.is_empty() {
            message.push_str("none");
        } else {
            for (i, m) in self.machines.iter().enumerate() {
                if i != 0 {
                    message.push_str(", ");
                }
                message.push('`');
                message.push_str(m.name);
                message.push('`');
            }
        }
        Error::Config {
            at: String::from("catalog"),
            message,
        }
    }
}

fn clash(what: &str, name: &str) -> Error {
    Error::Config {
        at: String::from("catalog"),
        message: alloc::format!("two different {what}s are named `{name}`"),
    }
}

#[cfg(test)]
mod tests;
