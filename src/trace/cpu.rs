//! The seam the `cpu` channel reads processors through: a [`TraceHook`] per
//! core family, and the helpers those hooks share (`docs/split/design.md`
//! §2.3).
//!
//! # Why a hook per family
//!
//! `Device` has no `Any` in its supertrait chain, so there is no route from a
//! `dyn Device` to a concrete core and its statistics. A hook takes its handle
//! at the one moment the concrete type exists — construction — by replacing
//! the class's constructor with one that keeps a clone ([`capture`]), and
//! reads the handles back when the run ends ([`captured`]). Each core carries
//! its own hook (`cpu::<x>::trace::HOOK`), behind the features that give it
//! anything to count, and registers it with
//! [`Catalog::add_trace_hook`](crate::machine::Catalog::add_trace_hook). The
//! collector (`host::trace`) iterates whatever hooks it is handed and names no
//! core.
//!
//! That means a core's constructor call is written **twice**: once in its
//! `bind` and once in its hook. A drift between them would build a subtly
//! different machine, so it is not left to care: `tests/cli_trace.rs` asserts
//! that the same workload reaches the same state hash with tracing installed
//! and without, which is exactly the assertion a wrong default variant fails.

use ::core::any::Any;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::core::error::Result;
use crate::core::hosts::{Captured, HostKind, HostObjects};
use crate::core::props::Props;
use crate::core::trace::Table;
use crate::machine::{BuildOptions, Instance, Machine};

/// The `HostKind` slot the captured processors live in.
///
/// The same kind the display seam uses, and safely so: an entry is keyed on
/// `(kind, name)` and the names here are CPU class names, which no scanout
/// capture claims. Nothing is ever `take`n out of it either — [`captured`]
/// reads through `Captured::all` and leaves the handles where they are, so a
/// caller may collect twice.
pub const KIND: HostKind = HostKind::CAPTURE;

/// One core family's part of the `cpu` channel.
///
/// `install` runs on the [`BuildOptions`] *before* the machine is built and
/// intercepts the family's constructors (usually one [`capture`] per class);
/// `collect` runs when the run ends and writes the family's rows under
/// `cpu.<instance path>.<row>` (usually [`captured`] and [`emit`]). The
/// machine-wide totals are the collector's, not the hook's.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct TraceHook {
    /// What the hook is called; the idempotence key, since `fn` pointers do
    /// not compare reliably.
    pub name: &'static str,
    /// Intercept the family's constructors.
    pub install: fn(&mut BuildOptions) -> Result<()>,
    /// Write the family's rows for every core [`install`](TraceHook::install)
    /// captured.
    pub collect: fn(&Machine, &HostObjects, &mut Table),
}

impl TraceHook {
    /// A hook called `name`.
    #[must_use]
    pub const fn new(
        name: &'static str,
        install: fn(&mut BuildOptions) -> Result<()>,
        collect: fn(&Machine, &HostObjects, &mut Table),
    ) -> TraceHook {
        TraceHook {
            name,
            install,
            collect,
        }
    }
}

/// Replace `class`'s constructor in `options` with `make`, keeping a handle on
/// every core it constructs for [`captured`] to read back.
///
/// `make` has to build exactly what the class's own `bind` builds, defaults
/// included; see the module docs for what holds the two in step.
///
/// # Errors
///
/// [`Error::Config`](crate::core::Error::Config) if something else has already
/// claimed this build's capture table under `class`.
pub fn capture<T, F>(options: &mut BuildOptions, class: &'static str, make: F) -> Result<()>
where
    T: Instance + Send + Sync + 'static,
    F: Fn(&Props) -> Result<T> + Send + Sync + 'static,
{
    let seen: Arc<Captured<T>> = options.realize.hosts.open(KIND, class, Captured::new)?;
    options.bindings.replace(class, move |props| {
        let cpu = Arc::new(make(props)?);
        seen.push(&cpu);
        Ok(cpu)
    });
    Ok(())
}

/// Every core of `class` this build constructed, oldest first.
///
/// Public because the handles are worth more than the table to a caller that
/// has a use for the core itself — a differential harness comparing two
/// engines on one board, an embedder reading a register — and because it is
/// where the key convention is written down: [`capture`] files each core under
/// `(HostKind::CAPTURE, <class name>)`, and this is the matching read.
///
/// Empty unless a hook captured the class on the options this machine was
/// built from, which is the honest answer for a build that never asked to
/// trace.
#[must_use]
pub fn captured<T: Any + Send + Sync>(hosts: &HostObjects, class: &'static str) -> Vec<Arc<T>> {
    hosts
        .get::<Captured<T>>(KIND, class)
        .ok()
        .flatten()
        .map(|seen| seen.all())
        .unwrap_or_default()
}

/// Write one core's rows under `cpu.<name>.<row>`.
pub fn emit(table: &mut Table, name: &str, rows: &[(&str, u64)]) {
    for (row, value) in rows {
        table.set(&format!("cpu.{name}.{row}"), *value);
    }
}

/// A row-name fragment out of an arbitrary label: lower case, and no
/// whitespace to break the two-field row format.
///
/// Not [`kebab`], which inserts a separator at every capital and would turn
/// `MOVEM` into `m-o-v-e-m`. A mnemonic is already one word.
#[must_use]
pub fn row_name(label: &str) -> String {
    label
        .chars()
        .map(|c| {
            if c.is_whitespace() {
                '_'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

/// A core's `Engine` in the spelling the machine file uses.
///
/// The engine enumerations have no `Display` and no `as_str`, and their
/// `Debug` spelling is `JitHost` where `engine = "jit-host"` is what a person
/// wrote in the board. Converting is six lines here against an accessor added
/// to every core; when those grow an `as_str`, this deletes.
#[must_use]
pub fn kebab(debug: &str) -> String {
    let mut out = String::new();
    for (index, ch) in debug.char_indices() {
        if ch.is_ascii_uppercase() {
            if index != 0 {
                out.push('-');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// The instance paths of every device of `class`, in declaration order.
///
/// Rows are named by the *instance path* from the machine file — `cpu.cpu0.
/// blocks`, not `cpu.0.blocks` — because that is the name the machine file,
/// the summary and gdb all use. The captured handles carry no path (they are
/// taken at construction, before the instance exists), so the two are matched
/// by construction order, which is declaration order; see [`label`].
#[must_use]
pub fn paths_of(machine: &Machine, class: &str) -> Vec<String> {
    machine
        .devices()
        .iter()
        .filter(|d| d.class().name == class)
        .map(|d| d.path().to_string())
        .collect()
}

/// The name row for the `index`th captured core of a class: its instance
/// path out of `paths` ([`paths_of`]), or `cpu<index>` on a machine where the
/// counts disagree, rather than mislabelling a row.
#[must_use]
pub fn label(paths: &[String], index: usize) -> String {
    paths
        .get(index)
        .cloned()
        .unwrap_or_else(|| format!("cpu{index}"))
}
