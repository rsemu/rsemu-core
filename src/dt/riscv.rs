//! The RISC-V device-tree publication seam: how a device describes itself to
//! the board's tree generator.
//!
//! A device publishes a [`NodeSpec`] into its machine's [`Publications`],
//! keyed by the region it also hands to a `map` statement; the generator
//! (`dev::riscv::dt`, behind `dev-riscv`) reads the table back at reset and
//! supplies the address, the size and the interrupt number from the topology.
//! The table is a host object belonging to one machine ([`table`] opens it from
//! [`RealizeCtx::machine_objects`](crate::core::RealizeCtx::machine_objects)),
//! so two machines in one process describe themselves independently.
//!
//! It is published **from `Device::realize`**, not from a constructor:
//! announcing yourself into a table a sibling reads is an outward action, and
//! `CLAUDE.md`'s two-phase rule puts those in realize.
//!
//! This half lives in `core` rather than beside the generator so that a device
//! of any family (an ns16550, a CFI flash, a virtio transport) can describe
//! itself without naming the RISC-V board code. `dev::riscv::dt` re-exports
//! every item here under its old path.

use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use crate::core::error::Result;
use crate::core::hosts::{HostKind, HostObjects};
use crate::core::space::RegionRef;
use crate::core::sync::{LockRank, Mutex};
use crate::core::wire::WireId;

/// What sort of node a region becomes, and the fields only that sort has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeKind {
    /// A CLINT: `interrupts-extended` naming every hart's timer and software
    /// interrupt, and the timebase the whole `/cpus` node is rated in.
    Clint {
        /// The rate `mtime` counts at, in hertz — the machine file's clock
        /// domain for the CLINT, read back rather than restated.
        timebase_hz: u32,
    },
    /// A PLIC: an interrupt controller with a phandle other nodes point at.
    Plic {
        /// How many interrupt sources it implements, for `riscv,ndev`.
        ndev: u32,
    },
    /// A system controller: reset and poweroff live behind it, as two root
    /// nodes that point back at this one.
    Syscon {
        /// The value written to request a poweroff.
        poweroff: u32,
        /// The value written to request a reboot.
        reboot: u32,
    },
    /// Anything else: a `reg`, a `compatible`, and possibly an interrupt.
    Peripheral,
}

/// What one device contributes to the tree.
///
/// The device fills this in; the generator supplies the address, the size and
/// the interrupt number, because those belong to the topology rather than to
/// the device.
#[derive(Debug, Clone)]
pub struct NodeSpec {
    /// Which sort of node, and its kind-specific fields.
    pub kind: NodeKind,
    /// The node's base name. The generator appends `@<address>`.
    pub name: &'static str,
    /// The `compatible` list, most specific first (Devicetree Specification
    /// §2.3.1).
    pub compatible: &'static [&'static str],
    /// Extra cell-valued properties, in the order they should appear.
    pub cells: Vec<(&'static str, Vec<u32>)>,
    /// Extra string-valued properties.
    pub strings: Vec<(&'static str, String)>,
    /// The net this device's interrupt output drives, if it has one and the
    /// machine wired it. Filled in by `Device::connect`.
    pub irq_wire: Option<WireId>,
}

impl NodeSpec {
    /// A peripheral node with no extra properties and no interrupt.
    #[must_use]
    pub fn peripheral(name: &'static str, compatible: &'static [&'static str]) -> NodeSpec {
        NodeSpec {
            kind: NodeKind::Peripheral,
            name,
            compatible,
            cells: Vec::new(),
            strings: Vec::new(),
            irq_wire: None,
        }
    }

    /// The same node with one extra cell-valued property.
    #[must_use]
    pub fn with_cells(mut self, name: &'static str, cells: Vec<u32>) -> NodeSpec {
        self.cells.push((name, cells));
        self
    }
}

/// A device that has something to say about itself in the device tree.
///
/// Implemented by the shared register block a device hands to
/// [`Region::io`](crate::core::space::Region::io), so the table can hold a weak
/// reference and prune itself when the machine goes away.
pub trait DtSource: Send + Sync {
    /// What this device is, as the tree should say it.
    fn dt_spec(&self) -> NodeSpec;

    /// PLIC only: which interrupt source number `wire` lands on.
    ///
    /// This is what turns `wire uart.irq -> plic.irq10` into
    /// `interrupts = <10>` without anybody writing `10` down twice.
    fn dt_plic_source(&self, wire: WireId) -> Option<u32> {
        let _ = wire;
        None
    }
}

// ---------------------------------------------------------------------------
// the publication table
// ---------------------------------------------------------------------------

/// One published region, held weakly so the table prunes itself.
struct Entry {
    /// The key: the identity of the region the device published.
    key: usize,
    /// Kept so a dead entry can be recognised without upgrading the source.
    region: Weak<crate::core::space::Region>,
    source: Weak<dyn DtSource>,
}

/// One machine's region-identity to describer table.
///
/// A host object rather than a `static` (see the module docs): a build opens one
/// through [`table`], every device in that build publishes into it, and its boot
/// ROM reads it back. Two machines in one process therefore describe themselves
/// independently, and a machine that is dropped takes its whole table with it.
#[derive(Default)]
pub struct Publications {
    /// [`LockRank::LEAF`]: nothing is locked while this is held.
    entries: Mutex<Vec<Entry>>,
}

impl ::core::fmt::Debug for Publications {
    fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        // A `DtSource` has no `Debug` — it is a device's register block — so
        // the count is what a reader can be told.
        match self.entries.try_lock() {
            Some(entries) => f
                .debug_struct("Publications")
                .field("published", &entries.len())
                .finish(),
            None => f
                .debug_struct("Publications")
                .field("published", &"<in use>")
                .finish(),
        }
    }
}

impl Publications {
    /// An empty table.
    #[must_use]
    pub fn new() -> Publications {
        Publications {
            entries: Mutex::with_rank(LockRank::LEAF, Vec::new()),
        }
    }

    /// Publish `source` as the description of `region`.
    ///
    /// Called from a device's `realize`, once per mappable region it has. A
    /// second publication of the same region replaces the first, which is what
    /// a device rebuilt in place wants.
    pub fn publish(&self, region: &RegionRef, source: Weak<dyn DtSource>) {
        let key = key_of(region);
        let mut table = self.entries.lock();
        // Prune while we are here: an entry only ever dies by its device being
        // dropped, and that is exactly when nobody is looking.
        table.retain(|e| e.region.strong_count() > 0 && e.key != key);
        table.push(Entry {
            key,
            region: Arc::downgrade(region),
            source,
        });
    }

    /// The description published for `region`, if it is still live.
    #[must_use]
    pub fn lookup(&self, region: &RegionRef) -> Option<Arc<dyn DtSource>> {
        let key = key_of(region);
        let table = self.entries.lock();
        table
            .iter()
            .find(|e| e.key == key)
            .and_then(|e| e.source.upgrade())
    }

    /// How many live publications there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.lock().len()
    }

    /// Whether nothing has been published.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.lock().is_empty()
    }
}

/// The kind a build's [`Publications`] is filed under.
pub const KIND: HostKind = HostKind::rendezvous("riscv.dt");

/// The name it is filed under: one per machine, so the name is a constant.
const TABLE_NAME: &str = "dt";

/// This build's publication table, creating it on first mention.
///
/// # Errors
///
/// [`Error::Config`](crate::core::error::Error::Config) if another kind of host object is already open under this
/// name, which would be a collision between two host modules.
pub fn table(hosts: &HostObjects) -> Result<Arc<Publications>> {
    hosts.open(KIND, TABLE_NAME, Publications::new)
}

/// The same table, for a device that has properties rather than a context.
///
/// The boot ROM's, which needs the handle at construction because it
/// regenerates the tree at reset, where `&self` is all there is.
///
/// # Errors
///
/// As [`table`].
pub fn table_for(props: &crate::core::props::Props) -> Result<Arc<Publications>> {
    props.machine_host(KIND, TABLE_NAME, Publications::new)
}

/// Publish `source` as the description of `region`, in the table filed in
/// `hosts` — a device passes [`RealizeCtx::machine_objects`](crate::core::RealizeCtx::machine_objects).
///
/// The one line a device adds to its `Device::realize`.
///
/// # Errors
///
/// As [`table`].
pub fn publish(hosts: &HostObjects, region: &RegionRef, source: Weak<dyn DtSource>) -> Result<()> {
    table(hosts)?.publish(region, source);
    Ok(())
}

/// The identity of a region, as the table keys on it.
fn key_of(region: &RegionRef) -> usize {
    Arc::as_ptr(region) as *const u8 as usize
}

#[cfg(test)]
mod tests;
