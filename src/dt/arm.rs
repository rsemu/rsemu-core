//! The Arm device-tree publication seam: how a device describes itself to the
//! board's tree generator.
//!
//! A device publishes a [`NodeSpec`] into its machine's [`Publications`],
//! keyed by the region it also hands to a `map` statement; the generator
//! (`dev::arm::dt`, behind `dev-arm`) reads the table back at reset and
//! supplies the address, the size and the GIC interrupt specifier from the
//! topology. It is published **from `Device::realize`**, not from a
//! constructor: announcing yourself into a table others read is an outward
//! action, where *acquiring* a host object is allocation and stays in `new`
//! ([`core::hosts`](crate::core::hosts)).
//!
//! The same shape as [`dt::riscv`](super::riscv), and a separate table: the
//! node kinds and the interrupt encoding are each architecture's binding.
//! This half lives in `core` so that a device of any family can describe
//! itself without naming the Arm board code. `dev::arm::dt` re-exports every
//! item here under its old path.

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
    /// The interrupt controller: a `phandle` other nodes point at, and two
    /// `reg` entries joined from two mappings.
    Gic,
    /// A PL011, which is an AMBA peripheral and therefore needs a clock node
    /// to point at before its driver will probe.
    Pl011,
    /// Anything else: a `reg`, a `compatible`, and possibly an interrupt.
    Peripheral,
}

/// An interrupt as a GIC device tree specifier: which of the three kinds, and
/// the number within that kind.
///
/// Not the architectural interrupt id: the binding numbers a shared
/// peripheral interrupt from 32 and a private one from 16, and *subtracts the
/// base again* — so architectural id 33 is `<0 1 …>` and id 27 is `<1 11 …>`.
/// Getting that wrong gives a driver that requests the wrong line and a device
/// whose interrupt never arrives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntSpec {
    /// `0` for a shared peripheral interrupt, `1` for a private one — the
    /// first of the three cells.
    pub kind: u32,
    /// The number within that kind — the second cell.
    pub number: u32,
}

impl IntSpec {
    /// `IRQ_TYPE_LEVEL_HIGH`, the trigger every device on this board uses.
    pub const LEVEL_HIGH: u32 = 4;

    /// `IRQ_TYPE_LEVEL_LOW`, which is how the generic timer's private
    /// interrupts are conventionally described.
    pub const LEVEL_LOW: u32 = 8;

    /// The CPU mask a private interrupt carries in bits 15:8 on a GICv2.
    pub const PPI_CPU_MASK: u32 = 0xff00;

    /// A shared peripheral interrupt, level-triggered and active high.
    #[must_use]
    pub const fn spi(number: u32) -> IntSpec {
        IntSpec { kind: 0, number }
    }

    /// A private peripheral interrupt.
    #[must_use]
    pub const fn ppi(number: u32) -> IntSpec {
        IntSpec { kind: 1, number }
    }

    /// The three cells, as `interrupts` wants them.
    #[must_use]
    pub fn cells(&self) -> [u32; 3] {
        let flags = if self.kind == 1 {
            IntSpec::PPI_CPU_MASK | IntSpec::LEVEL_LOW
        } else {
            IntSpec::LEVEL_HIGH
        };
        [self.kind, self.number, flags]
    }
}

/// What one device contributes to the tree.
///
/// The device fills this in; the generator supplies the address, the size and
/// the interrupt specifier, because those belong to the topology rather than
/// to the device.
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
/// [`Region::io`](crate::core::space::Region::io), so the table can hold a
/// weak reference and prune itself when the machine goes away.
pub trait DtSource: Send + Sync {
    /// What this device is, as the tree should say it.
    fn dt_spec(&self) -> NodeSpec;

    /// Interrupt controller only: which interrupt `wire` lands on.
    ///
    /// This is what turns `wire uart.irq -> gic.spi1` into
    /// `interrupts = <0 1 4>` without anybody writing `1` down twice.
    fn dt_interrupt(&self, wire: WireId) -> Option<IntSpec> {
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
/// A host object rather than a `static`: a build opens one through [`table`],
/// every device in that build publishes into it, and its boot ROM reads it
/// back. Two machines in one process therefore describe themselves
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
pub const KIND: HostKind = HostKind::rendezvous("arm.dt");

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
