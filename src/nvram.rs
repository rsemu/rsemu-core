//! Battery-backed memory: the part of a machine a front end keeps between runs.
//!
//! # Why this exists
//!
//! A cartridge with a battery over its RAM — a SNES game's SRAM, an NES
//! board's `$6000` work RAM, a Game Boy MBC's external RAM — keeps the player's
//! save through a power cycle. The device models that already: its
//! [`reset`](crate::core::Device::reset) leaves the cells alone when the board
//! has a battery. What it cannot model is the *next visit*: a new process, a
//! new browser tab, builds a new device with zeroed cells. Carrying the cells
//! across is the front end's job, the same way carrying a disk image is, and a
//! front end needs a way to reach them that does not name the device class.
//!
//! So every device with battery-backed RAM publishes one [`BatteryRam`] as
//! [`ExportId::BATTERY_RAM`]. A front end reads them through
//! [`Machine::battery_rams`](crate::machine::Machine::battery_rams), by device
//! path, and writes a file's bytes back the same way. That is the whole
//! mechanism: `src/wasm.rs` turns it into the browser's `rsemu_nvram_*`
//! exports, and it is generic — `core` never learns what a SNES is.
//!
//! # When to write
//!
//! [`BatteryRam::write`] changes guest-visible state from outside guest time.
//! That is only sound at the moment a battery would really have been swapped:
//! **after the machine is built and before it runs**, as part of assembling it
//! from its media, or when a person deliberately replaces the save (an import,
//! an erase) and then resets the machine. A front end that writes while a game
//! is running gets exactly what a person pulling the cartridge mid-write would
//! get, and a recorded run that did so would not replay. Reading is always
//! harmless.
//!
//! # Not separately serialized
//!
//! The cells are the device's own state, and its snapshot chunk already
//! carries them. This handle is wiring, never state, like every export.
//!
//! # Why no change counter
//!
//! A front end wants to know when to write the file back, and a counter bumped
//! by every store would answer that — but the RAM behind most of these is
//! mapped as plain [`RamStore`] memory, written through the host-pointer fast
//! path and by JIT-generated code that never calls into the device. The
//! store's own dirty bitmap sees those writes, but it has no production reader
//! today and nothing here should become the one that clears it under someone
//! else. Cartridge RAM is at most a few hundred KiB, so a front end compares
//! contents every few seconds instead, which costs nothing it can measure.

use ::core::any::Any;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::core::device::{Export, ExportId};
use crate::core::error::{Error, Result};
use crate::core::space::RamStore;

/// A device's battery-backed RAM, as a front end reaches it.
///
/// Shared as an `Arc`, holding the same [`RamStore`] the device maps — not a
/// copy — so a read is the cells as the guest left them.
#[derive(Debug)]
pub struct BatteryRam {
    store: Arc<RamStore>,
}

impl BatteryRam {
    /// The battery-backed view of `store`.
    ///
    /// `None` for an empty store: a zero-length save is not a save, and a
    /// front end that filed one would hand it to every cartridge that has
    /// none.
    #[must_use]
    pub fn new(store: Arc<RamStore>) -> Option<Arc<BatteryRam>> {
        (!store.is_empty()).then(|| Arc::new(BatteryRam { store }))
    }

    /// How many bytes the battery keeps. Never zero.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.store.len()
    }

    /// Always `false` — [`new`](BatteryRam::new) refuses an empty store. Here
    /// because a `len` without it is a lint, not because it can be true.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    /// Every byte, in the order the device addresses them: the layout of the
    /// raw `.srm` / `.sav` file other tools use for the same cartridge.
    ///
    /// # Errors
    ///
    /// [`Error::State`] if the RAM is too large for this host's address space.
    pub fn read(&self) -> Result<Vec<u8>> {
        let len = usize::try_from(self.store.len())
            .map_err(|_| Error::State("battery RAM larger than the host address space".into()))?;
        let mut out = alloc::vec![0u8; len];
        self.store
            .read_at(0, &mut out)
            .map_err(|e| Error::State(alloc::format!("battery RAM: {e}")))?;
        Ok(out)
    }

    /// Replace every byte. See the [module documentation](self) for when that
    /// is sound.
    ///
    /// # Errors
    ///
    /// [`Error::State`] if `bytes` is not exactly [`len`](BatteryRam::len)
    /// long, changing nothing: a save for a different size of RAM is a save
    /// for a different cartridge, and truncating or padding it would hand a
    /// game cells it never wrote.
    pub fn write(&self, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 != self.store.len() {
            return Err(Error::State(alloc::format!(
                "a battery save of {} byte(s) does not fit {} byte(s) of battery RAM",
                bytes.len(),
                self.store.len()
            )));
        }
        self.store
            .write_at(0, bytes)
            .map_err(|e| Error::State(alloc::format!("battery RAM: {e}")))
    }

    /// This handle as what a device publishes for
    /// [`ExportId::BATTERY_RAM`].
    #[must_use]
    pub fn export(self: &Arc<Self>) -> Export {
        Export::Opaque(Arc::clone(self) as Arc<dyn Any + Send + Sync>)
    }

    /// `which`, answered from this handle: itself when `which` is
    /// [`ExportId::BATTERY_RAM`], `None` otherwise.
    #[must_use]
    pub fn answer(self: &Arc<Self>, which: ExportId) -> Option<Export> {
        (which == ExportId::BATTERY_RAM).then(|| self.export())
    }

    /// The handle inside `export`, if that is what it carries.
    #[must_use]
    pub fn from_export(export: &Export) -> Option<Arc<BatteryRam>> {
        export.opaque()?.clone().downcast::<BatteryRam>().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::sync::AtomicU64;

    #[test]
    fn reads_and_writes_the_store_it_was_given() {
        let store = Arc::new(RamStore::new(16));
        let ram = BatteryRam::new(Arc::clone(&store)).expect("non-empty");
        assert_eq!(ram.len(), 16);
        store.write_u8(3, 0xA5).unwrap();
        assert_eq!(ram.read().unwrap()[3], 0xA5, "the live cells, not a copy");
        let image: Vec<u8> = (0..16).collect();
        ram.write(&image).unwrap();
        assert_eq!(store.read_u8(15).unwrap(), 15);
    }

    #[test]
    fn refuses_a_save_of_another_size_and_changes_nothing() {
        let store = Arc::new(RamStore::new(8));
        let ram = BatteryRam::new(Arc::clone(&store)).unwrap();
        assert!(ram.write(&[1; 7]).is_err());
        assert!(ram.write(&[1; 9]).is_err());
        assert_eq!(ram.read().unwrap(), alloc::vec![0; 8]);
    }

    #[test]
    fn an_empty_store_has_no_battery_ram() {
        assert!(BatteryRam::new(Arc::new(RamStore::new(0))).is_none());
    }

    #[test]
    fn the_export_round_trips_and_answers_only_its_own_id() {
        let ram = BatteryRam::new(Arc::new(RamStore::new(4))).unwrap();
        let export = ram.answer(ExportId::BATTERY_RAM).expect("published");
        let back = BatteryRam::from_export(&export).expect("a battery RAM");
        assert!(Arc::ptr_eq(&ram, &back));
        assert!(ram.answer(ExportId::ENTROPY_METER).is_none());
        assert!(BatteryRam::from_export(&Export::Cell(Arc::new(AtomicU64::new(0)))).is_none());
    }
}
