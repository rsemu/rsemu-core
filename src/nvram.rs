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
//! # State beside the RAM: the trailer
//!
//! Some batteries keep more than RAM. An MBC3 Game Boy cartridge's battery
//! also runs its real-time clock, and a save that dropped the clock would bring
//! a game back to a different time of day every visit. Such a device hands
//! [`BatteryRam::with_trailer`] a [`BatteryTrailer`] as well as its store: the
//! saved bytes are then the RAM, unchanged, followed by the trailer's bytes in
//! a layout the device documents. Two properties are kept on purpose:
//!
//! * **The RAM comes first and is untouched**, so the leading bytes are still
//!   the raw `.srm` / `.sav` image other tools exchange.
//! * **A RAM-only save still loads.** [`BatteryRam::write`] takes either the
//!   whole length, or exactly the RAM's length and then leaves the trailer as
//!   it stands — a save made before the trailer existed, or by a tool that
//!   never wrote one, is a save of the RAM and nothing else.
//!
//! A trailer never holds the host's time. A wall-clock reading belongs to the
//! front end, which can keep it beside the file (the file's own modification
//! time already is one); the Game Boy cartridge's notes on its clock say why
//! the machine does not catch up for time spent switched off.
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
use ::core::fmt;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::core::device::{Export, ExportId};
use crate::core::error::{Error, Result};
use crate::core::space::RamStore;

/// Battery-kept state that is not RAM, saved after it. The
/// [module documentation](self#state-beside-the-ram-the-trailer) has the
/// contract.
pub trait BatteryTrailer: Send + Sync + fmt::Debug {
    /// How many bytes the trailer is. Fixed for the device's life, and never
    /// zero.
    fn size(&self) -> u64;

    /// The trailer as it stands, exactly [`size`](BatteryTrailer::size) bytes.
    fn read(&self) -> Vec<u8>;

    /// Replace the state from `bytes`, which is exactly
    /// [`size`](BatteryTrailer::size) long.
    ///
    /// **All zeroes must be accepted**, as the state of a battery that was
    /// just fitted: a front end erases a save by writing
    /// [`BatteryRam::len`] zero bytes, and it cannot know where the RAM ends
    /// and a trailer begins.
    ///
    /// # Errors
    ///
    /// [`Error::State`] if the bytes are not a trailer this device wrote — a
    /// wrong magic, an unknown version, a field out of range — changing
    /// nothing.
    fn write(&self, bytes: &[u8]) -> Result<()>;
}

/// A device's battery-backed RAM, as a front end reaches it.
///
/// Shared as an `Arc`, holding the same [`RamStore`] the device maps — not a
/// copy — so a read is the cells as the guest left them.
#[derive(Debug)]
pub struct BatteryRam {
    store: Arc<RamStore>,
    trailer: Option<Arc<dyn BatteryTrailer>>,
}

impl BatteryRam {
    /// The battery-backed view of `store`.
    ///
    /// `None` for an empty store: a zero-length save is not a save, and a
    /// front end that filed one would hand it to every cartridge that has
    /// none.
    #[must_use]
    pub fn new(store: Arc<RamStore>) -> Option<Arc<BatteryRam>> {
        (!store.is_empty()).then(|| {
            Arc::new(BatteryRam {
                store,
                trailer: None,
            })
        })
    }

    /// The battery-backed view of `store`, with `trailer` saved after it.
    ///
    /// `store` may be empty here — an MBC3 with a clock and no RAM keeps only
    /// the clock — because the trailer is never empty, so neither is the save.
    #[must_use]
    pub fn with_trailer(store: Arc<RamStore>, trailer: Arc<dyn BatteryTrailer>) -> Arc<BatteryRam> {
        Arc::new(BatteryRam {
            store,
            trailer: Some(trailer),
        })
    }

    /// How many bytes the battery keeps, trailer included. Never zero.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.store.len() + self.trailer.as_ref().map_or(0, |t| t.size())
    }

    /// How many of those bytes are RAM: the length of the raw image, and the
    /// other length [`write`](BatteryRam::write) accepts.
    #[must_use]
    pub fn ram_len(&self) -> u64 {
        self.store.len()
    }

    /// Always `false` — neither constructor builds an empty one. Here
    /// because a `len` without it is a lint, not because it can be true.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every byte: the RAM in the order the device addresses it — the layout
    /// of the raw `.srm` / `.sav` file other tools use for the same cartridge
    /// — then the trailer, if the device has one.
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
        if let Some(trailer) = &self.trailer {
            out.extend_from_slice(&trailer.read());
        }
        Ok(out)
    }

    /// Replace every byte. See the [module documentation](self) for when that
    /// is sound.
    ///
    /// `bytes` is either [`len`](BatteryRam::len) long, replacing the RAM and
    /// the trailer, or — on a device with a trailer —
    /// [`ram_len`](BatteryRam::ram_len) long, replacing the RAM and leaving the
    /// trailer as it stands.
    ///
    /// # Errors
    ///
    /// [`Error::State`], changing nothing, if `bytes` is neither length — a
    /// save for a different size of RAM is a save for a different cartridge,
    /// and truncating or padding it would hand a game cells it never wrote —
    /// or if the trailer refuses its part.
    pub fn write(&self, bytes: &[u8]) -> Result<()> {
        let ram = self.store.len();
        let whole = bytes.len() as u64 == self.len();
        // Not when there is no RAM: an empty file is not a save of nothing.
        let ram_only = self.trailer.is_some() && ram > 0 && bytes.len() as u64 == ram;
        if !whole && !ram_only {
            return Err(Error::State(match &self.trailer {
                Some(t) => alloc::format!(
                    "a battery save of {} byte(s) fits neither {} byte(s) of battery RAM \
                     nor that plus its {}-byte trailer",
                    bytes.len(),
                    ram,
                    t.size()
                ),
                None => alloc::format!(
                    "a battery save of {} byte(s) does not fit {} byte(s) of battery RAM",
                    bytes.len(),
                    ram
                ),
            }));
        }
        // `ram` is at most `bytes.len()` here, so it fits a usize.
        let (cells, tail) = bytes.split_at(ram as usize);
        // The trailer first: it is the half that can refuse, and a refusal
        // must leave the RAM as it was too.
        if whole && let Some(trailer) = &self.trailer {
            trailer.write(tail)?;
        }
        self.store
            .write_at(0, cells)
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

    /// Four bytes that must start with `T`, or be all zeroes.
    #[derive(Debug, Default)]
    struct Tail(crate::core::sync::Mutex<[u8; 4]>);

    impl BatteryTrailer for Tail {
        fn size(&self) -> u64 {
            4
        }
        fn read(&self) -> Vec<u8> {
            self.0.lock().to_vec()
        }
        fn write(&self, bytes: &[u8]) -> Result<()> {
            if bytes[0] != b'T' && bytes.iter().any(|b| *b != 0) {
                return Err(Error::State("not a tail".into()));
            }
            self.0.lock().copy_from_slice(bytes);
            Ok(())
        }
    }

    #[test]
    fn a_trailer_follows_the_ram_and_a_ram_only_save_leaves_it_alone() {
        let store = Arc::new(RamStore::new(2));
        let ram = BatteryRam::with_trailer(Arc::clone(&store), Arc::new(Tail::default()));
        assert_eq!((ram.len(), ram.ram_len()), (6, 2));
        ram.write(&[1, 2, b'T', 7, 8, 9]).unwrap();
        assert_eq!(ram.read().unwrap(), alloc::vec![1, 2, b'T', 7, 8, 9]);

        // Exactly the RAM: the cells change, the trailer stays.
        ram.write(&[5, 6]).unwrap();
        assert_eq!(ram.read().unwrap(), alloc::vec![5, 6, b'T', 7, 8, 9]);

        // A trailer that refuses leaves the RAM as it was too.
        assert!(ram.write(&[0, 0, b'X', 0, 0, 0]).is_err());
        assert_eq!(ram.read().unwrap(), alloc::vec![5, 6, b'T', 7, 8, 9]);
        // And any other length is refused.
        assert!(ram.write(&[0; 5]).is_err());
        assert!(ram.write(&[0; 7]).is_err());
    }

    #[test]
    fn a_trailer_alone_is_a_save() {
        let ram = BatteryRam::with_trailer(Arc::new(RamStore::new(0)), Arc::new(Tail::default()));
        assert!(!ram.is_empty());
        assert_eq!(ram.len(), 4);
        ram.write(b"Tabc").unwrap();
        assert_eq!(ram.read().unwrap(), b"Tabc".to_vec());
        // With no RAM there is no RAM-only save: an empty file is not one.
        assert!(ram.write(&[]).is_err());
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
