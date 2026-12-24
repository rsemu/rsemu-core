//! Bit-band alias windows: a core's word on which addresses it turns into
//! single bits of other addresses, and the arithmetic between the two.
//!
//! # Why this exists
//!
//! An ARM M-profile part with bit-banding gives every bit of two regions of
//! its address map a word of its own in an *alias* window: an access to the
//! alias word reads or writes that one bit (Cortex-M3 TRM, DDI 0337, and
//! Cortex-M4 TRM, DDI 0439, "Bit-banding"; the regions are in the ARMv7-M
//! ARM's system address map, DDI 0403E B3.1). The alias is decoded by the
//! processor before the bus is reached, so it is not a region of any address
//! space and nothing in a machine file says it is there: only the core knows
//! whether it decodes the windows, and on a part that does not the same
//! addresses are ordinary bus addresses an SoC may have peripherals at.
//!
//! A debugger has to know. A core reports an access made through an alias
//! **at the alias address** (below), which is not the address a client
//! watching the variable gave, so a watchpoint on a byte has to be armed on,
//! and reported back from, the alias words of its bits. The stub holds a
//! `dyn Device` and depends on no CPU family, so the question needs a number
//! and a plain answer here: a core that decodes alias windows publishes one
//! [`BitBands`] as [`ExportId::BIT_BAND`], and a core that does not —
//! every device, by the trait's default — publishes nothing.
//! [`BitBands::of`] is the asking.
//!
//! # What a window means
//!
//! A [`BitBandWindow`] is three numbers: the first byte of the *region*, the
//! first byte of its *alias*, and the region's length in bytes. The alias is
//! thirty-two times as long, one word a bit:
//!
//! ```text
//! bit n (0..=7) of the byte at  region + b   is the word at   alias + b * 32 + n * 4
//! ```
//!
//! The mapping is by byte and bit number, so it does not depend on the
//! part's byte order. The core's own access to the region is of the aligned
//! word holding the byte, `byte & !3`; on a little-endian part the bit's
//! position in that word is `(byte & 3) * 8 + n`.
//!
//! An access to an alias word is an access to **one bit**:
//!
//! * a **read** returns `1` if the bit is set and `0` if it is clear, in
//!   the whole width of the access;
//! * a **write** sets the bit if bit 0 of the value written is one and
//!   clears it if that is zero, and ignores the rest of the value. The core
//!   does it as a read of the region, a change of the one bit and a write
//!   back, so whatever is mapped at the target sees a read and then a
//!   write, side effects included.
//!
//! The two low bits of an alias address select nothing: a byte or halfword
//! access inside an alias word names the same bit as the word access
//! containing it, and [`BitBands::target`] answers for all four addresses.
//!
//! # Which address an access is reported at
//!
//! A core that publishes a [`BitBands`] reports an access made through an
//! alias to its [`AccessObserver`](crate::exec::observe::AccessObserver) as **one
//! access at the alias address** — [`MemAccess::address`] is the alias
//! address the guest program used, with the kind and width of the guest's
//! own access: a store to the alias is a write and not a read, although the
//! core reads the region to make it. The region byte the bit lives in is
//! *not* reported as accessed. A consumer that wants "this byte was touched"
//! maps the record's address through [`BitBands::target`], and one that arms
//! a watch on bytes of a region adds the ranges
//! [`BitBands::alias_spans`] gives.
//!
//! [`MemAccess::address`]: crate::exec::observe::MemAccess::address
//!
//! # Why plain data
//!
//! The answer is `Copy`, holds no handle into the core, and never changes
//! while a machine runs: whether a part bit-bands is fixed when the core is
//! built. It travels as [`Export::Opaque`] like the other handles this crate
//! owns the type of ([`EntropyMeter`](crate::entropy::EntropyMeter),
//! [`BatteryRam`](crate::nvram::BatteryRam)), and is copied out of the
//! handle by the reader.

use ::core::any::Any;
use alloc::sync::Arc;

use crate::device::{Device, Export, ExportId};

/// One bit-band region and the alias window over it.
///
/// See the [module documentation](self) for what the three numbers mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BitBandWindow {
    region: u64,
    alias: u64,
    len: u64,
}

impl BitBandWindow {
    /// A window: `len` bytes of region at `region`, whose bits are the
    /// `len * 8` words at `alias`.
    ///
    /// `None` if `len` is zero, if the region or its `len * 32` bytes of
    /// alias run off the end of the address space, or if the two overlap —
    /// an alias word that was also a byte of its own region would have two
    /// meanings.
    #[must_use]
    pub const fn new(region: u64, alias: u64, len: u64) -> Option<BitBandWindow> {
        if len == 0 || region.checked_add(len - 1).is_none() {
            return None;
        }
        let Some(alias_len) = len.checked_mul(32) else {
            return None;
        };
        if alias.checked_add(alias_len - 1).is_none() {
            return None;
        }
        if overlap(region, len, alias, alias_len) {
            return None;
        }
        Some(BitBandWindow { region, alias, len })
    }

    /// The address of the region's first byte.
    #[must_use]
    pub const fn region(&self) -> u64 {
        self.region
    }

    /// The address of the alias window's first word: bit 0 of the region's
    /// first byte.
    #[must_use]
    pub const fn alias(&self) -> u64 {
        self.alias
    }

    /// The region's length in bytes. Never zero.
    #[must_use]
    pub const fn region_len(&self) -> u64 {
        self.len
    }

    /// The alias window's length in bytes: thirty-two times
    /// [`region_len`](BitBandWindow::region_len).
    #[must_use]
    pub const fn alias_len(&self) -> u64 {
        self.len * 32
    }

    /// The region's last byte.
    #[must_use]
    pub const fn region_last(&self) -> u64 {
        self.region + (self.len - 1)
    }

    /// The last byte of the alias window.
    #[must_use]
    pub const fn alias_last(&self) -> u64 {
        self.alias + (self.len * 32 - 1)
    }

    /// Whether `address` is a byte of the region.
    #[must_use]
    pub const fn in_region(&self, address: u64) -> bool {
        address >= self.region && address - self.region < self.len
    }

    /// Whether `address` is inside the alias window.
    #[must_use]
    pub const fn in_alias(&self, address: u64) -> bool {
        address >= self.alias && address - self.alias < self.len * 32
    }
}

/// Whether `[a, a + a_len)` and `[b, b + b_len)` share a byte. Both ranges
/// are non-empty and end inside the address space.
const fn overlap(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a <= b + (b_len - 1) && b <= a + (a_len - 1)
}

/// The bit-band alias windows a core decodes.
///
/// What a core publishes as [`ExportId::BIT_BAND`], and so the answer to
/// "does this core bit-band": a core without alias windows publishes
/// nothing, and there is no empty `BitBands`. The
/// [module documentation](self) has the semantics — what an access to an
/// alias word does, and which address an access observer is told.
///
/// ```
/// use rsemu_core::bitband::{BitBandWindow, BitBands};
///
/// // A Cortex-M3's two windows: a megabyte of SRAM and one of peripherals.
/// const WINDOWS: BitBands = BitBands::new(&[
///     BitBandWindow::new(0x2000_0000, 0x2200_0000, 0x10_0000).unwrap(),
///     BitBandWindow::new(0x4000_0000, 0x4200_0000, 0x10_0000).unwrap(),
/// ])
/// .unwrap();
///
/// // Bit 1 of the byte at 0x20000001.
/// assert_eq!(WINDOWS.target(0x2200_0024), Some((0x2000_0001, 1)));
/// assert_eq!(WINDOWS.alias(0x2000_0001, 1), Some(0x2200_0024));
/// // A watchpoint on that byte is also one on its eight alias words.
/// assert_eq!(
///     WINDOWS.alias_spans(0x2000_0001, 0x2000_0001),
///     [Some((0x2200_0020, 0x2200_003f)), None, None, None],
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BitBands {
    /// The first `count` are the windows; the rest are `None`.
    windows: [Option<BitBandWindow>; BitBands::MAX_WINDOWS],
    count: u8,
}

impl BitBands {
    /// The most windows one core can describe, and the length of what
    /// [`alias_spans`](BitBands::alias_spans) returns. The M-profile parts
    /// that bit-band have two.
    pub const MAX_WINDOWS: usize = 4;

    /// The windows a core decodes, in the order given.
    ///
    /// `None` if there are none or more than
    /// [`MAX_WINDOWS`](BitBands::MAX_WINDOWS), or if two of them collide:
    /// two alias windows sharing an address (an alias word would name two
    /// bits), two regions sharing a byte (a bit would have two alias words),
    /// or one window's alias over another's region (an address would be
    /// both a bit and a byte).
    #[must_use]
    pub const fn new(windows: &[BitBandWindow]) -> Option<BitBands> {
        if windows.is_empty() || windows.len() > Self::MAX_WINDOWS {
            return None;
        }
        let mut out = [None; Self::MAX_WINDOWS];
        let mut i = 0;
        while i < windows.len() {
            let w = windows[i];
            let mut j = 0;
            while j < i {
                let o = windows[j];
                if overlap(w.alias, w.alias_len(), o.alias, o.alias_len())
                    || overlap(w.region, w.len, o.region, o.len)
                    || overlap(w.alias, w.alias_len(), o.region, o.len)
                    || overlap(w.region, w.len, o.alias, o.alias_len())
                {
                    return None;
                }
                j += 1;
            }
            out[i] = Some(w);
            i += 1;
        }
        Some(BitBands {
            windows: out,
            // At most `MAX_WINDOWS`, checked above.
            count: windows.len() as u8,
        })
    }

    /// How many windows there are: one to
    /// [`MAX_WINDOWS`](BitBands::MAX_WINDOWS).
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count as usize
    }

    /// Window `index`, in the order they were given; `None` from
    /// [`count`](BitBands::count) up.
    #[must_use]
    pub const fn window(&self, index: usize) -> Option<BitBandWindow> {
        if index < Self::MAX_WINDOWS {
            self.windows[index]
        } else {
            None
        }
    }

    /// The windows, in the order they were given.
    pub fn windows(&self) -> impl Iterator<Item = BitBandWindow> + '_ {
        self.windows.iter().flatten().copied()
    }

    /// The byte and the bit in it (0 to 7) that an alias address names, or
    /// `None` if `alias` is in no alias window.
    ///
    /// The two low bits of the address are ignored, so every address inside
    /// an alias word answers as the word does. The inverse of
    /// [`alias`](BitBands::alias) for word-aligned addresses.
    #[must_use]
    pub const fn target(&self, alias: u64) -> Option<(u64, u32)> {
        let mut i = 0;
        while i < Self::MAX_WINDOWS {
            if let Some(w) = self.windows[i]
                && w.in_alias(alias)
            {
                let offset = alias - w.alias;
                return Some((w.region + offset / 32, ((offset % 32) / 4) as u32));
            }
            i += 1;
        }
        None
    }

    /// The address of the alias word for bit `bit` (0 to 7) of the byte at
    /// `byte`, or `None` if the byte is in no bit-band region or `bit` is
    /// not one a byte has. The inverse of [`target`](BitBands::target).
    #[must_use]
    pub const fn alias(&self, byte: u64, bit: u32) -> Option<u64> {
        if bit > 7 {
            return None;
        }
        let mut i = 0;
        while i < Self::MAX_WINDOWS {
            if let Some(w) = self.windows[i]
                && w.in_region(byte)
            {
                return Some(w.alias + (byte - w.region) * 32 + bit as u64 * 4);
            }
            i += 1;
        }
        None
    }

    /// The alias words of every bit of the bytes `first..=last`, as
    /// inclusive address ranges: slot `i` is window `i`'s, `None` where the
    /// bytes miss that window's region (and for every slot from
    /// [`count`](BitBands::count) up, and for all of them if `first` is
    /// above `last`).
    ///
    /// Each range runs from the first byte of the first alias word to the
    /// last byte of the last, thirty-two bytes a byte of region. It is what
    /// a watch over `first..=last` also has to cover to see the accesses a
    /// guest makes through the alias, which the core reports at the alias
    /// address.
    #[must_use]
    pub const fn alias_spans(
        &self,
        first: u64,
        last: u64,
    ) -> [Option<(u64, u64)>; BitBands::MAX_WINDOWS] {
        let mut spans = [None; Self::MAX_WINDOWS];
        let mut i = 0;
        while i < Self::MAX_WINDOWS {
            if let Some(w) = self.windows[i] {
                let lo = if first > w.region { first } else { w.region };
                let end = w.region_last();
                let hi = if last < end { last } else { end };
                if lo <= hi {
                    spans[i] = Some((
                        w.alias + (lo - w.region) * 32,
                        w.alias + (hi - w.region) * 32 + 31,
                    ));
                }
            }
            i += 1;
        }
        spans
    }

    /// These windows as what a core publishes for [`ExportId::BIT_BAND`].
    #[must_use]
    pub fn export(&self) -> Export {
        Export::Opaque(Arc::new(*self) as Arc<dyn Any + Send + Sync>)
    }

    /// `which`, answered from these windows: themselves when `which` is
    /// [`ExportId::BIT_BAND`], `None` otherwise.
    #[must_use]
    pub fn answer(&self, which: ExportId) -> Option<Export> {
        (which == ExportId::BIT_BAND).then(|| self.export())
    }

    /// The windows inside `export`, if that is what it carries.
    #[must_use]
    pub fn from_export(export: &Export) -> Option<BitBands> {
        export.opaque()?.downcast_ref::<BitBands>().copied()
    }

    /// The windows `device` decodes, asked through
    /// [`Device::export`]: `None` from anything that is not a core with
    /// bit-band alias windows.
    ///
    /// `None` is the answer "no alias here" and not "unknown": a core that
    /// decodes alias windows and does not publish them is a core to fix.
    #[must_use]
    pub fn of(device: &dyn Device) -> Option<BitBands> {
        BitBands::from_export(&device.export(ExportId::BIT_BAND)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEG: u64 = 0x10_0000;
    const SRAM: BitBandWindow = BitBandWindow::new(0x2000_0000, 0x2200_0000, MEG).unwrap();
    const PERIPH: BitBandWindow = BitBandWindow::new(0x4000_0000, 0x4200_0000, MEG).unwrap();
    const M3: BitBands = BitBands::new(&[SRAM, PERIPH]).unwrap();

    #[test]
    fn a_window_knows_its_edges() {
        assert_eq!(SRAM.region(), 0x2000_0000);
        assert_eq!(SRAM.alias(), 0x2200_0000);
        assert_eq!(SRAM.region_len(), MEG);
        assert_eq!(SRAM.alias_len(), 32 * MEG);
        assert_eq!(SRAM.region_last(), 0x200f_ffff);
        assert_eq!(SRAM.alias_last(), 0x23ff_ffff);
        assert!(SRAM.in_region(0x2000_0000) && SRAM.in_region(0x200f_ffff));
        assert!(!SRAM.in_region(0x1fff_ffff) && !SRAM.in_region(0x2010_0000));
        assert!(SRAM.in_alias(0x2200_0000) && SRAM.in_alias(0x23ff_ffff));
        assert!(!SRAM.in_alias(0x21ff_ffff) && !SRAM.in_alias(0x2400_0000));
    }

    #[test]
    fn a_window_that_makes_no_sense_is_refused() {
        assert!(BitBandWindow::new(0x2000_0000, 0x2200_0000, 0).is_none());
        // The region runs off the end.
        assert!(BitBandWindow::new(u64::MAX - 1, 0, 3).is_none());
        // Thirty-two times the length does not fit.
        assert!(BitBandWindow::new(0, 0x1000, u64::MAX / 16).is_none());
        // The alias runs off the end.
        assert!(BitBandWindow::new(0, u64::MAX - 62, 2).is_none());
        // The alias lies over its own region.
        assert!(BitBandWindow::new(0x1000, 0x1000, 0x10).is_none());
        assert!(BitBandWindow::new(0x1100, 0x1000, 0x10).is_none());
        // Up against the top of the address space, and against each other.
        let top = BitBandWindow::new(0, u64::MAX - 63, 2).expect("fits exactly");
        assert_eq!(top.alias_last(), u64::MAX);
        assert!(BitBandWindow::new(0x1000, 0x1010, 0x10).is_some());
        assert!(BitBandWindow::new(0x1200, 0x1000, 0x10).is_some());
    }

    #[test]
    fn a_set_that_collides_is_refused() {
        assert!(BitBands::new(&[]).is_none());
        assert_eq!(BitBands::new(&[SRAM]).unwrap().count(), 1);
        // The same alias for two regions, and the same region twice.
        let other = BitBandWindow::new(0x3000_0000, 0x23f0_0000, MEG).unwrap();
        assert!(BitBands::new(&[SRAM, other]).is_none());
        let again = BitBandWindow::new(0x200f_0000, 0x6000_0000, MEG).unwrap();
        assert!(BitBands::new(&[SRAM, again]).is_none());
        // One window's alias over the other's region, either way round.
        let over = BitBandWindow::new(0x2300_0000, 0x7000_0000, MEG).unwrap();
        assert!(BitBands::new(&[SRAM, over]).is_none());
        assert!(BitBands::new(&[over, SRAM]).is_none());
        // Four fit, five do not.
        let w = |n: u64| BitBandWindow::new(n << 32, (n << 32) + 0x1000_0000, MEG).unwrap();
        assert_eq!(BitBands::new(&[w(1), w(2), w(3), w(4)]).unwrap().count(), 4);
        assert!(BitBands::new(&[w(1), w(2), w(3), w(4), w(5)]).is_none());
    }

    #[test]
    fn windows_come_back_in_order() {
        assert_eq!(M3.count(), 2);
        assert_eq!(M3.window(0), Some(SRAM));
        assert_eq!(M3.window(1), Some(PERIPH));
        assert_eq!(M3.window(2), None);
        assert_eq!(M3.window(usize::MAX), None);
        assert!(M3.windows().eq([SRAM, PERIPH]));
    }

    #[test]
    fn an_alias_word_names_a_bit_of_a_byte() {
        assert_eq!(M3.target(0x2200_0000), Some((0x2000_0000, 0)));
        assert_eq!(M3.target(0x2200_0024), Some((0x2000_0001, 1)));
        assert_eq!(M3.target(0x2200_001c), Some((0x2000_0000, 7)));
        assert_eq!(M3.target(0x4200_0020), Some((0x4000_0001, 0)));
        // The last word of each window is bit 7 of the region's last byte.
        assert_eq!(M3.target(0x23ff_fffc), Some((0x200f_ffff, 7)));
        assert_eq!(M3.target(0x43ff_ffff), Some((0x400f_ffff, 7)));
        // The low two bits select nothing.
        for low in 0..4 {
            assert_eq!(M3.target(0x2200_0024 + low), Some((0x2000_0001, 1)));
        }
        // Outside: just below, just above, the regions themselves.
        for outside in [
            0,
            0x21ff_ffff,
            0x2400_0000,
            0x41ff_ffff,
            0x4400_0000,
            0x2000_0000,
            0x4000_0000,
            u64::MAX,
        ] {
            assert_eq!(M3.target(outside), None, "{outside:#x}");
        }
    }

    #[test]
    fn a_bit_of_a_byte_has_one_alias_word() {
        assert_eq!(M3.alias(0x2000_0000, 0), Some(0x2200_0000));
        assert_eq!(M3.alias(0x2000_0001, 1), Some(0x2200_0024));
        assert_eq!(M3.alias(0x200f_ffff, 7), Some(0x23ff_fffc));
        assert_eq!(M3.alias(0x4000_0001, 0), Some(0x4200_0020));
        assert_eq!(M3.alias(0x2000_0000, 8), None, "a byte has eight bits");
        assert_eq!(M3.alias(0x2000_0000, u32::MAX), None);
        for outside in [0x1fff_ffff, 0x2010_0000, 0x2200_0000, 0x4010_0000, u64::MAX] {
            assert_eq!(M3.alias(outside, 0), None, "{outside:#x}");
        }
    }

    #[test]
    fn target_and_alias_round_trip() {
        for w in M3.windows() {
            for byte in [
                w.region(),
                w.region() + 1,
                w.region() + 0x1234,
                w.region_last() - 1,
                w.region_last(),
            ] {
                for bit in 0..8 {
                    let word = M3.alias(byte, bit).expect("in a region");
                    assert!(w.in_alias(word) && word.is_multiple_of(4));
                    assert_eq!(M3.target(word), Some((byte, bit)));
                }
            }
            for word in [
                w.alias(),
                w.alias() + 4,
                w.alias() + 0x12_3454,
                w.alias_last() - 3,
            ] {
                let (byte, bit) = M3.target(word).expect("in an alias");
                assert!(w.in_region(byte) && bit < 8);
                assert_eq!(M3.alias(byte, bit), Some(word));
            }
        }
    }

    #[test]
    fn spans_cover_the_alias_words_of_a_byte_range() {
        // One byte: its eight words.
        assert_eq!(
            M3.alias_spans(0x2000_0001, 0x2000_0001),
            [Some((0x2200_0020, 0x2200_003f)), None, None, None]
        );
        // A word in the peripheral region.
        assert_eq!(
            M3.alias_spans(0x4000_0010, 0x4000_0013),
            [None, Some((0x4200_0200, 0x4200_027f)), None, None]
        );
        // A range that starts below a region and ends in it, and one that
        // runs out of the top, are cut to the region.
        assert_eq!(
            M3.alias_spans(0x1fff_fff0, 0x2000_0000)[0],
            Some((0x2200_0000, 0x2200_001f))
        );
        assert_eq!(
            M3.alias_spans(0x200f_ffff, 0x2fff_ffff)[0],
            Some((0x23ff_ffe0, 0x23ff_ffff))
        );
        // Everything: both windows whole.
        assert_eq!(
            M3.alias_spans(0, u64::MAX),
            [
                Some((SRAM.alias(), SRAM.alias_last())),
                Some((PERIPH.alias(), PERIPH.alias_last())),
                None,
                None
            ]
        );
        // Beside the regions, in the alias itself, and an empty range.
        assert_eq!(M3.alias_spans(0x1000_0000, 0x1fff_ffff), [None; 4]);
        assert_eq!(M3.alias_spans(0x2010_0000, 0x3fff_ffff), [None; 4]);
        assert_eq!(M3.alias_spans(0x2200_0000, 0x2200_0003), [None; 4]);
        assert_eq!(M3.alias_spans(0x2000_0004, 0x2000_0003), [None; 4]);
    }

    #[test]
    fn every_word_of_a_span_names_a_byte_of_the_range() {
        let (first, last) = (0x2000_0ffe, 0x2000_1001);
        let (lo, hi) = M3.alias_spans(first, last)[0].expect("in the SRAM region");
        assert_eq!(hi - lo + 1, (last - first + 1) * 32);
        for address in lo..=hi {
            let (byte, _) = M3.target(address).expect("an alias address");
            assert!((first..=last).contains(&byte));
        }
        assert_eq!(M3.target(lo - 1).map(|t| t.0), Some(first - 1));
        assert_eq!(M3.target(hi + 1).map(|t| t.0), Some(last + 1));
    }

    #[test]
    fn a_window_at_the_top_of_the_address_space_does_not_overflow() {
        let top = BitBandWindow::new(0x1000, u64::MAX - 63, 2).unwrap();
        let bands = BitBands::new(&[top]).unwrap();
        assert_eq!(bands.target(u64::MAX), Some((0x1001, 7)));
        assert_eq!(bands.alias(0x1001, 7), Some(u64::MAX - 3));
        assert_eq!(
            bands.alias_spans(0, u64::MAX)[0],
            Some((u64::MAX - 63, u64::MAX))
        );
    }

    #[test]
    fn it_travels_as_an_export() {
        let export = M3.export();
        assert_eq!(BitBands::from_export(&export), Some(M3));
        assert!(M3.answer(ExportId::BIT_BAND).is_some());
        assert!(M3.answer(ExportId::BATTERY_RAM).is_none());
        // Another opaque handle, and another shape, are not windows.
        let other = Export::Opaque(Arc::new(7u32) as Arc<dyn Any + Send + Sync>);
        assert_eq!(BitBands::from_export(&other), None);
        let cell = Export::Cell(Arc::new(crate::sync::AtomicU64::new(0)));
        assert_eq!(BitBands::from_export(&cell), None);
    }
}
