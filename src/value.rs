//! Access widths and endianness.
//!
//! Small, but load-bearing: a big-endian device on a little-endian bus is
//! normal rather than exotic (`ROADMAP.md` §4.1), so byte order is carried
//! explicitly at every boundary instead of being assumed from the host.

use crate::core::error::BusError;

/// The width of a single guest access.
///
/// A real enum rather than a raw byte count: only these widths exist, and
/// exhaustive matching in the dispatch path is worth more than the ability to
/// invent a 3-byte access.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Width {
    /// 8 bits.
    U8,
    /// 16 bits.
    U16,
    /// 32 bits.
    U32,
    /// 64 bits.
    U64,
}

impl Width {
    /// Size of this access in bytes.
    #[inline]
    pub const fn bytes(self) -> u64 {
        match self {
            Width::U8 => 1,
            Width::U16 => 2,
            Width::U32 => 4,
            Width::U64 => 8,
        }
    }

    /// Size of this access in bits.
    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Width::U8 => 8,
            Width::U16 => 16,
            Width::U32 => 32,
            Width::U64 => 64,
        }
    }

    /// The width for a byte count, or `None` if no access is that wide.
    #[inline]
    pub const fn from_bytes(n: u64) -> Option<Self> {
        match n {
            1 => Some(Width::U8),
            2 => Some(Width::U16),
            4 => Some(Width::U32),
            8 => Some(Width::U64),
            _ => None,
        }
    }

    /// A mask with this width's low bits set.
    #[inline]
    pub const fn mask(self) -> u64 {
        match self {
            Width::U8 => 0xff,
            Width::U16 => 0xffff,
            Width::U32 => 0xffff_ffff,
            Width::U64 => u64::MAX,
        }
    }

    /// Whether `addr` is naturally aligned for this width.
    #[inline]
    pub const fn is_aligned(self, addr: u64) -> bool {
        addr.is_multiple_of(self.bytes())
    }
}

/// Byte order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Endian {
    /// Least-significant byte first.
    Little,
    /// Most-significant byte first.
    Big,
}

impl Endian {
    /// The host's byte order.
    ///
    /// Used only to decide whether a conversion is a no-op. Guest byte order is
    /// always carried explicitly and never inferred from this.
    pub const HOST: Endian = if cfg!(target_endian = "little") {
        Endian::Little
    } else {
        Endian::Big
    };

    /// Read `width` bytes from the front of `bytes` in this byte order.
    ///
    /// Returns [`BusError::BadAccess`] when the slice is too short, rather than
    /// panicking: a short buffer is a caller bug, but in the dispatch path a
    /// bus fault is more useful than an abort.
    pub fn load(self, bytes: &[u8], width: Width) -> Result<u64, BusError> {
        let n = width.bytes() as usize;
        let src = bytes.get(..n).ok_or(BusError::BadAccess)?;
        let mut v: u64 = 0;
        match self {
            Endian::Little => {
                for (i, b) in src.iter().enumerate() {
                    v |= (*b as u64) << (8 * i);
                }
            }
            Endian::Big => {
                for b in src {
                    v = (v << 8) | (*b as u64);
                }
            }
        }
        Ok(v)
    }

    /// Write the low `width` bytes of `value` into `bytes` in this byte order.
    pub fn store(self, bytes: &mut [u8], width: Width, value: u64) -> Result<(), BusError> {
        let n = width.bytes() as usize;
        let dst = bytes.get_mut(..n).ok_or(BusError::BadAccess)?;
        match self {
            Endian::Little => {
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = (value >> (8 * i)) as u8;
                }
            }
            Endian::Big => {
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = (value >> (8 * (n - 1 - i))) as u8;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
