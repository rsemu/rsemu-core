//! The deterministic stream a device draws "random" bytes from.
//!
//! # Why this is in `core/`
//!
//! `CLAUDE.md` says any non-deterministic input crossing into the machine goes
//! through the record/replay seam or it is a determinism bug, and
//! [`core::record`](crate::core::record)'s own table answers the entropy row
//! with *"already deterministic: `virtio-rng` is a seeded SplitMix64"*. That
//! is the right answer — a seed is not an input arriving at an instant, it is
//! part of the machine's **initial state**, so it is configuration rather than
//! something to log — but it had been written once, inside one device, and the
//! second device that needed it (`st.rng`) would have been the second copy of
//! the algorithm and the second set of determinism claims to check.
//!
//! So the generator lives here, unconditionally, next to the other framework
//! facts about reproducibility. It is four lines of arithmetic; what it is
//! really carrying is the *contract* below.
//!
//! # The contract
//!
//! 1. A stream is a pure function of its seed. The same machine file run twice
//!    produces the same bytes and the same state hash.
//! 2. A generator's **position** is architectural state. It is saved and
//!    restored, so a snapshot taken mid-stream resumes mid-stream rather than
//!    replaying numbers a guest has already consumed.
//! 3. A device does **not** use its seed property directly. It mixes it with
//!    its own instance path through [`derive_seed`], so two instances of one
//!    class on one board draw different streams without anybody having to
//!    write a second number into the machine file.
//! 4. None of this is a security primitive, and a guest that needs
//!    unpredictable bytes must not get them from an emulator whose whole
//!    purpose is that it does the same thing twice.
//!
//! # The generator
//!
//! SplitMix64, from Steele, Lea and Flood, *Fast Splittable Pseudorandom
//! Number Generators* (OOPSLA 2014), §4. A published algorithm, with good
//! enough statistical properties for this and no claim to be more.

use crate::core::error::Result;
use crate::core::state::{ChunkReader, ChunkWriter, Sink, Source};

/// SplitMix64's golden-ratio increment.
const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// FNV-1a's 64-bit offset basis, for [`derive_seed`]'s path hash.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a's 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// SplitMix64's finalizing mix, which is also what makes [`derive_seed`] spread
/// two neighbouring seeds apart.
#[inline]
const fn mix(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The seed one device instance draws from, given the board's seed.
///
/// A board declares **one** number — `param seed = 1`, handed to every device
/// that needs it — and each instance still gets a stream of its own, because
/// the instance path goes into the mix. That path is the snapshot chunk key
/// ([`RealizeCtx::path`](crate::core::device::RealizeCtx::path)), so it is
/// stable for the life of the machine and a restored snapshot derives the same
/// number.
///
/// Deriving rather than using `seed` directly is what stops two `st.rng`
/// objects on one board from handing the guest the same words twice — a bug
/// that looks like working hardware right up until firmware compares them.
#[must_use]
pub fn derive_seed(seed: u64, path: &str) -> u64 {
    let mut hash = FNV_OFFSET;
    for byte in path.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    mix(seed ^ hash)
}

/// The `n`th draw (counting from zero) of [`Stream::new`]`(seed)`, without
/// the stream: the same number `n` calls to [`Stream::next_u64`] followed by
/// one more would return, in constant time.
///
/// What a consumer wants when the *position* is an address rather than a
/// count — a RAM's power-on content, where word `n` of the pattern belongs at
/// byte `8 * n` whichever order the words are written in. SplitMix64's state
/// is a Weyl sequence, so the `n`th state is one multiply away
/// (Steele, Lea and Flood, §4).
#[inline]
#[must_use]
pub const fn draw(seed: u64, n: u64) -> u64 {
    mix(seed.wrapping_add(GAMMA.wrapping_mul(n.wrapping_add(1))))
}

/// A seeded, snapshot-able stream of bytes.
///
/// The position is the whole state: `Stream::new(s)` and a `Stream` restored
/// from a snapshot of a `Stream::new(s)` that has produced nothing are the same
/// object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stream {
    /// What the stream was started from, so [`Stream::rewind`] can go back.
    seed: u64,
    /// The generator's position.
    state: u64,
}

impl Stream {
    /// A stream started from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Stream {
        Stream { seed, state: seed }
    }

    /// The seed this stream was started from.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Put the stream back to its seed, as a device reset does.
    ///
    /// A reset-and-rerun then produces the same numbers, which is what makes
    /// the reset path reproducible rather than merely deterministic-ish.
    pub const fn rewind(&mut self) {
        self.state = self.seed;
    }

    /// The next sixty-four bits (Steele, Lea and Flood, §4).
    #[inline]
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        mix(self.state)
    }

    /// Move on by `n` draws without computing them: what a generator that
    /// overwrote `n` words nobody read has consumed. The same position as `n`
    /// calls to [`Stream::next_u64`], in constant time — the generator's
    /// state is a Weyl sequence, so `n` steps are one multiply.
    #[inline]
    pub const fn skip(&mut self, n: u64) {
        self.state = self.state.wrapping_add(GAMMA.wrapping_mul(n));
    }

    /// The next thirty-two bits — the low half of [`Stream::next_u64`].
    ///
    /// A 32-bit draw consumes a whole 64-bit step rather than handing out the
    /// two halves of one, so a device's word count and its stream position stay
    /// in step and a snapshot has one number to carry.
    #[inline]
    pub const fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    /// Fill `dst`, continuing across calls.
    pub fn fill(&mut self, dst: &mut [u8]) {
        for piece in dst.chunks_mut(8) {
            let word = self.next_u64().to_le_bytes();
            piece.copy_from_slice(&word[..piece.len()]);
        }
    }

    /// Write the position into a snapshot.
    ///
    /// The seed is **not** written: it comes from the machine description, so a
    /// snapshot that carried it could restore a stream the board no longer
    /// describes.
    ///
    /// # Errors
    ///
    /// Whatever the writer reports.
    pub fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        w.write_u64(self.state)
    }

    /// Read the position back.
    ///
    /// # Errors
    ///
    /// Whatever the reader reports.
    pub fn load(&mut self, r: &mut ChunkReader<'_>) -> Result<()> {
        self.state = r.read_u64()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
