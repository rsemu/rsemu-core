//! What guest RAM itself costs: one `RamStore` read, write, burst copy and
//! fill, with nothing above it.
//!
//! `benches/space_access.rs` times an access through the address space, where
//! the store is one term among the guard, the dispatch and the checks. This
//! one times the store alone — the cells, their bounds check and the dirty
//! bit — so that a change to how the bytes are held can be priced before it is
//! asked to show through a whole core.
//!
//! # The cases
//!
//! * **`read` / `write`** — [`RamStore::read_value`] and
//!   [`RamStore::write_value`] at 1, 2, 4 and 8 bytes, little-endian. `aligned`
//!   is a naturally aligned offset and `unaligned` is one byte past it; `seq`
//!   walks a 16 KiB window upwards and `rand` takes its offsets from a
//!   precomputed table over the same window, which is inside the host's
//!   first-level cache, so what is measured is the access and not the host's
//!   cache hierarchy.
//! * **`read be` / `write be`** — the four-byte aligned random case in
//!   big-endian order, which is a 68000's or a big-endian ARM's RAM.
//! * **`span read`** — the same loads through a [`DirectSpan`], which is how an
//!   interpreter's fetch reaches the store once its lookup is cached.
//! * **`copy 64`** — [`RamStore::read_at`] of 64 bytes into a buffer and
//!   [`RamStore::write_at`] of it somewhere else: a DMA burst, a virtqueue
//!   descriptor chain, a `memcpy` a device makes.
//! * **`fill`** — [`RamStore::fill`] of 1 MiB and of 64 MiB, in three states:
//!   `fresh zero` zeroes a store nobody has written (a board's power-on reset,
//!   and a new store per run so the pages really are untouched), `same` fills
//!   resident memory with the value it already holds, and `change` alternates
//!   two values so every byte is rewritten.
//!
//! Dirty tracking is not switchable — the write path is the only place a dirty
//! bit can be recorded — so every `write` case includes
//! [`RamStore::mark_dirty`] in its steady state, the bit already set.
//!
//! # Reading the numbers
//!
//! Each case is timed `--runs` times (default 7) and reported as the median
//! with the minimum and maximum beside it; the cases are interleaved run by
//! run so that a noisy neighbour lands on all of them rather than one.
//!
//! ```text
//! cargo bench --bench ram_cells
//! cargo bench --bench ram_cells -- --runs 11 --case "read 4"
//! cargo bench --bench ram_cells -- --smoke             # CI: does it still work
//! ```
//!
//! # Host instructions
//!
//! `--count <case> --ops <n>` runs exactly one case — the first whose name
//! contains the text — for exactly `n` operations, untimed, and exits. Run it
//! under callgrind at two values of `n` and divide the difference in `Ir` by
//! the difference in `n`: the set-up cancels and what is left is the host
//! instructions one operation costs, loop overhead included. For a fill, `n`
//! is how many fills follow one set-up, so the difference is whole fills.
//!
//! ```text
//! cargo bench --bench ram_cells --no-run        # prints the executable's path
//! valgrind --tool=callgrind --callgrind-out-file=/dev/null \
//!     <that path> --count "read 4 aligned rand" --ops 1000000
//! ```
//!
//! **`cargo bench` only**: a debug build measures the bounds checks.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use rsemu_core::space::{AddressSpace, DirectSpan, Perms, RamStore, Region};
use rsemu_core::value::{Endian, Width};

/// The window every access case stays inside: 16 KiB, a third of a typical
/// first-level data cache.
const WINDOW: u64 = 16 << 10;

/// How many offsets the random table holds. A power of two, because the index
/// is a mask.
const TABLE: usize = 4096;

const MIB: u64 = 1 << 20;

/// What the access cases share.
struct Ctx {
    ram: Arc<RamStore>,
    span: DirectSpan,
    /// Random multiples of eight in `[0, WINDOW - 16)`, so that one byte past
    /// any of them is still an eight-byte access inside the window.
    table: Vec<u64>,
}

/// A 64-bit xorshift: the offsets have to be the same on every run and on
/// every host, and nothing here needs them to be good.
fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

impl Ctx {
    fn new() -> Ctx {
        let ram = Arc::new(RamStore::new(MIB));
        for i in 0..WINDOW {
            ram.write_u8(i, (i as u8).wrapping_mul(31) ^ (i >> 8) as u8)
                .expect("in range");
        }
        let space = AddressSpace::new("mem", 32);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("an empty space maps anything");
        let span = space
            .direct_span(0, WINDOW, Perms::READ)
            .expect("plain RAM is direct");
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let table = (0..TABLE)
            .map(|_| (xorshift(&mut state) % ((WINDOW - 16) / 8)) * 8)
            .collect();
        Ctx { ram, span, table }
    }

    /// The `i`th sequential offset: every eighth byte of the window, wrapping.
    #[inline(always)]
    fn seq(i: u64) -> u64 {
        (i * 8) & (WINDOW - 16)
    }

    /// The `i`th random offset.
    #[inline(always)]
    fn rand(&self, i: u64) -> u64 {
        self.table[i as usize & (TABLE - 1)]
    }
}

/// One access case: run `ops` operations and return something that depends on
/// every one of them.
type Case = fn(&Ctx, u64) -> u64;

/// A read case. One function per case, never inlined into the driver, so each
/// is the loop a caller with a constant width would have and nothing else.
macro_rules! read_case {
    ($name:ident, $width:expr, $endian:expr, $skew:expr, $off:ident) => {
        #[inline(never)]
        fn $name(c: &Ctx, ops: u64) -> u64 {
            let mut sum = 0u64;
            for i in 0..ops {
                let off = offset!(c, i, $off) + $skew;
                sum = sum.wrapping_add(
                    c.ram
                        .read_value(black_box(off), $width, $endian)
                        .expect("in range"),
                );
            }
            sum
        }
    };
}

/// A write case, as [`read_case`].
macro_rules! write_case {
    ($name:ident, $width:expr, $endian:expr, $skew:expr, $off:ident) => {
        #[inline(never)]
        fn $name(c: &Ctx, ops: u64) -> u64 {
            for i in 0..ops {
                let off = offset!(c, i, $off) + $skew;
                c.ram
                    .write_value(black_box(off), $width, i, $endian)
                    .expect("in range");
            }
            c.ram.read_u8(0).map_or(0, u64::from)
        }
    };
}

/// A read through the [`DirectSpan`].
macro_rules! span_case {
    ($name:ident, $width:expr, $skew:expr, $off:ident) => {
        #[inline(never)]
        fn $name(c: &Ctx, ops: u64) -> u64 {
            let mut sum = 0u64;
            for i in 0..ops {
                let off = offset!(c, i, $off) + $skew;
                sum = sum.wrapping_add(
                    c.span
                        .read_value(black_box(off), $width)
                        .expect("inside the span"),
                );
            }
            sum
        }
    };
}

macro_rules! offset {
    ($c:ident, $i:ident, seq) => {
        Ctx::seq($i)
    };
    ($c:ident, $i:ident, rand) => {
        $c.rand($i)
    };
}

const LE: Endian = Endian::Little;
const BE: Endian = Endian::Big;

read_case!(r1_seq, Width::U8, LE, 0, seq);
read_case!(r1_rand, Width::U8, LE, 0, rand);
read_case!(r2_a_seq, Width::U16, LE, 0, seq);
read_case!(r2_u_seq, Width::U16, LE, 1, seq);
read_case!(r2_a_rand, Width::U16, LE, 0, rand);
read_case!(r2_u_rand, Width::U16, LE, 1, rand);
read_case!(r4_a_seq, Width::U32, LE, 0, seq);
read_case!(r4_u_seq, Width::U32, LE, 1, seq);
read_case!(r4_a_rand, Width::U32, LE, 0, rand);
read_case!(r4_u_rand, Width::U32, LE, 1, rand);
read_case!(r8_a_seq, Width::U64, LE, 0, seq);
read_case!(r8_u_seq, Width::U64, LE, 1, seq);
read_case!(r8_a_rand, Width::U64, LE, 0, rand);
read_case!(r8_u_rand, Width::U64, LE, 1, rand);
read_case!(r4_be, Width::U32, BE, 0, rand);

write_case!(w1_seq, Width::U8, LE, 0, seq);
write_case!(w1_rand, Width::U8, LE, 0, rand);
write_case!(w2_a_seq, Width::U16, LE, 0, seq);
write_case!(w2_u_seq, Width::U16, LE, 1, seq);
write_case!(w2_a_rand, Width::U16, LE, 0, rand);
write_case!(w2_u_rand, Width::U16, LE, 1, rand);
write_case!(w4_a_seq, Width::U32, LE, 0, seq);
write_case!(w4_u_seq, Width::U32, LE, 1, seq);
write_case!(w4_a_rand, Width::U32, LE, 0, rand);
write_case!(w4_u_rand, Width::U32, LE, 1, rand);
write_case!(w8_a_seq, Width::U64, LE, 0, seq);
write_case!(w8_u_seq, Width::U64, LE, 1, seq);
write_case!(w8_a_rand, Width::U64, LE, 0, rand);
write_case!(w8_u_rand, Width::U64, LE, 1, rand);
write_case!(w4_be, Width::U32, BE, 0, rand);

span_case!(s1_rand, Width::U8, 0, rand);
span_case!(s2_rand, Width::U16, 0, rand);
span_case!(s4_rand, Width::U32, 0, rand);
span_case!(s4_u_rand, Width::U32, 1, rand);
span_case!(s8_rand, Width::U64, 0, rand);

/// A 64-byte burst: out of the window into a buffer, and back in elsewhere.
#[inline(never)]
fn copy64(c: &Ctx, ops: u64) -> u64 {
    let mut buf = [0u8; 64];
    for i in 0..ops {
        let from = (i * 64) & (WINDOW / 2 - 64);
        let to = WINDOW / 2 + ((i * 64 + 128) & (WINDOW / 2 - 64));
        c.ram.read_at(black_box(from), &mut buf).expect("in range");
        c.ram.write_at(black_box(to), &buf).expect("in range");
    }
    u64::from(buf[0])
}

/// The same burst from and to offsets that are not word aligned.
#[inline(never)]
fn copy64_unaligned(c: &Ctx, ops: u64) -> u64 {
    let mut buf = [0u8; 64];
    for i in 0..ops {
        let from = ((i * 64) & (WINDOW / 2 - 128)) + 3;
        let to = WINDOW / 2 + ((i * 64 + 128) & (WINDOW / 2 - 128)) + 5;
        c.ram.read_at(black_box(from), &mut buf).expect("in range");
        c.ram.write_at(black_box(to), &buf).expect("in range");
    }
    u64::from(buf[0])
}

/// Every access case, by the name the table prints.
const CASES: &[(&str, Case)] = &[
    ("read 1 seq", r1_seq),
    ("read 1 rand", r1_rand),
    ("read 2 aligned seq", r2_a_seq),
    ("read 2 unaligned seq", r2_u_seq),
    ("read 2 aligned rand", r2_a_rand),
    ("read 2 unaligned rand", r2_u_rand),
    ("read 4 aligned seq", r4_a_seq),
    ("read 4 unaligned seq", r4_u_seq),
    ("read 4 aligned rand", r4_a_rand),
    ("read 4 unaligned rand", r4_u_rand),
    ("read 8 aligned seq", r8_a_seq),
    ("read 8 unaligned seq", r8_u_seq),
    ("read 8 aligned rand", r8_a_rand),
    ("read 8 unaligned rand", r8_u_rand),
    ("read be 4 aligned rand", r4_be),
    ("write 1 seq", w1_seq),
    ("write 1 rand", w1_rand),
    ("write 2 aligned seq", w2_a_seq),
    ("write 2 unaligned seq", w2_u_seq),
    ("write 2 aligned rand", w2_a_rand),
    ("write 2 unaligned rand", w2_u_rand),
    ("write 4 aligned seq", w4_a_seq),
    ("write 4 unaligned seq", w4_u_seq),
    ("write 4 aligned rand", w4_a_rand),
    ("write 4 unaligned rand", w4_u_rand),
    ("write 8 aligned seq", w8_a_seq),
    ("write 8 unaligned seq", w8_u_seq),
    ("write 8 aligned rand", w8_a_rand),
    ("write 8 unaligned rand", w8_u_rand),
    ("write be 4 aligned rand", w4_be),
    ("span read 1 rand", s1_rand),
    ("span read 2 aligned rand", s2_rand),
    ("span read 4 aligned rand", s4_rand),
    ("span read 4 unaligned rand", s4_u_rand),
    ("span read 8 aligned rand", s8_rand),
    ("copy 64 aligned", copy64),
    ("copy 64 unaligned", copy64_unaligned),
];

/// The three states a fill finds its memory in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FillKind {
    /// Zeroes over a store nobody has written.
    FreshZero,
    /// The value the memory already holds, over resident pages.
    Same,
    /// A value it does not hold, so every byte is stored.
    Change,
}

const FILLS: &[(&str, FillKind, u64)] = &[
    ("fill 1 MiB fresh zero", FillKind::FreshZero, MIB),
    ("fill 1 MiB same", FillKind::Same, MIB),
    ("fill 1 MiB change", FillKind::Change, MIB),
    ("fill 64 MiB fresh zero", FillKind::FreshZero, 64 * MIB),
    ("fill 64 MiB same", FillKind::Same, 64 * MIB),
    ("fill 64 MiB change", FillKind::Change, 64 * MIB),
];

/// A store in the state `kind` wants, and the value the timed fill will use.
///
/// `round` alternates the value of a [`FillKind::Change`], so that each timed
/// fill meets memory holding the other one.
fn fill_setup(kind: FillKind, len: u64, round: u64) -> (RamStore, u8) {
    let ram = RamStore::new(len);
    match kind {
        FillKind::FreshZero => (ram, 0),
        FillKind::Same => {
            ram.fill(0, len, 0xa5).expect("in range");
            (ram, 0xa5)
        }
        FillKind::Change => {
            let (old, new) = if round & 1 == 0 {
                (0x5a, 0xa5)
            } else {
                (0xa5, 0x5a)
            };
            ram.fill(0, len, old).expect("in range");
            (ram, new)
        }
    }
}

/// One fill, on its own so a profile names it.
#[inline(never)]
fn fill_once(ram: &RamStore, len: u64, value: u8) {
    ram.fill(0, black_box(len), black_box(value))
        .expect("in range");
}

/// What a fill left behind, sampled: the benchmark must not report a fast
/// fill that did not fill.
fn fill_check(ram: &RamStore, len: u64, value: u8) {
    for at in [0, 1, len / 2 + 3, len - 1] {
        assert_eq!(ram.read_u8(at), Ok(value), "fill left byte {at:#x} alone");
    }
    assert!(ram.is_page_dirty(0) && ram.is_page_dirty((len - 1) >> 12));
}

fn median(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    (samples[n / 2], samples[0], samples[n - 1])
}

/// The `--count` mode: one case, an exact number of operations, no clock.
fn count(name: &str, ops: u64) {
    let c = Ctx::new();
    if let Some((label, f)) = CASES.iter().find(|(label, _)| label.contains(name)) {
        let v = f(&c, ops);
        println!("{label}: {ops} operations ({v:#x})");
        return;
    }
    if let Some(&(label, kind, len)) = FILLS.iter().find(|(label, _, _)| label.contains(name)) {
        // The set-up of a fill is a fill, and bigger than the thing measured,
        // so `ops` here is how many timed fills follow *one* set-up: the
        // difference between two runs is then whole fills and nothing else.
        // A fresh store stays fresh under a zero fill that stores nothing, and
        // a changing one alternates its value.
        let (ram, mut value) = fill_setup(kind, len, 0);
        for _ in 0..ops {
            fill_once(&ram, len, value);
            fill_check(&ram, len, value);
            if kind == FillKind::Change {
                value ^= 0xff;
            }
        }
        println!("{label}: {ops} fills of {len} bytes");
        return;
    }
    eprintln!("no case named like {name:?}");
    std::process::exit(2);
}

fn main() {
    let mut runs = 7usize;
    let mut ops = 1u64 << 22;
    let mut case: Option<String> = None;
    let mut counted: Option<String> = None;
    let mut smoke = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--runs" => runs = args.next().and_then(|v| v.parse().ok()).unwrap_or(runs),
            "--ops" => ops = args.next().and_then(|v| v.parse().ok()).unwrap_or(ops),
            "--case" => case = args.next(),
            "--count" => counted = args.next(),
            "--smoke" => {
                smoke = true;
                runs = 1;
                ops = 1 << 12;
            }
            // `cargo bench` passes `--bench`; nothing else is recognised.
            _ => {}
        }
    }
    if let Some(name) = counted {
        count(&name, ops);
        return;
    }
    let runs = runs.max(1);
    println!("rsemu guest-RAM cell benchmark");
    println!(
        "  profile   {}",
        if cfg!(debug_assertions) {
            "debug assertions ON: these numbers mean nothing"
        } else {
            "optimised, debug assertions off"
        }
    );
    println!("  runs      {runs}, {ops} operations per access case");
    println!();
    let want = |name: &str| case.as_deref().is_none_or(|c| name.contains(c));

    let c = Ctx::new();
    let picked: Vec<&(&str, Case)> = CASES.iter().filter(|(n, _)| want(n)).collect();
    let mut samples: Vec<Vec<f64>> = picked.iter().map(|_| Vec::with_capacity(runs)).collect();
    // One untimed pass first: the window is faulted in and every page the
    // write cases touch already has its dirty bit, which is the steady state.
    for (_, f) in &picked {
        black_box(f(&c, 1 << 12));
    }
    for _ in 0..runs {
        for ((_, f), s) in picked.iter().zip(&mut samples) {
            let t = Instant::now();
            black_box(f(&c, ops));
            s.push(t.elapsed().as_nanos() as f64 / ops as f64);
        }
    }
    if !picked.is_empty() {
        println!("  {:<28} {:>9} {:>9} {:>9}", "case", "ns/op", "min", "max");
        for ((name, _), s) in picked.iter().zip(&mut samples) {
            let (med, min, max) = median(s);
            println!("  {name:<28} {med:>9.3} {min:>9.3} {max:>9.3}");
        }
        println!();
    }

    let fills: Vec<&(&str, FillKind, u64)> = FILLS
        .iter()
        .filter(|(n, _, len)| want(n) && !(smoke && *len > MIB))
        .collect();
    let mut samples: Vec<Vec<f64>> = fills.iter().map(|_| Vec::with_capacity(runs)).collect();
    for round in 0..runs as u64 {
        for (&&(_, kind, len), s) in fills.iter().zip(&mut samples) {
            let (ram, value) = fill_setup(kind, len, round);
            let t = Instant::now();
            fill_once(&ram, len, value);
            s.push(t.elapsed().as_nanos() as f64);
            fill_check(&ram, len, value);
        }
    }
    if !fills.is_empty() {
        println!(
            "  {:<28} {:>9} {:>9} {:>9} {:>9}",
            "case", "ms", "min", "max", "ns/byte"
        );
        for (&&(name, _, len), s) in fills.iter().zip(&mut samples) {
            let (med, min, max) = median(s);
            println!(
                "  {name:<28} {:>9.3} {:>9.3} {:>9.3} {:>9.4}",
                med / 1e6,
                min / 1e6,
                max / 1e6,
                med / len as f64
            );
        }
    }
}
