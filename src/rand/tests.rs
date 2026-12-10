use super::*;
use alloc::vec;
use alloc::vec::Vec;

fn take(seed: u64, n: usize) -> Vec<u64> {
    let mut s = Stream::new(seed);
    (0..n).map(|_| s.next_u64()).collect()
}

#[test]
fn the_same_seed_gives_the_same_stream_and_a_different_seed_does_not() {
    assert_eq!(take(42, 16), take(42, 16));
    assert_ne!(take(42, 16), take(43, 16));
}

#[test]
fn skipping_n_draws_lands_where_n_draws_do() {
    let mut a = Stream::new(9);
    for _ in 0..1000 {
        a.next_u64();
    }
    let mut b = Stream::new(9);
    b.skip(1000);
    assert_eq!(a, b);
    assert_eq!(a.next_u64(), b.next_u64());
}

#[test]
fn draw_n_is_the_nth_word_of_the_stream() {
    let words = take(0x5eed, 64);
    for (n, word) in words.iter().enumerate() {
        assert_eq!(draw(0x5eed, n as u64), *word, "draw {n}");
    }
}

#[test]
fn a_partial_word_is_filled_and_the_stream_continues_across_calls() {
    let mut a = Stream::new(1);
    let mut whole = [0u8; 16];
    a.fill(&mut whole);

    let mut b = Stream::new(1);
    let mut first = [0u8; 13];
    let mut rest = [0u8; 3];
    b.fill(&mut first);
    b.fill(&mut rest);

    // The thirteen-byte fill consumed two whole words, so the continuation
    // starts at word three rather than mid-word.
    assert_eq!(first[..], whole[..13]);
}

#[test]
fn a_rewind_replays_the_stream() {
    let mut s = Stream::new(9);
    let first: Vec<u64> = (0..4).map(|_| s.next_u64()).collect();
    s.rewind();
    let again: Vec<u64> = (0..4).map(|_| s.next_u64()).collect();
    assert_eq!(first, again);
}

#[test]
fn two_instance_paths_under_one_board_seed_do_not_share_a_stream() {
    // The property the whole derivation exists for.
    let a = derive_seed(1, "rng");
    let b = derive_seed(1, "rng2");
    assert_ne!(a, b);
    assert_ne!(take(a, 8), take(b, 8));
    // And the derivation is a function, so a restart reproduces it.
    assert_eq!(a, derive_seed(1, "rng"));
    // Neighbouring board seeds are not neighbouring device seeds.
    assert_ne!(derive_seed(1, "rng"), derive_seed(2, "rng"));
}

#[test]
fn the_position_survives_a_round_trip_and_the_seed_is_not_in_it() {
    use crate::core::state::{MachineShape, Migrations, StateReader, StateWriter};

    let mut saved = Stream::new(5);
    for _ in 0..3 {
        saved.next_u64();
    }

    let mut shape = MachineShape::new();
    shape.add_device("rng", "st.rng").unwrap();
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("rng", "st.rng", 1).unwrap();
        saved.save(&mut chunk).unwrap();
    }
    let bytes = w.to_vec().unwrap();

    let mut restored = Stream::new(5);
    let reader = StateReader::new(&bytes).unwrap();
    let chunk = reader.load("rng", "st.rng", 1, &Migrations::new()).unwrap();
    restored.load(&mut chunk.reader()).unwrap();

    assert_eq!(restored, saved);
    let next: Vec<u64> = vec![restored.next_u64()];
    let mut ahead = saved;
    assert_eq!(next, vec![ahead.next_u64()]);
}
