//! Measure sparse and dense timer wheels with the same observable work.
//!
//! Run with `cargo bench --bench timer_queue`. The queue is built outside
//! the timed section. Each repetition checks both deadline and delivery.

use rsemu_core::clock::GlobalTime;
use rsemu_core::sched::{EventQueue, EventTarget};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn measure(count: usize, spacing: u64, peeks: usize, rounds: usize) -> Duration {
    let mut queue = EventQueue::default();
    let mut elapsed = Duration::ZERO;
    let mut next = 0;
    for _ in 0..rounds {
        let first = next + spacing;
        for i in 0..count {
            next += spacing;
            queue.schedule(GlobalTime::from_nanos(next), EventTarget(0), i as u64);
        }
        let start = Instant::now();
        for i in 0..count {
            let at = GlobalTime::from_nanos(first + i as u64 * spacing);
            for _ in 0..peeks {
                assert_eq!(black_box(&mut queue).next_deadline(), Some(at));
            }
            assert_eq!(queue.pop_due(at).unwrap().token, i as u64);
        }
        elapsed += start.elapsed();
        assert!(queue.is_empty());
    }
    elapsed
}

fn main() {
    for (label, count, ns, peeks) in [
        ("dense", 128, 1, 1),
        ("serial", 8, 8_680, 1),
        ("scanline", 16, 63_500, 1),
        ("polled timer", 4, 1_000_000, 8),
    ] {
        let rounds = 131_072 / count;
        let mut samples = [0.0; 7];
        for sample in &mut samples {
            let elapsed = measure(count, ns, peeks, rounds);
            *sample = elapsed.as_nanos() as f64 / (count * rounds) as f64;
        }
        samples.sort_by(f64::total_cmp);
        println!("{label:14} {:7.1} ns/event (median of 7)", samples[3]);
    }
}
