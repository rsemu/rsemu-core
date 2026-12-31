//! Run with `cargo bench --bench input_log`. The fixture is the same for
//! every measurement. Check the cursor, byte count and encoding outside
//! the timed sections.

use rsemu_core::clock::GlobalTime;
use rsemu_core::record::{Channel, InputEvent, InputLog, InputLogReader, Recorder};
use std::hint::black_box;
use std::time::Instant;

const COUNT: usize = 120_000;
const SIZE: usize = 128;
const IDLE: u64 = 4_000_000;

fn at(i: usize) -> GlobalTime {
    GlobalTime::from_nanos(IDLE + 10 * i as u64)
}

fn measure<T>(label: &str, mut run: impl FnMut() -> T, check: impl Fn(T)) {
    let mut samples = [0.0; 7];
    for sample in &mut samples {
        let start = Instant::now();
        let value = black_box(run());
        *sample = start.elapsed().as_secs_f64() * 1_000.0;
        check(value);
    }
    samples.sort_by(f64::total_cmp);
    println!("{label:24} {:8.3} ms (median of 7)", samples[3]);
}

fn main() {
    let mut log = InputLog::new();
    for i in 0..COUNT {
        log.push(InputEvent {
            at: at(i),
            channel: Channel::from_parts("chardev", "console"),
            payload: vec![i as u8; SIZE],
        })
        .unwrap();
    }
    let bytes = log.encode().unwrap();
    let replay = Recorder::replaying(log);
    println!("{COUNT} events, {} encoded bytes", bytes.len());
    measure(
        "4M idle rounds",
        || {
            for ns in 0..IDLE {
                black_box(replay.deliver(GlobalTime::from_nanos(ns)).unwrap());
            }
        },
        |()| assert_eq!(replay.cursor(), 0),
    );
    measure(
        "advance without sink",
        || {
            for i in 0..COUNT {
                black_box(replay.deliver(at(i)).unwrap());
            }
        },
        |()| {
            assert_eq!(replay.cursor(), COUNT);
            replay.rewind_to(GlobalTime::ZERO);
        },
    );
    measure(
        "save recording",
        || replay.encode_log().unwrap(),
        |saved| assert_eq!(saved, bytes),
    );
    measure(
        "decode",
        || InputLog::decode(black_box(&bytes)).unwrap(),
        |log| assert_eq!(log.len(), COUNT),
    );
    measure(
        "borrowed scan",
        || {
            InputLogReader::new(black_box(&bytes))
                .unwrap()
                .map(|e| e.unwrap().payload.len())
                .sum::<usize>()
        },
        |size| assert_eq!(size, COUNT * SIZE),
    );
}
