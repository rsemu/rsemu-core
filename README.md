# rsemu-core

[![CI](https://github.com/rsemu/rsemu-core/actions/workflows/ci.yml/badge.svg)](https://github.com/rsemu/rsemu-core/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rsemu-core.svg)](https://crates.io/crates/rsemu-core)
[![docs.rs](https://img.shields.io/docsrs/rsemu-core)](https://docs.rs/rsemu-core)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

The rsemu emulator framework: address spaces, clocks, scheduler, wires, devices, snapshots, the machine-description language and the composable catalog.

Part of [rsemu](https://github.com/rsemu/rsemu), a multiplatform emulator in
pure Rust built bottom-up on a generic framework. rsemu is split into one
crate per family (CPU cores, device families, buses, host frontends), each in
its own repository under [github.com/rsemu](https://github.com/rsemu), so a
program can depend on exactly the parts it runs. `rsemu` itself is the CLI and
browser frontend over all of them.

## Using it

```toml
[dependencies]
rsemu-core = "0.2"
```

A new `Catalog` includes the built-in RAM, ROM, clock and wire classes.
You can build a machine from these alone. This example maps 4 KiB of RAM
at the start of a 16-bit address space.

```rust
use rsemu_core::machine::{Catalog, build};

fn main() -> rsemu_core::Result<()> {
    let catalog = Catalog::new();
    let source = r#"machine "demo" {
        space bus { width = 16 }
        object ram "ram" { size = 0x1000 }
        map bus 0x0000 size 0x1000 = ram
    }"#;
    let machine = build("demo", source, catalog.registry(), &catalog.build_options())?;
    assert!(machine.space("bus").is_some());
    Ok(())
}
```

For CPU or device classes, pass a mutable catalog to each family crate's
`register` function before building. Use `default-features = false` to
build the core with `no_std` and `alloc` instead of the default `std`.

## Checking a machine before building

Use `machine::MachinePlan::resolve(name, source, &options)` to expand a
description once. Pass `plan.resolved()` to `machine::media_slots` and
`machine::optional_media_slots`, then bind those images in the build
options. Use `plan.validate(registry, &options)` for static checks without
loading media or constructing devices. `plan.build(registry, &options)`
performs those checks and creates the machine. Both report locations in the
original sources, including any included files.

The plan owns its source map and expanded description. Parameter overrides
and includes take effect at resolution. Resolve a new plan after editing
them. A custom include loader can use `MachinePlan::resolve_with`.

## Reading device diagnostics

`Machine::diagnostics()` pauses execution long enough to sample each
device in declaration order. It returns pairs of device path and
`Diagnostic`. Use the public `name` and `value` fields to inspect a sample
or display the diagnostic as one escaped `name=value` line. For example,
a built-in RAM device reports `bytes`, `page_bytes` and `dirty_pages`.
Reading the count leaves the dirty bitmap intact.

An embedder copying modified RAM can use `RamStore::for_each_dirty_range`
to receive consecutive dirty pages as a single byte range. The final
range stops at the end of RAM, even on a partial page. Keep the machine
stopped with `Machine::stop_the_world()` while visiting and copying the
ranges. If you own the log, clear it only after every copy succeeds and
before releasing the guard. Full snapshots still include all RAM.

Implement `Device::diagnostics()` to expose local counters or status.
Devices that use the default implementation contribute no fields.
Diagnostic counters can have a different lifetime from guest state.
Consult the device documentation before comparing across a restore.

## Save states and rewind

Use `Machine::save()` for a portable byte vector. `Machine::state_hash()`
streams the guest state into a running hash, so comparing deterministic
runs avoids allocating a second copy of RAM. For an existing output buffer,
capture once with `Machine::save_buffered()`, get the size with
`encoded_len()` and call `write_to()` with a `state::Sink`.

`Machine::load()` checks the snapshot layout before restoring devices in
place. For an external file, `Machine::load_with_rollback()` also keeps a
temporary copy of the current state. If a device rejects its payload, the
machine attempts to restore that copy and preserves queued input. External
media and host output lie outside this backup. A failed recovery reports
both errors.

If the machine has a rewind history, use `Timeline::load_snapshot()` for
external files. It uses rollback and starts a new history on success.
`Timeline::rewind_to()` keeps using existing keyframes without the extra
backup.

If the guest has read only part of a line of input, the snapshot keeps
the unread bytes on each named character port in a `/chardev` chunk.
Restore with the same port names. The recorder resumes after events it
already delivered, so those bytes are consumed once. Host output stays
outside the snapshot. When a run stops before the next scheduling round,
several input batches can have the same guest timestamp. A recorded
machine with named ports saves the position within that group even if
the queue is still empty. Older snapshots load with empty queues and
older readers ignore the new chunk.

A replay can queue the whole group before the live host has posted its
last byte. Both `Machine::state_hash()` and `Machine::snapshot_hash()`
exclude this host-side chunk so that checkpoints agree on the guest
state. Compare complete snapshots to include the input buffers.

## Inspecting a recording

Use `record::InputLogReader` to inspect a recording without constructing a
machine or allocating a copy of each event. The reader decodes the machine
shape up front. Read to the end to also check the final marker and detect
trailing data.

```rust
use rsemu_core::record::InputLogReader;

fn console_bytes(bytes: &[u8]) -> rsemu_core::Result<usize> {
    let mut total = 0;
    for event in InputLogReader::new(bytes)? {
        let event = event?;
        if (event.kind, event.name) == ("chardev", "console") {
            total += event.payload.len();
        }
    }
    Ok(total)
}
```

Use `event.into_owned()` to keep a selected event or `InputLog::decode`
for replay. To save a live recording, `Recorder::encode_log()` avoids
cloning its history. An owned log supports `encoded_len()` and `write_to()`
for callers with their own output sink.

## Scheduler guides

- [Execution budgets](docs/techniques/execution-budgets.md) explains how much work a processor gets in a round.
- [Clock control](docs/techniques/clock-control.md) shows how a device changes its clock rate.
- [Parallel execution](docs/techniques/parallel-execution.md) describes the threading modes and how to test them.

## Developing

Clone [rsemu-dev](https://github.com/rsemu/rsemu-dev) and run these commands
from its root.

```sh
./clone-all.sh
cd crates/rsemu-core
cargo test --all-features
```

The script checks out the crates side by side and writes
`crates/.cargo/config.toml`. Run Cargo inside the crate directory to use
the local dependencies. Each checkout has its own Git history.

See [the project guidelines](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md)
for design rules, source provenance and commit conventions.

## License

MIT. See [LICENSE](LICENSE).
