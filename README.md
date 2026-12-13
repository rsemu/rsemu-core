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
