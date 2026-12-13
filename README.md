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
rsemu-core = { version = "0.2", features = ["std"] }
```

A device family is used through `rsemu_core::machine::Catalog`:

```rust,ignore
let mut catalog = rsemu_core::machine::Catalog::new();
rsemu_core::register(&mut catalog)?;
```

Every component is a Cargo feature, with the same name as in `rsemu`. This
crate's own: `dev-fdt`, `dev-medium`, `ram-wide`, `test-support`, `trace`, `wasm-threads`. A feature that names a component of another rsemu
crate turns that crate on with it. `std` is a default feature;
`--no-default-features` is the `no_std + alloc` build.

Depends on: none.

## Scheduler guides

- [Execution budgets](docs/techniques/execution-budgets.md) explains how much work a processor gets in a round.
- [Clock control](docs/techniques/clock-control.md) shows how a device changes its clock rate.
- [Parallel execution](docs/techniques/parallel-execution.md) describes the threading modes and how to test them.

## Developing

The rsemu crates are developed side by side, without a Cargo workspace. Clone
[rsemu-dev](https://github.com/rsemu/rsemu-dev) and run its `clone-all.sh` and
`gen-patch.py`: they check out every crate next to each other and write a
`.cargo/config.toml` in the parent directory whose `[patch.crates-io]` points
each `rsemu-*` dependency at its local checkout.

Design rules, provenance rules and commit conventions are rsemu's:
[CLAUDE.md](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md).

## License

MIT. See [LICENSE](LICENSE).
