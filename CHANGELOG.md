# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-core` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
## [0.2.22](https://github.com/rsemu/rsemu-core/compare/v0.2.21...v0.2.22) - 2027-01-01

### Added

- visit coalesced dirty RAM ranges without allocating
## [0.2.21](https://github.com/rsemu/rsemu-core/compare/v0.2.20...v0.2.21) - 2027-01-01

### Added

- sample read-only device diagnostics at a machine safe point

### Other

- batch dirty RAM marks by bitmap word and count set bits directly
## [0.2.20](https://github.com/rsemu/rsemu-core/compare/v0.2.19...v0.2.20) - 2027-01-01

### Added

- *(space)* report when one CPU remains registered on a shared monitor
## [0.2.19](https://github.com/rsemu/rsemu-core/compare/v0.2.18...v0.2.19) - 2026-12-31

### Added

- *(machine)* reuse a resolved plan for media discovery, validation and builds
## [0.2.18](https://github.com/rsemu/rsemu-core/compare/v0.2.17...v0.2.18) - 2026-12-31

### Added

- *(record)* inspect borrowed input events and advance replay in one pass
## [0.2.17](https://github.com/rsemu/rsemu-core/compare/v0.2.16...v0.2.17) - 2026-12-30

### Fixed

- *(replay)* preserve a checkpoint between inputs at the same guest time
- *(snapshot)* restore unread character input after seeking the replay log
## [0.2.16](https://github.com/rsemu/rsemu-core/compare/v0.2.15...v0.2.16) - 2026-12-30

### Added

- *(state)* recover rejected snapshots and stream hashes from buffered chunks
## [0.2.15](https://github.com/rsemu/rsemu-core/compare/v0.2.14...v0.2.15) - 2026-12-30

### Other

- *(sched)* use word-sized clock conversion when the product fits
- *(sched)* reuse live and reader clock views for peripheral stalls
## [0.2.14](https://github.com/rsemu/rsemu-core/compare/v0.2.13...v0.2.14) - 2026-12-30

### Added

- *(timeline)* start a fresh history from an external snapshot

### Fixed

- *(machine)* check snapshot chunks and topology before applying device state
- *(record)* replay the retained input prefix when rewinding a recording
## [0.2.13](https://github.com/rsemu/rsemu-core/compare/v0.2.12...v0.2.13) - 2026-12-24

### Added

- *(device)* a core-owned bit-band export a debugger can ask any core for
## [0.2.12](https://github.com/rsemu/rsemu-core/compare/v0.2.11...v0.2.12) - 2026-12-24

### Added

- *(machine)* settle a machine a run left behind its clock
- *(exec)* let a watch stop a core before an access, and step it past

### Other

- *(device)* name the medium types without links that need the dev-medium feature
## [0.2.11](https://github.com/rsemu/rsemu-core/compare/v0.2.10...v0.2.11) - 2026-12-23

### Added

- *(machine)* let a machine-level host attach an access watch and stop on it
## [0.2.10](https://github.com/rsemu/rsemu-core/compare/v0.2.9...v0.2.10) - 2026-12-21

### Added

- *(exec)* let a consumer observe the guest's loads and stores
## [0.2.9](https://github.com/rsemu/rsemu-core/compare/v0.2.8...v0.2.9) - 2026-12-20

### Added

- *(sched)* let a lazy device share an existing clock domain
## [0.2.8](https://github.com/rsemu/rsemu-core/compare/v0.2.7...v0.2.8) - 2026-12-20

### Added

- *(wire)* let a switched supply override a push-pull stage
## [0.2.7](https://github.com/rsemu/rsemu-core/compare/v0.2.6...v0.2.7) - 2026-12-14

### Fixed

- *(machine)* accept numbered property names such as pairing-key-1
## [0.2.6](https://github.com/rsemu/rsemu-core/compare/v0.2.5...v0.2.6) - 2026-12-13

### Added

- *(space)* expose shared monitor mode to native memory planners
- *(space)* guard exclusive RAM commits against store notification

### Fixed

- *(space)* order shared RAM stores against exclusive pairs

### Other

- *(space)* stripe shared RAM guards by physical page
- *(space)* specialize direct reads at fixed-width fetch sites
- *(sched)* reuse the catch-up lock for cursor deadlines
## [0.2.5](https://github.com/rsemu/rsemu-core/compare/v0.2.4...v0.2.5) - 2026-12-13

### Fixed

- *(sched)* skip cancelled far timers when choosing the next deadline
- *(space)* reject out-of-bounds 64-bit updates on 32-bit hosts

### Other

- *(space)* cover atomic retry, byte fallback and complete word loads
- *(sched)* skip empty timer wheel slots during advance and deadline scans
## [0.2.4](https://github.com/rsemu/rsemu-core/compare/v0.2.3...v0.2.4) - 2026-12-13

### Other

- publish releases using crates.io trusted publishing
- retire the monolith import scaffolding
- align contributor guidance with the split repositories
- build a RAM machine with the core API in the README
- keep clock control and parallel execution with the scheduler
## [0.2.3](https://github.com/rsemu/rsemu-core/compare/v0.2.2...v0.2.3) - 2026-12-13

### Added

- *(machine)* report package and registered family versions

### Other

- *(sched)* reuse cursor handles across deterministic rounds
## [0.2.2](https://github.com/rsemu/rsemu-core/compare/v0.2.1...v0.2.2) - 2026-12-12

### Other

- take execution-budgets from rsemu, and carry its later path edits
## [0.2.1](https://github.com/rsemu/rsemu-core/compare/v0.2.0...v0.2.1) - 2026-12-12

### Other

- point the usage snippet at the 0.2 series
- move the space_access and ram_cells benches here from rsemu
- move the `machine_parser`, `record_log`, `state_decoder`, `state_roundtrip` fuzz targets here from rsemu
## [0.2.0](https://github.com/rsemu/rsemu-core/compare/v0.1.1...v0.2.0) - 2026-12-10

### Added

- *(machine)* a power-on pattern for ram objects
- *(dev-rcc)* take the HSE crystal as one machine parameter
- *(sched)* let a lazily advanced device turn its quiet promise off while it works
- *(chardev)* tell a listener before host input is queued
- *(nvram)* keep an MBC3's clock in its battery save
- *(machine)* build a reference that catches every device up every round, and hand a run back caught up
- *(sync)* name the calling host thread with `thread_token`
- *(nvram)* publish a cartridge's battery RAM for a front end to keep
- *(sched)* count rounds, and the device each was planned to end on

### Fixed

- *(machine)* deliver input posted between runs where the machine stands
- *(machine)* let RealizeOptions and SchedulerConfig grow without a major release
- *(machine)* take a system reset at the instruction that asked for it
- *(machine)* catch quiet devices up before flush
- *(sched)* answer a device's link alike in a dispatched round with no workers
- *(sched)* place a dispatched round's catch-ups and wire edges where their runnable stands
- *(sched)* a live view keeps the phase its round began at

### Other

- start the 0.2 series with rsemu-core 0.2
- *(usermode)* run the level-3 proof on x86-64
- *(sched)* say a part only its master reaches is inside a quiet device
- *(sched)* name the link answers a test runnable records
- unlink private items from public documentation again
## [0.1.1](https://github.com/rsemu/rsemu-core/compare/v0.1.0...v0.1.1) - 2026-12-09

### Added

- *(space)* passages that forward a window, and a clock change that lands at its instruction

### Fixed

- *(clock)* keep ClockControl UnwindSafe with a turn-ending callback in it

### Other

- *(clock)* assert only UnwindSafe for ClockControl
## [0.1.0](https://github.com/rsemu/rsemu-core/releases/tag/v0.1.0) - 2026-12-09

### Added

- First release as a crate of its own, split out of [rsemu](https://github.com/rsemu/rsemu) (`docs/split/design.md`, Phase B). The code's history is rsemu's: see its changelog.
