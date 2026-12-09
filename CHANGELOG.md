# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-core` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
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
