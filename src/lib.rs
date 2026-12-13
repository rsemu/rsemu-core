//! The emulation core: the generic machinery every machine is built from.
//!
//! This module is **never feature-gated** and is `no_std + alloc`. Nothing here
//! may name `std::thread`, `std::sync`, or the host clock directly
//! (`ROADMAP.md` §15, invariant 4).
//!
//! # What belongs here
//!
//! Per `ROADMAP.md` §4, in roughly the order it will be built:
//!
//! | Module | Covers |
//! | --- | --- |
//! | [`VERSION`] | the package version of this framework |
//! | [`error`] | crate-wide error and result types |
//! | [`exec`] | the execution seam: how a core stops, and why (§4.6, §2.1) |
//! | [`hosts`] | build-scoped host objects: ports, pads, signals, capture (§4.4) |
//! | [`value`] | access widths, endianness, typed conversions |
//! | `space` | address spaces, regions, flat views, dispatch (§4.1) |
//! | `clock` | the oscillator forest and virtual time (§4.2) |
//! | `sched` | event queue, execution budgets, threading modes (§4.2) |
//! | `wire` | interrupt and GPIO lines (§4.3) |
//! | `device` | the device trait, lifecycle, composition (§4.4) |
//! | [`debug`] | register maps a debugger reads a core through, and their target descriptions |
//! | [`dt`] | device trees: the FDT format, and the seams a device describes itself to a board's tree generator through |
//! | [`entropy`] | the per-device meter of how much randomness a source has produced |
//! | [`nvram`] | battery-backed RAM, as a front end reaches it to keep it between runs |
//! | `props` | dynamic property values and typed extraction (§4.4) |
//! | [`rand`] | the seeded stream a device draws "random" bytes from, and how a board's one seed becomes a stream per instance |
//! | [`record`] | the record/replay seam: non-deterministic input, timestamped (§4.5) |
//! | `registry` | by-name device construction (§4.4) |
//! | `state` | versioned snapshots (§4.5) |
//! | `sync` | the concurrency portability seam (§4.7) |
//! | [`trace`] | structured tracing and profiling output: counters a run emits |
//! | [`spin`] | catching a processor stuck on a load whose value never changes |
//!
//! Every module listed above now exists, and [`machine`](crate::machine)
//! assembles them into a running [`Machine`](crate::machine::Machine). The
//! seam still open is [`device::RealizeCtx`]: it carries a path, a requester id
//! and a deferred queue, but not the address spaces, clock domains and wires a
//! device needs, so the machine layer hands those over afterwards through its
//! own `Instance::bind`.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

/// Package version of this crate, for recording the build alongside a snapshot.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// Path-preserving imports (rsemu docs/split/design.md §1.1). The code here
// moved out of the rsemu monolith and still names `crate::core::…`,
// `crate::dev::…` and so on; these resolve those paths to the crates that
// hold them now. Transitional: the paths can be rewritten to the direct form
// at leisure.
#[allow(unused_imports)]
use crate as core;

pub mod machine;

/// The host seams devices implement or call: character devices, the host
/// clock, the signal disposition, and the display, audio and input traits
/// with their hook types. The frontends that drive them are `rsemu-host`.
pub mod host {
    pub mod audio;
    pub mod chardev;
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub mod clock;
    pub mod display;
    pub mod input;
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub mod signal;
}

/// Devices whose code is the framework's: the removable-medium seam.
pub mod dev {
    #[cfg(feature = "dev-medium")]
    #[cfg_attr(docsrs, doc(cfg(feature = "dev-medium")))]
    pub mod medium;
}

pub mod clock;
pub mod debug;
pub mod device;
pub mod dt;
pub mod entropy;
pub mod error;
pub mod exec;
pub mod hosts;
pub mod idle;
pub mod nvram;
pub mod props;
pub mod rand;
pub mod record;
pub mod registry;
pub mod sched;
pub mod space;
pub mod spin;
pub mod state;
pub mod sync;
pub mod trace;
pub mod value;
pub mod wire;

pub use device::{Device, DeviceClass, Export, ExportId, PropertySpec, RealizeCtx, ResetKind};
pub use entropy::{EntropyMeter, EntropyReading};
pub use error::{BusError, Error, Result};
pub use exec::{Access, Exit, ExitMask, ExitReason, ExitingCore, Run};
pub use hosts::{Captured, HostKind, HostObjects, InputPolicy};
pub use nvram::BatteryRam;
pub use record::{Channel, InputEvent, InputLog, InputSink, Recorder};
pub use registry::Registry;
pub use spin::Detector as SpinDetector;
pub use value::{Endian, Width};
