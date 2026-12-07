//! Device trees: the flattened format, and the seams a device describes itself
//! through.
//!
//! A board that hands its firmware a device tree generates it from the realized
//! machine graph (`docs/platforms/riscv-virt.md`). Two parts of that are
//! generic and live here; the third, the generator that decides which nodes to
//! write, is each board family's own (`dev::riscv::dt`, `dev::arm::dt`).
//!
//! | Module | Covers |
//! | --- | --- |
//! | [`fdt`] | the DTB container format: a writer, and a reader for editing (Devicetree Specification v0.4, chapter 5) |
//! | [`riscv`] | the publication table a device fills in for the RISC-V generator, and the trait it implements |
//! | [`arm`] | the same for the Arm generator, with GIC interrupt specifiers |
//!
//! The seams are here rather than beside their generators because the devices
//! that implement them belong to other families: a 16550 UART, a CFI flash or
//! a virtio transport describes itself in whichever tree its board builds, and
//! naming the board family to do so would make every such device depend on it.

pub mod arm;
pub mod fdt;
pub mod riscv;
