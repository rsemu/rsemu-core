use super::*;
use ::core::sync::atomic::{AtomicU32, Ordering};
use alloc::string::ToString;
use alloc::sync::Arc;

#[test]
fn diagnostic_display_escapes_terminal_controls_without_altering_the_value() {
    let value = "loader\nfailed\r\u{1b}[31m";
    let field = Diagnostic::new("error", value);
    assert_eq!(field.value, value);
    assert_eq!(field.to_string(), r"error=loader\nfailed\r\u{1b}[31m");
}

#[test]
fn a_wake_is_a_power_on_and_a_warm_reset_is_not() {
    assert!(ResetKind::Cold.is_power_on());
    assert!(ResetKind::Wake.is_power_on());
    assert!(!ResetKind::Warm.is_power_on());
    assert!(!ResetKind::Bus.is_power_on());
}

#[test]
fn a_machine_reset_request_keeps_the_deepest_kind_asked_for() {
    let request = MachineReset::default();
    assert_eq!(request.take(), None);
    request.request();
    assert_eq!(request.take(), Some(ResetKind::Warm));
    assert_eq!(request.take(), None, "taken once");
    // Lost power *and* asked to reset, in either order: it lost power.
    request.request_wake();
    request.request();
    assert_eq!(request.take(), Some(ResetKind::Wake));
    request.request();
    request.request_wake();
    assert_eq!(request.take(), Some(ResetKind::Wake));
    assert_eq!(request.take(), None);
}

#[test]
fn a_scoped_reset_is_one_chip_and_an_empty_scope_is_the_machine() {
    assert_eq!(MachineReset::scope_of("gpu.rcc"), "gpu.");
    assert_eq!(MachineReset::scope_of("board.copro.rcc"), "board.copro.");
    assert_eq!(MachineReset::scope_of("rcc"), "");

    let request = MachineReset::default();
    request.request_scope("gpu.");
    request.request_scope("se.");
    request.request_scope("gpu.");
    assert_eq!(request.take(), None, "no whole-machine reset");
    assert_eq!(
        request.take_scopes(),
        ["gpu.", "se."],
        "asked-for order, once each"
    );
    assert!(request.take_scopes().is_empty(), "taken once");
    request.request_scope("");
    assert_eq!(request.take(), Some(ResetKind::Warm));
    assert!(request.take_scopes().is_empty());
}

#[test]
fn deferred_actions_run_in_push_order() {
    let log = Arc::new(AtomicU32::new(0));
    let mut q = Deferred::new();
    for i in 1..=3u32 {
        let log = Arc::clone(&log);
        // Base-10 shifting records order, not just occurrence.
        q.push(move || {
            log.store(log.load(Ordering::Relaxed) * 10 + i, Ordering::Relaxed);
        });
    }
    assert_eq!(q.len(), 3);
    assert_eq!(q.drain(), 3);
    assert_eq!(log.load(Ordering::Relaxed), 123);
    assert!(q.is_empty());
}

#[test]
fn an_action_may_queue_more_work_without_recursing() {
    // The case the contract exists for: a deferred DMA completion raising an
    // interrupt, which defers again. It must run in this drain, not the next.
    let count = Arc::new(AtomicU32::new(0));
    let mut q = Deferred::new();
    let c = Arc::clone(&count);
    q.push(move || {
        c.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(q.drain(), 1);
    assert_eq!(count.load(Ordering::Relaxed), 1);
}

#[test]
fn draining_an_empty_queue_is_free() {
    let mut q = Deferred::new();
    assert_eq!(q.drain(), 0);
    assert!(q.is_empty());
}

/// A device that publishes one cell and nothing else.
#[derive(Debug)]
struct Publisher {
    cell: Arc<AtomicU64>,
}

static PUBLISHER_CLASS: DeviceClass = DeviceClass {
    name: "test.publisher",
    version: 1,
    summary: "publishes a timebase cell, for the export tests",
    properties: &[],
    construct: |_| {
        Ok(Box::new(Publisher {
            cell: Arc::new(AtomicU64::new(0)),
        }))
    },
};

impl Device for Publisher {
    fn class(&self) -> &'static DeviceClass {
        &PUBLISHER_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {
        // The point of the reset test below: a reset must not replace the
        // published cell, only what the device counts into it.
        self.cell.store(0, Ordering::Relaxed);
    }
    fn export(&self, which: ExportId) -> Option<Export> {
        (which == ExportId::TIMEBASE).then(|| Export::Cell(Arc::clone(&self.cell)))
    }
}

#[test]
fn a_device_publishes_nothing_unless_it_says_so() {
    let d = Publisher {
        cell: Arc::new(AtomicU64::new(0)),
    };
    assert!(d.export(ExportId(0x8000)).is_none(), "an unknown id");
    assert!(d.export(ExportId::TIMEBASE).is_some());
}

#[test]
fn an_exported_cell_is_shared_and_survives_a_reset() {
    let d = Publisher {
        cell: Arc::new(AtomicU64::new(0)),
    };
    let held = d
        .export(ExportId::TIMEBASE)
        .expect("published")
        .cell()
        .expect("a cell")
        .clone();
    d.cell.store(42, Ordering::Relaxed);
    assert_eq!(held.load(Ordering::Relaxed), 42, "the consumer sees writes");
    // Wiring, not guest state: the handle still points at the device's own
    // cell afterwards, which is what stops a reboot unplugging the clock.
    d.reset(ResetKind::Cold);
    d.cell.store(7, Ordering::Relaxed);
    assert_eq!(held.load(Ordering::Relaxed), 7);
}

/// A counter is a cell to anybody who only wanted one, which is what lets
/// a publisher move from one shape to the other without its consumers
/// noticing — `riscv.clint` did exactly that.
#[test]
fn a_live_counter_still_answers_as_a_cell() {
    let counter = Arc::new(LiveCounter::new());
    let export = Export::Counter(Arc::clone(&counter));
    assert_eq!(export.shape(), "a live counter");
    let held = export.cell().expect("a counter is a cell too").clone();
    assert!(export.counter().is_some());
    counter.publish(40, 2);
    assert_eq!(held.load(Ordering::Relaxed), 42);
    assert_eq!(counter.value(), 42);
    assert!(
        Export::Cell(Arc::new(AtomicU64::new(0)))
            .counter()
            .is_none(),
        "and a cell is not a counter, because it cannot be read at a position"
    );
}

#[derive(Debug)]
struct BitBander(crate::bitband::BitBands);

static BIT_BANDER_CLASS: DeviceClass = DeviceClass {
    name: "test.bit-bander",
    version: 1,
    summary: "publishes bit-band alias windows, for the export tests",
    properties: &[],
    construct: |_| Err(crate::Error::State("built by the test".into())),
};

impl Device for BitBander {
    fn class(&self) -> &'static DeviceClass {
        &BIT_BANDER_CLASS
    }
    fn realize(&self, _ctx: &mut RealizeCtx<'_>) -> Result<()> {
        Ok(())
    }
    fn reset(&self, _kind: ResetKind) {}
    fn export(&self, which: ExportId) -> Option<Export> {
        self.0.answer(which)
    }
}

#[test]
fn bit_band_windows_are_asked_for_through_a_dyn_device() {
    use crate::bitband::{BitBandWindow, BitBands};
    let windows = BitBands::new(&[
        BitBandWindow::new(0x2000_0000, 0x2200_0000, 0x10_0000).unwrap(),
        BitBandWindow::new(0x4000_0000, 0x4200_0000, 0x10_0000).unwrap(),
    ])
    .unwrap();
    let core: Box<dyn Device> = Box::new(BitBander(windows));
    assert_eq!(BitBands::of(core.as_ref()), Some(windows));
    assert!(core.export(ExportId::TIMEBASE).is_none());
    // Every other device says "no alias here" by saying nothing.
    let other: Box<dyn Device> = Box::new(Publisher {
        cell: Arc::new(AtomicU64::new(0)),
    });
    assert_eq!(BitBands::of(other.as_ref()), None);
}

#[test]
fn export_ids_name_themselves_for_an_error_message() {
    assert_eq!(ExportId::TIMEBASE.to_string(), "timebase");
    assert_eq!(ExportId::BIT_BAND.to_string(), "bit-band alias windows");
    assert_eq!(ExportId::BIT_BAND, ExportId(29));
    assert_eq!(ExportId(0x8001).to_string(), "export #32769");
    assert_eq!(ExportId(0x8001).name(), None);
    assert_eq!(
        Export::Cell(Arc::new(AtomicU64::new(0))).shape(),
        "a 64-bit cell"
    );
}

#[test]
fn realize_errors_name_the_instance() {
    let mut q = Deferred::new();
    let ctx_hosts = crate::HostObjects::new();
    let ctx = RealizeCtx::new("pci.0.nvme", RequesterId(7), &mut q, &ctx_hosts);
    assert_eq!(ctx.path(), "pci.0.nvme");
    assert_eq!(ctx.requester(), RequesterId(7));
    let e = ctx.error("cannot map at 0x2000").to_string();
    assert!(e.contains("pci.0.nvme"), "{e}");
    assert!(e.contains("cannot map"), "{e}");
}

#[test]
fn a_context_can_defer_during_realize() {
    let ran = Arc::new(AtomicU32::new(0));
    let mut q = Deferred::new();
    {
        let ctx_hosts = crate::HostObjects::new();
        let mut ctx = RealizeCtx::new("cpu", RequesterId::ANONYMOUS, &mut q, &ctx_hosts);
        let r = Arc::clone(&ran);
        ctx.defer(move || {
            r.fetch_add(1, Ordering::Relaxed);
        });
        // Nothing has happened yet — that is the whole point of deferring.
        assert_eq!(ran.load(Ordering::Relaxed), 0);
    }
    q.drain();
    assert_eq!(ran.load(Ordering::Relaxed), 1);
}
