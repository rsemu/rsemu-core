use super::*;
use alloc::string::ToString;

use crate::core::state::ChunkReader;

/// A chip a board carries rather than a board of its own.
const CHIP: &str = r#"
template chip(size) {
  object ram "ram" { size = size }
}
"#;

static BOARD: CatalogEntry = CatalogEntry {
    name: "board",
    summary: "the chip, twice, on one bus",
    media: &[],
    source: r#"
include "chip.machine"

machine "board" {
  space bus { width = 16 }
  instance lo = chip(size = 0x100)
  instance hi = chip(size = 0x200)
}
"#,
};

static PLAIN: CatalogEntry = CatalogEntry {
    name: "plain",
    summary: "one RAM",
    media: &[],
    source: r#"machine "plain" {
  space bus { width = 16 }
  object ram "ram" { size = 0x1000 }
  map bus 0x0000 size 0x1000 = ram
}"#,
};

static IMAGES: [BuiltinImage; 1] = [BuiltinImage {
    name: "zeros",
    summary: "four zero bytes",
    slot: "rom",
    bytes: &[0; 4],
}];

fn step(_: &mut ChunkReader<'_>, _: &mut Vec<u8>) -> Result<()> {
    Ok(())
}

fn firmware(file: &str, text: &str) -> Vec<u8> {
    alloc::vec![file.len() as u8, text.len() as u8]
}

#[test]
fn a_new_catalog_has_the_language_and_nothing_else() {
    let c = Catalog::new();
    for class in ["ram", "rom", "clock"] {
        assert!(c.registry().get(class).is_some(), "{class}");
    }
    assert!(c.machines().is_empty());
    assert!(c.templates().is_empty());
    assert_eq!(c.families().count(), 0);
    assert!(c.includes().is_empty());
    assert!(c.builtins("plain").is_empty());
    let e = c.build("plain", &[]).expect_err("no boards").to_string();
    assert!(e.contains("`plain`") && e.contains("none"), "{e}");
}

#[test]
fn a_family_registers_once_however_often_it_is_named() {
    let mut c = Catalog::new();
    let mut runs = 0;
    let mut nested = 0;
    for _ in 0..3 {
        c.family("outer", |c| {
            runs += 1;
            // A family registering the families its boards name, one of
            // which names this one back: the second visit is a no-op.
            c.family("inner", |c| {
                nested += 1;
                c.family("outer", |_| unreachable!("outer is already registered"))?;
                c.add_machine(&PLAIN)
            })
        })
        .expect("it registers");
    }
    assert_eq!((runs, nested), (1, 1));
    assert!(c.has_family("outer") && c.has_family("inner"));
    assert_eq!(c.families().collect::<Vec<_>>(), ["inner", "outer"]);
    assert_eq!(c.machines(), [&PLAIN]);
}

#[test]
fn a_family_that_fails_can_be_registered_again() {
    let mut c = Catalog::new();
    let failed = c.family("flaky", |_| {
        Err(Error::Config {
            at: "test".to_string(),
            message: "no".to_string(),
        })
    });
    assert!(failed.is_err());
    assert!(!c.has_family("flaky"));
    c.family("flaky", |c| c.add_machine(&PLAIN))
        .expect("the second try runs");
    assert!(c.has_family("flaky"));
}

#[test]
fn the_same_board_twice_is_one_board_and_two_of_a_name_are_a_clash() {
    static IMPOSTOR: CatalogEntry = CatalogEntry {
        name: "plain",
        summary: "not the same board",
        media: &[],
        source: "",
    };
    let mut c = Catalog::new();
    c.add_machine(&PLAIN).expect("first");
    c.add_machine(&PLAIN).expect("the same entry again");
    assert_eq!(c.machines().len(), 1);
    let e = c.add_machine(&IMPOSTOR).expect_err("a clash").to_string();
    assert!(e.contains("plain"), "{e}");
    c.add_template("chip", CHIP).expect("first");
    c.add_template("chip", CHIP).expect("the same text again");
    assert!(c.add_template("chip", "").is_err());
}

#[test]
fn a_board_reaches_its_chip_through_the_catalog() {
    let mut c = Catalog::new();
    c.family("test", |c| {
        c.add_template("chip", CHIP)?;
        c.add_machine(&BOARD)
    })
    .expect("it registers");
    assert_eq!(c.template("chip"), Some(CHIP));
    assert_eq!(c.machine("board.machine"), Some(&BOARD));
    assert_eq!(c.includes().names().collect::<Vec<_>>(), ["board", "chip"]);
    let (m, _) = c.build("board", &[]).expect("it builds");
    assert_eq!(m.name(), "board");
    assert!(m.device("lo.ram").is_some() && m.device("hi.ram").is_some());

    // The same build through the free function, given the same options,
    // is the same machine.
    let direct = crate::machine::build(BOARD.name, BOARD.source, c.registry(), &c.build_options())
        .expect("it builds");
    assert_eq!(m.state_hash().unwrap(), direct.state_hash().unwrap());

    // And without the catalog's includes the board cannot be assembled.
    let bare = crate::machine::build(
        BOARD.name,
        BOARD.source,
        c.registry(),
        &BuildOptions::new().with_bindings(c.bindings().clone()),
    )
    .expect_err("no includes")
    .to_string();
    assert!(bare.contains("chip.machine"), "{bare}");
}

#[test]
fn the_built_machine_carries_the_catalogs_migrations() {
    let mut c = Catalog::new();
    c.migrations_mut()
        .register("test.class", 1, step)
        .expect("one step");
    c.add_machine(&PLAIN).expect("a board");
    let (m, _) = c.build("plain", &[]).expect("it builds");
    assert_eq!(m.migrations().steps_for("test.class"), [1]);
    // A clone of the options shares the table rather than copying it, and
    // a later registration does not reach a machine already built.
    c.migrations_mut()
        .register("test.class", 2, step)
        .expect("another");
    assert_eq!(m.migrations().steps_for("test.class"), [1]);
    assert_eq!(c.migrations().steps_for("test.class"), [1, 2]);
}

#[test]
fn builtins_and_generated_firmware_are_found_by_board_name_or_file() {
    let mut c = Catalog::new();
    c.add_builtins("plain", &IMAGES);
    c.add_generated_firmware("plain", GeneratedFirmware::new("bios", firmware));
    assert_eq!(c.builtins("plain.machine"), &IMAGES);
    let fw = c
        .generated_firmware("boards/plain.machine")
        .expect("by path");
    assert_eq!(fw.slot, "bios");
    assert_eq!((fw.generate)("ab", "cde"), [2, 3]);
    assert!(c.generated_firmware("other").is_none());
}

#[test]
fn boards_take_the_order_asked_for_and_the_rest_keep_theirs() {
    let mut c = Catalog::new();
    c.add_machine(&BOARD).expect("board");
    c.add_machine(&PLAIN).expect("plain");
    let names = |c: &Catalog| c.machines().iter().map(|m| m.name).collect::<Vec<_>>();
    c.order_machines(&["plain", "absent"]);
    assert_eq!(names(&c), ["plain", "board"]);
    // Nothing named: the order they already had.
    c.order_machines(&[]);
    assert_eq!(names(&c), ["plain", "board"]);
    c.order_machines(&["board", "plain"]);
    assert_eq!(names(&c), ["board", "plain"]);
}

fn no_capture(_: &mut BuildOptions) -> Result<()> {
    Ok(())
}

fn no_scanout(
    _: &HostObjects,
    _: &Machine,
) -> Option<alloc::boxed::Box<dyn crate::host::display::Scanout>> {
    None
}

#[test]
fn display_hooks_are_kept_in_rank_order_and_once_by_name() {
    let hook = |name, rank| DisplayHook::new(name, rank, no_capture, no_scanout);
    let mut c = Catalog::new();
    c.add_display_hook(hook("fb", DisplayHook::FRAMEBUFFER));
    c.add_display_hook(hook("panel", DisplayHook::PANEL));
    c.add_display_hook(hook("chip-a", DisplayHook::VIDEO));
    c.add_display_hook(hook("engine", DisplayHook::ENGINE));
    c.add_display_hook(hook("chip-b", DisplayHook::VIDEO));
    c.add_display_hook(hook("panel", DisplayHook::VIDEO));
    let names: Vec<_> = c.hooks().display().iter().map(|h| h.name).collect();
    // Ties stay in registration order; a second hook of one name is ignored.
    assert_eq!(names, ["chip-a", "chip-b", "engine", "panel", "fb"]);
}

#[test]
fn versions_follow_the_first_registration_including_nested_families() {
    assert_eq!(crate::VERSION, env!("CARGO_PKG_VERSION"));
    let mut c = Catalog::new();
    c.versioned_family("outer", "1.0", |c| {
        c.family("legacy", |_| Ok(()))?;
        c.versioned_family("inner", "0.9", |c| {
            c.versioned_family("outer", "1.0", |_| unreachable!())
        })
    })
    .unwrap();
    c.versioned_family("legacy", "2.0", |_| unreachable!())
        .unwrap();
    c.family("inner", |_| unreachable!()).unwrap();
    assert!(
        c.versioned_family("outer", "1.1", |_| unreachable!())
            .is_err()
    );
    assert_eq!(
        c.family_versions().collect::<Vec<_>>(),
        [
            ("inner", Some("0.9")),
            ("legacy", None),
            ("outer", Some("1.0"))
        ]
    );
    assert_eq!(
        c.families().collect::<Vec<_>>(),
        ["inner", "legacy", "outer"]
    );
}

#[test]
fn a_failed_registration_does_not_leave_a_version() {
    let mut c = Catalog::new();
    assert!(
        c.versioned_family("retry", "1", |_| Err(clash("device", "test")))
            .is_err()
    );
    assert_eq!(c.family_versions().next(), None);
    c.versioned_family("retry", "2", |_| Ok(())).unwrap();
    assert_eq!(c.family_versions().next(), Some(("retry", Some("2"))));
}
