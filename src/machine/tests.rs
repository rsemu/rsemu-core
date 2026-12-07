//! Cross-cutting tests for the machine-description front end.
//!
//! Per-module behaviour is tested beside the code it belongs to; what lives
//! here needs the whole pipeline:
//!
//! * the worked NES example from `ROADMAP.md` §5, parsed into the expected
//!   tree — the language's acceptance test;
//! * the phase-2 gate fixture: a `template` instantiated four times inside a
//!   loop, from an `include`d file, with `param` overrides (§13);
//! * **golden error messages**, asserted character for character, because §13
//!   asks for error-message golden tests and because a diagnostic that drifts
//!   silently is a regression nobody notices;
//! * robustness: every truncation of a valid file, and a pile of generated
//!   garbage, must produce an error rather than a panic.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::core::Error;
use crate::machine::ast::{Expr, Stmt};
use crate::machine::resolver::ResolveOptions;
use crate::machine::sources::{MemoryLoader, SourceMap};
use crate::machine::span::SourceFile;
use crate::machine::validate::{ClassTable, ValidateOptions, validate};
use crate::machine::{parse, parse_file, resolve, resolve_file};

/// §5's worked example, copied exactly, comments and all.
const NES: &str = r#"machine "nes" {
  param region = "ntsc"

  # One crystal, so every domain below is exactly related to every other.
  # The literal is rational because the real frequency is not an integer;
  # it affects wall-clock rate only, never the CPU:PPU ratio.
  osc master = 236250000/11 Hz           # 21477272.72… — NTSC colorburst × 6

  space cpubus  { width = 16, unassigned = open-bus }
  space ppubus  { width = 14, unassigned = open-bus }

  object ram "wram" { size = 2K }

  object cpu "mos6502" {
    clock  = master / 12                 # PPU advances exactly 3 dots per cycle
    space  = cpubus
    engine = "interp"
  }
  object ppu "nes.ppu" { clock = master / 4, space = ppubus }
  object apu "nes.apu" { clock = master / 12 }

  map cpubus 0x0000 size 0x2000 = mirror(wram)      # 2K mirrored 4×
  map cpubus 0x2000 size 0x2000 = mirror(ppu.regs)
  map cpubus 0x4000 size 0x0020 = apu.regs

  wire ppu.nmi   -> cpu.nmi
  wire apu.irq   -> cpu.irq
  wire cart.irq  -> cpu.irq                          # wired-OR, declared once
}
"#;

/// The phase-2 gate fixture in miniature: `include`, `template`, indexed
/// instantiation and `param` override in one file (§13).
const TEMPLATED: &str = r#"# A fragment pulled in from the search path.
include "pci-common.machine"

param cores = 4
param ram   = 4M

template cpu_complex(id, clock, l2 = 512K) {
  object cpu$id "riscv64" { clock = clock, space = mem$id }
  object l2$id "cache"    { size = l2 }
  wire cpu$id.irq -> plic.in$id
}

machine "quad" {
  osc master = 1 GHz

  for i in 0..4 {
    instance core$i = cpu_complex(id = i, clock = master / (i + 1))
  }

  for j in 0..=1 {
    object bank${j * 2} "ram" { size = ram / 2 }
  }
}
"#;

fn dump(name: &str, text: &str) -> String {
    let src = SourceFile::new(name, text);
    parse(&src)
        .unwrap_or_else(|d| panic!("{}", d.render(&src)))
        .dump()
}

fn render_error(text: &str) -> String {
    let src = SourceFile::new("nes.machine", text);
    parse(&src).expect_err("should fail").render(&src)
}

#[test]
fn the_nes_example_parses_into_the_expected_tree() {
    assert_eq!(
        dump("nes.machine", NES),
        r#"machine "nes" {
  param region = "ntsc"
  osc master = (236250000 / 11) Hz
  space cpubus { width = 16, unassigned = open-bus }
  space ppubus { width = 14, unassigned = open-bus }
  object ram "wram" { size = 2048 }
  object cpu "mos6502" { clock = (master / 12), space = cpubus, engine = "interp" }
  object ppu "nes.ppu" { clock = (master / 4), space = ppubus }
  object apu "nes.apu" { clock = (master / 12) }
  map cpubus 0 size 8192 = mirror(wram)
  map cpubus 8192 size 8192 = mirror(ppu.regs)
  map cpubus 16384 size 32 = apu.regs
  wire ppu.nmi -> cpu.nmi
  wire apu.irq -> cpu.irq
  wire cart.irq -> cpu.irq
}
"#
    );
}

#[test]
fn the_nes_master_clock_is_an_exact_rational() {
    let unit = parse_file("nes.machine", NES).expect("parses");
    let Stmt::Machine(machine) = &unit.stmts[0] else {
        panic!("expected a machine block");
    };
    assert_eq!(machine.name.node, "nes");

    let Stmt::Osc(osc) = &machine.body[1] else {
        panic!("expected the oscillator");
    };
    assert_eq!(osc.name.as_literal(), Some("master"));
    let hz = osc.frequency_hz().expect("a literal frequency");
    assert_eq!(hz.numerator(), 236_250_000);
    assert_eq!(hz.denominator(), 11);
    // 21477272.72…: exactly what §5 says it is, and not an integer.
    assert!(!hz.is_integer());

    // The point of keeping it rational: the CPU:PPU ratio stays exactly 3.
    let cpu = hz
        .checked_div(crate::machine::Rational::from_int(12))
        .expect("in range");
    let ppu = hz
        .checked_div(crate::machine::Rational::from_int(4))
        .expect("in range");
    assert_eq!(ppu.checked_div(cpu).and_then(|r| r.to_integer()), Some(3));
}

#[test]
fn the_nes_examples_statements_are_the_graph_it_describes() {
    let unit = parse_file("nes.machine", NES).expect("parses");
    let Stmt::Machine(machine) = &unit.stmts[0] else {
        panic!("expected a machine block");
    };

    let objects: Vec<&str> = machine
        .body
        .iter()
        .filter_map(|s| match s {
            Stmt::Object(o) => o.name.as_literal(),
            _ => None,
        })
        .collect();
    assert_eq!(objects, ["ram", "cpu", "ppu", "apu"]);

    let maps: Vec<(u64, u64)> = machine
        .body
        .iter()
        .filter_map(|s| match s {
            Stmt::Map(m) => match (&m.base, &m.size) {
                (Expr::Num(base), Expr::Num(size)) => Some((base.node.value, size.node.value)),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(maps, [(0x0000, 0x2000), (0x2000, 0x2000), (0x4000, 0x20)]);

    // Three sources, one destination: the wired-OR §5 mentions is expressible
    // without the parser knowing what a wired-OR is.
    let wires: Vec<(String, String)> = machine
        .body
        .iter()
        .filter_map(|s| match s {
            Stmt::Wire(w) => Some((
                w.from.as_literal().unwrap_or_default(),
                w.to.as_literal().unwrap_or_default(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        wires,
        [
            ("ppu.nmi".to_string(), "cpu.nmi".to_string()),
            ("apu.irq".to_string(), "cpu.irq".to_string()),
            ("cart.irq".to_string(), "cpu.irq".to_string()),
        ]
    );
}

#[test]
fn include_template_and_indexed_instantiation_parse() {
    assert_eq!(
        dump("quad.machine", TEMPLATED),
        r#"include "pci-common.machine"
param cores = 4
param ram = 4194304
template cpu_complex(id, clock, l2 = 524288) {
  object cpu$id "riscv64" { clock = clock, space = mem$id }
  object l2$id "cache" { size = l2 }
  wire cpu$id.irq -> plic.in$id
}
machine "quad" {
  osc master = 1 GHz
  for i in 0..4 {
    instance core$i = cpu_complex(id = i, clock = (master / (i + 1)))
  }
  for j in 0..=1 {
    object bank${(j * 2)} "ram" { size = (ram / 2) }
  }
}
"#
    );
}

#[test]
fn parsing_is_deterministic() {
    // No hashing anywhere in the front end, so two runs are byte-identical.
    assert_eq!(dump("nes.machine", NES), dump("nes.machine", NES));
    assert_eq!(dump("q.machine", TEMPLATED), dump("q.machine", TEMPLATED));
}

// ---- golden diagnostics --------------------------------------------------
//
// These four are asserted exactly. They are the messages a first-time user
// sees, so a change here is a decision, not an accident.

#[test]
fn golden_missing_brace() {
    assert_eq!(
        render_error("machine \"nes\" {\n  object ram \"wram\"\n"),
        "\
error: expected `}`, found end of file
 --> nes.machine:3:1
  |
3 |
  | ^

note: this `{` is never closed
 --> nes.machine:1:15
  |
1 | machine \"nes\" {
  |               ^"
    );
}

#[test]
fn golden_unknown_keyword() {
    assert_eq!(
        render_error("machine \"nes\" {\n  objekt ram \"wram\" { size = 2K }\n}\n"),
        "\
error: unknown statement `objekt`; expected one of `machine`, `param`, `osc`, `space`, `object`, `map`, `wire`, `threading`, `include`, `template`, `instance`, `for`
 --> nes.machine:2:3
  |
2 |   objekt ram \"wram\" { size = 2K }
  |   ^^^^^^"
    );
}

#[test]
fn golden_bad_number() {
    assert_eq!(
        render_error("machine \"nes\" {\n  object ram \"wram\" { size = 2Kb2 }\n}\n"),
        "\
error: unknown suffix `Kb2`; expected a size (`K`, `M`, `G`, `T`) or a duration (`ns`, `us`, `ms`, `s`)
 --> nes.machine:2:31
  |
2 |   object ram \"wram\" { size = 2Kb2 }
  |                               ^^^"
    );
}

#[test]
fn golden_unterminated_string() {
    assert_eq!(
        render_error("machine \"nes\" {\n  object ram \"wram { size = 2K }\n}\n"),
        "\
error: unterminated string literal
 --> nes.machine:2:14
  |
2 |   object ram \"wram { size = 2K }
  |              ^"
    );
}

#[test]
fn golden_error_through_the_crate_error_type() {
    // What `rsemu run nes.machine` prints: location, message, caret, once.
    let err = parse_file(
        "nes.machine",
        "machine \"nes\" {\n  osc master = 1 Hertz\n}\n",
    )
    .expect_err("should fail");
    assert_eq!(
        err.to_string(),
        "\
nes.machine:2:18: expected a frequency unit (`Hz`, `kHz`, `MHz` or `GHz`), found `Hertz`
  |
2 |   osc master = 1 Hertz
  |                  ^^^^^"
    );
    let Error::Config { at, .. } = &err else {
        panic!("expected a config error");
    };
    assert_eq!(at, "nes.machine:2:18");
}

// ---- robustness ----------------------------------------------------------

#[test]
fn every_truncation_of_a_valid_file_is_an_error_not_a_panic() {
    for source in [NES, TEMPLATED] {
        for cut in 0..=source.len() {
            if !source.is_char_boundary(cut) {
                continue;
            }
            let src = SourceFile::new("t.machine", &source[..cut]);
            // The result is irrelevant; not panicking is the assertion. A
            // prefix that happens to be a whole file parses fine.
            if let Err(d) = parse(&src) {
                // Rendering must survive every span the parser can produce,
                // including one at end of file.
                assert!(!d.render(&src).is_empty());
            }
        }
    }
}

#[test]
fn generated_garbage_never_panics() {
    // A deterministic LCG rather than a random source: the dependency budget
    // is zero, and a fuzz failure nobody can reproduce is not a finding. The
    // real fuzz target (§13) is a separate, longer-running job.
    const ALPHABET: &[u8] = b"machine{}\"#$-0123456789xKHz/*+.,=>()[] \n\t_objectmapwirefor..=";
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };

    for case in 0..2000 {
        let len = case % 97;
        let mut text = String::with_capacity(len);
        for _ in 0..len {
            let byte = ALPHABET[next() % ALPHABET.len()];
            text.push(byte as char);
        }
        let src = SourceFile::new("fuzz.machine", &text);
        if let Err(d) = parse(&src) {
            assert!(!d.render(&src).is_empty());
        }
    }
}

#[test]
fn adversarial_shapes_are_refused_cleanly() {
    for text in [
        "",
        "\u{0}",
        "\u{feff}machine \"a\" {}",
        "machine",
        "machine \"",
        "machine \"a\" { osc x = 1/0 Hz }",
        "param x = 0x",
        "param x = 99999999999999999999999999",
        "param x = 1 % 0",
        "for i in 0..0 {}",
        "wire . -> .",
        "object $ \"c\"",
        "map m 0 size 0 = ",
        "include",
        "template t(",
        "instance a = ",
        "space s { a = { b = { c = 1 } } }",
        "#",
        "$",
        "..",
        "->",
    ] {
        let src = SourceFile::new("t.machine", text);
        if let Err(d) = parse(&src) {
            let rendered = d.render(&src);
            assert!(rendered.starts_with("error: "), "{rendered}");
            assert!(rendered.contains("t.machine:"), "{rendered}");
        }
    }
}

#[test]
fn a_deeply_nested_tree_is_refused_rather_than_overflowing_the_stack() {
    // Both nesting axes, at a depth that would certainly overflow if the guard
    // were missing. The cap also bounds the depth of the tree that gets
    // dropped, which is the second way a parser like this blows the stack.
    let mut text = String::from("param x = ");
    for _ in 0..100_000 {
        text.push('(');
    }
    let src = SourceFile::new("t.machine", &text);
    assert!(parse(&src).is_err());

    let mut blocks = String::new();
    for _ in 0..100_000 {
        blocks.push_str("template t {");
    }
    let src = SourceFile::new("t.machine", &blocks);
    assert!(parse(&src).is_err());

    let mut lists = String::from("param x = ");
    for _ in 0..100_000 {
        lists.push('[');
    }
    let src = SourceFile::new("t.machine", &lists);
    assert!(parse(&src).is_err());
}

// ---- the whole pipeline --------------------------------------------------

/// §5's own example, all the way through resolve and validate.
///
/// Two corrections, and they are the point of this test: §5's example maps
/// `mirror(wram)` when the object it declared is called `ram` (`wram` is its
/// *class*), and wires `cart.irq -> cpu.irq` without declaring a cartridge.
/// Neither is visible to a parser; both are exactly what this stage exists to
/// catch, and the golden test below pins the message for the first.
#[test]
fn the_nes_example_resolves_and_validates() {
    let text = NES.replacen("mirror(wram)", "mirror(ram)", 1).replacen(
        "  map cpubus",
        "  object cart \"nes.cart\" { }\n\n  map cpubus",
        1,
    );
    let machine = resolve_file("nes.machine", &text, &ResolveOptions::new())
        .unwrap_or_else(|e| panic!("{e}"));

    assert_eq!(machine.name, "nes");
    assert_eq!(machine.oscillators.len(), 1);
    assert_eq!(machine.spaces.len(), 2);
    assert_eq!(machine.objects.len(), 5);
    assert_eq!(machine.maps.len(), 3);
    assert_eq!(machine.wires.len(), 3);
    validate(&machine, &ClassTable::new(), &ValidateOptions::new()).expect("valid");
}

/// §5's example as literally written is rejected, and the message says what
/// was in scope — `mirror(wram)` names the class, not the object.
#[test]
fn golden_the_roadmaps_own_example_names_an_object_that_does_not_exist() {
    let err = resolve_file("nes.machine", NES, &ResolveOptions::new()).expect_err("no `wram`");
    assert_eq!(
        err.to_string(),
        "\
nes.machine:22:42: no object named `wram`; objects in scope are `ram`, `cpu`, `ppu`, `apu`
   |
22 |   map cpubus 0x0000 size 0x2000 = mirror(wram)      # 2K mirrored 4×
   |                                          ^^^^"
    );

    // And with that corrected, the undeclared cartridge is next.
    let fixed = NES.replacen("mirror(wram)", "mirror(ram)", 1);
    let err = resolve_file("nes.machine", &fixed, &ResolveOptions::new()).expect_err("no cart");
    assert!(
        err.to_string()
            .starts_with("nes.machine:28:8: no object named `cart`;"),
        "{err}"
    );
}

/// The phase-2 gate (§13): `include` + `template` + indexed instantiation +
/// `param` override, resolved into objects with the names they should have.
#[test]
fn the_gate_fixture_resolves_through_every_hard_feature() {
    let mut map = SourceMap::new();
    let root = map.add("quad.machine", TEMPLATED).expect("fits");
    let mut loader = MemoryLoader::new().with(
        "pci-common.machine",
        "space mem0 { width = 32 }\nspace mem1 { width = 32 }\n\
         space mem2 { width = 32 }\nspace mem3 { width = 32 }\n\
         object plic \"riscv.plic\" { }\n",
    );
    let options = ResolveOptions::new().with_param("ram", "16M");
    let machine = resolve(&mut map, root, &mut loader, &options)
        .unwrap_or_else(|d| panic!("{}", map.render(&d)));

    let names: Vec<&str> = machine.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "plic",
            "core0.cpu0",
            "core0.l20",
            "core1.cpu1",
            "core1.l21",
            "core2.cpu2",
            "core2.l22",
            "core3.cpu3",
            "core3.l23",
            "bank0",
            "bank2",
        ]
    );
    // Four instantiations, four wires into the interrupt controller.
    assert_eq!(machine.wires.len(), 4);
    assert_eq!(machine.fan_in(machine.wires[0].to.object, "in0"), 1);
    // `size = ram / 2` with `-p ram=16M`.
    assert_eq!(
        machine
            .object_named("bank2")
            .expect("declared")
            .1
            .props
            .get("size"),
        Some(&crate::core::props::Value::Size(8 << 20))
    );
    validate(&machine, &ClassTable::new(), &ValidateOptions::new()).expect("valid");
}

#[test]
fn the_whole_pipeline_is_deterministic() {
    let a = resolve_file("q.machine", NES, &ResolveOptions::new());
    let b = resolve_file("q.machine", NES, &ResolveOptions::new());
    assert_eq!(a.map_err(|e| e.to_string()), b.map_err(|e| e.to_string()));
}

#[test]
fn generated_garbage_never_panics_in_the_resolver_either() {
    // The same deterministic LCG as the parser's fuzz smoke test, run through
    // the whole pipeline: resolution must fail, never panic.
    const ALPHABET: &[u8] =
        b"machine{}\"#$-0123456789xKHz/*+.,=>()[] \n\t_objectmapwirefor..=osc space param template instance";
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };

    for case in 0..2000 {
        let len = case % 137;
        let mut text = String::with_capacity(len);
        for _ in 0..len {
            text.push(ALPHABET[next() % ALPHABET.len()] as char);
        }
        let mut map = SourceMap::new();
        let root = map.add("fuzz.machine", &text).expect("fits");
        let mut loader = MemoryLoader::new().with("fuzz.machine", &text);
        match resolve(&mut map, root, &mut loader, &ResolveOptions::new()) {
            Ok(machine) => {
                let _ = validate(&machine, &ClassTable::new(), &ValidateOptions::new());
            }
            Err(d) => assert!(!map.render(&d).is_empty()),
        }
    }
}

/// A PPU with no address space of its own is refused, by name.
///
/// The check used to live in `Device::realize`, which cannot see one: the
/// realizer maps every region first and hands a device its space at *bind*
/// time, so a described PPU has no bus yet when realize runs. Moving it to
/// `Instance::bind` is what makes this message reachable at all — a PPU with no
/// pattern tables would otherwise come up rendering the open bus.
#[cfg(all(feature = "dev-nes-ppu", feature = "cpu-mos6502"))]
#[test]
fn a_ppu_without_an_address_space_is_refused() {
    const TEXT: &str = r#"machine "headless" {
  osc master = 236250000/11 Hz
  space cpubus { width = 16, unassigned = open-bus }
  object ppu "nes.ppu" { clock = master / 4 }
  map cpubus 0x2000 size 0x2000 = ppu.regs
}"#;
    let err = build_text("headless.machine", TEXT).expect_err("a PPU with no bus is not a machine");
    assert!(err.contains("ppu"), "{err}");
    assert!(err.contains("space = ppubus"), "{err}");
}

/// A device that declares itself lazily advanced needs a clock domain.
///
/// Its tick is counted in one, so catch-up has no target without it — and the
/// failure without the check is silence, which is the worst kind.
#[cfg(all(feature = "dev-nes-ppu", feature = "cpu-mos6502"))]
#[test]
fn a_lazily_advanced_device_without_a_clock_is_refused() {
    const TEXT: &str = r#"machine "unclocked" {
  osc master = 236250000/11 Hz
  space cpubus { width = 16, unassigned = open-bus }
  space ppubus { width = 14, unassigned = open-bus }
  object ppu "nes.ppu" { space = ppubus }
  map cpubus 0x2000 size 0x2000 = ppu.regs
}"#;
    let err = build_text("unclocked.machine", TEXT).expect_err("catch-up needs a domain");
    assert!(err.contains("advanced on access"), "{err}");
}

// ---------------------------------------------------------------------------
// `threading` — the one scheduler fact a board is entitled to state
// ---------------------------------------------------------------------------

/// A minimal board that declares the mode it wants.
///
/// One oscillator, one space, no objects: everything here is about the
/// statement, and a board with devices would only add ways for the test to
/// fail for another reason.
const DECLARED: &str = r#"machine "declared" {
  threading parallel
  osc master = 1 MHz
  space bus { width = 16 }
}
"#;

#[test]
fn a_machine_file_can_declare_its_threading_mode() {
    let m = resolve_file("declared.machine", DECLARED, &ResolveOptions::new())
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        m.threading,
        Some(crate::core::sched::ThreadingMode::Parallel)
    );
    assert!(
        m.threading_span.is_some(),
        "the span is kept so a diagnostic can point at it"
    );
}

#[test]
fn a_file_that_says_nothing_leaves_the_mode_to_the_caller() {
    let text = DECLARED.replace("  threading parallel\n", "");
    let m = resolve_file("declared.machine", &text, &ResolveOptions::new())
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(m.threading, None);
}

#[test]
fn threading_deterministic_is_a_thing_a_board_may_say() {
    let text = DECLARED.replace("parallel", "deterministic");
    let m = resolve_file("declared.machine", &text, &ResolveOptions::new())
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        m.threading,
        Some(crate::core::sched::ThreadingMode::Deterministic)
    );
}

#[test]
fn threading_accel_is_not_a_property_of_a_board() {
    let text = DECLARED.replace("parallel", "accel");
    let err = resolve_file("declared.machine", &text, &ResolveOptions::new())
        .expect_err("`accel` says the host is executing the guest, not what the board is");
    let text = err.to_string();
    assert!(text.contains("--accel"), "{text}");
}

#[test]
fn an_unknown_threading_word_is_a_diagnostic_and_not_a_silent_default() {
    let text = DECLARED.replace("parallel", "fast");
    let err = resolve_file("declared.machine", &text, &ResolveOptions::new())
        .expect_err("`fast` is not a mode");
    let text = err.to_string();
    assert!(text.contains("`threading fast` is not a mode"), "{text}");
}

#[test]
fn two_threading_statements_that_disagree_are_refused() {
    let text = DECLARED.replace(
        "  threading parallel\n",
        "  threading parallel\n  threading deterministic\n",
    );
    let err = resolve_file("declared.machine", &text, &ResolveOptions::new())
        .expect_err("there is no defensible way to pick one");
    let text = err.to_string();
    assert!(text.contains("contradicts"), "{text}");
}

#[test]
fn two_threading_statements_that_agree_are_fine() {
    // A template or a `for` body can legitimately emit the same declaration
    // twice, and refusing that would make the statement unusable inside one.
    let text = DECLARED.replace(
        "  threading parallel\n",
        "  threading parallel\n  threading parallel\n",
    );
    let m = resolve_file("declared.machine", &text, &ResolveOptions::new())
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        m.threading,
        Some(crate::core::sched::ThreadingMode::Parallel)
    );
}

#[test]
fn a_threading_statement_survives_a_round_trip_through_the_printer() {
    let once = dump("declared.machine", DECLARED);
    assert!(once.contains("threading parallel"), "{once}");
    let twice = dump("declared.machine", &once);
    assert_eq!(once, twice, "printing is idempotent");
}

/// Build `text` with this build's registry, bindings and class table.
#[cfg(all(feature = "dev-nes-ppu", feature = "cpu-mos6502"))]
fn build_text(name: &str, text: &str) -> Result<crate::machine::Machine, String> {
    let options = crate::machine::catalog::build_options().expect("this build's classes");
    let registry = crate::machine::catalog::registry().expect("this build's registry");
    crate::machine::build(name, text, &registry, &options).map_err(|e| e.to_string())
}

/// A whole-board reset a device asks for is carried out by `run_for` too, not
/// only by `run_quantum`. The CLI and every frontend drive the machine through
/// `run_until`; the navi's hot reboot used to be ignored there, leaving the
/// guest spinning where it asked to be reset.
#[cfg(feature = "dev-watchdog-pin")]
#[test]
fn run_for_honours_a_requested_board_reset() {
    const TEXT: &str = r#"machine "resettable" {
  osc tick = 1000 Hz
  object wdt "watchdog.pin" { clock = tick, timeout = 10, scope = "machine" }
}"#;
    let options = crate::machine::catalog::build_options().expect("this build's classes");
    let registry = crate::machine::catalog::registry().expect("this build's registry");
    let mut machine = crate::machine::build("resettable.machine", TEXT, &registry, &options)
        .expect("a watchdog and a clock are a machine");
    let request = alloc::sync::Arc::clone(machine.reset_request().expect("the machine's request"));
    request.request();
    machine
        .run_for(crate::core::clock::GlobalTime::from_nanos(5_000_000))
        .expect("runs");
    assert_eq!(
        request.take(),
        None,
        "the run took the request and reset the board"
    );
    // The run consumed the request, so the caller reads the count instead.
    assert_eq!(machine.requested_resets(), 1);
    assert_eq!(
        machine.last_requested_reset(),
        Some(crate::core::device::ResetKind::Warm)
    );
    // A wake outranks a warm request made in the same quantum, and it is one
    // reset, not two.
    request.request();
    request.request_wake();
    machine
        .run_for(crate::core::clock::GlobalTime::from_nanos(5_000_000))
        .expect("runs");
    assert_eq!(machine.requested_resets(), 2);
    assert_eq!(
        machine.last_requested_reset(),
        Some(crate::core::device::ResetKind::Wake)
    );
    // A reset the caller performs itself is not a requested one.
    machine.reset(crate::core::device::ResetKind::Warm);
    assert_eq!(machine.requested_resets(), 2);
    // Nor does a run in which nothing asked.
    machine
        .run_for(crate::core::clock::GlobalTime::from_nanos(5_000_000))
        .expect("runs");
    assert_eq!(machine.requested_resets(), 2);
}

/// Two machines built from one options value have a reset request each: the
/// options' host-object table is shared between them, and a request filed
/// there was taken by whichever ran a quantum boundary first.
#[cfg(feature = "dev-watchdog-pin")]
#[test]
fn machines_built_from_one_options_value_reset_independently() {
    const TEXT: &str = r#"machine "resettable" {
  osc tick = 1000 Hz
  object wdt "watchdog.pin" { clock = tick, timeout = 10, scope = "machine" }
}"#;
    let options = crate::machine::catalog::build_options().expect("this build's classes");
    let registry = crate::machine::catalog::registry().expect("this build's registry");
    let build = || {
        crate::machine::build("resettable.machine", TEXT, &registry, &options)
            .expect("a watchdog and a clock are a machine")
    };
    let mut asked = build();
    let mut other = build();
    let request = alloc::sync::Arc::clone(asked.reset_request().expect("a request"));
    assert!(!alloc::sync::Arc::ptr_eq(
        &request,
        other.reset_request().expect("a request")
    ));
    assert!(
        crate::core::device::MachineReset::open(&options.realize.hosts)
            .map(|shared| !alloc::sync::Arc::ptr_eq(&shared, &request))
            .unwrap_or(true),
        "the request is not filed in the shared table"
    );
    request.request();
    // The other machine runs first and must leave the request where it is.
    other
        .run_for(crate::core::clock::GlobalTime::from_nanos(1_000_000))
        .expect("runs");
    assert_eq!(other.requested_resets(), 0);
    asked
        .run_for(crate::core::clock::GlobalTime::from_nanos(1_000_000))
        .expect("runs");
    assert_eq!(asked.requested_resets(), 1);
    assert_eq!(other.requested_resets(), 0);

    // A chip-scoped request is the machine's own just the same.
    request.request_scope("wdt");
    other
        .run_for(crate::core::clock::GlobalTime::from_nanos(1_000_000))
        .expect("runs");
    assert_eq!(
        request.take_scopes(),
        alloc::vec![alloc::string::String::from("wdt")],
        "still pending for the machine it was made on"
    );
}
