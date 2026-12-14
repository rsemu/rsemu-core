use super::*;
use crate::machine::sources::{MemoryLoader, NoIncludes};

/// Resolve one file with no includes, returning the machine.
fn machine(text: &str) -> Resolved {
    let mut map = SourceMap::new();
    let root = map.add("m.machine", text).expect("fits");
    match resolve(&mut map, root, &mut NoIncludes, &ResolveOptions::new()) {
        Ok(m) => m,
        Err(d) => panic!("{}", map.render(&d)),
    }
}

/// Resolve one file and render the diagnostic it must produce.
fn error(text: &str) -> String {
    let mut map = SourceMap::new();
    let root = map.add("m.machine", text).expect("fits");
    let diag =
        resolve(&mut map, root, &mut NoIncludes, &ResolveOptions::new()).expect_err("should fail");
    map.render(&diag)
}

/// Resolve a file plus a search path, returning the machine.
fn with_includes(text: &str, loader: &mut MemoryLoader, options: &ResolveOptions) -> Resolved {
    let mut map = SourceMap::new();
    let root = map.add("m.machine", text).expect("fits");
    match resolve(&mut map, root, loader, options) {
        Ok(m) => m,
        Err(d) => panic!("{}", map.render(&d)),
    }
}

/// The same, rendering the diagnostic instead.
fn include_error(text: &str, loader: &mut MemoryLoader) -> String {
    let mut map = SourceMap::new();
    let root = map.add("m.machine", text).expect("fits");
    let diag = resolve(&mut map, root, loader, &ResolveOptions::new()).expect_err("should fail");
    map.render(&diag)
}

/// §5's worked example, with the cartridge its `wire cart.irq` implies.
const NES: &str = r#"machine "nes" {
  param region = "ntsc"

  osc master = 236250000/11 Hz

  space cpubus  { width = 16, unassigned = open-bus }
  space ppubus  { width = 14, unassigned = open-bus }

  object ram "wram" { size = 2K }

  object cpu "mos6502" {
    clock  = master / 12
    space  = cpubus
    engine = "interp"
  }
  object ppu "nes.ppu" { clock = master / 4, space = ppubus }
  object apu "nes.apu" { clock = master / 12 }
  object cart "nes.cart" { }

  map cpubus 0x0000 size 0x2000 = mirror(ram)
  map cpubus 0x2000 size 0x2000 = mirror(ppu.regs)
  map cpubus 0x4000 size 0x0020 = apu.regs

  wire ppu.nmi   -> cpu.nmi
  wire apu.irq   -> cpu.irq
  wire cart.irq  -> cpu.irq
}
"#;

#[test]
fn numbered_properties_resolve_alongside_substitutions_and_subtraction() {
    let m = machine(
        r#"machine "m" {
            param n = 4
            object chip "tropic.tropic01" {
                pairing-key-0 = "zero"
                pairing-key-1 = "one"
                pairing-key${"-2"} = "two"
                pairing-key-3 = "three"
            }
            object io "device" { pin-12 = n-1, ${"pin"}-13 = n - 2 }
        }"#,
    );
    let keys = &m.objects[0].props;
    for (n, text) in ["zero", "one", "two", "three"].into_iter().enumerate() {
        assert_eq!(
            keys.get(&format!("pairing-key-{n}"))
                .and_then(Value::as_str),
            Some(text)
        );
    }
    let io = &m.objects[1].props;
    assert_eq!(io.get("pin-12"), Some(&Value::Uint(3)));
    assert_eq!(io.get("pin-13"), Some(&Value::Uint(2)));
}

#[test]
fn the_nes_example_resolves_into_the_graph_it_describes() {
    let m = machine(NES);
    assert_eq!(m.name, "nes");
    assert_eq!(
        m.params.get("region"),
        Some(&Value::Str("ntsc".to_string()))
    );

    let names: Vec<&str> = m.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["ram", "cpu", "ppu", "apu", "cart"]);

    // The frequency stays rational; the ratios are integers and exact.
    assert_eq!(m.oscillators[0].hz.numerator(), 236_250_000);
    assert_eq!(m.oscillators[0].hz.denominator(), 11);
    let cpu = m.objects[1].clock.expect("cpu has a clock");
    let ppu = m.objects[2].clock.expect("ppu has a clock");
    assert_eq!((cpu.mul, cpu.div), (1, 12));
    assert_eq!((ppu.mul, ppu.div), (1, 4));
    assert_eq!(cpu.parent, ClockParent::Osc(OscId(0)));
    // 3 PPU dots per CPU cycle, by construction (ROADMAP.md §4.2).
    assert_eq!(cpu.div / ppu.div, 3);

    // `space = cpubus` is a link; `unassigned = open-bus` is a keyword.
    assert_eq!(m.objects[1].space, Some(SpaceId(0)));
    assert_eq!(
        m.spaces[0].props.get("unassigned"),
        Some(&Value::Str("open-bus".to_string()))
    );
    assert_eq!(m.spaces[0].props.get("width"), Some(&Value::Uint(16)));
    // Structural properties never reach the device.
    assert!(!m.objects[1].props.contains("clock"));
    assert!(!m.objects[1].props.contains("space"));
    assert_eq!(
        m.objects[1].props.get("engine"),
        Some(&Value::Str("interp".to_string()))
    );

    // `map cpubus 0x2000 size 0x2000 = mirror(ppu.regs)`
    assert_eq!(m.maps[1].base, 0x2000);
    assert_eq!(m.maps[1].size, 0x2000);
    let MapTarget::Mirror { inner, .. } = &m.maps[1].target else {
        panic!("expected a mirror");
    };
    assert_eq!(
        **inner,
        MapTarget::Region {
            object: ObjectId(2),
            region: Some("regs".to_string()),
            span: inner.span(),
        }
    );

    // Two sources on one sink: wired-OR, kept as two edges (§4.3).
    assert_eq!(m.wires.len(), 3);
    assert_eq!(m.fan_in(ObjectId(1), "irq"), 2);
    assert_eq!(m.wires[2].from.object, ObjectId(4));
    assert_eq!(m.wires[2].from.port, "irq");
}

#[test]
fn a_split_map_target_resolves_both_sides() {
    let m = machine(
        "machine \"m\" {\n  \
             space cpubus { width = 16 }\n  \
             object a \"nes.input\" { }\n  \
             object b \"nes.apu\" { }\n  \
             map cpubus 0x4017 size 1 = split(a.port2, b.frame)\n\
             }\n",
    );
    let MapTarget::Split { reads, writes, .. } = &m.maps[0].target else {
        panic!("expected a split, got {:?}", m.maps[0].target);
    };
    assert!(matches!(**reads, MapTarget::Region { .. }), "{reads:?}");
    assert!(matches!(**writes, MapTarget::Region { .. }), "{writes:?}");
    // And a nonsense arity is a diagnostic, not a panic.
    let e = error(
        "machine \"m\" {\n  \
             space cpubus { width = 16 }\n  \
             object a \"nes.input\" { }\n  \
             map cpubus 0x4017 size 1 = split(a.port2)\n\
             }\n",
    );
    assert!(e.contains("the read side and the write side"), "{e}");
}

#[test]
fn resolution_is_deterministic() {
    assert_eq!(machine(NES), machine(NES));
}

// -- params ------------------------------------------------------------

#[test]
fn a_parameter_default_can_be_overridden_from_outside() {
    const TEXT: &str = "machine \"m\" {\n  param ram = 4M\n  object r \"ram\" { size = ram }\n}\n";
    assert_eq!(
        machine(TEXT).objects[0].props.get("size"),
        Some(&Value::Size(4 << 20))
    );

    let mut map = SourceMap::new();
    let root = map.add("m.machine", TEXT).expect("fits");
    let opts = ResolveOptions::new().with_param("ram", "8G");
    let m = resolve(&mut map, root, &mut NoIncludes, &opts)
        .unwrap_or_else(|d| panic!("{}", map.render(&d)));
    assert_eq!(m.objects[0].props.get("size"), Some(&Value::Size(8 << 30)));
    assert_eq!(m.params.get("ram"), Some(&Value::Size(8 << 30)));
}

#[test]
fn a_parameter_takes_part_in_arithmetic() {
    let m = machine(
        "machine \"m\" {\n  param ram = 4M\n  object r \"ram\" { size = ram / 2 + 1K }\n}\n",
    );
    assert_eq!(
        m.objects[0].props.get("size"),
        Some(&Value::Size((2 << 20) + 1024))
    );
}

#[test]
fn golden_parameter_without_a_default() {
    assert_eq!(
        error("machine \"m\" {\n  param ram\n  object r \"ram\" { size = ram }\n}\n"),
        "\
error: parameter `ram` has no default and was not given a value (pass `-p ram=…`)
 --> m.machine:2:3
  |
2 |   param ram
  |   ^^^^^^^^^"
    );
}

#[test]
fn golden_override_of_a_parameter_that_does_not_exist() {
    let mut map = SourceMap::new();
    let root = map
        .add("m.machine", "machine \"m\" {\n  param ram = 4M\n}\n")
        .expect("fits");
    let opts = ResolveOptions::new().with_param("rma", "8G");
    let diag = resolve(&mut map, root, &mut NoIncludes, &opts).expect_err("typo");
    assert_eq!(
        map.render(&diag),
        "\
error: no parameter named `rma` (did you mean `ram`?); this machine declares `ram`
 --> m.machine:2:9
  |
2 |   param ram = 4M
  |         ^^^"
    );
}

/// An override that resembles nothing is reported against the machine,
/// not against whichever parameter happens to be declared first.
#[test]
fn golden_override_of_a_parameter_nothing_like_any_declared() {
    let mut map = SourceMap::new();
    let root = map
        .add(
            "m.machine",
            "machine \"m\" {\n  param basemem = 640K\n  param hd0size = 0\n}\n",
        )
        .expect("fits");
    let opts = ResolveOptions::new().with_param("cylinders", "8");
    let diag = resolve(&mut map, root, &mut NoIncludes, &opts).expect_err("no such knob");
    assert_eq!(
        map.render(&diag),
        "\
error: no parameter named `cylinders`; this machine declares `basemem`, `hd0size`
 --> m.machine:1:9
  |
1 | machine \"m\" {
  |         ^^^"
    );
    // And a near miss of the *second* one points at the second one.
    let opts = ResolveOptions::new().with_param("hd0siez", "8");
    let diag = resolve(&mut map, root, &mut NoIncludes, &opts).expect_err("typo");
    assert_eq!(
            map.render(&diag),
            "\
error: no parameter named `hd0siez` (did you mean `hd0size`?); this machine declares `basemem`, `hd0size`
 --> m.machine:3:9
  |
3 |   param hd0size = 0
  |         ^^^^^^^"
        );
}

#[test]
fn golden_a_parameter_and_an_object_may_not_share_a_name() {
    assert_eq!(
        error("machine \"m\" {\n  param ram = 4M\n  object ram \"ram\" { }\n}\n"),
        "\
error: `ram` is ambiguous: it is declared both as a parameter and as an object `ram`
 --> m.machine:3:10
  |
3 |   object ram \"ram\" { }
  |          ^^^

note: the parameter is declared here
 --> m.machine:2:9
  |
2 |   param ram = 4M
  |         ^^^"
    );
}

// -- includes ----------------------------------------------------------

#[test]
fn an_include_is_spliced_in_place_and_only_once() {
    let mut loader = MemoryLoader::new()
        .with("common.machine", "object shared \"ram\" { size = 1K }\n")
        .with("a.machine", "include \"common.machine\"\n")
        .with("b.machine", "include \"common.machine\"\n");
    let m = with_includes(
        "include \"a.machine\"\ninclude \"b.machine\"\nmachine \"m\" { }\n",
        &mut loader,
        &ResolveOptions::new(),
    );
    // Include-once: two paths to one fragment splice it once.
    assert_eq!(m.objects.len(), 1);
    assert_eq!(m.objects[0].name, "shared");
}

#[test]
fn a_machine_extends_an_included_base_and_is_the_one_resolved() {
    let mut loader = MemoryLoader::new().with(
        "board.machine",
        "machine \"board\" {\n  param size = 1K\n  object ram \"ram\" { size = size }\n}\n",
    );
    let m = with_includes(
        "include \"board.machine\"\nmachine \"addon\" extends \"board\" {\n  object rom \
             \"ram\" { size = size }\n}\n",
        &mut loader,
        &ResolveOptions::new(),
    );
    assert_eq!(m.name, "addon");
    let names: Vec<&str> = m.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(
        names,
        ["ram", "rom"],
        "the base's body first, then the add-on's"
    );

    // The base on its own is still a machine, and a name picks it.
    let m = with_includes(
        "include \"board.machine\"\nmachine \"addon\" extends \"board\" { }\n",
        &mut loader,
        &ResolveOptions::new().with_machine("board"),
    );
    assert_eq!(m.name, "board");
    assert_eq!(m.objects.len(), 1);
}

#[test]
fn a_board_sets_the_default_of_a_parameter_its_base_declares() {
    let mut loader = MemoryLoader::new().with(
        "board.machine",
        "machine \"board\" {\n  param size = 1K\n  object ram \"ram\" { size = size }\n}\n",
    );
    let text = "include \"board.machine\"\nmachine \"addon\" extends \"board\" {\n  param size \
                = 4K\n}\n";
    let m = with_includes(text, &mut loader, &ResolveOptions::new());
    assert_eq!(
        m.objects[0].props.get("size"),
        Some(&Value::Size(4096)),
        "the base's object takes the board's default"
    );
    assert_eq!(m.params.get("size"), Some(&Value::Size(4096)));
    // The base on its own keeps its own default.
    let m = with_includes(
        text,
        &mut loader,
        &ResolveOptions::new().with_machine("board"),
    );
    assert_eq!(m.objects[0].props.get("size"), Some(&Value::Size(1024)));
    // And a caller's `-p` wins over both.
    let m = with_includes(
        text,
        &mut loader,
        &ResolveOptions::new().with_param("size", "8K"),
    );
    assert_eq!(m.objects[0].props.get("size"), Some(&Value::Size(8192)));
}

/// A base board for the edit tests: a CPU, a secure chip with a pull-up, a
/// wake wire and an I²C link, a screen on two GPIOs, and the CPU's RAM.
const EDIT_BASE: &str = "machine \"board\" {
  osc xtal = 1 MHz
  space mem { width = 32 }
  object cpu \"cpu\" { clock = xtal / 1, space = mem }
  object ram \"ram\" { size = 1K }
  map mem 0 size 1K = ram
  object chip \"se\" { clock = xtal / 1 }
  wire vcc -> chip.sda
  wire cpu.pa23 -> chip.sda
  object oled \"lcd\" { variant = \"a\", base = 96 }
  wire cpu.pb17 -> oled.dc
  wire cpu.pb16 -> oled.res
}
";

/// `EDIT_BASE` plus a board built on it.
fn edited(body: &str) -> Resolved {
    let mut loader = MemoryLoader::new().with("board.machine", EDIT_BASE);
    let text =
        format!("include \"board.machine\"\nmachine \"unit\" extends \"board\" {{\n{body}}}\n");
    with_includes(&text, &mut loader, &ResolveOptions::new())
}

/// The same, rendering the diagnostic it must produce.
fn edit_error(body: &str) -> String {
    let mut loader = MemoryLoader::new().with("board.machine", EDIT_BASE);
    let text =
        format!("include \"board.machine\"\nmachine \"unit\" extends \"board\" {{\n{body}}}\n");
    include_error(&text, &mut loader)
}

fn wire_text(m: &Resolved) -> Vec<String> {
    let mut out: Vec<String> = m
        .wires
        .iter()
        .map(|w| {
            format!(
                "{}.{} -> {}.{}",
                m.objects[w.from.object.0 as usize].name,
                w.from.port,
                m.objects[w.to.object.0 as usize].name,
                w.to.port
            )
        })
        .collect();
    out.extend(m.ties.iter().map(|t| {
        format!(
            "{} -> {}.{}",
            t.rail, m.objects[t.to.object.0 as usize].name, t.to.port
        )
    }));
    out
}

#[test]
fn a_board_drops_a_part_of_its_base_with_its_wires() {
    let m = edited("  drop object chip\n");
    let names: Vec<&str> = m.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["cpu", "ram", "oled"]);
    assert_eq!(
        wire_text(&m),
        ["cpu.pb17 -> oled.dc", "cpu.pb16 -> oled.res"],
        "the wake wire and the rail tied to the chip go with it"
    );

    // A map onto the dropped object goes too.
    let m = edited("  drop object ram\n");
    assert!(m.maps.is_empty());
    assert_eq!(m.objects.len(), 3);

    // The name is free afterwards, and a new part takes it with new wires.
    let m = edited("  drop object oled\n  object oled \"lcd2\" { }\n  wire cpu.pb17 -> oled.dc\n");
    let (_, oled) = m.object_named("oled").expect("redeclared");
    assert_eq!(oled.class, "lcd2");
    assert_eq!(m.objects.last().map(|o| o.name.as_str()), Some("oled"));
    assert_eq!(
        wire_text(&m),
        [
            "cpu.pa23 -> chip.sda",
            "cpu.pb17 -> oled.dc",
            "vcc -> chip.sda"
        ]
    );
}

#[test]
fn a_board_replaces_a_part_of_its_base_in_place() {
    let m = edited("  replace object oled \"lcd\" { variant = \"b\", flip = true }\n");
    let names: Vec<&str> = m.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["cpu", "ram", "chip", "oled"], "same place, same id");
    let (_, oled) = m.object_named("oled").expect("kept");
    assert_eq!(oled.props.get("variant"), Some(&Value::Str("b".into())));
    assert_eq!(oled.props.get("flip"), Some(&Value::Bool(true)));
    assert_eq!(
        oled.props.get("base"),
        None,
        "nothing is merged from the old"
    );
    assert_eq!(
        wire_text(&m),
        [
            "cpu.pa23 -> chip.sda",
            "cpu.pb17 -> oled.dc",
            "cpu.pb16 -> oled.res",
            "vcc -> chip.sda"
        ],
        "the base's wires now reach the replacement"
    );
    // A replacement may change the class, and links in it resolve.
    let m = edited("  replace object chip \"se2\" { clock = xtal / 2, peer = cpu }\n");
    let (_, chip) = m.object_named("chip").expect("kept");
    assert_eq!(chip.class, "se2");
    assert_eq!(chip.clock.map(|c| (c.mul, c.div)), Some((1, 2)));
    assert!(matches!(chip.props.get("peer"), Some(Value::Link(_))));
}

#[test]
fn an_edit_must_name_an_object_declared_before_it() {
    let e = edit_error("  drop object atecc\n");
    assert!(e.contains("no object named `atecc` to be dropped"), "{e}");
    let e = edit_error("  replace object olde \"lcd\"\n");
    assert!(e.contains("(did you mean `oled`?)"), "{e}");
    let e = edit_error("  drop object mem\n");
    assert!(e.contains("`mem` is an address space"), "{e}");
    // An edit acts on what precedes it, never on what follows.
    let e = edit_error("  drop object led\n  object led \"x\" { }\n");
    assert!(e.contains("no object named `led`"), "{e}");
    // Dropping twice: the second finds nothing.
    let e = edit_error("  drop object chip\n  drop object chip\n");
    assert!(e.contains("no object named `chip`"), "{e}");
    // A wire written after the drop does not see the object.
    let e = edit_error("  drop object chip\n  wire cpu.x -> chip.y\n");
    assert!(e.contains("no object named `chip`"), "{e}");
}

#[test]
fn dropping_a_part_something_else_still_names_is_a_diagnostic() {
    let e =
        edit_error("  object probe \"x\" { watch = chip, clock = cpu / 2 }\n  drop object chip\n");
    assert!(e.contains("still names `chip`"), "{e}");
    assert!(e.contains("dropped here"), "{e}");
    // A clock counts: dropping the part another is clocked from is refused.
    let e = edit_error("  object probe \"x\" { clock = cpu / 2 }\n  drop object cpu\n");
    assert!(e.contains("still names `cpu`"), "{e}");
}

#[test]
fn edits_reach_into_a_template_instance_by_its_qualified_name() {
    let text = "template pair() {\n  object a \"x\" { }\n  object b \"x\" { }\n  wire a.o -> \
                b.i\n}\nmachine \"m\" {\n  instance p = pair()\n  drop object p.a\n  replace \
                object p.b \"y\" { }\n}\n";
    let m = machine(text);
    let names: Vec<(&str, &str)> = m
        .objects
        .iter()
        .map(|o| (o.name.as_str(), o.class.as_str()))
        .collect();
    assert_eq!(names, [("p.b", "y")]);
    assert!(m.wires.is_empty());
}

#[test]
fn a_parameter_declared_twice_in_one_machine_is_still_a_diagnostic() {
    let e = error("machine \"m\" {\n  param a = 1\n  param a = 2\n}\n");
    assert!(e.contains("parameter `a` is declared twice"), "{e}");
}

#[test]
fn extending_a_machine_nobody_declared_or_oneself_is_a_diagnostic() {
    let e = error("machine \"a\" extends \"nobody\" { }\n");
    assert!(e.contains("no machine named `nobody` to extend"), "{e}");
    let e = error("machine \"a\" extends \"b\" { }\nmachine \"b\" extends \"a\" { }\n");
    assert!(e.contains("several machines"), "{e}");
    let mut map = SourceMap::new();
    let root = map
        .add(
            "m.machine",
            "machine \"a\" extends \"b\" { }\nmachine \"b\" extends \"a\" { }\n",
        )
        .expect("fits");
    let d = resolve(
        &mut map,
        root,
        &mut NoIncludes,
        &ResolveOptions::new().with_machine("a"),
    )
    .expect_err("a loop");
    assert!(
        map.render(&d).contains("extends itself"),
        "{}",
        map.render(&d)
    );
}

#[test]
fn golden_include_cycle_names_the_whole_cycle() {
    let mut loader = MemoryLoader::new()
        .with("a.machine", "include \"b.machine\"\n")
        .with("b.machine", "include \"a.machine\"\n");
    assert_eq!(
        include_error("include \"a.machine\"\nmachine \"m\" { }\n", &mut loader),
        "\
error: include cycle: `a.machine` → `b.machine` → `a.machine`
 --> b.machine:1:9
  |
1 | include \"a.machine\"
  |         ^^^^^^^^^^^

note: the cycle starts here
 --> m.machine:1:1
  |
1 | include \"a.machine\"
  | ^^^^^^^^^^^^^^^^^^^"
    );
}

#[test]
fn golden_a_missing_include_reports_the_search_path() {
    let mut loader = MemoryLoader::new().with("pci.machine", "");
    assert_eq!(
        include_error("include \"pcie.machine\"\nmachine \"m\" { }\n", &mut loader),
        "\
error: no file named `pcie.machine`; the search path holds `pci.machine`
 --> m.machine:1:9
  |
1 | include \"pcie.machine\"
  |         ^^^^^^^^^^^^^^"
    );
}

#[test]
fn an_error_in_an_included_file_points_into_that_file() {
    let mut loader = MemoryLoader::new().with("frag.machine", "object a \"x\" {\n  size = 1\n");
    let rendered = include_error("include \"frag.machine\"\nmachine \"m\" { }\n", &mut loader);
    assert!(rendered.contains("frag.machine:3:1"), "{rendered}");
}

// -- templates and loops ------------------------------------------------

/// The phase-2 gate (§13): a template instantiated four times inside a
/// loop, from an included file, with a parameter override.
#[test]
fn the_phase_two_gate_fixture_resolves() {
    let mut loader = MemoryLoader::new().with(
        "pci-common.machine",
        "template cpu_complex(id, clock, l2 = 512K) {\n  \
               object cpu$id \"riscv64\" { clock = clock, space = mem }\n  \
               object l2$id \"cache\" { size = l2 }\n  \
               wire cpu$id.irq -> plic.in$id\n\
             }\n",
    );
    let text = "include \"pci-common.machine\"\n\
                    param cores = 4\n\
                    param ram = 4M\n\
                    machine \"quad\" {\n  \
                      osc master = 1 GHz\n  \
                      space mem { width = 32 }\n  \
                      object plic \"riscv.plic\" { }\n  \
                      for i in 0..4 {\n    \
                        instance core$i = cpu_complex(id = i, clock = master / (i + 1))\n  \
                      }\n  \
                      for j in 0..=1 { object bank${j * 2} \"ram\" { size = ram / 2 } }\n\
                    }\n";
    let opts = ResolveOptions::new().with_param("ram", "8M");
    let m = with_includes(text, &mut loader, &opts);

    let names: Vec<&str> = m.objects.iter().map(|o| o.name.as_str()).collect();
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
    // The template's `clock` argument arrived as an expression, not a
    // number, so it still resolves to the oscillator.
    let core2 = m.object_named("core2.cpu2").expect("declared").1;
    assert_eq!(
        core2.clock,
        Some(Clock {
            parent: ClockParent::Osc(OscId(0)),
            mul: 1,
            div: 3,
            span: core2.clock.expect("clock").span,
        })
    );
    // The default `l2 = 512K` applies where no argument was given.
    assert_eq!(
        m.object_named("core3.l23")
            .expect("declared")
            .1
            .props
            .get("size"),
        Some(&Value::Size(512 * 1024))
    );
    // `${j * 2}` computes a name; `ram / 2` uses the override.
    assert_eq!(
        m.object_named("bank2")
            .expect("declared")
            .1
            .props
            .get("size"),
        Some(&Value::Size(4 << 20))
    );
    // A wire out of the template reaches the machine-level `plic`, and its
    // source is the instance's own CPU.
    assert_eq!(m.wires.len(), 4);
    assert_eq!(m.wires[3].to.object, ObjectId(0));
    assert_eq!(m.wires[3].to.port, "in3");
    assert_eq!(
        m.objects[m.wires[3].from.object.0 as usize].name,
        "core3.cpu3"
    );
}

#[test]
fn an_inner_declaration_shadows_an_outer_one_of_the_same_name() {
    let mut loader = MemoryLoader::new();
    let m = with_includes(
        "template t() {\n  object plic \"local\" { }\n  wire plic.out -> plic.in\n}\n\
             machine \"m\" {\n  object plic \"outer\" { }\n  instance c0 = t()\n}\n",
        &mut loader,
        &ResolveOptions::new(),
    );
    // Both endpoints find `c0.plic`, not the machine-level one.
    assert_eq!(m.objects[m.wires[0].from.object.0 as usize].name, "c0.plic");
    assert_eq!(m.objects[m.wires[0].to.object.0 as usize].name, "c0.plic");
}

/// A mapping's `bridge` names an object the way any other reference does:
/// inside a template, the instance's own first (#217).
#[test]
fn a_bridge_name_in_a_template_resolves_in_the_template_scope() {
    let mut loader = MemoryLoader::new();
    let m = with_includes(
        "template chip() {\n  space mem { width = 32 }\n  \
         object apb \"amba.apb-bridge\" { }\n  object r \"ram\" { size = 1K }\n  \
         object s \"ram\" { size = 1K }\n  object t \"ram\" { size = 1K }\n  \
         object u \"ram\" { size = 1K }\n  \
         map mem 0x0 size 1K = r { bridge = \"apb\" }\n  \
         map mem 0x1000 size 1K = s { bridge = apb }\n  \
         map mem 0x2000 size 1K = t { bridge = \"top\" }\n  \
         map mem 0x3000 size 1K = u { bridge = \"nowhere\" }\n}\n\
         machine \"m\" {\n  object apb \"amba.apb-bridge\" { }\n  \
         object top \"amba.apb-bridge\" { }\n  instance a = chip()\n  \
         instance b = chip()\n  space bus { width = 32 }\n  object v \"ram\" { size = 1K }\n  \
         map bus 0x0 size 1K = v { bridge = \"a.apb\" }\n}\n",
        &mut loader,
        &ResolveOptions::new(),
    );
    let bridges: Vec<Option<&str>> = m
        .maps
        .iter()
        .map(|map| map.props.get("bridge").and_then(Value::as_str))
        .collect();
    assert_eq!(
        bridges,
        [
            // Instance `a`: its own bridge, by string and by bare name; an
            // enclosing one; and a name nothing declares, left as written.
            Some("a.apb"),
            Some("a.apb"),
            Some("top"),
            Some("nowhere"),
            // Instance `b` finds its own, not `a`'s or the machine's.
            Some("b.apb"),
            Some("b.apb"),
            Some("top"),
            Some("nowhere"),
            // A qualified name at the machine level still works.
            Some("a.apb"),
        ]
    );
}

#[test]
fn golden_template_recursion_names_the_cycle() {
    assert_eq!(
        error(
            "template a() { instance x = b() }\n\
                 template b() { instance y = a() }\n\
                 machine \"m\" { instance z = a() }\n"
        ),
        "\
error: template recursion: `a` → `b` → `a`
 --> m.machine:2:29
  |
2 | template b() { instance y = a() }
  |                             ^

note: the cycle starts here
 --> m.machine:3:28
  |
3 | machine \"m\" { instance z = a() }
  |                            ^"
    );
}

#[test]
fn golden_a_loop_that_would_never_finish() {
    assert_eq!(
        error("machine \"m\" {\n  for i in 0..100000 { object a$i \"x\" { } }\n}\n"),
        "\
error: this loop runs 100000 times; the limit is 4096
 --> m.machine:2:12
  |
2 |   for i in 0..100000 { object a$i \"x\" { } }
  |            ^^^^^^^^^"
    );
}

#[test]
fn an_empty_range_declares_nothing() {
    let m = machine("machine \"m\" {\n  for i in 0..0 { object a$i \"x\" { } }\n}\n");
    assert!(m.objects.is_empty());
}

// -- links and cycles ---------------------------------------------------

#[test]
fn golden_an_unresolved_wire_endpoint_says_what_was_in_scope() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   object cpu \"mos6502\" { }\n  \
                   object ppu \"nes.ppu\" { }\n  \
                   wire pppu.nmi -> cpu.nmi\n\
                 }\n"
        ),
        "\
error: no object named `pppu`; objects in scope are `cpu`, `ppu`
 --> m.machine:4:8
  |
4 |   wire pppu.nmi -> cpu.nmi
  |        ^^^^^^^^"
    );
}

#[test]
fn golden_a_wire_endpoint_must_name_a_pin() {
    assert_eq!(
        error("machine \"m\" {\n  object cpu \"mos6502\" { }\n  wire cpu -> cpu\n}\n"),
        "\
error: a wire endpoint must name a pin, as in `cpu.nmi`
 --> m.machine:3:8
  |
3 |   wire cpu -> cpu
  |        ^^^"
    );
}

#[test]
fn a_wire_from_a_rail_is_a_tie_and_not_a_wire() {
    let m = machine(
        "machine \"m\" {\n  \
               object pad \"keypad.matrix\" { }\n  \
               object cpu \"mos6502\" { }\n  \
               wire gnd -> pad.row0 { pull = \"up\" }\n  \
               wire vcc -> cpu.irq\n  \
               wire pad.col0 -> cpu.nmi\n\
             }\n",
    );
    assert_eq!(m.wires.len(), 1, "only the device-to-device statement");
    assert_eq!(m.ties.len(), 2);
    assert_eq!(m.ties[0].rail, Rail::Gnd);
    assert_eq!(m.ties[0].to.object, ObjectId(0));
    assert_eq!(m.ties[0].to.port, "row0");
    assert_eq!(
        m.ties[0].props.get("pull").and_then(Value::as_str),
        Some("up"),
        "a tie's block is a net's block"
    );
    assert_eq!(m.ties[1].rail, Rail::Vcc);
    assert_eq!(m.ties[1].to.port, "irq");
}

#[test]
fn a_rail_is_global_inside_a_template() {
    // A template's names are scoped, and a rail is not a name anything
    // declares: `gnd` inside an instance is the same ground as outside.
    let m = machine(
        "template button() {\n  \
               object pad \"keypad.matrix\" { }\n  \
               wire gnd -> pad.row0\n\
             }\n\
             machine \"m\" {\n  \
               instance left = button()\n  \
               instance right = button()\n\
             }\n",
    );
    assert_eq!(m.ties.len(), 2);
    assert!(m.ties.iter().all(|t| t.rail == Rail::Gnd));
    assert_eq!(m.objects[m.ties[1].to.object.0 as usize].name, "right.pad");
}

#[test]
fn golden_a_rail_cannot_be_driven() {
    assert_eq!(
        error("machine \"m\" {\n  object cpu \"mos6502\" { }\n  wire cpu.sync -> gnd\n}\n"),
        "\
error: `gnd` is the ground rail: it drives every net it is wired to and nothing drives it, so \
it cannot be a wire's destination; to tie a pin to it, write the rail as the source: `wire gnd \
-> cpu.sync`
 --> m.machine:3:20
  |
3 |   wire cpu.sync -> gnd
  |                    ^^^"
    );
    let both = error("machine \"m\" {\n  wire vcc -> gnd\n}\n");
    assert!(
        both.contains("two rails wired together are a short"),
        "{both}"
    );
}

#[test]
fn golden_a_rail_has_no_pins() {
    assert_eq!(
        error("machine \"m\" {\n  object cpu \"mos6502\" { }\n  wire vcc.out -> cpu.irq\n}\n"),
        "\
error: `vcc` is the supply rail and has no pins; write it bare, as in `wire vcc -> keypad.row0`
 --> m.machine:3:8
  |
3 |   wire vcc.out -> cpu.irq
  |        ^^^^^^^"
    );
}

#[test]
fn golden_gnd_and_vcc_are_reserved_object_names() {
    assert_eq!(
        error("machine \"m\" {\n  object gnd \"ram\" { size = 1K }\n}\n"),
        "\
error: `gnd` is a reserved name: it is the ground rail, which every machine has and a `wire` \
statement names bare (`wire gnd -> keypad.row0`); call this object something else
 --> m.machine:2:10
  |
2 |   object gnd \"ram\" { size = 1K }
  |          ^^^"
    );
    // Inside a template too: there, a bare `gnd` would still be the rail,
    // and the object would be unreachable by the name it was given.
    let scoped = error(
        "template t() { object vcc \"ram\" { size = 1K } }\n\
             machine \"m\" {\n  instance a = t()\n}\n",
    );
    assert!(scoped.contains("`vcc` is a reserved name"), "{scoped}");
}

#[test]
fn golden_a_map_target_that_does_not_exist() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   space cpubus { width = 16 }\n  \
                   object ram \"ram\" { }\n  \
                   map cpubus 0 size 0x100 = mirror(rma)\n\
                 }\n"
        ),
        "\
error: no object named `rma`; objects in scope are `ram`
 --> m.machine:4:36
  |
4 |   map cpubus 0 size 0x100 = mirror(rma)
  |                                    ^^^"
    );
}

#[test]
fn golden_a_map_into_a_space_that_does_not_exist() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   space cpubus { width = 16 }\n  \
                   object ram \"ram\" { }\n  \
                   map ppubus 0 size 0x100 = ram\n\
                 }\n"
        ),
        "\
error: no address space named `ppubus`; declared spaces are `cpubus`
 --> m.machine:4:7
  |
4 |   map ppubus 0 size 0x100 = ram
  |       ^^^^^^"
    );
}

#[test]
fn golden_a_link_that_names_the_wrong_kind_of_thing() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   osc master = 1 MHz\n  \
                   object cpu \"mos6502\" { space = master }\n\
                 }\n"
        ),
        "\
error: `master` is an oscillator `master`, not an address space
 --> m.machine:3:34
  |
3 |   object cpu \"mos6502\" { space = master }
  |                                  ^^^^^^

note: declared here
 --> m.machine:2:7
  |
2 |   osc master = 1 MHz
  |       ^^^^^^"
    );
}

#[test]
fn golden_a_duplicate_declaration() {
    assert_eq!(
        error("machine \"m\" {\n  object cpu \"mos6502\" { }\n  object cpu \"riscv64\" { }\n}\n"),
        "\
error: `cpu` is declared twice, as object and as object
 --> m.machine:3:10
  |
3 |   object cpu \"riscv64\" { }
  |          ^^^

note: first declared here
 --> m.machine:2:10
  |
2 |   object cpu \"mos6502\" { }
  |          ^^^"
    );
}

#[test]
fn golden_a_clock_that_names_no_oscillator() {
    assert_eq!(
            error("machine \"m\" {\n  object cpu \"mos6502\" { clock = 5000000 }\n}\n"),
            "\
error: a `clock` must be derived from a declared oscillator, as in `master / 12`; a bare frequency needs an `osc` declaration of its own
 --> m.machine:2:34
  |
2 |   object cpu \"mos6502\" { clock = 5000000 }
  |                                  ^^^^^^^"
        );
}

#[test]
fn golden_a_clock_cycle() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   object a \"x\" { clock = b / 2 }\n  \
                   object b \"x\" { clock = a / 2 }\n\
                 }\n"
        ),
        "\
error: clock cycle: `a` → `b` → `a`; every domain must descend from an `osc`
 --> m.machine:2:26
  |
2 |   object a \"x\" { clock = b / 2 }
  |                          ^^^^^"
    );
}

#[test]
fn a_clock_may_hang_from_another_object() {
    let m = machine(
        "machine \"m\" {\n  \
               osc master = 1 MHz\n  \
               object cpu \"x\" { clock = master / 12 }\n  \
               object dma \"y\" { clock = cpu.clock / 2 }\n\
             }\n",
    );
    assert_eq!(
        m.objects[1].clock.map(|c| (c.parent, c.mul, c.div)),
        Some((ClockParent::Object(ObjectId(0)), 1, 2))
    );
}

// -- robustness ---------------------------------------------------------

#[test]
fn adversarial_shapes_produce_a_diagnostic_rather_than_a_panic() {
    for text in [
        "",
        "machine \"m\" { }",
        "param x = 1",
        "machine \"m\" { osc a = 0 Hz }",
        "machine \"m\" { object a \"c\" { clock = a } }",
        "machine \"m\" { space s { width = 16 } map s 0 size 0 = s }",
        "machine \"m\" { space s { width = 16 } object o \"c\" {} \
                             map s 0xffffffffffffffff size 0x10 = o }",
        "machine \"m\" { object a \"c\" { p = mirror(a) } }",
        "machine \"m\" { object a \"c\" { p = 1 % 0 } }",
        "machine \"m\" { object a \"c\" { p = \"s\" + 1 } }",
        "machine \"m\" { for i in 0..2 { param x = 1 } }",
        "machine \"m\" { for i in 0..2 { template t() { } } }",
        "machine \"m\" { instance a = nope() }",
        "template t(a) { } machine \"m\" { instance x = t() }",
        "template t(a) { } machine \"m\" { instance x = t(b = 1) }",
        "template t(a) { } machine \"m\" { instance x = t(1, 2) }",
        "template t(a) { } machine \"m\" { instance x = t(a = 1, a = 2) }",
        "machine \"m\" { object a$b \"c\" { } }",
        "machine \"m\" { for i in 0..2 { object a${i / 2} \"c\" { } } }",
        "machine \"a\" { } machine \"b\" { }",
        "machine \"m\" { object a \"c\" { } wire a.x -> a.y.z }",
        "machine \"m\" { object a \"c\" { } map a 0 size 1 = a }",
        "machine \"m\" { object a \"c\" { size = 1, size = 2 } }",
    ] {
        let mut map = SourceMap::new();
        let root = map.add("t.machine", text).expect("fits");
        if let Err(d) = resolve(&mut map, root, &mut NoIncludes, &ResolveOptions::new()) {
            let rendered = map.render(&d);
            assert!(rendered.starts_with("error: "), "{rendered}");
            assert!(rendered.contains(".machine:"), "{rendered}");
        }
    }
}

#[test]
fn a_declaration_inside_a_loop_is_refused_where_it_is_written() {
    for (text, what) in [
        (
            "machine \"m\" {\n  for i in 0..2 { param x = 1 }\n}\n",
            "param",
        ),
        (
            "machine \"m\" {\n  for i in 0..2 { template t() { } }\n}\n",
            "template",
        ),
    ] {
        let rendered = error(text);
        assert!(
            rendered.contains(&format!(
                "`{what}` must be declared at file scope or directly inside a `machine` block"
            )),
            "{rendered}"
        );
    }
}

#[test]
fn a_loop_over_the_whole_of_i64_is_a_diagnostic_not_an_overflow() {
    let rendered = error(
        "machine \"m\" {\n  \
               for i in -9223372036854775808..9223372036854775807 { object a$i \"c\" { } }\n\
             }\n",
    );
    assert!(rendered.contains("the limit is 4096"), "{rendered}");
}

#[test]
fn loops_that_produce_nothing_are_bounded_too() {
    // 2^48 iterations in a hundred bytes. No single loop is over the
    // per-loop limit and nothing is ever produced, so before the barren
    // budget this did not fail — it did not return.
    let rendered = error(
        "machine \"m\" {\n  \
               for i in 0..4096 { for j in 0..4096 { for k in 0..4096 { for l in 0..4096 { } } } }\n\
             }\n",
    );
    assert!(
        rendered.contains("more than 65536 loop iterations and template instances"),
        "{rendered}"
    );
}

#[test]
fn templates_that_produce_nothing_are_bounded_too() {
    // The same bomb without a loop in it: each level instantiates the one
    // below twice, with no arguments for the node budget to count.
    let mut text = String::from("template t0() { }\n");
    for level in 1..30 {
        text.push_str(&format!(
            "template t{level}() {{ instance l = t{0}()\n instance r = t{0}() }}\n",
            level - 1
        ));
    }
    text.push_str("machine \"m\" { instance top = t29() }\n");
    let rendered = error(&text);
    assert!(
        rendered.contains("more than 65536 loop iterations and template instances"),
        "{rendered}"
    );
}

#[test]
fn an_empty_loop_within_the_budget_is_still_no_error() {
    // `for i in 0..0` and a body that declares nothing are both ordinary:
    // a parameterised count of zero, a loop whose body is commented out.
    let text =
        "machine \"m\" {\n  for i in 0..4096 { }\n  for i in 0..16 { for j in 0..16 { } }\n}\n";
    crate::machine::resolve_file("t.machine", text, &ResolveOptions::new())
        .expect("barren, and within budget");
}

#[test]
fn a_template_that_doubles_its_argument_hits_the_node_budget() {
    // Each level splices its argument twice, so `n` lines of file describe
    // 2ⁿ expression nodes. The file is small; the tree would not be.
    let mut text = String::from("template t0(a) { object x \"c\" { p = a } }\n");
    for level in 1..24 {
        text.push_str(&format!(
            "template t{level}(a) {{ instance i = t{} (a = a + a) }}\n",
            level - 1
        ));
    }
    text.push_str("machine \"m\" { instance top = t23(a = 1) }\n");
    let rendered = error(&text);
    assert!(
        rendered.contains("more than 1000000 expression nodes"),
        "{rendered}"
    );
}

#[test]
fn deep_nesting_is_refused_rather_than_overflowing_the_stack() {
    let mut text = String::from("machine \"m\" {\n");
    for _ in 0..40 {
        text.push_str("for i in 0..1 {\n");
    }
    text.push_str("object a \"c\" { }\n");
    for _ in 0..41 {
        text.push_str("}\n");
    }
    let mut map = SourceMap::new();
    let root = map.add("t.machine", &text).expect("fits");
    let diag =
        resolve(&mut map, root, &mut NoIncludes, &ResolveOptions::new()).expect_err("too deep");
    assert!(map.render(&diag).contains("nest more than 32"));
}

#[test]
fn scopes_search_outwards() {
    assert_eq!(scopes(""), alloc::vec![String::new()]);
    assert_eq!(
        scopes("a.b."),
        alloc::vec!["a.b.".to_string(), "a.".to_string(), String::new()]
    );
}

#[test]
fn arithmetic_keeps_the_most_specific_kind() {
    let span = Span::at(0);
    let size = arith(BinOp::Div, &Value::Size(4096), &Value::Uint(2), span).expect("ok");
    assert_eq!(size, Value::Size(2048));
    let addr = arith(BinOp::Add, &Value::Addr(0x1000), &Value::Size(0x20), span).expect("ok");
    assert_eq!(addr, Value::Size(0x1020));
    let plain = arith(BinOp::Sub, &Value::Uint(1), &Value::Uint(4), span).expect("ok");
    assert_eq!(plain, Value::Int(-3));
    assert!(arith(BinOp::Div, &Value::Uint(1), &Value::Uint(0), span).is_err());
    assert!(
        arith(
            BinOp::Add,
            &Value::Size(1),
            &Value::Duration(Duration::from_picos(1000)),
            span
        )
        .is_err()
    );
}
