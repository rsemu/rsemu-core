use super::*;
use crate::machine::resolver::{ResolveOptions, resolve};
use crate::machine::sources::{NoIncludes, SourceMap};

/// Resolve, validate, and render whatever comes out.
fn check(text: &str, classes: &ClassTable, options: &ValidateOptions) -> Result<(), String> {
    let mut map = SourceMap::new();
    let root = map.add("m.machine", text).expect("fits");
    let machine = match resolve(&mut map, root, &mut NoIncludes, &ResolveOptions::new()) {
        Ok(m) => m,
        Err(d) => panic!("resolve failed: {}", map.render(&d)),
    };
    validate(&machine, classes, options).map_err(|d| map.render(&d))
}

fn error(text: &str, classes: &ClassTable) -> String {
    check(text, classes, &ValidateOptions::new()).expect_err("should fail")
}

fn cpu_class() -> ClassSchema {
    ClassSchema::new("mos6502")
        .prop(PropSchema::new("engine", ValueKind::Str).values(&["interp", "jit"]))
        .port("nmi", PortDir::In)
        .port("irq", PortDir::In)
        .port("sync", PortDir::Out)
        .region("regs")
}

#[test]
fn the_nes_shape_validates() {
    let classes = ClassTable::new()
        .with(cpu_class())
        .with(ClassSchema::new("ram").prop(PropSchema::new("size", ValueKind::Size).required()))
        .with(
            ClassSchema::new("nes.ppu")
                .port("nmi", PortDir::Out)
                .region("regs"),
        );
    check(
            "machine \"nes\" {\n  \
               osc master = 236250000/11 Hz\n  \
               space cpubus { width = 16, unassigned = open-bus }\n  \
               object wram \"ram\" { size = 2K }\n  \
               object cpu \"mos6502\" { clock = master / 12, space = cpubus, engine = \"interp\" }\n  \
               object ppu \"nes.ppu\" { clock = master / 4 }\n  \
               map cpubus 0x0000 size 0x2000 = mirror(wram)\n  \
               map cpubus 0x2000 size 0x2000 = mirror(ppu.regs)\n  \
               wire ppu.nmi -> cpu.nmi\n\
             }\n",
            &classes,
            &ValidateOptions::new().requiring_known_classes(),
        )
        .expect("valid");
}

#[test]
fn a_banked_pin_accepts_its_range_and_names_it_when_it_does_not() {
    // A device with dozens of identical inputs — an M-profile core's 240
    // NVIC lines, a GPIO port's sixteen pins — declares them as one bank
    // rather than enumerating them, and the error message folds them back
    // into a range instead of printing the first eight of 240.
    let classes = ClassTable::new()
        .with(
            ClassSchema::new("cpu.m")
                .port_bank("irq", PortDir::In, 240)
                .port("nmi", PortDir::In),
        )
        .with(ClassSchema::new("dev").port("irq", PortDir::Out));
    let machine = |pin: &str| {
        alloc::format!(
            "machine \"m\" {{\n  \
                   osc x = 1 MHz\n  \
                   object cpu \"cpu.m\" {{ clock = x }}\n  \
                   object d \"dev\" {{ }}\n  \
                   wire d.irq -> cpu.{pin}\n\
                 }}\n"
        )
    };
    for pin in ["irq0", "irq38", "irq239", "nmi"] {
        check(&machine(pin), &classes, &ValidateOptions::new())
            .unwrap_or_else(|e| panic!("`{pin}` should be a pin:\n{e}"));
    }
    // Past the end of the bank, and — deliberately — a second spelling of
    // one that is in it. Two spellings would be two nets.
    for pin in ["irq240", "irq07", "irq", "irqx"] {
        let e = error(&machine(pin), &classes);
        assert!(
            e.contains("`irq0`…`irq239`"),
            "the message should name the range, not the first eight of 240:\n{e}"
        );
    }
    // And a bank is still a direction: a wire cannot start at an input.
    let e = error(
        "machine \"m\" {\n  \
               osc x = 1 MHz\n  \
               object cpu \"cpu.m\" { clock = x }\n  \
               object d \"dev\" { }\n  \
               wire cpu.irq5 -> d.irq\n\
             }\n",
        &classes,
    );
    assert!(e.contains("is an input"), "{e}");
}

#[test]
fn golden_unknown_property_reuses_the_property_systems_message() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   osc master = 1 MHz\n  \
                   object cpu \"mos6502\" { clock = master, engnie = \"interp\" }\n\
                 }\n",
            &ClassTable::new().with(cpu_class())
        ),
        "\
error: object `cpu`: unknown property `engnie` (did you mean `engine`?); known properties: `engine`
 --> m.machine:3:42
  |
3 |   object cpu \"mos6502\" { clock = master, engnie = \"interp\" }
  |                                          ^^^^^^"
    );
}

#[test]
fn golden_a_property_whose_value_is_not_one_of_the_allowed_spellings() {
    assert_eq!(
        error(
            "machine \"m\" {\n  object cpu \"mos6502\" { engine = \"intrep\" }\n}\n",
            &ClassTable::new().with(cpu_class())
        ),
        "\
error: property `engine`: expected one of `interp`, `jit`; found \"intrep\" (did you mean `interp`?)
 --> m.machine:2:26
  |
2 |   object cpu \"mos6502\" { engine = \"intrep\" }
  |                          ^^^^^^"
    );
}

#[test]
fn golden_a_space_property_that_is_out_of_range() {
    assert_eq!(
        error(
            "machine \"m\" {\n  space s { width = 65 }\n}\n",
            &ClassTable::new()
        ),
        "\
error: property `width`: 65 is out of range 1..=64
 --> m.machine:2:13
  |
2 |   space s { width = 65 }
  |             ^^^^^"
    );
}

#[test]
fn golden_a_misspelled_unassigned_policy() {
    assert_eq!(
            error(
                "machine \"m\" {\n  space s { width = 16, unassigned = open-buss }\n}\n",
                &ClassTable::new()
            ),
            "\
error: property `unassigned`: expected one of `fault`, `open-bus`, `read-as-ones`, `read-as-zeros`; found \"open-buss\" (did you mean `open-bus`?)
 --> m.machine:2:25
  |
2 |   space s { width = 16, unassigned = open-buss }
  |                         ^^^^^^^^^^"
        );
}

#[test]
fn golden_a_space_with_no_width() {
    assert_eq!(
        error("machine \"m\" {\n  space s { }\n}\n", &ClassTable::new()),
        "\
error: address space `s`: missing required property `width`
 --> m.machine:2:9
  |
2 |   space s { }
  |         ^"
    );
}

#[test]
fn golden_a_mapping_that_does_not_fit_its_space() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   space s { width = 16 }\n  \
                   object r \"ram\" { }\n  \
                   map s 0xf000 size 0x2000 = r\n\
                 }\n",
            &ClassTable::new()
        ),
        "\
error: this mapping ends at 0x11000, past the end of `s`, which is 16 bits wide
 --> m.machine:4:9
  |
4 |   map s 0xf000 size 0x2000 = r
  |         ^^^^^^^^^^^^^^^^^^"
    );
}

#[test]
fn golden_a_wire_endpoint_that_is_not_a_pin() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   object cpu \"mos6502\" { }\n  \
                   object ppu \"nes.ppu\" { }\n  \
                   wire ppu.nmi -> cpu.reset\n\
                 }\n",
            &ClassTable::new()
                .with(cpu_class())
                .with(ClassSchema::new("nes.ppu").port("nmi", PortDir::Out))
        ),
        "\
error: `cpu` has no pin `reset`; `mos6502` has `nmi`, `irq`, `sync`
 --> m.machine:4:19
  |
4 |   wire ppu.nmi -> cpu.reset
  |                   ^^^^^^^^^"
    );
}

#[test]
fn golden_a_wire_driven_from_an_input() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   object a \"mos6502\" { }\n  \
                   object b \"mos6502\" { }\n  \
                   wire a.nmi -> b.irq\n\
                 }\n",
            &ClassTable::new().with(cpu_class())
        ),
        "\
error: `a.nmi` is an input and cannot be a wire's source
 --> m.machine:4:8
  |
4 |   wire a.nmi -> b.irq
  |        ^^^^^"
    );
}

#[test]
fn golden_a_map_target_region_that_does_not_exist() {
    assert_eq!(
        error(
            "machine \"m\" {\n  \
                   space s { width = 16 }\n  \
                   object cpu \"mos6502\" { }\n  \
                   map s 0 size 0x20 = cpu.rgs\n\
                 }\n",
            &ClassTable::new().with(cpu_class())
        ),
        "\
error: `cpu` has no region `rgs`; `mos6502` provides `regs`
 --> m.machine:4:23
  |
4 |   map s 0 size 0x20 = cpu.rgs
  |                       ^^^^^^^"
    );
}

#[test]
fn golden_an_unknown_device_class() {
    let classes = ClassTable::new().with(cpu_class());
    let rendered = check(
        "machine \"m\" {\n  object cpu \"mos6503\" { }\n}\n",
        &classes,
        &ValidateOptions::new().requiring_known_classes(),
    )
    .expect_err("unknown");
    assert_eq!(
        rendered,
        "\
error: unknown device class `mos6503` (is its feature enabled?); this build has `mos6502`
 --> m.machine:2:14
  |
2 |   object cpu \"mos6503\" { }
  |              ^^^^^^^^^"
    );
}

// -- wire cycles --------------------------------------------------------

#[test]
fn golden_a_combinational_wire_cycle_names_every_device_in_it() {
    assert_eq!(
            error(
                "machine \"m\" {\n  \
                   object n1 \"wire.not\" { }\n  \
                   object n2 \"wire.not\" { }\n  \
                   wire n1.out -> n2.in\n  \
                   wire n2.out -> n1.in\n\
                 }\n",
                &ClassTable::new()
            ),
            "\
error: wire cycle through combinational devices: `n1` → `n2` → `n1`; one device in a wire loop must hold state, or the realize sweep has no order to announce levels in
 --> m.machine:5:3
  |
5 |   wire n2.out -> n1.in
  |   ^^^^^^^^^^^^^^^^^^^^"
        );
}

#[test]
fn a_loop_through_a_stateful_device_is_a_handshake_not_an_error() {
    // The IRQ/acknowledge loop §4.3 calls out: legal, because the CPU
    // holds state and is therefore the weak edge.
    check(
        "machine \"m\" {\n  \
               object cpu \"mos6502\" { }\n  \
               object pic \"i8259\" { }\n  \
               wire pic.out -> cpu.irq\n  \
               wire cpu.sync -> pic.ack\n\
             }\n",
        &ClassTable::new(),
        &ValidateOptions::new(),
    )
    .expect("a handshake is fine");
}

#[test]
fn the_realize_sweep_announces_sources_before_what_they_drive() {
    let mut map = SourceMap::new();
    let root = map
        .add(
            "m.machine",
            "machine \"m\" {\n  \
                   object src \"gpio\" { }\n  \
                   object inv \"wire.not\" { }\n  \
                   object cpu \"mos6502\" { }\n  \
                   wire inv.out -> cpu.irq\n  \
                   wire src.out -> inv.in\n\
                 }\n",
        )
        .expect("fits");
    let machine = resolve(&mut map, root, &mut NoIncludes, &ResolveOptions::new())
        .unwrap_or_else(|d| panic!("{}", map.render(&d)));
    let order = realize_order(&machine, &ClassTable::new()).expect("acyclic");
    // `src -> inv` must be announced before `inv -> cpu`, whatever order
    // the file wrote them in.
    assert_eq!(order, alloc::vec![1, 0]);
}

#[test]
fn a_class_may_declare_itself_combinational() {
    let classes = ClassTable::new().with(
        ClassSchema::new("my.gate")
            .combinational()
            .port("in", PortDir::In)
            .port("out", PortDir::Out),
    );
    let rendered = error(
        "machine \"m\" {\n  \
               object g1 \"my.gate\" { }\n  \
               object g2 \"my.gate\" { }\n  \
               wire g1.out -> g2.in\n  \
               wire g2.out -> g1.in\n\
             }\n",
        &classes,
    );
    assert!(rendered.contains("wire cycle"), "{rendered}");
}

#[test]
fn an_empty_table_skips_the_checks_that_need_one() {
    check(
        "machine \"m\" {\n  \
               object cpu \"whatever\" { anything = 1 }\n  \
               object ppu \"whatever\" { }\n  \
               wire ppu.nmi -> cpu.nmi\n\
             }\n",
        &ClassTable::new(),
        &ValidateOptions::new(),
    )
    .expect("nothing to check against");
}

#[test]
fn ports_answer_which_way_they_drive() {
    assert!(PortDir::InOut.can_drive() && PortDir::InOut.can_receive());
    assert!(!PortDir::In.can_drive());
    assert!(!PortDir::Out.can_receive());
    assert_eq!(PortDir::Out.as_str(), "an output");
}

#[test]
fn a_table_replaces_rather_than_duplicates() {
    let table = ClassTable::new()
        .with(ClassSchema::new("a"))
        .with(ClassSchema::new("a").combinational());
    assert_eq!(table.len(), 1);
    assert!(table.get("a").expect("present").combinational);
    assert!(!ClassTable::new().with(ClassSchema::new("a")).is_empty());
    // The five gates 4.3 ships, which used to be an empty list -- so they
    // were documented and unbuildable at the same time.
    let stock = WireCombinators::new();
    assert_eq!(stock.names().len(), 5);
    assert!(stock.get("wire.not").expect("an inverter").combinational);
    assert!(stock.get("wire.and").is_some());
    assert!(
        !stock
            .get("wire.level-to-edge")
            .expect("a detector")
            .combinational,
        "an edge detector holds a bit"
    );
    assert!(stock.get("wire.xor").is_none());
}

#[test]
fn a_nets_block_takes_a_pull_and_nothing_else() {
    let classes = ClassTable::new().with(cpu_class()).with(
        ClassSchema::new("nes.ppu")
            .port("nmi", PortDir::Out)
            .region("regs"),
    );
    let machine = |block: &str| {
        format!(
            "machine \"m\" {{\n  \
                   osc master = 1000000 Hz\n  \
                   space cpubus {{ width = 16 }}\n  \
                   object cpu \"mos6502\" {{ clock = master / 12, space = cpubus }}\n  \
                   object ppu \"nes.ppu\" {{ clock = master / 4 }}\n  \
                   wire ppu.nmi -> cpu.nmi{block}\n\
                 }}\n"
        )
    };
    check(
        &machine(" { pull = \"up\" }"),
        &classes,
        &ValidateOptions::new().requiring_known_classes(),
    )
    .expect("`pull` is what a net block is for");
    check(&machine(""), &classes, &ValidateOptions::new()).expect("and the block stays optional");

    // A net has no class, so what may be said about it is a short closed
    // list rather than a schema — and the diagnostic has to say so.
    let unknown = error(&machine(" { pullup = \"yes\" }"), &classes);
    assert!(unknown.contains("pullup"), "{unknown}");
    assert!(unknown.contains("not an attribute of a net"), "{unknown}");

    let misspelt = error(&machine(" { pull = \"high\" }"), &classes);
    assert!(misspelt.contains("not a resistor"), "{misspelt}");

    let wrong_kind = error(&machine(" { pull = 1 }"), &classes);
    assert!(wrong_kind.contains("`pull` is a word"), "{wrong_kind}");
}

/// A two-pin switch and a port, for the rail tests: `pad.row0`/`pad.col0`
/// both ways, `port.p0` an output, `port.in0` an input.
fn rail_classes() -> ClassTable {
    ClassTable::new()
        .with(
            ClassSchema::new("keypad.matrix")
                .combinational()
                .port_bank("row", PortDir::InOut, 16)
                .port_bank("col", PortDir::InOut, 16),
        )
        .with(
            ClassSchema::new("st.gpio")
                .port_bank("p", PortDir::Out, 16)
                .port_bank("in", PortDir::In, 16),
        )
}

/// A machine with a keypad and a port, and `body` after them.
fn rail_machine(body: &str) -> String {
    format!(
        "machine \"m\" {{\n  \
               object pad \"keypad.matrix\" {{ }}\n  \
               object port \"st.gpio\" {{ }}\n\
             {body}}}\n"
    )
}

#[test]
fn a_push_button_to_ground_validates() {
    // The circuit #96 asked for: the switch's common side on ground, the
    // other side on a pad read through its own pull-up.
    check(
        &rail_machine(
            "  wire gnd -> pad.row0\n  \
                   wire port.p5 -> pad.col0 { pull = \"none\" }\n  \
                   wire pad.col0 -> port.in5\n",
        ),
        &rail_classes(),
        &ValidateOptions::new().requiring_known_classes(),
    )
    .expect("a button to ground is a legal machine");
    // The same rail tied to two pins, and the same tie written twice, are
    // one piece of copper with one driver.
    check(
        &rail_machine(
            "  wire gnd -> pad.row0\n  \
                   wire gnd -> pad.row1\n  \
                   wire gnd -> pad.row0\n  \
                   wire vcc -> port.in3\n",
        ),
        &rail_classes(),
        &ValidateOptions::new(),
    )
    .expect("a rail may feed any number of inputs");
}

#[test]
fn golden_a_rail_tied_to_a_pin_that_cannot_receive() {
    assert_eq!(
        error(&rail_machine("  wire gnd -> port.p0\n"), &rail_classes()),
        "\
error: `port.p0` is an output and cannot be a wire's destination
 --> m.machine:4:15
  |
4 |   wire gnd -> port.p0
  |               ^^^^^^^"
    );
}

#[test]
fn golden_a_net_tied_to_a_rail_that_something_else_drives() {
    // The port drives `pad.col0`'s net, and `gnd` reaches the same net
    // through the second statement: one piece of copper, two drivers.
    assert_eq!(
        error(
            &rail_machine(
                "  wire port.p0 -> pad.col0\n  \
                       wire gnd -> pad.col0\n"
            ),
            &rail_classes()
        ),
        "\
error: `port.p0` drives a net that is tied to `gnd`; a rail is the only driver a net tied to it \
may have — anything else is a short, or a driver that can never move the line. To read the net, \
wire it into an input pin instead
 --> m.machine:4:8
  |
4 |   wire port.p0 -> pad.col0
  |        ^^^^^^^

note: tied to `gnd` here
 --> m.machine:5:3
  |
5 |   wire gnd -> pad.col0
  |   ^^^^^^^^^^^^^^^^^^^^"
    );
    // Through a pin the rail never names directly: the keypad drives
    // `port.in0` from `pad.row0`, and `pad.row0` is on `vcc`.
    let indirect = error(
        &rail_machine(
            "  wire vcc -> pad.row0\n  \
                   wire pad.row0 -> port.in0\n",
        ),
        &rail_classes(),
    );
    assert!(
        indirect.contains("`pad.row0` drives a net that is tied to `vcc`"),
        "{indirect}"
    );
}

#[test]
fn golden_a_net_tied_to_both_rails_is_a_short() {
    assert_eq!(
        error(
            &rail_machine(
                "  wire gnd -> port.in0\n  \
                       wire vcc -> port.in0\n"
            ),
            &rail_classes()
        ),
        "\
error: this ties a net to `vcc` that is already tied to `gnd`: the two rails are shorted together
 --> m.machine:5:3
  |
5 |   wire vcc -> port.in0
  |   ^^^^^^^^^^^^^^^^^^^^

note: tied to `gnd` here
 --> m.machine:4:3
  |
4 |   wire gnd -> port.in0
  |   ^^^^^^^^^^^^^^^^^^^^"
    );
}

#[test]
fn a_ties_block_is_checked_like_a_wires() {
    let bad = error(
        &rail_machine("  wire gnd -> pad.row0 { pull = \"sideways\" }\n"),
        &rail_classes(),
    );
    assert!(bad.contains("is not a resistor"), "{bad}");
}
