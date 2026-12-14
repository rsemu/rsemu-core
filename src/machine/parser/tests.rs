use super::*;
use crate::machine::ast::NamePart;

fn dump(text: &str) -> String {
    let src = SourceFile::new("t.machine", text);
    parse(&src).expect("should parse").dump()
}

fn err(text: &str) -> String {
    let src = SourceFile::new("t.machine", text);
    parse(&src).expect_err("should fail").message
}

#[test]
fn statements_round_trip_through_the_dumper() {
    assert_eq!(
        dump("param region = \"ntsc\"\n"),
        "param region = \"ntsc\"\n"
    );
    assert_eq!(dump("param ram\n"), "param ram\n");
    assert_eq!(
        dump("osc master = 236250000/11 Hz\n"),
        "osc master = (236250000 / 11) Hz\n"
    );
    assert_eq!(
        dump("space cpubus { width = 16, unassigned = open-bus }\n"),
        "space cpubus { width = 16, unassigned = open-bus }\n"
    );
    assert_eq!(
        dump("object ram \"wram\" { size = 2K }\n"),
        "object ram \"wram\" { size = 2048 }\n"
    );
    assert_eq!(dump("object ram \"wram\"\n"), "object ram \"wram\" {}\n");
    assert_eq!(
        dump("map cpubus 0x0000 size 0x2000 = mirror(wram)\n"),
        "map cpubus 0 size 8192 = mirror(wram)\n"
    );
    assert_eq!(
        dump("wire ppu.nmi -> cpu.nmi\n"),
        "wire ppu.nmi -> cpu.nmi\n"
    );
    assert_eq!(
        dump("include \"pci-common.machine\"\n"),
        "include \"pci-common.machine\"\n"
    );
}

#[test]
fn precedence_is_the_usual_one() {
    assert_eq!(dump("param x = 1 + 2 * 3\n"), "param x = (1 + (2 * 3))\n");
    assert_eq!(dump("param x = (1 + 2) * 3\n"), "param x = ((1 + 2) * 3)\n");
    assert_eq!(dump("param x = 8 / 2 / 2\n"), "param x = ((8 / 2) / 2)\n");
    assert_eq!(dump("param x = -3 + 1\n"), "param x = ((-3) + 1)\n");
    assert_eq!(dump("param x = 7 % 2\n"), "param x = (7 % 2)\n");
}

#[test]
fn values_cover_the_property_types() {
    assert_eq!(dump("param x = true\n"), "param x = true\n");
    assert_eq!(dump("param x = false\n"), "param x = false\n");
    assert_eq!(dump("param x = [1, 2, 3]\n"), "param x = [1, 2, 3]\n");
    assert_eq!(dump("param x = []\n"), "param x = []\n");
    assert_eq!(
        dump("param x = { a = 1, b = \"two\" }\n"),
        "param x = { a = 1, b = \"two\" }\n"
    );
    assert_eq!(dump("param x = 10ms\n"), "param x = 10000000\n");
    assert_eq!(dump("param x = cpu.irq\n"), "param x = cpu.irq\n");
}

#[test]
fn numbered_property_names_are_literal_and_keep_their_spelling() {
    let src = SourceFile::new("t", r#"object io "device" { pin-007 = { bit-1-0 = 1 } }"#);
    let unit = parse(&src).expect("should parse");
    let Stmt::Object(obj) = &unit.stmts[0] else {
        panic!("not an object");
    };
    let name = &obj.props[0].name;
    assert_eq!(name.as_literal(), Some("pin-007"));
    assert_eq!(
        &src.text()[name.span.start as usize..name.span.end as usize],
        "pin-007"
    );
    assert_eq!(unit.dump().trim(), src.text());
    for key in ["pin -1", "pin- 1", "pin - 1", "pin-1K"] {
        let text = format!(r#"object io "device" {{ {key} = 1 }}"#);
        assert!(parse(&SourceFile::new("t", &text)).is_err(), "{key}");
    }
}

#[test]
fn subtraction_stays_arithmetic_even_directly_before_equals() {
    assert_eq!(
        dump("map mem n-1 size count-2 = ram\n"),
        "map mem (n - 1) size (count - 2) = ram\n"
    );
}

#[test]
fn commas_between_properties_are_optional() {
    let with = dump("object cpu \"mos6502\" { clock = master / 12, space = cpubus }\n");
    let without = dump("object cpu \"mos6502\" {\n  clock = master / 12\n  space = cpubus\n}\n");
    assert_eq!(with, without);
    // A trailing comma is fine too.
    assert_eq!(dump("space s { width = 8, }\n"), "space s { width = 8 }\n");
}

#[test]
fn a_bare_expression_never_swallows_the_next_statement() {
    // `master` must not absorb the `(` on the following line as a call.
    let text = "object cpu \"c\" { clock = master }\nparam x = 1\n";
    assert_eq!(
        dump(text),
        "object cpu \"c\" { clock = master }\nparam x = 1\n"
    );
}

#[test]
fn templates_loops_and_instances_parse() {
    let text = "\
template cpu_complex(id, clock = master / 12) {
  object cpu$id \"mos6502\" { clock = clock }
  wire cpu$id.irq -> pic.in$id
}
for i in 0..4 {
  instance core$i = cpu_complex(id = i, clock = master / 12)
}
for j in 0..=3 { object bank${j + 1} \"ram\" }
";
    assert_eq!(
        dump(text),
        "\
template cpu_complex(id, clock = (master / 12)) {
  object cpu$id \"mos6502\" { clock = clock }
  wire cpu$id.irq -> pic.in$id
}
for i in 0..4 {
  instance core$i = cpu_complex(id = i, clock = (master / 12))
}
for j in 0..=3 {
  object bank${(j + 1)} \"ram\" {}
}
"
    );
}

#[test]
fn a_template_may_take_no_parameters() {
    assert_eq!(
        dump("template t { object a \"b\" }\ninstance x = t\n"),
        "template t() {\n  object a \"b\" {}\n}\ninstance x = t()\n"
    );
}

#[test]
fn positional_instance_arguments_are_allowed() {
    assert_eq!(dump("instance x = t(1, 2)\n"), "instance x = t(1, 2)\n");
}

#[test]
fn substituted_names_keep_their_parts() {
    let src = SourceFile::new("t", "for i in 0..2 { object cpu$i \"c\" }\n");
    let unit = parse(&src).expect("should parse");
    let Stmt::For(f) = &unit.stmts[0] else {
        panic!("not a for");
    };
    let Stmt::Object(obj) = &f.body[0] else {
        panic!("not an object");
    };
    assert_eq!(obj.name.parts.len(), 2);
    assert!(matches!(&obj.name.parts[0], NamePart::Literal(t) if t == "cpu"));
    assert!(matches!(&obj.name.parts[1], NamePart::Substitution(_)));
    assert_eq!(obj.name.as_literal(), None);
    // The span covers `cpu$i`, not just `cpu`.
    assert_eq!(
        &src.text()[obj.name.span.start as usize..obj.name.span.end as usize],
        "cpu$i"
    );
}

#[test]
fn spans_point_at_what_was_written() {
    let text = "machine \"nes\" {\n  object cpu \"mos6502\" { clock = master / 12 }\n}\n";
    let src = SourceFile::new("t", text);
    let unit = parse(&src).expect("should parse");
    let Stmt::Machine(m) = &unit.stmts[0] else {
        panic!("not a machine");
    };
    assert_eq!(src.location(m.span.start).line, 1);
    assert_eq!(src.location(m.span.end).line, 3);
    let Stmt::Object(obj) = &m.body[0] else {
        panic!("not an object");
    };
    assert_eq!(
        &text[obj.class.span.start as usize..obj.class.span.end as usize],
        "\"mos6502\""
    );
    let value = &obj.props[0].value;
    assert_eq!(
        &text[value.span().start as usize..value.span().end as usize],
        "master / 12"
    );
}

#[test]
fn parse_errors_are_specific() {
    assert_eq!(
        err("machine \"nes\" {\n"),
        "expected `}`, found end of file"
    );
    assert!(
        err("frobnicate x\n")
            .starts_with("unknown statement `frobnicate`; expected one of `machine`")
    );
    assert_eq!(
        err("machine nes {}\n"),
        "expected a quoted machine name, found `nes`"
    );
    assert_eq!(
        err("osc master = 12\n"),
        "expected a frequency unit (`Hz`, `kHz`, `MHz` or `GHz`), found end of file"
    );
    assert_eq!(
        err("osc master = 12 Hertz\n"),
        "expected a frequency unit (`Hz`, `kHz`, `MHz` or `GHz`), found `Hertz`"
    );
    assert_eq!(
        err("map cpubus 0 0x20 = ram\n"),
        "expected `size`, found a number"
    );
    assert_eq!(err("wire a b\n"), "expected `->`, found `b`");
    assert_eq!(
        err("space s { 12 = 4 }\n"),
        "expected a property name or `}`, found a number"
    );
    assert_eq!(err("space s { width = }\n"), "expected a value, found `}`");
    assert_eq!(
        err("param x = 1 +\n"),
        "expected a value, found end of file"
    );
    assert_eq!(
        err("machine \"a\" { machine \"b\" {} }\n"),
        "a `machine` block cannot be nested inside another block"
    );
    assert_eq!(
        err("for i in 0 4 {}\n"),
        "expected `..` or `..=`, found a number"
    );
    assert_eq!(err("}\n"), "expected a statement, found `}`");
    assert_eq!(
        err("param x = $ i\n"),
        "expected a name or `{` directly after `$`, found `i`"
    );
}

#[test]
fn nesting_is_capped_rather_than_overflowing() {
    let mut text = String::from("param x = ");
    for _ in 0..500 {
        text.push('(');
    }
    assert!(err(&text).starts_with("nested more than 64 levels deep"));

    let mut blocks = String::new();
    for _ in 0..500 {
        blocks.push_str("template t { ");
    }
    assert!(err(&blocks).starts_with("nested more than 64 levels deep"));

    // Unary chains recurse too.
    let mut minus = String::from("param x = ");
    for _ in 0..500 {
        minus.push('-');
    }
    minus.push('1');
    assert!(err(&minus).starts_with("nested more than 64 levels deep"));
}

#[test]
fn depth_is_released_so_wide_files_are_fine() {
    // 200 sibling blocks, each shallow: the guard must not accumulate.
    let mut text = String::new();
    for _ in 0..200 {
        text.push_str("space s { a = (1 + (2 * 3)) }\n");
    }
    let src = SourceFile::new("t", &text);
    assert!(parse(&src).is_ok());
}

#[test]
fn a_wire_may_carry_a_block_of_net_attributes() {
    // The resistor belongs to the copper rather than to either pin, so it
    // is written on the wire, and the printer puts it back where it was.
    let dumped = dump(r#"machine "m" { wire keypad.col0 -> gpioc.in0 { pull = "up" } }"#);
    assert!(
        dumped.contains(r#"wire keypad.col0 -> gpioc.in0 { pull = "up" }"#),
        "{dumped}"
    );
    // A bare wire still prints as a bare wire.
    let plain = dump(r#"machine "m" { wire a.out -> b.in }"#);
    assert!(plain.contains("wire a.out -> b.in\n"), "{plain}");
}

#[test]
fn a_net_attribute_block_is_checked_for_syntax_like_any_other() {
    assert!(
        err(r#"machine "m" { wire a.out -> b.in { pull } }"#).contains('='),
        "a property still needs a value"
    );
}

#[test]
fn drop_and_replace_parse_inside_a_machine_body() {
    assert_eq!(
        dump(
            "machine \"b\" extends \"a\" {\n  drop object core0.atecc\n  replace object oled \
             \"solomon.ssd1306\" { variant = \"ssd1312\" }\n  replace object rom \"rom\"\n}\n"
        ),
        "machine \"b\" {\n  drop object core0.atecc\n  replace object oled \"solomon.ssd1306\" \
         { variant = \"ssd1312\" }\n  replace object rom \"rom\" {}\n}\n"
    );
    // Still ordinary words everywhere else: an object may be called `drop`.
    assert_eq!(
        dump("machine \"m\" { object drop \"x\" }\n"),
        "machine \"m\" {\n  object drop \"x\" {}\n}\n"
    );
}

#[test]
fn drop_and_replace_are_refused_outside_a_machine_body() {
    for text in [
        "drop object atecc\n",
        "replace object oled \"x\"\n",
        "machine \"m\" { for i in 0..2 { drop object led$i } }\n",
        "template t() { replace object oled \"x\" }\n",
    ] {
        let message = err(text);
        assert!(
            message.contains("only appears directly inside a `machine` block"),
            "{text}: {message}"
        );
    }
}

#[test]
fn drop_and_replace_say_what_they_act_on() {
    let message = err("machine \"m\" { drop atecc }\n");
    assert!(message.contains("expected `object`"), "{message}");
    let message = err("machine \"m\" { replace object oled { a = 1 } }\n");
    assert!(message.contains("quoted device class"), "{message}");
    let message = err("machine \"m\" { drop object }\n");
    assert!(message.starts_with("expected"), "{message}");
}
