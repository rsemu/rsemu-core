use super::*;
use alloc::string::ToString;
use alloc::vec;

// -- sizes --------------------------------------------------------------

#[test]
fn every_size_suffix_is_binary() {
    assert_eq!(parse_size("0").unwrap(), 0);
    assert_eq!(parse_size("4096").unwrap(), 4096);
    assert_eq!(parse_size("4K").unwrap(), 4 * 1024);
    assert_eq!(parse_size("2K").unwrap(), 2048);
    assert_eq!(parse_size("512M").unwrap(), 512 * 1024 * 1024);
    assert_eq!(parse_size("2G").unwrap(), 2 * 1024 * 1024 * 1024);
    assert_eq!(parse_size("1T").unwrap(), 1u64 << 40);
    assert_eq!(parse_size("1P").unwrap(), 1u64 << 50);
    assert_eq!(parse_size("1E").unwrap(), 1u64 << 60);
    assert_eq!(parse_size("8E").unwrap(), 8u64 << 60);
}

#[test]
fn size_suffix_spellings_agree() {
    for spelling in ["1K", "1k", "1KiB", "1kib", "1KB", "1kb", "1Ki", "1ki"] {
        assert_eq!(parse_size(spelling).unwrap(), 1024, "{spelling}");
    }
    // A bare B is bytes, including on zero, which must not be mistaken for
    // a truncated `0b` binary literal.
    assert_eq!(parse_size("7B").unwrap(), 7);
    assert_eq!(parse_size("0B").unwrap(), 0);
    // Hex with a multiplier is legal; the number syntax is shared.
    assert_eq!(parse_size("0x10K").unwrap(), 16 * 1024);
    assert_eq!(parse_size("0x2000").unwrap(), 0x2000);
}

#[test]
fn size_overflow_is_rejected_not_wrapped() {
    // 16 EiB is exactly 2^64.
    let e = parse_size("16E").unwrap_err().to_string();
    assert!(e.contains("16E"), "{e}");
    assert!(e.contains("overflow"), "{e}");
    assert!(parse_size("32E").is_err());
    assert!(parse_size("18446744073709551616").is_err());
    // Just inside the boundary still works.
    assert_eq!(parse_size("15E").unwrap(), 15u64 << 60);
}

#[test]
fn a_bad_size_suffix_says_what_is_allowed() {
    let e = parse_size("4Q").unwrap_err().to_string();
    assert!(e.contains("`4Q`"), "{e}");
    assert!(e.contains("unknown suffix `Q`"), "{e}");
    assert!(e.contains("K, M, G, T, P or E"), "{e}");
    assert!(parse_size("1Kx").is_err());
    assert!(parse_size("1BB").is_err());
    assert!(parse_size("-4K").is_err());
    assert!(parse_size("K").is_err());
}

// -- numbers ------------------------------------------------------------

#[test]
fn number_radix_forms() {
    assert_eq!(parse_uint("0x1234").unwrap(), 0x1234);
    assert_eq!(parse_uint("0X1234").unwrap(), 0x1234);
    assert_eq!(parse_uint("0xdeadBEEF").unwrap(), 0xdead_beef);
    assert_eq!(parse_uint("0b1010_0101").unwrap(), 0xa5);
    assert_eq!(parse_uint("0o755").unwrap(), 0o755);
    assert_eq!(parse_uint("0O755").unwrap(), 0o755);
    assert_eq!(parse_uint("1_000_000").unwrap(), 1_000_000);
    assert_eq!(parse_uint("  42  ").unwrap(), 42);
    // A leading zero is decimal, never octal: C's rule silently changes
    // the value of an ordinary-looking literal.
    assert_eq!(parse_uint("0755").unwrap(), 755);
    assert_eq!(parse_uint("0").unwrap(), 0);
}

#[test]
fn number_errors_are_specific() {
    let e = parse_uint("0xzz").unwrap_err().to_string();
    assert!(e.contains("0xzz"), "{e}");
    let e = parse_uint("_1").unwrap_err().to_string();
    assert!(e.contains("`_` may only separate digits"), "{e}");
    assert!(parse_uint("1_").is_err());
    assert!(parse_uint("12x").is_err());
    assert!(parse_uint("").is_err());
    assert!(parse_uint("-1").is_err());
    // Doubled separators are ugly but unambiguous, like Rust's own.
    assert_eq!(parse_uint("1__0").unwrap(), 10);
    let e = parse_uint("-1").unwrap_err().to_string();
    assert!(e.contains("negative"), "{e}");
}

#[test]
fn integer_overflow_is_rejected_at_both_ends() {
    assert_eq!(parse_uint("18446744073709551615").unwrap(), u64::MAX);
    assert!(parse_uint("18446744073709551616").is_err());
    assert_eq!(parse_int("-9223372036854775808").unwrap(), i64::MIN);
    assert_eq!(parse_int("9223372036854775807").unwrap(), i64::MAX);
    assert!(parse_int("9223372036854775808").is_err());
    assert!(parse_int("-9223372036854775809").is_err());
    assert_eq!(parse_int("+7").unwrap(), 7);
    assert_eq!(parse_int("-0x10").unwrap(), -16);
}

#[test]
fn addresses_use_the_number_syntax() {
    assert_eq!(parse_addr("0x1234").unwrap(), 0x1234);
    assert_eq!(parse_addr("0xffff_ffff").unwrap(), 0xffff_ffff);
    let e = parse_addr("nowhere").unwrap_err().to_string();
    assert!(e.contains("address"), "{e}");
}

// -- booleans and durations --------------------------------------------

#[test]
fn booleans_accept_the_usual_spellings_but_not_numbers() {
    for t in ["true", "TRUE", "yes", "on", " True "] {
        assert!(parse_bool(t).unwrap(), "{t}");
    }
    for f in ["false", "No", "OFF"] {
        assert!(!parse_bool(f).unwrap(), "{f}");
    }
    assert!(parse_bool("1").is_err());
    let e = parse_bool("maybe").unwrap_err().to_string();
    assert!(e.contains("true/false"), "{e}");
}

#[test]
fn durations_parse_every_unit() {
    assert_eq!(parse_duration("1ps").unwrap().as_picos(), 1);
    assert_eq!(parse_duration("1ns").unwrap().as_picos(), 1_000);
    assert_eq!(parse_duration("1us").unwrap().as_nanos(), 1_000);
    assert_eq!(parse_duration("1\u{b5}s").unwrap().as_nanos(), 1_000);
    assert_eq!(parse_duration("10ms").unwrap().as_nanos(), 10_000_000);
    assert_eq!(parse_duration("2s").unwrap().as_millis(), 2_000);
    assert_eq!(parse_duration("3m").unwrap().as_secs(), 180);
    assert_eq!(parse_duration("1h").unwrap().as_secs(), 3600);
    assert_eq!(parse_duration("1h30m").unwrap().as_secs(), 5400);
    assert_eq!(parse_duration("1s500ms").unwrap().as_millis(), 1500);
}

#[test]
fn a_duration_without_a_unit_is_an_error() {
    let e = parse_duration("10").unwrap_err().to_string();
    assert!(e.contains("no unit"), "{e}");
    assert!(e.contains("ms"), "{e}");
    let e = parse_duration("10fortnights").unwrap_err().to_string();
    assert!(e.contains("unknown unit"), "{e}");
    assert!(parse_duration("-1s").is_err());
    assert!(parse_duration("").is_err());
    // A sign inside is not subtraction, and must not be quietly dropped:
    // `1h-30m` used to come back as ninety minutes.
    let e = parse_duration("1h-30m").unwrap_err().to_string();
    assert!(e.contains("sign"), "{e}");
    assert!(parse_duration("1h+30m").is_err());
    assert_eq!(parse_duration("+10ms").unwrap().as_nanos(), 10_000_000);
    // 213 days fits; a year does not.
    assert!(parse_duration("5000h").unwrap().as_secs() > 0);
    let e = parse_duration("9000h").unwrap_err().to_string();
    assert!(e.contains("overflow"), "{e}");
}

// -- extraction errors --------------------------------------------------

#[test]
fn wrong_type_names_the_property_the_expectation_and_the_find() {
    let v = Value::Str("big".into());
    let e = v.to_size("size").unwrap_err().to_string();
    assert!(e.contains("`size`"), "{e}");
    assert!(e.contains("expected size"), "{e}");
    assert!(e.contains("found string"), "{e}");
    assert!(e.contains("\"big\""), "{e}");

    let e = Value::List(vec![])
        .to_uint("count")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("`count`") && e.contains("expected unsigned integer"),
        "{e}"
    );
    assert!(e.contains("found list"), "{e}");

    let e = Value::Bool(true).to_link("space").unwrap_err().to_string();
    assert!(
        e.contains("expected link") && e.contains("found boolean"),
        "{e}"
    );
}

#[test]
fn common_mistakes_get_a_hint() {
    let e = Value::Str("true".into())
        .to_bool("readonly")
        .unwrap_err()
        .to_string();
    assert!(e.contains("without quotes"), "{e}");

    let e = Value::Uint(10)
        .to_duration("timeout")
        .unwrap_err()
        .to_string();
    assert!(e.contains("need a unit"), "{e}");
    assert!(e.contains("10ms"), "{e}");

    let e = Value::Int(-1).to_size("size").unwrap_err().to_string();
    assert!(e.contains("negative"), "{e}");
}

#[test]
fn numeric_kinds_coerce_but_strings_never_do() {
    assert_eq!(Value::Uint(5).to_size("s").unwrap(), 5);
    assert_eq!(Value::Size(5).to_uint("s").unwrap(), 5);
    assert_eq!(Value::Addr(5).to_size("s").unwrap(), 5);
    assert_eq!(Value::Int(5).to_uint("s").unwrap(), 5);
    assert_eq!(Value::Uint(5).to_int("s").unwrap(), 5);
    assert!(Value::Str("5".into()).to_uint("s").is_err());
    let e = Value::Uint(u64::MAX).to_int("s").unwrap_err().to_string();
    assert!(e.contains("does not fit"), "{e}");
}

#[test]
fn narrow_integers_range_check_instead_of_truncating() {
    let props = Props::new().with("width", 70000u32);
    let mut r = props.reader();
    let e = r.require::<u16>("width").unwrap_err().to_string();
    assert!(e.contains("70000"), "{e}");
    assert!(e.contains("16-bit unsigned integer"), "{e}");
}

// -- Props --------------------------------------------------------------

#[test]
fn iteration_follows_insertion_order() {
    let mut props = Props::new();
    for name in ["zeta", "alpha", "middle", "beta"] {
        props.insert(name, 1u64);
    }
    assert_eq!(
        props.names().collect::<Vec<_>>(),
        ["zeta", "alpha", "middle", "beta"]
    );
    // Overwriting keeps the original position: a CLI override must not
    // reorder the file it overrides.
    props.insert("alpha", 2u64);
    assert_eq!(
        props.names().collect::<Vec<_>>(),
        ["zeta", "alpha", "middle", "beta"]
    );
    assert_eq!(props.get("alpha"), Some(&Value::Uint(2)));
    assert_eq!(props.len(), 4);

    props.remove("middle");
    assert_eq!(props.names().collect::<Vec<_>>(), ["zeta", "alpha", "beta"]);
}

#[test]
fn iteration_order_is_stable_across_identical_builds() {
    let build = || {
        Props::new()
            .with("size", Value::Size(2048))
            .with("base", Value::Addr(0x8000))
            .with("name", "wram")
    };
    let a: Vec<_> = build().names().map(ToOwned::to_owned).collect();
    let b: Vec<_> = build().names().map(ToOwned::to_owned).collect();
    assert_eq!(a, b);
    assert_eq!(a, ["size", "base", "name"]);
}

#[test]
fn missing_required_property_says_what_it_wanted() {
    let props = Props::new();
    let mut r = props.reader();
    let e = r.require::<u64>("clock").unwrap_err().to_string();
    assert!(e.contains("missing required property `clock`"), "{e}");
    assert!(e.contains("unsigned integer"), "{e}");
    assert!(Props::new().require("clock").is_err());
}

#[test]
fn defaults_and_optionals() {
    let props = Props::new().with("size", Value::Size(4096));
    let mut r = props.reader();
    assert_eq!(r.require_size("size").unwrap(), 4096);
    assert_eq!(r.or_size("stride", 16).unwrap(), 16);
    assert!(!r.or("readonly", false).unwrap());
    assert_eq!(r.or_str("name", "unnamed").unwrap(), "unnamed");
    assert_eq!(r.optional::<u64>("irq").unwrap(), None);
    r.finish().unwrap();
}

// -- unknown properties -------------------------------------------------

#[test]
fn a_typo_is_an_error_with_a_suggestion() {
    let props = Props::new()
        .with("size", Value::Size(2048))
        .with("clok", Value::Uint(12));
    let mut r = props.reader();
    let _ = r.require_size("size").unwrap();
    let _ = r.or("clock", 0u64).unwrap();
    let e = r.finish().unwrap_err().to_string();
    assert!(e.contains("unknown property `clok`"), "{e}");
    assert!(e.contains("did you mean `clock`?"), "{e}");
    assert!(e.contains("known properties: `size`, `clock`"), "{e}");
}

#[test]
fn several_unknowns_are_reported_together_in_order() {
    let props = Props::new()
        .with("zzz", 1u64)
        .with("size", Value::Size(1))
        .with("aaa", 1u64);
    let mut r = props.reader();
    let _ = r.require_size("size").unwrap();
    let e = r.finish().unwrap_err().to_string();
    assert!(e.starts_with("unknown properties `zzz`, `aaa`"), "{e}");
}

// -- media --------------------------------------------------------------

#[test]
fn media_is_cheap_to_clone_and_says_nothing_about_its_contents() {
    let image: &[u8] = &[0u8; 4096];
    let media = Media::new("cart", image);
    assert_eq!(media.name(), "cart");
    assert_eq!(media.len(), 4096);
    assert!(!media.is_empty());
    // A 4 KiB hex dump in an error message helps nobody, and a ROM is
    // measured in megabytes.
    let shown = format!("{media:?}");
    assert!(shown.contains("cart") && shown.contains("4096"), "{shown}");
    assert!(shown.len() < 60, "debug output is a summary: {shown}");
    // Display is the same promise, for the `{value}` in a property error.
    let shown = Value::Media(media.clone()).to_string();
    assert!(shown.contains("cart") && shown.contains("4096"), "{shown}");
}

#[test]
fn an_unbound_media_slot_is_told_apart_from_a_type_error() {
    // A surviving string means realize found nothing bound to the slot,
    // which is a different problem from writing `rom = 4096`.
    let named = Props::new().with("rom", "cart");
    let e = named.reader().require_media("rom").unwrap_err().to_string();
    assert!(e.contains("cart"), "{e}");
    assert!(e.contains("nothing is bound"), "{e}");

    let wrong = Props::new().with("rom", 4096u64);
    let e = wrong.reader().require_media("rom").unwrap_err().to_string();
    assert!(e.contains("expected media"), "{e}");

    // And a missing one says how to supply it, because "missing required
    // property" alone does not tell you that a media slot is a thing.
    let empty = Props::new();
    let e = empty.reader().require_media("rom").unwrap_err().to_string();
    assert!(e.contains("--rom"), "{e}");
    assert!(empty.reader().optional_media("rom").unwrap().is_none());
}

#[test]
fn media_cannot_be_written_as_text() {
    // `-p rom=smb.nes` must not silently produce a slot named `smb.nes`;
    // media is bound by the caller, never parsed out of a machine file.
    let e = parse_as("rom", ValueKind::Media, "smb.nes")
        .unwrap_err()
        .to_string();
    assert!(e.contains("bound by name"), "{e}");
    assert_eq!(ValueKind::Media.as_str(), "media");
}

#[test]
fn check_known_is_the_validate_stage_form() {
    let props = Props::new().with("size", Value::Size(1)).with("siez", 1u64);
    let e = props
        .check_known(&["size", "base"])
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("`siez`") && e.contains("did you mean `size`?"),
        "{e}"
    );
    assert!(props.check_known(&["size", "siez"]).is_ok());

    let e = Props::new()
        .with("anything", 1u64)
        .check_known(&[])
        .unwrap_err()
        .to_string();
    assert!(e.contains("takes no properties"), "{e}");
}

#[test]
fn touch_suppresses_the_unknown_report() {
    let props = Props::new().with("clock", "master / 12");
    let mut r = props.reader();
    assert!(r.touch("clock").is_some());
    r.finish().unwrap();
}

#[test]
fn suggestions_do_not_fire_on_unrelated_names() {
    assert_eq!(suggest("clok", &["clock", "size"]), Some("clock"));
    assert_eq!(suggest("engien", &["engine"]), Some("engine"));
    // A transposition costs one edit, not two.
    assert_eq!(suggest("siez", &["size", "base"]), Some("size"));
    assert_eq!(edit_distance("siez", "size"), 1);
    assert_eq!(suggest("frobnicate", &["clock", "size"]), None);
    // Three-letter names tolerate one edit, no more, so near-misses
    // between genuinely different short names stay silent.
    assert_eq!(suggest("irq", &["iru"]), Some("iru"));
    assert_eq!(suggest("irq", &["dma"]), None);
}

// -- ranges and enums ---------------------------------------------------

#[test]
fn range_checking_reports_the_bound_it_broke() {
    let props = Props::new().with("width", 65u64);
    let mut r = props.reader();
    let e = r
        .require_range::<u64>("width", 1..=64)
        .unwrap_err()
        .to_string();
    assert!(e.contains("`width`"), "{e}");
    assert!(e.contains("65 is out of range 1..=64"), "{e}");

    let props = Props::new().with("width", 16u64);
    let mut r = props.reader();
    assert_eq!(r.require_range::<u64>("width", 1..=64).unwrap(), 16);
    // The default is checked too, so a device cannot ship one out of range.
    let props = Props::new();
    let mut r = props.reader();
    assert_eq!(r.or_range::<u64>("width", 8, 1..=64).unwrap(), 8);
    assert!(r.or_range::<u64>("other", 99, 1..=64).is_err());
}

#[test]
fn enum_checking_lists_the_alternatives() {
    let props = Props::new().with("engine", "intrep");
    let mut r = props.reader();
    let e = r
        .require_enum("engine", &["interp", "jit", "auto"])
        .unwrap_err()
        .to_string();
    assert!(e.contains("`engine`"), "{e}");
    assert!(e.contains("expected one of `interp`, `jit`, `auto`"), "{e}");
    assert!(e.contains("found \"intrep\""), "{e}");
    assert!(e.contains("did you mean `interp`?"), "{e}");

    let props = Props::new().with("engine", "jit");
    let mut r = props.reader();
    assert_eq!(r.require_enum("engine", &["interp", "jit"]).unwrap(), "jit");
    let props = Props::new();
    let mut r = props.reader();
    assert_eq!(
        r.or_enum("engine", "interp", &["interp", "jit"]).unwrap(),
        "interp"
    );
}

// -- links, lists, maps -------------------------------------------------

#[test]
fn links_validate_their_path_syntax() {
    let link = Link::new("ppu.regs").unwrap();
    assert_eq!(link.as_str(), "ppu.regs");
    assert_eq!(link.root(), "ppu");
    assert_eq!(link.segments().collect::<Vec<_>>(), ["ppu", "regs"]);
    assert!(Link::new("cpu0").is_ok());
    assert!(Link::new("a-b.c_d").is_ok());
    assert!(Link::new("").is_err());
    assert!(Link::new("a..b").is_err());
    let e = Link::new("a.b!").unwrap_err().to_string();
    assert!(e.contains("unexpected `!`"), "{e}");
}

#[test]
fn lists_and_nested_maps_extract() {
    let inner = Props::new().with("size", Value::Size(4096));
    let props = Props::new()
        .with("irqs", vec![Value::Uint(3), Value::Uint(5)])
        .with("bar0", inner)
        .with("space", Link::new("cpubus").unwrap());
    let mut r = props.reader();
    assert_eq!(r.require_list("irqs").unwrap().len(), 2);
    assert_eq!(
        r.require_map("bar0").unwrap().require("size").unwrap(),
        &Value::Size(4096)
    );
    assert_eq!(r.require_link("space").unwrap().as_str(), "cpubus");
    r.finish().unwrap();
}

// -- display and scalar guessing ---------------------------------------

#[test]
fn values_print_the_way_a_machine_file_writes_them() {
    assert_eq!(Value::Size(512 * 1024 * 1024).to_string(), "512M");
    assert_eq!(Value::Size(1024).to_string(), "1K");
    assert_eq!(Value::Size(1536).to_string(), "1536");
    assert_eq!(Value::Size(0).to_string(), "0");
    assert_eq!(Value::Addr(0x2000).to_string(), "0x2000");
    assert_eq!(Value::Str("ntsc".into()).to_string(), "\"ntsc\"");
    assert_eq!(Value::Int(-4).to_string(), "-4");
    assert_eq!(
        Value::List(vec![Value::Uint(3), Value::Uint(5)]).to_string(),
        "[3, 5]"
    );
    assert_eq!(
        Value::Map(Props::new().with("size", Value::Size(2048))).to_string(),
        "{ size = 2K }"
    );
    assert_eq!(parse_duration("10ms").unwrap().to_string(), "10ms");
    assert_eq!(parse_duration("1h30m").unwrap().to_string(), "90m");
    assert_eq!(Duration::ZERO.to_string(), "0s");
}

#[test]
fn scalar_guessing_covers_the_cli_override_case() {
    assert_eq!(Value::parse_scalar("4M"), Value::Size(4 * 1024 * 1024));
    assert_eq!(Value::parse_scalar("0x8000"), Value::Uint(0x8000));
    assert_eq!(Value::parse_scalar("42"), Value::Uint(42));
    assert_eq!(Value::parse_scalar("-42"), Value::Int(-42));
    assert_eq!(Value::parse_scalar("true"), Value::Bool(true));
    assert_eq!(
        Value::parse_scalar("10ms"),
        Value::Duration(Duration::from_millis(10).unwrap())
    );
    assert_eq!(Value::parse_scalar("ntsc"), Value::Str("ntsc".into()));
    // A guessed size still reads as a number wherever a number is wanted.
    assert_eq!(Value::parse_scalar("4M").to_uint("ram").unwrap(), 4194304);
}

#[test]
fn parse_as_prefixes_the_property_name() {
    let e = parse_as("ram", ValueKind::Size, "4Q")
        .unwrap_err()
        .to_string();
    assert!(e.contains("property `ram`:"), "{e}");
    assert!(e.contains("unknown suffix `Q`"), "{e}");
    assert_eq!(
        parse_as("base", ValueKind::Addr, "0x8000").unwrap(),
        Value::Addr(0x8000)
    );
    assert!(parse_as("x", ValueKind::List, "1,2").is_err());
}

#[test]
fn props_are_send_and_sync() {
    // Devices are `Send + Sync` from the first commit (`CLAUDE.md`), and
    // they hold their properties.
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Props>();
    assert_send_sync::<Value>();
    assert_send_sync::<Duration>();
    assert_send_sync::<Link>();
}
