use super::*;
use alloc::string::ToString;

#[test]
fn renders_message_location_and_caret() {
    let text = "machine \"nes\" {\n  param x = 1\n}\n";
    let src = SourceFile::new("nes.machine", text);
    let d = Diagnostic::new(Span::new(18, 23), "unknown statement `param`");
    assert_eq!(
        d.render(&src),
        "\
error: unknown statement `param`\n \
--> nes.machine:2:3\n  \
|\n\
2 |   param x = 1\n  \
|   ^^^^^"
    );
}

#[test]
fn a_note_adds_a_second_block() {
    let text = "a {\nb\n";
    let src = SourceFile::new("m", text);
    let d = Diagnostic::new(Span::at(6), "expected `}`, found end of file")
        .with_note(Span::new(2, 3), "unclosed `{` here");
    assert_eq!(
        d.render(&src),
        "\
error: expected `}`, found end of file\n \
--> m:3:1\n  \
|\n\
3 |\n  \
| ^\n\
\n\
note: unclosed `{` here\n \
--> m:1:3\n  \
|\n\
1 | a {\n  \
|   ^"
    );
}

#[test]
fn to_error_puts_the_location_in_at_and_the_caret_in_message() {
    let src = SourceFile::new("m", "x = 1\n");
    let d = Diagnostic::new(Span::new(4, 5), "bad value");
    let err = d.to_error(&src);
    match &err {
        Error::Config { at, message } => {
            assert_eq!(at, "m:1:5");
            assert_eq!(message, "bad value\n  |\n1 | x = 1\n  |     ^");
        }
        other => panic!("wrong variant: {other:?}"),
    }
    // Display is what a CLI prints, and it must be self-contained.
    assert_eq!(
        err.to_string(),
        "m:1:5: bad value\n  |\n1 | x = 1\n  |     ^"
    );
}

#[test]
fn the_gutter_widens_with_the_line_number() {
    let mut text = String::new();
    for _ in 0..11 {
        text.push_str("x\n");
    }
    text.push_str("bad\n");
    let src = SourceFile::new("m", &text);
    let d = Diagnostic::new(Span::new(22, 25), "here");
    assert_eq!(
        d.render(&src),
        "error: here\n  --> m:12:1\n   |\n12 | bad\n   | ^^^"
    );
}

#[test]
fn a_multi_line_span_carets_only_its_first_line() {
    let src = SourceFile::new("m", "abc\ndef\n");
    let d = Diagnostic::new(Span::new(1, 6), "spans two lines");
    assert!(d.render(&src).ends_with("1 | abc\n  |  ^^"));
}

#[test]
fn tabs_in_the_indent_are_preserved_in_the_caret_padding() {
    let src = SourceFile::new("m", "\tx = 1\n");
    let d = Diagnostic::new(Span::new(1, 2), "here");
    assert!(d.render(&src).ends_with("1 | \tx = 1\n  | \t^"));
}

#[test]
fn digits_counts_decimal_places() {
    assert_eq!(digits(0), 1);
    assert_eq!(digits(9), 1);
    assert_eq!(digits(10), 2);
    assert_eq!(digits(u32::MAX), 10);
}
