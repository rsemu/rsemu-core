use super::*;

fn kinds(text: &str) -> Vec<TokenKind> {
    let src = SourceFile::new("t", text);
    tokenize(&src)
        .expect("should lex")
        .into_iter()
        .map(|t| t.kind)
        .collect()
}

fn error(text: &str) -> String {
    let src = SourceFile::new("t", text);
    tokenize(&src).expect_err("should fail").message
}

fn num(text: &str) -> NumLit {
    match &kinds(text)[0] {
        TokenKind::Num(n) => *n,
        other => panic!("not a number: {other:?}"),
    }
}

#[test]
fn punctuation_and_the_arrow() {
    assert_eq!(
        kinds("{ } ( ) [ ] , = -> . .. ..= + - * / % $"),
        alloc::vec![
            TokenKind::LBrace,
            TokenKind::RBrace,
            TokenKind::LParen,
            TokenKind::RParen,
            TokenKind::LBracket,
            TokenKind::RBracket,
            TokenKind::Comma,
            TokenKind::Eq,
            TokenKind::Arrow,
            TokenKind::Dot,
            TokenKind::DotDot,
            TokenKind::DotDotEq,
            TokenKind::Plus,
            TokenKind::Minus,
            TokenKind::Star,
            TokenKind::Slash,
            TokenKind::Percent,
            TokenKind::Dollar,
            TokenKind::Eof,
        ]
    );
}

#[test]
fn comments_run_to_end_of_line() {
    assert_eq!(
        kinds("a # comment ) ] } \n b"),
        alloc::vec![
            TokenKind::Ident("a".to_string()),
            TokenKind::Ident("b".to_string()),
            TokenKind::Eof
        ]
    );
    // A comment at end of file needs no newline to close it.
    assert_eq!(kinds("# only a comment"), alloc::vec![TokenKind::Eof]);
}

#[test]
fn identifiers_may_contain_hyphens_between_letters() {
    assert_eq!(
        kinds("open-bus"),
        alloc::vec![TokenKind::Ident("open-bus".to_string()), TokenKind::Eof]
    );
    // Digits do not attach: `n-1` is subtraction.
    assert_eq!(
        kinds("n-1"),
        alloc::vec![
            TokenKind::Ident("n".to_string()),
            TokenKind::Minus,
            TokenKind::Num(NumLit {
                value: 1,
                digits: 1,
                radix: Radix::Dec,
                unit: NumUnit::None,
            }),
            TokenKind::Eof
        ]
    );
    // And a trailing hyphen is not swallowed.
    assert_eq!(
        kinds("a -> b"),
        alloc::vec![
            TokenKind::Ident("a".to_string()),
            TokenKind::Arrow,
            TokenKind::Ident("b".to_string()),
            TokenKind::Eof
        ]
    );
}

#[test]
fn numbers_in_every_base_with_separators() {
    assert_eq!(num("1234").value, 1234);
    assert_eq!(num("0x2000").value, 0x2000);
    assert_eq!(num("0X2000").radix, Radix::Hex);
    assert_eq!(num("0b1010").value, 0b1010);
    assert_eq!(num("0o755").value, 0o755);
    assert_eq!(num("236_250_000").value, 236_250_000);
    assert_eq!(num("0xdead_beef").value, 0xdead_beef);
}

#[test]
fn size_and_duration_suffixes_scale_the_value() {
    assert_eq!(num("2K").value, 2048);
    assert_eq!(num("2K").digits, 2);
    assert_eq!(num("2K").unit, NumUnit::Size(SizeUnit::Kilo));
    assert_eq!(num("4M").value, 4 << 20);
    assert_eq!(num("8G").value, 8 << 30);
    assert_eq!(num("1T").value, 1 << 40);
    assert_eq!(num("512KiB").value, 512 * 1024);
    assert_eq!(num("4m").unit, NumUnit::Size(SizeUnit::Mega));
    // `ms` is a duration, not a case-folded `MB`.
    assert_eq!(num("1ms").unit, NumUnit::Duration(DurationUnit::Millis));
    assert_eq!(num("1ms").value, 1_000_000);
    assert_eq!(num("2s").value, 2_000_000_000);
    assert_eq!(num("100ns").value, 100);
}

#[test]
fn strings_resolve_escapes() {
    assert_eq!(
        kinds(r#""a\tb\n\"c\\\x41""#),
        alloc::vec![TokenKind::Str("a\tb\n\"c\\A".to_string()), TokenKind::Eof]
    );
}

#[test]
fn lexical_errors_say_what_is_wrong() {
    assert_eq!(error("\"abc"), "unterminated string literal");
    assert_eq!(error("\"abc\n\""), "unterminated string literal");
    assert_eq!(error(r#""a\q""#), "unknown escape `\\q`");
    assert_eq!(
        error(r#""a\xZZ""#),
        "`\\x` needs exactly two hexadecimal digits"
    );
    assert_eq!(error("0b12"), "invalid digit `2` in a binary literal");
    assert_eq!(error("0x"), "expected digits after `0x`");
    assert_eq!(
        error("18446744073709551616"),
        "integer literal does not fit in 64 bits"
    );
    assert_eq!(
        error("18446744073709551615K"),
        "integer literal does not fit in 64 bits once its suffix is applied"
    );
    assert!(error("12qux").starts_with("unknown suffix `qux`"));
    assert!(error("0x10K").starts_with("suffix `K` is only allowed on decimal literals"));
    assert_eq!(error("@"), "unexpected character `@`");
}

#[test]
fn spans_cover_exactly_the_token() {
    let text = "  cpubus  ";
    let src = SourceFile::new("t", text);
    let toks = tokenize(&src).expect("should lex");
    assert_eq!(toks[0].span, Span::new(2, 8));
    assert_eq!(&text[2..8], "cpubus");
    // Eof is an empty span at the end of the file.
    assert_eq!(toks[1].span, Span::at(10));
}

#[test]
fn non_ascii_never_splits_a_character() {
    // The cursor must stay on character boundaries even when it gives up.
    let err = error("# héllo\nλ");
    assert_eq!(err, "unexpected character `λ`");
}

#[test]
fn a_leading_byte_order_mark_is_not_a_character_of_the_file() {
    // What a Windows editor saves. The mark is skipped and the spans still
    // count it, so a caret further down the file lands where it should.
    let text = "\u{feff}machine";
    let src = SourceFile::new("t", text);
    let toks = tokenize(&src).expect("a signature is not an error");
    assert_eq!(toks[0].kind, TokenKind::Ident(String::from("machine")));
    assert_eq!(toks[0].span, Span::new(3, 10));
    // Only at the start: in the middle of a file it is a stray invisible
    // character, and saying so is the helpful thing.
    assert_eq!(error("a \u{feff} b"), "unexpected character `\u{feff}`");
}

#[test]
fn describe_is_what_the_parser_prints() {
    assert_eq!(TokenKind::RBrace.describe(), "`}`");
    assert_eq!(TokenKind::Eof.describe(), "end of file");
    assert_eq!(TokenKind::Ident("cpu".to_string()).describe(), "`cpu`");
    assert_eq!(TokenKind::Str(String::new()).describe(), "a string literal");
}
