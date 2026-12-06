use super::*;

#[test]
fn spans_join_and_measure() {
    let a = Span::new(3, 7);
    let b = Span::new(10, 12);
    assert_eq!(a.len(), 4);
    assert!(!a.is_empty());
    assert!(Span::at(5).is_empty());
    assert_eq!(a.join(b), Span::new(3, 12));
    assert_eq!(b.join(a), Span::new(3, 12));
    // A reversed range collapses instead of underflowing len().
    assert_eq!(Span::new(9, 4).len(), 0);
}

#[test]
fn locations_are_one_based() {
    let src = SourceFile::new("m.machine", "abc\ndef\n");
    assert_eq!(src.location(0), Location { line: 1, col: 1 });
    assert_eq!(src.location(2), Location { line: 1, col: 3 });
    assert_eq!(src.location(4), Location { line: 2, col: 1 });
    assert_eq!(src.position(5), "m.machine:2:2");
}

#[test]
fn columns_count_characters_not_bytes() {
    // Two-byte characters in a comment must not shift the caret.
    let src = SourceFile::new("m", "# é é\nx");
    assert_eq!(src.location(7), Location { line: 1, col: 6 });
}

#[test]
fn out_of_range_offsets_clamp() {
    let src = SourceFile::new("m", "ab");
    assert_eq!(src.location(999), Location { line: 1, col: 3 });
    // Mid-character offsets round down to the character start.
    let src = SourceFile::new("m", "é");
    assert_eq!(src.location(1), Location { line: 1, col: 1 });
    assert_eq!(src.line_text(9), "");
    assert_eq!(src.line_text(0), "");
}

#[test]
fn line_text_drops_terminators() {
    let src = SourceFile::new("m", "one\r\ntwo\n");
    assert_eq!(src.line_text(1), "one");
    assert_eq!(src.line_text(2), "two");
    assert_eq!(src.line_text(3), "");
}
