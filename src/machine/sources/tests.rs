use super::*;
use alloc::string::ToString;

#[test]
fn spans_from_two_files_locate_to_their_own_file() {
    let mut map = SourceMap::new();
    let a = map.add("a.machine", "param x = 1\n").expect("fits");
    let b = map.add("b.machine", "param y = 2\n").expect("fits");
    assert_eq!(map.base(a), Some(0));
    assert_eq!(map.base(b), Some(13));

    let unit_b = map.parse(b).expect("parses");
    let span = unit_b.stmts[0].span();
    assert_eq!(map.file_at(span), Some(b));
    let (src, local) = map.locate(span);
    assert_eq!(src.name(), "b.machine");
    assert_eq!(local.start, 0);
    assert_eq!(src.position(local.start), "b.machine:1:1");
}

#[test]
fn a_parse_error_in_the_second_file_names_the_second_file() {
    let mut map = SourceMap::new();
    map.add("a.machine", "param x = 1\n").expect("fits");
    let b = map.add("b.machine", "param y = ?\n").expect("fits");
    let diag = map.parse(b).expect_err("should fail");
    let rendered = map.render(&diag);
    assert!(rendered.contains("b.machine:1:11"), "{rendered}");
}

#[test]
fn an_end_of_file_span_still_belongs_to_its_own_file() {
    let mut map = SourceMap::new();
    let a = map.add("a.machine", "machine \"a\" {\n").expect("fits");
    map.add("b.machine", "param y = 2\n").expect("fits");
    let diag = map.parse(a).expect_err("unclosed brace");
    assert_eq!(map.file_at(diag.span), Some(a));
    assert!(map.render(&diag).contains("a.machine"));
}

#[test]
fn locating_an_empty_map_renders_rather_than_failing() {
    let map = SourceMap::new();
    let diag = Diagnostic::new(Span::at(7), "nothing here");
    assert!(map.render(&diag).starts_with("error: nothing here"));
}

#[test]
fn the_memory_loader_lists_what_it_has() {
    let mut loader = MemoryLoader::new().with("pci.machine", "param x = 1\n");
    assert_eq!(
        loader.load("pci.machine", "root").expect("found").text,
        "param x = 1\n"
    );
    let err = loader.load("missing", "root").expect_err("absent");
    assert_eq!(
        err,
        "no file named `missing`; the search path holds `pci.machine`"
    );
}

#[test]
fn no_includes_says_so() {
    let err = NoIncludes.load("x.machine", "root").expect_err("refused");
    assert!(err.contains("no include loader"), "{err}");
}

#[test]
fn a_closure_is_a_loader() {
    let mut loader = |path: &str, _from: &str| {
        Ok(Included {
            name: path.to_string(),
            text: String::new(),
        })
    };
    assert_eq!(loader.load("x", "y").expect("ok").name, "x");
}
