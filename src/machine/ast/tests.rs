use super::*;
use crate::machine::lexer::{NumUnit, Radix};

fn num(value: u64) -> Expr {
    Expr::Num(Spanned::new(
        NumLit {
            value,
            digits: value,
            radix: Radix::Dec,
            unit: NumUnit::None,
        },
        Span::at(0),
    ))
}

#[test]
fn literal_expressions_evaluate_exactly() {
    let e = Expr::Binary {
        op: BinOp::Div,
        lhs: alloc::boxed::Box::new(num(236_250_000)),
        rhs: alloc::boxed::Box::new(num(11)),
        span: Span::at(0),
    };
    let r = e.eval_rational().expect("literal");
    assert_eq!(r.numerator(), 236_250_000);
    assert_eq!(r.denominator(), 11);
}

#[test]
fn evaluation_refuses_names_and_zero_divisors() {
    let name = Expr::Path(Path {
        segments: alloc::vec![Name {
            parts: alloc::vec![NamePart::Literal("master".to_string())],
            span: Span::at(0),
        }],
        span: Span::at(0),
    });
    assert!(name.eval_rational().is_err());

    let div0 = Expr::Binary {
        op: BinOp::Div,
        lhs: alloc::boxed::Box::new(num(1)),
        rhs: alloc::boxed::Box::new(num(0)),
        span: Span::at(0),
    };
    assert_eq!(
        div0.eval_rational().expect_err("zero").message,
        "division by zero"
    );
}

#[test]
fn quoting_is_reversible_looking() {
    assert_eq!(quote("a\"b\\c\n\t\r\u{1}"), "\"a\\\"b\\\\c\\n\\t\\r\\x01\"");
}

#[test]
fn frequency_units_scale() {
    assert_eq!(FreqUnit::from_spelling("MHz"), Some(FreqUnit::MHz));
    assert_eq!(FreqUnit::from_spelling("kHz"), Some(FreqUnit::KHz));
    assert_eq!(FreqUnit::from_spelling("KHz"), Some(FreqUnit::KHz));
    assert_eq!(FreqUnit::from_spelling("hz"), None);
    let osc = OscDecl {
        name: Name {
            parts: alloc::vec![NamePart::Literal("x".to_string())],
            span: Span::at(0),
        },
        freq: num(21),
        unit: Spanned::new(FreqUnit::MHz, Span::at(0)),
        span: Span::at(0),
    };
    assert_eq!(
        osc.frequency_hz().expect("literal").to_integer(),
        Some(21_000_000)
    );
}
