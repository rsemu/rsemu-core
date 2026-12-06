use super::*;
use alloc::string::ToString;

#[test]
fn fractions_are_reduced_and_signs_normalised() {
    let r = Rational::new(4, -8).expect("valid");
    assert_eq!(r.numerator(), -1);
    assert_eq!(r.denominator(), 2);
    assert_eq!(r.to_string(), "-1/2");
    assert_eq!(Rational::new(6, 3).expect("valid").to_string(), "2");
}

#[test]
fn the_nes_master_clock_stays_exact() {
    let f = Rational::new(236_250_000, 11).expect("valid");
    assert_eq!(f.numerator(), 236_250_000);
    assert_eq!(f.denominator(), 11);
    assert!(!f.is_integer());
    // master / 12 is the 6502 clock; master / 4 is the PPU dot clock, and
    // the ratio between them must come out as exactly 3.
    let cpu = f.checked_div(Rational::from_int(12)).expect("valid");
    let ppu = f.checked_div(Rational::from_int(4)).expect("valid");
    assert_eq!(ppu.checked_div(cpu).expect("valid").to_integer(), Some(3));
}

#[test]
fn arithmetic_is_checked_not_wrapping() {
    let big = Rational::new(i128::MAX, 1).expect("valid");
    assert_eq!(big.checked_add(big), None);
    assert_eq!(big.checked_mul(big), None);
    assert_eq!(Rational::from_int(1).checked_div(Rational::ZERO), None);
    assert_eq!(Rational::new(1, 0), None);
    assert_eq!(Rational::new(i128::MIN, 1), None);
}

#[test]
fn addition_and_subtraction_agree() {
    let a = Rational::new(1, 3).expect("valid");
    let b = Rational::new(1, 6).expect("valid");
    assert_eq!(a.checked_add(b), Rational::new(1, 2));
    assert_eq!(a.checked_sub(b), Rational::new(1, 6));
    assert_eq!(a.checked_neg(), Rational::new(-1, 3));
}

#[test]
fn gcd_handles_zero() {
    assert_eq!(gcd(0, 0), 0);
    assert_eq!(gcd(0, 5), 5);
    assert_eq!(gcd(12, 18), 6);
    assert_eq!(Rational::new(0, 5).expect("valid"), Rational::ZERO);
}
