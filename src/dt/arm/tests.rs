use super::*;

#[test]
fn an_interrupt_specifier_carries_the_bases_the_binding_subtracts() {
    // Architectural id 33 is SPI 1, and 27 is PPI 11. A generator that
    // wrote the architectural id would give a driver the wrong line.
    assert_eq!(IntSpec::spi(1).cells(), [0, 1, IntSpec::LEVEL_HIGH]);
    assert_eq!(
        IntSpec::ppi(11).cells(),
        [1, 11, IntSpec::PPI_CPU_MASK | IntSpec::LEVEL_LOW]
    );
}
