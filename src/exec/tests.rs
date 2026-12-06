use super::*;

#[test]
fn a_mask_holds_the_reasons_put_in_it() {
    let mask = ExitMask::NONE
        .with(ExitReason::SYSCALL)
        .with(ExitReason::BREAKPOINT);
    assert!(mask.contains(ExitReason::SYSCALL));
    assert!(mask.contains(ExitReason::BREAKPOINT));
    assert!(!mask.contains(ExitReason::FAULT));
    assert!(!mask.is_empty());

    let mask = mask.without(ExitReason::SYSCALL);
    assert!(!mask.contains(ExitReason::SYSCALL));
    assert!(mask.contains(ExitReason::BREAKPOINT));
}

#[test]
fn the_user_mask_is_syscalls_and_faults() {
    assert!(ExitMask::USER.contains(ExitReason::SYSCALL));
    assert!(ExitMask::USER.contains(ExitReason::FAULT));
    assert!(!ExitMask::USER.contains(ExitReason::BREAKPOINT));
}

#[test]
fn an_empty_mask_is_the_default() {
    assert_eq!(ExitMask::default(), ExitMask::NONE);
    assert!(ExitMask::default().is_empty());
    assert!(!ExitMask::NONE.contains(ExitReason::SYSCALL));
}

#[test]
fn reason_zero_is_never_a_mask_bit() {
    // Bit 0 must stay clear, or a zeroed mask would claim to contain
    // `NONE` and every `contains` would need a guard.
    assert!(!ExitReason::NONE.is_maskable());
    assert_eq!(ExitMask::NONE.with(ExitReason::NONE), ExitMask::NONE);
    assert!(!ExitMask::from_bits(u32::MAX).contains(ExitReason::NONE));
}

#[test]
fn an_unknown_reason_survives_a_mask_round_trip() {
    // Bits this build does not understand are preserved rather than
    // dropped: an open enumeration whose mask silently forgets is not
    // open.
    let bits = ExitMask::USER.bits() | (1 << 20);
    assert_eq!(ExitMask::from_bits(bits).bits(), bits);
    assert!(ExitMask::from_bits(bits).contains(ExitReason(20)));
}

#[test]
fn reasons_above_the_mask_width_are_not_maskable() {
    assert!(!ExitReason(32).is_maskable());
    assert!(!ExitReason(u16::MAX).is_maskable());
    assert_eq!(ExitMask::NONE.with(ExitReason(40)), ExitMask::NONE);
}

#[test]
fn a_reason_names_itself_or_admits_it_cannot() {
    assert_eq!(ExitReason::SYSCALL.name(), Some("syscall"));
    assert_eq!(ExitReason(999).name(), None);
    assert_eq!(alloc::format!("{}", ExitReason::FAULT), "fault");
    assert_eq!(alloc::format!("{}", ExitReason(999)), "exit reason #999");
}

#[test]
fn an_exit_carries_its_detail_address_and_access() {
    let exit = Exit::new(ExitReason::FAULT, 0x1000, 4)
        .with_detail(13)
        .with_access(0xdead_beef, Access::Write);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.pc, 0x1000);
    assert_eq!(exit.len, 4);
    assert_eq!(exit.detail, 13);
    assert_eq!(exit.address, 0xdead_beef);
    assert!(exit.access.is_write());
    assert!(!Access::Read.is_write());
    assert_eq!(Access::default(), Access::None);
}

#[test]
fn only_a_syscall_resumes_past_its_instruction() {
    assert_eq!(
        Exit::new(ExitReason::SYSCALL, 0x1000, 4).resume_pc(),
        0x1004
    );
    assert_eq!(Exit::new(ExitReason::FAULT, 0x1000, 4).resume_pc(), 0x1000);
    assert_eq!(
        Exit::new(ExitReason::BREAKPOINT, 0x1000, 2).resume_pc(),
        0x1000
    );
}

#[test]
fn a_completed_run_has_no_exit() {
    let run = Run::completed(Consumed::new(7));
    assert_eq!(run.consumed.ticks, 7);
    assert!(run.exit.is_none());

    let run = Run::exited(Consumed::new(3), Exit::new(ExitReason::SYSCALL, 0x20, 4));
    assert_eq!(run.consumed.ticks, 3);
    assert_eq!(run.exit.unwrap().reason, ExitReason::SYSCALL);
}
