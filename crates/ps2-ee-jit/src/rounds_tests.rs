//! Waits with and without [`crate::rounds`], compared at the end of every slice.

use ps2_ee::Ee;
use ps2_ee::cop0::status;
use ps2_ee::decode::{op, special};
use ps2_ee::reg::Reg128;

use crate::EeJit;
use crate::random_tests::{Bus, i_type, map_memory, r_type};

const CODE: u32 = 0x0010_0000;
/// The word that the program waits for, then words that it may use.
const FLAG: u32 = 0x0020_0000;
const STACK: u32 = 0x0021_0000;
const SLICES: usize = 1200;

const V0: u32 = 2;
const A0: u32 = 4;
const T0: u32 = 8;
const T1: u32 = 9;
const SP: u32 = 29;
const RA: u32 = 31;

const NOP: u32 = 0;

fn jump(o: u8, to_word: usize) -> u32 {
    (u32::from(o) << 26) | ((CODE >> 2) + to_word as u32)
}

/// Calls a function until it returns something other than 0, and then counts in T0. `inside`
/// runs in the function, after it read the flag into V0.
fn wait_with_calls(inside: &[u32]) -> Vec<u32> {
    let mut words = vec![
        jump(op::JAL, 8),
        NOP,
        i_type(op::BEQ, V0, 0, (-3i32) as u32),
        NOP,
        // The wait is over.
        i_type(op::ADDIU, T0, T0, 1),
        jump(op::J, 4),
        i_type(op::SW, A0, T0, 12),
        NOP,
        // The function.
        i_type(op::ADDIU, SP, SP, (-16i32) as u32),
        i_type(op::SW, SP, RA, 0),
        i_type(op::LW, A0, V0, 0),
    ];
    words.extend(inside);
    words.extend([
        i_type(op::LW, SP, RA, 0),
        r_type(op::SPECIAL, RA, 0, 0, 0, u32::from(special::JR)),
        i_type(op::ADDIU, SP, SP, 16),
    ]);
    words
}

/// Runs `words` in slices of 1,500 to 2,699 cycles, with `event` after each, and gives the
/// cycles skipped.
fn compare(words: &[u32], event: impl Fn(&mut Bus, usize)) -> u64 {
    let mut start = Ee::new();
    map_memory(&mut start);
    start.cop0.status = status::CU0 | status::CU1;
    (start.pc, start.next_pc) = (CODE, CODE + 4);
    start.gpr[A0 as usize] = Reg128::from_u64(u64::from(FLAG));
    start.gpr[SP as usize] = Reg128::from_u64(u64::from(STACK));

    let (mut a, mut b) = (start.clone(), start);
    let (mut bus_a, mut bus_b) = (Bus::new(), Bus::new());
    bus_a.write_words(CODE, words);
    bus_b.write_words(CODE, words);
    let mut plain = EeJit::new().expect("EeJit initializes");
    plain.set_skip_rounds(false);
    let mut skipping = EeJit::new().expect("EeJit initializes");

    let mut at = 0;
    for n in 0..SLICES {
        at += 1500 + n as u64;
        let far = at + 1_000_000;
        plain.run_slice(&mut a, far, u32::MAX, u32::MAX, &mut bus_a, |_, _| at);
        skipping.run_slice(&mut b, far, u32::MAX, u32::MAX, &mut bus_b, |_, _| at);
        assert_eq!((a.at, a.pc, a.in_delay_slot), (b.at, b.pc, b.in_delay_slot), "slice {n}");
        assert_eq!(a.gpr, b.gpr, "registers after slice {n}");
        assert_eq!(a.cop0, b.cop0, "COP0 after slice {n}");
        for at in [FLAG as usize, STACK as usize - 256] {
            assert!(bus_a.ram[at..at + 256] == bus_b.ram[at..at + 256], "RAM after slice {n}");
        }
        event(&mut bus_a, n);
        event(&mut bus_b, n);
    }
    assert_eq!(plain.stats().round_cycles, 0);
    skipping.stats().round_cycles
}

fn set(bus: &mut Bus, at: u32, value: u32) {
    bus.put(at, &value.to_le_bytes());
}

#[test]
fn a_wait_with_calls_is_skipped_until_its_word_changes() {
    let skipped = compare(&wait_with_calls(&[]), |bus, n| {
        // Below the stack pointer, where an interrupt leaves what it likes.
        set(bus, STACK - 16, n as u32);
        if n == SLICES - 50 {
            set(bus, FLAG, 1);
        }
    });
    assert!(skipped > 400_000, "{skipped}");
}

#[test]
fn a_word_that_dma_writes_is_seen_after_each_write() {
    // The function copies the word at 4 to 8.
    let copy = [i_type(op::LW, A0, T1, 4), i_type(op::SW, A0, T1, 8)];
    let skipped = compare(&wait_with_calls(&copy), |bus, n| {
        if n >= SLICES / 2 && n % 20 == 0 {
            set(bus, FLAG + 4, n as u32);
        }
    });
    // More than the cycles before the first write.
    let before = (0..=SLICES / 2).map(|n| 1500 + n as u64).sum();
    assert!(skipped > before, "{skipped}, {before}");
}

#[test]
fn a_round_that_only_looks_idle_is_run() {
    // A counter in RAM that no register keeps.
    let counter =
        [i_type(op::LW, A0, T1, 4), i_type(op::ADDIU, T1, T1, 1), i_type(op::SW, A0, T1, 4), {
            i_type(op::ADDIU, 0, T1, 0)
        }];
    assert_eq!(compare(&wait_with_calls(&counter), |_, _| {}), 0);
    // `Count`, compared with 0: MFC0 t1,Count; SLTU t1,t1,zero.
    let count = [
        r_type(op::COP0, 0, T1, 9, 0, 0),
        r_type(op::SPECIAL, T1, 0, T1, 0, u32::from(special::SLTU)),
    ];
    assert_eq!(compare(&wait_with_calls(&count), |_, _| {}), 0);
    // T0_COUNT of the timers, which reads as 0 here.
    let timer = [i_type(op::LUI, 0, T1, 0xB000), i_type(op::LW, T1, T1, 0)];
    assert_eq!(compare(&wait_with_calls(&timer), |_, _| {}), 0);
    // The scratchpad, which DMA may write.
    let scratchpad = [i_type(op::LUI, 0, T1, 0x7000), i_type(op::LW, T1, T1, 0)];
    assert_eq!(compare(&wait_with_calls(&scratchpad), |_, _| {}), 0);
}
