//! The EE's blocks in a memory that is too small for them ([`ps2_code_parts`]).

use ps2_ee::Ee;
use ps2_ee::cop0::status;
use ps2_ee::decode::op;
use ps2_ee::reg::Reg128;
use ps2_types::bus::EeBus;

use crate::EeJit;
use crate::random_tests::{Bus, i_type, map_memory};

const CODE: u32 = 0x0010_0000;
const DATA: u32 = 0x0020_0000;
const T0: u32 = 8;
const T1: u32 = 9;
const A0: u32 = 4;
const BLOCKS: u32 = 1200;

/// A loop through more blocks than fit, some of which change while it runs.
#[test]
fn a_full_memory_loses_one_part_at_a_time() {
    let mut words = Vec::new();
    for n in 0..BLOCKS {
        let to = if n + 1 == BLOCKS { 0u32.wrapping_sub(words.len() as u32 + 4) } else { 1 };
        words.extend([
            i_type(op::LW, A0, T1, (n * 4) & 0xFFC),
            i_type(op::ADDIU, T0, T0, n),
            i_type(op::SW, A0, T0, (n * 4) & 0xFFC),
            i_type(op::BEQ, 0, 0, to),
            i_type(op::ADDIU, T1, T0, 1),
        ]);
    }
    let (mut bus_a, mut bus_b) = (Bus::new(), Bus::new());
    bus_a.write_words(CODE, &words);
    bus_b.write_words(CODE, &words);
    let mut a = Ee::new();
    map_memory(&mut a);
    a.cop0.status = status::CU0 | status::CU1;
    (a.pc, a.next_pc) = (CODE, CODE + 4);
    a.gpr[A0 as usize] = Reg128::from_u64(u64::from(DATA));
    let mut b = a.clone();

    const PART: usize = 64 * 1024;
    let mut jit = EeJit::with_code_parts(4, PART).expect("EeJit initializes");
    let (mut before, mut most) = (jit.stats(), 0);
    for n in 1..4000u32 {
        let at = u64::from(n) * 23;
        a.run_slice(at, u32::MAX, u32::MAX, &mut bus_a, |_, _| at);
        jit.run_slice(&mut b, at, u32::MAX, u32::MAX, &mut bus_b, |_, _| at);
        assert_eq!((a.at, a.pc, a.gpr), (b.at, b.pc, b.gpr), "slice {n}");
        if n % 64 == 0 {
            let block = n.wrapping_mul(0x9E37_79B1) % BLOCKS;
            let word = i_type(op::ADDIU, T0, T0, n).to_le_bytes();
            bus_a.put(CODE + block * 20 + 4, &word);
            bus_b.put(CODE + block * 20 + 4, &word);
        }
        let now = jit.stats();
        assert!(now.parts_dropped - before.parts_dropped <= 1, "slice {n}");
        most = most.max(now.blocks_dropped - before.blocks_dropped);
        before = now;
    }
    assert_eq!(before.full_flushes, 0);
    assert!(before.parts_dropped > 20, "{}", before.parts_dropped);
    // A part holds fewer blocks than this, and more than a few.
    assert!((10..PART as u64 / 200).contains(&most), "{most}");
    let data = DATA as usize..DATA as usize + 0x1000;
    assert!(bus_a.fast_ram().unwrap()[data.clone()] == bus_b.fast_ram().unwrap()[data]);
}
