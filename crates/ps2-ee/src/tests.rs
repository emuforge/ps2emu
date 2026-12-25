//! Sourced instruction, COP0, TLB, cache, COP1 and savestate tests for `ps2-ee`.
//!
//! Each test names the property that must hold and cites the public document
//! (MIPS IV Instruction Set Rev 3.2, MIPS R4000 Microprocessor User's Manual,
//! or ps2tek at commit `1c9166066c3ab9ad089a4d12088acaa9476df4b6`) that fixes
//! its expected behaviour.

use forge_state::StateIo;
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device, EeBus};
use ps2_types::map::SCRATCHPAD_LEN;
use ps2_types::sched::{Deadline, Timed, lazy_matches_stepped};

use crate::cop0::{self, Cop0Timer, ExcCode, TLB_ENTRIES, cause, config, pccr, status};
use crate::cop1;
use crate::reg::Reg128;
use crate::{Ee, RESET_VECTOR, kseg_physical};

/// Minimal flat RAM + scratchpad mock implementing [`EeBus`] for processor tests.
struct TestBus {
    ram: Vec<u8>,
    scratchpad: Vec<u8>,
    read_cost: Cost,
    write_cost: Cost,
    bus_reads: u32,
    bus_writes: u32,
}

impl TestBus {
    fn new(ram_len: usize) -> Self {
        Self {
            ram: vec![0; ram_len],
            scratchpad: vec![0; SCRATCHPAD_LEN as usize],
            read_cost: 0,
            write_cost: 0,
            bus_reads: 0,
            bus_writes: 0,
        }
    }

    fn write_code(&mut self, phys: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let at = (phys as usize) + i * 4;
            self.ram[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn peek32(&self, phys: u32) -> u32 {
        let at = phys as usize;
        u32::from_le_bytes([self.ram[at], self.ram[at + 1], self.ram[at + 2], self.ram[at + 3]])
    }
}

impl Device for TestBus {
    fn read8(&mut self, offset: u32, _now: Cycle) -> (u8, Cost) {
        self.bus_reads += 1;
        let idx = offset as usize;
        (self.ram.get(idx).copied().unwrap_or(0), self.read_cost)
    }

    fn read16(&mut self, offset: u32, _now: Cycle) -> (u16, Cost) {
        self.bus_reads += 1;
        let idx = offset as usize;
        let val = self.ram.get(idx..idx + 2).map_or(0, |s| u16::from_le_bytes([s[0], s[1]]));
        (val, self.read_cost)
    }

    fn read32(&mut self, offset: u32, _now: Cycle) -> (u32, Cost) {
        self.bus_reads += 1;
        let idx = offset as usize;
        let val =
            self.ram.get(idx..idx + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        (val, self.read_cost)
    }

    fn read64(&mut self, offset: u32, _now: Cycle) -> (u64, Cost) {
        self.bus_reads += 1;
        let idx = offset as usize;
        let val = self.ram.get(idx..idx + 8).map_or(0, |s| {
            let mut b = [0u8; 8];
            b.copy_from_slice(s);
            u64::from_le_bytes(b)
        });
        (val, self.read_cost)
    }

    fn read128(&mut self, offset: u32, _now: Cycle) -> (u128, Cost) {
        self.bus_reads += 1;
        let idx = offset as usize;
        let val = self.ram.get(idx..idx + 16).map_or(0, |s| {
            let mut b = [0u8; 16];
            b.copy_from_slice(s);
            u128::from_le_bytes(b)
        });
        (val, self.read_cost)
    }

    fn write8(&mut self, offset: u32, value: u8, _now: Cycle) -> Cost {
        self.bus_writes += 1;
        let idx = offset as usize;
        if let Some(slot) = self.ram.get_mut(idx) {
            *slot = value;
        }
        self.write_cost
    }

    fn write16(&mut self, offset: u32, value: u16, _now: Cycle) -> Cost {
        self.bus_writes += 1;
        let idx = offset as usize;
        if let Some(slot) = self.ram.get_mut(idx..idx + 2) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        self.write_cost
    }

    fn write32(&mut self, offset: u32, value: u32, _now: Cycle) -> Cost {
        self.bus_writes += 1;
        let idx = offset as usize;
        if let Some(slot) = self.ram.get_mut(idx..idx + 4) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        self.write_cost
    }

    fn write64(&mut self, offset: u32, value: u64, _now: Cycle) -> Cost {
        self.bus_writes += 1;
        let idx = offset as usize;
        if let Some(slot) = self.ram.get_mut(idx..idx + 8) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        self.write_cost
    }

    fn write128(&mut self, offset: u32, value: u128, _now: Cycle) -> Cost {
        self.bus_writes += 1;
        let idx = offset as usize;
        if let Some(slot) = self.ram.get_mut(idx..idx + 16) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        self.write_cost
    }
}

impl EeBus for TestBus {
    fn scratchpad(&mut self, _now: Cycle) -> &mut [u8] {
        &mut self.scratchpad
    }
}

/// Encodes an R-type instruction: `(op, rs, rt, rd, sa, funct)`.
const fn r_type(op: u8, rs: u8, rt: u8, rd: u8, sa: u8, funct: u8) -> u32 {
    ((op as u32) << 26)
        | ((rs as u32 & 0x1F) << 21)
        | ((rt as u32 & 0x1F) << 16)
        | ((rd as u32 & 0x1F) << 11)
        | ((sa as u32 & 0x1F) << 6)
        | (funct as u32 & 0x3F)
}

/// Encodes an I-type instruction: `(op, rs, rt, imm)`.
const fn i_type(op: u8, rs: u8, rt: u8, imm: u16) -> u32 {
    ((op as u32) << 26) | ((rs as u32 & 0x1F) << 21) | ((rt as u32 & 0x1F) << 16) | (imm as u32)
}

/// Encodes a J-type instruction: `(op, target)`.
const fn j_type(op: u8, target: u32) -> u32 {
    ((op as u32) << 26) | (target & 0x03FF_FFFF)
}

/// Creates an EE positioned at uncached kernel RAM `0xA000_0000` with `BEV = 0`
/// and `ERL = 0` (kernel mode, normal vectors) for clean instruction tests.
fn ee_in_kseg1() -> Ee {
    let mut ee = Ee::new();
    ee.pc = 0xA000_0000;
    ee.next_pc = 0xA000_0004;
    ee.cop0.status = status::CU0 | status::CU1;
    ee
}

#[test]
fn the_saved_layout_of_the_ee_is_pinned() {
    let mut io = StateIo::probe();
    Ee::default().state_section(&mut io);

    let gpr = "8,".repeat(64);
    let tlb_entry = "2,4,1,1,1,4,1,1,1,4,1,1,1,";
    let cop0 = format!(
        "{}8,4,4,1,{}1,{}",
        "4,".repeat(8),
        "4,".repeat(14),
        tlb_entry.repeat(TLB_ENTRIES),
    );
    let cop1 = "4,".repeat(35);
    let caches =
        format!("{}seq(1,){}seq(1,)", "4,1,1,".repeat(128 * 2), "4,1,1,1,1,".repeat(64 * 2),);
    let expected = format!("EE  v1{{8,4,4,1,{gpr}8,8,8,8,4,{cop0}{cop1}{caches}}}");
    assert_eq!(io.shape(), expected);
}

#[test]
fn saving_and_loading_ee_state_round_trips_every_field() {
    let mut src = ee_in_kseg1();
    src.at = 12_345;
    src.gpr[1].set_u128(0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210);
    src.hi = 0x1111_2222_3333_4444;
    src.lo = 0x5555_6666_7777_8888;
    src.hi1 = 0xAAAA_BBBB_CCCC_DDDD;
    src.lo1 = 0xEEEE_FFFF_0000_1111;
    src.sa = 12;
    src.cop0.epc = 0x8000_1234;
    src.cop0.perf = pccr::CTE | pccr::K0 | (pccr::EVENT_PROCESSOR_CYCLES << pccr::EVENT0_SHIFT);
    src.cop0.pcr0 = 0x1122_3344;
    src.cop0.pcr1 = 0x5566_7788;
    src.cop0.timer.count = 99;
    src.cop0.timer.compare = 500;
    src.cop1.fpr[5] = 0x3F80_0000;
    src.cop1.acc = 0x4000_0000;
    src.cop1.fcr31 = cop1::FCR31_RESET | cop1::FCR31_COND | cop1::FCR31_SO;
    src.caches.dcache_data[0] = 0xAB;

    let mut save = StateIo::save();
    src.state_section(&mut save);
    assert_eq!(save.failed(), None);

    let mut dst = Ee::new();
    let mut load = StateIo::load(save.into_bytes());
    dst.state_section(&mut load);
    assert_eq!(load.failed(), None);
    assert_eq!(dst, src);
}

#[test]
fn the_reset_vector_is_in_the_bios_rom() {
    assert_eq!(kseg_physical(RESET_VECTOR), 0x1FC0_0000);
}

#[test]
fn the_cop0_timer_caught_up_lazily_matches_one_run_step_by_step() {
    let timer = Cop0Timer { at: 0, count: 0, compare: 1_000, pending: false };
    assert!(lazy_matches_stepped(&timer, 0, 2_500));

    // Also across 32-bit Count wraparound.
    let wrap = Cop0Timer { at: 0, count: u32::MAX - 200, compare: 150, pending: false };
    assert!(lazy_matches_stepped(&wrap, 0, 1_000));
}

#[test]
fn cop0_timer_raises_ip7_at_compare_and_clears_on_compare_write() {
    let mut timer = Cop0Timer { at: 0, count: 0, compare: 10, pending: false };
    assert_eq!(timer.next_event(), 10);
    timer.catch_up(9);
    assert!(!timer.pending);
    timer.catch_up(10);
    assert!(timer.pending);
    timer.write_compare(25);
    assert!(!timer.pending);
    assert_eq!(timer.next_event(), 25);
}

#[test]
fn mips_iii_and_iv_alu_overflow_and_shift_instructions_match_the_manual() {
    // Source: MIPS IV Instruction Set Rev 3.2 (ADDI, ADDIU, ADD, SUB, DADDI,
    // DADDU, DSUBU, LUI, ORI, SLT, SLTIU, SLL, SRL, SRA, DSLL32, DSRA32, MOVZ, MOVN).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    let program = [
        i_type(0x09, 0, 1, 0xFFFF), // ADDIU r1, r0, -1 => 0xFFFF_FFFF_FFFF_FFFF
        i_type(0x0F, 0, 2, 0x7FFF), // LUI r2, 0x7FFF => 0x7FFF_0000
        i_type(0x0D, 2, 2, 0xFFFF), // ORI r2, r2, 0xFFFF => 0x7FFF_FFFF (i32::MAX)
        r_type(0x00, 0, 2, 3, 1, 0x00), // SLL r3, r2, 1 => 0xFFFF_FFFF_FFFF_FFFE
        r_type(0x00, 0, 3, 4, 1, 0x02), // SRL r4, r3, 1 => 0x7FFF_FFFF
        r_type(0x00, 0, 3, 5, 1, 0x03), // SRA r5, r3, 1 => 0xFFFF_FFFF_FFFF_FFFF
        r_type(0x00, 0, 2, 6, 4, 0x3C), // DSLL32 r6, r2, 4 => 0x7FFF_FFFF << 36
        r_type(0x00, 0, 6, 7, 4, 0x3F), // DSRA32 r7, r6, 4 => signed shift back
        r_type(0x00, 2, 0, 8, 0, 0x0A), // MOVZ r8, r2, r0 => copies r2 (r0 == 0)
        r_type(0x00, 1, 2, 9, 0, 0x0B), // MOVN r9, r1, r2 => copies r1 (r2 != 0)
        i_type(0x09, 0, 0, 0x1234), // ADDIU r0, r0, 0x1234 => ignored ($zero)
        i_type(0x08, 2, 10, 1),     // ADDI r10, r2, 1 => signed overflow trap!
    ];
    bus.write_code(0, &program);

    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[1].lo, u64::MAX);
    assert_eq!(ee.gpr[2].lo, 0x7FFF_FFFF);
    assert_eq!(ee.gpr[3].lo, 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(ee.gpr[4].lo, 0x7FFF_FFFF);
    assert_eq!(ee.gpr[5].lo, u64::MAX);
    assert_eq!(ee.gpr[6].lo, 0x7FFF_FFFFu64 << 36);
    assert_eq!(ee.gpr[7].lo, ((0x7FFF_FFFFu64 << 36) as i64 >> 36) as u64);
    assert_eq!(ee.gpr[8].lo, 0x7FFF_FFFF);
    assert_eq!(ee.gpr[9].lo, u64::MAX);
    assert_eq!(ee.gpr[0].lo, 0);
    // Overflow must NOT modify destination r10 and must jump to general vector 80000180h.
    assert_eq!(ee.gpr[10].lo, 0);
    assert_eq!(ee.pc, 0x8000_0180);
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::Overflow as u32
    );
    assert_eq!(ee.cop0.epc, 0xA000_002C);
    assert_ne!(ee.cop0.status & status::EXL, 0);
}

#[test]
fn mips_branches_delay_slots_and_branch_likely_match_the_manual() {
    // Source: MIPS IV Instruction Set Rev 3.2 (BEQ, BEQL, BLTZALL, JALR).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    let program = [
        // 0x00: BEQL r0, r1, +2 (not taken: r0 != r1 after we set r1=1 -> nullifies delay slot)
        i_type(0x09, 0, 1, 1),  // 0x00: r1 = 1
        i_type(0x14, 0, 1, 2),  // 0x04: BEQL r0, r1, +2 (not taken)
        i_type(0x09, 0, 2, 99), // 0x08: delay slot (MUST BE NULLIFIED)
        // 0x0C: BLTZALL r1, +2 (r1 = 1 >= 0 -> not taken, nullifies delay slot, still sets r31)
        i_type(0x01, 1, 0x12, 2), // 0x0C: BLTZALL r1, +2
        i_type(0x09, 0, 3, 77),   // 0x10: delay slot (MUST BE NULLIFIED)
        // 0x14: BEQ r0, r0, +1 (taken: executes delay slot at 0x18, then jumps to 0x1C)
        i_type(0x04, 0, 0, 1),  // 0x14: BEQ r0, r0, +1
        i_type(0x09, 0, 4, 42), // 0x18: delay slot (MUST EXECUTE)
        i_type(0x09, 0, 5, 55), // 0x1C: branch target
    ];
    bus.write_code(0, &program);

    for _ in 0..6 {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[1].lo, 1);
    assert_eq!(ee.gpr[2].lo, 0, "BEQL not-taken must nullify its delay slot");
    assert_eq!(ee.gpr[3].lo, 0, "BLTZALL not-taken must nullify its delay slot");
    assert_eq!(ee.gpr[31].lo as u32, 0xA000_0014, "BLTZALL always writes PC+8 to r31");
    assert_eq!(ee.gpr[4].lo, 42, "BEQ taken must execute its delay slot");
    assert_eq!(ee.gpr[5].lo, 55, "BEQ taken must land at target");
}

#[test]
fn mips_unaligned_word_and_doubleword_loads_and_stores_match_little_endian_manual() {
    // Source: MIPS IV Instruction Set Rev 3.2 (SWL, SWR, LWL, LWR, SDL, SDR, LDL, LDR).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);
    let base = 0xA000_0200u32;
    ee.gpr[1].set_lo_u64(u64::from(base));
    ee.gpr[2].set_lo_u64(0x1122_3344_8877_6655);

    // Store 32-bit 0x8877_6655 unaligned at base+1 using SWL(base+4) + SWR(base+1),
    // then read back into r3 using LWL(base+4) + LWR(base+1).
    // Store 64-bit 0x1122_3344_8877_6655 unaligned at base+19 using SDL(base+26) + SDR(base+19),
    // then read back into r4 using LDL(base+26) + LDR(base+19).
    let program = [
        i_type(0x2A, 1, 2, 4),  // SWL r2, 4(r1)
        i_type(0x2E, 1, 2, 1),  // SWR r2, 1(r1)
        i_type(0x22, 1, 3, 4),  // LWL r3, 4(r1)
        i_type(0x26, 1, 3, 1),  // LWR r3, 1(r1)
        i_type(0x2C, 1, 2, 26), // SDL r2, 26(r1)
        i_type(0x2D, 1, 2, 19), // SDR r2, 19(r1)
        i_type(0x1A, 1, 4, 26), // LDL r4, 26(r1)
        i_type(0x1B, 1, 4, 19), // LDR r4, 19(r1)
        // Misaligned LW at base+1 raises AddressErrorLoad
        i_type(0x23, 1, 5, 1), // LW r5, 1(r1)
    ];
    bus.write_code(0, &program);

    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    // LWL/LWR sign-extends bit 31 (0x8877_6655 is negative as i32).
    assert_eq!(ee.gpr[3].lo, 0xFFFF_FFFF_8877_6655);
    assert_eq!(ee.gpr[4].lo, 0x1122_3344_8877_6655);
    assert_eq!(ee.cop0.bad_vaddr, base + 1);
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::AddressErrorLoad as u32
    );
}

#[test]
fn multiply_divide_and_secondary_hi1_lo1_instructions_match_the_manual() {
    // Source: MIPS IV Instruction Set Rev 3.2 (MULT, DIV, MFHI, MFLO);
    // ps2tek ("EE Registers", "EE Instruction Decoding": MULT1, DIV1, MFHI1, MFLO1, MFSA, MTSA).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);
    ee.gpr[1].set_lo_i32(-100);
    ee.gpr[2].set_lo_i32(7);

    let program = [
        r_type(0x00, 1, 2, 0, 0, 0x1A), // DIV r1, r2 (-100 / 7 = -14 rem -2)
        r_type(0x00, 0, 0, 3, 0, 0x12), // MFLO r3
        r_type(0x00, 0, 0, 4, 0, 0x10), // MFHI r4
        r_type(0x1C, 1, 2, 0, 0, 0x18), // MULT1 r1, r2 (-700)
        r_type(0x1C, 0, 0, 5, 0, 0x12), // MFLO1 r5
        r_type(0x1C, 0, 0, 6, 0, 0x10), // MFHI1 r6
        r_type(0x00, 2, 0, 0, 0, 0x29), // MTSA r2 (sa = 7)
        r_type(0x00, 0, 0, 7, 0, 0x28), // MFSA r7
    ];
    bus.write_code(0, &program);

    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[3].lo_i64(), -14);
    assert_eq!(ee.gpr[4].lo_i64(), -2);
    assert_eq!(ee.gpr[5].lo_i64(), -700);
    assert_eq!(ee.gpr[6].lo_i64(), -1);
    assert_eq!(ee.gpr[7].lo, 7);
}

#[test]
fn cop0_interrupts_ei_di_and_eret_match_ps2tek_and_mips_r4000() {
    // Source: ps2tek ("EE COP0 Exception Handling"); MIPS R4000 Manual Ch. 5 & Appendix A.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);
    ee.cop0.status = status::CU0 | status::IE | status::IM_INT0;

    let program = [
        r_type(0x10, 0x10, 0, 0, 0, 0x38), // 0x00: EI (sets EIE)
        i_type(0x09, 0, 1, 1),             // 0x04: ADDIU r1, r0, 1 (interrupted before running!)
    ];
    bus.write_code(0, &program);
    // Interrupt handler at 0x8000_0200 (physical 0x200): DI then ERET.
    bus.write_code(
        0x200,
        &[
            r_type(0x10, 0x10, 0, 0, 0, 0x39), // DI
            r_type(0x10, 0x10, 0, 0, 0, 0x18), // ERET
        ],
    );

    ee.cop0.set_int0(true);
    // Before EI, EIE is 0 so interrupt does not fire yet; EI executes.
    ee.step(&mut bus);
    assert_ne!(ee.cop0.status & status::EIE, 0);
    assert_eq!(ee.pc, 0xA000_0004);

    // Now IE && EIE && !EXL && !ERL && INT0 -> jumps to 0x8000_0200!
    ee.step(&mut bus);
    assert_eq!(ee.pc, 0x8000_0200);
    assert_eq!(ee.cop0.epc, 0xA000_0004);
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::Interrupt as u32
    );
    assert_eq!(ee.gpr[1].lo, 0);

    // Handler executes DI and ERET -> returns to 0xA000_0004 with EXL cleared.
    ee.step(&mut bus); // DI
    ee.step(&mut bus); // ERET
    assert_eq!(ee.pc, 0xA000_0004);
    assert_eq!(ee.cop0.status & status::EXL, 0);
    assert_eq!(ee.cop0.status & status::EIE, 0);

    // Resumed instruction now executes.
    ee.step(&mut bus);
    assert_eq!(ee.gpr[1].lo, 1);
}

#[test]
fn cop0_tlb_maps_memory_enforces_dirty_and_routes_scratchpad_via_eebus() {
    // Source: ps2tek ("EE COP0 Memory Management"); MIPS R4000 Manual Ch. 4 & Appendix A.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x10000);

    // Map 4 KB even page VA 0x0001_0000 -> PA 0x0000_2000 (uncached, valid, dirty, global)
    // and odd page VA 0x0001_1000 -> PA 0x0000_3000 (uncached, valid, NOT dirty, global).
    ee.cop0.write_reg(cop0::reg::INDEX, 0);
    ee.cop0.write_reg(cop0::reg::PAGE_MASK, 0); // 4 KB
    ee.cop0.write_reg(cop0::reg::ENTRY_HI, 0x0001_0000);
    // PFN0 = 0x2, C0 = 2 (uncached), D0 = 1, V0 = 1, G = 1
    ee.cop0.write_reg(cop0::reg::ENTRY_LO0, (2 << 6) | (2 << 3) | (1 << 2) | (1 << 1) | 1);
    // PFN1 = 0x3, C1 = 2 (uncached), D1 = 0, V1 = 1, G = 1
    ee.cop0.write_reg(cop0::reg::ENTRY_LO1, (3 << 6) | (2 << 3) | (1 << 1) | 1);
    ee.cop0.tlbwi();

    // Map 16 KB scratchpad VA 0x7000_0000 with S = 1 (EntryLo0 bit 31).
    ee.cop0.write_reg(cop0::reg::INDEX, 1);
    ee.cop0.write_reg(cop0::reg::PAGE_MASK, 0x003 << 13); // 16 KB
    ee.cop0.write_reg(cop0::reg::ENTRY_HI, 0x7000_0000);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO0, (1 << 31) | (2 << 3) | (1 << 2) | (1 << 1) | 1);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO1, 1);
    ee.cop0.tlbwi();

    // Probe finds entry 0.
    ee.cop0.write_reg(cop0::reg::ENTRY_HI, 0x0001_0000);
    ee.cop0.tlbp();
    assert_eq!(ee.cop0.index, 0);

    // Write to even page (PA 0x2000), write to scratchpad (0x7000_0010), then
    // write to non-dirty odd page (0x0001_1000) which must raise TLB Modified.
    ee.gpr[1].set_lo_u64(0x0001_0000);
    ee.gpr[2].set_lo_u64(0x7000_0010);
    ee.gpr[3].set_lo_u64(0x0001_1000);
    ee.gpr[4].set_lo_u64(0xDEAD_BEEF);
    ee.gpr[5].set_lo_u64(0xCAFE_BABE);

    let program = [
        i_type(0x2B, 1, 4, 0), // SW r4, 0(r1) -> PA 0x2000
        i_type(0x2B, 2, 5, 0), // SW r5, 0(r2) -> scratchpad[0x10..0x14]
        i_type(0x23, 2, 6, 0), // LW r6, 0(r2) -> reads back from scratchpad
        i_type(0x2B, 3, 4, 0), // SW r4, 0(r3) -> TLB Modified exception!
    ];
    bus.write_code(0, &program);

    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(bus.peek32(0x2000), 0xDEAD_BEEF);
    assert_eq!(&bus.scratchpad[0x10..0x14], &0xCAFE_BABEu32.to_le_bytes());
    assert_eq!(ee.gpr[6].lo as u32, 0xCAFE_BABE);
    assert_eq!(ee.pc, 0x8000_0180);
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::TlbModified as u32
    );
    assert_eq!(ee.cop0.bad_vaddr, 0x0001_1000);
}

#[test]
fn icache_and_dcache_visible_behaviour_and_lrf_writeback_match_ps2tek() {
    // Source: ps2tek ("EE COP0 Caches": 16 KB 2-way I-Cache, 8 KB 2-way write-back
    // D-Cache, LRF replacement, 64-byte lines).
    let mut ee = ee_in_kseg1();
    ee.pc = 0x8000_0000; // kseg0: cached
    ee.next_pc = 0x8000_0004;
    ee.cop0.config |= config::ICE | config::DCE;
    let mut bus = TestBus::new(0x10000);

    // Put `ADDIU r1, r0, 1` at 0x0000 and jump back to 0x8000_0000.
    bus.write_code(
        0,
        &[
            i_type(0x09, 0, 1, 1), // 0x00: ADDIU r1, r0, 1
            j_type(0x02, 0),       // 0x04: J 0x8000_0000
            0,                     // 0x08: NOP delay slot
        ],
    );

    // First iteration fills icache line 0 (4 quadword bus reads).
    ee.step(&mut bus);
    ee.step(&mut bus);
    ee.step(&mut bus);
    assert_eq!(ee.gpr[1].lo, 1);
    assert_eq!(bus.bus_reads, 4);

    // Overwrite backing RAM behind icache without invalidating: I-Cache still
    // holds `ADDIU r1, r0, 1` and performs zero new bus reads.
    bus.write_code(0, &[i_type(0x09, 0, 1, 99)]);
    ee.gpr[1].set_lo_u64(0);
    ee.step(&mut bus);
    assert_eq!(ee.gpr[1].lo, 1, "I-Cache must serve cached instruction until invalidated");
    assert_eq!(bus.bus_reads, 4, "I-Cache hit must not access the bus");

    // Test D-Cache write-back and LRF eviction on line 0 (offset 0x1000, 0x2000, 0x3000
    // all hash to D-Cache line 0 because D-Cache way size is 4 KB = 0x1000).
    let mut ee2 = ee_in_kseg1();
    ee2.cop0.config |= config::ICE | config::DCE;
    let mut bus2 = TestBus::new(0x10000);
    ee2.gpr[1].set_lo_u64(0x8000_1000); // cached way 0
    ee2.gpr[2].set_lo_u64(0x8000_2000); // cached way 1
    ee2.gpr[3].set_lo_u64(0x8000_3000); // evicts way 0 (LRF)!
    ee2.gpr[4].set_lo_u64(0x1234_5678);

    bus2.write_code(
        0,
        &[
            i_type(0x2B, 1, 4, 0), // SW r4, 0(r1) -> fills way 0, marks dirty
            i_type(0x23, 2, 5, 0), // LW r5, 0(r2) -> fills way 1
            i_type(0x23, 3, 6, 0), // LW r6, 0(r3) -> evicts dirty way 0 to PA 0x1000!
        ],
    );

    ee2.step(&mut bus2);
    assert_eq!(bus2.peek32(0x1000), 0, "dirty D-Cache write must not hit RAM before eviction");
    assert_eq!(bus2.bus_writes, 0);
    ee2.step(&mut bus2);
    assert_eq!(bus2.peek32(0x1000), 0);
    ee2.step(&mut bus2);
    assert_eq!(bus2.bus_writes, 4, "evicting a dirty 64-byte line writes 4 quadwords");
    assert_eq!(
        bus2.peek32(0x1000),
        0x1234_5678,
        "evicting dirty D-Cache way must write back to RAM"
    );
}

#[test]
fn cop1_ps2_floating_point_format_and_instructions_match_ps2tek_and_mips_iv() {
    // Source: ps2tek ("EE COP1 Floating Point Format": no NaN/Inf, exp 255 normal,
    // denormals flushed to zero, round-toward-zero); MIPS IV Rev 3.2 Appendix B.

    // Denormal input (exp == 0, mantissa != 0) flushes to zero.
    assert_eq!(cop1::add(0x0000_0001, 0x3F80_0000), 0x3F80_0000);
    assert_eq!(cop1::mul(0x0000_0001, 0x3F80_0000), 0);

    // Exponent 255 is treated as a normal finite value; overflow clamps to 0x7FFF_FFFF.
    let exp255 = 0x7F80_0000; // 1.0 * 2^128
    assert_eq!(cop1::add(exp255, exp255), cop1::MAX_POS_BITS);
    assert_eq!(cop1::sub(exp255, 0x7F00_0000), 0x7F00_0000); // 2^128 - 2^127 = 2^127

    // The aligner drops 2^-30 below 1.0 without a borrow (inferred, docs/hw/ee.md).
    let one = 0x3F80_0000;
    let neg_tiny = 0x8000_0000 | ((127 - 30) << 23);
    assert_eq!(cop1::add(one, neg_tiny), one);

    // Multiplication, division, sqrt, rsqrt, conversions.
    let two = 0x4000_0000;
    let four = 0x4080_0000;
    assert_eq!(cop1::mul(two, two), four);
    assert_eq!(cop1::div(four, two), two);
    assert_eq!(cop1::sqrt(four), two);
    assert_eq!(cop1::rsqrt(one, four), 0x3F00_0000); // 1.0 / sqrt(4.0) = 0.5
    assert_eq!(cop1::cvt_w_s(0x4049_0FDB), 3); // trunc(3.1415927) = 3
    assert_eq!(cop1::cvt_w_s(0xC049_0FDB), (-3i32) as u32);
    assert_eq!(cop1::cvt_s_w((-42i32) as u32), 0xC228_0000);

    // Execute COP1 instructions through the interpreter: MTC1, ADD.S, C.LT.S, BC1T.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);
    ee.gpr[1].set_lo_u64(u64::from(one));
    ee.gpr[2].set_lo_u64(u64::from(two));
    let program = [
        r_type(0x11, 0x04, 1, 1, 0, 0),    // MTC1 r1, f1 (1.0)
        r_type(0x11, 0x04, 2, 2, 0, 0),    // MTC1 r2, f2 (2.0)
        r_type(0x11, 0x10, 2, 1, 3, 0x00), // ADD.S f3, f1, f2 (3.0)
        r_type(0x11, 0x10, 3, 2, 0, 0x34), // C.LT.S f2, f3 (2.0 < 3.0 -> true)
        i_type(0x11, 0x08, 0x01, 1),       // BC1T +1 (taken)
        i_type(0x09, 0, 4, 10),            // delay slot: r4 = 10
        i_type(0x09, 0, 5, 20),            // target: r5 = 20
    ];
    bus.write_code(0, &program);
    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.cop1.fpr[3], 0x4040_0000); // 3.0
    assert!(ee.cop1.condition());
    assert_eq!(ee.gpr[4].lo, 10);
    assert_eq!(ee.gpr[5].lo, 20);
}

#[test]
fn run_until_advances_ee_until_the_deadline_is_reached() {
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);
    // Tight loop: BEQ r0, r0, -1; ADDIU r1, r1, 1
    bus.write_code(0, &[i_type(0x04, 0, 0, 0xFFFF), i_type(0x09, 1, 1, 1)]);

    let mut deadline = Deadline::default();
    deadline.earlier(20);
    let reached = ee.run_until(deadline, &mut bus);
    assert_eq!(reached, 20);
    assert_eq!(ee.gpr[1].lo, 10);
}

#[test]
fn mmi_parallel_arithmetic_saturation_compare_and_abs_match_tx79() {
    // Source: TX79 Core Architecture Rev. 2.0, Appendix B (PADDW, PADDSW,
    // PADDUW, PADSBH, PCGTW, PCEQH, PMAXW, PMINH, PABSW, PABSH, PAND, PNOR).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    ee.gpr[1] = Reg128::from_u32s([0x7FFF_FFFF, 0x8000_0000, 10, 0xFFFF_FFF0]);
    ee.gpr[2] = Reg128::from_u32s([1, 0xFFFF_FFFF, 20, 0x20]);

    let program = [
        r_type(0x1C, 1, 2, 3, 0x00, 0x08),  // PADDW  r3, r1, r2
        r_type(0x1C, 1, 2, 4, 0x10, 0x08),  // PADDSW r4, r1, r2
        r_type(0x1C, 1, 2, 5, 0x10, 0x28),  // PADDUW r5, r1, r2
        r_type(0x1C, 1, 2, 6, 0x02, 0x08),  // PCGTW  r6, r1, r2
        r_type(0x1C, 1, 2, 7, 0x03, 0x08),  // PMAXW  r7, r1, r2
        r_type(0x1C, 0, 1, 8, 0x01, 0x28),  // PABSW  r8, r1 (i32::MIN -> i32::MAX)
        r_type(0x1C, 1, 2, 9, 0x04, 0x28),  // PADSBH r9, r1, r2 (low 4 sub, high 4 add)
        r_type(0x1C, 1, 2, 10, 0x12, 0x09), // PAND  r10, r1, r2
        r_type(0x1C, 1, 2, 11, 0x13, 0x29), // PNOR  r11, r1, r2
    ];
    bus.write_code(0, &program);
    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[3].to_u32s(), [0x8000_0000, 0x7FFF_FFFF, 30, 0x10]);
    assert_eq!(ee.gpr[4].to_u32s(), [0x7FFF_FFFF, 0x8000_0000, 30, 0x10]);
    assert_eq!(ee.gpr[5].to_u32s(), [0x8000_0000, 0xFFFF_FFFF, 30, 0xFFFF_FFFF]);
    assert_eq!(ee.gpr[6].to_u32s(), [u32::MAX, 0, 0, 0]);
    assert_eq!(ee.gpr[7].to_u32s(), [0x7FFF_FFFF, 0xFFFF_FFFF, 20, 0x20]);
    assert_eq!(ee.gpr[8].to_u32s(), [0x7FFF_FFFF, 0x7FFF_FFFF, 10, 16]);

    let a16 = ee.gpr[1].to_u16s();
    let b16 = ee.gpr[2].to_u16s();
    let r9 = ee.gpr[9].to_u16s();
    for i in 0..4 {
        assert_eq!(r9[i], a16[i].wrapping_sub(b16[i]));
        assert_eq!(r9[4 + i], a16[4 + i].wrapping_add(b16[4 + i]));
    }
    assert_eq!(ee.gpr[10].as_u128(), ee.gpr[1].as_u128() & ee.gpr[2].as_u128());
    assert_eq!(ee.gpr[11].as_u128(), !(ee.gpr[1].as_u128() | ee.gpr[2].as_u128()));
}

#[test]
fn mmi_pack_extend_permute_rgba5_plzcw_and_qfsrv_match_tx79() {
    // Source: TX79 Core Architecture Rev. 2.0, Appendix B (PEXTLW, PEXTUW,
    // PPACW, PEXT5, PPAC5, PCPYLD, PCPYUD, PROT3W, PLZCW, MTSAB, QFSRV).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    ee.gpr[1] = Reg128::from_u32s([0x10, 0x20, 0x30, 0x40]);
    ee.gpr[2] = Reg128::from_u32s([0xA0, 0xB0, 0xC0, 0xD0]);
    // TX79 p. B-90 PLZCW example: lo = 0xFF00_0000 -> 7, hi = 0x000F_FFFF -> 11 (0xB).
    ee.gpr[3] = Reg128::from_u64(0x000F_FFFF_FF00_0000);
    // RGBA5551 value: R=31, G=16, B=1, A=1 -> (1<<15)|(1<<10)|(16<<5)|31 = 0x861F.
    ee.gpr[4] = Reg128::from_u32s([0x861F, 0, 0, 0]);
    ee.gpr[5] = Reg128::from_u64(4); // 4 bytes shift for MTSAB

    let program = [
        r_type(0x1C, 1, 2, 6, 0x12, 0x08),   // PEXTLW r6, r1, r2
        r_type(0x1C, 1, 2, 7, 0x13, 0x08),   // PPACW  r7, r1, r2
        r_type(0x1C, 1, 2, 8, 0x0E, 0x09),   // PCPYLD r8, r1, r2
        r_type(0x1C, 1, 2, 9, 0x0E, 0x29),   // PCPYUD r9, r1, r2
        r_type(0x1C, 0, 1, 10, 0x1F, 0x09),  // PROT3W r10, r1
        r_type(0x1C, 3, 0, 11, 0x00, 0x04),  // PLZCW  r11, r3
        r_type(0x1C, 0, 4, 12, 0x1E, 0x08),  // PEXT5  r12, r4
        r_type(0x1C, 0, 12, 13, 0x1F, 0x08), // PPAC5 r13, r12
        i_type(0x01, 5, 0x18, 0),            // MTSAB  r5, 0 => SA = 4 bytes (32 bits)
        r_type(0x1C, 1, 2, 14, 0x1B, 0x28),  // QFSRV  r14, r1, r2 (shift right 32 bits)
    ];
    bus.write_code(0, &program);
    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[6].to_u32s(), [0xA0, 0x10, 0xB0, 0x20]);
    assert_eq!(ee.gpr[7].to_u32s(), [0xA0, 0xC0, 0x10, 0x30]);
    assert_eq!(ee.gpr[8], Reg128 { lo: ee.gpr[2].lo, hi: ee.gpr[1].lo });
    assert_eq!(ee.gpr[9], Reg128 { lo: ee.gpr[1].hi, hi: ee.gpr[2].hi });
    assert_eq!(ee.gpr[10].to_u32s(), [0x20, 0x30, 0x10, 0x40]);
    assert_eq!(ee.gpr[11].lo, 0x0000_000B_0000_0007);
    assert_eq!(ee.gpr[12].to_u32s()[0], (1 << 31) | (1 << 19) | (16 << 11) | (31 << 3));
    assert_eq!(ee.gpr[13].to_u32s()[0], 0x861F);
    assert_eq!(ee.sa, 4);
    assert_eq!(ee.gpr[14].to_u32s(), [0xB0, 0xC0, 0xD0, 0x10]);
}

#[test]
fn mmi_multiply_accumulate_divide_pmfhl_pmthl_and_shifts_match_tx79() {
    // Source: TX79 Core Architecture Rev. 2.0, Appendix B (3-op MULT, MADD,
    // PMULTW, PMADDW, PHMADH, PHMSBH, PDIVBW, PMFHL.LW/SLW/SH, PMTHL, PSLLVW).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    ee.gpr[1] = Reg128::from_u32s([10, 0, 20, 0]);
    ee.gpr[2] = Reg128::from_u32s([3, 0, 4, 0]);
    ee.gpr[3] = Reg128::from_u16s([2, 3, 4, 5, 6, 7, 8, 9]);
    ee.gpr[4] = Reg128::from_u16s([1, 2, 1, 2, 1, 2, 1, 2]);
    ee.gpr[5] = Reg128::from_u32s([101, 0, 200, 0]);
    ee.gpr[6] = Reg128 { lo: 31, hi: 2 }; // PSLLVW shift counts (31 and 2)

    let program = [
        r_type(0x00, 1, 2, 7, 0, 0x18), // MULT   r7, r1, r2 => rd=30, LO=30, HI=0
        r_type(0x1C, 1, 2, 8, 0, 0x00), // MADD   r8, r1, r2 => rd=60, LO=60, HI=0
        r_type(0x1C, 1, 2, 9, 0x0C, 0x09), // PMULTW r9, r1, r2 => lo=30, hi=80
        r_type(0x1C, 1, 2, 10, 0x00, 0x09), // PMADDW r10, r1, r2 => lo=60, hi=160
        r_type(0x1C, 0, 0, 11, 0x00, 0x30), // PMFHL.LW r11 => [60, 0, 160, 0]
        r_type(0x1C, 3, 4, 12, 0x11, 0x09), // PHMADH r12, r3, r4
        r_type(0x1C, 3, 4, 13, 0x15, 0x09), // PHMSBH r13, r3, r4
        r_type(0x1C, 6, 5, 14, 0x02, 0x09), // PSLLVW r14, r5, r6 (sign-extends 32->64)
    ];
    bus.write_code(0, &program);
    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[7].lo, 30);
    assert_eq!(ee.gpr[8].lo, 60);
    assert_eq!(ee.gpr[9], Reg128 { lo: 30, hi: 80 });
    assert_eq!(ee.gpr[10], Reg128 { lo: 60, hi: 160 });
    assert_eq!(ee.gpr[11].to_u32s(), [60, 0, 160, 0]);
    // PHMADH: odd*odd + even*even => [3*2+2*1=8, 5*2+4*1=14, 7*2+6*1=20, 9*2+8*1=26]
    assert_eq!(ee.gpr[12].to_u32s(), [8, 14, 20, 26]);
    // PHMSBH: odd*odd - even*even => [3*2-2*1=4, 5*2-4*1=6, 7*2-6*1=8, 9*2-8*1=10]
    assert_eq!(ee.gpr[13].to_u32s(), [4, 6, 8, 10]);
    // PSLLVW: (101 << 31) sign-extended = 0xFFFF_FFFF_8000_0000, 200 << 2 = 800
    assert_eq!(ee.gpr[14], Reg128 { lo: 0xFFFF_FFFF_8000_0000, hi: 800 });
}

#[test]
fn cache_opcodes_and_config_enable_bits_match_tx79() {
    // Source: TX79 Core Architecture Rev. 2.0, Ch. 4 Table 4-16 & Appendix C Table C-1.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x10000);

    // On reset, ICE and DCE are 0 (bypass), while IC=2 (16KB) and DC=1 (8KB) are RO.
    assert!(!ee.cop0.icache_enabled());
    assert!(!ee.cop0.dcache_enabled());
    ee.cop0.write_reg(cop0::reg::CONFIG, config::ICE | config::DCE | 3);
    assert!(ee.cop0.icache_enabled());
    assert!(ee.cop0.dcache_enabled());
    let size_mask = config::IC_16KB | config::DC_8KB;
    assert_eq!(ee.cop0.config & size_mask, size_mask);

    // Write to cached kseg0 0x8000_1000, verify dirty in D-Cache, then flush with
    // CACHE DHWOIN (op 0x1C) and verify Status.CH = 1 and RAM updated while still valid,
    // then invalidate with CACHE DHIN (op 0x1A) and confirm miss sets Status.CH = 0.
    ee.gpr[1].set_lo_u64(0x8000_1000);
    ee.gpr[2].set_lo_u64(0xFACE_FEED);
    let program = [
        i_type(0x2B, 1, 2, 0),    // SW r2, 0(r1) -> dirty D-Cache line
        i_type(0x2F, 1, 0x1C, 0), // CACHE DHWOIN, 0(r1) -> writeback without invalidate
        i_type(0x2F, 1, 0x1A, 0), // CACHE DHIN, 0(r1) -> hit invalidate (CH = 1)
        i_type(0x2F, 1, 0x1A, 0), // CACHE DHIN, 0(r1) -> miss (CH = 0)
    ];
    bus.write_code(0, &program);

    ee.step(&mut bus);
    assert_eq!(bus.peek32(0x1000), 0);
    ee.step(&mut bus);
    assert_eq!(bus.peek32(0x1000), 0xFACE_FEED, "DHWOIN must write back dirty D-Cache line");
    assert_ne!(ee.cop0.status & status::CH, 0);
    ee.step(&mut bus);
    assert_ne!(ee.cop0.status & status::CH, 0, "line was still valid after DHWOIN");
    ee.step(&mut bus);
    assert_eq!(ee.cop0.status & status::CH, 0, "line must be invalid after DHIN");
}

#[test]
fn cop0_erl_bypasses_tlb_as_uncached_direct_kuseg_per_r4000_and_tx79() {
    // Source: MIPS R4000 User's Manual (Ch. 4/5, Status.ERL); TX79 Rev. 2.0 (Ch. 4/6).
    // When Status.ERL == 1 (including power-on reset), kuseg (0x0000_0000..0x7FFF_FFFF)
    // bypasses the TLB and maps directly as unmapped, uncached physical memory.
    let mut ee = Ee::new();
    assert_ne!(ee.cop0.status & status::ERL, 0);
    ee.pc = 0xA000_0000;
    ee.next_pc = 0xA000_0004;
    ee.cop0.status &= !status::BEV;
    ee.cop0.config |= config::DCE;

    let mut bus = TestBus::new(0x10000);
    ee.gpr[1].set_lo_u64(0x0000_2000); // kuseg VA with empty TLB
    ee.gpr[2].set_lo_u64(0xABCD_1234);

    // SW r2, 0(r1) -> must bypass TLB AND D-Cache (uncached direct write to PA 0x2000).
    bus.write_code(0, &[i_type(0x2B, 1, 2, 0), i_type(0x23, 1, 3, 0)]);
    ee.step(&mut bus);
    assert_eq!(ee.pc, 0xA000_0004, "kuseg store with ERL=1 must not fault");
    assert_eq!(bus.peek32(0x2000), 0xABCD_1234, "ERL=1 kuseg store must be uncached");
    assert_eq!(bus.bus_writes, 1);

    // Clear ERL: the next kuseg load must now miss the empty TLB and take TLB Refill.
    ee.cop0.status &= !status::ERL;
    ee.step(&mut bus);
    assert_eq!(ee.pc, 0x8000_0000, "clearing ERL must enable TLB lookup on kuseg");
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::TlbLoad as u32
    );
    assert_eq!(ee.cop0.bad_vaddr, 0x0000_2000);
}

#[test]
fn reset_tlb_does_not_match_va_zero_on_access_or_tlbp() {
    // Source: MIPS R4000 User's Manual (Ch. 4, TLB Refill vs TLB Invalid).
    // Reset TLB entries must not falsely match VA 0x0000_0000 with ASID 0.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    // TLBP with EntryHi == 0 must report a miss (Index bit 31 set).
    ee.cop0.write_reg(cop0::reg::ENTRY_HI, 0);
    ee.cop0.tlbp();
    assert_ne!(ee.cop0.index & 0x8000_0000, 0, "empty TLB must not hit on EntryHi == 0");

    // Loading VA 0x0000_0000 must raise TLB Refill (0x8000_0000), not TLB Invalid (0x8000_0180).
    bus.write_code(0, &[i_type(0x23, 0, 1, 0)]); // LW r1, 0(r0)
    ee.step(&mut bus);
    assert_eq!(ee.pc, 0x8000_0000, "accessing VA 0 on reset TLB must take TLB Refill");
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::TlbLoad as u32
    );
    assert_eq!(ee.cop0.bad_vaddr, 0);
}

#[test]
fn icache_uses_20bit_pfn_tag_dedupes_ifl_and_ihin_preserves_status_ch() {
    // Source: TX79 Core Architecture Rev. 2.0, Table 4-12 (Status.CH) & App. C pp. C-9..C-10.
    let mut ee = ee_in_kseg1();
    ee.cop0.config |= config::ICE;
    let mut bus = TestBus::new(0x10000);

    // 1. IXSTG / IXLTG round-trip preserves PA[12] (20-bit tag TagLo[31:12]).
    ee.cop0.tag_lo = 0x0000_3000 | (1 << 5); // PFN = 3 (bit 12 set), valid = 1
    ee.gpr[1].set_lo_u64(0x0000_0000); // line 0, way 0
    bus.write_code(
        0,
        &[
            i_type(0x2F, 1, 0x04, 0), // CACHE IXSTG, 0(r1)
            i_type(0x2F, 1, 0x00, 0), // CACHE IXLTG, 0(r1)
            i_type(0x2F, 1, 0x07, 0), // CACHE IXIN,  0(r1)
        ],
    );
    ee.step(&mut bus);
    ee.cop0.tag_lo = 0;
    ee.step(&mut bus);
    assert_eq!(ee.cop0.tag_lo, 0x0000_3020, "IXSTG/IXLTG must preserve TagLo[12]");
    ee.step(&mut bus);

    // 2. Two 4 KB physical pages differing only in PA[12] (0x2000 vs 0x3000) mapped
    //    to the same VA 0x0000_4000 must not alias in I-Cache.
    bus.write_code(0x2000, &[i_type(0x09, 0, 5, 11)]); // ADDIU r5, r0, 11
    bus.write_code(0x3000, &[i_type(0x09, 0, 5, 22)]); // ADDIU r5, r0, 22

    // Map VA 0x0000_4000 -> PA 0x2000 (cached, valid, global).
    ee.cop0.write_reg(cop0::reg::INDEX, 0);
    ee.cop0.write_reg(cop0::reg::PAGE_MASK, 0);
    ee.cop0.write_reg(cop0::reg::ENTRY_HI, 0x0000_4000);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO0, (2 << 6) | (3 << 3) | (1 << 1) | 1);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO1, 1);
    ee.cop0.tlbwi();

    ee.pc = 0x0000_4000;
    ee.next_pc = 0x0000_4004;
    ee.step(&mut bus);
    assert_eq!(ee.gpr[5].lo, 11);

    // Remap VA 0x0000_4000 -> PA 0x3000 (differs only in PA[12]): must miss I-Cache!
    ee.cop0.write_reg(cop0::reg::ENTRY_LO0, (3 << 6) | (3 << 3) | (1 << 1) | 1);
    ee.cop0.tlbwi();
    ee.pc = 0x0000_4000;
    ee.next_pc = 0x0000_4004;
    ee.step(&mut bus);
    assert_eq!(ee.gpr[5].lo, 22, "PA 0x3000 must not falsely hit PA 0x2000 in I-Cache");

    // 3. Issuing CACHE IFL twice on the same (vaddr, phys) must not duplicate ways,
    //    and CACHE IHIN must invalidate it without altering Status.CH.
    let mut ee2 = ee_in_kseg1();
    ee2.cop0.config |= config::ICE;
    ee2.cop0.status |= status::CH; // sentinel CH=1 to confirm IHIN leaves CH untouched
    let mut bus2 = TestBus::new(0x10000);
    bus2.write_code(0x4000, &[i_type(0x09, 0, 7, 1)]);
    ee2.gpr[1].set_lo_u64(0x8000_4000);
    bus2.write_code(
        0,
        &[
            i_type(0x2F, 1, 0x0E, 0), // CACHE IFL,  0(r1) -> fills way 0
            i_type(0x2F, 1, 0x0E, 0), // CACHE IFL,  0(r1) -> must refresh way 0, not way 1
            i_type(0x2F, 1, 0x0B, 0), // CACHE IHIN, 0(r1) -> invalidates the single valid way
        ],
    );
    ee2.step(&mut bus2);
    ee2.step(&mut bus2);
    // Overwrite backing RAM before IHIN; if IFL duplicated the tag into way 1,
    // IHIN would leave a stale copy behind.
    bus2.write_code(0x4000, &[i_type(0x09, 0, 7, 99)]);
    ee2.step(&mut bus2);
    assert_ne!(ee2.cop0.status & status::CH, 0, "IHIN must not modify Status.CH");

    ee2.pc = 0x8000_4000;
    ee2.next_pc = 0x8000_4004;
    ee2.step(&mut bus2);
    assert_eq!(ee2.gpr[7].lo, 99, "IFL must not create duplicate ways that survive IHIN");
}

#[test]
fn unaligned_stores_and_loads_use_correct_access_kind_and_exact_badvaddr() {
    // Source: MIPS IV Instruction Set Rev 3.2 (SWL/SWR/SDL/SDR/LWL/LWR/LDL/LDR);
    // MIPS R4000 Manual Ch. 5 (BadVAddr, TLB Modified, TLB Store, Address Error Store).
    let mut ee = ee_in_kseg1();
    ee.cop0.config |= config::DCE;
    let mut bus = TestBus::new(0x10000);

    // Map VA 0x0001_0000 -> PA 0x2000 (cached, valid, NOT dirty, global).
    ee.cop0.write_reg(cop0::reg::INDEX, 0);
    ee.cop0.write_reg(cop0::reg::PAGE_MASK, 0);
    ee.cop0.write_reg(cop0::reg::ENTRY_HI, 0x0001_0000);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO0, (2 << 6) | (3 << 3) | (1 << 1) | 1);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO1, 1);
    ee.cop0.tlbwi();

    // 1. SWL to valid non-dirty page at unaligned 0x0001_0003: must raise TlbModified
    //    with exact BadVAddr == 0x0001_0003 and ZERO bus reads (no D-Cache fill).
    ee.gpr[1].set_lo_u64(0x0001_0003);
    ee.gpr[2].set_lo_u64(0x1122_3344);
    bus.write_code(0, &[i_type(0x2A, 1, 2, 0)]); // SWL r2, 0(r1)
    let reads_before = bus.bus_reads;
    ee.step(&mut bus);
    assert_eq!(
        bus.bus_reads,
        reads_before + 1,
        "SWL on non-dirty page must only fetch the instruction, with zero data bus reads"
    );
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::TlbModified as u32
    );
    assert_eq!(ee.cop0.bad_vaddr, 0x0001_0003);

    // 2. SDR to unmapped VA 0x0002_0005: must raise TlbStore (not TlbLoad) with
    //    exact BadVAddr == 0x0002_0005.
    let mut ee2 = ee_in_kseg1();
    ee2.gpr[1].set_lo_u64(0x0002_0005);
    bus.write_code(0, &[i_type(0x2D, 1, 2, 0)]); // SDR r2, 0(r1)
    ee2.step(&mut bus);
    assert_eq!(
        (ee2.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::TlbStore as u32
    );
    assert_eq!(ee2.cop0.bad_vaddr, 0x0002_0005);

    // 3. LWL from unmapped VA 0x0002_0003: must raise TlbLoad with exact BadVAddr.
    let mut ee3 = ee_in_kseg1();
    ee3.gpr[1].set_lo_u64(0x0002_0003);
    bus.write_code(0, &[i_type(0x22, 1, 2, 0)]); // LWL r2, 0(r1)
    ee3.step(&mut bus);
    assert_eq!(
        (ee3.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::TlbLoad as u32
    );
    assert_eq!(ee3.cop0.bad_vaddr, 0x0002_0003);

    // 4. SWL from User mode to kseg0 0x8000_0003: must raise AddressErrorStore
    //    (not AddressErrorLoad) with exact BadVAddr == 0x8000_0003.
    let mut ee4 = ee_in_kseg1();
    // Map VA 0x0000_2000 -> PA 0x0000 (uncached, valid, global) so User mode can fetch.
    ee4.cop0.write_reg(cop0::reg::INDEX, 0);
    ee4.cop0.write_reg(cop0::reg::PAGE_MASK, 0);
    ee4.cop0.write_reg(cop0::reg::ENTRY_HI, 0x0000_2000);
    ee4.cop0.write_reg(cop0::reg::ENTRY_LO0, (2 << 3) | (1 << 1) | 1);
    ee4.cop0.write_reg(cop0::reg::ENTRY_LO1, 1);
    ee4.cop0.tlbwi();
    ee4.cop0.status = (ee4.cop0.status & !status::KSU_MASK) | (2 << 3); // User mode
    ee4.pc = 0x0000_2000;
    ee4.next_pc = 0x0000_2004;
    ee4.gpr[1].set_lo_u64(0x8000_0003);
    bus.write_code(0, &[i_type(0x2A, 1, 2, 0)]); // SWL r2, 0(r1)
    ee4.step(&mut bus);
    assert_eq!(
        (ee4.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::AddressErrorStore as u32
    );
    assert_eq!(ee4.cop0.bad_vaddr, 0x8000_0003);
}

#[test]
fn loading_savestate_enforces_zero_register() {
    // Source: MIPS IV Instruction Set Rev 3.2 (GPR 0 is hardwired to zero).
    let mut ee = Ee::new();
    ee.gpr[0] = Reg128 { lo: 0xDEAD_BEEF, hi: 0xCAFE_BABE };
    let mut save = StateIo::save();
    ee.state_section(&mut save);
    assert_eq!(save.failed(), None);

    let mut loaded = Ee::new();
    let mut load = StateIo::load(save.into_bytes());
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);
    assert_eq!(loaded.gpr[0], Reg128::ZERO, "GPR 0 must always normalize to zero on load");
}

#[test]
fn cop1_fcr0_fcr31_reset_aliasing_and_exception_flags_match_ps2autotests() {
    // Source: `ps2autotests` (`97469ff`) `tests/cpu/ee_fpu/{fcr,transfer}.elf`.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    // Reset values and register aliasing: fcr0..15 -> 0x0000_2E30, fcr16..31 -> 0x0100_0001.
    for fs in 0u8..16 {
        assert_eq!(ee.cop1.read_ctrl(fs), 0x0000_2E30);
    }
    for fs in 16u8..32 {
        assert_eq!(ee.cop1.read_ctrl(fs), 0x0100_0001);
    }

    // Writing 0xFFFF_FFFF to fcr0..15 is ignored; writing to fcr31 keeps 0x0183_C079.
    ee.cop1.write_ctrl(0, 0xFFFF_FFFF);
    assert_eq!(ee.cop1.read_ctrl(0), 0x0000_2E30);
    ee.cop1.write_ctrl(31, 0xFFFF_FFFF);
    assert_eq!(ee.cop1.read_ctrl(31), 0x0183_C079);
    assert_eq!(ee.cop1.read_ctrl(16), 0x0183_C079);

    // Individual FCR31 masks observed in `fcr.elf`.
    ee.cop1.write_ctrl(31, 0x0000_0003); // RM forced to 01, FS forced to 1
    assert_eq!(ee.cop1.read_ctrl(31), 0x0100_0001);
    ee.cop1.write_ctrl(31, 0x0000_007C); // sticky flags SI|SD|SO|SU only
    assert_eq!(ee.cop1.read_ctrl(31), 0x0100_0079);
    ee.cop1.write_ctrl(31, 0x0001_F000); // cause bits D|O|U only
    assert_eq!(ee.cop1.read_ctrl(31), 0x0101_C001);
    ee.cop1.write_ctrl(31, 0x0002_0000); // cause bit I
    assert_eq!(ee.cop1.read_ctrl(31), 0x0102_0001);
    ee.cop1.write_ctrl(31, 0x0080_0000); // condition bit C
    assert_eq!(ee.cop1.read_ctrl(31), 0x0180_0001);

    // Verify interpreter FCR31 flag updates on sqrt(-1), 0/0, 1/0, and overflow.
    ee.cop1.fpr[1] = 0xBF80_0000; // -1.0
    ee.cop1.fpr[2] = 0x0000_0000; // +0.0
    ee.cop1.fpr[3] = 0x3F80_0000; // +1.0
    ee.cop1.fpr[4] = 0x7FFF_FFFF; // max positive
    let program = [
        r_type(0x11, 0x06, 0, 31, 0, 0),   // CTC1 r0, fcr31 (reset flags)
        r_type(0x11, 0x10, 1, 0, 5, 0x04), // SQRT.S f5, f1 (reads ft = f1 = -1.0)
        r_type(0x11, 0x02, 1, 31, 0, 0),   // CFC1 r1, fcr31 -> 0x0102_0041
        r_type(0x11, 0x06, 0, 31, 0, 0),   // CTC1 r0, fcr31
        r_type(0x11, 0x10, 2, 2, 6, 0x03), // DIV.S f6, f2, f2 (0.0 / 0.0)
        r_type(0x11, 0x02, 2, 31, 0, 0),   // CFC1 r2, fcr31 -> 0x0102_0041
        r_type(0x11, 0x06, 0, 31, 0, 0),   // CTC1 r0, fcr31
        r_type(0x11, 0x10, 2, 3, 7, 0x03), // DIV.S f7, f3, f2 (1.0 / 0.0)
        r_type(0x11, 0x02, 3, 31, 0, 0),   // CFC1 r3, fcr31 -> 0x0101_0021
        r_type(0x11, 0x06, 0, 31, 0, 0),   // CTC1 r0, fcr31
        r_type(0x11, 0x10, 4, 4, 8, 0x00), // ADD.S f8, f4, f4 (overflow)
        r_type(0x11, 0x02, 4, 31, 0, 0),   // CFC1 r4, fcr31 -> 0x0100_8011
    ];
    bus.write_code(0, &program);
    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.cop1.fpr[5], 0x3F80_0000);
    assert_eq!(ee.gpr[1].lo, 0x0102_0041);
    assert_eq!(ee.cop1.fpr[6], cop1::MAX_POS_BITS);
    assert_eq!(ee.gpr[2].lo, 0x0102_0041);
    assert_eq!(ee.cop1.fpr[7], cop1::MAX_POS_BITS);
    assert_eq!(ee.gpr[3].lo, 0x0101_0021);
    assert_eq!(ee.cop1.fpr[8], cop1::MAX_POS_BITS);
    assert_eq!(ee.gpr[4].lo, 0x0100_8011);
}

#[test]
fn cop1_arithmetic_muldiv_sqrt_and_rsqrt_edge_cases_match_ps2autotests() {
    // Source: `ps2autotests` (`97469ff`) `tests/cpu/ee_fpu/{arithmetic,muldiv,sqrt}.elf`.
    let one = 0x3F80_0000;
    let max_mant = 0x3FFF_FFFF;
    let max_exp = 0x7F80_0001;
    let cf_max = 0x7FFF_FFFF;
    let cf_min = 0xFFFF_FFFF;

    // Large exponent-difference add/sub does not borrow 1 from the larger operand.
    assert_eq!(cop1::add(cf_min, one), cf_min);
    assert_eq!(cop1::add(one, cf_min), cf_min);
    assert_eq!(cop1::sub(max_exp, one), max_exp);
    assert_eq!(cop1::sub(one, max_exp), 0xFF80_0001);
    assert_eq!(cop1::sub(cf_max, one), cf_max);
    assert_eq!(cop1::sub(one, cf_max), cf_min);

    // One bit below the last place takes part, the others are dropped without a borrow
    // (inferred, docs/hw/ee.md).
    let two_to_minus = |k: u32| (127 - k) << 23;
    assert_eq!(cop1::sub(one, two_to_minus(23)), 0x3F7F_FFFE);
    assert_eq!(cop1::sub(one, two_to_minus(24)), 0x3F7F_FFFF);
    assert_eq!(cop1::sub(one, two_to_minus(25)), one);
    assert_eq!(cop1::sub(one, 0x3400_0001), 0x3F7F_FFFE);

    // MAX.S / MIN.S treat +0.0 as strictly greater than -0.0.
    assert_eq!(cop1::max(0x8000_0000, 0x0000_0000), 0x0000_0000);
    assert_eq!(cop1::max(0x0000_0000, 0x8000_0000), 0x0000_0000);
    assert_eq!(cop1::min(0x0000_0000, 0x8000_0000), 0x8000_0000);
    assert_eq!(cop1::min(0x8000_0000, 0x0000_0000), 0x8000_0000);

    // MUL asymmetry from PS2 radix-4 Booth bit-0 carry omission, and DIV RNE rounding.
    assert_eq!(cop1::mul(one, max_mant), 0x3FFF_FFFE);
    assert_eq!(cop1::mul(max_mant, one), 0x3FFF_FFFF);
    assert_eq!(cop1::mul(one, cf_max), 0x7FFF_FFFE);
    assert_eq!(cop1::mul(cf_max, one), 0x7FFF_FFFF);
    assert_eq!(cop1::mul(one, cf_min), 0xFFFF_FFFE);
    assert_eq!(cop1::mul(one, max_exp), max_exp);
    assert_eq!(cop1::div(one, max_mant), 0x3F00_0001);

    // MADD / MSUB do not clamp intermediate product exponents before combining with ACC.
    assert_eq!(cop1::madd(cf_min, cf_max, cf_max), cf_max);
    assert_eq!(cop1::madd(cf_max, cf_max, cf_min), cf_min);
    assert_eq!(cop1::msub(cf_max, cf_max, cf_max), cf_min);
    assert_eq!(cop1::msub(0x7F80_0000, 0x7F80_0000, 0x7F80_0000), cf_min);
    assert_eq!(cop1::msub(0xFF80_0000, 0xFF80_0000, 0x7F80_0000), cf_max);
    assert_eq!(cop1::msub(max_exp, one, one), max_exp);

    // SQRT (RNE) and two-operand RSQRT (fs / sqrt(|ft|)).
    assert_eq!(cop1::sqrt(cf_max), 0x5FB5_04F3);
    assert_eq!(cop1::sqrt(cf_min), 0x5FB5_04F3);
    assert_eq!(cop1::sqrt(max_mant), 0x3FB5_04F3);
    assert_eq!(cop1::sqrt(max_exp), 0x5F80_0000);
    assert_eq!(cop1::rsqrt(0x8000_0000, 0x0000_0000), cf_min);
    assert_eq!(cop1::rsqrt(0x4000_0000, 0x4000_0000), 0x3FB5_04F3);
    assert_eq!(cop1::rsqrt(0x4040_0000, 0x4040_0000), 0x3FDD_B3D7);
    assert_eq!(cop1::rsqrt(cf_max, cf_max), 0x5FB5_04F2);
    assert_eq!(cop1::rsqrt(cf_min, cf_max), 0xDFB5_04F2);
    assert_eq!(cop1::rsqrt(one, 0x41C8_0000), 0x3E4C_CCCD); // 1.0 / sqrt(25.0) = 0.2
    assert_eq!(cop1::rsqrt(one, max_mant), 0x3F35_04F3);
    assert_eq!(cop1::rsqrt(one, max_exp), 0x1F80_0000);
    assert_eq!(cop1::rsqrt(one, cf_max), 0x1F35_04F3);
}

#[test]
fn simd_funnel_sa_mask_pdivbw_and_phmadh_phmsbh_upper_halves_match_ps2autotests() {
    // Source: TX79 Rev. 2.0 App. B; `ps2autotests` (`97469ff`)
    // `tests/cpu/ee_simd/{funnel,muldiv}.elf`.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    ee.gpr[1].set_lo_u64(0xFFFF); // MTSA masks to 0x0F
    ee.gpr[2].set_lo_u64(16); // MTSA masks to 0
    ee.gpr[3].set_lo_u64(5); // MTSAB 5 ^ 1 = 4 bytes; MTSAH 5 ^ 1 = 4 * 2 = 8 bytes
    ee.gpr[4] = Reg128::from_u32s([0x8000_0000, 0xFFFF_FFFF, 0x1234_5678, 0x7FFF_FFFF]);
    ee.gpr[5] = Reg128::ZERO; // divisor 0 for PDIVBW
    ee.gpr[6] = Reg128::from_u32s([0x1234_1234, 0, 0x1234_1234, 0]);
    ee.gpr[7] = Reg128::from_u32s([0x5678_5678, 0, 0x5678_5678, 0]);

    let program = [
        r_type(0x00, 1, 0, 0, 0, 0x29),     // MTSA r1 -> SA = 0x0F
        r_type(0x00, 0, 0, 8, 0, 0x28),     // MFSA r8 -> 0x0F
        r_type(0x00, 2, 0, 0, 0, 0x29),     // MTSA r2 -> SA = 0
        r_type(0x00, 0, 0, 9, 0, 0x28),     // MFSA r9 -> 0
        i_type(0x01, 3, 0x18, 1),           // MTSAB r3, 1 -> SA = 4
        r_type(0x00, 0, 0, 10, 0, 0x28),    // MFSA r10 -> 4
        i_type(0x01, 3, 0x19, 1),           // MTSAH r3, 1 -> SA = 8
        r_type(0x00, 0, 0, 11, 0, 0x28),    // MFSA r11 -> 8
        r_type(0x1C, 4, 5, 0, 0x1D, 0x09),  // PDIVBW r4, r5 (div by 0 keeps full 32-bit HI)
        r_type(0x1C, 0, 0, 12, 0x08, 0x09), // PMFHI r12
        r_type(0x1C, 6, 7, 13, 0x11, 0x09), // PHMADH r13, r6, r7
        r_type(0x1C, 0, 0, 14, 0x09, 0x09), // PMFLO r14
        r_type(0x1C, 6, 7, 15, 0x15, 0x09), // PHMSBH r15, r6, r7
        r_type(0x1C, 0, 0, 16, 0x09, 0x09), // PMFLO r16
    ];
    bus.write_code(0, &program);
    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[8].lo, 0x0F);
    assert_eq!(ee.gpr[9].lo, 0);
    assert_eq!(ee.gpr[10].lo, 4);
    assert_eq!(ee.gpr[11].lo, 8);
    assert_eq!(ee.gpr[12].to_u32s(), [0x8000_0000, 0xFFFF_FFFF, 0x1234_5678, 0x7FFF_FFFF]);
    // PHMADH: even = odd = 0x1234 * 0x5678 = 0x0626_0060; sum = 0x0C4C_00C0; upper 32 = odd.
    assert_eq!(ee.gpr[14].lo, 0x0626_0060_0C4C_00C0);
    // PHMSBH: odd - even = 0; upper 32 = !odd = 0xF9D9_FF9F.
    assert_eq!(ee.gpr[16].lo, 0xF9D9_FF9F_0000_0000);
}

#[test]
fn cop0_performance_counters_mask_specifiers_and_counting_match_tx79_and_ps2autotests() {
    // Source: TX79 Rev. 2.0 Ch. 4 Tables 4-20..4-22 & App. A (`MFPS`/`MTPS`/`MFPC`/`MTPC`);
    // `ps2autotests` (`97469ff`) `tests/cpu/ee_cop0/performance.elf`.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    // PCCR write mask: 0x7FFF_FFFF masks to 0x000F_FBFE; non-zero MTPS specifier is a no-op.
    ee.gpr[1].set_lo_u64(0x7FFF_FFFF);
    ee.gpr[2].set_lo_u64(0x1111_1111);
    ee.gpr[3].set_lo_u64(0x2222_2222);
    ee.gpr[4].set_lo_u64(0x0000_8020);
    // Enable Counter 0 in all modes for processor cycles (event 1), Counter 1 disabled.
    let c0_only = pccr::CTE
        | pccr::EXL0
        | pccr::K0
        | pccr::S0
        | pccr::U0
        | (pccr::EVENT_PROCESSOR_CYCLES << pccr::EVENT0_SHIFT);
    ee.gpr[5].set_lo_u64(u64::from(c0_only));

    let program = [
        r_type(0x10, 0x04, 1, 25, 0, 0x00), // MTPS r1, 0 -> PCCR = 0x000F_FBFE
        r_type(0x10, 0x00, 6, 25, 0, 0x04), // MFPS r6, 2 -> reads PCCR (any specifier)
        r_type(0x10, 0x04, 4, 25, 0, 0x02), // MTPS r4, 1 -> no-op (non-zero specifier)
        r_type(0x10, 0x00, 7, 25, 0, 0x00), // MFPS r7, 0 -> still 0x000F_FBFE
        r_type(0x10, 0x04, 2, 25, 0, 0x05), // MTPC r2, 2 (even -> PCR0)
        r_type(0x10, 0x04, 3, 25, 0, 0x07), // MTPC r3, 3 (odd -> PCR1)
        r_type(0x10, 0x00, 8, 25, 0, 0x01), // MFPC r8, 0 (even -> PCR0)
        r_type(0x10, 0x00, 9, 25, 0, 0x03), // MFPC r9, 1 (odd -> PCR1)
        r_type(0x10, 0x04, 5, 25, 0, 0x00), // MTPS r5, 0 -> enable PCR0 cycle counting
        0,                                  // NOP (1 cycle)
        0,                                  // NOP (1 cycle)
        r_type(0x10, 0x00, 10, 25, 0, 0x01), // MFPC r10, 0 -> PCR0 incremented
        r_type(0x10, 0x00, 11, 25, 0, 0x03), // MFPC r11, 1 -> PCR1 unchanged
    ];
    bus.write_code(0, &program);
    for _ in 0..program.len() {
        ee.step(&mut bus);
    }

    assert_eq!(ee.gpr[6].lo, 0x000F_FBFE);
    assert_eq!(ee.gpr[7].lo, 0x000F_FBFE);
    assert_eq!(ee.gpr[8].lo, 0x1111_1111);
    assert_eq!(ee.gpr[9].lo, 0x2222_2222);
    assert!(ee.gpr[10].lo > 0x1111_1111, "PCR0 must advance when CTE + mode + event=1");
    assert_eq!(ee.gpr[11].lo, 0x2222_2222, "PCR1 must stay unchanged when mode bits are 0");
}

#[test]
fn cop1_bc1t_vs_bc1tl_and_beq_delay_slot_branch_chains_match_ps2autotests() {
    // Source: `ps2autotests` (`97469ff`) `tests/cpu/ee_fpu/branchdelay.elf`
    // (`bc1t` -> 4, `bc1tl` -> 2) and `tests/cpu/ee/branchdelay.elf` (`beq` -> 2).
    let run_chain = |cond_insn: u32, branch: fn(u16) -> u32| -> u64 {
        let mut ee = ee_in_kseg1();
        let mut bus = TestBus::new(0x1000);
        let program = [
            cond_insn,             // 0x00: set FCR31.C (or NOP)
            branch(4),             // 0x04: branch -> target1 (0x18)
            branch(6),             // 0x08: branch -> target2 (0x24)
            branch(8),             // 0x0C: branch -> target3 (0x30)
            branch(10),            // 0x10: branch -> target4 (0x3C)
            0,                     // 0x14: NOP
            i_type(0x09, 0, 1, 1), // 0x18 (target1): ADDIU r1, r0, 1
            j_type(0x02, 18),      // 0x1C: J skip (0x48)
            0,                     // 0x20: NOP
            i_type(0x09, 0, 1, 2), // 0x24 (target2): ADDIU r1, r0, 2
            j_type(0x02, 18),      // 0x28: J skip (0x48)
            0,                     // 0x2C: NOP
            i_type(0x09, 0, 1, 3), // 0x30 (target3): ADDIU r1, r0, 3
            j_type(0x02, 18),      // 0x34: J skip (0x48)
            0,                     // 0x38: NOP
            i_type(0x09, 0, 1, 4), // 0x3C (target4): ADDIU r1, r0, 4
            j_type(0x02, 18),      // 0x40: J skip (0x48)
            0,                     // 0x44: NOP
            0,                     // 0x48 (skip): NOP
        ];
        bus.write_code(0, &program);
        for _ in 0..16 {
            if ee.pc == 0xA000_0048 {
                break;
            }
            ee.step(&mut bus);
        }
        assert_eq!(ee.pc, 0xA000_0048);
        ee.gpr[1].lo
    };

    let c_eq_s = r_type(0x11, 0x10, 0, 0, 0, 0x32); // C.EQ.S f0, f0 -> C = 1
    let c_f_s = r_type(0x11, 0x10, 0, 0, 0, 0x30); // C.F.S  f0, f0 -> C = 0

    // 4-chained taken BC1T / BC1F supersede outer pending redirects and reach target4.
    assert_eq!(run_chain(c_eq_s, |off| i_type(0x11, 0x08, 0x01, off)), 4);
    assert_eq!(run_chain(c_f_s, |off| i_type(0x11, 0x08, 0x00, off)), 4);

    // 4-chained taken BC1TL / BC1FL and integer BEQ reach target2.
    assert_eq!(run_chain(c_eq_s, |off| i_type(0x11, 0x08, 0x03, off)), 2);
    assert_eq!(run_chain(c_f_s, |off| i_type(0x11, 0x08, 0x02, off)), 2);
    assert_eq!(run_chain(0, |off| i_type(0x04, 0, 0, off)), 2);

    // A not-taken BC1F inside a taken BC1T's delay slot does not cancel the outer BC1T.
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);
    let program = [
        c_eq_s,                      // 0x00: C.EQ.S f0, f0 -> C = 1
        i_type(0x11, 0x08, 0x01, 2), // 0x04: BC1T +2 -> 0x10 (taken)
        i_type(0x11, 0x08, 0x00, 4), // 0x08: BC1F +4 -> 0x1C (not taken)
        i_type(0x09, 0, 1, 99),      // 0x0C: skipped
        i_type(0x09, 0, 1, 1),       // 0x10: target of BC1T
    ];
    bus.write_code(0, &program);
    for _ in 0..4 {
        ee.step(&mut bus);
    }
    assert_eq!(ee.gpr[1].lo, 1);
    assert_eq!(ee.pc, 0xA000_0014);
}

#[test]
fn scratchpad_tlb_entry_maps_full_16kb_window_even_with_4kb_pagemask() {
    // Source: TX79 / EE Core User's Manual (TLB EntryLo0.S = 1 maps the fixed
    // 16 KB scratchpad RAM at VPN2 regardless of PageMask).
    let mut ee = ee_in_kseg1();
    let mut bus = TestBus::new(0x1000);

    // Install entry 0 at 0x7000_0000 with PageMask = 0 (4 KB), EntryLo0.S = 1,
    // EntryLo0 valid + dirty + global, and EntryLo1 invalid.
    ee.cop0.write_reg(cop0::reg::INDEX, 0);
    ee.cop0.write_reg(cop0::reg::PAGE_MASK, 0);
    ee.cop0.write_reg(cop0::reg::ENTRY_HI, 0x7000_0000);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO0, 0x8000_0000 | (1 << 2) | (1 << 1) | 1);
    ee.cop0.write_reg(cop0::reg::ENTRY_LO1, 1);
    ee.cop0.tlbwi();

    // Write and read back at 0x7000_3FE0 (beyond the 8 KB dual-page span of
    // PageMask=0, but within the 16 KB scratchpad window).
    ee.gpr[1].set_lo_u64(0x7000_3FE0);
    ee.gpr[2].set_lo_u64(0xCAFE_BABE);
    ee.gpr[4].set_lo_u64(0x7000_4000); // just past 16 KB -> must miss TLB
    bus.write_code(
        0,
        &[
            i_type(0x2B, 1, 2, 0), // SW r2, 0(r1)
            i_type(0x23, 1, 3, 0), // LW r3, 0(r1)
            i_type(0x23, 4, 5, 0), // LW r5, 0(r4) -> TLB Refill
        ],
    );

    ee.step(&mut bus);
    ee.step(&mut bus);
    assert_eq!(ee.gpr[3].lo, 0xFFFF_FFFF_CAFE_BABE);
    assert_eq!(
        u32::from_le_bytes([
            bus.scratchpad[0x3FE0],
            bus.scratchpad[0x3FE1],
            bus.scratchpad[0x3FE2],
            bus.scratchpad[0x3FE3],
        ]),
        0xCAFE_BABE
    );

    ee.step(&mut bus);
    assert_eq!(ee.pc, 0x8000_0000, "0x7000_4000 must miss the 16 KB scratchpad window");
    assert_eq!(
        (ee.cop0.cause & cause::EXC_CODE_MASK) >> cause::EXC_CODE_SHIFT,
        ExcCode::TlbLoad as u32
    );
    assert_eq!(ee.cop0.bad_vaddr, 0x7000_4000);
}

#[test]
fn tick_random_n_and_idle_loop_skip_match_single_stepping() {
    // Verify O(1) `tick_random_n` matches repeated `tick_random` for every wired bound.
    for wired in [0u32, 1, 7, 31, 46, 47, 50] {
        for initial in [0u32, 1, 7, 25, 47, 63] {
            for n in [0u64, 1, 2, 3, 47, 48, 49, 137, 1000] {
                let mut stepped = cop0::Cop0::new();
                stepped.wired = wired;
                stepped.random = initial;
                for _ in 0..n {
                    stepped.tick_random();
                }
                let mut fast = cop0::Cop0::new();
                fast.wired = wired;
                fast.random = initial;
                fast.tick_random_n(n);
                assert_eq!(
                    fast.random, stepped.random,
                    "tick_random_n mismatch for wired={wired} initial={initial} n={n}"
                );
            }
        }
    }

    // Verify `run_slice` idle-loop skip matches single-stepping bit-for-bit across
    // both even/odd limits and COP0 Count==Compare timer expiration.
    struct FastRamBus {
        ram: Vec<u8>,
        sp: [u8; 0x4000],
    }
    impl Device for FastRamBus {
        fn read8(&mut self, o: u32, _: Cycle) -> (u8, Cost) {
            (self.ram.get(o as usize).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, o: u32, _: Cycle) -> (u16, Cost) {
            let i = o as usize;
            (u16::from_le_bytes([self.ram[i], self.ram[i + 1]]), 0)
        }
        fn read32(&mut self, o: u32, _: Cycle) -> (u32, Cost) {
            let i = o as usize;
            (
                u32::from_le_bytes([
                    self.ram[i],
                    self.ram[i + 1],
                    self.ram[i + 2],
                    self.ram[i + 3],
                ]),
                0,
            )
        }
        fn read64(&mut self, o: u32, _: Cycle) -> (u64, Cost) {
            let i = o as usize;
            (u64::from_le_bytes(self.ram[i..i + 8].try_into().unwrap()), 0)
        }
        fn read128(&mut self, o: u32, _: Cycle) -> (u128, Cost) {
            let i = o as usize;
            (u128::from_le_bytes(self.ram[i..i + 16].try_into().unwrap()), 0)
        }
        fn write8(&mut self, o: u32, v: u8, _: Cycle) -> Cost {
            self.ram[o as usize] = v;
            0
        }
        fn write16(&mut self, o: u32, v: u16, _: Cycle) -> Cost {
            self.ram[o as usize..o as usize + 2].copy_from_slice(&v.to_le_bytes());
            0
        }
        fn write32(&mut self, o: u32, v: u32, _: Cycle) -> Cost {
            self.ram[o as usize..o as usize + 4].copy_from_slice(&v.to_le_bytes());
            0
        }
        fn write64(&mut self, o: u32, v: u64, _: Cycle) -> Cost {
            self.ram[o as usize..o as usize + 8].copy_from_slice(&v.to_le_bytes());
            0
        }
        fn write128(&mut self, o: u32, v: u128, _: Cycle) -> Cost {
            self.ram[o as usize..o as usize + 16].copy_from_slice(&v.to_le_bytes());
            0
        }
    }
    impl EeBus for FastRamBus {
        fn scratchpad(&mut self, _: Cycle) -> &mut [u8] {
            &mut self.sp
        }
        fn fast_ram(&self) -> Option<&[u8]> {
            Some(&self.ram)
        }
        fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
            Some(&mut self.ram)
        }
    }

    for (limit, compare) in [(256u64, 500u32), (255, 500), (256, 100), (256, 101)] {
        let mut bus = FastRamBus { ram: vec![0; 0x10000], sp: [0; 0x4000] };
        // `beq $zero, $zero, -1; nop` at 0x8000_0000.
        bus.ram[0..4].copy_from_slice(&0x1000_FFFFu32.to_le_bytes());
        bus.ram[4..8].copy_from_slice(&0u32.to_le_bytes());

        let mut base = Ee::new();
        base.pc = 0x8000_0000;
        base.next_pc = 0x8000_0004;
        base.cop0.status = status::IE | status::EIE | status::IM_TIMER;
        base.cop0.wired = 5;
        base.cop0.timer.write_compare(compare);
        let mut fast = base.clone();

        while base.at < limit {
            base.step(&mut bus);
        }
        fast.run_slice(limit, u32::MAX, u32::MAX, &mut bus, |_, _| limit);
        assert_eq!(fast, base, "run_slice diverged for limit={limit} compare={compare}");
    }
}

/// FFFFFFFFh stands for "no stop address", and is still an address that a program can jump to.
#[test]
fn run_slice_does_not_stop_at_ffffffff() {
    let mut bus = TestBus::new(0x1000);
    // addiu v0, zero, -1; jr v0; nop
    bus.write_code(0, &[0x2402_FFFF, 0x0040_0008, 0]);
    let mut stepped = Ee::new();
    stepped.cop0.status = 0;
    stepped.pc = 0x8000_0000;
    stepped.next_pc = 0x8000_0004;
    let mut run = stepped.clone();
    while stepped.at < 40 {
        stepped.step(&mut bus);
    }
    run.run_slice(40, u32::MAX, u32::MAX, &mut bus, |_, _| 40);
    assert_eq!(run, stepped);
}

#[test]
fn fast_ram_flags_sets_ucab_when_first_mb_is_unmapped() {
    use crate::cop0::{AccessKind, Cop0};

    let mut cop0 = Cop0::new();
    cop0.status = 0; // ERL = 0, TLB active

    // Install PS2 BIOS UCAB layout:
    // - 0x3000_0000..0x300F_FFFF (1 MiB) invalid (V = 0), 0x3010_0000..0x301F_FFFF valid (V = 1, D = 1)
    // - 0x3020_0000..0x31FF_FFFF (30 MiB) valid 1:1 mapped to physical 0x0020_0000..0x01FF_FFFF.
    let write_pair =
        |cop0: &mut Cop0, idx: u32, va: u32, pfn0: u32, v0: bool, pfn1: u32, mask: u32| {
            cop0.index = idx;
            cop0.page_mask = mask << 13;
            cop0.entry_hi = va & !0x1FFF;
            cop0.entry_lo0 = (pfn0 << 6) | (u32::from(v0) << 1) | (1 << 2) | 1; // D=1, G=1
            cop0.entry_lo1 = (pfn1 << 6) | (1 << 1) | (1 << 2) | 1; // V=1, D=1, G=1
            cop0.tlbwi();
        };
    // 1 MiB page pairs (mask = 0x0FF, 2 MiB aligned): 0x3000_0000..0x307F_FFFF.
    write_pair(&mut cop0, 0, 0x3000_0000, 0x0000, false, 0x0100, 0x00FF);
    write_pair(&mut cop0, 1, 0x3020_0000, 0x0200, true, 0x0300, 0x00FF);
    write_pair(&mut cop0, 2, 0x3040_0000, 0x0400, true, 0x0500, 0x00FF);
    write_pair(&mut cop0, 3, 0x3060_0000, 0x0600, true, 0x0700, 0x00FF);
    // 4 MiB page pairs (mask = 0x3FF, 8 MiB aligned): 0x3080_0000..0x31FF_FFFF.
    write_pair(&mut cop0, 4, 0x3080_0000, 0x0800, true, 0x0C00, 0x03FF);
    write_pair(&mut cop0, 5, 0x3100_0000, 0x1000, true, 0x1400, 0x03FF);
    write_pair(&mut cop0, 6, 0x3180_0000, 0x1800, true, 0x1C00, 0x03FF);

    assert_ne!(
        cop0.fast_ram_flags() & 0x10,
        0,
        "FAST_UCAB_RAM must be set when 0x3010_0000..0x3200_0000 is mapped 1:1 even with 0x3000_0000 unmapped"
    );
    assert!(
        cop0.translate_with_writable(0x3000_0000, AccessKind::Load).is_err(),
        "0x3000_0000 must still fault in TLB"
    );

    // A sub-1 MiB override inside 0x3000_0000..0x300F_FFFF must NOT clear FAST_UCAB_RAM.
    write_pair(&mut cop0, 7, 0x3000_4000, 0x0010, true, 0x0011, 0);
    assert_ne!(cop0.fast_ram_flags() & 0x10, 0);

    // A sub-1 MiB override inside 0x3010_0000..0x3200_0000 MUST clear FAST_UCAB_RAM.
    write_pair(&mut cop0, 8, 0x3010_4000, 0x0020, true, 0x0021, 0);
    assert_eq!(cop0.fast_ram_flags() & 0x10, 0);
}
