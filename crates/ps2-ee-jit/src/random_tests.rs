//! Random programs, compiled and interpreted, compared at random stops.
//!
//! `PS2_EE_RANDOM_PROGRAMS=N` runs N programs, and `PS2_EE_RANDOM_SEED=S` starts at seed S.

use ps2_ee::Ee;
use ps2_ee::cop0::status;
use ps2_ee::decode::{op, regimm, special};
use ps2_ee::reg::Reg128;
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device, EeBus};
use ps2_types::cop2::Cop2Outcome;

use crate::EeJit;

const RAM_LEN: usize = 32 << 20;
const CODE: u32 = 0x0010_0000;
const DATA: u32 = 0x0020_0000;
const PROGRAM_LEN: usize = 96;
/// Registers that hold addresses. Programs only move them by small steps.
const BASES: [u32; 6] = [16, 17, 18, 19, 20, 21];

pub struct Bus {
    pub ram: Vec<u8>,
    scratchpad: Vec<u8>,
    /// Compiled code can use the scratchpad without a call, as no DMA uses it.
    direct: bool,
    /// Pages written through the bus, which is how the interpreter writes.
    dirty: [u64; 128],
}

impl Bus {
    pub fn new() -> Self {
        Self { ram: vec![0; RAM_LEN], scratchpad: vec![0; 0x4000], direct: false, dirty: [0; 128] }
    }

    pub fn write_words(&mut self, at: u32, words: &[u32]) {
        for (n, w) in words.iter().enumerate() {
            let at = at as usize + n * 4;
            self.ram[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn get<const N: usize>(&self, at: u32) -> [u8; N] {
        let at = at as usize;
        self.ram.get(at..at + N).map_or([0; N], |b| b.try_into().unwrap())
    }

    pub fn put(&mut self, at: u32, bytes: &[u8]) {
        let at = at as usize;
        if let Some(to) = self.ram.get_mut(at..at + bytes.len()) {
            to.copy_from_slice(bytes);
            self.dirty[at >> 18] |= 1 << ((at >> 12) & 63);
        }
    }
}

impl Device for Bus {
    fn read8(&mut self, at: u32, _now: Cycle) -> (u8, Cost) {
        (self.get::<1>(at)[0], 0)
    }
    fn read16(&mut self, at: u32, _now: Cycle) -> (u16, Cost) {
        (u16::from_le_bytes(self.get(at)), 0)
    }
    fn read32(&mut self, at: u32, _now: Cycle) -> (u32, Cost) {
        (u32::from_le_bytes(self.get(at)), 0)
    }
    fn read64(&mut self, at: u32, _now: Cycle) -> (u64, Cost) {
        (u64::from_le_bytes(self.get(at)), 0)
    }
    fn read128(&mut self, at: u32, _now: Cycle) -> (u128, Cost) {
        (u128::from_le_bytes(self.get(at)), 0)
    }
    fn write8(&mut self, at: u32, v: u8, _now: Cycle) -> Cost {
        self.put(at, &[v]);
        0
    }
    fn write16(&mut self, at: u32, v: u16, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes());
        0
    }
    fn write32(&mut self, at: u32, v: u32, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes());
        0
    }
    fn write64(&mut self, at: u32, v: u64, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes());
        0
    }
    fn write128(&mut self, at: u32, v: u128, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes());
        0
    }
}

impl EeBus for Bus {
    fn scratchpad(&mut self, _now: Cycle) -> &mut [u8] {
        &mut self.scratchpad
    }
    fn fast_scratchpad_mut(&mut self) -> Option<&mut [u8]> {
        self.direct.then_some(&mut self.scratchpad[..])
    }
    fn exec_cop2(&mut self, _word: u32, _rt: [u32; 4], _now: Cycle) -> Cop2Outcome {
        Cop2Outcome::Completed
    }
    fn lqc2(&mut self, _ft: u8, _value: [u32; 4], _now: Cycle) {}
    fn sqc2(&mut self, _ft: u8, _now: Cycle) -> [u32; 4] {
        [0; 4]
    }
    fn has_dirty_ram_pages(&self) -> bool {
        self.dirty.iter().any(|&w| w != 0)
    }
    fn dirty_ram_summary(&self) -> [u64; 2] {
        let mut summary = [0; 2];
        for (n, _) in self.dirty.iter().enumerate().filter(|&(_, &w)| w != 0) {
            summary[n >> 6] |= 1 << (n & 63);
        }
        summary
    }
    fn clear_dirty_ram_pages(&mut self) {
        self.dirty.fill(0);
    }
    fn take_dirty_ram_pages(&mut self, out: &mut [u64; 128]) -> bool {
        *out = std::mem::replace(&mut self.dirty, [0; 128]);
        out.iter().any(|&w| w != 0)
    }
    fn fast_ram(&self) -> Option<&[u8]> {
        Some(&self.ram)
    }
    fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
        Some(&mut self.ram)
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u32 {
        (self.next() % n) as u32
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
    /// A register to write: 0 and 1 to 9, so that values meet again soon.
    fn reg(&mut self) -> u32 {
        self.below(10)
    }
    /// A register to read, now and then one that holds an address.
    fn source(&mut self) -> u32 {
        if self.below(8) == 0 { self.pick(&BASES) } else { self.reg() }
    }
}

pub fn i_type(op: u8, rs: u32, rt: u32, imm: u32) -> u32 {
    (u32::from(op) << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}

pub fn r_type(op: u8, rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
    (u32::from(op) << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}

fn load_or_store(r: &mut Rng) -> u32 {
    const OPS: [(u8, u32); 26] = [
        (op::LB, 1),
        (op::LBU, 1),
        (op::LH, 2),
        (op::LHU, 2),
        (op::LW, 4),
        (op::LW, 4),
        (op::LWU, 4),
        (op::LD, 8),
        (op::LQ, 16),
        (op::LWC1, 4),
        (op::LQC2, 16),
        (op::SQC2, 16),
        (op::LWL, 1),
        (op::LWR, 1),
        (op::LDL, 1),
        (op::LDR, 1),
        (op::SB, 1),
        (op::SH, 2),
        (op::SW, 4),
        (op::SW, 4),
        (op::SD, 8),
        (op::SQ, 16),
        (op::SWC1, 4),
        (op::SWL, 1),
        (op::SWR, 1),
        (op::SDL, 1),
    ];
    let (o, size) = r.pick(&OPS);
    let mut offset = r.below(256) / size * size;
    if r.below(60) == 0 {
        offset += 1;
    }
    if r.below(4) == 0 {
        offset = offset.wrapping_neg();
    }
    i_type(o, r.pick(&BASES), r.reg(), offset)
}

/// Any instruction but a branch.
fn plain(r: &mut Rng) -> u32 {
    use special as s;
    match r.below(20) {
        0 => 0,
        1..=5 => {
            const OPS: [u8; 10] = [
                op::ADDIU,
                op::ADDIU,
                op::DADDIU,
                op::ADDI,
                op::SLTI,
                op::SLTIU,
                op::ANDI,
                op::ORI,
                op::XORI,
                op::LUI,
            ];
            let imm = if r.below(3) == 0 { r.next() as u32 } else { r.below(16) };
            i_type(r.pick(&OPS), r.source(), r.reg(), imm)
        }
        6..=9 => {
            const FUNCTS: [u8; 24] = [
                s::SLL,
                s::SRL,
                s::SRA,
                s::SLLV,
                s::SRLV,
                s::SRAV,
                s::DSLL,
                s::DSRL32,
                s::DSRA32,
                s::DSLLV,
                s::DSRAV,
                s::ADD,
                s::ADDU,
                s::SUBU,
                s::DADDU,
                s::DSUBU,
                s::AND,
                s::OR,
                s::XOR,
                s::NOR,
                s::SLT,
                s::SLTU,
                s::MOVZ,
                s::MOVN,
            ];
            let f = u32::from(r.pick(&FUNCTS));
            r_type(op::SPECIAL, r.source(), r.source(), r.reg(), r.below(32), f)
        }
        10 => {
            const FUNCTS: [u8; 8] =
                [s::MULT, s::MULTU, s::DIV, s::DIVU, s::MFHI, s::MFLO, s::MTHI, s::MTLO];
            let f = u32::from(r.pick(&FUNCTS));
            r_type(op::SPECIAL, r.reg(), r.reg(), r.reg(), 0, f)
        }
        11..=16 => load_or_store(r),
        17 | 18 => {
            let f = r.pick(&[0x08, 0x28, 0x09, 0x29, 0x18, 0x1A, 0x10, 0x12, 0x34, 0x36, 0x37]);
            r_type(op::MMI, r.source(), r.source(), r.reg(), r.below(32), f)
        }
        _ => {
            let f = r.pick(&[0, 1, 2, 3, 4, 5, 6, 7, 0x18, 0x1A, 0x1C, 0x24, 0x32, 0x34, 0x36]);
            let fmt = if r.below(5) == 0 { r.pick(&[0, 4]) } else { 0x10 };
            let f = if fmt == 0x10 { f } else { 0 };
            r_type(op::COP1, fmt, r.reg(), r.below(8), r.below(8), f)
        }
    }
}

/// A branch or jump from word `at` to another word of the program.
fn branch(r: &mut Rng, at: usize, base: u32) -> u32 {
    let near = at.saturating_sub(12) as u64;
    let to = (near + u64::from(r.below(24))).min(PROGRAM_LEN as u64 - 1);
    let offset = (to as i64 - (at as i64 + 1)) as u32;
    let target = ((base & 0x0FFF_FFFF) >> 2) + to as u32;
    match r.below(12) {
        0 => (u32::from(op::J) << 26) | target,
        1 => (u32::from(op::JAL) << 26) | target,
        // Goes to where a `JAL` before it came from, or to the start.
        2 => r_type(op::SPECIAL, 31, 0, 0, 0, u32::from(special::JR)),
        3 => {
            let sub = r.pick(&[
                regimm::BLTZ,
                regimm::BGEZ,
                regimm::BLTZL,
                regimm::BGEZL,
                regimm::BLTZAL,
                regimm::BGEZAL,
            ]);
            i_type(op::REGIMM, r.source(), sub as u32, offset)
        }
        4 => i_type(r.pick(&[op::BLEZ, op::BGTZ, op::BLEZL, op::BGTZL]), r.source(), 0, offset),
        5 => i_type(op::COP1, 8, r.below(4), offset),
        _ => {
            let o = r.pick(&[op::BEQ, op::BNE, op::BNE, op::BEQL, op::BNEL]);
            i_type(o, r.source(), if r.below(3) == 0 { 0 } else { r.source() }, offset)
        }
    }
}

fn program(r: &mut Rng, base: u32) -> Vec<u32> {
    let density = 4 + u64::from(r.below(12));
    let mut words = Vec::with_capacity(PROGRAM_LEN);
    while words.len() < PROGRAM_LEN - 2 {
        if r.below(density) == 0 {
            words.push(branch(r, words.len(), base));
        }
        words.push(plain(r));
        if r.below(16) == 0 {
            let at = r.pick(&BASES);
            words.push(i_type(
                op::ADDIU,
                at,
                at,
                r.pick(&[4, 16, 64, -16i32 as u32, -64i32 as u32]),
            ));
        }
    }
    words.truncate(PROGRAM_LEN - 2);
    words.push((u32::from(op::J) << 26) | ((base & 0x0FFF_FFFF) >> 2));
    words.push(0);
    words
}

/// Main RAM at 0, uncached at 2000_0000h and 3000_0000h, and the scratchpad at 7000_0000h.
pub fn map_memory(ee: &mut Ee) {
    const PAGE_16M: u32 = 0x01FF_E000;
    for (n, (at, cache)) in [(0, 3), (0x2000_0000, 2), (0x3000_0000, 7)].into_iter().enumerate() {
        ee.cop0.index = n as u32;
        ee.cop0.page_mask = PAGE_16M;
        ee.cop0.entry_hi = at;
        ee.cop0.entry_lo0 = (cache << 3) | 7;
        ee.cop0.entry_lo1 = (0x1000 << 6) | (cache << 3) | 7;
        ee.cop0.tlbwi();
    }
    ee.cop0.index = 3;
    ee.cop0.page_mask = 0;
    ee.cop0.entry_hi = 0x7000_0000;
    ee.cop0.entry_lo0 = 0x8000_001F;
    ee.cop0.entry_lo1 = 0x1F;
    ee.cop0.tlbwi();
}

fn compare(j: &Ee, i: &Ee, what: &str) {
    assert_eq!(
        (j.at, j.pc, j.next_pc, j.in_delay_slot),
        (i.at, i.pc, i.next_pc, i.in_delay_slot),
        "position: {what}"
    );
    for n in 0..32 {
        assert_eq!(j.gpr[n], i.gpr[n], "register {n}: {what}");
    }
    assert_eq!(
        (j.hi, j.lo, j.hi1, j.lo1, j.sa),
        (i.hi, i.lo, i.hi1, i.lo1, i.sa),
        "HI, LO: {what}"
    );
    assert_eq!(j.cop1, i.cop1, "COP1: {what}");
    assert_eq!(j.cop0, i.cop0, "COP0: {what}");
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
fn random_programs_match_the_interpreter() {
    // Every exception skips its instruction: MFC0 k0,EPC; ADDIU k0,k0,4; MTC0 k0,EPC; ERET.
    let skip = [0x401A_7000, 0x275A_0004, 0x409A_7000, 0x4200_0018, 0];
    let (mut bus_i, mut bus_j) = (Bus::new(), Bus::new());
    let first = setting("PS2_EE_RANDOM_SEED", 1);
    let programs = setting("PS2_EE_RANDOM_PROGRAMS", 400);
    let (mut compiled, mut refused) = (0, 0);
    for seed in first..first + programs {
        let r = &mut Rng(seed);
        let mode = r.below(4);
        let kernel_code = mode == 1 || r.below(2) == 0;
        let base = if kernel_code { 0x8000_0000 | CODE } else { CODE };
        let words = program(r, base);
        bus_j.direct = r.below(2) == 0;
        let mut data = vec![0u8; 0x1000];
        data.iter_mut().for_each(|b| *b = r.next() as u8);
        for bus in [&mut bus_i, &mut bus_j] {
            for vector in [0, 0x180, 0x200] {
                bus.write_words(vector, &skip);
            }
            bus.write_words(CODE, &words);
            bus.ram[DATA as usize..DATA as usize + 0x1000].copy_from_slice(&data);
            bus.ram[CODE as usize + 0x200..CODE as usize + 0x1000].copy_from_slice(&data[0x200..]);
            bus.scratchpad[..0x1000].copy_from_slice(&data);
            bus.ram[RAM_LEN - 0x1000..].copy_from_slice(&data);
        }

        let mut i = Ee::new();
        map_memory(&mut i);
        i.cop0.status = status::CU0 | status::CU1 | if r.below(2) == 0 { status::CU2 } else { 0 };
        match mode {
            // User addresses are not mapped.
            1 => {
                for entry in 0..3 {
                    i.cop0.index = entry;
                    i.cop0.entry_hi = 0x4000_0000 + (entry << 13);
                    i.cop0.entry_lo0 = 1;
                    i.cop0.entry_lo1 = 1;
                    i.cop0.tlbwi();
                }
            }
            2 => i.cop0.status |= status::ERL,
            _ => {}
        }
        for register in &mut i.gpr[1..10] {
            let v = r.next();
            let v = if r.below(2) == 0 { v as i32 as i64 as u64 } else { v };
            let v = if r.below(3) == 0 { u64::from(r.below(4)) } else { v };
            *register = Reg128::from_u64(v);
        }
        let near_code = 0x600 + r.below(0x40) * 4;
        // The last one is code when the program changes itself.
        let own_code = if r.below(4) == 0 { 0x80 } else { 0x800 };
        let bases = [
            DATA + 0x400,
            0x8000_0000 | (DATA + 0x500),
            0x7000_0400,
            0x2000_0000 | (DATA + 0x600),
            0x8000_0000 | (CODE + near_code),
            (base & 0x8000_0000) | (CODE + own_code),
        ];
        for (n, at) in BASES.into_iter().zip(bases) {
            i.gpr[n as usize] = Reg128::from_u64(at as i32 as i64 as u64);
        }
        // The first and last bytes of RAM, an odd word, and a register that is no address as
        // a whole.
        if r.below(3) == 0 {
            let end = RAM_LEN as u64 - 0x40;
            let odd = u64::from(DATA + 0x404);
            let kseg0 = 0xFFFF_FFFF_8000_0000;
            let edges = [0x40, end, odd, kseg0 | 0x40, kseg0 | end, kseg0 | odd, 1 << 32 | odd];
            i.gpr[r.pick(&BASES) as usize] = Reg128::from_u64(r.pick(&edges));
        }
        i.gpr[31] = Reg128::from_u64(base as i32 as i64 as u64);
        i.pc = base;
        i.next_pc = base + 4;
        let mut j = i.clone();
        // Little room, so that the code memory is filled more than once.
        let mut jit = EeJit::with_code_parts(2, 64 * 1024).expect("EeJit initializes");

        let mut stop = 0;
        while stop < 4000 {
            stop += 1 + u64::from(if r.below(3) == 0 { r.below(12) } else { r.below(700) });
            i.run_slice(stop, u32::MAX, u32::MAX, &mut bus_i, |_, _| stop);
            jit.run_slice(&mut j, stop, u32::MAX, u32::MAX, &mut bus_j, |_, _| stop);
            let what = format!("seed {seed}, mode {mode}, cycle {stop}");
            compare(&j, &i, &what);
            for at in [0, CODE as usize, DATA as usize, RAM_LEN - 0x1000] {
                assert!(bus_j.ram[at..at + 0x1000] == bus_i.ram[at..at + 0x1000], "RAM: {what}");
            }
            assert!(bus_j.scratchpad == bus_i.scratchpad, "scratchpad: {what}");
        }
        compiled += u64::from(jit.stats().entries > 0);
        refused += jit.stats().groups_refused;
    }
    // A program can fault at once and never come back.
    assert!(compiled * 10 >= programs * 9, "{compiled} of {programs} programs were compiled");
    // Only x86-64 has one test for the accesses through one base register.
    let groups = cfg!(target_arch = "x86_64");
    assert!(programs < 100 || !groups || refused > 0, "no group was refused");
}

/// A float for the FPU, often at a distance from `near` where the host's sum changes its way.
fn float(r: &mut Rng, near: u32) -> u32 {
    let exponent = match r.below(4) {
        0 => r.pick(&[0, 1, 2, 24, 126, 127, 128, 253, 254, 255]),
        1 => r.below(256),
        _ => {
            let by = r.pick(&[0, 1, 2, 23, 24, 25, 61, 62, 63, 64, 65, 66, 127, 128, 192, 200]);
            let near = near >> 23 & 0xFF;
            if r.below(2) == 0 { (near + by).min(255) } else { near.saturating_sub(by) }
        }
    };
    let fraction = match r.below(3) {
        0 => r.pick(&[0, 1, 2, 3, 0x40_0000, 0x40_0002, 0x7F_FFFE, 0x7F_FFFF]),
        _ => r.next() as u32 & 0x7F_FFFF,
    };
    (r.below(2) << 31) | (exponent << 23) | fraction
}

/// The FPU's sums are those of the VUs. Their limits differ: exponent 255 is a number here.
#[test]
fn fpu_sums_match_the_vus() {
    let r = &mut Rng(1);
    let mut far = 0;
    for _ in 0..200_000 {
        let (distance, fraction) = (r.below(254), r.next() as u32 & 0x7F_FFFF);
        let small = 1 + r.below(u64::from(254 - distance));
        let a = (r.below(2) << 31) | ((small + distance) << 23) | fraction;
        let b = (r.below(2) << 31) | (small << 23) | (r.next() as u32 & 0x7F_FFFF);
        for (a, b) in [(a, b), (b, a)] {
            let (sum, over, under) = ps2_ee::cop1::add_with_flags(a, b);
            if !over && !under && sum >> 23 & 0xFF != 255 {
                assert_eq!(sum, ps2_vu::float::ps2_add(a, b).0, "{a:08X} {b:08X}");
                far += u32::from(distance > 24);
            }
        }
    }
    assert!(far > 100_000);
}

/// Each operation of the FPU's adder and multiplier on operands from a table.
#[test]
fn fpu_operations_match_the_interpreter() {
    const ROWS: usize = 512;
    const OPERATIONS: [u32; 19] = [
        0, 1, 2, 0x18, 0x19, 0x1A, 0x1C, 0x1D, 0x1E, 0x1F, 0x24, 0x28, 0x29, 0x32, 0x34, 0x36, 5,
        6, 7,
    ];
    let fpu = |f, fd, fs, ft| r_type(op::COP1, 0x10, ft, fs, fd, f);
    let (mut bus_i, mut bus_j) = (Bus::new(), Bus::new());
    let first = setting("PS2_EE_RANDOM_SEED", 1);
    let programs = setting("PS2_EE_RANDOM_PROGRAMS", 400);
    for seed in first..first + programs {
        let r = &mut Rng(seed);
        let f = OPERATIONS[seed as usize % OPERATIONS.len()];
        let fd = 1 + r.below(3);
        let words = [
            i_type(op::LWC1, 16, 1, 0),
            i_type(op::LWC1, 16, 2, 4),
            i_type(op::LWC1, 16, 5, 8),
            i_type(op::LW, 16, 8, 12),
            // The accumulator from f5, f0 being 0.
            fpu(0x18, 0, 5, 0),
            r_type(op::COP1, 6, 8, 31, 0, 0),
            fpu(f, fd, 1, 2),
            r_type(op::COP1, 2, 9, 31, 0, 0),
            // It is read as `f4 = ACC - f0 * f0`, which keeps the sign of a zero.
            fpu(0x1D, 4, 0, 0),
            i_type(op::SW, 17, 9, 0),
            i_type(op::SWC1, 17, fd, 4),
            i_type(op::SWC1, 17, 4, 8),
            i_type(op::ADDIU, 16, 16, 16),
            i_type(op::ADDIU, 17, 17, 16),
            (u32::from(op::J) << 26) | (CODE >> 2),
            0,
        ];
        let mut rows = Vec::with_capacity(ROWS * 4);
        for _ in 0..ROWS {
            let near = r.next() as u32;
            let a = float(r, near);
            let b = match r.below(12) {
                0 => a,
                1 => a ^ (1 << 31),
                _ => float(r, a),
            };
            let product = ps2_ee::cop1::mul(a, b);
            let acc = match r.below(6) {
                0 => product,
                1 => product ^ (1 << 31),
                _ => float(r, product),
            };
            rows.extend([a, b, acc, r.next() as u32]);
        }
        for bus in [&mut bus_i, &mut bus_j] {
            bus.write_words(CODE, &words);
            bus.write_words(DATA, &rows);
        }
        let mut i = Ee::new();
        map_memory(&mut i);
        i.cop0.status = status::CU0 | status::CU1;
        i.gpr[16] = Reg128::from_u64(u64::from(DATA));
        i.gpr[17] = Reg128::from_u64(u64::from(DATA) + 0x1_0000);
        i.pc = CODE;
        i.next_pc = CODE + 4;
        let mut j = i.clone();
        let mut jit = EeJit::with_code_parts(2, 64 * 1024).expect("EeJit initializes");
        let done = u64::from(DATA) + 16 * ROWS as u64;
        while i.gpr[16].lo < done {
            let stop = i.at + 200;
            i.run_slice(stop, u32::MAX, u32::MAX, &mut bus_i, |_, _| stop);
            jit.run_slice(&mut j, stop, u32::MAX, u32::MAX, &mut bus_j, |_, _| stop);
        }
        let results =
            |bus: &Bus, n: usize| -> [u8; 16] { bus.get(DATA + 0x1_0000 + 16 * n as u32) };
        for n in 0..ROWS {
            assert!(
                results(&bus_j, n) == results(&bus_i, n),
                "seed {seed}, operation {f:02X}h to f{fd}, {:08X?}: {:02X?}, interpreted {:02X?}",
                &rows[n * 4..n * 4 + 4],
                results(&bus_j, n),
                results(&bus_i, n)
            );
        }
        compare(&j, &i, &format!("seed {seed}"));
        assert!(jit.stats().entries > 0);
    }
}
