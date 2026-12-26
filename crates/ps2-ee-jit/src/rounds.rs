//! Skipping waits: whole rounds of a program that lead back to where they started.
//!
//! [`Round::prove`] runs a copy of the processor from an address until it is back there, and
//! notes what the round reads before it writes it (its inputs) and what it leaves (its
//! outputs). When it touches nothing but registers and main RAM and leaves its inputs as they
//! were, every further round does the same, until something outside the processor acts. That
//! is at the next event at the earliest. So wherever the inputs are the same again, any number
//! of whole rounds before that event comes down to writing the outputs once.

use ps2_ee::Ee;
use ps2_ee::cop0::{cause, status};
use ps2_ee::decode::{Word, op, regimm, special};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device, EeBus};
use ps2_types::cop2::Cop2Outcome;
use ps2_types::map::SCRATCHPAD_LEN;

/// The longest round that is looked for, in instructions. A proof of a longer one costs more
/// than skipping it saves.
const MAX_STEPS: u32 = 200;
/// Shorter rounds are loops within a block, which skip by themselves.
const MIN_CYCLES: Cycle = 8;
/// Proofs kept for one address.
const MAX_ROUNDS: usize = 4;
/// Addresses at which rounds are looked for.
const MAX_WATCHES: usize = 4;
/// The most instructions that proofs may run at once. One costs as many host instructions as
/// about 80 cycles of compiled code, so proofs take a quarter of what skipping saves.
const MAX_CREDIT: u32 = 1 << 15;
const CYCLES_FOR_CREDIT: Cycle = 320;
/// Of so many slices one is looked at. It adds one instruction of credit.
const SLICES_FOR_LOOK: u32 = 16;

/// A quadword of RAM that a round touches.
#[derive(Clone, Copy)]
struct Quad {
    /// Its address, divided by 16.
    at: u32,
    before: [u8; 16],
    now: [u8; 16],
    /// The bytes that were read before they were written.
    read: u16,
    written: u16,
}

/// The quadwords of one proof. The memory is kept for the next one.
struct Quads {
    list: Vec<Quad>,
    /// An open hash table of places in `list`, with 1 added.
    places: Vec<u16>,
}

impl Quads {
    const PLACES: usize = 1 << 12;
    /// More than this is no wait that is worth it.
    const MOST: usize = Self::PLACES / 2;

    fn new() -> Self {
        Self { list: Vec::new(), places: vec![0; Self::PLACES] }
    }

    fn clear(&mut self) {
        self.list.clear();
        self.places.fill(0);
    }

    /// The place in the hash table of the quadword at `at`, or the free one for it.
    fn place(&self, at: u32) -> usize {
        let mut place = (at.wrapping_mul(0x9E37_79B1) >> 20) as usize;
        while let Some(n) = self.places[place].checked_sub(1) {
            if self.list[usize::from(n)].at == at {
                break;
            }
            place = (place + 1) % Self::PLACES;
        }
        place
    }
}

/// Main RAM as the copy of the processor sees it: what it writes stays here.
struct Trial<'a> {
    ram: &'a [u8],
    quads: &'a mut Quads,
    /// The quadword used last, which is mostly the code.
    last: usize,
    scratchpad: Vec<u8>,
    /// Something other than main RAM was touched.
    outside: bool,
}

impl Trial<'_> {
    fn quad(&mut self, at: u32) -> Option<&mut Quad> {
        let quad = at >> 4;
        if self.quads.list.get(self.last).is_none_or(|q| q.at != quad) {
            let place = self.quads.place(quad);
            if self.quads.places[place] == 0 {
                let from = at as usize & !15;
                let bytes = self.ram.get(from..from + 16);
                let (Some(bytes), true) = (bytes, self.quads.list.len() < Quads::MOST) else {
                    self.outside = true;
                    return None;
                };
                let before = bytes.try_into().expect("16 bytes");
                self.quads.list.push(Quad { at: quad, before, now: before, read: 0, written: 0 });
                self.quads.places[place] = self.quads.list.len() as u16;
            }
            self.last = usize::from(self.quads.places[place]) - 1;
        }
        self.quads.list.get_mut(self.last)
    }

    fn get<const N: usize>(&mut self, at: u32) -> ([u8; N], Cost) {
        let Some(quad) = self.quad(at) else { return ([0; N], 0) };
        let from = at as usize & 15;
        quad.read |= (((1u32 << N) - 1) << from) as u16 & !quad.written;
        (quad.now[from..from + N].try_into().expect("an aligned access"), 0)
    }

    fn put(&mut self, at: u32, bytes: &[u8]) -> Cost {
        if let Some(quad) = self.quad(at) {
            let from = at as usize & 15;
            quad.written |= (((1u32 << bytes.len()) - 1) << from) as u16;
            quad.now[from..from + bytes.len()].copy_from_slice(bytes);
        }
        0
    }
}

impl Device for Trial<'_> {
    fn read8(&mut self, at: u32, _now: Cycle) -> (u8, Cost) {
        let (b, cost) = self.get(at);
        (u8::from_le_bytes(b), cost)
    }
    fn read16(&mut self, at: u32, _now: Cycle) -> (u16, Cost) {
        let (b, cost) = self.get(at);
        (u16::from_le_bytes(b), cost)
    }
    fn read32(&mut self, at: u32, _now: Cycle) -> (u32, Cost) {
        let (b, cost) = self.get(at);
        (u32::from_le_bytes(b), cost)
    }
    fn read64(&mut self, at: u32, _now: Cycle) -> (u64, Cost) {
        let (b, cost) = self.get(at);
        (u64::from_le_bytes(b), cost)
    }
    fn read128(&mut self, at: u32, _now: Cycle) -> (u128, Cost) {
        let (b, cost) = self.get(at);
        (u128::from_le_bytes(b), cost)
    }
    fn write8(&mut self, at: u32, v: u8, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes())
    }
    fn write16(&mut self, at: u32, v: u16, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes())
    }
    fn write32(&mut self, at: u32, v: u32, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes())
    }
    fn write64(&mut self, at: u32, v: u64, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes())
    }
    fn write128(&mut self, at: u32, v: u128, _now: Cycle) -> Cost {
        self.put(at, &v.to_le_bytes())
    }
}

impl EeBus for Trial<'_> {
    fn scratchpad(&mut self, _now: Cycle) -> &mut [u8] {
        self.outside = true;
        self.scratchpad.resize(SCRATCHPAD_LEN as usize, 0);
        &mut self.scratchpad
    }
    fn exec_cop2(&mut self, _word: u32, _rt: [u32; 4], _now: Cycle) -> Cop2Outcome {
        self.outside = true;
        Cop2Outcome::Completed
    }
    fn lqc2(&mut self, _ft: u8, _value: [u32; 4], _now: Cycle) {
        self.outside = true;
    }
    fn sqc2(&mut self, _ft: u8, _now: Cycle) -> [u32; 4] {
        self.outside = true;
        [0; 4]
    }
}

/// Whether a COP0 instruction reads or writes what counts by itself, or the TLB.
fn is_timed_cop0(w: Word) -> bool {
    const MF: usize = 0;
    const MT: usize = 4;
    const BC: usize = 8;
    if w.op() != op::COP0 {
        return false;
    }
    match w.rs() {
        MF | MT => {
            let (random, count, compare, config, perf) = (1, 9, 11, 16, 25);
            [random, count, perf].contains(&w.rd())
                || (w.rs() == MT && [compare, config].contains(&w.rd()))
        }
        BC => false,
        // ERET, EI and DI; what is left are the TLB instructions.
        _ => !matches!(w.funct(), 0x18 | 0x38 | 0x39),
    }
}

/// Registers that a round may leave alone, after the general ones in [`Halves`]. `HI1` and
/// `LO1` are the high halves of the first two.
const HI: usize = 32;
const LO: usize = 33;
const SA: usize = 34;
const EPC: usize = 35;
/// Why the last exception was taken.
const REASON: usize = 36;
const REASON_BITS: u32 = cause::BD | cause::EXC_CODE_MASK;
/// All of COP1.
const FPU: usize = 37;
const REGISTERS: usize = 38;

/// The two halves of register `n`. COP1 is compared apart.
fn halves(ee: &Ee, n: usize) -> (u64, u64) {
    match n {
        HI => (ee.hi, ee.hi1),
        LO => (ee.lo, ee.lo1),
        SA => (u64::from(ee.sa), 0),
        EPC => (u64::from(ee.cop0.epc), 0),
        REASON => (u64::from(ee.cop0.cause & REASON_BITS), 0),
        FPU => (0, 0),
        _ => (ee.gpr[n].lo, ee.gpr[n].hi),
    }
}

/// Whether both are the same in what [`Halves`] does not have, apart from the time and what
/// counts with it.
fn same_mode(a: &Ee, b: &Ee) -> bool {
    let fixed = |ee: &Ee| {
        let c = &ee.cop0;
        [
            c.status,
            c.cause & !REASON_BITS,
            c.index,
            c.entry_lo0,
            c.entry_lo1,
            c.context,
            c.page_mask,
            c.wired,
            c.bad_vaddr,
            c.timer.compare,
            u32::from(c.timer.pending),
            c.entry_hi,
            c.config,
            c.bad_paddr,
            c.debug,
            c.perf,
            c.tag_lo,
            c.tag_hi,
            c.error_epc,
            u32::from(c.cpcond0),
        ]
    };
    a.pc == b.pc
        && !a.in_delay_slot
        && !b.in_delay_slot
        && fixed(a) == fixed(b)
        && a.cop0.fast_tlb_key() == b.cop0.fast_tlb_key()
}

/// Registers by number, a bit for each low half and one for each high half: those that a round
/// reads before it writes them, and those that it writes.
#[derive(Clone, Copy, Default)]
struct Halves {
    read: u128,
    written: u128,
}

impl Halves {
    /// Adds an instruction. One that is not known here counts as reading every register that
    /// it could name, so that these have to be the same for the round to hold.
    fn add(&mut self, w: Word) {
        use special as s;
        let bit = |n: usize| 1u128 << n;
        let both = |low: u128| low | (low << 64);
        let (rs, rt, rd) = (bit(w.rs()), bit(w.rt()), bit(w.rd()));
        let unknown = both(rs | rt | rd | bit(31) | bit(HI) | bit(LO)) | bit(SA) | bit(FPU);
        let (read, written) = match w.op() {
            op::J => (0, 0),
            op::JAL => (0, bit(31)),
            op::LUI => (0, rt),
            op::ADDIU
            | op::DADDIU
            | op::SLTI
            | op::SLTIU
            | op::ANDI
            | op::ORI
            | op::XORI
            | op::LB
            | op::LBU
            | op::LH
            | op::LHU
            | op::LW
            | op::LWU
            | op::LD => (rs, rt),
            op::LQ => (rs, both(rt)),
            op::SB | op::SH | op::SW | op::SD | op::BEQ | op::BNE | op::BEQL | op::BNEL => {
                (rs | rt, 0)
            }
            op::SQ => (rs | both(rt), 0),
            op::BLEZ | op::BGTZ | op::BLEZL | op::BGTZL => (rs, 0),
            op::SWC1 | op::LWC1 => (rs | bit(FPU), 0),
            op::REGIMM
                if matches!(
                    w.rt(),
                    regimm::BLTZ | regimm::BGEZ | regimm::BLTZL | regimm::BGEZL
                ) =>
            {
                (rs, 0)
            }
            op::SPECIAL => match w.funct() {
                s::SLL
                | s::SRL
                | s::SRA
                | s::DSLL
                | s::DSRL
                | s::DSRA
                | s::DSLL32
                | s::DSRL32
                | s::DSRA32 => (rt, rd),
                s::SLLV
                | s::SRLV
                | s::SRAV
                | s::ADDU
                | s::SUBU
                | s::DADDU
                | s::DSUBU
                | s::AND
                | s::OR
                | s::XOR
                | s::NOR
                | s::SLT
                | s::SLTU => (rs | rt, rd),
                s::JR => (rs, 0),
                s::MFHI => (bit(HI), rd),
                s::MFLO => (bit(LO), rd),
                s::MTHI => (rs, bit(HI)),
                s::MTLO => (rs, bit(LO)),
                s::MULT | s::MULTU => (rs | rt, rd | bit(HI) | bit(LO)),
                s::MFSA => (bit(SA), rd),
                s::MTSA => (rs, bit(SA)),
                s::JALR => (rs, rd),
                s::SYSCALL => (0, bit(EPC) | bit(REASON)),
                s::SYNC => (0, 0),
                _ => (unknown, 0),
            },
            op::COP0 => match (w.rs(), w.rd()) {
                (0, 14) => (bit(EPC), rt), // MFC0
                (0, 13) => (bit(REASON), rt),
                (0, _) => (0, rt),
                (4, 14) => (rt, bit(EPC)), // MTC0
                (4, _) => (rt | bit(REASON), 0),
                (16.., _) if w.funct() == 0x18 => (bit(EPC), 0), // ERET
                _ => (0, 0),                                     // BC0, EI and DI
            },
            _ => (unknown, 0),
        };
        self.read |= read & !self.written;
        // What is not known to be overwritten stays an input.
        self.written |= written & !self.read;
    }

    const fn select(halves: u128, n: usize) -> (bool, bool) {
        ((halves >> n) & 1 != 0, (halves >> (n + 64)) & 1 != 0)
    }
}

/// A round that was proven to lead back to its start.
pub struct Round {
    /// The processor at the end of the round.
    end: Ee,
    registers: Halves,
    cycles: Cycle,
    /// The quadwords of RAM that it reads, its code among them, and those that it writes, each
    /// with a mask of the bits that count.
    inputs: Vec<(u32, u128, u128)>,
    outputs: Vec<(u32, u128, u128)>,
    /// Whether compiled code came back to the start with a block that begins there. Only then
    /// does it meet the limit at the same places without the rounds.
    returns: bool,
    /// The lowest address in the round where a block starts, as one does after each branch.
    block: u32,
}

fn bits(bytes: u16) -> u128 {
    (0..16).filter(|n| (bytes >> n) & 1 != 0).fold(0, |m, n| m | (0xFF << (n * 8)))
}

fn quad_at(ram: &[u8], quad: u32) -> u128 {
    let from = (quad as usize) << 4;
    ram.get(from..from + 16).map_or(0, |b| u128::from_le_bytes(b.try_into().expect("16 bytes")))
}

impl Round {
    /// Runs one round of up to `most` instructions from `ee` on a copy. Also gives the number
    /// of instructions run. A round that passes a watched address needs no proof.
    fn prove(
        ee: &Ee,
        ram: &[u8],
        quads: &mut Quads,
        most: u32,
        is_watched: impl Fn(u32) -> bool,
    ) -> (Option<Self>, u32) {
        if ee.in_delay_slot || ee.cop0.perf != 0 || ee.cop0.interrupt_pending() {
            return (None, 0);
        }
        quads.clear();
        let mut bus = Trial { ram, quads, last: 0, scratchpad: Vec::new(), outside: false };
        let mut end = ee.clone();
        let mut registers = Halves::default();
        let mut block = u32::MAX;
        for steps in 1..=most {
            // The fetch reads the word again, so that it is among the inputs.
            let word = Word(u32::from_le_bytes(bus.get(end.pc & 0x1FFF_FFFC).0));
            if is_timed_cop0(word) || end.cop0.interrupt_pending() {
                return (None, steps);
            }
            registers.add(word);
            let (pc, next_pc) = (end.pc, end.next_pc);
            let after_branch = end.in_delay_slot;
            let in_handler = end.cop0.status & status::EXL != 0;
            end.step(&mut bus);
            // An instruction that faults, or an interrupt, does not do what `registers` says.
            let calls = word.op() == op::SPECIAL && word.funct() == special::SYSCALL && !in_handler;
            let returns = word.op() == op::COP0 && word.rs() >= 16 && word.funct() == 0x18;
            let leaves = calls || returns;
            let went_on = end.pc == next_pc || end.pc == pc.wrapping_add(8) || leaves;
            if bus.outside || !went_on {
                return (None, steps);
            }
            if after_branch {
                if is_watched(end.pc) {
                    return (None, steps);
                }
                block = block.min(end.pc);
            }
            let is_back = end.pc == ee.pc
                && Self::same_inputs(&end, ee, registers)
                && same_mode(&end, ee)
                && bus.quads.list.iter().all(|q| {
                    (u128::from_le_bytes(q.now) ^ u128::from_le_bytes(q.before)) & bits(q.read) == 0
                });
            if is_back {
                let cycles = end.at - ee.at;
                if cycles < MIN_CYCLES {
                    return (None, steps);
                }
                let list = |mask: fn(&Quad) -> u16| {
                    let quads = bus.quads.list.iter().filter(|q| mask(q) != 0);
                    let mut list: Vec<_> = quads
                        .map(|q| {
                            let mask = bits(mask(q));
                            (q.at, mask, u128::from_le_bytes(q.now) & mask)
                        })
                        .collect();
                    list.sort_unstable_by_key(|&(at, ..)| at);
                    list
                };
                let (inputs, outputs) = (list(|q| q.read), list(|q| q.written));
                return (
                    Some(Self { end, registers, cycles, inputs, outputs, returns: false, block }),
                    steps,
                );
            }
        }
        (None, most)
    }

    fn same_inputs(a: &Ee, b: &Ee, registers: Halves) -> bool {
        let mut left = (registers.read | (registers.read >> 64)) as u64;
        while left != 0 {
            let n = left.trailing_zeros() as usize;
            left &= left - 1;
            let (lo, hi) = Halves::select(registers.read, n);
            let (a, b) = (halves(a, n), halves(b, n));
            if (lo && a.0 != b.0) || (hi && a.1 != b.1) {
                return false;
            }
        }
        !Halves::select(registers.read, FPU).0 || a.cop1 == b.cop1
    }

    /// Whether a round from here does the same as the proven one.
    fn holds(&self, ee: &Ee, ram: &[u8]) -> bool {
        Self::same_inputs(ee, &self.end, self.registers)
            && same_mode(ee, &self.end)
            && self.inputs.iter().all(|&(at, mask, value)| quad_at(ram, at) & mask == value)
    }

    /// Writes what the round leaves in registers and in RAM.
    fn leave(&self, ee: &mut Ee, ram: &mut [u8]) {
        for n in 1..REGISTERS {
            let (lo, hi) = Halves::select(self.registers.written, n);
            let end = halves(&self.end, n);
            let (low, high) = match n {
                HI => (&mut ee.hi, &mut ee.hi1),
                LO => (&mut ee.lo, &mut ee.lo1),
                SA if lo => {
                    ee.sa = self.end.sa;
                    continue;
                }
                EPC if lo => {
                    ee.cop0.epc = self.end.cop0.epc;
                    continue;
                }
                REASON if lo => {
                    ee.cop0.cause = (ee.cop0.cause & !REASON_BITS) | end.0 as u32;
                    continue;
                }
                SA | EPC | REASON | FPU => continue,
                _ => (&mut ee.gpr[n].lo, &mut ee.gpr[n].hi),
            };
            if lo {
                *low = end.0;
            }
            if hi {
                *high = end.1;
            }
        }
        for &(at, mask, value) in &self.outputs {
            let from = (at as usize) << 4;
            let new = (quad_at(ram, at) & !mask) | value;
            ram[from..from + 16].copy_from_slice(&new.to_le_bytes());
        }
    }
}

/// An address where the program waits, or seems to.
struct Watch {
    pc: u32,
    /// The compiled block at `pc`, which is entered from the run loop only.
    code: *const u8,
    rounds: Vec<Round>,
    /// Where the next proof goes.
    next: usize,
    /// The round that held on the last arrival, when that was, and `Rounds::run` then.
    last: Option<(usize, Cycle, u64)>,
    /// The registers at the last arrival without a round that held.
    unknown: u64,
    /// Arrivals without a round that held until the next proof is tried, and how many it will
    /// be after one that fails.
    wait: u32,
    patience: u32,
    /// Goes down with each arrival that skips nothing. The watch ends at 0.
    worth: u32,
}

/// Where slices ended, to find waits.
#[derive(Clone, Copy, Default)]
struct Stop {
    pc: u32,
    registers: u64,
    /// Stops here until the registers are looked at again, and how many it will be after a
    /// look that finds nothing.
    rest: u32,
    pause: u32,
}

/// Finds rounds and keeps their proofs.
pub struct Rounds {
    watches: Vec<Watch>,
    stops: [Stop; 64],
    quads: Quads,
    /// Instructions that proofs may run. Skipped rounds and time add to it.
    credit: u32,
    slices: u32,
    /// Counts what [`Self::interrupted`] is told.
    run: u64,
    /// Cycles skipped so far.
    pub skipped: u64,
    /// Rounds proven so far.
    pub proven: u64,
    /// Turned off only by tests.
    pub enabled: bool,
}

/// What to do at an arrival at a watched address.
pub enum Arrival {
    /// Run on, after this many cycles that change nothing.
    Skip(Cycle),
    /// The address is no longer watched: its block, to be linked again.
    Leave(*const u8),
}

/// A hash of the registers, without the two that an interrupt may change at any time.
fn registers(ee: &Ee) -> u64 {
    let kept = ee.gpr[..26].iter().chain(&ee.gpr[28..]);
    kept.fold(ee.lo, |h, r| (h.rotate_left(5) ^ r.lo).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

impl Rounds {
    pub fn new() -> Self {
        Self {
            watches: Vec::new(),
            stops: [Stop::default(); 64],
            quads: Quads::new(),
            credit: MAX_CREDIT / 2,
            slices: 0,
            run: 0,
            skipped: 0,
            proven: 0,
            enabled: true,
        }
    }

    /// Clears all watched wait-loops and cached proofs (called on full JIT cache flush).
    pub fn clear(&mut self) {
        self.watches.clear();
        self.stops = [Stop::default(); 64];
        self.quads.clear();
        self.credit = MAX_CREDIT / 2;
        self.slices = 0;
        self.run = self.run.wrapping_add(1);
    }

    /// Sets the new block of `pc` when it is watched, and says whether it is. With new code
    /// the address may be part of a wait where it was none before.
    pub fn set_code(&mut self, pc: u32, code: *const u8) -> bool {
        let stop = &mut self.stops[(pc >> 2) as usize % 64];
        if stop.pc == pc {
            *stop = Stop::default();
        }
        let Some(w) = self.watches.iter_mut().find(|w| w.pc == pc) else { return false };
        w.code = code;
        true
    }

    /// The block at a watched address.
    pub fn code(&self, pc: u32) -> Option<*const u8> {
        self.watches.iter().find(|w| w.pc == pc).map(|w| w.code)
    }

    /// Forgets the last arrivals: the next one may not have come by compiled code alone.
    #[inline]
    pub fn interrupted(&mut self) {
        self.run += 1;
    }

    /// Whether to look at where this slice ended.
    #[inline]
    pub fn looks(&mut self) -> bool {
        self.slices = self.slices.wrapping_add(1);
        self.slices.is_multiple_of(SLICES_FOR_LOOK)
    }

    /// Looks at where a slice ended. Gives the address to watch when the program waits there.
    pub fn stopped(&mut self, ee: &Ee, ram: &[u8]) -> Option<u32> {
        self.credit = (self.credit + 1).min(MAX_CREDIT);
        if !self.enabled || ee.in_delay_slot || self.watches.iter().any(|w| w.pc == ee.pc) {
            return None;
        }
        let stop = &mut self.stops[(ee.pc >> 2) as usize % 64];
        if stop.pc != ee.pc {
            *stop = Stop { pc: ee.pc, ..Stop::default() };
            return None;
        }
        if stop.rest > 0 {
            stop.rest -= 1;
            return None;
        }
        let now = registers(ee);
        if stop.registers != now {
            stop.registers = now;
            stop.pause = (stop.pause * 2 + 1).min(255);
            stop.rest = stop.pause;
            return None;
        }
        if self.credit < MAX_STEPS || self.watches.len() == MAX_WATCHES {
            return None;
        }
        stop.pause = (stop.pause * 8 + 7).min(1 << 12);
        stop.rest = stop.pause;
        let watches = &self.watches;
        let is_watched = |pc| watches.iter().any(|w| w.pc == pc);
        let (round, steps) = Round::prove(ee, ram, &mut self.quads, MAX_STEPS, is_watched);
        self.credit -= steps;
        let pc = round?.block;
        if pc == u32::MAX {
            return None;
        }
        self.watches.push(Watch {
            pc,
            code: core::ptr::null(),
            rounds: Vec::new(),
            next: 0,
            last: None,
            unknown: 0,
            wait: 0,
            patience: 1,
            worth: 64,
        });
        Some(pc)
    }

    /// The program is at a watched address, at the start of a block, and nothing happens
    /// before `limit`. `is_code` says whether a quadword of RAM has compiled code.
    pub fn arrived(
        &mut self,
        ee: &mut Ee,
        ram: &mut [u8],
        limit: Cycle,
        is_code: impl Fn(u32) -> bool,
    ) -> Arrival {
        let Some(n) = self.watches.iter().position(|w| w.pc == ee.pc) else {
            return Arrival::Skip(0);
        };
        let w = &mut self.watches[n];
        let left = limit.saturating_sub(ee.at);
        if !w.rounds.is_empty() && w.rounds.iter().all(|r| r.cycles > left) {
            w.last = None;
        } else if let Some(i) = w.rounds.iter().position(|r| r.holds(ee, ram)) {
            let round = &mut w.rounds[i];
            if w.last == Some((i, ee.at.wrapping_sub(round.cycles), self.run)) {
                round.returns = true;
            }
            let skip = if round.returns { left / round.cycles * round.cycles } else { 0 };
            // Compiled code would drop itself at such a store.
            let skip = if round.outputs.iter().any(|o| is_code(o.0)) { 0 } else { skip };
            w.last = Some((i, ee.at + skip, self.run));
            if skip > 0 {
                round.leave(ee, ram);
                w.worth = (w.worth + 16).min(1024);
                self.credit = (self.credit + (skip / CYCLES_FOR_CREDIT) as u32).min(MAX_CREDIT);
                self.skipped += skip;
                return Arrival::Skip(skip);
            }
        } else {
            w.last = None;
            let now = registers(ee);
            // An instruction takes a cycle or more, so a round like the known ones is in reach.
            let longest = w.rounds.iter().map(|r| r.cycles as u32).max().unwrap_or(MAX_STEPS);
            w.wait = w.wait.saturating_sub(1);
            if w.unknown == now && w.wait == 0 && self.credit >= longest {
                let (round, steps) = Round::prove(ee, ram, &mut self.quads, longest, |_| false);
                self.credit -= steps;
                w.patience = if round.is_some() { 1 } else { (w.patience * 2).min(1 << 12) };
                w.wait = w.patience;
                if let Some(round) = round {
                    self.proven += 1;
                    w.last = Some((w.next, ee.at, self.run));
                    if w.next < w.rounds.len() {
                        w.rounds[w.next] = round;
                    } else {
                        w.rounds.push(round);
                    }
                    w.next = (w.next + 1) % MAX_ROUNDS;
                }
            }
            w.unknown = now;
        }
        w.worth -= 1;
        if w.worth == 0 {
            return Arrival::Leave(self.watches.swap_remove(n).code);
        }
        Arrival::Skip(0)
    }
}
