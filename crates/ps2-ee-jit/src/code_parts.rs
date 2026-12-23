//! The memory for compiled code, filled part by part and then around again.
//!
//! When a part is full, the next one is emptied and filled anew. So only the oldest blocks go
//! at a time, and they are compiled again one by one, as the program comes to them.

#![allow(unsafe_code)]

use std::ops::Range;

use forge_jit_memory::CodeMemory;

/// The most bytes that one block takes.
pub const MOST_FOR_BLOCK: usize = 32 * 1024;

#[derive(Default)]
struct Part {
    /// The address in the program and the code of each block.
    blocks: Vec<(u32, *const u8)>,
    /// Where the direct jumps of these blocks lead.
    targets: Vec<u32>,
}

/// What was in a part that is filled anew.
pub struct Dropped {
    /// The addresses of its code.
    code: Range<usize>,
    pub blocks: Vec<(u32, *const u8)>,
    /// Where its direct jumps lead, each address once.
    pub targets: Vec<u32>,
}

impl Dropped {
    pub fn contains(&self, code: *const u8) -> bool {
        self.code.contains(&(code as usize))
    }
}

pub struct CodeParts {
    /// Used directly only for the code that stays, which [`Self::begin`] ends.
    pub memory: CodeMemory,
    /// How much of it stays.
    kept: usize,
    part_len: usize,
    parts: Vec<Part>,
    /// The part that is being filled, and the next free place in the memory.
    now: usize,
    at: usize,
    /// Whether all parts have been filled once.
    around: bool,
}

impl CodeParts {
    /// `count` parts of `part_len` bytes, a power of two.
    pub fn new(count: usize, part_len: usize) -> std::io::Result<Self> {
        assert!(count > 1 && part_len > MOST_FOR_BLOCK && part_len.is_power_of_two());
        let memory = CodeMemory::new(count * part_len)?;
        let parts = std::iter::repeat_with(Part::default).take(count).collect();
        Ok(Self { memory, kept: 0, part_len, parts, now: 0, at: 0, around: false })
    }

    /// What was pushed to `memory` stays, and the blocks follow it.
    pub fn begin(&mut self) {
        self.parts.fill_with(Part::default);
        self.now = 0;
        self.kept = self.memory.used();
        self.at = self.kept;
        self.around = false;
    }

    /// Makes room for a block. Gives what was in the place that is used from here on: no jump
    /// may lead there any more when the next block is pushed.
    pub fn make_room(&mut self) -> Option<Dropped> {
        if self.at + MOST_FOR_BLOCK <= (self.now + 1) * self.part_len {
            return None;
        }
        if !self.around {
            self.memory.align(self.part_len);
        }
        self.now += 1;
        if self.now == self.parts.len() {
            self.now = 0;
            self.around = true;
        }
        self.at = if self.now == 0 { self.kept } else { self.now * self.part_len };
        if !self.around {
            return None;
        }
        let Part { blocks, mut targets } = std::mem::take(&mut self.parts[self.now]);
        targets.sort_unstable();
        targets.dedup();
        let start = self.start() as usize;
        let code = start + self.at..start + (self.now + 1) * self.part_len;
        Some(Dropped { code, blocks, targets })
    }

    /// Where the memory begins.
    fn start(&self) -> *const u8 {
        self.memory.next().wrapping_sub(self.memory.used())
    }

    /// Copies the code of a block into the current part and gives its address, or `None` when
    /// it does not fit.
    pub fn push(&mut self, code: &[u8]) -> Option<*const u8> {
        let at = self.at.next_multiple_of(16);
        if at + code.len() > (self.now + 1) * self.part_len {
            return None;
        }
        let to = self.start().wrapping_add(at);
        if self.around {
            // SAFETY: compiled code does not run while blocks are compiled, and nothing leads
            // to what was here: the caller unlinked what `make_room` gave.
            let written = unsafe { self.memory.patch(to, code) };
            debug_assert!(written);
        } else {
            self.memory.align(16);
            let pushed = self.memory.push(code)?;
            debug_assert_eq!(pushed, to);
        }
        self.at = at + code.len();
        Some(to)
    }

    /// Notes the block that was pushed last: its address in the program and where its direct
    /// jumps lead.
    pub fn note(&mut self, pc: u32, code: *const u8, targets: impl Iterator<Item = u32>) {
        let part = &mut self.parts[self.now];
        part.blocks.push((pc, code));
        part.targets.extend(targets);
    }
}

#[cfg(test)]
mod tests {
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
}
