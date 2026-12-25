//! Loads and stores of a block that go through the same base register.
//!
//! While nothing writes the base, one test of its value holds for all of them: the lowest and
//! the highest address are in one region, so all between are, and a base that is a multiple of the
//! largest access makes each address a multiple of its own size.

use ps2_ee::decode::{Word, op, special};

/// Memory that compiled code reaches without a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub start: u32,
    /// The bit of `ps2_ee::cop0::Cop0::fast_ram_flags` that says it is mapped so, or 0 when
    /// the block itself depends on that.
    pub flag: u8,
}

pub(crate) const RAM: Region = Region { start: 0, flag: 0 };
pub(crate) const KSEG0: Region = Region { start: 0x8000_0000, flag: 0 };
const UNCACHED: Region = Region { start: 0x2000_0000, flag: 0x02 };
pub(crate) const ACCELERATED: Region = Region { start: 0x3000_0000, flag: 0x10 };
pub(crate) const SCRATCHPAD: Region = Region { start: 0x7000_0000, flag: 0x08 };

impl Region {
    /// The region of `address`, for code at `pc`: only the kernel's reaches KSEG0.
    pub fn of(address: u32, pc: u32) -> Option<Self> {
        Some(match address >> 24 {
            0x00 | 0x01 => RAM,
            0x20 | 0x21 => UNCACHED,
            0x30 | 0x31 if address >= 0x3010_0000 => ACCELERATED,
            0x70 => SCRATCHPAD,
            0x80 | 0x81 if pc >= KSEG0.start => KSEG0,
            _ => return None,
        })
    }

    /// What code at `pc` uses most.
    fn usual(pc: u32) -> Self {
        if pc >= KSEG0.start { KSEG0 } else { RAM }
    }
}

/// Accesses for which one test is enough. Bit `n` of the masks is instruction `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub base: usize,
    pub region: Region,
    /// Offsets of the lowest and the highest access.
    pub low: i32,
    pub high: i32,
    /// Bytes of the largest access less one.
    pub align: u32,
    pub all: u64,
    pub stores: u64,
    /// The same as `low` and `high`, for the stores.
    pub store_low: i32,
    pub store_high: i32,
}

/// Bytes of a load or store, and whether it is a store. None for one that can go to any
/// address, and for what is no access.
fn access(w: Word) -> Option<(i32, bool)> {
    Some(match w.op() {
        op::LB | op::LBU => (1, false),
        op::LH | op::LHU => (2, false),
        op::LW | op::LWU | op::LWC1 => (4, false),
        op::LD => (8, false),
        op::LQ | op::LQC2 => (16, false),
        op::SB => (1, true),
        op::SH => (2, true),
        op::SW | op::SWC1 => (4, true),
        op::SD => (8, true),
        op::SQ | op::SQC2 => (16, true),
        _ => return None,
    })
}

/// The general registers that `w` can write.
fn written(w: Word) -> u32 {
    let (rt, rd) = (1u32 << w.rt(), 1u32 << w.rd());
    match w.op() {
        op::SB | op::SH | op::SW | op::SD | op::SQ | op::SWC1 | op::SQC2 => 0,
        op::SWL | op::SWR | op::SDL | op::SDR | op::LWC1 | op::LQC2 | op::CACHE => 0,
        op::BEQ | op::BNE | op::BLEZ | op::BGTZ | op::BEQL | op::BNEL | op::BLEZL | op::BGTZL => 0,
        op::SPECIAL | op::MMI => rd,
        op::COP0 | op::COP1 | op::COP2 => rt | rd,
        op::ADDI | op::ADDIU | op::DADDI | op::DADDIU | op::SLTI | op::SLTIU => rt,
        op::ANDI | op::ORI | op::XORI | op::LUI => rt,
        op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD | op::LQ => rt,
        op::LWL | op::LWR | op::LDL | op::LDR => rt,
        _ => rt | rd | (1 << 31),
    }
}

/// Sets what `w` leaves in the registers, as far as it follows from known values.
fn follow(w: Word, known: &mut [Option<u32>; 32]) {
    let (s, t) = (known[w.rs()], known[w.rt()]);
    let result = match w.op() {
        op::LUI => Some(u32::from(w.imm()) << 16),
        op::ADDI | op::ADDIU | op::DADDI | op::DADDIU => s.map(|s| s.wrapping_add_signed(w.simm())),
        op::ORI => s.map(|s| s | u32::from(w.imm())),
        op::SPECIAL => match w.funct() {
            special::ADDU | special::DADDU => s.zip(t).map(|(s, t)| s.wrapping_add(t)),
            special::OR => s.zip(t).map(|(s, t)| s | t),
            _ => None,
        },
        _ => None,
    };
    let gone = written(w);
    for (r, value) in known.iter_mut().enumerate().skip(1) {
        if gone & (1 << r) != 0 {
            *value = result;
        }
    }
}

/// The groups of a block at `pc`. The region is that of the address which `registers`, the
/// values at its start, give for the first access. It is a guess, as a later pass can come
/// with other ones. `refused` has the instructions where a guess was wrong.
///
/// One access alone is a group when its usual test would be the dearer one.
pub(crate) fn groups(
    words: &[u32],
    registers: [u32; 32],
    pc: u32,
    refused: &[(u8, Option<Region>)],
) -> Vec<Group> {
    let mut known = registers.map(Some);
    // The first address of each open group, if known.
    let mut open: [Option<(Group, Option<u32>)>; 32] = [None; 32];
    let mut done = Vec::new();
    for (n, &raw) in words.iter().enumerate() {
        let w = Word(raw);
        if let Some((len, store)) = access(w)
            && w.rs() != 0
            && w.simm() & (len - 1) == 0
        {
            let (at, bit) = (w.simm(), 1u64 << n);
            let (g, _) = open[w.rs()].get_or_insert_with(|| {
                let new = Group {
                    base: w.rs(),
                    region: Region::usual(pc),
                    low: at,
                    high: at,
                    align: 0,
                    all: 0,
                    stores: 0,
                    store_low: i32::MAX,
                    store_high: i32::MIN,
                };
                (new, known[w.rs()].map(|base| base.wrapping_add_signed(at)))
            });
            // Two tests of code pages would be needed. The access keeps its own.
            if store && g.stores != 0 && g.store_high.max(at) - g.store_low.min(at) >= 4096 {
                continue;
            }
            g.low = g.low.min(at);
            g.high = g.high.max(at);
            g.align |= len as u32 - 1;
            g.all |= bit;
            if store {
                g.stores |= bit;
                g.store_low = g.store_low.min(at);
                g.store_high = g.store_high.max(at);
            }
        }
        let gone = written(w);
        for (r, slot) in open.iter_mut().enumerate() {
            if gone & (1 << r) != 0 {
                done.extend(slot.take());
            }
        }
        follow(w, &mut known);
    }
    done.extend(open.into_iter().flatten());
    done.into_iter()
        .filter_map(|(mut g, address)| {
            if let Some(address) = address {
                g.region = Region::of(address, pc)?;
            }
            for &(_, region) in refused.iter().filter(|(n, _)| g.all & (1 << n) != 0) {
                g.region = region?;
            }
            let alone = g.all.count_ones() == 1;
            (!alone || g.region != RAM && (address.is_some() || !refused.is_empty())).then_some(g)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random_tests::{i_type, r_type};

    #[test]
    fn a_group_lasts_until_its_base_is_written() {
        let words = [
            i_type(op::LW, 4, 2, 8),
            i_type(op::SD, 4, 2, 0xFFF0),
            i_type(op::LW, 5, 5, 0),
            i_type(op::LW, 5, 6, 4),
            i_type(op::LW, 5, 7, 8),
            i_type(op::ADDIU, 4, 4, 16),
            i_type(op::SW, 4, 2, 0),
            r_type(op::SPECIAL, 2, 3, 4, 0, u32::from(special::ADDU)),
            i_type(op::SW, 4, 2, 0),
        ];
        let mut registers = [0x0010_0000; 32];
        registers[5] = 0x7000_0000;
        let g = groups(&words, registers, 0x0010_0000, &[]);
        assert_eq!(g.len(), 3);
        // The load that replaces its own base, whose value is known up to there.
        assert_eq!((g[0].all, g[0].region), (0b100, SCRATCHPAD));
        assert_eq!((g[1].base, g[1].region, g[1].all, g[1].stores), (4, RAM, 0b11, 0b10));
        assert_eq!((g[1].low, g[1].high, g[1].align), (-16, 8, 7));
        assert_eq!((g[1].store_low, g[1].store_high), (-16, -16));
        assert_eq!((g[2].base, g[2].region, g[2].all, g[2].stores), (5, RAM, 0b11000, 0));
    }

    #[test]
    fn accesses_that_need_their_own_test_are_in_no_group() {
        let words = [
            i_type(op::SW, 4, 2, 0),
            i_type(op::SW, 4, 2, 0x1000),
            i_type(op::LW, 4, 2, 2),
            i_type(op::LWL, 4, 2, 3),
            i_type(op::LW, 0, 2, 4),
            i_type(op::LW, 0, 2, 8),
            i_type(op::SW, 4, 2, 0xFFC),
        ];
        let g = groups(&words, [0x0010_0000; 32], 0x0010_0000, &[]);
        assert_eq!(g.len(), 1);
        assert_eq!((g[0].all, g[0].stores, g[0].high), (0b100_0001, 0b100_0001, 0xFFC));
    }

    #[test]
    fn the_region_is_that_of_the_address_or_of_what_was_refused() {
        // LUI $4, 7000h; LW $2, 0($4); LW $3, 0($5); LW $3, 0($6); LW $3, 4($6)
        let words = [
            i_type(op::LUI, 0, 4, 0x7000),
            i_type(op::LW, 4, 2, 0),
            i_type(op::LW, 5, 3, 0),
            i_type(op::LW, 6, 3, 0),
            i_type(op::LW, 6, 3, 4),
        ];
        let mut registers = [0; 32];
        registers[5] = 0x0010_0000;
        registers[6] = 0x1000_F000;
        let of = |refused: &[(u8, Option<Region>)]| {
            let g = groups(&words, registers, 0x0010_0000, refused);
            g.iter().map(|g| (g.all, g.region)).collect::<Vec<_>>()
        };
        // Alone in RAM, and an address of I/O, have their own test.
        assert_eq!(of(&[]), [(0b10, SCRATCHPAD)]);
        assert_eq!(of(&[(1, Some(UNCACHED))]), [(0b10, UNCACHED)]);
        assert_eq!(of(&[(1, None)]), []);
    }
}
