//! Loads and stores of a block that go through the same base register.
//!
//! While nothing writes the base, one test of its value holds for all of them: the lowest and
//! the highest address are in RAM, so all between are, and a base that is a multiple of the
//! largest access makes each address a multiple of its own size.

use ps2_ee::decode::{Word, op};

/// Accesses for which one test is enough. Bit `n` of the masks is instruction `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub base: usize,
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

/// The groups of a block, each of two or more accesses.
pub(crate) fn groups(words: &[u32]) -> Vec<Group> {
    let mut open: [Option<Group>; 32] = [None; 32];
    let mut done = Vec::new();
    for (n, &raw) in words.iter().enumerate() {
        let w = Word(raw);
        if let Some((len, store)) = access(w)
            && w.rs() != 0
            && w.simm() & (len - 1) == 0
        {
            let (at, bit) = (w.simm(), 1u64 << n);
            let new = Group {
                base: w.rs(),
                low: at,
                high: at,
                align: 0,
                all: 0,
                stores: 0,
                store_low: i32::MAX,
                store_high: i32::MIN,
            };
            let g = open[w.rs()].get_or_insert(new);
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
    }
    done.extend(open.into_iter().flatten());
    done.retain(|g| g.all.count_ones() > 1);
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random_tests::{i_type, r_type};
    use ps2_ee::decode::special;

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
        let g = groups(&words);
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].base, g[0].all, g[0].stores), (4, 0b11, 0b10));
        assert_eq!((g[0].low, g[0].high, g[0].align), (-16, 8, 7));
        assert_eq!((g[0].store_low, g[0].store_high), (-16, -16));
        assert_eq!((g[1].base, g[1].all, g[1].stores), (5, 0b11000, 0));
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
        let g = groups(&words);
        assert_eq!(g.len(), 1);
        assert_eq!((g[0].all, g[0].stores, g[0].high), (0b100_0001, 0b100_0001, 0xFFC));
    }
}
