//! The Emotion Engine's COP2 interface to VU0 in macro mode.
//!
//! `ps2-ee` decodes `COP2` (`12h`), `LQC2` (`36h`), and `SQC2` (`3Eh`)
//! instructions and forwards them across [`crate::bus::EeBus`] to the paired
//! VU0 (`ps2-vu`), keeping `ps2-ee` independent of `ps2-vu`.
//!
//! Source: ps2tek (`1c91660`), "EE Architecture", "EE Instruction Decoding"
//! (COP2, BC2, COP2 Special1/Special2 tables), and "Vector Unit (VU)".

use crate::Cycle;

/// Result of executing one EE COP2 instruction against VU0 in macro mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cop2Outcome {
    /// Instruction finished with no EE GPR writeback or branch.
    Completed,
    /// Instruction stalled on a VU0 interlock (e.g. `QMTC2.I`/`CTC2.I` while
    /// VU0 microprogram has not reached an `M`-bit, or `VWAITQ` while FDIV is
    /// busy). The EE replays the instruction on the next cycle.
    Stalled,
    /// Instruction produced a 128-bit quadword to write into EE GPR `rt`
    /// (`QMFC2`).
    WriteGpr {
        /// Target EE GPR index (`0..=31`).
        rt: u8,
        /// 128-bit value as four little-endian 32-bit lanes `{x, y, z, w}`.
        value: [u32; 4],
    },
    /// Instruction produced a 32-bit value to sign-extend into the low 64 bits
    /// of EE GPR `rt` while preserving bits `127..=64` (`CFC2`).
    WriteGpr32 {
        /// Target EE GPR index (`0..=31`).
        rt: u8,
        /// Signed 32-bit value.
        value: i32,
    },
    /// COP2 branch result (`BC2F`, `BC2T`, `BC2FL`, `BC2TL`).
    Branch {
        /// Whether the branch condition holds.
        taken: bool,
        /// Whether this is a branch-likely instruction (`BC2FL`/`BC2TL`).
        likely: bool,
        /// Signed 16-bit branch displacement.
        offset: i16,
    },
    /// `CFC2`/`CTC2` targeted a control register index whose mapping is not
    /// yet implemented.
    UnknownControlReg {
        /// Raw `rd` index from the instruction word.
        rd: u8,
    },
    /// Reserved or unrecognized COP2 instruction word.
    Reserved(u32),
}

/// Interface implemented by VU0 (`ps2-vu`) to service EE COP2 macro-mode
/// instructions.
pub trait Cop2 {
    /// Executes one EE COP2 instruction word (`opcode == 0x12`) at `now`,
    /// given the 128-bit value of EE GPR `rt` (for `QMTC2`/`CTC2`).
    fn exec_cop2(&mut self, word: u32, rt_value: [u32; 4], now: Cycle) -> Cop2Outcome;
    /// `LQC2`: writes a 128-bit quadword loaded from EE memory into `vf[ft]`.
    fn lqc2(&mut self, ft: u8, value: [u32; 4], now: Cycle);
    /// `SQC2`: reads a 128-bit quadword from `vf[ft]` to store to EE memory.
    fn sqc2(&mut self, ft: u8, now: Cycle) -> [u32; 4];
}
