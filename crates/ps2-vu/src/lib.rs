//! The two vector units, VU0 and VU1, with their code and data memories.
//!
//! Both run at the Emotion Engine's clock (294.912 MHz; ps2tek `1c91660`, "VU
//! Architecture"). VU0 is also the EE's COP2 in macro mode (ps2tek, "EE
//! Architecture", "Vector Unit (VU)"), and both run microprograms on their own
//! as [`ps2_types::sched::Timed`] parts executed in slices (`docs/architecture.md`).
//! VU1 sends to the GIF's PATH1 with `XGKICK` ([`ps2_types::gif::GifPath::Path1`]).
//! The EE reaches their memories through [`VuCodeBus`] and [`VuDataBus`]
//! ([`ps2_types::bus::Device`]) at [`ps2_types::map::Region::Vu0Code`] and the
//! three regions after it.
//!
//! Every hardware constant and pipeline latency below names its ps2tek section
//! or is marked as not known with what would settle it (`docs/hw/vu.md`).
#![forbid(unsafe_code)]

pub mod float;
pub mod isa;
pub mod pipeline;

#[cfg(test)]
mod tests;

use forge_state::{StateIo, state_enum, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::irq::{EeIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

use crate::float::{
    MacLaneFlags, ONE, POS_ZERO, clip_flags, efu_div, efu_mul, efu_sqrt, pack_mac_flags, ps2_abs,
    ps2_add, ps2_div, ps2_ftoi, ps2_itof, ps2_madd, ps2_max, ps2_min, ps2_msub, ps2_mul, ps2_rsqrt,
    ps2_sqrt, ps2_sub,
};
use crate::isa::{
    Bc, Cop2Instr, EfuOp, FieldMask, LowerOp, UpperCtrl, UpperOp, decode_cop2, decode_lower,
    decode_upper,
};
use crate::pipeline::{
    EfuPipe, FdivPipe, FmacPipe, PATH1_QUEUE_QWORDS, XgKickPipe, update_status_from_mac,
};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"VU  ";
/// The savestate section's version.
pub const VERSION: u32 = 3;

/// VU0's code memory and its data memory are 4 KB each (ps2tek, "VU Architecture").
pub const VU0_MEM_LEN: usize = 4 << 10;
/// VU1's code memory and its data memory are 16 KB each (ps2tek, "VU Architecture").
pub const VU1_MEM_LEN: usize = 16 << 10;

/// Default micro-mode slice length in EE cycles.
///
/// Not known: `docs/architecture.md` notes that how short a slice must be before
/// software observes a difference is not settled until `ps2autotests` `vu/` and
/// games test it. Configurable per unit through [`Vu::slice_cycles`].
pub const DEFAULT_SLICE_CYCLES: u64 = 64;

/// Which of the two vector units a [`Vu`] represents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Unit {
    /// VU0: 4 KB code/data memory, also acts as EE COP2 in macro mode.
    #[default]
    Vu0,
    /// VU1: 16 KB code/data memory, has EFU and `XGKICK` to GIF PATH1.
    Vu1,
}

state_enum!(Unit { Vu0, Vu1 });

impl Unit {
    /// Code and data memory length in bytes for this unit (ps2tek, "VU Architecture").
    #[must_use]
    pub const fn mem_len(self) -> usize {
        match self {
            Self::Vu0 => VU0_MEM_LEN,
            Self::Vu1 => VU1_MEM_LEN,
        }
    }

    /// EE interrupt line raised on a `D`/`T` debug break/halt (ps2tek,
    /// "EE Interrupt Controller (INTC)", "Upper Instructions").
    #[must_use]
    pub const fn irq(self) -> EeIrq {
        match self {
            Self::Vu0 => EeIrq::Vu0,
            Self::Vu1 => EeIrq::Vu1,
        }
    }
}

/// External plain-data signals observed by a VU during [`Timed::catch_up`].
///
/// Updated by the core (or VIF/GIF integration layer) at sync boundaries so the
/// VU stays plain data with no trait objects or pointers in its state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VuSignals {
    /// Whether GIF PATH1 can accept quadwords from VU1 `XGKICK`.
    pub gif_path1_ready: bool,
    /// Current `VIFn_ITOP` value read by `XITOP` (ps2tek, "VIF Commands").
    pub vif_itop: u16,
    /// Current `VIF1_TOP` value read by `XTOP` on VU1 (ps2tek, "VIF I/O Registers").
    pub vif_top: u16,
}

state_struct!(VuSignals { gif_path1_ready, vif_itop, vif_top });

pub use ps2_types::cop2::{Cop2, Cop2Outcome};

/// Non-serialized generation counter bumped whenever VU code memory is written
/// or reloaded, so JIT caches can invalidate in O(1) without affecting
/// savestate layout or architectural equality.
#[derive(Clone, Copy, Debug, Default)]
pub struct CodeGen(pub u64);

impl PartialEq for CodeGen {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CodeGen {}

/// One vector unit (VU0 or VU1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vu {
    /// Which unit this is (VU0 or VU1).
    pub unit: Unit,
    /// The EE cycle the unit has caught up to.
    pub at: u64,
    /// Code ("micro") memory: 4 KB for VU0, 16 KB for VU1.
    pub code: Vec<u8>,
    /// Data memory: 4 KB for VU0, 16 KB for VU1.
    pub data: Vec<u8>,
    /// 32 vector floating-point registers (`vf00..=vf31`), stored as raw PS2
    /// float bit patterns `{x, y, z, w}`. `vf00` is hardwired to `{0, 0, 0, 1}`.
    pub vf: [[u32; 4]; 32],
    /// 16 integer registers (`vi00..=vi15`). `vi00` is hardwired to `0`.
    pub vi: [u16; 16],
    /// Accumulator (`ACC`), 4 x 32-bit PS2 float bits `{x, y, z, w}`.
    pub acc: [u32; 4],
    /// FDIV output register `Q` (ps2tek, "VU Registers").
    pub q: u32,
    /// EFU output register `P`, VU1 only (ps2tek, "VU Registers").
    pub p: u32,
    /// Immediate register `I`, loaded by upper `I`-bit (ps2tek, "Upper Instructions").
    pub i: u32,
    /// Random number register `R` (ps2tek, "VU Pipelining", "COP2 Special2").
    pub r: u32,
    /// Program counter (`TPC`), byte offset in code memory (8-byte aligned;
    /// ps2tek, "VIF Commands", `MSCNT`).
    pub tpc: u16,
    /// Saved microprogram start address for `VCALLMSR` (VU0, 8-byte instruction units).
    pub cmsar0: u16,
    /// Saved VU1 microprogram start address (`CMSAR1`, COP2 control register 31).
    pub cmsar1: u16,
    /// 16-bit MAC flags (`Ox..Ow | Ux..Uw | Sx..Sw | Zx..Zw`; ps2tek, "MAC Flags").
    pub mac_flags: u16,
    /// 24-bit CLIP flags holding up to four 6-bit results (ps2tek, "Clip Flags").
    pub clip_flags: u32,
    /// 12-bit Status flags (`DS..ZS | D..Z`; ps2tek, "Status Flags").
    pub status_flags: u16,
    /// Whether a microprogram is currently executing.
    pub running: bool,
    /// Set when the previous upper instruction had the `E`-bit set; the current
    /// instruction is the delay slot and execution stops after it (ps2tek,
    /// "Upper Instructions").
    pub e_delay: bool,
    /// Whether a lower branch instruction took effect on the previous cycle.
    pub branch_pending: bool,
    /// Target byte offset of a pending branch (applied after the delay slot).
    pub branch_target: u16,
    /// VU0 only: set when an upper `M`-bit releases a `QMTC2.I`/`CTC2.I`
    /// interlock (ps2tek, "Upper Instructions").
    pub interlock_released: bool,
    /// FMAC RAW hazard tracker and 4-cycle MAC/CLIP flag delay queue.
    pub fmac: FmacPipe,
    /// FDIV pipeline (`DIV`/`SQRT` 7 cycles, `RSQRT` 13 cycles).
    pub fdiv: FdivPipe,
    /// VU1 EFU pipeline (11..54 cycles).
    pub efu: EfuPipe,
    /// VU1 `XGKICK` PATH1 transfer pipeline and staging buffer.
    pub xgkick: XgKickPipe,
    /// External signals updated by the core/VIF/GIF at sync boundaries.
    pub signals: VuSignals,
    /// Interrupt lines raised since the controller last took them
    /// ([`ps2_types::irq::Lines`]).
    pub raised_irqs: u32,
    /// Maximum micro-mode slice length in EE cycles (`docs/architecture.md`).
    pub slice_cycles: u64,
    /// Mirror of VU1's running state for VU0 COP2 `VPU-STAT` (`vi29` bit 8).
    pub vu1_running: bool,
    /// Pending VU1 control triggers written through VU0 COP2 (`bit 0 = RS1`,
    /// `bit 1 = FB1` from `FBRST`/`vi28`, `bit 2 = CMSAR1` microprogram start
    /// from `vi31`).
    pub vu1_fbrst_pending: u8,
    /// Non-zero integer register (`1..=15`) written by a non-flag lower op on
    /// the immediately preceding cycle, triggering the 1-cycle conditional
    /// branch hazard (Sony EE VU User's Manual). `0` when inactive.
    pub vi_branch_delay_reg: u8,
    /// Pre-write value of `vi[vi_branch_delay_reg]` observed by a conditional
    /// branch issuing on the immediately following cycle.
    pub vi_branch_delay_val: u16,
    /// Non-serialized generation counter bumped on any write to `code` or load.
    pub code_gen: CodeGen,
}

state_struct!(
    Vu {
        unit,
        at,
        code,
        data,
        vf,
        vi,
        acc,
        q,
        p,
        i,
        r,
        tpc,
        cmsar0,
        cmsar1,
        mac_flags,
        clip_flags,
        status_flags,
        running,
        e_delay,
        branch_pending,
        branch_target,
        interlock_released,
        fmac,
        fdiv,
        efu,
        xgkick,
        signals,
        raised_irqs,
        slice_cycles,
        vu1_running,
        vu1_fbrst_pending,
    }
    skip { code_gen, vi_branch_delay_reg, vi_branch_delay_val }
);

impl Vu {
    /// Creates a powered-on vector unit with pre-allocated code and data memory.
    ///
    /// No further heap allocation happens while running.
    #[must_use]
    pub fn new(unit: Unit) -> Self {
        let len = unit.mem_len();
        let mut vu = Self {
            unit,
            code: vec![0; len],
            data: vec![0; len],
            signals: VuSignals { gif_path1_ready: true, vif_itop: 0, vif_top: 0 },
            slice_cycles: DEFAULT_SLICE_CYCLES,
            ..Self::default()
        };
        vu.vf[0] = [POS_ZERO, POS_ZERO, POS_ZERO, ONE];
        vu
    }

    /// Reads vector register `reg` (`0..=31`), enforcing `vf00 = {0, 0, 0, 1}`
    /// (ps2tek, "VU Registers").
    #[must_use]
    pub fn read_vf(&self, reg: u8) -> [u32; 4] {
        let idx = usize::from(reg & 0x1F);
        if idx == 0 { [POS_ZERO, POS_ZERO, POS_ZERO, ONE] } else { self.vf[idx] }
    }

    /// Writes selected lanes of `vf[reg]`; writes to `vf00` are ignored.
    pub fn write_vf(&mut self, reg: u8, mask: FieldMask, value: [u32; 4]) {
        let idx = usize::from(reg & 0x1F);
        if idx == 0 {
            self.vf[0] = [POS_ZERO, POS_ZERO, POS_ZERO, ONE];
            return;
        }
        for (lane, &val) in value.iter().enumerate() {
            if mask.lane(lane) {
                self.vf[idx][lane] = val;
            }
        }
    }

    /// Reads integer register `reg` (`0..=15`), enforcing `vi00 = 0` (ps2tek,
    /// "VU Registers").
    #[must_use]
    pub fn read_vi(&self, reg: u8) -> u16 {
        let idx = usize::from(reg & 0x0F);
        if idx == 0 { 0 } else { self.vi[idx] }
    }

    /// Writes integer register `reg` (`0..=15`); writes to `vi00` are ignored.
    pub fn write_vi(&mut self, reg: u8, value: u16) {
        let idx = usize::from(reg & 0x0F);
        if idx != 0 {
            self.vi[idx] = value;
        }
    }

    /// Starts microprogram execution at byte address `byte_addr` (8-byte aligned;
    /// ps2tek, "VIF Commands": `MSCAL` starts at `IMMEDIATE * 8`).
    pub fn start_micro(&mut self, byte_addr: u16) {
        let mask = self.code_addr_mask();
        self.tpc = (byte_addr & !7) & mask;
        self.running = true;
        self.e_delay = false;
        self.branch_pending = false;
        self.interlock_released = false;
        self.vi_branch_delay_reg = 0;
        self.vi_branch_delay_val = 0;
    }

    /// Resumes microprogram execution from the current `TPC` (ps2tek, "VIF
    /// Commands": `MSCNT`).
    pub fn continue_micro(&mut self) {
        let mask = self.code_addr_mask();
        self.tpc = (self.tpc & !7) & mask;
        self.running = true;
        self.e_delay = false;
        self.branch_pending = false;
        self.interlock_released = false;
        self.vi_branch_delay_reg = 0;
        self.vi_branch_delay_val = 0;
    }

    /// Applies `FBRST` reset/force-break control bits (`bit 0 = reset`,
    /// `bit 1 = force-break`) to this vector unit.
    pub fn apply_fbrst(&mut self, bits: u8) {
        if (bits & 0x01) != 0 {
            self.running = false;
            self.e_delay = false;
            self.branch_pending = false;
            self.branch_target = 0;
            self.interlock_released = false;
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
            self.tpc = 0;
            self.mac_flags = 0;
            self.clip_flags = 0;
            self.status_flags = 0;
            self.fmac = FmacPipe::default();
            self.fdiv = FdivPipe::default();
            self.efu = EfuPipe::default();
            self.xgkick = XgKickPipe::default();
        } else if (bits & 0x02) != 0 {
            self.running = false;
            self.e_delay = false;
            self.branch_pending = false;
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
        }
    }

    /// Takes any pending VU1 `FBRST` bits (`bit 0 = RS1`, `bit 1 = FB1`) written
    /// through VU0 COP2 `CTC2` register `28` (`FBRST`).
    pub fn take_vu1_fbrst(&mut self) -> u8 {
        let bits = self.vu1_fbrst_pending & 0x03;
        self.vu1_fbrst_pending &= !0x03;
        bits
    }

    /// Takes a pending VU1 microprogram start address (`cmsar1 * 8`) triggered
    /// by writing VU0 COP2 `CTC2` register `31` (`CMSAR1`; `ps2autotests`
    /// `97469ff` `tests/vu/test_runner.cpp`).
    pub fn take_vu1_start(&mut self) -> Option<u16> {
        if (self.vu1_fbrst_pending & 0x04) != 0 {
            self.vu1_fbrst_pending &= !0x04;
            Some(self.cmsar1.wrapping_mul(8))
        } else {
            None
        }
    }

    /// Takes any EE interrupt lines raised by this unit since the last poll.
    pub fn take_irq_lines(&mut self) -> Lines {
        let mut lines = Lines(self.raised_irqs);
        let taken = lines.take();
        self.raised_irqs = 0;
        Lines(taken)
    }

    /// Pops the next quadword staged by VU1 `XGKICK` for GIF PATH1.
    pub fn pop_path1_qword(&mut self) -> Option<[u32; 4]> {
        self.xgkick.pop_qword()
    }

    /// Increments the non-serialized code-memory generation counter so any JIT
    /// cache observing this unit invalidates stale compiled microprograms.
    #[inline]
    pub fn bump_code_gen(&mut self) {
        self.code_gen.0 = self.code_gen.0.wrapping_add(1);
    }

    /// Loads one 64-bit micro-instruction pair `(upper, lower)` into code memory
    /// at instruction index `inst_index` (byte offset `inst_index * 8`).
    ///
    /// ps2tek ("VU Instruction Format and Decoding"): the lower 32-bit word is
    /// the lower instruction and the upper 32-bit word is the upper instruction.
    pub fn write_micro_pair(&mut self, inst_index: usize, upper: u32, lower: u32) {
        if self.code.len() < 8 {
            return;
        }
        let off = (inst_index * 8) % self.code.len();
        self.code[off..off + 4].copy_from_slice(&lower.to_le_bytes());
        self.code[off + 4..off + 8].copy_from_slice(&upper.to_le_bytes());
        self.bump_code_gen();
    }

    /// Writes a 128-bit quadword (`[x, y, z, w]`) into VU data memory at
    /// quadword index `qword_index` (byte offset `qword_index * 16`).
    pub fn write_data_qword(&mut self, qword_index: usize, value: [u32; 4]) {
        if self.data.len() < 16 {
            return;
        }
        let off = (qword_index * 16) % self.data.len();
        for (i, word) in value.iter().enumerate() {
            let p = off + i * 4;
            self.data[p..p + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    /// Reads a 128-bit quadword (`[x, y, z, w]`) from VU data memory at
    /// quadword index `qword_index` (byte offset `qword_index * 16`).
    #[must_use]
    pub fn read_data_qword(&self, qword_index: usize) -> [u32; 4] {
        if self.data.len() < 16 {
            return [0; 4];
        }
        let off = (qword_index * 16) % self.data.len();
        let mut out = [0u32; 4];
        for (i, lane) in out.iter_mut().enumerate() {
            let p = off + i * 4;
            *lane = u32::from_le_bytes([
                self.data[p],
                self.data[p + 1],
                self.data[p + 2],
                self.data[p + 3],
            ]);
        }
        out
    }

    /// Returns whether the unit has no running microprogram and no active
    /// asynchronous pipelines.
    #[must_use]
    pub fn is_completely_idle(&self) -> bool {
        !self.running
            && !self.fmac.is_active()
            && !self.fdiv.busy
            && !self.efu.busy
            && !self.xgkick.active
    }

    /// Executes one VU cycle using an explicit typed `(UpperCtrl, UpperOp, LowerOp)`
    /// pair, applying all FMAC/FDIV/EFU/XGKICK pipeline stall rules and advancing
    /// `self.at` by 1.
    ///
    /// Returns `true` if the pair issued, or `false` if the cycle was a stall.
    pub fn step_typed(&mut self, ctrl: UpperCtrl, upper: UpperOp, lower: LowerOp) -> bool {
        let issued = if self.running {
            self.try_issue_pair(ctrl, upper, lower)
        } else {
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
            false
        };
        self.tick_pipelines();
        self.at += 1;
        issued
    }

    /// Returns a [`Device`] view onto this unit's code memory (`Vu0Code`/`Vu1Code`).
    pub fn code_bus(&mut self) -> VuCodeBus<'_> {
        VuCodeBus { vu: self }
    }

    /// Returns a [`Device`] view onto this unit's data memory (`Vu0Data`/`Vu1Data`).
    pub fn data_bus(&mut self) -> VuDataBus<'_> {
        VuDataBus { vu: self }
    }

    fn code_addr_mask(&self) -> u16 {
        let len = self.code.len().max(8);
        (len - 1) as u16
    }

    /// Advances the vector unit by exactly one VU/EE cycle (micro-instruction
    /// issue if running, plus FMAC/FDIV/EFU/XGKICK pipeline ticks).
    pub fn step_one_cycle(&mut self) {
        if self.running {
            let (lower_word, upper_word) = self.fetch_pair();
            let (ctrl, upper_opt) = decode_upper(upper_word);
            let upper = upper_opt.unwrap_or(UpperOp::Nop);
            let lower = if ctrl.i { LowerOp::Loi(lower_word) } else { decode_lower(lower_word) };
            self.try_issue_pair(ctrl, upper, lower);
        } else {
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
        }
        self.tick_pipelines();
        self.at += 1;
    }

    /// The fewest cycles in which the running program can come to an `M` bit or stop: the pairs
    /// up to there, or up to the next jump.
    #[must_use]
    pub fn least_cycles_to_release(&self) -> u64 {
        if self.branch_pending || self.e_delay {
            return 1;
        }
        let mut pairs = 0;
        for i in 0..self.code.len() / 8 {
            let off = (usize::from(self.tpc) + i * 8) % self.code.len();
            let word =
                |o: usize| u32::from_le_bytes(self.code[o..o + 4].try_into().unwrap_or_default());
            let (ctrl, _) = decode_upper(word(off + 4));
            pairs += 1;
            if ctrl.m || ctrl.d || ctrl.t {
                break;
            }
            let lower = if ctrl.i { LowerOp::Nop } else { decode_lower(word(off)) };
            if ctrl.e || lower.is_branch() {
                pairs += 1;
                break;
            }
        }
        pairs.max(1)
    }

    fn fetch_pair(&self) -> (u32, u32) {
        if self.code.len() < 8 {
            return (0, 0);
        }
        let off = usize::from(self.tpc) % self.code.len();
        let lower = u32::from_le_bytes([
            self.code[off],
            self.code[off + 1],
            self.code[off + 2],
            self.code[off + 3],
        ]);
        let upper = u32::from_le_bytes([
            self.code[off + 4],
            self.code[off + 5],
            self.code[off + 6],
            self.code[off + 7],
        ]);
        (lower, upper)
    }

    /// Attempts to issue one upper+lower pair. Returns `false` if stalled.
    fn try_issue_pair(&mut self, ctrl: UpperCtrl, upper: UpperOp, lower: LowerOp) -> bool {
        // 1. XGKICK double-kick stall (ps2tek, "XGKICK Pipeline"): the
        // instruction *after* a second XGKICK stalls until PATH1 completes.
        if self.xgkick.stall_after_second {
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
            return false;
        }
        // 2. FDIV structural/WAITQ stall (ps2tek, "FDIV Pipeline").
        if self.fdiv.busy
            && matches!(
                lower,
                LowerOp::Div { .. } | LowerOp::Sqrt { .. } | LowerOp::Rsqrt { .. } | LowerOp::WaitQ
            )
        {
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
            return false;
        }
        // 3. EFU structural/WAITP stall on VU1 (ps2tek, "EFU Pipeline": writeback
        // stage does not stall, so `should_stall()` is 1 cycle shorter than FDIV).
        if self.unit == Unit::Vu1
            && self.efu.should_stall()
            && matches!(lower, LowerOp::Efu { .. } | LowerOp::WaitP)
        {
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
            return false;
        }
        // 4. FMAC read-after-write hazard check per VF field (ps2tek, "FMAC Pipeline").
        if self.has_fmac_hazard(upper, lower) {
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
            return false;
        }

        // Capture any 1-cycle integer-branch delay hazard from the previous
        // cycle before clearing it for the current pair.
        let branch_delay = (self.vi_branch_delay_reg, self.vi_branch_delay_val);
        self.vi_branch_delay_reg = 0;
        self.vi_branch_delay_val = 0;

        // Compute next PC (handling pending branch delay slot).
        let code_mask = self.code_addr_mask();
        let pc_after = self.tpc.wrapping_add(8) & code_mask;
        let next_pc = if self.branch_pending {
            self.branch_pending = false;
            self.branch_target & code_mask
        } else {
            pc_after
        };
        self.tpc = next_pc;

        // Execute upper and lower pipes with exact simultaneous start-of-cycle
        // register-read semantics using only a 16-byte snapshot of upper's
        // destination VF (zero 512-byte `self.vf` memcpy!).
        if !matches!(upper, UpperOp::Nop) || !matches!(lower, LowerOp::Nop) {
            let saved_vf = upper_dest_vf_reg(upper).map(|r| {
                let idx = usize::from(r);
                (r, self.vf[idx])
            });
            let snap_vi = self.vi;
            let snap_acc = self.acc;
            let snap_q = self.q;
            let snap_p = self.p;
            let snap_i = self.i;
            let snap_r = self.r;
            let snap_mac = self.mac_flags;
            let snap_clip = self.clip_flags;
            let snap_status = self.status_flags;

            if !matches!(upper, UpperOp::Nop) {
                self.exec_upper(upper, &snap_acc, snap_q, snap_i, false);
            }
            if !matches!(lower, LowerOp::Nop) {
                self.exec_lower(
                    lower,
                    saved_vf,
                    &snap_vi,
                    branch_delay,
                    snap_p,
                    snap_r,
                    snap_mac,
                    snap_clip,
                    snap_status,
                    pc_after,
                    false,
                );
            }
        }

        // Apply upper control bits (ps2tek, "Upper Instructions").
        if ctrl.m && self.unit == Unit::Vu0 {
            self.interlock_released = true;
        }
        if ctrl.d || ctrl.t {
            self.running = false;
            self.e_delay = false;
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
            let mut lines = Lines(self.raised_irqs);
            lines.raise_ee(self.unit.irq());
            self.raised_irqs = lines.0;
        } else if self.e_delay {
            // The E-bit delay slot just executed; end microprogram.
            self.running = false;
            self.e_delay = false;
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
        } else if ctrl.e {
            self.e_delay = true;
        }
        true
    }

    fn tick_pipelines(&mut self) {
        self.fmac.tick(&mut self.mac_flags, &mut self.clip_flags, &mut self.status_flags);
        self.fdiv.tick(&mut self.q, &mut self.status_flags);
        if self.unit == Unit::Vu1 {
            self.efu.tick(&mut self.p);
            self.xgkick.tick(&self.data, self.signals.gif_path1_ready);
        }
    }

    fn has_fmac_hazard(&self, upper: UpperOp, lower: LowerOp) -> bool {
        let mut stall = false;
        for_each_fmac_read(upper, lower, |reg, mask| {
            stall |= self.fmac.hazard_stall(reg, mask) > 0
        });
        stall
    }

    #[inline(always)]
    fn vf_val(&self, r: u8) -> [u32; 4] {
        let idx = usize::from(r & 0x1F);
        if idx == 0 { [POS_ZERO, POS_ZERO, POS_ZERO, ONE] } else { self.vf[idx] }
    }

    fn exec_upper(
        &mut self,
        op: UpperOp,
        snap_acc: &[u32; 4],
        snap_q: u32,
        snap_i: u32,
        immediate_flags: bool,
    ) {
        let finish_mac = |vu: &mut Self, dest: FieldMask, lanes: [MacLaneFlags; 4]| {
            let mac = pack_mac_flags(lanes, dest.0);
            if immediate_flags {
                vu.mac_flags = mac;
                update_status_from_mac(&mut vu.status_flags, mac);
            } else {
                vu.fmac.schedule_mac(mac);
            }
        };

        // Helper macro-like closures aren't needed; extract 2 source regs first
        // before mutating `self.vf` so zero 512-byte snapshot is ever copied!
        match op {
            UpperOp::Add { dest, fd, fs, ft } => {
                let (res, fl) = map2_add(dest, self.vf_val(fs), self.vf_val(ft));
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::AddBc { dest, fd, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map2_add(dest, self.vf_val(fs), b);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::AddI { dest, fd, fs } => {
                let (res, fl) = map2_add(dest, self.vf_val(fs), [snap_i; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::AddQ { dest, fd, fs } => {
                let (res, fl) = map2_add(dest, self.vf_val(fs), [snap_q; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::Adda { dest, fs, ft } => {
                let (res, fl) = map2_add(dest, self.vf_val(fs), self.vf_val(ft));
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::AddaBc { dest, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map2_add(dest, self.vf_val(fs), b);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::AddaI { dest, fs } => {
                let (res, fl) = map2_add(dest, self.vf_val(fs), [snap_i; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::AddaQ { dest, fs } => {
                let (res, fl) = map2_add(dest, self.vf_val(fs), [snap_q; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::Sub { dest, fd, fs, ft } => {
                let (res, fl) = map2_sub(dest, self.vf_val(fs), self.vf_val(ft));
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::SubBc { dest, fd, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map2_sub(dest, self.vf_val(fs), b);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::SubI { dest, fd, fs } => {
                let (res, fl) = map2_sub(dest, self.vf_val(fs), [snap_i; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::SubQ { dest, fd, fs } => {
                let (res, fl) = map2_sub(dest, self.vf_val(fs), [snap_q; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::Suba { dest, fs, ft } => {
                let (res, fl) = map2_sub(dest, self.vf_val(fs), self.vf_val(ft));
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::SubaBc { dest, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map2_sub(dest, self.vf_val(fs), b);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::SubaI { dest, fs } => {
                let (res, fl) = map2_sub(dest, self.vf_val(fs), [snap_i; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::SubaQ { dest, fs } => {
                let (res, fl) = map2_sub(dest, self.vf_val(fs), [snap_q; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::Mul { dest, fd, fs, ft } => {
                let (res, fl) = map2_mul(dest, self.vf_val(fs), self.vf_val(ft));
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MulBc { dest, fd, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map2_mul(dest, self.vf_val(fs), b);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MulI { dest, fd, fs } => {
                let (res, fl) = map2_mul(dest, self.vf_val(fs), [snap_i; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MulQ { dest, fd, fs } => {
                let (res, fl) = map2_mul(dest, self.vf_val(fs), [snap_q; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::Mula { dest, fs, ft } => {
                let (res, fl) = map2_mul(dest, self.vf_val(fs), self.vf_val(ft));
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MulaBc { dest, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map2_mul(dest, self.vf_val(fs), b);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MulaI { dest, fs } => {
                let (res, fl) = map2_mul(dest, self.vf_val(fs), [snap_i; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MulaQ { dest, fs } => {
                let (res, fl) = map2_mul(dest, self.vf_val(fs), [snap_q; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::Madd { dest, fd, fs, ft } => {
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), self.vf_val(ft));
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MaddBc { dest, fd, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), b);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MaddI { dest, fd, fs } => {
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), [snap_i; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MaddQ { dest, fd, fs } => {
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), [snap_q; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::Madda { dest, fs, ft } => {
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), self.vf_val(ft));
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MaddaBc { dest, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), b);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MaddaI { dest, fs } => {
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), [snap_i; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MaddaQ { dest, fs } => {
                let (res, fl) = map3_madd(dest, *snap_acc, self.vf_val(fs), [snap_q; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::Msub { dest, fd, fs, ft } => {
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), self.vf_val(ft));
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MsubBc { dest, fd, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), b);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MsubI { dest, fd, fs } => {
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), [snap_i; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::MsubQ { dest, fd, fs } => {
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), [snap_q; 4]);
                self.write_vf_fmac(fd, dest, res, immediate_flags);
                finish_mac(self, dest, fl);
            }
            UpperOp::Msuba { dest, fs, ft } => {
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), self.vf_val(ft));
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MsubaBc { dest, fs, ft, bc } => {
                let b = [self.vf_val(ft)[bc.index()]; 4];
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), b);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MsubaI { dest, fs } => {
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), [snap_i; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::MsubaQ { dest, fs } => {
                let (res, fl) = map3_msub(dest, *snap_acc, self.vf_val(fs), [snap_q; 4]);
                self.write_acc(dest, res);
                finish_mac(self, dest, fl);
            }
            UpperOp::Opmula { fs, ft } => {
                let s = self.vf_val(fs);
                let t = self.vf_val(ft);
                let a = [s[1], s[2], s[0], POS_ZERO];
                let b = [t[2], t[0], t[1], POS_ZERO];
                let (res, fl) = map2_mul(FieldMask::XYZ, a, b);
                self.write_acc(FieldMask::XYZ, res);
                finish_mac(self, FieldMask::XYZ, fl);
            }
            UpperOp::Opmsub { fd, fs, ft } => {
                let s = self.vf_val(fs);
                let t = self.vf_val(ft);
                let a = [s[1], s[2], s[0], POS_ZERO];
                let b = [t[2], t[0], t[1], POS_ZERO];
                let (res, fl) = map3_msub(FieldMask::XYZ, *snap_acc, a, b);
                self.write_vf_fmac(fd, FieldMask::XYZ, res, immediate_flags);
                finish_mac(self, FieldMask::XYZ, fl);
            }
            UpperOp::Max { dest, fd, fs, ft } => {
                let s = self.vf_val(fs);
                let t = self.vf_val(ft);
                let res = [
                    ps2_max(s[0], t[0]),
                    ps2_max(s[1], t[1]),
                    ps2_max(s[2], t[2]),
                    ps2_max(s[3], t[3]),
                ];
                self.write_vf_fmac(fd, dest, res, immediate_flags);
            }
            UpperOp::MaxBc { dest, fd, fs, ft, bc } => {
                let s = self.vf_val(fs);
                let b = self.vf_val(ft)[bc.index()];
                let res = [ps2_max(s[0], b), ps2_max(s[1], b), ps2_max(s[2], b), ps2_max(s[3], b)];
                self.write_vf_fmac(fd, dest, res, immediate_flags);
            }
            UpperOp::MaxI { dest, fd, fs } => {
                let s = self.vf_val(fs);
                let res = [
                    ps2_max(s[0], snap_i),
                    ps2_max(s[1], snap_i),
                    ps2_max(s[2], snap_i),
                    ps2_max(s[3], snap_i),
                ];
                self.write_vf_fmac(fd, dest, res, immediate_flags);
            }
            UpperOp::Mini { dest, fd, fs, ft } => {
                let s = self.vf_val(fs);
                let t = self.vf_val(ft);
                let res = [
                    ps2_min(s[0], t[0]),
                    ps2_min(s[1], t[1]),
                    ps2_min(s[2], t[2]),
                    ps2_min(s[3], t[3]),
                ];
                self.write_vf_fmac(fd, dest, res, immediate_flags);
            }
            UpperOp::MiniBc { dest, fd, fs, ft, bc } => {
                let s = self.vf_val(fs);
                let b = self.vf_val(ft)[bc.index()];
                let res = [ps2_min(s[0], b), ps2_min(s[1], b), ps2_min(s[2], b), ps2_min(s[3], b)];
                self.write_vf_fmac(fd, dest, res, immediate_flags);
            }
            UpperOp::MiniI { dest, fd, fs } => {
                let s = self.vf_val(fs);
                let res = [
                    ps2_min(s[0], snap_i),
                    ps2_min(s[1], snap_i),
                    ps2_min(s[2], snap_i),
                    ps2_min(s[3], snap_i),
                ];
                self.write_vf_fmac(fd, dest, res, immediate_flags);
            }
            UpperOp::Abs { dest, ft, fs } => {
                let s = self.vf_val(fs);
                let res = [ps2_abs(s[0]), ps2_abs(s[1]), ps2_abs(s[2]), ps2_abs(s[3])];
                self.write_vf_fmac(ft, dest, res, immediate_flags);
            }
            UpperOp::Clip { fs, ft } => {
                let bits = clip_flags(self.vf_val(fs), self.vf_val(ft)[3]) as u8;
                if immediate_flags {
                    self.clip_flags = ((self.clip_flags << 6) | u32::from(bits)) & 0xFF_FFFF;
                } else {
                    self.fmac.schedule_clip(bits);
                }
            }
            UpperOp::Itof { dest, ft, fs, frac_bits } => {
                let s = self.vf_val(fs);
                let fb = u32::from(frac_bits);
                let res = [
                    ps2_itof(s[0], fb),
                    ps2_itof(s[1], fb),
                    ps2_itof(s[2], fb),
                    ps2_itof(s[3], fb),
                ];
                self.write_vf_fmac(ft, dest, res, immediate_flags);
            }
            UpperOp::Ftoi { dest, ft, fs, frac_bits } => {
                let s = self.vf_val(fs);
                let fb = u32::from(frac_bits);
                let res = [
                    ps2_ftoi(s[0], fb),
                    ps2_ftoi(s[1], fb),
                    ps2_ftoi(s[2], fb),
                    ps2_ftoi(s[3], fb),
                ];
                self.write_vf_fmac(ft, dest, res, immediate_flags);
            }
            UpperOp::Nop => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_lower(
        &mut self,
        op: LowerOp,
        saved_vf: Option<(u8, [u32; 4])>,
        snap_vi: &[u16; 16],
        branch_delay: (u8, u16),
        snap_p: u32,
        snap_r: u32,
        snap_mac: u16,
        snap_clip: u32,
        snap_status: u16,
        pc_after: u16,
        immediate: bool,
    ) {
        let vf_at = |vu: &Self, r: u8| -> [u32; 4] {
            let idx = r & 0x1F;
            if idx == 0 {
                [POS_ZERO, POS_ZERO, POS_ZERO, ONE]
            } else if let Some((sr, sval)) = saved_vf
                && sr == idx
            {
                sval
            } else {
                vu.vf[usize::from(idx)]
            }
        };
        let vi_at = |r: u8| -> u16 {
            let idx = usize::from(r & 0x0F);
            if idx == 0 { 0 } else { snap_vi[idx] }
        };
        let br_vi_at = |r: u8| -> u16 {
            let idx = r & 0x0F;
            if idx == 0 {
                0
            } else if branch_delay.0 == idx {
                branch_delay.1
            } else {
                snap_vi[usize::from(idx)]
            }
        };

        match op {
            LowerOp::Nop | LowerOp::WaitQ | LowerOp::WaitP | LowerOp::Unknown(_) => {}
            LowerOp::Loi(word) => self.i = word,
            LowerOp::Div { fs, fsf, ft, ftf } => {
                let (res, fl) = ps2_div(vf_at(self, fs)[fsf.index()], vf_at(self, ft)[ftf.index()]);
                self.fdiv.start(FdivPipe::DIV_SQRT_LATENCY, res, fl.invalid, fl.div_zero);
            }
            LowerOp::Sqrt { ft, ftf } => {
                let (res, fl) = ps2_sqrt(vf_at(self, ft)[ftf.index()]);
                self.fdiv.start(FdivPipe::DIV_SQRT_LATENCY, res, fl.invalid, fl.div_zero);
            }
            LowerOp::Rsqrt { fs, fsf, ft, ftf } => {
                let (res, fl) =
                    ps2_rsqrt(vf_at(self, fs)[fsf.index()], vf_at(self, ft)[ftf.index()]);
                self.fdiv.start(FdivPipe::RSQRT_LATENCY, res, fl.invalid, fl.div_zero);
            }
            LowerOp::Iadd { id, is, it } => {
                self.write_vi(id, vi_at(is).wrapping_add(vi_at(it)));
            }
            LowerOp::Isub { id, is, it } => {
                self.write_vi(id, vi_at(is).wrapping_sub(vi_at(it)));
            }
            LowerOp::Iaddi { it, is, imm } => {
                self.write_vi(it, vi_at(is).wrapping_add(imm as u16));
            }
            LowerOp::Iaddiu { it, is, imm } => {
                self.write_vi(it, vi_at(is).wrapping_add(imm & 0x7FFF));
            }
            LowerOp::Isubiu { it, is, imm } => {
                self.write_vi(it, vi_at(is).wrapping_sub(imm & 0x7FFF));
            }
            LowerOp::Iand { id, is, it } => {
                self.write_vi(id, vi_at(is) & vi_at(it));
            }
            LowerOp::Ior { id, is, it } => {
                self.write_vi(id, vi_at(is) | vi_at(it));
            }
            LowerOp::Move { dest, ft, fs } => {
                let v = vf_at(self, fs);
                self.write_vf_fmac(ft, dest, v, immediate);
            }
            LowerOp::Mr32 { dest, ft, fs } => {
                let s = vf_at(self, fs);
                let rotated = [s[1], s[2], s[3], s[0]];
                self.write_vf_fmac(ft, dest, rotated, immediate);
            }
            LowerOp::Lqi { dest, ft, is } => {
                let addr = usize::from(vi_at(is));
                let qw = self.read_data_qword(addr);
                self.write_vf_fmac(ft, dest, qw, immediate);
                self.write_vi(is, vi_at(is).wrapping_add(1));
            }
            LowerOp::Sqi { dest, fs, it } => {
                let addr = usize::from(vi_at(it));
                let mut qw = self.read_data_qword(addr);
                let src = vf_at(self, fs);
                for (lane, &val) in src.iter().enumerate() {
                    if dest.lane(lane) {
                        qw[lane] = val;
                    }
                }
                self.write_data_qword(addr, qw);
                self.write_vi(it, vi_at(it).wrapping_add(1));
            }
            LowerOp::Lqd { dest, ft, is } => {
                let next = vi_at(is).wrapping_sub(1);
                self.write_vi(is, next);
                let qw = self.read_data_qword(usize::from(next));
                self.write_vf_fmac(ft, dest, qw, immediate);
            }
            LowerOp::Sqd { dest, fs, it } => {
                let next = vi_at(it).wrapping_sub(1);
                self.write_vi(it, next);
                let mut qw = self.read_data_qword(usize::from(next));
                let src = vf_at(self, fs);
                for (lane, &val) in src.iter().enumerate() {
                    if dest.lane(lane) {
                        qw[lane] = val;
                    }
                }
                self.write_data_qword(usize::from(next), qw);
            }
            LowerOp::Lq { dest, ft, is, offset } => {
                let addr = usize::from(vi_at(is).wrapping_add(offset as u16));
                let qw = self.read_data_qword(addr);
                self.write_vf_fmac(ft, dest, qw, immediate);
            }
            LowerOp::Sq { dest, fs, it, offset } => {
                let addr = usize::from(vi_at(it).wrapping_add(offset as u16));
                let mut qw = self.read_data_qword(addr);
                let src = vf_at(self, fs);
                for (lane, &val) in src.iter().enumerate() {
                    if dest.lane(lane) {
                        qw[lane] = val;
                    }
                }
                self.write_data_qword(addr, qw);
            }
            LowerOp::Mtir { it, fs, fsf } => {
                let v = vf_at(self, fs)[fsf.index()] as u16;
                self.write_vi(it, v);
            }
            LowerOp::Mfir { dest, ft, is } => {
                let ext = i32::from(vi_at(is) as i16) as u32;
                self.write_vf_fmac(ft, dest, [ext; 4], immediate);
            }
            LowerOp::Ilwr { dest, it, is } => {
                let qw = self.read_data_qword(usize::from(vi_at(is)));
                let lane = first_mask_lane(dest);
                self.write_vi(it, qw[lane] as u16);
            }
            LowerOp::Iswr { dest, it, is } => {
                let addr = usize::from(vi_at(is));
                let mut qw = self.read_data_qword(addr);
                let val = u32::from(vi_at(it));
                for (lane, slot) in qw.iter_mut().enumerate() {
                    if dest.lane(lane) {
                        *slot = val;
                    }
                }
                self.write_data_qword(addr, qw);
            }
            LowerOp::Ilw { dest, it, is, offset } => {
                let addr = usize::from(vi_at(is).wrapping_add(offset as u16));
                let qw = self.read_data_qword(addr);
                let lane = first_mask_lane(dest);
                self.write_vi(it, qw[lane] as u16);
            }
            LowerOp::Isw { dest, it, is, offset } => {
                let addr = usize::from(vi_at(is).wrapping_add(offset as u16));
                let mut qw = self.read_data_qword(addr);
                let val = u32::from(vi_at(it));
                for (lane, slot) in qw.iter_mut().enumerate() {
                    if dest.lane(lane) {
                        *slot = val;
                    }
                }
                self.write_data_qword(addr, qw);
            }
            LowerOp::Rnext { dest, ft } => {
                // 23-bit maximal-length LFSR (x^23 + x^5 + 1), deduced and verified
                // against all 20 empirical transitions in `ps2autotests` (`97469ff`)
                // `vu/lower/random.elf`.
                let r23 = snap_r & 0x007F_FFFF;
                let feedback = ((r23 >> 4) ^ (r23 >> 22)) & 1;
                let next = ((r23 << 1) & 0x007F_FFFF) | feedback;
                self.r = 0x3F80_0000 | next;
                self.write_vf_fmac(ft, dest, [self.r; 4], immediate);
            }
            LowerOp::Rget { dest, ft } => {
                let val = 0x3F80_0000 | (snap_r & 0x007F_FFFF);
                self.write_vf_fmac(ft, dest, [val; 4], immediate);
            }
            LowerOp::Rinit { fs, fsf } => {
                self.r = 0x3F80_0000 | (vf_at(self, fs)[fsf.index()] & 0x007F_FFFF);
            }
            LowerOp::Rxor { fs, fsf } => {
                self.r = 0x3F80_0000 | ((snap_r ^ vf_at(self, fs)[fsf.index()]) & 0x007F_FFFF);
            }
            LowerOp::Fmand { it, is } => {
                // ps2tek, "VU Registers": FMAND reads MAC flags in register read
                // stage (seeing the 4-cycle delayed snapshot).
                self.write_vi(it, vi_at(is) & snap_mac);
            }
            LowerOp::Fmeq { it, is } => {
                self.write_vi(it, u16::from(vi_at(is) == snap_mac));
            }
            LowerOp::Fmor { it, is } => {
                self.write_vi(it, vi_at(is) | snap_mac);
            }
            LowerOp::Fcset { imm24 } => {
                self.clip_flags = imm24 & 0x00FF_FFFF;
            }
            LowerOp::Fcget { it } => {
                // Low 12 bits of the 24-bit CLIP register (`ps2autotests` `97469ff`,
                // `vu/upper/clip.elf` Multi test).
                self.write_vi(it, (snap_clip & 0x0FFF) as u16);
            }
            LowerOp::Fcand { imm24 } => {
                self.write_vi(1, u16::from((snap_clip & (imm24 & 0x00FF_FFFF)) != 0));
            }
            LowerOp::Fcor { imm24 } => {
                self.write_vi(1, u16::from(((snap_clip | imm24) & 0x00FF_FFFF) == 0x00FF_FFFF));
            }
            LowerOp::Fceq { imm24 } => {
                self.write_vi(1, u16::from((snap_clip & 0x00FF_FFFF) == (imm24 & 0x00FF_FFFF)));
            }
            LowerOp::Fsset { imm12 } => {
                let sticky = imm12 & 0x0FC0;
                if immediate {
                    self.status_flags = (self.status_flags & 0x003F) | sticky;
                } else {
                    self.fmac.schedule_status_set(sticky);
                }
            }
            LowerOp::Fsand { it, imm12 } => {
                self.write_vi(it, snap_status & (imm12 & 0x0FFF));
            }
            LowerOp::Fsor { it, imm12 } => {
                // Bitwise OR of Status flags with imm12 (`ps2autotests` `97469ff`,
                // `vu/test_runner.cpp` reads Status via `FSOR(VI01, 0)`).
                self.write_vi(it, (snap_status | imm12) & 0x0FFF);
            }
            LowerOp::Fseq { it, imm12 } => {
                self.write_vi(it, u16::from((snap_status & 0x0FFF) == (imm12 & 0x0FFF)));
            }
            LowerOp::Xitop { it } => {
                self.write_vi(it, self.signals.vif_itop & 0x03FF);
            }
            LowerOp::Xtop { it } => {
                if self.unit == Unit::Vu1 {
                    self.write_vi(it, self.signals.vif_top & 0x03FF);
                }
            }
            LowerOp::XgKick { is } => {
                if self.unit == Unit::Vu1 {
                    let byte_addr = (vi_at(is) & 0x03FF) << 4;
                    self.xgkick.kick(byte_addr);
                }
            }
            LowerOp::Efu { op, fs, fsf } => {
                if self.unit == Unit::Vu1 {
                    let res = eval_efu(op, vf_at(self, fs), fsf);
                    self.efu.commit_writeback(&mut self.p);
                    self.efu.start(op.latency(), res);
                }
            }
            LowerOp::Mfp { dest, ft } => {
                if self.unit == Unit::Vu1 {
                    self.write_vf_fmac(ft, dest, [snap_p; 4], immediate);
                }
            }
            LowerOp::Branch { offset } => {
                self.schedule_rel_branch(pc_after, offset);
            }
            LowerOp::BranchAndLink { it, offset } => {
                let link = (pc_after.wrapping_add(8) & self.code_addr_mask()) >> 3;
                self.write_vi(it, link);
                self.schedule_rel_branch(pc_after, offset);
            }
            LowerOp::Ibeq { is, it, offset } => {
                if br_vi_at(is) == br_vi_at(it) {
                    self.schedule_rel_branch(pc_after, offset);
                }
            }
            LowerOp::Ibne { is, it, offset } => {
                if br_vi_at(is) != br_vi_at(it) {
                    self.schedule_rel_branch(pc_after, offset);
                }
            }
            LowerOp::Ibltz { is, offset } => {
                if (br_vi_at(is) as i16) < 0 {
                    self.schedule_rel_branch(pc_after, offset);
                }
            }
            LowerOp::Ibgtz { is, offset } => {
                if (br_vi_at(is) as i16) > 0 {
                    self.schedule_rel_branch(pc_after, offset);
                }
            }
            LowerOp::Iblez { is, offset } => {
                if (br_vi_at(is) as i16) <= 0 {
                    self.schedule_rel_branch(pc_after, offset);
                }
            }
            LowerOp::Ibgez { is, offset } => {
                if (br_vi_at(is) as i16) >= 0 {
                    self.schedule_rel_branch(pc_after, offset);
                }
            }
            LowerOp::Jr { is } => {
                self.branch_pending = true;
                self.branch_target = vi_at(is).wrapping_mul(8) & self.code_addr_mask();
            }
            LowerOp::Jalr { it, is } => {
                let link = (pc_after.wrapping_add(8) & self.code_addr_mask()) >> 3;
                self.write_vi(it, link);
                self.branch_pending = true;
                self.branch_target = vi_at(is).wrapping_mul(8) & self.code_addr_mask();
            }
        }

        if !immediate
            && let Some(reg) = op.vi_branch_hazard_reg()
            && !(matches!(op, LowerOp::Xtop { .. }) && self.unit != Unit::Vu1)
        {
            self.vi_branch_delay_reg = reg;
            self.vi_branch_delay_val = snap_vi[usize::from(reg)];
        }
    }

    fn schedule_rel_branch(&mut self, pc_after: u16, offset: i16) {
        let disp = offset.wrapping_mul(8) as u16;
        self.branch_pending = true;
        self.branch_target = pc_after.wrapping_add(disp) & self.code_addr_mask();
    }

    fn write_vf_fmac(&mut self, reg: u8, mask: FieldMask, value: [u32; 4], immediate: bool) {
        self.write_vf(reg, mask, value);
        if !immediate {
            self.fmac.record_write(reg & 0x1F, mask.0);
        }
    }

    fn write_acc(&mut self, mask: FieldMask, value: [u32; 4]) {
        for (lane, &val) in value.iter().enumerate() {
            if mask.lane(lane) {
                self.acc[lane] = val;
            }
        }
    }

    fn normalize_after_load(&mut self) {
        let len = self.unit.mem_len();
        self.code.resize(len, 0);
        self.data.resize(len, 0);
        self.vf[0] = [POS_ZERO, POS_ZERO, POS_ZERO, ONE];
        self.vi[0] = 0;
        let code_mask = self.code_addr_mask();
        self.tpc = (self.tpc & !7) & code_mask;
        self.branch_target = (self.branch_target & !7) & code_mask;
        self.xgkick.out_head %= PATH1_QUEUE_QWORDS as u8;
        self.xgkick.out_len = self.xgkick.out_len.min(PATH1_QUEUE_QWORDS as u8);
        let data_mask = ((len - 16) as u16) & !0x0F;
        self.xgkick.addr &= data_mask;
        self.xgkick.queued_addr &= data_mask;
        self.clip_flags &= 0x00FF_FFFF;
        self.status_flags &= 0x0FFF;
        self.vu1_fbrst_pending &= 0x07;
        if self.vi_branch_delay_reg > 15 {
            self.vi_branch_delay_reg = 0;
            self.vi_branch_delay_val = 0;
        }
        for entry in &mut self.fmac.flags {
            entry.status_sticky &= 0x0FC0;
        }
        self.bump_code_gen();
    }

    #[inline]
    fn read_cop2_ctrl(&self, rd: u8) -> i32 {
        // Control register map and read masks verified against `ps2autotests`
        // (`97469ff`) `cpu/vu0_macro/transfer.elf` and `integer.elf`, with flag
        // bit layouts from ps2tek (`1c91660`, "VU Registers").
        match rd & 0x1F {
            0..=15 => i32::from(self.read_vi(rd)),
            16 => i32::from(self.status_flags & 0x0FFF),
            17 => i32::from(self.mac_flags),
            18 => (self.clip_flags & 0x00FF_FFFF) as i32,
            19 => 0x0000_2E30,
            20 => (self.r & 0x007F_FFFF) as i32,
            21 => self.i as i32,
            22 => self.q as i32,
            24 => 0x0000_0C0C,
            26 => i32::from(self.tpc >> 3),
            27 => i32::from(self.cmsar0),
            29 => {
                let vpu_stat = u16::from(self.running) | (u16::from(self.vu1_running) << 8);
                i32::from(vpu_stat)
            }
            31 => i32::from(self.cmsar1),
            _ => 0,
        }
    }

    #[inline]
    fn write_cop2_ctrl(&mut self, rd: u8, val: u32) {
        // Control register write masks verified against `ps2autotests`
        // (`97469ff`) `cpu/vu0_macro/transfer.elf`.
        match rd & 0x1F {
            0..=15 => self.write_vi(rd, val as u16),
            16 => {
                // Sticky bits 11..6 (`0x0FC0`) are writable; current flags 5..0 are read-only.
                self.fmac.clear_pending_status_set();
                self.status_flags = (self.status_flags & 0x003F) | ((val as u16) & 0x0FC0);
            }
            18 => self.clip_flags = val & 0x00FF_FFFF,
            20 => self.r = 0x3F80_0000 | (val & 0x007F_FFFF),
            21 => self.i = val,
            22 => self.q = val,
            27 => self.cmsar0 = val as u16,
            28 => {
                let vu0_bits = (val & 0x03) as u8;
                if vu0_bits != 0 {
                    self.apply_fbrst(vu0_bits);
                }
                let vu1_bits = ((val >> 8) & 0x03) as u8;
                if vu1_bits != 0 {
                    self.vu1_fbrst_pending |= vu1_bits;
                    self.vu1_running = false;
                }
            }
            31 => {
                self.cmsar1 = val as u16;
                self.vu1_fbrst_pending |= 0x04;
                self.vu1_running = true;
            }
            _ => {}
        }
    }
}

/// Calls `check` with each vector register, and its fields as a [`FieldMask`], that the
/// pair waits for when an earlier pair wrote it ([`FMAC_LATENCY`]).
pub fn for_each_fmac_read(upper: UpperOp, lower: LowerOp, mut check: impl FnMut(u8, u8)) {
    match upper {
        UpperOp::Add { dest, fs, ft, .. }
        | UpperOp::Sub { dest, fs, ft, .. }
        | UpperOp::Mul { dest, fs, ft, .. }
        | UpperOp::Madd { dest, fs, ft, .. }
        | UpperOp::Msub { dest, fs, ft, .. }
        | UpperOp::Max { dest, fs, ft, .. }
        | UpperOp::Mini { dest, fs, ft, .. }
        | UpperOp::Adda { dest, fs, ft }
        | UpperOp::Suba { dest, fs, ft }
        | UpperOp::Mula { dest, fs, ft }
        | UpperOp::Madda { dest, fs, ft }
        | UpperOp::Msuba { dest, fs, ft } => {
            check(fs, dest.0);
            check(ft, dest.0);
        }
        UpperOp::AddBc { dest, fs, ft, bc, .. }
        | UpperOp::SubBc { dest, fs, ft, bc, .. }
        | UpperOp::MulBc { dest, fs, ft, bc, .. }
        | UpperOp::MaddBc { dest, fs, ft, bc, .. }
        | UpperOp::MsubBc { dest, fs, ft, bc, .. }
        | UpperOp::MaxBc { dest, fs, ft, bc, .. }
        | UpperOp::MiniBc { dest, fs, ft, bc, .. }
        | UpperOp::AddaBc { dest, fs, ft, bc }
        | UpperOp::SubaBc { dest, fs, ft, bc }
        | UpperOp::MulaBc { dest, fs, ft, bc }
        | UpperOp::MaddaBc { dest, fs, ft, bc }
        | UpperOp::MsubaBc { dest, fs, ft, bc } => {
            check(fs, dest.0);
            check(ft, 1 << (3 - bc.index()));
        }
        UpperOp::AddI { dest, fs, .. }
        | UpperOp::AddQ { dest, fs, .. }
        | UpperOp::SubI { dest, fs, .. }
        | UpperOp::SubQ { dest, fs, .. }
        | UpperOp::MulI { dest, fs, .. }
        | UpperOp::MulQ { dest, fs, .. }
        | UpperOp::MaddI { dest, fs, .. }
        | UpperOp::MaddQ { dest, fs, .. }
        | UpperOp::MsubI { dest, fs, .. }
        | UpperOp::MsubQ { dest, fs, .. }
        | UpperOp::MaxI { dest, fs, .. }
        | UpperOp::MiniI { dest, fs, .. }
        | UpperOp::AddaI { dest, fs }
        | UpperOp::AddaQ { dest, fs }
        | UpperOp::SubaI { dest, fs }
        | UpperOp::SubaQ { dest, fs }
        | UpperOp::MulaI { dest, fs }
        | UpperOp::MulaQ { dest, fs }
        | UpperOp::MaddaI { dest, fs }
        | UpperOp::MaddaQ { dest, fs }
        | UpperOp::MsubaI { dest, fs }
        | UpperOp::MsubaQ { dest, fs }
        | UpperOp::Abs { dest, fs, .. }
        | UpperOp::Itof { dest, fs, .. }
        | UpperOp::Ftoi { dest, fs, .. } => {
            check(fs, dest.0);
        }
        UpperOp::Opmula { fs, ft } | UpperOp::Opmsub { fs, ft, .. } => {
            check(fs, FieldMask::XYZ.0);
            check(ft, FieldMask::XYZ.0);
        }
        UpperOp::Clip { fs, ft } => {
            check(fs, FieldMask::XYZ.0);
            check(ft, FieldMask::W.0);
        }
        UpperOp::Nop => {}
    }

    match lower {
        LowerOp::Move { dest, fs, .. }
        | LowerOp::Sqi { dest, fs, .. }
        | LowerOp::Sqd { dest, fs, .. }
        | LowerOp::Sq { dest, fs, .. } => check(fs, dest.0),
        LowerOp::Mr32 { dest, fs, .. } => {
            // MR32 reads lane `(i + 1) % 4` for each enabled dest lane `i`.
            let mut src_mask = 0u8;
            for lane in 0..4 {
                if dest.lane(lane) {
                    let src = (lane + 1) & 3;
                    src_mask |= 1 << (3 - src);
                }
            }
            check(fs, src_mask);
        }
        LowerOp::Mtir { fs, fsf, .. } | LowerOp::Rinit { fs, fsf } | LowerOp::Rxor { fs, fsf } => {
            check(fs, 1 << (3 - fsf.index()))
        }
        LowerOp::Div { fs, fsf, ft, ftf } | LowerOp::Rsqrt { fs, fsf, ft, ftf } => {
            check(fs, 1 << (3 - fsf.index()));
            check(ft, 1 << (3 - ftf.index()));
        }
        LowerOp::Sqrt { ft, ftf } => check(ft, 1 << (3 - ftf.index())),
        LowerOp::Efu { op, fs, fsf } => match op {
            EfuOp::Eatan
            | EfuOp::Eexp
            | EfuOp::Ercpr
            | EfuOp::Ersqrt
            | EfuOp::Esin
            | EfuOp::Esqrt => check(fs, 1 << (3 - fsf.index())),
            EfuOp::EatanXy => check(fs, FieldMask::X.0 | FieldMask::Y.0),
            EfuOp::EatanXz => check(fs, FieldMask::X.0 | FieldMask::Z.0),
            EfuOp::Eleng | EfuOp::Erleng | EfuOp::Ersadd | EfuOp::Esadd => {
                check(fs, FieldMask::XYZ.0)
            }
            EfuOp::Esum => check(fs, FieldMask::XYZW.0),
        },
        _ => {}
    }
}

/// So many cycles after a pair wrote a vector register the first pair that reads it issues.
pub const FMAC_LATENCY: usize = 4;

/// Calls `write` with each vector register, and its fields as a [`FieldMask`], for which
/// later pairs may have to wait after this one.
pub fn for_each_fmac_write(upper: UpperOp, lower: LowerOp, mut write: impl FnMut(u8, u8)) {
    match upper {
        UpperOp::Add { dest, fd, .. }
        | UpperOp::AddBc { dest, fd, .. }
        | UpperOp::AddI { dest, fd, .. }
        | UpperOp::AddQ { dest, fd, .. }
        | UpperOp::Sub { dest, fd, .. }
        | UpperOp::SubBc { dest, fd, .. }
        | UpperOp::SubI { dest, fd, .. }
        | UpperOp::SubQ { dest, fd, .. }
        | UpperOp::Mul { dest, fd, .. }
        | UpperOp::MulBc { dest, fd, .. }
        | UpperOp::MulI { dest, fd, .. }
        | UpperOp::MulQ { dest, fd, .. }
        | UpperOp::Madd { dest, fd, .. }
        | UpperOp::MaddBc { dest, fd, .. }
        | UpperOp::MaddI { dest, fd, .. }
        | UpperOp::MaddQ { dest, fd, .. }
        | UpperOp::Msub { dest, fd, .. }
        | UpperOp::MsubBc { dest, fd, .. }
        | UpperOp::MsubI { dest, fd, .. }
        | UpperOp::MsubQ { dest, fd, .. }
        | UpperOp::Max { dest, fd, .. }
        | UpperOp::MaxBc { dest, fd, .. }
        | UpperOp::MaxI { dest, fd, .. }
        | UpperOp::Mini { dest, fd, .. }
        | UpperOp::MiniBc { dest, fd, .. }
        | UpperOp::MiniI { dest, fd, .. } => write(fd, dest.0),
        UpperOp::Opmsub { fd, .. } => write(fd, FieldMask::XYZ.0),
        UpperOp::Abs { dest, ft, .. }
        | UpperOp::Itof { dest, ft, .. }
        | UpperOp::Ftoi { dest, ft, .. } => write(ft, dest.0),
        _ => {}
    }
    match lower {
        LowerOp::Move { dest, ft, .. }
        | LowerOp::Mr32 { dest, ft, .. }
        | LowerOp::Lq { dest, ft, .. }
        | LowerOp::Lqi { dest, ft, .. }
        | LowerOp::Lqd { dest, ft, .. }
        | LowerOp::Mfir { dest, ft, .. }
        | LowerOp::Rnext { dest, ft }
        | LowerOp::Rget { dest, ft }
        | LowerOp::Mfp { dest, ft } => write(ft, dest.0),
        _ => {}
    }
}

impl Timed for Vu {
    fn next_event(&self) -> Cycle {
        if self.is_completely_idle() {
            return NEVER;
        }
        let slice = self.slice_cycles.max(1);
        let mut delta = slice;
        if !self.running {
            if self.fdiv.busy && self.fdiv.cycles_left > 0 {
                delta = delta.min(u64::from(self.fdiv.cycles_left));
            }
            if self.unit == Unit::Vu1 && self.efu.busy && self.efu.cycles_left > 0 {
                delta = delta.min(u64::from(self.efu.cycles_left));
            }
            if let Some(flag_due) = self.fmac.soonest_event() {
                delta = delta.min(flag_due);
            }
            if self.unit == Unit::Vu1 && self.xgkick.active && self.signals.gif_path1_ready {
                let room = PATH1_QUEUE_QWORDS.saturating_sub(usize::from(self.xgkick.out_len));
                delta = delta.min((room as u64).max(1));
            }
        }
        self.at.saturating_add(delta.max(1))
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        while self.at < to {
            if self.is_completely_idle() {
                self.at = to;
                break;
            }
            if !self.running && !self.e_delay && !self.efu.busy && !self.xgkick.active {
                while self.at < to && self.fmac.is_active() {
                    self.fmac.tick(
                        &mut self.mac_flags,
                        &mut self.clip_flags,
                        &mut self.status_flags,
                    );
                    self.fdiv.tick(&mut self.q, &mut self.status_flags);
                    self.at += 1;
                }
                if self.at < to && self.fdiv.busy {
                    let taken =
                        self.fdiv.advance(to - self.at, &mut self.q, &mut self.status_flags);
                    self.at += taken;
                }
                if !self.fmac.is_active() && !self.fdiv.busy {
                    self.at = to;
                }
                break;
            }
            self.step_one_cycle();
        }
    }
}

impl Vu {
    /// Advances the VU up to `to`, stopping at the exact cycle the unit becomes
    /// ready for a stalled VIF (`!running` and, when `wait_path1` is set, also
    /// `!xgkick.active && xgkick.out_len == 0`) without fast-forwarding `self.at`
    /// past that completion cycle.
    pub fn catch_up_until_vif_ready(&mut self, to: Cycle, wait_path1: bool) {
        if to <= self.at {
            return;
        }
        while self.at < to {
            if !self.running && (!wait_path1 || (!self.xgkick.active && self.xgkick.out_len == 0)) {
                break;
            }
            if self.is_completely_idle() {
                break;
            }
            self.step_one_cycle();
        }
    }
}

impl Cop2 for Vu {
    fn exec_cop2(&mut self, word: u32, rt_value: [u32; 4], now: Cycle) -> Cop2Outcome {
        if now > self.at {
            if !self.running && !self.fdiv.busy && !self.efu.busy {
                if self.fmac.is_active() {
                    let steps = (now - self.at).min(4);
                    self.fmac.advance_by(
                        steps,
                        &mut self.mac_flags,
                        &mut self.clip_flags,
                        &mut self.status_flags,
                    );
                }
                self.at = now;
            } else {
                self.catch_up(now);
            }
        }
        // Fast-path direct dispatch for the hottest COP2 control/transfer/launch
        // opcodes without materializing the full `Cop2Instr` enum.
        if (word >> 26) == 0x12 {
            let fmt = ((word >> 21) & 0x1F) as u8;
            let rt = ((word >> 16) & 0x1F) as u8;
            let rd = ((word >> 11) & 0x1F) as u8;
            let interlock = (word & 1) != 0;
            match fmt {
                0x01 => {
                    if interlock && self.running {
                        return Cop2Outcome::Stalled;
                    }
                    return Cop2Outcome::WriteGpr { rt, value: self.read_vf(rd) };
                }
                0x02 => {
                    if interlock && self.running {
                        return Cop2Outcome::Stalled;
                    }
                    return Cop2Outcome::WriteGpr32 { rt, value: self.read_cop2_ctrl(rd) };
                }
                0x05 => {
                    if interlock && self.running && !self.interlock_released {
                        return Cop2Outcome::Stalled;
                    }
                    if interlock {
                        self.interlock_released = false;
                    }
                    self.write_vf(rd, FieldMask::XYZW, rt_value);
                    return Cop2Outcome::Completed;
                }
                0x06 => {
                    if interlock && self.running && !self.interlock_released {
                        return Cop2Outcome::Stalled;
                    }
                    if interlock {
                        self.interlock_released = false;
                    }
                    self.write_cop2_ctrl(rd, rt_value[0]);
                    return Cop2Outcome::Completed;
                }
                0x10..=0x1F => {
                    let func = (word & 0x3F) as u8;
                    if func == 0x38 {
                        if self.running {
                            return Cop2Outcome::Stalled;
                        }
                        let byte_addr = (((word >> 6) & 0x7FFF) as u16).wrapping_mul(8);
                        self.start_micro(byte_addr);
                        return Cop2Outcome::Completed;
                    }
                    if func == 0x39 {
                        if self.running {
                            return Cop2Outcome::Stalled;
                        }
                        let byte_addr = self.cmsar0.wrapping_mul(8);
                        self.start_micro(byte_addr);
                        return Cop2Outcome::Completed;
                    }
                    if func >= 0x3C {
                        let op2 = (func & 3) | ((((word >> 6) & 0x1F) as u8) << 2);
                        match op2 {
                            0x1F => {
                                // VCLIP: immediate CLIP flags update (zero snap_acc/decode_cop2)
                                if self.running {
                                    return Cop2Outcome::Stalled;
                                }
                                let bits = clip_flags(self.vf_val(rd), self.vf_val(rt)[3]) as u8;
                                self.clip_flags =
                                    ((self.clip_flags << 6) | u32::from(bits)) & 0xFF_FFFF;
                                return Cop2Outcome::Completed;
                            }
                            0x38 => {
                                // VDIV
                                if self.running || self.fdiv.busy {
                                    return Cop2Outcome::Stalled;
                                }
                                let fsf = ((word >> 21) & 3) as usize;
                                let ftf = ((word >> 23) & 3) as usize;
                                let (res, fl) = ps2_div(self.vf_val(rd)[fsf], self.vf_val(rt)[ftf]);
                                self.fdiv.start(
                                    FdivPipe::DIV_SQRT_LATENCY,
                                    res,
                                    fl.invalid,
                                    fl.div_zero,
                                );
                                return Cop2Outcome::Completed;
                            }
                            0x39 => {
                                // VSQRT
                                if self.running || self.fdiv.busy {
                                    return Cop2Outcome::Stalled;
                                }
                                let ftf = ((word >> 23) & 3) as usize;
                                let (res, fl) = ps2_sqrt(self.vf_val(rt)[ftf]);
                                self.fdiv.start(
                                    FdivPipe::DIV_SQRT_LATENCY,
                                    res,
                                    fl.invalid,
                                    fl.div_zero,
                                );
                                return Cop2Outcome::Completed;
                            }
                            0x3A => {
                                // VRSQRT
                                if self.running || self.fdiv.busy {
                                    return Cop2Outcome::Stalled;
                                }
                                let fsf = ((word >> 21) & 3) as usize;
                                let ftf = ((word >> 23) & 3) as usize;
                                let (res, fl) =
                                    ps2_rsqrt(self.vf_val(rd)[fsf], self.vf_val(rt)[ftf]);
                                self.fdiv.start(
                                    FdivPipe::RSQRT_LATENCY,
                                    res,
                                    fl.invalid,
                                    fl.div_zero,
                                );
                                return Cop2Outcome::Completed;
                            }
                            0x3B => {
                                // VWAITQ
                                if self.running || self.fdiv.busy {
                                    return Cop2Outcome::Stalled;
                                }
                                return Cop2Outcome::Completed;
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        match decode_cop2(word) {
            Cop2Instr::Qmfc2 { rt, rd, interlock } => {
                if interlock && self.running {
                    return Cop2Outcome::Stalled;
                }
                Cop2Outcome::WriteGpr { rt, value: self.read_vf(rd) }
            }
            Cop2Instr::Qmtc2 { rd, interlock, .. } => {
                if interlock && self.running && !self.interlock_released {
                    return Cop2Outcome::Stalled;
                }
                if interlock {
                    self.interlock_released = false;
                }
                self.write_vf(rd, FieldMask::XYZW, rt_value);
                Cop2Outcome::Completed
            }
            Cop2Instr::Cfc2 { rt, rd, interlock } => {
                if interlock && self.running {
                    return Cop2Outcome::Stalled;
                }
                Cop2Outcome::WriteGpr32 { rt, value: self.read_cop2_ctrl(rd) }
            }
            Cop2Instr::Ctc2 { rd, interlock, .. } => {
                if interlock && self.running && !self.interlock_released {
                    return Cop2Outcome::Stalled;
                }
                if interlock {
                    self.interlock_released = false;
                }
                self.write_cop2_ctrl(rd, rt_value[0]);
                Cop2Outcome::Completed
            }
            Cop2Instr::Branch { on_true, likely, offset } => {
                // ps2tek lists BC2F/BC2T/BC2FL/BC2TL in the BC2 table; whether
                // the condition bit is VU0 running (`VPU-STAT` bit 0) is not
                // explicitly stated in ps2tek and awaits `ps2autotests` `vu/`.
                let cond = self.running;
                let taken = if on_true { cond } else { !cond };
                Cop2Outcome::Branch { taken, likely, offset }
            }
            Cop2Instr::CallMs { imm15 } => {
                if self.running {
                    return Cop2Outcome::Stalled;
                }
                let byte_addr = imm15.wrapping_mul(8);
                self.start_micro(byte_addr);
                Cop2Outcome::Completed
            }
            Cop2Instr::CallMsr => {
                if self.running {
                    return Cop2Outcome::Stalled;
                }
                let byte_addr = self.cmsar0.wrapping_mul(8);
                self.start_micro(byte_addr);
                Cop2Outcome::Completed
            }
            Cop2Instr::Upper(op) => {
                if self.running {
                    return Cop2Outcome::Stalled;
                }
                let snap_acc = self.acc;
                let snap_q = self.q;
                let snap_i = self.i;
                self.exec_upper(op, &snap_acc, snap_q, snap_i, true);
                Cop2Outcome::Completed
            }
            Cop2Instr::Lower(op) => {
                if self.running {
                    return Cop2Outcome::Stalled;
                }
                if self.fdiv.busy
                    && matches!(
                        op,
                        LowerOp::Div { .. }
                            | LowerOp::Sqrt { .. }
                            | LowerOp::Rsqrt { .. }
                            | LowerOp::WaitQ
                    )
                {
                    return Cop2Outcome::Stalled;
                }
                let snap_vi = self.vi;
                let snap_p = self.p;
                let snap_r = self.r;
                let snap_mac = self.mac_flags;
                let snap_clip = self.clip_flags;
                let snap_status = self.status_flags;
                let pc_after = self.tpc;
                self.exec_lower(
                    op,
                    None,
                    &snap_vi,
                    (0, 0),
                    snap_p,
                    snap_r,
                    snap_mac,
                    snap_clip,
                    snap_status,
                    pc_after,
                    true,
                );
                Cop2Outcome::Completed
            }
            Cop2Instr::Reserved(w) => Cop2Outcome::Reserved(w),
        }
    }

    fn lqc2(&mut self, ft: u8, value: [u32; 4], now: Cycle) {
        self.catch_up(now);
        self.write_vf(ft, FieldMask::XYZW, value);
    }

    fn sqc2(&mut self, ft: u8, now: Cycle) -> [u32; 4] {
        self.catch_up(now);
        self.read_vf(ft)
    }
}

/// Bus [`Device`] adapter for a vector unit's code memory
/// ([`ps2_types::map::Region::Vu0Code`] or `Vu1Code`).
///
/// Catches the unit up to `now` before any read or write (`docs/architecture.md`).
/// Bus access cost is not known from ps2tek (`1c91660`) and returns `0`.
pub struct VuCodeBus<'a> {
    vu: &'a mut Vu,
}

impl Device for VuCodeBus<'_> {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.vu.catch_up(now);
        (read_mem_u8(&self.vu.code, offset), 0)
    }
    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.vu.catch_up(now);
        (read_mem_u16(&self.vu.code, offset), 0)
    }
    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.vu.catch_up(now);
        (read_mem_u32(&self.vu.code, offset), 0)
    }
    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.vu.catch_up(now);
        (read_mem_u64(&self.vu.code, offset), 0)
    }
    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.vu.catch_up(now);
        (read_mem_u128(&self.vu.code, offset), 0)
    }
    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.code, offset, &[value]);
        self.vu.bump_code_gen();
        0
    }
    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.code, offset, &value.to_le_bytes());
        self.vu.bump_code_gen();
        0
    }
    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.code, offset, &value.to_le_bytes());
        self.vu.bump_code_gen();
        0
    }
    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.code, offset, &value.to_le_bytes());
        self.vu.bump_code_gen();
        0
    }
    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.code, offset, &value.to_le_bytes());
        self.vu.bump_code_gen();
        0
    }
}

/// Bus [`Device`] adapter for a vector unit's data memory
/// ([`ps2_types::map::Region::Vu0Data`] or `Vu1Data`).
pub struct VuDataBus<'a> {
    vu: &'a mut Vu,
}

impl Device for VuDataBus<'_> {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.vu.catch_up(now);
        (read_mem_u8(&self.vu.data, offset), 0)
    }
    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.vu.catch_up(now);
        (read_mem_u16(&self.vu.data, offset), 0)
    }
    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.vu.catch_up(now);
        (read_mem_u32(&self.vu.data, offset), 0)
    }
    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.vu.catch_up(now);
        (read_mem_u64(&self.vu.data, offset), 0)
    }
    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.vu.catch_up(now);
        (read_mem_u128(&self.vu.data, offset), 0)
    }
    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.data, offset, &[value]);
        0
    }
    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.data, offset, &value.to_le_bytes());
        0
    }
    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.data, offset, &value.to_le_bytes());
        0
    }
    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.data, offset, &value.to_le_bytes());
        0
    }
    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.vu.catch_up(now);
        write_mem_bytes(&mut self.vu.data, offset, &value.to_le_bytes());
        0
    }
}

/// Both units, saved in one section (`VU  `).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vus {
    /// VU0.
    pub vu0: Vu,
    /// VU1.
    pub vu1: Vu,
}

state_struct!(Vus { vu0, vu1 });

impl Vus {
    /// Creates both vector units with their documented memory sizes.
    #[must_use]
    pub fn new() -> Self {
        Self { vu0: Vu::new(Unit::Vu0), vu1: Vu::new(Unit::Vu1) }
    }

    /// Saves or loads the vector units' section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, version| {
            io.io(self);
            if version >= 2 {
                io.io(&mut self.vu0.vi_branch_delay_reg);
                io.io(&mut self.vu0.vi_branch_delay_val);
                io.io(&mut self.vu1.vi_branch_delay_reg);
                io.io(&mut self.vu1.vi_branch_delay_val);
            } else if io.loading() {
                self.vu0.vi_branch_delay_reg = 0;
                self.vu0.vi_branch_delay_val = 0;
                self.vu1.vi_branch_delay_reg = 0;
                self.vu1.vi_branch_delay_val = 0;
            }
            if version >= 3 {
                for vu in [&mut self.vu0, &mut self.vu1] {
                    for entry in &mut vu.fmac.flags {
                        io.io(&mut entry.update_status);
                        io.io(&mut entry.status_sticky);
                    }
                }
            } else if io.loading() {
                for vu in [&mut self.vu0, &mut self.vu1] {
                    for entry in &mut vu.fmac.flags {
                        entry.update_status = false;
                        entry.status_sticky = 0;
                    }
                }
            }
        });
        if io.loading() {
            self.vu0.normalize_after_load();
            self.vu1.normalize_after_load();
        }
    }
}

fn map2_add(dest: FieldMask, a: [u32; 4], b: [u32; 4]) -> ([u32; 4], [MacLaneFlags; 4]) {
    let mut vals = [0u32; 4];
    let mut flags = [MacLaneFlags::default(); 4];
    for i in 0..4 {
        if dest.lane(i) {
            let (v, fl) = ps2_add(a[i], b[i]);
            vals[i] = v;
            flags[i] = fl;
        }
    }
    (vals, flags)
}

fn map2_sub(dest: FieldMask, a: [u32; 4], b: [u32; 4]) -> ([u32; 4], [MacLaneFlags; 4]) {
    let mut vals = [0u32; 4];
    let mut flags = [MacLaneFlags::default(); 4];
    for i in 0..4 {
        if dest.lane(i) {
            let (v, fl) = ps2_sub(a[i], b[i]);
            vals[i] = v;
            flags[i] = fl;
        }
    }
    (vals, flags)
}

fn map2_mul(dest: FieldMask, a: [u32; 4], b: [u32; 4]) -> ([u32; 4], [MacLaneFlags; 4]) {
    let mut vals = [0u32; 4];
    let mut flags = [MacLaneFlags::default(); 4];
    for i in 0..4 {
        if dest.lane(i) {
            let (v, fl) = ps2_mul(a[i], b[i]);
            vals[i] = v;
            flags[i] = fl;
        }
    }
    (vals, flags)
}

fn map3_madd(
    dest: FieldMask,
    acc: [u32; 4],
    a: [u32; 4],
    b: [u32; 4],
) -> ([u32; 4], [MacLaneFlags; 4]) {
    let mut vals = [0u32; 4];
    let mut flags = [MacLaneFlags::default(); 4];
    for i in 0..4 {
        if dest.lane(i) {
            let (v, fl) = ps2_madd(acc[i], a[i], b[i]);
            vals[i] = v;
            flags[i] = fl;
        }
    }
    (vals, flags)
}

fn map3_msub(
    dest: FieldMask,
    acc: [u32; 4],
    a: [u32; 4],
    b: [u32; 4],
) -> ([u32; 4], [MacLaneFlags; 4]) {
    let mut vals = [0u32; 4];
    let mut flags = [MacLaneFlags::default(); 4];
    for i in 0..4 {
        if dest.lane(i) {
            let (v, fl) = ps2_msub(acc[i], a[i], b[i]);
            vals[i] = v;
            flags[i] = fl;
        }
    }
    (vals, flags)
}

#[inline]
const fn upper_dest_vf_reg(op: UpperOp) -> Option<u8> {
    let reg = match op {
        UpperOp::Add { fd, .. }
        | UpperOp::AddBc { fd, .. }
        | UpperOp::AddI { fd, .. }
        | UpperOp::AddQ { fd, .. }
        | UpperOp::Sub { fd, .. }
        | UpperOp::SubBc { fd, .. }
        | UpperOp::SubI { fd, .. }
        | UpperOp::SubQ { fd, .. }
        | UpperOp::Mul { fd, .. }
        | UpperOp::MulBc { fd, .. }
        | UpperOp::MulI { fd, .. }
        | UpperOp::MulQ { fd, .. }
        | UpperOp::Madd { fd, .. }
        | UpperOp::MaddBc { fd, .. }
        | UpperOp::MaddI { fd, .. }
        | UpperOp::MaddQ { fd, .. }
        | UpperOp::Msub { fd, .. }
        | UpperOp::MsubBc { fd, .. }
        | UpperOp::MsubI { fd, .. }
        | UpperOp::MsubQ { fd, .. }
        | UpperOp::Opmsub { fd, .. }
        | UpperOp::Max { fd, .. }
        | UpperOp::MaxBc { fd, .. }
        | UpperOp::MaxI { fd, .. }
        | UpperOp::Mini { fd, .. }
        | UpperOp::MiniBc { fd, .. }
        | UpperOp::MiniI { fd, .. } => fd,
        UpperOp::Abs { ft, .. } | UpperOp::Itof { ft, .. } | UpperOp::Ftoi { ft, .. } => ft,
        _ => 0,
    };
    let r = reg & 0x1F;
    if r == 0 { None } else { Some(r) }
}

fn first_mask_lane(mask: FieldMask) -> usize {
    for lane in 0..4 {
        if mask.lane(lane) {
            return lane;
        }
    }
    0
}

/// Evaluates a VU1 EFU operation using PS2 float arithmetic and Hastings (1955)
/// polynomial approximations verified against `ps2autotests` (`97469ff`)
/// `vu/lower/efu.elf`.
///
/// Matches all 208 entries bit-for-bit across all 13 operations.
pub fn eval_efu(op: EfuOp, fs: [u32; 4], fsf: Bc) -> u32 {
    let s = fs[fsf.index()];
    match op {
        EfuOp::Eatan => efu_atan_xy(ONE, s),
        EfuOp::EatanXy => efu_atan_xy(fs[0], fs[1]),
        EfuOp::EatanXz => efu_atan_xy(fs[0], fs[2]),
        EfuOp::Eexp => efu_exp(s),
        EfuOp::Eleng => efu_sqrt(efu_esadd(fs)),
        EfuOp::Ercpr => efu_div(ONE, s),
        EfuOp::Erleng => efu_div(ONE, efu_sqrt(efu_esadd(fs))),
        EfuOp::Ersadd => efu_div(ONE, efu_esadd(fs)),
        EfuOp::Ersqrt => efu_div(ONE, efu_sqrt(s)),
        EfuOp::Esadd => efu_esadd(fs),
        EfuOp::Esin => efu_sin(s),
        EfuOp::Esqrt => efu_sqrt(s),
        EfuOp::Esum => ps2_add(ps2_add(ps2_add(fs[0], fs[1]).0, fs[2]).0, fs[3]).0,
    }
}

/// VU1 EFU `ESADD`: sequential `((x * x + y * y) + z * z)` (`ps2autotests`
/// `97469ff`, `vu/lower/efu.elf`).
fn efu_esadd(fs: [u32; 4]) -> u32 {
    let x2 = efu_mul(fs[0], fs[0]);
    let y2 = efu_mul(fs[1], fs[1]);
    let z2 = efu_mul(fs[2], fs[2]);
    ps2_add(ps2_add(x2, y2).0, z2).0
}

/// VU1 EFU `EATAN` / `EATANxy` / `EATANxz`: Hastings (1955) 8-term odd
/// polynomial on `t = (y - x) / (y + x)` with `pi / 4` added before the final
/// `t^15` term (`ps2autotests` `97469ff`, `vu/lower/efu.elf`, 48/48 exact).
fn efu_atan_xy(x: u32, y: u32) -> u32 {
    const PI_OVER_4: u32 = 0x3F49_0FDA;
    const COEFFS: [u32; 8] = [
        0x3F7F_FFF5, // +0.9999993329
        0xBEAA_A61C, // -0.3332985605
        0x3E4C_40A6, // +0.1994653599
        0xBE0E_6C63, // -0.1390853351
        0x3DC5_77DF, // +0.0964200441
        0xBD65_01C4, // -0.0559098861
        0x3CB3_1652, // +0.0218612288
        0xBB84_D7E7, // -0.0040540580
    ];
    let num = ps2_add(y, x ^ 0x8000_0000).0;
    let den = ps2_add(y, x).0;
    let t = efu_div(num, den);
    let t2 = efu_mul(t, t);
    let mut tp = t;
    let mut terms = [0u32; 8];
    for (slot, &c) in terms.iter_mut().zip(&COEFFS) {
        *slot = efu_mul(tp, c);
        tp = efu_mul(tp, t2);
    }
    let mut acc = terms[0];
    for &term in &terms[1..7] {
        acc = ps2_add(acc, term).0;
    }
    acc = ps2_add(acc, PI_OVER_4).0;
    ps2_add(acc, terms[7]).0
}

/// VU1 EFU `EEXP`: Hastings (1955) 6-term `1 / (1 + sum(c_k * x^k))^4` with
/// `1.0` added before the final `x^6` term (`ps2autotests` `97469ff`,
/// `vu/lower/efu.elf`, 16/16 exact).
fn efu_exp(x: u32) -> u32 {
    const COEFFS: [u32; 6] = [
        0x3E7F_FFA8, // +0.2499986842
        0x3D00_07F4, // +0.0312575832
        0x3B29_D3FF, // +0.0025913712
        0x3933_E553, // +0.0001715620
        0x36B6_3510, // +0.0000054302
        0x3539_61AC, // +0.0000006906
    ];
    let mut p = x;
    let mut terms = [0u32; 6];
    for (slot, &c) in terms.iter_mut().zip(&COEFFS) {
        *slot = efu_mul(p, c);
        p = efu_mul(p, x);
    }
    let mut acc = terms[0];
    for &term in &terms[1..5] {
        acc = ps2_add(acc, term).0;
    }
    acc = ps2_add(acc, ONE).0;
    acc = ps2_add(acc, terms[5]).0;
    let p2 = efu_mul(acc, acc);
    let p4 = efu_mul(p2, p2);
    efu_div(ONE, p4)
}

/// VU1 EFU `ESIN`: Hastings (1955) Sheet 16 5-term odd polynomial in radians
/// `x + c3*x^3 + c5*x^5 + c7*x^7 + c9*x^9` (`ps2autotests` `97469ff`,
/// `vu/lower/efu.elf`).
fn efu_sin(x: u32) -> u32 {
    const COEFFS: [u32; 4] = [
        0xBE2A_AAA4, // -0.1666665670
        0x3C08_873E, // +0.0083330252
        0xB94F_B21F, // -0.0001980741
        0x362E_9C14, // +0.0000026019
    ];
    let x2 = efu_mul(x, x);
    let x3 = efu_mul(x2, x);
    let x5 = efu_mul(x3, x2);
    let x7 = efu_mul(x5, x2);
    let x9 = efu_mul(x7, x2);
    let mut acc = x;
    acc = ps2_add(acc, efu_mul(x3, COEFFS[0])).0;
    acc = ps2_add(acc, efu_mul(x5, COEFFS[1])).0;
    acc = ps2_add(acc, efu_mul(x7, COEFFS[2])).0;
    ps2_add(acc, efu_mul(x9, COEFFS[3])).0
}

fn read_mem_u8(mem: &[u8], offset: u32) -> u8 {
    let idx = offset as usize;
    mem.get(idx).copied().unwrap_or(0)
}

fn read_mem_u16(mem: &[u8], offset: u32) -> u16 {
    let idx = offset as usize;
    let Some(slice) = idx.checked_add(2).and_then(|end| mem.get(idx..end)) else {
        return 0;
    };
    u16::from_le_bytes([slice[0], slice[1]])
}

fn read_mem_u32(mem: &[u8], offset: u32) -> u32 {
    let idx = offset as usize;
    let Some(slice) = idx.checked_add(4).and_then(|end| mem.get(idx..end)) else {
        return 0;
    };
    u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
}

fn read_mem_u64(mem: &[u8], offset: u32) -> u64 {
    let lo = u64::from(read_mem_u32(mem, offset));
    let hi = u64::from(offset.checked_add(4).map_or(0, |off| read_mem_u32(mem, off)));
    lo | (hi << 32)
}

fn read_mem_u128(mem: &[u8], offset: u32) -> u128 {
    let lo = u128::from(read_mem_u64(mem, offset));
    let hi = u128::from(offset.checked_add(8).map_or(0, |off| read_mem_u64(mem, off)));
    lo | (hi << 64)
}

fn write_mem_bytes(mem: &mut [u8], offset: u32, bytes: &[u8]) {
    let idx = offset as usize;
    if let Some(dst) = idx.checked_add(bytes.len()).and_then(|end| mem.get_mut(idx..end)) {
        dst.copy_from_slice(bytes);
    }
}
