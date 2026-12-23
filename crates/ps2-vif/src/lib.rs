//! The two VIFs, which unpack what the DMAC brings into the vector units'
//! memories and start their programs.
//!
//! VIF0 feeds VU0 and VIF1 feeds VU1, as ps2tek implies without saying it
//! ("Vector Interface (VIF)"); VIF1 also sends to the GIF's PATH2 with
//! `DIRECT` and `DIRECTHL` and masks PATH3 with `MSKPATH3` (ps2tek `1c91660`,
//! "VIF Commands", "GIF PATH3 Masking"). Each takes data from its DMA channel
//! ([`ps2_types::dma::EeChannel::Vif0`], `Vif1`) as a
//! [`ps2_types::dma::DmaPeer`]; its FIFO filling up is what holds the channel up.
//!
//! Every register, status bit, and command below cites its ps2tek (`1c91660`)
//! section or is marked as not known with what would settle it (`docs/hw/vif.md`).
#![forbid(unsafe_code)]

pub mod regs;
pub mod unpack;

#[cfg(test)]
mod tests;

use forge_state::{StateIo, state_enum, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::dma::{Direction, DmaPeer, Qword};
use ps2_types::irq::{EeIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

use crate::regs::{
    REG_BASE, REG_C0, REG_C1, REG_C2, REG_C3, REG_CODE, REG_CYCLE, REG_ERR, REG_FBRST, REG_ITOP,
    REG_ITOPS, REG_MARK, REG_MASK, REG_MODE, REG_NUM, REG_OFST, REG_R0, REG_R1, REG_R2, REG_R3,
    REG_STAT, REG_TOP, REG_TOPS, err, fbrst, stat,
};
use crate::unpack::{UnpackFormat, UnpackState, UnpackStep};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"VIF ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// VIF0's FIFO holds at most 8 quadwords (ps2tek, `VIF0_STAT.FQC`).
pub const VIF0_FIFO_QWORDS: usize = 8;
/// VIF1's FIFO holds at most 16 quadwords (ps2tek, `VIF1_STAT.FQC`).
pub const VIF1_FIFO_QWORDS: usize = 16;

/// Fixed capacity of the plain-data pending action ring buffer emitted to the
/// VU and GIF at sync boundaries (no heap allocation while running).
pub const ACTION_QUEUE_LEN: usize = 32;

/// Which of the two VIFs a [`Vif`] represents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VifUnit {
    /// VIF0 (DMA channel 0, 8-quadword FIFO, feeds VU0).
    #[default]
    Vif0,
    /// VIF1 (DMA channel 1, 16-quadword FIFO, feeds VU1 and GIF PATH2/MSKPATH3).
    Vif1,
}

state_enum!(VifUnit { Vif0, Vif1 });

impl VifUnit {
    /// Maximum FIFO capacity in quadwords (ps2tek, `VIFn_STAT.FQC`).
    #[must_use]
    pub const fn fifo_capacity(self) -> usize {
        match self {
            Self::Vif0 => VIF0_FIFO_QWORDS,
            Self::Vif1 => VIF1_FIFO_QWORDS,
        }
    }

    /// EE interrupt line raised when a VIF command has bit 31 set and `ERR.MII == 0`
    /// (ps2tek, "EE Interrupt Controller (INTC)", "VIF Commands").
    #[must_use]
    pub const fn irq(self) -> EeIrq {
        match self {
            Self::Vif0 => EeIrq::Vif0,
            Self::Vif1 => EeIrq::Vif1,
        }
    }
}

/// External status signals from the paired VU and (for VIF1) the GIF, updated by
/// the core before [`Timed::catch_up`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VifSignals {
    /// Whether the paired VU is currently executing a microprogram (`STAT.VEW`).
    pub vu_running: bool,
    /// Whether GIF PATH1 is active (VIF1 `FLUSH`, `FLUSHA`, `MSCALF`).
    pub gif_path1_active: bool,
    /// Whether GIF PATH2 is active (VIF1 `FLUSH`, `FLUSHA`, `MSCALF`).
    pub gif_path2_active: bool,
    /// Whether GIF PATH2 can accept quadwords now (`DIRECT`/`DIRECTHL`; when
    /// `false`, sets `STAT.VGW` and stalls).
    pub gif_path2_ready: bool,
    /// Whether GIF PATH3 has a pending transfer request (`FLUSHA`).
    pub gif_path3_pending: bool,
    /// Whether GIF PATH3 is currently transferring in IMAGE mode (stalls
    /// `DIRECTHL`, does not stall `DIRECT`; ps2tek, "VIF Commands").
    pub gif_path3_image_mode: bool,
}

state_struct!(VifSignals {
    vu_running,
    gif_path1_active,
    gif_path2_active,
    gif_path2_ready,
    gif_path3_pending,
    gif_path3_image_mode,
});

/// High-level action produced by a VIF for its paired VU or for the GIF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VifAction {
    /// Write one 32-bit word into VU code memory at `byte_addr` (`MPG`).
    WriteVuCode {
        /// Byte offset in VU code memory (4-byte aligned).
        byte_addr: u16,
        /// 32-bit instruction word.
        word: u32,
    },
    /// Write one 128-bit quadword into VU data memory at `qword_addr * 16` (`UNPACK`).
    WriteVuData {
        /// Quadword offset in VU data memory (`0..=1023`).
        qword_addr: u16,
        /// 128-bit vector `[x, y, z, w]`.
        value: [u32; 4],
    },
    /// Start VU microprogram execution at `byte_addr` (`MSCAL` / `MSCALF`).
    StartVu {
        /// Byte offset in VU code memory (`IMMEDIATE * 8`).
        byte_addr: u16,
    },
    /// Resume VU microprogram execution at `TPC` (`MSCNT`).
    ContinueVu,
    /// Send one 128-bit quadword to GIF PATH2 (`DIRECT` / `DIRECTHL`, VIF1 only).
    Path2Qword([u32; 4]),
    /// Set or clear the VIF1-side GIF PATH3 mask (`MSKPATH3`, VIF1 only).
    SetPath3Mask(bool),
}

/// Plain-data savestate slot storing one [`VifAction`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActionSlot {
    /// Tag: `1` = WriteVuCode, `2` = WriteVuData, `3` = StartVu, `4` = ContinueVu,
    /// `5` = Path2Qword, `6` = SetPath3Mask.
    pub kind: u8,
    /// Address operand (byte or quadword offset).
    pub addr: u16,
    /// Boolean operand (for `SetPath3Mask`).
    pub flag: bool,
    /// 4-bit lane write mask for `WriteVuData` (`bit i = 1` writes lane `i`,
    /// `0` = write-protected; `0x0F` for all other actions).
    pub lane_mask: u8,
    /// Quadword payload (word in lane 0 for `WriteVuCode`).
    pub data: [u32; 4],
}

state_struct!(ActionSlot { kind, addr, flag, lane_mask, data });

impl ActionSlot {
    fn from_action(action: VifAction) -> Self {
        match action {
            VifAction::WriteVuCode { byte_addr, word } => Self {
                kind: 1,
                addr: byte_addr,
                flag: false,
                lane_mask: 0x0F,
                data: [word, 0, 0, 0],
            },
            VifAction::WriteVuData { qword_addr, value } => {
                Self { kind: 2, addr: qword_addr, flag: false, lane_mask: 0x0F, data: value }
            }
            VifAction::StartVu { byte_addr } => {
                Self { kind: 3, addr: byte_addr, flag: false, lane_mask: 0x0F, data: [0; 4] }
            }
            VifAction::ContinueVu => {
                Self { kind: 4, addr: 0, flag: false, lane_mask: 0x0F, data: [0; 4] }
            }
            VifAction::Path2Qword(qw) => {
                Self { kind: 5, addr: 0, flag: false, lane_mask: 0x0F, data: qw }
            }
            VifAction::SetPath3Mask(mask) => {
                Self { kind: 6, addr: 0, flag: mask, lane_mask: 0x0F, data: [0; 4] }
            }
        }
    }

    fn write_vu_data(qword_addr: u16, value: [u32; 4], lane_mask: u8) -> Self {
        Self { kind: 2, addr: qword_addr, flag: false, lane_mask: lane_mask & 0x0F, data: value }
    }

    fn to_action(self) -> Option<VifAction> {
        match self.kind {
            1 => Some(VifAction::WriteVuCode { byte_addr: self.addr, word: self.data[0] }),
            2 => Some(VifAction::WriteVuData { qword_addr: self.addr, value: self.data }),
            3 => Some(VifAction::StartVu { byte_addr: self.addr }),
            4 => Some(VifAction::ContinueVu),
            5 => Some(VifAction::Path2Qword(self.data)),
            6 => Some(VifAction::SetPath3Mask(self.flag)),
            _ => None,
        }
    }
}

/// Active multi-word or stalled VIF command state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CmdPhase {
    /// Ready to fetch the next 32-bit VIF command word.
    #[default]
    Idle,
    /// Waiting for 1 word for `STMASK` (`20h`).
    StMask,
    /// Waiting for `STROW` (`30h`) words (`row_index` in `0..4`).
    StRow,
    /// Waiting for `STCOL` (`31h`) words (`col_index` in `0..4`).
    StCol,
    /// Waiting for VU idle (`FLUSHE` `10h`).
    WaitFlushE,
    /// Waiting for VU + PATH1/PATH2 idle (`FLUSH` `11h`, VIF1).
    WaitFlush,
    /// Waiting for VU + PATH1/PATH2 idle + no PATH3 pending (`FLUSHA` `13h`, VIF1).
    WaitFlushA,
    /// Waiting to start VU at `pending_addr` (`MSCAL` `14h`).
    WaitMscal,
    /// Waiting to start VU at `pending_addr` after PATH1/PATH2 idle (`MSCALF` `15h`, VIF1).
    WaitMscalf,
    /// Waiting to resume VU at `TPC` (`MSCNT` `17h`).
    WaitMscnt,
    /// Waiting for VU idle before transferring `MPG` (`4Ah`) words.
    WaitMpg,
    /// Transferring `MPG` (`4Ah`) words into VU code memory.
    MpgData,
    /// Transferring `DIRECT` (`50h`, VIF1) quadwords to GIF PATH2.
    Direct,
    /// Transferring `DIRECTHL` (`51h`, VIF1) quadwords to GIF PATH2 (stalls on PATH3 IMAGE).
    DirectHl,
    /// Decompressing `UNPACK` (`60h..7Fh`) data into VU data memory.
    Unpack,
}

state_enum!(CmdPhase {
    Idle,
    StMask,
    StRow,
    StCol,
    WaitFlushE,
    WaitFlush,
    WaitFlushA,
    WaitMscal,
    WaitMscalf,
    WaitMscnt,
    WaitMpg,
    MpgData,
    Direct,
    DirectHl,
    Unpack,
});

/// One VIF (VIF0 or VIF1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vif {
    /// Which unit this is (VIF0 or VIF1).
    pub unit: VifUnit,
    /// The EE cycle the VIF has caught up to.
    pub at: u64,
    /// `VIFn_STAT` (`10003800h`/`10003C00h`).
    pub stat: u32,
    /// `VIFn_ERR` (`10003820h`/`10003C20h`).
    pub err: u32,
    /// `VIFn_MARK` (`10003830h`/`10003C30h`, low 16 bits).
    pub mark: u32,
    /// `VIFn_CYCLE` (`10003840h`/`10003C40h`, `CL` in 0..7, `WL` in 8..15).
    pub cycle: u32,
    /// `VIFn_MODE` (`10003850h`/`10003C50h`, low 2 bits).
    pub mode: u32,
    /// `VIFn_NUM` (`10003860h`/`10003C60h`, low 8 bits on VIF0, 9 bits `0..=256` on VIF1).
    pub num: u32,
    /// `VIFn_MASK` (`10003870h`/`10003C70h`).
    pub mask: u32,
    /// `VIFn_CODE` (`10003880h`/`10003C80h`, last/current VIF command word).
    pub code: u32,
    /// `VIFn_ITOPS` (`10003890h`/`10003C90h`, low 10 bits).
    pub itops: u32,
    /// `VIF1_BASE` (`10003CA0h`, VIF1 only, low 10 bits).
    pub base: u32,
    /// `VIF1_OFST` (`10003CB0h`, VIF1 only, low 10 bits).
    pub ofst: u32,
    /// `VIF1_TOPS` (`10003CC0h`, VIF1 only, low 10 bits).
    pub tops: u32,
    /// `VIFn_ITOP` (`100038D0h`/`10003CD0h`, low 10 bits).
    pub itop: u32,
    /// `VIF1_TOP` (`10003CE0h`, VIF1 only, low 10 bits).
    pub top: u32,
    /// `VIFn_R0..R3` (`10003900h..30h`/`10003D00h..30h`).
    pub row: [u32; 4],
    /// `VIFn_C0..C3` (`10003940h..70h`/`10003D40h..70h`).
    pub col: [u32; 4],
    /// Fixed-capacity quadword FIFO (up to 8 used on VIF0, 16 on VIF1).
    pub fifo: [[u32; 4]; VIF1_FIFO_QWORDS],
    /// Index of the oldest quadword in `fifo`.
    pub fifo_head: u8,
    /// Number of quadwords currently held in `fifo` (reported in `STAT.FQC`,
    /// except while stalled on `STAT.VIS` where `FQC` reads `0`; `ps2autotests`
    /// `97469ff`, `dma/vif/intstall.elf`).
    pub fifo_len: u8,
    /// Active 128-bit quadword popped from `fifo` into the VIF decoder.
    pub cur_qw: [u32; 4],
    /// Unread 32-bit words remaining in `cur_qw` (`0..=4`; `0` = empty).
    pub cur_qw_rem: u8,
    /// Current command execution phase.
    pub phase: CmdPhase,
    /// Word cursor for `STROW`/`STCOL` (`0..=3`).
    pub sub_index: u8,
    /// Pending VU byte address for `MSCAL`/`MSCALF`/`MPG`.
    pub pending_addr: u16,
    /// Remaining words (`MPG`) or quadwords (`DIRECT`/`DIRECTHL`).
    pub remaining_units: u32,
    /// Whether the active command had bit 31 (interrupt bit) set.
    pub pending_irq_bit: bool,
    /// Set after an interrupt-bit command finishes so the *following* command
    /// (except `MARK`) stalls with `STAT.VIS` (ps2tek, "VIF Commands").
    pub stall_next_on_int: bool,
    /// Set by `FBRST.STP` so the VIF stalls with `STAT.VSS` after the current
    /// command finishes (ps2tek, "VIF I/O Registers").
    pub stop_after_cmd: bool,
    /// Streaming `UNPACK` state when `phase == CmdPhase::Unpack`.
    pub unpack: UnpackState,
    /// Latest VIF1-side PATH3 mask value set by `MSKPATH3` (bit 15 of `IMM`).
    pub path3_masked: bool,
    /// External signals from VU and GIF.
    pub signals: VifSignals,
    /// Interrupt lines raised since the controller last took them
    /// ([`ps2_types::irq::Lines`]).
    pub raised_irqs: u32,
    /// Fixed-capacity ring buffer of actions emitted for VU / GIF.
    pub actions: [ActionSlot; ACTION_QUEUE_LEN],
    /// Read cursor in `actions`.
    pub actions_head: u8,
    /// Number of queued actions in `actions`.
    pub actions_len: u8,
}

state_struct!(Vif {
    unit,
    at,
    stat,
    err,
    mark,
    cycle,
    mode,
    num,
    mask,
    code,
    itops,
    base,
    ofst,
    tops,
    itop,
    top,
    row,
    col,
    fifo,
    fifo_head,
    fifo_len,
    cur_qw,
    cur_qw_rem,
    phase,
    sub_index,
    pending_addr,
    remaining_units,
    pending_irq_bit,
    stall_next_on_int,
    stop_after_cmd,
    unpack,
    path3_masked,
    signals,
    raised_irqs,
    actions,
    actions_head,
    actions_len,
});

/// Quadwords that VIF1 reads from a full FIFO before it is filled again.
pub const FULL_FIFO_QWORDS: usize = 8;
/// EE cycles that this takes, at one word a cycle.
pub const FULL_FIFO_CYCLES: Cycle = FULL_FIFO_QWORDS as Cycle * 4;
/// The most that [`Vif::run_full_fifo`] runs at once when it has to rearrange words.
const MIXED_RUNS: usize = 8;
/// The most that the current quadword and a full FIFO hold.
const FIRST_BYTES: usize = 12 + VIF1_FIFO_QWORDS * 16;

/// Words of one vector in the `UNPACK` formats whose vectors are whole words, else 0.
const fn words_per_vector(fmt_nibble: u8) -> usize {
    match fmt_nibble {
        0xC => 4,
        0x8 => 3,
        0x4 | 0xD => 2,
        0x0 | 0xE => 1,
        _ => 0,
    }
}

/// Sink receiving non-VU-memory side effects from [`Vif::catch_up_direct_streaming`].
pub trait VifDirectSink {
    /// Processes a contiguous slice of `DIRECT`/`DIRECTHL` PATH2 quadwords,
    /// returning how many quadwords were accepted.
    fn on_path2_words(&mut self, qwords: &[[u32; 4]], at: Cycle) -> usize;

    /// Handles a single non-bulk [`VifAction`], returning `false` to leave it
    /// queued and pause streaming.
    fn on_action(&mut self, action: VifAction, mask: u8, at: Cycle) -> bool;
}

impl Vif {
    /// Creates a powered-on VIF (`VifUnit::Vif0` or `VifUnit::Vif1`).
    #[must_use]
    pub fn new(unit: VifUnit) -> Self {
        Self {
            unit,
            signals: VifSignals { gif_path2_ready: true, ..VifSignals::default() },
            ..Self::default()
        }
    }

    /// Resets the VIF and clears its FIFO (`FBRST.RST`; ps2tek, "VIF I/O Registers").
    pub fn reset(&mut self) {
        let unit = self.unit;
        let at = self.at;
        let signals = self.signals;
        *self = Self { unit, at, signals, ..Self::default() };
    }

    /// Free capacity in the FIFO, in quadwords.
    #[must_use]
    pub fn fifo_free_qwords(&self) -> usize {
        self.unit.fifo_capacity().saturating_sub(usize::from(self.fifo_len))
    }

    /// Peeks the oldest emitted [`VifAction`] without removing it.
    #[must_use]
    pub fn peek_action(&self) -> Option<VifAction> {
        if self.actions_len == 0 {
            return None;
        }
        let head = usize::from(self.actions_head) % ACTION_QUEUE_LEN;
        self.actions[head].to_action()
    }

    /// Pops the oldest emitted [`VifAction`] for the core to apply to VU / GIF.
    pub fn pop_action(&mut self) -> Option<VifAction> {
        self.pop_action_with_mask().map(|(action, _)| action)
    }

    /// Pops the oldest emitted [`VifAction`] together with its 4-bit VU data
    /// lane write mask (`bit i = 1` writes lane `i`, `0` = write-protected;
    /// `0x0F` for non-masked actions).
    pub fn pop_action_with_mask(&mut self) -> Option<(VifAction, u8)> {
        if self.actions_len == 0 {
            return None;
        }
        let head = usize::from(self.actions_head) % ACTION_QUEUE_LEN;
        let slot = self.actions[head];
        self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
        self.actions_len -= 1;
        slot.to_action().map(|action| (action, slot.lane_mask & 0x0F))
    }

    /// Takes any EE interrupt lines raised since the last poll.
    pub fn take_irq_lines(&mut self) -> Lines {
        let mut lines = Lines(self.raised_irqs);
        let taken = lines.take();
        self.raised_irqs = 0;
        Lines(taken)
    }

    /// Returns whether the VIF can make progress on the next cycle.
    /// Returns `true` when the VIF can execute at least one cycle (non-empty FIFO and not stalled).
    #[inline(always)]
    #[must_use]
    pub fn can_step(&self) -> bool {
        if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
            return false;
        }
        // Leave enough headroom in the action queue (UNPACK S-8 emits up to 4
        // vectors from one 32-bit word).
        if usize::from(self.actions_len) + 4 > ACTION_QUEUE_LEN {
            return false;
        }
        match self.phase {
            CmdPhase::Idle
            | CmdPhase::StMask
            | CmdPhase::StRow
            | CmdPhase::StCol
            | CmdPhase::MpgData => self.has_word(),
            CmdPhase::Unpack => self.unpack.can_advance(self.has_word()),
            CmdPhase::WaitFlushE
            | CmdPhase::WaitMscal
            | CmdPhase::WaitMscnt
            | CmdPhase::WaitMpg => !self.signals.vu_running,
            CmdPhase::WaitFlush | CmdPhase::WaitMscalf => {
                !self.signals.vu_running
                    && !self.signals.gif_path1_active
                    && !self.signals.gif_path2_active
            }
            CmdPhase::WaitFlushA => {
                !self.signals.vu_running
                    && !self.signals.gif_path1_active
                    && !self.signals.gif_path2_active
                    && !self.signals.gif_path3_pending
            }
            CmdPhase::Direct => self.fifo_len > 0 && self.signals.gif_path2_ready,
            CmdPhase::DirectHl => {
                self.fifo_len > 0
                    && self.signals.gif_path2_ready
                    && !self.signals.gif_path3_image_mode
            }
        }
    }

    /// Advances one VIF processing cycle (timing per word/quadword is not known
    /// from ps2tek `1c91660`; 1 word/quadword per cycle is a placeholder until a
    /// timing test settles it).
    fn step_one_cycle(&mut self) {
        if !self.can_step() {
            self.at += 1;
            return;
        }

        match self.phase {
            CmdPhase::Idle => self.decode_next_command(),
            CmdPhase::StMask => {
                if let Some(word) = self.pop_word() {
                    self.mask = word;
                    self.finish_command();
                }
            }
            CmdPhase::StRow => {
                if let Some(word) = self.pop_word() {
                    self.row[usize::from(self.sub_index & 3)] = word;
                    self.sub_index += 1;
                    if self.sub_index >= 4 {
                        self.sub_index = 0;
                        self.finish_command();
                    }
                }
            }
            CmdPhase::StCol => {
                if let Some(word) = self.pop_word() {
                    self.col[usize::from(self.sub_index & 3)] = word;
                    self.sub_index += 1;
                    if self.sub_index >= 4 {
                        self.sub_index = 0;
                        self.finish_command();
                    }
                }
            }
            CmdPhase::WaitFlushE | CmdPhase::WaitFlush | CmdPhase::WaitFlushA => {
                self.finish_command();
            }
            CmdPhase::WaitMscal | CmdPhase::WaitMscalf => {
                let addr = self.pending_addr;
                self.latch_itop_and_top_on_vu_start();
                self.signals.vu_running = true;
                self.push_action(VifAction::StartVu { byte_addr: addr });
                self.finish_command();
            }
            CmdPhase::WaitMscnt => {
                self.latch_itop_and_top_on_vu_start();
                self.signals.vu_running = true;
                self.push_action(VifAction::ContinueVu);
                self.finish_command();
            }
            CmdPhase::WaitMpg => {
                self.phase = CmdPhase::MpgData;
            }
            CmdPhase::MpgData => {
                if let Some(word) = self.pop_word() {
                    let addr = self.pending_addr;
                    self.push_action(VifAction::WriteVuCode { byte_addr: addr, word });
                    self.pending_addr = self.pending_addr.wrapping_add(4);
                    self.remaining_units = self.remaining_units.saturating_sub(1);
                    // NUM counts remaining 64-bit instructions (8-byte units).
                    self.num = self.remaining_units.div_ceil(2);
                    if self.remaining_units == 0 {
                        self.finish_command();
                    }
                }
            }
            CmdPhase::Direct | CmdPhase::DirectHl => {
                if let Some(qw) = self.pop_qword() {
                    self.push_action(VifAction::Path2Qword(qw));
                    self.remaining_units = self.remaining_units.saturating_sub(1);
                    if self.remaining_units == 0 {
                        self.finish_command();
                    }
                }
            }
            CmdPhase::Unpack => {
                let next_word = if self.unpack.needs_input_word() { self.pop_word() } else { None };
                let step =
                    self.unpack.step(|| next_word, self.mode, self.mask, &mut self.row, self.col);
                match step {
                    UnpackStep::NeedMoreBytes => {}
                    UnpackStep::Emit { qword_addr, value, lane_mask, done } => {
                        self.push_vu_data(qword_addr, value, lane_mask);
                        self.num = u32::from(self.unpack.remaining_outputs);
                        if done {
                            self.finish_command();
                        }
                    }
                    UnpackStep::Finished => {
                        self.num = 0;
                        self.finish_command();
                    }
                }
            }
        }
        self.at += 1;
    }

    fn decode_next_command(&mut self) {
        let Some(word) = self.peek_word_loading() else {
            return;
        };
        let cmd_byte = ((word >> 24) & 0xFF) as u8;
        let op = cmd_byte & 0x7F;
        let irq_bit = (cmd_byte & 0x80) != 0;

        // ps2tek ("VIF Commands") & `ps2autotests` (`97469ff`, `dma/vif/intstall.elf`):
        // When bit 31 is set on a non-`MARK` command, a VIF interrupt is raised
        // after the command executes and VIF stalls with `STAT.VIS` on the
        // following command (skipping `MARK` and plain quadword-padding `NOP`).
        if self.stall_next_on_int && op != 0x07 && !(op == 0x00 && !irq_bit) {
            self.stall_next_on_int = false;
            if (self.err & err::MII) == 0 {
                self.stat |= stat::VIS;
                return;
            }
        }

        let _ = self.pop_word();
        self.code = word;
        let num = (word >> 16) & 0xFF;
        let imm = (word & 0xFFFF) as u16;
        self.pending_irq_bit = irq_bit;

        let is_vif1 = self.unit == VifUnit::Vif1;
        match op {
            0x00 => {
                // NOP
                self.finish_command();
            }
            0x01 => {
                // STCYCL: CYCLE.CL = IMM[7:0], CYCLE.WL = IMM[15:8].
                self.cycle = u32::from(imm);
                self.finish_command();
            }
            0x02 if is_vif1 => {
                // OFFSET (VIF1): OFST = IMM[9:0], STAT.DBF = 0, TOPS = BASE.
                // Note: ps2tek "VIF Commands" writes "BASE is set to TOPS", while
                // "VIF I/O Registers" states `DBF=0 => TOPS = BASE`. Setting
                // `TOPS = BASE` matches `STAT.DBF = 0` (`docs/hw/vif.md`).
                self.ofst = u32::from(imm & 0x03FF);
                self.stat &= !stat::DBF;
                self.tops = self.base;
                self.finish_command();
            }
            0x03 if is_vif1 => {
                // BASE (VIF1): BASE = IMM[9:0].
                self.base = u32::from(imm & 0x03FF);
                self.finish_command();
            }
            0x04 => {
                // ITOP: stages ITOPS[9:0]; active ITOP latches on VU start
                // (`MSCAL`/`MSCALF`/`MSCNT`) so a running VU's `XITOP` is not
                // overwritten mid-program (ps2tek, "VIF I/O Registers", "VIF Commands").
                self.itops = u32::from(imm & 0x03FF);
                self.finish_command();
            }
            0x05 => {
                // STMOD: MODE = IMM[1:0].
                self.mode = u32::from(imm & 0x03);
                self.finish_command();
            }
            0x06 if is_vif1 => {
                // MSKPATH3 (VIF1): PATH3 mask = bit 15 of IMM (ps2tek, "VIF Commands").
                let masked = (imm & 0x8000) != 0;
                self.path3_masked = masked;
                self.push_action(VifAction::SetPath3Mask(masked));
                self.finish_command();
            }
            0x07 => {
                // MARK: sets MARK = IMM and STAT.MRK = 1. When bit 31 is set,
                // sets STAT.INT and raises the VIF IRQ without stalling on the
                // following command (`ps2autotests` `97469ff`, `dma/vif/intstall.elf`).
                self.mark = u32::from(imm);
                self.stat |= stat::MRK;
                self.pending_irq_bit = false;
                if irq_bit && (self.err & err::MII) == 0 {
                    self.stat |= stat::INT;
                    let mut lines = Lines(self.raised_irqs);
                    lines.raise_ee(self.unit.irq());
                    self.raised_irqs = lines.0;
                }
                self.finish_command();
            }
            0x10 => {
                // FLUSHE: stall until VU is idle.
                if self.signals.vu_running {
                    self.phase = CmdPhase::WaitFlushE;
                } else {
                    self.finish_command();
                }
            }
            0x11 if is_vif1 => {
                // FLUSH (VIF1): stall until VU and PATH1/PATH2 idle.
                if self.signals.vu_running
                    || self.signals.gif_path1_active
                    || self.signals.gif_path2_active
                {
                    self.phase = CmdPhase::WaitFlush;
                } else {
                    self.finish_command();
                }
            }
            0x13 if is_vif1 => {
                // FLUSHA (VIF1): stall until VU, PATH1/PATH2 idle, no PATH3 pending.
                if self.signals.vu_running
                    || self.signals.gif_path1_active
                    || self.signals.gif_path2_active
                    || self.signals.gif_path3_pending
                {
                    self.phase = CmdPhase::WaitFlushA;
                } else {
                    self.finish_command();
                }
            }
            0x14 => {
                // MSCAL: start VU at IMMEDIATE * 8 (stalling if VU active).
                self.pending_addr = imm.wrapping_mul(8);
                if self.signals.vu_running {
                    self.phase = CmdPhase::WaitMscal;
                } else {
                    let addr = self.pending_addr;
                    self.latch_itop_and_top_on_vu_start();
                    self.signals.vu_running = true;
                    self.push_action(VifAction::StartVu { byte_addr: addr });
                    self.finish_command();
                }
            }
            0x15 if is_vif1 => {
                // MSCALF (VIF1): wait for VU + PATH1/PATH2 idle, then start VU.
                self.pending_addr = imm.wrapping_mul(8);
                if self.signals.vu_running
                    || self.signals.gif_path1_active
                    || self.signals.gif_path2_active
                {
                    self.phase = CmdPhase::WaitMscalf;
                } else {
                    let addr = self.pending_addr;
                    self.latch_itop_and_top_on_vu_start();
                    self.signals.vu_running = true;
                    self.push_action(VifAction::StartVu { byte_addr: addr });
                    self.finish_command();
                }
            }
            0x17 => {
                // MSCNT: continue VU from TPC (stalling if VU active).
                if self.signals.vu_running {
                    self.phase = CmdPhase::WaitMscnt;
                } else {
                    self.latch_itop_and_top_on_vu_start();
                    self.signals.vu_running = true;
                    self.push_action(VifAction::ContinueVu);
                    self.finish_command();
                }
            }
            0x20 => {
                // STMASK: next 1 word -> MASK.
                self.phase = CmdPhase::StMask;
            }
            0x30 => {
                // STROW: next 4 words -> R0..R3.
                self.sub_index = 0;
                self.phase = CmdPhase::StRow;
            }
            0x31 => {
                // STCOL: next 4 words -> C0..C3.
                self.sub_index = 0;
                self.phase = CmdPhase::StCol;
            }
            0x4A => {
                // MPG: load (NUM == 0 ? 256 : NUM) * 8 bytes into VU code at IMM * 8.
                let qwords_or_insts = if num == 0 { 256u32 } else { num };
                self.pending_addr = imm.wrapping_mul(8);
                self.remaining_units = qwords_or_insts * 2; // 2 words per 8-byte instruction
                self.num = qwords_or_insts;
                self.phase =
                    if self.signals.vu_running { CmdPhase::WaitMpg } else { CmdPhase::MpgData };
            }
            0x50 if is_vif1 => {
                // DIRECT (VIF1): send (IMM == 0 ? 65536 : IMM) quadwords to PATH2.
                self.remaining_units = if imm == 0 { 65_536 } else { u32::from(imm) };
                self.align_fifo_to_qword();
                self.phase = CmdPhase::Direct;
            }
            0x51 if is_vif1 => {
                // DIRECTHL (VIF1): same as DIRECT, stalls while PATH3 is in IMAGE mode.
                self.remaining_units = if imm == 0 { 65_536 } else { u32::from(imm) };
                self.align_fifo_to_qword();
                self.phase = CmdPhase::DirectHl;
            }
            0x60..=0x7F => {
                // UNPACK: bits 0..3 = format, bit 4 = write masking,
                // IMM[9:0] = qword addr (+ TOPS if VIF1 and IMM[15]), IMM[14] = zero-extend.
                let Some(fmt) = UnpackFormat::from_low_nibble(op) else {
                    self.flag_invalid_cmd();
                    return;
                };
                let masked = (op & 0x10) != 0;
                let unsigned = (imm & 0x4000) != 0;
                let mut addr = imm & 0x03FF;
                if is_vif1 && (imm & 0x8000) != 0 {
                    addr = (addr + (self.tops as u16)) & 0x03FF;
                }
                let cl = (self.cycle & 0xFF) as u8;
                let wl = ((self.cycle >> 8) & 0xFF) as u8;
                let count = if num == 0 { 256u16 } else { num as u16 };
                self.num = u32::from(count);
                self.unpack = UnpackState::start(fmt, masked, unsigned, addr, count, cl, wl);
                self.phase = CmdPhase::Unpack;
            }
            _ => {
                self.flag_invalid_cmd();
            }
        }
    }

    fn flag_invalid_cmd(&mut self) {
        if (self.err & err::ME1) == 0 {
            self.stat |= stat::ER1;
        }
        self.phase = CmdPhase::Idle;
        self.pending_irq_bit = false;
    }

    fn latch_itop_and_top_on_vu_start(&mut self) {
        // Latches staged ITOPS into ITOP. For VIF1 double buffering, toggles DBF
        // and updates TOP/TOPS per `STAT.DBF` (`0 => BASE`, `1 => BASE + OFST`;
        // ps2tek, "VIF I/O Registers"). Exact swap timing awaits `ps2autotests`.
        self.itop = self.itops & 0x03FF;
        if self.unit == VifUnit::Vif1 {
            self.top = self.tops & 0x03FF;
            self.stat ^= stat::DBF;
            self.tops = if (self.stat & stat::DBF) != 0 {
                (self.base + self.ofst) & 0x03FF
            } else {
                self.base & 0x03FF
            };
        }
    }

    fn finish_command(&mut self) {
        self.phase = CmdPhase::Idle;
        if self.pending_irq_bit {
            self.pending_irq_bit = false;
            if (self.err & err::MII) == 0 {
                self.stat |= stat::INT;
                self.stall_next_on_int = true;
                let mut lines = Lines(self.raised_irqs);
                lines.raise_ee(self.unit.irq());
                self.raised_irqs = lines.0;
            }
        }
        if self.stop_after_cmd {
            self.stop_after_cmd = false;
            self.stat |= stat::VSS;
        }
    }

    fn refresh_stat_flags(&mut self) {
        // Update VEW, VGW, VPS, and FQC dynamically from live state.
        let mut s = self.stat & !(stat::VPS_MASK | stat::VEW | stat::VGW | stat::FQC_MASK);
        if self.signals.vu_running {
            s |= stat::VEW;
        }
        if self.unit == VifUnit::Vif1 {
            let gif_wait = match self.phase {
                CmdPhase::Direct => !self.signals.gif_path2_ready,
                CmdPhase::DirectHl => {
                    !self.signals.gif_path2_ready || self.signals.gif_path3_image_mode
                }
                CmdPhase::WaitFlush | CmdPhase::WaitMscalf => {
                    self.signals.gif_path1_active || self.signals.gif_path2_active
                }
                CmdPhase::WaitFlushA => {
                    self.signals.gif_path1_active
                        || self.signals.gif_path2_active
                        || self.signals.gif_path3_pending
                }
                _ => false,
            };
            if gif_wait {
                s |= stat::VGW;
            }
        } else {
            s &= !(stat::VGW | stat::DBF | stat::FDR);
        }

        let vps = if (self.stat & stat::VIS) != 0 && self.phase == CmdPhase::Idle {
            // Stalled at decode on the command following an interrupt-bit command
            // (`ps2autotests` `97469ff`, `dma/vif/intstall.elf`).
            stat::VPS_DECODING
        } else {
            match self.phase {
                CmdPhase::Idle => stat::VPS_IDLE,
                CmdPhase::StMask | CmdPhase::StRow | CmdPhase::StCol => stat::VPS_WAIT_DATA,
                CmdPhase::WaitFlushE
                | CmdPhase::WaitFlush
                | CmdPhase::WaitFlushA
                | CmdPhase::WaitMscal
                | CmdPhase::WaitMscalf
                | CmdPhase::WaitMscnt
                | CmdPhase::WaitMpg => stat::VPS_DECODING,
                CmdPhase::MpgData => {
                    if self.has_word() {
                        stat::VPS_TRANSFERRING
                    } else {
                        stat::VPS_WAIT_DATA
                    }
                }
                CmdPhase::Direct | CmdPhase::DirectHl => {
                    if self.fifo_len > 0 {
                        stat::VPS_TRANSFERRING
                    } else {
                        stat::VPS_WAIT_DATA
                    }
                }
                CmdPhase::Unpack => {
                    // Waiting for UNPACK payload when FIFO is empty reports
                    // `VPS = 1` (`ps2autotests` `97469ff`, `dma/vif/unpack.elf`).
                    if self.unpack.needs_input_word() && !self.has_word() {
                        stat::VPS_WAIT_DATA
                    } else {
                        stat::VPS_TRANSFERRING
                    }
                }
            }
        };
        s |= vps;
        // `ps2autotests` (`97469ff`, `dma/vif/intstall.elf`): while stalled on
        // `STAT.VIS`, `VIFn_STAT.FQC` reads `0` even though the DMAC already
        // transferred the remaining quadwords into the VIF FIFO. Retain
        // `fifo_len` internally so `FBRST.STC` still resumes buffered commands
        // and `dreq` enforces the 8-/16-quadword FIFO capacity (`docs/hw/vif.md`).
        let fqc = if (self.stat & stat::VIS) != 0 { 0 } else { u32::from(self.fifo_len) & 0x1F };
        s |= fqc << stat::FQC_SHIFT;
        self.stat = s;
    }

    fn push_fifo_qword(&mut self, qw: Qword) -> bool {
        if usize::from(self.fifo_len) >= self.unit.fifo_capacity() {
            return false;
        }
        let tail = (usize::from(self.fifo_head) + usize::from(self.fifo_len)) % VIF1_FIFO_QWORDS;
        self.fifo[tail] = qword_to_words(qw);
        self.fifo_len += 1;
        true
    }

    const fn has_word(&self) -> bool {
        self.cur_qw_rem > 0 || self.fifo_len > 0
    }

    #[inline(always)]
    fn pop_fifo_qword_raw(&mut self) -> Option<[u32; 4]> {
        if self.fifo_len == 0 {
            return None;
        }
        let head = usize::from(self.fifo_head) % VIF1_FIFO_QWORDS;
        let qw = self.fifo[head];
        self.fifo_head = ((head + 1) % VIF1_FIFO_QWORDS) as u8;
        self.fifo_len -= 1;
        Some(qw)
    }

    #[inline(always)]
    fn ensure_cur_qw(&mut self) {
        if self.cur_qw_rem == 0
            && let Some(qw) = self.pop_fifo_qword_raw()
        {
            self.cur_qw = qw;
            self.cur_qw_rem = 4;
        }
    }

    #[inline(always)]
    fn peek_word_loading(&mut self) -> Option<u32> {
        self.ensure_cur_qw();
        if self.cur_qw_rem == 0 {
            return None;
        }
        Some(self.cur_qw[usize::from(4 - self.cur_qw_rem)])
    }

    #[inline(always)]
    fn pop_word(&mut self) -> Option<u32> {
        let word = self.peek_word_loading()?;
        self.cur_qw_rem -= 1;
        Some(word)
    }

    const fn align_fifo_to_qword(&mut self) {
        self.cur_qw_rem = 0;
    }

    fn pop_qword(&mut self) -> Option<[u32; 4]> {
        self.align_fifo_to_qword();
        self.pop_fifo_qword_raw()
    }

    fn cur_qw_has_pending_direct_cmd(&self) -> bool {
        let data_words = match self.phase {
            CmdPhase::StMask => 1,
            CmdPhase::StRow | CmdPhase::StCol => 4 - u32::from(self.sub_index & 3),
            CmdPhase::WaitMpg | CmdPhase::MpgData => self.remaining_units,
            CmdPhase::Unpack => u32::from(self.unpack.remaining_words),
            _ => 0,
        };
        let rem = usize::from(self.cur_qw_rem.min(4));
        let start = 4 - rem;
        let skip = (data_words as usize).min(rem);
        self.cur_qw[start + skip..].iter().any(|&w| matches!((w >> 24) & 0x7F, 0x50 | 0x51))
    }

    fn push_slot(&mut self, slot: ActionSlot) {
        if usize::from(self.actions_len) >= ACTION_QUEUE_LEN {
            return;
        }
        let tail =
            (usize::from(self.actions_head) + usize::from(self.actions_len)) % ACTION_QUEUE_LEN;
        self.actions[tail] = slot;
        self.actions_len += 1;
    }

    fn push_action(&mut self, action: VifAction) {
        self.push_slot(ActionSlot::from_action(action));
    }

    fn push_vu_data(&mut self, qword_addr: u16, value: [u32; 4], lane_mask: u8) {
        if (lane_mask & 0x0F) == 0 {
            return;
        }
        self.push_slot(ActionSlot::write_vu_data(qword_addr, value, lane_mask));
    }

    fn read_reg(&mut self, offset: u32) -> u32 {
        self.refresh_stat_flags();
        let is_vif1 = self.unit == VifUnit::Vif1;
        match offset {
            REG_STAT => self.stat,
            REG_ERR => self.err,
            REG_MARK => self.mark,
            REG_CYCLE => self.cycle,
            REG_MODE => self.mode,
            REG_NUM => {
                // `ps2autotests` (`97469ff`, `dma/vif/unpack.elf`): `VIF0_NUM`
                // is 8-bit (`0..=255`, 256 reads as 0) while `VIF1_NUM` holds
                // the full 9-bit count (`0..=256`).
                if is_vif1 { self.num & 0x1FF } else { self.num & 0xFF }
            }
            REG_MASK => self.mask,
            REG_CODE => self.code,
            REG_ITOPS => self.itops,
            REG_BASE if is_vif1 => self.base,
            REG_OFST if is_vif1 => self.ofst,
            REG_TOPS if is_vif1 => self.tops,
            REG_ITOP => self.itop,
            REG_TOP if is_vif1 => self.top,
            REG_R0 => self.row[0],
            REG_R1 => self.row[1],
            REG_R2 => self.row[2],
            REG_R3 => self.row[3],
            REG_C0 => self.col[0],
            REG_C1 => self.col[1],
            REG_C2 => self.col[2],
            REG_C3 => self.col[3],
            _ => 0,
        }
    }

    fn write_reg(&mut self, offset: u32, value: u32) {
        match offset {
            REG_STAT if self.unit == VifUnit::Vif1 => {
                if (value & stat::FDR) != 0 {
                    self.stat |= stat::FDR;
                } else {
                    self.stat &= !stat::FDR;
                }
            }
            REG_FBRST => {
                if (value & fbrst::RST) != 0 {
                    self.reset();
                    return;
                }
                if (value & fbrst::FBK) != 0 {
                    self.stat |= stat::VFS;
                }
                if (value & fbrst::STP) != 0 {
                    if self.phase == CmdPhase::Idle {
                        self.stat |= stat::VSS;
                    } else {
                        self.stop_after_cmd = true;
                    }
                }
                if (value & fbrst::STC) != 0 {
                    self.stat &= !stat::STC_CLEAR_MASK;
                    self.stall_next_on_int = false;
                    self.stop_after_cmd = false;
                }
            }
            REG_ERR => {
                self.err = value & (err::MII | err::ME0 | err::ME1);
            }
            REG_MARK => {
                // ps2tek, "VIF I/O Registers": writes clear MRK flag in VIFn_STAT.
                self.mark = value & 0xFFFF;
                self.stat &= !stat::MRK;
            }
            _ => {}
        }
        self.refresh_stat_flags();
    }

    /// Returns a [`Device`] view for direct CPU accesses to this VIF's FIFO
    /// (`IoBlock::Vif0Fifo` at `10004000h`, `IoBlock::Vif1Fifo` at `10005000h`).
    pub const fn fifo_device(&mut self) -> VifFifoDevice<'_> {
        VifFifoDevice { vif: self }
    }

    /// Whether VIF1 is configured for reverse (`VIF1 -> EE Memory`) transfers (`VIF1_STAT.FDR`).
    #[must_use]
    pub const fn is_reverse_fdr(&self) -> bool {
        matches!(self.unit, VifUnit::Vif1) && (self.stat & stat::FDR) != 0
    }

    /// Whether VIF1's FIFO has room for another reverse-readback quadword.
    #[must_use]
    pub const fn has_reverse_fifo_space(&self) -> bool {
        self.is_reverse_fdr() && (self.fifo_len as usize) < VIF1_FIFO_QWORDS
    }

    /// Pushes as many quadwords as fit directly into the VIF FIFO without running
    /// the single-cycle `catch_up` loop (caller has already caught up via `catch_up_direct`).
    #[inline]
    pub fn push_qwords_fast(&mut self, data: &[Qword]) -> usize {
        let cap = self.unit.fifo_capacity();
        let avail = cap.saturating_sub(usize::from(self.fifo_len));
        let take = avail.min(data.len());
        if take == 0 {
            return 0;
        }
        if self.fifo_len == 0 {
            self.fifo_head = 0;
            for (dst, &qw) in self.fifo[..take].iter_mut().zip(&data[..take]) {
                *dst = [qw as u32, (qw >> 32) as u32, (qw >> 64) as u32, (qw >> 96) as u32];
            }
            self.fifo_len = take as u8;
            return take;
        }
        let mask = VIF1_FIFO_QWORDS - 1;
        let tail = (usize::from(self.fifo_head) + usize::from(self.fifo_len)) & mask;
        let first = take.min(VIF1_FIFO_QWORDS - tail);
        for (dst, &qw) in self.fifo[tail..tail + first].iter_mut().zip(&data[..first]) {
            *dst = [qw as u32, (qw >> 32) as u32, (qw >> 64) as u32, (qw >> 96) as u32];
        }
        if take > first {
            for (dst, &qw) in self.fifo[..take - first].iter_mut().zip(&data[first..take]) {
                *dst = [qw as u32, (qw >> 32) as u32, (qw >> 64) as u32, (qw >> 96) as u32];
            }
        }
        self.fifo_len += take as u8;
        take
    }

    /// Pushes as many 16-byte little-endian quadwords as fit directly from a
    /// contiguous byte slice into the VIF FIFO without intermediate `u128`
    /// conversion (caller has already caught up via `catch_up_direct`).
    #[inline]
    pub fn push_bytes_fast(&mut self, bytes: &[u8]) -> usize {
        let cap = self.unit.fifo_capacity();
        let avail = cap.saturating_sub(usize::from(self.fifo_len));
        let take = avail.min(bytes.len() >> 4);
        if take == 0 {
            return 0;
        }
        let (chunks, _) = bytes[..take << 4].as_chunks::<16>();
        #[inline(always)]
        fn chunk_to_words(chunk: &[u8; 16]) -> [u32; 4] {
            [
                u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
            ]
        }
        if self.fifo_len == 0 {
            self.fifo_head = 0;
            for (dst, chunk) in self.fifo[..take].iter_mut().zip(chunks) {
                *dst = chunk_to_words(chunk);
            }
            self.fifo_len = take as u8;
            return take;
        }
        let mask = VIF1_FIFO_QWORDS - 1;
        let tail = (usize::from(self.fifo_head) + usize::from(self.fifo_len)) & mask;
        let first = take.min(VIF1_FIFO_QWORDS - tail);
        for (dst, chunk) in self.fifo[tail..tail + first].iter_mut().zip(&chunks[..first]) {
            *dst = chunk_to_words(chunk);
        }
        if take > first {
            for (dst, chunk) in self.fifo[..take - first].iter_mut().zip(&chunks[first..take]) {
                *dst = chunk_to_words(chunk);
            }
        }
        self.fifo_len += take as u8;
        take
    }

    /// Whether [`Self::transfer_tag_upper_fast`] would currently accept the
    /// upper 64 bits of a source-chain DMAtag (`CHCR.TTE = 1`) without
    /// backpressuring the DMAC.
    #[inline]
    #[must_use]
    pub fn can_accept_tag_upper(&self) -> bool {
        if self.unit == VifUnit::Vif1 && (self.stat & stat::FDR) != 0 {
            return false;
        }
        if matches!(self.phase, CmdPhase::Direct | CmdPhase::DirectHl) {
            return self.fifo_len == 0;
        }
        if self.fifo_len > 0 || self.cur_qw_rem > 2 {
            return false;
        }
        if self.cur_qw_rem != 0
            && self.unit == VifUnit::Vif1
            && self.cur_qw_has_pending_direct_cmd()
        {
            return false;
        }
        true
    }

    /// Delivers the upper 64 bits of a source-chain DMAtag (`CHCR.TTE = 1`)
    /// when the caller has already caught the VIF up via `catch_up_direct`,
    /// avoiding redundant single-cycle `catch_up` and `STAT` flag refreshes.
    #[inline]
    pub fn transfer_tag_upper_fast(&mut self, upper: u64) -> bool {
        if self.unit == VifUnit::Vif1 && (self.stat & stat::FDR) != 0 {
            return false;
        }
        if matches!(self.phase, CmdPhase::Direct | CmdPhase::DirectHl) {
            return self.fifo_len == 0;
        }
        if self.fifo_len > 0 || self.cur_qw_rem > 2 {
            return false;
        }
        let w2 = upper as u32;
        let w3 = (upper >> 32) as u32;
        if self.cur_qw_rem == 0 {
            self.cur_qw = [0, 0, w2, w3];
            self.cur_qw_rem = 2;
            return true;
        }
        if self.unit == VifUnit::Vif1 && self.cur_qw_has_pending_direct_cmd() {
            return false;
        }
        match self.cur_qw_rem {
            1 => {
                self.cur_qw = [0, self.cur_qw[3], w2, w3];
                self.cur_qw_rem = 3;
            }
            2 => {
                self.cur_qw = [self.cur_qw[2], self.cur_qw[3], w2, w3];
                self.cur_qw_rem = 4;
            }
            _ => unreachable!("cur_qw_rem checked <= 2"),
        }
        true
    }

    /// Pushes one GS->GIF reverse-readback quadword into VIF1's FIFO when `FDR == 1`.
    pub fn push_reverse_qword(&mut self, qw: Qword) -> bool {
        if !self.is_reverse_fdr() {
            return false;
        }
        let ok = self.push_fifo_qword(qw);
        if ok {
            self.refresh_stat_flags();
        }
        ok
    }

    fn normalize_after_load(&mut self) {
        self.fifo_head %= VIF1_FIFO_QWORDS as u8;
        self.fifo_len = self.fifo_len.min(self.unit.fifo_capacity() as u8);
        self.cur_qw_rem = self.cur_qw_rem.min(4);
        self.actions_head %= ACTION_QUEUE_LEN as u8;
        self.actions_len = self.actions_len.min(ACTION_QUEUE_LEN as u8);
        for slot in &mut self.actions {
            slot.lane_mask &= 0x0F;
        }
        self.sub_index &= 3;
        self.unpack.normalize();
    }
    /// Catches up the VIF directly to `to`, writing unpacked vectors straight
    /// into `vu_data` (bypassing the 32-entry action queue for common unmasked
    /// `UNPACK` formats and `DIRECT` PATH2 transfers) and delivering non-data
    /// actions via `on_action`.
    ///
    /// If `on_action` returns `false` (for example, PATH2 waiting on GIF
    /// arbitration), the action is left queued and streaming stops cleanly.
    pub fn catch_up_direct(
        &mut self,
        to: Cycle,
        vu_data: &mut [u8],
        on_action: impl FnMut(VifAction, u8, Cycle) -> bool,
    ) {
        struct FnSink<F>(F);
        impl<F: FnMut(VifAction, u8, Cycle) -> bool> VifDirectSink for FnSink<F> {
            #[inline]
            fn on_path2_words(&mut self, qwords: &[[u32; 4]], at: Cycle) -> usize {
                let mut accepted = 0usize;
                for (i, &qw) in qwords.iter().enumerate() {
                    if !(self.0)(VifAction::Path2Qword(qw), 0x0F, at + i as u64) {
                        break;
                    }
                    accepted += 1;
                }
                accepted
            }

            #[inline]
            fn on_action(&mut self, action: VifAction, mask: u8, at: Cycle) -> bool {
                (self.0)(action, mask, at)
            }
        }
        let mut sink = FnSink(on_action);
        let _ = self.catch_up_direct_streaming(to, vu_data, &mut [], &mut sink);
    }

    /// High-throughput variant of [`Self::catch_up_direct`] that writes `MPG`
    /// microcode directly into `vu_code` (when `vu_code.len() >= 4`), streams
    /// contiguous `DIRECT`/`DIRECTHL` FIFO slices via [`VifDirectSink::on_path2_words`],
    /// and chains `Idle -> Unpack` inline without re-entering the outer loop.
    ///
    /// Returns `true` if any word was written directly to `vu_code`.
    pub fn catch_up_direct_streaming<S: VifDirectSink>(
        &mut self,
        to: Cycle,
        vu_data: &mut [u8],
        vu_code: &mut [u8],
        sink: &mut S,
    ) -> bool {
        let vu_qw_len = vu_data.len() / 16;
        let vu_qw_mask = vu_qw_len.saturating_sub(1);
        let vu_pow2 = vu_qw_len.is_power_of_two() && vu_qw_len > 0;
        let code_len = vu_code.len();
        let code_mask = code_len.saturating_sub(1);
        let code_pow2 = code_len.is_power_of_two() && code_len >= 4;
        let mut code_written = false;

        // Drain any previously queued actions first.
        while self.actions_len > 0 {
            let head = usize::from(self.actions_head) % ACTION_QUEUE_LEN;
            let slot = self.actions[head];
            let Some(action) = slot.to_action() else {
                self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
                self.actions_len -= 1;
                continue;
            };
            let mask = slot.lane_mask & 0x0F;
            if let VifAction::WriteVuData { qword_addr, value } = action {
                self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
                self.actions_len -= 1;
                if vu_qw_len > 0 {
                    write_vu_data_masked(
                        vu_data, vu_qw_len, vu_qw_mask, vu_pow2, qword_addr, value, mask,
                    );
                }
                continue;
            }
            if let VifAction::WriteVuCode { byte_addr, word } = action
                && code_len >= 4
            {
                self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
                self.actions_len -= 1;
                let off = if code_pow2 {
                    usize::from(byte_addr) & !3 & code_mask
                } else {
                    (usize::from(byte_addr) & !3) % code_len
                };
                vu_code[off..off + 4].copy_from_slice(&word.to_le_bytes());
                code_written = true;
                continue;
            }
            if !sink.on_action(action, mask, self.at) {
                if matches!(action, VifAction::Path2Qword(_)) {
                    self.signals.gif_path2_ready = false;
                    if to > self.at {
                        self.at = to;
                    }
                }
                return code_written;
            }
            self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
            self.actions_len -= 1;
        }

        if to <= self.at {
            return code_written;
        }

        if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
            self.at = to;
            return code_written;
        }

        while self.at < to {
            if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
                self.at = to;
                break;
            }
            // Fast bulk path 1: UNPACK (any MODE 0..=3, unmasked or STMASK-masked)
            // with clean word/buffer alignment during non-fill data cycles
            // (`wl > 0 && wl <= cl`, or `wl > cl && cycle_idx < cl`).
            if self.phase == CmdPhase::Unpack
                && self.actions_len == 0
                && !self.unpack.is_fill_cycle()
            {
                if self.unpack.word_rem == 0 && !self.has_word() {
                    // Waiting for more DMA words; nothing can step until FIFO refills.
                    self.at = to;
                    break;
                }
                if self.unpack.buf_len == 0 && self.unpack.word_rem == 0 && vu_qw_len > 0 {
                    let advanced =
                        self.bulk_unpack_direct(to, vu_data, vu_qw_len, vu_qw_mask, vu_pow2);
                    if advanced {
                        if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
                            self.at = to;
                            break;
                        }
                        continue;
                    }
                }
                // Fast path 1c: step partial/unaligned UNPACK directly into
                // `vu_data` without bouncing through `step_one_cycle` and
                // `ActionSlot`, re-entering `bulk_unpack_direct` as soon as
                // word/vector alignment is restored.
                if vu_qw_len > 0 {
                    let mut stepped = false;
                    while self.at < to
                        && self.phase == CmdPhase::Unpack
                        && !self.unpack.is_fill_cycle()
                    {
                        if self.unpack.needs_input_word() && !self.has_word() {
                            break;
                        }
                        let next_word =
                            if self.unpack.needs_input_word() { self.pop_word() } else { None };
                        let step = self.unpack.step(
                            || next_word,
                            self.mode,
                            self.mask,
                            &mut self.row,
                            self.col,
                        );
                        self.at += 1;
                        stepped = true;
                        match step {
                            UnpackStep::NeedMoreBytes => {}
                            UnpackStep::Emit { qword_addr, value, lane_mask, done } => {
                                if (lane_mask & 0x0F) != 0 {
                                    write_vu_data_masked(
                                        vu_data,
                                        vu_qw_len,
                                        vu_qw_mask,
                                        vu_pow2,
                                        qword_addr,
                                        value,
                                        lane_mask & 0x0F,
                                    );
                                }
                                self.num = u32::from(self.unpack.remaining_outputs);
                                if done {
                                    self.finish_command();
                                    break;
                                }
                                if self.unpack.buf_len == 0 && self.unpack.word_rem == 0 {
                                    break;
                                }
                            }
                            UnpackStep::Finished => {
                                self.num = 0;
                                self.finish_command();
                                break;
                            }
                        }
                    }
                    if stepped {
                        if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
                            self.at = to;
                            break;
                        }
                        continue;
                    }
                }
            }

            // Fast bulk path 1b: filling-write STCYCL (`wl == 0 || wl > cl`) while
            // currently in a fill cycle (`is_fill_cycle()`): emit consecutive fill
            // vectors straight into `vu_data` without touching the FIFO.
            if self.phase == CmdPhase::Unpack
                && self.actions_len == 0
                && self.unpack.is_fill_cycle()
                && vu_qw_len > 0
            {
                let masked = self.unpack.masked;
                let mask = self.mask;
                let row = self.row;
                let col = self.col;
                while self.at < to
                    && self.unpack.remaining_outputs > 0
                    && self.unpack.is_fill_cycle()
                {
                    let addr = self.unpack.addr_qwords;
                    let cyc = self.unpack.cycle_idx;
                    let idx = if vu_pow2 {
                        usize::from(addr) & vu_qw_mask
                    } else {
                        usize::from(addr) % vu_qw_len
                    };
                    let off = idx * 16;
                    if !masked {
                        vu_data[off..off + 4].copy_from_slice(&row[0].to_le_bytes());
                        vu_data[off + 4..off + 8].copy_from_slice(&row[1].to_le_bytes());
                        vu_data[off + 8..off + 12].copy_from_slice(&row[2].to_le_bytes());
                        vu_data[off + 12..off + 16].copy_from_slice(&row[3].to_le_bytes());
                    } else {
                        let c = usize::from(cyc.min(3));
                        let m = (mask >> (c * 8)) as u8;
                        for (lane, &r) in row.iter().enumerate() {
                            let w = match (m >> (lane * 2)) & 3 {
                                0 | 1 => r,
                                2 => col[c],
                                _ => continue,
                            };
                            let loff = off + lane * 4;
                            vu_data[loff..loff + 4].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    self.unpack.remaining_outputs -= 1;
                    self.unpack.addr_qwords = (addr + 1) & 0x03FF;
                    if self.unpack.wl == 0 {
                        self.unpack.cycle_idx = cyc.saturating_add(1);
                    } else {
                        let next_cyc = cyc.wrapping_add(1);
                        self.unpack.cycle_idx =
                            if next_cyc >= self.unpack.wl { 0 } else { next_cyc };
                    }
                    self.at += 1;
                }
                self.num = u32::from(self.unpack.remaining_outputs);
                if self.unpack.remaining_outputs == 0 {
                    self.unpack.word_rem = 0;
                    self.finish_command();
                }
                if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
                    self.at = to;
                    break;
                }
                continue;
            }

            // Fast bulk path 2: DIRECT / DIRECTHL PATH2 quadwords straight to GIF
            // in contiguous FIFO slices without per-qword action dispatch.
            if matches!(self.phase, CmdPhase::Direct | CmdPhase::DirectHl)
                && self.actions_len == 0
                && self.fifo_len > 0
                && self.remaining_units > 0
                && self.signals.gif_path2_ready
                && (self.phase == CmdPhase::Direct || !self.signals.gif_path3_image_mode)
            {
                self.align_fifo_to_qword();
                let mut blocked = false;
                while self.at < to && self.fifo_len > 0 && self.remaining_units > 0 {
                    let head = usize::from(self.fifo_head) % VIF1_FIFO_QWORDS;
                    let contig = usize::from(self.fifo_len).min(VIF1_FIFO_QWORDS - head);
                    let max_take = (to - self.at).min(u64::from(self.remaining_units)) as usize;
                    let take = contig.min(max_take);
                    let accepted = sink.on_path2_words(&self.fifo[head..head + take], self.at);
                    if accepted == 0 {
                        self.signals.gif_path2_ready = false;
                        self.at = to;
                        blocked = true;
                        break;
                    }
                    self.fifo_head = ((head + accepted) % VIF1_FIFO_QWORDS) as u8;
                    self.fifo_len -= accepted as u8;
                    self.remaining_units -= accepted as u32;
                    self.at += accepted as u64;
                    if self.remaining_units == 0 {
                        self.finish_command();
                        break;
                    }
                    if accepted < take {
                        self.signals.gif_path2_ready = false;
                        self.at = to;
                        blocked = true;
                        break;
                    }
                }
                if blocked {
                    break;
                }
                if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
                    self.at = to;
                    break;
                }
                continue;
            }

            // Fast bulk path 2b: MPG VU code upload words straight into `vu_code`
            // (in full 4-word quadword chunks when aligned) without bouncing through
            // `on_action` or the 32-entry action queue.
            if self.phase == CmdPhase::MpgData
                && self.actions_len == 0
                && !self.pending_irq_bit
                && !self.stop_after_cmd
                && self.has_word()
            {
                if code_len >= 4 {
                    while self.at < to && self.remaining_units > 0 {
                        if self.cur_qw_rem == 0
                            && self.fifo_len > 0
                            && self.remaining_units >= 4
                            && to - self.at >= 4
                        {
                            let head = usize::from(self.fifo_head) % VIF1_FIFO_QWORDS;
                            let qw = self.fifo[head];
                            self.fifo_head = ((head + 1) % VIF1_FIFO_QWORDS) as u8;
                            self.fifo_len -= 1;
                            let addr = self.pending_addr;
                            let off0 = if code_pow2 {
                                usize::from(addr) & !3 & code_mask
                            } else {
                                (usize::from(addr) & !3) % code_len
                            };
                            if off0 + 16 <= code_len {
                                vu_code[off0..off0 + 4].copy_from_slice(&qw[0].to_le_bytes());
                                vu_code[off0 + 4..off0 + 8].copy_from_slice(&qw[1].to_le_bytes());
                                vu_code[off0 + 8..off0 + 12].copy_from_slice(&qw[2].to_le_bytes());
                                vu_code[off0 + 12..off0 + 16].copy_from_slice(&qw[3].to_le_bytes());
                            } else {
                                for (i, &w) in qw.iter().enumerate() {
                                    let a = addr.wrapping_add((i * 4) as u16);
                                    let off = if code_pow2 {
                                        usize::from(a) & !3 & code_mask
                                    } else {
                                        (usize::from(a) & !3) % code_len
                                    };
                                    vu_code[off..off + 4].copy_from_slice(&w.to_le_bytes());
                                }
                            }
                            self.pending_addr = addr.wrapping_add(16);
                            self.remaining_units -= 4;
                            self.at += 4;
                            code_written = true;
                            continue;
                        }
                        let Some(word) = self.pop_word() else {
                            break;
                        };
                        let addr = self.pending_addr;
                        let off = if code_pow2 {
                            usize::from(addr) & !3 & code_mask
                        } else {
                            (usize::from(addr) & !3) % code_len
                        };
                        vu_code[off..off + 4].copy_from_slice(&word.to_le_bytes());
                        self.pending_addr = addr.wrapping_add(4);
                        self.remaining_units -= 1;
                        self.at += 1;
                        code_written = true;
                    }
                    self.num = self.remaining_units.div_ceil(2);
                    if self.remaining_units == 0 {
                        self.phase = CmdPhase::Idle;
                    }
                    continue;
                }
                let mut blocked = false;
                while self.at < to && self.remaining_units > 0 {
                    let Some(word) = self.pop_word() else {
                        break;
                    };
                    let addr = self.pending_addr;
                    self.pending_addr = addr.wrapping_add(4);
                    self.remaining_units -= 1;
                    self.num = self.remaining_units.div_ceil(2);
                    self.at += 1;
                    let act = VifAction::WriteVuCode { byte_addr: addr, word };
                    if !sink.on_action(act, 0x0F, self.at) {
                        self.push_action(act);
                        blocked = true;
                        break;
                    }
                    if self.remaining_units == 0 {
                        self.phase = CmdPhase::Idle;
                        break;
                    }
                }
                if blocked {
                    break;
                }
                continue;
            }

            // Fast bulk path 3: consume consecutive non-IRQ VIF commands inline
            // without bouncing through `step_one_cycle` and the action queue.
            if self.phase == CmdPhase::Idle
                && self.actions_len == 0
                && !self.stall_next_on_int
                && !self.stop_after_cmd
                && self.has_word()
            {
                let is_vif1 = self.unit == VifUnit::Vif1;
                let mut progressed = false;
                while self.at < to {
                    self.ensure_cur_qw();
                    if self.cur_qw_rem == 0 {
                        break;
                    }
                    let word = self.cur_qw[usize::from(4 - self.cur_qw_rem)];
                    let cmd_byte = (word >> 24) as u8;
                    // Bail to `step_one_cycle` if IRQ bit 31 is set.
                    if (cmd_byte & 0x80) != 0 {
                        break;
                    }
                    let imm = (word & 0xFFFF) as u16;
                    match cmd_byte {
                        0x00 => {
                            // NOP
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.at += 1;
                            progressed = true;
                        }
                        0x01 => {
                            // STCYCL
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.cycle = u32::from(imm);
                            self.at += 1;
                            progressed = true;
                        }
                        0x02 if is_vif1 => {
                            // OFFSET
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.ofst = u32::from(imm & 0x03FF);
                            self.stat &= !stat::DBF;
                            self.tops = self.base;
                            self.at += 1;
                            progressed = true;
                        }
                        0x03 if is_vif1 => {
                            // BASE
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.base = u32::from(imm & 0x03FF);
                            self.at += 1;
                            progressed = true;
                        }
                        0x04 => {
                            // ITOP
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.itops = u32::from(imm & 0x03FF);
                            self.at += 1;
                            progressed = true;
                        }
                        0x05 => {
                            // STMOD
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.mode = u32::from(imm & 0x03);
                            self.at += 1;
                            progressed = true;
                        }
                        0x06 if is_vif1 => {
                            // MSKPATH3
                            let masked = (imm & 0x8000) != 0;
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.path3_masked = masked;
                            self.at += 1;
                            progressed = true;
                            let act = VifAction::SetPath3Mask(masked);
                            if !sink.on_action(act, 0x0F, self.at) {
                                self.push_action(act);
                                return code_written;
                            }
                        }
                        0x07 => {
                            // MARK (non-IRQ)
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.mark = u32::from(imm);
                            self.stat |= stat::MRK;
                            self.at += 1;
                            progressed = true;
                        }
                        0x10 => {
                            // FLUSHE
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.at += 1;
                            progressed = true;
                            if self.signals.vu_running {
                                self.phase = CmdPhase::WaitFlushE;
                                break;
                            }
                        }
                        0x11 if is_vif1 => {
                            // FLUSH
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.at += 1;
                            progressed = true;
                            if self.signals.vu_running
                                || self.signals.gif_path1_active
                                || self.signals.gif_path2_active
                            {
                                self.phase = CmdPhase::WaitFlush;
                                break;
                            }
                        }
                        0x13 if is_vif1 => {
                            // FLUSHA
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.at += 1;
                            progressed = true;
                            if self.signals.vu_running
                                || self.signals.gif_path1_active
                                || self.signals.gif_path2_active
                                || self.signals.gif_path3_pending
                            {
                                self.phase = CmdPhase::WaitFlushA;
                                break;
                            }
                        }
                        0x14 => {
                            // MSCAL
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            let addr = imm.wrapping_mul(8);
                            self.pending_addr = addr;
                            self.at += 1;
                            progressed = true;
                            if self.signals.vu_running {
                                self.phase = CmdPhase::WaitMscal;
                                break;
                            }
                            self.latch_itop_and_top_on_vu_start();
                            self.signals.vu_running = true;
                            let act = VifAction::StartVu { byte_addr: addr };
                            if !sink.on_action(act, 0x0F, self.at) {
                                self.push_action(act);
                                return code_written;
                            }
                        }
                        0x15 if is_vif1 => {
                            // MSCALF
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            let addr = imm.wrapping_mul(8);
                            self.pending_addr = addr;
                            self.at += 1;
                            progressed = true;
                            if self.signals.vu_running
                                || self.signals.gif_path1_active
                                || self.signals.gif_path2_active
                            {
                                self.phase = CmdPhase::WaitMscalf;
                                break;
                            }
                            self.latch_itop_and_top_on_vu_start();
                            self.signals.vu_running = true;
                            let act = VifAction::StartVu { byte_addr: addr };
                            if !sink.on_action(act, 0x0F, self.at) {
                                self.push_action(act);
                                return code_written;
                            }
                        }
                        0x17 => {
                            // MSCNT
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.at += 1;
                            progressed = true;
                            if self.signals.vu_running {
                                self.phase = CmdPhase::WaitMscnt;
                                break;
                            }
                            self.latch_itop_and_top_on_vu_start();
                            self.signals.vu_running = true;
                            if !sink.on_action(VifAction::ContinueVu, 0x0F, self.at) {
                                self.push_action(VifAction::ContinueVu);
                                return code_written;
                            }
                        }
                        0x20 => {
                            // STMASK (1 immediate payload word)
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.phase = CmdPhase::StMask;
                            self.at += 1;
                            progressed = true;
                            if self.at < to
                                && let Some(mw) = self.pop_word()
                            {
                                self.mask = mw;
                                self.phase = CmdPhase::Idle;
                                self.at += 1;
                                continue;
                            }
                            break;
                        }
                        0x30 => {
                            // STROW (4 immediate payload words)
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.sub_index = 0;
                            self.phase = CmdPhase::StRow;
                            self.at += 1;
                            progressed = true;
                            while self.at < to && self.sub_index < 4 {
                                let Some(rw) = self.pop_word() else {
                                    break;
                                };
                                self.row[usize::from(self.sub_index)] = rw;
                                self.sub_index += 1;
                                self.at += 1;
                            }
                            if self.sub_index >= 4 {
                                self.sub_index = 0;
                                self.phase = CmdPhase::Idle;
                                continue;
                            }
                            break;
                        }
                        0x31 => {
                            // STCOL (4 immediate payload words)
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.sub_index = 0;
                            self.phase = CmdPhase::StCol;
                            self.at += 1;
                            progressed = true;
                            while self.at < to && self.sub_index < 4 {
                                let Some(cw) = self.pop_word() else {
                                    break;
                                };
                                self.col[usize::from(self.sub_index)] = cw;
                                self.sub_index += 1;
                                self.at += 1;
                            }
                            if self.sub_index >= 4 {
                                self.sub_index = 0;
                                self.phase = CmdPhase::Idle;
                                continue;
                            }
                            break;
                        }
                        0x4A => {
                            // MPG
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            let num = (word >> 16) & 0xFF;
                            let qwords_or_insts = if num == 0 { 256u32 } else { num };
                            self.pending_addr = imm.wrapping_mul(8);
                            self.remaining_units = qwords_or_insts * 2;
                            self.num = qwords_or_insts;
                            self.phase = if self.signals.vu_running {
                                CmdPhase::WaitMpg
                            } else {
                                CmdPhase::MpgData
                            };
                            self.at += 1;
                            progressed = true;
                            break;
                        }
                        0x50 | 0x51 if is_vif1 => {
                            // DIRECT / DIRECTHL
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.remaining_units = if imm == 0 { 65_536 } else { u32::from(imm) };
                            self.align_fifo_to_qword();
                            self.phase = if cmd_byte == 0x50 {
                                CmdPhase::Direct
                            } else {
                                CmdPhase::DirectHl
                            };
                            self.at += 1;
                            progressed = true;
                            break;
                        }
                        0x60..=0x7F => {
                            let Some(fmt) = UnpackFormat::from_low_nibble(cmd_byte) else {
                                break;
                            };
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            let num = (word >> 16) & 0xFF;
                            let masked = (cmd_byte & 0x10) != 0;
                            let unsigned = (imm & 0x4000) != 0;
                            let mut addr = imm & 0x03FF;
                            if is_vif1 && (imm & 0x8000) != 0 {
                                addr = (addr + (self.tops as u16)) & 0x03FF;
                            }
                            let cl = (self.cycle & 0xFF) as u8;
                            let wl = ((self.cycle >> 8) & 0xFF) as u8;
                            let count = if num == 0 { 256u16 } else { num as u16 };
                            self.num = u32::from(count);
                            self.unpack =
                                UnpackState::start(fmt, masked, unsigned, addr, count, cl, wl);
                            self.phase = CmdPhase::Unpack;
                            self.at += 1;
                            progressed = true;
                            if self.mode == 0
                                && self.at < to
                                && self.has_word()
                                && !self.unpack.is_fill_cycle()
                                && vu_qw_len > 0
                                && self
                                    .bulk_unpack_direct(to, vu_data, vu_qw_len, vu_qw_mask, vu_pow2)
                                && self.phase == CmdPhase::Idle
                                && !self.is_reverse_fdr()
                                && (self.stat & stat::STALL_MASK) == 0
                            {
                                continue;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                if progressed {
                    continue;
                }
            }

            // Fast bulk path 3b: finish multi-word STROW/STCOL payloads inline.
            if matches!(self.phase, CmdPhase::StRow | CmdPhase::StCol) && self.has_word() {
                let is_row = self.phase == CmdPhase::StRow;
                while self.at < to && self.sub_index < 4 {
                    let Some(w) = self.pop_word() else {
                        break;
                    };
                    if is_row {
                        self.row[usize::from(self.sub_index & 3)] = w;
                    } else {
                        self.col[usize::from(self.sub_index & 3)] = w;
                    }
                    self.sub_index += 1;
                    self.at += 1;
                }
                if self.sub_index >= 4 {
                    self.sub_index = 0;
                    self.finish_command();
                }
                continue;
            }

            // Fast bulk path 3c: resolve unblocked WaitFlush*/WaitMscal*/WaitMpg
            // phases inline without bouncing through `step_one_cycle` / `ActionSlot`.
            if self.actions_len == 0 && !self.pending_irq_bit && !self.stop_after_cmd {
                match self.phase {
                    CmdPhase::WaitFlushE if !self.signals.vu_running => {
                        self.phase = CmdPhase::Idle;
                        self.at += 1;
                        continue;
                    }
                    CmdPhase::WaitFlush
                        if !self.signals.vu_running
                            && !self.signals.gif_path1_active
                            && !self.signals.gif_path2_active =>
                    {
                        self.phase = CmdPhase::Idle;
                        self.at += 1;
                        continue;
                    }
                    CmdPhase::WaitFlushA
                        if !self.signals.vu_running
                            && !self.signals.gif_path1_active
                            && !self.signals.gif_path2_active
                            && !self.signals.gif_path3_pending =>
                    {
                        self.phase = CmdPhase::Idle;
                        self.at += 1;
                        continue;
                    }
                    CmdPhase::WaitMscal if !self.signals.vu_running => {
                        let addr = self.pending_addr;
                        self.latch_itop_and_top_on_vu_start();
                        self.signals.vu_running = true;
                        self.phase = CmdPhase::Idle;
                        self.at += 1;
                        let act = VifAction::StartVu { byte_addr: addr };
                        if !sink.on_action(act, 0x0F, self.at) {
                            self.push_action(act);
                            return code_written;
                        }
                        continue;
                    }
                    CmdPhase::WaitMscalf
                        if !self.signals.vu_running
                            && !self.signals.gif_path1_active
                            && !self.signals.gif_path2_active =>
                    {
                        let addr = self.pending_addr;
                        self.latch_itop_and_top_on_vu_start();
                        self.signals.vu_running = true;
                        self.phase = CmdPhase::Idle;
                        self.at += 1;
                        let act = VifAction::StartVu { byte_addr: addr };
                        if !sink.on_action(act, 0x0F, self.at) {
                            self.push_action(act);
                            return code_written;
                        }
                        continue;
                    }
                    CmdPhase::WaitMscnt if !self.signals.vu_running => {
                        self.latch_itop_and_top_on_vu_start();
                        self.signals.vu_running = true;
                        self.phase = CmdPhase::Idle;
                        self.at += 1;
                        if !sink.on_action(VifAction::ContinueVu, 0x0F, self.at) {
                            self.push_action(VifAction::ContinueVu);
                            return code_written;
                        }
                        continue;
                    }
                    CmdPhase::WaitMpg if !self.signals.vu_running => {
                        self.phase = CmdPhase::MpgData;
                        self.at += 1;
                        continue;
                    }
                    _ => {}
                }
            }

            if !self.can_step() {
                self.at = to;
                break;
            }
            self.step_one_cycle();

            // Drain any action(s) emitted by this step immediately.
            let mut blocked = false;
            while self.actions_len > 0 {
                let head = usize::from(self.actions_head) % ACTION_QUEUE_LEN;
                let slot = self.actions[head];
                let Some(action) = slot.to_action() else {
                    self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
                    self.actions_len -= 1;
                    continue;
                };
                let mask = slot.lane_mask & 0x0F;
                if let VifAction::WriteVuData { qword_addr, value } = action {
                    self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
                    self.actions_len -= 1;
                    if vu_qw_len > 0 {
                        write_vu_data_masked(
                            vu_data, vu_qw_len, vu_qw_mask, vu_pow2, qword_addr, value, mask,
                        );
                    }
                    continue;
                }
                if let VifAction::WriteVuCode { byte_addr, word } = action
                    && code_len >= 4
                {
                    self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
                    self.actions_len -= 1;
                    let off = if code_pow2 {
                        usize::from(byte_addr) & !3 & code_mask
                    } else {
                        (usize::from(byte_addr) & !3) % code_len
                    };
                    vu_code[off..off + 4].copy_from_slice(&word.to_le_bytes());
                    code_written = true;
                    continue;
                }
                if !sink.on_action(action, mask, self.at) {
                    if matches!(action, VifAction::Path2Qword(_)) {
                        self.signals.gif_path2_ready = false;
                        self.at = to;
                    }
                    blocked = true;
                    break;
                }
                self.actions_head = ((head + 1) % ACTION_QUEUE_LEN) as u8;
                self.actions_len -= 1;
            }
            if blocked {
                break;
            }
        }
        code_written
    }

    /// How many times in a row [`Self::run_full_fifo`] can run, or 0 when it cannot.
    ///
    /// It needs an unmasked `UNPACK` in `MODE` 0 that goes on longer than that, a full
    /// FIFO, and a format whose vectors are whole words, so that it reads a word in
    /// each cycle.
    #[inline]
    #[must_use]
    pub fn full_fifo_runs(&self) -> usize {
        let u = &self.unpack;
        if self.phase != CmdPhase::Unpack || usize::from(self.fifo_len) != VIF1_FIFO_QWORDS {
            return 0;
        }
        let words = words_per_vector(u.fmt_nibble);
        if words == 0
            || u.masked
            || (self.mode & 3) != 0
            || u.wl == 0
            || u.wl > u.cl
            || self.cur_qw_rem > 3
            || u.word_rem != 0
            || self.actions_len != 0
            || (self.stat & stat::STALL_MASK) != 0
            || self.is_reverse_fdr()
        {
            return 0;
        }
        let whole = usize::from(u.remaining_outputs).saturating_sub(1) * words;
        let runs = whole.saturating_sub(usize::from(u.buf_len / 4)) / (FULL_FIFO_QWORDS * 4);
        if self.copies_quadwords() { runs } else { runs.min(MIXED_RUNS) }
    }

    /// Whether the `UNPACK` copies quadwords to one address after the other.
    #[inline]
    const fn copies_quadwords(&self) -> bool {
        self.unpack.fmt_nibble == 0xC
            && self.unpack.wl == self.unpack.cl
            && self.unpack.buf_len == 0
    }

    /// Runs `runs` stretches of [`FULL_FIFO_CYCLES`], each of which reads
    /// [`FULL_FIFO_QWORDS`] and has the FIFO filled up before the next one. `more` is
    /// what fills it: as many quadwords for each stretch after the first.
    ///
    /// The result is that of [`Self::push_bytes_fast`] and
    /// [`Self::catch_up_direct_streaming`] in turn, when [`Self::full_fifo_runs`]
    /// allows as many runs and `vu_data` holds 16 KB.
    pub fn run_full_fifo(&mut self, runs: usize, more: &[u8], vu_data: &mut [u8]) {
        debug_assert!(runs > 0 && runs <= self.full_fifo_runs());
        debug_assert_eq!(more.len(), (runs - 1) * FULL_FIFO_QWORDS * 16);
        let qwords = runs * FULL_FIFO_QWORDS;
        let head = usize::from(self.fifo_head);
        let rem = usize::from(self.cur_qw_rem);

        // What is read first: the rest of the current quadword, then the FIFO.
        let mut src = [0u8; FIRST_BYTES + (MIXED_RUNS - 1) * FULL_FIFO_QWORDS * 16];
        let mut first = 0;
        let fifo = (0..VIF1_FIFO_QWORDS).map(|i| &self.fifo[(head + i) % VIF1_FIFO_QWORDS]);
        for w in self.cur_qw[4 - rem..].iter().chain(fifo.flatten()) {
            src[first..first + 4].copy_from_slice(&w.to_le_bytes());
            first += 4;
        }

        let (vu_qws, _) = vu_data.as_chunks_mut::<16>();
        if self.copies_quadwords() {
            let u = &mut self.unpack;
            let mut at = usize::from(u.addr_qwords) * 16;
            let from_first = first.min(qwords * 16);
            let flat = vu_qws.as_flattened_mut();
            for mut part in [&src[..from_first], &more[..qwords * 16 - from_first]] {
                while !part.is_empty() {
                    let n = part.len().min(flat.len() - at);
                    flat[at..at + n].copy_from_slice(&part[..n]);
                    at = (at + n) % flat.len();
                    part = &part[n..];
                }
            }
            u.addr_qwords = ((usize::from(u.addr_qwords) + qwords) & 0x03FF) as u16;
            u.cycle_idx = ((usize::from(u.cycle_idx) + qwords) % usize::from(u.wl)) as u8;
            u.remaining_outputs -= qwords as u16;
            u.remaining_words = u.remaining_words.saturating_sub(qwords as u16 * 4);
        } else {
            src[first..first + more.len()].copy_from_slice(more);
            self.unpack_words(src[..qwords * 16].as_chunks::<4>().0, vu_qws);
        }
        self.num = u32::from(self.unpack.remaining_outputs);

        // The FIFO as the last fill left it, less what was read since.
        let more = more.as_chunks::<16>().0;
        let old = more.len().saturating_sub(VIF1_FIFO_QWORDS);
        for (i, qw) in more.iter().enumerate().skip(old) {
            self.fifo[(head + i) % VIF1_FIFO_QWORDS] = qword_to_words(u128::from_le_bytes(*qw));
        }
        self.fifo_head = ((head + qwords) % VIF1_FIFO_QWORDS) as u8;
        self.fifo_len = (VIF1_FIFO_QWORDS - FULL_FIFO_QWORDS) as u8;
        if rem > 0 {
            self.cur_qw = self.fifo[(head + qwords - 1) % VIF1_FIFO_QWORDS];
        }
        self.at += runs as u64 * FULL_FIFO_CYCLES;
    }

    /// Unpacks `src` in a format of [`words_per_vector`], without a mask and in `MODE`
    /// 0. A vector may have begun before it and may go on after it.
    fn unpack_words(&mut self, src: &[[u8; 4]], vu_qws: &mut [[u8; 16]]) {
        fn put(u: &mut UnpackState, vu_qws: &mut [[u8; 16]], v: [u32; 4]) {
            let len = vu_qws.len();
            vu_qws[usize::from(u.addr_qwords) % len] = words_to_qword(v).to_le_bytes();
            u.cycle_idx += 1;
            u.addr_qwords += 1;
            if u.cycle_idx >= u.wl {
                u.cycle_idx = 0;
                u.addr_qwords += u16::from(u.cl - u.wl);
            }
            u.addr_qwords &= 0x03FF;
        }
        #[inline(always)]
        fn all<const N: usize>(
            u: &mut UnpackState,
            vu_qws: &mut [[u8; 16]],
            src: &[[u8; 4]],
            vector: impl Fn([u32; N]) -> [u32; 4],
        ) {
            for words in src.as_chunks::<N>().0 {
                put(u, vu_qws, vector(words.map(u32::from_le_bytes)));
            }
        }

        let words = words_per_vector(self.unpack.fmt_nibble);
        let begun = usize::from(self.unpack.buf_len / 4);
        let lead = if begun > 0 { words - begun } else { 0 };
        let vectors = (src.len() - lead) / words;
        let (before, rest) = src.split_at(lead);
        let (whole, after) = rest.split_at(vectors * words);
        self.step_words(before, vu_qws);
        let u = &mut self.unpack;
        let unsigned = u.unsigned;
        let half = |v: u32| if unsigned { v & 0xFFFF } else { v as u16 as i16 as u32 };
        let byte = |v: u32| if unsigned { v & 0xFF } else { v as u8 as i8 as u32 };
        match u.fmt_nibble {
            0x0 => all(u, vu_qws, whole, |[x]| [x; 4]),
            0x4 => all(u, vu_qws, whole, |[x, y]| [x, y, x, y]),
            0x8 => all(u, vu_qws, whole, |[x, y, z]| [x, y, z, 0]),
            0xC => all(u, vu_qws, whole, |v: [u32; 4]| v),
            0xD => {
                all(u, vu_qws, whole, |[a, b]| [half(a), half(a >> 16), half(b), half(b >> 16)]);
            }
            _ => all(u, vu_qws, whole, |[a]| [byte(a), byte(a >> 8), byte(a >> 16), byte(a >> 24)]),
        }
        u.remaining_outputs -= vectors as u16;
        u.remaining_words = u.remaining_words.saturating_sub(whole.len() as u16);
        self.step_words(after, vu_qws);
    }

    /// Unpacks a few words one after the other.
    fn step_words(&mut self, words: &[[u8; 4]], vu_qws: &mut [[u8; 16]]) {
        for &w in words {
            let word = Some(u32::from_le_bytes(w));
            let step = self.unpack.step(|| word, 0, self.mask, &mut self.row, self.col);
            if let UnpackStep::Emit { qword_addr, value, .. } = step {
                let len = vu_qws.len();
                vu_qws[usize::from(qword_addr) % len] = words_to_qword(value).to_le_bytes();
            }
        }
    }

    /// Fast inner loop for contiguous/skipping `UNPACK` formats (any `MODE`
    /// `0..=3`, unmasked or `STMASK`-masked), writing unpacked 128-bit vectors
    /// straight into `vu_data`.
    ///
    /// Unifies unmasked and uniform-`STMASK` `MODE == 0` into one compact
    /// branchless 128-bit-mask fast path (keeping L1 instruction cache footprint
    /// small) and delegates rare `MODE != 0` or non-uniform `STMASK` cases to
    /// [`Self::bulk_unpack_slow`].
    fn bulk_unpack_direct(
        &mut self,
        to: Cycle,
        vu_data: &mut [u8],
        vu_qw_len: usize,
        vu_qw_mask: usize,
        vu_pow2: bool,
    ) -> bool {
        let Some(fmt) = UnpackFormat::from_low_nibble(self.unpack.fmt_nibble) else {
            return false;
        };

        let mode = self.mode & 3;
        let masked = self.unpack.masked;
        let mask = self.mask;
        let row = self.row;
        let col = self.col;
        let unsigned = self.unpack.unsigned;
        let wl = self.unpack.wl;
        let cl = self.unpack.cl;
        let filling_write = (wl == 0 && cl > 0) || wl > cl;
        let skip = if wl == 0 || wl > cl { 0 } else { u16::from(cl - wl) };
        let mut addr = self.unpack.addr_qwords;
        let mut cyc = self.unpack.cycle_idx;
        let max_outputs = if filling_write {
            u64::from(self.unpack.remaining_outputs).min(u64::from(cl.saturating_sub(cyc)))
        } else {
            u64::from(self.unpack.remaining_outputs)
        };
        if max_outputs == 0 {
            return false;
        }

        let m0 = mask as u8;
        let uses_col =
            (m0 & 3) == 2 || ((m0 >> 2) & 3) == 2 || ((m0 >> 4) & 3) == 2 || ((m0 >> 6) & 3) == 2;
        let uniform_col = !uses_col || (col[0] == col[1] && col[0] == col[2] && col[0] == col[3]);
        let uniform_mask = masked
            && mode == 0
            && vu_pow2
            && (wl == 1 || (mask == u32::from_le_bytes([m0, m0, m0, m0]) && uniform_col));
        let fast_mode = mode == 0 && vu_pow2 && (!masked || uniform_mask);

        if !fast_mode {
            return self.bulk_unpack_slow(
                fmt,
                to,
                vu_data,
                vu_qw_len,
                vu_qw_mask,
                vu_pow2,
                filling_write,
                skip,
                max_outputs,
            );
        }

        let (data_mask, rep_val, wp_mask) = if !masked {
            (u128::MAX, 0u128, 0u128)
        } else {
            let col_v = col[0];
            let mut dm = 0u128;
            let mut rv = 0u128;
            let mut wm = 0u128;
            for (lane, &r) in row.iter().enumerate() {
                let shift = lane * 32;
                match (m0 >> (lane * 2)) & 3 {
                    0 => dm |= 0xFFFF_FFFFu128 << shift,
                    1 => rv |= u128::from(r) << shift,
                    2 => rv |= u128::from(col_v) << shift,
                    _ => wm |= 0xFFFF_FFFFu128 << shift,
                }
            }
            (dm, rv, wm)
        };

        let fifo = &self.fifo;
        let mut cur_qw = self.cur_qw;
        let mut cur_qw_rem = self.cur_qw_rem;
        let mut fifo_head = self.fifo_head;
        let mut fifo_len = self.fifo_len;

        #[inline(always)]
        fn pop_word_local(
            fifo: &[[u32; 4]; VIF1_FIFO_QWORDS],
            cur_qw: &mut [u32; 4],
            cur_qw_rem: &mut u8,
            fifo_head: &mut u8,
            fifo_len: &mut u8,
        ) -> u32 {
            if *cur_qw_rem == 0 {
                let head = usize::from(*fifo_head) & (VIF1_FIFO_QWORDS - 1);
                *cur_qw = fifo[head];
                *fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                *fifo_len -= 1;
                *cur_qw_rem = 3;
                return cur_qw[0];
            }
            let idx = usize::from(4 - *cur_qw_rem);
            *cur_qw_rem -= 1;
            cur_qw[idx]
        }

        let (vu_qws, _) = vu_data.as_chunks_mut::<16>();
        let const_stride: u16 = if skip == 0 {
            1
        } else if wl == 1 {
            u16::from(cl)
        } else {
            0
        };

        #[inline(always)]
        fn step_addr(addr: &mut u16, cyc: &mut u8, wl: u8, skip: u16, const_stride: u16) {
            if const_stride != 0 {
                *addr = (*addr + const_stride) & 0x03FF;
            } else {
                let next_cyc = cyc.wrapping_add(1);
                if next_cyc >= wl {
                    *cyc = 0;
                    *addr = (*addr + 1 + skip) & 0x03FF;
                } else {
                    *cyc = next_cyc;
                    *addr = (*addr + 1) & 0x03FF;
                }
            }
        }

        #[inline(always)]
        fn finish_cyc(cyc: u8, vecs: u64, wl: u8, skip: u16) -> u8 {
            if wl == 0 {
                (u64::from(cyc).saturating_add(vecs)).min(255) as u8
            } else if skip == 0 {
                ((u64::from(cyc) + vecs) % u64::from(wl)) as u8
            } else if wl == 1 {
                0
            } else {
                cyc
            }
        }

        let write_fast = |vu_qws: &mut [[u8; 16]], addr: u16, val: [u32; 4]| {
            let dst = &mut vu_qws[usize::from(addr) & vu_qw_mask];
            if !masked {
                dst[0..4].copy_from_slice(&val[0].to_le_bytes());
                dst[4..8].copy_from_slice(&val[1].to_le_bytes());
                dst[8..12].copy_from_slice(&val[2].to_le_bytes());
                dst[12..16].copy_from_slice(&val[3].to_le_bytes());
                return;
            }
            let raw = u128::from(val[0])
                | (u128::from(val[1]) << 32)
                | (u128::from(val[2]) << 64)
                | (u128::from(val[3]) << 96);
            let out = if wp_mask == 0 {
                (raw & data_mask) | rep_val
            } else {
                (u128::from_le_bytes(*dst) & wp_mask) | (raw & data_mask) | rep_val
            };
            *dst = out.to_le_bytes();
        };

        let avail_words = u64::from(cur_qw_rem) + u64::from(fifo_len) * 4;
        let budget = to.saturating_sub(self.at);
        let ext16 =
            |v: u16| -> u32 { if unsigned { u32::from(v) } else { i32::from(v as i16) as u32 } };
        let ext8 =
            |b: u8| -> u32 { if unsigned { u32::from(b) } else { i32::from(b as i8) as u32 } };

        let (total_vecs, words_used, cycs_used): (u64, u64, u64) = match fmt {
            UnpackFormat::V4_32 => {
                let n = (avail_words / 4).min(budget / 4).min(max_outputs);
                if n == 0 {
                    return false;
                }
                let mut rem = n;
                if cur_qw_rem == 4 {
                    cur_qw_rem = 0;
                    write_fast(vu_qws, addr, cur_qw);
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    rem -= 1;
                }
                match cur_qw_rem {
                    0 if !masked && const_stride == 1 => {
                        let mut left = rem as usize;
                        while left > 0 {
                            let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                            let dst = usize::from(addr) & vu_qw_mask;
                            let run = left.min(VIF1_FIFO_QWORDS - head).min(vu_qw_len - dst);
                            for (d, s) in
                                vu_qws[dst..dst + run].iter_mut().zip(&fifo[head..head + run])
                            {
                                d[0..4].copy_from_slice(&s[0].to_le_bytes());
                                d[4..8].copy_from_slice(&s[1].to_le_bytes());
                                d[8..12].copy_from_slice(&s[2].to_le_bytes());
                                d[12..16].copy_from_slice(&s[3].to_le_bytes());
                            }
                            fifo_head = ((head + run) & (VIF1_FIFO_QWORDS - 1)) as u8;
                            fifo_len -= run as u8;
                            addr = (addr + run as u16) & 0x03FF;
                            left -= run;
                        }
                    }
                    0 => {
                        for _ in 0..rem {
                            let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                            let qw = fifo[head];
                            fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                            fifo_len -= 1;
                            write_fast(vu_qws, addr, qw);
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                    3 => {
                        for _ in 0..rem {
                            let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                            let next = fifo[head];
                            fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                            fifo_len -= 1;
                            let qw = [cur_qw[1], cur_qw[2], cur_qw[3], next[0]];
                            cur_qw = next;
                            write_fast(vu_qws, addr, qw);
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                    2 => {
                        for _ in 0..rem {
                            let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                            let next = fifo[head];
                            fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                            fifo_len -= 1;
                            let qw = [cur_qw[2], cur_qw[3], next[0], next[1]];
                            cur_qw = next;
                            write_fast(vu_qws, addr, qw);
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                    _ => {
                        for _ in 0..rem {
                            let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                            let next = fifo[head];
                            fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                            fifo_len -= 1;
                            let qw = [cur_qw[3], next[0], next[1], next[2]];
                            cur_qw = next;
                            write_fast(vu_qws, addr, qw);
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                }
                (n, n * 4, n * 4)
            }
            UnpackFormat::V3_32 => {
                let n = (avail_words / 3).min(budget / 3).min(max_outputs);
                if n == 0 {
                    return false;
                }
                let mut rem = n;
                if cur_qw_rem == 0 {
                    let quads = rem >> 2;
                    for _ in 0..quads {
                        let h0 = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                        let h1 = (h0 + 1) & (VIF1_FIFO_QWORDS - 1);
                        let h2 = (h0 + 2) & (VIF1_FIFO_QWORDS - 1);
                        let q0 = fifo[h0];
                        let q1 = fifo[h1];
                        let q2 = fifo[h2];
                        fifo_head = ((h0 + 3) & (VIF1_FIFO_QWORDS - 1)) as u8;
                        fifo_len -= 3;
                        write_fast(vu_qws, addr, [q0[0], q0[1], q0[2], 0]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        write_fast(vu_qws, addr, [q0[3], q1[0], q1[1], 0]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        write_fast(vu_qws, addr, [q1[2], q1[3], q2[0], 0]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        write_fast(vu_qws, addr, [q2[1], q2[2], q2[3], 0]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                    rem &= 3;
                }
                for _ in 0..rem {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w2 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(vu_qws, addr, [w0, w1, w2, 0]);
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                (n, n * 3, n * 3)
            }
            UnpackFormat::V2_32 => {
                let n = (avail_words / 2).min(budget / 2).min(max_outputs);
                if n == 0 {
                    return false;
                }
                let mut rem = n;
                if cur_qw_rem == 0 {
                    let pairs = rem >> 1;
                    for _ in 0..pairs {
                        let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                        let [w0, w1, w2, w3] = fifo[head];
                        fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                        fifo_len -= 1;
                        write_fast(vu_qws, addr, [w0, w1, w0, w1]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        write_fast(vu_qws, addr, [w2, w3, w2, w3]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                    rem &= 1;
                }
                for _ in 0..rem {
                    let x = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let y = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(vu_qws, addr, [x, y, x, y]);
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                (n, n * 2, n * 2)
            }
            UnpackFormat::S32 => {
                let n = avail_words.min(budget).min(max_outputs);
                if n == 0 {
                    return false;
                }
                let mut rem = n;
                if cur_qw_rem == 0 {
                    let quads = rem >> 2;
                    for _ in 0..quads {
                        let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                        let words = fifo[head];
                        fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                        fifo_len -= 1;
                        for x in words {
                            write_fast(vu_qws, addr, [x; 4]);
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                    rem &= 3;
                }
                for _ in 0..rem {
                    let x = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(vu_qws, addr, [x; 4]);
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                (n, n, n)
            }
            UnpackFormat::V4_16 => {
                let n = (avail_words / 2).min(budget / 2).min(max_outputs);
                if n == 0 {
                    return false;
                }
                let mut rem = n;
                if cur_qw_rem == 2 || cur_qw_rem == 4 {
                    let prefix = rem.min(u64::from(cur_qw_rem >> 1));
                    for _ in 0..prefix {
                        let idx = usize::from(4 - cur_qw_rem);
                        let w0 = cur_qw[idx];
                        let w1 = cur_qw[idx + 1];
                        cur_qw_rem -= 2;
                        write_fast(
                            vu_qws,
                            addr,
                            [
                                ext16(w0 as u16),
                                ext16((w0 >> 16) as u16),
                                ext16(w1 as u16),
                                ext16((w1 >> 16) as u16),
                            ],
                        );
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                    rem -= prefix;
                }
                if cur_qw_rem == 0 {
                    let pairs = rem >> 1;
                    for _ in 0..pairs {
                        let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                        let [w0, w1, w2, w3] = fifo[head];
                        fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                        fifo_len -= 1;
                        write_fast(
                            vu_qws,
                            addr,
                            [
                                ext16(w0 as u16),
                                ext16((w0 >> 16) as u16),
                                ext16(w1 as u16),
                                ext16((w1 >> 16) as u16),
                            ],
                        );
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        write_fast(
                            vu_qws,
                            addr,
                            [
                                ext16(w2 as u16),
                                ext16((w2 >> 16) as u16),
                                ext16(w3 as u16),
                                ext16((w3 >> 16) as u16),
                            ],
                        );
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                    rem &= 1;
                }
                for _ in 0..rem {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(
                        vu_qws,
                        addr,
                        [
                            ext16(w0 as u16),
                            ext16((w0 >> 16) as u16),
                            ext16(w1 as u16),
                            ext16((w1 >> 16) as u16),
                        ],
                    );
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                (n, n * 2, n * 2)
            }
            UnpackFormat::V2_16 => {
                let n = avail_words.min(budget).min(max_outputs);
                if n == 0 {
                    return false;
                }
                let mut rem = n;
                if cur_qw_rem == 0 {
                    let quads = rem >> 2;
                    for _ in 0..quads {
                        let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                        let words = fifo[head];
                        fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                        fifo_len -= 1;
                        for w0 in words {
                            let (x, y) = (ext16(w0 as u16), ext16((w0 >> 16) as u16));
                            write_fast(vu_qws, addr, [x, y, x, y]);
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                    rem &= 3;
                }
                for _ in 0..rem {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let (x, y) = (ext16(w0 as u16), ext16((w0 >> 16) as u16));
                    write_fast(vu_qws, addr, [x, y, x, y]);
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                (n, n, n)
            }
            UnpackFormat::V4_8 => {
                let n = avail_words.min(budget).min(max_outputs);
                if n == 0 {
                    return false;
                }
                let mut rem = n;
                if cur_qw_rem > 0 {
                    let prefix = rem.min(u64::from(cur_qw_rem));
                    for _ in 0..prefix {
                        let w0 = cur_qw[usize::from(4 - cur_qw_rem)];
                        cur_qw_rem -= 1;
                        write_fast(
                            vu_qws,
                            addr,
                            [
                                ext8(w0 as u8),
                                ext8((w0 >> 8) as u8),
                                ext8((w0 >> 16) as u8),
                                ext8((w0 >> 24) as u8),
                            ],
                        );
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                    rem -= prefix;
                }
                if cur_qw_rem == 0 {
                    let quads = rem >> 2;
                    for _ in 0..quads {
                        let head = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                        let words = fifo[head];
                        fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                        fifo_len -= 1;
                        for w0 in words {
                            write_fast(
                                vu_qws,
                                addr,
                                [
                                    ext8(w0 as u8),
                                    ext8((w0 >> 8) as u8),
                                    ext8((w0 >> 16) as u8),
                                    ext8((w0 >> 24) as u8),
                                ],
                            );
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                    rem &= 3;
                }
                for _ in 0..rem {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(
                        vu_qws,
                        addr,
                        [
                            ext8(w0 as u8),
                            ext8((w0 >> 8) as u8),
                            ext8((w0 >> 16) as u8),
                            ext8((w0 >> 24) as u8),
                        ],
                    );
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                (n, n, n)
            }
            UnpackFormat::V3_16 => {
                let max_pairs = (avail_words / 3).min(budget / 4).min(max_outputs / 2);
                let rem_after = max_outputs - max_pairs * 2;
                let tail_one = !filling_write
                    && rem_after == 1
                    && (avail_words - max_pairs * 3) >= 2
                    && (budget - max_pairs * 4) >= 2;
                if max_pairs == 0 && !tail_one {
                    return false;
                }
                let mut rem_pairs = max_pairs;
                if cur_qw_rem == 0 {
                    let blocks = rem_pairs >> 2;
                    for _ in 0..blocks {
                        let h0 = usize::from(fifo_head) & (VIF1_FIFO_QWORDS - 1);
                        let h1 = (h0 + 1) & (VIF1_FIFO_QWORDS - 1);
                        let h2 = (h0 + 2) & (VIF1_FIFO_QWORDS - 1);
                        let q0 = fifo[h0];
                        let q1 = fifo[h1];
                        let q2 = fifo[h2];
                        fifo_head = ((h0 + 3) & (VIF1_FIFO_QWORDS - 1)) as u8;
                        fifo_len -= 3;
                        for (w0, w1, w2) in [
                            (q0[0], q0[1], q0[2]),
                            (q0[3], q1[0], q1[1]),
                            (q1[2], q1[3], q2[0]),
                            (q2[1], q2[2], q2[3]),
                        ] {
                            write_fast(
                                vu_qws,
                                addr,
                                [ext16(w0 as u16), ext16((w0 >> 16) as u16), ext16(w1 as u16), 0],
                            );
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                            write_fast(
                                vu_qws,
                                addr,
                                [
                                    ext16((w1 >> 16) as u16),
                                    ext16(w2 as u16),
                                    ext16((w2 >> 16) as u16),
                                    0,
                                ],
                            );
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                    rem_pairs &= 3;
                }
                for _ in 0..rem_pairs {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w2 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(
                        vu_qws,
                        addr,
                        [ext16(w0 as u16), ext16((w0 >> 16) as u16), ext16(w1 as u16), 0],
                    );
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    write_fast(
                        vu_qws,
                        addr,
                        [ext16((w1 >> 16) as u16), ext16(w2 as u16), ext16((w2 >> 16) as u16), 0],
                    );
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                if tail_one {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(
                        vu_qws,
                        addr,
                        [ext16(w0 as u16), ext16((w0 >> 16) as u16), ext16(w1 as u16), 0],
                    );
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                (
                    max_pairs * 2 + u64::from(tail_one),
                    max_pairs * 3 + if tail_one { 2 } else { 0 },
                    max_pairs * 4 + if tail_one { 2 } else { 0 },
                )
            }
            UnpackFormat::V3_8 => {
                let max_quads = (avail_words / 3).min(budget / 6).min(max_outputs / 4);
                let rem_after = max_outputs - max_quads * 4;
                let tail_vecs = if !filling_write
                    && (1..=3).contains(&rem_after)
                    && (avail_words - max_quads * 3) >= rem_after
                    && (budget - max_quads * 6) >= rem_after * 2 - 1
                {
                    rem_after
                } else {
                    0
                };
                if max_quads == 0 && tail_vecs == 0 {
                    return false;
                }
                for _ in 0..max_quads {
                    let b0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    )
                    .to_le_bytes();
                    let b1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    )
                    .to_le_bytes();
                    let b2 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    )
                    .to_le_bytes();
                    for val in [
                        [ext8(b0[0]), ext8(b0[1]), ext8(b0[2]), 0],
                        [ext8(b0[3]), ext8(b1[0]), ext8(b1[1]), 0],
                        [ext8(b1[2]), ext8(b1[3]), ext8(b2[0]), 0],
                        [ext8(b2[1]), ext8(b2[2]), ext8(b2[3]), 0],
                    ] {
                        write_fast(vu_qws, addr, val);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                }
                if tail_vecs > 0 {
                    let b0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    )
                    .to_le_bytes();
                    write_fast(vu_qws, addr, [ext8(b0[0]), ext8(b0[1]), ext8(b0[2]), 0]);
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    if tail_vecs >= 2 {
                        let b1 = pop_word_local(
                            fifo,
                            &mut cur_qw,
                            &mut cur_qw_rem,
                            &mut fifo_head,
                            &mut fifo_len,
                        )
                        .to_le_bytes();
                        write_fast(vu_qws, addr, [ext8(b0[3]), ext8(b1[0]), ext8(b1[1]), 0]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        if tail_vecs == 3 {
                            let b2 = pop_word_local(
                                fifo,
                                &mut cur_qw,
                                &mut cur_qw_rem,
                                &mut fifo_head,
                                &mut fifo_len,
                            )
                            .to_le_bytes();
                            write_fast(vu_qws, addr, [ext8(b1[2]), ext8(b1[3]), ext8(b2[0]), 0]);
                            step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                        }
                    }
                }
                (
                    max_quads * 4 + tail_vecs,
                    max_quads * 3 + tail_vecs,
                    max_quads * 6 + if tail_vecs > 0 { tail_vecs * 2 - 1 } else { 0 },
                )
            }
            UnpackFormat::S16 | UnpackFormat::V2_8 | UnpackFormat::V4_5 => {
                let max_words = avail_words.min(budget / 2).min(max_outputs / 2);
                let rem_after = max_outputs - max_words * 2;
                let tail_one = !filling_write
                    && rem_after == 1
                    && (avail_words - max_words) >= 1
                    && (budget - max_words * 2) >= 1;
                if max_words == 0 && !tail_one {
                    return false;
                }
                let decode_pair = |w: u32| -> [[u32; 4]; 2] {
                    match fmt {
                        UnpackFormat::S16 => [[ext16(w as u16); 4], [ext16((w >> 16) as u16); 4]],
                        UnpackFormat::V2_8 => {
                            let (x0, y0) = (ext8(w as u8), ext8((w >> 8) as u8));
                            let (x1, y1) = (ext8((w >> 16) as u8), ext8((w >> 24) as u8));
                            [[x0, y0, x0, y0], [x1, y1, x1, y1]]
                        }
                        UnpackFormat::V4_5 => {
                            let (r0, r1) = (w as u16, (w >> 16) as u16);
                            [
                                [
                                    u32::from((r0 & 0x1F) << 3),
                                    u32::from(((r0 >> 5) & 0x1F) << 3),
                                    u32::from(((r0 >> 10) & 0x1F) << 3),
                                    u32::from(((r0 >> 15) & 1) << 7),
                                ],
                                [
                                    u32::from((r1 & 0x1F) << 3),
                                    u32::from(((r1 >> 5) & 0x1F) << 3),
                                    u32::from(((r1 >> 10) & 0x1F) << 3),
                                    u32::from(((r1 >> 15) & 1) << 7),
                                ],
                            ]
                        }
                        _ => unreachable!(),
                    }
                };
                for _ in 0..max_words {
                    let w = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    for val in decode_pair(w) {
                        write_fast(vu_qws, addr, val);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                }
                if tail_one {
                    let w = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    write_fast(vu_qws, addr, decode_pair(w)[0]);
                    step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                }
                let tv = max_words * 2 + u64::from(tail_one);
                (tv, max_words + u64::from(tail_one), tv)
            }
            UnpackFormat::S8 => {
                let max_words = avail_words.min(budget / 4).min(max_outputs / 4);
                let rem_after = max_outputs - max_words * 4;
                let tail_vecs = if !filling_write
                    && (1..=3).contains(&rem_after)
                    && (avail_words - max_words) >= 1
                    && (budget - max_words * 4) >= rem_after
                {
                    rem_after
                } else {
                    0
                };
                if max_words == 0 && tail_vecs == 0 {
                    return false;
                }
                for _ in 0..max_words {
                    let b = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    )
                    .to_le_bytes();
                    for byte in b {
                        write_fast(vu_qws, addr, [ext8(byte); 4]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                }
                if tail_vecs > 0 {
                    let b = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    )
                    .to_le_bytes();
                    for &byte in &b[..tail_vecs as usize] {
                        write_fast(vu_qws, addr, [ext8(byte); 4]);
                        step_addr(&mut addr, &mut cyc, wl, skip, const_stride);
                    }
                }
                let tv = max_words * 4 + tail_vecs;
                (tv, max_words + u64::from(tail_vecs > 0), tv)
            }
        };

        cyc = finish_cyc(cyc, total_vecs, wl, skip);
        self.cur_qw = cur_qw;
        self.cur_qw_rem = cur_qw_rem;
        self.fifo_head = fifo_head;
        self.fifo_len = fifo_len;
        self.unpack.addr_qwords = addr;
        self.unpack.cycle_idx = cyc;
        self.unpack.remaining_outputs -= total_vecs as u16;
        self.unpack.remaining_words = self.unpack.remaining_words.saturating_sub(words_used as u16);
        self.num = u32::from(self.unpack.remaining_outputs);
        self.at += cycs_used;
        if self.unpack.remaining_outputs == 0 {
            self.finish_command();
        }
        true
    }

    /// Cold fallback for `bulk_unpack_direct` when `MODE != 0`, `STMASK` varies
    /// across cycles, or VU data length is not a power of two. Kept out-of-line
    /// so [`Self::bulk_unpack_direct`] stays compact in L1 instruction cache.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bulk_unpack_slow(
        &mut self,
        fmt: UnpackFormat,
        to: Cycle,
        vu_data: &mut [u8],
        vu_qw_len: usize,
        vu_qw_mask: usize,
        vu_pow2: bool,
        filling_write: bool,
        skip: u16,
        max_outputs: u64,
    ) -> bool {
        let mode = self.mode & 3;
        let masked = self.unpack.masked;
        let mask = self.mask;
        let mut row = self.row;
        let col = self.col;
        let unsigned = self.unpack.unsigned;
        let wl = self.unpack.wl;
        let mut addr = self.unpack.addr_qwords;
        let mut cyc = self.unpack.cycle_idx;

        let fifo = &self.fifo;
        let mut cur_qw = self.cur_qw;
        let mut cur_qw_rem = self.cur_qw_rem;
        let mut fifo_head = self.fifo_head;
        let mut fifo_len = self.fifo_len;

        #[inline(always)]
        fn pop_word_local(
            fifo: &[[u32; 4]; VIF1_FIFO_QWORDS],
            cur_qw: &mut [u32; 4],
            cur_qw_rem: &mut u8,
            fifo_head: &mut u8,
            fifo_len: &mut u8,
        ) -> u32 {
            if *cur_qw_rem == 0 {
                let head = usize::from(*fifo_head) & (VIF1_FIFO_QWORDS - 1);
                *cur_qw = fifo[head];
                *fifo_head = ((head + 1) & (VIF1_FIFO_QWORDS - 1)) as u8;
                *fifo_len -= 1;
                *cur_qw_rem = 3;
                return cur_qw[0];
            }
            let idx = usize::from(4 - *cur_qw_rem);
            *cur_qw_rem -= 1;
            cur_qw[idx]
        }

        let (vu_qws, _) = vu_data.as_chunks_mut::<16>();
        let mut emit_slow = |val: [u32; 4], addr: &mut u16, cyc: &mut u8, row: &mut [u32; 4]| {
            let idx = if vu_pow2 {
                usize::from(*addr) & vu_qw_mask
            } else {
                usize::from(*addr) % vu_qw_len
            };
            let dst = &mut vu_qws[idx];
            let c = usize::from((*cyc).min(3));
            let m = if masked { (mask >> (c * 8)) as u8 } else { 0 };
            for lane in 0..4usize {
                let code = (m >> (lane * 2)) & 3;
                let w = match code {
                    0 => match mode {
                        0 => val[lane],
                        1 => val[lane].wrapping_add(row[lane]),
                        2 => {
                            let s = val[lane].wrapping_add(row[lane]);
                            row[lane] = s;
                            s
                        }
                        _ => {
                            row[lane] = val[lane];
                            val[lane]
                        }
                    },
                    1 => row[lane],
                    2 => col[c],
                    _ => continue,
                };
                let loff = lane * 4;
                dst[loff..loff + 4].copy_from_slice(&w.to_le_bytes());
            }
            if wl == 0 {
                *addr = (*addr + 1) & 0x03FF;
                *cyc = cyc.saturating_add(1);
            } else {
                let next_cyc = cyc.wrapping_add(1);
                if next_cyc >= wl {
                    *cyc = 0;
                    *addr = (*addr + 1 + skip) & 0x03FF;
                } else {
                    *cyc = next_cyc;
                    *addr = (*addr + 1) & 0x03FF;
                }
            }
        };

        let avail_words = u64::from(cur_qw_rem) + u64::from(fifo_len) * 4;
        let budget = to.saturating_sub(self.at);
        let ext16 =
            |v: u16| -> u32 { if unsigned { u32::from(v) } else { i32::from(v as i16) as u32 } };
        let ext8 =
            |b: u8| -> u32 { if unsigned { u32::from(b) } else { i32::from(b as i8) as u32 } };

        let words_per_vec: u64 = match fmt {
            UnpackFormat::V4_32 => 4,
            UnpackFormat::V3_32 => 3,
            UnpackFormat::V2_32 | UnpackFormat::V4_16 => 2,
            UnpackFormat::S32 | UnpackFormat::V2_16 | UnpackFormat::V4_8 => 1,
            UnpackFormat::V3_16 => {
                let max_pairs = (avail_words / 3).min(budget / 4).min(max_outputs / 2);
                let tail_one = !filling_write
                    && max_outputs - max_pairs * 2 == 1
                    && (avail_words - max_pairs * 3) >= 2
                    && (budget - max_pairs * 4) >= 2;
                if max_pairs == 0 && !tail_one {
                    return false;
                }
                for _ in 0..max_pairs {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w2 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    emit_slow(
                        [ext16(w0 as u16), ext16((w0 >> 16) as u16), ext16(w1 as u16), 0],
                        &mut addr,
                        &mut cyc,
                        &mut row,
                    );
                    emit_slow(
                        [ext16((w1 >> 16) as u16), ext16(w2 as u16), ext16((w2 >> 16) as u16), 0],
                        &mut addr,
                        &mut cyc,
                        &mut row,
                    );
                }
                if tail_one {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    emit_slow(
                        [ext16(w0 as u16), ext16((w0 >> 16) as u16), ext16(w1 as u16), 0],
                        &mut addr,
                        &mut cyc,
                        &mut row,
                    );
                }
                let tv = (max_pairs * 2 + u64::from(tail_one)) as u16;
                let wu = (max_pairs * 3 + if tail_one { 2 } else { 0 }) as u16;
                self.cur_qw = cur_qw;
                self.cur_qw_rem = cur_qw_rem;
                self.fifo_head = fifo_head;
                self.fifo_len = fifo_len;
                self.row = row;
                self.unpack.addr_qwords = addr;
                self.unpack.cycle_idx = cyc;
                self.unpack.remaining_outputs -= tv;
                self.unpack.remaining_words = self.unpack.remaining_words.saturating_sub(wu);
                self.num = u32::from(self.unpack.remaining_outputs);
                self.at += max_pairs * 4 + if tail_one { 2 } else { 0 };
                if self.unpack.remaining_outputs == 0 {
                    self.finish_command();
                }
                return true;
            }
            _ => return false,
        };

        let n = (avail_words / words_per_vec).min(budget / words_per_vec).min(max_outputs);
        if n == 0 {
            return false;
        }
        for _ in 0..n {
            let val = match fmt {
                UnpackFormat::V4_32 => [
                    pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    ),
                    pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    ),
                    pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    ),
                    pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    ),
                ],
                UnpackFormat::V3_32 => [
                    pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    ),
                    pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    ),
                    pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    ),
                    0,
                ],
                UnpackFormat::V2_32 => {
                    let x = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let y = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    [x, y, x, y]
                }
                UnpackFormat::S32 => {
                    let x = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    [x; 4]
                }
                UnpackFormat::V4_16 => {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let w1 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    [
                        ext16(w0 as u16),
                        ext16((w0 >> 16) as u16),
                        ext16(w1 as u16),
                        ext16((w1 >> 16) as u16),
                    ]
                }
                UnpackFormat::V2_16 => {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    let (x, y) = (ext16(w0 as u16), ext16((w0 >> 16) as u16));
                    [x, y, x, y]
                }
                UnpackFormat::V4_8 => {
                    let w0 = pop_word_local(
                        fifo,
                        &mut cur_qw,
                        &mut cur_qw_rem,
                        &mut fifo_head,
                        &mut fifo_len,
                    );
                    [
                        ext8(w0 as u8),
                        ext8((w0 >> 8) as u8),
                        ext8((w0 >> 16) as u8),
                        ext8((w0 >> 24) as u8),
                    ]
                }
                _ => unreachable!(),
            };
            emit_slow(val, &mut addr, &mut cyc, &mut row);
        }
        self.cur_qw = cur_qw;
        self.cur_qw_rem = cur_qw_rem;
        self.fifo_head = fifo_head;
        self.fifo_len = fifo_len;
        self.row = row;
        self.unpack.addr_qwords = addr;
        self.unpack.cycle_idx = cyc;
        self.unpack.remaining_outputs -= n as u16;
        self.unpack.remaining_words =
            self.unpack.remaining_words.saturating_sub((n * words_per_vec) as u16);
        self.num = u32::from(self.unpack.remaining_outputs);
        self.at += n * words_per_vec;
        if self.unpack.remaining_outputs == 0 {
            self.finish_command();
        }
        true
    }
}

#[inline]
fn write_vu_data_masked(
    vu_data: &mut [u8],
    vu_qw_len: usize,
    vu_qw_mask: usize,
    vu_pow2: bool,
    qword_addr: u16,
    value: [u32; 4],
    lane_mask: u8,
) {
    let idx = if vu_pow2 {
        usize::from(qword_addr) & vu_qw_mask
    } else {
        usize::from(qword_addr) % vu_qw_len
    };
    let off = idx * 16;
    if lane_mask == 0x0F {
        vu_data[off..off + 4].copy_from_slice(&value[0].to_le_bytes());
        vu_data[off + 4..off + 8].copy_from_slice(&value[1].to_le_bytes());
        vu_data[off + 8..off + 12].copy_from_slice(&value[2].to_le_bytes());
        vu_data[off + 12..off + 16].copy_from_slice(&value[3].to_le_bytes());
    } else {
        for (lane, &w) in value.iter().enumerate() {
            if ((lane_mask >> lane) & 1) != 0 {
                let loff = off + lane * 4;
                vu_data[loff..loff + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
    }
}

impl Timed for Vif {
    #[inline]
    fn next_event(&self) -> Cycle {
        if self.can_step() {
            if !self.pending_irq_bit && (self.stat & stat::INT) == 0 {
                self.at.saturating_add(4096)
            } else {
                let burst = (u64::from(self.fifo_len) * 4).clamp(1, 512);
                self.at.saturating_add(burst)
            }
        } else {
            NEVER
        }
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
            self.at = to;
            self.refresh_stat_flags();
            return;
        }
        while self.at < to {
            if self.is_reverse_fdr() || (self.stat & stat::STALL_MASK) != 0 {
                self.at = to;
                break;
            }
            // Fast bulk path 3: consume consecutive non-IRQ zero-action VIF
            // commands (`NOP`, `STCYCL`, `OFFSET`, `BASE`, `ITOP`, `STMOD`,
            // `STMASK`, `STROW`, `STCOL`, and `UNPACK` headers) inline without
            // bouncing through `step_one_cycle`.
            if self.phase == CmdPhase::Idle
                && !self.stall_next_on_int
                && !self.stop_after_cmd
                && self.has_word()
            {
                let is_vif1 = self.unit == VifUnit::Vif1;
                let mut progressed = false;
                while self.at < to {
                    self.ensure_cur_qw();
                    if self.cur_qw_rem == 0 {
                        break;
                    }
                    let word = self.cur_qw[usize::from(4 - self.cur_qw_rem)];
                    let cmd_byte = (word >> 24) as u8;
                    if (cmd_byte & 0x80) != 0 {
                        break;
                    }
                    let imm = (word & 0xFFFF) as u16;
                    match cmd_byte {
                        0x00 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.at += 1;
                            progressed = true;
                        }
                        0x01 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.cycle = u32::from(imm);
                            self.at += 1;
                            progressed = true;
                        }
                        0x02 if is_vif1 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.ofst = u32::from(imm & 0x03FF);
                            self.stat &= !stat::DBF;
                            self.tops = self.base;
                            self.at += 1;
                            progressed = true;
                        }
                        0x03 if is_vif1 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.base = u32::from(imm & 0x03FF);
                            self.at += 1;
                            progressed = true;
                        }
                        0x04 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.itops = u32::from(imm & 0x03FF);
                            self.at += 1;
                            progressed = true;
                        }
                        0x05 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.mode = u32::from(imm & 0x03);
                            self.at += 1;
                            progressed = true;
                        }
                        0x20 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.phase = CmdPhase::StMask;
                            self.at += 1;
                            progressed = true;
                            if self.at < to
                                && let Some(mw) = self.pop_word()
                            {
                                self.mask = mw;
                                self.phase = CmdPhase::Idle;
                                self.at += 1;
                                continue;
                            }
                            break;
                        }
                        0x30 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.sub_index = 0;
                            self.phase = CmdPhase::StRow;
                            self.at += 1;
                            progressed = true;
                            while self.at < to && self.sub_index < 4 {
                                let Some(rw) = self.pop_word() else {
                                    break;
                                };
                                self.row[usize::from(self.sub_index)] = rw;
                                self.sub_index += 1;
                                self.at += 1;
                            }
                            if self.sub_index >= 4 {
                                self.sub_index = 0;
                                self.phase = CmdPhase::Idle;
                                continue;
                            }
                            break;
                        }
                        0x31 => {
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            self.sub_index = 0;
                            self.phase = CmdPhase::StCol;
                            self.at += 1;
                            progressed = true;
                            while self.at < to && self.sub_index < 4 {
                                let Some(cw) = self.pop_word() else {
                                    break;
                                };
                                self.col[usize::from(self.sub_index)] = cw;
                                self.sub_index += 1;
                                self.at += 1;
                            }
                            if self.sub_index >= 4 {
                                self.sub_index = 0;
                                self.phase = CmdPhase::Idle;
                                continue;
                            }
                            break;
                        }
                        0x60..=0x7F => {
                            let Some(fmt) = UnpackFormat::from_low_nibble(cmd_byte) else {
                                break;
                            };
                            self.cur_qw_rem -= 1;
                            self.code = word;
                            self.pending_irq_bit = false;
                            let num = (word >> 16) & 0xFF;
                            let masked = (cmd_byte & 0x10) != 0;
                            let unsigned = (imm & 0x4000) != 0;
                            let mut addr = imm & 0x03FF;
                            if is_vif1 && (imm & 0x8000) != 0 {
                                addr = (addr + (self.tops as u16)) & 0x03FF;
                            }
                            let cl = (self.cycle & 0xFF) as u8;
                            let wl = ((self.cycle >> 8) & 0xFF) as u8;
                            let count = if num == 0 { 256u16 } else { num as u16 };
                            self.num = u32::from(count);
                            self.unpack =
                                UnpackState::start(fmt, masked, unsigned, addr, count, cl, wl);
                            self.phase = CmdPhase::Unpack;
                            self.at += 1;
                            progressed = true;
                            break;
                        }
                        _ => break,
                    }
                }
                if progressed {
                    continue;
                }
            }

            // Fast bulk path 3b: finish multi-word STROW/STCOL payloads inline.
            if matches!(self.phase, CmdPhase::StRow | CmdPhase::StCol) && self.has_word() {
                let is_row = self.phase == CmdPhase::StRow;
                while self.at < to && self.sub_index < 4 {
                    let Some(w) = self.pop_word() else {
                        break;
                    };
                    if is_row {
                        self.row[usize::from(self.sub_index & 3)] = w;
                    } else {
                        self.col[usize::from(self.sub_index & 3)] = w;
                    }
                    self.sub_index += 1;
                    self.at += 1;
                }
                if self.sub_index >= 4 {
                    self.sub_index = 0;
                    self.finish_command();
                }
                continue;
            }

            if !self.can_step() {
                self.at = to;
                break;
            }
            self.step_one_cycle();
        }
        self.refresh_stat_flags();
    }
}

impl DmaPeer for Vif {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.catch_up(now);
        if self.unit == VifUnit::Vif1 && (self.stat & stat::FDR) != 0 {
            self.fifo_len > 0
        } else {
            self.fifo_free_qwords() > 0
        }
    }

    fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], now: Cycle) -> usize {
        self.catch_up(now);
        let mut moved = 0usize;
        match dir {
            Direction::ToPeer => {
                for &qw in data.iter() {
                    if !self.push_fifo_qword(qw) {
                        break;
                    }
                    moved += 1;
                }
            }
            Direction::FromPeer => {
                if self.unit == VifUnit::Vif1 && (self.stat & stat::FDR) != 0 {
                    for dst in data.iter_mut() {
                        let Some(words) = self.pop_qword() else {
                            break;
                        };
                        *dst = words_to_qword(words);
                        moved += 1;
                    }
                }
            }
        }
        self.refresh_stat_flags();
        moved
    }

    fn transfer_tag_upper(&mut self, upper: u64, now: Cycle) -> bool {
        self.catch_up(now);
        if self.unit == VifUnit::Vif1 && (self.stat & stat::FDR) != 0 {
            return false;
        }
        if matches!(self.phase, CmdPhase::Direct | CmdPhase::DirectHl) {
            if self.fifo_len > 0 {
                return false;
            }
            // Split-tag DIRECT/DIRECTHL with an empty FIFO: hardware behavior is
            // not known from ps2tek (1c91660). Never inject zero-word padding
            // into the 128-bit PATH2 stream, and accept the tag so DMAC can
            // supply the remaining DIRECT quadwords without deadlocking.
            self.refresh_stat_flags();
            return true;
        }
        if self.fifo_len > 0 || self.cur_qw_rem > 2 {
            // Backpressure DMAC until queued FIFO/decoder words drain to at most
            // two unread words in `cur_qw`, avoiding any `[0, 0]` padding.
            return false;
        }
        let w2 = upper as u32;
        let w3 = (upper >> 32) as u32;
        if self.cur_qw_rem == 0 {
            // Feed the two upper tag words directly without padding NOPs.
            self.cur_qw = [0, 0, w2, w3];
            self.cur_qw_rem = 2;
            self.refresh_stat_flags();
            return true;
        }
        // On VIF1, do not pack `[w2, w3]` behind an unread `DIRECT`/`DIRECTHL`
        // command in `cur_qw`, because decoding it calls `align_fifo_to_qword()`
        // and would discard trailing words from `cur_qw`.
        if self.unit == VifUnit::Vif1 && self.cur_qw_has_pending_direct_cmd() {
            return false;
        }
        // Pack the 1 or 2 unread words at the tail of `cur_qw` ahead of `[w2, w3]`
        // with zero padding (`pop_word` reads `cur_qw[4 - cur_qw_rem]`).
        match self.cur_qw_rem {
            1 => {
                self.cur_qw = [0, self.cur_qw[3], w2, w3];
                self.cur_qw_rem = 3;
            }
            2 => {
                self.cur_qw = [self.cur_qw[2], self.cur_qw[3], w2, w3];
                self.cur_qw_rem = 4;
            }
            _ => return false,
        }
        self.refresh_stat_flags();
        true
    }

    fn end(&mut self, now: Cycle) {
        self.catch_up(now);
    }
}

impl Device for Vif {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        let shift = (offset & 3) * 8;
        ((self.read_reg(offset & !3) >> shift) as u8, 0)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        let shift = (offset & 2) * 8;
        ((self.read_reg(offset & !3) >> shift) as u16, 0)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        (self.read_reg(offset), 0)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.catch_up(now);
        (u64::from(self.read_reg(offset)), 0)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.catch_up(now);
        (u128::from(self.read_reg(offset)), 0)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg(offset & !3, u32::from(value));
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg(offset & !3, u32::from(value));
        0
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg(offset, value);
        0
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg(offset, value as u32);
        0
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg(offset, value as u32);
        0
    }
}

/// Bus [`Device`] adapter for direct EE CPU accesses to a VIF's FIFO
/// (`IoBlock::Vif0Fifo` at `10004000h`, `IoBlock::Vif1Fifo` at `10005000h`).
pub struct VifFifoDevice<'a> {
    vif: &'a mut Vif,
}

impl Device for VifFifoDevice<'_> {
    fn read8(&mut self, _offset: u32, now: Cycle) -> (u8, Cost) {
        self.vif.catch_up(now);
        (0, 0)
    }

    fn read16(&mut self, _offset: u32, now: Cycle) -> (u16, Cost) {
        self.vif.catch_up(now);
        (0, 0)
    }

    fn read32(&mut self, _offset: u32, now: Cycle) -> (u32, Cost) {
        self.vif.catch_up(now);
        (0, 0)
    }

    fn read64(&mut self, _offset: u32, now: Cycle) -> (u64, Cost) {
        self.vif.catch_up(now);
        (0, 0)
    }

    fn read128(&mut self, _offset: u32, now: Cycle) -> (u128, Cost) {
        self.vif.catch_up(now);
        if self.vif.unit == VifUnit::Vif1 && (self.vif.stat & stat::FDR) != 0 {
            let qw = self.vif.pop_qword().map_or(0, words_to_qword);
            self.vif.refresh_stat_flags();
            (qw, 0)
        } else {
            (0, 0)
        }
    }

    fn write8(&mut self, _offset: u32, _value: u8, now: Cycle) -> Cost {
        self.vif.catch_up(now);
        0
    }

    fn write16(&mut self, _offset: u32, _value: u16, now: Cycle) -> Cost {
        self.vif.catch_up(now);
        0
    }

    fn write32(&mut self, _offset: u32, value: u32, now: Cycle) -> Cost {
        self.vif.catch_up(now);
        let _ = self.vif.push_fifo_qword(u128::from(value));
        self.vif.refresh_stat_flags();
        0
    }

    fn write64(&mut self, _offset: u32, value: u64, now: Cycle) -> Cost {
        self.vif.catch_up(now);
        let _ = self.vif.push_fifo_qword(u128::from(value));
        self.vif.refresh_stat_flags();
        0
    }

    fn write128(&mut self, _offset: u32, value: u128, now: Cycle) -> Cost {
        self.vif.catch_up(now);
        let _ = self.vif.push_fifo_qword(value);
        self.vif.refresh_stat_flags();
        0
    }
}

/// Both VIFs, saved in one section (`VIF `).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vifs {
    /// VIF0.
    pub vif0: Vif,
    /// VIF1.
    pub vif1: Vif,
}

state_struct!(Vifs { vif0, vif1 });

impl Vifs {
    /// Creates both VIFs with their documented unit identities and FIFO sizes.
    #[must_use]
    pub fn new() -> Self {
        Self { vif0: Vif::new(VifUnit::Vif0), vif1: Vif::new(VifUnit::Vif1) }
    }

    /// Saves or loads the VIFs' section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        if !io.loading() {
            self.vif0.refresh_stat_flags();
            self.vif1.refresh_stat_flags();
        }
        io.section(SECTION, VERSION, |io, _version| io.io(self));
        if io.loading() {
            self.vif0.normalize_after_load();
            self.vif1.normalize_after_load();
        }
    }
}

fn qword_to_words(qw: Qword) -> [u32; 4] {
    [qw as u32, (qw >> 32) as u32, (qw >> 64) as u32, (qw >> 96) as u32]
}

fn words_to_qword(words: [u32; 4]) -> Qword {
    u128::from(words[0])
        | (u128::from(words[1]) << 32)
        | (u128::from(words[2]) << 64)
        | (u128::from(words[3]) << 96)
}
