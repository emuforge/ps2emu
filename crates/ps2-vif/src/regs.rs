//! VIF0 and VIF1 I/O register offsets and bitfield constants.
//!
//! Source: ps2tek (`1c91660`), "VIF I/O Registers" (VIF0 from `10003800h`,
//! VIF1 from `10003C00h`). Offsets are relative to each VIF's register block
//! ([`ps2_types::map::IoBlock::Vif0`], `Vif1`).

/// `VIFn_STAT` (`+000h`, read-only).
pub const REG_STAT: u32 = 0x000;
/// `VIFn_FBRST` (`+010h`, write-only).
pub const REG_FBRST: u32 = 0x010;
/// `VIFn_ERR` (`+020h`, read/write).
pub const REG_ERR: u32 = 0x020;
/// `VIFn_MARK` (`+030h`, read/write; writing clears `STAT.MRK`).
pub const REG_MARK: u32 = 0x030;
/// `VIFn_CYCLE` (`+040h`, read-only).
pub const REG_CYCLE: u32 = 0x040;
/// `VIFn_MODE` (`+050h`, read-only).
pub const REG_MODE: u32 = 0x050;
/// `VIFn_NUM` (`+060h`, read-only).
pub const REG_NUM: u32 = 0x060;
/// `VIFn_MASK` (`+070h`, read-only).
pub const REG_MASK: u32 = 0x070;
/// `VIFn_CODE` (`+080h`, read-only).
pub const REG_CODE: u32 = 0x080;
/// `VIFn_ITOPS` (`+090h`, read-only).
pub const REG_ITOPS: u32 = 0x090;
/// `VIF1_BASE` (`+0A0h`, read-only, VIF1 only).
pub const REG_BASE: u32 = 0x0A0;
/// `VIF1_OFST` (`+0B0h`, read-only, VIF1 only).
pub const REG_OFST: u32 = 0x0B0;
/// `VIF1_TOPS` (`+0C0h`, read-only, VIF1 only).
pub const REG_TOPS: u32 = 0x0C0;
/// `VIFn_ITOP` (`+0D0h`, read-only).
pub const REG_ITOP: u32 = 0x0D0;
/// `VIF1_TOP` (`+0E0h`, read-only, VIF1 only).
pub const REG_TOP: u32 = 0x0E0;
/// `VIFn_R0` (`+100h`, read-only; `R0..R3` at `+100h..+130h` in steps of `10h`).
pub const REG_R0: u32 = 0x100;
/// `VIFn_R1` (`+110h`).
pub const REG_R1: u32 = 0x110;
/// `VIFn_R2` (`+120h`).
pub const REG_R2: u32 = 0x120;
/// `VIFn_R3` (`+130h`).
pub const REG_R3: u32 = 0x130;
/// `VIFn_C0` (`+140h`, read-only; `C0..C3` at `+140h..+170h` in steps of `10h`).
pub const REG_C0: u32 = 0x140;
/// `VIFn_C1` (`+150h`).
pub const REG_C1: u32 = 0x150;
/// `VIFn_C2` (`+160h`).
pub const REG_C2: u32 = 0x160;
/// `VIFn_C3` (`+170h`).
pub const REG_C3: u32 = 0x170;

/// `VIFn_STAT` bit masks (ps2tek, "VIF I/O Registers").
pub mod stat {
    /// `VPS` (bits 0..1): VIF command status mask.
    pub const VPS_MASK: u32 = 0x3;
    /// `VPS = 0`: Idle.
    pub const VPS_IDLE: u32 = 0;
    /// `VPS = 1`: Waiting for data following command.
    pub const VPS_WAIT_DATA: u32 = 1;
    /// `VPS = 2`: Decoding command.
    pub const VPS_DECODING: u32 = 2;
    /// `VPS = 3`: Decompressing/transferring data.
    pub const VPS_TRANSFERRING: u32 = 3;
    /// `VEW` (bit 2): VU is executing a microprogram.
    pub const VEW: u32 = 1 << 2;
    /// `VGW` (bit 3): Stalled waiting for GIF (VIF1 only).
    pub const VGW: u32 = 1 << 3;
    /// `MRK` (bit 6): `MARK` detected.
    pub const MRK: u32 = 1 << 6;
    /// `DBF` (bit 7): Double buffer flag (VIF1 only; `0 => TOPS = BASE`,
    /// `1 => TOPS = BASE + OFST`).
    pub const DBF: u32 = 1 << 7;
    /// `VSS` (bit 8): Stalled after `STOP` was sent to `FBRST`.
    pub const VSS: u32 = 1 << 8;
    /// `VFS` (bit 9): Stalled after force break (`FBK`) was sent to `FBRST`.
    pub const VFS: u32 = 1 << 9;
    /// `VIS` (bit 10): Stalled on interrupt bit.
    pub const VIS: u32 = 1 << 10;
    /// `INT` (bit 11): Interrupt bit detected.
    pub const INT: u32 = 1 << 11;
    /// `ER0` (bit 12): DMAtag mismatch error.
    pub const ER0: u32 = 1 << 12;
    /// `ER1` (bit 13): Invalid VIF command was sent.
    pub const ER1: u32 = 1 << 13;
    /// `FDR` (bit 23): FIFO direction (VIF1 only; `0 = Memory -> VIF`, `1 = VIF -> Memory`).
    pub const FDR: u32 = 1 << 23;
    /// `FQC` shift (bits 24..28): quadwords currently in FIFO.
    pub const FQC_SHIFT: u32 = 24;
    /// `FQC` mask (bits 24..28).
    pub const FQC_MASK: u32 = 0x1F << FQC_SHIFT;
    /// Bits cleared by writing `FBRST.STC` (ps2tek: "Clears VSS, VFS, VIS, INT, ER0, and ER1").
    pub const STC_CLEAR_MASK: u32 = VSS | VFS | VIS | INT | ER0 | ER1;
    /// Any stall condition that halts VIF command execution.
    pub const STALL_MASK: u32 = VSS | VFS | VIS | ER0 | ER1;
}

/// `VIFn_FBRST` write-only control bits (ps2tek, "VIF I/O Registers").
pub mod fbrst {
    /// Bit 0 (`RST`): Reset VIF including contents of FIFO.
    pub const RST: u32 = 1 << 0;
    /// Bit 1 (`FBK`): Force break the VIF, causing an immediate stall (`VFS`).
    pub const FBK: u32 = 1 << 1;
    /// Bit 2 (`STP`): Stop the VIF, stalling after the current command (`VSS`).
    pub const STP: u32 = 1 << 2;
    /// Bit 3 (`STC`): Stall cancel (`VSS`, `VFS`, `VIS`, `INT`, `ER0`, `ER1`).
    pub const STC: u32 = 1 << 3;
}

/// `VIFn_ERR` bit masks (ps2tek, "VIF I/O Registers").
pub mod err {
    /// Bit 0 (`MII`): Disable interrupt-bit stalls and interrupts if set.
    pub const MII: u32 = 1 << 0;
    /// Bit 1 (`ME0`): Disable DMAtag mismatch error and stall if set.
    pub const ME0: u32 = 1 << 1;
    /// Bit 2 (`ME1`): Disable invalid command error and stall if set.
    pub const ME1: u32 = 1 << 2;
}
