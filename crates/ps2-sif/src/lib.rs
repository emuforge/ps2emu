//! The SIF, between the Emotion Engine and the I/O processor: its FIFOs, which
//! the two DMA controllers fill and empty, and the mailbox registers that both
//! sides read.
//!
//! On the EE's side SIF0, SIF1 and SIF2 are DMA channels 5, 6 and 7; on the I/O
//! processor's they are 9, 10 and 2 (ps2tek, "SIF DMA"). The SIF is a
//! [`ps2_types::dma::DmaPeer`] to the first ([`EeDmaPort`]) and an
//! [`ps2_types::dma::IopDmaPeer`] to the second ([`IopDmaPort`]), so neither
//! DMA controller reaches into the other. Its registers are a
//! [`ps2_types::bus::Device`] on both buses ([`EeDevice`], [`IopDevice`]), at
//! the same offsets ([`Register`]). Time is the EE's on both sides.
//!
//! Not known: how much each FIFO holds ([`FIFO_WORDS`] is a guess; ps2tek does
//! not state the depth), which condition raises `INTC_STAT`'s `SBUS` and
//! `SFIFO` bits on the EE, `SIF_CTRL`'s undocumented bits, and `SIF_BD6`;
//! `docs/hw/sif.md` says what would settle each.
#![forbid(unsafe_code)]

pub mod fifo;

pub use fifo::{FIFO_WORDS, Fifo};

use forge_state::{StateIo, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::dma::{Direction, DmaPeer, EeChannel, IopChannel, IopDmaPeer, Qword};
use ps2_types::sched::{NEVER, Timed};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"SIF ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The SIF's registers as the EE sees them (ps2tek, "SIF Registers").
pub const EE_BASE: u32 = 0x1000_F200;
/// The SIF's registers as the I/O processor sees them (ps2tek, "SIF Registers").
pub const IOP_BASE: u32 = 0x1D00_0000;

/// Extra EE cycles charged for a SIF register access.
///
/// Not known: ps2tek gives no access timing for SIF registers. A hardware
/// timing test reading and writing SIF registers from each CPU would settle it.
pub const REG_ACCESS_COST: Cost = 0;

/// `SIF_CTRL` bit 1 ("Always 1?" in ps2tek, "SIF Registers").
///
/// Uncertain: ps2tek marks this bit with `?`. A hardware test reading
/// `SIF_CTRL` from both CPUs would settle it.
pub const CTRL_BIT1: u32 = 1 << 1;

/// `SIF_CTRL` bit 8 ("Always 1 for EE, 0 for IOP?" in ps2tek, "SIF Registers").
///
/// Uncertain: ps2tek marks this bit with `?`. A hardware test reading
/// `SIF_CTRL` from both CPUs would settle it.
pub const CTRL_EE_VIEW: u32 = 1 << 8;

/// `SIF_CTRL` bit 19 (ps2tek, "BIOS PlayStation Compatibility": "probably to
/// assert the reset line on the IOP, switching it to PSX mode").
///
/// Uncertain: ps2tek says "probably". A hardware test toggling bit 19 would
/// settle its exact effect.
pub const CTRL_IOP_RESET: u32 = 1 << 19;

/// `SIF_CTRL` bits 28..=31 ("Always 0xF?" in ps2tek, "SIF Registers").
///
/// Uncertain: ps2tek marks these bits with `?`. A hardware test reading
/// `SIF_CTRL` from both CPUs would settle it.
pub const CTRL_TOP_NIBBLE: u32 = 0xF000_0000;

/// One of the SIF's three DMA ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Port {
    /// From the I/O processor to the EE.
    Sif0,
    /// From the EE to the I/O processor.
    Sif1,
    /// Either way: PlayStation mode and debugging.
    Sif2,
}

impl Port {
    /// The EE's DMA channel at this port (ps2tek, "I/O Maps").
    #[must_use]
    pub const fn ee_channel(self) -> EeChannel {
        match self {
            Self::Sif0 => EeChannel::Sif0,
            Self::Sif1 => EeChannel::Sif1,
            Self::Sif2 => EeChannel::Sif2,
        }
    }

    /// The I/O processor's DMA channel at this port (ps2tek, "I/O Maps").
    #[must_use]
    pub const fn iop_channel(self) -> IopChannel {
        match self {
            Self::Sif0 => IopChannel::Sif0,
            Self::Sif1 => IopChannel::Sif1,
            Self::Sif2 => IopChannel::Sif2,
        }
    }
}

/// A register, by its offset from either side's base (ps2tek, "SIF Registers").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Register {
    /// `MSCOM`: only the EE writes it.
    Mscom = 0x00,
    /// `SMCOM`: only the I/O processor writes it.
    Smcom = 0x10,
    /// `MSFLG`: EE sets flag bits; the I/O processor writes 1s to clear them.
    Msflg = 0x20,
    /// `SMFLG`: I/O processor sets flag bits; the EE writes 1s to clear them.
    Smflg = 0x30,
    /// `CTRL`: control and status bits.
    Ctrl = 0x40,
    /// `BD6`: nothing is known of it.
    Bd6 = 0x60,
}

impl Register {
    /// Decodes a 32-bit aligned offset from either bus base into a register.
    #[must_use]
    pub const fn from_offset(offset: u32) -> Option<Self> {
        match offset {
            0x00 => Some(Self::Mscom),
            0x10 => Some(Self::Smcom),
            0x20 => Some(Self::Msflg),
            0x30 => Some(Self::Smflg),
            0x40 => Some(Self::Ctrl),
            0x60 => Some(Self::Bd6),
            _ => None,
        }
    }
}

/// Which processor bus is accessing the SIF registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BusSide {
    Ee,
    Iop,
}

/// The SIF's state: its six registers and its three DMA FIFOs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs, reason = "each register field is the register of that name")]
pub struct Sif {
    /// The EE cycle the SIF has caught up to.
    pub at: u64,
    pub mscom: u32,
    pub smcom: u32,
    pub msflg: u32,
    pub smflg: u32,
    pub ctrl: u32,
    pub bd6: u32,
    /// SIF0 FIFO: I/O processor (channel 9) to EE (channel 5).
    pub sif0: Fifo,
    /// SIF1 FIFO: EE (channel 6) to I/O processor (channel 10).
    pub sif1: Fifo,
    /// SIF2 FIFO: bidirectional between EE (channel 7) and I/O processor (channel 2).
    pub sif2: Fifo,
}

state_struct!(Sif { at, mscom, smcom, msflg, smflg, ctrl, bd6, sif0, sif1, sif2 });

impl Sif {
    /// Creates a freshly reset SIF.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets all SIF registers and empties all three FIFOs.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Saves or loads the SIF's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }

    /// Returns the FIFO belonging to `port`.
    #[must_use]
    pub const fn fifo(&self, port: Port) -> &Fifo {
        match port {
            Port::Sif0 => &self.sif0,
            Port::Sif1 => &self.sif1,
            Port::Sif2 => &self.sif2,
        }
    }

    /// Returns a mutable reference to the FIFO belonging to `port`.
    pub const fn fifo_mut(&mut self, port: Port) -> &mut Fifo {
        match port {
            Port::Sif0 => &mut self.sif0,
            Port::Sif1 => &mut self.sif1,
            Port::Sif2 => &mut self.sif2,
        }
    }

    /// Whether `SIF_CTRL` bit 19 is set (ps2tek, "BIOS PlayStation
    /// Compatibility": probably asserts the IOP reset line).
    #[must_use]
    pub const fn iop_reset_asserted(&self) -> bool {
        (self.ctrl & CTRL_IOP_RESET) != 0
    }

    /// Views the SIF's registers as a [`Device`] on the Emotion Engine's bus
    /// (`1000_F200h`).
    pub fn ee_device(&mut self) -> EeDevice<'_> {
        EeDevice(self)
    }

    /// Views the SIF's registers as a [`Device`] on the I/O processor's bus
    /// (`1D00_0000h`).
    pub fn iop_device(&mut self) -> IopDevice<'_> {
        IopDevice(self)
    }

    /// Views `port` as a [`DmaPeer`] for the Emotion Engine's DMAC (channels 5,
    /// 6 and 7).
    pub fn ee_dma(&mut self, port: Port) -> EeDmaPort<'_> {
        EeDmaPort { sif: self, port }
    }

    /// Views `port` as an [`IopDmaPeer`] for the I/O processor's DMAC (channels
    /// 9, 10 and 2).
    pub fn iop_dma(&mut self, port: Port) -> IopDmaPort<'_> {
        IopDmaPort { sif: self, port }
    }

    /// Reads a 32-bit SIF register from the perspective of `side`.
    fn read_reg32(&mut self, side: BusSide, offset: u32, now: Cycle) -> u32 {
        self.catch_up(now);
        match Register::from_offset(offset) {
            Some(Register::Mscom) => self.mscom,
            Some(Register::Smcom) => self.smcom,
            Some(Register::Msflg) => self.msflg,
            Some(Register::Smflg) => self.smflg,
            Some(Register::Ctrl) => {
                let mut val = self.ctrl | CTRL_BIT1 | CTRL_TOP_NIBBLE;
                match side {
                    BusSide::Ee => val |= CTRL_EE_VIEW,
                    BusSide::Iop => val &= !CTRL_EE_VIEW,
                }
                val
            }
            Some(Register::Bd6) => self.bd6,
            None => 0,
        }
    }

    /// Writes a 32-bit SIF register from the perspective of `side`.
    ///
    /// Rules from ps2tek, "SIF Registers":
    /// - `MSCOM` is only writable by the EE.
    /// - `SMCOM` is only writable by the IOP.
    /// - `MSFLG` and `SMFLG` act as semaphores: the owning side sets bits
    ///   (`|= value`) and the opposite side writes a bitmask to clear them
    ///   (`&= !value`). Whether the owning side ORs bits or overwrites would be
    ///   confirmed by a hardware test writing two distinct bits in sequence.
    /// - `CTRL` and `BD6` store written bits; undocumented `CTRL` side effects
    ///   are not known.
    fn write_reg32(&mut self, side: BusSide, offset: u32, value: u32, now: Cycle) {
        self.catch_up(now);
        match (side, Register::from_offset(offset)) {
            (BusSide::Ee, Some(Register::Mscom)) => self.mscom = value,
            (BusSide::Iop, Some(Register::Mscom)) => {}
            (BusSide::Iop, Some(Register::Smcom)) => self.smcom = value,
            (BusSide::Ee, Some(Register::Smcom)) => {}
            (BusSide::Ee, Some(Register::Msflg)) => self.msflg |= value,
            (BusSide::Iop, Some(Register::Msflg)) => self.msflg &= !value,
            (BusSide::Iop, Some(Register::Smflg)) => self.smflg |= value,
            (BusSide::Ee, Some(Register::Smflg)) => self.smflg &= !value,
            (_, Some(Register::Ctrl)) => self.ctrl = value,
            (_, Some(Register::Bd6)) => self.bd6 = value,
            (_, None) => {}
        }
    }

    /// Applies a sub-word write (8-bit or 16-bit) to a 32-bit register.
    ///
    /// For semaphore flag registers (`MSFLG`/`SMFLG`), only the written lane is
    /// shifted into the 32-bit set/clear mask so untouched lanes are not
    /// modified. For plain value registers, read-modify-write preserves other
    /// bytes.
    fn write_subword(&mut self, side: BusSide, offset: u32, value: u32, mask: u32, now: Cycle) {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let lane_val = (value & mask) << shift;
        let lane_mask = mask << shift;
        match Register::from_offset(aligned) {
            Some(Register::Msflg | Register::Smflg) => {
                self.write_reg32(side, aligned, lane_val, now);
            }
            Some(_) => {
                let current = self.read_reg32(side, aligned, now);
                let merged = (current & !lane_mask) | lane_val;
                self.write_reg32(side, aligned, merged, now);
            }
            None => self.catch_up(now),
        }
    }
}

impl Timed for Sif {
    fn next_event(&self) -> Cycle {
        // The SIF has no autonomous clock; state changes only on bus or DMA
        // accesses.
        NEVER
    }

    fn catch_up(&mut self, to: Cycle) {
        if to > self.at {
            self.at = to;
        }
    }
}

/// The Emotion Engine's register view of [`Sif`] (at `1000_F200h`).
pub struct EeDevice<'a>(
    /// The underlying SIF.
    pub &'a mut Sif,
);

impl Device for EeDevice<'_> {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        let word = self.0.read_reg32(BusSide::Ee, offset & !3, now);
        (((word >> ((offset & 3) * 8)) & 0xFF) as u8, REG_ACCESS_COST)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        let word = self.0.read_reg32(BusSide::Ee, offset & !3, now);
        (((word >> ((offset & 2) * 8)) & 0xFFFF) as u16, REG_ACCESS_COST)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        (self.0.read_reg32(BusSide::Ee, offset, now), REG_ACCESS_COST)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        (u64::from(self.0.read_reg32(BusSide::Ee, offset, now)), REG_ACCESS_COST)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        (u128::from(self.0.read_reg32(BusSide::Ee, offset, now)), REG_ACCESS_COST)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.0.write_subword(BusSide::Ee, offset, u32::from(value), 0xFF, now);
        REG_ACCESS_COST
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.0.write_subword(BusSide::Ee, offset, u32::from(value), 0xFFFF, now);
        REG_ACCESS_COST
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.0.write_reg32(BusSide::Ee, offset, value, now);
        REG_ACCESS_COST
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.0.write_reg32(BusSide::Ee, offset, value as u32, now);
        REG_ACCESS_COST
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.0.write_reg32(BusSide::Ee, offset, value as u32, now);
        REG_ACCESS_COST
    }
}

/// The I/O processor's register view of [`Sif`] (at `1D00_0000h`).
pub struct IopDevice<'a>(
    /// The underlying SIF.
    pub &'a mut Sif,
);

impl Device for IopDevice<'_> {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        let word = self.0.read_reg32(BusSide::Iop, offset & !3, now);
        (((word >> ((offset & 3) * 8)) & 0xFF) as u8, REG_ACCESS_COST)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        let word = self.0.read_reg32(BusSide::Iop, offset & !3, now);
        (((word >> ((offset & 2) * 8)) & 0xFFFF) as u16, REG_ACCESS_COST)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        (self.0.read_reg32(BusSide::Iop, offset, now), REG_ACCESS_COST)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        (u64::from(self.0.read_reg32(BusSide::Iop, offset, now)), REG_ACCESS_COST)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        (u128::from(self.0.read_reg32(BusSide::Iop, offset, now)), REG_ACCESS_COST)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.0.write_subword(BusSide::Iop, offset, u32::from(value), 0xFF, now);
        REG_ACCESS_COST
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.0.write_subword(BusSide::Iop, offset, u32::from(value), 0xFFFF, now);
        REG_ACCESS_COST
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.0.write_reg32(BusSide::Iop, offset, value, now);
        REG_ACCESS_COST
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.0.write_reg32(BusSide::Iop, offset, value as u32, now);
        REG_ACCESS_COST
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.0.write_reg32(BusSide::Iop, offset, value as u32, now);
        REG_ACCESS_COST
    }
}

/// Emotion Engine DMA endpoint for one SIF port (`DmaPeer`, quadword units).
pub struct EeDmaPort<'a> {
    sif: &'a mut Sif,
    port: Port,
}

impl DmaPeer for EeDmaPort<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.sif.catch_up(now);
        match self.port {
            // SIF0 is IOP -> EE: EE reads whole quadwords.
            Port::Sif0 => self.sif.sif0.available_qwords() > 0,
            // SIF1 is EE -> IOP: EE writes whole quadwords.
            Port::Sif1 => self.sif.sif1.free_qwords() > 0,
            // SIF2 is bidirectional and `DmaPeer::dreq` carries no direction;
            // advertise ready whenever either a read or write quadword fits,
            // and let `transfer_qwords` apply exact backpressure.
            Port::Sif2 => self.sif.sif2.available_qwords() > 0 || self.sif.sif2.free_qwords() > 0,
        }
    }

    fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], now: Cycle) -> usize {
        self.sif.catch_up(now);
        match (self.port, dir) {
            (Port::Sif0, Direction::FromPeer) => self.sif.sif0.pop_qwords(data),
            (Port::Sif0, Direction::ToPeer) => 0,
            (Port::Sif1, Direction::ToPeer) => self.sif.sif1.push_qwords(data),
            (Port::Sif1, Direction::FromPeer) => 0,
            (Port::Sif2, Direction::ToPeer) => self.sif.sif2.push_qwords(data),
            (Port::Sif2, Direction::FromPeer) => self.sif.sif2.pop_qwords(data),
        }
    }

    fn end(&mut self, now: Cycle) {
        self.sif.catch_up(now);
    }
}

impl Sif {
    /// Non-mutating EE-side DMA readiness snapshot for `port`.
    #[inline]
    #[must_use]
    pub fn ee_dreq_ready(&self, port: Port) -> bool {
        match port {
            Port::Sif0 => self.sif0.available_qwords() > 0,
            Port::Sif1 => self.sif1.free_qwords() > 0,
            Port::Sif2 => self.sif2.available_qwords() > 0 || self.sif2.free_qwords() > 0,
        }
    }

    /// Non-mutating IOP-side DMA readiness snapshot for `port`.
    #[inline]
    #[must_use]
    pub fn iop_dreq_ready(&self, port: Port) -> bool {
        match port {
            Port::Sif0 => self.sif0.free_words() > 0,
            Port::Sif1 => !self.sif1.is_empty(),
            Port::Sif2 => !self.sif2.is_empty() || self.sif2.free_words() > 0,
        }
    }
}

/// I/O processor DMA endpoint for one SIF port (`IopDmaPeer`, 32-bit word units).
pub struct IopDmaPort<'a> {
    sif: &'a mut Sif,
    port: Port,
}

impl IopDmaPeer for IopDmaPort<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.sif.catch_up(now);
        match self.port {
            // SIF0 is IOP -> EE: IOP writes words when space exists.
            Port::Sif0 => self.sif.sif0.free_words() > 0,
            // SIF1 is EE -> IOP: IOP reads words when data is present.
            Port::Sif1 => !self.sif.sif1.is_empty(),
            // SIF2 is bidirectional and `IopDmaPeer::dreq` carries no direction;
            // let `transfer_words` apply exact backpressure.
            Port::Sif2 => !self.sif.sif2.is_empty() || self.sif.sif2.free_words() > 0,
        }
    }

    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize {
        self.sif.catch_up(now);
        match (self.port, dir) {
            (Port::Sif0, Direction::ToPeer) => self.sif.sif0.push_words(data),
            (Port::Sif0, Direction::FromPeer) => 0,
            (Port::Sif1, Direction::FromPeer) => self.sif.sif1.pop_words(data),
            (Port::Sif1, Direction::ToPeer) => 0,
            (Port::Sif2, Direction::ToPeer) => self.sif.sif2.push_words(data),
            (Port::Sif2, Direction::FromPeer) => self.sif.sif2.pop_words(data),
        }
    }

    fn end(&mut self, now: Cycle) {
        self.sif.catch_up(now);
    }
}

#[cfg(test)]
mod tests {
    use ps2_types::sched::lazy_matches_stepped;

    use super::*;

    #[test]
    fn the_saved_layout_of_the_sif_is_pinned() {
        let mut io = StateIo::probe();
        Sif::default().state_section(&mut io);
        let words = 6 + 3 * (FIFO_WORDS + 2);
        assert_eq!(io.shape(), format!("SIF v1{{8,{}}}", "4,".repeat(words)));
    }

    #[test]
    fn the_sif_ports_meet_the_documented_channels() {
        assert_eq!(Port::Sif0.ee_channel() as u8, 5);
        assert_eq!(Port::Sif1.ee_channel() as u8, 6);
        assert_eq!(Port::Sif2.ee_channel() as u8, 7);
        assert_eq!(Port::Sif0.iop_channel() as u8, 9);
        assert_eq!(Port::Sif1.iop_channel() as u8, 10);
        assert_eq!(Port::Sif2.iop_channel() as u8, 2);
    }

    #[test]
    fn sif_caught_up_lazily_matches_step_by_step() {
        let sif = Sif::new();
        assert!(lazy_matches_stepped(&sif, 0, 500));
    }

    #[test]
    fn mailbox_and_flag_registers_enforce_per_bus_write_rules() {
        let mut sif = Sif::new();

        // MSCOM: only EE can write.
        sif.ee_device().write32(Register::Mscom as u32, 0x0012_3400, 10);
        sif.iop_device().write32(Register::Mscom as u32, 0xDEAD_BEEF, 20);
        assert_eq!(sif.ee_device().read32(Register::Mscom as u32, 30).0, 0x0012_3400);
        assert_eq!(sif.iop_device().read32(Register::Mscom as u32, 30).0, 0x0012_3400);

        // SMCOM: only IOP can write.
        sif.iop_device().write32(Register::Smcom as u32, 0x0008_4000, 40);
        sif.ee_device().write32(Register::Smcom as u32, 0xBAD0_0000, 50);
        assert_eq!(sif.ee_device().read32(Register::Smcom as u32, 60).0, 0x0008_4000);
        assert_eq!(sif.iop_device().read32(Register::Smcom as u32, 60).0, 0x0008_4000);

        // MSFLG: EE sets bits, IOP clears bits with a mask.
        sif.ee_device().write32(Register::Msflg as u32, 0x0001_0000, 70);
        sif.ee_device().write32(Register::Msflg as u32, 0x0002_0000, 80);
        assert_eq!(sif.iop_device().read32(Register::Msflg as u32, 90).0, 0x0003_0000);
        sif.iop_device().write32(Register::Msflg as u32, 0x0001_0000, 100);
        assert_eq!(sif.ee_device().read32(Register::Msflg as u32, 110).0, 0x0002_0000);

        // SMFLG: IOP sets bits, EE clears bits with a mask.
        sif.iop_device().write32(Register::Smflg as u32, 0x0004_0000, 120);
        sif.iop_device().write32(Register::Smflg as u32, 0x0001_0000, 130);
        assert_eq!(sif.ee_device().read32(Register::Smflg as u32, 140).0, 0x0005_0000);
        sif.ee_device().write32(Register::Smflg as u32, 0x0004_0000, 150);
        assert_eq!(sif.iop_device().read32(Register::Smflg as u32, 160).0, 0x0001_0000);

        // BD6: read/write from both sides.
        sif.ee_device().write32(Register::Bd6 as u32, 0x1357_2468, 170);
        assert_eq!(sif.iop_device().read32(Register::Bd6 as u32, 180).0, 0x1357_2468);
        assert_eq!(sif.at, 180);
    }

    #[test]
    fn sif_ctrl_reflects_bus_view_and_iop_reset_bit() {
        let mut sif = Sif::new();
        assert!(!sif.iop_reset_asserted());

        let ee_ctrl = sif.ee_device().read32(Register::Ctrl as u32, 10).0;
        let iop_ctrl = sif.iop_device().read32(Register::Ctrl as u32, 10).0;
        assert_eq!(ee_ctrl & CTRL_EE_VIEW, CTRL_EE_VIEW);
        assert_eq!(iop_ctrl & CTRL_EE_VIEW, 0);
        assert_eq!(ee_ctrl & CTRL_TOP_NIBBLE, CTRL_TOP_NIBBLE);
        assert_eq!(iop_ctrl & CTRL_BIT1, CTRL_BIT1);

        sif.ee_device().write32(Register::Ctrl as u32, CTRL_IOP_RESET, 20);
        assert!(sif.iop_reset_asserted());
        sif.ee_device().write32(Register::Ctrl as u32, 0, 30);
        assert!(!sif.iop_reset_asserted());
    }

    #[test]
    fn sif0_transfers_words_from_iop_to_ee_with_backpressure() {
        let mut sif = Sif::new();
        assert!(!sif.ee_dma(Port::Sif0).dreq(0));
        assert!(sif.iop_dma(Port::Sif0).dreq(0));

        // Partial quadword (2 words): EE dreq stays false until 4 words arrive.
        let mut partial = [0x1111_2222u32, 0x3333_4444];
        assert_eq!(sif.iop_dma(Port::Sif0).transfer_words(Direction::ToPeer, &mut partial, 10), 2);
        assert!(!sif.ee_dma(Port::Sif0).dreq(10));

        // Complete the first quadword.
        let mut rest = [0x5555_6666u32, 0x7777_8888];
        assert_eq!(sif.iop_dma(Port::Sif0).transfer_words(Direction::ToPeer, &mut rest, 20), 2);
        assert!(sif.ee_dma(Port::Sif0).dreq(20));

        let mut out = [0u128; 2];
        assert_eq!(sif.ee_dma(Port::Sif0).transfer_qwords(Direction::FromPeer, &mut out, 30), 1);
        let expected: Qword = 0x1111_2222u128
            | (0x3333_4444u128 << 32)
            | (0x5555_6666u128 << 64)
            | (0x7777_8888u128 << 96);
        assert_eq!(out[0], expected);
        assert!(!sif.ee_dma(Port::Sif0).dreq(30));

        // Fill FIFO past capacity to verify backpressure.
        let mut big = [0xABCD_0001u32; FIFO_WORDS + 8];
        assert_eq!(
            sif.iop_dma(Port::Sif0).transfer_words(Direction::ToPeer, &mut big, 40),
            FIFO_WORDS
        );
        assert!(!sif.iop_dma(Port::Sif0).dreq(40));
    }

    #[test]
    fn sif1_transfers_qwords_from_ee_to_iop_with_backpressure() {
        let mut sif = Sif::new();
        assert!(sif.ee_dma(Port::Sif1).dreq(0));
        assert!(!sif.iop_dma(Port::Sif1).dreq(0));

        let capacity_qwords = FIFO_WORDS / 4;
        let mut src = vec![0u128; capacity_qwords + 2];
        for (i, slot) in src.iter_mut().enumerate() {
            let base = (i as u32) * 4;
            *slot = u128::from(base)
                | (u128::from(base + 1) << 32)
                | (u128::from(base + 2) << 64)
                | (u128::from(base + 3) << 96);
        }
        assert_eq!(
            sif.ee_dma(Port::Sif1).transfer_qwords(Direction::ToPeer, &mut src, 100),
            capacity_qwords
        );
        assert!(!sif.ee_dma(Port::Sif1).dreq(100));
        assert!(sif.iop_dma(Port::Sif1).dreq(100));

        let mut dst = vec![0u32; FIFO_WORDS];
        assert_eq!(
            sif.iop_dma(Port::Sif1).transfer_words(Direction::FromPeer, &mut dst, 120),
            FIFO_WORDS
        );
        for (i, &w) in dst.iter().enumerate() {
            assert_eq!(w, i as u32);
        }
        assert!(sif.ee_dma(Port::Sif1).dreq(120));
        assert!(!sif.iop_dma(Port::Sif1).dreq(120));
    }

    #[test]
    fn sif2_transfers_in_both_directions() {
        let mut sif = Sif::new();

        // EE -> IOP on SIF2.
        let qw: Qword = 0x0102_0304u128
            | (0x0506_0708u128 << 32)
            | (0x090A_0B0Cu128 << 64)
            | (0x0D0E_0F10u128 << 96);
        let mut tx = [qw];
        assert_eq!(sif.ee_dma(Port::Sif2).transfer_qwords(Direction::ToPeer, &mut tx, 10), 1);
        let mut rx_words = [0u32; 4];
        assert_eq!(
            sif.iop_dma(Port::Sif2).transfer_words(Direction::FromPeer, &mut rx_words, 20),
            4
        );
        assert_eq!(rx_words, [0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10]);

        // IOP -> EE on SIF2.
        let mut tx_words = [0xAAAA_0001, 0xBBBB_0002, 0xCCCC_0003, 0xDDDD_0004];
        assert_eq!(sif.iop_dma(Port::Sif2).transfer_words(Direction::ToPeer, &mut tx_words, 30), 4);
        let mut rx_qw = [0u128; 1];
        assert_eq!(sif.ee_dma(Port::Sif2).transfer_qwords(Direction::FromPeer, &mut rx_qw, 40), 1);
        assert_eq!(
            rx_qw[0],
            0xAAAA_0001u128
                | (0xBBBB_0002u128 << 32)
                | (0xCCCC_0003u128 << 64)
                | (0xDDDD_0004u128 << 96)
        );
    }

    #[test]
    fn sif_loopback_ee_to_iop_and_back_preserves_every_word() {
        let mut sif = Sif::new();
        let mut payload = [
            0x0000_0001u128
                | (0x0000_0002u128 << 32)
                | (0x0000_0003u128 << 64)
                | (0x0000_0004u128 << 96),
            0xDEAD_BEEFu128
                | (0xCAFE_BABEu128 << 32)
                | (0x1234_5678u128 << 64)
                | (0x9ABC_DEF0u128 << 96),
        ];

        // EE pushes 2 qwords into SIF1.
        assert_eq!(sif.ee_dma(Port::Sif1).transfer_qwords(Direction::ToPeer, &mut payload, 10), 2);

        // IOP drains SIF1 into a local buffer and echoes it into SIF0.
        let mut iop_buf = [0u32; 8];
        assert_eq!(
            sif.iop_dma(Port::Sif1).transfer_words(Direction::FromPeer, &mut iop_buf, 20),
            8
        );
        assert_eq!(sif.iop_dma(Port::Sif0).transfer_words(Direction::ToPeer, &mut iop_buf, 30), 8);

        // EE drains SIF0 and gets back the exact original qwords.
        let mut received = [0u128; 2];
        assert_eq!(
            sif.ee_dma(Port::Sif0).transfer_qwords(Direction::FromPeer, &mut received, 40),
            2
        );
        assert_eq!(received, payload);
    }

    #[test]
    fn sif_savestate_round_trips_and_rejects_corrupt_fifo_indices() {
        let mut original = Sif::new();
        original.ee_device().write32(Register::Mscom as u32, 0x0010_0000, 50);
        original.iop_device().write32(Register::Smcom as u32, 0x0002_0000, 60);
        original.ee_device().write32(Register::Msflg as u32, 0x0003_0000, 70);
        let mut words = [10u32, 20, 30, 40, 50];
        original.iop_dma(Port::Sif0).transfer_words(Direction::ToPeer, &mut words, 80);
        let mut popped = [0u32; 2];
        // Pop 2 words from SIF0 via raw FIFO so head != 0 in the ring buffer.
        assert_eq!(original.sif0.pop_words(&mut popped), 2);

        let mut save = StateIo::save();
        original.state_section(&mut save);
        let bytes = save.into_bytes();

        let mut restored = Sif::new();
        let mut load = StateIo::load(bytes.clone());
        restored.state_section(&mut load);
        assert!(load.failed().is_none());
        assert_eq!(restored, original);

        // Corrupt the first FIFO's length word to exceed FIFO_WORDS and verify load fails safely.
        // Header is 16 bytes (tag + version + len), then `at` (8), 6 regs (24),
        // `sif0.data` (FIFO_WORDS * 4), `sif0.head` (4), `sif0.len` (4).
        let len_offset = 16 + 8 + 24 + FIFO_WORDS * 4 + 4;
        let mut corrupt = bytes;
        let bad_len = (FIFO_WORDS as u32) + 1;
        corrupt[len_offset..len_offset + 4].copy_from_slice(&bad_len.to_le_bytes());

        let mut bad = Sif::new();
        let mut bad_load = StateIo::load(corrupt);
        bad.state_section(&mut bad_load);
        assert!(bad_load.failed().is_some());
    }
}
