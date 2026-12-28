//! The CD and DVD drive and its controller, on the I/O processor's bus.
//!
//! It sits at `0x1F40_2004` ([`BASE`], ps2tek "CDVD I/O Ports"), delivers read
//! sectors to the I/O processor's DMA channel 3 ([`IopDmaPeer`],
//! [`ps2_types::dma::IopChannel::Cdvd`]), and raises [`IopIrq::Cdvd`] on
//! command completion, data ready, or disc eject.
//!
//! Disc media are read through [`forge_disc::Disc`], using ECMA-130 (CD-ROM),
//! ECMA-119 (ISO 9660), ECMA-267 (DVD-ROM), and ECMA-167 with OSTA UDF.
//!
//! Values that ps2tek credits to other emulators are explicitly named with the
//! `EMULATOR_` prefix and marked as resting on an emulator's description rather
//! than hardware; tests or games must check them (`ATTRIBUTION.md`,
//! `docs/hw/cdvd.md`).
#![forbid(unsafe_code)]

pub mod fs;

use forge_disc::{DVD_DATA_FRAME, DVD_DATA_START_PSN, DVD_SECTOR, Disc, DiscKind, SECTOR, udf};
use forge_state::{StateIo, state_enum, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::clock::{Domain, EE_HZ};
use ps2_types::dma::{Direction, IopDmaPeer};
use ps2_types::irq::{IopIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"CDVD";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The first of the drive's registers, as the I/O processor sees them
/// (ps2tek, "CDVD I/O Ports": 1F402004h).
pub const BASE: u32 = 0x1F40_2004;

/// I/O processor clock in Hz used by ps2tek's block-timing formula
/// (ps2tek, "CDVD Reads and Seeks").
pub const IOP_CLOCK_HZ: u64 = 36_864_000;

/// CD 24x read rate in bytes per second: `24 * 153_600` (ps2tek, "CDVD Reads and Seeks").
/// Unverified against hardware; games and ps2autotests must check it.
pub const CD_READ_SPEED_BPS: u64 = 24 * 153_600;

/// DVD 4x read rate in bytes per second: `4 * 1_382_400` (ps2tek, "CDVD Reads and Seeks").
/// Unverified against hardware; games and ps2autotests must check it.
pub const DVD_READ_SPEED_BPS: u64 = 4 * 1_382_400;

/// Spin-up + seek duration when the spindle is stopped: 333 ms
/// (ps2tek, "CDVD Reads and Seeks"; source not cited in ps2tek).
pub const SPINUP_MS: u64 = 333;

/// Stop command duration: 166 ms
/// (ps2tek, "CDVD N Commands" 03h Stop; marked uncertain in ps2tek).
pub const STOP_MS: u64 = 166;

/// Fast-seek duration: ~30 ms (ps2tek, "CDVD Reads and Seeks"; source not cited).
pub const FAST_SEEK_MS: u64 = 30;

/// Full-seek duration: ~100 ms (ps2tek, "CDVD Reads and Seeks"; source not cited).
pub const FULL_SEEK_MS: u64 = 100;

/// Seek delta threshold for a CD fast seek: `< 4371` sectors
/// (ps2tek, "CDVD Reads and Seeks"; source not cited).
pub const FAST_SEEK_DELTA_CD: u32 = 4371;

/// Seek delta threshold for a DVD fast seek: `< 14764` sectors
/// (ps2tek, "CDVD Reads and Seeks"; source not cited).
pub const FAST_SEEK_DELTA_DVD: u32 = 14764;

/// Contiguous-read delta threshold for CDs: `8` sectors.
///
/// **Emulator-credited value (not hardware):** ps2tek ("CDVD Reads and Seeks")
/// states that the hardware threshold is unknown and credits `8` to another
/// emulator rather than hardware. Must be checked by tests or games.
pub const EMULATOR_CONTIGUOUS_DELTA_CD: u32 = 8;

/// Contiguous-read delta threshold for DVDs: `16` sectors.
///
/// **Emulator-credited value (not hardware):** ps2tek ("CDVD Reads and Seeks")
/// states that the hardware threshold is unknown and credits `16` to another
/// emulator rather than hardware. Must be checked by tests or games.
pub const EMULATOR_CONTIGUOUS_DELTA_DVD: u32 = 16;

/// Result bytes of SCMD `03h:00h MechaconVersion`: `0x0002_0603` little-endian.
///
/// **Emulator-credited value (not hardware):** ps2tek ("CDVD S Commands") states
/// that the bytes' meaning is unknown and credits `00020603h` to another
/// emulator rather than hardware. Must be checked by tests or games.
pub const EMULATOR_MECHACON_VERSION: [u8; 4] = [0x03, 0x06, 0x02, 0x00];

/// Result byte of SCMD `15h ForbidDVD`: `0x05`.
///
/// **Emulator-credited value (not hardware):** ps2tek ("CDVD S Commands") credits
/// returning `0x05` to another emulator rather than hardware. Must be checked by
/// tests or games.
pub const EMULATOR_FORBID_DVD_RESULT: u8 = 0x05;

/// Result byte of SCMD `40h OpenConfig`: `0x00`.
///
/// **Emulator-credited value (not hardware):** ps2tek ("CDVD S Commands") credits
/// returning `0` to another emulator rather than hardware. Must be checked by
/// tests or games.
pub const EMULATOR_OPEN_CONFIG_RESULT: u8 = 0x00;

/// Disc type codes returned by register `1F40200Fh` (ps2tek, "CDVD I/O Ports").
pub mod disc_type {
    /// No disc inserted.
    pub const NO_DISC: u8 = 0x00;
    /// Detecting disc.
    pub const DETECTING: u8 = 0x01;
    /// Detecting CD.
    pub const DETECTING_CD: u8 = 0x02;
    /// Detecting DVD.
    pub const DETECTING_DVD: u8 = 0x03;
    /// Detecting dual-layer DVD.
    pub const DETECTING_DUAL_DVD: u8 = 0x04;
    /// Unknown disc.
    pub const UNKNOWN: u8 = 0x05;
    /// PlayStation (PSX) CD.
    pub const PSX_CD: u8 = 0x10;
    /// PlayStation (PSX) CDDA.
    pub const PSX_CDDA: u8 = 0x11;
    /// PlayStation 2 CD.
    pub const PS2_CD: u8 = 0x12;
    /// PlayStation 2 CDDA.
    pub const PS2_CDDA: u8 = 0x13;
    /// PlayStation 2 DVD.
    pub const PS2_DVD: u8 = 0x14;
    /// Audio CD (CDDA).
    pub const CDDA: u8 = 0xFD;
    /// DVD-Video movie disc.
    pub const DVDV: u8 = 0xFE;
    /// Illegal disc.
    pub const ILLEGAL: u8 = 0xFF;
}

/// Bit masks for N command status register `1F402005h` (ps2tek, "CDVD I/O Ports").
pub mod n_status {
    /// Bit 0: error occurred.
    pub const ERROR: u8 = 1;
    /// Bit 2: DEV9 device connected.
    pub const DEV9_CONNECTED: u8 = 1 << 2;
    /// Bit 4: test mode.
    pub const TEST_MODE: u8 = 1 << 4;
    /// Bit 5: power off ready.
    pub const POWER_OFF_READY: u8 = 1 << 5;
    /// Bit 6: drive ready to accept a command.
    pub const READY: u8 = 1 << 6;
    /// Bit 7: busy executing an N command.
    pub const BUSY: u8 = 1 << 7;
}

/// Bit masks for CDVD `I_STAT` register `1F402008h` (ps2tek, "CDVD I/O Ports").
pub mod i_stat {
    /// Bit 0: data ready (ps2tek: raised when a read command completes).
    pub const DATA_READY: u8 = 1;
    /// Bit 1: N command complete.
    pub const CMD_COMPLETE: u8 = 1 << 1;
    /// Bit 2: power off pressed.
    pub const POWER_OFF: u8 = 1 << 2;
    /// Bit 3: disc ejected.
    pub const EJECT: u8 = 1 << 3;
    /// Bit 4: `BS_Power DET?` (ps2tek).
    pub const POWER_DET: u8 = 1 << 4;
}

/// Bit masks for drive status register `1F40200Ah` and sticky copy `1F40200Bh`
/// (ps2tek, "CDVD I/O Ports").
pub mod drive_status {
    /// Bit 0: tray is open.
    pub const TRAY_OPEN: u8 = 1;
    /// Bit 1: spindle is spinning.
    pub const SPINNING: u8 = 1 << 1;
    /// Bit 2: reading data sectors.
    pub const READING: u8 = 1 << 2;
    /// Bit 3: paused.
    pub const PAUSED: u8 = 1 << 3;
    /// Bit 4: seeking.
    pub const SEEKING: u8 = 1 << 4;
    /// Bit 5: error occurred.
    pub const ERROR: u8 = 1 << 5;
}

/// Bit masks for S command status register `1F402017h` (ps2tek, "CDVD I/O Ports").
pub mod s_status {
    /// Bit 6: `0` = result data available, `1` = no data available.
    pub const NO_DATA: u8 = 1 << 6;
    /// Bit 7: busy executing an S command.
    pub const BUSY: u8 = 1 << 7;
}

/// Register offsets from [`BASE`] (`0x1F40_2004`, ps2tek "CDVD I/O Ports").
pub mod reg {
    /// `1F402004h`: Current N command (R/W).
    pub const N_CMD: u32 = 0x00;
    /// `1F402005h`: N command status (R) / N command params FIFO (W).
    pub const N_STATUS_PARAM: u32 = 0x01;
    /// `1F402006h`: CDVD error (R).
    pub const ERROR: u32 = 0x02;
    /// `1F402007h`: BREAK (W).
    pub const BREAK: u32 = 0x03;
    /// `1F402008h`: CDVD `I_STAT` (R = status, W = write-1-to-clear).
    pub const I_STAT: u32 = 0x04;
    /// `1F40200Ah`: Drive status (R).
    pub const STATUS: u32 = 0x06;
    /// `1F40200Bh`: Sticky drive status (R).
    pub const STICKY_STATUS: u32 = 0x07;
    /// `1F40200Fh`: Disc type (R).
    pub const DISC_TYPE: u32 = 0x0B;
    /// `1F402016h`: Current S command (R/W).
    pub const S_CMD: u32 = 0x12;
    /// `1F402017h`: S command status (R) / S command params FIFO (W).
    pub const S_STATUS_PARAM: u32 = 0x13;
    /// `1F402018h`: S command result FIFO (R).
    pub const S_RESULT: u32 = 0x14;
}

/// Active phase of an asynchronous N command.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NPhase {
    /// No N command is in flight.
    #[default]
    Idle,
    /// Completing a simple command (`NOP`, `NOPsync`, `Standby`, `Pause`).
    Completing,
    /// Waiting for `Stop` spin-down delay (166 ms per ps2tek).
    Stopping,
    /// Executing a standalone `Seek` command.
    Seeking,
    /// Performing the implicit seek before reading sectors (`ReadCd` / `ReadDvd`).
    ReadSeeking,
    /// Reading the next sector into the sector buffer (`ReadCd` / `ReadDvd`).
    ReadingSector,
    /// A sector or TOC block is in `sector_buf` waiting for IOP DMA channel 3 to drain it.
    WaitingDma,
}

state_enum!(NPhase { Idle, Completing, Stopping, Seeking, ReadSeeking, ReadingSector, WaitingDma });

/// Which kind of block transfer is currently feeding `sector_buf`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadKind {
    /// No active transfer.
    #[default]
    None,
    /// CD read (`06h ReadCd`), block size 2048, 2328, or 2340 bytes.
    Cd,
    /// DVD read (`08h ReadDvd`), block size 2064 bytes.
    Dvd,
    /// Table of Contents transfer (`09h GetToc`), block size 2064 bytes.
    Toc,
}

state_enum!(ReadKind { None, Cd, Dvd, Toc });

/// Converts a duration in milliseconds to EE cycles (`EE_HZ` = 294,912,000 Hz).
#[must_use]
pub const fn ms_to_ee_cycles(ms: u64) -> u64 {
    (ms * EE_HZ) / 1000
}

/// Computes `block_timing` in EE cycles for one sector of `block_size` bytes.
///
/// Formula (ps2tek, "CDVD Reads and Seeks"):
/// `iop_cycles = (IOP_CLOCK * block_size) / read_speed`, converted to EE cycles via
/// [`Domain::IOP`] (`8` EE cycles per IOP cycle).
#[must_use]
pub const fn block_timing_ee(block_size: u32, is_dvd: bool) -> u64 {
    let speed = if is_dvd { DVD_READ_SPEED_BPS } else { CD_READ_SPEED_BPS };
    let iop_cycles = (IOP_CLOCK_HZ * block_size as u64) / speed;
    let ee = iop_cycles * Domain::IOP.ee;
    if ee == 0 { Domain::IOP.ee } else { ee }
}

/// Computes seek time in EE cycles from `from` to `to` (ps2tek, "CDVD Reads and Seeks").
///
/// Uses [`EMULATOR_CONTIGUOUS_DELTA_CD`] / [`EMULATOR_CONTIGUOUS_DELTA_DVD`] for the
/// contiguous-read threshold (marked as emulator-credited, not hardware).
#[must_use]
pub const fn seek_timing_ee(
    spinning: bool,
    from: u32,
    to: u32,
    block_size: u32,
    is_dvd: bool,
) -> u64 {
    if !spinning {
        return ms_to_ee_cycles(SPINUP_MS);
    }
    let delta = from.abs_diff(to);
    let contiguous_limit =
        if is_dvd { EMULATOR_CONTIGUOUS_DELTA_DVD } else { EMULATOR_CONTIGUOUS_DELTA_CD };
    if delta <= contiguous_limit {
        let count = if delta == 0 { 1 } else { delta as u64 };
        return block_timing_ee(block_size, is_dvd) * count;
    }
    let fast_limit = if is_dvd { FAST_SEEK_DELTA_DVD } else { FAST_SEEK_DELTA_CD };
    if delta < fast_limit { ms_to_ee_cycles(FAST_SEEK_MS) } else { ms_to_ee_cycles(FULL_SEEK_MS) }
}

/// The drive controller's plain-data state.
///
/// All buffers are fixed-size arrays so running the drive allocates no heap memory.
/// Pair with [`CdvdDrive`] to back sector reads with a [`forge_disc::Disc`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cdvd {
    /// The EE cycle the drive has caught up to.
    pub at: Cycle,
    /// The current N command register (`1F402004h`).
    pub n_command: u8,
    /// `I_STAT` (`1F402008h`).
    pub i_stat: u8,
    /// Drive status (`1F40200Ah`).
    pub status: u8,
    /// Sticky drive status (`1F40200Bh`).
    pub sticky_status: u8,
    /// Disc type (`1F40200Fh`).
    pub disc_type: u8,
    /// Current S command register (`1F402016h`).
    pub s_command: u8,
    /// CDVD error register (`1F402006h`).
    pub error: u8,
    /// N command status register (`1F402005h`).
    pub n_status_reg: u8,
    /// Pending IOP interrupt lines (`Lines` raw bitmask).
    pub irq_lines: u32,
    /// N command parameter FIFO.
    pub n_params: [u8; 16],
    /// Number of valid bytes in `n_params`.
    pub n_param_len: u8,
    /// S command parameter FIFO.
    pub s_params: [u8; 16],
    /// Number of valid bytes in `s_params`.
    pub s_param_len: u8,
    /// S command result FIFO.
    pub s_result: [u8; 16],
    /// Read index into `s_result`.
    pub s_result_pos: u8,
    /// Number of valid bytes in `s_result`.
    pub s_result_len: u8,
    /// Current N command execution phase.
    pub phase: NPhase,
    /// Active block transfer kind.
    pub read_kind: ReadKind,
    /// EE cycle at which the current phase completes (`NEVER` when idle/waiting DMA).
    pub event_at: Cycle,
    /// Current optical head sector position.
    pub head_sector: u32,
    /// Target sector for an active seek or read.
    pub target_sector: u32,
    /// Sectors remaining to read in the active read command.
    pub sectors_remaining: u32,
    /// Block size in bytes for the active read command (2048, 2328, 2340, or 2064).
    pub block_size: u16,
    /// Cached total sectors on the inserted disc (0 when no disc is inserted).
    pub disc_sectors: u32,
    /// Cached layer 1 starting sector for a dual-layer DVD (`0` for single-layer / CD).
    pub disc_layer_break: u32,
    /// Whether the inserted disc is a DVD.
    pub disc_is_dvd: bool,
    /// Whether SCMD `15h ForbidDVD` has blocked DVD reads.
    pub dvd_forbidden: bool,
    /// Whether SCMD `40h OpenConfig` has an open configuration session.
    pub config_open: bool,
    /// Deterministic configuration NVRAM returned by SCMD `41h ReadConfig` (4 words per read).
    pub config_nvram: [u8; 64],
    /// Current byte offset within `config_nvram` for `ReadConfig`.
    pub config_offset: u8,
    /// Fixed-size buffer for the active sector or TOC block transferred over DMA channel 3.
    pub sector_buf: [u8; SECTOR],
    /// Current byte read cursor in `sector_buf`.
    pub sector_pos: u16,
    /// Valid byte length in `sector_buf`.
    pub sector_len: u16,
    /// Set to `true` when `catch_up` finishes reading a sector and awaits [`CdvdDrive`] to copy
    /// disc media bytes into `sector_buf`.
    pub needs_sector_fill: bool,
    /// LBA corresponding to `needs_sector_fill`.
    pub fill_sector_lba: u32,
    /// Cached 2,064-byte Table of Contents returned by NCMD `09h GetToc`.
    pub toc_buf: [u8; DVD_DATA_FRAME],
    /// Deterministic RTC seconds since 2000-01-01 00:00:00 at `rtc_base_cycle`.
    pub rtc_epoch_secs: u64,
    /// EE cycle at which `rtc_epoch_secs` was anchored (no host wall clock is ever read).
    pub rtc_base_cycle: Cycle,
    /// Optional host-configured fast disc speed (reduces optical seek/read delays;
    /// not serialized into savestates so savestate layout stays pinned).
    pub fast_disc: bool,
}

impl Default for Cdvd {
    fn default() -> Self {
        Self {
            at: 0,
            n_command: 0,
            i_stat: 0,
            status: drive_status::PAUSED,
            sticky_status: drive_status::PAUSED,
            disc_type: disc_type::NO_DISC,
            s_command: 0,
            error: 0,
            n_status_reg: n_status::READY,
            irq_lines: 0,
            n_params: [0; 16],
            n_param_len: 0,
            s_params: [0; 16],
            s_param_len: 0,
            s_result: [0; 16],
            s_result_pos: 0,
            s_result_len: 0,
            phase: NPhase::Idle,
            read_kind: ReadKind::None,
            event_at: NEVER,
            head_sector: 0,
            target_sector: 0,
            sectors_remaining: 0,
            block_size: DVD_SECTOR as u16,
            disc_sectors: 0,
            disc_layer_break: 0,
            disc_is_dvd: false,
            dvd_forbidden: false,
            config_open: false,
            config_nvram: [0; 64],
            config_offset: 0,
            sector_buf: [0; SECTOR],
            sector_pos: 0,
            sector_len: 0,
            needs_sector_fill: false,
            fill_sector_lba: 0,
            toc_buf: [0; DVD_DATA_FRAME],
            rtc_epoch_secs: 0,
            rtc_base_cycle: 0,
            fast_disc: false,
        }
    }
}

state_struct!(Cdvd {
    at,
    n_command,
    i_stat,
    status,
    sticky_status,
    disc_type,
    s_command,
    error,
    n_status_reg,
    irq_lines,
    n_params,
    n_param_len,
    s_params,
    s_param_len,
    s_result,
    s_result_pos,
    s_result_len,
    phase,
    read_kind,
    event_at,
    head_sector,
    target_sector,
    sectors_remaining,
    block_size,
    disc_sectors,
    disc_layer_break,
    disc_is_dvd,
    dvd_forbidden,
    config_open,
    config_nvram,
    config_offset,
    sector_buf,
    sector_pos,
    sector_len,
    needs_sector_fill,
    fill_sector_lba,
    toc_buf,
    rtc_epoch_secs,
    rtc_base_cycle,
} skip {
    fast_disc,
});

impl Cdvd {
    /// Saves or loads the drive's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
        if io.loading() {
            self.normalize_after_load();
        }
    }

    /// Clamps loaded buffer cursors and lengths so a damaged savestate cannot panic.
    fn normalize_after_load(&mut self) {
        self.n_param_len = self.n_param_len.min(self.n_params.len() as u8);
        self.s_param_len = self.s_param_len.min(self.s_params.len() as u8);
        self.s_result_len = self.s_result_len.min(self.s_result.len() as u8);
        self.s_result_pos = self.s_result_pos.min(self.s_result_len);
        self.sector_len = self.sector_len.min(SECTOR as u16);
        self.sector_pos = self.sector_pos.min(self.sector_len);
        self.block_size = self.block_size.min(SECTOR as u16);
        self.config_offset = self.config_offset.min(self.config_nvram.len() as u8);
        self.event_at = match self.phase {
            NPhase::Idle | NPhase::WaitingDma => NEVER,
            _ => self.event_at.max(self.at),
        };
    }

    /// Takes and clears any pending interrupt lines raised by the drive.
    #[must_use]
    pub fn take_irqs(&mut self) -> Lines {
        let mut lines = Lines(self.irq_lines);
        let taken = lines.take();
        self.irq_lines = lines.0;
        Lines(taken)
    }

    /// Updates drive status (`1F40200Ah`) and ORs the new bits into sticky status (`1F40200Bh`,
    /// ps2tek "CDVD I/O Ports").
    fn set_status(&mut self, new_status: u8) {
        self.status = new_status;
        self.sticky_status |= new_status;
    }

    /// Sets `bits` in `I_STAT` (`1F402008h`) and raises [`IopIrq::Cdvd`].
    fn raise_istat(&mut self, bits: u8) {
        self.i_stat |= bits;
        let mut lines = Lines(self.irq_lines);
        lines.raise_iop(IopIrq::Cdvd);
        self.irq_lines = lines.0;
    }

    /// Configures cached disc metadata without attaching a [`Disc`] handle (useful for unit tests
    /// and [`CdvdDrive::insert_disc`]).
    pub fn set_disc_metadata(
        &mut self,
        disc_type_code: u8,
        sectors: u32,
        layer_break: u32,
        is_dvd: bool,
    ) {
        self.disc_type = disc_type_code;
        self.disc_sectors = sectors;
        self.disc_layer_break = layer_break;
        self.disc_is_dvd = is_dvd;
        self.set_status(drive_status::PAUSED);
        self.build_default_toc();
    }

    /// Marks the tray open and no disc inserted, raising the eject interrupt (`I_STAT` bit 3).
    pub fn eject(&mut self, now: Cycle) {
        self.catch_up(now);
        self.disc_type = disc_type::NO_DISC;
        self.disc_sectors = 0;
        self.disc_layer_break = 0;
        self.disc_is_dvd = false;
        self.phase = NPhase::Idle;
        self.read_kind = ReadKind::None;
        self.event_at = NEVER;
        self.sectors_remaining = 0;
        self.sector_pos = 0;
        self.sector_len = 0;
        self.needs_sector_fill = false;
        self.n_status_reg = (self.n_status_reg & !n_status::BUSY) | n_status::READY;
        self.set_status(drive_status::TRAY_OPEN);
        self.raise_istat(i_stat::EJECT);
    }

    /// Populates `toc_buf` with basic disc geometry.
    ///
    /// **Not known:** ps2tek ("CDVD N Commands", `09h GetToc`) specifies only the 2,064-byte
    /// transfer size and not the exact byte layout of the PS2 MECHACON TOC payload. A hardware
    /// test dumping `sceCdGetToc` on a console would settle the exact layout.
    fn build_default_toc(&mut self) {
        self.toc_buf.fill(0);
        if self.disc_is_dvd {
            // Layer count and total sectors in big-endian header fields (placeholder layout;
            // exact MECHACON TOC bytes are not known from ps2tek).
            self.toc_buf[0] = if self.disc_layer_break > 0 { 0x24 } else { 0x04 };
            let end_psn = DVD_DATA_START_PSN.saturating_add(self.disc_sectors.saturating_sub(1));
            let end_bytes = end_psn.to_be_bytes();
            self.toc_buf[20..24].copy_from_slice(&end_bytes);
        } else if self.disc_sectors > 0 {
            // Single-track CD summary (placeholder layout; exact MECHACON TOC bytes are not known).
            self.toc_buf[0] = 0x41;
            self.toc_buf[7] = 0x01; // first track
            self.toc_buf[17] = 0x01; // last track
        }
    }

    /// Starts an asynchronous N command written to `1F402004h` (ps2tek, "CDVD N Commands").
    fn start_n_command(&mut self, cmd: u8) {
        self.n_command = cmd;
        self.error = 0;
        self.n_status_reg =
            (self.n_status_reg & !(n_status::READY | n_status::ERROR)) | n_status::BUSY;

        let param_u32 = |params: &[u8; 16], at: usize| -> u32 {
            u32::from_le_bytes([params[at], params[at + 1], params[at + 2], params[at + 3]])
        };

        match cmd {
            // 00h NOP / 01h NOPsync (ps2tek, "CDVD N Commands").
            0x00 | 0x01 => {
                self.phase = NPhase::Completing;
                self.event_at = self.at.saturating_add(Domain::IOP.ee);
            }
            // 02h Standby: return position to sector 0 and set PAUSED (and SPINNING).
            0x02 => {
                self.head_sector = 0;
                self.set_status(drive_status::SPINNING | drive_status::PAUSED);
                self.phase = NPhase::Completing;
                self.event_at = self.at.saturating_add(Domain::IOP.ee);
            }
            // 03h Stop: return position to sector 0 and stop drive after 166 ms.
            0x03 => {
                self.head_sector = 0;
                self.phase = NPhase::Stopping;
                self.event_at = self.at.saturating_add(ms_to_ee_cycles(STOP_MS));
            }
            // 04h Pause (ps2tek: exact effect not known; sets PAUSED and completes).
            0x04 => {
                let spinning = self.status & drive_status::SPINNING;
                self.set_status(spinning | drive_status::PAUSED);
                self.phase = NPhase::Completing;
                self.event_at = self.at.saturating_add(Domain::IOP.ee);
            }
            // 05h Seek: 4-byte LE sector position.
            0x05 => {
                let target = param_u32(&self.n_params, 0);
                let spinning = (self.status & drive_status::SPINNING) != 0;
                let block =
                    if self.disc_is_dvd { DVD_DATA_FRAME as u32 } else { DVD_SECTOR as u32 };
                let dur = self.scale_seek_ee(seek_timing_ee(
                    spinning,
                    self.head_sector,
                    target,
                    block,
                    self.disc_is_dvd,
                ));
                self.target_sector = target;
                self.set_status(drive_status::SPINNING | drive_status::SEEKING);
                self.phase = NPhase::Seeking;
                self.event_at = self.at.saturating_add(dur);
            }
            // 06h ReadCd: params[0..4] = sector, params[4..8] = count, params[10] = block mode.
            0x06 => {
                let start = param_u32(&self.n_params, 0);
                let count = param_u32(&self.n_params, 4);
                let block_size = match self.n_params[10] {
                    1 => 2328u16,
                    2 => 2340u16,
                    _ => DVD_SECTOR as u16,
                };
                if count == 0 || self.disc_type == disc_type::NO_DISC {
                    self.fail_n_command(0x01);
                } else {
                    let spinning = (self.status & drive_status::SPINNING) != 0;
                    let dur = self.scale_seek_ee(seek_timing_ee(
                        spinning,
                        self.head_sector,
                        start,
                        u32::from(block_size),
                        false,
                    ));
                    self.target_sector = start;
                    self.sectors_remaining = count;
                    self.block_size = block_size;
                    self.read_kind = ReadKind::Cd;
                    self.set_status(drive_status::SPINNING | drive_status::SEEKING);
                    self.phase = NPhase::ReadSeeking;
                    self.event_at = self.at.saturating_add(dur);
                }
            }
            // 08h ReadDvd: params[0..4] = sector, params[4..8] = count; 2064-byte Data Frame.
            // Per ps2tek ("CDVD S Commands", 15h ForbidDVD), ForbidDVD forbids DVD-Video
            // (`DVDV`) reads only, not PS2 game DVDs (`PS2_DVD`).
            0x08 => {
                let start = param_u32(&self.n_params, 0);
                let count = param_u32(&self.n_params, 4);
                if count == 0
                    || self.disc_type == disc_type::NO_DISC
                    || (self.dvd_forbidden && self.disc_type == disc_type::DVDV)
                {
                    self.fail_n_command(0x01);
                } else {
                    let spinning = (self.status & drive_status::SPINNING) != 0;
                    let dur = self.scale_seek_ee(seek_timing_ee(
                        spinning,
                        self.head_sector,
                        start,
                        DVD_DATA_FRAME as u32,
                        true,
                    ));
                    self.target_sector = start;
                    self.sectors_remaining = count;
                    self.block_size = DVD_DATA_FRAME as u16;
                    self.read_kind = ReadKind::Dvd;
                    self.set_status(drive_status::SPINNING | drive_status::SEEKING);
                    self.phase = NPhase::ReadSeeking;
                    self.event_at = self.at.saturating_add(dur);
                }
            }
            // 09h GetToc: 2064-byte TOC transfer over CDVD DMA channel 3.
            0x09 => {
                if self.disc_type == disc_type::NO_DISC {
                    self.fail_n_command(0x01);
                } else {
                    self.read_kind = ReadKind::Toc;
                    self.block_size = DVD_DATA_FRAME as u16;
                    self.sector_buf[..DVD_DATA_FRAME].copy_from_slice(&self.toc_buf);
                    self.sector_pos = 0;
                    self.sector_len = DVD_DATA_FRAME as u16;
                    self.sectors_remaining = 0;
                    self.phase = NPhase::WaitingDma;
                    self.event_at = NEVER;
                }
            }
            // Unknown N command: flag error and complete.
            _ => {
                self.fail_n_command(0x20);
            }
        }
        self.n_params.fill(0);
        self.n_param_len = 0;
    }

    fn fail_n_command(&mut self, err_code: u8) {
        self.error = err_code;
        self.phase = NPhase::Idle;
        self.read_kind = ReadKind::None;
        self.event_at = NEVER;
        self.sectors_remaining = 0;
        self.sector_pos = 0;
        self.sector_len = 0;
        self.needs_sector_fill = false;
        self.n_status_reg =
            (self.n_status_reg & !n_status::BUSY) | n_status::READY | n_status::ERROR;
        self.set_status((self.status & drive_status::SPINNING) | drive_status::ERROR);
        self.raise_istat(i_stat::CMD_COMPLETE);
    }

    /// Handles a write to BREAK (`1F402007h`), cancelling any active N command.
    fn handle_break(&mut self) {
        self.phase = NPhase::Idle;
        self.read_kind = ReadKind::None;
        self.event_at = NEVER;
        self.sectors_remaining = 0;
        self.sector_pos = 0;
        self.sector_len = 0;
        self.needs_sector_fill = false;
        self.n_status_reg = (self.n_status_reg & !n_status::BUSY) | n_status::READY;
        let spinning = self.status & drive_status::SPINNING;
        self.set_status(spinning | drive_status::PAUSED);
        self.raise_istat(i_stat::CMD_COMPLETE);
    }

    /// Executes a synchronous S command written to `1F402016h` (ps2tek, "CDVD S Commands").
    fn run_s_command(&mut self, cmd: u8) {
        self.s_command = cmd;
        self.s_result_pos = 0;
        self.s_result_len = 0;

        match cmd {
            // 03h Subcommand prefix (params[0] = subcommand number).
            0x03 => {
                let sub = if self.s_param_len > 0 { self.s_params[0] } else { 0xFF };
                if sub == 0x00 {
                    // 03h:00h MechaconVersion (emulator-credited value in ps2tek).
                    self.push_s_result(&EMULATOR_MECHACON_VERSION);
                } else {
                    self.push_s_result(&[0x00]);
                }
            }
            // 05h UpdateStickyFlags: sets sticky_status = status, returns 0 (success).
            0x05 => {
                self.sticky_status = self.status;
                self.push_s_result(&[0x00]);
            }
            // 08h ReadRTC: returns 8 BCD bytes [0, sec, min, hour, 0, day, month, year].
            0x08 => {
                let elapsed = self.at.saturating_sub(self.rtc_base_cycle) / EE_HZ;
                let now_secs = self.rtc_epoch_secs.saturating_add(elapsed);
                let bcd = epoch_secs_to_rtc_bcd(now_secs);
                self.push_s_result(&bcd);
            }
            // 09h WriteRTC: overwrites deterministic RTC from 8 BCD params.
            0x09 => {
                if self.s_param_len >= 8 {
                    let mut raw = [0u8; 8];
                    raw.copy_from_slice(&self.s_params[..8]);
                    self.rtc_epoch_secs = rtc_bcd_to_epoch_secs(&raw);
                    self.rtc_base_cycle = self.at;
                }
                self.push_s_result(&[0x00]);
            }
            // 15h ForbidDVD: blocks DVD reads (emulator-credited result 0x05 in ps2tek).
            0x15 => {
                self.dvd_forbidden = true;
                self.push_s_result(&[EMULATOR_FORBID_DVD_RESULT]);
            }
            // 40h OpenConfig (emulator-credited result 0x00 in ps2tek).
            0x40 => {
                self.config_open = true;
                self.config_offset = 0;
                self.push_s_result(&[EMULATOR_OPEN_CONFIG_RESULT]);
            }
            // 41h ReadConfig: returns four 32-bit words (16 bytes) per call.
            0x41 => {
                let start = usize::from(self.config_offset);
                let mut block = [0u8; 16];
                if self.config_open && start + 16 <= self.config_nvram.len() {
                    block.copy_from_slice(&self.config_nvram[start..start + 16]);
                    self.config_offset = self.config_offset.saturating_add(16);
                }
                self.push_s_result(&block);
            }
            // 43h CloseConfig.
            0x43 => {
                self.config_open = false;
                self.config_offset = 0;
                self.push_s_result(&[0x00]);
            }
            // Unimplemented / undocumented S command: return single zero byte.
            _ => {
                self.push_s_result(&[0x00]);
            }
        }
        self.s_params.fill(0);
        self.s_param_len = 0;
    }

    fn push_s_result(&mut self, bytes: &[u8]) {
        let len = bytes.len().min(self.s_result.len());
        self.s_result[..len].copy_from_slice(&bytes[..len]);
        self.s_result_pos = 0;
        self.s_result_len = len as u8;
    }

    /// Formats a synthetic fallback sector into `sector_buf` when no [`Disc`] is attached
    /// (for pure state-machine and `lazy_matches_stepped` tests).
    fn fill_default_sector(&mut self, lba: u32) {
        let len = usize::from(self.block_size).min(SECTOR);
        self.sector_buf[..len].fill(0);
        if self.read_kind == ReadKind::Dvd && len == DVD_DATA_FRAME {
            let (vol, rel) = if self.disc_layer_break > 0 && lba >= self.disc_layer_break {
                (1u8, lba - self.disc_layer_break)
            } else {
                (0u8, lba)
            };
            let psn = DVD_DATA_START_PSN.wrapping_add(rel).to_be_bytes();
            self.sector_buf[0] = 0x20 + vol;
            self.sector_buf[1] = psn[1];
            self.sector_buf[2] = psn[2];
            self.sector_buf[3] = psn[3];
        }
        self.sector_pos = 0;
        self.sector_len = len as u16;
    }

    #[inline]
    fn scale_seek_ee(&self, cycles: u64) -> u64 {
        if self.fast_disc { (cycles / 16).max(Domain::IOP.ee * 64) } else { cycles }
    }

    #[inline]
    fn scale_block_ee(&self, cycles: u64) -> u64 {
        if self.fast_disc { (cycles / 8).max(Domain::IOP.ee * 32) } else { cycles }
    }

    /// Advances the N command state machine once `self.event_at` is reached.
    fn step_event(&mut self) {
        match self.phase {
            NPhase::Idle | NPhase::WaitingDma => {
                self.event_at = NEVER;
            }
            NPhase::Completing => {
                self.phase = NPhase::Idle;
                self.event_at = NEVER;
                self.n_status_reg = (self.n_status_reg & !n_status::BUSY) | n_status::READY;
                self.raise_istat(i_stat::CMD_COMPLETE);
            }
            NPhase::Stopping => {
                self.phase = NPhase::Idle;
                self.event_at = NEVER;
                self.set_status(0);
                self.n_status_reg = (self.n_status_reg & !n_status::BUSY) | n_status::READY;
                self.raise_istat(i_stat::CMD_COMPLETE);
            }
            NPhase::Seeking => {
                self.head_sector = self.target_sector;
                self.phase = NPhase::Idle;
                self.event_at = NEVER;
                self.set_status(drive_status::SPINNING | drive_status::PAUSED);
                self.n_status_reg = (self.n_status_reg & !n_status::BUSY) | n_status::READY;
                self.raise_istat(i_stat::CMD_COMPLETE);
            }
            NPhase::ReadSeeking => {
                // ps2tek: "An IRQ is NOT raised when the seek finishes during a read command."
                self.head_sector = self.target_sector;
                self.set_status(drive_status::SPINNING | drive_status::READING);
                let is_dvd = self.read_kind == ReadKind::Dvd;
                let dur = self.scale_block_ee(block_timing_ee(u32::from(self.block_size), is_dvd));
                self.phase = NPhase::ReadingSector;
                self.event_at = self.at.saturating_add(dur);
            }
            NPhase::ReadingSector => {
                let lba = self.head_sector;
                self.head_sector = self.head_sector.saturating_add(1);
                self.sectors_remaining = self.sectors_remaining.saturating_sub(1);
                self.fill_default_sector(lba);
                self.fill_sector_lba = lba;
                self.needs_sector_fill = true;
                self.phase = NPhase::WaitingDma;
                self.event_at = NEVER;
            }
        }
    }

    /// Called once DMA channel 3 drains `sector_buf` to schedule the next sector or complete.
    fn on_sector_drained(&mut self) {
        self.sector_pos = 0;
        self.sector_len = 0;
        self.needs_sector_fill = false;
        if self.sectors_remaining > 0 {
            let is_dvd = self.read_kind == ReadKind::Dvd;
            let dur = self.scale_block_ee(block_timing_ee(u32::from(self.block_size), is_dvd));
            self.phase = NPhase::ReadingSector;
            self.event_at = self.at.saturating_add(dur);
        } else {
            let was_data_read = matches!(self.read_kind, ReadKind::Cd | ReadKind::Dvd);
            self.phase = NPhase::Idle;
            self.read_kind = ReadKind::None;
            self.event_at = NEVER;
            self.n_status_reg = (self.n_status_reg & !n_status::BUSY) | n_status::READY;
            let spinning = self.status & drive_status::SPINNING;
            self.set_status(spinning | drive_status::PAUSED);
            let flags = if was_data_read {
                i_stat::CMD_COMPLETE | i_stat::DATA_READY
            } else {
                i_stat::CMD_COMPLETE
            };
            self.raise_istat(flags);
        }
    }
}

impl Timed for Cdvd {
    fn next_event(&self) -> Cycle {
        self.event_at
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        while self.event_at <= to {
            self.at = self.event_at;
            self.step_event();
        }
        self.at = to;
    }
}

impl Device for Cdvd {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        let value = match offset {
            reg::N_CMD => self.n_command,
            reg::N_STATUS_PARAM => self.n_status_reg,
            reg::ERROR => self.error,
            reg::I_STAT => self.i_stat,
            reg::STATUS => self.status,
            reg::STICKY_STATUS => self.sticky_status,
            reg::DISC_TYPE => self.disc_type,
            reg::S_CMD => self.s_command,
            reg::S_STATUS_PARAM => {
                if self.s_result_pos < self.s_result_len {
                    0
                } else {
                    s_status::NO_DATA
                }
            }
            reg::S_RESULT if self.s_result_pos < self.s_result_len => {
                let b = self.s_result[usize::from(self.s_result_pos)];
                self.s_result_pos += 1;
                b
            }
            _ => 0,
        };
        // I/O access cost in EE cycles is not known from ps2tek (see `ps2_types::bus::Cost`).
        (value, 0)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        let (b0, c0) = self.read8(offset, now);
        let (b1, c1) = self.read8(offset.wrapping_add(1), now);
        (u16::from_le_bytes([b0, b1]), c0 + c1)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        let (lo, c0) = self.read16(offset, now);
        let (hi, c1) = self.read16(offset.wrapping_add(2), now);
        (u32::from(lo) | (u32::from(hi) << 16), c0 + c1)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        let (lo, c0) = self.read32(offset, now);
        let (hi, c1) = self.read32(offset.wrapping_add(4), now);
        (u64::from(lo) | (u64::from(hi) << 32), c0 + c1)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        let (lo, c0) = self.read64(offset, now);
        let (hi, c1) = self.read64(offset.wrapping_add(8), now);
        (u128::from(lo) | (u128::from(hi) << 64), c0 + c1)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.catch_up(now);
        match offset {
            reg::N_CMD => self.start_n_command(value),
            reg::N_STATUS_PARAM if usize::from(self.n_param_len) < self.n_params.len() => {
                self.n_params[usize::from(self.n_param_len)] = value;
                self.n_param_len += 1;
            }
            reg::BREAK => self.handle_break(),
            reg::I_STAT => {
                // ps2tek: write 1 to clear acknowledged interrupt bits.
                self.i_stat &= !value;
            }
            reg::S_CMD => self.run_s_command(value),
            reg::S_STATUS_PARAM if usize::from(self.s_param_len) < self.s_params.len() => {
                self.s_params[usize::from(self.s_param_len)] = value;
                self.s_param_len += 1;
            }
            _ => {}
        }
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        let b = value.to_le_bytes();
        self.write8(offset, b[0], now) + self.write8(offset.wrapping_add(1), b[1], now)
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        let b = value.to_le_bytes();
        self.write8(offset, b[0], now)
            + self.write8(offset.wrapping_add(1), b[1], now)
            + self.write8(offset.wrapping_add(2), b[2], now)
            + self.write8(offset.wrapping_add(3), b[3], now)
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        let lo = value as u32;
        let hi = (value >> 32) as u32;
        self.write32(offset, lo, now) + self.write32(offset.wrapping_add(4), hi, now)
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        let lo = value as u64;
        let hi = (value >> 64) as u64;
        self.write64(offset, lo, now) + self.write64(offset.wrapping_add(8), hi, now)
    }
}

impl IopDmaPeer for Cdvd {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.catch_up(now);
        self.phase == NPhase::WaitingDma && self.sector_pos < self.sector_len
    }

    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize {
        self.catch_up(now);
        if dir != Direction::FromPeer || self.phase != NPhase::WaitingDma {
            return 0;
        }
        let mut moved = 0usize;
        for slot in data.iter_mut() {
            let pos = usize::from(self.sector_pos);
            let len = usize::from(self.sector_len);
            if pos + 4 > len {
                break;
            }
            *slot = u32::from_le_bytes([
                self.sector_buf[pos],
                self.sector_buf[pos + 1],
                self.sector_buf[pos + 2],
                self.sector_buf[pos + 3],
            ]);
            self.sector_pos += 4;
            moved += 1;
        }
        if self.sector_pos >= self.sector_len && self.sector_len > 0 {
            self.on_sector_drained();
        }
        moved
    }

    fn end(&mut self, now: Cycle) {
        self.catch_up(now);
    }
}

/// Complete CDVD drive combining the plain-data [`Cdvd`] controller with a [`forge_disc::Disc`].
///
/// External media are not serialized into savestates; [`Self::state_section`] delegates directly
/// to [`Cdvd::state_section`].
#[derive(Debug, Default)]
pub struct CdvdDrive {
    /// Controller state (saved in the `CDVD` savestate section).
    pub state: Cdvd,
    /// Mounted optical disc image, if any.
    disc: Option<Disc>,
}

impl Cdvd {
    /// Non-mutating IOP-side DMA readiness snapshot.
    #[inline]
    #[must_use]
    pub const fn dma_dreq_ready(&self) -> bool {
        matches!(self.phase, NPhase::WaitingDma) && self.sector_pos < self.sector_len
    }
}

impl CdvdDrive {
    /// Creates an empty drive with no disc inserted.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `disc` into the drive, classifying CD vs DVD and caching geometry.
    pub fn insert_disc(&mut self, mut disc: Disc) {
        let kind = disc.kind();
        let sectors = disc.sectors();
        let layer_break = kind.layer_break().unwrap_or(0);
        let is_dvd = kind.is_dvd();
        let disc_type_code = match kind {
            DiscKind::DvdSingleLayer | DiscKind::DvdDualLayer { .. } => {
                // Verify UDF presence when available; still classify as PS2 DVD for valid DVDs.
                let _ = udf::has_udf(&mut disc);
                disc_type::PS2_DVD
            }
            DiscKind::Cd | DiscKind::GdRom => disc_type::PS2_CD,
        };
        self.state.set_disc_metadata(disc_type_code, sectors, layer_break, is_dvd);
        self.disc = Some(disc);
    }

    /// Ejects the current disc, updating drive status and raising the eject IRQ.
    pub fn eject_disc(&mut self, now: Cycle) {
        self.disc = None;
        self.state.eject(now);
    }

    /// Borrows the mounted [`Disc`], if any.
    #[must_use]
    pub fn disc(&self) -> Option<&Disc> {
        self.disc.as_ref()
    }

    /// Mutably borrows the mounted [`Disc`], if any.
    pub fn disc_mut(&mut self) -> Option<&mut Disc> {
        self.disc.as_mut()
    }

    /// Saves or loads the drive's savestate section (excluding the external [`Disc`]).
    pub fn state_section(&mut self, io: &mut StateIo) {
        self.state.state_section(io);
    }

    /// Populates `state.sector_buf` from the mounted [`Disc`] when a sector read just completed.
    /// Allocates no heap memory. If the LBA is out of range or reading fails, keeps the
    /// deterministic zero-filled fallback from [`Cdvd::fill_default_sector`] (exact CDVD error
    /// codes in `1F402006h` are not known from ps2tek).
    fn fill_pending_sector(&mut self) {
        if !self.state.needs_sector_fill {
            return;
        }
        self.state.needs_sector_fill = false;
        let Some(disc) = self.disc.as_mut() else {
            return;
        };
        let lba = self.state.fill_sector_lba;
        match self.state.read_kind {
            ReadKind::Dvd => {
                let mut frame = [0u8; DVD_DATA_FRAME];
                if disc.read_dvd_frame(lba, &mut frame).is_ok() {
                    self.state.sector_buf[..DVD_DATA_FRAME].copy_from_slice(&frame);
                    self.state.sector_pos = 0;
                    self.state.sector_len = DVD_DATA_FRAME as u16;
                }
            }
            ReadKind::Cd => {
                let block = usize::from(self.state.block_size);
                match block {
                    DVD_SECTOR => {
                        let mut user = [0u8; DVD_SECTOR];
                        if disc.read_user_sector(lba, &mut user).is_ok() {
                            self.state.sector_buf[..DVD_SECTOR].copy_from_slice(&user);
                            self.state.sector_pos = 0;
                            self.state.sector_len = DVD_SECTOR as u16;
                        }
                    }
                    2328 | 2340 => {
                        let mut raw = [0u8; SECTOR];
                        if disc.read(lba, &mut raw).is_ok() {
                            // ECMA-130: 2340 bytes start after the 12-byte sync (offset 12);
                            // 2328 bytes start at the Mode 2 user/subheader area (offset 24).
                            let start = if block == 2340 { 12 } else { 24 };
                            self.state.sector_buf[..block]
                                .copy_from_slice(&raw[start..start + block]);
                            self.state.sector_pos = 0;
                            self.state.sector_len = block as u16;
                        }
                    }
                    _ => {}
                }
            }
            ReadKind::None | ReadKind::Toc => {}
        }
    }
}

impl Timed for CdvdDrive {
    fn next_event(&self) -> Cycle {
        self.state.next_event()
    }

    fn catch_up(&mut self, to: Cycle) {
        self.state.catch_up(to);
        self.fill_pending_sector();
    }
}

impl Device for CdvdDrive {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        self.state.read8(offset, now)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        self.state.read16(offset, now)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        self.state.read32(offset, now)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.catch_up(now);
        self.state.read64(offset, now)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.catch_up(now);
        self.state.read128(offset, now)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.catch_up(now);
        self.state.write8(offset, value, now)
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        self.state.write16(offset, value, now)
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        self.state.write32(offset, value, now)
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.catch_up(now);
        self.state.write64(offset, value, now)
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.catch_up(now);
        self.state.write128(offset, value, now)
    }
}

impl CdvdDrive {
    /// Non-mutating IOP-side DMA readiness snapshot.
    #[inline]
    #[must_use]
    pub fn dma_dreq_ready(&self) -> bool {
        self.state.phase == NPhase::WaitingDma && self.state.sector_pos < self.state.sector_len
    }
}

impl IopDmaPeer for CdvdDrive {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.catch_up(now);
        self.state.dreq(now)
    }

    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize {
        self.catch_up(now);
        self.state.transfer_words(dir, data, now)
    }

    fn end(&mut self, now: Cycle) {
        self.catch_up(now);
        self.state.end(now);
    }
}

/// Encodes a value `0..=99` as packed BCD.
const fn to_bcd(v: u8) -> u8 {
    let clamped = if v > 99 { 99 } else { v };
    ((clamped / 10) << 4) | (clamped % 10)
}

/// Decodes packed BCD to binary.
const fn from_bcd(b: u8) -> u8 {
    ((b >> 4) * 10).saturating_add(b & 0x0F)
}

const fn is_leap_year_2000(year_offset: u64) -> bool {
    let year = 2000 + year_offset;
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

const fn days_in_month(year_offset: u64, month: u64) -> u64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year_2000(year_offset) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Converts seconds since 2000-01-01 00:00:00 to the 8-byte BCD RTC format
/// `[0, sec, min, hour, 0, day, month, year]` (ps2tek, "CDVD S Commands", `08h ReadRTC`).
#[must_use]
pub fn epoch_secs_to_rtc_bcd(total_secs: u64) -> [u8; 8] {
    let sec = (total_secs % 60) as u8;
    let total_mins = total_secs / 60;
    let min = (total_mins % 60) as u8;
    let total_hours = total_mins / 60;
    let hour = (total_hours % 24) as u8;
    let mut days = total_hours / 24;

    let mut year = 0u64;
    loop {
        let year_days = if is_leap_year_2000(year) { 366 } else { 365 };
        if days < year_days || year >= 99 {
            break;
        }
        days -= year_days;
        year += 1;
    }

    let mut month = 1u64;
    while month <= 12 {
        let md = days_in_month(year, month);
        if days < md {
            break;
        }
        days -= md;
        month += 1;
    }
    let day = (days + 1) as u8;

    [
        0,
        to_bcd(sec),
        to_bcd(min),
        to_bcd(hour),
        0,
        to_bcd(day),
        to_bcd(month as u8),
        to_bcd(year as u8),
    ]
}

/// Converts the 8-byte BCD RTC format `[_, sec, min, hour, _, day, month, year]` to seconds since
/// 2000-01-01 00:00:00 (ps2tek, "CDVD S Commands", `09h WriteRTC`).
#[must_use]
pub fn rtc_bcd_to_epoch_secs(bcd: &[u8; 8]) -> u64 {
    let sec = u64::from(from_bcd(bcd[1]).min(59));
    let min = u64::from(from_bcd(bcd[2]).min(59));
    let hour = u64::from(from_bcd(bcd[3]).min(23));
    let day = u64::from(from_bcd(bcd[5]).clamp(1, 31));
    let month = u64::from(from_bcd(bcd[6]).clamp(1, 12));
    let year = u64::from(from_bcd(bcd[7]).min(99));

    let mut days = 0u64;
    for y in 0..year {
        days += if is_leap_year_2000(y) { 366 } else { 365 };
    }
    for m in 1..month {
        days += days_in_month(year, m);
    }
    let clamped_day = day.min(days_in_month(year, month));
    days += clamped_day - 1;

    ((days * 24 + hour) * 60 + min) * 60 + sec
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::sched::lazy_matches_stepped;

    #[test]
    fn the_saved_layout_of_the_drive_is_pinned() {
        let mut io = StateIo::probe();
        Cdvd::default().state_section(&mut io);
        let expected = format!(
            "CDVDv1{{8,1,1,1,1,1,1,1,1,4,{n_p}1,{s_p}1,{s_r}1,1,1,1,8,4,4,4,2,4,4,1,1,1,{nv}1,{sb}2,2,1,4,{tb}8,8,}}",
            n_p = "1,".repeat(16),
            s_p = "1,".repeat(16),
            s_r = "1,".repeat(16),
            nv = "1,".repeat(64),
            sb = "1,".repeat(SECTOR),
            tb = "1,".repeat(DVD_DATA_FRAME),
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn lazy_catch_up_matches_stepped_across_seek_and_read() {
        let mut cdvd = Cdvd::default();
        cdvd.set_disc_metadata(disc_type::PS2_DVD, 1000, 0, true);
        // Pre-spin so seek stays short enough to step cycle-by-cycle in a fast test.
        cdvd.status = drive_status::SPINNING | drive_status::PAUSED;
        cdvd.head_sector = 10;
        // Issue ReadDvd at sector 12 (delta = 2 <= EMULATOR_CONTIGUOUS_DELTA_DVD), count = 1.
        for b in 12u32.to_le_bytes() {
            cdvd.write8(reg::N_STATUS_PARAM, b, 0);
        }
        for b in 1u32.to_le_bytes() {
            cdvd.write8(reg::N_STATUS_PARAM, b, 0);
        }
        cdvd.write8(reg::N_CMD, 0x08, 0);
        let end = cdvd.next_event() + block_timing_ee(DVD_DATA_FRAME as u32, true) + 50;
        assert!(lazy_matches_stepped(&cdvd, 0, end));
    }

    #[test]
    fn dvd_read_delivers_ecma267_2064_byte_frames_and_raises_irq_on_completion() {
        // Construct a 64-sector DVD ISO with recognizable sector contents.
        let mut iso = vec![0u8; 64 * DVD_SECTOR];
        for lba in 0..64usize {
            for i in 0..DVD_SECTOR {
                iso[lba * DVD_SECTOR + i] = ((lba * 7) ^ (i & 0xFF)) as u8;
            }
        }
        let disc = Disc::from_iso_bytes(iso.clone()).unwrap();
        let mut drive = CdvdDrive::new();
        drive.insert_disc(disc);
        assert_eq!(drive.read8(reg::DISC_TYPE, 0).0, disc_type::PS2_DVD);

        // Read 2 DVD sectors starting at LBA 5.
        for b in 5u32.to_le_bytes() {
            drive.write8(reg::N_STATUS_PARAM, b, 0);
        }
        for b in 2u32.to_le_bytes() {
            drive.write8(reg::N_STATUS_PARAM, b, 0);
        }
        drive.write8(reg::N_CMD, 0x08, 0);
        assert_eq!(drive.read8(reg::N_STATUS_PARAM, 0).0 & n_status::BUSY, n_status::BUSY);

        // Advance through spin-up seek (no IRQ on seek end) and first sector read.
        let seek_end = drive.next_event();
        drive.catch_up(seek_end);
        assert_eq!(drive.read8(reg::I_STAT, seek_end).0, 0);

        let sec0_end = drive.next_event();
        assert!(drive.dreq(sec0_end));
        let mut words = [0u32; DVD_DATA_FRAME / 4];
        assert_eq!(drive.transfer_words(Direction::FromPeer, &mut words, sec0_end), words.len());
        let bytes0: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(&bytes0[..4], &[0x20, 0x03, 0x00, 0x05]);
        assert_eq!(&bytes0[12..12 + DVD_SECTOR], &iso[5 * DVD_SECTOR..6 * DVD_SECTOR]);

        // Second sector read and DMA drain completes the N command and raises I_STAT bits 0 & 1.
        let sec1_end = drive.next_event();
        assert!(drive.dreq(sec1_end));
        assert_eq!(drive.transfer_words(Direction::FromPeer, &mut words, sec1_end), words.len());
        let bytes1: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(&bytes1[..4], &[0x20, 0x03, 0x00, 0x06]);
        assert_eq!(&bytes1[12..12 + DVD_SECTOR], &iso[6 * DVD_SECTOR..7 * DVD_SECTOR]);

        assert_eq!(drive.read8(reg::I_STAT, sec1_end).0, i_stat::CMD_COMPLETE | i_stat::DATA_READY);
        assert_eq!(drive.state.take_irqs().0, 1 << (IopIrq::Cdvd as u32));
        // Acknowledge I_STAT bits by writing 1s.
        drive.write8(reg::I_STAT, i_stat::CMD_COMPLETE | i_stat::DATA_READY, sec1_end);
        assert_eq!(drive.read8(reg::I_STAT, sec1_end).0, 0);
    }

    #[test]
    fn s_commands_cover_rtc_sticky_status_mechacon_config_and_forbid_dvd() {
        let mut cdvd = Cdvd::default();
        cdvd.set_disc_metadata(disc_type::PS2_DVD, 100, 0, true);

        // 03h:00h MechaconVersion (emulator-credited value in ps2tek).
        cdvd.write8(reg::S_STATUS_PARAM, 0x00, 0);
        cdvd.write8(reg::S_CMD, 0x03, 0);
        let mut ver = [0u8; 4];
        for slot in &mut ver {
            assert_eq!(cdvd.read8(reg::S_STATUS_PARAM, 0).0 & s_status::NO_DATA, 0);
            *slot = cdvd.read8(reg::S_RESULT, 0).0;
        }
        assert_eq!(ver, EMULATOR_MECHACON_VERSION);
        assert_eq!(cdvd.read8(reg::S_STATUS_PARAM, 0).0 & s_status::NO_DATA, s_status::NO_DATA);

        // 09h WriteRTC then 08h ReadRTC after 65 seconds of deterministic EE cycles.
        let init_bcd = [0, 0x55, 0x59, 0x23, 0, 0x31, 0x12, 0x04]; // 2004-12-31 23:59:55
        for b in init_bcd {
            cdvd.write8(reg::S_STATUS_PARAM, b, 100);
        }
        cdvd.write8(reg::S_CMD, 0x09, 100);
        assert_eq!(cdvd.read8(reg::S_RESULT, 100).0, 0x00);

        let later = 100 + 65 * EE_HZ;
        cdvd.write8(reg::S_CMD, 0x08, later);
        let mut got = [0u8; 8];
        for slot in &mut got {
            *slot = cdvd.read8(reg::S_RESULT, later).0;
        }
        // 2004-12-31 23:59:55 + 65s = 2005-01-01 00:01:00.
        assert_eq!(got, [0, 0x00, 0x01, 0x00, 0, 0x01, 0x01, 0x05]);

        // 05h UpdateStickyFlags syncs 1F40200Bh to 1F40200Ah.
        cdvd.eject(later);
        assert_ne!(cdvd.read8(reg::STICKY_STATUS, later).0, cdvd.read8(reg::STATUS, later).0);
        cdvd.write8(reg::S_CMD, 0x05, later);
        assert_eq!(cdvd.read8(reg::S_RESULT, later).0, 0x00);
        assert_eq!(cdvd.read8(reg::STICKY_STATUS, later).0, cdvd.read8(reg::STATUS, later).0);

        // 15h ForbidDVD blocks DVD-Video (`DVDV`) reads while still allowing PS2 game DVDs (`PS2_DVD`).
        cdvd.set_disc_metadata(disc_type::PS2_DVD, 100, 0, true);
        cdvd.write8(reg::S_CMD, 0x15, later);
        assert_eq!(cdvd.read8(reg::S_RESULT, later).0, EMULATOR_FORBID_DVD_RESULT);
        for b in 0u32.to_le_bytes() {
            cdvd.write8(reg::N_STATUS_PARAM, b, later);
        }
        for b in 1u32.to_le_bytes() {
            cdvd.write8(reg::N_STATUS_PARAM, b, later);
        }
        cdvd.write8(reg::N_CMD, 0x08, later);
        assert_eq!(cdvd.read8(reg::ERROR, later).0, 0);
        // Cancel the active PS2_DVD read, switch to DVDV, and verify ReadDvd fails.
        cdvd.write8(reg::BREAK, 1, later);
        cdvd.set_disc_metadata(disc_type::DVDV, 100, 0, true);
        for b in 0u32.to_le_bytes() {
            cdvd.write8(reg::N_STATUS_PARAM, b, later);
        }
        for b in 1u32.to_le_bytes() {
            cdvd.write8(reg::N_STATUS_PARAM, b, later);
        }
        cdvd.write8(reg::N_CMD, 0x08, later);
        assert_ne!(cdvd.read8(reg::ERROR, later).0, 0);

        // 40h/41h/43h OpenConfig/ReadConfig/CloseConfig.
        cdvd.config_nvram[0..4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        cdvd.write8(reg::S_CMD, 0x40, later);
        assert_eq!(cdvd.read8(reg::S_RESULT, later).0, EMULATOR_OPEN_CONFIG_RESULT);
        cdvd.write8(reg::S_CMD, 0x41, later);
        let mut cfg = [0u8; 16];
        for slot in &mut cfg {
            *slot = cdvd.read8(reg::S_RESULT, later).0;
        }
        assert_eq!(&cfg[0..4], &[0xAA, 0xBB, 0xCC, 0xDD]);
        cdvd.write8(reg::S_CMD, 0x43, later);
        assert_eq!(cdvd.read8(reg::S_RESULT, later).0, 0x00);
    }

    #[test]
    fn savestate_load_normalizes_out_of_range_indices_without_panicking() {
        let mut corrupt = Cdvd {
            at: 100,
            s_result_pos: 200,
            s_result_len: 250,
            sector_pos: 9000,
            sector_len: 10_000,
            block_size: 9999,
            phase: NPhase::WaitingDma,
            event_at: 50,
            ..Default::default()
        };

        let mut save = StateIo::save();
        corrupt.state_section(&mut save);

        let mut loaded = Cdvd::default();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert!(load.failed().is_none());
        assert!(usize::from(loaded.s_result_pos) <= loaded.s_result.len());
        assert!(usize::from(loaded.sector_len) <= SECTOR);
        assert_eq!(loaded.event_at, NEVER);

        let _ = loaded.read8(reg::S_RESULT, 100);
        let mut words = [0u32; 4];
        let _ = loaded.transfer_words(Direction::FromPeer, &mut words, 100);
    }

    #[test]
    fn mutated_savestate_round_trips_and_rejects_truncated_bytes() {
        let mut original = Cdvd {
            at: 123_456,
            n_command: 0x08,
            i_stat: i_stat::DATA_READY | i_stat::CMD_COMPLETE,
            status: drive_status::SPINNING | drive_status::READING,
            sticky_status: drive_status::SPINNING | drive_status::READING | drive_status::PAUSED,
            disc_type: disc_type::PS2_DVD,
            s_command: 0x41,
            error: 0x12,
            n_status_reg: n_status::BUSY | n_status::READY,
            irq_lines: 1 << (IopIrq::Cdvd as u32),
            n_param_len: 8,
            s_param_len: 6,
            s_result_pos: 2,
            s_result_len: 9,
            phase: NPhase::ReadingSector,
            read_kind: ReadKind::Dvd,
            event_at: 175_000,
            head_sector: 512,
            target_sector: 520,
            sectors_remaining: 4,
            block_size: DVD_DATA_FRAME as u16,
            disc_sectors: 2_000_000,
            disc_layer_break: 1_000_000,
            disc_is_dvd: true,
            dvd_forbidden: true,
            config_open: true,
            config_offset: 32,
            sector_pos: 128,
            sector_len: DVD_DATA_FRAME as u16,
            needs_sector_fill: true,
            fill_sector_lba: 521,
            rtc_epoch_secs: 157_766_405,
            rtc_base_cycle: 100_000,
            ..Default::default()
        };
        for (i, b) in original.n_params.iter_mut().enumerate() {
            *b = (0xA0 + i) as u8;
        }
        for (i, b) in original.s_params.iter_mut().enumerate() {
            *b = (0x50 + i) as u8;
        }
        for (i, b) in original.s_result.iter_mut().enumerate() {
            *b = (0xC0 + i) as u8;
        }
        for (i, b) in original.config_nvram.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(7);
        }
        for (i, b) in original.sector_buf.iter_mut().enumerate() {
            *b = ((i * 11) ^ 0x5A) as u8;
        }
        for (i, b) in original.toc_buf.iter_mut().enumerate() {
            *b = ((i * 5) ^ 0xA5) as u8;
        }

        let mut save = StateIo::save();
        original.state_section(&mut save);
        assert_eq!(save.failed(), None);
        let bytes = save.into_bytes();

        // Load into a differently mutated instance so every field must be overwritten.
        let mut loaded = Cdvd {
            at: 999_999,
            n_command: 0x06,
            i_stat: i_stat::EJECT,
            status: drive_status::SEEKING,
            sticky_status: drive_status::TRAY_OPEN,
            disc_type: disc_type::PS2_CD,
            s_command: 0x08,
            error: 0x33,
            n_status_reg: n_status::BUSY,
            irq_lines: 0,
            n_params: [0x11; 16],
            n_param_len: 3,
            s_params: [0x22; 16],
            s_param_len: 4,
            s_result: [0x33; 16],
            s_result_pos: 1,
            s_result_len: 5,
            phase: NPhase::Seeking,
            read_kind: ReadKind::Cd,
            event_at: 1_100_000,
            head_sector: 99,
            target_sector: 200,
            sectors_remaining: 12,
            block_size: 2048,
            disc_sectors: 300_000,
            disc_layer_break: 0,
            disc_is_dvd: false,
            dvd_forbidden: false,
            config_open: false,
            config_nvram: [0xEE; 64],
            config_offset: 16,
            sector_buf: [0xCC; SECTOR],
            sector_pos: 16,
            sector_len: 2048,
            needs_sector_fill: false,
            fill_sector_lba: 7,
            toc_buf: [0xDD; DVD_DATA_FRAME],
            rtc_epoch_secs: 42,
            rtc_base_cycle: 10,
            fast_disc: false,
        };
        let mut load = StateIo::load(bytes.clone());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded, original);

        // Truncated streams fail cleanly without panicking on subsequent operations.
        for cut in [0usize, 8, bytes.len() / 2, bytes.len() - 1] {
            let mut target = Cdvd::default();
            let mut trunc_load = StateIo::load(bytes[..cut].to_vec());
            target.state_section(&mut trunc_load);
            assert!(trunc_load.failed().is_some(), "expected error for truncated length {cut}");
            let _ = target.read8(reg::S_RESULT, target.at);
            target.catch_up(target.at + 64);
            let mut words = [0u32; 4];
            let _ = target.transfer_words(Direction::FromPeer, &mut words, target.at);
        }
    }
}
