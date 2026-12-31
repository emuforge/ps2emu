//! SPU2, the sound processor: two cores of 24 voices each (ps2tek, "I/O
//! Maps"), and 2 MB of sound memory (ps2tek, "Memory Map").
//!
//! It sits on the I/O processor's bus at `0x1F90_0000` ([`BASE`]), with core 1
//! `0x400` bytes after core 0 (`0x1F90_0400`), transfers data over IOP DMA
//! channels 4 and 7 ([`IopDmaPeer`] via [`Spu2::core_dma`]), raises
//! [`IopIrq::Spu2`] on interrupt-address matches, and generates stereo samples
//! in [`SAMPLE_DOMAIN`] (48 kHz) or [`SAMPLE_DOMAIN_PS1`] (44.1 kHz).
//!
//! Implemented: full register map storage, 2 MB sound RAM, manual FIFO and
//! normal DMA transfers with `IRQA` interrupt matching, double-buffered
//! AutoDMA (`MEMIN`) stereo PCM streaming for both cores, and 48-voice (24 per
//! core) Sony BRR ADPCM decoding, 4.12 fixed-point pitch interpolation, ADSR
//! envelope generation, `KON`/`KOFF`/`ENDX`, and stereo mixing.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_enum, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::clock::Domain;
use ps2_types::dma::{Direction, IopDmaPeer};
use ps2_types::irq::{IopIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"SPU2";
/// The savestate section's version (`v5` adds observed per-core effect/reverb
/// and global `SPDIF` readback registers; `v1`..=`v4` load with defaults).
pub const VERSION: u32 = 5;

/// Base physical address on the I/O processor's bus (ps2tek, "I/O Maps").
pub const BASE: u32 = 0x1F90_0000;

/// Byte stride between Core 0 and Core 1 register banks (ps2tek, "I/O Maps").
pub const CORE_STRIDE: u32 = 0x400;

/// Number of SPU2 cores.
pub const CORES: usize = 2;

/// Number of voices per SPU2 core (ps2tek, "I/O Maps").
pub const VOICES_PER_CORE: usize = 24;

/// Sound memory size in bytes: 2 MB (ps2tek, "Memory Map").
pub const RAM_LEN: usize = 2 << 20;

/// Sound memory size in 16-bit halfwords (`0x10_0000`).
pub const RAM_HALFWORDS: u32 = (RAM_LEN / 2) as u32;

/// One sample per 6144 EE cycles: 48 kHz in the PlayStation 2's own mode
/// (ps2tek, "BIOS PlayStation Compatibility"), and 294,912,000 / 48,000 is exactly 6144.
pub const SAMPLE_DOMAIN: Domain = Domain { ee: 6144, own: 1 };

/// 44.1 kHz in PlayStation mode (ps2tek, the same section): 294,912,000 to 44,100 is 327,680 to 49.
pub const SAMPLE_DOMAIN_PS1: Domain = Domain { ee: 327_680, own: 49 };

/// Stereo samples per AutoDMA half-buffer per channel (ps2tek, "SPU2 AutoDMA":
/// 512 bytes = 256 signed 16-bit samples per channel, 1,024 bytes per full block).
pub const ADMA_BLOCK_SAMPLES: usize = 256;

/// Halfword addresses of the double-buffered `MEMIN` regions in SPU2 RAM
/// (ps2tek, "SPU2 AutoDMA").
pub mod memin {
    /// Core 0 left channel buffer 0 (`2000h–20FFh`, 256 halfwords = 512 bytes).
    pub const CORE0_LEFT_0: u32 = 0x2000;
    /// Core 0 left channel buffer 1 (`2100h–21FFh`).
    pub const CORE0_LEFT_1: u32 = 0x2100;
    /// Core 0 right channel buffer 0 (`2200h–22FFh`).
    pub const CORE0_RIGHT_0: u32 = 0x2200;
    /// Core 0 right channel buffer 1 (`2300h–23FFh`).
    pub const CORE0_RIGHT_1: u32 = 0x2300;
    /// Core 1 left channel buffer 0 (`2400h–24FFh`).
    pub const CORE1_LEFT_0: u32 = 0x2400;
    /// Core 1 left channel buffer 1 (`2500h–25FFh`).
    pub const CORE1_LEFT_1: u32 = 0x2500;
    /// Core 1 right channel buffer 0 (`2600h–26FFh`).
    pub const CORE1_RIGHT_0: u32 = 0x2600;
    /// Core 1 right channel buffer 1 (`2700h–27FFh`).
    pub const CORE1_RIGHT_1: u32 = 0x2700;

    /// Returns `(left_base, right_base)` halfword addresses for `core` (`0` or `1`) and `buf`
    /// (`0` or `1`).
    #[must_use]
    pub const fn bases(core: usize, buf: usize) -> (u32, u32) {
        match (core, buf & 1) {
            (0, 0) => (CORE0_LEFT_0, CORE0_RIGHT_0),
            (0, _) => (CORE0_LEFT_1, CORE0_RIGHT_1),
            (_, 0) => (CORE1_LEFT_0, CORE1_RIGHT_0),
            (_, _) => (CORE1_LEFT_1, CORE1_RIGHT_1),
        }
    }
}

/// Bit masks for `SPU_ADMA_CTRL` (`1F9001B0h + core * 400h`, ps2tek "SPU2 AutoDMA").
pub mod adma_ctrl {
    /// Bit 0: Core 0 start ADMA write / ADMA busy (no effect on Core 1).
    pub const CORE0_WRITE: u16 = 1;
    /// Bit 1: Core 1 start ADMA write / ADMA busy (only works on Core 1).
    pub const CORE1_WRITE: u16 = 1 << 1;
    /// Bit 2: Start ADMA read on this core (ps2tek: unknown how ADMA reads work).
    pub const READ: u16 = 1 << 2;
}

/// Bit masks for `ATTR` (`+0x19A`) audio enable and mute controls.
pub mod attr {
    /// Bit 15: SPU2 core enable (`1` = enabled).
    pub const SPU_ENABLE: u16 = 1 << 15;
    /// Bit 14: SPU2 core unmute (`1` = unmuted, `0` = muted while voices and DMA still advance).
    pub const UNMUTE: u16 = 1 << 14;
    /// Bit 6: `IRQA` sound-RAM address-match interrupt enable (`1` = enabled;
    /// observed toggled between `0xC080` and `0xC0C0` around Core 1 `IRQA`
    /// interrupts on retail *Klonoa 2*).
    pub const IRQ_ENABLE: u16 = 1 << 6;
    /// Both `SPU_ENABLE` and `UNMUTE` must be set for a core to emit audible output.
    pub const ENABLE_UNMUTE: u16 = SPU_ENABLE | UNMUTE;
}

/// Bit masks for core master mix control `MMIX` (`+0x198`).
pub mod mmix {
    /// Bit 11: Voice dry left to core output left.
    pub const SINL: u16 = 1 << 11;
    /// Bit 10: Voice dry right to core output right.
    pub const SINR: u16 = 1 << 10;
    /// Bit 9: Voice wet left to effect input left.
    pub const SINEL: u16 = 1 << 9;
    /// Bit 8: Voice wet right to effect input right.
    pub const SINER: u16 = 1 << 8;
    /// Bit 7: AutoDMA (`MEMIN`) dry left to core output left.
    pub const MINL: u16 = 1 << 7;
    /// Bit 6: AutoDMA (`MEMIN`) dry right to core output right.
    pub const MINR: u16 = 1 << 6;
    /// Bit 5: AutoDMA (`MEMIN`) wet left to effect input left.
    pub const MINEL: u16 = 1 << 5;
    /// Bit 4: AutoDMA (`MEMIN`) wet right to effect input right.
    pub const MINER: u16 = 1 << 4;
    /// Bit 3: External / Core 0-to-Core 1 dry left to core output left.
    pub const MSNDL: u16 = 1 << 3;
    /// Bit 2: External / Core 0-to-Core 1 dry right to core output right.
    pub const MSNDR: u16 = 1 << 2;
    /// Bit 1: External / Core 0-to-Core 1 wet left to effect input left.
    pub const MSNDEL: u16 = 1 << 1;
    /// Bit 0: External / Core 0-to-Core 1 wet right to effect input right.
    pub const MSNDER: u16 = 1;
    /// Default reset mask enabling all dry paths (`SINL|SINR|MINL|MINR|MSNDL|MSNDR`).
    pub const DEFAULT_DRY: u16 = 0x0FFC;
}

/// Bit masks for `ATTR` (`+0x19A`) and `STATX` (`+0x344`).
pub mod statx {
    /// Bits `0..=5`: status mirror of `ATTR` bits `0..=5` (audio enables + DMA mode).
    pub const ATTR_MODE_MASK: u16 = 0x003F;
    /// Bits `5..=4`: DMA transfer mode field (`0x00` stop, `0x10` manual write,
    /// `0x20` DMA write, `0x30` DMA read).
    pub const DMA_MODE_MASK: u16 = 0x0030;
    /// `ATTR` DMA write mode (`bits 5..=4 == 0b10`).
    pub const DMA_MODE_WRITE: u16 = 0x0020;
    /// `ATTR` DMA read mode (`bits 5..=4 == 0b11`).
    pub const DMA_MODE_READ: u16 = 0x0030;
    /// Bit 7: DMA transfer finished / DREQ ready (`1` when completed/ready).
    pub const DMA_READY: u16 = 0x0080;
    /// Bit 10: DMA busy (`0` when idle/completed).
    pub const DMA_BUSY: u16 = 0x0400;
}

/// Register offsets within one core bank (`0x000..0x400`) and global area (`0x760..0x76C`),
/// from [`BASE`] (ps2tek, "I/O Maps").
pub mod reg {
    /// `0x000..0x180`: 24 voices × 16 bytes of voice registers
    /// (`VOLL`, `VOLR`, `PITCH`, `ADSR1`, `ADSR2`, `ENVX`, `VOLXL`, `VOLXR`).
    pub const VOICE_REGS_END: u32 = 0x180;
    /// `0x180`: Pitch modulation enable low (voices 0-15).
    pub const PMON_LO: u32 = 0x180;
    /// `0x182`: Pitch modulation enable high (voices 16-23).
    pub const PMON_HI: u32 = 0x182;
    /// `0x184`: Noise enable low (voices 0-15).
    pub const NON_LO: u32 = 0x184;
    /// `0x186`: Noise enable high (voices 16-23).
    pub const NON_HI: u32 = 0x186;
    /// `0x188`: Voice Mix Left dry low (voices 0–15).
    pub const VMIXL_LO: u32 = 0x188;
    /// `0x18A`: Voice Mix Left dry high (voices 16–23).
    pub const VMIXL_HI: u32 = 0x18A;
    /// `0x18C`: Voice Mix Left wet low (voices 0–15).
    pub const VMIXEL_LO: u32 = 0x18C;
    /// `0x18E`: Voice Mix Left wet high (voices 16–23).
    pub const VMIXEL_HI: u32 = 0x18E;
    /// `0x190`: Voice Mix Right dry low (voices 0–15).
    pub const VMIXR_LO: u32 = 0x190;
    /// `0x192`: Voice Mix Right dry high (voices 16–23).
    pub const VMIXR_HI: u32 = 0x192;
    /// `0x194`: Voice Mix Right wet low (voices 0–15).
    pub const VMIXER_LO: u32 = 0x194;
    /// `0x196`: Voice Mix Right wet high (voices 16–23).
    pub const VMIXER_HI: u32 = 0x196;
    /// `0x198`: Core master mix control (`MMIX`).
    pub const MMIX: u32 = 0x198;
    /// `0x19A`: Core attributes (`ATTR`).
    pub const ATTR: u32 = 0x19A;
    /// `0x19C`: Interrupt address high (`IRQA` H).
    pub const IRQA_HI: u32 = 0x19C;
    /// `0x19E`: Interrupt address low (`IRQA` L).
    pub const IRQA_LO: u32 = 0x19E;
    /// `0x1A0`: Key ON low (voices 0–15).
    pub const KON_LO: u32 = 0x1A0;
    /// `0x1A2`: Key ON high (voices 16–23).
    pub const KON_HI: u32 = 0x1A2;
    /// `0x1A4`: Key OFF low (voices 0–15).
    pub const KOFF_LO: u32 = 0x1A4;
    /// `0x1A6`: Key OFF high (voices 16–23).
    pub const KOFF_HI: u32 = 0x1A6;
    /// `0x1A8`: DMA transfer address high (`TSA` H).
    pub const TSA_HI: u32 = 0x1A8;
    /// `0x1AA`: DMA transfer address low (`TSA` L).
    pub const TSA_LO: u32 = 0x1AA;
    /// `0x1AC`: Internal transfer FIFO (`DATA`).
    pub const DATA: u32 = 0x1AC;
    /// `0x1B0`: AutoDMA control/status (`SPU_ADMA_CTRL`).
    pub const ADMA_CTRL: u32 = 0x1B0;
    /// `0x1C0..0x2E0`: 24 voices × 12 bytes of start/loop/next H/L addresses.
    pub const VOICE_ADDRS_START: u32 = 0x1C0;
    /// End of voice address block (`0x2E0`).
    pub const VOICE_ADDRS_END: u32 = 0x2E0;
    /// `0x2E0`: Effect work area start address high (`ESA` H).
    pub const ESA_HI: u32 = 0x2E0;
    /// `0x2E2`: Effect work area start address low (`ESA` L).
    pub const ESA_LO: u32 = 0x2E2;
    /// `0x2E4..0x33E`: Per-core effect/reverb parameter registers and `EEA`
    /// (`0x33C`), 45 halfwords (observed read/written by retail `LIBSD`;
    /// exact bitfields and reverb DSP behavior are not known).
    pub const EFFECT_REGS_START: u32 = 0x2E4;
    /// End of per-core effect/reverb parameter block (`0x33E`, exclusive).
    pub const EFFECT_REGS_END: u32 = 0x33E;
    /// `0x340`: `ENDX` low (voices 0–15).
    pub const ENDX_LO: u32 = 0x340;
    /// `0x342`: `ENDX` high (voices 16–23).
    pub const ENDX_HI: u32 = 0x342;
    /// `0x344`: Status register (`STATX`).
    pub const STATX: u32 = 0x344;

    /// `0x760`: Core 0 Master Volume Left.
    pub const MVOL_L: u32 = 0x760;
    /// `0x762`: Core 0 Master Volume Right.
    pub const MVOL_R: u32 = 0x762;
    /// `0x764`: Core 0 Effect Volume Left.
    pub const EVOL_L: u32 = 0x764;
    /// `0x766`: Core 0 Effect Volume Right.
    pub const EVOL_R: u32 = 0x766;
    /// `0x768`: Core 0 External Input Volume Left.
    pub const AVOL_L: u32 = 0x768;
    /// `0x76A`: Core 0 External Input Volume Right.
    pub const AVOL_R: u32 = 0x76A;
    /// `0x76C`: Core 0 AutoDMA (`MEMIN`) Input Volume Left (`BVOL`).
    pub const BVOL_L: u32 = 0x76C;
    /// `0x76E`: Core 0 AutoDMA (`MEMIN`) Input Volume Right (`BVOL`).
    pub const BVOL_R: u32 = 0x76E;
    /// `0x770`: Core 0 Current Master Volume Left (`MVOLXL`).
    pub const MVOLX_L: u32 = 0x770;
    /// `0x772`: Core 0 Current Master Volume Right (`MVOLXR`).
    pub const MVOLX_R: u32 = 0x772;
    /// `0x774..0x788`: Core 0 effect/reverb filter coefficients (10 halfwords,
    /// observed written by retail `LIBSD`; exact semantics not known).
    pub const C0_EFFECT_COEFS_START: u32 = 0x774;
    /// End of Core 0 effect coefficient block (`0x788`, exclusive).
    pub const C0_EFFECT_COEFS_END: u32 = 0x788;
    /// `0x788`: Core 1 Master Volume Left.
    pub const C1_MVOL_L: u32 = 0x788;
    /// `0x78A`: Core 1 Master Volume Right.
    pub const C1_MVOL_R: u32 = 0x78A;
    /// `0x78C`: Core 1 Effect Volume Left.
    pub const C1_EVOL_L: u32 = 0x78C;
    /// `0x78E`: Core 1 Effect Volume Right.
    pub const C1_EVOL_R: u32 = 0x78E;
    /// `0x790`: Core 1 External (Core 0 output) Input Volume Left (`AVOL`).
    pub const C1_AVOL_L: u32 = 0x790;
    /// `0x792`: Core 1 External (Core 0 output) Input Volume Right (`AVOL`).
    pub const C1_AVOL_R: u32 = 0x792;
    /// `0x794`: Core 1 AutoDMA (`MEMIN`) Input Volume Left (`BVOL`).
    pub const C1_BVOL_L: u32 = 0x794;
    /// `0x796`: Core 1 AutoDMA (`MEMIN`) Input Volume Right (`BVOL`).
    pub const C1_BVOL_R: u32 = 0x796;
    /// `0x798`: Core 1 Current Master Volume Left (`MVOLXL`).
    pub const C1_MVOLX_L: u32 = 0x798;
    /// `0x79A`: Core 1 Current Master Volume Right (`MVOLXR`).
    pub const C1_MVOLX_R: u32 = 0x79A;
    /// `0x79C..0x7B0`: Core 1 effect/reverb filter coefficients (10 halfwords,
    /// observed written by retail `LIBSD`; exact semantics not known).
    pub const C1_EFFECT_COEFS_START: u32 = 0x79C;
    /// End of Core 1 effect coefficient block (`0x7B0`, exclusive).
    pub const C1_EFFECT_COEFS_END: u32 = 0x7B0;
    /// `0x7C0..0x7D0`: Global SPDIF/control registers (8 halfwords, observed
    /// read/written by retail `LIBSD`; exact hardware bitfields not known).
    pub const SPDIF_START: u32 = 0x7C0;
    /// End of global SPDIF/control register block (`0x7D0`, exclusive).
    pub const SPDIF_END: u32 = 0x7D0;
}

/// Capacity of the fixed stereo output ring buffer in `i16` samples (2,048 stereo frames).
pub const SAMPLE_RING_CAPACITY: usize = 4096;

/// Sony PlayStation SPU/SPU2 ADPCM positive filter coefficients (`f0 / 64`).
const ADPCM_F0: [i32; 5] = [0, 60, 115, 98, 122];
/// Sony PlayStation SPU/SPU2 ADPCM negative filter coefficients (`f1 / 64`).
const ADPCM_F1: [i32; 5] = [0, 0, -52, -55, -60];

/// ADSR envelope phase for one SPU2 voice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AdsrPhase {
    /// Voice is silent / inactive.
    #[default]
    Off,
    /// Rising from `0` toward `0x7FFF`.
    Attack,
    /// Exponentially falling from `0x7FFF` toward the sustain level.
    Decay,
    /// Holding or ramping at sustain rate.
    Sustain,
    /// Keyed off; falling toward `0`.
    Release,
}

state_enum!(AdsrPhase { Off, Attack, Decay, Sustain, Release });

/// Per-voice BRR ADPCM decoder, pitch phase, and ADSR envelope state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoiceState {
    /// Current ADSR envelope phase (`Off` means voice is inactive).
    pub phase: AdsrPhase,
    /// Current 15-bit ADSR envelope level (`0..=0x7FFF`).
    pub env: i32,
    /// Sample countdown until the next ADSR step when rate shift > 11.
    pub env_wait: u32,
    /// Fractional 4.12 pitch counter (`bits 16..12 = sample index 0..28`, `bits 11..0 = frac`).
    pub pitch_counter: u32,
    /// Decoded 28 signed 16-bit PCM samples of the current 16-byte BRR block.
    pub samples: [i16; 28],
    /// Last decoded sample of the previous block (for boundary interpolation).
    pub prev_sample: i16,
    /// Previous decoded ADPCM sample `s[n-1]` (predictor history).
    pub old: i16,
    /// Second previous decoded ADPCM sample `s[n-2]` (predictor history).
    pub older: i16,
    /// Flags byte of the currently loaded 16-byte BRR block.
    pub block_flags: u8,
    /// Whether the current BRR block at `NAX` has been decoded into `samples`.
    pub block_loaded: bool,
}

state_struct!(VoiceState {
    phase,
    env,
    env_wait,
    pitch_counter,
    samples,
    prev_sample,
    old,
    older,
    block_flags,
    block_loaded,
});

impl VoiceState {
    /// Resets voice playback state on Key ON (`KON`).
    fn key_on(&mut self) {
        self.phase = AdsrPhase::Attack;
        self.env = 0;
        self.env_wait = 0;
        self.pitch_counter = 0;
        self.samples = [0; 28];
        self.prev_sample = 0;
        self.old = 0;
        self.older = 0;
        self.block_flags = 0;
        self.block_loaded = false;
    }

    /// Advances the 15-bit ADSR envelope by one 48 kHz sample period.
    fn step_adsr(&mut self, adsr1: u16, adsr2: u16) {
        if self.phase == AdsrPhase::Off {
            self.env = 0;
            return;
        }
        if self.env_wait > 0 {
            self.env_wait -= 1;
            return;
        }

        let (rate, decreasing, exponential) = match self.phase {
            AdsrPhase::Off => return,
            AdsrPhase::Attack => {
                let am = (adsr1 & 0x8000) != 0;
                let ar = ((adsr1 >> 8) & 0x7F) as u32;
                (ar, false, am)
            }
            AdsrPhase::Decay => {
                let dr = ((adsr1 >> 4) & 0x0F) as u32;
                (dr << 2, true, true)
            }
            AdsrPhase::Sustain => {
                let sm = (adsr2 & 0x8000) != 0;
                let sd = (adsr2 & 0x4000) != 0;
                let sr = ((adsr2 >> 6) & 0x7F) as u32;
                if sr == 0x7F {
                    return; // Infinite sustain hold
                }
                (sr, sd, sm)
            }
            AdsrPhase::Release => {
                let rm = (adsr2 & 0x0020) != 0;
                let rr = (adsr2 & 0x001F) as u32;
                (rr << 2, true, rm)
            }
        };

        let shift = rate >> 2;
        let base_step = if decreasing { -(8 - (rate & 3) as i32) } else { 7 - (rate & 3) as i32 };

        let mut step = if shift <= 11 { base_step << (11 - shift) } else { base_step };
        let mut wait = if shift > 11 { (1u32 << (shift - 11).min(20)) - 1 } else { 0 };

        if exponential {
            if decreasing {
                step = (step * self.env) >> 15;
                if step == 0 {
                    step = -1;
                }
            } else if self.env >= 0x6000 {
                if shift < 10 {
                    step >>= 2;
                    if step == 0 {
                        step = 1;
                    }
                } else {
                    wait = wait.saturating_mul(4).saturating_add(3);
                }
            }
        }

        self.env_wait = wait;
        self.env = (self.env + step).clamp(0, 0x7FFF);

        match self.phase {
            AdsrPhase::Attack if self.env >= 0x7FFF => {
                self.env = 0x7FFF;
                self.phase = AdsrPhase::Decay;
                self.env_wait = 0;
            }
            AdsrPhase::Decay => {
                let sl = i32::from(adsr1 & 0x0F);
                let sustain_level = (((sl + 1) << 11) - 1).min(0x7FFF);
                if self.env <= sustain_level {
                    self.phase = AdsrPhase::Sustain;
                    self.env_wait = 0;
                }
            }
            AdsrPhase::Release if self.env <= 0 => {
                self.env = 0;
                self.phase = AdsrPhase::Off;
                self.env_wait = 0;
            }
            _ => {}
        }
    }
}

/// Converts a direct (non-sweep, bit 15 == 0) 15-bit SPU2 volume register
/// (`VOLL`/`VOLR`/`MVOL`) into its 16-bit signed current-level representation.
#[inline]
const fn direct_volx(reg: u16) -> u16 {
    reg << 1
}

/// Steps one 15-bit SPU2 volume register (`VOLL`/`VOLR`/`MVOL`) by one sample
/// tick, updating its current volume (`VOLX`/`MVOLX`) and returning the signed
/// 16-bit scale in `-32768..=32767`.
#[inline]
fn step_volume_sweep(reg: u16, cur_volx: &mut u16, sample_tick: u64) -> i32 {
    if (reg & 0x8000) == 0 {
        let v = direct_volx(reg);
        *cur_volx = v;
        return i32::from(v as i16);
    }

    let exponential = (reg & 0x4000) != 0;
    let decreasing = (reg & 0x2000) != 0;
    let negative_phase = (reg & 0x1000) != 0;
    let rate = u32::from(reg & 0x007F);
    let shift = rate >> 2;

    let mut cur = i32::from(*cur_volx as i16);
    let base_step = if decreasing { -(8 - (rate & 3) as i32) } else { 7 - (rate & 3) as i32 };
    let mut step = if shift <= 11 { base_step << (11 - shift) } else { base_step };
    let mut period = if shift > 11 { 1u64 << (shift - 11).min(20) } else { 1u64 };

    if exponential {
        if decreasing {
            step = (step * cur.abs()) >> 15;
            if step == 0 {
                step = -1;
            }
        } else if cur.abs() >= 0x6000 {
            if shift < 10 {
                step >>= 2;
                if step == 0 {
                    step = 1;
                }
            } else {
                period = period.saturating_mul(4);
            }
        }
    }

    if (sample_tick & (period - 1)) == 0 {
        if decreasing {
            if cur > 0 {
                cur = (cur + step).max(0);
            } else if cur < 0 {
                cur = (cur - step).min(0);
            }
        } else if negative_phase {
            cur = (cur - step).max(i32::from(i16::MIN));
        } else {
            cur = (cur + step).min(i32::from(i16::MAX));
        }
        *cur_volx = (cur as i16) as u16;
    }

    cur
}

/// State of one SPU2 core (Core 0 or Core 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Core {
    /// Raw 16-byte register block for each of the 24 voices (`+0x000..0x180`).
    /// Exact bitfield meanings are not documented in ps2tek (`docs/hw/spu2.md`).
    pub voice_regs: [[u16; 8]; VOICES_PER_CORE],
    /// Three 32-bit (H/L) halfword addresses (start, loop, next) per voice (`+0x1C0..0x2E0`).
    pub voice_addrs: [[u32; 3]; VOICES_PER_CORE],
    /// Key ON bitmask for voices 0–23 (`+0x190`).
    pub kon: u32,
    /// Key OFF bitmask for voices 0–23 (`+0x194`).
    pub koff: u32,
    /// Core attributes (`+0x19A`).
    pub attr: u16,
    /// Interrupt halfword address (`+0x19C` H / `+0x19E` L).
    pub irqa: u32,
    /// Normal DMA / FIFO transfer halfword address (`+0x1A8` H / `+0x1AA` L).
    pub tsa: u32,
    /// AutoDMA control/status (`+0x1B0`).
    pub adma_ctrl: u16,
    /// Voice end flags (`+0x340`).
    pub endx: u32,
    /// Status register (`+0x344`).
    pub statx: u16,
    /// Active `MEMIN` buffer being read by the mixer (`0` or `1`).
    pub adma_read_buf: u8,
    /// Sample index within the active `MEMIN` read buffer (`0..256`).
    pub adma_read_pos: u16,
    /// `MEMIN` buffer currently being filled by AutoDMA (`0` or `1`).
    pub adma_write_buf: u8,
    /// Halfword index within the current 512-halfword (1,024-byte) AutoDMA block (`0..512`).
    pub adma_write_pos: u16,
    /// Whether each of the two double buffers has been filled and is ready for playback.
    pub adma_buf_ready: [bool; 2],
    /// Valid sample count in each double buffer (supports partial blocks `< 1024` bytes,
    /// ps2tek "SPU2 AutoDMA").
    pub adma_buf_samples: [u16; 2],
    /// Dry left voice mix enable bitmask (`+0x188`/`+0x18A`).
    pub vmixl: u32,
    /// Wet left voice mix enable bitmask (`+0x18C`/`+0x18E`).
    pub vmixel: u32,
    /// Dry right voice mix enable bitmask (`+0x190`/`+0x192`).
    pub vmixr: u32,
    /// Wet right voice mix enable bitmask (`+0x194`/`+0x196`).
    pub vmixer: u32,
    /// Master mix enable register (`+0x198`).
    pub mmix: u16,
    /// Pitch modulation enable bitmask (`+0x180`/`+0x182`).
    pub pmon: u32,
    /// Noise enable bitmask (`+0x184`/`+0x186`).
    pub non: u32,
    /// Effect work area start halfword address (`+0x2E0` H / `+0x2E2` L).
    pub esa: u32,
    /// Per-core effect/reverb parameter registers and `EEA` (`+0x2E4..=0x33C`,
    /// 45 halfwords, stored for readback; exact bitfields not known).
    pub effect_regs: [u16; 45],
    /// Per-core effect/reverb filter coefficients (`0x774..=0x786` for Core 0,
    /// `0x79C..=0x7AE` for Core 1; exact semantics not known).
    pub effect_coefs: [u16; 10],
    /// Bitmask of voices currently active (`phase != AdsrPhase::Off`).
    pub active_voices: u32,
    /// Per-voice BRR ADPCM decoder and ADSR envelope runtime state.
    pub voices: [VoiceState; VOICES_PER_CORE],
}

impl Default for Core {
    fn default() -> Self {
        Self {
            voice_regs: [[0; 8]; VOICES_PER_CORE],
            voice_addrs: [[0; 3]; VOICES_PER_CORE],
            kon: 0,
            koff: 0,
            attr: attr::ENABLE_UNMUTE,
            irqa: 0,
            tsa: 0,
            adma_ctrl: 0,
            endx: 0,
            statx: 0,
            adma_read_buf: 0,
            adma_read_pos: 0,
            adma_write_buf: 0,
            adma_write_pos: 0,
            adma_buf_ready: [false; 2],
            adma_buf_samples: [0; 2],
            vmixl: 0x00FF_FFFF,
            vmixel: 0,
            vmixr: 0x00FF_FFFF,
            vmixer: 0,
            mmix: mmix::DEFAULT_DRY,
            pmon: 0,
            non: 0,
            esa: 0,
            effect_regs: [0; 45],
            effect_coefs: [0; 10],
            active_voices: 0,
            voices: [VoiceState::default(); VOICES_PER_CORE],
        }
    }
}

state_struct!(Core {
    voice_regs,
    voice_addrs,
    kon,
    koff,
    attr,
    irqa,
    tsa,
    adma_ctrl,
    endx,
    statx,
    adma_read_buf,
    adma_read_pos,
    adma_write_buf,
    adma_write_pos,
    adma_buf_ready,
    adma_buf_samples,
    vmixl,
    vmixel,
    vmixr,
    vmixer,
    mmix,
    pmon,
    non,
    esa,
    effect_regs,
    effect_coefs,
    active_voices,
    voices,
});

impl Core {
    /// Returns whether AutoDMA write streaming is active for this core index (`0` or `1`).
    ///
    /// ps2tek ("SPU2 AutoDMA"): bit 0 controls Core 0 (no effect on Core 1); bit 1 controls Core 1
    /// (no effect on Core 0).
    #[must_use]
    pub const fn adma_write_active(&self, core_idx: usize) -> bool {
        let mask = if core_idx == 0 { adma_ctrl::CORE0_WRITE } else { adma_ctrl::CORE1_WRITE };
        (self.adma_ctrl & mask) != 0
    }

    /// Returns whether AutoDMA needs the IOP DMAC to fill its write buffer.
    #[must_use]
    pub const fn adma_needs_data(&self, core_idx: usize) -> bool {
        self.adma_write_active(core_idx) && !self.adma_buf_ready[(self.adma_write_buf & 1) as usize]
    }
}

/// SPU2's plain-data state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spu2 {
    /// The EE cycle SPU2 has caught up to.
    pub at: Cycle,
    /// Sound memory (2 MB when constructed via [`Spu2::new`]).
    pub ram: Vec<u8>,
    /// Core 0 and Core 1 states.
    pub cores: [Core; CORES],
    /// Global master volume left (`1F900760h`).
    pub mvol_l: u16,
    /// Global master volume right (`1F900762h`).
    pub mvol_r: u16,
    /// Global effect volume left (`1F900764h`).
    pub evol_l: u16,
    /// Global effect volume right (`1F900766h`).
    pub evol_r: u16,
    /// Core 0 external input volume left (`1F900768h`).
    pub avol_l: u16,
    /// Core 0 external input volume right (`1F90076Ah`).
    pub avol_r: u16,
    /// Core 0 AutoDMA (`MEMIN`) input volume left (`1F90076Ch`).
    pub bvol_l: u16,
    /// Core 0 AutoDMA (`MEMIN`) input volume right (`1F90076Eh`).
    pub bvol_r: u16,
    /// Core 0 current master volume left (`1F900770h`).
    pub mvolx_l: u16,
    /// Core 0 current master volume right (`1F900772h`).
    pub mvolx_r: u16,
    /// Core 1 master volume left (`1F900788h`).
    pub c1_mvol_l: u16,
    /// Core 1 master volume right (`1F90078Ah`).
    pub c1_mvol_r: u16,
    /// Core 1 effect volume left (`1F90078Ch`).
    pub c1_evol_l: u16,
    /// Core 1 effect volume right (`1F90078Eh`).
    pub c1_evol_r: u16,
    /// Core 1 external (Core 0 output) input volume left (`1F900790h`).
    pub c1_avol_l: u16,
    /// Core 1 external (Core 0 output) input volume right (`1F900792h`).
    pub c1_avol_r: u16,
    /// Core 1 AutoDMA (`MEMIN`) input volume left (`1F900794h`).
    pub c1_bvol_l: u16,
    /// Core 1 AutoDMA (`MEMIN`) input volume right (`1F900796h`).
    pub c1_bvol_r: u16,
    /// Core 1 current master volume left (`1F900798h`).
    pub c1_mvolx_l: u16,
    /// Core 1 current master volume right (`1F90079Ah`).
    pub c1_mvolx_r: u16,
    /// Global SPDIF/control registers (`1F9007C0h..=1F9007CEh`, 8 halfwords,
    /// stored for readback; exact hardware bitfields not known).
    pub spdif_regs: [u16; 8],
    /// Whether SPU2 runs at PlayStation mode's 44.1 kHz (`true`) or PS2's 48 kHz (`false`).
    /// Note: ps2tek does not document which register bit switches this mode.
    pub ps1_mode: bool,
    /// Total sample periods processed in the active sample domain.
    pub samples_done: u64,
    /// Pending IOP interrupt lines (`Lines` raw bitmask).
    pub irq_lines: u32,
    /// Fixed-size interleaved stereo (`[L, R, ...]`) output ring buffer (no runtime allocation).
    pub sample_ring: [i16; SAMPLE_RING_CAPACITY],
    /// Read cursor in `sample_ring` (in `i16` elements, always even).
    pub sample_head: u16,
    /// Number of buffered `i16` elements in `sample_ring` (always even).
    pub sample_len: u16,
}

impl Default for Spu2 {
    fn default() -> Self {
        Self {
            at: 0,
            ram: Vec::new(),
            cores: [Core::default(), Core::default()],
            mvol_l: 0x3FFF,
            mvol_r: 0x3FFF,
            evol_l: 0,
            evol_r: 0,
            avol_l: 0x7FFF,
            avol_r: 0x7FFF,
            bvol_l: 0x7FFF,
            bvol_r: 0x7FFF,
            mvolx_l: direct_volx(0x3FFF),
            mvolx_r: direct_volx(0x3FFF),
            c1_mvol_l: 0x3FFF,
            c1_mvol_r: 0x3FFF,
            c1_evol_l: 0,
            c1_evol_r: 0,
            c1_avol_l: 0x7FFF,
            c1_avol_r: 0x7FFF,
            c1_bvol_l: 0x7FFF,
            c1_bvol_r: 0x7FFF,
            c1_mvolx_l: direct_volx(0x3FFF),
            c1_mvolx_r: direct_volx(0x3FFF),
            spdif_regs: [0; 8],
            ps1_mode: false,
            samples_done: 0,
            irq_lines: 0,
            sample_ring: [0; SAMPLE_RING_CAPACITY],
            sample_head: 0,
            sample_len: 0,
        }
    }
}

state_struct!(Spu2 {
    at,
    ram,
    cores,
    mvol_l,
    mvol_r,
    evol_l,
    evol_r,
    avol_l,
    avol_r,
    bvol_l,
    bvol_r,
    mvolx_l,
    mvolx_r,
    c1_mvol_l,
    c1_mvol_r,
    c1_evol_l,
    c1_evol_r,
    c1_avol_l,
    c1_avol_r,
    c1_bvol_l,
    c1_bvol_r,
    c1_mvolx_l,
    c1_mvolx_r,
    spdif_regs,
    ps1_mode,
    samples_done,
    irq_lines,
    sample_ring,
    sample_head,
    sample_len,
});

impl Spu2 {
    /// Creates an SPU2 instance with its full 2 MB sound memory pre-allocated.
    #[must_use]
    pub fn new() -> Self {
        Self { ram: vec![0; RAM_LEN], ..Self::default() }
    }

    /// Saves or loads SPU2's section (`v5` current; `v1`..=`v4` load with defaults).
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, version| match version {
            VERSION => io.io(self),
            4 => {
                io.io(&mut self.at);
                io.io(&mut self.ram);
                for c in &mut self.cores {
                    io.io(&mut c.voice_regs);
                    io.io(&mut c.voice_addrs);
                    io.io(&mut c.kon);
                    io.io(&mut c.koff);
                    io.io(&mut c.attr);
                    io.io(&mut c.irqa);
                    io.io(&mut c.tsa);
                    io.io(&mut c.adma_ctrl);
                    io.io(&mut c.endx);
                    io.io(&mut c.statx);
                    io.io(&mut c.adma_read_buf);
                    io.io(&mut c.adma_read_pos);
                    io.io(&mut c.adma_write_buf);
                    io.io(&mut c.adma_write_pos);
                    io.io(&mut c.adma_buf_ready);
                    io.io(&mut c.adma_buf_samples);
                    io.io(&mut c.vmixl);
                    io.io(&mut c.vmixel);
                    io.io(&mut c.vmixr);
                    io.io(&mut c.vmixer);
                    io.io(&mut c.mmix);
                    io.io(&mut c.pmon);
                    io.io(&mut c.non);
                    io.io(&mut c.esa);
                    c.effect_regs = [0; 45];
                    c.effect_coefs = [0; 10];
                    io.io(&mut c.active_voices);
                    io.io(&mut c.voices);
                }
                io.io(&mut self.mvol_l);
                io.io(&mut self.mvol_r);
                io.io(&mut self.evol_l);
                io.io(&mut self.evol_r);
                io.io(&mut self.avol_l);
                io.io(&mut self.avol_r);
                io.io(&mut self.bvol_l);
                io.io(&mut self.bvol_r);
                io.io(&mut self.mvolx_l);
                io.io(&mut self.mvolx_r);
                io.io(&mut self.c1_mvol_l);
                io.io(&mut self.c1_mvol_r);
                io.io(&mut self.c1_evol_l);
                io.io(&mut self.c1_evol_r);
                io.io(&mut self.c1_avol_l);
                io.io(&mut self.c1_avol_r);
                io.io(&mut self.c1_bvol_l);
                io.io(&mut self.c1_bvol_r);
                io.io(&mut self.c1_mvolx_l);
                io.io(&mut self.c1_mvolx_r);
                self.spdif_regs = [0; 8];
                io.io(&mut self.ps1_mode);
                io.io(&mut self.samples_done);
                io.io(&mut self.irq_lines);
                io.io(&mut self.sample_ring);
                io.io(&mut self.sample_head);
                io.io(&mut self.sample_len);
            }
            3 => {
                io.io(&mut self.at);
                io.io(&mut self.ram);
                for c in &mut self.cores {
                    io.io(&mut c.voice_regs);
                    io.io(&mut c.voice_addrs);
                    io.io(&mut c.kon);
                    io.io(&mut c.koff);
                    io.io(&mut c.attr);
                    io.io(&mut c.irqa);
                    io.io(&mut c.tsa);
                    io.io(&mut c.adma_ctrl);
                    io.io(&mut c.endx);
                    io.io(&mut c.statx);
                    io.io(&mut c.adma_read_buf);
                    io.io(&mut c.adma_read_pos);
                    io.io(&mut c.adma_write_buf);
                    io.io(&mut c.adma_write_pos);
                    io.io(&mut c.adma_buf_ready);
                    io.io(&mut c.adma_buf_samples);
                    io.io(&mut c.vmixl);
                    io.io(&mut c.vmixel);
                    io.io(&mut c.vmixr);
                    io.io(&mut c.vmixer);
                    io.io(&mut c.mmix);
                    c.pmon = 0;
                    c.non = 0;
                    c.esa = 0;
                    c.effect_regs = [0; 45];
                    c.effect_coefs = [0; 10];
                    io.io(&mut c.active_voices);
                    io.io(&mut c.voices);
                }
                io.io(&mut self.mvol_l);
                io.io(&mut self.mvol_r);
                io.io(&mut self.evol_l);
                io.io(&mut self.evol_r);
                io.io(&mut self.avol_l);
                io.io(&mut self.avol_r);
                io.io(&mut self.bvol_l);
                io.io(&mut self.bvol_r);
                io.io(&mut self.mvolx_l);
                io.io(&mut self.mvolx_r);
                io.io(&mut self.c1_mvol_l);
                io.io(&mut self.c1_mvol_r);
                io.io(&mut self.c1_evol_l);
                io.io(&mut self.c1_evol_r);
                io.io(&mut self.c1_avol_l);
                io.io(&mut self.c1_avol_r);
                io.io(&mut self.c1_bvol_l);
                io.io(&mut self.c1_bvol_r);
                io.io(&mut self.c1_mvolx_l);
                io.io(&mut self.c1_mvolx_r);
                self.spdif_regs = [0; 8];
                io.io(&mut self.ps1_mode);
                io.io(&mut self.samples_done);
                io.io(&mut self.irq_lines);
                io.io(&mut self.sample_ring);
                io.io(&mut self.sample_head);
                io.io(&mut self.sample_len);
            }
            2 => {
                io.io(&mut self.at);
                io.io(&mut self.ram);
                for c in &mut self.cores {
                    io.io(&mut c.voice_regs);
                    io.io(&mut c.voice_addrs);
                    io.io(&mut c.kon);
                    io.io(&mut c.koff);
                    io.io(&mut c.attr);
                    io.io(&mut c.irqa);
                    io.io(&mut c.tsa);
                    io.io(&mut c.adma_ctrl);
                    io.io(&mut c.endx);
                    io.io(&mut c.statx);
                    io.io(&mut c.adma_read_buf);
                    io.io(&mut c.adma_read_pos);
                    io.io(&mut c.adma_write_buf);
                    io.io(&mut c.adma_write_pos);
                    io.io(&mut c.adma_buf_ready);
                    io.io(&mut c.adma_buf_samples);
                    io.io(&mut c.vmixl);
                    io.io(&mut c.vmixel);
                    io.io(&mut c.vmixr);
                    io.io(&mut c.vmixer);
                    io.io(&mut c.mmix);
                    c.pmon = 0;
                    c.non = 0;
                    c.esa = 0;
                    c.effect_regs = [0; 45];
                    c.effect_coefs = [0; 10];
                    io.io(&mut c.active_voices);
                    io.io(&mut c.voices);
                }
                io.io(&mut self.mvol_l);
                io.io(&mut self.mvol_r);
                io.io(&mut self.evol_l);
                io.io(&mut self.evol_r);
                io.io(&mut self.avol_l);
                io.io(&mut self.avol_r);
                io.io(&mut self.c1_mvol_l);
                io.io(&mut self.c1_mvol_r);
                io.io(&mut self.c1_evol_l);
                io.io(&mut self.c1_evol_r);
                io.io(&mut self.c1_avol_l);
                io.io(&mut self.c1_avol_r);
                self.bvol_l = 0x7FFF;
                self.bvol_r = 0x7FFF;
                self.c1_bvol_l = 0x7FFF;
                self.c1_bvol_r = 0x7FFF;
                self.mvolx_l = if (self.mvol_l & 0x8000) == 0 {
                    direct_volx(self.mvol_l)
                } else {
                    direct_volx(0x3FFF)
                };
                self.mvolx_r = if (self.mvol_r & 0x8000) == 0 {
                    direct_volx(self.mvol_r)
                } else {
                    direct_volx(0x3FFF)
                };
                self.c1_mvolx_l = if (self.c1_mvol_l & 0x8000) == 0 {
                    direct_volx(self.c1_mvol_l)
                } else {
                    direct_volx(0x3FFF)
                };
                self.c1_mvolx_r = if (self.c1_mvol_r & 0x8000) == 0 {
                    direct_volx(self.c1_mvol_r)
                } else {
                    direct_volx(0x3FFF)
                };
                self.spdif_regs = [0; 8];
                for c in &mut self.cores {
                    for regs in &mut c.voice_regs {
                        if (regs[0] & 0x8000) == 0 {
                            regs[6] = direct_volx(regs[0]);
                        }
                        if (regs[1] & 0x8000) == 0 {
                            regs[7] = direct_volx(regs[1]);
                        }
                    }
                }
                io.io(&mut self.ps1_mode);
                io.io(&mut self.samples_done);
                io.io(&mut self.irq_lines);
                io.io(&mut self.sample_ring);
                io.io(&mut self.sample_head);
                io.io(&mut self.sample_len);
            }
            1 => {
                io.io(&mut self.at);
                io.io(&mut self.ram);
                for c in &mut self.cores {
                    io.io(&mut c.voice_regs);
                    io.io(&mut c.voice_addrs);
                    io.io(&mut c.kon);
                    io.io(&mut c.koff);
                    io.io(&mut c.attr);
                    io.io(&mut c.irqa);
                    io.io(&mut c.tsa);
                    io.io(&mut c.adma_ctrl);
                    io.io(&mut c.endx);
                    io.io(&mut c.statx);
                    io.io(&mut c.adma_read_buf);
                    io.io(&mut c.adma_read_pos);
                    io.io(&mut c.adma_write_buf);
                    io.io(&mut c.adma_write_pos);
                    io.io(&mut c.adma_buf_ready);
                    io.io(&mut c.adma_buf_samples);
                    c.vmixl = 0x00FF_FFFF;
                    c.vmixel = 0;
                    c.vmixr = 0x00FF_FFFF;
                    c.vmixer = 0;
                    c.mmix = mmix::DEFAULT_DRY;
                    c.pmon = 0;
                    c.non = 0;
                    c.esa = 0;
                    c.effect_regs = [0; 45];
                    c.effect_coefs = [0; 10];
                    c.active_voices = 0;
                    c.voices = [VoiceState::default(); VOICES_PER_CORE];
                }
                io.io(&mut self.mvol_l);
                io.io(&mut self.mvol_r);
                io.io(&mut self.evol_l);
                io.io(&mut self.evol_r);
                io.io(&mut self.avol_l);
                io.io(&mut self.avol_r);
                self.bvol_l = 0x7FFF;
                self.bvol_r = 0x7FFF;
                self.mvolx_l = direct_volx(self.mvol_l & 0x7FFF);
                self.mvolx_r = direct_volx(self.mvol_r & 0x7FFF);
                self.c1_mvol_l = self.mvol_l;
                self.c1_mvol_r = self.mvol_r;
                self.c1_evol_l = 0;
                self.c1_evol_r = 0;
                self.c1_avol_l = 0x7FFF;
                self.c1_avol_r = 0x7FFF;
                self.c1_bvol_l = 0x7FFF;
                self.c1_bvol_r = 0x7FFF;
                self.c1_mvolx_l = self.mvolx_l;
                self.c1_mvolx_r = self.mvolx_r;
                self.spdif_regs = [0; 8];
                io.io(&mut self.ps1_mode);
                io.io(&mut self.samples_done);
                io.io(&mut self.irq_lines);
                io.io(&mut self.sample_ring);
                io.io(&mut self.sample_head);
                io.io(&mut self.sample_len);
            }
            _ => io.fail(format!("unsupported SPU2 section version {version}")),
        });
        if io.loading() && io.failed().is_none() {
            self.normalize_after_load();
        }
    }

    /// Clamps loaded ring/ADMA indices and addresses so a damaged savestate cannot panic.
    fn normalize_after_load(&mut self) {
        self.sample_head = (usize::from(self.sample_head) % SAMPLE_RING_CAPACITY) as u16 & !1;
        self.sample_len = self.sample_len.min(SAMPLE_RING_CAPACITY as u16) & !1;
        for core in &mut self.cores {
            core.adma_read_buf &= 1;
            core.adma_read_pos = core.adma_read_pos.min((ADMA_BLOCK_SAMPLES - 1) as u16);
            core.adma_write_buf &= 1;
            core.adma_write_pos = core.adma_write_pos.min((ADMA_BLOCK_SAMPLES * 2 - 2) as u16) & !1;
            core.adma_buf_samples[0] = core.adma_buf_samples[0].min(ADMA_BLOCK_SAMPLES as u16);
            core.adma_buf_samples[1] = core.adma_buf_samples[1].min(ADMA_BLOCK_SAMPLES as u16);
            core.irqa &= RAM_HALFWORDS - 1;
            core.tsa &= RAM_HALFWORDS - 1;
            core.pmon &= 0x00FF_FFFF;
            core.non &= 0x00FF_FFFF;
            core.esa &= RAM_HALFWORDS - 1;
            let mut active = 0u32;
            for (v, vs) in core.voices.iter_mut().enumerate() {
                vs.env = vs.env.clamp(0, 0x7FFF);
                if (vs.pitch_counter >> 12) >= 28 {
                    vs.pitch_counter = 0;
                }
                if vs.phase != AdsrPhase::Off {
                    active |= 1u32 << v;
                }
            }
            core.active_voices = active;
        }
    }

    /// Returns the active sample clock domain (48 kHz in PS2 mode, 44.1 kHz in PS1 mode).
    #[must_use]
    pub const fn sample_domain(&self) -> Domain {
        if self.ps1_mode { SAMPLE_DOMAIN_PS1 } else { SAMPLE_DOMAIN }
    }

    /// Takes and clears any pending interrupt lines raised by SPU2.
    #[must_use]
    pub fn take_irqs(&mut self) -> Lines {
        let mut lines = Lines(self.irq_lines);
        let taken = lines.take();
        self.irq_lines = lines.0;
        Lines(taken)
    }

    /// Returns an [`IopDmaPeer`] adapter for `core` (`0` = IOP channel 4, `1` = IOP channel 7).
    pub fn core_dma(&mut self, core: usize) -> CoreDma<'_> {
        CoreDma { spu2: self, core: core.min(1) }
    }

    /// Drains up to `out.len()` interleaved stereo `i16` samples (`L, R, ...`) from the output
    /// ring buffer without allocating.
    pub fn drain_samples(&mut self, out: &mut [i16]) -> usize {
        let count = out.len().min(usize::from(self.sample_len)) & !1;
        if count == 0 {
            return 0;
        }
        let head = usize::from(self.sample_head);
        let first = count.min(SAMPLE_RING_CAPACITY - head);
        out[..first].copy_from_slice(&self.sample_ring[head..head + first]);
        let second = count - first;
        if second > 0 {
            out[first..count].copy_from_slice(&self.sample_ring[..second]);
        }
        self.sample_head = ((head + count) & (SAMPLE_RING_CAPACITY - 1)) as u16;
        self.sample_len -= count as u16;
        count
    }

    /// Raises [`IopIrq::Spu2`] if `halfword_addr` matches either core's `IRQA`
    /// while that core's `ATTR` bit 6 ([`attr::IRQ_ENABLE`]) is set.
    fn check_irqa(&mut self, halfword_addr: u32) {
        let masked = halfword_addr & (RAM_HALFWORDS - 1);
        for core in &self.cores {
            if (core.attr & attr::IRQ_ENABLE) != 0 && (core.irqa & (RAM_HALFWORDS - 1)) == masked {
                let mut lines = Lines(self.irq_lines);
                lines.raise_iop(IopIrq::Spu2);
                self.irq_lines = lines.0;
            }
        }
    }

    /// Raises [`IopIrq::Spu2`] if any address in `[start_hw, start_hw + len_hw)` matches
    /// either core's `IRQA` while that core's `ATTR` bit 6 ([`attr::IRQ_ENABLE`]) is set
    /// (caller guarantees `start_hw + len_hw <= RAM_HALFWORDS`).
    #[inline]
    fn check_irqa_range(&mut self, start_hw: u32, len_hw: u32) {
        let end_hw = start_hw + len_hw;
        for core in &self.cores {
            if (core.attr & attr::IRQ_ENABLE) != 0 {
                let irqa = core.irqa & (RAM_HALFWORDS - 1);
                if irqa >= start_hw && irqa < end_hw {
                    let mut lines = Lines(self.irq_lines);
                    lines.raise_iop(IopIrq::Spu2);
                    self.irq_lines = lines.0;
                }
            }
        }
    }

    /// Raises [`IopIrq::Spu2`] if any address in `[start_hw, start_hw + len_hw)` matches
    /// either core's `IRQA`, wrapping modulo [`RAM_HALFWORDS`].
    #[inline]
    fn check_irqa_range_wrap(&mut self, start_hw: u32, len_hw: u32) {
        let start = start_hw & (RAM_HALFWORDS - 1);
        let first = len_hw.min(RAM_HALFWORDS - start);
        self.check_irqa_range(start, first);
        let rem = len_hw - first;
        if rem > 0 {
            self.check_irqa_range(0, rem);
        }
    }

    /// Reads one 16-bit halfword from sound RAM at halfword address `addr` and checks `IRQA`.
    pub fn read_ram16(&mut self, halfword_addr: u32) -> u16 {
        let masked = halfword_addr & (RAM_HALFWORDS - 1);
        self.check_irqa(masked);
        let byte_addr = (masked as usize) * 2;
        if byte_addr.checked_add(1).is_some_and(|end| end < self.ram.len()) {
            u16::from_le_bytes([self.ram[byte_addr], self.ram[byte_addr + 1]])
        } else {
            0
        }
    }

    /// Writes one 16-bit halfword to sound RAM at halfword address `addr` and checks `IRQA`.
    pub fn write_ram16(&mut self, halfword_addr: u32, value: u16) {
        let masked = halfword_addr & (RAM_HALFWORDS - 1);
        self.check_irqa(masked);
        let byte_addr = (masked as usize) * 2;
        if byte_addr.checked_add(1).is_some_and(|end| end < self.ram.len()) {
            let bytes = value.to_le_bytes();
            self.ram[byte_addr] = bytes[0];
            self.ram[byte_addr + 1] = bytes[1];
        }
    }

    #[cfg(test)]
    fn push_stereo_sample(&mut self, left: i16, right: i16) {
        if usize::from(self.sample_len) + 2 > SAMPLE_RING_CAPACITY {
            // Drop oldest stereo frame if host has not drained the ring.
            self.sample_head = ((usize::from(self.sample_head) + 2) % SAMPLE_RING_CAPACITY) as u16;
            self.sample_len -= 2;
        }
        let tail =
            (usize::from(self.sample_head) + usize::from(self.sample_len)) % SAMPLE_RING_CAPACITY;
        self.sample_ring[tail] = left;
        self.sample_ring[(tail + 1) % SAMPLE_RING_CAPACITY] = right;
        self.sample_len += 2;
    }

    /// Pushes `frames` zero stereo sample pairs (`[0, 0]`) into `sample_ring` in bulk,
    /// preserving exact ring head/len wrap and overflow semantics.
    fn push_zero_samples(&mut self, frames: u64) {
        if frames == 0 {
            return;
        }
        let cap = SAMPLE_RING_CAPACITY as u64;
        let elems = frames.saturating_mul(2);
        let cur_head = usize::from(self.sample_head) as u64;
        let cur_len = usize::from(self.sample_len) as u64;
        let total = cur_len.saturating_add(elems);
        let write_start = ((cur_head + cur_len) & (cap - 1)) as usize;

        if elems >= cap {
            self.sample_ring.fill(0);
            let excess = total - cap;
            self.sample_head = ((cur_head + excess) & (cap - 1)) as u16;
            self.sample_len = SAMPLE_RING_CAPACITY as u16;
            return;
        }

        let elems_usize = elems as usize;
        let first = elems_usize.min(SAMPLE_RING_CAPACITY - write_start);
        self.sample_ring[write_start..write_start + first].fill(0);
        let second = elems_usize - first;
        if second > 0 {
            self.sample_ring[..second].fill(0);
        }

        if total > cap {
            let excess = total - cap;
            self.sample_head = ((cur_head + excess) & (cap - 1)) as u16;
            self.sample_len = SAMPLE_RING_CAPACITY as u16;
        } else {
            self.sample_len = total as u16;
        }
    }

    /// Clamps and appends `n` stereo frames (`left[..n]`, `right[..n]`) into `sample_ring`
    /// with at most one wrap split.
    fn push_stereo_chunk(&mut self, left: &[i32], right: &[i32]) {
        let n = left.len();
        debug_assert_eq!(n, right.len());
        if n == 0 {
            return;
        }
        let elems = n * 2;
        debug_assert!(elems <= SAMPLE_RING_CAPACITY);
        let cur_head = usize::from(self.sample_head);
        let cur_len = usize::from(self.sample_len);
        let write_start = (cur_head + cur_len) & (SAMPLE_RING_CAPACITY - 1);

        let first_frames = n.min((SAMPLE_RING_CAPACITY - write_start) / 2);
        let dst_first = &mut self.sample_ring[write_start..write_start + first_frames * 2];
        for (pair, (&l, &r)) in dst_first
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(left[..first_frames].iter().zip(&right[..first_frames]))
        {
            pair[0] = l.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            pair[1] = r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }

        let rem_frames = n - first_frames;
        if rem_frames > 0 {
            let dst_second = &mut self.sample_ring[..rem_frames * 2];
            for (pair, (&l, &r)) in dst_second
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(left[first_frames..n].iter().zip(&right[first_frames..n]))
            {
                pair[0] = l.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                pair[1] = r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            }
        }

        let total = cur_len + elems;
        if total > SAMPLE_RING_CAPACITY {
            let excess = total - SAMPLE_RING_CAPACITY;
            self.sample_head = ((cur_head + excess) & (SAMPLE_RING_CAPACITY - 1)) as u16;
            self.sample_len = SAMPLE_RING_CAPACITY as u16;
        } else {
            self.sample_len = total as u16;
        }
    }

    /// Decodes one 16-byte Sony SPU/SPU2 BRR ADPCM block at `block_hw_addr`
    /// into `core.voices[v].samples` and advances `NAX` by 8 halfwords.
    fn decode_voice_block(&mut self, core_idx: usize, v: usize) {
        let block_addr = self.cores[core_idx].voice_addrs[v][2] & (RAM_HALFWORDS - 1);
        // Check IRQA across all 8 halfwords (16 bytes) of the fetched BRR block.
        self.check_irqa_range_wrap(block_addr, 8);
        let byte_base = ((block_addr as usize) * 2) % self.ram.len().max(16);
        if byte_base + 16 > self.ram.len() {
            let core = &mut self.cores[core_idx];
            core.voices[v].phase = AdsrPhase::Off;
            core.active_voices &= !(1u32 << v);
            return;
        }

        let hdr = self.ram[byte_base];
        let flags = self.ram[byte_base + 1];
        let mut shift = hdr & 0x0F;
        if shift > 12 {
            shift = 9;
        }
        let filter = usize::from((hdr >> 4) & 0x07).min(4);
        let f0 = ADPCM_F0[filter];
        let f1 = ADPCM_F1[filter];

        let mut raw = [0u8; 14];
        raw.copy_from_slice(&self.ram[byte_base + 2..byte_base + 16]);

        let core = &mut self.cores[core_idx];
        if (flags & 0x04) != 0 {
            // LOOP_START: record loop start halfword address (`LSA`).
            core.voice_addrs[v][1] = block_addr;
        }
        // Advance `NAX` to the next 16-byte (8-halfword) block.
        core.voice_addrs[v][2] = (block_addr + 8) & (RAM_HALFWORDS - 1);

        let vs = &mut core.voices[v];
        vs.prev_sample = vs.samples[27];
        let mut old = i32::from(vs.old);
        let mut older = i32::from(vs.older);
        for (i, &b) in raw.iter().enumerate() {
            let lo_nib = i32::from(((b as i8) << 4) >> 4);
            let hi_nib = i32::from((b as i8) >> 4);
            for (sub, nib) in [lo_nib, hi_nib].into_iter().enumerate() {
                let s = (nib << 12) >> shift;
                let pred = (old * f0 + older * f1 + 32) >> 6;
                let out = (s + pred).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                vs.samples[i * 2 + sub] = out as i16;
                older = old;
                old = out;
            }
        }
        vs.old = old as i16;
        vs.older = older as i16;
        vs.block_flags = flags;
        vs.block_loaded = true;
    }

    /// Triggers Key ON for all voices set in `mask` on `core_idx`.
    fn apply_kon(&mut self, core_idx: usize, mask: u32) {
        let mask24 = mask & 0x00FF_FFFF;
        if mask24 == 0 {
            return;
        }
        let core = &mut self.cores[core_idx];
        core.endx &= !mask24;
        let mut bits = mask24;
        while bits != 0 {
            let v = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let ssa = core.voice_addrs[v][0] & (RAM_HALFWORDS - 1);
            core.voice_addrs[v][2] = ssa;
            core.voices[v].key_on();
            core.voice_regs[v][5] = 0;
            core.active_voices |= 1u32 << v;
        }
    }

    /// Triggers Key OFF (transition to ADSR Release) for all voices set in `mask`.
    fn apply_koff(&mut self, core_idx: usize, mask: u32) {
        let mut bits = mask & 0x00FF_FFFF & self.cores[core_idx].active_voices;
        let core = &mut self.cores[core_idx];
        while bits != 0 {
            let v = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if core.voices[v].phase != AdsrPhase::Off {
                core.voices[v].phase = AdsrPhase::Release;
                core.voices[v].env_wait = 0;
            }
        }
    }

    /// Scalar reference implementation of one stereo sample period, kept under `#[cfg(test)]`
    /// for bit-exact differential verification against [`Self::step_samples`].
    #[cfg(test)]
    fn step_sample_scalar(&mut self) {
        let sample_tick = self.samples_done;
        let c0_mvl = step_volume_sweep(self.mvol_l, &mut self.mvolx_l, sample_tick);
        let c0_mvr = step_volume_sweep(self.mvol_r, &mut self.mvolx_r, sample_tick);
        let c1_mvl = step_volume_sweep(self.c1_mvol_l, &mut self.c1_mvolx_l, sample_tick);
        let c1_mvr = step_volume_sweep(self.c1_mvol_r, &mut self.c1_mvolx_r, sample_tick);

        let mut core0_out = (0i32, 0i32);
        let mut final_out = (0i32, 0i32);

        for core_idx in 0..CORES {
            let mut core_l = 0i32;
            let mut core_r = 0i32;
            let (vmixl, vmixr, mmix_reg, core_attr) = {
                let c = &self.cores[core_idx];
                (c.vmixl, c.vmixr, c.mmix, c.attr)
            };
            let mix_voice_l = (mmix_reg & mmix::SINL) != 0;
            let mix_voice_r = (mmix_reg & mmix::SINR) != 0;

            // 1. Hardware ADPCM voices (24 voices per core).
            let mut active = self.cores[core_idx].active_voices;
            while active != 0 {
                let v = active.trailing_zeros() as usize;
                active &= active - 1;
                if !self.cores[core_idx].voices[v].block_loaded {
                    self.decode_voice_block(core_idx, v);
                    if self.cores[core_idx].voices[v].phase == AdsrPhase::Off {
                        continue;
                    }
                }

                let (raw_sample, pitch_step, adsr1, adsr2, vol_l_reg, vol_r_reg) = {
                    let core = &self.cores[core_idx];
                    let vs = &core.voices[v];
                    let idx = ((vs.pitch_counter >> 12) as usize).min(27);
                    let frac = (vs.pitch_counter & 0x0FFF) as i32;
                    let s0 = i32::from(if idx == 0 { vs.prev_sample } else { vs.samples[idx - 1] });
                    let s1 = i32::from(vs.samples[idx]);
                    let interp = s0 + (((s1 - s0) * frac) >> 12);
                    let regs = core.voice_regs[v];
                    (interp, u32::from(regs[2].min(0x3FFF)), regs[3], regs[4], regs[0], regs[1])
                };

                // Step ADSR envelope and per-voice volume sweeps.
                let (env, vl_scale, vr_scale, stopped) = {
                    let core = &mut self.cores[core_idx];
                    let vs = &mut core.voices[v];
                    vs.step_adsr(adsr1, adsr2);
                    let e = vs.env;
                    core.voice_regs[v][5] = e as u16;
                    let vl = step_volume_sweep(vol_l_reg, &mut core.voice_regs[v][6], sample_tick);
                    let vr = step_volume_sweep(vol_r_reg, &mut core.voice_regs[v][7], sample_tick);
                    if vs.phase == AdsrPhase::Off {
                        core.active_voices &= !(1u32 << v);
                        (0, 0, 0, true)
                    } else {
                        (e, vl, vr, false)
                    }
                };
                if stopped {
                    continue;
                }

                let env_sample = (raw_sample * env) >> 15;
                let vbit = 1u32 << v;
                if mix_voice_l && (vmixl & vbit) != 0 {
                    core_l += (env_sample * vl_scale) >> 15;
                }
                if mix_voice_r && (vmixr & vbit) != 0 {
                    core_r += (env_sample * vr_scale) >> 15;
                }

                // Advance 4.12 pitch counter across 28-sample BRR blocks.
                let mut next_pc = self.cores[core_idx].voices[v].pitch_counter + pitch_step;
                while (next_pc >> 12) >= 28 {
                    next_pc -= 28 << 12;
                    let flags = self.cores[core_idx].voices[v].block_flags;
                    if (flags & 0x01) != 0 {
                        let core = &mut self.cores[core_idx];
                        core.endx |= vbit;
                        let lsa = core.voice_addrs[v][1] & (RAM_HALFWORDS - 1);
                        core.voice_addrs[v][2] = lsa;
                        if (flags & 0x02) == 0 {
                            // One-shot end: load NAX from LSA and silence voice.
                            core.voices[v].phase = AdsrPhase::Off;
                            core.voices[v].env = 0;
                            core.voice_regs[v][5] = 0;
                            core.active_voices &= !vbit;
                            break;
                        }
                    }
                    self.decode_voice_block(core_idx, v);
                    if self.cores[core_idx].voices[v].phase == AdsrPhase::Off {
                        break;
                    }
                }
                self.cores[core_idx].voices[v].pitch_counter = next_pc;
            }

            // 2. AutoDMA (`MEMIN`) stereo PCM stream for this core (scaled by `BVOL`, gated by `MMIX`).
            if self.cores[core_idx].adma_write_active(core_idx) {
                let buf = usize::from(self.cores[core_idx].adma_read_buf & 1);
                if self.cores[core_idx].adma_buf_ready[buf] {
                    let pos = self.cores[core_idx].adma_read_pos;
                    let limit = self.cores[core_idx].adma_buf_samples[buf];
                    let (l_base, r_base) = memin::bases(core_idx, buf);
                    if pos < limit {
                        let l_sample = i32::from(self.read_ram16(l_base + u32::from(pos)) as i16);
                        let r_sample = i32::from(self.read_ram16(r_base + u32::from(pos)) as i16);
                        let (bvl, bvr) = if core_idx == 0 {
                            (i32::from(self.bvol_l as i16), i32::from(self.bvol_r as i16))
                        } else {
                            (i32::from(self.c1_bvol_l as i16), i32::from(self.c1_bvol_r as i16))
                        };
                        if (mmix_reg & mmix::MINL) != 0 {
                            core_l += (l_sample * bvl) >> 15;
                        }
                        if (mmix_reg & mmix::MINR) != 0 {
                            core_r += (r_sample * bvr) >> 15;
                        }
                    }
                    let next_pos = pos + 1;
                    if usize::from(next_pos) >= ADMA_BLOCK_SAMPLES {
                        let core = &mut self.cores[core_idx];
                        core.adma_read_pos = 0;
                        core.adma_buf_ready[buf] = false;
                        core.adma_buf_samples[buf] = 0;
                        core.adma_read_buf = (buf as u8) ^ 1;
                    } else {
                        self.cores[core_idx].adma_read_pos = next_pos;
                    }
                }
            }

            // 3. External input: Core 0 output feeds into Core 1 (scaled by `C1_AVOL`, gated by `MMIX`).
            if core_idx == 1 {
                if (mmix_reg & mmix::MSNDL) != 0 {
                    core_l += (core0_out.0 * i32::from(self.c1_avol_l as i16)) >> 15;
                }
                if (mmix_reg & mmix::MSNDR) != 0 {
                    core_r += (core0_out.1 * i32::from(self.c1_avol_r as i16)) >> 15;
                }
            }

            // 4. Apply per-core master volume (`MVOL`) and `ATTR` enable/unmute gate.
            let (out_l, out_r) = if (core_attr & attr::ENABLE_UNMUTE) == attr::ENABLE_UNMUTE {
                let (mvl, mvr) = if core_idx == 0 { (c0_mvl, c0_mvr) } else { (c1_mvl, c1_mvr) };
                let cl = core_l.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                let cr = core_r.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                ((cl * mvl) >> 15, (cr * mvr) >> 15)
            } else {
                (0, 0)
            };

            if core_idx == 0 {
                core0_out = (out_l, out_r);
            } else {
                final_out = (out_l, out_r);
            }
        }

        let left = final_out.0.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let right = final_out.1.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        self.push_stereo_sample(left, right);
        self.samples_done += 1;
    }

    /// Steps a master volume register across `count` ticks without producing per-sample
    /// output (used on silent or muted fast paths).
    #[inline]
    fn advance_master_volume_only(reg: u16, cur_volx: &mut u16, base_tick: u64, count: u64) {
        if (reg & 0x8000) == 0 {
            *cur_volx = direct_volx(reg);
            return;
        }
        for k in 0..count {
            let _ = step_volume_sweep(reg, cur_volx, base_tick + k);
        }
    }

    /// Evaluates one master volume channel for `n` samples: returns `Some(const_scale)` in O(1)
    /// when direct (non-sweep), or populates `out[..n]` and returns `None` when sweeping.
    #[inline]
    fn eval_master_volume_chunk(
        reg: u16,
        cur_volx: &mut u16,
        base_tick: u64,
        n: usize,
        out: &mut [i32; 64],
    ) -> Option<i32> {
        if (reg & 0x8000) == 0 {
            let v = direct_volx(reg);
            *cur_volx = v;
            return Some(i32::from(v as i16));
        }
        for (k, slot) in out[..n].iter_mut().enumerate() {
            *slot = step_volume_sweep(reg, cur_volx, base_tick + k as u64);
        }
        None
    }

    /// Mixes all active ADPCM voices on `core_idx` over `n` samples (`n <= 64`) in voice-outer
    /// order into `acc_l[..n]` and `acc_r[..n]`.
    fn mix_core_voices_chunk(
        &mut self,
        core_idx: usize,
        base_tick: u64,
        n: usize,
        acc_l: &mut [i32; 64],
        acc_r: &mut [i32; 64],
    ) {
        let (vmixl, vmixr, mmix_reg, mut active) = {
            let c = &self.cores[core_idx];
            (c.vmixl, c.vmixr, c.mmix, c.active_voices)
        };
        let mix_voice_l = (mmix_reg & mmix::SINL) != 0;
        let mix_voice_r = (mmix_reg & mmix::SINR) != 0;

        while active != 0 {
            let v = active.trailing_zeros() as usize;
            active &= active - 1;
            let vbit = 1u32 << v;
            let regs = self.cores[core_idx].voice_regs[v];
            let vol_l_reg = regs[0];
            let vol_r_reg = regs[1];
            let pitch_step = u32::from(regs[2].min(0x3FFF));
            let adsr1 = regs[3];
            let adsr2 = regs[4];
            let to_l = mix_voice_l && (vmixl & vbit) != 0;
            let to_r = mix_voice_r && (vmixr & vbit) != 0;
            let const_vol = (vol_l_reg & 0x8000) == 0 && (vol_r_reg & 0x8000) == 0;
            let sustain_hold = ((adsr2 >> 6) & 0x7F) == 0x7F;

            if const_vol {
                let vl_raw = direct_volx(vol_l_reg);
                let vr_raw = direct_volx(vol_r_reg);
                let vl_scale = i32::from(vl_raw as i16);
                let vr_scale = i32::from(vr_raw as i16);
                let mut volx_written = false;
                let mut i = 0usize;

                while i < n {
                    if !self.cores[core_idx].voices[v].block_loaded {
                        self.decode_voice_block(core_idx, v);
                        if self.cores[core_idx].voices[v].phase == AdsrPhase::Off {
                            break;
                        }
                    }
                    volx_written = true;

                    // Fast inner span: constant envelope (`Sustain` infinite hold or `env_wait > 0`)
                    // and zero BRR block crossings within the current 28-sample block.
                    let (phase, env_wait, pc) = {
                        let vs = &self.cores[core_idx].voices[v];
                        (vs.phase, vs.env_wait, vs.pitch_counter)
                    };
                    let env_const_span = if env_wait > 0 {
                        (env_wait as usize).min(n - i)
                    } else if phase == AdsrPhase::Sustain && sustain_hold {
                        n - i
                    } else {
                        0
                    };
                    let block_const_span = if env_const_span > 0 && pc < (28 << 12) {
                        let limit = (28 << 12) - 1 - pc;
                        limit
                            .checked_div(pitch_step)
                            .map_or(env_const_span, |q| (q as usize).min(env_const_span))
                    } else {
                        0
                    };

                    if block_const_span > 0 {
                        let vs = &mut self.cores[core_idx].voices[v];
                        let env = vs.env;
                        let mut cur_pc = vs.pitch_counter;
                        let samples = &vs.samples;
                        let prev = vs.prev_sample;
                        if env_wait > 0 {
                            vs.env_wait -= block_const_span as u32;
                        }
                        match (to_l, to_r) {
                            (true, true) => {
                                for (dl, dr) in acc_l[i..i + block_const_span]
                                    .iter_mut()
                                    .zip(&mut acc_r[i..i + block_const_span])
                                {
                                    let idx = (cur_pc >> 12) as usize;
                                    let frac = (cur_pc & 0x0FFF) as i32;
                                    let s0 =
                                        i32::from(if idx == 0 { prev } else { samples[idx - 1] });
                                    let s1 = i32::from(samples[idx]);
                                    let raw = s0 + (((s1 - s0) * frac) >> 12);
                                    let env_sample = (raw * env) >> 15;
                                    *dl += (env_sample * vl_scale) >> 15;
                                    *dr += (env_sample * vr_scale) >> 15;
                                    cur_pc += pitch_step;
                                }
                            }
                            (true, false) => {
                                for dl in &mut acc_l[i..i + block_const_span] {
                                    let idx = (cur_pc >> 12) as usize;
                                    let frac = (cur_pc & 0x0FFF) as i32;
                                    let s0 =
                                        i32::from(if idx == 0 { prev } else { samples[idx - 1] });
                                    let s1 = i32::from(samples[idx]);
                                    let raw = s0 + (((s1 - s0) * frac) >> 12);
                                    let env_sample = (raw * env) >> 15;
                                    *dl += (env_sample * vl_scale) >> 15;
                                    cur_pc += pitch_step;
                                }
                            }
                            (false, true) => {
                                for dr in &mut acc_r[i..i + block_const_span] {
                                    let idx = (cur_pc >> 12) as usize;
                                    let frac = (cur_pc & 0x0FFF) as i32;
                                    let s0 =
                                        i32::from(if idx == 0 { prev } else { samples[idx - 1] });
                                    let s1 = i32::from(samples[idx]);
                                    let raw = s0 + (((s1 - s0) * frac) >> 12);
                                    let env_sample = (raw * env) >> 15;
                                    *dr += (env_sample * vr_scale) >> 15;
                                    cur_pc += pitch_step;
                                }
                            }
                            (false, false) => {
                                cur_pc += pitch_step * (block_const_span as u32);
                            }
                        }
                        vs.pitch_counter = cur_pc;
                        self.cores[core_idx].voice_regs[v][5] = env as u16;
                        i += block_const_span;
                        continue;
                    }

                    // Single sample (ADSR change or BRR block boundary).
                    let (raw_sample, env, stopped) = {
                        let core = &mut self.cores[core_idx];
                        let vs = &mut core.voices[v];
                        let idx = ((vs.pitch_counter >> 12) as usize).min(27);
                        let frac = (vs.pitch_counter & 0x0FFF) as i32;
                        let s0 =
                            i32::from(if idx == 0 { vs.prev_sample } else { vs.samples[idx - 1] });
                        let s1 = i32::from(vs.samples[idx]);
                        let interp = s0 + (((s1 - s0) * frac) >> 12);
                        vs.step_adsr(adsr1, adsr2);
                        let e = vs.env;
                        core.voice_regs[v][5] = e as u16;
                        if vs.phase == AdsrPhase::Off {
                            core.active_voices &= !vbit;
                            (0, 0, true)
                        } else {
                            (interp, e, false)
                        }
                    };
                    if stopped {
                        break;
                    }

                    let env_sample = (raw_sample * env) >> 15;
                    if to_l {
                        acc_l[i] += (env_sample * vl_scale) >> 15;
                    }
                    if to_r {
                        acc_r[i] += (env_sample * vr_scale) >> 15;
                    }

                    let mut next_pc = self.cores[core_idx].voices[v].pitch_counter + pitch_step;
                    let mut ended = false;
                    while (next_pc >> 12) >= 28 {
                        next_pc -= 28 << 12;
                        let flags = self.cores[core_idx].voices[v].block_flags;
                        if (flags & 0x01) != 0 {
                            let core = &mut self.cores[core_idx];
                            core.endx |= vbit;
                            let lsa = core.voice_addrs[v][1] & (RAM_HALFWORDS - 1);
                            core.voice_addrs[v][2] = lsa;
                            if (flags & 0x02) == 0 {
                                core.voices[v].phase = AdsrPhase::Off;
                                core.voices[v].env = 0;
                                core.voice_regs[v][5] = 0;
                                core.active_voices &= !vbit;
                                ended = true;
                                break;
                            }
                        }
                        self.decode_voice_block(core_idx, v);
                        if self.cores[core_idx].voices[v].phase == AdsrPhase::Off {
                            ended = true;
                            break;
                        }
                    }
                    self.cores[core_idx].voices[v].pitch_counter = next_pc;
                    if ended {
                        break;
                    }
                    i += 1;
                }

                if volx_written {
                    self.cores[core_idx].voice_regs[v][6] = vl_raw;
                    self.cores[core_idx].voice_regs[v][7] = vr_raw;
                }
            } else {
                // Sweeping per-voice volume path (rare; voice-outer loop).
                for i in 0..n {
                    if !self.cores[core_idx].voices[v].block_loaded {
                        self.decode_voice_block(core_idx, v);
                        if self.cores[core_idx].voices[v].phase == AdsrPhase::Off {
                            break;
                        }
                    }
                    let tick = base_tick + i as u64;
                    let (raw_sample, env, vl_scale, vr_scale, stopped) = {
                        let core = &mut self.cores[core_idx];
                        let vs = &mut core.voices[v];
                        let idx = ((vs.pitch_counter >> 12) as usize).min(27);
                        let frac = (vs.pitch_counter & 0x0FFF) as i32;
                        let s0 =
                            i32::from(if idx == 0 { vs.prev_sample } else { vs.samples[idx - 1] });
                        let s1 = i32::from(vs.samples[idx]);
                        let interp = s0 + (((s1 - s0) * frac) >> 12);
                        vs.step_adsr(adsr1, adsr2);
                        let e = vs.env;
                        core.voice_regs[v][5] = e as u16;
                        let vl = step_volume_sweep(vol_l_reg, &mut core.voice_regs[v][6], tick);
                        let vr = step_volume_sweep(vol_r_reg, &mut core.voice_regs[v][7], tick);
                        if vs.phase == AdsrPhase::Off {
                            core.active_voices &= !vbit;
                            (0, 0, 0, 0, true)
                        } else {
                            (interp, e, vl, vr, false)
                        }
                    };
                    if stopped {
                        break;
                    }

                    let env_sample = (raw_sample * env) >> 15;
                    if to_l {
                        acc_l[i] += (env_sample * vl_scale) >> 15;
                    }
                    if to_r {
                        acc_r[i] += (env_sample * vr_scale) >> 15;
                    }

                    let mut next_pc = self.cores[core_idx].voices[v].pitch_counter + pitch_step;
                    let mut ended = false;
                    while (next_pc >> 12) >= 28 {
                        next_pc -= 28 << 12;
                        let flags = self.cores[core_idx].voices[v].block_flags;
                        if (flags & 0x01) != 0 {
                            let core = &mut self.cores[core_idx];
                            core.endx |= vbit;
                            let lsa = core.voice_addrs[v][1] & (RAM_HALFWORDS - 1);
                            core.voice_addrs[v][2] = lsa;
                            if (flags & 0x02) == 0 {
                                core.voices[v].phase = AdsrPhase::Off;
                                core.voices[v].env = 0;
                                core.voice_regs[v][5] = 0;
                                core.active_voices &= !vbit;
                                ended = true;
                                break;
                            }
                        }
                        self.decode_voice_block(core_idx, v);
                        if self.cores[core_idx].voices[v].phase == AdsrPhase::Off {
                            ended = true;
                            break;
                        }
                    }
                    self.cores[core_idx].voices[v].pitch_counter = next_pc;
                    if ended {
                        break;
                    }
                }
            }
        }
    }

    /// Mixes AutoDMA (`MEMIN`) stereo PCM for `core_idx` over `n` samples (`n <= 64`) in
    /// contiguous auto-vectorizable slices, checking `IRQA` once per span.
    fn mix_core_adma_chunk(
        &mut self,
        core_idx: usize,
        n: usize,
        acc_l: &mut [i32; 64],
        acc_r: &mut [i32; 64],
    ) {
        if !self.cores[core_idx].adma_write_active(core_idx) {
            return;
        }
        let mmix_reg = self.cores[core_idx].mmix;
        let mix_min_l = (mmix_reg & mmix::MINL) != 0;
        let mix_min_r = (mmix_reg & mmix::MINR) != 0;
        let (bvl, bvr) = if core_idx == 0 {
            (i32::from(self.bvol_l as i16), i32::from(self.bvol_r as i16))
        } else {
            (i32::from(self.c1_bvol_l as i16), i32::from(self.c1_bvol_r as i16))
        };

        let mut i = 0usize;
        while i < n {
            let buf = usize::from(self.cores[core_idx].adma_read_buf & 1);
            if !self.cores[core_idx].adma_buf_ready[buf] {
                break;
            }
            let pos = usize::from(self.cores[core_idx].adma_read_pos);
            let limit = usize::from(self.cores[core_idx].adma_buf_samples[buf]);
            let take = (n - i).min(ADMA_BLOCK_SAMPLES - pos);
            let active_take = limit.saturating_sub(pos).min(take);

            if active_take > 0 {
                let (l_base, r_base) = memin::bases(core_idx, buf);
                let l_start = l_base + pos as u32;
                let r_start = r_base + pos as u32;
                self.check_irqa_range(l_start, active_take as u32);
                self.check_irqa_range(r_start, active_take as u32);

                let l_byte = (l_start as usize) * 2;
                let r_byte = (r_start as usize) * 2;
                let span_bytes = active_take * 2;
                if mix_min_l && l_byte + span_bytes <= self.ram.len() {
                    let src = &self.ram[l_byte..l_byte + span_bytes];
                    for (dst, &pair) in
                        acc_l[i..i + active_take].iter_mut().zip(src.as_chunks::<2>().0)
                    {
                        let s = i32::from(i16::from_le_bytes(pair));
                        *dst += (s * bvl) >> 15;
                    }
                }
                if mix_min_r && r_byte + span_bytes <= self.ram.len() {
                    let src = &self.ram[r_byte..r_byte + span_bytes];
                    for (dst, &pair) in
                        acc_r[i..i + active_take].iter_mut().zip(src.as_chunks::<2>().0)
                    {
                        let s = i32::from(i16::from_le_bytes(pair));
                        *dst += (s * bvr) >> 15;
                    }
                }
            }

            let next_pos = pos + take;
            if next_pos >= ADMA_BLOCK_SAMPLES {
                let core = &mut self.cores[core_idx];
                core.adma_read_pos = 0;
                core.adma_buf_ready[buf] = false;
                core.adma_buf_samples[buf] = 0;
                core.adma_read_buf = (buf as u8) ^ 1;
            } else {
                self.cores[core_idx].adma_read_pos = next_pos as u16;
            }
            i += take;
        }
    }

    /// Advances SPU2 by `count` stereo sample periods using voice-outer 64-sample chunked
    /// mixing with hoisted volume/mix/mute gates and a silent zero-fill fast path.
    fn step_samples(&mut self, mut count: u64) {
        const MIX_CHUNK: usize = 64;
        if count == 0 {
            return;
        }

        // Fast silent path: no active voices and no ready AutoDMA buffers on either core.
        let c0_adma_ready = self.cores[0].adma_write_active(0)
            && self.cores[0].adma_buf_ready[usize::from(self.cores[0].adma_read_buf & 1)];
        let c1_adma_ready = self.cores[1].adma_write_active(1)
            && self.cores[1].adma_buf_ready[usize::from(self.cores[1].adma_read_buf & 1)];
        if self.cores[0].active_voices == 0
            && self.cores[1].active_voices == 0
            && !c0_adma_ready
            && !c1_adma_ready
        {
            let base_tick = self.samples_done;
            Self::advance_master_volume_only(self.mvol_l, &mut self.mvolx_l, base_tick, count);
            Self::advance_master_volume_only(self.mvol_r, &mut self.mvolx_r, base_tick, count);
            Self::advance_master_volume_only(
                self.c1_mvol_l,
                &mut self.c1_mvolx_l,
                base_tick,
                count,
            );
            Self::advance_master_volume_only(
                self.c1_mvol_r,
                &mut self.c1_mvolx_r,
                base_tick,
                count,
            );
            self.push_zero_samples(count);
            self.samples_done += count;
            return;
        }

        let mut core0_l = [0i32; MIX_CHUNK];
        let mut core0_r = [0i32; MIX_CHUNK];
        let mut core1_l = [0i32; MIX_CHUNK];
        let mut core1_r = [0i32; MIX_CHUNK];
        let mut mv_l = [0i32; MIX_CHUNK];
        let mut mv_r = [0i32; MIX_CHUNK];

        while count > 0 {
            let n = (count as usize).min(MIX_CHUNK);
            let base_tick = self.samples_done;

            core0_l[..n].fill(0);
            core0_r[..n].fill(0);
            core1_l[..n].fill(0);
            core1_r[..n].fill(0);

            // 1. Voice-outer ADPCM + chunked AutoDMA mixing per core.
            if self.cores[0].active_voices != 0 {
                self.mix_core_voices_chunk(0, base_tick, n, &mut core0_l, &mut core0_r);
            }
            self.mix_core_adma_chunk(0, n, &mut core0_l, &mut core0_r);

            if self.cores[1].active_voices != 0 {
                self.mix_core_voices_chunk(1, base_tick, n, &mut core1_l, &mut core1_r);
            }
            self.mix_core_adma_chunk(1, n, &mut core1_l, &mut core1_r);

            // 2. Core 0 master volume + ATTR enable/unmute gate + Core 0 -> Core 1 routing.
            let c0_enabled = (self.cores[0].attr & attr::ENABLE_UNMUTE) == attr::ENABLE_UNMUTE;
            if c0_enabled {
                let c0_mvl = Self::eval_master_volume_chunk(
                    self.mvol_l,
                    &mut self.mvolx_l,
                    base_tick,
                    n,
                    &mut mv_l,
                );
                let c0_mvr = Self::eval_master_volume_chunk(
                    self.mvol_r,
                    &mut self.mvolx_r,
                    base_tick,
                    n,
                    &mut mv_r,
                );
                if let Some(mvl) = c0_mvl {
                    for s in &mut core0_l[..n] {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvl) >> 15;
                    }
                } else {
                    for (s, &mvl) in core0_l[..n].iter_mut().zip(&mv_l[..n]) {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvl) >> 15;
                    }
                }
                if let Some(mvr) = c0_mvr {
                    for s in &mut core0_r[..n] {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvr) >> 15;
                    }
                } else {
                    for (s, &mvr) in core0_r[..n].iter_mut().zip(&mv_r[..n]) {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvr) >> 15;
                    }
                }

                let c1_mmix = self.cores[1].mmix;
                if (c1_mmix & mmix::MSNDL) != 0 {
                    let avol_l = i32::from(self.c1_avol_l as i16);
                    for (dst, &src) in core1_l[..n].iter_mut().zip(&core0_l[..n]) {
                        *dst += (src * avol_l) >> 15;
                    }
                }
                if (c1_mmix & mmix::MSNDR) != 0 {
                    let avol_r = i32::from(self.c1_avol_r as i16);
                    for (dst, &src) in core1_r[..n].iter_mut().zip(&core0_r[..n]) {
                        *dst += (src * avol_r) >> 15;
                    }
                }
            } else {
                Self::advance_master_volume_only(
                    self.mvol_l,
                    &mut self.mvolx_l,
                    base_tick,
                    n as u64,
                );
                Self::advance_master_volume_only(
                    self.mvol_r,
                    &mut self.mvolx_r,
                    base_tick,
                    n as u64,
                );
            }

            // 3. Core 1 master volume + ATTR enable/unmute gate + bulk ring output.
            let c1_enabled = (self.cores[1].attr & attr::ENABLE_UNMUTE) == attr::ENABLE_UNMUTE;
            if c1_enabled {
                let c1_mvl = Self::eval_master_volume_chunk(
                    self.c1_mvol_l,
                    &mut self.c1_mvolx_l,
                    base_tick,
                    n,
                    &mut mv_l,
                );
                let c1_mvr = Self::eval_master_volume_chunk(
                    self.c1_mvol_r,
                    &mut self.c1_mvolx_r,
                    base_tick,
                    n,
                    &mut mv_r,
                );
                if let Some(mvl) = c1_mvl {
                    for s in &mut core1_l[..n] {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvl) >> 15;
                    }
                } else {
                    for (s, &mvl) in core1_l[..n].iter_mut().zip(&mv_l[..n]) {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvl) >> 15;
                    }
                }
                if let Some(mvr) = c1_mvr {
                    for s in &mut core1_r[..n] {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvr) >> 15;
                    }
                } else {
                    for (s, &mvr) in core1_r[..n].iter_mut().zip(&mv_r[..n]) {
                        *s = ((*s).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) * mvr) >> 15;
                    }
                }
                self.push_stereo_chunk(&core1_l[..n], &core1_r[..n]);
            } else {
                Self::advance_master_volume_only(
                    self.c1_mvol_l,
                    &mut self.c1_mvolx_l,
                    base_tick,
                    n as u64,
                );
                Self::advance_master_volume_only(
                    self.c1_mvol_r,
                    &mut self.c1_mvolx_r,
                    base_tick,
                    n as u64,
                );
                self.push_zero_samples(n as u64);
            }

            self.samples_done += n as u64;
            count -= n as u64;
        }
    }

    /// Reads one 16-bit SPU2 register at `offset` from [`BASE`].
    fn read_reg16(&mut self, offset: u32) -> u16 {
        match offset {
            reg::MVOL_L => return self.mvol_l,
            reg::MVOL_R => return self.mvol_r,
            reg::EVOL_L => return self.evol_l,
            reg::EVOL_R => return self.evol_r,
            reg::AVOL_L => return self.avol_l,
            reg::AVOL_R => return self.avol_r,
            reg::BVOL_L => return self.bvol_l,
            reg::BVOL_R => return self.bvol_r,
            reg::MVOLX_L => return self.mvolx_l,
            reg::MVOLX_R => return self.mvolx_r,
            reg::C1_MVOL_L => return self.c1_mvol_l,
            reg::C1_MVOL_R => return self.c1_mvol_r,
            reg::C1_EVOL_L => return self.c1_evol_l,
            reg::C1_EVOL_R => return self.c1_evol_r,
            reg::C1_AVOL_L => return self.c1_avol_l,
            reg::C1_AVOL_R => return self.c1_avol_r,
            reg::C1_BVOL_L => return self.c1_bvol_l,
            reg::C1_BVOL_R => return self.c1_bvol_r,
            reg::C1_MVOLX_L => return self.c1_mvolx_l,
            reg::C1_MVOLX_R => return self.c1_mvolx_r,
            reg::C0_EFFECT_COEFS_START..reg::C0_EFFECT_COEFS_END => {
                return self.cores[0].effect_coefs
                    [((offset - reg::C0_EFFECT_COEFS_START) / 2) as usize];
            }
            reg::C1_EFFECT_COEFS_START..reg::C1_EFFECT_COEFS_END => {
                return self.cores[1].effect_coefs
                    [((offset - reg::C1_EFFECT_COEFS_START) / 2) as usize];
            }
            reg::SPDIF_START..reg::SPDIF_END => {
                return self.spdif_regs[((offset - reg::SPDIF_START) / 2) as usize];
            }
            _ => {}
        }
        let core_idx = (offset / CORE_STRIDE) as usize;
        if core_idx >= CORES {
            return 0;
        }
        let local = offset % CORE_STRIDE;
        let core = &self.cores[core_idx];
        if local < reg::VOICE_REGS_END {
            let voice = (local / 16) as usize;
            let reg_idx = ((local % 16) / 2) as usize;
            return core.voice_regs[voice][reg_idx];
        }
        if (reg::VOICE_ADDRS_START..reg::VOICE_ADDRS_END).contains(&local) {
            let rel = local - reg::VOICE_ADDRS_START;
            let voice = (rel / 12) as usize;
            let slot = ((rel % 12) / 4) as usize;
            let is_low = (rel % 4) >= 2;
            let val = core.voice_addrs[voice][slot];
            return if is_low { val as u16 } else { (val >> 16) as u16 };
        }
        match local {
            reg::PMON_LO => core.pmon as u16,
            reg::PMON_HI => (core.pmon >> 16) as u16,
            reg::NON_LO => core.non as u16,
            reg::NON_HI => (core.non >> 16) as u16,
            reg::VMIXL_LO => core.vmixl as u16,
            reg::VMIXL_HI => (core.vmixl >> 16) as u16,
            reg::VMIXEL_LO => core.vmixel as u16,
            reg::VMIXEL_HI => (core.vmixel >> 16) as u16,
            reg::VMIXR_LO => core.vmixr as u16,
            reg::VMIXR_HI => (core.vmixr >> 16) as u16,
            reg::VMIXER_LO => core.vmixer as u16,
            reg::VMIXER_HI => (core.vmixer >> 16) as u16,
            reg::MMIX => core.mmix,
            reg::KON_LO => core.kon as u16,
            reg::KON_HI => (core.kon >> 16) as u16,
            reg::KOFF_LO => core.koff as u16,
            reg::KOFF_HI => (core.koff >> 16) as u16,
            reg::ATTR => core.attr,
            reg::IRQA_HI => (core.irqa >> 16) as u16,
            reg::IRQA_LO => core.irqa as u16,
            reg::TSA_HI => (core.tsa >> 16) as u16,
            reg::TSA_LO => core.tsa as u16,
            reg::DATA => {
                let addr = self.cores[core_idx].tsa;
                let val = self.read_ram16(addr);
                self.cores[core_idx].tsa = (addr + 1) & (RAM_HALFWORDS - 1);
                val
            }
            reg::ADMA_CTRL => core.adma_ctrl,
            reg::ESA_HI => (core.esa >> 16) as u16,
            reg::ESA_LO => core.esa as u16,
            reg::EFFECT_REGS_START..reg::EFFECT_REGS_END => {
                core.effect_regs[((local - reg::EFFECT_REGS_START) / 2) as usize]
            }
            reg::ENDX_LO => core.endx as u16,
            reg::ENDX_HI => (core.endx >> 16) as u16,
            reg::STATX => core.statx,
            _ => 0,
        }
    }

    /// Writes one 16-bit SPU2 register at `offset` from [`BASE`].
    fn write_reg16(&mut self, offset: u32, value: u16) {
        match offset {
            reg::MVOL_L => {
                self.mvol_l = value;
                if (value & 0x8000) == 0 {
                    self.mvolx_l = direct_volx(value);
                }
                return;
            }
            reg::MVOL_R => {
                self.mvol_r = value;
                if (value & 0x8000) == 0 {
                    self.mvolx_r = direct_volx(value);
                }
                return;
            }
            reg::EVOL_L => {
                self.evol_l = value;
                return;
            }
            reg::EVOL_R => {
                self.evol_r = value;
                return;
            }
            reg::AVOL_L => {
                self.avol_l = value;
                return;
            }
            reg::AVOL_R => {
                self.avol_r = value;
                return;
            }
            reg::BVOL_L => {
                self.bvol_l = value;
                return;
            }
            reg::BVOL_R => {
                self.bvol_r = value;
                return;
            }
            reg::MVOLX_L => {
                self.mvolx_l = value;
                return;
            }
            reg::MVOLX_R => {
                self.mvolx_r = value;
                return;
            }
            reg::C1_MVOL_L => {
                self.c1_mvol_l = value;
                if (value & 0x8000) == 0 {
                    self.c1_mvolx_l = direct_volx(value);
                }
                return;
            }
            reg::C1_MVOL_R => {
                self.c1_mvol_r = value;
                if (value & 0x8000) == 0 {
                    self.c1_mvolx_r = direct_volx(value);
                }
                return;
            }
            reg::C1_EVOL_L => {
                self.c1_evol_l = value;
                return;
            }
            reg::C1_EVOL_R => {
                self.c1_evol_r = value;
                return;
            }
            reg::C1_AVOL_L => {
                self.c1_avol_l = value;
                return;
            }
            reg::C1_AVOL_R => {
                self.c1_avol_r = value;
                return;
            }
            reg::C1_BVOL_L => {
                self.c1_bvol_l = value;
                return;
            }
            reg::C1_BVOL_R => {
                self.c1_bvol_r = value;
                return;
            }
            reg::C1_MVOLX_L => {
                self.c1_mvolx_l = value;
                return;
            }
            reg::C1_MVOLX_R => {
                self.c1_mvolx_r = value;
                return;
            }
            reg::C0_EFFECT_COEFS_START..reg::C0_EFFECT_COEFS_END => {
                self.cores[0].effect_coefs[((offset - reg::C0_EFFECT_COEFS_START) / 2) as usize] =
                    value;
                return;
            }
            reg::C1_EFFECT_COEFS_START..reg::C1_EFFECT_COEFS_END => {
                self.cores[1].effect_coefs[((offset - reg::C1_EFFECT_COEFS_START) / 2) as usize] =
                    value;
                return;
            }
            reg::SPDIF_START..reg::SPDIF_END => {
                self.spdif_regs[((offset - reg::SPDIF_START) / 2) as usize] = value;
                return;
            }
            _ => {}
        }
        let core_idx = (offset / CORE_STRIDE) as usize;
        if core_idx >= CORES {
            return;
        }
        let local = offset % CORE_STRIDE;
        if local < reg::VOICE_REGS_END {
            let voice = (local / 16) as usize;
            let reg_idx = ((local % 16) / 2) as usize;
            self.cores[core_idx].voice_regs[voice][reg_idx] = value;
            if reg_idx < 2 && (value & 0x8000) == 0 {
                // Direct volume mode immediately updates current volume readback (`VOLXL`/`VOLXR`).
                self.cores[core_idx].voice_regs[voice][6 + reg_idx] = direct_volx(value);
            }
            return;
        }
        if (reg::VOICE_ADDRS_START..reg::VOICE_ADDRS_END).contains(&local) {
            let rel = local - reg::VOICE_ADDRS_START;
            let voice = (rel / 12) as usize;
            let slot = ((rel % 12) / 4) as usize;
            let is_low = (rel % 4) >= 2;
            let cur = self.cores[core_idx].voice_addrs[voice][slot];
            self.cores[core_idx].voice_addrs[voice][slot] = if is_low {
                (cur & 0xFFFF_0000) | u32::from(value)
            } else {
                (cur & 0x0000_FFFF) | (u32::from(value) << 16)
            };
            return;
        }
        match local {
            reg::PMON_LO => {
                let c = &mut self.cores[core_idx];
                c.pmon = (c.pmon & 0x00FF_0000) | u32::from(value);
            }
            reg::PMON_HI => {
                let c = &mut self.cores[core_idx];
                c.pmon = (c.pmon & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::NON_LO => {
                let c = &mut self.cores[core_idx];
                c.non = (c.non & 0x00FF_0000) | u32::from(value);
            }
            reg::NON_HI => {
                let c = &mut self.cores[core_idx];
                c.non = (c.non & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::VMIXL_LO => {
                let c = &mut self.cores[core_idx];
                c.vmixl = (c.vmixl & 0x00FF_0000) | u32::from(value);
            }
            reg::VMIXL_HI => {
                let c = &mut self.cores[core_idx];
                c.vmixl = (c.vmixl & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::VMIXEL_LO => {
                let c = &mut self.cores[core_idx];
                c.vmixel = (c.vmixel & 0x00FF_0000) | u32::from(value);
            }
            reg::VMIXEL_HI => {
                let c = &mut self.cores[core_idx];
                c.vmixel = (c.vmixel & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::VMIXR_LO => {
                let c = &mut self.cores[core_idx];
                c.vmixr = (c.vmixr & 0x00FF_0000) | u32::from(value);
            }
            reg::VMIXR_HI => {
                let c = &mut self.cores[core_idx];
                c.vmixr = (c.vmixr & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::VMIXER_LO => {
                let c = &mut self.cores[core_idx];
                c.vmixer = (c.vmixer & 0x00FF_0000) | u32::from(value);
            }
            reg::VMIXER_HI => {
                let c = &mut self.cores[core_idx];
                c.vmixer = (c.vmixer & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::MMIX => {
                self.cores[core_idx].mmix = value;
            }
            reg::KON_LO => {
                let mask = u32::from(value);
                self.cores[core_idx].kon = (self.cores[core_idx].kon & 0x00FF_0000) | mask;
                self.apply_kon(core_idx, mask);
            }
            reg::KON_HI => {
                let hi = u32::from(value & 0x00FF) << 16;
                self.cores[core_idx].kon = (self.cores[core_idx].kon & 0x0000_FFFF) | hi;
                self.apply_kon(core_idx, hi);
            }
            reg::KOFF_LO => {
                let mask = u32::from(value);
                self.cores[core_idx].koff = (self.cores[core_idx].koff & 0x00FF_0000) | mask;
                self.apply_koff(core_idx, mask);
            }
            reg::KOFF_HI => {
                let hi = u32::from(value & 0x00FF) << 16;
                self.cores[core_idx].koff = (self.cores[core_idx].koff & 0x0000_FFFF) | hi;
                self.apply_koff(core_idx, hi);
            }
            reg::ATTR => {
                let c = &mut self.cores[core_idx];
                c.attr = value;
                // Mirror low 6 mode bits into `STATX[5:0]`; clear `DMA_READY` while a
                // normal DMA write/read mode is armed until `CoreDma::end` completes it.
                c.statx = (c.statx & !statx::ATTR_MODE_MASK) | (value & statx::ATTR_MODE_MASK);
                match value & statx::DMA_MODE_MASK {
                    statx::DMA_MODE_WRITE | statx::DMA_MODE_READ => {
                        c.statx &= !statx::DMA_READY;
                    }
                    0 => {
                        c.statx &= !statx::DMA_BUSY;
                    }
                    _ => {}
                }
            }
            reg::IRQA_HI => {
                let c = &mut self.cores[core_idx];
                c.irqa = ((c.irqa & 0x0000_FFFF) | (u32::from(value) << 16)) & (RAM_HALFWORDS - 1);
            }
            reg::IRQA_LO => {
                let c = &mut self.cores[core_idx];
                c.irqa = ((c.irqa & 0xFFFF_0000) | u32::from(value)) & (RAM_HALFWORDS - 1);
            }
            reg::TSA_HI => {
                let c = &mut self.cores[core_idx];
                c.tsa = ((c.tsa & 0x0000_FFFF) | (u32::from(value) << 16)) & (RAM_HALFWORDS - 1);
            }
            reg::TSA_LO => {
                let c = &mut self.cores[core_idx];
                c.tsa = ((c.tsa & 0xFFFF_0000) | u32::from(value)) & (RAM_HALFWORDS - 1);
            }
            reg::DATA => {
                let addr = self.cores[core_idx].tsa;
                self.write_ram16(addr, value);
                self.cores[core_idx].tsa = (addr + 1) & (RAM_HALFWORDS - 1);
            }
            reg::ADMA_CTRL => {
                let was_active = self.cores[core_idx].adma_write_active(core_idx);
                // ps2tek: bit 0 only affects Core 0; bit 1 only affects Core 1; bit 2 is read.
                let mask = if core_idx == 0 {
                    adma_ctrl::CORE0_WRITE | adma_ctrl::READ
                } else {
                    adma_ctrl::CORE1_WRITE | adma_ctrl::READ
                };
                self.cores[core_idx].adma_ctrl = value & mask;
                let now_active = self.cores[core_idx].adma_write_active(core_idx);
                if !was_active && now_active {
                    let c = &mut self.cores[core_idx];
                    c.adma_read_buf = 0;
                    c.adma_read_pos = 0;
                    c.adma_write_buf = 0;
                    c.adma_write_pos = 0;
                    c.adma_buf_ready = [false; 2];
                    c.adma_buf_samples = [0; 2];
                }
            }
            reg::ESA_HI => {
                let c = &mut self.cores[core_idx];
                c.esa = ((c.esa & 0x0000_FFFF) | (u32::from(value) << 16)) & (RAM_HALFWORDS - 1);
            }
            reg::ESA_LO => {
                let c = &mut self.cores[core_idx];
                c.esa = ((c.esa & 0xFFFF_0000) | u32::from(value)) & (RAM_HALFWORDS - 1);
            }
            reg::EFFECT_REGS_START..reg::EFFECT_REGS_END => {
                self.cores[core_idx].effect_regs[((local - reg::EFFECT_REGS_START) / 2) as usize] =
                    value;
            }
            reg::ENDX_LO | reg::ENDX_HI => {
                // Writing any value to ENDX clears the core's voice end flags.
                self.cores[core_idx].endx = 0;
            }
            reg::STATX => {
                self.cores[core_idx].statx = value;
            }
            _ => {}
        }
    }

    /// Writes `words` into the active AutoDMA double buffer for `core_idx`.
    ///
    /// ps2tek ("SPU2 AutoDMA"): a full block is 1,024 bytes (256 32-bit words = 512 halfwords):
    /// the first 512 bytes (256 halfwords) are left-channel samples and the next 512 bytes are
    /// right-channel samples. Partial blocks (< 1,024 bytes) partially fill the free buffer.
    fn adma_write_words(&mut self, core_idx: usize, words: &[u32]) -> usize {
        let mut moved = 0usize;
        for &word in words {
            let buf = usize::from(self.cores[core_idx].adma_write_buf & 1);
            if self.cores[core_idx].adma_buf_ready[buf] {
                break;
            }
            let (l_base, r_base) = memin::bases(core_idx, buf);
            let lo = word as u16;
            let hi = (word >> 16) as u16;
            for sample in [lo, hi] {
                let pos = usize::from(self.cores[core_idx].adma_write_pos);
                if pos >= ADMA_BLOCK_SAMPLES * 2 {
                    break;
                }
                let addr = if pos < ADMA_BLOCK_SAMPLES {
                    l_base + pos as u32
                } else {
                    r_base + (pos - ADMA_BLOCK_SAMPLES) as u32
                };
                self.write_ram16(addr, sample);
                self.cores[core_idx].adma_write_pos += 1;
            }
            moved += 1;
            if usize::from(self.cores[core_idx].adma_write_pos) >= ADMA_BLOCK_SAMPLES * 2 {
                let c = &mut self.cores[core_idx];
                c.adma_buf_ready[buf] = true;
                c.adma_buf_samples[buf] = ADMA_BLOCK_SAMPLES as u16;
                c.adma_write_pos = 0;
                c.adma_write_buf = (buf as u8) ^ 1;
            }
        }
        moved
    }

    /// Finalizes a partial AutoDMA transfer (< 1,024 bytes) when the DMA channel signals
    /// [`IopDmaPeer::end`].
    fn adma_end(&mut self, core_idx: usize) {
        let c = &mut self.cores[core_idx];
        let buf = usize::from(c.adma_write_buf & 1);
        if c.adma_write_pos > 0 && !c.adma_buf_ready[buf] {
            let halfwords = usize::from(c.adma_write_pos);
            let samples = halfwords.min(ADMA_BLOCK_SAMPLES) as u16;
            c.adma_buf_ready[buf] = true;
            c.adma_buf_samples[buf] = samples;
            c.adma_write_pos = 0;
            c.adma_write_buf = (buf as u8) ^ 1;
        }
    }
}

impl Timed for Spu2 {
    fn next_event(&self) -> Cycle {
        let mut earliest_samples: Option<u64> = None;
        let irqa_in_memin = self.cores.iter().any(|k| {
            (k.attr & attr::IRQ_ENABLE) != 0 && {
                let a = k.irqa & (RAM_HALFWORDS - 1);
                (memin::CORE0_LEFT_0..memin::CORE1_RIGHT_1 + ADMA_BLOCK_SAMPLES as u32).contains(&a)
            }
        });
        let any_irqa = self.cores.iter().any(|k| (k.attr & attr::IRQ_ENABLE) != 0);

        for (core_idx, c) in self.cores.iter().enumerate() {
            if c.adma_write_active(core_idx) {
                let buf = usize::from(c.adma_read_buf & 1);
                if c.adma_buf_ready[buf] {
                    // If IRQA points into MEMIN (0x2000..0x2800), step one sample at a time so
                    // IRQA fires on the exact sample; otherwise wake at the half-buffer flip.
                    let remaining = if irqa_in_memin {
                        1u64
                    } else {
                        (ADMA_BLOCK_SAMPLES as u64)
                            .saturating_sub(u64::from(c.adma_read_pos))
                            .max(1)
                    };
                    earliest_samples =
                        Some(earliest_samples.map_or(remaining, |cur| cur.min(remaining)));
                }
            }

            // When IRQA is armed on either core, wake on active voice BRR block fetches so
            // voice-driven IRQA interrupts fire on the exact sample rather than at frame end.
            if any_irqa && c.active_voices != 0 {
                let mut active = c.active_voices;
                while active != 0 {
                    let v = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let vs = &c.voices[v];
                    let rem = if !vs.block_loaded {
                        1u64
                    } else {
                        let pitch_step = u32::from(c.voice_regs[v][2].min(0x3FFF));
                        if pitch_step == 0 {
                            continue;
                        }
                        let rem_fp = (28u32 << 12).saturating_sub(vs.pitch_counter);
                        u64::from(rem_fp.div_ceil(pitch_step)).max(1)
                    };
                    earliest_samples = Some(earliest_samples.map_or(rem, |cur| cur.min(rem)));
                }
            }
        }
        match earliest_samples {
            Some(delta) => self.sample_domain().ee_at(self.samples_done.saturating_add(delta)),
            None => NEVER,
        }
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        let target_samples = self.sample_domain().own_at(to);
        if target_samples > self.samples_done {
            self.step_samples(target_samples - self.samples_done);
        }
        self.at = to;
    }
}

impl Device for Spu2 {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        let aligned = offset & !1;
        let word = self.read_reg16(aligned);
        let byte = if (offset & 1) == 0 { word as u8 } else { (word >> 8) as u8 };
        (byte, 0)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        (self.read_reg16(offset), 0)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        let lo = self.read_reg16(offset);
        let hi = self.read_reg16(offset.wrapping_add(2));
        (u32::from(lo) | (u32::from(hi) << 16), 0)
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
        let aligned = offset & !1;
        let is_data_reg =
            (aligned / CORE_STRIDE) < CORES as u32 && (aligned % CORE_STRIDE) == reg::DATA;
        if is_data_reg {
            // Avoid a side-effecting read of reg::DATA (which reads RAM and increments TSA).
            let word = if (offset & 1) == 0 { u16::from(value) } else { u16::from(value) << 8 };
            self.write_reg16(aligned, word);
            return 0;
        }
        let cur = self.read_reg16(aligned);
        let next = if (offset & 1) == 0 {
            (cur & 0xFF00) | u16::from(value)
        } else {
            (cur & 0x00FF) | (u16::from(value) << 8)
        };
        self.write_reg16(aligned, next);
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg16(offset, value);
        0
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg16(offset, value as u16);
        self.write_reg16(offset.wrapping_add(2), (value >> 16) as u16);
        0
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.write32(offset, value as u32, now)
            + self.write32(offset.wrapping_add(4), (value >> 32) as u32, now)
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.write64(offset, value as u64, now)
            + self.write64(offset.wrapping_add(8), (value >> 64) as u64, now)
    }
}

/// [`IopDmaPeer`] handle for one SPU2 core (Core 0 = IOP DMA channel 4, Core 1 = channel 7).
pub struct CoreDma<'a> {
    spu2: &'a mut Spu2,
    core: usize,
}

impl Spu2 {
    /// Non-mutating IOP-side DMA readiness snapshot for `core` (`0` or `1`).
    #[inline]
    #[must_use]
    pub fn core_dma_dreq_ready(&self, core: usize) -> bool {
        if self.cores[core].adma_write_active(core) {
            self.cores[core].adma_needs_data(core)
        } else {
            true
        }
    }
}

impl IopDmaPeer for CoreDma<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.spu2.catch_up(now);
        if self.spu2.cores[self.core].adma_write_active(self.core) {
            self.spu2.cores[self.core].adma_needs_data(self.core)
        } else {
            // Normal SPU DMA is ready whenever ADMA is not occupying the channel.
            true
        }
    }

    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize {
        self.spu2.catch_up(now);
        if self.spu2.cores[self.core].adma_write_active(self.core) {
            // ps2tek: normal SPU DMA and AutoDMA cannot be active simultaneously.
            if dir == Direction::ToPeer {
                return self.spu2.adma_write_words(self.core, data);
            }
            return 0;
        }
        match dir {
            Direction::ToPeer => {
                for &word in data.iter() {
                    let addr0 = self.spu2.cores[self.core].tsa;
                    self.spu2.write_ram16(addr0, word as u16);
                    let addr1 = (addr0 + 1) & (RAM_HALFWORDS - 1);
                    self.spu2.write_ram16(addr1, (word >> 16) as u16);
                    self.spu2.cores[self.core].tsa = (addr1 + 1) & (RAM_HALFWORDS - 1);
                }
                data.len()
            }
            Direction::FromPeer => {
                for slot in data.iter_mut() {
                    let addr0 = self.spu2.cores[self.core].tsa;
                    let lo = self.spu2.read_ram16(addr0);
                    let addr1 = (addr0 + 1) & (RAM_HALFWORDS - 1);
                    let hi = self.spu2.read_ram16(addr1);
                    self.spu2.cores[self.core].tsa = (addr1 + 1) & (RAM_HALFWORDS - 1);
                    *slot = u32::from(lo) | (u32::from(hi) << 16);
                }
                data.len()
            }
        }
    }

    fn end(&mut self, now: Cycle) {
        self.spu2.catch_up(now);
        if self.spu2.cores[self.core].adma_write_active(self.core) {
            self.spu2.adma_end(self.core);
        }
        let c = &mut self.spu2.cores[self.core];
        c.statx = (c.statx & !statx::DMA_BUSY) | statx::DMA_READY;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::clock::EE_HZ;
    use ps2_types::sched::lazy_matches_stepped;

    #[test]
    fn the_saved_layout_of_spu2_is_pinned() {
        let mut io = StateIo::probe();
        Spu2::default().state_section(&mut io);
        let voice_shape = format!("1,4,4,4,{s}2,2,2,1,1,", s = "2,".repeat(28));
        let core_shape = format!(
            "{vr}{va}4,4,2,4,4,2,4,2,1,2,1,2,1,1,2,2,4,4,4,4,2,4,4,4,{ef}{ec}4,{vs}",
            vr = "2,".repeat(VOICES_PER_CORE * 8),
            va = "4,".repeat(VOICES_PER_CORE * 3),
            ef = "2,".repeat(45),
            ec = "2,".repeat(10),
            vs = voice_shape.repeat(VOICES_PER_CORE),
        );
        let expected = format!(
            "SPU2v5{{8,seq(1,){c}{c}2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,{sp}1,8,4,{ring}2,2,}}",
            c = core_shape,
            sp = "2,".repeat(8),
            ring = "2,".repeat(SAMPLE_RING_CAPACITY),
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn voice_brr_adpcm_adsr_kon_koff_and_looping_produce_stereo_audio() {
        let mut spu2 = Spu2::new();
        // Write a 16-byte BRR ADPCM block at halfword address 0x1000 (byte 0x2000):
        // shift = 0 (max scale), filter = 0 (direct PCM), flags = 0x03 (LOOP_END | LOOP_REPEAT).
        let base = 0x2000usize;
        spu2.ram[base] = 0x00; // shift=0, filter=0
        spu2.ram[base + 1] = 0x03; // LOOP_END | LOOP_REPEAT
        // Fill 14 data bytes with alternating +4 / -4 nibbles (0xC4 -> lo=+4, hi=-4).
        spu2.ram[base + 2..base + 16].fill(0xC4);

        // Configure Core 0 Voice 0: full L/R volume (0x3FFF), pitch 1.0x (0x1000),
        // fast attack / infinite sustain (ADSR1=0x000F, ADSR2=0x1FC0), SSA=LSA=0x1000.
        spu2.write16(0x000, 0x3FFF, 0); // VOLL
        spu2.write16(0x002, 0x3FFF, 0); // VOLR
        spu2.write16(0x004, 0x1000, 0); // PITCH = 1.0x
        spu2.write16(0x006, 0x000F, 0); // ADSR1: Ar=0 (instant), Dr=0, Sl=15
        spu2.write16(0x008, 0x1FC0, 0); // ADSR2: Sr=0x7F (hold), Rr=0
        spu2.write16(reg::VOICE_ADDRS_START, 0x0000, 0); // SSA hi
        spu2.write16(reg::VOICE_ADDRS_START + 2, 0x1000, 0); // SSA lo
        spu2.write16(reg::VOICE_ADDRS_START + 4, 0x0000, 0); // LSA hi
        spu2.write16(reg::VOICE_ADDRS_START + 6, 0x1000, 0); // LSA lo

        // Trigger Key ON on voice 0 via hardware KON_LO (+0x1A0).
        spu2.write16(reg::KON_LO, 0x0001, 0);
        assert_eq!(spu2.cores[0].active_voices, 1);

        // Advance 64 samples (2+ BRR blocks -> tests looping + ENDX + non-zero stereo output).
        let t1 = SAMPLE_DOMAIN.ee_at(64);
        spu2.catch_up(t1);
        assert_ne!(spu2.cores[0].endx & 1, 0, "LOOP_END should set ENDX bit 0");
        assert_eq!(spu2.cores[0].active_voices, 1, "LOOP_REPEAT keeps voice active");

        let mut out = [0i16; 128];
        let n = spu2.drain_samples(&mut out);
        assert_eq!(n, 128);
        let peak = out.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        assert!(peak > 1000, "expected audible BRR ADPCM peak > 1000, got {peak}");

        // Trigger Key OFF via hardware KOFF_LO (+0x1A4) and verify envelope releases to Off.
        spu2.write16(reg::KOFF_LO, 0x0001, t1);
        let t2 = SAMPLE_DOMAIN.ee_at(160);
        spu2.catch_up(t2);
        assert_eq!(spu2.cores[0].active_voices, 0, "KOFF release should silence voice");
    }

    #[test]
    fn a_second_has_48000_samples_and_44100_in_playstation_mode() {
        assert_eq!(SAMPLE_DOMAIN.own_at(EE_HZ), 48_000);
        assert_eq!(SAMPLE_DOMAIN_PS1.own_at(EE_HZ), 44_100);
    }

    #[test]
    fn normal_dma_writes_ram_and_triggers_irqa_interrupt() {
        let mut spu2 = Spu2::new();
        // Set Core 0 TSA = 0x01_0000, IRQA = 0x01_0002, and enable ATTR IRQ_ENABLE (bit 6).
        spu2.write16(reg::ATTR, attr::ENABLE_UNMUTE | attr::IRQ_ENABLE, 0);
        spu2.write16(reg::TSA_HI, 0x0001, 0);
        spu2.write16(reg::TSA_LO, 0x0000, 0);
        spu2.write16(reg::IRQA_HI, 0x0001, 0);
        spu2.write16(reg::IRQA_LO, 0x0002, 0);

        let mut payload = [0x2222_1111u32, 0x4444_3333u32];
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::ToPeer, &mut payload, 0), 2);
        assert_eq!(spu2.take_irqs().0, 1 << (IopIrq::Spu2 as u32));

        // Read back via DMA FromPeer.
        spu2.write16(reg::TSA_HI, 0x0001, 0);
        spu2.write16(reg::TSA_LO, 0x0000, 0);
        let mut read_back = [0u32; 2];
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::FromPeer, &mut read_back, 0), 2);
        assert_eq!(read_back, payload);
    }

    #[test]
    fn statx_mirrors_attr_mode_bits_and_sets_dma_ready_on_normal_dma_end() {
        let mut spu2 = Spu2::new();
        for core_idx in 0..CORES {
            let base = (core_idx as u32) * CORE_STRIDE;
            // Arm normal DMA write mode (`0xC020`, bits 5..=4 == 0b10):
            // STATX[5:0] mirrors ATTR[5:0] and DMA_READY (bit 7) clears until DMA completes.
            spu2.write16(base + reg::ATTR, 0xC020, 0);
            let armed = spu2.read16(base + reg::STATX, 0).0;
            assert_eq!(armed & statx::ATTR_MODE_MASK, 0x0020);
            assert_eq!(armed & statx::DMA_READY, 0);

            // Transfer words and finish DMA: CoreDma::end sets STATX DMA_READY (0x0080)
            // and clears DMA_BUSY (0x0400).
            let mut words = [0x1234_5678u32; 4];
            assert_eq!(spu2.core_dma(core_idx).transfer_words(Direction::ToPeer, &mut words, 0), 4);
            spu2.core_dma(core_idx).end(0);
            let done = spu2.read16(base + reg::STATX, 0).0;
            assert_eq!(done & statx::ATTR_MODE_MASK, 0x0020);
            assert_ne!(done & statx::DMA_READY, 0);
            assert_eq!(done & statx::DMA_BUSY, 0);

            // Clearing DMA mode in ATTR updates STATX[5:0] cleanly.
            spu2.write16(base + reg::ATTR, 0xC001, 0);
            let stopped = spu2.read16(base + reg::STATX, 0).0;
            assert_eq!(stopped & statx::ATTR_MODE_MASK, 0x0001);
            assert_eq!(stopped & statx::DMA_BUSY, 0);
        }
    }

    #[test]
    fn autodma_double_buffers_1024_byte_blocks_and_lazy_matches_stepped() {
        let mut spu2 = Spu2::new();
        // Core 0 bit 0 enables Core 0 ADMA; bit 0 has no effect on Core 1 (ps2tek).
        spu2.write16(CORE_STRIDE + reg::ADMA_CTRL, adma_ctrl::CORE0_WRITE, 0);
        assert!(!spu2.cores[1].adma_write_active(1));
        spu2.write16(reg::ADMA_CTRL, adma_ctrl::CORE0_WRITE, 0);
        assert!(spu2.cores[0].adma_write_active(0));
        assert!(spu2.core_dma(0).dreq(0));

        // Build one 1024-byte block (256 words): first 128 words = left (1000), next 128 = right (-1000).
        let mut block = [0u32; ADMA_BLOCK_SAMPLES];
        let l_pair = (1000i16 as u16 as u32) | ((1000i16 as u16 as u32) << 16);
        let r_pair = (-1000i16 as u16 as u32) | ((-1000i16 as u16 as u32) << 16);
        block[..128].fill(l_pair);
        block[128..].fill(r_pair);

        // Fill both double buffers (buf 0 and buf 1), then dreq drops until buf 0 finishes.
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::ToPeer, &mut block, 0), 256);
        assert!(spu2.core_dma(0).dreq(0));
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::ToPeer, &mut block, 0), 256);
        assert!(!spu2.core_dma(0).dreq(0));

        // Verify lazy_matches_stepped over 4 sample periods.
        assert!(lazy_matches_stepped(&spu2, 0, SAMPLE_DOMAIN.ee_at(4) + 50));

        // Advance through all 256 samples of buffer 0 -> buffer flips and dreq re-asserts!
        let flip_cycle = spu2.next_event();
        assert_eq!(flip_cycle, SAMPLE_DOMAIN.ee_at(ADMA_BLOCK_SAMPLES as u64));
        assert!(spu2.core_dma(0).dreq(flip_cycle));

        let mut drained = [0i16; 512];
        assert_eq!(spu2.drain_samples(&mut drained), 512);
        // Core 0 AutoDMA flows through BVOL (0x7FFF), Core 0 MVOL (0x3FFF),
        // Core 1 AVOL (0x7FFF), and Core 1 MVOL (0x3FFF) -> ~unity gain.
        for frame in drained.as_chunks::<2>().0 {
            assert!((995..=1000).contains(&frame[0]), "expected ~1000 left, got {}", frame[0]);
            assert!((-1000..=-995).contains(&frame[1]), "expected ~-1000 right, got {}", frame[1]);
        }
    }

    #[test]
    fn mixer_gates_and_volumes_control_adpcm_autodma_and_core0_routing() {
        let mut spu2 = Spu2::new();
        // Constant positive BRR block at halfword 0x1000 (byte 0x2000).
        let base = 0x2000usize;
        spu2.ram[base] = 0x00;
        spu2.ram[base + 1] = 0x03;
        spu2.ram[base + 2..base + 16].fill(0x44);

        // Configure Core 1 Voice 0.
        spu2.write16(CORE_STRIDE, 0x3FFF, 0); // VOLL
        spu2.write16(CORE_STRIDE + 2, 0x3FFF, 0); // VOLR
        spu2.write16(CORE_STRIDE + 4, 0x1000, 0); // PITCH
        spu2.write16(CORE_STRIDE + 6, 0x000F, 0); // ADSR1
        spu2.write16(CORE_STRIDE + 8, 0x1FC0, 0); // ADSR2
        spu2.write16(CORE_STRIDE + reg::VOICE_ADDRS_START + 2, 0x1000, 0);
        spu2.write16(CORE_STRIDE + reg::VOICE_ADDRS_START + 6, 0x1000, 0);
        spu2.write16(CORE_STRIDE + reg::KON_LO, 0x0001, 0);

        // Disable left dry mix via VMIXL -> left silent, right audible.
        spu2.write16(CORE_STRIDE + reg::VMIXL_LO, 0x0000, 0);
        let mut t = SAMPLE_DOMAIN.ee_at(16);
        spu2.catch_up(t);
        let mut out = [0i16; 32];
        assert_eq!(spu2.drain_samples(&mut out), 32);
        assert!(out.as_chunks::<2>().0.iter().all(|f| f[0] == 0));
        assert!(out.as_chunks::<2>().0.iter().any(|f| f[1] > 1000));

        // Mute Core 1 via ATTR (clear bit 14) -> both channels silent while voice stays active.
        spu2.write16(CORE_STRIDE + reg::VMIXL_LO, 0xFFFF, t);
        spu2.write16(CORE_STRIDE + reg::ATTR, attr::SPU_ENABLE, t);
        t += SAMPLE_DOMAIN.ee_at(16);
        spu2.catch_up(t);
        assert_eq!(spu2.drain_samples(&mut out), 32);
        assert!(out.iter().all(|&s| s == 0));
        assert_eq!(spu2.cores[1].active_voices, 1);

        // Unmute Core 1, silence voice, enable Core 1 AutoDMA and verify BVOL/MMIX gating.
        spu2.write16(CORE_STRIDE + reg::ATTR, attr::ENABLE_UNMUTE, t);
        spu2.write16(CORE_STRIDE + reg::VMIXL_LO, 0x0000, t);
        spu2.write16(CORE_STRIDE + reg::VMIXR_LO, 0x0000, t);
        spu2.write16(CORE_STRIDE + reg::ADMA_CTRL, adma_ctrl::CORE1_WRITE, t);
        let mut block = [0u32; ADMA_BLOCK_SAMPLES];
        let l_pair = (4000i16 as u16 as u32) | ((4000i16 as u16 as u32) << 16);
        let r_pair = (-4000i16 as u16 as u32) | ((-4000i16 as u16 as u32) << 16);
        block[..128].fill(l_pair);
        block[128..].fill(r_pair);
        assert_eq!(spu2.core_dma(1).transfer_words(Direction::ToPeer, &mut block, t), 256);

        // BVOL = 0 silences AutoDMA even though MEMIN samples are non-zero.
        spu2.write16(reg::C1_BVOL_L, 0x0000, t);
        spu2.write16(reg::C1_BVOL_R, 0x0000, t);
        t += SAMPLE_DOMAIN.ee_at(8);
        spu2.catch_up(t);
        let mut out16 = [0i16; 16];
        assert_eq!(spu2.drain_samples(&mut out16), 16);
        assert!(out16.iter().all(|&s| s == 0));

        // BVOL = 0x4000 (half scale) + MMIX MINR cleared -> left ~2000, right 0.
        spu2.write16(reg::C1_BVOL_L, 0x4000, t);
        spu2.write16(reg::C1_BVOL_R, 0x7FFF, t);
        spu2.write16(CORE_STRIDE + reg::MMIX, mmix::DEFAULT_DRY & !mmix::MINR, t);
        t += SAMPLE_DOMAIN.ee_at(8);
        spu2.catch_up(t);
        assert_eq!(spu2.drain_samples(&mut out16), 16);
        for frame in out16.as_chunks::<2>().0 {
            assert!((1990..=2005).contains(&frame[0]), "expected ~2000 left, got {}", frame[0]);
            assert_eq!(frame[1], 0);
        }

        // Core 0 -> Core 1 external routing: mute Core 1 ADMA, drive Core 0 ADMA,
        // verify C1_AVOL and C1 MMIX MSNDL/MSNDR gate Core 0 output.
        spu2.write16(reg::C1_BVOL_L, 0x0000, t);
        spu2.write16(reg::C1_BVOL_R, 0x0000, t);
        spu2.write16(reg::ADMA_CTRL, adma_ctrl::CORE0_WRITE, t);
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::ToPeer, &mut block, t), 256);
        spu2.write16(CORE_STRIDE + reg::MMIX, mmix::MSNDL, t);
        spu2.write16(reg::C1_AVOL_L, 0x4000, t); // half scale left
        spu2.write16(reg::C1_AVOL_R, 0x7FFF, t);
        t += SAMPLE_DOMAIN.ee_at(8);
        spu2.catch_up(t);
        assert_eq!(spu2.drain_samples(&mut out16), 16);
        for frame in out16.as_chunks::<2>().0 {
            assert!(
                (1985..=2005).contains(&frame[0]),
                "expected ~2000 Core0->Core1 left, got {}",
                frame[0]
            );
            assert_eq!(frame[1], 0, "MSNDR cleared must mute Core0->Core1 right");
        }
    }

    #[test]
    fn savestate_v2_migrates_cleanly_into_v3_with_bvol_and_volx_defaults() {
        let mut src = Spu2::new();
        src.at = 12_288;
        src.mvol_l = 0x2000;
        src.mvol_r = 0x3FFF;
        src.c1_mvol_l = 0x3FFF;
        src.c1_mvol_r = 0x1000;
        src.c1_avol_l = 0x7FFF;
        src.c1_avol_r = 0x3FFF;
        src.cores[1].voice_regs[0][0] = 0x2800; // direct VOLL
        src.cores[1].voice_regs[0][1] = 0x1800; // direct VOLR
        src.cores[1].voice_regs[0][6] = 0; // v2 did not sync VOLXL
        src.cores[1].voice_regs[0][7] = 0; // v2 did not sync VOLXR

        // Serialize exact v2 layout.
        let mut save = StateIo::save();
        save.section(SECTION, 2, |io, _| {
            io.io(&mut src.at);
            io.io(&mut src.ram);
            for c in &mut src.cores {
                io.io(&mut c.voice_regs);
                io.io(&mut c.voice_addrs);
                io.io(&mut c.kon);
                io.io(&mut c.koff);
                io.io(&mut c.attr);
                io.io(&mut c.irqa);
                io.io(&mut c.tsa);
                io.io(&mut c.adma_ctrl);
                io.io(&mut c.endx);
                io.io(&mut c.statx);
                io.io(&mut c.adma_read_buf);
                io.io(&mut c.adma_read_pos);
                io.io(&mut c.adma_write_buf);
                io.io(&mut c.adma_write_pos);
                io.io(&mut c.adma_buf_ready);
                io.io(&mut c.adma_buf_samples);
                io.io(&mut c.vmixl);
                io.io(&mut c.vmixel);
                io.io(&mut c.vmixr);
                io.io(&mut c.vmixer);
                io.io(&mut c.mmix);
                io.io(&mut c.active_voices);
                io.io(&mut c.voices);
            }
            io.io(&mut src.mvol_l);
            io.io(&mut src.mvol_r);
            io.io(&mut src.evol_l);
            io.io(&mut src.evol_r);
            io.io(&mut src.avol_l);
            io.io(&mut src.avol_r);
            io.io(&mut src.c1_mvol_l);
            io.io(&mut src.c1_mvol_r);
            io.io(&mut src.c1_evol_l);
            io.io(&mut src.c1_evol_r);
            io.io(&mut src.c1_avol_l);
            io.io(&mut src.c1_avol_r);
            io.io(&mut src.ps1_mode);
            io.io(&mut src.samples_done);
            io.io(&mut src.irq_lines);
            io.io(&mut src.sample_ring);
            io.io(&mut src.sample_head);
            io.io(&mut src.sample_len);
        });
        assert_eq!(save.failed(), None);

        let mut loaded = Spu2::new();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded.bvol_l, 0x7FFF);
        assert_eq!(loaded.bvol_r, 0x7FFF);
        assert_eq!(loaded.c1_bvol_l, 0x7FFF);
        assert_eq!(loaded.c1_bvol_r, 0x7FFF);
        assert_eq!(loaded.mvolx_l, direct_volx(0x2000));
        assert_eq!(loaded.c1_mvolx_r, direct_volx(0x1000));
        assert_eq!(loaded.cores[1].voice_regs[0][6], direct_volx(0x2800));
        assert_eq!(loaded.cores[1].voice_regs[0][7], direct_volx(0x1800));
    }

    #[test]
    fn volume_sweep_ramps_smoothly_instead_of_jumping_to_full_volume() {
        let mut spu2 = Spu2::new();
        // Start Core 1 MVOL_L at 0, then enable slow linear increasing sweep (bit 15 = 1, rate = 0x40).
        spu2.write16(reg::C1_MVOL_L, 0x0000, 0);
        assert_eq!(spu2.read16(reg::C1_MVOLX_L, 0).0, 0);
        spu2.write16(reg::C1_MVOL_L, 0x8020, 0);

        // After 16 samples, volume must have ramped gradually above 0 and stay well below full scale.
        let t1 = SAMPLE_DOMAIN.ee_at(16);
        spu2.catch_up(t1);
        let mid = spu2.read16(reg::C1_MVOLX_L, t1).0 as i16;
        assert!(mid > 0 && mid < 0x4000, "expected gradual ramp up, got {mid}");

        // Switch to decreasing linear sweep (bit 15 | bit 13, fast rate = 0x10) -> ramps back to 0.
        spu2.write16(reg::C1_MVOL_L, 0xA010, t1);
        let t2 = t1 + SAMPLE_DOMAIN.ee_at(256);
        spu2.catch_up(t2);
        let end = spu2.read16(reg::C1_MVOLX_L, t2).0 as i16;
        assert_eq!(end, 0, "decreasing sweep should settle at 0");
    }

    #[test]
    fn savestate_load_normalizes_out_of_range_indices_without_panicking() {
        let mut corrupt =
            Spu2 { sample_head: u16::MAX, sample_len: u16::MAX, ..Default::default() };
        corrupt.cores[0].adma_ctrl = adma_ctrl::CORE0_WRITE;
        corrupt.cores[0].adma_read_pos = u16::MAX;
        corrupt.cores[0].adma_write_pos = u16::MAX;
        corrupt.cores[0].adma_buf_ready = [true, false];
        corrupt.cores[0].adma_buf_samples = [9999, 9999];

        let mut save = StateIo::save();
        corrupt.state_section(&mut save);

        let mut loaded = Spu2::default();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert!(load.failed().is_none());
        assert!(usize::from(loaded.sample_head) < SAMPLE_RING_CAPACITY);
        assert!(usize::from(loaded.sample_len) <= SAMPLE_RING_CAPACITY);
        assert!(usize::from(loaded.cores[0].adma_read_pos) < ADMA_BLOCK_SAMPLES);
        assert!(usize::from(loaded.cores[0].adma_write_pos) < ADMA_BLOCK_SAMPLES * 2);

        let mut out = [0i16; 8];
        let _ = loaded.drain_samples(&mut out);
        let t = SAMPLE_DOMAIN.ee_at(2);
        loaded.catch_up(t);
        let mut words = [0u32; 2];
        let _ = loaded.core_dma(0).transfer_words(Direction::ToPeer, &mut words, t);
    }

    #[test]
    fn mutated_savestate_round_trips_and_rejects_truncated_bytes() {
        let mut original = Spu2::new();
        original.at = 49_152;
        original.mvol_l = 0x2468;
        original.mvol_r = 0x1357;
        original.evol_l = 0x0ABC;
        original.evol_r = 0x0DEF;
        original.avol_l = 0x3210;
        original.avol_r = 0x210F;
        original.bvol_l = 0x5432;
        original.bvol_r = 0x6543;
        original.mvolx_l = 0x48D0;
        original.mvolx_r = 0x26AE;
        original.c1_bvol_l = 0x7654;
        original.c1_bvol_r = 0x4321;
        original.c1_mvolx_l = 0x3332;
        original.c1_mvolx_r = 0x1110;
        original.ps1_mode = true;
        original.samples_done = 1_234;

        // Mutate 2 MB sound RAM across start, middle, and end.
        original.ram[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        original.ram[0x08_0000..0x08_0004].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        original.ram[RAM_LEN - 4..].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);

        // Mutate core/voice registers, manual FIFO/DMA state, IRQA, and AutoDMA cursors.
        for (ci, core) in original.cores.iter_mut().enumerate() {
            for (v, regs) in core.voice_regs.iter_mut().enumerate() {
                for (r, slot) in regs.iter_mut().enumerate() {
                    *slot = ((ci as u16 + 1) << 12) | ((v as u16) << 4) | (r as u16);
                }
            }
            for (v, addrs) in core.voice_addrs.iter_mut().enumerate() {
                for (s, slot) in addrs.iter_mut().enumerate() {
                    *slot = (((ci as u32 + 1) << 16) | ((v as u32) << 4) | (s as u32))
                        & (RAM_HALFWORDS - 1);
                }
            }
            core.kon = 0x00A5_5A00 ^ (ci as u32 * 0x0011_1111);
            core.koff = 0x005A_A500 ^ (ci as u32 * 0x0022_2222);
            core.attr = 0xC031 ^ (ci as u16 * 0x0105);
            core.endx = 0x0033_CC11 ^ (ci as u32 * 0x000F_0F0F);
            core.statx = 0x0080 | (ci as u16);
        }

        // Configure IRQA + TSA on Core 0 and write through manual DATA register to trigger IRQA.
        original.cores[0].attr |= attr::IRQ_ENABLE;
        original.write16(reg::IRQA_HI, 0x0002, original.at);
        original.write16(reg::IRQA_LO, 0x0004, original.at);
        original.write16(reg::TSA_HI, 0x0002, original.at);
        original.write16(reg::TSA_LO, 0x0003, original.at);
        original.write16(reg::DATA, 0x4321, original.at);
        original.write16(reg::DATA, 0x8765, original.at);
        assert_eq!(original.irq_lines, 1 << (IopIrq::Spu2 as u32));
        assert_eq!(original.cores[0].tsa, 0x0002_0005);

        // Configure Core 1 normal DMA address and transfer 2 words into sound RAM.
        let now = original.at;
        original.write16(CORE_STRIDE + reg::IRQA_HI, 0x0004, now);
        original.write16(CORE_STRIDE + reg::IRQA_LO, 0x0100, now);
        original.write16(CORE_STRIDE + reg::TSA_HI, 0x0003, now);
        original.write16(CORE_STRIDE + reg::TSA_LO, 0x0010, now);
        let mut dma_words = [0x1122_3344u32, 0x5566_7788u32];
        assert_eq!(original.core_dma(1).transfer_words(Direction::ToPeer, &mut dma_words, now), 2);

        // Populate non-default AutoDMA buffer/cursor state on both cores.
        original.cores[0].adma_ctrl = adma_ctrl::CORE0_WRITE;
        original.cores[0].adma_read_buf = 1;
        original.cores[0].adma_read_pos = 73;
        original.cores[0].adma_write_buf = 0;
        original.cores[0].adma_write_pos = 128;
        original.cores[0].adma_buf_ready = [false, true];
        original.cores[0].adma_buf_samples = [120, 256];

        original.cores[1].adma_ctrl = adma_ctrl::CORE1_WRITE;
        original.cores[1].adma_read_buf = 0;
        original.cores[1].adma_read_pos = 19;
        original.cores[1].adma_write_buf = 1;
        original.cores[1].adma_write_pos = 64;
        original.cores[1].adma_buf_ready = [true, false];
        original.cores[1].adma_buf_samples = [256, 96];

        // Populate non-default output sample ring state with non-zero head.
        original.sample_head = 14;
        original.sample_len = 24;
        for (i, slot) in original.sample_ring.iter_mut().enumerate() {
            *slot = ((i as i32 * 37) - 10_000) as i16;
        }

        let mut save = StateIo::save();
        original.state_section(&mut save);
        assert_eq!(save.failed(), None);
        let bytes = save.into_bytes();

        // Load into a differently mutated Spu2 instance and assert exact equality.
        let mut loaded = Spu2::new();
        loaded.at = 777;
        loaded.ram.fill(0xAA);
        loaded.mvol_l = 0x0001;
        loaded.mvol_r = 0x0002;
        loaded.ps1_mode = false;
        loaded.samples_done = 99_999;
        loaded.irq_lines = 0;
        loaded.sample_head = 6;
        loaded.sample_len = 4;
        loaded.sample_ring.fill(-555);
        loaded.cores[0].irqa = 0x0001_2345;
        loaded.cores[0].tsa = 0x0000_9999;
        loaded.cores[0].adma_read_pos = 5;
        loaded.cores[1].kon = 0x00FF_FFFF;

        let mut load = StateIo::load(bytes.clone());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded, original);

        // Truncated streams fail cleanly without panicking on subsequent operations.
        for cut in [0usize, 8, bytes.len() / 2, bytes.len() - 1] {
            let mut target = Spu2::new();
            let mut trunc_load = StateIo::load(bytes[..cut].to_vec());
            target.state_section(&mut trunc_load);
            assert!(trunc_load.failed().is_some(), "expected error for truncated length {cut}");
            let mut out = [0i16; 8];
            let _ = target.drain_samples(&mut out);
            let t = target.at + SAMPLE_DOMAIN.ee_at(2);
            target.catch_up(t);
            let mut words = [0u32; 2];
            let _ = target.core_dma(0).transfer_words(Direction::ToPeer, &mut words, t);
        }
    }

    #[test]
    fn step_samples_matches_scalar_across_voices_adma_sweeps_and_irqa() {
        let mut base = Spu2::new();

        // Populate several distinct BRR blocks in sound RAM:
        // Block A at hw 0x1000 (byte 0x2000): loop start + repeat, filter 1, shift 2.
        let blk_a = 0x1000usize * 2;
        base.ram[blk_a] = (1 << 4) | 2;
        base.ram[blk_a + 1] = 0x06; // LOOP_START | LOOP_REPEAT
        for i in 0..14 {
            base.ram[blk_a + 2 + i] = ((i as u8).wrapping_mul(37)).wrapping_add(0x23);
        }

        // Block B at hw 0x1008 (byte 0x2010): normal block -> Block C at 0x1010: one-shot end.
        let blk_b = 0x1008usize * 2;
        base.ram[blk_b] = (2 << 4) | 3;
        base.ram[blk_b + 1] = 0x00;
        for i in 0..14 {
            base.ram[blk_b + 2 + i] = ((i as u8).wrapping_mul(53)).wrapping_add(0x71);
        }
        let blk_c = 0x1010usize * 2;
        base.ram[blk_c] = 1;
        base.ram[blk_c + 1] = 0x01; // END (one-shot)
        for i in 0..14 {
            base.ram[blk_c + 2 + i] = ((i as u8).wrapping_mul(19)).wrapping_add(0x45);
        }

        // Core 0 setup: enabled + unmuted, non-unity MVOL/BVOL, VMIX routing mix.
        base.cores[0].attr = attr::ENABLE_UNMUTE;
        base.cores[0].mmix = mmix::SINL | mmix::SINR | mmix::MINL | mmix::MINR;
        base.cores[0].vmixl = 0b0000_0111; // v0, v1, v2 -> L; v3 -> right-only; v4 -> muted
        base.cores[0].vmixr = 0b0000_1101; // v0, v2, v3 -> R; v1 -> left-only
        base.mvol_l = 0x3800;
        base.mvol_r = 0x3400;
        base.bvol_l = 0x6000;
        base.bvol_r = 0x5800;

        // Core 0 v0: looping voice in infinite Sustain hold (fast constant-env path), fractional pitch.
        base.cores[0].voice_regs[0] = [0x3FFF, 0x3000, 0x1333, 0x000F, 0x1FC0, 0x6000, 0, 0];
        base.cores[0].voice_addrs[0] = [0x1000, 0x1000, 0x1000];
        base.cores[0].voices[0].phase = AdsrPhase::Sustain;
        base.cores[0].voices[0].env = 0x6000;

        // Core 0 v1: one-shot voice (block B -> block C) hitting ENDX + Off, left-only.
        base.cores[0].voice_regs[1] = [0x3200, 0x2000, 0x1800, 0x000F, 0x1FC0, 0x7000, 0, 0];
        base.cores[0].voice_addrs[1] = [0x1008, 0x1008, 0x1008];
        base.cores[0].voices[1].phase = AdsrPhase::Attack;
        base.cores[0].voices[1].env = 0x1000;

        // Core 0 v2: voice with env_wait > 0 and Release -> Off mid-chunk.
        base.cores[0].voice_regs[2] = [0x2800, 0x2800, 0x0C00, 0x000F, 0x0005, 0x0400, 0, 0];
        base.cores[0].voice_addrs[2] = [0x1000, 0x1000, 0x1000];
        base.cores[0].voices[2].phase = AdsrPhase::Release;
        base.cores[0].voices[2].env = 0x0400;
        base.cores[0].voices[2].env_wait = 12;

        // Core 0 v3: sweeping VOLL/VOLR (exponential decreasing + linear increasing), right-only.
        base.cores[0].voice_regs[3] =
            [0xE018, 0x8010, 0x1000, 0x000F, 0x1FC0, 0x5000, 0x7000, 0x1000];
        base.cores[0].voice_addrs[3] = [0x1000, 0x1000, 0x1000];
        base.cores[0].voices[3].phase = AdsrPhase::Sustain;
        base.cores[0].voices[3].env = 0x5000;

        // Core 0 v4: active voice muted in both VMIXL/VMIXR (exercises (false, false) pitch fast path).
        base.cores[0].voice_regs[4] = [0x3FFF, 0x3FFF, 0x1111, 0x000F, 0x1FC0, 0x7FFF, 0, 0];
        base.cores[0].voice_addrs[4] = [0x1000, 0x1000, 0x1000];
        base.cores[0].voices[4].phase = AdsrPhase::Sustain;
        base.cores[0].voices[4].env = 0x7FFF;
        base.cores[0].active_voices = 0b0001_1111;

        // Core 1 setup: enabled + unmuted, Core 0 -> Core 1 AVOL routing, AutoDMA across buffer flip,
        // plus sweeping C1_MVOL_L and IRQA inside Core 1 MEMIN buffer 1.
        base.cores[1].attr = attr::ENABLE_UNMUTE | attr::IRQ_ENABLE;
        base.cores[1].mmix =
            mmix::SINL | mmix::SINR | mmix::MINL | mmix::MINR | mmix::MSNDL | mmix::MSNDR;
        base.cores[1].vmixl = 0b0011;
        base.cores[1].vmixr = 0b0011;
        base.c1_avol_l = 0x5000;
        base.c1_avol_r = 0x6000;
        base.c1_bvol_l = 0x7000;
        base.c1_bvol_r = 0x6800;
        base.c1_mvol_l = 0x8014; // Linear increasing sweep
        base.c1_mvolx_l = 0x2000;
        base.c1_mvol_r = 0x3C00; // Direct

        // Core 1 v0: active looping voice with zero pitch (exercises pitch_step == 0).
        base.cores[1].voice_regs[0] = [0x2400, 0x2600, 0x0000, 0x000F, 0x1FC0, 0x4000, 0, 0];
        base.cores[1].voice_addrs[0] = [0x1000, 0x1000, 0x1000];
        base.cores[1].voices[0].phase = AdsrPhase::Sustain;
        base.cores[1].voices[0].env = 0x4000;
        base.cores[1].active_voices = 0b0001;

        // Populate AutoDMA buffers on Core 0 (partial buffer 0) and Core 1 (full buf 0 + partial buf 1).
        base.cores[0].adma_ctrl = adma_ctrl::CORE0_WRITE;
        base.cores[0].adma_read_buf = 0;
        base.cores[0].adma_read_pos = 244;
        base.cores[0].adma_buf_ready = [true, false];
        base.cores[0].adma_buf_samples = [250, 0];

        base.cores[1].adma_ctrl = adma_ctrl::CORE1_WRITE;
        base.cores[1].adma_read_buf = 0;
        base.cores[1].adma_read_pos = 240;
        base.cores[1].adma_buf_ready = [true, true];
        base.cores[1].adma_buf_samples = [256, 20];
        base.cores[1].irqa = memin::CORE1_LEFT_1 + 7; // Hit during buffer 1 read

        for core_idx in 0..CORES {
            for buf in 0..2 {
                let (lb, rb) = memin::bases(core_idx, buf);
                for s in 0..ADMA_BLOCK_SAMPLES {
                    let lv =
                        ((s as i32 * 97 + core_idx as i32 * 1000 - 12000) as i16).to_le_bytes();
                    let rv = ((s as i32 * -83 + buf as i32 * 500 + 8000) as i16).to_le_bytes();
                    let l_off = ((lb as usize) + s) * 2;
                    let r_off = ((rb as usize) + s) * 2;
                    base.ram[l_off..l_off + 2].copy_from_slice(&lv);
                    base.ram[r_off..r_off + 2].copy_from_slice(&rv);
                }
            }
        }

        // Start sample_ring near wraparound to test ring boundary wrapping & overflow.
        base.sample_head = (SAMPLE_RING_CAPACITY - 16) as u16;
        base.sample_len = 10;
        for i in 0..10 {
            base.sample_ring[(usize::from(base.sample_head) + i) % SAMPLE_RING_CAPACITY] =
                (i as i16) * 111;
        }

        let mut chunked = base.clone();
        let mut scalar = base;

        for &batch in &[1u64, 17, 64, 130, 500] {
            chunked.step_samples(batch);
            for _ in 0..batch {
                scalar.step_sample_scalar();
            }
            assert_eq!(chunked, scalar, "mismatch after batch={batch}");
        }

        // Verify IRQA fired from MEMIN buffer 1 and ENDX latched for one-shot v1.
        assert_ne!(chunked.irq_lines & (1 << (IopIrq::Spu2 as u32)), 0);
        assert_ne!(chunked.cores[0].endx & (1 << 1), 0);

        // Verify bulk drain_samples across wraparound matches element-by-element.
        let mut out_c = [0i16; 1024];
        let mut out_s = [0i16; 1024];
        let nc = chunked.drain_samples(&mut out_c);
        let ns = scalar.drain_samples(&mut out_s);
        assert_eq!(nc, ns);
        assert_eq!(&out_c[..nc], &out_s[..ns]);
        assert_eq!(chunked, scalar);

        // Also verify muted ATTR paths (Core 0 muted, then Core 1 muted) match scalar bit-for-bit.
        chunked.cores[0].attr = 0;
        scalar.cores[0].attr = 0;
        chunked.mvol_l = 0xA010; // Sweeping while muted
        scalar.mvol_l = 0xA010;
        chunked.step_samples(75);
        for _ in 0..75 {
            scalar.step_sample_scalar();
        }
        assert_eq!(chunked, scalar, "mismatch with Core 0 muted");

        chunked.cores[1].attr = 0;
        scalar.cores[1].attr = 0;
        chunked.step_samples(80);
        for _ in 0..80 {
            scalar.step_sample_scalar();
        }
        assert_eq!(chunked, scalar, "mismatch with Core 1 muted");
    }

    #[test]
    fn step_samples_silent_fast_path_matches_scalar_including_sweeps_and_ring_wrap() {
        let mut base = Spu2::new();
        base.mvol_l = 0xA012; // Sweeping master volume
        base.mvolx_l = 0x6000;
        base.c1_mvol_r = 0x8010;
        base.c1_mvolx_r = 0x1000;
        base.sample_head = (SAMPLE_RING_CAPACITY - 6) as u16;
        base.sample_len = 20;
        base.sample_ring.fill(0x1234);

        let mut chunked = base.clone();
        let mut scalar = base;

        for &batch in &[15u64, 200, 2500] {
            chunked.step_samples(batch);
            for _ in 0..batch {
                scalar.step_sample_scalar();
            }
            assert_eq!(chunked, scalar, "silent fast-path mismatch after batch={batch}");
        }
    }

    #[test]
    fn endx_write_clears_core_end_flags_independently() {
        let mut spu2 = Spu2::new();
        spu2.cores[0].endx = 0x00AB_CDEF;
        spu2.cores[1].endx = 0x0012_3456;

        // Writing any non-zero value to Core 0 ENDX_LO clears Core 0 flags only.
        spu2.write16(reg::ENDX_LO, 0x0001, 0);
        assert_eq!(spu2.read16(reg::ENDX_LO, 0).0, 0);
        assert_eq!(spu2.read16(reg::ENDX_HI, 0).0, 0);
        assert_eq!(spu2.cores[0].endx, 0);
        assert_eq!(spu2.cores[1].endx, 0x0012_3456);

        // Writing to Core 1 ENDX_HI clears Core 1 flags.
        spu2.write16(CORE_STRIDE + reg::ENDX_HI, 0x00FF, 0);
        assert_eq!(spu2.read16(CORE_STRIDE + reg::ENDX_LO, 0).0, 0);
        assert_eq!(spu2.read16(CORE_STRIDE + reg::ENDX_HI, 0).0, 0);
        assert_eq!(spu2.cores[1].endx, 0);
    }

    #[test]
    fn core1_autodma_double_buffer_dreq_mixing_and_statx() {
        let mut spu2 = Spu2::new();
        // Bit 0 has no effect on Core 1; bit 1 enables Core 1 AutoDMA write.
        spu2.write16(CORE_STRIDE + reg::ADMA_CTRL, adma_ctrl::CORE0_WRITE, 0);
        assert!(!spu2.cores[1].adma_write_active(1));
        spu2.write16(CORE_STRIDE + reg::ADMA_CTRL, adma_ctrl::CORE1_WRITE, 0);
        assert!(spu2.cores[1].adma_write_active(1));
        assert!(spu2.core_dma_dreq_ready(1));

        // Build two 1024-byte blocks with distinct stereo PCM amplitudes.
        let mut blk0 = [0u32; ADMA_BLOCK_SAMPLES];
        let l0 = (2400i16 as u16 as u32) | ((2400i16 as u16 as u32) << 16);
        let r0 = (-1800i16 as u16 as u32) | ((-1800i16 as u16 as u32) << 16);
        blk0[..128].fill(l0);
        blk0[128..].fill(r0);

        let mut blk1 = [0u32; ADMA_BLOCK_SAMPLES];
        let l1 = (-3200i16 as u16 as u32) | ((-3200i16 as u16 as u32) << 16);
        let r1 = (1600i16 as u16 as u32) | ((1600i16 as u16 as u32) << 16);
        blk1[..128].fill(l1);
        blk1[128..].fill(r1);

        assert_eq!(spu2.core_dma(1).transfer_words(Direction::ToPeer, &mut blk0, 0), 256);
        assert!(spu2.core_dma_dreq_ready(1));
        assert_eq!(spu2.core_dma(1).transfer_words(Direction::ToPeer, &mut blk1, 0), 256);
        assert!(!spu2.core_dma_dreq_ready(1));
        spu2.core_dma(1).end(0);
        assert_ne!(spu2.read16(CORE_STRIDE + reg::STATX, 0).0 & statx::DMA_READY, 0);

        // Advance through buf 0 -> dreq re-asserts and output matches blk0.
        let flip1 = spu2.next_event();
        assert_eq!(flip1, SAMPLE_DOMAIN.ee_at(ADMA_BLOCK_SAMPLES as u64));
        assert!(spu2.core_dma(1).dreq(flip1));
        let mut out = [0i16; 512];
        assert_eq!(spu2.drain_samples(&mut out), 512);
        for f in out.as_chunks::<2>().0 {
            assert!((2390..=2400).contains(&f[0]), "expected ~2400 L, got {}", f[0]);
            assert!((-1800..=-1790).contains(&f[1]), "expected ~-1800 R, got {}", f[1]);
        }

        // Advance through buf 1 -> output matches blk1.
        let flip2 = spu2.next_event();
        assert_eq!(flip2, SAMPLE_DOMAIN.ee_at((ADMA_BLOCK_SAMPLES * 2) as u64));
        spu2.catch_up(flip2);
        assert_eq!(spu2.drain_samples(&mut out), 512);
        for f in out.as_chunks::<2>().0 {
            assert!((-3200..=-3190).contains(&f[0]), "expected ~-3200 L, got {}", f[0]);
            assert!((1590..=1600).contains(&f[1]), "expected ~1600 R, got {}", f[1]);
        }
    }

    #[test]
    fn pmon_non_esa_registers_round_trip_and_v3_savestate_migrates() {
        let mut spu2 = Spu2::new();
        for core_idx in 0..CORES {
            let base = (core_idx as u32) * CORE_STRIDE;
            spu2.write16(base + reg::PMON_LO, 0xA55A, 0);
            spu2.write16(base + reg::PMON_HI, 0xFF3C, 0);
            assert_eq!(spu2.read16(base + reg::PMON_LO, 0).0, 0xA55A);
            assert_eq!(spu2.read16(base + reg::PMON_HI, 0).0, 0x003C);

            spu2.write16(base + reg::NON_LO, 0x1234, 0);
            spu2.write16(base + reg::NON_HI, 0xFF56, 0);
            assert_eq!(spu2.read16(base + reg::NON_LO, 0).0, 0x1234);
            assert_eq!(spu2.read16(base + reg::NON_HI, 0).0, 0x0056);

            spu2.write16(base + reg::ESA_HI, 0x000E, 0);
            spu2.write16(base + reg::ESA_LO, 0xFFF8, 0);
            assert_eq!(spu2.read16(base + reg::ESA_HI, 0).0, 0x000E);
            assert_eq!(spu2.read16(base + reg::ESA_LO, 0).0, 0xFFF8);
            assert_eq!(spu2.cores[core_idx].esa, 0x000E_FFF8);
        }

        // Serialize exact v3 layout and verify clean migration into v4.
        let mut src = Spu2::new();
        src.at = 24_576;
        src.cores[0].vmixl = 0x0000_FFFF;
        src.cores[1].mmix = 0x0FCC;
        src.bvol_l = 0x5000;
        src.c1_bvol_r = 0x6000;
        let mut save = StateIo::save();
        save.section(SECTION, 3, |io, _| {
            io.io(&mut src.at);
            io.io(&mut src.ram);
            for c in &mut src.cores {
                io.io(&mut c.voice_regs);
                io.io(&mut c.voice_addrs);
                io.io(&mut c.kon);
                io.io(&mut c.koff);
                io.io(&mut c.attr);
                io.io(&mut c.irqa);
                io.io(&mut c.tsa);
                io.io(&mut c.adma_ctrl);
                io.io(&mut c.endx);
                io.io(&mut c.statx);
                io.io(&mut c.adma_read_buf);
                io.io(&mut c.adma_read_pos);
                io.io(&mut c.adma_write_buf);
                io.io(&mut c.adma_write_pos);
                io.io(&mut c.adma_buf_ready);
                io.io(&mut c.adma_buf_samples);
                io.io(&mut c.vmixl);
                io.io(&mut c.vmixel);
                io.io(&mut c.vmixr);
                io.io(&mut c.vmixer);
                io.io(&mut c.mmix);
                io.io(&mut c.active_voices);
                io.io(&mut c.voices);
            }
            io.io(&mut src.mvol_l);
            io.io(&mut src.mvol_r);
            io.io(&mut src.evol_l);
            io.io(&mut src.evol_r);
            io.io(&mut src.avol_l);
            io.io(&mut src.avol_r);
            io.io(&mut src.bvol_l);
            io.io(&mut src.bvol_r);
            io.io(&mut src.mvolx_l);
            io.io(&mut src.mvolx_r);
            io.io(&mut src.c1_mvol_l);
            io.io(&mut src.c1_mvol_r);
            io.io(&mut src.c1_evol_l);
            io.io(&mut src.c1_evol_r);
            io.io(&mut src.c1_avol_l);
            io.io(&mut src.c1_avol_r);
            io.io(&mut src.c1_bvol_l);
            io.io(&mut src.c1_bvol_r);
            io.io(&mut src.c1_mvolx_l);
            io.io(&mut src.c1_mvolx_r);
            io.io(&mut src.ps1_mode);
            io.io(&mut src.samples_done);
            io.io(&mut src.irq_lines);
            io.io(&mut src.sample_ring);
            io.io(&mut src.sample_head);
            io.io(&mut src.sample_len);
        });
        assert_eq!(save.failed(), None);

        let mut loaded = Spu2::new();
        loaded.cores[0].pmon = 0xFFFF;
        loaded.cores[1].esa = 0x1234;
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded.at, 24_576);
        assert_eq!(loaded.cores[0].vmixl, 0x0000_FFFF);
        assert_eq!(loaded.cores[1].mmix, 0x0FCC);
        assert_eq!(loaded.bvol_l, 0x5000);
        assert_eq!(loaded.c1_bvol_r, 0x6000);
        assert_eq!(loaded.cores[0].pmon, 0);
        assert_eq!(loaded.cores[0].non, 0);
        assert_eq!(loaded.cores[1].esa, 0);
    }

    #[test]
    fn voice_irqa_schedules_next_event_matches_full_brr_block_and_lazy_matches_stepped() {
        let mut spu2 = Spu2::new();
        // Block 0 at hw 0x1000..0x1008 (normal), Block 1 at hw 0x1008..0x1010 (loop repeat).
        let b0 = 0x1000usize * 2;
        spu2.ram[b0] = 0x00;
        spu2.ram[b0 + 1] = 0x00;
        spu2.ram[b0 + 2..b0 + 16].fill(0x22);
        let b1 = 0x1008usize * 2;
        spu2.ram[b1] = 0x00;
        spu2.ram[b1 + 1] = 0x03;
        spu2.ram[b1 + 2..b1 + 16].fill(0x44);

        // Configure Core 1 voice 0 at 1.0x pitch, starting at 0x1000, with IRQA inside
        // block 1 at halfword 0x100D (offset +5 inside the 8-halfword BRR block).
        spu2.write16(CORE_STRIDE, 0x3FFF, 0); // VOLL
        spu2.write16(CORE_STRIDE + 2, 0x3FFF, 0); // VOLR
        spu2.write16(CORE_STRIDE + 4, 0x1000, 0); // PITCH = 1.0x
        spu2.write16(CORE_STRIDE + 6, 0x000F, 0); // ADSR1
        spu2.write16(CORE_STRIDE + 8, 0x1FC0, 0); // ADSR2
        spu2.write16(CORE_STRIDE + reg::VOICE_ADDRS_START + 2, 0x1000, 0); // SSA
        spu2.write16(CORE_STRIDE + reg::VOICE_ADDRS_START + 6, 0x1000, 0); // LSA
        spu2.write16(CORE_STRIDE + reg::ATTR, attr::ENABLE_UNMUTE | attr::IRQ_ENABLE, 0);
        spu2.write16(CORE_STRIDE + reg::IRQA_HI, 0x0000, 0);
        spu2.write16(CORE_STRIDE + reg::IRQA_LO, 0x100D, 0);
        spu2.write16(CORE_STRIDE + reg::KON_LO, 0x0001, 0);

        // First event wakes on sample 1 to decode block 0; lazy_matches_stepped holds across
        // both the initial fetch and block 1's IRQA hit at sample 28.
        assert_eq!(spu2.next_event(), SAMPLE_DOMAIN.ee_at(1));
        assert!(lazy_matches_stepped(&spu2, 0, SAMPLE_DOMAIN.ee_at(30)));

        // Advance to sample 1 (block 0 decoded, no IRQA yet).
        let t1 = spu2.next_event();
        spu2.catch_up(t1);
        assert_eq!(spu2.take_irqs().0, 0);

        // Next scheduled event is exactly 27 samples later (sample 28 -> block 1 fetch -> IRQA).
        let t2 = spu2.next_event();
        assert_eq!(t2, SAMPLE_DOMAIN.ee_at(28));
        spu2.catch_up(t2);
        assert_eq!(spu2.take_irqs().0, 1 << (IopIrq::Spu2 as u32));
    }

    #[test]
    fn one_shot_brr_end_updates_nax_to_lsa_and_matches_scalar() {
        let mut base = Spu2::new();
        let b0 = 0x1200usize * 2;
        base.ram[b0] = 0x00;
        base.ram[b0 + 1] = 0x01; // One-shot END (LOOP_END without LOOP_REPEAT)
        base.ram[b0 + 2..b0 + 16].fill(0x33);

        base.write16(0x000, 0x3FFF, 0);
        base.write16(0x002, 0x3FFF, 0);
        base.write16(0x004, 0x1000, 0);
        base.write16(0x006, 0x000F, 0);
        base.write16(0x008, 0x1FC0, 0);
        base.write16(reg::VOICE_ADDRS_START + 2, 0x1200, 0); // SSA
        base.write16(reg::VOICE_ADDRS_START + 6, 0x1400, 0); // LSA
        base.write16(reg::KON_LO, 0x0001, 0);

        let mut chunked = base.clone();
        let mut scalar = base;
        chunked.step_samples(32);
        for _ in 0..32 {
            scalar.step_sample_scalar();
        }
        assert_eq!(chunked, scalar);
        assert_eq!(chunked.cores[0].active_voices, 0);
        assert_ne!(chunked.cores[0].endx & 1, 0);
        assert_eq!(chunked.cores[0].voice_addrs[0][2], 0x1400, "one-shot END loads NAX from LSA");
    }

    #[test]
    fn effect_and_spdif_registers_round_trip_and_v4_savestate_migrates() {
        let mut spu2 = Spu2::new();
        // Per-core effect/reverb params (+0x2E4..=0x33C including EEA at +0x33C).
        for core_idx in 0..CORES {
            let base = (core_idx as u32) * CORE_STRIDE;
            spu2.write16(base + reg::EFFECT_REGS_START, 0x1234 + core_idx as u16, 0);
            spu2.write16(base + 0x33C, 0x000F - core_idx as u16, 0);
            assert_eq!(spu2.read16(base + reg::EFFECT_REGS_START, 0).0, 0x1234 + core_idx as u16);
            assert_eq!(spu2.read16(base + 0x33C, 0).0, 0x000F - core_idx as u16);
        }
        // Per-core effect filter coefs (0x774..=0x786, 0x79C..=0x7AE) and SPDIF (0x7C0..=0x7CE).
        spu2.write16(reg::C0_EFFECT_COEFS_START, 0x2222, 0);
        spu2.write16(reg::C1_EFFECT_COEFS_END - 2, 0x3333, 0);
        spu2.write16(reg::SPDIF_START, 0x0020, 0);
        spu2.write16(reg::SPDIF_START + 6, 0x0900, 0);
        assert_eq!(spu2.read16(reg::C0_EFFECT_COEFS_START, 0).0, 0x2222);
        assert_eq!(spu2.read16(reg::C1_EFFECT_COEFS_END - 2, 0).0, 0x3333);
        assert_eq!(spu2.read16(reg::SPDIF_START, 0).0, 0x0020);
        assert_eq!(spu2.read16(reg::SPDIF_START + 6, 0).0, 0x0900);

        // Serialize exact v4 layout and verify clean migration into v5.
        let mut src = Spu2::new();
        src.at = 36_864;
        src.cores[0].pmon = 0x0001_0002;
        src.cores[1].esa = 0x000D_BE00;
        let mut save = StateIo::save();
        save.section(SECTION, 4, |io, _| {
            io.io(&mut src.at);
            io.io(&mut src.ram);
            for c in &mut src.cores {
                io.io(&mut c.voice_regs);
                io.io(&mut c.voice_addrs);
                io.io(&mut c.kon);
                io.io(&mut c.koff);
                io.io(&mut c.attr);
                io.io(&mut c.irqa);
                io.io(&mut c.tsa);
                io.io(&mut c.adma_ctrl);
                io.io(&mut c.endx);
                io.io(&mut c.statx);
                io.io(&mut c.adma_read_buf);
                io.io(&mut c.adma_read_pos);
                io.io(&mut c.adma_write_buf);
                io.io(&mut c.adma_write_pos);
                io.io(&mut c.adma_buf_ready);
                io.io(&mut c.adma_buf_samples);
                io.io(&mut c.vmixl);
                io.io(&mut c.vmixel);
                io.io(&mut c.vmixr);
                io.io(&mut c.vmixer);
                io.io(&mut c.mmix);
                io.io(&mut c.pmon);
                io.io(&mut c.non);
                io.io(&mut c.esa);
                io.io(&mut c.active_voices);
                io.io(&mut c.voices);
            }
            io.io(&mut src.mvol_l);
            io.io(&mut src.mvol_r);
            io.io(&mut src.evol_l);
            io.io(&mut src.evol_r);
            io.io(&mut src.avol_l);
            io.io(&mut src.avol_r);
            io.io(&mut src.bvol_l);
            io.io(&mut src.bvol_r);
            io.io(&mut src.mvolx_l);
            io.io(&mut src.mvolx_r);
            io.io(&mut src.c1_mvol_l);
            io.io(&mut src.c1_mvol_r);
            io.io(&mut src.c1_evol_l);
            io.io(&mut src.c1_evol_r);
            io.io(&mut src.c1_avol_l);
            io.io(&mut src.c1_avol_r);
            io.io(&mut src.c1_bvol_l);
            io.io(&mut src.c1_bvol_r);
            io.io(&mut src.c1_mvolx_l);
            io.io(&mut src.c1_mvolx_r);
            io.io(&mut src.ps1_mode);
            io.io(&mut src.samples_done);
            io.io(&mut src.irq_lines);
            io.io(&mut src.sample_ring);
            io.io(&mut src.sample_head);
            io.io(&mut src.sample_len);
        });
        assert_eq!(save.failed(), None);

        let mut loaded = Spu2::new();
        loaded.cores[0].effect_regs[44] = 0xFFFF;
        loaded.spdif_regs[0] = 0xFFFF;
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded.at, 36_864);
        assert_eq!(loaded.cores[0].pmon, 0x0001_0002);
        assert_eq!(loaded.cores[1].esa, 0x000D_BE00);
        assert_eq!(loaded.cores[0].effect_regs, [0; 45]);
        assert_eq!(loaded.cores[1].effect_coefs, [0; 10]);
        assert_eq!(loaded.spdif_regs, [0; 8]);
    }

    #[test]
    fn irqa_is_gated_by_attr_irq_enable_bit_and_matches_zero_address() {
        let mut spu2 = Spu2::new();

        // With ATTR bit 6 clear (0xC080), IRQA matches on DMA, manual DATA, and BRR fetches
        // must not raise IopIrq::Spu2 or force per-block next_event wakeups.
        spu2.write16(CORE_STRIDE + reg::ATTR, 0xC080, 0);
        spu2.write16(CORE_STRIDE + reg::IRQA_HI, 0x0000, 0);
        spu2.write16(CORE_STRIDE + reg::IRQA_LO, 0x1000, 0);
        spu2.write16(CORE_STRIDE + reg::TSA_HI, 0x0000, 0);
        spu2.write16(CORE_STRIDE + reg::TSA_LO, 0x1000, 0);
        spu2.write16(CORE_STRIDE + reg::DATA, 0x1234, 0);
        assert_eq!(spu2.take_irqs().0, 0, "IRQA must stay silent when ATTR bit 6 is clear");

        let b0 = 0x1000usize * 2;
        spu2.ram[b0] = 0x00;
        spu2.ram[b0 + 1] = 0x03;
        spu2.ram[b0 + 2..b0 + 16].fill(0x22);
        spu2.write16(CORE_STRIDE, 0x3FFF, 0);
        spu2.write16(CORE_STRIDE + 2, 0x3FFF, 0);
        spu2.write16(CORE_STRIDE + 4, 0x1000, 0);
        spu2.write16(CORE_STRIDE + 6, 0x000F, 0);
        spu2.write16(CORE_STRIDE + 8, 0x1FC0, 0);
        spu2.write16(CORE_STRIDE + reg::VOICE_ADDRS_START + 2, 0x1000, 0);
        spu2.write16(CORE_STRIDE + reg::VOICE_ADDRS_START + 6, 0x1000, 0);
        spu2.write16(CORE_STRIDE + reg::KON_LO, 0x0001, 0);
        assert_eq!(spu2.next_event(), NEVER, "disabled IRQA must not schedule voice wakeups");
        spu2.catch_up(SAMPLE_DOMAIN.ee_at(4));
        assert_eq!(spu2.take_irqs().0, 0);

        // Enabling ATTR bit 6 (0xC0C0, as observed on retail Klonoa 2) schedules exact wakeups
        // and raises IopIrq::Spu2 on the next BRR block fetch matching IRQA.
        let t0 = spu2.at;
        spu2.write16(CORE_STRIDE + reg::ATTR, 0xC0C0, t0);
        let ev = spu2.next_event();
        assert_ne!(ev, NEVER);
        assert!(lazy_matches_stepped(&spu2, t0, ev + SAMPLE_DOMAIN.ee_at(2)));
        spu2.catch_up(ev);
        assert_eq!(spu2.take_irqs().0, 1 << (IopIrq::Spu2 as u32));

        // Enabling ATTR bit 6 also allows IRQA == 0x00000 to fire.
        spu2.write16(reg::ATTR, attr::ENABLE_UNMUTE | attr::IRQ_ENABLE, ev);
        spu2.write16(reg::IRQA_HI, 0x0000, ev);
        spu2.write16(reg::IRQA_LO, 0x0000, ev);
        spu2.write16(reg::TSA_HI, 0x0000, ev);
        spu2.write16(reg::TSA_LO, 0x0000, ev);
        spu2.write16(reg::DATA, 0xBEEF, ev);
        assert_eq!(spu2.take_irqs().0, 1 << (IopIrq::Spu2 as u32));
    }
}
