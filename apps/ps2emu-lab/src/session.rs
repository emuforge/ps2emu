//! Headless PlayStation 2 session driver over `ps2-core`.
//!
//! Loads standalone `.elf` executables or optical discs (`.iso`, `.cue`, `.chd`)
//! strictly read-only, boots discs through our built-in `ps2-bios` (and
//! sideloads standalone `.elf`s with the built-in EE kernel overlay), attaches
//! a DualShock 2 controller on port 0, reads out 1x RGBA8888 frames from GS
//! VRAM via PCRTC display registers, encodes JPEGs with `jpeg-encoder`,
//! computes 32x24 [`Print`] fingerprints, tracks SPU2 `audio_peak`, and
//! supports savestate round-trips and control proving.

use std::path::Path;

use forge_disc::Disc;
#[cfg(any(unix, test))]
use forge_lab::picture::Control;
use forge_lab::picture::Print;
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use ps2_core::elf;
use ps2_core::{DEFAULT_SIDELOAD_SP, Machine, PowerOn, Settings, VideoStandard};
use ps2_sio2::memcard::{CARD_BYTE_SIZE, MemcardState};
use ps2_sio2::pad::{Pad, PadInput, buttons};

use crate::identify::{self, MediaKind, TitleIdentity};

/// Downsampled fingerprint dimensions matching `forge-sweep`.
const PRINT_WIDTH: usize = 32;
const PRINT_HEIGHT: usize = 24;

/// Default JPEG quality matching `forge-sweep`.
pub(crate) const JPEG_QUALITY: u8 = 80;

/// Scratch buffer length (in `i16` samples) for draining SPU2 PCM per frame.
const AUDIO_SCRATCH_SAMPLES: usize = 4096;

/// Maps one canonical DualShock 2 button name (`m5-design.md` Section 3) to its
/// active-low bitmask and optional pressure array index (`0..12`, ps2tek order:
/// Right, Left, Up, Down, Triangle, Circle, Cross, Square, L1, R1, L2, R2).
pub(crate) fn button_bit_and_pressure(name: &str) -> Option<(u16, Option<usize>)> {
    match name.to_ascii_lowercase().as_str() {
        "right" => Some((buttons::RIGHT, Some(0))),
        "left" => Some((buttons::LEFT, Some(1))),
        "up" => Some((buttons::UP, Some(2))),
        "down" => Some((buttons::DOWN, Some(3))),
        "triangle" => Some((buttons::TRIANGLE, Some(4))),
        "circle" => Some((buttons::CIRCLE, Some(5))),
        "cross" => Some((buttons::CROSS, Some(6))),
        "square" => Some((buttons::SQUARE, Some(7))),
        "l1" => Some((buttons::L1, Some(8))),
        "r1" => Some((buttons::R1, Some(9))),
        "l2" => Some((buttons::L2, Some(10))),
        "r2" => Some((buttons::R2, Some(11))),
        "l3" => Some((buttons::L3, None)),
        "r3" => Some((buttons::R3, None)),
        "select" => Some((buttons::SELECT, None)),
        "start" => Some((buttons::START, None)),
        _ => None,
    }
}

/// Builds a DualShock 2 [`PadInput`] with the named buttons pressed.
pub(crate) fn pad_input_for_buttons(names: &[String]) -> Result<PadInput, String> {
    let mut input = PadInput::default();
    for name in names {
        let Some((bit, pressure_idx)) = button_bit_and_pressure(name) else {
            return Err(format!("unknown PS2 button '{name}'"));
        };
        input.buttons &= !bit;
        if let Some(idx) = pressure_idx {
            input.pressures[idx] = 0xFF;
        }
    }
    Ok(input)
}

/// Converts milliseconds into a whole frame count at `rate` Hz (minimum 1 when
/// `ms > 0`).
#[cfg(any(unix, test))]
pub(crate) fn ms_to_frames(ms: u64, rate: f64) -> u32 {
    if ms == 0 {
        return 0;
    }
    ((ms as f64 * rate / 1000.0).round() as u32).max(1)
}

/// Fast non-cryptographic 64-bit hash for frame determinism comparisons.
pub(crate) fn hash_bytes(mut h: u64, data: &[u8]) -> u64 {
    let (words, rest) = data.as_chunks::<8>();
    for word in words {
        h = (h ^ u64::from_le_bytes(*word)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    rest.iter().fold(h, |acc, &byte| (acc ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3))
}

/// Downsamples an RGBA8888 picture into a 32x24 [`Print`].
pub(crate) fn print_of_rgba(width: usize, height: usize, rgba: &[u8]) -> Option<Print> {
    if width < PRINT_WIDTH || height < PRINT_HEIGHT || rgba.len() != width * height * 4 {
        return None;
    }
    let mut small = Vec::with_capacity(PRINT_WIDTH * PRINT_HEIGHT * 4);
    for cell in 0..PRINT_WIDTH * PRINT_HEIGHT {
        let (col, row) = (cell % PRINT_WIDTH, cell / PRINT_WIDTH);
        let x_range = col * width / PRINT_WIDTH..(col + 1) * width / PRINT_WIDTH;
        let y_range = row * height / PRINT_HEIGHT..(row + 1) * height / PRINT_HEIGHT;
        let count = x_range.len() * y_range.len();
        let mut sum = [0usize; 3];
        for y in y_range {
            for x in x_range.clone() {
                let off = (y * width + x) * 4;
                sum[0] += usize::from(rgba[off]);
                sum[1] += usize::from(rgba[off + 1]);
                sum[2] += usize::from(rgba[off + 2]);
            }
        }
        small.push((sum[0] / count) as u8);
        small.push((sum[1] / count) as u8);
        small.push((sum[2] / count) as u8);
        small.push(0xFF);
    }
    Print::from_rgba(PRINT_WIDTH as u32, PRINT_HEIGHT as u32, &small)
}

/// Encodes an RGBA8888 frame buffer as a baseline RGB JPEG.
pub(crate) fn encode_jpeg_rgba(
    width: usize,
    height: usize,
    rgba: &[u8],
    quality: u8,
) -> Result<Vec<u8>, String> {
    let expected = width.saturating_mul(height).saturating_mul(4);
    if expected == 0 || rgba.len() != expected {
        return Err("picture dimensions do not match RGBA buffer".into());
    }
    let w = u16::try_from(width).map_err(|e| e.to_string())?;
    let h = u16::try_from(height).map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    let mut data = Vec::new();
    let mut encoder = Encoder::new(&mut data, quality);
    encoder.set_sampling_factor(SamplingFactor::R_4_4_4);
    encoder.encode(&rgb, w, h, ColorType::Rgb).map_err(|e| e.to_string())?;
    Ok(data)
}

/// A live headless PlayStation 2 console running one title.
pub(crate) struct Ps2Session {
    machine: Machine,
    /// Canonical identity of the loaded title.
    #[cfg(any(unix, test))]
    pub identity: TitleIdentity,
    rgba_buf: Vec<u8>,
    audio_buf: Vec<i16>,
    width: usize,
    height: usize,
    #[cfg(any(unix, test))]
    frames: u64,
    audio_peak: u16,
    last_audio_hash: u64,
}

impl Ps2Session {
    /// Opens a standalone `.elf` or optical disc image (`.iso`, `.cue`, `.chd`)
    /// strictly read-only and boots it in a headless [`Machine`].
    pub(crate) fn open(path: &Path, identity: TitleIdentity) -> Result<Self, String> {
        match identity.kind {
            MediaKind::StandaloneElf => {
                let elf_bytes = identify::read_readonly(path)?;
                Self::from_elf_and_disc(&elf_bytes, None, identity)
            }
            MediaKind::RetailDisc | MediaKind::HomebrewDisc => {
                let mut disc = Disc::open(path)?;
                let (_cnf, boot_elf) = identify::read_disc_boot_elf(&mut disc)?;
                Self::from_elf_and_disc(&boot_elf, Some(disc), identity)
            }
        }
    }

    /// Creates a headless session directly from validated ELF bytes and an
    /// optional read-only [`Disc`].
    ///
    /// Disc sessions boot through built-in `ps2-bios` (`load_elf_with_bios`)
    /// with the disc and DualShock 2 pad attached; standalone `.elf` sessions
    /// preserve direct sideloading with the built-in EE kernel overlay.
    pub(crate) fn from_elf_and_disc(
        elf_bytes: &[u8],
        disc: Option<Disc>,
        identity: TitleIdentity,
    ) -> Result<Self, String> {
        let settings = Settings {
            video: VideoStandard::from_pal(identity.is_pal()),
            power_on: PowerOn::default(),
        };
        let mut machine = Machine::with_settings(settings);
        machine.sio2.pads[0] = Pad::dualshock2();
        machine.sio2.memcards[0] = MemcardState::standard_8mb();
        machine.sio2.memcard_data[0] = vec![0xFF; CARD_BYTE_SIZE];
        if let Some(disc) = disc {
            machine.attach_disc(disc);
            machine
                .load_elf_with_bios(elf_bytes, settings.power_on, DEFAULT_SIDELOAD_SP)
                .map_err(|e| format!("failed to boot disc ELF with BIOS: {e}"))?;
        } else {
            let parsed = elf::parse(elf_bytes).map_err(|e| format!("invalid PS2 ELF: {e}"))?;
            let preserve_ranges: Vec<(u32, u32)> = parsed
                .segments
                .iter()
                .map(|seg| (seg.ram_offset as u32, (seg.ram_offset + seg.memsz) as u32))
                .collect();
            machine
                .load_elf_with_options(elf_bytes, settings.power_on, DEFAULT_SIDELOAD_SP)
                .map_err(|e| format!("failed to load ELF: {e}"))?;
            machine.install_builtin_ee_kernel(&preserve_ranges);
        }

        let circuit = machine.gs.display_circuit();
        let width = usize::from(circuit.width);
        let height = usize::from(circuit.height);
        Ok(Self {
            machine,
            #[cfg(any(unix, test))]
            identity,
            rgba_buf: vec![0u8; width * height * 4],
            audio_buf: vec![0i16; AUDIO_SCRATCH_SAMPLES],
            width,
            height,
            #[cfg(any(unix, test))]
            frames: 0,
            audio_peak: 0,
            last_audio_hash: 1,
        })
    }

    /// Loads an existing 8 MB memory card image into port 0 if `bytes` has valid size.
    #[cfg(any(unix, test))]
    pub(crate) fn load_memcard0(&mut self, bytes: Vec<u8>) {
        if bytes.len() == CARD_BYTE_SIZE {
            self.machine.sio2.memcards[0] = MemcardState::standard_8mb();
            self.machine.sio2.memcard_data[0] = bytes;
        }
    }

    /// Returns the raw 8 MB port 0 memory card flash bytes.
    #[cfg(any(unix, test))]
    pub(crate) fn memcard0_bytes(&self) -> &[u8] {
        &self.machine.sio2.memcard_data[0]
    }

    #[cfg(test)]
    pub(crate) const fn machine(&self) -> &Machine {
        &self.machine
    }

    #[cfg(test)]
    pub(crate) fn machine_mut(&mut self) -> &mut Machine {
        &mut self.machine
    }

    /// Frame rate of the configured video standard (60 Hz NTSC, 50 Hz PAL).
    #[must_use]
    pub(crate) const fn rate(&self) -> f64 {
        if self.machine.video_standard().is_pal() { 50.0 } else { 60.0 }
    }

    /// Total frames stepped in this session.
    #[cfg(any(unix, test))]
    #[must_use]
    pub(crate) const fn frames(&self) -> u64 {
        self.frames
    }

    /// Peak SPU2 audio sample amplitude observed across the session so far.
    #[must_use]
    pub(crate) const fn audio_peak(&self) -> u16 {
        self.audio_peak
    }

    /// Current Emotion Engine program counter.
    #[must_use]
    pub(crate) const fn ee_pc(&self) -> u32 {
        self.machine.ee.pc
    }

    /// Current I/O Processor program counter.
    #[must_use]
    pub(crate) const fn iop_pc(&self) -> u32 {
        self.machine.iop.cpu.pc
    }

    /// Applies DualShock 2 button state on port 0.
    pub(crate) fn set_buttons(&mut self, names: &[String]) -> Result<(), String> {
        let input = pad_input_for_buttons(names)?;
        self.machine.sio2.pads[0].connected = true;
        self.machine.sio2.pads[0].input = input;
        Ok(())
    }

    /// Releases all DualShock 2 buttons on port 0.
    pub(crate) fn clear_buttons(&mut self) {
        self.machine.sio2.pads[0].connected = true;
        self.machine.sio2.pads[0].input = PadInput::default();
    }

    /// Runs one video frame and drains SPU2 audio samples.
    pub(crate) fn step_frame(&mut self) {
        self.machine.run_frame();
        #[cfg(any(unix, test))]
        {
            self.frames += 1;
        }
        let mut h = 1u64;
        loop {
            let n = self.machine.drain_sound(&mut self.audio_buf);
            if n == 0 {
                break;
            }
            for &sample in &self.audio_buf[..n] {
                self.audio_peak = self.audio_peak.max(sample.unsigned_abs());
                h = hash_bytes(h, &sample.to_le_bytes());
            }
        }
        self.last_audio_hash = h;
    }

    /// Reads out the current 1x RGBA8888 frame from GS VRAM into the internal
    /// buffer and returns `(width, height, rgba_bytes)`.
    pub(crate) fn readout(&mut self) -> (usize, usize, &[u8]) {
        let circuit = self.machine.gs.display_circuit();
        let max_needed = usize::from(circuit.width) * usize::from(circuit.height) * 4;
        if self.rgba_buf.len() < max_needed {
            self.rgba_buf.resize(max_needed, 0);
        }
        let (w, h, len) = self.machine.gs.readout_display_frame(&mut self.rgba_buf);
        self.width = w as usize;
        self.height = h as usize;
        (self.width, self.height, &self.rgba_buf[..len])
    }

    /// Computes a 32x24 [`Print`] of the current video frame.
    pub(crate) fn print(&mut self) -> Option<Print> {
        let (w, h, rgba) = self.readout();
        print_of_rgba(w, h, rgba)
    }

    /// Encodes the current video frame as JPEG bytes.
    pub(crate) fn encode_jpeg(&mut self, quality: u8) -> Result<Vec<u8>, String> {
        let (w, h, rgba) = self.readout();
        encode_jpeg_rgba(w, h, rgba, quality)
    }

    /// Captures a complete 13-section savestate.
    pub(crate) fn save_state(&mut self) -> Vec<u8> {
        self.machine.save_state()
    }

    /// Atomically loads a 13-section savestate.
    pub(crate) fn load_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.machine.load_all(bytes)
    }

    /// Computes a 5-component determinism digest for `reload`: EE main RAM,
    /// scratchpad, 1x picture readout, SPU2 audio stream, and full savestate.
    pub(crate) fn frame_digest(&mut self, state_buf: &mut Vec<u8>) -> [u64; 5] {
        let ram = hash_bytes(1, self.machine.ram());
        let spr = hash_bytes(1, self.machine.scratchpad());
        let (_, _, rgba) = self.readout();
        let pic = hash_bytes(1, rgba);
        let audio = self.last_audio_hash;
        self.machine.save_state_into(state_buf);
        let state = hash_bytes(1, state_buf);
        [ram, spr, pic, audio, state]
    }

    #[cfg(any(unix, test))]
    fn run_prove_branch(
        &mut self,
        saved: &[u8],
        held: &[String],
        frames: u32,
    ) -> Result<Option<Print>, String> {
        self.load_state(saved)?;
        if held.is_empty() {
            self.clear_buttons();
        } else {
            self.set_buttons(held)?;
        }
        for _ in 0..frames {
            self.step_frame();
        }
        Ok(self.print())
    }

    /// Measures whether controller input changes the picture from the current
    /// state using [`Control::measure`], then restores the original state.
    #[cfg(any(unix, test))]
    pub(crate) fn prove(&mut self, ms: u64) -> Result<Option<Control>, String> {
        let frames = ms_to_frames(ms, self.rate()).max(1);
        let saved = self.save_state();
        let saved_frames = self.frames;
        let saved_peak = self.audio_peak;

        let left = ["left".to_owned()];
        let right = ["right".to_owned()];
        let result = (|| -> Result<Option<Control>, String> {
            let idle1 = self.run_prove_branch(&saved, &[], frames)?;
            let idle2 = self.run_prove_branch(&saved, &[], frames)?;
            let left1 = self.run_prove_branch(&saved, &left, frames)?;
            let left2 = self.run_prove_branch(&saved, &left, frames)?;
            let right1 = self.run_prove_branch(&saved, &right, frames)?;
            let right2 = self.run_prove_branch(&saved, &right, frames)?;
            match (idle1, idle2, left1, left2, right1, right2) {
                (Some(i1), Some(i2), Some(l1), Some(l2), Some(r1), Some(r2)) => {
                    Ok(Control::measure(&[i1, i2], &[l1, l2], &[r1, r2]))
                }
                _ => Ok(None),
            }
        })();

        // Always restore the session to its pre-measurement state.
        let restore = self.load_state(&saved);
        self.clear_buttons();
        self.frames = saved_frames;
        self.audio_peak = saved_peak;
        restore?;
        result
    }
}
