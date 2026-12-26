//! DualShock and DualShock 2 controller protocol over SIO2.
//!
//! Commands, mode bytes, button bit layouts, and pressure byte order come from
//! ps2tek, "SIO2 Controller Commands" and "SIO2 Standard Controllers".

use forge_state::{state_enum, state_struct};

/// Peripheral selection byte for a controller (ps2tek, "SIO2 Registers").
pub const PERIPHERAL_ID: u8 = 0x01;

/// Controller hardware model reported by command `45h Query Model and Mode`
/// (ps2tek, "SIO2 Controller Commands").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PadKind {
    /// Original DualShock (`model = 0x01`).
    DualShock,
    /// DualShock 2 (`model = 0x03`).
    #[default]
    DualShock2,
}

state_enum!(PadKind { DualShock, DualShock2 });

impl PadKind {
    /// Model byte returned in `45h Query Model and Mode`.
    #[must_use]
    pub const fn model_byte(self) -> u8 {
        match self {
            Self::DualShock => 0x01,
            Self::DualShock2 => 0x03,
        }
    }
}

/// Active operating mode of a DualShock / DualShock 2 controller
/// (ps2tek, "SIO2 Controller Commands").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PadMode {
    /// Digital mode (`41h`: 2 button bytes).
    #[default]
    Digital,
    /// Analog mode (`73h`: 2 button bytes + 4 stick axis bytes).
    Analog,
    /// DualShock 2 analog + pressure mode (`79h`: 2 button + 4 stick + 12 pressure bytes).
    DualShock2,
}

state_enum!(PadMode { Digital, Analog, DualShock2 });

impl PadMode {
    /// Mode byte returned in the second byte of `42h`/`43h` replies.
    #[must_use]
    pub const fn id_byte(self) -> u8 {
        match self {
            Self::Digital => 0x41,
            Self::Analog => 0x73,
            Self::DualShock2 => 0x79,
        }
    }
}

/// Button bit masks in the 16-bit button state word (active-low: `0` = pressed, `1` = released;
/// ps2tek, "SIO2 Standard Controllers").
pub mod buttons {
    /// Bit 0: Select.
    pub const SELECT: u16 = 1;
    /// Bit 1: L3.
    pub const L3: u16 = 1 << 1;
    /// Bit 2: R3.
    pub const R3: u16 = 1 << 2;
    /// Bit 3: Start.
    pub const START: u16 = 1 << 3;
    /// Bit 4: D-pad Up.
    pub const UP: u16 = 1 << 4;
    /// Bit 5: D-pad Right.
    pub const RIGHT: u16 = 1 << 5;
    /// Bit 6: D-pad Down.
    pub const DOWN: u16 = 1 << 6;
    /// Bit 7: D-pad Left.
    pub const LEFT: u16 = 1 << 7;
    /// Bit 8: L2.
    pub const L2: u16 = 1 << 8;
    /// Bit 9: R2.
    pub const R2: u16 = 1 << 9;
    /// Bit 10: L1.
    pub const L1: u16 = 1 << 10;
    /// Bit 11: R1.
    pub const R1: u16 = 1 << 11;
    /// Bit 12: Triangle.
    pub const TRIANGLE: u16 = 1 << 12;
    /// Bit 13: Circle.
    pub const CIRCLE: u16 = 1 << 13;
    /// Bit 14: Cross.
    pub const CROSS: u16 = 1 << 14;
    /// Bit 15: Square.
    pub const SQUARE: u16 = 1 << 15;
}

/// Live input state of a DualShock / DualShock 2 controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadInput {
    /// Active-low button bitmask (`0` = pressed, `1` = released; `0xFFFF` = none pressed).
    pub buttons: u16,
    /// Right stick X axis (`0x00` left, `0x80` centered, `0xFF` right).
    pub rx: u8,
    /// Right stick Y axis (`0x00` up, `0x80` centered, `0xFF` down).
    pub ry: u8,
    /// Left stick X axis (`0x00` left, `0x80` centered, `0xFF` right).
    pub lx: u8,
    /// Left stick Y axis (`0x00` up, `0x80` centered, `0xFF` down).
    pub ly: u8,
    /// DualShock 2 analog button pressures (`0x00` none to `0xFF` max), in ps2tek order:
    /// Right, Left, Up, Down, Triangle, Circle, Cross, Square, L1, R1, L2, R2.
    pub pressures: [u8; 12],
}

impl Default for PadInput {
    fn default() -> Self {
        Self { buttons: 0xFFFF, rx: 0x80, ry: 0x80, lx: 0x80, ly: 0x80, pressures: [0; 12] }
    }
}

state_struct!(PadInput { buttons, rx, ry, lx, ly, pressures });

/// A DualShock or DualShock 2 controller connected to an SIO2 port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pad {
    /// Whether a controller is connected on this port.
    pub connected: bool,
    /// DualShock vs DualShock 2 model.
    pub kind: PadKind,
    /// Current reporting mode (`Digital`, `Analog`, or `DualShock2`).
    pub mode: PadMode,
    /// Whether the controller is currently in configuration (escape) mode (`F3h`).
    pub config_mode: bool,
    /// Three button-mask bytes reported by `41h Query Masked Mode` and updated by `4Fh`.
    pub button_mask: [u8; 3],
    /// Six vibration configuration bytes updated by `4Dh Vibration Toggle` (reset to `0xFF`).
    pub rumble_map: [u8; 6],
    /// Current controller inputs.
    pub input: PadInput,
    /// Transient motor actuation levels captured from `42h Read Data` via `rumble_map`:
    /// `motors[0]` is the small / high-frequency motor (`0x00` off, `0xFF` on) and `motors[1]` is
    /// the large / low-frequency motor (`0x00..=0xFF`). Skipped in savestates so the pinned `SIO2`
    /// layout is unchanged and loading a savestate never leaves host motors running.
    pub motors: [u8; 2],
}

impl Default for Pad {
    fn default() -> Self {
        Self {
            connected: false,
            kind: PadKind::DualShock2,
            mode: PadMode::Digital,
            config_mode: false,
            button_mask: [0xFF, 0xFF, 0x03],
            rumble_map: [0xFF; 6],
            input: PadInput::default(),
            motors: [0, 0],
        }
    }
}

state_struct!(
    Pad { connected, kind, mode, config_mode, button_mask, rumble_map, input }
    skip { motors }
);

impl Pad {
    /// Creates a connected DualShock 2 controller in default digital mode.
    #[must_use]
    pub fn dualshock2() -> Self {
        Self { connected: true, ..Self::default() }
    }

    /// Connects or disconnects this controller, resetting transient rumble motors when unplugged.
    pub fn set_connected(&mut self, connected: bool) {
        self.connected = connected;
        if !connected {
            self.motors = [0, 0];
        }
    }

    /// Resets controller protocol state back to power-on digital mode while
    /// preserving physical connection and hardware model (`connected`, `kind`).
    pub fn reset_power_on(&mut self) {
        let connected = self.connected;
        let kind = self.kind;
        *self = Self { connected, kind, ..Self::default() };
    }

    /// Returns the current rumble motor strengths as `[large_low, small_high]` in `0.0..=1.0`
    /// for `forge-app`'s `Console::motors`. Returns `[0.0, 0.0]` when disconnected.
    #[must_use]
    pub fn motors_normalized(&self) -> [f32; 2] {
        if !self.connected {
            return [0.0, 0.0];
        }
        let large_low = f32::from(self.motors[1]) / 255.0;
        let small_high = if self.motors[0] != 0 { 1.0 } else { 0.0 };
        [large_low, small_high]
    }

    /// Processes one SIO2 command frame `cmd` (starting with peripheral byte `0x01`) and writes
    /// the reply bytes into `out`, returning the number of reply bytes written.
    ///
    /// Returns `0` when the controller is disconnected. Allocates no heap memory.
    pub fn execute(&mut self, cmd: &[u8], out: &mut [u8]) -> usize {
        if !self.connected {
            self.motors = [0, 0];
            return 0;
        }
        if cmd.len() < 3 || out.len() < cmd.len() {
            return 0;
        }
        let len = cmd.len();
        out[..len].fill(0xFF);
        let opcode = cmd[1];

        // Header byte 0 is always 0xFF; byte 2 is always 0x5A (ps2tek, "SIO2 Controller Commands").
        out[0] = 0xFF;
        out[2] = 0x5A;

        // Outside config mode, only 42h (Read Data) and 43h (Enter/Exit Config) are accepted.
        if !self.config_mode && opcode != 0x42 && opcode != 0x43 {
            out[1] = self.mode.id_byte();
            return len;
        }

        match opcode {
            // 41h - Query Masked Mode (config mode only).
            0x41 => {
                out[1] = 0xF3;
                let payload = match self.mode {
                    PadMode::Digital => [0x00; 6],
                    PadMode::Analog | PadMode::DualShock2 => [
                        self.button_mask[0],
                        self.button_mask[1],
                        self.button_mask[2],
                        0x00,
                        0x00,
                        0x5A,
                    ],
                };
                copy_payload(&mut out[3..len], &payload);
            }
            // 42h - Read Data.
            0x42 => {
                out[1] = if self.config_mode { 0xF3 } else { self.mode.id_byte() };
                self.apply_rumble(&cmd[3..len]);
                self.write_poll_data(&mut out[3..len], true);
            }
            // 43h - Enter/Exit Config Mode.
            0x43 => {
                let enter = cmd.get(3).copied().unwrap_or(0) != 0;
                if self.config_mode {
                    out[1] = 0xF3;
                    copy_payload(&mut out[3..len], &[0x00; 6]);
                    if !enter {
                        self.config_mode = false;
                    }
                } else {
                    out[1] = self.mode.id_byte();
                    // ps2tek: same as Read Data, without pressure values in DS2 mode.
                    self.write_poll_data(&mut out[3..len], false);
                    if enter {
                        self.config_mode = true;
                    }
                }
            }
            // 44h - Set Mode and Lock (config mode only: 0 = Digital, 1 = Analog).
            0x44 => {
                out[1] = 0xF3;
                let analog = cmd.get(3).copied().unwrap_or(0) != 0;
                self.mode = if analog { PadMode::Analog } else { PadMode::Digital };
                copy_payload(&mut out[3..len], &[0x00; 6]);
            }
            // 45h - Query Model and Mode.
            0x45 => {
                out[1] = 0xF3;
                let analog = u8::from(self.mode != PadMode::Digital);
                let payload = [self.kind.model_byte(), 0x02, analog, 0x02, 0x01, 0x00];
                copy_payload(&mut out[3..len], &payload);
            }
            // 46h - Query Act (index 0 or 1).
            0x46 => {
                out[1] = 0xF3;
                let index = cmd.get(3).copied().unwrap_or(0);
                let payload = match index {
                    0 => [0x00, 0x00, 0x01, 0x02, 0x00, 0x0A],
                    1 => [0x00, 0x00, 0x01, 0x01, 0x01, 0x14],
                    _ => [0x00; 6],
                };
                copy_payload(&mut out[3..len], &payload);
            }
            // 47h - Query Comb.
            0x47 => {
                out[1] = 0xF3;
                copy_payload(&mut out[3..len], &[0x00, 0x00, 0x02, 0x00, 0x01, 0x00]);
            }
            // 4Ch - Query Mode (index 0 -> 4, index 1 -> 7).
            0x4C => {
                out[1] = 0xF3;
                let index = cmd.get(3).copied().unwrap_or(0);
                let val = match index {
                    0 => 0x04,
                    1 => 0x07,
                    _ => 0x00,
                };
                copy_payload(&mut out[3..len], &[0x00, 0x00, 0x00, val, 0x00, 0x00]);
            }
            // 4Dh - Vibration Toggle: returns old 6 bytes and stores new 6 bytes.
            0x4D => {
                out[1] = 0xF3;
                let old = self.rumble_map;
                copy_payload(&mut out[3..len], &old);
                if len >= 9 {
                    self.rumble_map.copy_from_slice(&cmd[3..9]);
                    if !self.rumble_map.contains(&0x00) {
                        self.motors[0] = 0;
                    }
                    if !self.rumble_map.contains(&0x01) {
                        self.motors[1] = 0;
                    }
                }
            }
            // 4Fh - Configure Poll Response Mask (referenced by ps2tek under 41h; exact reply
            // bytes beyond storing the 3 mask bytes are not detailed in ps2tek).
            0x4F => {
                out[1] = 0xF3;
                if len >= 6 {
                    self.button_mask.copy_from_slice(&cmd[3..6]);
                    if self.kind == PadKind::DualShock2 && self.button_mask[2] != 0 {
                        self.mode = PadMode::DualShock2;
                    }
                }
                copy_payload(&mut out[3..len], &[0x00, 0x00, 0x00, 0x00, 0x00, 0x5A]);
            }
            _ => {
                out[1] = 0xF3;
                copy_payload(&mut out[3..len], &[0x00; 6]);
            }
        }
        len
    }

    fn apply_rumble(&mut self, data: &[u8]) {
        for (i, &mapping) in self.rumble_map.iter().enumerate() {
            let Some(&value) = data.get(i) else {
                break;
            };
            match mapping {
                // Motor 0: small / high-frequency motor (on/off; activates when bit 0 is set,
                // e.g. 0x01 on DualShock 2 and 0xFF on DualShock 1, while even non-zero bytes
                // such as 0x02 keep it off).
                0x00 => self.motors[0] = if (value & 0x01) != 0 { 0xFF } else { 0x00 },
                // Motor 1: large / low-frequency motor (0x00..=0xFF).
                0x01 => self.motors[1] = value,
                _ => {}
            }
        }
    }

    fn write_poll_data(&self, dst: &mut [u8], include_pressures: bool) {
        let btns = self.input.buttons.to_le_bytes();
        if dst.len() >= 2 {
            dst[0] = btns[0];
            dst[1] = btns[1];
        }
        if self.mode == PadMode::Digital {
            return;
        }
        // Note: ps2tek "SIO2 Standard Controllers" lists the 4 stick bytes with a typo on the
        // 4th label ("Analog right joystick, x-axis" twice); the 4 axes are right X/Y and left X/Y.
        if dst.len() >= 6 {
            dst[2] = self.input.rx;
            dst[3] = self.input.ry;
            dst[4] = self.input.lx;
            dst[5] = self.input.ly;
        }
        if include_pressures && self.mode == PadMode::DualShock2 && dst.len() >= 18 {
            const PRESSURE_BITS: [u16; 12] = [
                buttons::RIGHT,
                buttons::LEFT,
                buttons::UP,
                buttons::DOWN,
                buttons::TRIANGLE,
                buttons::CIRCLE,
                buttons::CROSS,
                buttons::SQUARE,
                buttons::L1,
                buttons::R1,
                buttons::L2,
                buttons::R2,
            ];
            for (i, &bit) in PRESSURE_BITS.iter().enumerate() {
                let p = self.input.pressures[i];
                dst[6 + i] = if p != 0 {
                    p
                } else if (self.input.buttons & bit) == 0 {
                    0xFF
                } else {
                    0
                };
            }
        }
    }
}

fn copy_payload(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    dst[..n].copy_from_slice(&src[..n]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send(pad: &mut Pad, cmd: &[u8]) -> Vec<u8> {
        let mut out = vec![0xFF; cmd.len()];
        let n = pad.execute(cmd, &mut out);
        out.truncate(n);
        out
    }

    #[test]
    fn rumble_motors_stay_zero_until_4dh_maps_them() {
        let mut pad = Pad::dualshock2();
        assert_eq!(pad.motors, [0, 0]);
        assert_eq!(pad.motors_normalized(), [0.0, 0.0]);

        // Default rumble_map is [0xFF; 6], so non-zero bytes in 42h do not drive motors.
        let reply = send(&mut pad, &[0x01, 0x42, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(reply.len(), 9);
        assert_eq!(pad.motors, [0, 0]);
        assert_eq!(pad.motors_normalized(), [0.0, 0.0]);
    }

    #[test]
    fn rumble_4dh_and_42h_drive_both_motors_and_normalize() {
        let mut pad = Pad::dualshock2();

        // Enter config mode (43h), map motor 0 (small/high) to byte 0 and motor 1 (large/low) to
        // byte 1 via 4Dh, then exit config mode.
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        let r4d = send(&mut pad, &[0x01, 0x4D, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(&r4d[3..9], &[0xFF; 6]);
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

        // Drive small motor on (0x01) and large motor at half strength (0x80).
        let _ = send(&mut pad, &[0x01, 0x42, 0x00, 0x01, 0x80, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(pad.motors, [0xFF, 0x80]);
        let norm = pad.motors_normalized();
        assert!((norm[0] - (128.0 / 255.0)).abs() < 1e-6);
        assert!((norm[1] - 1.0).abs() < 1e-6);

        // Turn small motor off, drive large motor to full (0xFF).
        let _ = send(&mut pad, &[0x01, 0x42, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(pad.motors, [0x00, 0xFF]);
        assert_eq!(pad.motors_normalized(), [1.0, 0.0]);

        // Stop both motors.
        let _ = send(&mut pad, &[0x01, 0x42, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(pad.motors, [0, 0]);
        assert_eq!(pad.motors_normalized(), [0.0, 0.0]);
    }

    #[test]
    fn rumble_small_motor_only_activates_when_bit0_is_set() {
        let mut pad = Pad::dualshock2();
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        let _ = send(&mut pad, &[0x01, 0x4D, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF]);
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

        // Even non-zero values (such as 0x02 sent by retail PADMAN during idle/FMV frames)
        // must keep the small motor off while large motor responds normally.
        for even_val in [0x00u8, 0x02, 0x04, 0xFE] {
            let _ = send(&mut pad, &[0x01, 0x42, 0x00, even_val, 0x40, 0x00, 0x00, 0x00, 0x00]);
            assert_eq!(
                pad.motors,
                [0x00, 0x40],
                "even byte {even_val:#x} must keep small motor off"
            );
            assert_eq!(pad.motors_normalized()[1], 0.0);
        }

        // Odd values (0x01 on DualShock 2, 0xFF on DualShock 1) turn the small motor on.
        for odd_val in [0x01u8, 0x03, 0xFF] {
            let _ = send(&mut pad, &[0x01, 0x42, 0x00, odd_val, 0x00, 0x00, 0x00, 0x00, 0x00]);
            assert_eq!(pad.motors, [0xFF, 0x00], "odd byte {odd_val:#x} must turn small motor on");
            assert_eq!(pad.motors_normalized()[1], 1.0);
        }
    }

    #[test]
    fn rumble_4dh_custom_slot_mapping_unmapping_and_disconnect_reset() {
        let mut pad = Pad::dualshock2();

        // Map large motor (0x01) to slot 1 and small motor (0x00) to slot 3.
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        let _ = send(&mut pad, &[0x01, 0x4D, 0x00, 0xFF, 0x01, 0xFF, 0x00, 0xFF, 0xFF]);
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

        let _ = send(&mut pad, &[0x01, 0x42, 0x00, 0x99, 0x40, 0x88, 0x01, 0x00, 0x00]);
        assert_eq!(pad.motors, [0xFF, 0x40]);

        // Unmapping via 4Dh clears motors immediately.
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        let _ = send(&mut pad, &[0x01, 0x4D, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(pad.motors, [0, 0]);

        // Re-enable, activate, then disconnect via set_connected(false).
        let _ = send(&mut pad, &[0x01, 0x4D, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF]);
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        let _ = send(&mut pad, &[0x01, 0x42, 0x00, 0xFF, 0xC0, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(pad.motors, [0xFF, 0xC0]);

        pad.set_connected(false);
        assert_eq!(pad.motors, [0, 0]);
        assert_eq!(pad.motors_normalized(), [0.0, 0.0]);

        // Even if connected is cleared directly, motors_normalized reports zero and execute clears.
        pad.motors = [0xFF, 0x80];
        assert_eq!(pad.motors_normalized(), [0.0, 0.0]);
        assert_eq!(send(&mut pad, &[0x01, 0x42, 0x00, 0x01, 0xFF]).len(), 0);
        assert_eq!(pad.motors, [0, 0]);
    }

    #[test]
    fn dualshock2_pressure_bytes_fallback_to_ff_for_pressed_digital_buttons() {
        let mut pad = Pad::dualshock2();
        // Enter config mode, enable DualShock 2 pressure mode via 4Fh, exit config mode.
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        let _ = send(&mut pad, &[0x01, 0x4F, 0x00, 0xFF, 0xFF, 0x03, 0x00, 0x00, 0x00]);
        let _ = send(&mut pad, &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

        // Press LEFT (pressure index 1) and CROSS (pressure index 6) digitally, and set an
        // explicit partial analog pressure on CIRCLE (index 5).
        pad.input.buttons &= !(buttons::LEFT | buttons::CROSS | buttons::CIRCLE);
        pad.input.pressures[5] = 0x42;

        let mut cmd = [0u8; 21];
        cmd[0] = 0x01;
        cmd[1] = 0x42;
        let reply = send(&mut pad, &cmd);
        assert_eq!(reply[1], 0x79);
        assert_eq!(reply[2], 0x5A);
        // Pressure bytes start at reply[9] (out[3 + 6]):
        // 0=Right, 1=Left, 2=Up, 3=Down, 4=Triangle, 5=Circle, 6=Cross, 7=Square, ...
        assert_eq!(reply[9], 0x00); // Right released
        assert_eq!(reply[10], 0xFF); // Left digitally pressed -> 0xFF fallback
        assert_eq!(reply[14], 0x42); // Circle explicit analog pressure preserved
        assert_eq!(reply[15], 0xFF); // Cross digitally pressed -> 0xFF fallback
        assert_eq!(reply[16], 0x00); // Square released
    }
}
