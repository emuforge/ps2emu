//! 128-bit general-purpose register representation for the Emotion Engine.
//!
//! The R5900 has 32 general-purpose registers of 128 bits, with register 0
//! (`$zero`) hardwired to zero (ps2tek, "EE Registers"). Most MIPS III/IV
//! instructions operate on the low 32 or 64 bits; only quadword loads/stores
//! and multimedia instructions (MMI) use all 128 bits (ps2tek, "EE Registers").
//!
//! Stored as two little-endian `u64` words (`[lo, hi]`) so that it is plain
//! data directly supported by `forge-state`.

use forge_state::state_struct;

/// A 128-bit general-purpose register stored as little-endian `[lo, hi]`
/// doublewords.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reg128 {
    /// Low 64 bits (bits 63..0), used by standard MIPS III/IV instructions.
    pub lo: u64,
    /// High 64 bits (bits 127..64), used by 128-bit loads/stores and MMI.
    pub hi: u64,
}

state_struct!(Reg128 { lo, hi });

impl Reg128 {
    /// All-zero 128-bit value.
    pub const ZERO: Self = Self { lo: 0, hi: 0 };

    /// Creates a register from its raw 128-bit little-endian value.
    #[must_use]
    pub const fn from_u128(value: u128) -> Self {
        Self { lo: value as u64, hi: (value >> 64) as u64 }
    }

    /// Returns the full 128-bit value.
    #[must_use]
    pub const fn as_u128(self) -> u128 {
        (self.lo as u128) | ((self.hi as u128) << 64)
    }

    /// Creates a register with a 64-bit unsigned value in the low doubleword
    /// and zero in the high doubleword.
    #[must_use]
    pub const fn from_u64(lo: u64) -> Self {
        Self { lo, hi: 0 }
    }

    /// Creates a register with a signed 64-bit value in the low doubleword
    /// and zero in the high doubleword.
    #[must_use]
    pub const fn from_i64(lo: i64) -> Self {
        Self { lo: lo as u64, hi: 0 }
    }

    /// Creates a register with a 32-bit value sign-extended to 64 bits in the
    /// low doubleword (standard MIPS III/IV 32-bit operation result; MIPS IV
    /// Instruction Set Rev 3.2) and zero in the high doubleword.
    #[must_use]
    pub const fn from_i32_sext64(value: i32) -> Self {
        Self { lo: value as i64 as u64, hi: 0 }
    }

    /// Returns the low 64 bits as unsigned.
    #[must_use]
    pub const fn lo_u64(self) -> u64 {
        self.lo
    }

    /// Returns the low 64 bits as signed.
    #[must_use]
    pub const fn lo_i64(self) -> i64 {
        self.lo as i64
    }

    /// Returns the low 32 bits as unsigned.
    #[must_use]
    pub const fn lo_u32(self) -> u32 {
        self.lo as u32
    }

    /// Returns the low 32 bits as signed.
    #[must_use]
    pub const fn lo_i32(self) -> i32 {
        self.lo as i32
    }

    /// Replaces the low 64 bits while preserving the upper 64 bits (TX79
    /// Rev. 2.0, Appendix A: standard 32/64-bit MIPS instructions write
    /// `GPR[rd][63..0]` only; ps2tek, "EE Registers").
    pub const fn set_lo_u64(&mut self, value: u64) {
        self.lo = value;
    }

    /// Replaces the low 64 bits with a sign-extended 32-bit value while
    /// preserving the upper 64 bits (see [`Self::set_lo_u64`]).
    pub const fn set_lo_i32(&mut self, value: i32) {
        self.lo = value as i64 as u64;
    }

    /// Replaces the full 128-bit value.
    pub const fn set_u128(&mut self, value: u128) {
        self.lo = value as u64;
        self.hi = (value >> 64) as u64;
    }

    /// Splits the 128-bit register into 16 little-endian bytes (`[b0..b15]`).
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.as_u128().to_le_bytes()
    }

    /// Assembles a 128-bit register from 16 little-endian bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self::from_u128(u128::from_le_bytes(bytes))
    }

    /// Splits the 128-bit register into 8 little-endian halfwords (`[h0..h7]`).
    #[must_use]
    pub const fn to_u16s(self) -> [u16; 8] {
        [
            self.lo as u16,
            (self.lo >> 16) as u16,
            (self.lo >> 32) as u16,
            (self.lo >> 48) as u16,
            self.hi as u16,
            (self.hi >> 16) as u16,
            (self.hi >> 32) as u16,
            (self.hi >> 48) as u16,
        ]
    }

    /// Assembles a 128-bit register from 8 little-endian halfwords.
    #[must_use]
    pub const fn from_u16s(h: [u16; 8]) -> Self {
        let lo =
            (h[0] as u64) | ((h[1] as u64) << 16) | ((h[2] as u64) << 32) | ((h[3] as u64) << 48);
        let hi =
            (h[4] as u64) | ((h[5] as u64) << 16) | ((h[6] as u64) << 32) | ((h[7] as u64) << 48);
        Self { lo, hi }
    }

    /// Splits the 128-bit register into 4 little-endian words (`[w0..w3]`).
    #[must_use]
    pub const fn to_u32s(self) -> [u32; 4] {
        [self.lo as u32, (self.lo >> 32) as u32, self.hi as u32, (self.hi >> 32) as u32]
    }

    /// Assembles a 128-bit register from 4 little-endian words.
    #[must_use]
    pub const fn from_u32s(w: [u32; 4]) -> Self {
        Self {
            lo: (w[0] as u64) | ((w[1] as u64) << 32),
            hi: (w[2] as u64) | ((w[3] as u64) << 32),
        }
    }
}
