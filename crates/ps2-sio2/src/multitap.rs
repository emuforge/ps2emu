//! Multitap peripheral routing on SIO2 (peripheral byte `0x21`, ps2tek "SIO2 Registers").
//!
//! **Not known:** ps2tek names only the multitap peripheral byte (`0x21`) and does not document
//! its subcommands for selecting controller or memory card slots. Until an approved public
//! specification or hardware test settles the multitap command bytes, [`Multitap`] stores slot
//! selection state and replies as not-connected on `0x21` commands.

use forge_state::state_struct;

/// Peripheral selection byte for a multitap (ps2tek, "SIO2 Registers").
pub const PERIPHERAL_ID: u8 = 0x21;

/// Number of sub-slots on a PlayStation 2 multitap.
pub const SLOTS: usize = 4;

/// State of a multitap attached to one physical SIO2 port.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Multitap {
    /// Whether a multitap is attached to this physical port.
    pub connected: bool,
    /// Active controller sub-slot (`0..4`).
    pub pad_slot: u8,
    /// Active memory card sub-slot (`0..4`).
    pub memcard_slot: u8,
}

state_struct!(Multitap { connected, pad_slot, memcard_slot });

impl Multitap {
    /// Handles a `0x21` multitap command frame.
    ///
    /// Returns `0` (disconnected) when no multitap is attached or while the exact subcommand
    /// protocol is not known (`docs/hw/sio2.md`).
    pub fn execute(&mut self, _cmd: &[u8], _out: &mut [u8]) -> usize {
        // Subcommand bytes for 0x21 are not documented in ps2tek; returning 0 keeps RECV1
        // honest (disconnected) until a public document or hardware test settles them.
        0
    }
}
