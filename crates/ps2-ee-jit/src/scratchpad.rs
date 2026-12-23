//! Scratchpad accesses while DMA uses the scratchpad.
//!
//! Compiled code reads and writes the scratchpad directly only while no DMA channel
//! that uses it can run. Otherwise each access brings DMA up to its own cycle first,
//! as in the interpreter, so what it sees does not depend on where blocks end.

use ps2_types::Cycle;
use ps2_types::bus::EeBus;
use ps2_types::map::SCRATCHPAD_LEN;

/// The scratchpad for direct access, or null while DMA uses it.
pub(crate) fn direct_ptr<B: EeBus>(bus: &mut B) -> *mut u8 {
    match bus.fast_scratchpad_mut() {
        Some(sp) if sp.len() >= SCRATCHPAD_LEN as usize => sp.as_mut_ptr(),
        _ => core::ptr::null_mut(),
    }
}

/// Reads `N` bytes at `offset`, aligned to `N`, after bringing DMA up to `now`.
pub(crate) fn read<const N: usize, B: EeBus>(bus: &mut B, offset: u32, now: Cycle) -> [u8; N] {
    let at = offset as usize & !(N - 1);
    let mut out = [0u8; N];
    if let Some(bytes) = bus.scratchpad(now).get(at..at + N) {
        out.copy_from_slice(bytes);
    }
    out
}

/// Writes `bytes` at `offset`, aligned to `N`, after bringing DMA up to `now`.
pub(crate) fn write<const N: usize, B: EeBus>(
    bus: &mut B,
    offset: u32,
    bytes: [u8; N],
    now: Cycle,
) {
    let at = offset as usize & !(N - 1);
    if let Some(slot) = bus.scratchpad(now).get_mut(at..at + N) {
        slot.copy_from_slice(&bytes);
    }
}

/// The bus as the I/O helpers see it: an address below the scratchpad's length is an
/// offset in the scratchpad, anything else is a physical address.
pub(crate) struct IoOrScratchpad<'a, B>(pub(crate) &'a mut B);

macro_rules! access {
    ($read:ident, $write:ident, $ty:ty) => {
        pub(crate) fn $read(&mut self, addr: u32, now: Cycle) -> ($ty, ps2_types::bus::Cost) {
            if addr < SCRATCHPAD_LEN {
                (<$ty>::from_le_bytes(read(self.0, addr, now)), 0)
            } else {
                self.0.$read(addr, now)
            }
        }

        pub(crate) fn $write(&mut self, addr: u32, value: $ty, now: Cycle) -> ps2_types::bus::Cost {
            if addr < SCRATCHPAD_LEN {
                write(self.0, addr, value.to_le_bytes(), now);
                0
            } else {
                self.0.$write(addr, value, now)
            }
        }
    };
}

impl<B: EeBus> IoOrScratchpad<'_, B> {
    access!(read8, write8, u8);
    access!(read16, write16, u16);
    access!(read32, write32, u32);
    access!(read64, write64, u64);
    access!(read128, write128, u128);
}
