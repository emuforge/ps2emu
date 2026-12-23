//! Scratchpad accesses while DMA uses the scratchpad.
//!
//! Compiled code reads and writes the scratchpad directly only while no DMA channel
//! that uses it can run. Otherwise each access goes through the bus with its own cycle,
//! so what it sees does not depend on where blocks end.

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

/// The bus as the I/O helpers see it: an address below the scratchpad's length is an
/// offset in the scratchpad, anything else is a physical address.
pub(crate) struct IoOrScratchpad<'a, B> {
    pub(crate) bus: &'a mut B,
    /// The access is one to the scratchpad that DMA can wait for.
    pub(crate) as_is: bool,
}

impl<'a, B: EeBus> IoOrScratchpad<'a, B> {
    pub(crate) fn new(bus: &'a mut B, addr: u32, now: Cycle) -> Self {
        let as_is = addr < SCRATCHPAD_LEN && bus.scratchpad_dma_can_wait(addr, now);
        Self { bus, as_is }
    }

    /// The `N` bytes that hold `offset` in the scratchpad, for an access at `now`.
    #[inline]
    fn bytes<const N: usize>(&mut self, offset: u32, now: Cycle) -> Option<&mut [u8; N]> {
        let whole = if self.as_is { self.bus.scratchpad_as_is() } else { self.bus.scratchpad(now) };
        let at = offset as usize & !(N - 1);
        whole.get_mut(at..at + N)?.try_into().ok()
    }
}

macro_rules! access {
    ($read:ident, $write:ident, $ty:ty) => {
        pub(crate) fn $read(&mut self, addr: u32, now: Cycle) -> ($ty, ps2_types::bus::Cost) {
            if addr < SCRATCHPAD_LEN {
                (self.bytes(addr, now).map_or(0, |bytes| <$ty>::from_le_bytes(*bytes)), 0)
            } else {
                self.bus.$read(addr, now)
            }
        }

        pub(crate) fn $write(&mut self, addr: u32, value: $ty, now: Cycle) -> ps2_types::bus::Cost {
            if addr < SCRATCHPAD_LEN {
                if let Some(bytes) = self.bytes(addr, now) {
                    *bytes = value.to_le_bytes();
                }
                0
            } else {
                self.bus.$write(addr, value, now)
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
