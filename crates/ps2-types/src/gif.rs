//! The GIF's three paths to the GS, and what the GS takes from it.
//!
//! The GS is given register writes and image data by the GIF, never bus
//! writes, except for its privileged registers, which are a
//! [`crate::bus::Device`] at [`crate::map::Region::GsPrivileged`].

use crate::Cycle;

/// A way into the GIF (ps2tek, "Graphics Interface (GIF)").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum GifPath {
    /// From VU1's `XGKICK`. The highest priority.
    Path1 = 1,
    /// From VIF1's `DIRECT` and `DIRECTHL`.
    Path2 = 2,
    /// From DMA channel 2. The lowest priority, and the only one with a FIFO
    /// (16 quadwords).
    Path3 = 3,
}

impl GifPath {
    /// The paths, highest priority first.
    pub const BY_PRIORITY: [Self; 3] = [Self::Path1, Self::Path2, Self::Path3];
}

/// What the GS takes from the GIF.
pub trait GsInput {
    /// A write to one of the GS's general registers, by its address (`0x00` to
    /// `0x7F`), as the GIF makes it from a packed, reglist or A+D write.
    fn write_reg(&mut self, reg: u8, value: u64, now: Cycle);
    /// 64 bits of image data for a transfer into the GS's memory (`HWREG`, and
    /// the GIF's image mode).
    fn write_image(&mut self, value: u64, now: Cycle);
    /// Batched 128-bit image quadwords for a GIF `IMAGE` mode transfer (low 64
    /// bits first, then high 64 bits). Defaults to calling [`Self::write_image`].
    fn write_image_qwords(&mut self, qwords: &[u128], now: Cycle) {
        for &qw in qwords {
            self.write_image(qw as u64, now);
            self.write_image((qw >> 64) as u64, now);
        }
    }
    /// Fast batched vertex kick for `PACKED` `STQ + RGBA + XYZF2/XYZ2` (the
    /// standard VU1 3D vertex format), avoiding 3 separate `write_reg` calls
    /// and 3 `catch_up` checks per vertex.
    #[inline]
    fn kick_packed_vertex(
        &mut self,
        st: u64,
        rgbaq: u64,
        xyz_val: u64,
        has_fog_24z: bool,
        drawing_kick: bool,
        now: Cycle,
    ) {
        self.write_reg(0x02, st, now);
        self.write_reg(0x01, rgbaq, now);
        let reg = match (has_fog_24z, drawing_kick) {
            (true, true) => 0x04,
            (false, true) => 0x05,
            (true, false) => 0x0C,
            (false, false) => 0x0D,
        };
        self.write_reg(reg, xyz_val, now);
    }
    /// 64 bits of image data from the GS's memory, when the transfer goes the
    /// other way (`BUSDIR`); `None` when there is none yet.
    fn read_image(&mut self, now: Cycle) -> Option<u64>;
}
