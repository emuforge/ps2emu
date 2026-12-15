//! The GIF: the three paths into the GS, which one runs, and the GIFtags it
//! reads.
//!
//! PATH1 comes from VU1's `XGKICK`, PATH2 from VIF1's `DIRECT` and `DIRECTHL`,
//! and PATH3 from DMA channel 2, which reaches it as a
//! [`ps2_types::dma::DmaPeer`]. One path runs at a time; when it stops, the
//! highest-priority path that waits starts ([`Arbiter`]). The GIF gives the GS
//! register writes and image data ([`ps2_types::gif::GsInput`]).
//!
//! What ps2tek ("Graphics Interface (GIF)", "GIF PATH3 Masking") does not say
//! is not known yet: what intermittent mode (`GIF_MODE` bit 2) does, and at
//! which points a running PATH3 can be interrupted. ps2autotests' GIF tests
//! and games would settle it; `docs/hw/gif.md` keeps the list.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};
use ps2_types::gif::GifPath;

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"GIF ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// PATH3's FIFO holds 16 quadwords (ps2tek, "Graphics Interface (GIF)" and
/// `GIF_STAT`'s FIFO count). PATH1 and PATH2 have none.
pub const PATH3_FIFO_QWORDS: usize = 16;

/// Which path runs, and which wait.
///
/// Plain data: the paths as bits (bit 1 for PATH1, and so on), so that it is
/// saved as it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arbiter {
    /// The paths that wait, one bit each.
    pub queued: u8,
    /// The path that runs, or 0.
    pub active: u8,
    /// Whether PATH3 is masked, by `GIF_MODE` bit 0 or VIF1's `MSKPATH3`. A
    /// masked PATH3 is not started; its data waits in its FIFO.
    pub path3_masked: bool,
}

state_struct!(Arbiter { queued, active, path3_masked });

impl Arbiter {
    /// A path has data for the GS.
    pub const fn queue(&mut self, path: GifPath) {
        self.queued |= 1 << path as u8;
    }

    /// The path that runs, if one does.
    #[must_use]
    pub const fn active(self) -> Option<GifPath> {
        match self.active {
            1 => Some(GifPath::Path1),
            2 => Some(GifPath::Path2),
            3 => Some(GifPath::Path3),
            _ => None,
        }
    }

    /// The running path has stopped at the end of a packet.
    pub const fn stop(&mut self) {
        self.active = 0;
    }

    /// Starts the highest-priority path that waits, unless one runs, and
    /// returns the one that runs. A running path is never taken over.
    pub fn choose(&mut self) -> Option<GifPath> {
        if self.active().is_none() {
            let masked = if self.path3_masked { 1 << GifPath::Path3 as u8 } else { 0 };
            let ready = self.queued & !masked;
            let waits = |p: &&GifPath| (ready & (1 << **p as u8)) != 0;
            if let Some(&path) = GifPath::BY_PRIORITY.iter().find(waits) {
                self.queued &= !(1 << path as u8);
                self.active = path as u8;
            }
        }
        self.active()
    }
}

/// The GIF's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gif {
    /// The cycle the GIF has caught up to.
    pub at: u64,
    /// What was last written to `GIF_MODE` (10003010h).
    pub mode: u32,
    /// `GIF_STAT` (10003020h).
    pub stat: u32,
    /// `GIF_P3CNT` (10003090h).
    pub p3cnt: u32,
    /// `GIF_P3TAG` (100030A0h).
    pub p3tag: u32,
    /// Which path runs.
    pub arbiter: Arbiter,
}

state_struct!(Gif { at, mode, stat, p3cnt, p3tag, arbiter });

impl Gif {
    /// Saves or loads the GIF's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_gif_is_pinned() {
        let mut io = StateIo::probe();
        Gif::default().state_section(&mut io);
        assert_eq!(io.shape(), "GIF v1{8,4,4,4,4,1,1,1,}");
    }

    #[test]
    fn path1_goes_before_path2_and_path3() {
        let mut arbiter = Arbiter::default();
        arbiter.queue(GifPath::Path3);
        arbiter.queue(GifPath::Path1);
        arbiter.queue(GifPath::Path2);
        assert_eq!(arbiter.choose(), Some(GifPath::Path1));
        arbiter.stop();
        assert_eq!(arbiter.choose(), Some(GifPath::Path2));
        arbiter.stop();
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
        arbiter.stop();
        assert_eq!(arbiter.choose(), None);
    }

    #[test]
    fn a_running_path_is_not_taken_over() {
        let mut arbiter = Arbiter::default();
        arbiter.queue(GifPath::Path3);
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
        arbiter.queue(GifPath::Path1);
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
    }

    #[test]
    fn a_masked_path3_waits() {
        let mut arbiter = Arbiter { path3_masked: true, ..Arbiter::default() };
        arbiter.queue(GifPath::Path3);
        assert_eq!(arbiter.choose(), None);
        arbiter.path3_masked = false;
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
    }
}
