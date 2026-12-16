//! Video frame timing, vertical-blank interrupt clock, and headless run types.
//!
//! Scanline and vertical-blank timings come from ps2tek ("EE Timers") via
//! [`ps2_gs::VideoTiming`] and [`ps2_types::clock::Domain::BUS`].

use ps2_gs::VideoTiming;
use ps2_types::Cycle;
use ps2_types::clock::Domain;
use ps2_types::irq::{EeIrq, IopIrq, Lines};
use ps2_types::sched::Timed;

use crate::PowerOn;

/// Video standard that fixes scanline and vertical-blank timing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoStandard {
    /// NTSC: 262 lines (240 active, 22 blank), 9370 bus cycles/line (ps2tek, "EE Timers").
    #[default]
    Ntsc,
    /// PAL: 312 lines (286 active, 26 blank), 9436 bus cycles/line (ps2tek, "EE Timers").
    Pal,
}

impl VideoStandard {
    /// Converts a PAL boolean flag into a [`VideoStandard`].
    #[must_use]
    pub const fn from_pal(pal: bool) -> Self {
        if pal { Self::Pal } else { Self::Ntsc }
    }

    /// Whether this standard is PAL.
    #[must_use]
    pub const fn is_pal(self) -> bool {
        matches!(self, Self::Pal)
    }

    /// The video timing constants for this standard.
    #[must_use]
    pub const fn timing(self) -> VideoTiming {
        match self {
            Self::Ntsc => VideoTiming::NTSC,
            Self::Pal => VideoTiming::PAL,
        }
    }

    /// EE cycles per scanline (`bus_cycles_per_line * Domain::BUS.ee`, ps2tek "EE Timers").
    #[must_use]
    pub const fn ee_cycles_per_line(self) -> Cycle {
        self.timing().bus_cycles_per_line as Cycle * Domain::BUS.ee
    }

    /// EE cycles per frame (`lines * ee_cycles_per_line`, ps2tek "EE Timers").
    #[must_use]
    pub const fn ee_cycles_per_frame(self) -> Cycle {
        self.timing().lines() as Cycle * self.ee_cycles_per_line()
    }
}

/// Configuration for creating a [`crate::Machine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    /// Video standard (NTSC or PAL).
    pub video: VideoStandard,
    /// Deterministic power-on RAM fill and RNG seed.
    pub power_on: PowerOn,
}

/// Why a headless run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Completed the requested number of frames.
    FrameLimit,
    /// Reached the requested EE cycle budget.
    CycleLimit,
    /// The Emotion Engine program counter reached the target address.
    ReachedPc,
    /// The guest program exited cleanly to the BIOS launcher wait loop.
    Exited,
}

/// Summary returned by [`crate::Machine::run_headless`],
/// [`crate::Machine::run_headless_with_options`], and
/// [`crate::Machine::run_until_pc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunSummary {
    /// Why execution stopped.
    pub stop: StopReason,
    /// Complete frames elapsed during the run.
    pub frames: usize,
    /// EE cycles elapsed during the run.
    pub cycles: Cycle,
    /// EE program counter when the run stopped.
    pub pc: u32,
}

/// Video scanline and vertical-blank clock driven by EE cycles ([`Timed`]).
///
/// Raises [`EeIrq::VblankStart`] / [`IopIrq::VblankStart`] when entering
/// vertical blank and [`EeIrq::VblankEnd`] / [`IopIrq::VblankEnd`] when a frame
/// wraps back to line 0 (ps2tek, "EE Timers", "EE Interrupt Controller (INTC)",
/// "IOP Interrupts").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameClock {
    video: VideoStandard,
    at: Cycle,
    frame: u64,
    line: u32,
    line_cycle: u32,
    in_vblank: bool,
    ee_irqs: Lines,
    iop_irqs: Lines,
}

impl FrameClock {
    /// Starts at cycle 0, frame 0, line 0 (active display).
    #[must_use]
    pub const fn new(video: VideoStandard) -> Self {
        Self {
            video,
            at: 0,
            frame: 0,
            line: 0,
            line_cycle: 0,
            in_vblank: false,
            ee_irqs: Lines(0),
            iop_irqs: Lines(0),
        }
    }

    /// Reconstructs the clock position from a saved EE cycle count.
    #[must_use]
    pub const fn at_cycle(now: Cycle, video: VideoStandard) -> Self {
        let timing = video.timing();
        let cpl = video.ee_cycles_per_line();
        let cpf = video.ee_cycles_per_frame();
        let frame = now / cpf;
        let in_frame = now % cpf;
        let line = (in_frame / cpl) as u32;
        let line_cycle = (in_frame % cpl) as u32;
        Self {
            video,
            at: now,
            frame,
            line,
            line_cycle,
            in_vblank: line >= timing.active_lines,
            ee_irqs: Lines(0),
            iop_irqs: Lines(0),
        }
    }

    /// Current EE cycle this clock has caught up to.
    #[must_use]
    pub const fn at(&self) -> Cycle {
        self.at
    }

    /// Video standard used by this clock.
    #[must_use]
    pub const fn video(&self) -> VideoStandard {
        self.video
    }

    /// EE cycles in one scanline.
    #[must_use]
    pub const fn cycles_per_line(&self) -> Cycle {
        self.video.ee_cycles_per_line()
    }

    /// EE cycles in one frame.
    #[must_use]
    pub const fn cycles_per_frame(&self) -> Cycle {
        self.video.ee_cycles_per_frame()
    }

    /// Completed frames since power-on.
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// Current scanline within the frame (`0..timing.lines()`).
    #[must_use]
    pub const fn line(&self) -> u32 {
        self.line
    }

    /// Whether the current scanline is inside vertical blank.
    #[must_use]
    pub const fn in_vblank(&self) -> bool {
        self.in_vblank
    }

    /// Takes and clears EE interrupt lines raised since the last call.
    #[must_use]
    pub const fn take_ee_lines(&mut self) -> Lines {
        Lines(self.ee_irqs.take())
    }

    /// Takes and clears IOP interrupt lines raised since the last call.
    #[must_use]
    pub const fn take_iop_irqs(&mut self) -> u32 {
        self.iop_irqs.take()
    }

    fn advance_one_line(&mut self, active_lines: u32, total_lines: u32) {
        self.line += 1;
        if self.line == active_lines {
            self.in_vblank = true;
            self.ee_irqs.raise_ee(EeIrq::VblankStart);
            self.iop_irqs.raise_iop(IopIrq::VblankStart);
        } else if self.line == total_lines {
            self.line = 0;
            self.frame += 1;
            self.in_vblank = false;
            self.ee_irqs.raise_ee(EeIrq::VblankEnd);
            self.iop_irqs.raise_iop(IopIrq::VblankEnd);
        }
    }
}

impl Timed for FrameClock {
    /// Returns the exact EE cycle of the next vertical-blank edge
    /// (`VblankStart` or `VblankEnd`). Never late.
    fn next_event(&self) -> Cycle {
        let timing = self.video.timing();
        let target_line =
            if self.line < timing.active_lines { timing.active_lines } else { timing.lines() };
        let lines_remaining = u64::from(target_line - self.line);
        let cycles_remaining =
            lines_remaining * self.cycles_per_line() - u64::from(self.line_cycle);
        self.at.saturating_add(cycles_remaining)
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        let timing = self.video.timing();
        let cpl = self.cycles_per_line();
        let total_lines = timing.lines();
        let mut remaining = to - self.at;
        let to_line_end = cpl - u64::from(self.line_cycle);
        if remaining < to_line_end {
            self.line_cycle += remaining as u32;
            self.at = to;
            return;
        }
        remaining -= to_line_end;
        self.line_cycle = 0;
        self.advance_one_line(timing.active_lines, total_lines);

        let full_lines = remaining / cpl;
        let tail = (remaining % cpl) as u32;
        if full_lines > 0 {
            let cpf_lines = u64::from(total_lines);
            let whole_frames = full_lines / cpf_lines;
            if whole_frames > 0 {
                self.frame += whole_frames;
                self.ee_irqs.raise_ee(EeIrq::VblankStart);
                self.ee_irqs.raise_ee(EeIrq::VblankEnd);
                self.iop_irqs.raise_iop(IopIrq::VblankStart);
                self.iop_irqs.raise_iop(IopIrq::VblankEnd);
            }
            let extra_lines = (full_lines % cpf_lines) as u32;
            for _ in 0..extra_lines {
                self.advance_one_line(timing.active_lines, total_lines);
            }
        }
        self.line_cycle = tail;
        self.at = to;
    }
}

#[cfg(test)]
mod tests {
    use ps2_types::sched::lazy_matches_stepped;

    use super::*;

    #[test]
    fn frame_clock_ntsc_and_pal_cycle_counts_match_ps2tek() {
        assert_eq!(VideoStandard::Ntsc.ee_cycles_per_line(), 18_740);
        assert_eq!(VideoStandard::Ntsc.ee_cycles_per_frame(), 262 * 18_740);
        assert_eq!(VideoStandard::Pal.ee_cycles_per_line(), 18_872);
        assert_eq!(VideoStandard::Pal.ee_cycles_per_frame(), 312 * 18_872);
    }

    #[test]
    fn frame_clock_lazy_matches_stepped_across_vblank_edges() {
        for video in [VideoStandard::Ntsc, VideoStandard::Pal] {
            let cpl = video.ee_cycles_per_line();
            let vblank_start = u64::from(video.timing().active_lines) * cpl;
            let frame_end = video.ee_cycles_per_frame();

            // Window crossing active -> VBlankStart.
            let from = vblank_start - 2_000;
            let to = vblank_start + 2_000;
            let clock = FrameClock::at_cycle(from, video);
            assert!(lazy_matches_stepped(&clock, from, to), "{video:?} active->vblank");

            // Window crossing VBlankEnd -> next frame.
            let from = frame_end - 2_000;
            let to = frame_end + 2_000;
            let clock = FrameClock::at_cycle(from, video);
            assert!(lazy_matches_stepped(&clock, from, to), "{video:?} vblank->next");
        }
    }

    #[test]
    fn frame_clock_raises_vblank_start_and_end_irqs_once_per_frame() {
        let mut clock = FrameClock::new(VideoStandard::Ntsc);
        let cpl = clock.cycles_per_line();
        let active_end = u64::from(VideoStandard::Ntsc.timing().active_lines) * cpl;
        assert_eq!(clock.next_event(), active_end);

        clock.catch_up(active_end - 1);
        assert!(!clock.in_vblank());
        assert_eq!(clock.take_ee_lines().take(), 0);

        clock.catch_up(active_end);
        assert!(clock.in_vblank());
        assert_eq!(clock.take_ee_lines().take(), 1 << EeIrq::VblankStart as u32);
        assert_eq!(clock.take_iop_irqs(), 1 << IopIrq::VblankStart as u32);

        let frame_end = clock.cycles_per_frame();
        assert_eq!(clock.next_event(), frame_end);
        clock.catch_up(frame_end);
        assert!(!clock.in_vblank());
        assert_eq!(clock.frame(), 1);
        assert_eq!(clock.take_ee_lines().take(), 1 << EeIrq::VblankEnd as u32);
        assert_eq!(clock.take_iop_irqs(), 1 << IopIrq::VblankEnd as u32);
    }
}
