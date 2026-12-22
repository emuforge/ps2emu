//! The Emotion Engine's four 16-bit hardware timers.
//!
//! All facts are from ps2tek, "EE Timers":
//! - Registers at `10000000h + n * 800h` (`Tn_COUNT` +00h, `Tn_MODE` +10h,
//!   `Tn_COMP` +20h, and `Tn_HOLD` +30h on timers 0 and 1 only).
//! - Clock sources in `Tn_MODE[1:0]`: bus clock (2 EE cycles), bus clock / 16
//!   (32 EE cycles), bus clock / 256 (512 EE cycles), or HBLANK.
//! - Gate enable (`GATE`, bit 2), gate type (`GATS`, bit 3: 0 = HBLANK,
//!   1 = VBLANK), and gate mode (`GATM`, bits 4..5: 0 = count while gate not
//!   active, 1 = reset on low-to-high, 2 = reset on high-to-low, 3 = reset on
//!   both transitions).
//! - `ZRET` (bit 6) clears the counter on compare match; `CUE` (bit 7) enables
//!   counting; `CMPE` (bit 8) and `OVFE` (bit 9) enable compare and overflow
//!   interrupts; `EQUF` (bit 10) and `OVFF` (bit 11) are write-1-to-clear flags.
//! - Interrupts are edge-triggered on a 0-to-1 transition of `EQUF` or `OVFF`.
//! - Scanline and vertical blank timings: NTSC has 262 lines (240 active, 22 in
//!   vertical blank) at 9370 bus cycles per line; PAL has 312 lines (286 active,
//!   26 in vertical blank) at 9436 bus cycles per line.
//! - On an SBUS interrupt, timers 0 and 1 copy their current `COUNT` into `HOLD`.
//!
//! Not known (custom timer ELFs will settle these; ps2autotests has no `timer/` suite):
//! - How long HBLANK stays active within a scanline (ps2tek gives scanline
//!   length only). This implementation uses [`HBLANK_ACTIVE_EE_CYCLES`] (1 bus
//!   cycle at the end of each scanline) as a deterministic placeholder.
//! - Whether `EQUF` and `OVFF` latch when `CMPE` and `OVFE` are 0; they latch
//!   on match/overflow here and only raise an IRQ when enabled and transitioning
//!   0 to 1.
//! - Whether prescalers reset on `Tn_COUNT` or `Tn_MODE` writes; they follow
//!   global bus-clock phase here.
//! - Whether `Tn_HOLD` is writable by the EE on timers 0 and 1.

use forge_state::state_struct;
use ps2_types::Cycle;
use ps2_types::irq::EeIrq;
use ps2_types::sched::NEVER;

/// Register offset of `Tn_COUNT` within a timer's 800h block (ps2tek, "EE Timers").
pub const COUNT_OFFSET: u32 = 0x00;
/// Register offset of `Tn_MODE` within a timer's 800h block (ps2tek, "EE Timers").
pub const MODE_OFFSET: u32 = 0x10;
/// Register offset of `Tn_COMP` within a timer's 800h block (ps2tek, "EE Timers").
pub const COMP_OFFSET: u32 = 0x20;
/// Register offset of `Tn_HOLD` within a timer's 800h block, timers 0 and 1 only
/// (ps2tek, "EE Timers").
pub const HOLD_OFFSET: u32 = 0x30;

/// Stride in bytes between consecutive timers in [`ps2_types::map::IoBlock::Timers`].
pub const TIMER_STRIDE: u32 = 0x800;

/// Bit mask for `Tn_MODE.CLKS` (bits 0..=1).
pub const MODE_CLKS_MASK: u32 = 0x0003;
/// Bit mask for `Tn_MODE.GATE` (bit 2): gate enable.
pub const MODE_GATE: u32 = 1 << 2;
/// Bit mask for `Tn_MODE.GATS` (bit 3): gate type (0 = HBLANK, 1 = VBLANK).
pub const MODE_GATS: u32 = 1 << 3;
/// Shift of `Tn_MODE.GATM` (bits 4..=5): gate mode.
pub const MODE_GATM_SHIFT: u32 = 4;
/// Bit mask for `Tn_MODE.ZRET` (bit 6): clear counter on compare match.
pub const MODE_ZRET: u32 = 1 << 6;
/// Bit mask for `Tn_MODE.CUE` (bit 7): timer enable.
pub const MODE_CUE: u32 = 1 << 7;
/// Bit mask for `Tn_MODE.CMPE` (bit 8): compare interrupt enable.
pub const MODE_CMPE: u32 = 1 << 8;
/// Bit mask for `Tn_MODE.OVFE` (bit 9): overflow interrupt enable.
pub const MODE_OVFE: u32 = 1 << 9;
/// Bit mask for `Tn_MODE.EQUF` (bit 10): compare interrupt flag (write 1 to clear).
pub const MODE_EQUF: u32 = 1 << 10;
/// Bit mask for `Tn_MODE.OVFF` (bit 11): overflow interrupt flag (write 1 to clear).
pub const MODE_OVFF: u32 = 1 << 11;

/// Writable configuration bits of `Tn_MODE` (bits 0..=9).
const MODE_CONFIG_MASK: u32 = 0x03FF;
/// Write-1-to-clear flag bits of `Tn_MODE` (bits 10..=11).
const MODE_FLAG_MASK: u32 = MODE_EQUF | MODE_OVFF;

/// EE cycles per scanline in NTSC: 9370 bus cycles * 2 (ps2tek, "EE Timers").
pub const NTSC_EE_PER_LINE: Cycle = 9370 * 2;
/// Active (non-VBLANK) scanlines in NTSC (ps2tek, "EE Timers").
pub const NTSC_ACTIVE_LINES: Cycle = 240;
/// Total scanlines per frame in NTSC: 240 active + 22 blank (ps2tek, "EE Timers").
pub const NTSC_TOTAL_LINES: Cycle = 262;

/// EE cycles per scanline in PAL: 9436 bus cycles * 2 (ps2tek, "EE Timers").
pub const PAL_EE_PER_LINE: Cycle = 9436 * 2;
/// Active (non-VBLANK) scanlines in PAL (ps2tek, "EE Timers").
pub const PAL_ACTIVE_LINES: Cycle = 286;
/// Total scanlines per frame in PAL: 286 active + 26 blank (ps2tek, "EE Timers").
pub const PAL_TOTAL_LINES: Cycle = 312;

/// EE cycles per NTSC frame (`262 * 18740`).
const NTSC_EE_PER_FRAME: Cycle = NTSC_TOTAL_LINES * NTSC_EE_PER_LINE;
/// EE cycles per PAL frame (`312 * 18872`).
const PAL_EE_PER_FRAME: Cycle = PAL_TOTAL_LINES * PAL_EE_PER_LINE;

#[inline(always)]
const fn div_line(c: Cycle, pal: bool) -> Cycle {
    if pal { c / PAL_EE_PER_LINE } else { c / NTSC_EE_PER_LINE }
}

#[inline(always)]
const fn div_frame(c: Cycle, pal: bool) -> Cycle {
    if pal { c / PAL_EE_PER_FRAME } else { c / NTSC_EE_PER_FRAME }
}

/// Duration of HBLANK active pulse in EE cycles within a scanline.
///
/// Not known: ps2tek gives total bus cycles per scanline (9370 NTSC, 9436 PAL)
/// but not how many cycles HBLANK stays active. Placeholder of 1 bus cycle
/// (2 EE cycles) at the end of each scanline; custom timer ELFs will settle it.
pub const HBLANK_ACTIVE_EE_CYCLES: Cycle = 2;

/// EE IRQ line for each timer index 0..=3 (ps2tek, "EE Interrupt Controller (INTC)").
pub const TIMER_IRQS: [EeIrq; 4] = [EeIrq::Timer0, EeIrq::Timer1, EeIrq::Timer2, EeIrq::Timer3];

/// Gate signal transition at a period boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateEdge {
    LowToHigh,
    HighToLow,
}

/// One of the four timers (ps2tek, "EE Timers"). `HOLD` is there on timers 0
/// and 1 only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timer {
    /// `Tn_COUNT`, at +00h.
    pub count: u32,
    /// `Tn_MODE`, at +10h.
    pub mode: u32,
    /// `Tn_COMP`, at +20h.
    pub comp: u32,
    /// `Tn_HOLD`, at +30h.
    pub hold: u32,
}

state_struct!(Timer { count, mode, comp, hold });

impl Timer {
    /// Length of one scanline in EE cycles for `pal` (false = NTSC, true = PAL).
    #[must_use]
    pub const fn ee_per_line(pal: bool) -> Cycle {
        if pal { PAL_EE_PER_LINE } else { NTSC_EE_PER_LINE }
    }

    /// Length of active display (before VBLANK) and one full frame in EE cycles.
    #[must_use]
    pub const fn vblank_window(pal: bool) -> (Cycle, Cycle) {
        if pal {
            (PAL_ACTIVE_LINES * PAL_EE_PER_LINE, PAL_TOTAL_LINES * PAL_EE_PER_LINE)
        } else {
            (NTSC_ACTIVE_LINES * NTSC_EE_PER_LINE, NTSC_TOTAL_LINES * NTSC_EE_PER_LINE)
        }
    }

    /// EE cycles per timer tick according to `Tn_MODE.CLKS` (ps2tek, "EE Timers").
    #[must_use]
    pub const fn tick_period_ee(&self, pal: bool) -> Cycle {
        match self.mode & MODE_CLKS_MASK {
            0 => 2,
            1 => 32,
            2 => 512,
            _ => Self::ee_per_line(pal),
        }
    }

    /// Reads one of the timer's registers at `reg_offset` (00h, 10h, 20h, 30h).
    ///
    /// `has_hold` is true for timers 0 and 1 and false for timers 2 and 3.
    #[must_use]
    pub const fn read32(&self, reg_offset: u32, has_hold: bool) -> u32 {
        match reg_offset {
            COUNT_OFFSET => self.count & 0xFFFF,
            MODE_OFFSET => self.mode & (MODE_CONFIG_MASK | MODE_FLAG_MASK),
            COMP_OFFSET => self.comp & 0xFFFF,
            HOLD_OFFSET if has_hold => self.hold & 0xFFFF,
            _ => 0,
        }
    }

    /// Writes one of the timer's registers at `reg_offset` (00h, 10h, 20h, 30h).
    ///
    /// Writing 1 to `EQUF` (bit 10) or `OVFF` (bit 11) in `Tn_MODE` clears that
    /// flag (ps2tek, "EE Timers").
    pub const fn write32(&mut self, reg_offset: u32, value: u32, has_hold: bool) {
        match reg_offset {
            COUNT_OFFSET => self.count = value & 0xFFFF,
            MODE_OFFSET => {
                let flags = (self.mode & MODE_FLAG_MASK) & !(value & MODE_FLAG_MASK);
                self.mode = flags | (value & MODE_CONFIG_MASK);
            }
            COMP_OFFSET => self.comp = value & 0xFFFF,
            HOLD_OFFSET if has_hold => self.hold = value & 0xFFFF,
            _ => {}
        }
    }

    /// Latches `COUNT` into `HOLD` on an SBUS interrupt (timers 0 and 1 only;
    /// ps2tek, "EE Timers").
    pub const fn latch_hold(&mut self) {
        self.hold = self.count & 0xFFFF;
    }

    /// Ticks required from the current 16-bit counter to reach `COMP` (1..=65536).
    #[must_use]
    const fn ticks_to_compare(&self) -> u64 {
        let count = (self.count & 0xFFFF) as u64;
        let comp = (self.comp & 0xFFFF) as u64;
        if comp > count { comp - count } else { 0x1_0000 - count + comp }
    }

    /// Ticks required from the current 16-bit counter to wrap `FFFFh -> 0000h` (1..=65536).
    #[must_use]
    const fn ticks_to_overflow(&self) -> u64 {
        0x1_0000 - ((self.count & 0xFFFF) as u64)
    }

    /// Returns `(period, active_start)` for the selected gate source.
    #[must_use]
    const fn gate_window(&self, pal: bool) -> (Cycle, Cycle) {
        if (self.mode & MODE_GATS) != 0 {
            let (active_end, frame_len) = Self::vblank_window(pal);
            (frame_len, active_end)
        } else {
            let line = Self::ee_per_line(pal);
            (line, line - HBLANK_ACTIVE_EE_CYCLES)
        }
    }

    /// Earliest EE cycle after `at` at which this timer could raise an
    /// interrupt. May be early (for gated timers at gate boundaries), never late.
    #[must_use]
    pub fn next_event(&self, at: Cycle, pal: bool) -> Cycle {
        if (self.mode & MODE_CUE) == 0 {
            return NEVER;
        }
        let can_cmp = (self.mode & MODE_CMPE) != 0 && (self.mode & MODE_EQUF) == 0;
        let can_ovf = (self.mode & MODE_OVFE) != 0 && (self.mode & MODE_OVFF) == 0;
        if !can_cmp && !can_ovf {
            return NEVER;
        }

        let zret = (self.mode & MODE_ZRET) != 0;
        let count = self.count & 0xFFFF;
        let comp = self.comp & 0xFFFF;
        // If ZRET clears the counter before FFFFh->0000h and no gate can interfere,
        // overflow cannot happen unless count is already >= comp (or comp == 0).
        let gate_on = (self.mode & MODE_GATE) != 0;
        let ovf_reachable = can_ovf && (!zret || comp == 0 || count >= comp);

        let ticks_needed = match (can_cmp, ovf_reachable) {
            (true, true) => self.ticks_to_compare().min(self.ticks_to_overflow()),
            (true, false) => self.ticks_to_compare(),
            (false, true) => self.ticks_to_overflow(),
            (false, false) => return NEVER,
        };

        let clks = self.mode & MODE_CLKS_MASK;
        let tick_cycle = match clks {
            0 => ((at >> 1).saturating_add(ticks_needed)) << 1,
            1 => ((at >> 5).saturating_add(ticks_needed)) << 5,
            2 => ((at >> 9).saturating_add(ticks_needed)) << 9,
            _ => {
                let tick_period = Self::ee_per_line(pal);
                div_line(at, pal).saturating_add(ticks_needed).saturating_mul(tick_period)
            }
        };

        if !gate_on {
            return tick_cycle;
        }

        let gate_mode = (self.mode >> MODE_GATM_SHIFT) & 0x3;
        let vblank_gate = (self.mode & MODE_GATS) != 0;
        let (period, active_start) = self.gate_window(pal);
        let base = if vblank_gate { div_frame(at, pal) } else { div_line(at, pal) } * period;
        let pos = at - base;
        if pos < active_start {
            let boundary = base.saturating_add(active_start);
            tick_cycle.min(boundary)
        } else {
            let boundary = base.saturating_add(period);
            if gate_mode == 0 {
                // Gate is active and mode 0 pauses counting until gate goes low.
                boundary
            } else {
                tick_cycle.min(boundary)
            }
        }
    }

    /// Advances this timer from `from` to `to`, raising `irq` in `raised` on any
    /// 0-to-1 transition of an enabled interrupt flag.
    pub fn advance(&mut self, from: Cycle, to: Cycle, pal: bool, irq: EeIrq, raised: &mut u32) {
        if to <= from || (self.mode & MODE_CUE) == 0 {
            return;
        }

        let gate_on = (self.mode & MODE_GATE) != 0;
        let clks = self.mode & MODE_CLKS_MASK;
        if !gate_on {
            let ticks = match clks {
                0 => (to >> 1) - (from >> 1),
                1 => (to >> 5) - (from >> 5),
                2 => (to >> 9) - (from >> 9),
                _ => div_line(to, pal) - div_line(from, pal),
            };
            if ticks > 0 {
                self.apply_ticks(ticks, irq, raised);
            }
            return;
        }

        let gate_mode = (self.mode >> MODE_GATM_SHIFT) & 0x3;
        let vblank_gate = (self.mode & MODE_GATS) != 0;
        let (gate_period, gate_active_start) = self.gate_window(pal);

        let mut cur = from;
        while cur < to {
            let (seg_end, counting, edge) = {
                let base = if vblank_gate { div_frame(cur, pal) } else { div_line(cur, pal) }
                    * gate_period;
                let pos = cur - base;
                if pos < gate_active_start {
                    let boundary = base.saturating_add(gate_active_start);
                    if boundary <= to {
                        (boundary, true, Some(GateEdge::LowToHigh))
                    } else {
                        (to, true, None)
                    }
                } else {
                    let boundary = base.saturating_add(gate_period);
                    let counts = gate_mode != 0;
                    if boundary <= to {
                        (boundary, counts, Some(GateEdge::HighToLow))
                    } else {
                        (to, counts, None)
                    }
                }
            };

            if counting {
                let ticks = match clks {
                    0 => (seg_end >> 1) - (cur >> 1),
                    1 => (seg_end >> 5) - (cur >> 5),
                    2 => (seg_end >> 9) - (cur >> 9),
                    _ => div_line(seg_end, pal) - div_line(cur, pal),
                };
                if ticks > 0 {
                    self.apply_ticks(ticks, irq, raised);
                }
            }

            cur = seg_end;
            if let Some(edge) = edge {
                let reset = match edge {
                    GateEdge::LowToHigh => gate_mode == 1 || gate_mode == 3,
                    GateEdge::HighToLow => gate_mode == 2 || gate_mode == 3,
                };
                if reset {
                    self.count = 0;
                }
            }
        }
    }

    /// Applies `ticks` timer increments in O(1) time, firing compare/overflow
    /// flags and edge-triggered interrupts identically to 1-tick stepping.
    fn apply_ticks(&mut self, mut ticks: u64, irq: EeIrq, raised: &mut u32) {
        let zret = (self.mode & MODE_ZRET) != 0;
        let comp = self.comp & 0xFFFF;
        let irq_bit = 1u32 << (irq as u32);

        while ticks > 0 {
            let t_ovf = self.ticks_to_overflow();
            let t_cmp = self.ticks_to_compare();
            let step = t_ovf.min(t_cmp);

            if ticks < step {
                self.count = (((self.count & 0xFFFF) as u64 + ticks) & 0xFFFF) as u32;
                return;
            }

            ticks -= step;
            self.count = (((self.count & 0xFFFF) as u64 + step) & 0xFFFF) as u32;

            if step == t_ovf {
                let was_set = (self.mode & MODE_OVFF) != 0;
                self.mode |= MODE_OVFF;
                if !was_set && (self.mode & MODE_OVFE) != 0 {
                    *raised |= irq_bit;
                }
            }

            if step == t_cmp {
                let was_set = (self.mode & MODE_EQUF) != 0;
                self.mode |= MODE_EQUF;
                if !was_set && (self.mode & MODE_CMPE) != 0 {
                    *raised |= irq_bit;
                }
                if zret {
                    self.count = 0;
                }
            }

            // Skip any remaining whole repeating cycles once no further flag
            // can transition from 0 to 1.
            if zret {
                let cycle_len = if comp == 0 { 0x1_0000u64 } else { u64::from(comp) };
                let equf_done = (self.mode & MODE_EQUF) != 0;
                let ovff_done = comp != 0 || (self.mode & MODE_OVFF) != 0;
                if self.count == 0 && equf_done && ovff_done && ticks >= cycle_len {
                    ticks %= cycle_len;
                }
            } else {
                let both_done = (self.mode & MODE_FLAG_MASK) == MODE_FLAG_MASK;
                if both_done && ticks >= 0x1_0000 {
                    ticks %= 0x1_0000;
                }
            }
        }
    }
}
