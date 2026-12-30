//! The six I/O processor timers.
//!
//! Register layout and behavior are from ps2tek, "IOP Timers":
//! - Timers 0..=2 are 16-bit at `1F80_1100h + n * 10h` (`IopIrq::Timer0..2`).
//! - Timers 3..=5 are 32-bit at `1F80_1480h + (n - 3) * 10h`
//!   (`IopIrq::Timer3..5`).
//! - Each timer has `count` (`+0h`), `mode` (`+4h`), and `target` (`+8h`).
//! - External clock rates use exact rational ratios to the IOP clock:
//!   - Timer 0 external signal: pixel clock `13.5 MHz` (ps2tek, "IOP Timers").
//!   - Timers 1 and 3 external signal: HBLANK (`18,740` EE cycles in NTSC,
//!     `18,872` EE cycles in PAL; ps2tek, "EE Timers").
//!
//! Not known: gate-enable / gate-mode behavior (`mode` bits 0..=2) on PS2
//! hardware; ps2tek names the bits without detailing PS2 gate sources. A
//! hardware test probing each timer with gate mode enabled would settle it.

use forge_state::state_struct;
use ps2_types::irq::IopIrq;

/// `mode` bit 0: gate enable (exact PS2 gate sources not known).
pub const MODE_GATE_ENABLE: u32 = 1;
/// `mode` bit 3: reset counter to zero when a compare match occurs.
pub const MODE_ZERO_RETURN: u32 = 1 << 3;
/// `mode` bit 4: enable compare interrupt.
pub const MODE_CMP_IRQ: u32 = 1 << 4;
/// `mode` bit 5: enable overflow interrupt.
pub const MODE_OVF_IRQ: u32 = 1 << 5;
/// `mode` bit 6: repeat interrupt (0 = one-shot clears bit 10).
pub const MODE_REPEAT: u32 = 1 << 6;
/// `mode` bit 7: `LEVL`, toggle bit 10 on IRQs when bit 6 is set.
pub const MODE_LEVL: u32 = 1 << 7;
/// `mode` bit 8: use external clock signal (pixel clock on T0, HBLANK on T1/T3).
pub const MODE_EXT_CLOCK: u32 = 1 << 8;
/// `mode` bit 9: Timer 2 prescaler (0 = /1, 1 = /8).
pub const MODE_T2_PRESCALE: u32 = 1 << 9;
/// `mode` bit 10: interrupts currently enabled (read-only status bit).
pub const MODE_IRQ_EN: u32 = 1 << 10;
/// `mode` bit 11: compare interrupt raised (cleared on read of `mode`).
pub const MODE_CMP_FLAG: u32 = 1 << 11;
/// `mode` bit 12: overflow interrupt raised (cleared on read of `mode`).
pub const MODE_OVF_FLAG: u32 = 1 << 12;
/// `mode` bits 13..=14: Timer 4/5 prescaler shift.
pub const MODE_T45_PRESCALE_SHIFT: u32 = 13;

/// Writable bits of `mode` (bits 0..=9 and 13..=14; bits 10..=12 are status).
const MODE_WRITE_MASK: u32 = 0x63FF;

/// Interrupt lines corresponding to timers 0..=5 (ps2tek, "IOP Interrupts").
pub const TIMER_IRQS: [IopIrq; 6] = [
    IopIrq::Timer0,
    IopIrq::Timer1,
    IopIrq::Timer2,
    IopIrq::Timer3,
    IopIrq::Timer4,
    IopIrq::Timer5,
];

/// A single IOP timer: `count` (`+0h`), `mode` (`+4h`), `target` (`+8h`), and
/// fractional clock accumulator (`sub_tick`) for exact rational prescaling.
///
/// Timers 0..=2 are 16 bits wide and timers 3..=5 are 32 bits wide.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs, reason = "count, mode, target are the hardware register names")]
pub struct Timer {
    pub count: u32,
    pub mode: u32,
    pub target: u32,
    /// Fractional numerator accumulated toward the next timer tick (`0..den`).
    pub sub_tick: u32,
}

state_struct!(Timer { count, mode, target, sub_tick });

impl Timer {
    /// Width mask for timer `index` (`0xFFFF` for 0..=2, `0xFFFF_FFFF` for 3..=5).
    #[inline]
    #[must_use]
    pub const fn mask(index: usize) -> u32 {
        if index < 3 { 0xFFFF } else { 0xFFFF_FFFF }
    }

    /// Wraparound modulus (`mask + 1`) for timer `index`.
    #[inline]
    #[must_use]
    const fn limit(index: usize) -> u64 {
        if index < 3 { 0x1_0000 } else { 0x1_0000_0000 }
    }

    /// Exact rational clock rate `(num, den)` in ticks per IOP cycle.
    ///
    /// - Sysclock prescalers (ps2tek, "IOP Timers"):
    ///   - Timer 2 (`mode.9`): `1/1` or `1/8`.
    ///   - Timers 4 and 5 (`mode.13..=14`): `0 => 1/1`, `1 => 1/8`,
    ///     `2 => 1/16`, `3 => 1/256`.
    /// - External clocks (`mode.8`):
    ///   - Timer 0: `13.5 MHz` pixel clock (ps2tek, "IOP Timers"):
    ///     `13_500_000 / 36_864_000 = 375 / 1024` (PS2 mode),
    ///     `13_500_000 / 33_868_800 = 625 / 1568` (PS1 mode).
    ///   - Timers 1 and 3: HBLANK (`18,740` EE cycles NTSC, `18,872` EE cycles
    ///     PAL; ps2tek, "EE Timers"):
    ///     - PS2 mode (`8` EE cycles/IOP): `2 / 4685` (NTSC), `1 / 2359` (PAL).
    ///     - PS1 mode (`1280/147` EE cycles/IOP): `64 / 137_739` (NTSC),
    ///       `160 / 346_773` (PAL).
    #[inline]
    #[must_use]
    pub const fn clock_ratio(&self, index: usize, ps1_mode: bool, pal: bool) -> (u32, u32) {
        let ext = (self.mode & MODE_EXT_CLOCK) != 0;
        let (num, base_den) = match index {
            0 if ext => {
                if ps1_mode {
                    (625, 1_568)
                } else {
                    (375, 1_024)
                }
            }
            1 | 3 if ext => match (ps1_mode, pal) {
                (false, false) => (2, 4_685),
                (false, true) => (1, 2_359),
                (true, false) => (64, 137_739),
                (true, true) => (160, 346_773),
            },
            _ => (1, 1),
        };

        let prescale = match index {
            2 if (self.mode & MODE_T2_PRESCALE) != 0 => 8,
            4 | 5 => match (self.mode >> MODE_T45_PRESCALE_SHIFT) & 3 {
                0 => 1,
                1 => 8,
                2 => 16,
                _ => 256,
            },
            _ => 1,
        };

        (num, base_den * prescale)
    }

    /// Reads register at word offset (`0x0` count, `0x4` mode, `0x8` target).
    ///
    /// Reading `mode` clears bits 11 and 12 (ps2tek, "IOP Timers").
    #[inline]
    pub fn read32(&mut self, index: usize, reg_offset: u32) -> u32 {
        let mask = Self::mask(index);
        match reg_offset {
            0x0 => self.count & mask,
            0x4 => {
                let val = self.mode;
                self.mode &= !(MODE_CMP_FLAG | MODE_OVF_FLAG);
                val
            }
            0x8 => self.target & mask,
            _ => 0,
        }
    }

    /// Writes register at word offset (`0x0` count, `0x4` mode, `0x8` target).
    ///
    /// - Writing `count` sets the current counter value (masked to timer width).
    /// - Writing `mode` resets `count` to 0, clears the raised IRQ flags, sets
    ///   bit 10 (`MODE_IRQ_EN`) to 1, and resets the fractional phase.
    /// - Writing `target` updates the compare value and sets bit 10 to 1 when
    ///   `LEVL` (bit 7) is 0 (ps2tek, "IOP Timers").
    #[inline]
    pub fn write32(&mut self, index: usize, reg_offset: u32, value: u32) {
        let mask = Self::mask(index);
        match reg_offset {
            0x0 => self.count = value & mask,
            0x4 => {
                self.mode = (value & MODE_WRITE_MASK) | MODE_IRQ_EN;
                self.count = 0;
                self.sub_tick = 0;
            }
            0x8 => {
                self.target = value & mask;
                if (self.mode & MODE_LEVL) == 0 {
                    self.mode |= MODE_IRQ_EN;
                }
            }
            _ => {}
        }
    }

    /// Earliest IOP cycle at which this timer can next raise an interrupt, or
    /// `u64::MAX` when no interrupt can occur.
    #[must_use]
    pub fn next_event_iop(&self, index: usize, now_iop: u64, ps1_mode: bool, pal: bool) -> u64 {
        let cmp_irq = (self.mode & MODE_CMP_IRQ) != 0;
        let ovf_irq = (self.mode & MODE_OVF_IRQ) != 0;
        if !cmp_irq && !ovf_irq {
            return u64::MAX;
        }
        let can_enable_irq = (self.mode & MODE_IRQ_EN) != 0
            || ((self.mode & MODE_REPEAT) != 0 && (self.mode & MODE_LEVL) != 0);
        if !can_enable_irq {
            return u64::MAX;
        }

        let mask = Self::mask(index);
        let limit = Self::limit(index);
        let cur = u64::from(self.count & mask);
        let target = u64::from(self.target & mask);
        let zero_return = (self.mode & MODE_ZERO_RETURN) != 0;

        let dist_cmp = if cur < target { target - cur } else { (limit - cur) + target };
        let dist_ovf = limit - cur;

        let mut ticks_needed = u64::MAX;
        if cmp_irq {
            ticks_needed = ticks_needed.min(dist_cmp);
        }
        if ovf_irq && !(zero_return && target > 0 && cur < target) {
            ticks_needed = ticks_needed.min(dist_ovf);
        }
        if ticks_needed == u64::MAX {
            return u64::MAX;
        }

        let (num, den) = self.clock_ratio(index, ps1_mode, pal);
        let sub = u64::from(self.sub_tick.min(den - 1));
        let delta_u64 = if num == 1 {
            if let Some(prod) = ticks_needed.checked_mul(u64::from(den)) {
                prod - sub
            } else {
                let need_num = u128::from(ticks_needed) * u128::from(den) - u128::from(sub);
                need_num.min(u128::from(u64::MAX)) as u64
            }
        } else if ticks_needed <= (1u64 << 32) {
            let need_num = ticks_needed * u64::from(den) - sub;
            need_num.div_ceil(u64::from(num))
        } else {
            let need_num = u128::from(ticks_needed) * u128::from(den) - u128::from(sub);
            let delta_iop = need_num.div_ceil(u128::from(num));
            delta_iop.min(u128::from(u64::MAX)) as u64
        };
        now_iop.saturating_add(delta_u64)
    }

    /// Advances the timer by `delta_iop` IOP cycles and returns whether its
    /// interrupt line was raised during this interval.
    #[inline]
    pub fn advance(&mut self, index: usize, delta_iop: u64, ps1_mode: bool, pal: bool) -> bool {
        if delta_iop == 0 {
            return false;
        }
        let (num, den) = self.clock_ratio(index, ps1_mode, pal);
        let ticks = if num == 1 && den == 1 && self.sub_tick == 0 {
            delta_iop
        } else if num == 1 && den.is_power_of_two() && delta_iop <= (u64::MAX - u64::from(den)) {
            let total = u64::from(self.sub_tick) + delta_iop;
            let shift = den.trailing_zeros();
            self.sub_tick = (total as u32) & (den - 1);
            total >> shift
        } else if delta_iop <= (1u64 << 40) {
            let total = u64::from(self.sub_tick) + delta_iop * u64::from(num);
            if den.is_power_of_two() {
                let shift = den.trailing_zeros();
                self.sub_tick = (total as u32) & (den - 1);
                total >> shift
            } else {
                let den64 = u64::from(den);
                if total < den64 {
                    self.sub_tick = total as u32;
                    return false;
                }
                if total < (den64 << 1) {
                    self.sub_tick = (total - den64) as u32;
                    1
                } else {
                    self.sub_tick = (total % den64) as u32;
                    total / den64
                }
            }
        } else {
            let total = u128::from(self.sub_tick) + u128::from(delta_iop) * u128::from(num);
            self.sub_tick = (total % u128::from(den)) as u32;
            (total / u128::from(den)) as u64
        };
        if ticks == 0 {
            return false;
        }
        self.advance_ticks(index, ticks)
    }

    /// Fires a single enabled timer IRQ event and updates `MODE_IRQ_EN`
    /// according to `MODE_REPEAT` and `MODE_LEVL`.
    #[inline]
    fn trigger_irq(&mut self, irq_raised: &mut bool) {
        if (self.mode & MODE_IRQ_EN) != 0 {
            *irq_raised = true;
        }
        if (self.mode & MODE_REPEAT) == 0 {
            self.mode &= !MODE_IRQ_EN;
        } else if (self.mode & MODE_LEVL) != 0 {
            self.mode ^= MODE_IRQ_EN;
        }
    }

    /// Advances the counter by `ticks` timer ticks in O(1) iterations,
    /// matching single-tick stepping bit-for-bit.
    #[inline]
    fn advance_ticks(&mut self, index: usize, mut remaining: u64) -> bool {
        let mask = Self::mask(index);
        let limit = Self::limit(index);
        let target = u64::from(self.target & mask);
        let cur0 = u64::from(self.count & mask);
        let next_stop = if cur0 < target { target } else { limit };
        if let Some(next_cur) = cur0.checked_add(remaining)
            && next_cur < next_stop
        {
            self.count = next_cur as u32;
            return false;
        }
        let zero_return = (self.mode & MODE_ZERO_RETURN) != 0;
        let cmp_irq = (self.mode & MODE_CMP_IRQ) != 0;
        let ovf_irq = (self.mode & MODE_OVF_IRQ) != 0;
        let mut irq_raised = false;

        while remaining > 0 {
            let cur = u64::from(self.count & mask);
            let dist_cmp = if cur < target { target - cur } else { (limit - cur) + target };
            let dist_ovf = limit - cur;
            let step = dist_cmp.min(dist_ovf);

            if remaining < step {
                self.count = ((cur + remaining) & u64::from(mask)) as u32;
                break;
            }

            remaining -= step;
            let hit_ovf = step == dist_ovf;
            let hit_cmp = step == dist_cmp;
            let next_cur = if hit_ovf { 0 } else { cur + step };

            if hit_cmp {
                self.mode |= MODE_CMP_FLAG;
                if cmp_irq {
                    self.trigger_irq(&mut irq_raised);
                }
            }
            if hit_ovf {
                self.mode |= MODE_OVF_FLAG;
                if ovf_irq {
                    self.trigger_irq(&mut irq_raised);
                }
            }
            self.count = if hit_cmp && zero_return { 0 } else { next_cur as u32 };

            // Fast-forward full identical periods from count == 0 in O(1).
            if self.count == 0 {
                let wraps_at_target = zero_return && target > 0;
                let period = if wraps_at_target { target } else { limit };
                if remaining >= period {
                    let full_periods = remaining / period;
                    remaining %= period;

                    self.mode |= MODE_CMP_FLAG;
                    if !wraps_at_target {
                        self.mode |= MODE_OVF_FLAG;
                    }

                    let events_per_period =
                        u64::from(cmp_irq) + u64::from(!wraps_at_target && ovf_irq);
                    let total_events = full_periods.saturating_mul(events_per_period);
                    if total_events > 0 {
                        if (self.mode & MODE_REPEAT) == 0 {
                            if (self.mode & MODE_IRQ_EN) != 0 {
                                irq_raised = true;
                                self.mode &= !MODE_IRQ_EN;
                            }
                        } else if (self.mode & MODE_LEVL) != 0 {
                            if (self.mode & MODE_IRQ_EN) != 0 || total_events >= 2 {
                                irq_raised = true;
                            }
                            if (total_events & 1) == 1 {
                                self.mode ^= MODE_IRQ_EN;
                            }
                        } else if (self.mode & MODE_IRQ_EN) != 0 {
                            irq_raised = true;
                        }
                    }
                }
            }
        }

        irq_raised
    }
}
