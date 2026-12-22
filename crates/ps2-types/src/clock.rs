//! Time: one time base for the whole console, and the clocks that run from it.
//!
//! The machine's time is the Emotion Engine's cycle. Every other clock is a
//! [`Domain`] with a fixed ratio to it, and a part in another domain works out
//! its own cycles from the EE's when it catches up. Nothing keeps a time of its
//! own that could drift.

/// A point in time: Emotion Engine cycles since the console was turned on.
///
/// At [`EE_HZ`] it lasts for more than 1,900 years before it wraps.
pub type Cycle = u64;

/// The Emotion Engine's clock: 294.912 MHz (ps2tek, "EE Architecture").
pub const EE_HZ: u64 = 294_912_000;

/// A clock that runs at a fixed ratio to the Emotion Engine's: `ee` of its
/// cycles take as long as `own` of this clock's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Domain {
    /// Emotion Engine cycles in one period of the ratio.
    pub ee: u64,
    /// This clock's cycles in the same time.
    pub own: u64,
}

impl Domain {
    /// The EE's bus, at half its clock: ps2tek ("DMA Controller (DMAC)") says
    /// that the DMAC moves one quadword per bus cycle at half the EE's clock,
    /// and "EE Timers" gives the bus clock as about 147 MHz.
    pub const BUS: Self = Self { ee: 2, own: 1 };

    /// The I/O processor in the PlayStation 2's own mode: 36,864,000 Hz
    /// (ps2tek, "CDVD Reads and Seeks", as `IOP_CLOCK`). With [`EE_HZ`] that
    /// is exactly 8 to 1; ps2tek gives the two clocks, and the ratio is worked
    /// out from them here.
    pub const IOP: Self = Self { ee: 8, own: 1 };

    /// The I/O processor in PlayStation mode: 33.8688 MHz (ps2tek, "BIOS
    /// PlayStation Compatibility"). With [`EE_HZ`] that is 294,912,000 to
    /// 33,868,800, which is 1280 to 147.
    pub const IOP_PS1: Self = Self { ee: 1280, own: 147 };

    /// How many of this clock's cycles have ended by the EE cycle `t`.
    #[inline(always)]
    #[must_use]
    pub const fn own_at(self, t: Cycle) -> u64 {
        if self.own == 1 {
            if self.ee == 8 {
                return t >> 3;
            }
            if self.ee == 2 {
                return t >> 1;
            }
            if self.ee.is_power_of_two() {
                return t >> self.ee.trailing_zeros();
            }
            return t / self.ee;
        }
        (t as u128 * self.own as u128 / self.ee as u128) as u64
    }

    /// The first EE cycle by which this clock has done `n` cycles.
    #[inline(always)]
    #[must_use]
    pub const fn ee_at(self, n: u64) -> Cycle {
        if self.own == 1 {
            return n.wrapping_mul(self.ee);
        }
        (n as u128 * self.ee as u128).div_ceil(self.own as u128) as Cycle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_ee_cycle_of_a_domain_cycle_is_the_first_that_counts_it() {
        for domain in [Domain::BUS, Domain::IOP, Domain::IOP_PS1] {
            for n in 0..5_000 {
                let t = domain.ee_at(n);
                assert_eq!(domain.own_at(t), n, "{domain:?} at {n}");
                if t > 0 {
                    assert!(domain.own_at(t - 1) < n, "{domain:?} before {n}");
                }
            }
        }
    }

    #[test]
    fn the_iop_clock_is_an_eighth_of_the_ee_clock() {
        assert_eq!(EE_HZ / 36_864_000, 8);
        assert_eq!(EE_HZ % 36_864_000, 0);
        assert_eq!(Domain::IOP.own_at(EE_HZ), 36_864_000);
        assert_eq!(Domain::IOP_PS1.own_at(EE_HZ), 33_868_800);
    }
}
