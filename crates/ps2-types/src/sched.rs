//! The parts that can be left alone, and when they have to catch up.
//!
//! Every part that runs on its own is [`Timed`]. It says when it could next be
//! seen by another part ([`Timed::next_event`]), which may be too early but
//! never too late, and runs over many cycles in one call
//! ([`Timed::catch_up`]). The core keeps the earliest of these times in one
//! [`Deadline`], and the Emotion Engine's loop compares its time with that
//! one number only. Nobody asks a part for its state before its next event,
//! unless it reads or writes the part ([`crate::bus::Device`]), and then the
//! part catches up first.
//!
//! Lazy and step by step have to give the same state: [`lazy_matches_stepped`]
//! is the test each part runs.

use crate::Cycle;

/// A time that never comes: a part that has nothing to do until somebody
/// writes to it.
pub const NEVER: Cycle = Cycle::MAX;

/// A part that can be left alone and caught up.
pub trait Timed {
    /// The earliest cycle at which the part could change anything another part
    /// can see, or raise an interrupt. It may be earlier than that, never later.
    fn next_event(&self) -> Cycle;
    /// Runs the part until `to`: every cycle before `to` is done, and `to`
    /// itself is not. A `to` that is not later than where the part is does
    /// nothing.
    fn catch_up(&mut self, to: Cycle);
}

/// The one time the Emotion Engine's loop compares with: the earliest next
/// event of all parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deadline(Cycle);

impl Default for Deadline {
    fn default() -> Self {
        Self(NEVER)
    }
}

impl Deadline {
    /// The time.
    #[must_use]
    pub const fn at(self) -> Cycle {
        self.0
    }

    /// Mutable access to the deadline cycle (used by direct JIT bridges to clamp
    /// the deadline inline without crossing back into Rust).
    #[inline]
    pub fn at_mut(&mut self) -> &mut Cycle {
        &mut self.0
    }

    /// Makes it `t` if that is earlier, as when a write gives a part an
    /// earlier next event.
    pub const fn earlier(&mut self, t: Cycle) {
        if t < self.0 {
            self.0 = t;
        }
    }

    /// Starts again from no event, before the next events are gathered.
    pub const fn clear(&mut self) {
        self.0 = NEVER;
    }

    /// Whether the EE has reached it.
    #[must_use]
    pub const fn reached(self, now: Cycle) -> bool {
        now >= self.0
    }
}

/// Whether running `part` lazily from `from` to `to` gives the same state as
/// running it one cycle at a time. Lazily is in one call when nothing happens
/// on the way, and from each next event to the next otherwise, as the core runs
/// it.
#[must_use]
pub fn lazy_matches_stepped<T: Timed + Clone + PartialEq>(
    part: &T,
    from: Cycle,
    to: Cycle,
) -> bool {
    let mut lazy = part.clone();
    let mut now = from;
    while now < to {
        let next = lazy.next_event().clamp(now + 1, to);
        lazy.catch_up(next);
        now = next;
    }
    let mut stepped = part.clone();
    for t in from + 1..=to {
        stepped.catch_up(t);
    }
    lazy == stepped
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A counter that overflows every 1000 cycles.
    #[derive(Clone, PartialEq, Debug)]
    struct Counter {
        at: Cycle,
        count: u32,
        overflows: u32,
    }

    impl Timed for Counter {
        fn next_event(&self) -> Cycle {
            self.at + u64::from(1000 - self.count)
        }
        fn catch_up(&mut self, to: Cycle) {
            while self.at < to {
                let step = (to - self.at).min(u64::from(1000 - self.count));
                self.count += step as u32;
                self.at += step;
                if self.count == 1000 {
                    self.count = 0;
                    self.overflows += 1;
                }
            }
        }
    }

    #[test]
    fn a_counter_caught_up_lazily_matches_one_run_step_by_step() {
        let counter = Counter { at: 0, count: 0, overflows: 0 };
        assert!(lazy_matches_stepped(&counter, 0, 10_500));
    }

    #[test]
    fn a_deadline_only_moves_earlier_until_it_is_cleared() {
        let mut d = Deadline::default();
        d.earlier(50);
        d.earlier(80);
        assert_eq!(d.at(), 50);
        assert!(!d.reached(49));
        assert!(d.reached(50));
        d.clear();
        assert_eq!(d.at(), NEVER);
    }
}
