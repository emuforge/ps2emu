//! What the PlayStation 2's parts share where they meet.
//!
//! Each part of the console is a crate of its own, and meets the others only
//! through what is here: one time base and the clocks that run from it
//! ([`clock`]), the parts that can be left alone and caught up ([`sched`]), the
//! Emotion Engine's physical memory map ([`map`]), a device on a bus ([`bus`]),
//! DMA channels and the handshake with what is at their other end ([`dma`]),
//! interrupt lines ([`irq`]) and the GIF's paths to the GS ([`gif`]).
//!
//! `docs/architecture.md` says how the parts run and talk with these types, and
//! each value's comment says which document it is from. "ps2tek" is the
//! document at the commit that `docs/hw/README.md` names, used under the caveat
//! in `ATTRIBUTION.md`.
#![forbid(unsafe_code)]

pub mod bus;
pub mod clock;
pub mod cop2;
pub mod dma;
pub mod gif;
pub mod irq;
pub mod map;
pub mod sched;

pub use clock::Cycle;
