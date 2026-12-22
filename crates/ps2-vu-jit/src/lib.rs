//! Native x86_64/SSE2 dynamic recompiler for the PlayStation 2 Vector Units
//! (VU0 and VU1).
//!
//! Compiles VU microprogram basic blocks directly into 128-bit SSE2 vector
//! machine code with hardware FTZ+DAZ+RTZ MXCSR semantics and direct O(1)
//! table-indexed block-to-block chaining across VU branches.
//!
//! On non-x86_64 hosts (or when explicitly disabled), [`VuJit`] transparently
//! falls back to [`ps2_vu::Vu::catch_up`].
#![deny(unsafe_code)]

#[cfg(all(target_arch = "x86_64", unix))]
mod jit;
#[cfg(all(target_arch = "x86_64", unix))]
mod x64;

/// Diagnostic counters collected by [`VuJit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VuJitStats {
    /// Total compiled microprogram blocks emitted into the code cache.
    pub blocks_compiled: u64,
    /// Total native JIT entries.
    pub entries: u64,
    /// Total full code-cache invalidations due to VU code memory writes or loads.
    pub flushes: u64,
    /// Cycles stepped via the exact interpreter fallback.
    pub interp_cycles: u64,
    /// Last VU `tpc` that forced an interpreter fallback (diagnostic).
    pub last_interp_tpc: u16,
    /// Upper/lower instruction words at `last_interp_tpc`.
    pub last_interp_upper: u32,
    /// Lower instruction word at `last_interp_tpc`.
    pub last_interp_lower: u32,
}

#[cfg(all(target_arch = "x86_64", unix))]
pub use jit::VuJit;

/// Fallback stub on non-x86_64/non-Unix targets that delegates to `Vu::catch_up`.
#[cfg(not(all(target_arch = "x86_64", unix)))]
#[derive(Debug, Default)]
pub struct VuJit {
    stats: VuJitStats,
}

#[cfg(not(all(target_arch = "x86_64", unix)))]
impl VuJit {
    /// Creates a fallback VU JIT wrapper for the given unit.
    pub fn new(_unit: ps2_vu::Unit) -> Result<Self, String> {
        Ok(Self::default())
    }

    /// Returns diagnostic counters.
    #[must_use]
    pub const fn stats(&self) -> VuJitStats {
        self.stats
    }

    /// Invalidates any compiled microprogram blocks.
    pub fn invalidate_all(&mut self) {}

    /// Advances `vu` to `to` using the interpreter fallback.
    pub fn catch_up(&mut self, vu: &mut ps2_vu::Vu, to: ps2_types::Cycle) {
        use ps2_types::sched::Timed;
        vu.catch_up(to);
    }

    /// Fallback PATH1 streaming catch-up until VIF ready.
    pub fn catch_up_with_path1_sink_until_vif_ready(
        &mut self,
        vu: &mut ps2_vu::Vu,
        to: ps2_types::Cycle,
        wait_path1: bool,
        _on_path1_qw: impl FnMut([u32; 4]) -> bool,
    ) {
        vu.catch_up_until_vif_ready(to, wait_path1);
    }
}
