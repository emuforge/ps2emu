//! Native x86_64/SSE2 and AArch64/NEON dynamic recompiler for the PlayStation 2
//! Vector Units (VU0 and VU1).
//!
//! Compiles VU microprogram basic blocks directly into 128-bit SSE2 or NEON
//! vector machine code with hardware FTZ+RTZ semantics (MXCSR on x86_64, FPCR
//! on AArch64) and direct O(1) table-indexed block-to-block chaining across VU
//! branches.
//!
//! On other architectures or non-Unix/Windows targets (or when explicitly
//! disabled), [`VuJit`] transparently falls back to [`ps2_vu::Vu::catch_up`].
#![deny(unsafe_code)]

#[cfg(any(test, all(target_arch = "aarch64", any(unix, windows))))]
mod a64;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
mod jit;
#[cfg(all(target_arch = "aarch64", any(unix, windows)))]
mod jit_a64;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
mod x64;

/// Diagnostic counters collected by [`VuJit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VuJitStats {
    /// Total compiled microprogram blocks emitted into the code cache.
    pub blocks_compiled: u64,
    /// Total native JIT entries.
    pub entries: u64,
    /// Times that all compiled code was dropped, for a reset or a loaded state.
    pub flushes: u64,
    /// Times that the oldest part of the compiled code was dropped to make room.
    pub parts_dropped: u64,
    /// Cycles stepped via the exact interpreter fallback.
    pub interp_cycles: u64,
    /// Last VU `tpc` that forced an interpreter fallback (diagnostic).
    pub last_interp_tpc: u16,
    /// Upper/lower instruction words at `last_interp_tpc`.
    pub last_interp_upper: u32,
    /// Lower instruction word at `last_interp_tpc`.
    pub last_interp_lower: u32,
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
pub use jit::VuJit;
#[cfg(all(target_arch = "aarch64", any(unix, windows)))]
pub use jit_a64::VuJit;

/// Fallback stub on unsupported targets that delegates to [`ps2_vu::Vu`].
#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
#[derive(Debug, Default)]
pub struct VuJit {
    stats: VuJitStats,
}

#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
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

    /// Enables or disables fast approximate math and inline `XGKICK` (no-op in fallback mode).
    pub fn set_fast_math(&mut self, _on: bool) {}

    /// Returns whether fast approximate math is enabled (always `false` in fallback mode).
    #[must_use]
    pub const fn fast_math(&self) -> bool {
        false
    }

    /// Advances `vu` to `to` using the interpreter fallback.
    pub fn catch_up(&mut self, vu: &mut ps2_vu::Vu, to: ps2_types::Cycle) {
        use ps2_types::sched::Timed;
        vu.catch_up(to);
    }

    /// Advances VU0 up to `to`, stopping as soon as VU0 finishes running
    /// micro-mode and FDIV (`!vu.running && !vu.fdiv.busy`).
    pub fn catch_up_until_cop2_ready(&mut self, vu: &mut ps2_vu::Vu, to: ps2_types::Cycle) {
        self.catch_up_until_cop2_ready_ex(vu, to, true);
    }

    /// Conservatively reports that VU0 code may contain an `M` bit in fallback mode.
    #[inline]
    pub fn vu0_has_m_bit(&mut self, _vu: &ps2_vu::Vu) -> bool {
        true
    }

    /// `None`: only x86-64 has this short way.
    pub fn run_to_end_with_release(
        &mut self,
        _: &mut ps2_vu::Vu,
        _: u8,
        _: ps2_types::Cycle,
    ) -> Option<ps2_types::Cycle> {
        None
    }

    /// `None`: fallback implementation.
    pub fn run_to_end_with_release_at(
        &mut self,
        _: &mut ps2_vu::Vu,
        _: u8,
        _: ps2_types::Cycle,
        _: ps2_types::Cycle,
    ) -> Option<ps2_types::Cycle> {
        None
    }

    /// `None`: fallback implementation.
    pub fn run_to_end_with_release_at_from_ee(
        &mut self,
        _: &mut ps2_vu::Vu,
        _: u8,
        _: ps2_types::Cycle,
        _: ps2_types::Cycle,
    ) -> Option<ps2_types::Cycle> {
        None
    }

    /// `None`: direct EE->VU0 bridge is only implemented on x86-64.
    pub fn prepare_direct_bridge(
        &mut self,
        _vu: &mut ps2_vu::Vu,
        _deadline_ptr: *mut u64,
        _slice_cycles: ps2_types::Cycle,
        _clean: bool,
    ) -> Option<ps2_types::bus::Vu0DirectBridge> {
        None
    }

    /// No-op on fallback targets.
    pub fn flush_direct_deferred(&mut self, _vu: &mut ps2_vu::Vu) {}

    /// No-op on fallback targets.
    pub fn clear_direct_ready(&mut self) {}

    /// Same as [`Self::catch_up_until_cop2_ready_ex`].
    pub fn catch_up_until_cop2_ready_at(
        &mut self,
        vu: &mut ps2_vu::Vu,
        _min_commit_at: ps2_types::Cycle,
        to: ps2_types::Cycle,
        wait_fdiv: bool,
    ) {
        self.catch_up_until_cop2_ready_ex(vu, to, wait_fdiv);
    }

    /// Advances VU0 up to `to`, stopping as soon as VU0 finishes running
    /// micro-mode (and optionally FDIV if `wait_fdiv` is true).
    pub fn catch_up_until_cop2_ready_ex(
        &mut self,
        vu: &mut ps2_vu::Vu,
        to: ps2_types::Cycle,
        wait_fdiv: bool,
    ) {
        while vu.at < to {
            if !vu.running && (!wait_fdiv || !vu.fdiv.busy) {
                break;
            }
            if vu.is_completely_idle() {
                vu.at = to;
                break;
            }
            vu.step_one_cycle();
            self.stats.interp_cycles += 1;
        }
    }

    /// Advances VU1 to `to`, streaming `XGKICK` PATH1 quadwords in contiguous
    /// 16-byte-aligned slices directly into `on_path1_bytes`.
    pub fn catch_up_with_path1_bytes_sink(
        &mut self,
        vu: &mut ps2_vu::Vu,
        to: ps2_types::Cycle,
        mut on_path1_bytes: impl FnMut(&[u8]) -> usize,
    ) {
        let is_vu1 = vu.unit == ps2_vu::Unit::Vu1;
        while vu.at < to {
            if vu.is_completely_idle() {
                vu.at = to;
                break;
            }
            if is_vu1
                && !vu.running
                && !vu.e_delay
                && !vu.fdiv.busy
                && !vu.efu.busy
                && !vu.fmac.is_active()
            {
                if vu.xgkick.active {
                    let budget = to.saturating_sub(vu.at);
                    let spent =
                        vu.xgkick.stream_direct_bytes(&vu.data, budget, &mut on_path1_bytes);
                    vu.at += spent;
                    if vu.xgkick.active && vu.at < to {
                        vu.signals.gif_path1_ready = false;
                        vu.at = to;
                    }
                    continue;
                }
                vu.at = to;
                break;
            }
            vu.step_one_cycle();
            if is_vu1 && vu.xgkick.out_len > 0 {
                let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut on_path1_bytes);
            }
            self.stats.interp_cycles += 1;
        }
    }

    /// Advances VU1 up to `to` with direct slice PATH1 streaming, stopping at
    /// the exact cycle VIF1 can resume without fast-forwarding `vu.at` to `to`.
    pub fn catch_up_with_path1_bytes_sink_until_vif_ready(
        &mut self,
        vu: &mut ps2_vu::Vu,
        to: ps2_types::Cycle,
        wait_path1: bool,
        mut on_path1_bytes: impl FnMut(&[u8]) -> usize,
    ) {
        let is_vu1 = vu.unit == ps2_vu::Unit::Vu1;
        while vu.at < to {
            if !vu.running && (!wait_path1 || (!vu.xgkick.active && vu.xgkick.out_len == 0)) {
                break;
            }
            if vu.is_completely_idle() {
                break;
            }
            if is_vu1
                && !vu.running
                && !vu.e_delay
                && !vu.fdiv.busy
                && !vu.efu.busy
                && !vu.fmac.is_active()
            {
                if vu.xgkick.active {
                    let budget = to.saturating_sub(vu.at);
                    let spent =
                        vu.xgkick.stream_direct_bytes(&vu.data, budget, &mut on_path1_bytes);
                    vu.at += spent;
                    if vu.xgkick.active && vu.at < to {
                        vu.signals.gif_path1_ready = false;
                        vu.at = to;
                    }
                    continue;
                }
                break;
            }
            vu.step_one_cycle();
            if is_vu1 && vu.xgkick.out_len > 0 {
                let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut on_path1_bytes);
            }
            self.stats.interp_cycles += 1;
        }
    }

    /// Advances VU1 to `to`, streaming `XGKICK` PATH1 quadwords into `on_path1_qw`.
    pub fn catch_up_with_path1_sink(
        &mut self,
        vu: &mut ps2_vu::Vu,
        to: ps2_types::Cycle,
        mut on_path1_qw: impl FnMut([u32; 4]) -> bool,
    ) {
        self.catch_up_with_path1_bytes_sink(vu, to, |bytes: &[u8]| {
            let mut n = 0usize;
            for chunk in bytes.as_chunks::<16>().0 {
                let qw = [
                    u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                    u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                    u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                ];
                if !on_path1_qw(qw) {
                    break;
                }
                n += 1;
            }
            n
        });
    }

    /// Fallback PATH1 streaming catch-up until VIF ready.
    pub fn catch_up_with_path1_sink_until_vif_ready(
        &mut self,
        vu: &mut ps2_vu::Vu,
        to: ps2_types::Cycle,
        wait_path1: bool,
        mut on_path1_qw: impl FnMut([u32; 4]) -> bool,
    ) {
        self.catch_up_with_path1_bytes_sink_until_vif_ready(
            vu,
            to,
            wait_path1,
            |bytes: &[u8]| {
                let mut n = 0usize;
                for chunk in bytes.as_chunks::<16>().0 {
                    let qw = [
                        u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                        u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                        u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                        u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                    ];
                    if !on_path1_qw(qw) {
                        break;
                    }
                    n += 1;
                }
                n
            },
        );
    }
}
