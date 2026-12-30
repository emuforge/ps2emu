//! Bit-exact native x86_64 dynamic recompiler for the PlayStation 2 Emotion
//! Engine (R5900).
//!
//! Compiles EE basic blocks directly into host x86_64 machine code stored in
//! W^X dual-mapped executable memory provided by `forge-jit-memory`. All hot
//! integer ALU, 64-bit arithmetic, direct RAM/scratchpad loads and stores
//! (including 128-bit `LQ`/`SQ`), branches, jumps, and block-to-block chaining
//! run natively while preserving bit-identical `COP0.Count`, `COP0.Random`,
//! `COP0.Perf`, and exception semantics against the [`ps2_ee::Ee`] interpreter.
//!
//! On unsupported hosts (such as WebAssembly or non-x86_64 targets),
//! [`EeJit::new`] returns `Err(...)` so callers fall back cleanly to the
//! pure-Rust interpreter.
#![deny(unsafe_code)]

/// The loop with which our own BIOS copies a thread's frame to the thread's stack:
/// `ld $12, 0($10)`, `sd $12, 0($8)`, 8 added to both addresses, `bne $10, $11` back, `nop`.
/// The recompiler does its passes two at a time.
pub const FRAME_COPY: [u32; 6] =
    [0xDD4C_0000, 0xFD0C_0000, 0x254A_0008, 0x2508_0008, 0x154B_FFFB, 0];

/// Diagnostic counters for EE JIT profiling and testing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Total basic blocks compiled.
    pub blocks_compiled: u64,
    /// Total 4 KiB page invalidations (CPU SMC or EE DMA writes).
    pub page_invalidations: u64,
    /// Total full cache flushes (reset, savestate load, TLB change, or heap full).
    pub full_flushes: u64,
    /// Parts of the code memory that were filled anew.
    pub parts_dropped: u64,
    /// Blocks that were still in use in these parts.
    pub blocks_dropped: u64,
    /// Total interpreter fallback steps taken.
    pub interp_steps: u64,
    /// Total compiled block entries from Rust.
    pub entries: u64,
    /// Total self-modifying code hits detected by compiled stores.
    pub smc_hits: u64,
    /// Total DMA-triggered code page invalidations.
    pub dma_invalidations: u64,
    /// Exits due to cycle limit / stop_pc.
    pub exit_limit: u64,
    /// Exits due to uncompiled direct-chain target.
    pub exit_uncompiled: u64,
    /// Exits due to remaining slice cycles < block_len.
    pub exit_near_limit: u64,
    /// Exits due to slow-path instruction (MMIO/COP/unaligned/unimplemented).
    pub exit_interp_step: u64,
    /// Blocks compiled again as accesses through one base register were not all to RAM.
    pub groups_refused: u64,
    /// Times `compile_block` returned `None` (first insn uninlineable or non-RAM).
    pub compile_none: u64,
    /// Most recent PC and raw instruction word that returned `None` from `compile_block`.
    pub last_cnone_pc: u32,
    /// Raw instruction word at `last_cnone_pc` (0 if non-RAM).
    pub last_cnone_word: u32,
    /// Most recent PC that exited with `EXIT_INTERP_STEP`.
    pub last_slow_pc: u32,
    /// Raw instruction word at `last_slow_pc` (0 if non-RAM).
    pub last_slow_word: u32,
    /// Rounds of a wait that were proven to change nothing.
    pub rounds_proven: u64,
    /// Cycles of such rounds that were skipped.
    pub round_cycles: u64,
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
mod scratchpad;

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
mod bases;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
mod jit;
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
mod rounds;
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
mod rounds_tests;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
mod x64;

#[cfg(any(test, all(target_arch = "aarch64", any(unix, windows))))]
mod a64;
#[cfg(all(target_arch = "aarch64", any(unix, windows)))]
mod jit_a64;

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
mod code_parts_tests;
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
mod last_store;
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
mod random_tests;

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
pub use jit::EeJit;

#[cfg(all(target_arch = "aarch64", any(unix, windows)))]
pub use jit_a64::EeJit;

#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
mod stub {
    use ps2_ee::Ee;
    use ps2_ee::cop0::Cop0;
    use ps2_types::Cycle;
    use ps2_types::bus::EeBus;

    use crate::JitStats;

    /// Fallback stub on hosts without native x86_64/AArch64 JIT support.
    #[derive(Debug)]
    pub struct EeJit;

    impl EeJit {
        /// Always returns `Err` on unsupported targets so callers fall back to
        /// the pure-Rust interpreter.
        pub fn new() -> Result<Self, String> {
            Err("EE native JIT is only available on x86_64/AArch64 Unix/Windows hosts".into())
        }

        /// Discards compiled blocks (no-op on unsupported hosts).
        pub fn invalidate_all(&mut self) {}

        /// Enables or disables fast approximate COP1/COP2 math (no-op on unsupported hosts).
        pub fn set_fast_math(&mut self, _on: bool) {}

        /// Returns whether fast approximate COP1/COP2 math is enabled.
        #[must_use]
        pub const fn fast_math(&self) -> bool {
            false
        }

        /// Installs a frame-scoped fastmem guard (no-op on unsupported hosts).
        pub fn begin_frame_fastmem(&mut self, _arena_base: Option<*mut u8>) {}

        /// Releases any frame-scoped fastmem guard (no-op on unsupported hosts).
        pub fn end_frame_fastmem(&mut self) {}

        /// Runs `f` inside a frame FP-control scope (no-op on unsupported hosts).
        #[inline]
        pub fn with_vu_fpcr_scope<R>(_active: bool, f: impl FnOnce() -> R) -> R {
            f()
        }

        /// Invalidates any compiled blocks on 4 KiB pages marked in `dirty`.
        pub fn invalidate_dirty_pages(&mut self, _dirty: &[u64; 128]) {}

        /// Returns zeroed diagnostic statistics.
        #[must_use]
        pub const fn stats(&self) -> JitStats {
            JitStats {
                blocks_compiled: 0,
                page_invalidations: 0,
                full_flushes: 0,
                interp_steps: 0,
                entries: 0,
                smc_hits: 0,
                dma_invalidations: 0,
                exit_limit: 0,
                exit_uncompiled: 0,
                exit_near_limit: 0,
                exit_interp_step: 0,
                compile_none: 0,
                last_cnone_pc: 0,
                last_cnone_word: 0,
                last_slow_pc: 0,
                last_slow_word: 0,
                rounds_proven: 0,
                round_cycles: 0,
            }
        }

        /// Runs the EE interpreter directly on unsupported hosts.
        pub fn run_slice<B: EeBus>(
            &mut self,
            ee: &mut Ee,
            target: Cycle,
            stop_pc0: u32,
            stop_pc1: u32,
            bus: &mut B,
            next_limit_and_sync: impl FnMut(&mut Cop0, &mut B) -> Cycle,
        ) -> Cycle {
            ee.run_slice(target, stop_pc0, stop_pc1, bus, next_limit_and_sync)
        }
    }
}

#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
pub use stub::EeJit;

/// Returns `true` when this host target supports the native R5900 EE JIT.
#[must_use]
pub const fn is_supported() -> bool {
    cfg!(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))
}
