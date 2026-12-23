//! Native x86_64 and AArch64 dynamic recompiler for the PlayStation 2 I/O
//! Processor (MIPS R3000A).
//!
//! Compiles MIPS I basic blocks in 2 MiB IOP RAM directly into native x86_64 or
//! AArch64 machine code with exact MIPS I load-delay semantics, 2-level (64-byte
//! line + 4-byte word) self-modifying code and word-verified DMA invalidation,
//! inline COP0 `MFC0`/`MTC0 SR`/`RFE`, zero-exit MMIO helpers, and direct
//! block-to-block dispatch chaining.
//!
//! On other architectures or non-Unix/Windows targets, [`IopJit`] transparently
//! falls back to [`forge_r3000::Cpu::run_until`].
#![deny(unsafe_code)]

#[cfg(any(test, all(target_arch = "aarch64", any(unix, windows))))]
mod a64;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
mod jit;
#[cfg(all(target_arch = "aarch64", any(unix, windows)))]
mod jit_a64;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
mod x64;

/// Diagnostic counters collected by [`IopJit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IopJitStats {
    /// Total compiled basic blocks emitted into the code cache.
    pub blocks_compiled: u64,
    /// Total native JIT entries.
    pub entries: u64,
    /// Total single-step interpreter fallbacks executed.
    pub interp_steps: u64,
    /// Total self-modifying code traps from CPU stores.
    pub smc_hits: u64,
    /// Total 4 KiB code pages invalidated due to DMA/EE/SMC writes.
    pub page_invalidations: u64,
    /// Total full code-cache flushes due to code buffer exhaustion.
    pub flushes: u64,
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
pub use jit::IopJit;
#[cfg(all(target_arch = "aarch64", any(unix, windows)))]
pub use jit_a64::IopJit;

/// Fallback stub on unsupported targets that delegates to `Cpu::run_until`.
#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
#[derive(Debug, Default)]
pub struct IopJit {
    stats: IopJitStats,
}

#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
impl IopJit {
    /// Creates a fallback IOP JIT wrapper.
    pub fn new() -> Result<Self, String> {
        Ok(Self::default())
    }

    /// Returns diagnostic counters.
    #[must_use]
    pub const fn stats(&self) -> IopJitStats {
        self.stats
    }

    /// Invalidates any compiled blocks.
    pub fn invalidate_all(&mut self) {}
}

#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
impl ps2_iop::IopCpuRunner for IopJit {
    fn run_until<B: ps2_iop::IopJitBus>(
        &mut self,
        cpu: &mut forge_r3000::Cpu,
        bus: &mut B,
        target_cycle: u64,
    ) {
        cpu.run_until(bus, target_cycle);
    }
}
