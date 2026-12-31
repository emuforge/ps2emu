//! Native AArch64 dynamic recompiler for the PlayStation 2 I/O Processor
//! (MIPS R3000A).
//!
//! All `unsafe` code in the AArch64 backend is isolated in this module:
//! - Entering compiled AArch64 machine code stored in `forge_jit_memory::CodeMemory`.
//! - Passing raw pointers to `Cpu::regs`, `Cpu::cop0`, 2 MiB IOP RAM, and the
//!   dispatch table that remain valid for the synchronous duration of one
//!   [`IopJit::run_until`] call.
//!
//! Follows AAPCS64 across Linux, Android, macOS (Apple Silicon `MAP_JIT`), and
//! Windows AArch64 (never touching platform register `X18`).
#![allow(unsafe_code)]

use core::mem::offset_of;

use forge_jit_memory::CodeMemory;
use forge_r3000::cop0::{SR_ISC, SR_KUC};
use forge_r3000::{Cop0, Cpu, virt_to_phys};
use ps2_iop::{IopCpuRunner, IopJitBus, RAM_LEN, SCRATCHPAD_BASE, SCRATCHPAD_LEN};

use crate::IopJitStats;
use crate::a64::{Asm, Cond, Label, Reg};

/// Executable code cache capacity (8 MiB virtual; OS demand-pages touched pages).
const CODE_CACHE_BYTES: usize = 8 * 1024 * 1024;

/// Maximum MIPS I instructions compiled into a single basic block.
const MAX_BLOCK_INSNS: usize = 64;

/// Number of entries in the direct-mapped PC dispatch table (`512K` entries = 8 MiB
/// virtual, demand-paged; covers all 2 MiB of IOP RAM with zero hash collisions).
const DISPATCH_LEN: usize = 1 << 19;
const DISPATCH_MASK: u32 = (DISPATCH_LEN as u32) - 1;

/// Number of 4 KiB pages in 2 MiB IOP Main RAM (`512` pages = `8` x `u64`).
const RAM_PAGES: usize = RAM_LEN / 4096;
const CODE_BITMAP_WORDS: usize = RAM_PAGES / 64;
/// Number of 4-byte instruction words in 2 MiB IOP Main RAM (`524_288` words).
const RAM_WORDS: usize = RAM_LEN / 4;
/// Number of `u64` entries in the Level-2 4-byte word SMC bitmap (`8_192` = 64 KiB).
const WORD_BITMAP_WORDS: usize = RAM_WORDS / 64;
/// Number of 4-byte words per 4 KiB page (`1024` words = `16` x `u64` bitmap words).
const WORDS_PER_PAGE: usize = 1024;
/// Writable bits mask for R3000A COP0 `SR` (`cop0r12`).
const SR_WRITE_MASK: u32 = 0xF27F_FF3F;

/// Exit reasons written to [`IopJitContext::exit_reason`] before returning to Rust.
const EXIT_LIMIT: u32 = 0;
const EXIT_UNCOMPILED: u32 = 1;
const EXIT_INTERP_STEP: u32 = 2;
const EXIT_SMC: u32 = 3;

// Pinned AAPCS64 callee-saved register assignments (never touches X18):
//   X19 = ctx (*mut IopJitContext)
//   X20 = regs_ptr (*mut u32)
//   X21 = ram_ptr (*mut u8)
//   X22 = cycles (u64)
//   X23 = limit (u64)
//   X24 = dispatch_ptr (*const DispatchEntry)
//   X25 = exit_trampoline (*const u8)
//   X26 = cop0_ptr (*mut Cop0)
//   X27 = code_line_bitmap_ptr (*const u64)
//   X28 = code_word_bitmap_ptr (*const u64)
const R_CTX: Reg = Reg::X19;
const R_REGS: Reg = Reg::X20;
const R_RAM: Reg = Reg::X21;
const R_CYCLES: Reg = Reg::X22;
const R_LIMIT: Reg = Reg::X23;
const R_DISPATCH: Reg = Reg::X24;
const R_EXIT: Reg = Reg::X25;
const R_COP0: Reg = Reg::X26;
const R_LINE_BM: Reg = Reg::X27;
const R_WORD_BM: Reg = Reg::X28;

/// Tagged direct-mapped block dispatch entry (`16` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchEntry {
    /// Virtual PC tag (`u32::MAX` = empty slot).
    pc: u32,
    /// Physical 4 KiB page index (`0..512`, or `0xFFFF` if empty/non-inlineable).
    page: u32,
    /// Executable host code pointer.
    code: *const u8,
}

impl Default for DispatchEntry {
    fn default() -> Self {
        Self { pc: u32::MAX, page: 0xFFFF, code: core::ptr::null() }
    }
}

/// Shared execution state pinned in `X19` while running compiled AArch64 code.
#[repr(C)]
struct IopJitContext {
    regs_ptr: *mut u32,
    ram_ptr: *mut u8,
    scratchpad_ptr: *mut u8,
    dispatch_ptr: *const DispatchEntry,
    exit_trampoline: *const u8,
    bus_ptr: *mut (),
    cop0_ptr: *mut Cop0,
    read_helper: *const u8,
    write_helper: *const u8,
    div_helper: *const u8,
    code_line_bitmap_ptr: *const u64,
    code_word_bitmap_ptr: *const u64,
    code_word_snapshot_ptr: *const u32,
    cycles: u64,
    limit: u64,
    target_cycle: u64,
    mult_div_ready_cycle: u64,
    pc: u32,
    next_pc: u32,
    hi: u32,
    lo: u32,
    br_target: u32,
    load_delay_val: u32,
    exit_reason: u32,
    smc_phys: u32,
    tmp_val: u32,
    in_delay_slot: u8,
    branch_taken: u8,
    load_delay_reg: u8,
    _pad: u8,
    poll_phys: [u32; 4],
    poll_pc: [u32; 4],
    poll_val: [u32; 4],
    poll_len: u32,
    poll_streak: u32,
    poll_last_cycle: u64,
    code_page_bitmap: [u64; CODE_BITMAP_WORDS],
    dma_dirty_pages: [u64; CODE_BITMAP_WORDS],
}

const OFF_REGS_PTR: i32 = offset_of!(IopJitContext, regs_ptr) as i32;
const OFF_RAM_PTR: i32 = offset_of!(IopJitContext, ram_ptr) as i32;
const OFF_SCRATCHPAD_PTR: i32 = offset_of!(IopJitContext, scratchpad_ptr) as i32;
const OFF_DISPATCH_PTR: i32 = offset_of!(IopJitContext, dispatch_ptr) as i32;
const OFF_EXIT_TRAMPOLINE: i32 = offset_of!(IopJitContext, exit_trampoline) as i32;
const OFF_COP0_PTR: i32 = offset_of!(IopJitContext, cop0_ptr) as i32;
const OFF_READ_HELPER: i32 = offset_of!(IopJitContext, read_helper) as i32;
const OFF_WRITE_HELPER: i32 = offset_of!(IopJitContext, write_helper) as i32;
const OFF_DIV_HELPER: i32 = offset_of!(IopJitContext, div_helper) as i32;
const OFF_CODE_LINE_BITMAP_PTR: i32 = offset_of!(IopJitContext, code_line_bitmap_ptr) as i32;
const OFF_CODE_WORD_BITMAP_PTR: i32 = offset_of!(IopJitContext, code_word_bitmap_ptr) as i32;
const OFF_CYCLES: i32 = offset_of!(IopJitContext, cycles) as i32;
const OFF_LIMIT: i32 = offset_of!(IopJitContext, limit) as i32;
const OFF_MULT_READY: i32 = offset_of!(IopJitContext, mult_div_ready_cycle) as i32;
const OFF_PC: i32 = offset_of!(IopJitContext, pc) as i32;
const OFF_NEXT_PC: i32 = offset_of!(IopJitContext, next_pc) as i32;
const OFF_HI: i32 = offset_of!(IopJitContext, hi) as i32;
const OFF_LO: i32 = offset_of!(IopJitContext, lo) as i32;
const OFF_BR_TARGET: i32 = offset_of!(IopJitContext, br_target) as i32;
const OFF_LOAD_DELAY_VAL: i32 = offset_of!(IopJitContext, load_delay_val) as i32;
const OFF_EXIT_REASON: i32 = offset_of!(IopJitContext, exit_reason) as i32;
const OFF_SMC_PHYS: i32 = offset_of!(IopJitContext, smc_phys) as i32;
const OFF_TMP_VAL: i32 = offset_of!(IopJitContext, tmp_val) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(IopJitContext, in_delay_slot) as i32;
const OFF_BRANCH_TAKEN: i32 = offset_of!(IopJitContext, branch_taken) as i32;
const OFF_LOAD_DELAY_REG: i32 = offset_of!(IopJitContext, load_delay_reg) as i32;

const OFF_COP0_BPC: i32 = offset_of!(Cop0, bpc) as i32;
const OFF_COP0_BDA: i32 = offset_of!(Cop0, bda) as i32;
const OFF_COP0_TAR: i32 = offset_of!(Cop0, tar) as i32;
const OFF_COP0_DCIC: i32 = offset_of!(Cop0, dcic) as i32;
const OFF_COP0_BADVADDR: i32 = offset_of!(Cop0, bad_vaddr) as i32;
const OFF_COP0_BDAM: i32 = offset_of!(Cop0, bdam) as i32;
const OFF_COP0_BPCM: i32 = offset_of!(Cop0, bpcm) as i32;
const OFF_COP0_SR: i32 = offset_of!(Cop0, sr) as i32;
const OFF_COP0_CAUSE: i32 = offset_of!(Cop0, cause) as i32;
const OFF_COP0_EPC: i32 = offset_of!(Cop0, epc) as i32;
const OFF_COP0_PRID: i32 = offset_of!(Cop0, prid) as i32;

/// Entry trampoline signature: `fn(ctx: *mut IopJitContext, block_ptr: *const u8)`.
type EnterFn = unsafe extern "C" fn(*mut IopJitContext, *const u8);

/// Cold stub for faulting/non-inlineable/early-exit paths inside a compiled block.
struct ColdStub {
    label: Label,
    pc: u32,
    next_pc: u32,
    cycles_delta: i32,
    in_delay_slot: bool,
    use_br_target: bool,
    load_delay_reg: u8,
    exit_reason: u32,
}

/// Cold stub for out-of-RAM / KSEG1 / MMIO loads and stores.
struct IoStub {
    label: Label,
    resume: Label,
    insn_pc: u32,
    cycles_before: i32,
    cycles_delta: i32,
    in_delay_slot: bool,
    is_write: bool,
    kind: u32,
    /// Pending load before this instruction (committed after this insn completes).
    prev_load_reg: u8,
    /// Destination GPR for loads (`0` for stores or `r0` loads).
    load_dst_reg: u8,
    /// Next PC when exiting after this instruction completes (for IRQ/SMC).
    after_pc: u32,
}

/// Cold stub for direct RAM stores that hit a 64-byte line containing compiled code.
struct SmcStub {
    label: Label,
    resume: Label,
    after_pc: u32,
    cycles_delta: i32,
    in_delay_slot: bool,
    prev_load_reg: u8,
}

/// Cold stub for completed `MTC0 SR` / `RFE` instructions whose new status requires
/// exiting JIT (`KUc` user mode, `IsC` cache isolation, or an immediately ready IRQ).
struct Cop0ExitStub {
    label: Label,
    after_pc: u32,
    cycles_delta: i32,
    in_delay_slot: bool,
}

/// Exact 4-byte word span (`[start_off, end_off)` in `0..=1024`) of one compiled slot on a page.
#[derive(Clone, Copy, Debug)]
struct BlockSpan {
    slot: u32,
    start_off: u16,
    end_off: u16,
}

/// Native AArch64 dynamic recompiler for the PlayStation 2 IOP (MIPS R3000A).
pub struct IopJit {
    code: CodeMemory,
    enter_fn: EnterFn,
    exit_trampoline: *const u8,
    exit_interp_trampoline: *const u8,
    dispatch: Vec<DispatchEntry>,
    /// Per-4-KiB-page list of compiled dispatch slots and their exact 4-byte word spans.
    page_slots: Vec<Vec<BlockSpan>>,
    /// 4 KiB page summary bitmap (for O(1) DMA dirty-page intersection).
    code_page_bitmap: [u64; CODE_BITMAP_WORDS],
    /// Level-1 64-byte line bitmap (`code_line_bitmap[page]` has 64 bits for the 64 lines of `page`).
    code_line_bitmap: Box<[u64; RAM_PAGES]>,
    /// Level-2 4-byte word bitmap (`WORD_BITMAP_WORDS` = 64 KiB across 2 MiB IOP RAM).
    code_word_bitmap: Vec<u64>,
    /// Snapshot of compiled instruction words for every bit set in `code_word_bitmap`.
    code_word_snapshot: Vec<u32>,
    asm: Asm,
    stats: IopJitStats,
}

// SAFETY: `IopJit` exclusively owns its `CodeMemory` mapping and dispatch table
// and does not share raw pointers across threads.
unsafe impl Send for IopJit {}

impl core::fmt::Debug for IopJit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IopJit").field("stats", &self.stats).finish()
    }
}

impl IopJit {
    /// Allocates the executable code cache and emits the entry/exit trampolines.
    pub fn new() -> Result<Self, String> {
        let mut code = CodeMemory::new(CODE_CACHE_BYTES)
            .map_err(|e| format!("ps2-iop-jit CodeMemory::new failed: {e}"))?;
        let mut asm = Asm::new();
        let (enter_fn, exit_trampoline, exit_interp_trampoline) =
            emit_trampolines(&mut code, &mut asm)?;
        Ok(Self {
            code,
            enter_fn,
            exit_trampoline,
            exit_interp_trampoline,
            dispatch: vec![DispatchEntry::default(); DISPATCH_LEN],
            page_slots: vec![Vec::new(); RAM_PAGES],
            code_page_bitmap: [0; CODE_BITMAP_WORDS],
            code_line_bitmap: Box::new([0; RAM_PAGES]),
            code_word_bitmap: vec![0; WORD_BITMAP_WORDS],
            code_word_snapshot: vec![0; RAM_WORDS],
            asm,
            stats: IopJitStats::default(),
        })
    }

    /// Returns diagnostic counters.
    #[must_use]
    pub const fn stats(&self) -> IopJitStats {
        self.stats
    }

    /// Invalidates all compiled blocks and resets the code cache.
    pub fn invalidate_all(&mut self) {
        self.dispatch.fill(DispatchEntry::default());
        for slots in &mut self.page_slots {
            slots.clear();
        }
        self.code_page_bitmap = [0; CODE_BITMAP_WORDS];
        self.code_line_bitmap.fill(0);
        self.code_word_bitmap.fill(0);
        self.code.reset();
        if let Ok((enter_fn, exit_trampoline, exit_interp_trampoline)) =
            emit_trampolines(&mut self.code, &mut self.asm)
        {
            self.enter_fn = enter_fn;
            self.exit_trampoline = exit_trampoline;
            self.exit_interp_trampoline = exit_interp_trampoline;
        }
        self.stats.flushes += 1;
    }

    /// Registers a compiled (or cached-interp) dispatch slot and updates the 2-level
    /// SMC bitmaps and instruction-word snapshot for `[start_off, end_off)` on `page`.
    #[allow(clippy::too_many_arguments)]
    fn register_block_span(
        &mut self,
        ram: &[u8],
        page: usize,
        slot_idx: usize,
        start_pc: u32,
        start_off: u16,
        end_off: u16,
        code_ptr: *const u8,
    ) {
        let mut replaced = false;
        if self.dispatch[slot_idx].page == page as u32 {
            let slot_u32 = slot_idx as u32;
            self.page_slots[page].retain(|s| s.slot != slot_u32);
            replaced = true;
        }
        self.dispatch[slot_idx] = DispatchEntry { pc: start_pc, page: page as u32, code: code_ptr };
        self.page_slots[page].push(BlockSpan { slot: slot_idx as u32, start_off, end_off });

        let page_word_base = page * WORDS_PER_PAGE;
        for off in usize::from(start_off)..usize::from(end_off) {
            let w = page_word_base + off;
            self.code_word_snapshot[w] = read_ram_u32(ram, (w as u32) << 2);
            self.code_word_bitmap[w >> 6] |= 1u64 << (w & 63);
        }
        let start_line = usize::from(start_off) >> 4;
        let end_line = usize::from(end_off - 1) >> 4;
        let line_count = end_line - start_line + 1;
        let line_mask =
            if line_count == 64 { u64::MAX } else { ((1u64 << line_count) - 1) << start_line };
        self.code_line_bitmap[page] |= line_mask;
        self.code_page_bitmap[page >> 6] |= 1u64 << (page & 63);
        if replaced {
            self.rebuild_page_bitmaps(page);
        }
    }

    /// Rebuilds the L2 word bitmap, L1 64-byte line bitmap, and page summary bit for `page`
    /// from its surviving compiled [`BlockSpan`] entries so no stale SMC bits remain.
    fn rebuild_page_bitmaps(&mut self, page: usize) {
        let wb_base = page * 16;
        self.code_word_bitmap[wb_base..wb_base + 16].fill(0);
        let mut line_mask = 0u64;
        for span in &self.page_slots[page] {
            let mut w = usize::from(span.start_off);
            let end = usize::from(span.end_off);
            while w < end {
                let chunk = w >> 6;
                let bit = w & 63;
                let count = (64 - bit).min(end - w);
                let bits = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << bit };
                self.code_word_bitmap[wb_base + chunk] |= bits;
                w += count;
            }
            let start_line = usize::from(span.start_off) >> 4;
            let end_line = usize::from(span.end_off - 1) >> 4;
            let line_count = end_line - start_line + 1;
            let lines =
                if line_count == 64 { u64::MAX } else { ((1u64 << line_count) - 1) << start_line };
            line_mask |= lines;
        }
        self.code_line_bitmap[page] = line_mask;
        if line_mask == 0 {
            self.code_page_bitmap[page >> 6] &= !(1u64 << (page & 63));
        } else {
            self.code_page_bitmap[page >> 6] |= 1u64 << (page & 63);
        }
    }

    /// Invalidates compiled blocks on dirty 4 KiB pages whose actual compiled
    /// instruction words changed in `ram` (ignoring DMA/EE data writes that merely
    /// share a 4 KiB page or 64-byte cache line with IOP code).
    fn invalidate_dirty_pages(
        &mut self,
        dirty_pages: [u64; CODE_BITMAP_WORDS],
        ram: &[u8],
    ) -> bool {
        let mut invalidated_any = false;
        for (word_idx, &dirty_word) in dirty_pages.iter().enumerate() {
            let mut overlap = dirty_word & self.code_page_bitmap[word_idx];
            while overlap != 0 {
                let bit = overlap.trailing_zeros() as usize;
                overlap &= overlap - 1;
                let page = (word_idx << 6) | bit;
                if self.invalidate_changed_words_in_page(page, ram) {
                    invalidated_any = true;
                }
            }
        }
        invalidated_any
    }

    /// Verifies compiled instruction words on `page` against `ram` and invalidates
    /// only blocks whose span covers a modified word.
    fn invalidate_changed_words_in_page(&mut self, page: usize, ram: &[u8]) -> bool {
        let wb_base = page * 16;
        let page_word_base = page * WORDS_PER_PAGE;
        let mut changed_mask = [0u64; 16];
        let mut any_changed = false;

        for (chunk, changed_chunk) in changed_mask.iter_mut().enumerate() {
            let mut bits = self.code_word_bitmap[wb_base + chunk];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let off = (chunk << 6) | b;
                let w = page_word_base + off;
                if read_ram_u32(ram, (w as u32) << 2) != self.code_word_snapshot[w] {
                    *changed_chunk |= 1u64 << b;
                    any_changed = true;
                }
            }
        }

        if !any_changed {
            return false;
        }

        let mut removed = false;
        self.page_slots[page].retain(|span| {
            let mut hit = false;
            let mut w = usize::from(span.start_off);
            let end = usize::from(span.end_off);
            while w < end {
                let chunk = w >> 6;
                let bit = w & 63;
                let count = (64 - bit).min(end - w);
                let bits = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << bit };
                if (changed_mask[chunk] & bits) != 0 {
                    hit = true;
                    break;
                }
                w += count;
            }
            if hit {
                let idx = span.slot as usize;
                if self.dispatch[idx].page == page as u32 {
                    self.dispatch[idx] = DispatchEntry::default();
                }
                removed = true;
                false
            } else {
                true
            }
        });

        if removed {
            self.rebuild_page_bitmaps(page);
            self.stats.page_invalidations += 1;
        }
        removed
    }

    /// Invalidates all dispatch entries whose compiled instruction span overlaps
    /// the 4-byte word at physical address `phys`.
    fn invalidate_word(&mut self, phys: u32) -> bool {
        let word = ((phys as usize) & (RAM_LEN - 1)) >> 2;
        let w_idx = word >> 6;
        let w_bit = 1u64 << (word & 63);
        if (self.code_word_bitmap[w_idx] & w_bit) == 0 {
            return false;
        }
        let page = word >> 10;
        let off = (word & (WORDS_PER_PAGE - 1)) as u16;
        let mut removed = false;
        self.page_slots[page].retain(|span| {
            if off >= span.start_off && off < span.end_off {
                let idx = span.slot as usize;
                if self.dispatch[idx].page == page as u32 {
                    self.dispatch[idx] = DispatchEntry::default();
                }
                removed = true;
                false
            } else {
                true
            }
        });
        if removed {
            self.rebuild_page_bitmaps(page);
            self.stats.page_invalidations += 1;
        }
        removed
    }

    /// Compiles (or looks up) the basic block starting at `start_pc`.
    fn get_or_compile(&mut self, ram: &[u8], start_pc: u32) -> *const u8 {
        let slot_idx = ((start_pc >> 2) & DISPATCH_MASK) as usize;
        let entry = self.dispatch[slot_idx];
        if entry.pc == start_pc && !entry.code.is_null() {
            return entry.code;
        }

        let Some((phys_pc, insn_cost)) = translate_fetch_ram(start_pc) else {
            return self.exit_interp_trampoline;
        };

        // Leave generous headroom so code compilation never overflows the mapping.
        if self.code.used() + 65_536 > self.code.capacity() {
            self.invalidate_all();
        }

        let page = (phys_pc as usize) >> 12;
        let page_end = (phys_pc & !0xFFF) + 4096;
        let start_off = (((phys_pc as usize) & 0xFFF) >> 2) as u16;

        let first_word = read_ram_u32(ram, phys_pc);
        if !can_inline_non_branch(first_word) && !is_branch_or_jump(first_word) {
            self.register_block_span(
                ram,
                page,
                slot_idx,
                start_pc,
                start_off,
                start_off + 1,
                self.exit_interp_trampoline,
            );
            return self.exit_interp_trampoline;
        }

        self.asm.clear();
        let lbl_loop_top = self.asm.new_label();
        self.asm.bind(lbl_loop_top);

        let mut cold_stubs: Vec<ColdStub> = Vec::new();
        let mut cop0_exit_stubs: Vec<Cop0ExitStub> = Vec::new();
        let mut io_stubs: Vec<IoStub> = Vec::new();
        let mut smc_stubs: Vec<SmcStub> = Vec::new();

        let mut cur_pc = start_pc;
        let mut cur_phys = phys_pc;
        let mut pending_cycles: i32 = 0;
        let mut pending_load: Option<u8> = None;
        let mut terminated = false;
        let mut insn_count = 0usize;

        while insn_count < MAX_BLOCK_INSNS && cur_phys < page_end {
            let word = read_ram_u32(ram, cur_phys);

            if is_branch_or_jump(word) {
                // Ensure the delay slot lies on the same 4 KiB page.
                let ds_phys = cur_phys + 4;
                if ds_phys >= page_end {
                    if insn_count == 0 {
                        self.register_block_span(
                            ram,
                            page,
                            slot_idx,
                            start_pc,
                            start_off,
                            start_off + 1,
                            self.exit_interp_trampoline,
                        );
                        return self.exit_interp_trampoline;
                    }
                    // Stop cleanly before the page-straddling branch.
                    if pending_cycles != 0 {
                        self.asm.add_signed_i64(R_CYCLES, R_CYCLES, pending_cycles, Reg::X9);
                    }
                    store_ctx_u8(&mut self.asm, OFF_LOAD_DELAY_REG, pending_load.unwrap_or(0));
                    store_ctx_u32(&mut self.asm, OFF_PC, cur_pc);
                    store_ctx_u32(&mut self.asm, OFF_NEXT_PC, cur_pc.wrapping_add(4));
                    store_ctx_u8(&mut self.asm, OFF_IN_DELAY_SLOT, 0);
                    store_ctx_u8(&mut self.asm, OFF_BRANCH_TAKEN, 0);
                    store_ctx_u32(&mut self.asm, OFF_EXIT_REASON, EXIT_INTERP_STEP);
                    self.asm.br(R_EXIT);
                    terminated = true;
                    break;
                }
                let ds_word = read_ram_u32(ram, ds_phys);
                let ds_pc = cur_pc.wrapping_add(4);
                emit_branch_and_delay(
                    &mut self.asm,
                    word,
                    cur_pc,
                    ds_word,
                    ds_pc,
                    start_pc,
                    insn_cost,
                    pending_cycles,
                    pending_load,
                    lbl_loop_top,
                    &mut cold_stubs,
                    &mut cop0_exit_stubs,
                    &mut io_stubs,
                    &mut smc_stubs,
                );
                cur_phys += 8;
                terminated = true;
                break;
            }

            if !can_inline_non_branch(word) {
                if insn_count == 0 {
                    unreachable!("first_word already checked");
                }
                // Stop before the non-inlineable instruction.
                if pending_cycles != 0 {
                    self.asm.add_signed_i64(R_CYCLES, R_CYCLES, pending_cycles, Reg::X9);
                }
                store_ctx_u8(&mut self.asm, OFF_LOAD_DELAY_REG, pending_load.unwrap_or(0));
                store_ctx_u32(&mut self.asm, OFF_PC, cur_pc);
                store_ctx_u32(&mut self.asm, OFF_NEXT_PC, cur_pc.wrapping_add(4));
                store_ctx_u8(&mut self.asm, OFF_IN_DELAY_SLOT, 0);
                store_ctx_u8(&mut self.asm, OFF_BRANCH_TAKEN, 0);
                store_ctx_u32(&mut self.asm, OFF_EXIT_REASON, EXIT_INTERP_STEP);
                self.asm.br(R_EXIT);
                terminated = true;
                break;
            }

            // Flush accumulated cycle delta before MFHI/MFLO stall check.
            if is_mfhi_mflo(word) && pending_cycles != 0 {
                self.asm.add_signed_i64(R_CYCLES, R_CYCLES, pending_cycles, Reg::X9);
                pending_cycles = 0;
            }

            pending_load = emit_inline_insn(
                &mut self.asm,
                word,
                cur_pc,
                cur_pc.wrapping_add(4),
                insn_cost,
                pending_cycles,
                false,
                pending_load,
                &mut cold_stubs,
                &mut cop0_exit_stubs,
                &mut io_stubs,
                &mut smc_stubs,
            );
            pending_cycles += insn_cost;
            cur_pc = cur_pc.wrapping_add(4);
            cur_phys += 4;
            insn_count += 1;
        }

        if !terminated {
            if pending_cycles != 0 {
                self.asm.add_signed_i64(R_CYCLES, R_CYCLES, pending_cycles, Reg::X9);
            }
            if let Some(preg) = pending_load {
                store_ctx_u32(&mut self.asm, OFF_PC, cur_pc);
                store_ctx_u32(&mut self.asm, OFF_NEXT_PC, cur_pc.wrapping_add(4));
                store_ctx_u8(&mut self.asm, OFF_IN_DELAY_SLOT, 0);
                store_ctx_u8(&mut self.asm, OFF_BRANCH_TAKEN, 0);
                store_ctx_u8(&mut self.asm, OFF_LOAD_DELAY_REG, preg);
                store_ctx_u32(&mut self.asm, OFF_EXIT_REASON, EXIT_LIMIT);
                self.asm.br(R_EXIT);
            } else {
                emit_chain_dispatch_const(&mut self.asm, cur_pc);
            }
        }

        // Emit out-of-line cold stubs.
        emit_cold_stubs(&mut self.asm, &cold_stubs, &cop0_exit_stubs, &io_stubs, &smc_stubs);

        let words = self.asm.finish();
        self.code.align(16);
        let Some(code_ptr) = self.code.push_words(words) else {
            self.invalidate_all();
            return self.exit_interp_trampoline;
        };

        let end_off = (((cur_phys as usize) - (page << 12)) >> 2) as u16;
        debug_assert!(start_off < end_off && usize::from(end_off) <= WORDS_PER_PAGE);
        self.register_block_span(ram, page, slot_idx, start_pc, start_off, end_off, code_ptr);
        self.stats.blocks_compiled += 1;
        code_ptr
    }
}

impl IopCpuRunner for IopJit {
    fn run_until<B: IopJitBus>(&mut self, cpu: &mut Cpu, bus: &mut B, target_cycle: u64) {
        // Sync externally modified IOP RAM pages (DMA, EE writes, reset, savestate load).
        let dirty = bus.take_dirty_ram_pages();
        if dirty != [0; CODE_BITMAP_WORDS] {
            let _ = self.invalidate_dirty_pages(dirty, bus.ram_mut());
        }

        // Fall back to exact interpreter when a data-read observer is attached.
        if bus.has_data_read_hook() {
            cpu.run_until(bus, target_cycle);
            return;
        }

        let mut limit = target_cycle.min(bus.next_event());
        if cpu.cycles >= limit {
            return;
        }

        // Preserve MMIO poll-fast-forward detector state across `EXIT_UNCOMPILED` so
        // warm vs cold JIT caches (e.g. after savestate reload `invalidate_all`)
        // produce bit-identical architectural state.
        let mut poll_phys = [0u32; 4];
        let mut poll_pc = [0u32; 4];
        let mut poll_val = [0u32; 4];
        let mut poll_len = 0u32;
        let mut poll_streak = 0u32;
        let mut poll_last_cycle = 0u64;

        while cpu.cycles < limit {
            cpu.cop0.set_irq_pending(bus.irq_pending());
            let slow_mode = cpu.cop0.interrupt_ready()
                || cpu.cop0.in_user_mode()
                || cpu.cop0.cache_isolated()
                || cpu.in_delay_slot
                || cpu.load_delay.0 != 0
                || translate_fetch_ram(cpu.pc).is_none();

            if slow_mode {
                poll_len = 0;
                poll_streak = 0;
                cpu.step(bus);
                self.stats.interp_steps += 1;
                let dirty = bus.take_dirty_ram_pages();
                if dirty != [0; CODE_BITMAP_WORDS] {
                    let _ = self.invalidate_dirty_pages(dirty, bus.ram_mut());
                }
                limit = target_cycle.min(bus.next_event());
                continue;
            }

            let block_ptr = {
                let ram = bus.ram_mut();
                self.get_or_compile(ram, cpu.pc)
            };
            if block_ptr == self.exit_interp_trampoline {
                poll_len = 0;
                poll_streak = 0;
                cpu.step(bus);
                self.stats.interp_steps += 1;
                let dirty = bus.take_dirty_ram_pages();
                if dirty != [0; CODE_BITMAP_WORDS] {
                    let _ = self.invalidate_dirty_pages(dirty, bus.ram_mut());
                }
                limit = target_cycle.min(bus.next_event());
                continue;
            }

            let ram_ptr = bus.ram_mut().as_mut_ptr();
            let scratchpad_ptr = bus.scratchpad_mut().as_mut_ptr();
            let mut ctx = IopJitContext {
                regs_ptr: cpu.regs.as_mut_ptr(),
                ram_ptr,
                scratchpad_ptr,
                dispatch_ptr: self.dispatch.as_ptr(),
                exit_trampoline: self.exit_trampoline,
                bus_ptr: core::ptr::from_mut(bus).cast::<()>(),
                cop0_ptr: core::ptr::from_mut(&mut cpu.cop0),
                read_helper: jit_iop_read_helper::<B> as *const () as *const u8,
                write_helper: jit_iop_write_helper::<B> as *const () as *const u8,
                div_helper: jit_iop_div_helper as *const () as *const u8,
                code_line_bitmap_ptr: self.code_line_bitmap.as_ptr(),
                code_word_bitmap_ptr: self.code_word_bitmap.as_ptr(),
                code_word_snapshot_ptr: self.code_word_snapshot.as_ptr(),
                cycles: cpu.cycles,
                limit,
                target_cycle,
                mult_div_ready_cycle: cpu.mult_div_ready_cycle,
                pc: cpu.pc,
                next_pc: cpu.next_pc,
                hi: cpu.hi,
                lo: cpu.lo,
                br_target: 0,
                load_delay_val: 0,
                exit_reason: EXIT_LIMIT,
                smc_phys: 0,
                tmp_val: 0,
                in_delay_slot: 0,
                branch_taken: 0,
                load_delay_reg: 0,
                _pad: 0,
                poll_phys,
                poll_pc,
                poll_val,
                poll_len,
                poll_streak,
                poll_last_cycle,
                code_page_bitmap: self.code_page_bitmap,
                dma_dirty_pages: [0; CODE_BITMAP_WORDS],
            };

            self.stats.entries += 1;
            // SAFETY: `ctx` holds live pointers to `cpu.regs`, `cpu.cop0`, `bus`,
            // `ram_ptr`, and `self.dispatch` for the synchronous duration of this call;
            // `block_ptr` is valid AArch64 machine code emitted into `self.code`.
            unsafe {
                (self.enter_fn)(&mut ctx, block_ptr);
            }

            // Write back architectural CPU state.
            cpu.regs[0] = 0;
            cpu.cycles = ctx.cycles;
            cpu.pc = ctx.pc;
            cpu.next_pc = ctx.next_pc;
            cpu.hi = ctx.hi;
            cpu.lo = ctx.lo;
            cpu.mult_div_ready_cycle = ctx.mult_div_ready_cycle;
            cpu.in_delay_slot = ctx.in_delay_slot != 0;
            cpu.branch_taken = ctx.branch_taken != 0;
            cpu.load_delay = if ctx.load_delay_reg != 0 {
                (ctx.load_delay_reg, ctx.load_delay_val)
            } else {
                (0, 0)
            };

            // Sync any DMA dirty pages recorded inside MMIO helpers.
            if ctx.dma_dirty_pages != [0; CODE_BITMAP_WORDS] {
                let _ = self.invalidate_dirty_pages(ctx.dma_dirty_pages, bus.ram_mut());
            }

            if ctx.exit_reason == EXIT_UNCOMPILED {
                poll_phys = ctx.poll_phys;
                poll_pc = ctx.poll_pc;
                poll_val = ctx.poll_val;
                poll_len = ctx.poll_len;
                poll_streak = ctx.poll_streak;
                poll_last_cycle = ctx.poll_last_cycle;
            } else {
                poll_len = 0;
                poll_streak = 0;
            }

            match ctx.exit_reason {
                EXIT_LIMIT | EXIT_UNCOMPILED => {}
                EXIT_INTERP_STEP => {
                    if cpu.cycles < ctx.limit {
                        cpu.step(bus);
                        self.stats.interp_steps += 1;
                    }
                }
                EXIT_SMC if ctx.smc_phys != u32::MAX => {
                    self.stats.smc_hits += 1;
                    let _ = self.invalidate_word(ctx.smc_phys);
                }
                _ => {}
            }

            let dirty = bus.take_dirty_ram_pages();
            if dirty != [0; CODE_BITMAP_WORDS] {
                let _ = self.invalidate_dirty_pages(dirty, bus.ram_mut());
            }
            limit = target_cycle.min(bus.next_event());
        }
    }
}

/// Translates a fetch virtual PC to `(phys_offset, cycles_per_insn)` in 2 MiB IOP RAM.
#[inline]
const fn translate_fetch_ram(pc: u32) -> Option<(u32, i32)> {
    if (pc & 3) != 0 {
        return None;
    }
    if pc < RAM_LEN as u32 {
        Some((pc, 1))
    } else if pc >= 0x8000_0000 && pc < 0x8000_0000 + RAM_LEN as u32 {
        Some((pc & 0x1FFF_FFFF, 1))
    } else if pc >= 0xA000_0000 && pc < 0xA000_0000 + RAM_LEN as u32 {
        Some((pc & 0x1FFF_FFFF, 4))
    } else {
        None
    }
}

#[inline(always)]
fn read_ram_u32(ram: &[u8], phys: u32) -> u32 {
    let a = phys as usize;
    u32::from_le_bytes([ram[a], ram[a + 1], ram[a + 2], ram[a + 3]])
}

#[inline(always)]
const fn gpr_off(r: usize) -> i32 {
    (r * 4) as i32
}

#[inline(always)]
const fn op_field(w: u32) -> u8 {
    ((w >> 26) & 0x3F) as u8
}

#[inline(always)]
const fn rs_field(w: u32) -> usize {
    ((w >> 21) & 0x1F) as usize
}

#[inline(always)]
const fn rt_field(w: u32) -> usize {
    ((w >> 16) & 0x1F) as usize
}

#[inline(always)]
const fn rd_field(w: u32) -> usize {
    ((w >> 11) & 0x1F) as usize
}

#[inline(always)]
const fn sa_field(w: u32) -> u8 {
    ((w >> 6) & 0x1F) as u8
}

#[inline(always)]
const fn funct_field(w: u32) -> u8 {
    (w & 0x3F) as u8
}

#[inline(always)]
const fn imm16_sext(w: u32) -> i32 {
    ((w & 0xFFFF) as i16) as i32
}

#[inline(always)]
const fn imm16_zext(w: u32) -> u32 {
    w & 0xFFFF
}

#[inline]
const fn is_branch_or_jump(w: u32) -> bool {
    match op_field(w) {
        0x00 => matches!(funct_field(w), 0x08 | 0x09), // JR, JALR
        0x01..=0x07 => true,                           // REGIMM, J, JAL, BEQ, BNE, BLEZ, BGTZ
        _ => false,
    }
}

#[inline]
const fn is_mfhi_mflo(w: u32) -> bool {
    op_field(w) == 0x00 && matches!(funct_field(w), 0x10 | 0x12)
}

/// Returns `Some(Some(field_off))` for implemented readable COP0 registers,
/// `Some(None)` for upper registers `16..=31` (read as 0), or `None` for
/// unimplemented registers (`0, 1, 2, 4, 10`) that trap with Reserved Instruction.
#[inline]
const fn cop0_read_offset(rd: usize) -> Option<Option<i32>> {
    match rd {
        3 => Some(Some(OFF_COP0_BPC)),
        5 => Some(Some(OFF_COP0_BDA)),
        6 => Some(Some(OFF_COP0_TAR)),
        7 => Some(Some(OFF_COP0_DCIC)),
        8 => Some(Some(OFF_COP0_BADVADDR)),
        9 => Some(Some(OFF_COP0_BDAM)),
        11 => Some(Some(OFF_COP0_BPCM)),
        12 => Some(Some(OFF_COP0_SR)),
        13 => Some(Some(OFF_COP0_CAUSE)),
        14 => Some(Some(OFF_COP0_EPC)),
        15 => Some(Some(OFF_COP0_PRID)),
        16..=31 => Some(None),
        _ => None,
    }
}

#[inline]
const fn can_inline_non_branch(w: u32) -> bool {
    match op_field(w) {
        0x00 => matches!(
            funct_field(w),
            0x00 | 0x02
                | 0x03
                | 0x04
                | 0x06
                | 0x07
                | 0x10
                | 0x11
                | 0x12
                | 0x13
                | 0x18
                | 0x19
                | 0x1A
                | 0x1B
                | 0x20
                | 0x21
                | 0x22
                | 0x23
                | 0x24
                | 0x25
                | 0x26
                | 0x27
                | 0x2A
                | 0x2B
        ),
        // ADDI, ADDIU, SLTI, SLTIU, ANDI, ORI, XORI, LUI
        0x08..=0x0F => true,
        // COP0: MFC0 (valid readable rd), MTC0 SR (rd == 12), and RFE.
        0x10 => match rs_field(w) {
            0x00 => cop0_read_offset(rd_field(w)).is_some(),
            0x04 => rd_field(w) == 12,
            0x10..=0x1F => (w & 0x3F) == 0x10,
            _ => false,
        },
        // LB, LH, LW, LBU, LHU
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 => true,
        // SB, SH, SW
        0x28 | 0x29 | 0x2B => true,
        _ => false,
    }
}

/// Emits shared AAPCS64 entry, exit, and `exit_interp` trampolines.
fn emit_trampolines(
    code: &mut CodeMemory,
    asm: &mut Asm,
) -> Result<(EnterFn, *const u8, *const u8), String> {
    // 1. Exit trampoline: save X22 -> ctx.cycles, restore X19..X30, RET.
    asm.clear();
    asm.str64_imm(R_CYCLES, R_CTX, OFF_CYCLES);
    asm.ldp64(Reg::X27, Reg::X28, Reg::ZrSp, 80);
    asm.ldp64(Reg::X25, Reg::X26, Reg::ZrSp, 64);
    asm.ldp64(Reg::X23, Reg::X24, Reg::ZrSp, 48);
    asm.ldp64(Reg::X21, Reg::X22, Reg::ZrSp, 32);
    asm.ldp64(Reg::X19, Reg::X20, Reg::ZrSp, 16);
    asm.ldp64_post(Reg::X29, Reg::X30, Reg::ZrSp, 96);
    asm.ret();
    code.align(16);
    let exit_ptr =
        code.push_words(asm.finish()).ok_or("ps2-iop-jit: exit trampoline alloc failed")?;

    // 2. Shared non-inlineable target trampoline (entered with W0 = pc).
    asm.clear();
    asm.str32_imm(Reg::X0, R_CTX, OFF_PC);
    asm.add_i32(Reg::X0, Reg::X0, 4);
    asm.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
    store_ctx_u8(asm, OFF_IN_DELAY_SLOT, 0);
    store_ctx_u8(asm, OFF_BRANCH_TAKEN, 0);
    store_ctx_u8(asm, OFF_LOAD_DELAY_REG, 0);
    store_ctx_u32(asm, OFF_EXIT_REASON, EXIT_INTERP_STEP);
    asm.br(R_EXIT);
    code.align(16);
    let exit_interp_ptr =
        code.push_words(asm.finish()).ok_or("ps2-iop-jit: exit_interp trampoline alloc failed")?;

    // 3. Entry trampoline: X0 = ctx, X1 = block_ptr.
    // Places (FP, LR) at [SP, #0] so X29 forms a standard AAPCS64/Darwin frame record.
    asm.clear();
    asm.stp64_pre(Reg::X29, Reg::X30, Reg::ZrSp, -96);
    asm.mov_from_sp(Reg::X29);
    asm.stp64(Reg::X19, Reg::X20, Reg::ZrSp, 16);
    asm.stp64(Reg::X21, Reg::X22, Reg::ZrSp, 32);
    asm.stp64(Reg::X23, Reg::X24, Reg::ZrSp, 48);
    asm.stp64(Reg::X25, Reg::X26, Reg::ZrSp, 64);
    asm.stp64(Reg::X27, Reg::X28, Reg::ZrSp, 80);
    asm.mov64(R_CTX, Reg::X0);
    asm.ldr64_imm(R_REGS, R_CTX, OFF_REGS_PTR);
    asm.ldr64_imm(R_RAM, R_CTX, OFF_RAM_PTR);
    asm.ldr64_imm(R_CYCLES, R_CTX, OFF_CYCLES);
    asm.ldr64_imm(R_LIMIT, R_CTX, OFF_LIMIT);
    asm.ldr64_imm(R_DISPATCH, R_CTX, OFF_DISPATCH_PTR);
    asm.ldr64_imm(R_EXIT, R_CTX, OFF_EXIT_TRAMPOLINE);
    asm.ldr64_imm(R_COP0, R_CTX, OFF_COP0_PTR);
    asm.ldr64_imm(R_LINE_BM, R_CTX, OFF_CODE_LINE_BITMAP_PTR);
    asm.ldr64_imm(R_WORD_BM, R_CTX, OFF_CODE_WORD_BITMAP_PTR);
    asm.br(Reg::X1);
    code.align(16);
    let enter_ptr =
        code.push_words(asm.finish()).ok_or("ps2-iop-jit: enter trampoline alloc failed")?;

    // SAFETY: `enter_ptr` is the AAPCS64 entry trampoline just emitted into W^X `code`.
    let enter_fn: EnterFn = unsafe { core::mem::transmute(enter_ptr) };
    Ok((enter_fn, exit_ptr, exit_interp_ptr))
}

#[inline]
fn store_ctx_u8(a: &mut Asm, off: i32, val: u8) {
    if val == 0 {
        a.strb_imm(Reg::ZrSp, R_CTX, off);
    } else {
        a.movz32(Reg::X10, u16::from(val), 0);
        a.strb_imm(Reg::X10, R_CTX, off);
    }
}

#[inline]
fn store_ctx_u32(a: &mut Asm, off: i32, val: u32) {
    if val == 0 {
        a.str32_imm(Reg::ZrSp, R_CTX, off);
    } else {
        a.mov_imm32(Reg::X10, val);
        a.str32_imm(Reg::X10, R_CTX, off);
    }
}

#[inline]
fn store_gpr_imm32(a: &mut Asm, gpr: usize, val: u32) {
    if gpr == 0 {
        return;
    }
    if val == 0 {
        a.str32_imm(Reg::ZrSp, R_REGS, gpr_off(gpr));
    } else {
        a.mov_imm32(Reg::X10, val);
        a.str32_imm(Reg::X10, R_REGS, gpr_off(gpr));
    }
}

#[inline]
fn load_gpr(a: &mut Asm, dst: Reg, gpr: usize) {
    if gpr == 0 {
        a.movz32(dst, 0, 0);
    } else {
        a.ldr32_imm(dst, R_REGS, gpr_off(gpr));
    }
}

/// Commits `pending_load` into `regs[preg]` unless `written_gpr == preg` (load-delay cancel).
/// Clobbers only `X9` so live values in `X0..X8` stay intact.
#[inline]
fn commit_pending_load(a: &mut Asm, pending_load: Option<u8>, written_gpr: usize) {
    if let Some(preg) = pending_load
        && usize::from(preg) != written_gpr
    {
        a.ldr32_imm(Reg::X9, R_CTX, OFF_LOAD_DELAY_VAL);
        a.str32_imm(Reg::X9, R_REGS, gpr_off(usize::from(preg)));
    }
}

/// Emits direct block-to-block dispatch chaining for compile-time constant `target_pc`.
fn emit_chain_dispatch_const(a: &mut Asm, target_pc: u32) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();

    a.cmp_r64(R_CYCLES, R_LIMIT);
    a.b_cond(Cond::Hs, lbl_limit);

    let slot_off = ((target_pc >> 2) & DISPATCH_MASK) << 4;
    a.mov_imm32(Reg::X1, slot_off);
    a.add_r64(Reg::X1, R_DISPATCH, Reg::X1);
    a.ldr32_imm(Reg::X2, Reg::X1, 0);
    a.mov_imm32(Reg::X0, target_pc);
    a.cmp_r32(Reg::X2, Reg::X0);
    a.b_cond(Cond::Ne, lbl_uncompiled);
    a.ldr64_imm(Reg::X16, Reg::X1, 8);
    a.br(Reg::X16);

    a.bind(lbl_limit);
    store_ctx_u32(a, OFF_PC, target_pc);
    store_ctx_u32(a, OFF_NEXT_PC, target_pc.wrapping_add(4));
    store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
    store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
    store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
    store_ctx_u32(a, OFF_EXIT_REASON, EXIT_LIMIT);
    a.br(R_EXIT);

    a.bind(lbl_uncompiled);
    a.str32_imm(Reg::X0, R_CTX, OFF_PC);
    store_ctx_u32(a, OFF_NEXT_PC, target_pc.wrapping_add(4));
    store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
    store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
    store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
    store_ctx_u32(a, OFF_EXIT_REASON, EXIT_UNCOMPILED);
    a.br(R_EXIT);
}

/// Emits direct block-to-block dispatch chaining for `W0 = target_pc`.
fn emit_chain_dispatch(a: &mut Asm) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();

    a.cmp_r64(R_CYCLES, R_LIMIT);
    a.b_cond(Cond::Hs, lbl_limit);

    a.ubfx32(Reg::X1, Reg::X0, 2, 19);
    a.add_r64_lsl(Reg::X1, R_DISPATCH, Reg::X1, 4);
    a.ldr32_imm(Reg::X2, Reg::X1, 0);
    a.cmp_r32(Reg::X2, Reg::X0);
    a.b_cond(Cond::Ne, lbl_uncompiled);
    a.ldr64_imm(Reg::X16, Reg::X1, 8);
    a.br(Reg::X16);

    a.bind(lbl_limit);
    a.str32_imm(Reg::X0, R_CTX, OFF_PC);
    a.add_i32(Reg::X0, Reg::X0, 4);
    a.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
    store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
    store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
    store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
    store_ctx_u32(a, OFF_EXIT_REASON, EXIT_LIMIT);
    a.br(R_EXIT);

    a.bind(lbl_uncompiled);
    a.str32_imm(Reg::X0, R_CTX, OFF_PC);
    a.add_i32(Reg::X0, Reg::X0, 4);
    a.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
    store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
    store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
    store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
    store_ctx_u32(a, OFF_EXIT_REASON, EXIT_UNCOMPILED);
    a.br(R_EXIT);
}

/// Emits one non-branch MIPS I instruction and returns the new `pending_load`.
#[allow(clippy::too_many_arguments)]
fn emit_inline_insn(
    a: &mut Asm,
    w: u32,
    insn_pc: u32,
    after_pc: u32,
    insn_cost: i32,
    cycles_delta: i32,
    in_delay_slot: bool,
    pending_load: Option<u8>,
    cold_stubs: &mut Vec<ColdStub>,
    cop0_exit_stubs: &mut Vec<Cop0ExitStub>,
    io_stubs: &mut Vec<IoStub>,
    smc_stubs: &mut Vec<SmcStub>,
) -> Option<u8> {
    if w == 0 {
        commit_pending_load(a, pending_load, 0);
        return None;
    }

    let op = op_field(w);
    let rs = rs_field(w);
    let rt = rt_field(w);
    let rd = rd_field(w);
    let prev_reg = pending_load.unwrap_or(0);

    match op {
        0x00 => {
            let f = funct_field(w);
            match f {
                0x00 | 0x02 | 0x03 => {
                    // SLL, SRL, SRA
                    if rd != 0 {
                        load_gpr(a, Reg::X0, rt);
                        let sa = sa_field(w);
                        match f {
                            0x00 => a.lsl_i32(Reg::X0, Reg::X0, sa),
                            0x02 => a.lsr_i32(Reg::X0, Reg::X0, sa),
                            _ => a.asr_i32(Reg::X0, Reg::X0, sa),
                        }
                        a.str32_imm(Reg::X0, R_REGS, gpr_off(rd));
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x04 | 0x06 | 0x07 => {
                    // SLLV, SRLV, SRAV
                    if rd != 0 {
                        load_gpr(a, Reg::X0, rt);
                        load_gpr(a, Reg::X1, rs);
                        match f {
                            0x04 => a.lslv32(Reg::X0, Reg::X0, Reg::X1),
                            0x06 => a.lsrv32(Reg::X0, Reg::X0, Reg::X1),
                            _ => a.asrv32(Reg::X0, Reg::X0, Reg::X1),
                        }
                        a.str32_imm(Reg::X0, R_REGS, gpr_off(rd));
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x10 | 0x12 => {
                    // MFHI (0x10) / MFLO (0x12)
                    a.add_signed_i64(Reg::X1, R_CYCLES, cycles_delta + insn_cost, Reg::X9);
                    a.ldr64_imm(Reg::X0, R_CTX, OFF_MULT_READY);
                    a.cmp_r64(Reg::X1, Reg::X0);
                    let lbl_no_stall = a.new_label();
                    a.b_cond(Cond::Hs, lbl_no_stall);
                    a.add_signed_i64(R_CYCLES, Reg::X0, -(cycles_delta + insn_cost), Reg::X9);
                    a.bind(lbl_no_stall);
                    if rd != 0 {
                        let off = if f == 0x10 { OFF_HI } else { OFF_LO };
                        a.ldr32_imm(Reg::X0, R_CTX, off);
                        a.str32_imm(Reg::X0, R_REGS, gpr_off(rd));
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x11 => {
                    // MTHI
                    load_gpr(a, Reg::X0, rs);
                    a.str32_imm(Reg::X0, R_CTX, OFF_HI);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x13 => {
                    // MTLO
                    load_gpr(a, Reg::X0, rs);
                    a.str32_imm(Reg::X0, R_CTX, OFF_LO);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x18 | 0x19 => {
                    // MULT (0x18) / MULTU (0x19)
                    load_gpr(a, Reg::X0, rs);
                    load_gpr(a, Reg::X1, rt);
                    // Preserve `rs` in W2 for exact R3000A operand-dependent latency.
                    a.mov32(Reg::X2, Reg::X0);
                    if f == 0x18 {
                        a.smull(Reg::X0, Reg::X0, Reg::X1);
                    } else {
                        a.umull(Reg::X0, Reg::X0, Reg::X1);
                    }
                    a.str32_imm(Reg::X0, R_CTX, OFF_LO);
                    a.lsr_i64(Reg::X1, Reg::X0, 32);
                    a.str32_imm(Reg::X1, R_CTX, OFF_HI);
                    // Compute exact R3000A mult latency (6 / 9 / 13 cycles).
                    if f == 0x18 {
                        a.asr_i32(Reg::X3, Reg::X2, 31);
                        a.eor_r32(Reg::X2, Reg::X2, Reg::X3);
                    }
                    let lbl_done = a.new_label();
                    a.add_signed_i64(Reg::X0, R_CYCLES, cycles_delta + insn_cost + 6, Reg::X9);
                    a.cmp_i32(Reg::X2, 0x800);
                    a.b_cond(Cond::Lo, lbl_done);
                    a.add_signed_i64(Reg::X0, R_CYCLES, cycles_delta + insn_cost + 9, Reg::X9);
                    a.mov_imm32(Reg::X3, 0x0010_0000);
                    a.cmp_r32(Reg::X2, Reg::X3);
                    a.b_cond(Cond::Lo, lbl_done);
                    a.add_signed_i64(Reg::X0, R_CYCLES, cycles_delta + insn_cost + 13, Reg::X9);
                    a.bind(lbl_done);
                    a.str64_imm(Reg::X0, R_CTX, OFF_MULT_READY);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x1A | 0x1B => {
                    // DIV (0x1A) / DIVU (0x1B) via zero-exit helper.
                    a.mov64(Reg::X0, R_CTX);
                    load_gpr(a, Reg::X1, rs);
                    load_gpr(a, Reg::X2, rt);
                    a.movz32(Reg::X3, u16::from(f == 0x1B), 0);
                    a.add_signed_i64(Reg::X4, R_CYCLES, cycles_delta + insn_cost, Reg::X9);
                    a.ldr64_imm(Reg::X16, R_CTX, OFF_DIV_HELPER);
                    a.blr(Reg::X16);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x20 | 0x22 => {
                    // ADD (0x20) / SUB (0x22): trap on signed 32-bit overflow.
                    load_gpr(a, Reg::X0, rs);
                    load_gpr(a, Reg::X1, rt);
                    if f == 0x20 {
                        a.adds_r32(Reg::X0, Reg::X0, Reg::X1);
                    } else {
                        a.subs_r32(Reg::X0, Reg::X0, Reg::X1);
                    }
                    let lbl_ovf = a.new_label();
                    a.b_cond(Cond::Vs, lbl_ovf);
                    cold_stubs.push(ColdStub {
                        label: lbl_ovf,
                        pc: insn_pc,
                        next_pc: after_pc,
                        cycles_delta,
                        in_delay_slot,
                        use_br_target: in_delay_slot,
                        load_delay_reg: prev_reg,
                        exit_reason: EXIT_INTERP_STEP,
                    });
                    if rd != 0 {
                        a.str32_imm(Reg::X0, R_REGS, gpr_off(rd));
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x21 | 0x23 | 0x24 | 0x25 | 0x26 | 0x27 => {
                    // ADDU, SUBU, AND, OR, XOR, NOR
                    if rd != 0 {
                        load_gpr(a, Reg::X0, rs);
                        load_gpr(a, Reg::X1, rt);
                        match f {
                            0x21 => a.add_r32(Reg::X0, Reg::X0, Reg::X1),
                            0x23 => a.sub_r32(Reg::X0, Reg::X0, Reg::X1),
                            0x24 => a.and_r32(Reg::X0, Reg::X0, Reg::X1),
                            0x25 => a.orr_r32(Reg::X0, Reg::X0, Reg::X1),
                            0x26 => a.eor_r32(Reg::X0, Reg::X0, Reg::X1),
                            _ => {
                                a.orr_r32(Reg::X0, Reg::X0, Reg::X1);
                                a.mvn_r32(Reg::X0, Reg::X0);
                            }
                        }
                        a.str32_imm(Reg::X0, R_REGS, gpr_off(rd));
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x2A | 0x2B => {
                    // SLT (0x2A) / SLTU (0x2B)
                    if rd != 0 {
                        load_gpr(a, Reg::X0, rs);
                        load_gpr(a, Reg::X1, rt);
                        a.cmp_r32(Reg::X0, Reg::X1);
                        a.cset32(Reg::X0, if f == 0x2A { Cond::Lt } else { Cond::Lo });
                        a.str32_imm(Reg::X0, R_REGS, gpr_off(rd));
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                _ => unreachable!("non-inlineable SPECIAL funct"),
            }
        }
        0x08 => {
            // ADDI (traps on signed 32-bit overflow)
            load_gpr(a, Reg::X0, rs);
            let imm = imm16_sext(w);
            a.mov_imm32(Reg::X1, imm as u32);
            a.adds_r32(Reg::X0, Reg::X0, Reg::X1);
            let lbl_ovf = a.new_label();
            a.b_cond(Cond::Vs, lbl_ovf);
            cold_stubs.push(ColdStub {
                label: lbl_ovf,
                pc: insn_pc,
                next_pc: after_pc,
                cycles_delta,
                in_delay_slot,
                use_br_target: in_delay_slot,
                load_delay_reg: prev_reg,
                exit_reason: EXIT_INTERP_STEP,
            });
            if rt != 0 {
                a.str32_imm(Reg::X0, R_REGS, gpr_off(rt));
            }
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x09 | 0x0C | 0x0D | 0x0E => {
            // ADDIU, ANDI, ORI, XORI
            if rt != 0 {
                load_gpr(a, Reg::X0, rs);
                match op {
                    0x09 => {
                        let imm = imm16_sext(w);
                        a.add_signed_i32(Reg::X0, Reg::X0, imm, Reg::X1);
                    }
                    0x0C => {
                        a.mov_imm32(Reg::X1, imm16_zext(w));
                        a.and_r32(Reg::X0, Reg::X0, Reg::X1);
                    }
                    0x0D => {
                        let imm = imm16_zext(w);
                        if imm != 0 {
                            a.mov_imm32(Reg::X1, imm);
                            a.orr_r32(Reg::X0, Reg::X0, Reg::X1);
                        }
                    }
                    _ => {
                        let imm = imm16_zext(w);
                        if imm != 0 {
                            a.mov_imm32(Reg::X1, imm);
                            a.eor_r32(Reg::X0, Reg::X0, Reg::X1);
                        }
                    }
                }
                a.str32_imm(Reg::X0, R_REGS, gpr_off(rt));
            }
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x0A | 0x0B => {
            // SLTI (0x0A) / SLTIU (0x0B)
            if rt != 0 {
                load_gpr(a, Reg::X0, rs);
                a.mov_imm32(Reg::X1, imm16_sext(w) as u32);
                a.cmp_r32(Reg::X0, Reg::X1);
                a.cset32(Reg::X0, if op == 0x0A { Cond::Lt } else { Cond::Lo });
                a.str32_imm(Reg::X0, R_REGS, gpr_off(rt));
            }
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x0F => {
            // LUI
            store_gpr_imm32(a, rt, imm16_zext(w) << 16);
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x10 => match rs {
            0x00 => {
                // MFC0 rt, rd (1-instruction load-delay slot in kernel mode).
                let field_off = cop0_read_offset(rd).expect("checked readable COP0 reg");
                if rt != 0 {
                    if let Some(off) = field_off {
                        a.ldr32_imm(Reg::X0, R_COP0, off);
                    } else {
                        a.movz32(Reg::X0, 0, 0);
                    }
                }
                commit_pending_load(a, pending_load, rt);
                if rt != 0 {
                    a.str32_imm(Reg::X0, R_CTX, OFF_LOAD_DELAY_VAL);
                    Some(rt as u8)
                } else {
                    None
                }
            }
            0x04 => {
                // MTC0 rt, $12 (SR): mask with SR_WRITE_MASK, store to cop0.sr, and exit
                // cleanly only if KUc, IsC, or an already-pending interrupt becomes ready.
                debug_assert_eq!(rd, 12);
                load_gpr(a, Reg::X0, rt);
                a.mov_imm32(Reg::X1, SR_WRITE_MASK);
                a.and_r32(Reg::X0, Reg::X0, Reg::X1);
                a.str32_imm(Reg::X0, R_COP0, OFF_COP0_SR);
                commit_pending_load(a, pending_load, 0);
                emit_cop0_sr_exit_check(
                    a,
                    after_pc,
                    cycles_delta + insn_cost,
                    in_delay_slot,
                    cop0_exit_stubs,
                );
                None
            }
            0x10..=0x1F => {
                // RFE: shift SR[5:2] right by 2 into SR[3:0], keeping upper bits unchanged.
                debug_assert_eq!(w & 0x3F, 0x10);
                a.ldr32_imm(Reg::X0, R_COP0, OFF_COP0_SR);
                a.ubfx32(Reg::X1, Reg::X0, 2, 4);
                a.movz32(Reg::X2, 0x0F, 0);
                a.bic_r32(Reg::X0, Reg::X0, Reg::X2);
                a.orr_r32(Reg::X0, Reg::X0, Reg::X1);
                a.str32_imm(Reg::X0, R_COP0, OFF_COP0_SR);
                commit_pending_load(a, pending_load, 0);
                emit_cop0_sr_exit_check(
                    a,
                    after_pc,
                    cycles_delta + insn_cost,
                    in_delay_slot,
                    cop0_exit_stubs,
                );
                None
            }
            _ => unreachable!("non-inlineable COP0 op"),
        },
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 => {
            // LB(20), LH(21), LW(23), LBU(24), LHU(25)
            let (kind, align_mask) = match op {
                0x20 => (0u32, 0u32),
                0x24 => (1, 0),
                0x21 => (2, 1),
                0x25 => (3, 1),
                0x23 => (4, 3),
                _ => unreachable!(),
            };
            // W1 = vaddr (matches `jit_iop_read_helper` arg 1).
            load_gpr(a, Reg::X1, rs);
            let imm = imm16_sext(w);
            a.add_signed_i32(Reg::X1, Reg::X1, imm, Reg::X2);
            if align_mask != 0 {
                let lbl_unaligned = a.new_label();
                if align_mask == 1 {
                    a.tbnz(Reg::X1, 0, lbl_unaligned);
                } else {
                    a.movz32(Reg::X2, align_mask as u16, 0);
                    a.tst_r32(Reg::X1, Reg::X2);
                    a.b_cond(Cond::Ne, lbl_unaligned);
                }
                cold_stubs.push(ColdStub {
                    label: lbl_unaligned,
                    pc: insn_pc,
                    next_pc: after_pc,
                    cycles_delta,
                    in_delay_slot,
                    use_br_target: in_delay_slot,
                    load_delay_reg: prev_reg,
                    exit_reason: EXIT_INTERP_STEP,
                });
            }

            // Fast path: KUSEG/KSEG0 2 MiB IOP RAM (`(vaddr & 0x7FFF_FFFF) < RAM_LEN`).
            let lbl_io = a.new_label();
            let lbl_resume = a.new_label();
            a.ubfx32(Reg::X0, Reg::X1, 0, 31);
            a.cmp_i32_lsl12(Reg::X0, (RAM_LEN >> 12) as u16);
            a.b_cond(Cond::Hs, lbl_io);

            match kind {
                0 => a.ldrsb32_reg(Reg::X0, R_RAM, Reg::X0),
                1 => a.ldrb_reg(Reg::X0, R_RAM, Reg::X0),
                2 => a.ldrsh32_reg(Reg::X0, R_RAM, Reg::X0),
                3 => a.ldrh_reg(Reg::X0, R_RAM, Reg::X0),
                _ => a.ldr32_reg(Reg::X0, R_RAM, Reg::X0),
            }

            a.bind(lbl_resume);
            // Commit previous load delay unless cancelled by loading into the same GPR.
            commit_pending_load(a, pending_load, rt);
            if rt != 0 {
                a.str32_imm(Reg::X0, R_CTX, OFF_LOAD_DELAY_VAL);
            }

            io_stubs.push(IoStub {
                label: lbl_io,
                resume: lbl_resume,
                insn_pc,
                cycles_before: cycles_delta,
                cycles_delta: cycles_delta + insn_cost,
                in_delay_slot,
                is_write: false,
                kind,
                prev_load_reg: prev_reg,
                load_dst_reg: rt as u8,
                after_pc,
            });

            if rt != 0 { Some(rt as u8) } else { None }
        }
        0x28 | 0x29 | 0x2B => {
            // SB(28), SH(29), SW(2B)
            let (kind, align_mask) = match op {
                0x28 => (0u32, 0u32),
                0x29 => (1, 1),
                0x2B => (2, 3),
                _ => unreachable!(),
            };
            // W1 = vaddr, W2 = val (matches `jit_iop_write_helper` args 1 and 2).
            load_gpr(a, Reg::X1, rs);
            let imm = imm16_sext(w);
            a.add_signed_i32(Reg::X1, Reg::X1, imm, Reg::X3);
            if align_mask != 0 {
                let lbl_unaligned = a.new_label();
                if align_mask == 1 {
                    a.tbnz(Reg::X1, 0, lbl_unaligned);
                } else {
                    a.movz32(Reg::X3, align_mask as u16, 0);
                    a.tst_r32(Reg::X1, Reg::X3);
                    a.b_cond(Cond::Ne, lbl_unaligned);
                }
                cold_stubs.push(ColdStub {
                    label: lbl_unaligned,
                    pc: insn_pc,
                    next_pc: after_pc,
                    cycles_delta,
                    in_delay_slot,
                    use_br_target: in_delay_slot,
                    load_delay_reg: prev_reg,
                    exit_reason: EXIT_INTERP_STEP,
                });
            }
            load_gpr(a, Reg::X2, rt);

            let lbl_io = a.new_label();
            let lbl_resume = a.new_label();
            a.ubfx32(Reg::X0, Reg::X1, 0, 31);
            a.cmp_i32_lsl12(Reg::X0, (RAM_LEN >> 12) as u16);
            a.b_cond(Cond::Hs, lbl_io);

            match kind {
                0 => a.strb_reg(Reg::X2, R_RAM, Reg::X0),
                1 => a.strh_reg(Reg::X2, R_RAM, Reg::X0),
                _ => a.str32_reg(Reg::X2, R_RAM, Reg::X0),
            }

            // Level-1 64-byte line SMC check against `code_line_bitmap` (pinned in X27).
            // Leaves `W0 = phys` intact for `SmcStub`.
            let lbl_smc = a.new_label();
            a.lsr_i32(Reg::X3, Reg::X0, 12); // page = phys >> 12
            a.ldr64_reg_lsl3(Reg::X4, R_LINE_BM, Reg::X3);
            a.ubfx32(Reg::X5, Reg::X0, 6, 6); // line_bit = (phys >> 6) & 63
            a.lsrv64(Reg::X4, Reg::X4, Reg::X5);
            a.tbnz(Reg::X4, 0, lbl_smc);

            a.bind(lbl_resume);
            commit_pending_load(a, pending_load, 0);

            smc_stubs.push(SmcStub {
                label: lbl_smc,
                resume: lbl_resume,
                after_pc,
                cycles_delta: cycles_delta + insn_cost,
                in_delay_slot,
                prev_load_reg: prev_reg,
            });
            io_stubs.push(IoStub {
                label: lbl_io,
                resume: lbl_resume,
                insn_pc,
                cycles_before: cycles_delta,
                cycles_delta: cycles_delta + insn_cost,
                in_delay_slot,
                is_write: true,
                kind,
                prev_load_reg: prev_reg,
                load_dst_reg: 0,
                after_pc,
            });

            None
        }
        _ => unreachable!("non-inlineable IOP op"),
    }
}

/// Emits the post-`MTC0 SR` / `RFE` status check (expects `W0 = new_sr`).
/// Exits JIT cleanly if `KUc` or `IsC` became set, or if `cop0.interrupt_ready()` is now true.
fn emit_cop0_sr_exit_check(
    a: &mut Asm,
    after_pc: u32,
    cycles_delta: i32,
    in_delay_slot: bool,
    cop0_exit_stubs: &mut Vec<Cop0ExitStub>,
) {
    let lbl_exit = a.new_label();
    let lbl_continue = a.new_label();
    a.mov_imm32(Reg::X1, SR_KUC | SR_ISC);
    a.tst_r32(Reg::X0, Reg::X1);
    a.b_cond(Cond::Ne, lbl_exit);
    // Bit 0 is `SR_IEC`.
    a.tbz(Reg::X0, 0, lbl_continue);
    a.ldr32_imm(Reg::X1, R_COP0, OFF_COP0_CAUSE);
    a.and_r32(Reg::X0, Reg::X0, Reg::X1);
    a.movz32(Reg::X1, 0xFF00, 0);
    a.tst_r32(Reg::X0, Reg::X1);
    a.b_cond(Cond::Ne, lbl_exit);
    a.bind(lbl_continue);
    cop0_exit_stubs.push(Cop0ExitStub { label: lbl_exit, after_pc, cycles_delta, in_delay_slot });
}

/// Emits a branch/jump instruction plus its delay slot (and tail dispatch).
#[allow(clippy::too_many_arguments)]
fn emit_branch_and_delay(
    a: &mut Asm,
    br: u32,
    br_pc: u32,
    ds: u32,
    ds_pc: u32,
    start_pc: u32,
    insn_cost: i32,
    cycles_before_br: i32,
    pending_load: Option<u8>,
    lbl_loop_top: Label,
    cold_stubs: &mut Vec<ColdStub>,
    cop0_exit_stubs: &mut Vec<Cop0ExitStub>,
    io_stubs: &mut Vec<IoStub>,
    smc_stubs: &mut Vec<SmcStub>,
) {
    let op = op_field(br);
    let rs = rs_field(br);
    let rt = rt_field(br);
    let fallthrough = br_pc.wrapping_add(8);
    let rel_target = ds_pc.wrapping_add((imm16_sext(br) as u32) << 2);
    let jump_target = (ds_pc & 0xF000_0000) | ((br & 0x03FF_FFFF) << 2);

    let mut link_reg = 0usize;
    let mut const_target: Option<u32> = None;

    match op {
        0x02 => {
            // J
            store_ctx_u32(a, OFF_BR_TARGET, jump_target);
            store_ctx_u8(a, OFF_BRANCH_TAKEN, 1);
            const_target = Some(jump_target);
        }
        0x03 => {
            // JAL
            store_ctx_u32(a, OFF_BR_TARGET, jump_target);
            store_ctx_u8(a, OFF_BRANCH_TAKEN, 1);
            store_gpr_imm32(a, 31, fallthrough);
            link_reg = 31;
            const_target = Some(jump_target);
        }
        0x00 => {
            // JR (0x08) / JALR (0x09)
            load_gpr(a, Reg::X0, rs);
            a.str32_imm(Reg::X0, R_CTX, OFF_BR_TARGET);
            store_ctx_u8(a, OFF_BRANCH_TAKEN, 1);
            if funct_field(br) == 0x09 {
                let rd = rd_field(br);
                if rd != 0 {
                    store_gpr_imm32(a, rd, fallthrough);
                    link_reg = rd;
                }
            }
        }
        0x04 | 0x05 => {
            // BEQ / BNE
            load_gpr(a, Reg::X0, rs);
            load_gpr(a, Reg::X1, rt);
            a.cmp_r32(Reg::X0, Reg::X1);
            let cond = if op == 0x04 { Cond::Eq } else { Cond::Ne };
            emit_cond_br(a, cond, rel_target, fallthrough);
        }
        0x06 | 0x07 => {
            // BLEZ / BGTZ
            load_gpr(a, Reg::X0, rs);
            a.cmp_i32(Reg::X0, 0);
            let cond = if op == 0x06 { Cond::Le } else { Cond::Gt };
            emit_cond_br(a, cond, rel_target, fallthrough);
        }
        0x01 => {
            // REGIMM: BLTZ / BGEZ / BLTZAL / BGEZAL
            let is_bgez = (rt & 1) != 0;
            let links = (rt & 0x1E) == 0x10;
            load_gpr(a, Reg::X0, rs);
            if links {
                store_gpr_imm32(a, 31, fallthrough);
                link_reg = 31;
            }
            a.cmp_i32(Reg::X0, 0);
            let cond = if is_bgez { Cond::Ge } else { Cond::Lt };
            emit_cond_br(a, cond, rel_target, fallthrough);
        }
        _ => unreachable!(),
    }

    // Commit any load delay from the instruction before the branch (cancelled if link_reg matches).
    commit_pending_load(a, pending_load, link_reg);

    let can_self_loop = rel_target == start_pc && const_target.is_none();
    let total_cycles = cycles_before_br + 2 * insn_cost;

    if ds == 0 {
        a.add_signed_i64(R_CYCLES, R_CYCLES, total_cycles, Reg::X9);
        emit_branch_tail(a, start_pc, const_target, can_self_loop, lbl_loop_top);
    } else if !is_branch_or_jump(ds) && can_inline_non_branch(ds) {
        let ds_load = emit_inline_insn(
            a,
            ds,
            ds_pc,
            fallthrough, // overridden by `use_br_target` on delay-slot stubs
            insn_cost,
            cycles_before_br + insn_cost,
            true,
            None,
            cold_stubs,
            cop0_exit_stubs,
            io_stubs,
            smc_stubs,
        );
        a.add_signed_i64(R_CYCLES, R_CYCLES, total_cycles, Reg::X9);
        if let Some(ds_reg) = ds_load {
            // Delay slot scheduled a load delay: exit cleanly so next insn gets exact delay.
            if let Some(target_pc) = const_target {
                store_ctx_u32(a, OFF_PC, target_pc);
                store_ctx_u32(a, OFF_NEXT_PC, target_pc.wrapping_add(4));
            } else {
                a.ldr32_imm(Reg::X0, R_CTX, OFF_BR_TARGET);
                a.str32_imm(Reg::X0, R_CTX, OFF_PC);
                a.add_i32(Reg::X0, Reg::X0, 4);
                a.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
            }
            store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
            store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
            store_ctx_u8(a, OFF_LOAD_DELAY_REG, ds_reg);
            store_ctx_u32(a, OFF_EXIT_REASON, EXIT_LIMIT);
            a.br(R_EXIT);
        } else {
            emit_branch_tail(a, start_pc, const_target, can_self_loop, lbl_loop_top);
        }
    } else {
        // Non-inlineable delay slot: branch executed, hand delay slot to interpreter.
        a.add_signed_i64(R_CYCLES, R_CYCLES, cycles_before_br + insn_cost, Reg::X9);
        store_ctx_u32(a, OFF_PC, ds_pc);
        a.ldr32_imm(Reg::X0, R_CTX, OFF_BR_TARGET);
        a.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
        store_ctx_u8(a, OFF_IN_DELAY_SLOT, 1);
        store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
        store_ctx_u32(a, OFF_EXIT_REASON, EXIT_INTERP_STEP);
        a.br(R_EXIT);
    }
}

fn emit_cond_br(a: &mut Asm, taken_cond: Cond, rel_target: u32, fallthrough: u32) {
    let lbl_taken = a.new_label();
    let lbl_done = a.new_label();
    a.b_cond(taken_cond, lbl_taken);
    store_ctx_u32(a, OFF_BR_TARGET, fallthrough);
    store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
    a.b(lbl_done);
    a.bind(lbl_taken);
    store_ctx_u32(a, OFF_BR_TARGET, rel_target);
    store_ctx_u8(a, OFF_BRANCH_TAKEN, 1);
    a.bind(lbl_done);
}

fn emit_branch_tail(
    a: &mut Asm,
    start_pc: u32,
    const_target: Option<u32>,
    can_self_loop: bool,
    lbl_loop_top: Label,
) {
    if let Some(target_pc) = const_target {
        emit_chain_dispatch_const(a, target_pc);
        return;
    }
    a.ldr32_imm(Reg::X0, R_CTX, OFF_BR_TARGET);
    if can_self_loop {
        let lbl_chain = a.new_label();
        a.mov_imm32(Reg::X1, start_pc);
        a.cmp_r32(Reg::X0, Reg::X1);
        a.b_cond(Cond::Ne, lbl_chain);
        a.cmp_r64(R_CYCLES, R_LIMIT);
        a.b_cond(Cond::Lo, lbl_loop_top);
        a.bind(lbl_chain);
    }
    emit_chain_dispatch(a);
}

/// Emits all out-of-line cold stubs appended after the main block body.
fn emit_cold_stubs(
    a: &mut Asm,
    cold_stubs: &[ColdStub],
    cop0_exit_stubs: &[Cop0ExitStub],
    io_stubs: &[IoStub],
    smc_stubs: &[SmcStub],
) {
    for stub in cold_stubs {
        a.bind(stub.label);
        if stub.cycles_delta != 0 {
            a.add_signed_i64(R_CYCLES, R_CYCLES, stub.cycles_delta, Reg::X9);
        }
        store_ctx_u32(a, OFF_PC, stub.pc);
        if stub.use_br_target {
            a.ldr32_imm(Reg::X0, R_CTX, OFF_BR_TARGET);
            a.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
        } else {
            store_ctx_u32(a, OFF_NEXT_PC, stub.next_pc);
        }
        store_ctx_u8(a, OFF_IN_DELAY_SLOT, u8::from(stub.in_delay_slot));
        if !stub.in_delay_slot {
            store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
        }
        store_ctx_u8(a, OFF_LOAD_DELAY_REG, stub.load_delay_reg);
        store_ctx_u32(a, OFF_EXIT_REASON, stub.exit_reason);
        a.br(R_EXIT);
    }

    for stub in cop0_exit_stubs {
        a.bind(stub.label);
        a.add_signed_i64(R_CYCLES, R_CYCLES, stub.cycles_delta, Reg::X9);
        if stub.in_delay_slot {
            a.ldr32_imm(Reg::X0, R_CTX, OFF_BR_TARGET);
            a.str32_imm(Reg::X0, R_CTX, OFF_PC);
            a.add_i32(Reg::X0, Reg::X0, 4);
            a.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
        } else {
            store_ctx_u32(a, OFF_PC, stub.after_pc);
            store_ctx_u32(a, OFF_NEXT_PC, stub.after_pc.wrapping_add(4));
        }
        store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
        store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
        store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
        store_ctx_u32(a, OFF_EXIT_REASON, EXIT_LIMIT);
        a.br(R_EXIT);
    }

    for stub in smc_stubs {
        a.bind(stub.label);
        // Level-2 exact 4-byte word check (`W0 = phys`, `X28 = code_word_bitmap_ptr`).
        // If the stored word is data sharing a 64-byte line with compiled code, resume
        // immediately with zero exit or invalidation.
        a.lsr_i32(Reg::X3, Reg::X0, 8); // chunk = (phys >> 2) >> 6
        a.ldr64_reg_lsl3(Reg::X4, R_WORD_BM, Reg::X3);
        a.ubfx32(Reg::X5, Reg::X0, 2, 6); // word_bit = (phys >> 2) & 63
        a.lsrv64(Reg::X4, Reg::X4, Reg::X5);
        a.tbz(Reg::X4, 0, stub.resume);

        // Actual compiled code word overwritten; store already happened, so commit
        // any pending load from the previous instruction and exit for word invalidation.
        a.str32_imm(Reg::X0, R_CTX, OFF_SMC_PHYS);
        if stub.prev_load_reg != 0 {
            a.ldr32_imm(Reg::X9, R_CTX, OFF_LOAD_DELAY_VAL);
            a.str32_imm(Reg::X9, R_REGS, gpr_off(usize::from(stub.prev_load_reg)));
        }
        a.add_signed_i64(R_CYCLES, R_CYCLES, stub.cycles_delta, Reg::X9);
        if stub.in_delay_slot {
            a.ldr32_imm(Reg::X0, R_CTX, OFF_BR_TARGET);
            a.str32_imm(Reg::X0, R_CTX, OFF_PC);
            a.add_i32(Reg::X0, Reg::X0, 4);
            a.str32_imm(Reg::X0, R_CTX, OFF_NEXT_PC);
        } else {
            store_ctx_u32(a, OFF_PC, stub.after_pc);
            store_ctx_u32(a, OFF_NEXT_PC, stub.after_pc.wrapping_add(4));
        }
        store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
        store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
        store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
        store_ctx_u32(a, OFF_EXIT_REASON, EXIT_SMC);
        a.br(R_EXIT);
    }

    for stub in io_stubs {
        a.bind(stub.label);
        // Inline fast path for the 1 KiB IOP scratchpad (`0x1F80_0000..=0x1F80_03FF`
        // in KUSEG, KSEG0 `0x9F80_0000..=0x9F80_03FF`, and KSEG1 `0xBF80_0000..=0xBF80_03FF`),
        // avoiding any helper FFI call while never aliasing into main RAM.
        // Entry invariants: `W1 = vaddr`, `W0 = vaddr & 0x7FFF_FFFF`, `W2 = val` (for writes).
        let lbl_spad = a.new_label();
        let lbl_slow_io = a.new_label();
        a.mov_imm32(Reg::X9, SCRATCHPAD_BASE);
        a.sub_r32(Reg::X3, Reg::X0, Reg::X9);
        a.cmp_i32(Reg::X3, SCRATCHPAD_LEN as u16);
        a.b_cond(Cond::Lo, lbl_spad);
        a.mov_imm32(Reg::X9, 0xA000_0000u32 | SCRATCHPAD_BASE);
        a.sub_r32(Reg::X3, Reg::X1, Reg::X9);
        a.cmp_i32(Reg::X3, SCRATCHPAD_LEN as u16);
        a.b_cond(Cond::Hs, lbl_slow_io);

        a.bind(lbl_spad);
        a.ldr64_imm(Reg::X9, R_CTX, OFF_SCRATCHPAD_PTR);
        if stub.is_write {
            match stub.kind {
                0 => a.strb_reg(Reg::X2, Reg::X9, Reg::X3),
                1 => a.strh_reg(Reg::X2, Reg::X9, Reg::X3),
                _ => a.str32_reg(Reg::X2, Reg::X9, Reg::X3),
            }
        } else {
            match stub.kind {
                0 => a.ldrsb32_reg(Reg::X0, Reg::X9, Reg::X3),
                1 => a.ldrb_reg(Reg::X0, Reg::X9, Reg::X3),
                2 => a.ldrsh32_reg(Reg::X0, Reg::X9, Reg::X3),
                3 => a.ldrh_reg(Reg::X0, Reg::X9, Reg::X3),
                _ => a.ldr32_reg(Reg::X0, Reg::X9, Reg::X3),
            }
        }
        a.b(stub.resume);

        a.bind(lbl_slow_io);
        if stub.is_write {
            // W1 = vaddr, W2 = val
            a.mov64(Reg::X0, R_CTX);
            a.movz32(Reg::X3, stub.kind as u16, 0);
            a.add_signed_i64(Reg::X4, R_CYCLES, stub.cycles_delta, Reg::X9);
            a.ldr64_imm(Reg::X16, R_CTX, OFF_WRITE_HELPER);
            a.blr(Reg::X16);
        } else {
            // W1 = vaddr
            a.mov64(Reg::X0, R_CTX);
            a.movz32(Reg::X2, stub.kind as u16, 0);
            a.add_signed_i64(Reg::X3, R_CYCLES, stub.cycles_delta, Reg::X9);
            a.mov_imm32(Reg::X4, stub.insn_pc);
            a.ldr64_imm(Reg::X16, R_CTX, OFF_READ_HELPER);
            a.blr(Reg::X16);
        }
        // Refresh R_LIMIT = ctx.limit in case MMIO changed bus.next_event().
        a.ldr64_imm(R_LIMIT, R_CTX, OFF_LIMIT);

        let lbl_exit = a.new_label();
        a.cbnz32(Reg::X0, lbl_exit);
        if !stub.is_write {
            a.ldr32_imm(Reg::X0, R_CTX, OFF_TMP_VAL);
        }
        a.b(stub.resume);

        // Helper returned non-zero (1 = IRQ ready, 2 = SMC/DMA code page hit,
        // 3 = KSEG2 internal CPU register access -> re-execute in interpreter,
        // 4 = poll fast-forward).
        a.bind(lbl_exit);
        let lbl_kseg2 = a.new_label();
        a.cmp_i32(Reg::X0, 3);
        a.b_cond(Cond::Eq, lbl_kseg2);

        if stub.prev_load_reg != 0 && stub.prev_load_reg != stub.load_dst_reg {
            a.ldr32_imm(Reg::X9, R_CTX, OFF_LOAD_DELAY_VAL);
            a.str32_imm(Reg::X9, R_REGS, gpr_off(usize::from(stub.prev_load_reg)));
        }
        if !stub.is_write && stub.load_dst_reg != 0 {
            a.ldr32_imm(Reg::X9, R_CTX, OFF_TMP_VAL);
            a.str32_imm(Reg::X9, R_CTX, OFF_LOAD_DELAY_VAL);
            store_ctx_u8(a, OFF_LOAD_DELAY_REG, stub.load_dst_reg);
        } else {
            store_ctx_u8(a, OFF_LOAD_DELAY_REG, 0);
        }

        let lbl_ff_poll = a.new_label();
        let lbl_after_cyc = a.new_label();
        a.cmp_i32(Reg::X0, 4);
        a.b_cond(Cond::Eq, lbl_ff_poll);
        a.add_signed_i64(R_CYCLES, R_CYCLES, stub.cycles_delta, Reg::X9);
        a.b(lbl_after_cyc);
        a.bind(lbl_ff_poll);
        a.mov64(R_CYCLES, R_LIMIT);
        a.bind(lbl_after_cyc);

        if stub.in_delay_slot {
            a.ldr32_imm(Reg::X1, R_CTX, OFF_BR_TARGET);
            a.str32_imm(Reg::X1, R_CTX, OFF_PC);
            a.add_i32(Reg::X1, Reg::X1, 4);
            a.str32_imm(Reg::X1, R_CTX, OFF_NEXT_PC);
        } else {
            store_ctx_u32(a, OFF_PC, stub.after_pc);
            store_ctx_u32(a, OFF_NEXT_PC, stub.after_pc.wrapping_add(4));
        }
        store_ctx_u8(a, OFF_IN_DELAY_SLOT, 0);
        store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);

        let lbl_smc_exit = a.new_label();
        a.cmp_i32(Reg::X0, 2);
        a.b_cond(Cond::Eq, lbl_smc_exit);
        store_ctx_u32(a, OFF_EXIT_REASON, EXIT_LIMIT);
        a.br(R_EXIT);

        a.bind(lbl_smc_exit);
        store_ctx_u32(a, OFF_EXIT_REASON, EXIT_SMC);
        a.br(R_EXIT);

        // KSEG2 (e.g. `0xFFFE_0130` cache control): hand instruction to interpreter.
        a.bind(lbl_kseg2);
        if stub.cycles_before != 0 {
            a.add_signed_i64(R_CYCLES, R_CYCLES, stub.cycles_before, Reg::X9);
        }
        store_ctx_u32(a, OFF_PC, stub.insn_pc);
        if stub.in_delay_slot {
            a.ldr32_imm(Reg::X1, R_CTX, OFF_BR_TARGET);
            a.str32_imm(Reg::X1, R_CTX, OFF_NEXT_PC);
        } else {
            store_ctx_u32(a, OFF_NEXT_PC, stub.after_pc);
        }
        store_ctx_u8(a, OFF_IN_DELAY_SLOT, u8::from(stub.in_delay_slot));
        if !stub.in_delay_slot {
            store_ctx_u8(a, OFF_BRANCH_TAKEN, 0);
        }
        store_ctx_u8(a, OFF_LOAD_DELAY_REG, stub.prev_load_reg);
        store_ctx_u32(a, OFF_EXIT_REASON, EXIT_INTERP_STEP);
        a.br(R_EXIT);
    }
}

/// Returns `true` if any compiled code word on a dirty 4 KiB page actually changed in RAM.
#[inline]
unsafe fn dma_dirty_hits_compiled_words(
    ctx: &IopJitContext,
    dirty: [u64; CODE_BITMAP_WORDS],
) -> bool {
    for (word_idx, &dirty_word) in dirty.iter().enumerate() {
        let mut overlap = dirty_word & ctx.code_page_bitmap[word_idx];
        while overlap != 0 {
            let bit = overlap.trailing_zeros() as usize;
            overlap &= overlap - 1;
            let page = (word_idx << 6) | bit;
            let wb_base = page * 16;
            let page_word_base = page * WORDS_PER_PAGE;
            for chunk in 0..16 {
                // SAFETY: `code_word_bitmap_ptr` has `WORD_BITMAP_WORDS` (`512 * 16`) entries.
                let mut bits = unsafe { *ctx.code_word_bitmap_ptr.add(wb_base + chunk) };
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let w = page_word_base + ((chunk << 6) | b);
                    // SAFETY: `ram_ptr` points to 2 MiB IOP RAM and `w < RAM_WORDS`.
                    let cur = unsafe {
                        let p = ctx.ram_ptr.add(w << 2);
                        u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
                    };
                    // SAFETY: `code_word_snapshot_ptr` has `RAM_WORDS` entries.
                    let snap = unsafe { *ctx.code_word_snapshot_ptr.add(w) };
                    if cur != snap {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Zero-exit IOP read helper for KSEG1 RAM, BIOS ROM, and MMIO.
///
/// Returns `0` to stay inside the compiled block, `1` if an IRQ became ready,
/// `2` if DMA triggered by `bus.set_cycle` modified a compiled code word,
/// `3` for KSEG2 internal CPU registers (re-executed in interpreter), or
/// `4` to fast-forward a repeating status-register poll loop.
unsafe extern "C" fn jit_iop_read_helper<B: IopJitBus>(
    ctx_ptr: *mut IopJitContext,
    vaddr: u32,
    kind: u32,
    now: u64,
    insn_pc: u32,
) -> u32 {
    if vaddr >= 0xC000_0000 {
        return 3;
    }
    // SAFETY: `ctx_ptr` is uniquely borrowed for the synchronous duration of `IopJit::run_until`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.bus_ptr` points to the `B` passed into `IopJit::run_until`.
    let bus = unsafe { &mut *(ctx.bus_ptr.cast::<B>()) };
    let phys = virt_to_phys(vaddr);
    let is_mmio = bus.is_mmio(phys);
    if is_mmio {
        bus.set_cycle(now);
    }
    let val = match kind {
        0 => i32::from(bus.read8(phys) as i8) as u32,
        1 => u32::from(bus.read8(phys)),
        2 => i32::from(bus.read16(phys) as i16) as u32,
        3 => u32::from(bus.read16(phys)),
        _ => bus.read32(phys),
    };
    ctx.tmp_val = val;
    if is_mmio {
        ctx.limit = ctx.target_cycle.min(bus.next_event());
        let dirty = bus.take_dirty_ram_pages();
        if dirty != [0; CODE_BITMAP_WORDS] {
            // SAFETY: `ctx` bitmap/RAM/snapshot pointers are valid for the duration of `run_until`.
            if unsafe { dma_dirty_hits_compiled_words(ctx, dirty) } {
                for (dst, src) in ctx.dma_dirty_pages.iter_mut().zip(dirty) {
                    *dst |= src;
                }
                ctx.smc_phys = u32::MAX;
                return 2;
            }
        }
        // SAFETY: `ctx.cop0_ptr` points to `cpu.cop0` for the duration of `run_until`.
        let cop0 = unsafe { &mut *ctx.cop0_ptr };
        cop0.set_irq_pending(bus.irq_pending());
        if cop0.interrupt_ready() {
            ctx.poll_len = 0;
            ctx.poll_streak = 0;
            return 1;
        }
        if is_pollable_iop_status_reg(phys) {
            if now.saturating_sub(ctx.poll_last_cycle) > 128 {
                ctx.poll_len = 0;
                ctx.poll_streak = 0;
            }
            let len = (ctx.poll_len as usize).min(4);
            // Require both the same MMIO physical address AND the same load
            // instruction PC so straight-line code reading the same status
            // register multiple times never false-triggers poll fast-forward;
            // only an actual control-flow loop repeating a prior poll PC does.
            let found = (0..len).find(|&i| ctx.poll_phys[i] == phys && ctx.poll_pc[i] == insn_pc);
            match found {
                Some(i) if ctx.poll_val[i] == val => {
                    ctx.poll_streak = ctx.poll_streak.saturating_add(1);
                }
                _ => {
                    if found.is_none() && len < 4 {
                        ctx.poll_phys[len] = phys;
                        ctx.poll_pc[len] = insn_pc;
                        ctx.poll_val[len] = val;
                        ctx.poll_len = (len + 1) as u32;
                    } else {
                        ctx.poll_phys[0] = phys;
                        ctx.poll_pc[0] = insn_pc;
                        ctx.poll_val[0] = val;
                        ctx.poll_len = 1;
                        ctx.poll_streak = 0;
                    }
                }
            }
            ctx.poll_last_cycle = now;
            if ctx.poll_streak >= 3 && ctx.limit > now + 32 {
                ctx.poll_len = 0;
                ctx.poll_streak = 0;
                return 4;
            }
        } else {
            ctx.poll_len = 0;
            ctx.poll_streak = 0;
        }
    }
    0
}

#[inline]
const fn is_pollable_iop_status_reg(phys: u32) -> bool {
    matches!(
        phys,
        0x1F40_2005
            | 0x1F40_2008
            | 0x1F40_200A
            | 0x1F40_200B
            | 0x1F40_200F
            | 0x1F40_2017
            | 0x1F80_1070
            | 0x1F80_10F4
            | 0x1F80_1574
            | 0x1F80_826C
            | 0x1F80_8270
            | 0x1F80_8274
            | 0x1F90_0344
            | 0x1F90_0744
            | 0x1D00_0000..=0x1D00_0060
    ) || (phys >= 0x1F80_1088 && phys <= 0x1F80_10EC && (phys & 0xF) == 8)
        || (phys >= 0x1F80_1508 && phys <= 0x1F80_155C && (phys & 0xF) == 8)
}

/// Zero-exit IOP write helper for KSEG1 RAM and MMIO.
///
/// Returns `0` to stay inside the compiled block, `1` if an IRQ became ready,
/// `2` if the write (or DMA triggered by `bus.set_cycle`) hit a compiled code word,
/// or `3` for KSEG2 internal CPU registers.
unsafe extern "C" fn jit_iop_write_helper<B: IopJitBus>(
    ctx_ptr: *mut IopJitContext,
    vaddr: u32,
    val: u32,
    kind: u32,
    now: u64,
) -> u32 {
    if vaddr >= 0xC000_0000 {
        return 3;
    }
    // SAFETY: `ctx_ptr` is uniquely borrowed for the synchronous duration of `IopJit::run_until`.
    let ctx = unsafe { &mut *ctx_ptr };
    ctx.poll_len = 0;
    ctx.poll_streak = 0;
    // SAFETY: `ctx.bus_ptr` points to the `B` passed into `IopJit::run_until`.
    let bus = unsafe { &mut *(ctx.bus_ptr.cast::<B>()) };
    let phys = virt_to_phys(vaddr);
    let is_mmio = bus.is_mmio(phys);
    if is_mmio {
        bus.set_cycle(now);
    }
    match kind {
        0 => bus.write8(phys, val as u8),
        1 => bus.write16(phys, val as u16),
        _ => bus.write32(phys, val),
    }
    if phys < RAM_LEN as u32 {
        let p = (phys as usize) & (RAM_LEN - 1);
        let page = p >> 12;
        let line_bit = 1u64 << ((p >> 6) & 63);
        // SAFETY: `ctx.code_line_bitmap_ptr` points to `IopJit::code_line_bitmap` (`[u64; 512]`).
        let line_word = unsafe { *ctx.code_line_bitmap_ptr.add(page) };
        if (line_word & line_bit) != 0 {
            let w = p >> 2;
            // SAFETY: `ctx.code_word_bitmap_ptr` points to `IopJit::code_word_bitmap` (`WORD_BITMAP_WORDS`).
            let word_bits = unsafe { *ctx.code_word_bitmap_ptr.add(w >> 6) };
            if (word_bits & (1u64 << (w & 63))) != 0 {
                ctx.smc_phys = phys;
                return 2;
            }
        }
    }
    if is_mmio {
        ctx.limit = ctx.target_cycle.min(bus.next_event());
        let dirty = bus.take_dirty_ram_pages();
        if dirty != [0; CODE_BITMAP_WORDS] {
            // SAFETY: `ctx` bitmap/RAM/snapshot pointers are valid for the duration of `run_until`.
            if unsafe { dma_dirty_hits_compiled_words(ctx, dirty) } {
                for (dst, src) in ctx.dma_dirty_pages.iter_mut().zip(dirty) {
                    *dst |= src;
                }
                ctx.smc_phys = u32::MAX;
                return 2;
            }
        }
        // SAFETY: `ctx.cop0_ptr` points to `cpu.cop0` for the duration of `run_until`.
        let cop0 = unsafe { &mut *ctx.cop0_ptr };
        cop0.set_irq_pending(bus.irq_pending());
        if cop0.interrupt_ready() {
            return 1;
        }
    }
    0
}

/// Bit-exact R3000A `DIV`/`DIVU` helper invoked with zero JIT exits.
unsafe extern "C" fn jit_iop_div_helper(
    ctx_ptr: *mut IopJitContext,
    a: u32,
    b: u32,
    unsigned: u32,
    now: u64,
) {
    // SAFETY: `ctx_ptr` is uniquely borrowed for the synchronous duration of `IopJit::run_until`.
    let ctx = unsafe { &mut *ctx_ptr };
    if unsigned == 0 {
        let n = a as i32;
        let d = b as i32;
        if d == 0 {
            ctx.hi = n as u32;
            ctx.lo = if n >= 0 { 0xFFFF_FFFF } else { 1 };
        } else if n == i32::MIN && d == -1 {
            ctx.hi = 0;
            ctx.lo = 0x8000_0000;
        } else {
            ctx.lo = (n / d) as u32;
            ctx.hi = (n % d) as u32;
        }
    } else if let Some(q) = a.checked_div(b) {
        ctx.lo = q;
        ctx.hi = a % b;
    } else {
        ctx.hi = a;
        ctx.lo = 0xFFFF_FFFF;
    }
    ctx.mult_div_ready_cycle = now.wrapping_add(36);
}

#[cfg(test)]
mod tests {
    use forge_r3000::{Bus, Cpu};
    use ps2_iop::{IopCpuRunner, IopJitBus, RAM_LEN, SCRATCHPAD_BASE, SCRATCHPAD_LEN};

    use super::IopJit;

    struct TestBus {
        ram: Vec<u8>,
        scratchpad: [u8; SCRATCHPAD_LEN],
        mmio: u32,
        irq: bool,
        dirty: [u64; 8],
    }

    impl TestBus {
        fn new() -> Self {
            Self {
                ram: vec![0; RAM_LEN],
                scratchpad: [0; SCRATCHPAD_LEN],
                mmio: 0x1234_5678,
                irq: false,
                dirty: [0; 8],
            }
        }

        fn write_word(&mut self, addr: u32, val: u32) {
            let a = (addr as usize) & (RAM_LEN - 4);
            self.ram[a..a + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    impl Bus for TestBus {
        fn ram_mask(&self) -> u32 {
            (RAM_LEN - 1) as u32
        }
        fn ram_region_end(&self) -> u32 {
            RAM_LEN as u32
        }
        fn is_scratchpad(&self, phys_addr: u32) -> bool {
            (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_LEN as u32).contains(&phys_addr)
        }
        fn is_bios_rom(&self, _phys_addr: u32) -> bool {
            false
        }
        fn is_mmio(&self, phys_addr: u32) -> bool {
            phys_addr >= 0x1000_0000 && !self.is_scratchpad(phys_addr)
        }
        fn read8(&mut self, phys_addr: u32) -> u8 {
            if phys_addr < RAM_LEN as u32 {
                self.ram[phys_addr as usize]
            } else if self.is_scratchpad(phys_addr) {
                self.scratchpad[(phys_addr as usize) & (SCRATCHPAD_LEN - 1)]
            } else {
                (self.mmio >> ((phys_addr & 3) * 8)) as u8
            }
        }
        fn read16(&mut self, phys_addr: u32) -> u16 {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
            } else if self.is_scratchpad(phys_addr) {
                let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 2);
                u16::from_le_bytes([self.scratchpad[a], self.scratchpad[a + 1]])
            } else {
                (self.mmio >> ((phys_addr & 2) * 8)) as u16
            }
        }
        fn read32(&mut self, phys_addr: u32) -> u32 {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                u32::from_le_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]])
            } else if self.is_scratchpad(phys_addr) {
                let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 4);
                u32::from_le_bytes([
                    self.scratchpad[a],
                    self.scratchpad[a + 1],
                    self.scratchpad[a + 2],
                    self.scratchpad[a + 3],
                ])
            } else {
                self.mmio
            }
        }
        fn write8(&mut self, phys_addr: u32, value: u8) {
            if phys_addr < RAM_LEN as u32 {
                self.ram[phys_addr as usize] = value;
            } else if self.is_scratchpad(phys_addr) {
                self.scratchpad[(phys_addr as usize) & (SCRATCHPAD_LEN - 1)] = value;
            }
        }
        fn write16(&mut self, phys_addr: u32, value: u16) {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                self.ram[a..a + 2].copy_from_slice(&value.to_le_bytes());
            } else if self.is_scratchpad(phys_addr) {
                let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 2);
                self.scratchpad[a..a + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        fn write32(&mut self, phys_addr: u32, value: u32) {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                self.ram[a..a + 4].copy_from_slice(&value.to_le_bytes());
            } else if self.is_scratchpad(phys_addr) {
                let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 4);
                self.scratchpad[a..a + 4].copy_from_slice(&value.to_le_bytes());
            } else {
                self.mmio = value;
            }
        }
        fn irq_pending(&self) -> bool {
            self.irq
        }
    }

    impl IopJitBus for TestBus {
        fn ram_mut(&mut self) -> &mut [u8] {
            &mut self.ram
        }
        fn scratchpad_mut(&mut self) -> &mut [u8; SCRATCHPAD_LEN] {
            &mut self.scratchpad
        }
        fn has_data_read_hook(&self) -> bool {
            false
        }
        fn take_dirty_ram_pages(&mut self) -> [u64; 8] {
            let d = self.dirty;
            self.dirty = [0; 8];
            d
        }
    }

    #[test]
    fn iop_jit_matches_r3000_interpreter_on_alu_loops_load_delay_and_mmio() {
        let prog: &[u32] = &[
            0x2401_2000, // addiu $1, $0, 0x2000 (data ptr)
            0x2402_0077, // addiu $2, $0, 0x77
            0xAC22_0000, // sw    $2, 0($1)
            0x2404_0011, // addiu $4, $0, 0x11 (old $4)
            0x8C24_0000, // lw    $4, 0($1)    (load 0x77 into $4 after delay)
            0x2086_0000, // addi  $6, $4, 0    (MUST read OLD $4 = 0x11!)
            0x2087_0000, // addi  $7, $4, 0    (MUST read NEW $4 = 0x77!)
            // Load-delay cancellation:
            0x8C25_0000, // lw    $5, 0($1)
            0x2405_0099, // addiu $5, $0, 0x99 (cancels LW $5!)
            0x0000_0000, // nop
            // MMIO read/write:
            0x3C08_1F80, // lui   $8, 0x1F80
            0x8D09_1070, // lw    $9, 0x1070($8)
            0x0000_0000, // nop
            0x2529_0001, // addiu $9, $9, 1
            0xAD09_1070, // sw    $9, 0x1070($8)
            // MULT / DIV:
            0x240A_0017, // addiu $10, $0, 23
            0x240B_0005, // addiu $11, $0, 5
            0x014B_0018, // mult  $10, $11
            0x0000_6012, // mflo  $12 (115)
            0x014B_001A, // div   $10, $11
            0x0000_6812, // mflo  $13 (4)
            0x0000_7010, // mfhi  $14 (3)
            // Loop summing 1..=10:
            0x240F_000A, // addiu $15, $0, 10
            0x2410_0000, // addiu $16, $0, 0
            // loop_top (0x1060):
            0x020F_8021, // addu  $16, $16, $15
            0x25EF_FFFF, // addiu $15, $15, -1
            0x15E0_FFFD, // bne   $15, $0, -3 (back to 0x1060)
            0x0000_0000, // nop
            // done (0x1070): spin forever
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];

        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        for (i, &w) in prog.iter().enumerate() {
            let addr = 0x1000 + (i as u32) * 4;
            bus_interp.write_word(addr, w);
            bus_jit.write_word(addr, w);
        }

        let mut cpu_interp = Cpu::new();
        let mut cpu_jit = Cpu::new();
        cpu_interp.set_pc(0x1000);
        cpu_jit.set_pc(0x1000);

        let mut jit = IopJit::new().expect("IopJit::new");
        cpu_interp.run_until(&mut bus_interp, 2000);
        jit.run_until(&mut cpu_jit, &mut bus_jit, 2000);

        assert_eq!(cpu_jit.regs, cpu_interp.regs, "GPR mismatch");
        assert_eq!(cpu_jit.regs[6], 0x11, "load delay hazard must see old $4");
        assert_eq!(cpu_jit.regs[7], 0x77, "instruction after delay must see new $4");
        assert_eq!(cpu_jit.regs[5], 0x99, "load delay cancellation failed");
        assert_eq!(cpu_jit.regs[12], 115);
        assert_eq!(cpu_jit.regs[13], 4);
        assert_eq!(cpu_jit.regs[14], 3);
        assert_eq!(cpu_jit.regs[16], 55);
        assert_eq!(bus_jit.mmio, 0x1234_5679);
        assert_eq!(cpu_jit.hi, cpu_interp.hi);
        assert_eq!(cpu_jit.lo, cpu_interp.lo);
        assert!(jit.stats().blocks_compiled >= 2);
    }

    #[test]
    fn iop_jit_detects_self_modifying_code() {
        let mut bus = TestBus::new();
        bus.write_word(0x1000, 0x2402_0001);
        bus.write_word(0x1004, 0xAC03_1000);
        bus.write_word(0x1008, 0x0800_0400);
        bus.write_word(0x100C, 0x0000_0000);

        let mut cpu = Cpu::new();
        cpu.set_pc(0x1000);
        cpu.regs[3] = 0x2402_002A; // addiu $2, $0, 42

        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu, &mut bus, 100);

        assert_eq!(cpu.regs[2], 42, "SMC must recompile overwritten block");
        assert!(jit.stats().smc_hits >= 1);
    }

    #[test]
    fn same_page_and_same_64b_line_data_writes_cause_zero_smc_invalidations() {
        let prog: &[u32] = &[
            0x2401_0020, // 0x1000: addiu $1, $0, 32 (loop counter)
            0x3C03_A000, // 0x1004: lui   $3, 0xA000 (KSEG1 base)
            // loop (0x1008):
            0xAC01_1030, // 0x1008: sw    $1, 0x1030($0)  (same 64B line, KUSEG)
            0xA401_1034, // 0x100C: sh    $1, 0x1034($0)  (same 64B line, half)
            0xA001_1036, // 0x1010: sb    $1, 0x1036($0)  (same 64B line, byte)
            0xAC61_1038, // 0x1014: sw    $1, 0x1038($3)  (same 64B line, KSEG1 helper)
            0xAC01_1800, // 0x1018: sw    $1, 0x1800($0)  (same 4 KiB page)
            0x2421_FFFF, // 0x101C: addiu $1, $1, -1
            0x1420_FFF9, // 0x1020: bne   $1, $0, -7 (back to 0x1008)
            0x0000_0000, // 0x1024: nop
            // done (0x1028): spin
            0x1000_FFFF, // 0x1028: beq   $0, $0, -1
            0x0000_0000, // 0x102C: nop
        ];

        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        for (i, &w) in prog.iter().enumerate() {
            let addr = 0x1000 + (i as u32) * 4;
            bus_interp.write_word(addr, w);
            bus_jit.write_word(addr, w);
        }

        let mut cpu_interp = Cpu::new();
        let mut cpu_jit = Cpu::new();
        cpu_interp.set_pc(0x1000);
        cpu_jit.set_pc(0x1000);

        let mut jit = IopJit::new().expect("IopJit::new");
        cpu_interp.run_until(&mut bus_interp, 2000);
        jit.run_until(&mut cpu_jit, &mut bus_jit, 2000);

        assert_eq!(cpu_jit.regs, cpu_interp.regs);
        assert_eq!(bus_jit.ram[0x1030..0x103C], bus_interp.ram[0x1030..0x103C]);
        assert_eq!(bus_jit.ram[0x1800..0x1804], bus_interp.ram[0x1800..0x1804]);
        assert_eq!(jit.stats().smc_hits, 0);
        assert_eq!(jit.stats().page_invalidations, 0);
    }

    #[test]
    fn dma_dirty_page_ignores_same_page_data_and_invalidates_only_modified_block() {
        let mut bus = TestBus::new();
        bus.write_word(0x1000, 0x2402_0001);
        bus.write_word(0x1004, 0x0800_0440); // j 0x1100
        bus.write_word(0x1008, 0x0000_0000);
        bus.write_word(0x1100, 0x2463_0001);
        bus.write_word(0x1104, 0x1000_FFFF);
        bus.write_word(0x1108, 0x0000_0000);

        let mut cpu = Cpu::new();
        cpu.set_pc(0x1000);
        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu, &mut bus, 30);
        assert_eq!(cpu.regs[2], 1);
        assert_eq!(cpu.regs[3], 1);
        let blocks_after_initial = jit.stats().blocks_compiled;
        assert_eq!(blocks_after_initial, 3);

        bus.write_word(0x1010, 0xCAFE_BABE);
        bus.write_word(0x1800, 0xDEAD_BEEF);
        bus.dirty[0] |= 1u64 << 1;

        cpu.set_pc(0x1000);
        jit.run_until(&mut cpu, &mut bus, 60);
        assert_eq!(cpu.regs[2], 1);
        assert_eq!(cpu.regs[3], 2);
        assert_eq!(jit.stats().page_invalidations, 0);
        assert_eq!(jit.stats().blocks_compiled, blocks_after_initial);

        bus.write_word(0x1000, 0x2402_0077);
        bus.dirty[0] |= 1u64 << 1;

        cpu.set_pc(0x1000);
        jit.run_until(&mut cpu, &mut bus, 90);
        assert_eq!(cpu.regs[2], 0x77);
        assert_eq!(cpu.regs[3], 3);
        assert_eq!(jit.stats().page_invalidations, 1);
        assert_eq!(jit.stats().blocks_compiled, blocks_after_initial + 1);
    }

    #[test]
    fn cop0_mfc0_mtc0_sr_and_rfe_match_r3000_interpreter_in_lockstep() {
        let prog: &[u32] = &[
            0x2402_0055, // addiu $2, $0, 0x55
            0x4002_6000, // mfc0  $2, $12 (SR)
            0x0040_1821, // addu  $3, $2, $0
            0x0040_2021, // addu  $4, $2, $0
            0x2405_0011, // addiu $5, $0, 0x11
            0xAC05_2000, // sw    $5, 0x2000($0)
            0x8C06_2000, // lw    $6, 0x2000($0)
            0x4006_7800, // mfc0  $6, $15 (PRId)
            0x4007_A000, // mfc0  $7, $20
            0x0000_0000, // nop
            0x2408_0008, // addiu $8, $0, 8
            0x4009_6000, // mfc0  $9, $12
            0x0000_0000, // nop
            0x352A_0001, // ori   $10, $9, 1
            0x408A_6000, // mtc0  $10, $12
            0x314A_FFFE, // andi  $10, $10, 0xFFFE
            0x408A_6000, // mtc0  $10, $12
            0x2508_FFFF, // addiu $8, $8, -1
            0x1500_FFF8, // bne   $8, $0, -8
            0x0000_0000, // nop
            0x3C0B_0FFF, // lui   $11, 0x0FFF
            0x356B_04C0, // ori   $11, $11, 0x04C0
            0x3C0C_FFFE, // lui   $12, 0xFFFE
            0x358C_FFFF, // ori   $12, $12, 0xFFFF
            0x016C_5824, // and   $11, $11, $12
            0x408B_6000, // mtc0  $11, $12
            0x400D_6000, // mfc0  $13, $12
            0x0000_0000, // nop
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];

        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        for (i, &w) in prog.iter().enumerate() {
            let addr = 0x1000 + (i as u32) * 4;
            bus_interp.write_word(addr, w);
            bus_jit.write_word(addr, w);
        }

        let mut cpu_interp = Cpu::new();
        let mut cpu_jit = Cpu::new();
        cpu_interp.set_pc(0x8000_1000);
        cpu_jit.set_pc(0x8000_1000);
        cpu_interp.cop0.sr = 0x0000_0400;
        cpu_jit.cop0.sr = 0x0000_0400;

        let mut jit = IopJit::new().expect("IopJit::new");
        cpu_interp.run_until(&mut bus_interp, 400);
        jit.run_until(&mut cpu_jit, &mut bus_jit, 400);

        assert_eq!(cpu_jit.regs, cpu_interp.regs);
        assert_eq!(cpu_jit.cop0.sr, cpu_interp.cop0.sr);
        assert_eq!(cpu_jit.regs[3], 0x55);
        assert_eq!(cpu_jit.regs[4], 0x0400);
        assert_eq!(cpu_jit.regs[6], cpu_interp.cop0.prid);
        assert_eq!(cpu_jit.regs[7], 0);
        assert_eq!(jit.stats().interp_steps, 0);

        let handler: &[u32] = &[
            0x2694_0001, // addiu $20, $20, 1
            0x401A_7000, // mfc0  $26, $14
            0x401B_6000, // mfc0  $27, $12
            0x0000_0000, // nop
            0x337B_FBFF, // andi  $27, $27, 0xFBFF
            0x409B_6000, // mtc0  $27, $12
            0x0340_0008, // jr    $26
            0x4200_0010, // rfe
        ];
        let resume_prog: &[u32] = &[
            0x3C1F_8000, // lui   $31, 0x8000
            0x37FF_2020, // ori   $31, $31, 0x2020
            0x2404_0401, // addiu $4, $0, 0x0401
            0x03E0_0008, // jr    $31
            0x4084_6000, // mtc0  $4, $12
        ];
        for (i, &w) in handler.iter().enumerate() {
            let addr = 0x0080 + (i as u32) * 4;
            bus_interp.write_word(addr, w);
            bus_jit.write_word(addr, w);
        }
        for (i, &w) in resume_prog.iter().enumerate() {
            let addr = 0x2000 + (i as u32) * 4;
            bus_interp.write_word(addr, w);
            bus_jit.write_word(addr, w);
        }
        for bus in [&mut bus_interp, &mut bus_jit] {
            bus.write_word(0x2020, 0x2415_0099);
            bus.write_word(0x2024, 0x1000_FFFF);
            bus.write_word(0x2028, 0x0000_0000);
        }

        bus_interp.irq = true;
        bus_jit.irq = true;
        cpu_interp.cop0.sr = 0x0000_0400;
        cpu_jit.cop0.sr = 0x0000_0400;
        cpu_interp.set_pc(0x8000_2000);
        cpu_jit.set_pc(0x8000_2000);
        cpu_interp.cycles = 0;
        cpu_jit.cycles = 0;

        cpu_interp.run_until(&mut bus_interp, 200);
        jit.run_until(&mut cpu_jit, &mut bus_jit, 200);

        assert_eq!(cpu_jit.regs, cpu_interp.regs);
        assert_eq!(cpu_jit.cop0.sr, cpu_interp.cop0.sr);
        assert_eq!(cpu_jit.cop0.epc, 0x8000_2020);
        assert_eq!(cpu_jit.cop0.epc, cpu_interp.cop0.epc);
        assert_eq!(cpu_jit.regs[20], 1);
        assert_eq!(cpu_jit.regs[21], 0x99);
    }

    #[test]
    fn mtc0_setting_isc_or_kuc_exits_jit_cleanly_to_interpreter() {
        let prog: &[u32] = &[
            0x3C02_0001, // lui   $2, 0x0001 (SR_ISC)
            0x4082_6000, // mtc0  $2, $12
            0x2403_00AA, // addiu $3, $0, 0xAA
            0xAC03_2000, // sw    $3, 0x2000($0)
            0x4080_6000, // mtc0  $0, $12
            0x2404_00BB, // addiu $4, $0, 0xBB
            0xAC04_2004, // sw    $4, 0x2004($0)
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];

        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        for (i, &w) in prog.iter().enumerate() {
            let addr = 0x1000 + (i as u32) * 4;
            bus_interp.write_word(addr, w);
            bus_jit.write_word(addr, w);
        }

        let mut cpu_interp = Cpu::new();
        let mut cpu_jit = Cpu::new();
        cpu_interp.set_pc(0x8000_1000);
        cpu_jit.set_pc(0x8000_1000);

        let mut jit = IopJit::new().expect("IopJit::new");
        cpu_interp.run_until(&mut bus_interp, 200);
        jit.run_until(&mut cpu_jit, &mut bus_jit, 200);

        assert_eq!(cpu_jit.regs, cpu_interp.regs);
        assert_eq!(cpu_jit.cop0.sr, cpu_interp.cop0.sr);
        assert_eq!(bus_jit.read32(0x2000), 0);
        assert_eq!(bus_jit.read32(0x2004), 0xBB);

        let mut bus_u_interp = TestBus::new();
        let mut bus_u_jit = TestBus::new();
        for bus in [&mut bus_u_interp, &mut bus_u_jit] {
            bus.write_word(0x0080, 0x1000_FFFF);
            bus.write_word(0x0084, 0x0000_0000);
            bus.write_word(0x1000, 0x2402_0002);
            bus.write_word(0x1004, 0x4082_6000);
            bus.write_word(0x1008, 0x0000_0000);
        }
        let mut cpu_u_interp = Cpu::new();
        let mut cpu_u_jit = Cpu::new();
        cpu_u_interp.cop0.sr = 0;
        cpu_u_jit.cop0.sr = 0;
        cpu_u_interp.set_pc(0x8000_1000);
        cpu_u_jit.set_pc(0x8000_1000);

        let mut jit_u = IopJit::new().expect("IopJit::new");
        cpu_u_interp.run_until(&mut bus_u_interp, 40);
        jit_u.run_until(&mut cpu_u_jit, &mut bus_u_jit, 40);

        assert_eq!(cpu_u_jit.cop0.epc, 0x8000_1008);
        assert_eq!(cpu_u_jit.cop0.epc, cpu_u_interp.cop0.epc);
        assert_eq!(cpu_u_jit.cop0.bad_vaddr, cpu_u_interp.cop0.bad_vaddr);
        assert_eq!(cpu_u_jit.cop0.cause, cpu_u_interp.cop0.cause);
        assert_eq!(cpu_u_jit.cop0.sr, cpu_u_interp.cop0.sr);
    }

    #[test]
    fn warm_and_cold_cache_produce_identical_state_on_multi_block_poll_loop() {
        let mut bus_warm = TestBus::new();
        let mut bus_cold = TestBus::new();
        for bus in [&mut bus_warm, &mut bus_cold] {
            bus.write_word(0x1000, 0x3C01_BF80); // lui   $1, 0xBF80
            bus.write_word(0x1004, 0x0800_0408); // j     0x1020
            bus.write_word(0x1008, 0x0000_0000); // nop
            bus.write_word(0x1020, 0x8C22_1070); // lw    $2, 0x1070($1)
            bus.write_word(0x1024, 0x2484_0001); // addiu $4, $4, 1
            bus.write_word(0x1028, 0x0800_0410); // j     0x1040
            bus.write_word(0x102C, 0x0000_0000); // nop
            bus.write_word(0x1040, 0x8C23_10F4); // lw    $3, 0x10F4($1)
            bus.write_word(0x1044, 0x0800_0408); // j     0x1020
            bus.write_word(0x1048, 0x0000_0000); // nop
        }

        let mut jit_warm = IopJit::new().expect("IopJit::new");
        let mut cpu_warm = Cpu::new();
        cpu_warm.set_pc(0x8000_1000);
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, 500);
        assert!(jit_warm.stats().blocks_compiled >= 3);

        let mut jit_cold = IopJit::new().expect("IopJit::new");
        jit_cold.invalidate_all();
        let mut cpu_cold = cpu_warm.clone();

        let target = cpu_warm.cycles + 1000;
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, target);
        jit_cold.run_until(&mut cpu_cold, &mut bus_cold, target);

        assert_eq!(cpu_cold.pc, cpu_warm.pc);
        assert_eq!(cpu_cold.next_pc, cpu_warm.next_pc);
        assert_eq!(cpu_cold.cycles, cpu_warm.cycles);
        assert_eq!(cpu_cold.regs, cpu_warm.regs);
        assert_eq!(cpu_cold.load_delay, cpu_warm.load_delay);
        assert!(cpu_warm.regs[4] < 20);
    }

    #[test]
    fn straight_line_repeated_mmio_reads_do_not_trigger_poll_fast_forward() {
        let mut bus_jit = TestBus::new();
        let mut bus_interp = TestBus::new();
        for bus in [&mut bus_jit, &mut bus_interp] {
            bus.write_word(0x1000, 0x3C01_BF80); // lui   $1, 0xBF80
            bus.write_word(0x1004, 0x8C22_10F4); // lw    $2, 0x10F4($1)
            bus.write_word(0x1008, 0x8C22_10F4); // lw    $2, 0x10F4($1)
            bus.write_word(0x100C, 0x8C22_10F4); // lw    $2, 0x10F4($1)
            bus.write_word(0x1010, 0x8C22_10F4); // lw    $2, 0x10F4($1)
            bus.write_word(0x1014, 0x8C22_10F4); // lw    $2, 0x10F4($1)
            bus.write_word(0x1018, 0x8C22_10F4); // lw    $2, 0x10F4($1)
            bus.write_word(0x101C, 0x2405_0042); // addiu $5, $0, 0x42
            bus.write_word(0x1020, 0x0800_0408); // j     0x1020
            bus.write_word(0x1024, 0x0000_0000); // nop
        }

        let mut cpu_jit = Cpu::new();
        let mut cpu_interp = Cpu::new();
        cpu_jit.set_pc(0x8000_1000);
        cpu_interp.set_pc(0x8000_1000);

        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu_jit, &mut bus_jit, 200);
        cpu_interp.run_until(&mut bus_interp, 200);

        assert_eq!(cpu_jit.regs[5], 0x42);
        assert_eq!(cpu_jit.regs, cpu_interp.regs);
        assert_eq!(cpu_jit.pc, 0x8000_1020);
    }

    #[test]
    fn backward_branch_mmio_spin_loop_triggers_poll_fast_forward() {
        let mut bus = TestBus::new();
        bus.write_word(0x1000, 0x3C01_BF80); // lui   $1, 0xBF80
        bus.write_word(0x1004, 0x8C22_1070); // lw    $2, 0x1070($1)
        bus.write_word(0x1008, 0x2484_0001); // addiu $4, $4, 1
        bus.write_word(0x100C, 0x1040_FFFD); // beq   $2, $0, -3 (-> 0x1004)
        bus.write_word(0x1010, 0x0000_0000); // nop

        let mut cpu = Cpu::new();
        cpu.set_pc(0x8000_1000);
        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu, &mut bus, 1000);

        assert!(cpu.cycles >= 1000);
        assert!(cpu.regs[4] < 10);
    }

    #[test]
    fn iop_jit_scratchpad_matches_interpreter_and_never_aliases_ram() {
        let mut bus_jit = TestBus::new();
        let mut bus_interp = TestBus::new();
        for bus in [&mut bus_jit, &mut bus_interp] {
            bus.write_word(0x0000, 0xAAAA_0000);
            bus.write_word(0x0080, 0xBBBB_0080);
            bus.write_word(0x03FC, 0xCCCC_03FC);

            let prog: &[u32] = &[
                0x3C01_1F80, // lui   $1, 0x1F80  (KUSEG)
                0x3C02_9F80, // lui   $2, 0x9F80  (KSEG0)
                0x3C03_BF80, // lui   $3, 0xBF80  (KSEG1)
                0x3C04_DEAD, // lui   $4, 0xDEAD
                0x3484_BEEF, // ori   $4, $4, 0xBEEF
                0xAC24_0080, // sw    $4, 0x0080($1)
                0x8C45_0080, // lw    $5, 0x0080($2)  -> 0xDEAD_BEEF
                0x3406_80FE, // ori   $6, $0, 0x80FE
                0xA446_0102, // sh    $6, 0x0102($2)
                0x8467_0102, // lh    $7, 0x0102($3)  -> 0xFFFF_80FE
                0x9468_0102, // lhu   $8, 0x0102($3)  -> 0x0000_80FE
                0x2409_0081, // addiu $9, $0, 0x0081
                0xA069_03FF, // sb    $9, 0x03FF($3)
                0x802A_03FF, // lb    $10, 0x03FF($1) -> 0xFFFF_FF81
                0x904B_03FF, // lbu   $11, 0x03FF($2) -> 0x0000_0081
                0x3C0C_1234, // lui   $12, 0x1234
                0x358C_5678, // ori   $12, $12, 0x5678
                0xAC6C_0000, // sw    $12, 0x0000($3)
                0x8C2D_0000, // lw    $13, 0x0000($1) -> 0x1234_5678
                0x8C2E_0400, // lw    $14, 0x0400($1) -> 0x1234_5678 (TestBus.mmio)
                0x0000_0000, // nop
                0x1000_FFFF, // beq   $0, $0, -1 (spin)
                0x0000_0000, // nop
            ];
            for (i, &w) in prog.iter().enumerate() {
                bus.write_word(0x1000 + (i as u32) * 4, w);
            }
        }

        let mut cpu_jit = Cpu::new();
        let mut cpu_interp = Cpu::new();
        cpu_jit.set_pc(0x8000_1000);
        cpu_interp.set_pc(0x8000_1000);

        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu_jit, &mut bus_jit, 200);
        cpu_interp.run_until(&mut bus_interp, 200);

        assert_eq!(cpu_jit.regs, cpu_interp.regs);
        assert_eq!(cpu_jit.regs[5], 0xDEAD_BEEF);
        assert_eq!(cpu_jit.regs[7], 0xFFFF_80FE);
        assert_eq!(cpu_jit.regs[8], 0x0000_80FE);
        assert_eq!(cpu_jit.regs[10], 0xFFFF_FF81);
        assert_eq!(cpu_jit.regs[11], 0x0000_0081);
        assert_eq!(cpu_jit.regs[13], 0x1234_5678);
        assert_eq!(cpu_jit.regs[14], 0x1234_5678);
        assert_eq!(bus_jit.scratchpad, bus_interp.scratchpad);
        assert_eq!(bus_jit.ram[0x0000..0x0004], 0xAAAA_0000u32.to_le_bytes());
        assert_eq!(bus_jit.ram[0x0080..0x0084], 0xBBBB_0080u32.to_le_bytes());
        assert_eq!(bus_jit.ram[0x03FC..0x0400], 0xCCCC_03FCu32.to_le_bytes());
    }
}
