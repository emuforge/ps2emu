//! Native x86_64 dynamic recompiler for the PlayStation 2 I/O Processor
//! (MIPS R3000A).
//!
//! All `unsafe` code in `ps2-iop-jit` is isolated in this module:
//! - Entering compiled x86_64 machine code stored in `forge_jit_memory::CodeMemory`.
//! - Passing raw pointers to `Cpu::regs`, `Cpu::cop0`, 2 MiB IOP RAM, and the
//!   dispatch table that remain valid for the synchronous duration of one
//!   [`IopJit::run_until`] call.
#![allow(unsafe_code)]

use core::mem::offset_of;

use forge_jit_memory::CodeMemory;
use forge_r3000::cop0::{SR_IEC, SR_ISC, SR_KUC};
use forge_r3000::{Cop0, Cpu, virt_to_phys};
use ps2_iop::{IopCpuRunner, IopJitBus, RAM_LEN, SCRATCHPAD_BASE, SCRATCHPAD_LEN};

use crate::IopJitStats;
use crate::x64::{Asm, Cc, Label, Reg};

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

/// Shared execution state pinned in `RBP` while running compiled x86_64 code.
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
    real_limit: u64,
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
    cur_next_phys: u32,
    cur_end_phys: u32,
    in_delay_slot: u8,
    branch_taken: u8,
    load_delay_reg: u8,
    deferred_inval: u8,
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
const OFF_CUR_NEXT_PHYS: i32 = offset_of!(IopJitContext, cur_next_phys) as i32;
const OFF_CUR_END_PHYS: i32 = offset_of!(IopJitContext, cur_end_phys) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(IopJitContext, in_delay_slot) as i32;
const OFF_BRANCH_TAKEN: i32 = offset_of!(IopJitContext, branch_taken) as i32;
const OFF_LOAD_DELAY_REG: i32 = offset_of!(IopJitContext, load_delay_reg) as i32;
const OFF_DEFERRED_INVAL: i32 = offset_of!(IopJitContext, deferred_inval) as i32;
const OFF_DMA_DIRTY_PAGES: i32 = offset_of!(IopJitContext, dma_dirty_pages) as i32;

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
///
/// Uses explicit `extern "sysv64"` on both Unix and Windows x86_64 so Rust/LLVM
/// automatically preserves Win64 callee-saved registers (`RSI`, `RDI`, `XMM6..XMM15`)
/// across JIT entry and bridges Win64 shadow space inside Rust helper callbacks.
type EnterFn = unsafe extern "sysv64" fn(*mut IopJitContext, *const u8);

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
    insn_phys: u32,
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
    insn_phys: u32,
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

/// Native x86_64 dynamic recompiler for the PlayStation 2 IOP (MIPS R3000A).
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
                        self.asm.add_ri64(Reg::R13, pending_cycles);
                    }
                    self.asm.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, pending_load.unwrap_or(0));
                    self.asm.mov_mi32(Reg::Rbp, OFF_PC, cur_pc);
                    self.asm.mov_mi32(Reg::Rbp, OFF_NEXT_PC, cur_pc.wrapping_add(4));
                    self.asm.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                    self.asm.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                    self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
                    self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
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
                    ds_phys,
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
                    self.asm.add_ri64(Reg::R13, pending_cycles);
                }
                if let Some(preg) = pending_load {
                    self.asm.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, preg);
                } else {
                    self.asm.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                }
                self.asm.mov_mi32(Reg::Rbp, OFF_PC, cur_pc);
                self.asm.mov_mi32(Reg::Rbp, OFF_NEXT_PC, cur_pc.wrapping_add(4));
                self.asm.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                self.asm.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
                self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
                terminated = true;
                break;
            }

            // Flush accumulated cycle delta before MFHI/MFLO stall check.
            if is_mfhi_mflo(word) && pending_cycles != 0 {
                self.asm.add_ri64(Reg::R13, pending_cycles);
                pending_cycles = 0;
            }

            pending_load = emit_inline_insn(
                &mut self.asm,
                word,
                cur_pc,
                cur_phys,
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
                self.asm.add_ri64(Reg::R13, pending_cycles);
            }
            if let Some(preg) = pending_load {
                self.asm.mov_mi32(Reg::Rbp, OFF_PC, cur_pc);
                self.asm.mov_mi32(Reg::Rbp, OFF_NEXT_PC, cur_pc.wrapping_add(4));
                self.asm.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                self.asm.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                self.asm.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, preg);
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
                self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            } else {
                emit_chain_dispatch_const(&mut self.asm, cur_pc);
            }
        }

        // Emit out-of-line cold stubs.
        emit_cold_stubs(
            &mut self.asm,
            cur_phys,
            &cold_stubs,
            &cop0_exit_stubs,
            &io_stubs,
            &smc_stubs,
        );

        let bytes = self.asm.finish();
        self.code.align(16);
        let Some(code_ptr) = self.code.push(bytes) else {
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
        // Never mutate `cpu.icache` based on whether the JIT had compiled code on a page:
        // architectural I-cache state is serialized and must not depend on JIT cache warmth.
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

        // Preserve MMIO poll-fast-forward detector state across `EXIT_UNCOMPILED` and
        // deferred-invalidation boundary exits so warm vs cold JIT caches (e.g. after
        // savestate reload `invalidate_all`) produce bit-identical architectural state.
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
                real_limit: limit,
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
                cur_next_phys: 0,
                cur_end_phys: 0,
                in_delay_slot: 0,
                branch_taken: 0,
                load_delay_reg: 0,
                deferred_inval: 0,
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
            // `block_ptr` is valid machine code emitted into `self.code`.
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

            // Sync any DMA dirty pages or deferred SMC stores recorded during JIT execution.
            if ctx.dma_dirty_pages != [0; CODE_BITMAP_WORDS] {
                let _ = self.invalidate_dirty_pages(ctx.dma_dirty_pages, bus.ram_mut());
            }
            if ctx.deferred_inval == 2 {
                self.stats.smc_hits += 1;
            }

            let preserve_poll = ctx.exit_reason == EXIT_UNCOMPILED
                || (ctx.exit_reason == EXIT_LIMIT
                    && ctx.deferred_inval != 0
                    && cpu.cycles < ctx.real_limit);
            if preserve_poll {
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
                    if cpu.cycles < ctx.real_limit {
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

/// Emits shared `extern "sysv64"` entry, exit, and `exit_interp` trampolines
/// (portable across both Unix and Windows x86_64).
fn emit_trampolines(
    code: &mut CodeMemory,
    asm: &mut Asm,
) -> Result<(EnterFn, *const u8, *const u8), String> {
    // 1. Exit trampoline: save R13 -> ctx.cycles, restore callee-saved regs, ret.
    asm.clear();
    asm.mov_mr64(Reg::Rbp, OFF_CYCLES, Reg::R13);
    asm.add_ri64(Reg::Rsp, 8);
    asm.pop(Reg::R15);
    asm.pop(Reg::R14);
    asm.pop(Reg::R13);
    asm.pop(Reg::R12);
    asm.pop(Reg::Rbp);
    asm.pop(Reg::Rbx);
    asm.ret();
    code.align(16);
    let exit_ptr = code.push(asm.finish()).ok_or("ps2-iop-jit: exit trampoline alloc failed")?;

    // 2. Shared non-inlineable target trampoline (entered with EDI = pc).
    asm.clear();
    asm.mov_mr32(Reg::Rbp, OFF_PC, Reg::Rdi);
    asm.add_ri32(Reg::Rdi, 4);
    asm.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rdi);
    asm.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
    asm.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
    asm.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
    asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
    asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    code.align(16);
    let exit_interp_ptr =
        code.push(asm.finish()).ok_or("ps2-iop-jit: exit_interp trampoline alloc failed")?;

    // 3. Entry trampoline: RDI = ctx, RSI = block_ptr.
    asm.clear();
    asm.push(Reg::Rbx);
    asm.push(Reg::Rbp);
    asm.push(Reg::R12);
    asm.push(Reg::R13);
    asm.push(Reg::R14);
    asm.push(Reg::R15);
    asm.sub_ri64(Reg::Rsp, 8);
    asm.mov_rr64(Reg::Rbp, Reg::Rdi);
    asm.mov_rm64(Reg::Rbx, Reg::Rbp, OFF_REGS_PTR);
    asm.mov_rm64(Reg::R12, Reg::Rbp, OFF_RAM_PTR);
    asm.mov_rm64(Reg::R13, Reg::Rbp, OFF_CYCLES);
    asm.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
    asm.mov_rm64(Reg::R15, Reg::Rbp, OFF_DISPATCH_PTR);
    asm.jmp_reg(Reg::Rsi);
    code.align(16);
    let enter_ptr = code.push(asm.finish()).ok_or("ps2-iop-jit: enter trampoline alloc failed")?;

    // SAFETY: `enter_ptr` is the System V AMD64 entry trampoline just emitted into W^X `code`.
    let enter_fn: EnterFn = unsafe { core::mem::transmute(enter_ptr) };
    Ok((enter_fn, exit_ptr, exit_interp_ptr))
}

/// Emits direct block-to-block dispatch chaining for compile-time constant `target_pc`.
fn emit_chain_dispatch_const(a: &mut Asm, target_pc: u32) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();

    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);

    let slot_off = (((target_pc >> 2) & DISPATCH_MASK) << 4) as i32;
    a.cmp_mi32(Reg::R15, slot_off, target_pc);
    a.jcc(Cc::Ne, lbl_uncompiled);
    a.mov_ri32(Reg::Rdi, target_pc);
    a.jmp_mem(Reg::R15, slot_off + 8);

    a.bind(lbl_limit);
    a.mov_mi32(Reg::Rbp, OFF_PC, target_pc);
    a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, target_pc.wrapping_add(4));
    a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
    a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
    a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);

    a.bind(lbl_uncompiled);
    a.mov_mi32(Reg::Rbp, OFF_PC, target_pc);
    a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, target_pc.wrapping_add(4));
    a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
    a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
    a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_UNCOMPILED);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

/// Emits direct block-to-block dispatch chaining for `EDI = target_pc`.
fn emit_chain_dispatch(a: &mut Asm) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();

    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);

    a.mov_rr32(Reg::Rax, Reg::Rdi);
    a.shr_ri32(Reg::Rax, 2);
    a.and_ri32(Reg::Rax, DISPATCH_MASK);
    a.shl_ri64(Reg::Rax, 4);
    a.cmp_mr32_sib(Reg::R15, Reg::Rax, Reg::Rdi);
    a.jcc(Cc::Ne, lbl_uncompiled);
    a.jmp_sib(Reg::R15, Reg::Rax, 0, 8);

    a.bind(lbl_limit);
    a.mov_mr32(Reg::Rbp, OFF_PC, Reg::Rdi);
    a.add_ri32(Reg::Rdi, 4);
    a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rdi);
    a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
    a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
    a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);

    a.bind(lbl_uncompiled);
    a.mov_mr32(Reg::Rbp, OFF_PC, Reg::Rdi);
    a.add_ri32(Reg::Rdi, 4);
    a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rdi);
    a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
    a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
    a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_UNCOMPILED);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

#[inline]
fn load_gpr(a: &mut Asm, dst: Reg, gpr: usize) {
    if gpr == 0 {
        a.xor_rr32(dst, dst);
    } else {
        a.mov_rm32(dst, Reg::Rbx, gpr_off(gpr));
    }
}

/// Commits `pending_load` into `regs[preg]` unless `written_gpr == preg` (load-delay cancel).
#[inline]
fn commit_pending_load(a: &mut Asm, pending_load: Option<u8>, written_gpr: usize) {
    if let Some(preg) = pending_load
        && usize::from(preg) != written_gpr
    {
        a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_LOAD_DELAY_VAL);
        a.mov_mr32(Reg::Rbx, gpr_off(usize::from(preg)), Reg::Rdx);
    }
}

/// Emits one non-branch MIPS I instruction and returns the new `pending_load`.
#[allow(clippy::too_many_arguments)]
fn emit_inline_insn(
    a: &mut Asm,
    w: u32,
    insn_pc: u32,
    insn_phys: u32,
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
        // NOP: just commit any pending load!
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
                        load_gpr(a, Reg::Rax, rt);
                        let sa = sa_field(w);
                        if sa != 0 {
                            match f {
                                0x00 => a.shl_ri32(Reg::Rax, sa),
                                0x02 => a.shr_ri32(Reg::Rax, sa),
                                _ => a.sar_ri32(Reg::Rax, sa),
                            }
                        }
                        a.mov_mr32(Reg::Rbx, gpr_off(rd), Reg::Rax);
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x04 | 0x06 | 0x07 => {
                    // SLLV, SRLV, SRAV
                    if rd != 0 {
                        load_gpr(a, Reg::Rax, rt);
                        load_gpr(a, Reg::Rcx, rs);
                        match f {
                            0x04 => a.shl_cl32(Reg::Rax),
                            0x06 => a.shr_cl32(Reg::Rax),
                            _ => a.sar_cl32(Reg::Rax),
                        }
                        a.mov_mr32(Reg::Rbx, gpr_off(rd), Reg::Rax);
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x10 | 0x12 => {
                    // MFHI (0x10) / MFLO (0x12) — cycles_delta is already flushed to 0 when
                    // non-delay-slot; in delay slot, add cycles_delta first for exact stall.
                    if cycles_delta != 0 {
                        a.lea_mem(Reg::Rcx, Reg::R13, cycles_delta + insn_cost);
                    } else {
                        a.lea_mem(Reg::Rcx, Reg::R13, insn_cost);
                    }
                    a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_MULT_READY);
                    a.cmp_rr64(Reg::Rcx, Reg::Rax);
                    let lbl_no_stall = a.new_label();
                    a.jcc(Cc::Ae, lbl_no_stall);
                    // Advance R13 so `R13 + cycles_delta + insn_cost == mult_div_ready_cycle`.
                    a.sub_ri64(Reg::Rax, cycles_delta + insn_cost);
                    a.mov_rr64(Reg::R13, Reg::Rax);
                    a.bind(lbl_no_stall);
                    if rd != 0 {
                        let off = if f == 0x10 { OFF_HI } else { OFF_LO };
                        a.mov_rm32(Reg::Rax, Reg::Rbp, off);
                        a.mov_mr32(Reg::Rbx, gpr_off(rd), Reg::Rax);
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x11 => {
                    // MTHI
                    load_gpr(a, Reg::Rax, rs);
                    a.mov_mr32(Reg::Rbp, OFF_HI, Reg::Rax);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x13 => {
                    // MTLO
                    load_gpr(a, Reg::Rax, rs);
                    a.mov_mr32(Reg::Rbp, OFF_LO, Reg::Rax);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x18 | 0x19 => {
                    // MULT (0x18) / MULTU (0x19)
                    load_gpr(a, Reg::Rax, rs);
                    load_gpr(a, Reg::Rcx, rt);
                    // Preserve `rs` in ESI for exact R3000A operand-dependent latency.
                    a.mov_rr32(Reg::Rsi, Reg::Rax);
                    if f == 0x18 {
                        a.imul_r32(Reg::Rcx);
                    } else {
                        a.mul_r32(Reg::Rcx);
                    }
                    a.mov_mr32(Reg::Rbp, OFF_LO, Reg::Rax);
                    a.mov_mr32(Reg::Rbp, OFF_HI, Reg::Rdx);
                    // Compute exact R3000A mult latency (6 / 9 / 13 cycles).
                    if f == 0x18 {
                        a.mov_rr32(Reg::Rax, Reg::Rsi);
                        a.sar_ri32(Reg::Rax, 31);
                        a.xor_rr32(Reg::Rsi, Reg::Rax);
                    }
                    let lbl_done = a.new_label();
                    a.lea_mem(Reg::Rax, Reg::R13, cycles_delta + insn_cost + 6);
                    a.cmp_ri32(Reg::Rsi, 0x0000_0800);
                    a.jcc(Cc::B, lbl_done);
                    a.lea_mem(Reg::Rax, Reg::R13, cycles_delta + insn_cost + 9);
                    a.cmp_ri32(Reg::Rsi, 0x0010_0000);
                    a.jcc(Cc::B, lbl_done);
                    a.lea_mem(Reg::Rax, Reg::R13, cycles_delta + insn_cost + 13);
                    a.bind(lbl_done);
                    a.mov_mr64(Reg::Rbp, OFF_MULT_READY, Reg::Rax);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x1A | 0x1B => {
                    // DIV (0x1A) / DIVU (0x1B) via zero-exit helper.
                    a.mov_rr64(Reg::Rdi, Reg::Rbp);
                    load_gpr(a, Reg::Rsi, rs);
                    load_gpr(a, Reg::Rdx, rt);
                    a.mov_ri32(Reg::Rcx, u32::from(f == 0x1B));
                    a.lea_mem(Reg::R8, Reg::R13, cycles_delta + insn_cost);
                    a.call_mem(Reg::Rbp, OFF_DIV_HELPER);
                    commit_pending_load(a, pending_load, 0);
                    None
                }
                0x20 | 0x22 => {
                    // ADD (0x20) / SUB (0x22) — trap on signed 32-bit overflow.
                    load_gpr(a, Reg::Rax, rs);
                    load_gpr(a, Reg::Rcx, rt);
                    if f == 0x20 {
                        a.add_rr32(Reg::Rax, Reg::Rcx);
                    } else {
                        a.sub_rr32(Reg::Rax, Reg::Rcx);
                    }
                    let lbl_ovf = a.new_label();
                    a.jcc(Cc::O, lbl_ovf);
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
                        a.mov_mr32(Reg::Rbx, gpr_off(rd), Reg::Rax);
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x21 | 0x23 | 0x24 | 0x25 | 0x26 | 0x27 => {
                    // ADDU, SUBU, AND, OR, XOR, NOR
                    if rd != 0 {
                        load_gpr(a, Reg::Rax, rs);
                        load_gpr(a, Reg::Rcx, rt);
                        match f {
                            0x21 => a.add_rr32(Reg::Rax, Reg::Rcx),
                            0x23 => a.sub_rr32(Reg::Rax, Reg::Rcx),
                            0x24 => a.and_rr32(Reg::Rax, Reg::Rcx),
                            0x25 => a.or_rr32(Reg::Rax, Reg::Rcx),
                            0x26 => a.xor_rr32(Reg::Rax, Reg::Rcx),
                            _ => {
                                a.or_rr32(Reg::Rax, Reg::Rcx);
                                a.not_r32(Reg::Rax);
                            }
                        }
                        a.mov_mr32(Reg::Rbx, gpr_off(rd), Reg::Rax);
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                0x2A | 0x2B => {
                    // SLT (0x2A) / SLTU (0x2B)
                    if rd != 0 {
                        load_gpr(a, Reg::Rax, rs);
                        load_gpr(a, Reg::Rcx, rt);
                        a.cmp_rr32(Reg::Rax, Reg::Rcx);
                        a.setcc(if f == 0x2A { Cc::L } else { Cc::B }, Reg::Rax);
                        a.movzx_rr8_32(Reg::Rax, Reg::Rax);
                        a.mov_mr32(Reg::Rbx, gpr_off(rd), Reg::Rax);
                    }
                    commit_pending_load(a, pending_load, rd);
                    None
                }
                _ => unreachable!("non-inlineable SPECIAL funct"),
            }
        }
        0x08 => {
            // ADDI (traps on signed 32-bit overflow)
            load_gpr(a, Reg::Rax, rs);
            let imm = imm16_sext(w);
            a.add_ri32(Reg::Rax, imm);
            let lbl_ovf = a.new_label();
            a.jcc(Cc::O, lbl_ovf);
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
                a.mov_mr32(Reg::Rbx, gpr_off(rt), Reg::Rax);
            }
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x09 | 0x0C | 0x0D | 0x0E => {
            // ADDIU, ANDI, ORI, XORI
            if rt != 0 {
                load_gpr(a, Reg::Rax, rs);
                match op {
                    0x09 => {
                        let imm = imm16_sext(w);
                        if imm != 0 {
                            a.add_ri32(Reg::Rax, imm);
                        }
                    }
                    0x0C => a.and_ri32(Reg::Rax, imm16_zext(w)),
                    0x0D => {
                        let imm = imm16_zext(w);
                        if imm != 0 {
                            a.or_ri32(Reg::Rax, imm);
                        }
                    }
                    _ => {
                        let imm = imm16_zext(w);
                        if imm != 0 {
                            a.xor_ri32(Reg::Rax, imm);
                        }
                    }
                }
                a.mov_mr32(Reg::Rbx, gpr_off(rt), Reg::Rax);
            }
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x0A | 0x0B => {
            // SLTI (0x0A) / SLTIU (0x0B)
            if rt != 0 {
                load_gpr(a, Reg::Rax, rs);
                a.cmp_ri32(Reg::Rax, imm16_sext(w));
                a.setcc(if op == 0x0A { Cc::L } else { Cc::B }, Reg::Rax);
                a.movzx_rr8_32(Reg::Rax, Reg::Rax);
                a.mov_mr32(Reg::Rbx, gpr_off(rt), Reg::Rax);
            }
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x0F => {
            // LUI
            if rt != 0 {
                a.mov_mi32(Reg::Rbx, gpr_off(rt), imm16_zext(w) << 16);
            }
            commit_pending_load(a, pending_load, rt);
            None
        }
        0x10 => match rs {
            0x00 => {
                // MFC0 rt, rd (1-instruction load-delay slot in kernel mode).
                let field_off = cop0_read_offset(rd).expect("checked readable COP0 reg");
                if rt != 0 {
                    if let Some(off) = field_off {
                        a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_COP0_PTR);
                        a.mov_rm32(Reg::Rax, Reg::Rcx, off);
                    } else {
                        a.xor_rr32(Reg::Rax, Reg::Rax);
                    }
                }
                commit_pending_load(a, pending_load, rt);
                if rt != 0 {
                    a.mov_mr32(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rax);
                    Some(rt as u8)
                } else {
                    None
                }
            }
            0x04 => {
                // MTC0 rt, $12 (SR): mask with SR_WRITE_MASK, store to cop0.sr, and exit
                // cleanly only if KUc, IsC, or an already-pending interrupt becomes ready.
                debug_assert_eq!(rd, 12);
                load_gpr(a, Reg::Rax, rt);
                a.and_ri32(Reg::Rax, SR_WRITE_MASK);
                a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_COP0_PTR);
                a.mov_mr32(Reg::Rcx, OFF_COP0_SR, Reg::Rax);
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
                a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_COP0_PTR);
                a.mov_rm32(Reg::Rax, Reg::Rcx, OFF_COP0_SR);
                a.mov_rr32(Reg::Rdx, Reg::Rax);
                a.and_ri32(Reg::Rax, !0x0F);
                a.shr_ri32(Reg::Rdx, 2);
                a.and_ri32(Reg::Rdx, 0x0F);
                a.or_rr32(Reg::Rax, Reg::Rdx);
                a.mov_mr32(Reg::Rcx, OFF_COP0_SR, Reg::Rax);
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
            load_gpr(a, Reg::Rsi, rs);
            let imm = imm16_sext(w);
            if imm != 0 {
                a.add_ri32(Reg::Rsi, imm);
            }
            if align_mask != 0 {
                let lbl_unaligned = a.new_label();
                a.test_ri32(Reg::Rsi, align_mask);
                a.jcc(Cc::Ne, lbl_unaligned);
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
            a.mov_rr32(Reg::Rax, Reg::Rsi);
            a.and_ri32(Reg::Rax, 0x7FFF_FFFF);
            a.cmp_ri32(Reg::Rax, RAM_LEN as i32);
            a.jcc(Cc::Ae, lbl_io);

            match kind {
                0 => a.movsx_rm8_sib(Reg::Rax, Reg::R12, Reg::Rax),
                1 => a.movzx_rm8_sib(Reg::Rax, Reg::R12, Reg::Rax),
                2 => a.movsx_rm16_sib(Reg::Rax, Reg::R12, Reg::Rax),
                3 => a.movzx_rm16_sib(Reg::Rax, Reg::R12, Reg::Rax),
                _ => a.mov_rm32_sib(Reg::Rax, Reg::R12, Reg::Rax),
            }

            a.bind(lbl_resume);
            // Commit previous load delay unless cancelled by loading into the same GPR.
            commit_pending_load(a, pending_load, rt);
            if rt != 0 {
                a.mov_mr32(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rax);
            }

            io_stubs.push(IoStub {
                label: lbl_io,
                resume: lbl_resume,
                insn_pc,
                insn_phys,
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
            load_gpr(a, Reg::Rsi, rs);
            let imm = imm16_sext(w);
            if imm != 0 {
                a.add_ri32(Reg::Rsi, imm);
            }
            if align_mask != 0 {
                let lbl_unaligned = a.new_label();
                a.test_ri32(Reg::Rsi, align_mask);
                a.jcc(Cc::Ne, lbl_unaligned);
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
            load_gpr(a, Reg::Rdx, rt);

            let lbl_io = a.new_label();
            let lbl_resume = a.new_label();
            a.mov_rr32(Reg::Rax, Reg::Rsi);
            a.and_ri32(Reg::Rax, 0x7FFF_FFFF);
            a.cmp_ri32(Reg::Rax, RAM_LEN as i32);
            a.jcc(Cc::Ae, lbl_io);

            match kind {
                0 => a.mov_mr8_sib(Reg::R12, Reg::Rax, Reg::Rdx),
                1 => a.mov_mr16_sib(Reg::R12, Reg::Rax, Reg::Rdx),
                _ => a.mov_mr32_sib(Reg::R12, Reg::Rax, Reg::Rdx),
            }

            // 64-byte line SMC check against `code_line_bitmap` (4 KiB = 512 x u64).
            let lbl_smc = a.new_label();
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.shr_ri32(Reg::Rcx, 6);
            a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_CODE_LINE_BITMAP_PTR);
            a.bt_mr64(Reg::Rdx, 0, Reg::Rcx);
            a.jcc(Cc::B, lbl_smc);

            a.bind(lbl_resume);
            commit_pending_load(a, pending_load, 0);

            smc_stubs.push(SmcStub {
                label: lbl_smc,
                resume: lbl_resume,
                insn_phys,
                after_pc,
                cycles_delta: cycles_delta + insn_cost,
                in_delay_slot,
                prev_load_reg: prev_reg,
            });
            io_stubs.push(IoStub {
                label: lbl_io,
                resume: lbl_resume,
                insn_pc,
                insn_phys,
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

/// Emits the post-`MTC0 SR` / `RFE` status check (expects `EAX = new_sr`, `RCX = cop0_ptr`).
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
    a.test_ri32(Reg::Rax, SR_KUC | SR_ISC);
    a.jcc(Cc::Ne, lbl_exit);
    a.test_ri32(Reg::Rax, SR_IEC);
    a.jcc(Cc::E, lbl_continue);
    a.mov_rm32(Reg::Rdx, Reg::Rcx, OFF_COP0_CAUSE);
    a.and_rr32(Reg::Rax, Reg::Rdx);
    a.test_ri32(Reg::Rax, 0xFF00);
    a.jcc(Cc::Ne, lbl_exit);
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
    ds_phys: u32,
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
            a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, jump_target);
            a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 1);
            const_target = Some(jump_target);
        }
        0x03 => {
            // JAL
            a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, jump_target);
            a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 1);
            a.mov_mi32(Reg::Rbx, gpr_off(31), fallthrough);
            link_reg = 31;
            const_target = Some(jump_target);
        }
        0x00 => {
            // JR (0x08) / JALR (0x09)
            load_gpr(a, Reg::Rax, rs);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
            a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 1);
            if funct_field(br) == 0x09 {
                let rd = rd_field(br);
                if rd != 0 {
                    a.mov_mi32(Reg::Rbx, gpr_off(rd), fallthrough);
                    link_reg = rd;
                }
            }
        }
        0x04 | 0x05 => {
            // BEQ / BNE
            load_gpr(a, Reg::Rax, rs);
            load_gpr(a, Reg::Rcx, rt);
            a.cmp_rr32(Reg::Rax, Reg::Rcx);
            let cc = if op == 0x04 { Cc::E } else { Cc::Ne };
            emit_cond_br(a, cc, rel_target, fallthrough);
        }
        0x06 | 0x07 => {
            // BLEZ / BGTZ
            load_gpr(a, Reg::Rax, rs);
            a.cmp_ri32(Reg::Rax, 0);
            let cc = if op == 0x06 { Cc::Le } else { Cc::G };
            emit_cond_br(a, cc, rel_target, fallthrough);
        }
        0x01 => {
            // REGIMM: BLTZ / BGEZ / BLTZAL / BGEZAL
            let is_bgez = (rt & 1) != 0;
            let links = (rt & 0x1E) == 0x10;
            load_gpr(a, Reg::Rax, rs);
            if links {
                a.mov_mi32(Reg::Rbx, gpr_off(31), fallthrough);
                link_reg = 31;
            }
            a.cmp_ri32(Reg::Rax, 0);
            let cc = if is_bgez { Cc::Ge } else { Cc::L };
            emit_cond_br(a, cc, rel_target, fallthrough);
        }
        _ => unreachable!(),
    }

    // Commit any load delay from the instruction before the branch (cancelled if link_reg matches).
    commit_pending_load(a, pending_load, link_reg);

    let can_self_loop = rel_target == start_pc && const_target.is_none();
    let total_cycles = cycles_before_br + 2 * insn_cost;

    if ds == 0 {
        // NOP delay slot.
        a.add_ri64(Reg::R13, total_cycles);
        emit_branch_tail(a, start_pc, const_target, can_self_loop, lbl_loop_top);
    } else if !is_branch_or_jump(ds) && can_inline_non_branch(ds) {
        let ds_load = emit_inline_insn(
            a,
            ds,
            ds_pc,
            ds_phys,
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
        a.add_ri64(Reg::R13, total_cycles);
        if let Some(ds_reg) = ds_load {
            // Delay slot scheduled a load delay: exit cleanly so next insn gets exact delay.
            if let Some(target_pc) = const_target {
                a.mov_mi32(Reg::Rbp, OFF_PC, target_pc);
                a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, target_pc.wrapping_add(4));
            } else {
                a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                a.mov_mr32(Reg::Rbp, OFF_PC, Reg::Rax);
                a.add_ri32(Reg::Rax, 4);
                a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
            }
            a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
            a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
            a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, ds_reg);
            a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
            a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        } else {
            emit_branch_tail(a, start_pc, const_target, can_self_loop, lbl_loop_top);
        }
    } else {
        // Non-inlineable delay slot: branch executed, hand delay slot to interpreter.
        a.add_ri64(Reg::R13, cycles_before_br + insn_cost);
        a.mov_mi32(Reg::Rbp, OFF_PC, ds_pc);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
        a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 1);
        a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    }
}

fn emit_cond_br(a: &mut Asm, taken_cc: Cc, rel_target: u32, fallthrough: u32) {
    let lbl_taken = a.new_label();
    let lbl_done = a.new_label();
    a.jcc(taken_cc, lbl_taken);
    a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, fallthrough);
    a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
    a.jmp(lbl_done);
    a.bind(lbl_taken);
    a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, rel_target);
    a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 1);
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
    a.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_BR_TARGET);
    if can_self_loop {
        let lbl_chain = a.new_label();
        a.cmp_ri32(Reg::Rdi, start_pc as i32);
        a.jcc(Cc::Ne, lbl_chain);
        a.cmp_rr64(Reg::R13, Reg::R14);
        a.jcc(Cc::B, lbl_loop_top);
        a.bind(lbl_chain);
    }
    emit_chain_dispatch(a);
}

/// Emits all out-of-line cold stubs appended after the main block body.
fn emit_cold_stubs(
    a: &mut Asm,
    block_end_phys: u32,
    cold_stubs: &[ColdStub],
    cop0_exit_stubs: &[Cop0ExitStub],
    io_stubs: &[IoStub],
    smc_stubs: &[SmcStub],
) {
    for stub in cold_stubs {
        a.bind(stub.label);
        if stub.cycles_delta != 0 {
            a.add_ri64(Reg::R13, stub.cycles_delta);
        }
        a.mov_mi32(Reg::Rbp, OFF_PC, stub.pc);
        if stub.use_br_target {
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
            a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
        } else {
            a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, stub.next_pc);
        }
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, u8::from(stub.in_delay_slot));
        if !stub.in_delay_slot {
            a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        }
        a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, stub.load_delay_reg);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, stub.exit_reason);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    }

    for stub in cop0_exit_stubs {
        a.bind(stub.label);
        a.add_ri64(Reg::R13, stub.cycles_delta);
        if stub.in_delay_slot {
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
            a.mov_mr32(Reg::Rbp, OFF_PC, Reg::Rax);
            a.add_ri32(Reg::Rax, 4);
            a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
        } else {
            a.mov_mi32(Reg::Rbp, OFF_PC, stub.after_pc);
            a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, stub.after_pc.wrapping_add(4));
        }
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    }

    for stub in smc_stubs {
        a.bind(stub.label);
        // Level-2 exact 4-byte word check: if the stored word is data sharing a
        // 64-byte line with compiled code, resume immediately with zero exit or invalidation.
        a.mov_rr32(Reg::Rcx, Reg::Rax);
        a.shr_ri32(Reg::Rcx, 2);
        a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_CODE_WORD_BITMAP_PTR);
        a.bt_mr64(Reg::Rdx, 0, Reg::Rcx);
        a.jcc(Cc::Ae, stub.resume);

        // Only exit mid-block if the store overwrote an upcoming instruction of THIS
        // block (`[next_phys, block_end_phys)`). Stores to compiled code elsewhere defer
        // invalidation to the block's natural boundary so warm and cold caches stay identical.
        let next_phys = stub.insn_phys.wrapping_add(4);
        let can_hit_remaining = !stub.in_delay_slot && next_phys < block_end_phys;
        if can_hit_remaining {
            let lbl_immediate = a.new_label();
            a.mov_rr32(Reg::Rdx, Reg::Rax);
            a.add_ri32(Reg::Rdx, -(next_phys as i32));
            a.cmp_ri32(Reg::Rdx, (block_end_phys - next_phys) as i32);
            a.jcc(Cc::B, lbl_immediate);

            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.shr_ri32(Reg::Rcx, 12);
            a.bts_mr64(Reg::Rbp, OFF_DMA_DIRTY_PAGES, Reg::Rcx);
            a.mov_mi8(Reg::Rbp, OFF_DEFERRED_INVAL, 2);
            a.xor_rr32(Reg::R14, Reg::R14);
            a.mov_mr64(Reg::Rbp, OFF_LIMIT, Reg::R14);
            a.jmp(stub.resume);

            a.bind(lbl_immediate);
        } else {
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.shr_ri32(Reg::Rcx, 12);
            a.bts_mr64(Reg::Rbp, OFF_DMA_DIRTY_PAGES, Reg::Rcx);
            a.mov_mi8(Reg::Rbp, OFF_DEFERRED_INVAL, 2);
            a.xor_rr32(Reg::R14, Reg::R14);
            a.mov_mr64(Reg::Rbp, OFF_LIMIT, Reg::R14);
            a.jmp(stub.resume);
            continue;
        }

        // Upcoming instruction in this block was overwritten; commit any pending
        // load from the previous instruction and exit immediately for invalidation.
        a.mov_mr32(Reg::Rbp, OFF_SMC_PHYS, Reg::Rax);
        if stub.prev_load_reg != 0 {
            a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_LOAD_DELAY_VAL);
            a.mov_mr32(Reg::Rbx, gpr_off(usize::from(stub.prev_load_reg)), Reg::Rdx);
        }
        a.add_ri64(Reg::R13, stub.cycles_delta);
        a.mov_mi32(Reg::Rbp, OFF_PC, stub.after_pc);
        a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, stub.after_pc.wrapping_add(4));
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_SMC);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    }

    for stub in io_stubs {
        a.bind(stub.label);
        // Inline fast path for the 1 KiB IOP scratchpad (`0x1F80_0000..=0x1F80_03FF`
        // in KUSEG, KSEG0 `0x9F80_0000..=0x9F80_03FF`, and KSEG1 `0xBF80_0000..=0xBF80_03FF`),
        // avoiding any helper FFI call while never aliasing into main RAM.
        // Entry invariants: `ESI = vaddr`, `EAX = vaddr & 0x7FFF_FFFF`, `EDX = val` (for writes).
        let lbl_spad = a.new_label();
        let lbl_slow_io = a.new_label();
        a.mov_rr32(Reg::Rcx, Reg::Rax);
        a.add_ri32(Reg::Rcx, -(SCRATCHPAD_BASE as i32));
        a.cmp_ri32(Reg::Rcx, SCRATCHPAD_LEN as i32);
        a.jcc(Cc::B, lbl_spad);
        a.mov_rr32(Reg::Rcx, Reg::Rsi);
        a.add_ri32(Reg::Rcx, -((0xA000_0000u32 | SCRATCHPAD_BASE) as i32));
        a.cmp_ri32(Reg::Rcx, SCRATCHPAD_LEN as i32);
        a.jcc(Cc::Ae, lbl_slow_io);

        a.bind(lbl_spad);
        a.mov_rm64(Reg::R8, Reg::Rbp, OFF_SCRATCHPAD_PTR);
        if stub.is_write {
            match stub.kind {
                0 => a.mov_mr8_sib(Reg::R8, Reg::Rcx, Reg::Rdx),
                1 => a.mov_mr16_sib(Reg::R8, Reg::Rcx, Reg::Rdx),
                _ => a.mov_mr32_sib(Reg::R8, Reg::Rcx, Reg::Rdx),
            }
        } else {
            match stub.kind {
                0 => a.movsx_rm8_sib(Reg::Rax, Reg::R8, Reg::Rcx),
                1 => a.movzx_rm8_sib(Reg::Rax, Reg::R8, Reg::Rcx),
                2 => a.movsx_rm16_sib(Reg::Rax, Reg::R8, Reg::Rcx),
                3 => a.movzx_rm16_sib(Reg::Rax, Reg::R8, Reg::Rcx),
                _ => a.mov_rm32_sib(Reg::Rax, Reg::R8, Reg::Rcx),
            }
        }
        a.jmp(stub.resume);

        a.bind(lbl_slow_io);
        let next_phys =
            if stub.in_delay_slot { block_end_phys } else { stub.insn_phys.wrapping_add(4) };
        a.mov_mi32(Reg::Rbp, OFF_CUR_NEXT_PHYS, next_phys);
        a.mov_mi32(Reg::Rbp, OFF_CUR_END_PHYS, block_end_phys);
        if stub.is_write {
            // ESI = vaddr, EDX = val
            a.mov_rr64(Reg::Rdi, Reg::Rbp);
            a.mov_ri32(Reg::Rcx, stub.kind);
            a.lea_mem(Reg::R8, Reg::R13, stub.cycles_delta);
            a.call_mem(Reg::Rbp, OFF_WRITE_HELPER);
        } else {
            // ESI = vaddr
            a.mov_rr64(Reg::Rdi, Reg::Rbp);
            a.mov_ri32(Reg::Rdx, stub.kind);
            a.lea_mem(Reg::Rcx, Reg::R13, stub.cycles_delta);
            a.mov_ri32(Reg::R8, stub.insn_pc);
            a.call_mem(Reg::Rbp, OFF_READ_HELPER);
        }
        // Refresh R14 = ctx.limit in case MMIO changed bus.next_event().
        a.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);

        let lbl_exit = a.new_label();
        a.test_rr32(Reg::Rax, Reg::Rax);
        a.jcc(Cc::Ne, lbl_exit);
        if !stub.is_write {
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_TMP_VAL);
        }
        a.jmp(stub.resume);

        // Helper returned non-zero (1 = IRQ ready, 2 = SMC/DMA code page hit,
        // 3 = KSEG2 internal CPU register access -> re-execute in interpreter).
        a.bind(lbl_exit);
        let lbl_kseg2 = a.new_label();
        a.cmp_ri32(Reg::Rax, 3);
        a.jcc(Cc::E, lbl_kseg2);

        if stub.prev_load_reg != 0 && stub.prev_load_reg != stub.load_dst_reg {
            a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_LOAD_DELAY_VAL);
            a.mov_mr32(Reg::Rbx, gpr_off(usize::from(stub.prev_load_reg)), Reg::Rdx);
        }
        if !stub.is_write && stub.load_dst_reg != 0 {
            a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_TMP_VAL);
            a.mov_mr32(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rdx);
            a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, stub.load_dst_reg);
        } else {
            a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        }
        let lbl_ff_poll = a.new_label();
        let lbl_after_cyc = a.new_label();
        a.cmp_ri32(Reg::Rax, 4);
        a.jcc(Cc::E, lbl_ff_poll);
        a.add_ri64(Reg::R13, stub.cycles_delta);
        a.jmp(lbl_after_cyc);
        a.bind(lbl_ff_poll);
        a.mov_rr64(Reg::R13, Reg::R14);
        a.bind(lbl_after_cyc);
        if stub.in_delay_slot {
            a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_BR_TARGET);
            a.mov_mr32(Reg::Rbp, OFF_PC, Reg::Rdx);
            a.add_ri32(Reg::Rdx, 4);
            a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rdx);
        } else {
            a.mov_mi32(Reg::Rbp, OFF_PC, stub.after_pc);
            a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, stub.after_pc.wrapping_add(4));
        }
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        let lbl_smc_exit = a.new_label();
        a.cmp_ri32(Reg::Rax, 2);
        a.jcc(Cc::E, lbl_smc_exit);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        a.bind(lbl_smc_exit);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_SMC);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);

        // KSEG2 (e.g. `0xFFFE_0130` cache control): hand instruction to interpreter.
        a.bind(lbl_kseg2);
        if stub.cycles_before != 0 {
            a.add_ri64(Reg::R13, stub.cycles_before);
        }
        a.mov_mi32(Reg::Rbp, OFF_PC, stub.insn_pc);
        if stub.in_delay_slot {
            a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_BR_TARGET);
            a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rdx);
        } else {
            a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, stub.after_pc);
        }
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, u8::from(stub.in_delay_slot));
        if !stub.in_delay_slot {
            a.mov_mi8(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        }
        a.mov_mi8(Reg::Rbp, OFF_LOAD_DELAY_REG, stub.prev_load_reg);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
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

/// Returns `true` if any compiled code word on a dirty 4 KiB page within
/// `[range_start, range_end)` actually changed in RAM.
#[inline]
unsafe fn dma_dirty_hits_range(
    ctx: &IopJitContext,
    dirty: [u64; CODE_BITMAP_WORDS],
    range_start: u32,
    range_end: u32,
) -> bool {
    if range_start >= range_end {
        return false;
    }
    let page = (range_start as usize) >> 12;
    if ((dirty[page >> 6] >> (page & 63)) & 1) == 0 {
        return false;
    }
    let start_w = (range_start as usize) >> 2;
    let end_w = (range_end as usize) >> 2;
    for w in start_w..end_w {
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
    false
}

/// Zero-exit IOP read helper for KSEG1 RAM, BIOS ROM, and MMIO.
///
/// Returns `0` to stay inside the compiled block, `1` if an IRQ became ready,
/// `2` if DMA triggered by `bus.set_cycle` modified an upcoming instruction in
/// the current block, `3` for KSEG2 internal CPU registers, or `4` for poll fast-forward.
unsafe extern "sysv64" fn jit_iop_read_helper<B: IopJitBus>(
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
        let next_limit = ctx.target_cycle.min(bus.next_event());
        ctx.real_limit = next_limit;
        let mut need_immediate_smc = false;
        let dirty = bus.take_dirty_ram_pages();
        if dirty != [0; CODE_BITMAP_WORDS] {
            // SAFETY: `ctx` bitmap/RAM/snapshot pointers are valid for the duration of `run_until`.
            if unsafe { dma_dirty_hits_compiled_words(ctx, dirty) } {
                for (dst, src) in ctx.dma_dirty_pages.iter_mut().zip(dirty) {
                    *dst |= src;
                }
                // SAFETY: `cur_next_phys..cur_end_phys` lies within one 4 KiB page of IOP RAM.
                let hit_cur = unsafe {
                    dma_dirty_hits_range(ctx, dirty, ctx.cur_next_phys, ctx.cur_end_phys)
                };
                if hit_cur {
                    ctx.smc_phys = u32::MAX;
                    need_immediate_smc = true;
                } else {
                    ctx.deferred_inval = ctx.deferred_inval.max(1);
                }
            }
        }
        ctx.limit = if ctx.deferred_inval != 0 { 0 } else { next_limit };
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
            if ctx.poll_streak >= 3 && next_limit > now + 32 {
                ctx.poll_len = 0;
                ctx.poll_streak = 0;
                ctx.limit = next_limit;
                return 4;
            }
        } else {
            ctx.poll_len = 0;
            ctx.poll_streak = 0;
        }
        if need_immediate_smc {
            return 2;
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
/// or `2` if the write (or DMA triggered by `bus.set_cycle`) hit a compiled code page.
unsafe extern "sysv64" fn jit_iop_write_helper<B: IopJitBus>(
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
                let p_u32 = p as u32;
                if (ctx.cur_next_phys..ctx.cur_end_phys).contains(&p_u32) {
                    ctx.smc_phys = phys;
                    return 2;
                }
                ctx.dma_dirty_pages[page >> 6] |= 1u64 << (page & 63);
                ctx.deferred_inval = 2;
                ctx.limit = 0;
            }
        }
    }
    if is_mmio {
        let next_limit = ctx.target_cycle.min(bus.next_event());
        ctx.real_limit = next_limit;
        let mut need_immediate_smc = false;
        let dirty = bus.take_dirty_ram_pages();
        if dirty != [0; CODE_BITMAP_WORDS] {
            // SAFETY: `ctx` bitmap/RAM/snapshot pointers are valid for the duration of `run_until`.
            if unsafe { dma_dirty_hits_compiled_words(ctx, dirty) } {
                for (dst, src) in ctx.dma_dirty_pages.iter_mut().zip(dirty) {
                    *dst |= src;
                }
                // SAFETY: `cur_next_phys..cur_end_phys` lies within one 4 KiB page of IOP RAM.
                let hit_cur = unsafe {
                    dma_dirty_hits_range(ctx, dirty, ctx.cur_next_phys, ctx.cur_end_phys)
                };
                if hit_cur {
                    ctx.smc_phys = u32::MAX;
                    need_immediate_smc = true;
                } else {
                    ctx.deferred_inval = ctx.deferred_inval.max(1);
                }
            }
        }
        ctx.limit = if ctx.deferred_inval != 0 { 0 } else { next_limit };
        // SAFETY: `ctx.cop0_ptr` points to `cpu.cop0` for the duration of `run_until`.
        let cop0 = unsafe { &mut *ctx.cop0_ptr };
        cop0.set_irq_pending(bus.irq_pending());
        if cop0.interrupt_ready() {
            return 1;
        }
        if need_immediate_smc {
            return 2;
        }
    }
    0
}

/// Bit-exact R3000A `DIV`/`DIVU` helper invoked with zero JIT exits.
unsafe extern "sysv64" fn jit_iop_div_helper(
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
        // Program at 0x0000_1000 testing:
        // - ALU, shifts, MULT/MFLO, DIV/MFHI/MFLO
        // - MIPS I load-delay hazard: reading r4 right after LW r4 sees OLD r4,
        //   then next insn sees NEW r4
        // - Load-delay cancel: LW r5 followed immediately by ADDIU r5 keeps ADDIU
        // - MMIO read/write at 0x1F80_1070
        // - Tight countdown loop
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
        // 0x1000: addiu $2, $0, 1
        // 0x1004: sw $3, 0x1000($0)  (overwrite 0x1000 with `addiu $2, $0, 42`)
        // 0x1008: j 0x1000
        // 0x100C: nop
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
        // Code occupies 0x1000..0x102C (11 words, lines 0..=1 of page 1).
        // Data sits at 0x1030..0x103C (SAME 64-byte line 0 as 0x1000..0x102C!)
        // and 0x1800 (SAME 4 KiB page 1).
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
        assert_eq!(
            jit.stats().smc_hits,
            0,
            "data writes sharing a 64B line or 4 KiB page with code must not trap SMC"
        );
        assert_eq!(
            jit.stats().page_invalidations,
            0,
            "data writes sharing a 64B line or 4 KiB page with code must not invalidate blocks"
        );
    }

    #[test]
    fn dma_dirty_page_ignores_same_page_data_and_invalidates_only_modified_block() {
        let mut bus = TestBus::new();
        // Block A at 0x1000: addiu $2, $0, 1; j 0x1100; nop
        bus.write_word(0x1000, 0x2402_0001);
        bus.write_word(0x1004, 0x0800_0440); // j 0x1100
        bus.write_word(0x1008, 0x0000_0000);
        // Block B on SAME 4 KiB page at 0x1100: addiu $3, $3, 1; beq $0, $0, -1; nop
        bus.write_word(0x1100, 0x2463_0001);
        bus.write_word(0x1104, 0x1000_FFFF);
        bus.write_word(0x1108, 0x0000_0000);

        let mut cpu = Cpu::new();
        cpu.set_pc(0x1000);
        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu, &mut bus, 30);
        assert_eq!(cpu.regs[2], 1);
        assert_eq!(cpu.regs[3], 1);
        // Block A at 0x1000, Block B at 0x1100, and the self-spin at 0x1104.
        let blocks_after_initial = jit.stats().blocks_compiled;
        assert_eq!(blocks_after_initial, 3);

        // Simulate DMA writing data to 0x1010 (same 64B line as Block A!) and 0x1800 (same page 1).
        bus.write_word(0x1010, 0xCAFE_BABE);
        bus.write_word(0x1800, 0xDEAD_BEEF);
        bus.dirty[0] |= 1u64 << 1; // page 1 dirty

        cpu.set_pc(0x1000);
        jit.run_until(&mut cpu, &mut bus, 60);
        assert_eq!(cpu.regs[2], 1);
        assert_eq!(cpu.regs[3], 2);
        assert_eq!(
            jit.stats().page_invalidations,
            0,
            "DMA data writes on a code page must cause zero invalidations"
        );
        assert_eq!(
            jit.stats().blocks_compiled,
            blocks_after_initial,
            "untouched blocks must not be recompiled"
        );

        // Now simulate DMA modifying Block A's first word at 0x1000; Block B at 0x1100 stays intact.
        bus.write_word(0x1000, 0x2402_0077); // addiu $2, $0, 0x77
        bus.dirty[0] |= 1u64 << 1;

        cpu.set_pc(0x1000);
        jit.run_until(&mut cpu, &mut bus, 90);
        assert_eq!(cpu.regs[2], 0x77, "modified Block A must be invalidated and recompiled");
        assert_eq!(cpu.regs[3], 3);
        assert_eq!(jit.stats().page_invalidations, 1);
        assert_eq!(
            jit.stats().blocks_compiled,
            blocks_after_initial + 1,
            "only modified Block A should recompile, keeping untouched Block B compiled"
        );
    }

    #[test]
    fn cop0_mfc0_mtc0_sr_and_rfe_match_r3000_interpreter_in_lockstep() {
        // Test:
        // 1. MFC0 load-delay hazard + load-delay cancellation + upper-reg zero read
        // 2. LOADCORE-style ori+mtc0 / andi+mtc0 SR toggle loop with ZERO interp_steps
        // 3. MTC0 masking unwritable SR bits
        // 4. MTC0 enabling IEc in a JR $ra delay slot while IRQ is pending -> exact IRQ trap
        // 5. RFE in JR $k0 delay slot inside RAM exception vector 0x8000_0080
        let prog: &[u32] = &[
            // 0x1000: MFC0 load-delay hazard on SR ($12)
            0x2402_0055, // addiu $2, $0, 0x55 (old $2)
            0x4002_6000, // mfc0  $2, $12 (SR)
            0x0040_1821, // addu  $3, $2, $0 (MUST see old $2 = 0x55)
            0x0040_2021, // addu  $4, $2, $0 (MUST see new $2 = SR)
            // MFC0 load-delay cancel + PRId ($15) + upper reg ($20 -> 0)
            0x2405_0011, // addiu $5, $0, 0x11
            0xAC05_2000, // sw    $5, 0x2000($0)
            0x8C06_2000, // lw    $6, 0x2000($0)
            0x4006_7800, // mfc0  $6, $15 (PRId, cancels LW $6)
            0x4007_A000, // mfc0  $7, $20 (reads 0)
            0x0000_0000, // nop
            // LOADCORE-style SR IEc toggle loop (8 iterations, no IRQ pending)
            0x2408_0008, // addiu $8, $0, 8
            // loop (0x102C):
            0x4009_6000, // mfc0  $9, $12
            0x0000_0000, // nop
            0x352A_0001, // ori   $10, $9, 1 (set IEc)
            0x408A_6000, // mtc0  $10, $12
            0x314A_FFFE, // andi  $10, $10, 0xFFFE (clear IEc)
            0x408A_6000, // mtc0  $10, $12
            0x2508_FFFF, // addiu $8, $8, -1
            0x1500_FFF8, // bne   $8, $0, -8 (back to 0x102C)
            0x0000_0000, // nop
            // Masking unwritable SR bits (BEV=0, IM2=1, IEc=0; bits outside SR_WRITE_MASK cleared)
            0x3C0B_0FFF, // lui   $11, 0x0FFF (sets bit 27..16, incl unwritable bits 27..24, clear IsC=bit16 below)
            0x356B_04C0, // ori   $11, $11, 0x04C0 (IM2 + unwritable bits 7..6)
            0x3C0C_FFFE, // lui   $12, 0xFFFE (clear IsC=bit16)
            0x358C_FFFF, // ori   $12, $12, 0xFFFF
            0x016C_5824, // and   $11, $11, $12
            0x408B_6000, // mtc0  $11, $12
            0x400D_6000, // mfc0  $13, $12
            0x0000_0000, // nop
            // Done phase 1: spin at 0x1070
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
        // Clear BEV so later IRQ uses RAM vector 0x8000_0080.
        cpu_interp.cop0.sr = 0x0000_0400; // IM2 set, IEc=0, BEV=0
        cpu_jit.cop0.sr = 0x0000_0400;

        let mut jit = IopJit::new().expect("IopJit::new");
        cpu_interp.run_until(&mut bus_interp, 400);
        jit.run_until(&mut cpu_jit, &mut bus_jit, 400);

        assert_eq!(cpu_jit.regs, cpu_interp.regs, "COP0 phase 1 GPR mismatch");
        assert_eq!(cpu_jit.cop0.sr, cpu_interp.cop0.sr, "COP0 phase 1 SR mismatch");
        assert_eq!(cpu_jit.regs[3], 0x55, "MFC0 load-delay hazard must see old $2");
        assert_eq!(cpu_jit.regs[4], 0x0400, "instruction after MFC0 delay must see SR");
        assert_eq!(cpu_jit.regs[6], cpu_interp.cop0.prid, "MFC0 must cancel prior LW to same reg");
        assert_eq!(cpu_jit.regs[7], 0, "MFC0 upper reg 20 must read 0");
        assert_eq!(
            jit.stats().interp_steps,
            0,
            "MFC0/MTC0 SR toggles with no IRQ/KUc/IsC must execute 100% inline"
        );

        // Phase 2: CpuResumeIntr pattern (`jr $ra; mtc0 $a0, $12`) with pending IRQ + `jr $k0; rfe`
        // Exception handler at 0x8000_0080:
        //   0x0080: addiu $20, $20, 1    (count interrupts)
        //   0x0084: mfc0  $26, $14       ($k0 = EPC)
        //   0x0088: sw    $0, 0x1070($21) (not needed, clear IRQ via IM2 mask or leave IEp=0)
        //   0x0088: addiu $26, $26, 4    (skip target insn? no, clear IM2 so RFE won't re-enter)
        // Let's keep it exact: handler increments $20, reads EPC into $26, clears IM2 in SR via
        // mfc0+andi+mtc0, then `jr $26; rfe`!
        let handler: &[u32] = &[
            0x2694_0001, // 0x0080: addiu $20, $20, 1
            0x401A_7000, // 0x0084: mfc0  $26, $14 (EPC)
            0x401B_6000, // 0x0088: mfc0  $27, $12 (SR)
            0x0000_0000, // 0x008C: nop
            0x337B_FBFF, // 0x0090: andi  $27, $27, 0xFBFF (clear IM2 so RFE returns cleanly)
            0x409B_6000, // 0x0094: mtc0  $27, $12
            0x0340_0008, // 0x0098: jr    $26
            0x4200_0010, // 0x009C: rfe   (in JR delay slot!)
        ];
        // Resume-intr test at 0x2000:
        //   0x2000: lui   $31, 0x8000
        //   0x2004: ori   $31, $31, 0x2020  ($ra = 0x8000_2020)
        //   0x2008: addiu $4, $0, 0x0401    (IM2 | IEc)
        //   0x200C: jr    $31
        //   0x2010: mtc0  $4, $12           (enables IEc in delay slot -> IRQ fires at 0x8000_2020!)
        //   0x2020: addiu $21, $0, 0x99     (executed after handler returns via RFE!)
        //   0x2024: beq   $0, $0, -1
        //   0x2028: nop
        let resume_prog: &[u32] = &[
            0x3C1F_8000, // 0x2000: lui   $31, 0x8000
            0x37FF_2020, // 0x2004: ori   $31, $31, 0x2020
            0x2404_0401, // 0x2008: addiu $4, $0, 0x0401
            0x03E0_0008, // 0x200C: jr    $31
            0x4084_6000, // 0x2010: mtc0  $4, $12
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
        bus_interp.write_word(0x2020, 0x2415_0099);
        bus_interp.write_word(0x2024, 0x1000_FFFF);
        bus_interp.write_word(0x2028, 0x0000_0000);
        bus_jit.write_word(0x2020, 0x2415_0099);
        bus_jit.write_word(0x2024, 0x1000_FFFF);
        bus_jit.write_word(0x2028, 0x0000_0000);

        bus_interp.irq = true;
        bus_jit.irq = true;
        cpu_interp.cop0.sr = 0x0000_0400; // IM2, IEc=0, BEV=0
        cpu_jit.cop0.sr = 0x0000_0400;
        cpu_interp.set_pc(0x8000_2000);
        cpu_jit.set_pc(0x8000_2000);
        // Reset cycle counters to compare exact cycles too.
        cpu_interp.cycles = 0;
        cpu_jit.cycles = 0;

        cpu_interp.run_until(&mut bus_interp, 200);
        jit.run_until(&mut cpu_jit, &mut bus_jit, 200);

        assert_eq!(cpu_jit.regs, cpu_interp.regs, "IRQ/RFE phase 2 GPR mismatch");
        assert_eq!(cpu_jit.cop0.sr, cpu_interp.cop0.sr, "IRQ/RFE phase 2 SR mismatch");
        assert_eq!(cpu_jit.cop0.epc, 0x8000_2020, "IRQ EPC must be exact JR target after MTC0");
        assert_eq!(cpu_jit.cop0.epc, cpu_interp.cop0.epc);
        assert_eq!(cpu_jit.regs[20], 1, "handler must fire exactly once");
        assert_eq!(cpu_jit.regs[21], 0x99, "execution must resume at EPC after RFE");
    }

    #[test]
    fn mtc0_setting_isc_or_kuc_exits_jit_cleanly_to_interpreter() {
        // Test SR.IsC=1 (isolated cache write does not hit RAM!) and SR.KUc=1 (user-mode trap).
        let prog: &[u32] = &[
            0x3C02_0001, // 0x1000: lui   $2, 0x0001 (SR_ISC)
            0x4082_6000, // 0x1004: mtc0  $2, $12    (isolate cache -> MUST exit JIT!)
            0x2403_00AA, // 0x1008: addiu $3, $0, 0xAA
            0xAC03_2000, // 0x100C: sw    $3, 0x2000($0) (isolated write: RAM must stay 0!)
            0x4080_6000, // 0x1010: mtc0  $0, $12    (clear SR_ISC)
            0x2404_00BB, // 0x1014: addiu $4, $0, 0xBB
            0xAC04_2004, // 0x1018: sw    $4, 0x2004($0) (normal write: RAM gets 0xBB!)
            0x1000_FFFF, // 0x101C: beq   $0, $0, -1
            0x0000_0000, // 0x1020: nop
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
        assert_eq!(bus_jit.read32(0x2000), 0, "store while SR.IsC == 1 must not write to Main RAM");
        assert_eq!(bus_jit.read32(0x2000), bus_interp.read32(0x2000));
        assert_eq!(bus_jit.read32(0x2004), 0xBB);

        // Also verify SR.KUc == 1 exits JIT cleanly so user-mode fetch of 0x8000_xxxx traps AdEL.
        let mut bus_u_interp = TestBus::new();
        let mut bus_u_jit = TestBus::new();
        // 0x8000_0080 exception handler: spin
        for bus in [&mut bus_u_interp, &mut bus_u_jit] {
            bus.write_word(0x0080, 0x1000_FFFF);
            bus.write_word(0x0084, 0x0000_0000);
            // 0x8000_1000: addiu $2, $0, 2 (SR_KUC); mtc0 $2, $12; nop (must AdEL at 0x8000_1008!)
            bus.write_word(0x1000, 0x2402_0002);
            bus.write_word(0x1004, 0x4082_6000);
            bus.write_word(0x1008, 0x0000_0000);
        }
        let mut cpu_u_interp = Cpu::new();
        let mut cpu_u_jit = Cpu::new();
        cpu_u_interp.cop0.sr = 0; // BEV=0
        cpu_u_jit.cop0.sr = 0;
        cpu_u_interp.set_pc(0x8000_1000);
        cpu_u_jit.set_pc(0x8000_1000);

        let mut jit_u = IopJit::new().expect("IopJit::new");
        cpu_u_interp.run_until(&mut bus_u_interp, 40);
        jit_u.run_until(&mut cpu_u_jit, &mut bus_u_jit, 40);

        assert_eq!(
            cpu_u_jit.cop0.epc, 0x8000_1008,
            "user-mode fetch at 0x8000_1008 must trap AdEL"
        );
        assert_eq!(cpu_u_jit.cop0.epc, cpu_u_interp.cop0.epc);
        assert_eq!(cpu_u_jit.cop0.bad_vaddr, cpu_u_interp.cop0.bad_vaddr);
        assert_eq!(cpu_u_jit.cop0.cause, cpu_u_interp.cop0.cause);
        assert_eq!(cpu_u_jit.cop0.sr, cpu_u_interp.cop0.sr);
    }

    #[test]
    fn warm_and_cold_cache_produce_identical_state_on_multi_block_poll_loop() {
        // Multi-block MMIO status poll loop (models LOADCORE idle_poll -> check_vblank
        // -> check_dicr -> loop) polling two pollable IOP status registers (`0x1F80_1070`
        // and `0x1F80_10F4`) while incrementing `$4` each iteration.
        // Warm cache chains all 3 blocks without exiting; cold cache (after savestate
        // reload `invalidate_all`) exits with `EXIT_UNCOMPILED` at each new block.
        // Both must produce bit-identical `pc`, `next_pc`, `cycles`, and `regs`.
        let mut bus_warm = TestBus::new();
        let mut bus_cold = TestBus::new();
        for bus in [&mut bus_warm, &mut bus_cold] {
            // Block 0 at 0x1000: setup + jump to 0x1020
            bus.write_word(0x1000, 0x3C01_BF80); // lui   $1, 0xBF80
            bus.write_word(0x1004, 0x0800_0408); // j     0x1020
            bus.write_word(0x1008, 0x0000_0000); // nop
            // Block 1 at 0x1020: poll I_STAT (0x1F80_1070), increment $4, jump to 0x1040
            bus.write_word(0x1020, 0x8C22_1070); // lw    $2, 0x1070($1)
            bus.write_word(0x1024, 0x2484_0001); // addiu $4, $4, 1
            bus.write_word(0x1028, 0x0800_0410); // j     0x1040
            bus.write_word(0x102C, 0x0000_0000); // nop
            // Block 2 at 0x1040: poll DICR (0x1F80_10F4), jump back to 0x1020
            bus.write_word(0x1040, 0x8C23_10F4); // lw    $3, 0x10F4($1)
            bus.write_word(0x1044, 0x0800_0408); // j     0x1020
            bus.write_word(0x1048, 0x0000_0000); // nop
        }

        // Pre-warm `jit_warm` by running an initial slice, then snapshot exact CPU state.
        let mut jit_warm = IopJit::new().expect("IopJit::new");
        let mut cpu_warm = Cpu::new();
        cpu_warm.set_pc(0x8000_1000);
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, 500);
        assert!(jit_warm.stats().blocks_compiled >= 3);

        // Clone post-warmup CPU state into a freshly invalidated (cold-cache) JIT,
        // mirroring `Machine::load_all` -> `iop_jit.invalidate_all()`.
        let mut jit_cold = IopJit::new().expect("IopJit::new");
        jit_cold.invalidate_all();
        let mut cpu_cold = cpu_warm.clone();

        // Run the next slice on both warm and cold caches; poll fast-forward must trigger
        // at the exact same iteration, PC, and cycle count.
        let target = cpu_warm.cycles + 1000;
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, target);
        jit_cold.run_until(&mut cpu_cold, &mut bus_cold, target);

        assert_eq!(cpu_cold.pc, cpu_warm.pc, "PC diverged between warm and cold JIT cache");
        assert_eq!(
            cpu_cold.next_pc, cpu_warm.next_pc,
            "next_pc diverged between warm and cold JIT cache"
        );
        assert_eq!(
            cpu_cold.cycles, cpu_warm.cycles,
            "cycles diverged between warm and cold JIT cache"
        );
        assert_eq!(cpu_cold.regs, cpu_warm.regs, "GPRs diverged between warm and cold JIT cache");
        assert_eq!(
            cpu_cold.load_delay, cpu_warm.load_delay,
            "load_delay diverged between warm and cold JIT cache"
        );
        assert!(
            cpu_warm.regs[4] < 20,
            "multi-block poll loop should have triggered poll fast-forward"
        );
    }

    #[test]
    fn warm_and_cold_cache_keep_identical_icache_and_cycles_on_dma_dirty_pages() {
        let mut bus_warm = TestBus::new();
        // SYSCALL exception handler at 0x8000_0080: skip syscall and RFE.
        bus_warm.write_word(0x0080, 0x401A_7000); // mfc0  $26, $14 (EPC)
        bus_warm.write_word(0x0084, 0x0000_0000); // nop
        bus_warm.write_word(0x0088, 0x275A_0004); // addiu $26, $26, 4
        bus_warm.write_word(0x008C, 0x0340_0008); // jr    $26
        bus_warm.write_word(0x0090, 0x4200_0010); // rfe
        // Stale compiled block on page 3 (0x8000_3000) that jumps to main loop.
        bus_warm.write_word(0x3000, 0x2401_0001); // addiu $1, $0, 1
        bus_warm.write_word(0x3004, 0x0800_0800); // j     0x8000_2000
        bus_warm.write_word(0x3008, 0x0000_0000); // nop
        // Main loop at 0x8000_2000 executing SYSCALL (hits cpu.icache in slow_mode).
        bus_warm.write_word(0x2000, 0x0000_000C); // syscall
        bus_warm.write_word(0x2004, 0x2442_0001); // addiu $2, $2, 1
        bus_warm.write_word(0x2008, 0x0800_0800); // j     0x8000_2000
        bus_warm.write_word(0x200C, 0x0000_0000); // nop

        let mut cpu_warm = Cpu::new();
        cpu_warm.cop0.sr = 0; // BEV=0
        cpu_warm.icache.control = 1 << 11; // Enable IOP I-cache
        cpu_warm.set_pc(0x8000_3000);

        let mut jit_warm = IopJit::new().expect("IopJit::new");
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, 40);
        assert!(cpu_warm.regs[2] >= 1, "SYSCALL loop must execute during warmup");

        // Snapshot CPU + RAM into a freshly invalidated JIT (savestate reload).
        let mut cpu_cold = cpu_warm.clone();
        let mut bus_cold = TestBus::new();
        bus_cold.ram.copy_from_slice(&bus_warm.ram);
        let mut jit_cold = IopJit::new().expect("IopJit::new");
        jit_cold.invalidate_all();

        // Simulate external DMA modifying the stale compiled block on page 3.
        for bus in [&mut bus_warm, &mut bus_cold] {
            bus.write_word(0x3000, 0x2401_0099);
            bus.dirty[0] |= 1u64 << 3;
        }

        let target = cpu_warm.cycles + 80;
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, target);
        jit_cold.run_until(&mut cpu_cold, &mut bus_cold, target);

        assert_eq!(cpu_cold.cycles, cpu_warm.cycles, "cycles diverged via cache-dependent icache");
        assert_eq!(cpu_cold.pc, cpu_warm.pc);
        assert_eq!(cpu_cold.next_pc, cpu_warm.next_pc);
        assert_eq!(cpu_cold.regs, cpu_warm.regs);
    }

    #[test]
    fn warm_and_cold_cache_match_when_ram_store_hits_stale_compiled_code_near_limit() {
        let mut bus_warm = TestBus::new();
        // Stale compiled block at 0x8000_3000 (3 cycles -> lands at 0x8000_2000).
        bus_warm.write_word(0x3000, 0x2401_0001); // addiu $1, $0, 1
        bus_warm.write_word(0x3004, 0x0800_0800); // j     0x8000_2000
        bus_warm.write_word(0x3008, 0x0000_0000); // nop
        // Block at 0x8000_2000: RAM store hits stale compiled word at 0x3000 mid-block.
        bus_warm.write_word(0x2000, 0x2484_0001); // addiu $4, $4, 1
        bus_warm.write_word(0x2004, 0xAC04_3000); // sw    $4, 0x3000($0)
        bus_warm.write_word(0x2008, 0x24A5_0007); // addiu $5, $5, 7
        bus_warm.write_word(0x200C, 0x24C6_0003); // addiu $6, $6, 3
        bus_warm.write_word(0x2010, 0x0800_0800); // j     0x8000_2000
        bus_warm.write_word(0x2014, 0x0000_0000); // nop

        let mut cpu_warm = Cpu::new();
        cpu_warm.set_pc(0x8000_3000);
        let mut jit_warm = IopJit::new().expect("IopJit::new");
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, 3);
        assert_eq!(cpu_warm.pc, 0x8000_2000);

        let mut cpu_cold = cpu_warm.clone();
        let mut bus_cold = TestBus::new();
        bus_cold.ram.copy_from_slice(&bus_warm.ram);
        let mut jit_cold = IopJit::new().expect("IopJit::new");
        jit_cold.invalidate_all();

        // Slice limit falls right at `sw $4, 0x3000($0)` (+2 cycles inside a 6-cycle block).
        // Warm cache must defer SMC invalidation to block exit instead of splitting the block.
        let target = cpu_warm.cycles + 2;
        jit_warm.run_until(&mut cpu_warm, &mut bus_warm, target);
        jit_cold.run_until(&mut cpu_cold, &mut bus_cold, target);

        assert_eq!(cpu_cold.cycles, cpu_warm.cycles, "mid-block SMC split diverged cycles");
        assert_eq!(cpu_cold.pc, cpu_warm.pc, "mid-block SMC split diverged PC");
        assert_eq!(cpu_cold.next_pc, cpu_warm.next_pc);
        assert_eq!(cpu_cold.regs, cpu_warm.regs, "mid-block SMC split diverged GPRs");
        assert_eq!(bus_cold.ram[0x3000..0x3004], bus_warm.ram[0x3000..0x3004]);
        assert!(jit_warm.stats().smc_hits >= 1, "deferred SMC must still count and invalidate");
    }

    #[test]
    fn straight_line_repeated_mmio_reads_do_not_trigger_poll_fast_forward() {
        // Straight-line code reading the same pollable MMIO status register
        // (`0x1F80_10F4`, DICR) 6 times at distinct PCs must NOT trigger poll
        // fast-forward; it must continue executing the trailing `addiu $5, $0, 0x42`.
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
            bus.write_word(0x1020, 0x0800_0408); // j     0x1020 (spin without MMIO)
            bus.write_word(0x1024, 0x0000_0000); // nop
        }

        let mut cpu_jit = Cpu::new();
        let mut cpu_interp = Cpu::new();
        cpu_jit.set_pc(0x8000_1000);
        cpu_interp.set_pc(0x8000_1000);

        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu_jit, &mut bus_jit, 200);
        cpu_interp.run_until(&mut bus_interp, 200);

        assert_eq!(
            cpu_jit.regs[5], 0x42,
            "straight-line MMIO reads must not fast-forward past following instructions"
        );
        assert_eq!(cpu_jit.regs, cpu_interp.regs);
        assert_eq!(cpu_jit.pc, 0x8000_1020);
    }

    #[test]
    fn backward_branch_mmio_spin_loop_triggers_poll_fast_forward() {
        // Tight backward-branch busy-wait loop reading `I_STAT` (`0x1F80_1070`)
        // from the same PC must still fast-forward cleanly to the slice limit.
        let mut bus = TestBus::new();
        bus.write_word(0x1000, 0x3C01_BF80); // lui   $1, 0xBF80
        // loop at 0x1004:
        bus.write_word(0x1004, 0x8C22_1070); // lw    $2, 0x1070($1)
        bus.write_word(0x1008, 0x2484_0001); // addiu $4, $4, 1
        bus.write_word(0x100C, 0x1040_FFFD); // beq   $2, $0, -3 (-> 0x1004)
        bus.write_word(0x1010, 0x0000_0000); // nop

        let mut cpu = Cpu::new();
        cpu.set_pc(0x8000_1000);
        let mut jit = IopJit::new().expect("IopJit::new");
        jit.run_until(&mut cpu, &mut bus, 1000);

        assert!(cpu.cycles >= 1000, "should reach slice target: {}", cpu.cycles);
        assert!(
            cpu.regs[4] < 10,
            "true backward-branch spin loop should fast-forward after 4 iterations (got {})",
            cpu.regs[4]
        );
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
                // Verify 0x1F80_0400 (just past scratchpad end) falls through to MMIO.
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
