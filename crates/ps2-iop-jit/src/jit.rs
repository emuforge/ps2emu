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
use forge_r3000::{Cop0, Cpu, virt_to_phys};
use ps2_iop::{IopCpuRunner, IopJitBus, RAM_LEN};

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
    dispatch_ptr: *const DispatchEntry,
    exit_trampoline: *const u8,
    bus_ptr: *mut (),
    cop0_ptr: *mut Cop0,
    read_helper: *const u8,
    write_helper: *const u8,
    div_helper: *const u8,
    code_line_bitmap_ptr: *const u64,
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
    poll_val: [u32; 4],
    poll_len: u32,
    poll_streak: u32,
    poll_last_cycle: u64,
    code_page_bitmap: [u64; CODE_BITMAP_WORDS],
    dma_dirty_pages: [u64; CODE_BITMAP_WORDS],
}

const OFF_REGS_PTR: i32 = offset_of!(IopJitContext, regs_ptr) as i32;
const OFF_RAM_PTR: i32 = offset_of!(IopJitContext, ram_ptr) as i32;
const OFF_DISPATCH_PTR: i32 = offset_of!(IopJitContext, dispatch_ptr) as i32;
const OFF_EXIT_TRAMPOLINE: i32 = offset_of!(IopJitContext, exit_trampoline) as i32;
const OFF_READ_HELPER: i32 = offset_of!(IopJitContext, read_helper) as i32;
const OFF_WRITE_HELPER: i32 = offset_of!(IopJitContext, write_helper) as i32;
const OFF_DIV_HELPER: i32 = offset_of!(IopJitContext, div_helper) as i32;
const OFF_CODE_LINE_BITMAP_PTR: i32 = offset_of!(IopJitContext, code_line_bitmap_ptr) as i32;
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

/// Cold stub for direct RAM stores that hit a page containing compiled code.
struct SmcStub {
    label: Label,
    after_pc: u32,
    cycles_delta: i32,
    in_delay_slot: bool,
    prev_load_reg: u8,
}

/// Native x86_64 dynamic recompiler for the PlayStation 2 IOP (MIPS R3000A).
pub struct IopJit {
    code: CodeMemory,
    enter_fn: EnterFn,
    exit_trampoline: *const u8,
    exit_interp_trampoline: *const u8,
    dispatch: Vec<DispatchEntry>,
    /// Per-4-KiB-page list of `(dispatch_slot_idx, 64_byte_line_mask_in_page)`.
    page_slots: Vec<Vec<(u32, u64)>>,
    /// 4 KiB page summary bitmap (for O(1) DMA dirty-page intersection).
    code_page_bitmap: [u64; CODE_BITMAP_WORDS],
    /// 64-byte line bitmap (`code_line_bitmap[page]` has 64 bits for the 64 lines of `page`).
    code_line_bitmap: Box<[u64; RAM_PAGES]>,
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

    /// Invalidates compiled blocks whose 4 KiB page overlaps `dirty_pages`.
    fn invalidate_dirty_pages(&mut self, dirty_pages: [u64; CODE_BITMAP_WORDS]) -> bool {
        let mut invalidated_any = false;
        for (word_idx, &dirty_word) in dirty_pages.iter().enumerate() {
            let mut overlap = dirty_word & self.code_page_bitmap[word_idx];
            if overlap == 0 {
                continue;
            }
            self.code_page_bitmap[word_idx] &= !overlap;
            while overlap != 0 {
                let bit = overlap.trailing_zeros() as usize;
                overlap &= overlap - 1;
                let page = (word_idx << 6) | bit;
                self.invalidate_page_slots(page);
                invalidated_any = true;
            }
        }
        invalidated_any
    }

    /// Invalidates all dispatch entries overlapping the 64-byte line containing `phys`.
    fn invalidate_line(&mut self, phys: u32) -> bool {
        let p = (phys as usize) & (RAM_LEN - 1);
        let page = p >> 12;
        let line_bit = 1u64 << ((p >> 6) & 63);
        if (self.code_line_bitmap[page] & line_bit) == 0 {
            return false;
        }
        let mut remaining_mask = 0u64;
        self.page_slots[page].retain(|&(slot, mask)| {
            if (mask & line_bit) != 0 {
                let idx = slot as usize;
                if self.dispatch[idx].page == page as u32 {
                    self.dispatch[idx] = DispatchEntry::default();
                }
                false
            } else {
                remaining_mask |= mask;
                true
            }
        });
        self.code_line_bitmap[page] = remaining_mask;
        if remaining_mask == 0 {
            self.code_page_bitmap[page >> 6] &= !(1u64 << (page & 63));
        }
        self.stats.page_invalidations += 1;
        true
    }

    fn invalidate_page_slots(&mut self, page: usize) {
        for &(slot, _) in &self.page_slots[page] {
            let idx = slot as usize;
            if self.dispatch[idx].page == page as u32 {
                self.dispatch[idx] = DispatchEntry::default();
            }
        }
        self.page_slots[page].clear();
        self.code_line_bitmap[page] = 0;
        self.stats.page_invalidations += 1;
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

        let first_word = read_ram_u32(ram, phys_pc);
        if !can_inline_non_branch(first_word) && !is_branch_or_jump(first_word) {
            let line_mask = 1u64 << (((phys_pc as usize) >> 6) & 63);
            self.dispatch[slot_idx] = DispatchEntry {
                pc: start_pc,
                page: page as u32,
                code: self.exit_interp_trampoline,
            };
            self.code_page_bitmap[page >> 6] |= 1u64 << (page & 63);
            self.code_line_bitmap[page] |= line_mask;
            self.page_slots[page].push((slot_idx as u32, line_mask));
            return self.exit_interp_trampoline;
        }

        self.asm.clear();
        let lbl_loop_top = self.asm.new_label();
        self.asm.bind(lbl_loop_top);

        let mut cold_stubs: Vec<ColdStub> = Vec::new();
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
                        let line_mask = 1u64 << (((phys_pc as usize) >> 6) & 63);
                        self.dispatch[slot_idx] = DispatchEntry {
                            pc: start_pc,
                            page: page as u32,
                            code: self.exit_interp_trampoline,
                        };
                        self.code_page_bitmap[page >> 6] |= 1u64 << (page & 63);
                        self.code_line_bitmap[page] |= line_mask;
                        self.page_slots[page].push((slot_idx as u32, line_mask));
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
                    start_pc,
                    insn_cost,
                    pending_cycles,
                    pending_load,
                    lbl_loop_top,
                    &mut cold_stubs,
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
                cur_pc.wrapping_add(4),
                insn_cost,
                pending_cycles,
                false,
                pending_load,
                &mut cold_stubs,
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
        emit_cold_stubs(&mut self.asm, &cold_stubs, &io_stubs, &smc_stubs);

        let bytes = self.asm.finish();
        self.code.align(16);
        let Some(code_ptr) = self.code.push(bytes) else {
            self.invalidate_all();
            return self.exit_interp_trampoline;
        };

        let start_line = ((phys_pc as usize) >> 6) & 63;
        let end_line = (((cur_phys.saturating_sub(1).max(phys_pc)) as usize) >> 6) & 63;
        let mut line_mask = 0u64;
        for l in start_line..=end_line {
            line_mask |= 1u64 << l;
        }
        self.dispatch[slot_idx] = DispatchEntry { pc: start_pc, page: page as u32, code: code_ptr };
        self.code_page_bitmap[page >> 6] |= 1u64 << (page & 63);
        self.code_line_bitmap[page] |= line_mask;
        self.page_slots[page].push((slot_idx as u32, line_mask));
        self.stats.blocks_compiled += 1;
        code_ptr
    }
}

impl IopCpuRunner for IopJit {
    fn run_until<B: IopJitBus>(&mut self, cpu: &mut Cpu, bus: &mut B, target_cycle: u64) {
        // Sync externally modified IOP RAM pages (DMA, EE writes, reset, savestate load).
        let dirty = bus.take_dirty_ram_pages();
        if dirty != [0; CODE_BITMAP_WORDS] && self.invalidate_dirty_pages(dirty) {
            cpu.icache.reset();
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

        while cpu.cycles < limit {
            cpu.cop0.set_irq_pending(bus.irq_pending());
            let slow_mode = cpu.cop0.interrupt_ready()
                || cpu.cop0.in_user_mode()
                || cpu.cop0.cache_isolated()
                || cpu.in_delay_slot
                || cpu.load_delay.0 != 0
                || translate_fetch_ram(cpu.pc).is_none();

            if slow_mode {
                cpu.step(bus);
                self.stats.interp_steps += 1;
                let dirty = bus.take_dirty_ram_pages();
                if dirty != [0; CODE_BITMAP_WORDS] && self.invalidate_dirty_pages(dirty) {
                    cpu.icache.reset();
                }
                limit = target_cycle.min(bus.next_event());
                continue;
            }

            let block_ptr = {
                let ram = bus.ram_mut();
                self.get_or_compile(ram, cpu.pc)
            };
            if block_ptr == self.exit_interp_trampoline {
                cpu.step(bus);
                self.stats.interp_steps += 1;
                let dirty = bus.take_dirty_ram_pages();
                if dirty != [0; CODE_BITMAP_WORDS] && self.invalidate_dirty_pages(dirty) {
                    cpu.icache.reset();
                }
                limit = target_cycle.min(bus.next_event());
                continue;
            }

            let ram_ptr = bus.ram_mut().as_mut_ptr();
            let mut ctx = IopJitContext {
                regs_ptr: cpu.regs.as_mut_ptr(),
                ram_ptr,
                dispatch_ptr: self.dispatch.as_ptr(),
                exit_trampoline: self.exit_trampoline,
                bus_ptr: core::ptr::from_mut(bus).cast::<()>(),
                cop0_ptr: core::ptr::from_mut(&mut cpu.cop0),
                read_helper: jit_iop_read_helper::<B> as *const () as *const u8,
                write_helper: jit_iop_write_helper::<B> as *const () as *const u8,
                div_helper: jit_iop_div_helper as *const () as *const u8,
                code_line_bitmap_ptr: self.code_line_bitmap.as_ptr(),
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
                poll_phys: [0; 4],
                poll_val: [0; 4],
                poll_len: 0,
                poll_streak: 0,
                poll_last_cycle: 0,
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

            // Sync any DMA dirty pages recorded inside MMIO helpers.
            if ctx.dma_dirty_pages != [0; CODE_BITMAP_WORDS]
                && self.invalidate_dirty_pages(ctx.dma_dirty_pages)
            {
                cpu.icache.reset();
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
                    if self.invalidate_line(ctx.smc_phys) {
                        cpu.icache.reset();
                    }
                }
                _ => {}
            }

            let dirty = bus.take_dirty_ram_pages();
            if dirty != [0; CODE_BITMAP_WORDS] && self.invalidate_dirty_pages(dirty) {
                cpu.icache.reset();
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
        // LB, LH, LW, LBU, LHU
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 => true,
        // SB, SH, SW
        0x28 | 0x29 | 0x2B => true,
        _ => false,
    }
}

/// Emits shared System V AMD64 entry, exit, and `exit_interp` trampolines.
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
    after_pc: u32,
    insn_cost: i32,
    cycles_delta: i32,
    in_delay_slot: bool,
    pending_load: Option<u8>,
    cold_stubs: &mut Vec<ColdStub>,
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
            fallthrough, // overridden by `use_br_target` on delay-slot stubs
            insn_cost,
            cycles_before_br + insn_cost,
            true,
            None,
            cold_stubs,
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
    cold_stubs: &[ColdStub],
    io_stubs: &[IoStub],
    smc_stubs: &[SmcStub],
) {
    for stub in cold_stubs {
        a.bind(stub.label);
        if stub.cycles_delta != 0 {
            let lbl_ff_poll = a.new_label();
            let lbl_after_cyc = a.new_label();
            a.cmp_ri32(Reg::Rax, 4);
            a.jcc(Cc::E, lbl_ff_poll);
            a.add_ri64(Reg::R13, stub.cycles_delta);
            a.jmp(lbl_after_cyc);
            a.bind(lbl_ff_poll);
            a.mov_rr64(Reg::R13, Reg::R14);
            a.bind(lbl_after_cyc);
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

    for stub in smc_stubs {
        // Direct RAM store wrote to a compiled code page; store already happened,
        // so commit any pending load from the previous instruction and exit cleanly.
        a.bind(stub.label);
        a.mov_mr32(Reg::Rbp, OFF_SMC_PHYS, Reg::Rax);
        if stub.prev_load_reg != 0 {
            a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_LOAD_DELAY_VAL);
            a.mov_mr32(Reg::Rbx, gpr_off(usize::from(stub.prev_load_reg)), Reg::Rdx);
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
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_SMC);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    }

    for stub in io_stubs {
        a.bind(stub.label);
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

/// Zero-exit IOP read helper for KSEG1 RAM, BIOS ROM, and MMIO.
///
/// Returns `0` to stay inside the compiled block, `1` if an IRQ became ready,
/// `2` if DMA triggered by `bus.set_cycle` wrote to a compiled code page, or
/// `3` for KSEG2 internal CPU registers (re-executed in interpreter).
unsafe extern "C" fn jit_iop_read_helper<B: IopJitBus>(
    ctx_ptr: *mut IopJitContext,
    vaddr: u32,
    kind: u32,
    now: u64,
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
            let mut hit_code = false;
            for i in 0..CODE_BITMAP_WORDS {
                ctx.dma_dirty_pages[i] |= dirty[i];
                if (dirty[i] & ctx.code_page_bitmap[i]) != 0 {
                    hit_code = true;
                }
            }
            if hit_code {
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
            let found = ctx.poll_phys[..len].iter().position(|&p| p == phys);
            match found {
                Some(i) if ctx.poll_val[i] == val => {
                    ctx.poll_streak = ctx.poll_streak.saturating_add(1);
                }
                _ => {
                    if found.is_none() && len < 4 {
                        ctx.poll_phys[len] = phys;
                        ctx.poll_val[len] = val;
                        ctx.poll_len = (len + 1) as u32;
                    } else {
                        ctx.poll_phys[0] = phys;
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
/// or `2` if the write (or DMA triggered by `bus.set_cycle`) hit a compiled code page.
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
            ctx.smc_phys = phys;
            return 2;
        }
    }
    if is_mmio {
        ctx.limit = ctx.target_cycle.min(bus.next_event());
        let dirty = bus.take_dirty_ram_pages();
        if dirty != [0; CODE_BITMAP_WORDS] {
            let mut hit_code = false;
            for i in 0..CODE_BITMAP_WORDS {
                ctx.dma_dirty_pages[i] |= dirty[i];
                if (dirty[i] & ctx.code_page_bitmap[i]) != 0 {
                    hit_code = true;
                }
            }
            if hit_code {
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
    use ps2_iop::{IopCpuRunner, IopJitBus, RAM_LEN};

    use super::IopJit;

    struct TestBus {
        ram: Vec<u8>,
        mmio: u32,
        irq: bool,
        dirty: [u64; 8],
    }

    impl TestBus {
        fn new() -> Self {
            Self { ram: vec![0; RAM_LEN], mmio: 0x1234_5678, irq: false, dirty: [0; 8] }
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
        fn is_scratchpad(&self, _phys_addr: u32) -> bool {
            false
        }
        fn is_bios_rom(&self, _phys_addr: u32) -> bool {
            false
        }
        fn is_mmio(&self, phys_addr: u32) -> bool {
            phys_addr >= 0x1000_0000
        }
        fn read8(&mut self, phys_addr: u32) -> u8 {
            if phys_addr < RAM_LEN as u32 {
                self.ram[phys_addr as usize]
            } else {
                (self.mmio >> ((phys_addr & 3) * 8)) as u8
            }
        }
        fn read16(&mut self, phys_addr: u32) -> u16 {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
            } else {
                (self.mmio >> ((phys_addr & 2) * 8)) as u16
            }
        }
        fn read32(&mut self, phys_addr: u32) -> u32 {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                u32::from_le_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]])
            } else {
                self.mmio
            }
        }
        fn write8(&mut self, phys_addr: u32, value: u8) {
            if phys_addr < RAM_LEN as u32 {
                self.ram[phys_addr as usize] = value;
            }
        }
        fn write16(&mut self, phys_addr: u32, value: u16) {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                self.ram[a..a + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        fn write32(&mut self, phys_addr: u32, value: u32) {
            if phys_addr < RAM_LEN as u32 {
                let a = phys_addr as usize;
                self.ram[a..a + 4].copy_from_slice(&value.to_le_bytes());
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
}
