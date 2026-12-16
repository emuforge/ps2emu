//! I/O Processor (R3000A) Stage 1 boot routine, assembled deterministically
//! from Rust source (`docs/hw/bios.md`).
//!
//! Runs when `RESET` at `BFC0_0000h` observes `COP0.PRId < 0x59` (`ps2tek`,
//! "BIOS Boot Process"):
//! 1. Initializes the IOP stack in IOP RAM (`801F_FF00h`, top of 2 MB RAM).
//! 2. Installs minimal IOP exception stubs at `8000_0040h` and `8000_0080h`
//!    (`ps2tek`, "BIOS IOP EXCEPMAN") and clears `COP0.Status.BEV`.
//! 3. Signals SIF boot synchronization bits (`10000h | 20000h | 40000h`) in
//!    `SMFLG` (`BD00_0030h`; `ps2tek`, "SIF Registers", "BIOS IOP EESYNC") so
//!    the Emotion Engine boot path observes IOP readiness.
//! 4. Enters a deterministic idle wait loop.

use crate::mips::{Assembler, cop0, reg};

/// KSEG1 uncached IOP SIF `SMFLG` register (`1D00_0030h`; `ps2tek`, "SIF Registers").
const IOP_SIF_SMFLG: u32 = 0xBD00_0030;
/// KSEG1 uncached IOP `I_MASK` (`1F80_1074h`; `ps2tek`, "IOP Interrupts").
const IOP_I_MASK: u32 = 0xBF80_1074;
/// KSEG1 uncached IOP `I_CTRL` (`1F80_1078h`; `ps2tek`, "IOP Interrupts").
const IOP_I_CTRL: u32 = 0xBF80_1078;
/// Initial IOP stack top in KSEG0 IOP RAM (2 MB RAM; `ps2tek`, "Memory Map").
const IOP_STACK_TOP: u32 = 0x801F_FF00;

/// Assembles the minimal MIPS I (R3000A) exception stub installed at IOP RAM
/// `8000_0040h` and `8000_0080h` (`ps2tek`, "BIOS IOP EXCEPMAN").
fn assemble_iop_exception_stub(vec_addr: u32) -> Vec<u32> {
    let mut stub = Assembler::new(vec_addr);
    stub.mfc0(reg::K0, cop0::EPC);
    stub.nop(); // R3000A load-delay slot
    stub.addiu(reg::K0, reg::K0, 4);
    stub.jr(reg::K0);
    stub.rfe(); // branch delay slot
    stub.finish().as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// Emits the R3000A IOP Stage 1 boot sequence into `a` (at the current PC
/// inside `RESET`, `BFC0_0000h`..).
///
/// Uses strictly MIPS I (R3000A) instructions so `forge-r3000` executes every
/// instruction cleanly.
pub fn emit_iop_boot(a: &mut Assembler) {
    // Initialize IOP stack pointer.
    a.li32(reg::SP, IOP_STACK_TOP);

    // Mask IOP interrupts cleanly before installing RAM vectors.
    a.li32(reg::T0, IOP_I_CTRL);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, IOP_I_MASK);
    a.sw(reg::ZERO, reg::T0, 0);

    // Install minimal MIPS I exception stubs at IOP RAM 0000_0040h and
    // 0000_0080h (assembled via `Assembler`).
    for vec_addr in [0x8000_0040u32, 0x8000_0080u32] {
        a.li32(reg::T0, vec_addr);
        for (i, word) in assemble_iop_exception_stub(vec_addr).into_iter().enumerate() {
            let off = (i * 4) as i16;
            if word == 0 {
                a.sw(reg::ZERO, reg::T0, off);
            } else {
                a.li32(reg::T1, word);
                a.sw(reg::T1, reg::T0, off);
            }
        }
    }

    // Clear COP0.Status.BEV (bit 22) so exceptions use RAM vectors.
    a.mtc0(reg::ZERO, cop0::STATUS);
    a.nop();

    // Signal SIF boot readiness (`10000h` SIF DMA/hw, `20000h` SIFCMD, `40000h`
    // EESYNC IOP boot complete; `ps2tek`, "SIF Registers", "BIOS IOP EESYNC").
    a.li32(reg::T0, IOP_SIF_SMFLG);
    a.li32(reg::T1, 0x0007_0000);
    a.sw(reg::T1, reg::T0, 0);

    // Enter IOP idle wait loop.
    let idle = a.here();
    a.beq(reg::ZERO, reg::ZERO, idle);
    a.nop();
}
