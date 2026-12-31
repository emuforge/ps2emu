//! Relocatable ELF32 MIPS I IRX builder, MIPS relocation engine, `SYSMEM`
//! allocator model, and `LOADCORE` export/import linker (`docs/hw/bios.md`).
//!
//! Sources (listed in `ATTRIBUTION.md`):
//! - *Tool Interface Standard (TIS) Executable and Linking Format (ELF)
//!   Specification* (Version 1.2, May 1995) for ELF32 headers, `PT_LOAD`, and
//!   `SHT_REL`.
//! - *System V Application Binary Interface: MIPS RISC Processor Supplement*
//!   (3rd Edition, 1996) for standard `R_MIPS_32`, `R_MIPS_26`, `R_MIPS_HI16`,
//!   and `R_MIPS_LO16` relocation rules.
//! - `ps2tek` ("BIOS IOP Module Linking", "BIOS IOP SYSMEM", "BIOS IOP
//!   LOADCORE") for export (`41C00000h`) and import (`41E00000h`) table
//!   headers, stub patching (`jr $ra; addiu $zero, $zero, X` -> `j target`),
//!   major/minor version re-registration rules, and 256-byte-aligned `SYSMEM`
//!   allocation modes.
//!
//! Not known: retail PS2-specific IRX ELF extensions (such as custom `e_type`
//! or `.iopmod` section type), `export_table.mode` bit meanings, and exact
//! 8-byte export-table names beyond `"intrman"` and `"timrman"`. Our own
//! `rom0:` IRXs use standard TIS ELF32 `ET_REL` + `PT_LOAD` + `SHT_REL`, to be
//! extended once external test IRXs built with `ps2sdk` are checked.

use crate::mips::{Assembler, Label, j_type, reg};

/// Standard TIS ELF32 magic (`\x7FELF`).
pub const ELF_MAGIC: [u8; 4] = *b"\x7FELF";
/// TIS ELF32 `ET_REL` (relocatable object).
pub const ET_REL: u16 = 1;
/// TIS ELF32 `EM_MIPS` (MIPS architecture).
pub const EM_MIPS: u16 = 8;
/// TIS ELF32 `PT_LOAD` program header type.
pub const PT_LOAD: u32 = 1;
/// TIS ELF32 `SHT_PROGBITS` section header type.
pub const SHT_PROGBITS: u32 = 1;
/// TIS ELF32 `SHT_REL` section header type.
pub const SHT_REL: u32 = 9;

/// System V MIPS psABI relocation type: `R_MIPS_NONE` (0).
pub const R_MIPS_NONE: u8 = 0;
/// System V MIPS psABI relocation type: `R_MIPS_32` (2, `S + A`).
pub const R_MIPS_32: u8 = 2;
/// System V MIPS psABI relocation type: `R_MIPS_26` (4, jump target).
pub const R_MIPS_26: u8 = 4;
/// System V MIPS psABI relocation type: `R_MIPS_HI16` (5, high 16 bits paired with `LO16`).
pub const R_MIPS_HI16: u8 = 5;
/// System V MIPS psABI relocation type: `R_MIPS_LO16` (6, signed low 16 bits).
pub const R_MIPS_LO16: u8 = 6;

/// IOP export table magic word (`ps2tek`, "BIOS IOP Module Linking").
pub const EXPORT_MAGIC: u32 = 0x41C0_0000;
/// IOP import table magic word (`ps2tek`, "BIOS IOP Module Linking").
pub const IMPORT_MAGIC: u32 = 0x41E0_0000;
/// Unlinked import stub word 0: `jr $ra` (`ps2tek`, "BIOS IOP Module Linking").
pub const STUB_JR_RA: u32 = 0x03E0_0008;
/// Import stub word 1 high 16 bits: `addiu $zero, $zero, X`.
pub const STUB_ADDIU_ZERO_HI: u32 = 0x2400_0000;

/// Documented 8-byte IOP export-table name for `INTRMANI` (`ps2tek`).
pub const EXPORT_NAME_INTRMAN: &str = "intrman";
/// Documented 8-byte IOP export-table name for `TIMEMANI` (`ps2tek`).
pub const EXPORT_NAME_TIMRMAN: &str = "timrman";

// Provisional 8-byte export-table names derived from documented `ROMDIR` names.
// Exact retail 8-byte export-table names beyond `"intrman"` and `"timrman"` are
// not known (`docs/hw/bios.md`) and will be settled by test IRXs / compare runs.
/// Provisional export-table name for `SYSMEM` (exact retail name not known).
pub const EXPORT_NAME_SYSMEM: &str = "sysmem";
/// Export-table name for `HEAPLIB` (`ps2tek`, "BIOS IOP HEAPLIB"; observed in
/// retail `heaplib@0x0101` imports).
pub const EXPORT_NAME_HEAPLIB: &str = "heaplib";
/// Provisional export-table name for `LOADCORE` (exact retail name not known).
pub const EXPORT_NAME_LOADCORE: &str = "loadcore";
/// Provisional export-table name for `EXCEPMAN` (exact retail name not known).
pub const EXPORT_NAME_EXCEPMAN: &str = "excepman";
/// Provisional export-table name for `DMACMAN` (exact retail name not known).
pub const EXPORT_NAME_DMACMAN: &str = "dmacman";
/// Provisional export-table name for `IOMAN` (exact retail name not known).
pub const EXPORT_NAME_IOMAN: &str = "ioman";
/// Provisional export-table name for `MODLOAD` (exact retail name not known).
pub const EXPORT_NAME_MODLOAD: &str = "modload";
/// Export-table name for `SECRMAN` (observed in retail `MODULES.DAT`/`MODULE.IPK`
/// `secrman@0x0103` imports; `ps2tek`, "BIOS IOP SECRMAN").
pub const EXPORT_NAME_SECRMAN: &str = "secrman";
/// Provisional export-table name for `SIFMAN` (exact retail name not known).
pub const EXPORT_NAME_SIFMAN: &str = "sifman";
/// Provisional export-table name for `SIFCMD` (exact retail name not known).
pub const EXPORT_NAME_SIFCMD: &str = "sifcmd";
/// Provisional export-table name for `SIO2MAN` (exact retail name not known).
pub const EXPORT_NAME_SIO2MAN: &str = "sio2man";
/// Provisional export-table name for `MCMAN` (exact retail name not known).
pub const EXPORT_NAME_MCMAN: &str = "mcman";
/// Provisional export-table name for `CDVDMAN` (exact retail name not known).
pub const EXPORT_NAME_CDVDMAN: &str = "cdvdman";
/// Provisional export-table name for `LIBSD` (exact retail name not known).
pub const EXPORT_NAME_LIBSD: &str = "libsd";
/// Export-table name for `SDRDRV` (observed in retail `sdrdrv@0x0101` imports).
pub const EXPORT_NAME_SDRDRV: &str = "sdrdrv";
/// Export-table name for minimal offline `DEV9` stub (observed in retail `dev9@0x0109` imports).
pub const EXPORT_NAME_DEV9: &str = "dev9";
/// Export-table name for minimal offline `NETCNF` stub (observed in retail `netcnf@0x0120` imports).
pub const EXPORT_NAME_NETCNF: &str = "netcnf";
/// Export-table name for minimal offline `INETCTL` stub (observed in retail `inetctl@0x0101` imports).
pub const EXPORT_NAME_INETCTL: &str = "inetctl";
/// Export-table name for `THREADMAN` basic threading (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_THBASE: &str = "thbase";
/// Export-table name for `THREADMAN` semaphores (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_THSEMAP: &str = "thsemap";
/// Export-table name for `THREADMAN` event flags (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_THEVENT: &str = "thevent";
/// Export-table name for `THREADMAN` message boxes (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_THMSGBX: &str = "thmsgbx";
/// Export-table name for `THREADMAN` variable-length memory pools (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_THVPOOL: &str = "thvpool";
/// Export-table name for `THREADMAN` fixed-length memory pools (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_THFPOOL: &str = "thfpool";
/// Export-table name for `SYSCLIB` (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_SYSCLIB: &str = "sysclib";
/// Export-table name for `STDIO` (`ps2tek`, `ps2autotests`).
pub const EXPORT_NAME_STDIO: &str = "stdio";
/// Export-table name for `VBLANK` (`ps2tek`).
pub const EXPORT_NAME_VBLANK: &str = "vblank";

/// Size of an export or import table header in bytes (`magic`, `next`,
/// `version`, `mode`, 8-byte `name`).
pub const TABLE_HEADER_LEN: usize = 20;

/// One pending MIPS relocation emitted by [`IrxBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingReloc {
    byte_offset: u32,
    r_type: u8,
    target: Option<Label>,
}

/// Pure-Rust builder for deterministic relocatable ELF32 MIPS I IRX modules.
#[derive(Clone, Debug)]
pub struct IrxBuilder {
    /// Underlying MIPS I assembler running at link-time base address `0`.
    pub asm: Assembler,
    relocs: Vec<PendingReloc>,
    word_fixups: Vec<(usize, Label)>,
}

impl Default for IrxBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl IrxBuilder {
    /// Starts building a new relocatable IRX module linked at base `0x0000_0000`.
    #[must_use]
    pub fn new() -> Self {
        Self { asm: Assembler::new(0), relocs: Vec::new(), word_fixups: Vec::new() }
    }

    /// Emits `J target` with an `R_MIPS_26` relocation.
    pub fn j_reloc(&mut self, target: Label) {
        let off = self.asm.byte_len() as u32;
        self.asm.j(target);
        self.relocs.push(PendingReloc { byte_offset: off, r_type: R_MIPS_26, target: None });
    }

    /// Emits `JAL target` with an `R_MIPS_26` relocation.
    pub fn jal_reloc(&mut self, target: Label) {
        let off = self.asm.byte_len() as u32;
        self.asm.jal(target);
        self.relocs.push(PendingReloc { byte_offset: off, r_type: R_MIPS_26, target: None });
    }

    /// Emits `LUI rt, hi(target); ADDIU rt, rt, lo(target)` with paired
    /// `R_MIPS_HI16` and `R_MIPS_LO16` relocations so `rt` holds the relocated
    /// runtime address of `target`.
    pub fn la_reloc(&mut self, rt: u8, target: Label) {
        let hi_off = self.asm.byte_len() as u32;
        self.asm.lui(rt, 0);
        let lo_off = self.asm.byte_len() as u32;
        self.asm.addiu(rt, rt, 0);
        self.relocs.push(PendingReloc {
            byte_offset: hi_off,
            r_type: R_MIPS_HI16,
            target: Some(target),
        });
        self.relocs.push(PendingReloc {
            byte_offset: lo_off,
            r_type: R_MIPS_LO16,
            target: Some(target),
        });
    }

    /// Emits a 32-bit pointer word initialized to `target`'s offset and
    /// relocated with `R_MIPS_32`.
    pub fn word_reloc(&mut self, target: Label) {
        let off = self.asm.byte_len();
        self.asm.emit(0);
        self.word_fixups.push((off, target));
        self.relocs.push(PendingReloc { byte_offset: off as u32, r_type: R_MIPS_32, target: None });
    }

    /// Emits an IOP export table (`41C00000h`; `ps2tek`, "BIOS IOP Module
    /// Linking") and returns a [`Label`] pointing to its header.
    ///
    /// `exports[i]` is `Some(label)` for implemented export index `i`, or
    /// `None` for an unimplemented slot (automatically filled with a safe
    /// `-1`-returning stub so interior slots never produce a premature zero
    /// terminator). Export `0` is typically `_start`.
    pub fn emit_export_table(
        &mut self,
        name: &str,
        version: u16,
        exports: &[Option<Label>],
    ) -> Label {
        let unimpl_lbl = if exports.iter().any(Option::is_none) {
            let lbl = self.asm.here();
            self.asm.addiu(reg::V0, reg::ZERO, -1);
            self.asm.jr(reg::RA);
            self.asm.nop();
            Some(lbl)
        } else {
            None
        };
        let lbl = self.asm.here();
        self.asm.emit(EXPORT_MAGIC);
        self.asm.emit(0); // next pointer (filled by LOADCORE)
        self.asm.emit(u32::from(version)); // version (low 16) | mode=0 (high 16, not known)
        let mut name_bytes = [0u8; 8];
        let nb = name.as_bytes();
        assert!(nb.len() <= 8, "IOP export table name `{name}` exceeds 8 bytes");
        name_bytes[..nb.len()].copy_from_slice(nb);
        self.asm.emit(u32::from_le_bytes([
            name_bytes[0],
            name_bytes[1],
            name_bytes[2],
            name_bytes[3],
        ]));
        self.asm.emit(u32::from_le_bytes([
            name_bytes[4],
            name_bytes[5],
            name_bytes[6],
            name_bytes[7],
        ]));
        for slot in exports {
            match *slot {
                Some(target) => self.word_reloc(target),
                None => self.word_reloc(unimpl_lbl.expect("unimpl stub emitted")),
            }
        }
        self.asm.emit(0); // zero terminator
        lbl
    }

    /// Emits an IOP import table (`41E00000h`; `ps2tek`, "BIOS IOP Module
    /// Linking") with `(jr $ra; addiu $zero, $zero, X)` stubs for each export
    /// index in `indices`, returning the callable [`Label`] of each stub.
    pub fn emit_import_table(&mut self, name: &str, version: u16, indices: &[u16]) -> Vec<Label> {
        self.asm.emit(IMPORT_MAGIC);
        self.asm.emit(0); // next pointer (filled by LOADCORE)
        self.asm.emit(u32::from(version)); // version | mode=0
        let mut name_bytes = [0u8; 8];
        let nb = name.as_bytes();
        assert!(nb.len() <= 8, "IOP import table name `{name}` exceeds 8 bytes");
        name_bytes[..nb.len()].copy_from_slice(nb);
        self.asm.emit(u32::from_le_bytes([
            name_bytes[0],
            name_bytes[1],
            name_bytes[2],
            name_bytes[3],
        ]));
        self.asm.emit(u32::from_le_bytes([
            name_bytes[4],
            name_bytes[5],
            name_bytes[6],
            name_bytes[7],
        ]));
        let mut stubs = Vec::with_capacity(indices.len());
        for &idx in indices {
            let stub_lbl = self.asm.here();
            self.asm.jr(reg::RA);
            self.asm.addiu(reg::ZERO, reg::ZERO, idx as i16);
            stubs.push(stub_lbl);
        }
        self.asm.emit(0);
        self.asm.emit(0);
        stubs
    }

    /// Finalizes the module into a standard relocatable ELF32 little-endian
    /// MIPS binary (TIS ELF32 v1.2 + System V MIPS psABI 3rd Ed.) with
    /// `e_entry` set to `entry`'s offset.
    #[must_use]
    pub fn finish_elf(self, entry: Label) -> Vec<u8> {
        let entry_off = self.asm.label_addr(entry).expect("IRX entry label bound");
        let resolved_word_fixups: Vec<(usize, u32)> = self
            .word_fixups
            .iter()
            .map(|&(off, lbl)| (off, self.asm.label_addr(lbl).expect("word_reloc label bound")))
            .collect();
        let resolved_hi_lo: Vec<(u32, u8, Option<u32>)> = self
            .relocs
            .iter()
            .map(|r| {
                (
                    r.byte_offset,
                    r.r_type,
                    r.target.map(|l| self.asm.label_addr(l).expect("la_reloc label bound")),
                )
            })
            .collect();

        let mut image = self.asm.finish();

        // Populate link-time addends for R_MIPS_32 words and R_MIPS_HI16/LO16 pairs.
        for (off, val) in resolved_word_fixups {
            image[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        for &(off, r_type, target_opt) in &resolved_hi_lo {
            if let Some(addr) = target_opt {
                let idx = off as usize;
                let insn = u32::from_le_bytes([
                    image[idx],
                    image[idx + 1],
                    image[idx + 2],
                    image[idx + 3],
                ]);
                let lo = addr as i16;
                let hi = (addr.wrapping_sub(lo as i32 as u32) >> 16) as u16;
                let patched = match r_type {
                    R_MIPS_HI16 => (insn & 0xFFFF_0000) | u32::from(hi),
                    R_MIPS_LO16 => (insn & 0xFFFF_0000) | u32::from(lo as u16),
                    _ => insn,
                };
                image[idx..idx + 4].copy_from_slice(&patched.to_le_bytes());
            }
        }

        build_relocatable_elf32(entry_off, &image, &resolved_hi_lo)
    }
}

/// Packs raw code/data `image` and `(r_offset, r_type)` records into a compact
/// TIS ELF32 little-endian MIPS relocatable binary:
/// - `0x00..0x34`: `Elf32_Ehdr` (52 bytes)
/// - `0x34..0x54`: 1 × `Elf32_Phdr` (`PT_LOAD`, 32 bytes)
/// - `0x54..`: `image` (padded to 4 bytes)
/// - `rel_off..`: `N` × 8-byte `Elf32_Rel` entries
/// - `sh_off..`: 3 × 40-byte `Elf32_Shdr` (`SHT_NULL`, `SHT_PROGBITS`, `SHT_REL`)
fn build_relocatable_elf32(
    entry_off: u32,
    image: &[u8],
    relocs: &[(u32, u8, Option<u32>)],
) -> Vec<u8> {
    let ph_off: u32 = 52;
    let img_off: u32 = 52 + 32;
    let img_len = (image.len() + 3) & !3;
    let rel_off = img_off + img_len as u32;
    let rel_len = (relocs.len() * 8) as u32;
    let sh_off = rel_off + rel_len;
    let total_len = sh_off as usize + 3 * 40;

    let mut out = vec![0u8; total_len];
    let put_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };

    // Elf32_Ehdr (TIS ELF32 v1.2, Book I Ch. 1).
    out[0..4].copy_from_slice(&ELF_MAGIC);
    out[4] = 1; // ELFCLASS32
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    put_u16(&mut out, 16, ET_REL);
    put_u16(&mut out, 18, EM_MIPS);
    put_u32(&mut out, 20, 1); // e_version
    put_u32(&mut out, 24, entry_off);
    put_u32(&mut out, 28, ph_off);
    put_u32(&mut out, 32, sh_off);
    put_u32(&mut out, 36, 0); // e_flags
    put_u16(&mut out, 40, 52); // e_ehsize
    put_u16(&mut out, 42, 32); // e_phentsize
    put_u16(&mut out, 44, 1); // e_phnum
    put_u16(&mut out, 46, 40); // e_shentsize
    put_u16(&mut out, 48, 3); // e_shnum
    put_u16(&mut out, 50, 0); // e_shstrndx

    // Elf32_Phdr[0]: PT_LOAD at vaddr 0.
    let ph = ph_off as usize;
    put_u32(&mut out, ph, PT_LOAD);
    put_u32(&mut out, ph + 4, img_off);
    put_u32(&mut out, ph + 8, 0); // p_vaddr
    put_u32(&mut out, ph + 12, 0); // p_paddr
    put_u32(&mut out, ph + 16, image.len() as u32);
    put_u32(&mut out, ph + 20, image.len() as u32);
    put_u32(&mut out, ph + 24, 7); // PF_R | PF_W | PF_X
    put_u32(&mut out, ph + 28, 16);

    // Raw module image.
    out[img_off as usize..img_off as usize + image.len()].copy_from_slice(image);

    // Elf32_Rel table.
    let mut rc = rel_off as usize;
    for &(r_offset, r_type, _) in relocs {
        put_u32(&mut out, rc, r_offset);
        put_u32(&mut out, rc + 4, u32::from(r_type));
        rc += 8;
    }

    // Section 0: SHT_NULL (all zeroes).
    // Section 1: SHT_PROGBITS (module image).
    let sh1 = sh_off as usize + 40;
    put_u32(&mut out, sh1 + 4, SHT_PROGBITS);
    put_u32(&mut out, sh1 + 8, 6); // SHF_ALLOC | SHF_EXECINSTR
    put_u32(&mut out, sh1 + 16, img_off);
    put_u32(&mut out, sh1 + 20, image.len() as u32);
    put_u32(&mut out, sh1 + 32, 4);

    // Section 2: SHT_REL (relocations for section 1).
    let sh2 = sh_off as usize + 80;
    put_u32(&mut out, sh2 + 4, SHT_REL);
    put_u32(&mut out, sh2 + 16, rel_off);
    put_u32(&mut out, sh2 + 20, rel_len);
    put_u32(&mut out, sh2 + 28, 1); // sh_info = target section 1
    put_u32(&mut out, sh2 + 32, 4);
    put_u32(&mut out, sh2 + 36, 8); // sh_entsize

    out
}

/// Error returned by [`relocate_irx_elf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IrxError {
    /// Input buffer is too small or lacks a valid ELF32 MIPS header.
    InvalidHeader,
    /// No `PT_LOAD` program header was found.
    MissingLoadSegment,
    /// A relocation offset falls outside the loaded module image or uses an
    /// unsupported MIPS relocation type.
    InvalidRelocation {
        /// Relocation byte offset inside the module image.
        offset: u32,
        /// Relocation type byte (`r_info & 0xFF`).
        r_type: u8,
    },
}

/// Relocated IRX output returned by [`relocate_irx_elf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelocatedIrx {
    /// Runtime load address where the image was relocated.
    pub load_base: u32,
    /// Relocated entry-point virtual address (`load_base + e_entry`).
    pub entry_addr: u32,
    /// Relocated code/data bytes ready to execute at `load_base`.
    pub image: Vec<u8>,
}

/// Parses a relocatable ELF32 MIPS IRX binary and relocates it to `load_base`
/// using System V MIPS psABI 3rd Ed. relocation rules (`R_MIPS_32`,
/// `R_MIPS_26`, `R_MIPS_HI16`, `R_MIPS_LO16`).
///
/// # Errors
/// Returns [`IrxError`] if the ELF32 header, `PT_LOAD` segment, or relocation
/// table is malformed.
pub fn relocate_irx_elf(elf: &[u8], load_base: u32) -> Result<RelocatedIrx, IrxError> {
    if elf.len() < 52 || elf[0..4] != ELF_MAGIC || elf[4] != 1 || elf[5] != 1 {
        return Err(IrxError::InvalidHeader);
    }
    let rd16 = |off: usize| -> Result<u16, IrxError> {
        elf.get(off..off + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .ok_or(IrxError::InvalidHeader)
    };
    let rd32 = |off: usize| -> Result<u32, IrxError> {
        elf.get(off..off + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or(IrxError::InvalidHeader)
    };
    if rd16(18)? != EM_MIPS {
        return Err(IrxError::InvalidHeader);
    }

    let e_entry = rd32(24)?;
    let e_phoff = rd32(28)? as usize;
    let e_shoff = rd32(32)? as usize;
    let e_phentsize = usize::from(rd16(42)?);
    let e_phnum = usize::from(rd16(44)?);
    let e_shentsize = usize::from(rd16(46)?);
    let e_shnum = usize::from(rd16(48)?);

    let mut loaded: Option<Vec<u8>> = None;
    for i in 0..e_phnum {
        let ph = e_phoff.checked_add(i * e_phentsize).ok_or(IrxError::InvalidHeader)?;
        if rd32(ph)? == PT_LOAD {
            let p_offset = rd32(ph + 4)? as usize;
            let p_filesz = rd32(ph + 16)? as usize;
            let p_memsz = rd32(ph + 20)? as usize;
            if p_memsz < p_filesz
                || p_offset.checked_add(p_filesz).is_none_or(|end| end > elf.len())
            {
                return Err(IrxError::InvalidHeader);
            }
            let mut img = vec![0u8; p_memsz];
            img[..p_filesz].copy_from_slice(&elf[p_offset..p_offset + p_filesz]);
            loaded = Some(img);
            break;
        }
    }
    let mut image = loaded.ok_or(IrxError::MissingLoadSegment)?;

    let mut pending_hi16: Vec<usize> = Vec::new();
    for i in 0..e_shnum {
        let sh = e_shoff.checked_add(i * e_shentsize).ok_or(IrxError::InvalidHeader)?;
        if rd32(sh + 4)? != SHT_REL {
            continue;
        }
        let sh_offset = rd32(sh + 16)? as usize;
        let sh_size = rd32(sh + 20)? as usize;
        let sh_entsize = (rd32(sh + 36)? as usize).max(8);
        if sh_offset.checked_add(sh_size).is_none_or(|end| end > elf.len()) {
            return Err(IrxError::InvalidHeader);
        }
        let count = sh_size / sh_entsize;
        for r in 0..count {
            let rec = sh_offset + r * sh_entsize;
            let r_offset = rd32(rec)?;
            let r_type = (rd32(rec + 4)? & 0xFF) as u8;
            let idx = r_offset as usize;
            if idx.checked_add(4).is_none_or(|end| end > image.len()) {
                return Err(IrxError::InvalidRelocation { offset: r_offset, r_type });
            }
            let read_word = |img: &[u8], at: usize| -> u32 {
                u32::from_le_bytes([img[at], img[at + 1], img[at + 2], img[at + 3]])
            };
            let write_word = |img: &mut [u8], at: usize, val: u32| {
                img[at..at + 4].copy_from_slice(&val.to_le_bytes());
            };
            match r_type {
                R_MIPS_NONE => {}
                R_MIPS_32 => {
                    let w = read_word(&image, idx);
                    write_word(&mut image, idx, w.wrapping_add(load_base));
                }
                R_MIPS_26 => {
                    let insn = read_word(&image, idx);
                    let target = ((insn & 0x03FF_FFFF) << 2).wrapping_add(load_base);
                    let patched = (insn & 0xFC00_0000) | ((target >> 2) & 0x03FF_FFFF);
                    write_word(&mut image, idx, patched);
                }
                R_MIPS_HI16 => {
                    pending_hi16.push(idx);
                }
                R_MIPS_LO16 => {
                    let lo_insn = read_word(&image, idx);
                    let alo = (lo_insn & 0xFFFF) as i16 as i32;
                    for hi_idx in pending_hi16.drain(..) {
                        let hi_insn = read_word(&image, hi_idx);
                        let ahi = (hi_insn & 0xFFFF) << 16;
                        let ahl = ahi.wrapping_add(alo as u32);
                        let sum = ahl.wrapping_add(load_base);
                        let new_lo = sum as i16 as i32 as u32;
                        let new_hi = (sum.wrapping_sub(new_lo) >> 16) & 0xFFFF;
                        write_word(&mut image, hi_idx, (hi_insn & 0xFFFF_0000) | new_hi);
                    }
                    let new_lo = ((alo as u32).wrapping_add(load_base)) & 0xFFFF;
                    write_word(&mut image, idx, (lo_insn & 0xFFFF_0000) | new_lo);
                }
                _ => return Err(IrxError::InvalidRelocation { offset: r_offset, r_type }),
            }
        }
    }

    Ok(RelocatedIrx { load_base, entry_addr: load_base.wrapping_add(e_entry), image })
}

/// One 256-byte-aligned block managed by `SYSMEM` (`ps2tek`, "BIOS IOP SYSMEM").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysMemBlock {
    /// 256-byte-aligned start address in IOP RAM.
    pub addr: u32,
    /// 256-byte-aligned byte size.
    pub size: u32,
    /// `true` when allocated, `false` when free.
    pub allocated: bool,
}

/// Reference model of `SYSMEM` 256-byte-aligned IOP RAM allocation (modes
/// 0 = first-fit, 1 = last-fit, 2 = fixed address) and bit-31 query rules
/// (`ps2tek`, "BIOS IOP SYSMEM"), matching the MIPS I `SYSMEM` IRX.
#[derive(Clone, Debug)]
pub struct SysMemAllocator {
    total_size: u32,
    blocks: Vec<SysMemBlock>,
}

impl SysMemAllocator {
    /// Initializes a `SYSMEM` allocator with `reserved_low` allocated at `0`
    /// and the rest up to `usable_end` free (`total_size` reported by `06h`).
    #[must_use]
    pub fn new(total_size: u32, reserved_low: u32, usable_end: u32) -> Self {
        let mut blocks = Vec::new();
        if reserved_low > 0 {
            blocks.push(SysMemBlock { addr: 0, size: reserved_low, allocated: true });
        }
        if usable_end > reserved_low {
            blocks.push(SysMemBlock {
                addr: reserved_low,
                size: usable_end - reserved_low,
                allocated: false,
            });
        }
        Self { total_size, blocks }
    }

    /// Rounds `size` up to the next 256-byte boundary.
    #[must_use]
    pub const fn align256(size: u32) -> u32 {
        (size.saturating_add(0xFF)) & !0xFF
    }

    /// `SYSMEM` export `04h` (`AllocSysMemory(mode, size, ptr)`).
    pub fn alloc(&mut self, mode: u32, size: u32, ptr: u32) -> Option<u32> {
        let aligned = Self::align256(size);
        if aligned == 0 {
            return None;
        }
        match mode {
            // Mode 0: first-fit.
            0 => {
                let idx = self.blocks.iter().position(|b| !b.allocated && b.size >= aligned)?;
                let blk = self.blocks[idx];
                self.blocks[idx] = SysMemBlock { addr: blk.addr, size: aligned, allocated: true };
                if blk.size > aligned {
                    self.blocks.insert(
                        idx + 1,
                        SysMemBlock {
                            addr: blk.addr + aligned,
                            size: blk.size - aligned,
                            allocated: false,
                        },
                    );
                }
                Some(blk.addr)
            }
            // Mode 1: last-fit (allocates from the top of the highest free block).
            1 => {
                let idx = self.blocks.iter().rposition(|b| !b.allocated && b.size >= aligned)?;
                let blk = self.blocks[idx];
                let alloc_addr = blk.addr + blk.size - aligned;
                if blk.size == aligned {
                    self.blocks[idx].allocated = true;
                } else {
                    self.blocks[idx].size -= aligned;
                    self.blocks.insert(
                        idx + 1,
                        SysMemBlock { addr: alloc_addr, size: aligned, allocated: true },
                    );
                }
                Some(alloc_addr)
            }
            // Mode 2: fixed address.
            2 => {
                let target = ptr & !0xFF;
                let end = target.checked_add(aligned)?;
                let idx = self
                    .blocks
                    .iter()
                    .position(|b| !b.allocated && b.addr <= target && b.addr + b.size >= end)?;
                let blk = self.blocks[idx];
                let mut replacement = Vec::with_capacity(3);
                if target > blk.addr {
                    replacement.push(SysMemBlock {
                        addr: blk.addr,
                        size: target - blk.addr,
                        allocated: false,
                    });
                }
                replacement.push(SysMemBlock { addr: target, size: aligned, allocated: true });
                if blk.addr + blk.size > end {
                    replacement.push(SysMemBlock {
                        addr: end,
                        size: (blk.addr + blk.size) - end,
                        allocated: false,
                    });
                }
                self.blocks.splice(idx..=idx, replacement);
                Some(target)
            }
            _ => None,
        }
    }

    /// `SYSMEM` export `05h` (`FreeSysMemory(ptr)`), coalescing adjacent free blocks.
    pub fn free(&mut self, ptr: u32) -> bool {
        let idx = match self.blocks.iter().position(|b| b.allocated && b.addr == ptr) {
            Some(i) => i,
            None => return false,
        };
        self.blocks[idx].allocated = false;
        // Coalesce with next free block.
        if idx + 1 < self.blocks.len()
            && !self.blocks[idx + 1].allocated
            && self.blocks[idx].addr + self.blocks[idx].size == self.blocks[idx + 1].addr
        {
            self.blocks[idx].size += self.blocks[idx + 1].size;
            self.blocks.remove(idx + 1);
        }
        // Coalesce with previous free block.
        if idx > 0
            && !self.blocks[idx - 1].allocated
            && self.blocks[idx - 1].addr + self.blocks[idx - 1].size == self.blocks[idx].addr
        {
            self.blocks[idx - 1].size += self.blocks[idx].size;
            self.blocks.remove(idx);
        }
        true
    }

    /// `SYSMEM` export `06h` (`QueryMemSize`).
    #[must_use]
    pub const fn query_mem_size(&self) -> u32 {
        self.total_size
    }

    /// `SYSMEM` export `07h` (`QueryMaxFreeMemSize`).
    #[must_use]
    pub fn query_max_free(&self) -> u32 {
        self.blocks.iter().filter(|b| !b.allocated).map(|b| b.size).max().unwrap_or(0)
    }

    /// `SYSMEM` export `08h` (`QueryTotalFreeMemSize`).
    #[must_use]
    pub fn query_total_free(&self) -> u32 {
        self.blocks.iter().filter(|b| !b.allocated).map(|b| b.size).sum()
    }

    /// `SYSMEM` export `09h` (`QueryBlockTopAddress`; bit 31 set if free).
    #[must_use]
    pub fn query_block_top(&self, addr: u32) -> u32 {
        for b in &self.blocks {
            if addr >= b.addr && addr < b.addr + b.size {
                return if b.allocated { b.addr } else { b.addr | 0x8000_0000 };
            }
        }
        0
    }

    /// `SYSMEM` export `0Ah` (`QueryBlockSize`; bit 31 set if free).
    #[must_use]
    pub fn query_block_size(&self, addr: u32) -> u32 {
        for b in &self.blocks {
            if addr >= b.addr && addr < b.addr + b.size {
                return if b.allocated { b.size } else { b.size | 0x8000_0000 };
            }
        }
        0
    }
}

/// Reference model of `LOADCORE`'s export registry and import stub patcher
/// (`ps2tek`, "BIOS IOP Module Linking", "BIOS IOP LOADCORE" export `06h`),
/// operating directly on an IOP RAM byte slice.
#[derive(Clone, Debug, Default)]
pub struct LoadCoreLinker {
    /// Physical/kuseg addresses of registered `41C00000h` export tables.
    pub exports: Vec<u32>,
    /// Physical/kuseg addresses of tracked `41E00000h` import tables.
    pub imports: Vec<u32>,
}

fn ram_rd32(ram: &[u8], addr: u32) -> u32 {
    let a = (addr & 0x001F_FFFF) as usize;
    u32::from_le_bytes([ram[a], ram[a + 1], ram[a + 2], ram[a + 3]])
}

fn ram_wr32(ram: &mut [u8], addr: u32, val: u32) {
    let a = (addr & 0x001F_FFFF) as usize;
    ram[a..a + 4].copy_from_slice(&val.to_le_bytes());
}

fn read_table_header(ram: &[u8], addr: u32) -> (u32, u16, [u8; 8]) {
    let magic = ram_rd32(ram, addr);
    let version = (ram_rd32(ram, addr + 8) & 0xFFFF) as u16;
    let a = ((addr + 12) & 0x001F_FFFF) as usize;
    let mut name = [0u8; 8];
    name.copy_from_slice(&ram[a..a + 8]);
    (magic, version, name)
}

impl LoadCoreLinker {
    /// `LOADCORE` export `06h` (`RegisterLibraryEntries`):
    /// - New name or different major version (`version >> 8`): registers
    ///   alongside existing tables.
    /// - Same name & major, higher minor (`version & 0xFF`): replaces older
    ///   table and re-patches all linked import tables to the new exports.
    /// - Same name & major, equal or lower minor: fails (`false`).
    pub fn register_export(&mut self, ram: &mut [u8], export_addr: u32) -> bool {
        let (magic, new_ver, new_name) = read_table_header(ram, export_addr);
        if magic != EXPORT_MAGIC {
            return false;
        }
        let new_maj = new_ver >> 8;
        let new_min = new_ver & 0xFF;

        if let Some(pos) = self.exports.iter().position(|&existing| {
            let (_, old_ver, old_name) = read_table_header(ram, existing);
            old_name == new_name && (old_ver >> 8) == new_maj
        }) {
            let (_, old_ver, _) = read_table_header(ram, self.exports[pos]);
            if new_min <= (old_ver & 0xFF) {
                return false;
            }
            self.exports[pos] = export_addr;
            // Re-link all import tables referencing this library name.
            let tracked = self.imports.clone();
            for imp in tracked {
                let (_, _, imp_name) = read_table_header(ram, imp);
                if imp_name == new_name {
                    Self::patch_import_stubs(ram, imp, export_addr);
                }
            }
            return true;
        }

        self.exports.push(export_addr);
        true
    }

    /// Links an import table at `import_addr` against the matching registered
    /// export table, patching each stub's `jr $ra` to `j target`.
    pub fn link_import(&mut self, ram: &mut [u8], import_addr: u32) -> usize {
        let (magic, _, imp_name) = read_table_header(ram, import_addr);
        if magic != IMPORT_MAGIC {
            return 0;
        }
        if !self.imports.contains(&import_addr) {
            self.imports.push(import_addr);
        }
        let Some(&exp_addr) = self.exports.iter().rev().find(|&&e| {
            let (_, _, exp_name) = read_table_header(ram, e);
            exp_name == imp_name
        }) else {
            return 0;
        };
        Self::patch_import_stubs(ram, import_addr, exp_addr)
    }

    fn patch_import_stubs(ram: &mut [u8], import_addr: u32, export_addr: u32) -> usize {
        // Count export pointers before terminator.
        let mut exp_count = 0u32;
        while ram_rd32(ram, export_addr + 20 + exp_count * 4) != 0 {
            exp_count += 1;
        }
        let mut patched = 0usize;
        let mut off = import_addr + 20;
        loop {
            let w0 = ram_rd32(ram, off);
            let w1 = ram_rd32(ram, off + 4);
            if w0 == 0 && w1 == 0 {
                break;
            }
            if (w1 & 0xFFFF_0000) == STUB_ADDIU_ZERO_HI {
                let index = w1 & 0xFFFF;
                if index < exp_count {
                    let target = ram_rd32(ram, export_addr + 20 + index * 4);
                    if target != 0 {
                        ram_wr32(ram, off, j_type(0x02, target));
                        patched += 1;
                    }
                }
            }
            off += 8;
        }
        patched
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relocates_all_four_mips_relocation_types_including_negative_lo16_carry() {
        let mut b = IrxBuilder::new();
        let entry = b.asm.here();
        let data_lbl = b.asm.new_label();
        let helper = b.asm.new_label();

        b.la_reloc(reg::A0, data_lbl);
        b.jal_reloc(helper);
        b.asm.nop();
        b.asm.jr(reg::RA);
        b.asm.nop();

        b.asm.bind(helper);
        b.asm.lw(reg::V0, reg::A0, 0);
        b.asm.nop();
        b.asm.jr(reg::RA);
        b.asm.nop();

        b.asm.bind(data_lbl);
        b.asm.emit(0xCAFE_BABE);
        let ptr_off = b.asm.byte_len();
        b.word_reloc(data_lbl);

        let elf = b.finish_elf(entry);
        // Load at 0x0001_8000 so low 16 bits of `data_lbl` are >= 0x8000 (negative
        // signed 16-bit offset), exercising R_MIPS_HI16 +1 carry per MIPS psABI!
        let load_base = 0x0001_8000u32;
        let rel = relocate_irx_elf(&elf, load_base).expect("relocates cleanly");
        assert_eq!(rel.entry_addr, load_base);

        let rd = |off: usize| -> u32 {
            u32::from_le_bytes([
                rel.image[off],
                rel.image[off + 1],
                rel.image[off + 2],
                rel.image[off + 3],
            ])
        };
        let data_addr = rd(ptr_off);
        // Verify LUI + ADDIU reconstructs `data_addr` exactly with signed ADDIU.
        let lui_imm = (rd(0) & 0xFFFF) << 16;
        let addiu_imm = (rd(4) & 0xFFFF) as i16 as i32 as u32;
        assert_eq!(lui_imm.wrapping_add(addiu_imm), data_addr);
        // Verify JAL target equals `load_base + 24` (6 instructions before helper).
        let jal_word = rd(8);
        assert_eq!((jal_word & 0x03FF_FFFF) << 2, load_base + 24);
        // Verify data word at relocated offset.
        assert_eq!(rd((data_addr - load_base) as usize), 0xCAFE_BABE);
    }

    #[test]
    fn sysmem_allocation_modes_free_coalesce_and_bit31_queries() {
        let mut sm = SysMemAllocator::new(0x0020_0000, 0x4000, 0x001F_0000);
        assert_eq!(sm.query_mem_size(), 0x0020_0000);
        assert_eq!(sm.query_total_free(), 0x001E_C000);

        // Mode 0 (first-fit): rounds 100 -> 256 bytes at 0x4000.
        let a = sm.alloc(0, 100, 0).expect("mode 0");
        assert_eq!(a, 0x4000);
        assert_eq!(sm.query_block_top(0x4050), 0x4000);
        assert_eq!(sm.query_block_size(0x4050), 0x100);

        // Mode 1 (last-fit): allocates from top of free space.
        let b = sm.alloc(1, 0x200, 0).expect("mode 1");
        assert_eq!(b, 0x001E_FE00);

        // Mode 2 (fixed address): allocates 0x400 at 0x10000.
        let c = sm.alloc(2, 0x350, 0x10000).expect("mode 2");
        assert_eq!(c, 0x10000);
        assert_eq!(sm.query_block_size(0x10100), 0x400);

        // Free block query sets bit 31 (`ps2tek`, "BIOS IOP SYSMEM" 09h/0Ah).
        assert_eq!(sm.query_block_top(0x5000), 0x8000_4100);
        assert_eq!(sm.query_block_size(0x5000), 0x8000_0000 | (0x10000 - 0x4100));

        // Freeing all three coalesces back to one contiguous free region.
        assert!(sm.free(a));
        assert!(sm.free(b));
        assert!(sm.free(c));
        assert_eq!(sm.query_max_free(), 0x001E_C000);
        assert_eq!(sm.query_total_free(), 0x001E_C000);
    }

    #[test]
    fn loadcore_export_version_rules_and_import_stub_repatching() {
        let mut ram = vec![0u8; 0x1_0000];
        let mut lc = LoadCoreLinker::default();

        // Build exporter v1.01 with export 4 -> fn_v1.
        let mut e1 = IrxBuilder::new();
        let f1_start = e1.asm.here();
        e1.asm.jr(reg::RA);
        e1.asm.nop();
        let f1_exp4 = e1.asm.here();
        e1.asm.addiu(reg::V0, reg::ZERO, 1);
        e1.asm.jr(reg::RA);
        e1.asm.nop();
        let exp1_lbl = e1.emit_export_table(
            EXPORT_NAME_INTRMAN,
            0x0101,
            &[Some(f1_start), None, None, None, Some(f1_exp4)],
        );
        let exp1_off = e1.asm.label_addr(exp1_lbl).unwrap();
        let f1_exp4_off = e1.asm.label_addr(f1_exp4).unwrap();
        let rel1 = relocate_irx_elf(&e1.finish_elf(f1_start), 0x1000).unwrap();
        ram[0x1000..0x1000 + rel1.image.len()].copy_from_slice(&rel1.image);
        assert!(lc.register_export(&mut ram, 0x1000 + exp1_off));

        // Equal minor version (1.01) must fail.
        assert!(!lc.register_export(&mut ram, 0x1000 + exp1_off));

        // Build importer referencing export 4 of "intrman".
        let mut imp = IrxBuilder::new();
        let imp_start = imp.asm.here();
        let imp_table_off = imp.asm.byte_len() as u32;
        let stubs = imp.emit_import_table(EXPORT_NAME_INTRMAN, 0x0101, &[4]);
        let stub0_off = imp.asm.label_addr(stubs[0]).unwrap();
        let rel_imp = relocate_irx_elf(&imp.finish_elf(imp_start), 0x2000).unwrap();
        ram[0x2000..0x2000 + rel_imp.image.len()].copy_from_slice(&rel_imp.image);

        assert_eq!(lc.link_import(&mut ram, 0x2000 + imp_table_off), 1);
        assert_eq!(ram_rd32(&ram, 0x2000 + stub0_off), j_type(0x02, 0x1000 + f1_exp4_off));

        // Higher minor version (1.02) replaces v1.01 and re-patches the stub!
        let mut e2 = IrxBuilder::new();
        let f2_start = e2.asm.here();
        e2.asm.jr(reg::RA);
        e2.asm.nop();
        let f2_exp4 = e2.asm.here();
        e2.asm.addiu(reg::V0, reg::ZERO, 2);
        e2.asm.jr(reg::RA);
        e2.asm.nop();
        let exp2_lbl = e2.emit_export_table(
            EXPORT_NAME_INTRMAN,
            0x0102,
            &[Some(f2_start), None, None, None, Some(f2_exp4)],
        );
        let exp2_off = e2.asm.label_addr(exp2_lbl).unwrap();
        let f2_exp4_off = e2.asm.label_addr(f2_exp4).unwrap();
        let rel2 = relocate_irx_elf(&e2.finish_elf(f2_start), 0x3000).unwrap();
        ram[0x3000..0x3000 + rel2.image.len()].copy_from_slice(&rel2.image);
        assert!(lc.register_export(&mut ram, 0x3000 + exp2_off));
        assert_eq!(ram_rd32(&ram, 0x2000 + stub0_off), j_type(0x02, 0x3000 + f2_exp4_off));

        // Different major version (2.00) registers alongside v1.02 without replacing it.
        let mut e3 = IrxBuilder::new();
        let f3_start = e3.asm.here();
        e3.asm.jr(reg::RA);
        e3.asm.nop();
        let exp3_lbl = e3.emit_export_table(EXPORT_NAME_INTRMAN, 0x0200, &[Some(f3_start)]);
        let exp3_off = e3.asm.label_addr(exp3_lbl).unwrap();
        let rel3 = relocate_irx_elf(&e3.finish_elf(f3_start), 0x4000).unwrap();
        ram[0x4000..0x4000 + rel3.image.len()].copy_from_slice(&rel3.image);
        assert!(lc.register_export(&mut ram, 0x4000 + exp3_off));
        assert_eq!(lc.exports.len(), 2);
    }
}
