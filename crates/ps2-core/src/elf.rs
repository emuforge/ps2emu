//! ELF32 little-endian MIPS loader for sideloading executables into EE main RAM
//! and EE scratchpad RAM.
//!
//! Every constant and field layout in this module is from the public Tool
//! Interface Standard (TIS) Executable and Linking Format (ELF) Specification,
//! Version 1.2 (May 1995), Book I ("ELF Header" and "Program Header").
//!
//! EE virtual-to-physical main RAM and scratchpad (`0x7000_0000..0x7000_4000`,
//! 16 KB) address ranges are from ps2tek ("Memory Map") and
//! [`ps2_ee::kseg_physical`].

use std::fmt;

use ps2_ee::kseg_physical;
use ps2_types::map::{REGIONS, Region, SCRATCHPAD_LEN, SCRATCHPAD_VIRTUAL};

/// Minimum size of an `Elf32_Ehdr`, in bytes (TIS ELF v1.2, "ELF Header").
pub const EHDR_SIZE: usize = 52;
/// Minimum size of an `Elf32_Phdr`, in bytes (TIS ELF v1.2, "Program Header").
pub const PHDR_SIZE: usize = 32;

/// ELF identification magic bytes: `0x7F`, `'E'`, `'L'`, `'F'` (TIS ELF v1.2, `ELFMAG0..3`).
pub const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
/// `EI_CLASS` value for 32-bit objects (TIS ELF v1.2, `ELFCLASS32`).
pub const ELFCLASS32: u8 = 1;
/// `EI_DATA` value for 2's complement little-endian encoding (TIS ELF v1.2, `ELFDATA2LSB`).
pub const ELFDATA2LSB: u8 = 1;
/// `EI_VERSION` / `e_version` value for the current ELF version (TIS ELF v1.2, `EV_CURRENT`).
pub const EV_CURRENT: u8 = 1;
/// `e_type` value for an executable file (TIS ELF v1.2, `ET_EXEC`).
pub const ET_EXEC: u16 = 2;
/// `e_machine` value for MIPS RS3000 / MIPS architecture (TIS ELF v1.2, `EM_MIPS`).
pub const EM_MIPS: u16 = 8;
/// `p_type` value for a loadable program segment (TIS ELF v1.2, `PT_LOAD`).
pub const PT_LOAD: u32 = 1;

/// Physical size of Emotion Engine main RAM: 32 MB (`ps2_types::map::REGIONS`, ps2tek "Memory Map").
pub const EE_RAM_LEN: usize = {
    let (region, span) = REGIONS[0];
    assert!(matches!(region, Region::Ram));
    span.len as usize
};

/// Virtual base address of Emotion Engine scratchpad RAM (`0x7000_0000`, ps2tek "Memory Map").
pub const EE_SCRATCHPAD_VIRTUAL: u32 = SCRATCHPAD_VIRTUAL;

/// Size of Emotion Engine scratchpad RAM: 16 KB (`ps2_types::map::SCRATCHPAD_LEN`, ps2tek "Memory Map").
pub const EE_SCRATCHPAD_LEN: usize = SCRATCHPAD_LEN as usize;

/// Destination memory region for a validated `PT_LOAD` segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentTarget {
    /// Physical byte offset within the 32 MB EE main RAM.
    Ram(usize),
    /// Byte offset within the 16 KB EE scratchpad (`0x7000_0000..0x7000_4000`).
    Scratchpad(usize),
}

/// A parsed ELF32 file header (TIS ELF v1.2, `Elf32_Ehdr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfHeader {
    /// Virtual entry point address (`e_entry`).
    pub entry: u32,
    /// Program header table file offset in bytes (`e_phoff`).
    pub phoff: u32,
    /// Processor-specific flags (`e_flags`).
    pub flags: u32,
    /// Size of one program header entry in bytes (`e_phentsize`).
    pub phentsize: u16,
    /// Number of program header entries (`e_phnum`).
    pub phnum: u16,
}

/// A validated loadable (`PT_LOAD`) segment from an ELF32 image (TIS ELF v1.2, `Elf32_Phdr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadSegment {
    /// Byte offset of the segment's file data within the ELF image (`p_offset`).
    pub file_offset: usize,
    /// Virtual load address (`p_vaddr`).
    pub vaddr: u32,
    /// Physical address recorded in the header (`p_paddr`).
    pub paddr: u32,
    /// Destination EE memory region and byte offset (`Ram` or `Scratchpad`).
    pub target: SegmentTarget,
    /// Physical byte offset in EE main RAM for [`SegmentTarget::Ram`], or
    /// `EE_SCRATCHPAD_VIRTUAL + offset` (`0x7000_0000..0x7000_4000`) for
    /// [`SegmentTarget::Scratchpad`].
    pub ram_offset: usize,
    /// Number of bytes copied from the ELF file (`p_filesz`).
    pub filesz: usize,
    /// Total number of bytes occupied in memory (`p_memsz`); bytes past `filesz` are zeroed.
    pub memsz: usize,
    /// Segment flags (`p_flags`).
    pub flags: u32,
}

/// A validated ELF32 MIPS executable ready to load into EE main RAM and scratchpad.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfImage {
    /// Parsed ELF32 header.
    pub header: ElfHeader,
    /// Non-empty `PT_LOAD` segments mapped into EE main RAM or scratchpad, in header order.
    pub segments: Vec<LoadSegment>,
}

/// Summary of an ELF image after it has been copied into EE memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedElf {
    /// Entry point virtual address (`e_entry`).
    pub entry: u32,
    /// Number of `PT_LOAD` segments copied into EE main RAM and scratchpad.
    pub segments_loaded: usize,
    /// Total file bytes copied into EE main RAM and scratchpad.
    pub bytes_loaded: usize,
    /// Total BSS tail bytes zero-filled in EE main RAM and scratchpad.
    pub bss_bytes: usize,
}

/// Why an ELF image was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElfError {
    /// Input is shorter than the 52-byte `Elf32_Ehdr`.
    TooShort(usize),
    /// First four bytes are not `\x7FELF`.
    BadMagic([u8; 4]),
    /// `EI_CLASS` is not `ELFCLASS32` (1).
    UnsupportedClass(u8),
    /// `EI_DATA` is not `ELFDATA2LSB` (1).
    UnsupportedEndian(u8),
    /// `EI_VERSION` or `e_version` is not `EV_CURRENT` (1).
    UnsupportedVersion(u32),
    /// `e_type` is not `ET_EXEC` (2).
    UnsupportedType(u16),
    /// `e_machine` is not `EM_MIPS` (8).
    UnsupportedMachine(u16),
    /// `e_phentsize` is smaller than the 32-byte `Elf32_Phdr`.
    InvalidProgramHeaderSize(u16),
    /// Program header table runs past the end of the file.
    ProgramHeadersOutOfBounds,
    /// Entry point is not 4-byte aligned (MIPS instructions are 32-bit word-aligned).
    UnalignedEntry(u32),
    /// Entry point does not map into the 32 MB EE main RAM.
    EntryOutOfRam(u32),
    /// A `PT_LOAD` segment has `p_filesz > p_memsz` (forbidden by TIS ELF v1.2).
    FileSizeExceedsMemSize {
        /// Program header index.
        index: usize,
        /// `p_filesz`.
        filesz: u32,
        /// `p_memsz`.
        memsz: u32,
    },
    /// A `PT_LOAD` segment's file bytes run past the end of the ELF image.
    SegmentOutOfFile {
        /// Program header index.
        index: usize,
    },
    /// A `PT_LOAD` segment does not fit inside EE main RAM or EE scratchpad.
    SegmentOutOfRam {
        /// Program header index.
        index: usize,
        /// `p_vaddr`.
        vaddr: u32,
        /// `p_memsz`.
        memsz: u32,
    },
    /// No non-empty `PT_LOAD` segments were present.
    NoLoadableSegments,
    /// Destination RAM buffer does not match the 32 MB EE main RAM size.
    WrongRamSize(usize),
    /// Destination scratchpad buffer does not match the 16 KB EE scratchpad size.
    WrongScratchpadSize(usize),
    /// [`load_into_ram`] was called on an ELF containing a scratchpad `PT_LOAD` segment.
    ScratchpadBufferRequired {
        /// Program header index.
        index: usize,
        /// `p_vaddr`.
        vaddr: u32,
        /// `p_memsz`.
        memsz: u32,
    },
}

impl fmt::Display for ElfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort(n) => write!(f, "ELF image is {n} bytes; need at least {EHDR_SIZE}"),
            Self::BadMagic(m) => write!(f, "not an ELF file (magic {m:02x?})"),
            Self::UnsupportedClass(c) => {
                write!(f, "ELF class {c} is not ELFCLASS32 ({ELFCLASS32})")
            }
            Self::UnsupportedEndian(d) => {
                write!(f, "ELF data encoding {d} is not little-endian ({ELFDATA2LSB})")
            }
            Self::UnsupportedVersion(v) => {
                write!(f, "ELF version {v} is not EV_CURRENT ({EV_CURRENT})")
            }
            Self::UnsupportedType(t) => write!(f, "ELF type {t} is not ET_EXEC ({ET_EXEC})"),
            Self::UnsupportedMachine(m) => write!(f, "ELF machine {m} is not EM_MIPS ({EM_MIPS})"),
            Self::InvalidProgramHeaderSize(s) => {
                write!(f, "ELF program header entry size {s} is smaller than {PHDR_SIZE}")
            }
            Self::ProgramHeadersOutOfBounds => write!(f, "ELF program header table is cut short"),
            Self::UnalignedEntry(e) => write!(f, "ELF entry point 0x{e:08x} is not 4-byte aligned"),
            Self::EntryOutOfRam(e) => write!(f, "ELF entry point 0x{e:08x} is outside EE main RAM"),
            Self::FileSizeExceedsMemSize { index, filesz, memsz } => {
                write!(f, "ELF segment {index} has p_filesz (0x{filesz:x}) > p_memsz (0x{memsz:x})")
            }
            Self::SegmentOutOfFile { index } => {
                write!(f, "ELF segment {index} runs past the end of the file")
            }
            Self::SegmentOutOfRam { index, vaddr, memsz } => write!(
                f,
                "ELF segment {index} (vaddr 0x{vaddr:08x}, memsz 0x{memsz:x}) is outside EE main RAM and scratchpad"
            ),
            Self::NoLoadableSegments => write!(f, "ELF has no non-empty PT_LOAD segments"),
            Self::WrongRamSize(n) => write!(f, "EE RAM buffer is {n} bytes; expected {EE_RAM_LEN}"),
            Self::WrongScratchpadSize(n) => {
                write!(f, "EE scratchpad buffer is {n} bytes; expected {EE_SCRATCHPAD_LEN}")
            }
            Self::ScratchpadBufferRequired { index, vaddr, memsz } => write!(
                f,
                "ELF segment {index} (vaddr 0x{vaddr:08x}, memsz 0x{memsz:x}) targets EE scratchpad; use load_into_memory"
            ),
        }
    }
}

impl std::error::Error for ElfError {}

/// Maps an EE virtual address range `[vaddr, vaddr + len)` into a physical byte
/// offset inside the 32 MB EE main RAM, if the entire range lies in one of the
/// documented main RAM virtual windows.
///
/// Virtual windows are from ps2tek ("Memory Map") and [`ps2_ee::kseg_physical`]:
/// - `0x0000_0000..0x0200_0000` (32 MB, cached kuseg)
/// - `0x2000_0000..0x2200_0000` (32 MB, uncached kuseg)
/// - `0x3010_0000..0x3200_0000` (31 MB, uncached accelerated kuseg)
/// - `0x8000_0000..0x8200_0000` (32 MB, cached kseg0)
/// - `0xA000_0000..0xA200_0000` (32 MB, uncached kseg1)
#[must_use]
pub const fn virtual_ram_offset(vaddr: u32, len: u32) -> Option<usize> {
    let ram_len = EE_RAM_LEN as u32;
    let Some(end) = vaddr.checked_add(len) else {
        return None;
    };
    if vaddr < ram_len && end <= ram_len {
        return Some(vaddr as usize);
    }
    if vaddr >= 0x2000_0000 && end <= 0x2000_0000 + ram_len {
        return Some((vaddr - 0x2000_0000) as usize);
    }
    if vaddr >= 0x3010_0000 && end <= 0x3000_0000 + ram_len {
        return Some((vaddr - 0x3000_0000) as usize);
    }
    if (vaddr >= 0x8000_0000 && end <= 0x8000_0000 + ram_len)
        || (vaddr >= 0xA000_0000 && end <= 0xA000_0000 + ram_len)
    {
        return Some(kseg_physical(vaddr) as usize);
    }
    None
}

/// Maps an EE virtual address range `[vaddr, vaddr + len)` into a byte offset
/// inside the 16 KB EE scratchpad (`0x7000_0000..0x7000_4000`, ps2tek
/// "Memory Map").
#[must_use]
pub const fn virtual_scratchpad_offset(vaddr: u32, len: u32) -> Option<usize> {
    let Some(end) = vaddr.checked_add(len) else {
        return None;
    };
    if vaddr >= SCRATCHPAD_VIRTUAL && end <= SCRATCHPAD_VIRTUAL + SCRATCHPAD_LEN {
        Some((vaddr - SCRATCHPAD_VIRTUAL) as usize)
    } else {
        None
    }
}

/// Maps an EE virtual address range `[vaddr, vaddr + len)` into either EE main
/// RAM ([`SegmentTarget::Ram`]) or EE scratchpad ([`SegmentTarget::Scratchpad`]).
#[must_use]
pub const fn virtual_segment_target(vaddr: u32, len: u32) -> Option<SegmentTarget> {
    if let Some(off) = virtual_ram_offset(vaddr, len) {
        return Some(SegmentTarget::Ram(off));
    }
    if let Some(off) = virtual_scratchpad_offset(vaddr, len) {
        return Some(SegmentTarget::Scratchpad(off));
    }
    None
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Parses and validates an ELF32 little-endian MIPS executable without copying
/// its segments yet.
///
/// Alias for [`parse`] matching the canonical title identity contract.
///
/// # Errors
/// Returns an [`ElfError`] if the image fails header, bounds, alignment, or EE
/// main RAM checks.
pub fn parse_elf(bytes: &[u8]) -> Result<ElfImage, ElfError> {
    parse(bytes)
}

/// Parses and validates an ELF32 little-endian MIPS executable without copying
/// its segments yet.
///
/// # Errors
/// Returns an [`ElfError`] if the image fails header, bounds, alignment, or EE
/// main RAM checks.
pub fn parse(bytes: &[u8]) -> Result<ElfImage, ElfError> {
    if bytes.len() < EHDR_SIZE {
        return Err(ElfError::TooShort(bytes.len()));
    }
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != ELF_MAGIC {
        return Err(ElfError::BadMagic(magic));
    }
    if bytes[4] != ELFCLASS32 {
        return Err(ElfError::UnsupportedClass(bytes[4]));
    }
    if bytes[5] != ELFDATA2LSB {
        return Err(ElfError::UnsupportedEndian(bytes[5]));
    }
    if bytes[6] != EV_CURRENT {
        return Err(ElfError::UnsupportedVersion(u32::from(bytes[6])));
    }

    let e_type = read_u16_le(bytes, 16);
    if e_type != ET_EXEC {
        return Err(ElfError::UnsupportedType(e_type));
    }
    let e_machine = read_u16_le(bytes, 18);
    if e_machine != EM_MIPS {
        return Err(ElfError::UnsupportedMachine(e_machine));
    }
    let e_version = read_u32_le(bytes, 20);
    if e_version != u32::from(EV_CURRENT) {
        return Err(ElfError::UnsupportedVersion(e_version));
    }

    let entry = read_u32_le(bytes, 24);
    let phoff = read_u32_le(bytes, 28);
    let flags = read_u32_le(bytes, 36);
    let phentsize = read_u16_le(bytes, 42);
    let phnum = read_u16_le(bytes, 44);

    if entry & 3 != 0 {
        return Err(ElfError::UnalignedEntry(entry));
    }
    if virtual_ram_offset(entry, 4).is_none() {
        return Err(ElfError::EntryOutOfRam(entry));
    }
    if phnum == 0 {
        return Err(ElfError::NoLoadableSegments);
    }
    if usize::from(phentsize) < PHDR_SIZE {
        return Err(ElfError::InvalidProgramHeaderSize(phentsize));
    }

    let ph_start = usize::try_from(phoff).map_err(|_| ElfError::ProgramHeadersOutOfBounds)?;
    let ph_stride = usize::from(phentsize);
    let ph_count = usize::from(phnum);
    let ph_total = ph_count.checked_mul(ph_stride).ok_or(ElfError::ProgramHeadersOutOfBounds)?;
    let ph_end = ph_start.checked_add(ph_total).ok_or(ElfError::ProgramHeadersOutOfBounds)?;
    if ph_end > bytes.len() {
        return Err(ElfError::ProgramHeadersOutOfBounds);
    }

    let mut segments = Vec::new();
    for index in 0..ph_count {
        let base = ph_start + index * ph_stride;
        let p_type = read_u32_le(bytes, base);
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset = read_u32_le(bytes, base + 4);
        let p_vaddr = read_u32_le(bytes, base + 8);
        let p_paddr = read_u32_le(bytes, base + 12);
        let p_filesz = read_u32_le(bytes, base + 16);
        let p_memsz = read_u32_le(bytes, base + 20);
        let p_flags = read_u32_le(bytes, base + 24);

        if p_filesz > p_memsz {
            return Err(ElfError::FileSizeExceedsMemSize {
                index,
                filesz: p_filesz,
                memsz: p_memsz,
            });
        }
        let file_offset =
            usize::try_from(p_offset).map_err(|_| ElfError::SegmentOutOfFile { index })?;
        let filesz = usize::try_from(p_filesz).map_err(|_| ElfError::SegmentOutOfFile { index })?;
        let file_end =
            file_offset.checked_add(filesz).ok_or(ElfError::SegmentOutOfFile { index })?;
        if file_end > bytes.len() {
            return Err(ElfError::SegmentOutOfFile { index });
        }
        if p_memsz == 0 {
            continue;
        }
        // Some retail PS2 executables linked with TOOL (128 MB) linker scripts
        // carry a trailing `PT_LOAD` segment in devkit extended RAM
        // (`0x0200_0000..0x0800_0000`) that does not exist on a 32 MB retail
        // console (observed on Soulcalibur II `SLUS_206.43`: segment 1 at
        // `vaddr = 0x0200_0000`, `memsz = 0x8`). Skip segments lying wholly in
        // that 32..128 MB extended RAM window rather than refusing the ELF.
        if p_vaddr >= EE_RAM_LEN as u32
            && p_vaddr.checked_add(p_memsz).is_some_and(|end| end <= 0x0800_0000)
        {
            continue;
        }
        let Some(target) = virtual_segment_target(p_vaddr, p_memsz) else {
            return Err(ElfError::SegmentOutOfRam { index, vaddr: p_vaddr, memsz: p_memsz });
        };
        let ram_offset = match target {
            SegmentTarget::Ram(off) => off,
            SegmentTarget::Scratchpad(off) => (SCRATCHPAD_VIRTUAL as usize) + off,
        };
        let memsz = usize::try_from(p_memsz).map_err(|_| ElfError::SegmentOutOfRam {
            index,
            vaddr: p_vaddr,
            memsz: p_memsz,
        })?;
        segments.push(LoadSegment {
            file_offset,
            vaddr: p_vaddr,
            paddr: p_paddr,
            target,
            ram_offset,
            filesz,
            memsz,
            flags: p_flags,
        });
    }

    if segments.is_empty() {
        return Err(ElfError::NoLoadableSegments);
    }

    Ok(ElfImage { header: ElfHeader { entry, phoff, flags, phentsize, phnum }, segments })
}

/// Copies a validated [`ElfImage`] into EE main RAM and scratchpad in two passes:
///
/// 1. Zero every segment's BSS tail (`p_filesz..p_memsz`).
/// 2. Copy every segment's initialized file bytes (`0..p_filesz`).
///
/// Doing BSS zeroing before file-data copies gives identical bytes for disjoint
/// segments while preventing a trailing `p_filesz == 0` reservation/BSS segment
/// that overlaps an earlier initialized `PT_LOAD` segment from wiping its code
/// or data (observed on *Tekken 5* `SLUS-21059`: segment 3 at
/// `0x00d05700..0x00d56800` with `filesz = 0x51100` followed by segment 4 at
/// `0x00488000..0x01bca460` with `filesz = 0`).
fn copy_segments(
    bytes: &[u8],
    image: &ElfImage,
    ram: &mut [u8],
    mut scratchpad: Option<&mut [u8]>,
) -> LoadedElf {
    let mut bss_bytes = 0usize;
    for seg in &image.segments {
        let bss = seg.memsz - seg.filesz;
        if bss > 0 {
            match seg.target {
                SegmentTarget::Ram(off) => {
                    ram[off + seg.filesz..off + seg.memsz].fill(0);
                }
                SegmentTarget::Scratchpad(off) => {
                    if let Some(spr) = scratchpad.as_deref_mut() {
                        spr[off + seg.filesz..off + seg.memsz].fill(0);
                    }
                }
            }
            bss_bytes += bss;
        }
    }

    let mut bytes_loaded = 0usize;
    for seg in &image.segments {
        if seg.filesz > 0 {
            let src = &bytes[seg.file_offset..seg.file_offset + seg.filesz];
            match seg.target {
                SegmentTarget::Ram(off) => {
                    ram[off..off + seg.filesz].copy_from_slice(src);
                }
                SegmentTarget::Scratchpad(off) => {
                    if let Some(spr) = scratchpad.as_deref_mut() {
                        spr[off..off + seg.filesz].copy_from_slice(src);
                    }
                }
            }
            bytes_loaded += seg.filesz;
        }
    }

    LoadedElf {
        entry: image.header.entry,
        segments_loaded: image.segments.len(),
        bytes_loaded,
        bss_bytes,
    }
}

/// Validates and copies an ELF32 MIPS executable into EE main RAM (32 MB) and
/// EE scratchpad RAM (16 KB at `0x7000_0000..0x7000_4000`).
///
/// Validation completes before any byte of `ram` or `scratchpad` is written, so
/// a refused ELF leaves both buffers untouched. Bytes between `p_filesz` and
/// `p_memsz` are zeroed before file bytes are copied (TIS ELF v1.2, "Program
/// Header").
///
/// # Errors
/// Returns an [`ElfError`] if `ram.len() != EE_RAM_LEN`,
/// `scratchpad.len() != EE_SCRATCHPAD_LEN`, or [`parse`] refuses the image.
pub fn load_into_memory(
    bytes: &[u8],
    ram: &mut [u8],
    scratchpad: &mut [u8],
) -> Result<LoadedElf, ElfError> {
    if ram.len() != EE_RAM_LEN {
        return Err(ElfError::WrongRamSize(ram.len()));
    }
    if scratchpad.len() != EE_SCRATCHPAD_LEN {
        return Err(ElfError::WrongScratchpadSize(scratchpad.len()));
    }
    let image = parse(bytes)?;
    Ok(copy_segments(bytes, &image, ram, Some(scratchpad)))
}

/// Validates and copies a main-RAM-only ELF32 MIPS executable into the 32 MB
/// EE main RAM.
///
/// Validation completes before any byte of `ram` is written, so a refused ELF
/// leaves `ram` untouched. ELFs containing `PT_LOAD` segments targeting EE
/// scratchpad (`0x7000_0000..0x7000_4000`) are refused with
/// [`ElfError::ScratchpadBufferRequired`]; use [`load_into_memory`] to load
/// them.
///
/// # Errors
/// Returns an [`ElfError`] if `ram.len() != EE_RAM_LEN`, if [`parse`] refuses
/// the image, or if any `PT_LOAD` segment targets EE scratchpad.
pub fn load_into_ram(bytes: &[u8], ram: &mut [u8]) -> Result<LoadedElf, ElfError> {
    if ram.len() != EE_RAM_LEN {
        return Err(ElfError::WrongRamSize(ram.len()));
    }
    let image = parse(bytes)?;
    for (index, seg) in image.segments.iter().enumerate() {
        if matches!(seg.target, SegmentTarget::Scratchpad(_)) {
            return Err(ElfError::ScratchpadBufferRequired {
                index,
                vaddr: seg.vaddr,
                memsz: seg.memsz as u32,
            });
        }
    }
    Ok(copy_segments(bytes, &image, ram, None))
}

/// Builds a minimal valid ELF32 little-endian MIPS executable for tests.
#[cfg(test)]
pub(crate) fn build_test_elf(entry: u32, segments: &[(u32, &[u8], u32)]) -> Vec<u8> {
    let phoff = EHDR_SIZE as u32;
    let phnum = segments.len() as u16;
    let mut out = vec![0u8; EHDR_SIZE + segments.len() * PHDR_SIZE];
    out[0..4].copy_from_slice(&ELF_MAGIC);
    out[4] = ELFCLASS32;
    out[5] = ELFDATA2LSB;
    out[6] = EV_CURRENT;
    out[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    out[18..20].copy_from_slice(&EM_MIPS.to_le_bytes());
    out[20..24].copy_from_slice(&u32::from(EV_CURRENT).to_le_bytes());
    out[24..28].copy_from_slice(&entry.to_le_bytes());
    out[28..32].copy_from_slice(&phoff.to_le_bytes());
    out[40..42].copy_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    out[42..44].copy_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    out[44..46].copy_from_slice(&phnum.to_le_bytes());

    for (i, &(vaddr, data, memsz)) in segments.iter().enumerate() {
        let data_off = out.len() as u32;
        out.extend_from_slice(data);
        let base = EHDR_SIZE + i * PHDR_SIZE;
        out[base..base + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&data_off.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&vaddr.to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&vaddr.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&(data.len() as u32).to_le_bytes());
        out[base + 20..base + 24].copy_from_slice(&memsz.to_le_bytes());
        out[base + 24..base + 28].copy_from_slice(&5u32.to_le_bytes());
        out[base + 28..base + 32].copy_from_slice(&4u32.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_elf_segments_are_copied_into_ram_and_bss_is_zeroed() {
        let code = [0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x04, 0x00];
        let elf = build_test_elf(0x0010_0000, &[(0x0010_0000, &code, 16)]);
        let mut ram = vec![0xAA; EE_RAM_LEN];

        let info = load_into_ram(&elf, &mut ram).expect("valid ELF loads");
        assert_eq!(
            info,
            LoadedElf { entry: 0x0010_0000, segments_loaded: 1, bytes_loaded: 8, bss_bytes: 8 }
        );
        assert_eq!(&ram[0x0010_0000..0x0010_0008], &code);
        assert_eq!(&ram[0x0010_0008..0x0010_0010], &[0u8; 8]);
        assert_eq!(ram[0x0010_0010], 0xAA);
    }

    #[test]
    fn kseg_and_uncached_virtual_addresses_map_to_physical_ram() {
        assert_eq!(virtual_ram_offset(0x0010_0000, 0x100), Some(0x0010_0000));
        assert_eq!(virtual_ram_offset(0x2010_0000, 0x100), Some(0x0010_0000));
        assert_eq!(virtual_ram_offset(0x3010_0000, 0x100), Some(0x0010_0000));
        assert_eq!(virtual_ram_offset(0x8010_0000, 0x100), Some(0x0010_0000));
        assert_eq!(virtual_ram_offset(0xA010_0000, 0x100), Some(0x0010_0000));
        // 30000000h..30100000h is not part of the 31 MB uncached accelerated window.
        assert_eq!(virtual_ram_offset(0x3000_0000, 4), None);
        // Outside 32 MB main RAM.
        assert_eq!(virtual_ram_offset(0x0200_0000, 4), None);
        assert_eq!(virtual_ram_offset(0x1FC0_0000, 4), None);
        assert_eq!(virtual_ram_offset(0x7000_0000, 4), None);
    }

    #[test]
    fn malformed_or_non_mips_elf_is_refused_without_touching_ram() {
        let mut ram = vec![0x55; EE_RAM_LEN];
        assert_eq!(parse(&[0u8; 10]), Err(ElfError::TooShort(10)));

        let mut bad = build_test_elf(0x0010_0000, &[(0x0010_0000, &[1, 2, 3, 4], 4)]);
        bad[0] = b'X';
        assert!(matches!(load_into_ram(&bad, &mut ram), Err(ElfError::BadMagic(_))));

        let mut bad_machine = build_test_elf(0x0010_0000, &[(0x0010_0000, &[1, 2, 3, 4], 4)]);
        bad_machine[18..20].copy_from_slice(&3u16.to_le_bytes());
        assert_eq!(load_into_ram(&bad_machine, &mut ram), Err(ElfError::UnsupportedMachine(3)));

        let bad_entry = build_test_elf(0x0010_0002, &[(0x0010_0000, &[1, 2, 3, 4], 4)]);
        assert_eq!(load_into_ram(&bad_entry, &mut ram), Err(ElfError::UnalignedEntry(0x0010_0002)));

        let bad_seg = build_test_elf(
            0x0010_0000,
            &[(0x0010_0000, &[1, 2, 3, 4], 4), (0x1FC0_0000, &[9, 9, 9, 9], 4)],
        );
        assert!(matches!(
            load_into_ram(&bad_seg, &mut ram),
            Err(ElfError::SegmentOutOfRam { index: 1, .. })
        ));
        assert_eq!(&ram[0x0010_0000..0x0010_0004], &[0x55; 4]);
    }

    #[test]
    fn devkit_extended_ram_segment_above_32mb_is_skipped() {
        let code = [0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x04, 0x00];
        let tail = [1, 2, 3, 4, 5, 6, 7, 8];
        let elf = build_test_elf(0x0010_0008, &[(0x0010_0000, &code, 16), (0x0200_0000, &tail, 8)]);
        let mut ram = vec![0xAA; EE_RAM_LEN];

        let info = load_into_ram(&elf, &mut ram).expect("devkit extended RAM tail is skipped");
        assert_eq!(info.segments_loaded, 1);
        assert_eq!(info.bytes_loaded, 8);
        assert_eq!(&ram[0x0010_0000..0x0010_0008], &code);
    }

    #[test]
    fn segment_with_filesz_greater_than_memsz_is_refused() {
        let elf = build_test_elf(0x0010_0000, &[(0x0010_0000, &[1, 2, 3, 4, 5, 6, 7, 8], 4)]);
        assert_eq!(
            parse(&elf),
            Err(ElfError::FileSizeExceedsMemSize { index: 0, filesz: 8, memsz: 4 })
        );
    }

    #[test]
    fn scratchpad_virtual_address_mapping_checks_16kb_bounds() {
        assert_eq!(virtual_scratchpad_offset(0x7000_0000, 0x2720), Some(0));
        assert_eq!(virtual_scratchpad_offset(0x7000_0000, 0x4000), Some(0));
        assert_eq!(virtual_scratchpad_offset(0x7000_1000, 0x3000), Some(0x1000));
        assert_eq!(virtual_scratchpad_offset(0x7000_0000, 0x4001), None);
        assert_eq!(virtual_scratchpad_offset(0x7000_3FF0, 0x20), None);
        assert_eq!(virtual_scratchpad_offset(0x6FFF_FFFC, 4), None);
        assert_eq!(virtual_scratchpad_offset(0x7000_4000, 4), None);
        assert_eq!(virtual_scratchpad_offset(0xFFFF_FFFC, 8), None);

        assert_eq!(
            virtual_segment_target(0x0010_0000, 0x100),
            Some(SegmentTarget::Ram(0x0010_0000))
        );
        assert_eq!(
            virtual_segment_target(0x7000_0080, 0x6B8),
            Some(SegmentTarget::Scratchpad(0x80))
        );
        assert_eq!(virtual_segment_target(0x7000_0000, 0x4001), None);
    }

    #[test]
    fn scratchpad_pt_load_segments_load_data_and_zero_bss_in_load_into_memory() {
        let code = [0x08, 0x00, 0xE0, 0x03, 0x00, 0x00, 0x00, 0x00];
        let spr_data = [0xDE, 0xAD, 0xBE, 0xEF];
        let elf = build_test_elf(
            0x0010_0000,
            &[(0x0010_0000, &code, 16), (0x7000_0000, &[], 0x6B8), (0x7000_1000, &spr_data, 0x20)],
        );
        let parsed = parse(&elf).expect("scratchpad segments parse cleanly");
        assert_eq!(parsed.segments.len(), 3);
        assert_eq!(parsed.segments[0].target, SegmentTarget::Ram(0x0010_0000));
        assert_eq!(parsed.segments[1].target, SegmentTarget::Scratchpad(0));
        assert_eq!(parsed.segments[1].ram_offset, 0x7000_0000);
        assert_eq!(parsed.segments[2].target, SegmentTarget::Scratchpad(0x1000));
        assert_eq!(parsed.segments[2].ram_offset, 0x7000_1000);

        let mut ram = vec![0xAA; EE_RAM_LEN];
        let mut spr = vec![0xBB; EE_SCRATCHPAD_LEN];
        let info = load_into_memory(&elf, &mut ram, &mut spr).expect("loads into RAM + SPR");
        assert_eq!(
            info,
            LoadedElf {
                entry: 0x0010_0000,
                segments_loaded: 3,
                bytes_loaded: 12,
                bss_bytes: 8 + 0x6B8 + 0x1C,
            }
        );
        assert_eq!(&ram[0x0010_0000..0x0010_0008], &code);
        assert_eq!(&ram[0x0010_0008..0x0010_0010], &[0u8; 8]);
        assert!(spr[0..0x6B8].iter().all(|&b| b == 0));
        assert_eq!(spr[0x6B8], 0xBB);
        assert_eq!(&spr[0x1000..0x1004], &spr_data);
        assert!(spr[0x1004..0x1020].iter().all(|&b| b == 0));
        assert_eq!(spr[0x1020], 0xBB);

        // Legacy RAM-only loader refuses scratchpad segments atomically.
        let mut ram_only = vec![0xCC; EE_RAM_LEN];
        assert_eq!(
            load_into_ram(&elf, &mut ram_only),
            Err(ElfError::ScratchpadBufferRequired { index: 1, vaddr: 0x7000_0000, memsz: 0x6B8 })
        );
        assert_eq!(&ram_only[0x0010_0000..0x0010_0008], &[0xCC; 8]);
    }

    #[test]
    fn load_into_memory_validates_atomically_before_writing_ram_or_scratchpad() {
        let mut ram = vec![0x55; EE_RAM_LEN];
        let mut spr = vec![0x66; EE_SCRATCHPAD_LEN];

        let bad_spr_size = build_test_elf(
            0x0010_0000,
            &[(0x7000_0000, &[1, 2, 3, 4], 4), (0x7000_2000, &[], 0x2001)],
        );
        assert_eq!(
            load_into_memory(&bad_spr_size, &mut ram, &mut spr),
            Err(ElfError::SegmentOutOfRam { index: 1, vaddr: 0x7000_2000, memsz: 0x2001 })
        );
        assert_eq!(&spr[0..4], &[0x66; 4]);

        let valid = build_test_elf(0x0010_0000, &[(0x0010_0000, &[1, 2, 3, 4], 4)]);
        let mut short_spr = vec![0x77; EE_SCRATCHPAD_LEN - 1];
        assert_eq!(
            load_into_memory(&valid, &mut ram, &mut short_spr),
            Err(ElfError::WrongScratchpadSize(EE_SCRATCHPAD_LEN - 1))
        );
        assert_eq!(&ram[0x0010_0000..0x0010_0004], &[0x55; 4]);
    }

    #[test]
    fn trailing_overlapping_bss_segment_does_not_wipe_earlier_initialized_segment() {
        // Mirrors retail packed ELF layouts (e.g. Tekken 5 SLUS-21059) where an
        // initialized PT_LOAD segment sits inside a trailing filesz=0 BSS
        // reservation segment.
        let payload = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let spr_payload = [0xA1, 0xB2, 0xC3, 0xD4];
        let elf = build_test_elf(
            0x0010_0000,
            &[
                (0x0010_0000, &[0x00, 0x00, 0x00, 0x00], 4),
                (0x00D0_5700, &payload, payload.len() as u32),
                (0x0048_8000, &[], 0x0090_0000),
                (0x7000_0100, &spr_payload, spr_payload.len() as u32),
                (0x7000_0000, &[], 0x400),
            ],
        );
        let mut ram = vec![0xEE; EE_RAM_LEN];
        let mut spr = vec![0xDD; EE_SCRATCHPAD_LEN];

        let info = load_into_memory(&elf, &mut ram, &mut spr).expect("overlapping segments load");
        assert_eq!(info.segments_loaded, 5);
        assert_eq!(info.bytes_loaded, 4 + payload.len() + spr_payload.len());
        // Initialized payload in RAM is preserved while surrounding BSS is zeroed.
        assert_eq!(&ram[0x00D0_5700..0x00D0_5708], &payload);
        assert_eq!(ram[0x0048_8000], 0);
        assert_eq!(ram[0x00D0_56FF], 0);
        assert_eq!(ram[0x00D0_5708], 0);
        assert_eq!(ram[0x00D8_7FFF], 0);
        assert_eq!(ram[0x00D8_8000], 0xEE);
        // Same guarantee inside EE scratchpad.
        assert_eq!(&spr[0x0100..0x0104], &spr_payload);
        assert_eq!(spr[0x0000], 0);
        assert_eq!(spr[0x00FF], 0);
        assert_eq!(spr[0x0104], 0);
        assert_eq!(spr[0x03FF], 0);
        assert_eq!(spr[0x0400], 0xDD);
    }

    #[test]
    fn load_into_ram_also_preserves_initialized_segment_overlapped_by_bss() {
        let payload = [0x10, 0x20, 0x30, 0x40];
        let elf = build_test_elf(
            0x0010_0000,
            &[(0x0010_0000, &[0; 4], 4), (0x0020_0100, &payload, 4), (0x0020_0000, &[], 0x400)],
        );
        let mut ram = vec![0xFF; EE_RAM_LEN];
        load_into_ram(&elf, &mut ram).expect("RAM-only ELF with overlapping BSS loads");
        assert_eq!(&ram[0x0020_0100..0x0020_0104], &payload);
        assert_eq!(ram[0x0020_0000], 0);
        assert_eq!(ram[0x0020_00FF], 0);
        assert_eq!(ram[0x0020_0104], 0);
        assert_eq!(ram[0x0020_03FF], 0);
        assert_eq!(ram[0x0020_0400], 0xFF);
    }
}
