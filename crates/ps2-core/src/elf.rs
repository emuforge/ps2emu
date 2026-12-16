//! ELF32 little-endian MIPS loader for sideloading executables into EE main RAM.
//!
//! Every constant and field layout in this module is from the public Tool
//! Interface Standard (TIS) Executable and Linking Format (ELF) Specification,
//! Version 1.2 (May 1995), Book I ("ELF Header" and "Program Header").
//!
//! EE virtual-to-physical main RAM address ranges are from ps2tek ("Memory Map")
//! and [`ps2_ee::kseg_physical`].

use std::fmt;

use ps2_ee::kseg_physical;
use ps2_types::map::{REGIONS, Region};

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
    /// Physical byte offset in EE main RAM where this segment is copied.
    pub ram_offset: usize,
    /// Number of bytes copied from the ELF file (`p_filesz`).
    pub filesz: usize,
    /// Total number of bytes occupied in memory (`p_memsz`); bytes past `filesz` are zeroed.
    pub memsz: usize,
    /// Segment flags (`p_flags`).
    pub flags: u32,
}

/// A validated ELF32 MIPS executable ready to load into EE main RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfImage {
    /// Parsed ELF32 header.
    pub header: ElfHeader,
    /// Non-empty `PT_LOAD` segments mapped into EE main RAM, in header order.
    pub segments: Vec<LoadSegment>,
}

/// Summary of an ELF image after it has been copied into EE main RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedElf {
    /// Entry point virtual address (`e_entry`).
    pub entry: u32,
    /// Number of `PT_LOAD` segments copied into main RAM.
    pub segments_loaded: usize,
    /// Total file bytes copied into main RAM.
    pub bytes_loaded: usize,
    /// Total BSS tail bytes zero-filled in main RAM.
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
    /// A `PT_LOAD` segment does not fit inside the 32 MB EE main RAM.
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
                "ELF segment {index} (vaddr 0x{vaddr:08x}, memsz 0x{memsz:x}) is outside EE main RAM"
            ),
            Self::NoLoadableSegments => write!(f, "ELF has no non-empty PT_LOAD segments"),
            Self::WrongRamSize(n) => write!(f, "EE RAM buffer is {n} bytes; expected {EE_RAM_LEN}"),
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
        let Some(ram_offset) = virtual_ram_offset(p_vaddr, p_memsz) else {
            return Err(ElfError::SegmentOutOfRam { index, vaddr: p_vaddr, memsz: p_memsz });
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

/// Validates and copies an ELF32 MIPS executable into the 32 MB EE main RAM.
///
/// Validation completes before any byte of `ram` is written, so a refused ELF
/// leaves `ram` untouched. Bytes between `p_filesz` and `p_memsz` are zeroed as
/// required by TIS ELF v1.2 ("Program Header").
///
/// # Errors
/// Returns an [`ElfError`] if `ram.len() != EE_RAM_LEN` or if [`parse`] refuses
/// the image.
pub fn load_into_ram(bytes: &[u8], ram: &mut [u8]) -> Result<LoadedElf, ElfError> {
    if ram.len() != EE_RAM_LEN {
        return Err(ElfError::WrongRamSize(ram.len()));
    }
    let image = parse(bytes)?;
    let mut bytes_loaded = 0usize;
    let mut bss_bytes = 0usize;
    for seg in &image.segments {
        let src = &bytes[seg.file_offset..seg.file_offset + seg.filesz];
        ram[seg.ram_offset..seg.ram_offset + seg.filesz].copy_from_slice(src);
        let bss = seg.memsz - seg.filesz;
        if bss > 0 {
            ram[seg.ram_offset + seg.filesz..seg.ram_offset + seg.memsz].fill(0);
        }
        bytes_loaded += seg.filesz;
        bss_bytes += bss;
    }
    Ok(LoadedElf {
        entry: image.header.entry,
        segments_loaded: image.segments.len(),
        bytes_loaded,
        bss_bytes,
    })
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
        let elf =
            build_test_elf(0x0010_0008, &[(0x0010_0000, &code, 16), (0x0200_0000, &tail, 8)]);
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
}
