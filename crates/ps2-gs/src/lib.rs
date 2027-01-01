//! The Graphics Synthesizer: its 4 MB local memory, exact 1x software
//! renderer, host/local/VRAM transfers, privileged registers, and display
//! controller (PCRTC) picture output and video timing.
//!
//! The GS takes register writes and image data from the GIF
//! ([`ps2_types::gif::GsInput`]). Its privileged registers are a
//! [`ps2_types::bus::Device`] at [`ps2_types::map::Region::GsPrivileged`],
//! at the offsets of [`Privileged`]. The video timing raises the vertical
//! blank start and end lines on both processors ([`ps2_types::irq::EeIrq`] and
//! [`ps2_types::irq::IopIrq`]).
//!
//! All documented register addresses, formats, and formulas come from ps2tek
//! at the commit named in `docs/hw/README.md`, with `SIGNAL`/`LABEL` masked
//! `SIGLBLID` updates and `CSR[SIGNAL]` write-1-to-clear behavior verified
//! against `ps2autotests` (`97469ff`), and PCRTC display readout (`PMODE`,
//! `DISPFB1/2`, `DISPLAY1/2`) matching `FRAME` page/block/PSM units and game
//! boundary observations. Items not yet settled (the GS's own clock, remaining
//! `CSR`/`IMR` and PCRTC register bit layouts, intra-page VRAM and CSM1 CLUT
//! swizzle tables, and `CLAMP`/`TEXA`/`DIMX`/`DTHE`/`PABE`/`FBA`/`SCANMSK`
//! bit layouts) remain listed in `docs/hw/gs.md`.
#![forbid(unsafe_code)]

pub mod backend;
pub mod crtc;
pub mod raster;
pub mod regs;
pub mod texture;
pub mod transfer;
pub mod vram;
pub mod words;

pub use backend::{GsBackend, GsDeinterlaceMode, GsDrawPrim, GsRenderConfig, GsTextureFilter};
pub use crtc::{DisplayCircuit, VideoStandard, VideoTiming, pcrtc_display_circuit};
pub use vram::VRAM_LEN;

use forge_state::{StateIo, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::gif::{GsInput, VertexLayout, VertexTexture};
use ps2_types::irq::{EeIrq, IopIrq, Lines};
use ps2_types::sched::Timed;
use raster::{DrawEnv, draw_primitive};
use regs::{Context, DrawAttrs, PrimType, Tex0Config, TransferState, Vertex, reg};
use texture::ClutCache;

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"GS  ";
/// The savestate section's version.
pub const VERSION: u32 = 2;

/// `GS_CSR` bit 0 (`SIGNAL`): set on internal `SIGNAL` (`60h`) write, cleared
/// by writing `1` (`ps2autotests` `97469ff`, `gs/signal.elf`).
pub const CSR_SIGNAL: u64 = 1 << 0;
/// `GS_CSR` bit 1 (`FINISH`): set on internal `FINISH` (`61h`) write, cleared
/// by writing `1`.
pub const CSR_FINISH: u64 = 1 << 1;
/// `GS_CSR` bit 2 (`HSINT`): HSync event bit, cleared by writing `1`.
pub const CSR_HSINT: u64 = 1 << 2;
/// `GS_CSR` bit 3 (`VSINT`): VSync event bit, set on VBlank start and cleared
/// by writing `1`.
pub const CSR_VSINT: u64 = 1 << 3;
/// `GS_CSR` bit 4 (`EDWINT`): rectangular write termination event, W1C.
pub const CSR_EDWINT: u64 = 1 << 4;
/// Mask of write-1-to-clear event status bits in `GS_CSR`.
const CSR_W1C_MASK: u64 = CSR_SIGNAL | CSR_FINISH | CSR_HSINT | CSR_VSINT | CSR_EDWINT;
/// `GS_CSR` bit 9 (`RESET`): write `1` to reset GS drawing/transfer pipelines.
pub const CSR_RESET: u64 = 1 << 9;
/// `GS_CSR` bit 13 (`FIELD`): currently displayed field (`0` = even, `1` = odd).
pub const CSR_FIELD: u64 = 1 << 13;
/// `GS_CSR` bits 15:14 (`FIFO`): `01b` = GIF/GS FIFO empty.
pub const CSR_FIFO_EMPTY: u64 = 1 << 14;
/// Read-only GS identification (`ID = 0x55`, `REV = 0x1B`) in `GS_CSR[31:16]`.
const CSR_REV_ID: u64 = (0x55u64 << 24) | (0x1Bu64 << 16);
/// `GS_IMR` bit 8 (`SIGMSK`): when `0`, a `SIGNAL` event raises `EeIrq::Gs`;
/// when `1`, it is masked.
pub const IMR_SIGMSK: u64 = 1 << 8;
/// `GS_IMR` bit 9 (`FINISHMSK`): when `0`, a `FINISH` event raises `EeIrq::Gs`;
/// when `1`, it is masked.
pub const IMR_FINISHMSK: u64 = 1 << 9;

/// A privileged register, in the order of their offsets (ps2tek, "I/O Maps").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs, reason = "each variant is the register of that name")]
pub enum Privileged {
    Pmode,
    Smode1,
    Smode2,
    Srfsh,
    Synch1,
    Synch2,
    Syncv,
    Dispfb1,
    Display1,
    Dispfb2,
    Display2,
    Extbuf,
    Extdata,
    Extwrite,
    Bgcolor,
    Csr,
    Imr,
    Busdir,
    Siglblid,
}

impl Privileged {
    /// Every register, in the order of their offsets.
    pub const ALL: [Self; 19] = [
        Self::Pmode,
        Self::Smode1,
        Self::Smode2,
        Self::Srfsh,
        Self::Synch1,
        Self::Synch2,
        Self::Syncv,
        Self::Dispfb1,
        Self::Display1,
        Self::Dispfb2,
        Self::Display2,
        Self::Extbuf,
        Self::Extdata,
        Self::Extwrite,
        Self::Bgcolor,
        Self::Csr,
        Self::Imr,
        Self::Busdir,
        Self::Siglblid,
    ];

    /// Its offset in [`ps2_types::map::Region::GsPrivileged`]: 00h to E0h in
    /// steps of 10h up to `BGCOLOR`, then 1000h, 1010h, 1040h and 1080h.
    #[must_use]
    pub const fn offset(self) -> u32 {
        match self {
            Self::Csr => 0x1000,
            Self::Imr => 0x1010,
            Self::Busdir => 0x1040,
            Self::Siglblid => 0x1080,
            other => other as u32 * 0x10,
        }
    }

    /// Looks up a privileged register by its 16-byte-aligned offset in
    /// [`ps2_types::map::Region::GsPrivileged`].
    #[must_use]
    pub const fn from_offset(offset: u32) -> Option<Self> {
        match offset & !0xF {
            0x0000 => Some(Self::Pmode),
            0x0010 => Some(Self::Smode1),
            0x0020 => Some(Self::Smode2),
            0x0030 => Some(Self::Srfsh),
            0x0040 => Some(Self::Synch1),
            0x0050 => Some(Self::Synch2),
            0x0060 => Some(Self::Syncv),
            0x0070 => Some(Self::Dispfb1),
            0x0080 => Some(Self::Display1),
            0x0090 => Some(Self::Dispfb2),
            0x00A0 => Some(Self::Display2),
            0x00B0 => Some(Self::Extbuf),
            0x00C0 => Some(Self::Extdata),
            0x00D0 => Some(Self::Extwrite),
            0x00E0 => Some(Self::Bgcolor),
            0x1000 => Some(Self::Csr),
            0x1010 => Some(Self::Imr),
            0x1040 => Some(Self::Busdir),
            0x1080 => Some(Self::Siglblid),
            _ => None,
        }
    }
}

/// The GS's state.
///
/// All drawing, transfer, CLUT, and video-timing state is plain data stored in
/// one `forge-state` section. `vram` is allocated once at construction by
/// [`Gs::new`] and never reallocated while running.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gs {
    /// The cycle the GS has caught up to.
    pub at: u64,
    /// Its 4 MB local memory.
    pub vram: Vec<u8>,
    /// The privileged registers, as [`Privileged::ALL`] orders them.
    pub privileged: [u64; 19],
    /// Selected video standard (NTSC or PAL).
    pub standard: VideoStandard,
    /// EE cycles elapsed within the current video frame (`0..frame_cycles`).
    pub frame_cycle: u64,
    /// Whether the display controller is currently in vertical blank.
    pub in_vblank: bool,
    /// Interlaced field parity toggled at each vertical blank start.
    pub odd_field: bool,
    /// Total completed video frames since power-on.
    pub frame_count: u64,
    /// Raised EE interrupt lines (`Lines` bitmask: `VblankStart`, `VblankEnd`,
    /// `Gs`).
    pub ee_irqs: u32,
    /// Raised IOP interrupt lines (`Lines` bitmask: `VblankStart`,
    /// `VblankEnd`).
    pub iop_irqs: u32,
    /// `00h` `PRIM`.
    pub prim: u64,
    /// `01h` `RGBAQ`.
    pub rgbaq: u64,
    /// `02h` `ST` (lower 8 bits of both `S` and `T` zeroed on write).
    pub st: u64,
    /// `03h` `UV`.
    pub uv: u64,
    /// `0Ah` `FOG` (`F` value, bits 0..=7).
    pub fog: u8,
    /// `1Ah` `PRMODECONT`.
    pub prmodecont: u64,
    /// `1Bh` `PRMODE`.
    pub prmode: u64,
    /// `1Ch` `TEXCLUT`.
    pub texclut: u64,
    /// `22h` `SCANMSK`.
    pub scanmsk: u64,
    /// `3Bh` `TEXA`.
    pub texa: u64,
    /// `3Dh` `FOGCOL`.
    pub fogcol: u64,
    /// `44h` `DIMX`.
    pub dimx: u64,
    /// `45h` `DTHE`.
    pub dthe: u64,
    /// `46h` `COLCLAMP`.
    pub colclamp: u64,
    /// `49h` `PABE`.
    pub pabe: u64,
    /// `60h` `SIGNAL` (low 32 bits = ID, high 32 bits = mask; updates
    /// `SIGLBLID[31:0]` and sets `CSR[SIGNAL]`, `ps2autotests` `gs/signal.elf`).
    pub signal_reg: u64,
    /// `61h` `FINISH` (event/IRQ bit layout in `CSR`/`IMR` not in ps2tek).
    pub finish_reg: u64,
    /// `62h` `LABEL` (low 32 bits = ID, high 32 bits = mask; updates
    /// `SIGLBLID[63:32]`, `ps2autotests` `gs/label.elf`).
    pub label_reg: u64,
    /// Drawing contexts 1 (`[0]`) and 2 (`[1]`).
    pub contexts: [Context; 2],
    /// Active transfer registers and pixel cursor.
    pub transfer: TransferState,
    /// On-chip CLUT cache and `CBP0`/`CBP1` pointers.
    pub clut: ClutCache,
    /// Vertex queue (up to 3 vertices for triangles).
    pub vtx_queue: [Vertex; 3],
    /// Number of valid vertices currently in `vtx_queue` (`0..=2`).
    pub vtx_count: u8,
    /// Optional hardware rendering backend and non-serialized host caches
    /// (not part of savestates).
    backend: backend::BackendSlot,
    /// Tracks pending Host->Local VRAM writes so the backend syncs lazily.
    vram_cpu_dirty: bool,
    /// Cached decoded `PRIM`/`PRMODE`/`PRMODECONT` attributes (not part of savestates).
    cached_attrs: DrawAttrs,
}

state_struct!(Gs {
    at,
    vram,
    privileged,
    standard,
    frame_cycle,
    in_vblank,
    odd_field,
    frame_count,
    ee_irqs,
    iop_irqs,
    prim,
    rgbaq,
    st,
    uv,
    fog,
    prmodecont,
    prmode,
    texclut,
    scanmsk,
    texa,
    fogcol,
    dimx,
    dthe,
    colclamp,
    pabe,
    signal_reg,
    finish_reg,
    label_reg,
    contexts,
    transfer,
    clut,
    vtx_queue,
    vtx_count,
} skip {
    backend,
    vram_cpu_dirty,
    cached_attrs,
});

/// Maximum vertex-to-vertex X or Y span of an edge-setup GS primitive
/// (triangles and lines) in 12.4 fixed-point (`0x8000` = `2048.0` pixels).
/// Edge-setup primitives whose bounding span reaches or exceeds 2048 pixels
/// overflow the 16-bit signed 12.4 edge delta (such as off-screen vertices that
/// wrapped across the 4096-pixel `XYZ2` boundary) and are discarded without
/// drawing. Axis-aligned `Sprite` and `Point` primitives span the full
/// 4096x4096 primitive coordinate space clipped by `SCISSOR`.
const MAX_PRIM_SPAN_12_4: i32 = 0x8000;

#[inline(always)]
fn prim_exceeds_guard_band(prim_type: PrimType, vertices: &[Vertex; 3], count: u8) -> bool {
    if count < 2 || matches!(prim_type, PrimType::Sprite | PrimType::Point) {
        return false;
    }
    let v0 = vertices[0];
    let v1 = vertices[1];
    let (mut min_x, mut max_x) = if v0.sx <= v1.sx { (v0.sx, v1.sx) } else { (v1.sx, v0.sx) };
    let (mut min_y, mut max_y) = if v0.sy <= v1.sy { (v0.sy, v1.sy) } else { (v1.sy, v0.sy) };
    if count >= 3 {
        let v2 = vertices[2];
        if v2.sx < min_x {
            min_x = v2.sx;
        } else if v2.sx > max_x {
            max_x = v2.sx;
        }
        if v2.sy < min_y {
            min_y = v2.sy;
        } else if v2.sy > max_y {
            max_y = v2.sy;
        }
    }
    (max_x - min_x) >= MAX_PRIM_SPAN_12_4 || (max_y - min_y) >= MAX_PRIM_SPAN_12_4
}

/// What the vertices of a strip have in common, found without a branch for each.
struct Common {
    /// Has a bit above the lowest 15 if a vertex is so far out that a triangle could be too
    /// large to draw.
    far: u32,
    max_y: i32,
    /// Negative if an alpha is outside `alphas`.
    alpha: i32,
    alphas: (i32, i32),
}

impl Common {
    fn new((min, max): (u8, u8)) -> Self {
        Self { far: 0, max_y: i32::MIN, alpha: 0, alphas: (i32::from(min), i32::from(max)) }
    }

    #[inline(always)]
    fn add(&mut self, x: i32, y: i32, a: u32) {
        const HALF: i32 = MAX_PRIM_SPAN_12_4 / 2;
        self.far |= (x + HALF) as u32 | (y + HALF) as u32;
        self.max_y = self.max_y.max(y);
        self.alpha |= (a as i32 - self.alphas.0) | (self.alphas.1 - a as i32);
    }
}

impl Gs {
    /// Creates a new GS with its 4 MB VRAM allocated once at power-on.
    ///
    /// `PRMODECONT` defaults to `1` (`PRIM` supplies drawing attributes),
    /// `COLCLAMP` defaults to `1` (clamp RGB to `[0, 255]`), and `TEXA`
    /// defaults to `TA0 = 0x00, AEM = 0, TA1 = 0x80`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vram: vec![0u8; VRAM_LEN],
            prmodecont: 1,
            colclamp: 1,
            texa: 0x0000_0080_0000_0000,
            cached_attrs: DrawAttrs::decode(0, 0, 1),
            ..Self::default()
        }
    }

    #[inline(always)]
    fn bump_draw_state_gen(&mut self) {
        self.backend.draw_state_gen = self.backend.draw_state_gen.wrapping_add(1).max(1);
    }

    #[inline]
    fn reload_clut_for_tex0(&mut self, tex0_raw: u64) {
        let tex0 = Tex0Config::from_u64(tex0_raw);
        if tex0.cld == 0 || tex0.cld > 5 {
            return;
        }
        let count = tex0.psm.clut_entries();
        if count == 0 {
            return;
        }
        // Apply CBP0/CBP1 tracking for CLD=2..=5 before checking skip eligibility.
        let cbp16 = tex0.cbp as u16;
        let should_reload = match tex0.cld {
            1 => true,
            2 => {
                self.clut.cbp0 = cbp16;
                true
            }
            3 => {
                self.clut.cbp1 = cbp16;
                true
            }
            4 if cbp16 != self.clut.cbp0 => {
                self.clut.cbp0 = cbp16;
                true
            }
            5 if cbp16 != self.clut.cbp1 => {
                self.clut.cbp1 = cbp16;
                true
            }
            _ => false,
        };
        if !should_reload {
            return;
        }
        if !tex0.csm2 {
            let is_16bit = matches!(tex0.cpsm, vram::Psm::Ct16 | vram::Psm::Ct16S);
            let texa_key = if is_16bit { self.texa } else { 0 };
            let key = (tex0.cbp, tex0.cpsm as u8, tex0.csa, count == 256, texa_key);
            let span_blocks = if count == 256 { if is_16bit { 2u32 } else { 4u32 } } else { 1u32 };
            let p0 = ((tex0.cbp >> 5) & 511) as usize;
            let p1 = (((tex0.cbp + span_blocks - 1) >> 5) & 511) as usize;
            let dirty0 = (self.backend.clut_dirty_pages[p0 >> 6] & (1u64 << (p0 & 63))) != 0;
            let dirty1 = (self.backend.clut_dirty_pages[p1 >> 6] & (1u64 << (p1 & 63))) != 0;
            if !dirty0 && !dirty1 && self.backend.last_clut_reload == Some(key) {
                return;
            }
            let mut reload_cfg = tex0;
            reload_cfg.cld = 1;
            self.clut.maybe_reload(&self.vram, reload_cfg, self.texclut, self.texa);
            self.backend.clut_dirty_pages[p0 >> 6] &= !(1u64 << (p0 & 63));
            self.backend.clut_dirty_pages[p1 >> 6] &= !(1u64 << (p1 & 63));
            self.backend.last_clut_reload = Some(key);
        } else {
            let mut reload_cfg = tex0;
            reload_cfg.cld = 1;
            self.clut.maybe_reload(&self.vram, reload_cfg, self.texclut, self.texa);
            self.backend.last_clut_reload = None;
        }
    }

    /// Saves or loads the GS's section (preserving v1 load compatibility).
    ///
    /// The local memory in it is complete with any renderer: what an attached
    /// [`GsBackend`] drew is read back for the save, and `self.vram` is left as
    /// it is.
    pub fn state_section(&mut self, io: &mut StateIo) {
        let live_vram = if io.loading() { None } else { self.swap_in_complete_vram() };
        io.section(SECTION, VERSION, |io, version| {
            io.io(self);
            if version >= 2 {
                io.io(&mut self.clut.entries_hi);
            } else if io.loading() {
                self.clut.entries_hi = [0; texture::CLUT_ENTRIES];
            }
        });
        if let Some(vram) = live_vram {
            self.vram = vram;
        }
        if io.loading() {
            let timing = self.standard.timing();
            self.frame_cycle %= timing.frame_cycles();
            self.in_vblank = self.frame_cycle >= timing.vblank_start_cycle();
            self.vtx_count = self.vtx_count.min(2);
            self.transfer.trxdir = self.transfer.trxdir.min(3);
            self.transfer.tx = self.transfer.tx.min(0xFFF);
            self.transfer.ty = self.transfer.ty.min(0xFFF);
            self.transfer.carry_len = self.transfer.carry_len.min(2);
            self.prmodecont &= 1;
            self.colclamp &= 1;
            self.cached_attrs = DrawAttrs::decode(self.prim, self.prmode, self.prmodecont);
            self.backend.draw_state_gen = 1;
            self.backend.clut_dirty_pages = [u64::MAX; 8];
            self.backend.last_clut_reload = None;
            self.vram_cpu_dirty = false;
            self.backend.dirty_pages = [0; 8];
            self.backend.dirty_blocks = [0; 512];
            self.backend.transfer_marked = false;
            if let Some(backend) = self.backend.get() {
                backend.on_load_state(&self.vram, &self.clut);
            }
        }
    }

    /// The 4 MB local memory as the console would have it now, whichever
    /// renderer is attached.
    #[must_use]
    pub fn complete_vram(&mut self) -> Vec<u8> {
        self.flush_dirty_vram_to_backend();
        let complete = self.backend.get().and_then(|b| b.snapshot_vram(&self.vram));
        complete.unwrap_or_else(|| self.vram.clone())
    }

    /// Puts the backend's complete local memory in `self.vram` and returns the
    /// memory that was there, or `None` when that is complete already.
    fn swap_in_complete_vram(&mut self) -> Option<Vec<u8>> {
        self.flush_dirty_vram_to_backend();
        let complete = self.backend.get()?.snapshot_vram(&self.vram)?;
        Some(std::mem::replace(&mut self.vram, complete))
    }

    /// Resets GS state to power-on defaults for `standard`, reusing the 4 MB
    /// VRAM allocation and preserving any attached [`GsBackend`].
    pub fn reset(&mut self, standard: VideoStandard) {
        let mut vram = std::mem::take(&mut self.vram);
        vram.fill(0);
        if vram.len() != VRAM_LEN {
            vram.resize(VRAM_LEN, 0);
        }
        let mut backend = std::mem::take(&mut self.backend);
        *self = Self {
            vram,
            prmodecont: 1,
            colclamp: 1,
            texa: 0x0000_0080_0000_0000,
            standard,
            cached_attrs: DrawAttrs::decode(0, 0, 1),
            ..Self::default()
        };
        if let Some(b) = backend.get() {
            b.on_load_state(&self.vram, &self.clut);
        }
        backend.dirty_pages = [0; 8];
        backend.dirty_blocks = [0; 512];
        backend.transfer_marked = false;
        backend.draw_state_gen = 1;
        backend.clut_dirty_pages = [u64::MAX; 8];
        backend.last_clut_reload = None;
        self.backend = backend;
    }

    /// Attaches or detaches an optional hardware rendering backend (e.g. Vulkan).
    pub fn set_backend(&mut self, mut backend: Option<Box<dyn GsBackend>>) {
        if let Some(b) = backend.as_deref_mut() {
            b.on_load_state(&self.vram, &self.clut);
        }
        self.vram_cpu_dirty = false;
        self.backend = backend::BackendSlot::new(backend);
    }

    /// Detaches and returns any attached hardware rendering backend without
    /// altering guest GS state.
    pub fn take_backend(&mut self) -> Option<Box<dyn GsBackend>> {
        self.backend.dirty_pages = [0; 8];
        self.backend.dirty_blocks = [0; 512];
        self.backend.transfer_marked = false;
        self.backend.take()
    }

    /// Returns a mutable reference to the attached hardware backend, if any.
    pub fn backend_mut(&mut self) -> Option<&mut dyn GsBackend> {
        self.backend.get()
    }

    /// Returns `true` when a hardware rendering backend is attached.
    #[must_use]
    pub fn has_backend(&self) -> bool {
        self.backend.is_some()
    }

    #[inline]
    fn mark_current_transfer_dirty(&mut self) {
        if self.backend.transfer_marked {
            return;
        }
        let (w, h) = self.transfer.size();
        let (dsax, dsay) = self.transfer.dst_pos();
        if self.backend.is_some() {
            let mut pages = [0u64; 8];
            vram::mark_rect_blocks(
                self.transfer.dbp(),
                self.transfer.dbw(),
                self.transfer.dpsm(),
                dsax,
                dsay,
                w,
                h,
                &mut pages,
                &mut self.backend.dirty_blocks,
            );
            for i in 0..8 {
                self.backend.clut_dirty_pages[i] |= pages[i];
                self.backend.dirty_pages[i] |= pages[i];
            }
        } else {
            let mask = vram::rect_page_mask(
                self.transfer.dbp(),
                self.transfer.dbw(),
                self.transfer.dpsm(),
                dsax,
                dsay,
                w,
                h,
            );
            for (dst, src) in self.backend.clut_dirty_pages.iter_mut().zip(mask) {
                *dst |= src;
            }
        }
        self.backend.transfer_marked = true;
    }

    #[inline]
    fn flush_dirty_vram_to_backend(&mut self) {
        if !self.vram_cpu_dirty {
            return;
        }
        self.backend.flush_vram(&self.vram);
        self.vram_cpu_dirty = false;
    }

    /// Selects the video standard (`NTSC` or `PAL`), keeping `frame_cycle` in
    /// bounds for the new timing.
    pub fn set_standard(&mut self, standard: VideoStandard) {
        self.standard = standard;
        let timing = standard.timing();
        self.frame_cycle %= timing.frame_cycles();
        self.in_vblank = self.frame_cycle >= timing.vblank_start_cycle();
    }

    /// Current scanline within the video frame (`0..timing.lines()`).
    #[must_use]
    pub const fn current_scanline(&self) -> u32 {
        let line_cycles = self.standard.timing().ee_cycles_per_line();
        (self.frame_cycle / line_cycles) as u32
    }

    /// Reads one privileged register directly by variant.
    #[must_use]
    pub const fn privileged_reg(&self, reg: Privileged) -> u64 {
        self.privileged[reg as usize]
    }

    /// Writes one privileged register directly by variant.
    pub const fn set_privileged_reg(&mut self, reg: Privileged, value: u64) {
        self.privileged[reg as usize] = value;
    }

    /// Takes the EE interrupt lines raised by the GS since the last call
    /// (vertical blank start/end, and GS events).
    #[must_use]
    pub fn take_ee_irqs(&mut self) -> u32 {
        let mut lines = Lines(self.ee_irqs);
        let taken = lines.take();
        self.ee_irqs = lines.0;
        taken
    }

    /// Takes the IOP interrupt lines raised by the GS since the last call
    /// (vertical blank start/end).
    #[must_use]
    pub fn take_iop_irqs(&mut self) -> u32 {
        let mut lines = Lines(self.iop_irqs);
        let taken = lines.take();
        self.iop_irqs = lines.0;
        taken
    }

    /// Resolves the active 1x [`DisplayCircuit`] from the PCRTC privileged
    /// registers (`PMODE`, `DISPFB1/2`, `DISPLAY1/2`), falling back to drawing
    /// context 1 (`FRAME_1`) when PCRTC has not been configured, and finally to
    /// `640x448` (NTSC) or `640x512` (PAL) in `PSMCT32` at page 0.
    #[must_use]
    pub fn display_circuit(&self) -> DisplayCircuit {
        if let Some(circuit) = crtc::pcrtc_display_circuit(
            self.privileged[Privileged::Pmode as usize],
            self.privileged[Privileged::Dispfb1 as usize],
            self.privileged[Privileged::Display1 as usize],
            self.privileged[Privileged::Dispfb2 as usize],
            self.privileged[Privileged::Display2 as usize],
            self.standard,
        ) {
            return circuit;
        }

        let default_height = match self.standard {
            VideoStandard::Ntsc => 448,
            VideoStandard::Pal => 512,
        };
        let frame1 = &self.contexts[0];
        let fbw = frame1.frame_width_blocks();
        if fbw > 0 {
            let psm = match frame1.frame_psm() {
                p @ (vram::Psm::Ct32 | vram::Psm::Ct24 | vram::Psm::Ct16 | vram::Psm::Ct16S) => p,
                _ => vram::Psm::Ct32,
            };
            let width = (fbw * 64).clamp(64, 1024) as u16;
            return DisplayCircuit {
                fbp_pages: (frame1.frame & 0x1FF) as u16,
                fbw_blocks: fbw as u8,
                psm,
                dbx: 0,
                dby: 0,
                width,
                height: default_height,
            };
        }

        DisplayCircuit {
            fbp_pages: 0,
            fbw_blocks: 10,
            psm: vram::Psm::Ct32,
            dbx: 0,
            dby: 0,
            width: 640,
            height: default_height,
        }
    }

    /// Reads an exact 1x RGBA8888 picture from VRAM using `circuit` into
    /// `out_rgba` with zero allocation while running.
    pub fn readout_frame(&self, circuit: DisplayCircuit, out_rgba: &mut [u8]) -> usize {
        crtc::readout_rgba8(&self.vram, circuit, out_rgba)
    }

    /// Reads the active PCRTC display frame into `out_rgba`, automatically
    /// line-doubling interlaced `FRAME` mode (`SMODE2.INT == 1` and
    /// `SMODE2.FFMD == 1` with `height > 256`) so all front ends receive the
    /// full 4:3 picture height. Returns `(width, height, byte_len)`.
    pub fn readout_display_frame(&self, out_rgba: &mut [u8]) -> (u32, u32, usize) {
        let mut circuit = self.display_circuit();
        let smode2 = self.privileged[Privileged::Smode2 as usize];
        let interlaced_frame = (smode2 & 0x3) == 0x3 && circuit.height > 256;
        if interlaced_frame {
            circuit.height = (circuit.height / 2).max(64);
        }
        let written = self.readout_frame(circuit, out_rgba);
        let w = u32::from(circuit.width);
        let h = u32::from(circuit.height);
        if interlaced_frame && written > 0 {
            let row_bytes = (w as usize) * 4;
            let doubled = written.saturating_mul(2);
            let h_usize = h as usize;
            if doubled <= out_rgba.len() {
                // `odd_field == false` carries even display scanlines (2k);
                // `odd_field == true` carries odd display scanlines (2k + 1).
                let field_parity = usize::from(self.odd_field);
                for y in (0..h_usize).rev() {
                    let src = y * row_bytes;
                    let dst = (y * 2 + field_parity) * row_bytes;
                    out_rgba.copy_within(src..src + row_bytes, dst);
                }
                for y in 0..h_usize {
                    let dst_row = y * 2 + (1 - field_parity);
                    let above_row = dst_row.saturating_sub(1);
                    let below_row = (dst_row + 1).min(h_usize * 2 - 1);
                    let a_off = if (above_row & 1) == field_parity {
                        above_row * row_bytes
                    } else {
                        below_row * row_bytes
                    };
                    let b_off = if (below_row & 1) == field_parity {
                        below_row * row_bytes
                    } else {
                        above_row * row_bytes
                    };
                    let d_off = dst_row * row_bytes;
                    if a_off == b_off {
                        out_rgba.copy_within(a_off..a_off + row_bytes, d_off);
                    } else if a_off + row_bytes == d_off && d_off + row_bytes == b_off {
                        // Exact bit-for-bit SWAR rounding average `(a + b + 1) >> 1`
                        // across 8 bytes at a time over disjoint row slices.
                        let (row_a, rest) =
                            out_rgba[a_off..b_off + row_bytes].split_at_mut(row_bytes);
                        let (row_d, row_b) = rest.split_at_mut(row_bytes);
                        let mut i = 0usize;
                        while i + 8 <= row_bytes {
                            let a = u64::from_ne_bytes(row_a[i..i + 8].try_into().unwrap());
                            let b = u64::from_ne_bytes(row_b[i..i + 8].try_into().unwrap());
                            let avg = (a | b) - (((a ^ b) & 0xFEFE_FEFE_FEFE_FEFE) >> 1);
                            row_d[i..i + 8].copy_from_slice(&avg.to_ne_bytes());
                            i += 8;
                        }
                        while i < row_bytes {
                            row_d[i] = ((u16::from(row_a[i]) + u16::from(row_b[i]) + 1) >> 1) as u8;
                            i += 1;
                        }
                    } else {
                        for i in 0..row_bytes {
                            let avg = (u16::from(out_rgba[a_off + i])
                                + u16::from(out_rgba[b_off + i])
                                + 1)
                                >> 1;
                            out_rgba[d_off + i] = avg as u8;
                        }
                    }
                }
                return (w, h * 2, doubled);
            }
        }
        (w, h, written)
    }

    /// Records a vertex kick (`XYZ2`, `XYZ3`, `XYZF2`, `XYZF3`) and draws the
    /// primitive when complete and `drawing_kick` is `true` (ps2tek, "GS
    /// Vertex Attributes").
    #[inline]
    fn vertex_kick(&mut self, value: u64, has_fog_24z: bool, drawing_kick: bool) {
        self.kick(self.vertex(value, has_fog_24z), drawing_kick);
    }

    /// The vertex that a kick with `value` makes of the registers.
    #[inline]
    fn vertex(&self, value: u64, has_fog_24z: bool) -> Vertex {
        let (ofx, ofy) = self.contexts[self.cached_attrs.context].xyoffset();
        let raw_x = (value & 0xFFFF) as i32;
        let raw_y = ((value >> 16) & 0xFFFF) as i32;
        let z =
            if has_fog_24z { ((value >> 32) & 0x00FF_FFFF) as u32 } else { (value >> 32) as u32 };

        Vertex {
            sx: raw_x - ofx,
            sy: raw_y - ofy,
            z,
            r: (self.rgbaq & 0xFF) as u8,
            g: ((self.rgbaq >> 8) & 0xFF) as u8,
            b: ((self.rgbaq >> 16) & 0xFF) as u8,
            a: ((self.rgbaq >> 24) & 0xFF) as u8,
            fog: self.fog,
            s_bits: (self.st & 0xFFFF_FFFF) as u32,
            t_bits: (self.st >> 32) as u32,
            q_bits: (self.rgbaq >> 32) as u32,
            u: (self.uv & 0x3FFF) as u16,
            v: ((self.uv >> 16) & 0x3FFF) as u16,
        }
    }

    /// Writes a vertex's texture coordinates, color and fog to the registers, and returns its
    /// position and whether it draws.
    #[inline]
    fn write_vertex_registers(
        &mut self,
        layout: VertexLayout,
        vertex: &[u8],
        q: &mut u32,
    ) -> (u64, bool) {
        let regs = layout.registers(vertex, q);
        if let Some(st) = regs.st {
            self.st = st & 0xFFFF_FF00_FFFF_FF00;
        }
        self.uv = regs.uv.unwrap_or(self.uv);
        self.rgbaq = regs.rgbaq;
        if layout.fog {
            self.fog = (regs.xyz >> 56) as u8;
        }
        (regs.xyz, regs.draws)
    }

    /// Whether the next triangles of a strip are drawn like the ones in the open lane.
    fn strip_lane_is_open(&self) -> bool {
        !self.vram_cpu_dirty
            && self.vtx_count <= 2
            && self.backend.lane.as_deref().is_some_and(|lane| {
                lane.gouraud
                    && lane.state_gen == self.backend.draw_state_gen
                    && lane.clut_gen == self.clut.generation.0
            })
    }

    /// Adds at least three vertices of a triangle strip to the open lane, and leaves the
    /// registers and the vertex queue as kicking them one by one does. Does nothing and
    /// returns `false` when one of them may not be drawn with the lane's triangles.
    fn add_strip(&mut self, layout: VertexLayout, vertices: &[u8], q: u32) -> bool {
        use VertexTexture::{None, Stq, Uv};
        match (layout.qwords, layout.texture, layout.fog) {
            (3, Stq, true) => self.add_strip_of::<48, 1, true>(layout, vertices, q),
            (3, Stq, false) => self.add_strip_of::<48, 1, false>(layout, vertices, q),
            (3, Uv, true) => self.add_strip_of::<48, 2, true>(layout, vertices, q),
            (3, Uv, false) => self.add_strip_of::<48, 2, false>(layout, vertices, q),
            (5, Stq, true) => self.add_strip_of::<80, 1, true>(layout, vertices, q),
            (5, Stq, false) => self.add_strip_of::<80, 1, false>(layout, vertices, q),
            (2, None, true) => self.add_strip_of::<32, 0, true>(layout, vertices, q),
            (2, None, false) => self.add_strip_of::<32, 0, false>(layout, vertices, q),
            _ => false,
        }
    }

    #[inline(always)]
    fn add_strip_of<const BYTES: usize, const TEX: u8, const FOG: bool>(
        &mut self,
        layout: VertexLayout,
        vertices: &[u8],
        q: u32,
    ) -> bool {
        let vertices = vertices.as_chunks::<BYTES>().0;
        let [.., before_last, last] = vertices else { return false };
        let (offset_x, offset_y) = self.contexts[self.cached_attrs.context].xyoffset();
        let queued = usize::from(self.vtx_count);
        let Some(lane) = self.backend.lane.as_deref_mut() else { return false };
        let format = lane.format;
        let old_len = lane.vertices.len();

        // What the vertices do not bring comes from the registers.
        let reg_fog = u32::from(self.fog) << 24;
        let reg_uv = (self.uv & 0x3FFF) as u32 | (((self.uv >> 16) & 0x3FFF) as u32) << 16;
        let (reg_s, reg_t) = (self.st as u32, (self.st >> 32) as u32);
        let xyz_idx = BYTES / 16 - 1;
        let rgba_idx = layout.rgba_at;
        let tex_idx = layout.texture_at;

        let mut queue_at = [0u32; 2];
        let mut common = Common::new(lane.alphas);
        for k in 0..queued {
            queue_at[k] = lane.place(&self.vtx_queue[k], self.backend.vertex_ids[k]);
            let v = &self.vtx_queue[k];
            common.add(v.sx, v.sy, u32::from(v.a));
        }
        let first = (lane.vertices.len() / backend::HW_VERTEX_WORDS) as u32;
        let out = lane.vertices.grow(vertices.len() * backend::HW_VERTEX_WORDS);
        let out = out.as_chunks_mut::<{ backend::HW_VERTEX_WORDS }>().0;
        let use_uv = format.use_uv;
        let mut skipped = 0usize;
        let mut adc_bits = 0u64;
        for (vi, (vertex, out)) in vertices.iter().zip(out).enumerate() {
            let qwords = vertex.as_chunks::<16>().0;
            let xyz_qw = &qwords[xyz_idx];
            let x = i32::from(u16::from_le_bytes([xyz_qw[0], xyz_qw[1]]));
            let y = i32::from(u16::from_le_bytes([xyz_qw[4], xyz_qw[5]]));
            let z_raw = u32::from_le_bytes([xyz_qw[8], xyz_qw[9], xyz_qw[10], xyz_qw[11]]);
            let (z, fog, skip) = if FOG {
                let w = u32::from_le_bytes([xyz_qw[12], xyz_qw[13], xyz_qw[14], xyz_qw[15]]);
                ((z_raw >> 4) & 0xFF_FFFF, (w << 20) & 0xFF00_0000, (w & 0x8000) != 0)
            } else {
                (z_raw, reg_fog, (xyz_qw[13] & 0x80) != 0)
            };
            let rgba_qw = &qwords[rgba_idx];
            let a = u32::from(rgba_qw[12]);
            let rgba = u32::from_le_bytes([rgba_qw[0], rgba_qw[4], rgba_qw[8], rgba_qw[12]]);
            let (tex0, t, vq) = match TEX {
                1 => {
                    let tqw = &qwords[tex_idx];
                    let s = u32::from_le_bytes([0, tqw[1], tqw[2], tqw[3]]);
                    let t = u32::from_le_bytes([0, tqw[5], tqw[6], tqw[7]]);
                    let vq = u32::from_le_bytes([tqw[8], tqw[9], tqw[10], tqw[11]]);
                    (if use_uv { reg_uv } else { s }, t, vq)
                }
                2 => {
                    let tqw = &qwords[tex_idx];
                    let u = u32::from(u16::from_le_bytes([tqw[0], tqw[1]])) & 0x3FFF;
                    let v = u32::from(u16::from_le_bytes([tqw[4], tqw[5]])) & 0x3FFF;
                    let uv = u | (v << 16);
                    (if use_uv { uv } else { reg_s }, reg_t, q)
                }
                _ => (if use_uv { reg_uv } else { reg_s }, reg_t, q),
            };
            let (sx, sy) = (x - offset_x, y - offset_y);
            common.add(sx, sy, a);
            let skip_u = usize::from(skip);
            skipped += skip_u;
            if vi < 64 {
                adc_bits |= (skip_u as u64) << vi;
            }
            *out = [(sx as u32 & 0x00FF_FFFF) | fog, sy as u32, z, rgba, tex0, t, vq, format.word];
        }
        if common.alpha < 0 {
            lane.vertices.truncate(old_len);
            return false;
        }

        // The first vertices only draw with those in the queue.
        let count = vertices.len();
        let draws = |i: usize| {
            if i < 64 {
                (adc_bits & (1u64 << i)) == 0
            } else {
                (vertices[i][BYTES - 3] & 0x80) == 0
            }
        };
        let new = |i: usize| first + i as u32;
        let ends = [
            (queued == 2).then_some([queue_at[0], queue_at[1], new(0)]),
            match queued {
                2 => Some([queue_at[1], new(0), new(1)]),
                1 => Some([queue_at[0], new(0), new(1)]),
                _ => Option::None,
            },
        ];
        let idle = (0..2 - queued).filter(|&i| !draws(i)).count();
        if common.far < MAX_PRIM_SPAN_12_4 as u32 {
            if skipped == idle {
                for triangle in ends.into_iter().flatten() {
                    lane.indices.extend_from_slice(&triangle);
                }
                let triangles = lane.indices.grow(3 * (count - 2));
                for (i, out) in triangles.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let at = first + i as u32;
                    *out = [at, at + 1, at + 2];
                }
            } else {
                // All vertices are inside the GS guard band, so every non-ADC triangle
                // is drawable without per-triangle span re-checks.
                let base_idx = lane.indices.len();
                let max_tris = (count - 2) + queued;
                let out_buf = lane.indices.grow(3 * max_tris);
                let mut written = 0usize;
                for (i, triangle) in ends.into_iter().enumerate() {
                    if let Some(tri) = triangle
                        && draws(i)
                    {
                        out_buf[written..written + 3].copy_from_slice(&tri);
                        written += 3;
                    }
                }
                if count <= 64 {
                    for i in 2..count {
                        if (adc_bits & (1u64 << i)) == 0 {
                            let at = first + (i as u32) - 2;
                            out_buf[written] = at;
                            out_buf[written + 1] = at + 1;
                            out_buf[written + 2] = at + 2;
                            written += 3;
                        }
                    }
                } else {
                    for (i, v) in vertices.iter().enumerate().skip(2) {
                        if (v[BYTES - 3] & 0x80) == 0 {
                            let at = first + (i as u32) - 2;
                            out_buf[written] = at;
                            out_buf[written + 1] = at + 1;
                            out_buf[written + 2] = at + 2;
                            written += 3;
                        }
                    }
                }
                lane.indices.truncate(base_idx + written);
            }
            lane.max_sy = lane.max_sy.max(common.max_y);
        } else {
            let xy_of = |slot: usize| -> (i32, i32) {
                if slot < queued {
                    let v = &self.vtx_queue[slot];
                    (v.sx, v.sy)
                } else {
                    let v = &vertices[slot - queued];
                    let base = xyz_idx * 16;
                    let x = u32::from_le_bytes([v[base], v[base + 1], v[base + 2], v[base + 3]]);
                    let y =
                        u32::from_le_bytes([v[base + 4], v[base + 5], v[base + 6], v[base + 7]]);
                    ((x & 0xFFFF) as i32 - offset_x, (y & 0xFFFF) as i32 - offset_y)
                }
            };
            let later = (2..count).map(|i| Some([new(i - 2), new(i - 1), new(i)]));
            for (i, triangle) in ends.into_iter().chain(later).enumerate() {
                if let Some(triangle) = triangle
                    && draws(i)
                {
                    let c = queued + i;
                    lane.add_if_drawable_xy(triangle, [xy_of(c - 2), xy_of(c - 1), xy_of(c)]);
                }
            }
        }
        let id = self.backend.next_vertex_id;
        self.backend.next_vertex_id = id + 2;
        self.backend.vertex_ids = [id, id + 1, id + 1];
        lane.last = ([u64::MAX, id, id + 1], [0, new(count - 2), new(count - 1)]);

        let mut q = q;
        let xyz = self.write_vertex_registers(layout, before_last, &mut q).0;
        self.vtx_queue[0] = self.vertex(xyz, layout.fog);
        let xyz = self.write_vertex_registers(layout, last, &mut q).0;
        self.vtx_queue[1] = self.vertex(xyz, layout.fog);
        self.vtx_queue[2] = self.vtx_queue[1];
        self.vtx_count = 2;
        true
    }

    /// Queues a vertex and draws the primitive that it completes.
    #[inline]
    fn kick(&mut self, vtx: Vertex, drawing_kick: bool) {
        let attrs = self.cached_attrs;

        let id = self.backend.next_vertex_id;
        self.backend.next_vertex_id = id + 1;
        match attrs.prim_type {
            PrimType::Point => {
                self.queue_vertex(0, vtx, id);
                if drawing_kick {
                    self.kick_draw(attrs, 1);
                }
                self.vtx_count = 0;
            }
            PrimType::Line | PrimType::Sprite => {
                if self.vtx_count == 0 {
                    self.queue_vertex(0, vtx, id);
                    self.vtx_count = 1;
                } else {
                    self.queue_vertex(1, vtx, id);
                    if drawing_kick {
                        self.kick_draw(attrs, 2);
                    }
                    self.vtx_count = 0;
                }
            }
            PrimType::LineStrip => {
                if self.vtx_count == 0 {
                    self.queue_vertex(0, vtx, id);
                    self.vtx_count = 1;
                } else {
                    self.queue_vertex(1, vtx, id);
                    if drawing_kick {
                        self.kick_draw(attrs, 2);
                    }
                    self.queue_vertex(0, vtx, id);
                    self.vtx_count = 1;
                }
            }
            PrimType::Triangle => match self.vtx_count {
                0 => {
                    self.queue_vertex(0, vtx, id);
                    self.vtx_count = 1;
                }
                1 => {
                    self.queue_vertex(1, vtx, id);
                    self.vtx_count = 2;
                }
                _ => {
                    self.queue_vertex(2, vtx, id);
                    if drawing_kick {
                        self.kick_draw(attrs, 3);
                    }
                    self.vtx_count = 0;
                }
            },
            PrimType::TriangleStrip => match self.vtx_count {
                0 => {
                    self.queue_vertex(0, vtx, id);
                    self.vtx_count = 1;
                }
                1 => {
                    self.queue_vertex(1, vtx, id);
                    self.vtx_count = 2;
                }
                _ => {
                    self.queue_vertex(2, vtx, id);
                    if drawing_kick {
                        self.kick_draw(attrs, 3);
                    }
                    self.vtx_queue[0] = self.vtx_queue[1];
                    self.backend.vertex_ids[0] = self.backend.vertex_ids[1];
                    self.queue_vertex(1, vtx, id);
                    self.vtx_count = 2;
                }
            },
            PrimType::TriangleFan => match self.vtx_count {
                0 => {
                    self.queue_vertex(0, vtx, id);
                    self.vtx_count = 1;
                }
                1 => {
                    self.queue_vertex(1, vtx, id);
                    self.vtx_count = 2;
                }
                _ => {
                    self.queue_vertex(2, vtx, id);
                    if drawing_kick {
                        self.kick_draw(attrs, 3);
                    }
                    self.queue_vertex(1, vtx, id);
                    self.vtx_count = 2;
                }
            },
            PrimType::Reserved => {}
        }
    }

    #[inline(always)]
    fn queue_vertex(&mut self, at: usize, vtx: Vertex, id: u64) {
        self.vtx_queue[at] = vtx;
        self.backend.vertex_ids[at] = id;
    }

    /// Reads the active display frame into `out_rgba`, using the attached
    /// hardware backend (upscaled + FXAA + deinterlacing) when present or
    /// falling back to exact 1x software readout. Returns `(width, height)`.
    pub fn readout_display_frame_scaled(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32) {
        self.readout_display_frame_scaled_inner(out_rgba, false)
    }

    /// Pipelined variant of [`Self::readout_display_frame_scaled`] for live
    /// interactive play, overlapping GPU rendering of frame N with CPU
    /// emulation of frame N+1. Returns `(0, 0)` with empty `out_rgba` on the
    /// initial priming frame.
    pub fn readout_display_frame_pipelined(&mut self, out_rgba: &mut Vec<u8>) -> (u32, u32) {
        self.readout_display_frame_scaled_inner(out_rgba, true)
    }

    /// Flushes any pending CPU VRAM writes to the active hardware backend and
    /// returns `(circuit, interlaced_frame, odd_field)` for display presentation.
    pub fn prepare_display_backend(&mut self) -> (DisplayCircuit, bool, bool) {
        let circuit = self.display_circuit();
        let smode2 = self.privileged[Privileged::Smode2 as usize];
        let interlaced_frame = (smode2 & 0x3) == 0x3 && circuit.height > 256;
        let odd_field = self.odd_field;
        self.flush_dirty_vram_to_backend();
        (circuit, interlaced_frame, odd_field)
    }

    fn readout_display_frame_scaled_inner(
        &mut self,
        out_rgba: &mut Vec<u8>,
        pipelined: bool,
    ) -> (u32, u32) {
        if self.backend.is_some() {
            let (circuit, interlaced_frame, odd_field) = self.prepare_display_backend();
            if let Some(b) = self.backend.get() {
                let res = if pipelined {
                    b.render_display_pipelined(
                        &self.vram,
                        circuit,
                        interlaced_frame,
                        odd_field,
                        out_rgba,
                    )
                } else {
                    b.render_display(&self.vram, circuit, interlaced_frame, odd_field, out_rgba)
                };
                if let Some((w, h)) = res {
                    return (w, h);
                }
            }
        }
        let needed = 1024 * 512 * 4;
        if out_rgba.len() < needed {
            out_rgba.resize(needed, 0);
        }
        let (w, h, len) = self.readout_display_frame(out_rgba);
        out_rgba.truncate(len);
        (w, h)
    }

    #[inline(always)]
    fn kick_draw(&mut self, attrs: DrawAttrs, count: u8) {
        if prim_exceeds_guard_band(attrs.prim_type, &self.vtx_queue, count) {
            return;
        }
        if !self.vram_cpu_dirty
            && count == 3
            && let Some(lane) = self.backend.lane.as_deref_mut()
        {
            let (state_gen, clut_gen) = (self.backend.draw_state_gen, self.clut.generation.0);
            let (vertices, ids) = (&self.vtx_queue, &self.backend.vertex_ids);
            if lane.push_next_of_strip(state_gen, clut_gen, vertices, ids) {
                return;
            }
            if lane.takes(state_gen, clut_gen, vertices) {
                lane.push(vertices, ids);
                return;
            }
        }
        self.kick_draw_slow(attrs, count);
    }

    #[inline(never)]
    fn kick_draw_slow(&mut self, attrs: DrawAttrs, count: u8) {
        if self.backend.is_some() {
            let state_gen = self.backend.draw_state_gen;
            self.flush_dirty_vram_to_backend();
            let prim = GsDrawPrim {
                attrs,
                ctx: self.contexts[attrs.context],
                texa: self.texa,
                fogcol: self.fogcol,
                colclamp: self.colclamp,
                pabe: self.pabe,
                scanmsk: self.scanmsk,
                vertices: self.vtx_queue,
                vertex_count: count,
                vertex_ids: self.backend.vertex_ids,
                state_gen,
            };
            if let Some(backend) = self.backend.get()
                && backend.on_draw(&prim, &self.vram, &self.clut)
            {
                self.backend.lane = if count == 3 { backend.open_triangles() } else { None };
                return;
            }
        }
        let vertices = self.vtx_queue;
        let mut env = DrawEnv {
            vram: &mut self.vram,
            clut: &self.clut,
            ctx: self.contexts[attrs.context],
            attrs,
            texa: self.texa,
            fogcol: self.fogcol,
            colclamp: self.colclamp,
            pabe: self.pabe,
            scanmsk: self.scanmsk,
        };
        draw_primitive(&mut env, &vertices, count);
        self.backend.clut_dirty_pages = [u64::MAX; 8];
        self.backend.last_clut_reload = None;
    }

    fn raise_vblank_start(&mut self) {
        self.privileged[Privileged::Csr as usize] |= CSR_VSINT;
        let mut ee = Lines(self.ee_irqs);
        ee.raise_ee(EeIrq::VblankStart);
        self.ee_irqs = ee.0;
        let mut iop = Lines(self.iop_irqs);
        iop.raise_iop(IopIrq::VblankStart);
        self.iop_irqs = iop.0;
    }

    fn raise_vblank_end(&mut self) {
        let mut ee = Lines(self.ee_irqs);
        ee.raise_ee(EeIrq::VblankEnd);
        self.ee_irqs = ee.0;
        let mut iop = Lines(self.iop_irqs);
        iop.raise_iop(IopIrq::VblankEnd);
        self.iop_irqs = iop.0;
    }

    fn read_priv64(&self, offset: u32) -> u64 {
        match Privileged::from_offset(offset) {
            Some(Privileged::Csr) => {
                // `ps2-gs` drains GIF register/image writes synchronously, so
                // the GS FIFO is always reported empty (`01b` in bits 15:14).
                let latched = self.privileged[Privileged::Csr as usize] & CSR_W1C_MASK;
                let field = if self.odd_field { CSR_FIELD } else { 0 };
                latched | field | CSR_FIFO_EMPTY | CSR_REV_ID
            }
            Some(r) => self.privileged[r as usize],
            None => 0,
        }
    }

    fn write_priv_masked(&mut self, offset: u32, written: u64, byte_mask: u64) {
        let Some(r) = Privileged::from_offset(offset) else {
            return;
        };
        let idx = r as usize;
        let old = self.privileged[idx];
        match r {
            Privileged::Csr => {
                if (written & byte_mask & CSR_RESET) != 0 {
                    self.vtx_count = 0;
                    self.transfer = TransferState::default();
                    self.privileged[idx] = 0;
                } else {
                    // Event status bits (`SIGNAL`, `FINISH`, `HSINT`, `VSINT`,
                    // `EDWINT`) are write-1-to-clear; action/status bits are
                    // write-only or read-only.
                    let w1c = CSR_W1C_MASK & byte_mask;
                    self.privileged[idx] = (old & CSR_W1C_MASK) & !(written & w1c);
                }
            }
            Privileged::Imr => {
                let new_imr = (old & !byte_mask) | (written & byte_mask);
                self.privileged[idx] = new_imr;
                let csr = self.privileged[Privileged::Csr as usize] & CSR_W1C_MASK;
                let newly_unmasked = ((old & !new_imr) >> 8) & (CSR_SIGNAL | CSR_FINISH);
                if (csr & newly_unmasked) != 0 {
                    let mut ee = Lines(self.ee_irqs);
                    ee.raise_ee(EeIrq::Gs);
                    self.ee_irqs = ee.0;
                }
            }
            _ => {
                self.privileged[idx] = (old & !byte_mask) | (written & byte_mask);
            }
        }
    }
}

impl GsInput for Gs {
    fn kick_vertices(&mut self, layout: VertexLayout, vertices: &[u8], mut q: u32, now: Cycle) {
        if now > self.at {
            self.catch_up(now);
        }
        let stride = layout.qwords * 16;
        let mut rest = vertices;
        let mut as_strip = self.cached_attrs.prim_type == PrimType::TriangleStrip;
        while rest.len() >= stride {
            if as_strip && rest.len() >= 3 * stride && self.strip_lane_is_open() {
                if self.add_strip(layout, rest, q) {
                    return;
                }
                as_strip = false;
            }
            let (vertex, after) = rest.split_at(stride);
            let draws = self.write_vertex_registers(layout, vertex, &mut q);
            let vtx = self.vertex(draws.0, layout.fog);
            self.kick(vtx, draws.1);
            rest = after;
        }
    }

    fn write_reg(&mut self, addr: u8, value: u64, now: Cycle) {
        if now > self.at {
            self.catch_up(now);
        }
        match addr {
            reg::PRIM => {
                self.vtx_count = 0;
                if self.prim != value {
                    self.prim = value;
                    self.cached_attrs = DrawAttrs::decode(self.prim, self.prmode, self.prmodecont);
                    self.bump_draw_state_gen();
                }
            }
            reg::RGBAQ => self.rgbaq = value,
            reg::ST => {
                // ps2tek ("GS Textures"): lower 8 bits of S and T are rounded
                // down to zero.
                self.st = value & 0xFFFF_FF00_FFFF_FF00;
            }
            reg::UV => self.uv = value,
            reg::XYZF2 => {
                self.fog = ((value >> 56) & 0xFF) as u8;
                self.vertex_kick(value, true, true);
            }
            reg::XYZ2 => self.vertex_kick(value, false, true),
            reg::XYZF3 => {
                self.fog = ((value >> 56) & 0xFF) as u8;
                self.vertex_kick(value, true, false);
            }
            reg::XYZ3 => self.vertex_kick(value, false, false),
            reg::TEX0_1 => {
                if self.contexts[0].tex0 != value {
                    self.contexts[0].tex0 = value;
                    self.bump_draw_state_gen();
                }
                self.reload_clut_for_tex0(value);
            }
            reg::TEX0_2 => {
                if self.contexts[1].tex0 != value {
                    self.contexts[1].tex0 = value;
                    self.bump_draw_state_gen();
                }
                self.reload_clut_for_tex0(value);
            }
            reg::CLAMP_1 => {
                if self.contexts[0].clamp != value {
                    self.contexts[0].clamp = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::CLAMP_2 => {
                if self.contexts[1].clamp != value {
                    self.contexts[1].clamp = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::FOG => self.fog = ((value >> 56) & 0xFF) as u8,
            reg::TEX1_1 => {
                if self.contexts[0].tex1 != value {
                    self.contexts[0].tex1 = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::TEX1_2 => {
                if self.contexts[1].tex1 != value {
                    self.contexts[1].tex1 = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::TEX2_1 => {
                let prev = self.contexts[0].tex0;
                self.contexts[0].apply_tex2(value);
                if self.contexts[0].tex0 != prev {
                    self.bump_draw_state_gen();
                }
                self.reload_clut_for_tex0(self.contexts[0].tex0);
            }
            reg::TEX2_2 => {
                let prev = self.contexts[1].tex0;
                self.contexts[1].apply_tex2(value);
                if self.contexts[1].tex0 != prev {
                    self.bump_draw_state_gen();
                }
                self.reload_clut_for_tex0(self.contexts[1].tex0);
            }
            reg::XYOFFSET_1 => self.contexts[0].xyoffset = value,
            reg::XYOFFSET_2 => self.contexts[1].xyoffset = value,
            reg::PRMODECONT => {
                let v = value & 1;
                if self.prmodecont != v {
                    self.prmodecont = v;
                    self.cached_attrs = DrawAttrs::decode(self.prim, self.prmode, self.prmodecont);
                    self.bump_draw_state_gen();
                }
            }
            reg::PRMODE => {
                if self.prmode != value {
                    self.prmode = value;
                    self.cached_attrs = DrawAttrs::decode(self.prim, self.prmode, self.prmodecont);
                    self.bump_draw_state_gen();
                }
            }
            reg::TEXCLUT => self.texclut = value,
            reg::SCANMSK => {
                if self.scanmsk != value {
                    self.scanmsk = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::MIPTBP1_1 => self.contexts[0].miptbp1 = value,
            reg::MIPTBP1_2 => self.contexts[1].miptbp1 = value,
            reg::MIPTBP2_1 => self.contexts[0].miptbp2 = value,
            reg::MIPTBP2_2 => self.contexts[1].miptbp2 = value,
            reg::TEXA => {
                if self.texa != value {
                    self.texa = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::FOGCOL => {
                if self.fogcol != value {
                    self.fogcol = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::TEXFLUSH => {}
            reg::SCISSOR_1 => {
                if self.contexts[0].scissor != value {
                    self.contexts[0].scissor = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::SCISSOR_2 => {
                if self.contexts[1].scissor != value {
                    self.contexts[1].scissor = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::ALPHA_1 => {
                if self.contexts[0].alpha != value {
                    self.contexts[0].alpha = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::ALPHA_2 => {
                if self.contexts[1].alpha != value {
                    self.contexts[1].alpha = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::DIMX => self.dimx = value,
            reg::DTHE => self.dthe = value,
            reg::COLCLAMP => {
                let v = value & 1;
                if self.colclamp != v {
                    self.colclamp = v;
                    self.bump_draw_state_gen();
                }
            }
            reg::TEST_1 => {
                if self.contexts[0].test != value {
                    self.contexts[0].test = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::TEST_2 => {
                if self.contexts[1].test != value {
                    self.contexts[1].test = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::PABE => {
                if self.pabe != value {
                    self.pabe = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::FBA_1 => {
                if self.contexts[0].fba != value {
                    self.contexts[0].fba = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::FBA_2 => {
                if self.contexts[1].fba != value {
                    self.contexts[1].fba = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::FRAME_1 => {
                if self.contexts[0].frame != value {
                    self.contexts[0].frame = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::FRAME_2 => {
                if self.contexts[1].frame != value {
                    self.contexts[1].frame = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::ZBUF_1 => {
                if self.contexts[0].zbuf != value {
                    self.contexts[0].zbuf = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::ZBUF_2 => {
                if self.contexts[1].zbuf != value {
                    self.contexts[1].zbuf = value;
                    self.bump_draw_state_gen();
                }
            }
            reg::BITBLTBUF => {
                self.transfer.bitbltbuf = value;
                self.backend.transfer_marked = false;
            }
            reg::TRXPOS => {
                self.transfer.trxpos = value;
                self.backend.transfer_marked = false;
            }
            reg::TRXREG => {
                self.transfer.trxreg = value;
                self.backend.transfer_marked = false;
            }
            reg::TRXDIR => {
                let dir = (value & 0x3) as u8;
                if dir == 1 && self.backend.is_some() {
                    self.flush_dirty_vram_to_backend();
                    let sbp = self.transfer.sbp();
                    let sbw = self.transfer.sbw().max(1);
                    let spsm = self.transfer.spsm();
                    let (sx, sy) = self.transfer.src_pos();
                    let (w, h) = self.transfer.size();
                    if let Some(backend) = self.backend.get() {
                        backend.on_local_to_host_readback(
                            &mut self.vram,
                            sbp,
                            sbw,
                            spsm,
                            sx,
                            sy,
                            w,
                            h,
                        );
                        self.backend.clut_dirty_pages = [u64::MAX; 8];
                        self.backend.last_clut_reload = None;
                    }
                }
                if dir == 2 && self.backend.is_some() {
                    self.flush_dirty_vram_to_backend();
                    let sbp = self.transfer.sbp();
                    let sbw = self.transfer.sbw().max(1);
                    let spsm = self.transfer.spsm();
                    let (sx, sy) = self.transfer.src_pos();
                    let dbp = self.transfer.dbp();
                    let dbw = self.transfer.dbw().max(1);
                    let dpsm = self.transfer.dpsm();
                    let (dx, dy) = self.transfer.dst_pos();
                    let (w, h) = self.transfer.size();
                    let dir_bits = self.transfer.local_dir();
                    let handled = self.backend.get().is_some_and(|backend| {
                        backend.on_local_to_local(
                            &mut self.vram,
                            sbp,
                            sbw,
                            spsm,
                            sx,
                            sy,
                            dbp,
                            dbw,
                            dpsm,
                            dx,
                            dy,
                            w,
                            h,
                            dir_bits,
                        )
                    });
                    if handled {
                        self.transfer.trxdir = 3;
                        self.transfer.tx = 0;
                        self.transfer.ty = 0;
                        self.transfer.carry = [0; 3];
                        self.transfer.carry_len = 0;
                        self.backend.transfer_marked = false;
                        let dst_mask = vram::rect_page_mask(dbp, dbw, dpsm, dx, dy, w, h);
                        for (dst, src) in self.backend.clut_dirty_pages.iter_mut().zip(dst_mask) {
                            *dst |= src;
                        }
                        self.backend.last_clut_reload = None;
                        return;
                    }
                }
                self.backend.transfer_marked = false;
                transfer::start_transfer(&mut self.vram, &mut self.transfer, dir);
                if dir == 2 {
                    self.mark_current_transfer_dirty();
                    self.vram_cpu_dirty = true;
                }
            }
            reg::HWREG => {
                if self.transfer.trxdir == 0 {
                    self.mark_current_transfer_dirty();
                    self.vram_cpu_dirty = true;
                }
                transfer::write_hwreg(&mut self.vram, &mut self.transfer, value);
            }
            reg::SIGNAL => {
                // `ps2autotests` (`97469ff`, `gs/signal.elf`): masked update of
                // `SIGLBLID[31:0]` using `id = value[31:0]` and `mask = value[63:32]`,
                // setting `CSR[SIGNAL]` (bit 0) and raising `EeIrq::Gs` if unmasked.
                self.signal_reg = value;
                let id = value as u32;
                let mask = (value >> 32) as u32;
                let siglbl = self.privileged[Privileged::Siglblid as usize];
                let old_id = siglbl as u32;
                let new_id = (old_id & !mask) | (id & mask);
                self.privileged[Privileged::Siglblid as usize] =
                    (siglbl & 0xFFFF_FFFF_0000_0000) | u64::from(new_id);
                self.privileged[Privileged::Csr as usize] |= CSR_SIGNAL;
                if (self.privileged[Privileged::Imr as usize] & IMR_SIGMSK) == 0 {
                    let mut ee = Lines(self.ee_irqs);
                    ee.raise_ee(EeIrq::Gs);
                    self.ee_irqs = ee.0;
                }
            }
            reg::FINISH => {
                self.finish_reg = value;
                self.privileged[Privileged::Csr as usize] |= CSR_FINISH;
                if (self.privileged[Privileged::Imr as usize] & IMR_FINISHMSK) == 0 {
                    let mut ee = Lines(self.ee_irqs);
                    ee.raise_ee(EeIrq::Gs);
                    self.ee_irqs = ee.0;
                }
            }
            reg::LABEL => {
                // `ps2autotests` (`97469ff`, `gs/label.elf`): masked update of
                // `SIGLBLID[63:32]` using `lbl = value[31:0]` and `mask = value[63:32]`.
                self.label_reg = value;
                let lbl = value as u32;
                let mask = (value >> 32) as u32;
                let siglbl = self.privileged[Privileged::Siglblid as usize];
                let old_lbl = (siglbl >> 32) as u32;
                let new_lbl = (old_lbl & !mask) | (lbl & mask);
                self.privileged[Privileged::Siglblid as usize] =
                    (siglbl & 0x0000_0000_FFFF_FFFF) | (u64::from(new_lbl) << 32);
            }
            _ => {}
        }
    }

    fn write_image(&mut self, value: u64, now: Cycle) {
        self.catch_up(now);
        if self.transfer.trxdir == 0 {
            self.mark_current_transfer_dirty();
            self.vram_cpu_dirty = true;
        }
        transfer::write_hwreg(&mut self.vram, &mut self.transfer, value);
    }

    fn write_image_qwords(&mut self, qwords: &[u128], now: Cycle) {
        self.catch_up(now);
        if self.transfer.trxdir == 0 && !qwords.is_empty() {
            self.mark_current_transfer_dirty();
            self.vram_cpu_dirty = true;
            transfer::write_hwreg_qwords(&mut self.vram, &mut self.transfer, qwords);
        }
    }

    fn write_image_bytes(&mut self, bytes: &[u8], now: Cycle) {
        self.catch_up(now);
        if self.transfer.trxdir == 0 && bytes.len() >= 16 {
            self.mark_current_transfer_dirty();
            self.vram_cpu_dirty = true;
            transfer::write_hwreg_bytes(&mut self.vram, &mut self.transfer, bytes);
        }
    }

    fn read_image(&mut self, now: Cycle) -> Option<u64> {
        self.catch_up(now);
        // ps2tek ("GS Transfers"): BUSDIR must be set for VRAM->GIF.
        if (self.privileged_reg(Privileged::Busdir) & 1) == 0 {
            return None;
        }
        transfer::read_hwreg(&self.vram, &mut self.transfer)
    }
}

impl Gs {
    /// Appends the next quadwords of a transfer to the EE to `out`, up to `max` in it, and
    /// leaves the transfer as it is. Returns whether these are all that are left.
    pub fn peek_image(&self, out: &mut Vec<u128>, max: usize) -> bool {
        if (self.privileged_reg(Privileged::Busdir) & 1) == 0 {
            return true;
        }
        let mut transfer = self.transfer;
        while out.len() < max {
            let Some(lo) = transfer::read_hwreg(&self.vram, &mut transfer) else { return true };
            let hi = transfer::read_hwreg(&self.vram, &mut transfer).unwrap_or(0);
            out.push(u128::from(lo) | (u128::from(hi) << 64));
        }
        false
    }
}

impl Timed for Gs {
    /// Returns the exact EE cycle of the next vertical blank start or end
    /// transition (ps2tek, "EE Timers"). Never late.
    fn next_event(&self) -> Cycle {
        let timing = self.standard.timing();
        let vb_start = timing.vblank_start_cycle();
        let frame_len = timing.frame_cycles();
        let delta = if self.frame_cycle < vb_start {
            vb_start - self.frame_cycle
        } else {
            frame_len - self.frame_cycle
        };
        self.at.saturating_add(delta)
    }

    #[inline]
    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        let timing = self.standard.timing();
        let vb_start = timing.vblank_start_cycle();
        let next_fc = self.frame_cycle + (to - self.at);
        if next_fc < vb_start {
            self.frame_cycle = next_fc;
            self.at = to;
            return;
        }
        let frame_len = timing.frame_cycles();
        let mut remaining = to - self.at;
        while remaining > 0 {
            let next_boundary = if self.frame_cycle < vb_start {
                vb_start - self.frame_cycle
            } else {
                frame_len - self.frame_cycle
            };
            let step = remaining.min(next_boundary);
            self.frame_cycle += step;
            self.at += step;
            remaining -= step;
            if self.frame_cycle == vb_start {
                self.in_vblank = true;
                self.odd_field = !self.odd_field;
                self.raise_vblank_start();
            } else if self.frame_cycle >= frame_len {
                self.frame_cycle = 0;
                self.in_vblank = false;
                self.frame_count += 1;
                self.raise_vblank_end();
            }
        }
    }
}

impl Device for Gs {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        let shift = (offset & 7) * 8;
        // Access cost not known (ps2tek gives no I/O register latency).
        (((self.read_priv64(offset) >> shift) & 0xFF) as u8, 0)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        let shift = (offset & 6) * 8;
        (((self.read_priv64(offset) >> shift) & 0xFFFF) as u16, 0)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        let shift = (offset & 4) * 8;
        (((self.read_priv64(offset) >> shift) & 0xFFFF_FFFF) as u32, 0)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.catch_up(now);
        (self.read_priv64(offset), 0)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.catch_up(now);
        (u128::from(self.read_priv64(offset)), 0)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.catch_up(now);
        let shift = (offset & 7) * 8;
        self.write_priv_masked(offset, u64::from(value) << shift, 0xFFu64 << shift);
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        let shift = (offset & 6) * 8;
        self.write_priv_masked(offset, u64::from(value) << shift, 0xFFFFu64 << shift);
        0
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        let shift = (offset & 4) * 8;
        self.write_priv_masked(offset, u64::from(value) << shift, 0xFFFF_FFFFu64 << shift);
        0
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_priv_masked(offset, value, u64::MAX);
        0
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_priv_masked(offset, value as u64, u64::MAX);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{
        GsBackend, GsDrawPrim, GsRenderConfig, HwVertex, TriangleLane, VertexFormat,
    };
    use crate::crtc::DisplayCircuit;
    use crate::vram::{Psm, read_fb_rgba32, read_pixel_raw, write_pixel_raw};
    use ps2_types::sched::lazy_matches_stepped;

    fn pack_frame(fbp_pages: u64, fbw_blocks: u64, psm: Psm, fbmsk: u32) -> u64 {
        (fbp_pages & 0x1FF)
            | ((fbw_blocks & 0x3F) << 16)
            | ((psm as u64 & 0x3F) << 24)
            | (u64::from(fbmsk) << 32)
    }

    fn pack_zbuf(zbp_pages: u64, psm: Psm, zmsk: bool) -> u64 {
        (zbp_pages & 0x1FF) | ((psm as u64 & 0x0F) << 24) | (u64::from(zmsk) << 32)
    }

    fn pack_scissor(x0: u64, x1: u64, y0: u64, y1: u64) -> u64 {
        (x0 & 0x7FF) | ((x1 & 0x7FF) << 16) | ((y0 & 0x7FF) << 32) | ((y1 & 0x7FF) << 48)
    }

    fn pack_rgbaq(r: u8, g: u8, b: u8, a: u8, q: f32) -> u64 {
        u64::from(r)
            | (u64::from(g) << 8)
            | (u64::from(b) << 16)
            | (u64::from(a) << 24)
            | (u64::from(q.to_bits()) << 32)
    }

    fn pack_xyz2(x_px: u16, y_px: u16, z: u32) -> u64 {
        u64::from(x_px << 4) | (u64::from(y_px << 4) << 16) | (u64::from(z) << 32)
    }

    fn pack_xyzf2(x_px: u16, y_px: u16, z24: u32, fog: u8) -> u64 {
        u64::from(x_px << 4)
            | (u64::from(y_px << 4) << 16)
            | (u64::from(z24 & 0xFF_FFFF) << 32)
            | (u64::from(fog) << 56)
    }

    fn setup_64x64_rgba32() -> Gs {
        let mut gs = Gs::new();
        // Framebuffer at page 0, width 1 (64 px), PSMCT32, unmasked.
        gs.write_reg(reg::FRAME_1, pack_frame(0, 1, Psm::Ct32, 0), 0);
        // Z-buffer at page 10, PSMZ32, unmasked.
        gs.write_reg(reg::ZBUF_1, pack_zbuf(10, Psm::Z32, false), 0);
        // Scissor [0..=63] x [0..=63].
        gs.write_reg(reg::SCISSOR_1, pack_scissor(0, 63, 0, 63), 0);
        // Depth test enabled, ALWAYS pass (bit 16=1, bits 17..=18=1).
        gs.write_reg(reg::TEST_1, (1 << 16) | (1 << 17), 0);
        gs
    }

    /// Records what [`Gs`] draws: each triangle's three vertices as the GPU gets them.
    #[derive(Default)]
    struct Recorder {
        lane: TriangleLane,
        triangles: Vec<[HwVertex; 3]>,
        max_sy: i32,
        lent: usize,
    }

    impl GsBackend for Recorder {
        fn set_config(&mut self, _: GsRenderConfig) {}
        fn config(&self) -> GsRenderConfig {
            GsRenderConfig::default()
        }
        fn on_vram_write(&mut self, _: &[u8], _: [u64; 8], _: &[u32; 512]) {}
        fn on_draw(&mut self, prim: &GsDrawPrim, _: &[u8], clut: &ClutCache) -> bool {
            // Alpha above 80h may not join the others, as in some blend equations.
            let high = prim.vertices.iter().any(|v| v.a > 0x80);
            self.lane = TriangleLane {
                max_sy: self.max_sy,
                state_gen: prim.state_gen,
                clut_gen: clut.generation.0,
                format: VertexFormat {
                    word: prim.ctx.scissor as u32 & 0xFF,
                    use_uv: prim.attrs.use_uv,
                },
                gouraud: prim.attrs.gouraud,
                alphas: if high { (0, 255) } else { (0, 0x80) },
                last: ([u64::MAX; 3], [0; 3]),
                ..TriangleLane::default()
            };
            self.lane.push(&prim.vertices, &prim.vertex_ids);
            true
        }
        fn open_triangles(&mut self) -> Option<Box<TriangleLane>> {
            Some(Box::new(std::mem::take(&mut self.lane)))
        }
        fn close_triangles(&mut self, lane: Box<TriangleLane>) {
            let vertices = lane.vertices.as_chunks::<{ backend::HW_VERTEX_WORDS }>().0;
            for triangle in lane.indices.as_chunks::<3>().0 {
                let triangle = triangle.map(|at| vertices[at as usize]);
                let alphas = lane.alphas.0..=lane.alphas.1;
                assert!(triangle.iter().all(|v| alphas.contains(&((v[3] >> 24) as u8))));
                self.triangles.push(triangle);
            }
            self.max_sy = lane.max_sy;
            self.lent += 1;
        }
        fn on_local_to_host_readback(
            &mut self,
            _: &mut [u8],
            _: u32,
            _: u32,
            _: vram::Psm,
            _: u32,
            _: u32,
            _: u32,
            _: u32,
        ) {
        }
        fn snapshot_vram(&mut self, _: &[u8]) -> Option<Vec<u8>> {
            None
        }
        fn on_load_state(&mut self, _: &[u8], _: &ClutCache) {}
        fn render_display(
            &mut self,
            _: &[u8],
            _: DisplayCircuit,
            _: bool,
            _: bool,
            _: &mut Vec<u8>,
        ) -> Option<(u32, u32)> {
            None
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    /// The same register writes without [`GsInput::kick_vertices`] of [`Gs`].
    struct OneByOne<'a>(&'a mut Gs);

    impl GsInput for OneByOne<'_> {
        fn write_reg(&mut self, reg: u8, value: u64, now: Cycle) {
            self.0.write_reg(reg, value, now);
        }
        fn write_image(&mut self, _: u64, _: Cycle) {}
        fn read_image(&mut self, _: Cycle) -> Option<u64> {
            None
        }
    }

    #[test]
    fn many_vertices_at_once_draw_what_they_draw_one_by_one() {
        let mut random = 1u64;
        let mut below = |limit: u32| {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((random >> 33) % u64::from(limit)) as u32
        };
        const LISTS: [(u8, u64); 8] = [
            (3, 0x412),
            (3, 0x512),
            (3, 0x413),
            (3, 0x513),
            (5, 0x41F2F),
            (5, 0x51F2F),
            (2, 0x41),
            (2, 0x51),
        ];
        let (mut drawn, mut lent) = (0, 0);
        for round in 0..300 {
            let mut gs = [Gs::new(), Gs::new()];
            for gs in &mut gs {
                gs.set_backend(Some(Box::<Recorder>::default()));
                gs.write_reg(reg::XYOFFSET_1, (1000 << 4) | (900 << 36), 0);
            }
            let wide = below(3) == 0;
            let adc = below(3) * 4;
            for tag in 0..8 {
                // Strips mostly, any other primitive at times, smooth or flat, with ST or UV.
                let kind = if below(4) == 0 { below(7) } else { 4 };
                let prim = kind | (u32::from(below(8) != 0) << 3) | (1 << 4) | (below(2) << 8);
                let writes = [
                    (below(2) == 0).then_some((reg::PRIM, u64::from(prim))),
                    (below(3) == 0).then_some((reg::SCISSOR_1, u64::from(below(4)))),
                    (below(4) == 0).then_some((reg::FOG, u64::from(below(256)) << 56)),
                    (below(4) == 0).then_some((reg::UV, u64::from(below(1 << 30)))),
                    (below(4) == 0).then_some((reg::ST, u64::from(below(1 << 30)) << 5)),
                ];
                let (nregs, regs) = LISTS[below(8) as usize];
                let layout = VertexLayout::of(nregs, regs).unwrap();
                let alpha_limit = if below(3) == 0 { 256 } else { 0x81 };
                let mut data = Vec::new();
                for _ in 0..below(30) {
                    for part in 0..layout.qwords {
                        // Bits that mean nothing are set too.
                        let mut words = [0; 4].map(|_| below(1 << 31));
                        if part == layout.rgba_at {
                            words[3] = (words[3] & !0xFF) | below(alpha_limit);
                        }
                        if part == layout.qwords - 1 {
                            let range = if wide { 0x1_0000 } else { 0x2000 };
                            let base = if wide { 0 } else { 0x3000 };
                            words[0] = (words[0] & !0xFFFF) | (base + below(range));
                            words[1] = (words[1] & !0xFFFF) | (base + below(range));
                            words[3] &= !0x8000;
                            if adc != 0 && below(adc) == 0 {
                                words[3] |= 0x8000;
                            }
                        }
                        data.extend(words.iter().flat_map(|w| w.to_le_bytes()));
                    }
                }
                for (reg, value) in writes.into_iter().flatten() {
                    gs.iter_mut().for_each(|gs| gs.write_reg(reg, value, 0));
                }
                let q = below(1 << 31);
                gs[0].kick_vertices(layout, &data, q, 0);
                OneByOne(&mut gs[1]).kick_vertices(layout, &data, q, 0);
                assert!(gs[0] == gs[1], "round {round}, tag {tag}: registers or vertex queue");
            }
            let [a, b] = gs.each_mut().map(|gs| {
                let recorder = gs.backend_mut().unwrap().as_any_mut();
                std::mem::take(recorder.downcast_mut::<Recorder>().unwrap())
            });
            assert!(a.triangles == b.triangles, "round {round}: triangles");
            assert_eq!(a.max_sy, b.max_sy, "round {round}");
            drawn += a.triangles.len();
            lent += a.lent;
        }
        assert!(drawn > 5_000 && lent > 500, "{drawn} {lent}");
    }

    #[test]
    fn the_saved_layout_of_the_gs_is_pinned() {
        let mut io = StateIo::probe();
        Gs::default().state_section(&mut io);
        let context_shape = "8,".repeat(12);
        let transfer_shape = "8,8,8,1,2,2,1,1,1,1,";
        let clut_shape = format!("{}2,2,", "4,".repeat(texture::CLUT_ENTRIES));
        let clut_hi_shape = "4,".repeat(texture::CLUT_ENTRIES);
        let vertex_shape = "4,4,4,1,1,1,1,1,4,4,4,2,2,";
        let regs_shape = "8,8,8,8,1,8,8,8,8,8,8,8,8,8,8,8,8,8,";
        let expected = format!(
            "GS  v2{{8,seq(1,){}1,8,1,1,8,4,4,{}{}{}{}{}{}{}{}1,{}}}",
            "8,".repeat(19),
            regs_shape,
            context_shape,
            context_shape,
            transfer_shape,
            clut_shape,
            vertex_shape,
            vertex_shape,
            vertex_shape,
            clut_hi_shape,
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn gs_savestate_round_trip_preserves_state() {
        let mut gs = setup_64x64_rgba32();
        gs.write_reg(reg::PRIM, PrimType::Point as u64, 10);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(10, 20, 30, 0x80, 1.0), 10);
        gs.write_reg(reg::XYZ2, pack_xyz2(5, 7, 100), 10);
        gs.catch_up(50_000);

        let mut io = StateIo::save();
        gs.state_section(&mut io);
        let bytes = io.into_bytes();

        let mut loaded = Gs::default();
        let mut load_io = StateIo::load(bytes);
        loaded.state_section(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(loaded, gs);
    }

    #[test]
    fn privileged_registers_are_at_their_documented_offsets() {
        assert_eq!(Privileged::Pmode.offset(), 0x00);
        assert_eq!(Privileged::Dispfb2.offset(), 0x90);
        assert_eq!(Privileged::Bgcolor.offset(), 0xE0);
        assert_eq!(Privileged::Siglblid.offset(), 0x1080);
        for pair in Privileged::ALL.windows(2) {
            assert!(pair[0].offset() < pair[1].offset());
        }
        let mut gs = Gs::new();
        gs.write64(Privileged::Bgcolor.offset(), 0x0011_2233, 5);
        assert_eq!(gs.read64(Privileged::Bgcolor.offset(), 6).0, 0x0011_2233);
        assert_eq!(gs.read32(Privileged::Bgcolor.offset(), 6).0, 0x0011_2233);
        gs.write32(Privileged::Siglblid.offset() + 4, 0xABCD_1234, 8);
        assert_eq!(gs.read64(Privileged::Siglblid.offset(), 9).0, 0xABCD_1234_0000_0000);
    }

    #[test]
    fn a_frame_has_262_lines_in_ntsc_and_312_in_pal() {
        assert_eq!(VideoTiming::NTSC.lines(), 262);
        assert_eq!(VideoTiming::PAL.lines(), 312);
        assert_eq!(VideoTiming::NTSC.ee_cycles_per_line(), 18_740);
        assert_eq!(VideoTiming::PAL.ee_cycles_per_line(), 18_872);
    }

    #[test]
    fn video_timing_raises_vblank_start_and_end_on_ee_and_iop_and_matches_stepped() {
        // Test lazy vs stepped over a window crossing VBLANK start and end.
        let mut gs = Gs::new();
        let vb_start = VideoTiming::NTSC.vblank_start_cycle();
        let frame_len = VideoTiming::NTSC.frame_cycles();
        // Jump close to VBLANK start so stepped test stays fast while crossing
        // both VBLANK start and VBLANK end boundaries.
        gs.catch_up(vb_start - 50);
        assert!(!gs.in_vblank);
        assert_eq!(gs.take_ee_irqs(), 0);
        assert_eq!(gs.take_iop_irqs(), 0);
        assert!(lazy_matches_stepped(&gs, vb_start - 50, vb_start + 50));

        // Catch up to VBLANK start and verify both EE and IOP lines.
        gs.catch_up(vb_start);
        assert!(gs.in_vblank);
        assert_eq!(gs.take_ee_irqs(), 1 << (EeIrq::VblankStart as u32));
        assert_eq!(gs.take_iop_irqs(), 1 << (IopIrq::VblankStart as u32));

        // Cross VBLANK end with lazy vs stepped.
        gs.catch_up(frame_len - 50);
        assert!(lazy_matches_stepped(&gs, frame_len - 50, frame_len + 50));
        gs.catch_up(frame_len);
        assert!(!gs.in_vblank);
        assert!(gs.odd_field);
        assert_eq!(gs.frame_count, 1);
        assert_eq!(gs.take_ee_irqs(), 1 << (EeIrq::VblankEnd as u32));
        assert_eq!(gs.take_iop_irqs(), 1 << (IopIrq::VblankEnd as u32));

        // Verify PAL timing boundaries as well.
        let mut pal = Gs::new();
        pal.set_standard(VideoStandard::Pal);
        let pal_vb = VideoTiming::PAL.vblank_start_cycle();
        pal.catch_up(pal_vb);
        assert!(pal.in_vblank);
        assert_eq!(pal.current_scanline(), 286);
        assert_eq!(pal.take_ee_irqs(), 1 << (EeIrq::VblankStart as u32));
        assert_eq!(pal.take_iop_irqs(), 1 << (IopIrq::VblankStart as u32));
    }

    #[test]
    fn point_primitive_respects_xyoffset_and_scissor_and_xyz3_does_not_draw() {
        let mut gs = setup_64x64_rgba32();
        // XYOFFSET = (10.0, 20.0) in 12.4 fixed-point (ps2tek, "GS Vertex Attributes").
        gs.write_reg(reg::XYOFFSET_1, (10u64 << 4) | ((20u64 << 4) << 32), 0);
        gs.write_reg(reg::PRIM, PrimType::Point as u64, 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0xAA, 0xBB, 0xCC, 0x80, 1.0), 0);
        // Vertex at (15, 27) - offset (10, 20) = pixel (5, 7).
        gs.write_reg(reg::XYZ2, pack_xyz2(15, 27, 42), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 5, 7), 0x80CC_BBAA);
        assert_eq!(read_pixel_raw(&gs.vram, 10 * 32, 1, Psm::Z32, 5, 7), 42);

        // XYZ3 does not draw (ps2tek, "GS Vertex Attributes").
        gs.write_reg(reg::XYZ3, pack_xyz2(16, 27, 99), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 6, 7), 0);

        // Scissor rejects pixel outside [0..=63].
        gs.write_reg(reg::SCISSOR_1, pack_scissor(0, 4, 0, 4), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(15, 25, 1), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 5, 5), 0);
    }

    #[test]
    fn line_and_line_strip_draw_expected_pixels() {
        let mut gs = setup_64x64_rgba32();
        // LineStrip with Gouraud shading (bit 3).
        gs.write_reg(reg::PRIM, (PrimType::LineStrip as u64) | (1 << 3), 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0, 0, 0, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(2, 2, 10), 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(200, 0, 0, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(6, 2, 10), 0);
        // Horizontal segment from x=2..=6: midpoint x=4 has red=100.
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 2, 2) & 0xFF, 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 4, 2) & 0xFF, 100);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 6, 2) & 0xFF, 200);
        // Third vertex continues strip from (6, 2) to (6, 4).
        gs.write_reg(reg::RGBAQ, pack_rgbaq(200, 100, 0, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(6, 4, 10), 0);
        assert_eq!((read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 6, 3) >> 8) & 0xFF, 50);
    }

    #[test]
    fn two_triangles_forming_a_quad_cover_every_pixel_once_regardless_of_winding() {
        let mut gs = setup_64x64_rgba32();
        // Use additive alpha blend (A=Src, B=0, C=FIX=0x80 in bits 32..=39, D=Dst)
        // so any double-drawn pixel on the shared diagonal would add twice!
        gs.write_reg(reg::ALPHA_1, (2 << 2) | (2 << 4) | (1 << 6) | (0x80u64 << 32), 0);
        // TriangleStrip with alpha blend (bit 6).
        gs.write_reg(reg::PRIM, (PrimType::TriangleStrip as u64) | (1 << 6), 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(10, 20, 30, 0x80, 1.0), 0);
        // Quad [4..12) x [4..12) as two opposing-winding strip triangles.
        gs.write_reg(reg::XYZ2, pack_xyz2(4, 4, 1), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(12, 4, 1), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(4, 12, 1), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(12, 12, 1), 0);

        for y in 3..13 {
            for x in 3..13 {
                let px = read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, x, y);
                let inside = (4..12).contains(&x) && (4..12).contains(&y);
                let want = if inside { 0x801E_140A } else { 0 };
                assert_eq!(px, want, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn sprite_primitive_fills_exact_rectangle_and_reads_out_through_crtc() {
        let mut gs = setup_64x64_rgba32();
        gs.write_reg(reg::PRIM, PrimType::Sprite as u64, 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0x11, 0x22, 0x33, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(2, 3, 50), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(6, 5, 50), 0);

        let mut frame = [0u8; 8 * 8 * 4];
        let circuit = DisplayCircuit {
            fbp_pages: 0,
            fbw_blocks: 1,
            psm: Psm::Ct32,
            dbx: 0,
            dby: 0,
            width: 8,
            height: 8,
        };
        assert_eq!(gs.readout_frame(circuit, &mut frame), frame.len());
        for y in 0..8usize {
            for x in 0..8usize {
                let off = (y * 8 + x) * 4;
                let inside = (2..6).contains(&x) && (3..5).contains(&y);
                let want = if inside { [0x11, 0x22, 0x33, 0xFF] } else { [0, 0, 0, 0xFF] };
                assert_eq!(&frame[off..off + 4], &want, "({x}, {y})");
            }
        }
    }

    #[test]
    fn fog_alpha_blend_colclamp_and_fbmask_follow_ps2tek_formulas() {
        let mut gs = setup_64x64_rgba32();
        // Pre-populate pixel (1, 1) with dst = (100, 50, 20, 0x80).
        write_pixel_raw(&mut gs.vram, 0, 1, Psm::Ct32, 1, 1, 0x8014_3264);

        // 1. Fog test (ps2tek, "GS Fog"):
        // ((F * in) >> 8) + (((255 - F) * FOGCOL) >> 8).
        // in = (200, 0, 0), F = 128, FOGCOL = (0, 200, 0) ->
        // R = (128*200)>>8 = 100, G = (127*200)>>8 = 99.
        gs.write_reg(reg::FOGCOL, 200 << 8, 0);
        gs.write_reg(reg::PRIM, (PrimType::Point as u64) | (1 << 5), 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(200, 0, 0, 0x40, 1.0), 0);
        gs.write_reg(reg::XYZF2, pack_xyzf2(0, 0, 10, 128), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 0, 0), 0x4000_6364);

        // 2. Alpha blend + COLCLAMP=0 (AND 0xFF) vs COLCLAMP=1 (clamp):
        // A=Src (200), B=0, C=FIX (0x80=128 in bits 32..=39), D=Dst (100) ->
        // (((200 - 0) * 128) >> 7) + 100 = 300.
        gs.write_reg(reg::ALPHA_1, (2 << 2) | (2 << 4) | (1 << 6) | (0x80u64 << 32), 0);
        gs.write_reg(reg::COLCLAMP, 0, 0); // wrap (& 0xFF): 300 & 0xFF = 44.
        gs.write_reg(reg::PRIM, (PrimType::Point as u64) | (1 << 6), 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(200, 0, 0, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(1, 1, 10), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 1, 1) & 0xFF, 44);

        // 3. FBMASK on PSMCT16: bit 63 of FRAME masks bit 15 of 16-bit color
        // (ps2tek, "GS Frame and Z Buffers").
        gs.write_reg(reg::FRAME_1, pack_frame(2, 1, Psm::Ct16, 0x8000_0000), 0);
        // Set existing 16-bit pixel at (0, 0) with alpha bit 15 = 1.
        write_pixel_raw(&mut gs.vram, 2 * 32, 1, Psm::Ct16, 0, 0, 0x8000);
        gs.write_reg(reg::PRIM, PrimType::Point as u64, 0);
        // Draw with alpha = 0 (bit 7 = 0), red = 0xF8 (5-bit 31).
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0xF8, 0, 0, 0, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(0, 0, 10), 0);
        // Alpha bit 15 must remain 1 because bit 63 of FRAME masked it.
        assert_eq!(read_pixel_raw(&gs.vram, 2 * 32, 1, Psm::Ct16, 0, 0), 0x801F);
    }

    #[test]
    fn alpha_test_date_and_depth_test_match_ps2tek() {
        let mut gs = setup_64x64_rgba32();
        // Alpha test: GREATER (6), AREF=0x40, AFAIL=ZB_ONLY (2).
        // Depth test: GEQUAL (2).
        let test = 1 | (6 << 1) | (0x40 << 4) | (2 << 12) | (1 << 16) | (2 << 17);
        gs.write_reg(reg::TEST_1, test, 0);
        gs.write_reg(reg::PRIM, PrimType::Point as u64, 0);

        // Alpha=0x20 fails alpha test -> AFAIL=ZB_ONLY updates Z=500, leaves FB=0.
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0xFF, 0, 0, 0x20, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(3, 3, 500), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 3, 3), 0);
        assert_eq!(read_pixel_raw(&gs.vram, 10 * 32, 1, Psm::Z32, 3, 3), 500);

        // Alpha=0x80 passes alpha test, but Z=400 < 500 fails GEQUAL depth test.
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0, 0xFF, 0, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(3, 3, 400), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 3, 3), 0);

        // Alpha=0x80, Z=500 passes GEQUAL -> updates FB.
        gs.write_reg(reg::XYZ2, pack_xyz2(3, 3, 500), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 3, 3), 0x8000_FF00);

        // DATE enabled with DATM=0 (bit 7 of dst alpha must be 0): fails since
        // dst alpha is 0x80 (bit 7 == 1).
        gs.write_reg(reg::TEST_1, (1 << 14) | (1 << 16) | (1 << 17), 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0, 0, 0xFF, 0x00, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(3, 3, 600), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 3, 3), 0x8000_FF00);
    }

    #[test]
    fn textured_clut_sprite_and_st_low_bit_truncation_match_ps2tek() {
        let mut gs = setup_64x64_rgba32();
        // Verify ST rounds lower 8 bits of S and T down to zero (ps2tek, "GS Textures").
        gs.write_reg(reg::ST, 0x3F80_00FF_3F80_00AB, 0);
        assert_eq!(gs.st, 0x3F80_0000_3F80_0000);

        // Put a 2-entry PSMCT32 CLUT at block 640 (page 20): index 1 = (100, 150, 200, 0x80).
        write_pixel_raw(&mut gs.vram, 640, 1, Psm::Ct32, 1, 0, 0x80C8_9664);
        // Put a PSMCT8 texture at block 704: texel (0, 0) = palette index 1.
        write_pixel_raw(&mut gs.vram, 704, 1, Psm::Ct8, 0, 0, 1);

        // TEX0: TBP0=704, TBW=1, PSM=PSMCT8(0x13), TW=3(8), TH=3(8),
        // TCC=RGBA(1), TFX=Modulate(0), CBP=640, CPSM=PSMCT32(0), CSM=0, CSA=0, CLD=1.
        let tex0 = 704u64
            | (1u64 << 14)
            | ((Psm::Ct8 as u64) << 20)
            | (3u64 << 26)
            | (3u64 << 30)
            | (1u64 << 34)
            | (640u64 << 37)
            | (1u64 << 61);
        gs.write_reg(reg::TEX0_1, tex0, 0);

        // Draw textured point with vertex color (0x80, 0x40, 0x80, 0x80) ->
        // Modulate: R=(128*100)>>7=100, G=(64*150)>>7=75, B=(128*200)>>7=200, A=(128*128)>>7=128.
        gs.write_reg(reg::PRIM, (PrimType::Point as u64) | (1 << 4) | (1 << 8), 0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0x80, 0x40, 0x80, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(0, 0, 1), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 0, 0), 0x80C8_4B64);
    }

    #[test]
    fn host_to_local_local_to_local_and_local_to_host_transfers_round_trip() {
        let mut gs = Gs::new();
        // 1. Host -> Local (PSMCT4, 16 pixels per 64-bit HWREG; ps2tek, "GS Transfers").
        let bitblt = (32u64 << 32) | (1u64 << 48) | ((Psm::Ct4 as u64) << 56);
        gs.write_reg(reg::BITBLTBUF, bitblt, 0);
        gs.write_reg(reg::TRXPOS, 0, 0);
        gs.write_reg(reg::TRXREG, 16 | (1 << 32), 0);
        gs.write_reg(reg::TRXDIR, 0, 0);
        gs.write_image(0xFEDC_BA98_7654_3210, 0);
        for x in 0..16u32 {
            assert_eq!(read_pixel_raw(&gs.vram, 32, 1, Psm::Ct4, x, 0), x);
        }

        // 2. Local -> Host with BUSDIR = 1 reads back the exact 64-bit doubleword.
        let bitblt_read = 32u64 | (1u64 << 16) | ((Psm::Ct4 as u64) << 24);
        gs.write_reg(reg::BITBLTBUF, bitblt_read, 10);
        gs.write_reg(reg::TRXPOS, 0, 10);
        gs.write_reg(reg::TRXREG, 16 | (1 << 32), 10);
        gs.write_reg(reg::TRXDIR, 1, 10);
        // Without BUSDIR=1, read_image returns None.
        assert_eq!(gs.read_image(12), None);
        gs.write64(Privileged::Busdir.offset(), 1, 14);
        assert_eq!(gs.read_image(16), Some(0xFEDC_BA98_7654_3210));
        assert_eq!(gs.read_image(18), None);

        // 3. Overlapping Local -> Local copy (PSMCT32, LR->UL order = 3).
        for x in 0..4u32 {
            write_pixel_raw(&mut gs.vram, 0, 1, Psm::Ct32, x, 0, 0x100 + x);
        }
        let bitblt_l2l = (1u64 << 16) | (1u64 << 48);
        gs.write_reg(reg::BITBLTBUF, bitblt_l2l, 20);
        // Copy x=0..4 to x=2..6 using LR->UL (dir=3) so overlap does not clobber.
        gs.write_reg(reg::TRXPOS, (2u64 << 32) | (3u64 << 59), 20);
        gs.write_reg(reg::TRXREG, 4 | (1 << 32), 20);
        gs.write_reg(reg::TRXDIR, 2, 20);
        for x in 0..4u32 {
            assert_eq!(read_pixel_raw(&gs.vram, 0, 1, Psm::Ct32, x + 2, 0), 0x100 + x);
        }

        // 4. 24-bit host->local->host transfer across 64-bit boundaries (4 pixels = 12 bytes).
        let bitblt24 = 64u64
            | (1u64 << 16)
            | ((Psm::Ct24 as u64) << 24)
            | (64u64 << 32)
            | (1u64 << 48)
            | ((Psm::Ct24 as u64) << 56);
        gs.write_reg(reg::BITBLTBUF, bitblt24, 30);
        gs.write_reg(reg::TRXPOS, 0, 30);
        gs.write_reg(reg::TRXREG, 4 | (1 << 32), 30);
        gs.write_reg(reg::TRXDIR, 0, 30);
        // Pixels: 0x332211, 0x665544, 0x998877, 0xCCBBAA.
        let dw0 = u64::from_le_bytes([0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
        let dw1 = u64::from_le_bytes([0x99, 0xAA, 0xBB, 0xCC, 0x00, 0x00, 0x00, 0x00]);
        gs.write_image(dw0, 30);
        gs.write_image(dw1, 30);
        assert_eq!(read_pixel_raw(&gs.vram, 64, 1, Psm::Ct24, 0, 0), 0x33_2211);
        assert_eq!(read_pixel_raw(&gs.vram, 64, 1, Psm::Ct24, 1, 0), 0x66_5544);
        assert_eq!(read_pixel_raw(&gs.vram, 64, 1, Psm::Ct24, 2, 0), 0x99_8877);
        assert_eq!(read_pixel_raw(&gs.vram, 64, 1, Psm::Ct24, 3, 0), 0xCC_BBAA);
        gs.write_reg(reg::TRXDIR, 1, 32);
        assert_eq!(gs.read_image(34), Some(dw0));
        assert_eq!(gs.read_image(36), Some(dw1));
        assert_eq!(gs.read_image(38), None);
    }

    #[test]
    fn prmode_context2_triangle_fan_and_color_functions_follow_ps2tek() {
        let mut gs = setup_64x64_rgba32();
        // Configure Context 2 at framebuffer page 4 (block 128), width 1, PSMCT32.
        gs.write_reg(reg::FRAME_2, pack_frame(4, 1, Psm::Ct32, 0), 0);
        gs.write_reg(reg::ZBUF_2, pack_zbuf(12, Psm::Z32, false), 0);
        gs.write_reg(reg::SCISSOR_2, pack_scissor(0, 63, 0, 63), 0);
        gs.write_reg(reg::TEST_2, (1 << 16) | (1 << 17), 0);
        // PRMODECONT = 0 -> attributes come from PRMODE (bit 9 = Context 2).
        gs.write_reg(reg::PRMODECONT, 0, 0);
        gs.write_reg(reg::PRMODE, 1 << 9, 0);
        gs.write_reg(reg::PRIM, PrimType::TriangleFan as u64, 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0x10, 0x20, 0x30, 0x80, 1.0), 0);
        // Fan with 4 vertices forming two triangles covering [0..4) x [0..4).
        gs.write_reg(reg::XYZ2, pack_xyz2(0, 0, 1), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(4, 0, 1), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(4, 4, 1), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(0, 4, 1), 0);
        // Drawn to Context 2 (page 4), Context 1 (page 0) stays untouched.
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 2, 2), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 4 * 32, 1, Psm::Ct32, 2, 2), 0x8030_2010);

        // Verify all four texture color functions against ps2tek ("GS Textures").
        let vtx = [0x80, 0x40, 0x20, 0x10];
        let tex = [100, 200, 120, 0x60];
        assert_eq!(texture::apply_color_function(0, false, vtx, tex), [100, 100, 30, 0x10]);
        assert_eq!(texture::apply_color_function(0, true, vtx, tex), [100, 100, 30, 0x0C]);
        assert_eq!(texture::apply_color_function(1, false, vtx, tex), [100, 200, 120, 0x10]);
        assert_eq!(texture::apply_color_function(1, true, vtx, tex), [100, 200, 120, 0x60]);
        assert_eq!(texture::apply_color_function(2, false, vtx, tex), [116, 116, 46, 0x10]);
        assert_eq!(texture::apply_color_function(2, true, vtx, tex), [116, 116, 46, 0x70]);
        assert_eq!(texture::apply_color_function(3, true, vtx, tex), [116, 116, 46, 0x60]);

        // Verify PSMCT24 and PSMCT8H share a 32-bit word without clobbering each other.
        write_pixel_raw(&mut gs.vram, 0, 1, Psm::Ct24, 10, 10, 0x0012_3456);
        write_pixel_raw(&mut gs.vram, 0, 1, Psm::Ct8H, 10, 10, 0xAB);
        assert_eq!(read_pixel_raw(&gs.vram, 0, 1, Psm::Ct24, 10, 10), 0x0012_3456);
        assert_eq!(read_pixel_raw(&gs.vram, 0, 1, Psm::Ct8H, 10, 10), 0xAB);
    }

    #[test]
    fn tex2_updates_format_and_clut_and_cld4_reloads_only_when_cbp_changes() {
        let mut gs = setup_64x64_rgba32();
        write_pixel_raw(&mut gs.vram, 640, 1, Psm::Ct32, 0, 0, 0x8011_2233);
        write_pixel_raw(&mut gs.vram, 672, 1, Psm::Ct32, 0, 0, 0x8044_5566);
        // Load CLUT from block 640 with CLD=4 (reload if CBP != CBP0, copy to CBP0).
        let tex0 =
            704u64 | (1u64 << 14) | ((Psm::Ct8 as u64) << 20) | (640u64 << 37) | (4u64 << 61);
        gs.write_reg(reg::TEX0_1, tex0, 0);
        assert_eq!(gs.clut.cbp0, 640);
        assert_eq!(gs.clut.entries[0], 0x8011_2233);

        // Mutate VRAM at block 640 and re-write TEX2 with same CBP=640, CLD=4:
        // must NOT reload because CBP == CBP0.
        write_pixel_raw(&mut gs.vram, 640, 1, Psm::Ct32, 0, 0, 0x80FF_FFFF);
        let tex2_same = ((Psm::Ct8 as u64) << 20) | (640u64 << 37) | (4u64 << 61);
        gs.write_reg(reg::TEX2_1, tex2_same, 0);
        assert_eq!(gs.clut.entries[0], 0x8011_2233);
        assert_eq!(Tex0Config::from_u64(gs.contexts[0].tex0).tbp0, 704);

        // Write TEX2 with new CBP=672, CLD=4: reloads cache and updates CBP0.
        let tex2_new = ((Psm::Ct8 as u64) << 20) | (672u64 << 37) | (4u64 << 61);
        gs.write_reg(reg::TEX2_1, tex2_new, 0);
        assert_eq!(gs.clut.cbp0, 672);
        assert_eq!(gs.clut.entries[0], 0x8044_5566);
    }

    #[test]
    fn gouraud_stq_textured_triangle_and_bilinear_lod_follow_ps2tek() {
        let mut gs = setup_64x64_rgba32();
        // 2x2 PSMCT32 texture at block 800: left column red=0, right column red=200.
        write_pixel_raw(&mut gs.vram, 800, 1, Psm::Ct32, 0, 0, 0x8000_0000);
        write_pixel_raw(&mut gs.vram, 800, 1, Psm::Ct32, 1, 0, 0x8000_00C8);
        write_pixel_raw(&mut gs.vram, 800, 1, Psm::Ct32, 0, 1, 0x8000_0000);
        write_pixel_raw(&mut gs.vram, 800, 1, Psm::Ct32, 1, 1, 0x8000_00C8);

        // TEX0: TBP0=800, TBW=1, PSM=PSMCT32, TW=1 (2 px), TH=1 (2 px),
        // TCC=RGB (0), TFX=Decal (1).
        let tex0 = 800u64 | (1u64 << 14) | (1u64 << 26) | (1u64 << 30) | (1u64 << 35);
        gs.write_reg(reg::TEX0_1, tex0, 0);
        // TEX1: LCM=1 (LOD=K), MMAG=1 (bilinear when LOD<0), K=-1.0 (0xFF0 in 12-bit signed).
        let tex1 = 1 | (1 << 5) | (0xFF0u64 << 32);
        gs.write_reg(reg::TEX1_1, tex1, 0);
        assert!(texture::select_bilinear(tex1, 1.0));

        // Triangle with Gouraud (bit 3) + Textured (bit 4), STQ mode (bit 8 = 0).
        gs.write_reg(reg::PRIM, (PrimType::Triangle as u64) | (1 << 3) | (1 << 4), 0);
        let st_mid = u64::from(0.5_f32.to_bits()) | (u64::from(0.5_f32.to_bits()) << 32);
        gs.write_reg(reg::ST, st_mid, 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0x80, 0x80, 0x80, 0x80, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(0, 0, 10), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(8, 0, 10), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(0, 8, 10), 0);
        // At (S=0.5, T=0.5, Q=1.0) on 2x2 texture -> U=1.0, V=1.0; bilinear around
        // (0.5, 0.5) averages 0 and 200 -> red=100.
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 1, 1) & 0xFF, 100);
    }

    #[test]
    fn loading_out_of_range_gs_state_clamps_indices_and_cursors() {
        let mut bad = Gs::new();
        bad.frame_cycle = u64::MAX - 10;
        bad.vtx_count = 99;
        bad.transfer.trxdir = 99;
        bad.transfer.tx = 0xFFFF;
        bad.transfer.ty = 0xFFFF;
        bad.transfer.carry_len = 99;
        bad.prmodecont = 0xFF;
        bad.colclamp = 0xFF;

        let mut io = StateIo::save();
        bad.state_section(&mut io);
        let bytes = io.into_bytes();

        let mut loaded = Gs::default();
        let mut load_io = StateIo::load(bytes);
        loaded.state_section(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert!(loaded.frame_cycle < VideoTiming::NTSC.frame_cycles());
        assert_eq!(loaded.vtx_count, 2);
        assert_eq!(loaded.transfer.trxdir, 3);
        assert_eq!(loaded.transfer.tx, 0xFFF);
        assert_eq!(loaded.transfer.ty, 0xFFF);
        assert_eq!(loaded.transfer.carry_len, 2);
        assert_eq!(loaded.prmodecont, 1);
        assert_eq!(loaded.colclamp, 1);
    }

    #[test]
    fn signal_and_label_update_siglblid_masked_and_csr_signal_is_w1c() {
        // Source: `ps2autotests` (`97469ff`), `gs/label.elf` and `gs/signal.elf`.
        let mut gs = Gs::new();

        // 1. LABEL masked set and clear on SIGLBLID[63:32], preserving SIGLBLID[31:0].
        gs.write64(Privileged::Siglblid.offset(), 0x0000_0000_7654_3210, 1);
        gs.write_reg(reg::LABEL, (0x0000_00F0u64 << 32) | 0xFFFF_FFFF, 2);
        assert_eq!(gs.read64(Privileged::Siglblid.offset(), 3).0, 0x0000_00F0_7654_3210);
        assert_eq!(gs.read64(Privileged::Csr.offset(), 3).0 & CSR_SIGNAL, 0);
        assert_eq!(gs.take_ee_irqs(), 0);

        gs.write64(Privileged::Siglblid.offset(), 0x3333_3333_3333_3333, 4);
        gs.write_reg(reg::LABEL, 0x0000_00F0u64 << 32, 5);
        assert_eq!(gs.read64(Privileged::Siglblid.offset(), 6).0, 0x3333_3303_3333_3333);

        // 2. SIGNAL masked set on SIGLBLID[31:0], sets CSR[SIGNAL], raises EeIrq::Gs when unmasked.
        gs.write64(Privileged::Siglblid.offset(), 0x7654_3210_0000_0000, 7);
        gs.write_reg(reg::SIGNAL, (0x0000_00F0u64 << 32) | 0xFFFF_FFFF, 8);
        assert_eq!(gs.read64(Privileged::Siglblid.offset(), 9).0, 0x7654_3210_0000_00F0);
        assert_eq!(gs.read64(Privileged::Csr.offset(), 9).0 & CSR_SIGNAL, 1);
        assert_eq!(gs.take_ee_irqs(), 1 << (EeIrq::Gs as u32));

        // 3. CSR[SIGNAL] is write-1-to-clear; writing 0 or upper 32 bits preserves it.
        gs.write64(Privileged::Csr.offset(), 0, 10);
        assert_eq!(gs.read64(Privileged::Csr.offset(), 10).0 & CSR_SIGNAL, 1);
        gs.write32(Privileged::Csr.offset() + 4, 0, 11);
        assert_eq!(gs.read64(Privileged::Csr.offset(), 11).0 & CSR_SIGNAL, 1);
        gs.write32(Privileged::Csr.offset(), 1, 12);
        assert_eq!(gs.read64(Privileged::Csr.offset(), 12).0 & CSR_SIGNAL, 0);

        // 4. SIGNAL masked clear with IMR[SIGMSK] set suppresses EeIrq::Gs while still setting CSR.
        gs.write64(Privileged::Imr.offset(), IMR_SIGMSK, 13);
        gs.write64(Privileged::Siglblid.offset(), 0x3333_3333_3333_3333, 14);
        gs.write_reg(reg::SIGNAL, 0x0000_00F0u64 << 32, 15);
        assert_eq!(gs.read64(Privileged::Siglblid.offset(), 16).0, 0x3333_3333_3333_3303);
        assert_eq!(gs.read64(Privileged::Csr.offset(), 16).0 & CSR_SIGNAL, 1);
        assert_eq!(gs.take_ee_irqs(), 0);

        // 5. Mutated savestate round-trip preserves CSR, IMR, SIGLBLID, SIGNAL, and LABEL.
        let mut save_io = StateIo::save();
        gs.state_section(&mut save_io);
        let bytes = save_io.into_bytes();
        let mut loaded = Gs::default();
        let mut load_io = StateIo::load(bytes);
        loaded.state_section(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(loaded, gs);
    }

    #[test]
    fn csr_reports_fifo_empty_field_toggle_vsint_and_finish() {
        let mut gs = Gs::new();
        let csr0 = gs.read64(Privileged::Csr.offset(), 0).0;
        assert_eq!(csr0 & 0xC000, CSR_FIFO_EMPTY);
        assert_eq!(csr0 & CSR_FIELD, 0);
        assert_eq!(csr0 & CSR_VSINT, 0);

        // FINISH raises CSR[FINISH] and EeIrq::Gs unless IMR[FINISHMSK] is set.
        gs.write_reg(reg::FINISH, 1, 5);
        assert_ne!(gs.read64(Privileged::Csr.offset(), 6).0 & CSR_FINISH, 0);
        assert_eq!(gs.take_ee_irqs(), 1 << (EeIrq::Gs as u32));
        gs.write64(Privileged::Csr.offset(), CSR_FINISH, 7);
        assert_eq!(gs.read64(Privileged::Csr.offset(), 8).0 & CSR_FINISH, 0);

        gs.write64(Privileged::Imr.offset(), IMR_FINISHMSK, 9);
        gs.write_reg(reg::FINISH, 1, 10);
        assert_ne!(gs.read64(Privileged::Csr.offset(), 11).0 & CSR_FINISH, 0);
        assert_eq!(gs.take_ee_irqs(), 0);

        // VBlank start sets VSINT and toggles FIELD; VBlank end keeps FIELD
        // stable for the upcoming active display scan.
        let timing = VideoTiming::NTSC;
        gs.catch_up(timing.vblank_start_cycle());
        let csr_vb_start = gs.read64(Privileged::Csr.offset(), timing.vblank_start_cycle()).0;
        assert_ne!(csr_vb_start & CSR_VSINT, 0);
        assert_ne!(csr_vb_start & CSR_FIELD, 0);
        gs.write64(Privileged::Csr.offset(), CSR_VSINT, timing.vblank_start_cycle());
        assert_eq!(
            gs.read64(Privileged::Csr.offset(), timing.vblank_start_cycle()).0 & CSR_VSINT,
            0
        );

        gs.catch_up(timing.frame_cycles());
        assert_ne!(gs.read64(Privileged::Csr.offset(), timing.frame_cycles()).0 & CSR_FIELD, 0);

        // CSR[RESET] clears latched events without leaving bit 9 stuck on readback.
        gs.write64(Privileged::Csr.offset(), CSR_RESET, timing.frame_cycles());
        let after_reset = gs.read64(Privileged::Csr.offset(), timing.frame_cycles()).0;
        assert_eq!(after_reset & CSR_W1C_MASK, 0);
        assert_eq!(after_reset & CSR_RESET, 0);
        assert_eq!(after_reset & 0xC000, CSR_FIFO_EMPTY);
    }

    #[test]
    fn csr_field_toggles_at_vblank_start_and_stays_stable_across_vblank_end() {
        let mut gs = Gs::new();
        let timing = VideoTiming::NTSC;
        let vb0 = timing.vblank_start_cycle();
        let f1 = timing.frame_cycles();
        let vb1 = f1 + vb0;

        // Active scan of frame 0: even field (0).
        assert_eq!(gs.read64(Privileged::Csr.offset(), vb0 - 1).0 & CSR_FIELD, 0);

        // At VBlank start, FIELD toggles immediately to odd (1) so code finishing
        // during VBlank observes the same upcoming field as code in active scan.
        assert_ne!(gs.read64(Privileged::Csr.offset(), vb0).0 & CSR_FIELD, 0);
        assert_ne!(gs.read64(Privileged::Csr.offset(), vb0 + 10_000).0 & CSR_FIELD, 0);

        // VBlank end does not toggle FIELD again; active scan of frame 1 stays odd (1).
        assert_ne!(gs.read64(Privileged::Csr.offset(), f1).0 & CSR_FIELD, 0);
        assert_ne!(gs.read64(Privileged::Csr.offset(), vb1 - 1).0 & CSR_FIELD, 0);

        // Next VBlank start toggles FIELD back to even (0).
        assert_eq!(gs.read64(Privileged::Csr.offset(), vb1).0 & CSR_FIELD, 0);
    }

    fn pack_dispfb(fbp_pages: u64, fbw_blocks: u64, psm: Psm, dbx: u64, dby: u64) -> u64 {
        (fbp_pages & 0x1FF)
            | ((fbw_blocks & 0x3F) << 9)
            | ((psm as u64 & 0x1F) << 15)
            | ((dbx & 0x7FF) << 32)
            | ((dby & 0x7FF) << 43)
    }

    fn pack_display(magh: u64, magv: u64, dw: u64, dh: u64) -> u64 {
        ((magh & 0xF) << 23) | ((magv & 0x3) << 27) | ((dw & 0xFFF) << 32) | ((dh & 0x7FF) << 44)
    }

    #[test]
    fn pcrtc_display_circuit_decodes_en1_en2_fallbacks_and_clamps() {
        // 1. PMODE.EN1 with non-zero FBP, MAGH=3, DW=2559, DH=447 -> 640x448.
        let dispfb1 = pack_dispfb(70, 10, Psm::Ct32, 0, 0);
        let display1 = pack_display(3, 0, 2559, 447);
        assert_eq!(
            pcrtc_display_circuit(0x1, dispfb1, display1, 0, 0, VideoStandard::Ntsc),
            Some(DisplayCircuit {
                fbp_pages: 70,
                fbw_blocks: 10,
                psm: Psm::Ct32,
                dbx: 0,
                dby: 0,
                width: 640,
                height: 448,
            })
        );

        // 2. PMODE.EN2 selects DISPFB2/DISPLAY2 with DBX/DBY offset and PSMCT16.
        let dispfb2 = pack_dispfb(12, 2, Psm::Ct16, 4, 2);
        let display2 = pack_display(3, 1, 255, 127);
        assert_eq!(
            pcrtc_display_circuit(0x2, dispfb1, display1, dispfb2, display2, VideoStandard::Ntsc),
            Some(DisplayCircuit {
                fbp_pages: 12,
                fbw_blocks: 2,
                psm: Psm::Ct16,
                dbx: 4,
                dby: 2,
                width: 64,
                height: 64,
            })
        );

        // 3. Zero DW/DH falls back to FBW*64 (clamped) and standard height (PAL=512).
        let dispfb_wide = pack_dispfb(3, 20, Psm::Ct8, 0, 0);
        assert_eq!(
            pcrtc_display_circuit(0x1, dispfb_wide, 0, 0, 0, VideoStandard::Pal),
            Some(DisplayCircuit {
                fbp_pages: 3,
                fbw_blocks: 20,
                psm: Psm::Ct32,
                dbx: 0,
                dby: 0,
                width: 1024,
                height: 512,
            })
        );

        // 4. Neither EN1 nor EN2 set: fall back to DISPFB1 if FBW > 0, else DISPFB2.
        assert_eq!(
            pcrtc_display_circuit(0x0, dispfb1, display1, dispfb2, display2, VideoStandard::Ntsc)
                .map(|c| c.fbp_pages),
            Some(70)
        );
        assert_eq!(
            pcrtc_display_circuit(0x0, 0, 0, dispfb2, display2, VideoStandard::Ntsc)
                .map(|c| c.fbp_pages),
            Some(12)
        );
        assert_eq!(pcrtc_display_circuit(0x0, 0, 0, 0, 0, VideoStandard::Ntsc), None);

        // 5. EN1 set with FBW1 == 0 and EN2 clear does not fall back to DISPFB2.
        assert_eq!(pcrtc_display_circuit(0x1, 0, 0, dispfb2, display2, VideoStandard::Ntsc), None);
    }

    #[test]
    fn gs_display_circuit_falls_back_cleanly_and_reads_vram_through_pcrtc() {
        // 1. Default fallback when both PCRTC and FRAME_1 are zero.
        let mut gs = Gs::new();
        assert_eq!(
            gs.display_circuit(),
            DisplayCircuit {
                fbp_pages: 0,
                fbw_blocks: 10,
                psm: Psm::Ct32,
                dbx: 0,
                dby: 0,
                width: 640,
                height: 448,
            }
        );
        gs.set_standard(VideoStandard::Pal);
        assert_eq!(gs.display_circuit().height, 512);
        gs.set_standard(VideoStandard::Ntsc);

        // 2. FRAME_1 fallback when PCRTC registers are zero.
        gs.write_reg(reg::FRAME_1, pack_frame(8, 5, Psm::Ct24, 0), 1);
        assert_eq!(
            gs.display_circuit(),
            DisplayCircuit {
                fbp_pages: 8,
                fbw_blocks: 5,
                psm: Psm::Ct24,
                dbx: 0,
                dby: 0,
                width: 320,
                height: 448,
            }
        );

        // 3. PCRTC circuit 1 overrides FRAME_1 and reads real RGBA8888 pixels from VRAM page 70.
        gs.write_reg(reg::FRAME_1, pack_frame(70, 2, Psm::Ct32, 0), 2);
        gs.write_reg(reg::SCISSOR_1, pack_scissor(0, 127, 0, 127), 2);
        gs.write_reg(reg::TEST_1, (1 << 16) | (1 << 17), 2);
        gs.write_reg(reg::PRIM, PrimType::Sprite as u64, 2);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0x12, 0x34, 0x56, 0x80, 1.0), 2);
        gs.write_reg(reg::XYZ2, pack_xyz2(10, 12, 1), 2);
        gs.write_reg(reg::XYZ2, pack_xyz2(20, 22, 1), 2);

        gs.write64(Privileged::Pmode.offset(), 0x1, 3);
        gs.write64(Privileged::Dispfb1.offset(), pack_dispfb(70, 2, Psm::Ct32, 0, 0), 3);
        gs.write64(Privileged::Display1.offset(), pack_display(3, 0, 511, 127), 3);

        let c1 = gs.display_circuit();
        assert_eq!((c1.fbp_pages, c1.fbw_blocks, c1.width, c1.height), (70, 2, 128, 128));
        let mut rgba = vec![0u8; usize::from(c1.width) * usize::from(c1.height) * 4];
        assert_eq!(gs.readout_frame(c1, &mut rgba), rgba.len());
        let hit = (15 * usize::from(c1.width) + 15) * 4;
        assert_eq!(&rgba[hit..hit + 4], &[0x12, 0x34, 0x56, 0xFF]);
        assert_eq!(&rgba[0..4], &[0x00, 0x00, 0x00, 0xFF]);

        // 4. PCRTC circuit 2 with DBX/DBY offset and PSMCT16 reads shifted VRAM pixels.
        gs.write_reg(reg::FRAME_1, pack_frame(12, 2, Psm::Ct16, 0), 4);
        gs.write_reg(reg::PRIM, PrimType::Sprite as u64, 4);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0xF8, 0x80, 0x40, 0x80, 1.0), 4);
        gs.write_reg(reg::XYZ2, pack_xyz2(6, 5, 1), 4);
        gs.write_reg(reg::XYZ2, pack_xyz2(10, 9, 1), 4);

        gs.write64(Privileged::Pmode.offset(), 0x2, 5);
        gs.write64(Privileged::Dispfb2.offset(), pack_dispfb(12, 2, Psm::Ct16, 4, 2), 5);
        gs.write64(Privileged::Display2.offset(), pack_display(3, 1, 255, 127), 5);

        let c2 = gs.display_circuit();
        assert_eq!(
            (c2.fbp_pages, c2.fbw_blocks, c2.psm, c2.dbx, c2.dby, c2.width, c2.height),
            (12, 2, Psm::Ct16, 4, 2, 64, 64)
        );
        let mut rgba2 = vec![0u8; usize::from(c2.width) * usize::from(c2.height) * 4];
        assert_eq!(gs.readout_frame(c2, &mut rgba2), rgba2.len());
        // Pixel (6, 5) in VRAM appears at (6 - dbx, 5 - dby) = (2, 3) in output.
        let hit2 = (3 * usize::from(c2.width) + 2) * 4;
        assert_eq!(&rgba2[hit2..hit2 + 4], &[0xF8, 0x80, 0x40, 0xFF]);
        assert_eq!(&rgba2[0..4], &[0x00, 0x00, 0x00, 0xFF]);
    }

    #[test]
    fn vram_block_tiling_isolates_adjacent_clut_blocks_and_bijects_every_page() {
        let mut vram = vec![0u8; VRAM_LEN];
        // Two adjacent 8x2 PSMCT32 CLUTs at blocks 0x3CF0 and 0x3CF1 must not collide.
        for y in 0..2u32 {
            for x in 0..8u32 {
                vram::write_pixel_raw(&mut vram, 0x3CF0, 1, Psm::Ct32, x, y, 0x1000 + y * 8 + x);
                vram::write_pixel_raw(&mut vram, 0x3CF1, 1, Psm::Ct32, x, y, 0x2000 + y * 8 + x);
            }
        }
        for y in 0..2u32 {
            for x in 0..8u32 {
                assert_eq!(
                    vram::read_pixel_raw(&vram, 0x3CF0, 1, Psm::Ct32, x, y),
                    0x1000 + y * 8 + x
                );
                assert_eq!(
                    vram::read_pixel_raw(&vram, 0x3CF1, 1, Psm::Ct32, x, y),
                    0x2000 + y * 8 + x
                );
            }
        }

        // Every pixel inside one 8 KB page maps to a distinct `(word_addr, sub)` within 0..2048.
        for psm in
            [Psm::Ct32, Psm::Ct16, Psm::Ct16S, Psm::Ct8, Psm::Ct4, Psm::Z32, Psm::Z16, Psm::Z16S]
        {
            let (pw, ph) = psm.page_dims();
            let mut seen = std::collections::HashSet::with_capacity((pw * ph) as usize);
            for y in 0..ph {
                for x in 0..pw {
                    let (word, sub) = vram::pixel_location(0, pw / 64, psm, x, y);
                    assert!(word < vram::WORDS_PER_PAGE, "{psm:?} ({x},{y}) out of page: {word}");
                    assert!(seen.insert((word, sub)), "{psm:?} duplicate location at ({x},{y})");
                }
            }
            assert_eq!(seen.len(), (pw * ph) as usize);
        }
    }

    #[test]
    fn csm1_256_clut_swizzle_texa_clamp_pabe_fba_and_scanmsk_work() {
        let mut gs = setup_64x64_rgba32();
        // CSM1 256-entry CLUT at block 640: entries 8..15 live at (0..7, 1) and
        // entries 16..23 live at (8..15, 0) in VRAM.
        write_pixel_raw(&mut gs.vram, 640, 1, Psm::Ct32, 0, 1, 0x8000_00AA); // index 8
        write_pixel_raw(&mut gs.vram, 640, 1, Psm::Ct32, 8, 0, 0x8000_BB00); // index 16
        write_pixel_raw(&mut gs.vram, 704, 1, Psm::Ct8, 0, 0, 8);
        write_pixel_raw(&mut gs.vram, 704, 1, Psm::Ct8, 1, 0, 16);

        let tex0 = 704u64
            | (1u64 << 14)
            | ((Psm::Ct8 as u64) << 20)
            | (3u64 << 26)
            | (3u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35) // Decal
            | (640u64 << 37)
            | (1u64 << 61); // CLD=1
        gs.write_reg(reg::TEX0_1, tex0, 0);
        assert_eq!(gs.clut.get(8), 0x8000_00AA);
        assert_eq!(gs.clut.get(16), 0x8000_BB00);

        // CLAMP_1: REGION_CLAMP U to [1..=1], CLAMP V.
        gs.write_reg(reg::CLAMP_1, 2 | (1 << 2) | (1 << 4) | (1 << 14), 0);
        gs.write_reg(reg::PRIM, (PrimType::Point as u64) | (1 << 4) | (1 << 8), 0);
        gs.write_reg(reg::UV, 0, 0); // U=0 clamped to MINU=1 -> index 16 (0x8000_BB00)
        gs.write_reg(reg::XYZ2, pack_xyz2(2, 2, 1), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 2, 2), 0x8000_BB00);

        // TEXA: TA0=0x40, AEM=1, TA1=0xC0 on a 16-bit texture.
        gs.write_reg(reg::TEXA, 0x40 | (1 << 15) | (0xC0u64 << 32), 0);
        write_pixel_raw(&mut gs.vram, 768, 1, Psm::Ct16, 0, 0, 0x0000); // black + a=0 -> AEM=1 => A=0
        write_pixel_raw(&mut gs.vram, 768, 1, Psm::Ct16, 1, 0, 0x001F); // red + a=0 => A=TA0=0x40
        write_pixel_raw(&mut gs.vram, 768, 1, Psm::Ct16, 2, 0, 0x801F); // red + a=1 => A=TA1=0xC0
        let tex0_16 = 768u64
            | (1u64 << 14)
            | ((Psm::Ct16 as u64) << 20)
            | (3u64 << 26)
            | (3u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35);
        gs.write_reg(reg::CLAMP_1, 0, 0);
        gs.write_reg(reg::TEX0_1, tex0_16, 0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(3, 2, 1), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 3, 2) >> 24, 0x00);
        gs.write_reg(reg::UV, 1 << 4, 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(4, 2, 1), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 4, 2) >> 24, 0x40);
        gs.write_reg(reg::UV, 2 << 4, 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(5, 2, 1), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 5, 2) >> 24, 0xC0);

        // FBA_1 forces alpha bit 7, SCANMSK=2 prohibits even Y rows.
        gs.write_reg(reg::FBA_1, 1, 0);
        gs.write_reg(reg::SCANMSK, 2, 0);
        gs.write_reg(reg::PRIM, PrimType::Point as u64, 0);
        gs.write_reg(reg::RGBAQ, pack_rgbaq(0x11, 0x22, 0x33, 0x10, 1.0), 0);
        gs.write_reg(reg::XYZ2, pack_xyz2(6, 4, 1), 0); // even Y -> masked out
        gs.write_reg(reg::XYZ2, pack_xyz2(6, 5, 1), 0); // odd Y -> drawn with alpha | 0x80 = 0x90
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 6, 4), 0);
        assert_eq!(read_fb_rgba32(&gs.vram, 0, 1, Psm::Ct32, 6, 5), 0x9033_2211);
    }

    #[test]
    fn hardware_psmt8_column_swizzle_matches_ps2_gs_byte_layout() {
        // Verify PSMCT32 <-> PSMT8 hardware swizzle at block 0, column 0:
        // pixel (0, 0) in PSMT8 -> word 0, byte 0; pixel (8, 0) -> word 0, byte 2;
        // pixel (0, 2) -> word 8, byte 1; pixel (4, 2) -> word 0, byte 1.
        assert_eq!(vram::pixel_location(0, 2, Psm::Ct8, 0, 0), (0, 0));
        assert_eq!(vram::pixel_location(0, 2, Psm::Ct8, 8, 0), (0, 2));
        assert_eq!(vram::pixel_location(0, 2, Psm::Ct8, 0, 2), (8, 1));
        assert_eq!(vram::pixel_location(0, 2, Psm::Ct8, 4, 2), (0, 1));
        // Odd column (y = 4..7): pixel (0, 4) -> word 16 + 8 = 24, byte 0.
        assert_eq!(vram::pixel_location(0, 2, Psm::Ct8, 0, 4), (24, 0));
        assert_eq!(vram::pixel_location(0, 2, Psm::Ct8, 4, 4), (16, 0));
    }

    #[test]
    fn unmasking_imr_raises_gs_irq_when_signal_or_finish_is_already_latched() {
        let mut gs = Gs::new();
        // Mask SIGNAL and FINISH in IMR first.
        gs.write64(Privileged::Imr.offset(), IMR_SIGMSK | IMR_FINISHMSK, 0);
        gs.write_reg(reg::SIGNAL, 0x0000_FFFF_0000_1234, 10);
        assert_ne!(gs.read64(Privileged::Csr.offset(), 10).0 & CSR_SIGNAL, 0);
        assert_eq!(gs.take_ee_irqs(), 0, "masked SIGNAL must not raise EeIrq::Gs");

        // Unmasking IMR.SIGMSK while CSR.SIGNAL is latched immediately raises EeIrq::Gs.
        gs.write64(Privileged::Imr.offset(), IMR_FINISHMSK, 20);
        assert_eq!(gs.take_ee_irqs(), 1 << (EeIrq::Gs as u32));

        // Same for FINISH.
        gs.write_reg(reg::FINISH, 0, 30);
        assert_eq!(gs.take_ee_irqs(), 0, "masked FINISH must not raise EeIrq::Gs");
        gs.write64(Privileged::Imr.offset(), 0, 40);
        assert_eq!(gs.take_ee_irqs(), 1 << (EeIrq::Gs as u32));
    }

    #[test]
    fn csm1_fast_clut_reload_matches_read_pixel_raw_and_skips_when_clean() {
        let mut gs = Gs::new();
        // Populate VRAM pages with distinct deterministic words across CT32 and CT16/CT16S.
        let cbp_blocks = 128u32; // page 4
        for i in 0..256u32 {
            let x = (i & 7) | ((i & 16) >> 1);
            let y = ((i & 8) >> 3) | ((i & 0xE0) >> 4);
            let v32 = 0x8000_0000 | (i << 16) | ((i ^ 0x5A) << 8) | (i.wrapping_mul(3) & 0xFF);
            write_pixel_raw(&mut gs.vram, cbp_blocks, 1, Psm::Ct32, x, y, v32);
        }
        // CSM1 256-entry CT32 load (CLD=1).
        let tex0_ct32 = (1u64 << 14)
            | ((Psm::Ct8 as u64) << 20)
            | (4u64 << 26)
            | (4u64 << 30)
            | (u64::from(cbp_blocks) << 37)
            | ((Psm::Ct32 as u64) << 51)
            | (1u64 << 61);
        gs.write_reg(reg::TEX0_1, tex0_ct32, 0);
        for i in 0..256u32 {
            let x = (i & 7) | ((i & 16) >> 1);
            let y = ((i & 8) >> 3) | ((i & 0xE0) >> 4);
            let want = vram::read_pixel_raw(&gs.vram, cbp_blocks, 1, Psm::Ct32, x, y);
            assert_eq!(gs.clut.get(i as usize), want, "CT32 CSM1 entry {i}");
        }
        let gen_after_load = gs.clut.generation.0;
        // Redundant TEX0 write with clean VRAM must skip reload and not bump generation.
        gs.write_reg(reg::TEX0_1, tex0_ct32, 1);
        assert_eq!(gs.clut.generation.0, gen_after_load);

        // Host-to-local VRAM write touching the CLUT page invalidates the skip cache.
        gs.write_reg(
            reg::BITBLTBUF,
            (u64::from(cbp_blocks) << 32) | (1u64 << 48) | ((Psm::Ct32 as u64) << 56),
            2,
        );
        gs.write_reg(reg::TRXPOS, 0, 2);
        gs.write_reg(reg::TRXREG, 2 | (1u64 << 32), 2);
        gs.write_reg(reg::TRXDIR, 0, 2);
        gs.write_reg(reg::HWREG, 0x8012_3456_80FE_DCBA, 2);
        gs.write_reg(reg::TEX0_1, tex0_ct32, 3);
        assert_eq!(gs.clut.get(0), 0x80FE_DCBA);
        assert_eq!(gs.clut.get(1), 0x8012_3456);
        assert!(gs.clut.generation.0 > gen_after_load);

        // CSM1 16-entry CT16 and CT16S with non-zero CSA offset (csa=19 -> entries_hi).
        let cbp16 = 256u32; // page 8
        for cpsm in [Psm::Ct16, Psm::Ct16S] {
            for i in 0..16u32 {
                let x = i & 7;
                let y = i >> 3;
                let raw16 = (0x8000 | (i * 0x0421)) & 0xFFFF;
                write_pixel_raw(&mut gs.vram, cbp16, 1, cpsm, x, y, raw16);
            }
            let csa = 19u64;
            let tex0_16 = (1u64 << 14)
                | ((Psm::Ct4 as u64) << 20)
                | (4u64 << 26)
                | (4u64 << 30)
                | (u64::from(cbp16) << 37)
                | ((cpsm as u64) << 51)
                | (csa << 56)
                | (1u64 << 61);
            gs.write_reg(reg::TEX0_1, tex0_16, 4);
            for i in 0..16u32 {
                let x = i & 7;
                let y = i >> 3;
                let want = vram::rgba5551_to_rgba32(vram::read_pixel_raw(
                    &gs.vram, cbp16, 1, cpsm, x, y,
                ) as u16);
                let dst = ((csa as usize) * 16 + i as usize) & 0x1FF;
                let got =
                    if dst < 256 { gs.clut.entries[dst] } else { gs.clut.entries_hi[dst - 256] };
                assert_eq!(got, want, "{cpsm:?} 16-entry CSM1 idx {i}");
            }
        }
    }

    #[test]
    fn write_hwreg_qwords_column_chunk_paths_match_scalar_hwreg_exact() {
        let qwords: Vec<u128> = (0..128u128)
            .map(|i| {
                let lo = 0x0102_0304_0506_0708u64.wrapping_mul(i as u64 + 1);
                let hi = 0x1122_3344_5566_7788u64.wrapping_mul(i as u64 + 17);
                u128::from(lo) | (u128::from(hi) << 64)
            })
            .collect();
        let cases = [
            (Psm::Ct32, 32u32, 8u32, 0u32, 0u32),
            (Psm::Ct32, 20u32, 6u32, 2u32, 3u32),
            (Psm::Z32, 16u32, 4u32, 0u32, 1u32),
            (Psm::Ct16, 32u32, 8u32, 0u32, 0u32),
            (Psm::Ct16S, 24u32, 6u32, 8u32, 5u32),
            (Psm::Ct8, 64u32, 8u32, 0u32, 0u32),
            (Psm::Ct4, 64u32, 8u32, 0u32, 0u32),
        ];
        for (psm, w, h, dx, dy) in cases {
            let mut gs_fast = Gs::new();
            let mut gs_ref = Gs::new();
            for gs in [&mut gs_fast, &mut gs_ref] {
                let bitblt = (64u64 << 32) | (2u64 << 48) | ((psm as u64) << 56);
                let trxpos = (u64::from(dx) << 32) | (u64::from(dy) << 48);
                let trxreg = u64::from(w) | (u64::from(h) << 32);
                gs.write_reg(reg::BITBLTBUF, bitblt, 0);
                gs.write_reg(reg::TRXPOS, trxpos, 0);
                gs.write_reg(reg::TRXREG, trxreg, 0);
                gs.write_reg(reg::TRXDIR, 0, 0);
            }
            gs_fast.write_image_qwords(&qwords, 1);
            for &qw in &qwords {
                gs_ref.write_image(qw as u64, 1);
                gs_ref.write_image((qw >> 64) as u64, 1);
            }
            assert_eq!(
                gs_fast.vram, gs_ref.vram,
                "VRAM mismatch for {psm:?} {w}x{h} at ({dx},{dy})"
            );
            assert_eq!(gs_fast.transfer, gs_ref.transfer, "TransferState mismatch for {psm:?}");
        }
    }

    #[test]
    fn primitives_exceeding_guard_band_span_are_discarded() {
        let mut gs = Gs::new();
        gs.write_reg(reg::FRAME_1, 1u64 << 16, 0); // 64px wide CT32 at page 0
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 4, 0); // ZMSK=1
        gs.write_reg(reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        let xyz = |x_px: u64, y_px: u64| -> u64 {
            ((x_px * 16) & 0xFFFF) | (((y_px * 16) & 0xFFFF) << 16) | (100u64 << 32)
        };

        // Valid red triangle covering (20, 20).
        gs.write_reg(reg::PRIM, 3, 0); // Triangle
        gs.write_reg(reg::RGBAQ, 0x8000_00F0, 0); // R=0xF0
        gs.write_reg(reg::XYZ2, xyz(0, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(60, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(0, 60), 0);
        let red_px = vram::read_pixel_raw(&gs.vram, 0, 1, Psm::Ct32, 20, 20);
        assert_eq!(red_px & 0x00FF_FFFF, 0x0000_00F0);

        // Wrapped/oversized green triangle (span_x = 2500 >= 2048) must be discarded.
        gs.write_reg(reg::RGBAQ, 0x8000_E000, 0); // G=0xE0
        gs.write_reg(reg::XYZ2, xyz(0, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(2500, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(0, 60), 0);
        assert_eq!(
            vram::read_pixel_raw(&gs.vram, 0, 1, Psm::Ct32, 20, 20) & 0x00FF_FFFF,
            0x0000_00F0,
            "triangle with X span >= 2048 px must not overwrite framebuffer"
        );

        // Exact boundary Y span = 2048 (0x8000 in 12.4) must also be discarded.
        gs.write_reg(reg::RGBAQ, 0x80D0_0000, 0); // B=0xD0
        gs.write_reg(reg::XYZ2, xyz(0, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(60, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(0, 2048), 0);
        assert_eq!(
            vram::read_pixel_raw(&gs.vram, 0, 1, Psm::Ct32, 20, 20) & 0x00FF_FFFF,
            0x0000_00F0,
            "triangle with Y span == 2048 px must be discarded"
        );

        // Valid triangle with span 2047 (< 2048), clipped by scissor, must draw normally.
        gs.write_reg(reg::PRIM, 3, 0); // Triangle
        gs.write_reg(reg::RGBAQ, 0x80C0_4020, 0);
        gs.write_reg(reg::XYZ2, xyz(0, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(2047, 0), 0);
        gs.write_reg(reg::XYZ2, xyz(0, 2047), 0);
        assert_eq!(
            vram::read_pixel_raw(&gs.vram, 0, 1, Psm::Ct32, 20, 20) & 0x00FF_FFFF,
            0x00C0_4020,
            "triangle with span 2047 px (< 2048) must draw normally"
        );

        // Axis-aligned fullscreen clear Sprite with span >= 2048 (e.g. (-1536,-1600)..(2048,2271)
        // via XYOFFSET=2048, span 3584x3871) must NOT be discarded and must clear color+Z inside SCISSOR.
        gs.write_reg(reg::ZBUF_1, 4, 0); // ZMSK=0, ZBP=4 (Z32)
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ALWAYS
        gs.write_reg(reg::XYOFFSET_1, (2048u64 * 16) | ((2048u64 * 16) << 32), 0);
        gs.write_reg(reg::PRIM, 6, 0); // Sprite
        gs.write_reg(reg::RGBAQ, 0x8011_2233, 0);
        let xyz_z = |x_px: u64, y_px: u64, z: u64| -> u64 {
            ((x_px * 16) & 0xFFFF) | (((y_px * 16) & 0xFFFF) << 16) | (z << 32)
        };
        // With XYOFFSET=2048: raw (512, 448) -> (-1536, -1600); raw (4095, 4095) -> (2047, 2047).
        gs.write_reg(reg::XYZ2, xyz_z(512, 448, 0x1234), 0);
        gs.write_reg(reg::XYZ2, xyz_z(4095, 4095, 0x1234), 0);
        assert_eq!(
            vram::read_pixel_raw(&gs.vram, 0, 1, Psm::Ct32, 20, 20) & 0x00FF_FFFF,
            0x0011_2233,
            "large Sprite with span >= 2048 px must clear color inside SCISSOR"
        );
        assert_eq!(
            vram::read_pixel_raw(&gs.vram, 4 * 32, 1, Psm::Z32, 20, 20),
            0x1234,
            "large Sprite with span >= 2048 px must clear Z inside SCISSOR"
        );
    }

    #[test]
    fn mark_rect_blocks_covers_every_pixel_across_all_psms_and_unaligned_bases() {
        let psms = [
            Psm::Ct32,
            Psm::Ct24,
            Psm::Ct16,
            Psm::Ct16S,
            Psm::Ct8,
            Psm::Ct4,
            Psm::Z32,
            Psm::Z24,
            Psm::Z16,
            Psm::Z16S,
        ];
        let cases: &[(u32, u32, u32, u32, u32, u32)] = &[
            (0, 2, 0, 0, 128, 64),   // full multi-page aligned
            (7, 2, 0, 0, 128, 64),   // full multi-page unaligned base_blocks
            (19, 4, 5, 3, 41, 29),   // partial sub-page unaligned base_blocks
            (32, 1, 60, 28, 16, 12), // straddling page boundary
        ];
        for psm in psms {
            for &(base_blocks, bw_blocks, sx, sy, w, h) in cases {
                let mut pages = [0u64; 8];
                let mut blocks = [0u32; 512];
                vram::mark_rect_blocks(
                    base_blocks,
                    bw_blocks,
                    psm,
                    sx,
                    sy,
                    w,
                    h,
                    &mut pages,
                    &mut blocks,
                );
                // Every pixel in the rect must land in a marked 256-byte block and page.
                for y in sy..sy + h {
                    for x in sx..sx + w {
                        let (word_addr, _) =
                            vram::pixel_location(base_blocks, bw_blocks, psm, x & 0x7FF, y & 0x7FF);
                        let blk = (word_addr / vram::WORDS_PER_BLOCK) & 0x3FFF;
                        let page = blk >> 5;
                        assert_ne!(
                            pages[page >> 6] & (1u64 << (page & 63)),
                            0,
                            "missing dirty page for {psm:?} base={base_blocks} ({x},{y})"
                        );
                        assert_ne!(
                            blocks[page] & (1u32 << (blk & 31)),
                            0,
                            "missing dirty block for {psm:?} base={base_blocks} ({x},{y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn write_hwreg_bytes_matches_write_hwreg_qwords_exact() {
        for (psm, bw, w, h) in [
            (Psm::Ct32, 2u64, 64u64, 16u64),
            (Psm::Ct16, 2, 64, 16),
            (Psm::Ct8, 2, 128, 16),
            (Psm::Ct4, 2, 128, 16),
        ] {
            let mut gs_qw = Gs::new();
            let mut gs_bytes = Gs::new();
            let bitblt = (bw << 48) | (u64::from(psm as u8) << 56);
            let trxreg = w | (h << 32);
            for gs in [&mut gs_qw, &mut gs_bytes] {
                gs.write_reg(reg::BITBLTBUF, bitblt, 0);
                gs.write_reg(reg::TRXPOS, 0, 0);
                gs.write_reg(reg::TRXREG, trxreg, 0);
                gs.write_reg(reg::TRXDIR, 0, 0);
            }
            let total_bytes = ((w * h * u64::from(psm.transfer_bpp())) / 8) as usize;
            let raw: Vec<u8> =
                (0..total_bytes).map(|i| (i.wrapping_mul(73) ^ 0x5A) as u8).collect();
            let qws: Vec<u128> =
                raw.as_chunks::<16>().0.iter().map(|c| u128::from_le_bytes(*c)).collect();
            gs_qw.write_image_qwords(&qws, 10);
            gs_bytes.write_image_bytes(&raw, 10);
            assert_eq!(gs_bytes.vram, gs_qw.vram, "VRAM mismatch for {psm:?}");
            assert_eq!(gs_bytes.transfer, gs_qw.transfer, "transfer cursor mismatch for {psm:?}");
        }
    }

    #[test]
    fn pcrtc_crt_init_registers_store_full_64bit_values_and_survive_csr_reset() {
        let mut gs = Gs::new();
        // Exercise the 7-write NTSC SetGsCrt sequence (`SMODE1` reset, `SYNCH1`,
        // `SYNCH2`, `SYNCV`, `SMODE2`, `SRFSH`, `SMODE1` run).
        gs.write64(Privileged::Smode1.offset(), 0x0000_0007_4083_4504, 1);
        gs.write64(Privileged::Synch1.offset(), 0x0007_F5B6_1F06_F040, 2);
        gs.write64(Privileged::Synch2.offset(), 0x0000_0000_0033_A4D8, 3);
        gs.write64(Privileged::Syncv.offset(), 0x00C7_8006_01A0_1801, 4);
        gs.write64(Privileged::Smode2.offset(), 0x3, 5);
        gs.write64(Privileged::Srfsh.offset(), 0x8, 6);
        gs.write64(Privileged::Smode1.offset(), 0x0000_0007_4081_4504, 7);

        // CSR.RESET resets drawing/transfer state without clobbering PCRTC timing registers.
        gs.write64(Privileged::Csr.offset(), CSR_RESET, 8);

        assert_eq!(gs.read64(Privileged::Smode1.offset(), 9).0, 0x0000_0007_4081_4504);
        assert_eq!(gs.read64(Privileged::Smode2.offset(), 9).0, 0x3);
        assert_eq!(gs.read64(Privileged::Srfsh.offset(), 9).0, 0x8);
        assert_eq!(gs.read64(Privileged::Synch1.offset(), 9).0, 0x0007_F5B6_1F06_F040);
        assert_eq!(gs.read64(Privileged::Synch2.offset(), 9).0, 0x0000_0000_0033_A4D8);
        assert_eq!(gs.read64(Privileged::Syncv.offset(), 9).0, 0x00C7_8006_01A0_1801);
        assert_eq!(gs.display_circuit().width, 640);
        assert_eq!(gs.display_circuit().height, 448);
    }
}
