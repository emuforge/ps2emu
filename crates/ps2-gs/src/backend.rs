//! Hardware GS rendering backend abstraction (`GsBackend`).
//!
//! Keeps `ps2-gs` `#![forbid(unsafe_code)]` while allowing an external hardware
//! rasterizer (such as `ps2-gs-vk`) to accelerate primitive rasterization,
//! upscaling (`1x..=8x`), texture/anisotropic filtering, deinterlacing, and
//! FXAA post-processing without altering savestate layout or core determinism.

use core::any::Any;
use core::fmt;

use crate::crtc::DisplayCircuit;
use crate::regs::{Context, DrawAttrs, Vertex};
use crate::texture::ClutCache;
use crate::vram::Psm;
use crate::words::WordList;

/// Texture filtering override for hardware GS rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GsTextureFilter {
    /// Follow each primitive's `TEX1.MMAG`/`MMIN` setting (default).
    #[default]
    Native,
    /// Force bilinear filtering on all textured primitives.
    Bilinear,
    /// Force nearest-neighbor sampling on all textured primitives.
    Nearest,
}

/// Deinterlacing mode applied when `SMODE2.INT == 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GsDeinterlaceMode {
    /// Line-double the active field (`Bob` / `FRAME` line-doubling; crispest for 60 Hz motion).
    #[default]
    Bob,
    /// Blend consecutive scanlines vertically to smooth interlace shimmer.
    Blend,
    /// Combine even and odd lines directly (`Weave`).
    Weave,
}

/// Hardware GS rendering options (render scale, FXAA, anisotropy, filtering, deinterlacing).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GsRenderConfig {
    /// Internal resolution multiplier (`1`, `2`, `3`, `4`, `6`, or `8`; clamped to `1..=8`).
    pub render_scale: u32,
    /// Enable FXAA post-process anti-aliasing.
    pub fxaa: bool,
    /// Anisotropic texture filtering level (`1` = off, `2`, `4`, `8`, `16`).
    pub anisotropy: u32,
    /// Texture filtering mode (`Native`, `Bilinear`, `Nearest`).
    pub texture_filter: GsTextureFilter,
    /// Interlaced display deinterlacing mode (`Bob`, `Blend`, `Weave`).
    pub deinterlace: GsDeinterlaceMode,
}

impl Default for GsRenderConfig {
    fn default() -> Self {
        Self {
            render_scale: 1,
            fxaa: false,
            anisotropy: 1,
            texture_filter: GsTextureFilter::Native,
            deinterlace: GsDeinterlaceMode::Bob,
        }
    }
}

/// Complete immutable snapshot of one kicked GS primitive for a hardware backend.
#[derive(Clone, Copy, Debug)]
pub struct GsDrawPrim {
    /// Decoded `PRIM`/`PRMODE` attributes.
    pub attrs: DrawAttrs,
    /// Active drawing context (`contexts[attrs.context]`).
    pub ctx: Context,
    /// `TEXA` register (`TA0` bits 0..=7, `AEM` bit 15, `TA1` bits 32..=39).
    pub texa: u64,
    /// `FOGCOL` register (`R` 0..=7, `G` 8..=15, `B` 16..=23).
    pub fogcol: u64,
    /// `COLCLAMP` register (bit 0).
    pub colclamp: u64,
    /// `PABE` register (bit 0).
    pub pabe: u64,
    /// `SCANMSK` register (bits 0..=1).
    pub scanmsk: u64,
    /// Completed primitive vertices (`1` for point, `2` for line/sprite, `3` for triangle).
    pub vertices: [Vertex; 3],
    /// Number of valid vertices in `vertices`.
    pub vertex_count: u8,
    /// A number for each vertex, the same as long as it is the same kicked vertex.
    pub vertex_ids: [u64; 3],
    /// Non-serialized draw-state generation counter bumped whenever any draw
    /// context or pipeline register changes.
    pub state_gen: u64,
}

/// One vertex as the GPU decodes it: X (12.4, 24 bits) and fog, Y (12.4), Z, RGBA,
/// S or 10.4 U and V, T, Q, and [`VertexFormat::word`].
pub type HwVertex = [u32; HW_VERTEX_WORDS];
/// Words of one [`HwVertex`].
pub const HW_VERTEX_WORDS: usize = 8;

/// What is the same in every vertex of a draw.
#[derive(Clone, Copy, Debug, Default)]
pub struct VertexFormat {
    /// The last word of each vertex.
    pub word: u32,
    /// The texture coordinates are U and V.
    pub use_uv: bool,
}

impl VertexFormat {
    /// The vertex as the GPU decodes it, with the color of `color`.
    #[inline(always)]
    #[must_use]
    pub fn pack(self, v: &Vertex, color: &Vertex) -> HwVertex {
        [
            (v.sx as u32 & 0x00FF_FFFF) | (u32::from(v.fog) << 24),
            v.sy as u32,
            v.z,
            u32::from_le_bytes([color.r, color.g, color.b, color.a]),
            if self.use_uv { u32::from(v.u) | (u32::from(v.v) << 16) } else { v.s_bits },
            v.t_bits,
            v.q_bits,
            self.word,
        ]
    }
}

/// Triangles that are drawn alike, in lists that a [`GsBackend`] lends.
#[derive(Debug, Default)]
pub struct TriangleLane {
    /// Words of the vertices, [`HW_VERTEX_WORDS`] each.
    pub vertices: WordList,
    /// Three for each triangle: which vertices it has.
    pub indices: WordList,
    /// The largest Y (12.4) of the triangles added.
    pub max_sy: i32,
    /// [`GsDrawPrim::state_gen`] that the triangles are drawn with.
    pub state_gen: u64,
    /// Generation of the CLUT that the triangles are drawn with.
    pub clut_gen: u64,
    /// The format of the vertices.
    pub format: VertexFormat,
    /// Each vertex keeps its color. Otherwise the last one's counts.
    pub gouraud: bool,
    /// The lowest and highest alpha that can be drawn with the others.
    pub alphas: (u8, u8),
    /// The last triangle's [`GsDrawPrim::vertex_ids`], and where its vertices are.
    pub last: ([u64; 3], [u32; 3]),
}

impl TriangleLane {
    /// Whether a triangle with these vertices can be drawn with the others.
    #[inline(always)]
    #[must_use]
    pub fn takes(&self, state_gen: u64, clut_gen: u64, vs: &[Vertex; 3]) -> bool {
        let fits = |v: &Vertex| v.a >= self.alphas.0 && v.a <= self.alphas.1;
        self.state_gen == state_gen
            && self.clut_gen == clut_gen
            && fits(&vs[2])
            && (!self.gouraud || (fits(&vs[0]) && fits(&vs[1])))
    }

    /// Where a vertex is, which is added unless the last triangle has it.
    pub(crate) fn place(&mut self, v: &Vertex, id: u64) -> u32 {
        if let Some(k) = self.last.0.iter().position(|last| *last == id) {
            return self.last.1[k];
        }
        let at = (self.vertices.len() / HW_VERTEX_WORDS) as u32;
        self.vertices.extend_from_slice(&self.format.pack(v, v));
        at
    }

    /// Adds a triangle whose three screen-space `(sx, sy)` coordinates are already
    /// known to the caller, unless its X or Y span exceeds the GS guard band.
    /// Checking coordinates from CPU data keeps [`Self::vertices`] strictly
    /// write-only so it can stream straight into write-combined GPU buffers.
    #[inline(always)]
    pub(crate) fn add_if_drawable_xy(&mut self, triangle: [u32; 3], xy: [(i32, i32); 3]) {
        let span = |a: i32, b: i32, c: i32| a.max(b).max(c) - a.min(b).min(c);
        if span(xy[0].0, xy[1].0, xy[2].0) < crate::MAX_PRIM_SPAN_12_4
            && span(xy[0].1, xy[1].1, xy[2].1) < crate::MAX_PRIM_SPAN_12_4
        {
            self.indices.extend_from_slice(&triangle);
            self.max_sy = self.max_sy.max(xy[0].1).max(xy[1].1).max(xy[2].1);
        }
    }

    /// Adds the triangle `vs` if it is the next one of a strip whose last triangle is the
    /// last one here, and is drawn like it. Then only its last vertex is new.
    #[inline(always)]
    pub fn push_next_of_strip(
        &mut self,
        state_gen: u64,
        clut_gen: u64,
        vs: &[Vertex; 3],
        ids: &[u64; 3],
    ) -> bool {
        let new = &vs[2];
        let (last_ids, last_at) = self.last;
        if last_ids[1] != ids[0]
            || last_ids[2] != ids[1]
            || !self.gouraud
            || self.state_gen != state_gen
            || self.clut_gen != clut_gen
            || new.a < self.alphas.0
            || new.a > self.alphas.1
        {
            return false;
        }
        let at = [last_at[1], last_at[2], (self.vertices.len() / HW_VERTEX_WORDS) as u32];
        self.vertices.extend_from_slice(&self.format.pack(new, new));
        self.indices.extend_from_slice(&at);
        self.last = (*ids, at);
        self.max_sy = self.max_sy.max(new.sy);
        true
    }

    /// Adds a triangle. The vertices that the one before it has too are not added again.
    #[inline(always)]
    pub fn push(&mut self, vs: &[Vertex; 3], ids: &[u64; 3]) {
        let mut at = [0u32; 3];
        for i in 0..3 {
            // With flat shading a vertex has the color of its triangle.
            let shared = self.last.0.iter().position(|id| *id == ids[i] && self.gouraud);
            at[i] =
                shared.map_or((self.vertices.len() / HW_VERTEX_WORDS) as u32, |k| self.last.1[k]);
            if shared.is_none() {
                let color = if self.gouraud { &vs[i] } else { &vs[2] };
                self.vertices.extend_from_slice(&self.format.pack(&vs[i], color));
            }
        }
        self.indices.extend_from_slice(&at);
        self.last = (*ids, at);
        self.max_sy = self.max_sy.max(vs[0].sy).max(vs[1].sy).max(vs[2].sy);
    }
}

/// Optional hardware renderer attached to [`crate::Gs`].
pub trait GsBackend: Send + Any {
    /// Updates runtime rendering options (scale, FXAA, anisotropy, filters, deinterlacing).
    fn set_config(&mut self, config: GsRenderConfig);

    /// Returns the currently active rendering options.
    fn config(&self) -> GsRenderConfig;

    /// Notifies the backend that CPU/DMA transfers modified canonical 4 MB VRAM.
    /// `dirty_pages` is a 512-bit mask of 8 KiB GS VRAM pages touched since the
    /// last notification, and `dirty_blocks[page]` is the exact 32-bit mask of
    /// modified 256-byte GS blocks inside each set page.
    fn on_vram_write(&mut self, vram: &[u8], dirty_pages: [u64; 8], dirty_blocks: &[u32; 512]);

    /// Submits one completed primitive to the hardware renderer.
    ///
    /// Returns `true` when the backend accepted the draw and the 1x CPU software
    /// rasterizer should be skipped.
    fn on_draw(&mut self, prim: &GsDrawPrim, vram: &[u8], clut: &ClutCache) -> bool;

    /// Lends the lists that the triangle of the [`Self::on_draw`] just before went to, for
    /// more triangles that are drawn like it. [`crate::Gs`] gives them back with
    /// [`Self::close_triangles`] before it calls anything else here.
    fn open_triangles(&mut self) -> Option<Box<TriangleLane>> {
        None
    }

    /// Takes back what [`Self::open_triangles`] lent.
    #[allow(clippy::boxed_local)]
    fn close_triangles(&mut self, _lane: Box<TriangleLane>) {}

    /// Synchronizes a rendered VRAM region back into 1x CPU `vram` before a
    /// `TRXDIR = 1` (Local->Host) VRAM readback completes.
    #[allow(clippy::too_many_arguments)]
    fn on_local_to_host_readback(
        &mut self,
        vram: &mut [u8],
        sbp: u32,
        sbw: u32,
        spsm: Psm,
        sx: u32,
        sy: u32,
        w: u32,
        h: u32,
    );

    /// Handles or synchronizes a `TRXDIR = 2` (Local->Local) VRAM copy.
    ///
    /// Returns `true` when the backend executed the copy directly on GPU VRAM
    /// (skipping CPU `exec_local_to_local` and CPU->GPU re-upload). Returns
    /// `false` after syncing any GPU-resident source/destination pages into
    /// `vram` so CPU `exec_local_to_local` can run on fresh pixels.
    #[allow(clippy::too_many_arguments)]
    fn on_local_to_local(
        &mut self,
        _vram: &mut [u8],
        _sbp: u32,
        _sbw: u32,
        _spsm: Psm,
        _sx: u32,
        _sy: u32,
        _dbp: u32,
        _dbw: u32,
        _dpsm: Psm,
        _dx: u32,
        _dy: u32,
        _w: u32,
        _h: u32,
        _dir_bits: u8,
    ) -> bool {
        false
    }

    /// Returns the 4 MB local memory as the console would have it now: `vram`
    /// with everything on it that only the GPU holds, color and Z. `None` means
    /// that `vram` is already complete.
    ///
    /// Changes nothing that a later draw, transfer or picture depends on, so
    /// that a game goes on after a save as it does without one.
    fn snapshot_vram(&mut self, vram: &[u8]) -> Option<Vec<u8>>;

    /// Resets hardware render targets and uploads canonical VRAM after savestate load.
    fn on_load_state(&mut self, vram: &[u8], clut: &ClutCache);

    /// Flushes queued draws, applies deinterlacing and optional FXAA, and writes
    /// an RGBA8888 frame into `out_rgba`. Returns `Some((width, height))` on
    /// success or `None` to fall back to 1x software readout.
    fn render_display(
        &mut self,
        vram: &[u8],
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
    ) -> Option<(u32, u32)>;

    /// Pipelined variant of [`Self::render_display`] for live interactive
    /// presentation: submits the current frame asynchronously on the GPU and
    /// returns the completed previous frame's RGBA8888 pixels so CPU emulation
    /// overlaps GPU rasterization. Returns `Some((0, 0))` (with empty `out_rgba`)
    /// on the priming frame before the first GPU frame finishes. Defaults to
    /// synchronous [`Self::render_display`].
    fn render_display_pipelined(
        &mut self,
        vram: &[u8],
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
    ) -> Option<(u32, u32)> {
        self.render_display(vram, circuit, interlaced_frame, odd_field, out_rgba)
    }

    /// Downcast hook for platform-specific presentation (e.g. zero-copy sharing).
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Non-serialized host-cache slot holding an optional [`GsBackend`], its dirty
/// VRAM page bitmask, draw-state generation counter, and CSM1 CLUT skip cache
/// while preserving `Clone`, `Debug`, `Default`, `PartialEq`, and `Eq` on
/// [`crate::Gs`].
pub(crate) struct BackendSlot {
    /// Private, so that [`Self::get`] closes `lane` before each call.
    backend: Option<Box<dyn GsBackend>>,
    /// Lent by `backend` while triangles are drawn alike.
    pub(crate) lane: Option<Box<TriangleLane>>,
    pub(crate) dirty_pages: [u64; 8],
    pub(crate) dirty_blocks: [u32; 512],
    pub(crate) transfer_marked: bool,
    pub(crate) draw_state_gen: u64,
    pub(crate) clut_dirty_pages: [u64; 8],
    pub(crate) last_clut_reload: Option<(u32, u8, u8, bool, u64)>,
    /// [`GsDrawPrim::vertex_ids`] of the vertex queue.
    pub(crate) vertex_ids: [u64; 3],
    pub(crate) next_vertex_id: u64,
}

impl BackendSlot {
    pub(crate) fn new(backend: Option<Box<dyn GsBackend>>) -> Self {
        let mut slot = Self::default();
        slot.backend = backend;
        slot
    }

    pub(crate) fn is_some(&self) -> bool {
        self.backend.is_some()
    }

    /// The renderer, with every triangle so far.
    pub(crate) fn get(&mut self) -> Option<&mut dyn GsBackend> {
        let backend = self.backend.as_deref_mut()?;
        if let Some(lane) = self.lane.take() {
            backend.close_triangles(lane);
        }
        Some(backend)
    }

    pub(crate) fn take(&mut self) -> Option<Box<dyn GsBackend>> {
        self.get()?;
        self.backend.take()
    }

    /// Flushes `dirty_pages` / `dirty_blocks` directly to the attached backend
    /// without copying the 2 KiB `dirty_blocks` array onto the stack, then
    /// clears only the touched page entries (O(dirty_pages)).
    #[inline]
    pub(crate) fn flush_vram(&mut self, vram: &[u8]) {
        let dirty_pages = self.dirty_pages;
        if let Some(backend) = self.backend.as_deref_mut() {
            if let Some(lane) = self.lane.take() {
                backend.close_triangles(lane);
            }
            backend.on_vram_write(vram, dirty_pages, &self.dirty_blocks);
            for (word_idx, &word) in dirty_pages.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    self.dirty_blocks[(word_idx << 6) | bit] = 0;
                }
            }
        }
        self.dirty_pages = [0; 8];
        self.transfer_marked = false;
    }
}

impl Drop for BackendSlot {
    fn drop(&mut self) {
        if let (Some(backend), Some(lane)) = (self.backend.as_deref_mut(), self.lane.take()) {
            backend.close_triangles(lane);
        }
    }
}

impl Default for BackendSlot {
    fn default() -> Self {
        Self {
            backend: None,
            lane: None,
            dirty_pages: [0; 8],
            dirty_blocks: [0; 512],
            transfer_marked: false,
            draw_state_gen: 1,
            clut_dirty_pages: [u64::MAX; 8],
            last_clut_reload: None,
            // Ids from 0 to 2 are for the vertices of a loaded state.
            vertex_ids: [0, 1, 2],
            next_vertex_id: 3,
        }
    }
}

impl Clone for BackendSlot {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for BackendSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.backend.is_some() {
            "BackendSlot(Some(..))"
        } else {
            "BackendSlot(None)"
        })
    }
}

impl PartialEq for BackendSlot {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for BackendSlot {}
