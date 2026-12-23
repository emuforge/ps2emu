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

/// Optional hardware renderer attached to [`crate::Gs`].
pub trait GsBackend: Send + Any {
    /// Updates runtime rendering options (scale, FXAA, anisotropy, filters, deinterlacing).
    fn set_config(&mut self, config: GsRenderConfig);

    /// Returns the currently active rendering options.
    fn config(&self) -> GsRenderConfig;

    /// Notifies the backend that CPU/DMA transfers modified canonical 4 MB VRAM.
    /// `dirty_pages` is a 512-bit mask of 8 KiB GS VRAM pages touched since the
    /// last notification (`[u64::MAX; 8]` means check all pages).
    fn on_vram_write(&mut self, vram: &[u8], dirty_pages: [u64; 8]);

    /// Fast path for consecutive 3-vertex triangles whose draw state and CLUT
    /// generation match the backend's cached draw run, avoiding full
    /// [`GsDrawPrim`] construction. `vertex_ids` are [`GsDrawPrim::vertex_ids`].
    /// Returns `true` if handled.
    fn on_draw_tri_fast(
        &mut self,
        _state_gen: u64,
        _clut_gen: u64,
        _vertices: &[Vertex; 3],
        _vertex_ids: &[u64; 3],
    ) -> bool {
        false
    }

    /// Submits one completed primitive to the hardware renderer.
    ///
    /// Returns `true` when the backend accepted the draw and the 1x CPU software
    /// rasterizer should be skipped.
    fn on_draw(&mut self, prim: &GsDrawPrim, vram: &[u8], clut: &ClutCache) -> bool;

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
    pub(crate) backend: Option<Box<dyn GsBackend>>,
    pub(crate) dirty_pages: [u64; 8],
    pub(crate) transfer_marked: bool,
    pub(crate) draw_state_gen: u64,
    pub(crate) clut_dirty_pages: [u64; 8],
    pub(crate) last_clut_reload: Option<(u32, u8, u8, bool, u64)>,
    /// [`GsDrawPrim::vertex_ids`] of the vertex queue.
    pub(crate) vertex_ids: [u64; 3],
    pub(crate) next_vertex_id: u64,
}

impl Default for BackendSlot {
    fn default() -> Self {
        Self {
            backend: None,
            dirty_pages: [0; 8],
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
