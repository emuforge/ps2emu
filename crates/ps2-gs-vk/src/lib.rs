//! Vulkan 1.1 hardware PlayStation 2 Graphics Synthesizer backend implementing
//! [`ps2_gs::GsBackend`].
//!
//! Features:
//! - Hardware graphics rasterizer at configurable `1x..=8x` internal resolution
//!   over `R8G8B8A8_UNORM` color render targets and `D32_SFLOAT` reversed-Z depth
//!   buffers, with dynamic scissor and hardware alpha blending.
//! - Direct fragment-shader sampling from canonical swizzled 4 MiB VRAM across
//!   all PS2 pixel storage modes (`PSMCT32/24/16/16S`, `PSMT8/4/8H/4HL/4HH`) with
//!   CLUT cache, `CLAMP`, `TEXA`, `TFX` color functions, fog, and alpha test.
//! - Hardware `dFdx`/`dFdy` anisotropic texture filtering (`1x..=16x`) and
//!   selectable texture filtering (`Native`, `Bilinear`, `Nearest`).
//! - Automatic bidirectional VRAM/RT sync for Render-to-Texture (RTT) and
//!   `TRXDIR = 1` Local->Host readbacks.
//! - GPU compute deinterlacing (`Bob`, `Blend`, `Weave`) and optional FXAA
//!   anti-aliasing post-process.
#![deny(unsafe_code)]

mod shaders;
#[cfg(unix)]
mod share;
mod vulkan;
mod worker;

use core::any::Any;
use core::hash::{BuildHasherDefault, Hasher};
use std::collections::HashMap;
#[cfg(unix)]
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::{JoinHandle, ThreadId};

/// Fast non-cryptographic Fx-style hasher for internal GPU metadata, render-target,
/// framebuffer, pipeline, and texture-cache hash maps (avoids per-lookup SipHash).
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517C_C1B7_2722_0A95;

    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let (head, tail) = bytes.split_at(8);
            self.mix(u64::from_ne_bytes(head.try_into().unwrap()));
            bytes = tail;
        }
        if bytes.len() >= 4 {
            let (head, tail) = bytes.split_at(4);
            self.mix(u64::from(u32::from_ne_bytes(head.try_into().unwrap())));
            bytes = tail;
        }
        for &b in bytes {
            self.mix(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[cfg(any(target_os = "android", target_os = "macos"))]
use forge_gpu_picture::Frame;
use ps2_gs::backend::{
    GsBackend, GsDrawPrim, GsRenderConfig, GsTextureFilter, HwVertex, TriangleLane, VertexFormat,
};
use ps2_gs::crtc::DisplayCircuit;
use ps2_gs::regs::{PrimType, TestConfig, Tex0Config, Vertex};
use ps2_gs::texture::{ClampConfig, ClutCache};
use ps2_gs::vram::{Psm, VRAM_LEN, rect_page_mask};

#[cfg(unix)]
pub use crate::share::{DmabufFrame, SharedBufferExport, SharedFrame, SharedPresent};
use crate::vulkan::PipelineKey;
pub use crate::vulkan::{DeviceInfo, DeviceKind, DynamicStateLevel, enumerate_devices};
use crate::worker::{FrameBatch, GsCmd, ReadbackReply, SpawnedWorker, spawn_worker};

/// Default render target height in 1x GS pixels (covers NTSC 448 and PAL 512).
pub(crate) const RT_HEIGHT_1X: u32 = 512;
/// Maximum dynamic render target height in 1x GS pixels (matches 11-bit GS `SCISSOR`
/// and supports tall format-reinterpreted `PSMCT16` passes such as `512x896`).
pub(crate) const MAX_RT_HEIGHT_1X: u32 = 2048;

#[inline]
pub(crate) fn required_rt_height_1x(bottom_1x: u32) -> u32 {
    if bottom_1x <= RT_HEIGHT_1X {
        RT_HEIGHT_1X
    } else {
        bottom_1x.next_power_of_two().min(MAX_RT_HEIGHT_1X)
    }
}
/// Initial vertex buffer capacity (65,536 vertices = 2 MiB).
pub(crate) const INITIAL_VTX_CAP: usize = 65_536;
/// Initial index buffer capacity (65,536 triangles = 768 KiB).
pub(crate) const INITIAL_IDX_CAP: usize = 3 * 65_536;
/// Initial draw metadata buffer capacity (16,384 primitives = 512 KiB).
pub(crate) const INITIAL_META_CAP: usize = 16_384;
/// Initial CLUT snapshot pool capacity (512 slots x 512 words = 1 MiB).
pub(crate) const INITIAL_CLUT_SLOTS: usize = 512;
pub(crate) use ps2_gs::backend::HW_VERTEX_WORDS as VTX_WORDS;
/// Bytes of one [`HwVertex`].
pub(crate) const VTX_BYTES: usize = VTX_WORDS * 4;
// Bits of a vertex's last word, which `raster.vert` reads; the rest is its `DrawMeta`.
/// The texture coordinates are U and V.
const VTX_UV_FIXED: u32 = 1 << 27;
/// X, Y, Z and fog are floats, and so is RGBA, which is in the next [`HwVertex`].
const VTX_WIDE: u32 = 1 << 28;
/// Z has 24 bits, or 16.
const VTX_Z24: u32 = 1 << 29;
const VTX_Z16: u32 = 2 << 29;
/// Stride of one packed `DrawMeta` in bytes (8 x `u32`).
pub(crate) const META_BYTES: usize = 32;
/// Stride of one packed `DrawMeta` in `u32` words (`32 / 4 = 8`).
pub(crate) const META_WORDS: usize = META_BYTES / 4;
/// Words per CLUT snapshot slot (512 RGBA8888 entries).
pub(crate) const CLUT_SLOT_WORDS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RtKey {
    pub(crate) fbp_pages: u32,
    pub(crate) fbw_blocks: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ZbKey {
    pub(crate) zbp_pages: u32,
    pub(crate) fbw_blocks: u32,
}

/// Lightweight EE-thread metadata mirror of GPU color render targets so `on_draw`
/// and `on_vram_write` track RT hazards and direct RT sampling without touching Vulkan.
#[derive(Clone, Copy)]
struct RtMeta {
    height_1x: u32,
    used_height_1x: u32,
    psm: Psm,
    dirty_in_vram: bool,
    /// Inclusive 1x pixel bounding box `[min_x, min_y, max_x, max_y]` of draws
    /// into this RT since its last `SyncRtToVram` (`None` when clean).
    dirty_rect_1x: Option<[i32; 4]>,
    has_gpu_draws: bool,
    needs_vram_upload: bool,
    /// Cumulative 512-bit mask of pages inside this RT overwritten in VRAM
    /// since the last GPU draw targeting it (so chunked uploads/blits clear
    /// `has_gpu_draws` once at least half of the RT has been replaced).
    overwritten_pages: [u64; 8],
    /// Lines from the top that were drawn to. A scissor rectangle can reach far
    /// below that, into memory that belongs to something else.
    drawn_height_1x: u32,
    /// When this target was last switched to, so that overlapping targets are
    /// written to VRAM in the order they were drawn.
    seq: u64,
}

/// EE-thread mirror of a GPU depth buffer.
#[derive(Clone, Copy)]
struct ZbMeta {
    psm: Psm,
    height_1x: u32,
    drawn_height_1x: u32,
    /// Holds Z that VRAM does not have.
    dirty_in_vram: bool,
    seq: u64,
}

/// The targets of the current draws, until [`VulkanGsBackend::note_drawn_lines`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct OpenTargets {
    rt_key: RtKey,
    /// The Z-buffer, if it is written.
    zb_key: Option<ZbKey>,
    scissor_y1: i32,
}

/// One GPU target to write to 1x VRAM.
#[derive(Clone, Copy)]
pub(crate) enum SyncTarget {
    Color { key: RtKey, height_1x: u32, psm: Psm },
    Depth { key: ZbKey, height_1x: u32, psm: Psm },
}

/// Cache key uniquely identifying one decoded PS2 texture image in the GS
/// hardware `VkImage` texture cache (sampler wrap/filter mode is selected
/// separately so one decoded image serves all sampler states).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TexCacheKey {
    pub(crate) tbp0: u16,
    pub(crate) tbw: u8,
    pub(crate) tpsm: u8,
    pub(crate) u_off: u16,
    pub(crate) v_off: u16,
    pub(crate) tw: u16,
    pub(crate) th: u16,
    pub(crate) texa_bits: u32,
    pub(crate) csa_off: u16,
    pub(crate) is_16bit_clut: bool,
    pub(crate) clut_hash: u64,
}

/// Hardware texture cache reference attached to a `DrawRun`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TexCacheRef {
    pub(crate) key: TexCacheKey,
    /// Sampler index `0..8`: bit 0 = `wms == CLAMP`, bit 1 = `wmt == CLAMP`, bit 2 = `bilinear`.
    pub(crate) sampler_idx: u8,
    /// Batch CLUT snapshot slot (`cluts[]`) used if decoding on a cache miss.
    pub(crate) clut_slot: u32,
}

/// Cached result of the most recent textured draw's RT-alias and hot-VRAM lookup.
type LastTex0State = (u64, RtKey, [u32; 4], Option<RtKey>, bool);
/// Cached RT metadata snapshot for O(1) `on_draw` hits without `rt_meta` map lookups.
type LastRtMark = (RtKey, Psm, i32, u32, Option<[i32; 4]>);

/// Cached decoded draw state for consecutive `on_draw` calls sharing an
/// unchanged `state_gen`, `clut_gen`, and primitive class (e.g. rain lines,
/// particle sprites, and back-to-back short triangle strips).
#[derive(Clone, Copy)]
struct LastDrawFast {
    state_gen: u64,
    clut_gen: u64,
    prim_type: PrimType,
    is_sprite_uv: bool,
    target_rt_h: u32,
    sy1: i32,
    sx0: i32,
    sy0: i32,
    sx1: i32,
    zpsm: Psm,
    meta_idx: u32,
    format: VertexFormat,
    gouraud: bool,
    use_uv: bool,
    alphas: (u8, u8),
}

#[derive(Clone, Copy)]
pub(crate) struct DrawRun {
    pub(crate) rt_key: RtKey,
    pub(crate) zb_key: ZbKey,
    pub(crate) rt_height_1x: u32,
    pub(crate) zb_height_1x: u32,
    /// Optional upscaled GPU RT sampled directly via `rt_tex` (binding 3) instead
    /// of downsampling to 1x `vram_buf`.
    pub(crate) sampled_rt: Option<RtKey>,
    /// Optional hardware `VkImage` cached texture bound to `set = 1, binding = 0`.
    pub(crate) tex_cache: Option<TexCacheRef>,
    pub(crate) fb_psm: Psm,
    pub(crate) key: PipelineKey,
    /// Optional second-pass pipeline for `ATE` with `AFAIL = 1/2/3`, replaying
    /// the exact same `[first_index..first_index + index_count]` slice with
    /// `pc.invert_ate = 1` so 2-pass triangle strips coalesce into one run.
    pub(crate) pass2_key: Option<PipelineKey>,
    /// The second pass draws the pixels that failed the first one's alpha test.
    pub(crate) pass2_inverts_ate: bool,
    pub(crate) scissor_1x: [i32; 4],
    pub(crate) blend_fix: f32,
    pub(crate) first_index: u32,
    pub(crate) index_count: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FrameCmd {
    VramCopy { src_off: u64, dst_off: u64, size: u64 },
    VramLocalCopy { src_off: u64, dst_off: u64, size: u64 },
    DrawRuns { run_start: usize, run_end: usize },
    SyncRtToVram { rt_key: RtKey, height_1x: u32, psm: Psm },
    UploadVramToRt { rt_key: RtKey, psm: Psm, height_1x: u32 },
    SyncDepthToVram { zb_key: ZbKey, height_1x: u32, psm: Psm },
    SyncVramToDepth { zb_key: ZbKey, zpsm: Psm, width_1x: u32, height_1x: u32 },
    InvalidateRt { rt_key: RtKey, clear_has_gpu_draws: bool },
}

/// Hardware Vulkan 1.1 Graphics Synthesizer backend with a dedicated async
/// Vulkan GS worker thread (MTGS).
pub struct VulkanGsBackend {
    cmd_tx: mpsc::SyncSender<GsCmd>,
    recycle_rx: mpsc::Receiver<FrameBatch>,
    recycled_batches: Arc<AtomicUsize>,
    worker_handle: Option<JoinHandle<()>>,
    worker_thread_id: ThreadId,
    worker_tid: Option<i32>,

    config: GsRenderConfig,
    active_scale: u32,
    device_name: String,
    device_kind: DeviceKind,
    dynamic_state: DynamicStateLevel,
    device_uuid: [u8; 16],
    driver_uuid: [u8; 16],
    supports_sharing: bool,
    supports_dmabuf: bool,
    shows_pictures: bool,
    compiled_gfx_count: Arc<AtomicUsize>,

    // Pending async frame replies from the dedicated GS worker thread.
    pending_pipelined: Option<mpsc::Receiver<ReadbackReply>>,
    spare_rgba_buf: Vec<u8>,
    #[cfg(unix)]
    pending_shared: Option<mpsc::Receiver<Result<Option<SharedPresent>, String>>>,
    #[cfg(unix)]
    pending_released_ids: Vec<u32>,
    #[cfg(unix)]
    pending_dmabuf: VecDeque<mpsc::Receiver<Result<Option<DmabufFrame>, String>>>,
    #[cfg(unix)]
    pending_dmabuf_released_ids: Vec<u32>,
    #[cfg(unix)]
    dmabuf_pipeline_depth: usize,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pending_picture: Option<mpsc::Receiver<Result<Option<Frame>, String>>>,

    // EE-thread RT metadata mirror and CPU-side draw/VRAM batch staging.
    rt_meta: FastMap<RtKey, RtMeta>,
    zb_meta: FastMap<ZbKey, ZbMeta>,
    open_targets: Option<OpenTargets>,
    /// The largest vertex Y (12.4) drawn to `open_targets`.
    open_max_sy: i32,
    /// Counts target switches ([`RtMeta::seq`]).
    target_seq: u64,
    batch: FrameBatch,
    /// Per-slot `(full_512_hash, lo_256_hash)` for CLUT snapshots in `batch.clut_staging`.
    clut_hashes: Vec<(u64, u64)>,
    last_clut_gen: u64,
    last_clut_slot: u32,
    last_clut_slice_hash: Option<(u32, u16, bool, bool, u64)>,
    last_tex0_state: Option<LastTex0State>,
    last_rt_mark: Option<LastRtMark>,
    last_zb_mark: Option<(ZbKey, Psm, bool, u32, u32)>,
    last_meta: Option<([u32; 8], u32)>,
    last_draw_fast: Option<LastDrawFast>,
    /// For more triangles like the last one, without its lists ([`GsBackend::open_triangles`]).
    next_lane: Option<Box<TriangleLane>>,
    /// Recycled `Box<TriangleLane>` returned by `close_triangles` to avoid heap allocs per draw.
    spare_lane: Option<Box<TriangleLane>>,
    /// Render targets with queued draws not yet synced back to `vram_buf`: `(psm, max_height_1x)`.
    pending_dirty_rts: FastMap<RtKey, (Psm, u32)>,
    /// 512-bit summary mask of VRAM pages covered by any dirty RT in
    /// `pending_dirty_rts` or `rt_meta` (for O(1) `find_overlapping_dirty_rt` rejection).
    dirty_rt_pages: [u64; 8],
    cmd_run_cursor: usize,
    /// Whether a full 4 MiB VRAM upload from canonical `Gs::vram` is pending
    /// (after power-on or savestate load).
    initial_vram_upload_pending: bool,
    /// 512-bit mask of VRAM pages referenced by queued draws in `self.batch.runs`.
    sampled_vram_pages: [u64; 8],
    /// 512-bit mask of VRAM pages targeted as color RTs by queued draws in `self.batch.runs`.
    queued_rt_pages: [u64; 8],
    /// 512-bit mask of VRAM pages overwritten in GPU `vram_buf` by RT->VRAM syncs
    /// (so CPU `Gs::vram` may lag GPU `vram_buf` for these pages until read back).
    gpu_overwritten_vram_pages: [u64; 8],
    /// Monotonic display frame counter used by the texture-cache streaming filter.
    tex_frame_index: u64,
    /// Last display frame on which each VRAM page was written (`0` = never written).
    page_last_write_frame: [u64; 512],
    /// Display frame until which a frequently rewritten (streaming) VRAM page bypasses
    /// `TextureCache` decoding and samples directly from GPU VRAM.
    page_hot_until_frame: [u64; 512],
    /// 512-bit mask of VRAM pages currently marked as streaming/hot.
    hot_vram_pages: [u64; 8],
    /// Total GPU flushes executed (useful for diagnostics/benchmarks).
    pub flush_count: u64,
    /// Total hardware vertices rasterized.
    pub total_vertices: u64,
    /// Total CPU VRAM bytes staged for GPU upload (useful for diagnostics).
    pub total_vram_upload_bytes: u64,
}

impl VulkanGsBackend {
    /// Initializes a headless Vulkan 1.1 GS backend with `config` on a dedicated
    /// async GS worker thread.
    ///
    /// # Errors
    /// Returns an error if no Vulkan 1.1+ graphics+compute device is available
    /// or resource creation fails.
    pub fn new(config: GsRenderConfig) -> Result<Self, String> {
        Self::new_on_device(None, config)
    }

    /// Initializes a headless Vulkan 1.1 GS backend on an optional specific device index.
    ///
    /// # Errors
    /// Returns an error if Vulkan initialization or pipeline creation fails.
    pub fn new_on_device(
        preferred_device: Option<usize>,
        config: GsRenderConfig,
    ) -> Result<Self, String> {
        Self::with_dynamic_state(preferred_device, DynamicStateLevel::FullDynamic, config)
    }

    /// [`Self::new_on_device`] as on a driver that has no more dynamic state than
    /// `most_dynamic`, to test what such drivers get.
    ///
    /// # Errors
    /// Returns an error if Vulkan initialization or pipeline creation fails.
    pub fn with_dynamic_state(
        preferred_device: Option<usize>,
        most_dynamic: DynamicStateLevel,
        mut config: GsRenderConfig,
    ) -> Result<Self, String> {
        config.render_scale = config.render_scale.clamp(1, 8);
        config.anisotropy = config.anisotropy.clamp(1, 16);

        let compiled_gfx_count = Arc::new(AtomicUsize::new(0));
        let SpawnedWorker { cmd_tx, recycle_rx, recycled_batches, handle: worker_handle, info } =
            spawn_worker(preferred_device, most_dynamic, config, Arc::clone(&compiled_gfx_count))?;

        Ok(Self {
            cmd_tx,
            recycle_rx,
            recycled_batches,
            worker_handle: Some(worker_handle),
            worker_thread_id: info.thread_id,
            worker_tid: info.worker_tid,
            config,
            active_scale: config.render_scale,
            device_name: info.device_name,
            device_kind: info.device_kind,
            dynamic_state: info.dynamic_state,
            device_uuid: info.device_uuid,
            driver_uuid: info.driver_uuid,
            supports_sharing: info.supports_sharing,
            supports_dmabuf: info.supports_dmabuf,
            shows_pictures: info.shows_pictures,
            compiled_gfx_count,
            pending_pipelined: None,
            spare_rgba_buf: Vec::new(),
            #[cfg(unix)]
            pending_shared: None,
            #[cfg(unix)]
            pending_released_ids: Vec::with_capacity(8),
            #[cfg(unix)]
            pending_dmabuf: VecDeque::with_capacity(4),
            #[cfg(unix)]
            pending_dmabuf_released_ids: Vec::with_capacity(8),
            #[cfg(unix)]
            dmabuf_pipeline_depth: 1,
            #[cfg(any(target_os = "android", target_os = "macos"))]
            pending_picture: None,
            rt_meta: FastMap::default(),
            zb_meta: FastMap::default(),
            open_targets: None,
            open_max_sy: i32::MIN,
            target_seq: 0,
            batch: FrameBatch::new(),
            clut_hashes: Vec::with_capacity(32),
            last_clut_gen: 0,
            last_clut_slot: 0,
            last_clut_slice_hash: None,
            last_tex0_state: None,
            last_rt_mark: None,
            last_zb_mark: None,
            last_meta: None,
            last_draw_fast: None,
            next_lane: None,
            spare_lane: None,
            pending_dirty_rts: FastMap::default(),
            dirty_rt_pages: [0; 8],
            cmd_run_cursor: 0,
            initial_vram_upload_pending: true,
            sampled_vram_pages: [0; 8],
            queued_rt_pages: [0; 8],
            gpu_overwritten_vram_pages: [0; 8],
            tex_frame_index: 1,
            page_last_write_frame: [0; 512],
            page_hot_until_frame: [0; 512],
            hot_vram_pages: [0; 8],
            flush_count: 0,
            total_vertices: 0,
            total_vram_upload_bytes: 0,
        })
    }

    /// Returns the active Vulkan adapter name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Returns the active Vulkan adapter kind.
    #[must_use]
    pub fn device_kind(&self) -> DeviceKind {
        self.device_kind
    }

    /// Returns the active extended dynamic state capability level.
    #[must_use]
    pub fn dynamic_state_level(&self) -> DynamicStateLevel {
        self.dynamic_state
    }

    /// Returns the number of compiled graphics pipelines cached in this session.
    #[must_use]
    pub fn compiled_gfx_pipelines(&self) -> usize {
        self.compiled_gfx_count.load(Ordering::Relaxed)
    }

    /// Returns the OS thread ID of the dedicated Vulkan GS worker thread.
    #[must_use]
    pub fn worker_thread_id(&self) -> ThreadId {
        self.worker_thread_id
    }

    /// Returns the Linux/Android kernel thread ID (`gettid`) of the dedicated
    /// Vulkan GS worker thread when running on Android (for ADPF session registration).
    #[must_use]
    pub fn worker_tid(&self) -> Option<i32> {
        self.worker_tid
    }

    /// Whether the system can show this GPU's pictures from where they are (Android and macOS).
    #[must_use]
    pub fn shows_pictures(&self) -> bool {
        self.shows_pictures
    }

    /// Returns the Vulkan physical device UUID (`VkPhysicalDeviceIDProperties`).
    #[must_use]
    pub fn device_uuid(&self) -> [u8; 16] {
        self.device_uuid
    }

    /// Returns the Vulkan driver UUID (`VkPhysicalDeviceIDProperties`).
    #[must_use]
    pub fn driver_uuid(&self) -> [u8; 16] {
        self.driver_uuid
    }

    /// Returns `true` when opaque-FD external memory and semaphore sharing is
    /// supported on this Vulkan device.
    #[must_use]
    pub fn supports_sharing(&self) -> bool {
        self.supports_sharing
    }

    /// Returns `true` when Linux DRM PRIME DMA-BUF export is supported on this
    /// Vulkan device for zero-copy streaming hosts (`emuserver`).
    #[must_use]
    pub fn supports_dmabuf(&self) -> bool {
        self.supports_dmabuf
    }

    /// Marks shared buffer `id` as released by OpenGL so it may be reused.
    #[cfg(unix)]
    pub fn mark_shared_released(&mut self, id: u32) {
        self.pending_released_ids.push(id);
    }

    /// Marks DMA-BUF ring slot `id` as released by the streaming host so it may be reused.
    #[cfg(unix)]
    pub fn mark_dmabuf_released(&mut self, id: u32) {
        self.pending_dmabuf_released_ids.push(id);
    }

    /// Configures the maximum number of in-flight frames (`1..=2`) overlapped
    /// across the EE/GS DMA-BUF pipeline. Depth `1` is strictly 1-frame late;
    /// depth `2` adapts between 1 and 2 frames so uneven heavy/light 30 Hz frames
    /// do not stall the CPU thread on the prior GPU frame.
    #[cfg(unix)]
    pub fn set_dmabuf_pipeline_depth(&mut self, depth: usize) {
        self.dmabuf_pipeline_depth = depth.clamp(1, 2);
    }

    /// Frees the pictures of [`Self::render_display_picture`].
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub fn disable_pictures(&mut self) {
        let _ = self.drain_pending_async();
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GsCmd::DisablePictures { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Tears down the external-memory shared buffer ring and waits for GPU idle.
    #[cfg(unix)]
    pub fn disable_sharing(&mut self) {
        let _ = self.drain_pending_async();
        self.pending_released_ids.clear();
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GsCmd::DisableSharing { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Tears down the Linux DMA-BUF ring and waits for GPU idle.
    #[cfg(unix)]
    pub fn disable_dmabuf(&mut self) {
        let _ = self.drain_pending_async();
        self.pending_dmabuf_released_ids.clear();
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GsCmd::DisableDmabuf { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Drains a pipelined picture and leaves a shared one, which the host still has to show.
    fn drain_pipelined(&mut self) {
        if let Some(rx) = self.pending_pipelined.take()
            && let Ok(Some((_, _, buf))) = rx.recv()
        {
            self.spare_rgba_buf = buf;
        }
    }

    /// Drains any in-flight async pipelined, shared, or DMA-BUF display reply from the GS worker.
    /// Returns `true` when an unpresented Unix shared frame was discarded so callers
    /// can reset the shared ring's binary semaphores cleanly.
    fn drain_pending_async(&mut self) -> bool {
        self.drain_pipelined();
        #[cfg(unix)]
        {
            #[cfg(any(target_os = "android", target_os = "macos"))]
            if let Some(rx) = self.pending_picture.take() {
                let _ = rx.recv();
            }
            while let Some(rx) = self.pending_dmabuf.pop_front() {
                if let Ok(Ok(Some(frame))) = rx.recv() {
                    self.pending_dmabuf_released_ids.push(frame.id);
                }
            }
            if let Some(rx) = self.pending_shared.take()
                && let Ok(Ok(Some(_))) = rx.recv()
            {
                return true;
            }
        }
        false
    }

    fn alloc_clut_slot(&mut self, clut: &ClutCache) -> u32 {
        let clut_gen = clut.generation.0;
        if clut_gen != 0
            && clut_gen == self.last_clut_gen
            && (self.last_clut_slot as usize) < self.clut_hashes.len()
        {
            return self.last_clut_slot;
        }
        const PRIME: u64 = 0x0000_0100_0000_01B3;
        let h_lo = vulkan::hash_u32_words(&clut.entries);
        let h_hi = vulkan::hash_u32_words(&clut.entries_hi);
        let h = (h_lo ^ h_hi.rotate_left(23)).wrapping_mul(PRIME);
        for (idx, &(existing, _)) in self.clut_hashes.iter().enumerate() {
            if existing == h {
                let base = idx * CLUT_SLOT_WORDS;
                if self.batch.clut_staging[base..base + 256] == clut.entries
                    && self.batch.clut_staging[base + 256..base + 512] == clut.entries_hi
                {
                    self.last_clut_gen = clut_gen;
                    self.last_clut_slot = idx as u32;
                    return idx as u32;
                }
            }
        }
        let slot = self.clut_hashes.len() as u32;
        self.clut_hashes.push((h, h_lo));
        self.batch.clut_staging.extend_from_slice(&clut.entries);
        self.batch.clut_staging.extend_from_slice(&clut.entries_hi);
        self.last_clut_gen = clut_gen;
        self.last_clut_slot = slot;
        slot
    }

    /// Hashes only the active CLUT entries (16 for 4-bit or 256 for 8-bit) read
    /// by an indexed texture so changes to unrelated palette slots do not miss
    /// the hardware texture cache.
    fn hash_clut_slice(
        &mut self,
        clut_slot: u32,
        csa_off: u16,
        is_16bit_clut: bool,
        is_4bit: bool,
    ) -> u64 {
        if !is_4bit && csa_off == 0 {
            return self.clut_hashes[clut_slot as usize].1;
        }
        if let Some((ps, po, p16, p4, ph)) = self.last_clut_slice_hash
            && ps == clut_slot
            && po == csa_off
            && p16 == is_16bit_clut
            && p4 == is_4bit
        {
            return ph;
        }
        const PRIME: u64 = 0x0000_0100_0000_01B3;
        let base = clut_slot as usize * CLUT_SLOT_WORDS;
        let limit = if is_16bit_clut { 512usize } else { 256usize };
        let count = if is_4bit { 16usize } else { 256usize };
        let start = (csa_off as usize) & (limit - 1);
        let first_end = (start + count).min(limit);
        let wrap_len = (start + count).saturating_sub(limit);
        let table = &self.batch.clut_staging[base..base + limit];
        let h_first = vulkan::hash_u32_words(&table[start..first_end]);
        let h = if wrap_len == 0 {
            h_first
        } else {
            let h_wrap = vulkan::hash_u32_words(&table[..wrap_len]);
            (h_first ^ h_wrap.rotate_left(23)).wrapping_mul(PRIME)
        };
        self.last_clut_slice_hash = Some((clut_slot, csa_off, is_16bit_clut, is_4bit, h));
        h
    }

    /// Returns the page count occupied by a color RT using its active `used_height_1x`.
    pub(crate) fn rt_page_span(fbw_blocks: u32, psm: Psm, height_1x: u32) -> u32 {
        let pages_w = fbw_blocks.max(1);
        let h = height_1x.clamp(32, MAX_RT_HEIGHT_1X);
        let pages_h = match psm {
            Psm::Ct16 | Psm::Ct16S => h.div_ceil(64),
            _ => h.div_ceil(32),
        };
        pages_w * pages_h
    }

    /// Rebuilds the 512-bit `dirty_rt_pages` mask from `pending_dirty_rts` and
    /// `rt_meta` (called only when an RT is synced or invalidated, ~1-3x/frame).
    fn rebuild_dirty_rt_pages(&mut self) {
        let mut mask = [0u64; 8];
        for (&rk, &(psm, used_h)) in &self.pending_dirty_rts {
            let eff_h = if used_h > 0 { used_h } else { RT_HEIGHT_1X };
            let span = Self::rt_page_span(rk.fbw_blocks, psm, eff_h) as usize;
            let start = rk.fbp_pages as usize;
            let end = (start + span).min(512);
            for p in start..end {
                mask[p >> 6] |= 1u64 << (p & 63);
            }
        }
        for (&rk, rt) in &self.rt_meta {
            if !rt.dirty_in_vram {
                continue;
            }
            let eff_h = if rt.drawn_height_1x > 0 {
                rt.drawn_height_1x
            } else if rt.used_height_1x > 0 {
                rt.used_height_1x
            } else {
                rt.height_1x
            };
            let span = Self::rt_page_span(rk.fbw_blocks, rt.psm, eff_h) as usize;
            let start = rk.fbp_pages as usize;
            let end = (start + span).min(512);
            for p in start..end {
                mask[p >> 6] |= 1u64 << (p & 63);
            }
        }
        self.dirty_rt_pages = mask;
    }

    /// Returns a dirty GPU color RT directly aliased to `zb_key` (same base page,
    /// same block stride, and matching 16-bit or 32-bit element width), used for
    /// hardware color-rendered depth/stencil effects such as `Ct16S -> Z16S`.
    #[inline]
    fn find_color_aliased_depth_rt(&self, zb_key: ZbKey, zpsm: Psm) -> Option<(RtKey, Psm, u32)> {
        let p = zb_key.zbp_pages as usize;
        if p >= 512 || (self.dirty_rt_pages[p >> 6] & (1u64 << (p & 63))) == 0 {
            return None;
        }
        let rk = RtKey { fbp_pages: zb_key.zbp_pages, fbw_blocks: zb_key.fbw_blocks };
        let z_is_16 = matches!(zpsm, Psm::Z16 | Psm::Z16S);
        let psm_matches = |c_psm: Psm| matches!(c_psm, Psm::Ct16 | Psm::Ct16S) == z_is_16;
        if let Some(&(psm, used_h)) = self.pending_dirty_rts.get(&rk)
            && psm_matches(psm)
        {
            let eff_h = if used_h > 0 { used_h } else { RT_HEIGHT_1X };
            return Some((rk, psm, eff_h));
        }
        if let Some(rt) = self.rt_meta.get(&rk)
            && rt.dirty_in_vram
            && psm_matches(rt.psm)
        {
            let eff_h = if rt.used_height_1x > 0 { rt.used_height_1x } else { rt.height_1x };
            return Some((rk, rt.psm, eff_h));
        }
        None
    }

    /// Returns a compatible active GPU color RT that `tex0` can sample directly
    /// at full `render_scale`x resolution instead of downsampling to 1x VRAM.
    #[inline]
    fn find_direct_sample_rt(&self, tex0: Tex0Config, dst_rt: RtKey) -> Option<RtKey> {
        if (tex0.tbp0 & 31) != 0
            || !matches!(tex0.psm, Psm::Ct32 | Psm::Ct24 | Psm::Ct16 | Psm::Ct16S)
        {
            return None;
        }
        let src_rk = RtKey { fbp_pages: tex0.tbp0 / 32, fbw_blocks: tex0.tbw.max(1) };
        if src_rk == dst_rt {
            return None;
        }
        if let Some(&(src_psm, _)) = self.pending_dirty_rts.get(&src_rk)
            && rt_sample_psm_compatible(src_psm, tex0.psm)
        {
            return Some(src_rk);
        }
        if let Some(rt) = self.rt_meta.get(&src_rk)
            && rt.has_gpu_draws
            && !rt.needs_vram_upload
            && rt_sample_psm_compatible(rt.psm, tex0.psm)
        {
            return Some(src_rk);
        }
        None
    }

    /// Tracks per-page VRAM write frequency so frequently overwritten streaming
    /// texture regions bypass `TextureCache` decode/allocation churn while
    /// resident textures remain hardware-cached.
    fn note_vram_pages_written(&mut self, pages: &[u64; 8]) {
        const STREAM_WINDOW_FRAMES: u64 = 8;
        const HOT_COOLDOWN_FRAMES: u64 = 30;
        let now = self.tex_frame_index;
        for (word_idx, &word) in pages.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let page = (word_idx << 6) | bit;
                let prev = self.page_last_write_frame[page];
                if prev != 0 && now.saturating_sub(prev) <= STREAM_WINDOW_FRAMES {
                    self.page_hot_until_frame[page] = now.saturating_add(HOT_COOLDOWN_FRAMES);
                    self.hot_vram_pages[word_idx] |= 1u64 << bit;
                }
                self.page_last_write_frame[page] = now;
            }
        }
    }

    /// Advances the per-display-frame counter and expires cooled-down streaming pages.
    fn advance_tex_frame(&mut self) {
        self.tex_frame_index = self.tex_frame_index.saturating_add(1);
        let now = self.tex_frame_index;
        for word_idx in 0..8 {
            let mut w = self.hot_vram_pages[word_idx];
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let page = (word_idx << 6) | bit;
                if self.page_hot_until_frame[page] <= now {
                    self.hot_vram_pages[word_idx] &= !(1u64 << bit);
                }
            }
        }
    }

    /// Marks all VRAM pages covered by `(rt_key, psm, height_1x)` as overwritten
    /// in GPU `vram_buf` so subsequent `on_vram_write` calls re-upload CPU textures
    /// even when the CPU-side bytes match `cpu_vram_shadow`.
    fn mark_gpu_vram_overwritten(&mut self, rt_key: RtKey, psm: Psm, height_1x: u32) {
        let span = Self::rt_page_span(rt_key.fbw_blocks, psm, height_1x) as usize;
        let start = rt_key.fbp_pages as usize;
        let end = (start + span).min(512);
        for p in start..end {
            self.gpu_overwritten_vram_pages[p >> 6] |= 1u64 << (p & 63);
        }
    }

    /// Closes any open range of `self.batch.runs[self.cmd_run_cursor..]` into `self.batch.frame_cmds`.
    fn close_open_draw_runs(&mut self) {
        self.next_lane = None;
        self.last_draw_fast = None;
        if self.cmd_run_cursor < self.batch.runs.len() {
            self.batch.frame_cmds.push(FrameCmd::DrawRuns {
                run_start: self.cmd_run_cursor,
                run_end: self.batch.runs.len(),
            });
            self.cmd_run_cursor = self.batch.runs.len();
            self.sampled_vram_pages = [0; 8];
            self.last_tex0_state = None;
        }
    }

    /// Copies one contiguous dirty 256-byte block run `[start_blk..end_blk)` directly
    /// from canonical `vram` into `self.batch.vram_stage` (lent Vulkan `HostUpload`
    /// memory) and appends a `FrameCmd::VramCopy`.
    fn stage_vram_copy_run(&mut self, vram: &[u8], start_blk: usize, end_blk: usize) {
        let dst_off = start_blk * 256;
        let len = (end_blk - start_blk) * 256;
        let src_off = self.batch.vram_stage.len() * 4;
        let non_temporal = self.batch.vram_stage.is_in_lent();
        let dst = self.batch.vram_stage.grow(len / 4);
        vulkan::copy_bytes_to_staging_words(dst, &vram[dst_off..dst_off + len], non_temporal);
        self.total_vram_upload_bytes += len as u64;
        self.batch.frame_cmds.push(FrameCmd::VramCopy {
            src_off: src_off as u64,
            dst_off: dst_off as u64,
            size: len as u64,
        });
    }

    /// Stages a full 4 MiB initial VRAM upload directly from canonical `vram` if
    /// one is pending (after init or savestate load).
    #[inline]
    fn ensure_initial_vram_uploaded(&mut self, vram: &[u8]) {
        if self.initial_vram_upload_pending && vram.len() >= VRAM_LEN {
            self.initial_vram_upload_pending = false;
            self.stage_vram_copy_run(vram, 0, VRAM_LEN / 256);
        }
    }

    /// Coalesces set 256-byte blocks in `dirty_pages` / `dirty_blocks` and stages
    /// them directly from canonical `vram` into `self.batch.vram_stage` in one pass.
    fn stage_dirty_vram_blocks(
        &mut self,
        vram: &[u8],
        dirty_pages: [u64; 8],
        dirty_blocks: &[u32; 512],
    ) {
        let mut run_start: Option<usize> = None;
        let mut run_end: usize = 0;

        for (word_idx, &word) in dirty_pages.iter().enumerate() {
            let mut w = word;
            if w == 0 {
                if let Some(rs) = run_start.take() {
                    self.stage_vram_copy_run(vram, rs, run_end);
                }
                continue;
            }
            while w != 0 {
                let bit_idx = w.trailing_zeros() as usize;
                w &= w - 1;
                let page = (word_idx << 6) | bit_idx;
                let mut bmask = dirty_blocks[page];
                if bmask == 0 {
                    continue;
                }
                let page_blk_base = page * 32;
                if bmask == u32::MAX {
                    if run_start.is_some() && run_end == page_blk_base {
                        run_end = page_blk_base + 32;
                    } else {
                        if let Some(rs) = run_start.take() {
                            self.stage_vram_copy_run(vram, rs, run_end);
                        }
                        run_start = Some(page_blk_base);
                        run_end = page_blk_base + 32;
                    }
                    continue;
                }
                while bmask != 0 {
                    let b0 = bmask.trailing_zeros() as usize;
                    let shifted = bmask >> b0;
                    let ones = shifted.trailing_ones() as usize;
                    let span_start = page_blk_base + b0;
                    let span_end = span_start + ones;
                    if ones == 32 {
                        bmask = 0;
                    } else {
                        bmask &= !(((1u32 << ones) - 1) << b0);
                    }
                    if run_start.is_some() && run_end == span_start {
                        run_end = span_end;
                    } else {
                        if let Some(rs) = run_start.take() {
                            self.stage_vram_copy_run(vram, rs, run_end);
                        }
                        run_start = Some(span_start);
                        run_end = span_end;
                    }
                }
            }
        }
        if let Some(rs) = run_start {
            self.stage_vram_copy_run(vram, rs, run_end);
        }
    }

    /// Finalizes the current `FrameBatch`, swaps in a recycled empty batch,
    /// and resets per-batch frontend staging caches.
    fn take_batch(&mut self) -> FrameBatch {
        self.note_drawn_lines();
        self.close_open_draw_runs();
        let has_lent_writes = (!self.batch.vram_stage.is_empty()
            && self.batch.vram_stage.is_in_lent())
            || (!self.batch.vtx_staging.is_empty() && self.batch.vtx_staging.is_in_lent())
            || (!self.batch.idx_staging.is_empty() && self.batch.idx_staging.is_in_lent())
            || (!self.batch.meta_staging.is_empty() && self.batch.meta_staging.is_in_lent());
        if has_lent_writes {
            vulkan::fence_staging_writes();
        }
        if !self.batch.frame_cmds.is_empty() {
            self.flush_count += 1;
            self.total_vertices += self.batch.vertex_count;
        }
        self.clut_hashes.clear();
        self.last_clut_gen = 0;
        self.last_clut_slice_hash = None;
        self.last_tex0_state = None;
        self.last_rt_mark = None;
        self.last_zb_mark = None;
        self.last_meta = None;
        self.last_draw_fast = None;
        self.next_lane = None;
        self.pending_dirty_rts.clear();
        self.rebuild_dirty_rt_pages();
        self.cmd_run_cursor = 0;
        self.sampled_vram_pages = [0; 8];
        self.queued_rt_pages = [0; 8];

        let fresh = match self.recycle_rx.try_recv() {
            Ok(batch) => {
                self.recycled_batches.fetch_sub(1, Ordering::AcqRel);
                batch
            }
            Err(_) => FrameBatch::new(),
        };
        std::mem::replace(&mut self.batch, fresh)
    }

    /// Submits the current batch asynchronously to the GS worker thread without blocking.
    fn submit_batch_async(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        let batch = self.take_batch();
        let _ = self.cmd_tx.send(GsCmd::SubmitDraws { batch });
    }

    /// Renders the active display frame into an exported external-memory GPU
    /// buffer (`VK_KHR_external_memory_fd`) on the dedicated GS worker thread
    /// (1-frame-pipelined so EE/VU/SPU2 emulation overlaps Vulkan recording and
    /// submission on separate cores).
    ///
    /// Returns `Ok(None)` on the initial priming frame or when all ring buffers
    /// are still held/queued by the host.
    ///
    /// # Errors
    /// Returns an error if external-memory sharing is unavailable, buffer
    /// export fails, or Vulkan submission fails.
    #[cfg(unix)]
    pub fn render_display_shared(
        &mut self,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
    ) -> Result<Option<SharedPresent>, String> {
        self.advance_tex_frame();
        if let Some(rx) = self.pending_pipelined.take()
            && let Ok(Some((_, _, buf))) = rx.recv()
        {
            self.spare_rgba_buf = buf;
        }
        let batch = self.take_batch();
        let released_ids = std::mem::take(&mut self.pending_released_ids);
        let prev_rx = self.pending_shared.take();

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(GsCmd::RenderDisplayShared {
                batch,
                circuit,
                interlaced_frame,
                odd_field,
                released_ids,
                reply: reply_tx,
            })
            .map_err(|_| "ps2-gs-vk worker thread disconnected".to_string())?;
        self.pending_shared = Some(reply_rx);

        if let Some(rx) = prev_rx {
            rx.recv().map_err(|_| "ps2-gs-vk worker thread disconnected".to_string())?
        } else {
            Ok(None)
        }
    }

    /// Pipelined zero-copy Linux DMA-BUF render directly into a 4-slot exported
    /// ring buffer on the dedicated GS worker thread (1-frame pipelined so EE/VU
    /// emulation, Vulkan rendering, and hardware video encoding overlap).
    ///
    /// Returns `Ok(None)` on the initial priming frame or when all ring buffers
    /// are still held/queued by the host.
    ///
    /// # Errors
    /// Returns an error if DMA-BUF export is unavailable, buffer export fails,
    /// or Vulkan submission fails.
    #[cfg(unix)]
    pub fn render_display_dmabuf(
        &mut self,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
    ) -> Result<Option<DmabufFrame>, String> {
        self.advance_tex_frame();
        if let Some(rx) = self.pending_pipelined.take()
            && let Ok(Some((_, _, buf))) = rx.recv()
        {
            self.spare_rgba_buf = buf;
        }
        let batch = self.take_batch();
        let released_ids = std::mem::take(&mut self.pending_dmabuf_released_ids);

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(GsCmd::RenderDisplayDmabuf {
                batch,
                circuit,
                interlaced_frame,
                odd_field,
                released_ids,
                reply: reply_tx,
            })
            .map_err(|_| "ps2-gs-vk worker thread disconnected".to_string())?;
        self.pending_dmabuf.push_back(reply_rx);

        // Adaptive 1-to-2 frame pipelining when `dmabuf_pipeline_depth == 2`:
        // fast GPU frames return immediately at depth 1 (`try_recv`), while
        // uneven 30 Hz heavy/light frames overlap up to depth 2 so light CPU
        // frames do not stall waiting on the prior heavy GPU frame.
        let depth = self.dmabuf_pipeline_depth.clamp(1, 2);
        if self.pending_dmabuf.len() > depth {
            if let Some(rx) = self.pending_dmabuf.pop_front() {
                return rx
                    .recv()
                    .map_err(|_| "ps2-gs-vk worker thread disconnected".to_string())?;
            }
        } else if depth > 1
            && self.pending_dmabuf.len() >= 2
            && let Some(front) = self.pending_dmabuf.front()
        {
            match front.try_recv() {
                Ok(res) => {
                    let _ = self.pending_dmabuf.pop_front();
                    return res;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    let _ = self.pending_dmabuf.pop_front();
                    return Err("ps2-gs-vk worker thread disconnected".to_string());
                }
            }
        }
        Ok(None)
    }

    /// Renders a picture that the system shows from where it is, and gives the one before, or
    /// `None` when there is none.
    ///
    /// # Errors
    /// The GPU shares no pictures, or failed.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub fn render_display_picture(
        &mut self,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
    ) -> Result<Option<Frame>, String> {
        self.drain_pipelined();
        let batch = self.take_batch();
        let before = self.pending_picture.take();
        let gone = |_| "ps2-gs-vk worker thread disconnected".to_string();
        let (reply, next) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(GsCmd::RenderDisplayPicture {
                batch,
                circuit,
                interlaced_frame,
                odd_field,
                reply,
            })
            .map_err(|_| gone(mpsc::RecvError))?;
        self.pending_picture = Some(next);
        before.map_or(Ok(None), |rx| rx.recv().map_err(gone)?)
    }

    fn render_display_impl(
        &mut self,
        vram: &[u8],
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
        pipelined: bool,
    ) -> Option<(u32, u32)> {
        self.advance_tex_frame();
        self.ensure_initial_vram_uploaded(vram);
        if !pipelined {
            self.drain_pipelined();
            let batch = self.take_batch();
            let out_buf = std::mem::take(out_rgba);
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            self.cmd_tx
                .send(GsCmd::RenderDisplaySync {
                    batch,
                    circuit,
                    interlaced_frame,
                    odd_field,
                    out_buf,
                    reply: reply_tx,
                })
                .ok()?;
            let (w, h, buf) = reply_rx.recv().ok()??;
            *out_rgba = buf;
            return Some((w, h));
        }

        #[cfg(unix)]
        if let Some(rx) = self.pending_shared.take()
            && let Ok(Ok(Some(_))) = rx.recv()
        {
            self.disable_sharing();
        }
        let batch = self.take_batch();
        let prev_rx = self.pending_pipelined.take();
        let out_buf = std::mem::take(&mut self.spare_rgba_buf);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(GsCmd::RenderDisplayPipelined {
                batch,
                circuit,
                interlaced_frame,
                odd_field,
                out_buf,
                reply: reply_tx,
            })
            .ok()?;
        self.pending_pipelined = Some(reply_rx);

        if let Some(rx) = prev_rx {
            let (w, h, buf) = rx.recv().ok()??;
            let old = std::mem::replace(out_rgba, buf);
            self.spare_rgba_buf = old;
            Some((w, h))
        } else {
            out_rgba.clear();
            Some((0, 0))
        }
    }

    /// Adds the lines drawn since the last target switch to the targets' heights.
    fn note_drawn_lines(&mut self) {
        let Some(open) = self.open_targets.take() else {
            return;
        };
        if self.open_max_sy <= 0 {
            self.open_max_sy = i32::MIN;
            return;
        }
        // `open_max_sy` is the exclusive bottom edge in 12.4 fixed point (sprites and
        // top-left triangles exclude their exact bottom coordinate; points/lines add 16).
        let bottom = ((self.open_max_sy.saturating_sub(1)) >> 4).min(open.scissor_y1) + 1;
        self.open_max_sy = i32::MIN;
        let lines = bottom.clamp(0, MAX_RT_HEIGHT_1X as i32) as u32;
        if let Some(rt) = self.rt_meta.get_mut(&open.rt_key) {
            let clamped = lines.min(rt.height_1x);
            rt.drawn_height_1x = rt.drawn_height_1x.max(clamped);
            rt.used_height_1x = rt.used_height_1x.max(clamped);
        }
        if let Some(zb) = open.zb_key.and_then(|key| self.zb_meta.get_mut(&key)) {
            zb.drawn_height_1x = zb.drawn_height_1x.max(lines.min(zb.height_1x));
        }
    }

    /// The dirty GPU targets that share a page with `pages`, oldest drawing first.
    fn dirty_targets(&mut self, pages: &[u64; 8]) -> Vec<SyncTarget> {
        self.note_drawn_lines();
        let hits = |start: u32, span: u32| {
            (start..(start + span).min(512))
                .any(|p| pages[(p >> 6) as usize] & (1u64 << (p & 63)) != 0)
        };
        let mut found: Vec<(u64, SyncTarget)> = Vec::new();
        for (&key, rt) in &self.rt_meta {
            let height_1x = rt.drawn_height_1x;
            let span = page_span(key.fbw_blocks, rt.psm, height_1x);
            if rt.dirty_in_vram && hits(key.fbp_pages, span) {
                found.push((rt.seq, SyncTarget::Color { key, height_1x, psm: rt.psm }));
            }
        }
        for (&key, zb) in &self.zb_meta {
            let height_1x = zb.drawn_height_1x;
            let span = page_span(key.fbw_blocks, zb.psm, height_1x);
            if zb.dirty_in_vram && hits(key.zbp_pages, span) {
                found.push((zb.seq, SyncTarget::Depth { key, height_1x, psm: zb.psm }));
            }
        }
        found.sort_unstable_by_key(|&(seq, _)| seq);
        found.into_iter().map(|(_, target)| target).collect()
    }

    /// Pages unconditionally overwritten (all 32 bits of every VRAM word) when syncing
    /// `target` to 1x VRAM, using floor page rows so partial trailing page rows are excluded.
    /// Returns `None` for 24-bit formats that preserve the upper 8 bits of each word.
    fn full_overwrite_page_range(target: SyncTarget) -> Option<(u32, u32)> {
        let (start, fbw_blocks, psm, height_1x) = match target {
            SyncTarget::Color { key, height_1x, psm } => {
                (key.fbp_pages, key.fbw_blocks, psm, height_1x)
            }
            SyncTarget::Depth { key, height_1x, psm } => {
                (key.zbp_pages, key.fbw_blocks, psm, height_1x)
            }
        };
        if !matches!(psm, Psm::Ct32 | Psm::Ct16 | Psm::Ct16S | Psm::Z32 | Psm::Z16 | Psm::Z16S) {
            return None;
        }
        let (_, page_h) = psm.page_dims();
        let full_rows = height_1x / page_h;
        if full_rows == 0 {
            return None;
        }
        Some((start, fbw_blocks.max(1) * full_rows))
    }

    /// Computes a tight sampled texel rectangle `[x, y, w, h]` within `tex0` when
    /// `REGION_CLAMP` or non-wrapping `PrimType::Sprite` `UV` coordinates strictly
    /// bound the sampled region, preventing unused power-of-2 texel padding from
    /// wrapping modulo 4 MiB onto unrelated render targets.
    fn sampled_tex_rect(
        prim: &GsDrawPrim,
        tex0: Tex0Config,
        clamp: ClampConfig,
        bilinear: bool,
        scale: u32,
    ) -> [u32; 4] {
        let is_uv_sprite =
            prim.attrs.prim_type == PrimType::Sprite && prim.attrs.use_uv && prim.vertex_count >= 2;
        let (sc_x0, sc_y0, sc_x1, sc_y1) = prim.ctx.scissor_rect();
        let scale_f = scale.max(1) as f32;
        let axis = |mode: u8,
                    cmin: u32,
                    cmax: u32,
                    dim: u32,
                    uv0: u16,
                    uv1: u16,
                    s0: i32,
                    s1: i32,
                    sc0: i32,
                    sc1: i32|
         -> (u32, u32) {
            if dim == 0 {
                return (0, 0);
            }
            if is_uv_sprite && mode <= 2 {
                let (r0_16, r1_16, t0_16, t1_16) =
                    if s0 <= s1 { (s0, s1, uv0, uv1) } else { (s1, s0, uv1, uv0) };
                let p0 = ((r0_16 + 15) >> 4).max(sc0);
                let p1 = ((r1_16 + 15) >> 4).min(sc1 + 1);
                let span_16 = r1_16 - r0_16;
                if p1 > p0 && span_16 > 0 {
                    let r0 = r0_16 as f32 * (1.0 / 16.0);
                    let t0 = f32::from(t0_16) * (1.0 / 16.0);
                    let t1 = f32::from(t1_16) * (1.0 / 16.0);
                    let slope = (t1 - t0) / (span_16 as f32 * (1.0 / 16.0));
                    let u_first = t0 + (p0 as f32 - r0) * slope;
                    let u_last = t0 + ((p1 - 1) as f32 - r0) * slope;
                    // At render_scale > 1, sub-pixel centers within each 1x pixel span
                    // up to (0.5 - 0.5 / scale) past the 1x sample center on either side.
                    let scale_pad = (0.5 - 0.5 / scale_f) * slope.abs();
                    let u_lo = u_first.min(u_last) - scale_pad;
                    let u_hi = u_first.max(u_last) + scale_pad;
                    let (ix_lo, ix_hi) = if bilinear {
                        ((u_lo - 0.5 - 1e-4).floor() as i32, (u_hi - 0.5 + 1e-4).floor() as i32 + 1)
                    } else {
                        (
                            (u_lo + (1.0 / 512.0) - 1e-4).floor() as i32,
                            (u_hi + (1.0 / 512.0) + 1e-4).floor() as i32,
                        )
                    };
                    let dim_i = dim as i32;
                    let wraps_repeat = mode == 0 && (ix_lo < 0 || ix_hi >= dim_i);
                    if !wraps_repeat {
                        let (lo_bound, hi_bound) = if mode == 2 && cmin <= cmax && cmax < dim {
                            (cmin as i32, cmax as i32)
                        } else {
                            (0, dim_i - 1)
                        };
                        let x0 = ix_lo.clamp(lo_bound, hi_bound) as u32;
                        let x1 = ix_hi.clamp(lo_bound, hi_bound) as u32;
                        if x1 >= x0 {
                            return (x0, x1 - x0 + 1);
                        }
                    }
                }
            }
            if mode == 2 && cmin <= cmax && cmax < dim {
                return (cmin, cmax - cmin + 1);
            }
            (0, dim)
        };
        let (v0, v1) = if is_uv_sprite {
            (prim.vertices[0], prim.vertices[1])
        } else {
            (Vertex::default(), Vertex::default())
        };
        let (sx, sw) = axis(
            clamp.wms, clamp.minu, clamp.maxu, tex0.width, v0.u, v1.u, v0.sx, v1.sx, sc_x0, sc_x1,
        );
        let (sy, sh) = axis(
            clamp.wmt,
            clamp.minv,
            clamp.maxv,
            tex0.height,
            v0.v,
            v1.v,
            v0.sy,
            v1.sy,
            sc_y0,
            sc_y1,
        );
        [sx, sy, sw, sh]
    }

    /// Queues a write of every dirty target that shares a page with `pages` to
    /// the GPU's VRAM, in the order they were drawn, skipping earlier targets whose
    /// entire VRAM page range is unconditionally overwritten by a later target in
    /// the same sync sequence.
    fn sync_dirty_targets(&mut self, pages: &[u64; 8]) {
        let targets = self.dirty_targets(pages);
        if targets.is_empty() {
            return;
        }
        let mut covered_by_later_color = [0u64; 8];
        let mut covered_by_later_depth = [0u64; 8];
        let mut subsumed = vec![false; targets.len()];
        for i in (0..targets.len()).rev() {
            let (a_mask, cover_mask) = match targets[i] {
                SyncTarget::Color { key, height_1x, psm } => (
                    page_range_mask(
                        key.fbp_pages,
                        Self::rt_page_span(key.fbw_blocks, psm, height_1x),
                    ),
                    &covered_by_later_color,
                ),
                SyncTarget::Depth { key, height_1x, psm } => {
                    let mut combined = [0u64; 8];
                    for w in 0..8 {
                        combined[w] = covered_by_later_color[w] | covered_by_later_depth[w];
                    }
                    let a_mask =
                        page_range_mask(key.zbp_pages, page_span(key.fbw_blocks, psm, height_1x));
                    if (0..8).all(|w| (a_mask[w] & !combined[w]) == 0) {
                        subsumed[i] = true;
                    } else if let Some((b_start, b_span)) =
                        Self::full_overwrite_page_range(targets[i])
                    {
                        let b_mask = page_range_mask(b_start, b_span);
                        for w in 0..8 {
                            covered_by_later_depth[w] |= b_mask[w];
                        }
                    }
                    continue;
                }
            };
            if (0..8).all(|w| (a_mask[w] & !cover_mask[w]) == 0) {
                subsumed[i] = true;
            } else if let Some((b_start, b_span)) = Self::full_overwrite_page_range(targets[i]) {
                let b_mask = page_range_mask(b_start, b_span);
                for w in 0..8 {
                    covered_by_later_color[w] |= b_mask[w];
                }
            }
        }
        self.close_open_draw_runs();
        for (i, target) in targets.into_iter().enumerate() {
            match target {
                SyncTarget::Color { key, height_1x, psm } => {
                    if !subsumed[i] {
                        self.batch.frame_cmds.push(FrameCmd::SyncRtToVram {
                            rt_key: key,
                            height_1x,
                            psm,
                        });
                        self.mark_gpu_vram_overwritten(key, psm, height_1x);
                        let span = Self::rt_page_span(key.fbw_blocks, psm, height_1x);
                        let written = page_range_mask(key.fbp_pages, span);
                        self.note_vram_pages_written(&written);
                    }
                    self.pending_dirty_rts.remove(&key);
                    if let Some(rt) = self.rt_meta.get_mut(&key) {
                        rt.dirty_in_vram = false;
                        rt.dirty_rect_1x = None;
                        rt.drawn_height_1x = 0;
                    }
                }
                SyncTarget::Depth { key, height_1x, psm } => {
                    if !subsumed[i] {
                        self.batch.frame_cmds.push(FrameCmd::SyncDepthToVram {
                            zb_key: key,
                            height_1x,
                            psm,
                        });
                        let span = page_span(key.fbw_blocks, psm, height_1x);
                        let written = page_range_mask(key.zbp_pages, span);
                        self.note_vram_pages_written(&written);
                        for (dst, src) in self.gpu_overwritten_vram_pages.iter_mut().zip(written) {
                            *dst |= src;
                        }
                    }
                    if let Some(zb) = self.zb_meta.get_mut(&key) {
                        zb.dirty_in_vram = false;
                    }
                }
            }
        }
        self.last_rt_mark = None;
        self.last_zb_mark = None;
        self.rebuild_dirty_rt_pages();
    }

    /// Fills a color target that the GPU does not hold yet from VRAM.
    fn start_color_target(&mut self, rt_key: RtKey, psm: Psm, height_1x: u32) {
        let span = Self::rt_page_span(rt_key.fbw_blocks, psm, height_1x);
        self.sync_dirty_targets(&page_range_mask(rt_key.fbp_pages, span));
        self.close_open_draw_runs();
        self.batch.frame_cmds.push(FrameCmd::UploadVramToRt { rt_key, psm, height_1x });
    }

    /// Notes a draw with `zb_key` as its Z-buffer, and fills one that the GPU
    /// does not hold yet from VRAM.
    fn mark_depth_target(&mut self, zb_key: ZbKey, psm: Psm, writes: bool, min_height_1x: u32) {
        let min_h = min_height_1x.clamp(RT_HEIGHT_1X, MAX_RT_HEIGHT_1X);
        if !self.zb_meta.contains_key(&zb_key) {
            let span = page_span(zb_key.fbw_blocks, psm, min_h);
            self.sync_dirty_targets(&page_range_mask(zb_key.zbp_pages, span));
            self.close_open_draw_runs();
            self.batch.frame_cmds.push(FrameCmd::SyncVramToDepth {
                zb_key,
                zpsm: psm,
                width_1x: (zb_key.fbw_blocks.max(1) * 64).min(1024),
                height_1x: min_h,
            });
        }
        self.target_seq += 1;
        let zb = self.zb_meta.entry(zb_key).or_insert(ZbMeta {
            psm,
            height_1x: min_h,
            drawn_height_1x: 0,
            dirty_in_vram: false,
            seq: 0,
        });
        if writes {
            zb.psm = psm;
            zb.dirty_in_vram = true;
            zb.seq = self.target_seq;
        }
    }

    /// Invalidates cached GPU color and depth render targets whose active VRAM
    /// pages overlap `changed`. When `force_clear_gpu` is true (used by GPU-side
    /// `TRXDIR = 2` copies after any partially-overwritten dirty RT has been
    /// synced to VRAM), any hit RT immediately clears `has_gpu_draws` so display
    /// readout reflects the fresh VRAM contents.
    fn invalidate_targets_for_vram_write(&mut self, changed: &[u64; 8], force_clear_gpu: bool) {
        self.note_drawn_lines();
        let mut invalidated_stack = [(RtKey { fbp_pages: 0, fbw_blocks: 0 }, false); 16];
        let mut invalidated_len = 0usize;
        let mut invalidated_overflow: Option<Vec<(RtKey, bool)>> = None;
        let mut record_inv = |rk: RtKey, clear_gpu: bool| {
            if invalidated_len < invalidated_stack.len() {
                invalidated_stack[invalidated_len] = (rk, clear_gpu);
                invalidated_len += 1;
            } else {
                invalidated_overflow.get_or_insert_with(Vec::new).push((rk, clear_gpu));
            }
        };
        let mut any_rt_hit = false;
        for (&rk, rt) in &mut self.rt_meta {
            if !rt.dirty_in_vram && !rt.has_gpu_draws {
                continue;
            }
            let eff_h = if rt.used_height_1x > 0 { rt.used_height_1x } else { rt.height_1x };
            let total = Self::rt_page_span(rk.fbw_blocks, rt.psm, eff_h) as usize;
            let start = rk.fbp_pages as usize;
            let end = (start + total).min(512);
            let mut hit_pages = 0usize;
            for page in start..end {
                let bit = 1u64 << (page & 63);
                if (changed[page >> 6] & bit) != 0 {
                    rt.overwritten_pages[page >> 6] |= bit;
                    hit_pages += 1;
                }
            }
            if hit_pages > 0 {
                any_rt_hit = true;
                let was_dirty = rt.dirty_in_vram;
                let had_gpu = rt.has_gpu_draws;
                rt.dirty_in_vram = false;
                rt.dirty_rect_1x = None;
                rt.drawn_height_1x = 0;
                rt.needs_vram_upload = true;
                let cum_hit: usize =
                    rt.overwritten_pages.iter().map(|w| w.count_ones() as usize).sum();
                let clear_gpu = force_clear_gpu || cum_hit * 2 >= total.max(1);
                if clear_gpu {
                    rt.has_gpu_draws = false;
                }
                if was_dirty || (clear_gpu && had_gpu) {
                    record_inv(rk, clear_gpu);
                }
            }
        }
        if invalidated_len > 0 {
            self.close_open_draw_runs();
            for &(rk, clear_gpu) in &invalidated_stack[..invalidated_len] {
                self.pending_dirty_rts.remove(&rk);
                self.batch
                    .frame_cmds
                    .push(FrameCmd::InvalidateRt { rt_key: rk, clear_has_gpu_draws: clear_gpu });
            }
            if let Some(extra) = invalidated_overflow {
                for (rk, clear_gpu) in extra {
                    self.pending_dirty_rts.remove(&rk);
                    self.batch.frame_cmds.push(FrameCmd::InvalidateRt {
                        rt_key: rk,
                        clear_has_gpu_draws: clear_gpu,
                    });
                }
            }
            self.rebuild_dirty_rt_pages();
        }
        if any_rt_hit || invalidated_len > 0 {
            self.last_rt_mark = None;
        }
        // VRAM writes that overlap a GPU depth target make VRAM newer than that
        // depth target: drop its `zb_meta` entry so a subsequent textured draw
        // over those pages never overwrites fresh VRAM with stale depth data via
        // `SyncDepthToVram`, and any later depth-buffered draw re-syncs fresh
        // VRAM via `SyncVramToDepth`.
        if !self.zb_meta.is_empty() {
            let prev_zb_len = self.zb_meta.len();
            self.zb_meta.retain(|&zk, zb| {
                let eff_h = if zb.drawn_height_1x > 0 { zb.drawn_height_1x } else { RT_HEIGHT_1X };
                let span = page_span(zk.fbw_blocks, zb.psm, eff_h);
                let end = (zk.zbp_pages + span).min(512);
                !(zk.zbp_pages..end).any(|p| (changed[(p >> 6) as usize] & (1u64 << (p & 63))) != 0)
            });
            if self.zb_meta.len() != prev_zb_len {
                self.close_open_draw_runs();
                self.last_zb_mark = None;
            }
        }
    }

    /// Reads back any GPU-newer VRAM pages covered by `read` into CPU `vram`.
    fn sync_gpu_pages_to_cpu(&mut self, vram: &mut [u8], read: [u64; 8], drain_all_if_empty: bool) {
        if vram.len() < VRAM_LEN {
            return;
        }
        self.ensure_initial_vram_uploaded(vram);
        // Color and Z that only a target holds go to the GPU's VRAM first.
        self.sync_dirty_targets(&read);
        let newer = self.gpu_overwritten_vram_pages;
        let mut pages = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| read[i] & newer[i]);
        // `vram` is up to date then, and the draws in the batch need not be done first.
        if pages == [0; 8] {
            return;
        }
        // Nothing was drawn since the last readback: this one goes on with the same picture,
        // so what is left of it comes at once.
        if drain_all_if_empty && self.batch.is_empty() {
            pages = newer;
        }
        // A picture still on its way has a channel of its own, and stays.
        let batch = self.take_batch();
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GsCmd::ReadPages { batch, pages, reply: tx }).is_err() {
            return;
        }
        let Ok(Ok(fresh)) = rx.recv() else {
            return;
        };
        let covered = (0..512usize).filter(|p| pages[p >> 6] >> (p & 63) & 1 != 0);
        for (page, bytes) in covered.zip(fresh.as_chunks::<8192>().0) {
            vram[page * 8192..][..8192].copy_from_slice(bytes);
            self.gpu_overwritten_vram_pages[page >> 6] &= !(1 << (page & 63));
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pack_prim_vertices(
        &mut self,
        prim: &GsDrawPrim,
        clut_gen: u64,
        zpsm: Psm,
        meta_idx: u32,
        format: VertexFormat,
        use_uv: bool,
        gouraud: bool,
        alphas: (u8, u8),
    ) -> Option<Option<Box<TriangleLane>>> {
        let vs = &prim.vertices;
        match prim.attrs.prim_type {
            PrimType::Triangle | PrimType::TriangleStrip | PrimType::TriangleFan
                if prim.vertex_count >= 3 =>
            {
                let mut lane = self.spare_lane.take().unwrap_or_default();
                lane.vertices = std::mem::take(&mut self.batch.vtx_staging);
                lane.indices = std::mem::take(&mut self.batch.idx_staging);
                lane.max_sy = i32::MIN;
                lane.state_gen = prim.state_gen;
                lane.clut_gen = clut_gen;
                lane.format = format;
                lane.gouraud = gouraud;
                lane.alphas = alphas;
                lane.last = ([u64::MAX; 3], [0; 3]);
                lane.push(vs, &prim.vertex_ids);
                self.batch.vtx_staging = std::mem::take(&mut lane.vertices);
                self.batch.idx_staging = std::mem::take(&mut lane.indices);
                Some(Some(lane))
            }
            PrimType::Sprite if prim.vertex_count >= 2 => {
                let v0 = vs[0];
                let v1 = vs[1];
                let (rx0_16, rx1_16, u0_16, u1_16, s0_bits, s1_bits) = if v0.sx <= v1.sx {
                    (v0.sx, v1.sx, v0.u, v1.u, v0.s_bits, v1.s_bits)
                } else {
                    (v1.sx, v0.sx, v1.u, v0.u, v1.s_bits, v0.s_bits)
                };
                let (ry0_16, ry1_16, v0_16, v1_16, t0_bits, t1_bits) = if v0.sy <= v1.sy {
                    (v0.sy, v1.sy, v0.v, v1.v, v0.t_bits, v1.t_bits)
                } else {
                    (v1.sy, v0.sy, v1.v, v0.v, v1.t_bits, v0.t_bits)
                };
                let [x0, y0, x1, y1] = [rx0_16, ry0_16, rx1_16, ry1_16].map(|c| (c + 15) >> 4);
                let (l, r, t, b, q) = if use_uv {
                    let uv = |c: u16| f32::from(c) * (1.0 / 16.0);
                    (uv(u0_16), uv(u1_16), uv(v0_16), uv(v1_16), 1.0f32)
                } else {
                    let q1 = f32::from_bits(v1.q_bits);
                    (
                        f32::from_bits(s0_bits),
                        f32::from_bits(s1_bits),
                        f32::from_bits(t0_bits),
                        f32::from_bits(t1_bits),
                        if q1 == 0.0 { 1.0 } else { q1 },
                    )
                };
                let (lu, ru) = sprite_tex_axis(rx0_16, rx1_16, x0 as f32, x1 as f32, l, r);
                let (tv, bv) = sprite_tex_axis(ry0_16, ry1_16, y0 as f32, y1 as f32, t, b);
                let base = Vertex { q_bits: q.to_bits(), ..v1 };
                let corners =
                    [(x0, y0, lu, tv), (x1, y0, ru, tv), (x1, y1, ru, bv), (x0, y1, lu, bv)].map(
                        |(x, y, s, t)| {
                            let (s_bits, t_bits) = (s.to_bits(), t.to_bits());
                            let v = Vertex { sx: x * 16, sy: y * 16, s_bits, t_bits, ..base };
                            vertex_format(zpsm, false, meta_idx).pack(&v, &v)
                        },
                    );
                self.batch.push_quad(&corners);
                Some(None)
            }
            PrimType::Line | PrimType::LineStrip if prim.vertex_count >= 2 => {
                let v0 = vs[0];
                let v1 = vs[1];
                // One pixel for each step along the longer axis, both ends
                // included, as the software rasterizer draws a line.
                let (x0, y0) = ((v0.sx >> 4) as f32 + 0.5, (v0.sy >> 4) as f32 + 0.5);
                let (x1, y1) = ((v1.sx >> 4) as f32 + 0.5, (v1.sy >> 4) as f32 + 0.5);
                let (dx, dy) = (x1 - x0, y1 - y0);
                let steps = dx.abs().max(dy.abs());
                let (nx, ny) = if dx.abs() >= dy.abs() { (0.0, 0.5) } else { (0.5, 0.0) };
                // Half a step beyond each end, relative to the whole line.
                let over = if steps > 0.0 { 0.5 / steps } else { 0.0 };
                let (ex, ey) = if steps > 0.0 { (dx * over, dy * over) } else { (0.5, 0.0) };
                let ends = |a: f32, b: f32| (a - (b - a) * over, b + (b - a) * over);
                let c0 = if gouraud {
                    [f32::from(v0.r), f32::from(v0.g), f32::from(v0.b), f32::from(v0.a)]
                } else {
                    [f32::from(v1.r), f32::from(v1.g), f32::from(v1.b), f32::from(v1.a)]
                };
                let c1 = [f32::from(v1.r), f32::from(v1.g), f32::from(v1.b), f32::from(v1.a)];
                let (z0, z1) = ends(normalize_z(v0.z, zpsm), normalize_z(v1.z, zpsm));
                let (f0, f1) =
                    ends(f32::from(v0.fog) * (1.0 / 255.0), f32::from(v1.fog) * (1.0 / 255.0));
                let (mut c0, mut c1) = (c0, c1);
                for (a, b) in c0.iter_mut().zip(&mut c1) {
                    (*a, *b) = ends(*a, *b);
                }
                let (mut stq0, mut stq1) = (vertex_stq(v0, use_uv), vertex_stq(v1, use_uv));
                for (a, b) in stq0.iter_mut().zip(&mut stq1) {
                    (*a, *b) = ends(*a, *b);
                }
                let (x0, y0, x1, y1) = (x0 - ex, y0 - ey, x1 + ex, y1 + ey);
                self.batch.push_wide_quad(
                    &[
                        ([x0 - nx, y0 - ny, z0, f0], c0, stq0),
                        ([x0 + nx, y0 + ny, z0, f0], c0, stq0),
                        ([x1 + nx, y1 + ny, z1, f1], c1, stq1),
                        ([x1 - nx, y1 - ny, z1, f1], c1, stq1),
                    ],
                    meta_idx,
                );
                Some(None)
            }
            PrimType::Point if prim.vertex_count >= 1 => {
                let v0 = vs[0];
                let (x, y) = (v0.sx & !15, v0.sy & !15);
                let corners = [(x, y), (x + 16, y), (x + 16, y + 16), (x, y + 16)]
                    .map(|(sx, sy)| format.pack(&Vertex { sx, sy, ..v0 }, &v0));
                self.batch.push_quad(&corners);
                Some(None)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_draw_run(
        &mut self,
        rt_key: RtKey,
        zb_key: ZbKey,
        rt_height_1x: u32,
        zb_height_1x: u32,
        sampled_rt: Option<RtKey>,
        tex_cache: Option<TexCacheRef>,
        fb_psm: Psm,
        key: PipelineKey,
        pass2_key: Option<PipelineKey>,
        pass2_inverts_ate: bool,
        scissor_1x: [i32; 4],
        blend_fix: f32,
        first_index: u32,
        index_count: u32,
    ) {
        self.batch.vertex_count += u64::from(index_count);
        if self.batch.runs.len() > self.cmd_run_cursor
            && let Some(last) = self.batch.runs.last_mut()
            && last.rt_key == rt_key
            && last.zb_key == zb_key
            && last.rt_height_1x == rt_height_1x
            && last.zb_height_1x == zb_height_1x
            && last.sampled_rt == sampled_rt
            && last.tex_cache.map(|t| (t.key, t.sampler_idx))
                == tex_cache.map(|t| (t.key, t.sampler_idx))
            && last.key == key
            && last.pass2_key == pass2_key
            && last.pass2_inverts_ate == pass2_inverts_ate
            && last.scissor_1x == scissor_1x
            && (last.blend_fix - blend_fix).abs() < 1e-5
            && last.first_index + last.index_count == first_index
        {
            last.index_count += index_count;
        } else {
            self.batch.runs.push(DrawRun {
                rt_key,
                zb_key,
                rt_height_1x,
                zb_height_1x,
                sampled_rt,
                tex_cache,
                fb_psm,
                key,
                pass2_key,
                pass2_inverts_ate,
                scissor_1x,
                blend_fix,
                first_index,
                index_count,
            });
        }
    }
}

impl GsBackend for VulkanGsBackend {
    fn set_config(&mut self, mut config: GsRenderConfig) {
        config.render_scale = config.render_scale.clamp(1, 8);
        config.anisotropy = config.anisotropy.clamp(1, 16);
        let scale_changed = config.render_scale != self.active_scale;
        self.config = config;
        if scale_changed {
            let reset_shared = self.drain_pending_async();
            let batch = self.take_batch();
            let (tx, rx) = mpsc::sync_channel(1);
            if self
                .cmd_tx
                .send(GsCmd::SetConfig {
                    batch: Some(batch),
                    config,
                    #[cfg(unix)]
                    reset_shared,
                    reply: Some(tx),
                })
                .is_ok()
            {
                let _ = rx.recv();
            }
            #[cfg(not(unix))]
            let _ = reset_shared;
            self.rt_meta.clear();
            self.zb_meta.clear();
            self.open_targets = None;
            self.last_rt_mark = None;
            self.last_zb_mark = None;
            self.last_draw_fast = None;
            self.pending_dirty_rts.clear();
            self.dirty_rt_pages = [0; 8];
            self.active_scale = config.render_scale;
        } else {
            let _ = self.cmd_tx.send(GsCmd::SetConfig {
                batch: None,
                config,
                #[cfg(unix)]
                reset_shared: false,
                reply: None,
            });
        }
    }

    fn config(&self) -> GsRenderConfig {
        self.config
    }

    fn on_vram_write(&mut self, vram: &[u8], dirty_pages: [u64; 8], dirty_blocks: &[u32; 512]) {
        if vram.len() < VRAM_LEN {
            return;
        }
        if self.initial_vram_upload_pending {
            // Stage the initial full-VRAM upload now so zero-copy display paths
            // (`render_display_dmabuf` / `render_display_shared`) cannot observe
            // uninitialized GPU VRAM when a title uploads pixels before its first draw.
            self.ensure_initial_vram_uploaded(vram);
            return;
        }
        let mut changed = [0u64; 8];
        let mut any_changed = false;
        let mut overlaps_queued = false;
        let has_runs = self.cmd_run_cursor < self.batch.runs.len();
        let has_frame_draws = !self.batch.runs.is_empty();
        let mut overlaps_rt = false;
        for (word_idx, &dirty_word) in dirty_pages.iter().enumerate() {
            let mut w = dirty_word;
            while w != 0 {
                let bit_idx = w.trailing_zeros() as usize;
                w &= w - 1;
                let page = (word_idx << 6) | bit_idx;
                let bmask = dirty_blocks[page];
                if bmask == 0 {
                    continue;
                }
                let bit = 1u64 << bit_idx;
                if bmask == u32::MAX {
                    self.gpu_overwritten_vram_pages[word_idx] &= !bit;
                }
                changed[word_idx] |= bit;
                any_changed = true;
                if has_runs && (self.sampled_vram_pages[word_idx] & bit) != 0 {
                    overlaps_queued = true;
                }
                if has_frame_draws && (self.queued_rt_pages[word_idx] & bit) != 0 {
                    overlaps_rt = true;
                }
            }
        }
        if !any_changed {
            return;
        }
        self.next_lane = None;
        self.last_tex0_state = None;
        self.last_draw_fast = None;
        if overlaps_rt || overlaps_queued {
            self.close_open_draw_runs();
        }

        // CPU VRAM is now newer than any cached GPU RT whose active page range was
        // overwritten: clear `dirty_in_vram` and mark `needs_vram_upload` so future
        // GPU draws on that RT composite over the fresh CPU pixels.
        self.invalidate_targets_for_vram_write(&changed, false);
        // Stage modified 256-byte block runs directly from hot `Gs::vram` into
        // the lent Vulkan `HostUpload` buffer (zero `cpu_vram_shadow` copy).
        self.note_vram_pages_written(&changed);
        self.stage_dirty_vram_blocks(vram, changed, dirty_blocks);
        if self.batch.vram_stage.len() >= 4 * 1024 * 1024 {
            self.submit_batch_async();
        }
    }

    fn open_triangles(&mut self) -> Option<Box<TriangleLane>> {
        let mut lane = self.next_lane.take()?;
        lane.vertices = std::mem::take(&mut self.batch.vtx_staging);
        lane.indices = std::mem::take(&mut self.batch.idx_staging);
        Some(lane)
    }

    fn close_triangles(&mut self, mut lane: Box<TriangleLane>) {
        // The run of the triangle that opened the lane is still the last one.
        if let Some(run) = self.batch.runs.last_mut() {
            let added = lane.indices.len() as u32 - (run.first_index + run.index_count);
            run.index_count += added;
            self.batch.vertex_count += u64::from(added);
        }
        self.open_max_sy = self.open_max_sy.max(lane.max_sy);
        self.batch.vtx_staging = std::mem::take(&mut lane.vertices);
        self.batch.idx_staging = std::mem::take(&mut lane.indices);
        self.spare_lane = Some(lane);
    }

    fn on_draw(&mut self, prim: &GsDrawPrim, vram: &[u8], clut: &ClutCache) -> bool {
        // O(1) fast path for consecutive draws sharing identical GS draw state,
        // CLUT generation, and primitive class (rain lines, particles, short strips).
        if !self.initial_vram_upload_pending
            && self.batch.runs.len() > self.cmd_run_cursor
            && let Some(fast) = self.last_draw_fast
            && prim.state_gen == fast.state_gen
            && clut.generation.0 == fast.clut_gen
            && prim.attrs.prim_type == fast.prim_type
            && !fast.is_sprite_uv
        {
            let vcnt = usize::from(prim.vertex_count).clamp(1, 3);
            let verts = &prim.vertices[..vcnt];
            let (alo, ahi) = fast.alphas;
            let last_a = verts[vcnt - 1].a;
            let alpha_ok = last_a >= alo
                && last_a <= ahi
                && (!fast.gouraud || verts.iter().all(|v| v.a >= alo && v.a <= ahi));
            if alpha_ok {
                let sy_pad = if matches!(
                    prim.attrs.prim_type,
                    PrimType::Point | PrimType::Line | PrimType::LineStrip
                ) {
                    16
                } else {
                    0
                };
                let mut prim_max_sy = i32::MIN;
                for v in verts {
                    prim_max_sy = prim_max_sy.max(v.sy.saturating_add(sy_pad));
                }
                let drawn_bottom = if prim_max_sy > 0 {
                    (((prim_max_sy.saturating_sub(1)) >> 4).min(fast.sy1) + 1)
                        .clamp(32, MAX_RT_HEIGHT_1X as i32) as u32
                } else {
                    (fast.sy1 + 1).clamp(32, RT_HEIGHT_1X as i32) as u32
                };
                let sprite_rect_ok = if prim.attrs.prim_type == PrimType::Sprite && vcnt >= 2 {
                    let v0 = verts[0];
                    let v1 = verts[1];
                    let x0 = ((v0.sx.min(v1.sx) + 15) >> 4).max(fast.sx0);
                    let y0 = ((v0.sy.min(v1.sy) + 15) >> 4).max(fast.sy0);
                    let x1 = (((v0.sx.max(v1.sx) + 15) >> 4) - 1).min(fast.sx1);
                    let y1 = (((v0.sy.max(v1.sy) + 15) >> 4) - 1).min(fast.sy1);
                    if x0 > x1 || y0 > y1 {
                        true
                    } else {
                        self.last_rt_mark.is_some_and(|(_, _, _, _, dr)| {
                            dr.is_some_and(|[dx0, dy0, dx1, dy1]| {
                                x0 >= dx0 && y0 >= dy0 && x1 <= dx1 && y1 <= dy1
                            })
                        })
                    }
                } else {
                    true
                };
                if drawn_bottom <= fast.target_rt_h && sprite_rect_ok {
                    self.open_max_sy = self.open_max_sy.max(prim_max_sy);
                    let first_index = self.batch.idx_staging.len() as u32;
                    let Some(next_lane) = self.pack_prim_vertices(
                        prim,
                        clut.generation.0,
                        fast.zpsm,
                        fast.meta_idx,
                        fast.format,
                        fast.use_uv,
                        fast.gouraud,
                        fast.alphas,
                    ) else {
                        return true;
                    };
                    let added = self.batch.idx_staging.len() as u32 - first_index;
                    if added > 0
                        && let Some(run) = self.batch.runs.last_mut()
                    {
                        run.index_count += added;
                        self.batch.vertex_count += u64::from(added);
                    }
                    self.next_lane = next_lane;
                    return true;
                }
            }
        }

        let (sx0, sy0, sx1, sy1) = prim.ctx.scissor_rect();
        if sx0 > sx1 || sy0 > sy1 {
            return true;
        }

        self.ensure_initial_vram_uploaded(vram);
        let fb_psm = prim.ctx.frame_psm();
        let fbp_pages = (prim.ctx.frame & 0x1FF) as u32;
        let fbw_blocks = prim.ctx.frame_width_blocks().max(1);
        let zbp_pages = (prim.ctx.zbuf & 0x1FF) as u32;
        let zpsm = prim.ctx.zbuf_psm();
        let rt_key = RtKey { fbp_pages, fbw_blocks };
        let zb_key = ZbKey { zbp_pages, fbw_blocks };

        // If CPU VRAM writes overwrote this RT since its last GPU draw, schedule
        // an inline VRAM -> RT blit inside the same command buffer before drawing.
        // Reset `used_height_1x` alongside `drawn_height_1x` so an earlier tall
        // pass (e.g. a startup 4 MiB VRAM clear sprite) does not keep claiming
        // unrelated VRAM pages during subsequent normal rendering.
        // Skip the hash lookup on the common case where `rt_key` matches `last_rt_mark`
        // (every CPU write invalidates `last_rt_mark`).
        let rt_already_marked = self.last_rt_mark.is_some_and(|(k, _, _, _, _)| k == rt_key);
        if !rt_already_marked && self.rt_meta.get(&rt_key).is_some_and(|rt| rt.needs_vram_upload) {
            self.note_drawn_lines();
            if let Some(rt) = self.rt_meta.get_mut(&rt_key) {
                let cur_h = (sy1 + 1).clamp(RT_HEIGHT_1X as i32, rt.height_1x as i32) as u32;
                let height_1x = rt.used_height_1x.max(cur_h).min(rt.height_1x);
                rt.needs_vram_upload = false;
                rt.drawn_height_1x = 0;
                rt.used_height_1x = 0;
                self.close_open_draw_runs();
                self.batch.frame_cmds.push(FrameCmd::UploadVramToRt {
                    rt_key,
                    psm: fb_psm,
                    height_1x,
                });
            }
        }

        // Determine texture filtering mode (respecting `GsTextureFilter`) and CLAMP config
        // early so Sprite UV / REGION_CLAMP page masks stay exact.
        let native_bilinear = ((prim.ctx.tex1 >> 5) & 1) != 0 || ((prim.ctx.tex1 >> 6) & 7) >= 1;
        let bilinear = match self.config.texture_filter {
            GsTextureFilter::Native => native_bilinear,
            GsTextureFilter::Bilinear => true,
            GsTextureFilter::Nearest => false,
        };
        let clamp = ClampConfig::from_u64(prim.ctx.clamp);

        // If this textured draw samples another GPU color RT directly (compatible format,
        // page-aligned base, matching width), bind that upscaled RT image in `raster.frag`
        // at full `render_scale`x resolution instead of downsampling to 1x VRAM. Otherwise,
        // fall back to deferred 1x RT->VRAM sync for format-reinterpreted/swizzled RTTs.
        let tex0 = Tex0Config::from_u64(prim.ctx.tex0);
        let (sampled_rt, tex_is_hot, tex_aliases_active) = if prim.attrs.textured {
            let tex_rect = Self::sampled_tex_rect(prim, tex0, clamp, bilinear, self.active_scale);
            if let Some((prev_tex0, prev_dst, prev_rect, prev_sampled, prev_hot)) =
                self.last_tex0_state
                && prev_tex0 == prim.ctx.tex0
                && prev_dst == rt_key
                && prev_rect == tex_rect
            {
                (prev_sampled, prev_hot, false)
            } else {
                let direct = self.find_direct_sample_rt(tex0, rt_key);
                let mut is_hot = false;
                let mut aliases_active = false;
                if direct.is_none() {
                    let tex_mask = ps2_gs::vram::rect_page_mask(
                        tex0.tbp0,
                        tex0.tbw,
                        tex0.psm,
                        tex_rect[0],
                        tex_rect[1],
                        tex_rect[2],
                        tex_rect[3],
                    );
                    let hits_dirty_rt = (0..8).any(|w| (self.dirty_rt_pages[w] & tex_mask[w]) != 0);
                    let hits_dirty_zb = self.zb_meta.values().any(|zb| zb.dirty_in_vram) && {
                        self.note_drawn_lines();
                        self.zb_meta.iter().any(|(&zk, zb)| {
                            if !zb.dirty_in_vram || zb.drawn_height_1x == 0 {
                                return false;
                            }
                            let span = page_span(zk.fbw_blocks, zb.psm, zb.drawn_height_1x);
                            let end = (zk.zbp_pages + span).min(512);
                            (zk.zbp_pages..end)
                                .any(|p| (tex_mask[(p >> 6) as usize] & (1u64 << (p & 63))) != 0)
                        })
                    };
                    let self_alias = (tex0.tbp0 & 31) == 0
                        && (tex0.tbp0 / 32) == rt_key.fbp_pages
                        && tex0.tbw.max(1) == rt_key.fbw_blocks;
                    let rt_h = self.rt_meta.get(&rt_key).map_or(RT_HEIGHT_1X, |rt| rt.height_1x);
                    let rt_mask = page_range_mask(
                        rt_key.fbp_pages,
                        Self::rt_page_span(rt_key.fbw_blocks, fb_psm, rt_h),
                    );
                    let zb_h = self.zb_meta.get(&zb_key).map_or(RT_HEIGHT_1X, |zb| zb.height_1x);
                    let zb_mask =
                        page_range_mask(zb_key.zbp_pages, page_span(zb_key.fbw_blocks, zpsm, zb_h));
                    aliases_active = self_alias
                        || (0..8).any(|w| (tex_mask[w] & (rt_mask[w] | zb_mask[w])) != 0);
                    let skip_self_sync = hits_dirty_rt
                        && !hits_dirty_zb
                        && self_alias
                        && tex_rect[2] > 0
                        && tex_rect[3] > 0
                        && self.rt_meta.get(&rt_key).is_some_and(|rt| {
                            if rt.psm != tex0.psm {
                                return false;
                            }
                            let overlaps_dirty =
                                rt.dirty_rect_1x.is_some_and(|[dx0, dy0, dx1, dy1]| {
                                    let tx0 = tex_rect[0] as i32;
                                    let ty0 = tex_rect[1] as i32;
                                    let tx1 = (tex_rect[0] + tex_rect[2] - 1) as i32;
                                    let ty1 = (tex_rect[1] + tex_rect[3] - 1) as i32;
                                    !(tx1 < dx0 || tx0 > dx1 || ty1 < dy0 || ty0 > dy1)
                                });
                            if overlaps_dirty {
                                return false;
                            }
                            // Ensure no other dirty RT overlaps `tex_mask`.
                            let other_dirty = self.rt_meta.iter().any(|(&ok, ort)| {
                                if ok == rt_key || !ort.dirty_in_vram {
                                    return false;
                                }
                                let h = if ort.used_height_1x > 0 {
                                    ort.used_height_1x
                                } else {
                                    ort.height_1x
                                };
                                let span = Self::rt_page_span(ok.fbw_blocks, ort.psm, h);
                                let end = (ok.fbp_pages + span).min(512);
                                (ok.fbp_pages..end).any(|p| {
                                    (tex_mask[(p >> 6) as usize] & (1u64 << (p & 63))) != 0
                                })
                            });
                            !other_dirty
                        });
                    if (hits_dirty_rt && !skip_self_sync) || hits_dirty_zb {
                        self.sync_dirty_targets(&tex_mask);
                    }
                    is_hot = (0..8).any(|w| (self.hot_vram_pages[w] & tex_mask[w]) != 0);
                    // Record exact sampled VRAM pages so a later overlapping CPU upload triggers a flush.
                    for (dst, src) in self.sampled_vram_pages.iter_mut().zip(tex_mask) {
                        *dst |= src;
                    }
                }
                self.last_tex0_state = if aliases_active {
                    None
                } else {
                    Some((prim.ctx.tex0, rt_key, tex_rect, direct, is_hot))
                };
                (direct, is_hot, aliases_active)
            }
        } else {
            self.last_tex0_state = None;
            (None, false, false)
        };

        let test = TestConfig::from_u64(prim.ctx.test);
        // Handle Z-test and base Z-write settings.
        let (ztst, z_write_test) = if !test.zte { (1u8, false) } else { (test.ztst.min(3), true) };
        let base_depth_write = z_write_test && !prim.ctx.zbuf_masked();

        // If depth testing reads a Z-buffer aliased to a dirty color RT (e.g. shadow
        // volume stencil copied as Ct16S -> Z16S), sync RT -> VRAM -> Depth inline.
        let mut depth_aliased_rt = false;
        if test.zte
            && ztst != 1
            && let Some((alias_rk, alias_psm, alias_h)) =
                self.find_color_aliased_depth_rt(zb_key, zpsm)
        {
            depth_aliased_rt = true;
            self.close_open_draw_runs();
            self.batch.frame_cmds.push(FrameCmd::SyncRtToVram {
                rt_key: alias_rk,
                height_1x: alias_h,
                psm: alias_psm,
            });
            self.mark_gpu_vram_overwritten(alias_rk, alias_psm, alias_h);
            self.batch.frame_cmds.push(FrameCmd::SyncVramToDepth {
                zb_key,
                zpsm,
                width_1x: (zb_key.fbw_blocks.max(1) * 64).min(1024),
                height_1x: alias_h,
            });
            self.pending_dirty_rts.remove(&alias_rk);
            self.last_rt_mark = None;
            if let Some(rt) = self.rt_meta.get_mut(&alias_rk) {
                rt.dirty_in_vram = false;
                rt.dirty_rect_1x = None;
                rt.drawn_height_1x = 0;
            }
            self.rebuild_dirty_rt_pages();
        }

        let sy_pad = if matches!(
            prim.attrs.prim_type,
            PrimType::Point | PrimType::Line | PrimType::LineStrip
        ) {
            16
        } else {
            0
        };
        let mut prim_max_sy = i32::MIN;
        for v in &prim.vertices[..usize::from(prim.vertex_count).min(3)] {
            prim_max_sy = prim_max_sy.max(v.sy.saturating_add(sy_pad));
        }
        let drawn_bottom = if prim_max_sy > 0 {
            (((prim_max_sy.saturating_sub(1)) >> 4).min(sy1) + 1).clamp(32, MAX_RT_HEIGHT_1X as i32)
                as u32
        } else {
            (sy1 + 1).clamp(32, RT_HEIGHT_1X as i32) as u32
        };
        let req_h = required_rt_height_1x(drawn_bottom);

        // Handle format reinterpretation (e.g. `PSMCT32` -> `PSMCT16` on the same
        // base page) and dynamic RT/depth height growth past 512 lines (e.g. `512x896`
        // `PSMCT16` depth-fog passes). Height growth submits the prior batch first so
        // the worker resizes Vulkan images cleanly between batches without hazards.
        let (rt_psm_changed, rt_height_grew, target_rt_h) = if let Some((rk, rpsm, _, rh, _)) =
            self.last_rt_mark
            && rk == rt_key
        {
            (rpsm != fb_psm, req_h > rh, rh.max(req_h))
        } else {
            let rt_existing = self.rt_meta.get(&rt_key).copied();
            (
                rt_existing.is_some_and(|rt| rt.psm != fb_psm),
                rt_existing.is_some_and(|rt| req_h > rt.height_1x),
                rt_existing.map_or(req_h, |rt| rt.height_1x.max(req_h)),
            )
        };
        let (zb_height_grew, mut cached_zb_alloc_h) = if let Some((zk, _, _, _, zh)) =
            self.last_zb_mark
            && zk == zb_key
        {
            (target_rt_h > zh, Some(zh))
        } else {
            let zb_existing = self.zb_meta.get(&zb_key).copied();
            (
                zb_existing.is_some_and(|zb| target_rt_h > zb.height_1x),
                zb_existing.map(|z| z.height_1x),
            )
        };

        if rt_psm_changed || rt_height_grew || zb_height_grew {
            self.note_drawn_lines();
            if (rt_psm_changed || rt_height_grew)
                && let Some(rt) = self.rt_meta.get_mut(&rt_key)
                && rt.dirty_in_vram
                && rt.drawn_height_1x > 0
            {
                let old_psm = rt.psm;
                let old_h = rt.drawn_height_1x;
                rt.dirty_in_vram = false;
                rt.dirty_rect_1x = None;
                rt.drawn_height_1x = 0;
                self.pending_dirty_rts.remove(&rt_key);
                self.close_open_draw_runs();
                self.batch.frame_cmds.push(FrameCmd::SyncRtToVram {
                    rt_key,
                    height_1x: old_h,
                    psm: old_psm,
                });
                self.mark_gpu_vram_overwritten(rt_key, old_psm, old_h);
            }
            if zb_height_grew
                && let Some(zb) = self.zb_meta.get_mut(&zb_key)
                && zb.dirty_in_vram
                && zb.drawn_height_1x > 0
            {
                let old_psm = zb.psm;
                let old_h = zb.drawn_height_1x;
                zb.dirty_in_vram = false;
                self.close_open_draw_runs();
                self.batch.frame_cmds.push(FrameCmd::SyncDepthToVram {
                    zb_key,
                    height_1x: old_h,
                    psm: old_psm,
                });
                let span = page_span(zb_key.fbw_blocks, old_psm, old_h);
                let written = page_range_mask(zb_key.zbp_pages, span);
                self.note_vram_pages_written(&written);
                for (dst, src) in self.gpu_overwritten_vram_pages.iter_mut().zip(written) {
                    *dst |= src;
                }
            }
            if rt_height_grew || zb_height_grew {
                self.submit_batch_async();
            }
            if rt_psm_changed || rt_height_grew {
                let upload_h = target_rt_h;
                let span = Self::rt_page_span(rt_key.fbw_blocks, fb_psm, upload_h);
                self.sync_dirty_targets(&page_range_mask(rt_key.fbp_pages, span));
                if let Some(rt) = self.rt_meta.get_mut(&rt_key) {
                    rt.height_1x = target_rt_h;
                    rt.psm = fb_psm;
                    rt.needs_vram_upload = false;
                    rt.drawn_height_1x = 0;
                    rt.used_height_1x = 0;
                }
                self.close_open_draw_runs();
                self.batch.frame_cmds.push(FrameCmd::UploadVramToRt {
                    rt_key,
                    psm: fb_psm,
                    height_1x: upload_h,
                });
            }
            if zb_height_grew {
                let zb_psm_reload = self.zb_meta.get(&zb_key).map_or(zpsm, |zb| zb.psm);
                let span = page_span(zb_key.fbw_blocks, zb_psm_reload, target_rt_h);
                self.sync_dirty_targets(&page_range_mask(zb_key.zbp_pages, span));
                if let Some(zb) = self.zb_meta.get_mut(&zb_key) {
                    zb.height_1x = target_rt_h;
                }
                self.close_open_draw_runs();
                self.batch.frame_cmds.push(FrameCmd::SyncVramToDepth {
                    zb_key,
                    zpsm: zb_psm_reload,
                    width_1x: (zb_key.fbw_blocks.max(1) * 64).min(1024),
                    height_1x: target_rt_h,
                });
            }
            self.last_rt_mark = None;
            self.last_zb_mark = None;
            cached_zb_alloc_h = None;
            self.rebuild_dirty_rt_pages();
        }

        // A target that the GPU does not hold yet starts with what is in VRAM.
        let zb_hit = self.last_zb_mark.is_some_and(|(zk, zp, dw, req, _)| {
            zk == zb_key && zp == zpsm && dw == base_depth_write && req == target_rt_h
        });
        let zb_alloc_h = if zb_hit {
            cached_zb_alloc_h.unwrap_or(target_rt_h)
        } else {
            self.mark_depth_target(zb_key, zpsm, base_depth_write, target_rt_h);
            let h = self.zb_meta.get(&zb_key).map_or(target_rt_h, |zb| zb.height_1x);
            self.last_zb_mark = Some((zb_key, zpsm, base_depth_write, target_rt_h, h));
            h
        };
        if !rt_already_marked && !self.rt_meta.contains_key(&rt_key) {
            self.start_color_target(rt_key, fb_psm, target_rt_h);
        }

        let draw_rect = if prim.attrs.prim_type == PrimType::Sprite && prim.vertex_count >= 2 {
            let v0 = prim.vertices[0];
            let v1 = prim.vertices[1];
            let x0 = ((v0.sx.min(v1.sx) + 15) >> 4).max(sx0);
            let y0 = ((v0.sy.min(v1.sy) + 15) >> 4).max(sy0);
            let x1 = (((v0.sx.max(v1.sx) + 15) >> 4) - 1).min(sx1);
            let y1 = (((v0.sy.max(v1.sy) + 15) >> 4) - 1).min(sy1);
            (x0 <= x1 && y0 <= y1).then_some([x0, y0, x1, y1])
        } else {
            Some([sx0, sy0, sx1, sy1])
        };
        let union_rect = |cur: Option<[i32; 4]>, add: Option<[i32; 4]>| match (cur, add) {
            (Some([ax0, ay0, ax1, ay1]), Some([bx0, by0, bx1, by1])) => {
                Some([ax0.min(bx0), ay0.min(by0), ax1.max(bx1), ay1.max(by1)])
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        // Record queued RT pages and pending dirty RT state for O(1) RTT/depth sync.
        let rt_same = (drawn_bottom <= RT_HEIGHT_1X).then_some(()).and_then(|()| {
            self.last_rt_mark.and_then(|(k, p, s, h, dr)| {
                (k == rt_key && p == fb_psm && s == sy1 && h >= target_rt_h).then_some((h, dr))
            })
        });
        if let Some((cached_h, cached_dr)) = rt_same {
            let merged = union_rect(cached_dr, draw_rect);
            if merged != cached_dr {
                if let Some(rt) = self.rt_meta.get_mut(&rt_key) {
                    rt.dirty_rect_1x = merged;
                }
                self.last_rt_mark = Some((rt_key, fb_psm, sy1, cached_h, merged));
            }
        } else {
            self.target_seq += 1;
            let seq = self.target_seq;
            let rt_h = if drawn_bottom <= RT_HEIGHT_1X {
                (sy1 + 1).clamp(32, RT_HEIGHT_1X as i32) as u32
            } else {
                drawn_bottom.min(target_rt_h)
            };
            let rt_span = Self::rt_page_span(rt_key.fbw_blocks, fb_psm, rt_h) as usize;
            let rt_start = rt_key.fbp_pages as usize;
            let rt_end = (rt_start + rt_span).min(512);
            for p in rt_start..rt_end {
                let bit = 1u64 << (p & 63);
                self.queued_rt_pages[p >> 6] |= bit;
                self.dirty_rt_pages[p >> 6] |= bit;
            }
            self.pending_dirty_rts
                .entry(rt_key)
                .and_modify(|(p, h)| {
                    *p = fb_psm;
                    *h = (*h).max(rt_h);
                })
                .or_insert((fb_psm, rt_h));
            let rt_entry = self
                .rt_meta
                .entry(rt_key)
                .and_modify(|rt| {
                    rt.height_1x = rt.height_1x.max(target_rt_h);
                    rt.psm = fb_psm;
                    rt.used_height_1x = rt.used_height_1x.max(rt_h).min(rt.height_1x);
                    rt.dirty_in_vram = true;
                    rt.dirty_rect_1x = union_rect(rt.dirty_rect_1x, draw_rect);
                    rt.has_gpu_draws = true;
                    rt.needs_vram_upload = false;
                    rt.overwritten_pages = [0; 8];
                    rt.seq = seq;
                })
                .or_insert(RtMeta {
                    height_1x: target_rt_h,
                    used_height_1x: rt_h.min(target_rt_h),
                    psm: fb_psm,
                    dirty_in_vram: true,
                    dirty_rect_1x: draw_rect,
                    has_gpu_draws: true,
                    needs_vram_upload: false,
                    overwritten_pages: [0; 8],
                    drawn_height_1x: 0,
                    seq,
                });
            self.last_rt_mark =
                Some((rt_key, fb_psm, sy1, rt_entry.height_1x, rt_entry.dirty_rect_1x));
        }

        let open =
            OpenTargets { rt_key, zb_key: base_depth_write.then_some(zb_key), scissor_y1: sy1 };
        if self.open_targets != Some(open) {
            self.note_drawn_lines();
            self.open_targets = Some(open);
        }
        self.open_max_sy = self.open_max_sy.max(prim_max_sy);

        // Compute base color write mask from `FRAME.FBMSK`.
        let fb_mask = prim.ctx.frame_mask();
        let mut base_color_mask = 0u8;
        if (fb_mask & 0x0000_00FF) != 0x0000_00FF {
            base_color_mask |= 1;
        }
        if (fb_mask & 0x0000_FF00) != 0x0000_FF00 {
            base_color_mask |= 2;
        }
        if (fb_mask & 0x00FF_0000) != 0x00FF_0000 {
            base_color_mask |= 4;
        }
        if (fb_mask & 0xFF00_0000) != 0xFF00_0000 {
            base_color_mask |= 8;
        }

        // Resolve PS2 `ATE` + `AFAIL` into 1 pass (fast path) or 2 exact passes
        // (`(ate_discard, atst, depth_write, color_mask)`).
        let (pass1, pass2) = resolve_alpha_test_passes(test, base_depth_write, base_color_mask);
        let (ate_discard, atst_p1, depth_write, base_pass1_color_mask) = pass1;

        // Decode PS2 ALPHA blending equation `((A - B) * C) >> 7 + D`.
        let (alpha_a, alpha_b, alpha_c, alpha_d, alpha_fix) = prim.ctx.alpha_params();
        // The alpha of the whole primitive, where no texture changes it.
        let vertices = &prim.vertices[..usize::from(prim.vertex_count).clamp(1, 3)];
        let last_a = vertices[vertices.len() - 1].a;
        let vertex_alpha = !prim.attrs.textured || !tex0.tcc_rgba;
        let one_alpha = !prim.attrs.gouraud || vertices.iter().all(|v| v.a == last_a);

        // When `ALPHA` computes `((A - B) * As) >> 7 + Cd` with `PABE = 0` and pixel
        // alpha is provably 0 (`v.a == 0` everywhere, and either untextured, `TCC = 0`,
        // or `TFX = MODULATE`), `RGB_out == Cd` regardless of texture contents. With no
        // Z write and no alpha-test discard, drop pure no-ops or write alpha-only
        // without sampling textures or blending RGB.
        let zero_a_rgb_noop_state = prim.attrs.alpha_blend
            && (prim.pabe & 1) == 0
            && alpha_c == 0
            && alpha_d == 1
            && !depth_write
            && pass2.is_none()
            && !ate_discard
            && (!prim.attrs.textured || !tex0.tcc_rgba || tex0.tfx == 0);
        let zero_a_prim = zero_a_rgb_noop_state && one_alpha && last_a == 0;
        if zero_a_prim && ((base_pass1_color_mask & 8) == 0 || fb_psm == Psm::Ct24) {
            self.next_lane = None;
            return true;
        }
        let color_mask = if zero_a_prim { 8u8 } else { base_pass1_color_mask };
        let eff_textured = prim.attrs.textured && !zero_a_prim;
        let eff_alpha_blend = prim.attrs.alpha_blend && !zero_a_prim;
        let eff_fog = prim.attrs.fog && !zero_a_prim;
        let sampled_rt = if zero_a_prim { None } else { sampled_rt };

        let known_c = match alpha_c {
            2 => Some(alpha_fix),
            0 if vertex_alpha && one_alpha => Some(last_a),
            _ => None,
        };
        let shaded = if eff_alpha_blend && prim.pabe & 1 == 0 {
            shaded_blend(alpha_a, alpha_b, alpha_c, alpha_d, known_c)
        } else {
            None
        };
        let source_form = shaded.map_or(SourceForm::Color, |blend| blend.source);
        // The next triangle can only join this one's run if its alpha blends alike.
        let alpha_rule = if zero_a_prim {
            AlphaRule::Is(0)
        } else {
            let base_rule = if shaded.is_some()
                && alpha_c == 0
                && vertex_alpha
                && matches!((alpha_a, alpha_b, alpha_c, alpha_d), (0, 1, 0, 0) | (2, 1, 0, 0))
            {
                AlphaRule::Is(last_a)
            } else if (alpha_a, alpha_b, alpha_c, alpha_d) != (0, 1, 0, 1) || !vertex_alpha {
                AlphaRule::Any
            } else if one_alpha && last_a > 0x80 {
                AlphaRule::Is(last_a)
            } else {
                AlphaRule::UpTo80
            };
            if zero_a_rgb_noop_state { base_rule.exclude_zero() } else { base_rule }
        };
        let (blend_kind, alpha_scale_src, blend_fix) = if !eff_alpha_blend {
            (0u8, false, 1.0f32)
        } else if let Some(blend) = shaded {
            (blend.kind, matches!(blend.kind, 32 | 34), blend.constant)
        } else {
            decode_ps2_alpha_blend(alpha_a, alpha_b, alpha_c, alpha_d, alpha_fix)
        };
        // With `C = As` the shader's alpha is the blend factor `As / 128`. No such
        // equation blends color with the constant, so the constant scales alpha
        // back to `As / 255` for the target.
        let blend_fix = if alpha_scale_src { 128.0 / 255.0 } else { blend_fix };

        let aniso = if bilinear && !prim.attrs.use_uv { self.config.anisotropy } else { 1 };

        // Allocate CLUT snapshot slot if this draw uses an indexed texture.
        let clut_slot =
            if eff_textured && tex0.psm.is_indexed() { self.alloc_clut_slot(clut) } else { 0 };
        let is_16bit_clut = matches!(tex0.cpsm, Psm::Ct16 | Psm::Ct16S);
        let csa_off = if tex0.csm2 {
            0u32
        } else {
            let csa = if is_16bit_clut { u32::from(tex0.csa) } else { u32::from(tex0.csa & 0x0F) };
            csa * 16
        };

        let ta0 = (prim.texa & 0xFF) as u32;
        let ta1 = ((prim.texa >> 32) & 0xFF) as u32;
        let aem = ((prim.texa >> 15) & 1) as u32;

        // Support `REPEAT`, `CLAMP`, and in-bounds `REGION_CLAMP` sub-rects in the
        // pooled hardware `TextureCache`. Decoding only `[minu..=maxu, minv..=maxv]`
        // keeps atlas sub-textures small (typically 32x32..128x128) and eligible for
        // pooled caching even on frequently rewritten VRAM pages.
        let region_clamp_valid = (clamp.wms <= 1
            || (clamp.wms == 2 && clamp.minu <= clamp.maxu && clamp.maxu < tex0.width))
            && (clamp.wmt <= 1
                || (clamp.wmt == 2 && clamp.minv <= clamp.maxv && clamp.maxv < tex0.height));
        let (tc_u_off, tc_w) = if clamp.wms == 2 {
            (clamp.minu, clamp.maxu.saturating_sub(clamp.minu) + 1)
        } else {
            (0, tex0.width)
        };
        let (tc_v_off, tc_h) = if clamp.wmt == 2 {
            (clamp.minv, clamp.maxv.saturating_sub(clamp.minv) + 1)
        } else {
            (0, tex0.height)
        };
        let small_streaming_tex = u64::from(tc_w) * u64::from(tc_h) <= 65_536;
        let tex_cache = if (!tex_is_hot || small_streaming_tex)
            && eff_textured
            && sampled_rt.is_none()
            && region_clamp_valid
            && (1..=1024).contains(&tex0.width)
            && (1..=1024).contains(&tex0.height)
            && (1..=1024).contains(&tc_w)
            && (1..=1024).contains(&tc_h)
            && aniso <= 1
        {
            let texa_bits = match tex0.psm {
                Psm::Ct24 | Psm::Z24 => ta0 | (aem << 16),
                Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => ta0 | (ta1 << 8) | (aem << 16),
                _ => 0,
            };
            let (key_csa_off, key_is_16bit, clut_hash) = if tex0.psm.is_indexed() {
                let is_4bit = matches!(tex0.psm, Psm::Ct4 | Psm::Ct4Hl | Psm::Ct4Hh);
                let h = self.hash_clut_slice(clut_slot, csa_off as u16, is_16bit_clut, is_4bit);
                (csa_off as u16, is_16bit_clut, h)
            } else {
                (0, false, 0)
            };
            let sampler_idx = u8::from(clamp.wms >= 1)
                | (u8::from(clamp.wmt >= 1) << 1)
                | (u8::from(bilinear) << 2);
            Some(TexCacheRef {
                key: TexCacheKey {
                    tbp0: (tex0.tbp0 & 0x3FFF) as u16,
                    tbw: (tex0.tbw & 0x3F) as u8,
                    tpsm: tex0.psm as u8,
                    u_off: tc_u_off as u16,
                    v_off: tc_v_off as u16,
                    tw: tc_w as u16,
                    th: tc_h as u16,
                    texa_bits,
                    csa_off: key_csa_off,
                    is_16bit_clut: key_is_16bit,
                    clut_hash,
                },
                sampler_idx,
                clut_slot,
            })
        } else {
            None
        };

        let w0 = (tex0.tbp0 & 0x3FFF)
            | ((tex0.tbw & 0x3F) << 14)
            | (((tex0.psm as u32) & 0x3F) << 21)
            | (u32::from(tex0.tcc_rgba) << 27)
            | ((u32::from(tex0.tfx) & 3) << 28)
            | (u32::from(prim.attrs.use_uv) << 30)
            | (u32::from(eff_textured) << 31);
        let w1 = (tex0.width & 0xFFFF) | ((tex0.height & 0xFFFF) << 16);
        let w2 = u32::from(clamp.wms & 3)
            | (u32::from(clamp.wmt & 3) << 2)
            | ((clamp.minu & 0x3FF) << 4)
            | ((clamp.maxu & 0x3FF) << 14)
            | (u32::from(bilinear) << 24)
            | ((aniso & 31) << 26)
            | (((prim.ctx.fba & 1) as u32) << 31);
        let w3 = (clamp.minv & 0x3FF)
            | ((clamp.maxv & 0x3FF) << 10)
            | ((csa_off & 0x1FF) << 20)
            | (u32::from(is_16bit_clut) << 29)
            | (((prim.colclamp & 1) as u32) << 30)
            | (u32::from(eff_fog) << 31);
        let w4 = ta0
            | (ta1 << 8)
            | (aem << 16)
            | (u32::from(ate_discard) << 17)
            | (u32::from(atst_p1 & 7) << 18)
            | (u32::from(test.afail & 3) << 21)
            | (u32::from(test.aref) << 24);
        let w5 = ((prim.fogcol as u32) & 0x00FF_FFFF)
            | (u32::from(eff_alpha_blend) << 24)
            | (u32::from(alpha_scale_src) << 25)
            | (((prim.pabe & 1) as u32) << 26)
            | (((prim.scanmsk & 3) as u32) << 27)
            | (u32::from(alpha_c == 2) << 31);
        let w6 = clut_slot;
        let w7 = u32::from(alpha_fix)
            | (u32::from(sampled_rt.is_some()) << 8)
            | ((source_form as u32) << 9)
            | (u32::from(tex_cache.is_some()) << 12);
        let meta_words = [w0, w1, w2, w3, w4, w5, w6, w7];
        let meta_idx = if let Some((prev_words, prev_idx)) = self.last_meta
            && prev_words == meta_words
        {
            prev_idx
        } else {
            let idx = (self.batch.meta_staging.len() / META_WORDS) as u32;
            self.batch.meta_staging.extend_from_slice(&meta_words);
            self.last_meta = Some((meta_words, idx));
            idx
        };

        // Pack vertices (expanding Sprite, Line, Point to triangles).
        let first_index = self.batch.idx_staging.len() as u32;
        let use_uv = prim.attrs.use_uv;
        let gouraud = prim.attrs.gouraud;
        let format = vertex_format(zpsm, use_uv, meta_idx);
        let alphas = alpha_rule.range();
        let Some(next_lane) = self.pack_prim_vertices(
            prim,
            clut.generation.0,
            zpsm,
            meta_idx,
            format,
            use_uv,
            gouraud,
            alphas,
        ) else {
            return true;
        };

        let added = self.batch.idx_staging.len() as u32 - first_index;
        if added == 0 {
            return true;
        }
        let scissor_1x = [sx0, sy0, sx1, sy1];
        // The target's alpha counts as `Ad / 255` in a blend factor, and the GS
        // multiplies by `Ad / 128`: adding or subtracting `Cs * Ad` twice makes
        // up for it. Only the second pass writes Z and alpha, which the first reads.
        let doubled = matches!(blend_kind, 10 | 22) && pass2.is_none();
        let allow_discard = ate_discard || (prim.scanmsk & 3) >= 2;
        let allow_fog_form = eff_fog || source_form != SourceForm::Color;
        let shader_variant = if !eff_textured {
            if allow_discard || allow_fog_form { 2 } else { 1 }
        } else if sampled_rt.is_some() {
            if allow_discard { 10 } else { 9 }
        } else if tex_cache.is_some() {
            match (allow_discard, allow_fog_form) {
                (false, false) => 3,
                (false, true) => 4,
                (true, false) => 5,
                (true, true) => 6,
            }
        } else if allow_discard {
            8
        } else {
            7
        };
        let whole_key = PipelineKey { blend_kind, ztst, depth_write, color_mask, shader_variant };
        let key = whole_key;
        let key = if doubled {
            PipelineKey { depth_write: false, color_mask: color_mask & 7, ..key }
        } else {
            key
        };
        let pass2_key = pass2.map(|(_, _, dw2, cm2)| PipelineKey {
            blend_kind,
            ztst,
            depth_write: dw2,
            color_mask: cm2,
            shader_variant,
        });
        let pass2_key = if doubled { Some(whole_key) } else { pass2_key };
        self.push_draw_run(
            rt_key,
            zb_key,
            target_rt_h,
            zb_alloc_h,
            sampled_rt,
            tex_cache,
            fb_psm,
            key,
            pass2_key,
            !doubled,
            scissor_1x,
            blend_fix,
            first_index,
            added,
        );

        self.next_lane = next_lane;
        self.last_draw_fast = if tex_aliases_active || depth_aliased_rt {
            None
        } else {
            Some(LastDrawFast {
                state_gen: prim.state_gen,
                clut_gen: clut.generation.0,
                prim_type: prim.attrs.prim_type,
                is_sprite_uv: prim.attrs.prim_type == PrimType::Sprite
                    && prim.attrs.textured
                    && use_uv,
                target_rt_h,
                sy1,
                sx0,
                sy0,
                sx1,
                zpsm,
                meta_idx,
                format,
                gouraud,
                use_uv,
                alphas,
            })
        };

        // Flush proactively asynchronously if CLUT pool or run list grows large.
        if self.clut_hashes.len() >= 1024 || self.batch.runs.len() >= 2048 {
            self.submit_batch_async();
        }
        true
    }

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
    ) {
        let read = rect_page_mask(sbp, sbw, spsm, sx, sy, w, h);
        self.sync_gpu_pages_to_cpu(vram, read, true);
    }

    fn on_local_to_local(
        &mut self,
        vram: &mut [u8],
        sbp: u32,
        sbw: u32,
        spsm: Psm,
        sx: u32,
        sy: u32,
        dbp: u32,
        dbw: u32,
        dpsm: Psm,
        dx: u32,
        dy: u32,
        w: u32,
        h: u32,
        _dir_bits: u8,
    ) -> bool {
        if vram.len() < VRAM_LEN || w == 0 || h == 0 {
            return false;
        }
        if let Some((src_p, dst_p, num_pages)) =
            try_local_page_copy(sbp, sbw, spsm, sx, sy, dbp, dbw, dpsm, dx, dy, w, h)
        {
            self.ensure_initial_vram_uploaded(vram);
            self.note_drawn_lines();
            let src_mask = page_range_mask(src_p, num_pages);
            let dst_mask = page_range_mask(dst_p, num_pages);

            // Check whether source pages have GPU-authored data newer than CPU `vram`.
            let mut src_is_gpu_newer = (0..8).any(|i| {
                (src_mask[i] & (self.dirty_rt_pages[i] | self.gpu_overwritten_vram_pages[i])) != 0
            });
            if !src_is_gpu_newer {
                for (&zk, zb) in &self.zb_meta {
                    if zb.dirty_in_vram && zb.drawn_height_1x > 0 {
                        let span = page_span(zk.fbw_blocks, zb.psm, zb.drawn_height_1x);
                        let zmask = page_range_mask(zk.zbp_pages, span);
                        if (0..8).any(|i| (src_mask[i] & zmask[i]) != 0) {
                            src_is_gpu_newer = true;
                            break;
                        }
                    }
                }
            }

            // Sync dirty targets overlapping `src_mask`, plus any dirty target only
            // partially overwritten by `dst_mask` so its untouched pages stay intact
            // in GPU `vram_buf` after `InvalidateRt`.
            let mut sync_mask = src_mask;
            for (&rk, rt) in &self.rt_meta {
                if rt.dirty_in_vram && rt.drawn_height_1x > 0 {
                    let eff_h =
                        if rt.used_height_1x > 0 { rt.used_height_1x } else { rt.height_1x };
                    let full_span = Self::rt_page_span(rk.fbw_blocks, rt.psm, eff_h);
                    let full_mask = page_range_mask(rk.fbp_pages, full_span);
                    let overlaps_dst = (0..8).any(|i| (full_mask[i] & dst_mask[i]) != 0);
                    if overlaps_dst {
                        let drawn_span = page_span(rk.fbw_blocks, rt.psm, rt.drawn_height_1x);
                        let rmask = page_range_mask(rk.fbp_pages, drawn_span);
                        let has_uncovered = (0..8).any(|i| (rmask[i] & !dst_mask[i]) != 0);
                        if has_uncovered {
                            for i in 0..8 {
                                sync_mask[i] |= rmask[i] & !dst_mask[i];
                            }
                        }
                    }
                }
            }
            for (&zk, zb) in &self.zb_meta {
                if zb.dirty_in_vram && zb.drawn_height_1x > 0 {
                    let span = page_span(zk.fbw_blocks, zb.psm, zb.drawn_height_1x);
                    let zmask = page_range_mask(zk.zbp_pages, span);
                    let overlaps_dst = (0..8).any(|i| (zmask[i] & dst_mask[i]) != 0);
                    let has_uncovered = (0..8).any(|i| (zmask[i] & !dst_mask[i]) != 0);
                    if overlaps_dst && has_uncovered {
                        for i in 0..8 {
                            sync_mask[i] |= zmask[i] & !dst_mask[i];
                        }
                    }
                }
            }

            self.sync_dirty_targets(&sync_mask);
            self.next_lane = None;
            self.last_tex0_state = None;
            self.close_open_draw_runs();
            self.invalidate_targets_for_vram_write(&dst_mask, true);
            self.batch.frame_cmds.push(FrameCmd::VramLocalCopy {
                src_off: u64::from(src_p) * 8192,
                dst_off: u64::from(dst_p) * 8192,
                size: u64::from(num_pages) * 8192,
            });
            self.note_vram_pages_written(&dst_mask);

            if src_is_gpu_newer {
                for (dst, src) in self.gpu_overwritten_vram_pages.iter_mut().zip(dst_mask) {
                    *dst |= src;
                }
            } else {
                // Source pages are CPU-identical; mirror the copy into CPU `vram`
                // so CLUT reloads and future CPU reads see the copied bytes without
                // needing any CPU->GPU upload.
                let s_off = (src_p as usize) * 8192;
                let d_off = (dst_p as usize) * 8192;
                let len = (num_pages as usize) * 8192;
                vram.copy_within(s_off..s_off + len, d_off);
                for (dst, src) in self.gpu_overwritten_vram_pages.iter_mut().zip(dst_mask) {
                    *dst &= !src;
                }
            }
            return true;
        }

        // General fallback (sub-rect, overlapping, or format-converting copy):
        // sync any GPU-newer source or destination pages into CPU `vram` first so
        // `exec_local_to_local` operates on fresh pixels.
        let src_mask = rect_page_mask(sbp, sbw, spsm, sx, sy, w, h);
        let dst_mask = rect_page_mask(dbp, dbw, dpsm, dx, dy, w, h);
        let combined = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| src_mask[i] | dst_mask[i]);
        self.sync_gpu_pages_to_cpu(vram, combined, false);
        false
    }

    fn snapshot_vram(&mut self, vram: &[u8]) -> Option<Vec<u8>> {
        self.ensure_initial_vram_uploaded(vram);
        // The worker writes the targets to its VRAM only for the readback, so
        // they stay dirty here.
        let targets = self.dirty_targets(&[u64::MAX; 8]);
        let batch = self.take_batch();
        let (reply, rx) = mpsc::sync_channel(1);
        self.cmd_tx.send(GsCmd::SnapshotVram { batch, targets, reply }).ok()?;
        rx.recv().ok()?
    }

    fn on_load_state(&mut self, vram: &[u8], _clut: &ClutCache) {
        self.drain_pipelined();
        #[cfg(unix)]
        while let Some(rx) = self.pending_dmabuf.pop_front() {
            if let Ok(Ok(Some(frame))) = rx.recv() {
                self.pending_dmabuf_released_ids.push(frame.id);
            }
        }
        self.batch.clear_for_recycle();
        self.clut_hashes.clear();
        self.last_clut_gen = 0;
        self.last_clut_slice_hash = None;
        self.last_tex0_state = None;
        self.last_rt_mark = None;
        self.last_zb_mark = None;
        self.last_meta = None;
        self.last_draw_fast = None;
        self.next_lane = None;
        self.rt_meta.clear();
        self.zb_meta.clear();
        self.open_targets = None;
        self.pending_dirty_rts.clear();
        self.dirty_rt_pages = [0; 8];
        self.cmd_run_cursor = 0;
        self.sampled_vram_pages = [0; 8];
        self.queued_rt_pages = [0; 8];
        self.gpu_overwritten_vram_pages = [0; 8];
        self.tex_frame_index = 1;
        self.page_last_write_frame = [0; 512];
        self.page_hot_until_frame = [0; 512];
        self.hot_vram_pages = [0; 8];
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(GsCmd::LoadState { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
        if vram.len() >= VRAM_LEN {
            self.stage_vram_copy_run(vram, 0, VRAM_LEN / 256);
            self.initial_vram_upload_pending = false;
        } else {
            self.initial_vram_upload_pending = true;
        }
    }

    fn render_display(
        &mut self,
        vram: &[u8],
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
    ) -> Option<(u32, u32)> {
        self.render_display_impl(vram, circuit, interlaced_frame, odd_field, out_rgba, false)
    }

    fn render_display_pipelined(
        &mut self,
        vram: &[u8],
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
    ) -> Option<(u32, u32)> {
        self.render_display_impl(vram, circuit, interlaced_frame, odd_field, out_rgba, true)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Drop for VulkanGsBackend {
    fn drop(&mut self) {
        let _ = self.drain_pending_async();
        // Once this is answered, the thread has given all other batches back.
        let (tx, rx) = mpsc::sync_channel(1);
        let config = self.config;
        let barrier = GsCmd::SetConfig {
            batch: None,
            config,
            #[cfg(unix)]
            reset_shared: false,
            reply: Some(tx),
        };
        if self.cmd_tx.send(barrier).is_ok() {
            let _ = rx.recv();
        }
        let mut batches: Vec<FrameBatch> = self.recycle_rx.try_iter().collect();
        batches.push(std::mem::replace(&mut self.batch, FrameBatch::new()));
        let _ = self.cmd_tx.send(GsCmd::Shutdown { batches });
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Returns `Some((src_page, dst_page, num_pages))` when a `TRXDIR = 2`
/// (Local->Local) transfer copies a contiguous range of whole 8 KiB VRAM pages
/// between non-overlapping page ranges with identical full-coverage pixel
/// storage format, eligible for a zero-stall GPU `vkCmdCopyBuffer`.
#[allow(clippy::too_many_arguments)]
fn try_local_page_copy(
    sbp: u32,
    sbw: u32,
    spsm: Psm,
    sx: u32,
    sy: u32,
    dbp: u32,
    dbw: u32,
    dpsm: Psm,
    dx: u32,
    dy: u32,
    w: u32,
    h: u32,
) -> Option<(u32, u32, u32)> {
    if spsm != dpsm
        || !matches!(
            spsm,
            Psm::Ct32
                | Psm::Z32
                | Psm::Ct16
                | Psm::Ct16S
                | Psm::Z16
                | Psm::Z16S
                | Psm::Ct8
                | Psm::Ct4
        )
    {
        return None;
    }
    if (sbp & 31) != 0 || (dbp & 31) != 0 {
        return None;
    }
    let (pw, ph) = spsm.page_dims();
    if !sx.is_multiple_of(pw)
        || !sy.is_multiple_of(ph)
        || !dx.is_multiple_of(pw)
        || !dy.is_multiple_of(ph)
        || !w.is_multiple_of(pw)
        || !h.is_multiple_of(ph)
    {
        return None;
    }
    if sx + w > 2048 || sy + h > 2048 || dx + w > 2048 || dy + h > 2048 {
        return None;
    }
    let sbw_b = sbw.max(1);
    let dbw_b = dbw.max(1);
    let s_ppr = match spsm {
        Psm::Ct8 | Psm::Ct4 => (sbw_b >> 1).max(1),
        _ => sbw_b,
    };
    let d_ppr = match dpsm {
        Psm::Ct8 | Psm::Ct4 => (dbw_b >> 1).max(1),
        _ => dbw_b,
    };
    let px_cols = w / pw;
    let px_rows = h / ph;
    if px_rows > 1 && !(sx == 0 && dx == 0 && px_cols == s_ppr && s_ppr == d_ppr) {
        return None;
    }
    let num_pages = px_cols * px_rows;
    let src_p = (sbp >> 5) + (sy / ph) * s_ppr + (sx / pw);
    let dst_p = (dbp >> 5) + (dy / ph) * d_ppr + (dx / pw);
    if num_pages == 0 || src_p + num_pages > 512 || dst_p + num_pages > 512 {
        return None;
    }
    // Non-overlapping page ranges (scan order `dir_bits` is irrelevant and
    // Vulkan `vkCmdCopyBuffer` requires non-overlapping src/dst regions).
    if src_p < dst_p + num_pages && dst_p < src_p + num_pages {
        return None;
    }
    Some((src_p, dst_p, num_pages))
}

/// The number of 8 KiB pages from its base that a color or Z target covers.
pub(crate) fn page_span(fbw_blocks: u32, psm: Psm, height_1x: u32) -> u32 {
    let lines = if matches!(psm, Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S) { 64 } else { 32 };
    fbw_blocks.max(1) * height_1x.div_ceil(lines)
}

/// The mask of `span` pages from `start`, cut off at the end of VRAM.
pub(crate) fn page_range_mask(start: u32, span: u32) -> [u64; 8] {
    let mut mask = [0u64; 8];
    for p in start..(start + span).min(512) {
        mask[(p >> 6) as usize] |= 1u64 << (p & 63);
    }
    mask
}

#[inline]
const fn rt_sample_psm_compatible(rt_psm: Psm, tex_psm: Psm) -> bool {
    matches!(
        (rt_psm, tex_psm),
        (Psm::Ct32 | Psm::Ct24, Psm::Ct32 | Psm::Ct24)
            | (Psm::Ct16, Psm::Ct16)
            | (Psm::Ct16S, Psm::Ct16S)
    )
}

/// The texture coordinates at the edges `p0` and `p1` of a sprite's pixels along
/// one axis, from those at its corners `r0_16` and `r1_16` (12.4).
///
/// The GS takes a pixel's texture coordinate at the pixel's integer position
/// (`docs/hw/gs.md`, "Where a pixel is sampled"), and Vulkan half a pixel
/// further, so the coordinates move by half a pixel's step.
#[inline]
fn sprite_tex_axis(r0_16: i32, r1_16: i32, p0: f32, p1: f32, t0: f32, t1: f32) -> (f32, f32) {
    let span = (r1_16 - r0_16) as f32 * (1.0 / 16.0);
    if span <= 0.0 {
        return (t0, t1);
    }
    let r0 = r0_16 as f32 * (1.0 / 16.0);
    let slope = (t1 - t0) / span;
    (t0 + (p0 - r0 - 0.5) * slope, t0 + (p1 - r0 - 0.5) * slope)
}

/// Scales Z to `0.0..=1.0` by a power of two, which `f32` holds exactly for
/// 16-bit and 24-bit Z. 32-bit Z keeps its upper 24 significant bits.
#[inline]
fn normalize_z(z: u32, zpsm: Psm) -> f32 {
    match zpsm {
        Psm::Z16 | Psm::Z16S => ((z & 0xFFFF) as f32) * (1.0 / 65_536.0),
        Psm::Z24 => ((z & 0x00FF_FFFF) as f32) * (1.0 / 16_777_216.0),
        _ => (z as f32) * (1.0 / 4_294_967_296.0),
    }
}

#[inline]
fn vertex_stq(v: Vertex, use_uv: bool) -> [f32; 3] {
    if use_uv {
        [f32::from(v.u) / 16.0, f32::from(v.v) / 16.0, 1.0]
    } else {
        let q = f32::from_bits(v.q_bits);
        [f32::from_bits(v.s_bits), f32::from_bits(v.t_bits), if q == 0.0 { 1.0 } else { q }]
    }
}

/// The format of vertices with this Z and these texture coordinates.
fn vertex_format(zpsm: Psm, use_uv: bool, meta_idx: u32) -> VertexFormat {
    let z_format = match zpsm {
        Psm::Z16 | Psm::Z16S => VTX_Z16,
        Psm::Z24 => VTX_Z24,
        _ => 0,
    };
    VertexFormat { word: meta_idx | z_format | if use_uv { VTX_UV_FIXED } else { 0 }, use_uv }
}

impl FrameBatch {
    #[inline(always)]
    fn push_vertex(&mut self, words: &HwVertex) -> u32 {
        let at = (self.vtx_staging.len() / VTX_WORDS) as u32;
        self.vtx_staging.extend_from_slice(words);
        at
    }

    /// Adds two triangles, `0 1 2` and `0 2 3`.
    fn push_quad(&mut self, corners: &[HwVertex; 4]) {
        let at = corners.each_ref().map(|corner| self.push_vertex(corner));
        self.idx_staging.extend_from_slice(&[at[0], at[1], at[2], at[0], at[2], at[3]]);
    }

    /// [`Self::push_quad`] with position, Z and fog, color and texture coordinates as floats.
    fn push_wide_quad(&mut self, corners: &[([f32; 4], [f32; 4], [f32; 3]); 4], meta_idx: u32) {
        let at = corners.each_ref().map(|(pos, rgba, stq)| {
            let [x, y, z, fog] = pos.map(f32::to_bits);
            let [s, t, q] = stq.map(f32::to_bits);
            let at = self.push_vertex(&[x, y, z, fog, s, t, q, meta_idx | VTX_WIDE]);
            let [r, g, b, a] = rgba.map(f32::to_bits);
            self.push_vertex(&[r, g, b, a, 0, 0, 0, 0]);
            at
        });
        self.idx_staging.extend_from_slice(&[at[0], at[1], at[2], at[0], at[2], at[3]]);
    }
}

#[inline]
pub(crate) fn pack_u32s<const B: usize>(words: &[u32]) -> [u8; B] {
    let mut out = [0u8; B];
    for (i, &w) in words.iter().enumerate() {
        let off = i * 4;
        if off + 4 <= B {
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    out
}

/// What `raster.frag` gives the blend stage as the source color, with `C` from 0
/// to 255 / 128.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum SourceForm {
    /// `Cs`
    Color = 0,
    /// `Cs * C`, rounded down
    Scaled = 1,
    /// `Cs * C`, rounded up, to be subtracted
    ScaledUp = 2,
    /// `Cs + Cs * C`
    PlusScaled = 3,
    /// `Cs - Cs * C`
    MinusScaled = 4,
    /// `C`
    Factor = 5,
    /// `Cs * C`, rounded down, with `C` up to `80h`
    ScaledUpTo80 = 6,
}

/// A blend equation of which the shader works out the source part.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShadedBlend {
    kind: u8,
    source: SourceForm,
    constant: f32,
}

/// The vertex alphas that a run's blend state is right for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlphaRule {
    Any,
    UpTo80,
    Range(u8, u8),
    Is(u8),
}

impl AlphaRule {
    /// The lowest and highest alpha it allows.
    fn range(self) -> (u8, u8) {
        match self {
            Self::Any => (0, 255),
            Self::UpTo80 => (0, 0x80),
            Self::Range(lo, hi) => (lo, hi),
            Self::Is(alpha) => (alpha, alpha),
        }
    }

    /// Raises the minimum allowed alpha to `1` so zero-alpha triangles break out
    /// of the lane and enter the zero-alpha RGB no-op fast path.
    fn exclude_zero(self) -> Self {
        let (lo, hi) = self.range();
        if lo == 0 && hi > 0 { Self::Range(1, hi) } else { self }
    }
}

/// The equations `((A - B) * C >> 7) + D` (ps2tek, "GS Alpha Blending") whose part
/// with `Cs` the shader can work out. `known_c` is `C` if it is the same for the
/// whole primitive.
fn shaded_blend(a: u8, b: u8, c: u8, d: u8, known_c: Option<u8>) -> Option<ShadedBlend> {
    use SourceForm::{Color, Factor, MinusScaled, PlusScaled, Scaled, ScaledUp, ScaledUpTo80};
    let blend = |kind, source| Some(ShadedBlend { kind, source, constant: 1.0 });
    if c == 1 {
        return match (a, b, d) {
            // Cd + Cd*Ad has no factor. Without Cs in it, Cd alone is closest.
            (1, 2, 1) => blend(7, Color),
            // Never above 0
            (2, 0 | 1, 2) => blend(8, Color),
            _ => None,
        };
    }
    // Cd*C is subtracted, with C as the constant or as the shader's alpha.
    let minus_cd = |source| match known_c {
        Some(c) if c <= 0x80 => {
            Some(ShadedBlend { kind: 33, source, constant: f32::from(c) / 128.0 })
        }
        _ if c == 0 => blend(32, source),
        _ => blend(33, source),
    };
    match (a, b, d) {
        (0, 2, 1) => blend(29, Scaled),     // Cd + Cs*C
        (2, 0, 1) => blend(30, ScaledUp),   // Cd - Cs*C
        (0, 2, 2) => blend(0, Scaled),      // Cs*C
        (0, 2, 0) => blend(0, PlusScaled),  // Cs + Cs*C
        (2, 0, 0) => blend(0, MinusScaled), // Cs - Cs*C
        (2, 0 | 1, 2) => blend(8, Color),   // never above 0
        (1, 2, 1) => blend(31, Factor),     // Cd + Cd*C
        (0, 1, 0) => minus_cd(PlusScaled),  // Cs + Cs*C - Cd*C
        (2, 1, 0) => minus_cd(Color),       // Cs - Cd*C
        // Cs*C - Cd*(C - 1), as a factor cannot be negative
        (0, 1, 1) if known_c.is_some_and(|c| c > 0x80) => known_c.map(|c| ShadedBlend {
            kind: 33,
            source: Scaled,
            constant: f32::from(c - 0x80) / 128.0,
        }),
        // Cs*C + Cd*(1 - C). The target rounds to nearest, and adding Cs*C rounded
        // down makes that right on average, where the GS rounds the sum down.
        (0, 1, 1) if c == 0 => blend(34, ScaledUpTo80),
        (0, 1, 1) => known_c.map(|c| ShadedBlend {
            kind: 35,
            source: ScaledUpTo80,
            constant: f32::from(c) / 128.0,
        }),
        _ => None,
    }
}

/// Decodes a PS2 `ALPHA` blend equation `((A - B) * C) >> 7 + D` into
/// `(blend_kind, alpha_scale_src, blend_fix)`.
/// `A, B, D`: `0 = Cs, 1 = Cd, 2 = 0`; `C`: `0 = As, 1 = Ad, 2 = FIX`.
fn decode_ps2_alpha_blend(a: u8, b: u8, c: u8, d: u8, fix: u8) -> (u8, bool, f32) {
    let fix_f = (f32::from(fix) / 128.0).clamp(0.0, 1.0);
    // When A == B, `(A - B) * C == 0` so output is simply `D`.
    if a == b {
        return match d {
            0 => (0, false, 1.0), // opaque Cs
            1 => (7, false, 1.0), // keep Cd
            _ => (8, false, 1.0), // black 0
        };
    }
    match (a, b, c, d) {
        // C = As (source alpha, scaled by 1/128 in raster.frag)
        (0, 1, 0, 1) => (1, true, 1.0),  // Cs*As + Cd*(1-As)
        (0, 2, 0, 1) => (2, true, 1.0),  // Cs*As + Cd
        (2, 0, 0, 1) => (3, true, 1.0),  // Cd - Cs*As
        (1, 0, 0, 0) => (11, true, 1.0), // Cd*As + Cs*(1-As)
        (0, 2, 0, 2) => (12, true, 1.0), // Cs*As
        (2, 1, 0, 1) => (14, true, 1.0), // Cd*(1-As)
        (1, 2, 0, 2) => (16, true, 1.0), // Cd*As
        (1, 2, 0, 0) => (18, true, 1.0), // Cs + Cd*As
        (0, 1, 0, 2) => (20, true, 1.0), // (Cs - Cd)*As
        (1, 0, 0, 2) => (21, true, 1.0), // (Cd - Cs)*As
        // C = FIX (constant alpha `fix / 128.0`)
        (0, 1, 2, 1) => (4, false, fix_f), // Cs*FIX + Cd*(1-FIX)
        (0, 2, 2, 1) => (5, false, fix_f), // Cs*FIX + Cd
        (2, 0, 2, 1) => (9, false, fix_f), // Cd - Cs*FIX
        (0, 2, 2, 2) if fix >= 0x80 => (0, false, 1.0),
        (0, 2, 2, 2) => (13, false, fix_f), // Cs*FIX
        (2, 1, 2, 1) => (15, false, fix_f), // Cd*(1-FIX)
        (1, 2, 2, 2) => (17, false, fix_f), // Cd*FIX
        (1, 2, 2, 0) => (19, false, fix_f), // Cs + Cd*FIX
        (1, 0, 2, 0) => (28, false, fix_f), // Cd*FIX + Cs*(1-FIX)
        (0, 2, 2, 0) if fix == 0 => (0, false, 1.0),
        // C = Ad (destination alpha)
        (0, 1, 1, 1) => (6, false, 1.0),  // Cs*Ad + Cd*(1-Ad)
        (0, 2, 1, 1) => (10, false, 1.0), // Cs*Ad + Cd
        (2, 0, 1, 1) => (22, false, 1.0), // Cd - Cs*Ad
        (2, 1, 1, 1) => (23, false, 1.0), // Cd*(1-Ad)
        (0, 2, 1, 2) => (24, false, 1.0), // Cs*Ad
        (1, 2, 1, 2) => (25, false, 1.0), // Cd*Ad
        (1, 2, 1, 0) => (26, false, 1.0), // Cs + Cd*Ad
        (1, 0, 1, 0) => (27, false, 1.0), // Cd*Ad + Cs*(1-Ad)
        // Fallbacks for rare remaining combinations
        (_, _, 2, 1) => (4, false, fix_f),
        (_, _, 1, 1) => (6, false, 1.0),
        _ => (1, true, 1.0),
    }
}

/// Logical negation of PS2 `TEST.ATST` comparison mode (`0..=7`).
#[inline]
const fn invert_atst(atst: u8) -> u8 {
    match atst & 7 {
        0 => 1, // NEVER <-> ALWAYS
        1 => 0,
        2 => 5, // LESS <-> GEQUAL
        3 => 6, // LEQUAL <-> GREATER
        4 => 7, // EQUAL <-> NOTEQUAL
        5 => 2,
        6 => 3,
        _ => 4,
    }
}

/// Resolves PS2 `TEST` (`ATE`/`ATST`/`AFAIL`) into 1 pass (common path) or
/// 2 exact passes `(ate_discard, atst, depth_write, color_mask)` for `AFAIL = 1/2/3`.
type AlphaPass = (bool, u8, bool, u8);

fn resolve_alpha_test_passes(
    test: TestConfig,
    base_depth_write: bool,
    base_color_mask: u8,
) -> (AlphaPass, Option<AlphaPass>) {
    if !test.ate || test.atst == 1 {
        // ATE disabled or ALWAYS passes.
        return ((false, 1, base_depth_write, base_color_mask), None);
    }
    match test.afail & 3 {
        // 0 = KEEP: discard failing pixels completely.
        0 => ((true, test.atst, base_depth_write, base_color_mask), None),
        // 1 = FB_ONLY: failing pixels write color only (no Z write).
        1 => {
            if test.atst == 0 || !base_depth_write {
                ((false, 1, false, base_color_mask), None)
            } else {
                (
                    (true, test.atst, true, base_color_mask),
                    Some((true, invert_atst(test.atst), false, base_color_mask)),
                )
            }
        }
        // 2 = ZB_ONLY: failing pixels write Z only (no color write).
        2 => {
            if test.atst == 0 {
                ((false, 1, base_depth_write, 0), None)
            } else if !base_depth_write {
                // With Z writes off, ZB_ONLY on fail is equivalent to KEEP.
                ((true, test.atst, false, base_color_mask), None)
            } else {
                (
                    (true, test.atst, true, base_color_mask),
                    Some((true, invert_atst(test.atst), true, 0)),
                )
            }
        }
        // 3 = RGB_ONLY: failing pixels write RGB only (no A write, no Z write).
        _ => {
            let rgb_mask = base_color_mask & 0x07;
            if test.atst == 0 || (!base_depth_write && rgb_mask == base_color_mask) {
                ((false, 1, false, rgb_mask), None)
            } else {
                (
                    (true, test.atst, base_depth_write, base_color_mask),
                    Some((true, invert_atst(test.atst), false, rgb_mask)),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_gs::Gs;
    use ps2_gs::backend::GsDeinterlaceMode;
    use ps2_gs::regs::reg;
    use ps2_types::gif::GsInput;

    #[test]
    fn vulkan_renders_upscaled_triangle_sprite_depth_and_fxaa() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let cfg = GsRenderConfig {
            render_scale: 2,
            fxaa: true,
            anisotropy: 16,
            texture_filter: GsTextureFilter::Bilinear,
            deinterlace: GsDeinterlaceMode::Bob,
        };
        let backend = VulkanGsBackend::new(cfg).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));

        // Configure 640x448 progressive display at FBP=0, FBW=10, ZBP=0x8C.
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x8Cu64, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (2u64 << 17), 0); // ZTE=1, GEQUAL

        // Draw solid blue background sprite (Z=100).
        gs.write_reg(reg::PRIM, 6, 0); // Sprite
        gs.write_reg(reg::RGBAQ, 0x80E0_2010u64, 0); // R=0x10, G=0x20, B=0xE0
        gs.write_reg(reg::XYZ2, 100u64 << 32, 0);
        gs.write_reg(reg::XYZ2, ((640u64 * 16) | ((448u64 * 16) << 16)) | (100u64 << 32), 0);

        // Draw closer red triangle in center (Z=50000).
        gs.write_reg(reg::PRIM, 3, 0); // Triangle
        gs.write_reg(reg::RGBAQ, 0x8010_20F0u64, 0); // R=0xF0, G=0x20, B=0x10
        gs.write_reg(reg::XYZ2, ((320u64 * 16) | ((100u64 * 16) << 16)) | (50_000u64 << 32), 0);
        gs.write_reg(reg::XYZ2, ((440u64 * 16) | ((340u64 * 16) << 16)) | (50_000u64 << 32), 0);
        gs.write_reg(reg::XYZ2, ((200u64 * 16) | ((340u64 * 16) << 16)) | (50_000u64 << 32), 0);

        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (1280, 896), "2x upscaled dimensions");
        assert_eq!(rgba.len(), 1280 * 896 * 4);

        // Corner pixel (20, 20) should be blue background.
        let corner = (20 * 1280 + 20) * 4;
        assert!(
            rgba[corner + 2] > 200 && rgba[corner] < 40,
            "corner pixel: {:?}",
            &rgba[corner..corner + 4]
        );

        // Center pixel (640, 500) should be closer red triangle.
        let center = (500 * 1280 + 640) * 4;
        assert!(
            rgba[center] > 210 && rgba[center + 2] < 40,
            "center pixel: {:?}",
            &rgba[center..center + 4]
        );
    }

    #[test]
    fn ps2_alpha_blend_and_afail_and_rt_page_span_are_exact() {
        // A == B ignores C and outputs D directly.
        assert_eq!(decode_ps2_alpha_blend(2, 2, 0, 0, 0x40), (0, false, 1.0));
        assert_eq!(decode_ps2_alpha_blend(0, 0, 1, 1, 0x80), (7, false, 1.0));
        assert_eq!(decode_ps2_alpha_blend(1, 1, 2, 2, 0x80), (8, false, 1.0));
        // Dst-alpha additive and FIX-subtractive no longer mis-map to lerp.
        assert_eq!(decode_ps2_alpha_blend(0, 2, 1, 1, 0x80), (10, false, 1.0));
        assert_eq!(decode_ps2_alpha_blend(2, 0, 2, 1, 0x40), (9, false, 0.5));
        assert_eq!(decode_ps2_alpha_blend(1, 0, 0, 0, 0x80), (11, true, 1.0));

        // NTSC 640x448 CT32 occupies exactly 140 (0x8C) pages, not 160 (0xA0).
        assert_eq!(VulkanGsBackend::rt_page_span(10, Psm::Ct32, 448), 0x8C);
        assert_eq!(VulkanGsBackend::rt_page_span(10, Psm::Ct32, 512), 0xA0);

        // ATE + AFAIL=1 (FB_ONLY) splits into passing (FB+Z) and failing (FB only) passes.
        let fb_only = TestConfig {
            ate: true,
            atst: 6, // GREATER
            aref: 0,
            afail: 1,
            date: false,
            datm: 0,
            zte: true,
            ztst: 2,
        };
        let (p1, p2) = resolve_alpha_test_passes(fb_only, true, 0x0F);
        assert_eq!(p1, (true, 6, true, 0x0F));
        assert_eq!(p2, Some((true, 3, false, 0x0F)));

        // ATE + AFAIL=2 (ZB_ONLY) splits into passing (FB+Z) and failing (Z only) passes.
        let zb_only = TestConfig { afail: 2, ..fb_only };
        let (p1, p2) = resolve_alpha_test_passes(zb_only, true, 0x0F);
        assert_eq!(p1, (true, 6, true, 0x0F));
        assert_eq!(p2, Some((true, 3, true, 0)));
    }

    #[test]
    fn vulkan_pipelined_async_frames_overlap_and_preserve_order() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x8Cu64, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ALWAYS

        let draw_solid = |gs: &mut Gs, rgba: u64| {
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, rgba, 0);
            gs.write_reg(reg::XYZ2, 100u64 << 32, 0);
            gs.write_reg(reg::XYZ2, ((640u64 * 16) | ((448u64 * 16) << 16)) | (100u64 << 32), 0);
        };

        let mut rgba = Vec::new();
        // Frame 0 (red): priming frame submits async and returns (0, 0).
        draw_solid(&mut gs, 0x8000_00F0u64);
        let dims0 = gs.readout_display_frame_pipelined(&mut rgba);
        assert_eq!(dims0, (0, 0));
        assert!(rgba.is_empty());

        // Frame 1 (green): submits green async and returns Frame 0 (red).
        draw_solid(&mut gs, 0x8000_E000u64);
        let dims1 = gs.readout_display_frame_pipelined(&mut rgba);
        assert_eq!(dims1, (640, 448));
        let px = (100 * 640 + 100) * 4;
        assert!(
            rgba[px] > 210 && rgba[px + 1] < 30 && rgba[px + 2] < 30,
            "expected red: {:?}",
            &rgba[px..px + 4]
        );

        // Frame 2 (blue): submits blue async and returns Frame 1 (green).
        draw_solid(&mut gs, 0x80D0_0000u64);
        let dims2 = gs.readout_display_frame_pipelined(&mut rgba);
        assert_eq!(dims2, (640, 448));
        assert!(
            rgba[px + 1] > 200 && rgba[px] < 30 && rgba[px + 2] < 30,
            "expected green: {:?}",
            &rgba[px..px + 4]
        );

        // Synchronous readout drains in-flight blue cleanly and returns Frame 2 (blue).
        let dims3 = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!(dims3, (640, 448));
        assert!(
            rgba[px + 2] > 180 && rgba[px] < 30 && rgba[px + 1] < 30,
            "expected blue: {:?}",
            &rgba[px..px + 4]
        );
    }

    #[test]
    fn vulkan_adaptive_deinterlace_weaves_static_horizontal_line_without_oscillation() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        // Interlaced FRAME mode (SMODE2 INT=1, FFMD=1), 640x448 display (224-line fields).
        gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x3);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x2);
        gs.set_privileged_reg(ps2_gs::Privileged::Dispfb2, 10u64 << 9);
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display2,
            (3u64 << 23) | (2559u64 << 32) | (447u64 << 44),
        );
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x8Cu64, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (223u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);

        let draw_rect = |gs: &mut Gs, y0: u64, y1: u64, rgba: u64| {
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, rgba, 0);
            gs.write_reg(reg::XYZ2, ((y0 * 16) << 16) | (100u64 << 32), 0);
            gs.write_reg(reg::XYZ2, ((640u64 * 16) | ((y1 * 16) << 16)) | (100u64 << 32), 0);
        };

        // Static scene: a 1px white horizontal line at display row 200 (even field row 100);
        // odd field is pure black. Without raw same-parity field history, adaptive Bob/Weave
        // gets stuck in a feedback loop and oscillates row 200 between 255 and ~0/128.
        let render_static_field = |gs: &mut Gs, odd: bool, out: &mut Vec<u8>| {
            gs.odd_field = odd;
            draw_rect(gs, 0, 224, 0x8000_0000);
            if !odd {
                draw_rect(gs, 100, 101, 0x80FF_FFFF);
            }
            let dims = gs.readout_display_frame_scaled(out);
            assert_eq!(dims, (640, 448));
        };

        let mut f0 = Vec::new();
        let mut f1 = Vec::new();
        let mut f2 = Vec::new();
        let mut f3 = Vec::new();
        let mut f4 = Vec::new();
        render_static_field(&mut gs, false, &mut f0);
        render_static_field(&mut gs, true, &mut f1);
        render_static_field(&mut gs, false, &mut f2);
        render_static_field(&mut gs, true, &mut f3);
        render_static_field(&mut gs, false, &mut f4);

        // Once both raw fields are populated (f2 onward), consecutive even/odd frames must be
        // bit-identical on the sharp static horizontal line (zero bob blur or oscillation).
        let px_at = |buf: &[u8], y: usize| -> u8 { buf[(y * 640 + 320) * 4] };
        assert_eq!(px_at(&f2, 199), 0);
        assert_eq!(px_at(&f2, 200), 255);
        assert_eq!(px_at(&f2, 201), 0);
        assert_eq!(px_at(&f3, 199), 0);
        assert_eq!(px_at(&f3, 200), 255);
        assert_eq!(px_at(&f3, 201), 0);
        assert_eq!(f2, f3);
        assert_eq!(f3, f4);

        // When motion occurs in the odd field (rows 99..101 turn white), same-parity motion
        // detection must switch row 200 from stale even weave to Bob instead of combing.
        let mut f5_motion = Vec::new();
        gs.odd_field = true;
        draw_rect(&mut gs, 0, 224, 0x8000_0000);
        draw_rect(&mut gs, 99, 101, 0x8080_8080);
        let dims = gs.readout_display_frame_scaled(&mut f5_motion);
        assert_eq!(dims, (640, 448));
        assert!(
            (px_at(&f5_motion, 200) as i32 - 128).abs() <= 2,
            "moving region should bob to ~128, got {}",
            px_at(&f5_motion, 200)
        );
    }

    #[test]
    fn vulkan_fast_tri_state_gen_invalidation_and_direct_vram_stage_growth() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let mut backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        // Verify CPU-side `batch.vram_stage` multi-upload appends cleanly without stalling.
        let mut vram = vec![0u8; VRAM_LEN];
        vram[0..256].fill(0xA5);
        vram[256..512].fill(0x5A);
        backend.stage_vram_copy_run(&vram, 0, 1);
        assert_eq!(backend.batch.vram_stage.len(), 64);
        backend.stage_vram_copy_run(&vram, 1, 2);
        assert_eq!(backend.batch.vram_stage.len(), 128);
        assert!(backend.batch.vram_stage[..64].iter().all(|&w| w == 0xA5A5_A5A5));
        assert!(backend.batch.vram_stage[64..].iter().all(|&w| w == 0x5A5A_5A5A));
        backend.batch.vram_stage.clear();
        backend.batch.frame_cmds.clear();

        // Verify that a lane is used on identical state_gen/clut_gen and misses when
        // state_gen, clut_gen, or dirty VRAM flags change.
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x8Cu64, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (223u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);
        gs.write_reg(reg::PRIM, 3, 0); // Triangle
        gs.write_reg(reg::RGBAQ, 0x8000_00FF, 0);
        // Triangle 1 opens a lane, and triangle 2 goes to it.
        for _ in 0..2 {
            gs.write_reg(reg::XYZ2, (10u64 * 16) | ((10u64 * 16) << 16) | (100u64 << 32), 0);
            gs.write_reg(reg::XYZ2, (40u64 * 16) | ((10u64 * 16) << 16) | (100u64 << 32), 0);
            gs.write_reg(reg::XYZ2, (10u64 * 16) | ((40u64 * 16) << 16) | (100u64 << 32), 0);
        }
        // Changing `SCISSOR_1` bumps `state_gen`, forcing `on_draw` and a second DrawRun.
        gs.write_reg(reg::SCISSOR_1, (319u64 << 16) | (223u64 << 48), 0);
        gs.write_reg(reg::XYZ2, (10u64 * 16) | ((10u64 * 16) << 16) | (100u64 << 32), 0);
        gs.write_reg(reg::XYZ2, (40u64 * 16) | ((10u64 * 16) << 16) | (100u64 << 32), 0);
        gs.write_reg(reg::XYZ2, (10u64 * 16) | ((40u64 * 16) << 16) | (100u64 << 32), 0);

        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        assert_eq!(vk.batch.runs.len(), 2, "SCISSOR change must break fast-tri coalescing");
        assert_eq!(vk.batch.runs[0].index_count, 6);
        assert_eq!(vk.batch.runs[1].index_count, 3);
        assert_eq!(vk.batch.runs[1].scissor_1x, [0, 0, 319, 223]);
    }

    /// The vertices and triangles queued for a primitive of type `prim` whose vertices are
    /// kicked at `(10 * i, 10 * (i % 2))`, without drawing where `skipped` says so.
    fn queued(prim: u64, count: u64, skipped: &[u64]) -> Option<(Vec<HwVertex>, Vec<[u32; 3]>)> {
        let backend = VulkanGsBackend::new(GsRenderConfig::default()).ok()?;
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x8Cu64, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (223u64 << 48), 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);
        gs.write_reg(reg::PRIM, prim, 0);
        for i in 0..count {
            gs.write_reg(reg::RGBAQ, 0x8000_0000 + i, 0);
            let kick = if skipped.contains(&i) { reg::XYZ3 } else { reg::XYZ2 };
            gs.write_reg(kick, (160 * i) | ((160 * (i % 2)) << 16) | (i << 32), 0);
        }
        let backend = gs.backend_mut()?.as_any_mut().downcast_mut::<VulkanGsBackend>()?;
        let batch = &backend.batch;
        Some((
            batch.vtx_staging.as_chunks::<VTX_WORDS>().0.to_vec(),
            batch.idx_staging.as_chunks::<3>().0.to_vec(),
        ))
    }

    /// The Z of each corner, which [`queued`] makes the number of the vertex.
    fn corners((vertices, triangles): &(Vec<HwVertex>, Vec<[u32; 3]>)) -> Vec<[u32; 3]> {
        triangles.iter().map(|t| t.map(|at| vertices[at as usize][2])).collect()
    }

    #[test]
    fn no_state_builds_a_pipeline_in_play_and_every_level_draws_the_same() {
        use crate::vulkan::FULL_DYNAMIC_VARIANTS;
        use DynamicStateLevel::{Baseline, DepthDynamic, FullDynamic};

        // Part 1: FullDynamic must prewarm all specialized variants and compile ZERO
        // pipelines in play across all 81 ALPHA equations x 16 color masks x Z/AFAIL states.
        let Ok(full) =
            VulkanGsBackend::with_dynamic_state(None, FullDynamic, GsRenderConfig::default())
        else {
            return;
        };
        if full.dynamic_state_level() == FullDynamic {
            assert_eq!(full.compiled_gfx_pipelines(), FULL_DYNAMIC_VARIANTS);
            let mut gs = Gs::new();
            gs.set_backend(Some(Box::new(full)));
            gs.write_reg(reg::ZBUF_1, 0x8C, 0);
            gs.write_reg(reg::SCISSOR_1, (639 << 16) | (447 << 48), 0);
            for i in 0..81u64 * 16 {
                let (abcd, k) = (i % 81, i / 81);
                let alpha =
                    (abcd % 3) | (abcd / 3 % 3) << 2 | (abcd / 9 % 3) << 4 | (abcd / 27) << 6;
                gs.write_reg(reg::ALPHA_1, alpha | ((i * 37 % 256) << 32), 0);
                let mask = [0xFF, 0xFF00, 0xFF_0000, 0xFF00_0000u64];
                let mask: u64 = (0..4).filter(|bit| k >> bit & 1 != 0).map(|bit| mask[bit]).sum();
                gs.write_reg(reg::FRAME_1, (10 << 16) | (mask << 32), 0);
                let (ztst, afail) = (i / 3 % 4, i / 5 % 4);
                let test = 1 | (5 << 1) | (0x60 << 4) | (afail << 12) | (1 << 16) | (ztst << 17);
                gs.write_reg(reg::TEST_1, test, 0);
                gs.write_reg(reg::ZBUF_1, 0x8C | ((i / 7 % 2) << 32), 0);
                gs.write_reg(reg::PRIM, 6 | (1 << 6), 0);
                gs.write_reg(reg::RGBAQ, (i * 0x0123_4567) & 0xFFFF_FFFF, 0);
                let (x, y) = (i * 13 % 600, i * 29 % 400);
                gs.write_reg(reg::XYZ2, (x << 4) | (y << 20), 0);
                gs.write_reg(reg::XYZ2, ((x + 40) << 4) | ((y + 40) << 20) | ((i % 9) << 40), 0);
            }
            let mut rgba = Vec::new();
            gs.readout_display_frame_scaled(&mut rgba);
            assert!(rgba.iter().any(|&c| c != 0 && c != 255));
            let backend = gs.backend_mut().unwrap().as_any_mut();
            let backend = backend.downcast_mut::<VulkanGsBackend>().unwrap();
            assert_eq!(
                backend.compiled_gfx_pipelines(),
                FULL_DYNAMIC_VARIANTS,
                "FullDynamic built a pipeline in play"
            );
        }

        // Part 2: Every dynamic-state tier (FullDynamic, DepthDynamic, Baseline) must
        // render identically across representative blend, color-mask, Z-test, Z-write,
        // and AFAIL states, and never recompile cached states on a second pass.
        let cases: [(u64, u64, u64, u64, u64); 16] = [
            // (alpha, fbmask, ztst, afail, zmsk)
            (0x44, 0x0000_0000, 1, 0, 0), // standard alpha blend, ALWAYS, full RGBA
            (0x48, 0x0000_0000, 2, 0, 0), // additive Cs*As + Cd, GEQUAL
            (0x42, 0x0000_0000, 2, 0, 1), // subtractive Cd - Cs*As, ZMSK=1
            (0x64 | (0x50 << 32), 0x0000_0000, 3, 0, 0), // fixed-alpha blend, GREATER
            (0x44, 0xFF00_0000, 2, 1, 0), // RGB-only mask, AFAIL=FB_ONLY
            (0x44, 0x00FF_FFFF, 2, 2, 0), // A-only mask, AFAIL=ZB_ONLY
            (0x44, 0x00FF_00FF, 2, 3, 0), // partial G+A mask, AFAIL=RGB_ONLY
            (0x44, 0xFFFF_FFFF, 2, 0, 0), // color_mask == 0 (depth-only)
            (0x44, 0x0000_0000, 0, 0, 0), // ZTST=NEVER
            (0x54, 0x0000_0000, 2, 0, 0), // dst-alpha factor Ad
            (0x68 | (0x80 << 32), 0x0000_0000, 2, 1, 1), // additive FIX
            (0x62 | (0x60 << 32), 0x0000_0000, 2, 0, 0), // subtractive FIX
            (0x08, 0x0000_0000, 2, 0, 0), // Cs + Cs*As
            (0x02, 0x0000_0000, 2, 0, 0), // Cs - Cs*As
            (0x49, 0x0000_0000, 2, 0, 0), // Cd*As + Cd
            (0x82, 0x0000_0000, 2, 0, 0), // clamp-to-zero blend
        ];
        let mut pictures = Vec::new();
        for (level, prewarmed) in
            [(FullDynamic, FULL_DYNAMIC_VARIANTS), (DepthDynamic, 6), (Baseline, 24)]
        {
            let Ok(backend) =
                VulkanGsBackend::with_dynamic_state(None, level, GsRenderConfig::default())
            else {
                return;
            };
            if backend.dynamic_state_level() != level {
                continue;
            }
            assert_eq!(
                backend.compiled_gfx_pipelines(),
                prewarmed,
                "{level:?} prewarm pipeline count"
            );
            let mut gs = Gs::new();
            gs.set_backend(Some(Box::new(backend)));
            gs.write_reg(reg::ZBUF_1, 0x8C, 0);
            gs.write_reg(reg::SCISSOR_1, (639 << 16) | (447 << 48), 0);
            let draw_cases = |gs: &mut Gs| {
                for (i, &(alpha, mask, ztst, afail, zmsk)) in cases.iter().enumerate() {
                    let i = i as u64;
                    gs.write_reg(reg::ALPHA_1, alpha, 0);
                    gs.write_reg(reg::FRAME_1, (10 << 16) | (mask << 32), 0);
                    let test =
                        1 | (5 << 1) | (0x60 << 4) | (afail << 12) | (1 << 16) | (ztst << 17);
                    gs.write_reg(reg::TEST_1, test, 0);
                    gs.write_reg(reg::ZBUF_1, 0x8C | (zmsk << 32), 0);
                    gs.write_reg(reg::PRIM, 6 | (1 << 6), 0);
                    gs.write_reg(reg::RGBAQ, ((i + 1) * 0x0123_4567) & 0xFFFF_FFFF, 0);
                    let (x, y) = (i * 32 % 560, i * 20 % 360);
                    gs.write_reg(reg::XYZ2, (x << 4) | (y << 20), 0);
                    gs.write_reg(
                        reg::XYZ2,
                        ((x + 64) << 4) | ((y + 64) << 20) | (((i % 5) + 1) << 40),
                        0,
                    );
                }
            };
            draw_cases(&mut gs);
            let mut rgba = Vec::new();
            gs.readout_display_frame_scaled(&mut rgba);
            let after_pass1 = gs
                .backend_mut()
                .unwrap()
                .as_any_mut()
                .downcast_mut::<VulkanGsBackend>()
                .unwrap()
                .compiled_gfx_pipelines();
            if level == FullDynamic {
                assert_eq!(after_pass1, FULL_DYNAMIC_VARIANTS);
            }
            // Second pass over the exact same states must hit cached pipelines only.
            draw_cases(&mut gs);
            let mut rgba2 = Vec::new();
            gs.readout_display_frame_scaled(&mut rgba2);
            let after_pass2 = gs
                .backend_mut()
                .unwrap()
                .as_any_mut()
                .downcast_mut::<VulkanGsBackend>()
                .unwrap()
                .compiled_gfx_pipelines();
            assert_eq!(after_pass2, after_pass1, "{level:?} recompiled a pipeline on repeat pass");
            pictures.push((level, rgba));
        }
        for (level, picture) in &pictures {
            assert!(picture.iter().any(|&c| c != 0 && c != 255));
            assert!(*picture == pictures[0].1, "{level:?}");
        }
    }

    #[test]
    fn strips_and_fans_have_each_vertex_once() {
        const GOURAUD: u64 = 1 << 3;
        let Some(strip) = queued(4 | GOURAUD, 6, &[]) else { return };
        assert_eq!(strip.0.len(), 6);
        assert_eq!(corners(&strip), [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]);

        let fan = queued(5 | GOURAUD, 5, &[]).unwrap();
        assert_eq!(fan.0.len(), 5);
        assert_eq!(corners(&fan), [[0, 1, 2], [0, 2, 3], [0, 3, 4]]);

        // A vertex of XYZ3 draws nothing, but the triangles after it have it.
        let gap = queued(4 | GOURAUD, 7, &[3, 4]).unwrap();
        assert_eq!(corners(&gap), [[0, 1, 2], [3, 4, 5], [4, 5, 6]]);
        assert_eq!(gap.0.len(), 7);

        // With flat shading a triangle's corners have the color of its last vertex.
        let flat = queued(4, 4, &[]).unwrap();
        assert_eq!(corners(&flat), [[0, 1, 2], [1, 2, 3]]);
        assert_eq!(flat.0.iter().map(|v| v[3] & 0xFF).collect::<Vec<_>>(), [2, 2, 2, 3, 3, 3]);
    }

    #[test]
    fn sprite_texture_coordinates_are_taken_at_integer_pixels() {
        // Vulkan samples pixel `x` at `x + 0.5`.
        let at =
            |(l, r): (f32, f32), p0: f32, p1: f32, x: f32| l + (r - l) * (x + 0.5 - p0) / (p1 - p0);
        // XY 64.0..127.5 with UV 64.5..128.0 puts texel centers on pixels.
        let uv = sprite_tex_axis(64 * 16, 127 * 16 + 8, 64.0, 128.0, 64.5, 128.0);
        for x in [64.0, 65.0, 100.0, 127.0] {
            assert!((at(uv, 64.0, 128.0, x) - (x + 0.5)).abs() < 1e-3);
        }
        // XY 7.5..15.5 with V 16..32 puts both lines of a pair on one pixel.
        let uv = sprite_tex_axis(7 * 16 + 8, 15 * 16 + 8, 8.0, 16.0, 16.0, 32.0);
        assert!((uv.0 - 16.0).abs() < 1e-5 && (uv.1 - 32.0).abs() < 1e-5);
        // A sprite that starts between two pixels keeps its slope.
        let uv = sprite_tex_axis(10 * 16 + 4, 20 * 16 + 4, 11.0, 21.0, 0.0, 20.0);
        assert!((at(uv, 11.0, 21.0, 11.0) - 1.5).abs() < 1e-3);
    }

    #[test]
    fn vulkan_direct_rt_sampling_preserves_4x_detail_without_vram_downsample() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let cfg = GsRenderConfig {
            render_scale: 4,
            fxaa: false,
            anisotropy: 1,
            texture_filter: GsTextureFilter::Native,
            deinterlace: GsDeinterlaceMode::Bob,
        };
        let backend = VulkanGsBackend::new(cfg).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));

        // Display FBP=0x8C (640x448 progressive, CT24).
        gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x0);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x2);
        gs.set_privileged_reg(
            ps2_gs::Privileged::Dispfb2,
            0x8Cu64 | (10u64 << 9) | ((Psm::Ct24 as u64) << 15),
        );
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display2,
            (3u64 << 23) | (2559u64 << 32) | (447u64 << 44),
        );

        // Pass 1: Render a crisp 4x diagonal red triangle onto black in FBP=0 (CT32, 640x448).
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0xD2, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);
        // Clear FBP=0 black.
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_0000, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16), 0);
        // Draw red diagonal triangle: (100,100) -> (200,100) -> (200,200).
        gs.write_reg(reg::PRIM, 3, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_00FF, 0);
        gs.write_reg(reg::XYZ2, (100u64 * 16) | ((100u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (200u64 * 16) | ((100u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (200u64 * 16) | ((200u64 * 16) << 16), 0);

        // Pass 2: Copy FBP=0 -> FBP=0x8C (CT24) via textured UV sprite sampling TBP0=0 as CT24.
        gs.write_reg(reg::FRAME_1, 0x8Cu64 | (10u64 << 16) | ((Psm::Ct24 as u64) << 24), 0);
        // TEX0: TBP0=0, TBW=10, PSM=CT24, TW=10(1024), TH=9(512), TFCC=DECAL(1)
        let tex0 = (10u64 << 14)
            | ((Psm::Ct24 as u64) << 20)
            | (10u64 << 26)
            | (9u64 << 30)
            | (1u64 << 35);
        gs.write_reg(reg::TEX0_1, tex0, 0);
        gs.write_reg(reg::TEX1_1, 0, 0); // nearest
        gs.write_reg(reg::TEXA, 0x80u64, 0);
        gs.write_reg(reg::CLAMP_1, 2 | (2 << 2) | (639u64 << 14) | (447u64 << 34), 0);
        // PRIM: Sprite(6), TME=1 (bit 4), FST/UV=1 (bit 8)
        gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
        gs.write_reg(reg::RGBAQ, 0x8080_8080, 0);
        gs.write_reg(reg::UV, 8 | (8 << 16), 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::UV, (640u64 * 16) | ((448u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (639u64 * 16 + 8) | ((447u64 * 16 + 8) << 16), 0);

        // Verify direct RT sampling skipped 1x `SyncRtToVram` and bound RT0 directly.
        {
            let vk = gs
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            assert!(
                !vk.batch.frame_cmds.iter().any(|c| matches!(c, FrameCmd::SyncRtToVram { .. })),
                "compatible RT-to-RT draw must not schedule 1x SyncRtToVram downsample"
            );
            let copy_run = vk.batch.runs.last().expect("copy run");
            assert_eq!(
                copy_run.sampled_rt,
                Some(RtKey { fbp_pages: 0, fbw_blocks: 10 }),
                "copy run must sample source RT directly"
            );
        }

        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (2560, 1792));

        // Along diagonal x == y at 1x cell (150, 150) -> 4x block [600..604, 600..604]:
        // upper-right subpixel (603, 600) must be bright red while lower-left subpixel (600, 603)
        // must remain black, proving 4x subpixel detail survived RT-to-RT sampling.
        let hi_idx = (600 * 2560 + 603) * 4;
        let lo_idx = (603 * 2560 + 600) * 4;
        assert!(
            rgba[hi_idx] > 230 && rgba[lo_idx] < 20,
            "expected sharp 4x diagonal inside 1x cell: hi={:?}, lo={:?}",
            &rgba[hi_idx..hi_idx + 4],
            &rgba[lo_idx..lo_idx + 4]
        );
    }

    #[test]
    fn vulkan_upscaled_interlaced_deinterlace_is_monotonic_without_sawtooth_or_ghosting() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let cfg = GsRenderConfig {
            render_scale: 4,
            fxaa: false,
            anisotropy: 1,
            texture_filter: GsTextureFilter::Native,
            deinterlace: GsDeinterlaceMode::Bob,
        };
        let backend = VulkanGsBackend::new(cfg).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x3);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x2);
        gs.set_privileged_reg(ps2_gs::Privileged::Dispfb2, 10u64 << 9);
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display2,
            (3u64 << 23) | (2559u64 << 32) | (447u64 << 44),
        );
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (223u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        // Draw a smooth vertical Gouraud gradient from 0 at y=0 to 240 at y=224 across 3 fields.
        let mut out = Vec::new();
        for f in 0..3 {
            gs.odd_field = (f & 1) != 0;
            // PRIM: TriangleStrip(4) with IIP=1 (bit 3, Gouraud)
            gs.write_reg(reg::PRIM, 4 | (1 << 3), 0);
            gs.write_reg(reg::RGBAQ, 0x8000_0000, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::RGBAQ, 0x8000_0000, 0);
            gs.write_reg(reg::XYZ2, 640u64 * 16, 0);
            gs.write_reg(reg::RGBAQ, 0x80F0_F0F0, 0);
            gs.write_reg(reg::XYZ2, (224u64 * 16) << 16, 0);
            gs.write_reg(reg::RGBAQ, 0x80F0_F0F0, 0);
            gs.write_reg(reg::XYZ2, (640u64 * 16) | ((224u64 * 16) << 16), 0);
            let dims = gs.readout_display_frame_scaled(&mut out);
            assert_eq!(dims, (2560, 1792));
        }

        // Verify central column is monotonically non-decreasing (no 4px sawtooth inversions).
        let mut prev = out[(16 * 2560 + 1280) * 4];
        for y in 17..1776 {
            let cur = out[(y * 2560 + 1280) * 4];
            assert!(
                cur + 1 >= prev,
                "4x deinterlaced gradient inverted at y={y}: prev={prev}, cur={cur}"
            );
            prev = cur;
        }

        // Verify 1-field transient motion rejection (zero 50% ghosting when an object appears
        // on `prev_opp` only and disappears on `curr`, leaving `curr == prev_same == black`).
        let draw_solid = |gs: &mut Gs, y0: u64, y1: u64, rgba: u64| {
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, rgba, 0);
            gs.write_reg(reg::XYZ2, (y0 * 16) << 16, 0);
            gs.write_reg(reg::XYZ2, (640u64 * 16) | ((y1 * 16) << 16), 0);
        };
        // Even field (prev_same): all black.
        gs.odd_field = false;
        draw_solid(&mut gs, 0, 224, 0x8000_0000);
        gs.readout_display_frame_scaled(&mut out);
        // Odd field (prev_opp): bright white band in center.
        gs.odd_field = true;
        draw_solid(&mut gs, 0, 224, 0x8000_0000);
        draw_solid(&mut gs, 80, 140, 0x80FF_FFFF);
        gs.readout_display_frame_scaled(&mut out);
        // Next even field (curr): all black again -> center must be pure black (zero ghosting).
        gs.odd_field = false;
        draw_solid(&mut gs, 0, 224, 0x8000_0000);
        gs.readout_display_frame_scaled(&mut out);
        let ghost_px = out[(880 * 2560 + 1280) * 4];
        assert!(
            ghost_px <= 2,
            "1-field transient object must not ghost onto next black field, got {ghost_px}"
        );
    }

    #[test]
    fn a_readback_of_memory_without_a_target_does_not_wait_for_the_gpu() {
        let Some((_, mut gs)) = software_and_vulkan() else {
            return;
        };
        let page = 300;
        for word in gs.vram[page * 8192..][..8192].as_chunks_mut::<4>().0 {
            *word = 0x1234_5678u32.to_le_bytes();
        }
        draw_flat_sprites(&mut gs, Psm::Ct32, Psm::Z24, &[([0, 0, 64, 64], 0, 1)]);
        let read = |gs: &mut Gs, page: u64| {
            gs.write_reg(reg::BITBLTBUF, (page * 32) | 10 << 16, 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 8 | (8 << 32), 0);
            gs.write_reg(reg::TRXDIR, 1, 0);
            let waits = {
                let vk: &mut VulkanGsBackend =
                    gs.backend_mut().unwrap().as_any_mut().downcast_mut().unwrap();
                vk.batch.is_empty()
            };
            (waits, gs.vram[page as usize * 8192..][..4].to_vec())
        };
        assert_eq!(read(&mut gs, page as u64), (false, 0x1234_5678u32.to_le_bytes().to_vec()));
        // The target itself is drawn first, its color and its Z.
        assert!(read(&mut gs, 0).0);
        draw_flat_sprites(&mut gs, Psm::Ct32, Psm::Z24, &[([0, 0, 64, 64], 0, 2)]);
        assert!(read(&mut gs, 140).0);
    }

    /// Reads all pixels of 32 bits in the 640x64 at the top of a buffer.
    fn read_top(gs: &mut Gs, block: u64, psm: Psm, lines: std::ops::Range<u64>) -> Vec<u32> {
        gs.write_reg(reg::BITBLTBUF, block | 10 << 16 | (psm as u64) << 24, 0);
        gs.write_reg(reg::TRXPOS, lines.start << 16, 0);
        gs.write_reg(reg::TRXREG, 640 | (lines.end - lines.start) << 32, 0);
        gs.write_reg(reg::TRXDIR, 1, 0);
        lines
            .flat_map(|y| (0..640).map(move |x| (x, y as u32)))
            .map(|(x, y)| ps2_gs::vram::read_pixel_raw(&gs.vram, block as u32, 10, psm, x, y))
            .collect()
    }

    #[test]
    fn a_readback_of_color_or_z_gives_what_was_drawn() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        let mut read = [&mut software, &mut vulkan].map(|gs| {
            let mut all = Vec::new();
            for round in 0..3u32 {
                gs.write_reg(reg::RGBAQ, 0x8018_4080 + u64::from(round), 0);
                let z = 0x12_3400 * (round + 1);
                let sprites = [([0, 0, 640, 448], 0, 5 + round), ([24, 8, 200, 50], 0, z)];
                draw_flat_sprites(gs, Psm::Ct32, Psm::Z32, &sprites);
                all.push(read_top(gs, 140 * 32, Psm::Z32, 0..8));
                // Parts of the buffer that the first readback did not ask for.
                all.push(read_top(gs, 140 * 32, Psm::Z32, 32..64));
                all.push(read_top(gs, 140 * 32, Psm::Z32, 400..440));
                all.push(read_top(gs, 0, Psm::Ct32, 0..64));
            }
            all
        });
        let (vulkan, software) = (read[1].split_off(0), read[0].split_off(0));
        for (i, (vulkan, software)) in vulkan.iter().zip(&software).enumerate() {
            assert!(vulkan == software, "readback {i} differs");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_shared_picture_survives_all_but_a_change_of_size() {
        fn vk(gs: &mut Gs) -> &mut VulkanGsBackend {
            gs.backend_mut().unwrap().as_any_mut().downcast_mut().unwrap()
        }
        // What happens between two fields, and in how many the host gets a picture.
        type Event = (&'static str, fn(&mut Gs));
        let between: [Event; 4] = [
            ("a readback of VRAM", |gs| {
                draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &[([0, 0, 8, 8], 0, 1)]);
                gs.write_reg(reg::BITBLTBUF, 10 << 16, 0);
                gs.write_reg(reg::TRXPOS, 0, 0);
                gs.write_reg(reg::TRXREG, 8 | (8 << 32), 0);
                gs.write_reg(reg::TRXDIR, 1, 0);
            }),
            ("a screenshot", |gs| {
                let (w, h) = gs.readout_display_frame_scaled(&mut Vec::new());
                assert!(w > 0 && h > 0);
            }),
            ("a loaded state", |gs| {
                let (vram, clut) = (gs.vram.clone(), gs.clut.clone());
                vk(gs).on_load_state(&vram, &clut);
            }),
            ("a saved state", |gs| {
                let vram = gs.vram.clone();
                assert!(vk(gs).snapshot_vram(&vram).is_some());
            }),
        ];
        for (what, happens) in between {
            let Some((_, mut gs)) = software_and_vulkan() else {
                return;
            };
            if !vk(&mut gs).supports_sharing() {
                return;
            }
            let mut shown = 0;
            // One field to start, and one for each of the four buffers.
            for field in 0..5u64 {
                gs.write_reg(reg::RGBAQ, 0x8000_0000 + field, 0);
                draw_flat_sprites(&mut gs, Psm::Ct32, Psm::Z24, &[([0, 0, 64, 64], 0, 1)]);
                let (circuit, interlaced, odd) = gs.prepare_display_backend();
                let picture = vk(&mut gs).render_display_shared(circuit, interlaced, odd).unwrap();
                shown += u32::from(picture.is_some());
                happens(&mut gs);
            }
            assert_eq!(shown, 4, "{what}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn vulkan_dmabuf_ring_exports_frames_and_recycles_slots() {
        use std::os::fd::AsRawFd;
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let cfg = GsRenderConfig {
            render_scale: 2,
            fxaa: false,
            anisotropy: 1,
            texture_filter: GsTextureFilter::Native,
            deinterlace: GsDeinterlaceMode::Bob,
        };
        let backend = VulkanGsBackend::new(cfg).expect("init VulkanGsBackend");
        if !backend.supports_dmabuf() {
            return;
        }
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);

        let (circuit, interlaced, odd) = gs.prepare_display_backend();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");

        // First call primes the 1-frame-late pipeline; next 6 calls deliver valid DMA-BUF
        // frames and cleanly recycle slots once released.
        assert!(vk.render_display_dmabuf(circuit, interlaced, odd).unwrap().is_none());
        let mut seen_ids = Vec::new();
        for _ in 0..6 {
            let frame = vk
                .render_display_dmabuf(circuit, interlaced, odd)
                .expect("dmabuf render")
                .expect("pipelined dmabuf frame");
            assert!(frame.id > 0);
            assert!(frame.fd.as_raw_fd() >= 0);
            assert_eq!(frame.size, (1280, 896));
            assert_eq!(frame.stride % 256, 0);
            seen_ids.push(frame.id);
            vk.mark_dmabuf_released(frame.id);
        }
        // Verify ring cycles through multiple slots without stalling.
        assert!(seen_ids.iter().collect::<std::collections::HashSet<_>>().len() >= 2);
        vk.disable_dmabuf();
    }

    #[cfg(unix)]
    #[test]
    fn vulkan_shared_ring_exports_buffers_enforces_backpressure_and_grows_on_scale_change() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let cfg = GsRenderConfig {
            render_scale: 1,
            fxaa: false,
            anisotropy: 1,
            texture_filter: GsTextureFilter::Native,
            deinterlace: GsDeinterlaceMode::Bob,
        };
        let backend = VulkanGsBackend::new(cfg).expect("init VulkanGsBackend");
        if !backend.supports_sharing() {
            return;
        }
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);

        let (circuit, interlaced, odd) = gs.prepare_display_backend();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");

        // Priming frame submits async onto the GS worker thread and returns Ok(None).
        let prime = vk.render_display_shared(circuit, interlaced, odd).expect("shared prime");
        assert!(prime.is_none(), "priming frame must return Ok(None) while GS thread runs");

        // Next call returns Frame 0's 4 exported dedicated buffers and renders into slot 0.
        let p0 = vk
            .render_display_shared(circuit, interlaced, odd)
            .expect("shared frame 0")
            .expect("slot 0 available");
        assert_eq!(p0.new_buffers.len(), 4);
        let ids_1x: Vec<u32> = p0.new_buffers.iter().map(|b| b.id).collect();
        assert_eq!(p0.frame.id, ids_1x[0]);
        assert_eq!(p0.frame.size, (640, 448));
        assert_eq!(p0.frame.stride, 640 * 4);
        for b in &p0.new_buffers {
            assert!(b.dedicated);
            assert!(b.size >= 640 * 448 * 4);
            assert!(b.allocation >= b.size);
        }

        // Subsequent calls return slots 1, 2, and 3 with no reallocation.
        for expected_id in &ids_1x[1..] {
            let p = vk
                .render_display_shared(circuit, interlaced, odd)
                .expect("shared frame")
                .expect("free slot available");
            assert!(p.new_buffers.is_empty());
            assert_eq!(p.frame.id, *expected_id);
        }

        // All 4 slots are now held/queued by host: next call returns Ok(None)
        // instead of overwriting a busy slot or waiting on an unsignaled semaphore.
        let p4 = vk.render_display_shared(circuit, interlaced, odd).expect("backpressure ok");
        assert!(p4.is_none(), "expected backpressure None when all 4 slots are busy");

        // Stale release IDs are ignored safely.
        vk.mark_shared_released(99_999);
        assert!(
            vk.render_display_shared(circuit, interlaced, odd)
                .expect("still backpressured")
                .is_none()
        );

        // Scaling up 1x -> 2x drains pending work and reallocates the ring with 4 larger buffers.
        let mut cfg_2x = cfg;
        cfg_2x.render_scale = 2;
        vk.set_config(cfg_2x);
        let prime_2x = vk.render_display_shared(circuit, interlaced, odd).expect("shared 2x prime");
        assert!(prime_2x.is_none());
        let p_2x = vk
            .render_display_shared(circuit, interlaced, odd)
            .expect("shared 2x frame")
            .expect("fresh 2x slot 0 available");
        assert_eq!(p_2x.new_buffers.len(), 4);
        assert_eq!(p_2x.frame.size, (1280, 896));
        assert_eq!(p_2x.frame.stride, 1280 * 4);
        let ids_2x: Vec<u32> = p_2x.new_buffers.iter().map(|b| b.id).collect();
        assert!(!ids_1x.contains(&p_2x.frame.id));
        assert!(p_2x.new_buffers[0].size >= 1280 * 896 * 4);

        // Scaling back down 2x -> 1x while a 2x shared frame is still pending must
        // reset the ring so no slot or signaled semaphore is leaked, and non-scale
        // config updates must not require allocating extra FrameBatches.
        vk.set_config(cfg);
        let mut cfg_fxaa = cfg;
        cfg_fxaa.fxaa = true;
        vk.set_config(cfg_fxaa);
        let prime_down =
            vk.render_display_shared(circuit, interlaced, odd).expect("shared downscale prime");
        assert!(prime_down.is_none());
        let p_down = vk
            .render_display_shared(circuit, interlaced, odd)
            .expect("shared downscale frame")
            .expect("fresh 1x slot 0 available after 2x -> 1x downscale");
        assert_eq!(p_down.new_buffers.len(), 4);
        assert_eq!(p_down.frame.size, (640, 448));
        assert!(!ids_2x.contains(&p_down.frame.id));

        vk.disable_sharing();
    }

    #[test]
    fn vulkan_depth_alias_ignores_overscissored_adjacent_color_rt_and_syncs_exact_alias() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));

        // Case 1: Color RT at FBP=0x8C (140, Ct32, FBW=10) with scissor sy1=511 (160 pages ->
        // 140..300) adjacent to ZBP=0x118 (280, Z16S, FBW=10). Drawing with Z-test enabled
        // must NOT falsely alias FBP=0x8C to ZBP=0x118 or refill the Z-buffer from VRAM.
        gs.write_reg(reg::FRAME_1, 0x8Cu64 | (10u64 << 16), 0);
        gs.write_reg(reg::ZBUF_1, 0x118u64 | (0xAu64 << 24), 0); // ZBP=0x118, Z16S
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (511u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (2u64 << 17), 0); // ZTE=1, GEQUAL
        gs.write_reg(reg::PRIM, 6, 0); // Sprite
        gs.write_reg(reg::RGBAQ, 0x8020_4080, 0);
        gs.write_reg(reg::XYZ2, 500u64 << 32, 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16) | (500u64 << 32), 0);
        // Second draw with ZTE=1, GEQUAL after FBP=0x8C is pending-dirty with h=512.
        gs.write_reg(reg::XYZ2, 600u64 << 32, 0);
        gs.write_reg(reg::XYZ2, (100u64 * 16) | ((100u64 * 16) << 16) | (600u64 << 32), 0);
        {
            let vk = gs
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            let count =
                |f: fn(&FrameCmd) -> bool| vk.batch.frame_cmds.iter().filter(|c| f(c)).count();
            assert_eq!(
                count(|c| matches!(c, FrameCmd::SyncRtToVram { .. })),
                0,
                "adjacent overscissored Ct32 color RT must not falsely alias Z16S Z-buffer"
            );
            assert_eq!(
                count(|c| matches!(c, FrameCmd::SyncVramToDepth { .. })),
                1,
                "a Z-buffer is filled from VRAM once, when the GPU does not hold it yet"
            );
        }

        // Case 2: Exact same-page, same-stride, bit-width-compatible color-aliased depth RT
        // (FBP=0x1AE Ct16S -> ZBP=0x1AE Z16S) MUST schedule SyncRtToVram + SyncVramToDepth.
        gs.write_reg(reg::FRAME_1, 0x1AEu64 | (10u64 << 16) | ((Psm::Ct16S as u64) << 24), 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x118u64 | (0xAu64 << 24), 0); // ZMSK=1
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::TEST_1, 0, 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x80FF_FFFF, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16), 0);

        // Now draw to FBP=0x0 with ZBP=0x1AE (Z16S) and ZTE=1, GEQUAL.
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x1AEu64 | (0xAu64 << 24), 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (2u64 << 17), 0);
        gs.write_reg(reg::XYZ2, 0xFFFEu64 << 32, 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16) | (0xFFFEu64 << 32), 0);
        {
            let vk = gs
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            assert!(
                vk.batch.frame_cmds.iter().any(|c| matches!(
                    c,
                    FrameCmd::SyncVramToDepth {
                        zb_key: ZbKey { zbp_pages: 0x1AE, fbw_blocks: 10 },
                        zpsm: Psm::Z16S,
                        ..
                    }
                )),
                "exact same-page Ct16S -> Z16S alias must schedule SyncVramToDepth"
            );
        }
    }

    #[test]
    fn vulkan_self_sampling_rt_syncs_to_vram_and_samples_fresh_gpu_pixels() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));

        // Configure 512x448 progressive display at FBP=0, FBW=8 (512 px), CT32.
        gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x0);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x2);
        gs.set_privileged_reg(ps2_gs::Privileged::Dispfb2, 8u64 << 9);
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display2,
            (3u64 << 23) | (2047u64 << 32) | (447u64 << 44),
        );
        gs.write_reg(reg::FRAME_1, 8u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x80, 0);
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        // 1. Draw solid red into left half [0..256) and black into right half [256..512) of FBP=0.
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_00F0, 0); // bright red
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (256u64 * 16) | ((448u64 * 16) << 16), 0);
        gs.write_reg(reg::RGBAQ, 0x8000_0000, 0); // black
        gs.write_reg(reg::XYZ2, 256u64 * 16, 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        // 2. Self-sample FBP=0 (TBP0=0, TBW=8, CT32) from left half [0..256) into right half [256..512).
        let tex0 = (8u64 << 14) | (9u64 << 26) | (9u64 << 30) | (1u64 << 35); // 512x512 CT32 DECAL
        gs.write_reg(reg::TEX0_1, tex0, 0);
        gs.write_reg(reg::TEX1_1, 0, 0);
        gs.write_reg(reg::CLAMP_1, 1 | (1 << 2), 0);
        gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0); // Textured UV Sprite
        gs.write_reg(reg::RGBAQ, 0x8080_8080, 0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, 256u64 * 16, 0);
        gs.write_reg(reg::UV, (256u64 * 16) | ((448u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        // 3. Intervening untextured green draw into left half [0..256), followed by a second
        // self-sampling copy into [384..512): untextured draw must invalidate `last_tex0_state`
        // so the second self-sampling copy re-syncs and copies green (not stale red).
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_E000, 0); // bright green
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (256u64 * 16) | ((448u64 * 16) << 16), 0);

        gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
        gs.write_reg(reg::RGBAQ, 0x8080_8080, 0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, 384u64 * 16, 0);
        gs.write_reg(reg::UV, (128u64 * 16) | ((448u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        let sync_count = {
            let vk = gs
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            vk.batch
                .frame_cmds
                .iter()
                .filter(|c| {
                    matches!(
                        c,
                        FrameCmd::SyncRtToVram {
                            rt_key: RtKey { fbp_pages: 0, fbw_blocks: 8 },
                            ..
                        }
                    )
                })
                .count()
        };
        assert_eq!(
            sync_count, 2,
            "each self-sampling pass after a write must schedule SyncRtToVram"
        );

        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (512, 448));
        // x=300 (from pass 1 self-sample) must be bright red (not stale black VRAM).
        let p_red = (200 * 512 + 300) * 4;
        assert!(
            rgba[p_red] > 210 && rgba[p_red + 1] < 20,
            "pass 1 self-sample must copy red, got {:?}",
            &rgba[p_red..p_red + 4]
        );
        // x=440 (from pass 2 self-sample after untextured green draw) must be bright green.
        let p_green = (200 * 512 + 440) * 4;
        assert!(
            rgba[p_green + 1] > 200 && rgba[p_green] < 20,
            "pass 2 self-sample after untextured draw must re-sync green, got {:?}",
            &rgba[p_green..p_green + 4]
        );
    }

    #[test]
    fn vulkan_two_pass_ate_coalesces_strip_and_preserves_fb_only_depth_masking() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x8Cu64, 0); // Z32
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);

        // Clear color black and Z to 0.
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ALWAYS
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_0000, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16), 0);
        let mut tmp = Vec::new();
        gs.readout_display_frame_scaled(&mut tmp);

        // Enable ATE=1, ATST=5 (GEQUAL), AREF=64, AFAIL=1 (FB_ONLY), ZTE=1, ZTST=2 (GEQUAL).
        let test_fb_only =
            1u64 | (5u64 << 1) | (64u64 << 4) | (1u64 << 12) | (1u64 << 16) | (2u64 << 17);
        gs.write_reg(reg::TEST_1, test_fb_only, 0);
        gs.write_reg(reg::PRIM, 3, 0); // Triangle (flat)

        let xyz = |x: u64, y: u64, z: u64| ((x * 16) | ((y * 16) << 16)) | (z << 32);
        // Tri 1 (left [20..120]): passing alpha=128 >= 64, red, Z=3000 -> writes color AND Z=3000.
        gs.write_reg(reg::RGBAQ, 0x8000_00F0, 0);
        gs.write_reg(reg::XYZ2, xyz(20, 20, 3000), 0);
        gs.write_reg(reg::XYZ2, xyz(120, 20, 3000), 0);
        gs.write_reg(reg::XYZ2, xyz(20, 120, 3000), 0);
        // Tri 2 (right [200..360]): failing alpha=32 < 64, green, Z=3000 -> writes color ONLY (Z stays 0).
        gs.write_reg(reg::RGBAQ, 0x2000_E000, 0);
        gs.write_reg(reg::XYZ2, xyz(200, 20, 3000), 0);
        gs.write_reg(reg::XYZ2, xyz(360, 20, 3000), 0);
        gs.write_reg(reg::XYZ2, xyz(200, 180, 3000), 0);

        {
            let vk = gs
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            assert_eq!(vk.batch.runs.len(), 1, "2-pass ATE triangles must coalesce into 1 DrawRun");
            assert_eq!(vk.batch.runs[0].index_count, 6, "2-pass ATE must not duplicate vertices");
            assert!(vk.batch.runs[0].pass2_key.is_some(), "run must carry deferred pass2 pipeline");
            assert_eq!(
                vk.batch.meta_staging.len(),
                META_WORDS,
                "2-pass ATE must not duplicate DrawMeta"
            );
        }

        // Now draw an opaque blue probe at Z=1500 covering [0..260, 0..100]:
        // - Over Tri 1 (x=40, y=40): Z=3000 > 1500 -> blocked, stays red.
        // - Over Tri 2 inside probe (x=220, y=40): Tri 2 failed ATE (FB_ONLY) so Z stayed 0 -> blue wins!
        // - Over Tri 2 outside probe (x=220, y=120): proves pass2 actually drew green!
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (2u64 << 17), 0); // ATE=0, ZTE=1, GEQUAL
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x80E0_0000, 0); // blue
        gs.write_reg(reg::XYZ2, xyz(0, 0, 1500), 0);
        gs.write_reg(reg::XYZ2, xyz(260, 100, 1500), 0);

        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (640, 448));

        let px = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * 640 + x) * 4;
            [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
        };
        let p_red = px(40, 40);
        assert!(
            p_red[0] > 210 && p_red[2] < 20,
            "passing pixel must write Z and block blue: {p_red:?}"
        );
        let p_blue = px(220, 40);
        assert!(
            p_blue[2] > 200 && p_blue[1] < 20,
            "FB_ONLY failing pixel must not write Z: {p_blue:?}"
        );
        let p_green = px(220, 120);
        assert!(
            p_green[1] > 200 && p_green[2] < 20,
            "pass2 must render FB_ONLY failing pixels: {p_green:?}"
        );
    }

    #[test]
    fn vulkan_dynamic_state_covers_blend_color_mask_and_depth_without_midgame_compiles() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let dyn_level = backend.dynamic_state_level();
        let initial_pipes = backend.compiled_gfx_pipelines();
        assert!(initial_pipes >= 1, "startup prewarm must compile at least one graphics pipeline");
        if dyn_level == DynamicStateLevel::FullDynamic {
            assert_eq!(
                initial_pipes,
                crate::vulkan::FULL_DYNAMIC_VARIANTS,
                "FullDynamic must compile exactly {} specialized pipelines",
                crate::vulkan::FULL_DYNAMIC_VARIANTS
            );
        }

        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 0x8Cu64, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        let xyz = |x: u64, y: u64, z: u64| ((x * 16) | ((y * 16) << 16)) | (z << 32);

        // 1. Opaque clear to dark red (R=80, G=0, B=0) at Z=1000.
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ALWAYS
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_0050, 0);
        gs.write_reg(reg::XYZ2, xyz(0, 0, 1000), 0);
        gs.write_reg(reg::XYZ2, xyz(640, 448, 1000), 0);

        // 2. Additive blend (A=Cs(0), B=0(2), C=As(0), D=Cd(1)) green (0, 120, 0) at A=128
        //    over [0..200, 0..200] with Z=2000 (GEQUAL) -> R=80, G=120, B=0.
        gs.write_reg(reg::ALPHA_1, (2u64 << 2) | (1u64 << 6), 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (2u64 << 17), 0); // GEQUAL
        gs.write_reg(reg::PRIM, 6 | (1 << 6), 0); // Sprite + ABE
        gs.write_reg(reg::RGBAQ, 0x8000_7800, 0);
        gs.write_reg(reg::XYZ2, xyz(0, 0, 2000), 0);
        gs.write_reg(reg::XYZ2, xyz(200, 200, 2000), 0);

        // 3. Color write mask: mask out R and G (FBMSK = 0x0000_FFFF), write B=200 only
        //    over [220..400, 0..200] -> R stays 80, G stays 0, B becomes 200!
        gs.write_reg(reg::FRAME_1, (10u64 << 16) | (0x0000_FFFFu64 << 32), 0);
        gs.write_reg(reg::PRIM, 6, 0); // opaque
        gs.write_reg(reg::RGBAQ, 0x80C8_FFFF, 0);
        gs.write_reg(reg::XYZ2, xyz(220, 0, 2000), 0);
        gs.write_reg(reg::XYZ2, xyz(400, 200, 2000), 0);

        // 4. Depth test GREATER (ZTST=3) at Z=1500 over [0..100, 0..100] (where Z=2000):
        //    must be rejected so pixel stays (80, 120, 0), NOT overwritten by white.
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (3u64 << 17), 0); // GREATER
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x80FF_FFFF, 0);
        gs.write_reg(reg::XYZ2, xyz(0, 0, 1500), 0);
        gs.write_reg(reg::XYZ2, xyz(100, 100, 1500), 0);

        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (640, 448));

        let px = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * 640 + x) * 4;
            [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
        };
        let p_add = px(50, 50);
        assert!(
            (p_add[0] as i32 - 80).abs() <= 2
                && (p_add[1] as i32 - 120).abs() <= 2
                && p_add[2] <= 2,
            "additive blend + depth reject must yield ~(80,120,0), got {p_add:?}"
        );
        let p_mask = px(300, 50);
        assert!(
            (p_mask[0] as i32 - 80).abs() <= 2
                && p_mask[1] <= 2
                && (p_mask[2] as i32 - 200).abs() <= 2,
            "FBMSK color write mask must yield ~(80,0,200), got {p_mask:?}"
        );

        let final_pipes = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend")
            .compiled_gfx_pipelines();
        if dyn_level == DynamicStateLevel::FullDynamic {
            assert_eq!(
                final_pipes,
                crate::vulkan::FULL_DYNAMIC_VARIANTS,
                "FullDynamic must execute all blend/mask/depth permutations with 0 mid-game compiles"
            );
        }
    }

    #[test]
    fn vulkan_mtgs_worker_executes_off_thread_and_syncs_local_to_host_readback() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        assert_ne!(
            backend.worker_thread_id(),
            std::thread::current().id(),
            "MTGS Vulkan worker must run on a dedicated OS thread"
        );
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        // Draw bright cyan (R=0x10, G=0xE0, B=0xD0, A=0x80) into FBP=0.
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x80D0_E010, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16), 0);

        // Trigger a TRXDIR=1 (Local->Host) transfer from FBP=0 and verify the MTGS
        // worker synchronizes GPU draws back into canonical CPU `gs.vram`.
        gs.write_reg(reg::BITBLTBUF, 10u64 << 16, 0); // SBP=0, SBW=10, SPSM=CT32
        gs.write_reg(reg::TRXPOS, 0, 0);
        gs.write_reg(reg::TRXREG, 16u64 | (16u64 << 32), 0);
        gs.write_reg(reg::TRXDIR, 1, 0); // Local -> Host

        let p = ps2_gs::vram::read_pixel_raw(&gs.vram, 0, 10, Psm::Ct32, 4, 4);
        let r = (p & 0xFF) as u8;
        let g = ((p >> 8) & 0xFF) as u8;
        let b = ((p >> 16) & 0xFF) as u8;
        assert!(
            (r as i32 - 0x10).abs() <= 2
                && (g as i32 - 0xE0).abs() <= 2
                && (b as i32 - 0xD0).abs() <= 2,
            "Local->Host readback must sync MTGS GPU render target to CPU VRAM, got ({r:#x}, {g:#x}, {b:#x})"
        );
    }

    #[test]
    fn vulkan_midframe_vram_overwrite_preserves_earlier_draw_textures() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));

        // Configure 640x448 progressive display at FBP=0, FBW=10, CT32.
        gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x0);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x2);
        gs.set_privileged_reg(ps2_gs::Privileged::Dispfb2, 10u64 << 9);
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display2,
            (3u64 << 23) | (2559u64 << 32) | (447u64 << 44),
        );
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        // Reuse the same VRAM texture region (TBP0 = 0x2000 = page 256, TBW=1, 64x64 CT32)
        // twice within ONE command buffer: upload red -> draw left half -> overwrite with
        // blue -> draw right half. TBDR GPUs (Mali/MoltenVK) require a FRAGMENT_SHADER ->
        // TRANSFER WAR barrier so the second VramCopy cannot clobber the first draw's reads.
        let tbp0 = 256u32 * 32;
        let tex0 = u64::from(tbp0) | (1u64 << 14) | (6u64 << 26) | (6u64 << 30) | (1u64 << 35);
        gs.write_reg(reg::TEX0_1, tex0, 0);
        gs.write_reg(reg::TEX1_1, 0, 0);
        gs.write_reg(reg::CLAMP_1, 1 | (1 << 2), 0);
        gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0); // Textured UV Sprite
        gs.write_reg(reg::RGBAQ, 0x8080_8080, 0);

        let upload_solid = |gs: &mut Gs, rgba: u32| {
            // BITBLTBUF: DBP=tbp0, DBW=1, DPSM=CT32
            gs.write_reg(reg::BITBLTBUF, (u64::from(tbp0) << 32) | (1u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 64u64 | (64u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            let qw = u128::from(rgba)
                | (u128::from(rgba) << 32)
                | (u128::from(rgba) << 64)
                | (u128::from(rgba) << 96);
            let qwords = vec![qw; 64 * 64 / 4];
            gs.write_image_qwords(&qwords, 0);
        };

        // 1. Upload bright red into TBP0 and draw left half [0..320).
        upload_solid(&mut gs, 0x8010_20F0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::UV, (64u64 * 16) | ((64u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (320u64 * 16) | ((448u64 * 16) << 16), 0);

        // 2. Immediately overwrite TBP0 with bright blue in the same batch and draw right half.
        upload_solid(&mut gs, 0x80F0_2010);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, 320u64 * 16, 0);
        gs.write_reg(reg::UV, (64u64 * 16) | ((64u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16), 0);

        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (640, 448));

        let left = (224 * 640 + 160) * 4;
        let right = (224 * 640 + 480) * 4;
        assert!(
            rgba[left] > 210 && rgba[left + 2] < 40,
            "left half must stay red (earlier draw must not read overwritten VRAM): {:?}",
            &rgba[left..left + 4]
        );
        assert!(
            rgba[right + 2] > 210 && rgba[right] < 40,
            "right half must read freshly uploaded blue texture: {:?}",
            &rgba[right..right + 4]
        );
    }

    /// A software GS and a Vulkan GS, or `None` without a Vulkan device.
    fn software_and_vulkan() -> Option<(Gs, Gs)> {
        if enumerate_devices().is_ok_and(|d| !d.is_empty()) {
            let backend = VulkanGsBackend::new(GsRenderConfig::default()).expect("init Vulkan");
            let mut vulkan = Gs::new();
            vulkan.set_backend(Some(Box::new(backend)));
            Some((Gs::new(), vulkan))
        } else {
            println!("no Vulkan device: not run");
            None
        }
    }

    fn save(gs: &mut Gs) -> Vec<u8> {
        let mut io = forge_state::StateIo::save();
        gs.state_section(&mut io);
        io.into_bytes()
    }

    fn load(gs: &mut Gs, bytes: &[u8]) {
        let mut io = forge_state::StateIo::load(bytes.to_vec());
        gs.state_section(&mut io);
        assert_eq!(io.failed(), None);
    }

    /// Draws flat sprites with integer corners into a frame buffer at page 0 and
    /// a Z-buffer at page 140, which every renderer has to draw alike.
    fn draw_flat_sprites(gs: &mut Gs, fpsm: Psm, zpsm: Psm, sprites: &[([u64; 4], u64, u32)]) {
        gs.write_reg(reg::FRAME_1, (10 << 16) | ((fpsm as u64) << 24), 0);
        gs.write_reg(reg::ZBUF_1, 140 | (((zpsm as u64) & 0xF) << 24), 0);
        gs.write_reg(reg::SCISSOR_1, (639 << 16) | (447 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1 << 16) | (2 << 17), 0); // ZTST = GEQUAL
        for &([x0, y0, x1, y1], prim, z) in sprites {
            gs.write_reg(reg::PRIM, 6 | prim, 0);
            gs.write_reg(reg::XYZ2, (x0 * 16) | ((y0 * 16) << 16) | (u64::from(z) << 32), 0);
            gs.write_reg(reg::XYZ2, (x1 * 16) | ((y1 * 16) << 16) | (u64::from(z) << 32), 0);
        }
    }

    const BLEND: u64 = 1 << 6;

    /// The second round needs more room than any buffer has at the start.
    #[test]
    fn lists_in_the_gpus_buffers_draw_the_same_when_they_outgrow_them() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        for (round, count) in [3, INITIAL_VTX_CAP as u64 / 2, 5, 7, 9].into_iter().enumerate() {
            for gs in [&mut software, &mut vulkan] {
                for i in 0..count {
                    let (x, y) = (i * 8 % 632, i / 79 * 8 % 440);
                    gs.write_reg(reg::RGBAQ, 0x8000_0000 | (i * 77 + round as u64), 0);
                    let z = (round as u32) << 16 | i as u32;
                    draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &[([x, y, x + 8, y + 8], 0, z)]);
                }
            }
            let mut loaded = Gs::new();
            load(&mut loaded, &save(&mut vulkan));
            assert!(loaded.vram == software.vram, "round {round}: VRAM differs");
        }
    }

    #[test]
    fn a_savestate_has_the_color_and_z_that_only_the_gpu_holds() {
        for (fpsm, zpsm) in [(Psm::Ct32, Psm::Z24), (Psm::Ct16S, Psm::Z16S), (Psm::Ct24, Psm::Z16)]
        {
            let Some((mut software, mut vulkan)) = software_and_vulkan() else {
                return;
            };
            for gs in [&mut software, &mut vulkan] {
                gs.write_reg(reg::ALPHA_1, 0x44, 0); // (Cs - Cd) * As + Cd
                gs.write_reg(reg::RGBAQ, 0x8018_4080, 0);
                draw_flat_sprites(gs, fpsm, zpsm, &[([0, 0, 640, 448], 0, 0x1235)]);
                // As = 40h: the target keeps the alpha that was drawn, not the blend factor.
                gs.write_reg(reg::RGBAQ, 0x4018_4080, 0);
                draw_flat_sprites(gs, fpsm, zpsm, &[([32, 40, 300, 200], BLEND, 0xBEEF)]);
            }
            let live = vulkan.vram.clone();
            let state = save(&mut vulkan);
            assert!(vulkan.vram == live, "a save must leave the GS as it was");

            let mut loaded = Gs::new();
            load(&mut loaded, &state);
            assert!(loaded.vram == software.vram, "{fpsm:?} {zpsm:?}: VRAM differs");
        }
    }

    #[test]
    fn a_loaded_state_is_drawn_over_with_either_renderer() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        software.write_reg(reg::RGBAQ, 0x80C0_8040, 0);
        draw_flat_sprites(&mut software, Psm::Ct32, Psm::Z24, &[([0, 0, 640, 448], 0, 0x5000)]);
        let state = save(&mut software);
        load(&mut vulkan, &state);
        for gs in [&mut software, &mut vulkan] {
            gs.write_reg(reg::RGBAQ, 0x8000_00FF, 0);
            // The first is behind the loaded Z and the second in front of it.
            let sprites = [([0, 0, 64, 64], 0, 0x4FFF), ([64, 64, 128, 128], 0, 0x5001)];
            draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &sprites);
        }
        assert!(vulkan.complete_vram() == software.vram, "the loaded frame and Z must stay");

        // And back into the software renderer.
        let state = save(&mut vulkan);
        load(&mut software, &state);
        assert!(software.vram == vulkan.complete_vram());
    }

    #[test]
    fn saving_changes_nothing_that_is_drawn_later() {
        let Some((_, mut saving)) = software_and_vulkan() else {
            return;
        };
        let Some((_, mut plain)) = software_and_vulkan() else {
            return;
        };
        for step in 0..4u64 {
            for gs in [&mut saving, &mut plain] {
                gs.write_reg(reg::ALPHA_1, 0x44, 0);
                gs.write_reg(reg::RGBAQ, 0x5010_2030 + step * 0x0008_1020, 0);
                let at = step * 24;
                let sprites = [([at, at, at + 200, at + 100], BLEND, 0x100 + step as u32)];
                draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &sprites);
            }
            let _ = save(&mut saving);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            saving.readout_display_frame_scaled(&mut a);
            plain.readout_display_frame_scaled(&mut b);
            assert!(a == b, "step {step}: the picture differs after a save");
        }
        assert!(saving.complete_vram() == plain.complete_vram());
        assert!(saving.vram == plain.vram);
    }

    /// Fills a 64x64 `PSMCT32` texture at page 300 with a pattern of its own in
    /// each texel, and draws a background with an alpha that changes per column.
    fn draw_background_and_texture(gs: &mut Gs) {
        let tbp = 300u64 * 32;
        gs.write_reg(reg::BITBLTBUF, (tbp << 32) | (1 << 48), 0);
        gs.write_reg(reg::TRXPOS, 0, 0);
        gs.write_reg(reg::TRXREG, 64 | (64 << 32), 0);
        gs.write_reg(reg::TRXDIR, 0, 0);
        for i in 0..64 * 64 / 2u64 {
            let texel = |n: u64| (n * 0x9E37_79B1) & 0xFFFF_FFFF;
            gs.write_reg(reg::HWREG, texel(i * 2) | (texel(i * 2 + 1) << 32), 0);
        }
        gs.write_reg(reg::TEX0_1, tbp | (1 << 14) | (6 << 26) | (6 << 30) | (1 << 34), 0);
        for column in 0..8u64 {
            gs.write_reg(reg::RGBAQ, 0x0040_2010 + column * 0x1008_0C10, 0);
            draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &[([column * 8, 0, 64, 64], 0, 1)]);
        }
    }

    /// The largest difference of a channel in the first 64x64 pixels of the frame.
    fn largest_difference(software: &mut Gs, vulkan: &mut Gs) -> i32 {
        let vram = vulkan.complete_vram();
        let mut worst = 0;
        for (x, y) in (0..64).flat_map(|y| (0..64).map(move |x| (x, y))) {
            let read = |v: &[u8]| ps2_gs::vram::read_pixel_raw(v, 0, 10, Psm::Ct32, x, y);
            let (a, b) = (read(&software.vram).to_le_bytes(), read(&vram).to_le_bytes());
            for c in 0..4 {
                worst = worst.max((i32::from(a[c]) - i32::from(b[c])).abs());
            }
        }
        worst
    }

    #[test]
    fn blending_with_vulkan_follows_the_documented_formula() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        // `ALPHA`, source alpha and the difference allowed. An equation that adds or
        // subtracts `Cs * C` is exact with `C` = `As` or `FIX`. The others take the
        // GPU's own rounding, twice with `C` = `Ad`.
        let add = |c: u64| (2 << 2) | (c << 4) | (1 << 6);
        let subtract = |c: u64| 2 | (c << 4) | (1 << 6);
        let store = |c: u64| (2 << 2) | (c << 4) | (2 << 6);
        for (alpha, source_alpha, allowed) in [
            (add(0), 0x35, 0),
            (add(0), 0xC0, 0),
            (add(2) | (0xB0 << 32), 0x80, 0),
            (subtract(0), 0x35, 0),
            (subtract(2) | (0x90 << 32), 0x80, 0),
            (store(0), 0xF0, 0),
            (add(1), 0x80, 2),
            (subtract(1), 0x80, 2),
            (0x44, 0x40, 1),
            // (Cs - Cd) * C + Cd with C above 80h
            (0x44, 0x96, 1),
            (0x64 | (0x96 << 32), 0x80, 1),
            // Cd * C + Cd, which has no Cs
            (0x49, 0x77, 1),
            (0x69 | (0x35 << 32), 0x80, 1),
            // Cs +- Cs * C
            (0x08, 0x35, 0),
            (0x02, 0x35, 0),
            // Cs - Cd * C and (Cs - Cd) * C + Cs
            (0x06, 0x35, 1),
            (0x04, 0x35, 1),
            // Never above 0
            (0x82, 0x35, 0),
        ] {
            for gs in [&mut software, &mut vulkan] {
                gs.reset(gs.standard);
                draw_background_and_texture(gs);
                gs.write_reg(reg::ALPHA_1, alpha, 0);
                gs.write_reg(reg::RGBAQ, 0x0031_527B | (source_alpha << 24), 0);
                draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &[([0, 0, 64, 64], BLEND, 2)]);
            }
            let worst = largest_difference(&mut software, &mut vulkan);
            assert!(worst <= allowed, "ALPHA {alpha:#x}, As {source_alpha:#x}: {worst}");
        }
    }

    #[test]
    fn a_blend_of_cs_and_cd_is_not_brighter_on_average() {
        for fixed in [false, true] {
            let Some((mut software, mut vulkan)) = software_and_vulkan() else {
                return;
            };
            for gs in [&mut software, &mut vulkan] {
                draw_background_and_texture(gs);
                // The texture itself is the background: every pixel has a color of its own.
                let decal = (300 * 32) | (1 << 14) | (6 << 26) | (6 << 30) | (1 << 35);
                gs.write_reg(reg::TEX0_1, decal, 0);
                gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
                gs.write_reg(reg::UV, 0, 0);
                gs.write_reg(reg::XYZ2, 1 << 32, 0);
                gs.write_reg(reg::UV, (64 * 16) | ((64 * 16) << 16), 0);
                gs.write_reg(reg::XYZ2, (64 * 16) | ((64 * 16) << 16) | (1 << 32), 0);
                for y in 0..64u64 {
                    let c = y * 2 + 1;
                    let equation = if fixed { 0x64 | (c << 32) } else { 0x44 };
                    gs.write_reg(reg::ALPHA_1, equation, 0);
                    gs.write_reg(reg::RGBAQ, (0x00FF_B47F - y * 0x0001_0101) | (c << 24), 0);
                    let row = [([0, y, 64, y + 1], BLEND, 2)];
                    draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &row);
                }
            }
            assert!(largest_difference(&mut software, &mut vulkan) <= 1);
            let vram = vulkan.complete_vram();
            let sum = |v: &[u8]| -> i32 {
                (0..64)
                    .flat_map(|y| (0..64).map(move |x| (x, y)))
                    .map(|(x, y)| ps2_gs::vram::read_pixel_raw(v, 0, 10, Psm::Ct32, x, y))
                    .map(|p| p.to_le_bytes()[..3].iter().map(|&c| i32::from(c)).sum::<i32>())
                    .sum()
            };
            // Of 12,288 components. The GPU's own blend adds 1 to half of them.
            let brighter = sum(&vram) - sum(&software.vram);
            assert!(brighter.abs() < 1000, "FIX {fixed}: {brighter}");
        }
    }

    #[test]
    fn textures_fog_and_lines_are_the_same_with_either_renderer() {
        const TEXTURED_UV: u64 = (1 << 4) | (1 << 8);
        const FOG: u64 = 1 << 5;
        // `TEX1`, extra `PRIM` bits, UV of both corners (10.4) and the difference allowed.
        for (tex1, prim, uv0, uv1, allowed) in [
            (0, TEXTURED_UV, 0, 64 * 16, 0),
            (0, TEXTURED_UV, 8, 64 * 16 + 8, 0),
            (0, TEXTURED_UV | FOG, 8, 64 * 16 + 8, 0),
            (0x60, TEXTURED_UV, 8, 64 * 16 + 8, 0),
            (0x60, TEXTURED_UV, 0, 64 * 16, 1),
        ] {
            let Some((mut software, mut vulkan)) = software_and_vulkan() else {
                return;
            };
            for gs in [&mut software, &mut vulkan] {
                draw_background_and_texture(gs);
                gs.write_reg(reg::TEX1_1, tex1, 0);
                gs.write_reg(reg::FOGCOL, 0x0060_90C0, 0);
                gs.write_reg(reg::FOG, 0x5B << 56, 0);
                gs.write_reg(reg::RGBAQ, 0x4060_7F91, 0);
                gs.write_reg(reg::PRIM, 6 | prim, 0);
                gs.write_reg(reg::UV, uv0 | (uv0 << 16), 0);
                gs.write_reg(reg::XYZ2, 2 << 32, 0);
                gs.write_reg(reg::UV, uv1 | (uv1 << 16), 0);
                gs.write_reg(reg::XYZ2, (64 * 16) | ((64 * 16) << 16) | (2 << 32), 0);
                // A horizontal and a vertical line.
                gs.write_reg(reg::PRIM, 1, 0);
                for (x, y) in [(3, 5), (40, 5), (50, 9), (50, 33)] {
                    gs.write_reg(reg::XYZ2, (x * 16) | ((y * 16) << 16) | (3 << 32), 0);
                }
            }
            let worst = largest_difference(&mut software, &mut vulkan);
            assert!(worst <= allowed, "TEX1 {tex1:#x}, PRIM {prim:#x}, UV {uv0}: {worst}");
        }
    }

    #[test]
    fn triangles_with_different_alpha_blend_for_themselves() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        for gs in [&mut software, &mut vulkan] {
            draw_background_and_texture(gs);
            gs.write_reg(reg::ALPHA_1, 0x44, 0);
            // Flat triangles, one after another, with alpha below and above 80h.
            gs.write_reg(reg::PRIM, 3 | BLEND, 0);
            for (row, alpha) in [0x40u64, 0x96, 0xC8, 0x20].into_iter().enumerate() {
                gs.write_reg(reg::RGBAQ, 0x0031_527B | (alpha << 24), 0);
                let y = row as u64 * 16 * 16;
                for (x, y) in [(0, y), (64 * 16, y), (0, y + 16 * 16)] {
                    gs.write_reg(reg::XYZ2, x | (y << 16) | (2 << 32), 0);
                }
            }
        }
        assert!(largest_difference(&mut software, &mut vulkan) <= 1);
    }

    #[test]
    fn non_overlapping_vram_write_keeps_open_draw_runs_coalesced() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        for gs in [&mut software, &mut vulkan] {
            gs.write_reg(reg::FRAME_1, 10 << 16, 0);
            gs.write_reg(reg::ZBUF_1, 150 | (2 << 24), 0);
            gs.write_reg(reg::SCISSOR_1, (63 << 16) | (63 << 48), 0);
            gs.write_reg(reg::XYOFFSET_1, 0, 0);
            gs.write_reg(reg::TEST_1, 0, 0);
            // First sprite into framebuffer page 0.
            gs.write_reg(reg::RGBAQ, 0x8020_40C0, 0);
            draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &[([0, 0, 32, 32], 0, 1)]);
            // Non-overlapping CPU VRAM write to high page 400 (block 400 * 32 = 12800,
            // outside FB/ZBUF and unused as texture).
            gs.write_reg(reg::BITBLTBUF, ((400u64 * 32) << 32) | (1u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 16 | (16u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for _ in 0..64 {
                gs.write_reg(reg::HWREG, 0x80FF_8040_80FF_8040, 0);
            }
            // Second sprite into framebuffer page 0 must coalesce into the same open DrawRuns.
            gs.write_reg(reg::RGBAQ, 0x80C0_8020, 0);
            draw_flat_sprites(gs, Psm::Ct32, Psm::Z24, &[([16, 16, 48, 48], 0, 1)]);
        }
        let vk = vulkan
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("vulkan backend active");
        let split_draw_runs =
            vk.batch.frame_cmds.iter().filter(|c| matches!(c, FrameCmd::DrawRuns { .. })).count();
        let hoisted_vram_copies =
            vk.batch.frame_cmds.iter().filter(|c| matches!(c, FrameCmd::VramCopy { .. })).count();
        assert_eq!(
            split_draw_runs, 0,
            "non-overlapping VRAM write must keep open draw runs unsplit in a single batch"
        );
        assert!(
            hoisted_vram_copies >= 1,
            "non-overlapping VRAM write must hoist VramCopy ahead of the open draw runs"
        );
        assert_eq!(vk.cmd_run_cursor, 0);
        assert!(!vk.batch.runs.is_empty());
        assert_eq!(largest_difference(&mut software, &mut vulkan), 0);
    }

    #[test]
    fn texture_cache_handles_vram_and_clut_updates_and_sampler_modes() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        const TEX_BLK: u64 = 200 * 32;
        const CLUT_BLK: u64 = 240 * 32;
        const TEXTURED_UV: u64 = (1 << 4) | (1 << 8);

        let upload_clut = |gs: &mut Gs, colors: [u32; 16]| {
            gs.write_reg(reg::BITBLTBUF, (CLUT_BLK << 32) | (1u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 8 | (2u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for pair in colors.as_chunks::<2>().0 {
                gs.write_reg(reg::HWREG, u64::from(pair[0]) | (u64::from(pair[1]) << 32), 0);
            }
        };
        let upload_t4_checker = |gs: &mut Gs, a: u8, b: u8| {
            gs.write_reg(
                reg::BITBLTBUF,
                (TEX_BLK << 32) | (1u64 << 48) | ((Psm::Ct4 as u64) << 56),
                0,
            );
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 16 | (16u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for y in 0..16u32 {
                let mut word = 0u64;
                for x in 0..16u32 {
                    let nib = if ((x >> 2) ^ (y >> 2)) & 1 == 0 { a } else { b };
                    word |= u64::from(nib & 0xF) << (x * 4);
                }
                gs.write_reg(reg::HWREG, word, 0);
            }
        };

        let mut pal1 = [0x8000_0000u32; 16];
        pal1[1] = 0x8010_20F0;
        pal1[2] = 0x80F0_D010;
        let mut pal2 = [0x8000_0000u32; 16];
        pal2[1] = 0x8020_E030;
        pal2[2] = 0x80C0_30E0;

        // TEX0: TBP0=TEX_BLK, TBW=1, PSM=Ct4(0x14), TW=4(16), TH=4(16), TCC=1, TFX=DECAL(1),
        // CBP=CLUT_BLK, CPSM=Ct32(0), CLD=1.
        let tex0_val = TEX_BLK
            | (1u64 << 14)
            | ((Psm::Ct4 as u64) << 20)
            | (4u64 << 26)
            | (4u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35)
            | (CLUT_BLK << 37)
            | (1u64 << 61);

        let draw_quad = |gs: &mut Gs, x0: u64, y0: u64, u1: u64, v1: u64, clamp: u64, tex1: u64| {
            gs.write_reg(reg::CLAMP_1, clamp, 0);
            gs.write_reg(reg::TEX1_1, tex1, 0);
            gs.write_reg(reg::RGBAQ, 0x8080_8080, 0);
            gs.write_reg(reg::PRIM, 6 | TEXTURED_UV, 0);
            gs.write_reg(reg::UV, 0, 0);
            gs.write_reg(reg::XYZ2, (x0 * 16) | ((y0 * 16) << 16) | (2 << 32), 0);
            gs.write_reg(reg::UV, (u1 * 16) | ((v1 * 16) << 16), 0);
            gs.write_reg(reg::XYZ2, ((x0 + 32) * 16) | (((y0 + 32) * 16) << 16) | (2 << 32), 0);
        };

        for gs in [&mut software, &mut vulkan] {
            gs.write_reg(reg::FRAME_1, 10 << 16, 0);
            gs.write_reg(reg::ZBUF_1, 150 | (2 << 24), 0);
            gs.write_reg(reg::SCISSOR_1, (127 << 16) | (127 << 48), 0);
            gs.write_reg(reg::XYOFFSET_1, 0, 0);
            gs.write_reg(reg::TEST_1, 0, 0);
            // 1. Initial indexed texture with pal1, REPEAT + NEAREST.
            upload_t4_checker(gs, 1, 2);
            upload_clut(gs, pal1);
            gs.write_reg(reg::TEX0_1, tex0_val, 0);
            draw_quad(gs, 0, 0, 32, 32, 0, 0);
            // 2. Same cached texture with CLAMP + LINEAR (shares decoded VkImage, different sampler).
            draw_quad(gs, 32, 0, 32, 32, 0x05, 0x60);
            // 3. Same VRAM pixels with updated CLUT pal2 (must differentiate via clut_hash).
            upload_clut(gs, pal2);
            gs.write_reg(reg::TEX0_1, tex0_val, 0);
            draw_quad(gs, 0, 32, 16, 16, 0, 0);
            // 4. Overwrite VRAM texture pixels in-place (must invalidate cached VkImage).
            upload_t4_checker(gs, 2, 1);
            draw_quad(gs, 32, 32, 16, 16, 0, 0);
        }

        assert!(
            largest_difference(&mut software, &mut vulkan) <= 1,
            "cached VkImage must match software GS across CLUT, VRAM, and sampler changes"
        );
    }

    #[test]
    fn sampling_dirty_depth_target_syncs_depth_to_vram_every_frame() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (255u64 << 48), 0);

        for frame in 0..3u64 {
            // 1. Draw opaque geometry updating ZBP=224 (Z24).
            gs.write_reg(reg::FRAME_1, 8u64 << 16, 0);
            gs.write_reg(reg::ZBUF_1, 224u64 | (1u64 << 24), 0);
            gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, 0x80FF_FFFF, 0);
            let z = (0x0010_0000 + frame * 0x1000) << 32;
            gs.write_reg(reg::XYZ2, z, 0);
            gs.write_reg(reg::XYZ2, (64u64 * 16) | ((64u64 * 16) << 16) | z, 0);

            // 2. Sample ZBP=224 as a texture (TBP0 = 224 * 32) into a separate RT.
            gs.write_reg(reg::FRAME_1, 112u64 | (8u64 << 16), 0);
            gs.write_reg(reg::ZBUF_1, 224u64 | (1u64 << 24) | (1u64 << 32), 0);
            gs.write_reg(reg::TEST_1, 0, 0);
            gs.write_reg(
                reg::TEX0_1,
                (224u64 * 32) | (8u64 << 14) | (8u64 << 26) | (8u64 << 30),
                0,
            );
            gs.write_reg(reg::PRIM, 6 | (1 << 4), 0);
            gs.write_reg(reg::UV, 0, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::UV, (64u64 * 16) | ((64u64 * 16) << 16), 0);
            gs.write_reg(reg::XYZ2, (64u64 * 16) | ((64u64 * 16) << 16), 0);

            let vk = gs
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            let batch = vk.take_batch();
            let depth_syncs = batch
                .frame_cmds
                .iter()
                .filter(|c| {
                    matches!(c, FrameCmd::SyncDepthToVram { zb_key, .. } if zb_key.zbp_pages == 224)
                })
                .count();
            assert_eq!(
                depth_syncs, 1,
                "frame {frame}: sampling a dirty depth buffer as a texture must schedule SyncDepthToVram"
            );
        }
    }

    #[test]
    fn cpu_vram_write_over_dirty_depth_target_prevents_stale_depth_sync() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (255u64 << 48), 0);

        // 1. Draw opaque geometry updating ZBP=224 (Z24).
        gs.write_reg(reg::FRAME_1, 8u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 224u64 | (1u64 << 24), 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x80FF_FFFF, 0);
        gs.write_reg(reg::XYZ2, 0x0010_0000u64 << 32, 0);
        gs.write_reg(reg::XYZ2, (64u64 * 16) | ((64u64 * 16) << 16) | (0x0010_0000u64 << 32), 0);

        // 2. Overwrite ZBP=224 pages with a CPU host->local VRAM texture upload.
        gs.write_reg(reg::BITBLTBUF, ((224u64 * 32) << 32) | (8u64 << 48), 0);
        gs.write_reg(reg::TRXPOS, 0, 0);
        gs.write_reg(reg::TRXREG, 64 | (32u64 << 32), 0);
        gs.write_reg(reg::TRXDIR, 0, 0);
        for _ in 0..(64 * 32 / 2) {
            gs.write_reg(reg::HWREG, 0x8020_4060_8020_4060, 0);
        }

        // 3. Sample the newly uploaded texture at TBP0=224*32: must NOT emit SyncDepthToVram
        // (which would overwrite the freshly uploaded CPU texture with stale depth values).
        gs.write_reg(reg::FRAME_1, 112u64 | (8u64 << 16), 0);
        gs.write_reg(reg::ZBUF_1, 224u64 | (1u64 << 24) | (1u64 << 32), 0);
        gs.write_reg(reg::TEST_1, 0, 0);
        gs.write_reg(reg::TEX0_1, (224u64 * 32) | (8u64 << 14) | (6u64 << 26) | (5u64 << 30), 0);
        gs.write_reg(reg::PRIM, 6 | (1 << 4), 0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::UV, (64u64 * 16) | ((32u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (64u64 * 16) | ((32u64 * 16) << 16), 0);

        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let batch = vk.take_batch();
        let depth_syncs = batch
            .frame_cmds
            .iter()
            .filter(|c| matches!(c, FrameCmd::SyncDepthToVram { .. }))
            .count();
        assert_eq!(
            depth_syncs, 0,
            "CPU VRAM upload over a dirty depth target must invalidate zb_meta and skip SyncDepthToVram"
        );
    }

    #[test]
    fn note_drawn_lines_treats_sprite_bottom_edge_as_exclusive() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        // Scissor extends past 448 (to 511), matching titles that leave SCAY1 generous.
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (511u64 << 48), 0);
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        // ZBP=280, Z16S (psm=0x3A => 0x0A in ZBUF.PSM): 640x448 occupies exactly 70 pages (280..350).
        gs.write_reg(reg::ZBUF_1, 280u64 | (0x0Au64 << 24), 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x80FF_FFFF, 0);
        gs.write_reg(reg::XYZ2, 0x0000_FFFFu64 << 32, 0);
        gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16) | (0x0000_FFFFu64 << 32), 0);

        // Upload a CPU texture right after the 448-line Z16S buffer at page 350.
        gs.write_reg(reg::BITBLTBUF, ((350u64 * 32) << 32) | (1u64 << 48), 0);
        gs.write_reg(reg::TRXPOS, 0, 0);
        gs.write_reg(reg::TRXREG, 64 | (32u64 << 32), 0);
        gs.write_reg(reg::TRXDIR, 0, 0);
        for _ in 0..(64 * 32 / 2) {
            gs.write_reg(reg::HWREG, 0x8010_2030_8010_2030, 0);
        }
        let _ = gs.prepare_display_backend();

        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let zb = vk.zb_meta.get(&ZbKey { zbp_pages: 280, fbw_blocks: 10 }).copied();
        assert!(
            zb.is_some(),
            "upload at page 350 must not invalidate 448-line Z16S target at 280..350"
        );
        assert_eq!(zb.unwrap().drawn_height_1x, 448);
    }

    #[test]
    fn streaming_vram_pages_bypass_texture_cache_while_resident_pages_stay_cached() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 150 | (2 << 24), 0);
        gs.write_reg(reg::SCISSOR_1, (127 << 16) | (127 << 48), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        let upload_64x32 = |gs: &mut Gs, page: u64, fill: u64| {
            gs.write_reg(reg::BITBLTBUF, ((page * 32) << 32) | (1u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 64 | (32u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for _ in 0..(64 * 32 / 2) {
                gs.write_reg(reg::HWREG, fill, 0);
            }
            let _ = gs.prepare_display_backend();
        };
        let draw_tex = |gs: &mut Gs, page: u64, tw_log2: u64, th_log2: u64| {
            gs.write_reg(
                reg::TEX0_1,
                (page * 32) | (1u64 << 14) | (tw_log2 << 26) | (th_log2 << 30),
                0,
            );
            gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
            gs.write_reg(reg::UV, 0, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::UV, (64u64 * 16) | ((32u64 * 16) << 16), 0);
            gs.write_reg(reg::XYZ2, (32u64 * 16) | ((32u64 * 16) << 16), 0);
        };

        // Prime initial VRAM upload, then upload resident page 300 once and streaming page 320 twice.
        upload_64x32(&mut gs, 290, 0x8000_0000_8000_0000);
        upload_64x32(&mut gs, 300, 0x8011_2233_8011_2233);
        upload_64x32(&mut gs, 320, 0x8044_5566_8044_5566);
        upload_64x32(&mut gs, 320, 0x8077_8899_8077_8899);

        draw_tex(&mut gs, 300, 9, 8); // 512x256 resident -> cached
        draw_tex(&mut gs, 320, 6, 5); // 64x32 streaming -> stays in pooled TextureCache
        draw_tex(&mut gs, 320, 9, 8); // 512x256 streaming -> bypasses TextureCache

        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let batch = vk.take_batch();
        assert_eq!(batch.runs.len(), 3);
        assert!(batch.runs[0].tex_cache.is_some(), "resident page 300 must stay hardware-cached");
        assert!(
            batch.runs[1].tex_cache.is_some(),
            "small streaming texture on page 320 must stay in pooled TextureCache"
        );
        assert!(
            batch.runs[2].tex_cache.is_none(),
            "large streaming texture on page 320 must bypass TextureCache"
        );

        // After 30 quiet display frames without rewrites, page 320 cools down and re-enables cache.
        for _ in 0..31 {
            vk.advance_tex_frame();
        }
        draw_tex(&mut gs, 320, 9, 8);
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let cooled = vk.take_batch();
        assert!(
            cooled.runs.last().is_some_and(|r| r.tex_cache.is_some()),
            "cooled-down page 320 must re-enable TextureCache"
        );
    }

    #[test]
    fn zero_alpha_rgb_noop_strips_texture_and_matches_software_for_rgb_and_alpha() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        let setup_and_draw = |gs: &mut Gs, fbmsk: u64, fba: u64| {
            // 64x32 PSMCT32 target at page 0, ZBUF at page 100 with ZMSK=1 (no Z write).
            gs.write_reg(reg::FRAME_1, (1u64 << 16) | (fbmsk << 32), 0);
            gs.write_reg(reg::ZBUF_1, 100 | (1u64 << 32), 0);
            gs.write_reg(reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48), 0);
            gs.write_reg(reg::XYOFFSET_1, 0, 0);
            gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ZTST=ALWAYS, ATE=0
            gs.write_reg(reg::FBA_1, fba, 0);
            gs.write_reg(reg::PABE, 0, 0);
            // Upload a bright green 32x32 PSMCT32 texture at page 200.
            gs.write_reg(reg::BITBLTBUF, (200u64 * 32) << 32 | (1u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 32 | (32u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for _ in 0..(32 * 32 / 2) {
                gs.write_reg(reg::HWREG, 0x8000_FF00_8000_FF00, 0);
            }
            // Fill target with blue (R=0x10, G=0x20, B=0xC0, A=0x60) without alpha mask.
            gs.write_reg(reg::FRAME_1, 1u64 << 16, 0);
            gs.write_reg(reg::FBA_1, 0, 0);
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, 0x60C0_2010, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::XYZ2, (64u64 * 16) | ((32u64 * 16) << 16), 0);

            // Now draw a textured blended triangle strip (Cs*As + Cd*(1-As), TFX=MODULATE, TCC=1)
            // with first triangle A=0x40 (left half) and second triangle A=0x00 (right half).
            gs.write_reg(reg::FRAME_1, (1u64 << 16) | (fbmsk << 32), 0);
            gs.write_reg(reg::FBA_1, fba, 0);
            gs.write_reg(reg::ALPHA_1, 0x44, 0); // (Cs - Cd) * As + Cd
            gs.write_reg(
                reg::TEX0_1,
                (200u64 * 32) | (1u64 << 14) | (5u64 << 26) | (5u64 << 30) | (1u64 << 34),
                0,
            );
            // Triangle: TME=1, ABE=1, IIP=1 (gouraud)
            gs.write_reg(reg::PRIM, 3 | (1 << 3) | (1 << 4) | (1 << 6), 0);
            // Triangle 1: A = 0x40 (50% green over blue) on x=0..32
            gs.write_reg(reg::RGBAQ, 0x4080_8080, 0);
            gs.write_reg(reg::ST, 0, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::XYZ2, 32u64 * 16, 0);
            gs.write_reg(reg::XYZ2, (32u64 * 16) | ((32u64 * 16) << 16), 0);
            // Triangle 2: A = 0x00 (RGB no-op, writes A=0 or A=0x80 if FBA=1) on x=32..64
            gs.write_reg(reg::RGBAQ, 0x0080_8080, 0);
            gs.write_reg(reg::XYZ2, 32u64 * 16, 0);
            gs.write_reg(reg::XYZ2, 64u64 * 16, 0);
            gs.write_reg(reg::XYZ2, (64u64 * 16) | ((32u64 * 16) << 16), 0);
        };

        let snap = |gs: &mut Gs| {
            let base = gs.vram.clone();
            gs.backend_mut().unwrap().snapshot_vram(&base).expect("snapshot_vram")
        };

        // Case 1: unmasked CT32 with FBA=0 -> Triangle 2 takes untextured alpha-only (color_mask=8).
        setup_and_draw(&mut software, 0, 0);
        setup_and_draw(&mut vulkan, 0, 0);
        {
            let vk = vulkan
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            let last = vk.batch.runs.last().expect("alpha-only run present");
            assert_eq!(last.key.color_mask, 8, "zero-alpha CT32 run must write alpha only");
            assert_eq!(last.key.blend_kind, 0, "zero-alpha CT32 run must disable blending");
            assert_eq!(last.key.shader_variant, 1, "zero-alpha CT32 run must strip texturing");
        }
        let sw_vram = software.vram.clone();
        let vk_vram = snap(&mut vulkan);
        for (x, y) in [(24u32, 8u32), (56u32, 8u32)] {
            let sw_px = ps2_gs::vram::read_pixel_raw(&sw_vram, 0, 1, Psm::Ct32, x, y);
            let vk_px = ps2_gs::vram::read_pixel_raw(&vk_vram, 0, 1, Psm::Ct32, x, y);
            assert_eq!(
                vk_px, sw_px,
                "FBA=0 mismatch at ({x},{y}): vk={vk_px:#010x} sw={sw_px:#010x}"
            );
        }

        // Case 2: unmasked CT32 with FBA=1 -> Triangle 2 preserves RGB and writes A=0x80.
        setup_and_draw(&mut software, 0, 1);
        setup_and_draw(&mut vulkan, 0, 1);
        let sw_vram = software.vram.clone();
        let vk_vram = snap(&mut vulkan);
        let sw_px = ps2_gs::vram::read_pixel_raw(&sw_vram, 0, 1, Psm::Ct32, 56, 8);
        let vk_px = ps2_gs::vram::read_pixel_raw(&vk_vram, 0, 1, Psm::Ct32, 56, 8);
        assert_eq!(vk_px, sw_px, "FBA=1 mismatch at (56,8): vk={vk_px:#010x} sw={sw_px:#010x}");

        // Case 3: alpha-masked CT32 (FBMSK=0xFF00_0000) -> Triangle 2 is dropped completely.
        setup_and_draw(&mut software, 0xFF00_0000, 0);
        setup_and_draw(&mut vulkan, 0xFF00_0000, 0);
        {
            let vk = vulkan
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            let last = vk.batch.runs.last().expect("run present");
            assert_ne!(
                last.key.color_mask, 8,
                "alpha-masked zero-alpha triangle must be dropped rather than queued"
            );
        }
        let sw_vram = software.vram.clone();
        let vk_vram = snap(&mut vulkan);
        let sw_px = ps2_gs::vram::read_pixel_raw(&sw_vram, 0, 1, Psm::Ct32, 56, 8);
        let vk_px = ps2_gs::vram::read_pixel_raw(&vk_vram, 0, 1, Psm::Ct32, 56, 8);
        assert_eq!(vk_px, sw_px, "FBMSK alpha-masked mismatch: vk={vk_px:#010x} sw={sw_px:#010x}");
    }

    #[test]
    fn region_clamp_subrect_uses_texture_cache_and_matches_software() {
        let Some((mut software, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        // Upload a 128x128 PSMCT32 atlas at page 200 where [32..=63, 16..=47] is green
        // and the border outside that sub-rect is bright red.
        let setup_and_draw = |gs: &mut Gs| {
            gs.write_reg(reg::FRAME_1, 1u64 << 16, 0); // 64x32 page 0
            gs.write_reg(reg::ZBUF_1, 100 | (1u64 << 32), 0);
            gs.write_reg(reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48), 0);
            gs.write_reg(reg::XYOFFSET_1, 0, 0);
            gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);
            gs.write_reg(reg::BITBLTBUF, ((200u64 * 32) << 32) | (2u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 128 | (128u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for y in 0..128u32 {
                for x in (0..128u32).step_by(2) {
                    let px = |px_x: u32| -> u32 {
                        if (32..=63).contains(&px_x) && (16..=47).contains(&y) {
                            0x8000_E020
                        } else {
                            0x8000_00FF
                        }
                    };
                    let word = u64::from(px(x)) | (u64::from(px(x + 1)) << 32);
                    gs.write_reg(reg::HWREG, word, 0);
                }
            }
            // Draw a bilinear UV sprite covering [0..64, 0..32] with UVs extending
            // outside the REGION_CLAMP sub-rect [32..=63, 16..=47]; clamping must keep
            // every sampled pixel strictly green (no red bleed from outside the region).
            gs.write_reg(
                reg::TEX0_1,
                (200u64 * 32) | (2u64 << 14) | (7u64 << 26) | (7u64 << 30) | (1u64 << 35),
                0,
            );
            gs.write_reg(reg::TEX1_1, (1u64 << 5) | (1u64 << 6), 0); // bilinear
            gs.write_reg(
                reg::CLAMP_1,
                2 | (2 << 2) | (32u64 << 4) | (63u64 << 14) | (16u64 << 24) | (47u64 << 34),
                0,
            );
            gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
            gs.write_reg(reg::UV, 0, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::UV, (128u64 * 16) | ((128u64 * 16) << 16), 0);
            gs.write_reg(reg::XYZ2, (64u64 * 16) | ((32u64 * 16) << 16), 0);
        };
        setup_and_draw(&mut software);
        setup_and_draw(&mut vulkan);
        {
            let vk = vulkan
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            let tc = vk
                .batch
                .runs
                .last()
                .and_then(|r| r.tex_cache)
                .expect("REGION_CLAMP sub-rect must use TextureCache");
            assert_eq!((tc.key.u_off, tc.key.v_off, tc.key.tw, tc.key.th), (32, 16, 32, 32));
        }
        let sw_vram = software.vram.clone();
        let base = vulkan.vram.clone();
        let vk_vram = vulkan.backend_mut().unwrap().snapshot_vram(&base).expect("snapshot_vram");
        for (x, y) in [(0u32, 0u32), (31, 15), (63, 31)] {
            let sw_px = ps2_gs::vram::read_pixel_raw(&sw_vram, 0, 1, Psm::Ct32, x, y);
            let vk_px = ps2_gs::vram::read_pixel_raw(&vk_vram, 0, 1, Psm::Ct32, x, y);
            assert_eq!(
                vk_px, sw_px,
                "REGION_CLAMP mismatch at ({x},{y}): vk={vk_px:#010x} sw={sw_px:#010x}"
            );
        }
    }

    #[test]
    fn non_overlapping_self_sampling_strips_coalesce_without_redundant_rt_syncs() {
        let Some((_, mut vulkan)) = software_and_vulkan() else {
            return;
        };
        // Use nearest filtering so each pixel at x copies strictly from (x - 1, y)
        // with no intra-strip (x-1, y-1) bilinear feedback in the software rasterizer.
        let setup_and_shift = |gs: &mut Gs| {
            // 128x32 PSMCT32 target at page 0 (fbw=2).
            gs.write_reg(reg::FRAME_1, 2u64 << 16, 0);
            gs.write_reg(reg::ZBUF_1, 100 | (1u64 << 32), 0);
            gs.write_reg(reg::SCISSOR_1, (127u64 << 16) | (31u64 << 48), 0);
            gs.write_reg(reg::XYOFFSET_1, 0, 0);
            gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0);
            // Draw 4 distinct vertical color bands [0..32]=red, [32..64]=green, [64..96]=blue, [96..128]=yellow.
            let bands = [
                (0u64, 32u64, 0x8000_00F0u64),
                (32, 64, 0x8000_F000),
                (64, 96, 0x80F0_0000),
                (96, 128, 0x8000_F0F0),
            ];
            for (x0, x1, rgba) in bands {
                gs.write_reg(reg::PRIM, 6, 0);
                gs.write_reg(reg::RGBAQ, rgba, 0);
                gs.write_reg(reg::XYZ2, x0 * 16, 0);
                gs.write_reg(reg::XYZ2, (x1 * 16) | ((32u64 * 16) << 16), 0);
            }
            // Pass 1: Shift right by 1px in 4 right-to-left 32px UV strips (MGS2 blur pattern).
            gs.write_reg(reg::TEX0_1, (2u64 << 14) | (7u64 << 26) | (5u64 << 30) | (1u64 << 35), 0);
            gs.write_reg(reg::TEX1_1, 0, 0);
            gs.write_reg(reg::CLAMP_1, 2 | (2 << 2) | (127u64 << 14) | (31u64 << 34), 0);
            for strip in (0..4u64).rev() {
                let x0 = strip * 32 + 1;
                let x1 = (strip + 1) * 32 + 1;
                let u0 = strip * 32;
                let u1 = (strip + 1) * 32;
                gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
                gs.write_reg(reg::UV, u0 * 16, 0);
                gs.write_reg(reg::XYZ2, x0 * 16, 0);
                gs.write_reg(reg::UV, (u1 * 16) | ((32u64 * 16) << 16), 0);
                gs.write_reg(reg::XYZ2, (x1 * 16) | ((32u64 * 16) << 16), 0);
            }
        };
        let shift_back = |gs: &mut Gs| {
            // Pass 2: Shift left by 1px in 4 left-to-right 32px UV strips.
            for strip in 0..4u64 {
                let x0 = strip * 32;
                let x1 = (strip + 1) * 32;
                let u0 = strip * 32 + 1;
                let u1 = (strip + 1) * 32 + 1;
                gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
                gs.write_reg(reg::UV, u0 * 16, 0);
                gs.write_reg(reg::XYZ2, x0 * 16, 0);
                gs.write_reg(reg::UV, (u1 * 16) | ((32u64 * 16) << 16), 0);
                gs.write_reg(reg::XYZ2, (x1 * 16) | ((32u64 * 16) << 16), 0);
            }
        };
        setup_and_shift(&mut vulkan);
        {
            let vk = vulkan
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            let syncs = vk
                .batch
                .frame_cmds
                .iter()
                .filter(|c| matches!(c, FrameCmd::SyncRtToVram { .. }))
                .count();
            assert_eq!(
                syncs, 1,
                "4 non-overlapping right-to-left self-sample strips must emit 1 SyncRtToVram, got {syncs}"
            );
        }
        let base = vulkan.vram.clone();
        let vk_vram = vulkan.backend_mut().unwrap().snapshot_vram(&base).expect("snapshot_vram");
        for (x, expected) in [
            (10u32, 0x8000_00F0u32),
            (32, 0x8000_00F0),
            (33, 0x8000_F000),
            (64, 0x8000_F000),
            (65, 0x80F0_0000),
            (96, 0x80F0_0000),
            (97, 0x8000_F0F0),
            (120, 0x8000_F0F0),
        ] {
            let vk_px = ps2_gs::vram::read_pixel_raw(&vk_vram, 0, 2, Psm::Ct32, x, 16);
            assert_eq!(
                vk_px, expected,
                "pass 1 strip mismatch at x={x}: vk={vk_px:#010x} exp={expected:#010x}"
            );
        }

        // Now run Pass 2 (left-to-right): overlapping dirty_rect_1x triggers exactly 1 new sync.
        shift_back(&mut vulkan);
        {
            let vk = vulkan
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            let syncs = vk
                .batch
                .frame_cmds
                .iter()
                .filter(|c| matches!(c, FrameCmd::SyncRtToVram { .. }))
                .count();
            assert_eq!(
                syncs, 1,
                "4 non-overlapping left-to-right strips must emit exactly 1 SyncRtToVram, got {syncs}"
            );
        }
        let base2 = vulkan.vram.clone();
        let vk_vram2 = vulkan.backend_mut().unwrap().snapshot_vram(&base2).expect("snapshot_vram");
        for (x, expected) in [
            (10u32, 0x8000_00F0u32),
            (31, 0x8000_00F0),
            (32, 0x8000_F000),
            (63, 0x8000_F000),
            (64, 0x80F0_0000),
            (95, 0x80F0_0000),
            (96, 0x8000_F0F0),
            (120, 0x8000_F0F0),
        ] {
            let vk_px = ps2_gs::vram::read_pixel_raw(&vk_vram2, 0, 2, Psm::Ct32, x, 16);
            assert_eq!(
                vk_px, expected,
                "pass 2 strip mismatch at x={x}: vk={vk_px:#010x} exp={expected:#010x}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn vulkan_dmabuf_ring_depth_two_delivers_and_recycles_cleanly() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend = VulkanGsBackend::new(GsRenderConfig::default()).expect("init");
        if !backend.supports_dmabuf() {
            return;
        }
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);

        let (circuit, interlaced, odd) = gs.prepare_display_backend();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        vk.set_dmabuf_pipeline_depth(2);

        let mut delivered = 0usize;
        for _ in 0..10 {
            if let Some(frame) = vk.render_display_dmabuf(circuit, interlaced, odd).expect("render")
            {
                assert!(frame.id > 0);
                vk.mark_dmabuf_released(frame.id);
                delivered += 1;
            }
        }
        assert!(delivered >= 8, "depth-2 DMA-BUF pipeline must deliver at least 8 of 10 frames");
        vk.disable_dmabuf();
    }

    #[test]
    fn repeated_vram_writes_over_invalidated_rt_keep_open_draw_runs_coalesced() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::ZBUF_1, 224 | (2 << 24) | (1u64 << 32), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        // Draw to inactive post-process RT at page 420 (4x224 = 28 pages: 420..448),
        // then flush it so it stays in `rt_meta` with `has_gpu_draws == true`.
        gs.write_reg(reg::FRAME_1, 420 | (4u64 << 16), 0);
        gs.write_reg(reg::SCISSOR_1, (255u64 << 16) | (223u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_00FF, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (64u64 * 16) | ((64u64 * 16) << 16), 0);
        let _ = gs.prepare_display_backend();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let _ = vk.take_batch();

        let upload_1page = |gs: &mut Gs, page: u64, fill: u64| {
            gs.write_reg(reg::BITBLTBUF, ((page * 32) << 32) | (1u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 64 | (32u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for _ in 0..(64 * 32 / 2) {
                gs.write_reg(reg::HWREG, fill, 0);
            }
        };

        // First partial upload over page 425 invalidates RT (420, 4) once.
        upload_1page(&mut gs, 425, 0x8011_1111_8011_1111);
        let _ = gs.prepare_display_backend();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let first_inv = vk
            .take_batch()
            .frame_cmds
            .iter()
            .filter(|c| matches!(c, FrameCmd::InvalidateRt { .. }))
            .count();
        assert_eq!(first_inv, 1, "first partial upload must invalidate dirty RT once");

        // Now draw to unrelated RT (112, 8), perform another small partial upload over page 426,
        // and draw again to RT (112, 8). The second partial upload must NOT emit a duplicate
        // `InvalidateRt` or split the open `DrawRuns` on RT (112, 8).
        gs.write_reg(reg::FRAME_1, 112 | (8u64 << 16), 0);
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (32u64 * 16) | ((32u64 * 16) << 16), 0);
        upload_1page(&mut gs, 426, 0x8022_2222_8022_2222);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::XYZ2, 32u64 * 16, 0);
        gs.write_reg(reg::XYZ2, (64u64 * 16) | ((32u64 * 16) << 16), 0);

        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let batch = vk.take_batch();
        let inv_count =
            batch.frame_cmds.iter().filter(|c| matches!(c, FrameCmd::InvalidateRt { .. })).count();
        let draw_cmd_count =
            batch.frame_cmds.iter().filter(|c| matches!(c, FrameCmd::DrawRuns { .. })).count();
        assert_eq!(inv_count, 0, "already-invalidated RT must not re-emit InvalidateRt");
        assert_eq!(draw_cmd_count, 1, "open DrawRuns on unrelated RT must stay coalesced");
    }

    #[test]
    fn sync_dirty_targets_skips_earlier_rt_subsumed_by_later_full_overwrite() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::ZBUF_1, 224 | (2 << 24) | (1u64 << 32), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        // Prime both RTs so they already exist in `rt_meta` (steady-state reuse
        // without triggering initial `start_color_target` syncs).
        for (fbw, w, h) in [(2u64, 128u64, 112u64), (8u64, 512u64, 448u64)] {
            gs.write_reg(reg::FRAME_1, 392 | (fbw << 16), 0);
            gs.write_reg(reg::SCISSOR_1, ((w - 1) << 16) | ((h - 1) << 48), 0);
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, 0x8000_0000, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::XYZ2, (w * 16) | ((h * 16) << 16), 0);
        }
        let _ = gs.prepare_display_backend();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let _ = vk.take_batch();

        // Draw earlier smaller Ct32 RT at page 392 (fbw=2, h=112 -> pages 392..400).
        gs.write_reg(reg::FRAME_1, 392 | (2u64 << 16), 0);
        gs.write_reg(reg::SCISSOR_1, (127u64 << 16) | (111u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8010_2030, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (128u64 * 16) | ((112u64 * 16) << 16), 0);

        // Draw later larger Ct32 RT at page 392 (fbw=8, h=448 -> full pages 392..504).
        gs.write_reg(reg::FRAME_1, 392 | (8u64 << 16), 0);
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8040_5060, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        // Sample page 392 as Ct8H into RT (112, 8) to force RT->VRAM sync of overlapping targets.
        gs.write_reg(reg::FRAME_1, 112 | (8u64 << 16), 0);
        gs.write_reg(
            reg::TEX0_1,
            (392 * 32) | (8u64 << 14) | ((Psm::Ct8H as u64) << 20) | (9u64 << 26) | (9u64 << 30),
            0,
        );
        gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::UV, (512u64 * 16) | ((448u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let batch = vk.take_batch();
        let syncs: Vec<RtKey> = batch
            .frame_cmds
            .iter()
            .filter_map(|c| match *c {
                FrameCmd::SyncRtToVram { rt_key, .. } => Some(rt_key),
                _ => None,
            })
            .collect();
        assert_eq!(
            syncs,
            vec![RtKey { fbp_pages: 392, fbw_blocks: 8 }],
            "earlier smaller RT (392, 2) must be subsumed by later covering RT (392, 8)"
        );
    }

    #[test]
    fn sprite_uv_rect_avoids_phantom_wraparound_rt_sync() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::ZBUF_1, 224 | (2 << 24) | (1u64 << 32), 0);
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);

        // Make display RT (0, 8) dirty in VRAM (pages 0..112).
        gs.write_reg(reg::FRAME_1, 8u64 << 16, 0);
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x80AA_BBCC, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        // Draw a UV Sprite to RT (112, 8) sampling a 512x512 Ct8H texture at page 392,
        // with UV height 0..448 (pages 392..504). The unused power-of-2 padding (448..512)
        // would wrap modulo 512 onto pages 0..8 and falsely trigger a sync of RT (0, 8).
        gs.write_reg(reg::FRAME_1, 112 | (8u64 << 16), 0);
        gs.write_reg(reg::CLAMP_1, 0x05 | (511u64 << 14) | (447u64 << 34), 0);
        gs.write_reg(
            reg::TEX0_1,
            (392 * 32) | (8u64 << 14) | ((Psm::Ct8H as u64) << 20) | (9u64 << 26) | (9u64 << 30),
            0,
        );
        gs.write_reg(reg::TEX1_1, 0, 0);
        gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0);
        gs.write_reg(reg::UV, 0, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::UV, (512u64 * 16) | ((448u64 * 16) << 16), 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let batch = vk.take_batch();
        let synced_rt0 = batch.frame_cmds.iter().any(|c| {
            matches!(
                c,
                FrameCmd::SyncRtToVram { rt_key: RtKey { fbp_pages: 0, fbw_blocks: 8 }, .. }
            )
        });
        assert!(!synced_rt0, "UV Sprite sampling 0..448 at page 392 must not wrap onto RT (0, 8)");
    }

    #[test]
    fn deinterlace_specialized_variants_cover_progressive_blend_weave_and_strided_dmabuf() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        // Verify progressive RT bypass (variant 1), Blend bypass (variant 2), and
        // Weave fallback (variant 0) at 1x and 2x produce expected pixel values.
        for scale in [1u32, 2u32] {
            let cfg = GsRenderConfig {
                render_scale: scale,
                fxaa: false,
                anisotropy: 1,
                texture_filter: GsTextureFilter::Native,
                deinterlace: GsDeinterlaceMode::Blend,
            };
            let backend = VulkanGsBackend::new(cfg).expect("init VulkanGsBackend");
            let mut gs = Gs::new();
            gs.set_backend(Some(Box::new(backend)));
            gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x0);
            gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x2);
            gs.set_privileged_reg(ps2_gs::Privileged::Dispfb2, 10u64 << 9);
            gs.set_privileged_reg(
                ps2_gs::Privileged::Display2,
                (3u64 << 23) | (2559u64 << 32) | (447u64 << 44),
            );
            gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
            gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
            gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
            gs.write_reg(reg::XYOFFSET_1, 0, 0);
            gs.write_reg(reg::TEST_1, 0, 0);
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, 0x4012_3456, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16), 0);

            let mut out = Vec::new();
            let (w, h) = gs.readout_display_frame_scaled(&mut out);
            assert_eq!((w, h), (640 * scale, 448 * scale));
            let center = ((h / 2) * w + (w / 2)) as usize * 4;
            assert_eq!(
                &out[center..center + 4],
                &[0x56, 0x34, 0x12, 0xFF],
                "progressive RT bypass must preserve exact RGB and force alpha=0xFF at {scale}x"
            );

            // Switch to interlaced Blend (variant 2) and verify solid color stays exact.
            gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x3);
            gs.odd_field = false;
            gs.readout_display_frame_scaled(&mut out);
            assert_eq!(
                &out[center..center + 4],
                &[0x56, 0x34, 0x12, 0xFF],
                "interlaced Blend bypass must preserve solid color at {scale}x"
            );

            // Switch to Weave (variant 0) across alternating fields.
            let mut weave_cfg = cfg;
            weave_cfg.deinterlace = GsDeinterlaceMode::Weave;
            gs.backend_mut().unwrap().set_config(weave_cfg);
            gs.odd_field = false;
            gs.readout_display_frame_scaled(&mut out);
            gs.odd_field = true;
            gs.readout_display_frame_scaled(&mut out);
            assert_eq!(
                &out[center..center + 4],
                &[0x56, 0x34, 0x12, 0xFF],
                "interlaced Weave must preserve solid color at {scale}x"
            );
        }

        // Verify non-64-aligned strided DMA-BUF width (600 px -> row_bytes=2400, stride=2560)
        // renders cleanly in 1 pass both with and without FXAA under async DMA-BUF submission.
        #[cfg(unix)]
        for fxaa in [false, true] {
            let cfg = GsRenderConfig {
                render_scale: 1,
                fxaa,
                anisotropy: 1,
                texture_filter: GsTextureFilter::Native,
                deinterlace: GsDeinterlaceMode::Bob,
            };
            let backend = VulkanGsBackend::new(cfg).expect("init VulkanGsBackend");
            if !backend.supports_dmabuf() {
                continue;
            }
            let mut gs = Gs::new();
            gs.set_backend(Some(Box::new(backend)));
            gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x0);
            gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x2);
            gs.set_privileged_reg(ps2_gs::Privileged::Dispfb2, 10u64 << 9);
            // DW = 600 * 4 - 1 = 2399 with MAGH = 3 -> 600 px wide (non-multiple of 64).
            gs.set_privileged_reg(
                ps2_gs::Privileged::Display2,
                (3u64 << 23) | (2399u64 << 32) | (447u64 << 44),
            );
            gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
            gs.write_reg(reg::ZBUF_1, (1u64 << 32) | 0x8C, 0);
            gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
            gs.write_reg(reg::PRIM, 6, 0);
            gs.write_reg(reg::RGBAQ, 0x8033_6699, 0);
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::XYZ2, (640u64 * 16) | ((448u64 * 16) << 16), 0);

            let (circuit, interlaced, odd) = gs.prepare_display_backend();
            assert_eq!(circuit.width, 600);
            let vk = gs
                .backend_mut()
                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                .expect("VulkanGsBackend");
            assert!(vk.render_display_dmabuf(circuit, interlaced, odd).unwrap().is_none());
            for _ in 0..4 {
                let f = vk
                    .render_display_dmabuf(circuit, interlaced, odd)
                    .expect("strided async dmabuf")
                    .expect("strided dmabuf frame");
                assert_eq!(f.size, (600, 448));
                assert_eq!(f.stride, 2560);
                vk.mark_dmabuf_released(f.id);
            }
            vk.disable_dmabuf();
        }
    }

    #[test]
    fn batched_rt_and_depth_vram_syncs_preserve_disjoint_and_overlapping_order() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ALWAYS
        gs.write_reg(reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48), 0);

        // Draw to two disjoint color RTs (page 0 = red, page 32 = green) plus depth at page 64.
        gs.write_reg(reg::FRAME_1, 1u64 << 16, 0);
        gs.write_reg(reg::ZBUF_1, 64 | (1u64 << 24), 0); // Z24 at page 64
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_00FF, 0);
        gs.write_reg(reg::XYZ2, 0x1234u64 << 32, 0);
        gs.write_reg(reg::XYZ2, (64u64 * 16) | ((64u64 * 16) << 16) | (0x1234u64 << 32), 0);

        gs.write_reg(reg::FRAME_1, 32 | (1u64 << 16), 0);
        gs.write_reg(reg::ZBUF_1, 64 | (1u64 << 24) | (1u64 << 32), 0); // ZMSK=1
        gs.write_reg(reg::RGBAQ, 0x8000_FF00, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (64u64 * 16) | ((64u64 * 16) << 16), 0);

        // Snapshot VRAM triggers SyncRtToVram + SyncDepthToVram across all dirty targets.
        let vram = gs.vram.clone();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let snap = vk.snapshot_vram(&vram).expect("snapshot_vram");
        assert_eq!(ps2_gs::vram::read_pixel_raw(&snap, 0, 1, Psm::Ct32, 16, 16), 0x8000_00FF);
        assert_eq!(ps2_gs::vram::read_pixel_raw(&snap, 32 * 32, 1, Psm::Ct32, 16, 16), 0x8000_FF00);
        assert_eq!(
            ps2_gs::vram::read_pixel_raw(&snap, 64 * 32, 1, Psm::Z24, 16, 16) & 0x00FF_FFFF,
            0x1234
        );
    }

    #[test]
    fn tall_ct16_reinterpreted_rt_draws_and_syncs_above_512_lines() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ALWAYS
        gs.write_reg(reg::TEXA, 0xFFu64 << 32, 0); // TA0=0, TA1=0xFF

        // Step 1: Fill a 512x448 PSMCT32 scratch RT at page 0x188 (112 pages) with G=0xE0.
        gs.write_reg(reg::FRAME_1, 0x188 | (8u64 << 16), 0);
        gs.write_reg(reg::ZBUF_1, 0xE0 | (1u64 << 24) | (1u64 << 32), 0); // Z24, ZMSK=1
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0); // untextured Sprite
        gs.write_reg(reg::RGBAQ, 0x0000_E000, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        // Step 2: Reinterpret the same 112 pages as 512x896 PSMCT16 (tbp=0x3100) and
        // shift +8px right to copy each 32-bit pixel's G byte into its A byte (RE4 fog pass).
        let fb_ct16 = 0x188 | (8u64 << 16) | (2u64 << 24) | (0x3FFFu64 << 32);
        let tex0_ct16 = 0x3100u64
            | (8u64 << 14)
            | (2u64 << 20)
            | (9u64 << 26)
            | (10u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35); // 512x1024 Ct16, TCC=RGBA, TFX=DECAL
        let clamp_896 = 0xAu64 | (511u64 << 14) | (895u64 << 34);
        gs.write_reg(reg::FRAME_1, fb_ct16, 0);
        gs.write_reg(reg::TEX0_1, tex0_ct16, 0);
        gs.write_reg(reg::TEX1_1, 0, 0);
        gs.write_reg(reg::CLAMP_1, clamp_896, 0);
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (895u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8), 0); // textured UV Sprite
        gs.write_reg(reg::UV, 8u64 | (8u64 << 16), 0);
        gs.write_reg(reg::XYZ2, 8u64 * 16, 0);
        gs.write_reg(reg::UV, (512u64 * 16 + 8) | ((896u64 * 16 + 8) << 16), 0);
        gs.write_reg(reg::XYZ2, (520u64 * 16) | ((896u64 * 16) << 16), 0);

        let vram = gs.vram.clone();
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let snap = vk.snapshot_vram(&vram).expect("snapshot_vram");

        // Both above (y=100) and below (y=256, y=400) the old 512-line Ct16 / 256-line Ct32
        // boundary must have received A=0xE0 from the +8px Ct16 copy.
        for &y in &[100u32, 255, 256, 400] {
            let px = ps2_gs::vram::read_pixel_raw(&snap, 0x188 * 32, 8, Psm::Ct32, 32, y);
            assert_eq!(
                (px >> 24) & 0xFF,
                0xE0,
                "alpha byte at y={y} must reflect tall Ct16 pass (got {px:#010x})"
            );
        }
    }

    #[test]
    fn local_to_local_copies_gpu_rt_on_gpu_and_falls_back_for_subrects() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, (1u64 << 16) | (1u64 << 17), 0); // ZTE=1, ALWAYS
        gs.write_reg(reg::SCISSOR_1, (511u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::ZBUF_1, 0x180 | (1u64 << 24) | (1u64 << 32), 0);

        // Draw black into fbp=0x00 so `color_rts[0x00].has_gpu_draws == true`.
        gs.write_reg(reg::FRAME_1, 8u64 << 16, 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_0000, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        // Draw solid color 0x8033_66CC (R=0xCC, G=0x66, B=0x33) into fbp=0x80.
        gs.write_reg(reg::FRAME_1, 0x80 | (8u64 << 16), 0);
        gs.write_reg(reg::RGBAQ, 0x8033_66CC, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (512u64 * 16) | ((448u64 * 16) << 16), 0);

        let upload_before = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend")
            .total_vram_upload_bytes;

        // Copy all 112 pages from fbp=0x80 (block 0x1000) to fbp=0x00 in 4 x 28-page
        // 64x896 Ct32 strips (matching MGS2's intro fade TRXDIR=2 pattern).
        for strip in 0..4u64 {
            let sbp = 0x1000 + strip * 0x380;
            let dbp = strip * 0x380;
            let bitblt = sbp | (1u64 << 16) | (dbp << 32) | (1u64 << 48);
            gs.write_reg(reg::BITBLTBUF, bitblt, 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 64u64 | (896u64 << 32), 0);
            gs.write_reg(reg::TRXDIR, 2, 0);
        }

        let upload_after = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend")
            .total_vram_upload_bytes;
        assert_eq!(
            upload_before, upload_after,
            "whole-page TRXDIR=2 must copy on GPU without CPU->GPU VRAM upload"
        );

        // Display readout of fbp=0x00 must show the freshly copied color (not old black RT).
        gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x0);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x1);
        gs.set_privileged_reg(ps2_gs::Privileged::Dispfb1, 8u64 << 9); // fbp=0x00, fbw=8, Ct32
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display1,
            (3u64 << 23) | ((512u64 * 4 - 1) << 32) | (447u64 << 44),
        );
        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (512, 448));
        let center = (224 * 512 + 256) * 4;
        assert_eq!(
            &rgba[center..center + 3],
            &[0xCC, 0x66, 0x33],
            "display of fbp=0x00 must reflect GPU TRXDIR=2 copy"
        );

        // Snapshot VRAM must also see the copied pixels at fbp=0x00.
        let vram = gs.vram.clone();
        let snap = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend")
            .snapshot_vram(&vram)
            .expect("snapshot_vram");
        assert_eq!(ps2_gs::vram::read_pixel_raw(&snap, 0, 8, Psm::Ct32, 256, 224), 0x8033_66CC);

        // Sub-rect fallback (16x16 at (8, 8) -> fbp=0x100 (16, 16)) must sync GPU
        // pixels and copy fresh data rather than stale CPU VRAM.
        let sub_bitblt = (0x1000u64) | (8u64 << 16) | ((0x2000u64) << 32) | (8u64 << 48);
        gs.write_reg(reg::BITBLTBUF, sub_bitblt, 0);
        gs.write_reg(reg::TRXPOS, 8u64 | (8u64 << 16) | (16u64 << 32) | (16u64 << 48), 0);
        gs.write_reg(reg::TRXREG, 16u64 | (16u64 << 32), 0);
        gs.write_reg(reg::TRXDIR, 2, 0);
        let sub_px = ps2_gs::vram::read_pixel_raw(&gs.vram, 0x2000, 8, Psm::Ct32, 20, 20);
        assert_eq!(sub_px, 0x8033_66CC, "sub-rect TRXDIR=2 fallback must copy fresh GPU pixels");
    }

    #[test]
    fn tall_vram_clear_does_not_cause_false_invalidation_during_normal_rendering() {
        let Ok(devices) = enumerate_devices() else {
            return;
        };
        if devices.is_empty() {
            return;
        }
        let backend =
            VulkanGsBackend::new(GsRenderConfig::default()).expect("init VulkanGsBackend");
        let mut gs = Gs::new();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::XYOFFSET_1, 0, 0);
        gs.write_reg(reg::TEST_1, 0, 0);
        gs.write_reg(reg::ZBUF_1, 0x118 | (1u64 << 32), 0); // ZMSK=1

        let upload_tex_pages = |gs: &mut Gs, start_page: u64, pages: u64, fill: u64| {
            gs.write_reg(reg::BITBLTBUF, ((start_page * 32) << 32) | (1u64 << 48), 0);
            gs.write_reg(reg::TRXPOS, 0, 0);
            gs.write_reg(reg::TRXREG, 64 | ((pages * 32) << 32), 0);
            gs.write_reg(reg::TRXDIR, 0, 0);
            for _ in 0..(64 * pages * 32 / 2) {
                gs.write_reg(reg::HWREG, fill, 0);
            }
        };

        // Step 1: Startup 4 MiB VRAM clear sprite into fbp=0, fbw=10, PSMCT32, y=0..1639
        // (grows RT (0, 10) to 2048 lines and covers all 512 VRAM pages).
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (1638u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x0000_0000, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (640u64 << 4) | ((1639u64 << 4) << 16), 0);

        // Step 2: Streaming texture upload to pages 420..428 (outside 640x448 framebuffer
        // pages 0..140, but overlapped by the startup 1639-line clear).
        upload_tex_pages(&mut gs, 420, 8, 0x8011_2233_8011_2233);

        // Step 3: Normal gameplay frame into fbp=0, fbw=10 (640x448, even with generous
        // SCAY1=2047): draw green 3D scene covering 640x448, then upload a mid-frame HUD
        // texture at pages 420..428, then draw a small red HUD sprite at (0..32, 0..32).
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (2047u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_CC00, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (640u64 << 4) | ((448u64 << 4) << 16), 0);

        upload_tex_pages(&mut gs, 420, 8, 0x8044_5566_8044_5566);

        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8000_00EE, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (32u64 << 4) | ((32u64 << 4) << 16), 0);

        // Display fbp=0 (640x448): scene pixel (320, 224) must still be green (0x00, 0xCC, 0x00),
        // not wiped black by a false invalidation from pages 420..428, and HUD pixel (16, 16)
        // must be red (0xEE, 0x00, 0x00).
        gs.set_privileged_reg(ps2_gs::Privileged::Smode2, 0x0);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x1);
        gs.set_privileged_reg(ps2_gs::Privileged::Dispfb1, 10u64 << 9);
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display1,
            (3u64 << 23) | ((640u64 * 4 - 1) << 32) | (447u64 << 44),
        );
        let mut rgba = Vec::new();
        let (w, h) = gs.readout_display_frame_scaled(&mut rgba);
        assert_eq!((w, h), (640, 448));
        let scene = (224 * 640 + 320) * 4;
        assert_eq!(
            &rgba[scene..scene + 3],
            &[0x00, 0xCC, 0x00],
            "mid-frame upload to pages 420..428 must not falsely invalidate 640x448 RT at fbp=0"
        );
        let hud = (16 * 640 + 16) * 4;
        assert_eq!(&rgba[hud..hud + 3], &[0xEE, 0x00, 0x00], "HUD sprite must render on top");
    }

    #[test]
    fn empty_async_batch_submits_do_not_leak_lent_upload_buffers_or_vulkan_device() {
        let Ok(backend) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        let mut gs = Gs::default();
        gs.set_backend(Some(Box::new(backend)));
        gs.write_reg(reg::FRAME_1, 10u64 << 16, 0);
        gs.write_reg(reg::SCISSOR_1, (639u64 << 16) | (447u64 << 48), 0);
        gs.write_reg(reg::PRIM, 6, 0);
        gs.write_reg(reg::RGBAQ, 0x8022_4466, 0);
        gs.write_reg(reg::XYZ2, 0, 0);
        gs.write_reg(reg::XYZ2, (64u64 << 4) | ((64u64 << 4) << 16), 0);
        gs.set_privileged_reg(ps2_gs::Privileged::Pmode, 0x1);
        gs.set_privileged_reg(ps2_gs::Privileged::Dispfb1, 10u64 << 9);
        gs.set_privileged_reg(
            ps2_gs::Privileged::Display1,
            (3u64 << 23) | ((640u64 * 4 - 1) << 32) | (447u64 << 44),
        );
        let mut rgba = Vec::new();
        // Run two frames so recycled batches acquire lent host-visible Vulkan buffers.
        for _ in 0..2 {
            gs.write_reg(reg::XYZ2, 0, 0);
            gs.write_reg(reg::XYZ2, (64u64 << 4) | ((64u64 << 4) << 16), 0);
            let _ = gs.readout_display_frame_scaled(&mut rgba);
        }
        let vk = gs
            .backend_mut()
            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
            .expect("VulkanGsBackend");
        let had_lent_before = vk.batch.vtx_staging.is_in_lent()
            || vk.batch.idx_staging.is_in_lent()
            || vk.batch.meta_staging.is_in_lent()
            || vk.batch.vram_stage.is_in_lent();
        // Repeated empty async flushes must not swap out and drop batches holding lent buffers.
        for _ in 0..32 {
            vk.submit_batch_async();
        }
        let has_lent_after = vk.batch.vtx_staging.is_in_lent()
            || vk.batch.idx_staging.is_in_lent()
            || vk.batch.meta_staging.is_in_lent()
            || vk.batch.vram_stage.is_in_lent();
        assert_eq!(
            has_lent_after, had_lent_before,
            "empty submit_batch_async must preserve the active batch and its lent Vulkan buffers"
        );
        // Dropping `gs` triggers `VulkanGsBackend::drop` -> `GsCmd::Shutdown`, where
        // `debug_assert_eq!(self.ctx.lent_count(), 0)` verifies zero leaked buffers and clean
        // `VkDevice` teardown.
        drop(gs);
    }
}
