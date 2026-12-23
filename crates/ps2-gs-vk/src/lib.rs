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

use core::any::Any;
use std::collections::HashMap;

use ash::vk;
use ps2_gs::backend::{GsBackend, GsDeinterlaceMode, GsDrawPrim, GsRenderConfig, GsTextureFilter};
use ps2_gs::crtc::DisplayCircuit;
use ps2_gs::regs::{PrimType, TestConfig, Tex0Config, Vertex};
use ps2_gs::texture::{ClampConfig, ClutCache};
use ps2_gs::vram::{Psm, VRAM_LEN};

#[cfg(unix)]
use crate::share::SharedRing;
#[cfg(unix)]
pub use crate::share::{SharedBufferExport, SharedFrame, SharedPresent};
use crate::vulkan::{
    Buffer, BufferMem, ComputePipeline, GraphicsPipelines, Image2D, PipelineKey, RenderPassState,
    VkContext,
};
pub use crate::vulkan::{DeviceInfo, DeviceKind, DynamicStateLevel, enumerate_devices};

/// Default render target height in 1x GS pixels (covers NTSC 448 and PAL 512).
const RT_HEIGHT_1X: u32 = 512;
/// Initial vertex buffer capacity (65,536 vertices = 3 MiB).
const INITIAL_VTX_CAP: usize = 65_536;
/// Initial draw metadata buffer capacity (16,384 primitives = 512 KiB).
const INITIAL_META_CAP: usize = 16_384;
/// Initial CLUT snapshot pool capacity (512 slots x 512 words = 1 MiB).
const INITIAL_CLUT_SLOTS: usize = 512;
/// Stride of one packed vertex in bytes (`pos_z_fog(16) + rgba(16) + stq(12) + meta_idx(4)`).
const VTX_BYTES: usize = 48;
/// Stride of one packed vertex in `u32` words (`48 / 4 = 12`).
const VTX_WORDS: usize = VTX_BYTES / 4;
/// Stride of one packed `DrawMeta` in bytes (8 x `u32`).
const META_BYTES: usize = 32;
/// Stride of one packed `DrawMeta` in `u32` words (`32 / 4 = 8`).
const META_WORDS: usize = META_BYTES / 4;
/// Words per CLUT snapshot slot (512 RGBA8888 entries).
const CLUT_SLOT_WORDS: usize = 512;

#[derive(Clone, Copy)]
struct CachedDrawVal {
    state_gen: u64,
    clut_gen: u64,
    zpsm: Psm,
    use_uv: bool,
    gouraud: bool,
    meta_idx: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RtKey {
    fbp_pages: u32,
    fbw_blocks: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZbKey {
    zbp_pages: u32,
    fbw_blocks: u32,
}

struct ColorRt {
    image: Image2D,
    ds_blit: vk::DescriptorSet,
    /// Per-slot graphics descriptor sets binding this RT at binding 3 (`rt_tex`)
    /// so subsequent draws can sample it directly at full `render_scale`x resolution.
    ds_gfx: [vk::DescriptorSet; 2],
    width_1x: u32,
    height_1x: u32,
    /// Active rendered height in 1x GS pixels (derived from scissor/draw bounds),
    /// preventing NTSC 448px or 256px RTT targets from falsely claiming 512px VRAM pages.
    used_height_1x: u32,
    psm: Psm,
    /// True when GPU draws modified this RT since last downsample to `vram_ssbo`.
    dirty_in_vram: bool,
    /// True when this RT has been rendered to by GPU (eligible for upscaled display).
    has_gpu_draws: bool,
    /// True when CPU VRAM writes overwrote pages in this RT and must be blitted into
    /// the GPU RT (`vram_blit.comp` mode 0) before the next GPU draw pass on this RT.
    needs_vram_upload: bool,
}

struct DepthRt {
    image: Image2D,
}

#[derive(Clone, Copy)]
struct DrawRun {
    rt_key: RtKey,
    zb_key: ZbKey,
    /// Optional upscaled GPU RT sampled directly via `rt_tex` (binding 3) instead
    /// of downsampling to 1x `vram_buf`.
    sampled_rt: Option<RtKey>,
    fb_psm: Psm,
    key: PipelineKey,
    /// Optional second-pass pipeline for `ATE` with `AFAIL = 1/2/3`, replaying
    /// the exact same `[first_vertex..first_vertex + vertex_count]` slice with
    /// `pc.invert_ate = 1` so 2-pass triangle strips coalesce into one run.
    pass2_key: Option<PipelineKey>,
    scissor_1x: [i32; 4],
    blend_fix: f32,
    first_vertex: u32,
    vertex_count: u32,
}

#[derive(Clone, Copy)]
enum FrameCmd {
    VramCopy { src_off: u64, dst_off: u64, size: u64 },
    DrawRuns { run_start: usize, run_end: usize },
    SyncRtToVram { rt_key: RtKey, height_1x: u32, psm: Psm },
    UploadVramToRt { rt_key: RtKey },
    SyncVramToDepth { zb_key: ZbKey, zpsm: Psm, width_1x: u32, height_1x: u32 },
}

/// Per-frame host-visible staging/readback buffers and descriptor sets so one
/// frame can execute asynchronously on the GPU while the CPU records the next.
struct FrameSlot {
    vram_stage: Buffer,
    vtx_buf: Buffer,
    meta_buf: Buffer,
    clut_buf: Buffer,
    out_readback: Buffer,
    ds_gfx: vk::DescriptorSet,
    ds_deint: vk::DescriptorSet,
    ds_fxaa: vk::DescriptorSet,
    in_flight: bool,
    pending_dims: (u32, u32),
    pending_bytes: usize,
}

/// Hardware Vulkan 1.1 Graphics Synthesizer backend.
pub struct VulkanGsBackend {
    ctx: VkContext,
    config: GsRenderConfig,
    gfx: GraphicsPipelines,
    cp_vram_blit: ComputePipeline,
    cp_deinterlace: ComputePipeline,
    cp_fxaa: ComputePipeline,

    // Persistent device-local GPU storage buffers.
    vram_buf: Buffer,
    vram_readback: Buffer,
    out_buf_a: Buffer,
    out_buf_b: Buffer,
    /// Three half-height raw interlaced field buffers rotated `(prev_same, prev_opp, cur_out)`.
    field_hist: [Buffer; 3],
    field_hist_idx: usize,
    out_buf_pixels: usize,
    prev_deint_dims: Option<(u32, u32)>,
    prev_deint_fields: u8,
    prev_deint_odd: bool,

    // Double-buffered per-frame host-visible upload/readback slots.
    slots: [FrameSlot; 2],
    cur_slot: usize,

    // Shared compute descriptor sets.
    ds_blit: vk::DescriptorSet,

    // Cached upscaled render targets, depth targets, and framebuffers.
    color_rts: HashMap<RtKey, ColorRt>,
    depth_rts: HashMap<ZbKey, DepthRt>,
    framebuffers: HashMap<(RtKey, ZbKey), vk::Framebuffer>,
    dummy_rt: Image2D,

    // CPU-side staging queues flushed before RTT, readback, or display present.
    vtx_staging: Vec<u32>,
    meta_staging: Vec<u32>,
    clut_staging: Vec<u32>,
    clut_hashes: Vec<u64>,
    last_clut_gen: u64,
    last_clut_slot: u32,
    last_tex0_state: Option<(u64, RtKey, Option<RtKey>)>,
    last_rt_mark: Option<(RtKey, Psm, i32)>,
    last_meta: Option<([u32; 8], u32)>,
    last_draw_cache: Option<CachedDrawVal>,
    /// Render targets with queued draws not yet synced back to `vram_buf`: `(psm, max_height_1x)`.
    pending_dirty_rts: HashMap<RtKey, (Psm, u32)>,
    /// 512-bit summary mask of VRAM pages covered by any dirty RT in
    /// `pending_dirty_rts` or `color_rts` (for O(1) `find_overlapping_dirty_rt` rejection).
    dirty_rt_pages: [u64; 8],
    runs: Vec<DrawRun>,
    frame_cmds: Vec<FrameCmd>,
    cmd_run_cursor: usize,
    /// Bytes currently staged directly inside `slots[cur_slot].vram_stage`.
    vram_stage_len: usize,
    /// Reusable per-frame scratch buffers to avoid heap allocations in `prepare_and_record_draws`.
    copy_batch_scratch: Vec<vk::BufferCopy>,
    run_fbs_scratch: Vec<vk::Framebuffer>,
    run_pipes_scratch: Vec<(vk::Pipeline, Option<vk::Pipeline>)>,
    /// 512-bit summary mask of 8 KiB GS VRAM pages with at least one dirty 256-byte block.
    dirty_vram_pages: [u64; 8],
    /// Per-page 32-bit mask of dirty 256-byte GS blocks (`512 * 32 * 256 = 4 MiB`).
    dirty_vram_blocks: [u32; 512],
    has_dirty_vram_pages: bool,
    /// 512-bit mask of VRAM pages referenced by queued draws in `self.runs`.
    sampled_vram_pages: [u64; 8],
    /// 512-bit mask of VRAM pages targeted as color RTs by queued draws in `self.runs`.
    queued_rt_pages: [u64; 8],
    /// 512-bit mask of VRAM pages overwritten in GPU `vram_buf` by RT->VRAM syncs
    /// (so `cpu_vram_shadow` no longer reflects GPU `vram_buf` for these pages).
    gpu_overwritten_vram_pages: [u64; 8],
    cpu_vram_shadow: Vec<u8>,
    active_scale: u32,
    #[cfg(unix)]
    shared_ring: SharedRing,
    /// Total GPU flushes executed (useful for diagnostics/benchmarks).
    pub flush_count: u64,
    /// Total hardware vertices rasterized.
    pub total_vertices: u64,
    /// Total CPU VRAM bytes staged for GPU upload (useful for diagnostics).
    pub total_vram_upload_bytes: u64,
}

impl VulkanGsBackend {
    /// Initializes a headless Vulkan 1.1 GS backend with `config`.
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
        mut config: GsRenderConfig,
    ) -> Result<Self, String> {
        config.render_scale = config.render_scale.clamp(1, 8);
        config.anisotropy = config.anisotropy.clamp(1, 16);

        let ctx = VkContext::new(preferred_device)?;
        let mut gfx = ctx.create_graphics_pipelines(shaders::RASTER_VERT, shaders::RASTER_FRAG)?;
        ctx.prewarm_gfx_pipelines(&mut gfx)?;
        let cp_vram_blit = ctx.create_compute_pipeline(
            shaders::VRAM_BLIT_COMP,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
            32,
        )?;
        let cp_deinterlace = ctx.create_compute_pipeline(
            shaders::DEINTERLACE_COMP,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
            56,
        )?;
        let cp_fxaa = ctx.create_compute_pipeline(
            shaders::FXAA_COMP,
            &[vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER],
            16,
        )?;

        let vram_buf = ctx.create_buffer(
            VRAM_LEN as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::DeviceLocal,
        )?;
        let vram_readback = ctx.create_buffer(
            VRAM_LEN as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            BufferMem::HostReadback,
        )?;

        let init_pixels = (640 * config.render_scale * 512 * config.render_scale) as usize;
        let out_bytes = (init_pixels * 4) as u64;
        let out_buf_a = ctx.create_buffer(
            out_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::DeviceLocal,
        )?;
        let out_buf_b = ctx.create_buffer(
            out_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::DeviceLocal,
        )?;
        let field_bytes = (init_pixels.div_ceil(2).max(1) * 4) as u64;
        let field_hist = [
            ctx.create_buffer(
                field_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::DeviceLocal,
            )?,
            ctx.create_buffer(
                field_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::DeviceLocal,
            )?,
            ctx.create_buffer(
                field_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::DeviceLocal,
            )?,
        ];

        let dummy_rt = ctx.create_image_2d(
            16,
            16,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;

        let make_slot = || -> Result<FrameSlot, String> {
            let vram_stage = ctx.create_buffer(
                VRAM_LEN as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                BufferMem::HostUpload,
            )?;
            let vtx_buf = ctx.create_buffer(
                (INITIAL_VTX_CAP * VTX_BYTES) as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                BufferMem::HostUpload,
            )?;
            let meta_buf = ctx.create_buffer(
                (INITIAL_META_CAP * META_BYTES) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::HostUpload,
            )?;
            let clut_buf = ctx.create_buffer(
                (INITIAL_CLUT_SLOTS * CLUT_SLOT_WORDS * 4) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::HostUpload,
            )?;
            let out_readback = ctx.create_buffer(
                out_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                BufferMem::HostReadback,
            )?;
            let ds_gfx = ctx.alloc_descriptor_set(gfx.set_layout)?;
            ctx.write_desc_ssbo(ds_gfx, 0, &vram_buf);
            ctx.write_desc_ssbo(ds_gfx, 1, &clut_buf);
            ctx.write_desc_ssbo(ds_gfx, 2, &meta_buf);
            ctx.write_desc_storage_image(ds_gfx, 3, &dummy_rt);

            let ds_deint = ctx.alloc_descriptor_set(cp_deinterlace.set_layout)?;
            ctx.write_desc_ssbo(ds_deint, 0, &vram_buf);
            ctx.write_desc_storage_image(ds_deint, 1, &dummy_rt);
            ctx.write_desc_ssbo(ds_deint, 2, &out_buf_a);
            ctx.write_desc_ssbo(ds_deint, 3, &field_hist[2]);
            ctx.write_desc_ssbo(ds_deint, 4, &field_hist[1]);
            ctx.write_desc_ssbo(ds_deint, 5, &field_hist[0]);

            let ds_fxaa = ctx.alloc_descriptor_set(cp_fxaa.set_layout)?;
            ctx.write_desc_ssbo(ds_fxaa, 0, &out_buf_a);
            ctx.write_desc_ssbo(ds_fxaa, 1, &out_buf_b);
            Ok(FrameSlot {
                vram_stage,
                vtx_buf,
                meta_buf,
                clut_buf,
                out_readback,
                ds_gfx,
                ds_deint,
                ds_fxaa,
                in_flight: false,
                pending_dims: (0, 0),
                pending_bytes: 0,
            })
        };
        let slots = [make_slot()?, make_slot()?];

        let ds_blit = ctx.alloc_descriptor_set(cp_vram_blit.set_layout)?;
        ctx.write_desc_ssbo(ds_blit, 0, &vram_buf);
        ctx.write_desc_storage_image(ds_blit, 1, &dummy_rt);
        ctx.write_desc_ssbo(ds_blit, 2, &out_buf_b);

        let mut backend = Self {
            ctx,
            config,
            gfx,
            cp_vram_blit,
            cp_deinterlace,
            cp_fxaa,
            vram_buf,
            vram_readback,
            out_buf_a,
            out_buf_b,
            field_hist,
            field_hist_idx: 0,
            out_buf_pixels: init_pixels,
            prev_deint_dims: None,
            prev_deint_fields: 0,
            prev_deint_odd: false,
            slots,
            cur_slot: 0,
            ds_blit,
            color_rts: HashMap::new(),
            depth_rts: HashMap::new(),
            framebuffers: HashMap::new(),
            dummy_rt,
            vtx_staging: Vec::with_capacity(INITIAL_VTX_CAP * VTX_WORDS),
            meta_staging: Vec::with_capacity(INITIAL_META_CAP * META_WORDS),
            clut_staging: Vec::with_capacity(32 * CLUT_SLOT_WORDS),
            clut_hashes: Vec::with_capacity(32),
            last_clut_gen: 0,
            last_clut_slot: 0,
            last_tex0_state: None,
            last_rt_mark: None,
            last_meta: None,
            last_draw_cache: None,
            pending_dirty_rts: HashMap::new(),
            dirty_rt_pages: [0; 8],
            runs: Vec::with_capacity(1024),
            frame_cmds: Vec::with_capacity(64),
            cmd_run_cursor: 0,
            vram_stage_len: 0,
            copy_batch_scratch: Vec::with_capacity(128),
            run_fbs_scratch: Vec::with_capacity(256),
            run_pipes_scratch: Vec::with_capacity(256),
            dirty_vram_pages: [u64::MAX; 8],
            dirty_vram_blocks: [u32::MAX; 512],
            has_dirty_vram_pages: true,
            sampled_vram_pages: [0; 8],
            queued_rt_pages: [0; 8],
            gpu_overwritten_vram_pages: [0; 8],
            cpu_vram_shadow: vec![0u8; VRAM_LEN],
            active_scale: config.render_scale,
            #[cfg(unix)]
            shared_ring: SharedRing::new(),
            flush_count: 0,
            total_vertices: 0,
            total_vram_upload_bytes: 0,
        };
        // Transition dummy_rt once to GENERAL layout.
        backend.ctx.begin_cmd()?;
        backend.ctx.cmd_clear_color_image(&mut backend.dummy_rt);
        backend.ctx.cmd_transition_image(&mut backend.dummy_rt, vk::ImageLayout::GENERAL);
        backend.ctx.submit_and_wait()?;
        Ok(backend)
    }

    /// Returns the active Vulkan adapter name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    /// Returns the active Vulkan adapter kind.
    #[must_use]
    pub fn device_kind(&self) -> DeviceKind {
        self.ctx.device_kind
    }

    /// Returns the active extended dynamic state capability level.
    #[must_use]
    pub fn dynamic_state_level(&self) -> DynamicStateLevel {
        self.ctx.dynamic_state
    }

    /// Returns the number of compiled graphics pipelines cached in this session.
    #[must_use]
    pub fn compiled_gfx_pipelines(&self) -> usize {
        self.gfx.compiled_count()
    }

    /// Returns the Vulkan physical device UUID (`VkPhysicalDeviceIDProperties`).
    #[must_use]
    pub fn device_uuid(&self) -> [u8; 16] {
        self.ctx.device_uuid
    }

    /// Returns the Vulkan driver UUID (`VkPhysicalDeviceIDProperties`).
    #[must_use]
    pub fn driver_uuid(&self) -> [u8; 16] {
        self.ctx.driver_uuid
    }

    /// Returns `true` when opaque-FD external memory and semaphore sharing is
    /// supported on this Vulkan device.
    #[must_use]
    pub fn supports_sharing(&self) -> bool {
        self.ctx.supports_external_fd()
    }

    /// Marks shared buffer `id` as released by OpenGL so it may be reused.
    #[cfg(unix)]
    pub fn mark_shared_released(&mut self, id: u32) {
        self.shared_ring.mark_released(id);
    }

    /// Tears down the external-memory shared buffer ring and waits for GPU idle.
    #[cfg(unix)]
    pub fn disable_sharing(&mut self) {
        self.wait_all_in_flight();
        self.shared_ring.destroy_all(&self.ctx);
    }

    /// Waits for a specific frame slot if it is still executing on the GPU.
    fn wait_slot_if_in_flight(&mut self, slot: usize) -> Result<(), String> {
        let s = slot & 1;
        if self.slots[s].in_flight {
            self.ctx.wait_slot(s)?;
            self.slots[s].in_flight = false;
        }
        Ok(())
    }

    /// Waits for any asynchronously submitted frame slots to complete on the GPU.
    fn wait_all_in_flight(&mut self) {
        for s in 0..2 {
            if self.slots[s].in_flight {
                let _ = self.ctx.wait_slot(s);
                self.slots[s].in_flight = false;
            }
        }
    }

    fn destroy_all_rts(&mut self) {
        self.wait_all_in_flight();
        self.ctx.wait_idle();
        for (_, fb) in self.framebuffers.drain() {
            self.ctx.destroy_framebuffer(fb);
        }
        for (_, rt) in self.color_rts.drain() {
            self.ctx.free_descriptor_set(rt.ds_blit);
            self.ctx.free_descriptor_set(rt.ds_gfx[0]);
            self.ctx.free_descriptor_set(rt.ds_gfx[1]);
            self.ctx.destroy_image_2d(rt.image);
        }
        for (_, zb) in self.depth_rts.drain() {
            self.ctx.destroy_image_2d(zb.image);
        }
    }

    fn ensure_out_buffers(&mut self, pixels: usize) -> Result<(), String> {
        if pixels <= self.out_buf_pixels {
            return Ok(());
        }
        self.wait_all_in_flight();
        self.ctx.wait_idle();
        let bytes = (pixels * 4) as u64;
        let new_a = self.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::DeviceLocal,
        )?;
        let new_b = self.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::DeviceLocal,
        )?;
        let field_bytes = (pixels.div_ceil(2).max(1) * 4) as u64;
        let new_hist = [
            self.ctx.create_buffer(
                field_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::DeviceLocal,
            )?,
            self.ctx.create_buffer(
                field_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::DeviceLocal,
            )?,
            self.ctx.create_buffer(
                field_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::DeviceLocal,
            )?,
        ];
        let new_rb0 = self.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            BufferMem::HostReadback,
        )?;
        let new_rb1 = self.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            BufferMem::HostReadback,
        )?;
        let old_a = std::mem::replace(&mut self.out_buf_a, new_a);
        let old_b = std::mem::replace(&mut self.out_buf_b, new_b);
        let old_hist = std::mem::replace(&mut self.field_hist, new_hist);
        let old_rb0 = std::mem::replace(&mut self.slots[0].out_readback, new_rb0);
        let old_rb1 = std::mem::replace(&mut self.slots[1].out_readback, new_rb1);
        self.ctx.destroy_buffer(old_a);
        self.ctx.destroy_buffer(old_b);
        for b in old_hist {
            self.ctx.destroy_buffer(b);
        }
        self.ctx.destroy_buffer(old_rb0);
        self.ctx.destroy_buffer(old_rb1);
        self.out_buf_pixels = pixels;
        self.prev_deint_dims = None;
        self.prev_deint_fields = 0;
        self.field_hist_idx = 0;
        for slot in &self.slots {
            self.ctx.write_desc_ssbo(slot.ds_deint, 2, &self.out_buf_a);
            self.ctx.write_desc_ssbo(slot.ds_deint, 3, &self.field_hist[2]);
            self.ctx.write_desc_ssbo(slot.ds_deint, 4, &self.field_hist[1]);
            self.ctx.write_desc_ssbo(slot.ds_deint, 5, &self.field_hist[0]);
            self.ctx.write_desc_ssbo(slot.ds_fxaa, 0, &self.out_buf_a);
            self.ctx.write_desc_ssbo(slot.ds_fxaa, 1, &self.out_buf_b);
        }
        self.ctx.write_desc_ssbo(self.ds_blit, 2, &self.out_buf_b);
        for rt in self.color_rts.values() {
            self.ctx.write_desc_ssbo(rt.ds_blit, 2, &self.out_buf_b);
        }
        Ok(())
    }

    fn ensure_vram_stage_cap(&mut self, slot: usize, needed: usize) -> Result<(), String> {
        let s = slot & 1;
        if (needed as u64) <= self.slots[s].vram_stage.size {
            return Ok(());
        }
        self.wait_slot_if_in_flight(s)?;
        let cap = (needed as u64).next_power_of_two();
        let mut nb = self.ctx.create_buffer(
            cap,
            vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::HostUpload,
        )?;
        let keep = self.vram_stage_len;
        if keep > 0
            && let (Some(src), Some(dst)) = (self.slots[s].vram_stage.as_slice(), nb.as_mut_slice())
        {
            dst[..keep].copy_from_slice(&src[..keep]);
        }
        let old = std::mem::replace(&mut self.slots[s].vram_stage, nb);
        self.ctx.destroy_buffer(old);
        Ok(())
    }

    fn ensure_staging_gpu_buffers(&mut self, slot: usize) -> Result<(), String> {
        let s = slot & 1;
        let vtx_bytes = (self.vtx_staging.len() * 4) as u64;
        if vtx_bytes > self.slots[s].vtx_buf.size {
            self.wait_slot_if_in_flight(s)?;
            let cap = vtx_bytes.next_power_of_two();
            let nb = self.ctx.create_buffer(
                cap,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                BufferMem::HostUpload,
            )?;
            let old = std::mem::replace(&mut self.slots[s].vtx_buf, nb);
            self.ctx.destroy_buffer(old);
        }
        let meta_bytes = (self.meta_staging.len() * 4) as u64;
        if meta_bytes > self.slots[s].meta_buf.size {
            self.wait_slot_if_in_flight(s)?;
            let cap = meta_bytes.next_power_of_two();
            let nb = self.ctx.create_buffer(
                cap,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::HostUpload,
            )?;
            let old = std::mem::replace(&mut self.slots[s].meta_buf, nb);
            self.ctx.destroy_buffer(old);
            self.ctx.write_desc_ssbo(self.slots[s].ds_gfx, 2, &self.slots[s].meta_buf);
            for rt in self.color_rts.values() {
                self.ctx.write_desc_ssbo(rt.ds_gfx[s], 2, &self.slots[s].meta_buf);
            }
        }
        let clut_bytes = (self.clut_staging.len() * 4) as u64;
        if clut_bytes > self.slots[s].clut_buf.size {
            self.wait_slot_if_in_flight(s)?;
            let cap = clut_bytes.next_power_of_two();
            let nb = self.ctx.create_buffer(
                cap,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                BufferMem::HostUpload,
            )?;
            let old = std::mem::replace(&mut self.slots[s].clut_buf, nb);
            self.ctx.destroy_buffer(old);
            self.ctx.write_desc_ssbo(self.slots[s].ds_gfx, 1, &self.slots[s].clut_buf);
            for rt in self.color_rts.values() {
                self.ctx.write_desc_ssbo(rt.ds_gfx[s], 1, &self.slots[s].clut_buf);
            }
        }
        Ok(())
    }

    fn ensure_rt_and_depth(
        &mut self,
        rt_key: RtKey,
        zb_key: ZbKey,
        fb_psm: Psm,
    ) -> Result<vk::Framebuffer, String> {
        let scale = self.active_scale;
        let width_1x = (rt_key.fbw_blocks.max(1) * 64).min(1024);
        let height_1x = RT_HEIGHT_1X;
        let w_px = width_1x * scale;
        let h_px = height_1x * scale;

        if !self.color_rts.contains_key(&rt_key) {
            let img = self.ctx.create_image_2d(
                w_px,
                h_px,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::COLOR,
            )?;
            let ds_blit = self.ctx.alloc_descriptor_set(self.cp_vram_blit.set_layout)?;
            self.ctx.write_desc_ssbo(ds_blit, 0, &self.vram_buf);
            self.ctx.write_desc_storage_image(ds_blit, 1, &img);
            self.ctx.write_desc_ssbo(ds_blit, 2, &self.out_buf_b);
            let ds_gfx0 = self.ctx.alloc_descriptor_set(self.gfx.set_layout)?;
            self.ctx.write_desc_ssbo(ds_gfx0, 0, &self.vram_buf);
            self.ctx.write_desc_ssbo(ds_gfx0, 1, &self.slots[0].clut_buf);
            self.ctx.write_desc_ssbo(ds_gfx0, 2, &self.slots[0].meta_buf);
            self.ctx.write_desc_storage_image(ds_gfx0, 3, &img);
            let ds_gfx1 = self.ctx.alloc_descriptor_set(self.gfx.set_layout)?;
            self.ctx.write_desc_ssbo(ds_gfx1, 0, &self.vram_buf);
            self.ctx.write_desc_ssbo(ds_gfx1, 1, &self.slots[1].clut_buf);
            self.ctx.write_desc_ssbo(ds_gfx1, 2, &self.slots[1].meta_buf);
            self.ctx.write_desc_storage_image(ds_gfx1, 3, &img);
            self.color_rts.insert(
                rt_key,
                ColorRt {
                    image: img,
                    ds_blit,
                    ds_gfx: [ds_gfx0, ds_gfx1],
                    width_1x,
                    height_1x,
                    used_height_1x: 0,
                    psm: fb_psm,
                    dirty_in_vram: false,
                    has_gpu_draws: false,
                    needs_vram_upload: false,
                },
            );
        }
        if !self.depth_rts.contains_key(&zb_key) {
            let img = self.ctx.create_image_2d(
                w_px,
                h_px,
                vk::Format::D32_SFLOAT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::DEPTH,
            )?;
            self.depth_rts.insert(zb_key, DepthRt { image: img });
        }

        if let Some(&fb) = self.framebuffers.get(&(rt_key, zb_key)) {
            return Ok(fb);
        }
        let color_view = self.color_rts[&rt_key].image.view;
        let depth_view = self.depth_rts[&zb_key].image.view;
        let fb = self.ctx.create_framebuffer(
            self.gfx.render_pass,
            color_view,
            depth_view,
            w_px,
            h_px,
        )?;
        self.framebuffers.insert((rt_key, zb_key), fb);
        Ok(fb)
    }

    fn alloc_clut_slot(&mut self, clut: &ClutCache) -> u32 {
        let clut_gen = clut.generation.0;
        if clut_gen != 0
            && clut_gen == self.last_clut_gen
            && (self.last_clut_slot as usize) < self.clut_hashes.len()
        {
            return self.last_clut_slot;
        }
        // 4-way unrolled 64-bit lane FNV-1a hash across all 512 CLUT words
        // (breaks the 512-step serial multiply dependency chain by 8x).
        const PRIME: u64 = 0x0000_0100_0000_01B3;
        let mut h0 = 0xCBF2_9CE4_8422_2325u64;
        let mut h1 = 0x8422_2325_CBF2_9CE4u64;
        let mut h2 = 0x9E37_79B9_7F4A_7C15u64;
        let mut h3 = 0xBF58_476D_1CE4_E5B9u64;
        for slice in [&clut.entries, &clut.entries_hi] {
            for chunk in slice.as_chunks::<8>().0 {
                let a = u64::from(chunk[0]) | (u64::from(chunk[1]) << 32);
                let b = u64::from(chunk[2]) | (u64::from(chunk[3]) << 32);
                let c = u64::from(chunk[4]) | (u64::from(chunk[5]) << 32);
                let d = u64::from(chunk[6]) | (u64::from(chunk[7]) << 32);
                h0 = (h0 ^ a).wrapping_mul(PRIME);
                h1 = (h1 ^ b).wrapping_mul(PRIME);
                h2 = (h2 ^ c).wrapping_mul(PRIME);
                h3 = (h3 ^ d).wrapping_mul(PRIME);
            }
        }
        let h = ((h0 ^ h1.rotate_left(17)).wrapping_mul(PRIME))
            ^ ((h2 ^ h3.rotate_left(31)).wrapping_mul(PRIME));
        for (idx, &existing) in self.clut_hashes.iter().enumerate() {
            if existing == h {
                let base = idx * CLUT_SLOT_WORDS;
                if self.clut_staging[base..base + 256] == clut.entries
                    && self.clut_staging[base + 256..base + 512] == clut.entries_hi
                {
                    self.last_clut_gen = clut_gen;
                    self.last_clut_slot = idx as u32;
                    return idx as u32;
                }
            }
        }
        let slot = self.clut_hashes.len() as u32;
        self.clut_hashes.push(h);
        self.clut_staging.extend_from_slice(&clut.entries);
        self.clut_staging.extend_from_slice(&clut.entries_hi);
        self.last_clut_gen = clut_gen;
        self.last_clut_slot = slot;
        slot
    }

    /// Returns the page count occupied by a color RT using its active `used_height_1x`.
    fn rt_page_span(fbw_blocks: u32, psm: Psm, height_1x: u32) -> u32 {
        let pages_w = fbw_blocks.max(1);
        let h = height_1x.clamp(32, RT_HEIGHT_1X);
        let pages_h = match psm {
            Psm::Ct16 | Psm::Ct16S => h.div_ceil(64),
            _ => h.div_ceil(32),
        };
        pages_w * pages_h
    }

    /// Rebuilds the 512-bit `dirty_rt_pages` mask from `pending_dirty_rts` and
    /// `color_rts` (called only when an RT is synced or invalidated, ~1-3x/frame).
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
        for (&rk, rt) in &self.color_rts {
            if !rt.dirty_in_vram {
                continue;
            }
            let eff_h = if rt.used_height_1x > 0 { rt.used_height_1x } else { rt.height_1x };
            let span = Self::rt_page_span(rk.fbw_blocks, rt.psm, eff_h) as usize;
            let start = rk.fbp_pages as usize;
            let end = (start + span).min(512);
            for p in start..end {
                mask[p >> 6] |= 1u64 << (p & 63);
            }
        }
        self.dirty_rt_pages = mask;
    }

    /// Checks whether a texture starting at `tbp0_blocks` overlaps any dirty GPU RT
    /// (either already rendered in `color_rts` or queued in `pending_dirty_rts`),
    /// returning `(rt_key, psm, eff_height_1x)`.
    #[inline]
    fn find_overlapping_dirty_rt(&self, tbp0_blocks: u32) -> Option<(RtKey, Psm, u32)> {
        let t_page = (tbp0_blocks / 32) as usize;
        if t_page >= 512 || (self.dirty_rt_pages[t_page >> 6] & (1u64 << (t_page & 63))) == 0 {
            return None;
        }
        let t_page = t_page as u32;
        for (&rk, &(psm, used_h)) in &self.pending_dirty_rts {
            let eff_h = if used_h > 0 { used_h } else { RT_HEIGHT_1X };
            let span = Self::rt_page_span(rk.fbw_blocks, psm, eff_h);
            let rt_end = rk.fbp_pages.saturating_add(span);
            if t_page >= rk.fbp_pages && t_page < rt_end {
                return Some((rk, psm, eff_h));
            }
        }
        for (&rk, rt) in &self.color_rts {
            if !rt.dirty_in_vram {
                continue;
            }
            let eff_h = if rt.used_height_1x > 0 { rt.used_height_1x } else { rt.height_1x };
            let span = Self::rt_page_span(rk.fbw_blocks, rt.psm, eff_h);
            let rt_end = rk.fbp_pages.saturating_add(span);
            if t_page >= rk.fbp_pages && t_page < rt_end {
                return Some((rk, rt.psm, eff_h));
            }
        }
        None
    }

    /// Returns a dirty GPU color RT directly aliased to `zb_key` (same base page,
    /// same block stride, and matching 16-bit or 32-bit element width), used for
    /// hardware color-rendered depth/stencil effects such as `Ct16S -> Z16S`.
    #[inline]
    fn find_color_aliased_depth_rt(&self, zb_key: ZbKey, zpsm: Psm) -> Option<(RtKey, Psm, u32)> {
        let rk = RtKey { fbp_pages: zb_key.zbp_pages, fbw_blocks: zb_key.fbw_blocks };
        let z_is_16 = matches!(zpsm, Psm::Z16 | Psm::Z16S);
        let psm_matches = |c_psm: Psm| matches!(c_psm, Psm::Ct16 | Psm::Ct16S) == z_is_16;
        if let Some(&(psm, used_h)) = self.pending_dirty_rts.get(&rk)
            && psm_matches(psm)
        {
            let eff_h = if used_h > 0 { used_h } else { RT_HEIGHT_1X };
            return Some((rk, psm, eff_h));
        }
        if let Some(rt) = self.color_rts.get(&rk)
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
        if let Some(rt) = self.color_rts.get(&src_rk)
            && rt.has_gpu_draws
            && !rt.needs_vram_upload
            && rt_sample_psm_compatible(rt.psm, tex0.psm)
        {
            return Some(src_rk);
        }
        None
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

    fn sync_rt_to_vram_gpu(&mut self, rt_key: RtKey) -> Result<(), String> {
        let Some(rt) = self.color_rts.get(&rt_key) else {
            return Ok(());
        };
        if !rt.dirty_in_vram {
            return Ok(());
        }
        let width_1x = rt.width_1x;
        let height_1x =
            if rt.used_height_1x > 0 { rt.used_height_1x.min(rt.height_1x) } else { rt.height_1x };
        let psm = rt.psm as u32;
        let scale = self.active_scale;
        let ds_blit = rt.ds_blit;

        self.wait_all_in_flight();
        self.ctx.select_slot(self.cur_slot);
        self.ctx.begin_cmd()?;
        if let Some(rt_mut) = self.color_rts.get_mut(&rt_key) {
            self.ctx.cmd_transition_image(&mut rt_mut.image, vk::ImageLayout::GENERAL);
        }
        let push = pack_u32s::<32>(&[
            1, // mode 1: RT -> 1x VRAM
            rt_key.fbp_pages * 32,
            rt_key.fbw_blocks.max(1),
            psm,
            width_1x,
            height_1x,
            scale,
            0,
        ]);
        self.ctx.cmd_dispatch_compute(
            &self.cp_vram_blit,
            ds_blit,
            &push,
            width_1x.div_ceil(16),
            height_1x.div_ceil(16),
        );
        self.ctx.cmd_full_barrier();
        self.ctx.submit_and_wait()?;
        if let Some(rt_mut) = self.color_rts.get_mut(&rt_key) {
            rt_mut.dirty_in_vram = false;
        }
        let rt_psm = self.color_rts.get(&rt_key).map_or(Psm::Ct32, |r| r.psm);
        self.mark_gpu_vram_overwritten(rt_key, rt_psm, height_1x);
        self.pending_dirty_rts.remove(&rt_key);
        self.last_rt_mark = None;
        self.rebuild_dirty_rt_pages();
        Ok(())
    }

    /// Closes any open range of `self.runs[self.cmd_run_cursor..]` into `self.frame_cmds`.
    fn close_open_draw_runs(&mut self) {
        self.last_draw_cache = None;
        if self.cmd_run_cursor < self.runs.len() {
            self.frame_cmds.push(FrameCmd::DrawRuns {
                run_start: self.cmd_run_cursor,
                run_end: self.runs.len(),
            });
            self.cmd_run_cursor = self.runs.len();
            self.sampled_vram_pages = [0; 8];
            self.last_tex0_state = None;
        }
    }

    /// Copies one contiguous dirty block run `[start_blk..end_blk)` directly
    /// into `slots[cur_slot].vram_stage` and appends a `FrameCmd::VramCopy`.
    fn stage_vram_copy_run(&mut self, start_blk: usize, end_blk: usize) {
        let s = self.cur_slot;
        let dst_off = start_blk * 256;
        let len = (end_blk - start_blk) * 256;
        if self.slots[s].in_flight {
            let _ = self.wait_slot_if_in_flight(s);
        }
        let src_off = self.vram_stage_len;
        let needed = src_off + len;
        if (needed as u64) > self.slots[s].vram_stage.size
            && self.ensure_vram_stage_cap(s, needed).is_err()
        {
            return;
        }
        if let Some(dst) = self.slots[s].vram_stage.as_mut_slice() {
            dst[src_off..needed].copy_from_slice(&self.cpu_vram_shadow[dst_off..dst_off + len]);
            self.vram_stage_len = needed;
            self.total_vram_upload_bytes += len as u64;
            self.frame_cmds.push(FrameCmd::VramCopy {
                src_off: src_off as u64,
                dst_off: dst_off as u64,
                size: len as u64,
            });
        }
    }

    /// Snapshots all currently set 256-byte blocks in `self.dirty_vram_blocks`
    /// from `self.cpu_vram_shadow` directly into `slots[cur_slot].vram_stage`
    /// and appends coalesced `FrameCmd::VramCopy` entries in chronological order.
    fn commit_dirty_vram_copies(&mut self) {
        if !self.has_dirty_vram_pages {
            return;
        }
        let mut run_start: Option<usize> = None;
        let mut run_end: usize = 0;

        for word_idx in 0..8usize {
            let mut w = self.dirty_vram_pages[word_idx];
            if w == 0 {
                if let Some(rs) = run_start.take() {
                    self.stage_vram_copy_run(rs, run_end);
                }
                continue;
            }
            self.dirty_vram_pages[word_idx] = 0;
            while w != 0 {
                let bit_idx = w.trailing_zeros() as usize;
                w &= w - 1;
                let page = (word_idx << 6) | bit_idx;
                let mut bmask = self.dirty_vram_blocks[page];
                self.dirty_vram_blocks[page] = 0;
                if bmask == 0 {
                    continue;
                }
                let page_blk_base = page * 32;
                if bmask == u32::MAX {
                    if run_start.is_some() && run_end == page_blk_base {
                        run_end = page_blk_base + 32;
                    } else {
                        if let Some(rs) = run_start.take() {
                            self.stage_vram_copy_run(rs, run_end);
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
                            self.stage_vram_copy_run(rs, run_end);
                        }
                        run_start = Some(span_start);
                        run_end = span_end;
                    }
                }
            }
        }
        if let Some(rs) = run_start {
            self.stage_vram_copy_run(rs, run_end);
        }
        self.has_dirty_vram_pages = false;
    }

    /// Prepares staged buffers and records all pending VRAM uploads and draw passes
    /// into an open Vulkan command buffer for `slot`. Returns `Ok(true)` when a
    /// command buffer was opened and recorded (caller must submit it), or
    /// `Ok(false)` when nothing was pending.
    fn prepare_and_record_draws(&mut self, slot: usize) -> Result<bool, String> {
        let s = slot & 1;
        self.close_open_draw_runs();
        self.commit_dirty_vram_copies();
        if self.frame_cmds.is_empty() {
            return Ok(false);
        }
        self.wait_slot_if_in_flight(s)?;
        self.ensure_staging_gpu_buffers(s)?;

        // Upload staged vertices, metadata, and CLUTs (`vram_stage` is written
        // directly by `commit_dirty_vram_copies` with zero intermediate copy).
        if !self.vtx_staging.is_empty() {
            self.slots[s].vtx_buf.copy_from_u32_slice(&self.vtx_staging);
        }
        if !self.meta_staging.is_empty() {
            self.slots[s].meta_buf.copy_from_u32_slice(&self.meta_staging);
        }
        if !self.clut_staging.is_empty() {
            self.slots[s].clut_buf.copy_from_u32_slice(&self.clut_staging);
        }

        // Pre-create all needed RTs, framebuffers, pipelines, and depth staging capacity.
        let scale = self.active_scale;
        let mut max_depth_pixels = 0usize;
        for &cmd in &self.frame_cmds {
            if let FrameCmd::SyncVramToDepth { width_1x, height_1x, .. } = cmd {
                let px = (width_1x * scale) as usize * (height_1x * scale) as usize;
                max_depth_pixels = max_depth_pixels.max(px);
            }
        }
        if max_depth_pixels > 0 {
            self.ensure_out_buffers(max_depth_pixels)?;
        }

        let run_count = self.runs.len();
        self.run_fbs_scratch.clear();
        self.run_pipes_scratch.clear();
        for i in 0..run_count {
            let run = self.runs[i];
            let fb = self.ensure_rt_and_depth(run.rt_key, run.zb_key, run.fb_psm)?;
            let pipe = self.ctx.get_or_create_gfx_pipeline(&mut self.gfx, run.key)?;
            let pipe2 = match run.pass2_key {
                Some(k2) => Some(self.ctx.get_or_create_gfx_pipeline(&mut self.gfx, k2)?),
                None => None,
            };
            self.run_fbs_scratch.push(fb);
            self.run_pipes_scratch.push((pipe, pipe2));
        }

        self.ctx.select_slot(s);
        self.ctx.begin_cmd()?;
        if self.slots[1 - s].in_flight {
            // Order GPU reads/writes of shared VRAM/RTs after the prior async frame.
            self.ctx.cmd_full_barrier();
        }

        // Initialize any freshly created UNDEFINED RTs / depth targets once.
        for rt in self.color_rts.values_mut() {
            if rt.image.layout == vk::ImageLayout::UNDEFINED {
                self.ctx.cmd_clear_color_image(&mut rt.image);
            }
        }
        for zb in self.depth_rts.values_mut() {
            if zb.image.layout == vk::ImageLayout::UNDEFINED {
                self.ctx.cmd_clear_depth_image(&mut zb.image);
            }
        }

        // Execute interleaved VRAM copies, RT uploads, render passes, RTT downsamples,
        // and color-to-depth syncs inside ONE single command buffer (zero mid-frame stalls).
        let mut ci = 0usize;
        while ci < self.frame_cmds.len() {
            match self.frame_cmds[ci] {
                FrameCmd::VramCopy { .. } => {
                    self.copy_batch_scratch.clear();
                    while ci < self.frame_cmds.len() {
                        if let FrameCmd::VramCopy { src_off, dst_off, size } = self.frame_cmds[ci] {
                            self.copy_batch_scratch.push(vk::BufferCopy {
                                src_offset: src_off,
                                dst_offset: dst_off,
                                size,
                            });
                            ci += 1;
                        } else {
                            break;
                        }
                    }
                    self.ctx.cmd_copy_buffer_regions(
                        &self.slots[s].vram_stage,
                        &self.vram_buf,
                        &self.copy_batch_scratch,
                    );
                    self.ctx.cmd_transfer_to_shader_barrier();
                }
                FrameCmd::UploadVramToRt { rt_key } => {
                    if let Some(rt) = self.color_rts.get_mut(&rt_key) {
                        let eff_h = if rt.used_height_1x > 0 {
                            rt.used_height_1x.min(rt.height_1x)
                        } else {
                            rt.height_1x
                        };
                        let w1 = rt.width_1x;
                        let psm_u = rt.psm as u32;
                        let ds_blit = rt.ds_blit;
                        self.ctx.cmd_transition_image(&mut rt.image, vk::ImageLayout::GENERAL);
                        let push = pack_u32s::<32>(&[
                            0, // mode 0: 1x VRAM -> upscaled RT
                            rt_key.fbp_pages * 32,
                            rt_key.fbw_blocks.max(1),
                            psm_u,
                            w1,
                            eff_h,
                            self.active_scale,
                            0,
                        ]);
                        self.ctx.cmd_dispatch_compute(
                            &self.cp_vram_blit,
                            ds_blit,
                            &push,
                            (w1 * self.active_scale).div_ceil(16),
                            (eff_h * self.active_scale).div_ceil(16),
                        );
                        self.ctx.cmd_compute_barrier();
                    }
                    ci += 1;
                }
                FrameCmd::SyncRtToVram { rt_key, height_1x, psm } => {
                    if let Some(rt) = self.color_rts.get_mut(&rt_key) {
                        let w1 = rt.width_1x;
                        let h1 = height_1x.clamp(1, rt.height_1x);
                        let ds_blit = rt.ds_blit;
                        self.ctx.cmd_transition_image(&mut rt.image, vk::ImageLayout::GENERAL);
                        let push = pack_u32s::<32>(&[
                            1, // mode 1: RT -> 1x VRAM
                            rt_key.fbp_pages * 32,
                            rt_key.fbw_blocks.max(1),
                            psm as u32,
                            w1,
                            h1,
                            scale,
                            0,
                        ]);
                        self.ctx.cmd_dispatch_compute(
                            &self.cp_vram_blit,
                            ds_blit,
                            &push,
                            w1.div_ceil(16),
                            h1.div_ceil(16),
                        );
                        self.ctx.cmd_compute_barrier();
                        rt.dirty_in_vram = false;
                    }
                    ci += 1;
                }
                FrameCmd::SyncVramToDepth { zb_key, zpsm, width_1x, height_1x } => {
                    if let Some(zb) = self.depth_rts.get_mut(&zb_key) {
                        let w_px = width_1x * scale;
                        let h_px = height_1x.min(RT_HEIGHT_1X) * scale;
                        let push = pack_u32s::<32>(&[
                            2, // mode 2: 1x VRAM -> linear D32_SFLOAT staging (`out_buf_b`)
                            zb_key.zbp_pages * 32,
                            zb_key.fbw_blocks.max(1),
                            zpsm as u32,
                            width_1x,
                            height_1x.min(RT_HEIGHT_1X),
                            scale,
                            0,
                        ]);
                        self.ctx.cmd_dispatch_compute(
                            &self.cp_vram_blit,
                            self.ds_blit,
                            &push,
                            w_px.div_ceil(16),
                            h_px.div_ceil(16),
                        );
                        self.ctx.cmd_compute_barrier();
                        self.ctx.cmd_copy_buffer_to_depth_image(
                            &self.out_buf_b,
                            &mut zb.image,
                            w_px,
                            h_px,
                        );
                        self.ctx.cmd_full_barrier();
                    }
                    ci += 1;
                }
                FrameCmd::DrawRuns { run_start, run_end } => {
                    let mut idx = run_start;
                    while idx < run_end {
                        let rt_key = self.runs[idx].rt_key;
                        let zb_key = self.runs[idx].zb_key;
                        let sampled_rt = self.runs[idx].sampled_rt;
                        let fb = self.run_fbs_scratch[idx];

                        let mut batch_max_y = 0u32;
                        {
                            let mut j = idx;
                            while j < run_end
                                && self.runs[j].rt_key == rt_key
                                && self.runs[j].zb_key == zb_key
                                && self.runs[j].sampled_rt == sampled_rt
                            {
                                let sy1 = (self.runs[j].scissor_1x[3] + 1)
                                    .clamp(1, RT_HEIGHT_1X as i32)
                                    as u32;
                                batch_max_y = batch_max_y.max(sy1);
                                j += 1;
                            }
                        }

                        // Transition any directly sampled source RT to GENERAL and select its
                        // descriptor set (binding 3 = source RT) before beginning the render pass.
                        let ds_gfx = if let Some(src_rk) = sampled_rt
                            && src_rk != rt_key
                            && let Some(src_rt) = self.color_rts.get_mut(&src_rk)
                        {
                            self.ctx
                                .cmd_transition_image(&mut src_rt.image, vk::ImageLayout::GENERAL);
                            src_rt.ds_gfx[s]
                        } else {
                            self.slots[s].ds_gfx
                        };

                        let (w_1x, h_1x) = {
                            let rt = self.color_rts.get_mut(&rt_key).unwrap();
                            self.ctx.cmd_transition_image(
                                &mut rt.image,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            );
                            rt.dirty_in_vram = true;
                            rt.has_gpu_draws = true;
                            rt.psm = self.runs[idx].fb_psm;
                            rt.used_height_1x =
                                rt.used_height_1x.max(batch_max_y).min(rt.height_1x);
                            (rt.width_1x, rt.height_1x)
                        };
                        {
                            let zb = self.depth_rts.get_mut(&zb_key).unwrap();
                            self.ctx.cmd_transition_image(
                                &mut zb.image,
                                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            );
                        }

                        let mut push_vert = [0u8; 16];
                        push_vert[0..4].copy_from_slice(&(2.0f32 / w_1x as f32).to_le_bytes());
                        push_vert[4..8].copy_from_slice(&(2.0f32 / h_1x as f32).to_le_bytes());
                        push_vert[8..12].copy_from_slice(&scale.to_le_bytes());
                        self.ctx.cmd_begin_render_pass(
                            &self.gfx,
                            fb,
                            w_1x * scale,
                            h_1x * scale,
                            ds_gfx,
                            &self.slots[s].vtx_buf,
                            &push_vert,
                        );
                        let mut rp_state = RenderPassState::default();

                        while idx < run_end
                            && self.runs[idx].rt_key == rt_key
                            && self.runs[idx].zb_key == zb_key
                            && self.runs[idx].sampled_rt == sampled_rt
                        {
                            let run = self.runs[idx];
                            let sx0 = (run.scissor_1x[0].max(0) as u32 * scale).min(w_1x * scale);
                            let sy0 = (run.scissor_1x[1].max(0) as u32 * scale).min(h_1x * scale);
                            let sx1 =
                                ((run.scissor_1x[2] + 1).max(0) as u32 * scale).min(w_1x * scale);
                            let sy1 =
                                ((run.scissor_1x[3] + 1).max(0) as u32 * scale).min(h_1x * scale);
                            let scissor = vk::Rect2D {
                                offset: vk::Offset2D { x: sx0 as i32, y: sy0 as i32 },
                                extent: vk::Extent2D {
                                    width: sx1.saturating_sub(sx0),
                                    height: sy1.saturating_sub(sy0),
                                },
                            };
                            if scissor.extent.width > 0 && scissor.extent.height > 0 {
                                let (pipe1, pipe2) = self.run_pipes_scratch[idx];
                                self.ctx.cmd_draw_run_cached(
                                    &self.gfx,
                                    &mut rp_state,
                                    pipe1,
                                    run.key,
                                    scissor,
                                    run.blend_fix,
                                    0,
                                    run.first_vertex,
                                    run.vertex_count,
                                );
                                if let (Some(pipe2), Some(key2)) = (pipe2, run.pass2_key) {
                                    self.ctx.cmd_draw_run_cached(
                                        &self.gfx,
                                        &mut rp_state,
                                        pipe2,
                                        key2,
                                        scissor,
                                        run.blend_fix,
                                        1,
                                        run.first_vertex,
                                        run.vertex_count,
                                    );
                                }
                            }
                            self.total_vertices += u64::from(run.vertex_count);
                            idx += 1;
                        }
                        self.ctx.cmd_end_render_pass();
                        self.ctx.cmd_gfx_to_read_barrier();
                    }
                    ci += 1;
                }
            }
        }

        self.vtx_staging.clear();
        self.meta_staging.clear();
        self.clut_staging.clear();
        self.clut_hashes.clear();
        self.last_clut_gen = 0;
        self.last_tex0_state = None;
        self.last_rt_mark = None;
        self.last_meta = None;
        self.last_draw_cache = None;
        self.pending_dirty_rts.clear();
        self.rebuild_dirty_rt_pages();
        self.runs.clear();
        self.frame_cmds.clear();
        self.cmd_run_cursor = 0;
        self.vram_stage_len = 0;
        self.sampled_vram_pages = [0; 8];
        self.queued_rt_pages = [0; 8];
        self.flush_count += 1;
        Ok(true)
    }

    fn flush_draws(&mut self) -> Result<(), String> {
        self.wait_all_in_flight();
        let slot = self.cur_slot;
        if self.prepare_and_record_draws(slot)? {
            self.ctx.submit_and_wait()?;
        }
        Ok(())
    }

    /// Records pending draws, deinterlace compute pass, and optional FXAA pass
    /// onto command buffer slot `s`, returning the final device-local RGBA8888
    /// output buffer handle. When `direct_external` is `Some((handle, size, needs_acquire))`,
    /// the final compute pass writes directly into the exported external-memory
    /// ring buffer (zero intermediate full-frame GPU copy).
    #[allow(clippy::too_many_arguments)]
    fn record_display_passes(
        &mut self,
        s: usize,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_w: u32,
        out_h: u32,
        direct_external: Option<(vk::Buffer, u64, bool)>,
    ) -> Result<vk::Buffer, String> {
        let scale = self.active_scale;
        let cmd_open = self.prepare_and_record_draws(s)?;

        let rt_key = RtKey {
            fbp_pages: u32::from(circuit.fbp_pages),
            fbw_blocks: u32::from(circuit.fbw_blocks).max(1),
        };
        let use_rt = self.color_rts.get(&rt_key).is_some_and(|rt| rt.has_gpu_draws);

        // Bind either the matching upscaled RT or `dummy_rt` (for VRAM fallback).
        let ds_deint = self.slots[s].ds_deint;
        let ds_fxaa = self.slots[s].ds_fxaa;
        if use_rt {
            let rt = &self.color_rts[&rt_key];
            self.ctx.write_desc_storage_image(ds_deint, 1, &rt.image);
        } else {
            self.ctx.write_desc_storage_image(ds_deint, 1, &self.dummy_rt);
        }

        let deint_direct_ext = if !self.config.fxaa { direct_external } else { None };
        let fxaa_direct_ext = if self.config.fxaa { direct_external } else { None };
        if let Some((ext_handle, ext_size, _)) = deint_direct_ext {
            self.ctx.write_desc_ssbo_raw(ds_deint, 2, ext_handle, ext_size);
        } else {
            self.ctx.write_desc_ssbo(ds_deint, 2, &self.out_buf_a);
        }

        let cur_hist = self.field_hist_idx;
        let prev_opp_hist = (cur_hist + 2) % 3;
        let prev_same_hist = (cur_hist + 1) % 3;
        self.ctx.write_desc_ssbo(ds_deint, 3, &self.field_hist[prev_opp_hist]);
        self.ctx.write_desc_ssbo(ds_deint, 4, &self.field_hist[prev_same_hist]);
        self.ctx.write_desc_ssbo(ds_deint, 5, &self.field_hist[cur_hist]);

        let src_h_1x = if interlaced_frame {
            (out_h / (2 * scale)).max(1)
        } else {
            u32::from(circuit.height).max(64)
        };
        let deint_mode = match self.config.deinterlace {
            GsDeinterlaceMode::Bob => 0u32,
            GsDeinterlaceMode::Blend => 1u32,
            GsDeinterlaceMode::Weave => 2u32,
        };
        let alternating_interlaced = interlaced_frame
            && self.prev_deint_dims == Some((out_w, out_h))
            && self.prev_deint_odd != odd_field;
        let has_prev_mask = if alternating_interlaced {
            u32::from(self.prev_deint_fields >= 1) | (u32::from(self.prev_deint_fields >= 2) << 1)
        } else {
            0u32
        };
        let push_deint = pack_u32s::<56>(&[
            out_w,
            out_h,
            u32::from(circuit.dbx) * scale,
            u32::from(circuit.dby) * scale,
            src_h_1x * scale,
            scale,
            u32::from(use_rt),
            deint_mode,
            u32::from(interlaced_frame),
            u32::from(odd_field),
            u32::from(circuit.fbp_pages) * 32,
            u32::from(circuit.fbw_blocks).max(1),
            circuit.psm as u32,
            has_prev_mask,
        ]);

        if !cmd_open {
            self.ctx.select_slot(s);
            self.ctx.begin_cmd()?;
            if self.slots[1 - s].in_flight {
                self.ctx.cmd_full_barrier();
            }
        }
        if use_rt && let Some(rt) = self.color_rts.get_mut(&rt_key) {
            self.ctx.cmd_transition_image(&mut rt.image, vk::ImageLayout::GENERAL);
        }
        #[cfg(unix)]
        if let Some((ext_handle, ext_size, true)) = deint_direct_ext {
            self.ctx.cmd_acquire_from_external_compute(ext_handle, ext_size);
        }
        self.ctx.cmd_dispatch_compute(
            &self.cp_deinterlace,
            ds_deint,
            &push_deint,
            out_w.div_ceil(16),
            out_h.div_ceil(16),
        );
        #[cfg(unix)]
        if let Some((ext_handle, ext_size, _)) = deint_direct_ext {
            self.ctx.cmd_release_to_external_compute(ext_handle, ext_size);
        } else {
            self.ctx.cmd_compute_barrier();
        }
        #[cfg(not(unix))]
        self.ctx.cmd_compute_barrier();

        if interlaced_frame {
            self.prev_deint_fields =
                if alternating_interlaced { (self.prev_deint_fields + 1).min(2) } else { 1 };
            self.prev_deint_dims = Some((out_w, out_h));
            self.prev_deint_odd = odd_field;
            self.field_hist_idx = (cur_hist + 1) % 3;
        } else {
            self.prev_deint_dims = None;
            self.prev_deint_fields = 0;
        }

        if self.config.fxaa {
            if let Some((ext_handle, ext_size, _)) = fxaa_direct_ext {
                self.ctx.write_desc_ssbo_raw(ds_fxaa, 1, ext_handle, ext_size);
            } else {
                self.ctx.write_desc_ssbo(ds_fxaa, 1, &self.out_buf_b);
            }
            #[cfg(unix)]
            if let Some((ext_handle, ext_size, true)) = fxaa_direct_ext {
                self.ctx.cmd_acquire_from_external_compute(ext_handle, ext_size);
            }
            let push_fxaa = pack_u32s::<16>(&[out_w, out_h, out_w, out_w]);
            self.ctx.cmd_dispatch_compute(
                &self.cp_fxaa,
                ds_fxaa,
                &push_fxaa,
                out_w.div_ceil(16),
                out_h.div_ceil(16),
            );
            #[cfg(unix)]
            if let Some((ext_handle, ext_size, _)) = fxaa_direct_ext {
                self.ctx.cmd_release_to_external_compute(ext_handle, ext_size);
                return Ok(ext_handle);
            }
            self.ctx.cmd_compute_barrier();
            Ok(self.out_buf_b.handle)
        } else if let Some((ext_handle, _, _)) = deint_direct_ext {
            Ok(ext_handle)
        } else {
            Ok(self.out_buf_a.handle)
        }
    }

    /// Renders the active display frame directly into an exported external-memory GPU
    /// buffer (`VK_KHR_external_memory_fd`) for zero-copy `Screen::share`
    /// presentation without blocking the CPU, without PCIe readback, and without
    /// an intermediate full-frame GPU copy.
    ///
    /// Returns `Ok(None)` when all ring buffers are still held/queued by the
    /// host (submitting pending draws asynchronously so staging does not grow
    /// and the worker thread never stalls on `wait_all_in_flight`).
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
        let scale = self.active_scale;
        let out_w = (u32::from(circuit.width).max(64) * scale).min(8192);
        let out_h = (u32::from(circuit.height).max(64) * scale).min(8192);
        let pixels = (out_w as usize) * (out_h as usize);
        let byte_len = (pixels * 4) as u64;
        self.ensure_out_buffers(pixels)?;

        if self.shared_ring.needs_realloc(byte_len) {
            self.wait_all_in_flight();
        }
        let new_buffers = self.shared_ring.ensure_capacity(&self.ctx, byte_len)?;

        let Some((ring_id, ring_handle, ring_size, wait_sem, signal_sem, needs_acquire)) =
            self.shared_ring.acquire_free_slot()
        else {
            // Host has not drained any ring buffer yet: flush pending draws
            // asynchronously on the current slot without a synchronous GPU stall.
            let s = self.cur_slot;
            self.wait_slot_if_in_flight(s)?;
            if self.prepare_and_record_draws(s)? {
                self.ctx.submit_async()?;
                self.slots[s].in_flight = true;
                self.slots[s].pending_dims = (0, 0);
                self.slots[s].pending_bytes = 0;
                self.cur_slot = 1 - s;
            }
            return Ok(None);
        };

        let s = self.cur_slot;
        self.wait_slot_if_in_flight(s)?;
        let _ = self.record_display_passes(
            s,
            circuit,
            interlaced_frame,
            odd_field,
            out_w,
            out_h,
            Some((ring_handle, ring_size, needs_acquire)),
        )?;
        self.ctx.submit_async_semaphores(wait_sem, Some(signal_sem))?;

        self.slots[s].in_flight = true;
        self.slots[s].pending_dims = (0, 0);
        self.slots[s].pending_bytes = 0;
        self.cur_slot = 1 - s;

        Ok(Some(SharedPresent {
            new_buffers,
            frame: SharedFrame { id: ring_id, size: (out_w, out_h), offset: 0, stride: out_w * 4 },
        }))
    }

    fn render_display_impl(
        &mut self,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
        pipelined: bool,
    ) -> Option<(u32, u32)> {
        let scale = self.active_scale;
        let out_w = (u32::from(circuit.width).max(64) * scale).min(8192);
        let out_h = (u32::from(circuit.height).max(64) * scale).min(8192);
        let pixels = (out_w as usize) * (out_h as usize);
        let byte_len = pixels * 4;
        self.ensure_out_buffers(pixels).ok()?;

        if !pipelined {
            self.wait_all_in_flight();
        }
        let s = self.cur_slot;
        self.wait_slot_if_in_flight(s).ok()?;

        let final_buf = self
            .record_display_passes(s, circuit, interlaced_frame, odd_field, out_w, out_h, None)
            .ok()?;

        self.ctx.cmd_copy_buffer_raw(final_buf, self.slots[s].out_readback.handle, byte_len as u64);

        if !pipelined {
            self.ctx.submit_and_wait().ok()?;
            let src = self.slots[s].out_readback.as_slice()?;
            out_rgba.resize(byte_len, 0);
            out_rgba.copy_from_slice(&src[..byte_len]);
            return Some((out_w, out_h));
        }

        self.ctx.submit_async().ok()?;
        self.slots[s].in_flight = true;
        self.slots[s].pending_dims = (out_w, out_h);
        self.slots[s].pending_bytes = byte_len;

        let prev = 1 - s;
        self.cur_slot = prev;
        if self.slots[prev].in_flight {
            self.ctx.wait_slot(prev).ok()?;
            self.slots[prev].in_flight = false;
            let prev_bytes = self.slots[prev].pending_bytes;
            let prev_dims = self.slots[prev].pending_dims;
            if prev_bytes > 0 {
                let src = self.slots[prev].out_readback.as_slice()?;
                out_rgba.resize(prev_bytes, 0);
                out_rgba.copy_from_slice(&src[..prev_bytes]);
                Some(prev_dims)
            } else {
                out_rgba.clear();
                Some((0, 0))
            }
        } else {
            // Priming frame: Frame 0 is now executing asynchronously on the GPU
            // while CPU begins Frame 1.
            out_rgba.clear();
            Some((0, 0))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_draw_run(
        &mut self,
        rt_key: RtKey,
        zb_key: ZbKey,
        sampled_rt: Option<RtKey>,
        fb_psm: Psm,
        key: PipelineKey,
        pass2_key: Option<PipelineKey>,
        scissor_1x: [i32; 4],
        blend_fix: f32,
        first_vertex: u32,
        vertex_count: u32,
    ) {
        if self.runs.len() > self.cmd_run_cursor
            && let Some(last) = self.runs.last_mut()
            && last.rt_key == rt_key
            && last.zb_key == zb_key
            && last.sampled_rt == sampled_rt
            && last.key == key
            && last.pass2_key == pass2_key
            && last.scissor_1x == scissor_1x
            && (last.blend_fix - blend_fix).abs() < 1e-5
            && last.first_vertex + last.vertex_count == first_vertex
        {
            last.vertex_count += vertex_count;
        } else {
            self.runs.push(DrawRun {
                rt_key,
                zb_key,
                sampled_rt,
                fb_psm,
                key,
                pass2_key,
                scissor_1x,
                blend_fix,
                first_vertex,
                vertex_count,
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
            let _ = self.flush_draws();
            self.destroy_all_rts();
            self.dirty_rt_pages = [0; 8];
            self.active_scale = config.render_scale;
            self.dirty_vram_pages = [u64::MAX; 8];
            self.dirty_vram_blocks = [u32::MAX; 512];
            self.has_dirty_vram_pages = true;
        }
    }

    fn config(&self) -> GsRenderConfig {
        self.config
    }

    fn on_vram_write(&mut self, vram: &[u8], dirty_pages: [u64; 8]) {
        if vram.len() < VRAM_LEN {
            return;
        }
        // Only inspect 8 KiB pages marked in `dirty_pages`, tracking exact changed
        // 256-byte GS blocks so small CLUT/sprite uploads do not copy full 8 KiB pages.
        let mut changed = [0u64; 8];
        let mut any_changed = false;
        let mut overlaps_queued = false;
        let has_runs = self.cmd_run_cursor < self.runs.len();
        let has_frame_draws = !self.runs.is_empty();
        let mut overlaps_rt = false;
        for (word_idx, &dirty_word) in dirty_pages.iter().enumerate() {
            let mut w = dirty_word;
            while w != 0 {
                let bit_idx = w.trailing_zeros() as usize;
                w &= w - 1;
                let page = (word_idx << 6) | bit_idx;
                let off = page * 8192;
                let bit = 1u64 << bit_idx;
                let gpu_stale = (self.gpu_overwritten_vram_pages[word_idx] & bit) != 0;
                let mut bmask = 0u32;
                if gpu_stale {
                    self.cpu_vram_shadow[off..off + 8192].copy_from_slice(&vram[off..off + 8192]);
                    bmask = u32::MAX;
                    self.gpu_overwritten_vram_pages[word_idx] &= !bit;
                } else {
                    for b in 0..32usize {
                        let bo = off + b * 256;
                        let src = &vram[bo..bo + 256];
                        let dst = &mut self.cpu_vram_shadow[bo..bo + 256];
                        if src != &*dst {
                            dst.copy_from_slice(src);
                            bmask |= 1u32 << b;
                        }
                    }
                }
                if bmask != 0 {
                    changed[word_idx] |= bit;
                    self.dirty_vram_pages[word_idx] |= bit;
                    self.dirty_vram_blocks[page] |= bmask;
                    any_changed = true;
                    if has_runs && (self.sampled_vram_pages[word_idx] & bit) != 0 {
                        overlaps_queued = true;
                    }
                    if has_frame_draws && (self.queued_rt_pages[word_idx] & bit) != 0 {
                        overlaps_rt = true;
                    }
                }
            }
        }
        if !any_changed {
            return;
        }
        self.last_draw_cache = None;
        self.last_tex0_state = None;
        if overlaps_rt || overlaps_queued {
            // Defer into the same Vulkan command buffer instead of stalling on a mid-frame
            // fence: close the open draw batch so prior draws/RTs execute before the fresh
            // CPU VRAM upload is applied.
            self.close_open_draw_runs();
        }
        self.has_dirty_vram_pages = true;
        // CPU VRAM is now newer than any cached GPU RT whose active page range was
        // overwritten: clear `dirty_in_vram` and mark `needs_vram_upload` so future
        // GPU draws on that RT composite over the fresh CPU pixels.
        let mut invalidated_stack = [RtKey { fbp_pages: 0, fbw_blocks: 0 }; 16];
        let mut invalidated_len = 0usize;
        let mut invalidated_overflow: Option<Vec<RtKey>> = None;
        let mut record_inv = |rk: RtKey| {
            if invalidated_len < invalidated_stack.len() {
                invalidated_stack[invalidated_len] = rk;
                invalidated_len += 1;
            } else {
                invalidated_overflow.get_or_insert_with(Vec::new).push(rk);
            }
        };
        for (&rk, rt) in &mut self.color_rts {
            if !rt.dirty_in_vram && !rt.has_gpu_draws {
                continue;
            }
            let eff_h = if rt.used_height_1x > 0 { rt.used_height_1x } else { rt.height_1x };
            let total = Self::rt_page_span(rk.fbw_blocks, rt.psm, eff_h) as usize;
            let start = rk.fbp_pages as usize;
            let end = (start + total).min(512);
            let mut hit_pages = 0usize;
            for page in start..end {
                if (changed[page >> 6] & (1u64 << (page & 63))) != 0 {
                    hit_pages += 1;
                }
            }
            if hit_pages > 0 {
                rt.dirty_in_vram = false;
                rt.needs_vram_upload = true;
                record_inv(rk);
                // If CPU overwrote most of a framebuffer (e.g. FMV/2D upload),
                // let display readout fall back to CPU VRAM until GPU draws again.
                if hit_pages * 2 >= total.max(1) {
                    rt.has_gpu_draws = false;
                }
            }
        }
        for (&rk, &(psm, used_h)) in &self.pending_dirty_rts {
            let eff_h = if used_h > 0 { used_h } else { RT_HEIGHT_1X };
            let total = Self::rt_page_span(rk.fbw_blocks, psm, eff_h) as usize;
            let start = rk.fbp_pages as usize;
            let end = (start + total).min(512);
            for page in start..end {
                if (changed[page >> 6] & (1u64 << (page & 63))) != 0 {
                    record_inv(rk);
                    break;
                }
            }
        }
        if invalidated_len > 0 {
            for &rk in &invalidated_stack[..invalidated_len] {
                self.pending_dirty_rts.remove(&rk);
            }
            if let Some(extra) = invalidated_overflow {
                for rk in extra {
                    self.pending_dirty_rts.remove(&rk);
                }
            }
            self.last_rt_mark = None;
            self.rebuild_dirty_rt_pages();
        }
        if self.vram_stage_len >= 16 * 1024 * 1024 {
            let _ = self.flush_draws();
        }
    }

    #[inline]
    fn on_draw_tri_fast(&mut self, state_gen: u64, clut_gen: u64, vertices: &[Vertex; 3]) -> bool {
        if !self.has_dirty_vram_pages
            && let Some(cached) = self.last_draw_cache
            && cached.state_gen == state_gen
            && cached.clut_gen == clut_gen
            && self.runs.len() > self.cmd_run_cursor
            && let Some(last_run) = self.runs.last_mut()
        {
            let flat_c = [vertices[2].r, vertices[2].g, vertices[2].b, vertices[2].a];
            let mut tri = [0u32; 3 * VTX_WORDS];
            for (idx, v) in vertices.iter().enumerate() {
                let c = if cached.gouraud { [v.r, v.g, v.b, v.a] } else { flat_c };
                let w = pack_hw_vertex(*v, c, cached.zpsm, cached.use_uv, cached.meta_idx);
                tri[idx * VTX_WORDS..(idx + 1) * VTX_WORDS].copy_from_slice(&w);
            }
            self.vtx_staging.extend_from_slice(&tri);
            last_run.vertex_count += 3;
            return true;
        }
        false
    }

    fn on_draw(&mut self, prim: &GsDrawPrim, _vram: &[u8], clut: &ClutCache) -> bool {
        if !self.has_dirty_vram_pages
            && matches!(
                prim.attrs.prim_type,
                PrimType::Triangle | PrimType::TriangleStrip | PrimType::TriangleFan
            )
            && prim.vertex_count >= 3
            && self.on_draw_tri_fast(prim.state_gen, clut.generation.0, &prim.vertices)
        {
            return true;
        }

        // Snapshot any newly uploaded CPU VRAM pages into `frame_cmds` before
        // queuing draws that may sample them (closing any open prior draw batch
        // so strict chronological ordering is preserved inside one command buffer).
        if self.has_dirty_vram_pages {
            self.close_open_draw_runs();
            self.commit_dirty_vram_copies();
        }
        let fb_psm = prim.ctx.frame_psm();
        let fbp_pages = (prim.ctx.frame & 0x1FF) as u32;
        let fbw_blocks = prim.ctx.frame_width_blocks().max(1);
        let zbp_pages = (prim.ctx.zbuf & 0x1FF) as u32;
        let zpsm = prim.ctx.zbuf_psm();
        let rt_key = RtKey { fbp_pages, fbw_blocks };
        let zb_key = ZbKey { zbp_pages, fbw_blocks };

        // If CPU VRAM writes overwrote this RT since its last GPU draw, schedule
        // an inline VRAM -> RT blit inside the same command buffer before drawing.
        if self.color_rts.get(&rt_key).is_some_and(|rt| rt.needs_vram_upload) {
            self.close_open_draw_runs();
            self.frame_cmds.push(FrameCmd::UploadVramToRt { rt_key });
            if let Some(rt) = self.color_rts.get_mut(&rt_key) {
                rt.needs_vram_upload = false;
            }
        }

        // If this textured draw samples another GPU color RT directly (compatible format,
        // page-aligned base, matching width), bind that upscaled RT image in `raster.frag`
        // at full `render_scale`x resolution instead of downsampling to 1x VRAM. Otherwise,
        // fall back to deferred 1x RT->VRAM sync for format-reinterpreted/swizzled RTTs.
        let tex0 = Tex0Config::from_u64(prim.ctx.tex0);
        let sampled_rt = if prim.attrs.textured {
            if let Some((prev_tex0, prev_dst, prev_sampled)) = self.last_tex0_state
                && prev_tex0 == prim.ctx.tex0
                && prev_dst == rt_key
            {
                prev_sampled
            } else {
                let direct = self.find_direct_sample_rt(tex0, rt_key);
                if direct.is_none() {
                    if let Some((rtt_key, rtt_psm, rtt_h)) =
                        self.find_overlapping_dirty_rt(tex0.tbp0)
                    {
                        self.close_open_draw_runs();
                        self.frame_cmds.push(FrameCmd::SyncRtToVram {
                            rt_key: rtt_key,
                            height_1x: rtt_h,
                            psm: rtt_psm,
                        });
                        self.mark_gpu_vram_overwritten(rtt_key, rtt_psm, rtt_h);
                        self.pending_dirty_rts.remove(&rtt_key);
                        self.last_rt_mark = None;
                        if let Some(rt) = self.color_rts.get_mut(&rtt_key) {
                            rt.dirty_in_vram = false;
                        }
                        self.rebuild_dirty_rt_pages();
                    }
                    // Record exact sampled VRAM pages so a later overlapping CPU upload triggers a flush.
                    let tex_mask = ps2_gs::vram::rect_page_mask(
                        tex0.tbp0,
                        tex0.tbw,
                        tex0.psm,
                        0,
                        0,
                        tex0.width,
                        tex0.height,
                    );
                    for (dst, src) in self.sampled_vram_pages.iter_mut().zip(tex_mask) {
                        *dst |= src;
                    }
                }
                self.last_tex0_state = Some((prim.ctx.tex0, rt_key, direct));
                direct
            }
        } else {
            self.last_tex0_state = None;
            None
        };

        let test = TestConfig::from_u64(prim.ctx.test);
        // Handle Z-test and base Z-write settings.
        let (ztst, z_write_test) = if !test.zte { (1u8, false) } else { (test.ztst.min(3), true) };
        let base_depth_write = z_write_test && !prim.ctx.zbuf_masked();

        // If depth testing reads a Z-buffer aliased to a dirty color RT (e.g. shadow
        // volume stencil copied as Ct16S -> Z16S), sync RT -> VRAM -> Depth inline.
        if test.zte
            && ztst != 1
            && let Some((alias_rk, alias_psm, alias_h)) =
                self.find_color_aliased_depth_rt(zb_key, zpsm)
        {
            self.close_open_draw_runs();
            self.frame_cmds.push(FrameCmd::SyncRtToVram {
                rt_key: alias_rk,
                height_1x: alias_h,
                psm: alias_psm,
            });
            self.mark_gpu_vram_overwritten(alias_rk, alias_psm, alias_h);
            self.frame_cmds.push(FrameCmd::SyncVramToDepth {
                zb_key,
                zpsm,
                width_1x: (zb_key.fbw_blocks.max(1) * 64).min(1024),
                height_1x: alias_h,
            });
            self.pending_dirty_rts.remove(&alias_rk);
            self.last_rt_mark = None;
            if let Some(rt) = self.color_rts.get_mut(&alias_rk) {
                rt.dirty_in_vram = false;
            }
            self.rebuild_dirty_rt_pages();
        }

        let (sx0, sy0, sx1, sy1) = prim.ctx.scissor_rect();
        if sx0 > sx1 || sy0 > sy1 {
            return true;
        }
        // Record queued RT pages and pending dirty RT state for O(1) RTT/depth sync.
        let rt_mark = (rt_key, fb_psm, sy1);
        if self.last_rt_mark != Some(rt_mark) {
            let rt_h = (sy1 + 1).clamp(32, RT_HEIGHT_1X as i32) as u32;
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
            self.last_rt_mark = Some(rt_mark);
        }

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
        let (ate_discard, atst_p1, depth_write, color_mask) = pass1;

        // Decode PS2 ALPHA blending equation `((A - B) * C) >> 7 + D`.
        let (alpha_a, alpha_b, alpha_c, alpha_d, alpha_fix) = prim.ctx.alpha_params();
        let (blend_kind, alpha_scale_src, blend_fix) = if !prim.attrs.alpha_blend {
            (0u8, false, 1.0f32)
        } else {
            decode_ps2_alpha_blend(alpha_a, alpha_b, alpha_c, alpha_d, alpha_fix)
        };

        // Determine texture filtering mode (respecting `GsTextureFilter`).
        let native_bilinear = ((prim.ctx.tex1 >> 5) & 1) != 0 || ((prim.ctx.tex1 >> 6) & 7) >= 1;
        let bilinear = match self.config.texture_filter {
            GsTextureFilter::Native => native_bilinear,
            GsTextureFilter::Bilinear => true,
            GsTextureFilter::Nearest => false,
        };
        let aniso = if bilinear && !prim.attrs.use_uv { self.config.anisotropy } else { 1 };

        // Allocate CLUT snapshot slot if this draw uses an indexed texture.
        let clut_slot = if prim.attrs.textured && tex0.psm.is_indexed() {
            self.alloc_clut_slot(clut)
        } else {
            0
        };
        let is_16bit_clut = matches!(tex0.cpsm, Psm::Ct16 | Psm::Ct16S);
        let csa_off = if tex0.csm2 {
            0u32
        } else {
            let csa = if is_16bit_clut { u32::from(tex0.csa) } else { u32::from(tex0.csa & 0x0F) };
            csa * 16
        };

        let clamp = ClampConfig::from_u64(prim.ctx.clamp);
        let ta0 = (prim.texa & 0xFF) as u32;
        let ta1 = ((prim.texa >> 32) & 0xFF) as u32;
        let aem = ((prim.texa >> 15) & 1) as u32;

        let w0 = (tex0.tbp0 & 0x3FFF)
            | ((tex0.tbw & 0x3F) << 14)
            | (((tex0.psm as u32) & 0x3F) << 21)
            | (u32::from(tex0.tcc_rgba) << 27)
            | ((u32::from(tex0.tfx) & 3) << 28)
            | (u32::from(prim.attrs.use_uv) << 30)
            | (u32::from(prim.attrs.textured) << 31);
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
            | (u32::from(prim.attrs.fog) << 31);
        let w4 = ta0
            | (ta1 << 8)
            | (aem << 16)
            | (u32::from(ate_discard) << 17)
            | (u32::from(atst_p1 & 7) << 18)
            | (u32::from(test.afail & 3) << 21)
            | (u32::from(test.aref) << 24);
        let w5 = ((prim.fogcol as u32) & 0x00FF_FFFF)
            | (u32::from(prim.attrs.alpha_blend) << 24)
            | (u32::from(alpha_scale_src) << 25)
            | (((prim.pabe & 1) as u32) << 26)
            | (((prim.scanmsk & 3) as u32) << 27);
        let w6 = clut_slot;
        let w7 = u32::from(alpha_fix) | (u32::from(sampled_rt.is_some()) << 8);
        let meta_words = [w0, w1, w2, w3, w4, w5, w6, w7];
        let meta_idx = if let Some((prev_words, prev_idx)) = self.last_meta
            && prev_words == meta_words
        {
            prev_idx
        } else {
            let idx = (self.meta_staging.len() / META_WORDS) as u32;
            self.meta_staging.extend_from_slice(&meta_words);
            self.last_meta = Some((meta_words, idx));
            idx
        };

        // Pack vertices (expanding Sprite, Line, Point to triangles).
        let first_vertex = (self.vtx_staging.len() / VTX_WORDS) as u32;
        let use_uv = prim.attrs.use_uv;
        let gouraud = prim.attrs.gouraud;
        let vs = &prim.vertices;

        match prim.attrs.prim_type {
            PrimType::Triangle | PrimType::TriangleStrip | PrimType::TriangleFan
                if prim.vertex_count >= 3 =>
            {
                let flat_c = [vs[2].r, vs[2].g, vs[2].b, vs[2].a];
                for v in &vs[..3] {
                    let c = if gouraud { [v.r, v.g, v.b, v.a] } else { flat_c };
                    push_hw_vertex(&mut self.vtx_staging, *v, c, zpsm, use_uv, meta_idx);
                }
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
                let x0 = ((rx0_16 + 15) >> 4) as f32;
                let y0 = ((ry0_16 + 15) >> 4) as f32;
                let x1 = ((rx1_16 + 15) >> 4) as f32;
                let y1 = ((ry1_16 + 15) >> 4) as f32;
                let z = normalize_z(v1.z, zpsm);
                let fog = f32::from(v1.fog) * (1.0 / 255.0);
                let rgba = [f32::from(v1.r), f32::from(v1.g), f32::from(v1.b), f32::from(v1.a)];
                let (lu, ru, tv, bv, q) = if use_uv {
                    let (lu, ru) = align_sprite_uv_axis(rx0_16, rx1_16, x0, x1, u0_16, u1_16);
                    let (tv, bv) = align_sprite_uv_axis(ry0_16, ry1_16, y0, y1, v0_16, v1_16);
                    (lu, ru, tv, bv, 1.0f32)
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
                let corners = [
                    (x0, y0, lu, tv),
                    (x1, y0, ru, tv),
                    (x1, y1, ru, bv),
                    (x0, y0, lu, tv),
                    (x1, y1, ru, bv),
                    (x0, y1, lu, bv),
                ];
                for (px, py, pu, pv) in corners {
                    push_raw_vertex(
                        &mut self.vtx_staging,
                        [px, py, z, fog],
                        rgba,
                        [pu, pv, q],
                        meta_idx,
                    );
                }
            }
            PrimType::Line | PrimType::LineStrip if prim.vertex_count >= 2 => {
                let v0 = vs[0];
                let v1 = vs[1];
                let x0 = v0.sx as f32 / 16.0;
                let y0 = v0.sy as f32 / 16.0;
                let x1 = v1.sx as f32 / 16.0;
                let y1 = v1.sy as f32 / 16.0;
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len = (dx * dx + dy * dy).sqrt().max(1e-4);
                let nx = -dy / len * 0.5;
                let ny = dx / len * 0.5;
                let c0 = if gouraud {
                    [f32::from(v0.r), f32::from(v0.g), f32::from(v0.b), f32::from(v0.a)]
                } else {
                    [f32::from(v1.r), f32::from(v1.g), f32::from(v1.b), f32::from(v1.a)]
                };
                let c1 = [f32::from(v1.r), f32::from(v1.g), f32::from(v1.b), f32::from(v1.a)];
                let z0 = normalize_z(v0.z, zpsm);
                let z1 = normalize_z(v1.z, zpsm);
                let f0 = f32::from(v0.fog) * (1.0 / 255.0);
                let f1 = f32::from(v1.fog) * (1.0 / 255.0);
                let stq0 = vertex_stq(v0, use_uv);
                let stq1 = vertex_stq(v1, use_uv);
                let quad = [
                    ([x0 - nx, y0 - ny, z0, f0], c0, stq0),
                    ([x0 + nx, y0 + ny, z0, f0], c0, stq0),
                    ([x1 + nx, y1 + ny, z1, f1], c1, stq1),
                    ([x0 - nx, y0 - ny, z0, f0], c0, stq0),
                    ([x1 + nx, y1 + ny, z1, f1], c1, stq1),
                    ([x1 - nx, y1 - ny, z1, f1], c1, stq1),
                ];
                for (pos, rgba, stq) in quad {
                    push_raw_vertex(&mut self.vtx_staging, pos, rgba, stq, meta_idx);
                }
            }
            PrimType::Point if prim.vertex_count >= 1 => {
                let v0 = vs[0];
                let x = (v0.sx >> 4) as f32;
                let y = (v0.sy >> 4) as f32;
                let z = normalize_z(v0.z, zpsm);
                let fog = f32::from(v0.fog) * (1.0 / 255.0);
                let rgba = [f32::from(v0.r), f32::from(v0.g), f32::from(v0.b), f32::from(v0.a)];
                let stq = vertex_stq(v0, use_uv);
                for (px, py) in [
                    (x, y),
                    (x + 1.0, y),
                    (x + 1.0, y + 1.0),
                    (x, y),
                    (x + 1.0, y + 1.0),
                    (x, y + 1.0),
                ] {
                    push_raw_vertex(&mut self.vtx_staging, [px, py, z, fog], rgba, stq, meta_idx);
                }
            }
            _ => return true,
        }

        let added = (self.vtx_staging.len() / VTX_WORDS) as u32 - first_vertex;
        if added == 0 {
            return true;
        }
        let scissor_1x = [sx0, sy0, sx1, sy1];
        let key = PipelineKey { blend_kind, ztst, depth_write, color_mask };
        let pass2_key = pass2.map(|(_, _, dw2, cm2)| PipelineKey {
            blend_kind,
            ztst,
            depth_write: dw2,
            color_mask: cm2,
        });
        self.push_draw_run(
            rt_key,
            zb_key,
            sampled_rt,
            fb_psm,
            key,
            pass2_key,
            scissor_1x,
            blend_fix,
            first_vertex,
            added,
        );

        if matches!(
            prim.attrs.prim_type,
            PrimType::Triangle | PrimType::TriangleStrip | PrimType::TriangleFan
        ) {
            self.last_draw_cache = Some(CachedDrawVal {
                state_gen: prim.state_gen,
                clut_gen: clut.generation.0,
                zpsm,
                use_uv,
                gouraud,
                meta_idx,
            });
        } else {
            self.last_draw_cache = None;
        }

        // Flush proactively if CLUT pool gets large to keep memory bounded.
        if self.clut_hashes.len() >= 1024 || self.runs.len() >= 8192 {
            let _ = self.flush_draws();
        }
        true
    }

    fn on_local_to_host_readback(
        &mut self,
        vram: &mut [u8],
        sbp: u32,
        _sbw: u32,
        _spsm: Psm,
        _sx: u32,
        _sy: u32,
        _w: u32,
        _h: u32,
    ) {
        if vram.len() < VRAM_LEN {
            return;
        }
        let _ = self.flush_draws();
        let s_page = sbp / 32;
        let matching_keys: Vec<RtKey> = self
            .color_rts
            .iter()
            .filter_map(|(&rk, rt)| {
                if !rt.dirty_in_vram {
                    return None;
                }
                let eff_h = if rt.used_height_1x > 0 { rt.used_height_1x } else { rt.height_1x };
                let span = Self::rt_page_span(rk.fbw_blocks, rt.psm, eff_h);
                let rt_end = rk.fbp_pages.saturating_add(span);
                if s_page >= rk.fbp_pages && s_page < rt_end { Some(rk) } else { None }
            })
            .collect();
        if matching_keys.is_empty() {
            return;
        }
        for rk in matching_keys {
            let _ = self.sync_rt_to_vram_gpu(rk);
        }
        // Copy updated `vram_buf` back to CPU `vram`.
        self.wait_all_in_flight();
        self.ctx.select_slot(self.cur_slot);
        if self.ctx.begin_cmd().is_ok() {
            self.ctx.cmd_copy_buffer(&self.vram_buf, &self.vram_readback, VRAM_LEN as u64);
            if self.ctx.submit_and_wait().is_ok()
                && let Some(src) = self.vram_readback.as_slice()
            {
                vram[..VRAM_LEN].copy_from_slice(&src[..VRAM_LEN]);
                self.cpu_vram_shadow[..VRAM_LEN].copy_from_slice(&src[..VRAM_LEN]);
            }
        }
    }

    fn on_load_state(&mut self, vram: &[u8], _clut: &ClutCache) {
        self.vtx_staging.clear();
        self.meta_staging.clear();
        self.clut_staging.clear();
        self.clut_hashes.clear();
        self.last_clut_gen = 0;
        self.last_tex0_state = None;
        self.last_rt_mark = None;
        self.last_meta = None;
        self.last_draw_cache = None;
        self.pending_dirty_rts.clear();
        self.dirty_rt_pages = [0; 8];
        self.runs.clear();
        self.frame_cmds.clear();
        self.cmd_run_cursor = 0;
        self.vram_stage_len = 0;
        self.sampled_vram_pages = [0; 8];
        self.queued_rt_pages = [0; 8];
        self.gpu_overwritten_vram_pages = [0; 8];
        self.prev_deint_dims = None;
        self.prev_deint_fields = 0;
        self.destroy_all_rts();
        if vram.len() >= VRAM_LEN {
            self.cpu_vram_shadow[..VRAM_LEN].copy_from_slice(&vram[..VRAM_LEN]);
        }
        self.dirty_vram_pages = [u64::MAX; 8];
        self.dirty_vram_blocks = [u32::MAX; 512];
        self.has_dirty_vram_pages = true;
    }

    fn render_display(
        &mut self,
        _vram: &[u8],
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
    ) -> Option<(u32, u32)> {
        self.render_display_impl(circuit, interlaced_frame, odd_field, out_rgba, false)
    }

    fn render_display_pipelined(
        &mut self,
        _vram: &[u8],
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_rgba: &mut Vec<u8>,
    ) -> Option<(u32, u32)> {
        self.render_display_impl(circuit, interlaced_frame, odd_field, out_rgba, true)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Drop for VulkanGsBackend {
    fn drop(&mut self) {
        self.wait_all_in_flight();
        self.ctx.wait_idle();
        #[cfg(unix)]
        self.shared_ring.destroy_all(&self.ctx);
        self.destroy_all_rts();
        self.ctx.destroy_image_2d_in_place(&mut self.dummy_rt);
        self.ctx.destroy_buffer_in_place(&mut self.vram_buf);
        self.ctx.destroy_buffer_in_place(&mut self.vram_readback);
        for slot in &mut self.slots {
            self.ctx.destroy_buffer_in_place(&mut slot.vram_stage);
            self.ctx.destroy_buffer_in_place(&mut slot.vtx_buf);
            self.ctx.destroy_buffer_in_place(&mut slot.meta_buf);
            self.ctx.destroy_buffer_in_place(&mut slot.clut_buf);
            self.ctx.destroy_buffer_in_place(&mut slot.out_readback);
        }
        self.ctx.destroy_buffer_in_place(&mut self.out_buf_a);
        self.ctx.destroy_buffer_in_place(&mut self.out_buf_b);
        for b in &mut self.field_hist {
            self.ctx.destroy_buffer_in_place(b);
        }
        self.ctx.destroy_compute_pipeline_in_place(&mut self.cp_vram_blit);
        self.ctx.destroy_compute_pipeline_in_place(&mut self.cp_deinterlace);
        self.ctx.destroy_compute_pipeline_in_place(&mut self.cp_fxaa);
        self.ctx.destroy_graphics_pipelines_in_place(&mut self.gfx);
    }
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

/// Maps a PS2 `SPRITE` `UV` axis from ordered raw 12.4 endpoints `(r0_16, r1_16)`
/// and 10.4 texel endpoints `(uv0_16, uv1_16)` onto the rounded pixel span
/// `[p0, p1)` for Vulkan rasterization.
///
/// On PS2 GS hardware, pixel centers sit at integer coordinates (`px.0`) while
/// texel centers sit at `tx + 0.5`. When a sprite uses fractional XY endpoints
/// or `.5` texel-center UVs (e.g. `xy = 64.0..127.5`, `uv = 64.5..128.0`),
/// shifting by `-0.5 * slope` aligns Vulkan's `px + 0.5` pixel centers (and all
/// `scale x scale` upscaled subpixels inside `[px, px + 1)`) onto the exact
/// intended texels without crossing swizzle or tile boundaries.
#[inline]
fn align_sprite_uv_axis(
    r0_16: i32,
    r1_16: i32,
    p0: f32,
    p1: f32,
    uv0_16: u16,
    uv1_16: u16,
) -> (f32, f32) {
    let u0 = f32::from(uv0_16) * (1.0 / 16.0);
    let u1 = f32::from(uv1_16) * (1.0 / 16.0);
    let raw_span = (r1_16 - r0_16) as f32 * (1.0 / 16.0);
    if raw_span <= 0.0 {
        return (u0, u1);
    }
    if (r0_16 & 0xF) != 0 || (r1_16 & 0xF) != 0 || (uv0_16 & 0xF) == 8 {
        let r0 = r0_16 as f32 * (1.0 / 16.0);
        let slope = (u1 - u0) / raw_span;
        (u0 + (p0 - r0 - 0.5) * slope, u0 + (p1 - r0 - 0.5) * slope)
    } else {
        (u0, u1)
    }
}

#[inline]
fn normalize_z(z: u32, zpsm: Psm) -> f32 {
    match zpsm {
        Psm::Z16 | Psm::Z16S => ((z & 0xFFFF) as f32) * (1.0 / 65_535.0),
        Psm::Z24 => ((z & 0x00FF_FFFF) as f32) * (1.0 / 16_777_215.0),
        _ => (f64::from(z) / 4_294_967_295.0) as f32,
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

#[inline(always)]
fn pack_hw_vertex(
    v: Vertex,
    rgba_u8: [u8; 4],
    zpsm: Psm,
    use_uv: bool,
    meta_idx: u32,
) -> [u32; VTX_WORDS] {
    let stq = vertex_stq(v, use_uv);
    [
        (v.sx as f32 * (1.0 / 16.0)).to_bits(),
        (v.sy as f32 * (1.0 / 16.0)).to_bits(),
        normalize_z(v.z, zpsm).to_bits(),
        (f32::from(v.fog) * (1.0 / 255.0)).to_bits(),
        f32::from(rgba_u8[0]).to_bits(),
        f32::from(rgba_u8[1]).to_bits(),
        f32::from(rgba_u8[2]).to_bits(),
        f32::from(rgba_u8[3]).to_bits(),
        stq[0].to_bits(),
        stq[1].to_bits(),
        stq[2].to_bits(),
        meta_idx,
    ]
}

#[inline]
fn push_hw_vertex(
    out: &mut Vec<u32>,
    v: Vertex,
    rgba_u8: [u8; 4],
    zpsm: Psm,
    use_uv: bool,
    meta_idx: u32,
) {
    let w = pack_hw_vertex(v, rgba_u8, zpsm, use_uv, meta_idx);
    out.extend_from_slice(&w);
}

#[inline]
fn push_raw_vertex(
    out: &mut Vec<u32>,
    pos_z_fog: [f32; 4],
    rgba: [f32; 4],
    stq: [f32; 3],
    meta_idx: u32,
) {
    out.extend_from_slice(&[
        pos_z_fog[0].to_bits(),
        pos_z_fog[1].to_bits(),
        pos_z_fog[2].to_bits(),
        pos_z_fog[3].to_bits(),
        rgba[0].to_bits(),
        rgba[1].to_bits(),
        rgba[2].to_bits(),
        rgba[3].to_bits(),
        stq[0].to_bits(),
        stq[1].to_bits(),
        stq[2].to_bits(),
        meta_idx,
    ]);
}

#[inline]
fn pack_u32s<const B: usize>(words: &[u32]) -> [u8; B] {
    let mut out = [0u8; B];
    for (i, &w) in words.iter().enumerate() {
        let off = i * 4;
        if off + 4 <= B {
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    out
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
        // Verify direct `vram_stage` multi-upload + capacity growth preserves earlier staged bytes.
        let orig_cap = backend.slots[0].vram_stage.size as usize;
        backend.cpu_vram_shadow[0..256].fill(0xA5);
        backend.cpu_vram_shadow[256..512].fill(0x5A);
        backend.stage_vram_copy_run(0, 1);
        assert_eq!(backend.vram_stage_len, 256);
        // Force growth beyond current buffer size and verify prior 256 bytes survive intact.
        backend.ensure_vram_stage_cap(0, orig_cap + 4096).expect("grow vram_stage");
        backend.stage_vram_copy_run(1, 2);
        assert_eq!(backend.vram_stage_len, 512);
        let staged = backend.slots[0].vram_stage.as_slice().expect("mapped vram_stage");
        assert!(staged[0..256].iter().all(|&b| b == 0xA5));
        assert!(staged[256..512].iter().all(|&b| b == 0x5A));
        backend.vram_stage_len = 0;
        backend.frame_cmds.clear();

        // Verify `on_draw_tri_fast` hits on identical state_gen/clut_gen and misses when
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
        // Triangle 1 populates `last_draw_cache`; Triangle 2 takes `on_draw_tri_fast`.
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
        assert_eq!(vk.runs.len(), 2, "SCISSOR change must break fast-tri coalescing");
        assert_eq!(vk.runs[0].vertex_count, 6);
        assert_eq!(vk.runs[1].vertex_count, 3);
        assert_eq!(vk.runs[1].scissor_1x, [0, 0, 319, 223]);
    }

    #[test]
    fn align_sprite_uv_axis_maps_half_pixel_ps2_tiles_without_boundary_bleed() {
        // Shadow-buffer 64px tile copy: xy = 64.0..127.5, uv = 64.5..128.0 -> exact [64.0, 128.0).
        let (u0, u1) =
            align_sprite_uv_axis(64 * 16, 127 * 16 + 8, 64.0, 128.0, 64 * 16 + 8, 128 * 16);
        assert!((u0 - 64.0).abs() < 1e-5, "u0={u0}");
        assert!((u1 - 128.0).abs() < 1e-5, "u1={u1}");

        // 2:1 vertical field-resolve strip: xy = 7.5..15.5, uv = 16.0..32.0 -> exact [16.0, 32.0).
        let (v0, v1) = align_sprite_uv_axis(7 * 16 + 8, 15 * 16 + 8, 8.0, 16.0, 16 * 16, 32 * 16);
        assert!((v0 - 16.0).abs() < 1e-5, "v0={v0}");
        assert!((v1 - 32.0).abs() < 1e-5, "v1={v1}");

        // Plain integer-aligned UV sprite stays unchanged.
        let (p0, p1) = align_sprite_uv_axis(0, 64 * 16, 0.0, 64.0, 0, 64 * 16);
        assert_eq!((p0, p1), (0.0, 64.0));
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
                !vk.frame_cmds.iter().any(|c| matches!(c, FrameCmd::SyncRtToVram { .. })),
                "compatible RT-to-RT draw must not schedule 1x SyncRtToVram downsample"
            );
            let copy_run = vk.runs.last().expect("copy run");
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

        // Frame 0 exports 4 dedicated buffers and renders into slot 0.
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

        // Frames 1, 2, and 3 use slots 1, 2, and 3 with no reallocation.
        for expected_id in &ids_1x[1..] {
            let p = vk
                .render_display_shared(circuit, interlaced, odd)
                .expect("shared frame")
                .expect("free slot available");
            assert!(p.new_buffers.is_empty());
            assert_eq!(p.frame.id, *expected_id);
        }

        // All 4 slots are now held/queued by host: 5th call must return Ok(None)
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

        // Scaling up 1x -> 2x reallocates the ring with fresh IDs and 4x larger buffers.
        let mut cfg_2x = cfg;
        cfg_2x.render_scale = 2;
        vk.set_config(cfg_2x);
        let p_2x = vk
            .render_display_shared(circuit, interlaced, odd)
            .expect("shared 2x frame")
            .expect("fresh 2x slot 0 available");
        assert_eq!(p_2x.new_buffers.len(), 4);
        assert_eq!(p_2x.frame.size, (1280, 896));
        assert_eq!(p_2x.frame.stride, 1280 * 4);
        assert!(!ids_1x.contains(&p_2x.frame.id));
        assert!(p_2x.new_buffers[0].size >= 1280 * 896 * 4);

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
        // must NOT falsely alias FBP=0x8C to ZBP=0x118 or schedule SyncVramToDepth.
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
            assert!(
                !vk.frame_cmds.iter().any(|c| matches!(c, FrameCmd::SyncVramToDepth { .. })),
                "adjacent overscissored Ct32 color RT must not falsely alias Z16S Z-buffer"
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
                vk.frame_cmds.iter().any(|c| matches!(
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
            vk.frame_cmds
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
            assert_eq!(vk.runs.len(), 1, "2-pass ATE triangles must coalesce into 1 DrawRun");
            assert_eq!(vk.runs[0].vertex_count, 6, "2-pass ATE must not duplicate vertices");
            assert!(vk.runs[0].pass2_key.is_some(), "run must carry deferred pass2 pipeline");
            assert_eq!(vk.meta_staging.len(), META_WORDS, "2-pass ATE must not duplicate DrawMeta");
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
            assert_eq!(initial_pipes, 1, "FullDynamic must compile exactly 1 universal pipeline");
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
                final_pipes, 1,
                "FullDynamic must execute all blend/mask/depth permutations with 0 mid-game compiles"
            );
        }
    }
}
