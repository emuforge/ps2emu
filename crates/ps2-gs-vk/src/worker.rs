//! Dedicated Vulkan GS worker thread (MTGS) for `ps2-gs-vk`.
//!
//! Owns all Vulkan handles (`VkContext`, pipelines, render targets, depth targets,
//! staging/readback slots, and Unix `SharedRing`) on a dedicated OS thread so EE/VU/IOP
//! emulation overlaps Vulkan command recording, VRAM uploads, GPU submission, and
//! display deinterlacing/readback across two host cores.

use std::collections::HashMap;
#[cfg(target_os = "android")]
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle, ThreadId};

use ash::vk;
use ps2_gs::backend::{GsDeinterlaceMode, GsRenderConfig};
use ps2_gs::crtc::DisplayCircuit;
use ps2_gs::vram::{Psm, VRAM_LEN};
use ps2_gs::words::WordList;

#[cfg(target_os = "android")]
use crate::share::{AhbFrame, AhbRing};
#[cfg(unix)]
use crate::share::{DmabufFrame, DmabufRing, SharedFrame, SharedPresent, SharedRing};
use crate::vulkan::{
    Buffer, BufferMem, ComputePipeline, DeviceKind, DynamicStateLevel, GraphicsPipelines, Image2D,
    RenderPassBarrierBatch, RenderPassState, VkContext,
};
use crate::{
    CLUT_SLOT_WORDS, DrawRun, FrameCmd, INITIAL_CLUT_SLOTS, INITIAL_IDX_CAP, INITIAL_META_CAP,
    INITIAL_VTX_CAP, META_BYTES, META_WORDS, RT_HEIGHT_1X, RtKey, SyncTarget, TexCacheKey,
    TexCacheRef, VTX_BYTES, VTX_WORDS, VulkanGsBackend, ZbKey, pack_u32s, page_range_mask,
    page_span,
};

/// The lists of a [`FrameBatch`] and the buffers of a [`FrameSlot`] that the GPU reads them from.
const VTX: usize = 0;
const IDX: usize = 1;
const META: usize = 2;
const CLUT: usize = 3;
const VRAM: usize = 4;
/// How each is used, its bytes at the start, and its binding in `ds_gfx`.
const UPLOADS: [(vk::BufferUsageFlags, usize, Option<u32>); 5] = [
    (vk::BufferUsageFlags::STORAGE_BUFFER, INITIAL_VTX_CAP * VTX_BYTES, Some(4)),
    (vk::BufferUsageFlags::INDEX_BUFFER, INITIAL_IDX_CAP * 4, None),
    (vk::BufferUsageFlags::STORAGE_BUFFER, INITIAL_META_CAP * META_BYTES, Some(2)),
    (vk::BufferUsageFlags::STORAGE_BUFFER, INITIAL_CLUT_SLOTS * CLUT_SLOT_WORDS * 4, Some(1)),
    (vk::BufferUsageFlags::TRANSFER_SRC, VRAM_LEN, None),
];

/// Owned per-frame CPU draw/upload staging batch transferred from the EE thread
/// to the dedicated GS worker thread and recycled to avoid per-frame allocations.
pub(crate) struct FrameBatch {
    pub(crate) vtx_staging: WordList,
    pub(crate) idx_staging: WordList,
    pub(crate) meta_staging: WordList,
    pub(crate) clut_staging: WordList,
    pub(crate) vram_stage: WordList,
    /// What the five lists are in, by `VTX` to `VRAM`. See [`GpuWorker::take_uploads`].
    buffers: [Option<Buffer>; 5],
    pub(crate) runs: Vec<DrawRun>,
    pub(crate) frame_cmds: Vec<FrameCmd>,
    pub(crate) vertex_count: u64,
}

impl FrameBatch {
    pub(crate) fn new() -> Self {
        Self {
            vtx_staging: WordList::with_capacity(INITIAL_VTX_CAP * VTX_WORDS),
            idx_staging: WordList::with_capacity(INITIAL_IDX_CAP),
            meta_staging: WordList::with_capacity(INITIAL_META_CAP * META_WORDS),
            clut_staging: WordList::with_capacity(32 * CLUT_SLOT_WORDS),
            vram_stage: WordList::with_capacity(64 * 1024),
            buffers: [const { None }; 5],
            runs: Vec::with_capacity(1024),
            frame_cmds: Vec::with_capacity(64),
            vertex_count: 0,
        }
    }

    pub(crate) fn clear_for_recycle(&mut self) {
        self.vtx_staging.clear();
        self.idx_staging.clear();
        self.meta_staging.clear();
        self.clut_staging.clear();
        self.vram_stage.clear();
        self.runs.clear();
        self.frame_cmds.clear();
        self.vertex_count = 0;
    }

    fn lists(&mut self) -> [(&mut WordList, &mut Option<Buffer>); 5] {
        let [vtx, idx, meta, clut, vram] = &mut self.buffers;
        [
            (&mut self.vtx_staging, vtx),
            (&mut self.idx_staging, idx),
            (&mut self.meta_staging, meta),
            (&mut self.clut_staging, clut),
            (&mut self.vram_stage, vram),
        ]
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.frame_cmds.is_empty() && self.runs.is_empty()
    }
}

/// Static adapter metadata returned once when the GS worker thread initializes Vulkan.
pub(crate) struct WorkerInitInfo {
    pub(crate) device_name: String,
    pub(crate) device_kind: DeviceKind,
    pub(crate) dynamic_state: DynamicStateLevel,
    pub(crate) device_uuid: [u8; 16],
    pub(crate) driver_uuid: [u8; 16],
    pub(crate) supports_sharing: bool,
    pub(crate) supports_dmabuf: bool,
    pub(crate) supports_android_ahb: bool,
    pub(crate) thread_id: ThreadId,
    pub(crate) worker_tid: Option<i32>,
}

/// Completed CPU readback payload `(width, height, rgba_bytes)` returned by the GS worker.
pub(crate) type ReadbackReply = Option<(u32, u32, Vec<u8>)>;

/// Handle bundle returned by [`spawn_worker`].
pub(crate) struct SpawnedWorker {
    pub(crate) cmd_tx: mpsc::SyncSender<GsCmd>,
    pub(crate) recycle_rx: mpsc::Receiver<FrameBatch>,
    pub(crate) handle: JoinHandle<()>,
    pub(crate) info: WorkerInitInfo,
}

/// Commands sent from `VulkanGsBackend` (EE thread) to `GpuWorker` (GS thread).
pub(crate) enum GsCmd {
    /// Asynchronous mid-frame draw/VRAM batch flush (non-blocking).
    SubmitDraws { batch: FrameBatch },
    /// Runtime config update (recreates RTs when `render_scale` changes).
    SetConfig {
        batch: Option<FrameBatch>,
        config: GsRenderConfig,
        #[cfg(unix)]
        reset_shared: bool,
        reply: Option<mpsc::SyncSender<()>>,
    },
    /// Synchronous GS->EE `TRXDIR = 1` VRAM readback for matching dirty RTs.
    /// Does the draws, and answers with the 8 KiB pages of VRAM in the mask, one after another.
    ReadPages {
        batch: FrameBatch,
        pages: [u64; 8],
        reply: mpsc::SyncSender<Result<Vec<u8>, String>>,
    },
    /// Synchronous copy of VRAM with `targets` written to it, for a savestate.
    SnapshotVram {
        batch: FrameBatch,
        targets: Vec<SyncTarget>,
        reply: mpsc::SyncSender<Option<Vec<u8>>>,
    },
    /// Reset all RTs and state on savestate load.
    LoadState { reply: mpsc::SyncSender<()> },
    /// Synchronous display render + CPU RGBA8888 readback.
    RenderDisplaySync {
        batch: FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_buf: Vec<u8>,
        reply: mpsc::SyncSender<ReadbackReply>,
    },
    /// Asynchronous pipelined display render + CPU RGBA8888 readback on GS thread.
    RenderDisplayPipelined {
        batch: FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_buf: Vec<u8>,
        reply: mpsc::SyncSender<ReadbackReply>,
    },
    /// Asynchronous zero-copy `Screen::share` render directly into exported ring buffer.
    #[cfg(unix)]
    RenderDisplayShared {
        batch: FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        released_ids: Vec<u32>,
        reply: mpsc::SyncSender<Result<Option<SharedPresent>, String>>,
    },
    /// Tear down the Unix external-memory shared ring cleanly.
    #[cfg(unix)]
    DisableSharing { reply: mpsc::SyncSender<()> },
    /// Asynchronous zero-copy Linux DMA-BUF render into a 4-slot streaming ring.
    #[cfg(unix)]
    RenderDisplayDmabuf {
        batch: FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        released_ids: Vec<u32>,
        reply: mpsc::SyncSender<Result<Option<DmabufFrame>, String>>,
    },
    /// Tear down the Unix Linux DMA-BUF ring cleanly.
    #[cfg(unix)]
    DisableDmabuf { reply: mpsc::SyncSender<()> },
    /// Asynchronous zero-copy Android `AHardwareBuffer` render into a 4-slot ring.
    #[cfg(target_os = "android")]
    RenderDisplayAndroidAhb {
        batch: FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        released: Vec<(u32, Option<OwnedFd>)>,
        reply: mpsc::SyncSender<Result<Option<AhbFrame>, String>>,
    },
    /// Tear down the Android `AHardwareBuffer` ring cleanly.
    #[cfg(target_os = "android")]
    DisableAndroidAhb { reply: mpsc::SyncSender<()> },
    /// Clean worker shutdown and Vulkan resource teardown.
    /// Ends the thread. `batches` are all there are, with the memory they were lent.
    Shutdown { batches: Vec<FrameBatch> },
}

struct ColorRt {
    image: Image2D,
    ds_blit: vk::DescriptorSet,
    ds_gfx: [vk::DescriptorSet; 2],
    width_1x: u32,
    height_1x: u32,
    used_height_1x: u32,
    psm: Psm,
    dirty_in_vram: bool,
    has_gpu_draws: bool,
    needs_gfx_barrier: bool,
}

struct DepthRt {
    image: Image2D,
    ds_blit: vk::DescriptorSet,
    needs_gfx_barrier: bool,
}

/// Maximum number of decoded hardware `VkImage` textures kept live in the GS
/// texture cache before LRU eviction retires unused textures.
const MAX_CACHED_TEXTURES: usize = 256;

/// Maximum number of idle `VkImage` textures retained in the size-bucketed pool
/// to avoid per-frame `vkAllocateMemory` / `vkFreeMemory` kernel ioctls when
/// titles stream dynamic textures through VRAM.
const MAX_POOLED_TEXTURES: usize = 256;

struct PooledTex {
    image: Image2D,
    ds_sample: [vk::DescriptorSet; 8],
}

impl PooledTex {
    fn destroy(self, ctx: &VkContext) {
        for ds in self.ds_sample {
            ctx.free_descriptor_set(ds);
        }
        ctx.destroy_image_2d(self.image);
    }
}

struct CachedTex {
    dims: (u16, u16),
    tex: PooledTex,
    page_mask: [u64; 8],
    last_used: u64,
}

struct TextureCache {
    samplers: [vk::Sampler; 8],
    dummy_tex: Image2D,
    dummy_tex_ds: vk::DescriptorSet,
    entries: HashMap<TexCacheKey, CachedTex>,
    /// Idle `(tw, th)` images + sampler descriptor sets recycled from retired
    /// textures so streaming texture uploads incur zero `vkAllocateMemory` calls.
    pool: HashMap<(u16, u16), Vec<PooledTex>>,
    pooled_count: usize,
    /// Retired textures tagged with a 2-bit mask of command-buffer slots that
    /// may still reference them (bit 0 = slot 0, bit 1 = slot 1).
    retired_tex: Vec<(u8, (u16, u16), PooledTex)>,
    /// Reusable compute decode descriptor sets (`cp_tex_decode`).
    decode_ds_pool: Vec<vk::DescriptorSet>,
    /// In-flight compute decode descriptor sets returned to `decode_ds_pool`
    /// once their slot finishes.
    retired_decode_ds: Vec<(u8, vk::DescriptorSet)>,
    use_stamp: u64,
}

impl TextureCache {
    fn new(ctx: &VkContext, tex_set_layout: vk::DescriptorSetLayout) -> Result<Self, String> {
        let mut samplers = [vk::Sampler::null(); 8];
        for (idx, slot) in samplers.iter_mut().enumerate() {
            let wms_clamp = (idx & 1) != 0;
            let wmt_clamp = (idx & 2) != 0;
            let linear = (idx & 4) != 0;
            *slot = match ctx.create_sampler(wms_clamp, wmt_clamp, linear) {
                Ok(s) => s,
                Err(e) => {
                    for s in samplers {
                        ctx.destroy_sampler(s);
                    }
                    return Err(e);
                }
            };
        }
        let dummy_tex = ctx.create_image_2d(
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let dummy_tex_ds = ctx.alloc_descriptor_set(tex_set_layout)?;
        ctx.write_desc_sampler(dummy_tex_ds, 0, &dummy_tex, samplers[0]);
        Ok(Self {
            samplers,
            dummy_tex,
            dummy_tex_ds,
            entries: HashMap::with_capacity(MAX_CACHED_TEXTURES),
            pool: HashMap::with_capacity(32),
            pooled_count: 0,
            retired_tex: Vec::with_capacity(64),
            decode_ds_pool: Vec::with_capacity(64),
            retired_decode_ds: Vec::with_capacity(64),
            use_stamp: 0,
        })
    }

    fn return_to_pool(&mut self, ctx: &VkContext, dims: (u16, u16), mut tex: PooledTex) {
        if self.pooled_count < MAX_POOLED_TEXTURES {
            tex.image.layout = vk::ImageLayout::UNDEFINED;
            self.pool.entry(dims).or_default().push(tex);
            self.pooled_count += 1;
        } else {
            tex.destroy(ctx);
        }
    }

    fn reclaim_slot(&mut self, ctx: &VkContext, slot: usize) {
        let clear = !(1u8 << (slot & 1));
        let mut i = 0;
        while i < self.retired_tex.len() {
            self.retired_tex[i].0 &= clear;
            if self.retired_tex[i].0 == 0 {
                let (_, dims, tex) = self.retired_tex.swap_remove(i);
                self.return_to_pool(ctx, dims, tex);
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < self.retired_decode_ds.len() {
            self.retired_decode_ds[j].0 &= clear;
            if self.retired_decode_ds[j].0 == 0 {
                let (_, ds) = self.retired_decode_ds.swap_remove(j);
                self.decode_ds_pool.push(ds);
            } else {
                j += 1;
            }
        }
    }

    fn reclaim_all(&mut self, ctx: &VkContext) {
        let retired = std::mem::take(&mut self.retired_tex);
        for (_, dims, tex) in retired {
            self.return_to_pool(ctx, dims, tex);
        }
        for (_, ds) in self.retired_decode_ds.drain(..) {
            self.decode_ds_pool.push(ds);
        }
    }

    fn invalidate_pages(&mut self, pages: &[u64; 8], live_mask: u8) {
        if self.entries.is_empty() || *pages == [0; 8] {
            return;
        }
        let mut dead_keys: Vec<TexCacheKey> = Vec::new();
        for (&k, entry) in &self.entries {
            if (0..8).any(|w| (entry.page_mask[w] & pages[w]) != 0) {
                dead_keys.push(k);
            }
        }
        for k in dead_keys {
            if let Some(entry) = self.entries.remove(&k) {
                self.retired_tex.push((live_mask, entry.dims, entry.tex));
            }
        }
    }

    fn evict_if_full(&mut self, cur_cmd_stamp: u64, live_mask: u8) {
        while self.entries.len() >= MAX_CACHED_TEXTURES {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.last_used < cur_cmd_stamp)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&k, _)| k);
            let Some(k) = victim else {
                break;
            };
            if let Some(entry) = self.entries.remove(&k) {
                self.retired_tex.push((live_mask, entry.dims, entry.tex));
            }
        }
    }

    fn clear_all(&mut self, ctx: &VkContext) {
        for (_, _, tex) in self.retired_tex.drain(..) {
            tex.destroy(ctx);
        }
        for (_, entry) in self.entries.drain() {
            entry.tex.destroy(ctx);
        }
        for (_, list) in self.pool.drain() {
            for tex in list {
                tex.destroy(ctx);
            }
        }
        self.pooled_count = 0;
        for (_, ds) in self.retired_decode_ds.drain(..) {
            ctx.free_descriptor_set(ds);
        }
        for ds in self.decode_ds_pool.drain(..) {
            ctx.free_descriptor_set(ds);
        }
    }

    fn destroy_all(&mut self, ctx: &VkContext) {
        self.clear_all(ctx);
        ctx.free_descriptor_set(self.dummy_tex_ds);
        self.dummy_tex_ds = vk::DescriptorSet::null();
        ctx.destroy_image_2d_in_place(&mut self.dummy_tex);
        for s in &mut self.samplers {
            ctx.destroy_sampler(*s);
            *s = vk::Sampler::null();
        }
    }
}

struct FrameSlot {
    uploads: [Buffer; 5],
    out_readback: Buffer,
    ds_gfx: vk::DescriptorSet,
    ds_deint: vk::DescriptorSet,
    ds_fxaa: vk::DescriptorSet,
    in_flight: bool,
}

struct GpuWorker {
    ctx: VkContext,
    config: GsRenderConfig,
    gfx: GraphicsPipelines,
    cp_vram_blit: ComputePipeline,
    cp_tex_decode: ComputePipeline,
    cp_deinterlace: ComputePipeline,
    cp_fxaa: ComputePipeline,

    vram_buf: Buffer,
    vram_readback: Buffer,
    /// Keeps `vram_buf` while [`Self::snapshot_vram`] writes targets to it.
    vram_keep: Buffer,
    out_buf_a: Buffer,
    out_buf_b: Buffer,
    /// Linear Z between a depth image and `vram_blit.comp`.
    depth_stage: Buffer,
    field_hist: [Buffer; 3],
    field_hist_idx: usize,
    out_buf_pixels: usize,
    prev_deint_dims: Option<(u32, u32)>,
    prev_deint_fields: u8,
    prev_deint_odd: bool,

    slots: [FrameSlot; 2],
    cur_slot: usize,
    ds_blit: vk::DescriptorSet,

    color_rts: HashMap<RtKey, ColorRt>,
    depth_rts: HashMap<ZbKey, DepthRt>,
    framebuffers: HashMap<(RtKey, ZbKey), vk::Framebuffer>,
    dummy_rt: Image2D,
    tex_cache: TextureCache,

    copy_batch_scratch: Vec<vk::BufferCopy>,
    run_fbs_scratch: Vec<vk::Framebuffer>,
    run_pipes_scratch: Vec<(vk::Pipeline, Option<vk::Pipeline>)>,
    run_tex_ds_scratch: Vec<Option<vk::DescriptorSet>>,
    decoded_tex_scratch: Vec<vk::Image>,

    active_scale: u32,
    #[cfg(unix)]
    shared_ring: SharedRing,
    #[cfg(unix)]
    dmabuf_ring: DmabufRing,
    #[cfg(target_os = "android")]
    ahb_ring: AhbRing,
    compiled_gfx_count: Arc<AtomicUsize>,
    recycle_tx: mpsc::Sender<FrameBatch>,
}

/// Width of a render target in 1x pixels.
fn target_width_1x(fbw_blocks: u32) -> u32 {
    (fbw_blocks.max(1) * 64).min(1024)
}

/// Spawns the dedicated `"ps2-gs-vk"` worker thread and waits for Vulkan
/// initialization to succeed or fail.
pub(crate) fn spawn_worker(
    preferred_device: Option<usize>,
    most_dynamic: DynamicStateLevel,
    config: GsRenderConfig,
    compiled_gfx_count: Arc<AtomicUsize>,
) -> Result<SpawnedWorker, String> {
    let (cmd_tx, cmd_rx) = mpsc::sync_channel::<GsCmd>(4);
    let (recycle_tx, recycle_rx) = mpsc::channel::<FrameBatch>();
    let (init_tx, init_rx) = mpsc::sync_channel::<Result<WorkerInitInfo, String>>(1);

    // Pre-seed 2 empty batches so the EE thread swaps without heap allocations.
    let _ = recycle_tx.send(FrameBatch::new());
    let _ = recycle_tx.send(FrameBatch::new());

    let handle = thread::Builder::new()
        .name("ps2-gs-vk".into())
        .spawn(move || {
            let mut worker = match GpuWorker::new(
                preferred_device,
                most_dynamic,
                config,
                compiled_gfx_count,
                recycle_tx,
            ) {
                Ok((w, info)) => {
                    let _ = init_tx.send(Ok(info));
                    w
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            worker.run_loop(cmd_rx);
        })
        .map_err(|e| format!("failed to spawn ps2-gs-vk worker thread: {e}"))?;

    match init_rx.recv() {
        Ok(Ok(info)) => Ok(SpawnedWorker { cmd_tx, recycle_rx, handle, info }),
        Ok(Err(e)) => {
            let _ = handle.join();
            Err(e)
        }
        Err(_) => {
            let _ = handle.join();
            Err("ps2-gs-vk worker thread exited during initialization".into())
        }
    }
}

impl GpuWorker {
    fn new(
        preferred_device: Option<usize>,
        most_dynamic: DynamicStateLevel,
        config: GsRenderConfig,
        compiled_gfx_count: Arc<AtomicUsize>,
        recycle_tx: mpsc::Sender<FrameBatch>,
    ) -> Result<(Self, WorkerInitInfo), String> {
        let ctx = VkContext::new(preferred_device, most_dynamic)?;
        let mut gfx = ctx
            .create_graphics_pipelines(crate::shaders::RASTER_VERT, crate::shaders::RASTER_FRAG)?;
        ctx.prewarm_gfx_pipelines(&mut gfx)?;
        compiled_gfx_count.store(gfx.compiled_count(), Ordering::Relaxed);

        let cp_vram_blit = ctx.create_compute_pipeline(
            crate::shaders::VRAM_BLIT_COMP,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            ],
            32,
        )?;
        let cp_tex_decode = ctx.create_compute_pipeline(
            crate::shaders::TEX_DECODE_COMP,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
            ],
            32,
        )?;
        let cp_deinterlace = ctx.create_compute_pipeline(
            crate::shaders::DEINTERLACE_COMP,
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
            crate::shaders::FXAA_COMP,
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
        let vram_keep = ctx.create_buffer(
            VRAM_LEN as u64,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            BufferMem::DeviceLocal,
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
        let depth_stage = ctx.create_buffer(
            out_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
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
        let tex_cache = TextureCache::new(&ctx, gfx.tex_set_layout)?;

        let make_slot = || -> Result<FrameSlot, String> {
            let upload = |k: usize| {
                let (usage, bytes, _) = UPLOADS[k];
                ctx.create_buffer(bytes as u64, usage, BufferMem::HostUpload)
            };
            let uploads = [upload(VTX)?, upload(IDX)?, upload(META)?, upload(CLUT)?, upload(VRAM)?];
            let out_readback = ctx.create_buffer(
                out_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                BufferMem::HostReadback,
            )?;
            let ds_gfx = ctx.alloc_descriptor_set(gfx.set_layout)?;
            ctx.write_desc_ssbo(ds_gfx, 0, &vram_buf);
            ctx.write_desc_ssbo(ds_gfx, 1, &uploads[CLUT]);
            ctx.write_desc_ssbo(ds_gfx, 2, &uploads[META]);
            ctx.write_desc_sampler(ds_gfx, 3, &tex_cache.dummy_tex, tex_cache.samplers[7]);
            ctx.write_desc_ssbo(ds_gfx, 4, &uploads[VTX]);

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
            Ok(FrameSlot { uploads, out_readback, ds_gfx, ds_deint, ds_fxaa, in_flight: false })
        };
        let slots = [make_slot()?, make_slot()?];

        let ds_blit = ctx.alloc_descriptor_set(cp_vram_blit.set_layout)?;
        ctx.write_desc_ssbo(ds_blit, 0, &vram_buf);
        ctx.write_desc_storage_image(ds_blit, 1, &dummy_rt);
        ctx.write_desc_ssbo(ds_blit, 2, &depth_stage);
        ctx.write_desc_sampler(ds_blit, 3, &tex_cache.dummy_tex, tex_cache.samplers[3]);

        let info = WorkerInitInfo {
            device_name: ctx.device_name.clone(),
            device_kind: ctx.device_kind,
            dynamic_state: ctx.dynamic_state,
            device_uuid: ctx.device_uuid,
            driver_uuid: ctx.driver_uuid,
            supports_sharing: ctx.supports_external_fd(),
            supports_dmabuf: ctx.supports_dmabuf(),
            supports_android_ahb: ctx.supports_android_ahb(),
            thread_id: thread::current().id(),
            #[cfg(target_os = "android")]
            worker_tid: Some(configure_android_worker_thread(
                ctx.supports_android_ahb(),
                ctx.dynamic_state,
            )),
            #[cfg(not(target_os = "android"))]
            worker_tid: None,
        };

        let mut worker = Self {
            ctx,
            config,
            gfx,
            cp_vram_blit,
            cp_tex_decode,
            cp_deinterlace,
            cp_fxaa,
            vram_buf,
            vram_readback,
            vram_keep,
            out_buf_a,
            out_buf_b,
            depth_stage,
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
            tex_cache,
            copy_batch_scratch: Vec::with_capacity(128),
            run_fbs_scratch: Vec::with_capacity(256),
            run_pipes_scratch: Vec::with_capacity(256),
            run_tex_ds_scratch: Vec::with_capacity(256),
            decoded_tex_scratch: Vec::with_capacity(32),
            active_scale: config.render_scale,
            #[cfg(unix)]
            shared_ring: SharedRing::new(),
            #[cfg(unix)]
            dmabuf_ring: DmabufRing::new(),
            #[cfg(target_os = "android")]
            ahb_ring: AhbRing::new(),
            compiled_gfx_count,
            recycle_tx,
        };
        worker.ctx.begin_cmd()?;
        worker.ctx.cmd_clear_color_image(&mut worker.dummy_rt);
        worker.ctx.cmd_transition_image(&mut worker.dummy_rt, vk::ImageLayout::GENERAL);
        worker.ctx.cmd_clear_color_image(&mut worker.tex_cache.dummy_tex);
        worker.ctx.cmd_transition_image(
            &mut worker.tex_cache.dummy_tex,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        worker.ctx.submit_and_wait()?;
        Ok((worker, info))
    }

    fn recycle(&self, mut batch: FrameBatch) {
        batch.clear_for_recycle();
        let _ = self.recycle_tx.send(batch);
    }

    fn run_loop(&mut self, cmd_rx: mpsc::Receiver<GsCmd>) {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                GsCmd::SubmitDraws { mut batch } => {
                    let s = self.cur_slot;
                    if self.wait_slot_if_in_flight(s).is_ok()
                        && self.prepare_and_record_draws(s, &mut batch).unwrap_or(false)
                        && self.ctx.submit_async().is_ok()
                    {
                        self.slots[s].in_flight = true;
                        self.cur_slot = 1 - s;
                    }
                    self.recycle(batch);
                }
                GsCmd::SetConfig {
                    mut batch,
                    config,
                    #[cfg(unix)]
                    reset_shared,
                    reply,
                } => {
                    let scale_changed = config.render_scale != self.active_scale;
                    self.config = config;
                    if scale_changed {
                        if let Some(b) = &mut batch {
                            let _ = self.flush_draws_sync(b);
                        }
                        self.destroy_all_rts();
                        #[cfg(unix)]
                        if reset_shared {
                            self.shared_ring.destroy_all(&self.ctx);
                            self.dmabuf_ring.destroy_all(&self.ctx);
                            #[cfg(target_os = "android")]
                            self.ahb_ring.destroy_all(&self.ctx);
                        }
                        self.active_scale = config.render_scale;
                    } else if let Some(b) = &mut batch
                        && !b.is_empty()
                    {
                        let s = self.cur_slot;
                        if self.wait_slot_if_in_flight(s).is_ok()
                            && self.prepare_and_record_draws(s, b).unwrap_or(false)
                            && self.ctx.submit_async().is_ok()
                        {
                            self.slots[s].in_flight = true;
                            self.cur_slot = 1 - s;
                        }
                    }
                    if let Some(b) = batch {
                        self.recycle(b);
                    }
                    if let Some(tx) = reply {
                        let _ = tx.send(());
                    }
                }
                GsCmd::ReadPages { mut batch, pages, reply } => {
                    let data = self.read_pages(&mut batch, &pages);
                    self.recycle(batch);
                    let _ = reply.send(data);
                }
                GsCmd::SnapshotVram { mut batch, targets, reply } => {
                    let data = self.snapshot_vram(&mut batch, &targets);
                    self.recycle(batch);
                    let _ = reply.send(data.ok());
                }
                GsCmd::LoadState { reply } => {
                    self.wait_all_in_flight();
                    self.prev_deint_dims = None;
                    self.prev_deint_fields = 0;
                    self.destroy_all_rts();
                    self.tex_cache.clear_all(&self.ctx);
                    let _ = reply.send(());
                }
                GsCmd::RenderDisplaySync {
                    mut batch,
                    circuit,
                    interlaced_frame,
                    odd_field,
                    out_buf,
                    reply,
                } => {
                    let res = self.render_display_readback(
                        &mut batch,
                        circuit,
                        interlaced_frame,
                        odd_field,
                        out_buf,
                        false,
                    );
                    self.recycle(batch);
                    let _ = reply.send(res);
                }
                GsCmd::RenderDisplayPipelined {
                    mut batch,
                    circuit,
                    interlaced_frame,
                    odd_field,
                    out_buf,
                    reply,
                } => {
                    let res = self.render_display_readback(
                        &mut batch,
                        circuit,
                        interlaced_frame,
                        odd_field,
                        out_buf,
                        true,
                    );
                    self.recycle(batch);
                    let _ = reply.send(res);
                }
                #[cfg(unix)]
                GsCmd::RenderDisplayShared {
                    mut batch,
                    circuit,
                    interlaced_frame,
                    odd_field,
                    released_ids,
                    reply,
                } => {
                    for id in released_ids {
                        self.shared_ring.mark_released(id);
                    }
                    let res = self.render_display_shared(
                        &mut batch,
                        circuit,
                        interlaced_frame,
                        odd_field,
                    );
                    self.recycle(batch);
                    let _ = reply.send(res);
                }
                #[cfg(unix)]
                GsCmd::DisableSharing { reply } => {
                    self.wait_all_in_flight();
                    self.shared_ring.destroy_all(&self.ctx);
                    let _ = reply.send(());
                }
                #[cfg(unix)]
                GsCmd::RenderDisplayDmabuf {
                    mut batch,
                    circuit,
                    interlaced_frame,
                    odd_field,
                    released_ids,
                    reply,
                } => {
                    for id in released_ids {
                        self.dmabuf_ring.mark_released(id);
                    }
                    let res = self.render_display_dmabuf(
                        &mut batch,
                        circuit,
                        interlaced_frame,
                        odd_field,
                    );
                    self.recycle(batch);
                    let _ = reply.send(res);
                }
                #[cfg(unix)]
                GsCmd::DisableDmabuf { reply } => {
                    self.wait_all_in_flight();
                    self.dmabuf_ring.destroy_all(&self.ctx);
                    let _ = reply.send(());
                }
                #[cfg(target_os = "android")]
                GsCmd::RenderDisplayAndroidAhb {
                    mut batch,
                    circuit,
                    interlaced_frame,
                    odd_field,
                    released,
                    reply,
                } => {
                    for (id, release_fd) in released {
                        self.ahb_ring.mark_released(id, release_fd);
                    }
                    let res = self.render_display_android_ahb(
                        &mut batch,
                        circuit,
                        interlaced_frame,
                        odd_field,
                    );
                    self.recycle(batch);
                    let _ = reply.send(res);
                }
                #[cfg(target_os = "android")]
                GsCmd::DisableAndroidAhb { reply } => {
                    self.wait_all_in_flight();
                    self.ahb_ring.destroy_all(&self.ctx);
                    let _ = reply.send(());
                }
                GsCmd::Shutdown { batches } => {
                    for mut batch in batches {
                        for (list, buf) in batch.lists() {
                            self.retire(list, buf);
                        }
                    }
                    break;
                }
            }
        }
    }

    fn wait_slot_if_in_flight(&mut self, slot: usize) -> Result<(), String> {
        let s = slot & 1;
        if self.slots[s].in_flight {
            self.ctx.wait_slot(s)?;
            self.slots[s].in_flight = false;
            self.tex_cache.reclaim_slot(&self.ctx, s);
        }
        Ok(())
    }

    fn wait_all_in_flight(&mut self) {
        for s in 0..2 {
            if self.slots[s].in_flight {
                let _ = self.ctx.wait_slot(s);
                self.slots[s].in_flight = false;
            }
        }
        self.tex_cache.reclaim_all(&self.ctx);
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
            self.ctx.free_descriptor_set(zb.ds_blit);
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
        Ok(())
    }

    /// Makes `depth_stage` large enough for `pixels` Z values.
    fn ensure_depth_stage(&mut self, pixels: usize) -> Result<(), String> {
        let bytes = (pixels * 4) as u64;
        if bytes <= self.depth_stage.size {
            return Ok(());
        }
        self.wait_all_in_flight();
        let larger = self.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            BufferMem::DeviceLocal,
        )?;
        let old = std::mem::replace(&mut self.depth_stage, larger);
        self.ctx.destroy_buffer(old);
        self.ctx.write_desc_ssbo(self.ds_blit, 2, &self.depth_stage);
        for rt in self.color_rts.values() {
            self.ctx.write_desc_ssbo(rt.ds_blit, 2, &self.depth_stage);
        }
        for zb in self.depth_rts.values() {
            self.ctx.write_desc_ssbo(zb.ds_blit, 2, &self.depth_stage);
        }
        Ok(())
    }

    /// Has slot `s` read what is in the batch's lists. A list that is in a buffer of the
    /// batch changes places with the slot's, which the GPU is done with, and any other one is
    /// copied. The batch gets lent memory for its next lists where the host reads it fast.
    fn take_uploads(&mut self, s: usize, batch: &mut FrameBatch) -> Result<(), String> {
        self.wait_slot_if_in_flight(s)?;
        for (k, (list, spare)) in batch.lists().into_iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let (usage, _, binding) = UPLOADS[k];
            let bytes = (list.len() * 4) as u64;
            let old = self.slots[s].uploads[k].handle;
            let in_buffer = list.is_in_lent();
            if !in_buffer {
                if bytes > self.slots[s].uploads[k].size {
                    let cap = bytes.next_power_of_two();
                    let larger = self.ctx.create_buffer(cap, usage, BufferMem::HostUpload)?;
                    self.ctx
                        .destroy_buffer(std::mem::replace(&mut self.slots[s].uploads[k], larger));
                }
                self.slots[s].uploads[k].copy_from_u32_slice(list);
                self.retire(list, spare);
                let size = self.slots[s].uploads[k].size;
                if self.slots[s].uploads[k].is_cached() {
                    *spare = self.ctx.create_buffer(size, usage, BufferMem::HostUpload).ok();
                }
            } else if let (Some(words), Some(buf)) = (list.take_lent(), spare.as_mut()) {
                self.ctx.give_back(buf, words);
                std::mem::swap(buf, &mut self.slots[s].uploads[k]);
            }
            if let Some(words) = spare.as_mut().and_then(|buf| self.ctx.lend(buf)) {
                list.lend(words);
            } else if let Some(buf) = spare.take() {
                self.ctx.destroy_buffer(buf);
            }
            let slot = &self.slots[s];
            if let Some(binding) = binding
                && slot.uploads[k].handle != old
            {
                self.ctx.write_desc_ssbo(slot.ds_gfx, binding, &slot.uploads[k]);
                for rt in self.color_rts.values() {
                    self.ctx.write_desc_ssbo(rt.ds_gfx[s], binding, &slot.uploads[k]);
                }
            }
        }
        Ok(())
    }

    /// Destroys the buffer that a list was lent.
    fn retire(&self, list: &mut WordList, buf: &mut Option<Buffer>) {
        if let Some(mut buf) = buf.take() {
            if let Some(words) = list.take_lent() {
                self.ctx.give_back(&mut buf, words);
            }
            self.ctx.destroy_buffer(buf);
        }
    }

    fn ensure_rt_and_depth(
        &mut self,
        rt_key: RtKey,
        zb_key: ZbKey,
        fb_psm: Psm,
    ) -> Result<vk::Framebuffer, String> {
        let scale = self.active_scale;
        let width_1x = target_width_1x(rt_key.fbw_blocks);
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
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::COLOR,
            )?;
            let ds_blit = self.ctx.alloc_descriptor_set(self.cp_vram_blit.set_layout)?;
            self.ctx.write_desc_ssbo(ds_blit, 0, &self.vram_buf);
            self.ctx.write_desc_storage_image(ds_blit, 1, &img);
            self.ctx.write_desc_ssbo(ds_blit, 2, &self.depth_stage);
            self.ctx.write_desc_sampler(ds_blit, 3, &img, self.tex_cache.samplers[3]);
            let ds_gfx0 = self.ctx.alloc_descriptor_set(self.gfx.set_layout)?;
            self.ctx.write_desc_ssbo(ds_gfx0, 0, &self.vram_buf);
            self.ctx.write_desc_ssbo(ds_gfx0, 1, &self.slots[0].uploads[CLUT]);
            self.ctx.write_desc_ssbo(ds_gfx0, 2, &self.slots[0].uploads[META]);
            self.ctx.write_desc_sampler(ds_gfx0, 3, &img, self.tex_cache.samplers[7]);
            self.ctx.write_desc_ssbo(ds_gfx0, 4, &self.slots[0].uploads[VTX]);
            let ds_gfx1 = self.ctx.alloc_descriptor_set(self.gfx.set_layout)?;
            self.ctx.write_desc_ssbo(ds_gfx1, 0, &self.vram_buf);
            self.ctx.write_desc_ssbo(ds_gfx1, 1, &self.slots[1].uploads[CLUT]);
            self.ctx.write_desc_ssbo(ds_gfx1, 2, &self.slots[1].uploads[META]);
            self.ctx.write_desc_sampler(ds_gfx1, 3, &img, self.tex_cache.samplers[7]);
            self.ctx.write_desc_ssbo(ds_gfx1, 4, &self.slots[1].uploads[VTX]);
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
                    needs_gfx_barrier: false,
                },
            );
        }
        if !self.depth_rts.contains_key(&zb_key) {
            let img = self.ctx.create_image_2d(
                w_px,
                h_px,
                vk::Format::D32_SFLOAT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::DEPTH,
            )?;
            let ds_blit = self.ctx.alloc_descriptor_set(self.cp_vram_blit.set_layout)?;
            self.ctx.write_desc_ssbo(ds_blit, 0, &self.vram_buf);
            self.ctx.write_desc_storage_image(ds_blit, 1, &self.dummy_rt);
            self.ctx.write_desc_ssbo(ds_blit, 2, &self.depth_stage);
            self.ctx.write_desc_sampler(ds_blit, 3, &img, self.tex_cache.samplers[3]);
            self.depth_rts
                .insert(zb_key, DepthRt { image: img, ds_blit, needs_gfx_barrier: false });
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

    fn prepare_and_record_draws(
        &mut self,
        slot: usize,
        batch: &mut FrameBatch,
    ) -> Result<bool, String> {
        let s = slot & 1;
        if batch.frame_cmds.is_empty() {
            return Ok(false);
        }
        self.take_uploads(s, batch)?;

        let scale = self.active_scale;
        let mut max_depth_pixels = 0usize;
        for &cmd in &batch.frame_cmds {
            if let FrameCmd::SyncVramToDepth { width_1x, height_1x, .. } = cmd {
                let px = (width_1x * scale) as usize * (height_1x * scale) as usize;
                max_depth_pixels = max_depth_pixels.max(px);
            }
        }
        if max_depth_pixels > 0 {
            self.ensure_depth_stage(max_depth_pixels)?;
        }

        let prev_pipes = self.gfx.compiled_count();
        self.run_fbs_scratch.clear();
        self.run_pipes_scratch.clear();
        for &run in &batch.runs {
            let fb = self.ensure_rt_and_depth(run.rt_key, run.zb_key, run.fb_psm)?;
            let pipe = self.ctx.get_or_create_gfx_pipeline(&mut self.gfx, run.key)?;
            let pipe2 = match run.pass2_key {
                Some(k2) => Some(self.ctx.get_or_create_gfx_pipeline(&mut self.gfx, k2)?),
                None => None,
            };
            self.run_fbs_scratch.push(fb);
            self.run_pipes_scratch.push((pipe, pipe2));
        }
        let cur_pipes = self.gfx.compiled_count();
        if cur_pipes != prev_pipes {
            self.compiled_gfx_count.store(cur_pipes, Ordering::Relaxed);
        }

        self.ctx.select_slot(s);
        self.ctx.begin_cmd()?;
        if self.slots[1 - s].in_flight {
            self.ctx.cmd_full_barrier();
        }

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

        let live_mask = (1u8 << s) | if self.slots[1 - s].in_flight { 1u8 << (1 - s) } else { 0 };
        let cur_cmd_stamp = self.tex_cache.use_stamp.wrapping_add(1);

        let mut ci = 0usize;
        while ci < batch.frame_cmds.len() {
            match batch.frame_cmds[ci] {
                FrameCmd::InvalidateRt { rt_key, clear_has_gpu_draws } => {
                    if let Some(rt) = self.color_rts.get_mut(&rt_key) {
                        rt.dirty_in_vram = false;
                        if clear_has_gpu_draws {
                            rt.has_gpu_draws = false;
                        }
                    }
                    ci += 1;
                }
                FrameCmd::VramCopy { .. } => {
                    self.copy_batch_scratch.clear();
                    let mut dirty_pages = [0u64; 8];
                    while ci < batch.frame_cmds.len() {
                        if let FrameCmd::VramCopy { src_off, dst_off, size } = batch.frame_cmds[ci]
                        {
                            self.copy_batch_scratch.push(vk::BufferCopy {
                                src_offset: src_off,
                                dst_offset: dst_off,
                                size,
                            });
                            if size > 0 {
                                let p0 = (dst_off / 8192) as usize;
                                let p1 = ((dst_off + size).div_ceil(8192) as usize).min(512);
                                for p in p0..p1 {
                                    dirty_pages[p >> 6] |= 1u64 << (p & 63);
                                }
                            }
                            ci += 1;
                        } else {
                            break;
                        }
                    }
                    self.tex_cache.invalidate_pages(&dirty_pages, live_mask);
                    self.ctx.cmd_copy_buffer_regions(
                        &self.slots[s].uploads[VRAM],
                        &self.vram_buf,
                        &self.copy_batch_scratch,
                    );
                    self.ctx.cmd_transfer_to_shader_barrier();
                }
                FrameCmd::UploadVramToRt { rt_key, psm, height_1x } => {
                    self.record_color_blit(0, rt_key, psm, height_1x);
                    ci += 1;
                }
                FrameCmd::SyncRtToVram { rt_key, height_1x, psm } => {
                    let span = VulkanGsBackend::rt_page_span(rt_key.fbw_blocks, psm, height_1x);
                    let written = page_range_mask(rt_key.fbp_pages, span);
                    self.tex_cache.invalidate_pages(&written, live_mask);
                    self.record_color_blit(1, rt_key, psm, height_1x);
                    if let Some(rt) = self.color_rts.get_mut(&rt_key) {
                        rt.dirty_in_vram = false;
                    }
                    ci += 1;
                }
                FrameCmd::SyncDepthToVram { zb_key, height_1x, psm } => {
                    let span = page_span(zb_key.fbw_blocks, psm, height_1x);
                    let written = page_range_mask(zb_key.zbp_pages, span);
                    self.tex_cache.invalidate_pages(&written, live_mask);
                    self.record_depth_to_vram(zb_key, psm, height_1x);
                    ci += 1;
                }
                FrameCmd::SyncVramToDepth { zb_key, zpsm, width_1x, height_1x } => {
                    if let Some(zb) = self.depth_rts.get_mut(&zb_key) {
                        let w_px = width_1x * scale;
                        let h_px = height_1x.min(RT_HEIGHT_1X) * scale;
                        let push = pack_u32s::<32>(&[
                            2,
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
                            &self.depth_stage,
                            &mut zb.image,
                            w_px,
                            h_px,
                        );
                        self.ctx.cmd_transfer_to_shader_barrier();
                    }
                    ci += 1;
                }
                FrameCmd::DrawRuns { run_start, run_end } => {
                    let mut idx = run_start;
                    while idx < run_end {
                        let rt_key = batch.runs[idx].rt_key;
                        let zb_key = batch.runs[idx].zb_key;
                        let sampled_rt = batch.runs[idx].sampled_rt;
                        let fb = self.run_fbs_scratch[idx];
                        let group_start = idx;

                        let mut batch_max_y = 0u32;
                        let mut group_writes_depth = false;
                        let mut group_end = idx;
                        while group_end < run_end
                            && batch.runs[group_end].rt_key == rt_key
                            && batch.runs[group_end].zb_key == zb_key
                            && batch.runs[group_end].sampled_rt == sampled_rt
                        {
                            let run = &batch.runs[group_end];
                            let sy1 = (run.scissor_1x[3] + 1).clamp(1, RT_HEIGHT_1X as i32) as u32;
                            batch_max_y = batch_max_y.max(sy1);
                            if run.key.depth_write || run.pass2_key.is_some_and(|k| k.depth_write) {
                                group_writes_depth = true;
                            }
                            group_end += 1;
                        }

                        // Compute tight render_area from the union of draw scissors in this
                        // group so tile load/store only touches rendered pixels.
                        let (w_1x, h_1x) = {
                            let rt = &self.color_rts[&rt_key];
                            (rt.width_1x, rt.height_1x)
                        };
                        let w_px = w_1x * scale;
                        let h_px = h_1x * scale;
                        let mut ra_x0 = w_px;
                        let mut ra_y0 = h_px;
                        let mut ra_x1 = 0u32;
                        let mut ra_y1 = 0u32;
                        for run in &batch.runs[group_start..group_end] {
                            let sx0 = (run.scissor_1x[0].max(0) as u32 * scale).min(w_px);
                            let sy0 = (run.scissor_1x[1].max(0) as u32 * scale).min(h_px);
                            let sx1 = ((run.scissor_1x[2] + 1).max(0) as u32 * scale).min(w_px);
                            let sy1 = ((run.scissor_1x[3] + 1).max(0) as u32 * scale).min(h_px);
                            if sx1 > sx0 && sy1 > sy0 {
                                ra_x0 = ra_x0.min(sx0);
                                ra_y0 = ra_y0.min(sy0);
                                ra_x1 = ra_x1.max(sx1);
                                ra_y1 = ra_y1.max(sy1);
                            }
                        }
                        if ra_x1 <= ra_x0 || ra_y1 <= ra_y0 {
                            idx = group_end;
                            continue;
                        }
                        let render_area = vk::Rect2D {
                            offset: vk::Offset2D { x: ra_x0 as i32, y: ra_y0 as i32 },
                            extent: vk::Extent2D { width: ra_x1 - ra_x0, height: ra_y1 - ra_y0 },
                        };

                        // Resolve and decode any missed hardware-cached textures for this
                        // render-pass group before opening the render pass.
                        self.run_tex_ds_scratch.clear();
                        self.decoded_tex_scratch.clear();
                        for run in &batch.runs[group_start..group_end] {
                            let ds = match run.tex_cache {
                                Some(tref) => Some(self.resolve_cached_tex(
                                    s,
                                    tref,
                                    cur_cmd_stamp,
                                    live_mask,
                                )?),
                                None => None,
                            };
                            self.run_tex_ds_scratch.push(ds);
                        }
                        if !self.decoded_tex_scratch.is_empty() {
                            self.ctx
                                .cmd_transition_textures_to_shader_read(&self.decoded_tex_scratch);
                        }

                        let mut barriers = RenderPassBarrierBatch::new();
                        let ds_gfx = if let Some(src_rk) = sampled_rt
                            && src_rk != rt_key
                            && let Some(src_rt) = self.color_rts.get_mut(&src_rk)
                        {
                            if barriers.transition(
                                &mut src_rt.image,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            ) {
                                src_rt.needs_gfx_barrier = false;
                            }
                            src_rt.ds_gfx[s]
                        } else {
                            self.slots[s].ds_gfx
                        };

                        {
                            let rt = self.color_rts.get_mut(&rt_key).unwrap();
                            barriers
                                .transition_or_color_barrier(&mut rt.image, rt.needs_gfx_barrier);
                            rt.needs_gfx_barrier = true;
                            rt.dirty_in_vram = true;
                            rt.has_gpu_draws = true;
                            rt.psm = batch.runs[idx].fb_psm;
                            rt.used_height_1x =
                                rt.used_height_1x.max(batch_max_y).min(rt.height_1x);
                        }
                        {
                            let zb = self.depth_rts.get_mut(&zb_key).unwrap();
                            barriers
                                .transition_or_depth_barrier(&mut zb.image, zb.needs_gfx_barrier);
                            zb.needs_gfx_barrier = group_writes_depth;
                        }
                        self.ctx.cmd_flush_render_pass_barriers(&barriers);

                        let initial_tex_ds = self
                            .run_tex_ds_scratch
                            .iter()
                            .copied()
                            .flatten()
                            .next()
                            .unwrap_or(self.tex_cache.dummy_tex_ds);

                        let mut push_vert = [0u8; 16];
                        push_vert[0..4].copy_from_slice(&(2.0f32 / w_1x as f32).to_le_bytes());
                        push_vert[4..8].copy_from_slice(&(2.0f32 / h_1x as f32).to_le_bytes());
                        push_vert[8..12].copy_from_slice(&scale.to_le_bytes());
                        self.ctx.cmd_begin_render_pass(
                            &self.gfx,
                            fb,
                            w_px,
                            h_px,
                            render_area,
                            ds_gfx,
                            initial_tex_ds,
                            &self.slots[s].uploads[IDX],
                            &push_vert,
                        );
                        let mut rp_state = RenderPassState {
                            tex_ds: initial_tex_ds,
                            ..RenderPassState::default()
                        };

                        while idx < group_end {
                            let run = batch.runs[idx];
                            let tex_ds = self.run_tex_ds_scratch[idx - group_start];
                            let sx0 = (run.scissor_1x[0].max(0) as u32 * scale).min(w_px);
                            let sy0 = (run.scissor_1x[1].max(0) as u32 * scale).min(h_px);
                            let sx1 = ((run.scissor_1x[2] + 1).max(0) as u32 * scale).min(w_px);
                            let sy1 = ((run.scissor_1x[3] + 1).max(0) as u32 * scale).min(h_px);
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
                                    tex_ds,
                                    scissor,
                                    run.blend_fix,
                                    0,
                                    run.first_index,
                                    run.index_count,
                                );
                                if let (Some(pipe2), Some(key2)) = (pipe2, run.pass2_key) {
                                    self.ctx.cmd_draw_run_cached(
                                        &self.gfx,
                                        &mut rp_state,
                                        pipe2,
                                        key2,
                                        tex_ds,
                                        scissor,
                                        run.blend_fix,
                                        u32::from(run.pass2_inverts_ate),
                                        run.first_index,
                                        run.index_count,
                                    );
                                }
                            }
                            idx += 1;
                        }
                        self.ctx.cmd_end_render_pass();
                    }
                    self.ctx.cmd_gfx_to_read_barrier();
                    for rt in self.color_rts.values_mut() {
                        rt.needs_gfx_barrier = false;
                    }
                    for zb in self.depth_rts.values_mut() {
                        zb.needs_gfx_barrier = false;
                    }
                    ci += 1;
                }
            }
        }
        Ok(true)
    }

    /// Looks up `tref` in the hardware texture cache, decoding it via
    /// `tex_decode.comp` into a fresh `VkImage` on a miss, and returns its
    /// `set = 1` combined-image-sampler descriptor set.
    fn resolve_cached_tex(
        &mut self,
        slot: usize,
        tref: TexCacheRef,
        cur_cmd_stamp: u64,
        live_mask: u8,
    ) -> Result<vk::DescriptorSet, String> {
        let sampler_idx = usize::from(tref.sampler_idx & 7);
        self.tex_cache.use_stamp = self.tex_cache.use_stamp.wrapping_add(1);
        let stamp = self.tex_cache.use_stamp;

        if let Some(entry) = self.tex_cache.entries.get_mut(&tref.key) {
            entry.last_used = stamp;
            if entry.tex.ds_sample[sampler_idx] == vk::DescriptorSet::null() {
                let ds = self.ctx.alloc_descriptor_set(self.gfx.tex_set_layout)?;
                self.ctx.write_desc_sampler(
                    ds,
                    0,
                    &entry.tex.image,
                    self.tex_cache.samplers[sampler_idx],
                );
                entry.tex.ds_sample[sampler_idx] = ds;
            }
            return Ok(entry.tex.ds_sample[sampler_idx]);
        }

        self.tex_cache.evict_if_full(cur_cmd_stamp, live_mask);
        let key = tref.key;
        let tw = u32::from(key.tw).max(1);
        let th = u32::from(key.th).max(1);
        let dims = (tw as u16, th as u16);

        let mut pooled = if let Some(list) = self.tex_cache.pool.get_mut(&dims)
            && let Some(tex) = list.pop()
        {
            self.tex_cache.pooled_count -= 1;
            tex
        } else {
            let image = self.ctx.create_image_2d(
                tw,
                th,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )?;
            PooledTex { image, ds_sample: [vk::DescriptorSet::null(); 8] }
        };

        self.ctx.cmd_transition_tex_for_decode(&mut pooled.image);

        let ds_decode = match self.tex_cache.decode_ds_pool.pop() {
            Some(ds) => ds,
            None => self.ctx.alloc_descriptor_set(self.cp_tex_decode.set_layout)?,
        };
        self.ctx.write_desc_ssbo(ds_decode, 0, &self.vram_buf);
        self.ctx.write_desc_ssbo(ds_decode, 1, &self.slots[slot].uploads[CLUT]);
        self.ctx.write_desc_storage_image(ds_decode, 2, &pooled.image);
        let clut_info = u32::from(key.csa_off & 0x1FF) | (u32::from(key.is_16bit_clut) << 9);
        let push = pack_u32s::<32>(&[
            u32::from(key.tbp0),
            u32::from(key.tbw),
            u32::from(key.tpsm),
            tw,
            th,
            key.texa_bits,
            clut_info,
            tref.clut_slot,
        ]);
        self.ctx.cmd_dispatch_compute(
            &self.cp_tex_decode,
            ds_decode,
            &push,
            tw.div_ceil(16),
            th.div_ceil(16),
        );
        self.tex_cache.retired_decode_ds.push((1u8 << (slot & 1), ds_decode));
        self.decoded_tex_scratch.push(pooled.image.handle);
        pooled.image.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

        if pooled.ds_sample[sampler_idx] == vk::DescriptorSet::null() {
            let ds = self.ctx.alloc_descriptor_set(self.gfx.tex_set_layout)?;
            self.ctx.write_desc_sampler(ds, 0, &pooled.image, self.tex_cache.samplers[sampler_idx]);
            pooled.ds_sample[sampler_idx] = ds;
        }
        let ds_sample_set = pooled.ds_sample[sampler_idx];

        let psm = Psm::from_u8(key.tpsm);
        let page_mask = ps2_gs::vram::rect_page_mask(
            u32::from(key.tbp0),
            u32::from(key.tbw),
            psm,
            0,
            0,
            tw,
            th,
        );
        self.tex_cache
            .entries
            .insert(key, CachedTex { dims, tex: pooled, page_mask, last_used: stamp });
        Ok(ds_sample_set)
    }

    /// Records a copy between a color target and VRAM: `mode` 0 fills the target
    /// (`GENERAL` storage image), `mode` 1 writes it to VRAM (`SHADER_READ_ONLY_OPTIMAL`
    /// sampled image, preserving framebuffer compression).
    fn record_color_blit(&mut self, mode: u32, rt_key: RtKey, psm: Psm, height_1x: u32) {
        let Some(rt) = self.color_rts.get_mut(&rt_key) else {
            return;
        };
        let width_1x = rt.width_1x;
        let height_1x = height_1x.clamp(1, rt.height_1x);
        let ds_blit = rt.ds_blit;
        let layout = if mode == 0 {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        self.ctx.cmd_transition_image(&mut rt.image, layout);
        rt.needs_gfx_barrier = false;
        let push = pack_u32s::<32>(&[
            mode,
            rt_key.fbp_pages * 32,
            rt_key.fbw_blocks.max(1),
            psm as u32,
            width_1x,
            height_1x,
            self.active_scale,
            0,
        ]);
        let per_px = if mode == 0 { self.active_scale } else { 1 };
        self.ctx.cmd_dispatch_compute(
            &self.cp_vram_blit,
            ds_blit,
            &push,
            (width_1x * per_px).div_ceil(16),
            (height_1x * per_px).div_ceil(16),
        );
        self.ctx.cmd_compute_barrier();
    }

    /// Records a direct compute write of a depth target to 1x swizzled VRAM by
    /// sampling `zb.image` in `SHADER_READ_ONLY_OPTIMAL` without a staging copy.
    fn record_depth_to_vram(&mut self, zb_key: ZbKey, psm: Psm, height_1x: u32) {
        let scale = self.active_scale;
        let width_1x = target_width_1x(zb_key.fbw_blocks);
        let height_1x = height_1x.clamp(1, RT_HEIGHT_1X);
        let ds_blit = {
            let Some(zb) = self.depth_rts.get_mut(&zb_key) else {
                return;
            };
            self.ctx.cmd_transition_image(&mut zb.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            zb.needs_gfx_barrier = false;
            zb.ds_blit
        };
        let push = pack_u32s::<32>(&[
            3,
            zb_key.zbp_pages * 32,
            zb_key.fbw_blocks.max(1),
            psm as u32,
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
        self.ctx.cmd_compute_barrier();
    }

    /// Returns VRAM with `targets` written to it, and leaves the GPU's own VRAM
    /// and the targets as they were.
    fn snapshot_vram(
        &mut self,
        batch: &mut FrameBatch,
        targets: &[SyncTarget],
    ) -> Result<Vec<u8>, String> {
        self.flush_draws_sync(batch)?;
        let scale = self.active_scale as usize;
        let depth_pixels = targets.iter().filter_map(|t| match *t {
            SyncTarget::Depth { key, height_1x, .. } => {
                Some(target_width_1x(key.fbw_blocks) as usize * height_1x as usize * scale * scale)
            }
            SyncTarget::Color { .. } => None,
        });
        self.ensure_depth_stage(depth_pixels.max().unwrap_or(0))?;

        self.ctx.select_slot(self.cur_slot);
        self.ctx.begin_cmd()?;
        self.ctx.cmd_full_barrier();
        self.ctx.cmd_copy_buffer(&self.vram_buf, &self.vram_keep, VRAM_LEN as u64);
        self.ctx.cmd_full_barrier();
        for &target in targets {
            match target {
                SyncTarget::Color { key, height_1x, psm } => {
                    self.record_color_blit(1, key, psm, height_1x);
                }
                SyncTarget::Depth { key, height_1x, psm } => {
                    self.record_depth_to_vram(key, psm, height_1x);
                }
            }
        }
        self.ctx.cmd_full_barrier();
        self.ctx.cmd_copy_buffer(&self.vram_buf, &self.vram_readback, VRAM_LEN as u64);
        self.ctx.cmd_full_barrier();
        self.ctx.cmd_copy_buffer(&self.vram_keep, &self.vram_buf, VRAM_LEN as u64);
        self.ctx.cmd_full_barrier();
        self.ctx.submit_and_wait()?;
        let bytes = self.vram_readback.as_slice().ok_or("VRAM readback is not mapped")?;
        Ok(bytes[..VRAM_LEN].to_vec())
    }

    fn flush_draws_sync(&mut self, batch: &mut FrameBatch) -> Result<(), String> {
        self.wait_all_in_flight();
        let slot = self.cur_slot;
        if self.prepare_and_record_draws(slot, batch)? {
            self.ctx.submit_and_wait()?;
            self.tex_cache.reclaim_slot(&self.ctx, slot);
        }
        Ok(())
    }

    /// Returns the pages of VRAM in the mask as they are after the draws in `batch`.
    fn read_pages(&mut self, batch: &mut FrameBatch, pages: &[u64; 8]) -> Result<Vec<u8>, String> {
        self.wait_all_in_flight();
        let slot = self.cur_slot;
        if !self.prepare_and_record_draws(slot, batch)? {
            self.ctx.select_slot(slot);
            self.ctx.begin_cmd()?;
        }
        let page_bytes = (VRAM_LEN / 512) as u64;
        let mut regions: Vec<vk::BufferCopy> = Vec::new();
        for page in (0..512u64).filter(|p| pages[(p >> 6) as usize] >> (p & 63) & 1 != 0) {
            regions.push(vk::BufferCopy {
                src_offset: page * page_bytes,
                dst_offset: regions.len() as u64 * page_bytes,
                size: page_bytes,
            });
        }
        self.ctx.cmd_full_barrier();
        self.ctx.cmd_copy_buffer_regions(&self.vram_buf, &self.vram_readback, &regions);
        self.ctx.cmd_full_barrier();
        self.ctx.submit_and_wait()?;
        self.tex_cache.reclaim_slot(&self.ctx, slot);
        let bytes = self.vram_readback.as_slice().ok_or("VRAM readback is not mapped")?;
        Ok(bytes[..regions.len() * page_bytes as usize].to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_display_passes(
        &mut self,
        s: usize,
        batch: &mut FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        out_w: u32,
        out_h: u32,
        direct_external: Option<(vk::Buffer, u64, bool, bool)>,
    ) -> Result<vk::Buffer, String> {
        let scale = self.active_scale;
        let cmd_open = self.prepare_and_record_draws(s, batch)?;

        let rt_key = RtKey {
            fbp_pages: u32::from(circuit.fbp_pages),
            fbw_blocks: u32::from(circuit.fbw_blocks).max(1),
        };
        let use_rt = self.color_rts.get(&rt_key).is_some_and(|rt| rt.has_gpu_draws);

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
        if let Some((ext_handle, ext_size, _, _)) = deint_direct_ext {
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
        if let Some((ext_handle, ext_size, true, true)) = deint_direct_ext {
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
        if let Some((ext_handle, ext_size, _, true)) = deint_direct_ext {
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
            if let Some((ext_handle, ext_size, _, _)) = fxaa_direct_ext {
                self.ctx.write_desc_ssbo_raw(ds_fxaa, 1, ext_handle, ext_size);
            } else {
                self.ctx.write_desc_ssbo(ds_fxaa, 1, &self.out_buf_b);
            }
            #[cfg(unix)]
            if let Some((ext_handle, ext_size, true, true)) = fxaa_direct_ext {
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
            if let Some((ext_handle, ext_size, _, true)) = fxaa_direct_ext {
                self.ctx.cmd_release_to_external_compute(ext_handle, ext_size);
                return Ok(ext_handle);
            }
            self.ctx.cmd_compute_barrier();
            if let Some((ext_handle, _, _, _)) = fxaa_direct_ext {
                return Ok(ext_handle);
            }
            Ok(self.out_buf_b.handle)
        } else if let Some((ext_handle, _, _, _)) = deint_direct_ext {
            Ok(ext_handle)
        } else {
            Ok(self.out_buf_a.handle)
        }
    }

    #[cfg(unix)]
    fn render_display_shared(
        &mut self,
        batch: &mut FrameBatch,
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
            let s = self.cur_slot;
            self.wait_slot_if_in_flight(s)?;
            if self.prepare_and_record_draws(s, batch)? {
                self.ctx.submit_async()?;
                self.slots[s].in_flight = true;
                self.cur_slot = 1 - s;
            }
            return Ok(None);
        };

        let s = self.cur_slot;
        self.wait_slot_if_in_flight(s)?;
        let _ = self.record_display_passes(
            s,
            batch,
            circuit,
            interlaced_frame,
            odd_field,
            out_w,
            out_h,
            Some((ring_handle, ring_size, needs_acquire, true)),
        )?;
        self.ctx.submit_async_semaphores(wait_sem, Some(signal_sem))?;

        self.slots[s].in_flight = true;
        self.cur_slot = 1 - s;

        Ok(Some(SharedPresent {
            new_buffers,
            frame: SharedFrame { id: ring_id, size: (out_w, out_h), offset: 0, stride: out_w * 4 },
        }))
    }

    #[cfg(unix)]
    fn render_display_dmabuf(
        &mut self,
        batch: &mut FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
    ) -> Result<Option<DmabufFrame>, String> {
        let scale = self.active_scale;
        let out_w = (u32::from(circuit.width).max(64) * scale).min(8192);
        let out_h = (u32::from(circuit.height).max(64) * scale).min(8192);
        let pixels = (out_w as usize) * (out_h as usize);
        let row_bytes = out_w * 4;
        let stride = row_bytes.next_multiple_of(256);
        let byte_len = u64::from(stride) * u64::from(out_h);
        self.ensure_out_buffers(pixels)?;

        if self.dmabuf_ring.needs_realloc(byte_len) {
            self.wait_all_in_flight();
        }
        self.dmabuf_ring.ensure_capacity(&self.ctx, byte_len)?;

        let Some((ring_id, ring_handle, ring_size, ring_fd)) = self.dmabuf_ring.acquire_free_slot()
        else {
            let s = self.cur_slot;
            self.wait_slot_if_in_flight(s)?;
            if self.prepare_and_record_draws(s, batch)? {
                self.ctx.submit_async()?;
                self.slots[s].in_flight = true;
                self.cur_slot = 1 - s;
            }
            return Ok(None);
        };

        let s = self.cur_slot;
        self.wait_slot_if_in_flight(s)?;
        if stride == row_bytes {
            let _ = self.record_display_passes(
                s,
                batch,
                circuit,
                interlaced_frame,
                odd_field,
                out_w,
                out_h,
                Some((ring_handle, ring_size, false, false)),
            )?;
        } else {
            let final_buf = self.record_display_passes(
                s,
                batch,
                circuit,
                interlaced_frame,
                odd_field,
                out_w,
                out_h,
                None,
            )?;
            let mut regions = Vec::with_capacity(out_h as usize);
            for y in 0..u64::from(out_h) {
                regions.push(vk::BufferCopy {
                    src_offset: y * u64::from(row_bytes),
                    dst_offset: y * u64::from(stride),
                    size: u64::from(row_bytes),
                });
            }
            self.ctx.cmd_copy_buffer_regions_raw(final_buf, ring_handle, &regions);
            self.ctx.cmd_full_barrier();
        }
        self.ctx.submit_and_wait()?;
        self.tex_cache.reclaim_slot(&self.ctx, s);
        self.cur_slot = 1 - s;

        Ok(Some(DmabufFrame { id: ring_id, fd: ring_fd, size: (out_w, out_h), offset: 0, stride }))
    }

    #[cfg(target_os = "android")]
    fn render_display_android_ahb(
        &mut self,
        batch: &mut FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
    ) -> Result<Option<AhbFrame>, String> {
        let scale = self.active_scale;
        let out_w = (u32::from(circuit.width).max(64) * scale).min(8192);
        let out_h = (u32::from(circuit.height).max(64) * scale).min(8192);
        let pixels = (out_w as usize) * (out_h as usize);
        self.ensure_out_buffers(pixels)?;

        if !self.ahb_ring.has_dimensions(out_w, out_h) {
            self.wait_all_in_flight();
            self.ahb_ring.ensure_dimensions(&self.ctx, out_w, out_h)?;
        }

        let Some((ring_id, ahb_image, old_layout, ahb_ptr, ready_sem, wait_sem, release_fd)) =
            self.ahb_ring.acquire_free_slot()
        else {
            let s = self.cur_slot;
            self.wait_slot_if_in_flight(s)?;
            if self.prepare_and_record_draws(s, batch)? {
                self.ctx.submit_async()?;
                self.slots[s].in_flight = true;
                self.cur_slot = 1 - s;
            }
            return Ok(None);
        };

        let wait_opt = if let Some(fd) = release_fd {
            match self.ctx.import_sync_fd(wait_sem, fd) {
                Ok(()) => Some(wait_sem),
                Err(_) => None,
            }
        } else {
            None
        };

        let s = self.cur_slot;
        self.wait_slot_if_in_flight(s)?;
        let final_buf = self.record_display_passes(
            s,
            batch,
            circuit,
            interlaced_frame,
            odd_field,
            out_w,
            out_h,
            None,
        )?;
        self.ctx.cmd_transition_raw_color_image(
            ahb_image,
            old_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
        );
        self.ctx.cmd_copy_buffer_to_raw_color_image(final_buf, ahb_image, out_w, out_h);
        self.ctx.cmd_transition_raw_color_image(
            ahb_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::MEMORY_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        );
        self.ctx.submit_async_semaphores(wait_opt, Some(ready_sem))?;
        let ready_fd = self.ctx.export_sync_fd(ready_sem)?;
        self.slots[s].in_flight = true;
        self.cur_slot = 1 - s;

        Ok(Some(AhbFrame::new(ring_id, ahb_ptr, (out_w, out_h), ready_fd)))
    }

    fn render_display_readback(
        &mut self,
        batch: &mut FrameBatch,
        circuit: DisplayCircuit,
        interlaced_frame: bool,
        odd_field: bool,
        mut out_rgba: Vec<u8>,
        pipelined: bool,
    ) -> Option<(u32, u32, Vec<u8>)> {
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
            .record_display_passes(
                s,
                batch,
                circuit,
                interlaced_frame,
                odd_field,
                out_w,
                out_h,
                None,
            )
            .ok()?;

        self.ctx.cmd_copy_buffer_raw(final_buf, self.slots[s].out_readback.handle, byte_len as u64);
        self.ctx.submit_and_wait().ok()?;
        self.tex_cache.reclaim_slot(&self.ctx, s);
        let src = self.slots[s].out_readback.as_slice()?;
        out_rgba.resize(byte_len, 0);
        out_rgba.copy_from_slice(&src[..byte_len]);
        self.cur_slot = 1 - s;
        Some((out_w, out_h, out_rgba))
    }
}

impl Drop for GpuWorker {
    fn drop(&mut self) {
        self.wait_all_in_flight();
        self.ctx.wait_idle();
        #[cfg(unix)]
        {
            self.shared_ring.destroy_all(&self.ctx);
            self.dmabuf_ring.destroy_all(&self.ctx);
            #[cfg(target_os = "android")]
            self.ahb_ring.destroy_all(&self.ctx);
        }
        self.destroy_all_rts();
        self.tex_cache.destroy_all(&self.ctx);
        self.ctx.destroy_image_2d_in_place(&mut self.dummy_rt);
        self.ctx.destroy_buffer_in_place(&mut self.vram_buf);
        self.ctx.destroy_buffer_in_place(&mut self.vram_readback);
        for slot in &mut self.slots {
            for buf in &mut slot.uploads {
                self.ctx.destroy_buffer_in_place(buf);
            }
            self.ctx.destroy_buffer_in_place(&mut slot.out_readback);
        }
        self.ctx.destroy_buffer_in_place(&mut self.out_buf_a);
        self.ctx.destroy_buffer_in_place(&mut self.out_buf_b);
        self.ctx.destroy_buffer_in_place(&mut self.depth_stage);
        self.ctx.destroy_buffer_in_place(&mut self.vram_keep);
        for b in &mut self.field_hist {
            self.ctx.destroy_buffer_in_place(b);
        }
        self.ctx.destroy_compute_pipeline_in_place(&mut self.cp_vram_blit);
        self.ctx.destroy_compute_pipeline_in_place(&mut self.cp_tex_decode);
        self.ctx.destroy_compute_pipeline_in_place(&mut self.cp_deinterlace);
        self.ctx.destroy_compute_pipeline_in_place(&mut self.cp_fxaa);
        self.ctx.destroy_graphics_pipelines_in_place(&mut self.gfx);
    }
}

/// Pins the Android Vulkan GS worker thread onto the big/mid CPU cluster
/// (leaving the prime core for EE/VU emulation and avoiding little efficiency
/// cores), boosts thread priority (`nice -4`), logs one concise `logcat` line,
/// and returns the thread's Linux kernel TID for ADPF registration.
#[cfg(target_os = "android")]
#[allow(unsafe_code)]
fn configure_android_worker_thread(ahb_zero_copy: bool, dyn_level: DynamicStateLevel) -> i32 {
    use std::ffi::{CString, c_char, c_int};

    #[link(name = "log")]
    unsafe extern "C" {
        fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
    }

    // SAFETY: `SYS_gettid` is a read-only syscall returning the calling thread's Linux TID.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) as i32 };
    let skip_pin = std::env::var_os("PS2EMU_NO_ANDROID_PERF").is_some();

    let mut pinned = false;
    let mut big_cpus: Vec<usize> = Vec::new();
    let mut metric = String::from("unpinned");

    if !skip_pin {
        // SAFETY: `sysconf(_SC_NPROCESSORS_CONF)` queries a read-only kernel constant.
        let ncpus = usize::try_from(unsafe { libc::sysconf(libc::_SC_NPROCESSORS_CONF) })
            .ok()
            .filter(|&v| v > 0)
            .unwrap_or(1)
            .min(128);

        let read_u64 = |path: &str| -> Option<u64> {
            std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
        };

        let mut caps: Vec<(usize, u64)> = Vec::new();
        for cpu in 0..ncpus {
            if let Some(c) = read_u64(&format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity")) {
                caps.push((cpu, c));
            }
        }
        if let Some(&(_, max_cap)) = caps.iter().max_by_key(|&&(_, c)| c)
            && let Some(&(_, min_cap)) = caps.iter().min_by_key(|&&(_, c)| c)
            && min_cap < max_cap
        {
            let mid = caps.iter().filter(|&&(_, c)| c < max_cap).map(|&(_, c)| c).max();
            let target = mid.filter(|&c| c > min_cap).unwrap_or(max_cap);
            big_cpus =
                caps.into_iter().filter_map(|(cpu, c)| (c == target).then_some(cpu)).collect();
            metric = format!("cap={target}");
        } else if ncpus >= 8 {
            big_cpus = (4..(ncpus - 1)).collect();
            metric = format!("fallback_mid_of_{ncpus}");
        }

        if !big_cpus.is_empty() {
            // SAFETY: `cpu_set_t` is zero-initialized before setting valid CPU indices `< CPU_SETSIZE`.
            pinned = unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                for &cpu in &big_cpus {
                    if cpu < libc::CPU_SETSIZE {
                        libc::CPU_SET(cpu, &mut set);
                    }
                }
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set)
                    == 0
            };
        }
        // SAFETY: `setpriority(PRIO_PROCESS, 0, -4)` adjusts only the calling thread's nice value.
        unsafe {
            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, -4);
        }
    }

    let msg = format!(
        "[ps2-gs-vk] android worker: tid={tid} pinned={pinned} big_cpus={big_cpus:?} ({metric}) ahb_zero_copy={ahb_zero_copy} dyn={dyn_level:?}"
    );
    if let Ok(text) = CString::new(msg) {
        // SAFETY: Both C strings are valid NUL-terminated strings for Android `liblog`.
        unsafe {
            let _ = __android_log_write(4, c"ps2emu".as_ptr(), text.as_ptr());
        }
    }
    tid
}
