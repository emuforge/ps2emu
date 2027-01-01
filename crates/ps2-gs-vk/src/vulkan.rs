//! Isolated Vulkan 1.1 FFI wrapper for `ps2-gs-vk`.
//!
//! All `unsafe` Vulkan calls in the crate live in this module behind safe RAII
//! wrappers with explicit `// SAFETY:` justifications.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString};

use crate::FastMap;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk;

use crate::shaders::to_words;

/// Physical Vulkan device classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// Dedicated discrete GPU.
    Discrete,
    /// Integrated GPU sharing system memory.
    Integrated,
    /// Virtualized GPU.
    Virtual,
    /// Software CPU Vulkan driver (e.g. llvmpipe).
    Cpu,
    /// Other or unclassified Vulkan adapter.
    Other,
}

/// Summary of an available Vulkan 1.1+ physical device.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Device index in Vulkan enumeration order.
    pub index: usize,
    /// Human-readable adapter name.
    pub name: String,
    /// Adapter classification.
    pub kind: DeviceKind,
}

fn load_entry() -> Result<ash::Entry, String> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            #[cfg(target_os = "macos")]
            if let Some(contents) = exe.parent().and_then(std::path::Path::parent) {
                candidates.push(contents.join("Frameworks/libMoltenVK.dylib"));
            }
            #[cfg(target_os = "ios")]
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("Frameworks/MoltenVK.framework/MoltenVK"));
                candidates.push(dir.join("Frameworks/libMoltenVK.dylib"));
            }
        }
        #[cfg(target_os = "macos")]
        candidates.extend(
            [
                "libvulkan.1.dylib",
                "libvulkan.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib",
                "/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib",
                "/usr/local/lib/libvulkan.1.dylib",
                "/usr/local/lib/libMoltenVK.dylib",
            ]
            .map(PathBuf::from),
        );
        for path in &candidates {
            // SAFETY: Loading a platform Vulkan/MoltenVK loader dynamic library.
            if let Ok(entry) = unsafe { ash::Entry::load_from(path) } {
                return Ok(entry);
            }
        }
    }
    // SAFETY: Loading the system Vulkan loader library has no preconditions.
    unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader failed: {e}"))
}

/// Enumerates Vulkan 1.1+ devices with a graphics + compute queue family.
pub fn enumerate_devices() -> Result<Vec<DeviceInfo>, String> {
    let entry = load_entry()?;
    let instance = create_instance(&entry)?;
    // SAFETY: `instance` is valid and destroyed before returning.
    let phys = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;
    let mut out = Vec::new();
    for (index, pd) in phys.into_iter().enumerate() {
        // SAFETY: `pd` is a valid physical device from `instance`.
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_1 {
            continue;
        }
        // SAFETY: `pd` is valid.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let has_gfx_comp = families.iter().any(|q| {
            q.queue_count > 0
                && q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        });
        if !has_gfx_comp {
            continue;
        }
        // SAFETY: `device_name` is a NUL-terminated C string from Vulkan.
        let name =
            unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let kind = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
            vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::Integrated,
            vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceKind::Virtual,
            vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
            _ => DeviceKind::Other,
        };
        out.push(DeviceInfo { index, name, kind });
    }
    // SAFETY: No child Vulkan objects remain alive on `instance`.
    unsafe { instance.destroy_instance(None) };
    Ok(out)
}

fn create_instance(entry: &ash::Entry) -> Result<ash::Instance, String> {
    let app_name = CString::new("ps2emu").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(&app_name)
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_1);

    #[allow(unused_mut)]
    let mut exts: Vec<*const std::ffi::c_char> = Vec::new();
    #[allow(unused_mut)]
    let mut flags = vk::InstanceCreateFlags::empty();

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // SAFETY: Querying available instance extensions before instance creation.
        if let Ok(avail) = unsafe { entry.enumerate_instance_extension_properties(None) } {
            let port = ash::khr::portability_enumeration::NAME;
            if avail.iter().any(|p| {
                // SAFETY: `extension_name` is a NUL-terminated fixed-size C string from Vulkan.
                let ext = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                ext == port
            }) {
                exts.push(port.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
        }
    }

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&exts)
        .flags(flags);
    // SAFETY: `create_info`, `app_info`, and `exts` point to live C strings for this call.
    unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("vkCreateInstance failed: {e}"))
}

/// Memory placement for a Vulkan buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMem {
    DeviceLocal,
    HostUpload,
    HostReadback,
}

/// Owned Vulkan buffer with optional persistent host mapping.
pub struct Buffer {
    pub handle: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    #[cfg(unix)]
    pub allocation_size: u64,
    #[cfg(unix)]
    pub dedicated: bool,
    mapped: Option<NonNull<u8>>,
    /// Whether the host reads it as fast as its own memory.
    cached: bool,
    /// Whether [`VkContext::lend`] has given the mapping away.
    lent: bool,
}

/// Exported opaque-FD handles for a shared external-memory buffer and its
/// `ready` / `released` binary semaphores on Unix.
#[cfg(unix)]
pub struct ExportedHandles {
    pub memory_fd: std::os::fd::OwnedFd,
    pub ready_sem: vk::Semaphore,
    pub ready_fd: std::os::fd::OwnedFd,
    pub released_sem: vk::Semaphore,
    pub released_fd: std::os::fd::OwnedFd,
}

// SAFETY: `Buffer` owns its Vulkan handle, memory, and mapped pointer exclusively
// and is only accessed through `&mut self` or synchronized GPU commands.
unsafe impl Send for Buffer {}

impl Buffer {
    /// Whether the host reads it as fast as its own memory.
    #[must_use]
    pub const fn is_cached(&self) -> bool {
        self.cached
    }

    /// Returns a readable slice into a persistently mapped host buffer.
    #[must_use]
    pub fn as_slice(&self) -> Option<&[u8]> {
        let ptr = self.mapped.filter(|_| !self.lent)?;
        // SAFETY: `ptr` was mapped for `self.size` bytes and `&self` prevents aliasing writes.
        Some(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), self.size as usize) })
    }

    /// Copies a `u32` slice directly into a persistently mapped host buffer in
    /// one contiguous `memcpy` (little-endian host).
    pub fn copy_from_u32_slice(&mut self, src: &[u32]) {
        let byte_len = std::mem::size_of_val(src);
        if byte_len == 0 || byte_len as u64 > self.size {
            return;
        }
        let Some(ptr) = self.mapped.filter(|_| !self.lent) else {
            return;
        };
        // SAFETY: `ptr` is mapped for `self.size >= byte_len` bytes, `&mut self`
        // guarantees exclusive access, and `src` does not overlap the GPU buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), ptr.as_ptr(), byte_len);
        }
    }
}

/// Stack-allocated batch of up to three render-pass image layout transitions
/// (`src_rt`, `rt`, `zb`) plus optional same-layout color/depth attachment
/// memory-barrier flags, flushed in a single `vkCmdPipelineBarrier`.
pub struct RenderPassBarrierBatch {
    pub(crate) img_barriers: [vk::ImageMemoryBarrier<'static>; 3],
    pub(crate) img_count: usize,
    pub(crate) src_stage: vk::PipelineStageFlags,
    pub(crate) dst_stage: vk::PipelineStageFlags,
    pub(crate) mem_src: vk::AccessFlags,
    pub(crate) mem_dst: vk::AccessFlags,
}

impl RenderPassBarrierBatch {
    /// Creates an empty barrier batch.
    #[must_use]
    pub fn new() -> Self {
        Self {
            img_barriers: [vk::ImageMemoryBarrier::default(); 3],
            img_count: 0,
            src_stage: vk::PipelineStageFlags::empty(),
            dst_stage: vk::PipelineStageFlags::empty(),
            mem_src: vk::AccessFlags::empty(),
            mem_dst: vk::AccessFlags::empty(),
        }
    }

    /// Queues a layout transition on `img` if its current layout differs from
    /// `new_layout`, updating `img.layout` and returning `true` when queued.
    pub fn transition(&mut self, img: &mut Image2D, new_layout: vk::ImageLayout) -> bool {
        if img.layout == new_layout {
            return false;
        }
        let (ss, sa) = VkContext::layout_sync(img.layout, false);
        let (ds, da) = VkContext::layout_sync(new_layout, true);
        self.src_stage |= ss;
        self.dst_stage |= ds;
        self.img_barriers[self.img_count] = vk::ImageMemoryBarrier::default()
            .src_access_mask(sa)
            .dst_access_mask(da)
            .old_layout(img.layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.handle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: img.aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        self.img_count += 1;
        img.layout = new_layout;
        true
    }

    /// Transitions `img` to `COLOR_ATTACHMENT_OPTIMAL`, or records a same-layout
    /// color-attachment memory barrier if `needs_barrier` is set.
    pub fn transition_or_color_barrier(&mut self, img: &mut Image2D, needs_barrier: bool) {
        if !self.transition(img, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL) && needs_barrier {
            self.src_stage |= vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
            self.dst_stage |= vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
            self.mem_src |= vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
            self.mem_dst |=
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
        }
    }

    /// Transitions `img` to `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, or records a
    /// same-layout depth-attachment memory barrier if `needs_barrier` is set.
    pub fn transition_or_depth_barrier(&mut self, img: &mut Image2D, needs_barrier: bool) {
        if !self.transition(img, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL) && needs_barrier
        {
            self.src_stage |= vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
            self.dst_stage |= vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
            self.mem_src |= vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
            self.mem_dst |= vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
    }
}

/// Owned 2D Vulkan image (`R8G8B8A8_UNORM` or `D32_SFLOAT`) with layout tracking.
pub struct Image2D {
    pub handle: vk::Image,
    pub view: vk::ImageView,
    pub memory: vk::DeviceMemory,
    pub aspect: vk::ImageAspectFlags,
    pub layout: vk::ImageLayout,
}

/// Level of extended Vulkan dynamic graphics state supported by the active device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DynamicStateLevel {
    /// Vulkan 1.1 baseline: viewport, scissor, and blend constants are dynamic.
    Baseline,
    /// `VK_EXT_extended_dynamic_state`: depth write enable and compare op are also dynamic.
    DepthDynamic,
    /// `VK_EXT_extended_dynamic_state` + `VK_EXT_extended_dynamic_state3`: depth state and
    /// color blend enable/equation/write-mask are all dynamic (1 universal pipeline total).
    FullDynamic,
}

/// Number of specialized fragment shader variants prewarmed on `FullDynamic`.
pub const FULL_DYNAMIC_VARIANTS: usize = 11;

/// Hardware graphics pipeline permutation key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// Vulkan color blend configuration index (`0` = opaque, `1` = alpha blend,
    /// `2` = additive, `3` = subtractive, `4` = fix-alpha blend, `5` = fix-additive).
    pub blend_kind: u8,
    /// Depth compare op (`0` = NEVER, `1` = ALWAYS, `2` = GEQUAL, `3` = GREATER).
    pub ztst: u8,
    /// Depth buffer write enable (`!zbuf_masked && zte && afail != 1`).
    pub depth_write: bool,
    /// 4-bit RGBA color write mask (`R=1, G=2, B=4, A=8`).
    pub color_mask: u8,
    /// Fragment shader specialization variant (`0` = generic, `1..=8` = specialized).
    pub shader_variant: u8,
}

impl PipelineKey {
    /// Default universal pipeline key used as the base when `DynamicStateLevel::FullDynamic` is active.
    pub const UNIVERSAL: Self =
        Self { blend_kind: 0, ztst: 1, depth_write: false, color_mask: 0xF, shader_variant: 0 };
}

/// Compute pipeline + descriptor set layout + pipeline layout.
pub struct ComputePipeline {
    pub set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

/// Family of `N` specialized compute pipelines sharing one descriptor set and pipeline layout.
pub struct ComputePipelineVariants<const N: usize> {
    pub set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub pipelines: [vk::Pipeline; N],
}

/// Tracks dynamic graphics state already bound inside an active render pass so
/// consecutive draw runs skip redundant Vulkan bind/state commands.
#[derive(Clone, Copy, Default)]
pub struct RenderPassState {
    pub pipe: vk::Pipeline,
    pub tex_ds: vk::DescriptorSet,
    pub scissor: Option<vk::Rect2D>,
    pub blend_fix_bits: Option<u32>,
    pub invert_ate: u32,
    pub ztst: Option<u8>,
    pub depth_write: Option<bool>,
    pub blend_enable: Option<bool>,
    pub blend_eq_kind: Option<u8>,
    pub color_mask: Option<u8>,
}

/// Graphics pipeline cache sharing one render pass (`LOAD` color + `LOAD` depth),
/// descriptor set 0 (`vram`, `clut`, `meta`, `rt_tex`, `verts`), and descriptor
/// set 1 (`cached_tex` combined image sampler).
pub struct GraphicsPipelines {
    pub render_pass: vk::RenderPass,
    pub set_layout: vk::DescriptorSetLayout,
    pub tex_set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    vert_mod: vk::ShaderModule,
    frag_mod: vk::ShaderModule,
    cache: FastMap<PipelineKey, vk::Pipeline>,
}

impl GraphicsPipelines {
    /// Number of compiled graphics pipelines currently cached on this device.
    #[must_use]
    pub fn compiled_count(&self) -> usize {
        self.cache.len()
    }
}

/// Core Vulkan 1.1 headless device context with 2 command/fence slots for
/// 1-frame pipelined async submission, disk-persisted `VkPipelineCache`, and
/// optional `VK_EXT_extended_dynamic_state` / `VK_EXT_extended_dynamic_state3`.
pub struct VkContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    #[cfg(unix)]
    pub queue_family: u32,
    pub cmd_pool: vk::CommandPool,
    pub cmd_bufs: [vk::CommandBuffer; 2],
    pub fences: [vk::Fence; 2],
    pub cmd_buf: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub desc_pool: vk::DescriptorPool,
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_dirty: AtomicBool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// How many mappings are lent.
    lent: std::cell::Cell<usize>,
    pub device_name: String,
    pub device_kind: DeviceKind,
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub dynamic_state: DynamicStateLevel,
    eds1: Option<ash::ext::extended_dynamic_state::Device>,
    eds3: Option<ash::ext::extended_dynamic_state3::Device>,
    #[cfg(unix)]
    ext_mem_fd: Option<ash::khr::external_memory_fd::Device>,
    #[cfg(unix)]
    ext_sem_fd: Option<ash::khr::external_semaphore_fd::Device>,
    #[cfg(unix)]
    can_export_dmabuf: bool,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    can_show_pictures: bool,
}

// SAFETY: `VkContext` is owned exclusively by `VulkanGsBackend` (`&mut self` access).
unsafe impl Send for VkContext {}

impl VkContext {
    /// Creates a Vulkan 1.1+ context preferring discrete > integrated > other > CPU. It uses
    /// no more dynamic state than `most_dynamic`.
    pub fn new(
        preferred_index: Option<usize>,
        most_dynamic: DynamicStateLevel,
    ) -> Result<Self, String> {
        let entry = load_entry()?;
        let instance = create_instance(&entry)?;
        // SAFETY: `instance` is valid.
        let phys_list = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;

        let mut best: Option<(u32, vk::PhysicalDevice, u32, String, DeviceKind)> = None;
        for (idx, pd) in phys_list.into_iter().enumerate() {
            if let Some(want) = preferred_index
                && idx != want
            {
                continue;
            }
            // SAFETY: `pd` is valid.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            if props.api_version < vk::API_VERSION_1_1 {
                continue;
            }
            // SAFETY: `pd` is valid.
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(qfam) = families.iter().position(|q| {
                q.queue_count > 0
                    && q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let (score, kind) = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => (4, DeviceKind::Discrete),
                vk::PhysicalDeviceType::INTEGRATED_GPU => (3, DeviceKind::Integrated),
                vk::PhysicalDeviceType::VIRTUAL_GPU => (2, DeviceKind::Virtual),
                vk::PhysicalDeviceType::CPU => (1, DeviceKind::Cpu),
                _ => (2, DeviceKind::Other),
            };
            // SAFETY: `device_name` is NUL-terminated.
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pd, qfam as u32, name, kind));
            }
        }

        let Some((_, pd, qfam, device_name, device_kind)) = best else {
            // SAFETY: No child objects exist on `instance`.
            unsafe { instance.destroy_instance(None) };
            return Err("no Vulkan 1.1 graphics+compute device available".into());
        };

        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
        // SAFETY: `pd` is a valid Vulkan 1.1+ physical device owned by `instance`.
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        let device_uuid = id_props.device_uuid;
        let driver_uuid = id_props.driver_uuid;

        let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
        let mut enable_eds1 = false;
        let mut enable_eds3 = false;
        #[cfg(unix)]
        let mut can_share_fd = false;
        #[cfg(unix)]
        let mut can_export_dmabuf = false;
        #[cfg(unix)]
        let mut enable_mem_fd = false;
        #[cfg(any(target_os = "android", target_os = "macos"))]
        let mut can_show_pictures = false;
        #[cfg(unix)]
        let mut enable_sem_fd = false;

        // SAFETY: `pd` is a valid physical device owned by `instance`.
        if let Ok(avail) = unsafe { instance.enumerate_device_extension_properties(pd) } {
            let has_ext = |needle: &CStr| {
                avail.iter().any(|p| {
                    // SAFETY: `extension_name` is a NUL-terminated fixed-size C string.
                    let ext = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                    ext == needle
                })
            };

            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                let port_sub = ash::khr::portability_subset::NAME;
                if has_ext(port_sub) {
                    enabled_exts.push(port_sub.as_ptr());
                }
            }

            if most_dynamic >= DynamicStateLevel::DepthDynamic
                && has_ext(ash::ext::extended_dynamic_state::NAME)
            {
                let mut eds1_q = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
                let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut eds1_q);
                // SAFETY: `pd` is a valid Vulkan 1.1+ physical device owned by `instance`.
                unsafe { instance.get_physical_device_features2(pd, &mut feats2) };
                if eds1_q.extended_dynamic_state == vk::TRUE {
                    enable_eds1 = true;
                    enabled_exts.push(ash::ext::extended_dynamic_state::NAME.as_ptr());
                }
            }

            if most_dynamic == DynamicStateLevel::FullDynamic
                && enable_eds1
                && has_ext(ash::ext::extended_dynamic_state3::NAME)
            {
                let mut eds3_q = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
                let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut eds3_q);
                // SAFETY: `pd` is a valid Vulkan 1.1+ physical device owned by `instance`.
                unsafe { instance.get_physical_device_features2(pd, &mut feats2) };
                if eds3_q.extended_dynamic_state3_color_blend_enable == vk::TRUE
                    && eds3_q.extended_dynamic_state3_color_blend_equation == vk::TRUE
                    && eds3_q.extended_dynamic_state3_color_write_mask == vk::TRUE
                {
                    enable_eds3 = true;
                    enabled_exts.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
                }
            }

            #[cfg(unix)]
            {
                let has_mem_fd = has_ext(ash::khr::external_memory_fd::NAME);
                let has_sem_fd = has_ext(ash::khr::external_semaphore_fd::NAME);
                if has_mem_fd && has_sem_fd {
                    let ext_buf_info = vk::PhysicalDeviceExternalBufferInfo::default()
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_DST
                                | vk::BufferUsageFlags::TRANSFER_SRC,
                        )
                        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
                    let mut ext_buf_props = vk::ExternalBufferProperties::default();
                    // SAFETY: `pd` is valid (Vulkan 1.1 core).
                    unsafe {
                        instance.get_physical_device_external_buffer_properties(
                            pd,
                            &ext_buf_info,
                            &mut ext_buf_props,
                        );
                    }
                    let buf_exportable = ext_buf_props
                        .external_memory_properties
                        .external_memory_features
                        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE);

                    let ext_sem_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
                        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
                    let mut ext_sem_props = vk::ExternalSemaphoreProperties::default();
                    // SAFETY: `pd` is valid (Vulkan 1.1 core).
                    unsafe {
                        instance.get_physical_device_external_semaphore_properties(
                            pd,
                            &ext_sem_info,
                            &mut ext_sem_props,
                        );
                    }
                    let sem_exportable = ext_sem_props
                        .external_semaphore_features
                        .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE);

                    if buf_exportable && sem_exportable {
                        enable_mem_fd = true;
                        enable_sem_fd = true;
                        can_share_fd = true;
                    }
                }
                #[cfg(any(target_os = "android", target_os = "macos"))]
                if let Some(needed) = forge_gpu_picture::extensions(has_ext) {
                    // The one that sharing has too is enabled below.
                    let fences = ash::khr::external_semaphore_fd::NAME;
                    enable_sem_fd |= needed.contains(&fences);
                    let others = needed.iter().filter(|&&name| name != fences);
                    enabled_exts.extend(others.map(|name| name.as_ptr()));
                    can_show_pictures = true;
                }
                if has_mem_fd && has_ext(ash::ext::external_memory_dma_buf::NAME) {
                    let dmabuf_info = vk::PhysicalDeviceExternalBufferInfo::default()
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_DST
                                | vk::BufferUsageFlags::TRANSFER_SRC,
                        )
                        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
                    let mut dmabuf_props = vk::ExternalBufferProperties::default();
                    // SAFETY: `pd` is valid (Vulkan 1.1 core).
                    unsafe {
                        instance.get_physical_device_external_buffer_properties(
                            pd,
                            &dmabuf_info,
                            &mut dmabuf_props,
                        );
                    }
                    if dmabuf_props
                        .external_memory_properties
                        .external_memory_features
                        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
                    {
                        enable_mem_fd = true;
                        enabled_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
                        can_export_dmabuf = true;
                    }
                }
                if enable_mem_fd {
                    enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
                }
                if enable_sem_fd {
                    enabled_exts.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
                }
            }
        }

        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&priorities)];
        let mut eds1_feat = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default()
            .extended_dynamic_state(true);
        let mut eds3_feat = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_color_blend_enable(true)
            .extended_dynamic_state3_color_blend_equation(true)
            .extended_dynamic_state3_color_write_mask(true);
        let mut dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&enabled_exts);
        if enable_eds1 {
            dev_info = dev_info.push_next(&mut eds1_feat);
        }
        if enable_eds3 {
            dev_info = dev_info.push_next(&mut eds3_feat);
        }
        // SAFETY: `pd`, `dev_info`, and chained feature structs stay live for device creation.
        let device = unsafe { instance.create_device(pd, &dev_info, None) }
            .map_err(|e| format!("vkCreateDevice failed: {e}"))?;
        // SAFETY: `qfam` index 0 was requested in `dev_info`.
        let queue = unsafe { device.get_device_queue(qfam, 0) };
        // SAFETY: `pd` is valid.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };

        let dynamic_state = if enable_eds3 {
            DynamicStateLevel::FullDynamic
        } else if enable_eds1 {
            DynamicStateLevel::DepthDynamic
        } else {
            DynamicStateLevel::Baseline
        };
        let eds1 =
            enable_eds1.then(|| ash::ext::extended_dynamic_state::Device::new(&instance, &device));
        let eds3 =
            enable_eds3.then(|| ash::ext::extended_dynamic_state3::Device::new(&instance, &device));

        let initial_cache = load_pipeline_cache_bytes();
        let pc_info = vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache);
        // SAFETY: `device` is valid and `initial_cache` stays live for the call.
        let pipeline_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
            .or_else(|_| {
                let empty = vk::PipelineCacheCreateInfo::default();
                // SAFETY: `device` is valid.
                unsafe { device.create_pipeline_cache(&empty, None) }
            })
            .unwrap_or(vk::PipelineCache::null());

        #[cfg(unix)]
        let (ext_mem_fd, ext_sem_fd) = (
            enable_mem_fd.then(|| ash::khr::external_memory_fd::Device::new(&instance, &device)),
            (can_share_fd || enable_sem_fd)
                .then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device)),
        );
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qfam)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is valid.
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("vkCreateCommandPool failed: {e}"))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(2);
        // SAFETY: `cmd_pool` is valid.
        let cbs = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e}"))?;
        let cmd_bufs = [cbs[0], cbs[1]];
        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `device` is valid.
        let fence0 = unsafe { device.create_fence(&fence_info, None) }
            .map_err(|e| format!("vkCreateFence failed: {e}"))?;
        // SAFETY: `device` is valid.
        let fence1 = unsafe { device.create_fence(&fence_info, None) }
            .map_err(|e| format!("vkCreateFence failed: {e}"))?;
        let fences = [fence0, fence1];

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 16384,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 8192,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 8192,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(16384)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        // SAFETY: `device` is valid.
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool failed: {e}"))?;

        Ok(Self {
            _entry: entry,
            instance,
            #[cfg(any(target_os = "android", target_os = "macos"))]
            physical_device: pd,
            device,
            queue,
            #[cfg(unix)]
            queue_family: qfam,
            cmd_pool,
            cmd_bufs,
            fences,
            cmd_buf: cmd_bufs[0],
            fence: fences[0],
            desc_pool,
            pipeline_cache,
            pipeline_cache_dirty: AtomicBool::new(false),
            mem_props,
            lent: std::cell::Cell::new(0),
            device_name,
            device_kind,
            device_uuid,
            driver_uuid,
            dynamic_state,
            eds1,
            eds3,
            #[cfg(unix)]
            ext_mem_fd,
            #[cfg(unix)]
            ext_sem_fd,
            #[cfg(unix)]
            can_export_dmabuf,
            #[cfg(any(target_os = "android", target_os = "macos"))]
            can_show_pictures,
        })
    }

    /// Returns `true` when opaque-FD external memory and semaphore export are
    /// enabled for zero-copy Vulkan-to-OpenGL sharing.
    #[must_use]
    pub fn supports_external_fd(&self) -> bool {
        #[cfg(unix)]
        {
            self.ext_mem_fd.is_some() && self.ext_sem_fd.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// The ring of the pictures that the system shows from where they are.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub(crate) fn picture_ring(&self) -> Option<forge_gpu_picture::Ring> {
        if !self.can_show_pictures {
            return None;
        }
        // SAFETY: the device has the extensions, and the worker frees the ring before it.
        unsafe { forge_gpu_picture::Ring::new(&self.instance, self.physical_device, &self.device) }
    }

    /// Records the copy of a finished picture, tightly packed RGBA8, for the system to show.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub(crate) fn cmd_copy_to_picture(
        &self,
        ring: &forge_gpu_picture::Ring,
        target: &forge_gpu_picture::Target,
        src: vk::Buffer,
    ) {
        // SAFETY: `self.cmd_buf` is being recorded, and `src` holds a picture of the target's size.
        unsafe { ring.copy_buffer(self.cmd_buf, target, src, 0, target.size.0) };
    }

    /// Returns `true` when Linux DRM PRIME DMA-BUF export (`VK_EXT_external_memory_dma_buf`)
    /// is enabled for zero-copy streaming hosts.
    #[must_use]
    pub fn supports_dmabuf(&self) -> bool {
        #[cfg(unix)]
        {
            self.can_export_dmabuf && self.ext_mem_fd.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    fn find_memory_type_exact(
        &self,
        type_bits: u32,
        flags: vk::MemoryPropertyFlags,
        min_heap_bytes: u64,
    ) -> Option<u32> {
        let count = self.mem_props.memory_type_count as usize;
        for (i, ty) in self.mem_props.memory_types.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0 && ty.property_flags.contains(flags) {
                let heap_size = self.mem_props.memory_heaps[ty.heap_index as usize].size;
                if heap_size >= min_heap_bytes {
                    return Some(i as u32);
                }
            }
        }
        None
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        min_preferred_heap_bytes: u64,
    ) -> Result<u32, String> {
        let count = self.mem_props.memory_type_count as usize;
        for (i, ty) in self.mem_props.memory_types.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0 && ty.property_flags.contains(required | preferred) {
                let heap_size = self.mem_props.memory_heaps[ty.heap_index as usize].size;
                if heap_size >= min_preferred_heap_bytes {
                    return Ok(i as u32);
                }
            }
        }
        for (i, ty) in self.mem_props.memory_types.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0 && ty.property_flags.contains(required) {
                return Ok(i as u32);
            }
        }
        Err("no suitable Vulkan memory type".into())
    }

    /// Creates a Vulkan buffer with optional persistent host mapping.
    pub fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        mem: BufferMem,
    ) -> Result<Buffer, String> {
        let size = size.max(16);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `self.device` is valid.
        let handle = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| format!("vkCreateBuffer failed: {e}"))?;
        // SAFETY: `handle` is a valid buffer on `self.device`.
        let reqs = unsafe { self.device.get_buffer_memory_requirements(handle) };
        let (mem_idx, map_host) = match mem {
            BufferMem::DeviceLocal => (
                self.find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                    0,
                )?,
                false,
            ),
            // On unified-memory / integrated GPUs, prefer `DEVICE_LOCAL | HOST_CACHED`
            // so uploads stay both GPU-local and CPU-cached for zero-copy `lend()`.
            // Otherwise prefer large (>= 512 MiB) ReBAR VRAM, then cached host RAM.
            BufferMem::HostUpload => {
                let req =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let idx = self
                    .find_memory_type_exact(
                        reqs.memory_type_bits,
                        req | vk::MemoryPropertyFlags::DEVICE_LOCAL
                            | vk::MemoryPropertyFlags::HOST_CACHED,
                        0,
                    )
                    .or_else(|| {
                        self.find_memory_type_exact(
                            reqs.memory_type_bits,
                            req | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                            512 * 1024 * 1024,
                        )
                    })
                    .or_else(|| {
                        self.find_memory_type_exact(
                            reqs.memory_type_bits,
                            req | vk::MemoryPropertyFlags::HOST_CACHED,
                            0,
                        )
                    })
                    .map(Ok)
                    .unwrap_or_else(|| {
                        self.find_memory_type(
                            reqs.memory_type_bits,
                            req,
                            vk::MemoryPropertyFlags::empty(),
                            0,
                        )
                    })?;
                (idx, true)
            }
            BufferMem::HostReadback => (
                self.find_memory_type(
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::HOST_CACHED,
                    0,
                )?,
                true,
            ),
        };
        let alloc =
            vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mem_idx);
        // SAFETY: `mem_idx` came from `self.mem_props` matching `reqs`.
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| format!("vkAllocateMemory failed: {e}"))?;
        // SAFETY: `memory` satisfies `reqs` and is unbound.
        unsafe { self.device.bind_buffer_memory(handle, memory, 0) }
            .map_err(|e| format!("vkBindBufferMemory failed: {e}"))?;
        let mapped = if map_host {
            // SAFETY: `memory` is HOST_VISIBLE and not yet mapped.
            let ptr =
                unsafe { self.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }
                    .map_err(|e| format!("vkMapMemory failed: {e}"))?;
            NonNull::new(ptr.cast::<u8>())
        } else {
            None
        };
        Ok(Buffer {
            handle,
            memory,
            size,
            #[cfg(unix)]
            allocation_size: reqs.size,
            #[cfg(unix)]
            dedicated: false,
            mapped,
            cached: self.mem_props.memory_types[mem_idx as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED),
            lent: false,
        })
    }

    /// Creates a dedicated device-local buffer exported as an opaque FD along
    /// with exported `ready` and `released` binary semaphores for `Screen::share`.
    #[cfg(unix)]
    pub fn create_exportable_buffer(&self, size: u64) -> Result<(Buffer, ExportedHandles), String> {
        use std::os::fd::{FromRawFd, OwnedFd};

        let ext_mem = self
            .ext_mem_fd
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_memory_fd not enabled".to_string())?;
        let ext_sem = self
            .ext_sem_fd
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_semaphore_fd not enabled".to_string())?;

        let size = size.max(256);
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf);
        // SAFETY: `self.device` is valid and `ext_buf` outlives the call.
        let handle = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| format!("vkCreateBuffer(external) failed: {e}"))?;
        // SAFETY: `handle` belongs to `self.device`.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };

        let mem_idx = match self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
            0,
        ) {
            Ok(idx) => idx,
            Err(e) => {
                // SAFETY: Clean up `handle` on memory type failure.
                unsafe { self.device.destroy_buffer(handle, None) };
                return Err(e);
            }
        };
        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx)
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated_info);
        // SAFETY: `alloc_info` and chained structs stay live for this call.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            // SAFETY: Clean up `handle` on allocation failure.
            unsafe { self.device.destroy_buffer(handle, None) };
            format!("vkAllocateMemory(external) failed: {e}")
        })?;
        // SAFETY: `memory` satisfies `req` and is unbound.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            // SAFETY: Clean up buffer and memory on bind failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory(external) failed: {e}"));
        }

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        // SAFETY: `memory` was allocated with `OPAQUE_FD` export support.
        let raw_mem_fd = unsafe { ext_mem.get_memory_fd(&fd_info) }.map_err(|e| {
            // SAFETY: Clean up buffer and memory on fd export failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            format!("vkGetMemoryFdKHR failed: {e}")
        })?;
        // SAFETY: Vulkan transferred ownership of `raw_mem_fd` to this process.
        let memory_fd = unsafe { OwnedFd::from_raw_fd(raw_mem_fd) };

        let make_sem = || -> Result<(vk::Semaphore, OwnedFd), String> {
            let mut export_sem = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut export_sem);
            // SAFETY: `self.device` is valid and `export_sem` outlives the call.
            let sem = unsafe { self.device.create_semaphore(&sem_info, None) }
                .map_err(|e| format!("vkCreateSemaphore(external) failed: {e}"))?;
            let get_fd = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            // SAFETY: `sem` was created with `OPAQUE_FD` export support.
            let raw_fd = unsafe { ext_sem.get_semaphore_fd(&get_fd) }.map_err(|e| {
                // SAFETY: Clean up semaphore on fd export failure.
                unsafe { self.device.destroy_semaphore(sem, None) };
                format!("vkGetSemaphoreFdKHR failed: {e}")
            })?;
            // SAFETY: Vulkan transferred ownership of `raw_fd` to this process.
            Ok((sem, unsafe { OwnedFd::from_raw_fd(raw_fd) }))
        };

        let (ready_sem, ready_fd) = match make_sem() {
            Ok(pair) => pair,
            Err(e) => {
                // SAFETY: Clean up buffer and memory on semaphore failure.
                unsafe {
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(e);
            }
        };
        let (released_sem, released_fd) = match make_sem() {
            Ok(pair) => pair,
            Err(e) => {
                // SAFETY: Clean up buffer, memory, and `ready_sem` on failure.
                unsafe {
                    self.device.destroy_semaphore(ready_sem, None);
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(e);
            }
        };

        let buffer = Buffer {
            handle,
            memory,
            size,
            allocation_size: req.size,
            dedicated: true,
            mapped: None,
            cached: false,
            lent: false,
        };
        let handles = ExportedHandles { memory_fd, ready_sem, ready_fd, released_sem, released_fd };
        Ok((buffer, handles))
    }

    /// Creates a dedicated device-local buffer exported as a Linux DRM PRIME DMA-BUF
    /// (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`) for zero-copy streaming encoders.
    #[cfg(unix)]
    pub fn create_dmabuf_buffer(
        &self,
        size: u64,
    ) -> Result<(Buffer, std::os::fd::OwnedFd), String> {
        use std::os::fd::{FromRawFd, OwnedFd};

        if !self.can_export_dmabuf {
            return Err("VK_EXT_external_memory_dma_buf not enabled".to_string());
        }
        let ext_mem = self
            .ext_mem_fd
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_memory_fd not enabled".to_string())?;

        let size = size.max(256);
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf);
        // SAFETY: `self.device` is valid and `ext_buf` outlives the call.
        let handle = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| format!("vkCreateBuffer(dmabuf) failed: {e}"))?;
        // SAFETY: `handle` belongs to `self.device`.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };

        let mem_idx = match self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
            0,
        ) {
            Ok(idx) => idx,
            Err(e) => {
                // SAFETY: Clean up `handle` on memory type failure.
                unsafe { self.device.destroy_buffer(handle, None) };
                return Err(e);
            }
        };
        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx)
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated_info);
        // SAFETY: `alloc_info` and chained structs stay live for this call.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            // SAFETY: Clean up `handle` on allocation failure.
            unsafe { self.device.destroy_buffer(handle, None) };
            format!("vkAllocateMemory(dmabuf) failed: {e}")
        })?;
        // SAFETY: `memory` satisfies `req` and is unbound.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            // SAFETY: Clean up buffer and memory on bind failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory(dmabuf) failed: {e}"));
        }

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        // SAFETY: `memory` was allocated with `DMA_BUF_EXT` export support.
        let raw_fd = unsafe { ext_mem.get_memory_fd(&fd_info) }.map_err(|e| {
            // SAFETY: Clean up buffer and memory on fd export failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            format!("vkGetMemoryFdKHR(dmabuf) failed: {e}")
        })?;
        // SAFETY: Vulkan transferred ownership of `raw_fd` to this process.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let buffer = Buffer {
            handle,
            memory,
            size,
            allocation_size: req.size,
            dedicated: true,
            mapped: None,
            cached: false,
            lent: false,
        };
        Ok((buffer, fd))
    }

    /// Destroys a Vulkan semaphore after GPU work referencing it has completed.
    #[cfg(unix)]
    pub fn destroy_semaphore(&self, sem: vk::Semaphore) {
        if sem == vk::Semaphore::null() {
            return;
        }
        // SAFETY: Caller guarantees no pending queue operations reference `sem`.
        unsafe { self.device.destroy_semaphore(sem, None) };
    }

    /// Destroys a buffer and frees its backing memory.
    pub fn destroy_buffer(&self, mut buf: Buffer) {
        self.destroy_buffer_in_place(&mut buf);
    }

    /// Destroys a buffer in place (safe for `Drop` implementations).
    pub fn destroy_buffer_in_place(&self, buf: &mut Buffer) {
        // Somebody can still write to memory that is lent, so it stays.
        if buf.handle == vk::Buffer::null() || buf.lent {
            return;
        }
        // SAFETY: Caller guarantees GPU commands referencing `buf` have completed.
        unsafe {
            if buf.mapped.take().is_some() {
                self.device.unmap_memory(buf.memory);
            }
            self.device.destroy_buffer(buf.handle, None);
            self.device.free_memory(buf.memory, None);
        }
        buf.handle = vk::Buffer::null();
        buf.memory = vk::DeviceMemory::null();
    }

    /// Lends the mapping of a buffer, until [`Self::give_back`] has it again. Only one that the
    /// host reads fast (`HOST_CACHED`) is lent, and the caller sees to it that the GPU does not
    /// use it meanwhile.
    pub fn lend(&self, buf: &mut Buffer) -> Option<&'static mut [u32]> {
        let ptr = buf.mapped.filter(|_| buf.cached && !buf.lent)?;
        buf.lent = true;
        self.lent.set(self.lent.get() + 1);
        // SAFETY: `ptr` is mapped for `buf.size` bytes, and Vulkan aligns a mapping to at least 64.
        // Nothing else reaches the mapping while `buf.lent` is set, and neither the buffer nor
        // the device goes away before it is given back.
        Some(unsafe {
            std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<u32>(), (buf.size / 4) as usize)
        })
    }

    /// Number of Vulkan upload buffer mappings currently lent to `FrameBatch` lists.
    #[must_use]
    pub fn lent_count(&self) -> usize {
        self.lent.get()
    }

    /// Takes back what [`Self::lend`] gave away for `buf`.
    pub fn give_back(&self, buf: &mut Buffer, words: &'static mut [u32]) {
        if buf.lent && buf.mapped.is_some_and(|p| p.as_ptr().cast_const() == words.as_ptr().cast())
        {
            buf.lent = false;
            self.lent.set(self.lent.get() - 1);
        }
    }

    /// Creates a 2D device-local image and its `ImageView`.
    pub fn create_image_2d(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image2D, String> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: width.max(1), height: height.max(1), depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `self.device` is valid.
        let handle = unsafe { self.device.create_image(&info, None) }
            .map_err(|e| format!("vkCreateImage failed: {e}"))?;
        // SAFETY: `handle` is valid.
        let reqs = unsafe { self.device.get_image_memory_requirements(handle) };
        let mem_idx = self.find_memory_type(
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
            0,
        )?;
        let alloc =
            vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mem_idx);
        // SAFETY: `mem_idx` matches `reqs`.
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| format!("vkAllocateMemory(image) failed: {e}"))?;
        // SAFETY: `memory` satisfies `reqs`.
        unsafe { self.device.bind_image_memory(handle, memory, 0) }
            .map_err(|e| format!("vkBindImageMemory failed: {e}"))?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `handle` is bound and `view_info` matches its format and aspect.
        let view = unsafe { self.device.create_image_view(&view_info, None) }
            .map_err(|e| format!("vkCreateImageView failed: {e}"))?;
        Ok(Image2D { handle, view, memory, aspect, layout: vk::ImageLayout::UNDEFINED })
    }

    /// Destroys a 2D image, its view, and its backing memory.
    pub fn destroy_image_2d(&self, mut img: Image2D) {
        self.destroy_image_2d_in_place(&mut img);
    }

    /// Destroys a 2D image in place (safe for `Drop` implementations).
    pub fn destroy_image_2d_in_place(&self, img: &mut Image2D) {
        if img.handle == vk::Image::null() {
            return;
        }
        // SAFETY: Caller guarantees GPU work referencing `img` has completed.
        unsafe {
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.handle, None);
            self.device.free_memory(img.memory, None);
        }
        img.handle = vk::Image::null();
        img.view = vk::ImageView::null();
        img.memory = vk::DeviceMemory::null();
    }

    /// Creates a Vulkan framebuffer pairing one color image view and one depth image view.
    pub fn create_framebuffer(
        &self,
        render_pass: vk::RenderPass,
        color_view: vk::ImageView,
        depth_view: vk::ImageView,
        width: u32,
        height: u32,
    ) -> Result<vk::Framebuffer, String> {
        let attachments = [color_view, depth_view];
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: `render_pass`, `color_view`, and `depth_view` are valid and compatible.
        unsafe { self.device.create_framebuffer(&info, None) }
            .map_err(|e| format!("vkCreateFramebuffer failed: {e}"))
    }

    /// Destroys a Vulkan framebuffer.
    pub fn destroy_framebuffer(&self, fb: vk::Framebuffer) {
        // SAFETY: Caller guarantees no active command buffer uses `fb`.
        unsafe { self.device.destroy_framebuffer(fb, None) };
    }

    /// Creates a compute pipeline from SPIR-V bytes and descriptor binding types.
    pub fn create_compute_pipeline(
        &self,
        spv_bytes: &[u8],
        bindings: &[vk::DescriptorType],
        push_bytes: u32,
    ) -> Result<ComputePipeline, String> {
        let words = to_words(spv_bytes);
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is valid SPIR-V.
        let module = unsafe { self.device.create_shader_module(&mod_info, None) }
            .map_err(|e| format!("vkCreateShaderModule(comp) failed: {e}"))?;

        let layout_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = bindings
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        // SAFETY: `self.device` is valid.
        let set_layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout(comp) failed: {e}"))?;

        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: push_bytes,
        }];
        let layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(if push_bytes > 0 { &push_ranges } else { &[] });
        // SAFETY: `set_layout` is valid.
        let layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout(comp) failed: {e}"))?;

        let entry = c"main";
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry);
        let cp_info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        // SAFETY: `module`, `layout`, and `pipeline_cache` are valid; `entry` is `"main"`.
        let pipeline =
            unsafe { self.device.create_compute_pipelines(self.pipeline_cache, &[cp_info], None) }
                .map_err(|(_, e)| format!("vkCreateComputePipelines failed: {e}"))?[0];
        self.pipeline_cache_dirty.store(true, Ordering::Relaxed);

        // SAFETY: Shader module is no longer needed after pipeline creation.
        unsafe { self.device.destroy_shader_module(module, None) };
        Ok(ComputePipeline { set_layout, layout, pipeline })
    }

    /// Destroys a compute pipeline and its layouts in place.
    pub fn destroy_compute_pipeline_in_place(&self, cp: &mut ComputePipeline) {
        if cp.pipeline == vk::Pipeline::null() {
            return;
        }
        // SAFETY: Caller guarantees GPU work referencing `cp` has completed.
        unsafe {
            self.device.destroy_pipeline(cp.pipeline, None);
            self.device.destroy_pipeline_layout(cp.layout, None);
            self.device.destroy_descriptor_set_layout(cp.set_layout, None);
        }
        cp.pipeline = vk::Pipeline::null();
        cp.layout = vk::PipelineLayout::null();
        cp.set_layout = vk::DescriptorSetLayout::null();
    }

    /// Creates `N` compute pipeline variants from one SPIR-V module specialized by
    /// `constant_id = 0` (`u32`) values in `variant_ids`.
    pub fn create_compute_pipeline_variants<const N: usize>(
        &self,
        spv_bytes: &[u8],
        bindings: &[vk::DescriptorType],
        push_bytes: u32,
        variant_ids: [u32; N],
    ) -> Result<ComputePipelineVariants<N>, String> {
        let words = to_words(spv_bytes);
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is valid SPIR-V.
        let module = unsafe { self.device.create_shader_module(&mod_info, None) }
            .map_err(|e| format!("vkCreateShaderModule(comp) failed: {e}"))?;

        let layout_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = bindings
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        // SAFETY: `self.device` is valid.
        let set_layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout(comp) failed: {e}"))?;

        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: push_bytes,
        }];
        let layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(if push_bytes > 0 { &push_ranges } else { &[] });
        // SAFETY: `set_layout` is valid.
        let layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout(comp) failed: {e}"))?;

        const SPEC_MAP: [vk::SpecializationMapEntry; 1] =
            [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
        let spec_bytes: [[u8; 4]; N] = variant_ids.map(u32::to_le_bytes);
        let spec_infos: Vec<vk::SpecializationInfo<'_>> = spec_bytes
            .iter()
            .map(|b| vk::SpecializationInfo::default().map_entries(&SPEC_MAP).data(b))
            .collect();
        let entry = c"main";
        let cp_infos: Vec<vk::ComputePipelineCreateInfo<'_>> = spec_infos
            .iter()
            .map(|spec| {
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(entry)
                    .specialization_info(spec);
                vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)
            })
            .collect();
        // SAFETY: `module`, `layout`, `spec_infos`, and `pipeline_cache` stay live for this call.
        let pipes =
            unsafe { self.device.create_compute_pipelines(self.pipeline_cache, &cp_infos, None) }
                .map_err(|(_, e)| format!("vkCreateComputePipelines(variants) failed: {e}"))?;
        self.pipeline_cache_dirty.store(true, Ordering::Relaxed);

        // SAFETY: Shader module is no longer needed after pipeline creation.
        unsafe { self.device.destroy_shader_module(module, None) };
        let mut pipelines = [vk::Pipeline::null(); N];
        pipelines.copy_from_slice(&pipes);
        Ok(ComputePipelineVariants { set_layout, layout, pipelines })
    }

    /// Destroys a specialized compute pipeline set and its layouts in place.
    pub fn destroy_compute_pipeline_variants_in_place<const N: usize>(
        &self,
        cp: &mut ComputePipelineVariants<N>,
    ) {
        if cp.layout == vk::PipelineLayout::null() {
            return;
        }
        // SAFETY: Caller guarantees GPU work referencing `cp` has completed.
        unsafe {
            for p in &mut cp.pipelines {
                if *p != vk::Pipeline::null() {
                    self.device.destroy_pipeline(*p, None);
                    *p = vk::Pipeline::null();
                }
            }
            self.device.destroy_pipeline_layout(cp.layout, None);
            self.device.destroy_descriptor_set_layout(cp.set_layout, None);
        }
        cp.layout = vk::PipelineLayout::null();
        cp.set_layout = vk::DescriptorSetLayout::null();
    }

    /// Creates the graphics render pass, layouts, and shader modules for GS rasterization.
    pub fn create_graphics_pipelines(
        &self,
        vert_spv: &[u8],
        frag_spv: &[u8],
    ) -> Result<GraphicsPipelines, String> {
        let attachments = [
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_refs = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let depth_ref = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs)
            .depth_stencil_attachment(&depth_ref)];
        let rp_info =
            vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        // SAFETY: `self.device` is valid.
        let render_pass = unsafe { self.device.create_render_pass(&rp_info, None) }
            .map_err(|e| format!("vkCreateRenderPass failed: {e}"))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `self.device` is valid.
        let set_layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout(gfx) failed: {e}"))?;

        let tex_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let tex_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&tex_bindings);
        // SAFETY: `self.device` is valid.
        let tex_set_layout =
            unsafe { self.device.create_descriptor_set_layout(&tex_dsl_info, None) }
                .map_err(|e| format!("vkCreateDescriptorSetLayout(gfx_tex) failed: {e}"))?;

        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 16,
        }];
        let layouts = [set_layout, tex_set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: `set_layout` and `tex_set_layout` are valid.
        let layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout(gfx) failed: {e}"))?;

        let v_words = to_words(vert_spv);
        let f_words = to_words(frag_spv);
        // SAFETY: `v_words` and `f_words` are valid SPIR-V.
        let vert_mod = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&v_words), None)
        }
        .map_err(|e| format!("vkCreateShaderModule(vert) failed: {e}"))?;
        // SAFETY: `f_words` is valid SPIR-V.
        let frag_mod = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&f_words), None)
        }
        .map_err(|e| format!("vkCreateShaderModule(frag) failed: {e}"))?;

        Ok(GraphicsPipelines {
            render_pass,
            set_layout,
            tex_set_layout,
            layout,
            vert_mod,
            frag_mod,
            cache: FastMap::default(),
        })
    }

    /// The key of the pipeline that draws with `key`: without what is dynamic, and without
    /// what makes no difference.
    #[inline]
    pub fn canonical_pipeline_key(&self, key: PipelineKey) -> PipelineKey {
        let key = match self.dynamic_state {
            DynamicStateLevel::FullDynamic => {
                let variant = if usize::from(key.shader_variant) < FULL_DYNAMIC_VARIANTS {
                    key.shader_variant
                } else {
                    0
                };
                return PipelineKey { shader_variant: variant, ..PipelineKey::UNIVERSAL };
            }
            DynamicStateLevel::DepthDynamic => {
                PipelineKey { ztst: 1, depth_write: false, shader_variant: 0, ..key }
            }
            DynamicStateLevel::Baseline => PipelineKey { shader_variant: 0, ..key },
        };
        if key.ztst == 0 {
            // Nothing passes.
            PipelineKey { ztst: 0, ..PipelineKey::UNIVERSAL }
        } else if key.color_mask == 0 {
            PipelineKey { blend_kind: 0, ..key }
        } else {
            key
        }
    }

    /// Builds the graphics pipelines ahead of play: all `FULL_DYNAMIC_VARIANTS` specialized
    /// variants when `VK_EXT_extended_dynamic_state3` is available, or the common blend/depth
    /// subset when falling back to `DepthDynamic` (6) or `Baseline` (24).
    ///
    /// Drivers without `VK_EXT_extended_dynamic_state3` (including NVIDIA's shader compiler,
    /// Mali, MoltenVK, and software Vulkan) compile fragment state per blend/mask/depth
    /// permutation and can take minutes for all 541-3,247 combinations, so fallback levels
    /// prewarm only the common subset up front and compile rare states lazily on first draw
    /// into the disk-persisted `self.pipeline_cache`.
    pub fn prewarm_gfx_pipelines(&self, gfx: &mut GraphicsPipelines) -> Result<(), String> {
        let mut keys: Vec<PipelineKey> = Vec::new();
        if self.dynamic_state == DynamicStateLevel::FullDynamic {
            for shader_variant in 0..FULL_DYNAMIC_VARIANTS as u8 {
                keys.push(PipelineKey { shader_variant, ..PipelineKey::UNIVERSAL });
            }
        } else {
            let mut seen = std::collections::HashSet::new();
            for blend_kind in 0..6u8 {
                for ztst in 1..3u8 {
                    for depth_write in [false, true] {
                        let key = PipelineKey {
                            blend_kind,
                            ztst,
                            depth_write,
                            color_mask: 0x0F,
                            shader_variant: 0,
                        };
                        let key = self.canonical_pipeline_key(key);
                        if seen.insert(key) {
                            keys.push(key);
                        }
                    }
                }
            }
        }
        let missing: Vec<PipelineKey> =
            keys.into_iter().filter(|k| !gfx.cache.contains_key(k)).collect();
        if missing.is_empty() {
            return Ok(());
        }
        self.create_gfx_pipelines_batch(gfx, &missing)
    }

    /// Returns (creating lazily if needed) the graphics pipeline for `key`.
    pub fn get_or_create_gfx_pipeline(
        &self,
        gfx: &mut GraphicsPipelines,
        key: PipelineKey,
    ) -> Result<vk::Pipeline, String> {
        let canon = self.canonical_pipeline_key(key);
        if let Some(&pipe) = gfx.cache.get(&canon) {
            return Ok(pipe);
        }
        self.create_gfx_pipelines_batch(gfx, &[canon])?;
        Ok(gfx.cache[&canon])
    }

    fn create_gfx_pipelines_batch(
        &self,
        gfx: &mut GraphicsPipelines,
        keys: &[PipelineKey],
    ) -> Result<(), String> {
        const SPEC_MAP: [vk::SpecializationMapEntry; 3] = [
            vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 },
            vk::SpecializationMapEntry { constant_id: 1, offset: 4, size: 4 },
            vk::SpecializationMapEntry { constant_id: 2, offset: 8, size: 4 },
        ];
        let entry = c"main";
        let spec_bytes: Vec<[u8; 12]> = keys
            .iter()
            .map(|k| {
                let [tex_mode, allow_discard, allow_fog_form] =
                    shader_variant_specs(k.shader_variant);
                let mut b = [0u8; 12];
                b[0..4].copy_from_slice(&tex_mode.to_le_bytes());
                b[4..8].copy_from_slice(&allow_discard.to_le_bytes());
                b[8..12].copy_from_slice(&allow_fog_form.to_le_bytes());
                b
            })
            .collect();
        let spec_infos: Vec<vk::SpecializationInfo<'_>> = spec_bytes
            .iter()
            .map(|b| vk::SpecializationInfo::default().map_entries(&SPEC_MAP).data(b))
            .collect();
        let stages_per_key: Vec<[vk::PipelineShaderStageCreateInfo<'_>; 2]> = spec_infos
            .iter()
            .map(|spec| {
                [
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(gfx.vert_mod)
                        .name(entry),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(gfx.frag_mod)
                        .name(entry)
                        .specialization_info(spec),
                ]
            })
            .collect();

        // `raster.vert` reads its vertices from a storage buffer.
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
        ];
        if self.eds1.is_some() {
            dyn_states.push(vk::DynamicState::DEPTH_WRITE_ENABLE);
            dyn_states.push(vk::DynamicState::DEPTH_COMPARE_OP);
        }
        if self.eds3.is_some() {
            dyn_states.push(vk::DynamicState::COLOR_BLEND_ENABLE_EXT);
            dyn_states.push(vk::DynamicState::COLOR_BLEND_EQUATION_EXT);
            dyn_states.push(vk::DynamicState::COLOR_WRITE_MASK_EXT);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let depth_stencils: Vec<vk::PipelineDepthStencilStateCreateInfo<'_>> = keys
            .iter()
            .map(|k| {
                vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(true)
                    .depth_write_enable(k.depth_write)
                    .depth_compare_op(ztst_to_compare_op(k.ztst))
            })
            .collect();
        let blend_atts: Vec<[vk::PipelineColorBlendAttachmentState; 1]> = keys
            .iter()
            .map(|k| {
                let write_mask = vk::ColorComponentFlags::from_raw(u32::from(k.color_mask & 0x0F));
                [build_blend_attachment(k.blend_kind, write_mask)]
            })
            .collect();
        let color_blends: Vec<vk::PipelineColorBlendStateCreateInfo<'_>> = blend_atts
            .iter()
            .map(|att| vk::PipelineColorBlendStateCreateInfo::default().attachments(att))
            .collect();
        let gp_infos: Vec<vk::GraphicsPipelineCreateInfo<'_>> = (0..keys.len())
            .map(|i| {
                vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages_per_key[i])
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&input_assembly)
                    .viewport_state(&viewport_state)
                    .rasterization_state(&rasterizer)
                    .multisample_state(&multisample)
                    .depth_stencil_state(&depth_stencils[i])
                    .color_blend_state(&color_blends[i])
                    .dynamic_state(&dynamic)
                    .layout(gfx.layout)
                    .render_pass(gfx.render_pass)
                    .subpass(0)
            })
            .collect();

        // SAFETY: All pipeline create info structs and backing slices stay live for this call.
        let pipes =
            unsafe { self.device.create_graphics_pipelines(self.pipeline_cache, &gp_infos, None) }
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines failed: {e}"))?;
        self.pipeline_cache_dirty.store(true, Ordering::Relaxed);
        for (&k, pipe) in keys.iter().zip(pipes) {
            gfx.cache.insert(k, pipe);
        }
        Ok(())
    }

    /// Destroys all cached graphics pipelines, shader modules, render pass, and layouts in place.
    pub fn destroy_graphics_pipelines_in_place(&self, gfx: &mut GraphicsPipelines) {
        if gfx.render_pass == vk::RenderPass::null() {
            return;
        }
        // SAFETY: Caller guarantees all GPU work referencing `gfx` has completed.
        unsafe {
            for (_, p) in gfx.cache.drain() {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_shader_module(gfx.vert_mod, None);
            self.device.destroy_shader_module(gfx.frag_mod, None);
            self.device.destroy_pipeline_layout(gfx.layout, None);
            self.device.destroy_descriptor_set_layout(gfx.tex_set_layout, None);
            self.device.destroy_descriptor_set_layout(gfx.set_layout, None);
            self.device.destroy_render_pass(gfx.render_pass, None);
        }
        gfx.render_pass = vk::RenderPass::null();
    }

    /// Creates a Vulkan 1.1 immutable 2D texture sampler for the GS texture cache.
    pub fn create_sampler(
        &self,
        wms_clamp: bool,
        wmt_clamp: bool,
        linear: bool,
    ) -> Result<vk::Sampler, String> {
        let filter = if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let addr_u = if wms_clamp {
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        } else {
            vk::SamplerAddressMode::REPEAT
        };
        let addr_v = if wmt_clamp {
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        } else {
            vk::SamplerAddressMode::REPEAT
        };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter)
            .min_filter(filter)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(addr_u)
            .address_mode_v(addr_v)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(0.0);
        // SAFETY: `self.device` is valid.
        unsafe { self.device.create_sampler(&info, None) }
            .map_err(|e| format!("vkCreateSampler failed: {e}"))
    }

    /// Destroys a Vulkan sampler.
    pub fn destroy_sampler(&self, sampler: vk::Sampler) {
        if sampler == vk::Sampler::null() {
            return;
        }
        // SAFETY: Caller guarantees no GPU work references `sampler`.
        unsafe { self.device.destroy_sampler(sampler, None) };
    }

    /// Updates a combined image sampler binding (`SHADER_READ_ONLY_OPTIMAL`) on a descriptor set.
    pub fn write_desc_sampler(
        &self,
        set: vk::DescriptorSet,
        binding: u32,
        img: &Image2D,
        sampler: vk::Sampler,
    ) {
        let info = [vk::DescriptorImageInfo {
            sampler,
            image_view: img.view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info);
        // SAFETY: `set`, `img.view`, and `sampler` are valid.
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
    }

    /// Transitions a freshly created texture image from `UNDEFINED` to `GENERAL`
    /// for compute shader decode (`tex_decode.comp`).
    pub fn cmd_transition_tex_for_decode(&self, img: &mut Image2D) {
        if img.layout == vk::ImageLayout::GENERAL {
            return;
        }
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
            .old_layout(img.layout)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.handle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: img.aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `img` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
        }
        img.layout = vk::ImageLayout::GENERAL;
    }

    /// Transitions one or more newly decoded texture images in a single barrier from
    /// `GENERAL` (compute write) to `SHADER_READ_ONLY_OPTIMAL` (fragment sample).
    pub fn cmd_transition_textures_to_shader_read(&self, images: &[vk::Image]) {
        if images.is_empty() {
            return;
        }
        let barriers: Vec<vk::ImageMemoryBarrier<'_>> = images
            .iter()
            .map(|&image| {
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
            })
            .collect();
        // SAFETY: `self.cmd_buf` is recording outside a render pass and all handles are valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }

    /// Allocates one descriptor set from `self.desc_pool`.
    pub fn alloc_descriptor_set(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, String> {
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(&layouts);
        // SAFETY: `self.desc_pool` and `layout` are valid.
        Ok(unsafe { self.device.allocate_descriptor_sets(&info) }
            .map_err(|e| format!("vkAllocateDescriptorSets failed: {e}"))?[0])
    }

    /// Updates a storage buffer binding on a descriptor set.
    pub fn write_desc_ssbo(&self, set: vk::DescriptorSet, binding: u32, buf: &Buffer) {
        self.write_desc_ssbo_raw(set, binding, buf.handle, buf.size);
    }

    /// Updates a storage buffer binding on a descriptor set using a raw Vulkan buffer handle.
    pub fn write_desc_ssbo_raw(
        &self,
        set: vk::DescriptorSet,
        binding: u32,
        buffer: vk::Buffer,
        size: u64,
    ) {
        let info = [vk::DescriptorBufferInfo { buffer, offset: 0, range: size }];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        // SAFETY: `set` and `buffer` are valid and cover `size` bytes.
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
    }

    /// Updates a storage image binding (`GENERAL` layout) on a descriptor set.
    pub fn write_desc_storage_image(&self, set: vk::DescriptorSet, binding: u32, img: &Image2D) {
        let info = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: img.view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&info);
        // SAFETY: `set` and `img.view` are valid.
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
    }

    /// Updates `deinterlace.comp` descriptor bindings in a single batched
    /// `vkUpdateDescriptorSets` call: binding 1 (`rt_img` sampler), binding 2
    /// (`out_rgba` SSBO), and optionally bindings 3..=5 (`field_hist` SSBOs).
    #[allow(clippy::too_many_arguments)]
    pub fn write_deinterlace_descriptors(
        &self,
        set: vk::DescriptorSet,
        src_img: &Image2D,
        sampler: vk::Sampler,
        out_buf: vk::Buffer,
        out_size: u64,
        hist: Option<(&Buffer, &Buffer, &Buffer)>,
    ) {
        let img_info = [vk::DescriptorImageInfo {
            sampler,
            image_view: src_img.view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let out_info = [vk::DescriptorBufferInfo { buffer: out_buf, offset: 0, range: out_size }];
        if let Some((prev_opp, prev_same, cur_field)) = hist {
            let b3 = [vk::DescriptorBufferInfo {
                buffer: prev_opp.handle,
                offset: 0,
                range: prev_opp.size,
            }];
            let b4 = [vk::DescriptorBufferInfo {
                buffer: prev_same.handle,
                offset: 0,
                range: prev_same.size,
            }];
            let b5 = [vk::DescriptorBufferInfo {
                buffer: cur_field.handle,
                offset: 0,
                range: cur_field.size,
            }];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&out_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&b3),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&b4),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&b5),
            ];
            // SAFETY: `set` and all descriptor infos remain live for this call.
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        } else {
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&out_info),
            ];
            // SAFETY: `set` and all descriptor infos remain live for this call.
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Waits for the device to become idle.
    pub fn wait_idle(&self) {
        // SAFETY: `self.device` is valid.
        let _ = unsafe { self.device.device_wait_idle() };
    }

    /// Begins recording commands into `self.cmd_buf`.
    pub fn begin_cmd(&self) -> Result<(), String> {
        // SAFETY: Previous submission using `self.cmd_buf` has completed.
        unsafe {
            self.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer failed: {e}"))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.cmd_buf, &begin)
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e}"))
        }
    }

    /// Selects command buffer and fence slot `0` or `1` for subsequent recording/submit.
    #[inline]
    pub fn select_slot(&mut self, slot: usize) {
        let s = slot & 1;
        self.cmd_buf = self.cmd_bufs[s];
        self.fence = self.fences[s];
    }

    /// Waits for the fence of slot `0` or `1` to signal.
    pub fn wait_slot(&self, slot: usize) -> Result<(), String> {
        let f = self.fences[slot & 1];
        // SAFETY: `f` is a valid fence that was submitted to `self.queue`.
        unsafe {
            self.device
                .wait_for_fences(&[f], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences failed: {e}"))
        }
    }

    /// Ends recording and submits `self.cmd_buf` with `self.fence` without waiting.
    pub fn submit_async(&self) -> Result<(), String> {
        self.submit_async_semaphores(None, None)
    }

    /// Ends recording and submits `self.cmd_buf` with optional external wait
    /// (at `COMPUTE_SHADER | TRANSFER`) and signal binary semaphores, without blocking CPU.
    pub fn submit_async_semaphores(
        &self,
        wait_sem: Option<vk::Semaphore>,
        signal_sem: Option<vk::Semaphore>,
    ) -> Result<(), String> {
        // SAFETY: `self.cmd_buf` is in recording state and `self.fence`/semaphores are valid.
        unsafe {
            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e}"))?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("vkResetFences failed: {e}"))?;
            let bufs = [self.cmd_buf];
            let wait_arr = wait_sem.map(|s| [s]);
            let wait_stages =
                [vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER];
            let signal_arr = signal_sem.map(|s| [s]);
            let mut submit_info = vk::SubmitInfo::default().command_buffers(&bufs);
            if let Some(ref ws) = wait_arr {
                submit_info = submit_info.wait_semaphores(ws).wait_dst_stage_mask(&wait_stages);
            }
            if let Some(ref ss) = signal_arr {
                submit_info = submit_info.signal_semaphores(ss);
            }
            self.device
                .queue_submit(self.queue, &[submit_info], self.fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e}"))
        }
    }

    /// Ends recording, submits `self.cmd_buf`, and waits on `self.fence`.
    pub fn submit_and_wait(&self) -> Result<(), String> {
        self.submit_async()?;
        // SAFETY: `self.fence` was just submitted in `submit_async`.
        unsafe {
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences failed: {e}"))
        }
    }

    /// Records a `vram_buf`-scoped barrier synchronizing transfer writes for
    /// subsequent fragment/compute shader reads and transfer operations without
    /// flushing unrelated image or attachment caches.
    pub fn cmd_vram_transfer_barrier(&self, vram_buf: &Buffer) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(vram_buf.handle)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `vram_buf` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Records a `vram_buf`-scoped barrier synchronizing compute writes (from
    /// `SyncRtToVram` / `SyncDepthToVram`) for subsequent fragment/compute/transfer
    /// accesses without stalling `COLOR_ATTACHMENT_OUTPUT`.
    pub fn cmd_vram_compute_write_barrier(&self, vram_buf: &Buffer) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(vram_buf.handle)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `vram_buf` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Emits a single combined pipeline barrier for batched buffer barriers and
    /// image layout transitions.
    pub fn cmd_sync_batch_barrier(
        &self,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        buf_barriers: &[vk::BufferMemoryBarrier<'_>],
        img_barriers: &[vk::ImageMemoryBarrier<'_>],
    ) {
        if buf_barriers.is_empty() && img_barriers.is_empty() {
            return;
        }
        // SAFETY: `self.cmd_buf` is recording outside a render pass and all handles are valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                buf_barriers,
                img_barriers,
            );
        }
    }

    /// Records a single combined barrier synchronizing compute writes to
    /// `depth_stage` for transfer read and transitioning `zb_img` into
    /// `TRANSFER_DST_OPTIMAL` for `vkCmdCopyBufferToImage`.
    pub fn cmd_depth_stage_to_transfer_and_image_barrier(
        &self,
        depth_stage: &Buffer,
        zb_img: &mut Image2D,
    ) {
        let buf_barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(depth_stage.handle)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        let (img_src_stage, img_src_access) = Self::layout_sync(zb_img.layout, false);
        let img_barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(img_src_access)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(zb_img.layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(zb_img.handle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: zb_img.aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and handles are valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER | img_src_stage,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &buf_barrier,
                &img_barrier,
            );
        }
        zb_img.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
    }

    /// Records a WAR barrier on `depth_stage` ensuring a prior transfer read
    /// completes before a subsequent `SyncVramToDepth` compute shader overwrites it.
    pub fn cmd_depth_stage_war_barrier(&self, depth_stage: &Buffer) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(depth_stage.handle)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `depth_stage` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Builds an `ImageMemoryBarrier` transitioning `img` to `new_layout` (or a
    /// same-layout barrier when `force_same_layout` is true) and returns
    /// `(src_stage, dst_stage, barrier)`.
    pub fn build_image_transition_barrier(
        img: &mut Image2D,
        new_layout: vk::ImageLayout,
        force_same_layout: bool,
    ) -> Option<(vk::PipelineStageFlags, vk::PipelineStageFlags, vk::ImageMemoryBarrier<'static>)>
    {
        if img.layout == new_layout && !force_same_layout {
            return None;
        }
        let (src_stage, src_access) = Self::layout_sync(img.layout, false);
        let (dst_stage, dst_access) = Self::layout_sync(new_layout, true);
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .old_layout(img.layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.handle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: img.aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        img.layout = new_layout;
        Some((src_stage, dst_stage, barrier))
    }

    /// Records a targeted buffer barrier synchronizing compute writes to `buffer`
    /// for subsequent compute shader reads or transfer copies (without stalling
    /// graphics color/depth attachment pipelines).
    pub fn cmd_compute_buffer_read_barrier(&self, buffer: vk::Buffer, size: u64) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(0)
            .size(size)];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `buffer` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Records a targeted buffer barrier making compute writes to `buffer`
    /// visible to subsequent host reads after fence completion.
    pub fn cmd_compute_to_host_barrier(&self, buffer: vk::Buffer, size: u64) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(0)
            .size(size)];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `buffer` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Records a targeted WAR barrier on `vram_buf` ensuring prior fragment/compute
    /// shader reads from VRAM complete before subsequent transfer or compute writes
    /// overwrite `vram_buf` (without flushing color or depth attachment caches).
    pub fn cmd_vram_war_barrier(&self, vram_buf: &Buffer) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(vram_buf.handle)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: `self.cmd_buf` is in recording state outside a render pass and `vram_buf` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Records a memory barrier synchronizing all transfer/compute/graphics stages.
    pub fn cmd_full_barrier(&self) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
            )];
        // SAFETY: `self.cmd_buf` is in recording state outside a render pass.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Maps an image layout to tight `(PipelineStageFlags, AccessFlags)` for either
    /// the source (`is_dst == false`) or destination (`is_dst == true`) of a barrier.
    fn layout_sync(
        layout: vk::ImageLayout,
        is_dst: bool,
    ) -> (vk::PipelineStageFlags, vk::AccessFlags) {
        match layout {
            vk::ImageLayout::UNDEFINED => {
                if is_dst {
                    (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::empty())
                } else {
                    (vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty())
                }
            }
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                if is_dst {
                    vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                } else {
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                },
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                if is_dst {
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                } else {
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                },
            ),
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                if is_dst {
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE
                } else {
                    vk::AccessFlags::SHADER_WRITE
                },
            ),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                if is_dst { vk::AccessFlags::SHADER_READ } else { vk::AccessFlags::empty() },
            ),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => {
                (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE)
            }
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
                vk::PipelineStageFlags::TRANSFER,
                if is_dst { vk::AccessFlags::TRANSFER_READ } else { vk::AccessFlags::empty() },
            ),
            _ => (
                vk::PipelineStageFlags::ALL_COMMANDS,
                if is_dst {
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                } else {
                    vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                },
            ),
        }
    }

    /// Transitions `img` from its tracked layout to `new_layout` using layout-specific
    /// pipeline stages and access masks.
    pub fn cmd_transition_image(&self, img: &mut Image2D, new_layout: vk::ImageLayout) {
        if img.layout == new_layout {
            return;
        }
        let (src_stage, src_access) = Self::layout_sync(img.layout, false);
        let (dst_stage, dst_access) = Self::layout_sync(new_layout, true);
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .old_layout(img.layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.handle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: img.aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `img` is valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
        }
        img.layout = new_layout;
    }

    /// Emits a single combined pipeline barrier for up to three render-pass image
    /// transitions (`src_rt`, `rt`, `zb`) plus any same-layout color/depth attachment
    /// hazard flags collected in `batch`.
    pub fn cmd_flush_render_pass_barriers(&self, batch: &RenderPassBarrierBatch) {
        if batch.img_count == 0 && batch.mem_src.is_empty() {
            return;
        }
        let mem = [vk::MemoryBarrier::default()
            .src_access_mask(batch.mem_src)
            .dst_access_mask(batch.mem_dst)];
        let mem_slice: &[vk::MemoryBarrier<'_>] = if batch.mem_src.is_empty() { &[] } else { &mem };
        // SAFETY: `self.cmd_buf` is recording outside a render pass and all image handles are valid.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                batch.src_stage,
                batch.dst_stage,
                vk::DependencyFlags::empty(),
                mem_slice,
                &[],
                &batch.img_barriers[..batch.img_count],
            );
        }
    }

    /// Clears a color image (in `TRANSFER_DST_OPTIMAL`) to RGBA zero.
    pub fn cmd_clear_color_image(&self, img: &mut Image2D) {
        self.cmd_transition_image(img, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let clear = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] };
        let range = [vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        }];
        // SAFETY: `img` is in `TRANSFER_DST_OPTIMAL` and `self.cmd_buf` is recording.
        unsafe {
            self.device.cmd_clear_color_image(
                self.cmd_buf,
                img.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear,
                &range,
            );
        }
    }

    /// Clears a depth image (in `TRANSFER_DST_OPTIMAL`) to `0.0` (PS2 farthest Z).
    pub fn cmd_clear_depth_image(&self, img: &mut Image2D) {
        self.cmd_transition_image(img, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let clear = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
        let range = [vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        }];
        // SAFETY: `img` is in `TRANSFER_DST_OPTIMAL` and `self.cmd_buf` is recording.
        unsafe {
            self.device.cmd_clear_depth_stencil_image(
                self.cmd_buf,
                img.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear,
                &range,
            );
        }
    }

    /// Frees a descriptor set back to `desc_pool`.
    pub fn free_descriptor_set(&self, set: vk::DescriptorSet) {
        if set == vk::DescriptorSet::null() {
            return;
        }
        let sets = [set];
        // SAFETY: `desc_pool` was created with `FREE_DESCRIPTOR_SET` and caller ensures GPU idle.
        let _ = unsafe { self.device.free_descriptor_sets(self.desc_pool, &sets) };
    }

    /// Copies a tightly packed linear `D32_SFLOAT` buffer into a depth image.
    pub fn cmd_copy_buffer_to_depth_image(
        &self,
        src: &Buffer,
        dst: &mut Image2D,
        width: u32,
        height: u32,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        self.cmd_transition_image(dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let region = [vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: width,
            buffer_image_height: height,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D { width, height, depth: 1 },
        }];
        // SAFETY: `src` holds at least `width * height * 4` bytes and `dst` is in `TRANSFER_DST_OPTIMAL`.
        unsafe {
            self.device.cmd_copy_buffer_to_image(
                self.cmd_buf,
                src.handle,
                dst.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
        }
    }

    /// Records a buffer-to-buffer copy of `size` bytes.
    pub fn cmd_copy_buffer(&self, src: &Buffer, dst: &Buffer, size: u64) {
        self.cmd_copy_buffer_raw(src.handle, dst.handle, size);
    }

    /// Records a buffer-to-buffer copy of `size` bytes between raw handles.
    pub fn cmd_copy_buffer_raw(&self, src: vk::Buffer, dst: vk::Buffer, size: u64) {
        if size == 0 {
            return;
        }
        let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size }];
        // SAFETY: `src` and `dst` are valid and caller ensures `size` fits in both.
        unsafe { self.device.cmd_copy_buffer(self.cmd_buf, src, dst, &region) };
    }

    /// Acquires ownership of a shared external buffer from `VK_QUEUE_FAMILY_EXTERNAL`
    /// before writing into it via compute shader (`SHADER_WRITE`).
    #[cfg(unix)]
    pub fn cmd_acquire_from_external_compute(&self, handle: vk::Buffer, size: u64) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .dst_queue_family_index(self.queue_family)
            .buffer(handle)
            .offset(0)
            .size(size)];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `handle` was released to external.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Releases ownership of a shared external buffer to `VK_QUEUE_FAMILY_EXTERNAL`
    /// after compute shader writes complete.
    #[cfg(unix)]
    pub fn cmd_release_to_external_compute(&self, handle: vk::Buffer, size: u64) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .src_queue_family_index(self.queue_family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .buffer(handle)
            .offset(0)
            .size(size)];
        // SAFETY: `self.cmd_buf` is recording outside a render pass and `handle` is external memory.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Records one or more buffer-to-buffer copy regions.
    pub fn cmd_copy_buffer_regions(&self, src: &Buffer, dst: &Buffer, regions: &[vk::BufferCopy]) {
        if regions.is_empty() {
            return;
        }
        // SAFETY: `src` and `dst` are valid and caller ensures each region fits in both.
        unsafe { self.device.cmd_copy_buffer(self.cmd_buf, src.handle, dst.handle, regions) };
    }

    /// Dispatches a compute shader with push constants.
    pub fn cmd_dispatch_compute(
        &self,
        cp: &ComputePipeline,
        set: vk::DescriptorSet,
        push: &[u8],
        gx: u32,
        gy: u32,
    ) {
        self.cmd_dispatch_compute_raw(cp.pipeline, cp.layout, set, push, gx, gy);
    }

    /// Dispatches one variant of a specialized compute pipeline set.
    pub fn cmd_dispatch_compute_variant<const N: usize>(
        &self,
        cp: &ComputePipelineVariants<N>,
        variant: usize,
        set: vk::DescriptorSet,
        push: &[u8],
        gx: u32,
        gy: u32,
    ) {
        self.cmd_dispatch_compute_raw(cp.pipelines[variant], cp.layout, set, push, gx, gy);
    }

    fn cmd_dispatch_compute_raw(
        &self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        set: vk::DescriptorSet,
        push: &[u8],
        gx: u32,
        gy: u32,
    ) {
        // SAFETY: `self.cmd_buf` is recording outside a render pass; `pipeline`, `layout`, and `set` match.
        unsafe {
            self.device.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set],
                &[],
            );
            if !push.is_empty() {
                self.device.cmd_push_constants(
                    self.cmd_buf,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            self.device.cmd_dispatch(self.cmd_buf, gx, gy, 1);
        }
    }

    /// Begins the graphics render pass on `fb` with viewport `(width, height)` and
    /// tile load/store region `render_area`, binding both descriptor set 0 (`set`)
    /// and descriptor set 1 (`tex_ds`).
    #[allow(clippy::too_many_arguments)]
    pub fn cmd_begin_render_pass(
        &self,
        gfx: &GraphicsPipelines,
        fb: vk::Framebuffer,
        width: u32,
        height: u32,
        render_area: vk::Rect2D,
        set: vk::DescriptorSet,
        tex_ds: vk::DescriptorSet,
        idx_buf: &Buffer,
        push_vert: &[u8; 16],
    ) {
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(gfx.render_pass)
            .framebuffer(fb)
            .render_area(render_area);
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        // SAFETY: `fb` attachments are in COLOR_ATTACHMENT_OPTIMAL and DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
        unsafe {
            self.device.cmd_begin_render_pass(self.cmd_buf, &info, vk::SubpassContents::INLINE);
            self.device.cmd_set_viewport(self.cmd_buf, 0, &vp);
            self.device.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::GRAPHICS,
                gfx.layout,
                0,
                &[set, tex_ds],
                &[],
            );
            self.device.cmd_push_constants(
                self.cmd_buf,
                gfx.layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                push_vert,
            );
            self.device.cmd_bind_index_buffer(
                self.cmd_buf,
                idx_buf.handle,
                0,
                vk::IndexType::UINT32,
            );
        }
    }

    /// Issues one graphics draw run inside an active render pass, skipping
    /// redundant pipeline, texture descriptor set, dynamic depth/blend/mask,
    /// scissor, blend-constant, and `invert_ate` push-constant binds when
    /// unchanged since the previous draw.
    #[allow(clippy::too_many_arguments)]
    pub fn cmd_draw_run_cached(
        &self,
        gfx: &GraphicsPipelines,
        state: &mut RenderPassState,
        pipe: vk::Pipeline,
        key: PipelineKey,
        tex_ds: Option<vk::DescriptorSet>,
        scissor: vk::Rect2D,
        blend_fix: f32,
        invert_ate: u32,
        first_index: u32,
        index_count: u32,
    ) {
        // SAFETY: Active render pass is compatible with `pipe`, enabled dynamic states
        // match `self.eds1`/`self.eds3`, and the index buffer covers the range.
        unsafe {
            if state.pipe != pipe {
                self.device.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::GRAPHICS, pipe);
                state.pipe = pipe;
            }
            if let Some(ds) = tex_ds
                && state.tex_ds != ds
            {
                self.device.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::GRAPHICS,
                    gfx.layout,
                    1,
                    &[ds],
                    &[],
                );
                state.tex_ds = ds;
            }
            if let Some(eds1) = &self.eds1 {
                if state.depth_write != Some(key.depth_write) {
                    eds1.cmd_set_depth_write_enable(self.cmd_buf, key.depth_write);
                    state.depth_write = Some(key.depth_write);
                }
                if state.ztst != Some(key.ztst) {
                    eds1.cmd_set_depth_compare_op(self.cmd_buf, ztst_to_compare_op(key.ztst));
                    state.ztst = Some(key.ztst);
                }
            }
            if let Some(eds3) = &self.eds3 {
                let blend_on = key.blend_kind != 0;
                if state.blend_enable != Some(blend_on) {
                    eds3.cmd_set_color_blend_enable(self.cmd_buf, 0, &[vk::Bool32::from(blend_on)]);
                    state.blend_enable = Some(blend_on);
                }
                let want_eq =
                    if blend_on { key.blend_kind } else { state.blend_eq_kind.unwrap_or(1) };
                if state.blend_eq_kind != Some(want_eq) {
                    eds3.cmd_set_color_blend_equation(
                        self.cmd_buf,
                        0,
                        &[build_blend_equation_ext(want_eq)],
                    );
                    state.blend_eq_kind = Some(want_eq);
                }
                let mask = key.color_mask & 0x0F;
                if state.color_mask != Some(mask) {
                    eds3.cmd_set_color_write_mask(
                        self.cmd_buf,
                        0,
                        &[vk::ColorComponentFlags::from_raw(u32::from(mask))],
                    );
                    state.color_mask = Some(mask);
                }
            }
            if state.scissor != Some(scissor) {
                self.device.cmd_set_scissor(self.cmd_buf, 0, &[scissor]);
                state.scissor = Some(scissor);
            }
            let fix_bits = blend_fix.to_bits();
            if state.blend_fix_bits != Some(fix_bits) {
                let c = [blend_fix, blend_fix, blend_fix, blend_fix];
                self.device.cmd_set_blend_constants(self.cmd_buf, &c);
                state.blend_fix_bits = Some(fix_bits);
            }
            if state.invert_ate != invert_ate {
                self.device.cmd_push_constants(
                    self.cmd_buf,
                    gfx.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    12,
                    &invert_ate.to_le_bytes(),
                );
                state.invert_ate = invert_ate;
            }
            self.device.cmd_draw_indexed(self.cmd_buf, index_count, 1, first_index, 0, 0);
        }
    }

    /// Ends the active render pass.
    pub fn cmd_end_render_pass(&self) {
        // SAFETY: A render pass is currently active on `self.cmd_buf`.
        unsafe { self.device.cmd_end_render_pass(self.cmd_buf) };
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        // A list still has memory of it.
        if self.lent.get() > 0 {
            return;
        }
        // SAFETY: All child pipelines, buffers, images, and framebuffers are destroyed by
        // `VulkanGsBackend::drop` before `VkContext` is dropped.
        unsafe {
            let _ = self.device.device_wait_idle();
            if self.pipeline_cache != vk::PipelineCache::null() {
                if self.pipeline_cache_dirty.load(Ordering::Relaxed)
                    && let Ok(bytes) = self.device.get_pipeline_cache_data(self.pipeline_cache)
                    && !bytes.is_empty()
                {
                    save_pipeline_cache_bytes(&bytes);
                }
                self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            for f in self.fences {
                self.device.destroy_fence(f, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Maximum on-disk Vulkan pipeline cache size accepted when loading (64 MiB).
const MAX_PIPELINE_CACHE_BYTES: u64 = 64 * 1024 * 1024;

fn pipeline_cache_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("ps2emu").join("vk-pipeline-cache-v1.bin"));
    }
    #[cfg(target_os = "android")]
    if let Ok(tmp) = std::env::var("TMPDIR")
        && !tmp.is_empty()
    {
        return Some(PathBuf::from(tmp).join("ps2emu").join("vk-pipeline-cache-v1.bin"));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        #[cfg(target_os = "macos")]
        return Some(
            PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("ps2emu")
                .join("vk-pipeline-cache-v1.bin"),
        );
        #[cfg(not(target_os = "macos"))]
        return Some(
            PathBuf::from(home).join(".cache").join("ps2emu").join("vk-pipeline-cache-v1.bin"),
        );
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        return Some(PathBuf::from(local).join("ps2emu").join("vk-pipeline-cache-v1.bin"));
    }
    None
}

fn load_pipeline_cache_bytes() -> Vec<u8> {
    let Some(path) = pipeline_cache_path() else {
        return Vec::new();
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return Vec::new();
    };
    if meta.len() == 0 || meta.len() > MAX_PIPELINE_CACHE_BYTES {
        return Vec::new();
    }
    std::fs::read(&path).unwrap_or_default()
}

fn save_pipeline_cache_bytes(bytes: &[u8]) {
    let Some(path) = pipeline_cache_path() else {
        return;
    };
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    if std::fs::write(&tmp, bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

#[inline]
const fn shader_variant_specs(variant: u8) -> [u32; 3] {
    match variant {
        1 => [1, 0, 0],  // untextured, Early-Z, no fog/form
        2 => [1, 1, 1],  // untextured, discard + fog/form
        3 => [2, 0, 0],  // cached sampler2D, Early-Z, no fog/form
        4 => [2, 0, 1],  // cached sampler2D, Early-Z, fog/form
        5 => [2, 1, 0],  // cached sampler2D, discard, no fog/form
        6 => [2, 1, 1],  // cached sampler2D, discard + fog/form
        7 => [3, 0, 1],  // software vram, Early-Z, fog/form
        8 => [3, 1, 1],  // software vram, discard + fog/form
        9 => [4, 0, 1],  // direct rt_tex sampler2D, Early-Z, fog/form
        10 => [4, 1, 1], // direct rt_tex sampler2D, discard + fog/form
        _ => [0, 1, 1],  // generic
    }
}

#[inline]
const fn ztst_to_compare_op(ztst: u8) -> vk::CompareOp {
    match ztst {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::ALWAYS,
        2 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::GREATER,
    }
}

/// Maps `PipelineKey::blend_kind` (`1..=35`) to `(src_color, dst_color, color_op)`
/// covering all standard PS2 `((A - B) * C) >> 7 + D` blend equations.
#[inline]
const fn blend_factors(blend_kind: u8) -> (vk::BlendFactor, vk::BlendFactor, vk::BlendOp) {
    match blend_kind {
        // 1: Cs*As + Cd*(1-As)
        1 => (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD),
        // 2: Cs*As + Cd
        2 => (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE, vk::BlendOp::ADD),
        // 3: Cd - Cs*As
        3 => (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE, vk::BlendOp::REVERSE_SUBTRACT),
        // 4: Cs*FIX + Cd*(1-FIX)
        4 => (
            vk::BlendFactor::CONSTANT_ALPHA,
            vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
            vk::BlendOp::ADD,
        ),
        // 5: Cs*FIX + Cd
        5 => (vk::BlendFactor::CONSTANT_ALPHA, vk::BlendFactor::ONE, vk::BlendOp::ADD),
        // 6: Cs*Ad + Cd*(1-Ad)
        6 => (vk::BlendFactor::DST_ALPHA, vk::BlendFactor::ONE_MINUS_DST_ALPHA, vk::BlendOp::ADD),
        // 7: Cd (keep destination color)
        7 => (vk::BlendFactor::ZERO, vk::BlendFactor::ONE, vk::BlendOp::ADD),
        // 8: 0 (black)
        8 => (vk::BlendFactor::ZERO, vk::BlendFactor::ZERO, vk::BlendOp::ADD),
        // 9: Cd - Cs*FIX
        9 => (vk::BlendFactor::CONSTANT_ALPHA, vk::BlendFactor::ONE, vk::BlendOp::REVERSE_SUBTRACT),
        // 10: Cs*Ad + Cd
        10 => (vk::BlendFactor::DST_ALPHA, vk::BlendFactor::ONE, vk::BlendOp::ADD),
        // 11: Cd*As + Cs*(1-As)
        11 => (vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendFactor::SRC_ALPHA, vk::BlendOp::ADD),
        // 12: Cs*As
        12 => (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ZERO, vk::BlendOp::ADD),
        // 13: Cs*FIX
        13 => (vk::BlendFactor::CONSTANT_ALPHA, vk::BlendFactor::ZERO, vk::BlendOp::ADD),
        // 14: Cd*(1-As)
        14 => (vk::BlendFactor::ZERO, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD),
        // 15: Cd*(1-FIX)
        15 => (vk::BlendFactor::ZERO, vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA, vk::BlendOp::ADD),
        // 16: Cd*As
        16 => (vk::BlendFactor::ZERO, vk::BlendFactor::SRC_ALPHA, vk::BlendOp::ADD),
        // 17: Cd*FIX
        17 => (vk::BlendFactor::ZERO, vk::BlendFactor::CONSTANT_ALPHA, vk::BlendOp::ADD),
        // 18: Cs + Cd*As
        18 => (vk::BlendFactor::ONE, vk::BlendFactor::SRC_ALPHA, vk::BlendOp::ADD),
        // 19: Cs + Cd*FIX
        19 => (vk::BlendFactor::ONE, vk::BlendFactor::CONSTANT_ALPHA, vk::BlendOp::ADD),
        // 20: (Cs - Cd)*As
        20 => (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::SRC_ALPHA, vk::BlendOp::SUBTRACT),
        // 21: (Cd - Cs)*As
        21 => {
            (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::SRC_ALPHA, vk::BlendOp::REVERSE_SUBTRACT)
        }
        // 22: Cd - Cs*Ad
        22 => (vk::BlendFactor::DST_ALPHA, vk::BlendFactor::ONE, vk::BlendOp::REVERSE_SUBTRACT),
        // 23: Cd*(1-Ad)
        23 => (vk::BlendFactor::ZERO, vk::BlendFactor::ONE_MINUS_DST_ALPHA, vk::BlendOp::ADD),
        // 24: Cs*Ad
        24 => (vk::BlendFactor::DST_ALPHA, vk::BlendFactor::ZERO, vk::BlendOp::ADD),
        // 25: Cd*Ad
        25 => (vk::BlendFactor::ZERO, vk::BlendFactor::DST_ALPHA, vk::BlendOp::ADD),
        // 26: Cs + Cd*Ad
        26 => (vk::BlendFactor::ONE, vk::BlendFactor::DST_ALPHA, vk::BlendOp::ADD),
        // 27: Cd*Ad + Cs*(1-Ad)
        27 => (vk::BlendFactor::ONE_MINUS_DST_ALPHA, vk::BlendFactor::DST_ALPHA, vk::BlendOp::ADD),
        // 28: Cd*FIX + Cs*(1-FIX)
        28 => (
            vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
            vk::BlendFactor::CONSTANT_ALPHA,
            vk::BlendOp::ADD,
        ),
        // 29: Cs + Cd, with Cs multiplied by As or FIX in the shader
        29 => (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::ADD),
        // 30: Cd - Cs, with Cs multiplied by As or FIX in the shader
        30 => (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::REVERSE_SUBTRACT),
        // 31: Cd + Cd*C, with C as the source color
        31 => (vk::BlendFactor::DST_COLOR, vk::BlendFactor::ONE, vk::BlendOp::ADD),
        // 32: Cs - Cd*As, with Cs from the shader
        32 => (vk::BlendFactor::ONE, vk::BlendFactor::SRC_ALPHA, vk::BlendOp::SUBTRACT),
        // 33: Cs - Cd*constant, with Cs from the shader
        33 => (vk::BlendFactor::ONE, vk::BlendFactor::CONSTANT_ALPHA, vk::BlendOp::SUBTRACT),
        // 34: Cs + Cd*(1-As), with Cs multiplied by As in the shader
        34 => (vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD),
        // 35: Cs + Cd*(1-FIX), with Cs multiplied by FIX in the shader
        35 => (vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA, vk::BlendOp::ADD),
        // Fallback: standard src-alpha lerp
        _ => (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD),
    }
}

/// The factor for source alpha: with `C = As` the shader gives `As / 128`, and
/// the blend constant `128 / 255` turns it into the alpha to store.
#[inline]
const fn src_alpha_factor(blend_kind: u8) -> vk::BlendFactor {
    if matches!(blend_kind, 1..=3 | 11 | 12 | 14 | 16 | 18 | 20 | 21 | 32 | 34) {
        vk::BlendFactor::CONSTANT_ALPHA
    } else {
        vk::BlendFactor::ONE
    }
}

/// Maps `PipelineKey::blend_kind` to a static Vulkan color blend attachment state.
fn build_blend_attachment(
    blend_kind: u8,
    write_mask: vk::ColorComponentFlags,
) -> vk::PipelineColorBlendAttachmentState {
    if blend_kind == 0 {
        return vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(write_mask);
    }
    let (src_c, dst_c, op_c) = blend_factors(blend_kind);
    vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(src_c)
        .dst_color_blend_factor(dst_c)
        .color_blend_op(op_c)
        .src_alpha_blend_factor(src_alpha_factor(blend_kind))
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(write_mask)
}

/// Maps `PipelineKey::blend_kind` to a dynamic `VK_EXT_extended_dynamic_state3`
/// color blend equation matching [`build_blend_attachment`].
#[inline]
fn build_blend_equation_ext(blend_kind: u8) -> vk::ColorBlendEquationEXT {
    let (src_c, dst_c, op_c) = blend_factors(blend_kind);
    vk::ColorBlendEquationEXT::default()
        .src_color_blend_factor(src_c)
        .dst_color_blend_factor(dst_c)
        .color_blend_op(op_c)
        .src_alpha_blend_factor(src_alpha_factor(blend_kind))
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD)
}

/// Copies little-endian bytes from `src` into a write-only GPU staging slice
/// `dst` (`dst.len() * 4 == src.len()`), using non-temporal streaming stores
/// (`MOVNTDQ`) on x86_64 when `non_temporal` is true and the transfer is large
/// enough to avoid Read-For-Ownership DRAM traffic and L2/L3 cache pollution on
/// unified-memory iGPUs. Callers using `non_temporal = true` must call
/// [`fence_staging_writes`] before handing the buffer to the GPU.
#[inline]
pub(crate) fn copy_bytes_to_staging_words(dst: &mut [u32], src: &[u8], non_temporal: bool) {
    let byte_len = std::mem::size_of_val(dst);
    debug_assert_eq!(byte_len, src.len());
    #[cfg(target_arch = "x86_64")]
    if non_temporal && byte_len >= 256 {
        use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_stream_si128};
        let mut d = dst.as_mut_ptr().cast::<u8>();
        let mut s = src.as_ptr();
        let mut rem = byte_len;
        let misalign = (d as usize) & 15;
        if misalign != 0 {
            let head = (16 - misalign).min(rem);
            // SAFETY: `d` and `s` are valid for `rem >= head` bytes and do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(s, d, head);
                d = d.add(head);
                s = s.add(head);
            }
            rem -= head;
        }
        while rem >= 64 {
            // SAFETY: `d` is 16-byte aligned and valid for 64 bytes; `s` is valid for 64 bytes;
            // SSE2 (`_mm_loadu_si128` / `_mm_stream_si128`) is baseline on x86_64.
            unsafe {
                let v0 = _mm_loadu_si128(s.cast::<__m128i>());
                let v1 = _mm_loadu_si128(s.add(16).cast::<__m128i>());
                let v2 = _mm_loadu_si128(s.add(32).cast::<__m128i>());
                let v3 = _mm_loadu_si128(s.add(48).cast::<__m128i>());
                _mm_stream_si128(d.cast::<__m128i>(), v0);
                _mm_stream_si128(d.add(16).cast::<__m128i>(), v1);
                _mm_stream_si128(d.add(32).cast::<__m128i>(), v2);
                _mm_stream_si128(d.add(48).cast::<__m128i>(), v3);
                d = d.add(64);
                s = s.add(64);
            }
            rem -= 64;
        }
        while rem >= 16 {
            // SAFETY: `d` is 16-byte aligned and valid for 16 bytes; `s` is valid for 16 bytes.
            unsafe {
                let v = _mm_loadu_si128(s.cast::<__m128i>());
                _mm_stream_si128(d.cast::<__m128i>(), v);
                d = d.add(16);
                s = s.add(16);
            }
            rem -= 16;
        }
        if rem > 0 {
            // SAFETY: `d` and `s` are valid for `rem` bytes and do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(s, d, rem);
            }
        }
        return;
    }
    let _ = non_temporal;
    // SAFETY: `dst` and `src` have equal byte length `byte_len` and do not overlap;
    // little-endian host layout matches `u32::from_le_bytes`.
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), byte_len);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (to, from) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
            *to = u32::from_le_bytes(*from);
        }
    }
}

/// Orders prior non-temporal streaming writes from [`copy_bytes_to_staging_words`]
/// globally visible before Vulkan queue submission.
#[inline]
pub(crate) fn fence_staging_writes() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` is a baseline SSE instruction with no memory preconditions.
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
}

/// Fast 64-bit hash over a slice of `u32` CLUT entries, using ARM64 hardware
/// CRC32C (`__crc32cd`) when supported and falling back to 4-way unrolled 64-bit
/// FNV-1a otherwise. Used strictly for in-memory CLUT/texture-cache deduplication.
#[inline]
pub(crate) fn hash_u32_words(words: &[u32]) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: Runtime feature check confirmed ARMv8 CRC32 support.
            return unsafe { hash_u32_words_a64_crc(words) };
        }
    }
    hash_u32_words_fnv(words)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn hash_u32_words_a64_crc(words: &[u32]) -> u64 {
    use core::arch::aarch64::{__crc32cd, __crc32cw};
    let mut h0 = 0xCBF2_9CE4u32;
    let mut h1 = 0x8422_2325u32;
    let (chunks, rem) = words.as_chunks::<4>();
    for c in chunks {
        let a = u64::from(c[0]) | (u64::from(c[1]) << 32);
        let b = u64::from(c[2]) | (u64::from(c[3]) << 32);
        h0 = __crc32cd(h0, a);
        h1 = __crc32cd(h1, b);
    }
    for &w in rem {
        h0 = __crc32cw(h0, w);
    }
    u64::from(h0) | (u64::from(h1) << 32)
}

#[inline]
fn hash_u32_words_fnv(words: &[u32]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h0 = 0xCBF2_9CE4_8422_2325u64;
    let mut h1 = 0x8422_2325_CBF2_9CE4u64;
    let mut h2 = 0x9E37_79B9_7F4A_7C15u64;
    let mut h3 = 0xBF58_476D_1CE4_E5B9u64;
    let (chunks, rem) = words.as_chunks::<8>();
    for chunk in chunks {
        let a = u64::from(chunk[0]) | (u64::from(chunk[1]) << 32);
        let b = u64::from(chunk[2]) | (u64::from(chunk[3]) << 32);
        let c = u64::from(chunk[4]) | (u64::from(chunk[5]) << 32);
        let d = u64::from(chunk[6]) | (u64::from(chunk[7]) << 32);
        h0 = (h0 ^ a).wrapping_mul(PRIME);
        h1 = (h1 ^ b).wrapping_mul(PRIME);
        h2 = (h2 ^ c).wrapping_mul(PRIME);
        h3 = (h3 ^ d).wrapping_mul(PRIME);
    }
    for &w in rem {
        h0 = (h0 ^ u64::from(w)).wrapping_mul(PRIME);
    }
    ((h0 ^ h1.rotate_left(17)).wrapping_mul(PRIME))
        ^ ((h2 ^ h3.rotate_left(31)).wrapping_mul(PRIME))
}
