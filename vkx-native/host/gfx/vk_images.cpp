#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <utility>

#include "diag/diag.h"
#include "gfx/d3d12_xs_internal.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/gfx_auditor.h"
#include "gfx/rt_pool_plan.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_init_internal.h"
#include "gfx/xg_layout.h"
#include "mem/xmem.h"

namespace host::gfx {

namespace {
thread_local const std::vector<PreencodedImageDescriptor>* g_tls_preencoded_descs = nullptr;

GfxAuditor::TextureInfo auditor_texture_info(const Image& img) noexcept {
    GfxAuditor::TextureInfo t{};
    t.image_id = img.image_id;
    t.gpu_va = img.guest_va;
    t.guest_bytes = img.guest_bytes;
    t.width = img.width;
    t.height = img.height;
    t.mips = img.mips;
    t.first_mip = img.first_mip;
    t.total_mips = img.xg_desc.mip_levels ? uint32_t(img.xg_desc.mip_levels) : (img.first_mip + img.mips);
    t.dxgi_fmt = img.dxgi_format;
    t.streamed = img.memory_class == memory::MemClass::Streamed || img.streamed_managed ||
                 img.contents_from_guest.load(std::memory_order_relaxed);
    return t;
}
} // namespace

ScopedPreencodedImageDescriptors::ScopedPreencodedImageDescriptors(
    const std::vector<PreencodedImageDescriptor>* entries) noexcept
    : prev_(g_tls_preencoded_descs) {
    g_tls_preencoded_descs = entries;
}

ScopedPreencodedImageDescriptors::~ScopedPreencodedImageDescriptors() noexcept {
    g_tls_preencoded_descs = prev_;
}

// ---------------------------------------------------------------- host objects
std::atomic<int64_t> g_live_images{0};
std::atomic<int64_t> g_image_bytes{0}; // logical image bytes (dedicated + slab-suballocated)
std::atomic<int64_t> g_dedicated_allocs{0};
std::atomic<int64_t> g_dedicated_bytes{0};
std::atomic<int64_t> g_rt_pool_contig{0};
std::atomic<int64_t> g_rt_pool_logical_bytes{0};
int64_t live_image_count() noexcept {
    return g_live_images.load();
}
VkDeviceContext::ImageMemoryStats
VkDeviceContext::image_memory_stats(std::unordered_set<uint64_t>* out_guest_ids) const noexcept {
    ImageMemoryStats s{};
    s.live = uint64_t(std::max<int64_t>(0, g_live_images.load(std::memory_order_relaxed)));
    s.live_bytes = uint64_t(std::max<int64_t>(0, g_image_bytes.load(std::memory_order_relaxed)));
    s.dedicated_allocs = uint64_t(std::max<int64_t>(0, g_dedicated_allocs.load(std::memory_order_relaxed)));
    s.dedicated_bytes = uint64_t(std::max<int64_t>(0, g_dedicated_bytes.load(std::memory_order_relaxed)));
    if (gpu_memory_ready_) {
        const memory::ImageHeap::Stats hs = gpu_memory_.images().stats();
        s.slab_count = hs.blocks;
        s.slab_alloc_bytes = hs.block_bytes;
        s.slab_used_bytes = hs.used_bytes;
    }
    s.rt_pool_contig = uint64_t(std::max<int64_t>(0, g_rt_pool_contig.load(std::memory_order_relaxed)));
    s.rt_pool_sparse = 0;
    s.rt_pool_logical_bytes = uint64_t(std::max<int64_t>(0, g_rt_pool_logical_bytes.load(std::memory_order_relaxed)));
    s.rt_pool_backing_bytes = rt_pool_backing_bytes_.load(std::memory_order_relaxed) +
                              placed_alias_backing_bytes_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(alias_.mutex);
        alias_.placed_intervals.for_each([&](const Image* im) {
            ++s.placed;
            s.placed_bytes += im->memory_bytes;
            if (im->contents_from_guest) {
                ++s.guest;
                s.guest_bytes += im->memory_bytes;
                if (out_guest_ids && im->image_id)
                    out_guest_ids->insert(im->image_id);
            } else {
                ++s.placed_rt;
                s.placed_rt_bytes += im->memory_bytes;
            }
            if (im->aliased.load(std::memory_order_relaxed)) {
                ++s.aliased;
                s.aliased_bytes += im->memory_bytes;
                if (!im->rt_pool_planned) { // pooled images share planned memory; these each hold their own
                    ++s.aliased_own;
                    s.aliased_own_bytes += im->memory_bytes;
                }
            }
        });
    }
    if (gpu_memory_ready_) {
        const memory::CardMemory::HeapSample h = gpu_memory_.card().device_heap();
        s.heap_usage_bytes = h.usage;
        s.heap_budget_bytes = h.budget;
    }
    return s;
}

RtPoolBacking::~RtPoolBacking() {
    if (ctx && memory) {
        ctx->free_rt_pool_backing(memory, bytes, is_placed_alias_group);
        memory = VK_NULL_HANDLE;
    }
}

void RtPoolBacking::add_member(Image* img) {
    if (!img || !img->memory_bytes)
        return;
    host::os::CheckedLockGuard lock(members_mutex_);
    members_.insert(img->memory_offset, img->memory_bytes, img);
}

void RtPoolBacking::remove_member(Image* img) noexcept {
    if (!img)
        return;
    host::os::CheckedLockGuard lock(members_mutex_);
    members_.erase(img->memory_offset, img);
}

void RtPooledBuffer::last_release() noexcept {
    ctx->retire_pooled_buffer(this);
}

RtPooledBuffer::~RtPooledBuffer() {
    if (ctx && buffer) {
        vkDestroyBuffer(ctx->device(), buffer, nullptr);
        buffer = VK_NULL_HANDLE;
    }
    backing.reset();
}
Image::Image(VkDeviceContext* c) : ctx(c) {
    static std::atomic<uint64_t> next_image_id{1};
    image_id = next_image_id.fetch_add(1, std::memory_order_relaxed);
    g_live_images.fetch_add(1);
}
void Image::last_release() noexcept {
    ctx->retire_image(this);
}

Image::~Image() {
    if (!ctx)
        return;
    if (auto hook = ctx->test_seams_.image_destroy_hook.load(std::memory_order_acquire);
        __builtin_expect(hook != nullptr, 0))
        hook(image_id);
    g_live_images.fetch_sub(1);
    VkDevice dev = ctx->device();
    const bool track_fault = ctx->fault_history().enabled();
    const uint64_t tgen = 0;
    const QueueSnapshot qs = __builtin_expect(track_fault, 0) ? ctx->snapshot_queues() : QueueSnapshot{};
    ctx->unregister_placed(this);
    if (rt_pool_planned)
        ctx->unregister_pool_checking_image(this);
    if (exclusive_streamed_noted && guest_va && guest_bytes) {
        exclusive_streamed_noted = false;
        ctx->gpu_memory().unnote_exclusive_streamed_texture(guest_va, guest_bytes);
    }
    for (ImageView* v : views) {
        // Programs reach a view through its heap index without retaining the image, so the index is reused only
        // after the work already submitted has completed.
        const uint64_t sub = ctx->submitted_serial();
        auto release_slot = [&](uint32_t h) {
            if (h) {
                if (__builtin_expect(ctx->bindless_check_enabled(), 0))
                    ctx->bindless_on_handle_release(this, h);
                if (__builtin_expect(track_fault, 0))
                    ctx->fault_history().on_desc_release(h, sub, tgen, qs);
                if (__builtin_expect(GfxAuditor::audit_textures_enabled(), 0))
                    GfxAuditor::instance().on_bindless_release(image_id, h);
                ctx->descriptor_heaps().release_image(h, sub);
            }
        };
        release_slot(v->heap_sampled.load());
        release_slot(v->heap_storage.load());
        for (uint32_t h : v->extra_heap_sampled)
            release_slot(h);
        for (uint32_t h : v->extra_heap_storage)
            release_slot(h);
        ctx->views().erase(v->table_index);
        if (const VkImageView iv = __atomic_load_n(&v->view, __ATOMIC_ACQUIRE))
            vkDestroyImageView(dev, iv, nullptr);
        delete v;
    }
    for (VkImageView dv : detile_views)
        if (dv)
            vkDestroyImageView(dev, dv, nullptr);
    detile_views.clear();
    if (__builtin_expect(track_fault, 0))
        ctx->fault_history().on_image_destroy(image_id, tgen, qs);
    if (__builtin_expect(placed_census_enabled(), 0))
        ctx->placed_census().on_image_destroyed(image_id);
    if (__builtin_expect(GfxAuditor::mip_stall_audit_enabled(), 0))
        GfxAuditor::instance().on_image_destroyed(image_id);
    if (deferred_bytes_counted) {
        ctx->deferred_image_bytes_.fetch_sub(memory_bytes, std::memory_order_relaxed);
        deferred_bytes_counted = false;
    }
    if (rt_pool_planned || rt_access_slot)
        rt_registry().on_resource_released(nullptr, this);
    if (rt_pool_backing)
        rt_pool_backing->remove_member(this);
    if (image)
        vkDestroyImage(dev, image, nullptr);
    if (streamed_managed && ctx->streamed_textures())
        ctx->streamed_textures()->on_image_destroyed(memory_bytes, memory_slab == nullptr);
    ctx->free_image_memory(this);
    for (Image* twin : {storage_twin, stencil_twin})
        if (twin) {
            twin->twin_of = nullptr;
            twin->release();
        }
}

// ---------------------------------------------------------------- images and views
VkFormatFeatureFlags2 VkDeviceContext::format_features(VkFormat f) const {
    VkFormatProperties3 p3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 p2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    p2.pNext = &p3;
    vkGetPhysicalDeviceFormatProperties2(phys_, f, &p2);
    return p3.optimalTilingFeatures;
}

VkFormatFeatureFlags2 VkDeviceContext::buffer_format_features(VkFormat f) const {
    if (f == VK_FORMAT_UNDEFINED)
        return 0;
    VkFormatProperties3 p3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 p2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    p2.pNext = &p3;
    vkGetPhysicalDeviceFormatProperties2(phys_, f, &p2);
    return p3.bufferFeatures;
}

// A typeless format created as a depth-stencil (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL): the depth format it is held
// in, as D3D12 drivers do (R16_TYPELESS a D16 depth buffer the game also samples, 0x14193e2db). Others unchanged.
using vk_init_detail::depth_held_format;

// The format an unordered-access view of an image in `f` uses: an sRGB format's linear sibling (no device stores to
// sRGB, and a D3D12 UAV of an sRGB resource is its UNORM form), else `f`.
VkFormat unorm_view_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default:
        return f;
    }
}

// The unsigned-integer format of a texel size, which every view of a colour format of that size may take (a mutable
// image's compatibility class); VK_FORMAT_UNDEFINED for other sizes.
VkFormat uint_format_of_size(uint32_t bytes) {
    switch (bytes) {
    case 1:
        return VK_FORMAT_R8_UINT;
    case 2:
        return VK_FORMAT_R16_UINT;
    case 4:
        return VK_FORMAT_R32_UINT;
    case 8:
        return VK_FORMAT_R32G32_UINT;
    case 16:
        return VK_FORMAT_R32G32B32A32_UINT;
    default:
        return VK_FORMAT_UNDEFINED;
    }
}

VkFormat VkDeviceContext::render_format(VkFormat f) const {
    constexpr VkFormatFeatureFlags2 both =
        VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
    if (f == VK_FORMAT_A8_UNORM) { // an A8_UNORM render target (map_dxgi_render_target_format)
        const VkFormat held = a8_render_target_format(format_features(VK_FORMAT_A8_UNORM));
        static std::atomic<bool> told{false};
        if (held != VK_FORMAT_A8_UNORM && !told.exchange(true, std::memory_order_relaxed))
            DIAG(gpu_degraded, "what=a8_render_targets_in_r8 reason=no_a8_attachment_features");
        return held;
    }
    if ((format_features(f) & both) == both)
        return f;
    VkFormat wide = VK_FORMAT_UNDEFINED;
    switch (f) {
    case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
    case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
    case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
    case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
    case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
    case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
    case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
    case VK_FORMAT_A1B5G5R5_UNORM_PACK16:
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
        wide = VK_FORMAT_R8G8B8A8_UNORM; // channels are named, not placed: every one keeps its meaning
        break;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        wide = VK_FORMAT_R16G16B16A16_SFLOAT; // shared-exponent RGB9E5 cannot be a color attachment or storage image
        break;
    default:
        return f;
    }
    return (format_features(wide) & both) == both ? wide : f;
}

bool VkDeviceContext::format_supports_blend(VkFormat f) const {
    return f != VK_FORMAT_UNDEFINED && (format_features(f) & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT) != 0;
}

bool VkDeviceContext::alloc_image_memory(Image* img, const VkMemoryRequirements& req, bool prefer_dedicated,
                                         memory::MemClass cls) {
    const uint32_t mem_type = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX)
        return false;
    const uint64_t align = std::max<uint64_t>(req.alignment, 1);
    const uint64_t size = req.size;
    // Small images are suballocated from the card owner's image heap, by class (image_heap.h).
    memory::ImageHeap::Allocation a;
    if (!prefer_dedicated && gpu_memory_.images().allocate(cls, mem_type, size, align, a)) {
        img->memory = a.memory;
        img->memory_offset = a.offset;
        img->memory_bytes = a.size;
        img->memory_slab = a.block;
        img->memory_block_id = a.block_id;
        img->memory_block_capacity = a.block_capacity;
        img->memory_class = cls;
        img->memory_alloc_kind = a.dedicated ? CensusAllocKind::ImageHeapDedicated : CensusAllocKind::ImageHeapSlab;
        // What the heap reserved (whole alignment units), as free_image_memory takes back memory_bytes.
        g_image_bytes.fetch_add(int64_t(a.size), std::memory_order_relaxed);
        return true;
    }
    // Route dedicated and ultra-oversize (>32 MiB) image allocations through ImageHeap's off-thread worker so
    // recording/subrender threads never stall in synchronous vkAllocateMemory. Preserve VkMemoryDedicatedAllocateInfo
    // when prefer_dedicated (NVIDIA/RADV DCC & fast-clear), or VK_NULL_HANDLE for ultra-oversize non-dedicated.
    const VkImage dedicated_image = prefer_dedicated ? img->image : VK_NULL_HANDLE;
    if (gpu_memory_.images().allocate_dedicated(cls, mem_type, size, dedicated_image, &img->memory) != VK_SUCCESS) {
        img->memory = VK_NULL_HANDLE;
        return false;
    }
    img->memory_offset = 0;
    img->memory_bytes = size;
    img->memory_slab = nullptr;
    img->memory_block_id = next_dedicated_block_id_.fetch_add(1, std::memory_order_relaxed);
    img->memory_block_capacity = size;
    img->memory_class = cls;
    img->memory_alloc_kind = CensusAllocKind::Dedicated;
    g_image_bytes.fetch_add(int64_t(size), std::memory_order_relaxed);
    g_dedicated_allocs.fetch_add(1, std::memory_order_relaxed);
    g_dedicated_bytes.fetch_add(int64_t(size), std::memory_order_relaxed);
    return true;
}

void VkDeviceContext::free_image_memory(Image* img) noexcept {
    if (img->rt_pool_planned && (img->rt_pool_backing || !img->rt_pool_is_placed_alias)) {
        if (img->memory_bytes) {
            g_image_bytes.fetch_sub(int64_t(img->memory_bytes), std::memory_order_relaxed);
            g_rt_pool_logical_bytes.fetch_sub(int64_t(img->memory_bytes), std::memory_order_relaxed);
        }
        if (img->rt_pool_backing) {
            g_rt_pool_contig.fetch_sub(1, std::memory_order_relaxed);
            img->rt_pool_backing.reset();
            img->memory = VK_NULL_HANDLE;
        } else if (img->memory) {
            g_rt_pool_contig.fetch_sub(1, std::memory_order_relaxed);
            gpu_memory_.card().free_async(img->memory);
            g_dedicated_allocs.fetch_sub(1, std::memory_order_relaxed);
            g_dedicated_bytes.fetch_sub(int64_t(img->memory_bytes), std::memory_order_relaxed);
            rt_pool_backing_bytes_.fetch_sub(img->memory_bytes, std::memory_order_relaxed);
            img->memory = VK_NULL_HANDLE;
        }
        img->rt_pool_planned = false;
        img->rt_pool_shared_memory = false;
        img->rt_pool_is_placed_alias = false;
        return;
    }
    img->rt_pool_planned = false;
    img->rt_pool_shared_memory = false;
    img->rt_pool_is_placed_alias = false;
    if (!img->memory)
        return;
    if (!img->memory_slab) {
        gpu_memory_.card().free_async(img->memory);
        g_image_bytes.fetch_sub(int64_t(img->memory_bytes), std::memory_order_relaxed);
        g_dedicated_allocs.fetch_sub(1, std::memory_order_relaxed);
        g_dedicated_bytes.fetch_sub(int64_t(img->memory_bytes), std::memory_order_relaxed);
        img->memory = VK_NULL_HANDLE;
        return;
    }
    gpu_memory_.images().free({img->memory, img->memory_offset, img->memory_bytes, img->memory_slab});
    g_image_bytes.fetch_sub(int64_t(img->memory_bytes), std::memory_order_relaxed);
    img->memory = VK_NULL_HANDLE;
    img->memory_slab = nullptr;
}

void VkDeviceContext::free_rt_pool_backing(VkDeviceMemory mem, uint64_t bytes, bool is_placed_alias_group) noexcept {
    if (!mem)
        return;
    if (is_placed_alias_group)
        placed_alias_backing_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    else
        rt_pool_backing_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    gpu_memory_.card().free_async(mem);
}

void VkDeviceContext::destroy_image_slabs() noexcept {
    gpu_memory_.images().shutdown();
}

namespace {

VkFormatFeatureFlags2 required_features_for_usage(VkImageUsageFlags u) noexcept {
    VkFormatFeatureFlags2 need = 0;
    if (u & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        need |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;
    if (u & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        need |= VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
    if (u & VK_IMAGE_USAGE_SAMPLED_BIT)
        need |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
    if (u & VK_IMAGE_USAGE_STORAGE_BIT)
        need |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
    if (u & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
        need |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
    if (u & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
        need |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
    return need;
}

} // namespace

bool VkDeviceContext::check_image_format_properties(const VkImageCreateInfo& ici,
                                                    const VkImageFormatListCreateInfo& fmt_list) const noexcept {
    VkPhysicalDeviceImageFormatInfo2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
    VkImageFormatListCreateInfo local_list = fmt_list;
    local_list.pNext = nullptr;
    if (local_list.viewFormatCount > 0 && (ici.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))
        info.pNext = &local_list;
    info.format = ici.format;
    info.type = ici.imageType;
    info.tiling = ici.tiling;
    info.usage = ici.usage;
    info.flags = ici.flags;
    VkImageFormatProperties2 out{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    if (vkGetPhysicalDeviceImageFormatProperties2(phys_, &info, &out) != VK_SUCCESS)
        return false;
    const VkImageFormatProperties& ifp = out.imageFormatProperties;
    return (ifp.sampleCounts & ici.samples) != 0 && ici.extent.width <= ifp.maxExtent.width &&
           ici.extent.height <= ifp.maxExtent.height && ici.extent.depth <= ifp.maxExtent.depth &&
           ici.mipLevels <= ifp.maxMipLevels && ici.arrayLayers <= ifp.maxArrayLayers;
}

VkFormat VkDeviceContext::held_image_format(const D3D12ResourceDesc& game_desc) const {
    const uint32_t dxgi = depth_held_format(game_desc.format, game_desc.flags);
    // A render target is held in the format its pipelines draw in (A8_UNORM as A8: map_dxgi_render_target_format).
    VkFormat format = device_format((game_desc.flags & 1u) ? map_dxgi_render_target_format(dxgi)
                                                            : map_dxgi_format_strict(dxgi));
    if (game_desc.flags & 5u) // a render target or unordered access: held where the card cannot do both in its own format
        format = render_format(format);
    return format;
}

bool VkDeviceContext::prepare_image(const D3D12ResourceDesc& game_desc, Image& img, VkImageCreateInfo& ici,
                                    VkImageFormatListCreateInfo& fmt_list, std::string& why) const {
    char buf[256];
    D3D12ResourceDesc desc = game_desc;
    desc.format = depth_held_format(game_desc.format, game_desc.flags);
    const VkFormat format = held_image_format(game_desc);
    if (format == VK_FORMAT_UNDEFINED) {
        std::snprintf(buf, sizeof buf, "DXGI format %u has no Vulkan format", desc.format);
        why = buf;
        return false;
    }
    VkImageType type;
    switch (desc.dimension) {
    case 2:
        type = VK_IMAGE_TYPE_1D;
        break;
    case 3:
        type = VK_IMAGE_TYPE_2D;
        break;
    case 4:
        type = VK_IMAGE_TYPE_3D;
        break;
    default:
        std::snprintf(buf, sizeof buf, "resource dimension %u is not a texture", desc.dimension);
        why = buf;
        return false;
    }
    const bool is_depth = dxgi_format_has_depth(desc.format);
    const bool has_stencil = dxgi_format_has_stencil(desc.format);
    const uint32_t flags = desc.flags;
    const VkFormatFeatureFlags2 feat = format_features(format);

    // D3D12_RESOURCE_FLAGS: 1 render target, 2 depth-stencil, 4 unordered access, 8 deny shader resource.
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    struct Need {
        bool want;
        VkImageUsageFlags usage;
        VkFormatFeatureFlags2 feature;
        const char* name;
    } needs[] = {
        {(flags & 8u) == 0, VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT, "shader resource"},
        {(flags & 1u) != 0, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT,
         "render target"},
        {(flags & 2u) != 0, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
         VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT, "depth-stencil"},
        {(flags & 4u) != 0, VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT, "unordered access"},
    };
    // A colour image is created mutable with extended usage (below), so storage use needs the feature only of some
    // format its unordered-access views may take: its own, an sRGB format's linear sibling, or the unsigned-integer
    // format of its texel size (the game's render-target pool gives a group's flags to all its textures: render
    // target and unordered access on R8G8B8A8_UNORM_SRGB and B5G5R5A1_UNORM, runs 58 and 61). Each storage view is
    // checked against its own format when it is made (heap_index).
    VkFormatFeatureFlags2 storage_feat = feat;
    if (!is_depth) {
        storage_feat |= format_features(unorm_view_format(format));
        const FormatMetrics fm = format_metrics(desc.format);
        if (!fm.is_bc)
            if (const VkFormat u = uint_format_of_size(fm.bytes_per_element); u != VK_FORMAT_UNDEFINED)
                storage_feat |= format_features(u);
    }
    // A depth-stencil asked with unordered access as well is made without storage use on every card: its storage
    // views are its colour twin's (Image::depth_with_storage).
    for (const Need& n : needs) {
        if (!n.want || (is_depth && n.usage == VK_IMAGE_USAGE_STORAGE_BIT))
            continue;
        if (!((n.usage == VK_IMAGE_USAGE_STORAGE_BIT ? storage_feat : feat) & n.feature)) {
            std::snprintf(buf, sizeof buf,
                          "DXGI format %u (VkFormat %d) cannot be a %s on this device (flags 0x%x, %llux%u, %u "
                          "layers, %u mips, %u samples)",
                          desc.format, int(format), n.name, desc.flags, static_cast<unsigned long long>(desc.width),
                          desc.height, desc.depth_or_array_size, desc.mip_levels, desc.sample_desc.count);
            why = buf;
            return false;
        }
        usage |= n.usage;
    }
    if (!(feat & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT) || !(feat & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT)) {
        std::snprintf(buf, sizeof buf, "DXGI format %u cannot be copied on this device", desc.format);
        why = buf;
        return false;
    }
    const uint32_t samples = std::max<uint32_t>(1, desc.sample_desc.count);
    if (samples & (samples - 1) || samples > 16) {
        std::snprintf(buf, sizeof buf, "sample count %u", samples);
        why = buf;
        return false;
    }

    img.format = format;
    img.type = type;
    img.usage = usage;
    img.depth_with_storage = is_depth && (flags & 4u) != 0;
    img.dxgi_format = desc.format;
    img.aspects = is_depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | (has_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0))
                           : VK_IMAGE_ASPECT_COLOR_BIT;
    img.width = uint32_t(std::max<uint64_t>(1, desc.width));
    img.height = type == VK_IMAGE_TYPE_1D ? 1u : std::max<uint32_t>(1, desc.height);
    img.depth = type == VK_IMAGE_TYPE_3D ? std::max<uint32_t>(1, desc.depth_or_array_size) : 1u;
    img.layers = type == VK_IMAGE_TYPE_3D ? 1u : std::max<uint32_t>(1, desc.depth_or_array_size);
    img.samples = samples;
    uint32_t full_mips = 1;
    for (uint32_t m = std::max({img.width, img.height, img.depth}); m > 1; m >>= 1)
        ++full_mips;
    img.mips = desc.mip_levels ? std::min<uint32_t>(desc.mip_levels, full_mips) : full_mips;

    ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    // A shader can take an image index from any guest heap, including raw-copied descriptor words.
    // Only DENY_SHADER_RESOURCE without unordered access excludes both routes. Explicit image
    // copies, attachment work, and the host's retile tails execute on the universal family.
    img.graphics_only = dedicated_compute() && (flags & 8u) && !(flags & 4u);
    if (!img.graphics_only)
        gpu_memory_.card().share_between_queues(ici);
    if (type == VK_IMAGE_TYPE_3D && (flags & 5u) != 0 &&
        (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT)))
        ici.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT; // slices of a volume as render targets / UAVs
    if (type == VK_IMAGE_TYPE_2D && img.width == img.height && img.layers >= 6 && img.layers % 6 == 0 && samples == 1)
        ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (caps_.maintenance11_ok && (type == VK_IMAGE_TYPE_1D || type == VK_IMAGE_TYPE_2D))
        ici.flags |= VK_IMAGE_CREATE_ALIAS_SINGLE_LAYER_DESCRIPTOR_BIT_KHR;
    const FormatMetrics fm = format_metrics(desc.format);
    const bool compressed = fm.is_bc;
    const bool standin_widened = !is_depth && !vk_format_holds_dxgi_bytes(format, desc.format);
    const VkImageCreateFlags base_geom_flags = ici.flags;
    const VkImageUsageFlags base_usage = usage;

    // Populate compatible VkImageFormatListCreateInfo view formats for color render targets (flags & 1) to preserve
    // hardware DCC / framebuffer compression on RADV & NVIDIA. Non-RT/non-depth textures (sampled-only and UAV-only)
    // do not use framebuffer DCC and remain unrestricted mutable so Xbox slot-70 raw descriptor reinterpretations
    // always hit find_matching_placed_image() without allocating duplicate guest-backed textures.
    const bool use_format_list = !is_depth && (flags & 1u) != 0;
    auto build_format_list = [&](bool with_detile, VkImageUsageFlags cur_usage, VkImageCreateFlags& cur_flags) {
        img.view_format_count = 0;
        fmt_list = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        if (!use_format_list) {
            cur_flags = base_geom_flags;
            if (!is_depth) {
                cur_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
                if (with_detile && compressed)
                    cur_flags |= VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
            }
            return;
        }
        const VkImageCreateFlags compat_flags =
            cur_flags | (with_detile && compressed ? VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT : 0);
        auto add_fmt = [&](VkFormat vf) {
            if (vf == VK_FORMAT_UNDEFINED || img.view_format_count >= img.view_formats.size())
                return;
            for (uint32_t i = 0; i < img.view_format_count; ++i)
                if (img.view_formats[i] == vf)
                    return;
            if (vf != format) {
                if (!vk_formats_view_compatible(format, vf, compat_flags))
                    return;
                if (format_features(vf) == 0)
                    return;
            }
            img.view_formats[img.view_format_count++] = vf;
        };
        add_fmt(format);
        if (!is_depth && !standin_widened) {
            const bool sampled_rt = (flags & 8u) == 0;
            switch (desc.format) {
            case 1: // R32G32B32A32_TYPELESS
                add_fmt(VK_FORMAT_R32G32B32A32_SFLOAT);
                add_fmt(VK_FORMAT_R32G32B32A32_UINT);
                add_fmt(VK_FORMAT_R32G32B32A32_SINT);
                break;
            case 5: // R32G32B32_TYPELESS
                add_fmt(VK_FORMAT_R32G32B32_SFLOAT);
                add_fmt(VK_FORMAT_R32G32B32_UINT);
                add_fmt(VK_FORMAT_R32G32B32_SINT);
                break;
            case 9: // R16G16B16A16_TYPELESS
                add_fmt(VK_FORMAT_R16G16B16A16_SFLOAT);
                add_fmt(VK_FORMAT_R16G16B16A16_UNORM);
                add_fmt(VK_FORMAT_R16G16B16A16_UINT);
                add_fmt(VK_FORMAT_R16G16B16A16_SNORM);
                add_fmt(VK_FORMAT_R16G16B16A16_SINT);
                break;
            case 15: // R32G32_TYPELESS
                add_fmt(VK_FORMAT_R32G32_SFLOAT);
                add_fmt(VK_FORMAT_R32G32_UINT);
                add_fmt(VK_FORMAT_R32G32_SINT);
                break;
            case 23: // R10G10B10A2_TYPELESS
            case 24: // R10G10B10A2_UNORM
            case 25: // R10G10B10A2_UINT
                if (desc.format == 23u || sampled_rt) {
                    add_fmt(VK_FORMAT_A2B10G10R10_UNORM_PACK32);
                    add_fmt(VK_FORMAT_A2B10G10R10_UINT_PACK32);
                }
                break;
            case 27: // R8G8B8A8_TYPELESS
            case 28: // R8G8B8A8_UNORM
            case 29: // R8G8B8A8_UNORM_SRGB
            case 30: // R8G8B8A8_UINT
            case 31: // R8G8B8A8_SNORM
            case 32: // R8G8B8A8_SINT
                // Full 8-8-8-8 same-channel-layout family preserves hardware DCC on both RADV and NVIDIA.
                add_fmt(VK_FORMAT_R8G8B8A8_UNORM);
                add_fmt(VK_FORMAT_R8G8B8A8_SRGB);
                if (desc.format == 27u || sampled_rt) {
                    add_fmt(VK_FORMAT_R8G8B8A8_UINT);
                    add_fmt(VK_FORMAT_R8G8B8A8_SNORM);
                    add_fmt(VK_FORMAT_R8G8B8A8_SINT);
                }
                break;
            case 33: // R16G16_TYPELESS
                add_fmt(VK_FORMAT_R16G16_SFLOAT);
                add_fmt(VK_FORMAT_R16G16_UNORM);
                add_fmt(VK_FORMAT_R16G16_UINT);
                add_fmt(VK_FORMAT_R16G16_SNORM);
                add_fmt(VK_FORMAT_R16G16_SINT);
                break;
            case 39: // R32_TYPELESS (non-depth)
            case 41: // R32_FLOAT
            case 42: // R32_UINT
            case 43: // R32_SINT
                if (desc.format == 39u || sampled_rt) {
                    add_fmt(VK_FORMAT_R32_SFLOAT);
                    add_fmt(VK_FORMAT_R32_UINT);
                    add_fmt(VK_FORMAT_R32_SINT);
                    // R32_UINT / R32_TYPELESS / R32_FLOAT 32-bit RTs can be sampled via slot-70 as R9G9B9E5_SHAREDEXP
                    // (DXGI 67 = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, sampled-only -> sets EXTENDED_USAGE_BIT below).
                    if (sampled_rt && samples == 1 &&
                        (format_features(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
                        add_fmt(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
                }
                break;
            case 48: // R8G8_TYPELESS
            case 49: // R8G8_UNORM
            case 50: // R8G8_UINT
            case 51: // R8G8_SNORM
            case 52: // R8G8_SINT
                if (desc.format == 48u || sampled_rt) {
                    add_fmt(VK_FORMAT_R8G8_UNORM);
                    add_fmt(VK_FORMAT_R8G8_UINT);
                    add_fmt(VK_FORMAT_R8G8_SNORM);
                    add_fmt(VK_FORMAT_R8G8_SINT);
                }
                break;
            case 53: // R16_TYPELESS (non-depth)
                add_fmt(VK_FORMAT_R16_SFLOAT);
                add_fmt(VK_FORMAT_R16_UNORM);
                add_fmt(VK_FORMAT_R16_UINT);
                add_fmt(VK_FORMAT_R16_SNORM);
                add_fmt(VK_FORMAT_R16_SINT);
                break;
            case 60: // R8_TYPELESS
            case 61: // R8_UNORM
            case 62: // R8_UINT
            case 63: // R8_SNORM
            case 64: // R8_SINT
                if (desc.format == 60u || sampled_rt) {
                    add_fmt(VK_FORMAT_R8_UNORM);
                    add_fmt(VK_FORMAT_R8_UINT);
                    add_fmt(VK_FORMAT_R8_SNORM);
                    add_fmt(VK_FORMAT_R8_SINT);
                }
                break;
            case 87: // B8G8R8A8_UNORM
            case 90: // B8G8R8A8_TYPELESS
            case 91: // B8G8R8A8_UNORM_SRGB
                add_fmt(VK_FORMAT_B8G8R8A8_UNORM);
                add_fmt(VK_FORMAT_B8G8R8A8_SRGB);
                break;
            default:
                break;
            }
            // 64-bit image atomics: R32G32_UINT UAVs also bind an R64_UINT storage view (d3d12_xs.cpp).
            if ((cur_usage & VK_IMAGE_USAGE_STORAGE_BIT) && caps_.image_int64_atomics &&
                (format == VK_FORMAT_R32G32_UINT || desc.format == 15u) &&
                (format_features(VK_FORMAT_R64_UINT) & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT))
                add_fmt(VK_FORMAT_R64_UINT);
            // Depth-storage twin converting pass reads its R16_UNORM twin as R16_UINT (vk_translate.cpp).
            if ((cur_usage & VK_IMAGE_USAGE_STORAGE_BIT) && format == VK_FORMAT_R16_UNORM)
                add_fmt(VK_FORMAT_R16_UINT);
            // Fallback UAV formats where the image's own format lacks STORAGE_IMAGE_BIT.
            if ((cur_usage & VK_IMAGE_USAGE_STORAGE_BIT) && !(feat & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)) {
                const VkFormat sv = unorm_view_format(format);
                if (sv != format && (format_features(sv) & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT))
                    add_fmt(sv);
                else if (!compressed)
                    add_fmt(uint_format_of_size(fm.bytes_per_element));
            }
        }

        cur_flags = base_geom_flags;
        if (img.view_format_count > 1u) {
            cur_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            const VkFormatFeatureFlags2 need_all = required_features_for_usage(cur_usage);
            bool need_ext = false;
            for (uint32_t i = 0; !need_ext && i < img.view_format_count; ++i)
                if ((format_features(img.view_formats[i]) & need_all) != need_all)
                    need_ext = true;
            if (need_ext)
                cur_flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            fmt_list.viewFormatCount = img.view_format_count;
            fmt_list.pViewFormats = img.view_formats.data();
        }
    };

    ici.imageType = type;
    ici.format = format;
    ici.extent = {img.width, img.height, img.depth};
    ici.mipLevels = img.mips;
    ici.arrayLayers = img.layers;
    ici.samples = VkSampleCountFlagBits(samples);
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    // P0-05: A 2D or 3D texture the game fills (no render-target, depth-stencil or unordered use) is written by the
    // GPU detile straight through formatless unsigned integer views ONLY when BOTH the unsigned view format supports
    // STORAGE_IMAGE + STORAGE_WRITE_WITHOUT_FORMAT AND the FINAL VkImageCreateInfo usage/flags/format-list/extent
    // qualify; otherwise fall back cleanly to the linear-buffer-and-copy path (`direct_detile = false`).
    bool use_detile = false;
    if (!is_depth && samples == 1 && (flags & 7u) == 0 && type != VK_IMAGE_TYPE_1D) {
        const VkImageUsageFlags cand_usage = base_usage | GpuDetiler::image_usage();
        VkImageCreateFlags cand_flags = base_geom_flags;
        build_format_list(true, cand_usage, cand_flags);
        const VkFormat detile_vf = GpuDetiler::storage_element_format(fm.bytes_per_element);
        bool detile_in_list = (img.view_format_count == 0);
        for (uint32_t i = 0; !detile_in_list && i < img.view_format_count; ++i)
            if (img.view_formats[i] == detile_vf)
                detile_in_list = true;
        ici.usage = cand_usage;
        ici.flags = cand_flags;
        if (detile_in_list &&
            GpuDetiler::can_write_directly(phys_, format, type, compressed, fm.bytes_per_element, cand_usage,
                                           cand_flags, {img.width, img.height, img.depth}, img.mips, img.layers,
                                           VK_SAMPLE_COUNT_1_BIT) &&
            (fmt_list.viewFormatCount == 0 || check_image_format_properties(ici, fmt_list))) {
            use_detile = true;
            usage = cand_usage;
            img.usage = usage;
            img.direct_detile = true;
        }
    }
    if (!use_detile) {
        usage = base_usage;
        img.usage = usage;
        img.direct_detile = false;
        ici.usage = usage;
        build_format_list(false, usage, ici.flags);
        // Verify vkGetPhysicalDeviceImageFormatProperties2 accepts the chained view-format list (e.g. E5B9G9R9 on
        // drivers that restrict sampled-only extended formats on certain image types); drop E5B9G9R9 if rejected.
        if (fmt_list.viewFormatCount > 1u && !check_image_format_properties(ici, fmt_list)) {
            uint32_t out_n = 0;
            for (uint32_t i = 0; i < img.view_format_count; ++i)
                if (img.view_formats[i] != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
                    img.view_formats[out_n++] = img.view_formats[i];
            if (out_n != img.view_format_count) {
                img.view_format_count = out_n;
                ici.flags = base_geom_flags;
                fmt_list = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
                if (img.view_format_count > 1u) {
                    ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
                    const VkFormatFeatureFlags2 need_all = required_features_for_usage(usage);
                    bool need_ext = false;
                    for (uint32_t i = 0; !need_ext && i < img.view_format_count; ++i)
                        if ((format_features(img.view_formats[i]) & need_all) != need_all)
                            need_ext = true;
                    if (need_ext)
                        ici.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
                    fmt_list.viewFormatCount = img.view_format_count;
                    fmt_list.pViewFormats = img.view_formats.data();
                }
            }
        }
    }
    ici.pNext =
        (fmt_list.viewFormatCount > 0 && (ici.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)) ? &fmt_list : nullptr;
    return true;
}

Image* VkDeviceContext::create_image_rt_pool_deferred(const D3D12ResourceDesc& game_desc, std::string& why) {
    auto* img = new Image(this);
    VkImageCreateInfo ici{};
    VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    if (!prepare_image(game_desc, *img, ici, fmt_list, why)) {
        img->release();
        return nullptr;
    }
    img->create_flags = ici.flags;
    img->rt_pool_planned = true;
    img->memory_class = memory::MemClass::Target;
    img->memory_alloc_kind = CensusAllocKind::RtPoolPlanned;
    return img;
}

Image* VkDeviceContext::create_image_placed_alias_nonsparse(const D3D12ResourceDesc& game_desc, uint64_t va,
                                                            uint64_t backing_bytes, std::string& why) {
    // the title's placed-alias local shadow cache triples (CRenderer_CreateShadowDepthAliasFamily / Alternate: 1/3/6
    // slices of D16_UNORM per slot — up to 4096^2 / 2048^2 / 1024^2 in recording_max = 1,262.5 MiB logical vs 508 MiB
    // physical) share one Pool-2 VA. Share a single non-sparse VkDeviceMemory per (va, mem_type) with
    // VK_IMAGE_CREATE_ALIAS_BIT (saving ~754.5 MiB in recording_max). On every cross-sibling handoff
    // (`rt_pool_needs_handoff`), the submit path transitions UNDEFINED -> TRANSFER_DST ->
    // vkCmdClearDepthStencilImage(1.0)
    // -> GENERAL, which keeps static cached shadows intact across frames while making the rare sub_141518430 16-light
    // draw-cap read-before-write 100% Vulkan-defined (clean 1.0f unoccluded depth, zero UB, zero SyncVal errors).
    //
    // A member the driver cannot place in the shared memory gets its own (correct, costs the memory the triple would
    // have saved): each such fallback is a gpu.degraded event naming why, so a healthy run shows none. Only the
    // creation path reaches here (CRenderer_CreateShadowDepthAliasFamily{,Alternate} / CRenderPhaseReflection_
    // AllocateTargets at init or a shadow-settings rebuild), once per family for the shared allocation.
    auto fallback_isolated = [&](const char* reason) -> Image* {
        DIAG(gpu_degraded, "what=placed_alias_isolated reason=%s va=0x%llx backing=0x%llx w=%llu h=%u layers=%u fmt=%u",
             reason, static_cast<unsigned long long>(va), static_cast<unsigned long long>(backing_bytes),
             static_cast<unsigned long long>(game_desc.width), game_desc.height,
             unsigned(game_desc.depth_or_array_size), unsigned(game_desc.format));
        Image* fb = create_image(game_desc, why, false);
        if (fb) {
            fb->rt_pool_planned = true;
            fb->rt_pool_shared_memory = false;
            fb->rt_pool_is_placed_alias = true;
        }
        return fb;
    };
    if (!va || !backing_bytes)
        return fallback_isolated("no_backing");
    auto* img = new Image(this);
    VkImageCreateInfo ici{};
    VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    if (!prepare_image(game_desc, *img, ici, fmt_list, why)) {
        img->release();
        return nullptr;
    }
    ici.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
    if (!check_image_format_properties(ici, fmt_list)) {
        img->release();
        return fallback_isolated("alias_unsupported");
    }
    img->create_flags = ici.flags;
    if (vkCreateImage(device_, &ici, nullptr, &img->image) != VK_SUCCESS) {
        img->release();
        return fallback_isolated("create_image_failed");
    }
    VkImageMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
    ri.image = img->image;
    VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req};
    vkGetImageMemoryRequirements2(device_, &ri, &req2);
    const VkMemoryRequirements& req = req2.memoryRequirements;
    if (ded_req.requiresDedicatedAllocation == VK_TRUE || req.size == 0) {
        vkDestroyImage(device_, img->image, nullptr);
        img->image = VK_NULL_HANDLE;
        img->release();
        return fallback_isolated("dedicated_required");
    }
    uint32_t mem_type = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX)
        mem_type = find_memory_type(req.memoryTypeBits, 0);
    // memoryTypeBits always names at least one of the device's types (Vulkan 12.7 vkGetImageMemoryRequirements).
    if (mem_type == UINT32_MAX)
        stop_loudly("placed-alias image: no memory type in its requirements' memoryTypeBits", 0);

    const uint64_t alloc_bytes =
        std::max<uint64_t>(req.size, rt_plan_align_up(backing_bytes, std::max<uint64_t>(req.alignment, 1)));
    std::shared_ptr<RtPoolBacking> backing;
    {
        std::lock_guard<std::mutex> lock(placed_alias_mutex_);
        const PlacedAliasGroupKey key{va, mem_type};
        auto it = placed_alias_groups_.find(key);
        if (it != placed_alias_groups_.end()) {
            if (auto existing = it->second.lock()) {
                if (existing->bytes < req.size) {
                    // Driver alignment padding on a later sibling exceeded console backing_bytes; isolate just this
                    // member rather than aborting.
                    vkDestroyImage(device_, img->image, nullptr);
                    img->image = VK_NULL_HANDLE;
                    img->release();
                    return fallback_isolated("sibling_exceeds_backing");
                }
                backing = std::move(existing);
            }
        }
        if (!backing) {
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = alloc_bytes;
            ai.memoryTypeIndex = mem_type;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            if (gpu_memory_.card().allocate(memory::MemClass::Target, ai, &mem) != VK_SUCCESS) {
                vkDestroyImage(device_, img->image, nullptr);
                img->image = VK_NULL_HANDLE;
                img->release();
                return fallback_isolated("allocate_failed");
            }
            backing =
                std::make_shared<RtPoolBacking>(this, mem, alloc_bytes, mem_type, buffer_image_granularity(), true);
            placed_alias_backing_bytes_.fetch_add(alloc_bytes, std::memory_order_relaxed);
            placed_alias_groups_[key] = backing;
        }
    }

    // Offset 0 in memory of a type the image accepts, at least req.size bytes: only an out-of-memory result remains,
    // as for the RT pool's binds.
    if (vkBindImageMemory(device_, img->image, backing->memory, 0) != VK_SUCCESS)
        stop_loudly("placed-alias image vkBindImageMemory failed", 0);

    img->memory = backing->memory;
    img->memory_offset = 0;
    img->memory_bytes = req.size;
    img->memory_class = memory::MemClass::Target;
    img->memory_alloc_kind = CensusAllocKind::PlacedAliasPlanned;
    img->rt_pool_backing = backing;
    img->rt_pool_planned = true;
    img->rt_pool_shared_memory = true;
    img->rt_pool_is_placed_alias = true;
    if ((img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u) {
        // Placed-alias local shadow depth caches (CRenderer_CreateShadowDepthAliasFamily{,Alternate}) are rendered in
        // GFX_PASS_PARABOLOID_SHADOWS (0x35) and sampled by lighting/particle/water passes (>= 0x35); pre-shadow async
        // compute phases (0x20..0x21 ped skinning, 0x29 RT BVH build, 0x31 HBO/GPU particles) never sample local shadow
        // depth caches. Bounding peer-image phases to [0x35..0xff] lets q0 0x35 shadow handoffs overlap q1/q2 0x29/0x31
        // while still failing closed on unknown passes, direct per-image peer uses, and any async compute pass >= 0x35.
        Image::set_phase_range_bits(img->rt_pool_peer_img_phases, 0x35u, 0xffu);
        img->rt_pool_peer_img_phases_bounded = true;
    }
    backing->add_member(img);
    g_image_bytes.fetch_add(int64_t(req.size), std::memory_order_relaxed);
    g_rt_pool_logical_bytes.fetch_add(int64_t(req.size), std::memory_order_relaxed);
    g_rt_pool_contig.fetch_add(1, std::memory_order_relaxed);
    if (__builtin_expect(fault_history_.enabled(), 0))
        fault_history_.on_image_create({img->image_id, reinterpret_cast<uint64_t>(img->image),
                                        reinterpret_cast<uint64_t>(img->memory), img->memory_offset, img->memory_bytes,
                                        img->guest_va, img->guest_bytes, img->width, img->height, img->depth,
                                        img->dxgi_format, int32_t(img->format), 1, 0, nullptr},
                                       0, snapshot_queues());
    if (__builtin_expect(placed_census_enabled(), 0))
        placed_census_.on_image_allocated(*img, game_desc, memory::MemClass::Target,
                                          CensusAllocKind::PlacedAliasPlanned, 0, backing->bytes, 0, req.size);
    return img;
}

void VkDeviceContext::bind_rt_pool_plan(const RtPlanResult& plan, std::vector<RtPoolBindItem>& items,
                                        RtActivePoolState& out_state, const RtPlanResult* legacy) {
    const uint64_t gran = buffer_image_granularity();
    out_state.group_backings.clear();
    out_state.group_backings.reserve(plan.groups.size());

    for (const RtPlanGroup& grp : plan.groups) {
        if (!grp.planned_bytes) {
            out_state.group_backings.push_back(nullptr);
            continue;
        }
        uint32_t mem_type = find_memory_type(grp.memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mem_type == UINT32_MAX)
            mem_type = find_memory_type(grp.memory_type_bits, 0);
        if (mem_type == UINT32_MAX)
            stop_loudly("RT pool plan group has no compatible Vulkan memory type", 0);

        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = grp.planned_bytes;
        ai.memoryTypeIndex = mem_type;
        if (grp.has_buffers)
            ai.pNext = &afi;

        VkDeviceMemory mem = VK_NULL_HANDLE;
        const VkResult r = gpu_memory_.card().allocate(memory::MemClass::Target, ai, &mem);
        if (r != VK_SUCCESS || !mem) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "RT pool group vkAllocateMemory failed (size=%.1f MiB, mem_type=%u, err=%d)",
                          double(grp.planned_bytes) / 1048576.0, mem_type, int(r));
            stop_loudly(msg, 0);
        }
        auto backing = std::make_shared<RtPoolBacking>(this, mem, grp.planned_bytes, mem_type, gran);
        rt_pool_backing_bytes_.fetch_add(grp.planned_bytes, std::memory_order_relaxed);
        out_state.group_backings.push_back(std::move(backing));
    }

    std::vector<memory::GpuMemory::ExternalBufferBinding> ext_bufs;
    const VkBufferUsageFlags buf_usage = gpu_memory_.external_buffer_usage();

    for (size_t i = 0; i < items.size(); ++i) {
        const RtPoolBindItem& it = items[i];
        const RtPlanPlacement& pl = plan.placements[i];

        if (it.is_buffer) {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = it.guest_bytes;
            bi.usage = buf_usage;
            gpu_memory_.card().share_between_queues(bi);
            VkBuffer vk_buf = VK_NULL_HANDLE;
            if (vkCreateBuffer(device_, &bi, nullptr, &vk_buf) != VK_SUCCESS || !vk_buf)
                stop_loudly("RT pool vkCreateBuffer failed", 0);

            std::shared_ptr<RtPoolBacking> backing;
            uint64_t bind_off = 0;
            if (!pl.dedicated && pl.group_index < out_state.group_backings.size() &&
                out_state.group_backings[pl.group_index]) {
                backing = out_state.group_backings[pl.group_index];
                bind_off = pl.offset;
            } else {
                VkBufferMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
                ri.buffer = vk_buf;
                VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
                vkGetBufferMemoryRequirements2(device_, &ri, &req2);
                uint32_t mem_type =
                    find_memory_type(req2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (mem_type == UINT32_MAX)
                    mem_type = find_memory_type(req2.memoryRequirements.memoryTypeBits, 0);
                VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
                afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
                dai.buffer = vk_buf;
                dai.pNext = &afi;
                VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                ai.allocationSize = req2.memoryRequirements.size;
                ai.memoryTypeIndex = mem_type;
                ai.pNext = &dai;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                if (gpu_memory_.card().allocate(memory::MemClass::Target, ai, &mem) != VK_SUCCESS || !mem)
                    stop_loudly("RT pool dedicated buffer vkAllocateMemory failed", 0);
                backing = std::make_shared<RtPoolBacking>(this, mem, req2.memoryRequirements.size, mem_type, gran);
                rt_pool_backing_bytes_.fetch_add(req2.memoryRequirements.size, std::memory_order_relaxed);
                bind_off = 0;
            }
            if (vkBindBufferMemory(device_, vk_buf, backing->memory, bind_off) != VK_SUCCESS)
                stop_loudly("RT pool vkBindBufferMemory failed", 0);

            VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            bdai.buffer = vk_buf;
            const uint64_t bda = vkGetBufferDeviceAddress(device_, &bdai);

            auto* pb = new RtPooledBuffer(this);
            pb->buffer = vk_buf;
            pb->backing = backing;
            pb->guest_va = it.guest_va;
            pb->bytes = it.guest_bytes;
            pb->device_address = bda;
            pb->memory_offset = bind_off;
            out_state.buffers.push_back(pb);
            out_state.buffer_vas.push_back(it.guest_va);
            ext_bufs.push_back({it.guest_va, it.guest_bytes, vk_buf, bda});
            continue;
        }

        // Pooled texture: create VkImage once and bind once non-sparse.
        Image* img = it.image;
        if (!img)
            continue;
        std::string why;
        VkImageCreateInfo ici{};
        VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        if (!prepare_image(it.d3d_desc, *img, ici, fmt_list, why))
            stop_loudly(("RT pool prepare_image failed: " + why).c_str(), 0);
        const VkImageCreateFlags base_flags = ici.flags;

        auto create_vk_img = [&](bool with_alias, VkMemoryRequirements& out_req,
                                 VkMemoryDedicatedRequirements& out_ded) -> bool {
            if (img->image) {
                vkDestroyImage(device_, img->image, nullptr);
                img->image = VK_NULL_HANDLE;
            }
            ici.flags = base_flags | (with_alias ? VK_IMAGE_CREATE_ALIAS_BIT : 0u);
            if (!check_image_format_properties(ici, fmt_list))
                return false;
            img->create_flags = ici.flags;
            if (vkCreateImage(device_, &ici, nullptr, &img->image) != VK_SUCCESS)
                return false;
            VkImageMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
            ri.image = img->image;
            out_ded = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
            VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &out_ded};
            vkGetImageMemoryRequirements2(device_, &ri, &req2);
            out_req = req2.memoryRequirements;
            return out_req.size != 0;
        };

        VkMemoryRequirements req{};
        VkMemoryDedicatedRequirements ded_req{};
        if (!pl.dedicated && pl.group_index < out_state.group_backings.size() &&
            out_state.group_backings[pl.group_index]) {
            const std::shared_ptr<RtPoolBacking>& backing = out_state.group_backings[pl.group_index];
            auto fits_placement = [&](const VkMemoryRequirements& r,
                                      const VkMemoryDedicatedRequirements& d) noexcept -> bool {
                const uint64_t align = std::max<uint64_t>(r.alignment, 1);
                return r.size <= pl.size && (pl.offset % align) == 0 &&
                       (r.memoryTypeBits & (1u << backing->memory_type)) != 0 &&
                       d.requiresDedicatedAllocation != VK_TRUE;
            };
            bool want_alias = pl.shares_memory;
            bool ok = create_vk_img(want_alias, req, ded_req);
            if (ok && !want_alias && !fits_placement(req, ded_req)) {
                want_alias = true;
                ok = create_vk_img(true, req, ded_req);
            }
            if (!ok || !fits_placement(req, ded_req)) {
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "RT pool image #%llu (%ux%ux%u dxgi=%u) does not fit planned slot (req=%llu align=%llu "
                              "typeBits=0x%x ded=%u vs slot off=%llu size=%llu memType=%u)",
                              static_cast<unsigned long long>(img->image_id), img->width, img->height, img->layers,
                              img->dxgi_format, static_cast<unsigned long long>(req.size),
                              static_cast<unsigned long long>(req.alignment), req.memoryTypeBits,
                              unsigned(ded_req.requiresDedicatedAllocation), static_cast<unsigned long long>(pl.offset),
                              static_cast<unsigned long long>(pl.size), backing->memory_type);
                stop_loudly(msg, 0);
            }
            if (vkBindImageMemory(device_, img->image, backing->memory, pl.offset) != VK_SUCCESS)
                stop_loudly("RT pool vkBindImageMemory failed", 0);
            img->memory = backing->memory;
            img->memory_offset = pl.offset;
            img->memory_bytes = req.size;
            img->rt_pool_backing = backing;
            img->rt_pool_planned = true;
            img->rt_pool_shared_memory = pl.shares_memory;
            img->rt_pool_is_placed_alias = false;
            img->rt_pool_overlaps_buffer = false;
            img->rt_pool_peer_img_phases_bounded = true;
            img->rt_pool_peer_buf_phases_bounded = true;
            std::memset(img->rt_pool_peer_img_phases, 0, sizeof(img->rt_pool_peer_img_phases));
            std::memset(img->rt_pool_peer_buf_phases, 0, sizeof(img->rt_pool_peer_buf_phases));
            if (pl.shares_memory) {
                // Record ONLY overlapping aliased peers' lifetimes (not `img`'s own lifetime). Direct peer-queue uses
                // of `img` itself are already ordered via `img->last_direct_use_q_serial[qi]` /
                // `img->last_handoff_q_serial[qi]`, and an `UNDEFINED -> GENERAL` handoff on `img` only executes when
                // `img` takes ownership of its backing memory to be written/discarded (any prior same-frame read of
                // `img` on a peer queue must already be ordered by a game `gfxGpuSync` edge ->
                // `sync_cell_peer_serial`). Excluding `img`'s own lifetime prevents targets whose own lifetime spans
                // 0x29 (e.g. GBuffer/temp targets [0x28..0x30]) with zero overlapping 0x29 peers from falsely stalling
                // q0 behind q1 0x29 RT BVH.
                bool img_bounded = true;
                bool buf_bounded = true;
                for (size_t peer_idx : pl.alias_input_indices) {
                    if (peer_idx >= items.size()) {
                        img_bounded = false;
                        buf_bounded = false;
                        break;
                    }
                    const RtPoolBindItem& peer = items[peer_idx];
                    const bool peer_ok =
                        peer.has_lifetime && peer.first_phase <= peer.last_phase && peer.last_phase < 256u;
                    if (peer.is_buffer) {
                        img->rt_pool_overlaps_buffer = true;
                        if (peer_ok)
                            Image::set_phase_range_bits(img->rt_pool_peer_buf_phases, peer.first_phase,
                                                        peer.last_phase);
                        else
                            buf_bounded = false;
                    } else {
                        if (peer_ok)
                            Image::set_phase_range_bits(img->rt_pool_peer_img_phases, peer.first_phase,
                                                        peer.last_phase);
                        else
                            img_bounded = false;
                    }
                }
                img->rt_pool_peer_img_phases_bounded = img_bounded;
                img->rt_pool_peer_buf_phases_bounded = buf_bounded;
            }
            if (legacy && i < legacy->placements.size()) { // gate 56: the sharing plan's alias metadata (phase A)
                const RtPlanPlacement& lp = legacy->placements[i];
                img->rt_legacy_valid = true;
                img->rt_legacy_overlaps_buffer = false;
                img->rt_legacy_img_bounded = img->rt_legacy_buf_bounded = true;
                std::memset(img->rt_legacy_img_phases, 0, sizeof(img->rt_legacy_img_phases));
                std::memset(img->rt_legacy_buf_phases, 0, sizeof(img->rt_legacy_buf_phases));
                if (lp.shares_memory)
                    for (size_t peer_idx : lp.alias_input_indices) {
                        if (peer_idx >= items.size()) {
                            img->rt_legacy_img_bounded = img->rt_legacy_buf_bounded = false;
                            break;
                        }
                        const RtPoolBindItem& peer = items[peer_idx];
                        const bool peer_ok =
                            peer.has_lifetime && peer.first_phase <= peer.last_phase && peer.last_phase < 256u;
                        if (peer.is_buffer) {
                            img->rt_legacy_overlaps_buffer = true;
                            if (peer_ok)
                                Image::set_phase_range_bits(img->rt_legacy_buf_phases, peer.first_phase, peer.last_phase);
                            else
                                img->rt_legacy_buf_bounded = false;
                        } else if (peer_ok) {
                            Image::set_phase_range_bits(img->rt_legacy_img_phases, peer.first_phase, peer.last_phase);
                        } else {
                            img->rt_legacy_img_bounded = false;
                        }
                    }
            }
            img->memory_class = memory::MemClass::Target;
            img->memory_alloc_kind = CensusAllocKind::RtPoolPlanned;
            backing->add_member(img);
            g_image_bytes.fetch_add(int64_t(req.size), std::memory_order_relaxed);
            g_rt_pool_logical_bytes.fetch_add(int64_t(req.size), std::memory_order_relaxed);
            g_rt_pool_contig.fetch_add(1, std::memory_order_relaxed);
            if (__builtin_expect(fault_history_.enabled(), 0))
                fault_history_.on_image_create(
                    {img->image_id, reinterpret_cast<uint64_t>(img->image), reinterpret_cast<uint64_t>(img->memory),
                     img->memory_offset, img->memory_bytes, img->guest_va, img->guest_bytes, img->width, img->height,
                     img->depth, img->dxgi_format, int32_t(img->format), 1, 0, nullptr},
                    0, snapshot_queues());
            if (__builtin_expect(placed_census_enabled(), 0))
                placed_census_.on_image_allocated(*img, it.d3d_desc, memory::MemClass::Target,
                                                  CensusAllocKind::RtPoolPlanned, 0, backing->bytes, pl.offset,
                                                  req.size);
        } else {
            if (!create_vk_img(false, req, ded_req))
                stop_loudly("RT pool dedicated vkCreateImage failed", 0);
            uint32_t mem_type = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mem_type == UINT32_MAX)
                mem_type = find_memory_type(req.memoryTypeBits, 0);
            VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
            dai.image = img->image;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = mem_type;
            ai.pNext = &dai;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            if (gpu_memory_.card().allocate(memory::MemClass::Target, ai, &mem) != VK_SUCCESS || !mem)
                stop_loudly("RT pool dedicated image vkAllocateMemory failed", 0);
            if (vkBindImageMemory(device_, img->image, mem, 0) != VK_SUCCESS)
                stop_loudly("RT pool dedicated vkBindImageMemory failed", 0);
            img->memory = mem;
            img->memory_offset = 0;
            img->memory_bytes = req.size;
            img->rt_pool_backing.reset();
            img->rt_pool_planned = true;
            img->rt_pool_shared_memory = false;
            img->rt_pool_is_placed_alias = false;
            img->rt_pool_overlaps_buffer = false;
            img->rt_pool_peer_img_phases_bounded = true;
            img->rt_pool_peer_buf_phases_bounded = true;
            std::memset(img->rt_pool_peer_img_phases, 0, sizeof(img->rt_pool_peer_img_phases));
            std::memset(img->rt_pool_peer_buf_phases, 0, sizeof(img->rt_pool_peer_buf_phases));
            img->memory_class = memory::MemClass::Target;
            img->memory_alloc_kind = CensusAllocKind::RtPoolPlanned;
            g_image_bytes.fetch_add(int64_t(req.size), std::memory_order_relaxed);
            g_rt_pool_logical_bytes.fetch_add(int64_t(req.size), std::memory_order_relaxed);
            g_rt_pool_contig.fetch_add(1, std::memory_order_relaxed);
            g_dedicated_allocs.fetch_add(1, std::memory_order_relaxed);
            g_dedicated_bytes.fetch_add(int64_t(req.size), std::memory_order_relaxed);
            rt_pool_backing_bytes_.fetch_add(req.size, std::memory_order_relaxed);
            if (__builtin_expect(fault_history_.enabled(), 0))
                fault_history_.on_image_create({img->image_id, reinterpret_cast<uint64_t>(img->image),
                                                reinterpret_cast<uint64_t>(img->memory), 0, img->memory_bytes,
                                                img->guest_va, img->guest_bytes, img->width, img->height, img->depth,
                                                img->dxgi_format, int32_t(img->format), 1, 0, nullptr},
                                               0, snapshot_queues());
            if (__builtin_expect(placed_census_enabled(), 0))
                placed_census_.on_image_allocated(*img, it.d3d_desc, memory::MemClass::Target,
                                                  CensusAllocKind::RtPoolPlanned, 0, req.size, 0, req.size);
        }
    }

    if (!ext_bufs.empty())
        gpu_memory_.register_external_buffers(ext_bufs);
}

void VkDeviceContext::unregister_rt_pool_buffers(std::span<const uint64_t> vas,
                                                 std::span<const std::pair<uint64_t, uint64_t>> ranges) {
    if (!vas.empty() && gpu_memory_ready_)
        gpu_memory_.unregister_external_buffers(vas);
    if (!ranges.empty()) {
        std::vector<memory::GpuMemory::UnmapRange> unmap_ranges;
        unmap_ranges.reserve(ranges.size());
        for (const auto& [va, bytes] : ranges) {
            if (va && bytes)
                unmap_ranges.push_back({va, bytes, UINT64_MAX});
        }
        if (!unmap_ranges.empty())
            evict_buffer_views_in_ranges(unmap_ranges.data(), unmap_ranges.size());
    }
}

void VkDeviceContext::retire_pooled_buffer(RtPooledBuffer* buf) {
    if (!buf)
        return;
    const uint64_t submitted = submitted_serial();
    {
        std::lock_guard<std::mutex> lock(deferred_mutex_);
        if (completed_serial() < submitted) {
            deferred_pooled_buffers_.emplace_back(submitted, buf);
            uint64_t prev_min = deferred_min_ticket_.load(std::memory_order_relaxed);
            while (submitted < prev_min &&
                   !deferred_min_ticket_.compare_exchange_weak(prev_min, submitted, std::memory_order_release,
                                                               std::memory_order_relaxed))
                ;
            return;
        }
    }
    delete buf;
}

Image* VkDeviceContext::create_image(const D3D12ResourceDesc& game_desc, std::string& why, bool streaming) {
    gpu_memory_.card().assert_same_process("VkDeviceContext::create_image", memory::MemClass::Texture);
    char buf[256];
    auto* img = new Image(this);
    VkImageCreateInfo ici{};
    VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    if (!prepare_image(game_desc, *img, ici, fmt_list, why)) {
        img->release();
        return nullptr;
    }
    if (!img->direct_detile && !check_image_format_properties(ici, fmt_list)) {
        std::snprintf(buf, sizeof buf, "image %ux%ux%u x%u layers, %u samples of DXGI format %u is unsupported",
                      img->width, img->height, img->depth, img->layers, img->samples, img->dxgi_format);
        why = buf;
        img->release();
        return nullptr;
    }
    img->create_flags = ici.flags;
    if (vkCreateImage(device_, &ici, nullptr, &img->image) != VK_SUCCESS) {
        why = "vkCreateImage failed";
        img->release();
        return nullptr;
    }
    VkImageMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
    ri.image = img->image;
    VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req};
    vkGetImageMemoryRequirements2(device_, &ri, &req2);
    const VkMemoryRequirements& req = req2.memoryRequirements;
    const bool is_rt_or_depth =
        (img->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0;
    // The driver's preference for a block of its own is for images the GPU writes (render targets, depth, the game's
    // unordered access); a sampled texture the detile writes through the storage use the host added suballocates.
    const bool guest_gpu_written = (game_desc.flags & 7u) != 0; // ALLOW_RENDER_TARGET | DEPTH_STENCIL | UNORDERED
    const bool prefer_dedicated = ded_req.requiresDedicatedAllocation == VK_TRUE ||
                                  (guest_gpu_written && ded_req.prefersDedicatedAllocation == VK_TRUE);
    const memory::MemClass cls = is_rt_or_depth ? memory::MemClass::Target
                                 : streaming    ? memory::MemClass::Streamed
                                                : memory::MemClass::Texture;
    if (!alloc_image_memory(img, req, prefer_dedicated, cls) ||
        vkBindImageMemory(device_, img->image, img->memory, img->memory_offset) != VK_SUCCESS) {
        const ImageMemoryStats ms = image_memory_stats();
        std::snprintf(
            buf, sizeof buf,
            "out of video memory for an image of %llu MiB (images: %llu, %llu MiB; placed %llu, %llu MiB; "
            "aliased %llu, %llu MiB; ded %llu, %llu MiB; slabs %llu, %llu/%llu MiB)",
            static_cast<unsigned long long>(req.size >> 20), static_cast<unsigned long long>(ms.live),
            static_cast<unsigned long long>(ms.live_bytes >> 20), static_cast<unsigned long long>(ms.placed),
            static_cast<unsigned long long>(ms.placed_bytes >> 20), static_cast<unsigned long long>(ms.aliased),
            static_cast<unsigned long long>(ms.aliased_bytes >> 20),
            static_cast<unsigned long long>(ms.dedicated_allocs),
            static_cast<unsigned long long>(ms.dedicated_bytes >> 20), static_cast<unsigned long long>(ms.slab_count),
            static_cast<unsigned long long>(ms.slab_used_bytes >> 20),
            static_cast<unsigned long long>(ms.slab_alloc_bytes >> 20));
        why = buf;
        img->release();
        return nullptr;
    }
    if (__builtin_expect(fault_history_.enabled(), 0))
        fault_history_.on_image_create({img->image_id, reinterpret_cast<uint64_t>(img->image),
                                        reinterpret_cast<uint64_t>(img->memory), img->memory_offset, img->memory_bytes,
                                        img->guest_va, img->guest_bytes, img->width, img->height, img->depth,
                                        img->dxgi_format, int32_t(img->format), 0, 0, nullptr},
                                       0, snapshot_queues());
    if (__builtin_expect(placed_census_enabled(), 0))
        placed_census_.on_image_allocated(*img, game_desc, img->memory_class, img->memory_alloc_kind,
                                          img->memory_block_id, img->memory_block_capacity, img->memory_offset,
                                          req.size);
    if (__builtin_expect(GfxAuditor::audit_textures_enabled(), 0))
        GfxAuditor::instance().on_image_created(auditor_texture_info(*img));
    return img;
}

uint64_t VkDeviceContext::query_image_memory_requirements_bytes(const D3D12ResourceDesc& desc) const {
    if (!device_)
        return 0;
    Image dummy{Image::ScratchTag{}};
    VkImageCreateInfo ici{};
    VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    std::string why;
    if (!const_cast<VkDeviceContext*>(this)->prepare_image(desc, dummy, ici, fmt_list, why))
        return 0;
    if (!check_image_format_properties(ici, fmt_list))
        return 0;
    VkImage vk_img = VK_NULL_HANDLE;
    if (vkCreateImage(device_, &ici, nullptr, &vk_img) != VK_SUCCESS)
        return 0;
    VkImageMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
    ri.image = vk_img;
    VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetImageMemoryRequirements2(device_, &ri, &req2);
    vkDestroyImage(device_, vk_img, nullptr);
    return req2.memoryRequirements.size;
}

void VkDeviceContext::query_planned_image_memory_requirements(const D3D12ResourceDesc& desc, RtPlannedMemoryReqs& out) {
    out = {};
    if (!device_)
        return;
    Image dummy{Image::ScratchTag{}};
    VkImageCreateInfo ici{};
    VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    std::string why;
    if (!prepare_image(desc, dummy, ici, fmt_list, why))
        return;
    ici.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
    if (!check_image_format_properties(ici, fmt_list))
        return;
    out.vk_format = static_cast<uint32_t>(ici.format);
    out.vk_usage = static_cast<uint32_t>(ici.usage);
    out.vk_create_flags = static_cast<uint32_t>(ici.flags);
    VkImage vk_img = VK_NULL_HANDLE;
    if (vkCreateImage(device_, &ici, nullptr, &vk_img) != VK_SUCCESS)
        return;
    VkImageMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
    ri.image = vk_img;
    VkMemoryDedicatedRequirements ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded};
    vkGetImageMemoryRequirements2(device_, &ri, &req2);
    vkDestroyImage(device_, vk_img, nullptr);
    out.alias_size = req2.memoryRequirements.size;
    out.alias_alignment = req2.memoryRequirements.alignment;
    out.memory_type_bits = req2.memoryRequirements.memoryTypeBits;
    out.requires_dedicated = (ded.requiresDedicatedAllocation == VK_TRUE);
    out.prefers_dedicated = (ded.prefersDedicatedAllocation == VK_TRUE);
}

void VkDeviceContext::query_planned_buffer_memory_requirements(uint64_t bytes, RtPlannedMemoryReqs& out) const {
    out = {};
    if (!device_ || !bytes)
        return;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = gpu_memory_.external_buffer_usage();
    gpu_memory_.card().share_between_queues(bi);
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device_, &bi, nullptr, &buf) != VK_SUCCESS)
        return;
    VkBufferMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
    ri.buffer = buf;
    VkMemoryDedicatedRequirements ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded};
    vkGetBufferMemoryRequirements2(device_, &ri, &req2);
    vkDestroyBuffer(device_, buf, nullptr);
    out.alias_size = req2.memoryRequirements.size;
    // Keep 4 KiB page alignment on pooled buffers for clean page-granularity aliasing in the RT pool planner.
    out.alias_alignment = std::max<uint64_t>(req2.memoryRequirements.alignment, kRtPlanRangeTableAlign);
    out.memory_type_bits = req2.memoryRequirements.memoryTypeBits;
    out.requires_dedicated = (ded.requiresDedicatedAllocation == VK_TRUE);
    out.prefers_dedicated = (ded.prefersDedicatedAllocation == VK_TRUE);
    out.vk_usage = static_cast<uint32_t>(bi.usage);
}

ImageView* VkDeviceContext::get_view(Image* img, const ViewKey& key, std::string& why) {
    {
        std::lock_guard<std::mutex> lock(img->views_mutex);
        for (ImageView* v : img->views)
            if (v->key == key) {
                if (__builtin_expect(!img->streamed_managed && GfxAuditor::mip_stall_audit_enabled(), 0))
                    GfxAuditor::instance().on_image_view(auditor_texture_info(*img), key.req_mip_ranged,
                                                         key.req_most_mip, key.empty_mip_range);
                return v;
            }
    }
    const uint64_t total_layers = uint64_t(img->layers) * uint64_t(img->depth);
    if (key.mip_count == 0 || key.layer_count == 0 || key.base_mip > img->mips ||
        key.mip_count > img->mips - key.base_mip || uint64_t(key.base_layer) > total_layers ||
        uint64_t(key.layer_count) > total_layers - uint64_t(key.base_layer)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "view of mips %u+%u layers %u+%u outside an image of %u mips, %u layers",
                      key.base_mip, key.mip_count, key.base_layer, key.layer_count, img->mips, img->layers);
        why = buf;
        return nullptr;
    }
    if (!img->allows_view_format(key.format)) {
        char buf[192];
        std::snprintf(buf, sizeof buf,
                      "view format %d is not in image format %d's compatible view list (dxgi %u, flags 0x%x)",
                      int(key.format), int(img->format), img->dxgi_format, unsigned(img->create_flags));
        why = buf;
        return nullptr;
    }
    if (key.empty_mip_range) {
        // MINLOD-1: Empty guest SRV mip range publishes a null sampled descriptor without creating a VkImageView,
        // while preserving the ImageView & ViewKey on img->views for dedup and streaming promotion rebind.
        std::lock_guard<std::mutex> lock(img->views_mutex);
        for (ImageView* existing : img->views)
            if (existing->key == key)
                return existing;
        auto* v = new ImageView();
        v->image = img;
        v->key = key;
        v->view = VK_NULL_HANDLE;
        auto [index, gen] = views_.insert(v);
        if (index == 0) {
            delete v;
            why = "view table full";
            return nullptr;
        }
        v->table_index = index;
        v->table_generation = gen;
        img->views.push_back(v);
        if (__builtin_expect(!img->streamed_managed && GfxAuditor::mip_stall_audit_enabled(), 0))
            GfxAuditor::instance().on_image_view(auditor_texture_info(*img), key.req_mip_ranged, key.req_most_mip,
                                                 key.empty_mip_range);
        return v;
    }
    if (key.has_min_lod()) {
        if (!caps_.has_image_view_min_lod) {
            why = "ResourceMinLODClamp requires VK_EXT_image_view_min_lod (minLod feature)";
            return nullptr;
        }
        const float ml = key.min_lod();
        const float max_ml = static_cast<float>(key.base_mip + key.mip_count - 1u);
        if (!std::isfinite(ml) || ml < 0.0f || ml > max_ml) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "view min_lod %g outside accessible mip range [0, %g] (base %u, count %u)",
                          ml, max_ml, key.base_mip, key.mip_count);
            why = buf;
            return nullptr;
        }
    }
    // Validate view parameters up front, but defer vkCreateImageView until ensure_image_view() (RTV/DSV/DLSS only).
    // Under VK_EXT_descriptor_heap, SRV/UAV descriptors encode directly from VkImageViewCreateInfo and never touch
    // ImageView::view, eliminating ~90-99% of vkCreateImageView / vkDestroyImageView driver mutex contention.
    {
        std::lock_guard<std::mutex> lock(img->views_mutex);
        for (ImageView* existing : img->views) {
            if (existing->key == key)
                return existing;
        }
        auto* v = new ImageView();
        v->image = img;
        v->key = key;
        v->view = VK_NULL_HANDLE;
        auto [index, gen] = views_.insert(v);
        if (index == 0) {
            delete v;
            why = "view table full";
            return nullptr;
        }
        v->table_index = index;
        v->table_generation = gen;
        img->views.push_back(v);
        if (__builtin_expect(!img->streamed_managed && GfxAuditor::mip_stall_audit_enabled(), 0))
            GfxAuditor::instance().on_image_view(auditor_texture_info(*img), key.req_mip_ranged, key.req_most_mip,
                                                 key.empty_mip_range);
        return v;
    }
}

VkImageView VkDeviceContext::ensure_image_view(ImageView* v, std::string* why) {
    if (!v || !v->image || !v->image->image || v->key.empty_mip_range)
        return VK_NULL_HANDLE;
    VkImageView cur = __atomic_load_n(&v->view, __ATOMIC_ACQUIRE);
    if (__builtin_expect(cur != VK_NULL_HANDLE, 1))
        return cur;
    const Image* img = v->image;
    const ViewKey& key = v->key;
    const VkFormatFeatureFlags2 feat = format_features(key.format);
    const bool sampled_only = key.has_swizzle() || key.has_min_lod();
    VkImageUsageFlags usage = img->usage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    if ((img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && (feat & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
        usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!sampled_only && (img->usage & VK_IMAGE_USAGE_STORAGE_BIT) && (feat & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT))
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (!sampled_only && (img->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
        (feat & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT))
        usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (!sampled_only && (img->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
        (feat & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))
        usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    VkImageViewUsageCreateInfo uci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    uci.usage = usage;
    VkImageViewMinLodCreateInfoEXT mlci{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.pNext = &uci;
    if (key.has_min_lod()) {
        mlci.minLod = key.min_lod();
        mlci.pNext = vci.pNext;
        vci.pNext = &mlci;
    }
    vci.image = img->image;
    vci.viewType = key.type;
    vci.format = key.format;
    vci.components = key.vk_components();
    vci.subresourceRange = {key.aspect, key.base_mip, key.mip_count, key.base_layer, key.layer_count};
    VkImageView created = VK_NULL_HANDLE;
    const VkResult result = vkCreateImageView(device_, &vci, nullptr, &created);
    if (result != VK_SUCCESS) {
        if (why) {
            *why = "vkCreateImageView failed: " + std::to_string(int(result));
            return VK_NULL_HANDLE;
        }
        stop_loudly("lazy vkCreateImageView failed for attachment/DLSS view", 0);
    }
    VkImageView expected = VK_NULL_HANDLE;
    if (!__atomic_compare_exchange_n(&v->view, &expected, created, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        vkDestroyImageView(device_, created, nullptr);
        return expected;
    }
    return created;
}

void Image::check_heap_access() const {
    if (graphics_only)
        stop_loudly("a graphics-only image (DENY_SHADER_RESOURCE, no unordered access) reached a shader heap", 0);
}

namespace {
struct HeapImageViewCreateBundle {
    VkImageViewUsageCreateInfo uci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    VkImageViewMinLodCreateInfoEXT mlci{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
};

void build_heap_image_view_ci(const VkDeviceContext& ctx, const Image& img, const ViewKey& key, bool storage,
                              HeapImageViewCreateBundle& out) {
    out.uci.usage = storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
    out.vci.pNext = &out.uci;
    if (!storage && key.has_min_lod()) {
        if (!ctx.supports_image_view_min_lod())
            stop_loudly("heap image descriptor with ResourceMinLODClamp requires VK_EXT_image_view_min_lod", 0);
        const float ml = key.min_lod();
        const float max_ml = static_cast<float>(key.base_mip + key.mip_count - 1u);
        if (!std::isfinite(ml) || ml < 0.0f || ml > max_ml) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "heap image descriptor min_lod %g outside accessible mip range [0, %g]", ml,
                          max_ml);
            stop_loudly(buf, 0);
        }
        out.mlci.minLod = ml;
        out.mlci.pNext = out.vci.pNext;
        out.vci.pNext = &out.mlci;
    }
    out.vci.image = img.image;
    out.vci.viewType = key.type;
    out.vci.format = key.format;
    if (!storage)
        out.vci.components = key.vk_components();
    out.vci.subresourceRange = {key.aspect, key.base_mip, key.mip_count, key.base_layer, key.layer_count};
}
void build_heap_image_view_ci(const VkDeviceContext& ctx, const ImageView& v, bool storage,
                              HeapImageViewCreateBundle& out) {
    build_heap_image_view_ci(ctx, *v.image, v.key, storage, out);
}
} // namespace

uint32_t VkDeviceContext::heap_index(ImageView* v, bool storage) {
    v->image->check_heap_access();
    std::atomic<uint32_t>& slot = storage ? v->heap_storage : v->heap_sampled;
    if (const uint32_t h = slot.load(std::memory_order_acquire))
        return h;
    Image* img = v->image;
    std::lock_guard<std::mutex> lock(img->views_mutex);
    if (const uint32_t h = slot.load(std::memory_order_relaxed))
        return h;
    const VkImageUsageFlags want = storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkFormatFeatureFlags2 feat = format_features(v->key.format);
    const VkFormatFeatureFlags2 need =
        storage ? VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT : VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
    if (!storage && v->key.empty_mip_range) {
        // MINLOD-1: Empty mip range returns zero via null sampled descriptor while keeping v as the slot owner so
        // streaming promotion can rebind the slot if mip availability changes.
        const uint32_t h = heaps_.add_image(nullptr, false, completed_serial(), v);
        if (__builtin_expect(!img->streamed_managed && GfxAuditor::audit_textures_enabled(), 0))
            GfxAuditor::instance().on_bindless_slot(auditor_texture_info(*img), h);
        slot.store(h, std::memory_order_release);
        return h;
    }
    if (storage && img->depth_with_storage) {
        const uint32_t h = heaps_.add_image(nullptr, true, completed_serial(), v);
        heaps_.mark_storage_twin(h);
        if (__builtin_expect(fault_history_.enabled(), 0))
            fault_history_.on_desc_add(h, img->image_id, img->guest_va, img->guest_bytes,
                                       reinterpret_cast<uint64_t>(img->image), reinterpret_cast<uint64_t>(img->memory),
                                       true, 0, snapshot_queues());
        slot.store(h, std::memory_order_release);
        return h;
    }
    if (!(img->usage & want) || !(feat & need)) {
        char buf[320];
        std::snprintf(buf, sizeof buf, "a %s view of an image whose usage 0x%x or view format %d does not allow it",
                      storage ? "storage (UAV)" : "sampled (SRV)", unsigned(img->usage), int(v->key.format));
        stop_loudly(buf, 0);
    }
    HeapImageViewCreateBundle bundle{};
    build_heap_image_view_ci(*this, *v, storage, bundle);
    const uint32_t h =
        heaps_.add_image(&bundle.vci, storage, completed_serial(), v, DescriptorHeapStore::Publish::FreshOnly);
    if (heaps_.recycled(h))
        publish_recycled_image_slot(h, img, bundle.vci, storage);
    if (__builtin_expect(fault_history_.enabled(), 0))
        fault_history_.on_desc_add(h, img->image_id, img->guest_va, img->guest_bytes,
                                   reinterpret_cast<uint64_t>(img->image), reinterpret_cast<uint64_t>(img->memory),
                                   storage, 0, snapshot_queues());
    // A program can now read or write it without any recording naming it: leave UNDEFINED at the next submission.
    // Queued whatever its state: only the submit side reads `initialized`, once per new view.
    // StreamedTextureManager owns layout transitions for its images directly.
    if (!img->streamed_managed)
        needs_initialisation(img);
    if (__builtin_expect(!img->streamed_managed && GfxAuditor::audit_textures_enabled(), 0))
        GfxAuditor::instance().on_bindless_slot(auditor_texture_info(*img), h);
    slot.store(h, std::memory_order_release);
    return h;
}

void VkDeviceContext::encode_sampled_view_bytes(const Image* img, const ViewKey* key,
                                                std::vector<uint8_t>& out_bytes) const {
    out_bytes.resize(heaps_.image_stride());
    if (!img || !key || key->empty_mip_range) {
        heaps_.encode_image_descriptor(nullptr, false, out_bytes.data());
        return;
    }
    HeapImageViewCreateBundle bundle{};
    build_heap_image_view_ci(*this, *img, *key, false, bundle);
    heaps_.encode_image_descriptor(&bundle.vci, false, out_bytes.data());
}

void VkDeviceContext::publish_recycled_image_slot(uint32_t index, Image* img, const VkImageViewCreateInfo& vci,
                                                  bool storage) {
    std::vector<uint8_t> bytes(heaps_.image_stride());
    heaps_.encode_image_descriptor(&vci, storage, bytes.data());
    // Pins the index against premature CPU null-write / recycling until the fixup that writes it retires, without
    // marking an owner-replacement rebind (`rebind_inflight_` stays 0 so recording witnesses remain valid).
    heaps_.begin_publish(index);
    img->retain();
    std::lock_guard<std::mutex> lock(stale_mutex_);
    const uint64_t seq = rebind_seq_.fetch_add(1, std::memory_order_acq_rel) + 1u;
    pending_rebinds_.push_back(
        PendingDescriptorRebind{index, img, nullptr, std::move(bytes), /*is_publish=*/true, VK_NULL_HANDLE, 0u, seq});
}

void prepare_rebind_descriptor_offlock(VkDeviceContext* ctx, ImageView* new_view, bool storage,
                                       std::vector<uint8_t>& out_bytes) {
    new_view->image->check_heap_access();
    if (!storage && new_view->key.empty_mip_range) {
        if (__builtin_expect(GfxAuditor::audit_textures_enabled(), 0))
            GfxAuditor::instance().on_null_tsharp_bind(new_view->image->guest_va, 0, false, "rebind_empty_mip_range");
        out_bytes.resize(ctx->descriptor_heaps().image_stride());
        ctx->descriptor_heaps().encode_image_descriptor(nullptr, false, out_bytes.data());
        return;
    }
    Image* img = new_view->image;
    const VkImageUsageFlags want = storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkFormatFeatureFlags2 feat = ctx->format_features(new_view->key.format);
    const VkFormatFeatureFlags2 need =
        storage ? VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT : VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
    if (!(img->usage & want) || !(feat & need)) {
        char buf[320];
        std::snprintf(buf, sizeof buf, "rebind of a %s view whose usage 0x%x or view format %d does not allow it",
                      storage ? "storage (UAV)" : "sampled (SRV)", unsigned(img->usage), int(new_view->key.format));
        stop_loudly(buf, 0);
    }
    HeapImageViewCreateBundle bundle{};
    build_heap_image_view_ci(*ctx, *new_view, storage, bundle);
    out_bytes.resize(ctx->descriptor_heaps().image_stride());
    ctx->descriptor_heaps().encode_image_descriptor(&bundle.vci, storage, out_bytes.data());
}

void VkDeviceContext::rebind_heap_index(uint32_t index, ImageView* new_view, Image* old_image, bool storage) {
    new_view->image->check_heap_access();
    Image* img = new_view->image;
    std::vector<uint8_t> bytes;
    if (const auto* pre = g_tls_preencoded_descs) {
        for (const PreencodedImageDescriptor& e : *pre) {
            if (e.view == new_view && e.storage == storage && !e.bytes.empty()) {
                bytes = e.bytes;
                break;
            }
        }
    }
    if (bytes.empty())
        prepare_rebind_descriptor_offlock(this, new_view, storage, bytes);
    {
        std::lock_guard<std::mutex> vl(img->views_mutex);
        std::atomic<uint32_t>& slot = storage ? new_view->heap_storage : new_view->heap_sampled;
        const uint32_t cur = slot.load(std::memory_order_relaxed);
        if (cur == 0) {
            slot.store(index, std::memory_order_release);
        } else if (cur != index) {
            auto& extra = storage ? new_view->extra_heap_storage : new_view->extra_heap_sampled;
            if (std::find(extra.begin(), extra.end(), index) == extra.end())
                extra.push_back(index);
        }
    }
    if (old_image) {
        std::lock_guard<std::mutex> ovl(old_image->views_mutex);
        for (ImageView* ov : old_image->views) {
            if (ov == new_view)
                continue;
            std::atomic<uint32_t>& oslot = storage ? ov->heap_storage : ov->heap_sampled;
            uint32_t expected = index;
            oslot.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel);
            auto& oextra = storage ? ov->extra_heap_storage : ov->extra_heap_sampled;
            std::erase(oextra, index);
        }
    }
    heaps_.begin_rebind(index, new_view);
    if (__builtin_expect(GfxAuditor::mip_stall_audit_enabled(), 0))
        GfxAuditor::instance().on_bindless_rebind(index, old_image ? old_image->image_id : 0,
                                                  auditor_texture_info(*img));
    if (__builtin_expect(fault_history_.enabled(), 0))
        fault_history_.on_desc_add(index, img->image_id, img->guest_va, img->guest_bytes,
                                   reinterpret_cast<uint64_t>(img->image), reinterpret_cast<uint64_t>(img->memory),
                                   storage, 0, snapshot_queues());
    needs_initialisation(img);
    img->retain();
    if (old_image)
        old_image->retain();
    {
        std::lock_guard<std::mutex> lock(stale_mutex_);
        const uint64_t seq = rebind_seq_.fetch_add(1, std::memory_order_acq_rel) + 1u;
        pending_rebinds_.push_back(PendingDescriptorRebind{index, img, old_image, std::move(bytes),
                                                           /*is_publish=*/false, VK_NULL_HANDLE, 0u, seq});
    }
}

bool VkDeviceContext::rebind_streamed_heap_slot(uint32_t index, uint64_t expected_alloc_gen, uint64_t update_seq,
                                                Image* new_img, ImageView* new_view, Image* old_img,
                                                std::vector<uint8_t> bytes, VkSemaphore wait_sem, uint64_t wait_val) {
    // Hold stale_mutex_ across BOTH begin_rebind_if_matching (heaps_.mutex_ is a leaf lock) and
    // pending_rebinds_.push_back so the order in pending_rebinds_ is strictly identical to update_seq order even when
    // multiple threads concurrently publish or reclaim updates for the same slot.
    std::lock_guard<std::mutex> lock(stale_mutex_);
    if (!heaps_.begin_rebind_if_matching(index, expected_alloc_gen, update_seq, new_view))
        return false;
    if (new_img)
        new_img->retain();
    if (old_img)
        old_img->retain();
    const uint64_t seq = rebind_seq_.fetch_add(1, std::memory_order_acq_rel) + 1u;
    pending_rebinds_.push_back(PendingDescriptorRebind{index, new_img, old_img, std::move(bytes), /*is_publish=*/false,
                                                       wait_sem, wait_val, seq});
    return true;
}

Sampler* VkDeviceContext::get_sampler(const VkSamplerCreateInfo& info, uint64_t key_hash) {
    std::lock_guard<std::mutex> lock(sampler_mutex_);
    for (Sampler* s : sampler_list_)
        if (s->key_hash == key_hash)
            return s;
    auto* s = new Sampler();
    s->key_hash = key_hash;
    if (vkCreateSampler(device_, &info, nullptr, &s->sampler) != VK_SUCCESS) {
        delete s;
        return nullptr;
    }
    auto [index, gen] = samplers_.insert(s);
    s->table_index = index;
    s->table_generation = gen;
    sampler_list_.push_back(s);
    return s;
}

} // namespace host::gfx
