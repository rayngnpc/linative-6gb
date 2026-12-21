#include "gfx/gpu_detile.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "gfx/xg_layout.h"

namespace host::gfx {

namespace {

constexpr uint32_t kSpirv[] = {
#include "detile_comp.inc"
};
constexpr uint32_t kSpirvImages[] = {
#include "detile_images_comp.inc"
};
constexpr uint32_t kSpirvImagesHeap[] = {
#include "detile_images_heap_comp.inc"
};
constexpr uint32_t kViewsPerKind = 16; // detile.comp's planes[] and volumes[]

// The unsigned format of an element's size: what the storage path's views are.
VkFormat element_format(uint32_t bpe) noexcept {
    switch (bpe) {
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

uint32_t infer_format_bytes_per_element(VkFormat format) noexcept {
    switch (format) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8_SRGB:
        return 1;
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
    case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
    case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
    case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
    case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
    case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
        return 2;
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return 4;
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
        return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC2_SRGB_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC3_SRGB_BLOCK:
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return 16;
    default:
        return 0;
    }
}

// detile.comp's Job, with the two addresses relative until record() adds them: src to the texture's tiled bytes (a
// paged texture's: to the job buffer, where its page table is) and dst to the output buffer.
struct Job {
    uint64_t src, dst;
    uint32_t first_group, units_x, rows, slices;
    uint32_t z_stride, row_pitch, tiles_x, tile_bytes;
    uint32_t shape, origin, lut_xy, lut_z_width;
    uint32_t src_base_page, src_page_off, page_count, pad;
};
static_assert(sizeof(Job) == 80 && sizeof(Job) % 16 == 0); // std430: the array's stride; each job 16-byte aligned

constexpr uint64_t kPage = 64ull << 10;

// The absolute address of a job's source.
uint64_t job_src(const Job& j, const DetileSource& t, const DetileBuffer& jobs) {
    return j.src + (j.page_count ? jobs.address : t.tiled);
}

// Why a paged subresource whose base is `base` bytes past page_bdas[0]'s start and whose reads end `end` bytes past
// its base cannot be read through a table of `pages` pages; nullptr when it can (detile.comp: the offsets of the
// subresource and the page's byte offset added in 32 bits, the page index within the table).
const char* paged_fault(uint64_t base, uint64_t end, uint64_t pages) {
    if (end > UINT32_MAX - 0xffffull)
        return "a paged subresource whose reads reach past 4 GiB";
    if (base + end > pages * kPage)
        return "a paged subresource read past its page table";
    return nullptr;
}

struct Push {
    VkDeviceAddress jobs, luts;
    uint32_t job_count, groups_x;
};
static_assert(sizeof(Push) == 24);

constexpr uint32_t kGroupsX = 32768; // workgroups per dispatch row (under every device's 65,535)

[[noreturn]] void stop_plan(const char* what, uint32_t texture, uint32_t sub, uint64_t value) {
    char buf[600];
    std::snprintf(buf, sizeof buf, "gpu detile: %s (texture %u of the batch, subresource %u: %llu)", what, texture, sub,
                  static_cast<unsigned long long>(value));
    stop_loudly(buf, 0);
}

// Monotonic generation bumped on GpuDetiler::destroy() so thread-local addressing caches never alias a recreated
// detiler instance at the same memory address.
std::atomic<uint64_t> g_detiler_cache_gen{1};

// Thread-local pre-baked job/dispatch state prepared by vk_detile.cpp off q0_submit_mutex_ and consumed immediately
// by record_into_images_with_views() / record() under q0_submit_mutex_. Tagged by (jobs.address, output_count[,
// linear]) so standalone callers and tests always take the direct path cleanly.
struct PreparedStorageChunk {
    uint32_t first_job = 0;
    uint32_t job_count = 0;
    uint32_t groups = 0;
    uint32_t plane_offset = 0;
    uint32_t vol_offset = 0;
    uint8_t plane_count = 0;
    uint8_t vol_count = 0;
};

struct PreparedStorageState {
    VkDeviceAddress jobs_addr = 0;
    size_t output_count = 0;
    std::vector<PreparedStorageChunk> chunks;
    std::vector<VkDescriptorImageInfo> plane_slots; // kViewsPerKind entries per active chunk
    std::vector<VkDescriptorImageInfo> vol_slots;   // kViewsPerKind entries per chunk with vol_count > 0
};

struct PreparedBufferState {
    VkDeviceAddress jobs_addr = 0;
    VkDeviceAddress linear_addr = 0;
    size_t output_count = 0;
};

struct PreparedStorageHeapState {
    VkDeviceAddress jobs_addr = 0;
    size_t output_count = 0;
    uint32_t groups = 0;
};

thread_local PreparedStorageState g_tls_prepared_storage{};
thread_local PreparedStorageHeapState g_tls_prepared_storage_heap{};
thread_local PreparedBufferState g_tls_prepared_buffer{};

} // namespace

namespace detile_detail {

void prepare_storage_heap_jobs_off_lock(const DetilePlan& plan, std::span<const DetileSource> textures,
                                        std::span<const uint32_t> output_slots, const DetileBuffer& jobs) {
    g_tls_prepared_storage_heap.jobs_addr = 0;
    g_tls_prepared_storage_heap.output_count = 0;
    g_tls_prepared_storage_heap.groups = 0;
    if (plan.outputs.empty() || !jobs.map || !jobs.address || output_slots.size() < plan.outputs.size())
        return;
    const auto* src_jobs = reinterpret_cast<const Job*>(plan.jobs.data());
    auto* out = static_cast<Job*>(jobs.map);
    const size_t output_count = plan.outputs.size();
    const size_t job_bytes = output_count * sizeof(Job);
    if (plan.jobs.size() > job_bytes)
        std::memcpy(static_cast<uint8_t*>(jobs.map) + job_bytes, plan.jobs.data() + job_bytes,
                    plan.jobs.size() - job_bytes);
    uint32_t groups = 0;
    for (size_t i = 0; i < output_count; ++i) {
        const DetileOutput& o = plan.outputs[i];
        const bool volume = o.depth > 1 || textures[o.texture].desc.dimension == 4u;
        Job j = src_jobs[i];
        j.src = job_src(j, textures[o.texture], jobs);
        j.dst = (uint64_t(output_slots[i] & 0xffffffu)) | (volume ? (1ull << 24) : 0ull);
        j.units_x = o.width;
        j.first_group = groups;
        out[i] = j;
        groups += static_cast<uint32_t>((static_cast<uint64_t>(o.width) * o.height * o.depth + 63) / 64);
    }
    g_tls_prepared_storage_heap.jobs_addr = jobs.address;
    g_tls_prepared_storage_heap.output_count = output_count;
    g_tls_prepared_storage_heap.groups = groups;
}

void prepare_storage_jobs_off_lock(const DetilePlan& plan, std::span<const DetileSource> textures,
                                   std::span<const VkImageView> output_views, const DetileBuffer& jobs) {
    g_tls_prepared_storage.jobs_addr = 0;
    g_tls_prepared_storage.output_count = 0;
    g_tls_prepared_storage.chunks.clear();
    g_tls_prepared_storage.plane_slots.clear();
    g_tls_prepared_storage.vol_slots.clear();
    if (plan.outputs.empty() || !jobs.map || !jobs.address)
        return;

    const auto* src_jobs = reinterpret_cast<const Job*>(plan.jobs.data());
    auto* out = static_cast<Job*>(jobs.map);
    const size_t output_count = plan.outputs.size();
    const size_t job_bytes = output_count * sizeof(Job);
    if (plan.jobs.size() > job_bytes)
        std::memcpy(static_cast<uint8_t*>(jobs.map) + job_bytes, plan.jobs.data() + job_bytes,
                    plan.jobs.size() - job_bytes);

    const size_t est_chunks = (output_count + kViewsPerKind - 1) / kViewsPerKind;
    g_tls_prepared_storage.chunks.reserve(est_chunks);
    g_tls_prepared_storage.plane_slots.reserve(est_chunks * kViewsPerKind);

    for (size_t first = 0; first < output_count;) {
        uint32_t used[2] = {}, groups = 0;
        const uint32_t plane_off = static_cast<uint32_t>(g_tls_prepared_storage.plane_slots.size());
        uint32_t vol_off = UINT32_MAX;
        size_t end = first;
        for (; end < output_count; ++end) {
            const DetileOutput& o = plan.outputs[end];
            const bool volume = o.depth > 1 || textures[o.texture].desc.dimension == 4u;
            if (used[volume] == kViewsPerKind)
                break;
            const uint32_t slot = used[volume]++;
            if (!volume) {
                if (slot == 0)
                    g_tls_prepared_storage.plane_slots.resize(plane_off + kViewsPerKind);
                g_tls_prepared_storage.plane_slots[plane_off + slot] = {VK_NULL_HANDLE, output_views[end],
                                                                        VK_IMAGE_LAYOUT_GENERAL};
            } else {
                if (vol_off == UINT32_MAX) {
                    vol_off = static_cast<uint32_t>(g_tls_prepared_storage.vol_slots.size());
                    g_tls_prepared_storage.vol_slots.resize(vol_off + kViewsPerKind);
                }
                g_tls_prepared_storage.vol_slots[vol_off + slot] = {VK_NULL_HANDLE, output_views[end],
                                                                    VK_IMAGE_LAYOUT_GENERAL};
            }
            Job j = src_jobs[end];
            j.src = job_src(j, textures[o.texture], jobs);
            j.dst = slot | (volume ? 1u : 0u) << 8;
            j.units_x = o.width;
            j.first_group = groups;
            out[end] = j;
            groups += static_cast<uint32_t>((static_cast<uint64_t>(o.width) * o.height * o.depth + 63) / 64);
        }
        PreparedStorageChunk ch{};
        ch.first_job = static_cast<uint32_t>(first);
        ch.job_count = static_cast<uint32_t>(end - first);
        ch.groups = groups;
        ch.plane_offset = used[0] ? plane_off : UINT32_MAX;
        ch.vol_offset = vol_off;
        ch.plane_count = static_cast<uint8_t>(used[0]);
        ch.vol_count = static_cast<uint8_t>(used[1]);
        g_tls_prepared_storage.chunks.push_back(ch);
        first = end;
    }
    g_tls_prepared_storage.jobs_addr = jobs.address;
    g_tls_prepared_storage.output_count = output_count;
}

void prepare_buffer_jobs_off_lock(const DetilePlan& plan, std::span<const DetileSource> textures,
                                  const DetileBuffer& jobs, VkDeviceAddress linear) {
    g_tls_prepared_buffer.jobs_addr = 0;
    g_tls_prepared_buffer.linear_addr = 0;
    g_tls_prepared_buffer.output_count = 0;
    if (plan.outputs.empty() || !jobs.map || !jobs.address)
        return;

    const auto* src_jobs = reinterpret_cast<const Job*>(plan.jobs.data());
    auto* out = static_cast<Job*>(jobs.map);
    const size_t output_count = plan.outputs.size();
    const size_t job_bytes = output_count * sizeof(Job);
    for (size_t i = 0; i < output_count; ++i) {
        Job j = src_jobs[i];
        j.src = job_src(j, textures[plan.outputs[i].texture], jobs);
        j.dst += linear;
        out[i] = j;
    }
    if (plan.jobs.size() > job_bytes)
        std::memcpy(static_cast<uint8_t*>(jobs.map) + job_bytes, plan.jobs.data() + job_bytes,
                    plan.jobs.size() - job_bytes);
    g_tls_prepared_buffer.jobs_addr = jobs.address;
    g_tls_prepared_buffer.linear_addr = linear;
    g_tls_prepared_buffer.output_count = output_count;
}

void invalidate_prepared_jobs_off_lock() noexcept {
    g_tls_prepared_storage.jobs_addr = 0;
    g_tls_prepared_storage.output_count = 0;
    g_tls_prepared_storage_heap.jobs_addr = 0;
    g_tls_prepared_storage_heap.output_count = 0;
    g_tls_prepared_storage_heap.groups = 0;
    g_tls_prepared_buffer.jobs_addr = 0;
    g_tls_prepared_buffer.linear_addr = 0;
    g_tls_prepared_buffer.output_count = 0;
}

} // namespace detile_detail

VkBufferImageCopy DetileOutput::region(VkExtent3D texels) const {
    VkBufferImageCopy r{};
    r.bufferOffset = offset;
    r.bufferRowLength = row_pitch / bytes_per_element * block_width;
    r.bufferImageHeight = height * block_height;
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
    r.imageExtent = texels;
    return r;
}

bool GpuDetiler::make_buffer(uint64_t bytes, bool host_visible, DetileBuffer& out, bool host_cached) const {
    out = {};
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<uint64_t>(bytes, 16);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    card_->share_between_queues(bci);
    if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fl};
    ai.allocationSize = req.size;
    if (host_visible) {
        constexpr VkMemoryPropertyFlags kCoherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        ai.memoryTypeIndex =
            host_cached ? memory_type_(req.memoryTypeBits, kCoherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : UINT32_MAX;
        if (ai.memoryTypeIndex == UINT32_MAX)
            ai.memoryTypeIndex = memory_type_(req.memoryTypeBits, kCoherent);
    } else {
        ai.memoryTypeIndex = memory_type_(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    if (ai.memoryTypeIndex == UINT32_MAX ||
        card_->allocate(memory::MemClass::Internal, ai, &out.memory) != VK_SUCCESS ||
        vkBindBufferMemory(device_, out.buffer, out.memory, 0) != VK_SUCCESS ||
        (host_visible && vkMapMemory(device_, out.memory, 0, VK_WHOLE_SIZE, 0, &out.map) != VK_SUCCESS)) {
        release(out);
        return false;
    }
    VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bai.buffer = out.buffer;
    out.address = vkGetBufferDeviceAddress(device_, &bai);
    out.bytes = bytes;
    out.host_visible = host_visible;
    out.host_cached = host_cached;
    return true;
}

void GpuDetiler::release(DetileBuffer& b) const {
    if (b.slice_id) {
        release_slice(b);
        return;
    }
    if (b.buffer || b.memory) {
        if (card_)
            card_->free_async(b.memory, b.buffer);
        else if (b.buffer)
            vkDestroyBuffer(device_, b.buffer, nullptr);
    }
    b = {};
}

void GpuDetiler::set_q0_timeline(std::function<uint64_t()> completed, std::function<uint64_t()> hw_completed) const {
    std::lock_guard<std::mutex> lk(arena_mu_);
    q0_completed_ = std::move(completed);
    q0_hw_completed_ = std::move(hw_completed);
}

bool GpuDetiler::init_arenas() {
    VkPhysicalDeviceProperties props{};
    if (phys_)
        vkGetPhysicalDeviceProperties(phys_, &props);
    uint64_t copy_align = std::max<uint64_t>(256, props.limits.optimalBufferCopyOffsetAlignment);
    // Round up to power of two (optimalBufferCopyOffsetAlignment is already power-of-two per Vulkan spec).
    uint64_t linear_align = 256;
    while (linear_align < copy_align && linear_align < (64ull << 10))
        linear_align <<= 1;

    jobs_arena_ = {};
    jobs_arena_.host_visible = true;
    for (uint64_t cap : {kJobsArenaBytes, uint64_t(8ull << 20), uint64_t(4ull << 20)}) {
        if (make_buffer(cap, true, jobs_arena_.buf, /*host_cached=*/true))
            break;
    }
    jobs_arena_.ring.reset(jobs_arena_.buf.bytes, 256);

    linear_arena_ = {};
    linear_arena_.host_visible = false;
    for (uint64_t cap : {kLinearArenaBytes, uint64_t(32ull << 20), uint64_t(16ull << 20)}) {
        if (make_buffer(cap, false, linear_arena_.buf))
            break;
    }
    linear_arena_.ring.reset(linear_arena_.buf.bytes, linear_align);
    return true;
}

bool GpuDetiler::acquire_slice(uint64_t bytes, bool host_visible, DetileBuffer& out) const {
    out = {};
    const uint64_t need = std::max<uint64_t>(bytes, 16);
    {
        std::lock_guard<std::mutex> lk(arena_mu_);
        DetileArena& arena = host_visible ? jobs_arena_ : linear_arena_;
        if (arena.buf.buffer && need <= arena.buf.bytes) {
            LinearRingSlice slice{};
            uint64_t reclaimed = 0;
            auto fast_cb = [&]() -> uint64_t { return q0_completed_ ? q0_completed_() : 0; };
            auto hw_cb = [&]() -> uint64_t { return q0_hw_completed_ ? q0_hw_completed_() : 0; };
            const bool ok = arena.ring.acquire_reclaiming(need, slice, fast_cb, hw_cb, &reclaimed);
            if (reclaimed)
                arena_reclaims_.fetch_add(reclaimed, std::memory_order_relaxed);
            if (ok) {
                out.buffer = arena.buf.buffer;
                out.memory = VK_NULL_HANDLE;
                out.offset = slice.offset;
                out.address = arena.buf.address + slice.offset;
                out.map = arena.buf.map ? static_cast<uint8_t*>(arena.buf.map) + slice.offset : nullptr;
                out.bytes = slice.bytes;
                out.slice_id = slice.id;
                out.host_visible = arena.host_visible;
                out.host_cached = arena.buf.host_cached;
                arena_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
    }
    // Oversize batch or arena temporarily full under extreme in-flight burst (e.g. cold_view_budget routing a large
    // streaming burst onto the linear path): reuse the existing buffer pool for bounded overflows so repeated bursts
    // avoid synchronous vkCreateBuffer / vkAllocateMemory / vkFreeMemory churn on gfx_submit.
    arena_overflows_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t pool_cap = host_visible ? (32ull << 20) : (64ull << 20);
    if (need <= pool_cap)
        return acquire_buffer(need, host_visible, out, /*host_cached=*/host_visible);
    return make_buffer(need, host_visible, out, /*host_cached=*/host_visible);
}

void GpuDetiler::commit_slice(const DetileBuffer& b, uint64_t q0_serial) const {
    if (!b.slice_id)
        return;
    std::lock_guard<std::mutex> lk(arena_mu_);
    DetileArena& arena = b.host_visible ? jobs_arena_ : linear_arena_;
    arena.ring.commit(b.slice_id, q0_serial);
}

void GpuDetiler::release_slice(DetileBuffer& b) const {
    if (!b.slice_id) {
        if (b.buffer || b.memory) {
            const uint64_t pool_cap = b.host_visible ? (32ull << 20) : (64ull << 20);
            if (b.buffer && b.bytes <= pool_cap)
                recycle_buffer(b);
            else
                release(b);
        } else {
            b = {};
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lk(arena_mu_);
        DetileArena& arena = b.host_visible ? jobs_arena_ : linear_arena_;
        const uint64_t completed = q0_completed_ ? q0_completed_() : 0;
        if (const uint64_t reclaimed = arena.ring.release(b.slice_id, completed))
            arena_reclaims_.fetch_add(reclaimed, std::memory_order_relaxed);
    }
    b = {};
}

bool GpuDetiler::acquire_buffer(uint64_t bytes, bool host_visible, DetileBuffer& out, bool host_cached) const {
    const uint64_t min_bytes = host_visible ? (64ull << 10) : (256ull << 10);
    const uint64_t need = std::max<uint64_t>(bytes, 16);
    const uint64_t max_accept = std::max(need * 4, min_bytes);
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        size_t best = buffer_pool_.size();
        size_t best_any = buffer_pool_.size();
        for (size_t i = 0; i < buffer_pool_.size(); ++i) {
            const DetileBuffer& b = buffer_pool_[i];
            if (b.host_visible != host_visible || b.host_cached != host_cached)
                continue;
            if (b.bytes < need)
                continue;
            if (best_any == buffer_pool_.size() || b.bytes < buffer_pool_[best_any].bytes)
                best_any = i;
            if (b.bytes > max_accept)
                continue;
            if (best == buffer_pool_.size() || b.bytes < buffer_pool_[best].bytes)
                best = i;
        }
        if (best == buffer_pool_.size())
            best = best_any;
        if (best < buffer_pool_.size()) {
            out = buffer_pool_[best];
            buffer_pool_[best] = buffer_pool_.back();
            buffer_pool_.pop_back();
            if (host_visible)
                host_pool_bytes_ -= out.bytes;
            else
                dev_pool_bytes_ -= out.bytes;
            buffer_pool_hits_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    uint64_t alloc_bytes = min_bytes;
    constexpr uint64_t kPow2Threshold = 16ull << 20;
    constexpr uint64_t kLargeStep = 4ull << 20;
    if (need <= kPow2Threshold) {
        while (alloc_bytes < need)
            alloc_bytes <<= 1;
    } else {
        alloc_bytes = (need + kLargeStep - 1) & ~(kLargeStep - 1);
    }
    if (alloc_bytes < need)
        alloc_bytes = need;
    buffer_pool_misses_.fetch_add(1, std::memory_order_relaxed);
    return make_buffer(alloc_bytes, host_visible, out, host_cached);
}

void GpuDetiler::recycle_buffer(DetileBuffer& b) const {
    if (!b.buffer)
        return;
    constexpr size_t kMaxHostBuffers = 32;
    constexpr size_t kMaxDevBuffers = 12;
    constexpr uint64_t kMaxHostPoolBytes = 64ull << 20;
    constexpr uint64_t kMaxDevPoolBytes = 128ull << 20;
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        size_t same_kind = 0;
        for (const DetileBuffer& e : buffer_pool_)
            if (e.host_visible == b.host_visible)
                ++same_kind;
        const size_t max_count = b.host_visible ? kMaxHostBuffers : kMaxDevBuffers;
        const uint64_t max_bytes = b.host_visible ? kMaxHostPoolBytes : kMaxDevPoolBytes;
        const uint64_t cur_bytes = b.host_visible ? host_pool_bytes_ : dev_pool_bytes_;
        if (device_ != VK_NULL_HANDLE && same_kind < max_count && cur_bytes + b.bytes <= max_bytes) {
            b.pooled_at_trim = pool_trims_;
            buffer_pool_.push_back(b);
            if (b.host_visible)
                host_pool_bytes_ += b.bytes;
            else
                dev_pool_bytes_ += b.bytes;
            b = {};
            return;
        }
    }
    release(b);
}

void GpuDetiler::trim_buffer_pool(bool all) const {
    std::vector<DetileBuffer> to_free;
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        auto keep = buffer_pool_.begin();
        size_t kept_dev = 0;
        uint64_t kept_dev_bytes = 0;
        for (DetileBuffer& b : buffer_pool_) {
            const bool keep_warm_dev =
                !all && !b.host_visible && kept_dev < 2 && kept_dev_bytes + b.bytes <= (32ull << 20);
            if (all || (b.pooled_at_trim < pool_trims_ && !keep_warm_dev)) {
                (b.host_visible ? host_pool_bytes_ : dev_pool_bytes_) -= b.bytes;
                to_free.push_back(b);
            } else {
                if (!b.host_visible) {
                    ++kept_dev;
                    kept_dev_bytes += b.bytes;
                }
                *keep++ = b;
            }
        }
        buffer_pool_.erase(keep, buffer_pool_.end());
        ++pool_trims_;
    }
    for (DetileBuffer& b : to_free)
        release(b);
}

bool GpuDetiler::create(VkPhysicalDevice phys, VkDevice device, VkPipelineLayout layout, MemoryTypeFn memory_type,
                        VkPipelineCache cache, memory::CardMemory& card) {
    card_ = &card;
    phys_ = phys;
    cache_ = cache;
    device_ = device;
    layout_ = layout;
    memory_type_ = std::move(memory_type);
    const std::vector<uint32_t>& luts = xg_swizzle_luts();
    if (!make_buffer(luts.size() * 4, true, luts_))
        return false;
    std::memcpy(luts_.map, luts.data(), luts.size() * 4);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = sizeof kSpirv;
    mi.pCode = kSpirv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &mi, nullptr, &mod) != VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                nullptr,
                0,
                VK_SHADER_STAGE_COMPUTE_BIT,
                mod,
                "main",
                nullptr};
    ci.layout = layout_;
    bool ok = vkCreateComputePipelines(device_, cache_, 1, &ci, nullptr, &pipeline_) == VK_SUCCESS;
    vkDestroyShaderModule(device_, mod, nullptr);
    return ok && create_image_path();
}

bool GpuDetiler::create_image_path() {
    VkDescriptorSetLayoutBinding b[2] = {};
    for (uint32_t i = 0; i < 2; ++i)
        b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kViewsPerKind, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    dl.bindingCount = 2;
    dl.pBindings = b;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &image_set_;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    if (vkCreateDescriptorSetLayout(device_, &dl, nullptr, &image_set_) != VK_SUCCESS ||
        vkCreatePipelineLayout(device_, &pl, nullptr, &image_layout_) != VK_SUCCESS)
        return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = sizeof kSpirvImages;
    mi.pCode = kSpirvImages;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &mi, nullptr, &mod) != VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                nullptr,
                0,
                VK_SHADER_STAGE_COMPUTE_BIT,
                mod,
                "main",
                nullptr};
    ci.layout = image_layout_;
    const bool ok = vkCreateComputePipelines(device_, cache_, 1, &ci, nullptr, &image_pipeline_) == VK_SUCCESS;
    vkDestroyShaderModule(device_, mod, nullptr);
    if (!ok)
        return false;
    // The spare views: a 1x1 R32_UINT plane and volume, never written (no job names their slot).
    for (uint32_t k = 0; k < 2; ++k) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = k ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R32_UINT;
        ici.extent = {1, 1, 1};
        ici.mipLevels = ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        card_->share_between_queues(ici);
        if (vkCreateImage(device_, &ici, nullptr, &spare_image_[k]) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device_, spare_image_[k], &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = memory_type_(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (ai.memoryTypeIndex == UINT32_MAX ||
            card_->allocate(memory::MemClass::Internal, ai, &spare_memory_[k]) != VK_SUCCESS ||
            vkBindImageMemory(device_, spare_image_[k], spare_memory_[k], 0) != VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = spare_image_[k];
        vi.viewType = k ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = VK_FORMAT_R32_UINT;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device_, &vi, nullptr, &spare_view_[k]) != VK_SUCCESS)
            return false;
    }
    // Pre-allocate the persistent q0 BDA byte-slice arenas (Jobs + Linear Output) off the submission path so
    // normal detile batches never call vkAllocateMemory during frames.
    return init_arenas();
}

void GpuDetiler::destroy() {
    trim_buffer_pool(true);
    {
        std::lock_guard<std::mutex> lk(arena_mu_);
        jobs_arena_.ring.reset(0, 256);
        linear_arena_.ring.reset(0, 256);
        heap_slot_ring_.reset(0, 1);
        heap_ring_base_ = 0;
        q0_completed_ = {};
        q0_hw_completed_ = {};
    }
    release(jobs_arena_.buf);
    release(linear_arena_.buf);
    {
        std::lock_guard<std::mutex> lk(plan_cache_mu_);
        addressing_cache_.clear();
    }
    g_detiler_cache_gen.fetch_add(1, std::memory_order_release);
    detile_detail::invalidate_prepared_jobs_off_lock();
    {
        std::lock_guard<std::mutex> lk(heap_init_mu_);
        heap_pipelines_ready_.store(false, std::memory_order_release);
        heap_ring_enabled_ = false;
        for (VkPipeline* x : {&pipeline_, &image_pipeline_, &pipeline_heap_, &image_heap_pipeline_})
            if (*x)
                vkDestroyPipeline(device_, *x, nullptr), *x = VK_NULL_HANDLE;
        cmd_push_data_ = nullptr;
    }
    if (image_layout_)
        vkDestroyPipelineLayout(device_, image_layout_, nullptr);
    if (image_set_)
        vkDestroyDescriptorSetLayout(device_, image_set_, nullptr);
    image_layout_ = VK_NULL_HANDLE;
    image_set_ = VK_NULL_HANDLE;
    for (uint32_t k = 0; k < 2; ++k) {
        if (spare_view_[k])
            vkDestroyImageView(device_, spare_view_[k], nullptr);
        if (spare_image_[k])
            vkDestroyImage(device_, spare_image_[k], nullptr);
        if (spare_memory_[k])
            card_->free(spare_memory_[k]);
        spare_view_[k] = VK_NULL_HANDLE;
        spare_image_[k] = VK_NULL_HANDLE;
        spare_memory_[k] = VK_NULL_HANDLE;
    }
    release(luts_);
}

VkFormat GpuDetiler::storage_element_format(uint32_t bytes_per_element) noexcept {
    return element_format(bytes_per_element);
}

bool GpuDetiler::can_write_directly(VkPhysicalDevice phys, VkFormat format, VkImageType type, bool compressed,
                                    uint32_t bytes_per_element, VkImageUsageFlags final_usage,
                                    VkImageCreateFlags final_flags, VkExtent3D extent, uint32_t mip_levels,
                                    uint32_t array_layers, VkSampleCountFlagBits samples) {
    if (!phys || format == VK_FORMAT_UNDEFINED)
        return false;
    const VkFormat view_fmt = element_format(bytes_per_element);
    if (view_fmt == VK_FORMAT_UNDEFINED)
        return false;
    // P0-05: detile_images.comp writes through formatless unsigned integer storage views; verify both
    // STORAGE_IMAGE_BIT (VUID-VkImageViewCreateInfo-usage-02275) and STORAGE_WRITE_WITHOUT_FORMAT_BIT
    // (VUID-vkCmdDispatch-OpTypeImage-07027) on the actual view format.
    VkFormatProperties3 fp3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &fp3};
    vkGetPhysicalDeviceFormatProperties2(phys, view_fmt, &fp2);
    constexpr VkFormatFeatureFlags2 kNeedViewFeat =
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    if ((fp3.optimalTilingFeatures & kNeedViewFeat) != kNeedViewFeat)
        return false;
    // Validate the FINAL VkImageCreateInfo usage + flags (including CUBE_COMPATIBLE / 2D_ARRAY_COMPATIBLE when set)
    // and image dimensions against the physical device before committing to the direct storage path.
    VkPhysicalDeviceImageFormatInfo2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
    info.format = format;
    info.type = type;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = final_usage | image_usage();
    info.flags = final_flags | image_flags(compressed);
    VkImageFormatProperties2 out{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    if (vkGetPhysicalDeviceImageFormatProperties2(phys, &info, &out) != VK_SUCCESS)
        return false;
    const VkImageFormatProperties& p = out.imageFormatProperties;
    return (p.sampleCounts & samples) != 0 && extent.width <= p.maxExtent.width &&
           extent.height <= p.maxExtent.height && extent.depth <= p.maxExtent.depth && mip_levels <= p.maxMipLevels &&
           array_layers <= p.maxArrayLayers;
}

bool GpuDetiler::can_write_directly(VkPhysicalDevice phys, VkFormat format, VkImageType type, bool compressed) {
    const uint32_t bpe = infer_format_bytes_per_element(format);
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return can_write_directly(phys, format, type, compressed, bpe, usage, image_flags(compressed));
}

void GpuDetiler::release_views(std::vector<VkImageView>& views) const {
    for (VkImageView v : views)
        vkDestroyImageView(device_, v, nullptr);
    views.clear();
}

bool GpuDetiler::fill_storage_view_ci(VkImage image, bool volume, uint32_t bytes_per_element, uint32_t mip,
                                      uint32_t layer, VkImageViewUsageCreateInfo& vu,
                                      VkImageViewCreateInfo& vi) noexcept {
    const VkFormat vf = element_format(bytes_per_element);
    if (vf == VK_FORMAT_UNDEFINED)
        return false;
    vu = {VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    vu.usage = VK_IMAGE_USAGE_STORAGE_BIT;
    vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.pNext = &vu;
    vi.image = image;
    vi.viewType = volume ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = vf;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, volume ? 0u : layer, 1};
    return true;
}

VkImageView GpuDetiler::create_storage_view(VkImage image, bool volume, uint32_t bytes_per_element, uint32_t mip,
                                            uint32_t layer) const {
    VkImageViewUsageCreateInfo vu{};
    VkImageViewCreateInfo vi{};
    if (!fill_storage_view_ci(image, volume, bytes_per_element, mip, layer, vu, vi))
        return VK_NULL_HANDLE;
    VkImageView v = VK_NULL_HANDLE;
    if (vkCreateImageView(device_, &vi, nullptr, &v) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return v;
}

bool GpuDetiler::ensure_heap_pipelines(uint32_t image_stride, PFN_vkCmdPushDataEXT cmd_push_data) const {
    if (heap_pipelines_ready_.load(std::memory_order_acquire))
        return true;
    if (!device_ || !image_stride || !cmd_push_data)
        return false;
    std::lock_guard<std::mutex> lk(heap_init_mu_);
    if (heap_pipelines_ready_.load(std::memory_order_relaxed))
        return true;

    // 1. Buffer-path compute pipeline on VK_EXT_descriptor_heap (BDA + vkCmdPushDataEXT, zero descriptors).
    {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = sizeof kSpirv;
        mi.pCode = kSpirv;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &mi, nullptr, &mod) != VK_SUCCESS)
            return false;
        VkShaderDescriptorSetAndBindingMappingInfoEXT empty_mi{
            VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
        VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
        f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &f2};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    &empty_mi,
                    0,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    mod,
                    "main",
                    nullptr};
        ci.layout = VK_NULL_HANDLE;
        const bool ok = vkCreateComputePipelines(device_, cache_, 1, &ci, nullptr, &pipeline_heap_) == VK_SUCCESS;
        vkDestroyShaderModule(device_, mod, nullptr);
        if (!ok) {
            pipeline_heap_ = VK_NULL_HANDLE;
            return false;
        }
    }

    // 2. Storage-path compute pipeline indexing the global resource heap (bindings 0 & 1 -> offset 0, stride).
    {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = sizeof kSpirvImagesHeap;
        mi.pCode = kSpirvImagesHeap;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &mi, nullptr, &mod) != VK_SUCCESS) {
            vkDestroyPipeline(device_, pipeline_heap_, nullptr);
            pipeline_heap_ = VK_NULL_HANDLE;
            return false;
        }
        VkDescriptorSetAndBindingMappingEXT maps[2]{};
        for (uint32_t b = 0; b < 2; ++b) {
            maps[b].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
            maps[b].descriptorSet = 0;
            maps[b].firstBinding = b;
            maps[b].bindingCount = 1;
            maps[b].resourceMask =
                VK_SPIRV_RESOURCE_TYPE_READ_ONLY_IMAGE_BIT_EXT | VK_SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT_EXT;
            maps[b].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
            maps[b].sourceData.constantOffset.heapOffset = 0;
            maps[b].sourceData.constantOffset.heapArrayStride = image_stride;
        }
        VkShaderDescriptorSetAndBindingMappingInfoEXT map_info{
            VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
        map_info.mappingCount = 2;
        map_info.pMappings = maps;
        VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
        f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &f2};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    &map_info,
                    0,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    mod,
                    "main",
                    nullptr};
        ci.layout = VK_NULL_HANDLE;
        const bool ok = vkCreateComputePipelines(device_, cache_, 1, &ci, nullptr, &image_heap_pipeline_) == VK_SUCCESS;
        vkDestroyShaderModule(device_, mod, nullptr);
        if (!ok) {
            image_heap_pipeline_ = VK_NULL_HANDLE;
            vkDestroyPipeline(device_, pipeline_heap_, nullptr);
            pipeline_heap_ = VK_NULL_HANDLE;
            return false;
        }
    }

    cmd_push_data_ = cmd_push_data;
    heap_pipelines_ready_.store(true, std::memory_order_release);
    return true;
}

bool GpuDetiler::enable_descriptor_heap(uint32_t image_stride, uint32_t ring_base_slot, uint32_t ring_capacity,
                                        PFN_vkCmdPushDataEXT cmd_push_data) {
    if (descriptor_heap_enabled())
        return true;
    if (!ensure_heap_pipelines(image_stride, cmd_push_data))
        return false;
    {
        std::lock_guard<std::mutex> lk(arena_mu_);
        heap_ring_base_ = ring_base_slot;
        heap_slot_ring_.reset(ring_base_slot ? ring_capacity : 0u, 1);
    }
    heap_ring_enabled_ = true;
    return true;
}

bool GpuDetiler::acquire_heap_slots(uint32_t count, HeapSlotLease& out) const {
    out = {};
    if (!count)
        return true;
    std::lock_guard<std::mutex> lk(arena_mu_);
    if (!heap_ring_base_ || count > heap_slot_ring_.capacity())
        return false;
    LinearRingSlice slice{};
    auto fast_completed = [&]() -> uint64_t { return q0_completed_ ? q0_completed_() : 0ull; };
    auto hw_completed = [&]() -> uint64_t { return q0_hw_completed_ ? q0_hw_completed_() : fast_completed(); };
    if (!heap_slot_ring_.acquire_reclaiming(count, slice, fast_completed, hw_completed))
        return false;
    out.first_slot = heap_ring_base_ + static_cast<uint32_t>(slice.offset);
    out.count = count;
    out.slice_id = slice.id;
    return true;
}

void GpuDetiler::commit_heap_slots(const HeapSlotLease& lease, uint64_t q0_serial) const {
    if (!lease.slice_id || !q0_serial)
        return;
    std::lock_guard<std::mutex> lk(arena_mu_);
    heap_slot_ring_.commit(lease.slice_id, q0_serial);
}

void GpuDetiler::release_heap_slots(HeapSlotLease& lease) const {
    if (lease.slice_id) {
        std::lock_guard<std::mutex> lk(arena_mu_);
        const uint64_t completed = q0_completed_ ? q0_completed_() : 0ull;
        heap_slot_ring_.release(lease.slice_id, completed);
    }
    lease = {};
}

void GpuDetiler::record_into_images_heap(VkCommandBuffer cmd, const DetilePlan& plan,
                                         std::span<const DetileSource> textures, std::span<const uint32_t> output_slots,
                                         const DetileBuffer& jobs) const {
    if (plan.outputs.empty() || !heap_pipelines_ready())
        return;
    uint32_t groups = 0;
    if (jobs.address != 0 && g_tls_prepared_storage_heap.jobs_addr == jobs.address &&
        g_tls_prepared_storage_heap.output_count == plan.outputs.size()) {
        groups = g_tls_prepared_storage_heap.groups;
        g_tls_prepared_storage_heap.jobs_addr = 0;
        g_tls_prepared_storage_heap.output_count = 0;
        g_tls_prepared_storage_heap.groups = 0;
    } else {
        const auto* src_jobs = reinterpret_cast<const Job*>(plan.jobs.data());
        auto* out = static_cast<Job*>(jobs.map);
        const size_t output_count = plan.outputs.size();
        const size_t job_bytes = output_count * sizeof(Job);
        if (plan.jobs.size() > job_bytes)
            std::memcpy(static_cast<uint8_t*>(jobs.map) + job_bytes, plan.jobs.data() + job_bytes,
                        plan.jobs.size() - job_bytes);
        for (size_t i = 0; i < output_count; ++i) {
            const DetileOutput& o = plan.outputs[i];
            const bool volume = o.depth > 1 || textures[o.texture].desc.dimension == 4u;
            Job j = src_jobs[i];
            j.src = job_src(j, textures[o.texture], jobs);
            j.dst = (uint64_t(output_slots[i] & 0xffffffu)) | (volume ? (1ull << 24) : 0ull);
            j.units_x = o.width;
            j.first_group = groups;
            out[i] = j;
            groups += static_cast<uint32_t>((static_cast<uint64_t>(o.width) * o.height * o.depth + 63) / 64);
        }
    }
    const Push push{jobs.address, luts_.address, static_cast<uint32_t>(plan.outputs.size()), kGroupsX};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, image_heap_pipeline_);
    VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    pdi.offset = 0;
    pdi.data = {&push, sizeof push};
    cmd_push_data_(cmd, &pdi);
    vkCmdDispatch(cmd, std::min(groups, kGroupsX), (groups + kGroupsX - 1) / kGroupsX, 1);
}

bool GpuDetiler::init_spare_layouts(VkCommandBuffer cmd) const {
    if (spare_image_[0] == VK_NULL_HANDLE || spares_general_.exchange(true))
        return false;
    VkImageMemoryBarrier2 b[2] = {};
    for (uint32_t k = 0; k < 2; ++k) {
        b[k] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b[k].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b[k].srcQueueFamilyIndex = b[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b[k].image = spare_image_[k];
        b[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = b;
    vkCmdPipelineBarrier2(cmd, &dep);
    return true;
}

void GpuDetiler::record_into_images_with_views(VkCommandBuffer cmd, const DetilePlan& plan,
                                               std::span<const DetileSource> textures,
                                               std::span<const VkImageView> output_views,
                                               const DetileBuffer& jobs) const {
    if (plan.outputs.empty())
        return;
    init_spare_layouts(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, image_pipeline_);

    VkDescriptorImageInfo spare_slots[2][kViewsPerKind];
    bool spare_inited[2] = {false, false};
    auto get_spare_slots = [&](uint32_t k) -> const VkDescriptorImageInfo* {
        if (!spare_inited[k]) {
            for (auto& d : spare_slots[k])
                d = {VK_NULL_HANDLE, spare_view_[k], VK_IMAGE_LAYOUT_GENERAL};
            spare_inited[k] = true;
        }
        return spare_slots[k];
    };

    // Fast path: jobs.map and 16-view dispatch groups were already built off q0_submit_mutex_ by
    // prepare_fixup_detiles(). Skip all job patching, page-table memcpy, and descriptor-array reconstruction.
    if (jobs.address != 0 && g_tls_prepared_storage.jobs_addr == jobs.address &&
        g_tls_prepared_storage.output_count == plan.outputs.size()) {
        g_tls_prepared_storage.jobs_addr = 0;
        g_tls_prepared_storage.output_count = 0;
        bool prev_had_planes = false;
        bool prev_had_vols = false;
        const size_t nchunks = g_tls_prepared_storage.chunks.size();
        for (size_t ci = 0; ci < nchunks; ++ci) {
            const PreparedStorageChunk& ch = g_tls_prepared_storage.chunks[ci];
            const bool first_dispatch = (ci == 0);
            const bool need_planes = first_dispatch || ch.plane_count > 0 || prev_had_planes;
            const bool need_vols = first_dispatch || ch.vol_count > 0 || prev_had_vols;

            VkWriteDescriptorSet w[2]{};
            uint32_t wcount = 0;
            if (need_planes) {
                const VkDescriptorImageInfo* pinfo = nullptr;
                if (ch.plane_count > 0) {
                    VkDescriptorImageInfo* dst = g_tls_prepared_storage.plane_slots.data() + ch.plane_offset;
                    for (uint32_t s = ch.plane_count; s < kViewsPerKind; ++s)
                        dst[s] = {VK_NULL_HANDLE, spare_view_[0], VK_IMAGE_LAYOUT_GENERAL};
                    pinfo = dst;
                } else {
                    pinfo = get_spare_slots(0);
                }
                w[wcount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[wcount].dstBinding = 0;
                w[wcount].descriptorCount = kViewsPerKind;
                w[wcount].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w[wcount].pImageInfo = pinfo;
                ++wcount;
            }
            if (need_vols) {
                const VkDescriptorImageInfo* vinfo = nullptr;
                if (ch.vol_count > 0) {
                    VkDescriptorImageInfo* dst = g_tls_prepared_storage.vol_slots.data() + ch.vol_offset;
                    for (uint32_t s = ch.vol_count; s < kViewsPerKind; ++s)
                        dst[s] = {VK_NULL_HANDLE, spare_view_[1], VK_IMAGE_LAYOUT_GENERAL};
                    vinfo = dst;
                } else {
                    vinfo = get_spare_slots(1);
                }
                w[wcount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[wcount].dstBinding = 1;
                w[wcount].descriptorCount = kViewsPerKind;
                w[wcount].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w[wcount].pImageInfo = vinfo;
                ++wcount;
            }
            if (wcount)
                vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, image_layout_, 0, wcount, w);
            const Push push{jobs.address + uint64_t(ch.first_job) * sizeof(Job), luts_.address, ch.job_count, kGroupsX};
            vkCmdPushConstants(cmd, image_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
            vkCmdDispatch(cmd, std::min(ch.groups, kGroupsX), (ch.groups + kGroupsX - 1) / kGroupsX, 1);
            prev_had_planes = ch.plane_count > 0;
            prev_had_vols = ch.vol_count > 0;
        }
        return;
    }

    const auto* src_jobs = reinterpret_cast<const Job*>(plan.jobs.data());
    auto* out = static_cast<Job*>(jobs.map);
    const size_t job_bytes = plan.outputs.size() * sizeof(Job);
    if (plan.jobs.size() > job_bytes)
        std::memcpy(static_cast<uint8_t*>(jobs.map) + job_bytes, plan.jobs.data() + job_bytes,
                    plan.jobs.size() - job_bytes);
    // Dispatches of consecutive jobs, each with at most kViewsPerKind views of each kind.
    // Read source Job structs strictly from cached host RAM and write each patched Job sequentially once to jobs.map
    // (avoiding slow read-modify-write if jobs.map ever falls back to uncached/WC memory).
    bool prev_had_planes = false;
    bool prev_had_vols = false;
    for (size_t first = 0; first < plan.outputs.size();) {
        VkDescriptorImageInfo slots[2][kViewsPerKind];
        uint32_t used[2] = {}, groups = 0;
        size_t end = first;
        for (; end < plan.outputs.size(); ++end) {
            const DetileOutput& o = plan.outputs[end];
            const bool volume = o.depth > 1 || textures[o.texture].desc.dimension == 4u;
            if (used[volume] == kViewsPerKind)
                break;
            const uint32_t slot = used[volume]++;
            slots[volume][slot] = {VK_NULL_HANDLE, output_views[end], VK_IMAGE_LAYOUT_GENERAL};
            Job j = src_jobs[end];
            j.src = job_src(j, textures[o.texture], jobs);
            j.dst = slot | (volume ? 1u : 0u) << 8; // layer 0 of a one-layer view
            j.units_x = o.width;
            j.first_group = groups;
            out[end] = j;
            groups += static_cast<uint32_t>((static_cast<uint64_t>(o.width) * o.height * o.depth + 63) / 64);
        }
        const bool first_dispatch = (first == 0);
        const bool need_planes = first_dispatch || used[0] > 0 || prev_had_planes;
        const bool need_vols = first_dispatch || used[1] > 0 || prev_had_vols;
        VkWriteDescriptorSet w[2] = {};
        uint32_t wcount = 0;
        if (need_planes) {
            const VkDescriptorImageInfo* pinfo = nullptr;
            if (used[0] > 0) {
                for (uint32_t s = used[0]; s < kViewsPerKind; ++s)
                    slots[0][s] = {VK_NULL_HANDLE, spare_view_[0], VK_IMAGE_LAYOUT_GENERAL};
                pinfo = slots[0];
            } else {
                pinfo = get_spare_slots(0);
            }
            w[wcount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[wcount].dstBinding = 0;
            w[wcount].descriptorCount = kViewsPerKind;
            w[wcount].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[wcount].pImageInfo = pinfo;
            ++wcount;
        }
        if (need_vols) {
            const VkDescriptorImageInfo* vinfo = nullptr;
            if (used[1] > 0) {
                for (uint32_t s = used[1]; s < kViewsPerKind; ++s)
                    slots[1][s] = {VK_NULL_HANDLE, spare_view_[1], VK_IMAGE_LAYOUT_GENERAL};
                vinfo = slots[1];
            } else {
                vinfo = get_spare_slots(1);
            }
            w[wcount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[wcount].dstBinding = 1;
            w[wcount].descriptorCount = kViewsPerKind;
            w[wcount].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[wcount].pImageInfo = vinfo;
            ++wcount;
        }
        if (wcount)
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, image_layout_, 0, wcount, w);
        const Push push{jobs.address + first * sizeof(Job), luts_.address, static_cast<uint32_t>(end - first),
                        kGroupsX};
        vkCmdPushConstants(cmd, image_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vkCmdDispatch(cmd, std::min(groups, kGroupsX), (groups + kGroupsX - 1) / kGroupsX, 1);
        prev_had_planes = used[0] > 0;
        prev_had_vols = used[1] > 0;
        first = end;
    }
}

void GpuDetiler::record_into_images(VkCommandBuffer cmd, const DetilePlan& plan, std::span<const DetileSource> textures,
                                    std::span<const VkImage> images, const DetileBuffer& jobs,
                                    std::vector<VkImageView>& views) const {
    const size_t base_idx = views.size();
    views.reserve(base_idx + plan.outputs.size());
    for (const DetileOutput& o : plan.outputs) {
        const bool volume = o.depth > 1 || textures[o.texture].desc.dimension == 4u;
        const VkImageView v = create_storage_view(images[o.texture], volume, o.bytes_per_element, o.mip, o.layer);
        if (v == VK_NULL_HANDLE)
            stop_plan("an image view for the storage path could not be made", o.texture, o.subresource, 0);
        views.push_back(v);
    }
    record_into_images_with_views(cmd, plan, textures, std::span<const VkImageView>(views).subspan(base_idx), jobs);
}

std::shared_ptr<const GpuDetiler::Addressing> GpuDetiler::cached_addressing(const D3D12ResourceDesc& d) const {
    AddressingKey key{};
    key.dimension = d.dimension;
    key.alignment = d.alignment;
    key.width = d.width;
    key.height = d.height;
    key.depth_or_array_size = d.depth_or_array_size;
    key.mip_levels = d.mip_levels;
    key.format = d.format;
    key.sample_count = d.sample_desc.count;
    key.sample_quality = d.sample_desc.quality;
    key.layout = d.layout;
    key.flags = d.flags;

    // Lock-free thread-local direct-mapped cache: avoids taking plan_cache_mu_ and chasing unordered_map buckets
    // across repeated descriptors within a detile batch (selected_page_ranges -> plan).
    constexpr size_t kTlsSlots = 64;
    struct TlsAddrEntry {
        const GpuDetiler* owner = nullptr;
        uint64_t gen = 0;
        AddressingKey key{};
        std::shared_ptr<const Addressing> val;
    };
    thread_local TlsAddrEntry tls_cache[kTlsSlots]{};
    const uint64_t gen = g_detiler_cache_gen.load(std::memory_order_acquire);
    const size_t slot = AddressingKeyHash{}(key) & (kTlsSlots - 1);
    TlsAddrEntry& entry = tls_cache[slot];
    if (entry.owner == this && entry.gen == gen && entry.key == key && entry.val) {
        addressing_cache_hits_.fetch_add(1, std::memory_order_relaxed);
        return entry.val;
    }

    {
        std::lock_guard<std::mutex> lk(plan_cache_mu_);
        if (auto it = addressing_cache_.find(key); it != addressing_cache_.end()) {
            addressing_cache_hits_.fetch_add(1, std::memory_order_relaxed);
            entry = {this, gen, key, it->second};
            return it->second;
        }
    }
    addressing_cache_misses_.fetch_add(1, std::memory_order_relaxed);
    auto subs = std::make_shared<Addressing>();
    xg_subresource_addressing(d, subs->subs);
    const std::vector<uint32_t>& luts = xg_swizzle_luts();
    subs->read_begin.reserve(subs->subs.size());
    subs->read_end.reserve(subs->subs.size());
    for (const XgSubresourceAddressing& a : subs->subs) {
        const auto [lo, hi] = xg_subresource_read_bounds(a, luts);
        subs->read_begin.push_back(lo);
        subs->read_end.push_back(hi);
    }
    std::shared_ptr<const Addressing> result;
    {
        std::lock_guard<std::mutex> lk(plan_cache_mu_);
        constexpr size_t kMaxAddressingCache = 4096;
        if (addressing_cache_.size() >= kMaxAddressingCache)
            addressing_cache_.clear();
        auto [it, inserted] = addressing_cache_.emplace(key, std::move(subs));
        result = it->second;
    }
    entry = {this, gen, key, result};
    return result;
}

template <typename Fn> void GpuDetiler::for_planned(const DetileSource& src, const Addressing& a, Fn&& fn) const {
    const D3D12ResourceDesc& d = src.desc;
    const uint32_t n = static_cast<uint32_t>(a.subs.size());
    const uint32_t mips = d.dimension == 4u ? n : n / std::max<uint32_t>(1u, d.depth_or_array_size);
    for (uint32_t s = 0; s < n; ++s) {
        const uint32_t mip = s % mips;
        const uint32_t layer = s / mips;
        if (mip < src.first_mip || (mip < 32u && (src.mip_mask & (1u << mip)) == 0u))
            continue;
        if (src.layer_count != 0u && (layer < src.first_layer || layer >= src.first_layer + src.layer_count))
            continue;
        fn(s, mip, layer, a.subs[s], a.read_end[s]);
    }
}

uint64_t GpuDetiler::read_end(const DetileSource& src) const {
    uint64_t end = 0;
    for_planned(src, *cached_addressing(src.desc),
                [&](uint32_t, uint32_t, uint32_t, const XgSubresourceAddressing& a, uint64_t sub_end) {
                    if (sub_end)
                        end = std::max(end, a.base + sub_end);
                });
    return end;
}

void GpuDetiler::selected_page_ranges(const DetileSource& src, uint64_t layout_va_offset,
                                      std::vector<std::pair<uint32_t, uint32_t>>& out) const {
    out.clear();
    if (out.capacity() < 8)
        out.reserve(8);
    // Zero-refcount 1-entry thread-local fast path: avoids hashing and shared_ptr atomic inc/dec when consecutive
    // textures in a batch share the same D3D12ResourceDesc.
    struct TlsLastSel {
        const GpuDetiler* owner = nullptr;
        uint64_t gen = 0;
        AddressingKey key{};
        std::shared_ptr<const Addressing> val;
    };
    thread_local TlsLastSel tls_last{};
    const D3D12ResourceDesc& d = src.desc;
    AddressingKey key{};
    key.dimension = d.dimension;
    key.alignment = d.alignment;
    key.width = d.width;
    key.height = d.height;
    key.depth_or_array_size = d.depth_or_array_size;
    key.mip_levels = d.mip_levels;
    key.format = d.format;
    key.sample_count = d.sample_desc.count;
    key.sample_quality = d.sample_desc.quality;
    key.layout = d.layout;
    key.flags = d.flags;
    const uint64_t gen = g_detiler_cache_gen.load(std::memory_order_acquire);
    const Addressing* addressing = nullptr;
    if (tls_last.owner == this && tls_last.gen == gen && tls_last.key == key && tls_last.val) {
        addressing_cache_hits_.fetch_add(1, std::memory_order_relaxed);
        addressing = tls_last.val.get();
    } else {
        auto sp = cached_addressing(d);
        addressing = sp.get();
        tls_last = {this, gen, key, std::move(sp)};
    }
    const std::vector<uint32_t>& luts = xg_swizzle_luts();
    auto add_bytes = [&](uint64_t byte_lo, uint64_t byte_hi) {
        if (byte_lo >= byte_hi)
            return;
        const uint32_t p0 = static_cast<uint32_t>(std::min<uint64_t>(byte_lo / kPage, UINT32_MAX));
        const uint32_t p1 = static_cast<uint32_t>(std::min<uint64_t>((byte_hi + kPage - 1) / kPage, UINT32_MAX));
        if (p0 >= p1)
            return;
        // Coalesce immediately with the previous interval (packed mip tails share one page across mips).
        if (!out.empty() && p0 <= out.back().second && p1 >= out.back().first) {
            out.back().first = std::min(out.back().first, p0);
            out.back().second = std::max(out.back().second, p1);
        } else {
            out.emplace_back(p0, p1);
        }
    };
    for_planned(
        src, *addressing, [&](uint32_t s, uint32_t, uint32_t, const XgSubresourceAddressing& a, uint64_t sub_end) {
            if (!sub_end)
                return;
            const uint64_t base = layout_va_offset + a.base;
            if (a.depth <= 1u || (!a.linear && a.depth <= (1u << a.log2_tile_d))) {
                add_bytes(base + addressing->read_begin[s], base + sub_end);
                return;
            }
            const uint64_t bpe = a.bytes_per_element;
            if (a.linear) {
                const uint64_t last2d = uint64_t(a.height_elements - 1) * a.row_pitch + (a.width_elements - 1) * bpe;
                const uint64_t slice_end = bpe >= 4 ? last2d + bpe : (last2d & ~3ull) + 4;
                for (uint32_t z = 0; z < a.depth; ++z)
                    add_bytes(base + uint64_t(z) * a.z_stride, base + uint64_t(z) * a.z_stride + slice_end);
            } else {
                auto axis_min = [&](uint32_t n, uint32_t log2_tile, uint32_t lut, uint32_t origin) {
                    const uint32_t count = std::min(n, 1u << log2_tile);
                    uint64_t m = UINT64_MAX;
                    for (uint32_t i = 0; i < count; ++i)
                        m = std::min<uint64_t>(m, luts[lut + i + origin]);
                    return m;
                };
                auto axis_max = [&](uint32_t n, uint32_t log2_tile, uint64_t tile_stride, uint32_t lut,
                                    uint32_t origin) {
                    uint64_t m = 0;
                    for (uint32_t i = 0; i < n; ++i)
                        m = std::max(m, (i >> log2_tile) * tile_stride +
                                            luts[lut + (i & ((1u << log2_tile) - 1u)) + origin]);
                    return m;
                };
                const uint64_t xy_min = axis_min(a.width_elements, a.log2_tile_w, a.lut_x, a.origin_x) +
                                        axis_min(a.height_elements, a.log2_tile_h, a.lut_y, a.origin_y);
                const uint64_t xy_max =
                    axis_max(a.width_elements, a.log2_tile_w, a.tile_bytes, a.lut_x, a.origin_x) +
                    axis_max(a.height_elements, a.log2_tile_h, uint64_t(a.tiles_x) * a.tile_bytes, a.lut_y, a.origin_y);
                const uint32_t tile_d = 1u << a.log2_tile_d;
                const uint32_t num_groups = (a.depth + tile_d - 1u) >> a.log2_tile_d;
                for (uint32_t g = 0; g < num_groups; ++g) {
                    const uint32_t z_count = std::min(tile_d, a.depth - (g << a.log2_tile_d));
                    uint64_t z_min = UINT64_MAX, z_max = 0;
                    for (uint32_t zi = 0; zi < z_count; ++zi) {
                        const uint64_t zv = luts[a.lut_z + zi + a.origin_z];
                        z_min = std::min(z_min, zv);
                        z_max = std::max(z_max, zv);
                    }
                    const uint64_t g_base = base + uint64_t(g) * a.z_stride;
                    const uint64_t first = xy_min + z_min;
                    const uint64_t last = xy_max + z_max;
                    const uint64_t lo = bpe >= 4 ? first : (first & ~3ull);
                    const uint64_t hi = bpe >= 4 ? last + bpe : (last & ~3ull) + 4;
                    add_bytes(g_base + lo, g_base + hi);
                }
            }
        });
    if (out.size() <= 1)
        return;
    // Fast check for already-ascending or XG's common descending mip order before falling back to std::sort.
    bool asc = true, desc = true;
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i] < out[i - 1])
            asc = false;
        if (out[i] > out[i - 1])
            desc = false;
    }
    if (desc && !asc)
        std::reverse(out.begin(), out.end());
    else if (!asc)
        std::sort(out.begin(), out.end());
    size_t w = 0;
    for (const auto& r : out) {
        if (r.first >= r.second)
            continue;
        if (w > 0 && r.first <= out[w - 1].second)
            out[w - 1].second = std::max(out[w - 1].second, r.second);
        else
            out[w++] = r;
    }
    out.resize(w);
}

std::vector<std::pair<uint32_t, uint32_t>> GpuDetiler::selected_page_ranges(const DetileSource& src,
                                                                            uint64_t layout_va_offset) const {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    selected_page_ranges(src, layout_va_offset, out);
    return out;
}

std::string GpuDetiler::paged_extent_error(const DetileSource& src) const {
    if (src.page_bdas.empty())
        return {};
    if (src.layout_va_offset >= kPage || (src.layout_va_offset & 15u) != 0)
        return "a page table whose layout origin is not a 16-byte offset within its first page";
    std::string err;
    for_planned(src, *cached_addressing(src.desc),
                [&](uint32_t s, uint32_t, uint32_t, const XgSubresourceAddressing& a, uint64_t sub_end) {
                    const uint64_t base = src.layout_va_offset + a.base;
                    if (const char* f = err.empty() ? paged_fault(base, sub_end, src.page_bdas.size()) : nullptr) {
                        char buf[200];
                        std::snprintf(buf, sizeof buf, "%s (subresource %u: bytes 0x%llx..0x%llx, %zu pages)", f, s,
                                      static_cast<unsigned long long>(base),
                                      static_cast<unsigned long long>(base + sub_end), src.page_bdas.size());
                        err = buf;
                    }
                });
    return err;
}

DetilePlan GpuDetiler::plan(std::span<const DetileSource> textures) const {
    DetilePlan p;
    thread_local std::vector<Job> jobs;
    thread_local std::vector<uint64_t> tables; // the paged textures' page tables, each 16-byte aligned
    jobs.clear();
    tables.clear();

    size_t est_outputs = 0;
    size_t est_tables = 0;
    for (const DetileSource& src : textures) {
        const uint32_t mips = src.desc.mip_levels ? uint32_t(src.desc.mip_levels) : 12u;
        const uint32_t layers = src.desc.dimension == 4u ? 1u : std::max<uint32_t>(1u, src.desc.depth_or_array_size);
        const uint32_t sel_mips =
            src.mip_mask == ~0u ? mips
                                : std::min<uint32_t>(mips, static_cast<uint32_t>(__builtin_popcount(src.mip_mask)));
        est_outputs += size_t(sel_mips) * layers;
        if (!src.page_bdas.empty())
            est_tables += (src.page_bdas.size() + 1u) & ~size_t(1);
    }
    p.outputs.reserve(est_outputs);
    if (jobs.capacity() < est_outputs)
        jobs.reserve(est_outputs);
    if (tables.capacity() < est_tables)
        tables.reserve(est_tables);

    AddressingKey last_key{};
    bool has_last = false;
    FormatMetrics last_fm{};
    std::shared_ptr<const Addressing> last_addr;
    uint64_t local_addr_hits = 0;

    for (uint32_t t = 0; t < textures.size(); ++t) {
        const DetileSource& src = textures[t];
        const D3D12ResourceDesc& d = src.desc;
        AddressingKey key{};
        key.dimension = d.dimension;
        key.alignment = d.alignment;
        key.width = d.width;
        key.height = d.height;
        key.depth_or_array_size = d.depth_or_array_size;
        key.mip_levels = d.mip_levels;
        key.format = d.format;
        key.sample_count = d.sample_desc.count;
        key.sample_quality = d.sample_desc.quality;
        key.layout = d.layout;
        key.flags = d.flags;
        if (has_last && key == last_key) {
            ++local_addr_hits;
        } else {
            last_key = key;
            last_fm = format_metrics(d.format);
            last_addr = cached_addressing(d);
            has_last = true;
        }
        const FormatMetrics& fm = last_fm;
        const Addressing& addressing = *last_addr;
        const bool paged = !src.page_bdas.empty();
        const uint64_t table_at = tables.size() * sizeof(uint64_t); // bytes past the jobs
        if (paged) {
            if (src.page_bdas.size() > UINT32_MAX)
                stop_plan("a page table of more than 2^32 pages", t, 0, src.page_bdas.size());
            if (src.layout_va_offset >= kPage || (src.layout_va_offset & 15u) != 0)
                stop_plan("a page table whose layout origin is not a 16-byte offset within its first page", t, 0,
                          src.page_bdas.size());
            tables.insert(tables.end(), src.page_bdas.begin(), src.page_bdas.end());
            tables.resize((tables.size() + 1) & ~size_t(1));
        }
        for_planned(src, addressing,
                    [&](uint32_t s, uint32_t mip, uint32_t layer, const XgSubresourceAddressing& a, uint64_t sub_end) {
                        if (paged) {
                            const uint64_t base = src.layout_va_offset + a.base;
                            if (const char* f = paged_fault(base, sub_end, src.page_bdas.size())) {
                                // Everything needed to find the texture and why its table is short: the description
                                // (XG's layout size from it), the planned mips and the table's origin.
                                char buf[420];
                                std::snprintf(buf, sizeof buf,
                                              "%s (subresource %u = mip %u layer %u: bytes 0x%llx..0x%llx, %zu pages; "
                                              "desc %llux%u x%u, %u mips, format %u, layout %#x, flags %#x; first_mip "
                                              "%u, mip_mask %#x, layout_va_offset %#llx)",
                                              f, s, mip, layer, static_cast<unsigned long long>(base),
                                              static_cast<unsigned long long>(base + sub_end), src.page_bdas.size(),
                                              static_cast<unsigned long long>(d.width), d.height, d.depth_or_array_size,
                                              d.mip_levels, d.format, d.layout, d.flags, src.first_mip, src.mip_mask,
                                              static_cast<unsigned long long>(src.layout_va_offset));
                                stop_plan(buf, t, 0, src.page_bdas.size());
                            }
                        }
                        const uint32_t lbpe = static_cast<uint32_t>(__builtin_ctz(a.bytes_per_element));
                        if (a.origin_x > 255 || a.origin_y > 255 || a.origin_z > 255)
                            stop_plan("an in-tile origin past 255 elements", t, s, (a.origin_x << 16) | a.origin_y);
                        if (a.width_elements > 0xffff || a.lut_x > 0xffff || a.lut_y > 0xffff || a.lut_z > 0xffff)
                            stop_plan("a row of more than 65,535 elements", t, s, a.width_elements);
                        if (a.z_stride > UINT32_MAX)
                            stop_plan("a depth stride past 4 GiB", t, s, a.z_stride);
                        DetileOutput o;
                        o.texture = t;
                        o.subresource = s;
                        o.mip = mip - src.first_mip; // the image's mip: it holds none below the first
                        o.layer = layer;
                        o.row_pitch = (a.width_elements * a.bytes_per_element + 15u) & ~15u;
                        o.width = a.width_elements;
                        o.height = a.height_elements;
                        o.depth = a.depth;
                        o.bytes_per_element = a.bytes_per_element;
                        o.block_width = fm.block_width;
                        o.block_height = fm.block_height;
                        o.offset = p.linear_bytes;
                        p.linear_bytes += static_cast<uint64_t>(o.row_pitch) * o.height * o.depth;
                        p.outputs.push_back(o);

                        Job j{};
                        if (paged) {
                            const uint64_t base = src.layout_va_offset + a.base; // proven in the table above
                            j.src = table_at;
                            j.src_base_page = static_cast<uint32_t>(base >> 16);
                            j.src_page_off = static_cast<uint32_t>(base & 0xffffu);
                            j.page_count = static_cast<uint32_t>(src.page_bdas.size());
                        } else {
                            if (a.base < src.tiled_base_offset)
                                stop_plan("tiled_base_offset exceeds subresource base", t, s, a.base);
                            j.src = a.base - src.tiled_base_offset;
                        }
                        j.dst = o.offset;
                        j.first_group = p.groups;
                        j.units_x = o.row_pitch / 16u;
                        j.rows = o.height;
                        j.slices = o.depth;
                        j.z_stride = static_cast<uint32_t>(a.z_stride);
                        j.row_pitch = a.row_pitch;
                        j.tiles_x = a.tiles_x;
                        j.tile_bytes = a.tile_bytes;
                        j.shape = lbpe | a.log2_tile_w << 4 | a.log2_tile_h << 8 | a.log2_tile_d << 12 |
                                  (a.linear ? 1u : 0u) << 16;
                        j.origin = a.origin_x | a.origin_y << 8 | a.origin_z << 16;
                        j.lut_xy = a.lut_x | a.lut_y << 16;
                        j.lut_z_width = a.lut_z | a.width_elements << 16;
                        const uint64_t units = static_cast<uint64_t>(j.units_x) * j.rows * j.slices;
                        const uint64_t groups = p.groups + (units + 63) / 64;
                        if (groups > UINT32_MAX / 64)
                            stop_plan("a batch of more than 2^26 workgroups", t, s, groups);
                        p.groups = static_cast<uint32_t>(groups);
                        jobs.push_back(j);
                    });
    }
    if (local_addr_hits)
        addressing_cache_hits_.fetch_add(local_addr_hits, std::memory_order_relaxed);
    // The tables follow the jobs (80 bytes each: 16-byte aligned); a paged job's src becomes its table's offset in
    // the job buffer.
    const uint64_t tables_at = jobs.size() * sizeof(Job);
    for (Job& j : jobs)
        if (j.page_count)
            j.src += tables_at;
    p.jobs.resize(tables_at + tables.size() * sizeof(uint64_t));
    if (tables_at)
        std::memcpy(p.jobs.data(), jobs.data(), tables_at);
    if (!tables.empty())
        std::memcpy(p.jobs.data() + tables_at, tables.data(), tables.size() * sizeof(uint64_t));
    return p;
}

void GpuDetiler::record_entry_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.dstAccessMask =
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void GpuDetiler::record(VkCommandBuffer cmd, const DetilePlan& plan, std::span<const DetileSource> textures,
                        const DetileBuffer& jobs, VkDeviceAddress linear) const {
    if (plan.outputs.empty())
        return;
    if (descriptor_heap_enabled()) {
        record_heap(cmd, plan, textures, jobs, linear);
        return;
    }
    if (jobs.address != 0 && g_tls_prepared_buffer.jobs_addr == jobs.address &&
        g_tls_prepared_buffer.linear_addr == linear && g_tls_prepared_buffer.output_count == plan.outputs.size()) {
        g_tls_prepared_buffer.jobs_addr = 0;
        g_tls_prepared_buffer.linear_addr = 0;
        g_tls_prepared_buffer.output_count = 0;
    } else {
        const auto* src_jobs = reinterpret_cast<const Job*>(plan.jobs.data());
        auto* out = static_cast<Job*>(jobs.map);
        const size_t job_bytes = plan.outputs.size() * sizeof(Job);
        for (size_t i = 0; i < plan.outputs.size(); ++i) {
            Job j = src_jobs[i];
            j.src = job_src(j, textures[plan.outputs[i].texture], jobs);
            j.dst += linear;
            out[i] = j;
        }
        if (plan.jobs.size() > job_bytes)
            std::memcpy(static_cast<uint8_t*>(jobs.map) + job_bytes, plan.jobs.data() + job_bytes,
                        plan.jobs.size() - job_bytes);
    }
    const Push push{jobs.address, luts_.address, static_cast<uint32_t>(plan.outputs.size()), kGroupsX};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_ALL, 0, sizeof push, &push);
    vkCmdDispatch(cmd, std::min(plan.groups, kGroupsX), (plan.groups + kGroupsX - 1) / kGroupsX, 1);
}

void GpuDetiler::record_heap(VkCommandBuffer cmd, const DetilePlan& plan, std::span<const DetileSource> textures,
                             const DetileBuffer& jobs, VkDeviceAddress linear) const {
    if (plan.outputs.empty() || !heap_pipelines_ready())
        return;
    if (jobs.address != 0 && g_tls_prepared_buffer.jobs_addr == jobs.address &&
        g_tls_prepared_buffer.linear_addr == linear && g_tls_prepared_buffer.output_count == plan.outputs.size()) {
        g_tls_prepared_buffer.jobs_addr = 0;
        g_tls_prepared_buffer.linear_addr = 0;
        g_tls_prepared_buffer.output_count = 0;
    } else {
        const auto* src_jobs = reinterpret_cast<const Job*>(plan.jobs.data());
        auto* out = static_cast<Job*>(jobs.map);
        const size_t job_bytes = plan.outputs.size() * sizeof(Job);
        for (size_t i = 0; i < plan.outputs.size(); ++i) {
            Job j = src_jobs[i];
            j.src = job_src(j, textures[plan.outputs[i].texture], jobs);
            j.dst += linear;
            out[i] = j;
        }
        if (plan.jobs.size() > job_bytes)
            std::memcpy(static_cast<uint8_t*>(jobs.map) + job_bytes, plan.jobs.data() + job_bytes,
                        plan.jobs.size() - job_bytes);
    }
    const Push push{jobs.address, luts_.address, static_cast<uint32_t>(plan.outputs.size()), kGroupsX};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_heap_);
    VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    pdi.offset = 0;
    pdi.data = {&push, sizeof push};
    cmd_push_data_(cmd, &pdi);
    vkCmdDispatch(cmd, std::min(plan.groups, kGroupsX), (plan.groups + kGroupsX - 1) / kGroupsX, 1);
}

} // namespace host::gfx
