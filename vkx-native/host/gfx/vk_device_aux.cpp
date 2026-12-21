#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

#include "gfx/vk_backend.h"

namespace host::gfx {

namespace {

constexpr uint32_t kDepthCopyVert[] = {
#include "twin_convert_vert.inc"
};
constexpr uint32_t kDepthCopyFrag[] = {
#include "depth_copy_frag.inc"
};
constexpr uint32_t kDepthCopyMsFrag[] = {
#include "depth_copy_ms_frag.inc"
};
constexpr uint32_t kDepthUpscaleFrag[] = {
#include "depth_upscale_frag.inc"
};
constexpr uint32_t kDepthCopyArrayVert[] = {
#include "depth_copy_array_vert.inc"
};
constexpr uint32_t kDepthCopyArrayFrag[] = {
#include "depth_copy_array_frag.inc"
};
constexpr uint32_t kImDepthDownsampleM0Frag[] = {
#include "im_depth_downsample_m0_frag.inc"
};
constexpr uint32_t kImDepthDownsampleM1Frag[] = {
#include "im_depth_downsample_m1_frag.inc"
};
constexpr uint32_t kImDepthDownsampleM2Frag[] = {
#include "im_depth_downsample_m2_frag.inc"
};
constexpr uint32_t kImDepthDownsampleM3Frag[] = {
#include "im_depth_downsample_m3_frag.inc"
};

} // namespace

struct VkDeviceContext::DeviceAuxState {
    mutable std::mutex scratch_mutex;
    std::vector<vk_detail::DeviceScratchSlab*> scratch_slabs;
    uint64_t scratch_pooled_bytes = 0;
    std::atomic<uint64_t> scratch_allocs{0}, scratch_reuses{0};
    std::atomic<uint64_t> scratch_device_local_allocs{0}, scratch_fallback_host_allocs{0};
    // perf-frametime (split geometry): whole slabs lent to one recording at a time, never trimmed or destroyed before
    // shutdown, so a steady demand allocates nothing (the general pool frees slabs past 64 MiB, and the driver then
    // clears every fresh allocation with a copy engine).
    std::mutex persist_mutex;
    std::vector<vk_detail::DeviceScratchSlab*> persist_slabs;
    vk_detail::DeviceScratchSlab* arena = nullptr;              // gate 61: the split-geometry record arena (current)
    std::vector<vk_detail::DeviceScratchSlab*> arena_retired;   // superseded arenas recordings still hold
    std::atomic<uint64_t> arena_growths{0};
    std::atomic<uint64_t> persist_allocs{0}, persist_bytes{0}, persist_refusals{0}, persist_early{0}, persist_trims{0};

    std::mutex depth_copy_mutex;
    std::vector<vk_detail::DepthCopyPipeEntry> depth_copy_pipelines;
    std::vector<vk_detail::DepthZropPipeEntry> depth_zrop_pipelines;
    uint32_t depth_upscale_sampler = 0;

    std::mutex indirect_args_prep_mutex;
    VkPipeline indirect_args_prep_pipe = VK_NULL_HANDLE;
    VkPipeline indirect_batch_prep_pipe = VK_NULL_HANDLE;
    std::atomic<bool> utility_pipelines_prebuilt{false};
};

template <>
void VkDeviceContext::PimplDeleter<VkDeviceContext::DeviceAuxState>::operator()(DeviceAuxState* p) const noexcept {
    delete p;
}

VkDeviceContext::PimplPtr<VkDeviceContext::DeviceAuxState> VkDeviceContext::make_device_aux_state() {
    return PimplPtr<DeviceAuxState>(new DeviceAuxState{});
}

void VkDeviceContext::destroy_device_aux_pipelines() {
    {
        std::lock_guard<std::mutex> lock(device_aux_->depth_copy_mutex);
        for (const auto& entry : device_aux_->depth_copy_pipelines)
            vkDestroyPipeline(device_, entry.pipeline, nullptr);
        device_aux_->depth_copy_pipelines.clear();
        for (const auto& entry : device_aux_->depth_zrop_pipelines)
            vkDestroyPipeline(device_, entry.pipeline, nullptr);
        device_aux_->depth_zrop_pipelines.clear();
        device_aux_->depth_upscale_sampler = 0;
        device_aux_->utility_pipelines_prebuilt.store(false, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lock(device_aux_->indirect_args_prep_mutex);
        if (device_aux_->indirect_args_prep_pipe) {
            vkDestroyPipeline(device_, device_aux_->indirect_args_prep_pipe, nullptr);
            device_aux_->indirect_args_prep_pipe = VK_NULL_HANDLE;
        }
        if (device_aux_->indirect_batch_prep_pipe) {
            vkDestroyPipeline(device_, device_aux_->indirect_batch_prep_pipe, nullptr);
            device_aux_->indirect_batch_prep_pipe = VK_NULL_HANDLE;
        }
    }
}

// Pooled GPU-only transfer scratch slabs (DEVICE_LOCAL GDDR VRAM, falling back to host-visible SysRAM only under
// extreme VRAM OOM). Used by recording_transfer_buffer() so GPU-to-GPU buffer-mediated copies (such as
// copy_depth_through_buffer for D32_SFLOAT_S8_UINT <-> D32_SFLOAT) stay on-card with zero PCIe traffic and zero
// per-frame vkAllocateMemory in steady state.
VkDeviceContext::DeviceScratchSlab* VkDeviceContext::acquire_device_scratch(uint64_t bytes, uint64_t align,
                                                                            VkBuffer& out_buf, uint64_t& out_offset) {
    constexpr uint64_t kDefaultSlabBytes = 16ull << 20; // fits a 2560x1440 D32F depth copy (14.06 MiB) in one slab
    const uint64_t req_bytes = std::max<uint64_t>(bytes, 16);
    const uint64_t a = std::max<uint64_t>(256, align); // power-of-two, >= 16 and GPU burst/copy offset alignment
    {
        std::lock_guard<std::mutex> lock(device_aux_->scratch_mutex);
        // Prefer an active slab with tail space (packs multiple transfers into disjoint byte ranges), else the
        // smallest idle slab that fits.
        DeviceScratchSlab* idle_hit = nullptr;
        for (DeviceScratchSlab* s : device_aux_->scratch_slabs) {
            const uint64_t off = (s->cursor + a - 1) & ~(a - 1);
            if (off + req_bytes <= s->capacity) {
                if (s->in_flight > 0) {
                    s->cursor = off + req_bytes;
                    ++s->in_flight;
                    out_buf = s->buffer;
                    out_offset = off;
                    device_aux_->scratch_reuses.fetch_add(1, std::memory_order_relaxed);
                    return s;
                }
                if (!idle_hit || s->capacity < idle_hit->capacity)
                    idle_hit = s;
            }
        }
        if (idle_hit) {
            idle_hit->cursor = req_bytes;
            idle_hit->in_flight = 1;
            out_buf = idle_hit->buffer;
            out_offset = 0;
            device_aux_->scratch_reuses.fetch_add(1, std::memory_order_relaxed);
            return idle_hit;
        }
    }
    const uint64_t cap = std::max<uint64_t>(kDefaultSlabBytes, (req_bytes + 0xffffull) & ~0xffffull);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = cap;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    gpu_memory_.card().share_between_queues(bci);
    auto* s = new DeviceScratchSlab();
    s->capacity = cap;
    if (vkCreateBuffer(device_, &bci, nullptr, &s->buffer) != VK_SUCCESS) {
        delete s;
        stop_loudly("out of memory for a device transfer scratch slab", 0);
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, s->buffer, &req);

    // Memory type preference:
    //   1. Pure DEVICE_LOCAL (not HOST_VISIBLE): full discrete GDDR VRAM without consuming small BAR1 aperture.
    //   2. Any DEVICE_LOCAL: unified-memory iGPUs / llvmpipe, or ReBAR VRAM if pure VRAM failed.
    //   3. HOST_VISIBLE | HOST_COHERENT: last-resort OOM fallback if every DEVICE_LOCAL heap is exhausted.
    uint32_t candidates[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t cand_count = 0;
    auto push_candidate = [&](uint32_t idx) {
        if (idx == UINT32_MAX)
            return;
        for (uint32_t j = 0; j < cand_count; ++j)
            if (candidates[j] == idx)
                return;
        candidates[cand_count++] = idx;
    };
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if (!(req.memoryTypeBits & (1u << i)))
            continue;
        const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            push_candidate(i);
            break;
        }
    }
    push_candidate(find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
    push_candidate(find_memory_type(req.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));

    bool allocated = false;
    for (uint32_t j = 0; j < cand_count; ++j) {
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = candidates[j];
        if (gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &s->memory) == VK_SUCCESS) {
            s->memory_props = mem_props_.memoryTypes[candidates[j]].propertyFlags;
            allocated = true;
            break;
        }
    }
    if (!allocated || vkBindBufferMemory(device_, s->buffer, s->memory, 0) != VK_SUCCESS) {
        if (s->memory)
            gpu_memory_.card().free(s->memory);
        vkDestroyBuffer(device_, s->buffer, nullptr);
        delete s;
        stop_loudly("out of memory for a device transfer scratch slab", 0);
    }
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, s->buffer};
    s->device_address = vkGetBufferDeviceAddress(device_, &bdai);
    s->cursor = req_bytes;
    s->in_flight = 1;
    {
        std::lock_guard<std::mutex> lock(device_aux_->scratch_mutex);
        device_aux_->scratch_slabs.push_back(s);
        device_aux_->scratch_pooled_bytes += cap;
    }
    device_aux_->scratch_allocs.fetch_add(1, std::memory_order_relaxed);
    if (s->memory_props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        device_aux_->scratch_device_local_allocs.fetch_add(1, std::memory_order_relaxed);
    else
        device_aux_->scratch_fallback_host_allocs.fetch_add(1, std::memory_order_relaxed);
    out_buf = s->buffer;
    out_offset = 0;
    return s;
}

void VkDeviceContext::release_device_scratch(DeviceScratchSlab* slab) {
    constexpr uint64_t kMaxPooledBytes = 64ull << 20; // retain steady-state slabs (1440p=16-32 MiB, 4K=32-64 MiB)
    bool destroy_now = false;
    {
        std::lock_guard<std::mutex> lock(device_aux_->scratch_mutex);
        if (--slab->in_flight == 0) {
            slab->cursor = 0;
            // Trim bursts above the pool cap and never retain an OOM host-fallback slab once idle.
            const bool is_fallback = !(slab->memory_props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (is_fallback || device_aux_->scratch_pooled_bytes > kMaxPooledBytes) {
                device_aux_->scratch_slabs.erase(
                    std::remove(device_aux_->scratch_slabs.begin(), device_aux_->scratch_slabs.end(), slab),
                    device_aux_->scratch_slabs.end());
                device_aux_->scratch_pooled_bytes -= slab->capacity;
                destroy_now = true;
            }
        }
    }
    if (destroy_now) {
        vkDestroyBuffer(device_, slab->buffer, nullptr);
        gpu_memory_.card().free(slab->memory);
        delete slab;
    }
}

// A device-local, device-addressed buffer of `cap` bytes (pure VRAM preferred), for the split-geometry pools.
vk_detail::DeviceScratchSlab* VkDeviceContext::create_device_slab(uint64_t cap, const char* what) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = cap;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    gpu_memory_.card().share_between_queues(bci);
    auto* s = new DeviceScratchSlab();
    s->capacity = cap;
    if (vkCreateBuffer(device_, &bci, nullptr, &s->buffer) != VK_SUCCESS)
        stop_loudly(what, 0);
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, s->buffer, &req);
    bool allocated = false;
    for (int pass = 0; pass < 2 && !allocated; ++pass)
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount && !allocated; ++i) {
            const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u << i)) || !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                continue;
            if (pass == 0 && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                continue; // pure VRAM first
            VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = i;
            if (gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &s->memory) == VK_SUCCESS) {
                s->memory_props = f;
                allocated = true;
            }
        }
    if (!allocated || vkBindBufferMemory(device_, s->buffer, s->memory, 0) != VK_SUCCESS)
        stop_loudly(what, 0);
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, s->buffer};
    s->device_address = vkGetBufferDeviceAddress(device_, &bdai);
    return s;
}

// perf-frametime gate 67: the access census arena (vk_census.h): host-visible device-local memory (ReBAR), mapped for
// the life of the process (a diagnostic; never freed).
bool VkDeviceContext::census_arena(uint64_t bytes, uint64_t& device_address, uint8_t*& map) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    gpu_memory_.card().share_between_queues(bci);
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device_, &bci, nullptr, &buf) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buf, &req);
    VkDeviceMemory mem = VK_NULL_HANDLE;
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool allocated = false;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount && !allocated; ++i) {
        if (!(req.memoryTypeBits & (1u << i)) || (mem_props_.memoryTypes[i].propertyFlags & want) != want)
            continue;
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = i;
        allocated = gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &mem) == VK_SUCCESS;
    }
    void* p = nullptr;
    if (!allocated || vkBindBufferMemory(device_, buf, mem, 0) != VK_SUCCESS ||
        vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
        vkDestroyBuffer(device_, buf, nullptr);
        if (allocated)
            gpu_memory_.card().free(mem);
        return false;
    }
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buf};
    device_address = vkGetBufferDeviceAddress(device_, &bdai);
    map = static_cast<uint8_t*>(p);
    return true;
}

void VkDeviceContext::destroy_device_slab(vk_detail::DeviceScratchSlab* s) {
    if (s->buffer)
        vkDestroyBuffer(device_, s->buffer, nullptr);
    if (s->memory)
        gpu_memory_.card().free(s->memory);
    delete s;
}

// Gate 61 (M4A): the split-geometry record arena. One buffer that every zero-cut prologue on the graphics queue points
// its records at: each prologue's first barrier (ALL_COMMANDS -> compute, same queue) finishes every earlier command
// (the previous prologue's copy-mesh draws, which read their records, included) before its phase 1 writes, and its
// batch prep resets the pool header, so the records of one prologue never outlive the next. Every direct list goes
// through lane 0, the one lane on the graphics queue, in submission order, and a recording's segments go in in order,
// so no other list's prologue runs between a prologue and its draws.
// The arena only grows: a request larger than the current one makes a new current arena of `min_bytes`; the old one is
// destroyed when no recording that recorded its address is left (each recording holds it until its reset, so a closed
// list executed again, without a Reset, still finds its own arena).
VkBuffer VkDeviceContext::split_record_arena(Recording& rec, uint64_t min_bytes, uint64_t& device_address,
                                             uint64_t& capacity, bool* grew) {
    DeviceScratchSlab* a = nullptr;
    DeviceScratchSlab* dead = nullptr;
    {
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        a = device_aux_->arena;
    }
    if (!a || a->capacity < min_bytes) {
        DeviceScratchSlab* fresh = create_device_slab(min_bytes, "out of device memory for the split-geometry record arena");
        fresh->in_flight = 1; // current
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        DeviceScratchSlab* old = device_aux_->arena;
        if (old && old->capacity >= min_bytes) { // another thread grew it meanwhile
            dead = fresh;
        } else {
            device_aux_->arena = fresh;
            device_aux_->arena_growths.fetch_add(1, std::memory_order_relaxed);
            if (old) {
                old->in_flight = 0; // superseded
                if (!old->lent_refs) {
                    auto& v = device_aux_->arena_retired;
                    v.erase(std::remove(v.begin(), v.end(), old), v.end());
                    dead = old;
                } else
                    device_aux_->arena_retired.push_back(old);
            }
            if (grew)
                *grew = true;
        }
    }
    {
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        a = device_aux_->arena;
        ++a->lent_refs;
    }
    if (dead)
        destroy_device_slab(dead);
    rec.on_reset.push_back([this, a] {
        DeviceScratchSlab* gone = nullptr;
        {
            std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
            if (--a->lent_refs == 0 && !a->in_flight) { // superseded and no recording left that recorded it
                auto& v = device_aux_->arena_retired;
                v.erase(std::remove(v.begin(), v.end(), a), v.end());
                gone = a;
            }
        }
        if (gone)
            destroy_device_slab(gone);
    });
    device_address = a->device_address;
    capacity = a->capacity;
    return a->buffer;
}

void VkDeviceContext::split_arena_stats(uint64_t& bytes, uint64_t& growths, uint32_t& retired_alive) const {
    std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
    bytes = device_aux_->arena ? device_aux_->arena->capacity : 0;
    growths = device_aux_->arena_growths.load(std::memory_order_relaxed);
    retired_alive = uint32_t(device_aux_->arena_retired.size());
}

VkBuffer VkDeviceContext::recording_persistent_scratch(Recording& rec, uint64_t bytes, uint64_t& offset,
                                                       uint64_t& device_address, uint64_t* capacity) {
    // gate 47/48: size classes (4, 8, 16, 32, 44, 64 MiB), freed only under cap pressure (a steady demand allocates nothing)
    uint32_t cls = 0;
    while (cls + 1u < kPersistentClasses && persistent_class_bytes(cls) < bytes)
        ++cls;
    const uint64_t cap = persistent_class_bytes(cls);
    // a hard cap on the slabs' VRAM (GFX_SPLIT_POOL_CAP_MB, default 1536)
    static const uint64_t cap_bytes = [] {
        const char* e = std::getenv("GFX_SPLIT_POOL_CAP_MB");
        const long n = e ? std::strtol(e, nullptr, 10) : 0;
        return uint64_t(n >= 64 && n <= 4096 ? n : 1536) << 20;
    }();
    DeviceScratchSlab* slab = nullptr;
    bool make = false;
    std::vector<DeviceScratchSlab*> trimmed;
    if (bytes <= kPersistentSlabBytes) {
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        // a free slab of the class, or up to two classes larger (best fit)
        for (DeviceScratchSlab* s : device_aux_->persist_slabs)
            if (!s->in_flight && s->capacity >= cap && s->capacity <= cap * 4u && (!slab || s->capacity < slab->capacity))
                slab = s;
        // none: a new one of the class under the cap; past the cap, any larger free slab
        if (!slab && device_aux_->persist_bytes.load(std::memory_order_relaxed) + cap <= cap_bytes) {
            make = true;
            device_aux_->persist_bytes.fetch_add(cap, std::memory_order_relaxed); // reserved under the lock
        }
        if (!slab && !make)
            for (DeviceScratchSlab* s : device_aux_->persist_slabs)
                if (!s->in_flight && s->capacity >= bytes && (!slab || s->capacity < slab->capacity))
                    slab = s;
        if (!slab && !make) {
            // gate 47b, cap pressure and no idle slab big enough: free idle smaller slabs no recording still holds
            // (smallest first) if that makes room for one of the class
            std::vector<DeviceScratchSlab*> idle;
            for (DeviceScratchSlab* s : device_aux_->persist_slabs)
                if (!s->in_flight && !s->lent_refs && s->capacity < cap)
                    idle.push_back(s);
            std::sort(idle.begin(), idle.end(), [](auto* a, auto* b) { return a->capacity < b->capacity; });
            const uint64_t have = device_aux_->persist_bytes.load(std::memory_order_relaxed);
            uint64_t freed = 0;
            size_t n = 0;
            while (n < idle.size() && have - freed + cap > cap_bytes)
                freed += idle[n++]->capacity;
            if (have - freed + cap <= cap_bytes) {
                trimmed.assign(idle.begin(), idle.begin() + ptrdiff_t(n));
                auto& v = device_aux_->persist_slabs;
                for (DeviceScratchSlab* s : trimmed)
                    v.erase(std::remove(v.begin(), v.end(), s), v.end());
                device_aux_->persist_bytes.fetch_sub(freed, std::memory_order_relaxed);
                device_aux_->persist_bytes.fetch_add(cap, std::memory_order_relaxed);
                device_aux_->persist_trims.fetch_add(n, std::memory_order_relaxed);
                make = true;
            }
        }
        if (slab)
            slab->in_flight = 1;
    }
    for (DeviceScratchSlab* s : trimmed) { // idle and released by every recording that held it: the GPU is done with it
        vkDestroyBuffer(device_, s->buffer, nullptr);
        gpu_memory_.card().free(s->memory);
        delete s;
    }
    if (!slab && !make) { // none free and the cap reached: the caller goes without (the stretch's draws stay whole)
        device_aux_->persist_refusals.fetch_add(1, std::memory_order_relaxed);
        offset = 0;
        device_address = 0;
        if (capacity)
            *capacity = 0;
        return VK_NULL_HANDLE;
    }
    if (!slab) {
        DeviceScratchSlab* s = create_device_slab(cap, "split-geometry pool slab");
        s->in_flight = 1;
        slab = s;
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        device_aux_->persist_slabs.push_back(s);
        device_aux_->persist_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t gen;
    {
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        gen = slab->generation;
        ++slab->lent_refs;
    }
    rec.on_reset.push_back([this, slab, gen] {
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        --slab->lent_refs;
        if (slab->generation == gen) { // not already returned early (and lent again)
            slab->in_flight = 0;
            ++slab->generation;
        }
    });
    offset = 0;
    device_address = slab->device_address;
    if (capacity)
        *capacity = slab->capacity;
    return slab->buffer;
}

void VkDeviceContext::persistent_scratch_classes(uint32_t count[6], uint32_t in_use[6], uint64_t* trims) const {
    for (uint32_t i = 0; i < kPersistentClasses; ++i)
        count[i] = in_use[i] = 0;
    if (trims)
        *trims = device_aux_->persist_trims.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
    for (const DeviceScratchSlab* s : device_aux_->persist_slabs) {
        uint32_t c = 0;
        while (c + 1u < kPersistentClasses && persistent_class_bytes(c) < s->capacity)
            ++c;
        ++count[c];
        in_use[c] += s->in_flight ? 1u : 0u;
    }
}

void VkDeviceContext::persistent_scratch_return_early(VkBuffer buffer) {
    std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
    for (DeviceScratchSlab* s : device_aux_->persist_slabs)
        if (s->buffer == buffer && s->in_flight) {
            s->in_flight = 0;
            ++s->generation; // the recording's own return at reset becomes a no-op
            device_aux_->persist_early.fetch_add(1, std::memory_order_relaxed);
            return;
        }
}

void VkDeviceContext::persistent_scratch_stats(uint64_t& allocs, uint64_t& bytes, uint32_t& in_use,
                                               uint64_t& refusals, uint64_t& early) const {
    allocs = device_aux_->persist_allocs.load(std::memory_order_relaxed);
    bytes = device_aux_->persist_bytes.load(std::memory_order_relaxed);
    refusals = device_aux_->persist_refusals.load(std::memory_order_relaxed);
    early = device_aux_->persist_early.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
    in_use = 0;
    for (const DeviceScratchSlab* s : device_aux_->persist_slabs)
        in_use += s->in_flight ? 1u : 0u;
}

void VkDeviceContext::destroy_device_scratch_pool() {
    std::vector<DeviceScratchSlab*> dead;
    {
        std::lock_guard<std::mutex> lock(device_aux_->scratch_mutex);
        dead.swap(device_aux_->scratch_slabs);
        device_aux_->scratch_pooled_bytes = 0;
    }
    {
        std::lock_guard<std::mutex> lock(device_aux_->persist_mutex);
        dead.insert(dead.end(), device_aux_->persist_slabs.begin(), device_aux_->persist_slabs.end());
        device_aux_->persist_slabs.clear();
        dead.insert(dead.end(), device_aux_->arena_retired.begin(), device_aux_->arena_retired.end());
        device_aux_->arena_retired.clear();
        if (device_aux_->arena)
            dead.push_back(device_aux_->arena);
        device_aux_->arena = nullptr;
    }
    for (DeviceScratchSlab* s : dead) {
        if (s->buffer)
            vkDestroyBuffer(device_, s->buffer, nullptr);
        if (s->memory)
            gpu_memory_.card().free(s->memory);
        delete s;
    }
}

VkBuffer VkDeviceContext::recording_transfer_buffer(Recording& rec, uint64_t bytes, uint64_t& offset) {
    VkBuffer buf = VK_NULL_HANDLE;
    DeviceScratchSlab* slab = acquire_device_scratch(bytes, 256, buf, offset);
    rec.on_reset.push_back([this, slab] { release_device_scratch(slab); });
    return buf;
}

VkBuffer VkDeviceContext::recording_indirect_scratch(Recording& rec, uint64_t bytes, uint64_t& offset,
                                                     uint64_t& device_address) {
    VkBuffer buf = VK_NULL_HANDLE;
    DeviceScratchSlab* slab = acquire_device_scratch(bytes, 256, buf, offset);
    device_address = slab->device_address + offset;
    rec.on_reset.push_back([this, slab] { release_device_scratch(slab); });
    return buf;
}

VkPipeline VkDeviceContext::indirect_args_prep_pipeline() {
    std::lock_guard<std::mutex> lock(device_aux_->indirect_args_prep_mutex);
    if (device_aux_->indirect_args_prep_pipe)
        return device_aux_->indirect_args_prep_pipe;
    static constexpr uint32_t kPrepSpv[] = {
#include "indirect_args_prep_comp.inc"
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kPrepSpv);
    smci.pCode = kPrepSpv;
    if (vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS)
        stop_loudly("indirect_args_prep: vkCreateShaderModule failed", 0);
    VkShaderDescriptorSetAndBindingMappingInfoEXT empty_mi{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &f2};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.pNext = &empty_mi;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    const VkResult pr =
        vkCreateComputePipelines(device_, pipeline_cache_, 1u, &cpci, nullptr, &device_aux_->indirect_args_prep_pipe);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (pr != VK_SUCCESS || !device_aux_->indirect_args_prep_pipe)
        stop_loudly("indirect_args_prep: vkCreateComputePipelines failed", 0);
    return device_aux_->indirect_args_prep_pipe;
}

VkPipeline VkDeviceContext::indirect_batch_prep_pipeline() {
    std::lock_guard<std::mutex> lock(device_aux_->indirect_args_prep_mutex);
    if (device_aux_->indirect_batch_prep_pipe)
        return device_aux_->indirect_batch_prep_pipe;
    static constexpr uint32_t kBatchPrepSpv[] = {
#include "indirect_batch_prep_comp.inc"
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kBatchPrepSpv);
    smci.pCode = kBatchPrepSpv;
    if (vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS)
        stop_loudly("indirect_batch_prep: vkCreateShaderModule failed", 0);
    VkShaderDescriptorSetAndBindingMappingInfoEXT empty_mi{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &f2};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.pNext = &empty_mi;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    const VkResult pr =
        vkCreateComputePipelines(device_, pipeline_cache_, 1u, &cpci, nullptr, &device_aux_->indirect_batch_prep_pipe);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (pr != VK_SUCCESS || !device_aux_->indirect_batch_prep_pipe)
        stop_loudly("indirect_batch_prep: vkCreateComputePipelines failed", 0);
    return device_aux_->indirect_batch_prep_pipe;
}

VkDeviceContext::DeviceScratchStats VkDeviceContext::device_scratch_stats_for_test() const {
    DeviceScratchStats st{};
    st.allocs = device_aux_->scratch_allocs.load(std::memory_order_relaxed);
    st.reuses = device_aux_->scratch_reuses.load(std::memory_order_relaxed);
    st.device_local_allocs = device_aux_->scratch_device_local_allocs.load(std::memory_order_relaxed);
    st.fallback_host_allocs = device_aux_->scratch_fallback_host_allocs.load(std::memory_order_relaxed);
    st.direct_depth_copies = direct_depth_copies_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(device_aux_->scratch_mutex);
    st.pooled_bytes = device_aux_->scratch_pooled_bytes;
    st.slab_count = uint32_t(device_aux_->scratch_slabs.size());
    return st;
}

VkMemoryPropertyFlags VkDeviceContext::device_scratch_memory_props_for_test(VkBuffer buf) const {
    std::lock_guard<std::mutex> lock(device_aux_->scratch_mutex);
    for (const DeviceScratchSlab* s : device_aux_->scratch_slabs)
        if (s->buffer == buf)
            return s->memory_props;
    return 0;
}

VkPipeline VkDeviceContext::depth_copy_pipeline(VkFormat target, VkSampleCountFlagBits samples) {
    std::lock_guard<std::mutex> lock(device_aux_->depth_copy_mutex);
    for (const auto& entry : device_aux_->depth_copy_pipelines)
        if (entry.format == target && entry.samples == samples)
            return entry.pipeline;
    auto make_module = [&](const uint32_t* words, size_t bytes) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = words;
        VkShaderModule m = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &mi, nullptr, &m) != VK_SUCCESS)
            stop_loudly("direct depth copy pass: shader module creation failed", 0);
        return m;
    };
    const bool is_msaa = samples != VK_SAMPLE_COUNT_1_BIT;
    const VkShaderModule vs = make_module(kDepthCopyVert, sizeof kDepthCopyVert);
    const VkShaderModule fs = is_msaa ? make_module(kDepthCopyMsFrag, sizeof kDepthCopyMsFrag)
                                      : make_module(kDepthCopyFrag, sizeof kDepthCopyFrag);
    VkDescriptorSetAndBindingMappingEXT map{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT};
    map.bindingCount = 1;
    map.resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    map.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    map.sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
    VkShaderDescriptorSetAndBindingMappingInfoEXT mapping{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapping.mappingCount = 1;
    mapping.pMappings = &map;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pNext = &mapping;
    stages[0].pName = stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = samples;
    if (is_msaa) {
        ms.sampleShadingEnable = VK_TRUE;
        ms.minSampleShading = 1.0f;
    }
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    ds.stencilTestEnable = VK_FALSE;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsi.dynamicStateCount = 2;
    dsi.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.depthAttachmentFormat = target;
    const bool has_stencil = target == VK_FORMAT_D32_SFLOAT_S8_UINT || target == VK_FORMAT_D16_UNORM_S8_UINT ||
                             target == VK_FORMAT_D24_UNORM_S8_UINT;
    ri.stencilAttachmentFormat = has_stencil ? target : VK_FORMAT_UNDEFINED;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &ri};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dsi;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, pipeline_cache_, 1, &ci, nullptr, &pipe) != VK_SUCCESS)
        stop_loudly("direct depth copy pass: pipeline creation failed", 0);
    vkDestroyShaderModule(device_, vs, nullptr);
    vkDestroyShaderModule(device_, fs, nullptr);
    device_aux_->depth_copy_pipelines.push_back({target, samples, pipe});
    return pipe;
}

void VkDeviceContext::init_depth_upscale_sampler() {
    std::lock_guard<std::mutex> lock(device_aux_->depth_copy_mutex);
    if (device_aux_->depth_upscale_sampler)
        return;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = VK_FILTER_NEAREST;
    si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.minLod = 0.0f;
    si.maxLod = 12.0f;
    device_aux_->depth_upscale_sampler = heaps_.add_sampler(si);
}

VkPipeline VkDeviceContext::depth_zrop_pipeline(DepthZropKind kind, VkFormat target, uint32_t& out_sampler_index) {
    std::lock_guard<std::mutex> lock(device_aux_->depth_copy_mutex);
    if (!device_aux_->depth_upscale_sampler) {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = VK_FILTER_NEAREST;
        si.minFilter = VK_FILTER_NEAREST;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.minLod = 0.0f;
        si.maxLod = 12.0f;
        device_aux_->depth_upscale_sampler = heaps_.add_sampler(si);
    }
    out_sampler_index = device_aux_->depth_upscale_sampler;
    for (const auto& entry : device_aux_->depth_zrop_pipelines)
        if (entry.kind == kind && entry.format == target)
            return entry.pipeline;
    auto make_module = [&](const uint32_t* words, size_t bytes) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = words;
        VkShaderModule m = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &mi, nullptr, &m) != VK_SUCCESS)
            stop_loudly("direct depth Z-ROP pass: shader module creation failed", 0);
        return m;
    };
    const uint32_t* vs_words = kDepthCopyVert;
    size_t vs_bytes = sizeof kDepthCopyVert;
    const uint32_t* fs_words = kDepthUpscaleFrag;
    size_t fs_bytes = sizeof kDepthUpscaleFrag;
    switch (kind) {
    case DepthZropKind::Upscale23219:
        break;
    case DepthZropKind::ShadowCopyArray23554:
        vs_words = kDepthCopyArrayVert;
        vs_bytes = sizeof kDepthCopyArrayVert;
        fs_words = kDepthCopyArrayFrag;
        fs_bytes = sizeof kDepthCopyArrayFrag;
        break;
    case DepthZropKind::ImCopy26690:
        fs_words = kImDepthDownsampleM0Frag;
        fs_bytes = sizeof kImDepthDownsampleM0Frag;
        break;
    case DepthZropKind::ImDownsample1:
        fs_words = kImDepthDownsampleM1Frag;
        fs_bytes = sizeof kImDepthDownsampleM1Frag;
        break;
    case DepthZropKind::ImDownsample2:
        fs_words = kImDepthDownsampleM2Frag;
        fs_bytes = sizeof kImDepthDownsampleM2Frag;
        break;
    case DepthZropKind::ImDownsample2HalfWidth:
        fs_words = kImDepthDownsampleM3Frag;
        fs_bytes = sizeof kImDepthDownsampleM3Frag;
        break;
    }
    const VkShaderModule vs = make_module(vs_words, vs_bytes);
    const VkShaderModule fs = make_module(fs_words, fs_bytes);
    VkDescriptorSetAndBindingMappingEXT maps[2]{};
    maps[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    maps[0].descriptorSet = 0;
    maps[0].firstBinding = 0;
    maps[0].bindingCount = 1;
    maps[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    maps[0].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    maps[0].sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
    maps[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    maps[1].descriptorSet = 0;
    maps[1].firstBinding = 1;
    maps[1].bindingCount = 1;
    maps[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT;
    maps[1].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    maps[1].sourceData.constantOffset.heapArrayStride = heaps_.sampler_stride();
    maps[1].sourceData.constantOffset.samplerHeapArrayStride = heaps_.sampler_stride();
    VkShaderDescriptorSetAndBindingMappingInfoEXT mapping{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapping.mappingCount = 2;
    mapping.pMappings = maps;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pNext = &mapping;
    stages[0].pName = stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    ds.stencilTestEnable = VK_FALSE;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsi.dynamicStateCount = 2;
    dsi.pDynamicStates = dyn;
    const bool has_stencil = target == VK_FORMAT_D32_SFLOAT_S8_UINT || target == VK_FORMAT_D16_UNORM_S8_UINT;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.depthAttachmentFormat = target;
    ri.stencilAttachmentFormat = has_stencil ? target : VK_FORMAT_UNDEFINED;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &ri};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dsi;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, pipeline_cache_, 1, &ci, nullptr, &pipe) != VK_SUCCESS)
        stop_loudly("direct depth Z-ROP pass: pipeline creation failed", 0);
    vkDestroyShaderModule(device_, vs, nullptr);
    vkDestroyShaderModule(device_, fs, nullptr);
    device_aux_->depth_zrop_pipelines.push_back({kind, target, pipe});
    return pipe;
}

void VkDeviceContext::prebuild_utility_pipelines() {
    if (!device_ || device_aux_->utility_pipelines_prebuilt.load(std::memory_order_acquire))
        return;
    (void)indirect_args_prep_pipeline();
    (void)indirect_batch_prep_pipeline();
    const bool float_zrop = unrestricted_float_depth_zrop_enabled();
    VkFormat fmts[4]{};
    uint32_t nfmts = 0;
    fmts[nfmts++] = VK_FORMAT_D16_UNORM;
    if (caps_.d16s8)
        fmts[nfmts++] = VK_FORMAT_D16_UNORM_S8_UINT;
    if (float_zrop) {
        fmts[nfmts++] = VK_FORMAT_D32_SFLOAT;
        fmts[nfmts++] = VK_FORMAT_D32_SFLOAT_S8_UINT;
    }
    const DepthZropKind kinds[] = {
        DepthZropKind::Upscale23219,  DepthZropKind::ShadowCopyArray23554, DepthZropKind::ImCopy26690,
        DepthZropKind::ImDownsample1, DepthZropKind::ImDownsample2,        DepthZropKind::ImDownsample2HalfWidth,
    };
    uint32_t sampler_idx = 0;
    for (uint32_t fi = 0; fi < nfmts; ++fi) {
        const VkFormat fmt = fmts[fi];
        (void)depth_copy_pipeline(fmt, VK_SAMPLE_COUNT_1_BIT);
        for (DepthZropKind k : kinds) {
            if (k == DepthZropKind::ShadowCopyArray23554 && !caps_.shader_output_layer)
                continue;
            (void)depth_zrop_pipeline(k, fmt, sampler_idx);
        }
    }
    device_aux_->utility_pipelines_prebuilt.store(true, std::memory_order_release);
}

bool VkDeviceContext::utility_pipelines_prebuilt_for_test() const noexcept {
    return device_aux_ && device_aux_->utility_pipelines_prebuilt.load(std::memory_order_acquire);
}

} // namespace host::gfx
