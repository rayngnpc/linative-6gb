// Placed card mappings (VK_EXT_map_memory_placed) and Linux discrete requirement policy.
// Linux only: Windows uses VK_EXT_external_memory_host + ReBAR twins (placed_frame_maps_windows.cpp).
#include "gfx/memory/gpu_memory_internal.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>

namespace host::gfx::memory {

std::string GpuMemory::check_discrete_requirements(const char* device_name, bool has_placed_ext, uint64_t rebar_bytes,
                                                   uint64_t device_local_bytes, bool has_external_memory_fd,
                                                   bool /*has_external_memory_host*/, bool small_bar_host) {
    const char* name = device_name ? device_name : "<unknown>";
    if (!has_placed_ext) {
        return std::string("discrete GPU '") + name +
               "' does not expose VK_EXT_map_memory_placed (memoryMapPlaced + memoryUnmapReserve): "
               "required for FrameArena and HostHeap (on AMD: Mesa 26.2 or newer)";
    }
    const uint64_t min_full_bar = std::min<uint64_t>(device_local_bytes, 1ull << 30);
    if (rebar_bytes == 0 || (rebar_bytes < min_full_bar && (!small_bar_host || rebar_bytes < (128ull << 20)))) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "discrete GPU '%s' does not expose full Resizable BAR (rebar=%llu MiB, device_local=%llu MiB): "
                      "enable Above 4G Decoding + Resizable BAR in BIOS",
                      name, static_cast<unsigned long long>(rebar_bytes >> 20),
                      static_cast<unsigned long long>(device_local_bytes >> 20));
        return buf;
    }
    if (!has_external_memory_fd) {
        return std::string("discrete GPU '") + name +
               "' does not expose VK_KHR_external_memory_fd (vkGetMemoryFdKHR): "
               "required for FrameArena twin commit mapping";
    }
    return {};
}

// Remaps [lo, hi) (4 KiB aligned, inside rs) back to the region's memfd frames with PROT_READ|PROT_WRITE.
void GpuMemory::Impl::remap_memfd_range(RegionState* rs, uint64_t lo, uint64_t hi) {
    const int fd = host::mem::frame_file();
    uint64_t cur = lo;
    while (cur < hi) {
        const uint64_t page = (cur - rs->base) / kPage;
        const uint64_t sub_off = cur % kPage;
        const uint32_t f = rs->frames[page];
        if (!f)
            stop("remap_memfd_range at 0x%llx (%s): unmapped page", static_cast<unsigned long long>(cur), rs->cls.pool);
        uint64_t end = std::min(hi, rs->base + (page + 1) * kPage);
        if (sub_off == 0) {
            uint64_t p = page + 1;
            while (end < hi && p < rs->npages && rs->frames[p] == f + (p - page)) {
                end = std::min(hi, rs->base + (p + 1) * kPage);
                ++p;
            }
        }
        const uint64_t len = end - cur;
        void* r = mmap(reinterpret_cast<void*>(cur), len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd,
                       static_cast<off_t>(static_cast<uint64_t>(f) * kPage + sub_off));
        if (r != reinterpret_cast<void*>(cur))
            stop("remap_memfd_range mmap(0x%llx, 0x%llx) failed: %s", static_cast<unsigned long long>(cur),
                 static_cast<unsigned long long>(len), std::strerror(errno));
        cur = end;
    }
}

// A whole pool in the card's CPU-visible memory, mapped at the game's address. The pool takes the place of its copy
// on the card, so the share kept for other memory does not bound it: only what the card can show the CPU does.
bool GpuMemory::Impl::can_place_pool(uint64_t size) const {
    return !small_bar_host && !disable_pool_placement_for_test && !unified_memory && has_placed && rebar_type != UINT32_MAX &&
           rebar_heap != UINT32_MAX && mem_props.memoryHeaps[rebar_heap].size >= size + (64ull << 20) + bar_used;
}

PlacedBuffer* GpuMemory::Impl::allocate_placed_pool_locked(uint64_t va, uint64_t size, const char* pool,
                                                           PlacedAllocFailure* out_fail) {
    auto set_fail = [&](const char* reason, VkResult r) {
        if (out_fail)
            *out_fail = {reason, r};
    };
    if (!size || (va & (kPage - 1)) || (size & (kPage - 1))) {
        set_fail("alignment_or_zero", VK_ERROR_VALIDATION_FAILED_EXT);
        return nullptr;
    }
    if (!can_place_pool(size)) {
        const bool rebar_ready = !disable_pool_placement_for_test && !unified_memory && has_placed &&
                                 rebar_type != UINT32_MAX && rebar_heap != UINT32_MAX;
        set_fail(rebar_ready ? "bar_size_cap" : "no_rebar_placed", VK_ERROR_OUT_OF_DEVICE_MEMORY);
        return nullptr;
    }
    reclaim();
    auto* pb = new PlacedBuffer;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = mirror_usage_for(opt);
    card.share_between_queues(bi);
    if (const VkResult r = vkCreateBuffer(ctx.device, &bi, nullptr, &pb->buffer); r != VK_SUCCESS) {
        delete pb;
        set_fail("vkCreateBuffer", r);
        return nullptr;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, pb->buffer, &req);
    if (!(req.memoryTypeBits & (1u << rebar_type))) {
        vkDestroyBuffer(ctx.device, pb->buffer, nullptr);
        delete pb;
        set_fail("rebar_memtype_incompatible", VK_ERROR_FEATURE_NOT_PRESENT);
        return nullptr;
    }
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.allocationSize = std::max<uint64_t>(req.size, size);
    ai.memoryTypeIndex = rebar_type;
    if (const VkResult r = card.allocate(MemClass::Shared, ai, &pb->memory); r != VK_SUCCESS) {
        vkDestroyBuffer(ctx.device, pb->buffer, nullptr);
        delete pb;
        set_fail("vkAllocateMemory", r);
        return nullptr;
    }
    if (const VkResult r = vkBindBufferMemory(ctx.device, pb->buffer, pb->memory, 0); r != VK_SUCCESS)
        stop("binding the %llu MiB buffer of %s failed (VkResult %d)", static_cast<unsigned long long>(size >> 20),
             pool, static_cast<int>(r));
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = pb->buffer;
    pb->device_address = vkGetBufferDeviceAddress(ctx.device, &da);
    VkMemoryMapPlacedInfoEXT pinfo{VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT};
    pinfo.pPlacedAddress = reinterpret_cast<void*>(va);
    VkMemoryMapInfo mi{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO};
    mi.pNext = &pinfo;
    mi.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
    mi.memory = pb->memory;
    mi.offset = 0;
    mi.size = VK_WHOLE_SIZE;
    void* mapped = nullptr;
    const VkResult mr = map_memory2(ctx.device, &mi, &mapped);
    if (mr != VK_SUCCESS || mapped != reinterpret_cast<void*>(va)) {
        vkDestroyBuffer(ctx.device, pb->buffer, nullptr);
        card.free(pb->memory);
        delete pb;
        set_fail(mr != VK_SUCCESS ? "vkMapMemory2" : "vkMapMemory2_wrong_addr", mr);
        return nullptr;
    }
    pb->va = va;
    pb->size = size;
    pb->mapped = true;
    pb->pool = pool;
    pb->whole_pool = true;
    st.tier2_placed_bytes += size;
    ++st.tier2_placed_count;
    active_placed.push_back(pb);
    return pb;
}

PlacedBuffer* GpuMemory::Impl::allocate_placed_locked(uint64_t va, uint64_t size, const char* pool, bool use_sysmem,
                                                      PlacedAllocFailure* out_fail, bool want_twin_map) {
    auto set_fail = [&](const char* reason, VkResult r) {
        if (out_fail)
            *out_fail = {reason, r};
    };
    // The twin-mapped buffer is exportable, so its type comes from the exportable mask (issue 30).
    const uint32_t target_type = want_twin_map ? (use_sysmem ? twin_types.sysmem : twin_types.rebar)
                                               : (use_sysmem ? placed_wb_sysmem_type : rebar_type);
    if (unified_memory || !has_placed || target_type == UINT32_MAX || !size || (va & (kSub - 1)) ||
        (size & (kSub - 1)) || (want_twin_map && !get_memory_fd)) {
        set_fail("placed_unavailable_or_misaligned", VK_ERROR_FEATURE_NOT_PRESENT);
        return nullptr;
    }
    reclaim();
    if (!use_sysmem) {
        const uint64_t cap = current_bar_cap_locked();
        if (bar_used + size > cap) {
            set_fail("bar_cap_exceeded", VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return nullptr;
        }
    }
    auto* pb = new PlacedBuffer;
    bool dedicated = false;
    uint64_t alloc_size = 0;
    if (!alloc_vram_buffer_locked(size, target_type, pb->buffer, pb->memory, pb->device_address, out_fail,
                                  /*export_opaque_fd=*/want_twin_map, &dedicated, &alloc_size)) {
        delete pb;
        return nullptr;
    }
    auto cleanup_pb = [&] {
        if (pb->twin_map && pb->twin_memory) {
            vkUnmapMemory(ctx.device, pb->twin_memory);
            pb->twin_map = nullptr;
        }
        if (pb->twin_memory) {
            vkFreeMemory(ctx.device, pb->twin_memory, nullptr);
            pb->twin_memory = VK_NULL_HANDLE;
        }
        if (pb->twin_buffer) {
            vkDestroyBuffer(ctx.device, pb->twin_buffer, nullptr);
            pb->twin_buffer = VK_NULL_HANDLE;
        }
        if (pb->buffer) {
            vkDestroyBuffer(ctx.device, pb->buffer, nullptr);
            pb->buffer = VK_NULL_HANDLE;
        }
        if (pb->memory) {
            card.free(pb->memory);
            pb->memory = VK_NULL_HANDLE;
        }
        delete pb;
    };
    if (want_twin_map) {
        VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        gfi.memory = pb->memory;
        gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        int fd = -1;
        if (const VkResult r = get_memory_fd(ctx.device, &gfi, &fd); r != VK_SUCCESS || fd < 0) {
            cleanup_pb();
            set_fail("vkGetMemoryFdKHR", r);
            return nullptr;
        }
        VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        imp.fd = fd;
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        if (dedicated) {
            VkExternalMemoryBufferCreateInfo ext_bi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            ext_bi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            VkBufferCreateInfo tbi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext_bi};
            tbi.size = size;
            tbi.usage = mirror_usage_for(opt);
            card.share_between_queues(tbi);
            if (const VkResult r = vkCreateBuffer(ctx.device, &tbi, nullptr, &pb->twin_buffer); r != VK_SUCCESS) {
                ::close(fd);
                cleanup_pb();
                set_fail("vkCreateBuffer_twin", r);
                return nullptr;
            }
            ded.buffer = pb->twin_buffer;
            imp.pNext = &ded;
        }
        VkMemoryAllocateInfo tai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        tai.allocationSize = alloc_size;
        tai.memoryTypeIndex = target_type;
        if (const VkResult r = vkAllocateMemory(ctx.device, &tai, nullptr, &pb->twin_memory); r != VK_SUCCESS) {
            ::close(fd);
            cleanup_pb();
            set_fail("vkAllocateMemory_twin", r);
            return nullptr;
        }
        void* twin_mapped = nullptr;
        if (const VkResult r = vkMapMemory(ctx.device, pb->twin_memory, 0, size, 0, &twin_mapped);
            r != VK_SUCCESS || !twin_mapped) {
            cleanup_pb();
            set_fail("vkMapMemory_twin", r);
            return nullptr;
        }
        pb->twin_map = static_cast<uint8_t*>(twin_mapped);
    }
    VkMemoryMapPlacedInfoEXT pinfo{VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT};
    pinfo.pPlacedAddress = reinterpret_cast<void*>(va);
    VkMemoryMapInfo mi{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO};
    mi.pNext = &pinfo;
    mi.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
    mi.memory = pb->memory;
    mi.offset = 0;
    mi.size = VK_WHOLE_SIZE;
    void* mapped = nullptr;
    const VkResult mr = map_memory2(ctx.device, &mi, &mapped);
    if (mr != VK_SUCCESS || mapped != reinterpret_cast<void*>(va)) {
        cleanup_pb();
        set_fail(mr != VK_SUCCESS ? "vkMapMemory2" : "vkMapMemory2_wrong_addr", mr);
        return nullptr;
    }
    pb->va = va;
    pb->size = size;
    pb->mapped = true;
    pb->is_sysmem = use_sysmem;
    pb->pool = pool;
    if (use_sysmem) {
        st.placed_sysmem_bytes += size;
        ++st.placed_sysmem_count;
    } else {
        bar_used += size;
        st.tier2_placed_bytes += size;
        ++st.tier2_placed_count;
    }
    active_placed.push_back(pb);
    return pb;
}

void GpuMemory::Impl::unmap_placed_locked(PlacedBuffer* pb, bool restore_memfd, RegionState* rs) {
    if (!pb || !pb->mapped)
        return;
    for (uint32_t f : pb->placed_frames)
        if (frames[f].tier2_placed > 0)
            --frames[f].tier2_placed;
    pb->placed_frames.clear();
    if (pb->twin_map || pb == ae_placed)
        clear_frame_arena_commit_locked();
    pb->commit_prefix_size = 0;
    pb->commit_prefix_count = 0;
    pb->commit_suffix_va = 0;
    pb->commit_suffix_size = 0;
    pb->suffix_rings_carved = false;
    if (pb->twin_map && pb->twin_memory) {
        vkUnmapMemory(ctx.device, pb->twin_memory);
        pb->twin_map = nullptr;
    }
    if (pb->twin_memory) {
        vkFreeMemory(ctx.device, pb->twin_memory, nullptr);
        pb->twin_memory = VK_NULL_HANDLE;
    }
    if (pb->twin_buffer) {
        vkDestroyBuffer(ctx.device, pb->twin_buffer, nullptr);
        pb->twin_buffer = VK_NULL_HANDLE;
    }
    guard::forget_pages(pb->va, pb->size / kSub);
    if (unmap_host_placed_locked(pb))
        return;
    VkMemoryUnmapInfo ui{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO};
    ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
    ui.memory = pb->memory;
    if (unmap_memory2(ctx.device, &ui) != VK_SUCCESS)
        stop("vkUnmapMemory2(UNMAP_RESERVE) failed at 0x%llx (%s)", static_cast<unsigned long long>(pb->va), pb->pool);
    pb->mapped = false;
    std::erase(active_placed, pb);
    if (restore_memfd && rs)
        remap_memfd_range(rs, pb->va, pb->va + pb->size);
}

// [lo, hi) (64 KiB aligned, in rs) newly placed: the card's memory holds anything, so the pages get what the frame
// file held (zeros where it was never written; a hole is not read, which would fill it).
// Not prefaulted (rebar_prefault.h): the memset walks up, so on amdgpu it already takes one fault per 64 KiB and leaves
// the copies none, on the same thread a prefault would run on (commit_demand_span's caller, the title's; measured
// 9.6 ms for 64 MiB as it is, 10.4 ms read in first).
void GpuMemory::Impl::copy_frame_data_locked(RegionState* rs, uint64_t lo, uint64_t hi) {
    std::memset(reinterpret_cast<void*>(lo), 0, hi - lo);
    const int fd = host::mem::frame_file();
    for (uint64_t p = (lo - rs->base) / kPage; p < (hi - rs->base) / kPage; ++p) {
        const uint32_t f = rs->frames[p];
        if (!f)
            continue;
        const off_t off = static_cast<off_t>(static_cast<uint64_t>(f) * kPage);
        const off_t data = lseek(fd, off, SEEK_DATA);
        if (data >= 0 && data < off + static_cast<off_t>(kPage))
            std::memcpy(reinterpret_cast<void*>(rs->base + p * kPage), view + static_cast<uint64_t>(f) * kPage, kPage);
    }
}

// [lo, hi) of rs, frame-file pages until now, becomes inaccessible reserved address space (MAP_FIXED PROT_NONE).
void GpuMemory::Impl::reserve_inaccessible(RegionState* rs, uint64_t lo, uint64_t hi) {
    if (mmap(reinterpret_cast<void*>(lo), hi - lo, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
             -1, 0) != reinterpret_cast<void*>(lo))
        stop("reserving %s (0x%llx bytes at 0x%llx) PROT_NONE failed: %s", rs->cls.pool,
             static_cast<unsigned long long>(hi - lo), static_cast<unsigned long long>(lo), std::strerror(errno));
}

} // namespace host::gfx::memory
