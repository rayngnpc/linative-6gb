// Unified-memory / llvmpipe / RADV frame-file buffer import (host-pointer external memory or /dev/udmabuf DMA-BUF).

#include "diag/diag.h"
#include "gfx/memory/gpu_memory_internal.h"

#if defined(__linux__)
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <unordered_set>

namespace host::gfx::memory {

void GpuMemory::Impl::shutdown_unified_import() {
#if defined(__linux__)
    if (udmabuf_fd >= 0) {
        ::close(udmabuf_fd);
        udmabuf_fd = -1;
    }
#endif
    udmabuf_runs = 0;
    dmabuf_dedicated_only = false;
    unified_import_mode = UnifiedImportMode::Unknown;
}

int GpuMemory::Impl::make_unified_dmabuf_runs(const std::vector<os::SectionRun>& runs, uint64_t va,
                                              uint64_t size) const {
#if defined(__linux__)
    if (udmabuf_fd < 0 || runs.empty() || !udmabuf_runs)
        return -1;
    if (runs.size() > udmabuf_runs) {
        DIAG(gfx_udmabuf_refused, "why=list_limit va=%#llx bytes=%#llx runs=%zu limit=%u",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(size), runs.size(), udmabuf_runs);
        return -1;
    }
    std::vector<uint64_t> words((sizeof(udmabuf_create_list) + runs.size() * sizeof(udmabuf_create_item) + 7) / 8);
    auto* list = reinterpret_cast<udmabuf_create_list*>(words.data());
    list->flags = UDMABUF_FLAGS_CLOEXEC;
    list->count = static_cast<uint32_t>(runs.size());
    std::vector<udmabuf_create_item> items;
    items.reserve(runs.size());
    for (const auto& r : runs)
        items.push_back({static_cast<uint32_t>(host::mem::frame_file()), 0, r.offset, r.bytes});
    std::memcpy(list->list, items.data(), items.size() * sizeof(udmabuf_create_item));
    const int fd = ::ioctl(udmabuf_fd, UDMABUF_CREATE_LIST, list);
    if (fd < 0) {
        DIAG(gfx_udmabuf_refused, "why=ioctl_failed va=%#llx bytes=%#llx runs=%zu os_error=%d",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(size), runs.size(), errno);
    }
    return fd;
#else
    (void)runs;
    (void)va;
    (void)size;
    return -1;
#endif
}

void GpuMemory::Impl::init_unified_import_mode() {
    shutdown_unified_import();
    if (!unified_memory && has_placed)
        return;
    const VkBufferUsageFlags usage = mirror_usage_for(opt);
    auto ext_buf_importable = [&](VkExternalMemoryHandleTypeFlagBits handle_type, bool& out_dedicated) -> bool {
        VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        bi.usage = usage;
        bi.handleType = handle_type;
        VkExternalBufferProperties props{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(ctx.physical_device, &bi, &props);
        const auto feats = props.externalMemoryProperties.externalMemoryFeatures;
        out_dedicated = (feats & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
        return (feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
    };

    // 1. Prefer host-pointer import of a frame-file alias (RTX 5080, llvmpipe). Trial-import frame 0 to verify the
    //    driver accepts file-backed user pointers (RADV refuses them on amdgpu).
    bool host_ded = false;
    if (get_host_ptr_props && ext_buf_importable(VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ded) &&
        !host_ded) {
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &ext;
        bi.size = kPage;
        bi.usage = usage;
        card.share_between_queues(bi);
        VkBuffer buf = VK_NULL_HANDLE;
        if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) == VK_SUCCESS) {
            VkBufferMemoryRequirementsInfo2 req_info{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
            req_info.buffer = buf;
            VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
            VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req};
            vkGetBufferMemoryRequirements2(ctx.device, &req_info, &req2);
            const VkMemoryRequirements& req = req2.memoryRequirements;
            const uint64_t host_align = std::max<uint64_t>(kSub, min_host_ptr_alignment);
            const uint64_t alloc_size = (std::max<uint64_t>(kPage, req.size) + host_align - 1) & ~(host_align - 1);
            // Map only committed frame 0 (any padding past kPage is zeroed private memory); mapping uncommitted
            // SEC_RESERVE frames on Windows NVIDIA WDDM poisons subsequent type-3 host-pointer imports.
            std::vector<os::SectionRun> probe_runs{{0, kPage}};
            void* map = os::map_runs_anywhere(host::mem::frame_file(), probe_runs, alloc_size,
                                              std::max<uint64_t>(host_align, kSub));
            bool ok = false;
            if (map && ded_req.requiresDedicatedAllocation != VK_TRUE) {
                CardMemory::HostImport in;
                in.site = "choose_import";
                in.host = map;
                in.bytes = alloc_size;
                in.type_bits = req.memoryTypeBits;
                in.trial = true; // RADV refuses file-backed pointers: that answer picks another mode
                VkDeviceMemory mem = VK_NULL_HANDLE;
                if (card.import_host(in, &mem) == VK_SUCCESS) {
                    ok = vkBindBufferMemory(ctx.device, buf, mem, 0) == VK_SUCCESS;
                    vkDestroyBuffer(ctx.device, buf, nullptr);
                    buf = VK_NULL_HANDLE;
                    card.free(mem);
                }
            }
            if (buf)
                vkDestroyBuffer(ctx.device, buf, nullptr);
            if (map)
                os::unmap_runs(map, alloc_size);
            if (ok) {
                unified_import_mode = UnifiedImportMode::HostPointer;
                return;
            }
        }
    }

    // 2. Fallback for drivers that refuse file-backed user pointers (e.g. RADV on Radeon 610M): /dev/udmabuf dma-buf
    //    import via VK_EXT_external_memory_dma_buf.
#if defined(__linux__)
    bool dmabuf_ded = false;
    if (has_dmabuf_ext && get_mem_fd_props &&
        ext_buf_importable(VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf_ded)) {
        if (FILE* f = std::fopen("/sys/module/udmabuf/parameters/list_limit", "r")) {
            if (std::fscanf(f, "%u", &udmabuf_runs) != 1)
                udmabuf_runs = 0;
            std::fclose(f);
        }
        udmabuf_fd = ::open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (udmabuf_fd >= 0 && udmabuf_runs > 0) {
            dmabuf_dedicated_only = dmabuf_ded;
            VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.pNext = &ext;
            bi.size = kPage;
            bi.usage = usage;
            card.share_between_queues(bi);
            VkBuffer buf = VK_NULL_HANDLE;
            if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) == VK_SUCCESS) {
                VkBufferMemoryRequirementsInfo2 req_info{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
                req_info.buffer = buf;
                VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
                VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req};
                vkGetBufferMemoryRequirements2(ctx.device, &req_info, &req2);
                const VkMemoryRequirements& req = req2.memoryRequirements;
                const uint64_t alloc_size = std::max<uint64_t>(kPage, req.size);
                bool ok = false;
                if (alloc_size <= kPage) {
                    const std::vector<os::SectionRun> probe_runs{{0, kPage}};
                    const int fd = make_unified_dmabuf_runs(probe_runs, 0, kPage);
                    VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
                    if (fd >= 0 && get_mem_fd_props(ctx.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd,
                                                    &fp) == VK_SUCCESS) {
                        uint32_t mt =
                            find_type(fp.memoryTypeBits & req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                        if (mt == UINT32_MAX)
                            mt = find_type(fp.memoryTypeBits & req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                        if (mt != UINT32_MAX) {
                            VkImportMemoryFdInfoKHR imp_fd{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
                            imp_fd.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                            imp_fd.fd = fd;
                            const void* next = &imp_fd;
                            VkMemoryDedicatedAllocateInfo ded_ai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
                            if (ded_req.requiresDedicatedAllocation == VK_TRUE || dmabuf_dedicated_only) {
                                ded_ai.pNext = next;
                                ded_ai.buffer = buf;
                                next = &ded_ai;
                            }
                            VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
                            af.pNext = next;
                            af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                            ai.pNext = &af;
                            ai.allocationSize = alloc_size;
                            ai.memoryTypeIndex = mt;
                            VkDeviceMemory mem = VK_NULL_HANDLE;
                            if (card.allocate(MemClass::SysMem, ai, &mem) == VK_SUCCESS) {
                                ok = vkBindBufferMemory(ctx.device, buf, mem, 0) == VK_SUCCESS;
                                vkDestroyBuffer(ctx.device, buf, nullptr);
                                buf = VK_NULL_HANDLE;
                                card.free(mem);
                            } else {
                                ::close(fd);
                            }
                        } else {
                            ::close(fd);
                        }
                    } else if (fd >= 0) {
                        ::close(fd);
                    }
                }
                if (buf)
                    vkDestroyBuffer(ctx.device, buf, nullptr);
                if (ok) {
                    unified_import_mode = UnifiedImportMode::DmaBuf;
                    return;
                }
            }
        }
        shutdown_unified_import();
    }
#endif
}

// Unified-memory / llvmpipe / RADV frame-file buffer binding (host-pointer or /dev/udmabuf dma-buf).
// Pins covered xmem frames via retain_backing so frames cannot be punched/reused while GPU holds the PlacedBuffer;
// unpins strictly inside the deferred Vulkan destruction callback after GPU completion.
PlacedBuffer* GpuMemory::Impl::bind_unified_host_span_locked(uint64_t va, uint64_t size, StorageKind kind,
                                                             bool in_frame_arena, RegionState* rs,
                                                             StateLock* unlock_for_retain) {
    if ((!unified_memory && has_placed) || unified_import_mode == UnifiedImportMode::Unknown || !size)
        return nullptr;

    auto collect_runs = [&](std::vector<os::SectionRun>& out_runs, std::vector<uint64_t>& out_fids) -> bool {
        out_runs.clear();
        out_fids.clear();
        std::unordered_set<uint32_t> seen_frames;
        const uint64_t end = va + size;
        for (uint64_t a = va; a < end;) {
            const RegionState* cur = lookup(a);
            const uint32_t f = cur && !cur->dead && !cur->frames.empty() ? cur->frames[(a - cur->base) / kPage] : 0;
            if (!f)
                return false;
            if (seen_frames.insert(f).second)
                out_fids.push_back(host::mem::frame_id(f));
            const uint64_t bytes = std::min((a | (kPage - 1)) + 1, end) - a;
            const uint64_t file_off = static_cast<uint64_t>(f) * kPage + a % kPage;
            if (!out_runs.empty() && out_runs.back().offset + out_runs.back().bytes == file_off)
                out_runs.back().bytes += bytes;
            else
                out_runs.push_back({file_off, bytes});
            a += bytes;
        }
        return !out_runs.empty();
    };

    std::vector<os::SectionRun> file_runs;
    std::vector<uint64_t> frame_ids;
    if (!collect_runs(file_runs, frame_ids))
        return nullptr;

    // Pin covered xmem frames before importing so they cannot be punched/reused until deferred VkDestroyBuffer/free.
    if (!frame_ids.empty()) {
        if (unlock_for_retain) {
            unlock_for_retain->unlock_for(state_mu);
            const bool ok = host::mem::retain_backing(frame_ids.data(), frame_ids.size());
            unlock_for_retain->lock_for(state_mu);
            if (!ok)
                return nullptr;
            // Re-validate after unlocking state_mu that the guest VA range still maps the exact same frames.
            std::vector<os::SectionRun> check_runs;
            std::vector<uint64_t> check_fids;
            const bool same = (!rs || !rs->dead) && collect_runs(check_runs, check_fids) && check_fids == frame_ids &&
                              check_runs.size() == file_runs.size() &&
                              std::equal(check_runs.begin(), check_runs.end(), file_runs.begin(),
                                         [](const os::SectionRun& a, const os::SectionRun& b) {
                                             return a.offset == b.offset && a.bytes == b.bytes;
                                         });
            if (!same) {
                unlock_for_retain->unlock_for(state_mu);
                host::mem::unpin_frames(frame_ids.data(), frame_ids.size());
                unlock_for_retain->lock_for(state_mu);
                return nullptr;
            }
        } else {
            if (!host::mem::retain_backing_in_observer(frame_ids.data(), frame_ids.size()))
                return nullptr;
        }
    }

    auto unpin_on_error = [&]() HOST_REQUIRES(state_mu) {
        if (frame_ids.empty())
            return;
        if (unlock_for_retain) {
            unlock_for_retain->unlock_for(state_mu);
            host::mem::unpin_frames(frame_ids.data(), frame_ids.size());
            unlock_for_retain->lock_for(state_mu);
        } else {
            enqueue_pending_unpins(frame_ids);
        }
        frame_ids.clear();
    };

    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    uint64_t map_bytes = 0;

    if (unified_import_mode == UnifiedImportMode::HostPointer) {
        constexpr uint64_t G = os::kVmGranularity;
        const uint64_t head = file_runs.front().offset % G;
        file_runs.front().offset -= head;
        file_runs.front().bytes += head;
        auto& last = file_runs.back();
        last.bytes = ((last.offset + last.bytes + G - 1) & ~(G - 1)) - last.offset;

        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &ext;
        bi.size = size;
        bi.usage = mirror_usage_for(opt);
        card.share_between_queues(bi);
        if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) != VK_SUCCESS) {
            unpin_on_error();
            return nullptr;
        }
        VkBufferMemoryRequirementsInfo2 req_info{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
        req_info.buffer = buf;
        VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req};
        vkGetBufferMemoryRequirements2(ctx.device, &req_info, &req2);
        const VkMemoryRequirements& req = req2.memoryRequirements;
        if (ded_req.requiresDedicatedAllocation == VK_TRUE) {
            vkDestroyBuffer(ctx.device, buf, nullptr);
            unpin_on_error();
            return nullptr;
        }
        const uint64_t host_align = std::max<uint64_t>(kSub, min_host_ptr_alignment);
        const uint64_t alloc_size = (std::max<uint64_t>(size, req.size) + host_align - 1) & ~(host_align - 1);
        uint64_t mapped = 0;
        for (const auto& r : file_runs)
            mapped += r.bytes;
        map_bytes = std::max(head + alloc_size, mapped);
        map =
            os::map_runs_anywhere(host::mem::frame_file(), file_runs, map_bytes, std::max<uint64_t>(host_align, kSub));
        if (!map) {
            vkDestroyBuffer(ctx.device, buf, nullptr);
            unpin_on_error();
            return nullptr;
        }
        CardMemory::HostImport in;
        in.site = "unified_span";
        in.host = static_cast<uint8_t*>(map) + head;
        in.bytes = alloc_size;
        in.type_bits = req.memoryTypeBits;
        if (card.import_host(in, &mem) != VK_SUCCESS || vkBindBufferMemory(ctx.device, buf, mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer(ctx.device, buf, nullptr);
            if (mem)
                card.free(mem);
            os::unmap_runs(map, map_bytes);
            unpin_on_error();
            return nullptr;
        }
    } else {
#if defined(__linux__)
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &ext;
        bi.size = size;
        bi.usage = mirror_usage_for(opt);
        card.share_between_queues(bi);
        if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) != VK_SUCCESS) {
            unpin_on_error();
            return nullptr;
        }
        VkBufferMemoryRequirementsInfo2 req_info{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
        req_info.buffer = buf;
        VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req};
        vkGetBufferMemoryRequirements2(ctx.device, &req_info, &req2);
        const VkMemoryRequirements& req = req2.memoryRequirements;
        const uint64_t alloc_size = std::max<uint64_t>(size, req.size);
        if (alloc_size > size) {
            vkDestroyBuffer(ctx.device, buf, nullptr);
            unpin_on_error();
            return nullptr;
        }
        const int fd = make_unified_dmabuf_runs(file_runs, va, size);
        VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        if (fd < 0 ||
            get_mem_fd_props(ctx.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fp) != VK_SUCCESS) {
            if (fd >= 0)
                ::close(fd);
            vkDestroyBuffer(ctx.device, buf, nullptr);
            unpin_on_error();
            return nullptr;
        }
        uint32_t mt = find_type(fp.memoryTypeBits & req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mt == UINT32_MAX)
            mt = find_type(fp.memoryTypeBits & req.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) {
            ::close(fd);
            vkDestroyBuffer(ctx.device, buf, nullptr);
            unpin_on_error();
            return nullptr;
        }
        VkImportMemoryFdInfoKHR imp_fd{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        imp_fd.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        imp_fd.fd = fd; // Vulkan takes ownership once vkAllocateMemory succeeds
        const void* next = &imp_fd;
        VkMemoryDedicatedAllocateInfo ded_ai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        if (ded_req.requiresDedicatedAllocation == VK_TRUE || dmabuf_dedicated_only) {
            ded_ai.pNext = next;
            ded_ai.buffer = buf;
            next = &ded_ai;
        }
        VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        af.pNext = next;
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &af;
        ai.allocationSize = alloc_size;
        ai.memoryTypeIndex = mt;
        if (card.allocate(MemClass::SysMem, ai, &mem) != VK_SUCCESS) {
            ::close(fd);
            vkDestroyBuffer(ctx.device, buf, nullptr);
            unpin_on_error();
            return nullptr;
        }
        if (vkBindBufferMemory(ctx.device, buf, mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer(ctx.device, buf, nullptr);
            card.free(mem);
            unpin_on_error();
            return nullptr;
        }
        st.dmabuf_runs_max = std::max<uint64_t>(st.dmabuf_runs_max, file_runs.size());
#else
        unpin_on_error();
        return nullptr;
#endif
    }

    VkBufferDeviceAddressInfo bda_i{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda_i.buffer = buf;
    const uint64_t bda = vkGetBufferDeviceAddress(ctx.device, &bda_i);
    auto* pb = new PlacedBuffer;
    pb->buffer = buf;
    pb->memory = mem;
    pb->device_address = bda;
    pb->va = va;
    pb->size = size;
    pb->whole_pool = true;
    pb->is_sysmem = true;
    pb->is_unified_import = true;
    pb->unified_alias_map = map;
    pb->unified_alias_bytes = map_bytes;
    pb->unified_held_frames = std::move(frame_ids);
    pb->pool = rs ? rs->cls.pool : "unified";
    st.placed_sysmem_bytes += size;
    ++st.placed_sysmem_count;
    diag_map(va, size, bda, pb->pool);
    StorageObject obj{};
    obj.guest_va = va;
    obj.bytes = size;
    obj.buffer = buf;
    obj.buffer_offset = 0;
    obj.device_address = bda;
    obj.storage_class = StorageClass::HostHeap;
    obj.kind = kind;
    obj.row = Row::Shared;
    obj.rs = rs;
    if (in_frame_arena)
        directory.upsert_frame_entry(obj);
    else if (rs && rs == slot2_primary_rs) {
        directory.set_slot2_whole(obj);
        slot2_checking.note_span_mapped(obj.guest_va, obj.device_address, obj.bytes);
    } else
        directory.upsert_general(obj);
    return pb;
}

PlacedBuffer* GpuMemory::Impl::bind_unified_host_buffer_locked(RegionState* rs, StateLock* unlock_for_retain) {
    if (!rs)
        return nullptr;
    if (PlacedBuffer* existing = rs->placed.load(std::memory_order_acquire))
        return existing;
    const StorageKind k = rs->ae_role
                              ? StorageKind::FrameArena
                              : (rs->cls.resource_heap ? StorageKind::ResourceHeap : StorageKind::UncachedBlock);
    PlacedBuffer* pb = bind_unified_host_span_locked(rs->base, rs->size, k, rs->ae_role != 0, rs, unlock_for_retain);
    if (!pb)
        stop("binding unified host buffer for %s (0x%llx +0x%llx) failed", rs->cls.pool,
             static_cast<unsigned long long>(rs->base), static_cast<unsigned long long>(rs->size));
    rs->placed.store(pb, std::memory_order_release);
    note_device_span_change();
    return pb;
}

} // namespace host::gfx::memory
