// W-pool and direct live ReBAR placeholder placement for discrete GPUs without VK_EXT_map_memory_placed (Windows WDDM).

#include "gfx/memory/gpu_memory_internal.h"

#include <cstdio>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace host::gfx::memory {

namespace {

inline void wc_sfence() noexcept {
#if defined(__x86_64__)
    _mm_sfence();
#endif
}

} // namespace

// ---- W-pool: slot 2 on discrete GPUs without VK_EXT_map_memory_placed (Windows WDDM).
// The game calls XMemVirtualAlloc(NULL, size, 0x20003000, 0x283, 0x2404) (p6-slot2/FINDINGS.md) and requires one
// contiguous 2 MiB-aligned CPU range (canonical 48-bit). Windows WDDM may place vkMapMemory above 2^40 (e.g.
// 0x280_0000_0000 = 2.5 TiB), while the driver's own GPU VkBufferDeviceAddress sits below 2^40 (~12 GiB). Buffer views
// already translate guest VA -> device VA via AddressDirectory, and RT AS SRVs / RtTlasTable use
// GpuMemory::rtas_srv_key to map >= 2^40 W-pool guest VAs deterministically to their 40-bit 256 B-aligned device VA.
bool GpuMemory::Impl::can_place_wpool(uint64_t size, uint64_t align) const {
    if (disable_pool_placement_for_test || (demand_resource_heap && !prefer_wpool_before_demand) || has_placed ||
        unified_memory || rebar_type == UINT32_MAX || rebar_heap == UINT32_MAX || !size || !align ||
        (align & (align - 1)) != 0)
        return false;
    if (size > kMaxWholePoolAllocation || align > kMaxWholePoolAllocation - size)
        return false;
    return mem_props.memoryHeaps[rebar_heap].size >= size + align + (64ull << 20) + bar_used;
}

bool GpuMemory::can_place_wpool_bytes(uint64_t bytes, uint64_t align) const {
    if (!impl_)
        return false;
    const Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    if (m.disable_pool_placement_for_test || m.has_placed || m.unified_memory || m.rebar_type == UINT32_MAX ||
        m.rebar_heap == UINT32_MAX || !bytes || !align || (align & (align - 1)) != 0)
        return false;
    if (bytes > Impl::kMaxWholePoolAllocation || align > Impl::kMaxWholePoolAllocation - bytes)
        return false;
    return m.mem_props.memoryHeaps[m.rebar_heap].size >= bytes + align + (64ull << 20) + m.bar_used;
}

bool GpuMemory::Impl::map_whole_pool(VkDevice device, CardMemory& card, uint32_t type, VkBufferUsageFlags usage,
                                     uint64_t size, uint64_t align, PlacedBuffer& out, std::string& why,
                                     bool require_below_40bit) {
    out = {};
    if (!size || !align || (align & (align - 1)) != 0) {
        why = "invalid size or alignment";
        return false;
    }
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    card.share_between_queues(bi);
    if (const VkResult r = vkCreateBuffer(device, &bi, nullptr, &out.buffer); r != VK_SUCCESS) {
        why = "vkCreateBuffer " + std::to_string(int(r));
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, out.buffer, &req);
    auto fail = [&](std::string w) {
        vkDestroyBuffer(device, out.buffer, nullptr);
        if (out.memory)
            card.free(out.memory);
        out = {};
        why = std::move(w);
        return false;
    };
    if (!(req.memoryTypeBits & (1u << type)))
        return fail("the buffer cannot use memory type " + std::to_string(type));
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ai.allocationSize = size + align;
    ai.memoryTypeIndex = type;
    if (const VkResult r = card.allocate(MemClass::Shared, ai, &out.memory); r != VK_SUCCESS)
        return fail("vkAllocateMemory " + std::to_string(int(r)));
    void* map = nullptr;
    if (const VkResult r = vkMapMemory(device, out.memory, 0, VK_WHOLE_SIZE, 0, &map); r != VK_SUCCESS || !map)
        return fail("vkMapMemory " + std::to_string(int(r)));
    const uint64_t at = reinterpret_cast<uint64_t>(map);
    const uint64_t base = (at + align - 1) & ~(align - 1);
    const uint64_t offset = base - at;
    if (base > kMaxUserVaEnd || size > kMaxUserVaEnd - base) {
        vkUnmapMemory(device, out.memory);
        char b[96];
        std::snprintf(b, sizeof b, "mapped VA 0x%llx (+0x%llx) exceeds canonical 47-bit user VA ceiling",
                      static_cast<unsigned long long>(base), static_cast<unsigned long long>(size));
        return fail(b);
    }
    if (offset % std::max<uint64_t>(req.alignment, 1)) {
        vkUnmapMemory(device, out.memory);
        char b[96];
        std::snprintf(b, sizeof b, "mapping at 0x%llx puts buffer off alignment %llu",
                      static_cast<unsigned long long>(at), static_cast<unsigned long long>(req.alignment));
        return fail(b);
    }
    if (const VkResult r = vkBindBufferMemory(device, out.buffer, out.memory, offset); r != VK_SUCCESS) {
        vkUnmapMemory(device, out.memory);
        return fail("vkBindBufferMemory " + std::to_string(int(r)));
    }
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = out.buffer;
    out.device_address = vkGetBufferDeviceAddress(device, &da);
    if (require_below_40bit) {
        const bool va_below_40 = base <= kMaxWpoolVaEnd && size <= kMaxWpoolVaEnd - base;
        const bool dev_below_40 = out.device_address != 0 && (out.device_address & 0xffull) == 0 &&
                                  out.device_address <= kMaxWpoolVaEnd && size <= kMaxWpoolVaEnd - out.device_address;
        if (!va_below_40 && !dev_below_40) {
            vkUnmapMemory(device, out.memory);
            char b[160];
            std::snprintf(b, sizeof b,
                          "neither mapped VA 0x%llx nor device VA 0x%llx (+0x%llx) fits 40-bit 256B-aligned RTAS key",
                          static_cast<unsigned long long>(base), static_cast<unsigned long long>(out.device_address),
                          static_cast<unsigned long long>(size));
            return fail(b);
        }
    }
    out.va = base;
    out.size = size;
    out.mapped = true;
    out.whole_pool = true;
    out.host_placed = true;
    return true;
}

uint64_t GpuMemory::place_region(uint64_t size, uint64_t align, uint32_t attributes, uint32_t protect) {
    Impl& m = *impl_;
    if (attributes != 0x283 || protect != 0x2404) // the slot 2 resource heap (policy.cpp kRules[0])
        return 0;
    StateLockGuard lk(m.state_mu);
    if (m.pending_wpool || !m.can_place_wpool(size, align))
        return 0;
    if (Impl::force_wpool_refusal_for_test) {
        DIAG(gfx_wpool_refused, "bytes=%llu why=injected_test_refusal", static_cast<unsigned long long>(size));
        return 0;
    }
    m.reclaim();
    auto* pb = new PlacedBuffer;
    std::string why;
    if (!Impl::map_whole_pool(m.ctx.device, m.card, m.rebar_type, mirror_usage_for(m.opt), size, align, *pb, why)) {
        DIAG(gfx_wpool_refused, "bytes=%llu why=%s", static_cast<unsigned long long>(size), why.c_str());
        delete pb;
        return 0;
    }
    pb->pool = "slot 2 resource heap (W-pool)";
    m.pending_wpool = pb;
    return pb->va;
}

uint64_t GpuMemory::place_placeholder(uint64_t size, uint64_t align, uint32_t attributes, uint32_t protect) {
    if (attributes != 0x7u || protect != 0x1u) // Ranges A-E graphics placeholder (0x141e8649a)
        return 0;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    if (m.unified_memory || m.has_placed || m.ae_placed || m.pending_ae_placeholder)
        return 0;
    if (!size || (size & (kPage - 1)) != 0 || !align || (align & (align - 1)) != 0)
        return 0;
    if (m.rebar_type == UINT32_MAX || m.rebar_heap == UINT32_MAX)
        return 0;
    m.reclaim();
    const uint64_t cap = m.current_bar_cap_locked();
    if (size > cap || m.bar_used > cap - size) {
        DIAG(gfx_ae_placeholder_refused, "bytes=%llu why=bar_budget_exceeded", static_cast<unsigned long long>(size));
        return 0;
    }
    const uint64_t eff_align = std::max<uint64_t>(align, kPage);
    auto* pb = new PlacedBuffer;
    std::string why;
    if (!Impl::map_whole_pool(m.ctx.device, m.card, m.rebar_type, mirror_usage_for(m.opt), size, eff_align, *pb, why,
                              /*require_below_40bit=*/false)) {
        DIAG(gfx_ae_placeholder_refused, "bytes=%llu why=%s", static_cast<unsigned long long>(size), why.c_str());
        delete pb;
        return 0;
    }
    pb->whole_pool = false;
    pb->host_placed = true;
    pb->mapped = true;
    pb->pool = "ranges A-E";
    // Fresh VRAM is not guaranteed zeroed, while XMemAllocatePhysicalPages + XMemMapPhysicalPages guarantees zeroed
    // pages to the guest.
    std::memset(reinterpret_cast<void*>(pb->va), 0, size);
    wc_sfence();
    m.bar_used += size;
    m.pending_ae_placeholder = pb;
    return pb->va;
}

void GpuMemory::Impl::set_pending_wpool_for_test(GpuMemory& gm, PlacedBuffer* pb) {
    StateLockGuard lk(gm.impl_->state_mu);
    gm.impl_->pending_wpool = pb;
}

void GpuMemory::Impl::attach_wpool_locked(RegionState* rs) {
    PlacedBuffer* pb = std::exchange(pending_wpool, nullptr);
    if (!pb || pb->va != rs->base || pb->size != rs->size || !rs->cls.resource_heap)
        stop("%s at 0x%llx (+0x%llx): host::mem made a Backing::External region that place_region did not place",
             rs->cls.pool, static_cast<unsigned long long>(rs->base), static_cast<unsigned long long>(rs->size));
    diag_map(pb->va, pb->size, pb->device_address, pb->pool);
    st.tier2_placed_bytes += pb->size;
    ++st.tier2_placed_count;
    active_placed.push_back(pb);
    rs->placed.store(pb, std::memory_order_release);
    note_device_span_change();
    rs->pool_placed = true;
    StorageObject obj{};
    obj.guest_va = pb->va;
    obj.bytes = pb->size;
    obj.buffer = pb->buffer;
    obj.buffer_offset = 0;
    obj.device_address = pb->device_address;
    obj.storage_class = StorageClass::MappedCard;
    obj.kind = StorageKind::ResourceHeap;
    obj.row = Row::Shared;
    obj.rs = rs;
    if (rs == slot2_primary_rs) {
        directory.set_slot2_whole(obj);
        slot2_checking.note_span_mapped(obj.guest_va, obj.device_address, obj.bytes);
    } else
        directory.upsert_general(obj);
}

} // namespace host::gfx::memory
