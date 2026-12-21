#include "gfx/descriptor_heap.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>

#include "diag/diag.h"
#include "gfx/gfx_auditor.h"
#include "gfx/memory/range_c_shadow.h"

namespace host::gfx {

namespace {
[[noreturn]] void stop_heap(const char* what, uint64_t a, uint64_t b) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "descriptor heap: %s (%llu, %llu)", what, static_cast<unsigned long long>(a),
                  static_cast<unsigned long long>(b));
    stop_loudly(buf, 0);
}
VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    return a ? (v + a - 1) / a * a : v;
}
const char* buffer_pool_name(NativeBufferViewKind kind) noexcept {
    if (kind == DescriptorHeapStore::kUniformBufferViewKind)
        return "ubo";
    switch (kind) {
    case NativeBufferViewKind::StorageBufferReadOnly:
    case NativeBufferViewKind::StorageBufferReadWrite:
        return "ssbo";
    case NativeBufferViewKind::UniformTexelBuffer:
        return "utexel";
    case NativeBufferViewKind::StorageTexelBuffer:
        return "stexel";
    default:
        return "unknown";
    }
}
template <typename PendingEntry>
uint32_t emergency_drain_pending(std::deque<PendingEntry>& pending, std::vector<uint32_t>& free_slots,
                                 uint64_t completed_serial, size_t need) {
    if (!need || pending.empty())
        return 0;
    uint32_t reclaimed = 0;
    // Fast path: with constant quarantine, pending is sorted ascending by both recycle_serial and after_serial.
    while (reclaimed < need && !pending.empty() && pending.front().after_serial <= completed_serial) {
        free_slots.push_back(pending.front().index);
        pending.pop_front();
        ++reclaimed;
    }
    if (reclaimed >= need || pending.empty())
        return reclaimed;
    // General fallback (e.g., if quarantine_serials_ changed dynamically): scan and compact in place while
    // preserving sorted recycle_serial order and NEVER reclaiming entries with after_serial > completed_serial.
    auto write_it = pending.begin();
    for (auto it = pending.begin(); it != pending.end(); ++it) {
        if (reclaimed < need && it->after_serial <= completed_serial) {
            free_slots.push_back(it->index);
            ++reclaimed;
        } else {
            if (write_it != it)
                *write_it = *it;
            ++write_it;
        }
    }
    pending.erase(write_it, pending.end());
    return reclaimed;
}
DecodedSamplerState make_unwritten_sampler_state() noexcept {
    // Index 0 (and unallocated slots) is never a real sampler: a literal is distinguished from a heap load by it, and
    // any sampler descriptor the host never wrote (word 3 index bits zero) lands on index 0. Outside --checking,
    // clamping to opaque magenta makes an unwritten sampler visually obvious instead of silently wrapping. Under
    // --checking, shaders additionally trap index-0 heap samples into the fault ring (unwritten_sampler_faults +
    // SafePage::configure_for_checking_mode(true)).
    DecodedSamplerState unwritten{};
    unwritten.clamp_x = unwritten.clamp_y = unwritten.clamp_z = kSqClampBorder;
    unwritten.border_color_type = kSqBorderRegister;
    unwritten.has_custom_border_color = true;
    constexpr float kMagenta[4] = {1.0f, 0.0f, 1.0f, 1.0f};
    std::memcpy(unwritten.custom_border_color, kMagenta, sizeof kMagenta);
    return unwritten;
}
} // namespace

bool DescriptorHeapStore::make_heap(HeapBuffer& h, VkDeviceSize descriptors_bytes, VkDeviceSize alignment,
                                    VkDeviceSize reserved, std::string& why) {
    h.reserved_offset = align_up(descriptors_bytes, std::max<VkDeviceSize>(alignment, 256));
    h.reserved_size = reserved;
    h.size = h.reserved_offset + reserved;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = h.size;
    bi.usage = VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    card_->share_between_queues(bi);
    if (vkCreateBuffer(device_, &bi, nullptr, &h.buffer) != VK_SUCCESS) {
        why = "vkCreateBuffer for a descriptor heap failed";
        return false;
    }
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(device_, h.buffer, &r);
    // Written by the CPU at view creation, read by the GPU: device-local and host-visible (resizable BAR) first.
    uint32_t type = UINT32_MAX;
    for (VkMemoryPropertyFlags want :
         {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
          VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}) {
        for (uint32_t i = 0; i < mem_->memoryTypeCount && type == UINT32_MAX; ++i)
            if ((r.memoryTypeBits & (1u << i)) && (mem_->memoryTypes[i].propertyFlags & want) == want)
                type = i;
        if (type != UINT32_MAX)
            break;
    }
    if (type == UINT32_MAX) {
        why = "no host-visible memory type for a descriptor heap";
        return false;
    }
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
    ai.allocationSize = r.size;
    ai.memoryTypeIndex = type;
    void* map = nullptr;
    if (card_->allocate(memory::MemClass::Internal, ai, &h.memory) != VK_SUCCESS ||
        vkBindBufferMemory(device_, h.buffer, h.memory, 0) != VK_SUCCESS ||
        vkMapMemory(device_, h.memory, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS) {
        why = "descriptor heap memory could not be allocated, bound or mapped";
        return false;
    }
    h.map = static_cast<uint8_t*>(map);
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = h.buffer;
    h.address = vkGetBufferDeviceAddress(device_, &da);
    return true;
}

bool DescriptorHeapStore::init(VkPhysicalDevice phys, VkDevice device, memory::CardMemory& card, std::string& why) {
    card_ = &card;
    const VkPhysicalDeviceMemoryProperties& mem = card.properties();
    device_ = device;
    mem_ = &mem;
    write_resources_ = reinterpret_cast<PFN_vkWriteResourceDescriptorsEXT>(
        vkGetDeviceProcAddr(device, "vkWriteResourceDescriptorsEXT"));
    write_samplers_ =
        reinterpret_cast<PFN_vkWriteSamplerDescriptorsEXT>(vkGetDeviceProcAddr(device, "vkWriteSamplerDescriptorsEXT"));
    bind_resources_ =
        reinterpret_cast<PFN_vkCmdBindResourceHeapEXT>(vkGetDeviceProcAddr(device, "vkCmdBindResourceHeapEXT"));
    bind_samplers_ =
        reinterpret_cast<PFN_vkCmdBindSamplerHeapEXT>(vkGetDeviceProcAddr(device, "vkCmdBindSamplerHeapEXT"));
    register_border_ = reinterpret_cast<PFN_vkRegisterCustomBorderColorEXT>(
        vkGetDeviceProcAddr(device, "vkRegisterCustomBorderColorEXT"));
    if (!write_resources_ || !write_samplers_ || !bind_resources_ || !bind_samplers_ || !register_border_) {
        why = "VK_EXT_descriptor_heap entry points missing";
        return false;
    }
    VkPhysicalDeviceDescriptorHeapPropertiesEXT hp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &hp};
    vkGetPhysicalDeviceProperties2(phys, &p2);
    image_stride_ = uint32_t(align_up(hp.imageDescriptorSize, hp.imageDescriptorAlignment));
    buffer_stride_ = uint32_t(align_up(hp.bufferDescriptorSize, hp.bufferDescriptorAlignment));
    sampler_stride_ = uint32_t(align_up(hp.samplerDescriptorSize, hp.samplerDescriptorAlignment));
    max_push_data_size_ = uint32_t(std::min<VkDeviceSize>(hp.maxPushDataSize, UINT32_MAX));
    if (!image_stride_ || !buffer_stride_ || !sampler_stride_ ||
        hp.maxResourceHeapSize <= hp.minResourceHeapReservedRange) {
        why = "descriptor heap properties unusable";
        return false;
    }
    // Samplers: as many as fit the sampler heap beside its reserved range (on this card 128 KiB: 4,088), at most the
    // 4,096 the console field indexes.
    const VkDeviceSize sroom = hp.maxSamplerHeapSize - align_up(hp.minSamplerHeapReservedRange, 256) - 256;
    sampler_capacity_ = uint32_t(std::min<VkDeviceSize>(sroom / sampler_stride_, kMaxSamplerIndex));
    // Resource heap partitions: images at offset 0, followed by bounded partitions for native storage buffers
    // (set 2 binding 7, direct-root bindings 27..50 and the native binding ABI's set 3/0), uniform texel buffers (set 2
    // binding 8), storage texel buffers (set 2 binding 9), and bounded direct-CBV uniform buffers (set 2 bindings
    // 11..26). Budget at most 1/4 of the usable resource heap for buffer partitions (6 MiB of 32 MiB on RTX 5080: 4 MiB
    // / 262,144 SSBO slots, half of them transient chunks and 131,072 persistent, + 1 MiB utexel + 1 MiB shared
    // stexel/ubo, leaving ~850k image slots vs ~35k live Diner peak and ~357k streamed textures in the shipped
    // package). The persistent SSBO half serves both v1's LRU-recycled direct views and native-v1's pinned slot views
    // (VkDeviceContext::kNativePinSsboReserve keeps the pins from starving the former). On heaps with spare room (RADV,
    // llvmpipe), place the 65,536-slot UBO partition directly after stexel_; on tight 32 MiB heaps (RTX 5080), keep
    // 4,096 LRU-recycled stexel slots (128 KiB) and give the remaining 896 KiB (57,344 slots) to the UBO partition.
    const VkDeviceSize room = hp.maxResourceHeapSize - align_up(hp.minResourceHeapReservedRange, 256) - 256;
    const VkDeviceSize part_align =
        std::max<VkDeviceSize>({hp.imageDescriptorAlignment, hp.bufferDescriptorAlignment, 64});
    const VkDeviceSize buf_budget = room / 4;
    const uint32_t kTargetSsboSlots = 262144;
    const uint32_t kTargetTexelSlots = 32768;
    // Universal 32,768-slot UBO partition (>3x measured 10k world peak): keeps valid UBO indices within 0..0x7fff so
    // dynamic SlotKind==NATIVE_KIND_CBV guards can mask speculated ULDC indices with & 0x7fffu losslessly on every GPU.
    const uint32_t kTargetUboSlots = 32768;
    const uint32_t ssbo_cap = uint32_t(std::min<VkDeviceSize>(kTargetSsboSlots, (buf_budget / 2) / buffer_stride_));
    const uint32_t utexel_cap = uint32_t(std::min<VkDeviceSize>(kTargetTexelSlots, (buf_budget / 4) / image_stride_));
    const uint32_t orig_stexel_cap =
        uint32_t(std::min<VkDeviceSize>(kTargetTexelSlots, (buf_budget / 4) / image_stride_));
    const VkDeviceSize ssbo_bytes = align_up(VkDeviceSize(ssbo_cap) * buffer_stride_, part_align);
    const VkDeviceSize utexel_bytes = align_up(VkDeviceSize(utexel_cap) * image_stride_, part_align);
    const VkDeviceSize orig_stexel_bytes = align_up(VkDeviceSize(orig_stexel_cap) * image_stride_, part_align);
    const VkDeviceSize buf_total = ssbo_bytes + utexel_bytes + orig_stexel_bytes;
    const VkDeviceSize img_room = room > buf_total ? (room - buf_total) : 0;
    image_capacity_ = uint32_t(std::min<VkDeviceSize>(img_room / image_stride_, kMaxImageIndex));
    const VkDeviceSize image_bytes = align_up(VkDeviceSize(image_capacity_) * image_stride_, part_align);
    const VkDeviceSize stexel_offset = image_bytes + ssbo_bytes + utexel_bytes;
    const VkDeviceSize tail_room = room > stexel_offset ? (room - stexel_offset) : 0;
    const VkDeviceSize ubo_target_bytes = align_up(VkDeviceSize(kTargetUboSlots) * buffer_stride_, part_align);
    uint32_t stexel_cap = orig_stexel_cap;
    VkDeviceSize stexel_bytes = orig_stexel_bytes;
    if (tail_room < orig_stexel_bytes + ubo_target_bytes) {
        // On tight 32 MiB heaps (RTX 5080), split the 1 MiB tail evenly: 16,384 stexel slots (512 KiB) + 32,768 UBO
        // slots (512 KiB, >3x measured 10k world peak), avoiding stexel exhaustion without taking image slots.
        stexel_cap = orig_stexel_cap >= 16384u ? 16384u : (orig_stexel_cap / 2u);
        stexel_bytes = align_up(VkDeviceSize(stexel_cap) * image_stride_, part_align);
    }
    const VkDeviceSize ubo_room = tail_room > stexel_bytes ? (tail_room - stexel_bytes) : 0;
    const VkDeviceSize ubo_room_aligned = (ubo_room / part_align) * part_align;
    const uint32_t ubo_cap = uint32_t(std::min<VkDeviceSize>(kTargetUboSlots, ubo_room_aligned / buffer_stride_));
    const VkDeviceSize ubo_bytes = align_up(VkDeviceSize(ubo_cap) * buffer_stride_, part_align);
    const VkDeviceSize total_res_bytes = stexel_offset + stexel_bytes + ubo_bytes;
    if (total_res_bytes > UINT32_MAX) {
        why = "resource heap descriptor offsets exceed uint32_t heapOffset limit";
        return false;
    }
    if (!make_heap(res_, total_res_bytes, hp.resourceHeapAlignment, hp.minResourceHeapReservedRange, why) ||
        !make_heap(smp_, VkDeviceSize(sampler_capacity_) * sampler_stride_, hp.samplerHeapAlignment,
                   hp.minSamplerHeapReservedRange, why))
        return false;
    auto init_pool = [](BufferPool& p, uint32_t offset, uint32_t stride, uint32_t cap, VkDeviceSize bytes) {
        p.heap_offset = offset;
        p.stride = stride;
        p.capacity = cap;
        p.persistent_capacity = cap;
        p.effective_limit = 0;
        p.next = 1;
        p.released = 0;
        p.peak_live = 0;
        p.published = 0;
        p.recycles = 0;
        p.heap_bytes = bytes;
        p.next_proactive_evict_at = 0;
        p.urgent_attempts = 0;
        p.next_urgent_evict_at = 0;
        p.last_urgent_evict_serial = UINT64_MAX;
        p.free_slots.clear();
        p.pending.clear();
        p.null_bytes.clear();
    };
    {
        std::lock_guard<std::mutex> glk(gpu_null_mutex_);
        pending_gpu_buffer_nulls_.clear();
        pending_null_count_.store(0, std::memory_order_relaxed);
    }
    init_pool(ssbo_, uint32_t(image_bytes), buffer_stride_, ssbo_cap, ssbo_bytes);
    ssbo_pinned_count_.store(0, std::memory_order_relaxed);
    init_pool(utexel_, uint32_t(image_bytes + ssbo_bytes), image_stride_, utexel_cap, utexel_bytes);
    init_pool(stexel_, uint32_t(stexel_offset), image_stride_, stexel_cap, stexel_bytes);
    init_pool(ubo_, uint32_t(stexel_offset + stexel_bytes), buffer_stride_, ubo_cap, ubo_bytes);
    owners_.reset(new std::atomic<void*>[image_capacity_]());
    replaced_.reset(new std::atomic<uint8_t>[image_capacity_]());
    recycled_.reset(new std::atomic<uint8_t>[image_capacity_]());
    storage_twin_.reset(new std::atomic<uint8_t>[image_capacity_]());
    storage_twin_count_.store(0, std::memory_order_relaxed);
    slot_gen_.reset(new std::atomic<uint64_t>[image_capacity_]());
    for (uint32_t i = 0; i < image_capacity_; ++i)
        slot_gen_[i].store(1, std::memory_order_relaxed);
    rebind_inflight_.reset(new std::atomic<uint32_t>[image_capacity_]());
    publish_inflight_.reset(new std::atomic<uint32_t>[image_capacity_]());
    alloc_gen_.reset(new std::atomic<uint64_t>[image_capacity_]());
    last_rebind_seq_.assign(image_capacity_, 0);
    deferred_release_.assign(image_capacity_, 0);
    deferred_release_skip_poison_.assign(image_capacity_, 0);
    deferred_release_serial_.assign(image_capacity_, 0);
    write_image(0, nullptr, false); // index 0: the null view (nullDescriptor)
    {
        const DecodedSamplerState unwritten = make_unwritten_sampler_state();
        VkSamplerHeapData data;
        decoded_sampler_to_vk_heap(unwritten, data);
        attach_border(data);
        write_sampler(0, &data.info);
    }
    // Fill every remaining slot in every partition with its exact typed null descriptor so unallocated or stale
    // indices never decode uninitialized VRAM.
    {
        null_image_bytes_.resize(image_stride_);
        std::memcpy(null_image_bytes_.data(), res_.map, image_stride_);
        for (uint32_t i = 1; i < image_capacity_; ++i)
            std::memcpy(res_.map + size_t(i) * image_stride_, null_image_bytes_.data(), image_stride_);
        if (ssbo_.capacity > 0) {
            write_storage_buffer(0, nullptr);
            ssbo_.null_bytes.resize(ssbo_.stride);
            std::memcpy(ssbo_.null_bytes.data(), res_.map + ssbo_.heap_offset, ssbo_.stride);
            for (uint32_t i = 1; i < ssbo_.capacity; ++i)
                std::memcpy(res_.map + ssbo_.heap_offset + size_t(i) * ssbo_.stride, ssbo_.null_bytes.data(),
                            ssbo_.stride);
        }
        // Reserve the persistent TLAS-slot SSBO (set 3 binding 5) right after the null SSBO: it is never handed out.
        tlas_ssbo_index_ = ssbo_.persistent_capacity > 2u ? ssbo_.next++ : 0u;
        if (utexel_.capacity > 0) {
            write_texel_buffer(utexel_, 0, nullptr, false);
            utexel_.null_bytes.resize(utexel_.stride);
            std::memcpy(utexel_.null_bytes.data(), res_.map + utexel_.heap_offset, utexel_.stride);
            for (uint32_t i = 1; i < utexel_.capacity; ++i)
                std::memcpy(res_.map + utexel_.heap_offset + size_t(i) * utexel_.stride, utexel_.null_bytes.data(),
                            utexel_.stride);
        }
        if (stexel_.capacity > 0) {
            write_texel_buffer(stexel_, 0, nullptr, true);
            stexel_.null_bytes.resize(stexel_.stride);
            std::memcpy(stexel_.null_bytes.data(), res_.map + stexel_.heap_offset, stexel_.stride);
            for (uint32_t i = 1; i < stexel_.capacity; ++i)
                std::memcpy(res_.map + stexel_.heap_offset + size_t(i) * stexel_.stride, stexel_.null_bytes.data(),
                            stexel_.stride);
        }
        if (ubo_.capacity > 0) {
            write_uniform_buffer(0, nullptr);
            ubo_.null_bytes.resize(ubo_.stride);
            std::memcpy(ubo_.null_bytes.data(), res_.map + ubo_.heap_offset, ubo_.stride);
            for (uint32_t i = 1; i < ubo_.capacity; ++i)
                std::memcpy(res_.map + ubo_.heap_offset + size_t(i) * ubo_.stride, ubo_.null_bytes.data(), ubo_.stride);
        }
        std::vector<uint8_t> null_smp(sampler_stride_);
        std::memcpy(null_smp.data(), smp_.map, sampler_stride_);
        for (uint32_t i = 1; i < sampler_capacity_; ++i)
            std::memcpy(smp_.map + size_t(i) * sampler_stride_, null_smp.data(), sampler_stride_);
    }
    return true;
}

void DescriptorHeapStore::shutdown() {
    for (HeapBuffer* h : {&res_, &smp_}) {
        if (h->buffer)
            vkDestroyBuffer(device_, h->buffer, nullptr);
        if (h->memory)
            card_->free(h->memory);
        *h = HeapBuffer{};
    }
    set_buffer_pressure_callback(nullptr);
    for (BufferPool* p : {&ssbo_, &utexel_, &stexel_, &ubo_}) {
        std::lock_guard<std::mutex> lock(p->mutex);
        p->free_slots.clear();
        p->pending.clear();
        p->null_bytes.clear();
        p->capacity = 0;
        p->persistent_capacity = 0;
        p->next = 1;
        p->released = 0;
        p->heap_offset = 0;
        p->heap_bytes = 0;
        p->next_proactive_evict_at = 0;
        p->urgent_attempts = 0;
        p->next_urgent_evict_at = 0;
        p->last_urgent_evict_serial = UINT64_MAX;
    }
    {
        std::lock_guard<std::mutex> glk(gpu_null_mutex_);
        pending_gpu_buffer_nulls_.clear();
        pending_null_count_.store(0, std::memory_order_relaxed);
    }
    ssbo_pinned_count_.store(0, std::memory_order_relaxed);
    tlas_ssbo_index_ = 0;
    rebind_inflight_.reset();
    publish_inflight_.reset();
    alloc_gen_.reset();
    last_rebind_seq_.clear();
    deferred_release_.clear();
    deferred_release_skip_poison_.clear();
    deferred_release_serial_.clear();
    null_image_bytes_.clear();
    image_capacity_limit_ = 0;
    quarantine_emergency_drains_.store(0, std::memory_order_relaxed);
    quarantine_emergency_reclaimed_.store(0, std::memory_order_relaxed);
    slot_gen_.reset();
    storage_twin_count_.store(0, std::memory_order_release);
    guest_heap_ranges_.clear();
    gpu_written_ranges_.clear();
    volatile_slots_.clear();
    for (WitnessShard& shard : witness_shards_) {
        std::lock_guard<std::mutex> lk(shard.mutex);
        shard.map.clear();
    }
    recording_witness_count_.store(0, std::memory_order_release);
}

void DescriptorHeapStore::set_tlas_slots_buffer(uint64_t device_address, uint64_t size) {
    if (!tlas_ssbo_index_)
        return;
    if (!device_address || !size) {
        write_storage_buffer(tlas_ssbo_index_, nullptr);
        return;
    }
    const VkDeviceAddressRangeEXT range{device_address, size};
    write_storage_buffer(tlas_ssbo_index_, &range);
}

void DescriptorHeapStore::write_storage_buffer(uint32_t index, const VkDeviceAddressRangeEXT* range) const {
    VkResourceDescriptorInfoEXT ri{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    ri.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ri.data.pAddressRange = range;
    uint8_t* dst = res_.map + ssbo_.heap_offset + size_t(index) * ssbo_.stride;
    if (ssbo_.stride <= 256u) {
        alignas(16) uint8_t tmp[256];
        VkHostAddressRangeEXT out{tmp, ssbo_.stride};
        if (write_resources_(device_, 1, &ri, &out) != VK_SUCCESS)
            stop_heap("vkWriteResourceDescriptorsEXT failed for storage buffer", index, ssbo_.stride);
        std::memcpy(dst, tmp, ssbo_.stride);
        return;
    }
    VkHostAddressRangeEXT out{dst, ssbo_.stride};
    if (write_resources_(device_, 1, &ri, &out) != VK_SUCCESS)
        stop_heap("vkWriteResourceDescriptorsEXT failed for storage buffer", index, ssbo_.stride);
}

void DescriptorHeapStore::write_uniform_buffer(uint32_t index, const VkDeviceAddressRangeEXT* range) {
    VkResourceDescriptorInfoEXT ri{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    ri.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    ri.data.pAddressRange = range;
    uint8_t* dst = res_.map + ubo_.heap_offset + size_t(index) * ubo_.stride;
    if (ubo_.stride <= 256u) {
        alignas(16) uint8_t tmp[256];
        VkHostAddressRangeEXT out{tmp, ubo_.stride};
        if (write_resources_(device_, 1, &ri, &out) != VK_SUCCESS)
            stop_heap("vkWriteResourceDescriptorsEXT failed for uniform buffer", index, ubo_.stride);
        std::memcpy(dst, tmp, ubo_.stride);
        return;
    }
    VkHostAddressRangeEXT out{dst, ubo_.stride};
    if (write_resources_(device_, 1, &ri, &out) != VK_SUCCESS)
        stop_heap("vkWriteResourceDescriptorsEXT failed for uniform buffer", index, ubo_.stride);
}

void DescriptorHeapStore::write_texel_buffer(const BufferPool& pool, uint32_t index,
                                             const VkTexelBufferDescriptorInfoEXT* info, bool storage) {
    VkResourceDescriptorInfoEXT ri{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    ri.type = storage ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    ri.data.pTexelBuffer = info;
    uint8_t* dst = res_.map + pool.heap_offset + size_t(index) * pool.stride;
    if (pool.stride <= 256u) {
        alignas(16) uint8_t tmp[256];
        VkHostAddressRangeEXT out{tmp, pool.stride};
        if (write_resources_(device_, 1, &ri, &out) != VK_SUCCESS)
            stop_heap("vkWriteResourceDescriptorsEXT failed for texel buffer", index, pool.stride);
        std::memcpy(dst, tmp, pool.stride);
        return;
    }
    VkHostAddressRangeEXT out{dst, pool.stride};
    if (write_resources_(device_, 1, &ri, &out) != VK_SUCCESS)
        stop_heap("vkWriteResourceDescriptorsEXT failed for texel buffer", index, pool.stride);
}

DescriptorHeapStore::BufferPool* DescriptorHeapStore::pool_for(NativeBufferViewKind kind) noexcept {
    if (kind == kUniformBufferViewKind)
        return &ubo_;
    switch (kind) {
    case NativeBufferViewKind::StorageBufferReadOnly:
    case NativeBufferViewKind::StorageBufferReadWrite:
        return &ssbo_;
    case NativeBufferViewKind::UniformTexelBuffer:
        return &utexel_;
    case NativeBufferViewKind::StorageTexelBuffer:
        return &stexel_;
    default:
        return nullptr;
    }
}

const DescriptorHeapStore::BufferPool* DescriptorHeapStore::pool_for(NativeBufferViewKind kind) const noexcept {
    if (kind == kUniformBufferViewKind)
        return &ubo_;
    switch (kind) {
    case NativeBufferViewKind::StorageBufferReadOnly:
    case NativeBufferViewKind::StorageBufferReadWrite:
        return &ssbo_;
    case NativeBufferViewKind::UniformTexelBuffer:
        return &utexel_;
    case NativeBufferViewKind::StorageTexelBuffer:
        return &stexel_;
    default:
        return nullptr;
    }
}

uint32_t DescriptorHeapStore::alloc_buffer_slot(BufferPool& pool, NativeBufferViewKind kind, uint64_t completed_serial,
                                                bool* recycled) {
    auto drain_pending = [&](BufferPool& p) { reclaim_pending_locked(p, completed_serial); };
    std::unique_lock<std::mutex> lock(pool.mutex);
    const uint32_t max_cap = pool.persistent_capacity ? pool.persistent_capacity : pool.capacity;
    const uint32_t cap = pool.effective_limit ? std::min(max_cap, pool.effective_limit) : max_cap;
    if (cap <= 1)
        return 0;
    drain_pending(pool);

    const uint32_t usable = cap - 1u;
    const uint32_t cur_live = pool.next > 1u + pool.released ? pool.next - 1u - pool.released : 0u;
    const uint32_t pinned = (&pool == &ssbo_) ? ssbo_pinned_count_.load(std::memory_order_relaxed) : 0u;
    const uint32_t unpinned_cap = usable > pinned ? (usable - pinned) : 0u;
    const uint32_t unpinned_live = cur_live > pinned ? (cur_live - pinned) : 0u;
    const bool exhausted = pool.free_slots.empty() && pool.next >= cap;
    const uint32_t high_water = unpinned_cap ? std::max<uint32_t>(1u, (unpinned_cap * 3u) / 4u) : 0u;
    // Keep a 12.5% ready-free cushion of unpinned capacity once unpinned live views cross high_water so
    // GPU-retirement lag + checking-mode quarantine batches in `pool.pending` do not drain `free_slots` to zero.
    const uint32_t low_free = unpinned_cap ? std::max<uint32_t>(1u, unpinned_cap / 8u) : 0u;
    bool call_evict = false;
    bool urgent = false;
    uint32_t target_evict = 0;
    if (exhausted) {
        ++pool.urgent_attempts;
        // Never repeat Pass-3 65k-slot scans on the exact same `completed_serial` after urgent eviction yielded
        // `free_slots.empty()`: back off until `completed_serial` actually advances or `release_buffer_slots` /
        // `reclaim_pending_locked` resets `last_urgent_evict_serial`.
        if (completed_serial != pool.last_urgent_evict_serial) {
            call_evict = true;
            urgent = true;
            // Cap urgent eviction batches so buffer_view_mutex_ hold time stays strictly bounded (< ~90 us).
            target_evict = std::clamp<uint32_t>(unpinned_cap / 8u, 8u, 256u);
        }
    } else if (unpinned_cap > 0u && unpinned_live >= high_water && pool.free_slots.size() < low_free &&
               pool.published >= pool.next_proactive_evict_at) {
        call_evict = true;
        urgent = false;
        // Bounded proactive batch (<= 128 views) keeps clock-hand eviction lock holds < ~50 us
        // instead of stalling submit/subrender threads for milliseconds.
        target_evict = std::clamp<uint32_t>(unpinned_cap / 16u, 8u, 128u);
    }
    if (call_evict) {
        BufferPressureCallback cb;
        {
            std::lock_guard<std::mutex> cb_lk(buffer_pressure_cb_mutex_);
            cb = buffer_pressure_cb_;
        }
        if (cb) {
            lock.unlock();
            const uint32_t evicted = cb(kind, completed_serial, target_evict);
            lock.lock();
            drain_pending(pool);
            if (urgent) {
                // If eviction freed slots immediately, allow subsequent allocations on the same serial to evict again;
                // if `free_slots` remained empty, pin `last_urgent_evict_serial` until `completed_serial` advances.
                pool.last_urgent_evict_serial = pool.free_slots.empty() ? completed_serial : UINT64_MAX;
            } else {
                if (evicted == 0)
                    pool.next_proactive_evict_at = pool.published + std::max<uint32_t>(32u, unpinned_cap / 32u);
                else
                    pool.next_proactive_evict_at = pool.published + std::max<uint32_t>(16u, evicted / 2u);
            }
        }
    }

    uint32_t emergency_reclaimed = 0;
    uint32_t emergency_live = 0;
    uint64_t emergency_q = 0;
    if (pool.free_slots.empty() && pool.next >= cap && !pool.pending.empty()) {
        // Reclaim a bounded batch of already GPU-retired (`after_serial <= completed_serial`) quarantined slots in
        // one shot instead of 1-by-1 single-slot thrashing across concurrent subrender allocations.
        const size_t drain_batch = std::clamp<size_t>(usable / 64u, 1u, 256u);
        const size_t first_new = pool.free_slots.size();
        emergency_reclaimed = emergency_drain_pending(pool.pending, pool.free_slots, completed_serial, drain_batch);
        for (size_t i = first_new; i < pool.free_slots.size(); ++i)
            write_null_buffer_slot(pool, pool.free_slots[i]);
        if (emergency_reclaimed > 0) {
            emergency_live = pool.next > 1u + pool.released ? pool.next - 1u - pool.released : 0u;
            emergency_q = quarantine_serials_.load(std::memory_order_relaxed);
            quarantine_emergency_drains_.fetch_add(1, std::memory_order_relaxed);
            quarantine_emergency_reclaimed_.fetch_add(emergency_reclaimed, std::memory_order_relaxed);
        }
    }

    uint32_t index = 0;
    bool was_recycled = false;
    if (!pool.free_slots.empty()) {
        index = pool.free_slots.back();
        pool.free_slots.pop_back();
        --pool.released;
        ++pool.recycles;
        was_recycled = true;
    } else if (pool.next < cap) {
        index = pool.next++;
    } else {
        return 0; // exhausted: caller cleanly falls back to generic BDA
    }
    ++pool.published;
    const uint32_t live = pool.next - 1 - pool.released;
    if (live > pool.peak_live)
        pool.peak_live = live;
    if (recycled)
        *recycled = was_recycled;
    lock.unlock();
    if (emergency_reclaimed > 0) {
        DIAG(gpu_bindless_quarantine_drain, "pool=%s reclaimed=%u live=%u capacity=%u quarantine=%llu completed=%llu",
             buffer_pool_name(kind), emergency_reclaimed, emergency_live, cap,
             static_cast<unsigned long long>(emergency_q), static_cast<unsigned long long>(completed_serial));
    }
    return index;
}

void DescriptorHeapStore::release_buffer_slots(BufferPool& pool, const uint32_t* indices, size_t count,
                                               uint64_t after_serial, uint64_t completed_serial) {
    if (!indices || !count)
        return;
    std::lock_guard<std::mutex> lock(pool.mutex);
    const uint64_t q = quarantine_serials_.load(std::memory_order_relaxed);
    const uint64_t recycle_serial = (UINT64_MAX - after_serial < q) ? UINT64_MAX : after_serial + q;
    const bool append = pool.pending.empty() || pool.pending.back().recycle_serial <= recycle_serial;
    auto at = pool.pending.end();
    if (!append) {
        while (at != pool.pending.begin() && std::prev(at)->recycle_serial > recycle_serial)
            --at;
    }
    for (size_t i = 0; i < count; ++i) {
        const uint32_t index = indices[i];
        if (!index)
            continue;
        if (index >= pool.next)
            stop_heap("release of a buffer descriptor index never handed out", index, pool.next);
        // The descriptor stays intact while work up to `after_serial` may still read it: it becomes the null
        // descriptor now if the GPU has completed that serial, else when reclaimed (reclaim_pending_locked).
        if (after_serial <= completed_serial)
            write_null_buffer_slot(pool, index);
        if (append)
            pool.pending.push_back(PendingSlot{after_serial, recycle_serial, index});
        else
            at = std::next(pool.pending.emplace(at, PendingSlot{after_serial, recycle_serial, index}));
        ++pool.released;
    }
    pool.last_urgent_evict_serial = UINT64_MAX;
}

void DescriptorHeapStore::write_null_buffer_slot(const BufferPool& pool, uint32_t index) noexcept {
    if (index && !pool.null_bytes.empty() && res_.map)
        std::memcpy(res_.map + pool.heap_offset + size_t(index) * pool.stride, pool.null_bytes.data(), pool.stride);
}

void DescriptorHeapStore::reclaim_pending_locked(BufferPool& pool, uint64_t completed_serial) noexcept {
    // Recycle-serial order: the front is the next slot whose quarantine ends. Each reclaimed slot is GPU-retired
    // (recycle_serial >= after_serial), so its descriptor can become the typed null descriptor now.
    bool reclaimed_any = false;
    while (!pool.pending.empty() && pool.pending.front().recycle_serial <= completed_serial) {
        const uint32_t index = pool.pending.front().index;
        pool.pending.pop_front();
        write_null_buffer_slot(pool, index);
        pool.free_slots.push_back(index);
        reclaimed_any = true;
    }
    if (reclaimed_any)
        pool.last_urgent_evict_serial = UINT64_MAX;
}

void DescriptorHeapStore::reclaim_buffer_slots(uint64_t completed_serial) {
    for (BufferPool* p : {&ssbo_, &utexel_, &stexel_, &ubo_}) {
        std::lock_guard<std::mutex> lock(p->mutex);
        reclaim_pending_locked(*p, completed_serial);
    }
}

uint32_t DescriptorHeapStore::add_storage_buffer(uint64_t device_address, uint64_t size, uint64_t completed_serial,
                                                 bool* recycled) {
    if (!device_address || !size)
        return 0;
    const uint32_t index =
        alloc_buffer_slot(ssbo_, NativeBufferViewKind::StorageBufferReadOnly, completed_serial, recycled);
    if (!index)
        return 0;
    VkDeviceAddressRangeEXT range{device_address, size};
    write_storage_buffer(index, &range);
    return index;
}

uint32_t DescriptorHeapStore::add_uniform_buffer(uint64_t device_address, uint64_t size, uint64_t completed_serial,
                                                 bool* recycled) {
    if (!device_address || !size)
        return 0;
    const uint32_t index = alloc_buffer_slot(ubo_, kUniformBufferViewKind, completed_serial, recycled);
    if (!index)
        return 0;
    VkDeviceAddressRangeEXT range{device_address, size};
    write_uniform_buffer(index, &range);
    return index;
}

uint32_t DescriptorHeapStore::add_texel_buffer(uint64_t device_address, uint64_t size, VkFormat format, bool storage,
                                               uint64_t completed_serial, bool* recycled) {
    if (!device_address || !size || format == VK_FORMAT_UNDEFINED)
        return 0;
    BufferPool& pool = storage ? stexel_ : utexel_;
    const NativeBufferViewKind kind =
        storage ? NativeBufferViewKind::StorageTexelBuffer : NativeBufferViewKind::UniformTexelBuffer;
    const uint32_t index = alloc_buffer_slot(pool, kind, completed_serial, recycled);
    if (!index)
        return 0;
    VkTexelBufferDescriptorInfoEXT info{VK_STRUCTURE_TYPE_TEXEL_BUFFER_DESCRIPTOR_INFO_EXT};
    info.format = format;
    info.addressRange = {device_address, size};
    write_texel_buffer(pool, index, &info, storage);
    return index;
}

void DescriptorHeapStore::release_buffer_descriptor(NativeBufferViewKind kind, uint32_t index, uint64_t after_serial,
                                                    uint64_t completed_serial) {
    if (!index)
        return;
    if (BufferPool* pool = pool_for(kind))
        release_buffer_slots(*pool, &index, 1u, after_serial, completed_serial);
}

void DescriptorHeapStore::release_buffer_descriptors(NativeBufferViewKind kind, const uint32_t* indices, size_t count,
                                                     uint64_t after_serial, uint64_t completed_serial) {
    if (!indices || !count)
        return;
    if (BufferPool* pool = pool_for(kind))
        release_buffer_slots(*pool, indices, count, after_serial, completed_serial);
}

bool DescriptorHeapStore::queue_gpu_buffer_null(NativeBufferViewKind kind, uint32_t index, void* owner) {
    if (!index || !res_.buffer)
        return false;
    BufferPool* pool = pool_for(kind);
    if (!pool)
        return false;
    uint32_t src_off = 0, dst_off = 0, sz = 0;
    {
        std::lock_guard<std::mutex> lock(pool->mutex);
        if (pool->capacity == 0u || index >= pool->next)
            return false;
        src_off = pool->heap_offset;
        dst_off = uint32_t(pool->heap_offset + uint64_t(index) * pool->stride);
        sz = pool->stride;
    }
    std::lock_guard<std::mutex> glk(gpu_null_mutex_);
    pending_gpu_buffer_nulls_.push_back(PendingGpuBufferNull{src_off, dst_off, sz, owner});
    pending_null_count_.fetch_add(1u, std::memory_order_release);
    return true;
}

void DescriptorHeapStore::take_pending_gpu_buffer_nulls(std::vector<PendingGpuBufferNull>& out) {
    if (pending_null_count_.load(std::memory_order_acquire) == 0u)
        return;
    std::lock_guard<std::mutex> glk(gpu_null_mutex_);
    if (pending_gpu_buffer_nulls_.empty()) {
        pending_null_count_.store(0u, std::memory_order_release);
        return;
    }
    if (out.empty()) {
        out.swap(pending_gpu_buffer_nulls_);
    } else {
        out.insert(out.end(), pending_gpu_buffer_nulls_.begin(), pending_gpu_buffer_nulls_.end());
        pending_gpu_buffer_nulls_.clear();
    }
    pending_null_count_.store(0u, std::memory_order_release);
}

void DescriptorHeapStore::record_gpu_buffer_nulls(VkCommandBuffer cmd, const std::vector<VkBufferCopy>& copies,
                                                  bool conservative_barriers) const noexcept {
    if (copies.empty() || !res_.buffer || !cmd)
        return;
    VkMemoryBarrier2 pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    if (conservative_barriers) {
        pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
        pre.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
    } else {
        // Order descriptor-heap null copies after prior shader reads (WAR), prior transfer writes, and host writes.
        pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
        pre.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
    }
    pre.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    pre.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    // Every partition's slot 0 (`srcOffset = pool.heap_offset`) holds its immutable typed null descriptor, and
    // `dstOffset >= pool.heap_offset + stride` never overlaps slot 0.
    vkCmdCopyBuffer(cmd, res_.buffer, res_.buffer, uint32_t(copies.size()), copies.data());

    VkMemoryBarrier2 post{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    post.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    post.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    if (conservative_barriers) {
        post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
        post.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |
                             VK_ACCESS_2_HOST_WRITE_BIT;
    } else {
        post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_HOST_BIT;
        post.dstAccessMask = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT | VK_ACCESS_2_SHADER_READ_BIT |
                             VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
    }
    dep.pMemoryBarriers = &post;
    vkCmdPipelineBarrier2(cmd, &dep);
}

bool DescriptorHeapStore::has_reclaimable_buffer_slot(NativeBufferViewKind kind,
                                                      uint64_t completed_serial) const noexcept {
    const BufferPool* pool = pool_for(kind);
    if (!pool)
        return false;
    std::lock_guard<std::mutex> lock(pool->mutex);
    return !pool->free_slots.empty() ||
           (!pool->pending.empty() && pool->pending.front().recycle_serial <= completed_serial);
}

void DescriptorHeapStore::set_buffer_pressure_callback(BufferPressureCallback cb) {
    std::lock_guard<std::mutex> lock(buffer_pressure_cb_mutex_);
    buffer_pressure_cb_ = std::move(cb);
}

DescriptorHeapStore::BufferPartitionStats
DescriptorHeapStore::buffer_partition_stats(NativeBufferViewKind kind) const noexcept {
    BufferPartitionStats s{};
    const BufferPool* pool = pool_for(kind);
    if (!pool)
        return s;
    std::lock_guard<std::mutex> lock(pool->mutex);
    s.live = pool->next > 1 + pool->released ? pool->next - 1 - pool->released : 0;
    s.peak = pool->peak_live;
    s.capacity = pool->capacity;
    s.published = pool->published;
    s.recycles = pool->recycles;
    s.heap_bytes = pool->heap_bytes;
    return s;
}

void DescriptorHeapStore::set_buffer_capacity_limit_for_test(NativeBufferViewKind kind, uint32_t limit) noexcept {
    if (BufferPool* pool = pool_for(kind)) {
        std::lock_guard<std::mutex> lock(pool->mutex);
        pool->effective_limit = limit;
        pool->next_proactive_evict_at = 0;
        pool->next_urgent_evict_at = 0;
        pool->last_urgent_evict_serial = UINT64_MAX;
    }
}

const uint8_t* DescriptorHeapStore::buffer_slot(NativeBufferViewKind kind, uint32_t index) const noexcept {
    const BufferPool* pool = pool_for(kind);
    if (!pool || !res_.map || index >= pool->capacity)
        return nullptr;
    return res_.map + pool->heap_offset + size_t(index) * pool->stride;
}

void DescriptorHeapStore::encode_image_descriptor(const VkImageViewCreateInfo* view, bool storage, uint8_t* dst) const {
    VkImageDescriptorInfoEXT id{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    id.pView = view;
    id.layout = VK_IMAGE_LAYOUT_GENERAL; // every game image lives in GENERAL
    VkResourceDescriptorInfoEXT ri{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    ri.type = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    ri.data.pImage = view ? &id : nullptr;
    VkHostAddressRangeEXT out{dst, image_stride_};
    if (write_resources_(device_, 1, &ri, &out) != VK_SUCCESS)
        stop_heap("vkWriteResourceDescriptorsEXT failed while encoding descriptor", storage, image_stride_);
}

void DescriptorHeapStore::write_image(uint32_t index, const VkImageViewCreateInfo* view, bool storage) {
    uint8_t* dst = res_.map + size_t(index) * image_stride_;
    if (image_stride_ <= 256u) {
        // Stage into cached stack RAM and fuse into a single sequential memcpy for ReBAR write-combining.
        alignas(16) uint8_t tmp[256];
        encode_image_descriptor(view, storage, tmp);
        std::memcpy(dst, tmp, image_stride_);
    } else {
        encode_image_descriptor(view, storage, dst);
    }
    if (index && index < image_capacity_ && slot_gen_) {
        slot_gen_[index].fetch_add(1, std::memory_order_release);
    }
}

bool DescriptorHeapStore::begin_rebind_if_matching(uint32_t index, uint64_t expected_alloc_gen, uint64_t update_seq,
                                                   void* new_owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index == 0 || index >= next_image_ || !alloc_gen_)
        return false;
    if (deferred_release_[index] || alloc_gen_[index].load(std::memory_order_acquire) != expected_alloc_gen)
        return false;
    if (update_seq <= last_rebind_seq_[index])
        return false;
    last_rebind_seq_[index] = update_seq;
    replaced_[index].store(0, std::memory_order_relaxed);
    owners_[index].store(new_owner, std::memory_order_release);
    rebind_inflight_[index].fetch_add(1, std::memory_order_relaxed);
    if (slot_gen_)
        slot_gen_[index].fetch_add(1, std::memory_order_release);
    return true;
}

bool DescriptorHeapStore::write_fresh_image_bytes_if_matching(uint32_t index, uint64_t expected_alloc_gen,
                                                              uint64_t update_seq, void* new_owner,
                                                              const uint8_t* bytes, size_t byte_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index == 0 || index >= next_image_ || !alloc_gen_ || !res_.map || !bytes || byte_count != image_stride_)
        return false;
    if (recycled_[index].load(std::memory_order_acquire) != 0)
        return false;
    if (deferred_release_[index] || alloc_gen_[index].load(std::memory_order_acquire) != expected_alloc_gen)
        return false;
    if (update_seq <= last_rebind_seq_[index])
        return false;
    std::memcpy(res_.map + size_t(index) * image_stride_, bytes, image_stride_);
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence();
#endif
    std::atomic_thread_fence(std::memory_order_release);
    last_rebind_seq_[index] = update_seq;
    replaced_[index].store(0, std::memory_order_relaxed);
    owners_[index].store(new_owner, std::memory_order_release);
    if (slot_gen_)
        slot_gen_[index].fetch_add(1, std::memory_order_release);
    return true;
}

void DescriptorHeapStore::poison_image_slot(uint32_t index) {
    if (!null_image_bytes_.empty() && res_.map && index < image_capacity_) {
        std::memcpy(res_.map + size_t(index) * image_stride_, null_image_bytes_.data(), image_stride_);
        if (index && slot_gen_) {
            slot_gen_[index].fetch_add(1, std::memory_order_release);
        }
        return;
    }
    write_image(index, nullptr, false);
}

void DescriptorHeapStore::set_image_capacity_limit_for_test(uint32_t limit) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    image_capacity_limit_ = limit;
}

uint32_t DescriptorHeapStore::image_high_water_for_test() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return next_image_;
}

void DescriptorHeapStore::begin_rebind(uint32_t index, void* new_owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index == 0 || index >= next_image_)
        stop_heap("rebind of an image index never handed out", index, next_image_);
    if (deferred_release_[index])
        stop_heap("rebind of an image index already pending release", index, rebind_inflight_[index].load());
    replaced_[index].store(0, std::memory_order_relaxed);
    owners_[index].store(new_owner, std::memory_order_release);
    rebind_inflight_[index].fetch_add(1, std::memory_order_relaxed);
    if (slot_gen_)
        slot_gen_[index].fetch_add(1, std::memory_order_release);
}

void DescriptorHeapStore::enqueue_deferred_release(uint32_t index, uint64_t retire_serial, uint64_t recycle_serial,
                                                   bool skip_poison) {
    // Poison the freed slot with the null descriptor outside mutex_ unless the GPU fixup CB already wrote null
    // (`skip_poison`); `index` is still not in pending_ or free_, so no concurrent allocation can reuse it yet.
    if (!skip_poison)
        poison_image_slot(index);
    std::lock_guard<std::mutex> lock(mutex_);
    auto at = pending_.end();
    while (at != pending_.begin() && std::prev(at)->recycle_serial > recycle_serial)
        --at;
    pending_.emplace(at, PendingSlot{retire_serial, recycle_serial, index});
    ++released_;
    total_releases_.fetch_add(1, std::memory_order_relaxed);
}

void DescriptorHeapStore::end_rebind(uint32_t index, uint64_t after_serial) {
    bool do_deferred_release = false;
    bool skip_poison = false;
    uint64_t retire_serial = 0;
    uint64_t recycle_serial = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (index == 0 || index >= next_image_)
            stop_heap("end_rebind of an image index never handed out", index, next_image_);
        if (rebind_inflight_[index].load(std::memory_order_relaxed) == 0)
            stop_heap("end_rebind without matching begin_rebind", index, 0);
        if (slot_gen_)
            slot_gen_[index].fetch_add(1, std::memory_order_release);
        const uint32_t prev = rebind_inflight_[index].fetch_sub(1, std::memory_order_release);
        if (prev == 1 && publish_inflight_[index].load(std::memory_order_relaxed) == 0 && deferred_release_[index]) {
            deferred_release_[index] = 0;
            skip_poison = deferred_release_skip_poison_[index] != 0;
            deferred_release_skip_poison_[index] = 0;
            retire_serial = std::max(deferred_release_serial_[index], after_serial);
            const uint64_t q = quarantine_serials_.load(std::memory_order_relaxed);
            recycle_serial = (UINT64_MAX - retire_serial < q) ? UINT64_MAX : retire_serial + q;
            deferred_release_serial_[index] = 0;
            do_deferred_release = true;
        }
    }
    if (do_deferred_release)
        enqueue_deferred_release(index, retire_serial, recycle_serial, skip_poison);
}

uint32_t DescriptorHeapStore::rebind_inflight(uint32_t index) const noexcept {
    return rebind_inflight_ && index && index < image_capacity_
               ? rebind_inflight_[index].load(std::memory_order_acquire)
               : 0;
}

void DescriptorHeapStore::begin_publish(uint32_t index) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index == 0 || index >= next_image_)
        stop_heap("publish of an image index never handed out", index, next_image_);
    if (deferred_release_[index])
        stop_heap("publish of an image index already pending release", index, publish_inflight_[index].load());
    publish_inflight_[index].fetch_add(1, std::memory_order_relaxed);
}

void DescriptorHeapStore::end_publish(uint32_t index, uint64_t after_serial) {
    bool do_deferred_release = false;
    bool skip_poison = false;
    uint64_t retire_serial = 0;
    uint64_t recycle_serial = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (index == 0 || index >= next_image_)
            stop_heap("end_publish of an image index never handed out", index, next_image_);
        if (publish_inflight_[index].load(std::memory_order_relaxed) == 0)
            stop_heap("end_publish without matching begin_publish", index, 0);
        const uint32_t prev = publish_inflight_[index].fetch_sub(1, std::memory_order_release);
        if (prev == 1 && rebind_inflight_[index].load(std::memory_order_relaxed) == 0 && deferred_release_[index]) {
            deferred_release_[index] = 0;
            skip_poison = deferred_release_skip_poison_[index] != 0;
            deferred_release_skip_poison_[index] = 0;
            retire_serial = std::max(deferred_release_serial_[index], after_serial);
            const uint64_t q = quarantine_serials_.load(std::memory_order_relaxed);
            recycle_serial = (UINT64_MAX - retire_serial < q) ? UINT64_MAX : retire_serial + q;
            deferred_release_serial_[index] = 0;
            do_deferred_release = true;
        }
    }
    if (do_deferred_release)
        enqueue_deferred_release(index, retire_serial, recycle_serial, skip_poison);
}

uint32_t DescriptorHeapStore::publish_inflight(uint32_t index) const noexcept {
    return publish_inflight_ && index && index < image_capacity_
               ? publish_inflight_[index].load(std::memory_order_acquire)
               : 0;
}

void DescriptorHeapStore::write_sampler(uint32_t index, const VkSamplerCreateInfo* info) {
    VkSamplerCreateInfo zero{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    zero.maxLod = 0;
    uint8_t* dst = smp_.map + size_t(index) * sampler_stride_;
    if (sampler_stride_ <= 256u) {
        alignas(16) uint8_t tmp[256];
        VkHostAddressRangeEXT out{tmp, sampler_stride_};
        if (write_samplers_(device_, 1, info ? info : &zero, &out) != VK_SUCCESS)
            stop_heap("vkWriteSamplerDescriptorsEXT failed at index", index, 0);
        std::memcpy(dst, tmp, sampler_stride_);
        return;
    }
    VkHostAddressRangeEXT out{dst, sampler_stride_};
    if (write_samplers_(device_, 1, info ? info : &zero, &out) != VK_SUCCESS)
        stop_heap("vkWriteSamplerDescriptorsEXT failed at index", index, 0);
}

void DescriptorHeapStore::add_storage_images_batch(const VkImageViewCreateInfo* views, size_t count,
                                                   uint64_t completed_serial, uint32_t* out_indices, void* owner) {
    if (!count || !views || !out_indices)
        return;
    uint32_t emergency_reclaimed = 0;
    uint32_t emergency_live = 0;
    uint32_t effective_cap = 0;
    uint64_t emergency_q = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        effective_cap = image_capacity_limit_ ? std::min(image_capacity_, image_capacity_limit_) : image_capacity_;
        while (!pending_.empty() && pending_.front().recycle_serial <= completed_serial) {
            free_.push_back(pending_.front().index);
            pending_.pop_front();
        }
        const size_t avail = free_.size() + (next_image_ < effective_cap ? size_t(effective_cap - next_image_) : 0u);
        if (avail < count && !pending_.empty()) {
            emergency_reclaimed = emergency_drain_pending(pending_, free_, completed_serial, count - avail);
            if (emergency_reclaimed > 0) {
                emergency_live = next_image_ > 1u + released_ ? next_image_ - 1u - released_ : 0u;
                emergency_q = quarantine_serials_.load(std::memory_order_relaxed);
                quarantine_emergency_drains_.fetch_add(1, std::memory_order_relaxed);
                quarantine_emergency_reclaimed_.fetch_add(emergency_reclaimed, std::memory_order_relaxed);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            uint32_t index = 0;
            bool from_free = false;
            if (!free_.empty()) {
                index = free_.back();
                free_.pop_back();
                --released_;
                from_free = true;
            } else if (next_image_ < effective_cap) {
                index = next_image_++;
            } else {
                stop_heap("the resource heap is full (live views, capacity)", next_image_ - 1 - released_,
                          effective_cap);
            }
            recycled_[index].store(from_free ? 1 : 0, std::memory_order_release);
            out_indices[i] = index;
        }
    }
    if (emergency_reclaimed > 0) {
        DIAG(gpu_bindless_quarantine_drain,
             "pool=image reclaimed=%u live=%u capacity=%u quarantine=%llu completed=%llu", emergency_reclaimed,
             emergency_live, effective_cap, static_cast<unsigned long long>(emergency_q),
             static_cast<unsigned long long>(completed_serial));
    }
    constexpr size_t kBatch = 32;
    VkImageDescriptorInfoEXT ids[kBatch];
    VkResourceDescriptorInfoEXT ris[kBatch];
    VkHostAddressRangeEXT outs[kBatch];
    alignas(16) uint8_t stack_buf[kBatch * 256];
    const bool use_stack = image_stride_ <= 256u;
    for (size_t base = 0; base < count; base += kBatch) {
        const size_t n = std::min(kBatch, count - base);
        for (size_t k = 0; k < n; ++k) {
            ids[k] = {VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
            ids[k].pView = &views[base + k];
            ids[k].layout = VK_IMAGE_LAYOUT_GENERAL;
            ris[k] = {VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
            ris[k].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            ris[k].data.pImage = &ids[k];
            uint8_t* dst = use_stack ? (stack_buf + k * image_stride_)
                                     : (res_.map + size_t(out_indices[base + k]) * image_stride_);
            outs[k] = {dst, image_stride_};
        }
        if (write_resources_(device_, uint32_t(n), ris, outs) != VK_SUCCESS)
            stop_heap("vkWriteResourceDescriptorsEXT batch failed", n, image_stride_);
        if (use_stack) {
            for (size_t k = 0; k < n; ++k)
                std::memcpy(res_.map + size_t(out_indices[base + k]) * image_stride_, stack_buf + k * image_stride_,
                            image_stride_);
        }
        for (size_t k = 0; k < n; ++k) {
            const uint32_t index = out_indices[base + k];
            if (index && index < image_capacity_ && slot_gen_)
                slot_gen_[index].fetch_add(1, std::memory_order_release);
            replaced_[index].store(0, std::memory_order_relaxed);
            if (storage_twin_[index].exchange(0, std::memory_order_relaxed))
                storage_twin_count_.fetch_sub(1, std::memory_order_relaxed);
            owners_[index].store(owner, std::memory_order_release);
        }
    }
}

uint32_t DescriptorHeapStore::reserve_contiguous_image_slots(uint32_t count) {
    if (!count)
        return 0;
    std::lock_guard<std::mutex> lock(mutex_);
    if (next_image_ + count > image_capacity_)
        return 0;
    const uint32_t base = next_image_;
    next_image_ += count;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t idx = base + i;
        owners_[idx].store(nullptr, std::memory_order_relaxed);
        replaced_[idx].store(0, std::memory_order_relaxed);
        storage_twin_[idx].store(0, std::memory_order_relaxed);
    }
    return base;
}

void DescriptorHeapStore::write_storage_images_batch(uint32_t first_slot, const VkImageViewCreateInfo* views,
                                                     size_t count) const {
    if (!count || !views || !first_slot || first_slot + count > image_capacity_)
        return;
    constexpr size_t kBatch = 32;
    VkImageDescriptorInfoEXT ids[kBatch];
    VkResourceDescriptorInfoEXT ris[kBatch];
    VkHostAddressRangeEXT outs[kBatch];
    alignas(16) uint8_t stack_buf[kBatch * 256];
    const bool use_stack = image_stride_ <= 256u;
    for (size_t base = 0; base < count; base += kBatch) {
        const size_t n = std::min(kBatch, count - base);
        uint8_t* heap_base = res_.map + size_t(first_slot + base) * image_stride_;
        for (size_t k = 0; k < n; ++k) {
            ids[k] = {VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
            ids[k].pView = &views[base + k];
            ids[k].layout = VK_IMAGE_LAYOUT_GENERAL;
            ris[k] = {VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
            ris[k].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            ris[k].data.pImage = &ids[k];
            uint8_t* dst = use_stack ? (stack_buf + k * image_stride_) : (heap_base + k * image_stride_);
            outs[k] = {dst, image_stride_};
        }
        if (write_resources_(device_, uint32_t(n), ris, outs) != VK_SUCCESS)
            stop_heap("vkWriteResourceDescriptorsEXT contiguous batch failed", n, image_stride_);
        if (use_stack)
            std::memcpy(heap_base, stack_buf, n * image_stride_);
    }
}

uint32_t DescriptorHeapStore::add_image(const VkImageViewCreateInfo* view, bool storage, uint64_t completed_serial,
                                        void* owner, Publish publish, uint64_t* out_alloc_gen) {
    uint32_t index = 0;
    bool from_free = false;
    uint32_t emergency_reclaimed = 0;
    uint32_t emergency_live = 0;
    uint32_t effective_cap = 0;
    uint64_t emergency_q = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        effective_cap = image_capacity_limit_ ? std::min(image_capacity_, image_capacity_limit_) : image_capacity_;
        while (!pending_.empty() && pending_.front().recycle_serial <= completed_serial) {
            free_.push_back(pending_.front().index);
            pending_.pop_front();
        }
        if (free_.empty() && next_image_ >= effective_cap && !pending_.empty()) {
            const uint32_t img_usable = effective_cap > 1u ? effective_cap - 1u : 1u;
            const size_t drain_batch = std::clamp<size_t>(img_usable / 64u, 1u, 256u);
            emergency_reclaimed = emergency_drain_pending(pending_, free_, completed_serial, drain_batch);
            if (emergency_reclaimed > 0) {
                emergency_live = next_image_ > 1u + released_ ? next_image_ - 1u - released_ : 0u;
                emergency_q = quarantine_serials_.load(std::memory_order_relaxed);
                quarantine_emergency_drains_.fetch_add(1, std::memory_order_relaxed);
                quarantine_emergency_reclaimed_.fetch_add(emergency_reclaimed, std::memory_order_relaxed);
            }
        }
        if (!free_.empty()) {
            index = free_.back();
            free_.pop_back();
            --released_;
            from_free = true;
        } else if (next_image_ < effective_cap) {
            index = next_image_++;
        } else {
            stop_heap("the resource heap is full (live views, capacity)", next_image_ - 1 - released_, effective_cap);
        }
        recycled_[index].store(from_free ? 1 : 0, std::memory_order_release);
        const uint64_t gen = alloc_gen_[index].fetch_add(1, std::memory_order_acq_rel) + 1u;
        last_rebind_seq_[index] = 0;
        if (out_alloc_gen)
            *out_alloc_gen = gen;
    }
    if (emergency_reclaimed > 0) {
        DIAG(gpu_bindless_quarantine_drain,
             "pool=image reclaimed=%u live=%u capacity=%u quarantine=%llu completed=%llu", emergency_reclaimed,
             emergency_live, effective_cap, static_cast<unsigned long long>(emergency_q),
             static_cast<unsigned long long>(completed_serial));
    }
    // A recycled index already holds the null descriptor (release_image / end_rebind poisoned it before queueing it).
    if (publish == Publish::Now || !from_free)
        write_image(index, view, storage);
    if (__builtin_expect(!view && !storage && GfxAuditor::audit_textures_enabled(), 0))
        GfxAuditor::instance().on_null_tsharp_bind(0, index, false, "add_image_null_tsharp");
    replaced_[index].store(0, std::memory_order_relaxed);
    if (storage_twin_[index].exchange(0, std::memory_order_relaxed))
        storage_twin_count_.fetch_sub(1, std::memory_order_relaxed);
    owners_[index].store(owner, std::memory_order_release);
    return index;
}

void DescriptorHeapStore::release_image(uint32_t index, uint64_t after_serial, bool already_gpu_null) {
    {
        std::lock_guard<std::mutex> lock(mutex_); // validation, owner and queue under the lock that hands indices out
        if (index == 0 || index >= next_image_)
            stop_heap("release of an image index never handed out", index, next_image_);
        if (deferred_release_[index])
            stop_heap("double release of an image index with in-flight rebind", index, rebind_inflight_[index].load());
        owners_[index].store(nullptr, std::memory_order_release);
        if (alloc_gen_)
            alloc_gen_[index].fetch_add(1, std::memory_order_acq_rel);
        if (slot_gen_)
            slot_gen_[index].fetch_add(1, std::memory_order_release);
        if (rebind_inflight_[index].load(std::memory_order_relaxed) > 0 ||
            publish_inflight_[index].load(std::memory_order_relaxed) > 0) {
            // A GPU descriptor write targeting `index` is still pending or in flight: defer BOTH the CPU null write
            // to res_.map[index] and slot recycling until the last in-flight rebind/publish retires.
            deferred_release_[index] = 1;
            deferred_release_skip_poison_[index] = already_gpu_null ? 1 : 0;
            deferred_release_serial_[index] = after_serial;
            return;
        }
    }
    // Overwrite the freed slot with the null descriptor outside mutex_ unless the caller guarantees it is already null
    // (never written non-null or GPU-cleared), so no host memcpy races with concurrent GPU reads of the null slot.
    if (!already_gpu_null)
        poison_image_slot(index);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const uint64_t q = quarantine_serials_.load(std::memory_order_relaxed);
        const uint64_t recycle_serial = (UINT64_MAX - after_serial < q) ? UINT64_MAX : after_serial + q;
        // Kept in recycle_serial order (releases from different threads can arrive out of order), so the scan at
        // allocation reclaims every index whose recycle_serial has completed.
        auto at = pending_.end();
        while (at != pending_.begin() && std::prev(at)->recycle_serial > recycle_serial)
            --at;
        pending_.emplace(at, PendingSlot{after_serial, recycle_serial, index});
        ++released_;
        total_releases_.fetch_add(1, std::memory_order_relaxed);
    }
}

uint32_t DescriptorHeapStore::sampler_for(const HwSamplerDedupKey& key, const std::function<uint32_t()>& create) {
    uint32_t index = 0;
    {
        std::lock_guard<std::mutex> lock(sampler_mutex_);
        auto it = samplers_.find(key);
        if (it != samplers_.end()) {
            index = it->second;
        } else {
            index = create();
            if (index != 0u)
                samplers_.emplace(key, index);
        }
    }
    if (__builtin_expect(index == 0u, 0)) {
        DIAG(gpu_sampler_unwritten, "prog=host_sampler_for id=0x0 offset=%#x w3=%#x index=0", key.words[0],
             key.words[3]);
        if (GfxAuditor::audit_textures_enabled())
            GfxAuditor::instance().on_sampler0_bind(0, key.words[0], key.words[3], "sampler_for_index0");
    }
    return index;
}

std::map<uint32_t, CustomBorderColorKey> DescriptorHeapStore::capture_sampler_borders() {
    std::map<uint32_t, CustomBorderColorKey> borders;
    std::lock_guard lock(sampler_mutex_);
    for (const auto& [key, index] : samplers_)
        if (key.has_custom_border)
            borders.emplace(index, key.custom_border);
    return borders;
}

uint32_t DescriptorHeapStore::add_sampler(const VkSamplerCreateInfo& info) {
    uint32_t index;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (next_sampler_ >= sampler_capacity_)
            stop_heap("the sampler heap is full (distinct sampler states, capacity)", next_sampler_, sampler_capacity_);
        index = next_sampler_++;
    }
    if (__builtin_expect(index == 0u, 0)) {
        DIAG(gpu_sampler_unwritten, "prog=host_add_sampler id=0x0 offset=0x0 index=0");
        if (GfxAuditor::audit_textures_enabled())
            GfxAuditor::instance().on_sampler0_bind(0, 0u, 0u, "add_sampler_index0");
    }
    write_sampler(index, &info);
    return index;
}

uint32_t DescriptorHeapStore::add_sampler(VkSamplerHeapData& data) {
    attach_border(data);
    return add_sampler(data.info);
}

// A custom border colour registered once per colour, its index and the colour chained to the create info.
void DescriptorHeapStore::attach_border(VkSamplerHeapData& data) {
    if (data.has_custom_border) {
        uint32_t border = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = borders_.find(data.custom_border_key);
            if (it != borders_.end()) {
                border = it->second;
            } else {
                if (border_registration_noop_) {
                    border = border_noop_index_;
                } else {
                    if (register_border_(device_, &data.custom_border, VK_FALSE, &border) != VK_SUCCESS)
                        stop_heap("vkRegisterCustomBorderColorEXT failed (border colours registered, 0)",
                                  borders_.size(), 0);
                    // NVIDIA's VK_EXT_descriptor_heap driver ignores custom border registration and returns the
                    // same index for every distinct color indefinitely. Detect that on the second distinct color
                    // and short-circuit future driver calls (same guard as vkd3d-proton resource.c:1800).
                    if (borders_.empty()) {
                        first_border_index_ = border;
                    } else if (borders_.size() == 1 && border == first_border_index_) {
                        border_registration_noop_ = true;
                        border_noop_index_ = border;
                    }
                }
                borders_.emplace(data.custom_border_key, border);
            }
        }
        data.attach_registered_border_index(border);
        // The sampler's create info must also carry the colour itself (VUID-VkSamplerCreateInfo-borderColor-04011);
        // attach_registered_border_index chains only the index.
        bool chained = false;
        for (auto* p = static_cast<const VkBaseInStructure*>(data.info.pNext); p; p = p->pNext)
            chained |= p == reinterpret_cast<const VkBaseInStructure*>(&data.custom_border);
        if (!chained) {
            data.custom_border.pNext = data.info.pNext;
            data.info.pNext = &data.custom_border;
        }
    }
}

uint32_t DescriptorHeapStore::border_colors() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return uint32_t(borders_.size());
}

uint32_t DescriptorHeapStore::live_images() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return next_image_ - 1 - released_;
}

void DescriptorHeapStore::bind(VkCommandBuffer cmd) const {
    VkBindHeapInfoEXT r{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
    r.heapRange = {res_.address, res_.size};
    r.reservedRangeOffset = res_.reserved_offset;
    r.reservedRangeSize = res_.reserved_size;
    bind_resources_(cmd, &r);
    VkBindHeapInfoEXT s{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
    s.heapRange = {smp_.address, smp_.size};
    s.reservedRangeOffset = smp_.reserved_offset;
    s.reservedRangeSize = smp_.reserved_size;
    bind_samplers_(cmd, &s);
}

namespace {
inline void cpu_pause_hint() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}
} // namespace

void DescriptorHeapStore::LockFreeRangeSet::publish_locked() noexcept {
    const uint64_t s = seq.load(std::memory_order_relaxed);
    seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    const size_t n = ranges.size();
    if (n == 0) {
        has_overflow.store(false, std::memory_order_relaxed);
        count.store(0, std::memory_order_relaxed);
        min_begin.store(UINT64_MAX, std::memory_order_relaxed);
        max_end.store(0, std::memory_order_relaxed);
    } else if (n <= kInlineCap) {
        has_overflow.store(false, std::memory_order_relaxed);
        min_begin.store(ranges.front().begin, std::memory_order_relaxed);
        max_end.store(ranges.back().end, std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i) {
            inline_ranges[i].begin.store(ranges[i].begin, std::memory_order_relaxed);
            inline_ranges[i].end.store(ranges[i].end, std::memory_order_relaxed);
        }
        count.store(uint32_t(n), std::memory_order_relaxed);
    } else {
        has_overflow.store(true, std::memory_order_relaxed);
        count.store(uint32_t(n), std::memory_order_relaxed);
        min_begin.store(ranges.front().begin, std::memory_order_relaxed);
        max_end.store(ranges.back().end, std::memory_order_relaxed);
    }
    seq.store(s + 2, std::memory_order_release);
}

bool DescriptorHeapStore::LockFreeRangeSet::overlaps(uint64_t lo, uint64_t hi) const noexcept {
    if (lo >= hi)
        return false;
    for (uint32_t spin = 0; spin < kMaxSpin; ++spin) {
        const uint64_t s0 = seq.load(std::memory_order_acquire);
        if (s0 == 0)
            return false;
        if (s0 & 1u) {
            cpu_pause_hint();
            continue;
        }
        if (has_overflow.load(std::memory_order_relaxed))
            break;
        const uint32_t n = count.load(std::memory_order_relaxed);
        bool hit = false;
        if (n > 0 && n <= kInlineCap) {
            const uint64_t min_b = min_begin.load(std::memory_order_relaxed);
            const uint64_t max_e = max_end.load(std::memory_order_relaxed);
            if (lo < max_e && hi > min_b) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t rb = inline_ranges[i].begin.load(std::memory_order_relaxed);
                    const uint64_t re = inline_ranges[i].end.load(std::memory_order_relaxed);
                    if (lo < re && hi > rb) {
                        hit = true;
                        break;
                    }
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (seq.load(std::memory_order_relaxed) == s0)
            return hit;
    }
    std::shared_lock<std::shared_mutex> lk(mu);
    auto it = std::upper_bound(ranges.begin(), ranges.end(), lo,
                               [](uint64_t q_lo, const GuestRange& r) { return q_lo < r.end; });
    return it != ranges.end() && it->begin < hi;
}

bool DescriptorHeapStore::LockFreeRangeSet::contains_range(uint64_t lo, uint64_t hi) const noexcept {
    if (lo >= hi)
        return true;
    for (uint32_t spin = 0; spin < kMaxSpin; ++spin) {
        const uint64_t s0 = seq.load(std::memory_order_acquire);
        if (s0 == 0)
            return false;
        if (s0 & 1u) {
            cpu_pause_hint();
            continue;
        }
        if (has_overflow.load(std::memory_order_relaxed))
            break;
        const uint32_t n = count.load(std::memory_order_relaxed);
        bool covered = false;
        if (n > 0 && n <= kInlineCap) {
            const uint64_t min_b = min_begin.load(std::memory_order_relaxed);
            const uint64_t max_e = max_end.load(std::memory_order_relaxed);
            if (lo >= min_b && hi <= max_e) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t rb = inline_ranges[i].begin.load(std::memory_order_relaxed);
                    const uint64_t re = inline_ranges[i].end.load(std::memory_order_relaxed);
                    if (rb <= lo && re >= hi) {
                        covered = true;
                        break;
                    }
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (seq.load(std::memory_order_relaxed) == s0)
            return covered;
    }
    std::shared_lock<std::shared_mutex> lk(mu);
    auto it = std::upper_bound(ranges.begin(), ranges.end(), lo,
                               [](uint64_t q_lo, const GuestRange& r) { return q_lo < r.end; });
    return it != ranges.end() && it->begin <= lo && it->end >= hi;
}

void DescriptorHeapStore::LockFreeRangeSet::collect_overlaps(uint64_t lo, uint64_t hi, GuestRange* inline_out,
                                                             size_t& inline_n,
                                                             std::vector<GuestRange>& overflow_out) const {
    inline_n = 0;
    if (lo >= hi)
        return;
    for (uint32_t spin = 0; spin < kMaxSpin; ++spin) {
        const uint64_t s0 = seq.load(std::memory_order_acquire);
        if (s0 == 0)
            return;
        if (s0 & 1u) {
            cpu_pause_hint();
            continue;
        }
        if (has_overflow.load(std::memory_order_relaxed))
            break;
        const uint32_t n = count.load(std::memory_order_relaxed);
        size_t k = 0;
        if (n > 0 && n <= kInlineCap) {
            const uint64_t min_b = min_begin.load(std::memory_order_relaxed);
            const uint64_t max_e = max_end.load(std::memory_order_relaxed);
            if (lo < max_e && hi > min_b) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t rb = inline_ranges[i].begin.load(std::memory_order_relaxed);
                    const uint64_t re = inline_ranges[i].end.load(std::memory_order_relaxed);
                    if (lo < re && hi > rb)
                        inline_out[k++] = {std::max(lo, rb), std::min(hi, re)};
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (seq.load(std::memory_order_relaxed) == s0) {
            inline_n = k;
            return;
        }
    }
    std::shared_lock<std::shared_mutex> lk(mu);
    auto it = std::upper_bound(ranges.begin(), ranges.end(), lo,
                               [](uint64_t q_lo, const GuestRange& r) { return q_lo < r.end; });
    for (; it != ranges.end() && it->begin < hi; ++it)
        overflow_out.push_back({std::max(lo, it->begin), std::min(hi, it->end)});
}

bool DescriptorHeapStore::LockFreeRangeSet::add(uint64_t lo, uint64_t hi) {
    if (lo >= hi || contains_range(lo, hi))
        return false;
    std::unique_lock<std::shared_mutex> lk(mu);
    auto it = std::lower_bound(ranges.begin(), ranges.end(), lo,
                               [](const GuestRange& r, uint64_t q_lo) { return r.end < q_lo; });
    if (it != ranges.end() && it->begin <= lo && it->end >= hi)
        return false;
    uint64_t merged_lo = lo;
    uint64_t merged_hi = hi;
    auto end_it = it;
    while (end_it != ranges.end() && end_it->begin <= merged_hi) {
        merged_lo = std::min(merged_lo, end_it->begin);
        merged_hi = std::max(merged_hi, end_it->end);
        ++end_it;
    }
    if (it == end_it) {
        ranges.insert(it, {merged_lo, merged_hi});
    } else {
        *it = {merged_lo, merged_hi};
        if (it + 1 != end_it)
            ranges.erase(it + 1, end_it);
    }
    publish_locked();
    return true;
}

void DescriptorHeapStore::LockFreeRangeSet::subtract(uint64_t lo, uint64_t hi) {
    if (lo >= hi || !overlaps(lo, hi))
        return;
    std::unique_lock<std::shared_mutex> lk(mu);
    if (ranges.empty())
        return;
    std::vector<GuestRange> next;
    next.reserve(ranges.size() + 1);
    bool changed = false;
    for (const GuestRange& r : ranges) {
        if (hi <= r.begin || lo >= r.end) {
            next.push_back(r);
            continue;
        }
        changed = true;
        if (r.begin < lo)
            next.push_back({r.begin, lo});
        if (hi < r.end)
            next.push_back({hi, r.end});
    }
    if (!changed)
        return;
    ranges.swap(next);
    publish_locked();
}

void DescriptorHeapStore::LockFreeRangeSet::clear() {
    if (seq.load(std::memory_order_acquire) == 0)
        return;
    std::unique_lock<std::shared_mutex> lk(mu);
    if (ranges.empty())
        return;
    ranges.clear();
    publish_locked();
}

bool DescriptorHeapStore::LockFreeUint64Set::contains(uint64_t key) const noexcept {
    if (!key || total_count.load(std::memory_order_acquire) == 0)
        return false;
    const uint64_t g0 = clear_gen.load(std::memory_order_acquire);
    if ((g0 & 1u) == 0) {
        const size_t start = hash_u64(key) & kFastMask;
        for (size_t step = 0; step < kFastCap; ++step) {
            const uint64_t v = table[(start + step) & kFastMask].load(std::memory_order_acquire);
            if (v == key)
                return true;
            if (v == 0) {
                if (!has_overflow.load(std::memory_order_acquire)) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (clear_gen.load(std::memory_order_relaxed) == g0)
                        return false;
                    break; // concurrent clear() ran; verify under shared_lock
                }
                break; // overflow set active; check under shared_lock
            }
        }
    }
    std::shared_lock<std::shared_mutex> lk(mu);
    const size_t start = hash_u64(key) & kFastMask;
    for (size_t step = 0; step < kFastCap; ++step) {
        const uint64_t v = table[(start + step) & kFastMask].load(std::memory_order_relaxed);
        if (v == key)
            return true;
        if (v == 0)
            break;
    }
    return overflow.contains(key);
}

void DescriptorHeapStore::LockFreeUint64Set::insert(uint64_t key) {
    if (!key || contains(key))
        return;
    std::unique_lock<std::shared_mutex> lk(mu);
    const size_t start = hash_u64(key) & kFastMask;
    size_t empty_slot = kFastCap;
    for (size_t step = 0; step < kFastCap; ++step) {
        const size_t idx = (start + step) & kFastMask;
        const uint64_t v = table[idx].load(std::memory_order_relaxed);
        if (v == key)
            return;
        if (v == 0) {
            empty_slot = idx;
            break;
        }
    }
    if (fast_count < kMaxFastEntries && empty_slot < kFastCap) {
        table[empty_slot].store(key, std::memory_order_release);
        ++fast_count;
        total_count.fetch_add(1, std::memory_order_release);
        return;
    }
    if (overflow.insert(key).second) {
        has_overflow.store(true, std::memory_order_release);
        total_count.fetch_add(1, std::memory_order_release);
    }
}

void DescriptorHeapStore::LockFreeUint64Set::clear() {
    if (total_count.load(std::memory_order_acquire) == 0)
        return;
    std::unique_lock<std::shared_mutex> lk(mu);
    if (total_count.load(std::memory_order_relaxed) == 0)
        return;
    const uint64_t g = clear_gen.load(std::memory_order_relaxed);
    clear_gen.store(g + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for (size_t i = 0; i < kFastCap; ++i)
        table[i].store(0, std::memory_order_relaxed);
    overflow.clear();
    fast_count = 0;
    has_overflow.store(false, std::memory_order_relaxed);
    total_count.store(0, std::memory_order_release);
    clear_gen.store(g + 2, std::memory_order_release);
}

void DescriptorHeapStore::register_guest_heap_range(uint64_t game_va, uint64_t bytes) {
    if (!game_va || !bytes || UINT64_MAX - game_va < bytes)
        return;
    guest_heap_ranges_.add(game_va, game_va + bytes);
}

void DescriptorHeapStore::unregister_guest_heap_range(uint64_t game_va, uint64_t bytes) {
    if (!game_va || !bytes)
        return;
    const uint64_t end = (UINT64_MAX - game_va < bytes) ? UINT64_MAX : game_va + bytes;
    guest_heap_ranges_.subtract(game_va, end);
    gpu_written_ranges_.subtract(game_va, end);
}

void DescriptorHeapStore::mark_guest_range_gpu_written(uint64_t game_va, uint64_t bytes) {
    if (!game_va || !bytes)
        return;
    const uint64_t end = (UINT64_MAX - game_va < bytes) ? UINT64_MAX : game_va + bytes;
    gpu_written_ranges_.add(game_va, end);
}

void DescriptorHeapStore::note_gpu_write_range(uint64_t game_va, uint64_t bytes) {
    if (!game_va || !bytes)
        return;
    const uint64_t end = (UINT64_MAX - game_va < bytes) ? UINT64_MAX : game_va + bytes;
    GuestRange inline_hits[LockFreeRangeSet::kInlineCap];
    size_t inline_n = 0;
    std::vector<GuestRange> overflow_hits;
    guest_heap_ranges_.collect_overlaps(game_va, end, inline_hits, inline_n, overflow_hits);
    if (!inline_n && overflow_hits.empty())
        return;
    for (size_t i = 0; i < inline_n; ++i)
        gpu_written_ranges_.add(inline_hits[i].begin, inline_hits[i].end);
    for (const GuestRange& r : overflow_hits)
        gpu_written_ranges_.add(r.begin, r.end);
}

void DescriptorHeapStore::clear_guest_range_gpu_written(uint64_t game_va, uint64_t bytes) {
    if (!game_va || !bytes)
        return;
    const uint64_t end = (UINT64_MAX - game_va < bytes) ? UINT64_MAX : game_va + bytes;
    gpu_written_ranges_.subtract(game_va, end);
}

void DescriptorHeapStore::clear_all_gpu_written_ranges() {
    gpu_written_ranges_.clear();
}

bool DescriptorHeapStore::is_guest_range_gpu_written(uint64_t game_va, uint64_t bytes) const noexcept {
    if (!game_va || !bytes)
        return false;
    const uint64_t end = (UINT64_MAX - game_va < bytes) ? UINT64_MAX : game_va + bytes;
    return gpu_written_ranges_.overlaps(game_va, end);
}

bool DescriptorHeapStore::is_guest_slot_unwitnessable_slow(uint64_t guest_slot_va, uint64_t bytes) const noexcept {
    if (!guest_slot_va)
        return false;
    if (bytes) {
        const uint64_t end = (UINT64_MAX - guest_slot_va < bytes) ? UINT64_MAX : guest_slot_va + bytes;
        if (gpu_written_ranges_.overlaps(guest_slot_va, end))
            return true;
    }
    return volatile_slots_.contains(guest_slot_va);
}

void DescriptorHeapStore::record_recording_witnesses(const void* rec_key, const RecordingImageWitness* w, size_t n,
                                                     uint32_t seg_idx) {
    if (!rec_key || !n)
        return;
    WitnessShard& shard = witness_shards_[witness_shard_index(rec_key)];
    std::lock_guard<std::mutex> lk(shard.mutex);
    auto [it, inserted] = shard.map.try_emplace(rec_key);
    auto& list = it->second.witnesses;
    // Let std::vector::push_back grow geometrically (do NOT call list.reserve(list.size() + n), which forces exact-fit
    // O(N^2) reallocations under shard.mutex in libstdc++).
    for (size_t i = 0; i < n; ++i) {
        list.push_back(w[i]);
        list.back().seg_idx = seg_idx;
    }
    if (inserted)
        recording_witness_count_.fetch_add(1, std::memory_order_release);
}

bool DescriptorHeapStore::verify_recording_witnesses(const void* rec_key, uint32_t seg_idx) {
    if (!rec_key || recording_witness_count_.load(std::memory_order_acquire) == 0)
        return true;
    WitnessShard& shard = witness_shards_[witness_shard_index(rec_key)];
    static thread_local std::vector<RecordingImageWitness> checks;
    checks.clear();
    {
        std::lock_guard<std::mutex> lk(shard.mutex);
        auto it = shard.map.find(rec_key);
        if (it == shard.map.end())
            return true;
        for (const RecordingImageWitness& w : it->second.witnesses)
            if (w.seg_idx == seg_idx)
                checks.push_back(w);
        if (checks.empty())
            return true;
    }
    bool ok = true;
    std::vector<uint64_t> bad_slots;
    for (const RecordingImageWitness& w : checks) {
        bool match = w.word0_ptr && !is_guest_range_gpu_written(w.guest_slot_va, sizeof w.expected_words);
        if (match) {
            const auto* rp = static_cast<const volatile uint32_t*>(
                memory::descriptor_read_ptr(w.word0_ptr, sizeof w.expected_words));
            for (uint32_t wi = 0; wi < 8u; ++wi) {
                if (rp[wi] != w.expected_words[wi]) {
                    match = false;
                    break;
                }
            }
        }
        if (match && w.expected_heap_index != 0u) {
            const uint32_t idx = w.expected_heap_index;
            match = idx < image_capacity_ && !replaced(idx) && rebind_inflight(idx) == 0 && owner(idx) != nullptr &&
                    image_slot_gen(idx) == w.expected_slot_gen;
        }
        if (!match) {
            ok = false;
            bad_slots.push_back(w.guest_slot_va);
        }
    }
    if (!ok) {
        submit_witness_mismatches_.fetch_add(1, std::memory_order_relaxed);
        for (uint64_t va : bad_slots)
            if (va)
                volatile_slots_.insert(va);
    }
    return ok;
}

void DescriptorHeapStore::clear_recording_witnesses(const void* rec_key) {
    if (!rec_key || recording_witness_count_.load(std::memory_order_acquire) == 0)
        return;
    WitnessShard& shard = witness_shards_[witness_shard_index(rec_key)];
    std::lock_guard<std::mutex> lk(shard.mutex);
    auto it = shard.map.find(rec_key);
    if (it == shard.map.end())
        return;
    shard.map.erase(it);
    recording_witness_count_.fetch_sub(1, std::memory_order_release);
}

bool DescriptorHeapStore::is_guest_slot_volatile(uint64_t guest_slot_va) const noexcept {
    return volatile_slots_.contains(guest_slot_va);
}

void DescriptorHeapStore::clear_volatile_guest_slots() {
    volatile_slots_.clear();
}

DecodedSamplerState make_unwritten_sampler_state() noexcept {
    // Index 0 (and unallocated slots) is never a real sampler: a literal is distinguished from a heap load by it, and
    // any sampler descriptor the host never wrote (word 3 index bits zero) lands on index 0. Outside --checking,
    // clamping to opaque magenta makes an unwritten sampler visually obvious instead of silently wrapping. Under
    // --checking, shaders additionally trap index-0 heap samples into the fault ring (unwritten_sampler_faults +
    // SafePage::configure_for_checking_mode(true)).
    DecodedSamplerState unwritten{};
    unwritten.clamp_x = unwritten.clamp_y = unwritten.clamp_z = kSqClampBorder;
    unwritten.border_color_type = kSqBorderRegister;
    unwritten.has_custom_border_color = true;
    constexpr float kMagenta[4] = {1.0f, 0.0f, 1.0f, 1.0f};
    std::memcpy(unwritten.custom_border_color, kMagenta, sizeof kMagenta);
    return unwritten;
}
} // namespace host::gfx
