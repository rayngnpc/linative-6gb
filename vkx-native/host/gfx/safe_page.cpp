#include "gfx/safe_page.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "diag/diag.h"
#include "gfx/gfx_abi.h"
#include "gfx/descriptor_guard.h"
#include "gfx/memory/card_memory.h"
#include "gfx/program_ids.h"

namespace host::gfx {

bool SafePage::init(VkDevice device, memory::CardMemory& card, std::string& why) {
    card_ = &card;
    const VkPhysicalDeviceMemoryProperties& mem = card.properties();
    device_ = device;
    auto alloc_buf = [&](uint64_t bytes, VkBufferUsageFlags usage, std::initializer_list<VkMemoryPropertyFlags> prefs,
                         VkBuffer& buf, VkDeviceMemory& memory, uint8_t*& out_map, uint64_t& out_addr,
                         const char* label) -> bool {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = usage;
        card.share_between_queues(bi);
        if (vkCreateBuffer(device_, &bi, nullptr, &buf) != VK_SUCCESS) {
            why = std::string("vkCreateBuffer for ") + label + " failed";
            return false;
        }
        VkMemoryRequirements r;
        vkGetBufferMemoryRequirements(device_, buf, &r);
        uint32_t type = UINT32_MAX;
        for (VkMemoryPropertyFlags want : prefs) {
            for (uint32_t i = 0; i < mem.memoryTypeCount && type == UINT32_MAX; ++i)
                if ((r.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want)
                    type = i;
            if (type != UINT32_MAX)
                break;
        }
        if (type == UINT32_MAX) {
            why = std::string("no host-visible coherent memory type for ") + label;
            return false;
        }
        VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
        ai.allocationSize = r.size;
        ai.memoryTypeIndex = type;
        void* map = nullptr;
        if (card_->allocate(memory::MemClass::Internal, ai, &memory) != VK_SUCCESS ||
            vkBindBufferMemory(device_, buf, memory, 0) != VK_SUCCESS ||
            vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS) {
            why = std::string(label) + " memory could not be allocated, bound or mapped";
            return false;
        }
        out_map = static_cast<uint8_t*>(map);
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = buf;
        out_addr = vkGetBufferDeviceAddress(device_, &da);
        return true;
    };

    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!alloc_buf(kTotalBytes,
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   {hv | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, hv}, buffer_, memory_, map_, address_,
                   "the host safe page")) {
        shutdown();
        return false;
    }
    if (!alloc_buf(kGuardOffset + kGuardBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                   {hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, hv}, fault_buffer_, fault_memory_, fault_map_,
                   fault_address_, "the shader diagnostic fault ring")) {
        shutdown();
        return false;
    }

    std::memset(map_, 0, kTotalBytes);

    static_assert(kDiagHeaderOffset >= kSafeReadableBytes,
                  "diagnostic header must not overlap the safe-address read span");
    static_assert(kDiagHeaderOffset + kRangeHeaderBytes <= kPageBytes,
                  "diagnostic header must fit inside the 64 KiB safe page");
    static_assert((kZeroSpanOffset % 256) == 0 && kZeroSpanBytes >= 64 * 1024,
                  "zero span must be 256-byte aligned and at least 64 KiB");

    // Immutable diagnostic header for --loop-guard and --sampler-faults (fault_buffer at byte offset 24).
    const DiagHeader hdr{0u, 0u, 0u, 0u, fault_address_};
    std::memcpy(map_ + kDiagHeaderOffset, &hdr, sizeof(hdr));

    // Constant indirect pointer at offset 0 (read by set 2 binding 5 for --loop-guard/--sampler-faults, and readable
    // as safe bytes [0..15] for guarded loads).
    const uint64_t diag_hdr_addr = address_ + kDiagHeaderOffset;
    std::memcpy(map_, &diag_hdr_addr, sizeof(diag_hdr_addr));

    std::memset(fault_map_, 0, kGuardOffset + kGuardBytes);
    for (auto& seen : guard_seen_) seen.store(0, std::memory_order_relaxed);
    FaultBufferHeader fh;
    std::memcpy(fault_map_, &fh, sizeof(fh));
    fault_cursor_ = 0;
    return true;
}

void SafePage::shutdown() {
    if (fault_memory_)
        card_->free(fault_memory_);
    if (fault_buffer_)
        vkDestroyBuffer(device_, fault_buffer_, nullptr);
    fault_memory_ = VK_NULL_HANDLE;
    fault_buffer_ = VK_NULL_HANDLE;
    fault_map_ = nullptr;
    fault_address_ = 0;
    if (memory_)
        card_->free(memory_);
    if (buffer_)
        vkDestroyBuffer(device_, buffer_, nullptr);
    memory_ = VK_NULL_HANDLE;
    buffer_ = VK_NULL_HANDLE;
    map_ = nullptr;
    address_ = 0;
}

std::vector<AddressFault> SafePage::take_faults(uint64_t* lost) {
    std::lock_guard lk(fault_mutex_);
    std::vector<AddressFault> out;
    uint64_t missing = 0;
    if (fault_map_) {
        auto* h = reinterpret_cast<FaultBufferHeader*>(fault_map_);
        auto* rec = reinterpret_cast<AddressFault*>(fault_map_ + sizeof(FaultBufferHeader));
        const uint32_t count = __atomic_load_n(&h->count, __ATOMIC_ACQUIRE);
        const uint32_t delta = count - fault_cursor_;
        if (delta) {
            const uint64_t batch_lost = delta > kFaultCapacity ? uint64_t(delta - kFaultCapacity) : 0;
            missing += batch_lost;
            if (batch_lost)
                fault_cursor_ = count - kFaultCapacity;
            while (fault_cursor_ != count) {
                AddressFault& f = rec[fault_cursor_ % kFaultCapacity];
                const uint32_t flags = __atomic_load_n(&f.flags, __ATOMIC_ACQUIRE);
                if (!(flags & kFaultWritten))
                    break;
                const AddressFault item{f.address, f.program, flags & ~kFaultWritten};
                out.push_back(item);
                if (!has_first_fault_) {
                    has_first_fault_ = true;
                    first_fault_ = item;
                }
                __atomic_store_n(&f.flags, 0u, __ATOMIC_RELEASE);
                ++fault_cursor_;
            }
            faults_reported_.fetch_add(out.size(), std::memory_order_relaxed);
            total_lost_.fetch_add(batch_lost, std::memory_order_relaxed);
            total_faults_.fetch_add(out.size() + batch_lost, std::memory_order_relaxed);
        }
    }
    if (lost)
        *lost = missing;
    return out;
}

std::vector<AddressFault> SafePage::snapshot_faults(uint64_t* lost) const {
    std::lock_guard lk(fault_mutex_);
    std::vector<AddressFault> out;
    if (lost)
        *lost = 0;
    if (!fault_map_)
        return out;
    const auto* h = reinterpret_cast<const FaultBufferHeader*>(fault_map_);
    const auto* rec = reinterpret_cast<const AddressFault*>(fault_map_ + sizeof(FaultBufferHeader));
    const uint32_t count = __atomic_load_n(&h->count, __ATOMIC_ACQUIRE);
    uint32_t cur = fault_cursor_;
    const uint32_t delta = count - cur;
    const uint64_t batch_lost = delta > kFaultCapacity ? uint64_t(delta - kFaultCapacity) : 0;
    if (lost)
        *lost = batch_lost;
    if (batch_lost)
        cur = count - kFaultCapacity;
    while (cur != count) {
        const AddressFault& f = rec[cur % kFaultCapacity];
        const uint32_t flags = __atomic_load_n(&f.flags, __ATOMIC_ACQUIRE);
        if (!(flags & kFaultWritten))
            break;
        out.push_back({f.address, f.program, flags & ~kFaultWritten});
        ++cur;
    }
    return out;
}

// Called at GPU quiescence. On device loss the published sample is best effort, like snapshot_faults().
void SafePage::report_descriptor_guards(bool force) {
    if (!fault_map_)
        return;
    static constexpr const char* names[] = {"image", "sampler", "ssbo", "uniform_texel", "storage_texel",
                                            "ubo", "heap_word_range", "heap_length_words"};
    static_assert(std::size(names) * DescriptorGuard::kWordsPerCounter * sizeof(uint32_t) <= kGuardBytes);
    const auto* words = reinterpret_cast<const uint32_t*>(fault_map_ + kGuardOffset);
    for (unsigned i = 0; i < std::size(names); ++i) {
        const auto* row = words + DescriptorGuard::kWordsPerCounter * i;
        const uint32_t count = __atomic_load_n(row, __ATOMIC_RELAXED);
        const uint32_t tag = __atomic_load_n(row + 3, __ATOMIC_ACQUIRE);
        if (!force && (!tag || guard_seen_[i].exchange(count, std::memory_order_relaxed) == count))
            continue;
        if (count || tag)
            DIAG_ALWAYS(gpu_device, "type=descriptor_violation partition=%s total=%u first=%u limit=%u code_hash=%08x%08x",
                        names[i], count, tag ? row[1] : 0, tag ? row[2] : 0, tag ? row[5] : 0, tag ? row[4] : 0);
    }
}

void SafePage::report_faults() {
    if (!map_ || faults_held())
        return;
    uint64_t lost = 0;
    const auto f = take_faults(&lost);
    report_faults_from(f, lost);
}

void SafePage::report_faults_from(const std::vector<AddressFault>& f, uint64_t lost, bool stop_on_fatal) {
    if (f.empty() && !lost)
        return;
    const AddressFault *trip = nullptr, *sampler = nullptr;
    for (const AddressFault& x : f) {
        if (x.flags & kFaultLoopTrip) {
            DIAG(gpu_shader_loop, "prog=%s id=%#x offset=%#llx", program_hashes_for_id(x.program).c_str(), x.program,
                 static_cast<unsigned long long>(x.address));
            if (!trip)
                trip = &x;
        } else if (x.flags & kFaultUnwrittenSampler) {
            unwritten_sampler_faults_.fetch_add(1, std::memory_order_relaxed);
            DIAG(gpu_sampler_unwritten, "prog=%s id=%#x offset=%#llx index=0", program_hashes_for_id(x.program).c_str(),
                 x.program, static_cast<unsigned long long>(x.address));
            if (!sampler)
                sampler = &x;
        } else {
            DIAG(gpu_shader_fault, "prog=%s id=%#x addr=%#llx access=%s", program_hashes_for_id(x.program).c_str(),
                 x.program, static_cast<unsigned long long>(x.address), x.flags & kFaultStore ? "write" : "read");
        }
    }
    if (lost)
        DIAG(gpu_fault_overrun, "lost=%llu", static_cast<unsigned long long>(lost));
    if (f.empty() || !stop_on_fatal)
        return;
    {
        std::lock_guard lk(fault_mutex_);
        history_.insert(history_.end(), f.begin(), f.end());
        if (history_.size() > kFaultHistoryCap)
            history_.erase(history_.begin(), history_.end() - kFaultHistoryCap);
    }
    if (trip) {
        char buf[240];
        std::snprintf(buf, sizeof buf,
                      "a translated program did not leave its loop: %s, the loop at +0x%llx, ran 2^20 trips (the "
                      "translator's loop guard ended it; a step read from memory it was not given?)",
                      program_for_id(trip->program).c_str(), static_cast<unsigned long long>(trip->address));
        stop_loudly(buf, 0);
    }
    if (sampler && stop_on_sampler_fault_) {
        char buf[300];
        std::snprintf(buf, sizeof buf,
                      "a translated program sampled through a sampler descriptor the host never wrote: %s, the sample "
                      "at +0x%llx read host sampler index 0 (an unwritten heap slot, or a sampler stride the game and "
                      "the layer disagree on)",
                      program_for_id(sampler->program).c_str(), static_cast<unsigned long long>(sampler->address));
        stop_loudly(buf, 0);
    }
}

bool SafePage::first_fault(AddressFault& out) const {
    std::lock_guard lk(fault_mutex_);
    if (!has_first_fault_)
        return false;
    out = first_fault_;
    return true;
}

std::vector<AddressFault> SafePage::fault_history() const {
    std::lock_guard lk(fault_mutex_);
    return history_;
}

void SafePage::discard_faults() {
    std::lock_guard lk(fault_mutex_);
    if (!fault_map_)
        return;
    auto* h = reinterpret_cast<FaultBufferHeader*>(fault_map_);
    auto* rec = reinterpret_cast<AddressFault*>(fault_map_ + sizeof(FaultBufferHeader));
    const uint32_t count = __atomic_load_n(&h->count, __ATOMIC_ACQUIRE);
    while (fault_cursor_ != count) {
        __atomic_store_n(&rec[fault_cursor_ % kFaultCapacity].flags, 0u, __ATOMIC_RELEASE);
        ++fault_cursor_;
    }
}

void SafePage::reset_fault_diagnostics_for_test() {
    std::lock_guard lk(fault_mutex_);
    history_.clear();
    has_first_fault_ = false;
    first_fault_ = {};
    total_faults_.store(0, std::memory_order_relaxed);
    total_lost_.store(0, std::memory_order_relaxed);
    unwritten_sampler_faults_.store(0, std::memory_order_relaxed);
}

} // namespace host::gfx
