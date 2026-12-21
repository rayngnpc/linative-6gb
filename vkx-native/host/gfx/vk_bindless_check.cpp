
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#ifdef __linux__
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#include "diag/diag.h"
#include "gfx/memory/range_c_shadow.h"
#include "gfx/memory/unmap_ranges.h"
#include "gfx/vk_backend.h"
#include "os/vm.h"

namespace host::gfx {

struct VkDeviceContext::BindlessCheckState {
    static constexpr size_t kInlineHeaps = 8;
    static constexpr size_t kMaxDestsPerHandle = 32;
    static constexpr size_t kMaxTrackedDests = 1u << 20;
    static constexpr size_t kRecentEvictionCap = 2048;
    static constexpr uint32_t kMaxLogHits = 32;
    static constexpr uint64_t kThrashWindowFrames = 4;
    static constexpr size_t kEvictSrcCount = size_t(Image::EvictionSource::Count);

    std::atomic<bool> teardown{false};
    std::atomic<bool> summary_reported{false};
    std::atomic<FILE*> check_log{stderr};
    mutable std::mutex mutex;
    std::array<vk_detail::RegisteredHeapRange, kInlineHeaps> inline_heaps{};
    uint32_t inline_heap_count = 0;
    std::vector<vk_detail::RegisteredHeapRange> overflow_heaps;
    std::unordered_map<uint64_t, uint32_t> dest_to_h;
    std::set<uint64_t> dests;
    std::unordered_map<uint32_t, std::vector<uint64_t>> h_to_dests;
    std::unordered_set<uint64_t> freed_persistent_slots;
    std::vector<vk_detail::RecentSlot70Eviction> recent_evictions;
    size_t recent_next = 0;

    std::atomic<uint64_t> stale_evict{0};
    std::atomic<uint64_t> stale_evict_by_src[kEvictSrcCount]{};
    std::atomic<uint64_t> stale_release{0};
    std::atomic<uint64_t> stale_release_by_src[kEvictSrcCount]{};
    std::atomic<uint64_t> stale_overlap_same_va{0};
    std::atomic<uint64_t> stale_overlap_range{0};
    std::atomic<uint64_t> base_still_mapped{0};
    std::atomic<uint64_t> thrash{0};
    std::atomic<uint64_t> thrash_by_src[kEvictSrcCount]{};
    std::atomic<uint64_t> tracked_dests{0};
    std::atomic<uint64_t> tracked_handles{0};
    std::atomic<uint64_t> dest_cap_overflows{0};
    std::atomic<uint64_t> unreadable_dests{0};
    std::atomic<uint64_t> recent_evict_cap{0};
    std::atomic<uint32_t> logged_stale_release{0};
    std::atomic<uint32_t> logged_base_mapped{0};
    std::atomic<uint32_t> logged_thrash{0};
    std::atomic<uint32_t> last_hit_h{0};
    std::atomic<uint64_t> last_hit_dest{0};
    std::atomic<uint64_t> last_hit_va{0};
    std::atomic<uint8_t> last_hit_src{0};
};

template <>
void VkDeviceContext::PimplDeleter<VkDeviceContext::BindlessCheckState>::operator()(
    BindlessCheckState* p) const noexcept {
    delete p;
}

VkDeviceContext::PimplPtr<VkDeviceContext::BindlessCheckState> VkDeviceContext::make_bindless_check_state() {
    return PimplPtr<BindlessCheckState>(new BindlessCheckState{});
}

void VkDeviceContext::configure_bindless_checks() noexcept {
    const DiagConfig& d = config_.diag;
    const BindlessCheckMode bc_mode =
        d.bindless_check_auto ? (checking_mode() ? BindlessCheckMode::Warn : BindlessCheckMode::Off) : d.bindless_check;
    bindless_check_mode_.store(uint8_t(bc_mode), std::memory_order_release);
    bindless_check_->teardown.store(false, std::memory_order_release);
    bindless_check_->summary_reported.store(false, std::memory_order_release);
    heaps_.set_quarantine_serials(effective_bindless_quarantine_serials(d, checking_mode()));
}

void VkDeviceContext::shutdown_bindless_checks() noexcept {
    auto& st = *bindless_check_;
    std::lock_guard<std::mutex> lock(st.mutex);
    st.dest_to_h.clear();
    st.dests.clear();
    st.h_to_dests.clear();
    st.freed_persistent_slots.clear();
    st.recent_evictions.clear();
    st.recent_next = 0;
}

void VkDeviceContext::set_check_log(FILE* f) noexcept {
    bindless_check_->check_log.store(f ? f : stderr, std::memory_order_release);
}

void VkDeviceContext::bindless_set_teardown(bool active) noexcept {
    bindless_check_->teardown.store(active, std::memory_order_release);
}

struct Slot70RecreateDetail {
    uint64_t va = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 0;
    uint32_t dxgi_format = 0;
    bool streaming = false;
    bool valid = false;
};

namespace {

thread_local Slot70RecreateDetail g_tls_recreate_detail{};

} // namespace

void bindless_set_slot70_recreate_context(uint64_t va, uint32_t width, uint32_t height, uint32_t mip_levels,
                                          uint32_t dxgi_format, bool streaming) noexcept {
    g_tls_recreate_detail = Slot70RecreateDetail{va, width, height, mip_levels, dxgi_format, streaming, true};
}

// ---------------------------------------------------------------- bindless descriptor & slot-70 eviction checker
namespace {
bool safe_read_descriptor_slot(uint64_t dest, HwDescriptorSlot& out) noexcept {
    // Range C descriptor heaps live in VM_PFNMAP|VM_IO ReBAR memory backed by a WB RAM shadow; read the shadow
    // without a syscall when present, and fall back to safe_read_guest_bytes (handles both RAM and VM_PFNMAP heaps
    // like Range A cleanly without process_vm_readv EFAULT).
    if (const uint8_t* sp = memory::range_c_shadow_write_ptr(dest, sizeof(out))) {
        std::memcpy(&out, sp, sizeof(out));
        return true;
    }
    return safe_read_guest_bytes(dest, &out, sizeof(out));
}

// Every live host image descriptor (SRV or UAV, desc/hw_descriptors.cpp:346-359, 545-550, 644-653) writes
// host_image_index in words[0] (strictly 1..kMaxHostImageIndex-1; upper 9 bits always 0) and PERF_MOD=4 in
// words[5][23:20]. UAVs also write their storage index in words[7], which gfxDescriptorHeap_FreePersistent
// (0x144fb0580) leaves intact when pushing a freed slot onto the freelist (overwriting only words[0] with the
// freelist next-index or 0xFFFFFFFF tail sentinel), and gfxDescriptorHeap_AllocPersistent (0x1455ac240) pops
// without clearing slot bytes. In checking mode, memory.range_a_freelist_free observes every FreePersistent
// transition BEFORE the Treiber push and retains the slot's freed/uninitialized state across AllocPersistent pops
// until a live host descriptor write overwrites the slot.
bool descriptor_slot_holds_handle(const HwDescriptorSlot& slot, uint32_t h) noexcept {
    return h != 0u && h < kMaxHostImageIndex && ((slot.words[5] >> 20u) & 0xFu) == 4u && slot.words[0] == h;
}

uint32_t descriptor_slot_image_handle(const HwDescriptorSlot& slot) noexcept {
    if (((slot.words[5] >> 20u) & 0xFu) != 4u)
        return 0u;
    const uint32_t h0 = slot.words[0];
    return (h0 != 0u && h0 < kMaxHostImageIndex) ? h0 : 0u;
}
} // namespace

void VkDeviceContext::bindless_log_line(const char* line, bool /*also_stderr*/) const noexcept {
    FILE* f = bindless_check_->check_log.load(std::memory_order_acquire);
    if (f && f != stderr) {
        std::fputs(line, f);
        std::fflush(f);
    }
}

bool VkDeviceContext::bindless_in_registered_heap_locked(uint64_t dest) const noexcept {
    if (!dest || dest > UINT64_MAX - sizeof(HwDescriptorSlot))
        return false;
    const uint64_t end = dest + sizeof(HwDescriptorSlot);
    for (uint32_t i = 0; i < bindless_check_->inline_heap_count; ++i) {
        const vk_detail::RegisteredHeapRange& r = bindless_check_->inline_heaps[i];
        if (dest >= r.start && end <= r.end)
            return true;
    }
    for (const vk_detail::RegisteredHeapRange& r : bindless_check_->overflow_heaps)
        if (dest >= r.start && end <= r.end)
            return true;
    return false;
}

void VkDeviceContext::bindless_remove_dest_locked(uint64_t dest) noexcept {
    auto it = bindless_check_->dest_to_h.find(dest);
    if (it == bindless_check_->dest_to_h.end())
        return;
    const uint32_t old_h = it->second;
    bindless_check_->dest_to_h.erase(it);
    bindless_check_->dests.erase(dest);
    auto hit = bindless_check_->h_to_dests.find(old_h);
    if (hit != bindless_check_->h_to_dests.end()) {
        auto& vec = hit->second;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i] == dest) {
                vec[i] = vec.back();
                vec.pop_back();
                break;
            }
        }
        if (vec.empty())
            bindless_check_->h_to_dests.erase(hit);
    }
    bindless_check_->tracked_dests.store(bindless_check_->dest_to_h.size(), std::memory_order_relaxed);
    bindless_check_->tracked_handles.store(bindless_check_->h_to_dests.size(), std::memory_order_relaxed);
}

void VkDeviceContext::bindless_purge_range_locked(uint64_t start, uint64_t end) noexcept {
    if (start >= end)
        return;
    if (!bindless_check_->freed_persistent_slots.empty()) {
        for (auto it = bindless_check_->freed_persistent_slots.begin();
             it != bindless_check_->freed_persistent_slots.end();) {
            const uint64_t d = *it;
            if (d < end && d + sizeof(HwDescriptorSlot) > start)
                it = bindless_check_->freed_persistent_slots.erase(it);
            else
                ++it;
        }
    }
    if (bindless_check_->dest_to_h.empty())
        return;
    const uint64_t lo = start > (sizeof(HwDescriptorSlot) - 1u) ? start - (sizeof(HwDescriptorSlot) - 1u) : 0u;
    for (auto it = bindless_check_->dests.lower_bound(lo); it != bindless_check_->dests.end() && *it < end;) {
        const uint64_t d = *it;
        if (d + sizeof(HwDescriptorSlot) > start) {
            it = bindless_check_->dests.erase(it);
            auto dit = bindless_check_->dest_to_h.find(d);
            if (dit != bindless_check_->dest_to_h.end()) {
                const uint32_t h = dit->second;
                bindless_check_->dest_to_h.erase(dit);
                auto hit = bindless_check_->h_to_dests.find(h);
                if (hit != bindless_check_->h_to_dests.end()) {
                    auto& vec = hit->second;
                    for (size_t i = 0; i < vec.size(); ++i) {
                        if (vec[i] == d) {
                            vec[i] = vec.back();
                            vec.pop_back();
                            break;
                        }
                    }
                    if (vec.empty())
                        bindless_check_->h_to_dests.erase(hit);
                }
            }
        } else {
            ++it;
        }
    }
    bindless_check_->tracked_dests.store(bindless_check_->dest_to_h.size(), std::memory_order_relaxed);
    bindless_check_->tracked_handles.store(bindless_check_->h_to_dests.size(), std::memory_order_relaxed);
}

void VkDeviceContext::bindless_register_heap(uint64_t start, uint64_t bytes) noexcept {
    if (!start || bytes < sizeof(HwDescriptorSlot))
        return;
    heaps_.register_guest_heap_range(start, bytes);
    const uint64_t end = (UINT64_MAX - start < bytes) ? UINT64_MAX : start + bytes;
    std::lock_guard<std::mutex> lock(bindless_check_->mutex);
    for (uint32_t i = 0; i < bindless_check_->inline_heap_count; ++i)
        if (bindless_check_->inline_heaps[i].start == start && bindless_check_->inline_heaps[i].end == end)
            return;
    for (const vk_detail::RegisteredHeapRange& r : bindless_check_->overflow_heaps)
        if (r.start == start && r.end == end)
            return;
    if (bindless_check_->inline_heap_count < BindlessCheckState::kInlineHeaps)
        bindless_check_->inline_heaps[bindless_check_->inline_heap_count++] = {start, end};
    else
        bindless_check_->overflow_heaps.push_back({start, end});
}

void VkDeviceContext::bindless_unregister_heap(uint64_t start, uint64_t bytes) noexcept {
    if (!start || bytes < sizeof(HwDescriptorSlot))
        return;
    release_native_heap_words(start);
    const uint64_t end = (UINT64_MAX - start < bytes) ? UINT64_MAX : start + bytes;
    {
        std::lock_guard<std::mutex> lock(bindless_check_->mutex);
        bool removed = false;
        for (uint32_t i = 0; i < bindless_check_->inline_heap_count; ++i) {
            if (bindless_check_->inline_heaps[i].start == start && bindless_check_->inline_heaps[i].end == end) {
                bindless_check_->inline_heaps[i] = bindless_check_->inline_heaps[--bindless_check_->inline_heap_count];
                removed = true;
                break;
            }
        }
        if (!removed) {
            for (size_t i = 0; i < bindless_check_->overflow_heaps.size(); ++i) {
                if (bindless_check_->overflow_heaps[i].start == start &&
                    bindless_check_->overflow_heaps[i].end == end) {
                    bindless_check_->overflow_heaps[i] = bindless_check_->overflow_heaps.back();
                    bindless_check_->overflow_heaps.pop_back();
                    break;
                }
            }
        }
        bindless_purge_range_locked(start, end);
    }
    heaps_.unregister_guest_heap_range(start, bytes);
}

void VkDeviceContext::bindless_mark_slot_live_locked(uint64_t dest) noexcept {
    if (dest && !bindless_check_->freed_persistent_slots.empty())
        bindless_check_->freed_persistent_slots.erase(dest);
}

bool VkDeviceContext::bindless_is_slot_freed_locked(uint64_t dest) const noexcept {
    return dest != 0 && !bindless_check_->freed_persistent_slots.empty() &&
           bindless_check_->freed_persistent_slots.contains(dest);
}

void VkDeviceContext::bindless_note_persistent_slot_freed(uint64_t dest) noexcept {
    if (!bindless_check_enabled() || !dest)
        return;
    std::lock_guard<std::mutex> lock(bindless_check_->mutex);
    bindless_remove_dest_locked(dest);
    if (bindless_in_registered_heap_locked(dest))
        bindless_check_->freed_persistent_slots.insert(dest);
}

void VkDeviceContext::bindless_snapshot_copy_sources(uint64_t src, const void* read_src, uint32_t count,
                                                     std::vector<HwDescriptorSlot>& out_slots,
                                                     std::vector<uint8_t>& out_src_freed) noexcept {
    out_slots.resize(count);
    out_src_freed.assign(count, 0u);
    if (!count || !read_src)
        return;
    std::lock_guard<std::mutex> lock(bindless_check_->mutex);
    std::memcpy(out_slots.data(), read_src, size_t(count) * sizeof(HwDescriptorSlot));
    if (src && !bindless_check_->freed_persistent_slots.empty()) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t s = src + uint64_t(i) * sizeof(HwDescriptorSlot);
            out_src_freed[i] = bindless_check_->freed_persistent_slots.contains(s) ? 1u : 0u;
        }
    }
}

void VkDeviceContext::bindless_note_unmap_index(const memory::UnmapIntervalIndex& index) noexcept {
    if (index.empty())
        return;
    std::lock_guard<std::mutex> lock(bindless_check_->mutex);
    const bool have_dests = !bindless_check_->dest_to_h.empty() || !bindless_check_->freed_persistent_slots.empty();
    const bool have_recent = !bindless_check_->recent_evictions.empty();
    if (!have_dests && !have_recent)
        return;
    uint64_t min_u = UINT64_MAX;
    uint64_t max_u = 0;
    auto check_and_purge_span = [&](uint64_t va, uint64_t end) {
        if (va < min_u)
            min_u = va;
        if (end > max_u)
            max_u = end;
        if (!have_dests)
            return;
        bool overlaps_heap = false;
        for (uint32_t i = 0; i < bindless_check_->inline_heap_count; ++i)
            if (bindless_check_->inline_heaps[i].start < end && bindless_check_->inline_heaps[i].end > va) {
                overlaps_heap = true;
                break;
            }
        if (!overlaps_heap) {
            for (const vk_detail::RegisteredHeapRange& r : bindless_check_->overflow_heaps)
                if (r.start < end && r.end > va) {
                    overlaps_heap = true;
                    break;
                }
        }
        if (overlaps_heap)
            bindless_purge_range_locked(va, end);
    };
    for (const auto& sp : index.spans) {
        const uint64_t end = (sp.hi == UINT64_MAX) ? UINT64_MAX : sp.hi + 1u;
        if (sp.va < end)
            check_and_purge_span(sp.va, end);
    }
    if (have_recent && min_u < max_u) {
        // A real unmap covering `e.va` invalidates any prior eviction record at `e.va` whose image predates the unmap
        // sequence (`e.created_unmap_seq < u.seq`, matching d3d12_xs_slot70's spare predicate), so a delayed unmap
        // listener cannot erase a newer eviction record after remap. Partial tail unmaps (u.va > e.va) leave `e.valid`
        // true.
        for (vk_detail::RecentSlot70Eviction& e : bindless_check_->recent_evictions) {
            if (!e.valid || e.va < min_u || e.va >= max_u)
                continue;
            if (index.evicts_range(e.va, 1u, e.created_unmap_seq))
                e.valid = false;
        }
    }
}

void VkDeviceContext::bindless_note_unmap_ranges(const memory::GpuMemory::UnmapRange* ranges, size_t count) noexcept {
    if (!ranges || !count)
        return;
    memory::UnmapIntervalIndex index;
    index.build(ranges, count);
    bindless_note_unmap_index(index);
}

void VkDeviceContext::bindless_note_unmap(uint64_t va, uint64_t bytes) noexcept {
    if (!va || !bytes)
        return;
    const memory::GpuMemory::UnmapRange one{va, bytes, UINT64_MAX};
    bindless_note_unmap_ranges(&one, 1);
}

void VkDeviceContext::bindless_note_slot70_write(uint64_t dest, uint32_t h) {
    if (!bindless_check_enabled() || !dest)
        return;
    std::lock_guard<std::mutex> lock(bindless_check_->mutex);
    bindless_mark_slot_live_locked(dest);
    if (!bindless_in_registered_heap_locked(dest))
        return;
    auto it = bindless_check_->dest_to_h.find(dest);
    if (it != bindless_check_->dest_to_h.end()) {
        if (it->second == h)
            return;
        bindless_remove_dest_locked(dest);
    }
    if (!h)
        return;
    if (bindless_check_->dest_to_h.size() >= BindlessCheckState::kMaxTrackedDests) {
        bindless_check_->dest_cap_overflows.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    auto& vec = bindless_check_->h_to_dests[h];
    if (vec.size() >= BindlessCheckState::kMaxDestsPerHandle) {
        bindless_check_->dest_cap_overflows.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    vec.push_back(dest);
    bindless_check_->dest_to_h.emplace(dest, h);
    bindless_check_->dests.insert(dest);
    bindless_check_->tracked_dests.store(bindless_check_->dest_to_h.size(), std::memory_order_relaxed);
    bindless_check_->tracked_handles.store(bindless_check_->h_to_dests.size(), std::memory_order_relaxed);
}

void VkDeviceContext::bindless_note_slot_overwrite(uint64_t dest) {
    if (!bindless_check_enabled() || !dest)
        return;
    std::lock_guard<std::mutex> lock(bindless_check_->mutex);
    bindless_mark_slot_live_locked(dest);
    if (bindless_check_->dest_to_h.empty())
        return;
    bindless_remove_dest_locked(dest);
}

void VkDeviceContext::bindless_note_copy_descriptors(uint64_t dst, const void* copied_slots, uint32_t count,
                                                     uint64_t src, const uint8_t* pre_captured_src_freed) {
    if (!bindless_check_enabled() || !dst || !copied_slots || !count)
        return;
    constexpr uint64_t kSlotBytes = sizeof(HwDescriptorSlot);
    const uint64_t span = uint64_t(count) * kSlotBytes;
    const uint64_t end = (UINT64_MAX - dst < span) ? UINT64_MAX : dst + span;
    std::lock_guard<std::mutex> lock(bindless_check_->mutex);
    bool overlaps_heap = false;
    for (uint32_t i = 0; i < bindless_check_->inline_heap_count; ++i) {
        if (bindless_check_->inline_heaps[i].start < end && bindless_check_->inline_heaps[i].end > dst) {
            overlaps_heap = true;
            break;
        }
    }
    if (!overlaps_heap) {
        for (const vk_detail::RegisteredHeapRange& r : bindless_check_->overflow_heaps) {
            if (r.start < end && r.end > dst) {
                overlaps_heap = true;
                break;
            }
        }
    }
    if (!overlaps_heap)
        return;
    const auto* slots = static_cast<const uint8_t*>(copied_slots);
    constexpr uint32_t kStackFlags = 64u;
    uint8_t stack_freed[kStackFlags];
    std::vector<uint8_t> heap_freed;
    const uint8_t* src_freed = pre_captured_src_freed;
    if (!src_freed && !bindless_check_->freed_persistent_slots.empty()) {
        const uint64_t candidate_src = src ? src : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(copied_slots));
        if (src != 0 || bindless_in_registered_heap_locked(candidate_src)) {
            uint8_t* dst_flags = stack_freed;
            if (count > kStackFlags) {
                heap_freed.resize(count);
                dst_flags = heap_freed.data();
            }
            for (uint32_t i = 0; i < count; ++i)
                dst_flags[i] = bindless_is_slot_freed_locked(candidate_src + uint64_t(i) * kSlotBytes) ? 1u : 0u;
            src_freed = dst_flags;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t d = dst + uint64_t(i) * kSlotBytes;
        if (!bindless_in_registered_heap_locked(d))
            continue;
        const bool from_freed = src_freed && src_freed[i] != 0u;
        if (from_freed) {
            // Copying from a freed/uninitialized persistent slot must never register a stale handle or mark `d` live;
            // keep `d` marked freed/uninitialized so chained copies cannot resurrect stale bytes either.
            bindless_remove_dest_locked(d);
            bindless_check_->freed_persistent_slots.insert(d);
            continue;
        }
        HwDescriptorSlot slot{};
        std::memcpy(&slot, slots + size_t(i) * kSlotBytes, kSlotBytes);
        const uint32_t h = descriptor_slot_image_handle(slot);
        bindless_mark_slot_live_locked(d);
        auto it = bindless_check_->dest_to_h.find(d);
        if (it != bindless_check_->dest_to_h.end()) {
            if (it->second == h)
                continue;
            bindless_remove_dest_locked(d);
        }
        if (!h)
            continue;
        if (bindless_check_->dest_to_h.size() >= BindlessCheckState::kMaxTrackedDests) {
            bindless_check_->dest_cap_overflows.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        auto& vec = bindless_check_->h_to_dests[h];
        if (vec.size() >= BindlessCheckState::kMaxDestsPerHandle) {
            bindless_check_->dest_cap_overflows.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        vec.push_back(d);
        bindless_check_->dest_to_h.emplace(d, h);
        bindless_check_->dests.insert(d);
    }
    bindless_check_->tracked_dests.store(bindless_check_->dest_to_h.size(), std::memory_order_relaxed);
    bindless_check_->tracked_handles.store(bindless_check_->h_to_dests.size(), std::memory_order_relaxed);
}

void VkDeviceContext::bindless_on_image_evicted(Image* img, Image::EvictionSource src, uint64_t free_gen,
                                                uint32_t bound_frame) {
    if (!img || !bindless_check_enabled() || src == Image::EvictionSource::InPlace)
        return;
    std::vector<uint32_t> handles;
    {
        std::lock_guard<std::mutex> vl(img->views_mutex);
        auto collect = [&](uint32_t h) {
            if (h)
                handles.push_back(h);
        };
        for (const ImageView* v : img->views) {
            collect(v->heap_sampled.load(std::memory_order_acquire));
            collect(v->heap_storage.load(std::memory_order_acquire));
            for (uint32_t h : v->extra_heap_sampled)
                collect(h);
            for (uint32_t h : v->extra_heap_storage)
                collect(h);
        }
    }
    // Resolve (bound_frame, bound_gen) before taking leaf `bindless_check_->mutex` so both Unmap and OverlapReplaced
    // evictions capture the exact physical frame & mapping generation backing `img->guest_va`.
    uint32_t eff_bound_frame = bound_frame;
    uint32_t eff_bound_gen = 0;
    if (img->guest_va && gpu_memory_ready_ && gpu_memory_.classification_of(img->guest_va).arena_alias) {
        uint32_t q_frame = 0;
        uint32_t q_gen = 0;
        if (gpu_memory_.bound_frame_and_gen(img->guest_va, q_frame, q_gen)) {
            if (eff_bound_frame == 0) {
                eff_bound_frame = q_frame;
                eff_bound_gen = q_gen;
            } else if (q_frame == eff_bound_frame) {
                eff_bound_gen = q_gen;
            }
        }
    }
    const uint64_t frame = frame_number();
    uint64_t live_hits = 0;
    bool any_unreadable = false;
    {
        std::lock_guard<std::mutex> lock(bindless_check_->mutex);
        for (uint32_t h : handles) {
            auto hit = bindless_check_->h_to_dests.find(h);
            if (hit == bindless_check_->h_to_dests.end())
                continue;
            for (uint64_t dest : hit->second) {
                if (!bindless_in_registered_heap_locked(dest))
                    continue;
                HwDescriptorSlot slot{};
                if (!safe_read_descriptor_slot(dest, slot)) {
                    bindless_check_->unreadable_dests.fetch_add(1, std::memory_order_relaxed);
                    any_unreadable = true;
                    continue;
                }
                if (descriptor_slot_holds_handle(slot, h) && !bindless_is_slot_freed_locked(dest))
                    ++live_hits;
            }
        }
        const bool has_registered_heaps =
            (bindless_check_->inline_heap_count > 0 || !bindless_check_->overflow_heaps.empty());
        if (bindless_check_->recent_evictions.empty()) {
            bindless_check_->recent_evictions.resize(BindlessCheckState::kRecentEvictionCap);
            bindless_check_->recent_evict_cap.store(bindless_check_->recent_evictions.capacity(),
                                                    std::memory_order_relaxed);
        }
        bindless_check_->recent_evictions[bindless_check_->recent_next] = vk_detail::RecentSlot70Eviction{
            img->guest_va,
            img->first_mip,
            src,
            frame,
            free_gen,
            eff_bound_frame,
            eff_bound_gen,
            img->width,
            img->height,
            uint32_t(img->xg_desc.mip_levels),
            img->xg_desc.format,
            img->placed_owner.load(std::memory_order_relaxed),
            img->overlap_evict_kind.load(std::memory_order_relaxed),
            img->evicted_by_va,
            img->created_unmap_seq,
            (live_hits > 0 || any_unreadable),
            has_registered_heaps,
            true,
        };
        bindless_check_->recent_next = (bindless_check_->recent_next + 1) % bindless_check_->recent_evictions.size();
    }
    if (live_hits) {
        bindless_check_->stale_evict.fetch_add(live_hits, std::memory_order_relaxed);
        const size_t si = size_t(src) < BindlessCheckState::kEvictSrcCount ? size_t(src) : 0;
        bindless_check_->stale_evict_by_src[si].fetch_add(live_hits, std::memory_order_relaxed);
    }
}

void VkDeviceContext::bindless_on_base_still_mapped_eviction(const Image* img, uint64_t unmap_va, uint64_t unmap_bytes,
                                                             uint32_t base_frame) {
    if (!img || !bindless_check_enabled())
        return;
    bindless_check_->base_still_mapped.fetch_add(1, std::memory_order_relaxed);
    const uint64_t frame = frame_number();
    DIAG(gpu_bindless_base_mapped_evict,
         "img=%llu va=0x%llx bytes=0x%llx fm=%u unmap_va=0x%llx unmap_bytes=0x%llx base_frame=%u frame=%llu",
         static_cast<unsigned long long>(img->image_id), static_cast<unsigned long long>(img->guest_va),
         static_cast<unsigned long long>(img->guest_bytes), img->first_mip, static_cast<unsigned long long>(unmap_va),
         static_cast<unsigned long long>(unmap_bytes), base_frame, static_cast<unsigned long long>(frame));
    if (bindless_check_->logged_base_mapped.fetch_add(1, std::memory_order_relaxed) < BindlessCheckState::kMaxLogHits) {
        char line[384];
        std::snprintf(line, sizeof line,
                      "[gfx-check] base-still-mapped unmap eviction: img=#%llu va=0x%llx+0x%llx fm=%u "
                      "unmap=0x%llx+0x%llx base_frame=%u frame=%llu mips=%u placed=%u excl=%u %ux%u\n",
                      static_cast<unsigned long long>(img->image_id), static_cast<unsigned long long>(img->guest_va),
                      static_cast<unsigned long long>(img->guest_bytes), img->first_mip,
                      static_cast<unsigned long long>(unmap_va), static_cast<unsigned long long>(unmap_bytes),
                      base_frame, static_cast<unsigned long long>(frame), unsigned(img->xg_desc.mip_levels),
                      img->placed_owner.load(std::memory_order_relaxed), unsigned(img->streamed_managed), img->width,
                      img->height);
        bindless_log_line(line, /*also_stderr=*/true);
    }
}

void VkDeviceContext::bindless_on_slot70_recreate(uint64_t va, uint32_t new_first_mip, uint64_t free_gen,
                                                  uint32_t cur_bound_frame) {
    const Slot70RecreateDetail new_det = g_tls_recreate_detail;
    g_tls_recreate_detail = {};
    if (!va || !bindless_check_enabled())
        return;
    // Resolve current (bound_frame, bound_gen) before taking leaf `bindless_check_->mutex` so callers passing 0
    // still distinguish legitimate full-page unmap+remap from premature eviction over an unchanged page mapping.
    uint32_t eff_bound_frame = cur_bound_frame;
    uint32_t eff_bound_gen = 0;
    if (gpu_memory_ready_ && gpu_memory_.classification_of(va).arena_alias) {
        uint32_t q_frame = 0;
        uint32_t q_gen = 0;
        if (gpu_memory_.bound_frame_and_gen(va, q_frame, q_gen)) {
            if (eff_bound_frame == 0) {
                eff_bound_frame = q_frame;
                eff_bound_gen = q_gen;
            } else if (q_frame == eff_bound_frame) {
                eff_bound_gen = q_gen;
            }
        }
    }
    const uint64_t now_frame = frame_number();
    vk_detail::RecentSlot70Eviction matched{};
    {
        std::lock_guard<std::mutex> lock(bindless_check_->mutex);
        if (bindless_check_->recent_evictions.empty())
            return;
        const size_t n = bindless_check_->recent_evictions.size();
        for (size_t step = 1; step <= n; ++step) {
            const size_t idx = (bindless_check_->recent_next + n - step) % n;
            vk_detail::RecentSlot70Eviction& e = bindless_check_->recent_evictions[idx];
            if (!e.valid || e.va != va)
                continue;
            if (e.src == Image::EvictionSource::FreeMipBlock || e.src == Image::EvictionSource::ReleaseSubpages)
                continue;
            if (e.free_gen != free_gen)
                continue;
            if (now_frame < e.frame || (now_frame - e.frame) > BindlessCheckState::kThrashWindowFrames)
                continue;
            if (e.bound_frame != 0 && eff_bound_frame != 0 &&
                (e.bound_frame != eff_bound_frame ||
                 (e.bound_gen != 0 && eff_bound_gen != 0 && e.bound_gen != eff_bound_gen)))
                continue;
            if (e.src == Image::EvictionSource::Unmap && e.bound_frame == 0 && eff_bound_frame != 0)
                continue;
            // When shader-visible descriptor heaps are registered, streaming sub-page frees do not unmap the 64 KiB
            // page and dead sub-page slot-70 entries are cleaned up lazily by OverlapReplaced. Zero live guest-heap
            // descriptors at eviction time proves the old texture was already retired before sub-page reuse.
            if (e.src == Image::EvictionSource::OverlapReplaced && e.had_registered_heaps && !e.had_live_descriptor)
                continue;
            matched = e;
            e.valid = false;
            break;
        }
    }
    if (!matched.valid)
        return;
    bindless_check_->thrash.fetch_add(1, std::memory_order_relaxed);
    const size_t si = size_t(matched.src) < BindlessCheckState::kEvictSrcCount ? size_t(matched.src) : 0;
    bindless_check_->thrash_by_src[si].fetch_add(1, std::memory_order_relaxed);
    DIAG(gpu_bindless_thrash,
         "va=0x%llx old_fm=%u new_fm=%u src=%s evict_frame=%llu now_frame=%llu free_gen=%llu base_frame=%u "
         "cur_base_frame=%u",
         static_cast<unsigned long long>(va), matched.first_mip, new_first_mip,
         Image::eviction_source_name(matched.src), static_cast<unsigned long long>(matched.frame),
         static_cast<unsigned long long>(now_frame), static_cast<unsigned long long>(free_gen), matched.bound_frame,
         eff_bound_frame);
    if (bindless_check_->logged_thrash.fetch_add(1, std::memory_order_relaxed) < BindlessCheckState::kMaxLogHits) {
        char line[512];
        const char* old_cls = matched.placed_owner ? "placed" : "shared";
        const bool have_new = new_det.valid && new_det.va == va;
        if (have_new) {
            std::snprintf(line, sizeof line,
                          "[gfx-check] slot70 evict-then-recreate thrash: va=0x%llx old_fm=%u new_fm=%u src=%s "
                          "evict_frame=%llu now_frame=%llu free_gen=%llu base_frame=%u->%u "
                          "old=%ux%um%u(fmt=%u,%s) new=%ux%um%u(fmt=%u,%s)\n",
                          static_cast<unsigned long long>(va), matched.first_mip, new_first_mip,
                          Image::eviction_source_name(matched.src), static_cast<unsigned long long>(matched.frame),
                          static_cast<unsigned long long>(now_frame), static_cast<unsigned long long>(free_gen),
                          matched.bound_frame, eff_bound_frame, matched.width, matched.height, matched.mip_levels,
                          matched.dxgi_format, old_cls, new_det.width, new_det.height, new_det.mip_levels,
                          new_det.dxgi_format, new_det.streaming ? "streamed" : "shared");
        } else {
            std::snprintf(line, sizeof line,
                          "[gfx-check] slot70 evict-then-recreate thrash: va=0x%llx old_fm=%u new_fm=%u src=%s "
                          "evict_frame=%llu now_frame=%llu free_gen=%llu base_frame=%u->%u\n",
                          static_cast<unsigned long long>(va), matched.first_mip, new_first_mip,
                          Image::eviction_source_name(matched.src), static_cast<unsigned long long>(matched.frame),
                          static_cast<unsigned long long>(now_frame), static_cast<unsigned long long>(free_gen),
                          matched.bound_frame, eff_bound_frame);
        }
        bindless_log_line(line, /*also_stderr=*/true);
    }
}

void VkDeviceContext::bindless_on_handle_release(const Image* img, uint32_t h) {
    if (!h || !bindless_check_enabled())
        return;
    const bool teardown = bindless_check_->teardown.load(std::memory_order_acquire);
    std::vector<uint64_t> live_dests;
    {
        std::lock_guard<std::mutex> lock(bindless_check_->mutex);
        auto hit = bindless_check_->h_to_dests.find(h);
        if (hit == bindless_check_->h_to_dests.end())
            return;
        std::vector<uint64_t> dests = std::move(hit->second);
        bindless_check_->h_to_dests.erase(hit);
        for (uint64_t dest : dests) {
            auto dit = bindless_check_->dest_to_h.find(dest);
            if (dit != bindless_check_->dest_to_h.end() && dit->second == h) {
                bindless_check_->dest_to_h.erase(dit);
                bindless_check_->dests.erase(dest);
            }
            if (teardown || !bindless_in_registered_heap_locked(dest))
                continue;
            HwDescriptorSlot slot{};
            if (!safe_read_descriptor_slot(dest, slot)) {
                bindless_check_->unreadable_dests.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (descriptor_slot_holds_handle(slot, h) && !bindless_is_slot_freed_locked(dest))
                live_dests.push_back(dest);
        }
        bindless_check_->tracked_dests.store(bindless_check_->dest_to_h.size(), std::memory_order_relaxed);
        bindless_check_->tracked_handles.store(bindless_check_->h_to_dests.size(), std::memory_order_relaxed);
    }
    if (live_dests.empty())
        return;
    const Image::EvictionSource src =
        img ? Image::EvictionSource(img->eviction_source.load(std::memory_order_relaxed)) : Image::EvictionSource::None;
    const Image::OverlapEvictKind ov_kind =
        (img && src == Image::EvictionSource::OverlapReplaced)
            ? Image::OverlapEvictKind(img->overlap_evict_kind.load(std::memory_order_relaxed))
            : Image::OverlapEvictKind::None;
    const size_t si = size_t(src) < BindlessCheckState::kEvictSrcCount ? size_t(src) : 0;
    const uint64_t frame = frame_number();
    const uint64_t img_id = img ? img->image_id : 0;
    const uint64_t va = img ? img->guest_va : 0;
    const uint64_t bytes = img ? img->guest_bytes : 0;
    const uint32_t fm = img ? img->first_mip : 0;
    const uint64_t by_va = img ? img->evicted_by_va : 0;
    const uint64_t by_bytes = img ? img->evicted_by_bytes : 0;
    const bool stop_mode = bindless_check_mode() == BindlessCheckMode::Stop;
    for (uint64_t dest : live_dests) {
        bindless_check_->stale_release.fetch_add(1, std::memory_order_relaxed);
        bindless_check_->stale_release_by_src[si].fetch_add(1, std::memory_order_relaxed);
        if (ov_kind == Image::OverlapEvictKind::SameVaReusedPool)
            bindless_check_->stale_overlap_same_va.fetch_add(1, std::memory_order_relaxed);
        else if (ov_kind == Image::OverlapEvictKind::RangeSweep)
            bindless_check_->stale_overlap_range.fetch_add(1, std::memory_order_relaxed);
        bindless_check_->last_hit_h.store(h, std::memory_order_relaxed);
        bindless_check_->last_hit_dest.store(dest, std::memory_order_relaxed);
        bindless_check_->last_hit_va.store(va, std::memory_order_relaxed);
        bindless_check_->last_hit_src.store(uint8_t(src), std::memory_order_relaxed);
        if (src == Image::EvictionSource::Unmap) {
            DIAG(gpu_bindless_stale_release_unmap,
                 "h=%u dest=0x%llx img=%llu va=0x%llx bytes=0x%llx fm=%u src=%s frame=%llu", h,
                 static_cast<unsigned long long>(dest), static_cast<unsigned long long>(img_id),
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), fm,
                 Image::eviction_source_name(src), static_cast<unsigned long long>(frame));
        } else if (src == Image::EvictionSource::OverlapReplaced && ov_kind != Image::OverlapEvictKind::None) {
            const char* sub = ov_kind == Image::OverlapEvictKind::SameVaReusedPool ? "same_va" : "range";
            DIAG(gpu_bindless_stale_release,
                 "h=%u dest=0x%llx img=%llu va=0x%llx bytes=0x%llx fm=%u src=OverlapReplaced overlap=%s "
                 "by_va=0x%llx by_bytes=0x%llx frame=%llu",
                 h, static_cast<unsigned long long>(dest), static_cast<unsigned long long>(img_id),
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), fm, sub,
                 static_cast<unsigned long long>(by_va), static_cast<unsigned long long>(by_bytes),
                 static_cast<unsigned long long>(frame));
        } else {
            DIAG(gpu_bindless_stale_release, "h=%u dest=0x%llx img=%llu va=0x%llx bytes=0x%llx fm=%u src=%s frame=%llu",
                 h, static_cast<unsigned long long>(dest), static_cast<unsigned long long>(img_id),
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), fm,
                 Image::eviction_source_name(src), static_cast<unsigned long long>(frame));
        }
        const uint32_t log_idx = bindless_check_->logged_stale_release.fetch_add(1, std::memory_order_relaxed);
        if (log_idx < BindlessCheckState::kMaxLogHits || stop_mode) {
            char detail[384];
            if (src == Image::EvictionSource::OverlapReplaced && ov_kind != Image::OverlapEvictKind::None) {
                const char* sub = ov_kind == Image::OverlapEvictKind::SameVaReusedPool ? "same_va" : "range";
                std::snprintf(detail, sizeof detail,
                              "stale bindless descriptor released while still live in guest heap: "
                              "h=%u dest=0x%llx img=#%llu va=0x%llx+0x%llx fm=%u "
                              "src=OverlapReplaced(%s by=0x%llx+0x%llx) frame=%llu",
                              h, static_cast<unsigned long long>(dest), static_cast<unsigned long long>(img_id),
                              static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), fm, sub,
                              static_cast<unsigned long long>(by_va), static_cast<unsigned long long>(by_bytes),
                              static_cast<unsigned long long>(frame));
            } else {
                std::snprintf(detail, sizeof detail,
                              "stale bindless descriptor released while still live in guest heap: "
                              "h=%u dest=0x%llx img=#%llu va=0x%llx+0x%llx fm=%u src=%s frame=%llu",
                              h, static_cast<unsigned long long>(dest), static_cast<unsigned long long>(img_id),
                              static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), fm,
                              Image::eviction_source_name(src), static_cast<unsigned long long>(frame));
            }
            char line[416];
            std::snprintf(line, sizeof line, "[gfx-check] %s\n", detail);
            bindless_log_line(line, /*also_stderr=*/true);
            if (stop_mode)
                stop_loudly(detail, 0);
        }
    }
}

VkDeviceContext::BindlessCheckStats VkDeviceContext::bindless_check_stats() const noexcept {
    BindlessCheckStats s{};
    s.stale_heap_evict_hits = bindless_check_->stale_evict.load(std::memory_order_relaxed);
    s.stale_heap_release_hits = bindless_check_->stale_release.load(std::memory_order_relaxed);
    s.stale_overlap_same_va = bindless_check_->stale_overlap_same_va.load(std::memory_order_relaxed);
    s.stale_overlap_range = bindless_check_->stale_overlap_range.load(std::memory_order_relaxed);
    s.base_still_mapped_evictions = bindless_check_->base_still_mapped.load(std::memory_order_relaxed);
    s.evict_recreate_thrash = bindless_check_->thrash.load(std::memory_order_relaxed);
    for (size_t i = 0; i < BindlessCheckState::kEvictSrcCount; ++i) {
        s.stale_heap_evict_by_src[i] = bindless_check_->stale_evict_by_src[i].load(std::memory_order_relaxed);
        s.stale_heap_release_by_src[i] = bindless_check_->stale_release_by_src[i].load(std::memory_order_relaxed);
        s.evict_recreate_thrash_by_src[i] = bindless_check_->thrash_by_src[i].load(std::memory_order_relaxed);
    }
    s.tracked_dests = bindless_check_->tracked_dests.load(std::memory_order_relaxed);
    s.tracked_handles = bindless_check_->tracked_handles.load(std::memory_order_relaxed);
    s.dest_cap_overflows = bindless_check_->dest_cap_overflows.load(std::memory_order_relaxed);
    s.unreadable_dests = bindless_check_->unreadable_dests.load(std::memory_order_relaxed);
    s.recent_eviction_capacity = bindless_check_->recent_evict_cap.load(std::memory_order_relaxed);
    s.last_hit_h = bindless_check_->last_hit_h.load(std::memory_order_relaxed);
    s.last_hit_dest = bindless_check_->last_hit_dest.load(std::memory_order_relaxed);
    s.last_hit_va = bindless_check_->last_hit_va.load(std::memory_order_relaxed);
    s.last_hit_src = bindless_check_->last_hit_src.load(std::memory_order_relaxed);
    return s;
}

std::string VkDeviceContext::format_bindless_check_summary() const {
    const BindlessCheckStats s = bindless_check_stats();
    using S = Image::EvictionSource;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "[gfx-check] bindless summary: stale_release=%llu (unmap=%llu overlap=%llu[same_va=%llu,range=%llu] "
                  "mip_free=%llu rel_sub=%llu placed=%llu inplace=%llu none=%llu) stale_evict=%llu "
                  "base_mapped_evict=%llu thrash=%llu tracked=%llu/%llu unreadable=%llu\n",
                  static_cast<unsigned long long>(s.stale_heap_release_hits),
                  static_cast<unsigned long long>(s.stale_heap_release_by_src[size_t(S::Unmap)]),
                  static_cast<unsigned long long>(s.stale_heap_release_by_src[size_t(S::OverlapReplaced)]),
                  static_cast<unsigned long long>(s.stale_overlap_same_va),
                  static_cast<unsigned long long>(s.stale_overlap_range),
                  static_cast<unsigned long long>(s.stale_heap_release_by_src[size_t(S::FreeMipBlock)]),
                  static_cast<unsigned long long>(s.stale_heap_release_by_src[size_t(S::ReleaseSubpages)]),
                  static_cast<unsigned long long>(s.stale_heap_release_by_src[size_t(S::PlacedDetach)]),
                  static_cast<unsigned long long>(s.stale_heap_release_by_src[size_t(S::InPlace)]),
                  static_cast<unsigned long long>(s.stale_heap_release_by_src[size_t(S::None)]),
                  static_cast<unsigned long long>(s.stale_heap_evict_hits),
                  static_cast<unsigned long long>(s.base_still_mapped_evictions),
                  static_cast<unsigned long long>(s.evict_recreate_thrash),
                  static_cast<unsigned long long>(s.tracked_dests), static_cast<unsigned long long>(s.tracked_handles),
                  static_cast<unsigned long long>(s.unreadable_dests));
    return std::string(buf);
}

void VkDeviceContext::report_bindless_check_summary_once() noexcept {
    if (!bindless_check_enabled())
        return;
    if (bindless_check_->summary_reported.exchange(true, std::memory_order_acq_rel))
        return;
    const std::string line = format_bindless_check_summary();
    bindless_log_line(line.c_str(), /*also_stderr=*/true);
    char qs[512];
    DIAG_ALWAYS(gpu_bindless_check, "phase=summary text=%s", diag::quote(qs, sizeof qs, line.c_str()));
    const BindlessCheckStats s = bindless_check_stats();
    if (s.stale_heap_evict_hits || s.evict_recreate_thrash) {
        using S = Image::EvictionSource;
        char detail[512];
        std::snprintf(detail, sizeof detail,
                      "[gfx-check] bindless churn detail: stale_evict(unmap=%llu overlap=%llu mip_free=%llu "
                      "rel_sub=%llu placed=%llu inplace=%llu none=%llu) thrash(unmap=%llu overlap=%llu "
                      "mip_free=%llu rel_sub=%llu placed=%llu inplace=%llu none=%llu)\n",
                      static_cast<unsigned long long>(s.stale_heap_evict_by_src[size_t(S::Unmap)]),
                      static_cast<unsigned long long>(s.stale_heap_evict_by_src[size_t(S::OverlapReplaced)]),
                      static_cast<unsigned long long>(s.stale_heap_evict_by_src[size_t(S::FreeMipBlock)]),
                      static_cast<unsigned long long>(s.stale_heap_evict_by_src[size_t(S::ReleaseSubpages)]),
                      static_cast<unsigned long long>(s.stale_heap_evict_by_src[size_t(S::PlacedDetach)]),
                      static_cast<unsigned long long>(s.stale_heap_evict_by_src[size_t(S::InPlace)]),
                      static_cast<unsigned long long>(s.stale_heap_evict_by_src[size_t(S::None)]),
                      static_cast<unsigned long long>(s.evict_recreate_thrash_by_src[size_t(S::Unmap)]),
                      static_cast<unsigned long long>(s.evict_recreate_thrash_by_src[size_t(S::OverlapReplaced)]),
                      static_cast<unsigned long long>(s.evict_recreate_thrash_by_src[size_t(S::FreeMipBlock)]),
                      static_cast<unsigned long long>(s.evict_recreate_thrash_by_src[size_t(S::ReleaseSubpages)]),
                      static_cast<unsigned long long>(s.evict_recreate_thrash_by_src[size_t(S::PlacedDetach)]),
                      static_cast<unsigned long long>(s.evict_recreate_thrash_by_src[size_t(S::InPlace)]),
                      static_cast<unsigned long long>(s.evict_recreate_thrash_by_src[size_t(S::None)]));
        bindless_log_line(detail, /*also_stderr=*/true);
        char qd[512];
        DIAG_ALWAYS(gpu_bindless_check, "phase=churn text=%s", diag::quote(qd, sizeof qd, detail));
    }
}

void VkDeviceContext::set_bindless_check_mode_for_test(BindlessCheckMode mode) {
    bindless_check_mode_.store(uint8_t(mode), std::memory_order_release);
}

void VkDeviceContext::reset_bindless_check_for_test() {
    {
        std::lock_guard<std::mutex> lock(bindless_check_->mutex);
        std::unordered_map<uint64_t, uint32_t>().swap(bindless_check_->dest_to_h);
        std::unordered_map<uint32_t, std::vector<uint64_t>>().swap(bindless_check_->h_to_dests);
        std::unordered_set<uint64_t>().swap(bindless_check_->freed_persistent_slots);
        std::vector<vk_detail::RecentSlot70Eviction>().swap(bindless_check_->recent_evictions);
        bindless_check_->dests.clear();
        bindless_check_->recent_next = 0;
    }
    bindless_check_->summary_reported.store(false, std::memory_order_relaxed);
    bindless_check_->stale_evict.store(0, std::memory_order_relaxed);
    bindless_check_->stale_release.store(0, std::memory_order_relaxed);
    bindless_check_->stale_overlap_same_va.store(0, std::memory_order_relaxed);
    bindless_check_->stale_overlap_range.store(0, std::memory_order_relaxed);
    bindless_check_->base_still_mapped.store(0, std::memory_order_relaxed);
    bindless_check_->thrash.store(0, std::memory_order_relaxed);
    for (size_t i = 0; i < BindlessCheckState::kEvictSrcCount; ++i) {
        bindless_check_->stale_evict_by_src[i].store(0, std::memory_order_relaxed);
        bindless_check_->stale_release_by_src[i].store(0, std::memory_order_relaxed);
        bindless_check_->thrash_by_src[i].store(0, std::memory_order_relaxed);
    }
    bindless_check_->tracked_dests.store(0, std::memory_order_relaxed);
    bindless_check_->tracked_handles.store(0, std::memory_order_relaxed);
    bindless_check_->dest_cap_overflows.store(0, std::memory_order_relaxed);
    bindless_check_->unreadable_dests.store(0, std::memory_order_relaxed);
    bindless_check_->recent_evict_cap.store(0, std::memory_order_relaxed);
    bindless_check_->logged_stale_release.store(0, std::memory_order_relaxed);
    bindless_check_->logged_base_mapped.store(0, std::memory_order_relaxed);
    bindless_check_->logged_thrash.store(0, std::memory_order_relaxed);
    bindless_check_->last_hit_h.store(0, std::memory_order_relaxed);
    bindless_check_->last_hit_dest.store(0, std::memory_order_relaxed);
    bindless_check_->last_hit_va.store(0, std::memory_order_relaxed);
    bindless_check_->last_hit_src.store(0, std::memory_order_relaxed);
}

// Safely reads `bytes` from guest VA `guest_va` without crashing on PROT_NONE or unmapped pages (used by diagnostic
// bindless descriptor checks and crash dumps — never on production lowering paths).
bool safe_read_guest_bytes(uint64_t guest_va, void* dst, size_t bytes, int* out_errno) noexcept {
    if (out_errno)
        *out_errno = 0;
    if (!guest_va || !dst || bytes == 0) {
        if (out_errno)
            *out_errno = EINVAL;
        return false;
    }
#ifndef __linux__
    if (os::read_memory(guest_va, dst, bytes))
        return true;
    if (out_errno)
        *out_errno = EFAULT;
    return false;
#else
    iovec local{dst, bytes};
    iovec remote{reinterpret_cast<void*>(guest_va), bytes};
    const ssize_t vm_n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
    if (vm_n == static_cast<ssize_t>(bytes))
        return true;
    const int vm_errno = (vm_n >= 0) ? EFAULT : errno;
    if (vm_errno != EFAULT) {
        if (out_errno)
            *out_errno = vm_errno;
        return false;
    }
    struct SafeReadPipe {
        int fds[2]{-1, -1};
        SafeReadPipe() noexcept { open(); }
        ~SafeReadPipe() noexcept { reset(); }
        void open() noexcept {
            if (fds[0] < 0 || fds[1] < 0) {
                reset();
                if (::pipe2(fds, O_CLOEXEC | O_NONBLOCK) != 0)
                    fds[0] = fds[1] = -1;
            }
        }
        void reset() noexcept {
            if (fds[0] >= 0) {
                ::close(fds[0]);
                fds[0] = -1;
            }
            if (fds[1] >= 0) {
                ::close(fds[1]);
                fds[1] = -1;
            }
        }
    };
    thread_local SafeReadPipe pipe_pair;
    pipe_pair.open();
    if (pipe_pair.fds[0] < 0 || pipe_pair.fds[1] < 0) {
        if (out_errno)
            *out_errno = vm_errno;
        return false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min<size_t>(bytes - done, 4096u);
        ssize_t wn = -1;
        do {
            wn = ::write(pipe_pair.fds[1], reinterpret_cast<const void*>(guest_va + done), chunk);
        } while (wn < 0 && errno == EINTR);
        if (wn != static_cast<ssize_t>(chunk)) {
            const int err = (wn < 0) ? errno : EFAULT;
            if (out_errno)
                *out_errno = err;
            if (wn > 0 || err != EFAULT)
                pipe_pair.reset();
            return false;
        }
        size_t got = 0;
        while (got < chunk) {
            const ssize_t rn = ::read(pipe_pair.fds[0], out + done + got, chunk - got);
            if (rn < 0) {
                if (errno == EINTR)
                    continue;
                if (out_errno)
                    *out_errno = errno;
                pipe_pair.reset();
                return false;
            }
            if (rn == 0) {
                if (out_errno)
                    *out_errno = EIO;
                pipe_pair.reset();
                return false;
            }
            got += static_cast<size_t>(rn);
        }
        done += chunk;
    }
    return true;
#endif
}

} // namespace host::gfx
