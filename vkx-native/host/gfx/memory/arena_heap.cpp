#include "gfx/memory/arena_heap.h"

#include "diag/diag.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/memory/rebar_prefault.h"
#include "loader/import_registry.h"
#include "os/self.h"
#include "os/thread.h"
#ifdef __linux__
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cinttypes>
#include <compare>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace host::gfx::memory {

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

// Step-down slabs share the class with full-size slabs. Compare fill fractions, not bytes, so
// e.g. a 3/4 MiB slab wins over an 8/32 MiB one. Pooled slabs are at most 64 MiB.
std::strong_ordering slab_priority(const ArenaHeap::Block& a, const ArenaHeap::Block& b) noexcept {
    if (a.is_sysmem != b.is_sysmem)
        return b.is_sysmem <=> a.is_sysmem;
    const bool occupied_a = a.used || a.pending_free_count, occupied_b = b.used || b.pending_free_count;
    if (occupied_a != occupied_b)
        return occupied_a <=> occupied_b;
    if (auto density = (a.used * b.capacity) <=> (b.used * a.capacity); density != 0)
        return density;
    return b.capacity <=> a.capacity;
}

inline void update_peak(std::atomic<uint64_t>& peak, uint64_t val) noexcept {
    uint64_t cur = peak.load(std::memory_order_relaxed);
    while (val > cur && !peak.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}

inline void wc_store_fence() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

// Compute the 16-bit mask of 4 KiB subpages within 64 KiB page `page_base` overlapped by [lo, hi).
inline uint16_t subpage_mask_for(uint64_t page_base, uint64_t lo, uint64_t hi) noexcept {
    const uint64_t p_lo = std::max(page_base, lo);
    const uint64_t p_hi = std::min(page_base + ArenaHeap::kPageBytes, hi);
    if (p_lo >= p_hi)
        return 0;
    const uint32_t s0 = static_cast<uint32_t>((p_lo - page_base) / ArenaHeap::kSubBytes);
    const uint32_t s1 = static_cast<uint32_t>((p_hi - page_base - 1) / ArenaHeap::kSubBytes);
    uint16_t mask = 0;
    for (uint32_t s = s0; s <= s1; ++s)
        mask |= static_cast<uint16_t>(1u << s);
    return mask;
}

} // namespace

ArenaHeap::Block::~Block() {
    if (mapped && memory && device) {
        vkUnmapMemory(device, memory);
        mapped = nullptr;
    }
    if (memory && card) {
        if (sync_free) {
            if (buffer && device) {
                vkDestroyBuffer(device, buffer, nullptr);
                buffer = VK_NULL_HANDLE;
            }
            card->free(memory);
        } else {
            card->free_async(memory, buffer);
            buffer = VK_NULL_HANDLE;
        }
        memory = VK_NULL_HANDLE;
    } else if (buffer && device) {
        vkDestroyBuffer(device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
    }
}

ArenaHeap::CommitPin::~CommitPin() {
    release();
}

void ArenaHeap::CommitPin::release() noexcept {
    work.clear();
    heap = nullptr;
}

ArenaHeap::~ArenaHeap() {
    shutdown();
}

void ArenaHeap::initialize(const Config& cfg) {
    shutdown();
    host::os::CheckedLockGuard lk(mu_);
    cfg_ = cfg;
    next_block_id_ = 1;
    retired_ = std::make_shared<RetiredQueue>();
    retired_busy_.clear();
    aliases_.clear();
    publish_fast_aliases_locked();
    for (auto& v : class_blocks_)
        v.clear();
    dedicated_blocks_.clear();
    block_by_id_.clear();
    chunks_.clear();
    op2_frame_backings_.clear();
    pending_gpu_writes_.clear();
    pending_gpu_write_count_.store(0, std::memory_order_relaxed);
    next_live_token_.store(1, std::memory_order_release);
    next_write_seq_ = 1;
    published_write_seq_.store(0, std::memory_order_relaxed);
    last_enqueued_write_seq_.store(0, std::memory_order_relaxed);
    stage_overwrites_.store(cfg.stage_overwrites, std::memory_order_release);
    device_index_clear_locked();

    stat_blocks_.store(0, std::memory_order_relaxed);
    stat_block_bytes_.store(0, std::memory_order_relaxed);
    stat_sysmem_block_bytes_.store(0, std::memory_order_relaxed);
    stat_live_chunks_.store(0, std::memory_order_relaxed);
    stat_live_bytes_.store(0, std::memory_order_relaxed);
    stat_peak_live_bytes_.store(0, std::memory_order_relaxed);
    stat_pending_free_chunks_.store(0, std::memory_order_relaxed);
    stat_pending_free_bytes_.store(0, std::memory_order_relaxed);
    stat_commit_calls_.store(0, std::memory_order_relaxed);
    stat_commit_bytes_.store(0, std::memory_order_relaxed);
    stat_commit_gpu_staged_writes_.store(0, std::memory_order_relaxed);
    stat_commit_gpu_staged_bytes_.store(0, std::memory_order_relaxed);
    stat_device_free_bytes_.store(0, std::memory_order_relaxed);
    stat_bvh_skipped_chunks_.store(0, std::memory_order_relaxed);
    stat_bvh_skipped_bytes_.store(0, std::memory_order_relaxed);
    stat_vk_allocs_.store(0, std::memory_order_relaxed);
    stat_vk_frees_.store(0, std::memory_order_relaxed);
    stat_pregrow_bg_allocs_.store(0, std::memory_order_relaxed);
    fail_next_alloc_for_test_.store(0, std::memory_order_relaxed);
    pregrow_stop_.store(false, std::memory_order_release);
    empty_gen_.store(0, std::memory_order_release);
    initialized_ = true;
}

void ArenaHeap::shutdown() {
    stop_pregrow_worker();
    std::vector<std::shared_ptr<Block>> to_drop;
    std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> unmapped_diag;
    {
        host::os::CheckedUniqueLock lk(mu_);
        if (!initialized_)
            return;
        initialized_ = false;
        lk.wait(alloc_cv_, [&]() HOST_REQUIRES(mu_) { return active_offlock_allocs_ == 0; });
        if (retired_) {
            host::os::CheckedLockGuard rlk(retired_->mu);
            retired_->alive.store(false, std::memory_order_release);
            retired_->spans.clear();
        }
        retired_.reset();
        retired_busy_.clear();
        for (const auto& [va, ch] : chunks_) {
            if (ch.pin_alive)
                ch.pin_alive->store(false, std::memory_order_release);
            if (!ch.cpu_only && ch.device_address)
                unmapped_diag.emplace_back(ch.gpu_va, ch.bytes, ch.device_address);
        }
        pending_gpu_writes_.clear();
        pending_gpu_write_count_.store(0, std::memory_order_release);
        published_write_seq_.store(0, std::memory_order_release);
        last_enqueued_write_seq_.store(0, std::memory_order_release);
        stage_overwrites_.store(false, std::memory_order_release);
        chunks_.clear();
        op2_frame_backings_.clear();
        device_index_clear_locked();
        aliases_.clear();
        publish_fast_aliases_locked();
        for (auto& v : class_blocks_) {
            for (auto& b : v)
                to_drop.push_back(std::move(b));
            v.clear();
        }
        for (auto& b : dedicated_blocks_)
            to_drop.push_back(std::move(b));
        dedicated_blocks_.clear();
        block_by_id_.clear();
        stat_blocks_.store(0, std::memory_order_relaxed);
        stat_block_bytes_.store(0, std::memory_order_relaxed);
        stat_sysmem_block_bytes_.store(0, std::memory_order_relaxed);
        stat_live_chunks_.store(0, std::memory_order_relaxed);
        stat_live_bytes_.store(0, std::memory_order_relaxed);
        stat_pending_free_chunks_.store(0, std::memory_order_relaxed);
        stat_pending_free_bytes_.store(0, std::memory_order_relaxed);
        stat_device_free_bytes_.store(0, std::memory_order_relaxed);
    }
    if (cfg_.on_span_unmapped) {
        for (const auto& [va, bytes, bda] : unmapped_diag)
            cfg_.on_span_unmapped(va, bytes, bda);
    }
    stat_vk_frees_.fetch_add(to_drop.size(), std::memory_order_relaxed);
    to_drop.clear();
}

uint8_t ArenaHeap::size_class_for(uint64_t bytes) const noexcept {
    if (bytes <= kClass0MaxBytes)
        return 0;
    if (bytes <= kClass1MaxBytes)
        return 1;
    return 2;
}

uint64_t ArenaHeap::slab_bytes_for(uint8_t sc) const noexcept {
    if (cfg_.unified_memory) {
        switch (sc) {
        case 0:
            return 4ull << 20;
        case 1:
            return 8ull << 20;
        default:
            return 16ull << 20;
        }
    }
    switch (sc) {
    case 0:
        return 16ull << 20;
    case 1:
        return 32ull << 20;
    default:
        return 64ull << 20;
    }
}

const ArenaHeap::AliasRange* ArenaHeap::find_alias_locked(uint64_t& va) const noexcept {
    for (const AliasRange& a : aliases_) {
        if (va >= a.gpu_base && va < a.gpu_end)
            return &a;
        if (a.cpu_base && va >= a.cpu_base && va < a.cpu_end) {
            va = a.gpu_base + (va - a.cpu_base);
            return &a;
        }
    }
    return nullptr;
}

void ArenaHeap::publish_fast_aliases_locked() noexcept {
    const uint64_t s = alias_seq_.load(std::memory_order_relaxed);
    alias_seq_.store(s + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const size_t n = aliases_.size();
    if (n <= kMaxFastAliases) {
        uint64_t min_va = UINT64_MAX;
        uint64_t max_va = 0;
        for (size_t i = 0; i < n; ++i) {
            const AliasRange& a = aliases_[i];
            fast_aliases_[i].gpu_base.store(a.gpu_base, std::memory_order_relaxed);
            fast_aliases_[i].gpu_end.store(a.gpu_end, std::memory_order_relaxed);
            fast_aliases_[i].cpu_base.store(a.cpu_base, std::memory_order_relaxed);
            fast_aliases_[i].cpu_end.store(a.cpu_end, std::memory_order_relaxed);
            if (a.gpu_base < a.gpu_end) {
                if (a.gpu_base < min_va)
                    min_va = a.gpu_base;
                if (a.gpu_end > max_va)
                    max_va = a.gpu_end;
            }
            if (a.cpu_base < a.cpu_end) {
                if (a.cpu_base < min_va)
                    min_va = a.cpu_base;
                if (a.cpu_end > max_va)
                    max_va = a.cpu_end;
            }
        }
        fast_alias_min_va_.store(min_va, std::memory_order_relaxed);
        fast_alias_max_va_.store(max_va, std::memory_order_relaxed);
        fast_alias_count_.store(static_cast<uint32_t>(n), std::memory_order_relaxed);
    } else {
        fast_alias_min_va_.store(0, std::memory_order_relaxed);
        fast_alias_max_va_.store(UINT64_MAX, std::memory_order_relaxed);
        fast_alias_count_.store(static_cast<uint32_t>(kMaxFastAliases + 1), std::memory_order_relaxed);
    }
    alias_seq_.store(s + 2, std::memory_order_release);
}

void ArenaHeap::device_index_clear_locked() {
    host::os::CheckedExclusiveLock dlk(device_index_mu_);
    by_device_va_.clear();
    max_device_span_bytes_ = 0;
    op2_alias_chunks_ = 0;
    min_dev_va_.store(UINT64_MAX, std::memory_order_release);
    max_dev_va_.store(0, std::memory_order_release);
}

void ArenaHeap::device_index_insert_locked(uint64_t dev_va, uint64_t guest_va, uint64_t bytes, bool is_op2_alias) {
    if (!dev_va || !bytes)
        return;
    host::os::CheckedExclusiveLock dlk(device_index_mu_);
    auto [it, inserted] = by_device_va_.emplace(std::make_pair(dev_va, guest_va), bytes);
    if (!inserted)
        it->second = bytes;
    else if (is_op2_alias)
        ++op2_alias_chunks_;
    if (bytes > max_device_span_bytes_)
        max_device_span_bytes_ = bytes;
}

void ArenaHeap::device_index_erase_locked(uint64_t dev_va, uint64_t guest_va, bool is_op2_alias) {
    if (!dev_va)
        return;
    host::os::CheckedExclusiveLock dlk(device_index_mu_);
    if (by_device_va_.erase({dev_va, guest_va}) && is_op2_alias && op2_alias_chunks_ > 0)
        --op2_alias_chunks_;
}

uint64_t ArenaHeap::translate_to_gpu_va(uint64_t va) const noexcept {
    if (!may_touch_alias_lockfree(va, 1))
        return 0;
    host::os::CheckedLockGuard lk(mu_);
    if (!find_alias_locked(va))
        return 0;
    return va;
}

void ArenaHeap::add_alias_range(uint64_t gpu_base, uint64_t size, uint64_t cpu_base, RegionState* rs) {
    host::os::CheckedLockGuard lk(mu_);
    for (AliasRange& a : aliases_) {
        if (a.gpu_base == gpu_base) {
            a.gpu_end = gpu_base + size;
            a.cpu_base = cpu_base;
            a.cpu_end = cpu_base ? cpu_base + size : 0;
            a.rs = rs;
            publish_fast_aliases_locked();
            return;
        }
    }
    aliases_.push_back({gpu_base, gpu_base + size, cpu_base, cpu_base ? cpu_base + size : 0, rs});
    publish_fast_aliases_locked();
}

void ArenaHeap::remove_alias_range(uint64_t gpu_base) {
    std::vector<PendingRetire> retires;
    uint64_t lo = 0, hi = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        for (auto it = aliases_.begin(); it != aliases_.end(); ++it) {
            if (it->gpu_base == gpu_base) {
                lo = it->gpu_base;
                hi = it->gpu_end;
                aliases_.erase(it);
                break;
            }
        }
        publish_fast_aliases_locked();
        if (lo < hi)
            remove_overlapping_locked(lo, hi, /*skip_placed=*/false, retires);
    }
    dispatch_retires_unlocked(retires);
}

void ArenaHeap::insert_free_locked(Block* b, uint64_t offset, uint64_t size) {
    if (!size)
        return;
    b->free_by_off.emplace(offset, size);
    b->by_size.emplace(size, offset);
    if (!b->is_sysmem)
        stat_device_free_bytes_.fetch_add(size, std::memory_order_relaxed);
}

void ArenaHeap::erase_free_locked(Block* b, std::map<uint64_t, uint64_t>::iterator it) {
    const uint64_t sz = it->second;
    b->by_size.erase({sz, it->first});
    b->free_by_off.erase(it);
    if (!b->is_sysmem && sz) {
        const uint64_t cur = stat_device_free_bytes_.load(std::memory_order_relaxed);
        stat_device_free_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
    }
}

void ArenaHeap::release_block_free_locked(Block* b) {
    if (!b || b->is_sysmem)
        return;
    uint64_t rem = 0;
    for (const auto& [off, sz] : b->free_by_off) {
        (void)off;
        rem += sz;
    }
    if (rem) {
        const uint64_t cur = stat_device_free_bytes_.load(std::memory_order_relaxed);
        stat_device_free_bytes_.store(cur > rem ? cur - rem : 0, std::memory_order_relaxed);
    }
    b->free_by_off.clear();
    b->by_size.clear();
    b->largest_free = 0;
}

void ArenaHeap::enqueue_pending_gpu_write_locked(PendingGpuWrite&& pw) {
    if (!pw.pin.block || !pw.len) {
        pw.release();
        return;
    }
    const uint64_t pw_len = pw.len;
    const uint64_t seq = next_write_seq_++;
    pw.commit_seq = seq;
    const uint64_t sealed_cutoff = last_enqueued_write_seq_.load(std::memory_order_relaxed);
    // O(1) back-to-back containment coalescing (e.g. sub_14066d9f0 +0x3c 2B immediately followed by
    // fwEntityBatch_MarkInstanceBoundsDirty +0x00 64B on the same record): supersede the covered prior write ONLY
    // when both writes belong to the SAME visibility epoch (no Execute between them) AND share the exact same
    // owning chunk lifetime identity (`live_token`, so distinct op-2 aliases never coalesce into each other).
    if (!pending_gpu_writes_.empty()) {
        PendingGpuWrite& prev = pending_gpu_writes_.back();
        if (prev.commit_seq > sealed_cutoff && prev.live_token != 0 && prev.live_token == pw.live_token &&
            prev.pin.block == pw.pin.block && prev.offset >= pw.offset && prev.offset - pw.offset <= pw.len &&
            prev.len <= pw.len - (prev.offset - pw.offset)) {
            prev = std::move(pw);
            published_write_seq_.store(seq, std::memory_order_release);
            stat_commit_gpu_staged_writes_.fetch_add(1, std::memory_order_relaxed);
            stat_commit_gpu_staged_bytes_.fetch_add(pw_len, std::memory_order_relaxed);
            return;
        }
    }
    pending_gpu_writes_.push_back(std::move(pw));
    pending_gpu_write_count_.store(static_cast<uint32_t>(pending_gpu_writes_.size()), std::memory_order_release);
    published_write_seq_.store(seq, std::memory_order_release);
    stat_commit_gpu_staged_writes_.fetch_add(1, std::memory_order_relaxed);
    stat_commit_gpu_staged_bytes_.fetch_add(pw_len, std::memory_order_relaxed);
}

void ArenaHeap::cancel_unsubmitted_gpu_writes_locked(uint64_t live_token, uint64_t blk_lo, uint64_t blk_hi) {
    if (pending_gpu_writes_.empty() || !live_token || blk_lo >= blk_hi)
        return;
    const uint64_t sealed_cutoff = last_enqueued_write_seq_.load(std::memory_order_relaxed);
    // Never cancel writes at or below `sealed_cutoff`: an already-enqueued Execute may still depend on them, and
    // their backing range stays pinned by their `BlockRangePin` until drained and retired on the GPU.
    auto it = std::remove_if(pending_gpu_writes_.begin(), pending_gpu_writes_.end(), [&](PendingGpuWrite& w) {
        if (w.commit_seq <= sealed_cutoff || w.live_token != live_token)
            return false;
        const uint64_t w_lo = w.offset;
        const uint64_t w_hi = w.offset + w.len;
        return w_lo < blk_hi && w_hi > blk_lo;
    });
    if (it != pending_gpu_writes_.end()) {
        pending_gpu_writes_.erase(it, pending_gpu_writes_.end());
        pending_gpu_write_count_.store(static_cast<uint32_t>(pending_gpu_writes_.size()), std::memory_order_release);
    }
}

void ArenaHeap::refresh_largest_free_locked(Block* b) {
    b->largest_free = b->by_size.empty() ? 0 : b->by_size.rbegin()->first;
}

void ArenaHeap::return_span_locked(Block* b, uint64_t offset, uint64_t bytes) {
    if (!b || !bytes)
        return;
    const uint64_t returned_bytes = bytes;
    auto next = b->free_by_off.lower_bound(offset);
    if (next != b->free_by_off.end() && offset + bytes == next->first) {
        bytes += next->second;
        auto to_erase = next++;
        erase_free_locked(b, to_erase);
    }
    if (next != b->free_by_off.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == offset) {
            offset = prev->first;
            bytes += prev->second;
            erase_free_locked(b, prev);
        }
    }
    insert_free_locked(b, offset, bytes);
    if (b->used >= returned_bytes)
        b->used -= returned_bytes;
    else
        b->used = 0;
    refresh_largest_free_locked(b);
}

std::shared_ptr<ArenaHeap::Block> ArenaHeap::create_block_unlocked(uint8_t sc, uint64_t capacity, bool dedicated,
                                                                   AllocPolicy policy, VkResult* out_primary_result,
                                                                   VkResult sysmem_reason_result) {
    if (out_primary_result)
        *out_primary_result = VK_SUCCESS;
    if (!cfg_.device || !cfg_.card || cfg_.mem_type == UINT32_MAX || !capacity)
        return nullptr;

    VkBuffer buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = capacity;
    bi.usage = cfg_.usage;
    cfg_.card->share_between_queues(bi);
    if (vkCreateBuffer(cfg_.device, &bi, nullptr, &buf) != VK_SUCCESS)
        return nullptr;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(cfg_.device, buf, &req);
    const bool sysmem_only = cfg_.host_only || policy == AllocPolicy::SysmemOnly;
    const uint32_t initial_mem_type = sysmem_only ? cfg_.fallback_mem_type : cfg_.mem_type;
    if (initial_mem_type == UINT32_MAX || !(req.memoryTypeBits & (1u << initial_mem_type))) {
        vkDestroyBuffer(cfg_.device, buf, nullptr);
        return nullptr;
    }

    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.allocationSize = std::max<uint64_t>(req.size, capacity);
    ai.memoryTypeIndex = initial_mem_type;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    bool block_coherent = sysmem_only ? cfg_.fallback_host_coherent : cfg_.host_coherent;
    bool block_sysmem = sysmem_only;
    // A video-memory block that would take usage into the share kept free for the driver is not asked for (issue
    // 31): VramThenSysmem spills below, the pooled policies return kKeptDriverReserve so the caller spills.
    // OptionalVram already keeps its headroom under the same budget.
    const bool can_spill = cfg_.fallback_mem_type != UINT32_MAX && (req.memoryTypeBits & (1u << cfg_.fallback_mem_type));
    const bool keep_reserve = !sysmem_only && policy != AllocPolicy::OptionalVram && can_spill &&
                              cfg_.card->crosses_driver_reserve(initial_mem_type, ai.allocationSize);
    if (keep_reserve && policy != AllocPolicy::VramThenSysmem) {
        if (out_primary_result)
            *out_primary_result = kKeptDriverReserve;
        vkDestroyBuffer(cfg_.device, buf, nullptr);
        return nullptr;
    }
    // A pressure snapshot alone doesn't account for image refills racing us or driver padding in req.size.
    VkResult alloc_r = keep_reserve ? kKeptDriverReserve
                       : !sysmem_only && policy == AllocPolicy::OptionalVram
                           ? cfg_.card->allocate_optional(MemClass::Pages, ai, &mem)
                           : cfg_.card->allocate(sysmem_only ? MemClass::SysMem : MemClass::Pages, ai, &mem);
    if (sysmem_only) {
        if (alloc_r == VK_SUCCESS) {
            if (!cfg_.host_only)
                DIAG(gfx_vram_fallback, "va=0x0 bytes=%" PRIu64 " reason=%s vk_result=%d", capacity,
                     sysmem_reason_result == kKeptDriverReserve ? "arena_heap_driver_reserve" : "arena_heap_rebar_oom",
                     sysmem_reason_result == kKeptDriverReserve ? 0 : int(sysmem_reason_result));
        } else {
            vkDestroyBuffer(cfg_.device, buf, nullptr);
            return nullptr;
        }
    } else if (alloc_r != VK_SUCCESS) {
        if (!keep_reserve && (policy == AllocPolicy::PooledVram || policy == AllocPolicy::VramThenSysmem)) {
            // Reclaim any warm empty slabs synchronously before retrying device-local ReBAR on OOM.
            std::vector<std::shared_ptr<Block>> oom_dropped;
            {
                host::os::CheckedLockGuard oom_lk(mu_);
                if (initialized_)
                    drain_retired_locked(/*release_all_empty=*/true, &oom_dropped);
            }
            for (auto& b : oom_dropped)
                b->sync_free = true;
            oom_dropped.clear();
            alloc_r = cfg_.card->allocate(MemClass::Pages, ai, &mem);
        }
        if (out_primary_result)
            *out_primary_result = alloc_r;
        if (alloc_r != VK_SUCCESS && policy == AllocPolicy::VramThenSysmem && cfg_.fallback_mem_type != UINT32_MAX &&
            (req.memoryTypeBits & (1u << cfg_.fallback_mem_type))) {
            const VkResult primary_r = alloc_r;
            ai.memoryTypeIndex = cfg_.fallback_mem_type;
            alloc_r = cfg_.card->allocate(MemClass::SysMem, ai, &mem);
            if (alloc_r == VK_SUCCESS) {
                block_coherent = cfg_.fallback_host_coherent;
                block_sysmem = true;
                DIAG(gfx_vram_fallback, "va=0x0 bytes=%" PRIu64 " reason=%s vk_result=%d", capacity,
                     keep_reserve ? "arena_heap_driver_reserve" : "arena_heap_rebar_oom",
                     keep_reserve ? 0 : int(primary_r));
            }
        }
        if (alloc_r != VK_SUCCESS) {
            vkDestroyBuffer(cfg_.device, buf, nullptr);
            return nullptr;
        }
    }
    if (vkBindBufferMemory(cfg_.device, buf, mem, 0) != VK_SUCCESS) {
        vkDestroyBuffer(cfg_.device, buf, nullptr);
        cfg_.card->free(mem);
        return nullptr;
    }
    void* mapped = nullptr;
    if (vkMapMemory(cfg_.device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS || !mapped) {
        vkDestroyBuffer(cfg_.device, buf, nullptr);
        cfg_.card->free(mem);
        return nullptr;
    }

    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = buf;
    const uint64_t bda = vkGetBufferDeviceAddress(cfg_.device, &da);

    auto blk = std::make_shared<Block>();
    blk->device = cfg_.device;
    blk->card = cfg_.card;
    blk->buffer = buf;
    blk->memory = mem;
    blk->base_device_address = bda;
    blk->mapped = static_cast<uint8_t*>(mapped);
    blk->capacity = capacity;
    blk->used = 0;
    blk->size_class = sc;
    blk->dedicated = dedicated;
    blk->host_coherent = block_coherent;
    blk->is_sysmem = block_sysmem;
    return blk;
}

void ArenaHeap::install_block_locked(const std::shared_ptr<Block>& blk) {
    blk->id = next_block_id_++;
    insert_free_locked(blk.get(), 0, blk->capacity);
    refresh_largest_free_locked(blk.get());

    if (blk->dedicated)
        dedicated_blocks_.push_back(blk);
    else
        class_blocks_[blk->size_class].push_back(blk);
    block_by_id_.emplace(blk->id, blk.get());

    if (blk->base_device_address) {
        const uint64_t cur_min = min_dev_va_.load(std::memory_order_relaxed);
        if (blk->base_device_address < cur_min)
            min_dev_va_.store(blk->base_device_address, std::memory_order_release);
        const uint64_t end_bda = blk->base_device_address + blk->capacity;
        const uint64_t cur_max = max_dev_va_.load(std::memory_order_relaxed);
        if (end_bda > cur_max)
            max_dev_va_.store(end_bda, std::memory_order_release);
    }

    stat_blocks_.fetch_add(1, std::memory_order_relaxed);
    stat_block_bytes_.fetch_add(blk->capacity, std::memory_order_relaxed);
    if (blk->is_sysmem)
        stat_sysmem_block_bytes_.fetch_add(blk->capacity, std::memory_order_relaxed);
    stat_vk_allocs_.fetch_add(1, std::memory_order_relaxed);
}

std::shared_ptr<ArenaHeap::Block> ArenaHeap::allocate_block_unlocked(uint8_t sc, uint64_t capacity, bool dedicated,
                                                                     AllocPolicy policy, VkResult* out_primary_result,
                                                                     VkResult sysmem_reason_result) {
    if (!initialized_ || !cfg_.device || !cfg_.card || cfg_.mem_type == UINT32_MAX || !capacity) {
        if (out_primary_result)
            *out_primary_result = VK_SUCCESS;
        return nullptr;
    }
    ++active_offlock_allocs_;
    mu_.unlock();
    std::shared_ptr<Block> blk;
    const uint64_t minimum = capacity;
    try {
        if (policy == AllocPolicy::PooledVram) {
            capacity = std::max(slab_bytes_for(sc), minimum);
            if (capacity > minimum && cfg_.card->pressure_level_hint() >= 2) {
                // Leave CardMemory's trigger margin intact where possible. Unlike an optional pre-grow,
                // this placement must still try its minimum pooled allocation even with no room to spare.
                const auto ps = cfg_.card->pressure_state();
                if (ps.valid) {
                    const uint64_t margin = std::min<uint64_t>(256ull << 20, ps.budget / 8);
                    const uint64_t room = ps.under_pressure || ps.available_bytes <= margin
                                              ? 0
                                              : ps.available_bytes - margin;
                    const uint64_t preferred = std::min(room & ~(kPageBytes - 1), capacity);
                    // Other allocators can spend the same headroom between sampling and vkAllocateMemory.
                    // Reserve the larger size atomically; on denial only the minimum may drain and retry.
                    if (preferred > minimum)
                        blk = create_block_unlocked(sc, preferred, false, AllocPolicy::OptionalVram);
                    capacity = minimum;
                }
            }
        }
        if (!blk)
            blk = create_block_unlocked(sc, capacity, dedicated, policy, out_primary_result, sysmem_reason_result);
    } catch (...) {
        mu_.lock();
        if (--active_offlock_allocs_ == 0)
            alloc_cv_.notify_all();
        throw;
    }
    // A block grown for a placement: its first span, [0, minimum), is copied into on this thread as soon as we
    // return, so read that much in here, still off mu_ (the rest goes to the grow worker once installed). Even on the
    // placing thread this is the cheaper order: 64 MiB copied downward into fresh RX 9070 XT memory takes 16,384
    // faults and 37 ms, read in first 1,024 faults and 2.8 ms plus a 5 ms copy; an upward copy loses about 1 ms
    // (rebar_prefault.cpp).
    const bool prefault = blk && cfg_.prefault && !blk->is_sysmem && blk->mapped;
    if (prefault)
        (void)prefault_mapping(blk->mapped, std::min(minimum, blk->capacity));
    mu_.lock();
    if (!blk) {
        if (--active_offlock_allocs_ == 0)
            alloc_cv_.notify_all();
        if (initialized_ && policy == AllocPolicy::PooledVram && minimum < capacity)
            return allocate_block_unlocked(sc, minimum, false, AllocPolicy::VramOnlyNoDrain, out_primary_result);
        return nullptr;
    }
    if (!initialized_) {
        blk->sync_free = true;
        mu_.unlock();
        blk.reset();
        mu_.lock();
        if (--active_offlock_allocs_ == 0)
            alloc_cv_.notify_all();
        return nullptr;
    }
    install_block_locked(blk);
    if (--active_offlock_allocs_ == 0)
        alloc_cv_.notify_all();
    // minimum is whole 64 KiB pages, so the walk above ended on a window boundary and the rest starts unmapped.
    if (prefault && blk->capacity > minimum && initialized_)
        request_prefault_async(blk, minimum, blk->capacity - minimum);
    return blk;
}

void ArenaHeap::maybe_request_pregrow_locked(uint8_t sc) {
    if (cfg_.host_only || sc >= kSizeClasses || !initialized_ || pregrow_stop_.load(std::memory_order_acquire))
        return;
    if (!cfg_.card || cfg_.card->under_pressure_hint() || cfg_.card->pressure_level_hint() != 0)
        return;
    const uint64_t slab_cap = slab_bytes_for(sc);
    uint64_t total_free = 0;
    for (const auto& blk : class_blocks_[sc]) {
        if (blk->is_sysmem)
            continue;
        if (blk->used == 0 && blk->pending_free_count == 0)
            return; // already have a warm empty device-local slab
        total_free += (blk->capacity > blk->used) ? (blk->capacity - blk->used) : 0;
    }
    // Trigger background pre-grow once class free headroom drops below 25% of one slab (>=75% full).
    if (total_free >= slab_cap / 4)
        return;
    const uint64_t gen = empty_gen_.load(std::memory_order_acquire);
    request_pregrow_async(sc, gen);
}

void ArenaHeap::request_pregrow_async(uint8_t sc, uint64_t gen) {
    const uint8_t bit = static_cast<uint8_t>(1u << sc);
    host::os::CheckedLockGuard plk(pregrow_mu_);
    if (pregrow_stop_.load(std::memory_order_acquire))
        return;
    if ((pregrow_queued_mask_ & bit) || ((pregrow_inflight_mask_ & bit) && pregrow_gen_[sc] == gen))
        return;
    start_pregrow_worker_locked();
    pregrow_queued_mask_ |= bit;
    pregrow_gen_[sc] = gen;
    pregrow_cv_.notify_one();
}

void ArenaHeap::start_pregrow_worker_locked() {
    const uint32_t me = os::process_id();
    if (!pregrow_thread_.joinable() || pregrow_pid_ != me) {
        if (pregrow_thread_.joinable())
            pregrow_thread_.detach();
        pregrow_stop_.store(false, std::memory_order_release);
        pregrow_pid_ = me;
        pregrow_thread_ = std::thread([this] { pregrow_worker_loop(); });
    }
}

void ArenaHeap::request_prefault_async(const std::shared_ptr<Block>& blk, uint64_t offset, uint64_t bytes) {
    host::os::CheckedLockGuard plk(pregrow_mu_);
    if (pregrow_stop_.load(std::memory_order_acquire))
        return;
    start_pregrow_worker_locked();
    prefault_jobs_.push_back({blk, offset, bytes});
    pregrow_cv_.notify_one();
}

void ArenaHeap::stop_pregrow_worker() {
    std::thread t;
    {
        host::os::CheckedLockGuard plk(pregrow_mu_);
        pregrow_stop_.store(true, std::memory_order_release);
        pregrow_queued_mask_ = 0;
        prefault_jobs_.clear();
        if (pregrow_thread_.joinable()) {
            if (pregrow_pid_ == os::process_id())
                t = std::move(pregrow_thread_);
            else
                pregrow_thread_.detach();
        }
        pregrow_pid_ = 0;
    }
    pregrow_cv_.notify_all();
    pregrow_idle_cv_.notify_all();
    if (t.joinable())
        t.join();
}

void ArenaHeap::wait_pregrow_idle_for_test() {
    host::os::CheckedUniqueLock plk(pregrow_mu_);
    if (pregrow_pid_ != os::process_id() || !pregrow_thread_.joinable())
        return;
    plk.wait(pregrow_idle_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
        return pregrow_stop_.load(std::memory_order_acquire) ||
               (pregrow_queued_mask_ == 0 && pregrow_inflight_mask_ == 0 && prefault_jobs_.empty() &&
                !prefault_inflight_);
    });
}

void ArenaHeap::pregrow_worker_loop() {
#ifdef __linux__
    (void)syscall(SYS_arch_prctl, ARCH_SET_GS, 0ul);
#endif
    os::set_current_thread_name("arena-heap-grow");
    for (;;) {
        uint8_t sc = kSizeClasses;
        uint64_t gen = 0;
        std::vector<PrefaultJob> jobs;
        {
            host::os::CheckedUniqueLock plk(pregrow_mu_);
            plk.wait(pregrow_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
                return pregrow_stop_.load(std::memory_order_acquire) || pregrow_queued_mask_ != 0 ||
                       !prefault_jobs_.empty();
            });
            if (pregrow_stop_.load(std::memory_order_acquire))
                return;
            jobs.swap(prefault_jobs_);
            prefault_inflight_ = !jobs.empty();
            for (uint8_t i = 0; jobs.empty() && i < kSizeClasses; ++i) {
                const uint8_t bit = static_cast<uint8_t>(1u << i);
                if (pregrow_queued_mask_ & bit) {
                    pregrow_queued_mask_ &= static_cast<uint8_t>(~bit);
                    pregrow_inflight_mask_ |= bit;
                    sc = i;
                    gen = pregrow_gen_[i];
                    break;
                }
            }
        }
        if (!jobs.empty()) {
            // The rest of blocks grown on a placing thread, which may be copying into them meanwhile: reading
            // ahead of it still turns its faults into ours, 16 pages at a time. A block dropped since is skipped.
            for (const PrefaultJob& j : jobs) {
                if (pregrow_stop_.load(std::memory_order_acquire))
                    break;
                if (const std::shared_ptr<Block> b = j.block.lock(); b && b->mapped)
                    (void)prefault_mapping(b->mapped + j.offset, j.bytes);
            }
            jobs.clear();
            host::os::CheckedLockGuard plk(pregrow_mu_);
            prefault_inflight_ = false;
            pregrow_idle_cv_.notify_all();
            continue;
        }
        if (sc < kSizeClasses) {
            bool proceed = false;
            uint64_t cap = 0;
            {
                host::os::CheckedLockGuard lk(mu_);
                if (initialized_ && !pregrow_stop_.load(std::memory_order_acquire) &&
                    empty_gen_.load(std::memory_order_acquire) == gen && cfg_.card &&
                    !cfg_.card->under_pressure_hint() && cfg_.card->pressure_level_hint() == 0) {
                    bool has_empty = false;
                    for (const auto& blk : class_blocks_[sc]) {
                        if (!blk->is_sysmem && blk->used == 0 && blk->pending_free_count == 0) {
                            has_empty = true;
                            break;
                        }
                    }
                    if (!has_empty) {
                        cap = slab_bytes_for(sc);
                        ++active_offlock_allocs_;
                        proceed = true;
                    }
                }
            }
            if (proceed) {
                std::shared_ptr<Block> blk;
                // Only pre-grow speculatively when CardMemory optional budget allows it.
                if (cfg_.card) {
                    const CardMemory::PressureState ps = cfg_.card->pressure_state();
                    const bool ok_headroom = !ps.valid || (!ps.under_pressure && !ps.near_pressure);
                    if (ok_headroom && !pregrow_stop_.load(std::memory_order_acquire) &&
                        empty_gen_.load(std::memory_order_acquire) == gen) {
                        blk = create_block_unlocked(sc, cap, /*dedicated=*/false, AllocPolicy::OptionalVram);
                    }
                }
                // Read the new block in here, before it is installed and off mu_: its first copies then take no
                // fault on the threads that make them.
                if (blk && cfg_.prefault && !blk->is_sysmem && blk->mapped)
                    (void)prefault_mapping(blk->mapped, blk->capacity);
                bool kept = false;
                {
                    host::os::CheckedLockGuard lk(mu_);
                    if (blk && initialized_ && !pregrow_stop_.load(std::memory_order_acquire) &&
                        empty_gen_.load(std::memory_order_acquire) == gen &&
                        (!cfg_.card || !cfg_.card->under_pressure_hint())) {
                        bool has_empty = false;
                        for (const auto& existing : class_blocks_[sc]) {
                            if (!existing->is_sysmem && existing->used == 0 && existing->pending_free_count == 0) {
                                has_empty = true;
                                break;
                            }
                        }
                        if (!has_empty) {
                            install_block_locked(blk);
                            stat_pregrow_bg_allocs_.fetch_add(1, std::memory_order_relaxed);
                            kept = true;
                        }
                    }
                    if (--active_offlock_allocs_ == 0)
                        alloc_cv_.notify_all();
                }
                if (blk && !kept) {
                    if (pregrow_stop_.load(std::memory_order_acquire))
                        blk->sync_free = true;
                    blk.reset();
                }
            }
            {
                host::os::CheckedLockGuard plk(pregrow_mu_);
                pregrow_inflight_mask_ &= static_cast<uint8_t>(~(1u << sc));
                pregrow_idle_cv_.notify_all();
            }
        }
    }
}

void ArenaHeap::drain_retired_locked(bool release_all_empty, std::vector<std::shared_ptr<Block>>* out_dropped) {
    std::vector<RetiredSpan> candidates;
    if (!retired_busy_.empty())
        candidates.swap(retired_busy_);
    if (retired_) {
        std::vector<RetiredSpan> done;
        {
            host::os::CheckedLockGuard rlk(retired_->mu);
            done.swap(retired_->spans);
        }
        candidates.insert(candidates.end(), done.begin(), done.end());
    }
    if (!candidates.empty()) {
        uint64_t retired_chunks = 0;
        uint64_t retired_bytes = 0;
        for (const RetiredSpan& s : candidates) {
            Block* found = nullptr;
            if (auto bit = block_by_id_.find(s.block_id); bit != block_by_id_.end())
                found = bit->second;
            if (found && found->has_overlapping_pin(s.offset, s.bytes)) {
                // Keep span out of free lists only while an unlocked writer or queued/in-flight GPU copy pins an
                // overlapping backing range; unrelated retired spans in the same block reclaim immediately.
                retired_busy_.push_back(s);
                continue;
            }
            ++retired_chunks;
            retired_bytes += s.bytes;
            if (found) {
                if (found->pending_free_count > 0)
                    --found->pending_free_count;
                return_span_locked(found, s.offset, s.bytes);
            }
        }
        if (retired_chunks) {
            const uint64_t cur_c = stat_pending_free_chunks_.load(std::memory_order_relaxed);
            stat_pending_free_chunks_.store(cur_c > retired_chunks ? cur_c - retired_chunks : 0,
                                            std::memory_order_relaxed);
            const uint64_t cur_b = stat_pending_free_bytes_.load(std::memory_order_relaxed);
            stat_pending_free_bytes_.store(cur_b > retired_bytes ? cur_b - retired_bytes : 0,
                                           std::memory_order_relaxed);
        }
    }

    auto block_truly_empty = [](const Block* b) noexcept {
        return b->used == 0 && b->pending_free_count == 0 && !b->has_any_pin();
    };

    // Dedicated blocks with zero live, zero pending, and zero active writers return immediately.
    for (auto it = dedicated_blocks_.begin(); it != dedicated_blocks_.end();) {
        Block* b = it->get();
        if (block_truly_empty(b)) {
            release_block_free_locked(b);
            block_by_id_.erase(b->id);
            stat_blocks_.fetch_sub(1, std::memory_order_relaxed);
            stat_block_bytes_.fetch_sub(b->capacity, std::memory_order_relaxed);
            if (b->is_sysmem)
                stat_sysmem_block_bytes_.fetch_sub(b->capacity, std::memory_order_relaxed);
            stat_vk_frees_.fetch_add(1, std::memory_order_relaxed);
            if (out_dropped)
                out_dropped->push_back(std::move(*it));
            it = dedicated_blocks_.erase(it);
        } else {
            ++it;
        }
    }

    // Per size class: keep at most 1 warm empty device-local block unless release_all_empty or acute VRAM pressure is
    // active; always release empty sysmem fallback blocks immediately.
    const bool drop_all_empty = release_all_empty || (cfg_.card && cfg_.card->under_pressure_hint());
    for (auto& vec : class_blocks_) {
        uint32_t empty_kept = 0;
        for (auto it = vec.begin(); it != vec.end();) {
            Block* b = it->get();
            if (block_truly_empty(b)) {
                if (!drop_all_empty && !b->is_sysmem && empty_kept == 0) {
                    ++empty_kept;
                    ++it;
                    continue;
                }
                release_block_free_locked(b);
                block_by_id_.erase(b->id);
                stat_blocks_.fetch_sub(1, std::memory_order_relaxed);
                stat_block_bytes_.fetch_sub(b->capacity, std::memory_order_relaxed);
                if (b->is_sysmem)
                    stat_sysmem_block_bytes_.fetch_sub(b->capacity, std::memory_order_relaxed);
                stat_vk_frees_.fetch_add(1, std::memory_order_relaxed);
                if (out_dropped)
                    out_dropped->push_back(std::move(*it));
                it = vec.erase(it);
            } else {
                ++it;
            }
        }
    }
}

uint64_t ArenaHeap::largest_free_locked() const {
    uint64_t largest = 0;
    for (const auto& vec : class_blocks_)
        for (const auto& blk : vec)
            largest = std::max(largest, blk->largest_free);
    return largest;
}

uint64_t ArenaHeap::largest_free() const {
    host::os::CheckedLockGuard lk(mu_);
    return largest_free_locked();
}

bool ArenaHeap::refuse_locked(const char* why, uint64_t bytes) {
    const uint64_t largest = largest_free_locked();
    const Stats st = stats();
    DIAG(gfx_alloc_refused,
         "allocator=arena_heap reason=%s bytes=%" PRIu64 " align=%" PRIu64 " used=%" PRIu64 " free=%" PRIu64
         " largest_free=%" PRIu64 " blocks=%" PRIu64,
         why, bytes, kPageBytes, st.live_bytes, st.block_bytes > st.live_bytes ? st.block_bytes - st.live_bytes : 0,
         largest, st.blocks);
    if (cfg_.stop_on_refusal)
        DIAG_STOP(gpu_stop, host::kUnimplementedExitCode,
                  "component=memory text=\"ArenaHeap refused %" PRIu64 " bytes: %s\"", bytes, why);
    return false;
}

bool ArenaHeap::alloc_span_locked(uint64_t bytes, std::shared_ptr<Block>& out_block, uint64_t& out_offset,
                                  std::vector<std::shared_ptr<Block>>* out_dropped) {
    if (!initialized_ || !bytes)
        return refuse_locked(initialized_ ? "bad_request" : "not_initialized", bytes);
    uint32_t fail = fail_next_alloc_for_test_.load(std::memory_order_relaxed);
    while (fail > 0) {
        if (fail_next_alloc_for_test_.compare_exchange_weak(fail, fail - 1, std::memory_order_relaxed))
            return refuse_locked("test_injected", bytes);
    }
    drain_retired_locked(/*release_all_empty=*/false, out_dropped);

    const uint64_t alloc_bytes = align_up(bytes, kPageBytes);
    if (alloc_bytes > kClass2MaxBytes) {
        auto blk = allocate_block_unlocked(0, alloc_bytes, /*dedicated=*/true);
        if (!blk)
            return refuse_locked("dedicated_block", bytes);
        auto it = blk->free_by_off.begin();
        erase_free_locked(blk.get(), it);
        blk->used = alloc_bytes;
        blk->live_count = 1;
        refresh_largest_free_locked(blk.get());
        out_block = std::move(blk);
        out_offset = 0;
        return true;
    }

    const uint8_t sc = size_class_for(alloc_bytes);
    std::shared_ptr<Block> best_blk;
    uint64_t best_hole_size = UINT64_MAX;
    uint64_t best_off = 0;
    auto consider = [&](const std::shared_ptr<Block>& blk) {
        if (blk->largest_free < alloc_bytes)
            return;
        const auto rank = best_blk ? slab_priority(*blk, *best_blk) : std::strong_ordering::greater;
        if (rank < 0)
            return;
        auto sit = blk->by_size.lower_bound({alloc_bytes, 0});
        if (sit == blk->by_size.end() || (rank == 0 && sit->first >= best_hole_size))
            return;
        best_blk = blk;
        best_hole_size = sit->first;
        best_off = sit->second;
    };
    for (const auto& blk : class_blocks_[sc])
        consider(blk);

    if (!best_blk && cfg_.card && cfg_.card->pressure_level_hint() >= 1) {
        // Under tight or critical VRAM pressure, reuse free holes in existing occupied device-local slabs of a
        // larger size class instead of allocating a fresh slab.
        const uint8_t hint_level = cfg_.card->pressure_level_hint();
        const uint8_t max_sc = (hint_level >= 2 || cfg_.card->under_pressure_hint())
                                   ? static_cast<uint8_t>(kSizeClasses)
                                   : static_cast<uint8_t>(std::min<size_t>(kSizeClasses, static_cast<size_t>(sc) + 2));
        for (uint8_t sc2 = static_cast<uint8_t>(sc + 1); sc2 < max_sc && !best_blk; ++sc2) {
            for (const auto& blk : class_blocks_[sc2]) {
                if (!blk->is_sysmem && (blk->used || blk->pending_free_count))
                    consider(blk);
            }
        }
    }

    if (!best_blk) {
        VkResult rebar_r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        // Keep both the last ReBAR attempt and the sysmem fallback pooled: per-chunk VkDeviceMemory
        // allocations for a burst of 64 KiB chunks can exhaust maxMemoryAllocationCount.
        constexpr uint64_t kMinVramFallbackSlabBytes = 4ull << 20;
        if (!cfg_.host_only)
            best_blk = allocate_block_unlocked(sc, std::max(alloc_bytes, kMinVramFallbackSlabBytes), /*dedicated=*/false,
                                               AllocPolicy::PooledVram, &rebar_r);
        if (!best_blk && initialized_) {
            const uint64_t slab_cap = std::max(slab_bytes_for(sc), alloc_bytes);
            constexpr uint64_t kSysmemFallbackSlabBytes = 16ull << 20;
            const uint64_t sysmem_cap = std::min(slab_cap, std::max(alloc_bytes, kSysmemFallbackSlabBytes));
            best_blk =
                allocate_block_unlocked(sc, sysmem_cap, /*dedicated=*/false, AllocPolicy::SysmemOnly, nullptr, rebar_r);
        }
        if (!best_blk)
            return refuse_locked(initialized_ ? "vram_and_sysmem_block" : "shutdown", bytes);
        auto sit = best_blk->by_size.lower_bound({alloc_bytes, 0});
        if (sit == best_blk->by_size.end())
            return refuse_locked("fresh_block_too_small", bytes);
        best_hole_size = sit->first;
        best_off = sit->second;
    }

    auto oit = best_blk->free_by_off.find(best_off);
    erase_free_locked(best_blk.get(), oit);
    const uint64_t tail = best_hole_size - alloc_bytes;
    if (tail > 0)
        insert_free_locked(best_blk.get(), best_off + alloc_bytes, tail);
    best_blk->used += alloc_bytes;
    best_blk->live_count += 1;
    refresh_largest_free_locked(best_blk.get());
    maybe_request_pregrow_locked(sc);

    out_block = std::move(best_blk);
    out_offset = best_off;
    return true;
}

void ArenaHeap::queue_retire_locked(const Chunk& ch, uint64_t sub_off, uint64_t sub_bytes,
                                    std::vector<PendingRetire>& out_retires) {
    if (!ch.block || ch.cpu_only || !sub_bytes)
        return;
    ch.block->pending_free_count += 1;
    stat_pending_free_chunks_.fetch_add(1, std::memory_order_relaxed);
    stat_pending_free_bytes_.fetch_add(sub_bytes, std::memory_order_relaxed);
    out_retires.push_back({ch.block, ch.offset + sub_off, sub_bytes, ch.gpu_va + sub_off,
                           ch.device_address ? ch.device_address + sub_off : 0});
}

void ArenaHeap::publish_chunk_to_directory_locked(const Chunk& ch) {
    if (!cfg_.directory)
        return;
    StorageObject obj{};
    obj.guest_va = ch.gpu_va;
    obj.bytes = ch.bytes;
    if (ch.cpu_only || !ch.block) {
        obj.buffer = VK_NULL_HANDLE;
        obj.buffer_offset = 0;
        obj.device_address = 0;
        obj.storage_class = StorageClass::CpuOnly;
    } else {
        obj.buffer = ch.block->buffer;
        obj.buffer_offset = ch.offset;
        obj.device_address = ch.device_address;
        obj.storage_class = StorageClass::Committed;
    }
    obj.kind = ch.is_placed ? (ch.is_subpage ? StorageKind::SubpagePage : StorageKind::ArenaChunk)
                            : StorageKind::ArenaAliasRun;
    obj.row = Row::Shared;
    obj.is_placed_chunk = ch.is_placed;
    obj.rs = ch.rs;
    cfg_.directory->register_arena_object(obj);
}

void ArenaHeap::dispatch_retires_unlocked(std::vector<PendingRetire>& retires) {
    if (retires.empty())
        return;
    if (cfg_.on_span_unmapped) {
        for (const PendingRetire& r : retires) {
            if (r.device_address)
                cfg_.on_span_unmapped(r.guest_va, r.bytes, r.device_address);
        }
    }
    std::shared_ptr<RetiredQueue> q;
    {
        host::os::CheckedLockGuard lk(mu_);
        q = retired_;
    }
    if (!q)
        return;

    if (cfg_.defer_destroy) {
        for (PendingRetire& r : retires) {
            auto blk = std::move(r.block);
            const uint64_t bid = blk->id;
            const uint64_t off = r.offset;
            const uint64_t len = r.bytes;
            cfg_.defer_destroy([q, blk = std::move(blk), bid, off, len]() mutable {
                if (q->alive.load(std::memory_order_acquire)) {
                    host::os::CheckedLockGuard rlk(q->mu);
                    if (q->alive.load(std::memory_order_relaxed)) {
                        // Release the closure's reference BEFORE publishing the span into `q->spans`. While this span
                        // has not yet been returned to `blk->used_bytes`, `ArenaHeap::blocks_` still owns `blk`
                        // (refcount >= 2), so `blk.reset()` never runs ~Block() under state_mu and guarantees
                        // `ArenaHeap` holds the sole remaining reference if a concurrent OOM retry frees the block.
                        blk.reset();
                        q->spans.push_back({bid, off, len});
                    }
                }
            });
        }
    } else {
        {
            host::os::CheckedLockGuard rlk(q->mu);
            for (const PendingRetire& r : retires)
                q->spans.push_back({r.block->id, r.offset, r.bytes});
        }
        drain_retired();
    }
}

void ArenaHeap::remove_overlapping_locked(uint64_t lo, uint64_t hi, bool skip_placed,
                                          std::vector<PendingRetire>& out_retires) {
    if (lo >= hi || chunks_.empty())
        return;
    auto it = chunks_.lower_bound(lo);
    if (it != chunks_.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second.bytes > lo)
            it = prev;
    }

    std::vector<Chunk> to_reinsert;
    std::vector<std::tuple<uint64_t, uint64_t, bool>> dev_erases;
    while (it != chunks_.end() && it->first < hi) {
        const uint64_t clo = it->second.gpu_va;
        const uint64_t chi = clo + it->second.bytes;
        if (chi <= lo || (skip_placed && it->second.is_placed)) {
            ++it;
            continue;
        }
        Chunk ch = std::move(it->second);

        const uint64_t ov_lo = std::max(clo, lo);
        const uint64_t ov_hi = std::min(chi, hi);
        const uint64_t ov_bytes = ov_hi - ov_lo;
        if (!ch.cpu_only && ch.device_address)
            dev_erases.emplace_back(ch.device_address, ch.gpu_va, ch.is_op2_alias);
        it = chunks_.erase(it);

        const bool has_left = clo < ov_lo;
        const bool has_right = ov_hi < chi;
        if (!ch.cpu_only && ch.block) {
            if (!ch.is_placed && !ch.op2_frames.empty()) {
                const uint64_t p0 = (ov_lo - clo) / kPageBytes;
                const uint64_t p1 = (ov_hi - clo) / kPageBytes;
                uint64_t retired_bytes = 0;
                for (uint64_t p = p0; p < p1; ++p) {
                    const uint32_t f = p < ch.op2_frames.size() ? ch.op2_frames[p] : 0;
                    bool last_ref = true;
                    if (f != 0) {
                        auto fit = op2_frame_backings_.find(f);
                        if (fit != op2_frame_backings_.end() && fit->second.block == ch.block &&
                            fit->second.offset == ch.offset + p * kPageBytes) {
                            if (fit->second.refcount > 1) {
                                --fit->second.refcount;
                                last_ref = false;
                            } else {
                                op2_frame_backings_.erase(fit);
                            }
                        }
                    }
                    if (last_ref) {
                        queue_retire_locked(ch, p * kPageBytes, kPageBytes, out_retires);
                        retired_bytes += kPageBytes;
                    }
                }
                if (retired_bytes) {
                    const uint64_t cur_lb = stat_live_bytes_.load(std::memory_order_relaxed);
                    stat_live_bytes_.store(cur_lb > retired_bytes ? cur_lb - retired_bytes : 0,
                                           std::memory_order_relaxed);
                }
            } else {
                queue_retire_locked(ch, ov_lo - clo, ov_bytes, out_retires);
                const uint32_t survivors = static_cast<uint32_t>(has_left) + static_cast<uint32_t>(has_right);
                if (survivors == 0) {
                    if (ch.block->live_count > 0)
                        --ch.block->live_count;
                } else if (survivors == 2) {
                    ch.block->live_count += 1;
                }
                const uint64_t cur_lb = stat_live_bytes_.load(std::memory_order_relaxed);
                stat_live_bytes_.store(cur_lb > ov_bytes ? cur_lb - ov_bytes : 0, std::memory_order_relaxed);
            }
        }
        if (!ch.cpu_only && ch.block) {
            const uint64_t freed_blk_lo = ch.offset + (ov_lo - clo);
            const uint64_t freed_blk_hi = freed_blk_lo + ov_bytes;
            cancel_unsubmitted_gpu_writes_locked(ch.live_token, freed_blk_lo, freed_blk_hi);
        }
        if (!has_left && !has_right) {
            if (ch.pin_alive)
                ch.pin_alive->store(false, std::memory_order_release);
            const uint64_t cur_lc = stat_live_chunks_.load(std::memory_order_relaxed);
            if (cur_lc > 0)
                stat_live_chunks_.store(cur_lc - 1, std::memory_order_relaxed);
        } else if (has_left && has_right) {
            stat_live_chunks_.fetch_add(1, std::memory_order_relaxed);
        }

        if (has_left) {
            Chunk left = ch;
            left.bytes = ov_lo - clo;
            const size_t lp = static_cast<size_t>(left.bytes / kPageBytes);
            if (left.committed_subs.size() > lp)
                left.committed_subs.resize(lp);
            if (left.retired_subs.size() > lp)
                left.retired_subs.resize(lp);
            if (left.op2_frames.size() > lp)
                left.op2_frames.resize(lp);
            to_reinsert.push_back(std::move(left));
        }
        if (has_right) {
            Chunk right = ch;
            const uint64_t shift = ov_hi - clo;
            const size_t skip_p = static_cast<size_t>(shift / kPageBytes);
            right.gpu_va = ov_hi;
            right.bytes = chi - ov_hi;
            right.offset = ch.offset + shift;
            if (right.device_address)
                right.device_address = ch.device_address + shift;
            if (skip_p < right.committed_subs.size())
                right.committed_subs.erase(right.committed_subs.begin(),
                                           right.committed_subs.begin() + static_cast<ptrdiff_t>(skip_p));
            else
                right.committed_subs.clear();
            if (skip_p < right.retired_subs.size())
                right.retired_subs.erase(right.retired_subs.begin(),
                                         right.retired_subs.begin() + static_cast<ptrdiff_t>(skip_p));
            else
                right.retired_subs.clear();
            if (skip_p < right.op2_frames.size())
                right.op2_frames.erase(right.op2_frames.begin(),
                                       right.op2_frames.begin() + static_cast<ptrdiff_t>(skip_p));
            else
                right.op2_frames.clear();
            to_reinsert.push_back(std::move(right));
        }
    }
    if (!dev_erases.empty() || !to_reinsert.empty()) {
        host::os::CheckedExclusiveLock dlk(device_index_mu_);
        for (const auto& [dva, gva, was_alias] : dev_erases) {
            if (by_device_va_.erase({dva, gva}) && was_alias && op2_alias_chunks_ > 0)
                --op2_alias_chunks_;
        }
        for (const Chunk& rem : to_reinsert) {
            if (!rem.cpu_only && rem.device_address && rem.bytes) {
                auto [dit, inserted] = by_device_va_.emplace(std::make_pair(rem.device_address, rem.gpu_va), rem.bytes);
                if (!inserted)
                    dit->second = rem.bytes;
                else if (rem.is_op2_alias)
                    ++op2_alias_chunks_;
                if (rem.bytes > max_device_span_bytes_)
                    max_device_span_bytes_ = rem.bytes;
            }
        }
    }
    for (Chunk& rem : to_reinsert)
        chunks_.emplace(rem.gpu_va, std::move(rem));
}

bool ArenaHeap::mark_chunk_commit_locked(Chunk& ch, uint64_t ov_lo, uint64_t ov_hi) {
    const size_t npages = static_cast<size_t>((ch.bytes + kPageBytes - 1) / kPageBytes);
    if (ch.committed_subs.size() < npages)
        ch.committed_subs.resize(npages, 0);
    if (ch.retired_subs.size() < npages)
        ch.retired_subs.resize(npages, 0);

    bool needs_wait = false;
    const uint64_t p0 = (ov_lo - ch.gpu_va) / kPageBytes;
    const uint64_t p1 = (ov_hi - 1 - ch.gpu_va) / kPageBytes;
    for (uint64_t p = p0; p <= p1; ++p) {
        const uint16_t mask = subpage_mask_for(ch.gpu_va + p * kPageBytes, ov_lo, ov_hi);
        if ((ch.committed_subs[p] & mask) != 0 || (ch.retired_subs[p] & mask) != 0)
            needs_wait = true;
        ch.committed_subs[p] |= mask;
        ch.retired_subs[p] &= static_cast<uint16_t>(~mask);
    }
    return needs_wait;
}

void ArenaHeap::flush_and_fence_copy(const CopyWork& w) const {
    if (w.pin.block && !w.pin.block->host_coherent && cfg_.device) {
        VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        mr.memory = w.pin.block->memory;
        mr.offset = w.block_offset & ~63ull;
        mr.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(cfg_.device, 1, &mr);
    }
}

bool ArenaHeap::place_chunk(uint64_t va, uint64_t bytes) {
    if (!bytes || !may_touch_alias_lockfree(va, bytes))
        return false;
    std::vector<PendingRetire> retires;
    std::vector<std::shared_ptr<Block>> dropped;
    uint64_t mapped_va = 0, mapped_bytes = 0, mapped_bda = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return false;
        const AliasRange* a = find_alias_locked(va);
        if (!a)
            return false;

        const bool is_subpage = bytes < kSubpageThreshold;
        const uint64_t obj_va = va & ~(kPageBytes - 1);
        const uint64_t obj_bytes = is_subpage ? kPageBytes : align_up(bytes, kPageBytes);
        if (obj_va < a->gpu_base || obj_bytes > a->gpu_end - obj_va)
            return false;
        const uint64_t alias_gpu_base = a->gpu_base;
        RegionState* alias_rs = a->rs;

        if (is_subpage) {
            auto it = chunks_.find(obj_va);
            if (it != chunks_.end() && it->second.is_placed && it->second.is_subpage && !it->second.cpu_only &&
                it->second.block) {
                return true; // already backed as a live 64 KiB SubpagePage
            }
        }

        std::shared_ptr<Block> blk;
        uint64_t offset = 0;
        if (!alloc_span_locked(obj_bytes, blk, offset, &dropped))
            return false;

        // Re-validate alias liveness and SubpagePage dedup in case alloc_span_locked unlocked mu_ to create a block.
        bool alias_alive = false;
        if (initialized_) {
            for (const AliasRange& ar : aliases_) {
                if (ar.gpu_base == alias_gpu_base) {
                    alias_alive = true;
                    break;
                }
            }
        }
        if (!alias_alive) {
            if (blk->live_count > 0)
                --blk->live_count;
            return_span_locked(blk.get(), offset, obj_bytes);
            return false;
        }
        if (is_subpage) {
            auto it = chunks_.find(obj_va);
            if (it != chunks_.end() && it->second.is_placed && it->second.is_subpage && !it->second.cpu_only &&
                it->second.block) {
                if (blk->live_count > 0)
                    --blk->live_count;
                return_span_locked(blk.get(), offset, obj_bytes);
                return true;
            }
        }

        remove_overlapping_locked(obj_va, obj_va + obj_bytes, /*skip_placed=*/false, retires);

        Chunk ch{};
        ch.gpu_va = obj_va;
        ch.bytes = obj_bytes;
        ch.block = blk;
        ch.offset = offset;
        ch.device_address = blk->base_device_address + offset;
        ch.rs = alias_rs;
        ch.is_placed = true;
        ch.is_subpage = is_subpage;
        ch.cpu_only = false;
        ch.live_token = next_live_token_.fetch_add(1, std::memory_order_acq_rel);

        chunks_.emplace(obj_va, ch);
        device_index_insert_locked(ch.device_address, ch.gpu_va, ch.bytes, /*is_op2_alias=*/false);
        publish_chunk_to_directory_locked(ch);

        stat_live_chunks_.fetch_add(1, std::memory_order_relaxed);
        const uint64_t new_live = stat_live_bytes_.fetch_add(obj_bytes, std::memory_order_relaxed) + obj_bytes;
        update_peak(stat_peak_live_bytes_, new_live);

        mapped_va = ch.gpu_va;
        mapped_bytes = ch.bytes;
        mapped_bda = ch.device_address;
    }

    if (cfg_.on_span_mapped && mapped_bda)
        cfg_.on_span_mapped(mapped_va, mapped_bytes, mapped_bda);
    dispatch_retires_unlocked(retires);
    return true;
}

void ArenaHeap::free_range(uint64_t va, uint64_t bytes) {
    if (!bytes || !may_touch_alias_lockfree(va, bytes))
        return;
    std::vector<PendingRetire> retires;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return;
        const AliasRange* a = find_alias_locked(va);
        if (!a)
            return;
        const uint64_t lo = va & ~(kPageBytes - 1);
        const uint64_t hi = std::min(a->gpu_end, align_up(va + bytes, kPageBytes));
        if (lo >= hi)
            return;
        if (cfg_.directory)
            cfg_.directory->unregister_arena_range(lo, hi - lo);
        remove_overlapping_locked(lo, hi, /*skip_placed=*/false, retires);
    }
    dispatch_retires_unlocked(retires);
}

void ArenaHeap::retire_subrange(uint64_t va, uint64_t bytes) {
    if (!bytes || !may_touch_alias_lockfree(va, bytes))
        return;
    host::os::CheckedLockGuard lk(mu_);
    if (!initialized_)
        return;
    uint64_t gpu_va = va;
    const AliasRange* a = find_alias_locked(gpu_va);
    if (!a)
        return;
    const uint64_t end = std::min(a->gpu_end, (bytes > UINT64_MAX - gpu_va) ? UINT64_MAX : gpu_va + bytes);
    if (gpu_va >= end)
        return;

    auto it = chunks_.lower_bound(gpu_va);
    if (it != chunks_.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second.bytes > gpu_va)
            it = prev;
    }
    for (; it != chunks_.end() && it->first < end; ++it) {
        Chunk& ch = it->second;
        if (ch.cpu_only || !ch.block)
            continue;
        const uint64_t ov_lo = std::max(ch.gpu_va, gpu_va);
        const uint64_t ov_hi = std::min(ch.gpu_va + ch.bytes, end);
        if (ov_lo >= ov_hi)
            continue;
        const size_t npages = static_cast<size_t>((ch.bytes + kPageBytes - 1) / kPageBytes);
        if (ch.committed_subs.size() < npages)
            ch.committed_subs.resize(npages, 0);
        if (ch.retired_subs.size() < npages)
            ch.retired_subs.resize(npages, 0);
        const uint64_t p0 = (ov_lo - ch.gpu_va) / kPageBytes;
        const uint64_t p1 = (ov_hi - 1 - ch.gpu_va) / kPageBytes;
        for (uint64_t p = p0; p <= p1; ++p) {
            const uint16_t mask = subpage_mask_for(ch.gpu_va + p * kPageBytes, ov_lo, ov_hi);
            const uint16_t was_committed = static_cast<uint16_t>(ch.committed_subs[p] & mask);
            ch.committed_subs[p] &= static_cast<uint16_t>(~mask);
            // Any subpage that was committed must fence behind in-flight GPU readers before a new occupant reuses it.
            ch.retired_subs[p] |= was_committed;
        }
    }
}

bool ArenaHeap::map_op2_run(uint64_t gpu_va, const uint32_t* frames, size_t count, const uint8_t* frame_file_view) {
    if (!count)
        return true;

    struct PendingSegment {
        uint64_t va = 0;
        uint64_t first_idx = 0;
        uint64_t pages = 0;
        std::shared_ptr<Block> blk;
        BlockRangePin pin;
        uint64_t offset = 0;
        uint64_t bda = 0;
        uint32_t shared_frame = 0; // non-zero: aliased to existing SharedFrameBacking (no fresh alloc/seed)
        bool fresh_alloc = false;
    };

    std::vector<PendingSegment> segments;
    std::vector<PendingRetire> retires;
    std::vector<std::shared_ptr<Block>> dropped;
    RegionState* alias_rs = nullptr;
    uint64_t alias_gpu_base = 0;

    // Phase 1 (under mu_): allocate spans for unplaced, non-aliased runs and pin their blocks via active_writers
    // BEFORE seeding or publishing into AddressDirectory. On allocation failure, roll back every newly allocated
    // span atomically and return false.
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return false;
        uint64_t base_va = gpu_va;
        const AliasRange* a = find_alias_locked(base_va);
        if (!a || (base_va & (kPageBytes - 1)) != 0)
            return false;
        alias_rs = a->rs;
        alias_gpu_base = a->gpu_base;
        const uint64_t max_pages = (a->gpu_end - base_va) / kPageBytes;
        const uint64_t n = std::min<uint64_t>(count, max_pages);

        auto is_placed_page = [&](uint64_t pva) HOST_REQUIRES(mu_) -> bool {
            auto it = chunks_.upper_bound(pva);
            if (it == chunks_.begin())
                return false;
            --it;
            return it->second.is_placed && pva < it->first + it->second.bytes;
        };

        bool alloc_failed = false;
        uint64_t cur = 0;
        while (cur < n && !alloc_failed) {
            while (cur < n && is_placed_page(base_va + cur * kPageBytes))
                ++cur;
            if (cur >= n)
                break;

            // Check if this single page aliases an already-live non-placed op-2 frame backing.
            const uint32_t f0 = frames ? frames[cur] : 0;
            if (f0 != 0) {
                auto fit = op2_frame_backings_.find(f0);
                if (fit != op2_frame_backings_.end() && fit->second.block) {
                    PendingSegment seg{};
                    seg.va = base_va + cur * kPageBytes;
                    seg.first_idx = cur;
                    seg.pages = 1;
                    seg.blk = fit->second.block;
                    seg.offset = fit->second.offset;
                    seg.bda = fit->second.device_address;
                    seg.shared_frame = f0;
                    seg.fresh_alloc = false;
                    segments.push_back(std::move(seg));
                    ++cur;
                    continue;
                }
            }

            // Group maximal contiguous run of unplaced pages that do not alias an already-live op-2 frame
            // (and do not repeat a frame id within the run).
            uint64_t run_end = cur;
            std::vector<uint32_t> seen_in_run;
            while (run_end < n && !is_placed_page(base_va + run_end * kPageBytes)) {
                const uint32_t fk = frames ? frames[run_end] : 0;
                if (fk != 0) {
                    if (op2_frame_backings_.find(fk) != op2_frame_backings_.end())
                        break;
                    if (std::find(seen_in_run.begin(), seen_in_run.end(), fk) != seen_in_run.end())
                        break;
                    seen_in_run.push_back(fk);
                }
                ++run_end;
            }
            if (run_end == cur) {
                // Should not happen, guard against zero progress.
                ++cur;
                continue;
            }

            const uint64_t run_va = base_va + cur * kPageBytes;
            const uint64_t run_pages = run_end - cur;
            const uint64_t run_bytes = run_pages * kPageBytes;

            std::shared_ptr<Block> blk;
            uint64_t offset = 0;
            if (!alloc_span_locked(run_bytes, blk, offset, &dropped)) {
                alloc_failed = true;
                break;
            }
            PendingSegment seg{};
            seg.va = run_va;
            seg.first_idx = cur;
            seg.pages = run_pages;
            seg.blk = blk;
            seg.pin = BlockRangePin(blk, offset, run_bytes);
            seg.offset = offset;
            seg.bda = blk->base_device_address + offset;
            seg.shared_frame = (run_pages == 1 && f0 != 0) ? f0 : 0;
            seg.fresh_alloc = true;
            segments.push_back(std::move(seg));
            cur = run_end;
        }

        if (alloc_failed) {
            // Roll back all spans freshly allocated in Phase 1 immediately (they were never published to GPU).
            for (PendingSegment& seg : segments) {
                if (seg.fresh_alloc && seg.blk) {
                    seg.pin.release();
                    if (seg.blk->live_count > 0)
                        --seg.blk->live_count;
                    return_span_locked(seg.blk.get(), seg.offset, seg.pages * kPageBytes);
                }
            }
            return false;
        }
    }

    if (segments.empty())
        return true;

    // Phase 2 (unlocked): seed fresh spans from frame_file_view BEFORE publishing to AddressDirectory!
    for (const PendingSegment& seg : segments) {
        if (!seg.fresh_alloc || !seg.blk || !seg.blk->mapped)
            continue;
        uint8_t* dst = seg.blk->mapped + seg.offset;
        if (frame_file_view && frames) {
            for (uint64_t k = 0; k < seg.pages; ++k) {
                const uint32_t f = frames[seg.first_idx + k];
                if (f)
                    std::memcpy(dst + k * kPageBytes, frame_file_view + static_cast<uint64_t>(f) * kPageBytes,
                                kPageBytes);
                else
                    std::memset(dst + k * kPageBytes, 0, kPageBytes);
            }
        } else {
            std::memset(dst, 0, seg.pages * kPageBytes);
        }
        if (!seg.blk->host_coherent && cfg_.device) {
            VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            mr.memory = seg.blk->memory;
            mr.offset = seg.offset;
            mr.size = seg.pages * kPageBytes;
            vkFlushMappedMemoryRanges(cfg_.device, 1, &mr);
        }
    }
    wc_store_fence();

    // Phase 3 (under mu_): publish seeded segments into chunks_ and AddressDirectory, and release active_writers.
    std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> mapped_diag;
    {
        host::os::CheckedLockGuard lk(mu_);
        bool alias_alive = false;
        if (initialized_) {
            for (const AliasRange& a : aliases_) {
                if (a.gpu_base == alias_gpu_base) {
                    alias_alive = true;
                    break;
                }
            }
        }

        auto is_placed_page = [&](uint64_t pva) HOST_REQUIRES(mu_) -> bool {
            auto it = chunks_.upper_bound(pva);
            if (it == chunks_.begin())
                return false;
            --it;
            return it->second.is_placed && pva < it->first + it->second.bytes;
        };

        for (PendingSegment& seg : segments) {
            const uint64_t run_bytes = seg.pages * kPageBytes;
            seg.pin.release();

            bool conflict_placed = !alias_alive;
            if (!conflict_placed) {
                for (uint64_t k = 0; k < seg.pages; ++k) {
                    if (is_placed_page(seg.va + k * kPageBytes)) {
                        conflict_placed = true;
                        break;
                    }
                }
            }
            if (conflict_placed) {
                if (seg.fresh_alloc && seg.blk) {
                    if (seg.blk->live_count > 0)
                        --seg.blk->live_count;
                    return_span_locked(seg.blk.get(), seg.offset, run_bytes);
                }
                continue;
            }

            remove_overlapping_locked(seg.va, seg.va + run_bytes, /*skip_placed=*/true, retires);

            Chunk ch{};
            ch.gpu_va = seg.va;
            ch.bytes = run_bytes;
            ch.block = seg.blk;
            ch.offset = seg.offset;
            ch.device_address = seg.bda;
            ch.rs = alias_rs;
            ch.is_placed = false;
            ch.is_subpage = false;
            ch.cpu_only = false;
            ch.live_token = next_live_token_.fetch_add(1, std::memory_order_acq_rel);
            ch.committed_subs.assign(static_cast<size_t>(seg.pages), 0xffffu);

            if (!seg.fresh_alloc) {
                auto fit = op2_frame_backings_.find(seg.shared_frame);
                if (fit != op2_frame_backings_.end() && fit->second.block == seg.blk) {
                    ++fit->second.refcount;
                    ch.op2_frames.assign(1, seg.shared_frame);
                } else {
                    // Backing disappeared while unlocked: skip stale alias safely.
                    continue;
                }
            } else if (frames) {
                ch.op2_frames.resize(static_cast<size_t>(seg.pages), 0);
                for (uint64_t k = 0; k < seg.pages; ++k) {
                    const uint32_t fk = frames[seg.first_idx + k];
                    if (fk == 0)
                        continue;
                    auto fit = op2_frame_backings_.find(fk);
                    if (fit == op2_frame_backings_.end()) {
                        op2_frame_backings_.emplace(
                            fk, SharedFrameBacking{seg.blk, seg.offset + k * kPageBytes, seg.bda + k * kPageBytes, 1u});
                        ch.op2_frames[k] = fk;
                    } else if (seg.pages == 1) {
                        // Another thread registered this single frame while we seeded; share theirs and return ours.
                        if (seg.blk->live_count > 0)
                            --seg.blk->live_count;
                        return_span_locked(seg.blk.get(), seg.offset, run_bytes);
                        ++fit->second.refcount;
                        ch.block = fit->second.block;
                        ch.offset = fit->second.offset;
                        ch.device_address = fit->second.device_address;
                        ch.op2_frames[0] = fk;
                        seg.fresh_alloc = false;
                    }
                }
            }

            ch.is_op2_alias = !seg.fresh_alloc;
            chunks_.emplace(ch.gpu_va, ch);
            device_index_insert_locked(ch.device_address, ch.gpu_va, ch.bytes, ch.is_op2_alias);
            publish_chunk_to_directory_locked(ch);

            stat_live_chunks_.fetch_add(1, std::memory_order_relaxed);
            if (seg.fresh_alloc) {
                const uint64_t new_live = stat_live_bytes_.fetch_add(run_bytes, std::memory_order_relaxed) + run_bytes;
                update_peak(stat_peak_live_bytes_, new_live);
            }
            mapped_diag.emplace_back(ch.gpu_va, ch.bytes, ch.device_address);
        }
    }

    if (cfg_.on_span_mapped) {
        for (const auto& [va, bytes, bda] : mapped_diag) {
            if (bda)
                cfg_.on_span_mapped(va, bytes, bda);
        }
    }
    dispatch_retires_unlocked(retires);
    return true;
}

void ArenaHeap::unmap_op2_pages(uint64_t gpu_va, size_t count) {
    if (!count)
        return;
    std::vector<PendingRetire> retires;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return;
        uint64_t base_va = gpu_va;
        const AliasRange* a = find_alias_locked(base_va);
        if (!a || (base_va & (kPageBytes - 1)) != 0)
            return;
        const uint64_t bytes = std::min<uint64_t>(uint64_t(count) * kPageBytes, a->gpu_end - base_va);
        if (!bytes)
            return;
        if (cfg_.directory)
            cfg_.directory->unregister_arena_mapped_pages(base_va, bytes / kPageBytes);
        // FIFO unmap-after-reuse invariant: never remove placed ArenaChunks / SubpagePages here.
        remove_overlapping_locked(base_va, base_va + bytes, /*skip_placed=*/true, retires);
    }
    dispatch_retires_unlocked(retires);
}

ArenaHeap::CommitPin ArenaHeap::prepare_commit_pin(uint64_t gpu_va, uint64_t bytes) {
    CommitPin pin{};
    if (!bytes || !may_touch_alias_lockfree(gpu_va, bytes))
        return pin;
    host::os::CheckedLockGuard lk(mu_);
    if (!initialized_)
        return pin;
    const AliasRange* a = find_alias_locked(gpu_va);
    if (!a)
        return pin;
    const uint64_t end = std::min(a->gpu_end, (bytes > UINT64_MAX - gpu_va) ? UINT64_MAX : gpu_va + bytes);
    if (gpu_va >= end)
        return pin;

    const bool stage_ow = stage_overwrites_.load(std::memory_order_acquire);
    auto it = chunks_.lower_bound(gpu_va);
    if (it != chunks_.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second.bytes > gpu_va)
            it = prev;
    }
    for (; it != chunks_.end() && it->first < end; ++it) {
        Chunk& ch = it->second;
        if (ch.cpu_only || !ch.block || !ch.block->mapped)
            continue;
        const uint64_t ov_lo = std::max(ch.gpu_va, gpu_va);
        const uint64_t ov_hi = std::min(ch.gpu_va + ch.bytes, end);
        if (ov_lo >= ov_hi)
            continue;
        const bool is_overwrite = mark_chunk_commit_locked(ch, ov_lo, ov_hi);
        const bool stage_this = is_overwrite && stage_ow;
        if (stage_this && !ch.pin_alive)
            ch.pin_alive = std::make_shared<std::atomic<bool>>(true);
        const uint64_t dst_off = ch.offset + (ov_lo - ch.gpu_va);
        const uint64_t ov_len = ov_hi - ov_lo;
        CopyWork w{};
        w.pin = BlockRangePin(ch.block, dst_off, ov_len);
        w.chunk_alive = stage_this ? ch.pin_alive : std::shared_ptr<std::atomic<bool>>{};
        w.live_token = ch.live_token;
        w.dst = ch.block->mapped + dst_off;
        w.block_offset = dst_off;
        w.src_off = ov_lo - gpu_va;
        w.len = ov_len;
        w.stage_for_gpu = stage_this;
        pin.work.push_back(std::move(w));
    }
    if (!pin.work.empty())
        pin.heap = this;
    return pin;
}

void ArenaHeap::execute_commit_pin(CommitPin& pin, const void* src_bytes) {
    if (pin.empty() || !src_bytes) {
        pin.release();
        return;
    }
    const auto* src = static_cast<const uint8_t*>(src_bytes);
    uint64_t total_copied = 0;
    bool did_direct = false;
    std::vector<std::pair<PendingGpuWrite, std::shared_ptr<std::atomic<bool>>>> staged;
    for (CopyWork& w : pin.work) {
        if (w.stage_for_gpu) {
            if (!w.chunk_alive || w.chunk_alive->load(std::memory_order_acquire)) {
                PendingGpuWrite pw{};
                pw.pin = std::move(w.pin); // transfers BlockRangePin ownership into PendingGpuWrite
                pw.live_token = w.live_token;
                pw.offset = w.block_offset;
                pw.len = w.len;
                if (w.len <= PendingGpuWrite::kInlineCap) {
                    std::memcpy(pw.inline_data.data(), src + w.src_off, w.len);
                } else {
                    pw.heap_data.resize(w.len);
                    std::memcpy(pw.heap_data.data(), src + w.src_off, w.len);
                }
                total_copied += w.len;
                staged.emplace_back(std::move(pw), std::move(w.chunk_alive));
            }
            continue;
        }
        std::memcpy(w.dst, src + w.src_off, w.len);
        total_copied += w.len;
        flush_and_fence_copy(w);
        w.pin.release();
        did_direct = true;
    }
    if (did_direct)
        wc_store_fence();
    if (!staged.empty()) {
        host::os::CheckedLockGuard lk(mu_);
        if (initialized_) {
            for (auto& [pw, alive] : staged) {
                if (!alive || alive->load(std::memory_order_acquire))
                    enqueue_pending_gpu_write_locked(std::move(pw));
            }
        }
    }
    stat_commit_calls_.fetch_add(1, std::memory_order_relaxed);
    stat_commit_bytes_.fetch_add(total_copied, std::memory_order_relaxed);
    pin.release();
}

void ArenaHeap::set_gpu_staged_overwrites(bool enabled) noexcept {
    stage_overwrites_.store(enabled, std::memory_order_release);
}

uint64_t ArenaHeap::mark_submit_epoch() noexcept {
    const uint64_t pub = published_write_seq_.load(std::memory_order_acquire);
    const uint64_t prev = last_enqueued_write_seq_.load(std::memory_order_acquire);
    if (pub <= prev)
        return pub;
    host::os::CheckedLockGuard lk(mu_);
    const uint64_t cur = published_write_seq_.load(std::memory_order_relaxed);
    const uint64_t cur_prev = last_enqueued_write_seq_.load(std::memory_order_relaxed);
    if (cur > cur_prev)
        last_enqueued_write_seq_.store(cur, std::memory_order_release);
    return cur;
}

void ArenaHeap::take_pending_gpu_writes(std::vector<PendingGpuWrite>& out, uint64_t up_to_seq) {
    host::os::CheckedLockGuard lk(mu_);
    if (pending_gpu_writes_.empty())
        return;
    size_t drain_n = 0;
    if (up_to_seq == UINT64_MAX) {
        drain_n = pending_gpu_writes_.size();
    } else {
        while (drain_n < pending_gpu_writes_.size() && pending_gpu_writes_[drain_n].commit_seq <= up_to_seq)
            ++drain_n;
    }
    if (drain_n == 0)
        return;
    if (drain_n == pending_gpu_writes_.size()) {
        if (out.empty()) {
            out.swap(pending_gpu_writes_);
        } else {
            out.reserve(out.size() + pending_gpu_writes_.size());
            for (PendingGpuWrite& w : pending_gpu_writes_)
                out.push_back(std::move(w));
            pending_gpu_writes_.clear();
        }
        pending_gpu_write_count_.store(0, std::memory_order_release);
        return;
    }
    out.reserve(out.size() + drain_n);
    for (size_t i = 0; i < drain_n; ++i)
        out.push_back(std::move(pending_gpu_writes_[i]));
    pending_gpu_writes_.erase(pending_gpu_writes_.begin(),
                              pending_gpu_writes_.begin() + static_cast<ptrdiff_t>(drain_n));
    pending_gpu_write_count_.store(static_cast<uint32_t>(pending_gpu_writes_.size()), std::memory_order_release);
}

bool ArenaHeap::make_chunk_cpu_only_locked(Chunk& ch, std::vector<PendingRetire>& out_retires) {
    if (!ch.is_placed || ch.is_subpage || ch.cpu_only || !ch.block)
        return false;
    cancel_unsubmitted_gpu_writes_locked(ch.live_token, ch.offset, ch.offset + ch.bytes);
    if (ch.pin_alive)
        ch.pin_alive->store(false, std::memory_order_release);
    queue_retire_locked(ch, 0, ch.bytes, out_retires);
    device_index_erase_locked(ch.device_address, ch.gpu_va, ch.is_op2_alias);
    if (ch.block->live_count > 0)
        --ch.block->live_count;
    const uint64_t cur_lb = stat_live_bytes_.load(std::memory_order_relaxed);
    stat_live_bytes_.store(cur_lb > ch.bytes ? cur_lb - ch.bytes : 0, std::memory_order_relaxed);
    ch.block.reset();
    ch.offset = 0;
    ch.device_address = 0;
    ch.cpu_only = true;
    ch.committed_subs.clear();
    ch.retired_subs.clear();
    ch.pin_alive.reset();
    publish_chunk_to_directory_locked(ch);
    return true;
}

uint64_t ArenaHeap::release_exclusive_texture_chunks(uint64_t va, uint64_t bytes, uint64_t max_live_token_exclusive) {
    if (!bytes || !may_touch_alias_lockfree(va, bytes))
        return 0;
    std::vector<PendingRetire> retires;
    uint64_t freed_chunks = 0;
    uint64_t freed_bytes = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return 0;
        uint64_t gpu_va = va;
        const AliasRange* a = find_alias_locked(gpu_va);
        if (!a)
            return 0;
        const uint64_t end = std::min(a->gpu_end, (bytes > UINT64_MAX - gpu_va) ? UINT64_MAX : gpu_va + bytes);
        if (gpu_va >= end)
            return 0;
        auto it = chunks_.lower_bound(gpu_va);
        if (it != chunks_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second.bytes > gpu_va)
                it = prev;
        }
        for (; it != chunks_.end() && it->first < end; ++it) {
            Chunk& ch = it->second;
            if (max_live_token_exclusive != 0 && ch.live_token >= max_live_token_exclusive)
                continue;
            // Free only full placed ArenaChunks completely covered by this exclusive texture; never touch shared
            // SubpagePages or partially covered chunks that may also hold vertex/index/constant buffers.
            if (ch.gpu_va >= gpu_va && ch.gpu_va + ch.bytes <= end && make_chunk_cpu_only_locked(ch, retires)) {
                ++freed_chunks;
                freed_bytes += ch.bytes;
            }
        }
    }
    if (freed_chunks) {
        stat_bvh_skipped_chunks_.fetch_add(freed_chunks, std::memory_order_relaxed);
        stat_bvh_skipped_bytes_.fetch_add(freed_bytes, std::memory_order_relaxed);
    }
    dispatch_retires_unlocked(retires);
    return freed_bytes;
}

uint64_t ArenaHeap::resident_vram_bytes(const std::vector<std::pair<uint64_t, uint64_t>>& ranges) const {
    if (ranges.empty())
        return 0;
    if (!mu_.try_lock())
        return 0;
    host::os::CheckedUniqueLock lk(mu_, std::adopt_lock);
    if (!initialized_ || chunks_.empty())
        return 0;
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    intervals.reserve(ranges.size());
    for (const auto& [va, bytes] : ranges) {
        if (!va || !bytes)
            continue;
        uint64_t gpu_va = va;
        const AliasRange* a = find_alias_locked(gpu_va);
        if (!a)
            continue;
        const uint64_t end = std::min(a->gpu_end, (bytes > UINT64_MAX - gpu_va) ? UINT64_MAX : gpu_va + bytes);
        if (gpu_va >= end)
            continue;
        auto it = chunks_.lower_bound(gpu_va);
        if (it != chunks_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second.bytes > gpu_va)
                it = prev;
        }
        for (; it != chunks_.end() && it->first < end; ++it) {
            const Chunk& ch = it->second;
            if (ch.cpu_only || !ch.block || ch.block->is_sysmem)
                continue;
            const uint64_t ov_lo = std::max(ch.gpu_va, gpu_va);
            const uint64_t ov_hi = std::min(ch.gpu_va + ch.bytes, end);
            if (ov_lo < ov_hi)
                intervals.emplace_back(ov_lo, ov_hi);
        }
    }
    if (intervals.empty())
        return 0;
    std::sort(intervals.begin(), intervals.end());
    uint64_t total = 0;
    uint64_t cur_lo = intervals[0].first;
    uint64_t cur_hi = intervals[0].second;
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_hi) {
            cur_hi = std::max(cur_hi, intervals[i].second);
        } else {
            total += cur_hi - cur_lo;
            cur_lo = intervals[i].first;
            cur_hi = intervals[i].second;
        }
    }
    total += cur_hi - cur_lo;
    return total;
}

bool ArenaHeap::commit_span(uint64_t va, const void* src_bytes, uint64_t bytes, bool host_only, uint64_t* out_gpu_va,
                            uint64_t* out_copied_bytes) {
    if (out_copied_bytes)
        *out_copied_bytes = 0;
    if (!bytes || !may_touch_alias_lockfree(va, bytes))
        return false;
    CopyWork inline_work[8];
    size_t inline_n = 0;
    std::vector<CopyWork> heap_work;
    std::vector<PendingRetire> retires;
    uint64_t staged_bytes = 0;

    uint64_t gpu_va = va;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return false;
        const AliasRange* a = find_alias_locked(gpu_va);
        if (!a)
            return false;
        if (out_gpu_va)
            *out_gpu_va = gpu_va;
        // If caller passed a GPU alias VA (PROT_NONE) as both `va` and `src_bytes`, read from its paired CPU view.
        if (!host_only && va >= a->gpu_base && va < a->gpu_end && src_bytes == reinterpret_cast<const void*>(va)) {
            if (!a->cpu_base)
                return false;
            src_bytes = reinterpret_cast<const void*>(a->cpu_base + (gpu_va - a->gpu_base));
        }

        const uint64_t end = std::min(a->gpu_end, (bytes > UINT64_MAX - gpu_va) ? UINT64_MAX : gpu_va + bytes);
        if (gpu_va >= end)
            return true;

        auto it = chunks_.lower_bound(gpu_va);
        if (it != chunks_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second.bytes > gpu_va)
                it = prev;
        }

        if (host_only) {
            uint64_t skipped_bytes = 0;
            uint64_t skipped_chunks = 0;
            for (; it != chunks_.end() && it->first < end; ++it) {
                Chunk& ch = it->second;
                const uint64_t ov_lo = std::max(ch.gpu_va, gpu_va);
                const uint64_t ov_hi = std::min(ch.gpu_va + ch.bytes, end);
                if (ov_lo >= ov_hi)
                    continue;
                skipped_bytes += (ov_hi - ov_lo);
                // Free full ArenaChunk twins immediately at commit (fwBvhStore_PlaceRoot+0x39,
                // fwTxdStore_PlaceResource+0x88). Shared 64 KiB SubpagePages keep their twin for sibling sub-chunks,
                // just skipping the memcpy.
                if (make_chunk_cpu_only_locked(ch, retires))
                    ++skipped_chunks;
            }
            if (skipped_chunks)
                stat_bvh_skipped_chunks_.fetch_add(skipped_chunks, std::memory_order_relaxed);
            if (skipped_bytes)
                stat_bvh_skipped_bytes_.fetch_add(skipped_bytes, std::memory_order_relaxed);
        } else if (src_bytes) {
            const bool stage_ow = stage_overwrites_.load(std::memory_order_acquire);
            const auto* src = static_cast<const uint8_t*>(src_bytes);
            for (; it != chunks_.end() && it->first < end; ++it) {
                Chunk& ch = it->second;
                if (ch.cpu_only || !ch.block || !ch.block->mapped)
                    continue;
                const uint64_t ov_lo = std::max(ch.gpu_va, gpu_va);
                const uint64_t ov_hi = std::min(ch.gpu_va + ch.bytes, end);
                if (ov_lo >= ov_hi)
                    continue;
                const bool is_overwrite = mark_chunk_commit_locked(ch, ov_lo, ov_hi);
                const uint64_t dst_off = ch.offset + (ov_lo - ch.gpu_va);
                const uint64_t ov_len = ov_hi - ov_lo;
                if (is_overwrite && stage_ow) {
                    PendingGpuWrite pw{};
                    pw.pin = BlockRangePin(ch.block, dst_off, ov_len);
                    pw.live_token = ch.live_token;
                    pw.offset = dst_off;
                    pw.len = ov_len;
                    if (ov_len <= PendingGpuWrite::kInlineCap) {
                        std::memcpy(pw.inline_data.data(), src + (ov_lo - gpu_va), ov_len);
                    } else {
                        pw.heap_data.resize(ov_len);
                        std::memcpy(pw.heap_data.data(), src + (ov_lo - gpu_va), ov_len);
                    }
                    enqueue_pending_gpu_write_locked(std::move(pw));
                    staged_bytes += ov_len;
                    continue;
                }
                CopyWork w{};
                w.pin = BlockRangePin(ch.block, dst_off, ov_len);
                w.live_token = ch.live_token;
                w.dst = ch.block->mapped + dst_off;
                w.block_offset = dst_off;
                w.src_off = ov_lo - gpu_va;
                w.len = ov_len;
                w.stage_for_gpu = false;
                if (inline_n < std::size(inline_work))
                    inline_work[inline_n++] = std::move(w);
                else
                    heap_work.push_back(std::move(w));
            }
        }
    }

    if (!retires.empty())
        dispatch_retires_unlocked(retires);

    uint64_t total_copied = staged_bytes;
    if (inline_n > 0) {
        const auto* src = static_cast<const uint8_t*>(src_bytes);
        auto do_copy = [&](CopyWork& w) {
            std::memcpy(w.dst, src + w.src_off, w.len);
            total_copied += w.len;
            flush_and_fence_copy(w);
            w.pin.release();
        };
        for (size_t i = 0; i < inline_n; ++i)
            do_copy(inline_work[i]);
        for (CopyWork& w : heap_work)
            do_copy(w);
        wc_store_fence();
    }
    if (total_copied > 0) {
        stat_commit_calls_.fetch_add(1, std::memory_order_relaxed);
        stat_commit_bytes_.fetch_add(total_copied, std::memory_order_relaxed);
        if (out_copied_bytes)
            *out_copied_bytes = total_copied;
    }
    return true;
}

void ArenaHeap::drain_retired(std::vector<std::shared_ptr<Block>>* out_dropped) {
    std::vector<std::shared_ptr<Block>> local_dropped;
    std::vector<std::shared_ptr<Block>>* sink = out_dropped ? out_dropped : &local_dropped;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return;
        drain_retired_locked(/*release_all_empty=*/false, sink);
    }
}

void ArenaHeap::release_empty() {
    {
        host::os::CheckedLockGuard plk(pregrow_mu_);
        pregrow_queued_mask_ = 0;
    }
    empty_gen_.fetch_add(1, std::memory_order_acq_rel);
    std::vector<std::shared_ptr<Block>> dropped;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return;
        drain_retired_locked(/*release_all_empty=*/true, &dropped);
    }
}

bool ArenaHeap::find_span_by_device(uint64_t dev_va, uint64_t& out_dev_lo, uint64_t& out_size,
                                    uint64_t& out_guest_lo) const {
    const uint64_t lo_bound = min_dev_va_.load(std::memory_order_acquire);
    const uint64_t hi_bound = max_dev_va_.load(std::memory_order_acquire);
    if (dev_va < lo_bound || dev_va >= hi_bound)
        return false;
    host::os::CheckedSharedLock dlk(device_index_mu_);
    if (by_device_va_.empty())
        return false;
    auto it = by_device_va_.upper_bound({dev_va, UINT64_MAX});
    if (it == by_device_va_.begin())
        return false;
    --it;
    if (dev_va >= it->first.first && dev_va - it->first.first < it->second) {
        out_dev_lo = it->first.first;
        out_size = it->second;
        out_guest_lo = it->first.second;
        return true;
    }
    // When op-2 shared-frame aliases exist, a 64 KiB alias can sit inside a larger multi-page op-2 run;
    // step backward within max_device_span_bytes_ to find any enclosing outer run.
    if (op2_alias_chunks_ > 0) {
        while (it != by_device_va_.begin()) {
            --it;
            if (dev_va - it->first.first >= max_device_span_bytes_)
                break;
            if (dev_va - it->first.first < it->second) {
                out_dev_lo = it->first.first;
                out_size = it->second;
                out_guest_lo = it->first.second;
                return true;
            }
        }
    }
    return false;
}

ArenaHeap::Stats ArenaHeap::stats() const noexcept {
    Stats s{};
    s.blocks = stat_blocks_.load(std::memory_order_relaxed);
    s.block_bytes = stat_block_bytes_.load(std::memory_order_relaxed);
    s.live_chunks = stat_live_chunks_.load(std::memory_order_relaxed);
    s.live_bytes = stat_live_bytes_.load(std::memory_order_relaxed);
    s.peak_live_bytes = stat_peak_live_bytes_.load(std::memory_order_relaxed);
    s.pending_free_chunks = stat_pending_free_chunks_.load(std::memory_order_relaxed);
    s.pending_free_bytes = stat_pending_free_bytes_.load(std::memory_order_relaxed);
    s.commit_calls = stat_commit_calls_.load(std::memory_order_relaxed);
    s.commit_bytes = stat_commit_bytes_.load(std::memory_order_relaxed);
    s.commit_gpu_staged_writes = stat_commit_gpu_staged_writes_.load(std::memory_order_relaxed);
    s.commit_gpu_staged_bytes = stat_commit_gpu_staged_bytes_.load(std::memory_order_relaxed);
    s.device_free_bytes = stat_device_free_bytes_.load(std::memory_order_relaxed);
    s.sysmem_block_bytes = stat_sysmem_block_bytes_.load(std::memory_order_relaxed);
    s.bvh_store_skipped_chunks = stat_bvh_skipped_chunks_.load(std::memory_order_relaxed);
    s.bvh_store_skipped_bytes = stat_bvh_skipped_bytes_.load(std::memory_order_relaxed);
    s.vk_allocs = stat_vk_allocs_.load(std::memory_order_relaxed);
    s.vk_frees = stat_vk_frees_.load(std::memory_order_relaxed);
    s.pregrow_bg_allocs = stat_pregrow_bg_allocs_.load(std::memory_order_relaxed);
    return s;
}

} // namespace host::gfx::memory
