#include "gfx/memory/host_heap.h"

#include "diag/diag.h"
#include "gfx/memory/gpu_memory.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"
#include "os/self.h"
#include "os/thread.h"
#include "os/vm.h"
#ifdef __linux__
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace host::gfx::memory {

namespace {

static_assert(host::mem::kHostHeapWindowEnd > host::mem::kHostHeapWindowBase);
static_assert(host::mem::kHostHeapWindowEnd - host::mem::kHostHeapWindowBase == HostHeap::kArenaBytes);
static_assert((host::mem::kHostHeapWindowBase & (HostHeap::kBlockBytes - 1)) == 0);
static_assert(host::mem::kHostHeapWindowEnd <= (1ull << 40));

// At most one live HostHeap owns the fixed window (os::claim_window returns ok if claimed twice for the same range).
std::atomic<bool> g_host_heap_window_in_use{false};

struct ArenaReservation {
    uint64_t base = 0;
    bool is_window = false;
    const char* claim_status = "none";
    int claim_os_error = 0;
    int fallback_os_error = 0;
};

// Claim HostHeap's fixed 4 GiB window (pre-reserved as a placeholder by vkx-launch --mem-windows on Windows, mapped
// PROT_NONE on Linux). Without the launcher, or when another HostHeap holds the window, fall back to an OS-chosen
// 16 MiB-aligned inaccessible reservation in [8 GiB, kHostHeapWindowEnd) (strictly above the game image and below
// synthetic CommittedBuffer VAs and 2^40).
ArenaReservation reserve_arena(uint64_t bytes) {
    ArenaReservation out;
    if (!g_host_heap_window_in_use.exchange(true, std::memory_order_acq_rel)) {
        const host::os::VmResult cr = host::os::claim_window(host::mem::kHostHeapWindowBase, bytes);
        if (cr == host::os::VmResult::ok) {
            out.base = host::mem::kHostHeapWindowBase;
            out.is_window = true;
            out.claim_status = "ok";
            return out;
        }
        out.claim_status = host::os::to_string(cr);
        out.claim_os_error = host::os::vm_error();
        g_host_heap_window_in_use.store(false, std::memory_order_release);
    } else {
        out.claim_status = "in_use";
    }
    constexpr uint64_t kFallbackMin = 0x0002'0000'0000ull;           // 8 GiB: above the game executable (~0x14b000000)
    constexpr uint64_t kFallbackMax = host::mem::kHostHeapWindowEnd; // 48 GiB: below CommittedBuffer synthetic VAs
    constexpr uint64_t kLimit = 1ull << 40;
    if (void* p = host::os::reserve_inaccessible_in_range(kFallbackMin, kFallbackMax, bytes, HostHeap::kBlockBytes)) {
        const uint64_t va = reinterpret_cast<uint64_t>(p);
        if ((va & (HostHeap::kBlockBytes - 1)) == 0 && va + bytes <= kLimit) {
            out.base = va;
            return out;
        }
        host::os::unmap(p, bytes);
    }
    out.fallback_os_error = host::os::vm_error();
    return out;
}

void release_imported_pages(void* pages, uint64_t bytes, bool is_window) {
    if (is_window)
        (void)host::os::release(reinterpret_cast<uint64_t>(pages), bytes);
    else
        (void)host::os::decommit_private(pages, bytes);
}

// Lock-free seqlock mirror of `HostHeap::device_blocks_` so concurrent `find_block_by_device()` calls across
// `gfxSubrender` threads never contend on `HostHeap::device_index_mu_` (`RtlAcquireSRWLockShared`). Up to
// `kInlineCap` (256, covering the full 4 GiB arena) sorted blocks live inline per live `HostHeap`; rare overflows
// (> 256 blocks or > `kMaxSlots` simultaneous heaps) fall back cleanly to `HostHeap::device_index_mu_`.
struct DeviceIndexSlot {
    static constexpr uint32_t kInlineCap = HostHeap::kMaxArenaBlocks;
    static constexpr uint32_t kMaxSpin = 64;
    struct AtomicBlock {
        std::atomic<uint64_t> device_address{0};
        std::atomic<uint64_t> size{0};
        std::atomic<uint64_t> guest_va{0};
    };
    std::atomic<const HostHeap*> owner{nullptr};
    std::atomic<uint64_t> seq{0}; // even = stable, odd = publishing / rebinding owner
    std::atomic<uint32_t> count{0};
    std::atomic<bool> overflow{false};
    AtomicBlock blocks[kInlineCap];
};

struct DeviceIndexRegistry {
    static constexpr size_t kMaxSlots = 4;
    host::os::CheckedMutex mu; // leaf lock: acquired only during initialize() / shutdown()
    DeviceIndexSlot slots[kMaxSlots];
};

DeviceIndexRegistry& device_index_registry() noexcept {
    // Immortal singleton: avoids static-destruction-order UB and guarantees lock-free readers never UAF during
    // teardown.
    static DeviceIndexRegistry* const reg = new DeviceIndexRegistry();
    return *reg;
}

DeviceIndexSlot* find_device_index_slot(const HostHeap* owner) noexcept {
    DeviceIndexRegistry& reg = device_index_registry();
    if (__builtin_expect(reg.slots[0].owner.load(std::memory_order_acquire) == owner, 1))
        return &reg.slots[0];
    for (size_t i = 1; i < DeviceIndexRegistry::kMaxSlots; ++i) {
        if (reg.slots[i].owner.load(std::memory_order_acquire) == owner)
            return &reg.slots[i];
    }
    return nullptr;
}

void claim_and_clear_device_index_slot(const HostHeap* owner) noexcept {
    DeviceIndexRegistry& reg = device_index_registry();
    host::os::CheckedLockGuard lk(reg.mu);
    DeviceIndexSlot* slot = nullptr;
    for (size_t i = 0; i < DeviceIndexRegistry::kMaxSlots; ++i) {
        if (reg.slots[i].owner.load(std::memory_order_relaxed) == owner) {
            slot = &reg.slots[i];
            break;
        }
        if (!slot && reg.slots[i].owner.load(std::memory_order_relaxed) == nullptr)
            slot = &reg.slots[i];
    }
    if (!slot)
        return;
    const uint64_t s = slot->seq.load(std::memory_order_relaxed);
    slot->seq.store(s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    slot->count.store(0u, std::memory_order_relaxed);
    slot->overflow.store(false, std::memory_order_relaxed);
    slot->owner.store(owner, std::memory_order_release);
    slot->seq.store(s + 2u, std::memory_order_release);
}

void release_device_index_slot(const HostHeap* owner) noexcept {
    DeviceIndexRegistry& reg = device_index_registry();
    host::os::CheckedLockGuard lk(reg.mu);
    for (size_t i = 0; i < DeviceIndexRegistry::kMaxSlots; ++i) {
        DeviceIndexSlot& slot = reg.slots[i];
        if (slot.owner.load(std::memory_order_relaxed) == owner) {
            const uint64_t s = slot.seq.load(std::memory_order_relaxed);
            slot.seq.store(s + 1u, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            slot.count.store(0u, std::memory_order_relaxed);
            slot.overflow.store(false, std::memory_order_relaxed);
            slot.owner.store(nullptr, std::memory_order_relaxed);
            slot.seq.store(s + 2u, std::memory_order_release);
            return;
        }
    }
}

template <typename ReadBlockFn>
void publish_device_index_locked(const HostHeap* owner, size_t n, ReadBlockFn&& read_block) noexcept {
    DeviceIndexSlot* slot = find_device_index_slot(owner);
    if (!slot)
        return;
    const uint64_t s = slot->seq.load(std::memory_order_relaxed);
    slot->seq.store(s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    if (n <= DeviceIndexSlot::kInlineCap) {
        for (size_t i = 0; i < n; ++i) {
            uint64_t dev = 0, sz = 0, gva = 0;
            read_block(i, dev, sz, gva);
            slot->blocks[i].device_address.store(dev, std::memory_order_relaxed);
            slot->blocks[i].size.store(sz, std::memory_order_relaxed);
            slot->blocks[i].guest_va.store(gva, std::memory_order_relaxed);
        }
        slot->count.store(static_cast<uint32_t>(n), std::memory_order_relaxed);
        slot->overflow.store(false, std::memory_order_relaxed);
    } else {
        slot->count.store(0u, std::memory_order_relaxed);
        slot->overflow.store(true, std::memory_order_relaxed);
    }
    slot->seq.store(s + 2u, std::memory_order_release);
}

bool find_block_by_device_lockfree(const HostHeap* owner, uint64_t dev_va, uint64_t& out_dev_lo, uint64_t& out_size,
                                   uint64_t& out_guest_lo, bool& out_found) noexcept {
    DeviceIndexSlot* slot = find_device_index_slot(owner);
    if (!slot)
        return false;
    for (uint32_t spin = 0; spin < DeviceIndexSlot::kMaxSpin; ++spin) {
        const uint64_t s0 = slot->seq.load(std::memory_order_acquire);
        if (s0 & 1u)
            continue;
        if (__builtin_expect(slot->owner.load(std::memory_order_relaxed) != owner, 0))
            return false;
        if (__builtin_expect(slot->overflow.load(std::memory_order_relaxed), 0))
            return false;
        const uint32_t n = slot->count.load(std::memory_order_relaxed);
        if (n > DeviceIndexSlot::kInlineCap)
            continue;
        uint32_t lo = 0, hi = n;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (dev_va < slot->blocks[mid].device_address.load(std::memory_order_relaxed))
                hi = mid;
            else
                lo = mid + 1u;
        }
        bool hit = false;
        uint64_t cand_dev = 0, cand_sz = 0, cand_guest = 0;
        if (lo > 0u) {
            const auto& blk = slot->blocks[lo - 1u];
            cand_dev = blk.device_address.load(std::memory_order_relaxed);
            cand_sz = blk.size.load(std::memory_order_relaxed);
            cand_guest = blk.guest_va.load(std::memory_order_relaxed);
            hit = (cand_dev != 0u && dev_va >= cand_dev && dev_va - cand_dev < cand_sz);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (__builtin_expect(slot->seq.load(std::memory_order_relaxed) == s0, 1)) {
            if (hit) {
                out_dev_lo = cand_dev;
                out_size = cand_sz;
                out_guest_lo = cand_guest;
            }
            out_found = hit;
            return true;
        }
    }
    return false;
}

} // namespace

HostHeap::~HostHeap() {
    shutdown();
}

void HostHeap::initialize(const Config& cfg) {
    shutdown();
    host::os::CheckedLockGuard lk(mu_);
    cfg_ = cfg;
    next_block_id_ = 1;
    retired_ = std::make_shared<RetiredQueue>();
    std::memset(slot_used_, 0, sizeof slot_used_);
    blocks_.clear();
    allocs_.clear();
    {
        host::os::CheckedExclusiveLock dlk(device_index_mu_);
        device_blocks_.clear();
        claim_and_clear_device_index_slot(this);
        min_dev_va_.store(UINT64_MAX, std::memory_order_release);
        max_dev_va_.store(0, std::memory_order_release);
    }
    live_bytes_.store(0, std::memory_order_relaxed);
    block_bytes_.store(0, std::memory_order_relaxed);
    alloc_count_.store(0, std::memory_order_relaxed);
    block_count_.store(0, std::memory_order_relaxed);
    pregrow_bg_allocs_.store(0, std::memory_order_relaxed);
    pregrow_stop_.store(false, std::memory_order_release);
    unplaced_lo_.store(UINT64_MAX, std::memory_order_relaxed);
    unplaced_hi_.store(0, std::memory_order_relaxed);
    unplaced_count_.store(0, std::memory_order_relaxed);

    backing_ = cfg_.has_placed && cfg_.map_memory2 && cfg_.unmap_memory2 ? Backing::Placed
               : !cfg_.has_placed && cfg_.require_below_40bit && cfg_.card && cfg_.card->can_import_host()
                   ? Backing::Imported
                   : Backing::Mapped;
    arena_claim_err_ = 0;
    arena_reserve_err_ = 0;
    if (in_arena()) {
        // Claimed now, before the game runs: OS-placed memory (Windows places bottom-up, the guest's VirtualAlloc
        // included) can never take the addresses later blocks need.
        const ArenaReservation ar = reserve_arena(kArenaBytes);
        if (ar.base) {
            arena_is_window_ = ar.is_window;
            arena_end_.store(ar.base + kArenaBytes, std::memory_order_relaxed);
            arena_base_.store(ar.base, std::memory_order_release);
            if (cfg_.directory)
                cfg_.directory->set_host_heap_range(ar.base, kArenaBytes, kBlockShift);
        } else {
            arena_claim_err_ = ar.claim_os_error;
            arena_reserve_err_ = ar.fallback_os_error;
            const host::os::VmRegion r = host::os::query(host::mem::kHostHeapWindowBase);
            static constexpr const char* kBacking[] = {"placed", "imported", "mapped"};
            static constexpr const char* kState[] = {"free", "reserved", "committed", "mapped"};
            DIAG(gpu_init_failed,
                 "type=host_heap_arena backing=%s window=0x%" PRIx64 "+0x%" PRIx64
                 " claim=%s claim_os_error=%d os_error=%d region=0x%" PRIx64 "+0x%" PRIx64 " alloc_base=0x%" PRIx64
                 " state=%s",
                 kBacking[static_cast<int>(backing_)], host::mem::kHostHeapWindowBase, kArenaBytes, ar.claim_status,
                 ar.claim_os_error, ar.fallback_os_error, r.base, r.size, r.alloc_base,
                 kState[static_cast<int>(r.state)]);
        }
    }
    initialized_ = true;
}

void HostHeap::shutdown() {
    stop_pregrow_worker();
    std::vector<Block*> to_free;
    uint64_t base = 0;
    bool was_window = false;
    {
        host::os::CheckedUniqueLock lk(mu_);
        if (!initialized_)
            return;
        initialized_ = false;
        lk.wait(alloc_cv_, [&]() HOST_REQUIRES(mu_) { return active_offlock_allocs_ == 0; });
        was_window = arena_is_window_;
        arena_is_window_ = false;
        if (retired_) {
            host::os::CheckedLockGuard rlk(retired_->mu);
            retired_->alive.store(false, std::memory_order_release);
            retired_->spans.clear();
            retired_->slots.clear();
        }
        retired_.reset();
        to_free.swap(blocks_);
        allocs_.clear();
        {
            host::os::CheckedExclusiveLock dlk(device_index_mu_);
            device_blocks_.clear();
            release_device_index_slot(this);
            min_dev_va_.store(UINT64_MAX, std::memory_order_release);
            max_dev_va_.store(0, std::memory_order_release);
        }
        std::memset(slot_used_, 0, sizeof slot_used_);
        base = arena_base_.exchange(0, std::memory_order_acq_rel);
        arena_end_.store(0, std::memory_order_release);
        unplaced_lo_.store(UINT64_MAX, std::memory_order_relaxed);
        unplaced_hi_.store(0, std::memory_order_relaxed);
        unplaced_count_.store(0, std::memory_order_relaxed);
        live_bytes_.store(0, std::memory_order_relaxed);
        block_bytes_.store(0, std::memory_order_relaxed);
        alloc_count_.store(0, std::memory_order_relaxed);
        block_count_.store(0, std::memory_order_relaxed);
    }
    for (Block* blk : to_free) {
        if (cfg_.directory) {
            if (in_arena())
                cfg_.directory->unregister_host_heap_block(blk->va, blk->size);
            else
                cfg_.directory->remove_general(blk->va, blk->size);
        }
        if (cfg_.on_block_removed)
            cfg_.on_block_removed(blk->va, blk->size, blk->device_address);
        if (backing_ == Backing::Placed) {
            VkMemoryUnmapInfo ui{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO};
            ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
            ui.memory = blk->memory;
            cfg_.unmap_memory2(cfg_.device, &ui);
        } else if (backing_ == Backing::Mapped && blk->memory) {
            vkUnmapMemory(cfg_.device, blk->memory);
        }
        if (blk->buffer)
            vkDestroyBuffer(cfg_.device, blk->buffer, nullptr);
        if (blk->memory && cfg_.card)
            cfg_.card->free(blk->memory); // an Imported block's pages go with the arena below
        delete blk;
    }
    if (cfg_.directory)
        cfg_.directory->clear_host_heap();
    if (base) {
        if (was_window) {
            (void)host::os::release_window(base);
            g_host_heap_window_in_use.store(false, std::memory_order_release);
        } else {
            host::os::unmap(reinterpret_cast<void*>(base), kArenaBytes);
        }
    }
}

bool HostHeap::contains(const void* ptr) const noexcept {
    if (!ptr)
        return false;
    const uint64_t va = reinterpret_cast<uint64_t>(ptr);
    const uint64_t base = arena_base_.load(std::memory_order_acquire);
    if (base && va >= base && va < arena_end_.load(std::memory_order_relaxed))
        return true;
    if (unplaced_count_.load(std::memory_order_acquire) == 0)
        return false;
    if (va < unplaced_lo_.load(std::memory_order_relaxed) || va >= unplaced_hi_.load(std::memory_order_relaxed))
        return false;
    if (cfg_.directory) {
        StorageObject obj{};
        if (cfg_.directory->lookup(va, 1, obj) && obj.kind == StorageKind::HostHeap)
            return true;
    }
    return false;
}

bool HostHeap::try_alloc_from_block_locked(Block* blk, uint64_t size, uint64_t align, uint64_t device_align,
                                           void*& out_ptr) {
    const bool align_dev = device_align > 1 && blk->device_address != 0;
    const uint64_t common_align = align_dev ? std::min(align, device_align) : 1;
    if (align_dev && (((blk->va ^ blk->device_address) & (common_align - 1)) != 0))
        return false;
    // Since va == device_address (mod min(align, device_align)) and both alignments are powers of two, rounding up
    // once against the address with the larger alignment requirement aligns both addresses simultaneously in O(1).
    const uint64_t align_base = (align_dev && device_align >= align) ? blk->device_address : blk->va;
    const uint64_t req_align = align_dev ? std::max(align, device_align) : align;
    for (auto it = blk->free_spans.begin(); it != blk->free_spans.end(); ++it) {
        const uint64_t span_off = it->first;
        const uint64_t span_len = it->second;
        const uint64_t abs_start = align_base + span_off;
        const uint64_t abs_aligned = (abs_start + req_align - 1) & ~(req_align - 1);
        if (abs_aligned < abs_start)
            continue;
        const uint64_t pad = abs_aligned - abs_start;
        if (pad > span_len || size > span_len - pad)
            continue;
        const uint64_t aligned = span_off + pad;
        const uint64_t tail_off = aligned + size;
        const uint64_t tail_len = (span_off + span_len) - tail_off;
        blk->free_spans.erase(it);
        if (pad > 0)
            blk->free_spans.emplace(span_off, pad);
        if (tail_len > 0)
            blk->free_spans.emplace(tail_off, tail_len);
        blk->live_count += 1;
        blk->live_bytes += size;
        const uint64_t va = blk->va + aligned;
        allocs_.emplace(va, AllocMeta{blk, aligned, size});
        live_bytes_.fetch_add(size, std::memory_order_relaxed);
        alloc_count_.fetch_add(1, std::memory_order_relaxed);
        out_ptr = reinterpret_cast<void*>(va);
        return true;
    }
    return false;
}

void HostHeap::return_span_locked(Block* blk, uint64_t off, uint64_t len) {
    auto next = blk->free_spans.lower_bound(off);
    if (next != blk->free_spans.end() && off + len == next->first) {
        len += next->second;
        next = blk->free_spans.erase(next);
    }
    if (next != blk->free_spans.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == off) {
            off = prev->first;
            len += prev->second;
            blk->free_spans.erase(prev);
        }
    }
    blk->free_spans.emplace(off, len);
}

void HostHeap::drain_retired_locked() {
    if (!retired_)
        return;
    std::vector<RetiredSpan> done;
    std::vector<std::pair<uint32_t, uint32_t>> slots;
    {
        host::os::CheckedLockGuard rlk(retired_->mu);
        done.swap(retired_->spans);
        slots.swap(retired_->slots);
    }
    for (auto [begin, count] : slots)
        for (uint32_t i = 0; i < count; ++i)
            slot_used_[begin + i] = false;
    if (done.empty())
        return;
    for (const RetiredSpan& s : done) {
        for (Block* blk : blocks_) {
            if (blk->id == s.block_id) {
                if (blk->pending_free_count > 0)
                    --blk->pending_free_count;
                return_span_locked(blk, s.offset, s.size);
                break;
            }
        }
    }
    // Keep at least one warm 16 MiB block; return additional wholly idle blocks once all freed spans retired.
    for (size_t i = 0; i < blocks_.size() && blocks_.size() > 1;) {
        Block* blk = blocks_[i];
        if (blk->live_count == 0 && blk->pending_free_count == 0 && !blk->notifying_add) {
            release_block_locked(blk, /*immediate=*/false);
        } else {
            ++i;
        }
    }
}

HostHeap::Block* HostHeap::create_block_unlocked(uint64_t block_size, uint64_t arena_va, uint32_t slot_begin,
                                                 uint32_t need_slots, bool is_window, std::string& out_why) {
    auto refuse = [&](const char* reason) -> Block* {
        out_why = reason;
        return nullptr;
    };
    VkExternalMemoryBufferCreateInfo ext_buf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBuffer buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    if (backing_ == Backing::Imported)
        bi.pNext = &ext_buf;
    bi.size = block_size;
    bi.usage = cfg_.usage;
    cfg_.card->share_between_queues(bi);
    if (vkCreateBuffer(cfg_.device, &bi, nullptr, &buf) != VK_SUCCESS)
        return refuse("create_buffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(cfg_.device, buf, &req);
    auto refuse_buffer = [&](const char* reason, VkDeviceMemory mem = VK_NULL_HANDLE) -> Block* {
        vkDestroyBuffer(cfg_.device, buf, nullptr);
        if (mem)
            cfg_.card->free(mem);
        return refuse(reason);
    };

    void* mapped = nullptr;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (backing_ == Backing::Imported) {
        if (req.size > block_size)
            return refuse_buffer("import_size");
        bool committed = false;
        const char* commit_vm = "private";
        if (is_window) {
            const host::os::VmResult cr = host::os::commit(arena_va, block_size, host::os::Access::read_write);
            committed = (cr == host::os::VmResult::ok);
            commit_vm = host::os::to_string(cr);
        } else {
            committed =
                host::os::commit_private(reinterpret_cast<void*>(arena_va), block_size, host::os::Access::read_write);
        }
        if (!committed) {
            const int err = host::os::vm_error();
            const host::os::VmRegion r = host::os::query(arena_va);
            static constexpr const char* kState[] = {"free", "reserved", "committed", "mapped"};
            char msg[256];
            std::snprintf(msg, sizeof msg,
                          "commit vm=%s os_error=%d va=0x%" PRIx64 " region=0x%" PRIx64 "+0x%" PRIx64
                          " alloc_base=0x%" PRIx64 " state=%s arena=0x%" PRIx64,
                          commit_vm, err, arena_va, r.base, r.size, r.alloc_base, kState[static_cast<int>(r.state)],
                          arena_base_.load(std::memory_order_relaxed));
            return refuse_buffer(msg);
        }
        CardMemory::HostImport in;
        in.site = "host_heap";
        in.host = reinterpret_cast<void*>(arena_va);
        in.bytes = block_size;
        in.type_bits = req.memoryTypeBits;
        in.preferred_type = cfg_.mem_type;
        if (cfg_.card->import_host(in, &mem) != VK_SUCCESS) {
            release_imported_pages(reinterpret_cast<void*>(arena_va), block_size, is_window);
            return refuse_buffer("import");
        }
        mapped = in.host;
    } else {
        if (!(req.memoryTypeBits & (1u << cfg_.mem_type)))
            return refuse_buffer("memory_type");
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &flags;
        ai.allocationSize = std::max<uint64_t>(req.size, block_size);
        ai.memoryTypeIndex = cfg_.mem_type;
        if (cfg_.card->allocate(MemClass::SysMem, ai, &mem) != VK_SUCCESS)
            return refuse_buffer("allocate");
    }
    if (vkBindBufferMemory(cfg_.device, buf, mem, 0) != VK_SUCCESS) {
        if (backing_ == Backing::Imported) {
            vkDestroyBuffer(cfg_.device, buf, nullptr);
            cfg_.card->free(mem);
            release_imported_pages(mapped, block_size, is_window);
            return refuse("bind");
        }
        return refuse_buffer("bind", mem);
    }
    if (backing_ == Backing::Placed) {
        VkMemoryMapPlacedInfoEXT pinfo{VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT};
        pinfo.pPlacedAddress = reinterpret_cast<void*>(arena_va);
        VkMemoryMapInfo mi{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO};
        mi.pNext = &pinfo;
        mi.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
        mi.memory = mem;
        mi.offset = 0;
        mi.size = VK_WHOLE_SIZE;
        if (cfg_.map_memory2(cfg_.device, &mi, &mapped) != VK_SUCCESS || mapped != reinterpret_cast<void*>(arena_va))
            return refuse_buffer("map_placed", mem);
    } else if (backing_ == Backing::Mapped) {
        if (vkMapMemory(cfg_.device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS || !mapped)
            return refuse_buffer("map", mem);
        const uint64_t mapped_va = reinterpret_cast<uint64_t>(mapped);
        if (cfg_.require_below_40bit && (mapped_va > (1ull << 40) || block_size > (1ull << 40) - mapped_va)) {
            vkUnmapMemory(cfg_.device, mem);
            return refuse_buffer("map_above_40bit", mem);
        }
    }

    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = buf;
    const uint64_t bda = vkGetBufferDeviceAddress(cfg_.device, &da);

    auto* blk = new Block;
    blk->va = reinterpret_cast<uint64_t>(mapped);
    blk->size = block_size;
    blk->slot_begin = slot_begin;
    blk->slot_count = in_arena() ? need_slots : 0;
    blk->buffer = buf;
    blk->memory = mem;
    blk->device_address = bda;
    blk->free_spans.emplace(0, block_size);
    return blk;
}

void HostHeap::destroy_unused_block_unlocked(Block* blk, bool is_window) {
    if (!blk)
        return;
    if (backing_ == Backing::Placed) {
        VkMemoryUnmapInfo ui{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO};
        ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
        ui.memory = blk->memory;
        cfg_.unmap_memory2(cfg_.device, &ui);
    } else if (backing_ == Backing::Mapped && blk->memory) {
        vkUnmapMemory(cfg_.device, blk->memory);
    }
    if (blk->buffer)
        vkDestroyBuffer(cfg_.device, blk->buffer, nullptr);
    if (blk->memory && cfg_.card)
        cfg_.card->free(blk->memory);
    if (backing_ == Backing::Imported)
        release_imported_pages(reinterpret_cast<void*>(blk->va), blk->size, is_window);
    delete blk;
}

void HostHeap::install_block_locked(Block* blk, CreatedBlockInfo& out_notify) {
    blk->id = next_block_id_++;
    if (!in_arena()) {
        const uint64_t blo = blk->va;
        const uint64_t bhi = blk->va + blk->size;
        uint64_t cur_lo = unplaced_lo_.load(std::memory_order_relaxed);
        while (blo < cur_lo && !unplaced_lo_.compare_exchange_weak(cur_lo, blo, std::memory_order_relaxed)) {
        }
        uint64_t cur_hi = unplaced_hi_.load(std::memory_order_relaxed);
        while (bhi > cur_hi && !unplaced_hi_.compare_exchange_weak(cur_hi, bhi, std::memory_order_relaxed)) {
        }
        unplaced_count_.fetch_add(1, std::memory_order_release);
    }

    blocks_.push_back(blk);
    if (blk->device_address) {
        {
            host::os::CheckedExclusiveLock dlk(device_index_mu_);
            const DeviceBlock entry{blk->device_address, blk->size, blk->va};
            auto it = std::lower_bound(
                device_blocks_.begin(), device_blocks_.end(), entry.device_address,
                [](const DeviceBlock& db, uint64_t addr) noexcept { return db.device_address < addr; });
            device_blocks_.insert(it, entry);
            const DeviceBlock* const blocks = device_blocks_.data();
            publish_device_index_locked(this, device_blocks_.size(),
                                        [blocks](size_t i, uint64_t& dev, uint64_t& sz, uint64_t& gva) noexcept {
                                            const DeviceBlock& db = blocks[i];
                                            dev = db.device_address;
                                            sz = db.size;
                                            gva = db.guest_va;
                                        });
        }
        const uint64_t cur_min = min_dev_va_.load(std::memory_order_relaxed);
        if (blk->device_address < cur_min)
            min_dev_va_.store(blk->device_address, std::memory_order_release);
        const uint64_t end_bda = blk->device_address + blk->size;
        const uint64_t cur_max = max_dev_va_.load(std::memory_order_relaxed);
        if (end_bda > cur_max)
            max_dev_va_.store(end_bda, std::memory_order_release);
    }
    block_bytes_.fetch_add(blk->size, std::memory_order_relaxed);
    block_count_.fetch_add(1, std::memory_order_relaxed);

    if (cfg_.directory) {
        StorageObject obj{};
        obj.guest_va = blk->va;
        obj.bytes = blk->size;
        obj.buffer = blk->buffer;
        obj.buffer_offset = 0;
        obj.device_address = blk->device_address;
        obj.storage_class = StorageClass::HostHeap;
        obj.kind = StorageKind::HostHeap;
        obj.row = Row::Shared;
        if (in_arena())
            cfg_.directory->register_host_heap_block(obj);
        else
            cfg_.directory->upsert_general(obj);
    }
    out_notify = {blk->va, blk->size, blk->device_address};
}

HostHeap::Block* HostHeap::allocate_block_unlocked(uint64_t min_bytes, std::string& out_why,
                                                   CreatedBlockInfo& out_notify) {
    auto refuse = [&](const char* reason) -> Block* {
        out_why = reason;
        return nullptr;
    };
    if (!initialized_ || !cfg_.device || !cfg_.card || cfg_.mem_type == UINT32_MAX)
        return refuse("not_initialized");
    if (min_bytes > kArenaBytes)
        return refuse("larger_than_arena");
    const uint64_t block_size = std::max<uint64_t>(kBlockBytes, (min_bytes + kBlockBytes - 1) & ~(kBlockBytes - 1));
    const uint32_t need_slots = static_cast<uint32_t>(block_size >> kBlockShift);

    // Reserve arena slots under mu_ before unlocking so concurrent callers/pre-grow never collide on the same VA.
    uint64_t arena_va = 0;
    uint32_t slot_begin = 0;
    if (in_arena()) {
        const uint64_t base = arena_base_.load(std::memory_order_relaxed);
        if (!base) {
            char msg[128];
            std::snprintf(msg, sizeof msg, "arena_not_reserved claim_os_error=%d os_error=%d", arena_claim_err_,
                          arena_reserve_err_);
            return refuse(msg);
        }
        uint32_t run = 0;
        for (uint32_t i = 0; i < kMaxArenaBlocks && !arena_va; ++i) {
            run = slot_used_[i] ? 0 : run + 1;
            if (run == need_slots) {
                slot_begin = i + 1 - need_slots;
                arena_va = base + (static_cast<uint64_t>(slot_begin) << kBlockShift);
            }
        }
        if (!arena_va)
            return refuse("arena_full");
        for (uint32_t s = 0; s < need_slots; ++s)
            slot_used_[slot_begin + s] = true;
    }

    const bool is_window = arena_is_window_;
    ++active_offlock_allocs_;
    mu_.unlock();
    Block* blk = nullptr;
    try {
        blk = create_block_unlocked(block_size, arena_va, slot_begin, need_slots, is_window, out_why);
    } catch (...) {
        mu_.lock();
        if (in_arena()) {
            for (uint32_t s = 0; s < need_slots; ++s)
                slot_used_[slot_begin + s] = false;
        }
        if (--active_offlock_allocs_ == 0)
            alloc_cv_.notify_all();
        throw;
    }
    mu_.lock();

    if (!blk || !initialized_) {
        const bool was_shutdown = (blk != nullptr);
        if (blk) {
            // Keep slot_used_ and active_offlock_allocs_ held until Vulkan objects and mappings are torn down
            // so neither a foreground allocation nor shutdown can overlap or race with cleanup.
            mu_.unlock();
            try {
                destroy_unused_block_unlocked(blk, is_window);
            } catch (...) {
                mu_.lock();
                if (in_arena()) {
                    for (uint32_t s = 0; s < need_slots; ++s)
                        slot_used_[slot_begin + s] = false;
                }
                if (--active_offlock_allocs_ == 0)
                    alloc_cv_.notify_all();
                throw;
            }
            mu_.lock();
        }
        // Release slot/offlock tracking before any throwing string assignment so shutdown() can never deadlock.
        if (in_arena()) {
            for (uint32_t s = 0; s < need_slots; ++s)
                slot_used_[slot_begin + s] = false;
        }
        if (--active_offlock_allocs_ == 0)
            alloc_cv_.notify_all();
        if (was_shutdown)
            out_why = "shutdown";
        return nullptr;
    }
    try {
        install_block_locked(blk, out_notify);
    } catch (...) {
        if (--active_offlock_allocs_ == 0)
            alloc_cv_.notify_all();
        throw;
    }
    if (--active_offlock_allocs_ == 0)
        alloc_cv_.notify_all();
    return blk;
}

void HostHeap::maybe_request_pregrow_locked() {
    if (!initialized_ || pregrow_stop_.load(std::memory_order_acquire))
        return;
    uint64_t total_free = 0;
    for (const Block* blk : blocks_) {
        if (blk->live_count == 0 && blk->pending_free_count == 0)
            return; // already have a warm empty block
        total_free += (blk->size > blk->live_bytes) ? (blk->size - blk->live_bytes) : 0;
    }
    // Pre-grow lazily once total free space drops below 25% of one 16 MiB block (>=75% occupied).
    if (total_free >= kBlockBytes / 4)
        return;
    request_pregrow_async();
}

void HostHeap::request_pregrow_async() {
    host::os::CheckedLockGuard plk(pregrow_mu_);
    if (pregrow_stop_.load(std::memory_order_acquire) || pregrow_queued_ || pregrow_inflight_)
        return;
    const uint32_t me = os::process_id();
    if (!pregrow_thread_.joinable() || pregrow_pid_ != me) {
        if (pregrow_thread_.joinable())
            pregrow_thread_.detach();
        pregrow_stop_.store(false, std::memory_order_release);
        pregrow_pid_ = me;
        pregrow_thread_ = std::thread([this] { pregrow_worker_loop(); });
    }
    pregrow_queued_ = true;
    pregrow_cv_.notify_one();
}

void HostHeap::stop_pregrow_worker() {
    std::thread t;
    {
        host::os::CheckedLockGuard plk(pregrow_mu_);
        pregrow_stop_.store(true, std::memory_order_release);
        pregrow_queued_ = false;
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

void HostHeap::wait_pregrow_idle_for_test() {
    host::os::CheckedUniqueLock plk(pregrow_mu_);
    if (pregrow_pid_ != os::process_id() || !pregrow_thread_.joinable())
        return;
    plk.wait(pregrow_idle_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
        return pregrow_stop_.load(std::memory_order_acquire) || (!pregrow_queued_ && !pregrow_inflight_);
    });
}

void HostHeap::pregrow_worker_loop() {
#ifdef __linux__
    (void)syscall(SYS_arch_prctl, ARCH_SET_GS, 0ul);
#endif
    os::set_current_thread_name("host-heap-grow");
    for (;;) {
        {
            host::os::CheckedUniqueLock plk(pregrow_mu_);
            plk.wait(pregrow_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
                return pregrow_stop_.load(std::memory_order_acquire) || pregrow_queued_;
            });
            if (pregrow_stop_.load(std::memory_order_acquire))
                return;
            pregrow_queued_ = false;
            pregrow_inflight_ = true;
        }
        CreatedBlockInfo notify{};
        {
            uint64_t arena_va = 0;
            uint32_t slot_begin = 0;
            bool is_window = false;
            bool proceed = false;
            {
                host::os::CheckedLockGuard lk(mu_);
                if (initialized_ && !pregrow_stop_.load(std::memory_order_acquire)) {
                    bool has_empty = false;
                    uint64_t total_free = 0;
                    for (const Block* b : blocks_) {
                        if (b->live_count == 0 && b->pending_free_count == 0) {
                            has_empty = true;
                            break;
                        }
                        total_free += (b->size > b->live_bytes) ? (b->size - b->live_bytes) : 0;
                    }
                    if (!has_empty && total_free < kBlockBytes / 4) {
                        if (in_arena()) {
                            const uint64_t base = arena_base_.load(std::memory_order_relaxed);
                            if (base) {
                                for (uint32_t i = 0; i < kMaxArenaBlocks; ++i) {
                                    if (!slot_used_[i]) {
                                        slot_begin = i;
                                        slot_used_[i] = true;
                                        arena_va = base + (static_cast<uint64_t>(i) << kBlockShift);
                                        proceed = true;
                                        break;
                                    }
                                }
                            }
                        } else {
                            proceed = true;
                        }
                    }
                    if (proceed) {
                        is_window = arena_is_window_;
                        ++active_offlock_allocs_;
                    }
                }
            }
            if (proceed) {
                std::string dummy_why;
                Block* blk = create_block_unlocked(kBlockBytes, arena_va, slot_begin, 1u, is_window, dummy_why);
                bool kept = false;
                Block* kept_blk = nullptr;
                {
                    host::os::CheckedLockGuard lk(mu_);
                    if (blk && initialized_ && !pregrow_stop_.load(std::memory_order_acquire)) {
                        bool has_empty = false;
                        for (const Block* b : blocks_) {
                            if (b->live_count == 0 && b->pending_free_count == 0) {
                                has_empty = true;
                                break;
                            }
                        }
                        if (!has_empty) {
                            if (cfg_.on_block_added)
                                blk->notifying_add = true;
                            install_block_locked(blk, notify);
                            pregrow_bg_allocs_.fetch_add(1, std::memory_order_relaxed);
                            kept = true;
                            kept_blk = blk;
                        }
                    }
                    if (kept || !blk) {
                        if (!kept && in_arena())
                            slot_used_[slot_begin] = false;
                        if (--active_offlock_allocs_ == 0)
                            alloc_cv_.notify_all();
                    }
                }
                if (blk && !kept) {
                    // Destroy outside mu_ while slot_used_[slot_begin] and active_offlock_allocs_ remain held so no
                    // foreground allocation or shutdown can overlap the live mapping or race teardown.
                    destroy_unused_block_unlocked(blk, is_window);
                    host::os::CheckedLockGuard lk(mu_);
                    if (in_arena())
                        slot_used_[slot_begin] = false;
                    if (--active_offlock_allocs_ == 0)
                        alloc_cv_.notify_all();
                }
                if (kept_blk && notify.va && cfg_.on_block_added) {
                    cfg_.on_block_added(notify.va, notify.size, notify.device_address);
                    host::os::CheckedLockGuard lk(mu_);
                    if (initialized_)
                        kept_blk->notifying_add = false;
                }
                notify = {};
            }
        }
        if (notify.va && cfg_.on_block_added)
            cfg_.on_block_added(notify.va, notify.size, notify.device_address);
        {
            host::os::CheckedLockGuard plk(pregrow_mu_);
            pregrow_inflight_ = false;
            pregrow_idle_cv_.notify_all();
        }
    }
}

void HostHeap::release_block_locked(Block* blk, bool immediate) {
    std::erase(blocks_, blk);
    if (blk->device_address) {
        host::os::CheckedExclusiveLock dlk(device_index_mu_);
        std::erase_if(device_blocks_, [blk](const DeviceBlock& db) {
            return db.device_address == blk->device_address && db.guest_va == blk->va;
        });
        const DeviceBlock* const blocks = device_blocks_.data();
        publish_device_index_locked(this, device_blocks_.size(),
                                    [blocks](size_t i, uint64_t& dev, uint64_t& sz, uint64_t& gva) noexcept {
                                        const DeviceBlock& db = blocks[i];
                                        dev = db.device_address;
                                        sz = db.size;
                                        gva = db.guest_va;
                                    });
        if (device_blocks_.empty()) {
            min_dev_va_.store(UINT64_MAX, std::memory_order_release);
            max_dev_va_.store(0, std::memory_order_release);
        }
    }
    block_bytes_.fetch_sub(blk->size, std::memory_order_relaxed);
    block_count_.fetch_sub(1, std::memory_order_relaxed);
    if (cfg_.directory) {
        if (in_arena())
            cfg_.directory->unregister_host_heap_block(blk->va, blk->size);
        else
            cfg_.directory->remove_general(blk->va, blk->size);
    }
    if (cfg_.on_block_removed)
        cfg_.on_block_removed(blk->va, blk->size, blk->device_address);

    // Placed: the map goes now, so its slots are free now. Imported: the pages stay committed (the driver holds them)
    // until the memory is freed; its slots are free after that (drain_retired_locked). Mapped: the map goes now.
    if (backing_ == Backing::Placed) {
        VkMemoryUnmapInfo ui{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO};
        ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
        ui.memory = blk->memory;
        cfg_.unmap_memory2(cfg_.device, &ui);
        for (uint32_t s = 0; s < blk->slot_count; ++s)
            slot_used_[blk->slot_begin + s] = false;
    } else if (backing_ == Backing::Mapped) {
        if (blk->memory)
            vkUnmapMemory(cfg_.device, blk->memory);
        unplaced_count_.fetch_sub(1, std::memory_order_release);
    }

    const VkBuffer buf = blk->buffer;
    const VkDeviceMemory mem = blk->memory;
    const bool imported = backing_ == Backing::Imported;
    const bool is_window = arena_is_window_;
    const uint32_t slot_begin = blk->slot_begin, slot_count = blk->slot_count;
    void* const pages = reinterpret_cast<void*>(blk->va);
    const uint64_t bytes = blk->size;
    delete blk;

    if (!immediate && cfg_.defer_destroy) {
        std::function<void()> after_free;
        if (imported)
            after_free = [q = retired_, pages, bytes, slot_begin, slot_count, is_window] {
                host::os::CheckedLockGuard rlk(q->mu);
                if (!q->alive.load(std::memory_order_acquire))
                    return; // shut down: the arena went with the heap
                release_imported_pages(pages, bytes, is_window);
                q->slots.emplace_back(slot_begin, slot_count);
            };
        cfg_.defer_destroy([card = cfg_.card, mem, buf, after_free = std::move(after_free)]() mutable {
            if (card)
                card->free_async(mem, buf, std::move(after_free));
        });
    } else {
        if (buf)
            vkDestroyBuffer(cfg_.device, buf, nullptr);
        if (mem && cfg_.card)
            cfg_.card->free(mem);
        if (imported) {
            release_imported_pages(pages, bytes, is_window);
            for (uint32_t s = 0; s < slot_count; ++s)
                slot_used_[slot_begin + s] = false;
        }
    }
}

// Names why an allocation was refused (gfx.alloc_refused) with the heap's state; a diagnostic run stops here instead.
uint64_t HostHeap::largest_free_locked() const {
    uint64_t largest = 0;
    for (const Block* blk : blocks_)
        for (const auto& [off, len] : blk->free_spans)
            largest = std::max(largest, len);
    return largest;
}

uint64_t HostHeap::largest_free() const {
    host::os::CheckedLockGuard lk(mu_);
    return largest_free_locked();
}

void* HostHeap::refuse_locked(const char* why, uint64_t size, uint64_t align) {
    const uint64_t largest = largest_free_locked();
    const uint64_t used = live_bytes_.load(std::memory_order_relaxed);
    const uint64_t held = block_bytes_.load(std::memory_order_relaxed);
    static constexpr const char* kBacking[] = {"placed", "imported", "mapped"};
    DIAG(gfx_alloc_refused,
         "allocator=host_heap backing=%s reason=%s bytes=%" PRIu64 " align=%" PRIu64 " used=%" PRIu64 " free=%" PRIu64
         " largest_free=%" PRIu64 " blocks=%zu",
         kBacking[static_cast<int>(backing_)], why, size, align, used, held > used ? held - used : 0, largest,
         blocks_.size());
    if (cfg_.stop_on_refusal)
        DIAG_STOP(gpu_stop, host::kUnimplementedExitCode,
                  "component=memory text=\"HostHeap refused %" PRIu64 " bytes (align %" PRIu64 "): %s\"", size, align,
                  why);
    return nullptr;
}

void* HostHeap::alloc(uint64_t size, uint64_t align, uint64_t device_align) {
    CreatedBlockInfo notify{};
    void* out = nullptr;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (align > (1ull << 30) || device_align > (1ull << 30) || size > kArenaBytes)
            return refuse_locked("bad_request", size, std::max(align, device_align));
        if (!size)
            size = 16;
        if (align < 16)
            align = 16;
        if (!std::has_single_bit(align))
            align = std::bit_ceil(align);
        if (device_align && !std::has_single_bit(device_align))
            device_align = std::bit_ceil(device_align);
        size = (size + 15) & ~15ull;

        if (!initialized_)
            return refuse_locked("not_initialized", size, std::max(align, device_align));
        drain_retired_locked();
        for (Block* blk : blocks_) {
            if (try_alloc_from_block_locked(blk, size, align, device_align, out)) {
                maybe_request_pregrow_locked();
                return out;
            }
        }
        const uint64_t req_align = std::max(align, device_align);
        const uint64_t min_bytes = size + (req_align > kBlockBytes ? req_align : 0);
        std::string why;
        Block* blk = allocate_block_unlocked(std::max(size + req_align, min_bytes), why, notify);
        if (!blk)
            return refuse_locked(why.c_str(), size, req_align);
        if (!try_alloc_from_block_locked(blk, size, align, device_align, out))
            out = refuse_locked("fresh_block_too_small", size, req_align);
        else
            maybe_request_pregrow_locked();
    }
    if (notify.va && cfg_.on_block_added)
        cfg_.on_block_added(notify.va, notify.size, notify.device_address);
    return out;
}

bool HostHeap::free(void* ptr) {
    if (!contains(ptr))
        return false;
    const uint64_t va = reinterpret_cast<uint64_t>(ptr);
    std::function<void(std::function<void()>)> defer_fn;
    std::shared_ptr<RetiredQueue> q;
    uint64_t block_id = 0;
    uint64_t off = 0;
    uint64_t len = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (!initialized_)
            return false;
        drain_retired_locked();
        auto it = allocs_.find(va);
        if (it == allocs_.end())
            return false;
        Block* blk = it->second.block;
        off = it->second.offset;
        len = it->second.size;
        allocs_.erase(it);

        blk->live_count -= 1;
        blk->live_bytes -= len;
        live_bytes_.fetch_sub(len, std::memory_order_relaxed);
        alloc_count_.fetch_sub(1, std::memory_order_relaxed);

        if (cfg_.defer_destroy && retired_) {
            // Defer span reuse and empty-block teardown until in-flight GPU work retires (avoids premature
            // Pool-0 / READBACK aliasing while earlier command lists still reference this span).
            blk->pending_free_count += 1;
            block_id = blk->id;
            q = retired_;
            defer_fn = cfg_.defer_destroy;
        } else {
            return_span_locked(blk, off, len);
            if (blk->live_count == 0 && blk->pending_free_count == 0 && !blk->notifying_add && blocks_.size() > 1)
                release_block_locked(blk, /*immediate=*/true);
        }
    }
    if (defer_fn && q) {
        defer_fn([q = std::move(q), block_id, off, len] {
            host::os::CheckedLockGuard rlk(q->mu);
            if (q->alive.load(std::memory_order_acquire))
                q->spans.push_back({block_id, off, len});
        });
    }
    return true;
}

bool HostHeap::find_block_by_device(uint64_t dev_va, uint64_t& out_dev_lo, uint64_t& out_size,
                                    uint64_t& out_guest_lo) const {
    const uint64_t lo_bound = min_dev_va_.load(std::memory_order_acquire);
    const uint64_t hi_bound = max_dev_va_.load(std::memory_order_acquire);
    if (dev_va < lo_bound || dev_va >= hi_bound)
        return false;
    bool found = false;
    if (__builtin_expect(find_block_by_device_lockfree(this, dev_va, out_dev_lo, out_size, out_guest_lo, found), 1))
        return found;
    host::os::CheckedSharedLock dlk(device_index_mu_);
    if (device_blocks_.empty())
        return false;
    auto it = std::upper_bound(device_blocks_.begin(), device_blocks_.end(), dev_va,
                               [](uint64_t addr, const DeviceBlock& db) noexcept { return addr < db.device_address; });
    if (it == device_blocks_.begin())
        return false;
    --it;
    if (it->device_address && dev_va >= it->device_address && dev_va - it->device_address < it->size) {
        out_dev_lo = it->device_address;
        out_size = it->size;
        out_guest_lo = it->guest_va;
        return true;
    }
    return false;
}

} // namespace host::gfx::memory
