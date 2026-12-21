#include "gfx/memory/image_heap.h"
#include "os/clock.h"
#include "os/thread.h"
#ifdef __linux__
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cassert>

namespace host::gfx::memory {

namespace {

void update_peak_slack(ImageHeap::ClassStats& cs) {
    const uint64_t slack = cs.partial_slack_bytes + cs.empty_block_bytes;
    if (slack > cs.peak_slack_bytes)
        cs.peak_slack_bytes = slack;
}

uint64_t default_block_bytes(uint8_t size_class, uint8_t sub_pool = 0) noexcept {
    if (size_class == 4 && sub_pool == 1)
        return ImageHeap::kStreamedOversizeBlockBytes;
    switch (size_class) {
    case 0:
        return ImageHeap::kSmallBlockBytes;
    case 1:
        return ImageHeap::kSubMediumBlockBytes;
    case 2:
        return ImageHeap::kMediumBlockBytes;
    case 3:
        return ImageHeap::kLargeBlockBytes;
    default:
        return ImageHeap::kMaxBlockBytes;
    }
}

uint64_t streamed_compact_slab_bytes(uint8_t size_class, uint8_t sub_pool, uint64_t req_size) noexcept {
    if (size_class == 4 && sub_pool == 1)
        return ImageHeap::kStreamedOversizeBlockBytes;
    switch (size_class) {
    case 0:
        return ImageHeap::kStreamedSmallBlockBytes;
    case 1:
        return ImageHeap::kStreamedSubMediumBlockBytes;
    case 2:
        return ImageHeap::kStreamedMediumBlockBytes;
    case 3:
        return ImageHeap::kStreamedLargeBlockBytes;
    default:
        return (req_size > 0 && req_size <= (4ull << 20)) ? ImageHeap::kStreamedCriticalMidMaxBlockBytes
                                                          : ImageHeap::kStreamedMaxBlockBytes;
    }
}

uint64_t streamed_large_vram_slab_bytes(uint8_t size_class, uint8_t sub_pool) noexcept {
    if (size_class == 4 && sub_pool == 1)
        return ImageHeap::kStreamedOversizeBlockBytes;
    switch (size_class) {
    case 0:
        return ImageHeap::kStreamedLargeVramSmallBlockBytes;
    case 1:
        return ImageHeap::kStreamedLargeVramSubMediumBlockBytes;
    case 2:
        return ImageHeap::kStreamedLargeVramMediumBlockBytes;
    case 3:
        return ImageHeap::kStreamedLargeVramLargeBlockBytes;
    default:
        return ImageHeap::kStreamedLargeVramMaxBlockBytes;
    }
}

bool streamed_critical(const CardMemory::PressureState& ps) noexcept {
    return ps.valid && (ps.under_pressure || ps.available_bytes <= std::min<uint64_t>(512ull << 20, ps.budget / 8));
}

// Target pre-grown spare count for a Streamed reserve bucket of `cap` bytes.
// Oversize 64 MiB slabs are recycled on free() but never speculatively pre-grown.
uint32_t streamed_reserve_target(uint64_t cap) noexcept {
    if (cap >= ImageHeap::kStreamedOversizeBlockBytes)
        return 0;
    if (cap <= (4ull << 20))
        return 2; // 4 MiB bucket is shared across <=64K, <=256K, <=512K, and <=1M (8 MiB total)
    return 1;     // 8 MiB bucket (<=2M) and 16 MiB bucket (<=8M): 1 warm spare each (24 MiB -> 32 MiB total)
}

uint32_t streamed_reserve_max(uint64_t cap, bool critical) noexcept {
    if (cap >= ImageHeap::kStreamedOversizeBlockBytes)
        return critical ? 0u : 1u;
    if (critical)
        return 1u;
    if (cap <= (4ull << 20))
        return 3u;
    if (cap <= (8ull << 20))
        return 2u;
    return 1u;
}

// High-slack check for shedding excess empty Streamed slabs in free(): once the reserve bucket already holds its
// target spare count, immediately evict additional emptied slabs when the set has >= 4 slabs with > 25% slack
// (>= max(8 MiB, 2*emptied_cap)) or >= 2 slabs whose remaining occupied blocks already hold >= 1 full slab of holes
// and are > 50% empty.
bool should_shed_empty_streamed(MemClass cls, size_t set_blocks, uint64_t set_block_bytes, uint64_t set_used_bytes,
                                uint64_t emptied_cap) noexcept {
    if (cls != MemClass::Streamed)
        return false;
    const uint64_t slack = set_block_bytes > set_used_bytes ? set_block_bytes - set_used_bytes : 0;
    const uint64_t min_slack = std::max<uint64_t>(8ull << 20, emptied_cap * 2);
    if (set_blocks >= 4 && slack >= min_slack && slack * 4 > set_block_bytes)
        return true;
    if (set_blocks >= 2 && set_block_bytes > emptied_cap) {
        const uint64_t occ_block_bytes = set_block_bytes - emptied_cap;
        const uint64_t occ_slack = occ_block_bytes > set_used_bytes ? occ_block_bytes - set_used_bytes : 0;
        if (occ_slack >= emptied_cap && occ_slack * 2 > occ_block_bytes)
            return true;
    }
    return false;
}

// Upper bound (exclusive) on target size_class for Streamed cross-class hole reuse.
// Permanent/downgraded base-mip classes (<=64 KiB, <=256 KiB) must NOT spill into evictable fine-mip slabs
// (<=1 MiB, <=2 MiB, <=8 MiB) under normal, tight, or critical VRAM pressure — otherwise downgraded base mips re-pin
// draining fine-mip slabs alive across eviction waves. Only when approaching the driver's VkDeviceMemory object cap
// (`at_block_cap`) or recovering from an allocation failure do classes 0..1 fall back into classes 2..3.
uint8_t cross_class_upper_bound(uint8_t size_class, bool at_block_cap) noexcept {
    if (at_block_cap)
        return (size_class <= 2) ? 4 : 5;
    if (size_class <= 1)
        return 2; // sc=0 (<=64K) may reuse sc=1 (<=256K); sc=1 stays in its own base-mip slabs
    if (size_class == 2)
        return 4; // sc=2 (<=1M) may soak holes in sc=3 (<=2M)
    return 5;     // sc=3 (<=2M) may soak holes in sc=4 (<=8M)
}

} // namespace

ImageHeap::~ImageHeap() {
    shutdown();
}

uint64_t ImageHeap::now_ns() const noexcept {
    const uint64_t t = clock_for_test_.load(std::memory_order_acquire);
    return t ? t : os::mono_ns();
}

void ImageHeap::set_pregrow_enabled_for_test(bool enabled) {
    if (enabled) {
        host::os::CheckedLockGuard lk(pregrow_mu_);
        pregrow_stop_.store(false, std::memory_order_release);
        pregrow_enabled_.store(true, std::memory_order_release);
        return;
    }
    stop_pregrow_worker(/*disable=*/true);
}

void ImageHeap::shutdown() {
    stop_pregrow_worker(/*disable=*/true);
    release_empty();
}

void ImageHeap::wait_pregrow_idle_for_test() {
    host::os::CheckedUniqueLock lk(pregrow_mu_);
    if (pregrow_pid_ != os::process_id() || !pregrow_thread_.joinable())
        return;
    lk.wait(pregrow_idle_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
        return pregrow_stop_.load(std::memory_order_acquire) ||
               (pregrow_queue_.empty() && !pregrow_inflight_req_.has_value() && prio_restore_queue_.empty() &&
                !prio_restore_inflight_);
    });
}

bool ImageHeap::pregrow_worker_running_for_test() const {
    host::os::CheckedLockGuard lk(pregrow_mu_);
    return pregrow_pid_ == os::process_id() && pregrow_thread_.joinable();
}

bool ImageHeap::has_queued_refill_for_test(MemClass cls, uint64_t cap) const {
    host::os::CheckedLockGuard lk(pregrow_mu_);
    for (const RefillReq& req : pregrow_queue_)
        if (req.cls == cls && req.cap == cap)
            return true;
    return false;
}

uint32_t ImageHeap::pregrow_waiters_for_test() const {
    return pregrow_waiters_.load(std::memory_order_acquire);
}

void ImageHeap::set_before_wait_hook_for_test(std::function<void()> fn) {
    host::os::CheckedLockGuard lk(pregrow_mu_);
    before_wait_hook_for_test_ = std::move(fn);
}

void ImageHeap::prewarm_reserve(uint32_t memory_type) {
    if (!pregrow_enabled_.load(std::memory_order_acquire))
        return;
    const uint64_t gen = release_empty_gen_.load(std::memory_order_acquire);
    auto make_prewarm = [&](uint8_t sc, uint64_t cap) {
        RefillReq r{};
        r.kind = RefillKind::Speculative;
        r.cls = MemClass::Streamed;
        r.memory_type = memory_type;
        r.size_class = sc;
        r.sub_pool = 0;
        r.cap = cap;
        r.explicit_prewarm = true;
        r.enqueue_gen = gen;
        return r;
    };
    if (card_.device_heap_size() >= kHighVramBudgetThreshold) {
        request_refill_async(make_prewarm(2, kStreamedLargeVramMediumBlockBytes));
        request_refill_async(make_prewarm(3, kStreamedLargeVramLargeBlockBytes));
        request_refill_async(make_prewarm(4, kStreamedLargeVramMaxBlockBytes));
    } else {
        request_refill_async(make_prewarm(0, kStreamedSmallBlockBytes));
        request_refill_async(make_prewarm(2, kStreamedMediumBlockBytes));
        request_refill_async(make_prewarm(3, kStreamedLargeBlockBytes));
        request_refill_async(make_prewarm(4, kStreamedMaxBlockBytes));
    }
}

ImageHeap::Set* ImageHeap::find_set_locked(MemClass cls, uint32_t memory_type, uint8_t size_class,
                                           uint8_t sub_pool) const noexcept {
    for (const auto& s : sets_)
        if (s->cls == cls && s->memory_type == memory_type && s->size_class == size_class && s->sub_pool == sub_pool)
            return s.get();
    return nullptr;
}

ImageHeap::Set& ImageHeap::set_for(MemClass cls, uint32_t memory_type, uint8_t size_class, uint8_t sub_pool) {
    if (Set* existing = find_set_locked(cls, memory_type, size_class, sub_pool))
        return *existing;
    auto s = std::make_unique<Set>();
    s->cls = cls;
    s->memory_type = memory_type;
    s->size_class = size_class;
    s->sub_pool = sub_pool;
    sets_.push_back(std::move(s));
    return *sets_.back();
}

void ImageHeap::refresh_largest_free(Block* b) {
    b->largest_free = b->by_size.empty() ? 0 : b->by_size.rbegin()->first;
    if (b->set && b->set_index < b->set->block_meta.size())
        b->set->block_meta[b->set_index].largest_free = b->largest_free;
}

void ImageHeap::sync_block_meta(Block* b) noexcept {
    if (b->set && b->set_index < b->set->block_meta.size()) {
        BlockMeta& m = b->set->block_meta[b->set_index];
        m.largest_free = b->largest_free;
        m.used = b->used;
        m.capacity = b->capacity;
        m.live = b->live;
    }
}

void ImageHeap::insert_free(Block* b, uint64_t offset, uint64_t size) {
    auto [it, ok] = b->free.emplace(offset, size);
    // Coalesce with the range after and the range before.
    if (auto next = std::next(it); next != b->free.end() && offset + size == next->first) {
        b->by_size.erase({next->second, next->first});
        it->second += next->second;
        b->free.erase(next);
    }
    if (it != b->free.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
            b->by_size.erase({prev->second, prev->first});
            prev->second += it->second;
            b->free.erase(it);
            it = prev;
        }
    }
    b->by_size.emplace(it->second, it->first);
    refresh_largest_free(b);
}

void ImageHeap::erase_free(Block* b, std::map<uint64_t, uint64_t>::iterator it) {
    b->by_size.erase({it->second, it->first});
    b->free.erase(it);
    refresh_largest_free(b);
}

void ImageHeap::sync_card_occupancy_locked() const noexcept {
    const auto& sc = stats_.by_class[size_t(MemClass::Streamed)];
    card_.note_slab_occupancy(stats_.used_bytes, stats_.block_bytes, stats_.dedicated_bytes, sc.used_bytes,
                              sc.block_bytes);
}

uint64_t ImageHeap::effective_streamed_slab_bytes(uint8_t size_class, uint8_t sub_pool, uint64_t req_size,
                                                  bool critical) const noexcept {
    if (!critical && card_.device_heap_size() >= kHighVramBudgetThreshold)
        return streamed_large_vram_slab_bytes(size_class, sub_pool);
    return streamed_compact_slab_bytes(size_class, sub_pool, req_size);
}

ImageHeap::Block* ImageHeap::find_fit_locked(Set& set, uint64_t size, uint64_t align, uint64_t& range_off) {
    // Highest-occupancy block preference with best-fit inside the chosen block: packs live images into the densest
    // blocks so sparse blocks drain into the shared reserve instead of being re-pinned. `set.blocks` contains only
    // occupied blocks (live > 0).
    Block* block = nullptr;
    uint64_t best_used = 0;
    uint64_t best_cap = 1;
    uint64_t best_hole_size = UINT64_MAX;
    auto better_ratio = [](uint64_t u1, uint64_t c1, uint64_t u2, uint64_t c2) {
        const unsigned __int128 lhs = static_cast<unsigned __int128>(u1) * c2;
        const unsigned __int128 rhs = static_cast<unsigned __int128>(u2) * c1;
        if (lhs != rhs)
            return lhs > rhs;
        return c1 < c2; // tie-break equal occupancy toward smaller slabs
    };
    auto equal_ratio = [](uint64_t u1, uint64_t c1, uint64_t u2, uint64_t c2) {
        return static_cast<unsigned __int128>(u1) * c2 == static_cast<unsigned __int128>(u2) * c1 && c1 == c2;
    };
    const BlockMeta* metas = set.block_meta.data();
    const uint64_t always_fits = size + align - 1;
    for (size_t i = 0, n = set.blocks.size(); i < n; ++i) {
        const BlockMeta& bm = metas[i];
        if (bm.largest_free < size)
            continue;
        if (block && !better_ratio(bm.used, bm.capacity, best_used, best_cap) &&
            !equal_ratio(bm.used, bm.capacity, best_used, best_cap))
            continue;
        Block* b = set.blocks[i].get();
        // Best fit: the smallest hole the aligned request fits, the lowest offset among equal sizes. A hole of
        // size + align - 1 or more fits wherever it starts, so only the holes below that can fail on alignment: they
        // are tried in order, and once `h` reaches `>= always_fits` it is already the first guaranteed-fit hole
        // (single RB-tree lower_bound, never a second root-to-leaf walk).
        uint64_t hole_off = 0, hole_sz = UINT64_MAX;
        auto h = b->by_size.lower_bound({size, 0});
        for (; h != b->by_size.end() && h->first < always_fits; ++h) {
            const auto [sz, off] = *h;
            const uint64_t aligned = (off + align - 1) & ~(align - 1);
            if (aligned - off + size <= sz) {
                hole_off = off;
                hole_sz = sz;
                break;
            }
        }
        if (hole_sz == UINT64_MAX && h != b->by_size.end()) {
            hole_sz = h->first;
            hole_off = h->second;
        }
        if (hole_sz == UINT64_MAX)
            continue;
        const bool strictly_better =
            !block || better_ratio(bm.used, bm.capacity, best_used, best_cap) ||
            (equal_ratio(bm.used, bm.capacity, best_used, best_cap) && hole_sz < best_hole_size);
        if (strictly_better) {
            block = b;
            range_off = hole_off;
            best_used = bm.used;
            best_cap = bm.capacity;
            best_hole_size = hole_sz;
        }
    }
    return block;
}

bool ImageHeap::has_high_slack_larger_streamed_locked(MemClass cls, uint32_t memory_type, uint8_t size_class,
                                                      bool at_block_cap) const noexcept {
    if (cls != MemClass::Streamed)
        return false;
    const uint8_t max_sc = cross_class_upper_bound(size_class, at_block_cap);
    if (size_class + 1 >= max_sc)
        return false;
    uint64_t larger_block_bytes = 0;
    uint64_t larger_used_bytes = 0;
    for (const auto& sp : sets_) {
        if (sp->cls == cls && sp->memory_type == memory_type && sp->size_class > size_class &&
            sp->size_class < max_sc && !(sp->size_class == 4 && sp->sub_pool != 0)) {
            larger_block_bytes += sp->block_bytes;
            larger_used_bytes += sp->used_bytes;
        }
    }
    if (larger_block_bytes < kHighSlackCrossClassMinBackingBytes || larger_block_bytes <= larger_used_bytes)
        return false;
    const uint64_t slack = larger_block_bytes - larger_used_bytes;
    return slack >= kHighSlackCrossClassMinBytes && slack * 4 > larger_block_bytes;
}

ImageHeap::Block* ImageHeap::find_cross_class_fit_locked(MemClass cls, uint32_t memory_type, uint8_t size_class,
                                                         uint8_t sub_pool, uint64_t size, uint64_t align,
                                                         bool at_block_cap, bool allow_sibling_subpool,
                                                         uint64_t& range_off) {
    // Under VRAM pressure, high slack, near the soft block cap, or on vkAllocateMemory failure, reuse an aligned free
    // hole in an occupied non-dedicated Streamed slab of a compatible larger size class (smallest larger class first,
    // highest-occupancy block within that class) instead of opening a fresh slab. Block ownership and size_class stay
    // unchanged. Compatibility is bounded by cross_class_upper_bound() so small base-mip textures (<=256 KiB) never
    // pin draining fine-mip slabs unless approaching kSoftMaxImageHeapBlocks or recovering from an allocation failure.
    if (cls != MemClass::Streamed)
        return nullptr;
    if ((at_block_cap || allow_sibling_subpool) && size_class == 2) {
        for (const auto& sp : sets_) {
            if (sp->cls == cls && sp->memory_type == memory_type && sp->size_class == 2 && sp->sub_pool != sub_pool) {
                if (Block* b = find_fit_locked(*sp, size, align, range_off))
                    return b;
            }
        }
    }
    const uint8_t max_sc = cross_class_upper_bound(size_class, at_block_cap);
    for (uint8_t sc = static_cast<uint8_t>(size_class + 1); sc < max_sc; ++sc) {
        for (const auto& sp : sets_) {
            if (sp->cls == cls && sp->memory_type == memory_type && sp->size_class == sc &&
                !(sc == 4 && sp->sub_pool != 0)) {
                if (Block* b = find_fit_locked(*sp, size, align, range_off))
                    return b;
            }
        }
    }
    return nullptr;
}

uint32_t ImageHeap::count_reserve_locked(MemClass cls, uint32_t memory_type, uint64_t cap) const noexcept {
    uint32_t n = 0;
    for (const auto& b : reserve_)
        if (b->cls == cls && b->memory_type == memory_type && b->capacity == cap)
            ++n;
    return n;
}

uint64_t ImageHeap::streamed_reserve_bytes_locked(uint32_t memory_type) const noexcept {
    uint64_t total = 0;
    for (const auto& b : reserve_)
        if (b->cls == MemClass::Streamed && b->memory_type == memory_type && b->capacity < kStreamedOversizeBlockBytes)
            total += b->capacity;
    return total;
}

bool ImageHeap::has_live_streamed_for_cap_locked(uint32_t memory_type, uint64_t cap) const noexcept {
    const bool critical = card_.pressure_level_hint() >= 2;
    for (const auto& sp : sets_) {
        if (sp->cls != MemClass::Streamed || sp->memory_type != memory_type || sp->blocks.empty())
            continue;
        if (effective_streamed_slab_bytes(sp->size_class, sp->sub_pool, 0, critical) == cap)
            return true;
        for (const BlockMeta& bm : sp->block_meta)
            if (bm.capacity == cap)
                return true;
    }
    return false;
}

std::unique_ptr<ImageHeap::Block> ImageHeap::take_reserve_locked(MemClass cls, uint32_t memory_type, uint8_t size_class,
                                                                 uint8_t sub_pool, uint64_t desired_cap, uint64_t size,
                                                                 bool under_pressure, bool allow_any_fit,
                                                                 bool allow_oversize) {
    if (reserve_.empty())
        return nullptr;

    // Tier 1: exact capacity match (preferring same origin size_class, then pre-grown spares, then LIFO warmth).
    size_t best_exact = SIZE_MAX;
    int best_exact_score = -1;
    for (size_t i = 0; i < reserve_.size(); ++i) {
        const Block* b = reserve_[i].get();
        if (b->cls != cls || b->memory_type != memory_type || b->capacity != desired_cap || b->capacity < size)
            continue;
        const int score = (b->size_class == size_class ? 2 : 0) + (b->pregrown ? 1 : 0);
        if (best_exact == SIZE_MAX || score >= best_exact_score) {
            best_exact = i;
            best_exact_score = score;
        }
    }
    size_t chosen = best_exact;

    // Tier 2 (Streamed): compatible cross-size reserve slab so recording threads adopt a pre-allocated slab across
    // pressure transitions (e.g., compact slabs adopted after pressure lifts, or 4/8/16 MiB pre-grown slabs adopted
    // under critical pressure) without calling vkAllocateMemory. Under normal/tight headroom (`!under_pressure`),
    // never steal a larger tier's reserve slab (each tier stays <= its own nominal cap); under critical pressure,
    // allow reaching up one tier for fine-mip classes while keeping base mips (<=256 KiB) capped at <= 4 MiB.
    if (chosen == SIZE_MAX && (cls == MemClass::Streamed || allow_any_fit)) {
        uint64_t max_adopt = UINT64_MAX;
        if (!allow_any_fit) {
            if (size_class == 4 && sub_pool == 1) {
                max_adopt = kStreamedOversizeBlockBytes;
            } else if (size_class <= 1) {
                max_adopt = under_pressure ? desired_cap : kStreamedLargeVramSubMediumBlockBytes;
            } else if (size_class == 2) {
                max_adopt = under_pressure ? kStreamedLargeVramLargeBlockBytes : kStreamedLargeVramMediumBlockBytes;
            } else if (size_class == 3) {
                max_adopt = under_pressure ? kStreamedMaxBlockBytes : kStreamedLargeVramLargeBlockBytes;
            } else {
                max_adopt = kStreamedMaxBlockBytes;
            }
        }
        uint64_t best_diff = UINT64_MAX;
        uint64_t best_cap = UINT64_MAX;
        for (size_t i = 0; i < reserve_.size(); ++i) {
            const Block* b = reserve_[i].get();
            if (b->cls != cls || b->memory_type != memory_type || b->capacity < size)
                continue;
            if (!allow_oversize && !(size_class == 4 && sub_pool == 1) && b->capacity >= kStreamedOversizeBlockBytes)
                continue;
            if (b->capacity > max_adopt)
                continue;
            // Under healthy headroom, do not let a larger class (e.g. 6 MiB class-4 or 1.5 MiB class-3) steal a
            // smaller tier's reserve slab (8 MiB or 4 MiB), which causes 25%+ tail waste and forces the donor tier to
            // re-allocate; still adopt same-class compact slabs left over after pressure lifts.
            if (!under_pressure && !allow_any_fit && b->capacity < desired_cap &&
                (b->size_class != size_class || b->capacity < size * 2))
                continue;
            const uint64_t diff = b->capacity >= desired_cap ? b->capacity - desired_cap : desired_cap - b->capacity;
            const bool better = (chosen == SIZE_MAX) ||
                                (under_pressure ? (b->capacity < best_cap)
                                                : (diff < best_diff || (diff == best_diff && b->capacity < best_cap)));
            if (better) {
                chosen = i;
                best_diff = diff;
                best_cap = b->capacity;
            }
        }
    }

    if (chosen == SIZE_MAX)
        return nullptr;
    std::unique_ptr<Block> owned = std::move(reserve_[chosen]);
    if (chosen + 1 < reserve_.size())
        reserve_[chosen] = std::move(reserve_.back());
    reserve_.pop_back();
    reserve_count_.store(reserve_.size(), std::memory_order_release);
    return owned;
}

std::unique_ptr<ImageHeap::Block> ImageHeap::detach_from_set_locked(Block* b) {
    Set& set = *b->set;
    const size_t idx = b->set_index;
    set.block_bytes -= b->capacity;
    std::unique_ptr<Block> owned = std::move(set.blocks[idx]);
    const size_t last = set.blocks.size() - 1;
    if (idx != last) {
        set.blocks[idx] = std::move(set.blocks[last]);
        set.block_meta[idx] = set.block_meta[last];
        set.blocks[idx]->set_index = idx;
    }
    set.blocks.pop_back();
    set.block_meta.pop_back();
    owned->set = nullptr;
    owned->set_index = SIZE_MAX;
    return owned;
}

VkDeviceMemory ImageHeap::erase_reserve_index_locked(size_t idx) {
    std::unique_ptr<Block> b = std::move(reserve_[idx]);
    if (idx + 1 < reserve_.size())
        reserve_[idx] = std::move(reserve_.back());
    reserve_.pop_back();
    reserve_count_.store(reserve_.size(), std::memory_order_release);

    const uint8_t sc = b->size_class;
    const MemClass cls = b->cls;
    const uint64_t cap = b->capacity;
    const VkDeviceMemory mem = b->memory;
    b->free.clear();
    b->by_size.clear();
    b->largest_free = 0;
    auto update_evict_stats = [&](ClassStats& cs) {
        --cs.blocks;
        cs.block_bytes -= cap;
        --cs.empty_blocks;
        cs.empty_block_bytes -= cap;
        ++cs.vk_frees;
    };
    update_evict_stats(stats_.by_size[sc]);
    update_evict_stats(stats_.by_class[size_t(cls)]);
    update_evict_stats(stats_);
    ++stats_.reserve_evictions;
    return mem;
}

void ImageHeap::trim_streamed_reserve_locked(uint32_t memory_type, bool critical,
                                             std::vector<VkDeviceMemory>& to_free) {
    // 1. Enforce per-capacity bucket limits (oldest slab first).
    for (;;) {
        size_t victim = SIZE_MAX;
        uint64_t oldest_ns = UINT64_MAX;
        for (size_t i = 0; i < reserve_.size(); ++i) {
            const Block* b = reserve_[i].get();
            if (b->cls != MemClass::Streamed || b->memory_type != memory_type)
                continue;
            const uint32_t max_b = streamed_reserve_max(b->capacity, critical);
            if (count_reserve_locked(MemClass::Streamed, memory_type, b->capacity) > max_b) {
                if (victim == SIZE_MAX || b->last_empty_ns < oldest_ns) {
                    victim = i;
                    oldest_ns = b->last_empty_ns;
                }
            }
        }
        if (victim == SIZE_MAX)
            break;
        to_free.push_back(erase_reserve_index_locked(victim));
    }

    // 2. Enforce total <=16 MiB Streamed reserve byte cap (prefer buckets above their target spare count, then oldest).
    const uint64_t byte_cap = critical ? kCriticalStreamedReserveBytes : kMaxStreamedReserveBytes;
    while (streamed_reserve_bytes_locked(memory_type) > byte_cap) {
        size_t victim = SIZE_MAX;
        bool victim_excess = false;
        uint64_t oldest_ns = UINT64_MAX;
        for (size_t i = 0; i < reserve_.size(); ++i) {
            const Block* b = reserve_[i].get();
            if (b->cls != MemClass::Streamed || b->memory_type != memory_type ||
                b->capacity >= kStreamedOversizeBlockBytes)
                continue;
            const uint32_t target = critical ? 0u : streamed_reserve_target(b->capacity);
            const bool is_excess = count_reserve_locked(MemClass::Streamed, memory_type, b->capacity) > target;
            if (victim == SIZE_MAX || (is_excess && !victim_excess) ||
                (is_excess == victim_excess && b->last_empty_ns < oldest_ns)) {
                victim = i;
                victim_excess = is_excess;
                oldest_ns = b->last_empty_ns;
            }
        }
        if (victim == SIZE_MAX)
            break;
        to_free.push_back(erase_reserve_index_locked(victim));
    }
}

bool ImageHeap::allocate(MemClass cls, uint32_t memory_type, uint64_t size, uint64_t alignment, Allocation& out) {
    const bool supports_oversize = (cls == MemClass::Streamed || cls == MemClass::Texture);
    const uint64_t max_bytes = supports_oversize ? kStreamedMaxBytes : kMaxBytes;
    if (size == 0 || size > max_bytes)
        return false;
    const uint64_t align = std::max<uint64_t>(alignment, 1);
    // Reserved in whole alignment units. A 512-byte image at 1 KiB alignment left a 512-byte hole at an odd half-KiB
    // after it, which no later 1 KiB-aligned request could use and every one walked past: 300 and growing in a
    // 45 s windowed run, most of the render thread's time under CreateSrvAtAddressX in a stutter (gfx.hitch).
    size = (size + align - 1) & ~(align - 1);
    const uint8_t size_class = size <= kSmallBytes       ? 0
                               : size <= kSubMediumBytes ? 1
                               : size <= kMediumBytes    ? 2
                               : size <= kLargeBytes     ? 3
                                                         : 4;
    const uint8_t sub_pool = ((cls == MemClass::Streamed && size_class == 2 && size > kMediumSubSplitBytes) ||
                              (supports_oversize && size_class == 4 && size > kMaxBytes))
                                 ? 1
                                 : 0;
    const uint64_t soft_cap_override = soft_max_blocks_for_test_.load(std::memory_order_acquire);
    const uint64_t soft_max_blocks = soft_cap_override ? soft_cap_override : kSoftMaxImageHeapBlocks;
    const bool can_cross_class = (cls == MemClass::Streamed && size <= kLargeBytes);
    const bool is_oversize_slab = (supports_oversize && size_class == 4 && sub_pool == 1);
    VkDeviceMemory redundant_mem = VK_NULL_HANDLE;
    VkDeviceMemory restore_prio_mem = VK_NULL_HANDLE;
    std::shared_ptr<DemandSlot> abandoned_slot;
    std::optional<RefillReq> refill_req;
    bool fresh_block = false;
    bool from_reserve = false;
    bool cross_class_checked = false;
    bool allocated = false;
    bool use_pregrow = false;
    uint64_t seen_pub_seq = 0;
    const uint8_t hint_level = card_.pressure_level_hint();
    Set* set_ptr = nullptr;

    auto adopt_from_reserve = [&](Set& set, Block*& block, uint64_t& range_off, bool under_pressure, bool allow_any_fit,
                                  bool allow_oversize = false) HOST_REQUIRES(mu_) -> bool {
        const uint64_t desired_cap =
            cls == MemClass::Streamed
                ? std::max(effective_streamed_slab_bytes(size_class, sub_pool, size, under_pressure), size)
                : std::max(default_block_bytes(size_class, sub_pool), size);
        std::unique_ptr<Block> rb = take_reserve_locked(cls, memory_type, size_class, sub_pool, desired_cap, size,
                                                        under_pressure, allow_any_fit, allow_oversize);
        if (!rb)
            return false;
        const uint8_t old_sc = rb->size_class;
        if (old_sc != size_class) {
            const uint64_t cap = rb->capacity;
            auto& from_cs = stats_.by_size[old_sc];
            --from_cs.blocks;
            from_cs.block_bytes -= cap;
            --from_cs.empty_blocks;
            from_cs.empty_block_bytes -= cap;
            auto& to_cs = stats_.by_size[size_class];
            ++to_cs.blocks;
            to_cs.block_bytes += cap;
            ++to_cs.empty_blocks;
            to_cs.empty_block_bytes += cap;
            rb->size_class = size_class;
        }
        rb->set = &set;
        rb->set_index = set.blocks.size();
        block = rb.get();
        set.blocks.push_back(std::move(rb));
        set.block_meta.push_back({block->largest_free, 0, block->capacity, 0});
        set.block_bytes += block->capacity;
        range_off = 0;
        from_reserve = true;
        return true;
    };

    auto finish_alloc_locked = [&](Set& set, Block* block, uint64_t range_off) HOST_REQUIRES(mu_) {
        const uint8_t block_sc = block->size_class;
        const bool is_cross_class = !fresh_block && !from_reserve && (block_sc != size_class || block->set != &set);
        auto it = block->free.find(range_off);
        const uint64_t range_size = it->second;
        erase_free(block, it);
        const uint64_t aligned = (range_off + align - 1) & ~(align - 1);
        if (aligned > range_off)
            insert_free(block, range_off, aligned - range_off);
        if (const uint64_t tail = range_off + range_size - (aligned + size))
            insert_free(block, aligned + size, tail);
        block->used += size;
        block->set->used_bytes += size;
        ++block->live;
        sync_block_meta(block);
        if (from_reserve) {
            ++stats_.reserve_hits;
            if (block->pregrown) {
                ++stats_.pregrow_hits;
                block->pregrown = false;
            }
            if (block->priority_demoted && card_.is_device_heap_type(block->memory_type)) {
                restore_prio_mem = block->memory;
                block->priority_demoted = false;
            }
        }
        auto update_alloc_stats = [&](ClassStats& cs) {
            cs.used_bytes += size;
            if (fresh_block) {
                ++cs.partial_blocks;
                cs.partial_slack_bytes += block->capacity - size;
            } else if (from_reserve) {
                --cs.empty_blocks;
                cs.empty_block_bytes -= block->capacity;
                ++cs.partial_blocks;
                cs.partial_slack_bytes += block->capacity - size;
            } else {
                cs.partial_slack_bytes -= size;
            }
            update_peak_slack(cs);
        };
        update_alloc_stats(stats_.by_size[block_sc]);
        update_alloc_stats(stats_.by_class[size_t(cls)]);
        update_alloc_stats(stats_);
        if (is_cross_class) {
            ++stats_.cross_class_reuses;
            stats_.cross_class_reuse_bytes += size;
        }
        sync_card_occupancy_locked();
        out = {block->memory, aligned, size, block, block->block_id, block->capacity, false};

        // Trigger off-frame reserve refill when a Streamed pool crosses low-water (or just consumed a reserve slab)
        // and the shared capacity bucket is below its target spare count.
        if (pregrow_enabled_.load(std::memory_order_acquire) && cls == MemClass::Streamed && !is_cross_class &&
            stats_.blocks < soft_max_blocks) {
            const bool hint_crit = card_.pressure_level_hint() >= 2;
            const bool hint_under_pressure = card_.under_pressure_hint();
            const uint64_t ref_cap = effective_streamed_slab_bytes(size_class, sub_pool, size, hint_crit);
            const uint32_t target =
                hint_crit ? (streamed_reserve_target(ref_cap) > 0 ? 1u : 0u) : streamed_reserve_target(ref_cap);
            const uint64_t max_reserve = hint_crit ? (8ull << 20) : kMaxStreamedReserveBytes;
            if (target > 0 && count_reserve_locked(MemClass::Streamed, memory_type, ref_cap) < target &&
                streamed_reserve_bytes_locked(memory_type) + ref_cap <= max_reserve) {
                const uint64_t low_water = hint_crit ? std::max(ref_cap / 2, size) : std::max(ref_cap / 2, size * 2);
                bool need_refill = from_reserve;
                if (!need_refill) {
                    uint64_t usable_free = 0;
                    for (const BlockMeta& bm : set.block_meta) {
                        if (bm.largest_free >= size) {
                            usable_free += bm.largest_free;
                            if (usable_free > low_water)
                                break;
                        }
                    }
                    need_refill =
                        hint_crit ? (usable_free < size || usable_free <= ref_cap / 2) : (usable_free <= low_water);
                }
                const bool high_slack_larger =
                    size_class <= 3 && has_high_slack_larger_streamed_locked(cls, memory_type, size_class,
                                                                             at_block_cap_locked(soft_max_blocks));
                if (need_refill && !high_slack_larger) {
                    if (!card_.has_heap_probe_for_test() && hint_under_pressure) {
                        ++stats_.pregrow_skipped_pressure;
                    } else {
                        RefillReq sr{};
                        sr.kind = RefillKind::Speculative;
                        sr.cls = cls;
                        sr.memory_type = memory_type;
                        sr.size_class = size_class;
                        sr.sub_pool = sub_pool;
                        sr.cap = ref_cap;
                        sr.min_size = size;
                        sr.explicit_prewarm = false;
                        sr.enqueue_gen = release_empty_gen_.load(std::memory_order_acquire);
                        refill_req = sr;
                    }
                }
            }
        }
        allocated = true;
    };

    auto finish_dedicated_locked = [&](VkDeviceMemory mem, uint64_t cap) HOST_REQUIRES(mu_) {
        auto b = std::make_unique<Block>();
        b->set = nullptr;
        b->block_id = next_block_id_++;
        b->cls = cls;
        b->memory_type = memory_type;
        b->size_class = size_class;
        b->dedicated = true;
        b->memory = mem;
        b->capacity = cap;
        b->used = size;
        b->live = 1;
        Block* raw = b.get();
        const uint64_t bid = raw->block_id;
        dedicated_blocks_.emplace(raw, std::move(b));
        auto update_ded_stats = [&](ClassStats& cs) {
            ++cs.blocks;
            cs.block_bytes += cap;
            cs.used_bytes += size;
            ++cs.dedicated_blocks;
            cs.dedicated_bytes += cap;
            ++cs.vk_allocs;
            update_peak_slack(cs);
        };
        update_ded_stats(stats_.by_size[size_class]);
        update_ded_stats(stats_.by_class[size_t(cls)]);
        update_ded_stats(stats_);
        sync_card_occupancy_locked();
        out = {mem, 0, size, raw, bid, cap, true};
    };

    auto finish_new_slab_locked = [&](Set& set, VkDeviceMemory mem, uint64_t cap, bool is_demand) HOST_REQUIRES(mu_) {
        // VM-08: Recheck after re-locking mu_ — a concurrent free or sibling Demand slab may now
        // satisfy this request; if so, use it and return the redundant slab via free_async().
        uint64_t range_off = 0;
        Block* block = find_fit_locked(set, size, align, range_off);
        if (!block && cross_class_checked)
            block = find_cross_class_fit_locked(cls, memory_type, size_class, sub_pool, size, align,
                                                at_block_cap_locked(soft_max_blocks), hint_level >= 1, range_off);
        if (block) {
            auto note_redundant_stats = [&](ClassStats& cs) {
                ++cs.vk_allocs;
                ++cs.vk_frees;
            };
            note_redundant_stats(stats_.by_size[size_class]);
            note_redundant_stats(stats_.by_class[size_t(cls)]);
            note_redundant_stats(stats_);
            if (is_demand)
                ++stats_.pregrow_discarded;
            redundant_mem = mem;
        } else {
            auto b = std::make_unique<Block>();
            b->set = &set;
            b->set_index = set.blocks.size();
            b->block_id = next_block_id_++;
            b->cls = cls;
            b->memory_type = memory_type;
            b->size_class = size_class;
            b->dedicated = false;
            b->capacity = cap;
            b->memory = mem;
            block = b.get();
            set.blocks.push_back(std::move(b));
            set.block_meta.push_back({0, 0, cap, 0});
            set.block_bytes += cap;
            auto add_block_stats = [&](ClassStats& cs) {
                ++cs.blocks;
                cs.block_bytes += cap;
                ++cs.vk_allocs;
            };
            add_block_stats(stats_.by_size[size_class]);
            add_block_stats(stats_.by_class[size_t(cls)]);
            add_block_stats(stats_);
            insert_free(block, 0, cap);
            range_off = 0;
            fresh_block = true;
        }
        finish_alloc_locked(set, block, range_off);
    };

    {
        host::os::CheckedLockGuard lk(mu_);
        Set& set = set_for(cls, memory_type, size_class, sub_pool);
        set_ptr = &set;
        uint64_t range_off = 0;
        Block* block = find_fit_locked(set, size, align, range_off);

        if (!block && can_cross_class) {
            const bool at_cap = at_block_cap_locked(soft_max_blocks);
            if (hint_level >= 1 || at_cap ||
                has_high_slack_larger_streamed_locked(cls, memory_type, size_class, at_cap)) {
                block = find_cross_class_fit_locked(cls, memory_type, size_class, sub_pool, size, align, at_cap,
                                                    hint_level >= 1, range_off);
                cross_class_checked = true;
            }
        }
        if (!block)
            adopt_from_reserve(set, block, range_off, hint_level >= 2, /*allow_any_fit=*/false,
                               /*allow_oversize=*/is_oversize_slab);

        if (block) {
            finish_alloc_locked(set, block, range_off);
        } else {
            use_pregrow = pregrow_enabled_.load(std::memory_order_acquire);
            if (use_pregrow) {
                // Snapshot `pregrow_pub_seq_` while STILL holding `mu_` (after adopt_from_reserve missed) so any slab
                // published into `reserve_` after releasing `mu_` advances `pregrow_pub_seq_` past `seen_pub_seq`.
                seen_pub_seq = pregrow_pub_seq_.load(std::memory_order_acquire);
            }
        }
    }

    if (!allocated) {
        Set& set = *set_ptr;
        if (use_pregrow) {
            {
                std::function<void()> hook;
                {
                    host::os::CheckedLockGuard plk(pregrow_mu_);
                    if (before_wait_hook_for_test_)
                        hook = std::move(before_wait_hook_for_test_);
                }
                if (hook)
                    hook();
            }

            // Step 1: If a Speculative refill already published during the handoff OR is currently in-flight for a
            // compatible bucket, wait for that slab first (avoids duplicate driver allocs and wakes immediately on
            // slab #1 of multi-slab prewarms). Never falls back to caller-thread vkAllocateMemory.
            const uint64_t wait_desired_cap =
                cls == MemClass::Streamed
                    ? std::max(effective_streamed_slab_bytes(size_class, sub_pool, size, hint_level >= 2), size)
                    : std::max(default_block_bytes(size_class, sub_pool), size);
            const uint64_t wait_max_cap =
                (cls != MemClass::Streamed) ? wait_desired_cap
                : is_oversize_slab          ? kStreamedOversizeBlockBytes
                : (size_class <= 1) ? (hint_level >= 2 ? effective_streamed_slab_bytes(size_class, sub_pool, size, true)
                                                       : kStreamedLargeVramSubMediumBlockBytes)
                : (size_class == 2)
                    ? (hint_level >= 2 ? kStreamedLargeVramLargeBlockBytes : kStreamedLargeVramMediumBlockBytes)
                : (size_class == 3) ? (hint_level >= 2 ? kStreamedMaxBlockBytes : kStreamedLargeVramLargeBlockBytes)
                                    : kStreamedMaxBlockBytes;
            auto matches_cap = [&](MemClass rcls, uint32_t rmt, uint64_t rcap) noexcept {
                if (rcls != cls || rmt != memory_type || rcap < size || rcap > wait_max_cap)
                    return false;
                if (cls == MemClass::Streamed && hint_level < 2 && rcap < wait_desired_cap)
                    return false;
                return cls == MemClass::Streamed || rcap == wait_desired_cap;
            };
            struct WaiterGuard {
                std::atomic<uint32_t>& w;
                explicit WaiterGuard(std::atomic<uint32_t>& ctr) noexcept : w(ctr) {
                    w.fetch_add(1, std::memory_order_acq_rel);
                }
                ~WaiterGuard() noexcept { w.fetch_sub(1, std::memory_order_acq_rel); }
            };

            for (int spec_round = 0; spec_round < 2 && !allocated; ++spec_round) {
                bool should_recheck = false;
                bool waited_spec = false;
                {
                    host::os::CheckedUniqueLock plk(pregrow_mu_);
                    if (pregrow_stop_.load(std::memory_order_acquire) ||
                        !pregrow_enabled_.load(std::memory_order_acquire))
                        return false;
                    if (pregrow_pub_seq_.load(std::memory_order_acquire) != seen_pub_seq) {
                        should_recheck = true;
                    } else if (pregrow_inflight_req_ && pregrow_inflight_req_->kind == RefillKind::Speculative &&
                               matches_cap(pregrow_inflight_req_->cls, pregrow_inflight_req_->memory_type,
                                           pregrow_inflight_req_->cap)) {
                        WaiterGuard wg{pregrow_waiters_};
                        plk.wait(pregrow_idle_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
                            if (pregrow_stop_.load(std::memory_order_acquire))
                                return true;
                            if (pregrow_last_pub_seq_ > seen_pub_seq &&
                                matches_cap(pregrow_last_pub_cls_, pregrow_last_pub_mt_, pregrow_last_pub_cap_))
                                return true;
                            return !pregrow_inflight_req_ || pregrow_inflight_req_->kind != RefillKind::Speculative ||
                                   !matches_cap(pregrow_inflight_req_->cls, pregrow_inflight_req_->memory_type,
                                                pregrow_inflight_req_->cap);
                        });
                        should_recheck = true;
                        waited_spec = true;
                    }
                }
                if (!should_recheck)
                    break;
                {
                    host::os::CheckedLockGuard lk(mu_);
                    uint64_t range_off = 0;
                    Block* block = find_fit_locked(set, size, align, range_off);
                    if (!block)
                        adopt_from_reserve(set, block, range_off, hint_level >= 2, /*allow_any_fit=*/false,
                                           /*allow_oversize=*/is_oversize_slab);
                    if (block) {
                        if (waited_spec)
                            ++stats_.pregrow_waits;
                        finish_alloc_locked(set, block, range_off);
                        break;
                    }
                    seen_pub_seq = pregrow_pub_seq_.load(std::memory_order_acquire);
                }
                if (waited_spec)
                    break;
            }

            // Step 2a: If pressure hint was stale for Streamed, check cross-class holes & reserve once before
            // asking img-heap-pool for a fresh slab.
            if (!allocated && cls == MemClass::Streamed && !cross_class_checked) {
                const CardMemory::PressureState ps = card_.pressure_state();
                const bool critical = streamed_critical(ps);
                if (critical || ps.near_pressure) {
                    host::os::CheckedLockGuard lk(mu_);
                    uint64_t range_off = 0;
                    Block* block = find_fit_locked(set, size, align, range_off);
                    if (!block && can_cross_class)
                        block = find_cross_class_fit_locked(cls, memory_type, size_class, sub_pool, size, align,
                                                            at_block_cap_locked(soft_max_blocks), true, range_off);
                    cross_class_checked = true;
                    if (!block)
                        adopt_from_reserve(set, block, range_off, /*under_pressure=*/critical, /*allow_any_fit=*/false,
                                           /*allow_oversize=*/is_oversize_slab);
                    if (block)
                        finish_alloc_locked(set, block, range_off);
                }
            }

            // Step 2b: Submit a priority Demand request to img-heap-pool (lazy-starting the worker if cold) and
            // wait for direct DemandSlot handoff — ZERO recording-thread vkAllocateMemory.
            if (!allocated) {
                auto slot = std::make_shared<DemandSlot>();
                RefillReq dreq{};
                dreq.kind = RefillKind::Demand;
                dreq.cls = cls;
                dreq.memory_type = memory_type;
                dreq.size_class = size_class;
                dreq.sub_pool = sub_pool;
                dreq.cap = wait_desired_cap;
                dreq.min_size = size;
                dreq.demand_slot = slot;

                VkDeviceMemory demand_mem = VK_NULL_HANDLE;
                uint64_t demand_got_cap = 0;
                bool demand_dedicated = false;
                VkResult demand_res = VK_ERROR_DEVICE_LOST;
                bool stopped_while_waiting = false;
                {
                    host::os::CheckedUniqueLock plk(pregrow_mu_);
                    if (pregrow_stop_.load(std::memory_order_acquire) ||
                        !pregrow_enabled_.load(std::memory_order_acquire))
                        return false;
                    enqueue_demand_locked(dreq);
                    uint64_t my_recheck = pregrow_recheck_seq_;
                    WaiterGuard wg{pregrow_waiters_};
                    while (!slot->done && !pregrow_stop_.load(std::memory_order_acquire)) {
                        plk.wait(pregrow_idle_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
                            return slot->done || pregrow_stop_.load(std::memory_order_acquire) ||
                                   pregrow_recheck_seq_ != my_recheck;
                        });
                        if (slot->done || pregrow_stop_.load(std::memory_order_acquire))
                            break;
                        my_recheck = pregrow_recheck_seq_;
                        plk.unlock();
                        {
                            host::os::CheckedLockGuard lk(mu_);
                            uint64_t range_off = 0;
                            Block* block = find_fit_locked(set, size, align, range_off);
                            if (!block)
                                adopt_from_reserve(set, block, range_off, hint_level >= 2, /*allow_any_fit=*/false,
                                                   /*allow_oversize=*/is_oversize_slab);
                            if (block) {
                                finish_alloc_locked(set, block, range_off);
                                abandoned_slot = slot;
                            }
                        }
                        plk.lock();
                        if (allocated)
                            break;
                    }
                    if (!allocated) {
                        if (slot->done) {
                            demand_mem = std::exchange(slot->mem, VK_NULL_HANDLE);
                            demand_got_cap = slot->cap;
                            demand_dedicated = slot->dedicated;
                            demand_res = slot->res;
                        } else {
                            slot->abandoned = true;
                            demand_mem = std::exchange(slot->mem, VK_NULL_HANDLE);
                            demand_res = VK_ERROR_DEVICE_LOST;
                            stopped_while_waiting = true;
                        }
                    }
                }

                if (!allocated) {
                    if (stopped_while_waiting ||
                        (pregrow_stop_.load(std::memory_order_acquire) && demand_res != VK_SUCCESS)) {
                        if (demand_mem != VK_NULL_HANDLE)
                            card_.free(demand_mem);
                        return false;
                    }
                    if (demand_res == VK_SUCCESS && demand_mem != VK_NULL_HANDLE) {
                        host::os::CheckedLockGuard lk(mu_);
                        ++stats_.pregrow_waits;
                        ++stats_.pregrow_bg_allocs;
                        if (demand_dedicated) {
                            finish_dedicated_locked(demand_mem, demand_got_cap);
                            return true;
                        }
                        finish_new_slab_locked(set, demand_mem, demand_got_cap, /*is_demand=*/true);
                    } else {
                        // Emergency OOM fallback after even exact-fit rescue on img-heap-pool failed: try full
                        // cross-class and any-size reserve adoption under mu_ before failing.
                        host::os::CheckedLockGuard lk(mu_);
                        uint64_t range_off = 0;
                        Block* block = find_fit_locked(set, size, align, range_off);
                        if (!block && can_cross_class)
                            block = find_cross_class_fit_locked(cls, memory_type, size_class, sub_pool, size, align,
                                                                /*at_block_cap=*/true,
                                                                /*allow_sibling_subpool=*/true, range_off);
                        if (!block)
                            adopt_from_reserve(set, block, range_off, /*under_pressure=*/true, /*allow_any_fit=*/true,
                                               /*allow_oversize=*/true);
                        if (!block)
                            return false;
                        finish_alloc_locked(set, block, range_off);
                    }
                }
            }
        } else {
            // Disabled-worker path (tests only via set_pregrow_enabled_for_test(false)): direct synchronous
            // allocation outside mu_.
            bool critical = false;
            uint64_t cap = std::max(default_block_bytes(size_class, sub_pool), size);
            if (cls == MemClass::Streamed) {
                const CardMemory::PressureState ps = card_.pressure_state();
                critical = streamed_critical(ps);
                cap = std::max(effective_streamed_slab_bytes(size_class, sub_pool, size, critical), size);
                if ((critical || ps.near_pressure) && !cross_class_checked) {
                    host::os::CheckedLockGuard lk(mu_);
                    uint64_t range_off = 0;
                    Block* block = find_fit_locked(set, size, align, range_off);
                    if (!block && can_cross_class)
                        block = find_cross_class_fit_locked(cls, memory_type, size_class, sub_pool, size, align,
                                                            at_block_cap_locked(soft_max_blocks), true, range_off);
                    cross_class_checked = true;
                    if (!block)
                        adopt_from_reserve(set, block, range_off, /*under_pressure=*/critical, /*allow_any_fit=*/false,
                                           /*allow_oversize=*/is_oversize_slab);
                    if (block)
                        finish_alloc_locked(set, block, range_off);
                }
            }

            uint64_t sync_alloc_calls = 0;
            auto try_alloc_fail_fallback = [&]() HOST_EXCLUDES(mu_) -> bool {
                host::os::CheckedLockGuard lk(mu_);
                if (sync_alloc_calls) {
                    stats_.sync_vk_allocs += sync_alloc_calls;
                    sync_alloc_calls = 0;
                }
                uint64_t range_off = 0;
                Block* block = find_fit_locked(set, size, align, range_off);
                if (!block && can_cross_class)
                    block =
                        find_cross_class_fit_locked(cls, memory_type, size_class, sub_pool, size, align,
                                                    /*at_block_cap=*/true, /*allow_sibling_subpool=*/true, range_off);
                if (!block)
                    adopt_from_reserve(set, block, range_off, /*under_pressure=*/true, /*allow_any_fit=*/true,
                                       /*allow_oversize=*/true);
                if (!block)
                    return false;
                finish_alloc_locked(set, block, range_off);
                return true;
            };

            if (!allocated) {
                VkDeviceMemory mem = VK_NULL_HANDLE;
                bool use_dedicated = false;
                CardMemory::OptionalReservation res = card_.try_reserve_optional(memory_type, cap);
                if (res) {
                    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    ai.allocationSize = cap;
                    ai.memoryTypeIndex = memory_type;
                    ++sync_alloc_calls;
                    if (card_.allocate_with_reservation(cls, ai, res, &mem) != VK_SUCCESS) {
                        if (!try_alloc_fail_fallback()) {
                            if (cap > size) {
                                use_dedicated = true;
                                cap = size;
                            } else {
                                return false;
                            }
                        }
                    }
                } else {
                    if (!cross_class_checked) {
                        host::os::CheckedLockGuard lk(mu_);
                        uint64_t range_off = 0;
                        Block* block = find_fit_locked(set, size, align, range_off);
                        if (!block && can_cross_class)
                            block = find_cross_class_fit_locked(cls, memory_type, size_class, sub_pool, size, align,
                                                                at_block_cap_locked(soft_max_blocks), true, range_off);
                        cross_class_checked = true;
                        if (!block)
                            adopt_from_reserve(set, block, range_off, /*under_pressure=*/true,
                                               /*allow_any_fit=*/size_class >= 2,
                                               /*allow_oversize=*/is_oversize_slab);
                        if (block)
                            finish_alloc_locked(set, block, range_off);
                    }
                    if (!allocated) {
                        if (cls == MemClass::Streamed)
                            cap = std::max(effective_streamed_slab_bytes(size_class, sub_pool, size, /*critical=*/true),
                                           size);
                        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                        ai.allocationSize = cap;
                        ai.memoryTypeIndex = memory_type;
                        ++sync_alloc_calls;
                        if (card_.allocate(cls, ai, &mem) != VK_SUCCESS) {
                            if (!try_alloc_fail_fallback()) {
                                if (cap > size) {
                                    use_dedicated = true;
                                    cap = size;
                                } else {
                                    return false;
                                }
                            }
                        }
                    }
                }
                if (!allocated && use_dedicated) {
                    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    ai.allocationSize = cap;
                    ai.memoryTypeIndex = memory_type;
                    ++sync_alloc_calls;
                    if (card_.allocate(cls, ai, &mem) != VK_SUCCESS && !try_alloc_fail_fallback())
                        return false;
                }

                if (!allocated) {
                    host::os::CheckedLockGuard lk(mu_);
                    stats_.sync_vk_allocs += sync_alloc_calls;
                    if (use_dedicated) {
                        finish_dedicated_locked(mem, cap);
                        return true;
                    }
                    finish_new_slab_locked(set, mem, cap, /*is_demand=*/false);
                }
            }
        }
    }
    if (fresh_block || from_reserve)
        notify_demand_recheck();
    if (abandoned_slot) {
        VkDeviceMemory abandoned_mem = VK_NULL_HANDLE;
        {
            host::os::CheckedLockGuard plk(pregrow_mu_);
            abandoned_slot->abandoned = true;
            for (auto it = pregrow_queue_.begin(); it != pregrow_queue_.end(); ++it) {
                if (it->demand_slot == abandoned_slot) {
                    pregrow_queue_.erase(it);
                    break;
                }
            }
            abandoned_mem = std::exchange(abandoned_slot->mem, VK_NULL_HANDLE);
        }
        if (abandoned_mem != VK_NULL_HANDLE) {
            {
                host::os::CheckedLockGuard slk(mu_);
                auto note_abandoned = [&](ClassStats& cs) {
                    ++cs.vk_allocs;
                    ++cs.vk_frees;
                };
                note_abandoned(stats_.by_size[size_class]);
                note_abandoned(stats_.by_class[size_t(cls)]);
                note_abandoned(stats_);
                ++stats_.pregrow_bg_allocs;
                ++stats_.pregrow_discarded;
            }
            card_.free_async(abandoned_mem);
        }
    }
    if (restore_prio_mem != VK_NULL_HANDLE)
        enqueue_priority_restore(restore_prio_mem, mem_class_priority(cls));
    if (redundant_mem != VK_NULL_HANDLE)
        card_.free_async(redundant_mem);
    if (refill_req)
        request_refill_async(*refill_req);
    return true;
}

VkResult ImageHeap::allocate_dedicated(MemClass cls, uint32_t memory_type, uint64_t size, VkImage dedicated_image,
                                       VkDeviceMemory* out) {
    if (!out)
        return VK_ERROR_INITIALIZATION_FAILED;
    *out = VK_NULL_HANDLE;
    if (size == 0)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;

    if (!pregrow_enabled_.load(std::memory_order_acquire)) {
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = size;
        ai.memoryTypeIndex = memory_type;
        if (dedicated_image != VK_NULL_HANDLE) {
            ded.image = dedicated_image;
            ai.pNext = &ded;
        }
        {
            host::os::CheckedLockGuard lk(mu_);
            ++stats_.sync_vk_allocs;
        }
        return card_.allocate(cls, ai, out);
    }

    auto slot = std::make_shared<DemandSlot>();
    RefillReq dreq{};
    dreq.kind = RefillKind::Demand;
    dreq.cls = cls;
    dreq.memory_type = memory_type;
    dreq.cap = size;
    dreq.min_size = size;
    dreq.dedicated_only = true;
    dreq.dedicated_image = dedicated_image;
    dreq.demand_slot = slot;

    host::os::CheckedUniqueLock plk(pregrow_mu_);
    if (pregrow_stop_.load(std::memory_order_acquire) || !pregrow_enabled_.load(std::memory_order_acquire))
        return VK_ERROR_DEVICE_LOST;
    enqueue_demand_locked(dreq);
    struct WaiterGuard {
        std::atomic<uint32_t>& w;
        explicit WaiterGuard(std::atomic<uint32_t>& ctr) noexcept : w(ctr) {
            w.fetch_add(1, std::memory_order_acq_rel);
        }
        ~WaiterGuard() noexcept { w.fetch_sub(1, std::memory_order_acq_rel); }
    } wg{pregrow_waiters_};
    // Wait until `slot->done` (stop_pregrow_worker() completes queued slots immediately with VK_ERROR_DEVICE_LOST and
    // joins any in-flight worker call so `dedicated_image` can never be destroyed while vkAllocateMemory reads it).
    plk.wait(pregrow_idle_cv_, [&] { return slot->done; });
    *out = std::exchange(slot->mem, VK_NULL_HANDLE);
    return slot->res;
}

void ImageHeap::free(const Allocation& a) {
    if (!a.block)
        return;
    // In tests with a synthetic heap probe, refresh the lock-free pressure hint outside mu_ before deciding reserve
    // retention bounds.
    if (__builtin_expect(card_.has_heap_probe_for_test(), 0))
        (void)card_.pressure_state();
    VkDeviceMemory mem_to_free = VK_NULL_HANDLE;
    std::vector<VkDeviceMemory> extra_to_free;
    std::unique_ptr<Block> pending_demote_block;
    uint64_t pending_demote_gen = 0;
    bool notify_waiters = false;
    {
        host::os::CheckedLockGuard lk(mu_);
        auto* b = static_cast<Block*>(a.block);
        const uint8_t sc = b->size_class;
        const MemClass cls = b->cls;
        if (b->dedicated) {
            const uint64_t cap = b->capacity;
            mem_to_free = b->memory;
            auto update_ded_free = [&](ClassStats& cs) {
                --cs.blocks;
                cs.block_bytes -= cap;
                cs.used_bytes -= a.size;
                --cs.dedicated_blocks;
                cs.dedicated_bytes -= cap;
                ++cs.vk_frees;
            };
            update_ded_free(stats_.by_size[sc]);
            update_ded_free(stats_.by_class[size_t(cls)]);
            update_ded_free(stats_);
            dedicated_blocks_.erase(b);
            emptied_.fetch_add(1, std::memory_order_release);
            sync_card_occupancy_locked();
        } else {
            insert_free(b, a.offset, a.size);
            b->used -= a.size;
            b->set->used_bytes -= a.size;
            --b->live;
            sync_block_meta(b);
            if (b->live > 0) {
                auto update_partial_free = [&](ClassStats& cs) {
                    cs.used_bytes -= a.size;
                    cs.partial_slack_bytes += a.size;
                    update_peak_slack(cs);
                };
                update_partial_free(stats_.by_size[sc]);
                update_partial_free(stats_.by_class[size_t(cls)]);
                update_partial_free(stats_);
                sync_card_occupancy_locked();
                notify_waiters = true;
            } else {
                emptied_.fetch_add(1, std::memory_order_release);
                const size_t set_blocks_before = b->set->blocks.size();
                const uint64_t set_block_bytes_before = b->set->block_bytes;
                const uint64_t set_used_after = b->set->used_bytes;
                const uint64_t cap = b->capacity;
                const uint32_t mtype = b->memory_type;
                std::unique_ptr<Block> owned = detach_from_set_locked(b);

                bool keep_in_reserve = false;
                bool critical_pressure = false;
                if (cls == MemClass::Streamed) {
                    critical_pressure = card_.pressure_level_hint() >= 2;
                    const uint32_t max_bucket = streamed_reserve_max(cap, critical_pressure);
                    const uint32_t cur_bucket = count_reserve_locked(MemClass::Streamed, mtype, cap);
                    const uint32_t target = critical_pressure ? 1u : streamed_reserve_target(cap);
                    const bool high_slack_excess =
                        !critical_pressure && cur_bucket >= target &&
                        should_shed_empty_streamed(cls, set_blocks_before, set_block_bytes_before, set_used_after, cap);
                    keep_in_reserve =
                        (max_bucket > 0) && !high_slack_excess &&
                        (cap >= kStreamedOversizeBlockBytes ||
                         cap <= (critical_pressure ? kCriticalStreamedReserveBytes : kMaxStreamedReserveBytes));
                } else {
                    const bool oversize_critical =
                        (cap >= kStreamedOversizeBlockBytes && card_.pressure_level_hint() >= 2);
                    keep_in_reserve = !oversize_critical && count_reserve_locked(cls, mtype, cap) == 0;
                }

                if (!keep_in_reserve) {
                    mem_to_free = owned->memory;
                    owned->free.clear();
                    owned->by_size.clear();
                    owned->largest_free = 0;
                    auto update_evict_direct = [&](ClassStats& cs) {
                        --cs.blocks;
                        cs.block_bytes -= cap;
                        cs.used_bytes -= a.size;
                        --cs.partial_blocks;
                        cs.partial_slack_bytes -= (cap - a.size);
                        ++cs.vk_frees;
                    };
                    update_evict_direct(stats_.by_size[sc]);
                    update_evict_direct(stats_.by_class[size_t(cls)]);
                    update_evict_direct(stats_);
                    ++stats_.reserve_evictions;
                } else {
                    owned->pregrown = false;
                    owned->last_empty_ns = now_ns();
                    auto update_to_empty = [&](ClassStats& cs) {
                        cs.used_bytes -= a.size;
                        --cs.partial_blocks;
                        cs.partial_slack_bytes -= (cap - a.size);
                        ++cs.empty_blocks;
                        cs.empty_block_bytes += cap;
                    };
                    update_to_empty(stats_.by_size[sc]);
                    update_to_empty(stats_.by_class[size_t(cls)]);
                    update_to_empty(stats_);
                    // Demote retained non-streamed warm slabs to priority 0.0 strictly outside mu_ so CardMemory's
                    // driver_alloc_mu_ can never block streamed reserve hits or evict_idle_reserve() on mu_.
                    if (cls != MemClass::Streamed && card_.is_device_heap_type(mtype)) {
                        pending_demote_gen = release_empty_gen_.load(std::memory_order_acquire);
                        pending_demote_block = std::move(owned);
                    } else {
                        reserve_.push_back(std::move(owned));
                        reserve_count_.store(reserve_.size(), std::memory_order_release);
                        if (cls == MemClass::Streamed)
                            trim_streamed_reserve_locked(mtype, critical_pressure, extra_to_free);
                        update_peak_slack(stats_.by_size[sc]);
                        update_peak_slack(stats_.by_class[size_t(cls)]);
                        update_peak_slack(stats_);
                        notify_waiters = true;
                    }
                }
                sync_card_occupancy_locked();
            }
        }
    }
    if (pending_demote_block) {
        cancel_pending_priority_restore(pending_demote_block->memory);
        card_.set_memory_priority(pending_demote_block->memory, 0.0f);
        pending_demote_block->priority_demoted = true;
        host::os::CheckedLockGuard lk(mu_);
        const uint8_t sc = pending_demote_block->size_class;
        const MemClass cls = pending_demote_block->cls;
        const uint32_t mtype = pending_demote_block->memory_type;
        const uint64_t cap = pending_demote_block->capacity;
        const bool still_keep = release_empty_gen_.load(std::memory_order_acquire) == pending_demote_gen &&
                                count_reserve_locked(cls, mtype, cap) == 0;
        if (still_keep) {
            reserve_.push_back(std::move(pending_demote_block));
            reserve_count_.store(reserve_.size(), std::memory_order_release);
            update_peak_slack(stats_.by_size[sc]);
            update_peak_slack(stats_.by_class[size_t(cls)]);
            update_peak_slack(stats_);
            notify_waiters = true;
        } else {
            mem_to_free = pending_demote_block->memory;
            auto update_evict_detached = [&](ClassStats& cs) {
                --cs.blocks;
                cs.block_bytes -= cap;
                --cs.empty_blocks;
                cs.empty_block_bytes -= cap;
                ++cs.vk_frees;
            };
            update_evict_detached(stats_.by_size[sc]);
            update_evict_detached(stats_.by_class[size_t(cls)]);
            update_evict_detached(stats_);
            ++stats_.reserve_evictions;
            pending_demote_block.reset();
        }
        sync_card_occupancy_locked();
    }
    if (notify_waiters)
        notify_demand_recheck();
    if (mem_to_free != VK_NULL_HANDLE) {
        cancel_pending_priority_restore(mem_to_free);
        card_.free_async(mem_to_free);
    }
    for (VkDeviceMemory mem : extra_to_free) {
        cancel_pending_priority_restore(mem);
        card_.free_async(mem);
    }
}

void ImageHeap::evict_idle_reserve(uint64_t now, uint64_t idle_ns) {
    if (reserve_count_.load(std::memory_order_acquire) == 0)
        return;
    std::vector<VkDeviceMemory> to_free;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (reserve_.empty())
            return;
        const bool critical = card_.pressure_level_hint() >= 2;
        if (critical) {
            // Trim Streamed reserve across all memory types to critical bounds immediately.
            std::vector<uint32_t> mtypes;
            for (const auto& b : reserve_) {
                if (b->cls == MemClass::Streamed &&
                    std::find(mtypes.begin(), mtypes.end(), b->memory_type) == mtypes.end())
                    mtypes.push_back(b->memory_type);
            }
            for (uint32_t mt : mtypes)
                trim_streamed_reserve_locked(mt, /*critical=*/true, to_free);
        }

        // Evict idle slabs past `idle_ns`: any unused non-streamed slab, any idle 64 MiB oversize slab, any Streamed
        // slab whose bucket has no live occupied blocks, or excess Streamed slabs above target.
        size_t i = 0;
        while (i < reserve_.size()) {
            const Block* b = reserve_[i].get();
            const bool aged = (now >= b->last_empty_ns && now - b->last_empty_ns >= idle_ns);
            if (!aged) {
                ++i;
                continue;
            }
            bool evict = false;
            if (b->cls != MemClass::Streamed) {
                evict = true;
            } else if (b->capacity >= kStreamedOversizeBlockBytes) {
                evict = true;
            } else if (!has_live_streamed_for_cap_locked(b->memory_type, b->capacity)) {
                evict = true;
            } else {
                const uint32_t keep = critical ? 1u : streamed_reserve_target(b->capacity);
                evict = count_reserve_locked(MemClass::Streamed, b->memory_type, b->capacity) > keep;
            }
            if (evict)
                to_free.push_back(erase_reserve_index_locked(i));
            else
                ++i;
        }
        if (!to_free.empty())
            sync_card_occupancy_locked();
    }
    for (VkDeviceMemory mem : to_free) {
        cancel_pending_priority_restore(mem);
        card_.free_async(mem);
    }
}

void ImageHeap::trim_pressure_reserve(uint64_t keep_streamed_bytes) {
    if (reserve_count_.load(std::memory_order_acquire) == 0)
        return;
    std::vector<VkDeviceMemory> to_free;
    {
        host::os::CheckedLockGuard lk(mu_);
        if (reserve_.empty())
            return;
        // 1. Evict all non-Streamed slabs and all 64 MiB oversize slabs immediately.
        size_t i = 0;
        while (i < reserve_.size()) {
            const Block* b = reserve_[i].get();
            if (b->cls != MemClass::Streamed || b->capacity >= kStreamedOversizeBlockBytes)
                to_free.push_back(erase_reserve_index_locked(i));
            else
                ++i;
        }
        // 2. Keep at most 1 spare per (memory_type, capacity) bucket.
        for (;;) {
            size_t victim = SIZE_MAX;
            uint64_t oldest_ns = UINT64_MAX;
            for (size_t j = 0; j < reserve_.size(); ++j) {
                const Block* b = reserve_[j].get();
                if (count_reserve_locked(b->cls, b->memory_type, b->capacity) > 1u) {
                    if (victim == SIZE_MAX || b->last_empty_ns < oldest_ns) {
                        victim = j;
                        oldest_ns = b->last_empty_ns;
                    }
                }
            }
            if (victim == SIZE_MAX)
                break;
            to_free.push_back(erase_reserve_index_locked(victim));
        }
        // 3. Enforce total streamed reserve <= keep_streamed_bytes (evict largest/oldest slabs first so compact
        //    warm spares survive to absorb recording-thread allocations without synchronous vkAllocateMemory).
        auto total_streamed_bytes = [&]() HOST_REQUIRES(mu_) -> uint64_t {
            uint64_t sum = 0;
            for (const auto& b : reserve_)
                sum += b->capacity;
            return sum;
        };
        while (total_streamed_bytes() > keep_streamed_bytes && !reserve_.empty()) {
            size_t victim = 0;
            for (size_t j = 1; j < reserve_.size(); ++j) {
                if (reserve_[j]->capacity > reserve_[victim]->capacity ||
                    (reserve_[j]->capacity == reserve_[victim]->capacity &&
                     reserve_[j]->last_empty_ns < reserve_[victim]->last_empty_ns))
                    victim = j;
            }
            to_free.push_back(erase_reserve_index_locked(victim));
        }
        if (!to_free.empty())
            sync_card_occupancy_locked();
    }
    for (VkDeviceMemory mem : to_free) {
        cancel_pending_priority_restore(mem);
        card_.free_async(mem);
    }
}

void ImageHeap::release_empty() {
    {
        // Cancel queued unstarted Speculative refills outside mu_ (never nest pregrow_mu_ and mu_).
        // Preserve queued Demand requests so active recording-thread misses never stall or drop, and bump
        // pregrow_recheck_seq_ so waiting callers can re-check freed holes immediately.
        host::os::CheckedLockGuard plk(pregrow_mu_);
        std::erase_if(pregrow_queue_,
                      [](const RefillReq& req) noexcept { return req.kind == RefillKind::Speculative; });
        ++pregrow_recheck_seq_;
        pregrow_idle_cv_.notify_all();
    }
    std::vector<VkDeviceMemory> to_free;
    {
        host::os::CheckedLockGuard lk(mu_);
        release_empty_gen_.fetch_add(1, std::memory_order_acq_rel);
        to_free.reserve(reserve_.size());
        while (!reserve_.empty())
            to_free.push_back(erase_reserve_index_locked(reserve_.size() - 1));
        sync_card_occupancy_locked();
    }
    for (VkDeviceMemory mem : to_free) {
        cancel_pending_priority_restore(mem);
        card_.free_async(mem);
    }
}

void ImageHeap::ensure_worker_started_locked() {
    const uint32_t me = os::process_id();
    if (!pregrow_thread_.joinable() || pregrow_pid_ != me) {
        if (pregrow_thread_.joinable())
            pregrow_thread_.detach();
        pregrow_stop_.store(false, std::memory_order_release);
        pregrow_pid_ = me;
        pregrow_thread_ = std::thread([this] { pregrow_worker_loop(); });
    }
}

void ImageHeap::enqueue_demand_locked(RefillReq req) {
    ensure_worker_started_locked();
    // Insert ahead of all Speculative prewarms while preserving FIFO order among concurrent Demand callers.
    auto it = pregrow_queue_.begin();
    while (it != pregrow_queue_.end() && it->kind == RefillKind::Demand)
        ++it;
    pregrow_queue_.insert(it, std::move(req));
    pregrow_cv_.notify_one();
}

void ImageHeap::notify_demand_recheck() {
    if (pregrow_waiters_.load(std::memory_order_acquire) == 0)
        return;
    host::os::CheckedLockGuard plk(pregrow_mu_);
    ++pregrow_recheck_seq_;
    pregrow_idle_cv_.notify_all();
}

void ImageHeap::enqueue_priority_restore(VkDeviceMemory mem, float priority) {
    if (mem == VK_NULL_HANDLE)
        return;
    if (!pregrow_enabled_.load(std::memory_order_acquire)) {
        card_.set_memory_priority(mem, priority);
        return;
    }
    host::os::CheckedLockGuard lk(pregrow_mu_);
    if (!pregrow_enabled_.load(std::memory_order_acquire) || pregrow_stop_.load(std::memory_order_acquire))
        return;
    ensure_worker_started_locked();
    for (auto& p : prio_restore_queue_) {
        if (p.mem == mem) {
            p.priority = priority;
            pregrow_cv_.notify_one();
            return;
        }
    }
    prio_restore_queue_.push_back({mem, priority});
    pending_prio_restores_.store(prio_restore_queue_.size(), std::memory_order_release);
    pregrow_cv_.notify_one();
}

void ImageHeap::cancel_pending_priority_restore(VkDeviceMemory mem) {
    if (mem == VK_NULL_HANDLE || pending_prio_restores_.load(std::memory_order_acquire) == 0)
        return;
    host::os::CheckedLockGuard lk(pregrow_mu_);
    std::erase_if(prio_restore_queue_, [&](const PrioRestoreReq& p) noexcept { return p.mem == mem; });
    pending_prio_restores_.store(prio_restore_queue_.size(), std::memory_order_release);
}

void ImageHeap::request_refill_async(RefillReq req) {
    host::os::CheckedLockGuard lk(pregrow_mu_);
    if (!pregrow_enabled_.load(std::memory_order_acquire) || pregrow_stop_.load(std::memory_order_acquire))
        return;
    if (pregrow_inflight_req_ && pregrow_inflight_req_->same_speculative_bucket(req)) {
        if (req.explicit_prewarm)
            pregrow_inflight_req_->explicit_prewarm = true;
        if (req.enqueue_gen == pregrow_inflight_req_->enqueue_gen)
            return;
        // A newer request after release_empty() must not be dropped because an older canceled in-flight request
        // matched.
    }
    for (auto& queued : pregrow_queue_) {
        if (queued.same_speculative_bucket(req)) {
            queued.explicit_prewarm |= req.explicit_prewarm;
            queued.enqueue_gen = std::max(queued.enqueue_gen, req.enqueue_gen);
            if (req.min_size > queued.min_size)
                queued.min_size = req.min_size;
            return;
        }
    }
    ensure_worker_started_locked();
    pregrow_queue_.push_back(std::move(req));
    pregrow_cv_.notify_one();
}

void ImageHeap::stop_pregrow_worker(bool disable) {
    std::thread t;
    {
        host::os::CheckedLockGuard lk(pregrow_mu_);
        if (disable)
            pregrow_enabled_.store(false, std::memory_order_release);
        pregrow_stop_.store(true, std::memory_order_release);
        for (auto& req : pregrow_queue_) {
            if (req.demand_slot) {
                req.demand_slot->res = VK_ERROR_DEVICE_LOST;
                req.demand_slot->done = true;
            }
        }
        pregrow_queue_.clear();
        prio_restore_queue_.clear();
        pending_prio_restores_.store(0, std::memory_order_release);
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

void ImageHeap::pregrow_worker_loop() {
#ifdef __linux__
    // S1: Worker may be spawned lazily from a guest thread (CreateSrvAtAddress); clear inherited guest TEB %gs base.
    (void)syscall(SYS_arch_prctl, ARCH_SET_GS, 0ul);
#endif
    os::set_current_thread_name("img-heap-pool");
    for (;;) {
        std::optional<RefillReq> req;
        std::optional<PrioRestoreReq> prio_req;
        {
            host::os::CheckedUniqueLock lk(pregrow_mu_);
            lk.wait(pregrow_cv_, [&]() HOST_REQUIRES(pregrow_mu_) {
                return pregrow_stop_.load(std::memory_order_acquire) || !pregrow_queue_.empty() ||
                       !prio_restore_queue_.empty();
            });
            if (pregrow_stop_.load(std::memory_order_acquire))
                return;
            // Strict priority: recording-thread Demand allocations first, then fire-and-forget priority restores,
            // then Speculative reserve refills.
            if (!pregrow_queue_.empty() && pregrow_queue_.front().kind == RefillKind::Demand) {
                req = std::move(pregrow_queue_.front());
                pregrow_queue_.erase(pregrow_queue_.begin());
                pregrow_inflight_req_ = *req;
            } else if (!prio_restore_queue_.empty()) {
                prio_req = prio_restore_queue_.front();
                prio_restore_queue_.erase(prio_restore_queue_.begin());
                pending_prio_restores_.store(prio_restore_queue_.size(), std::memory_order_release);
                prio_restore_inflight_ = true;
            } else {
                req = std::move(pregrow_queue_.front());
                pregrow_queue_.erase(pregrow_queue_.begin());
                pregrow_inflight_req_ = *req;
            }
        }
        if (prio_req) {
            card_.set_memory_priority(prio_req->mem, prio_req->priority);
            host::os::CheckedLockGuard lk(pregrow_mu_);
            prio_restore_inflight_ = false;
            pregrow_idle_cv_.notify_all();
            continue;
        }
        if (req->kind == RefillKind::Demand)
            execute_demand_alloc(std::move(*req));
        else
            refill_reserve_slab(std::move(*req));
        {
            host::os::CheckedLockGuard lk(pregrow_mu_);
            pregrow_inflight_req_.reset();
            pregrow_idle_cv_.notify_all();
        }
    }
}

void ImageHeap::execute_demand_alloc(RefillReq req) {
    const std::shared_ptr<DemandSlot>& slot = req.demand_slot;
    if (!slot)
        return;
    {
        host::os::CheckedLockGuard plk(pregrow_mu_);
        if (slot->abandoned || pregrow_stop_.load(std::memory_order_acquire)) {
            slot->res = VK_ERROR_DEVICE_LOST;
            slot->done = true;
            pregrow_idle_cv_.notify_all();
            return;
        }
    }

    if (req.dedicated_only) {
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.cap;
        ai.memoryTypeIndex = req.memory_type;
        if (req.dedicated_image != VK_NULL_HANDLE) {
            ded.image = req.dedicated_image;
            ai.pNext = &ded;
        }
        VkDeviceMemory mem = VK_NULL_HANDLE;
        const VkResult r = card_.allocate(req.cls, ai, &mem);
        VkDeviceMemory discard_mem = VK_NULL_HANDLE;
        bool stopping = false;
        {
            host::os::CheckedLockGuard plk(pregrow_mu_);
            stopping = pregrow_stop_.load(std::memory_order_acquire);
            if (slot->abandoned || stopping) {
                discard_mem = mem;
                slot->res = VK_ERROR_DEVICE_LOST;
                slot->done = true;
            } else {
                slot->mem = (r == VK_SUCCESS) ? mem : VK_NULL_HANDLE;
                slot->cap = req.cap;
                slot->dedicated = true;
                slot->res = r;
                slot->done = true;
                if (r == VK_SUCCESS)
                    dedicated_offthread_allocs_.fetch_add(1, std::memory_order_relaxed);
            }
            pregrow_idle_cv_.notify_all();
        }
        if (discard_mem != VK_NULL_HANDLE) {
            if (stopping || pregrow_stop_.load(std::memory_order_acquire))
                card_.free(discard_mem);
            else
                card_.free_async(discard_mem);
        }
        return;
    }

    // Slab Demand allocation: evaluate live pressure to step Streamed slabs down to compact sizing under
    // under_pressure || near_pressure, try optional reservation first, then mandatory card_.allocate() on
    // img-heap-pool (NEVER declined for pressure, max_reserve_bytes, soft_max_blocks, or release_empty_gen_), with
    // exact-fit OOM rescue right here if the slab fails driver allocation.
    const bool is_streamed = (req.cls == MemClass::Streamed);
    const CardMemory::PressureState ps = card_.pressure_state();
    const bool compact = is_streamed && ps.valid && (ps.under_pressure || ps.near_pressure || streamed_critical(ps));
    uint64_t eff_cap =
        is_streamed
            ? std::max(effective_streamed_slab_bytes(req.size_class, req.sub_pool, req.min_size, compact), req.min_size)
            : std::max(req.cap, req.min_size);

    VkDeviceMemory mem = VK_NULL_HANDLE;
    bool use_dedicated = false;
    VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;

    CardMemory::OptionalReservation res = card_.try_reserve_optional(req.memory_type, eff_cap);
    if (res) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = eff_cap;
        ai.memoryTypeIndex = req.memory_type;
        r = card_.allocate_with_reservation(req.cls, ai, res, &mem);
    } else {
        if (is_streamed)
            eff_cap =
                std::max(effective_streamed_slab_bytes(req.size_class, req.sub_pool, req.min_size, /*critical=*/true),
                         req.min_size);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = eff_cap;
        ai.memoryTypeIndex = req.memory_type;
        r = card_.allocate(req.cls, ai, &mem);
    }

    // Last-resort exact-fit OOM rescue on img-heap-pool if a multi-image slab failed driver allocation.
    if ((r != VK_SUCCESS || mem == VK_NULL_HANDLE) && eff_cap > req.min_size && req.min_size > 0) {
        use_dedicated = true;
        eff_cap = req.min_size;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = eff_cap;
        ai.memoryTypeIndex = req.memory_type;
        r = card_.allocate(req.cls, ai, &mem);
    }

    VkDeviceMemory discard_mem = VK_NULL_HANDLE;
    bool stopping = false;
    {
        host::os::CheckedLockGuard plk(pregrow_mu_);
        stopping = pregrow_stop_.load(std::memory_order_acquire);
        if (slot->abandoned || stopping) {
            discard_mem = mem;
            slot->res = VK_ERROR_DEVICE_LOST;
            slot->done = true;
        } else {
            slot->mem = (r == VK_SUCCESS) ? mem : VK_NULL_HANDLE;
            slot->cap = eff_cap;
            slot->dedicated = use_dedicated;
            slot->res = r;
            slot->done = true;
        }
        pregrow_idle_cv_.notify_all();
    }
    if (discard_mem != VK_NULL_HANDLE) {
        {
            host::os::CheckedLockGuard lk(mu_);
            auto note_discard = [&](ClassStats& cs) {
                ++cs.vk_allocs;
                ++cs.vk_frees;
            };
            note_discard(stats_.by_size[req.size_class]);
            note_discard(stats_.by_class[size_t(req.cls)]);
            note_discard(stats_);
            ++stats_.pregrow_bg_allocs;
            ++stats_.pregrow_discarded;
        }
        if (stopping || pregrow_stop_.load(std::memory_order_acquire))
            card_.free(discard_mem);
        else
            card_.free_async(discard_mem);
    }
}

void ImageHeap::refill_reserve_slab(RefillReq req) {
    const uint64_t soft_cap_override = soft_max_blocks_for_test_.load(std::memory_order_acquire);
    const uint64_t soft_max_blocks = soft_cap_override ? soft_cap_override : kSoftMaxImageHeapBlocks;
    const uint64_t cap = req.cap;
    const bool is_streamed = (req.cls == MemClass::Streamed);
    const uint32_t target = is_streamed ? streamed_reserve_target(cap) : 1u;
    if (target == 0 || cap == 0)
        return;

    for (uint32_t attempt = 0; attempt < target; ++attempt) {
        {
            host::os::CheckedLockGuard lk(mu_);
            if (pregrow_stop_.load(std::memory_order_acquire) || !pregrow_enabled_.load(std::memory_order_acquire))
                return;
            if (release_empty_gen_.load(std::memory_order_acquire) != req.enqueue_gen)
                return;
            if (stats_.blocks >= soft_max_blocks)
                return;
            if (count_reserve_locked(req.cls, req.memory_type, cap) >= target)
                return;
            if (is_streamed && streamed_reserve_bytes_locked(req.memory_type) + cap > kMaxStreamedReserveBytes)
                return;
            if (!req.explicit_prewarm && is_streamed && !has_live_streamed_for_cap_locked(req.memory_type, cap))
                return;
        }

        // Strictly outside mu_ and pregrow_mu_: evaluate live VRAM pressure, reserve optional headroom, and allocate.
        const CardMemory::PressureState ps = card_.pressure_state();
        const uint64_t trig_margin = ps.valid ? std::min<uint64_t>(256ull << 20, ps.budget / 8) : 0;
        const bool compact_band = is_streamed && ps.valid && !ps.under_pressure && ps.near_pressure;
        const uint64_t eff_cap =
            compact_band
                ? std::max(req.min_size,
                           std::min(cap, streamed_compact_slab_bytes(req.size_class, req.sub_pool, req.min_size)))
                : cap;
        const uint32_t eff_target = compact_band ? 1u : target;
        if (attempt >= eff_target)
            return;
        const bool pressure_stop = ps.valid && (ps.under_pressure || ps.available_bytes <= trig_margin ||
                                                ps.available_bytes - trig_margin < eff_cap);
        if (pressure_stop) {
            host::os::CheckedLockGuard lk(mu_);
            ++stats_.pregrow_skipped_pressure;
            return;
        }
        if (compact_band || eff_cap != cap) {
            const uint64_t max_reserve_bytes = compact_band ? (8ull << 20) : kMaxStreamedReserveBytes;
            host::os::CheckedLockGuard lk(mu_);
            if (count_reserve_locked(req.cls, req.memory_type, eff_cap) >= eff_target ||
                (is_streamed && streamed_reserve_bytes_locked(req.memory_type) + eff_cap > max_reserve_bytes))
                return;
        }
        if (pregrow_stop_.load(std::memory_order_acquire) || !pregrow_enabled_.load(std::memory_order_acquire))
            return;

        CardMemory::OptionalReservation res = card_.try_reserve_optional(req.memory_type, eff_cap);
        if (!res) {
            host::os::CheckedLockGuard lk(mu_);
            ++stats_.pregrow_skipped_pressure;
            return;
        }
        struct CancelCtx {
            const ImageHeap* self;
            uint64_t enqueue_gen;
        };
        CancelCtx cancel_ctx{this, req.enqueue_gen};
        auto is_cancelled = [](void* raw) -> bool {
            const auto* c = static_cast<const CancelCtx*>(raw);
            return c->self->pregrow_stop_.load(std::memory_order_acquire) ||
                   !c->self->pregrow_enabled_.load(std::memory_order_acquire) ||
                   c->self->release_empty_gen_.load(std::memory_order_acquire) != c->enqueue_gen;
        };
        if (is_cancelled(&cancel_ctx))
            return;

        {
            host::os::CheckedLockGuard plk(pregrow_mu_);
            if (pregrow_inflight_req_)
                pregrow_inflight_req_->cap = eff_cap;
            pregrow_in_driver_alloc_ = true;
        }
        struct InflightAllocGuard {
            ImageHeap* self;
            uint64_t pub_seq = 0;
            MemClass pub_cls = MemClass::Streamed;
            uint32_t pub_mt = UINT32_MAX;
            uint64_t pub_cap = 0;
            ~InflightAllocGuard() {
                host::os::CheckedLockGuard plk(self->pregrow_mu_);
                self->pregrow_in_driver_alloc_ = false;
                ++self->pregrow_done_seq_;
                if (pub_seq != 0) {
                    self->pregrow_last_pub_cls_ = pub_cls;
                    self->pregrow_last_pub_mt_ = pub_mt;
                    self->pregrow_last_pub_cap_ = pub_cap;
                    self->pregrow_last_pub_seq_ = pub_seq;
                }
                self->pregrow_idle_cv_.notify_all();
            }
        } alloc_guard{this};

        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = eff_cap;
        ai.memoryTypeIndex = req.memory_type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (card_.allocate_with_reservation(req.cls, ai, res, &mem, is_cancelled, &cancel_ctx) != VK_SUCCESS ||
            mem == VK_NULL_HANDLE)
            return;

        const bool stopping_now =
            pregrow_stop_.load(std::memory_order_acquire) || !pregrow_enabled_.load(std::memory_order_acquire);
        bool post_pressure = false;
        if (!stopping_now) {
            const CardMemory::PressureState ps_post = card_.pressure_state();
            const uint64_t post_trig = ps_post.valid ? std::min<uint64_t>(256ull << 20, ps_post.budget / 8) : 0;
            post_pressure = ps_post.valid && (ps_post.under_pressure || ps_post.available_bytes <= post_trig);
        }

        bool kept = false;
        {
            host::os::CheckedLockGuard lk(mu_);
            const bool still_active =
                !pregrow_stop_.load(std::memory_order_acquire) && pregrow_enabled_.load(std::memory_order_acquire);
            const uint64_t max_reserve_bytes = compact_band ? (8ull << 20) : kMaxStreamedReserveBytes;
            const bool still_needed =
                count_reserve_locked(req.cls, req.memory_type, eff_cap) < eff_target &&
                (!is_streamed || streamed_reserve_bytes_locked(req.memory_type) + eff_cap <= max_reserve_bytes) &&
                (req.explicit_prewarm || !is_streamed || has_live_streamed_for_cap_locked(req.memory_type, eff_cap) ||
                 has_live_streamed_for_cap_locked(req.memory_type, cap));
            const bool still_valid = still_active && !post_pressure &&
                                     release_empty_gen_.load(std::memory_order_acquire) == req.enqueue_gen &&
                                     stats_.blocks < soft_max_blocks && still_needed;
            if (still_valid) {
                auto b = std::make_unique<Block>();
                b->set = nullptr;
                b->set_index = SIZE_MAX;
                b->block_id = next_block_id_++;
                b->cls = req.cls;
                b->memory_type = req.memory_type;
                b->size_class = req.size_class;
                b->dedicated = false;
                b->pregrown = true;
                b->priority_demoted = false;
                b->last_empty_ns = now_ns();
                b->capacity = eff_cap;
                b->memory = mem;
                Block* raw = b.get();
                insert_free(raw, 0, eff_cap);
                reserve_.push_back(std::move(b));
                alloc_guard.pub_seq = pregrow_pub_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
                alloc_guard.pub_cls = req.cls;
                alloc_guard.pub_mt = req.memory_type;
                alloc_guard.pub_cap = eff_cap;
                reserve_count_.store(reserve_.size(), std::memory_order_release);
                auto add_empty_stats = [&](ClassStats& cs) {
                    ++cs.blocks;
                    cs.block_bytes += eff_cap;
                    ++cs.empty_blocks;
                    cs.empty_block_bytes += eff_cap;
                    ++cs.vk_allocs;
                    update_peak_slack(cs);
                };
                add_empty_stats(stats_.by_size[req.size_class]);
                add_empty_stats(stats_.by_class[size_t(req.cls)]);
                add_empty_stats(stats_);
                ++stats_.pregrow_bg_allocs;
                sync_card_occupancy_locked();
                kept = true;
            } else {
                auto note_discard_stats = [&](ClassStats& cs) {
                    ++cs.vk_allocs;
                    ++cs.vk_frees;
                };
                note_discard_stats(stats_.by_size[req.size_class]);
                note_discard_stats(stats_.by_class[size_t(req.cls)]);
                note_discard_stats(stats_);
                ++stats_.pregrow_discarded;
                if (post_pressure)
                    ++stats_.pregrow_skipped_pressure;
            }
        }

        if (!kept) {
            if (pregrow_stop_.load(std::memory_order_acquire))
                card_.free(mem);
            else
                card_.free_async(mem);
            return;
        }
    }
}

ImageHeap::Stats ImageHeap::stats() const {
    host::os::CheckedLockGuard lk(mu_);
    Stats s = stats_;
    s.dedicated_offthread_allocs = dedicated_offthread_allocs_.load(std::memory_order_relaxed);
    return s;
}

} // namespace host::gfx::memory
