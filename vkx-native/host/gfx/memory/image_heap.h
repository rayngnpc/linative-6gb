#pragma once

// Suballocation of image memory from blocks the card owner allocates (card_memory.h). One occupied set per (memory
// type, class, size class, sub_pool): an image of class `targets` never shares a block, and so a priority, with a
// texture; a streamed texture never pins a block that permanent textures hold; and tight size classes prevent smaller
// textures from pinning large slabs.
//
// Right-sized slab capacities (unconditional, zero runtime flags):
//   - Non-streamed (`Texture`, `Target`): 2 / 2 / 4 / 8 / 32 MiB.
//   - `Streamed` on >= 8 GiB heaps while headroom is non-critical: 4 / 4 / 4 / 8 / 16 MiB (+ 64 MiB for >8..32 MiB),
//     slashing VkDeviceMemory object count, vkAllocateMemory ioctls, and <=1M / <=2M packing tail slack.
//   - `Streamed` under critical VRAM pressure or on < 8 GiB heaps: compact 1 / 1 / 2 / 4 / 8-or-16 MiB (+ 64 MiB).
//
// Shared reserved slab pool & off-frame lifecycle:
//   - Emptied slabs return into a shared capacity-indexed `reserve_` pool (no size-class siloing) instead of calling
//     vkFreeMemory on frame threads, and excess slabs beyond the reserve cap evict asynchronously via
//     card_.free_async().
//   - Recording/sub-render threads adopt fitting slabs from `reserve_` in O(1) without calling vkAllocateMemory or
//     taking CardMemory::driver_alloc_mu_ (and never fall back to per-texture dedicated allocations under pressure;
//     exact-fit dedicated is strictly a last-resort OOM rescue if even a compact slab vkAllocateMemory fails).
//   - A lazy background worker (`img-heap-pool`) refills active Streamed reserve buckets off-frame whenever headroom is
//     non-critical, while `evict_idle_reserve()` and `release_empty()` return idle or pressure-reclaimed slabs
//     off-frame.

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gfx/memory/card_memory.h"
#include "os/thread_safety.h"

namespace host::gfx::memory {

class ImageHeap {
  public:
    // Each upper bound has its own slab pool.
    static constexpr uint64_t kSmallBytes = 64ull << 10, kSmallBlockBytes = 2ull << 20;
    static constexpr uint64_t kSubMediumBytes = 256ull << 10, kSubMediumBlockBytes = 2ull << 20;
    // Streamed class 2 (>256 KiB..1 MiB) internally splits at 512 KiB (both sub-pools use 2 MiB slabs and report into
    // stats_.by_size[2]) so 384..512 KiB textures (512^2 mip tier) never fill the ~640 KiB tail holes of 704..1024 KiB
    // slabs (1024x512 / 1024^2 fine mip tier) and pin them across eviction waves.
    static constexpr uint64_t kMediumSubSplitBytes = 512ull << 10;
    static constexpr uint64_t kMediumBytes = 1ull << 20, kMediumBlockBytes = 4ull << 20;
    static constexpr uint64_t kLargeBytes = 2ull << 20, kLargeBlockBytes = 8ull << 20;

    static constexpr uint64_t kMaxBytes = 8ull << 20, kMaxBlockBytes = 32ull << 20;
    // Streamed textures >8..32 MiB (e.g., 4096^2 BC7 ~21.3 MiB, 4096^2 BC1 ~10.7 MiB, 2048^2 RGBA8 ~21.3 MiB)
    // suballocate from a dedicated sub-pool (size_class 4, sub_pool 1) of 64 MiB slabs (fitting 3 x 4K BC7 or
    // 6 x 4K BC1 with near-zero waste and retaining 1 warm empty slab) so steady-state rank-up/down across 8 MiB
    // avoids vkAllocateMemory/vkFreeMemory churn, while stepping misses down to exact-fit dedicated under pressure.
    static constexpr uint64_t kStreamedMaxBytes = 32ull << 20;
    static constexpr uint64_t kStreamedOversizeBlockBytes = 64ull << 20;

    // Right-sized streamed slab sizes on >= 8 GiB discrete heaps (4/4/4/8/16 MiB while non-critical) with compact
    // step-down (1/1/2/4/16 MiB, or 8 MiB for <=4 MiB class-4) under critical VRAM pressure or on < 8 GiB cards.
    // Soft allocation-count guard keeps total ImageHeap VkDeviceMemory objects safely below NVIDIA's 4096 limit.
    static constexpr uint64_t kStreamedSmallBlockBytes = 1ull << 20;
    static constexpr uint64_t kStreamedSubMediumBlockBytes = 1ull << 20;
    static constexpr uint64_t kStreamedMediumBlockBytes = 2ull << 20;
    static constexpr uint64_t kStreamedLargeBlockBytes = 4ull << 20;
    static constexpr uint64_t kStreamedMaxBlockBytes = 16ull << 20;
    static constexpr uint64_t kStreamedCriticalMidMaxBlockBytes = 8ull << 20;
    static constexpr uint64_t kHighVramBudgetThreshold = 8ull << 30;
    static constexpr uint64_t kStreamedLargeVramSmallBlockBytes = 4ull << 20;
    static constexpr uint64_t kStreamedLargeVramSubMediumBlockBytes = 4ull << 20;
    static constexpr uint64_t kStreamedLargeVramMediumBlockBytes = 4ull << 20;
    static constexpr uint64_t kStreamedLargeVramLargeBlockBytes = 8ull << 20;
    static constexpr uint64_t kStreamedLargeVramMaxBlockBytes = 16ull << 20;
    static constexpr uint64_t kSoftMaxImageHeapBlocks = 2400;
    // Bounded Streamed reserve pool caps (for <=16 MiB slabs; 64 MiB oversize keeps at most 1 recycled warm slab under
    // non-critical headroom and 0 under critical pressure).
    static constexpr uint64_t kMaxStreamedReserveBytes = 32ull << 20;
    static constexpr uint64_t kCriticalStreamedReserveBytes = 28ull << 20;
    static constexpr uint64_t kDefaultReserveIdleNs = 10'000'000'000ull;
    // Proactive cross-class hole reuse threshold: when larger non-dedicated Streamed slabs accumulate >= 32 MiB
    // of free holes across >= 64 MiB of backing (>25% slack, e.g. >= 16 x 4 MiB class-3 slabs or >= 4 x 16 MiB
    // class-4 slabs), pack smaller Streamed textures into those holes even before VRAM pressure triggers.
    static constexpr uint64_t kHighSlackCrossClassMinBackingBytes = 64ull << 20;
    static constexpr uint64_t kHighSlackCrossClassMinBytes = 32ull << 20;

    struct Allocation {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t offset = 0, size = 0;
        void* block = nullptr; // null: not from this heap
        uint64_t block_id = 0;
        uint64_t block_capacity = 0;
        bool dedicated = false;
    };
    struct ClassStats {
        uint64_t blocks = 0, block_bytes = 0, used_bytes = 0;
        // VM-06: Decomposition of unused slab backing into warm empty blocks (live == 0) vs slack inside
        // partially occupied blocks (live > 0). Invariant: block_bytes == used_bytes + partial_slack_bytes +
        // empty_block_bytes, and blocks == partial_blocks + empty_blocks + dedicated_blocks.
        uint64_t empty_blocks = 0, empty_block_bytes = 0, partial_slack_bytes = 0;
        uint64_t partial_blocks = 0;
        uint64_t dedicated_blocks = 0, dedicated_bytes = 0;
        uint64_t peak_slack_bytes = 0;
        uint64_t vk_allocs = 0, vk_frees = 0;
    };

    struct Stats : ClassStats {
        std::array<ClassStats, 5> by_size{};
        std::array<ClassStats, kMemClasses> by_class{};
        uint64_t cross_class_reuses = 0;
        uint64_t cross_class_reuse_bytes = 0;
        uint64_t pregrow_hits = 0;
        uint64_t pregrow_bg_allocs = 0;
        uint64_t pregrow_skipped_pressure = 0;
        uint64_t pregrow_discarded = 0;
        uint64_t reserve_hits = 0;
        uint64_t reserve_evictions = 0;
        uint64_t sync_vk_allocs = 0;
        uint64_t pregrow_waits = 0;
        uint64_t dedicated_offthread_allocs = 0;
    };

    explicit ImageHeap(CardMemory& card) : card_(card) {}
    ~ImageHeap();
    ImageHeap(const ImageHeap&) = delete;
    ImageHeap& operator=(const ImageHeap&) = delete;

    // Background reserve refill and right-sized streamed slabs are unconditionally enabled.
    bool pregrow_enabled() const noexcept { return pregrow_enabled_.load(std::memory_order_acquire); }
    bool large_streamed_slabs() const noexcept { return true; }

    // Enqueues asynchronous off-frame pre-fill of the shared Streamed reserve pool (4/8/16 MiB buckets on >=8 GiB
    // heaps, compact buckets on smaller heaps) for `memory_type`, respecting CardMemory budget/pressure.
    void prewarm_reserve(uint32_t memory_type) HOST_EXCLUDES(mu_, pregrow_mu_);
    // Off-frame maintenance: trims idle empty slabs from `reserve_` (past `idle_ns`) and enforces critical pressure
    // reserve bounds via card_.free_async(). Fast lock-free no-op when `reserve_` is empty.
    void evict_idle_reserve(uint64_t now_ns, uint64_t idle_ns = kDefaultReserveIdleNs) HOST_EXCLUDES(mu_, pregrow_mu_);
    // Steady-state pressure trim (not over-budget and not paging): evicts all non-streamed and oversize reserve slabs
    // and trims streamed reserve down to `<= keep_streamed_bytes` (at most 1 spare per bucket) via card_.free_async(),
    // keeping a minimal compact warm spare so recording threads stay off synchronous vkAllocateMemory.
    void trim_pressure_reserve(uint64_t keep_streamed_bytes = 8ull << 20) HOST_EXCLUDES(mu_, pregrow_mu_);
    bool has_empty_blocks() const noexcept { return reserve_count_.load(std::memory_order_acquire) != 0; }

    // False when the size is past kMaxBytes (or kStreamedMaxBytes for MemClass::Streamed/Texture) or the card refuses
    // a block.
    bool allocate(MemClass cls, uint32_t memory_type, uint64_t size, uint64_t alignment, Allocation& out)
        HOST_EXCLUDES(mu_, pregrow_mu_);
    // Allocates dedicated device memory on `img-heap-pool` when the worker is enabled (falling back to direct
    // card_.allocate() only when disabled via set_pregrow_enabled_for_test(false)). Chains
    // VkMemoryDedicatedAllocateInfo when `dedicated_image != VK_NULL_HANDLE`. Caller owns `*out` and frees via
    // card_.free_async().
    VkResult allocate_dedicated(MemClass cls, uint32_t memory_type, uint64_t size, VkImage dedicated_image,
                                VkDeviceMemory* out) HOST_EXCLUDES(mu_, pregrow_mu_);
    void free(const Allocation& a) HOST_EXCLUDES(mu_, pregrow_mu_);
    // Returns every empty block to the card (budget pressure or teardown: call before device destruction).
    void release_empty() HOST_EXCLUDES(mu_, pregrow_mu_);
    // Stops any background refill worker and returns all empty blocks to the card (call before device teardown).
    void shutdown() HOST_EXCLUDES(mu_, pregrow_mu_);
    Stats stats() const HOST_EXCLUDES(mu_);
    // How many times a block has become empty (what release_empty can return): the pressure response waits for it.
    uint64_t emptied() const { return emptied_.load(std::memory_order_acquire); }
    // Tests only: override kSoftMaxImageHeapBlocks (0 restores default).
    void set_soft_max_blocks_for_test(uint64_t cap) noexcept {
        soft_max_blocks_for_test_.store(cap, std::memory_order_release);
    }
    // Tests only: inject a deterministic monotonic clock (0 restores os::mono_ns()).
    void set_clock_for_test(uint64_t ns) noexcept { clock_for_test_.store(ns, std::memory_order_release); }
    // Tests only: disable/re-enable the background refill worker (production always runs enabled).
    void set_pregrow_enabled_for_test(bool enabled) HOST_EXCLUDES(mu_, pregrow_mu_);
    // Tests only: wait until any queued/in-flight background refill work completes.
    void wait_pregrow_idle_for_test() HOST_EXCLUDES(pregrow_mu_);
    // Tests only: whether the lazy background refill worker thread is currently running.
    bool pregrow_worker_running_for_test() const HOST_EXCLUDES(pregrow_mu_);
    // Tests only: whether `pregrow_queue_` currently holds a refill matching `(cls, cap)`.
    bool has_queued_refill_for_test(MemClass cls, uint64_t cap) const HOST_EXCLUDES(pregrow_mu_);
    // Tests only: number of threads currently parked inside wait_matching_refill() (acquires pregrow_mu_ so a positive
    // observation guarantees the waiter has released pregrow_mu_ inside wait_until).
    uint32_t pregrow_waiters_for_test() const;
    // Tests only: optional callback invoked once right after allocate() unlocks mu_ and before wait_matching_refill().
    void set_before_wait_hook_for_test(std::function<void()> fn) HOST_EXCLUDES(pregrow_mu_);

  private:
    struct Block;
    struct BlockMeta {
        uint64_t largest_free = 0;
        uint64_t used = 0;
        uint64_t capacity = 0;
        uint32_t live = 0;
    };
    struct Set {
        MemClass cls;
        uint32_t memory_type;
        uint8_t size_class;
        uint8_t sub_pool = 0;
        // Occupied blocks only (live > 0); empty slabs live in the shared `reserve_` pool.
        std::vector<std::unique_ptr<Block>> blocks;
        // Cache-dense metadata parallel to `blocks`: lets find_fit_locked filter by hole size and occupancy ratio
        // purely in L1 cache without chasing unique_ptr<Block> pointers for rejected slabs.
        std::vector<BlockMeta> block_meta;
        uint64_t block_bytes = 0;
        uint64_t used_bytes = 0;
    };
    struct Block {
        Set* set = nullptr;
        size_t set_index = SIZE_MAX;
        uint64_t block_id = 0;
        MemClass cls = MemClass::Texture;
        uint32_t memory_type = 0;
        uint8_t size_class = 0;
        bool dedicated = false;
        bool pregrown = false;
        bool priority_demoted = false;
        uint64_t last_empty_ns = 0;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t capacity = 0, used = 0, largest_free = 0;
        uint32_t live = 0;
        std::map<uint64_t, uint64_t> free; // offset -> size, coalesced
        // The same holes by (size, offset): best fit and the largest hole without walking every hole. Walking `free`
        // per allocation was most of the render thread's time in a stutter (CreateSrvAtAddressX, gfx.hitch).
        std::set<std::pair<uint64_t, uint64_t>> by_size;
    };
    enum class RefillKind : uint8_t { Speculative, Demand };
    struct DemandSlot {
        bool done = false;
        bool abandoned = false;
        bool dedicated = false;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t cap = 0;
        VkResult res = VK_ERROR_UNKNOWN;
    };
    struct RefillReq {
        RefillKind kind = RefillKind::Speculative;
        MemClass cls = MemClass::Streamed;
        uint32_t memory_type = 0;
        uint8_t size_class = 0;
        uint8_t sub_pool = 0;
        uint64_t cap = 0;
        uint64_t min_size = 0;
        bool explicit_prewarm = false;
        uint64_t enqueue_gen = 0;
        bool dedicated_only = false;
        VkImage dedicated_image = VK_NULL_HANDLE;
        std::shared_ptr<DemandSlot> demand_slot;
        bool same_speculative_bucket(const RefillReq& o) const noexcept {
            return kind == RefillKind::Speculative && o.kind == RefillKind::Speculative && cls == o.cls &&
                   memory_type == o.memory_type && cap == o.cap;
        }
    };
    struct PrioRestoreReq {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        float priority = 0.0f;
    };
    uint64_t now_ns() const noexcept;
    Set& set_for(MemClass cls, uint32_t memory_type, uint8_t size_class, uint8_t sub_pool = 0) HOST_REQUIRES(mu_);
    Set* find_set_locked(MemClass cls, uint32_t memory_type, uint8_t size_class, uint8_t sub_pool = 0) const noexcept
        HOST_REQUIRES(mu_);
    Block* find_fit_locked(Set& set, uint64_t size, uint64_t align, uint64_t& range_off) HOST_REQUIRES(mu_);
    Block* find_cross_class_fit_locked(MemClass cls, uint32_t memory_type, uint8_t size_class, uint8_t sub_pool,
                                       uint64_t size, uint64_t align, bool at_block_cap, bool allow_sibling_subpool,
                                       uint64_t& range_off) HOST_REQUIRES(mu_);
    std::unique_ptr<Block> take_reserve_locked(MemClass cls, uint32_t memory_type, uint8_t size_class, uint8_t sub_pool,
                                               uint64_t desired_cap, uint64_t size, bool under_pressure,
                                               bool allow_any_fit, bool allow_oversize = false) HOST_REQUIRES(mu_);
    uint32_t count_reserve_locked(MemClass cls, uint32_t memory_type, uint64_t cap) const noexcept HOST_REQUIRES(mu_);
    uint64_t streamed_reserve_bytes_locked(uint32_t memory_type) const noexcept HOST_REQUIRES(mu_);
    bool has_live_streamed_for_cap_locked(uint32_t memory_type, uint64_t cap) const noexcept HOST_REQUIRES(mu_);
    bool has_high_slack_larger_streamed_locked(MemClass cls, uint32_t memory_type, uint8_t size_class,
                                               bool at_block_cap) const noexcept HOST_REQUIRES(mu_);
    bool at_block_cap_locked(uint64_t soft_max_blocks) const noexcept HOST_REQUIRES(mu_) {
        return stats_.blocks * 10 >= soft_max_blocks * 9;
    }
    void refresh_largest_free(Block* b) HOST_REQUIRES(mu_);
    void sync_block_meta(Block* b) noexcept HOST_REQUIRES(mu_);
    uint64_t effective_streamed_slab_bytes(uint8_t size_class, uint8_t sub_pool, uint64_t req_size,
                                           bool critical) const noexcept;
    void insert_free(Block* b, uint64_t offset, uint64_t size) HOST_REQUIRES(mu_);
    void erase_free(Block* b, std::map<uint64_t, uint64_t>::iterator it) HOST_REQUIRES(mu_);
    std::unique_ptr<Block> detach_from_set_locked(Block* b) HOST_REQUIRES(mu_);
    VkDeviceMemory erase_reserve_index_locked(size_t idx) HOST_REQUIRES(mu_);
    void trim_streamed_reserve_locked(uint32_t memory_type, bool critical, std::vector<VkDeviceMemory>& to_free)
        HOST_REQUIRES(mu_);
    void sync_card_occupancy_locked() const noexcept HOST_REQUIRES(mu_);
    void ensure_worker_started_locked() HOST_REQUIRES(pregrow_mu_);
    void enqueue_demand_locked(RefillReq req) HOST_REQUIRES(pregrow_mu_);
    void notify_demand_recheck() HOST_EXCLUDES(mu_, pregrow_mu_);
    void enqueue_priority_restore(VkDeviceMemory mem, float priority) HOST_EXCLUDES(mu_, pregrow_mu_);
    void cancel_pending_priority_restore(VkDeviceMemory mem) HOST_EXCLUDES(mu_, pregrow_mu_);
    void request_refill_async(RefillReq req) HOST_EXCLUDES(mu_, pregrow_mu_);
    void stop_pregrow_worker(bool disable) HOST_EXCLUDES(mu_, pregrow_mu_);
    void pregrow_worker_loop() HOST_EXCLUDES(mu_, pregrow_mu_);
    void execute_demand_alloc(RefillReq req) HOST_EXCLUDES(mu_, pregrow_mu_);
    void refill_reserve_slab(RefillReq req) HOST_EXCLUDES(mu_, pregrow_mu_);

    CardMemory& card_;
    mutable host::os::CheckedMutex mu_;
    std::vector<std::unique_ptr<Set>> sets_ HOST_GUARDED_BY(mu_);
    std::vector<std::unique_ptr<Block>> reserve_ HOST_GUARDED_BY(mu_);
    std::unordered_map<Block*, std::unique_ptr<Block>> dedicated_blocks_ HOST_GUARDED_BY(mu_);
    uint64_t next_block_id_ HOST_GUARDED_BY(mu_) = 1;
    std::atomic<uint64_t> release_empty_gen_{0};
    Stats stats_ HOST_GUARDED_BY(mu_);
    std::atomic<uint64_t> emptied_{0};
    std::atomic<uint64_t> reserve_count_{0};
    std::atomic<uint64_t> soft_max_blocks_for_test_{0};
    std::atomic<uint64_t> clock_for_test_{0};

    // Unconditional lazy background reserve-refill worker (never nested with mu_; CardMemory calls run outside both).
    std::atomic<bool> pregrow_enabled_{true};
    std::atomic<bool> pregrow_stop_{false};
    mutable host::os::CheckedMutex pregrow_mu_;
    std::condition_variable pregrow_cv_;
    std::condition_variable pregrow_idle_cv_;
    std::vector<RefillReq> pregrow_queue_ HOST_GUARDED_BY(pregrow_mu_);
    std::optional<RefillReq> pregrow_inflight_req_ HOST_GUARDED_BY(pregrow_mu_);
    std::vector<PrioRestoreReq> prio_restore_queue_ HOST_GUARDED_BY(pregrow_mu_);
    bool prio_restore_inflight_ HOST_GUARDED_BY(pregrow_mu_) = false;
    std::atomic<size_t> pending_prio_restores_{0};
    std::atomic<uint64_t> dedicated_offthread_allocs_{0};
    bool pregrow_in_driver_alloc_ HOST_GUARDED_BY(pregrow_mu_) = false;
    uint64_t pregrow_done_seq_ HOST_GUARDED_BY(pregrow_mu_) = 0;
    uint64_t pregrow_recheck_seq_ HOST_GUARDED_BY(pregrow_mu_) = 0;
    std::atomic<uint64_t> pregrow_pub_seq_{0};
    std::atomic<uint32_t> pregrow_waiters_{0};
    MemClass pregrow_last_pub_cls_ HOST_GUARDED_BY(pregrow_mu_) = MemClass::Streamed;
    uint32_t pregrow_last_pub_mt_ HOST_GUARDED_BY(pregrow_mu_) = UINT32_MAX;
    uint64_t pregrow_last_pub_cap_ HOST_GUARDED_BY(pregrow_mu_) = 0;
    uint64_t pregrow_last_pub_seq_ HOST_GUARDED_BY(pregrow_mu_) = 0;
    std::function<void()> before_wait_hook_for_test_ HOST_GUARDED_BY(pregrow_mu_);
    std::thread pregrow_thread_ HOST_GUARDED_BY(pregrow_mu_);
    uint32_t pregrow_pid_ HOST_GUARDED_BY(pregrow_mu_) = 0;
};

} // namespace host::gfx::memory
