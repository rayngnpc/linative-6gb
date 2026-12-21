#pragma once

// HostHeap: Vulkan HOST_VISIBLE | HOST_CACHED | HOST_COHERENT suballocator for Pool 0,
// READBACK committed buffers, and host-visible GPU buffers (buffers/design.md §2, §6, §8 P2).
//
// Discrete GPUs hand the game addresses below 2^40 from one 4 GiB arena reserved at initialize(), so nothing else in
// the process can take them: each 16 MiB block is device memory mapped into it with VK_EXT_map_memory_placed (Placed),
// or, where no driver places maps (Windows WDDM), pages committed in it and imported with VK_EXT_external_memory_host
// (Imported). CPU test devices (llvmpipe) and unified memory map blocks wherever vkMapMemory puts them (Mapped). Every
// live block is registered in the lock-free AddressDirectory so resolve() answers in O(1). A refused allocation emits
// gfx.alloc_refused naming its reason.

#include "gfx/memory/address_directory.h"
#include "gfx/memory/card_memory.h"
#include "os/thread_safety.h"

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace host::gfx::memory {

class HostHeap {
  public:
    static constexpr uint64_t kBlockShift = 24; // 16 MiB blocks
    static constexpr uint64_t kBlockBytes = 1ull << kBlockShift;
    static constexpr uint32_t kMaxArenaBlocks = 256; // 4 GiB reserved below 2^40
    static constexpr uint64_t kArenaBytes = static_cast<uint64_t>(kMaxArenaBlocks) * kBlockBytes;

    struct Config {
        VkDevice device = VK_NULL_HANDLE;
        CardMemory* card = nullptr;
        AddressDirectory* directory = nullptr;
        uint32_t mem_type = UINT32_MAX;
        VkBufferUsageFlags usage = 0;
        bool has_placed = false;
        bool require_below_40bit = true;
        bool stop_on_refusal = false; // diagnostics: a refused allocation stops the run with a full report
        PFN_vkMapMemory2 map_memory2 = nullptr;
        PFN_vkUnmapMemory2 unmap_memory2 = nullptr;
        // Optional hooks for RangeRegistry updates (called outside HostHeap::mu_ or under caller's ordering).
        std::function<void(uint64_t guest_va, uint64_t bytes, uint64_t device_address)> on_block_added;
        std::function<void(uint64_t guest_va, uint64_t bytes, uint64_t device_address)> on_block_removed;
        // Deferred GPU-safe destruction hook (called when retiring an emptied block while GPU work may be in flight).
        std::function<void(std::function<void()>)> defer_destroy;
    };

    HostHeap() = default;
    ~HostHeap();
    HostHeap(const HostHeap&) = delete;
    HostHeap& operator=(const HostHeap&) = delete;

    void initialize(const Config& cfg) HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);
    void shutdown() HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);

    void* alloc(uint64_t size, uint64_t align = 16, uint64_t device_align = 0)
        HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);
    // Returns true iff `ptr` belonged to HostHeap and was freed; false for non-HostHeap pointers (O(1) lock-free).
    bool free(void* ptr) HOST_EXCLUDES(mu_, device_index_mu_);
    // Lock-free O(1) ownership check (safe from hot paths and M8 checking assertions).
    bool contains(const void* ptr) const noexcept;
    // Visits live blocks (guest_va, bytes, device_address) under device_index_mu_; stop early when fn returns true.
    bool find_block_by_device(uint64_t dev_va, uint64_t& out_dev_lo, uint64_t& out_size, uint64_t& out_guest_lo) const
        HOST_EXCLUDES(device_index_mu_);

    uint64_t live_bytes() const noexcept { return live_bytes_.load(std::memory_order_relaxed); }
    uint64_t block_bytes() const noexcept { return block_bytes_.load(std::memory_order_relaxed); }
    uint64_t alloc_count() const noexcept { return alloc_count_.load(std::memory_order_relaxed); }
    uint64_t block_count() const noexcept { return block_count_.load(std::memory_order_relaxed); }
    uint64_t pregrow_bg_allocs() const noexcept { return pregrow_bg_allocs_.load(std::memory_order_relaxed); }
    uint64_t arena_base() const noexcept { return arena_base_.load(std::memory_order_relaxed); }
    // The largest free span in any block (the biggest request served without a new block); takes mu_.
    uint64_t largest_free() const HOST_EXCLUDES(mu_);
    // Tests: wait until any queued/in-flight background pre-grow work completes.
    void wait_pregrow_idle_for_test() HOST_EXCLUDES(pregrow_mu_);

    // How blocks are backed, chosen at initialize() (see the header comment).
    enum class Backing : uint8_t { Placed, Imported, Mapped };
    Backing backing() const noexcept { return backing_; }

  private:
    struct Block {
        uint64_t id = 0;
        uint64_t va = 0;
        uint64_t size = 0;
        uint32_t slot_begin = 0; // arena blocks (Placed, Imported): the 16 MiB slots they hold
        uint32_t slot_count = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t device_address = 0;
        uint64_t live_count = 0;
        uint64_t pending_free_count = 0;
        uint64_t live_bytes = 0;
        bool notifying_add = false;
        std::map<uint64_t, uint64_t> free_spans; // offset -> size (coalesced)
    };
    struct RetiredSpan {
        uint64_t block_id = 0;
        uint64_t offset = 0;
        uint64_t size = 0;
    };
    struct RetiredQueue {
        host::os::CheckedMutex mu; // leaf mutex: ranks below both HostHeap::mu_ and GpuMemory::Impl::state_mu
        std::atomic<bool> alive{true};
        std::vector<RetiredSpan> spans HOST_GUARDED_BY(mu);
        // Imported blocks' slots, decommitted once their memory was freed: free for a new block from then on.
        std::vector<std::pair<uint32_t, uint32_t>> slots HOST_GUARDED_BY(mu);
    };
    struct AllocMeta {
        Block* block = nullptr;
        uint64_t offset = 0;
        uint64_t size = 0;
    };

    struct CreatedBlockInfo {
        uint64_t va = 0;
        uint64_t size = 0;
        uint64_t device_address = 0;
    };

    Block* create_block_unlocked(uint64_t block_size, uint64_t arena_va, uint32_t slot_begin, uint32_t need_slots,
                                 bool is_window, std::string& out_why) HOST_EXCLUDES(mu_);
    void destroy_unused_block_unlocked(Block* blk, bool is_window) HOST_EXCLUDES(mu_);
    void install_block_locked(Block* blk, CreatedBlockInfo& out_notify) HOST_REQUIRES(mu_)
        HOST_EXCLUDES(device_index_mu_);
    Block* allocate_block_unlocked(uint64_t min_bytes, std::string& out_why, CreatedBlockInfo& out_notify)
        HOST_REQUIRES(mu_) HOST_EXCLUDES(device_index_mu_);
    void maybe_request_pregrow_locked() HOST_REQUIRES(mu_) HOST_EXCLUDES(pregrow_mu_);
    void request_pregrow_async() HOST_EXCLUDES(pregrow_mu_);
    void stop_pregrow_worker() HOST_EXCLUDES(mu_, pregrow_mu_);
    void pregrow_worker_loop() HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);
    void* refuse_locked(const char* why, uint64_t size, uint64_t align) HOST_REQUIRES(mu_);
    uint64_t largest_free_locked() const HOST_REQUIRES(mu_);
    bool in_arena() const noexcept { return backing_ != Backing::Mapped; }
    void release_block_locked(Block* blk, bool immediate) HOST_REQUIRES(mu_) HOST_EXCLUDES(device_index_mu_);
    bool try_alloc_from_block_locked(Block* blk, uint64_t size, uint64_t align, uint64_t device_align, void*& out_ptr)
        HOST_REQUIRES(mu_);
    void return_span_locked(Block* blk, uint64_t off, uint64_t len) HOST_REQUIRES(mu_);
    void drain_retired_locked() HOST_REQUIRES(mu_) HOST_EXCLUDES(device_index_mu_);

    Config cfg_{};
    Backing backing_ = Backing::Mapped;
    mutable host::os::CheckedMutex mu_;
    std::condition_variable alloc_cv_;
    int arena_claim_err_ HOST_GUARDED_BY(mu_) = 0;
    int arena_reserve_err_ HOST_GUARDED_BY(mu_) = 0;
    bool initialized_ HOST_GUARDED_BY(mu_) = false;
    bool arena_is_window_ HOST_GUARDED_BY(mu_) =
        false; // true: claimed via os::claim_window (commit/release/release_window)
    uint64_t next_block_id_ HOST_GUARDED_BY(mu_) = 1;
    std::shared_ptr<RetiredQueue> retired_ HOST_GUARDED_BY(mu_);
    uint32_t active_offlock_allocs_ HOST_GUARDED_BY(mu_) = 0;

    // Lazy background pre-grow worker ("host-heap-grow"); strict lock rank: mu_ -> pregrow_mu_.
    mutable host::os::CheckedMutex pregrow_mu_;
    std::condition_variable pregrow_cv_;
    std::condition_variable pregrow_idle_cv_;
    std::atomic<bool> pregrow_stop_{false};
    bool pregrow_queued_ HOST_GUARDED_BY(pregrow_mu_) = false;
    bool pregrow_inflight_ HOST_GUARDED_BY(pregrow_mu_) = false;
    std::thread pregrow_thread_ HOST_GUARDED_BY(pregrow_mu_);
    uint32_t pregrow_pid_ HOST_GUARDED_BY(pregrow_mu_) = 0;

    std::atomic<uint64_t> arena_base_{0};
    std::atomic<uint64_t> arena_end_{0};
    std::atomic<uint64_t> unplaced_lo_{UINT64_MAX};
    std::atomic<uint64_t> unplaced_hi_{0};
    std::atomic<uint32_t> unplaced_count_{0};
    bool slot_used_[kMaxArenaBlocks] HOST_GUARDED_BY(mu_){};

    std::vector<Block*> blocks_ HOST_GUARDED_BY(mu_);
    std::unordered_map<uint64_t, AllocMeta> allocs_ HOST_GUARDED_BY(mu_);

    // Lock-free device-VA bounds + shared_mutex block list for concurrent find_block_by_device() without HostHeap::mu_.
    // Strict lock rank: mu_ -> device_index_mu_.
    struct DeviceBlock {
        uint64_t device_address = 0;
        uint64_t size = 0;
        uint64_t guest_va = 0;
    };
    std::atomic<uint64_t> min_dev_va_{UINT64_MAX};
    std::atomic<uint64_t> max_dev_va_{0};
    mutable host::os::CheckedSharedMutex device_index_mu_;
    std::vector<DeviceBlock> device_blocks_ HOST_GUARDED_BY(device_index_mu_);

    std::atomic<uint64_t> live_bytes_{0};
    std::atomic<uint64_t> block_bytes_{0};
    std::atomic<uint64_t> alloc_count_{0};
    std::atomic<uint64_t> block_count_{0};
    std::atomic<uint64_t> pregrow_bg_allocs_{0};
};

} // namespace host::gfx::memory
