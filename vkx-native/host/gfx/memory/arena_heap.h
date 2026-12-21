#pragma once

// ArenaHeap: per-chunk / per-subpage-page Vulkan buffer suballocator for the streaming arena
// (buffers/design.md §7 (β), §8 P4).
//
// Replaces the 24 GiB sparse mirror buffer and all vkQueueBindSparse calls with real, non-sparse
// mapped device-local (ReBAR) blocks (falling back to HOST_VISIBLE|HOST_COHERENT on devices without
// ReBAR such as llvmpipe). Every physical ArenaChunk (>= 0xf002 B), SubpagePage (< 0xf002 B), and
// direct-mapped non-texture op-2 ArenaAliasRun is suballocated from size-classed best-fit blocks
// (reusing ImageHeap's free_by_off + free_by_size + highest-occupancy preference), published
// directly into AddressDirectory, populated by memcpy at the game's commit points (stream.placed_chunks,
// stream.map_data_post_fixup, stream.sw_decode_*, graphics.explicit_writeback, Bink event_wrote),
// and retired behind GPU completion fences so live GPU work never reads overwritten bytes.
//
// BVH-store chunks committed by fwBvhStore_PlaceRoot+0x39 (EventTrackPolicy::HostOnly) skip the
// memcpy and immediately release their twin span back to the heap (marking the directory entry
// StorageClass::CpuOnly so any unexpected GPU read stops loudly).

#include "gfx/memory/address_directory.h"
#include "gfx/memory/card_memory.h"
#include "os/thread_safety.h"

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace host::gfx::memory {

class ArenaHeap {
  public:
    static constexpr uint64_t kPageBytes = 64ull << 10;       // 64 KiB arena page granularity
    static constexpr uint64_t kSubBytes = 4ull << 10;         // 4 KiB subpage granularity
    static constexpr uint64_t kSubpageThreshold = 0xf002ull;  // < 0xf002 B -> 64 KiB SubpagePage
    static constexpr uint64_t kClass0MaxBytes = 256ull << 10; // <= 256 KiB (SubpagePage & small chunks)
    static constexpr uint64_t kClass1MaxBytes = 4ull << 20;   // > 256 KiB .. 4 MiB
    static constexpr uint64_t kClass2MaxBytes = 32ull << 20;  // > 4 MiB .. 32 MiB
    static constexpr size_t kSizeClasses = 3;

    struct Config {
        VkDevice device = VK_NULL_HANDLE;
        CardMemory* card = nullptr;
        AddressDirectory* directory = nullptr;
        uint32_t mem_type = UINT32_MAX;
        bool host_coherent = true;
        uint32_t fallback_mem_type = UINT32_MAX; // HOST_VISIBLE sysmem fallback if device-local ReBAR OOMs
        bool fallback_host_coherent = true;
        bool host_only = false;
        bool unified_memory = false;
        VkBufferUsageFlags usage = 0;
        std::function<void(uint64_t guest_va, uint64_t bytes, uint64_t device_address)> on_span_mapped;
        std::function<void(uint64_t guest_va, uint64_t bytes, uint64_t device_address)> on_span_unmapped;
        // Deferred GPU-safe callback invoked after all in-flight GPU readers/submissions retire.
        std::function<void(std::function<void()>)> defer_destroy;
        // When true, overwrites of already-committed or retired subpages stage their payload into
        // `pending_gpu_writes_` for GPU-ordered `vkCmdCopyBuffer` on q0's fixup CB instead of writing
        // directly from the CPU over live VRAM.
        bool stage_overwrites = false;
        bool stop_on_refusal = false; // a refused span stops the host with a full report (diagnostic option)
        // Read new card-memory blocks in before their first copy (rebar_prefault.h): pre-grown blocks on the grow
        // worker before they are installed; a block a placement grows synchronously, the span about to be copied
        // on the placing thread and the rest on the grow worker. Only for a DEVICE_LOCAL|HOST_VISIBLE mem_type.
        bool prefault = false;
    };

    struct Stats {
        uint64_t blocks = 0;
        uint64_t block_bytes = 0;
        uint64_t live_chunks = 0;
        uint64_t live_bytes = 0;
        uint64_t peak_live_bytes = 0;
        uint64_t pending_free_chunks = 0;
        uint64_t pending_free_bytes = 0;
        uint64_t commit_calls = 0;
        uint64_t commit_bytes = 0;
        uint64_t commit_gpu_staged_writes = 0;
        uint64_t commit_gpu_staged_bytes = 0;
        uint64_t device_free_bytes = 0; // reusable free-list space inside !is_sysmem blocks (excludes pending_free)
        uint64_t sysmem_block_bytes = 0; // the part of block_bytes in system-memory fallback blocks (not on the card)
        uint64_t bvh_store_skipped_chunks = 0;
        uint64_t bvh_store_skipped_bytes = 0;
        uint64_t vk_allocs = 0;
        uint64_t vk_frees = 0;
        uint64_t pregrow_bg_allocs = 0;
    };

    // The arena's blocks on the card: block_bytes less its system-memory fallback blocks, which the driver's
    // device-local usage never counts.
    static constexpr uint64_t card_block_bytes(const Stats& s) noexcept {
        return s.block_bytes > s.sysmem_block_bytes ? s.block_bytes - s.sysmem_block_bytes : 0;
    }

    struct Block {
        uint64_t id = 0;
        VkDevice device = VK_NULL_HANDLE;
        CardMemory* card = nullptr;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t base_device_address = 0;
        uint8_t* mapped = nullptr;
        uint64_t capacity = 0;
        uint64_t used = 0;
        uint64_t largest_free = 0;
        uint32_t live_count = 0;
        uint32_t pending_free_count = 0;
        struct WriterPin {
            uint64_t token = 0;
            uint64_t begin = 0;
            uint64_t end = 0;
        };
        mutable host::os::CheckedMutex pin_mu; // leaf mutex: ranks strictly below ArenaHeap::mu_
        uint64_t next_pin_token HOST_GUARDED_BY(pin_mu) = 1;
        std::vector<WriterPin> active_pins HOST_GUARDED_BY(pin_mu);
        std::atomic<uint32_t> active_writers{0}; // fast-path count == active_pins.size()
        uint8_t size_class = 0;
        bool dedicated = false;
        bool host_coherent = true;
        bool is_sysmem = false;
        bool sync_free = false;
        std::map<uint64_t, uint64_t> free_by_off;        // offset -> size (coalesced)
        std::set<std::pair<uint64_t, uint64_t>> by_size; // (size, offset) best-fit index

        uint64_t pin_range(uint64_t offset, uint64_t bytes) HOST_EXCLUDES(pin_mu) {
            host::os::CheckedLockGuard plk(pin_mu);
            const uint64_t tok = next_pin_token++;
            active_pins.push_back({tok, offset, offset + bytes});
            active_writers.fetch_add(1, std::memory_order_acq_rel);
            return tok;
        }
        void unpin_range(uint64_t token) noexcept HOST_EXCLUDES(pin_mu) {
            if (!token)
                return;
            host::os::CheckedLockGuard plk(pin_mu);
            for (size_t i = 0; i < active_pins.size(); ++i) {
                if (active_pins[i].token == token) {
                    active_pins[i] = active_pins.back();
                    active_pins.pop_back();
                    active_writers.fetch_sub(1, std::memory_order_release);
                    return;
                }
            }
        }
        bool has_overlapping_pin(uint64_t offset, uint64_t bytes) const noexcept HOST_EXCLUDES(pin_mu) {
            if (active_writers.load(std::memory_order_acquire) == 0)
                return false;
            const uint64_t end = offset + bytes;
            host::os::CheckedLockGuard plk(pin_mu);
            for (const WriterPin& p : active_pins) {
                if (p.begin < end && p.end > offset)
                    return true;
            }
            return false;
        }
        bool has_any_pin() const noexcept { return active_writers.load(std::memory_order_acquire) != 0; }

        ~Block();
    };

    // Move-only RAII scope guard pinning a specific [offset, offset + bytes) range inside `block`.
    // Prevents recycling of overlapping retired spans while unlocked memcpy or a queued/in-flight
    // GPU copy touches that backing range, without blocking unrelated retired spans in the same block.
    struct BlockRangePin {
        std::shared_ptr<Block> block;
        uint64_t token = 0;

        BlockRangePin() = default;
        BlockRangePin(std::shared_ptr<Block> blk, uint64_t offset, uint64_t bytes) : block(std::move(blk)) {
            if (block)
                token = block->pin_range(offset, bytes);
        }
        ~BlockRangePin() { release(); }
        BlockRangePin(const BlockRangePin&) = delete;
        BlockRangePin& operator=(const BlockRangePin&) = delete;
        BlockRangePin(BlockRangePin&& o) noexcept : block(std::move(o.block)), token(o.token) { o.token = 0; }
        BlockRangePin& operator=(BlockRangePin&& o) noexcept {
            if (this != &o) {
                release();
                block = std::move(o.block);
                token = o.token;
                o.token = 0;
            }
            return *this;
        }
        void release() noexcept {
            if (block) {
                if (token)
                    block->unpin_range(token);
                block.reset();
                token = 0;
            }
        }
        explicit operator bool() const noexcept { return block != nullptr && token != 0; }
    };

    // Pinned copy target captured under ArenaHeap::mu_ (and optionally under GpuMemory::state_mu) so unlocked
    // copies (e.g. pages_filled) cannot race against concurrent free_range + span reuse.
    struct CopyWork {
        BlockRangePin pin;
        std::shared_ptr<std::atomic<bool>> chunk_alive;
        uint64_t live_token = 0;
        uint8_t* dst = nullptr;
        uint64_t block_offset = 0;
        uint64_t src_off = 0;
        uint64_t len = 0;
        bool stage_for_gpu = false;
    };

    // Move-only GPU-ordered overwrite payload queued by commit_span / execute_commit_pin when overwriting
    // already-committed or retired subpages. Holds a `BlockRangePin` covering `[offset, offset + len)` until
    // destroyed (after the q0 fixup vkCmdCopyBuffer completes on the GPU), preventing span recycling while
    // the copy is queued or in flight.
    struct PendingGpuWrite {
        static constexpr size_t kInlineCap = 64;

        BlockRangePin pin;
        uint64_t live_token = 0; // owning Chunk lifetime identity (prevents cross-alias coalescing)
        uint64_t commit_seq = 0; // monotonic sequence stamped at enqueue (enforces Execute epoch cutoff)
        uint64_t offset = 0;
        uint64_t len = 0;
        std::array<uint8_t, kInlineCap> inline_data{};
        std::vector<uint8_t> heap_data;

        PendingGpuWrite() = default;
        ~PendingGpuWrite() { release(); }
        PendingGpuWrite(const PendingGpuWrite&) = delete;
        PendingGpuWrite& operator=(const PendingGpuWrite&) = delete;
        PendingGpuWrite(PendingGpuWrite&& o) noexcept
            : pin(std::move(o.pin)), live_token(o.live_token), commit_seq(o.commit_seq), offset(o.offset), len(o.len),
              inline_data(o.inline_data), heap_data(std::move(o.heap_data)) {
            o.live_token = 0;
            o.commit_seq = 0;
            o.offset = 0;
            o.len = 0;
        }
        PendingGpuWrite& operator=(PendingGpuWrite&& o) noexcept {
            if (this != &o) {
                release();
                pin = std::move(o.pin);
                live_token = o.live_token;
                commit_seq = o.commit_seq;
                offset = o.offset;
                len = o.len;
                inline_data = o.inline_data;
                heap_data = std::move(o.heap_data);
                o.live_token = 0;
                o.commit_seq = 0;
                o.offset = 0;
                o.len = 0;
            }
            return *this;
        }

        void release() noexcept {
            pin.release();
            heap_data.clear();
            live_token = 0;
            commit_seq = 0;
            offset = 0;
            len = 0;
        }

        Block* block() const noexcept { return pin.block.get(); }
        const uint8_t* data() const noexcept { return len <= kInlineCap ? inline_data.data() : heap_data.data(); }
        void drop_payload_keep_pin() noexcept {
            heap_data.clear();
            heap_data.shrink_to_fit();
        }
    };

    struct CommitPin {
        ArenaHeap* heap = nullptr;
        std::vector<CopyWork> work;

        CommitPin() = default;
        ~CommitPin();
        CommitPin(const CommitPin&) = delete;
        CommitPin& operator=(const CommitPin&) = delete;
        CommitPin(CommitPin&& o) noexcept : heap(o.heap), work(std::move(o.work)) { o.heap = nullptr; }
        CommitPin& operator=(CommitPin&& o) noexcept {
            if (this != &o) {
                release();
                heap = o.heap;
                work = std::move(o.work);
                o.heap = nullptr;
            }
            return *this;
        }
        void release() noexcept;
        bool empty() const noexcept { return work.empty(); }
    };

    ArenaHeap() = default;
    ~ArenaHeap();
    ArenaHeap(const ArenaHeap&) = delete;
    ArenaHeap& operator=(const ArenaHeap&) = delete;

    void initialize(const Config& cfg) HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);
    void shutdown() HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);

    void add_alias_range(uint64_t gpu_base, uint64_t size, uint64_t cpu_base, RegionState* rs) HOST_EXCLUDES(mu_);
    void remove_alias_range(uint64_t gpu_base) HOST_EXCLUDES(mu_, device_index_mu_);

    // Places a physical streaming-arena chunk (memArena_PlaceResource):
    // bytes < 0xf002 -> 64 KiB SubpagePage; bytes >= 0xf002 -> page-rounded ArenaChunk.
    // Accepts either CPU-view VA or GPU-alias VA.
    bool place_chunk(uint64_t va, uint64_t bytes) HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);

    // Frees all arena chunks/runs overlapping [va, va + bytes) (stream.pool_free_provenance /
    // memory.subpage_virtual_free). Accepts either CPU-view VA or GPU-alias VA.
    void free_range(uint64_t va, uint64_t bytes) HOST_EXCLUDES(mu_, device_index_mu_);

    // Retires a freed sub-interval inside a live chunk (e.g. SubpagePage sibling reuse) without destroying
    // the owning chunk: clears committed subpage coverage and marks those subpages so a new occupant fences
    // behind in-flight GPU readers before overwriting them.
    void retire_subrange(uint64_t va, uint64_t bytes) HOST_EXCLUDES(mu_);

    // Maps non-placed non-texture op-2 / direct-mapped arena pages (gpu_pages_mapped).
    // Skips pages already owned by a placed ArenaChunk / SubpagePage; shares backing when two live VAs
    // alias the same physical frame `f`; seeds initial frame-file bytes BEFORE publishing into AddressDirectory.
    // Returns false (rolling back any partial allocations for this run) if block allocation fails.
    bool map_op2_run(uint64_t gpu_va, const uint32_t* frames, size_t count, const uint8_t* frame_file_view)
        HOST_EXCLUDES(mu_, pregrow_mu_, device_index_mu_);

    // Unmaps non-placed op-2 / direct-mapped arena pages (gpu_pages_mapped with frames == nullptr).
    // Preserves the FIFO unmap-after-reuse invariant: never punches holes in placed ArenaChunk / SubpagePage.
    void unmap_op2_pages(uint64_t gpu_va, size_t count) HOST_EXCLUDES(mu_, device_index_mu_);

    // Commits [va, va + bytes) from `src_bytes` into the mapped device-local buffer(s) backing the
    // arena span. Accepts either CPU-view VA or GPU-alias VA.
    // Pins destination block(s) against recycling during the unlocked memcpy, waits on in-flight GPU readers
    // only when overwriting already-committed or recently-retired subpages, and fences WC writes before return.
    // When `host_only` is true (fwBvhStore_PlaceRoot+0x39 / fwTxdStore_PlaceResource+0x88), skips the memcpy and
    // immediately frees any full ArenaChunk twin (marking its AddressDirectory entry StorageClass::CpuOnly).
    // Returns true if `va` lay within a registered arena alias.
    bool commit_span(uint64_t va, const void* src_bytes, uint64_t bytes, bool host_only = false,
                     uint64_t* out_gpu_va = nullptr, uint64_t* out_copied_bytes = nullptr)
        HOST_EXCLUDES(mu_, device_index_mu_);

    // Releases full placed ArenaChunk VRAM twins completely covered by an exclusive texture [va, va + bytes)
    // (sampled only through a dedicated VkImage, never via buffer BDA). Shared SubpagePages stay untouched.
    // When `max_live_token_exclusive` is non-zero, only chunks with `live_token < max_live_token_exclusive` are
    // retired so a stale texture publication can never retire a newer replacement allocation at the same VA.
    uint64_t release_exclusive_texture_chunks(uint64_t va, uint64_t bytes, uint64_t max_live_token_exclusive = 0)
        HOST_EXCLUDES(mu_, device_index_mu_);

    // Lock-free snapshot of the next chunk live_token (any chunk allocated at or after this call has
    // `live_token >= live_token_snapshot()`).
    uint64_t live_token_snapshot() const noexcept { return next_live_token_.load(std::memory_order_acquire); }

    // Returns the exact number of unique live ArenaHeap VRAM bytes (!cpu_only && block != nullptr && !block->is_sysmem)
    // overlapping the supplied guest [va, bytes) ranges. Non-blocking (try_to_lock) for safe stop-report inspection.
    uint64_t resident_vram_bytes(const std::vector<std::pair<uint64_t, uint64_t>>& ranges) const HOST_EXCLUDES(mu_);

    // Captures pinned destination CopyWork for [gpu_va, gpu_va + bytes) (callable under GpuMemory::state_mu;
    // never invokes callbacks). Call `execute_commit_pin` outside locks to copy and release the pin.
    CommitPin prepare_commit_pin(uint64_t gpu_va, uint64_t bytes) HOST_EXCLUDES(mu_);
    void execute_commit_pin(CommitPin& pin, const void* src_bytes) HOST_EXCLUDES(mu_);

    // Enables/disables GPU-ordered overwrite staging (enabled by VkDeviceContext while submit_worker drains fixups).
    void set_gpu_staged_overwrites(bool enabled) noexcept;
    bool gpu_staged_overwrites() const noexcept { return stage_overwrites_.load(std::memory_order_acquire); }
    // Lock-free fast-path check for pending GPU-ordered ArenaHeap overwrites.
    bool has_pending_gpu_writes() const noexcept {
        return pending_gpu_write_count_.load(std::memory_order_acquire) != 0;
    }
    // Latest monotonic staged write sequence published into `pending_gpu_writes_`.
    uint64_t current_write_seq() const noexcept { return published_write_seq_.load(std::memory_order_acquire); }
    // Seals the current staged write epoch at an ExecuteCommandLists / CPU-sync boundary and returns the cutoff
    // sequence visible to that submission. Writes at or below this cutoff are never coalesced with post-boundary
    // writes and never cancelled on post-boundary free_range/unmap.
    uint64_t mark_submit_epoch() noexcept HOST_EXCLUDES(mu_);
    // Atomically drains queued GPU-ordered overwrites with `commit_seq <= up_to_seq` into `out` in FIFO order.
    void take_pending_gpu_writes(std::vector<PendingGpuWrite>& out, uint64_t up_to_seq = UINT64_MAX) HOST_EXCLUDES(mu_);

    // Drains retired spans whose GPU fences have passed and returns excess empty blocks.
    // When `out_dropped` is non-null, dropped blocks are appended to `*out_dropped` so callers holding an outer lock
    // (e.g. GpuMemory::Impl::state_mu) can destroy/free them strictly outside both locks.
    void drain_retired(std::vector<std::shared_ptr<Block>>* out_dropped = nullptr) HOST_EXCLUDES(mu_);
    // Drains retired spans and returns ALL completely empty blocks (including warm blocks) to CardMemory.
    void release_empty() HOST_EXCLUDES(mu_, pregrow_mu_);

    // Reverse lookup for hang/fault diagnostics: maps a device address back to its owning guest VA span.
    bool find_span_by_device(uint64_t dev_va, uint64_t& out_dev_lo, uint64_t& out_size, uint64_t& out_guest_lo) const
        HOST_EXCLUDES(device_index_mu_);

    // Translates a CPU-view or GPU-alias VA into a GPU-alias VA (0 if outside registered aliases).
    uint64_t translate_to_gpu_va(uint64_t va) const noexcept HOST_EXCLUDES(mu_);

    Stats stats() const noexcept;
    uint64_t pending_free_bytes() const noexcept { return stat_pending_free_bytes_.load(std::memory_order_relaxed); }
    // The largest free span in any shared size-class block; takes mu_.
    uint64_t largest_free() const HOST_EXCLUDES(mu_);

    // Tests: fail the next N block allocations to verify atomic op-2 rollback.
    void set_fail_next_alloc_for_test(uint32_t count) noexcept {
        fail_next_alloc_for_test_.store(count, std::memory_order_relaxed);
    }
    // Tests: wait until any queued/in-flight background pre-grow work completes.
    void wait_pregrow_idle_for_test() HOST_EXCLUDES(pregrow_mu_);

    // Inline lock-free fast-reject against the seqlock-published alias envelope and slot table.
    // Returns false ONLY when [va, va + bytes) is provably disjoint from every registered ArenaHeap alias.
    // Returns true on overlap, active writer (odd seq), or overflow (> kMaxFastAliases), so the caller falls through
    // to the mutex-guarded path.
    bool may_touch_alias_lockfree(uint64_t va, uint64_t bytes) const noexcept {
        if (__builtin_expect(!bytes, 0))
            return false;
        const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : va + bytes;
        for (;;) {
            const uint64_t s0 = alias_seq_.load(std::memory_order_acquire);
            if (__builtin_expect((s0 & 1u) != 0u, 0))
                return true; // writer active: fall through to mu_
            const uint32_t n = fast_alias_count_.load(std::memory_order_relaxed);
            if (n == 0) {
                std::atomic_thread_fence(std::memory_order_acquire);
                if (__builtin_expect(alias_seq_.load(std::memory_order_relaxed) == s0, 1))
                    return false;
                continue;
            }
            if (__builtin_expect(n > kMaxFastAliases, 0))
                return true; // overflow: fall through to mu_
            const uint64_t env_lo = fast_alias_min_va_.load(std::memory_order_relaxed);
            const uint64_t env_hi = fast_alias_max_va_.load(std::memory_order_relaxed);
            bool hit = false;
            if (__builtin_expect(va < env_hi && end > env_lo, 0)) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t gb = fast_aliases_[i].gpu_base.load(std::memory_order_relaxed);
                    const uint64_t ge = fast_aliases_[i].gpu_end.load(std::memory_order_relaxed);
                    if (va < ge && end > gb) {
                        hit = true;
                        break;
                    }
                    const uint64_t cb = fast_aliases_[i].cpu_base.load(std::memory_order_relaxed);
                    const uint64_t ce = fast_aliases_[i].cpu_end.load(std::memory_order_relaxed);
                    if (cb < ce && va < ce && end > cb) {
                        hit = true;
                        break;
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (__builtin_expect(alias_seq_.load(std::memory_order_relaxed) == s0, 1))
                return hit;
        }
    }

  private:
    // Shared backing for single-page non-texture op-2 frame aliases so two VAs mapping the same frame `f`
    // point to one GPU buffer span and never diverge.
    struct SharedFrameBacking {
        std::shared_ptr<Block> block;
        uint64_t offset = 0;
        uint64_t device_address = 0;
        uint32_t refcount = 0;
    };

    struct Chunk {
        uint64_t gpu_va = 0;
        uint64_t bytes = 0;
        std::shared_ptr<Block> block; // null when freed as CpuOnly BVH store
        uint64_t offset = 0;
        uint64_t device_address = 0;
        RegionState* rs = nullptr;
        std::vector<uint32_t>
            op2_frames; // per-64-KiB-page physical frame ids for non-placed op-2 runs (empty if placed)
        bool is_placed = false;
        bool is_subpage = false;
        bool cpu_only = false;
        bool is_op2_alias = false;
        // Per-64-KiB-page 16-bit masks of 4 KiB subpages:
        //   committed_subs[p]: subpages already committed at least once (in-place overwrite stages for GPU copy).
        //   retired_subs[p]: subpages retired via retire_subrange (next occupant stages for GPU copy).
        std::vector<uint16_t> committed_subs;
        std::vector<uint16_t> retired_subs;
        // Monotonic lifetime identity assigned at chunk creation (distinct per op-2 alias).
        uint64_t live_token = 0;
        // Lazily allocated liveness flag shared only with in-flight CommitPin CopyWork before enqueue.
        std::shared_ptr<std::atomic<bool>> pin_alive;
    };

    struct AliasRange {
        uint64_t gpu_base = 0;
        uint64_t gpu_end = 0;
        uint64_t cpu_base = 0;
        uint64_t cpu_end = 0;
        RegionState* rs = nullptr;
    };

    struct RetiredSpan {
        uint64_t block_id = 0;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };

    struct RetiredQueue {
        host::os::CheckedMutex mu; // leaf mutex: ranks strictly below ArenaHeap::mu_ and GpuMemory::Impl::state_mu
        std::atomic<bool> alive{true};
        std::vector<RetiredSpan> spans HOST_GUARDED_BY(mu);
    };

    struct PendingRetire {
        std::shared_ptr<Block> block;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint64_t guest_va = 0;
        uint64_t device_address = 0;
    };

    uint8_t size_class_for(uint64_t bytes) const noexcept;
    uint64_t slab_bytes_for(uint8_t sc) const noexcept;
    const AliasRange* find_alias_locked(uint64_t& va) const noexcept HOST_REQUIRES(mu_);
    void publish_fast_aliases_locked() noexcept HOST_REQUIRES(mu_);
    void device_index_insert_locked(uint64_t dev_va, uint64_t guest_va, uint64_t bytes, bool is_op2_alias)
        HOST_REQUIRES(mu_) HOST_EXCLUDES(device_index_mu_);
    void device_index_erase_locked(uint64_t dev_va, uint64_t guest_va, bool is_op2_alias) HOST_REQUIRES(mu_)
        HOST_EXCLUDES(device_index_mu_);
    void device_index_clear_locked() HOST_REQUIRES(mu_) HOST_EXCLUDES(device_index_mu_);

    void insert_free_locked(Block* b, uint64_t offset, uint64_t size) HOST_REQUIRES(mu_);
    void erase_free_locked(Block* b, std::map<uint64_t, uint64_t>::iterator it) HOST_REQUIRES(mu_);
    void release_block_free_locked(Block* b) HOST_REQUIRES(mu_);
    void refresh_largest_free_locked(Block* b) HOST_REQUIRES(mu_);
    void enqueue_pending_gpu_write_locked(PendingGpuWrite&& pw) HOST_REQUIRES(mu_);
    void cancel_unsubmitted_gpu_writes_locked(uint64_t live_token, uint64_t blk_lo, uint64_t blk_hi) HOST_REQUIRES(mu_);

    enum class AllocPolicy : uint8_t {
        VramThenSysmem,  // Try ReBAR (with drain+retry), then HOST_VISIBLE sysmem on OOM.
        PooledVram,      // Capacity is the minimum: grow up to the class slab size if the budget allows.
        VramOnlyNoDrain, // Single ReBAR probe after caller already drained warm empty slabs.
        OptionalVram,    // Reserve the driver requirement, never drain or spill.
        SysmemOnly,      // Allocate directly on HOST_VISIBLE fallback_mem_type after ReBAR OOM.
    };

    bool alloc_span_locked(uint64_t bytes, std::shared_ptr<Block>& out_block, uint64_t& out_offset,
                           std::vector<std::shared_ptr<Block>>* out_dropped = nullptr) HOST_REQUIRES(mu_)
        HOST_EXCLUDES(pregrow_mu_);
    // Emits gfx.alloc_refused for a span alloc_span_locked cannot back (and stops if asked); returns false.
    bool refuse_locked(const char* why, uint64_t bytes) HOST_REQUIRES(mu_);
    uint64_t largest_free_locked() const HOST_REQUIRES(mu_);
    // The primary result of a video-memory block vkx did not ask the driver for, because it would have taken usage into
    // the share CardMemory keeps free for the driver (issue 31). The spill that follows logs arena_heap_driver_reserve.
    static constexpr VkResult kKeptDriverReserve = VK_NOT_READY;
    std::shared_ptr<Block> create_block_unlocked(uint8_t sc, uint64_t capacity, bool dedicated, AllocPolicy policy,
                                                 VkResult* out_primary_result = nullptr,
                                                 VkResult sysmem_reason_result = VK_ERROR_OUT_OF_DEVICE_MEMORY)
        HOST_EXCLUDES(mu_);
    std::shared_ptr<Block> allocate_block_unlocked(uint8_t sc, uint64_t capacity, bool dedicated,
                                                   AllocPolicy policy = AllocPolicy::VramThenSysmem,
                                                   VkResult* out_primary_result = nullptr,
                                                   VkResult sysmem_reason_result = VK_ERROR_OUT_OF_DEVICE_MEMORY)
        HOST_REQUIRES(mu_);
    void install_block_locked(const std::shared_ptr<Block>& blk) HOST_REQUIRES(mu_);
    void maybe_request_pregrow_locked(uint8_t sc) HOST_REQUIRES(mu_) HOST_EXCLUDES(pregrow_mu_);
    void request_pregrow_async(uint8_t sc, uint64_t gen) HOST_EXCLUDES(pregrow_mu_);
    void start_pregrow_worker_locked() HOST_REQUIRES(pregrow_mu_);
    // Prefaults [offset, offset + bytes) of a block the grow worker did not make, on the grow worker.
    void request_prefault_async(const std::shared_ptr<Block>& blk, uint64_t offset, uint64_t bytes)
        HOST_EXCLUDES(pregrow_mu_);
    void stop_pregrow_worker() HOST_EXCLUDES(mu_, pregrow_mu_);
    void pregrow_worker_loop() HOST_EXCLUDES(mu_, pregrow_mu_);
    void return_span_locked(Block* b, uint64_t offset, uint64_t bytes) HOST_REQUIRES(mu_);
    void drain_retired_locked(bool release_all_empty, std::vector<std::shared_ptr<Block>>* out_dropped = nullptr)
        HOST_REQUIRES(mu_);
    void queue_retire_locked(const Chunk& ch, uint64_t sub_off, uint64_t sub_bytes,
                             std::vector<PendingRetire>& out_retires) HOST_REQUIRES(mu_);
    void publish_chunk_to_directory_locked(const Chunk& ch) HOST_REQUIRES(mu_);
    void dispatch_retires_unlocked(std::vector<PendingRetire>& retires) HOST_EXCLUDES(mu_);
    void remove_overlapping_locked(uint64_t lo, uint64_t hi, bool skip_placed, std::vector<PendingRetire>& out_retires)
        HOST_REQUIRES(mu_) HOST_EXCLUDES(device_index_mu_);
    bool mark_chunk_commit_locked(Chunk& ch, uint64_t ov_lo, uint64_t ov_hi) HOST_REQUIRES(mu_);
    bool make_chunk_cpu_only_locked(Chunk& ch, std::vector<PendingRetire>& out_retires) HOST_REQUIRES(mu_)
        HOST_EXCLUDES(device_index_mu_);
    void flush_and_fence_copy(const CopyWork& w) const;

    Config cfg_{};
    mutable host::os::CheckedMutex mu_;
    std::condition_variable alloc_cv_;
    bool initialized_ HOST_GUARDED_BY(mu_) = false;
    uint64_t next_block_id_ HOST_GUARDED_BY(mu_) = 1;
    std::shared_ptr<RetiredQueue> retired_ HOST_GUARDED_BY(mu_);
    std::vector<RetiredSpan>
        retired_busy_ HOST_GUARDED_BY(mu_); // spans whose GPU fence passed while active_writers > 0
    uint32_t active_offlock_allocs_ HOST_GUARDED_BY(mu_) = 0;

    // Lazy background pre-grow worker ("arena-heap-grow"); strict lock rank: mu_ -> pregrow_mu_.
    mutable host::os::CheckedMutex pregrow_mu_;
    std::condition_variable pregrow_cv_;
    std::condition_variable pregrow_idle_cv_;
    std::atomic<bool> pregrow_stop_{false};
    std::atomic<uint64_t> empty_gen_{0};
    uint8_t pregrow_queued_mask_ HOST_GUARDED_BY(pregrow_mu_) = 0;
    uint8_t pregrow_inflight_mask_ HOST_GUARDED_BY(pregrow_mu_) = 0;
    std::array<uint64_t, kSizeClasses> pregrow_gen_ HOST_GUARDED_BY(pregrow_mu_){};
    std::thread pregrow_thread_ HOST_GUARDED_BY(pregrow_mu_);
    uint32_t pregrow_pid_ HOST_GUARDED_BY(pregrow_mu_) = 0;
    struct PrefaultJob {
        std::weak_ptr<Block> block; // a block dropped before its turn is not read
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };
    std::vector<PrefaultJob> prefault_jobs_ HOST_GUARDED_BY(pregrow_mu_);
    bool prefault_inflight_ HOST_GUARDED_BY(pregrow_mu_) = false;

    std::vector<AliasRange> aliases_ HOST_GUARDED_BY(mu_);
    static constexpr size_t kMaxFastAliases = 8;
    struct FastAliasSlot {
        std::atomic<uint64_t> gpu_base{0};
        std::atomic<uint64_t> gpu_end{0};
        std::atomic<uint64_t> cpu_base{0};
        std::atomic<uint64_t> cpu_end{0};
    };
    // Cache-line-isolated read-mostly alias fast-reject state (avoid false sharing with mutexes/counters).
    alignas(64) mutable std::atomic<uint64_t> alias_seq_{0}; // seqlock: odd = writer active, even = stable
    std::atomic<uint32_t> fast_alias_count_{0};              // > kMaxFastAliases => overflow (fall back to mu_)
    std::atomic<uint64_t> fast_alias_min_va_{UINT64_MAX};    // min(gpu_base, cpu_base) across aliases_
    std::atomic<uint64_t> fast_alias_max_va_{0};             // max(gpu_end, cpu_end) across aliases_
    std::array<FastAliasSlot, kMaxFastAliases> fast_aliases_{};

    // Lock-free device-VA bounds + O(log N) concurrent shared_mutex index for find_span_by_device().
    // Strict lock rank: mu_ -> device_index_mu_ (find_span_by_device acquires ONLY
    // CheckedSharedLock<device_index_mu_>).
    std::atomic<uint64_t> min_dev_va_{UINT64_MAX};
    std::atomic<uint64_t> max_dev_va_{0};
    mutable host::os::CheckedSharedMutex device_index_mu_;
    std::map<std::pair<uint64_t, uint64_t>, uint64_t>
        by_device_va_ HOST_GUARDED_BY(device_index_mu_); // {dev_va, guest_va} -> bytes
    uint64_t max_device_span_bytes_ HOST_GUARDED_BY(device_index_mu_) = 0;
    uint32_t op2_alias_chunks_ HOST_GUARDED_BY(device_index_mu_) = 0;

    std::array<std::vector<std::shared_ptr<Block>>, kSizeClasses> class_blocks_ HOST_GUARDED_BY(mu_);
    std::vector<std::shared_ptr<Block>> dedicated_blocks_ HOST_GUARDED_BY(mu_);
    std::unordered_map<uint64_t, Block*> block_by_id_ HOST_GUARDED_BY(mu_);
    std::map<uint64_t, Chunk> chunks_ HOST_GUARDED_BY(mu_); // gpu_va -> Chunk (non-overlapping)
    std::unordered_map<uint32_t, SharedFrameBacking> op2_frame_backings_ HOST_GUARDED_BY(mu_);
    std::vector<PendingGpuWrite> pending_gpu_writes_ HOST_GUARDED_BY(mu_);
    std::atomic<uint32_t> pending_gpu_write_count_{0};
    std::atomic<uint64_t> next_live_token_{1};
    uint64_t next_write_seq_ HOST_GUARDED_BY(mu_) = 1;
    std::atomic<uint64_t> published_write_seq_{0};
    std::atomic<uint64_t> last_enqueued_write_seq_{0};
    std::atomic<bool> stage_overwrites_{false};

    std::atomic<uint64_t> stat_blocks_{0};
    std::atomic<uint64_t> stat_block_bytes_{0};
    std::atomic<uint64_t> stat_sysmem_block_bytes_{0};
    std::atomic<uint64_t> stat_live_chunks_{0};
    std::atomic<uint64_t> stat_live_bytes_{0};
    std::atomic<uint64_t> stat_peak_live_bytes_{0};
    std::atomic<uint64_t> stat_pending_free_chunks_{0};
    std::atomic<uint64_t> stat_pending_free_bytes_{0};
    std::atomic<uint64_t> stat_commit_calls_{0};
    std::atomic<uint64_t> stat_commit_bytes_{0};
    std::atomic<uint64_t> stat_commit_gpu_staged_writes_{0};
    std::atomic<uint64_t> stat_commit_gpu_staged_bytes_{0};
    std::atomic<uint64_t> stat_device_free_bytes_{0};
    std::atomic<uint64_t> stat_bvh_skipped_chunks_{0};
    std::atomic<uint64_t> stat_bvh_skipped_bytes_{0};
    std::atomic<uint64_t> stat_vk_allocs_{0};
    std::atomic<uint64_t> stat_vk_frees_{0};
    std::atomic<uint64_t> stat_pregrow_bg_allocs_{0};
    std::atomic<uint32_t> fail_next_alloc_for_test_{0};
};

} // namespace host::gfx::memory
