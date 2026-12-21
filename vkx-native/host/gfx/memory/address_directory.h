#pragma once

// Lock-free CPU-side GPU address directory (buffers/design.md §1, §3).
//
// Maps every live game GPU virtual address span owned by a single host storage object to its
// VkBuffer, buffer offset, final VkDeviceAddress, and storage class. Entries are written only by
// storage-object create/destroy calls under a leaf writer mutex; reads are completely lock-free
// and wait-free (seqlock / stable slab slots), never touching GpuMemory::state_mu or host::mem.

#include <vulkan/vulkan.h>

#include "os/thread_safety.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace host::gfx::memory {

enum class Row : uint8_t;
struct RegionState;

enum class StorageClass : uint8_t {
    MappedCard = 0, // dynamic: host DEVICE_LOCAL|HOST_VISIBLE mapped at the game's CPU address
    Committed = 1,  // static: cached CPU memory + mapped VRAM twin, GPU read-only
    HostHeap = 2,   // upload/readback: host HOST_VISIBLE|HOST_CACHED|HOST_COHERENT
    DeviceOnly = 3, // device-local only (CommittedBuffer DEFAULT, RT pool, depth blocks)
    CpuOnly = 4,    // never GPU-visible: any GPU lookup stops loudly with buffer.unowned_address
};
const char* storage_class_name(StorageClass c) noexcept;

enum class StorageKind : uint8_t {
    FrameArena = 0,
    ArenaChunk = 1,
    SubpagePage = 2,
    ArenaAliasRun = 3, // op-2 / unit-test mapped alias pages not placed via memArena_PlaceResource
    ResourceHeap = 4,
    HostHeap = 5,
    CommittedBuffer = 6,
    DescriptorHeap = 7,
    VideoOnly = 8,
    UncachedBlock = 9,
    LegacyImport = 10, // P1-only legacy CpuHeap import (deleted in P2)
};
const char* storage_kind_name(StorageKind k) noexcept;

enum class AccessKind : uint8_t {
    Generic = 0,
    ResourceCreate = 1,
    DescriptorWrite = 2,
    CommandOperand = 3,
    SyncOrTimestamp = 4,
    AsBuildInput = 5,
    Diagnostic = 6,
};
const char* access_kind_name(AccessKind k) noexcept;

struct StorageObject {
    uint64_t guest_va = 0;
    uint64_t bytes = 0;
    uint64_t backing_bytes = 0; // optional physical tail span (>= bytes) for partial-page imports
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t buffer_offset = 0;
    uint64_t device_address = 0;
    StorageClass storage_class = StorageClass::CpuOnly;
    StorageKind kind = StorageKind::LegacyImport;
    Row row{};
    bool is_placed_chunk = false;
    void* holder = nullptr;    // P1-only Import* holder; null for owned host objects
    RegionState* rs = nullptr; // optional RegionState for VideoOnly lazy bind / ArenaAlias op-2 prep
    uint32_t ref_count = 1;    // duplicate-entry refcount for aliased placed resources in general_
};

class AddressDirectory {
  public:
    static constexpr uint64_t kPageShift = 16; // 64 KiB arena page granularity
    static constexpr uint64_t kPageBytes = 1ull << kPageShift;
    static constexpr uint64_t kSlot2ChunkShift = 26; // 64 MiB Slot 2 demand chunk granularity
    static constexpr uint64_t kSlot2ChunkBytes = 1ull << kSlot2ChunkShift;
    static constexpr size_t kMaxSlot2Chunks = 128; // up to 8 GiB Slot 2 heap
    static constexpr size_t kMaxFrameEntries = 16;
    static constexpr size_t kMaxHostHeapBlocks = 1024; // up to 64 GiB @ 64 MiB or 16 GiB @ 16 MiB
    static constexpr size_t kMaxGeneralEntries = 65536;

    AddressDirectory();
    ~AddressDirectory();
    AddressDirectory(const AddressDirectory&) = delete;
    AddressDirectory& operator=(const AddressDirectory&) = delete;

    void reset() HOST_EXCLUDES(write_mu_);

    // ---- Lock-free hot lookup
    // Returns true iff [va, va + length) is wholly contained inside ONE registered StorageObject.
    // On false, `out_cross_boundary` (if non-null) is set true when `va` itself lies in an object
    // whose end is smaller than `va + length`.
    bool lookup(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross_boundary = nullptr) const noexcept;

    // Lock-free remaining bytes from `va` to the end of its owning StorageObject (0 if unowned).
    uint64_t bytes_to_object_end(uint64_t va) const noexcept;

    // ---- FrameArena container (A..E, Low4G window)
    void set_frame_arena_range(uint64_t base, uint64_t size) HOST_EXCLUDES(write_mu_);
    void upsert_frame_entry(const StorageObject& obj) HOST_EXCLUDES(write_mu_);
    void replace_frame_entries(const StorageObject& obj) HOST_EXCLUDES(write_mu_);
    void remove_frame_entry(uint64_t guest_va, uint64_t bytes = 0) HOST_EXCLUDES(write_mu_);
    void remove_frame_entry_by_holder(void* holder) HOST_EXCLUDES(write_mu_);
    void clear_frame_entries() HOST_EXCLUDES(write_mu_);

    // ---- Slot 2 ResourceHeap container (64 MiB chunk index or whole-pool object)
    void set_slot2_range(uint64_t base, uint64_t size, bool demand = false) HOST_EXCLUDES(write_mu_);
    void set_slot2_whole(const StorageObject& obj) HOST_EXCLUDES(write_mu_);
    void clear_slot2_whole() HOST_EXCLUDES(write_mu_);
    void set_slot2_chunk(const StorageObject& obj) HOST_EXCLUDES(write_mu_);
    void clear_slot2_chunk(uint64_t guest_va, uint64_t bytes) HOST_EXCLUDES(write_mu_);
    void clear_slot2_all() HOST_EXCLUDES(write_mu_);

    // ---- Streaming Arena GPU Alias container (lazily committed 64 KiB page table, up to 4 concurrent aliases)
    static constexpr size_t kMaxArenaAliases = 4;
    void add_arena_alias_range(uint64_t gpu_base, uint64_t size, uint64_t cpu_base, RegionState* rs)
        HOST_EXCLUDES(write_mu_);
    void remove_arena_alias_range(uint64_t gpu_base) HOST_EXCLUDES(write_mu_);
    // Publishes an ArenaHeap-owned StorageObject (ArenaChunk, SubpagePage, ArenaAliasRun, or CpuOnly BVH marker)
    // across its 64 KiB page range.
    void register_arena_object(const StorageObject& obj) HOST_EXCLUDES(write_mu_);
    // Called by memArena_FreeResource / subpage_virtual_free (pool_free). Accepts either CPU-view VA or GPU-alias VA.
    void unregister_arena_range(uint64_t va, uint64_t bytes) HOST_EXCLUDES(write_mu_);
    // Called by gpu_pages_mapped unmap: skips placed ArenaChunk/SubpagePage pages (FIFO unmap-after-reuse invariant).
    void unregister_arena_mapped_pages(uint64_t gpu_va, uint64_t pages) HOST_EXCLUDES(write_mu_);

    // ---- HostHeap block table (populated in P2)
    void set_host_heap_range(uint64_t base, uint64_t size, uint64_t block_shift) HOST_EXCLUDES(write_mu_);
    void register_host_heap_block(const StorageObject& obj) HOST_EXCLUDES(write_mu_);
    void unregister_host_heap_block(uint64_t guest_va, uint64_t bytes) HOST_EXCLUDES(write_mu_);
    void clear_host_heap() HOST_EXCLUDES(write_mu_);

    // ---- General sorted table (CommittedBuffer, DescriptorHeap, VideoOnly, UncachedBlock, copy-tier Slot 2, P1
    // Legacy)
    void upsert_general(const StorageObject& obj) HOST_EXCLUDES(write_mu_);
    void remove_general(uint64_t guest_va, uint64_t bytes = 0) HOST_EXCLUDES(write_mu_);
    void remove_general_overlapping(uint64_t lo, uint64_t hi) HOST_EXCLUDES(write_mu_);
    void remove_general_by_holder(void* holder) HOST_EXCLUDES(write_mu_);
    // Splits/trims any non-holder copy-tier ResourceHeap mirror entry overlapping [lo, hi) so a lookup crossing an
    // import boundary never matches an uncarved mirror span.
    void carve_general_non_holder(uint64_t lo, uint64_t hi) HOST_EXCLUDES(write_mu_);

  private:
    // Atomic-word payload container for C++20 data-race-free seqlock reads and writes (zero UB).
    struct AtomicStorageObject {
        static constexpr size_t kWords = (sizeof(StorageObject) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
        std::atomic<uint64_t> words[kWords]{};

        void store(const StorageObject& src) noexcept {
            uint64_t tmp[kWords]{};
            std::memcpy(tmp, &src, sizeof(StorageObject));
            for (size_t i = 0; i < kWords; ++i)
                words[i].store(tmp[i], std::memory_order_relaxed);
        }

        void load(StorageObject& dst) const noexcept {
            uint64_t tmp[kWords]{};
            for (size_t i = 0; i < kWords; ++i)
                tmp[i] = words[i].load(std::memory_order_relaxed);
            std::memcpy(&dst, tmp, sizeof(StorageObject));
        }

        void copy_from(const AtomicStorageObject& src) noexcept {
            for (size_t i = 0; i < kWords; ++i)
                words[i].store(src.words[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
        }

        uint64_t guest_va_relaxed() const noexcept {
            static_assert(offsetof(StorageObject, guest_va) == 0);
            return words[0].load(std::memory_order_relaxed);
        }

        uint64_t bytes_relaxed() const noexcept {
            static_assert(offsetof(StorageObject, bytes) == sizeof(uint64_t));
            return words[1].load(std::memory_order_relaxed);
        }

        void load_va_bytes_relaxed(uint64_t& out_va, uint64_t& out_bytes) const noexcept {
            static_assert(offsetof(StorageObject, guest_va) == 0);
            static_assert(offsetof(StorageObject, bytes) == 8);
            out_va = words[0].load(std::memory_order_relaxed);
            out_bytes = words[1].load(std::memory_order_relaxed);
        }

        void load_va_bytes_backing_relaxed(uint64_t& out_va, uint64_t& out_bytes,
                                           uint64_t& out_backing) const noexcept {
            static_assert(offsetof(StorageObject, guest_va) == 0);
            static_assert(offsetof(StorageObject, bytes) == 8);
            static_assert(offsetof(StorageObject, backing_bytes) == 16);
            out_va = words[0].load(std::memory_order_relaxed);
            out_bytes = words[1].load(std::memory_order_relaxed);
            out_backing = words[2].load(std::memory_order_relaxed);
        }
    };
    static_assert(std::is_trivially_copyable_v<StorageObject>);

    // Stable-address seqlock-protected slot pool so concurrent lock-free readers never see freed memory.
    struct Slot {
        std::atomic<uint64_t> seq{0};
        AtomicStorageObject obj{};
    };
    static constexpr size_t kSlotsPerSlab = 4096;
    static constexpr size_t kMaxSlabs = 256; // up to 1M simultaneous slots

    uint32_t alloc_slot_locked(const StorageObject& obj) HOST_REQUIRES(write_mu_);
    void free_slot_locked(uint32_t id) HOST_REQUIRES(write_mu_);
    const Slot* slot_ptr(uint32_t id) const noexcept;
    Slot* slot_ptr_mut(uint32_t id) noexcept HOST_REQUIRES(write_mu_);
    bool read_slot(uint32_t id, StorageObject& out) const noexcept;
    bool read_slot_locked(uint32_t id, StorageObject& out) const noexcept HOST_REQUIRES(write_mu_);

    bool lookup_frame(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept;
    bool lookup_slot2(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept;
    bool lookup_arena(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept;
    bool lookup_host_heap(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept;
    bool lookup_general(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept;

    mutable host::os::CheckedMutex write_mu_;

    // Slot pool (1-based IDs; 0 = empty).
    std::atomic<Slot*> slabs_[kMaxSlabs]{};
    uint32_t slab_count_ HOST_GUARDED_BY(write_mu_) = 0;
    uint32_t next_slot_ HOST_GUARDED_BY(write_mu_) = 1;
    std::vector<uint32_t> free_slots_ HOST_GUARDED_BY(write_mu_);

    // 1. FrameArena (seqlock + atomic-word linear array).
    std::atomic<uint64_t> frame_base_{0};
    std::atomic<uint64_t> frame_end_{0};
    std::atomic<uint64_t> frame_seq_{0};
    std::atomic<uint32_t> frame_count_{0};
    AtomicStorageObject frame_entries_[kMaxFrameEntries]{};

    // 2. Slot 2 ResourceHeap (whole-pool or 64 MiB chunk index).
    std::atomic<uint64_t> slot2_base_{0};
    std::atomic<uint64_t> slot2_end_{0};
    std::atomic<bool> slot2_demand_{false};
    std::atomic<uint32_t> slot2_whole_slot_{0};
    std::atomic<uint32_t> slot2_chunks_[kMaxSlot2Chunks]{};

    // 3. Streaming Arena GPU Alias (up to kMaxArenaAliases immutable metadata structs + lazily committed 64 KiB
    // page tables; retired page tables are MADV_DONTNEED'd and unmapped only at quiescent reset/destruction so
    // paused lock-free readers never fault).
    struct ArenaAlias {
        uint64_t base = 0;
        uint64_t end = 0;
        uint64_t cpu_base = 0;
        uint64_t cpu_end = 0;
        uint64_t max_pages = 0;
        std::atomic<uint32_t>* pages = nullptr; // os::map_zeroed
        RegionState* rs = nullptr;
        std::unordered_map<uint32_t, uint32_t> slot_refs;
    };
    ArenaAlias* find_arena_locked(uint64_t& va) noexcept HOST_REQUIRES(write_mu_);
    void retire_arena_locked(ArenaAlias* a) HOST_REQUIRES(write_mu_);
    void replace_arena_pages_locked(ArenaAlias* a, uint64_t p0, uint64_t p1, uint32_t replacement_id)
        HOST_REQUIRES(write_mu_);
    std::atomic<ArenaAlias*> arena_slots_[kMaxArenaAliases]{};
    std::vector<ArenaAlias*> retired_arenas_ HOST_GUARDED_BY(write_mu_);
    std::atomic<uint32_t> arena_active_mask_{0};

    // 4. HostHeap block table.
    std::atomic<uint64_t> host_heap_base_{0};
    std::atomic<uint64_t> host_heap_end_{0};
    std::atomic<uint32_t> host_heap_block_shift_{24};
    std::atomic<uint32_t> host_heap_blocks_[kMaxHostHeapBlocks]{};

    // 5. General sorted table (seqlock + os::map_zeroed atomic-word array, never reallocated).
    std::atomic<uint64_t> general_seq_{0};
    std::atomic<uint32_t> general_count_{0};
    std::atomic<uint64_t> general_max_span_{0};
    AtomicStorageObject* general_entries_ = nullptr;
};

} // namespace host::gfx::memory
