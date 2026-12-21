#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace host::storage {

// Console physical page size (64 KiB, per q3-xmem-flags.md, q6-directstorage.md, q20-memory-pools.md).
inline constexpr size_t kPhysicalPageBytes = 65536;

// 4 KiB subpage granularity inside each 64 KiB physical frame (16 subpages -> 16-bit mask).
inline constexpr size_t kPhysicalSubpageBytes = 4096;
inline constexpr uint16_t kAllSubpagesMask = 0xFFFFu;

// Returns the 16-bit mask of 4 KiB subpages touched by [offset_in_page, offset_in_page + length)
// inside one 64 KiB physical frame (rounded out to whole 4 KiB subpages for partial writes).
// Conservatively returns kAllSubpagesMask for zero-length or out-of-range spans.
inline constexpr uint16_t subpage_mask_for_span(uint32_t offset_in_page, uint32_t length) noexcept {
    if (length == 0 || offset_in_page >= kPhysicalPageBytes) {
        return kAllSubpagesMask;
    }
    const uint32_t end = (length >= kPhysicalPageBytes - offset_in_page) ? static_cast<uint32_t>(kPhysicalPageBytes)
                                                                         : (offset_in_page + length);
    const uint32_t first = offset_in_page >> 12;
    const uint32_t last = (end - 1u) >> 12;
    return static_cast<uint16_t>(((1u << (last - first + 1u)) - 1u) << first);
}

// Minimal interface to native/host/mem/ and native/host/gfx/memory/ (no build-time dependency
// on gpu_memory.h):
//
// Per the five-call frame-lease contract with host/gfx/memory:
// 1. At execution, after Submit (never at enqueue), storage calls
//    `map_writable_page(frame_id, offset_in_page, length)` once per 64 KiB page. In gfx/memory
//    this takes a whole-frame lifetime lease (pins the frame, defers frees) and waits only for
//    pending or in-flight DMA reading subpages that overlap [offset_in_page, offset_in_page + length).
//    Returning nullptr fails the request (and abandons any spans already resolved for that request).
// 2. Storage writes only through the returned pointers.
// 3. On success, storage invokes `GpuPagesFilledCheckedHook` (or `GpuPagesFilledHook`) with
//    exactly the spans resolved, BEFORE `IsComplete` publishes. If the checked hook returns false
//    (stale generation), storage fails the request.
// 4. On failure or cancellation, after all writes have stopped, storage invokes
//    `GpuPagesAbandonedHook` with every span resolved for that request so the lease is released.
// 5. For requests writing by guest VA (DestinationIsPhysicalPages == 0), storage brackets every
//    kernel read or CPU write with `HostWriteBeginHook(va, bytes)` -> token and
//    `HostWriteEndHook(token, written)` before `IsComplete`, so write-guarded pages stay writable
//    during kernel I/O and GPU-visible ranges are copied on completion.
//
// Frame-id encoding (forced by the game at 0x141e6c35b / 0x140f2cbeb and implemented by native/host/mem/):
// `page_number` is the 4 KiB page number of the frame's offset in the frame file — a nonzero
// multiple of 16 below 2^25 (`frame_id = frame_index << 4`, where 1 <= frame_index < 2^21).
// Opaque lease returned by PhysicalPageResolver::try_acquire_direct_staging() for zero-hop op=2
// writes directly into a contiguous HOST_CACHED Vulkan staging slice.
struct DirectStagingLease {
    uint8_t* host_ptr = nullptr; // Contiguous writable HOST_CACHED Vulkan staging pointer
    uint64_t token = 0;          // Opaque resolver lease handle
    bool active() const noexcept { return host_ptr != nullptr; }
};

// Describes one 64 KiB physical frame slice to resolve via PhysicalPageResolver::map_writable_pages_batch().
struct PageResolveReq {
    uint64_t page_number = 0;
    uint32_t offset_in_page = 0;
    uint32_t length = 0;
};

class PhysicalPageResolver {
  public:
    using DirectStagingLease = host::storage::DirectStagingLease;

    virtual ~PhysicalPageResolver() = default;

    // Return a writable 64 KiB host buffer backing `page_number` (taking a whole-frame lease when
    // wired to gfx/memory), or nullptr if malformed, unallocated, or freed.
    virtual uint8_t* map_writable_page(uint64_t page_number) = 0;

    // Range-aware overload: caller will write only [offset_in_page, offset_in_page + length)
    // inside `page_number`. Still takes a whole-frame lifetime pin, while allowing implementations
    // that track per-subpage GPU copies to skip flushing/waiting on disjoint slices.
    virtual uint8_t* map_writable_page(uint64_t page_number, uint32_t offset_in_page, uint32_t length) {
        (void)offset_in_page;
        (void)length;
        return map_writable_page(page_number);
    }

    // Resolves `count` physical pages in one call (allowing GpuMemory to take its state lock once per batch).
    // Writes each resolved host pointer into `out_ptrs[i]` (or nullptr on failure). Returns the number of
    // non-null pointers written; callers must pair every non-null entry with either `GpuPagesFilled*Hook`
    // (on success) or `GpuPagesAbandonedHook` (on failure/abandonment) so no frame lease leaks.
    virtual size_t map_writable_pages_batch(const PageResolveReq* reqs, uint8_t** out_ptrs, size_t count) {
        size_t ok = 0;
        for (size_t i = 0; i < count; ++i) {
            out_ptrs[i] = map_writable_page(reqs[i].page_number, reqs[i].offset_in_page, reqs[i].length);
            if (out_ptrs[i]) {
                ++ok;
            }
        }
        return ok;
    }

    // Optional zero-hop fast path for DestinationIsPhysicalPages (op=2) requests:
    // acquires a contiguous writable HOST_CACHED staging slice covering [offset_in_first_page, +byte_length)
    // across page_numbers[0..page_count). Returns false to fall back to per-page map_writable_page().
    virtual bool try_acquire_direct_staging(const uint64_t* /*page_numbers*/, size_t /*page_count*/,
                                            uint32_t /*offset_in_first_page*/, uint32_t /*byte_length*/,
                                            DirectStagingLease& /*out*/) {
        return false;
    }

    // Publishes (succeeded=true) or abandons (succeeded=false) a lease acquired via try_acquire_direct_staging().
    // When succeeded=true, the resolver publishes the filled pages (replacing GpuPagesFilledHook for this op) and
    // returns false if any frame's generation changed while leased (matching GpuPagesFilledCheckedHook).
    virtual bool finish_direct_staging(DirectStagingLease& lease, bool /*succeeded*/) {
        lease = {};
        return true;
    }
};

// Describes one 64 KiB physical frame slice written by a completed DirectStorage request.
// Consumed directly by host::gfx::memory::GpuMemory::pages_filled() and pages_abandoned().
struct FilledPageSpan {
    uint64_t page_number = 0;               // Console physical frame id (as XMemAllocatePhysicalPages returns)
    const uint8_t* page_host_ptr = nullptr; // Host pointer to byte 0 of this 64 KiB frame in the frame file
    uint32_t offset_in_page = 0;            // Byte offset within the 64 KiB frame where the write started
    uint32_t length = 0;                    // Number of bytes written within this frame
};

// Legacy void notification hook (matched by host::gfx::memory::GpuMemory::storage_hook()).
using GpuPagesFilledHook = std::function<void(const FilledPageSpan* spans, size_t count)>;

// Checked notification hook matching `GpuMemory::pages_filled(spans, count) -> bool`.
// Returns false if a frame's generation changed while leased; storage fails the request if so.
using GpuPagesFilledCheckedHook = std::function<bool(const FilledPageSpan* spans, size_t count)>;

// Abandonment hook matching `GpuMemory::pages_abandoned(spans, count)`.
// Invoked on failure or cancellation after writes have quiesced, releasing the frame leases.
using GpuPagesAbandonedHook = std::function<void(const FilledPageSpan* spans, size_t count)>;

// Host-write bracketing hooks for VA-destination requests (bit 21 clear), matching
// `GpuMemory::host_write_begin(va, bytes)` and `GpuMemory::host_write_end(token, written)`.
using HostWriteBeginHook = std::function<uint64_t(uint64_t va, uint64_t bytes)>;
using HostWriteEndHook = std::function<void(uint64_t token, bool written)>;

// Per-request identity attached at DirectStorage EnqueueRequest from the calling thread's active
// texture-streamer read context (grcTextureStreamer_UpdateResidency / texStreamManager_EnqueueMipReads ->
// fiDeviceDirectStorage_ReadInto -> ioDStorageFile_EnqueueFileRecords -> IDStorageQueueX::EnqueueRequest).
// Carried unchanged through Submit, I/O, decode and completion so downstream consumers know the exact
// (grcTexture*, mip group, slice) without reverse-engineering destination pages.
struct StreamedTextureRequestTag {
    uint64_t texture_ptr = 0;           // Stable guest grcTexture* (texStreamMipSlot.texture)
    uint64_t handle_ptr = 0;            // Guest uint32_t* stream handle
    uint64_t backing_gpu_va = 0;        // Destination backing GPU VA passed to ReadInto
    uint64_t backing_raw_va = 0;        // Raw guest destination base VA passed to ReadInto (chunk_offset cross-check)
    uint64_t first_dest_page_array = 0; // First chunk's dest_page_array pointer (physical-page chunk_offset check)
    uint32_t dest_offset = 0;           // Byte offset within backing_gpu_va
    uint32_t read_bytes = 0;            // Logical byte count of the enclosing ReadInto call
    uint32_t chunk_offset = 0;          // Byte offset of this EnqueueRequest within the enclosing ReadInto
    uint32_t texture_generation = 0;    // Per-pointer TextureRegistry generation captured at read enqueue (0 = unset)
    uint16_t layout_index = 0;          // gfxTexStreamRecord index (*handle & 0xfff)
    uint16_t slot_index = 0;            // texStreamMipSlot index (*(uint16_t*)(handle + 6))
    uint16_t slice_index = 0;           // Array/cube slice (0 for 2D or whole-prefix block reads)
    uint8_t group_first = 0xff;         // Lowest mip group index [0..3] (finest) covered by this read
    uint8_t group_last = 0xff;          // Highest mip group index [0..3] (coarsest) covered by this read
    uint8_t target_rank = 0;            // Target mip rank [1..4]
    uint8_t is_block_path = 0;          // 1 = block-path whole-prefix read (<= floor), 0 = op-2 page path
    uint8_t is_catalog_read = 0; // 1 = ETPF pool header/catalog metadata read in texStreamManager_LoadPool (no texels)

    bool valid() const noexcept { return texture_ptr != 0 || handle_ptr != 0 || is_catalog_read != 0; }
    bool is_texel_upload() const noexcept { return texture_ptr != 0 && is_catalog_read == 0; }
    uint64_t layout_byte_offset() const noexcept { return uint64_t(dest_offset) + uint64_t(chunk_offset); }
};

enum class DirectTextureStagingStatus : uint8_t {
    Fallback = 0,            // Provider declined (unknown texture or staging pool exhausted); use normal path
    Acquired = 1,            // Contiguous HOST_CACHED Vulkan staging pointer granted in `out`
    SkipAlreadyResident = 2, // Target mips already resident in host VkImage; skip I/O + decode completely
};

// Direct storage -> staging -> GPU-detile -> VkImage upload provider for tagged streamed texture reads.
// Bypasses guest RAM, frame-file leases, scatter_to_pages, op=2 staging rings, and HostWriteBegin hooks.
class DirectTextureStagingProvider {
  public:
    virtual ~DirectTextureStagingProvider() = default;

    // Cheap pre-I/O check: returns true if the texture's host VkImage already holds every mip covered by
    // (tag, dest_size), allowing DirectStorage to skip even the disk read (e.g., block-path downgrade re-reads).
    virtual bool can_skip_already_resident(const StreamedTextureRequestTag& tag, uint32_t dest_size) noexcept {
        (void)tag;
        (void)dest_size;
        return false;
    }

    // Acquires a contiguous writable HOST_CACHED staging slice for `dest_size` bytes of `tag`.
    virtual DirectTextureStagingStatus try_acquire_staging(const StreamedTextureRequestTag& tag, uint32_t dest_size,
                                                           DirectStagingLease& out) = 0;

    // Publishes (succeeded=true, queueing the GPU detile) or abandons (succeeded=false) `lease`.
    virtual void finish_staging(DirectStagingLease& lease, bool succeeded) = 0;

    // Submits all queued texture uploads (GPU detiles) BEFORE DirectStorage publishes IsComplete.
    virtual void flush_pending_uploads() = 0;
};

// Observe-only completion summary delivered to StorageRequestCompletedHook after bytes land and
// before IsComplete publishes. Carries the StreamedTextureRequestTag attached at EnqueueRequest.
struct StorageRequestCompletedInfo {
    StreamedTextureRequestTag tag{};
    const char* file_path = nullptr;
    uint64_t file_offset = 0;
    uint32_t dest_size = 0;
    uint64_t dest_va = 0;                // Guest destination VA when !is_physical_pages
    const uint64_t* frame_ids = nullptr; // Console frame IDs when is_physical_pages
    size_t frame_count = 0;
    uint32_t page_offset = 0;
    bool is_physical_pages = false;
    bool is_ttpf = false; // Precomputed once at OpenFile (resolved_path ends with ".ttpf", ASCII case-insensitive)
    int32_t hresult = 0;
};

using StorageRequestCompletedHook = std::function<void(const StorageRequestCompletedInfo&)>;

} // namespace host::storage
