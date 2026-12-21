#pragma once
// Pure-CPU upload planner for streamed textures (zero Vulkan device/queue dependencies).
//
// Translates drained DirectStorage staging chunks into concrete GPU detile upload items, handling:
// - RAGE `grcTextureDesc_ToXgResourceDesc` layout synthesis (`build_streamed_xg_desc`) and shrunk 4KB_S cubes
// - Entry generation validation (dropping stale chunks for recycled `grcTexture*` addresses)
// - Resident-mip & per-slice filtering and pending-evict cancellation
// - One general coalescing path for rare multi-chunk single-mip uploads (0.04% of groups)

#include "gfx/gfx_abi.h"
#include "gfx/textures/texture_registry.h"
#include "gfx/xg_layout.h"
#include "platform/storage/memory_interface.h"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace host::gfx::textures {

struct StreamedLayoutMeta {
    GameTextureDesc game_desc{};
    D3D12ResourceDesc xg_desc{};
    XgLayoutSpans spans{};
    uint64_t total_xg_bytes = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t layers = 1;
    uint32_t mips = 1;
    bool is_3d = false;
    bool is_cube = false;
    std::array<uint64_t, 16> mip_min_byte{};
    std::array<uint64_t, 16> mip_max_byte{};
    uint32_t valid_mip_mask = 0;
};

uint32_t mips_from_min_mip(uint32_t min_mip, uint32_t total_mips) noexcept;
D3D12ResourceDesc build_streamed_xg_desc(const GameTextureDesc& desc) noexcept;
bool is_shrunk_4kb_cube(const GameTextureDesc& desc, uint32_t min_mip) noexcept;
D3D12ResourceDesc make_shrunk_xg_desc(const D3D12ResourceDesc& full, uint32_t min_mip) noexcept;
StreamedLayoutMeta build_streamed_layout_meta(const GameTextureDesc& desc);

uint32_t compute_tag_mip_mask(const GameStreamLayout& layout, const StreamedLayoutMeta& meta,
                              const host::storage::StreamedTextureRequestTag& tag, uint32_t dest_size,
                              uint32_t& out_first_layer, uint32_t& out_layer_count) noexcept;

// Retained CPU bytes for an incomplete rare multi-chunk mip piece (never pins GPU staging pool pages across flushes).
struct PartialSpan {
    uint64_t buf_begin = 0;
    uint64_t buf_end = 0;
    uint32_t first_layer = 0;
    uint32_t layer_count = 0;
    std::vector<uint8_t> bytes;
};

struct CoalescedPiece {
    uint64_t dst_offset = 0; // byte offset inside [tiled_base_offset, tiled_base_offset + coalesced_total_bytes)
    uint64_t src_offset = 0; // byte offset inside `bytes`
    uint64_t size = 0;
    std::vector<uint8_t> bytes;
};

struct PlannedUpload {
    enum class SourceKind : uint8_t {
        Contiguous = 0, // Single staging chunk at [tiled_base_offset, ...)
        Coalesced = 1,  // Rare multi-chunk mip assembled from `coalesced_pieces` or `coalesced_bytes`
    };

    uint64_t texture_ptr = 0;
    uint64_t entry_generation = 0;
    D3D12ResourceDesc xg_desc{};
    SourceKind source_kind = SourceKind::Contiguous;
    uint64_t tiled_bda = 0;
    uint64_t tiled_base_offset = 0;
    std::vector<uint8_t> coalesced_bytes;
    std::vector<CoalescedPiece> coalesced_pieces;
    uint64_t coalesced_total_bytes = 0;
    uint32_t dst_mip_offset = 0; // non-zero for shrunk 4KB_S cubes
    uint32_t full_mip_mask = 0;  // full-resource mip bits covered by this upload
    uint32_t first_layer = 0;
    uint32_t layer_count = 1;
    bool is_shrunk_cube = false;
};

struct PlanChunkInput {
    host::storage::StreamedTextureRequestTag tag{};
    uint64_t entry_generation = 0;
    const uint8_t* host_ptr = nullptr;
    uint32_t byte_size = 0;
    uint64_t bda = 0;
};

struct PlannerEntryState {
    uint64_t texture_ptr = 0;
    uint64_t generation = 0;
    const GameStreamLayout* layout = nullptr;
    const StreamedLayoutMeta* meta = nullptr;
    uint32_t resident_mip_mask = 0;
    uint32_t pending_evict_mip_mask = 0; // read-only across slices in a batch
    bool evict_overlapped = false;       // set true if any planned upload overlaps pending_evict_mip_mask
    const std::vector<uint32_t>* per_slice_resident_mask = nullptr;
    std::vector<PartialSpan>* partial_spans = nullptr; // updated in-place as partial spans arrive / complete
};

struct UploadPlanResult {
    std::vector<PlannedUpload> uploads;
    // Parallel to `inputs`: 1 if `inputs[i]` is referenced by a Contiguous upload and must stay alive until GPU detile
    // finishes; 0 if dropped or already copied into `PartialSpan`/`coalesced_bytes` and releasable immediately.
    std::vector<uint8_t> keep_input_for_batch;
    uint64_t skipped_dead_reqs = 0;
    uint64_t shrunk_cube_uploads = 0;
    uint64_t multi_chunk_mips_assembled = 0;
};

// When `defer_coalesce_copy` is true, completed multi-chunk mips move/slice their contributing `PartialSpan` buffers
// into `PlannedUpload::coalesced_pieces` instead of allocating and copying into a full-mip `coalesced_bytes` vector
// under lock, so the upload path copies each piece once directly into its GPU staging buffer off lock.
UploadPlanResult plan_streamed_uploads(const std::vector<PlanChunkInput>& inputs,
                                       const std::function<PlannerEntryState*(uint64_t)>& find_entry,
                                       bool defer_coalesce_copy = false);

} // namespace host::gfx::textures
