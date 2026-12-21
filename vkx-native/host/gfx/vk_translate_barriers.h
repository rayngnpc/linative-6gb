#pragma once

// Standalone barrier, range-set, alias-handoff, and indirect-decode value types shared across the
// Vulkan command-list translator units (included by vk_translate_internal.h).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gfx/backing_span.h"
#include "gfx/barrier_rules.h"
#include "gfx/cmd_recorder.h"
#include "gfx/vk_backend.h"

namespace host::gfx::xlat_detail {

// Whether a and b may share bytes: the same image, overlapping host-planned VkDeviceMemory ranges (for RT-pool and
// placed-alias images), or overlapping game addresses (for non-pooled placed images). Unknown -> true.
inline bool images_may_alias(const Image* a, const Image* b) noexcept {
    if (!a || !b)
        return false;
    if (a == b)
        return true;
    if (a->rt_pool_planned || b->rt_pool_planned) {
        if (!a->rt_pool_planned || !b->rt_pool_planned)
            return false;
        if (!a->memory || a->memory != b->memory || !a->memory_bytes || !b->memory_bytes)
            return false;
        const uint64_t a_end =
            a->memory_bytes <= UINT64_MAX - a->memory_offset ? a->memory_offset + a->memory_bytes : UINT64_MAX;
        const uint64_t b_end =
            b->memory_bytes <= UINT64_MAX - b->memory_offset ? b->memory_offset + b->memory_bytes : UINT64_MAX;
        return a->memory_offset < b_end && b->memory_offset < a_end;
    }
    const bool a_range = a->guest_va && a->guest_bytes, b_range = b->guest_va && b->guest_bytes;
    if (a_range && b_range) {
        const uint64_t a_end = a->guest_bytes <= UINT64_MAX - a->guest_va ? a->guest_va + a->guest_bytes : UINT64_MAX;
        const uint64_t b_end = b->guest_bytes <= UINT64_MAX - b->guest_va ? b->guest_va + b->guest_bytes : UINT64_MAX;
        if (a->guest_va < b_end && b->guest_va < a_end)
            return true;
    }
    if (!a->has_aliased_backing() || !b->has_aliased_backing())
        return false;
    return !(a_range && b_range);
}

inline bool subresource_ranges_overlap(uint32_t am0, uint32_t amc, uint32_t al0, uint32_t alc, uint32_t bm0,
                                       uint32_t bmc, uint32_t bl0, uint32_t blc) noexcept {
    return am0 < bm0 + bmc && bm0 < am0 + amc && al0 < bl0 + blc && bl0 < al0 + alc;
}

inline bool subresource_range_covers(uint32_t outer_m0, uint32_t outer_mc, uint32_t outer_l0, uint32_t outer_lc,
                                     uint32_t inner_m0, uint32_t inner_mc, uint32_t inner_l0,
                                     uint32_t inner_lc) noexcept {
    return outer_m0 <= inner_m0 && (outer_m0 + outer_mc) >= (inner_m0 + inner_mc) && outer_l0 <= inner_l0 &&
           (outer_l0 + outer_lc) >= (inner_l0 + inner_lc);
}

// Producer bitmask tracked per segment for exact sync2 barrier narrowing.
constexpr uint8_t kProdCompute = 1u << 0;
constexpr uint8_t kProdGfxShader = 1u << 1;
constexpr uint8_t kProdColorAtt = 1u << 2;
constexpr uint8_t kProdDepthAtt = 1u << 3;
constexpr uint8_t kProdTransfer = 1u << 4;
// Execution-only DRAW_INDIRECT WAR owed to non-covered consumer domains after a narrowed barrier.
constexpr uint8_t kProdIndirectRead = 1u << 5;

// Orthogonal consumer domain indices and bitmask: every domain index d maps 1-to-1 to a complete,
// invariant (dstStageMask, dstAccessMask) pair so clearing owed_prods_[d] can never drop a sub-domain.
constexpr uint32_t kDomIdxCompute = 0;
constexpr uint32_t kDomIdxGfxShader = 1;
constexpr uint32_t kDomIdxVertexInput = 2;
constexpr uint32_t kDomIdxAttachment = 3;
constexpr uint32_t kDomIdxIndirect = 4;
constexpr uint32_t kDomIdxTransfer = 5;
constexpr uint32_t kDomIdxClear = 6;
constexpr uint32_t kNumDoms = 7;
constexpr uint8_t kDomCompute = 1u << kDomIdxCompute;
constexpr uint8_t kDomGfxShader = 1u << kDomIdxGfxShader;
constexpr uint8_t kDomVertexInput = 1u << kDomIdxVertexInput;
constexpr uint8_t kDomAttachment = 1u << kDomIdxAttachment;
constexpr uint8_t kDomIndirect = 1u << kDomIdxIndirect;
constexpr uint8_t kDomTransfer = 1u << kDomIdxTransfer;
constexpr uint8_t kDomClear = 1u << kDomIdxClear;
constexpr uint8_t kDomAll =
    kDomCompute | kDomGfxShader | kDomVertexInput | kDomAttachment | kDomIndirect | kDomTransfer | kDomClear;
// Writable consumer domains that can hazard (WAR) against an earlier DRAW_INDIRECT read. Excludes read-only
// kDomVertexInput and kDomIndirect so owed WAR never blocks disjoint ExecuteIndirect elision.
constexpr uint8_t kDomIndirectWar = kDomCompute | kDomGfxShader | kDomAttachment | kDomTransfer | kDomClear;

struct ConsumerInfo {
    uint8_t domains = 0;
    bool compute_only_dispatch = false;
    bool force_full = false;
    bool keep_indirect_clear = false;
    bool defer_barrier = false;
    bool is_segment_end = false;
};

struct BarrierBufferRanges {
    BackingSpan spans[16];
    uint8_t count = 0;

    bool add(const BackingSpan& span) noexcept {
        if (span.is_global() || span.empty_range())
            return false;
        if (span.domain != kBackingDomainNormal) {
            for (uint8_t i = 0; i < count; ++i)
                if (spans[i].domain == span.domain)
                    return true;
            if (count == std::size(spans))
                return false;
            spans[count++] = span;
            return true;
        }
        for (uint8_t i = 0; i < count; ++i) {
            BackingSpan& existing = spans[i];
            if (existing.domain == kBackingDomainNormal && existing.backing_id == span.backing_id &&
                existing.offset <= span.end_offset() && span.offset <= existing.end_offset()) {
                const uint64_t end = std::max(existing.end_offset(), span.end_offset());
                existing.offset = std::min(existing.offset, span.offset);
                existing.size = end - existing.offset;
                return true;
            }
        }
        if (count == std::size(spans))
            return false;
        spans[count++] = span;
        return true;
    }

    bool overlaps(const BackingSpan& span) const noexcept {
        return std::any_of(spans, spans + count, [&](const BackingSpan& s) { return s.overlaps(span); });
    }

    void copy_from(const BarrierBufferRanges& o) noexcept {
        count = o.count;
        if (count)
            std::memcpy(spans, o.spans, size_t(count) * sizeof(BackingSpan));
    }
};

// Fixed-capacity merged set of 64-bit guest virtual address ranges [lo, hi) for zero-allocation compute UAV tracking.
// Comparisons live in guest-VA space (never host VkDeviceAddress) so multi-import / CpuHeap / placed views of the same
// guest range always alias cleanly; arena_alias, VideoOnly, and span-import ranges are rejected up front.
struct GuestVaRanges {
    struct Range {
        uint64_t lo;
        uint64_t hi;
    };
    Range ranges[32];
    uint8_t count = 0;

    bool add(uint64_t lo, uint64_t bytes) noexcept {
        if (!lo || !bytes || bytes > UINT64_MAX - lo)
            return false;
        uint64_t nlo = lo;
        uint64_t nhi = lo + bytes;
        uint8_t dst = 0;
        for (uint8_t i = 0; i < count; ++i) {
            if (ranges[i].lo <= nhi && nlo <= ranges[i].hi) {
                nlo = std::min(nlo, ranges[i].lo);
                nhi = std::max(nhi, ranges[i].hi);
            } else {
                ranges[dst++] = ranges[i];
            }
        }
        if (dst == std::size(ranges))
            return false;
        ranges[dst++] = {nlo, nhi};
        count = dst;
        return true;
    }

    bool merge_from(const GuestVaRanges& o) noexcept {
        for (uint8_t i = 0; i < o.count; ++i)
            if (!add(o.ranges[i].lo, o.ranges[i].hi - o.ranges[i].lo))
                return false;
        return true;
    }

    bool overlaps_any(const GuestVaRanges& o) const noexcept {
        for (uint8_t i = 0; i < count; ++i)
            for (uint8_t j = 0; j < o.count; ++j)
                if (ranges[i].lo < o.ranges[j].hi && o.ranges[j].lo < ranges[i].hi)
                    return true;
        return false;
    }

    void reset() noexcept { count = 0; }

    void copy_from(const GuestVaRanges& o) noexcept {
        count = o.count;
        if (count)
            std::memcpy(ranges, o.ranges, size_t(count) * sizeof(Range));
    }
};

// Per-Close() GPU-written guest address ranges (copies, image->buffer transfers, WriteDword/WriteQword/WriteTimestamp,
// query resolves, copy-back, RT post-build) that survive forget_copies() across barriers so Close-time CPU CBV reads
// reject any buffer modified earlier in the same command list.
struct SameClWriteRanges {
    GuestVaRanges inline_ranges{};
    std::vector<std::pair<uint64_t, uint64_t>> extra_ranges;

    void reset() noexcept {
        inline_ranges.reset();
        extra_ranges.clear();
    }

    void add(uint64_t lo, uint64_t bytes) {
        if (!lo || !bytes || bytes > UINT64_MAX - lo)
            return;
        if (!inline_ranges.add(lo, bytes))
            extra_ranges.emplace_back(lo, lo + bytes);
    }

    bool overlaps(uint64_t lo, uint64_t hi) const noexcept {
        for (uint8_t i = 0; i < inline_ranges.count; ++i)
            if (inline_ranges.ranges[i].lo < hi && lo < inline_ranges.ranges[i].hi)
                return true;
        for (const auto& [rlo, rhi] : extra_ranges)
            if (rlo < hi && lo < rhi)
                return true;
        return false;
    }
};

struct BarrierImageSet {
    const Image* images[48];
    uint8_t count = 0;

    bool add(const Image* img) noexcept {
        if (!img)
            return false;
        for (uint8_t i = 0; i < count; ++i)
            if (images[i] == img)
                return true;
        if (count == std::size(images))
            return false;
        images[count++] = img;
        return true;
    }

    bool merge_from(const BarrierImageSet& o) noexcept {
        for (uint8_t i = 0; i < o.count; ++i)
            if (!add(o.images[i]))
                return false;
        return true;
    }

    bool overlaps_any(const BarrierImageSet& o) const noexcept {
        for (uint8_t i = 0; i < count; ++i)
            for (uint8_t j = 0; j < o.count; ++j)
                if (images[i] == o.images[j] || images_may_alias(images[i], o.images[j]))
                    return true;
        return false;
    }

    void reset() noexcept { count = 0; }

    void copy_from(const BarrierImageSet& o) noexcept {
        count = o.count;
        if (count)
            std::memcpy(images, o.images, size_t(count) * sizeof(const Image*));
    }
};

enum class UavElisionReject : uint8_t {
    None = 0,
    Unb,
    Dir,
    Gs,
    NonRc,
    Buf,
    Img,
    Ovf,
};

struct DispatchAccessSet {
    static constexpr uint32_t kMaxWitnesses = 64;
    bool closed_world = false;
    bool reads_any_buffer = false;
    bool reads_any_image = false;
    UavElisionReject reject_reason = UavElisionReject::None;
    GuestVaRanges read_ranges;
    GuestVaRanges write_ranges;
    BarrierImageSet read_images;
    BarrierImageSet write_images;
    DescriptorHeapStore::RecordingImageWitness witnesses[kMaxWitnesses]{};
    uint8_t witness_count = 0;

    void reset() noexcept {
        closed_world = false;
        reads_any_buffer = false;
        reads_any_image = false;
        reject_reason = UavElisionReject::None;
        read_ranges.reset();
        write_ranges.reset();
        read_images.reset();
        write_images.reset();
        witness_count = 0;
    }

    bool add_witness(const DescriptorHeapStore::RecordingImageWitness& w) noexcept {
        for (uint8_t i = 0; i < witness_count; ++i) {
            if (witnesses[i].guest_slot_va == w.guest_slot_va) {
                return std::memcmp(witnesses[i].expected_words, w.expected_words, sizeof w.expected_words) == 0 &&
                       witnesses[i].expected_heap_index == w.expected_heap_index &&
                       witnesses[i].expected_slot_gen == w.expected_slot_gen;
            }
        }
        if (witness_count == kMaxWitnesses)
            return false;
        witnesses[witness_count++] = w;
        return true;
    }
};

struct PendingBarrier {
    bool pending = false;
    bool force_full = false;
    bool has_uav = false;
    bool has_wildcard_uav = false;
    bool has_legacy_transition = false;
    bool has_enhanced_buffer = false;
    bool has_enhanced_texture = false;
    bool has_enhanced_global = false;
    bool has_generic = false;
    bool has_image_barrier = false;
    bool has_alias_handoff = false;
    bool legacy_src_has_rt = false;
    bool indirect_affected = false;
    bool enh_src_has_indirect = false;
    bool enh_had_split = false;
    bool enh_had_unknown_range = false;
    bool enh_had_access_match = false;
    bool buf_span_overflow = false;
    uint8_t dst_domains = 0;
    BarrierBufferRanges buffers;
    VkPipelineStageFlags2 legacy_src_stage = 0;
    VkAccessFlags2 legacy_src_access = 0;
    VkPipelineStageFlags2 legacy_dst_stage = 0;
    VkAccessFlags2 legacy_dst_access = 0;

    bool add_buf_span(const BackingSpan& span) noexcept {
        if (buffers.add(span))
            return true;
        indirect_affected = true;
        buf_span_overflow = true;
        return false;
    }

    void reset() noexcept {
        pending = false;
        force_full = false;
        has_uav = false;
        has_wildcard_uav = false;
        has_legacy_transition = false;
        has_enhanced_buffer = false;
        has_enhanced_texture = false;
        has_enhanced_global = false;
        has_generic = false;
        has_image_barrier = false;
        has_alias_handoff = false;
        legacy_src_has_rt = false;
        indirect_affected = false;
        enh_src_has_indirect = false;
        enh_had_split = false;
        enh_had_unknown_range = false;
        enh_had_access_match = false;
        buf_span_overflow = false;
        buffers.count = 0;
        legacy_src_stage = 0;
        legacy_src_access = 0;
        legacy_dst_stage = 0;
        legacy_dst_access = 0;
    }
};

enum class FullBarrierCause : uint8_t {
    AliasDiscard,
    Unclass,
    Global,
    Close,
};

struct PendingHandoffImage {
    Image* image = nullptr;
    VkImageMemoryBarrier2 barrier{};
    bool full_image = false;
    bool zero_fill = false; // cleared to zero right after its layout transition (discard_needs_zero_fill)
};

struct DiscardedAtt {
    const Image* image = nullptr;
    uint16_t base_mip = 0;
    uint16_t mip_count = 0;
    uint16_t base_layer = 0;
    uint16_t layer_count = 0;
    uint8_t aspects = 0;
};

// Stage 3E-3A: Single-argument ExecuteIndirect signature decoded once per record and passed through family
// selection, consumer classification, barrier overlap checks, mesh coalescing, and final encoding.
struct DecodedIndirect {
    const CmdExecuteIndirect* cmd;
    uint32_t arg_type;
    uint32_t stride;
    bool valid_single_arg;

    bool is_compute() const noexcept { return valid_single_arg && (arg_type == 2u || arg_type == 0x69u); }
    bool is_mesh() const noexcept { return valid_single_arg && arg_type == 10u; }
    bool is_draw() const noexcept { return valid_single_arg && (arg_type == 0u || arg_type == 1u); }
    bool is_known_single() const noexcept { return is_compute() || is_mesh() || is_draw(); }
};

// Stage 3E-3A: Validated physical spans resolved during barrier overlap or mesh coalescing and handed directly to
// the indirect encoder for the same consumer decision (avoiding a second GpuMemory::resolve + note_address_view).
struct PreResolvedIndirectSpans {
    memory::GpuSpan arg;
    uint64_t arg_va;
    uint64_t arg_bytes;
    bool arg_announced;
    memory::GpuSpan cnt;
    uint64_t cnt_va;
    bool cnt_announced;

    void clear() noexcept {
        arg.buffer = VK_NULL_HANDLE;
        cnt.buffer = VK_NULL_HANDLE;
    }

    const memory::GpuSpan* match_arg(uint64_t va, uint64_t bytes) const noexcept {
        if (arg.buffer && arg_va == va && arg_bytes >= bytes && arg.bytes >= bytes &&
            (arg_announced || arg.row == memory::Row::Shared || arg.row == memory::Row::CpuHeap))
            return &arg;
        return nullptr;
    }

    const memory::GpuSpan* match_cnt(uint64_t va, uint64_t bytes) const noexcept {
        if (cnt.buffer && cnt_va == va && bytes == 4u && cnt.bytes >= 4u &&
            (cnt_announced || cnt.row == memory::Row::Shared || cnt.row == memory::Row::CpuHeap))
            return &cnt;
        return nullptr;
    }
};

// Buffer-marker tracking for VK_AMD_buffer_marker hazard ordering (same-cell WAW or CopyBufferRegion interaction).
struct MarkerLoc {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
};

// What the copies since the last barrier read and wrote (buffer byte ranges; images whole).
struct CopyTouch {
    uint64_t object, lo, hi; // VkBuffer or VkImage; [lo, hi) bytes, or everything for an image
    bool write;
};

struct DiscardedDepthSubresource {
    Image* depth = nullptr;
    uint8_t aspects = 0;
    uint16_t base_mip = 0;
    uint16_t mip_count = 0;
    uint16_t base_layer = 0;
    uint16_t layer_count = 0;
};

struct UavWord7CacheEntry {
    const uint32_t* word7;
    uint32_t index;
    uint64_t seg_gen;
};

// Cached non-video span anchored at the requested VA (only for Shared / CpuHeap rows).
struct SpanCache {
    memory::GpuSpan span{};
    uint64_t va = 0;
    bool non_aliased = false;
};

struct InvWrittenRange {
    uint64_t lo = 0;
    uint64_t hi = 0;
    uint8_t prod_mask = 0;
};

struct PendingClear {
    ImageView* view = nullptr;
    VkClearValue value{};
    bool is_dsv = false;
    bool clear_depth = false;
    bool clear_stencil = false;
};

constexpr VkPipelineStageFlags2 kGraphicsShaderStages =
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

// D3D12 Enhanced Barriers bitmasks (GDK 2026.10 d3d12_xs.h).
constexpr uint32_t kEnhSyncSplit = 0x80000000u;
static_assert(kEnhSyncSplit == kBarrierSyncSplit);
constexpr uint32_t kEnhSyncKnown = 0x0180FFFFu;
constexpr uint32_t kEnhSyncIndirect = 0x1u | 0x2u | 0x800u; // SYNC_ALL | SYNC_DRAW | SYNC_EXECUTE_INDIRECT
constexpr uint32_t kEnhAccessNoAccess = 0x80000000u;
constexpr uint32_t kEnhAccessIndirect = 0x200u; // ACCESS_INDIRECT_ARGUMENT / PREDICATION
constexpr uint32_t kEnhAccessKnown = 0x0001FFFFu | kEnhAccessNoAccess;
// Strictly read-only D3D12_BARRIER_ACCESS bits (excludes ACCESS_COMMON = 0 and all write accesses).
constexpr uint32_t kEnhAccessReadOnly =
    0x1u | 0x2u | 0x4u | 0x40u | 0x80u | 0x200u | 0x800u | 0x2000u | 0x4000u | 0x10000u;

// With VK_KHR_unified_image_layouts (all images permanently in GENERAL) and per-domain owed producer / deferred
// indirect-range tracking, a non-aliased, non-discard, non-split Enhanced Barrier with:
//   (1) SyncBefore == SYNC_NONE (acquire: no prior access in this command list),
//   (2) SyncAfter == SYNC_NONE && (AccessAfter == NO_ACCESS || AccessAfter == 0) (release/retire: DX12 forbids
//       subsequent accesses in the same ExecuteCommandLists scope, and cross-list/segment consumers start with
//       seg_entry_owed_ = kDomAll), or
//   (3) strictly read->read accesses (outside an active ExecuteIndirect WAR chain)
// requires no Vulkan pipeline barrier.
constexpr bool is_enh_barrier_noop(uint32_t sb, uint32_t sa, uint32_t ab, uint32_t aa,
                                   bool indirect_war_active) noexcept {
    if (sb == 0u && (ab == 0u || ab == kEnhAccessNoAccess))
        return true;
    if (sa == 0u && (aa == 0u || aa == kEnhAccessNoAccess))
        return true;
    if (ab != 0u && (ab & ~kEnhAccessReadOnly) == 0u && aa != 0u && (aa & ~kEnhAccessReadOnly) == 0u &&
        !(indirect_war_active && (sb & kEnhSyncIndirect) != 0u))
        return true;
    return false;
}

// Whether a non-split, non-unknown EnhancedBuffer barrier with `after_may_indirect == true` must bypass
// `is_enh_barrier_noop` so it can publish an earlier write in this segment to a subsequent ExecuteIndirect:
//   - Strictly read->read transitions (`ab` and `aa` non-zero subsets of `kEnhAccessReadOnly`, `sb != 0 && sa != 0`)
//     can only form the second leg of a 2-step write->read->indirect chain when a prior write barrier is still pending
//     in `pb_` or deferred `kDomIndirect` (`deferred_indirect_prods != 0`).
//   - Acquire transitions (`sb == 0 && (ab == 0 || ab == NO_ACCESS)`) can pair with a previously noop-dropped
//     `-> SYNC_NONE/NO_ACCESS` release in the same segment, so keep them whenever `pb_pending`,
//     `deferred_indirect_prods != 0`, or `unbarriered_prods != 0` (cross-segment writes are already covered by
//     `seg_entry_owed_ & kDomIndirect`).
//   - Write->indirect transitions always return true (and `is_enh_barrier_noop` is already false for them).
constexpr bool enh_barrier_keep_for_deferred_indirect(uint32_t sb, uint32_t sa, uint32_t ab, uint32_t aa,
                                                      bool after_may_indirect, bool pb_pending,
                                                      uint8_t deferred_indirect_prods,
                                                      uint8_t unbarriered_prods) noexcept {
    if (!after_may_indirect)
        return false;
    const bool strict_read_to_read = sb != 0u && sa != 0u && ab != 0u && (ab & ~kEnhAccessReadOnly) == 0u && aa != 0u &&
                                     (aa & ~kEnhAccessReadOnly) == 0u;
    if (strict_read_to_read)
        return pb_pending || deferred_indirect_prods != 0u;
    if (sb == 0u && (ab == 0u || ab == kEnhAccessNoAccess))
        return pb_pending || deferred_indirect_prods != 0u || unbarriered_prods != 0u;
    return true;
}

// Maps a non-split D3D12_BARRIER_SYNC `SyncAfter` bitmask (plus `AccessAfter`) to the orthogonal consumer domain
// bitmask (kDom*). Returns 0 for SYNC_NONE and kDomAll for SYNC_ALL or any unrecognized/video sync bit.
constexpr uint8_t map_enh_sync_to_domains(uint32_t sync, uint32_t access) noexcept {
    if (sync == 0u)
        return 0u;
    if ((sync & (0x1u | 0x700000u)) != 0u || (sync & ~kEnhSyncKnown) != 0u)
        return kDomAll;
    uint8_t doms = 0u;
    if (sync & 0x2u) { // SYNC_DRAW
        doms |= kDomGfxShader | kDomVertexInput | kDomAttachment | kDomClear;
        if (access == 0u || (access & (kEnhAccessIndirect | kEnhAccessNoAccess)) != 0u)
            doms |= kDomIndirect;
    }
    if (sync & 0x4u) // SYNC_INDEX_INPUT
        doms |= kDomVertexInput;
    if (sync & 0x8u) // SYNC_VERTEX_SHADING
        doms |= kDomGfxShader | kDomVertexInput;
    if (sync & 0x10u) // SYNC_PIXEL_SHADING
        doms |= kDomGfxShader;
    if (sync & (0x20u | 0x40u)) // SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET
        doms |= kDomAttachment | kDomClear;
    if (sync & 0x80u) // SYNC_COMPUTE_SHADING
        doms |= kDomCompute;
    if (sync & (0x100u | 0x1000u | 0x2000u)) // SYNC_RAYTRACING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING
        doms |= kDomCompute | kDomGfxShader;
    if (sync & 0x200u) // SYNC_COPY
        doms |= kDomTransfer;
    if (sync & 0x400u) // SYNC_RESOLVE
        doms |= kDomTransfer | kDomAttachment;
    if (sync & 0x800u) // SYNC_EXECUTE_INDIRECT / PREDICATION
        doms |= kDomIndirect;
    if (sync & (0x4000u | 0x800000u | 0x1000000u)) // EMIT_RT_POSTBUILD | BUILD_RT_AS | COPY_RT_AS
        doms |= kDomCompute | kDomTransfer;
    if (sync & 0x8000u) // SYNC_CLEAR_UNORDERED_ACCESS_VIEW
        doms |= kDomCompute | kDomTransfer | kDomClear;
    return doms;
}

constexpr VkPipelineStageFlags2 kGfxOnlyStages =
    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr VkAccessFlags2 kGfxOnlyAccess =
    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

void sanitize_for_queue(VkPipelineStageFlags2& stage, VkAccessFlags2& access, bool compute_family) noexcept;
void producers_to_src(uint8_t prods, bool compute_family, VkPipelineStageFlags2& out_stage,
                      VkAccessFlags2& out_access) noexcept;
void seg_entry_src(bool compute_family, bool native_rt, bool native_rt_maint1, VkPipelineStageFlags2& out_stage,
                   VkAccessFlags2& out_access) noexcept;
void consumer_to_dst(const ConsumerInfo& ci, bool compute_family, bool native_rt, VkPipelineStageFlags2& out_stage,
                     VkAccessFlags2& out_access) noexcept;
bool map_d3d12_state(uint32_t state, bool is_src, bool compute_family, bool native_rt, VkPipelineStageFlags2& out_stage,
                     VkAccessFlags2& out_access) noexcept;

} // namespace host::gfx::xlat_detail
