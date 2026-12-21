#pragma once

// Host-side VRAM layout planner for RAGE's pooled render targets and buffers.
//
// Two pooled items with disjoint declared [first_phase, last_phase] lifetimes may share bytes in
// the same Vulkan memory-type group, using real Vulkan VkMemoryRequirements (size, alignment,
// memoryTypeBits, requiresDedicatedAllocation) and respecting VkPhysicalDeviceLimits::bufferImageGranularity
// for mixed buffer+image groups and 4 KiB RangeTable congruence for pooled buffers.

#include <cstdint>
#include <span>
#include <vector>

namespace host::gfx {

struct RtPlanInput {
    uint64_t id = 0;
    bool is_buffer = false;
    bool has_lifetime = false;
    uint32_t first_phase = 0;
    uint32_t last_phase = 0;
    uint64_t size = 0;
    uint64_t alignment = 1;
    uint32_t memory_type_bits = 0;
    bool requires_dedicated = false;
    bool no_share = false; // perf-frametime M3: never shares bytes (alive during async work: GFX_RT_POOL_ASYNC_EXCLUDE)
};

struct RtPlanPlacement {
    size_t input_index = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t group_index = UINT32_MAX; // UINT32_MAX when dedicated
    bool dedicated = false;
    bool shares_memory = false; // true iff another target in the same group overlaps this memory range
    std::vector<size_t> alias_input_indices;
};

struct RtPlanGroup {
    uint32_t group_index = 0;
    uint32_t memory_type_bits = 0;
    bool has_buffers = false;
    uint64_t planned_bytes = 0;
    uint64_t chromatic_peak_bytes = 0;
    uint32_t peak_phase = 0;
    uint64_t logical_sum_bytes = 0;
    const char* strategy = "";
    std::vector<size_t> input_indices;
};

struct RtPlanResult {
    std::vector<RtPlanGroup> groups;
    std::vector<RtPlanPlacement> placements; // 1:1 indexed with inputs
    uint64_t total_planned_bytes = 0;
    uint64_t aliased_heap_bytes = 0;
    uint64_t dedicated_bytes = 0;
    uint64_t logical_sum_bytes = 0;
    uint64_t chromatic_lower_bound_bytes = 0;
    uint32_t dedicated_count = 0;
    uint32_t aliased_image_count = 0;
    uint32_t non_aliased_image_count = 0;
    uint64_t total_shared_pairs = 0;
};

inline constexpr uint64_t rt_plan_align_up(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1)
        return value;
    const uint64_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

inline constexpr uint64_t rt_plan_align_down(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1)
        return value;
    return value - (value % alignment);
}

// Vulkan 1.4 Memory Aliasing overlap test respecting bufferImageGranularity between linear
// (buffer) and non-linear (optimal image) resources.
inline constexpr bool rt_plan_ranges_conflict(uint64_t off_a, uint64_t size_a, bool is_buf_a, uint64_t off_b,
                                              uint64_t size_b, bool is_buf_b,
                                              uint64_t buffer_image_granularity) noexcept {
    if (size_a == 0 || size_b == 0)
        return false;
    uint64_t a0 = off_a;
    uint64_t a1 = off_a + size_a;
    uint64_t b0 = off_b;
    uint64_t b1 = off_b + size_b;
    if (is_buf_a != is_buf_b && buffer_image_granularity > 1) {
        a0 = rt_plan_align_down(a0, buffer_image_granularity);
        a1 = rt_plan_align_up(a1, buffer_image_granularity);
        b0 = rt_plan_align_down(b0, buffer_image_granularity);
        b1 = rt_plan_align_up(b1, buffer_image_granularity);
    }
    return a0 < b1 && b0 < a1;
}

// Ray tracing pool overlap (GFX_RT_POOL_BACKWARD_WINDOWS): "1" on, "0" off, "auto" decides by the card's
// device-local heap. It costs about 300 MB at 3440x1440, and 12 GB cards are already short of video memory, so Auto
// is on from 15 GiB: a 16 GB card's heap reports a little under 16 GiB (some is reserved), a 12 GB card's at most
// 12 GiB. Unset or anything else keeps the old meaning (off); the runner passes "auto" by default.
inline constexpr uint64_t kRtPoolOverlapAutoMinHeapBytes = 15ull << 30;

inline constexpr bool rt_pool_overlap_auto(const char* v) noexcept {
    return v && v[0] == 'a' && v[1] == 'u' && v[2] == 't' && v[3] == 'o' && v[4] == '\0';
}

inline constexpr bool rt_pool_overlap_enabled(const char* v, uint64_t device_heap_bytes) noexcept {
    if (rt_pool_overlap_auto(v))
        return device_heap_bytes >= kRtPoolOverlapAutoMinHeapBytes;
    return v && v[0] == '1';
}

inline constexpr uint64_t kRtPlanRangeTableAlign =
    4096u; // Design 5.13: pooled buffers publish to RangeTable (4 KiB congruence)

struct RtPlanPhaseRange {
    uint32_t first = 0;
    uint32_t last = 0;
};

// Describes a secondary frame-graph schedule (e.g. pause, UI, or loading frames) where scene
// phases before `entry_phase` are skipped while `active_ranges` continue executing repeatedly.
// Any target produced before `entry_phase` and still live at `entry_phase`
// (`first_phase < entry_phase && last_phase >= entry_phase`) retains its last full-frame contents
// across repeated executions of the sub-schedule and therefore cannot share memory with any target
// whose declared lifetime overlaps `active_ranges`.
//
// With `carried_keep_contents`, a carried target keeps its bytes across every frame, not only the repeated
// sub-schedule ones, and shares memory with no other item. The title draws into such a target only where its content
// changed: the title's 3840x2160 interface target [0x85..0xbf] is blended into at 0xbb on frames where a faded-out HUD
// element is not drawn again, and so it read the [1..2] compute targets that shared its first bytes (the Radeon
// bottom-centre tile, run WZuvcR). Lifetimes in phases describe one frame; they cannot say this.
struct RtPlanSubSchedule {
    uint32_t entry_phase = 0;
    std::span<const RtPlanPhaseRange> active_ranges{};
    bool carried_keep_contents = false;
};

// the title's secondary UI/pause/loading schedule (verified via CRenderPhaseMgr_SetScenePhasesEnabled 0x1427e5980,
// CRenderer_CreateRenderPhases 0x141d87ef0, CHud_ExecuteDrawList 0x140fdaae0, PostFX_Draw 0x1417bd7f0 and
// CRenderer_DrawSessionLoading 0x144fd1b20). When scene phases (+0x760 == 1) are suspended, non-scene phases keep
// executing repeatedly:
//   [0x13..0x14] CRenderPhaseDlHash085DBB73_Draw (0x140986af0)
//   [0x20..0x21] CRenderPhaseComputeTasks_Draw (0x140c02540)
//   [0x22..0x23] CRenderPhaseDlHash3FD11B34_Draw (0x1409ad250)
//   [0x87..max]  PostFX_Draw (0x1417bd7f0 via CHud/SessionLoading) + CHud + FinalDisplay
// Targets carried from scene phases into PostFX (first < 0x87 && last >= 0x87: gbuf0/1/2/optional and the interface
// target) keep their contents across repeated pause frames, and the interface target across ordinary frames too.
inline constexpr RtPlanPhaseRange kTitleViPauseActiveRanges[] = {
    {0x13u, 0x14u},
    {0x20u, 0x23u},
    {0x87u, UINT32_MAX},
};
inline constexpr RtPlanSubSchedule kTitleViSubSchedules[] = {
    {0x87u, kTitleViPauseActiveRanges, /*carried_keep_contents=*/true},
};

// Describes an async-compute overlap window where work executing in `[async_first, async_last]` on a compute
// queue is intended to overlap graphics work on the universal queue through `overlap_last`. Any target live
// during `[async_first, async_last]` must not share memory with any target active during `[overlap_first, overlap_last]`,
// preventing artificial planner-induced cross-queue memory aliasing between async compute and concurrent graphics.
struct RtPlanAsyncOverlapWindow {
    uint32_t async_first = 0;
    uint32_t async_last = 0;
    uint32_t overlap_last = 0;
    // UINT32_MAX means the old forward-only window. Never narrow that window. (perf-frametime: the backward windows
    // GFX_RT_POOL_BACKWARD_WINDOWS adds set it to the first universal-queue phase the async work can overlap.)
    uint32_t overlap_first = UINT32_MAX;
};

// The diagnosis switch VkBackendConfig::diag.rt_pool_no_alias: every input loses its lifetime, so plan_rt_pool places
// each one alone (a dedicated placement) and no two share bytes.
inline void rt_plan_no_sharing(std::span<RtPlanInput> inputs) noexcept {
    for (RtPlanInput& in : inputs)
        in.has_lifetime = false;
}

// A part of the pool for the switch above, to bisect which item's sharing does harm (VkxStartConfig::rt_pool_isolate):
// bits 0..3 the kind, 4..15 `lo`, 16..27 `hi` (both inclusive), 28..31 the tag 0xA. A word without the tag selects the
// whole pool, as before the filter existed.
enum class RtPlanIsolateKind : uint8_t { All = 0, Index = 1, Phase = 2, Buffers = 3, Images = 4 };
struct RtPlanIsolate {
    RtPlanIsolateKind kind = RtPlanIsolateKind::All;
    uint32_t lo = 0, hi = 0;
    static constexpr uint32_t kTag = 0xAu;
    static constexpr RtPlanIsolate decode(uint32_t word) noexcept {
        if ((word >> 28) != kTag || (word & 0xfu) > 4u)
            return {};
        return {RtPlanIsolateKind(word & 0xfu), (word >> 4) & 0xfffu, (word >> 16) & 0xfffu};
    }
    static constexpr uint32_t encode(RtPlanIsolateKind kind, uint32_t lo, uint32_t hi) noexcept {
        return kTag << 28 | (hi & 0xfffu) << 16 | (lo & 0xfffu) << 4 | uint32_t(kind);
    }
    // Index: the item's position in the plan (registration order, as the isolate log numbers it). Phase: items whose
    // declared lifetime meets [lo..hi] (an item without one has no shared bytes anyway).
    constexpr bool selects(size_t index, const RtPlanInput& in) const noexcept {
        switch (kind) {
        case RtPlanIsolateKind::All: return true;
        case RtPlanIsolateKind::Index: return index >= lo && index <= hi;
        case RtPlanIsolateKind::Phase: return in.has_lifetime && in.first_phase <= hi && lo <= in.last_phase;
        case RtPlanIsolateKind::Buffers: return in.is_buffer;
        case RtPlanIsolateKind::Images: return !in.is_buffer;
        }
        return false;
    }
};

// The switch for the selected items only: they lose their lifetimes. Returns how many it selected.
inline size_t rt_plan_no_sharing(std::span<RtPlanInput> inputs, const RtPlanIsolate& filter) noexcept {
    size_t n = 0;
    for (size_t i = 0; i < inputs.size(); ++i)
        if (filter.selects(i, inputs[i])) {
            inputs[i].has_lifetime = false;
            ++n;
        }
    return n;
}

// A run of plan items (registration order) that keep their own memory, applied only when the anchors find the
// same items there: each anchor names an image's index and its declared phases, which do not depend on the
// render size. the title 1.0.2.1's pool 0: the Radeon bottom-centre tile needs two pairs broken, one with a member
// among the PostFX/HUD downsample levels at 166..195 and one among the scene targets at 200..206 (bisect runs
// HLnAuy, apRhJ8 and ga2bT0 removed it; 0..165, 166..189, 190..200 and 200..207 did not). The harmful reads go
// through descriptor-heap indices the pool checker cannot see. Cost: at most the run's bytes (282 MiB at 4K).
// Applied on AMD devices only (rt_registry.cpp): the pairs follow the card's memory sizes.
struct RtPlanAnchor {
    uint32_t index, first_phase, last_phase;
};
struct RtPlanKeepApart {
    uint32_t lo, hi;
    std::span<const RtPlanAnchor> anchors;
};
inline constexpr RtPlanAnchor kTitleViTileAnchors[] = {
    {166, 184, 184}, // #1913 1920x1080 at 4K
    {187, 152, 164}, // #1845 3840x2160 at 4K
    {200, 40, 86},   // #1532 2560x1440 at 4K
    {204, 68, 69},   // #1617 1024x1024
    {206, 70, 70},   // #1645 80x45 at 4K
};
inline constexpr RtPlanKeepApart kTitleViKeepApart{166, 207, kTitleViTileAnchors};

// Whether `inputs` holds the run's anchors, at their own indices or all moved by the same shift (up to
// kRtPlanKeepApartMaxShift either way: targets registered before the run, added or dropped by other changes, move every
// index; the declared phases do not). If so the run's items, moved by that shift, lose their lifetimes (share nothing).
// Returns the number of items taken and sets `shift`, or 0 with `why` set when no single shift matches every anchor.
inline constexpr int kRtPlanKeepApartMaxShift = 64;

inline bool rt_plan_anchor_at(std::span<const RtPlanInput> inputs, const RtPlanAnchor& a, long index) noexcept {
    return index >= 0 && size_t(index) < inputs.size() && !inputs[size_t(index)].is_buffer &&
           inputs[size_t(index)].has_lifetime && inputs[size_t(index)].first_phase == a.first_phase &&
           inputs[size_t(index)].last_phase == a.last_phase;
}

// The nearest index holding an image with the anchor's phases (searching kRtPlanKeepApartMaxShift either way), or -1:
// for the log when no shift fits.
inline long rt_plan_find_anchor(std::span<const RtPlanInput> inputs, const RtPlanAnchor& a) noexcept {
    for (int d = 0; d <= kRtPlanKeepApartMaxShift; ++d) {
        if (rt_plan_anchor_at(inputs, a, long(a.index) + d))
            return long(a.index) + d;
        if (d && rt_plan_anchor_at(inputs, a, long(a.index) - d))
            return long(a.index) - d;
    }
    return -1;
}

inline size_t rt_plan_keep_apart(std::span<RtPlanInput> inputs, const RtPlanKeepApart& run, const char** why = nullptr,
                                 int* shift = nullptr) noexcept {
    const std::span<const RtPlanInput> view(inputs.data(), inputs.size());
    for (int d = 0; d <= kRtPlanKeepApartMaxShift; ++d) {
        for (const int s : {d, -d}) {
            if (d == 0 && s != 0)
                continue;
            bool all = true;
            for (const RtPlanAnchor& a : run.anchors)
                all = all && rt_plan_anchor_at(view, a, long(a.index) + s);
            if (!all)
                continue;
            if (long(run.lo) + s < 0)
                continue;
            size_t n = 0;
            for (long i = long(run.lo) + s; i <= long(run.hi) + s && size_t(i) < inputs.size(); ++i) {
                inputs[size_t(i)].has_lifetime = false;
                ++n;
            }
            if (shift)
                *shift = s;
            return n;
        }
    }
    if (why)
        *why = run.anchors.empty() || run.anchors.back().index >= inputs.size() + kRtPlanKeepApartMaxShift
                   ? "fewer items"
                   : "no shift matches every anchor";
    return 0;
}

// Pool 0's PostFX images whose lifetime starts at phase 0x94 (17 images, about 18.8 MiB at 720p, among them bloom
// and exposure targets alive [0x94..0xA4] and [0x94..0x95]) keep state from one frame to the next, outside the
// single-frame interval the plan sees. Sharing their memory with other targets lost that state: 8x8 black tiles on an
// RTX 3080 (from a player's RTX 3080 patch). Matched by first phase, not registration index, so it holds at every
// resolution.
inline constexpr uint32_t kTitleViCrossFramePostFxFirstPhase = 0x94u;

// Marks every image whose declared lifetime starts at `first_phase` no_share (dedicated memory, its lifetime kept for
// the rest of the plan). Returns how many were marked; `bytes` (optional) gets their total size.
inline size_t rt_plan_no_share_first_phase(std::span<RtPlanInput> inputs, uint32_t first_phase,
                                           uint64_t* bytes = nullptr) noexcept {
    size_t n = 0;
    uint64_t total = 0;
    for (RtPlanInput& in : inputs) {
        if (!in.is_buffer && in.has_lifetime && in.first_phase == first_phase) {
            in.no_share = true;
            total += in.size;
            ++n;
        }
    }
    if (bytes)
        *bytes = total;
    return n;
}

// Plans non-sparse aliased placement for all committed targets in one pool commit.
// `device_local_type_mask` restricts memory-type group merging so a group never loses all
// DEVICE_LOCAL memory types when individual targets support one.
// `sub_schedules` supplies any secondary frame-graph schedules whose carried-in targets must not
// alias with targets active in those schedules.
// `async_windows` supplies async-compute / graphics overlap windows whose targets must not alias.
RtPlanResult plan_rt_pool(std::span<const RtPlanInput> inputs, uint64_t buffer_image_granularity = 1,
                          uint32_t device_local_type_mask = 0xFFFFFFFFu,
                          std::span<const RtPlanSubSchedule> sub_schedules = {},
                          std::span<const RtPlanAsyncOverlapWindow> async_windows = {});

// Independently verifies every placement invariant: alignment (including 4 KiB RangeTable
// congruence for buffers), group bounds, `shares_memory` set on both items of every overlapping
// pair, and that every pair with conflicting planned byte ranges (including bufferImageGranularity
// separation) has disjoint declared lifetimes across the primary frame, all `sub_schedules`, and `async_windows`.
bool verify_rt_pool_plan(std::span<const RtPlanInput> inputs, const RtPlanResult& plan,
                         uint64_t buffer_image_granularity, const char** out_reason = nullptr,
                         std::span<const RtPlanSubSchedule> sub_schedules = {},
                         std::span<const RtPlanAsyncOverlapWindow> async_windows = {}) noexcept;

// The base plan with some sharing taken away and nothing else changed: every pair that shares bytes in `base` but
// may not under `sub_schedules` and `extra_windows` loses its smaller member (on a tie, the later input) to a
// dedicated placement. Every other input keeps its group and offset, so the result's sharing is a subset of
// base's (rt_plan_sharing_subset). `out_moved`: how many inputs left sharing.
RtPlanResult rt_plan_remove_sharing(std::span<const RtPlanInput> inputs, const RtPlanResult& base,
                                    std::span<const RtPlanSubSchedule> sub_schedules,
                                    std::span<const RtPlanAsyncOverlapWindow> extra_windows,
                                    size_t* out_moved = nullptr);

// Whether every pair sharing bytes in `plan` also shares in `base`, and every input `plan` keeps in a group sits at
// base's group and offset.
bool rt_plan_sharing_subset(const RtPlanResult& base, const RtPlanResult& plan) noexcept;

} // namespace host::gfx
