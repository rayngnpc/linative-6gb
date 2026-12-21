#pragma once

// State behind the native binding ABI's host writer (vk_native_slots.cpp; contract: native_binding_abi.h): the
// persistent arena-window UBOs for transient CBVs, the arena-wide SSBO for transient root SRV/UAV views, the
// resource-heap-words SSBO per shader-visible CBV/SRV/UAV heap (set 3 binding 4), and the telemetry that answers
// design 6 unknown 1 (peak live views per partition and per-frame view creation) in one coordinator run.
//
// Ownership: a buffer, typed or exact-CBV view a slot names is a NativeBufferView from the shared view cache, pinned
// (NativeBufferView::native_pin, one extra reference, set under the view cache's lock in acquire_native_buffer_view
// so an unmap cannot slip between acquisition and pin) so capacity pressure never recycles an index a live descriptor
// may name; the pin goes when the view's backing is unmapped (evict_buffer_views_in_index), and the index is reused
// only after the GPU has completed every submission made before that (retire_buffer_view; the descriptor turns null
// only when reclaimed). Pins in the SSBO partition are capped at half of its persistent capacity, so
// v1's LRU-recycled direct views always have ample room without latching pressure. A persistent root view is also
// retained by each recording that
// pushes its index. Transient (FrameArena) raw/structured views, CBVs and root views name the persistent arena SSBO
// or arena-window UBOs, which live as long as the arena's device range. A heap-words SSBO (NativeHeapWords) is
// refcounted: its heap's map entry holds one reference and every recording that pushed its index another, so a heap
// released or replaced while recorded work still names the index keeps its descriptor until that work completes.

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace host::gfx {
class NativeHeapWords;
}

namespace host::gfx::vk_detail {

struct NativeSlotCounters {
    static constexpr size_t kHotStripes = 16;
    struct alignas(64) HotStripe {
        std::atomic<uint64_t> buffer_slots{0};       // buffer SRV/UAV slots written with native words
        std::atomic<uint64_t> arena_buffer_slots{0}; // raw/structured slots served by the arena SSBO (no descriptor)
        std::atomic<uint64_t> cbv_window_slots{0};   // CBV slots served by an arena window
        std::atomic<uint64_t> root_views{0};         // root views resolved for native-v1 pipelines
    };
    HotStripe hot[kHotStripes];

    static size_t hot_stripe_index() noexcept {
        static std::atomic<uint32_t> next_stripe{0};
        static thread_local uint32_t my_stripe =
            next_stripe.fetch_add(1u, std::memory_order_relaxed) & uint32_t(kHotStripes - 1u);
        return my_stripe;
    }

    std::atomic<uint64_t> cbv_exact_slots{0};     // CBV slots served by an exact UBO
    std::atomic<uint64_t> cbv_exact_fallbacks{0}; // arena CBVs too large for their window (exact UBO instead)
    std::atomic<uint64_t> as_slots{0};
    // A slot that needed a view and got index 0 (gpu.native_slot_view_missing).
    std::atomic<uint64_t> view_missing{0};
    std::atomic<uint64_t> views_created{0};       // distinct views made for slots or root views (descriptor writes)
    std::atomic<uint64_t> frame_views_created{0}; // since the last present
    std::atomic<uint64_t> max_frame_views_created{0};
    std::atomic<uint64_t> frames{0};
    std::atomic<uint64_t> windows_made{0};
    std::atomic<uint64_t> heap_words_made{0};
    std::atomic<uint64_t> pin_budget_refusals{0}; // SSBO views not pinned: the v1 reserve would have been taken
};

struct FrameArenaFastSnapshot {
    uint64_t guest_lo = 0;
    uint64_t guest_hi = 0;
    uint64_t dev_lo = 0;
    uint64_t dev_hi = 0;
    // Optional separate WB Range E suffix mapping (Direct Live ReBAR): [suffix_guest_lo, suffix_guest_hi) maps
    // linearly onto [suffix_dev_lo, suffix_dev_lo + (suffix_guest_hi - suffix_guest_lo)) inside [dev_lo, dev_hi).
    uint64_t suffix_guest_lo = 0;
    uint64_t suffix_guest_hi = 0;
    uint64_t suffix_dev_lo = 0;
    uint32_t arena_ssbo_idx = 0;
    uint32_t window_count = 0;
};

struct alignas(64) FrameArenaFastCache {
    // Monotonic even generation bumped by +2 lock-free via GpuMemory's FrameArenaChangedFn hook whenever FrameArena
    // placement, suffix carving, teardown, or test overrides mutate the arena bounds.
    std::atomic<uint64_t> layout_gen{2};
    // Seqlock published under NativeSlotState::mutex: odd while refreshing; even == layout_gen => valid & current.
    std::atomic<uint64_t> cache_seq{0};
    std::atomic<uint64_t> guest_lo{0};
    std::atomic<uint64_t> guest_hi{0};
    std::atomic<uint64_t> dev_lo{0};
    std::atomic<uint64_t> dev_hi{0};
    std::atomic<uint64_t> suffix_guest_lo{0};
    std::atomic<uint64_t> suffix_guest_hi{0};
    std::atomic<uint64_t> suffix_dev_lo{0};
    std::atomic<uint32_t> arena_ssbo_idx{0};
    std::atomic<uint32_t> window_count{0};
};

struct NativeSlotState {
    std::mutex mutex; // window / arena SSBO creation and the heap-words map
    // CBV arena windows over FrameArena's device range (native_abi::place_cbv_in_window); 0: not made yet.
    uint64_t arena_lo = 0, arena_hi = 0;
    uint32_t window_count = 0;
    std::unique_ptr<std::atomic<uint32_t>[]> windows;
    std::atomic<uint32_t> arena_ssbo{0}; // one SSBO over the whole arena (transient root SRV/UAV views)
    std::atomic<bool> arena_checked{false};
    FrameArenaFastCache fa_cache;
    // By the heap's game address (cpu_start): the map's reference to each heap's words SSBO.
    std::unordered_map<uint64_t, NativeHeapWords*> heap_words;
    uint64_t tlas_buffer_address = 0;
    // Live native pins on SSBO-partition views (budgeted against the v1 reserve).
    std::atomic<uint32_t> ssbo_pins{0};
    std::atomic<bool> stats_logged{false}; // [native-slots] printed (stop / watchdog summary)
    NativeSlotCounters counters;
};

} // namespace host::gfx::vk_detail
