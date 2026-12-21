#include "gfx/memory/game_budgets.h"

#include "diag/diag.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace host::gfx::memory {

namespace {

constexpr uint64_t kPageBytes = 64ull << 10;

constexpr uint64_t align_down_64k(uint64_t v) noexcept {
    return v & ~(kPageBytes - 1);
}

// The whole physical pool counts against XMem before live VRAM feedback starts. Leave 7 GiB
// for other title allocations on every card, but never shrink below the loading-safe minimum.
constexpr uint64_t fit_boot_pool(uint64_t pool, uint64_t title_budget_bytes) noexcept {
    constexpr uint64_t reserve = 7ull << 30;
    if (title_budget_bytes <= (11ull << 30))
        return kSeriesSBudgets.page_pool;
    return std::max(kSeriesSBudgets.page_pool, align_down_64k(std::min(pool, title_budget_bytes - reserve)));
}

// The function's stores, in its order (offsets from its start, read at 0x1424796ed..0x142479746): each is
// REX, 89 (register) or C7 (imm32), a rip-relative ModRM, then the displacement.
enum Store : int {
    kTrimAndBink,         // slot 1 (0x1498d26e8) = trim_and_bink (explicit trim-group & Bink texture requests)
    kInlineTextures,      // slot 5 (0x1498d2708) = inline_and_uv_deferred (inline & telescopic-sight texture groups)
    kTiledUiDeps,         // slot 6 (0x1498d2710) = 8 MiB (tiled UI deps, placement IDs 42/44)
    kMain,                // slot 0 (0x1498d26e0) = main (main texture groups & shared dictionaries)
    kPlacement33Mode0,    // slot 3 (0x1498d26f8) = 80 MiB (placement ID 33, group mode 0)
    kViewportLightMode1,  // slot 4 (0x1498d2700) = 100 MiB (viewport light texture groups, placement ID 34, mode 1)
    kDeferredUvTextures,  // slot 7 (0x1498d2718) = inline_and_uv_deferred (deferred UV-space textures)
    kScriptTextures,      // slot 8 (0x1498d2720) = 1 MiB (script-owned texture requests & placement ID 40)
    kPagePool,            // mem_page_pool_budget (0x149c3e060) = page_pool
    kUnmappedDefault,     // slot 9 (0x1498d2728) = 0 (default for unmapped placement IDs; active mask threshold)
    kPagePoolPeak,        // mem_page_pool_peak (0x1475ddb98) = 0
    kRenderDepsAndModels, // slot 2 (0x1498d26f0) = render_deps_and_models (render deps, wetness, placement IDs 31/32)
    kStores
};
constexpr uint32_t kOffsets[kStores] = {0x5d, 0x64, 0x6b, 0x76, 0x7d, 0x88, 0x8f, 0x96, 0xa1, 0xa8, 0xaf, 0xb6};

struct AtomicBudgets {
    std::atomic<uint64_t> page_pool{kSeriesSBudgets.page_pool};
    std::atomic<uint64_t> main{kSeriesSBudgets.main};
    std::atomic<uint64_t> trim_and_bink{kSeriesSBudgets.trim_and_bink};
    std::atomic<uint64_t> render_deps_and_models{kSeriesSBudgets.render_deps_and_models};
    std::atomic<uint64_t> inline_and_uv_deferred{kSeriesSBudgets.inline_and_uv_deferred};

    void store(const GameBudgets& b) noexcept {
        page_pool.store(b.page_pool, std::memory_order_release);
        main.store(b.main, std::memory_order_release);
        trim_and_bink.store(b.trim_and_bink, std::memory_order_release);
        render_deps_and_models.store(b.render_deps_and_models, std::memory_order_release);
        inline_and_uv_deferred.store(b.inline_and_uv_deferred, std::memory_order_release);
    }
    GameBudgets load() const noexcept {
        return {
            page_pool.load(std::memory_order_acquire),
            main.load(std::memory_order_acquire),
            trim_and_bink.load(std::memory_order_acquire),
            render_deps_and_models.load(std::memory_order_acquire),
            inline_and_uv_deferred.load(std::memory_order_acquire),
        };
    }
};

using GuestVoidFn = void(__attribute__((ms_abi)) *)();
using GuestU32Fn = void(__attribute__((ms_abi)) *)(uint32_t);
using GuestU8Fn = void(__attribute__((ms_abi)) *)(uint8_t);

struct BoundUpdateBoundary {
    GuestVoidFn reap_pending = nullptr;
    const uint32_t* published_pool_counts = nullptr;
    GuestVoidFn update_groups = nullptr;
    GuestVoidFn lock = nullptr;
    GuestVoidFn evict_over_budget = nullptr;
    GuestU32Fn build_request_batch = nullptr;
    GuestVoidFn unlock = nullptr;
    GuestVoidFn rotate_lanes = nullptr;
    GuestU8Fn process = nullptr;
};

AtomicBudgets g_budgets;
// Stable boot Category 2 input for model admission (0x1401d8570 / 0x140432f30 -> 0x1403db330), decoupled from live
// VRAM mip cuts written to g_StreamingCategoryBudgets[2].
std::atomic<uint64_t> g_model_admission_budget{kSeriesSBudgets.render_deps_and_models};
uint64_t* g_targets[kStores] = {};
// Slot 10 (0x1498d2730, g_StreamingCategoryBudgets[10]): reserve-ramp floor read solely by
// strStreamingBudgets_UpdateReserveRamp (0x143e44701).
uint64_t* g_reserve_ramp_floor_target = nullptr;
std::atomic<const uint64_t*> g_used_ptr{nullptr};
std::atomic<bool> g_applied{false};

std::mutex g_publish_mu;
GameBudgets g_pending_budgets{};
std::atomic<bool> g_has_pending_update{false};
std::atomic<bool> g_update_boundary_bound{false};
BoundUpdateBoundary g_update_boundary{};

void write_live_targets_locked(const GameBudgets& b) noexcept {
    const uint64_t new_floor = reserve_ramp_floor_for_pool(b.page_pool);
    const uint64_t old_pool = std::atomic_ref<uint64_t>(*g_targets[kPagePool]).load(std::memory_order_acquire);
    const bool shrinking = b.page_pool < old_pool;
    // Monotonic invariant: mem_page_pool_budget >= g_StreamingCategoryBudgets[10] at every instant so
    // strStreamingBudgets_UpdateReserveRamp's unsigned (page_pool - slot10) never underflows.
    if (shrinking && g_reserve_ramp_floor_target)
        std::atomic_ref<uint64_t>(*g_reserve_ramp_floor_target).store(new_floor, std::memory_order_release);

    std::atomic_ref<uint64_t>(*g_targets[kPagePool]).store(b.page_pool, std::memory_order_release);
    std::atomic_ref<uint64_t>(*g_targets[kMain]).store(b.main, std::memory_order_release);
    std::atomic_ref<uint64_t>(*g_targets[kTrimAndBink]).store(b.trim_and_bink, std::memory_order_release);
    std::atomic_ref<uint64_t>(*g_targets[kRenderDepsAndModels])
        .store(b.render_deps_and_models, std::memory_order_release);
    std::atomic_ref<uint64_t>(*g_targets[kInlineTextures]).store(b.inline_and_uv_deferred, std::memory_order_release);
    std::atomic_ref<uint64_t>(*g_targets[kDeferredUvTextures])
        .store(b.inline_and_uv_deferred, std::memory_order_release);

    if (!shrinking && g_reserve_ramp_floor_target)
        std::atomic_ref<uint64_t>(*g_reserve_ramp_floor_target).store(new_floor, std::memory_order_release);
}

__attribute__((ms_abi)) void entry() {
    const GameBudgets b = g_budgets.load();
    // grcDevice_Init skips the physical pool entirely for zero bytes (0x1419f51a4). Stop before installing that state.
    if (!b.page_pool)
        DIAG_STOP(memory_budgets_zero_pool, EXIT_FAILURE, "page_pool=0");
    g_model_admission_budget.store(b.render_deps_and_models, std::memory_order_release);
    const uint64_t values[kStores] = {
        b.trim_and_bink,
        b.inline_and_uv_deferred,
        0x800000,
        b.main,
        0x5000000,
        0x6400000,
        b.inline_and_uv_deferred,
        0x100000,
        b.page_pool,
        0,
        0,
        b.render_deps_and_models,
    };
    {
        std::lock_guard lk(g_publish_mu);
        for (int i = 0; i < kStores; ++i)
            std::atomic_ref<uint64_t>(*g_targets[i]).store(values[i], std::memory_order_release);
        if (g_reserve_ramp_floor_target) {
            std::atomic_ref<uint64_t>(*g_reserve_ramp_floor_target)
                .store(reserve_ramp_floor_for_pool(b.page_pool), std::memory_order_release);
        }
        g_has_pending_update.store(false, std::memory_order_release);
    }
    g_applied.store(true, std::memory_order_release);
}

__attribute__((ms_abi)) uint64_t model_ceiling_entry() {
    return g_model_admission_budget.load(std::memory_order_acquire);
}

__attribute__((ms_abi)) void update_boundary_entry(uint32_t drain) {
    g_update_boundary.reap_pending();
    if (__atomic_load_n(g_update_boundary.published_pool_counts, __ATOMIC_ACQUIRE) == 0) {
        (void)game_budgets_flush_live_updates_at_boundary();
        return;
    }
    g_update_boundary.update_groups();
    g_update_boundary.lock();
    (void)game_budgets_flush_live_updates_at_boundary();
    g_update_boundary.evict_over_budget();
    g_update_boundary.build_request_batch(drain);
    if ((drain & 0xffu) != 0)
        g_update_boundary.process(1);
    g_update_boundary.unlock();
    g_update_boundary.rotate_lanes();
}

uint64_t lerp_64k(uint64_t lo, uint64_t hi, uint64_t num, uint64_t den) noexcept {
    if (num == 0 || hi <= lo)
        return lo;
    if (num >= den)
        return hi;
    const uint64_t delta = static_cast<uint64_t>((__uint128_t(hi - lo) * num) / den);
    return std::clamp(align_down_64k(lo + delta), lo, hi);
}

} // namespace

uint64_t reserve_ramp_floor_for_pool(uint64_t page_pool) noexcept {
    const uint64_t pool = align_down_64k(page_pool);
    if (pool == 0)
        return 0;
    const uint64_t max_reserve = std::min<uint64_t>(kMaxEvictionReserveBytes, align_down_64k(pool / 8));
    return pool > max_reserve ? (pool - max_reserve) : 0;
}

GameBudgets scale_category_budgets(uint64_t page_pool, uint64_t floor_squeeze_trim_bytes) noexcept {
    const uint64_t pool = align_down_64k(page_pool);
    GameBudgets out{};
    out.page_pool = pool;
    auto apply_squeeze_trim = [&](GameBudgets& b) noexcept {
        if (floor_squeeze_trim_bytes == 0)
            return;
        // Trim texture category budgets proportionally (bounded by safe floors) so RAGE's texture streamer sheds top
        // mips smoothly under floor squeeze and relaxes smoothly across the floor without single-step category jumps.
        constexpr uint64_t kMinMainBytes = 512ull << 20;
        constexpr uint64_t kMinTrimBinkBytes = 48ull << 20;
        constexpr uint64_t kMinRenderDepsBytes = 64ull << 20;
        const uint64_t cap_main = kSeriesSBudgets.main - kMinMainBytes;
        const uint64_t cap_bink = kSeriesSBudgets.trim_and_bink - kMinTrimBinkBytes;
        const uint64_t cap_deps = kSeriesSBudgets.render_deps_and_models - kMinRenderDepsBytes;
        const uint64_t total_cap = cap_main + cap_bink + cap_deps;
        const uint64_t trim =
            std::min<uint64_t>(floor_squeeze_trim_bytes, DynamicBudgetController::kMaxSqueezeTrimBytes);
        const uint64_t d_main = align_down_64k(static_cast<uint64_t>((__uint128_t(cap_main) * trim) / total_cap));
        const uint64_t d_bink = align_down_64k(static_cast<uint64_t>((__uint128_t(cap_bink) * trim) / total_cap));
        const uint64_t d_deps = align_down_64k(static_cast<uint64_t>((__uint128_t(cap_deps) * trim) / total_cap));
        b.main = b.main > kMinMainBytes + d_main ? (b.main - d_main) : kMinMainBytes;
        b.trim_and_bink = b.trim_and_bink > kMinTrimBinkBytes + d_bink ? (b.trim_and_bink - d_bink) : kMinTrimBinkBytes;
        b.render_deps_and_models = b.render_deps_and_models > kMinRenderDepsBytes + d_deps
                                       ? (b.render_deps_and_models - d_deps)
                                       : kMinRenderDepsBytes;
    };
    if (pool <= kSeriesSBudgets.page_pool) {
        out.main = kSeriesSBudgets.main;
        out.trim_and_bink = kSeriesSBudgets.trim_and_bink;
        out.render_deps_and_models = kSeriesSBudgets.render_deps_and_models;
        out.inline_and_uv_deferred = kSeriesSBudgets.inline_and_uv_deferred;
        apply_squeeze_trim(out);
        return out;
    }
    if (pool >= kSeriesXBudgets.page_pool) {
        const uint64_t scaled_main = align_down_64k(
            static_cast<uint64_t>((__uint128_t(kSeriesXBudgets.main) * pool) / kSeriesXBudgets.page_pool));
        out.main = std::max(kSeriesXBudgets.main, scaled_main);
        out.trim_and_bink = kSeriesXBudgets.trim_and_bink;
        out.render_deps_and_models = kSeriesXBudgets.render_deps_and_models;
        out.inline_and_uv_deferred = kSeriesXBudgets.inline_and_uv_deferred;
        apply_squeeze_trim(out);
        return out;
    }
    const uint64_t num = pool - kSeriesSBudgets.page_pool;
    const uint64_t den = kSeriesXBudgets.page_pool - kSeriesSBudgets.page_pool;
    out.main = lerp_64k(kSeriesSBudgets.main, kSeriesXBudgets.main, num, den);
    out.trim_and_bink = lerp_64k(kSeriesSBudgets.trim_and_bink, kSeriesXBudgets.trim_and_bink, num, den);
    out.render_deps_and_models =
        lerp_64k(kSeriesSBudgets.render_deps_and_models, kSeriesXBudgets.render_deps_and_models, num, den);
    out.inline_and_uv_deferred =
        lerp_64k(kSeriesSBudgets.inline_and_uv_deferred, kSeriesXBudgets.inline_and_uv_deferred, num, den);
    apply_squeeze_trim(out);
    return out;
}

CardBudgets static_budgets_for_card(uint64_t budget_bytes, uint64_t extra_fixed_bytes,
                                    uint64_t title_budget_bytes) noexcept {
    constexpr uint64_t fixed = kFixedCardBytes + kCardMarginBytes;
    constexpr uint64_t page = kPageBytes;
    const uint64_t available = budget_bytes - std::min(budget_bytes, fixed);
    const uint64_t left = available - std::min(available, extra_fixed_bytes);
    // Budget 9/8 of a physical page for each guest page. Divide first to round down without overflow.
    // In static card mode only the page pool changes (category budgets stay at Series S, matching ab02a7a5).
    const uint64_t pool = left / (page / 8 * 9) * page;
    GameBudgets budgets = kSeriesSBudgets;
    budgets.page_pool = fit_boot_pool(std::min(pool, kSeriesXBudgets.page_pool), title_budget_bytes);
    return {budgets, 0, budget_bytes, pool, budgets.page_pool > kSeriesSBudgets.page_pool};
}

CardBudgets boot_budgets_for_card(uint64_t total_vram_bytes, uint64_t boot_budget_bytes,
                                  uint64_t title_budget_bytes) noexcept {
    const uint64_t vram = total_vram_bytes ? total_vram_bytes : boot_budget_bytes;
    uint64_t card_pool = kSeriesSBudgets.page_pool;
    if (vram >= (20ull << 30))
        card_pool = 10ull << 30;
    else if (vram >= (10ull << 30))
        card_pool = kSeriesXBudgets.page_pool;
    const uint64_t boot_pool = fit_boot_pool(card_pool, title_budget_bytes);
    const GameBudgets budgets = scale_category_budgets(boot_pool);
    return {budgets, total_vram_bytes, boot_budget_bytes, boot_pool, boot_pool > kSeriesSBudgets.page_pool};
}

void DynamicBudgetController::configure(uint64_t boot_pool_bytes, bool enable) noexcept {
    const uint64_t aligned = align_down_64k(boot_pool_bytes);
    enabled_ = enable && aligned > 0;
    has_last_step_ = false;
    has_last_tighten_ = false;
    has_ratio_ = false;
    has_gpu_ratio_ = false;
    has_smoothed_ = false;
    has_smoothed_op1_ = false;
    ramping_tighten_ = false;
    ramping_expand_ = false;
    has_partial_expand_since_ = false;
    ramp_state_ = RampState::Idle;
    boot_pool_bytes_ = aligned;
    current_pool_bytes_ = aligned;
    min_pool_bytes_ = aligned;
    max_pool_bytes_ = aligned;
    last_step_ns_ = 0;
    last_tighten_ns_ = 0;
    partial_expand_since_ns_ = 0;
    live_updates_ = 0;
    tighten_steps_ = 0;
    expand_steps_ = 0;
    tighten_ramps_ = 0;
    expand_ramps_ = 0;
    floor_squeezed_bytes_ = 0;
    squeeze_trim_bytes_ = 0;
    live_op1_bytes_ = 0;
    vram_per_guest_byte_ = 1.0;
    vram_per_gpu_mapped_byte_ = 1.0;
    smoothed_budget_ = 0.0;
    smoothed_non_streaming_ = 0.0;
    smoothed_op1_ = 0.0;
    for (auto& b : expand_buckets_)
        b = {};
}

DynamicBudgetStats DynamicBudgetController::stats() const noexcept {
    return {
        enabled_,
        boot_pool_bytes_,
        current_pool_bytes_,
        min_pool_bytes_,
        max_pool_bytes_,
        live_updates_,
        tighten_steps_,
        expand_steps_,
        tighten_ramps_,
        expand_ramps_,
        floor_squeezed_bytes_,
        squeeze_trim_bytes_,
        vram_per_guest_byte_,
        vram_per_gpu_mapped_byte_,
        live_op1_bytes_,
        has_gpu_ratio_,
    };
}

std::optional<GameBudgets> DynamicBudgetController::step(const LiveVramSample& sample, uint64_t now_ns) noexcept {
    if (!enabled_ || boot_pool_bytes_ == 0 || sample.heap_budget == 0)
        return std::nullopt;

    uint64_t dt_ns = kStepIntervalNs;
    if (has_last_step_) {
        if (now_ns > last_step_ns_) {
            dt_ns = now_ns - last_step_ns_;
            if (dt_ns < kStepIntervalNs && sample.paged_bytes == 0)
                return std::nullopt;
        } else {
            if (sample.paged_bytes == 0)
                return std::nullopt;
            dt_ns = kStepIntervalNs;
        }
    }
    has_last_step_ = true;
    last_step_ns_ = now_ns;
    const uint64_t clamped_dt_ns = std::clamp<uint64_t>(dt_ns, kStepIntervalNs, 1'000'000'000ull);

    const uint64_t effective_usage = std::max(sample.heap_usage, sample.card_bytes) + sample.reserved_bytes;
    const uint64_t non_streaming_vram =
        effective_usage > sample.streaming_vram ? (effective_usage - sample.streaming_vram) : 0;

    const uint64_t active_streaming_vram = sample.streaming_vram > sample.reclaimable_streaming_vram
                                               ? (sample.streaming_vram - sample.reclaimable_streaming_vram)
                                               : 0;
    if (sample.guest_used_bytes >= (512ull << 20) && active_streaming_vram >= (256ull << 20)) {
        const double instant_ratio =
            std::clamp(static_cast<double>(active_streaming_vram) / static_cast<double>(sample.guest_used_bytes),
                       kMinVramPerGuestByte, kMaxVramPerGuestByte);
        // Seed on the first qualifying sample (avoiding a 3 s warm-up transient from 1.0 that could spuriously
        // tighten at startup when true ratio < 1.0), then apply a slow EMA (~3.3 s time constant at 100 ms cadence).
        if (!has_ratio_) {
            vram_per_guest_byte_ = instant_ratio;
            has_ratio_ = true;
        } else {
            vram_per_guest_byte_ = std::clamp(0.97 * vram_per_guest_byte_ + 0.03 * instant_ratio, kMinVramPerGuestByte,
                                              kMaxVramPerGuestByte);
        }
    }

    // Decouple CPU-only op=1 pages (0 VRAM cost) from GPU-mapped op=0/op=2 pages whenever live GPU-mapped bytes are
    // provided: use directly measured sample.live_op1_bytes (never guest_used_bytes - gpu_mapped_bytes, which
    // conflates pending guest GPU reservations with CPU-only occupancy) and track vram_per_gpu_mapped_byte_.
    const uint64_t effective_op1_bytes = sample.live_op1_bytes;
    if (sample.gpu_mapped_bytes > 0) {
        live_op1_bytes_ = effective_op1_bytes;
        if (!has_smoothed_op1_) {
            smoothed_op1_ = static_cast<double>(effective_op1_bytes);
            has_smoothed_op1_ = true;
        } else {
            smoothed_op1_ = 0.90 * smoothed_op1_ + 0.10 * static_cast<double>(effective_op1_bytes);
        }
        if (sample.gpu_mapped_bytes >= (256ull << 20) && active_streaming_vram >= (256ull << 20)) {
            const double instant_gpu_ratio =
                std::clamp(static_cast<double>(active_streaming_vram) / static_cast<double>(sample.gpu_mapped_bytes),
                           kMinVramPerGpuByte, kMaxVramPerGpuByte);
            if (!has_gpu_ratio_) {
                vram_per_gpu_mapped_byte_ = instant_gpu_ratio;
                has_gpu_ratio_ = true;
            } else {
                vram_per_gpu_mapped_byte_ = std::clamp(0.97 * vram_per_gpu_mapped_byte_ + 0.03 * instant_gpu_ratio,
                                                       kMinVramPerGpuByte, kMaxVramPerGpuByte);
            }
        }
    }

    const bool over_budget = effective_usage > sample.heap_budget;
    const bool active_pressure = sample.paged_bytes > 0 || over_budget || sample.under_pressure;
    const uint64_t floor_pool = std::min(boot_pool_bytes_, pressure_floor_bytes());

    // Smooth transient 100 ms desktop/RT jitter when not under acute pressure so single-sample dips do not cause
    // tighten/expand oscillation (RAGE evicting and re-detiling streamed textures). Under active pressure (paged,
    // over budget, or Tier 1 pressure), evaluate directly from the instantaneous sample with zero lag while still
    // updating the EMA normally so a single-sample transient pressure spike does not linger and over-tighten after
    // pressure clears.
    if (!has_smoothed_) {
        smoothed_budget_ = static_cast<double>(sample.heap_budget);
        smoothed_non_streaming_ = static_cast<double>(non_streaming_vram);
        has_smoothed_ = true;
    } else {
        smoothed_budget_ = 0.90 * smoothed_budget_ + 0.10 * static_cast<double>(sample.heap_budget);
        smoothed_non_streaming_ = 0.90 * smoothed_non_streaming_ + 0.10 * static_cast<double>(non_streaming_vram);
    }

    const uint64_t eval_budget = active_pressure ? sample.heap_budget : static_cast<uint64_t>(smoothed_budget_);
    const uint64_t eval_non_streaming =
        active_pressure ? non_streaming_vram : static_cast<uint64_t>(smoothed_non_streaming_);
    const uint64_t target_margin = std::clamp<uint64_t>(eval_budget / 16, kMinMarginBytes, kMaxMarginBytes);
    const uint64_t streaming_vram_allowance =
        eval_budget > (eval_non_streaming + target_margin) ? (eval_budget - eval_non_streaming - target_margin) : 0;

    uint64_t raw_desired = 0;
    if (has_gpu_ratio_ && sample.gpu_mapped_bytes > 0) {
        const uint64_t eval_op1 = active_pressure ? effective_op1_bytes : static_cast<uint64_t>(smoothed_op1_);
        const uint64_t allowed_gpu =
            static_cast<uint64_t>(static_cast<double>(streaming_vram_allowance) / vram_per_gpu_mapped_byte_);
        const uint64_t sum = (eval_op1 <= UINT64_MAX - allowed_gpu) ? (eval_op1 + allowed_gpu) : UINT64_MAX;
        raw_desired = align_down_64k(sum);
    } else {
        raw_desired =
            align_down_64k(static_cast<uint64_t>(static_cast<double>(streaming_vram_allowance) / vram_per_guest_byte_));
    }
    // Do not proactively tighten the guest streaming pool below its current/boot size on the menu screen or during
    // early loading before real streaming occupancy (>= 512 MiB) and ratio telemetry are established; under active
    // pressure (driver paging, over-budget, or low headroom), tighten immediately as usual.
    const bool ratio_established = sample.gpu_mapped_bytes > 0 ? has_gpu_ratio_ : (has_gpu_ratio_ || has_ratio_);
    const bool defer_startup_tighten =
        !active_pressure && (!ratio_established || sample.guest_used_bytes < (512ull << 20));
    uint64_t desired_pool = std::clamp(raw_desired, floor_pool, boot_pool_bytes_);
    if (defer_startup_tighten) {
        desired_pool = std::max(desired_pool, current_pool_bytes_);
        floor_squeezed_bytes_ = 0;
    } else {
        floor_squeezed_bytes_ = (raw_desired < floor_pool) ? (floor_pool - raw_desired) : 0;
    }

    // Track the sliding 10 s minimum desired pool (10 x 1 s buckets) so brief desktop-VRAM recovery dips do not
    // trigger premature partial non-ceiling expansions that immediately re-tighten.
    const uint64_t bucket_sec = now_ns / 1'000'000'000ull;
    ExpandBucket& cur_bucket = expand_buckets_[bucket_sec % kExpandWindowBuckets];
    if (!cur_bucket.valid || cur_bucket.sec != bucket_sec)
        cur_bucket = {bucket_sec, desired_pool, true};
    else
        cur_bucket.min_desired = std::min(cur_bucket.min_desired, desired_pool);
    uint64_t window_min_desired = desired_pool;
    for (const ExpandBucket& b : expand_buckets_) {
        if (b.valid && bucket_sec >= b.sec && (bucket_sec - b.sec) < kExpandWindowBuckets)
            window_min_desired = std::min(window_min_desired, b.min_desired);
    }

    if (active_pressure || desired_pool <= current_pool_bytes_ ||
        (desired_pool < boot_pool_bytes_ && desired_pool - current_pool_bytes_ < kExpandDeadbandBytes)) {
        has_partial_expand_since_ = false;
    } else if (desired_pool < boot_pool_bytes_ && !has_partial_expand_since_) {
        has_partial_expand_since_ = true;
        partial_expand_since_ns_ = now_ns;
    }

    auto try_relax_squeeze_trim = [&]() -> std::optional<GameBudgets> {
        if (active_pressure || squeeze_trim_bytes_ == 0)
            return std::nullopt;
        if (has_last_tighten_ && now_ns < last_tighten_ns_ + kRecoveryCooldownNs)
            return std::nullopt;
        const uint64_t target_trim =
            (current_pool_bytes_ == floor_pool)
                ? align_down_64k(std::min<uint64_t>(floor_squeezed_bytes_, kMaxSqueezeTrimBytes))
                : 0ull;
        if (target_trim >= squeeze_trim_bytes_)
            return std::nullopt;
        const uint64_t excess = squeeze_trim_bytes_ - target_trim;
        if (excess < kSqueezeTrimStepBytes && target_trim != 0)
            return std::nullopt;
        const uint64_t max_step = std::max<uint64_t>(
            kPageBytes, align_down_64k(static_cast<uint64_t>(
                            (__uint128_t(kSqueezeRelaxRateBytesPerSec) * clamped_dt_ns) / 1'000'000'000ull)));
        const uint64_t next_trim =
            squeeze_trim_bytes_ > max_step ? std::max(target_trim, squeeze_trim_bytes_ - max_step) : target_trim;
        if (next_trim >= squeeze_trim_bytes_)
            return std::nullopt;
        squeeze_trim_bytes_ = next_trim;
        ++live_updates_;
        return scale_category_budgets(current_pool_bytes_, squeeze_trim_bytes_);
    };

    if (desired_pool < current_pool_bytes_) {
        ramping_expand_ = false;
        const uint64_t delta = current_pool_bytes_ - desired_pool;
        if (!active_pressure) {
            if (!ramping_tighten_) {
                if (delta < kDeadbandBytes) {
                    ramp_state_ = RampState::Idle;
                    return try_relax_squeeze_trim();
                }
                ramping_tighten_ = true;
            } else if (delta <= kSettleMarginBytes) {
                ramping_tighten_ = false;
                ramp_state_ = RampState::Idle;
                return try_relax_squeeze_trim();
            }
        } else {
            ramping_tighten_ = false;
        }

        const uint64_t tighten_rate = active_pressure ? kPressureTightenRateBytesPerSec : kTightenRateBytesPerSec;
        const uint64_t max_drop = std::max<uint64_t>(
            kPageBytes,
            align_down_64k(static_cast<uint64_t>((__uint128_t(tighten_rate) * clamped_dt_ns) / 1'000'000'000ull)));
        uint64_t next_pool =
            current_pool_bytes_ > max_drop ? std::max(desired_pool, current_pool_bytes_ - max_drop) : desired_pool;
        if (sample.paged_bytes > 0) {
            const uint64_t guest_target = sample.guest_used_bytes > kPagedStepUnderUsedBytes
                                              ? align_down_64k(sample.guest_used_bytes - kPagedStepUnderUsedBytes)
                                              : 0;
            const uint64_t immediate =
                std::clamp(std::max(desired_pool, guest_target), floor_pool, current_pool_bytes_);
            next_pool = std::min(next_pool, immediate);
        }
        next_pool = std::clamp(align_down_64k(next_pool), floor_pool, boot_pool_bytes_);
        if (next_pool <= desired_pool + kSettleMarginBytes)
            ramping_tighten_ = false;
        if (next_pool == current_pool_bytes_) {
            ramp_state_ = RampState::Idle;
            return try_relax_squeeze_trim();
        }
        has_last_tighten_ = true;
        last_tighten_ns_ = now_ns;
        current_pool_bytes_ = next_pool;
        min_pool_bytes_ = std::min(min_pool_bytes_, next_pool);
        if (ramp_state_ != RampState::Tightening) {
            ++tighten_ramps_;
            ramp_state_ = RampState::Tightening;
        }
        ++live_updates_;
        ++tighten_steps_;
        return scale_category_budgets(next_pool, squeeze_trim_bytes_);
    }

    if (desired_pool > current_pool_bytes_) {
        ramping_tighten_ = false;
        if (active_pressure) {
            ramping_expand_ = false;
            ramp_state_ = RampState::Idle;
            has_last_tighten_ = true;
            last_tighten_ns_ = now_ns;
            return std::nullopt;
        }
        const bool partial_expand = desired_pool < boot_pool_bytes_;
        const uint64_t expand_target = partial_expand ? std::min(desired_pool, window_min_desired) : desired_pool;
        if (expand_target <= current_pool_bytes_) {
            ramping_expand_ = false;
            ramp_state_ = RampState::Idle;
            return try_relax_squeeze_trim();
        }
        const uint64_t delta = expand_target - current_pool_bytes_;
        if (!ramping_expand_) {
            if (partial_expand && delta < kExpandDeadbandBytes) {
                ramp_state_ = RampState::Idle;
                return try_relax_squeeze_trim();
            }
        } else if (partial_expand && delta <= kSettleMarginBytes) {
            ramping_expand_ = false;
            ramp_state_ = RampState::Idle;
            return try_relax_squeeze_trim();
        }
        if (partial_expand) {
            if (!ramping_expand_ &&
                ((has_last_tighten_ && now_ns < last_tighten_ns_ + kExpandWindowNs) || !has_partial_expand_since_ ||
                 now_ns < partial_expand_since_ns_ + kExpandWindowNs)) {
                ramp_state_ = RampState::Idle;
                return try_relax_squeeze_trim();
            }
        } else if (has_last_tighten_ && now_ns < last_tighten_ns_ + kRecoveryCooldownNs) {
            ramp_state_ = RampState::Idle;
            return std::nullopt;
        }
        ramping_expand_ = true;

        const uint64_t max_grow = std::max<uint64_t>(
            kPageBytes, align_down_64k(static_cast<uint64_t>((__uint128_t(kExpandRateBytesPerSec) * clamped_dt_ns) /
                                                             1'000'000'000ull)));
        const uint64_t next_pool =
            std::min(boot_pool_bytes_, align_down_64k(std::min(expand_target, current_pool_bytes_ + max_grow)));
        if (next_pool + kSettleMarginBytes >= expand_target)
            ramping_expand_ = false;
        if (next_pool == current_pool_bytes_) {
            ramp_state_ = RampState::Idle;
            return try_relax_squeeze_trim();
        }
        current_pool_bytes_ = next_pool;
        // Carry residual floor-squeeze category trim across the floor and relax it smoothly at 128 MiB/s so leaving
        // the floor never restores up to 512 MiB of texture category budget in a single step.
        if (squeeze_trim_bytes_ > 0) {
            const uint64_t max_relax = std::max<uint64_t>(
                kPageBytes, align_down_64k(static_cast<uint64_t>(
                                (__uint128_t(kSqueezeRelaxRateBytesPerSec) * clamped_dt_ns) / 1'000'000'000ull)));
            squeeze_trim_bytes_ = squeeze_trim_bytes_ > max_relax ? (squeeze_trim_bytes_ - max_relax) : 0;
        }
        max_pool_bytes_ = std::max(max_pool_bytes_, next_pool);
        if (ramp_state_ != RampState::Expanding) {
            ++expand_ramps_;
            ramp_state_ = RampState::Expanding;
        }
        ++live_updates_;
        ++expand_steps_;
        return scale_category_budgets(next_pool, squeeze_trim_bytes_);
    }

    ramping_tighten_ = false;
    ramping_expand_ = false;
    ramp_state_ = RampState::Idle;
    if (active_pressure) {
        has_last_tighten_ = true;
        last_tighten_ns_ = now_ns;
    }

    // At the Series S page-pool floor, steer texture category budgets smoothly when VRAM remains squeezed below floor
    // so RAGE trims top texture mips ahead of 100% page-pool exhaustion instead of collapsing into an emergency sweep.
    if (current_pool_bytes_ == floor_pool) {
        const uint64_t target_trim = align_down_64k(std::min<uint64_t>(floor_squeezed_bytes_, kMaxSqueezeTrimBytes));
        if (target_trim > squeeze_trim_bytes_) {
            const uint64_t need = target_trim - squeeze_trim_bytes_;
            if (need >= kSqueezeTrimStepBytes || target_trim == kMaxSqueezeTrimBytes) {
                const uint64_t max_step = std::max<uint64_t>(
                    kPageBytes, align_down_64k(static_cast<uint64_t>(
                                    (__uint128_t(kSqueezeTrimRateBytesPerSec) * clamped_dt_ns) / 1'000'000'000ull)));
                const uint64_t next_trim = std::min(target_trim, squeeze_trim_bytes_ + max_step);
                if (next_trim > squeeze_trim_bytes_) {
                    squeeze_trim_bytes_ = next_trim;
                    has_last_tighten_ = true;
                    last_tighten_ns_ = now_ns;
                    ++live_updates_;
                    return scale_category_budgets(floor_pool, squeeze_trim_bytes_);
                }
            }
        }
    }
    return try_relax_squeeze_trim();
}

bool DynamicBudgetController::would_tighten(const LiveVramSample& sample, uint64_t now_ns) const noexcept {
    if (!enabled_ || boot_pool_bytes_ == 0 || sample.heap_budget == 0)
        return false;
    DynamicBudgetController probe = *this;
    const auto next = probe.step(sample, now_ns);
    return next.has_value() && next->page_pool < current_pool_bytes_;
}

uint64_t DynamicBudgetController::pressure_floor_bytes() noexcept {
    static const uint64_t floor = [] {
        const char* v = std::getenv("NATIV64_VKX_POOL_FLOOR_MB");
        if (!v || !*v)
            return kPressureFloorBytes;
        const uint64_t mib = std::strtoull(v, nullptr, 10);
        const uint64_t bytes = align_down_64k(std::clamp<uint64_t>(mib << 20, 2048ull << 20, kPressureFloorBytes));
        DIAG_ALWAYS(memory_pool_floor, "floor_mib=%llu asked=%s default_mib=%llu",
                    static_cast<unsigned long long>(bytes >> 20), v,
                    static_cast<unsigned long long>(kPressureFloorBytes >> 20));
        return bytes;
    }();
    return floor;
}

std::optional<GameBudgets> DynamicBudgetController::on_oom(uint64_t deficit_bytes, uint64_t now_ns) noexcept {
    if (!enabled_ || boot_pool_bytes_ == 0 || deficit_bytes == 0)
        return std::nullopt;
    const uint64_t floor_pool = std::min(boot_pool_bytes_, pressure_floor_bytes());
    const double ratio = has_gpu_ratio_ ? vram_per_gpu_mapped_byte_ : vram_per_guest_byte_;
    const uint64_t scaled_drop =
        ratio > 0.0 ? static_cast<uint64_t>(static_cast<double>(deficit_bytes) / ratio) : deficit_bytes;
    const uint64_t drop = std::max<uint64_t>(kPageBytes, align_down_64k(scaled_drop));
    const uint64_t raw_next = current_pool_bytes_ > drop ? (current_pool_bytes_ - drop) : 0;
    const uint64_t next_pool = std::clamp(align_down_64k(raw_next), floor_pool, boot_pool_bytes_);

    // Arm recovery cooldown and cancel active expansion without polluting EMA estimates or expand_buckets_ minima.
    ramping_tighten_ = false;
    ramping_expand_ = false;
    has_partial_expand_since_ = false;
    has_last_tighten_ = true;
    last_tighten_ns_ = now_ns;
    if (raw_next < floor_pool)
        floor_squeezed_bytes_ = std::max(floor_squeezed_bytes_, floor_pool - raw_next);

    if (next_pool >= current_pool_bytes_) {
        ramp_state_ = RampState::Idle;
        return std::nullopt;
    }
    current_pool_bytes_ = next_pool;
    min_pool_bytes_ = std::min(min_pool_bytes_, next_pool);
    if (ramp_state_ != RampState::Tightening) {
        ++tighten_ramps_;
        ramp_state_ = RampState::Tightening;
    }
    ++live_updates_;
    ++tighten_steps_;
    return scale_category_budgets(next_pool, squeeze_trim_bytes_);
}

void set_game_budgets(const GameBudgets& b) {
    g_budgets.store(b);
    g_model_admission_budget.store(b.render_deps_and_models, std::memory_order_release);
}
GameBudgets game_budgets() {
    return g_budgets.load();
}
void game_budgets_set_used_ptr(const uint64_t* page_pool_used_ptr) noexcept {
    g_used_ptr.store(page_pool_used_ptr, std::memory_order_release);
}
bool game_budgets_has_used_ptr() noexcept {
    return g_used_ptr.load(std::memory_order_acquire) != nullptr;
}
uint64_t game_budgets_page_pool_used() noexcept {
    const uint64_t* ptr = g_used_ptr.load(std::memory_order_acquire);
    if (!ptr)
        return 0;
    return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(ptr)).load(std::memory_order_acquire);
}
bool game_budgets_update_live(const GameBudgets& b) noexcept {
    if (!g_applied.load(std::memory_order_acquire) || !b.page_pool)
        return false;
    {
        std::lock_guard lk(g_publish_mu);
        if (g_update_boundary_bound.load(std::memory_order_acquire)) {
            g_pending_budgets = b;
            g_has_pending_update.store(true, std::memory_order_release);
        } else {
            write_live_targets_locked(b);
        }
    }
    g_budgets.store(b);
    return true;
}
bool game_budgets_has_pending_live_update() noexcept {
    return g_has_pending_update.load(std::memory_order_acquire);
}
bool game_budgets_flush_live_updates_at_boundary() noexcept {
    if (!g_has_pending_update.load(std::memory_order_acquire))
        return false;
    if (!g_applied.load(std::memory_order_acquire))
        return false;
    std::lock_guard lk(g_publish_mu);
    if (!g_has_pending_update.load(std::memory_order_acquire))
        return false;
    const GameBudgets next = g_pending_budgets;
    g_has_pending_update.store(false, std::memory_order_release);
    if (!next.page_pool)
        return false;
    write_live_targets_locked(next);
    return true;
}
void* game_budgets_entry() {
    return reinterpret_cast<void*>(&entry);
}
void* game_budgets_model_ceiling_entry() {
    return reinterpret_cast<void*>(&model_ceiling_entry);
}
uint64_t game_budgets_model_admission_ceiling() noexcept {
    return g_model_admission_budget.load(std::memory_order_acquire);
}
void* game_budgets_update_boundary_entry() {
    return reinterpret_cast<void*>(&update_boundary_entry);
}
bool game_budgets_bind_update_boundary(const GameBudgetUpdateBoundaryTargets& targets, std::string& err) noexcept {
    if (!targets.reap_pending || !targets.published_pool_counts || !targets.update_groups || !targets.lock ||
        !targets.evict_over_budget || !targets.build_request_batch || !targets.unlock || !targets.rotate_lanes ||
        !targets.process) {
        err = "memory.budgets_update_boundary: one or more required targets are null";
        return false;
    }
    std::lock_guard lk(g_publish_mu);
    g_update_boundary.reap_pending = reinterpret_cast<GuestVoidFn>(targets.reap_pending);
    g_update_boundary.published_pool_counts = reinterpret_cast<const uint32_t*>(targets.published_pool_counts);
    g_update_boundary.update_groups = reinterpret_cast<GuestVoidFn>(targets.update_groups);
    g_update_boundary.lock = reinterpret_cast<GuestVoidFn>(targets.lock);
    g_update_boundary.evict_over_budget = reinterpret_cast<GuestVoidFn>(targets.evict_over_budget);
    g_update_boundary.build_request_batch = reinterpret_cast<GuestU32Fn>(targets.build_request_batch);
    g_update_boundary.unlock = reinterpret_cast<GuestVoidFn>(targets.unlock);
    g_update_boundary.rotate_lanes = reinterpret_cast<GuestVoidFn>(targets.rotate_lanes);
    g_update_boundary.process = reinterpret_cast<GuestU8Fn>(targets.process);
    g_update_boundary_bound.store(true, std::memory_order_release);
    return true;
}
bool game_budgets_update_boundary_bound() noexcept {
    return g_update_boundary_bound.load(std::memory_order_acquire);
}
bool game_budgets_applied() {
    return g_applied.load(std::memory_order_acquire);
}

void game_budgets_bind_targets_for_test(uint64_t* targets_12, bool applied) noexcept {
    std::lock_guard lk(g_publish_mu);
    for (int i = 0; i < kStores; ++i)
        g_targets[i] = targets_12 ? &targets_12[i] : nullptr;
    g_reserve_ramp_floor_target = nullptr;
    g_has_pending_update.store(false, std::memory_order_release);
    g_applied.store(applied && targets_12 != nullptr, std::memory_order_release);
}
void game_budgets_bind_reserve_floor_for_test(uint64_t* slot10_target) noexcept {
    std::lock_guard lk(g_publish_mu);
    g_reserve_ramp_floor_target = slot10_target;
}
void game_budgets_reset_update_boundary_for_test() noexcept {
    std::lock_guard lk(g_publish_mu);
    g_update_boundary = {};
    g_update_boundary_bound.store(false, std::memory_order_release);
    g_has_pending_update.store(false, std::memory_order_release);
}

bool game_budgets_bind(uint64_t function, std::string& err) {
    std::lock_guard lk(g_publish_mu);
    for (int i = 0; i < kStores; ++i) {
        const auto* at = reinterpret_cast<const uint8_t*>(function + kOffsets[i]);
        const bool rex = at[0] == 0x48 || at[0] == 0x4c, imm = at[1] == 0xc7;
        if (!rex || (at[1] != 0x89 && !imm) || (at[2] & 0xc7) != 0x05) {
            char buf[120];
            std::snprintf(buf, sizeof buf,
                          "memory.budgets: the store at +0x%x is not a rip-relative mov (%02x %02x %02x)", kOffsets[i],
                          at[0], at[1], at[2]);
            err = buf;
            return false;
        }
        int32_t disp = 0;
        std::memcpy(&disp, at + 3, 4);
        const uint64_t next = function + kOffsets[i] + (imm ? 11 : 7);
        g_targets[i] = reinterpret_cast<uint64_t*>(next + int64_t(disp));
    }
    // Slot 10 (0x1498d2730) immediately follows slot 9 (0x1498d2728) in g_StreamingCategoryBudgets[11].
    g_reserve_ramp_floor_target =
        (g_targets[kUnmappedDefault] == g_targets[kMain] + 9) ? (g_targets[kMain] + 10) : nullptr;
    return true;
}

} // namespace host::gfx::memory
