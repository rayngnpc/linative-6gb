#include "dlss_seam.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "diag/diag.h"
#include "gfx/adaptive_res.h"
#include "gfx/d3d12_xs.h"
#include "loader/import_registry.h"
#include "loader/pe_image.h"
#include "mem/xmem.h"

namespace host::app {

static_assert(offsetof(FfxDispatchDescUpscale, command_list) == 0x10);
static_assert(offsetof(FfxDispatchDescUpscale, color) == 0x18);
static_assert(offsetof(FfxDispatchDescUpscale, depth) == 0x48);
static_assert(offsetof(FfxDispatchDescUpscale, motion_vectors) == 0x78);
static_assert(offsetof(FfxDispatchDescUpscale, exposure) == 0xa8);
static_assert(offsetof(FfxDispatchDescUpscale, reactive) == 0xd8);
static_assert(offsetof(FfxDispatchDescUpscale, transparency_composition) == 0x108);
static_assert(offsetof(FfxDispatchDescUpscale, output) == 0x138);
static_assert(offsetof(FfxDispatchDescUpscale, jitter_x) == 0x168);
static_assert(offsetof(FfxDispatchDescUpscale, mv_scale_x) == 0x170);
static_assert(offsetof(FfxDispatchDescUpscale, render_width) == 0x178);
static_assert(offsetof(FfxDispatchDescUpscale, upscale_width) == 0x180);
static_assert(offsetof(FfxDispatchDescUpscale, enable_sharpening) == 0x188);
static_assert(offsetof(FfxDispatchDescUpscale, sharpness) == 0x18c);
static_assert(offsetof(FfxDispatchDescUpscale, frame_time_delta) == 0x190);
static_assert(offsetof(FfxDispatchDescUpscale, pre_exposure) == 0x194);
static_assert(offsetof(FfxDispatchDescUpscale, reset) == 0x198);
static_assert(offsetof(FfxDispatchDescUpscale, camera_near) == 0x19c);
static_assert(offsetof(FfxDispatchDescUpscale, camera_far) == 0x1a0);
static_assert(offsetof(FfxDispatchDescUpscale, camera_fov_y) == 0x1a4);
static_assert(offsetof(FfxDispatchDescUpscale, view_space_to_meters) == 0x1a8);
static_assert(offsetof(FfxDispatchDescUpscale, flags) == 0x1ac);

namespace {

constexpr uint64_t kOwnedContextMagic = 0x444c53535f435458ull; // "DLSS_CTX"

struct OwnedDlssContext {
    uint64_t magic = kOwnedContextMagic;
    uint64_t ctx_id = 0;
    uint32_t create_flags = 0;
    uint32_t max_render_w = 0;
    uint32_t max_render_h = 0;
    uint32_t max_upscale_w = 0;
    uint32_t max_upscale_h = 0;
    // A6(a): track dispatch cadence, jitter advance, and FSR slot-15 UI history reuse
    // (gfxFsrUpscaler_SetHistoryAsAlternateOutput 0x1428f0700 skips ffxDispatch + jitter advance).
    uint64_t dispatch_count = 0;
    // Signed (present_frame - dispatch_count) baseline established on reset/first valid frame. Tracking this invariant
    // with a bounded cross-thread pipeline tolerance (kMaxPresentPipelineSkew) prevents pipelined Present-thread
    // profile_frame_ catch-ups (e.g. F, F, F+2) from falsely triggering forced_reset = 1 mid-gameplay while still
    // catching genuine unhooked frame gaps.
    int64_t base_frame_skew = 0;
    bool has_base_frame_skew = false;
    float last_jitter_x = 0.0f;
    float last_jitter_y = 0.0f;
    bool has_last_jitter = false;
    int32_t last_jitter_query_index = -1;
    uint64_t jitter_query_stall_count = 0;
    bool history_reused_since_dispatch = false;
    uint64_t history_reuse_frames = 0;
    // A6(b): track CRenderer_DrawSessionLoading (0x144fd1ef7) PostFX_Draw(-1) transitions bypassing CHud_Draw.
    bool session_loading_since_dispatch = false;
    bool logged_jitter_stall = false;
    bool logged_session_loading_bypass = false;
};

std::mutex g_mu;
DlssSeamHooks g_hooks{};
std::unordered_set<OwnedDlssContext*> g_owned_contexts;
std::atomic<uint64_t> g_next_ctx_id{1};
std::atomic<bool> g_logged_first_dispatch{false};
std::atomic<uint64_t> g_last_sizing_key{0};
std::atomic<bool (*)(host::gfx::CameraMatricesSnapshot&)> g_camera_reader{nullptr};
std::atomic<bool (*)()> g_session_loading_detector{nullptr};
// Opt-in expanded RT-pool physical frame backing (only used when DLSS SR render size exceeds stock 710 MiB cap).
uint64_t** g_rt_pool_ptr_slot = nullptr; // points at .bss mem_graphics_physical_frames (derived from bound lea)
uint64_t g_rt_pool_target_frames = kStockSeriesXRtPoolFrames;
std::vector<uint64_t> g_rt_pool_frames;

DlssSeamHooks snapshot_hooks() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_hooks;
}

OwnedDlssContext* find_owned_context(void* const* context_ptr) {
    if (!context_ptr || !*context_ptr)
        return nullptr;
    auto* cand = static_cast<OwnedDlssContext*>(*context_ptr);
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_owned_contexts.find(cand) == g_owned_contexts.end())
        return nullptr;
    return cand->magic == kOwnedContextMagic ? cand : nullptr;
}

float halton(uint32_t index, uint32_t base) noexcept {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

bool query_optimal_render(const DlssSeamHooks& hooks, uint32_t out_w, uint32_t out_h, uint32_t& rw, uint32_t& rh,
                          float& sharpness) {
    const bool ok = hooks.query_optimal ? hooks.query_optimal(out_w, out_h, rw, rh, sharpness)
                                        : host::gfx::dlss_sr_query_optimal(out_w, out_h, rw, rh, sharpness);
    if (!ok || rw == 0 || rh == 0)
        return ok;
    // Adaptive resolution's start for this run (no larger than the mode's own size; the same answer all run long).
    host::gfx::adaptive_res_render_size(out_w, out_h, rw, rh);
    rw = dlss_align_rage_render_width(rw, out_w);
    rh = dlss_align_rage_render_dim(rh, out_h);
    return true;
}

uint64_t query_vram(const DlssSeamHooks& hooks) {
    if (hooks.query_vram_bytes)
        return hooks.query_vram_bytes();
    return host::gfx::dlss_sr_vram_bytes();
}

void create_backend_ctx(const DlssSeamHooks& hooks, const host::gfx::DlssContextCreateDesc& desc) {
    if (hooks.create_context) {
        (void)hooks.create_context(desc);
        return;
    }
    if (hooks.record_evaluate)
        return;
    (void)host::gfx::dlss_sr_create_context(desc);
}

void destroy_backend_ctx(const DlssSeamHooks& hooks, uint64_t ctx_id) {
    if (hooks.destroy_context) {
        hooks.destroy_context(ctx_id);
        return;
    }
    host::gfx::dlss_sr_destroy_context(ctx_id);
}

host::gfx::Image* resolve_img(const DlssSeamHooks& hooks, void* com_resource) {
    if (!com_resource)
        return nullptr;
    if (hooks.resolve_resource_image)
        return hooks.resolve_resource_image(com_resource);
    return host::gfx::resource_image(com_resource);
}

bool record_eval(const DlssSeamHooks& hooks, void* cmd_list, host::gfx::DlssEvaluateDesc desc) {
    if (hooks.record_evaluate)
        return hooks.record_evaluate(cmd_list, desc);
    return host::gfx::record_dlss_evaluate(cmd_list, desc);
}

uint64_t query_current_frame(const DlssSeamHooks& hooks) noexcept {
    if (hooks.current_frame_number)
        return hooks.current_frame_number();
    if (auto* dev = host::gfx::active_device())
        return dev->frame_number();
    return UINT64_MAX;
}

bool query_session_loading_postfx(const DlssSeamHooks& hooks) noexcept {
    if (hooks.is_session_loading_postfx)
        return hooks.is_session_loading_postfx();
    if (auto* fn = g_session_loading_detector.load(std::memory_order_acquire))
        return fn();
    return false;
}

void note_seam_hook_drop(const DlssSeamHooks& hooks, const char* hook, const char* reason) noexcept {
    if (hooks.note_hook_drop) {
        hooks.note_hook_drop(hook, reason);
        return;
    }
    if (auto* dev = host::gfx::active_device(); dev && __builtin_expect(dev->dlss_hook_check_enabled(), 0))
        dev->note_dlss_hook_drop(hook, reason);
}

// Inspects an ffxCreateContext descriptor chain for the upscale chain (0x10000 -> 0x01000002 [-> 0x1000b]).
bool parse_upscale_create_chain(FfxApiHeader* head, const FfxCreateContextDescUpscale*& out_upscale) {
    out_upscale = nullptr;
    bool has_backend = false;
    int depth = 0;
    for (FfxApiHeader* p = head; p != nullptr && depth < 32; p = p->pNext, ++depth) {
        if (p->type == kFfxDescTypeUpscaleCreate)
            out_upscale = reinterpret_cast<const FfxCreateContextDescUpscale*>(p);
        else if (p->type == kFfxDescTypeBackendXbox)
            has_backend = true;
    }
    return out_upscale != nullptr && has_backend;
}

// The launch configuration's rt_pool_mb (validated 710..4096 there; 0: none), as 64 KiB frames.
std::atomic<uint32_t> g_rt_pool_mb{0};
std::atomic<void (*)()> g_on_create_cb{nullptr};

} // namespace

uint32_t dlss_align_rage_render_width(uint32_t dim, uint32_t max_dim) noexcept {
    constexpr uint32_t kAlign = 16u;
    if (dim == 0 || max_dim == 0)
        return dim;
    if (max_dim < kAlign)
        return dlss_align_rage_render_dim(dim, max_dim);
    const uint32_t max_aligned = max_dim & ~(kAlign - 1u);
    const uint32_t rounded = (dim + (kAlign / 2u)) & ~(kAlign - 1u);
    return std::clamp(rounded, kAlign, max_aligned);
}

uint32_t dlss_align_rage_render_dim(uint32_t dim, uint32_t max_dim) noexcept {
    constexpr uint32_t kAlign = 8u;
    if (dim == 0 || max_dim == 0)
        return dim;
    if (max_dim < kAlign)
        return std::min(dim, max_dim);
    const uint32_t max_aligned = max_dim & ~(kAlign - 1u);
    const uint32_t rounded = (dim + (kAlign / 2u)) & ~(kAlign - 1u);
    return std::clamp(rounded, kAlign, max_aligned);
}

uint64_t dlss_rt_pool_frames_for_render(uint32_t render_w, uint32_t render_h) noexcept {
    const uint64_t pixels = uint64_t(render_w) * uint64_t(render_h);
    // Stock Series X RT pool (0x2c60 = 710.0 MiB) comfortably holds Object 7 at <=1080p render (Performance /
    // UltraPerformance) with zero extra VRAM. Quality (2560x1440 render + 4K FSR3 outputs) commits 718.5 MiB
    // (0x2ce80000). Native 4K HDR with a separate interface can require
    // 1,692.375 MiB. Allow 27 chunks for that commit and one spare chunk.
    if (pixels <= 1920ull * 1080ull)
        return kStockSeriesXRtPoolFrames; // 710.0 MiB (stock)
    if (pixels <= 2560ull * 1440ull)
        return 0x3800ull; // 896.0 MiB (holds native 1440p PS5 Pro 835 MiB & recording_max 714 MiB; 0 physical RAM)
    return 28 * kRtPoolChunkFrames; // 1792 MiB of synthetic page IDs, not physical memory
}

uint64_t __attribute__((ms_abi)) dlss_alloc_rt_pool_frames() {
    uint64_t target_frames = kDefaultVirtualRtPoolFrames;
    uint64_t** ptr_slot = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        target_frames = g_rt_pool_target_frames;
        ptr_slot = g_rt_pool_ptr_slot;
    }
    if (target_frames == 0 || !ptr_slot) {
        DIAG_STOP(gpu_stop, 134, "component=dlss why=rt_pool_uninitialized target=%llu slot=%p",
                  static_cast<unsigned long long>(target_frames), static_cast<void*>(ptr_slot));
    }
    // Host-planned RT pool owns all pooled VkImages and VkBuffers directly, and graphics.rt-pool-noop-map-page turns
    // memPagePool_MapGraphicsPage (0x142474660) into a no-op ret. grcRtPool_CommitGroup only reads
    // mem_graphics_physical_frames[i] to compare frame IDs while building its alias lists, so unique synthetic IDs
    // avoid allocating physical memfd frames (0 host_XMemAllocatePhysicalPages calls, 0 title_budget charge).
    // The array holds the whole reserve from the start, so graphics.rt-pool-grow only raises the count the game
    // checks: the pointer the commit's readers load never changes.
    const uint64_t array_frames = std::max(target_frames, kRtPoolReserveFrames);
    std::vector<uint64_t> frames(array_frames);
    for (uint64_t i = 0; i < array_frames; ++i)
        frames[i] = kSyntheticRtPoolFrameTag | i;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_rt_pool_frames = std::move(frames);
        *ptr_slot = g_rt_pool_frames.data();
    }
    DIAG(run_config, "rt_pool_frames=%llu rt_pool_mib=%.1f synthetic_zero_ram=1",
         static_cast<unsigned long long>(target_frames),
         static_cast<double>(target_frames) * 65536.0 / (1024.0 * 1024.0));
    return target_frames;
}

RtPoolGrowth dlss_rt_pool_grow(uint64_t* held, uint64_t asked_bytes) noexcept {
    RtPoolGrowth g;
    if (!held)
        return g;
    g.asked_frames = (asked_bytes + 0xffffull) >> 16;
    std::lock_guard<std::mutex> lk(g_mu);
    g.held_before = g.held_after = __atomic_load_n(held, __ATOMIC_ACQUIRE);
    if (asked_bytes <= (g.held_before << 16)) {
        g.fits = true;
        return g;
    }
    // Only the synthetic array vkx filled and published can grow; the game's own array (the expand rules not placed)
    // ends at its boot size.
    if (g_rt_pool_ptr_slot && !g_rt_pool_frames.empty() && *g_rt_pool_ptr_slot == g_rt_pool_frames.data())
        g.reserve = g_rt_pool_frames.size();
    if (g.asked_frames > g.reserve)
        return g;
    const uint64_t chunked = (g.asked_frames + kRtPoolChunkFrames - 1) / kRtPoolChunkFrames * kRtPoolChunkFrames;
    g.held_after = std::min(chunked, g.reserve);
    __atomic_store_n(held, g.held_after, __ATOMIC_RELEASE);
    g.fits = g.grew = true;
    return g;
}

void __attribute__((ms_abi)) dlss_sizing_slot10(void* self, uint32_t* out_w, uint32_t* out_h, uint32_t supply_w,
                                                uint32_t supply_h) {
    // Stock 0x1428ef680 writes sysPlatform_IsSeriesS() (0 on Series X) to *(uint32_t*)(self + 0x90).
    if (self) {
        uint32_t zero = 0;
        std::memcpy(static_cast<uint8_t*>(self) + 0x90, &zero, sizeof(zero));
    }
    const DlssSeamHooks hooks = snapshot_hooks();
    uint32_t rw = supply_w;
    uint32_t rh = supply_h;
    float sharpness = 0.0f;
    const bool ok = query_optimal_render(hooks, supply_w, supply_h, rw, rh, sharpness);
    if (!ok || rw == 0 || rh == 0) {
        DIAG(gpu_dlss_failed, "type=sizing_slot10_fallback supply=%ux%u", supply_w, supply_h);
        rw = supply_w;
        rh = supply_h;
    }
    if (out_w)
        *out_w = rw;
    if (out_h)
        *out_h = rh;
    const uint64_t key = (uint64_t(supply_w) << 48) | (uint64_t(supply_h) << 32) | (uint64_t(rw) << 16) | uint64_t(rh);
    if (g_last_sizing_key.exchange(key, std::memory_order_relaxed) != key) {
        DIAG(run_config, "dlss_sizing_supply=%ux%u dlss_sizing_render=%ux%u dlss_sharpness=%.3f", supply_w, supply_h,
             rw, rh, sharpness);
    }
}

uint32_t __attribute__((ms_abi)) dlss_ffx_create_context(void** context, FfxApiHeader* desc, const void* mem_cb) {
    const DlssSeamHooks hooks = snapshot_hooks();
    const FfxCreateContextDescUpscale* upscale = nullptr;
    if (parse_upscale_create_chain(desc, upscale)) {
        if (!context) {
            DIAG(gpu_dlss_failed, "type=ffx_create_null_context");
            return kFfxReturnErrorParameter;
        }
        auto* owned = new OwnedDlssContext();
        owned->ctx_id = g_next_ctx_id.fetch_add(1, std::memory_order_relaxed);
        owned->create_flags = upscale->flags;
        owned->max_render_w = upscale->max_render_width;
        owned->max_render_h = upscale->max_render_height;
        owned->max_upscale_w = upscale->max_upscale_width;
        owned->max_upscale_h = upscale->max_upscale_height;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            g_owned_contexts.insert(owned);
        }
        *context = owned;
        const bool hdr = (owned->create_flags & kFfxUpscaleFlagHdr) != 0;
        const bool low_res_mv = (owned->create_flags & kFfxUpscaleFlagDisplayResMv) == 0;
        const bool mv_jittered = (owned->create_flags & kFfxUpscaleFlagMvJittered) != 0;
        const bool inv_depth = (owned->create_flags & kFfxUpscaleFlagDepthInverted) != 0;
        const bool inf_depth = (owned->create_flags & kFfxUpscaleFlagDepthInfinite) != 0;
        const bool auto_exp = (owned->create_flags & kFfxUpscaleFlagAutoExposure) != 0;
        DIAG(run_config,
             "dlss_ctx=%llu flags=0x%x hdr=%d low_res_mv=%d mv_jit=%d inv_depth=%d inf_depth=%d auto_exp=%d "
             "max_render=%ux%u max_upscale=%ux%u",
             static_cast<unsigned long long>(owned->ctx_id), owned->create_flags, int(hdr), int(low_res_mv),
             int(mv_jittered), int(inv_depth), int(inf_depth), int(auto_exp), owned->max_render_w, owned->max_render_h,
             owned->max_upscale_w, owned->max_upscale_h);
        if (auto* cb = g_on_create_cb.load(std::memory_order_acquire))
            cb();
        // Pre-create NGX SR/RR features here (called on a background worker during loading, ~28 s before gameplay)
        // so the first gameplay frame's ffxDispatch never pays NGX feature creation or PTX JIT on gfxSubrender.
        if (owned->max_render_w > 0 && owned->max_render_h > 0 && owned->max_upscale_w > 0 &&
            owned->max_upscale_h > 0) {
            host::gfx::DlssContextCreateDesc create_desc{};
            create_desc.ctx_id = owned->ctx_id;
            create_desc.max_render_width = owned->max_render_w;
            create_desc.max_render_height = owned->max_render_h;
            create_desc.output_width = owned->max_upscale_w;
            create_desc.output_height = owned->max_upscale_h;
            create_desc.hdr = hdr;
            create_desc.low_res_mv = low_res_mv;
            create_desc.mv_jittered = mv_jittered;
            create_desc.inverted_depth = inv_depth;
            create_desc.auto_exposure = auto_exp;
            create_backend_ctx(hooks, create_desc);
        }
        return kFfxReturnOk;
    }
    if (hooks.real_create)
        return hooks.real_create(context, desc, mem_cb);
    DIAG(gpu_dlss_failed, "type=ffx_create_unknown_desc desc_type=0x%llx",
         desc ? static_cast<unsigned long long>(desc->type) : 0ull);
    return kFfxReturnErrorUnknownDescType;
}

uint32_t __attribute__((ms_abi)) dlss_ffx_query(void** context, FfxApiHeader* desc) {
    const DlssSeamHooks hooks = snapshot_hooks();
    OwnedDlssContext* owned = find_owned_context(context);
    const bool null_ctx = (context == nullptr || *context == nullptr);

    if (!owned && !null_ctx) {
        if (hooks.real_query)
            return hooks.real_query(context, desc);
        return kFfxReturnErrorParameter;
    }
    if (!desc)
        return kFfxReturnErrorParameter;

    // Handle jitter queries on owned or null context, and GPU memory usage on owned context.
    bool handled_any = false;
    int depth = 0;
    for (FfxApiHeader* p = desc; p != nullptr && depth < 32; p = p->pNext, ++depth) {
        if (p->type == kFfxDescTypeUpscaleGetJitterPhaseCount) {
            auto* q = reinterpret_cast<FfxQueryDescUpscaleGetJitterPhaseCount*>(p);
            if (!q->out_phase_count || q->render_width == 0 || q->display_width == 0)
                return kFfxReturnErrorParameter;
            const double ratio = static_cast<double>(q->display_width) / static_cast<double>(q->render_width);
            *q->out_phase_count = std::max<int32_t>(1, static_cast<int32_t>(std::ceil(8.0 * ratio * ratio)));
            handled_any = true;
        } else if (p->type == kFfxDescTypeUpscaleGetJitterOffset) {
            auto* q = reinterpret_cast<FfxQueryDescUpscaleGetJitterOffset*>(p);
            if (!q->out_x || !q->out_y || q->phase_count <= 0)
                return kFfxReturnErrorParameter;
            const int32_t wrapped = ((q->index % q->phase_count) + q->phase_count) % q->phase_count;
            const uint32_t halton_idx = static_cast<uint32_t>(wrapped) + 1u;
            *q->out_x = halton(halton_idx, 2) - 0.5f;
            *q->out_y = halton(halton_idx, 3) - 0.5f;
            if (owned) {
                std::lock_guard<std::mutex> lk(g_mu);
                if (g_owned_contexts.find(owned) != g_owned_contexts.end() && owned->magic == kOwnedContextMagic) {
                    // When FSR slot 15 reuses history it skips ffxDispatch and dispatch_index advance; repeated
                    // identical jitter-index queries without an intervening dispatch signal a jitter-phase stall.
                    if (owned->dispatch_count > 0 && owned->last_jitter_query_index == wrapped)
                        ++owned->jitter_query_stall_count;
                    else
                        owned->last_jitter_query_index = wrapped;
                }
            }
            handled_any = true;
        } else if (p->type == kFfxDescTypeUpscaleGetGpuMemoryUsage && owned) {
            auto* q = reinterpret_cast<FfxQueryDescUpscaleGetGpuMemoryUsage*>(p);
            if (!q->gpu_memory_usage)
                return kFfxReturnErrorParameter;
            q->gpu_memory_usage->total_usage_in_bytes = query_vram(hooks);
            q->gpu_memory_usage->aliasable_usage_in_bytes = 0;
            handled_any = true;
        } else if (owned) {
            DIAG(gpu_dlss_failed, "type=ffx_query_unsupported_desc ctx=%llu desc_type=0x%llx",
                 static_cast<unsigned long long>(owned->ctx_id), static_cast<unsigned long long>(p->type));
            return kFfxReturnErrorUnknownDescType;
        } else {
            // Null context with an unrelated query type: forward to the original loader export if available.
            if (hooks.real_query)
                return hooks.real_query(context, desc);
            return kFfxReturnErrorUnknownDescType;
        }
    }
    return handled_any ? kFfxReturnOk : kFfxReturnErrorUnknownDescType;
}

uint32_t __attribute__((ms_abi)) dlss_ffx_dispatch(void** context, FfxApiHeader* desc) {
    const DlssSeamHooks hooks = snapshot_hooks();
    OwnedDlssContext* owned = find_owned_context(context);
    if (!owned) {
        if (hooks.real_dispatch)
            return hooks.real_dispatch(context, desc);
        return kFfxReturnErrorParameter;
    }
    if (!desc || desc->type != kFfxDescTypeUpscaleDispatch) {
        DIAG(gpu_dlss_failed, "type=ffx_dispatch_unexpected_desc ctx=%llu desc_type=0x%llx",
             static_cast<unsigned long long>(owned->ctx_id), desc ? static_cast<unsigned long long>(desc->type) : 0ull);
        return kFfxReturnErrorUnknownDescType;
    }

    const auto* d = reinterpret_cast<const FfxDispatchDescUpscale*>(desc);
    if (!d->command_list) {
        DIAG(gpu_dlss_failed, "type=ffx_dispatch_null_cmdlist ctx=%llu",
             static_cast<unsigned long long>(owned->ctx_id));
        return kFfxReturnErrorParameter;
    }
    host::gfx::Image* color = resolve_img(hooks, d->color.resource);
    host::gfx::Image* depth = resolve_img(hooks, d->depth.resource);
    host::gfx::Image* mv = resolve_img(hooks, d->motion_vectors.resource);
    host::gfx::Image* output = resolve_img(hooks, d->output.resource);
    host::gfx::Image* exposure = resolve_img(hooks, d->exposure.resource);
    host::gfx::Image* reactive = resolve_img(hooks, d->reactive.resource);
    // Stage 6D binary audit: gfx_fsr_upscaler_object+0x98 (0x147b98ea0) is initialized to 0 in sub_1456d9c20 and
    // never set to 1 in the shipping executable, so FSRCreateMasks:CS_CreateMasks_83b3318e_Wrapped does not run and
    // d->transparency_composition stays null. Emit once if a scene or mode ever supplies it.
    if (d->transparency_composition.resource) {
        static std::atomic<bool> logged_masks{false};
        if (!logged_masks.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_degraded, "type=dlss_unused_fsr_masks ctx=%llu reactive=%d transparency=%d",
                 static_cast<unsigned long long>(owned->ctx_id), int(d->reactive.resource != nullptr),
                 int(d->transparency_composition.resource != nullptr));
        }
    }
    if (!color || !depth || !mv || !output) {
        DIAG(gpu_dlss_failed, "type=ffx_dispatch_missing_resource ctx=%llu color=%d depth=%d mv=%d output=%d",
             static_cast<unsigned long long>(owned->ctx_id), int(color != nullptr), int(depth != nullptr),
             int(mv != nullptr), int(output != nullptr));
        return kFfxReturnErrorParameter;
    }

    host::gfx::DlssEvaluateDesc eval{};
    eval.ctx_id = owned->ctx_id;
    eval.color = color;
    eval.depth = depth;
    eval.motion_vectors = mv;
    eval.output = output;
    eval.exposure = exposure;
    eval.reactive = reactive;
    eval.render_width = d->render_width ? d->render_width : color->width;
    eval.render_height = d->render_height ? d->render_height : color->height;
    eval.output_width = d->upscale_width ? d->upscale_width : output->width;
    eval.output_height = d->upscale_height ? d->upscale_height : output->height;
    bool upscale_resized = false;
    bool need_resize_query = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        need_resize_query = eval.output_width > 0 && eval.output_height > 0 && owned->max_upscale_w > 0 &&
                            owned->max_upscale_h > 0 &&
                            (eval.output_width != owned->max_upscale_w || eval.output_height != owned->max_upscale_h);
    }
    uint32_t opt_rw = 0, opt_rh = 0;
    float opt_sharp = 0.0f;
    const bool have_opt =
        need_resize_query &&
        query_optimal_render(hooks, eval.output_width, eval.output_height, opt_rw, opt_rh, opt_sharp) && opt_rw > 0 &&
        opt_rh > 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (eval.output_width > 0 && eval.output_height > 0 && owned->max_upscale_w > 0 && owned->max_upscale_h > 0 &&
            (eval.output_width != owned->max_upscale_w || eval.output_height != owned->max_upscale_h)) {
            owned->max_upscale_w = eval.output_width;
            owned->max_upscale_h = eval.output_height;
            // Never shrink max_render down to a dynamic-resolution low point on output resize: recompute from SR
            // capabilities for the new output (or keep the prior high-water mark clamped to the new output) so DRS
            // ramp-up after resize does not trigger another NGX feature rebuild.
            if (have_opt) {
                const uint32_t cap_w = std::min(opt_rw, eval.output_width);
                const uint32_t cap_h = std::min(opt_rh, eval.output_height);
                owned->max_render_w = std::max(eval.render_width, cap_w);
                owned->max_render_h = std::max(eval.render_height, cap_h);
            } else {
                const uint32_t clamped_prev_w = std::min(owned->max_render_w, eval.output_width);
                const uint32_t clamped_prev_h = std::min(owned->max_render_h, eval.output_height);
                owned->max_render_w = std::max(eval.render_width, clamped_prev_w);
                owned->max_render_h = std::max(eval.render_height, clamped_prev_h);
            }
            upscale_resized = true;
        } else {
            if (eval.render_width > owned->max_render_w)
                owned->max_render_w = eval.render_width;
            if (eval.render_height > owned->max_render_h)
                owned->max_render_h = eval.render_height;
        }
        eval.max_render_width = owned->max_render_w;
        eval.max_render_height = owned->max_render_h;
    }
    // Jitter sign convention (verified both from RAGE's projection matrix and empirically on RTX 5080 NGX DLSS SR):
    //   - grcViewport_RebuildPerspective (0x144fa23cc) writes ViewToClip[8]=+2*jx/W, ViewToClip[9]=-2*jy/H with RH
    //     ViewToClip[11]=-1 (row-major v*M), shifting projected geometry on screen by (-jx, -jy) pixels (equivalently
    //     pixel center (x+0.5, y+0.5) samples scene at (x+0.5+jx, y+0.5+jy)).
    //   - gfxFsrUpscaler_Dispatch (0x1428f00ea..0x1428f0114) negates (jx, jy) to (-jx, -jy) in FfxDispatchDescUpscale.
    //   - NVIDIA NGX DLSS InJitterOffset expects that exact same (-jx, -jy) screen-space geometry shift (empirically
    //     verified on RTX 5080: (-jx, -jy) yields 0.015 px X / 0.038 px Y static edge stability vs 2.79 px / 1.93 px
    //     shimmer for (+jx, +jy)). Pass d->jitter_x / d->jitter_y straight through without flipping sign.
    eval.jitter_x = d->jitter_x;
    eval.jitter_y = d->jitter_y;
    eval.mv_scale_x = d->mv_scale_x;
    eval.mv_scale_y = d->mv_scale_y;
    eval.pre_exposure = d->pre_exposure > 0.0f ? d->pre_exposure : 1.0f;
    eval.sharpness = d->sharpness;
    eval.frame_time_delta_ms = d->frame_time_delta;
    eval.camera_near = d->camera_near;
    eval.camera_far = d->camera_far;
    eval.camera_fov_y = d->camera_fov_y;

    constexpr int64_t kMaxPresentPipelineSkew = 2;
    const uint64_t cur_frame = query_current_frame(hooks);
    const bool in_session_loading = query_session_loading_postfx(hooks);
    bool was_history_reused = false;
    uint64_t reuse_frames = 0;
    uint64_t gap_frames = 0;
    uint64_t query_stalls = 0;
    bool jitter_frozen = false;
    bool was_session_loading = false;
    bool emit_jitter_stall = false;
    bool emit_session_loading_bypass = false;
    bool forced_reset = false;
    bool history_resume_reset = false;
    bool session_loading_reset = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        was_history_reused = owned->history_reused_since_dispatch;
        reuse_frames = owned->history_reuse_frames;
        query_stalls = owned->jitter_query_stall_count;
        was_session_loading = owned->session_loading_since_dispatch;
        const bool have_frame = (cur_frame != UINT64_MAX);
        const int64_t cur_skew =
            have_frame ? (static_cast<int64_t>(cur_frame) - static_cast<int64_t>(owned->dispatch_count)) : 0;
        if (owned->dispatch_count > 0 && have_frame && owned->has_base_frame_skew &&
            cur_skew > owned->base_frame_skew + kMaxPresentPipelineSkew) {
            gap_frames = static_cast<uint64_t>(cur_skew - owned->base_frame_skew);
        }
        const bool non_zero_jitter = (d->jitter_x != 0.0f || d->jitter_y != 0.0f);
        jitter_frozen = owned->has_last_jitter && d->reset == 0 && non_zero_jitter && std::isfinite(d->jitter_x) &&
                        std::isfinite(d->jitter_y) && d->jitter_x == owned->last_jitter_x &&
                        d->jitter_y == owned->last_jitter_y;
        history_resume_reset = was_history_reused || gap_frames > 0 || (jitter_frozen && query_stalls > 0);
        session_loading_reset = in_session_loading || was_session_loading;
        forced_reset = history_resume_reset || jitter_frozen || session_loading_reset;
        eval.reset = d->reset != 0 || upscale_resized || forced_reset;
        if (jitter_frozen && !history_resume_reset && !owned->logged_jitter_stall) {
            owned->logged_jitter_stall = true;
            emit_jitter_stall = true;
        }
        if (in_session_loading && !owned->logged_session_loading_bypass) {
            owned->logged_session_loading_bypass = true;
            emit_session_loading_bypass = true;
        }
        owned->history_reused_since_dispatch = false;
        owned->history_reuse_frames = 0;
        owned->jitter_query_stall_count = 0;
        owned->last_jitter_query_index = -1;
        owned->session_loading_since_dispatch = in_session_loading;
        if (have_frame && (!owned->has_base_frame_skew || eval.reset)) {
            owned->base_frame_skew = cur_skew;
            owned->has_base_frame_skew = true;
        }
        ++owned->dispatch_count;
        owned->last_jitter_x = d->jitter_x;
        owned->last_jitter_y = d->jitter_y;
        owned->has_last_jitter = true;
    }

    if (history_resume_reset) {
        DIAG(gpu_dlss_status,
             "what=history_reuse_resume ctx=%llu reuse_frames=%llu gap_frames=%llu jitter_frozen=%d query_stalls=%llu "
             "forced_reset=1",
             static_cast<unsigned long long>(owned->ctx_id), static_cast<unsigned long long>(reuse_frames),
             static_cast<unsigned long long>(gap_frames), int(jitter_frozen),
             static_cast<unsigned long long>(query_stalls));
    } else if (jitter_frozen) {
        if (emit_jitter_stall) {
            DIAG(gpu_dlss_failed, "type=ffx_dispatch_jitter_stalled ctx=%llu jx=%.6f jy=%.6f",
                 static_cast<unsigned long long>(owned->ctx_id), d->jitter_x, d->jitter_y);
        }
        note_seam_hook_drop(hooks, "sr_eval", "jitter_stalled");
    }

    if (in_session_loading) {
        if (emit_session_loading_bypass) {
            DIAG(gpu_dlss_status, "what=session_loading_postfx_active ctx=%llu frame=%llu forced_reset=1",
                 static_cast<unsigned long long>(owned->ctx_id),
                 static_cast<unsigned long long>(cur_frame == UINT64_MAX ? 0ull : cur_frame));
        }
    } else if (was_session_loading) {
        DIAG(gpu_dlss_status, "what=session_loading_postfx_resume ctx=%llu forced_reset=1",
             static_cast<unsigned long long>(owned->ctx_id));
    }

    eval.hdr = (owned->create_flags & kFfxUpscaleFlagHdr) != 0;
    eval.low_res_mv = (owned->create_flags & kFfxUpscaleFlagDisplayResMv) == 0;
    eval.mv_jittered = (owned->create_flags & kFfxUpscaleFlagMvJittered) != 0;
    eval.inverted_depth = (owned->create_flags & kFfxUpscaleFlagDepthInverted) != 0;
    eval.auto_exposure = (owned->create_flags & kFfxUpscaleFlagAutoExposure) != 0;
    eval.enable_sharpening = d->enable_sharpening != 0;
    eval.infinite_depth = (owned->create_flags & kFfxUpscaleFlagDepthInfinite) != 0;
    eval.view_space_to_meters = d->view_space_to_meters;
    // Capture this rendered frame's exact grcViewport matrices from the render thread's TLS->current_viewport
    // (bound by CRenderPhasePostFX_Draw 0x1404adbcb across PostFX_Draw -> gfxFsrUpscaler_Dispatch -> ffxDispatch).
    if (auto reader = hooks.read_current_viewport_camera ? hooks.read_current_viewport_camera
                                                         : g_camera_reader.load(std::memory_order_acquire)) {
        (void)reader(eval.camera);
    }

    if (!g_logged_first_dispatch.exchange(true, std::memory_order_relaxed)) {
        DIAG(run_config,
             "dlss_first_dispatch=1 ctx=%llu render=%ux%u upscale=%ux%u "
             "color_vk=%d depth_vk=%d mv_vk=%d out_vk=%d exp=%d pre_exp=%.3f dt_ms=%.2f reset=%d create_flags=0x%x "
             "dispatch_flags=0x%x mv_scale=%.3fx%.3f",
             static_cast<unsigned long long>(eval.ctx_id), eval.render_width, eval.render_height, eval.output_width,
             eval.output_height, int(color->format), int(depth->format), int(mv->format), int(output->format),
             int(exposure != nullptr), eval.pre_exposure, eval.frame_time_delta_ms, int(eval.reset),
             owned->create_flags, d->flags, eval.mv_scale_x, eval.mv_scale_y);
    } else if (upscale_resized) {
        DIAG(run_config, "dlss_dispatch_resize=1 ctx=%llu render=%ux%u max_render=%ux%u upscale=%ux%u",
             static_cast<unsigned long long>(eval.ctx_id), eval.render_width, eval.render_height, eval.max_render_width,
             eval.max_render_height, eval.output_width, eval.output_height);
    }

    {
        // The game's motion vector scale goes to DLSS as given (InMVScaleX/Y): log it whenever it changes, so a scale
        // built from the output size rather than the render size shows (it only matters below DLAA).
        static std::atomic<uint64_t> last_mv_scale{0};
        const uint64_t now = (uint64_t(std::bit_cast<uint32_t>(eval.mv_scale_x)) << 32) |
                             std::bit_cast<uint32_t>(eval.mv_scale_y);
        if (last_mv_scale.exchange(now, std::memory_order_relaxed) != now)
            DIAG(run_config, "dlss_mv_scale=%.3fx%.3f ctx=%llu render=%ux%u upscale=%ux%u", eval.mv_scale_x,
                 eval.mv_scale_y, static_cast<unsigned long long>(eval.ctx_id), eval.render_width,
                 eval.render_height, eval.output_width, eval.output_height);
    }

    if (!record_eval(hooks, d->command_list, eval)) {
        DIAG(gpu_dlss_failed, "type=ffx_dispatch_record_failed ctx=%llu", static_cast<unsigned long long>(eval.ctx_id));
        return kFfxReturnError;
    }
    return kFfxReturnOk;
}

uint32_t __attribute__((ms_abi)) dlss_ffx_destroy_context(void** context, const void* mem_cb) {
    const DlssSeamHooks hooks = snapshot_hooks();
    OwnedDlssContext* owned = nullptr;
    if (context && *context) {
        auto* cand = static_cast<OwnedDlssContext*>(*context);
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_owned_contexts.find(cand);
        if (it != g_owned_contexts.end() && cand->magic == kOwnedContextMagic) {
            owned = cand;
            g_owned_contexts.erase(it);
        }
    }
    if (owned) {
        const uint64_t id = owned->ctx_id;
        owned->magic = 0;
        delete owned;
        *context = nullptr;
        destroy_backend_ctx(hooks, id);
        DIAG(run_config, "dlss_ctx_retired=%llu", static_cast<unsigned long long>(id));
        return kFfxReturnOk;
    }
    if (hooks.real_destroy)
        return hooks.real_destroy(context, mem_cb);
    return kFfxReturnOk;
}

bool install_dlss_ffx_hooks(host::PeLoader& loader, const host::PeImage& ffx_loader_dll, host::ImportRegistry& registry,
                            std::string& err) {
    DlssSeamHooks hooks{};
    hooks.real_create =
        reinterpret_cast<DlssSeamHooks::FnFfxCreate>(loader.find_export(ffx_loader_dll, "ffxCreateContext"));
    hooks.real_query = reinterpret_cast<DlssSeamHooks::FnFfxQuery>(loader.find_export(ffx_loader_dll, "ffxQuery"));
    hooks.real_dispatch =
        reinterpret_cast<DlssSeamHooks::FnFfxDispatch>(loader.find_export(ffx_loader_dll, "ffxDispatch"));
    hooks.real_destroy =
        reinterpret_cast<DlssSeamHooks::FnFfxDestroy>(loader.find_export(ffx_loader_dll, "ffxDestroyContext"));
    if (!hooks.real_create || !hooks.real_query || !hooks.real_dispatch || !hooks.real_destroy) {
        err = "amd_fidelityfx_loader_xbox.dll missing required FFX exports";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_hooks = hooks;
    }
    registry.bind("amd_fidelityfx_loader_xbox.dll", "ffxCreateContext",
                  reinterpret_cast<void*>(&dlss_ffx_create_context));
    registry.bind("amd_fidelityfx_loader_xbox.dll", "ffxQuery", reinterpret_cast<void*>(&dlss_ffx_query));
    registry.bind("amd_fidelityfx_loader_xbox.dll", "ffxDispatch", reinterpret_cast<void*>(&dlss_ffx_dispatch));
    registry.bind("amd_fidelityfx_loader_xbox.dll", "ffxDestroyContext",
                  reinterpret_cast<void*>(&dlss_ffx_destroy_context));
    return true;
}

uint64_t dlss_seam_query_rt_pool_target_frames(uint32_t output_w, uint32_t output_h) {
    const DlssSeamHooks hooks = snapshot_hooks();
    uint32_t opt_rw = output_w;
    uint32_t opt_rh = output_h;
    float opt_sharp = 0.0f;
    // The title reads this capacity at boot. Hooks can bind before there is a
    // device to query, so budget for Native rather than assuming a low render size.
    const bool known = query_optimal_render(hooks, output_w, output_h, opt_rw, opt_rh, opt_sharp) && opt_rw && opt_rh;
    const uint64_t min_for_render = known ? dlss_rt_pool_frames_for_render(opt_rw, opt_rh)
                                          : dlss_rt_pool_frames_for_render(output_w, output_h);
    uint64_t target = kDefaultVirtualRtPoolFrames;
    if (const uint64_t mb = g_rt_pool_mb.load(std::memory_order_relaxed); mb != 0)
        target = mb * 16ull; // 1 MiB = 16 x 64 KiB physical pages
    return std::max(target, min_for_render);
}

void dlss_seam_set_rt_pool_mb(uint32_t mb) {
    g_rt_pool_mb.store(mb, std::memory_order_relaxed);
}

void dlss_seam_set_on_create_callback(void (*fn)()) noexcept {
    g_on_create_cb.store(fn, std::memory_order_release);
}

void __attribute__((ms_abi)) dlss_fsr_slot15_reuse_history(void* self) {
    // Stock gfxFsrUpscaler_SetHistoryAsAlternateOutput (0x1428f0700):
    //   mov rdx, [rcx + 0x150]  ; self->history_target
    //   add rcx, 0x58           ; &self->result
    //   jmp gfxUpscaleResult_SetAlternateOutputRt (0x140459680: mov [rcx + 0x30], rdx)
    if (!self)
        return;
    auto* bytes = static_cast<uint8_t*>(self);
    void* history_target = nullptr;
    std::memcpy(&history_target, bytes + 0x150, sizeof(history_target));
    std::memcpy(bytes + 0x58 + 0x30, &history_target, sizeof(history_target));
    auto* ffx_ctx_ptr = reinterpret_cast<void* const*>(bytes + 0x128);
    (void)dlss_seam_on_history_reuse(ffx_ctx_ptr, history_target);
}

bool dlss_seam_on_history_reuse(void* const* context, void* history_target) {
    const DlssSeamHooks hooks = snapshot_hooks();
    OwnedDlssContext* owned = find_owned_context(context);
    if (!owned)
        return false;
    uint64_t ctx_id = 0;
    uint64_t dispatches = 0;
    bool was_reusing = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (g_owned_contexts.find(owned) == g_owned_contexts.end() || owned->magic != kOwnedContextMagic)
            return false;
        ctx_id = owned->ctx_id;
        dispatches = owned->dispatch_count;
        was_reusing = owned->history_reused_since_dispatch;
        owned->history_reused_since_dispatch = true;
        ++owned->history_reuse_frames;
    }
    if (!history_target || dispatches == 0) {
        DIAG(gpu_dlss_failed, "type=fsr_slot15_unpopulated_history ctx=%llu has_target=%d dispatches=%llu",
             static_cast<unsigned long long>(ctx_id), int(history_target != nullptr),
             static_cast<unsigned long long>(dispatches));
        note_seam_hook_drop(hooks, "sr_eval", "slot15_unpopulated_history");
    } else if (!was_reusing) {
        DIAG(gpu_dlss_status, "what=history_reuse_enter ctx=%llu dispatches=%llu",
             static_cast<unsigned long long>(ctx_id), static_cast<unsigned long long>(dispatches));
    }
    return true;
}

void dlss_seam_set_camera_reader(bool (*fn)(host::gfx::CameraMatricesSnapshot& out)) noexcept {
    g_camera_reader.store(fn, std::memory_order_release);
}

void dlss_seam_set_session_loading_detector(bool (*fn)()) noexcept {
    g_session_loading_detector.store(fn, std::memory_order_release);
}

void dlss_seam_configure_rt_pool_target(uint64_t** ptr_slot, uint64_t frame_count) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_rt_pool_ptr_slot = ptr_slot;
    g_rt_pool_target_frames = frame_count;
}

void dlss_seam_set_hooks_for_test(const DlssSeamHooks& hooks) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_hooks = hooks;
}

void dlss_seam_set_rt_pool_target_for_test(uint64_t** ptr_slot, uint64_t frame_count) {
    dlss_seam_configure_rt_pool_target(ptr_slot, frame_count);
}

void dlss_seam_reset_for_test() {
    std::lock_guard<std::mutex> lk(g_mu);
    for (OwnedDlssContext* c : g_owned_contexts) {
        c->magic = 0;
        delete c;
    }
    g_owned_contexts.clear();
    g_hooks = {};
    g_rt_pool_ptr_slot = nullptr;
    g_rt_pool_target_frames = kStockSeriesXRtPoolFrames;
    g_rt_pool_frames.clear();
    g_logged_first_dispatch.store(false, std::memory_order_relaxed);
    g_last_sizing_key.store(0, std::memory_order_relaxed);
}

size_t dlss_seam_owned_context_count_for_test() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_owned_contexts.size();
}

// vkx (tools/port_handler_sources.py): install_dlss_ffx_hooks one import at a time, for a host that binds the title's
// imports itself. Takes amd_fidelityfx_loader_xbox.dll's export `name`; returns the wrapper to bind in its place, or
// nullptr.
void* dlss_ffx_wrap_import(const char* name, void* real) noexcept {
    const std::string_view n = name ? name : "";
    if (!real)
        return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    if (n == "ffxCreateContext")
        return g_hooks.real_create = reinterpret_cast<DlssSeamHooks::FnFfxCreate>(real),
               reinterpret_cast<void*>(&dlss_ffx_create_context);
    if (n == "ffxQuery")
        return g_hooks.real_query = reinterpret_cast<DlssSeamHooks::FnFfxQuery>(real),
               reinterpret_cast<void*>(&dlss_ffx_query);
    if (n == "ffxDispatch")
        return g_hooks.real_dispatch = reinterpret_cast<DlssSeamHooks::FnFfxDispatch>(real),
               reinterpret_cast<void*>(&dlss_ffx_dispatch);
    if (n == "ffxDestroyContext")
        return g_hooks.real_destroy = reinterpret_cast<DlssSeamHooks::FnFfxDestroy>(real),
               reinterpret_cast<void*>(&dlss_ffx_destroy_context);
    return nullptr;
}
// The four exports install_dlss_ffx_hooks requires.
bool dlss_ffx_wrapped_complete() noexcept {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_hooks.real_create && g_hooks.real_query && g_hooks.real_dispatch && g_hooks.real_destroy;
}

} // namespace host::app
