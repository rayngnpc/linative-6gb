#pragma once

// Private DLSS SR / RR / FG runtime state for VkDeviceContext (pimpl behind `dlss_`).
// Included only by DLSS / present / swapchain translation units and lifecycle unit tests.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "gfx/ngx_dlss.h"
#include "gfx/vk_backend.h"

namespace host::gfx {

namespace vk_detail {

struct ReactiveDescPoolState {
    static constexpr uint32_t kChunkSize = 32;
    static constexpr uint32_t kMaxPools = 16; // up to 512 concurrent in-flight reactive mask dispatches

    struct Acquired {
        uint32_t slot = UINT32_MAX;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    using ChunkAllocator = std::function<bool(VkDescriptorPool& out_pool, VkDescriptorSet out_sets[kChunkSize])>;
    using PoolDestroyer = std::function<void(VkDescriptorPool pool)>;

    mutable std::mutex mutex; // leaf lock (never acquires any other host lock)
    std::vector<VkDescriptorPool> pools;
    std::vector<VkDescriptorSet> sets;
    std::vector<bool> in_use;
    std::deque<uint32_t> free_slots;
    uint32_t in_use_count = 0;
    uint32_t growth_count = 0;
    bool destroyed = false;

    void init_initial_chunk(VkDescriptorPool pool, const VkDescriptorSet initial_sets[kChunkSize]) {
        std::lock_guard<std::mutex> lk(mutex);
        pools.clear();
        sets.clear();
        in_use.clear();
        free_slots.clear();
        in_use_count = 0;
        growth_count = 0;
        destroyed = false;
        pools.push_back(pool);
        sets.reserve(kChunkSize);
        in_use.reserve(kChunkSize);
        for (uint32_t i = 0; i < kChunkSize; ++i) {
            sets.push_back(initial_sets[i]);
            in_use.push_back(false);
            free_slots.push_back(i);
        }
    }

    Acquired acquire(const ChunkAllocator& alloc_chunk) {
        std::lock_guard<std::mutex> lk(mutex);
        if (destroyed)
            return {};
        if (free_slots.empty()) {
            if (!alloc_chunk || pools.size() >= kMaxPools)
                return {};
            VkDescriptorPool new_pool = VK_NULL_HANDLE;
            VkDescriptorSet new_sets[kChunkSize]{};
            if (!alloc_chunk(new_pool, new_sets))
                return {};
            const uint32_t base = static_cast<uint32_t>(sets.size());
            pools.push_back(new_pool);
            sets.reserve(sets.size() + kChunkSize);
            in_use.reserve(in_use.size() + kChunkSize);
            for (uint32_t i = 0; i < kChunkSize; ++i) {
                sets.push_back(new_sets[i]);
                in_use.push_back(false);
                free_slots.push_back(base + i);
            }
            ++growth_count;
        }
        const uint32_t slot = free_slots.front();
        free_slots.pop_front();
        in_use[slot] = true;
        ++in_use_count;
        return {slot, sets[slot]};
    }

    void release(uint32_t slot) noexcept {
        std::lock_guard<std::mutex> lk(mutex);
        if (destroyed || slot >= in_use.size() || !in_use[slot])
            return;
        in_use[slot] = false;
        --in_use_count;
        free_slots.push_back(slot);
    }

    void destroy_all(const PoolDestroyer& destroy_pool) {
        std::vector<VkDescriptorPool> to_destroy;
        {
            std::lock_guard<std::mutex> lk(mutex);
            destroyed = true;
            to_destroy.swap(pools);
            sets.clear();
            in_use.clear();
            free_slots.clear();
            in_use_count = 0;
        }
        if (destroy_pool) {
            for (VkDescriptorPool p : to_destroy)
                if (p != VK_NULL_HANDLE)
                    destroy_pool(p);
        }
    }
};

struct ReactiveDescLease {
    std::weak_ptr<ReactiveDescPoolState> state;
    std::atomic<uint32_t> slot{UINT32_MAX};

    ReactiveDescLease(std::weak_ptr<ReactiveDescPoolState> st, uint32_t s) noexcept : state(std::move(st)), slot(s) {}

    void release() noexcept {
        const uint32_t s = slot.exchange(UINT32_MAX, std::memory_order_acq_rel);
        if (s == UINT32_MAX)
            return;
        if (auto st = state.lock())
            st->release(s);
    }

    ~ReactiveDescLease() { release(); }
};

} // namespace vk_detail

struct VkDeviceContext::DlssState {
    static constexpr uint32_t kRrUnpackDescRing = 32;
    static constexpr uint32_t kMaxFgMultiFrames = 5; // up to 6x MFG (5 generated + 1 real)

    NgxDlss ngx_dlss;
    vk_detail::DlssTestOps* test_ops = nullptr;
    mutable std::mutex camera_mu;
    vk_detail::CameraMatricesSnapshot camera_matrices{};
    // Lock hierarchy (strict DAG, zero B1 deadlock risk):
    //   mutex -> wait_idle/run_now/flush_gpu_memory -> q0_submit_mutex_
    //         -> eval_mutex -> fg_hudless_state_mutex -> NgxDlss::ngx_mutex_
    mutable std::mutex mutex;
    mutable std::mutex eval_mutex;
    uint64_t sr_ctx_id = 0;
    uint64_t rr_ctx_id = 0;
    DlssSrCreateParams sr_create_params{};
    DlssRrCreateParams rr_create_params{};
    std::atomic<bool> sr_pending_destroy{false};
    std::atomic<bool> sr_fallback_needed{false};
    uint64_t sr_destroy_serial = 0;
    bool sr_needs_first_eval_reset = false;
    bool rr_needs_first_eval_reset = false;
    DlssFgCreateParams fg_create_params{};
    std::atomic<uint64_t> sr_eval_count{0};
    std::atomic<uint64_t> rr_capture_count{0};
    std::atomic<uint64_t> rr_eval_count{0};
    std::atomic<uint64_t> fg_hudless_capture_count{0};
    std::atomic<uint64_t> fg_hdr_hudless_capture_count{0};
    std::atomic<uint64_t> fg_hudless_unwritten_count{0};
    std::atomic<uint64_t> rr_pre_transp_capture_count{0};
    std::atomic<uint64_t> rr_pre_transp_bound_count{0};
    std::atomic<uint64_t> rr_pre_transp_mismatch_count{0};
    std::atomic<uint64_t> rr_synth_reactive_count{0};
    std::atomic<uint64_t> sr_create_count{0};
    std::atomic<uint64_t> rr_create_count{0};
    std::atomic<uint64_t> fg_create_count{0};
    std::atomic<uint64_t> nr_create_count{0};
    std::atomic<uint64_t> nr_eval_count{0};
    DlssNrCreateParams nr_create_params{};
    bool nr_needs_first_eval_reset = true;
    bool nr_logged_first_eval = false;
    bool nr_fail_logged = false;
    // Host-owned DLSS 5 NR working images & HDR/sRGB compute bridge pipelines (untouched when dlss_nr == false).
    VkDescriptorSetLayout nr_hdr_encode_dsl = VK_NULL_HANDLE;
    VkPipelineLayout nr_hdr_encode_layout = VK_NULL_HANDLE;
    VkPipeline nr_hdr_encode_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool nr_hdr_encode_pool = VK_NULL_HANDLE;
    VkDescriptorSet nr_hdr_encode_sets[32]{};
    uint32_t nr_hdr_encode_set_cursor = 0;
    VkDescriptorSetLayout nr_hdr_decode_dsl = VK_NULL_HANDLE;
    VkPipelineLayout nr_hdr_decode_layout = VK_NULL_HANDLE;
    VkPipeline nr_hdr_decode_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool nr_hdr_decode_pool = VK_NULL_HANDLE;
    VkDescriptorSet nr_hdr_decode_sets[32]{};
    uint32_t nr_hdr_decode_set_cursor = 0;
    std::shared_ptr<vk_detail::FgImage> nr_work_sdr;   // guarded by mutex
    std::shared_ptr<vk_detail::FgImage> nr_work_ratio; // guarded by mutex
    struct NrGuidanceSnapshot {
        std::shared_ptr<vk_detail::FgImage> depth;
        std::shared_ptr<vk_detail::FgImage> mv;
        uint32_t render_w = 0;
        uint32_t render_h = 0;
        float mv_scale_x = 1.0f;
        float mv_scale_y = 1.0f;
        bool depth_inverted = true;
        bool reset = false;
        uint64_t enqueue_frame = UINT64_MAX;
    };
    NrGuidanceSnapshot nr_guidance{};                        // guarded by eval_mutex
    std::shared_ptr<vk_detail::FgImage> nr_depth_copy_close; // used only when dlss_nr && !dlss_fg
    std::shared_ptr<vk_detail::FgImage> nr_mv_copy_close;    // used only when dlss_nr && !dlss_fg
    mutable std::mutex nr_guidance_imgs_mutex;
    std::shared_ptr<vk_detail::FgImage> nr_depth_copy_pub;
    std::shared_ptr<vk_detail::FgImage> nr_mv_copy_pub;
    bool sr_caps_cache_valid = false;
    uint32_t sr_caps_cache_tw = 0;
    uint32_t sr_caps_cache_th = 0;
    uint32_t sr_caps_cache_max_rw = 0;
    uint32_t sr_caps_cache_max_rh = 0;
    DlssQualityMode sr_caps_cache_quality = DlssQualityMode::MaxQuality;
    bool fg_metering_active = false; // owned by gfx_submit
    bool fg_metering_logged = false; // owned by gfx_submit

    // Host-owned unpacked G-buffer images & classic Vulkan compute pipelines for DLSS 4 Ray Reconstruction.
    VkDescriptorSetLayout rr_unpack_dsl = VK_NULL_HANDLE;
    VkPipelineLayout rr_unpack_layout = VK_NULL_HANDLE;
    VkPipeline rr_unpack_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool rr_unpack_pool = VK_NULL_HANDLE;
    VkDescriptorSet rr_unpack_sets[kRrUnpackDescRing]{};
    uint32_t rr_unpack_set_cursor = 0;
    VkDescriptorSetLayout rr_reactive_dsl = VK_NULL_HANDLE;
    VkPipelineLayout rr_reactive_layout = VK_NULL_HANDLE;
    VkPipeline rr_reactive_pipeline = VK_NULL_HANDLE;
    std::shared_ptr<vk_detail::ReactiveDescPoolState> rr_reactive_desc_state;
    std::shared_ptr<vk_detail::FgImage> rr_diffuse_albedo;      // owned by Close() under mutex
    std::shared_ptr<vk_detail::FgImage> rr_specular_albedo;     // owned by Close() under mutex
    std::shared_ptr<vk_detail::FgImage> rr_normals_roughness;   // owned by Close() under mutex
    std::shared_ptr<vk_detail::FgImage> rr_specular_hit_dist;   // owned by Close() under mutex
    std::shared_ptr<vk_detail::FgImage> rr_color_before_transp; // owned by Close() under mutex
    std::shared_ptr<vk_detail::FgImage> rr_reactive_mask;       // owned by Close() under mutex
    // Exact captured RR images committed by gfx_submit (guarded by eval_mutex).
    std::shared_ptr<vk_detail::FgImage> rr_captured_images[4];
    std::shared_ptr<vk_detail::FgImage> rr_captured_pre_transp;
    VkImage rr_pre_transp_src_image = VK_NULL_HANDLE;
    bool rr_capture_valid = false;
    uint64_t rr_capture_frame = 0;
    bool rr_capture_seen_any = false;
    bool rr_capture_has_hit_dist = false;
    bool rr_pre_transp_valid = false;
    uint64_t rr_pre_transp_frame = 0;
    bool rr_pre_transp_seen_any = false;
    bool rr_pre_transp_mismatch_logged = false;
    std::atomic<bool> fg_image_fail_logged{false};
    bool fg_hudless_fail_logged = false;
    bool fg_hudless_logged_live = false; // guarded by fg_hudless_state_mutex
    bool rr_pre_transp_fail_logged = false;
    bool rr_pre_transp_logged_live = false;
    uint32_t rr_capture_w = 0;
    uint32_t rr_capture_h = 0;
    uint32_t rr_pre_transp_w = 0;
    uint32_t rr_pre_transp_h = 0;
    bool rr_logged_first_eval = false;

    VkDescriptorSetLayout fg_hdr_hudless_dsl = VK_NULL_HANDLE;
    VkPipelineLayout fg_hdr_hudless_layout = VK_NULL_HANDLE;
    VkPipeline fg_hdr_hudless_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool fg_hdr_hudless_pool = VK_NULL_HANDLE;
    VkDescriptorSet fg_hdr_hudless_sets[kRrUnpackDescRing]{};
    uint32_t fg_hdr_hudless_set_cursor = 0;

    std::shared_ptr<const vk_detail::FgBundle> close_fg_bundle;     // guarded by mutex
    uint64_t fg_handle_generation = 0;                              // guarded by mutex
    std::shared_ptr<vk_detail::FgImage> fg_hudless_close;           // guarded by mutex
    mutable std::mutex fg_bundle_mutex;                             // leaf lock for published_fg_bundle
    std::shared_ptr<const vk_detail::FgBundle> published_fg_bundle; // guarded by fg_bundle_mutex
    uint64_t active_fg_generation = 0;                              // owned by gfx_submit
    mutable std::mutex fg_hudless_state_mutex;
    std::deque<vk_detail::FgHudlessEntry> fg_hudless_queue;  // guarded by fg_hudless_state_mutex
    bool fg_hudless_seen_any = false;                        // guarded by fg_hudless_state_mutex
    D3D12Rect last_present_src_rect{};                       // guarded by fg_hudless_state_mutex
    vk_detail::DlssFgLastEvalForTest fg_last_eval{};         // guarded by eval_mutex
    std::deque<vk_detail::FgCapturedMeta> fg_captured_queue; // owned by gfx_submit, keyed by enqueue_frame
    struct FgFrameCamera {
        uint64_t frame = 0; // enqueue_frame (0-based) matching PresentPayload::cur_frame
        float world_to_view[16]{};
        float view_to_clip[16]{}; // unjittered row-major ViewToClip
        bool valid = false;
    };
    std::deque<FgFrameCamera> fg_camera_queue; // owned by gfx_submit, keyed by enqueue_frame
    FgFrameCamera fg_prev_camera{};            // owned by gfx_submit, cleared on fg_reset / fg skip / destroy
    std::atomic<bool> fg_needs_reset{true};    // set by swapchain resize / 2D frames; consumed on submit
    uint64_t fg_backbuffer_frame_id = 0;       // owned by gfx_submit
    uint64_t fg_window_start_ns = 0;           // owned by gfx_submit
    uint64_t fg_window_real = 0;
    uint64_t fg_window_generated = 0;
    uint64_t fg_window_skipped = 0;
    std::vector<PresentedImageReadback> pending_fg_readbacks; // owned by gfx_present during sync_readback burst
    std::vector<PresentedImageReadback> last_fg_readbacks;    // guarded by readback_mutex

    // Implemented in vk_dlss_rr.cpp (caller holds dlss_->eval_mutex).
    // Synthesizes a reactive mask (BiasCurrentColorMask) from pre/post-transparency HDR color delta via
    // dlss_rr_reactive_comp when no explicit reactive mask was supplied (shared by both DLSS-RR and DLSS-SR).
    // Acquires a retirement-tracked descriptor set and attaches its release to `entry.callbacks` on q0.
    static bool synthesize_reactive_mask_locked(VkDeviceContext& ctx, VkCommandBuffer cmd, Retire& entry,
                                                const DlssImageResource& post_color, uint32_t cur_rw, uint32_t cur_rh,
                                                const std::shared_ptr<vk_detail::FgImage>& pre_transp,
                                                const std::shared_ptr<vk_detail::FgImage>& reactive_dst,
                                                DlssImageResource& out_bias_mask);
    static bool submit_record_evaluate_rr_locked(VkDeviceContext& ctx, VkCommandBuffer cmd,
                                                 const Recording::DlssEvalOp& eval_op, uint64_t enqueue_frame,
                                                 Retire& entry, const std::shared_ptr<vk_detail::FgImage>& rr_diff,
                                                 const std::shared_ptr<vk_detail::FgImage>& rr_spec,
                                                 const std::shared_ptr<vk_detail::FgImage>& rr_norm,
                                                 const std::shared_ptr<vk_detail::FgImage>& rr_hit,
                                                 const std::shared_ptr<vk_detail::FgImage>& rr_pt,
                                                 const std::shared_ptr<vk_detail::FgImage>& rr_react);
};

} // namespace host::gfx
