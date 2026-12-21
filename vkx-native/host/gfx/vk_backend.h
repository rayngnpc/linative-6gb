#pragma once

// The Vulkan side of the graphics layer: one device for the whole host, created before the game reserves memory
// (the GPU memory component needs it from the first XMemVirtualAlloc), the objects the game's interfaces stand for,
// the per-list recordings translated at Close, submission in queue order with retirement, fence publication and
// presentation.

#include <vulkan/vulkan.h>
#include "gfx/q0_pacer.h"
#include "gfx/vk_anti_lag.h"
#include "gfx/present_capture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "diag/frame_spec.h"
#include "diag/timeline.h"
#include "gfx/cmd_recorder.h"
#include "gfx/descriptor_heap.h"
#include "gfx/fault_history.h"
#include "gfx/feature_check.h"
#include "gfx/frame_capture.h"
#include "gfx/gfx_abi.h"
#include "gfx/gpu_detile.h"
#include "gfx/gpu_timeline.h"
#include "gfx/image_reaper.h"
#include "gfx/indirect_sentinel.h"
#include "gfx/interval_index.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/native_binding_abi.h"
#include "gfx/native_buffer_abi.h"
#include "gfx/ngx_dlss.h"
#include "gfx/perf_hud_draw.h"
#include "gfx/pipeline_binary_store.h"
#include "gfx/placed_vram_census.h"
#include "gfx/render_sanity_sentinel.h"
#include "gfx/root_binding.h"
#include "gfx/root_table.h"
#include "gfx/rt_manager.h"
#include "gfx/rt_registry.h"
#include "gfx/runtime_invariants.h"
#include "gfx/safe_page.h"
#include "gfx/translate.h"
#include "gfx/translation_provider.h"
#include "gfx/vk_debug_labels.h"
#include "gfx/vk_low_latency.h"
#include "gfx/vk_nvperf.h"
#include "gfx/vk_present_timing.h"
#include "gfx/vk_swapchain_maint.h"
#include "gfx/xg_layout.h"

#include "gfx/textures/streamed_texture_manager.h"
#include "gfx/vk_backend_types.h"
#include "gfx/vk_buffer_types.h"
#include "gfx/vk_device_types.h"
#include "gfx/vk_diag_types.h"
#include "gfx/vk_native_slots.h"
#include "gfx/vk_pipeline_types.h"
#include "gfx/vk_recording.h"
#include "gfx/vk_resources.h"
#include "gfx/vk_submit_types.h"
#include "gfx/vk_sync_types.h"

namespace host::gfx {

class VkDeviceContext {
  public:
    VkDeviceContext();
    ~VkDeviceContext();
    VkDeviceContext(const VkDeviceContext&) = delete;
    VkDeviceContext& operator=(const VkDeviceContext&) = delete;

    bool initialize(const VkBackendConfig& config);
    void shutdown();

    // ---- identity
    VkInstance instance() const noexcept { return instance_; }
    VkPhysicalDevice physical_device() const noexcept { return phys_; }
    // The device's one application pipeline cache, created before its first pipeline (load_pipeline_cache).
    VkPipelineCache pipeline_cache() const noexcept { return pipeline_cache_; }
    VkDevice device() const noexcept { return device_; }
    PFN_vkCmdPushDataEXT cmd_push_data() const noexcept { return procs_.cmd_push_data; }
    // `bytes` of a GPU-only transfer source and destination buffer (a pooled DEVICE_LOCAL scratch slab, falling back
    // to host-visible memory only under VRAM OOM) kept until `rec` is reset: GPU-to-GPU copies Vulkan defines only
    // through a buffer go through it without touching PCIe / SysRAM.
    VkBuffer recording_transfer_buffer(Recording& rec, uint64_t bytes, uint64_t& offset);
    // Pooled GPU-only scratch buffer usable for indirect dispatch arguments (STORAGE | INDIRECT | BDA), kept until
    // `rec` is reset: the dense argument copy `indirect_args_prep_pipeline` writes (vk_translate_draws.cpp).
    VkBuffer recording_indirect_scratch(Recording& rec, uint64_t bytes, uint64_t& offset, uint64_t& device_address);
    // perf-frametime: a whole persistent slab lent to `rec` until it resets (split geometry's record pools). Slabs come
    // in size classes (persistent_class_bytes: 4, 8, 16, 32, 44, 64 MiB); a request takes a free slab of its
    // class (up to two classes larger) or a new one of its class under the cap. `capacity` (optional): the slab's size.
    VkBuffer recording_persistent_scratch(Recording& rec, uint64_t bytes, uint64_t& offset, uint64_t& device_address,
                                          uint64_t* capacity = nullptr);
    void persistent_scratch_stats(uint64_t& allocs, uint64_t& bytes, uint32_t& in_use, uint64_t& refusals,
                                  uint64_t& early) const;
    // Slabs by size class (4, 8, 16, 32, 44, 64 MiB): count and in use; `trims`: idle smaller slabs freed under cap pressure.
    void persistent_scratch_classes(uint32_t count[6], uint32_t in_use[6], uint64_t* trims = nullptr) const;
    // A slab whose prologue took no draw (so never writes it) goes back before the recording resets.
    void persistent_scratch_return_early(VkBuffer buffer);
    // gate 61 (M4A): the split-geometry record arena, shared by every zero-cut prologue (vk_device_aux.cpp)
    VkBuffer split_record_arena(Recording& rec, uint64_t min_bytes, uint64_t& device_address, uint64_t& capacity,
                                bool* grew = nullptr);
    void split_arena_stats(uint64_t& bytes, uint64_t& growths, uint32_t& retired_alive) const;
    vk_detail::DeviceScratchSlab* create_device_slab(uint64_t cap, const char* what);
    void destroy_device_slab(vk_detail::DeviceScratchSlab* s);
    bool census_arena(uint64_t bytes, uint64_t& device_address, uint8_t*& map); // gate 67 (vk_census.h)
    static constexpr uint64_t kPersistentSlabBytes = 64ull << 20;   // split pools: the largest size class
    static constexpr uint64_t kPersistentMinSlabBytes = 4ull << 20; // the smallest
    // gate 48: 44 MiB between 32 and 64 (g47c: every steady position peaked under 40 MiB; +1/16 headroom fits 44)
    static constexpr uint32_t kPersistentClasses = 6;
    static constexpr uint64_t persistent_class_bytes(uint32_t c) noexcept {
        constexpr uint64_t kMiB[kPersistentClasses] = {4, 8, 16, 32, 44, 64};
        return kMiB[c < kPersistentClasses ? c : kPersistentClasses - 1] << 20;
    }
    VkPipeline indirect_args_prep_pipeline();
    VkPipeline indirect_batch_prep_pipeline();
    using DeviceScratchStats = vk_detail::DeviceScratchStats;
    DeviceScratchStats device_scratch_stats_for_test() const;
    // Memory property flags of the device-scratch slab owning `buf` (0 if not owned by the pool).
    VkMemoryPropertyFlags device_scratch_memory_props_for_test(VkBuffer buf) const;
    // Direct single-pass fullscreen depth-copy pipeline for D32_SFLOAT_S8_UINT <-> D32_SFLOAT (cached by target
    // format).
    VkPipeline depth_copy_pipeline(VkFormat target, VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);
    // Host-owned fullscreen Z-ROP depth pipelines for lowered compute depth-UAV passes (23219, 23554, 26690..26693),
    // cached by (kind, target depth format) alongside one shared NEAREST/CLAMP_TO_EDGE sampler index.
    using DepthZropKind = vk_detail::DepthZropKind;
    VkPipeline depth_zrop_pipeline(DepthZropKind kind, VkFormat target, uint32_t& out_sampler_index);
    // Prebuilds host-owned Z-ROP depth lowering and indirect-arg prep pipelines ahead of play (scheduled during
    // prewarm and guaranteed completed by the boot drain even without a binary store).
    void prebuild_utility_pipelines();
    bool utility_pipelines_prebuilt_for_test() const noexcept;
    void count_direct_depth_copy() noexcept { direct_depth_copies_.fetch_add(1, std::memory_order_relaxed); }
    PFN_vkCmdWriteBufferMarker2AMD cmd_write_buffer_marker() const noexcept { return procs_.cmd_write_buffer_marker; }
    // Breadcrumbs (VK_AMD_buffer_marker): DiagConfig::breadcrumb_mode (Full / List / Off) controls per-op vs list
    // markers.
    using BreadcrumbMode = host::gfx::BreadcrumbMode;
    BreadcrumbMode breadcrumb_mode() const noexcept {
        return BreadcrumbMode(breadcrumbs_.mode.load(std::memory_order_relaxed));
    }
    BreadcrumbMode set_breadcrumb_mode_for_test(BreadcrumbMode mode);
    uint32_t take_breadcrumb_slot(uint32_t rec_id) noexcept;
    void write_breadcrumb(VkCommandBuffer cmd, uint32_t slot, uint32_t value, bool serialize = false) const noexcept;
    void count_breadcrumbs(uint64_t n) const noexcept { breadcrumbs_.recorded.fetch_add(n, std::memory_order_relaxed); }
    void reset_breadcrumb_on_host(uint32_t slot, uint32_t rec_id) noexcept;
    std::array<uint32_t, 2> last_breadcrumb_for_test() const noexcept;
    uint64_t breadcrumbs_recorded_for_test() const noexcept;
    uint64_t breadcrumb_barriers_for_test() const noexcept;
    PFN_vkCmdSetCheckpointNV cmd_set_checkpoint_nv() const noexcept { return procs_.cmd_set_checkpoint_nv; }
    // GFX_DEBUG_LABELS (vk_debug_labels.h) and GFX_NVPERF (vk_nvperf.h).
    const DebugLabels& debug_labels() const noexcept { return debug_labels_; }
    DebugLabels& debug_labels_for_test() noexcept { return debug_labels_; }
    NvPerf& nvperf() noexcept { return nvperf_; }
    // A recorded segment's command buffer, right after vkBeginCommandBuffer and right before vkEndCommandBuffer:
    // its debug label (list r<rec_id> s<seg>) and Nsight Perf range. One predictable branch while both are off.
    // pass/frame (perf-frametime): with GFX_NVPERF range mode the range is named p<pass>#<n> (n: the pass's segments
    // recorded so far in that frame) so a multi-pass collection over consecutive frames merges the same names.
    void open_segment_marks(VkCommandBuffer cb, uint32_t rec_id, uint32_t seg, bool begin_range = true,
                            uint32_t pass = 0xFFFFu, uint64_t frame = 0) const {
        if (__builtin_expect(segment_marks_, 0))
            open_segment_marks_cold(cb, rec_id, seg, begin_range, pass, frame);
    }
    void close_segment_marks(VkCommandBuffer cb, bool end_range = true) const {
        if (__builtin_expect(segment_marks_, 0))
            close_segment_marks_cold(cb, end_range);
    }
    // Tests: re-read whether segments are marked (after debug_labels_for_test changes).
    void refresh_segment_marks() noexcept { segment_marks_ = debug_labels_.on() || nvperf_.ranges(); }
    uint32_t queue_family() const noexcept { return family_; }
    VkQueue queue() const noexcept { return queue_; }
    VkQueue mem_queue() const noexcept { return mem_queue_; }
    VkQueue mb_queue() const noexcept { return mb_queue_; } // gate 73: M-b offload queue (compute family), or null
    VkQueue vk_queue(uint32_t q) const noexcept { return q < vk_queue_count_ ? queues_[q] : queue_; }
    memory::Submitter& submitter() noexcept { return submitter_; }
    ImageReaper& image_reaper() noexcept { return image_reaper_; }
    const ImageReaper& image_reaper() const noexcept { return image_reaper_; }
    textures::StreamedTextureManager* streamed_textures() noexcept { return streamed_textures_.get(); }
    const textures::StreamedTextureManager* streamed_textures() const noexcept { return streamed_textures_.get(); }
    void ensure_detiler_ready() const { ensure_detiler(); }
    bool dedicated_compute() const noexcept { return compute_family_ != UINT32_MAX; }
    bool dedicated_transfer() const noexcept { return transfer_family_ != UINT32_MAX; }
    uint32_t transfer_queue_family() const noexcept { return transfer_family_; }
    uint32_t family_for_queue(uint32_t q) const noexcept {
        return dedicated_compute() && q ? compute_family_ : family_;
    }
    bool validation_enabled() const noexcept { return validation_enabled_; }
    bool sync_validation_enabled() const noexcept { return sync_validation_enabled_; }
    uint32_t validation_error_count() const noexcept { return validation_errors_.load(); }
    uint64_t syncval_error_count() const noexcept { return syncval_errors_.load(std::memory_order_relaxed); }
    uint32_t ngx_dlssg_internal_syncval_count() const noexcept { return ngx_dlssg_internal_syncval_.load(); }
    bool checking_mode() const noexcept;
    bool alias_verifier_enabled() const noexcept;

    // Opt-in checking-mode (--checking / GFX_CHECK_BINDLESS_UAF=1|stop) bindless descriptor & slot-70 eviction
    // invariant detector. Zero overhead when off (single relaxed atomic load on hot paths; no allocations).
    using BindlessCheckMode = host::gfx::BindlessCheckMode;
    using BindlessCheckStats = vk_detail::BindlessCheckStats;
    BindlessCheckMode bindless_check_mode() const noexcept {
        return BindlessCheckMode(bindless_check_mode_.load(std::memory_order_relaxed));
    }
    bool bindless_check_enabled() const noexcept { return bindless_check_mode_.load(std::memory_order_relaxed) != 0; }
    void set_check_log(FILE* f) noexcept;
    void bindless_register_heap(uint64_t start, uint64_t bytes) noexcept;
    void bindless_unregister_heap(uint64_t start, uint64_t bytes) noexcept;
    void bindless_note_unmap(uint64_t va, uint64_t bytes) noexcept;
    void bindless_note_slot70_write(uint64_t dest, uint32_t h);
    void bindless_note_slot_overwrite(uint64_t dest);
    void bindless_note_persistent_slot_freed(uint64_t dest) noexcept;
    void bindless_snapshot_copy_sources(uint64_t src, const void* read_src, uint32_t count,
                                        std::vector<HwDescriptorSlot>& out_slots,
                                        std::vector<uint8_t>& out_src_freed) noexcept;
    void bindless_note_copy_descriptors(uint64_t dst, const void* copied_slots, uint32_t count, uint64_t src = 0,
                                        const uint8_t* pre_captured_src_freed = nullptr);
    void bindless_on_image_evicted(Image* img, Image::EvictionSource src, uint64_t free_gen, uint32_t bound_frame);
    void bindless_on_base_still_mapped_eviction(const Image* img, uint64_t unmap_va, uint64_t unmap_bytes,
                                                uint32_t base_frame);
    void bindless_on_slot70_recreate(uint64_t va, uint32_t new_first_mip, uint64_t free_gen, uint32_t cur_bound_frame);
    void bindless_on_handle_release(const Image* img, uint32_t h);
    void bindless_set_teardown(bool active) noexcept;
    BindlessCheckStats bindless_check_stats() const noexcept;
    std::string format_bindless_check_summary() const;
    void report_bindless_check_summary_once() noexcept;
    void set_bindless_check_mode_for_test(BindlessCheckMode mode);
    void reset_bindless_check_for_test();

    // Checking-mode sampled GPU-vs-CPU texture detile spot-checker (`vk_detile.cpp`).
    // Strictly zero overhead when off (`interval == 0`, default in `--no-checking`): single relaxed atomic load.
    static constexpr uint64_t kMaxDetileSpotCheckBytes = 4ull << 20; // 4 MiB per sampled subresource
    static constexpr uint32_t kMaxDetileSpotCheckPages =
        static_cast<uint32_t>(kMaxDetileSpotCheckBytes / 65536u + 2u); // max 66 pages (~4.1 MiB)
    using DetileSpotCheckStats = vk_detail::DetileSpotCheckStats;
    uint32_t detile_spot_check_interval() const noexcept {
        return detile_spot_check_interval_.load(std::memory_order_relaxed);
    }
    void set_detile_spot_check_interval_for_test(uint32_t interval) noexcept;
    void reset_detile_spot_check_stats_for_test() noexcept;
    void tamper_next_detile_spot_check_for_test() noexcept;
    void set_detile_spot_check_after_prepare_hook_for_test(std::function<void()> hook);
    DetileSpotCheckStats detile_spot_check_stats() const noexcept;
    std::string format_detile_spot_check_summary() const;
    static bool verify_detile_spot_check_bytes(uint64_t image_id, uint64_t guest_va, uint32_t mip, uint32_t slice,
                                               uint32_t dxgi_fmt, uint32_t width, uint32_t height, uint32_t depth,
                                               const uint8_t* gpu_bytes, const uint8_t* cpu_bytes, size_t nbytes,
                                               size_t* out_diff_off = nullptr, uint8_t* out_got = nullptr,
                                               uint8_t* out_want = nullptr);
    bool is_windowed() const noexcept;
    VkExtent2D target_extent() const noexcept;
    const std::string& gpu_name() const noexcept { return gpu_name_; }
    // Opt-in native Vulkan NGX DLSS Super Resolution & Frame Generation lifecycle & queries (100% off when unset).
    const std::shared_ptr<class RadeonFgRuntime>& radeon_fg_runtime() const noexcept { return radeon_fg_; }
    NgxDlss& ngx_for_fg_test();
    bool dlss_sr_active() const noexcept { return dlss_sr_active_; }
    DlssSrMode dlss_sr_mode() const noexcept { return config_.dlss_sr_mode; }
    bool dlss_rr_enabled() const noexcept { return config_.dlss_rr; }
    bool dlss_rr_available() const noexcept { return dlss_rr_available_; }
    bool dlss_rr_active() const noexcept { return dlss_sr_active_ && dlss_rr_available_ && config_.dlss_rr; }
    bool dlss_rr_spatial_bypass_active() const noexcept { return dlss_rr_active() && config_.dlss_rr_spatial_bypass; }
    void set_dlss_rr_spatial_bypass_state_for_test(bool sr_active, bool rr_avail, bool dlss_rr,
                                                   bool spatial_bypass) noexcept {
        dlss_sr_active_ = sr_active;
        dlss_rr_available_ = rr_avail;
        config_.dlss_rr = dlss_rr;
        config_.dlss_rr_spatial_bypass = spatial_bypass;
    }
    bool dlss_nr_enabled() const noexcept { return config_.dlss_nr; }
    bool dlss_nr_active() const noexcept { return dlss_nr_active_; }
    bool dlss_fg_active() const noexcept { return dlss_fg_active_; }
    // vkx: creates each active DLSS feature (SR, RR, an FG handle, NR) once at width x height on a synchronous
    // submission and releases it again, before any frame needs one. Bit 0 SR, 1 FG, 2 RR, 3 NR in created_mask; `why`
    // gets NGX's error for each that failed. False when no DLSS feature is active.
    bool dlss_probe_features(uint32_t width, uint32_t height, uint32_t& created_mask, std::string& why);

    // Live camera matrices latched from grcViewport::Perspective (0x1451d15d0) for DLSS-RR and DLSS-FG.
    using CameraMatricesSnapshot = vk_detail::CameraMatricesSnapshot;
    void update_camera_matrices(const float world_to_view[16], const float view_to_clip[16], float fov_y_deg,
                                float aspect, float near_clip, float far_clip) noexcept;
    CameraMatricesSnapshot camera_matrices() const noexcept;
    DlssFgMode dlss_fg_mode() const noexcept { return config_.dlss_fg_mode; }
    uint32_t dlss_fg_multi_frame_count() const noexcept { return dlss_fg_multi_frame_count_; }
    // the menu's frame-generation switch, live (presents at 1x while paused; FG history resets).
    bool dlss_fg_running() const noexcept { return dlss_fg_active_ && dlss_fg_multi_frame_count_ > 0; }
    void set_fg_user_paused(bool paused) noexcept { fg_user_paused_.store(paused, std::memory_order_release); }
    bool fg_user_paused() const noexcept { return fg_user_paused_.load(std::memory_order_acquire); }
    uint32_t dlss_fg_multi_frame_count_max() const noexcept { return dlss_fg_multi_frame_count_max_; }
    bool dlss_sr_query_optimal(uint32_t output_w, uint32_t output_h, uint32_t& out_render_w, uint32_t& out_render_h,
                               float& out_sharpness) const;
    uint64_t dlss_sr_vram_bytes() const;
    bool dlss_sr_create_context(const DlssContextCreateDesc& desc);
    void dlss_sr_destroy_context(uint64_t ctx_id);
    bool dlss_rr_record_capture(VkCommandBuffer cmd, const DlssRrCaptureDesc& op, VkImageView g0_view,
                                bool g0_sw_srgb_decode, VkImageView g1_view, VkImageView g2_view,
                                VkImageView depth_view, VkImageView hit_view, uint32_t hit_w, uint32_t hit_h,
                                Recording::DlssRrCommit* out_commit = nullptr);
    bool dlss_fg_record_hudless_capture(VkCommandBuffer cmd, Image* display_buf,
                                        const DlssHudlessHdrParams* hdr = nullptr,
                                        VkImageView hdr_src_view = VK_NULL_HANDLE, D3D12Rect* out_src_rect = nullptr,
                                        std::shared_ptr<Recording::FgImage>* out_target = nullptr);
    using DlssFgHudlessHookForTest = std::function<bool(VkCommandBuffer, Image*, const DlssHudlessHdrParams*,
                                                        VkImageView, D3D12Rect*, std::shared_ptr<Recording::FgImage>*)>;
    void set_dlss_fg_hudless_hook_for_test(DlssFgHudlessHookForTest hook) {
        std::lock_guard<std::mutex> lk(dlss_fg_hudless_hook_mu_);
        dlss_fg_hudless_hook_for_test_ = std::move(hook);
    }
    bool has_dlss_fg_hudless_hook_for_test() const {
        std::lock_guard<std::mutex> lk(dlss_fg_hudless_hook_mu_);
        return static_cast<bool>(dlss_fg_hudless_hook_for_test_);
    }
    bool run_dlss_fg_hudless_hook_for_test(VkCommandBuffer cmd, Image* display_buf, const DlssHudlessHdrParams* hdr,
                                           VkImageView hdr_src_view, D3D12Rect* out_src_rect,
                                           std::shared_ptr<Recording::FgImage>* out_target) const {
        DlssFgHudlessHookForTest hook;
        {
            std::lock_guard<std::mutex> lk(dlss_fg_hudless_hook_mu_);
            hook = dlss_fg_hudless_hook_for_test_;
        }
        return hook ? hook(cmd, display_buf, hdr, hdr_src_view, out_src_rect, out_target) : false;
    }
    void dlss_fg_commit_hudless_captures_from_batch(const std::vector<Recording*>& recs,
                                                    const std::vector<uint32_t>& batch_uav_write_slots,
                                                    uint64_t enqueue_frame);
    bool dlss_rr_record_pre_transp_capture(VkCommandBuffer cmd, Image* hdr_color,
                                           Recording::DlssRrPreTranspCommit* out_commit = nullptr);
    bool record_rt_local_shadow_unpack(VkCommandBuffer cmd, Image* src, VkImageView src_view, Image* dst,
                                       VkImageView dst_view, Image* prim_tilemap = nullptr,
                                       VkImageView prim_tilemap_view = VK_NULL_HANDLE, Image* sec_tilemap = nullptr,
                                       VkImageView sec_tilemap_view = VK_NULL_HANDLE, Image* sec_atlas = nullptr,
                                       VkImageView sec_atlas_view = VK_NULL_HANDLE);
    bool dlss_sr_prepare_evaluate(const DlssEvaluateDesc& op, const DlssSrEvalParams& eval_params, Recording* rec,
                                  Recording::DlssEvalOp& out_op);
    void dlss_rr_commit_captures_submit(const std::vector<Recording::DlssRrCommit>& commits, uint64_t enqueue_frame);
    void dlss_rr_commit_pre_transp_captures_submit(const std::vector<Recording::DlssRrPreTranspCommit>& commits,
                                                   uint64_t enqueue_frame);
    bool dlss_sr_submit_record_evaluate(VkCommandBuffer cmd, const Recording::DlssEvalOp& eval_op,
                                        uint64_t enqueue_frame, vk_detail::Retire& entry);
    bool dlss_nr_prepare_evaluate(Image* display_buf, const DlssHudlessHdrParams* hdr, VkImageView src_view,
                                  Recording::DlssNrEvalOp& out_op);
    bool dlss_nr_submit_record_evaluate(VkCommandBuffer cmd, const Recording::DlssNrEvalOp& nr_op,
                                        uint64_t enqueue_frame, vk_detail::Retire& entry);
    // Standalone helper for unit/GPU testing of the DLSS-NR HDR/sRGB encode & inverse-decode compute passes.
    bool dlss_nr_run_hdr_roundtrip_for_test(VkCommandBuffer cmd, VkImageView src_view, VkImage work_sdr_img,
                                            VkImageView work_sdr_view, VkImage ratio_img, VkImageView ratio_view,
                                            uint32_t width, uint32_t height, uint32_t mode,
                                            const DlssHudlessHdrParams& hdr);
    void reap_dlss_destroy(uint64_t completed_ticket);
    // Checking-mode render-target & DLSS-input numerical sanity sentinel (zero overhead when `--no-checking`).
    IndirectSentinel& indirect_sentinel() noexcept { return indirect_sentinel_; }
    std::atomic<bool> batch_exclusion_seen{false};
    std::atomic<bool> held_indirect_scaled_seen{false};
    std::atomic<bool> discard_zero_fill_seen{false};
    RenderSanitySentinel& render_sanity_sentinel() noexcept { return render_sanity_sentinel_; }
    const RenderSanitySentinel& render_sanity_sentinel() const noexcept { return render_sanity_sentinel_; }
    // Checking-mode per-frame DLSS hook freshness & parameter sanity invariants (zero overhead when `--no-checking`).
    bool dlss_hook_check_enabled() const noexcept { return dlss_hook_checker_.enabled(); }
    bool dlss_hudless_enabled() const noexcept { return config_.display.dlss_hudless; }
    bool dlss_rr_pretransp_enabled() const noexcept { return config_.display.dlss_rr_pretransp; }
    // The host's choice after start (vkx: the hook switches, before the title's first frame).
    void set_dlss_rr_pretransp(bool on) noexcept { config_.display.dlss_rr_pretransp = on; }
    DlssHookCheckStats dlss_hook_check_stats() const noexcept { return dlss_hook_checker_.stats(); }
    void note_dlss_hook_drop(const char* hook, const char* reason) noexcept {
        if (__builtin_expect(!dlss_hook_checker_.enabled(), 1))
            return;
        dlss_hook_checker_.note_drop(hook, reason, frame_number());
    }
    void check_dlss_hudless_hdr(const DlssHudlessHdrParams& hdr) noexcept {
        if (__builtin_expect(!dlss_hook_checker_.enabled(), 1))
            return;
        dlss_hook_checker_.check_hudless_hdr(frame_number(), hdr);
    }
    void set_dlss_hook_check_enabled_for_test(bool enabled) noexcept { dlss_hook_checker_.set_enabled(enabled); }
    void reset_dlss_hook_check_for_test() noexcept;
    uint64_t dlss_sr_eval_count() const noexcept;
    uint32_t dlss_sr_render_w() const noexcept { return dlss_sr_render_w_.load(std::memory_order_acquire); }
    uint32_t dlss_sr_render_h() const noexcept { return dlss_sr_render_h_.load(std::memory_order_acquire); }
    uint64_t dlss_rr_capture_count() const noexcept;
    uint64_t dlss_rr_eval_count() const noexcept;
    uint64_t dlss_nr_create_count() const noexcept;
    uint64_t dlss_nr_eval_count() const noexcept;
    uint64_t dlss_fg_hudless_capture_count() const noexcept;
    uint64_t dlss_fg_hdr_hudless_capture_count() const noexcept;
    uint64_t dlss_fg_hudless_unwritten_count() const noexcept;
    void set_swapchain_color_space_for_test(VkColorSpaceKHR cs) noexcept;
    VkImage fg_hudless_image_for_test(uint32_t& out_w, uint32_t& out_h, VkFormat& out_fmt) const noexcept;
    bool fg_hudless_valid_for_test() const noexcept;
    void post_submitter_barrier_for_test(std::function<void()> fn);
    uint64_t q_vk_submitted_for_test(uint32_t q = 0) const noexcept;
    std::unique_lock<std::mutex> lock_dlss_mutex_for_test();
    uint64_t dlss_rr_pre_transp_capture_count() const noexcept;
    uint64_t dlss_rr_pre_transp_bound_count() const noexcept;
    uint64_t dlss_rr_pre_transp_mismatch_count() const noexcept;
    uint64_t dlss_rr_synth_reactive_count() const noexcept;
    uint64_t dlss_sr_create_count() const noexcept;
    uint64_t dlss_rr_create_count() const noexcept;
    uint64_t dlss_fg_create_count() const noexcept;
    // Lock-free one-line DLSS feature counter summary for stop.txt (returns empty when all features are off & 0).
    std::string format_dlss_stop_summary(const SubmitStats& gs) const;
    // Card features at stop (feature_check.h): each feature's chances and uses, and the stop report's Reflex and VRR
    // lines.
    FeatureUseCounters& feature_use() noexcept { return feature_use_; }
    FeatureRunInputs feature_run_inputs() const;
    std::vector<std::string> format_feature_stop_lines() const;
    using DlssFgLastEvalForTest = vk_detail::DlssFgLastEvalForTest;
    DlssFgLastEvalForTest dlss_fg_last_eval_for_test() const noexcept;
    // Blackwell hardware Flip Metering (VK_NV_present_metering).
    bool present_metering_enabled() const noexcept;
    bool present_metering_disabled() const noexcept;
    uint64_t present_metering_batches() const noexcept;
    // Tests: inspect host-owned unpacked DLSS-RR G-buffer VkImages for GPU readback verification.
    using DlssRrImagesForTest = vk_detail::DlssRrImagesForTest;
    DlssRrImagesForTest dlss_rr_images_for_test() const noexcept;
    // Tests: readback of the most recent DLSS FG generated frame(s) captured when sync readback is active.
    std::vector<PresentedImageReadback> last_fg_readbacks() const;
    uint64_t timestamp_frequency_hz() const noexcept { return timestamp_hz_; }
    double timestamp_period_ns() const noexcept { return double(phys_props_.limits.timestampPeriod); }
    // The frame the next present ends (presents so far); the timeline's FrameMark and ledger rows use this numbering.
    uint64_t frame_number() const noexcept { return profile_.frame.load(std::memory_order_relaxed); }
    // The GPU side of the timeline (gpu_timeline.h): submission brackets, calibration, the ledger's GPU half.
    GpuTimeline& gpu_timeline() noexcept { return gpu_timeline_; }
    // ---- channel gpu_op (vk_frame_profile.cpp; perturbing): per-operation GPU stamps on selected frames.
    bool frame_profile_armed(uint64_t& out_frame) const noexcept {
        if (!profile_.armed.load(std::memory_order_relaxed))
            return false;
        out_frame = frame_number();
        return true;
    }
    bool frame_profile_list_close_armed(uint64_t& out_frame) const noexcept {
        if (!profile_.list_close_armed.load(std::memory_order_relaxed))
            return false;
        out_frame = frame_number();
        return true;
    }
    bool frame_profile_lists_only() const noexcept { return profile_.lists_only; }
    bool frame_profile_detail(uint64_t frame) const noexcept {
        if (profile_.detail_frames == 0)
            return false;
        uint64_t base = profile_.detail_base.load(std::memory_order_relaxed);
        if (base == UINT64_MAX) {
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - profile_.start).count();
            if (t < profile_.detail_at_s)
                return false;
            uint64_t expected = UINT64_MAX;
            profile_.detail_base.compare_exchange_strong(expected, frame);
            base = profile_.detail_base.load(std::memory_order_relaxed);
        }
        return frame >= base && frame < base + profile_.detail_frames;
    }
    bool frame_profile_shader_runs() const noexcept { return !profile_.shader_set.empty(); }
    bool frame_profile_matches_shader(uint64_t hash) const noexcept;
    bool frame_profile_drain_compute() const noexcept { return profile_.drain_compute; }
    bool frame_profile_barriers() const noexcept { return profile_.barriers; }
    bool frame_profile_indirect_args() const noexcept { return profile_.indirect_args; }
    void write_profile_ops(const Recording& rec, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket);
    bool start_gpu_op(const char* frames, const char* rows, const char* shader_set = nullptr);
    void stop_gpu_op();
    bool stutter_log_active() const noexcept { return diag::tl::enabled(diag::tl::Ch::phases); }
    uint64_t stutter_threshold_ns() const noexcept {
        return profile_.stutter_threshold_ns.load(std::memory_order_relaxed);
    }
    void log_stutter_event(const char* kind, uint64_t total_ns, const char* detail);
    // Tests: the threshold (and the memory flush's phases, which need their listener).
    void set_stutter_threshold_ns_for_test(uint64_t threshold_ns);
    // The next row of `rec.profile_args`, or UINT32_MAX when it is full or cannot be made.
    uint32_t take_profile_args_row(Recording& rec);
    FrameCapture& frame_capture() noexcept { return frame_capture_; }
    bool conservative_barriers() const noexcept {
        return config_.diag.conservative_barriers || live_conservative_barriers_.load(std::memory_order_relaxed);
    }
    // Interactive F10 diagnostic bisect toggle: flips full ALL_COMMANDS barriers (zero UAV/indirect/segment elision)
    // live while running so visual flicker/corruption can be bisected against barrier hazards in one keypress.
    bool toggle_conservative_barriers() noexcept {
        const bool next = !live_conservative_barriers_.load(std::memory_order_relaxed);
        live_conservative_barriers_.store(next, std::memory_order_release);
        return config_.diag.conservative_barriers || next;
    }
    // Interactive F9 bug-capture hotkey: dumps `backbuffer_frames` consecutive backbuffers (when
    // GFX_DUMP_FRAMES_DIR is set) and arms `pass_frames` consecutive FrameCapture intermediate-pass dumps
    // (when GFX_CAPTURE_DIR is set).
    void trigger_capture_burst(uint32_t backbuffer_frames = 12, uint32_t pass_frames = 2) noexcept {
        if (backbuffer_frames > 0)
            dump_burst_remaining_.store(backbuffer_frames, std::memory_order_release);
        if (pass_frames > 0 && frame_capture_.enabled())
            frame_capture_.arm_next_frames(pass_frames, backbuffer_frames, conservative_barriers());
        // and the next DLSS evaluation's inputs (motion vectors, colour, depth) into the capture folder
        if (pass_frames > 0 && !config_.capture.dir.empty())
            render_sanity_sentinel_.arm_dlss_input_dump(config_.capture.dir);
    }
    FaultHistory& fault_history() noexcept { return fault_history_; }
    const FaultHistory& fault_history() const noexcept { return fault_history_; }
    bool detailed_fault_tracing() const noexcept {
        begin_translate_use_tracking(this);
        return detailed_fault_tracing_.load(std::memory_order_acquire);
    }
    void set_detailed_fault_tracing(bool on);
    QueueSnapshot snapshot_queues() const noexcept;
    uint32_t find_memory_type_public(uint32_t bits, VkMemoryPropertyFlags props) const {
        return find_memory_type(bits, props);
    }
    memory::GpuMemory& gpu_memory() noexcept { return gpu_memory_; }
    // True for guest VAs whose backing row tracks explicit CPU writes in GpuMemory (VideoOnly, FrameSource,
    // arena_cpu_view). Skips proven no-op coherent/GPU-only rows (arena_alias, Row::Shared, CpuHeap, NotGpu without
    // arena_cpu_view).
    bool needs_host_write_bracket(uint64_t va) const noexcept {
        const memory::Classification c = gpu_memory_.classification_of(va);
        if (c.arena_alias)
            return false;
        if (c.arena_cpu_view)
            return true;
        return c.row == memory::Row::FrameSource || c.row == memory::Row::VideoOnly;
    }
    // Standalone 64-byte push-constant layout for non-heap test probes (production pipelines use VK_EXT_descriptor_heap
    // with no pipeline layout).
    VkPipelineLayout program_layout() const noexcept { return program_layout_; }
    const VkBackendConfig& config() const noexcept { return config_; }
    // Tests: change a setting the layer reads as it goes (the PerfConfig switches read at each Close, DiagConfig's).
    // Settings consumed at initialize() (device, queues, memory) do not change after it.
    VkBackendConfig& config_for_test() noexcept { return config_; }
    // Resolves the stage/access masks used by fixup-CB image barriers (narrowed by default, full ALL_COMMANDS when
    // config_.diag.conservative_barriers is set). Exposed so tests can verify both paths directly.
    void fixup_image_barrier_masks(VkPipelineStageFlags2& stages, VkAccessFlags2& write,
                                   VkAccessFlags2& rw) const noexcept;
    std::string describe_code(uint64_t rip) const { return config_.describe_code ? config_.describe_code(rip) : ""; }

    // ---- objects (images, RT pool, views, descriptors, pipelines)
    Image* create_image(const D3D12ResourceDesc& desc, std::string& why, bool streaming = false);
    Image* create_image_rt_pool_deferred(const D3D12ResourceDesc& desc, std::string& why);
    Image* create_image_placed_alias_nonsparse(const D3D12ResourceDesc& desc, uint64_t va, uint64_t backing_bytes,
                                               std::string& why);
    void bind_rt_pool_plan(const RtPlanResult& plan, std::vector<RtPoolBindItem>& items, RtActivePoolState& out_state,
                           const RtPlanResult* legacy = nullptr); // legacy: gate 56 phase-A alias metadata
    // M3: every pass an async-queue batch has run so far (the RT-pool planner's async exclusion)
    void async_pass_mask(uint64_t (&out)[4]) const noexcept;
    void persist_async_pass_mask() const; // M3: the conflict-pass mask, written beside the pipeline store when it grows
    mutable std::atomic<uint64_t> conflict_pass_mask_[4]{}; // M3: async passes that made a pool hand-off wait
    void unregister_rt_pool_buffers(std::span<const uint64_t> vas,
                                    std::span<const std::pair<uint64_t, uint64_t>> ranges = {});
    void retire_pooled_buffer(RtPooledBuffer* buf);
    void free_rt_pool_backing(VkDeviceMemory mem, uint64_t bytes, bool is_placed_alias_group = false) noexcept;
    uint64_t buffer_image_granularity() const noexcept {
        return std::max<uint64_t>(1, phys_props_.limits.bufferImageGranularity);
    }
    uint32_t device_local_memory_type_mask() const noexcept { return device_local_memory_type_mask_; }
    uint64_t query_image_memory_requirements_bytes(const D3D12ResourceDesc& desc) const;
    void query_planned_image_memory_requirements(const D3D12ResourceDesc& desc, RtPlannedMemoryReqs& out);
    void query_planned_buffer_memory_requirements(uint64_t bytes, RtPlannedMemoryReqs& out) const;
    const char* vk_device_name() const noexcept { return phys_props_.deviceName; }
    uint32_t vk_vendor_id() const noexcept { return phys_props_.vendorID; }
    float max_sampler_lod_bias() const noexcept { return phys_props_.limits.maxSamplerLodBias; }
    uint32_t display_width() const noexcept;
    uint32_t display_height() const noexcept;
    PlacedVramCensus& placed_census() noexcept { return placed_census_; }
    const PlacedVramCensus& placed_census() const noexcept { return placed_census_; }
    ImageView* get_view(Image* img, const ViewKey& key, std::string& why);
    // Lazily creates ImageView::view on first RTV/DSV/DLSS attachment use (SRV/UAV views encode directly from
    // VkImageViewCreateInfo under VK_EXT_descriptor_heap and never create a VkImageView).
    // Optional views can supply why to report creation failure instead of stopping the run.
    VkImageView ensure_image_view(ImageView* v, std::string* why = nullptr);
    StableTable<ImageView>& views() noexcept { return views_; }
    // The view's index in the bindless heap as a sampled (storage = false) or storage image, made on first use.
    // Stops loudly when the view's usage does not allow the kind.
    uint32_t heap_index(ImageView* v, bool storage);
    // Encodes a sampled image descriptor (or null descriptor when `key == nullptr`) into `out_bytes`.
    void encode_sampled_view_bytes(const Image* img, const ViewKey* key, std::vector<uint8_t>& out_bytes) const;
    DescriptorHeapStore& descriptor_heaps() noexcept { return heaps_; }
    AntiLag& anti_lag() noexcept { return anti_lag_; }
    Q0Pacer& q0_pacer() noexcept { return q0_pacer_; }
    LowLatencyNv& low_latency() noexcept { return low_latency_; }
    RootTableArena& root_tables() noexcept { return root_tables_; }
    SafePage& safe_page() noexcept { return safe_page_; }
    const SafePage& safe_page() const noexcept { return safe_page_; }
    RtManager& rt_manager() noexcept { return rt_manager_; }
    const RtManager& rt_manager() const noexcept { return rt_manager_; }
    RtManager::Stats rt_stats_lockfree() const noexcept { return rt_manager_stats_lockfree(rt_manager_); }
    std::string format_rt_stats_lockfree() const;
    bool supports_native_rt() const noexcept { return caps_.native_rt; }
    bool supports_native_rt_maintenance1() const noexcept { return caps_.native_rt && caps_.native_rt_maintenance1; }
    bool supports_native_rt_position_fetch() const noexcept { return caps_.native_rt_position_fetch; }
    // Tests: allow exercising S04 native-RT admission/async error paths without terminating the test process.
    void set_rt_stop_on_error_for_test(bool v) noexcept { rt_stop_on_error_.store(v, std::memory_order_release); }
    RtOpResult consume_last_rt_error_for_test();
    bool supports_uniform_control_flow() const noexcept { return caps_.uniform_control_flow; }
    bool supports_conservative_raster() const noexcept { return caps_.conservative_raster; }
    bool supports_mesh_shader() const noexcept { return caps_.mesh_shader; }
    bool supports_image_int64_atomics() const noexcept { return caps_.image_int64_atomics; }
    bool supports_storage_io16() const noexcept { return caps_.storage_io16; }
    bool supports_image_view_min_lod() const noexcept { return caps_.has_image_view_min_lod; }
    void set_image_view_min_lod_for_test(bool v) noexcept { caps_.has_image_view_min_lod = v; }
    bool supports_gpl() const noexcept { return caps_.gpl; }
    bool gpl_fast_linking() const noexcept { return caps_.gpl_fast_linking; }
    bool supports_pipeline_binary() const noexcept { return caps_.pipeline_binary; }
    bool logic_op() const noexcept { return caps_.logic_op; }
    PipelineBinaryStore* binary_store() noexcept { return binary_store_.is_open() ? &binary_store_ : nullptr; }
    uint32_t binary_nvdict_transcoded() const noexcept { return nvdict_.transcoded.load(std::memory_order_relaxed); }
    uint32_t binary_nvdict_unhandled() const noexcept { return nvdict_.unhandled.load(std::memory_order_relaxed); }
    uint64_t device_enable_hash() const noexcept { return device_enable_hash_; }
    PFN_vkCmdSetDepthBias2EXT cmd_set_depth_bias2() const noexcept { return procs_.cmd_set_depth_bias2; }
    PFN_vkCmdSetFragmentShadingRateKHR cmd_set_fragment_shading_rate() const noexcept {
        return procs_.cmd_set_fragment_shading_rate;
    }
    bool vrs() const noexcept { return procs_.cmd_set_fragment_shading_rate != nullptr; }
    bool enables(std::string_view name) const;
    // Measured lazily on first shader translation (denormal_probe.cpp).
    bool flushes_denormals() const;
    bool contracts_const_mul() const;
    bool f2i_saturates() const;
    bool log2_edges_exact() const;
    bool minmax_orders_zero() const;
    bool pack_half_rtz() const;
    uint32_t shift_add_carry_wrong() const;
    bool quad_divergent_implicit_lod() const noexcept { return caps_.quad_divergent_implicit_lod; }
    uint8_t subgroup_32_stages() const noexcept { return caps_.subgroup_32_stages; }
    bool drops_flat_on_per_vertex() const noexcept { return caps_.drops_flat_on_per_vertex; }
    bool float16_szinp() const noexcept { return caps_.float16_szinp; }
    const uint32_t (&denormal_probe_results() const)[3];
    const MeshLimits& mesh_limits() const noexcept { return caps_.mesh_limits; }
    // The GPU detile of console textures (gpu_detile.h), on program_layout(); created lazily on first detile.
    const GpuDetiler& detiler() const {
        ensure_detiler();
        return detiler_;
    }
    // Descriptor-heap compute, graphics, and VK_EXT_graphics_pipeline_library pipelines (vk_pipelines.cpp).
    VkPipeline create_heap_compute_pipeline(const ProgramTranslation& t, std::string& why,
                                            VkPipelineCache cache = VK_NULL_HANDLE,
                                            std::string_view name = "compute pipeline", bool* in_cache = nullptr,
                                            std::vector<PipelineBinaryBlob>* capture_out = nullptr);
    VkPipeline restore_heap_compute_pipeline(const ComputeBinaryRestoreDesc& d,
                                             const std::vector<PipelineBinaryBlob>& blobs, std::string& why);
    VkPipeline create_heap_graphics_pipeline(const HeapGraphicsPipeline& p, std::string& why,
                                             VkPipelineCache cache = VK_NULL_HANDLE, bool* in_cache = nullptr,
                                             std::string_view name = "graphics pipeline",
                                             std::vector<PipelineBinaryBlob>* capture_out = nullptr);
    void census_gfx_twin(const HeapGraphicsPipeline& p, VkPipeline pipe, std::string_view name); // gate 67c
    VkPipeline restore_heap_graphics_pipeline(const HeapGraphicsPipeline& p,
                                              const std::vector<PipelineBinaryBlob>& blobs, std::string& why);
    // VK_EXT_graphics_pipeline_library parts and sub-microsecond fast link (areas/design/pipeline-miss.md).
    VkPipeline create_gpl_vertex_input(const GplVertexInputDesc& d, std::string& why);
    VkPipeline create_gpl_pre_raster(const GplPreRasterDesc& d, std::string& why,
                                     VkPipelineCache cache = VK_NULL_HANDLE, bool* in_cache = nullptr,
                                     std::string_view name = "gpl pre-raster",
                                     std::vector<PipelineBinaryBlob>* capture_out = nullptr);
    VkPipeline restore_gpl_pre_raster(const GplPreRasterDesc& d, const std::vector<PipelineBinaryBlob>& blobs,
                                      std::string& why);
    VkPipeline create_gpl_fragment_shader(const GplFragmentShaderDesc& d, std::string& why,
                                          VkPipelineCache cache = VK_NULL_HANDLE, bool* in_cache = nullptr,
                                          std::string_view name = "gpl fragment",
                                          std::vector<PipelineBinaryBlob>* capture_out = nullptr);
    VkPipeline restore_gpl_fragment_shader(const GplFragmentShaderDesc& d, const std::vector<PipelineBinaryBlob>& blobs,
                                           std::string& why);
    VkPipeline create_gpl_fragment_output(const GplFragmentOutputDesc& d, std::string& why);
    VkPipeline link_gpl_pipeline(const VkPipeline* libs, uint32_t lib_count, std::string& why);
    // gate 69: the census twins of GPL libraries / links (GFX_CENSUS_GFX), around the *_impl builders
    VkPipeline create_gpl_pre_raster_impl(const GplPreRasterDesc& d, std::string& why, VkPipelineCache cache,
                                          bool* in_cache, std::string_view name,
                                          std::vector<PipelineBinaryBlob>* capture_out);
    VkPipeline restore_gpl_pre_raster_impl(const GplPreRasterDesc& d, const std::vector<PipelineBinaryBlob>& blobs,
                                           std::string& why);
    VkPipeline create_gpl_fragment_shader_impl(const GplFragmentShaderDesc& d, std::string& why, VkPipelineCache cache,
                                               bool* in_cache, std::string_view name,
                                               std::vector<PipelineBinaryBlob>* capture_out);
    VkPipeline restore_gpl_fragment_shader_impl(const GplFragmentShaderDesc& d,
                                                const std::vector<PipelineBinaryBlob>& blobs, std::string& why);
    VkPipeline link_gpl_pipeline_impl(const VkPipeline* libs, uint32_t lib_count, std::string& why);
    void census_pr_twin(const GplPreRasterDesc& d, VkPipeline lib);
    void census_fs_twin(const GplFragmentShaderDesc& d, VkPipeline lib);
    // GDK-GFX-01: lightweight cached helper fragment shader (generated once per device) for depth-only draws under
    // OMSetSampleMaskX — reads FragCoord + push offset 144 and demotes masked-out pixels before late depth/stencil.
    const std::vector<uint32_t>& quad_sample_mask_helper_spirv();
    // Tests and tools only: records `record` into a fresh command buffer, submits it on the game queue (under the
    // submit lock, so in queue order) and waits for it. Returns false if any Vulkan call failed.
    bool run_now(const std::function<void(VkCommandBuffer)>& record);
    uint64_t run_now_count_for_test() const noexcept { return run_now_calls_.load(std::memory_order_relaxed); }
    Sampler* get_sampler(const VkSamplerCreateInfo& info, uint64_t key_hash);
    StableTable<Sampler>& samplers() noexcept { return samplers_; }
    QueryPool* create_query_pool(uint32_t d3d_type, uint32_t count);
    // A command pool on `family` (VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT where its buffers restart one by
    // one).
    VkCommandPool make_command_pool(uint32_t family, VkCommandPoolCreateFlags flags);
    VkFormatFeatureFlags2 format_features(VkFormat f) const;
    // VkFormatProperties3::bufferFeatures for typed uniform/storage texel buffer views.
    VkFormatFeatureFlags2 buffer_format_features(VkFormat f) const;
    // Queried robustness, texel-buffer alignment, and descriptor-heap partition capabilities for native buffer views.
    const NativeBufferCaps& native_buffer_caps() const noexcept { return native_buffer_caps_; }
    bool raw_access_chains_enabled() const noexcept { return caps_.raw_access_chains_ok; }
    bool subgroup_partitioned_enabled() const noexcept { return caps_.subgroup_partitioned_ok; }
    uint8_t xlat_fast_math_mode() const noexcept { return config_.perf.xlat_fast_math; }
    bool pgo_user_data_const_enabled() const noexcept { return config_.perf.pgo_user_data_const; }
    bool supports_vulkan_memory_model() const noexcept { return caps_.vulkan_memory_model_ok; }
    bool supports_compute_shader_derivatives() const noexcept { return caps_.compute_shader_derivatives_ok; }
    bool vulkan_memory_model_enabled() const noexcept { return caps_.vulkan_memory_model_ok; }
    bool compute_shader_derivatives_enabled() const noexcept { return caps_.compute_shader_derivatives_ok; }
    uint32_t tier1_xlat_ext_mask() const noexcept;
    bool high_global_priority() const noexcept { return caps_.high_global_priority; }
    bool zero_init_device_memory() const noexcept { return caps_.zero_init_device_memory_ok; }
    bool maintenance11_enabled() const noexcept { return caps_.maintenance11_ok; }
    bool unused_attachments_enabled() const noexcept { return caps_.unused_attachments_ok; }
    bool eds3_fo_dynamic() const noexcept { return caps_.eds3_fo_dynamic; }
    bool eds3_sample_mask() const noexcept { return caps_.eds3_sample_mask; }
    bool eds2_logic_op() const noexcept { return caps_.eds2_logic_op; }
    uint32_t eds3_fo_mask() const noexcept {
        return (caps_.eds3_fo_dynamic ? 1u : 0u) | (caps_.eds2_logic_op ? 2u : 0u) | (caps_.eds3_sample_mask ? 4u : 0u);
    }
    PFN_vkCmdSetColorBlendEnableEXT cmd_set_color_blend_enable() const noexcept {
        return procs_.cmd_set_color_blend_enable;
    }
    PFN_vkCmdSetColorBlendEquationEXT cmd_set_color_blend_equation() const noexcept {
        return procs_.cmd_set_color_blend_equation;
    }
    PFN_vkCmdSetColorWriteMaskEXT cmd_set_color_write_mask() const noexcept { return procs_.cmd_set_color_write_mask; }
    PFN_vkCmdSetAlphaToCoverageEnableEXT cmd_set_alpha_to_coverage_enable() const noexcept {
        return procs_.cmd_set_alpha_to_coverage_enable;
    }
    PFN_vkCmdSetLogicOpEnableEXT cmd_set_logic_op_enable() const noexcept { return procs_.cmd_set_logic_op_enable; }
    PFN_vkCmdSetLogicOpEXT cmd_set_logic_op() const noexcept { return procs_.cmd_set_logic_op; }
    PFN_vkCmdSetSampleMaskEXT cmd_set_sample_mask() const noexcept { return procs_.cmd_set_sample_mask; }
    bool depth_clip_enable_enabled() const noexcept { return caps_.depth_clip_enable_ext; }
    bool depth_range_unrestricted_enabled() const noexcept { return caps_.depth_range_unrestricted_ext; }
    bool depth_clamp_zero_one_enabled() const noexcept { return caps_.depth_clamp_zero_one_ext; }
    // Both VK_EXT_depth_range_unrestricted and VK_KHR/EXT_depth_clamp_zero_one are required for Z-ROP passes to
    // guarantee full-range IEEE-754 D32 preservation outside [0, 1].
    bool unrestricted_float_depth_zrop_enabled() const noexcept {
        return caps_.depth_range_unrestricted_ext && caps_.depth_clamp_zero_one_ext;
    }
    bool set_depth_clamp_zero_one_for_test(bool enabled) noexcept {
        const bool prev = caps_.depth_clamp_zero_one_ext;
        caps_.depth_clamp_zero_one_ext = enabled;
        return prev;
    }
    bool shader_output_layer_enabled() const noexcept { return caps_.shader_output_layer; }
    bool non_seamless_cube_map_enabled() const noexcept { return caps_.non_seamless_cube_map_ext; }
    bool border_color_swizzle_enabled() const noexcept { return caps_.border_color_swizzle_ext; }
    DisplayHdrState display_hdr_state() const noexcept;
    bool swapchain_is_hdr10() const noexcept;
    bool swapchain_is_vrr() const noexcept { return display_target_vrr_.load(std::memory_order_acquire); }
    void set_native_display_extent(uint32_t w, uint32_t h) noexcept;
    VkExtent2D native_display_extent() const noexcept;
    void request_screenshot(std::string png_path);
    // The title's photo mode (vkx_screenshot_take): the next presented frame as a PNG at png_path, waiting up to
    // timeout_ms. 0 written, 1 no frame in time, -2 the frame could not be read back or written, -1 no path.
    int32_t take_screenshot(std::string png_path, uint32_t timeout_ms);
    // Ends a take_screenshot wait for png_path (nothing for F12 or a wait that ended).
    void finish_screenshot(const std::string& png_path, bool written);
    bool zrop_cbv_backing_live(uint64_t address, uint64_t bytes);
    bool supports_copy_memory_indirect() const noexcept {
        return procs_.cmd_copy_memory_indirect_khr != nullptr || procs_.cmd_copy_memory_indirect_nv != nullptr;
    }
    VkQueueFlags copy_memory_indirect_queues() const noexcept { return caps_.copy_memory_indirect_queues; }
    // Record a batched GPU-side indirect memory copy (VK_KHR_copy_memory_indirect / VK_NV_copy_memory_indirect).
    void cmd_copy_memory_indirect(VkCommandBuffer cmd, VkDeviceAddress copy_buffer_addr, uint32_t copy_count,
                                  uint32_t stride, VkAddressCopyFlagsKHR src_flags = 0,
                                  VkAddressCopyFlagsKHR dst_flags = 0) const noexcept;
    uint64_t min_uniform_buffer_offset_alignment() const noexcept {
        return phys_props_.limits.minUniformBufferOffsetAlignment;
    }
    uint32_t max_uniform_buffer_range() const noexcept { return phys_props_.limits.maxUniformBufferRange; }
    uint32_t max_draw_indirect_count() const noexcept { return phys_props_.limits.maxDrawIndirectCount; }
    uint32_t max_framebuffer_layers() const noexcept {
        return std::max<uint32_t>(1u, phys_props_.limits.maxFramebufferLayers);
    }
    uint32_t max_compute_work_group_count_x() const noexcept {
        return std::max<uint32_t>(1u, phys_props_.limits.maxComputeWorkGroupCount[0]);
    }
    // maxComputeWorkGroupCount for each axis (at least 1).
    uint32_t max_compute_work_group_count(int axis) const noexcept {
        return std::max<uint32_t>(1u, phys_props_.limits.maxComputeWorkGroupCount[axis]);
    }
    NativeBufferHeapStats native_buffer_stats() const noexcept;
    std::string format_native_buffer_stats() const;
    uint64_t native_buffer_pressure_evictions() const noexcept {
        return nb_.counters.pressure_evictions.load(std::memory_order_relaxed);
    }
    uint64_t native_buffer_pressure_scan_entries() const noexcept {
        return nb_.counters.pressure_scan_entries.load(std::memory_order_relaxed);
    }
    uint32_t evict_buffer_views_under_pressure_for_test(NativeBufferViewKind kind, uint64_t completed_serial,
                                                        uint32_t target_evict);
    void set_buffer_view_evict_hook_for_test(void (*hook)()) noexcept {
        test_seams_.buffer_view_evict_hook.store(hook, std::memory_order_release);
    }
    static vk_detail::BufferViewCacheKey make_buffer_view_cache_key(const NativeBufferView& v) noexcept {
        return vk_detail::make_buffer_view_cache_key(v);
    }
    static constexpr size_t kBufferViewPoolCount = vk_detail::kBufferViewPoolCount;
    static constexpr size_t buffer_view_pool_index(NativeBufferViewKind kind) noexcept {
        return vk_detail::buffer_view_pool_index(kind);
    }
    uint32_t native_buffer_mapping_gen() const noexcept { return nb_.mapping_gen.load(std::memory_order_acquire); }
    // ---- native binding ABI host writer (vk_native_slots.cpp; contract native_binding_abi.h)
    // The native words (w4..w7) of a buffer SRV/UAV, CBV or AS slot. A view the slot needs but cannot get (partition
    // full, unaligned, a split span) is index 0, the typed null descriptor (counted; gpu.native_slot_view_missing).
    // Populates `meta.view_lo`/`meta.view_hi` with the exact guest VA interval registered in `nb_.view_intervals`.
    // When `out_hold_view` is non-null, retains the acquired NativeBufferView for the caller to release after
    // `note_buffer_slot(meta)` (preventing concurrent pressure eviction of unpinned FrameArena views before tracking).
    native_abi::NativeSlotWords native_buffer_slot_words(BufferSlotMeta& meta,
                                                         NativeBufferView** out_hold_view = nullptr);
    native_abi::NativeSlotWords native_cbv_slot_words(BufferSlotMeta& meta, NativeBufferView** out_hold_view = nullptr);
    native_abi::NativeSlotWords native_as_slot_words(uint64_t tlas_slot_bda) noexcept;
    // Zero-lock, zero-cross-TU FrameArena fast paths for raw/structured buffers and CBVs in
    // `publish_buffer_descriptor_seqlock`: resolves `out_dev_va` and `out_native` directly from cached FrameArena
    // bounds (`ns_.fa_cache`) without AddressDirectory, slot70_mutex, seqlock, or BufferSlotTable. Returns false
    // when [view_va, view_va + bytes) is outside FrameArena, requires an exact CBV fallback, or arena is unready.
    inline bool try_fast_frame_arena_buffer(uint64_t view_va, uint64_t bytes, uint32_t kind, bool writable,
                                            uint32_t stride, uint64_t& out_dev_va,
                                            native_abi::NativeSlotWords& out_native) {
        vk_detail::FrameArenaFastSnapshot snap{};
        if (!read_frame_arena_fast_snapshot(snap) || !snap.arena_ssbo_idx)
            return false;
        uint64_t dev_va = 0;
        if (snap.guest_lo < snap.guest_hi && view_va >= snap.guest_lo && bytes <= snap.guest_hi - snap.guest_lo &&
            view_va - snap.guest_lo <= (snap.guest_hi - snap.guest_lo) - bytes) {
            dev_va = snap.dev_lo + (view_va - snap.guest_lo);
        } else if (snap.suffix_guest_lo < snap.suffix_guest_hi && view_va >= snap.suffix_guest_lo &&
                   bytes <= snap.suffix_guest_hi - snap.suffix_guest_lo &&
                   view_va - snap.suffix_guest_lo <= (snap.suffix_guest_hi - snap.suffix_guest_lo) - bytes) {
            dev_va = snap.suffix_dev_lo + (view_va - snap.suffix_guest_lo);
        } else {
            return false;
        }
        uint32_t offset = 0;
        if (!native_abi::arena_buffer_offset(snap.dev_lo, snap.dev_hi, dev_va, bytes, offset))
            return false;
        auto& hs = ns_.counters.hot[vk_detail::NativeSlotCounters::hot_stripe_index()];
        hs.buffer_slots.fetch_add(1, std::memory_order_relaxed);
        hs.arena_buffer_slots.fetch_add(1, std::memory_order_relaxed);
        out_dev_va = dev_va;
        out_native = native_abi::buffer_words(snap.arena_ssbo_idx, offset, uint32_t(bytes), kind, writable, stride,
                                              /*arena_window=*/true);
        return true;
    }
    inline bool try_fast_frame_arena_cbv(uint64_t view_va, uint64_t bytes, uint64_t& out_dev_va,
                                         native_abi::NativeSlotWords& out_native) {
        if (bytes > native_abi::kCbvWindowBytes)
            return false;
        const uint64_t rounded_bytes = (bytes + 15ull) & ~15ull;
        if (!rounded_bytes || rounded_bytes > native_abi::kCbvWindowBytes)
            return false;
        vk_detail::FrameArenaFastSnapshot snap{};
        if (!read_frame_arena_fast_snapshot(snap) || !snap.window_count)
            return false;
        uint64_t dev_va = 0;
        if (snap.guest_lo < snap.guest_hi && view_va >= snap.guest_lo &&
            rounded_bytes <= snap.guest_hi - snap.guest_lo &&
            view_va - snap.guest_lo <= (snap.guest_hi - snap.guest_lo) - rounded_bytes) {
            dev_va = snap.dev_lo + (view_va - snap.guest_lo);
        } else if (snap.suffix_guest_lo < snap.suffix_guest_hi && view_va >= snap.suffix_guest_lo &&
                   rounded_bytes <= snap.suffix_guest_hi - snap.suffix_guest_lo &&
                   view_va - snap.suffix_guest_lo <= (snap.suffix_guest_hi - snap.suffix_guest_lo) - rounded_bytes) {
            dev_va = snap.suffix_dev_lo + (view_va - snap.suffix_guest_lo);
        } else {
            return false;
        }
        native_abi::CbvWindowPlacement w{};
        if (!native_abi::place_cbv_in_window(snap.dev_lo, snap.dev_hi, dev_va, rounded_bytes, w))
            return false;
        uint32_t idx = 0;
        if (__builtin_expect(w.index < snap.window_count, 1)) {
            if (ns_.windows)
                idx = ns_.windows[w.index].load(std::memory_order_acquire);
        }
        if (__builtin_expect(!idx, 0))
            idx = native_cbv_window(w.index, w.base, w.range);
        if (!idx)
            return false;
        ns_.counters.hot[vk_detail::NativeSlotCounters::hot_stripe_index()].cbv_window_slots.fetch_add(
            1, std::memory_order_relaxed);
        out_dev_va = dev_va;
        out_native = native_abi::cbv_words(idx, w.bias_dwords, uint32_t(rounded_bytes), /*arena_window=*/true);
        return true;
    }
    // A native-v1 pipeline's root view: index | byte offset << 32 (RootBinder; native_binding_abi.h), from the view's
    // game address and the span the translator resolved it to (the address-consult choke point stays there). A view
    // of a persistent buffer comes back in `*retain_out` with a reference the caller hands to its recording, so the
    // index outlives an unmap until the recorded work completes (FrameArena views name the arena SSBO / windows).
    uint64_t native_root_view_words(uint8_t param_type, uint64_t game_address, const memory::GpuSpan& span,
                                    NativeBufferView** retain_out = nullptr);
    // A bound resource heap's words SSBO (set 3 binding 4), made on first use per heap, with a reference for the
    // caller (a recording retains it while it names the index); nullptr for none.
    NativeHeapWords* acquire_native_heap_words(const HeapBinding& heap);
    void release_native_heap_words(uint64_t heap_game_va);
    void note_native_slot_frame() noexcept;
    struct NativeSlotStats {
        uint64_t buffer_slots = 0, cbv_window_slots = 0, cbv_exact_slots = 0, cbv_exact_fallbacks = 0, as_slots = 0,
                 view_missing = 0, views_created = 0, max_frame_views_created = 0, frames = 0, root_views = 0,
                 windows_made = 0, heap_words_made = 0, arena_buffer_slots = 0, pin_budget_refusals = 0;
        uint32_t window_count = 0, ssbo_pins = 0, ssbo_pin_cap = 0;
    };
    NativeSlotStats native_slot_stats() const noexcept;
    std::string format_native_slot_stats() const;
    // `[native-slots] ...` once per run, beside `[buf-ssbo]` (stop / watchdog summary: format_close_lag_stats).
    void log_native_slot_stats();
    // SSBO slots native pins never take: v1's acquire_direct_ssbo_view LRU cache keeps at least these.
    static constexpr uint32_t kNativePinSsboReserve = 8192;
    uint32_t native_ssbo_pin_cap() const noexcept;
    void note_buffer_slot(const BufferSlotMeta& meta);
    uint32_t begin_buffer_slot_copy_guard(uint64_t hint_va, bool& locked_global) noexcept;
    void end_buffer_slot_copy_guard(uint32_t stripe_idx, bool locked_global) noexcept;
    void copy_buffer_slots(uint64_t dst, uint64_t src, uint32_t count, bool caller_holds_writer_guard = false);
    void clear_buffer_slot(uint64_t dest);
    void clear_all_buffer_slots_for_test();
    bool lookup_buffer_slot(uint64_t dest, BufferSlotMeta& out) const;
    uint32_t buffer_slot_count() const noexcept { return nb_.slot_count.load(std::memory_order_acquire); }
    // `out_created`: set when this call made the view (a descriptor write) rather than finding it cached. Also takes
    // DescriptorHeapStore::kUniformBufferViewKind (an exact UBO of at most maxUniformBufferRange bytes). `pin_native`:
    // pin the view for a native binding ABI slot (vk_native_slots.h) under the view cache's lock, atomically with
    // finding or making it, so an unmap's eviction sees the pin; nullptr when an SSBO view would exceed the pin cap.
    NativeBufferView* acquire_native_buffer_view(const BufferSlotMeta& meta, NativeBufferViewKind want_kind,
                                                 uint16_t access_flags = 0, bool* out_created = nullptr,
                                                 bool pin_native = false, uint64_t* out_interval_bytes = nullptr);
    void retire_buffer_view(NativeBufferView* view);
    void retire_buffer_views_batch(NativeBufferView* const* views, size_t count);
    void reap_retired_buffer_views();
    uint64_t context_instance_id() const noexcept { return context_instance_id_; }
    void evict_buffer_views_in_index(const memory::UnmapIntervalIndex& index, BufferViewsUnmapTiming* timing = nullptr);
    void evict_buffer_views_in_ranges(const memory::GpuMemory::UnmapRange* ranges, size_t count,
                                      BufferViewsUnmapTiming* timing = nullptr);
    void evict_buffer_views_in_range(uint64_t va, uint64_t bytes);
    void set_pipeline_native_buffer_slots(const void* pso_key, std::vector<DeclaredBufferSlot> slots);
    bool has_any_pipeline_native_buffer_slots() const noexcept {
        return nb_.has_pipeline_slots.load(std::memory_order_relaxed);
    }
    uint64_t pipeline_native_buffer_slots_gen() const noexcept {
        return nb_.pipeline_slots_gen.load(std::memory_order_acquire);
    }
    bool has_pipeline_native_buffer_slots(const void* pso_key) const;
    bool pipeline_native_buffer_slots(const void* pso_key, std::vector<DeclaredBufferSlot>& out) const;
    // Returns false iff this compute VkPipeline was proven from its SPIR-V to emit zero sampled-image texel reads
    // (OpImageFetch / OpImageSample* / OpImageGather / OpImageSparse*), so depth-storage UAV round-trip elision can
    // distinguish storage-only word-7 UAV accesses from read-only word-0 UAV loads.
    bool compute_pipeline_may_read_sampled(VkPipeline pipe) const noexcept {
        if (!pipe)
            return true;
        std::shared_lock<std::shared_mutex> lk(compute_sampled_read_mu_);
        return compute_no_sampled_read_pipes_.find(pipe) == compute_no_sampled_read_pipes_.end();
    }
    VkFormat device_format(VkFormat f) const noexcept {
        return f == VK_FORMAT_D16_UNORM_S8_UINT && !caps_.d16s8 ? VK_FORMAT_D24_UNORM_S8_UINT : f;
    }
    bool d16s8_standin() const noexcept { return !caps_.d16s8; }
    // Packed 16-bit color RT/UAV stand-in format (R8G8B8A8_UNORM when the device lacks render/storage support);
    // VK_FORMAT_A8_UNORM stays A8 where the card has kA8RenderTargetFeatures for it, else R8_UNORM.
    VkFormat render_format(VkFormat f) const;
    // The VkFormat an image of `desc` is held in on this card (prepare_image): its DXGI format's, a render target's as
    // its pipelines draw it (map_dxgi_render_target_format), widened by render_format for render targets and
    // unordered access.
    VkFormat held_image_format(const D3D12ResourceDesc& desc) const;
    bool format_supports_blend(VkFormat f) const;

    // ---- recordings (any recording thread; per-thread frame-recycled VkCommandPools)
    using CommandPoolLease = std::shared_ptr<CommandPoolChunk>;
    Recording* create_recording(bool compute = false);
    VkCommandBuffer acquire_command_buffer(Recording& rec, bool compute_family, CommandPoolLease* lease = nullptr);
    void release_command_pool_lease(CommandPoolLease& lease) noexcept;
    void release_recording_pools(Recording& rec);
    CommandPoolStats command_pool_stats() const noexcept;
    void release_list(Recording* rec);
    void release_submission(Recording* rec);
    void reset_recording(Recording* rec, bool preserve_close_meta = false);

    // ---- submit side (non-blocking hand-off from RageGpuSubmit to submit_worker_)
    static constexpr uint32_t kMaxQueues = 5;
    static_assert(Image::kWriterMaxQueues == kMaxQueues);
    static constexpr uint32_t kLogicalLanes = 5; // 0: direct/copy, 1..4: async compute 0..3
    static constexpr size_t kMaxPendingSubmitOps = vk_detail::kMaxPendingSubmitOps;
    uint32_t vk_queue_count() const noexcept { return vk_queue_count_; }
    VkSemaphore queue_timeline(uint32_t q) const noexcept {
        return q < vk_queue_count_ ? timelines_[q] : VK_NULL_HANDLE;
    }
    std::mutex& streamed_image_order_mutex() noexcept { return streamed_image_order_mutex_; }
    uint32_t vk_queue_for_lane(uint32_t lane) const noexcept {
        if (lane == 0 || vk_queue_count_ <= 1)
            return 0;
        return 1 + ((lane - 1) % (vk_queue_count_ - 1));
    }
    bool execute(Recording* const* recs, uint32_t count, VkResult* failure, VkCommandBuffer extra = VK_NULL_HANDLE,
                 const VkSemaphoreSubmitInfo* extra_wait = nullptr, uint32_t lane = 0, uint64_t* out_ticket = nullptr);
    void enqueue_gpu_pages_mapped(uint64_t alias_va, std::vector<uint64_t> frames, uint32_t pages,
                                  uint64_t unmap_seq = 0);
    void enqueue_gpu_pages_mapped_atomic(uint64_t alias_va, std::vector<uint64_t> frames, uint32_t pages,
                                         const std::function<uint64_t(uint64_t cur_epoch)>& assign_token);
    void enqueue_gpu_pages_unmapped_batch(
        const std::vector<uint64_t>& vas, const std::vector<uint32_t>& pages,
        const std::function<void(uint64_t cur_epoch, std::vector<uint64_t>& out_seqs)>& assign_seqs);
    uint64_t map_tiles_epoch() const noexcept { return submit_q_.map_tiles_epoch.load(std::memory_order_acquire); }
    void set_submit_worker_paused_for_test(bool paused);
    bool submit_worker_paused_for_test() const noexcept;
    void set_map_tiles_pre_enqueue_hook_for_test(std::function<void()> hook);
    void set_q0_wait_watch_for_test(VkSemaphore sem);
    bool wait_for_q0_wait_value_for_test(uint64_t min_value, uint32_t timeout_ms);
    uint64_t observed_q0_wait_value_for_test() const noexcept;
    memory::SyncPoint flush_gpu_memory();
    void record_empty_list_close() noexcept { close_stats_.lists_closed_empty.fetch_add(1, std::memory_order_relaxed); }
    void record_close_stats(const TranslateStats& ts, bool empty) noexcept;
    void retire_image(Image* img);
    void abandon_recording(Recording* rec);
    void on_memory_unmapped(const std::vector<memory::GpuMemory::UnmapRange>& unmapped);
    using UnmapHook = vk_detail::HookRegistry::UnmapHook;
    uint64_t add_unmap_hook(UnmapHook hook);
    void remove_unmap_hook(uint64_t id);
    uint64_t add_batch_unmap_hook(BatchUnmapHook hook);
    void remove_batch_unmap_hook(uint64_t id);
    using MapTilesUnmapAppliedHook = vk_detail::HookRegistry::MapTilesUnmapAppliedHook;
    uint64_t add_map_tiles_unmap_applied_hook(MapTilesUnmapAppliedHook hook);
    void remove_map_tiles_unmap_applied_hook(uint64_t id);
    void precreate_detile_views(Image* img);
    void defer_image_release(std::vector<Image*> imgs);
    void rebind_heap_index(uint32_t index, ImageView* new_view, Image* old_image, bool storage);
    bool rebind_streamed_heap_slot(uint32_t index, uint64_t expected_alloc_gen, uint64_t update_seq, Image* new_img,
                                   ImageView* new_view, Image* old_img, std::vector<uint8_t> bytes,
                                   VkSemaphore wait_sem = VK_NULL_HANDLE, uint64_t wait_val = 0);
    void publish_recycled_image_slot(uint32_t index, Image* img, const VkImageViewCreateInfo& vci, bool storage);
    void needs_initialisation(Image* img);
    bool enqueue_direct_image_upload(Image* img, const void* src_bytes, uint32_t width, uint32_t height, uint32_t pitch,
                                     uint64_t bytes);
    bool enqueue_direct_image_uploads(const vk_detail::DirectImageUploadRequest* reqs, size_t count);
    bool enqueue_direct_linear_texture_upload(Image* img, const void* src_bytes, uint64_t bytes);
    void set_direct_upload_staging_fail_after_for_test(uint32_t nth) noexcept;
    uint64_t tex_staging_in_flight_for_test() noexcept;
    void set_arena_write_staging_slice_bytes_for_test(uint64_t bytes) noexcept;
    uint64_t arena_write_staging_slices_for_test() const noexcept;
    uint64_t direct_image_upload_count() const noexcept {
        return direct_image_uploads_.load(std::memory_order_relaxed);
    }
    // The view of the colour twin (Image::storage_twin) that stands for `depth_view`'s storage view: at the first
    // call the twin is made, if the image has none, and the view's descriptor written at the storage index the game
    // already holds. Stops loudly for any format other than DXGI 118 (D16_UNORM_S8_UINT).
    ImageView* twin_view(ImageView* depth_view);
    [[noreturn]] void stop_uav_twin_changed(const uint32_t* word7, uint32_t closed_index, uint32_t live_index);
    // Says once, in the log, that the program `pso` names reaches `depth_view`'s image through its storage view.
    void note_twin_program(const void* pso, const ImageView* depth_view);
    Image* storage_twin(Image* img, VkImageAspectFlags plane); // makes it; the caller holds img->views_mutex
    // One-way converting pass pipeline from R16_UNORM twin (read as R16_UINT) into a stand-in depth plane of `target`.
    VkPipeline twin_convert_pipeline(VkFormat target);
    std::string depth_storage_report() const;
    size_t deferred_image_count() const;
    uint64_t deferred_image_bytes() const noexcept { return deferred_image_bytes_.load(std::memory_order_relaxed); }
    void signal_fence(std::shared_ptr<FenceState> fence, uint64_t value, uint32_t lane = 0, uint64_t frame_fence = 0,
                      uint64_t present_submit_seq = 0);
    bool wait_fence(FenceWord* fence, uint64_t value);
    void when_fence_reaches(FenceWord* fence, uint64_t value, std::function<void()> on_complete);
    void signal_fence_cpu(FenceWord* fence, uint64_t value);
    void register_fence(const std::shared_ptr<FenceState>& fence);
    void unregister_fence(const std::shared_ptr<FenceState>& fence);
    // ---- gfxGpuSync timeline semaphores (128 cells), FrameFlag, and CPU-read GPU progress markers
    static constexpr uint32_t kSyncCellCount = vk_detail::kSyncCellCount;
    static constexpr uint64_t kGpuMarkerFramesBytes = vk_detail::kGpuMarkerFramesBytes;
    static void register_active_sync_ctx(VkDeviceContext* ctx) noexcept;
    static void unregister_active_sync_ctx(VkDeviceContext* ctx) noexcept;
    void bind_guest_sync_globals(const uint64_t* sync_cells_ptr_global, const uint64_t* flag_cell_ptr_global,
                                 const uint64_t* marker_frames_ptr_global = nullptr) noexcept;
    void register_sync_cell_table(uint64_t base_va, uint32_t count = kSyncCellCount);
    void register_frame_flag_cell(uint64_t cell_va) noexcept;
    void register_marker_frames_range(uint64_t base_va, uint64_t bytes = kGpuMarkerFramesBytes) noexcept;
    int32_t sync_cell_index(uint64_t va) const noexcept;
    uint64_t sync_cell_generation(uint32_t cell_idx) const noexcept {
        return cell_idx < kSyncCellCount ? sync_cells_.gen[cell_idx].load(std::memory_order_acquire) : 0ull;
    }
    bool is_frame_flag_cell(uint64_t va) const noexcept;
    bool is_host_marker_cell(uint64_t va) const noexcept;
    bool has_sync_cell_registration() const noexcept;
    bool has_frame_flag_registration() const noexcept;
    bool has_marker_frames_registration() const noexcept;
    void note_slot72_fallback_qword_write() noexcept {
        slot72_fallback_qword_writes_.fetch_add(1, std::memory_order_relaxed);
    }
    void note_slot71_fallback_dword_write() noexcept {
        slot71_fallback_dword_writes_.fetch_add(1, std::memory_order_relaxed);
    }
    void reset_sync_cell(uint32_t cell_idx, uint64_t cell_va = 0);
    void publish_frame_flag(uint64_t cell_va, uint64_t generation);
    uint64_t frame_flag_submitted_for_test() const noexcept;
    VkSemaphore sync_cell_semaphore_for_test(uint32_t idx) const noexcept;
    VkSemaphore frame_flag_semaphore_for_test() const noexcept { return sync_cells_.frame_flag_sem; }
    void set_ts_query_hook_for_test(std::function<VkResult(VkDevice, VkQueryPool, uint32_t, uint32_t, uint64_t*)> fn);
    using PresentSchedule = vk_detail::PresentSchedule;
    using PresentFeedback = vk_detail::PresentFeedback;
    void set_present_feedback(PresentFeedback feedback);
    void set_present_unaimed_callback(std::function<void(uint64_t id)> cb);
    using PresentDoneCallback = std::function<void(int32_t hr, bool shown, uint64_t q0_serial)>;
    int32_t enqueue_present(const PresentRequest& req, std::function<PresentSchedule()> accept = {},
                            PresentDoneCallback on_done = {}, uint64_t* out_frame = nullptr,
                            std::function<void(uint64_t present_frame)> on_accepted = {},
                            uint64_t* out_present_submit_seq = nullptr);
    int32_t present(const PresentRequest& req, bool* shown = nullptr,
                    const std::function<PresentSchedule()>& accept = {}, uint64_t* out_present_q0_serial = nullptr);
    uint64_t present_posted_frame() const noexcept { return present_posted_frame_.load(std::memory_order_acquire); }
    uint64_t submitted_q0_serial_for_test() const noexcept { return q_submitted_[0].load(std::memory_order_acquire); }
    void drain_present_worker_for_test() { drain_present_worker(); }
    void wait_present_timeline_drained_for_test();
    void set_present_inflight_wait_hook_for_test(std::function<void()> hook);
    void set_present_recreate_wait_hook_for_test(std::function<void()> hook);
    uint32_t desired_present_ring_capacity() const noexcept;
    uint32_t present_ring_capacity_for_test() const noexcept;
    uint32_t ring_slots_in_use_for_test() const noexcept;
    bool readback_offscreen_for_test(PresentedImageReadback& out);
    void set_swapchain_needs_recreate_for_test(bool v = true) noexcept;
    bool swapchain_needs_recreate_for_test() const noexcept;
    using PresentOverlay = std::function<void(VkCommandBuffer cmd, VkImage target, VkFormat format, uint32_t width,
                                              uint32_t height, uint32_t slot)>;
    void set_present_overlay(PresentOverlay overlay);
    using PresentHudPicture = vk_detail::PresentHudPicture;
    using PresentHud = vk_detail::PresentHud;
    using PresentHudSource = std::function<PresentHud(const PresentHudPicture&)>;
    void set_present_hud(PresentHudSource source);
    using PresentObserver = void (*)(uint64_t frame) noexcept;
    void set_present_observer(PresentObserver obs) noexcept { present_observer_.store(obs, std::memory_order_release); }
    void perf_hud_stats(PerfHudStats& out, bool detail);
    static constexpr uint32_t kDefaultPresentRingSlots = 3;
    static constexpr uint32_t kMaxPresentRingSlots = 12; // up to 6x MFG: 2 * (1 + kMaxFgMultiFrames)
    void set_present_test_hooks(std::function<void()> after_acquire, VkResult forced_result);
    void set_present_submit_hook_for_test(std::function<void()> hook);
    using PresentMeteringProbe = vk_detail::PresentMeteringProbe;
    void set_present_metering_probe_for_test(bool force_enable, std::function<void(const PresentMeteringProbe&)> hook,
                                             bool abort_before_g1 = false);
    void set_window_hidden_for_test(bool hidden) noexcept;
    void set_run_now_hooks_for_test(std::function<void()> on_submitter, std::function<void()> before_wait = {});
    void set_detile_plan_hook_for_test(std::function<void()> hook);
    bool try_lock_q0_submit_for_test();
    std::unique_lock<std::mutex> hold_q0_submit_for_test() { return std::unique_lock<std::mutex>(q0_submit_mutex_); }
    uint64_t posted_queue_serial_for_test(uint32_t q) const { return q_submitted_[q].load(std::memory_order_acquire); }
    uint64_t detile_view_creates() const noexcept { return detile_view_creates_.load(std::memory_order_relaxed); }
    uint64_t detile_view_reuses() const noexcept { return detile_view_reuses_.load(std::memory_order_relaxed); }
    uint64_t detile_cold_view_buffer_fallbacks() const noexcept {
        return detile_cold_view_buffer_fallbacks_.load(std::memory_order_relaxed);
    }
    void arm_test_gate();
    void open_test_gate();
    void set_retire_test_hook(void (*hook)(int)) { test_seams_.retire_hook.store(hook, std::memory_order_release); }
    void set_image_destroy_test_hook(void (*hook)(uint64_t));
    uint64_t reaped_image_count() const noexcept { return image_reaper_.destroyed(); }
    uint64_t image_reaper_pacing_pauses() const noexcept { return image_reaper_.pacing_pauses(); }
    uint64_t image_reaper_submit_yields() const noexcept { return image_reaper_.submit_yields(); }
    uint64_t image_reaper_submit_mid_slice_preempts() const noexcept {
        return image_reaper_.submit_mid_slice_preempts();
    }
    void set_image_reaper_pacing_for_test(size_t slice_size, uint32_t pause_us) noexcept;
    void set_image_reaper_submit_yield_high_water_for_test(size_t high_water) noexcept;
    ImageReaper& image_reaper_for_test() noexcept { return image_reaper_; }
    void flush_image_reaper_for_test() { image_reaper_.flush(); }
    void set_pre_fence_test_hook(std::function<void()> hook);
    void simulate_device_lost_for_test() { publish_device_lost(); }
    void invalidate_mem_wait_trackers() noexcept { mem_wait_epoch_.fetch_add(1, std::memory_order_acq_rel); }
    uint64_t mem_wait_epoch_for_test() const noexcept { return mem_wait_epoch_.load(std::memory_order_acquire); }
    uint32_t detile_fixup_max_cold_views() const noexcept;
    void set_detile_fixup_max_cold_views_for_test(int32_t n) noexcept;
    double worker_threads_cpu_ms();
    void drain_submit_queue_for_test() { drain_submit_worker(0); }
    // Tests (forked child): allow process_execute_op to park on WaitMemory without inline spin, and unpark on demand.
    void set_allow_fork_park_for_test(bool allow) noexcept { allow_fork_park_for_test_ = allow; }
    void try_unpark_lanes_for_test() { try_unpark_lanes(); }
    void notify_parked_lanes() noexcept;
    void wait_idle();
    bool has_inflight_gpu_work() const noexcept;
    uint64_t submitted_serial() const noexcept { return enqueued_serial_.load(std::memory_order_acquire); }
    uint64_t last_execute_ticket() const noexcept {
        return profile_.last_execute_ticket.load(std::memory_order_acquire);
    }
    void wait_serial(uint64_t serial);
    bool wait_queue_serial_timeout(uint32_t q, uint64_t vk_serial, uint64_t timeout_ns,
                                   const std::atomic<bool>* cancel = nullptr);
    uint64_t completed_serial() const noexcept { return completion_.completed_serial(); }
    bool device_lost() const noexcept { return device_lost_.load(std::memory_order_acquire); }
    SubmitStats stats() const;
    using BarrierTelemetry = vk_detail::BarrierTelemetry;
    BarrierTelemetry barrier_telemetry() const noexcept;
    void record_barrier_telemetry(uint64_t narrow, uint64_t full, uint64_t coalesced, uint64_t uav_narrow,
                                  uint64_t state_narrow, uint64_t prod_narrow, uint64_t seg_entry_narrow = 0,
                                  uint64_t seg_entry_skipped = 0, uint64_t clears_fused = 0,
                                  uint64_t indirect_narrow = 0, uint64_t alias_handoff_undef = 0,
                                  uint64_t dont_care_loads = 0) noexcept;
    static constexpr uint32_t kInitialFixupBuffers = vk_detail::kInitialFixupBuffers;
    bool instance_compute_runs_enabled() const noexcept {
        const int32_t ov = cs_inst_.override_flag.load(std::memory_order_relaxed);
        return ov >= 0 ? (ov != 0) : true;
    }
    int32_t set_instance_compute_runs_for_test(int32_t on) noexcept;
    using ComputeInstancingReject = vk_detail::ComputeInstancingReject;
    using ComputeInstancingStats = vk_detail::ComputeInstancingStats;
    void record_compute_instancing(uint64_t runs, uint64_t folded) noexcept {
        if (runs)
            cs_inst_.runs.fetch_add(runs, std::memory_order_relaxed);
        if (folded)
            cs_inst_.folded.fetch_add(folded, std::memory_order_relaxed);
    }
    void record_compute_instancing_reject(ComputeInstancingReject r) noexcept {
        const size_t idx = static_cast<size_t>(r);
        if (idx < static_cast<size_t>(ComputeInstancingReject::Count))
            cs_inst_.reject[idx].fetch_add(1, std::memory_order_relaxed);
    }
    void record_compute_instancing_rejects(
        const uint32_t counts[static_cast<size_t>(ComputeInstancingReject::Count)]) noexcept {
        for (size_t i = 0; i < static_cast<size_t>(ComputeInstancingReject::Count); ++i)
            if (counts[i])
                cs_inst_.reject[i].fetch_add(counts[i], std::memory_order_relaxed);
    }
    void record_compute_instancing_variant() noexcept { cs_inst_.variants.fetch_add(1, std::memory_order_relaxed); }
    ComputeInstancingStats compute_instancing_stats() const noexcept;
    void reset_compute_instancing_stats_for_test() noexcept;
    std::string format_compute_instancing_stats() const;
    void log_compute_instancing_stats();

    using MultiDrawMeshStats = vk_detail::MultiDrawMeshStats;
    void record_multi_draw_mesh(uint64_t runs_folded, uint64_t draws_folded, uint64_t singletons,
                                uint64_t indirect_noncontig) noexcept {
        if (runs_folded)
            ms_multidraw_.runs_folded.fetch_add(runs_folded, std::memory_order_relaxed);
        if (draws_folded)
            ms_multidraw_.draws_folded.fetch_add(draws_folded, std::memory_order_relaxed);
        if (singletons)
            ms_multidraw_.singletons.fetch_add(singletons, std::memory_order_relaxed);
        if (indirect_noncontig)
            ms_multidraw_.indirect_noncontig.fetch_add(indirect_noncontig, std::memory_order_relaxed);
    }
    void record_multi_draw_mesh_variant() noexcept {
        ms_multidraw_.variants_built.fetch_add(1, std::memory_order_relaxed);
    }
    MultiDrawMeshStats multi_draw_mesh_stats() const noexcept;
    void reset_multi_draw_mesh_stats_for_test() noexcept;
    std::string format_multi_draw_mesh_stats() const;
    void log_multi_draw_mesh_stats();
    BarrierCensus barrier_census() const noexcept;
    std::string format_enhanced_barrier_summary_lockfree() const;
    // Lock-free accumulation called from List::Close (zero mutexes on recording threads).
    void record_barrier_census(const BarrierCensus& c) noexcept;
    // Syncs lock-free BarrierCensus atomics into stats_ so stats() reflects them without editing
    // vk_submit.cpp or taking stats_mutex_ inside List::Close.
    void sync_barrier_census_into_submit_stats() noexcept;
    uint64_t format_list_misses() const noexcept { return format_list_misses_.load(std::memory_order_relaxed); }
    uint64_t vram_budget() const noexcept { return vram_budget_; } // what the GPU memory component was given

    // Where device creation spent its time (the game's run: 323-533 ms in D3D12XboxCreateDevice; as-run doc).
    const std::vector<std::pair<const char*, uint64_t>>& setup_timings() const noexcept { return setup_ns_; }

    void set_auto_readback(bool on) noexcept;
    PresentedImageReadback last_readback() const;
    // Tests: configure GFX_DUMP_FRAMES_DIR destination & cadence at run time, and wait for async PPM writes to flush.
    void set_frame_dump_for_test(const std::string& dir, uint64_t every = 100, uint64_t latest_every = 25);
    void wait_frame_dumps_for_test();
    void pump_window_events(int wait_timeout_ms = 0); // the host's main thread (SDL)

  private:
    friend class Image;
    friend struct SubmissionTestAccess;
    friend struct GpuDiagnosticsTest;
    friend struct ReplayPipelineStoreTest;
    friend struct RetireQueueTestAccess;
    friend struct BufferLockDecoupleTestAccess;
    friend struct DlssLifecycleTestAccess;
    friend struct NativeBindingAbiTestAccess;
    friend struct vk_detail::DetileSpotCheckJob;
    friend struct vk_detail::PreparedFixup;
    void destroy_recording(Recording* rec);
    void finish_release(Recording* rec);
    using TexStagingSlab = vk_detail::TexStagingSlab;
    using Retire = vk_detail::Retire;
    using FenceWaiter = vk_detail::FenceWaiter;
    using FixupBuffer = vk_detail::FixupBuffer;
    using FlushWait = vk_detail::FlushWait;
    // Scans for CPU writes begun so far (the memory flush before a submission). What the game wrote before it handed
    // a submission over is on the card once any scan has begun after the hand-over: one scan serves every submission
    // already waiting when it began, so a backlog of submissions costs one scan and not one each.
    std::atomic<uint64_t> cpu_write_scans_started_{0};
    using SubmitOp = vk_detail::SubmitOp;
    using ParkedItem = vk_detail::ParkedItem;
    using MarkerHistory = vk_detail::MarkerHistory;

    bool create_instance_and_device();
    // RADV on a window, MESA_VK_WSI_DEBUG not set by the player: whether its direct swapchain is refused (a probe on a
    // throwaway device, wsi_probe.h), so the instance has to be made again with the driver's copy path. Logs the
    // decision.
    bool wsi_needs_copy_path();
    void configure_bindless_checks() noexcept;
    bool create_boundary_command_buffer(VkCommandPool pool, VkCommandBuffer& cmd);
    bool create_fault_host_command_buffer(VkCommandPool pool, VkCommandBuffer& cmd);
    bool is_gpu_quiescent_locked() const noexcept;
    void drain_faults_if_quiescent();
    void refresh_window_hdr_state() noexcept;
    // gfx.window_state (present_diag.h): the window as created, then each change of what reaches the screen.
    void log_window_created(bool visible, int32_t pixel_w, int32_t pixel_h, VkExtent2D latched, uint64_t wait_ns,
                            bool still_pending);
    void log_window_change(const char* event, bool hidden);
    // gpu.present_picture (present_diag.h), on gfx_present: the sample buffer made on first use, a slot's sample read
    // once its display slot's last submission has finished.
    bool ensure_picture_sampler() noexcept;
    void read_picture_sample(uint32_t display_slot) noexcept;
    bool create_swapchain(uint32_t w, uint32_t h);
    void destroy_swapchain();
    bool create_offscreen_target(uint32_t w, uint32_t h);
    uint32_t find_memory_type(uint32_t bits, VkMemoryPropertyFlags props) const;
    using PendingDescriptorRebind = vk_detail::PendingDescriptorRebind;
    using PendingDirectImageUpload = vk_detail::PendingDirectImageUpload;
    using PreparedDetileBatch = vk_detail::PreparedDetileBatch;
    using DetileSpotCheckJob = vk_detail::DetileSpotCheckJob;
    using PreparedFixup = vk_detail::PreparedFixup;
    PreparedFixup prepare_fixup_detiles(const std::vector<std::pair<Image*, uint32_t>>& stale);
    VkImageView get_or_create_detile_view(Image* img, bool volume, uint32_t bytes_per_element, uint32_t mip,
                                          uint32_t layer);
    // An image ready to go (last reference gone, its GPU work retired): on the completion thread handed to the reaper,
    // elsewhere deleted inline.
    void destroy_image(Image* img);
    // A one-time command buffer, retired by `serial` on `vk_q`, from the command pool of `vk_q`'s queue family
    // (or the universal family when `force_universal` is true, e.g. submit-time NGX DLSS evaluations).
    VkCommandBuffer take_fixup_buffer_locked(uint64_t serial, uint32_t vk_q = 0, bool force_universal = false,
                                             bool force_compute = false);
    VkCommandBuffer
    record_fixup_cb_locked(uint64_t q0_serial, const std::vector<VkImageMemoryBarrier2>& init_barriers,
                           const std::vector<Image*>& stale, PreparedFixup& prepared,
                           const std::vector<PendingDescriptorRebind>& rebinds, Retire& entry,
                           const std::vector<Image*>* init_depth_clears = nullptr,
                           std::vector<memory::ArenaHeap::PendingGpuWrite>* arena_writes = nullptr,
                           std::vector<DescriptorHeapStore::PendingGpuBufferNull>* buffer_nulls = nullptr);
    VkCommandBuffer record_inline_handoff_cb_locked(uint64_t serial, uint32_t vk_q, uint32_t seg_ord,
                                                    const vk_detail::AdmittedBatch::InlineHandoff* items, size_t count);
    VkCommandBuffer record_seg_query_resets_cb_locked(uint64_t serial, uint32_t vk_q, uint32_t seg_ord,
                                                      const std::vector<Recording::Segment::QueryReset>& resets);
    using FixupPlan = vk_detail::FixupPlan;
    using BufferRun = vk_detail::BufferRun;
    using AdmittedBatch = vk_detail::AdmittedBatch;
    // Submit-worker & present-worker helpers:
    using PresentPayload = vk_detail::PresentPayload;
    using PresentRingSlot = vk_detail::PresentRingSlot;
    using DisplaySlot = vk_detail::DisplaySlot;
    using DisplayItem = vk_detail::DisplayItem;
    void submit_worker_loop();
    void present_worker_loop();
    void drain_submit_worker(uint32_t wait_parked_mask);
    void drain_present_worker();
    void wait_present_timeline(uint64_t present_serial);
    void retire_present_through(uint64_t present_serial);
    void drain_hidden_releases(bool wait_all);
    void wait_submit_queue_space_locked(std::unique_lock<std::mutex>& lock, size_t max_depth = 0);
    friend struct vk_detail::PresentPayload;
    void init_present_ring_locked();
    bool reserve_ring_slots_locked(uint32_t count, std::vector<uint32_t>& out);
    void release_ring_slots(std::span<const uint32_t> slots) noexcept;
    void release_ring_slot(uint32_t idx) noexcept { release_ring_slots({&idx, 1}); }
    void destroy_ring_slot(PresentRingSlot& slot) noexcept;
    bool ensure_present_ring_image(uint32_t idx, uint32_t w, uint32_t h, VkFormat fmt, bool need_storage = false);
    void destroy_present_ring();
    void produce_present_on_submit_worker(const std::shared_ptr<PresentPayload>& payload);
    void display_present_on_worker(DisplayItem& item);
    void wait_submit_seq(uint64_t target_seq);
    void wait_image_active_writers(Image* img);
    static constexpr uint8_t kPendUav = 1u << 0;
    static constexpr uint8_t kPendAliased = 1u << 1;
    static constexpr uint8_t kPendUnknown = 1u << 2;
    static constexpr uint8_t kPendDirect = 1u << 3;
    using PendingWriterTarget = vk_detail::PendingWriterTarget;
    using PendingWriterEntry = vk_detail::PendingWriterEntry;
    static void fill_pending_writer_entry(const ParkedItem& item, uint32_t from_rec, uint32_t from_seg,
                                          PendingWriterEntry& out);
    void register_parked_pending_writer(ParkedItem& item);
    void update_parked_pending_writer(ParkedItem& item, uint32_t from_rec, uint32_t from_seg);
    void remove_parked_pending_writer(ParkedItem& item);
    bool wait_pending_writers(const PendingWriterTarget* direct_targets, size_t direct_count,
                              const std::vector<uint32_t>& storage_slots, uint64_t uav_seq, uint64_t aliased_seq,
                              uint64_t unknown_seq, bool& waited_unknown);
    void stamp_image_writer_frontier(Image* img, uint32_t vk_q, uint64_t vk_serial, bool propagate_alias);
    bool run_synchronous(uint32_t q, const std::function<void(VkCommandBuffer)>& record,
                         const uint64_t* writer_q_serial = nullptr);
    static void advance_atomic_max(std::atomic<uint64_t>& dst, uint64_t v) noexcept {
        uint64_t cur = dst.load(std::memory_order_relaxed);
        while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        }
    }
    bool run_now_readback(Image* img, const uint64_t (&writer_q_serial)[kMaxQueues], RetileReadback& out_rb);
    void process_submit_op(SubmitOp& op);
    void process_execute_op(SubmitOp& op);
    void process_signal_op(uint32_t lane, std::shared_ptr<FenceState> fence, uint64_t value, uint64_t frame_fence = 0,
                           uint64_t present_submit_seq = 0, uint64_t signal_tsc = 0);
    void park_lane_item(ParkedItem& item, uint64_t cell_va, uint64_t datum);
    bool admit_batch_segments(ParkedItem& item, uint32_t vk_q, bool allow_park, AdmittedBatch& batch);
    // A lane other than `lane` waits on a cell `seg` writes: parked on it, or (with several queues) queued on another
    // queue with a segment waiting on it. On multi-queue devices the batch ends after `seg` so the peer queue wakes
    // early; on single-queue runs (`vk_queue_count_ == 1`) all lanes share q0 in submission order so splitting is
    // elided unless a later segment in `item` lowers a fallback non-sync-cell marker awaited by a parked lane.
    bool marker_awaited_elsewhere(const Recording::Segment& seg, uint32_t lane, uint32_t vk_q,
                                  const ParkedItem* item = nullptr, uint32_t from_rec = 0, uint32_t from_seg = 0);
    // Single-queue submission coalescing & cork lookahead helpers (caller holds `submit_q_.mutex`).
    bool can_coalesce_execute_op_locked(const SubmitOp& base, const SubmitOp& next, size_t merged_ops) const noexcept;
    bool has_corkable_followup_locked(uint32_t vk_q, bool allow_present) const noexcept;
    // One command buffer resetting exactly the frame-profile queries of `batch.readback_recordings` (none: null).
    VkCommandBuffer record_profile_resets_locked(const AdmittedBatch& batch, uint32_t vk_q, uint64_t vk_serial);
    void flush_and_prepare_fixups(AdmittedBatch& batch, Retire& entry);
    void append_fixup_async_reader_waits_locked(FixupPlan& fixup, std::vector<VkSemaphoreSubmitInfo>& out_waits);
    void fixup_wait_diag(const FixupPlan& fixup, bool need_global, uint64_t waits_before); // gate 55 diagnostic
    // perf-frametime gate 56: async-wait narrowing (GFX_FIXUP_NULL_DEFER, GFX_FIXUP_ARENA_EPOCH; A/B with GFX_WAIT_AB)
    bool wait_narrow_now() const noexcept;
    std::string fixup_diag_label(const FixupPlan& fixup) const; // gate 56 wait-log label
    static bool handoff_log_on() noexcept; // gate 57 diagnostic
    void handoff_log_conflict(const Image* const* imgs, size_t count, const uint64_t (&pass_mask)[4], bool may_read_images,
                              bool may_access_buffers, bool unknown_pass) const;     // narrowing applies to the batch being admitted (always without the A/B)
    bool fixup_nulls_may_drain() noexcept;     // null-defer: drain pending buffer nulls only with every peer idle
    void wait_epoch_on_present() noexcept;     // arena-epoch: peer serials submitted before this frame began
    std::atomic<uint64_t> wait_epoch_serial_[kMaxQueues]{};
    // M3: every pass a batch on an async queue (q1..) has run (from the peer-batch pass masks the hand-off rule uses)
    std::atomic<uint64_t> async_pass_mask_[4]{};
    // M3 timeline null deferral: buffer nulls held until every async queue completed what it had submitted at hold time
    struct NullHold {
        DescriptorHeapStore::PendingGpuBufferNull n;
        uint64_t stamp[kMaxQueues];
        uint64_t frame;
    };
    std::mutex null_hold_mu_;
    std::vector<NullHold> null_hold_;
    std::atomic<uint64_t> null_ctr_[4]{}; // 0 released matured, 1 fallback, 2 peak held, 3 waited (phase A/legacy)
    void fixup_take_buffer_nulls(FixupPlan& fixup);
    uint64_t null_defer_first_frame_ = 0;
    std::atomic<uint64_t> wait_ctr_[8]{}; // 0 nulls deferred, 1 nulls drained idle, 2 nulls forced, 3 arena narrowed, 4 arena kept
    // DIAGNOSTIC (perf-frametime): GFX_WAIT_LOG writer (vk_submit_batch.cpp).
    void waitdiag_write_line(uint64_t vk_serial, uint32_t vk_q, size_t segs, const char* flags,
                             const std::vector<VkSemaphoreSubmitInfo>& waits, const VkSemaphore* mem_sem,
                             const std::string& sigs, const uint64_t* peer_serial);
    void waitdiag_flush();
    uint64_t compute_handoff_peer_wait_serial_locked(uint32_t vk_q, uint32_t qi, uint64_t covered,
                                                     const Image* const* imgs, size_t count) const noexcept;
    void record_peer_batch_meta_locked(uint32_t vk_q, uint64_t vk_serial, const uint64_t (&pass_mask)[4],
                                       bool has_unknown_pass, bool may_read_images, bool may_access_buffers) noexcept;
    bool try_add_mem_timeline_wait_locked(uint32_t vk_q, std::vector<VkSemaphoreSubmitInfo>& out_waits,
                                          VkSemaphore mem_sem, uint64_t value, VkPipelineStageFlags2 stage_mask,
                                          AdmittedBatch::PendingMemWait& out_pending);
    void commit_mem_timeline_wait_locked(uint32_t vk_q, const AdmittedBatch::PendingMemWait& pending) noexcept;
    // The batch's fixup as its own q0 submission and timeline point (always for q1..q4 batches; for q0 batches under
    // peer queue's H1 wait covers the fixup alone, not the q0 batch's own work.
    void submit_standalone_q0_fixup(AdmittedBatch& batch, Retire& entry, bool track_stutter);
    void submit_buffer_nulls_fixup_on_worker();
    void assemble_batch_commands_and_waits_locked(AdmittedBatch& batch, VkCommandBuffer fix_cb, uint64_t vk_serial,
                                                  Retire& entry, std::vector<BufferRun>& away, bool track_stutter,
                                                  uint64_t& fixup_xq_wait, uint64_t& rt_reader_wait_count,
                                                  uint64_t& rt_consumer_waits_elided, uint64_t& tlas_pub_waits_elided);
    // Ordered queue-submission commit seam (defined in vk_submit_internal.h).
    class QueueCommit;

    void submit_admitted_batch_and_retire(AdmittedBatch& batch, QueueCommit& commit, Retire& entry,
                                          std::vector<BufferRun>&& away, bool track_stutter, uint64_t fixup_xq_wait,
                                          uint64_t rt_reader_wait_count, uint64_t rt_consumer_waits_elided,
                                          uint64_t tlas_pub_waits_elided,
                                          std::unique_lock<std::mutex>* streamed_order_lock = nullptr);
    bool try_submit_item(ParkedItem& item, bool allow_park);
    void try_unpark_lanes();
    void check_parked_timeouts();
    using WaitWakeInfo = vk_detail::WaitWakeInfo;
    bool try_resolve_wait(uint32_t consumer_vk_q, uint64_t cell_va, uint64_t datum, uint64_t wait_cell_gen,
                          std::vector<VkSemaphoreSubmitInfo>& out_waits, bool& cross_queue, bool& cpu_wait,
                          bool& completed_elided, bool& is_sync_cell, bool& is_frame_flag, bool& is_fallback,
                          uint64_t (&peer_serial)[kMaxQueues], uint64_t (&dep_serial)[kMaxQueues],
                          WaitWakeInfo* out_wake = nullptr);
    void record_marker_signal(uint64_t cell_va, uint64_t datum, uint32_t vk_queue, uint64_t timeline_value);
    void store_translated_rec_use(uint32_t rec_id, uint64_t rt_seg_mask, bool rt_tail, uint64_t img_seg_mask,
                                  bool img_tail) const noexcept;
    bool lookup_translated_rec_use(uint32_t rec_id, uint64_t& rt_seg_mask, bool& rt_tail, uint64_t& img_seg_mask,
                                   bool& img_tail) const noexcept;
    friend void finish_translate_use_tracking() noexcept;
    void drop_parked_on_loss();
    void note_vk_submitted(uint32_t q, uint64_t value);
    void advance_q_completed(uint32_t q, uint64_t value) noexcept;
    void wait_completion_settled();
    void retire_queue_through(uint32_t q, uint64_t vk_serial);
    void retire_queue_batch(uint32_t q, uint64_t vk_serial);
    void note_peer_execute_enqueued(uint32_t lane, uint32_t vk_q, uint64_t submit_seq, uint64_t exec_frame,
                                    uint32_t rec_id);
    void note_peer_execute_finished(uint64_t submit_seq);
    void note_present_enqueued_for_check(uint64_t present_frame, uint64_t submit_seq);
    uint64_t lookup_present_submit_seq_for_check(uint64_t present_frame) const noexcept;
    void check_frame_fence_peer_inflight(uint32_t retired_lane, uint64_t frame_fence, uint64_t present_submit_seq = 0);
    void wait_queue_serial(uint32_t q, uint64_t vk_serial);
    static constexpr uint64_t kDeviceLossGraceNs = 25'000'000'000ull;
    void report_stall(const char* what, uint32_t q, uint64_t target, uint64_t value);

  public:
    uint64_t device_loss_grace_ns() const noexcept;
    void mark_stale(Image* img, Image::DetileCause cause = Image::DetileCause::Unknown, uint32_t mip_mask = ~0u);
    static uint32_t xg_dirty_mip_mask(const Image& img, const std::vector<std::pair<uint64_t, uint64_t>>& changed);
    using RedetileSource = vk_detail::RedetileSource;
    void note_redetile(RedetileSource s) noexcept {
        detile_telemetry_.redetile_requests[size_t(s)].fetch_add(1, std::memory_order_relaxed);
    }
    void note_unmap_empty_skipped() noexcept {
        detile_telemetry_.unmap_empty_skipped.fetch_add(1, std::memory_order_relaxed);
    }
    void note_unmap_narrow_scoped() noexcept {
        detile_telemetry_.unmap_narrow_scoped.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t redetile_requests(RedetileSource s) const noexcept {
        return detile_telemetry_.redetile_requests[size_t(s)].load(std::memory_order_relaxed);
    }
    void register_placed(Image* img);
    void unregister_placed(Image* img);
    Image* acquire_identical_placed_image(uint64_t guest_va, const D3D12ResourceDesc& desc,
                                          const D3D12ClearValue* clear_value, bool is_rt_pool, bool wants_guest_pixels);
    void set_continue_past_alias_for_test(bool v) noexcept;
    uint64_t alias_diag_logged_count() const noexcept;
    std::vector<vk_detail::AliasTraceEntry> alias_trace_for_test(const Image& read) const;
    Image* find_placed_or_guest_image(uint64_t guest_va);
    void collect_placed_guest_images_at_va(uint64_t guest_va, std::vector<Image*>& out);
    void collect_placed_guest_images_overlapping(uint64_t va, uint64_t bytes, std::vector<Image*>& out);
    bool image_desc_matches_for_sharing(const D3D12ResourceDesc& a, const D3D12ResourceDesc& b) const;
    bool image_view_compatible(const Image& im, const D3D12ResourceDesc& want) const;
    uint64_t canonical_image_desc_hash(uint64_t guest_va, const D3D12ResourceDesc& d) const;
    Image* find_matching_placed_image(uint64_t guest_va, const D3D12ResourceDesc& xg_desc) const;
    void replay_alias_events(const std::vector<Recording::AliasEvent>& events, size_t begin = 0, size_t end = SIZE_MAX);
    void
    collect_slot2_descriptor_accesses(const Recording::Segment& seg, std::vector<memory::Slot2Interval>& out,
                                      std::vector<memory::Slot2PendingDescSlot>* out_pending_slots = nullptr) const;
    void collect_frame_arena_descriptor_accesses(const Recording::Segment& seg, uint32_t& out_ring_mask,
                                                 std::vector<memory::FrameFixedSpan>& out_fixed_spans) const;
    static bool resolve_slot2_desc_image_cb(void* ctx, uint32_t raw_idx, uint64_t& out_gva,
                                            uint64_t& out_bytes) noexcept;
    // Checking: vkx's own read of a pooled image when it presents (the PresentX picture and interface plane, read on
    // the submit worker after the title's work of that frame and any later work already submitted). A peer target's
    // write since the image's own last write is reported like a title read's (rt_pool_checking.cpp). True: reported.
    bool check_present_pool_read(const Image* img, const char* what);
    void replay_pool_access_events(const Recording::Segment& seg, uint32_t vk_q, uint32_t* out_ring_mask = nullptr,
                                   std::vector<memory::FrameFixedSpan>* out_fixed_spans = nullptr, size_t ev_begin = 0,
                                   size_t ev_end = SIZE_MAX, uint32_t* seg_suffix_vsharp_checked_io = nullptr,
                                   std::vector<memory::Slot2Interval>* out_slot2_accesses = nullptr);
    void spoil_nonpool_aliases_locked(const Image& writer);
    void unregister_pool_checking_image(const Image* img) noexcept;
    bool alias_initialised_for_test(const Image* img) const noexcept;
    vk_detail::CheckingAliasState checking_alias_state_for_test(const Image* img) const;
    uint64_t placed_alias_query_visits_for_test() const noexcept;

    using ImageMemoryStats = vk_detail::ImageMemoryStats;
    ImageMemoryStats image_memory_stats(std::unordered_set<uint64_t>* out_guest_ids = nullptr) const noexcept;
    void free_image_memory(Image* img) noexcept;

  private:
    bool prepare_image(const D3D12ResourceDesc& game_desc, Image& img, VkImageCreateInfo& ici,
                       VkImageFormatListCreateInfo& fmt_list, std::string& why) const;
    bool check_image_format_properties(const VkImageCreateInfo& ici,
                                       const VkImageFormatListCreateInfo& fmt_list) const noexcept;
    bool alloc_image_memory(Image* img, const VkMemoryRequirements& req, bool prefer_dedicated, memory::MemClass cls);
    void destroy_image_slabs() noexcept;

    using PlacedAliasGroupKey = vk_detail::PlacedAliasGroupKey;
    mutable std::mutex placed_alias_mutex_;
    std::unordered_map<PlacedAliasGroupKey, std::weak_ptr<RtPoolBacking>, vk_detail::PlacedAliasGroupKeyHash>
        placed_alias_groups_;
    std::atomic<uint64_t> rt_pool_backing_bytes_{0};
    std::atomic<uint64_t> placed_alias_backing_bytes_{0};
    uint32_t device_local_memory_type_mask_ = 0;

    VkPipelineLayout program_layout_ = VK_NULL_HANDLE;
    AntiLag anti_lag_;
    Q0Pacer q0_pacer_;
    LowLatencyNv low_latency_;
    FeatureUseCounters feature_use_;
    std::mutex stale_mutex_;
    vk_detail::HookRegistry hooks_;
    void notify_map_tiles_unmap_applied(uint64_t unmap_seq);
    vk_detail::UnmapProfileStats unmap_prof_;
    std::vector<Image*> stale_; // one reference each
    vk_detail::DetileTelemetryAtomics detile_telemetry_;
    std::vector<Image*> pending_init_;                     // under stale_mutex_; one reference each
    std::vector<PendingDescriptorRebind> pending_rebinds_; // under stale_mutex_; one image reference each
    std::atomic<uint64_t> rebind_seq_{0};
    std::vector<PendingDirectImageUpload> pending_direct_uploads_; // under stale_mutex_; retained image + staging slab
    std::atomic<uint64_t> direct_upload_seq_{0};
    std::atomic<uint64_t> direct_upload_sealed_seq_{0};
    uint64_t mark_direct_upload_epoch() noexcept;
    std::atomic<uint64_t> direct_image_uploads_{0};
    void note_direct_uploads_submitted_locked(const std::vector<PendingDirectImageUpload>& uploads,
                                              uint64_t q0_serial) noexcept;
    void discard_unsubmitted_direct_uploads(std::vector<PendingDirectImageUpload>& uploads) noexcept;
    mutable std::mutex deferred_mutex_;
    std::vector<std::pair<uint64_t, Image*>> deferred_images_; // (serial, image) destroyed once completed
    std::vector<std::pair<uint64_t, RtPooledBuffer*>> deferred_pooled_buffers_;
    std::atomic<uint64_t> deferred_min_ticket_{UINT64_MAX};
    // Detiles a stale image over game memory into a pooled staging slab and records its upload into `cmd`; the slab is
    // returned to the pool when `entry` retires.
    void refresh_guest_image_locked(Image* img, VkCommandBuffer cmd, Retire& entry);
    TexStagingSlab* acquire_tex_staging(uint64_t bytes, uint64_t align, VkBuffer& out_buf, uint64_t& out_offset,
                                        uint8_t*& out_map, bool allow_fail = false);
    std::atomic<uint32_t> direct_upload_staging_fail_after_{0};
    void retain_tex_staging(TexStagingSlab* slab);
    void release_tex_staging(TexStagingSlab* slab);
    void destroy_tex_staging_pool();
    using DeviceScratchSlab = vk_detail::DeviceScratchSlab;
    DeviceScratchSlab* acquire_device_scratch(uint64_t bytes, uint64_t align, VkBuffer& out_buf, uint64_t& out_offset);
    void release_device_scratch(DeviceScratchSlab* slab);
    void destroy_device_scratch_pool();
    void destroy_device_aux_pipelines();
    // A texture whose tiled bytes the CPU cannot read (the arena's GPU alias, video-only memory): refreshed by the GPU
    // detile, all of a submission's in one batch (vk_detile.cpp).
    bool detiled_on_gpu(const Image* img) const;
    void write_profile_fixup(const Retire& r);
    void write_profile_submit_spans(const Retire& r);
    uint32_t alloc_submit_ts_pair_locked() noexcept { return (fixup_ts_cursor_++ % (kFixupTsSlots / 2)) * 2; }
    void record_prepared_detile_locked(PreparedFixup& prepared, VkCommandBuffer cmd, Retire& entry, uint64_t q0_serial);
    // Subresource XG byte-range helper for per-mip dirty detiling (M7, implemented in vk_detile.cpp).
    static std::pair<uint64_t, uint64_t> xg_mip_mask_byte_range(const Image& img, uint32_t mip_mask);

  public:
    textures::TextureReadbackRegistry& texture_readbacks() noexcept { return texture_readbacks_; }
    const textures::TextureReadbackRegistry& texture_readbacks() const noexcept { return texture_readbacks_; }
    void drain_submissions_for_readback() { drain_submit_worker(0u); }

    // Console-layout texture readback & CPU-mapped card-written texture tracking (vk_detile.cpp).
    using RetileReadback = host::gfx::RetileReadback;
    RetileReadback record_retile_readback(Image* img, VkCommandBuffer cmd, uint32_t mip_mask = ~0u);
    RetileReadback prepare_retile_readback(Image* img, uint32_t mip_mask = ~0u);
    void record_retile_copy(Image* img, const RetileReadback& r, VkCommandBuffer cmd);
    void finish_retile_into(const RetileReadback& r, uint64_t dst_va, uint64_t dst_bytes,
                            std::vector<uint8_t>* written = nullptr, bool host_write_bracket = true,
                            uint64_t src_offset = 0);
    void release_retile(RetileReadback& r);
    void finish_retile(RetileReadback& r, void* dst);
    void* map_card_written(Image* img, uint64_t va, uint64_t bytes, uint64_t caller_rip = 0);
    void register_direct_cpu_read(Image* img, uint64_t va, uint64_t bytes);
    bool begin_host_heap_direct_map(Image* img, uint64_t va, uint64_t bytes, bool cpu_reads);
    void end_host_heap_direct_map(Image* img, uint32_t count = 1, bool check_cpu_writes = false,
                                  bool force_cpu_wrote = false, bool* out_cpu_wrote = nullptr);
    void disarm_direct_cpu_reads_in_ranges(const memory::GpuMemory::UnmapRange* ranges, size_t count);
    void disarm_direct_cpu_reads_in_index(const memory::UnmapIntervalIndex& index);
    bool unmap_card_written(Image* img, const D3D12Range* written);
    void forget_cpu_read(Image* img, Image::CpuReadForgetReason reason = Image::CpuReadForgetReason::Other);
    void set_cpu_read_retile_hook_for_test(std::function<void()> hook);
    bool try_lock_cpu_read_for_test();

  private:
    void completion_loop();
    void dump_in_flight_diagnostic(FILE* out, bool lost, const char* reason, uint32_t stall_q, uint64_t stall_target,
                                   uint64_t stall_counter);
    void publish_device_lost(); // wake waiters after a simulated loss or terminal stall
    [[noreturn]] void stop_device_lost(const char* operation, uint32_t queue = UINT32_MAX, uint64_t serial = 0);
    bool ensure_staging(uint64_t bytes);
    static VKAPI_ATTR VkBool32 VKAPI_CALL on_validation(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                        VkDebugUtilsMessageTypeFlagsEXT,
                                                        const VkDebugUtilsMessengerCallbackDataEXT*, void*);
    static VKAPI_ATTR VkBool32 VKAPI_CALL on_address_binding(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                             VkDebugUtilsMessageTypeFlagsEXT,
                                                             const VkDebugUtilsMessengerCallbackDataEXT*, void*);

    static constexpr uint32_t kHeapMappingCount = 11;
    static constexpr uint32_t kHeapMappingCountMax = kHeapMappingCount + native_abi::kSet3BindingCount + 1;
    uint32_t guard_slot_ = 0;
    bool create_guarded_module(const std::vector<uint32_t>& code, VkShaderModule& module, std::string& why);
    uint32_t heap_mappings(VkDescriptorSetAndBindingMappingEXT (&maps)[kHeapMappingCountMax],
                           bool native_v1 = false) const;
    // Pipelines made for a native-v1 program (native_binding_abi.h): every stage maps set 3 (a graphics pipeline's
    // stages all agree). Recorded by every pipeline create, restore and link here (note_pipeline_native), read once
    // per pipeline change (pipeline_draw_info). `shader_library`: a GPL pre-rasterization or fragment shader library
    // that participates in descriptor binding, whose ABI a link checks against the other's (linked_libraries_native).
    VkPipeline note_pipeline_native(VkPipeline pipe, bool native, bool shader_library = false);
    bool linked_libraries_native(const VkPipeline* libs, uint32_t count) const;
    mutable std::shared_mutex native_pipelines_mu_;
    std::unordered_set<VkPipeline> native_pipelines_;
    std::unordered_map<VkPipeline, bool> gpl_shader_library_native_; // under native_pipelines_mu_
    std::atomic<uint32_t> gpl_shader_library_count_{0};
    std::atomic<uint32_t> native_pipeline_count_{0};

  public:
    bool pipeline_is_native(VkPipeline pipe) const {
        if (__builtin_expect(native_pipeline_count_.load(std::memory_order_acquire) == 0, 1) || !pipe)
            return false;
        std::shared_lock<std::shared_mutex> lk(native_pipelines_mu_);
        return native_pipelines_.count(pipe) != 0;
    }

  private:
    NativeBufferCaps native_buffer_caps_{};
    vk_detail::DeviceCaps caps_{};
    vk_detail::DeviceProcs procs_{};
    uint64_t rt_unmap_hook_id_ = 0;
    RtManager rt_manager_;
    // Opaque pimpl helper shared by cold subsystem state objects.
    template <class T> struct PimplDeleter {
        void operator()(T*) const noexcept;
    };
    template <class T> using PimplPtr = std::unique_ptr<T, PimplDeleter<T>>;

    // Opt-in native Vulkan NGX DLSS Super Resolution, Ray Reconstruction, Neural Rendering & Frame Generation state
    // (heavy private state behind pimpl in vk_dlss_state.h; hot feature flags kept inline).
    using DlssTestOps = vk_detail::DlssTestOps;
    struct DlssState;
    static PimplPtr<DlssState> make_dlss_state();
    PimplPtr<DlssState> dlss_;
    std::shared_ptr<struct FsrDevice> fsr_;
    std::shared_ptr<class RadeonFgRuntime> radeon_fg_;
    std::atomic<uint32_t> recorded_sr_{0}; // 0 pending, otherwise the successful FFX provider
    bool dlss_sr_active_ = false;
    bool dlss_rr_available_ = false;
    bool dlss_nr_active_ = false;
    bool dlss_fg_active_ = false;
    uint32_t dlss_fg_multi_frame_count_ = 0;
    std::atomic<bool> fg_user_paused_{false}; // From King Crimson
    uint32_t dlss_fg_multi_frame_count_max_ = 0;
    std::atomic<uint32_t> dlss_sr_render_w_{0};
    std::atomic<uint32_t> dlss_sr_render_h_{0};
    bool present_metering_ext_ = false;
    std::atomic<bool> present_metering_disabled_{false};
    std::atomic<uint64_t> present_metering_batches_{0};
    DlssHookChecker dlss_hook_checker_{};
    using FgImage = vk_detail::FgImage;
    using FgBundle = vk_detail::FgBundle;
    using FgCapturedMeta = vk_detail::FgCapturedMeta;
    using FgHudlessEntry = vk_detail::FgHudlessEntry;
    bool init_ngx_dlss();
    void shutdown_dlss();
    bool dlss_ngx_initialized() const;
    bool dlss_ngx_sr_created() const;
    bool dlss_ngx_rr_created() const;
    bool dlss_ngx_nr_created() const;
    DlssSrCapabilities dlss_ngx_query_sr_caps(uint32_t target_w, uint32_t target_h, DlssQualityMode quality) const;
    bool dlss_ngx_create_sr(VkCommandBuffer cmd, const DlssSrCreateParams& params);
    bool dlss_ngx_create_rr(VkCommandBuffer cmd, const DlssRrCreateParams& params);
    bool dlss_ngx_create_nr(VkCommandBuffer cmd, const DlssNrCreateParams& params, std::string* out_error);
    void dlss_ngx_destroy_sr();
    void dlss_ngx_destroy_rr();
    void dlss_ngx_destroy_nr();
    bool dlss_ngx_evaluate_sr(VkCommandBuffer cmd, const DlssSrEvalParams& params, std::string* out_error);
    bool dlss_ngx_evaluate_rr(VkCommandBuffer cmd, const DlssRrEvalParams& params, std::string* out_error);
    bool dlss_ngx_evaluate_nr(VkCommandBuffer cmd, const DlssNrEvalParams& params, std::string* out_error);
    std::string dlss_ngx_last_error() const;
    bool dlss_run_now(const std::function<void(VkCommandBuffer)>& record);
    void dlss_wait_idle();
    void destroy_dlss_sr_rr_features_eval_locked();
    bool dlss_sr_ensure_features_locked(const DlssContextCreateDesc& desc, uint32_t cur_rw, uint32_t cur_rh,
                                        uint32_t* out_max_rw = nullptr, uint32_t* out_max_rh = nullptr);
    std::string resolve_dlss_feature_dir() const;
    std::string resolve_dlss_data_dir() const;
    bool ensure_nr_hdr_pipelines_locked();
    void destroy_nr_resources();
    bool ensure_rr_unpack_pipeline_locked();
    bool ensure_rr_reactive_pipeline_locked();
    bool ensure_fg_hdr_hudless_pipeline_locked();
    void destroy_fg_hdr_hudless_resources();
    void destroy_rr_reactive_resources();
    void destroy_rr_resources();
    bool ensure_rt_local_shadow_unpack_pipeline_locked();
    bool ensure_rt_local_shadow_composite_pipelines_locked(uint32_t max_slots);
    void destroy_rt_local_shadow_unpack_resources();

    static constexpr uint32_t kRtLocalShadowUnpackDescRing = 32;
    std::mutex rt_local_shadow_unpack_mutex_;
    VkDescriptorSetLayout rt_local_shadow_unpack_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout rt_local_shadow_unpack_layout_ = VK_NULL_HANDLE;
    VkPipeline rt_local_shadow_unpack_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool rt_local_shadow_unpack_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet rt_local_shadow_unpack_sets_[kRtLocalShadowUnpackDescRing]{};
    uint32_t rt_local_shadow_unpack_set_cursor_ = 0;
    VkDescriptorSetLayout rt_local_shadow_scan_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout rt_local_shadow_scan_layout_ = VK_NULL_HANDLE;
    VkPipeline rt_local_shadow_scan_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout rt_local_shadow_resolve_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout rt_local_shadow_resolve_layout_ = VK_NULL_HANDLE;
    VkPipeline rt_local_shadow_resolve_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool rt_local_shadow_composite_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet rt_local_shadow_scan_sets_[kRtLocalShadowUnpackDescRing]{};
    VkDescriptorSet rt_local_shadow_resolve_sets_[kRtLocalShadowUnpackDescRing]{};
    uint32_t rt_local_shadow_composite_set_cursor_ = 0;
    VkBuffer rt_local_shadow_counters_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory rt_local_shadow_counters_mem_ = VK_NULL_HANDLE;
    VkBuffer rt_local_shadow_worklist_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory rt_local_shadow_worklist_mem_ = VK_NULL_HANDLE;
    uint32_t rt_local_shadow_worklist_cap_ = 0;
    bool rt_local_shadow_unpack_fail_logged_ = false;
    bool create_fg_image_detached(FgImage& out, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                                  VkImageAspectFlags view_aspect, VkImageAspectFlags barrier_aspect, bool read_write,
                                  bool discard_on_first_use = false);
    std::shared_ptr<FgImage> make_fg_image_ref(FgImage img);
    std::shared_ptr<const FgBundle> load_fg_bundle() const;
    bool ensure_fg_image_ref(std::shared_ptr<FgImage>& ref, uint32_t w, uint32_t h, VkFormat fmt,
                             VkImageUsageFlags usage, VkImageAspectFlags view_aspect, VkImageAspectFlags barrier_aspect,
                             bool read_write);
    bool ensure_rr_image_locked(std::shared_ptr<FgImage>& ref, uint32_t w, uint32_t h, VkFormat fmt,
                                VkImageUsageFlags usage);
    void destroy_fg_image(FgImage& img);
    void destroy_fg_resources();
    bool capture_fg_inputs_submit_locked(VkCommandBuffer cmd, const DlssEvaluateDesc& op, uint64_t enqueue_frame,
                                         Retire& entry);
    bool ensure_fg_bundle_locked(uint32_t tw, uint32_t th, VkColorSpaceKHR cs, uint32_t rw, uint32_t rh,
                                 const Image* depth, const Image* mv);
    std::atomic<bool> rt_stop_on_error_{true};
    mutable std::mutex rt_err_mutex_;
    RtOpResult last_rt_error_{};
    std::vector<std::string> enabled_; // device extensions and the features a translation can state, by name
    bool probe_denormals();
    void ensure_denormal_probe() const;
    void ensure_detiler() const;
    void load_pipeline_cache(const std::string& path);
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    mutable std::atomic<bool> denormal_probed_{false};
    mutable std::mutex denormal_init_mutex_;
    std::once_flag quad_sample_mask_helper_once_;
    std::vector<uint32_t> quad_sample_mask_helper_spirv_;
    VkPhysicalDeviceProperties phys_props_{};
    uint64_t device_enable_hash_ = 0;
    PipelineBinaryStore binary_store_;
    vk_detail::NvdictState nvdict_;
    void free_nvdict_cache();
    bool extract_and_release_binaries(VkPipeline pipe, std::vector<PipelineBinaryBlob>& out);
    bool create_binary_handles(const std::vector<PipelineBinaryBlob>& blobs, std::vector<VkPipelineBinaryKHR>& out,
                               std::string& why);
    void destroy_binary_handles(const std::vector<VkPipelineBinaryKHR>& handles);
    VkPipeline create_or_restore_heap_graphics_pipeline(const HeapGraphicsPipeline& p,
                                                        const std::vector<PipelineBinaryBlob>* restore_blobs,
                                                        std::string& why, VkPipelineCache cache, bool* in_cache,
                                                        std::string_view name,
                                                        std::vector<PipelineBinaryBlob>* capture_out);
    std::atomic<uint64_t> run_now_calls_{0};
    std::atomic<uint64_t> deferred_image_bytes_{0};
    using TwinConvertPipeline = vk_detail::TwinConvertPipeline;
    vk_detail::TwinStorageState twin_;
    using AliasPairKey = vk_detail::AliasPairKey;
    using CheckingAliasState = vk_detail::CheckingAliasState;
    using PoolCheckingState = vk_detail::PoolCheckingState;
    using AliasTraceEntry = vk_detail::AliasTraceEntry;
    vk_detail::AliasTrackerState alias_;
    std::vector<AliasTraceEntry> overlapping_alias_trace_locked(const Image& read) const;
    std::string format_alias_trace(const Image& read) const; // under alias_.mutex
    mutable std::atomic<bool> detiler_ready_{false};
    mutable std::mutex detiler_init_mutex_;
    mutable GpuDetiler detiler_;
    std::atomic<uint64_t> detile_view_creates_{0};
    std::atomic<uint64_t> detile_view_reuses_{0};
    std::atomic<uint64_t> detile_cold_view_buffer_fallbacks_{0};
    VkBackendConfig config_{};
    memory::Options memory_options();
    std::vector<std::pair<const char*, uint64_t>> setup_ns_;
    void mark(const char* step);
    uint64_t mark_ns_ = 0;
    vk_detail::WindowState window_state_;
    std::atomic<bool> window_hidden_{false};
    std::atomic<uint32_t> window_pixel_w_{0};
    std::atomic<uint32_t> window_pixel_h_{0};
    std::atomic<uint32_t> native_display_w_{0};
    std::atomic<uint32_t> native_display_h_{0};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT addr_messenger_ = VK_NULL_HANDLE;
    FaultHistory fault_history_;
    class FaultMemoryObserver;
    static PimplPtr<FaultMemoryObserver> make_fault_memory_observer(VkDeviceContext* ctx);
    memory::GpuMemory::DiagObserver* fault_memory_observer_ptr() noexcept;
    PimplPtr<FaultMemoryObserver> fault_memory_observer_;
    std::atomic<bool> detailed_fault_tracing_{false};
    bool validation_enabled_ = false;
    bool sync_validation_enabled_ = false;
    std::atomic<uint32_t> validation_errors_{0};
    std::atomic<uint64_t> syncval_errors_{0};
    std::atomic<uint32_t> ngx_dlssg_internal_syncval_{0};
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    uint64_t vram_budget_ = 0;
    std::string gpu_name_;
    uint64_t timestamp_hz_ = 1'000'000'000ull;
    uint32_t family_ = UINT32_MAX, compute_family_ = UINT32_MAX, transfer_family_ = UINT32_MAX;
    uint32_t present_family_ = UINT32_MAX;
    bool present_family_has_graphics_ = false;
    VkDevice device_ = VK_NULL_HANDLE;
    // Fam0 q0..q4: q0 carries direct/copy/present-produce/fixups/GpuMemory; q1..q4 carry async compute.
    // All game/memory calls serialize via `submitter_`; `present_vk_queue_` is owned exclusively by `gfx_present`.
    uint32_t vk_queue_count_ = 1;
    uint32_t family_queue_count_ = 1;
    VkQueue queues_[kMaxQueues]{};
    VkQueue queue_ = VK_NULL_HANDLE;     // alias for queues_[0]
    VkQueue mem_queue_ = VK_NULL_HANDLE; // dedicated queue in family_ for GpuMemory copies/binds (or null -> queue_)
    VkQueue mb_queue_ = VK_NULL_HANDLE;  // gate 73 (GFX_MB=1): one extra compute-family queue outside the lane table
    VkQueue flag_queue_ = VK_NULL_HANDLE; // gate 77 (GFX_MB_P3=1): an idle compute queue for the frame flag's signal
    uint64_t mb_forks_submitted_ = 0, mb_forks_refused_ = 0; // gate 73 (submit worker thread)
    uint64_t p3_dlss_forks_ = 0;                             // gate 77
    // gate 79 (GFX_P3_HOLE): Full Phase 3, all on gfx_submit. Frame N's DLSS evaluate forks onto the M-b queue reading
    // a depth snapshot, with no join in its batch: the batch's retire (and its DLSS buffer's reuse) waits for an empty
    // queue-0 join submission posted when frame N's tail, held on lane 0, is released. Before then frame N's hoistable
    // tail lists (GFX_P3_HOIST) and, after its Present, frame N+1's lane-0 lists up to the one carrying pass
    // GFX_P3_STOP run in the hole. Depth: the tail's ClearDepthStencilView on it is applied ahead of the hole; at
    // release the tail gets frame N's depth back (snapshot) and frame N+1's comes back after the tail's last list.
    struct P3Hole {
        VkSemaphore sem = VK_NULL_HANDLE; // the DLSS fork timeline (values assigned here)
        uint64_t value = 0;
        uint64_t join_value = 0;
        bool has_stash = false;
        Retire stash;                           // the DLSS batch's retire
        std::vector<VkCommandBuffer> stash_cbs; // its compute-pool DLSS buffers
        bool hold = false, seen_present = false, hole_started = false;
        uint64_t hold_t0 = 0;
        uint32_t hole_items = 0, hoisted = 0;
        VkImage depth = VK_NULL_HANDLE;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkImageAspectFlags depth_aspects = 0;
        uint32_t depth_w = 0, depth_h = 0;
        std::shared_ptr<vk_detail::FgImage> snap, n1;
        VkCommandPool pool = VK_NULL_HANDLE;
        struct RingCb {
            VkCommandBuffer cb = VK_NULL_HANDLE;
            uint64_t tag = 0; // queue-0 serial after which it is free (UINT64_MAX: taken, not yet submitted)
            uint8_t kind = 0; // what it last timed (1 snapshot, 2 stencil pre-clear, 3 restore, 4 copy-back)
        };
        VkQueryPool qpool = VK_NULL_HANDLE; // two timestamps per ring buffer
        uint64_t copy_ns[5]{}, copy_n[5]{};
        char last_passes[64]{};
        uint32_t verify_why = 0;
        std::vector<RingCb> ring;
        VkCommandBuffer cb_restore = VK_NULL_HANDLE, cb_post = VK_NULL_HANDLE; // reserved when the hole begins
        uint64_t hole_us_sum = 0;
        uint64_t n_holds = 0, n_holes = 0, n_items = 0, n_hoisted = 0, n_restores = 0, n_snap_refused = 0;
        uint64_t n_rel[8]{}; // release reasons (p3_release)
        uint64_t n_refuse[8]{}, n_refuse_total = 0; // why a P3 DLSS fork kept its in-batch join (prerecord)
    } p3_;
    VkCommandBuffer p3_take_cb();
    void p3_tag_cb(VkCommandBuffer cb, uint64_t serial);
    void p3_ts(VkCommandBuffer cb, uint8_t kind, bool end);
    static void p3_full_barrier(VkCommandBuffer cb);
    bool p3_prepare_snapshot_locked(const Image* depth, VkCommandBuffer& copy_in);
    void p3_join_now(VkCommandBuffer restore_cb);
    void p3_release(uint32_t reason);
    int p3_try_bypass(ParkedItem& item);
    bool p3_hole_begin(ParkedItem& first);
    void p3_tick();
    VkQueue present_vk_queue_ = VK_NULL_HANDLE; // dedicated present+copy queue owned exclusively by gfx_present
    uint32_t mem_queue_timeline_idx_ = 0;
    memory::Submitter submitter_;
    memory::GpuMemory gpu_memory_;
    bool gpu_memory_ready_ = false;
    std::unique_ptr<textures::StreamedTextureManager> streamed_textures_;
    textures::TextureReadbackRegistry texture_readbacks_;

    StableTable<ImageView> views_;
    DescriptorHeapStore heaps_;
    RootTableArena root_tables_;
    SafePage safe_page_;
    StableTable<Sampler> samplers_;
    std::mutex sampler_mutex_;
    std::vector<Sampler*> sampler_list_;
    using Breadcrumb = vk_detail::Breadcrumb;
    using UnfinishedRecording = vk_detail::UnfinishedRecording;
    vk_detail::BreadcrumbState breadcrumbs_;
    bool create_breadcrumbs();
    std::vector<UnfinishedRecording> unfinished_recordings() const;
    void report_breadcrumbs(FILE* out, bool lost = false, DeviceFaultAddresses faults = {}); // under retire_mutex_
    std::vector<std::pair<uint64_t, uint64_t>> report_device_fault(FILE* out);

    // ---- submission worker & multi-queue timelines
    uint32_t worker_pid_ = 0;
    bool allow_fork_park_for_test_ = false;
    VkSemaphore timelines_[kMaxQueues]{};
    VkSemaphore present_timeline_ = VK_NULL_HANDLE;
    using SyncCellProdState = vk_detail::SyncCellProdState;
    using SyncCellHistory = vk_detail::SyncCellHistory;
    using PendingPeerExecute = vk_detail::PendingPeerExecute;
    using PresentSeqEntry = vk_detail::PresentSeqEntry;
    static constexpr size_t kPresentSeqRingSize = vk_detail::kPresentSeqRingSize;
    vk_detail::SyncCellTable sync_cells_;
    std::atomic<uint64_t> retired_timestamps_count_{0};
    std::atomic<uint64_t> retired_cell_stores_count_{0};
    std::atomic<uint64_t> slot72_fallback_qword_writes_{0};
    std::atomic<uint64_t> slot71_fallback_dword_writes_{0};
    vk_detail::PeerCheckState peer_check_;
    std::atomic<uint64_t> present_q_submitted_{0};
    std::atomic<uint64_t> present_q_completed_{0};
    std::atomic<uint64_t> q_submitted_[kMaxQueues]{};
    std::atomic<uint64_t> q_vk_submitted_[kMaxQueues]{};
    std::atomic<uint64_t> q_completed_[kMaxQueues]{};
    std::atomic<uint64_t> cpu_refresh_waits_{}, detile_writer_waits_{};
    std::atomic<uint64_t> direct_submit_calls_{}, present_submit_calls_{};
    std::atomic<uint32_t> q_unsubmitted_[kMaxQueues]{}; // work whose reader timeline has yet to be assigned
    std::mutex streamed_image_order_mutex_; // serializes init + bidirectional waits for streamed_managed images
    std::atomic<uint32_t> q_queued_[kMaxQueues]{};
    std::atomic<uint32_t> flushing_vk_queue_{UINT32_MAX};
    std::atomic<uint64_t> vk_submitted_{0};    // global monotonic timeline value across all queues
    std::atomic<uint64_t> enqueued_serial_{0}; // global monotonic enqueue ticket (submitted_serial())
    std::atomic<bool> device_lost_{false};
    std::atomic_flag reporting_device_loss_{};
    bool nv_diagnostics_enabled_ = false; // VK_NV_device_diagnostics_config on (config_.fault.nv_diagnostics)
    bool fault_vendor_binary_ = false;    // VK_EXT_device_fault vendor binary requested (NVIDIA crash dump)
    mutable std::mutex fault_sync_mutex_; // leaf mutex serializing quiescent fault drain against new submits
    std::atomic<bool> drained_since_poll_{false};
    std::atomic<uint32_t> active_run_now_{0}; // in-flight synchronous run_now() submissions
    vk_detail::SubmitBuffersState submit_bufs_;
    vk_detail::QueueFrontierState frontiers_;
    std::atomic<uint64_t> arena_write_staging_slice_bytes_for_test_{0};
    std::atomic<uint64_t> arena_write_staging_slices_{0};
    std::atomic<uint64_t> mem_wait_epoch_{1};
    QueueMemWaitTracker mem_wait_trackers_[kMaxQueues]{};
    std::atomic<uint64_t> mem_waits_total_{0}, mem_waits_elided_{0};
    using AtomicTranslatedRecUse = vk_detail::AtomicTranslatedRecUse;
    static constexpr size_t kRecUseRingSize = vk_detail::kRecUseRingSize;
    mutable std::unique_ptr<AtomicTranslatedRecUse[]> rec_use_ring_ =
        std::make_unique<AtomicTranslatedRecUse[]>(kRecUseRingSize);
    std::mutex q0_submit_mutex_; // serializes q0 vkQueueSubmit2 / in_flight_[0] between submit_worker_ & present
    void record_q0_submitted_waits_for_test(const VkSubmitInfo2& info) noexcept;
    vk_detail::SubmitTestSeams test_seams_;
    static constexpr uint32_t kUavSlotHashSize = vk_detail::kUavSlotHashSize;
    static constexpr uint32_t kUavSlotHashMask = vk_detail::kUavSlotHashMask;
    static constexpr uint64_t kDirectLost = vk_detail::kDirectLost;
    vk_detail::PendingWriterTracker pending_writers_;
    vk_detail::SubmitQueueState submit_q_;
    vk_detail::LaneParkState lane_park_;
    void lane_parks(uint32_t lane, uint64_t cell_va, uint64_t datum);
    void lane_unparked(uint32_t lane);
    // Real-run counters:
    mutable std::mutex stats_mutex_;
    SubmitStats stats_{};
    vk_detail::CloseStatsAtomics close_stats_;
    vk_detail::BarrierCensusAtomics barrier_census_;
    std::atomic<uint64_t> retired_count_{0};

    // ---- completion owner & thread (vk_submit_types.h, vk_submit_completion.cpp)
    using CompletionState = vk_detail::CompletionState;
    CompletionState completion_;
    std::thread completion_thread_;
    std::atomic<uint32_t> completion_tid_{0};
    uint64_t init_mark_gen_ = 0;
    std::atomic<int32_t> detile_fixup_max_cold_views_override_{-1};
    ImageReaper image_reaper_;
    static thread_local bool on_completion_thread_;

    // ---- native buffer descriptor views, API slot tracker, and GPU-completion retirement (vk_buffer_types.h)
    using BufferViewCacheKey = vk_detail::BufferViewCacheKey;
    static constexpr size_t kBufferSlotTrackerMax = vk_detail::kBufferSlotTrackerMax;
    static constexpr size_t kBufferSlotShards = vk_detail::kBufferSlotShards;
    static constexpr unsigned kBufferSlotStripeShift = vk_detail::kBufferSlotStripeShift;
    static constexpr size_t kBufferSlotChunkMaskWords = vk_detail::kBufferSlotChunkMaskWords;
    static constexpr unsigned kBufferSlotChunkShift = vk_detail::kBufferSlotChunkShift;
    using FlatBufferSlot = vk_detail::FlatBufferSlot;
    using BufferSlotShard = vk_detail::BufferSlotShard;
    using BufferSlotTable = vk_detail::BufferSlotTable;
    using BufferViewCacheMap = vk_detail::NativeBufferState::BufferViewCacheMap;
    using BufferViewPoolSlotTable = vk_detail::BufferViewPoolSlotTable;
    vk_detail::NativeBufferState nb_;
    vk_detail::NativeSlotState ns_;
    void init_native_tlas_slots();
    uint32_t take_native_view_index(NativeBufferView* view, bool created,
                                    NativeBufferView** out_hold_view = nullptr) noexcept;
    bool pin_native_view_locked(NativeBufferView* view) noexcept; // nb_.view_mutex held (shared or exclusive)
    void unpin_native_view(NativeBufferView* view) noexcept;      // the view's backing was unmapped
    uint32_t native_cbv_window(uint32_t k, uint64_t base, uint32_t range);
    bool native_arena_range(uint64_t& lo, uint64_t& hi);
    uint32_t native_arena_ssbo();
    static void invalidate_frame_arena_cache_cb(void* ctx) noexcept;
    void invalidate_frame_arena_cache() noexcept { ns_.fa_cache.layout_gen.fetch_add(2u, std::memory_order_release); }
    bool refresh_frame_arena_fast_cache(vk_detail::FrameArenaFastSnapshot& out);
    inline bool read_frame_arena_fast_snapshot(vk_detail::FrameArenaFastSnapshot& out) {
        const auto& fc = ns_.fa_cache;
        const uint64_t gen = fc.layout_gen.load(std::memory_order_acquire);
        const uint64_t seq = fc.cache_seq.load(std::memory_order_acquire);
        if (__builtin_expect(seq == gen, 1)) {
            out.guest_lo = fc.guest_lo.load(std::memory_order_relaxed);
            out.guest_hi = fc.guest_hi.load(std::memory_order_relaxed);
            out.dev_lo = fc.dev_lo.load(std::memory_order_relaxed);
            out.dev_hi = fc.dev_hi.load(std::memory_order_relaxed);
            out.suffix_guest_lo = fc.suffix_guest_lo.load(std::memory_order_relaxed);
            out.suffix_guest_hi = fc.suffix_guest_hi.load(std::memory_order_relaxed);
            out.suffix_dev_lo = fc.suffix_dev_lo.load(std::memory_order_relaxed);
            out.arena_ssbo_idx = fc.arena_ssbo_idx.load(std::memory_order_relaxed);
            out.window_count = fc.window_count.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (__builtin_expect(fc.cache_seq.load(std::memory_order_relaxed) == gen, 1))
                return out.guest_lo < out.guest_hi && out.dev_lo < out.dev_hi;
        }
        return refresh_frame_arena_fast_cache(out);
    }
    void note_native_view_missing(const char* what, uint64_t guest_va, uint64_t bytes) noexcept;
    uint64_t context_instance_id_ = 0;
    void register_buffer_view_locked(size_t pool_idx, NativeBufferView* view, uint64_t interval_bytes);
    void enqueue_deferred_buffer_view_locked(uint64_t retire_serial, NativeBufferView* view);
    uint32_t evict_buffer_views_under_pressure_locked(NativeBufferViewKind kind, uint64_t completed_serial,
                                                      uint32_t target_evict);
    mutable std::shared_mutex compute_sampled_read_mu_;
    std::unordered_set<VkPipeline> compute_no_sampled_read_pipes_;
    mutable std::mutex dlss_fg_hudless_hook_mu_;
    DlssFgHudlessHookForTest dlss_fg_hudless_hook_for_test_;

    // ---- presentation (swapchain, WSI, display ring & present worker behind pimpl in vk_present_state.h)
    struct PresentState;
    static PimplPtr<PresentState> make_present_state();
    PimplPtr<PresentState> present_;
    std::atomic<uint32_t> display_target_w_{0};
    std::atomic<uint32_t> display_target_h_{0};
    std::atomic<uint32_t> display_target_format_{uint32_t(VK_FORMAT_B8G8R8A8_UNORM)};
    std::atomic<uint32_t> display_target_color_space_{uint32_t(VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)};
    std::atomic<bool> display_target_vrr_{false};
    std::atomic<bool> swapchain_needs_recreate_{false};
    std::atomic<PresentObserver> present_observer_{nullptr};
    std::atomic<uint64_t> present_posted_frame_{0}; // 1-based frame most recently posted to q0
    using PerfHudCounts = vk_detail::PerfHudCounts;
    DebugLabels debug_labels_;
    NvPerf nvperf_;
    bool segment_marks_ = false; // debug labels or Nsight Perf ranges in recorded segments
    void open_segment_marks_cold(VkCommandBuffer cb, uint32_t rec_id, uint32_t seg, bool begin_range, uint32_t pass,
                                 uint64_t frame) const;
    void close_segment_marks_cold(VkCommandBuffer cb, bool end_range) const;
    void name_debug_objects() const;
    void check_batch_waits(uint32_t queue, const VkSubmitInfo2& info, bool posting = false) const;
    VkResult submit_family_batch(uint32_t home, VkSubmitInfo2 batch, const std::vector<BufferRun>& away);
    VkResult submit_split_forks(uint32_t home, VkSubmitInfo2 batch, const std::vector<BufferRun>& away,
                                const std::vector<vk_detail::SubmitBuffersState::SplitFork>& forks);

    // Asynchronous readback / frame-dump / screenshot writer & present staging buffer (opaque in vk_present.cpp).
    struct FrameDumpState;
    static PimplPtr<FrameDumpState> make_frame_dump_state();
    PimplPtr<FrameDumpState> frame_dump_;
    using DumpSlot = vk_detail::DumpSlot;
    using DumpJob = vk_detail::DumpJob;
    std::atomic<uint32_t> dump_burst_remaining_{0};
    std::atomic<bool> live_conservative_barriers_{false};
    bool ensure_dump_slot(DumpSlot& slot, uint64_t bytes);
    void ensure_dump_config_locked();
    void enqueue_async_dump(DumpJob&& job);
    void dump_writer_loop();
    void shutdown_dump_writer();
    void destroy_present_staging() noexcept;

    vk_detail::TexStagingPool tex_staging_;

    // Pooled device-local scratch slabs, depth-copy/upscale pipelines, and indirect-args prep (opaque in
    // vk_device_aux.cpp).
    struct DeviceAuxState;
    void init_depth_upscale_sampler();
    static PimplPtr<DeviceAuxState> make_device_aux_state();
    PimplPtr<DeviceAuxState> device_aux_;
    std::atomic<uint64_t> direct_depth_copies_{0};

    // ---- the GPU timeline and channel gpu_op (vk_frame_profile.cpp)
    void init_frame_profiler();
    void finish_frame_profiler();
    void install_flush_phase_listener();
    GpuTimeline gpu_timeline_;
    vk_detail::FrameProfileState profile_;
    PresentCapture present_capture_;
    bool is_profiled_frame(uint64_t frame) const noexcept;
    bool is_profiled_list_close_frame(uint64_t frame) const noexcept;
    void finish_present_metrics(bool shown, bool stamp, uint64_t serial, uint64_t frame = 0);
    void report_frame_interval(uint64_t ticks, bool gpu_time);
    // Card-written textures mapped for CPU readback (rides on each submission using the texture; vk_detile.cpp).
    using CpuRead = vk_detail::CpuRead;
    vk_detail::CpuReadTracker cpu_read_;
    void refresh_direct_cpu_read_bounds_locked() noexcept;
    bool read_direct_cpu_read_bounds_lockfree(uint32_t& out_count, uint64_t& out_lo, uint64_t& out_hi) const noexcept;
    void free_cpu_read_locked(CpuRead& c);
    void detach_dead_cpu_read_slots_locked(CpuRead& c, std::vector<std::unique_ptr<CpuRead::Slot>>& out);
    VkCommandBuffer record_cpu_reads_tail_locked(uint32_t vk_q, uint64_t vk_serial, const std::vector<Image*>& images,
                                                 Retire& entry);
    static constexpr uint32_t kFixupTsSlots = 16384; // pairs used in turn (FIXUP + DETILE + native RT AS spans)
    VkQueryPool fixup_ts_pool_ = VK_NULL_HANDLE;
    uint32_t fixup_ts_cursor_ = 0;
    uint32_t timestamp_valid_bits_ = 64;
    uint64_t gpu_ts_mask() const noexcept {
        return timestamp_valid_bits_ >= 64 ? ~0ull : (1ull << timestamp_valid_bits_) - 1;
    }
    vk_detail::ComputeInstancingAtomics cs_inst_;
    vk_detail::MultiDrawMeshAtomics ms_multidraw_;
    mutable std::atomic<uint64_t> format_list_misses_{0};
    FrameCapture frame_capture_;

    // ---- opt-in bindless descriptor & slot-70 eviction invariant detector (opaque state in vk_bindless_check.cpp)
    struct BindlessCheckState;
    static PimplPtr<BindlessCheckState> make_bindless_check_state();
    std::atomic<uint8_t> bindless_check_mode_{0}; // hot-path fast-exit atomic (BindlessCheckMode)
    PimplPtr<BindlessCheckState> bindless_check_;
    bool bindless_in_registered_heap_locked(uint64_t dest) const noexcept;
    void bindless_note_unmap_index(const memory::UnmapIntervalIndex& index) noexcept;
    void bindless_note_unmap_ranges(const memory::GpuMemory::UnmapRange* ranges, size_t count) noexcept;
    void bindless_purge_range_locked(uint64_t start, uint64_t end) noexcept;
    void bindless_remove_dest_locked(uint64_t dest) noexcept;
    void bindless_mark_slot_live_locked(uint64_t dest) noexcept;
    bool bindless_is_slot_freed_locked(uint64_t dest) const noexcept;
    void bindless_log_line(const char* line, bool also_stderr = false) const noexcept;
    void shutdown_bindless_checks() noexcept;

    PlacedVramCensus placed_census_;
    IndirectSentinel indirect_sentinel_;
    RenderSanitySentinel render_sanity_sentinel_;

    // ---- checking-mode sampled GPU-vs-CPU texture detile spot-checker (opaque state in vk_detile_diag.cpp)
    struct DetileSpotCheckState;
    static PimplPtr<DetileSpotCheckState> make_detile_spot_check_state();
    std::atomic<uint32_t> detile_spot_check_interval_{0}; // hot-path fast-exit atomic
    PimplPtr<DetileSpotCheckState> detile_spot_;
    void configure_checking_auditors() noexcept;
    void release_detile_spot_check_in_flight() noexcept;
    void prepare_detile_spot_check(PreparedFixup& out, uint32_t spot_interval);
    void record_detile_spot_check_locked(std::shared_ptr<DetileSpotCheckJob> job, VkCommandBuffer cmd, Retire& entry,
                                         uint64_t q0_serial);
    bool ensure_detile_spot_check_staging(uint64_t bytes);
    void free_detile_spot_check_staging_buffer() noexcept;
    void finish_detile_spot_check(const DetileSpotCheckJob& job);
    void destroy_detile_spot_check_resources() noexcept;

  public:
    struct CommandPoolManager;

  private:
    std::shared_ptr<CommandPoolManager> cmd_pools_;
    void init_command_pools();
    void shutdown_command_pools();

    std::atomic<uint64_t> next_dedicated_block_id_{1ull << 62};
};

// Safely reads `bytes` from guest VA `guest_va` without crashing on PROT_NONE or unmapped pages,
// supporting both normal RAM (process_vm_readv fast path) and live VM_PFNMAP|VM_IO ReBAR mappings
// (thread-local non-blocking pipe copy_from_user fallback on Linux).
bool safe_read_guest_bytes(uint64_t guest_va, void* dst, size_t bytes, int* out_errno = nullptr) noexcept;

// Test hooks exposing submit-batch stage mask helpers from vk_submit_batch.cpp.
VkPipelineStageFlags2 batch_consumer_wait_stages_for_test(bool compute_only_batch, bool batch_has_rt_ops,
                                                          bool native_rt_maint1) noexcept;
bool stage_mask_covers_queue_for_test(VkPipelineStageFlags2 mask, bool compute_only_queue, bool native_rt,
                                      bool native_rt_maint1) noexcept;

} // namespace host::gfx
