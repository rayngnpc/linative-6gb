#pragma once

// Opt-in native Vulkan NVIDIA NGX DLSS Super Resolution & Frame Generation adapter.
// Single owner for NGX Vulkan initialization, capability queries, SR feature lifecycle,
// resource wrapping, and layout barriers. Never initializes NGX unless explicitly requested.
// When built without local/third-party/dlss (HOST_GFX_HAVE_NGX_DLSS unset), compiles as a
// zero-overhead stub with available() == false.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace host::gfx {

class NgxDlssNr;
struct DlssHudlessHdrParams;

enum class DlssQualityMode : uint32_t {
    MaxPerformance,
    Balanced,
    MaxQuality,
    UltraPerformance,
    UltraQuality,
    Dlaa,
};

enum class DlssSrMode : uint8_t {
    Off = 0,
    Dlaa = 1,
    Quality = 2,
    Balanced = 3,
    Performance = 4,
    UltraPerformance = 5,
};

enum class DlssFgMode : uint8_t {
    Off = 0,
    X2 = 1, // 1 generated frame per real frame (2x)
    X3 = 2, // 2 generated frames per real frame (3x)
    X4 = 3, // 3 generated frames per real frame (4x)
    X5 = 4, // 4 generated frames per real frame (5x)
    X6 = 5, // 5 generated frames per real frame (6x)
};

const char* dlss_quality_mode_name(DlssQualityMode mode);
const char* dlss_sr_mode_name(DlssSrMode mode) noexcept;
bool parse_dlss_sr_mode(std::string_view text, DlssSrMode& out) noexcept;
DlssQualityMode to_dlss_quality_mode(DlssSrMode mode) noexcept;
const char* dlss_fg_mode_name(DlssFgMode mode) noexcept;
bool parse_dlss_fg_mode(std::string_view text, DlssFgMode& out) noexcept;
uint32_t dlss_fg_multi_frame_count(DlssFgMode mode) noexcept;
// Parse DLSS SR Transformer presets ("default"|0, "j"|10, "k"|11, "l"|12, "m"|13).
bool parse_dlss_sr_preset(std::string_view text, uint32_t& out) noexcept;
// Parse DLSS RR Transformer presets ("default"|0, "d"|4, "e"|5, "f"|6).
bool parse_dlss_rr_preset(std::string_view text, uint32_t& out) noexcept;
// Parse DLSS 5 NR presets ("default"|0, "a"|1, "b"|2, "c"|3, "d"|4).
bool parse_dlss_nr_preset(std::string_view text, uint32_t& out) noexcept;

enum DlssSrFeatureFlags : uint32_t {
    kDlssSrFlagNone = 0,
    kDlssSrFlagIsHdr = 1u << 0,
    kDlssSrFlagMvLowRes = 1u << 1,
    kDlssSrFlagMvJittered = 1u << 2,
    kDlssSrFlagDepthInverted = 1u << 3,
    kDlssSrFlagAutoExposure = 1u << 6,
    kDlssSrFlagAlphaUpscaling = 1u << 7,
};

struct DlssImageResource {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageSubresourceRange subresource_range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    bool read_write = false;
    // Host images ordinarily live in VK_IMAGE_LAYOUT_GENERAL. When DlssSrEvalParams::manage_barriers
    // is true, evaluate_sr transitions inputs from current_layout to SHADER_READ_ONLY_OPTIMAL
    // (output to GENERAL) before NGX_VULKAN_EVALUATE_DLSS_EXT and restores them to restore_layout.
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_GENERAL;
    VkImageLayout restore_layout = VK_IMAGE_LAYOUT_GENERAL;
    // Optional full image aspect mask for layout transition barriers when subresource_range.aspectMask
    // selects a single plane (e.g. DEPTH_BIT on a DEPTH|STENCIL image without separateDepthStencilLayouts).
    // 0 defaults to subresource_range.aspectMask.
    VkImageAspectFlags barrier_aspect_mask = 0;

    bool valid() const {
        return image != VK_NULL_HANDLE && view != VK_NULL_HANDLE && width > 0 && height > 0 &&
               format != VK_FORMAT_UNDEFINED;
    }
};

inline DlssImageResource
make_dlss_image_resource(VkImage image, VkImageView view, VkFormat format, uint32_t width, uint32_t height,
                         bool read_write, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                         VkImageAspectFlags barrier_aspect = VK_IMAGE_ASPECT_COLOR_BIT) noexcept {
    DlssImageResource r{};
    r.image = image;
    r.view = view;
    r.subresource_range = {aspect, 0, 1, 0, 1};
    r.format = format;
    r.width = width;
    r.height = height;
    r.read_write = read_write;
    r.current_layout = VK_IMAGE_LAYOUT_GENERAL;
    r.restore_layout = VK_IMAGE_LAYOUT_GENERAL;
    r.barrier_aspect_mask = barrier_aspect;
    return r;
}

struct DlssSrCapabilities {
    bool sr_available = false;
    bool needs_updated_driver = false;
    uint32_t min_driver_major = 0;
    uint32_t min_driver_minor = 0;
    uint32_t feature_init_result = 0;
    uint32_t optimal_render_w = 0;
    uint32_t optimal_render_h = 0;
    uint32_t min_render_w = 0;
    uint32_t min_render_h = 0;
    uint32_t max_render_w = 0;
    uint32_t max_render_h = 0;
    float sharpness = 0.0f;
    uint32_t ngx_result = 0;
    std::string diagnostic;
};

struct DlssFgCapabilities {
    bool fg_available = false;
    bool needs_updated_driver = false;
    uint32_t min_driver_major = 0;
    uint32_t min_driver_minor = 0;
    uint32_t feature_init_result = 0;
    // Maximum number of generated frames per real frame (1 = 2x FG, 2 = 3x MFG, 3 = 4x MFG).
    uint32_t multi_frame_count_max = 0;
    uint32_t ngx_result = 0;
    std::string diagnostic;
};

struct DlssRrCapabilities {
    bool rr_available = false;
    bool needs_updated_driver = false;
    uint32_t min_driver_major = 0;
    uint32_t min_driver_minor = 0;
    uint32_t feature_init_result = 0;
    uint32_t ngx_result = 0;
    std::string diagnostic;
};

struct DlssNrCapabilities {
    bool nr_available = false;
    uint32_t ngx_result = 0;
    uint32_t gpu_arch = 0;
    std::string dll_path;
    std::string diagnostic;
};

struct DlssSrCreateParams {
    uint32_t render_width = 0;
    uint32_t render_height = 0;
    uint32_t target_width = 0;
    uint32_t target_height = 0;
    DlssQualityMode quality = DlssQualityMode::MaxQuality;
    uint32_t feature_flags = kDlssSrFlagIsHdr | kDlssSrFlagMvLowRes | kDlssSrFlagDepthInverted;
    bool enable_output_subrects = false;
    uint32_t creation_node_mask = 1;
    uint32_t visibility_node_mask = 1;
    // Optional NVSDK_NGX_DLSS_Hint_Render_Preset value (0 = Default).
    uint32_t render_preset = 0;
};

struct DlssSrEvalParams {
    DlssImageResource color;
    DlssImageResource depth;
    DlssImageResource motion_vectors;
    DlssImageResource output;
    // Optional inputs (leave image/view VK_NULL_HANDLE when unused).
    DlssImageResource exposure;
    DlssImageResource bias_current_color_mask;

    // 0 defaults to color.width / color.height.
    uint32_t render_subrect_width = 0;
    uint32_t render_subrect_height = 0;
    uint32_t color_subrect_x = 0;
    uint32_t color_subrect_y = 0;
    uint32_t depth_subrect_x = 0;
    uint32_t depth_subrect_y = 0;
    uint32_t mv_subrect_x = 0;
    uint32_t mv_subrect_y = 0;
    uint32_t bias_subrect_x = 0;
    uint32_t bias_subrect_y = 0;
    uint32_t output_subrect_x = 0;
    uint32_t output_subrect_y = 0;

    float jitter_offset_x = 0.0f;
    float jitter_offset_y = 0.0f;
    float mv_scale_x = 1.0f;
    float mv_scale_y = 1.0f;
    float pre_exposure = 1.0f;
    float exposure_scale = 1.0f;
    float sharpness = 0.0f;
    float frame_time_delta_ms = 0.0f;
    bool reset = false;

    bool manage_barriers = true;
};

struct DlssFgCreateParams {
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat backbuffer_format = VK_FORMAT_UNDEFINED;
    uint32_t render_width = 0;  // 0 defaults to width
    uint32_t render_height = 0; // 0 defaults to height
    bool dynamic_resolution = false;
    uint32_t creation_node_mask = 1;
    uint32_t visibility_node_mask = 1;
};

struct DlssFgEvalParams {
    // Required resources.
    DlssImageResource backbuffer;          // Current real final color
    DlssImageResource depth;               // Current frame hardware depth
    DlssImageResource motion_vectors;      // Current frame motion vectors
    DlssImageResource output_interpolated; // Required read_write=true (VK_IMAGE_USAGE_STORAGE_BIT)

    // Optional resources (leave image/view VK_NULL_HANDLE when unused).
    DlssImageResource hudless;
    DlssImageResource ui;
    DlssImageResource ui_alpha;
    DlssImageResource output_real; // Optional read_write=true if supplied

    // Multi-frame generation: count in [1..MultiFrameCountMax], index in [1..count].
    uint32_t multi_frame_count = 1;
    uint32_t multi_frame_index = 1;
    // Optional monotonic rendered-frame ID (0 = omitted).
    uint64_t backbuffer_frame_id = 0;

    // Camera matrices (4x4 row-major, unjittered; default to identity).
    float camera_view_to_clip[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float clip_to_camera_view[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float clip_to_lens_clip[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float clip_to_prev_clip[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float prev_clip_to_clip[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    float jitter_offset_x = 0.0f;
    float jitter_offset_y = 0.0f;
    float mv_scale_x = 1.0f;
    float mv_scale_y = 1.0f;
    float camera_pinhole_offset_x = 0.0f;
    float camera_pinhole_offset_y = 0.0f;
    float camera_pos[3] = {0.0f, 0.0f, 0.0f};
    float camera_up[3] = {0.0f, 1.0f, 0.0f};
    float camera_right[3] = {1.0f, 0.0f, 0.0f};
    float camera_fwd[3] = {0.0f, 0.0f, 1.0f};
    float camera_near = 0.1f;
    float camera_far = 10000.0f;
    float camera_fov = 1.0471976f; // 60 degrees in radians
    float camera_aspect_ratio = 16.0f / 9.0f;

    bool color_buffers_hdr = false;
    bool depth_inverted = true;
    bool camera_motion_included = true;
    bool reset = false;
    bool not_rendering_game_frames = false;
    bool ortho_projection = false;
    bool mv_dilated = false;
    bool mv_jittered = false;
    bool menu_detection_enabled = false;
    float mv_invalid_value = 0.0f;
    float min_relative_linear_depth_object_separation = 40.0f;

    // Optional subrects (0 width/height defaults to the full resource extent).
    uint32_t backbuffer_subrect_x = 0, backbuffer_subrect_y = 0, backbuffer_subrect_w = 0, backbuffer_subrect_h = 0;
    uint32_t depth_subrect_x = 0, depth_subrect_y = 0, depth_subrect_w = 0, depth_subrect_h = 0;
    uint32_t mv_subrect_x = 0, mv_subrect_y = 0, mv_subrect_w = 0, mv_subrect_h = 0;
    uint32_t output_interp_subrect_x = 0, output_interp_subrect_y = 0, output_interp_subrect_w = 0,
             output_interp_subrect_h = 0;
    uint32_t output_real_subrect_x = 0, output_real_subrect_y = 0, output_real_subrect_w = 0, output_real_subrect_h = 0;

    bool manage_barriers = true;
};

struct DlssRrCreateParams {
    uint32_t render_width = 0;
    uint32_t render_height = 0;
    uint32_t target_width = 0;
    uint32_t target_height = 0;
    DlssQualityMode quality = DlssQualityMode::MaxQuality;
    uint32_t feature_flags = kDlssSrFlagIsHdr | kDlssSrFlagMvLowRes | kDlssSrFlagDepthInverted;
    bool enable_output_subrects = false;
    bool roughness_packed_in_normals = true; // NVSDK_NGX_DLSS_Roughness_Mode_Packed vs Unpacked
    bool use_hw_depth = true;                // NVSDK_NGX_DLSS_Depth_Type_HW vs Linear
    uint32_t creation_node_mask = 1;
    uint32_t visibility_node_mask = 1;
    // Optional NVSDK_NGX_RayReconstruction_Hint_Render_Preset value (0 = Default).
    uint32_t render_preset = 0;
};

struct DlssRrEvalParams {
    // Required core + G-buffer inputs.
    DlssImageResource color;
    DlssImageResource depth;
    DlssImageResource motion_vectors;
    DlssImageResource output;
    DlssImageResource diffuse_albedo;
    DlssImageResource specular_albedo;
    DlssImageResource normals; // world/view-space normals (and roughness in .a when packed)

    // Optional inputs.
    DlssImageResource roughness; // required when roughness_packed_in_normals == false
    DlssImageResource exposure;
    DlssImageResource bias_current_color_mask;
    DlssImageResource specular_hit_distance;
    DlssImageResource diffuse_hit_distance;
    DlssImageResource color_before_transparency;
    DlssImageResource color_after_transparency;
    DlssImageResource color_before_particles;
    DlssImageResource color_after_particles;

    // 4x4 row-major camera matrices (required by DLSS-RR when using HW depth / world normals).
    bool has_camera_matrices = false;
    float world_to_view[16]{};
    float view_to_clip[16]{};

    uint32_t render_subrect_width = 0;
    uint32_t render_subrect_height = 0;
    float jitter_offset_x = 0.0f;
    float jitter_offset_y = 0.0f;
    float mv_scale_x = 1.0f;
    float mv_scale_y = 1.0f;
    float pre_exposure = 1.0f;
    float exposure_scale = 1.0f;
    float frame_time_delta_ms = 0.0f;
    bool reset = false;
    bool manage_barriers = true;
};

struct DlssNrCreateParams {
    uint32_t width = 0;
    uint32_t height = 0;
    // Internal network working scale relative to width/height (e.g. 1.0f = full res, 0.5f = half res).
    float scaling_ratio = 1.0f;
    // DLSSNR.Hint.Render.Preset (0 = shipping default).
    int32_t render_preset = 0;
    uint32_t creation_node_mask = 1;
    uint32_t visibility_node_mask = 1;
};

struct DlssNrEvalParams {
    // Required color input and output resources (may alias for in-place uplift when read_write=true).
    DlssImageResource color;
    DlssImageResource output;

    // Optional scene guidance buffers.
    DlssImageResource depth;
    DlssImageResource motion_vectors;
    DlssImageResource control_mask;

    // Optional subrects (0 width/height defaults to full resource dimensions).
    uint32_t color_subrect_x = 0, color_subrect_y = 0, color_subrect_w = 0, color_subrect_h = 0;
    uint32_t output_subrect_x = 0, output_subrect_y = 0, output_subrect_w = 0, output_subrect_h = 0;
    uint32_t depth_subrect_x = 0, depth_subrect_y = 0, depth_subrect_w = 0, depth_subrect_h = 0;
    uint32_t mv_subrect_x = 0, mv_subrect_y = 0, mv_subrect_w = 0, mv_subrect_h = 0;
    uint32_t control_mask_subrect_x = 0, control_mask_subrect_y = 0, control_mask_subrect_w = 0,
             control_mask_subrect_h = 0;

    float mv_scale_x = 1.0f;
    float mv_scale_y = 1.0f;
    float intensity = 1.0f;
    float scaling_ratio = 1.0f;
    float local_tone_strength = 1.0f;
    float local_structure_strength = 1.0f;
    float skin_structure_strength = 1.0f;
    uint32_t style = 0;
    bool use_auto_mask = false;
    bool depth_inverted = true;
    bool reset = false;
    bool enabled = true;
    bool manage_barriers = true;
};

class NgxDlss {
  public:
    NgxDlss();
    ~NgxDlss();

    NgxDlss(const NgxDlss&) = delete;
    NgxDlss& operator=(const NgxDlss&) = delete;

    // True when compiled with the NVIDIA NGX DLSS SDK (HOST_GFX_HAVE_NGX_DLSS=1).
    static bool available();

    // Pre-instance query for Vulkan instance extensions required by NGX (SR and optionally FG / RR / NR).
    static bool query_instance_extensions(const std::string& feature_search_path,
                                          std::vector<std::string>& out_inst_exts, const std::string& data_path = {},
                                          bool include_fg = true, std::string* out_diagnostic = nullptr,
                                          bool include_rr = false, bool include_nr = false);

    // vkx: whether NGX supports SR, FG and RR on a physical device (NVSDK_NGX_VULKAN_GetFeatureRequirements), without
    // NGX init and without creating any feature. Each out value is the FeatureSupported bit field (0: supported;
    // ~0u: not asked or the query failed, `diag` says why).
    static bool query_feature_support(VkInstance instance, VkPhysicalDevice physical_device,
                                      const std::string& feature_search_path, const std::string& data_path,
                                      uint32_t& out_sr, uint32_t& out_fg, uint32_t& out_rr, std::string* diag = nullptr);

    // Pre-device query for Vulkan instance and device extensions required by NGX on a physical device.
    static bool query_required_extensions(VkInstance instance, VkPhysicalDevice physical_device,
                                          const std::string& feature_search_path,
                                          std::vector<std::string>& out_inst_exts,
                                          std::vector<std::string>& out_dev_exts, const std::string& data_path = {},
                                          bool include_fg = true, std::string* out_diagnostic = nullptr,
                                          bool include_rr = false, bool include_nr = false);

    // Initialize NGX on an existing Vulkan instance/physical device/device.
    // feature_search_path points to the directory containing libnvidia-ngx-dlss*.so.*.
    bool initialize(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                    const std::string& feature_search_path, const std::string& data_path);

    bool initialized() const {
        std::lock_guard<std::mutex> lk(ngx_mutex_);
        return initialized_;
    }
    bool sr_feature_created() const {
        std::lock_guard<std::mutex> lk(ngx_mutex_);
        return sr_handle_ != nullptr;
    }
    bool rr_feature_created() const {
        std::lock_guard<std::mutex> lk(ngx_mutex_);
        return rr_handle_ != nullptr;
    }

    DlssSrCapabilities query_sr_capabilities(uint32_t output_w, uint32_t output_h, DlssQualityMode quality_mode) const;
    DlssFgCapabilities query_fg_capabilities() const;
    DlssRrCapabilities query_rr_capabilities() const;
    bool query_sr_vram_usage(uint64_t& out_vram_bytes) const;

    // Creates a DLSS Super Resolution feature on a recording command buffer.
    // Caller must destroy any previous SR feature (after GPU retirement) before calling again.
    bool create_sr_feature(VkCommandBuffer cmd, const DlssSrCreateParams& params);

    // Evaluates DLSS Super Resolution on a recording command buffer, managing layout barriers if requested.
    bool evaluate_sr(VkCommandBuffer cmd, const DlssSrEvalParams& params, std::string* out_error = nullptr);

    // Releases the active SR feature handle (caller must ensure GPU work referencing it has finished).
    void destroy_sr_feature();

    // FG feature handle lifecycle: caller owns the opaque handle (typically via std::shared_ptr with deleter calling
    // release_fg_handle) and passes it to evaluate_fg. All NGX calls serialize on internal leaf `ngx_mutex_`.
    bool create_fg_handle(VkCommandBuffer cmd, const DlssFgCreateParams& params, void*& out_handle,
                          std::string* out_error = nullptr);
    bool evaluate_fg(VkCommandBuffer cmd, void* fg_handle, const DlssFgEvalParams& params,
                     std::string* out_error = nullptr);
    void release_fg_handle(void* handle) const;

    // Creates a DLSS 4 Ray Reconstruction feature (NVSDK_NGX_Feature_RayReconstruction) on a recording command buffer.
    bool create_rr_feature(VkCommandBuffer cmd, const DlssRrCreateParams& params);

    // Evaluates DLSS 4 Ray Reconstruction on a recording command buffer, managing layout barriers if requested.
    bool evaluate_rr(VkCommandBuffer cmd, const DlssRrEvalParams& params, std::string* out_error = nullptr);

    // Releases the active RR feature handle (caller must ensure GPU work referencing it has finished).
    void destroy_rr_feature();

    // Opt-in DLSS 5 Neural Rendering (DLSSNR / NGX Feature 18) via in-process Vulkan PE bridge.
    bool initialize_nr(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                       const std::string& feature_search_path, const std::string& data_path,
                       std::string* out_error = nullptr, const std::string& explicit_dll_path = {});
    bool nr_initialized() const noexcept;
    bool nr_feature_created() const noexcept;
    DlssNrCapabilities query_nr_capabilities() const;
    bool create_nr_feature(VkCommandBuffer cmd, const DlssNrCreateParams& params, std::string* out_error = nullptr);
    bool evaluate_nr(VkCommandBuffer cmd, const DlssNrEvalParams& params, std::string* out_error = nullptr);
    void destroy_nr_feature();

    // Releases all features, parameter maps, and shuts down NGX for the bound VkDevice.
    void shutdown();

    uint32_t last_ngx_result() const {
        std::lock_guard<std::mutex> lk(ngx_mutex_);
        return last_ngx_result_;
    }
    std::string last_error() const {
        std::lock_guard<std::mutex> lk(ngx_mutex_);
        return last_error_;
    }

  private:
    void ensure_classic_descriptor_pool_restore_locked(VkDevice device);
    void destroy_classic_descriptor_pool_restore_locked();
    void emit_classic_descriptor_pool_restore(VkCommandBuffer cmd) const;
    bool set_error_locked(std::string msg, std::string* out_error = nullptr);

    mutable std::mutex ngx_mutex_; // leaf mutex serializing every NVSDK_NGX_* call and last_error_/last_ngx_result_
    bool initialized_ = false;
    VkDevice device_ = VK_NULL_HANDLE;
    void* capability_params_ = nullptr; // NVSDK_NGX_Parameter*
    void* sr_params_ = nullptr;         // NVSDK_NGX_Parameter*
    void* sr_handle_ = nullptr;         // NVSDK_NGX_Handle*
    void* fg_params_ = nullptr;         // NVSDK_NGX_Parameter*
    void* rr_params_ = nullptr;         // NVSDK_NGX_Parameter*
    void* rr_handle_ = nullptr;         // NVSDK_NGX_Handle*
    // Classic (non-descriptor-heap) no-op compute pipeline + descriptor set used before NGX_VULKAN_EVALUATE_DLSS_EXT
    // and DLSS-NR CUBIN dispatches so the Vulkan driver restores its internal descriptor pool (TIC/TSC) after
    // VK_EXT_descriptor_heap work on the queue.
    VkDevice classic_restore_device_ = VK_NULL_HANDLE;
    VkSampler classic_restore_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout classic_restore_dsl_ = VK_NULL_HANDLE;
    VkDescriptorPool classic_restore_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet classic_restore_set_ = VK_NULL_HANDLE;
    VkPipelineLayout classic_restore_layout_ = VK_NULL_HANDLE;
    VkPipeline classic_restore_pipeline_ = VK_NULL_HANDLE;
    uint32_t last_ngx_result_ = 0;
    std::string last_error_;
    std::unique_ptr<NgxDlssNr> nr_;
};

// Normalizes FidelityFX/guest camera near/far planes for NGX DLSS Frame Generation.
// Under inverted depth (FFX_UPSCALE_ENABLE_DEPTH_INVERTED), FidelityFX and the title's gfxFsrUpscaler_Dispatch
// (0x1428f014c, 0x1428f02e4..0x1428f0302) swap near/far so camera_near holds the far plane (> camera_far),
// whereas NGX DLSS-G expects cameraNear < cameraFar with depthInverted=true. Unswaps when inverted depth
// yields near > far (or non-finite far in camera_near), and clamps degenerate planes to safe defaults.
void normalize_fg_near_far(float raw_near, float raw_far, bool depth_inverted, float& out_near,
                           float& out_far) noexcept;

// ---------------------------------------------------------------- checking-mode DLSS hook freshness & sanity checks

enum class DlssHookKind : uint8_t {
    RrGbuffer = 0,
    RrPreTransp = 1,
    FgHudless = 2,
};

struct DlssHookCheckStats {
    uint64_t checks_run = 0;
    uint64_t stale_rr = 0;
    uint64_t stale_pre_transp = 0;
    uint64_t stale_hudless = 0;
    uint64_t anomalies_nonfinite = 0;
    uint64_t anomalies_dim_mismatch = 0;
    uint64_t anomalies_bad_camera = 0;
    uint64_t anomalies_out_of_range = 0;
    uint64_t hook_drops = 0;
};

struct DlssParamValidation {
    const char* nonfinite_detail = nullptr;
    const char* dim_detail = nullptr;
    const char* camera_detail = nullptr;
    const char* range_detail = nullptr;

    bool has_nonfinite() const noexcept { return nonfinite_detail != nullptr; }
    bool has_dim_mismatch() const noexcept { return dim_detail != nullptr; }
    bool has_bad_camera() const noexcept { return camera_detail != nullptr; }
    bool has_out_of_range() const noexcept { return range_detail != nullptr; }
    bool ok() const noexcept {
        return !has_nonfinite() && !has_dim_mismatch() && !has_bad_camera() && !has_out_of_range();
    }
};

struct DlssRrCaptureCheckInput {
    uint32_t gbuf0_w = 0;
    uint32_t gbuf0_h = 0;
    uint32_t gbuf1_w = 0;
    uint32_t gbuf1_h = 0;
    uint32_t gbuf2_w = 0;
    uint32_t gbuf2_h = 0;
    uint32_t depth_w = 0;
    uint32_t depth_h = 0;
    bool has_camera = false;
    float cam_right[3] = {1.0f, 0.0f, 0.0f};
    float cam_up[3] = {0.0f, 1.0f, 0.0f};
    float cam_fwd[3] = {0.0f, 0.0f, 1.0f};
    float tan_half_fov_x = 1.0f;
    float tan_half_fov_y = 0.57735027f;
};

struct DlssEvalCheckInput {
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t output_w = 0;
    uint32_t output_h = 0;

    // Backing resource extents (0 = omitted / not applicable).
    uint32_t color_w = 0;
    uint32_t color_h = 0;
    uint32_t depth_w = 0;
    uint32_t depth_h = 0;
    uint32_t mv_w = 0;
    uint32_t mv_h = 0;
    uint32_t output_res_w = 0;
    uint32_t output_res_h = 0;

    // Captured hook buffer extents when bound/candidate for this evaluation (0 = absent).
    uint32_t rr_gbuf_w = 0;
    uint32_t rr_gbuf_h = 0;
    uint32_t rr_pre_transp_w = 0;
    uint32_t rr_pre_transp_h = 0;
    uint32_t fg_hudless_w = 0;
    uint32_t fg_hudless_h = 0;

    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    float mv_scale_x = 1.0f;
    float mv_scale_y = 1.0f;
    bool check_exposure = false;
    float pre_exposure = 1.0f;
    float exposure_scale = 1.0f;
    float frame_time_delta_ms = 0.0f;

    bool check_camera_planes = false;
    float camera_near = 0.1f;
    float camera_far = 10000.0f;
    bool inverted_depth = true;

    bool check_camera_fov = false;
    float camera_fov = 1.0471976f;
    bool allow_zero_fov = false;
};

// Pure validation helpers shared between checking-mode runtime paths and unit tests.
// Allows age 0 (same frame) and age 1 (1-frame pipelined command-list close overlapping prior PresentX's
// profile_frame_ increment); age >= 2 means at least one full frame completed without recapturing.
inline bool is_dlss_capture_stale(uint64_t capture_frame, uint64_t eval_frame) noexcept {
    return eval_frame > capture_frame && (eval_frame - capture_frame) > 1u;
}
DlssParamValidation validate_dlss_rr_capture_params(const DlssRrCaptureCheckInput& in) noexcept;
DlssParamValidation validate_dlss_eval_params(const DlssEvalCheckInput& in) noexcept;
DlssParamValidation validate_dlss_hudless_hdr_params(const DlssHudlessHdrParams& hdr) noexcept;

struct DlssStopSummary {
    DlssSrMode sr_mode = DlssSrMode::Off;
    bool sr_active = false;
    uint64_t sr_creates = 0;
    uint64_t sr_evals = 0;

    bool rr_enabled = false;
    bool rr_active = false;
    uint64_t rr_creates = 0;
    uint64_t rr_gbuf_captures = 0;
    uint64_t rr_pre_transp_captures = 0;
    uint64_t rr_pre_transp_bound = 0;
    uint64_t rr_evals = 0;

    bool nr_enabled = false;
    bool nr_active = false;
    uint64_t nr_creates = 0;
    uint64_t nr_evals = 0;

    DlssFgMode fg_mode = DlssFgMode::Off;
    bool fg_active = false;
    uint32_t fg_multi_frame_count = 0;
    uint64_t fg_creates = 0;
    uint64_t fg_hudless_captures = 0;
    uint64_t fg_evals = 0;
    uint64_t fg_generated_presented = 0;
    uint64_t fg_skipped = 0;
};

// Format a concise one-line DLSS feature counter summary for stop.txt (empty when all features are off and 0).
std::string format_dlss_stop_summary(const DlssStopSummary& s);

// Zero-overhead when off (single relaxed atomic check); owns checking-mode counters and DIAG emission.
class DlssHookChecker {
  public:
    // Number of consecutive evaluations with seen_any == false while the hook's feature is active before emitting a
    // one-shot `reason=never_captured` stale warning (tolerates 1-2 startup frames before the pass hook first runs).
    static constexpr uint64_t kNeverCapturedGraceEvals = 3;

    bool enabled() const noexcept { return __builtin_expect(enabled_.load(std::memory_order_relaxed), 0); }
    void set_enabled(bool enabled) noexcept { enabled_.store(enabled, std::memory_order_relaxed); }

    void check_rr_capture(uint64_t frame, const DlssRrCaptureCheckInput& in) noexcept {
        if (__builtin_expect(!enabled(), 1))
            return;
        check_rr_capture_slow(frame, in);
    }
    void check_hudless_hdr(uint64_t frame, const DlssHudlessHdrParams& hdr) noexcept {
        if (__builtin_expect(!enabled(), 1))
            return;
        check_hudless_hdr_slow(frame, hdr);
    }
    void check_eval(const char* hook, uint64_t frame, const DlssEvalCheckInput& in) noexcept {
        if (__builtin_expect(!enabled(), 1))
            return;
        check_eval_slow(hook, frame, in);
    }
    void check_freshness(DlssHookKind kind, bool valid, bool seen_any, uint64_t capture_frame,
                         uint64_t eval_frame) noexcept {
        if (__builtin_expect(!enabled(), 1))
            return;
        check_freshness_slow(kind, valid, seen_any, capture_frame, eval_frame);
    }
    void record_validation(const char* hook, uint64_t frame, const DlssParamValidation& v) noexcept {
        if (__builtin_expect(!enabled(), 1))
            return;
        record_validation_slow(hook, frame, v);
    }
    void note_drop(const char* hook, const char* reason, uint64_t frame) noexcept {
        if (__builtin_expect(!enabled(), 1))
            return;
        note_drop_slow(hook, reason, frame);
    }
    // Emits a rate-limited W gpu.dlss_hook_stale unconditionally (even outside --checking) for unexpected drops.
    void note_drop_always(const char* hook, const char* reason, uint64_t frame) noexcept {
        note_drop_slow(hook, reason, frame);
    }

    DlssHookCheckStats stats() const noexcept;
    void reset_stats() noexcept;

  private:
    void check_rr_capture_slow(uint64_t frame, const DlssRrCaptureCheckInput& in) noexcept;
    void check_hudless_hdr_slow(uint64_t frame, const DlssHudlessHdrParams& hdr) noexcept;
    void check_eval_slow(const char* hook, uint64_t frame, const DlssEvalCheckInput& in) noexcept;
    void check_freshness_slow(DlssHookKind kind, bool valid, bool seen_any, uint64_t capture_frame,
                              uint64_t eval_frame) noexcept;
    void record_validation_slow(const char* hook, uint64_t frame, const DlssParamValidation& v) noexcept;
    void note_drop_slow(const char* hook, const char* reason, uint64_t frame) noexcept;

    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> checks_run_{0};
    std::atomic<uint64_t> stale_rr_{0};
    std::atomic<uint64_t> stale_pre_transp_{0};
    std::atomic<uint64_t> stale_hudless_{0};
    std::atomic<uint64_t> anomalies_nonfinite_{0};
    std::atomic<uint64_t> anomalies_dim_mismatch_{0};
    std::atomic<uint64_t> anomalies_bad_camera_{0};
    std::atomic<uint64_t> anomalies_out_of_range_{0};
    std::atomic<uint64_t> hook_drops_{0};
    std::atomic<uint64_t> rr_evals_without_capture_{0};
    std::atomic<uint64_t> rr_pre_transp_evals_without_capture_{0};
    std::atomic<uint64_t> fg_hudless_evals_without_capture_{0};
    std::atomic<bool> rr_never_captured_emitted_{false};
    std::atomic<bool> rr_pre_transp_never_captured_emitted_{false};
    std::atomic<bool> fg_hudless_never_captured_emitted_{false};
};

} // namespace host::gfx
