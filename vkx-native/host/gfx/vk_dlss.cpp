#include "diag/diag.h"
#include "diag/timeline.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "gfx/vk_backend.h"
#include "gfx/vk_fsr.h"
#include "gfx/vk_dlss_internal.h"
#include "gfx/vk_dlss_state.h"
#include "gfx/vk_present_state.h"
#include "os/self.h"

namespace host::gfx {

namespace dlss_detail {

namespace {

constexpr uint32_t kDlssColorSanitizeCompSpv[] = {
#include "dlss_color_sanitize_comp.inc"
};

struct ColorSanitizePushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
};
static_assert(sizeof(ColorSanitizePushConstants) == 8);

constexpr uint32_t kColorSanitizeDescRing = 16;

struct DlssColorSanitizeState {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet sets[kColorSanitizeDescRing]{};
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t set_cursor = 0;
};

std::unordered_map<const VkDeviceContext*, DlssColorSanitizeState> g_color_sanitize_states;

} // namespace

std::mutex g_dlss_aux_mutex;
std::unordered_map<const VkDeviceContext*, std::pair<uint32_t, uint32_t>> g_fg_present_subrects;

bool ensure_color_sanitize_pipeline(const VkDeviceContext* owner, VkDevice dev, VkPipelineCache cache) {
    if (!owner || dev == VK_NULL_HANDLE)
        return false;
    {
        std::lock_guard<std::mutex> lk(g_dlss_aux_mutex);
        auto it = g_color_sanitize_states.find(owner);
        if (it != g_color_sanitize_states.end() && it->second.pipeline != VK_NULL_HANDLE)
            return true;
    }

    DlssColorSanitizeState st{};
    auto cleanup = [&]() {
        if (st.pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(dev, st.pipeline, nullptr);
        if (st.layout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(dev, st.layout, nullptr);
        if (st.pool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(dev, st.pool, nullptr);
        if (st.dsl != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(dev, st.dsl, nullptr);
        st = {};
    };

    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = 1;
    dsl_ci.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &st.dsl) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ColorSanitizePushConstants)};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &st.dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &st.layout) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kColorSanitizeDescRing};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kColorSanitizeDescRing;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(dev, &pool_ci, nullptr, &st.pool) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkDescriptorSetLayout set_layouts[kColorSanitizeDescRing];
    for (uint32_t i = 0; i < kColorSanitizeDescRing; ++i)
        set_layouts[i] = st.dsl;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = st.pool;
    ds_ai.descriptorSetCount = kColorSanitizeDescRing;
    ds_ai.pSetLayouts = set_layouts;
    if (vkAllocateDescriptorSets(dev, &ds_ai, st.sets) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm_ci.codeSize = sizeof(kDlssColorSanitizeCompSpv);
    sm_ci.pCode = kDlssColorSanitizeCompSpv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = mod;
    cp_ci.stage.pName = "main";
    cp_ci.layout = st.layout;
    const VkResult res = vkCreateComputePipelines(dev, cache, 1, &cp_ci, nullptr, &st.pipeline);
    vkDestroyShaderModule(dev, mod, nullptr);
    if (res != VK_SUCCESS) {
        cleanup();
        return false;
    }

    std::lock_guard<std::mutex> lk(g_dlss_aux_mutex);
    auto& slot = g_color_sanitize_states[owner];
    if (slot.pipeline != VK_NULL_HANDLE) {
        cleanup();
        return true;
    }
    slot = st;
    return true;
}

void destroy_color_sanitize_pipeline(const VkDeviceContext* owner, VkDevice dev) noexcept {
    DlssColorSanitizeState st{};
    {
        std::lock_guard<std::mutex> lk(g_dlss_aux_mutex);
        auto it = g_color_sanitize_states.find(owner);
        if (it == g_color_sanitize_states.end())
            return;
        st = it->second;
        g_color_sanitize_states.erase(it);
    }
    if (dev != VK_NULL_HANDLE) {
        if (st.pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(dev, st.pipeline, nullptr);
        if (st.layout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(dev, st.layout, nullptr);
        if (st.pool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(dev, st.pool, nullptr);
        if (st.dsl != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(dev, st.dsl, nullptr);
    }
}

void dispatch_color_sanitize_in_place(const VkDeviceContext* owner, VkDevice dev, VkCommandBuffer cmd, VkImage image,
                                      VkImageView view, VkImageAspectFlags aspect, VkImageLayout layout, uint32_t w,
                                      uint32_t h) noexcept {
    if (!owner || dev == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE || image == VK_NULL_HANDLE || view == VK_NULL_HANDLE ||
        layout != VK_IMAGE_LAYOUT_GENERAL || w == 0 || h == 0) {
        return;
    }
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(g_dlss_aux_mutex);
        auto it = g_color_sanitize_states.find(owner);
        if (it == g_color_sanitize_states.end() || it->second.pipeline == VK_NULL_HANDLE)
            return;
        pipeline = it->second.pipeline;
        pl = it->second.layout;
        set = it->second.sets[it->second.set_cursor++ % kColorSanitizeDescRing];
    }

    VkDescriptorImageInfo di{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &di;
    vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);

    VkImageMemoryBarrier2 pre{};
    fill_dlss_image_barrier(pre, image, aspect ? aspect : VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    ColorSanitizePushConstants pc{w, h};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (w + 63u) / 64u, (h + 7u) / 8u, 1u);

    VkImageMemoryBarrier2 post{};
    fill_dlss_image_barrier(post, image, aspect ? aspect : VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    dep.pImageMemoryBarriers = &post;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace dlss_detail

// ---------------------------------------------------------------- opt-in NGX DLSS Super Resolution
std::string VkDeviceContext::resolve_dlss_feature_dir() const {
    if (!config_.dlss_feature_dir.empty())
        return config_.dlss_feature_dir;
    std::error_code ec;
    if (std::filesystem::is_directory("/dlss", ec))
        return "/dlss";
    if (std::filesystem::path p = os::self_executable(); !p.empty()) {
        for (int i = 0; i < 8 && p.has_parent_path(); ++i) {
            p = p.parent_path();
            const std::filesystem::path cand = p / "local/third-party/dlss/lib/" HOST_GFX_NGX_PLATFORM "/rel";
            if (std::filesystem::is_directory(cand, ec))
                return cand.string();
            const std::filesystem::path git_file = p / ".git";
            if (std::filesystem::is_regular_file(git_file, ec)) {
                std::ifstream gf(git_file);
                std::string line;
                if (std::getline(gf, line) && line.rfind("gitdir:", 0) == 0) {
                    std::string gd = line.substr(7);
                    while (!gd.empty() && (gd.front() == ' ' || gd.front() == '\t'))
                        gd.erase(gd.begin());
                    while (!gd.empty() && (gd.back() == '\r' || gd.back() == '\n' || gd.back() == ' '))
                        gd.pop_back();
                    std::filesystem::path gp(gd);
                    if (gp.is_relative())
                        gp = (p / gp).lexically_normal();
                    // .git/worktrees/<name> -> main repo root is two levels above .git
                    const std::filesystem::path commondir_file = gp / "commondir";
                    if (std::filesystem::is_regular_file(commondir_file, ec)) {
                        std::ifstream cf(commondir_file);
                        std::string rel;
                        if (std::getline(cf, rel)) {
                            while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n'))
                                rel.pop_back();
                            std::filesystem::path common = (gp / rel).lexically_normal();
                            const std::filesystem::path main_cand =
                                common.parent_path() / "local/third-party/dlss/lib/" HOST_GFX_NGX_PLATFORM "/rel";
                            if (std::filesystem::is_directory(main_cand, ec))
                                return main_cand.string();
                        }
                    }
                }
            }
        }
    }
    return "local/third-party/dlss/lib/" HOST_GFX_NGX_PLATFORM "/rel";
}

std::string VkDeviceContext::resolve_dlss_data_dir() const {
    if (!config_.dlss_data_dir.empty())
        return config_.dlss_data_dir;
    return "./ngx";
}

NgxDlss& VkDeviceContext::ngx_for_fg_test() { return dlss_->ngx_dlss; }

bool VkDeviceContext::init_ngx_dlss() {
    std::lock_guard<std::mutex> dl(dlss_->mutex);
    dlss_sr_active_ = false;
    dlss_fg_active_ = false;
    dlss_nr_active_ = false;
    dlss_fg_multi_frame_count_ = 0;
    dlss_fg_multi_frame_count_max_ = 0;
    dlss_->sr_caps_cache_valid = false;
    dlss_->rr_pre_transp_src_image = VK_NULL_HANDLE;
    const bool want_sr = (config_.dlss_sr_mode != DlssSrMode::Off);
    const bool want_fg = (config_.dlss_fg_mode != DlssFgMode::Off);
    const bool want_nr = config_.dlss_nr;
    if (!want_sr && !want_fg && !want_nr)
        return false;
    const std::string feature_dir = resolve_dlss_feature_dir();
    const std::string data_dir = resolve_dlss_data_dir();
    // Resolve the single source of truth for initial DLSS target dimensions: prefer the live Vulkan surface /
    // swapchain extent (latched after SDL fullscreen sync), falling back to published window pixels, then config_.
    const uint32_t win_w = window_pixel_w_.load(std::memory_order_acquire);
    const uint32_t win_h = window_pixel_h_.load(std::memory_order_acquire);
    const uint32_t init_target_w = (present_->target_extent.width > 0 && present_->target_extent.height > 0)
                                       ? present_->target_extent.width
                                       : ((win_w > 0 && win_h > 0) ? win_w : config_.width);
    const uint32_t init_target_h = (present_->target_extent.width > 0 && present_->target_extent.height > 0)
                                       ? present_->target_extent.height
                                       : ((win_w > 0 && win_h > 0) ? win_h : config_.height);

    if ((want_sr || want_fg) && NgxDlss::available()) {
        if (!dlss_->ngx_dlss.initialize(instance_, phys_, device_, feature_dir, data_dir)) {
            char quoted[768];
            DIAG(gpu_dlss_failed, "type=initialize text=%s",
                 diag::quote(quoted, sizeof quoted, dlss_->ngx_dlss.last_error().c_str()));
        } else {
            if (want_sr) {
                const DlssQualityMode qm = to_dlss_quality_mode(config_.dlss_sr_mode);
                const DlssSrCapabilities caps = dlss_->ngx_dlss.query_sr_capabilities(init_target_w, init_target_h, qm);
                if (!caps.sr_available) {
                    char quoted[768];
                    DIAG(gpu_dlss_failed, "type=sr_capabilities text=%s",
                         diag::quote(quoted, sizeof quoted, caps.diagnostic.c_str()));
                } else {
                    dlss_sr_active_ = true;
                    char quoted_dir[512];
                    DIAG(gpu_dlss_status,
                         "what=sr_active mode=%s quality=%s present=%ux%u optimal_render=%ux%u sharpness=%.3f "
                         "feature_dir=%s preset=%u rr_preset=%u",
                         dlss_sr_mode_name(config_.dlss_sr_mode), dlss_quality_mode_name(qm), init_target_w,
                         init_target_h, caps.optimal_render_w, caps.optimal_render_h, caps.sharpness,
                         diag::quote(quoted_dir, sizeof quoted_dir, feature_dir.c_str()),
                         unsigned(config_.dlss_render_preset), unsigned(config_.dlss_rr_render_preset));
                    if (config_.dlss_rr) {
                        const DlssRrCapabilities rr = dlss_->ngx_dlss.query_rr_capabilities();
                        dlss_rr_available_ = rr.rr_available;
                        char quoted[512];
                        DIAG(gpu_dlss_status, "what=rr_capabilities available=%d text=%s", int(rr.rr_available),
                             diag::quote(quoted, sizeof quoted,
                                         rr.rr_available ? "NGX runtime ready" : rr.diagnostic.c_str()));
                        if (!rr.rr_available) {
                            DIAG(gpu_dlss_failed, "type=rr_capabilities text=%s",
                                 diag::quote(quoted, sizeof quoted, rr.diagnostic.c_str()));
                        }
                    }
                }
            }

            if (want_fg) {
                const DlssFgCapabilities fg = dlss_->ngx_dlss.query_fg_capabilities();
                if (!fg.fg_available || fg.multi_frame_count_max == 0) {
                    char quoted[768];
                    DIAG(gpu_dlss_failed, "type=fg_capabilities text=%s",
                         diag::quote(quoted, sizeof quoted, fg.diagnostic.c_str()));
                } else {
                    const uint32_t requested = host::gfx::dlss_fg_multi_frame_count(config_.dlss_fg_mode);
                    const uint32_t max_allowed = std::min(fg.multi_frame_count_max, DlssState::kMaxFgMultiFrames);
                    const uint32_t clamped = std::min(requested, max_allowed);
                    if (clamped < requested) {
                        DIAG(gpu_dlss_status,
                             "what=fg_mode_clamped mode=%s requested=%u clamped=%u multiplier=%ux hw_max=%u",
                             dlss_fg_mode_name(config_.dlss_fg_mode), requested, clamped, clamped + 1,
                             fg.multi_frame_count_max);
                    }
                    if (clamped > 0) {
                        dlss_fg_active_ = true;
                        dlss_fg_multi_frame_count_ = clamped;
                        dlss_fg_multi_frame_count_max_ = fg.multi_frame_count_max;
                        char quoted_dir[512];
                        DIAG(gpu_dlss_status,
                             "what=fg_active mode=%s multi_frame_count=%u multiplier=%ux hw_max=%u "
                             "hw_max_multiplier=%ux target=%ux%u feature_dir=%s",
                             dlss_fg_mode_name(config_.dlss_fg_mode), dlss_fg_multi_frame_count_,
                             dlss_fg_multi_frame_count_ + 1, dlss_fg_multi_frame_count_max_,
                             dlss_fg_multi_frame_count_max_ + 1, init_target_w, init_target_h,
                             diag::quote(quoted_dir, sizeof quoted_dir, feature_dir.c_str()));
                    }
                }
            }
        }
    } else if (want_sr || want_fg) {
        DIAG(gpu_dlss_failed, "type=ngx_unavailable sr=%s fg=%s text=\"NGX DLSS SDK not compiled into host\"",
             dlss_sr_mode_name(config_.dlss_sr_mode), dlss_fg_mode_name(config_.dlss_fg_mode));
    }

    if (want_nr) {
        std::string nr_err;
        if (!dlss_->ngx_dlss.initialize_nr(instance_, phys_, device_, feature_dir, data_dir, &nr_err,
                                           config_.dlss_nr_dll_path)) {
            char quoted[768];
            DIAG(gpu_dlss_failed, "type=nr_initialize text=%s", diag::quote(quoted, sizeof quoted, nr_err.c_str()));
        } else {
            const DlssNrCapabilities nr = dlss_->ngx_dlss.query_nr_capabilities();
            dlss_nr_active_ = nr.nr_available;
            char quoted[512];
            DIAG(gpu_dlss_status,
                 "what=nr_capabilities available=%d arch=%#x preset=%u intensity=%.2f target=%ux%u text=%s",
                 int(nr.nr_available), nr.gpu_arch, config_.dlss_nr_render_preset, config_.dlss_nr_intensity,
                 init_target_w, init_target_h,
                 diag::quote(quoted, sizeof quoted, nr.nr_available ? nr.dll_path.c_str() : nr.diagnostic.c_str()));
            if (!nr.nr_available) {
                DIAG(gpu_dlss_failed, "type=nr_capabilities text=%s",
                     diag::quote(quoted, sizeof quoted, nr.diagnostic.c_str()));
            }
        }
    }

    if (!dlss_sr_active_ && !dlss_fg_active_ && !dlss_nr_active_) {
        dlss_->ngx_dlss.shutdown();
        return false;
    }
    return true;
}

bool VkDeviceContext::dlss_probe_features(uint32_t width, uint32_t height, uint32_t& created_mask, std::string& why) {
    created_mask = 0;
    why.clear();
    const bool sr = dlss_sr_active_, fg = dlss_fg_active_ && !config_.motion_fg, rr = dlss_rr_active(), nr = dlss_nr_active_;
    if (!sr && !fg && !rr && !nr)
        return false;
    NgxDlss& ngx = dlss_->ngx_dlss;
    const DlssQualityMode qm = sr ? to_dlss_quality_mode(config_.dlss_sr_mode) : DlssQualityMode::MaxQuality;
    const DlssSrCapabilities caps = sr ? ngx.query_sr_capabilities(width, height, qm) : DlssSrCapabilities{};
    const uint32_t rw = caps.optimal_render_w ? caps.optimal_render_w : width;
    const uint32_t rh = caps.optimal_render_h ? caps.optimal_render_h : height;
    void* fg_handle = nullptr;
    bool sr_ok = false, rr_ok = false, fg_ok = false, nr_ok = false;
    std::string fg_err, nr_err, sr_err, rr_err;
    const bool ran = run_now([&](VkCommandBuffer cmd) {
        if (sr) {
            DlssSrCreateParams p;
            p.render_width = rw;
            p.render_height = rh;
            p.target_width = width;
            p.target_height = height;
            p.quality = qm;
            p.render_preset = config_.dlss_render_preset;
            sr_ok = ngx.create_sr_feature(cmd, p);
            if (!sr_ok)
                sr_err = ngx.last_error();
        }
        if (rr) {
            DlssRrCreateParams p;
            p.render_width = rw;
            p.render_height = rh;
            p.target_width = width;
            p.target_height = height;
            p.quality = qm;
            rr_ok = ngx.create_rr_feature(cmd, p);
            if (!rr_ok)
                rr_err = ngx.last_error();
        }
        if (fg) {
            DlssFgCreateParams p;
            p.width = width;
            p.height = height;
            p.backbuffer_format = VK_FORMAT_B8G8R8A8_UNORM;
            fg_ok = ngx.create_fg_handle(cmd, p, fg_handle, &fg_err) && fg_handle;
        }
        if (nr) {
            DlssNrCreateParams p;
            p.width = width;
            p.height = height;
            nr_ok = ngx.create_nr_feature(cmd, p, &nr_err);
        }
    });
    if (!ran)
        why += "the synchronous submission failed; ";
    created_mask = (sr_ok && ngx.sr_feature_created() ? 1u : 0u) | (fg_ok ? 2u : 0u) |
                   (rr_ok && ngx.rr_feature_created() ? 4u : 0u) | (nr_ok && ngx.nr_feature_created() ? 8u : 0u);
    const auto add = [&](bool want, bool ok, const char* name, const std::string& err) {
        if (want && !ok)
            why += std::string(name) + ": " + (err.empty() ? "not created" : err) + "; ";
    };
    add(sr, sr_ok, "SR", sr_err);
    add(fg, fg_ok, "FG", fg_err);
    add(rr, rr_ok, "RR", rr_err);
    add(nr, nr_ok, "NR", nr_err);
    // Released again: the frames create their own at their sizes (the submission above has finished).
    if (sr_ok)
        ngx.destroy_sr_feature();
    if (rr_ok)
        ngx.destroy_rr_feature();
    if (fg_handle)
        ngx.release_fg_handle(fg_handle);
    if (nr_ok)
        ngx.destroy_nr_feature();
    return true;
}

bool VkDeviceContext::dlss_sr_query_optimal(uint32_t output_w, uint32_t output_h, uint32_t& out_render_w,
                                            uint32_t& out_render_h, float& out_sharpness) const {
    out_render_w = output_w;
    out_render_h = output_h;
    out_sharpness = 0.0f;
    if (fsr_) {
        out_render_w = uint32_t(output_w * config_.fsr_scale + 0.5f);
        out_render_h = uint32_t(output_h * config_.fsr_scale + 0.5f);
        return out_render_w && out_render_h;
    }
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    if (!dlss_sr_active_ || !dlss_->ngx_dlss.initialized() || output_w == 0 || output_h == 0)
        return false;
    const DlssSrCapabilities caps =
        dlss_->ngx_dlss.query_sr_capabilities(output_w, output_h, to_dlss_quality_mode(config_.dlss_sr_mode));
    if (!caps.sr_available || caps.optimal_render_w == 0 || caps.optimal_render_h == 0)
        return false;
    out_render_w = caps.optimal_render_w;
    out_render_h = caps.optimal_render_h;
    out_sharpness = caps.sharpness;
    return true;
}

uint64_t VkDeviceContext::dlss_sr_vram_bytes() const {
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    if (!dlss_sr_active_ || !dlss_->ngx_dlss.initialized())
        return 0;
    uint64_t bytes = 0;
    return dlss_->ngx_dlss.query_sr_vram_usage(bytes) ? bytes : 0;
}

bool VkDeviceContext::dlss_ngx_initialized() const {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->initialized, 0))
        return dlss_->test_ops->initialized();
    return dlss_->ngx_dlss.initialized();
}

bool VkDeviceContext::dlss_ngx_sr_created() const {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->sr_created, 0))
        return dlss_->test_ops->sr_created();
    return dlss_->ngx_dlss.sr_feature_created();
}

bool VkDeviceContext::dlss_ngx_rr_created() const {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->rr_created, 0))
        return dlss_->test_ops->rr_created();
    return dlss_->ngx_dlss.rr_feature_created();
}

bool VkDeviceContext::dlss_ngx_nr_created() const {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->nr_created, 0))
        return dlss_->test_ops->nr_created();
    return dlss_->ngx_dlss.nr_feature_created();
}

DlssSrCapabilities VkDeviceContext::dlss_ngx_query_sr_caps(uint32_t target_w, uint32_t target_h,
                                                           DlssQualityMode quality) const {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->query_sr_caps, 0))
        return dlss_->test_ops->query_sr_caps(target_w, target_h, quality);
    return dlss_->ngx_dlss.query_sr_capabilities(target_w, target_h, quality);
}

bool VkDeviceContext::dlss_ngx_create_sr(VkCommandBuffer cmd, const DlssSrCreateParams& params) {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->create_sr, 0))
        return dlss_->test_ops->create_sr(cmd, params);
    return dlss_->ngx_dlss.create_sr_feature(cmd, params);
}

bool VkDeviceContext::dlss_ngx_create_rr(VkCommandBuffer cmd, const DlssRrCreateParams& params) {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->create_rr, 0))
        return dlss_->test_ops->create_rr(cmd, params);
    return dlss_->ngx_dlss.create_rr_feature(cmd, params);
}

bool VkDeviceContext::dlss_ngx_create_nr(VkCommandBuffer cmd, const DlssNrCreateParams& params,
                                         std::string* out_error) {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->create_nr, 0))
        return dlss_->test_ops->create_nr(cmd, params, out_error);
    return dlss_->ngx_dlss.create_nr_feature(cmd, params, out_error);
}

void VkDeviceContext::dlss_ngx_destroy_sr() {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->destroy_sr, 0)) {
        dlss_->test_ops->destroy_sr();
        return;
    }
    dlss_->ngx_dlss.destroy_sr_feature();
}

void VkDeviceContext::dlss_ngx_destroy_rr() {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->destroy_rr, 0)) {
        dlss_->test_ops->destroy_rr();
        return;
    }
    dlss_->ngx_dlss.destroy_rr_feature();
}

void VkDeviceContext::dlss_ngx_destroy_nr() {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->destroy_nr, 0)) {
        dlss_->test_ops->destroy_nr();
        return;
    }
    dlss_->ngx_dlss.destroy_nr_feature();
}

bool VkDeviceContext::dlss_ngx_evaluate_sr(VkCommandBuffer cmd, const DlssSrEvalParams& params,
                                           std::string* out_error) {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->evaluate_sr, 0))
        return dlss_->test_ops->evaluate_sr(cmd, params, out_error);
    return dlss_->ngx_dlss.evaluate_sr(cmd, params, out_error);
}

bool VkDeviceContext::dlss_ngx_evaluate_rr(VkCommandBuffer cmd, const DlssRrEvalParams& params,
                                           std::string* out_error) {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->evaluate_rr, 0))
        return dlss_->test_ops->evaluate_rr(cmd, params, out_error);
    return dlss_->ngx_dlss.evaluate_rr(cmd, params, out_error);
}

bool VkDeviceContext::dlss_ngx_evaluate_nr(VkCommandBuffer cmd, const DlssNrEvalParams& params,
                                           std::string* out_error) {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->evaluate_nr, 0))
        return dlss_->test_ops->evaluate_nr(cmd, params, out_error);
    return dlss_->ngx_dlss.evaluate_nr(cmd, params, out_error);
}

std::string VkDeviceContext::dlss_ngx_last_error() const {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->last_error, 0))
        return dlss_->test_ops->last_error();
    return dlss_->ngx_dlss.last_error();
}

bool VkDeviceContext::dlss_run_now(const std::function<void(VkCommandBuffer)>& record) {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->run_now, 0))
        return dlss_->test_ops->run_now(record);
    return run_now(record);
}

void VkDeviceContext::dlss_wait_idle() {
    if (__builtin_expect(dlss_->test_ops && dlss_->test_ops->wait_idle, 0)) {
        dlss_->test_ops->wait_idle();
        return;
    }
    wait_idle();
}

void VkDeviceContext::destroy_dlss_sr_rr_features_eval_locked() {
    if (dlss_ngx_sr_created())
        dlss_ngx_destroy_sr();
    if (dlss_ngx_rr_created())
        dlss_ngx_destroy_rr();
    dlss_->sr_ctx_id = 0;
    dlss_->rr_ctx_id = 0;
    dlss_->sr_create_params = {};
    dlss_sr_render_w_.store(0, std::memory_order_release);
    dlss_sr_render_h_.store(0, std::memory_order_release);
    dlss_->rr_create_params = {};
    dlss_->sr_pending_destroy.store(false, std::memory_order_release);
    dlss_->sr_fallback_needed.store(false, std::memory_order_release);
    dlss_->sr_destroy_serial = 0;
    dlss_->sr_needs_first_eval_reset = false;
    dlss_->rr_needs_first_eval_reset = false;
}

void VkDeviceContext::dlss_sr_destroy_context(uint64_t ctx_id) {
    std::lock_guard<std::mutex> dl(dlss_->mutex);
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    if (fsr_) {
        fsr_forget(*fsr_, ctx_id);
        return;
    }
    if (!dlss_sr_active_ || (!dlss_ngx_sr_created() && !dlss_ngx_rr_created()) ||
        (dlss_->sr_ctx_id != ctx_id && dlss_->rr_ctx_id != ctx_id))
        return;
    const uint64_t sub = submitted_serial();
    const uint64_t done = completed_serial();
    if (done >= sub) {
        destroy_dlss_sr_rr_features_eval_locked();
    } else {
        dlss_->sr_destroy_serial = sub;
        dlss_->sr_pending_destroy.store(true, std::memory_order_release);
    }
}

void VkDeviceContext::reap_dlss_destroy(uint64_t completed_ticket) {
    if (!dlss_sr_active_ || !dlss_->sr_pending_destroy.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    if (dlss_->sr_pending_destroy.load(std::memory_order_relaxed) && completed_ticket >= dlss_->sr_destroy_serial)
        destroy_dlss_sr_rr_features_eval_locked();
}

bool VkDeviceContext::dlss_sr_ensure_features_locked(const DlssContextCreateDesc& desc, uint32_t cur_rw,
                                                     uint32_t cur_rh, uint32_t* out_max_rw, uint32_t* out_max_rh) {
    if (!dlss_sr_active_ || !dlss_ngx_initialized())
        return false;

    // Settle any deferred destroy from an earlier ffxDestroyContext before creating new features so
    // completion_thread_'s reap_dlss_destroy() cannot destroy a newly-created RR/SR feature when run_now() retires.
    if (dlss_->sr_pending_destroy.load(std::memory_order_acquire)) {
        dlss_wait_idle();
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        if (dlss_->sr_pending_destroy.load(std::memory_order_relaxed))
            destroy_dlss_sr_rr_features_eval_locked();
    }

    const uint32_t target_w = desc.output_width;
    const uint32_t target_h = desc.output_height;
    const DlssQualityMode quality = to_dlss_quality_mode(config_.dlss_sr_mode);

    uint32_t max_rw = (desc.max_render_width >= cur_rw) ? desc.max_render_width : cur_rw;
    uint32_t max_rh = (desc.max_render_height >= cur_rh) ? desc.max_render_height : cur_rh;
    if (target_w > 0 && target_h > 0) {
        if (!dlss_->sr_caps_cache_valid || dlss_->sr_caps_cache_tw != target_w || dlss_->sr_caps_cache_th != target_h ||
            dlss_->sr_caps_cache_quality != quality) {
            const DlssSrCapabilities caps = dlss_ngx_query_sr_caps(target_w, target_h, quality);
            dlss_->sr_caps_cache_valid = caps.sr_available;
            dlss_->sr_caps_cache_tw = target_w;
            dlss_->sr_caps_cache_th = target_h;
            dlss_->sr_caps_cache_quality = quality;
            dlss_->sr_caps_cache_max_rw = caps.max_render_w;
            dlss_->sr_caps_cache_max_rh = caps.max_render_h;
        }
        if (dlss_->sr_caps_cache_valid && dlss_->sr_caps_cache_max_rw > 0 && dlss_->sr_caps_cache_max_rh > 0) {
            max_rw = std::min(max_rw, dlss_->sr_caps_cache_max_rw);
            max_rh = std::min(max_rh, dlss_->sr_caps_cache_max_rh);
        }
        max_rw = std::min(max_rw, target_w);
        max_rh = std::min(max_rh, target_h);
    }
    max_rw = std::max(max_rw, cur_rw);
    max_rh = std::max(max_rh, cur_rh);

    DlssSrCreateParams want{};
    want.render_width = max_rw;
    want.render_height = max_rh;
    want.target_width = target_w;
    want.target_height = target_h;
    want.quality = quality;
    want.render_preset = config_.dlss_render_preset;
    want.feature_flags = kDlssSrFlagNone;
    if (desc.hdr)
        want.feature_flags |= kDlssSrFlagIsHdr;
    if (desc.low_res_mv)
        want.feature_flags |= kDlssSrFlagMvLowRes;
    if (desc.mv_jittered)
        want.feature_flags |= kDlssSrFlagMvJittered;
    if (desc.inverted_depth)
        want.feature_flags |= kDlssSrFlagDepthInverted;
    if (desc.auto_exposure)
        want.feature_flags |= kDlssSrFlagAutoExposure;

    // DLSS Ray Reconstruction does not support Dynamic Resolution Scaling (dlss_rr_integration_guide.md "Dynamic
    // Resolution Support"): always create RR at the exact current render dimensions and recreate cleanly whenever
    // render resolution changes rather than reusing a larger handle with a shrunk subrect.
    DlssRrCreateParams rr_want{};
    rr_want.render_width = cur_rw ? cur_rw : want.render_width;
    rr_want.render_height = cur_rh ? cur_rh : want.render_height;
    rr_want.target_width = want.target_width;
    rr_want.target_height = want.target_height;
    rr_want.quality = want.quality;
    rr_want.feature_flags = want.feature_flags;
    rr_want.enable_output_subrects = want.enable_output_subrects;
    rr_want.roughness_packed_in_normals = true;
    rr_want.use_hw_depth = true;
    rr_want.render_preset = config_.dlss_rr_render_preset;

    auto drs_compat_sr = [cur_rw, cur_rh](const DlssSrCreateParams& existing, const DlssSrCreateParams& next) {
        return cur_rw <= existing.render_width && cur_rh <= existing.render_height &&
               next.render_width <= existing.render_width && next.render_height <= existing.render_height &&
               existing.target_width == next.target_width && existing.target_height == next.target_height &&
               existing.quality == next.quality && existing.feature_flags == next.feature_flags &&
               existing.enable_output_subrects == next.enable_output_subrects &&
               existing.render_preset == next.render_preset;
    };
    auto exact_compat_rr = [](const DlssRrCreateParams& existing, const DlssRrCreateParams& next) {
        return existing.render_width == next.render_width && existing.render_height == next.render_height &&
               existing.target_width == next.target_width && existing.target_height == next.target_height &&
               existing.quality == next.quality && existing.feature_flags == next.feature_flags &&
               existing.enable_output_subrects == next.enable_output_subrects &&
               existing.roughness_packed_in_normals == next.roughness_packed_in_normals &&
               existing.use_hw_depth == next.use_hw_depth && existing.render_preset == next.render_preset;
    };

    // When DLSS RR is enabled and available, eagerly create only the RR NGX feature — RR replaces SR on every 3D
    // gameplay frame, so skipping eager SR creation saves ~300-500 MiB of 4K NGX driver VRAM. If an SR-only fallback
    // frame (missing RR G-buffer capture) ever executes, gfx_submit blits for that single frame and arms
    // `dlss_->sr_fallback_needed` so the next recording-thread prepare creates SR off gfx_submit without stalling.
    const bool want_rr_feature = config_.dlss_rr && dlss_rr_available_;
    const bool want_sr_feature = !want_rr_feature || dlss_->sr_fallback_needed.load(std::memory_order_acquire);
    bool need_create_rr = false;
    bool had_rr = false;
    bool need_create_sr = false;
    bool had_sr = false;
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        had_rr = dlss_ngx_rr_created();
        had_sr = dlss_ngx_sr_created();
        need_create_rr = want_rr_feature && (!had_rr || dlss_->rr_ctx_id != desc.ctx_id ||
                                             !exact_compat_rr(dlss_->rr_create_params, rr_want));
        need_create_sr = want_sr_feature &&
                         (!had_sr || dlss_->sr_ctx_id != desc.ctx_id || !drs_compat_sr(dlss_->sr_create_params, want));
    }

    if (need_create_rr) {
        TL_ZONE_B(host, "dlss.create_rr", compile);
        bool create_ok = false;
        bool ran = false;
        std::string err_text;
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (had_rr)
                dlss_wait_idle();
            const uint64_t q0_idle = q_submitted_[0].load(std::memory_order_acquire);
            bool need_retry = false;
            create_ok = false;
            ran = dlss_run_now([&](VkCommandBuffer init_cmd) {
                {
                    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
                    if (dlss_ngx_rr_created()) {
                        if (q_submitted_[0].load(std::memory_order_acquire) != q0_idle) {
                            need_retry = true;
                            return;
                        }
                        dlss_ngx_destroy_rr();
                        dlss_->rr_ctx_id = 0;
                        dlss_->rr_create_params = {};
                        dlss_->rr_needs_first_eval_reset = false;
                    }
                }
                // Create without holding dlss_->eval_mutex so completion_thread_ and present() never stall on NGX
                // feature creation / PTX JIT (NgxDlss::ngx_mutex_ serializes NGX calls).
                create_ok = dlss_ngx_create_rr(init_cmd, rr_want);
                if (!create_ok)
                    err_text = dlss_ngx_last_error();
            });
            if (ran && need_retry) {
                had_rr = true;
                continue;
            }
            break;
        }
        if (!ran || !create_ok) {
            if (create_ok) {
                std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
                dlss_ngx_destroy_rr();
            }
            char quoted[768];
            DIAG(gpu_dlss_failed,
                 "type=create_rr context=%llu width=%u height=%u target_width=%u target_height=%u mode=%s "
                 "flags=%#x text=%s",
                 static_cast<unsigned long long>(desc.ctx_id), rr_want.render_width, rr_want.render_height,
                 rr_want.target_width, rr_want.target_height, dlss_quality_mode_name(rr_want.quality),
                 rr_want.feature_flags,
                 diag::quote(quoted, sizeof quoted, !ran ? "submission failed" : err_text.c_str()));
            return false;
        }
        {
            std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
            dlss_->rr_ctx_id = desc.ctx_id;
            dlss_->rr_create_params = rr_want;
            dlss_sr_render_w_.store(rr_want.render_width, std::memory_order_release);
            dlss_sr_render_h_.store(rr_want.render_height, std::memory_order_release);
            dlss_->rr_needs_first_eval_reset = true;
        }
        dlss_->rr_create_count.fetch_add(1, std::memory_order_relaxed);
    }

    if (need_create_sr) {
        TL_ZONE_B(host, "dlss.create_sr", compile);
        bool create_ok = false;
        bool ran = false;
        std::string err_text;
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (had_sr)
                dlss_wait_idle();
            const uint64_t q0_idle = q_submitted_[0].load(std::memory_order_acquire);
            bool need_retry = false;
            create_ok = false;
            ran = dlss_run_now([&](VkCommandBuffer init_cmd) {
                {
                    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
                    if (dlss_ngx_sr_created()) {
                        if (q_submitted_[0].load(std::memory_order_acquire) != q0_idle) {
                            need_retry = true;
                            return;
                        }
                        dlss_ngx_destroy_sr();
                        dlss_->sr_ctx_id = 0;
                        dlss_->sr_create_params = {};
                        dlss_sr_render_w_.store(0, std::memory_order_release);
                        dlss_sr_render_h_.store(0, std::memory_order_release);
                        dlss_->sr_needs_first_eval_reset = false;
                    }
                }
                // Create without holding dlss_->eval_mutex (see RR path above).
                create_ok = dlss_ngx_create_sr(init_cmd, want);
                if (!create_ok)
                    err_text = dlss_ngx_last_error();
            });
            if (ran && need_retry) {
                had_sr = true;
                continue;
            }
            break;
        }
        if (!ran || !create_ok) {
            if (create_ok) {
                std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
                dlss_ngx_destroy_sr();
            }
            char quoted[768];
            DIAG(gpu_dlss_failed,
                 "type=create_sr context=%llu width=%u height=%u target_width=%u target_height=%u mode=%s flags=%#x "
                 "text=%s",
                 static_cast<unsigned long long>(desc.ctx_id), want.render_width, want.render_height, want.target_width,
                 want.target_height, dlss_quality_mode_name(want.quality), want.feature_flags,
                 diag::quote(quoted, sizeof quoted, !ran ? "submission failed" : err_text.c_str()));
            return false;
        }
        {
            std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
            dlss_->sr_ctx_id = desc.ctx_id;
            dlss_->sr_create_params = want;
            dlss_sr_render_w_.store(want.render_width, std::memory_order_release);
            dlss_sr_render_h_.store(want.render_height, std::memory_order_release);
            dlss_->sr_needs_first_eval_reset = true;
        }
        dlss_->sr_create_count.fetch_add(1, std::memory_order_relaxed);
    }

    if (out_max_rw)
        *out_max_rw = max_rw;
    if (out_max_rh)
        *out_max_rh = max_rh;
    return true;
}

bool VkDeviceContext::dlss_sr_create_context(const DlssContextCreateDesc& desc) {
    if (desc.max_render_width == 0 || desc.max_render_height == 0 || desc.output_width == 0 || desc.output_height == 0)
        return false;
    std::unique_lock<std::mutex> dl(dlss_->mutex);
    if (fsr_)
        return true; // wait for the real active render rectangle at Close
    // Pass 0x0 for the current frame's render size so caps and output_width/output_height clamps remain authoritative.
    return dlss_sr_ensure_features_locked(desc, 0, 0);
}

bool VkDeviceContext::dlss_sr_prepare_evaluate(const DlssEvaluateDesc& op, const DlssSrEvalParams& eval_params,
                                               Recording* rec, Recording::DlssEvalOp& out_op) {
    std::unique_lock<std::mutex> dl(dlss_->mutex);
    out_op = {}; // Clear before retaining the provider, not after.
    if (fsr_) {
        out_op.fsr = fsr_prepare(*fsr_, op);
        if (!out_op.fsr) return false;
    }
    if (!dlss_sr_active_ || (!fsr_ && !dlss_ngx_initialized()))
        return false;

    const uint32_t cur_rw = op.render_width ? op.render_width : eval_params.color.width;
    const uint32_t cur_rh = op.render_height ? op.render_height : eval_params.color.height;
    const uint32_t target_w = op.output_width ? op.output_width : eval_params.output.width;
    const uint32_t target_h = op.output_height ? op.output_height : eval_params.output.height;

    DlssContextCreateDesc ctx_desc{};
    ctx_desc.ctx_id = op.ctx_id;
    ctx_desc.max_render_width = (op.max_render_width >= cur_rw) ? op.max_render_width : cur_rw;
    ctx_desc.max_render_height = (op.max_render_height >= cur_rh) ? op.max_render_height : cur_rh;
    ctx_desc.output_width = target_w;
    ctx_desc.output_height = target_h;
    ctx_desc.hdr = op.hdr;
    ctx_desc.inverted_depth = op.inverted_depth;
    ctx_desc.low_res_mv = op.low_res_mv;
    ctx_desc.mv_jittered = op.mv_jittered;
    ctx_desc.auto_exposure = op.auto_exposure;
    uint32_t max_rw = ctx_desc.max_render_width;
    uint32_t max_rh = ctx_desc.max_render_height;
    if (!fsr_ && !dlss_sr_ensure_features_locked(ctx_desc, cur_rw, cur_rh, &max_rw, &max_rh))
        return false;

    const bool want_rr_feature = config_.dlss_rr && dlss_rr_available_;

    // Prepare the in-place RGBA16F HDR color sanitizer on the recording thread (zero overhead when DLSS is off, zero
    // Vulkan allocations on gfx_submit).
    if (!fsr_ && !dlss_->test_ops && device_ != VK_NULL_HANDLE && op.color &&
        op.color->format == VK_FORMAT_R16G16B16A16_SFLOAT && (op.color->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        (void)dlss_detail::ensure_color_sanitize_pipeline(this, device_, pipeline_cache_);
    }

    // Pre-create host RR G-buffer, pre-transparency, reactive mask, and FG depth/MV FgImages at Close() time so:
    // 1. Frame 0 out-of-order Close() (CL_PostFX closing before CL_Deferred/CL_Water) shares the exact same VkImage
    //    handles without reallocation.
    // 2. gfx_submit NEVER allocates images or calls run_now() / flush_gpu_memory().
    if (want_rr_feature) {
        if (op.depth && op.depth->width > 0 && op.depth->height > 0 &&
            (!dlss_->rr_diffuse_albedo || !dlss_->rr_specular_albedo || !dlss_->rr_normals_roughness ||
             !dlss_->rr_specular_hit_dist || dlss_->rr_diffuse_albedo->width < cur_rw ||
             dlss_->rr_diffuse_albedo->height < cur_rh)) {
            const uint32_t gw = op.depth->width;
            const uint32_t gh = op.depth->height;
            const VkImageUsageFlags rr_usage =
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            (void)ensure_rr_image_locked(dlss_->rr_diffuse_albedo, gw, gh, VK_FORMAT_R16G16B16A16_SFLOAT, rr_usage);
            (void)ensure_rr_image_locked(dlss_->rr_specular_albedo, gw, gh, VK_FORMAT_R16G16B16A16_SFLOAT, rr_usage);
            (void)ensure_rr_image_locked(dlss_->rr_normals_roughness, gw, gh, VK_FORMAT_R16G16B16A16_SFLOAT, rr_usage);
            (void)ensure_rr_image_locked(dlss_->rr_specular_hit_dist, gw, gh, VK_FORMAT_R16_SFLOAT, rr_usage);
        }
    }
    // Pre-transparency capture and synthesized reactive mask (BiasCurrentColorMask) are shared by both DLSS-RR and
    // DLSS-SR (when RR is off) whenever pre-transparency color capture is enabled.
    if (config_.display.dlss_rr_pretransp && device_ != VK_NULL_HANDLE) {
        if (op.color && op.color->width > 0 && op.color->height > 0 &&
            (!dlss_->rr_color_before_transp || dlss_->rr_color_before_transp->width < cur_rw ||
             dlss_->rr_color_before_transp->height < cur_rh)) {
            const VkImageUsageFlags pt_usage =
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                (op.color->format == VK_FORMAT_R16G16B16A16_SFLOAT ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
            (void)ensure_rr_image_locked(dlss_->rr_color_before_transp, op.color->width, op.color->height,
                                         op.color->format, pt_usage);
        }
        if (!eval_params.bias_current_color_mask.valid() && eval_params.color.view != VK_NULL_HANDLE &&
            eval_params.color.width >= cur_rw && eval_params.color.height >= cur_rh &&
            ensure_rr_reactive_pipeline_locked()) {
            (void)ensure_rr_image_locked(dlss_->rr_reactive_mask, eval_params.color.width, eval_params.color.height,
                                         VK_FORMAT_R8_UNORM,
                                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        }
    }
    if (dlss_fg_active_ && op.depth && op.motion_vectors && (op.depth->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
        (op.motion_vectors->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        const uint32_t fg_tw = display_target_w_.load(std::memory_order_acquire);
        const uint32_t fg_th = display_target_h_.load(std::memory_order_acquire);
        if (surface_ && fg_tw > 0 && fg_th > 0 && target_w > 0 && target_h > 0) {
            std::lock_guard<std::mutex> lk(dlss_detail::g_dlss_aux_mutex);
            if (dlss_detail::g_fg_present_subrects.find(this) == dlss_detail::g_fg_present_subrects.end()) {
                const PresentRect fit =
                    fit_aspect_rect(int32_t(target_w), int32_t(target_h), 0, 0, int32_t(fg_tw), int32_t(fg_th));
                if (fit.x1 > fit.x0 && fit.y1 > fit.y0) {
                    dlss_detail::g_fg_present_subrects[this] = {uint32_t(fit.x1 - fit.x0), uint32_t(fit.y1 - fit.y0)};
                }
            }
        }
        const VkColorSpaceKHR fg_cs = VkColorSpaceKHR(display_target_color_space_.load(std::memory_order_acquire));
        (void)ensure_fg_bundle_locked(fg_tw, fg_th, fg_cs, config_.intel_fg ? cur_rw : max_rw,
                                      config_.intel_fg ? cur_rh : max_rh, op.depth, op.motion_vectors);
    } else if (dlss_nr_active_ && op.depth && op.motion_vectors &&
               (op.depth->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
               (op.motion_vectors->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        // When DLSS-NR is active without DLSS-FG, allocate dedicated depth + MV snapshots at Close() time so
        // gfx_submit captures current-frame 3D guidance without blocking or allocating.
        const VkImageAspectFlags depth_view_aspect =
            (op.depth->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : op.depth->aspects;
        const bool d_ok = ensure_fg_image_ref(
            dlss_->nr_depth_copy_close, op.depth->width, op.depth->height, op.depth->format,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, depth_view_aspect, op.depth->aspects, false);
        const bool m_ok =
            ensure_fg_image_ref(dlss_->nr_mv_copy_close, op.motion_vectors->width, op.motion_vectors->height,
                                op.motion_vectors->format, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, op.motion_vectors->aspects, false);
        if (d_ok && m_ok) {
            std::lock_guard<std::mutex> gl(dlss_->nr_guidance_imgs_mutex);
            dlss_->nr_depth_copy_pub = dlss_->nr_depth_copy_close;
            dlss_->nr_mv_copy_pub = dlss_->nr_mv_copy_close;
        }
    }

    out_op.op = op;
    out_op.eval_params = eval_params;
    out_op.rec = rec;
    out_op.cur_rw = cur_rw;
    out_op.cur_rh = cur_rh;
    out_op.max_rw = max_rw;
    out_op.max_rh = max_rh;
    out_op.target_w = target_w;
    out_op.target_h = target_h;
    if (want_rr_feature || config_.display.dlss_rr_pretransp)
        out_op.rr_reactive_mask = dlss_->rr_reactive_mask;
    // Prefer frame-paired render-thread viewport matrices (TLS->current_viewport at CRenderPhasePostFX_Draw) over the
    // update-thread fallback snapshot.
    const CameraMatricesSnapshot cam = op.camera.valid ? op.camera : camera_matrices();
    if (cam.valid) {
        out_op.has_camera_matrices = true;
        std::memcpy(out_op.world_to_view, cam.world_to_view, sizeof(out_op.world_to_view));
        std::memcpy(out_op.view_to_clip, cam.view_to_clip, sizeof(out_op.view_to_clip));
        // NGX DLSS-RR receives sub-pixel jitter separately via InJitterOffsetX/Y and expects unjittered
        // pInViewToClipMatrix (`grcViewport_RebuildPerspective` 0x144fa23cc adds normalized_jitter into [8..9]).
        if (cam.has_normalized_jitter) {
            out_op.view_to_clip[8] -= cam.normalized_jitter[0];
            out_op.view_to_clip[9] -= cam.normalized_jitter[1];
        }
    }
    return true;
}

bool VkDeviceContext::dlss_sr_submit_record_evaluate(VkCommandBuffer cmd, const Recording::DlssEvalOp& eval_op,
                                                     uint64_t enqueue_frame, Retire& entry) {
    // Runs strictly on gfx_submit in GPU drawlist order. Acquires ONLY `dlss_->eval_mutex` (never `dlss_->mutex`) and
    // NEVER calls `run_now()`, `flush_gpu_memory()`, or `wait_idle()`.
    // Every op here is one game upscaler dispatch: the chance SR (and RR) had this frame (feature_check.h).
    feature_use_.upscaler_dispatches.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    if (eval_op.fsr) {
        bool four = false, external = false;
        auto slot = fsr_record(eval_op.fsr, cmd, eval_op.op, eval_op.eval_params, four, &external);
        if (!slot) return false;
        entry.callbacks.emplace_back([slot = std::move(slot)]() mutable { slot.reset(); });
        if (config_.motion_fg) capture_fg_inputs_submit_locked(cmd, eval_op.op, enqueue_frame, entry);
        recorded_sr_.store(external ? config_.fsr : four ? 4u : 3u, std::memory_order_relaxed);
        dlss_sr_render_w_.store(eval_op.op.render_width, std::memory_order_relaxed);
        dlss_sr_render_h_.store(eval_op.op.render_height, std::memory_order_relaxed);
        return true;
    }
    if (!dlss_sr_active_ || !dlss_ngx_initialized())
        return false;

    const DlssEvaluateDesc& op = eval_op.op;
    const DlssSrEvalParams& eval_params = eval_op.eval_params;
    const uint32_t cur_rw = eval_op.cur_rw;
    const uint32_t cur_rh = eval_op.cur_rh;
    const uint32_t target_w = eval_op.target_w;
    const uint32_t target_h = eval_op.target_h;

    auto rr_diff = dlss_->rr_captured_images[0];
    auto rr_spec = dlss_->rr_captured_images[1];
    auto rr_norm = dlss_->rr_captured_images[2];
    auto rr_hit = dlss_->rr_captured_images[3];
    auto rr_pt = dlss_->rr_captured_pre_transp;
    auto rr_react = eval_op.rr_reactive_mask;
    const bool use_rr = config_.dlss_rr && dlss_rr_available_ && dlss_ngx_rr_created() && dlss_->rr_capture_valid &&
                        dlss_->rr_capture_w >= cur_rw && dlss_->rr_capture_h >= cur_rh && rr_diff &&
                        rr_diff->image != VK_NULL_HANDLE && rr_spec && rr_spec->image != VK_NULL_HANDLE && rr_norm &&
                        rr_norm->image != VK_NULL_HANDLE;
    if (__builtin_expect(dlss_hook_checker_.enabled(), 0)) {
        const uint64_t cur_frame = enqueue_frame;
        if (config_.dlss_rr && dlss_rr_available_) {
            dlss_hook_checker_.check_freshness(DlssHookKind::RrGbuffer, dlss_->rr_capture_valid,
                                               dlss_->rr_capture_seen_any, dlss_->rr_capture_frame, cur_frame);
        }
        if (config_.display.dlss_rr_pretransp) {
            dlss_hook_checker_.check_freshness(DlssHookKind::RrPreTransp, dlss_->rr_pre_transp_valid,
                                               dlss_->rr_pre_transp_seen_any, dlss_->rr_pre_transp_frame, cur_frame);
        }
        DlssEvalCheckInput ein{};
        ein.render_w = cur_rw;
        ein.render_h = cur_rh;
        ein.output_w = target_w;
        ein.output_h = target_h;
        ein.color_w = eval_params.color.width;
        ein.color_h = eval_params.color.height;
        ein.depth_w = eval_params.depth.width;
        ein.depth_h = eval_params.depth.height;
        ein.mv_w = eval_params.motion_vectors.width;
        ein.mv_h = eval_params.motion_vectors.height;
        ein.output_res_w = eval_params.output.width;
        ein.output_res_h = eval_params.output.height;
        if (config_.dlss_rr && dlss_rr_available_ && dlss_->rr_capture_valid) {
            ein.rr_gbuf_w = dlss_->rr_capture_w;
            ein.rr_gbuf_h = dlss_->rr_capture_h;
        }
        if (config_.display.dlss_rr_pretransp && dlss_->rr_pre_transp_valid) {
            ein.rr_pre_transp_w = dlss_->rr_pre_transp_w;
            ein.rr_pre_transp_h = dlss_->rr_pre_transp_h;
        }
        ein.jitter_x = eval_params.jitter_offset_x;
        ein.jitter_y = eval_params.jitter_offset_y;
        ein.mv_scale_x = eval_params.mv_scale_x;
        ein.mv_scale_y = eval_params.mv_scale_y;
        ein.check_exposure = true;
        ein.pre_exposure = eval_params.pre_exposure;
        ein.exposure_scale = eval_params.exposure_scale;
        ein.frame_time_delta_ms = eval_params.frame_time_delta_ms;
        ein.check_camera_planes = true;
        ein.camera_near = op.camera_near;
        ein.camera_far = op.camera_far;
        ein.inverted_depth = op.inverted_depth;
        ein.check_camera_fov = true;
        ein.camera_fov = op.camera_fov_y;
        ein.allow_zero_fov = true;
        dlss_hook_checker_.check_eval(use_rr ? "rr_eval" : "sr_eval", cur_frame, ein);
    }

    // F7 developer capture (NATIV64_VKX_CAPTURE): this evaluation's inputs, as DLSS SR or RR is given them.
    if (__builtin_expect(eval_op.rec != nullptr && eval_op.rec->sanity_dlss_slot == UINT32_MAX &&
                             render_sanity_sentinel_.dlss_input_dump_armed(),
                         0)) {
        eval_op.rec->sanity_dlss_slot =
            render_sanity_sentinel_.try_record_dlss_input_dump(cmd, enqueue_frame + 1, op, use_rr);
    }

    if (use_rr) {
        return DlssState::submit_record_evaluate_rr_locked(*this, cmd, eval_op, enqueue_frame, entry, rr_diff, rr_spec,
                                                           rr_norm, rr_hit, rr_pt, rr_react);
    }

    const bool pre_transp_was_valid = dlss_->rr_pre_transp_valid;
    const uint32_t pre_transp_w = dlss_->rr_pre_transp_w;
    const uint32_t pre_transp_h = dlss_->rr_pre_transp_h;
    const VkImage captured_pre_transp_src = dlss_->rr_pre_transp_src_image;
    dlss_->rr_pre_transp_valid = false;
    dlss_->rr_pre_transp_src_image = VK_NULL_HANDLE;
    dlss_->rr_captured_pre_transp.reset();
    // RR skipped this frame (falling back to SR or blit); invalidate RR temporal history so the next RR evaluation
    // passes InReset = 1 instead of blending against stale pre-fallback history.
    const bool rr_was_expected = config_.dlss_rr && dlss_rr_available_;
    const char* rr_miss_reason = "capture_missing";
    if (rr_was_expected) {
        dlss_->rr_needs_first_eval_reset = true;
        if (!dlss_ngx_rr_created())
            rr_miss_reason = "rr_not_created";
        else if (!dlss_->rr_capture_valid)
            rr_miss_reason = "capture_missing";
        else if (dlss_->rr_capture_w < cur_rw || dlss_->rr_capture_h < cur_rh)
            rr_miss_reason = "capture_undersized";
        else
            rr_miss_reason = "capture_image_null";
    }
    if (!dlss_ngx_sr_created()) {
        if (rr_was_expected) {
            // Lazy SR fallback: arm creation on the recording thread for the next frame and linear-blit this single
            // transition frame so gfx_submit never blocks on NGX creation.
            dlss_->sr_fallback_needed.store(true, std::memory_order_release);
            bool blitted = false;
            if (!dlss_->test_ops && op.color && op.output && eval_params.color.image != VK_NULL_HANDLE &&
                eval_params.output.image != VK_NULL_HANDLE && (op.color->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                (op.output->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) && cur_rw > 0 && cur_rh > 0 && target_w > 0 &&
                target_h > 0) {
                using dlss_detail::fill_dlss_image_barrier;
                VkImageMemoryBarrier2 pre[2]{};
                fill_dlss_image_barrier(pre[0], eval_params.color.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                fill_dlss_image_barrier(pre[1], eval_params.output.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkDependencyInfo dep_pre{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep_pre.imageMemoryBarrierCount = 2;
                dep_pre.pImageMemoryBarriers = pre;
                vkCmdPipelineBarrier2(cmd, &dep_pre);

                VkImageBlit region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.srcOffsets[1] = {int32_t(cur_rw), int32_t(cur_rh), 1};
                region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.dstOffsets[1] = {int32_t(target_w), int32_t(target_h), 1};
                vkCmdBlitImage(cmd, eval_params.color.image, VK_IMAGE_LAYOUT_GENERAL, eval_params.output.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &region, VK_FILTER_LINEAR);

                VkImageMemoryBarrier2 post{};
                fill_dlss_image_barrier(post, eval_params.output.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                        VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                VkDependencyInfo dep_post{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep_post.imageMemoryBarrierCount = 1;
                dep_post.pImageMemoryBarriers = &post;
                vkCmdPipelineBarrier2(cmd, &dep_post);
                blitted = true;
            }
            DIAG(gpu_dlss_rr_fallback, "fallback=%s reason=%s frame=%llu render=%ux%u target=%ux%u capture=%ux%u",
                 blitted ? "blit" : "blit_skipped", rr_miss_reason, static_cast<unsigned long long>(enqueue_frame),
                 cur_rw, cur_rh, target_w, target_h, dlss_->rr_capture_w, dlss_->rr_capture_h);
            if (dlss_fg_active_ || dlss_nr_active_)
                capture_fg_inputs_submit_locked(cmd, op, enqueue_frame, entry);
            return true;
        }
        DIAG(gpu_dlss_failed,
             "type=evaluate_sr context=%llu width=%u height=%u target_width=%u target_height=%u "
             "text=\"SR feature missing on submit\"",
             static_cast<unsigned long long>(op.ctx_id), cur_rw, cur_rh, target_w, target_h);
        return false;
    }
    if (rr_was_expected) {
        DIAG(gpu_dlss_rr_fallback, "fallback=sr reason=%s frame=%llu render=%ux%u target=%ux%u capture=%ux%u",
             rr_miss_reason, static_cast<unsigned long long>(enqueue_frame), cur_rw, cur_rh, target_w, target_h,
             dlss_->rr_capture_w, dlss_->rr_capture_h);
    }
    DlssSrEvalParams eval = eval_params;
    eval.render_subrect_width = cur_rw;
    eval.render_subrect_height = cur_rh;
    if (dlss_->sr_needs_first_eval_reset)
        eval.reset = true;
    if (__builtin_expect(eval_op.rec != nullptr && eval_op.rec->sanity_dlss_slot == UINT32_MAX &&
                             render_sanity_sentinel_.enabled(),
                         0)) {
        eval_op.rec->sanity_dlss_slot = render_sanity_sentinel_.try_record_dlss_inputs(cmd, enqueue_frame + 1, op);
    }
    // Share the synthesized pre/post-transparency reactive mask (BiasCurrentColorMask) with DLSS-SR when RR is off
    // (or fell back to SR) and pre-transparency color was captured. Run BEFORE in-place HDR color sanitization so
    // dlss_rr_reactive_comp sees raw pre/post values with its own NaN/Inf guard.
    bool sr_has_pre_transp = config_.display.dlss_rr_pretransp && pre_transp_was_valid && rr_pt &&
                             rr_pt->image != VK_NULL_HANDLE && pre_transp_w >= cur_rw && pre_transp_h >= cur_rh;
    if (sr_has_pre_transp && captured_pre_transp_src != eval.color.image) {
        sr_has_pre_transp = false;
        dlss_->rr_pre_transp_mismatch_count.fetch_add(1, std::memory_order_relaxed);
        if (!dlss_->rr_pre_transp_mismatch_logged) {
            dlss_->rr_pre_transp_mismatch_logged = true;
            DIAG(gpu_dlss_failed, "type=rr_pretransp_mismatch captured=%#llx eval_color=%#llx",
                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(captured_pre_transp_src)),
                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(eval.color.image)));
        }
    }
    bool sr_synth_reactive = false;
    if (sr_has_pre_transp && !eval.bias_current_color_mask.valid()) {
        sr_synth_reactive = DlssState::synthesize_reactive_mask_locked(*this, cmd, entry, eval.color, cur_rw, cur_rh,
                                                                       rr_pt, rr_react, eval.bias_current_color_mask);
        if (sr_synth_reactive && !dlss_->rr_pre_transp_logged_live) {
            dlss_->rr_pre_transp_logged_live = true;
            DIAG(gpu_dlss_status, "what=sr_pretransp_reactive_live w=%u h=%u", pre_transp_w, pre_transp_h);
        }
    }
    // Sanitize RGBA16F HDR color in-place (NaN / Inf / negative -> 0.0) before DLSS-SR evaluation.
    if (!dlss_->test_ops && device_ != VK_NULL_HANDLE && eval.color.format == VK_FORMAT_R16G16B16A16_SFLOAT &&
        op.color && (op.color->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        const VkImageAspectFlags color_aspect =
            eval.color.barrier_aspect_mask ? eval.color.barrier_aspect_mask : eval.color.subresource_range.aspectMask;
        dlss_detail::dispatch_color_sanitize_in_place(
            this, device_, cmd, eval.color.image, eval.color.view, color_aspect, eval.color.current_layout,
            std::min(cur_rw, eval.color.width), std::min(cur_rh, eval.color.height));
    }
    std::string eval_err;
    if (!dlss_ngx_evaluate_sr(cmd, eval, &eval_err)) {
        char quoted[768];
        DIAG(gpu_dlss_failed,
             "type=evaluate_sr context=%llu width=%u height=%u target_width=%u target_height=%u text=%s",
             static_cast<unsigned long long>(op.ctx_id), eval_op.max_rw, eval_op.max_rh, target_w, target_h,
             diag::quote(quoted, sizeof quoted, eval_err.c_str()));
        return false;
    }
    dlss_->sr_needs_first_eval_reset = false;
    dlss_->sr_eval_count.fetch_add(1, std::memory_order_relaxed);
    if (dlss_fg_active_ || dlss_nr_active_) {
        capture_fg_inputs_submit_locked(cmd, op, enqueue_frame, entry);
    }
    return true;
}

template <> void VkDeviceContext::PimplDeleter<VkDeviceContext::DlssState>::operator()(DlssState* p) const noexcept {
    delete p;
}

VkDeviceContext::PimplPtr<VkDeviceContext::DlssState> VkDeviceContext::make_dlss_state() {
    return PimplPtr<DlssState>(new DlssState{});
}

void VkDeviceContext::shutdown_dlss() {
    fsr_.reset();
    if (!dlss_)
        return;
    std::lock_guard<std::mutex> dl(dlss_->mutex);
    if (dlss_sr_active_ || dlss_fg_active_ || dlss_nr_active_ || dlss_->ngx_dlss.initialized() ||
        dlss_->ngx_dlss.nr_initialized()) {
        dlss_->ngx_dlss.shutdown();
        dlss_sr_active_ = false;
        dlss_rr_available_ = false;
        dlss_nr_active_ = false;
        dlss_fg_active_ = false;
        dlss_fg_multi_frame_count_ = 0;
        dlss_fg_multi_frame_count_max_ = 0;
        dlss_->sr_ctx_id = 0;
        dlss_->rr_ctx_id = 0;
        dlss_->sr_create_params = {};
        dlss_sr_render_w_.store(0, std::memory_order_release);
        dlss_sr_render_h_.store(0, std::memory_order_release);
        dlss_->rr_create_params = {};
        dlss_->sr_pending_destroy.store(false, std::memory_order_release);
        dlss_->sr_fallback_needed.store(false, std::memory_order_release);
        dlss_->sr_destroy_serial = 0;
        dlss_->sr_needs_first_eval_reset = false;
        dlss_->rr_needs_first_eval_reset = false;
        dlss_->fg_create_params = {};
        dlss_->rr_capture_valid = false;
        dlss_->rr_capture_has_hit_dist = false;
        dlss_->rr_capture_w = 0;
        dlss_->rr_capture_h = 0;
        dlss_->fg_captured_queue.clear();
        dlss_->fg_camera_queue.clear();
        dlss_->fg_prev_camera = {};
    }
}

void VkDeviceContext::update_camera_matrices(const float world_to_view[16], const float view_to_clip[16],
                                             float fov_y_deg, float aspect, float near_clip, float far_clip) noexcept {
    std::lock_guard<std::mutex> lk(dlss_->camera_mu);
    std::memcpy(dlss_->camera_matrices.world_to_view, world_to_view, sizeof(dlss_->camera_matrices.world_to_view));
    std::memcpy(dlss_->camera_matrices.view_to_clip, view_to_clip, sizeof(dlss_->camera_matrices.view_to_clip));
    dlss_->camera_matrices.fov_y_deg = fov_y_deg;
    dlss_->camera_matrices.aspect = aspect;
    dlss_->camera_matrices.near_clip = near_clip;
    dlss_->camera_matrices.far_clip = far_clip;
    dlss_->camera_matrices.valid = true;
}

VkDeviceContext::CameraMatricesSnapshot VkDeviceContext::camera_matrices() const noexcept {
    std::lock_guard<std::mutex> lk(dlss_->camera_mu);
    return dlss_->camera_matrices;
}

uint64_t VkDeviceContext::dlss_sr_eval_count() const noexcept {
    return dlss_->sr_eval_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_rr_capture_count() const noexcept {
    return dlss_->rr_capture_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_rr_eval_count() const noexcept {
    return dlss_->rr_eval_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_nr_create_count() const noexcept {
    return dlss_->nr_create_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_nr_eval_count() const noexcept {
    return dlss_->nr_eval_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_fg_hudless_capture_count() const noexcept {
    return dlss_->fg_hudless_capture_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_fg_hdr_hudless_capture_count() const noexcept {
    return dlss_->fg_hdr_hudless_capture_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_fg_hudless_unwritten_count() const noexcept {
    return dlss_->fg_hudless_unwritten_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_rr_pre_transp_capture_count() const noexcept {
    return dlss_->rr_pre_transp_capture_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_rr_pre_transp_bound_count() const noexcept {
    return dlss_->rr_pre_transp_bound_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_rr_pre_transp_mismatch_count() const noexcept {
    return dlss_->rr_pre_transp_mismatch_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_rr_synth_reactive_count() const noexcept {
    return dlss_->rr_synth_reactive_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_sr_create_count() const noexcept {
    return dlss_->sr_create_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_rr_create_count() const noexcept {
    return dlss_->rr_create_count.load(std::memory_order_relaxed);
}
uint64_t VkDeviceContext::dlss_fg_create_count() const noexcept {
    return dlss_->fg_create_count.load(std::memory_order_relaxed);
}

std::unique_lock<std::mutex> VkDeviceContext::lock_dlss_mutex_for_test() {
    return std::unique_lock<std::mutex>(dlss_->mutex);
}

} // namespace host::gfx
