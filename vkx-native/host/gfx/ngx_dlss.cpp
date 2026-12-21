#include "gfx/ngx_dlss.h"
#include "gfx/ngx_dlss_nr.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

#if defined(HOST_GFX_HAVE_NGX_DLSS) && HOST_GFX_HAVE_NGX_DLSS
// clang-format off
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_defs_dlssd.h>
#include <nvsdk_ngx_defs_dlssg.h>
#include <nvsdk_ngx_defs_vk.h>
#include <nvsdk_ngx_params.h>
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssg_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
// clang-format on
#endif

namespace host::gfx {

const char* dlss_quality_mode_name(DlssQualityMode mode) {
    switch (mode) {
    case DlssQualityMode::MaxPerformance:
        return "Performance";
    case DlssQualityMode::Balanced:
        return "Balanced";
    case DlssQualityMode::MaxQuality:
        return "Quality";
    case DlssQualityMode::UltraPerformance:
        return "UltraPerformance";
    case DlssQualityMode::UltraQuality:
        return "UltraQuality";
    case DlssQualityMode::Dlaa:
        return "DLAA";
    }
    return "Unknown";
}

const char* dlss_sr_mode_name(DlssSrMode mode) noexcept {
    switch (mode) {
    case DlssSrMode::Off:
        return "off";
    case DlssSrMode::Dlaa:
        return "dlaa";
    case DlssSrMode::Quality:
        return "quality";
    case DlssSrMode::Balanced:
        return "balanced";
    case DlssSrMode::Performance:
        return "performance";
    case DlssSrMode::UltraPerformance:
        return "ultra_performance";
    }
    return "unknown";
}

bool parse_dlss_sr_mode(std::string_view text, DlssSrMode& out) noexcept {
    std::string lower;
    lower.reserve(text.size());
    for (char c : text)
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (lower.empty() || lower == "off" || lower == "0" || lower == "none" || lower == "false") {
        out = DlssSrMode::Off;
        return true;
    }
    if (lower == "dlaa") {
        out = DlssSrMode::Dlaa;
        return true;
    }
    if (lower == "quality") {
        out = DlssSrMode::Quality;
        return true;
    }
    if (lower == "balanced") {
        out = DlssSrMode::Balanced;
        return true;
    }
    if (lower == "performance" || lower == "perf") {
        out = DlssSrMode::Performance;
        return true;
    }
    if (lower == "ultra_performance" || lower == "ultra-performance" || lower == "ultraperformance") {
        out = DlssSrMode::UltraPerformance;
        return true;
    }
    return false;
}

DlssQualityMode to_dlss_quality_mode(DlssSrMode mode) noexcept {
    switch (mode) {
    case DlssSrMode::Dlaa:
        return DlssQualityMode::Dlaa;
    case DlssSrMode::Quality:
        return DlssQualityMode::MaxQuality;
    case DlssSrMode::Balanced:
        return DlssQualityMode::Balanced;
    case DlssSrMode::Performance:
        return DlssQualityMode::MaxPerformance;
    case DlssSrMode::UltraPerformance:
        return DlssQualityMode::UltraPerformance;
    case DlssSrMode::Off:
        break;
    }
    return DlssQualityMode::MaxQuality;
}

const char* dlss_fg_mode_name(DlssFgMode mode) noexcept {
    switch (mode) {
    case DlssFgMode::Off:
        return "off";
    case DlssFgMode::X2:
        return "2x";
    case DlssFgMode::X3:
        return "3x";
    case DlssFgMode::X4:
        return "4x";
    case DlssFgMode::X5:
        return "5x";
    case DlssFgMode::X6:
        return "6x";
    }
    return "unknown";
}

bool parse_dlss_fg_mode(std::string_view text, DlssFgMode& out) noexcept {
    std::string lower;
    lower.reserve(text.size());
    for (char c : text)
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (lower.empty() || lower == "off" || lower == "0" || lower == "none" || lower == "false" || lower == "1x") {
        out = DlssFgMode::Off;
        return true;
    }
    if (lower == "2x" || lower == "2" || lower == "on" || lower == "fg") {
        out = DlssFgMode::X2;
        return true;
    }
    if (lower == "3x" || lower == "3") {
        out = DlssFgMode::X3;
        return true;
    }
    if (lower == "4x" || lower == "4") {
        out = DlssFgMode::X4;
        return true;
    }
    if (lower == "5x" || lower == "5") {
        out = DlssFgMode::X5;
        return true;
    }
    if (lower == "6x" || lower == "6") {
        out = DlssFgMode::X6;
        return true;
    }
    return false;
}

namespace {

struct DlssPresetEntry {
    std::string_view letter;
    std::string_view number;
    uint32_t value;
};

bool parse_dlss_preset_table(std::string_view text, const DlssPresetEntry* entries, size_t count,
                             uint32_t& out) noexcept {
    std::string lower;
    lower.reserve(text.size());
    for (char c : text)
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (lower.empty() || lower == "default" || lower == "0" || lower == "auto") {
        out = 0u;
        return true;
    }
    for (size_t i = 0; i < count; ++i) {
        if (lower == entries[i].letter || lower == entries[i].number) {
            out = entries[i].value;
            return true;
        }
    }
    return false;
}

} // namespace

bool parse_dlss_sr_preset(std::string_view text, uint32_t& out) noexcept {
    static constexpr DlssPresetEntry kSrPresets[] = {
        {"j", "10", 10u},
        {"k", "11", 11u},
        {"l", "12", 12u},
        {"m", "13", 13u},
    };
    return parse_dlss_preset_table(text, kSrPresets, std::size(kSrPresets), out);
}

bool parse_dlss_rr_preset(std::string_view text, uint32_t& out) noexcept {
    static constexpr DlssPresetEntry kRrPresets[] = {
        {"d", "4", 4u},
        {"e", "5", 5u},
        {"f", "6", 6u},
    };
    return parse_dlss_preset_table(text, kRrPresets, std::size(kRrPresets), out);
}

bool parse_dlss_nr_preset(std::string_view text, uint32_t& out) noexcept {
    static constexpr DlssPresetEntry kNrPresets[] = {
        {"a", "1", 1u},
        {"b", "2", 2u},
        {"c", "3", 3u},
        {"d", "4", 4u},
    };
    return parse_dlss_preset_table(text, kNrPresets, std::size(kNrPresets), out);
}

uint32_t dlss_fg_multi_frame_count(DlssFgMode mode) noexcept {
    switch (mode) {
    case DlssFgMode::Off:
        return 0;
    case DlssFgMode::X2:
        return 1;
    case DlssFgMode::X3:
        return 2;
    case DlssFgMode::X4:
        return 3;
    case DlssFgMode::X5:
        return 4;
    case DlssFgMode::X6:
        return 5;
    }
    return 0;
}

NgxDlss::NgxDlss() = default;

void NgxDlss::ensure_classic_descriptor_pool_restore_locked(VkDevice device) {
    if (classic_restore_pipeline_ != VK_NULL_HANDLE || device == VK_NULL_HANDLE)
        return;

    // Minimal valid SPIR-V 1.0 compute shader referencing a combined image sampler descriptor so the driver
    // binds classic descriptor-set pools (TIC + TSC) when dispatching it:
    //   layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
    //   layout(set=0, binding=0) uniform sampler2D u_tex;
    //   void main() {}
    static constexpr uint32_t kNoopCompSpv[] = {
        0x07230203u, 0x00010000u, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
        0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u,
        0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u, 0x0000000au, 0x00000022u,
        0x00000000u, 0x00040047u, 0x0000000au, 0x00000021u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u,
        0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00090019u, 0x00000007u, 0x00000006u,
        0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x00000008u,
        0x00000007u, 0x00040020u, 0x00000009u, 0x00000000u, 0x00000008u, 0x0004003bu, 0x00000009u, 0x0000000au,
        0x00000000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
        0x000100fdu, 0x00010038u,
    };

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    VkDescriptorSetLayoutBinding dslb{};
    dslb.binding = 0;
    dslb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    dslb.descriptorCount = 1;
    dslb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1;
    dslci.pBindings = &dslb;

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kNoopCompSpv);
    smci.pCode = kNoopCompSpv;

    classic_restore_device_ = device;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateSampler(device, &sci, nullptr, &classic_restore_sampler_) == VK_SUCCESS &&
        vkCreateDescriptorSetLayout(device, &dslci, nullptr, &classic_restore_dsl_) == VK_SUCCESS &&
        vkCreateDescriptorPool(device, &dpci, nullptr, &classic_restore_pool_) == VK_SUCCESS) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = classic_restore_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &classic_restore_dsl_;
        if (vkAllocateDescriptorSets(device, &dsai, &classic_restore_set_) == VK_SUCCESS &&
            vkCreateShaderModule(device, &smci, nullptr, &sm) == VK_SUCCESS) {
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &classic_restore_dsl_;
            if (vkCreatePipelineLayout(device, &plci, nullptr, &classic_restore_layout_) == VK_SUCCESS) {
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                cpci.stage.module = sm;
                cpci.stage.pName = "main";
                cpci.layout = classic_restore_layout_;
                vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &classic_restore_pipeline_);
            }
            vkDestroyShaderModule(device, sm, nullptr);
        }
    }
}

void NgxDlss::destroy_classic_descriptor_pool_restore_locked() {
    VkDevice dev = classic_restore_device_ != VK_NULL_HANDLE ? classic_restore_device_ : device_;
    if (classic_restore_pipeline_ != VK_NULL_HANDLE && dev != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, classic_restore_pipeline_, nullptr);
        classic_restore_pipeline_ = VK_NULL_HANDLE;
    }
    if (classic_restore_layout_ != VK_NULL_HANDLE && dev != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(dev, classic_restore_layout_, nullptr);
        classic_restore_layout_ = VK_NULL_HANDLE;
    }
    if (classic_restore_pool_ != VK_NULL_HANDLE && dev != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(dev, classic_restore_pool_, nullptr);
        classic_restore_pool_ = VK_NULL_HANDLE;
        classic_restore_set_ = VK_NULL_HANDLE;
    }
    if (classic_restore_dsl_ != VK_NULL_HANDLE && dev != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(dev, classic_restore_dsl_, nullptr);
        classic_restore_dsl_ = VK_NULL_HANDLE;
    }
    if (classic_restore_sampler_ != VK_NULL_HANDLE && dev != VK_NULL_HANDLE) {
        vkDestroySampler(dev, classic_restore_sampler_, nullptr);
        classic_restore_sampler_ = VK_NULL_HANDLE;
    }
    classic_restore_device_ = VK_NULL_HANDLE;
}

void NgxDlss::emit_classic_descriptor_pool_restore(VkCommandBuffer cmd) const {
    if (classic_restore_pipeline_ == VK_NULL_HANDLE || classic_restore_set_ == VK_NULL_HANDLE)
        return;
    // After any VK_EXT_descriptor_heap command (vkCmdBindResourceHeapEXT / vkCmdBindSamplerHeapEXT) runs on the
    // queue, NVIDIA's hardware texture/sampler pool base (TIC/TSC) points at the application's descriptor heap
    // until a classic descriptor-set dispatch restores the driver's internal pool. NGX DLSS and DLSS-NR run
    // Blackwell CUBIN kernels via VK_NVX_binary_import (vkCmdCuLaunchKernelNVX) referencing driver-internal
    // VK_NVX_image_view_handle entries without binding a classic VkDescriptorSet, so without this 1x1x1 restore
    // dispatch NGX reads/writes the wrong hardware descriptor table and leaves the output image untouched.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, classic_restore_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, classic_restore_layout_, 0, 1, &classic_restore_set_,
                            0, nullptr);
    vkCmdDispatch(cmd, 1, 1, 1);
}

bool NgxDlss::initialize_nr(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                            const std::string& feature_search_path, const std::string& data_path,
                            std::string* out_error, const std::string& explicit_dll_path) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;

    if (!nr_)
        nr_ = std::make_unique<NgxDlssNr>();
    if (!nr_->initialize(instance, physical_device, device, feature_search_path, data_path, out_error,
                         explicit_dll_path)) {
        last_ngx_result_ = nr_->last_ngx_result();
        last_error_ = nr_->last_error();
        if (out_error && out_error->empty())
            *out_error = last_error_;
        return false;
    }
    ensure_classic_descriptor_pool_restore_locked(device);
    last_ngx_result_ = nr_->last_ngx_result();
    return true;
}

bool NgxDlss::nr_initialized() const noexcept {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    return nr_ && nr_->initialized();
}

bool NgxDlss::nr_feature_created() const noexcept {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    return nr_ && nr_->feature_created();
}

DlssNrCapabilities NgxDlss::query_nr_capabilities() const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    if (!nr_) {
        DlssNrCapabilities caps{};
        caps.diagnostic = "NgxDlss NR bridge not initialized";
        return caps;
    }
    return nr_->query_capabilities();
}

bool NgxDlss::create_nr_feature(VkCommandBuffer cmd, const DlssNrCreateParams& params, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;
    if (!nr_ || !nr_->initialized())
        return set_error_locked("NgxDlss::create_nr_feature called before initialize_nr()", out_error);
    emit_classic_descriptor_pool_restore(cmd);
    if (!nr_->create_feature(cmd, params, out_error)) {
        last_ngx_result_ = nr_->last_ngx_result();
        last_error_ = nr_->last_error();
        if (out_error && out_error->empty())
            *out_error = last_error_;
        return false;
    }
    last_ngx_result_ = nr_->last_ngx_result();
    return true;
}

bool NgxDlss::evaluate_nr(VkCommandBuffer cmd, const DlssNrEvalParams& params, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;
    if (!nr_ || !nr_->feature_created())
        return set_error_locked("NgxDlss::evaluate_nr called without an active NR feature", out_error);
    emit_classic_descriptor_pool_restore(cmd);
    if (!nr_->evaluate(cmd, params, out_error)) {
        last_ngx_result_ = nr_->last_ngx_result();
        last_error_ = nr_->last_error();
        if (out_error && out_error->empty())
            *out_error = last_error_;
        return false;
    }
    last_ngx_result_ = nr_->last_ngx_result();
    return true;
}

void NgxDlss::destroy_nr_feature() {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    if (nr_)
        nr_->destroy_feature();
}

#if defined(HOST_GFX_HAVE_NGX_DLSS) && HOST_GFX_HAVE_NGX_DLSS

namespace {

constexpr const char* kProjectId = "8b4d7c2e-5f1a-4b9c-9e3d-6a2f8c1d4e70";
constexpr const char* kEngineVersion = "1.0";

std::wstring utf8_to_wstring(const std::string& utf8) {
    std::wstring out;
    out.reserve(utf8.size());
    const unsigned char* s = reinterpret_cast<const unsigned char*>(utf8.data());
    const size_t n = utf8.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        const unsigned char c = s[i];
        if (c < 0x80) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3Fu);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3Fu);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3Fu);
            i += 4;
        } else {
            cp = '?';
            i += 1;
        }
        out.push_back(static_cast<wchar_t>(cp));
    }
    return out;
}

std::string wstring_to_ascii(const wchar_t* ws) {
    if (!ws)
        return {};
    std::string out;
    for (const wchar_t* p = ws; *p != L'\0'; ++p) {
        out.push_back((*p >= 0 && *p < 128) ? static_cast<char>(*p) : '?');
    }
    return out;
}

std::string format_ngx_result(NVSDK_NGX_Result res) {
    char buf[192];
    const std::string name = wstring_to_ascii(GetNGXResultAsString(res));
    std::snprintf(buf, sizeof(buf), "0x%08x (%s)", static_cast<uint32_t>(res), name.empty() ? "unknown" : name.c_str());
    return buf;
}

void append_unique_ext(std::vector<std::string>& exts, const char* name) {
    if (!name || name[0] == '\0')
        return;
    for (const auto& existing : exts) {
        if (existing == name)
            return;
    }
    exts.emplace_back(name);
}

NVSDK_NGX_PerfQuality_Value to_ngx_quality(DlssQualityMode mode) {
    switch (mode) {
    case DlssQualityMode::MaxPerformance:
        return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    case DlssQualityMode::Balanced:
        return NVSDK_NGX_PerfQuality_Value_Balanced;
    case DlssQualityMode::MaxQuality:
        return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    case DlssQualityMode::UltraPerformance:
        return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
    case DlssQualityMode::UltraQuality:
        return NVSDK_NGX_PerfQuality_Value_UltraQuality;
    case DlssQualityMode::Dlaa:
        return NVSDK_NGX_PerfQuality_Value_DLAA;
    }
    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
}

int to_ngx_create_flags(uint32_t flags) {
    int out = NVSDK_NGX_DLSS_Feature_Flags_None;
    if (flags & kDlssSrFlagIsHdr)
        out |= NVSDK_NGX_DLSS_Feature_Flags_IsHDR;
    if (flags & kDlssSrFlagMvLowRes)
        out |= NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
    if (flags & kDlssSrFlagMvJittered)
        out |= NVSDK_NGX_DLSS_Feature_Flags_MVJittered;
    if (flags & kDlssSrFlagDepthInverted)
        out |= NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
    if (flags & kDlssSrFlagAutoExposure)
        out |= NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
    if (flags & kDlssSrFlagAlphaUpscaling)
        out |= NVSDK_NGX_DLSS_Feature_Flags_AlphaUpscaling;
    return out;
}

const char* preset_param_name_for_quality(DlssQualityMode mode) {
    switch (mode) {
    case DlssQualityMode::MaxPerformance:
        return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance;
    case DlssQualityMode::Balanced:
        return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced;
    case DlssQualityMode::MaxQuality:
        return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality;
    case DlssQualityMode::UltraPerformance:
        return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance;
    case DlssQualityMode::UltraQuality:
        return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality;
    case DlssQualityMode::Dlaa:
        return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA;
    }
    return NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality;
}

struct NgxCommonStorage {
    std::wstring data_path_w;
    std::vector<std::wstring> search_paths_w;
    std::vector<const wchar_t*> search_path_ptrs;
    NVSDK_NGX_FeatureCommonInfo common_info{};

    void setup(const std::string& feature_search_path, const std::string& data_path) {
        const std::string effective_data = data_path.empty() ? "." : data_path;
        std::error_code ec;
        std::filesystem::create_directories(effective_data, ec);
        data_path_w = utf8_to_wstring(effective_data);

        search_paths_w.clear();
        search_path_ptrs.clear();
        if (!feature_search_path.empty()) {
            search_paths_w.push_back(utf8_to_wstring(feature_search_path));
            search_path_ptrs.push_back(search_paths_w.back().c_str());
        }

        common_info = {};
        common_info.PathListInfo.Path = search_path_ptrs.empty() ? nullptr : search_path_ptrs.data();
        common_info.PathListInfo.Length = static_cast<unsigned int>(search_path_ptrs.size());
        common_info.LoggingInfo.LoggingCallback = nullptr;
        common_info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
        common_info.LoggingInfo.DisableOtherLoggingSinks = false;
    }

    NVSDK_NGX_FeatureDiscoveryInfo make_discovery(NVSDK_NGX_Feature feature_id) const {
        NVSDK_NGX_FeatureDiscoveryInfo info{};
        info.SDKVersion = NVSDK_NGX_Version_API;
        info.FeatureID = feature_id;
        info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
        info.Identifier.v.ProjectDesc.ProjectId = kProjectId;
        info.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
        info.Identifier.v.ProjectDesc.EngineVersion = kEngineVersion;
        info.ApplicationDataPath = data_path_w.c_str();
        info.FeatureInfo = &common_info;
        return info;
    }
};

NVSDK_NGX_Resource_VK make_ngx_image_resource(const DlssImageResource& res) {
    return NVSDK_NGX_Create_ImageView_Resource_VK(res.view, res.image, res.subresource_range, res.format, res.width,
                                                  res.height, res.read_write);
}

void emit_eval_barriers_pre(VkCommandBuffer cmd, const DlssSrEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(6);

    auto add_input = [&](const DlssImageResource& res) {
        if (!res.valid())
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        b.oldLayout = res.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    add_input(params.color);
    add_input(params.depth);
    add_input(params.motion_vectors);
    add_input(params.exposure);
    add_input(params.bias_current_color_mask);

    if (params.output.valid()) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = params.output.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = params.output.image;
        b.subresourceRange = params.output.subresource_range;
        if (params.output.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = params.output.barrier_aspect_mask;
        barriers.push_back(b);
    }

    if (!barriers.empty()) {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                             0, nullptr, static_cast<uint32_t>(barriers.size()), barriers.data());
    }
}

void emit_eval_barriers_post(VkCommandBuffer cmd, const DlssSrEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(6);

    auto restore_input = [&](const DlssImageResource& res) {
        if (!res.valid())
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = res.restore_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    restore_input(params.color);
    restore_input(params.depth);
    restore_input(params.motion_vectors);
    restore_input(params.exposure);
    restore_input(params.bias_current_color_mask);

    if (params.output.valid()) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = params.output.restore_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = params.output.image;
        b.subresourceRange = params.output.subresource_range;
        if (params.output.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = params.output.barrier_aspect_mask;
        barriers.push_back(b);
    }

    if (!barriers.empty()) {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                             0, nullptr, static_cast<uint32_t>(barriers.size()), barriers.data());
    }
}

void emit_fg_barriers_pre(VkCommandBuffer cmd, const DlssFgEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(8);

    auto has_image = [&](VkImage img) {
        for (const auto& existing : barriers) {
            if (existing.image == img)
                return true;
        }
        return false;
    };

    auto add_input = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image))
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        b.oldLayout = res.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    auto add_output = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image))
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = res.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    add_input(params.backbuffer);
    add_input(params.depth);
    add_input(params.motion_vectors);
    add_input(params.hudless);
    add_input(params.ui);
    add_input(params.ui_alpha);
    add_output(params.output_interpolated);
    add_output(params.output_real);

    VkMemoryBarrier mem_barrier{};
    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mem_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                         &mem_barrier, 0, nullptr, static_cast<uint32_t>(barriers.size()),
                         barriers.empty() ? nullptr : barriers.data());
}

void emit_fg_barriers_post(VkCommandBuffer cmd, const DlssFgEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(8);

    auto has_image = [&](VkImage img) {
        for (const auto& existing : barriers) {
            if (existing.image == img)
                return true;
        }
        return false;
    };

    auto restore_input = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image))
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = res.restore_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    auto restore_output = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image))
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = res.restore_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    restore_input(params.backbuffer);
    restore_input(params.depth);
    restore_input(params.motion_vectors);
    restore_input(params.hudless);
    restore_input(params.ui);
    restore_input(params.ui_alpha);
    restore_output(params.output_interpolated);
    restore_output(params.output_real);

    VkMemoryBarrier mem_barrier{};
    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mem_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                         &mem_barrier, 0, nullptr, static_cast<uint32_t>(barriers.size()),
                         barriers.empty() ? nullptr : barriers.data());
}

} // namespace

NgxDlss::~NgxDlss() {
    shutdown();
}

bool NgxDlss::available() {
    return true;
}

namespace {
std::mutex& ngx_static_mutex() {
    static std::mutex m;
    return m;
}
} // namespace

bool NgxDlss::set_error_locked(std::string msg, std::string* out_error) {
    last_error_ = msg;
    if (out_error)
        *out_error = std::move(msg);
    return false;
}

bool NgxDlss::query_instance_extensions(const std::string& feature_search_path, std::vector<std::string>& out_inst_exts,
                                        const std::string& data_path, bool include_fg, std::string* out_diagnostic,
                                        bool include_rr, bool include_nr) {
    std::lock_guard<std::mutex> slk(ngx_static_mutex());
    out_inst_exts.clear();
    NgxCommonStorage storage;
    storage.setup(feature_search_path, data_path);

    std::vector<NVSDK_NGX_Feature> features = {NVSDK_NGX_Feature_SuperSampling};
    if (include_fg)
        features.push_back(NVSDK_NGX_Feature_FrameGeneration);
    if (include_rr)
        features.push_back(NVSDK_NGX_Feature_RayReconstruction);

    bool any_succeeded = false;
    std::string diag;
    for (NVSDK_NGX_Feature feat : features) {
        const NVSDK_NGX_FeatureDiscoveryInfo discovery = storage.make_discovery(feat);
        uint32_t count = 0;
        VkExtensionProperties* props = nullptr;
        const NVSDK_NGX_Result res =
            NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&discovery, &count, &props);
        if (NVSDK_NGX_SUCCEED(res)) {
            any_succeeded = true;
            for (uint32_t i = 0; i < count && props; ++i)
                append_unique_ext(out_inst_exts, props[i].extensionName);
        } else {
            if (!diag.empty())
                diag += "; ";
            diag += "GetFeatureInstanceExtensionRequirements(feature=" + std::to_string(static_cast<int>(feat)) +
                    ")=" + format_ngx_result(res);
        }
    }

    if (!any_succeeded) {
        unsigned int inst_count = 0;
        const char** inst_exts = nullptr;
        unsigned int dev_count = 0;
        const char** dev_exts = nullptr;
        const NVSDK_NGX_Result res =
            NVSDK_NGX_VULKAN_RequiredExtensions(&inst_count, &inst_exts, &dev_count, &dev_exts);
        if (NVSDK_NGX_SUCCEED(res)) {
            any_succeeded = true;
            for (unsigned int i = 0; i < inst_count && inst_exts; ++i)
                append_unique_ext(out_inst_exts, inst_exts[i]);
        } else {
            if (!diag.empty())
                diag += "; ";
            diag += "RequiredExtensions=" + format_ngx_result(res);
        }
    }

    if (include_nr) {
        std::vector<std::string> nr_inst;
        NgxDlssNr::required_instance_extensions(nr_inst);
        for (const auto& ext : nr_inst)
            append_unique_ext(out_inst_exts, ext.c_str());
        any_succeeded = true;
    }

    if (out_diagnostic)
        *out_diagnostic = diag;
    return any_succeeded;
}

bool NgxDlss::query_required_extensions(VkInstance instance, VkPhysicalDevice physical_device,
                                        const std::string& feature_search_path, std::vector<std::string>& out_inst_exts,
                                        std::vector<std::string>& out_dev_exts, const std::string& data_path,
                                        bool include_fg, std::string* out_diagnostic, bool include_rr,
                                        bool include_nr) {
    out_dev_exts.clear();
    std::string diag;
    const bool inst_ok = query_instance_extensions(feature_search_path, out_inst_exts, data_path, include_fg, &diag,
                                                   include_rr, include_nr);

    if (instance == VK_NULL_HANDLE || physical_device == VK_NULL_HANDLE) {
        if (out_diagnostic)
            *out_diagnostic = diag;
        return inst_ok;
    }

    std::lock_guard<std::mutex> slk(ngx_static_mutex());
    NgxCommonStorage storage;
    storage.setup(feature_search_path, data_path);

    std::vector<NVSDK_NGX_Feature> features = {NVSDK_NGX_Feature_SuperSampling};
    if (include_fg)
        features.push_back(NVSDK_NGX_Feature_FrameGeneration);
    if (include_rr)
        features.push_back(NVSDK_NGX_Feature_RayReconstruction);

    bool dev_ok = false;
    for (NVSDK_NGX_Feature feat : features) {
        const NVSDK_NGX_FeatureDiscoveryInfo discovery = storage.make_discovery(feat);
        uint32_t count = 0;
        VkExtensionProperties* props = nullptr;
        const NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physical_device,
                                                                                            &discovery, &count, &props);
        if (NVSDK_NGX_SUCCEED(res)) {
            dev_ok = true;
            for (uint32_t i = 0; i < count && props; ++i)
                append_unique_ext(out_dev_exts, props[i].extensionName);
        } else {
            if (!diag.empty())
                diag += "; ";
            diag += "GetFeatureDeviceExtensionRequirements(feature=" + std::to_string(static_cast<int>(feat)) +
                    ")=" + format_ngx_result(res);
        }
    }

    if (!dev_ok) {
        unsigned int inst_count = 0;
        const char** inst_exts = nullptr;
        unsigned int dev_count = 0;
        const char** dev_exts = nullptr;
        const NVSDK_NGX_Result res =
            NVSDK_NGX_VULKAN_RequiredExtensions(&inst_count, &inst_exts, &dev_count, &dev_exts);
        if (NVSDK_NGX_SUCCEED(res)) {
            dev_ok = true;
            for (unsigned int i = 0; i < dev_count && dev_exts; ++i)
                append_unique_ext(out_dev_exts, dev_exts[i]);
        } else {
            if (!diag.empty())
                diag += "; ";
            diag += "RequiredExtensions=" + format_ngx_result(res);
        }
    }

    if (include_nr) {
        std::vector<std::string> nr_dev;
        NgxDlssNr::required_device_extensions(nr_dev);
        for (const auto& ext : nr_dev)
            append_unique_ext(out_dev_exts, ext.c_str());
        dev_ok = true;
    }

    if (out_diagnostic)
        *out_diagnostic = diag;
    return inst_ok && dev_ok;
}

bool NgxDlss::initialize(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                         const std::string& feature_search_path, const std::string& data_path) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;

    if (initialized_) {
        last_error_ = "NgxDlss is already initialized; call shutdown() first";
        return false;
    }
    if (instance == VK_NULL_HANDLE || physical_device == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        last_error_ = "invalid Vulkan handle passed to NgxDlss::initialize";
        return false;
    }

    NgxCommonStorage storage;
    storage.setup(feature_search_path, data_path);

    const NVSDK_NGX_Result init_res = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kEngineVersion, storage.data_path_w.c_str(), instance,
        physical_device, device, vkGetInstanceProcAddr, vkGetDeviceProcAddr, &storage.common_info,
        NVSDK_NGX_Version_API);
    last_ngx_result_ = static_cast<uint32_t>(init_res);
    if (NVSDK_NGX_FAILED(init_res)) {
        last_error_ = "NVSDK_NGX_VULKAN_Init_with_ProjectID failed: " + format_ngx_result(init_res);
        return false;
    }

    NVSDK_NGX_Parameter* cap_params = nullptr;
    const NVSDK_NGX_Result cap_res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&cap_params);
    last_ngx_result_ = static_cast<uint32_t>(cap_res);
    if (NVSDK_NGX_FAILED(cap_res) || !cap_params) {
        last_error_ = "NVSDK_NGX_VULKAN_GetCapabilityParameters failed: " + format_ngx_result(cap_res);
        NVSDK_NGX_VULKAN_Shutdown1(device);
        return false;
    }

    NVSDK_NGX_Parameter* sr_params = nullptr;
    const NVSDK_NGX_Result alloc_res = NVSDK_NGX_VULKAN_AllocateParameters(&sr_params);
    last_ngx_result_ = static_cast<uint32_t>(alloc_res);
    if (NVSDK_NGX_FAILED(alloc_res) || !sr_params) {
        last_error_ = "NVSDK_NGX_VULKAN_AllocateParameters failed: " + format_ngx_result(alloc_res);
        NVSDK_NGX_VULKAN_DestroyParameters(cap_params);
        NVSDK_NGX_VULKAN_Shutdown1(device);
        return false;
    }

    NVSDK_NGX_Parameter* fg_params = nullptr;
    const NVSDK_NGX_Result fg_alloc_res = NVSDK_NGX_VULKAN_AllocateParameters(&fg_params);
    last_ngx_result_ = static_cast<uint32_t>(fg_alloc_res);
    if (NVSDK_NGX_FAILED(fg_alloc_res) || !fg_params) {
        last_error_ = "NVSDK_NGX_VULKAN_AllocateParameters(fg) failed: " + format_ngx_result(fg_alloc_res);
        NVSDK_NGX_VULKAN_DestroyParameters(sr_params);
        NVSDK_NGX_VULKAN_DestroyParameters(cap_params);
        NVSDK_NGX_VULKAN_Shutdown1(device);
        return false;
    }

    NVSDK_NGX_Parameter* rr_params = nullptr;
    const NVSDK_NGX_Result rr_alloc_res = NVSDK_NGX_VULKAN_AllocateParameters(&rr_params);
    last_ngx_result_ = static_cast<uint32_t>(rr_alloc_res);
    if (NVSDK_NGX_FAILED(rr_alloc_res) || !rr_params) {
        last_error_ = "NVSDK_NGX_VULKAN_AllocateParameters(rr) failed: " + format_ngx_result(rr_alloc_res);
        NVSDK_NGX_VULKAN_DestroyParameters(fg_params);
        NVSDK_NGX_VULKAN_DestroyParameters(sr_params);
        NVSDK_NGX_VULKAN_DestroyParameters(cap_params);
        NVSDK_NGX_VULKAN_Shutdown1(device);
        return false;
    }

    device_ = device;
    capability_params_ = cap_params;
    sr_params_ = sr_params;
    fg_params_ = fg_params;
    rr_params_ = rr_params;
    initialized_ = true;

    ensure_classic_descriptor_pool_restore_locked(device_);

    last_ngx_result_ = static_cast<uint32_t>(NVSDK_NGX_Result_Success);
    return true;
}

DlssSrCapabilities NgxDlss::query_sr_capabilities(uint32_t output_w, uint32_t output_h,
                                                  DlssQualityMode quality_mode) const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    DlssSrCapabilities caps{};
    if (!initialized_ || !capability_params_) {
        caps.diagnostic = "NgxDlss not initialized";
        return caps;
    }

    auto* params = static_cast<NVSDK_NGX_Parameter*>(capability_params_);

    int needs_driver = 0;
    unsigned int min_major = 0;
    unsigned int min_minor = 0;
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needs_driver))) {
        caps.needs_updated_driver = needs_driver != 0;
    }
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor, &min_major))) {
        caps.min_driver_major = min_major;
    }
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor, &min_minor))) {
        caps.min_driver_minor = min_minor;
    }

    int init_res = 0;
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &init_res))) {
        caps.feature_init_result = static_cast<uint32_t>(init_res);
    }

    int avail = 0;
    const NVSDK_NGX_Result avail_res = params->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &avail);
    caps.ngx_result = static_cast<uint32_t>(avail_res);
    if (NVSDK_NGX_FAILED(avail_res) || avail == 0) {
        caps.sr_available = false;
        caps.diagnostic = "SuperSampling unavailable (avail=" + std::to_string(avail) +
                          ", get=" + format_ngx_result(avail_res) +
                          ", init=" + format_ngx_result(static_cast<NVSDK_NGX_Result>(caps.feature_init_result)) + ")";
        return caps;
    }

    caps.sr_available = true;
    if (output_w > 0 && output_h > 0) {
        unsigned int opt_w = 0, opt_h = 0;
        unsigned int max_w = 0, max_h = 0;
        unsigned int min_w = 0, min_h = 0;
        float sharpness = 0.0f;
        const NVSDK_NGX_Result opt_res =
            NGX_DLSS_GET_OPTIMAL_SETTINGS(params, output_w, output_h, to_ngx_quality(quality_mode), &opt_w, &opt_h,
                                          &max_w, &max_h, &min_w, &min_h, &sharpness);
        caps.ngx_result = static_cast<uint32_t>(opt_res);
        if (NVSDK_NGX_SUCCEED(opt_res)) {
            caps.optimal_render_w = opt_w;
            caps.optimal_render_h = opt_h;
            caps.min_render_w = min_w;
            caps.min_render_h = min_h;
            caps.max_render_w = max_w;
            caps.max_render_h = max_h;
            caps.sharpness = sharpness;
        } else {
            caps.diagnostic = "NGX_DLSS_GET_OPTIMAL_SETTINGS failed: " + format_ngx_result(opt_res);
        }
    }
    return caps;
}

DlssFgCapabilities NgxDlss::query_fg_capabilities() const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    DlssFgCapabilities caps{};
    if (!initialized_ || !capability_params_) {
        caps.diagnostic = "NgxDlss not initialized";
        return caps;
    }

    auto* params = static_cast<NVSDK_NGX_Parameter*>(capability_params_);

    int needs_driver = 0;
    unsigned int min_major = 0;
    unsigned int min_minor = 0;
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameGeneration_NeedsUpdatedDriver, &needs_driver)) ||
        NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameInterpolation_NeedsUpdatedDriver, &needs_driver))) {
        caps.needs_updated_driver = needs_driver != 0;
    }
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameGeneration_MinDriverVersionMajor, &min_major)) ||
        NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameInterpolation_MinDriverVersionMajor, &min_major))) {
        caps.min_driver_major = min_major;
    }
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameGeneration_MinDriverVersionMinor, &min_minor)) ||
        NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameInterpolation_MinDriverVersionMinor, &min_minor))) {
        caps.min_driver_minor = min_minor;
    }

    int init_res = 0;
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameGeneration_FeatureInitResult, &init_res)) ||
        NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_FrameInterpolation_FeatureInitResult, &init_res))) {
        caps.feature_init_result = static_cast<uint32_t>(init_res);
    }

    int avail = 0;
    NVSDK_NGX_Result avail_res = params->Get(NVSDK_NGX_Parameter_FrameGeneration_Available, &avail);
    if (NVSDK_NGX_FAILED(avail_res)) {
        avail_res = params->Get(NVSDK_NGX_Parameter_FrameInterpolation_Available, &avail);
    }
    caps.ngx_result = static_cast<uint32_t>(avail_res);
    caps.fg_available = NVSDK_NGX_SUCCEED(avail_res) && avail != 0;

    unsigned int mfg_max = 0;
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, &mfg_max))) {
        caps.multi_frame_count_max = mfg_max;
    } else if (caps.fg_available) {
        caps.multi_frame_count_max = 1;
    }

    if (!caps.fg_available) {
        caps.diagnostic = "FrameGeneration unavailable (avail=" + std::to_string(avail) +
                          ", get=" + format_ngx_result(avail_res) +
                          ", init=" + format_ngx_result(static_cast<NVSDK_NGX_Result>(caps.feature_init_result)) + ")";
    }
    return caps;
}

DlssRrCapabilities NgxDlss::query_rr_capabilities() const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    DlssRrCapabilities caps{};
    if (!initialized_ || !capability_params_) {
        caps.diagnostic = "NgxDlss not initialized";
        return caps;
    }

    auto* params = static_cast<NVSDK_NGX_Parameter*>(capability_params_);

    int needs_driver = 0;
    unsigned int min_major = 0;
    unsigned int min_minor = 0;
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needs_driver))) {
        caps.needs_updated_driver = needs_driver != 0;
    }
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMajor, &min_major))) {
        caps.min_driver_major = min_major;
    }
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMinor, &min_minor))) {
        caps.min_driver_minor = min_minor;
    }

    int init_res = 0;
    if (NVSDK_NGX_SUCCEED(params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &init_res))) {
        caps.feature_init_result = static_cast<uint32_t>(init_res);
    }

    int avail = 0;
    const NVSDK_NGX_Result avail_res = params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &avail);
    caps.ngx_result = static_cast<uint32_t>(avail_res);
    caps.rr_available = NVSDK_NGX_SUCCEED(avail_res) && avail != 0;
    if (!caps.rr_available) {
        caps.diagnostic = "RayReconstruction unavailable (avail=" + std::to_string(avail) +
                          ", get=" + format_ngx_result(avail_res) +
                          ", init=" + format_ngx_result(static_cast<NVSDK_NGX_Result>(caps.feature_init_result)) + ")";
    }
    return caps;
}

bool NgxDlss::query_sr_vram_usage(uint64_t& out_vram_bytes) const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    out_vram_bytes = 0;
    if (!initialized_ || !capability_params_)
        return false;
    unsigned long long bytes = 0;
    const NVSDK_NGX_Result res = NGX_DLSS_GET_STATS(static_cast<NVSDK_NGX_Parameter*>(capability_params_), &bytes);
    if (NVSDK_NGX_FAILED(res))
        return false;
    out_vram_bytes = static_cast<uint64_t>(bytes);
    return true;
}

bool NgxDlss::create_sr_feature(VkCommandBuffer cmd, const DlssSrCreateParams& params) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;

    if (!initialized_ || !sr_params_) {
        last_error_ = "NgxDlss::create_sr_feature called before initialize()";
        return false;
    }
    if (sr_handle_ != nullptr) {
        last_error_ = "SR feature already exists; call destroy_sr_feature() after GPU retirement first";
        return false;
    }
    if (cmd == VK_NULL_HANDLE || params.render_width == 0 || params.render_height == 0 || params.target_width == 0 ||
        params.target_height == 0) {
        last_error_ = "invalid command buffer or zero dimensions in DlssSrCreateParams";
        return false;
    }

    auto* ngx_params = static_cast<NVSDK_NGX_Parameter*>(sr_params_);
    ngx_params->Reset();
    // Free internal NGX feature VRAM on ReleaseFeature so resize/teardown does not accumulate VRAM.
    ngx_params->Set(NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);

    if (params.render_preset != 0) {
        ngx_params->Set(preset_param_name_for_quality(params.quality), static_cast<unsigned int>(params.render_preset));
    }

    NVSDK_NGX_DLSS_Create_Params create{};
    create.Feature.InWidth = params.render_width;
    create.Feature.InHeight = params.render_height;
    create.Feature.InTargetWidth = params.target_width;
    create.Feature.InTargetHeight = params.target_height;
    create.Feature.InPerfQualityValue = to_ngx_quality(params.quality);
    create.InFeatureCreateFlags = to_ngx_create_flags(params.feature_flags);
    create.InEnableOutputSubrects = params.enable_output_subrects;

    emit_classic_descriptor_pool_restore(cmd);

    NVSDK_NGX_Handle* handle = nullptr;
    const NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSS_EXT1(device_, cmd, params.creation_node_mask,
                                                             params.visibility_node_mask, &handle, ngx_params, &create);
    last_ngx_result_ = static_cast<uint32_t>(res);
    if (NVSDK_NGX_FAILED(res) || !handle) {
        last_error_ = "NGX_VULKAN_CREATE_DLSS_EXT1 failed: " + format_ngx_result(res);
        return false;
    }

    sr_handle_ = handle;
    return true;
}

bool NgxDlss::evaluate_sr(VkCommandBuffer cmd, const DlssSrEvalParams& params, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;

    if (!initialized_ || !sr_handle_ || !sr_params_)
        return set_error_locked("NgxDlss::evaluate_sr called without an active SR feature", out_error);
    if (cmd == VK_NULL_HANDLE)
        return set_error_locked("invalid command buffer in NgxDlss::evaluate_sr", out_error);
    if (!params.color.valid() || !params.depth.valid() || !params.motion_vectors.valid() || !params.output.valid())
        return set_error_locked("required SR image resource (color/depth/motion_vectors/output) is invalid", out_error);
    if (!params.output.read_write)
        return set_error_locked("SR output resource must have read_write=true (matching VK_IMAGE_USAGE_STORAGE_BIT)",
                                out_error);

    NVSDK_NGX_Resource_VK color_vk = make_ngx_image_resource(params.color);
    NVSDK_NGX_Resource_VK depth_vk = make_ngx_image_resource(params.depth);
    NVSDK_NGX_Resource_VK mv_vk = make_ngx_image_resource(params.motion_vectors);
    NVSDK_NGX_Resource_VK output_vk = make_ngx_image_resource(params.output);
    NVSDK_NGX_Resource_VK exposure_vk{};
    NVSDK_NGX_Resource_VK bias_vk{};
    if (params.exposure.valid())
        exposure_vk = make_ngx_image_resource(params.exposure);
    if (params.bias_current_color_mask.valid())
        bias_vk = make_ngx_image_resource(params.bias_current_color_mask);

    NVSDK_NGX_VK_DLSS_Eval_Params eval{};
    eval.Feature.pInColor = &color_vk;
    eval.Feature.pInOutput = &output_vk;
    eval.Feature.InSharpness = params.sharpness;
    eval.pInDepth = &depth_vk;
    eval.pInMotionVectors = &mv_vk;
    eval.InJitterOffsetX = params.jitter_offset_x;
    eval.InJitterOffsetY = params.jitter_offset_y;
    eval.InRenderSubrectDimensions.Width =
        params.render_subrect_width != 0 ? params.render_subrect_width : params.color.width;
    eval.InRenderSubrectDimensions.Height =
        params.render_subrect_height != 0 ? params.render_subrect_height : params.color.height;
    eval.InReset = params.reset ? 1 : 0;
    eval.InMVScaleX = params.mv_scale_x;
    eval.InMVScaleY = params.mv_scale_y;
    eval.pInExposureTexture = params.exposure.valid() ? &exposure_vk : nullptr;
    eval.pInBiasCurrentColorMask = params.bias_current_color_mask.valid() ? &bias_vk : nullptr;
    eval.InColorSubrectBase = {params.color_subrect_x, params.color_subrect_y};
    eval.InDepthSubrectBase = {params.depth_subrect_x, params.depth_subrect_y};
    eval.InMVSubrectBase = {params.mv_subrect_x, params.mv_subrect_y};
    eval.InBiasCurrentColorSubrectBase = {params.bias_subrect_x, params.bias_subrect_y};
    eval.InOutputSubrectBase = {params.output_subrect_x, params.output_subrect_y};
    eval.InPreExposure = params.pre_exposure;
    eval.InExposureScale = params.exposure_scale;
    eval.InFrameTimeDeltaInMsec = params.frame_time_delta_ms;

    if (params.manage_barriers)
        emit_eval_barriers_pre(cmd, params);

    emit_classic_descriptor_pool_restore(cmd);

    auto* ngx_params = static_cast<NVSDK_NGX_Parameter*>(sr_params_);
    auto* handle = static_cast<NVSDK_NGX_Handle*>(sr_handle_);
    const NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, handle, ngx_params, &eval);

    if (params.manage_barriers)
        emit_eval_barriers_post(cmd, params);

    last_ngx_result_ = static_cast<uint32_t>(res);
    if (NVSDK_NGX_FAILED(res))
        return set_error_locked("NGX_VULKAN_EVALUATE_DLSS_EXT failed: " + format_ngx_result(res), out_error);
    return true;
}

void NgxDlss::destroy_sr_feature() {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    if (sr_handle_) {
        NVSDK_NGX_VULKAN_ReleaseFeature(static_cast<NVSDK_NGX_Handle*>(sr_handle_));
        sr_handle_ = nullptr;
    }
}

bool NgxDlss::create_fg_handle(VkCommandBuffer cmd, const DlssFgCreateParams& params, void*& out_handle,
                               std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    out_handle = nullptr;
    last_error_.clear();
    last_ngx_result_ = 0;
    auto set_err = [&](std::string msg) {
        last_error_ = msg;
        if (out_error)
            *out_error = std::move(msg);
    };
    if (!initialized_ || !fg_params_) {
        set_err("NgxDlss::create_fg_handle called before initialize()");
        return false;
    }
    if (cmd == VK_NULL_HANDLE || params.width == 0 || params.height == 0 ||
        params.backbuffer_format == VK_FORMAT_UNDEFINED) {
        set_err("invalid command buffer, dimensions, or backbuffer_format in DlssFgCreateParams");
        return false;
    }

    auto* ngx_params = static_cast<NVSDK_NGX_Parameter*>(fg_params_);
    ngx_params->Reset();
    ngx_params->Set(NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);
    ngx_params->Set(NVSDK_NGX_Parameter_CreationNodeMask, params.creation_node_mask);
    ngx_params->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, params.visibility_node_mask);
    ngx_params->Set(NVSDK_NGX_Parameter_Width, params.width);
    ngx_params->Set(NVSDK_NGX_Parameter_Height, params.height);
    ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_Width, params.width);
    ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_Height, params.height);
    ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_BackbufferFormat, static_cast<unsigned int>(params.backbuffer_format));
    const uint32_t rw = params.render_width != 0 ? params.render_width : params.width;
    const uint32_t rh = params.render_height != 0 ? params.render_height : params.height;
    ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_InternalWidth, rw);
    ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_InternalHeight, rh);
    ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_DynamicResolution, params.dynamic_resolution ? 1u : 0u);

    emit_classic_descriptor_pool_restore(cmd);

    NVSDK_NGX_Handle* handle = nullptr;
    const NVSDK_NGX_Result res =
        NVSDK_NGX_VULKAN_CreateFeature1(device_, cmd, NVSDK_NGX_Feature_FrameGeneration, ngx_params, &handle);
    last_ngx_result_ = static_cast<uint32_t>(res);
    if (NVSDK_NGX_FAILED(res) || !handle) {
        set_err("NVSDK_NGX_VULKAN_CreateFeature1(FrameGeneration) failed: " + format_ngx_result(res));
        return false;
    }
    out_handle = handle;
    return true;
}

void NgxDlss::release_fg_handle(void* handle) const {
    if (!handle)
        return;
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    if (initialized_)
        NVSDK_NGX_VULKAN_ReleaseFeature(static_cast<NVSDK_NGX_Handle*>(handle));
}

bool NgxDlss::evaluate_fg(VkCommandBuffer cmd, void* fg_handle, const DlssFgEvalParams& params,
                          std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;

    if (!initialized_ || !fg_handle || !fg_params_)
        return set_error_locked("NgxDlss::evaluate_fg called without an active FG feature", out_error);
    if (cmd == VK_NULL_HANDLE)
        return set_error_locked("invalid command buffer in NgxDlss::evaluate_fg", out_error);
    if (!params.backbuffer.valid() || !params.depth.valid() || !params.motion_vectors.valid() ||
        !params.output_interpolated.valid())
        return set_error_locked(
            "required FG image resource (backbuffer/depth/motion_vectors/output_interpolated) is invalid", out_error);
    if (!params.output_interpolated.read_write)
        return set_error_locked(
            "FG output_interpolated must have read_write=true (matching VK_IMAGE_USAGE_STORAGE_BIT)", out_error);
    if (params.output_real.valid() && !params.output_real.read_write)
        return set_error_locked("FG output_real must have read_write=true when supplied", out_error);
    if (params.multi_frame_count == 0 || params.multi_frame_index == 0 ||
        params.multi_frame_index > params.multi_frame_count)
        return set_error_locked("invalid multi_frame_count/multi_frame_index in NgxDlss::evaluate_fg", out_error);

    NVSDK_NGX_Resource_VK backbuffer_vk = make_ngx_image_resource(params.backbuffer);
    NVSDK_NGX_Resource_VK depth_vk = make_ngx_image_resource(params.depth);
    NVSDK_NGX_Resource_VK mv_vk = make_ngx_image_resource(params.motion_vectors);
    NVSDK_NGX_Resource_VK out_interp_vk = make_ngx_image_resource(params.output_interpolated);
    NVSDK_NGX_Resource_VK hudless_vk{};
    NVSDK_NGX_Resource_VK ui_vk{};
    NVSDK_NGX_Resource_VK ui_alpha_vk{};
    NVSDK_NGX_Resource_VK out_real_vk{};
    if (params.hudless.valid())
        hudless_vk = make_ngx_image_resource(params.hudless);
    if (params.ui.valid())
        ui_vk = make_ngx_image_resource(params.ui);
    if (params.ui_alpha.valid())
        ui_alpha_vk = make_ngx_image_resource(params.ui_alpha);
    if (params.output_real.valid())
        out_real_vk = make_ngx_image_resource(params.output_real);

    NVSDK_NGX_VK_DLSSG_Eval_Params eval{};
    eval.pBackbuffer = &backbuffer_vk;
    eval.pDepth = &depth_vk;
    eval.pMVecs = &mv_vk;
    eval.pHudless = params.hudless.valid() ? &hudless_vk : nullptr;
    eval.pUI = params.ui.valid() ? &ui_vk : nullptr;
    eval.pUIAlpha = params.ui_alpha.valid() ? &ui_alpha_vk : nullptr;
    eval.pOutputInterpFrame = &out_interp_vk;
    eval.pOutputRealFrame = params.output_real.valid() ? &out_real_vk : nullptr;

    NVSDK_NGX_DLSSG_Opt_Eval_Params opt{};
    opt.multiFrameCount = params.multi_frame_count;
    opt.multiFrameIndex = params.multi_frame_index;
    std::memcpy(opt.cameraViewToClip, params.camera_view_to_clip, sizeof(opt.cameraViewToClip));
    std::memcpy(opt.clipToCameraView, params.clip_to_camera_view, sizeof(opt.clipToCameraView));
    std::memcpy(opt.clipToLensClip, params.clip_to_lens_clip, sizeof(opt.clipToLensClip));
    std::memcpy(opt.clipToPrevClip, params.clip_to_prev_clip, sizeof(opt.clipToPrevClip));
    std::memcpy(opt.prevClipToClip, params.prev_clip_to_clip, sizeof(opt.prevClipToClip));
    opt.jitterOffset[0] = params.jitter_offset_x;
    opt.jitterOffset[1] = params.jitter_offset_y;
    opt.mvecScale[0] = params.mv_scale_x;
    opt.mvecScale[1] = params.mv_scale_y;
    opt.cameraPinholeOffset[0] = params.camera_pinhole_offset_x;
    opt.cameraPinholeOffset[1] = params.camera_pinhole_offset_y;
    std::memcpy(opt.cameraPos, params.camera_pos, sizeof(opt.cameraPos));
    std::memcpy(opt.cameraUp, params.camera_up, sizeof(opt.cameraUp));
    std::memcpy(opt.cameraRight, params.camera_right, sizeof(opt.cameraRight));
    std::memcpy(opt.cameraFwd, params.camera_fwd, sizeof(opt.cameraFwd));
    opt.cameraNear = params.camera_near;
    opt.cameraFar = params.camera_far;
    opt.cameraFOV = params.camera_fov;
    opt.cameraAspectRatio = params.camera_aspect_ratio;
    opt.colorBuffersHDR = params.color_buffers_hdr;
    opt.depthInverted = params.depth_inverted;
    opt.cameraMotionIncluded = params.camera_motion_included;
    opt.reset = params.reset;
    opt.automodeOverrideReset = false;
    opt.notRenderingGameFrames = params.not_rendering_game_frames;
    opt.orthoProjection = params.ortho_projection;
    opt.motionVectorsInvalidValue = params.mv_invalid_value;
    opt.motionVectorsDilated = params.mv_dilated;
    opt.menuDetectionEnabled = params.menu_detection_enabled;
    opt.minRelativeLinearDepthObjectSeparation = params.min_relative_linear_depth_object_separation;

    opt.backbufferSubrectBase = {params.backbuffer_subrect_x, params.backbuffer_subrect_y};
    opt.backbufferSubrectSize = {params.backbuffer_subrect_w ? params.backbuffer_subrect_w : params.backbuffer.width,
                                 params.backbuffer_subrect_h ? params.backbuffer_subrect_h : params.backbuffer.height};
    opt.depthSubrectBase = {params.depth_subrect_x, params.depth_subrect_y};
    opt.depthSubrectSize = {params.depth_subrect_w ? params.depth_subrect_w : params.depth.width,
                            params.depth_subrect_h ? params.depth_subrect_h : params.depth.height};
    opt.mvecsSubrectBase = {params.mv_subrect_x, params.mv_subrect_y};
    opt.mvecsSubrectSize = {params.mv_subrect_w ? params.mv_subrect_w : params.motion_vectors.width,
                            params.mv_subrect_h ? params.mv_subrect_h : params.motion_vectors.height};
    opt.outputInterpSubrectBase = {params.output_interp_subrect_x, params.output_interp_subrect_y};
    opt.outputInterpSubrectSize = {
        params.output_interp_subrect_w ? params.output_interp_subrect_w : params.output_interpolated.width,
        params.output_interp_subrect_h ? params.output_interp_subrect_h : params.output_interpolated.height};
    if (params.output_real.valid()) {
        opt.outputRealSubrectBase = {params.output_real_subrect_x, params.output_real_subrect_y};
        opt.outputRealSubrectSize = {
            params.output_real_subrect_w ? params.output_real_subrect_w : params.output_real.width,
            params.output_real_subrect_h ? params.output_real_subrect_h : params.output_real.height};
    }

    if (params.manage_barriers)
        emit_fg_barriers_pre(cmd, params);

    emit_classic_descriptor_pool_restore(cmd);

    auto* ngx_params = static_cast<NVSDK_NGX_Parameter*>(fg_params_);
    auto* handle = static_cast<NVSDK_NGX_Handle*>(fg_handle);
    ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_MvecJittered, params.mv_jittered ? 1u : 0u);
    if (params.backbuffer_frame_id != 0) {
        ngx_params->Set(NVSDK_NGX_DLSSG_Parameter_BackbufferFrameID,
                        static_cast<unsigned long long>(params.backbuffer_frame_id));
    }
    const NVSDK_NGX_Result res = NGX_VK_EVALUATE_DLSSG(cmd, handle, ngx_params, &eval, &opt);

    if (params.manage_barriers)
        emit_fg_barriers_post(cmd, params);

    last_ngx_result_ = static_cast<uint32_t>(res);
    if (NVSDK_NGX_FAILED(res))
        return set_error_locked("NGX_VK_EVALUATE_DLSSG failed: " + format_ngx_result(res), out_error);
    return true;
}

namespace {

const char* rr_preset_param_name_for_quality(DlssQualityMode mode) {
    switch (mode) {
    case DlssQualityMode::Dlaa:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA;
    case DlssQualityMode::UltraQuality:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality;
    case DlssQualityMode::MaxQuality:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality;
    case DlssQualityMode::Balanced:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced;
    case DlssQualityMode::MaxPerformance:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance;
    case DlssQualityMode::UltraPerformance:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance;
    }
    return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality;
}

void emit_rr_barriers_pre(VkCommandBuffer cmd, const DlssRrEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(12);
    auto has_image = [&](VkImage img) {
        for (const auto& existing : barriers)
            if (existing.image == img)
                return true;
        return false;
    };
    auto add_input = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image))
            return;
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        b.oldLayout = res.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };
    add_input(params.color);
    add_input(params.depth);
    add_input(params.motion_vectors);
    add_input(params.diffuse_albedo);
    add_input(params.specular_albedo);
    add_input(params.normals);
    add_input(params.roughness);
    add_input(params.exposure);
    add_input(params.bias_current_color_mask);
    add_input(params.specular_hit_distance);
    add_input(params.diffuse_hit_distance);
    add_input(params.color_before_transparency);
    add_input(params.color_after_transparency);
    add_input(params.color_before_particles);
    add_input(params.color_after_particles);
    if (params.output.valid() && !has_image(params.output.image)) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = params.output.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = params.output.image;
        b.subresourceRange = params.output.subresource_range;
        if (params.output.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = params.output.barrier_aspect_mask;
        barriers.push_back(b);
    }
    if (!barriers.empty()) {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                             0, nullptr, static_cast<uint32_t>(barriers.size()), barriers.data());
    }
}

void emit_rr_barriers_post(VkCommandBuffer cmd, const DlssRrEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(12);
    auto has_image = [&](VkImage img) {
        for (const auto& existing : barriers)
            if (existing.image == img)
                return true;
        return false;
    };
    auto restore_input = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image) || res.restore_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
            res.restore_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
            return;
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = res.restore_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };
    restore_input(params.color);
    restore_input(params.depth);
    restore_input(params.motion_vectors);
    restore_input(params.diffuse_albedo);
    restore_input(params.specular_albedo);
    restore_input(params.normals);
    restore_input(params.roughness);
    restore_input(params.exposure);
    restore_input(params.bias_current_color_mask);
    restore_input(params.specular_hit_distance);
    restore_input(params.diffuse_hit_distance);
    restore_input(params.color_before_transparency);
    restore_input(params.color_after_transparency);
    restore_input(params.color_before_particles);
    restore_input(params.color_after_particles);
    if (params.output.valid() && !has_image(params.output.image)) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = params.output.restore_layout != VK_IMAGE_LAYOUT_UNDEFINED ? params.output.restore_layout
                                                                                : VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = params.output.image;
        b.subresourceRange = params.output.subresource_range;
        if (params.output.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = params.output.barrier_aspect_mask;
        barriers.push_back(b);
    }
    if (!barriers.empty()) {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                             0, nullptr, static_cast<uint32_t>(barriers.size()), barriers.data());
    }
}

} // namespace

bool NgxDlss::create_rr_feature(VkCommandBuffer cmd, const DlssRrCreateParams& params) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;

    if (!initialized_ || !rr_params_) {
        last_error_ = "NgxDlss::create_rr_feature called before initialize()";
        return false;
    }
    if (rr_handle_ != nullptr) {
        last_error_ = "RR feature already exists; call destroy_rr_feature() after GPU retirement first";
        return false;
    }
    if (cmd == VK_NULL_HANDLE || params.render_width == 0 || params.render_height == 0 || params.target_width == 0 ||
        params.target_height == 0) {
        last_error_ = "invalid command buffer or zero dimensions in DlssRrCreateParams";
        return false;
    }

    auto* ngx_params = static_cast<NVSDK_NGX_Parameter*>(rr_params_);
    ngx_params->Reset();
    ngx_params->Set(NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);

    if (params.render_preset != 0) {
        ngx_params->Set(rr_preset_param_name_for_quality(params.quality),
                        static_cast<unsigned int>(params.render_preset));
    }

    NVSDK_NGX_DLSSD_Create_Params create{};
    create.InWidth = params.render_width;
    create.InHeight = params.render_height;
    create.InTargetWidth = params.target_width;
    create.InTargetHeight = params.target_height;
    create.InPerfQualityValue = to_ngx_quality(params.quality);
    create.InFeatureCreateFlags = to_ngx_create_flags(params.feature_flags);
    create.InEnableOutputSubrects = params.enable_output_subrects;
    create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
    create.InRoughnessMode = params.roughness_packed_in_normals ? NVSDK_NGX_DLSS_Roughness_Mode_Packed
                                                                : NVSDK_NGX_DLSS_Roughness_Mode_Unpacked;
    create.InUseHWDepth = params.use_hw_depth ? NVSDK_NGX_DLSS_Depth_Type_HW : NVSDK_NGX_DLSS_Depth_Type_Linear;

    emit_classic_descriptor_pool_restore(cmd);

    NVSDK_NGX_Handle* handle = nullptr;
    const NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSSD_EXT1(
        device_, cmd, params.creation_node_mask, params.visibility_node_mask, &handle, ngx_params, &create);
    last_ngx_result_ = static_cast<uint32_t>(res);
    if (NVSDK_NGX_FAILED(res) || !handle) {
        last_error_ = "NGX_VULKAN_CREATE_DLSSD_EXT1 failed: " + format_ngx_result(res);
        return false;
    }

    rr_handle_ = handle;
    return true;
}

bool NgxDlss::evaluate_rr(VkCommandBuffer cmd, const DlssRrEvalParams& params, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_error_.clear();
    last_ngx_result_ = 0;

    if (!initialized_ || !rr_handle_ || !rr_params_)
        return set_error_locked("NgxDlss::evaluate_rr called without an active RR feature", out_error);
    if (cmd == VK_NULL_HANDLE)
        return set_error_locked("invalid command buffer in NgxDlss::evaluate_rr", out_error);
    if (!params.color.valid() || !params.depth.valid() || !params.motion_vectors.valid() || !params.output.valid() ||
        !params.diffuse_albedo.valid() || !params.specular_albedo.valid() || !params.normals.valid())
        return set_error_locked(
            "required RR image resource (color/depth/mv/output/diffuse/specular/normals) is invalid", out_error);
    if (!params.output.read_write)
        return set_error_locked("RR output resource must have read_write=true (matching VK_IMAGE_USAGE_STORAGE_BIT)",
                                out_error);

    NVSDK_NGX_Resource_VK color_vk = make_ngx_image_resource(params.color);
    NVSDK_NGX_Resource_VK depth_vk = make_ngx_image_resource(params.depth);
    NVSDK_NGX_Resource_VK mv_vk = make_ngx_image_resource(params.motion_vectors);
    NVSDK_NGX_Resource_VK output_vk = make_ngx_image_resource(params.output);
    NVSDK_NGX_Resource_VK diffuse_vk = make_ngx_image_resource(params.diffuse_albedo);
    NVSDK_NGX_Resource_VK specular_vk = make_ngx_image_resource(params.specular_albedo);
    NVSDK_NGX_Resource_VK normals_vk = make_ngx_image_resource(params.normals);
    NVSDK_NGX_Resource_VK roughness_vk{};
    NVSDK_NGX_Resource_VK exposure_vk{};
    NVSDK_NGX_Resource_VK bias_vk{};
    NVSDK_NGX_Resource_VK spec_hit_vk{};
    NVSDK_NGX_Resource_VK diff_hit_vk{};
    NVSDK_NGX_Resource_VK before_transp_vk{};
    NVSDK_NGX_Resource_VK after_transp_vk{};
    NVSDK_NGX_Resource_VK before_particles_vk{};
    NVSDK_NGX_Resource_VK after_particles_vk{};
    if (params.roughness.valid())
        roughness_vk = make_ngx_image_resource(params.roughness);
    if (params.exposure.valid())
        exposure_vk = make_ngx_image_resource(params.exposure);
    if (params.bias_current_color_mask.valid())
        bias_vk = make_ngx_image_resource(params.bias_current_color_mask);
    if (params.specular_hit_distance.valid())
        spec_hit_vk = make_ngx_image_resource(params.specular_hit_distance);
    if (params.diffuse_hit_distance.valid())
        diff_hit_vk = make_ngx_image_resource(params.diffuse_hit_distance);
    if (params.color_before_transparency.valid())
        before_transp_vk = make_ngx_image_resource(params.color_before_transparency);
    if (params.color_after_transparency.valid())
        after_transp_vk = make_ngx_image_resource(params.color_after_transparency);
    if (params.color_before_particles.valid())
        before_particles_vk = make_ngx_image_resource(params.color_before_particles);
    if (params.color_after_particles.valid())
        after_particles_vk = make_ngx_image_resource(params.color_after_particles);

    NVSDK_NGX_VK_DLSSD_Eval_Params eval{};
    eval.pInColor = &color_vk;
    eval.pInOutput = &output_vk;
    eval.pInDepth = &depth_vk;
    eval.pInMotionVectors = &mv_vk;
    eval.pInDiffuseAlbedo = &diffuse_vk;
    eval.pInSpecularAlbedo = &specular_vk;
    eval.pInNormals = &normals_vk;
    eval.pInRoughness = params.roughness.valid() ? &roughness_vk : nullptr;
    eval.pInExposureTexture = params.exposure.valid() ? &exposure_vk : nullptr;
    eval.pInBiasCurrentColorMask = params.bias_current_color_mask.valid() ? &bias_vk : nullptr;
    eval.pInSpecularHitDistance = params.specular_hit_distance.valid() ? &spec_hit_vk : nullptr;
    eval.pInDiffuseHitDistance = params.diffuse_hit_distance.valid() ? &diff_hit_vk : nullptr;
    eval.pInColorBeforeTransparency = params.color_before_transparency.valid() ? &before_transp_vk : nullptr;
    eval.pInColorAfterTransparency = params.color_after_transparency.valid() ? &after_transp_vk : nullptr;
    eval.pInColorBeforeParticles = params.color_before_particles.valid() ? &before_particles_vk : nullptr;
    eval.pInColorAfterParticles = params.color_after_particles.valid() ? &after_particles_vk : nullptr;
    eval.InJitterOffsetX = params.jitter_offset_x;
    eval.InJitterOffsetY = params.jitter_offset_y;
    eval.InRenderSubrectDimensions.Width =
        params.render_subrect_width != 0 ? params.render_subrect_width : params.color.width;
    eval.InRenderSubrectDimensions.Height =
        params.render_subrect_height != 0 ? params.render_subrect_height : params.color.height;
    eval.InReset = params.reset ? 1 : 0;
    eval.InMVScaleX = params.mv_scale_x;
    eval.InMVScaleY = params.mv_scale_y;
    eval.InPreExposure = params.pre_exposure;
    eval.InExposureScale = params.exposure_scale;
    eval.InFrameTimeDeltaInMsec = params.frame_time_delta_ms;
    float w2v[16];
    float v2c[16];
    if (params.has_camera_matrices) {
        std::memcpy(w2v, params.world_to_view, sizeof(w2v));
        std::memcpy(v2c, params.view_to_clip, sizeof(v2c));
        eval.pInWorldToViewMatrix = w2v;
        eval.pInViewToClipMatrix = v2c;
    }

    if (params.manage_barriers)
        emit_rr_barriers_pre(cmd, params);

    emit_classic_descriptor_pool_restore(cmd);

    const NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, static_cast<NVSDK_NGX_Handle*>(rr_handle_),
                                                               static_cast<NVSDK_NGX_Parameter*>(rr_params_), &eval);
    last_ngx_result_ = static_cast<uint32_t>(res);
    if (NVSDK_NGX_FAILED(res))
        return set_error_locked("NGX_VULKAN_EVALUATE_DLSSD_EXT failed: " + format_ngx_result(res), out_error);

    if (params.manage_barriers)
        emit_rr_barriers_post(cmd, params);

    return true;
}

void NgxDlss::destroy_rr_feature() {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    if (rr_handle_) {
        NVSDK_NGX_VULKAN_ReleaseFeature(static_cast<NVSDK_NGX_Handle*>(rr_handle_));
        rr_handle_ = nullptr;
    }
}

void NgxDlss::shutdown() {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    if (nr_) {
        nr_->shutdown();
        nr_.reset();
    }
    if (rr_handle_) {
        NVSDK_NGX_VULKAN_ReleaseFeature(static_cast<NVSDK_NGX_Handle*>(rr_handle_));
        rr_handle_ = nullptr;
    }
    if (sr_handle_) {
        NVSDK_NGX_VULKAN_ReleaseFeature(static_cast<NVSDK_NGX_Handle*>(sr_handle_));
        sr_handle_ = nullptr;
    }
    destroy_classic_descriptor_pool_restore_locked();
    if (rr_params_) {
        NVSDK_NGX_VULKAN_DestroyParameters(static_cast<NVSDK_NGX_Parameter*>(rr_params_));
        rr_params_ = nullptr;
    }
    if (fg_params_) {
        NVSDK_NGX_VULKAN_DestroyParameters(static_cast<NVSDK_NGX_Parameter*>(fg_params_));
        fg_params_ = nullptr;
    }
    if (sr_params_) {
        NVSDK_NGX_VULKAN_DestroyParameters(static_cast<NVSDK_NGX_Parameter*>(sr_params_));
        sr_params_ = nullptr;
    }
    if (capability_params_) {
        NVSDK_NGX_VULKAN_DestroyParameters(static_cast<NVSDK_NGX_Parameter*>(capability_params_));
        capability_params_ = nullptr;
    }
    if (initialized_) {
        NVSDK_NGX_VULKAN_Shutdown1(device_);
        initialized_ = false;
    }
    device_ = VK_NULL_HANDLE;
}

bool NgxDlss::query_feature_support(VkInstance instance, VkPhysicalDevice physical_device,
                                    const std::string& feature_search_path, const std::string& data_path,
                                    uint32_t& out_sr, uint32_t& out_fg, uint32_t& out_rr, std::string* diag) {
    out_sr = out_fg = out_rr = ~0u;
    if (instance == VK_NULL_HANDLE || physical_device == VK_NULL_HANDLE) {
        if (diag)
            *diag = "no Vulkan instance or physical device";
        return false;
    }
    // NGX answers "supported" for an AMD card too (RX 9070 XT on RADV, 2026-12-11): only NVIDIA's cards run it.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device, &props);
    if (props.vendorID != 0x10de) {
        out_sr = out_fg = out_rr = static_cast<uint32_t>(NVSDK_NGX_FeatureSupportResult_AdapterUnsupported);
        return true;
    }
    std::lock_guard<std::mutex> lk(ngx_static_mutex());
    NgxCommonStorage storage;
    storage.setup(feature_search_path, data_path);
    bool any = false;
    std::string why;
    const std::pair<NVSDK_NGX_Feature, uint32_t*> asked[] = {{NVSDK_NGX_Feature_SuperSampling, &out_sr},
                                                              {NVSDK_NGX_Feature_FrameGeneration, &out_fg},
                                                              {NVSDK_NGX_Feature_RayReconstruction, &out_rr}};
    for (const auto& [feature, out] : asked) {
        const NVSDK_NGX_FeatureDiscoveryInfo discovery = storage.make_discovery(feature);
        NVSDK_NGX_FeatureRequirement req{};
        const NVSDK_NGX_Result res =
            NVSDK_NGX_VULKAN_GetFeatureRequirements(instance, physical_device, &discovery, &req);
        if (NVSDK_NGX_SUCCEED(res)) {
            *out = static_cast<uint32_t>(req.FeatureSupported);
            any = true;
        } else {
            why += (why.empty() ? "" : "; ") + std::string("feature ") + std::to_string(int(feature)) + ": " +
                   format_ngx_result(res);
        }
    }
    if (diag)
        *diag = why;
    return any;
}

#else // !HOST_GFX_HAVE_NGX_DLSS

NgxDlss::~NgxDlss() {
    shutdown();
}

bool NgxDlss::available() {
    return false;
}

bool NgxDlss::set_error_locked(std::string msg, std::string* out_error) {
    last_error_ = msg;
    if (out_error)
        *out_error = std::move(msg);
    return false;
}

bool NgxDlss::query_instance_extensions(const std::string& feature_search_path, std::vector<std::string>& out_inst_exts,
                                        const std::string& data_path, bool include_fg, std::string* out_diagnostic,
                                        bool include_rr, bool include_nr) {
    out_inst_exts.clear();
    if (include_nr) {
        NgxDlssNr::required_instance_extensions(out_inst_exts);
        return true;
    }
    if (out_diagnostic)
        *out_diagnostic = "NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)";
    return false;
}

bool NgxDlss::query_required_extensions(VkInstance instance, VkPhysicalDevice physical_device,
                                        const std::string& feature_search_path, std::vector<std::string>& out_inst_exts,
                                        std::vector<std::string>& out_dev_exts, const std::string& data_path,
                                        bool include_fg, std::string* out_diagnostic, bool include_rr,
                                        bool include_nr) {
    out_inst_exts.clear();
    out_dev_exts.clear();
    if (include_nr) {
        NgxDlssNr::required_instance_extensions(out_inst_exts);
        NgxDlssNr::required_device_extensions(out_dev_exts);
        return true;
    }
    if (out_diagnostic)
        *out_diagnostic = "NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)";
    return false;
}

bool NgxDlss::initialize(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                         const std::string& feature_search_path, const std::string& data_path) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_ngx_result_ = 0;
    return set_error_locked("NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)");
}

DlssSrCapabilities NgxDlss::query_sr_capabilities(uint32_t output_w, uint32_t output_h,
                                                  DlssQualityMode quality_mode) const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    DlssSrCapabilities caps{};
    caps.diagnostic = "NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)";
    return caps;
}

DlssFgCapabilities NgxDlss::query_fg_capabilities() const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    DlssFgCapabilities caps{};
    caps.diagnostic = "NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)";
    return caps;
}

DlssRrCapabilities NgxDlss::query_rr_capabilities() const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    DlssRrCapabilities caps{};
    caps.diagnostic = "NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)";
    return caps;
}

bool NgxDlss::query_sr_vram_usage(uint64_t& out_vram_bytes) const {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    out_vram_bytes = 0;
    return false;
}

bool NgxDlss::create_sr_feature(VkCommandBuffer cmd, const DlssSrCreateParams& params) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_ngx_result_ = 0;
    return set_error_locked("NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)");
}

bool NgxDlss::evaluate_sr(VkCommandBuffer cmd, const DlssSrEvalParams& params, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_ngx_result_ = 0;
    return set_error_locked("NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)", out_error);
}

void NgxDlss::destroy_sr_feature() {}

bool NgxDlss::create_fg_handle(VkCommandBuffer, const DlssFgCreateParams&, void*& out_handle, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    out_handle = nullptr;
    last_ngx_result_ = 0;
    return set_error_locked("NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)", out_error);
}

void NgxDlss::release_fg_handle(void*) const {}

bool NgxDlss::evaluate_fg(VkCommandBuffer, void*, const DlssFgEvalParams&, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_ngx_result_ = 0;
    return set_error_locked("NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)", out_error);
}

bool NgxDlss::create_rr_feature(VkCommandBuffer, const DlssRrCreateParams&) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_ngx_result_ = 0;
    return set_error_locked("NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)");
}

bool NgxDlss::evaluate_rr(VkCommandBuffer, const DlssRrEvalParams&, std::string* out_error) {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    last_ngx_result_ = 0;
    return set_error_locked("NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)", out_error);
}

void NgxDlss::destroy_rr_feature() {}

void NgxDlss::shutdown() {
    std::lock_guard<std::mutex> lk(ngx_mutex_);
    if (nr_) {
        nr_->shutdown();
        nr_.reset();
    }
    destroy_classic_descriptor_pool_restore_locked();
    initialized_ = false;
    device_ = VK_NULL_HANDLE;
    capability_params_ = nullptr;
    sr_params_ = nullptr;
    sr_handle_ = nullptr;
    fg_params_ = nullptr;
    rr_params_ = nullptr;
    rr_handle_ = nullptr;
}

bool NgxDlss::query_feature_support(VkInstance, VkPhysicalDevice, const std::string&, const std::string&,
                                    uint32_t& out_sr, uint32_t& out_fg, uint32_t& out_rr, std::string* diag) {
    out_sr = out_fg = out_rr = ~0u;
    if (diag)
        *diag = "NVIDIA NGX DLSS SDK not compiled in (HOST_GFX_HAVE_NGX_DLSS=0)";
    return false;
}

#endif // HOST_GFX_HAVE_NGX_DLSS

} // namespace host::gfx
