#include "gfx/vk_present_timing.h"

#include "os/clock.h"

#include <cstdio>
#include <cstring>
#include <time.h>

namespace host::gfx {

namespace {

constexpr VkPresentStageFlagsEXT kSupportedQueryStages = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT |
                                                         VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT |
                                                         VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT;
constexpr uint32_t kQueueSize = PresentTiming::kQueueCapacity; // presents in flight whose timing the engine keeps
constexpr uint64_t kRecalibrateEvery = 600;                    // presents between calibrations of the engine's clock
constexpr uint64_t kVariableInterval = UINT64_MAX;             // refreshInterval of a variable display
constexpr uint64_t kSettlePresents = 60; // the first reports of a new swapchain can be wrong (16.667 ms on 144 Hz)
constexpr uint64_t kMaxCalibrationDeviationNs = 100'000ull; // 100 us max acceptable calibration deviation

VkPresentStageFlagBitsEXT pick_query_stage(VkPresentStageFlagsEXT mask) noexcept {
    if (mask & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT)
        return VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
    if (mask & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT)
        return VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
    return VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT;
}

bool has_extension(VkPhysicalDevice phys, const char* name) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, v.data());
    for (auto& e : v)
        if (!std::strcmp(e.extensionName, name))
            return true;
    return false;
}

bool has_instance_extension(const char* name) {
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, v.data());
    for (auto& e : v)
        if (!std::strcmp(e.extensionName, name))
            return true;
    return false;
}

// VK_KHR_calibrated_timestamps is needed too; the device enables it whenever it has it (vk_device_create.cpp).
const char* const kDeviceExtensions[] = {VK_EXT_PRESENT_TIMING_EXTENSION_NAME, VK_KHR_PRESENT_ID_2_EXTENSION_NAME};
const char* const kNeededExtensions[] = {VK_EXT_PRESENT_TIMING_EXTENSION_NAME, VK_KHR_PRESENT_ID_2_EXTENSION_NAME,
                                         VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME};

} // namespace

void PresentTiming::add_instance_extensions(std::vector<const char*>& exts) {
    if (has_instance_extension(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME))
        exts.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
}

bool PresentTiming::supported(VkPhysicalDevice phys, VkSurfaceKHR surface) {
    if (!surface || !has_instance_extension(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME))
        return false;
    for (const char* e : kNeededExtensions)
        if (!has_extension(phys, e))
            return false;
    VkPhysicalDevicePresentTimingFeaturesEXT tf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
    VkPhysicalDevicePresentId2FeaturesKHR idf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, &tf};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &idf};
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!tf.presentTiming || !tf.presentAtAbsoluteTime || !idf.presentId2)
        return false;
    VkPresentTimingSurfaceCapabilitiesEXT ptc{VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT};
    VkSurfaceCapabilities2KHR caps{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, &ptc};
    VkPhysicalDeviceSurfaceInfo2KHR si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR, nullptr, surface};
    if (vkGetPhysicalDeviceSurfaceCapabilities2KHR(phys, &si, &caps) != VK_SUCCESS)
        return false;
    return ptc.presentTimingSupported && ptc.presentAtAbsoluteTimeSupported &&
           (ptc.presentStageQueries & kSupportedQueryStages) != 0;
}

void PresentTiming::enable(std::vector<const char*>& device_exts, void*& feature_chain) {
    for (const char* e : kDeviceExtensions)
        device_exts.push_back(e);
    timing_features_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
    timing_features_.presentTiming = VK_TRUE;
    timing_features_.presentAtAbsoluteTime = VK_TRUE;
    timing_features_.pNext = feature_chain;
    id_features_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, &timing_features_};
    id_features_.presentId2 = VK_TRUE;
    feature_chain = &id_features_;
}

bool PresentTiming::query_time_domains() {
    VkSwapchainTimeDomainPropertiesEXT tdp{VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT};
    uint64_t counter = 0;
    if (time_domains_(device_, swapchain_, &tdp, &counter) < 0 || tdp.timeDomainCount == 0)
        return false;
    std::vector<VkTimeDomainKHR> domains(tdp.timeDomainCount);
    std::vector<uint64_t> ids(tdp.timeDomainCount);
    tdp.pTimeDomains = domains.data();
    tdp.pTimeDomainIds = ids.data();
    if (time_domains_(device_, swapchain_, &tdp, &counter) < 0)
        return false;
    // Prefer our host monotonic domain (CLOCK_MONOTONIC_KHR on Linux, QUERY_PERFORMANCE_COUNTER_KHR on Windows: exact
    // zero-offset match with our pacing clock), then PRESENT_STAGE_LOCAL_EXT, then domains[0].
    domain_ = domains[0];
    domain_id_ = ids[0];
    bool have_stage_local = false;
    for (uint32_t i = 0; i < tdp.timeDomainCount; ++i) {
        if (domains[i] == host_domain_) {
            domain_ = domains[i];
            domain_id_ = ids[i];
            break;
        }
        if (!have_stage_local && domains[i] == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT) {
            domain_ = domains[i];
            domain_id_ = ids[i];
            have_stage_local = true;
        }
    }
    time_domains_counter_ = counter;
    return true;
}

bool PresentTiming::attach(VkDevice device, VkSwapchainKHR swapchain, PFN_vkGetCalibratedTimestampsKHR calibrated,
                           VkPresentModeKHR present_mode, VkPresentStageFlagsEXT supported_stages,
                           VkTimeDomainKHR host_domain) {
    device_ = device;
    swapchain_ = VK_NULL_HANDLE;
    host_domain_ = host_domain;
    calibrated_ok_ = false;
    auto get = [&](const char* n) { return vkGetDeviceProcAddr(device, n); };
    set_queue_size_ =
        reinterpret_cast<PFN_vkSetSwapchainPresentTimingQueueSizeEXT>(get("vkSetSwapchainPresentTimingQueueSizeEXT"));
    timing_properties_ =
        reinterpret_cast<PFN_vkGetSwapchainTimingPropertiesEXT>(get("vkGetSwapchainTimingPropertiesEXT"));
    time_domains_ =
        reinterpret_cast<PFN_vkGetSwapchainTimeDomainPropertiesEXT>(get("vkGetSwapchainTimeDomainPropertiesEXT"));
    past_timing_ = reinterpret_cast<PFN_vkGetPastPresentationTimingEXT>(get("vkGetPastPresentationTimingEXT"));
    calibrated_ = calibrated;
    if (!set_queue_size_ || !timing_properties_ || !time_domains_ || !past_timing_ || !calibrated_ ||
        set_queue_size_(device, swapchain, kQueueSize) != VK_SUCCESS)
        return false;
    swapchain_ = swapchain;
    present_mode_ = present_mode;
    query_stage_ = pick_query_stage(supported_stages);
    if (!query_time_domains()) {
        swapchain_ = VK_NULL_HANDLE;
        return false;
    }
    properties_counter_ = UINT64_MAX;
    presents_since_attach_ = 0;
    pending_reports_ = 0;
    calibrate();
    if (!calibrated_ok_) {
        swapchain_ = VK_NULL_HANDLE;
        return false;
    }
    past_.resize(kQueueSize);
    stages_.resize(kQueueSize);
    return true;
}

uint64_t PresentTiming::to_domain_time(VkTimeDomainKHR td, uint64_t mono_ns, int64_t offset_ns) noexcept {
    if (td == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR)
        return mono_ns;
    if (td == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR)
        return os::mono_ns_to_qpc_ticks(mono_ns);
    return uint64_t(int64_t(mono_ns) + offset_ns);
}

uint64_t PresentTiming::to_domain_time(uint64_t mono_ns) const {
    return to_domain_time(domain_, mono_ns, offset_ns_);
}

uint64_t PresentTiming::to_monotonic(VkTimeDomainKHR td, uint64_t engine_time) const {
    if (td == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR)
        return engine_time;
    if (td == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR)
        return os::qpc_ticks_to_mono_ns(engine_time);
    return uint64_t(int64_t(engine_time) - offset_ns_);
}

void PresentTiming::calibrate() {
    presents_since_calibration_ = 0;
    offset_ns_ = 0;
    if (domain_ == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR || domain_ == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR) {
        calibrated_ok_ = true;
        return;
    }
    VkSwapchainCalibratedTimestampInfoEXT sct{VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT};
    sct.swapchain = swapchain_;
    sct.presentStage = query_stage_;
    sct.timeDomainId = domain_id_;
    const VkCalibratedTimestampInfoKHR ci[2] = {
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, &sct, domain_},
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr, host_domain_}};
    uint64_t best_dev = UINT64_MAX;
    int64_t best_off = 0;
    // Retry up to 8 times if OS scheduling preemption inflated the calibration window above 100 us.
    for (int attempt = 0; attempt < 8; ++attempt) {
        uint64_t ts[2] = {}, deviation = 0;
        if (calibrated_(device_, 2, ci, ts, &deviation) != VK_SUCCESS)
            break;
        const uint64_t host_mono_ns =
            (host_domain_ == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR) ? os::qpc_ticks_to_mono_ns(ts[1]) : ts[1];
        if (deviation < best_dev) {
            best_dev = deviation;
            best_off = int64_t(ts[0]) - int64_t(host_mono_ns);
        }
        if (deviation <= kMaxCalibrationDeviationNs)
            break;
    }
    if (best_dev != UINT64_MAX) {
        offset_ns_ = best_off;
        calibrated_ok_ = true;
    } else {
        calibrated_ok_ = false;
    }
}

const void* PresentTiming::chain(uint64_t id, uint64_t not_before_ns, const void* next) {
    ++presents_since_attach_;
    if (++presents_since_calibration_ >= kRecalibrateEvery)
        calibrate();
    chain_id_ = id;
    const bool query = should_query_stage(present_mode_, pending_reports_, kQueueSize);
    const bool pace_target = calibrated_ok_ && present_mode_ != VK_PRESENT_MODE_IMMEDIATE_KHR &&
                             present_mode_ != VK_PRESENT_MODE_MAILBOX_KHR && not_before_ns != 0;
    chain_info_ = {VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT};
    // On fixed-refresh (FRR) displays, snap targetTime to the nearest refresh cycle so a microsecond overshoot
    // doesn't drop a full refresh, except on Mesa (snaps_to_nearest_refresh); on VRR displays leave flags = 0 so
    // scanout triggers at exact targetTime.
    chain_info_.flags = target_flags(pace_target, is_vrr_, nearest_refresh_);
    chain_info_.targetTime = pace_target ? to_domain_time(not_before_ns) : 0;
    chain_info_.timeDomainId = domain_id_;
    chain_info_.presentStageQueries = query ? VkPresentStageFlagsEXT(query_stage_) : 0u;
    chain_info_.targetTimeDomainPresentStage = query_stage_;
    last_queried_ = query;
    if (query)
        ++pending_reports_;
    chain_infos_ = {VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT, next, 1, &chain_info_};
    chain_ids_ = {VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR, &chain_infos_, 1, &chain_id_};
    return &chain_ids_;
}

void PresentTiming::on_present_result(VkResult pr) noexcept {
    if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR && last_queried_) {
        if (pending_reports_ > 0)
            --pending_reports_;
        last_queried_ = false;
    }
}

void PresentTiming::clear_query_for_retry() noexcept {
    chain_info_.presentStageQueries = 0;
    last_queried_ = false;
}

void PresentTiming::drain(const std::function<void(uint64_t, uint64_t)>& shown,
                          const std::function<void(DisplayTiming)>& display) {
    if (!attached())
        return;
    for (size_t i = 0; i < past_.size(); ++i) {
        stages_[i] = {};
        past_[i] = {VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT};
        past_[i].presentStageCount = 1;
        past_[i].pPresentStages = &stages_[i];
    }
    VkPastPresentationTimingInfoEXT pi{VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT};
    pi.swapchain = swapchain_;
    VkPastPresentationTimingPropertiesEXT pp{VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT};
    pp.presentationTimingCount = uint32_t(past_.size());
    pp.pPresentationTimings = past_.data();
    if (past_timing_(device_, &pi, &pp) < 0)
        return;
    if (pp.presentationTimingCount >= pending_reports_)
        pending_reports_ = 0;
    else
        pending_reports_ -= pp.presentationTimingCount;
    for (uint32_t i = 0; i < pp.presentationTimingCount; ++i)
        if (past_[i].reportComplete && stages_[i].stage == query_stage_ && stages_[i].time != 0)
            shown(past_[i].presentId, to_monotonic(past_[i].timeDomain, stages_[i].time));
    if (pp.timeDomainsCounter != time_domains_counter_) {
        if (query_time_domains())
            calibrate();
    }
    if (presents_since_attach_ >= kSettlePresents && pp.timingPropertiesCounter != properties_counter_) {
        VkSwapchainTimingPropertiesEXT tp{VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT};
        uint64_t counter = 0;
        if (timing_properties_(device_, swapchain_, &tp, &counter) == VK_SUCCESS && tp.refreshDuration != 0) {
            properties_counter_ = counter;
            is_vrr_ = (tp.refreshInterval == kVariableInterval);
            display({tp.refreshDuration, is_vrr_});
        }
    }
}

} // namespace host::gfx
