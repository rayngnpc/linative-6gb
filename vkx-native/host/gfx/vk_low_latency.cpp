#include "gfx/vk_low_latency.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "diag/diag.h"

namespace host::gfx {

namespace {

bool has_cstr_ext(const std::vector<const char*>& exts, const char* name) noexcept {
    for (const char* e : exts)
        if (e && std::strcmp(e, name) == 0)
            return true;
    return false;
}

const char* low_latency_mode_name(LowLatencyMode mode) noexcept {
    switch (mode) {
    case LowLatencyMode::Off:
        return "off";
    case LowLatencyMode::On:
        return "on";
    case LowLatencyMode::Boost:
        return "boost";
    }
    return "unknown";
}

uint32_t device_ext_spec_version(VkPhysicalDevice phys, const char* name) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, v.data());
    for (const auto& e : v)
        if (std::strcmp(e.extensionName, name) == 0)
            return e.specVersion ? e.specVersion : 1u;
    return 0;
}

} // namespace

bool LowLatencyNv::enable_device(VkPhysicalDevice phys, LowLatencyMode mode, std::vector<const char*>& device_exts,
                                 void*& features_pnext, bool present_id2_enabled) {
    present_id_khr_enabled_ = false;
    unavailable_logged_ = false;
    if (mode == LowLatencyMode::Off)
        return false;
    // Reflex is NVIDIA's: another card is not asked, so it gets no gpu.reflex_unavailable warning.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    if (props.vendorID != 0x10de)
        return false;
    // Require specVersion >= 2 (v1 had broken sleep-semaphore / marker semantics on NVIDIA drivers) and present_id(2).
    const uint32_t ll2_ver = device_ext_spec_version(phys, VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
    if (ll2_ver < 2u) {
        unavailable_logged_ = true;
        DIAG(gpu_reflex_unavailable, "reason=missing_low_latency2 mode=%s spec_ver=%u", low_latency_mode_name(mode),
             ll2_ver);
        return false;
    }
    const bool has_pid1 = device_ext_spec_version(phys, VK_KHR_PRESENT_ID_EXTENSION_NAME) != 0;
    const bool has_pid2 = device_ext_spec_version(phys, VK_KHR_PRESENT_ID_2_EXTENSION_NAME) != 0;
    if (!present_id2_enabled && !has_pid1) {
        unavailable_logged_ = true;
        DIAG(gpu_reflex_unavailable, "reason=missing_present_id mode=%s", low_latency_mode_name(mode));
        return false;
    }
    if (!present_id2_enabled) {
        VkPhysicalDevicePresentIdFeaturesKHR q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q};
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        if (q.presentId != VK_TRUE) {
            unavailable_logged_ = true;
            DIAG(gpu_reflex_unavailable, "reason=missing_present_id_feature mode=%s", low_latency_mode_name(mode));
            return false;
        }
        present_id_feat_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
        present_id_feat_.presentId = VK_TRUE;
        present_id_feat_.pNext = features_pnext;
        features_pnext = &present_id_feat_;
        if (!has_cstr_ext(device_exts, VK_KHR_PRESENT_ID_EXTENSION_NAME))
            device_exts.push_back(VK_KHR_PRESENT_ID_EXTENSION_NAME);
        present_id_khr_enabled_ = true;
    } else if (!has_pid2 && !has_pid1) {
        unavailable_logged_ = true;
        DIAG(gpu_reflex_unavailable, "reason=missing_present_id mode=%s", low_latency_mode_name(mode));
        return false;
    }
    if (!has_cstr_ext(device_exts, VK_NV_LOW_LATENCY_2_EXTENSION_NAME))
        device_exts.push_back(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
    return true;
}

bool LowLatencyNv::enable_device(VkPhysicalDevice phys, LowLatencyMode mode, std::vector<const char*>& device_exts) {
    if (mode == LowLatencyMode::Off)
        return false;
    const uint32_t ll2_ver = device_ext_spec_version(phys, VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
    if (ll2_ver < 2u) {
        DIAG(gpu_reflex_unavailable, "reason=missing_low_latency2 mode=%s spec_ver=%u", low_latency_mode_name(mode),
             ll2_ver);
        return false;
    }
    if (device_ext_spec_version(phys, VK_KHR_PRESENT_ID_EXTENSION_NAME) == 0 &&
        device_ext_spec_version(phys, VK_KHR_PRESENT_ID_2_EXTENSION_NAME) == 0) {
        DIAG(gpu_reflex_unavailable, "reason=missing_present_id mode=%s", low_latency_mode_name(mode));
        return false;
    }
    if (!has_cstr_ext(device_exts, VK_NV_LOW_LATENCY_2_EXTENSION_NAME))
        device_exts.push_back(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
    return true;
}

void LowLatencyNv::init(VkDevice device, LowLatencyMode mode, bool ext_enabled) {
    device_ = device;
    if (mode == LowLatencyMode::Off) {
        unavailable_logged_ = false;
        init_with_ops({}, LowLatencyMode::Off, false);
        return;
    }
    if (!ext_enabled || device == VK_NULL_HANDLE) {
        if (!unavailable_logged_) {
            unavailable_logged_ = true;
            DIAG(gpu_reflex_unavailable, "reason=%s mode=%s", !ext_enabled ? "ext_not_enabled" : "null_device",
                 low_latency_mode_name(mode));
        }
        init_with_ops({}, LowLatencyMode::Off, false);
        return;
    }
    pfn_set_sleep_mode_ =
        reinterpret_cast<PFN_vkSetLatencySleepModeNV>(vkGetDeviceProcAddr(device, "vkSetLatencySleepModeNV"));
    pfn_latency_sleep_ = reinterpret_cast<PFN_vkLatencySleepNV>(vkGetDeviceProcAddr(device, "vkLatencySleepNV"));
    pfn_set_marker_ = reinterpret_cast<PFN_vkSetLatencyMarkerNV>(vkGetDeviceProcAddr(device, "vkSetLatencyMarkerNV"));
    pfn_get_timings_ =
        reinterpret_cast<PFN_vkGetLatencyTimingsNV>(vkGetDeviceProcAddr(device, "vkGetLatencyTimingsNV"));
    if (!pfn_set_sleep_mode_ || !pfn_latency_sleep_ || !pfn_set_marker_) {
        if (!unavailable_logged_) {
            unavailable_logged_ = true;
            DIAG(gpu_reflex_unavailable, "reason=missing_device_procs mode=%s", low_latency_mode_name(mode));
        }
        init_with_ops({}, LowLatencyMode::Off, false);
        return;
    }

    LowLatencyOps ops{};
    ops.user = this;
    ops.set_sleep_mode = [](void* u, VkSwapchainKHR sc, const VkLatencySleepModeInfoNV* info) -> VkResult {
        auto* self = static_cast<LowLatencyNv*>(u);
        return self->pfn_set_sleep_mode_(self->device_, sc, info);
    };
    ops.latency_sleep = [](void* u, VkSwapchainKHR sc, const VkLatencySleepInfoNV* info) -> VkResult {
        auto* self = static_cast<LowLatencyNv*>(u);
        return self->pfn_latency_sleep_(self->device_, sc, info);
    };
    ops.wait_sleep_semaphore = [](void* u, VkSemaphore sem, uint64_t val, uint64_t timeout_ns) -> VkResult {
        auto* self = static_cast<LowLatencyNv*>(u);
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &sem;
        wi.pValues = &val;
        return vkWaitSemaphores(self->device_, &wi, timeout_ns);
    };
    ops.set_marker = [](void* u, VkSwapchainKHR sc, const VkSetLatencyMarkerInfoNV* info) {
        auto* self = static_cast<LowLatencyNv*>(u);
        self->pfn_set_marker_(self->device_, sc, info);
    };
    ops.get_timings = [](void* u, VkSwapchainKHR sc, VkGetLatencyMarkerInfoNV* info) {
        auto* self = static_cast<LowLatencyNv*>(u);
        if (self->pfn_get_timings_)
            self->pfn_get_timings_(self->device_, sc, info);
    };
    ops.create_timeline_semaphore = [](void* u, VkSemaphore* out) -> VkResult {
        auto* self = static_cast<LowLatencyNv*>(u);
        VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        tci.initialValue = 0;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &tci};
        return vkCreateSemaphore(self->device_, &sci, nullptr, out);
    };
    ops.destroy_semaphore = [](void* u, VkSemaphore sem) {
        auto* self = static_cast<LowLatencyNv*>(u);
        vkDestroySemaphore(self->device_, sem, nullptr);
    };
    init_with_ops(ops, mode, true);
}

void LowLatencyNv::init_with_ops(LowLatencyOps ops, LowLatencyMode mode, bool ext_enabled) {
    std::unique_lock<std::mutex> lk(mu_);
    // Clean up any prior live sleep semaphore before re-initializing (waiting for any in-flight sleep wait first).
    swapchain_ = VK_NULL_HANDLE;
    active_.store(false, std::memory_order_release);
    enabled_.store(false, std::memory_order_release);
    sleep_cv_.wait(lk, [&] { return sleep_waiters_ == 0; });
    if (sleep_semaphore_ != VK_NULL_HANDLE && ops_.destroy_semaphore)
        ops_.destroy_semaphore(ops_.user, sleep_semaphore_);
    sleep_semaphore_ = VK_NULL_HANDLE;

    ops_ = ops;
    mode_ = mode;
    bool enable = ext_enabled && (mode != LowLatencyMode::Off) && ops_.set_sleep_mode && ops_.latency_sleep &&
                  ops_.set_marker && ops_.create_timeline_semaphore;
    sleep_value_ = 0;
    min_interval_us_ = 0;
    next_present_id_ = 1;
    last_presented_id_ = 0;
    last_submitted_id_.store(0, std::memory_order_release);
    clamp_warned_.store(false, std::memory_order_release);
    pending_sim_id_ = 0;
    sim_ended_ = false;
    game_markers_active_.store(false, std::memory_order_release);
    game_id_base_ = 0;
    max_seen_game_frame_id_ = ~0ull;
    last_game_sleep_frame_id_ = ~0ull;
    active_game_sim_id_ = 0;
    sim_open_id_ = 0;
    last_input_sampled_id_ = 0;
    active_game_render_id_ = 0;
    render_open_id_ = 0;
    last_game_render_marked_id_ = 0;
    closed_game_ids_.clear();
    for (auto& e : game_frame_map_)
        e = {};
    game_frame_map_cursor_ = 0;
    if (enable) {
        if (ops_.create_timeline_semaphore(ops_.user, &sleep_semaphore_) != VK_SUCCESS ||
            sleep_semaphore_ == VK_NULL_HANDLE) {
            enable = false;
            sleep_semaphore_ = VK_NULL_HANDLE;
            unavailable_logged_ = true;
            DIAG(gpu_reflex_unavailable, "reason=sleep_semaphore_failed mode=%s", low_latency_mode_name(mode));
        } else {
            unavailable_logged_ = false;
        }
    } else if (mode != LowLatencyMode::Off && !unavailable_logged_) {
        unavailable_logged_ = true;
        DIAG(gpu_reflex_unavailable, "reason=%s mode=%s", !ext_enabled ? "ext_not_enabled" : "missing_ops",
             low_latency_mode_name(mode));
    }
    capable_.store(enable, std::memory_order_release);
    deferred_.store(false, std::memory_order_release);
    if (enable) {
        if (const char* d = std::getenv("GFX_LOW_LATENCY_DEFER_S")) {
            defer_s_ = std::strtod(d, nullptr);
            if (defer_s_ > 0.0) {
                deferred_.store(true, std::memory_order_release);
                enable = false;
                std::fprintf(stderr, "[gfx] reflex: deferred, dormant until %.1f s\n", defer_s_);
            }
        }
    }
    enabled_.store(enable, std::memory_order_release);
}

void LowLatencyNv::poll_deferred_enable(uint64_t now_us) {
    if (!deferred_.load(std::memory_order_acquire) || double(now_us) * 1e-6 < defer_s_)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!deferred_.load(std::memory_order_relaxed))
        return;
    deferred_.store(false, std::memory_order_release);
    // Start from a clean marker state, as a swapchain attach does.
    pending_sim_id_ = 0;
    sim_ended_ = false;
    sim_open_id_ = 0;
    render_open_id_ = 0;
    closed_game_ids_.clear();
    enabled_.store(true, std::memory_order_release);
    const bool ok = swapchain_ != VK_NULL_HANDLE && apply_sleep_mode_locked(min_interval_us_);
    active_.store(ok, std::memory_order_release);
    std::fprintf(stderr, "[gfx] reflex: enabled at %.2f s (sleep mode %s, min interval %u us)\n", double(now_us) * 1e-6,
                 ok ? "applied" : "FAILED", min_interval_us_);
}

void LowLatencyNv::shutdown() {
    std::unique_lock<std::mutex> lk(mu_);
    swapchain_ = VK_NULL_HANDLE;
    active_.store(false, std::memory_order_release);
    enabled_.store(false, std::memory_order_release);
    // Never destroy sleep_semaphore_ while another thread is still inside ops_.wait_sleep_semaphore()
    // (VUID-vkDestroySemaphore-semaphore-05149).
    sleep_cv_.wait(lk, [&] { return sleep_waiters_ == 0; });
    if (sleep_semaphore_ != VK_NULL_HANDLE && ops_.destroy_semaphore)
        ops_.destroy_semaphore(ops_.user, sleep_semaphore_);
    sleep_semaphore_ = VK_NULL_HANDLE;
    last_presented_id_ = 0;
    last_submitted_id_.store(0, std::memory_order_release);
    clamp_warned_.store(false, std::memory_order_release);
    pending_sim_id_ = 0;
    sim_ended_ = false;
    game_markers_active_.store(false, std::memory_order_release);
    game_id_base_ = 0;
    max_seen_game_frame_id_ = ~0ull;
    last_game_sleep_frame_id_ = ~0ull;
    active_game_sim_id_ = 0;
    sim_open_id_ = 0;
    last_input_sampled_id_ = 0;
    active_game_render_id_ = 0;
    render_open_id_ = 0;
    last_game_render_marked_id_ = 0;
    closed_game_ids_.clear();
    for (auto& e : game_frame_map_)
        e = {};
    game_frame_map_cursor_ = 0;
}

const void* LowLatencyNv::chain_swapchain_create(VkSwapchainLatencyCreateInfoNV& storage,
                                                 const void* next) const noexcept {
    if (!capable_.load(std::memory_order_acquire)) // DIAGNOSTIC (perf-frametime): was enabled_
        return next;
    storage = {VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV};
    storage.pNext = next;
    storage.latencyModeEnable = VK_TRUE;
    return &storage;
}

bool LowLatencyNv::apply_sleep_mode_locked(uint32_t min_interval_us) {
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE)
        return false;
    VkLatencySleepModeInfoNV info{VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV};
    info.lowLatencyMode = VK_TRUE;
    info.lowLatencyBoost = (mode_ == LowLatencyMode::Boost) ? VK_TRUE : VK_FALSE;
    info.minimumIntervalUs = min_interval_us;
    if (ops_.set_sleep_mode(ops_.user, swapchain_, &info) == VK_SUCCESS) {
        min_interval_us_ = min_interval_us;
        return true;
    }
    return false;
}

void LowLatencyNv::attach_swapchain(VkSwapchainKHR swapchain, uint32_t min_interval_us) {
    std::lock_guard<std::mutex> lk(mu_);
    const VkSwapchainKHR prev = swapchain_;
    swapchain_ = swapchain;
    if (swapchain != prev) {
        // Clear any markers opened on the retired swapchain so the new swapchain never sees orphan END markers.
        pending_sim_id_ = 0;
        sim_ended_ = false;
        sim_open_id_ = 0;
        render_open_id_ = 0;
        closed_game_ids_.clear();
    }
    bool ok = false;
    if (enabled_.load(std::memory_order_relaxed) && swapchain_ != VK_NULL_HANDLE) {
        // Preserve active frame-rate cap across swapchain recreation when caller passes 0.
        const uint32_t eff_min_us = min_interval_us != 0 ? min_interval_us : min_interval_us_;
        ok = apply_sleep_mode_locked(eff_min_us);
        if (!ok) {
            swapchain_ = VK_NULL_HANDLE;
            DIAG(gpu_reflex_unavailable, "reason=set_sleep_mode_failed mode=%s", low_latency_mode_name(mode_));
        }
    }
    active_.store(ok, std::memory_order_release);
}

void LowLatencyNv::detach_swapchain() {
    std::lock_guard<std::mutex> lk(mu_);
    swapchain_ = VK_NULL_HANDLE;
    pending_sim_id_ = 0;
    sim_ended_ = false;
    sim_open_id_ = 0;
    render_open_id_ = 0;
    closed_game_ids_.clear();
    active_.store(false, std::memory_order_release);
}

void LowLatencyNv::mark_locked(uint64_t present_id, VkLatencyMarkerNV marker) {
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE || present_id == 0)
        return;
    VkSetLatencyMarkerInfoNV info{VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV};
    info.presentID = present_id;
    info.marker = marker;
    ops_.set_marker(ops_.user, swapchain_, &info);
    markers_.fetch_add(1, std::memory_order_relaxed);
}

uint64_t LowLatencyNv::resolve_game_frame_id_locked(uint64_t game_frame_id, bool create_if_missing) {
    GameFrameIdEntry* existing = nullptr;
    for (auto& e : game_frame_map_) {
        if (e.present_id != 0 && e.game_frame_id == game_frame_id) {
            existing = &e;
            break;
        }
    }
    if (existing) {
        if (!create_if_missing || existing->present_id > last_presented_id_ || existing->present_id == sim_open_id_ ||
            existing->present_id == render_open_id_)
            return existing->present_id;
    }
    if (!create_if_missing)
        return 0;
    uint64_t id = game_id_base_ + game_frame_id + 1;
    const uint64_t floor_id = std::max(next_present_id_, last_presented_id_ + 1);
    if (id < floor_id) {
        game_id_base_ = (floor_id > game_frame_id + 1) ? (floor_id - game_frame_id - 1) : 0;
        id = game_id_base_ + game_frame_id + 1;
    }
    if (id >= next_present_id_)
        next_present_id_ = id + 1;
    if (max_seen_game_frame_id_ == ~0ull || game_frame_id > max_seen_game_frame_id_)
        max_seen_game_frame_id_ = game_frame_id;
    if (existing) {
        *existing = {game_frame_id, id, false};
    } else {
        game_frame_map_[game_frame_map_cursor_ % kGameFrameMapSize] = {game_frame_id, id, false};
        ++game_frame_map_cursor_;
    }
    return id;
}

void LowLatencyNv::mark_game_frame_render_locked(uint64_t present_id) noexcept {
    for (auto& e : game_frame_map_) {
        if (e.present_id == present_id) {
            e.render_marked = true;
            return;
        }
    }
}

bool LowLatencyNv::was_game_frame_render_marked_locked(uint64_t present_id) const noexcept {
    if (present_id == active_game_render_id_ || present_id == last_game_render_marked_id_)
        return true;
    for (const auto& e : game_frame_map_) {
        if (e.present_id == present_id)
            return e.render_marked;
    }
    return false;
}

void LowLatencyNv::push_closed_game_id_locked(uint64_t present_id) {
    if (present_id == 0 || present_id <= last_presented_id_)
        return;
    if (!closed_game_ids_.empty() && closed_game_ids_.back() == present_id)
        return;
    while (closed_game_ids_.size() >= kMaxClosedGameIds)
        closed_game_ids_.pop_front();
    closed_game_ids_.push_back(present_id);
}

void LowLatencyNv::prune_closed_game_ids_locked() noexcept {
    while (!closed_game_ids_.empty() && closed_game_ids_.front() <= last_presented_id_)
        closed_game_ids_.pop_front();
}

uint64_t LowLatencyNv::on_frame_origin(uint32_t min_interval_us) {
    VkSemaphore wait_sem = VK_NULL_HANDLE;
    uint64_t wait_val = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE ||
            sleep_semaphore_ == VK_NULL_HANDLE)
            return 0;
        if (min_interval_us != min_interval_us_)
            (void)apply_sleep_mode_locked(min_interval_us);
        const uint64_t next_val = sleep_value_ + 1;
        VkLatencySleepInfoNV sleep_info{VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV};
        sleep_info.signalSemaphore = sleep_semaphore_;
        sleep_info.value = next_val;
        if (ops_.latency_sleep(ops_.user, swapchain_, &sleep_info) == VK_SUCCESS) {
            sleeps_.fetch_add(1, std::memory_order_relaxed);
            sleep_value_ = next_val;
            wait_sem = sleep_semaphore_;
            wait_val = next_val;
            if (ops_.wait_sleep_semaphore)
                ++sleep_waiters_;
        }
    }
    // Wait outside mu_ so present/submit threads are never blocked by Reflex sleep.
    if (wait_sem != VK_NULL_HANDLE && ops_.wait_sleep_semaphore) {
        ops_.wait_sleep_semaphore(ops_.user, wait_sem, wait_val, kSleepWaitTimeoutNs);
        std::lock_guard<std::mutex> lk(mu_);
        if (--sleep_waiters_ == 0)
            sleep_cv_.notify_all();
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE)
        return 0;
    if (pending_sim_id_ != 0 && !sim_ended_)
        mark_locked(pending_sim_id_, VK_LATENCY_MARKER_SIMULATION_END_NV);
    const uint64_t id = next_present_id_++;
    pending_sim_id_ = id;
    sim_ended_ = false;
    mark_locked(id, VK_LATENCY_MARKER_SIMULATION_START_NV);
    mark_locked(id, VK_LATENCY_MARKER_INPUT_SAMPLE_NV);
    return id;
}

bool LowLatencyNv::on_game_pace_wait(uint64_t game_frame_id, uint32_t min_interval_us) {
    if (game_frame_id == ~0ull || !active_.load(std::memory_order_acquire))
        return false;
    VkSemaphore wait_sem = VK_NULL_HANDLE;
    uint64_t wait_val = 0;
    bool slept = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE ||
            sleep_semaphore_ == VK_NULL_HANDLE)
            return false;
        if (!game_markers_active_.load(std::memory_order_relaxed)) {
            game_id_base_ = next_present_id_;
            game_markers_active_.store(true, std::memory_order_release);
        }
        // Call vkLatencySleepNV at most once per game_frame_id (VK_NV_low_latency2: once between presents).
        if (last_game_sleep_frame_id_ == game_frame_id)
            return true;
        last_game_sleep_frame_id_ = game_frame_id;
        if (min_interval_us != min_interval_us_)
            (void)apply_sleep_mode_locked(min_interval_us);
        const uint64_t next_val = sleep_value_ + 1;
        VkLatencySleepInfoNV sleep_info{VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV};
        sleep_info.signalSemaphore = sleep_semaphore_;
        sleep_info.value = next_val;
        if (ops_.latency_sleep(ops_.user, swapchain_, &sleep_info) == VK_SUCCESS) {
            sleeps_.fetch_add(1, std::memory_order_relaxed);
            sleep_value_ = next_val;
            wait_sem = sleep_semaphore_;
            wait_val = next_val;
            slept = true;
            if (ops_.wait_sleep_semaphore)
                ++sleep_waiters_;
        }
    }
    if (wait_sem != VK_NULL_HANDLE && ops_.wait_sleep_semaphore) {
        ops_.wait_sleep_semaphore(ops_.user, wait_sem, wait_val, kSleepWaitTimeoutNs);
        std::lock_guard<std::mutex> lk(mu_);
        if (--sleep_waiters_ == 0)
            sleep_cv_.notify_all();
    }
    return slept;
}

void LowLatencyNv::on_game_sim_start(uint64_t game_frame_id) {
    if (game_frame_id == ~0ull || !active_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE)
        return;
    if (!game_markers_active_.load(std::memory_order_relaxed)) {
        game_id_base_ = next_present_id_;
        game_markers_active_.store(true, std::memory_order_release);
    }
    const uint64_t id = resolve_game_frame_id_locked(game_frame_id, /*create_if_missing=*/true);
    if (sim_open_id_ != 0 && sim_open_id_ != id)
        mark_locked(sim_open_id_, VK_LATENCY_MARKER_SIMULATION_END_NV);
    if (sim_open_id_ == id)
        return; // deduplicate duplicate SIMULATION_START for the same frame
    active_game_sim_id_ = id;
    sim_open_id_ = id;
    mark_locked(id, VK_LATENCY_MARKER_SIMULATION_START_NV);
}

void LowLatencyNv::on_game_input_sample() {
    if (!active_.load(std::memory_order_acquire) || !game_markers_active_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE || active_game_sim_id_ == 0)
        return;
    if (last_input_sampled_id_ == active_game_sim_id_)
        return; // stamp once per simulation frame
    last_input_sampled_id_ = active_game_sim_id_;
    mark_locked(active_game_sim_id_, VK_LATENCY_MARKER_INPUT_SAMPLE_NV);
}

void LowLatencyNv::on_game_sim_end(uint64_t game_frame_id) {
    if (game_frame_id == ~0ull || !active_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE ||
        !game_markers_active_.load(std::memory_order_relaxed))
        return;
    const uint64_t id = resolve_game_frame_id_locked(game_frame_id, /*create_if_missing=*/false);
    if (id == 0 || sim_open_id_ != id)
        return; // strict pairing: never emit orphan or duplicate SIMULATION_END
    sim_open_id_ = 0;
    mark_locked(id, VK_LATENCY_MARKER_SIMULATION_END_NV);
}

void LowLatencyNv::on_game_render_begin(uint64_t game_frame_id) {
    if (game_frame_id == ~0ull || !active_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE)
        return;
    if (!game_markers_active_.load(std::memory_order_relaxed)) {
        game_id_base_ = next_present_id_;
        game_markers_active_.store(true, std::memory_order_release);
    }
    const uint64_t id = resolve_game_frame_id_locked(game_frame_id, /*create_if_missing=*/true);
    if (render_open_id_ != 0 && render_open_id_ != id) {
        mark_locked(render_open_id_, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
        push_closed_game_id_locked(render_open_id_);
    }
    if (render_open_id_ == id)
        return;
    active_game_render_id_ = id;
    render_open_id_ = id;
    last_game_render_marked_id_ = id;
    mark_game_frame_render_locked(id);
    mark_locked(id, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
}

void LowLatencyNv::on_game_render_end(uint64_t game_frame_id) {
    if (game_frame_id == ~0ull || !active_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE ||
        !game_markers_active_.load(std::memory_order_relaxed))
        return;
    const uint64_t id = resolve_game_frame_id_locked(game_frame_id, /*create_if_missing=*/false);
    if (id == 0 || render_open_id_ != id)
        return; // strict pairing: never emit orphan or duplicate RENDERSUBMIT_END
    render_open_id_ = 0;
    mark_locked(id, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
    push_closed_game_id_locked(id);
}

uint64_t LowLatencyNv::reserve_render_submit_id(bool& needs_markers) {
    needs_markers = false;
    if (!active_.load(std::memory_order_acquire))
        return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE)
        return 0;
    if (game_markers_active_.load(std::memory_order_relaxed)) {
        prune_closed_game_ids_locked();
        if (!closed_game_ids_.empty())
            return closed_game_ids_.front();
        if (render_open_id_ != 0)
            return render_open_id_;
        if (active_game_render_id_ > last_presented_id_)
            return active_game_render_id_;
        return 0;
    }
    if (pending_sim_id_ == 0) {
        pending_sim_id_ = next_present_id_++;
        sim_ended_ = true; // no SIMULATION_START was stamped for this frame
    } else if (!sim_ended_) {
        mark_locked(pending_sim_id_, VK_LATENCY_MARKER_SIMULATION_END_NV);
        sim_ended_ = true;
    }
    needs_markers = true;
    return pending_sim_id_;
}

uint64_t LowLatencyNv::begin_render_submit() {
    bool needs_markers = false;
    const uint64_t id = reserve_render_submit_id(needs_markers);
    if (id && needs_markers)
        mark(id, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
    return id;
}

void LowLatencyNv::attach_submit_hook(memory::Submitter::SubmitHook& hook) {
    if (!active_.load(std::memory_order_acquire))
        return;
    bool needs_markers = false;
    const uint64_t pre_ll_id = reserve_render_submit_id(needs_markers);
    if (!pre_ll_id)
        return;
    hook.begin = [](void* ctx, uint64_t pre_id, bool mark_submit, uint64_t& shared_marked_id,
                    VkLatencySubmissionPresentIdNV& storage, const void*& pnext) -> uint64_t {
        auto* ll = static_cast<LowLatencyNv*>(ctx);
        pnext = ll->chain_submission_id(storage, pre_id, pnext);
        if (!mark_submit || shared_marked_id == pre_id)
            return 0;
        ll->mark(pre_id, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
        shared_marked_id = pre_id;
        return pre_id; // ownership carried to hook.end even if game markers activate mid-submit
    };
    hook.end = [](void* ctx, uint64_t id) {
        static_cast<LowLatencyNv*>(ctx)->mark(id, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
    };
    hook.ctx = this;
    hook.pre_id = pre_ll_id;
    hook.mark_submit = needs_markers;
}

void LowLatencyNv::end_render_submit(uint64_t present_id) {
    if (!present_id || !active_.load(std::memory_order_acquire))
        return;
    if (game_markers_active_.load(std::memory_order_acquire))
        return; // render-thread phase 4 emits RENDERSUBMIT_END once per frame
    std::lock_guard<std::mutex> lk(mu_);
    mark_locked(present_id, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
}

uint64_t LowLatencyNv::begin_present_frame(uint64_t game_frame_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE)
        return 0;
    presents_attached_.fetch_add(1, std::memory_order_relaxed);
    uint64_t id = 0;
    bool menu_fallback = false;
    if (game_markers_active_.load(std::memory_order_relaxed)) {
        prune_closed_game_ids_locked();
        if (game_frame_id != ~0ull) {
            id = resolve_game_frame_id_locked(game_frame_id, /*create_if_missing=*/true);
            while (!closed_game_ids_.empty() && closed_game_ids_.front() <= id)
                closed_game_ids_.pop_front();
        } else if (!closed_game_ids_.empty()) {
            id = closed_game_ids_.front();
            closed_game_ids_.pop_front();
        } else if (render_open_id_ > last_presented_id_) {
            // PresentX arrived slightly ahead of on_game_render_end for the currently open render frame.
            id = render_open_id_;
        } else if (pending_sim_id_ > last_presented_id_) {
            // Preserve a fallback ID reserved before game-thread markers activated.
            id = pending_sim_id_;
            const bool need_sim_end = !sim_ended_;
            pending_sim_id_ = 0;
            sim_ended_ = false;
            if (need_sim_end)
                mark_locked(id, VK_LATENCY_MARKER_SIMULATION_END_NV);
        } else {
            // Non-game (menu / loading) present with no open or closed game frame awaiting presentation:
            // allocate a fresh strictly increasing ID and raise game_id_base_ below so subsequent game frames
            // never collide with or permanently drift from presented IDs.
            id = std::max(next_present_id_, last_presented_id_ + 1);
            menu_fallback = true;
        }
    } else if (pending_sim_id_ != 0) {
        id = pending_sim_id_;
        const bool need_sim_end = !sim_ended_;
        pending_sim_id_ = 0;
        sim_ended_ = false;
        if (need_sim_end)
            mark_locked(id, VK_LATENCY_MARKER_SIMULATION_END_NV);
    } else {
        sim_ended_ = false;
        id = next_present_id_++;
    }
    // VkPresentIdKHR (VUID-VkPresentIdKHR-presentIds-04999) and VkPresentId2KHR (VUID-VkPresentId2KHR-presentIds-10819)
    // require every non-zero presentId to be strictly greater than all previously submitted presentIds on the
    // swapchain.
    if (id <= last_presented_id_)
        id = std::max(next_present_id_, last_presented_id_ + 1);
    last_presented_id_ = id;
    if (id >= next_present_id_)
        next_present_id_ = id + 1;
    if (menu_fallback) {
        const uint64_t next_game_f = (max_seen_game_frame_id_ == ~0ull) ? 0ull : (max_seen_game_frame_id_ + 1ull);
        const uint64_t need_base =
            (next_present_id_ > next_game_f + 1ull) ? (next_present_id_ - next_game_f - 1ull) : 0ull;
        if (need_base > game_id_base_)
            game_id_base_ = need_base;
    }
    return id;
}

bool LowLatencyNv::begin_present_submit(uint64_t present_id, bool out_of_band) {
    if (!present_id || !active_.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE)
        return false;
    if (out_of_band) {
        mark_locked(present_id, VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV);
        return true;
    }
    // When game-thread markers already bracketed this frame's render submission (grcDevice_BeginFrame / EndFrame),
    // do not clobber renderStartTimeUs/renderEndTimeUs with the trailing present blit submission.
    if (game_markers_active_.load(std::memory_order_relaxed) && was_game_frame_render_marked_locked(present_id))
        return false;
    mark_locked(present_id, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
    return true;
}

void LowLatencyNv::end_present_submit(uint64_t present_id, bool out_of_band) {
    if (!present_id || !active_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lk(mu_);
    mark_locked(present_id, out_of_band ? VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV
                                        : VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
}

const void* LowLatencyNv::chain_submission_id(VkLatencySubmissionPresentIdNV& storage, uint64_t present_id,
                                              const void* next) const noexcept {
    if (!enabled_.load(std::memory_order_acquire) || present_id == 0)
        return next;
    // VK_NV_low_latency2 revision 3 requires non-zero VkLatencySubmissionPresentIdNV::presentID to be monotonically
    // non-decreasing on the same queue; clamp upward if a pipelined render batch already tagged a newer frame.
    uint64_t prev = last_submitted_id_.load(std::memory_order_acquire);
    uint64_t eff = present_id;
    for (;;) {
        if (eff < prev) {
            if (!clamp_warned_.exchange(true, std::memory_order_relaxed)) {
                DIAG(gpu_degraded, "type=reflex_submission_id_clamped requested=%llu clamped_to=%llu",
                     static_cast<unsigned long long>(present_id), static_cast<unsigned long long>(prev));
            }
            eff = prev;
            break;
        }
        if (eff == prev ||
            last_submitted_id_.compare_exchange_weak(prev, eff, std::memory_order_acq_rel, std::memory_order_acquire))
            break;
    }
    storage = {VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV};
    storage.pNext = next;
    storage.presentID = eff;
    return &storage;
}

void LowLatencyNv::mark(uint64_t present_id, VkLatencyMarkerNV marker) {
    std::lock_guard<std::mutex> lk(mu_);
    mark_locked(present_id, marker);
}

LowLatencyTimingSummary LowLatencyNv::latest_timing() {
    LowLatencyTimingSummary out{};
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || swapchain_ == VK_NULL_HANDLE || !ops_.get_timings)
        return out;
    // VK_NV_low_latency2 reports up to 64 frames; use a fixed stack buffer (zero heap allocation per query).
    constexpr uint32_t kMaxReports = 64;
    VkLatencyTimingsFrameReportNV reports[kMaxReports];
    for (uint32_t i = 0; i < kMaxReports; ++i)
        reports[i] = {VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV};
    VkGetLatencyMarkerInfoNV info{VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV};
    info.timingCount = kMaxReports;
    info.pTimings = reports;
    ops_.get_timings(ops_.user, swapchain_, &info);
    const uint32_t n = info.timingCount > kMaxReports ? kMaxReports : info.timingCount;
    for (uint32_t i = n; i > 0; --i) {
        const VkLatencyTimingsFrameReportNV& r = reports[i - 1];
        if (r.presentID != 0 && r.gpuRenderEndTimeUs != 0) {
            out.valid = true;
            out.present_id = r.presentID;
            if (r.simStartTimeUs != 0 && r.gpuRenderEndTimeUs >= r.simStartTimeUs)
                out.sim_to_gpu_end_us = r.gpuRenderEndTimeUs - r.simStartTimeUs;
            if (r.inputSampleTimeUs != 0 && r.gpuRenderEndTimeUs >= r.inputSampleTimeUs)
                out.input_to_gpu_end_us = r.gpuRenderEndTimeUs - r.inputSampleTimeUs;
            break;
        }
    }
    return out;
}

} // namespace host::gfx
