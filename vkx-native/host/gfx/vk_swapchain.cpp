#include "diag/diag.h"
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <utility>

#include "gfx/present_diag.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_dlss_state.h"
#include "gfx/vk_present_state.h"

namespace host::gfx {

namespace {

bool has_cstr_ext(const std::vector<const char*>& exts, const char* name) noexcept {
    for (const char* e : exts)
        if (e && std::strcmp(e, name) == 0)
            return true;
    return false;
}

bool has_instance_ext(const char* name) {
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, v.data());
    for (const auto& e : v)
        if (std::strcmp(e.extensionName, name) == 0)
            return true;
    return false;
}

bool has_device_ext(VkPhysicalDevice phys, const char* name) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, v.data());
    for (const auto& e : v)
        if (std::strcmp(e.extensionName, name) == 0)
            return true;
    return false;
}

SwapchainMaintOps make_vulkan_maint_ops(VkDevice device) noexcept {
    SwapchainMaintOps ops{};
    ops.user = device;
    ops.create_fence = [](void* u, VkFence* out) -> VkResult {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        return vkCreateFence(static_cast<VkDevice>(u), &fci, nullptr, out);
    };
    ops.destroy_fence = [](void* u, VkFence f) { vkDestroyFence(static_cast<VkDevice>(u), f, nullptr); };
    ops.get_fence_status = [](void* u, VkFence f) -> VkResult { return vkGetFenceStatus(static_cast<VkDevice>(u), f); };
    ops.wait_fence = [](void* u, VkFence f, uint64_t timeout_ns) -> VkResult {
        return vkWaitForFences(static_cast<VkDevice>(u), 1, &f, VK_TRUE, timeout_ns);
    };
    ops.reset_fence = [](void* u, VkFence f) -> VkResult { return vkResetFences(static_cast<VkDevice>(u), 1, &f); };
    ops.destroy_semaphore = [](void* u, VkSemaphore s) { vkDestroySemaphore(static_cast<VkDevice>(u), s, nullptr); };
    ops.destroy_swapchain = [](void* u, VkSwapchainKHR sc) {
        vkDestroySwapchainKHR(static_cast<VkDevice>(u), sc, nullptr);
    };
    return ops;
}

// The event type of a gamepad's settings-menu key (push_menu_pad_key): registered once, 0 until then.
std::atomic<uint32_t> g_menu_pad_event{0};

uint32_t menu_pad_event_type() {
    uint32_t t = g_menu_pad_event.load(std::memory_order_acquire);
    if (t)
        return t;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    t = g_menu_pad_event.load(std::memory_order_acquire);
    if (!t) {
        t = SDL_RegisterEvents(1);
        if (t)
            g_menu_pad_event.store(t, std::memory_order_release);
    }
    return t;
}

} // namespace

bool push_menu_pad_key(uint32_t scancode, bool down, bool repeat) {
    if ((SDL_WasInit(SDL_INIT_EVENTS) & SDL_INIT_EVENTS) == 0)
        return false;
    const uint32_t type = menu_pad_event_type();
    if (!type)
        return false;
    SDL_Event ev{};
    ev.user.type = type;
    ev.user.code = int32_t(scancode);
    ev.user.data1 = reinterpret_cast<void*>(uintptr_t((down ? 1u : 0u) | (repeat ? 2u : 0u)));
    return SDL_PushEvent(&ev);
}

// ---------------------------------------------------------------- swapchain_maintenance1

const char* SwapchainMaintenance::add_instance_extensions(std::vector<const char*>& exts) {
    if (!has_instance_ext(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME))
        return nullptr;
    const char* surf_ext = nullptr;
    if (has_instance_ext(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME))
        surf_ext = VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME;
    else if (has_instance_ext(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME))
        surf_ext = VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME;
    if (!surf_ext)
        return nullptr;
    if (!has_cstr_ext(exts, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME))
        exts.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
    if (!has_cstr_ext(exts, surf_ext))
        exts.push_back(surf_ext);
    return surf_ext;
}

bool SwapchainMaintenance::enable_device(VkPhysicalDevice phys, const char* surface_maint_ext,
                                         std::vector<const char*>& device_exts, void*& feature_chain) {
    enabled_ = false;
    if (!surface_maint_ext)
        return false;
    const char* dev_ext = nullptr;
    if (std::strcmp(surface_maint_ext, VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME) == 0 &&
        has_device_ext(phys, VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)) {
        dev_ext = VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME;
    } else if (std::strcmp(surface_maint_ext, VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME) == 0 &&
               has_device_ext(phys, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)) {
        dev_ext = VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME;
    }
    if (!dev_ext)
        return false;

    VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &query};
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (query.swapchainMaintenance1 != VK_TRUE)
        return false;

    features_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR};
    features_.swapchainMaintenance1 = VK_TRUE;
    features_.pNext = feature_chain;
    feature_chain = &features_;
    if (!has_cstr_ext(device_exts, dev_ext))
        device_exts.push_back(dev_ext);
    enabled_ = true;
    return true;
}

void SwapchainMaintenance::init(VkDevice device, bool enabled) {
    device_ = device;
    release_images_fn_ = nullptr;
    SwapchainMaintOps ops = make_vulkan_maint_ops(device);
    if (enabled && device != VK_NULL_HANDLE) {
        release_images_fn_ = reinterpret_cast<PFN_vkReleaseSwapchainImagesKHR>(
            vkGetDeviceProcAddr(device, "vkReleaseSwapchainImagesKHR"));
        if (!release_images_fn_)
            release_images_fn_ = reinterpret_cast<PFN_vkReleaseSwapchainImagesKHR>(
                vkGetDeviceProcAddr(device, "vkReleaseSwapchainImagesEXT"));
        if (release_images_fn_) {
            ops.release_images = [](void* u, VkSwapchainKHR sc, uint32_t image_index) -> VkResult {
                auto* self = static_cast<SwapchainMaintenance*>(u);
                VkReleaseSwapchainImagesInfoKHR info{VK_STRUCTURE_TYPE_RELEASE_SWAPCHAIN_IMAGES_INFO_KHR};
                info.swapchain = sc;
                info.imageIndexCount = 1;
                info.pImageIndices = &image_index;
                return self->release_images_fn_(self->device_, &info);
            };
        }
    }
    init_with_ops(ops, enabled);
}

void SwapchainMaintenance::init_with_ops(SwapchainMaintOps ops, bool enabled) {
    ops_ = ops;
    enabled_ = enabled;
}

std::vector<VkPresentModeKHR> SwapchainMaintenance::query_compatible_modes(VkPhysicalDevice phys, VkSurfaceKHR surface,
                                                                           VkPresentModeKHR initial_mode,
                                                                           uint32_t min_image_count) const {
    if (!enabled_ || !surface)
        return {};
    VkSurfacePresentModeKHR spm{VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_KHR};
    spm.presentMode = initial_mode;
    VkPhysicalDeviceSurfaceInfo2KHR si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
    si.pNext = &spm;
    si.surface = surface;

    VkSurfacePresentModeCompatibilityKHR compat{VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR};
    VkSurfaceCapabilities2KHR caps2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, &compat};
    if (vkGetPhysicalDeviceSurfaceCapabilities2KHR(phys, &si, &caps2) != VK_SUCCESS || compat.presentModeCount == 0)
        return {};

    std::vector<VkPresentModeKHR> raw(compat.presentModeCount);
    compat.pPresentModes = raw.data();
    if (vkGetPhysicalDeviceSurfaceCapabilities2KHR(phys, &si, &caps2) != VK_SUCCESS)
        return {};

    // Filter to modes whose per-mode image count limits cover `min_image_count`, deduplicated.
    std::vector<VkPresentModeKHR> out;
    bool has_initial = false;
    for (VkPresentModeKHR m : raw) {
        if (std::find(out.begin(), out.end(), m) != out.end())
            continue;
        VkSurfacePresentModeKHR m_spm{VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_KHR};
        m_spm.presentMode = m;
        VkPhysicalDeviceSurfaceInfo2KHR m_si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
        m_si.pNext = &m_spm;
        m_si.surface = surface;
        VkSurfaceCapabilities2KHR m_caps{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
        if (vkGetPhysicalDeviceSurfaceCapabilities2KHR(phys, &m_si, &m_caps) != VK_SUCCESS)
            continue;
        const auto& sc = m_caps.surfaceCapabilities;
        if (min_image_count < sc.minImageCount || (sc.maxImageCount != 0 && min_image_count > sc.maxImageCount))
            continue;
        if (m == initial_mode)
            has_initial = true;
        out.push_back(m);
    }
    if (!has_initial)
        return {};
    return out;
}

void SwapchainMaintenance::on_swapchain_created(VkSwapchainKHR old_swapchain, std::vector<VkSemaphore> old_semaphores,
                                                uint32_t new_image_count, VkPresentModeKHR new_mode,
                                                std::vector<VkPresentModeKHR> compatible_modes) {
    if (old_swapchain != VK_NULL_HANDLE) {
        RetiredSwapchain r;
        r.swapchain = old_swapchain;
        r.semaphores = std::move(old_semaphores);
        r.pending_fences = std::move(active_fences_);
        r.untracked_fences = std::move(untracked_fences_);
        r.reapable = active_reapable_;
        retired_.push_back(std::move(r));
    }
    active_fences_.clear();
    untracked_fences_.clear();
    image_fences_.assign(new_image_count, VK_NULL_HANDLE);
    active_reapable_ = enabled_;
    current_mode_ = new_mode;
    compatible_modes_ = std::move(compatible_modes);
    has_pending_mode_ = false;
    pending_mode_ = new_mode;
    reap();
}

bool SwapchainMaintenance::request_present_mode(VkPresentModeKHR desired_mode) {
    if (desired_mode == current_mode_) {
        has_pending_mode_ = false;
        pending_mode_ = current_mode_;
        return true;
    }
    if (!enabled_)
        return false;
    if (std::find(compatible_modes_.begin(), compatible_modes_.end(), desired_mode) == compatible_modes_.end())
        return false;
    pending_mode_ = desired_mode;
    has_pending_mode_ = true;
    return true;
}

VkFence SwapchainMaintenance::acquire_fence() {
    if (!free_fences_.empty()) {
        VkFence f = free_fences_.back();
        free_fences_.pop_back();
        return f;
    }
    VkFence f = VK_NULL_HANDLE;
    if (!ops_.create_fence || ops_.create_fence(ops_.user, &f) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return f;
}

void SwapchainMaintenance::destroy_fence_now(VkFence fence) {
    if (fence != VK_NULL_HANDLE && ops_.destroy_fence)
        ops_.destroy_fence(ops_.user, fence);
}

void SwapchainMaintenance::return_unsignaled_fence(VkFence fence) {
    if (fence == VK_NULL_HANDLE)
        return;
    if (free_fences_.size() < kMaxPooledFences)
        free_fences_.push_back(fence);
    else
        destroy_fence_now(fence);
}

void SwapchainMaintenance::recycle_signaled_fence(VkFence fence) {
    if (fence == VK_NULL_HANDLE)
        return;
    if (free_fences_.size() < kMaxPooledFences && ops_.reset_fence && ops_.reset_fence(ops_.user, fence) == VK_SUCCESS)
        free_fences_.push_back(fence);
    else
        destroy_fence_now(fence);
}

void SwapchainMaintenance::reap() {
    if (!enabled_ || !ops_.get_fence_status)
        return;

    // 1. Poll active swapchain fences.
    size_t dst = 0;
    for (size_t i = 0; i < active_fences_.size(); ++i) {
        VkFence f = active_fences_[i];
        if (ops_.get_fence_status(ops_.user, f) == VK_SUCCESS) {
            for (VkFence& slot : image_fences_)
                if (slot == f)
                    slot = VK_NULL_HANDLE;
            recycle_signaled_fence(f);
        } else {
            active_fences_[dst++] = f;
        }
    }
    active_fences_.resize(dst);

    // 2. Poll retired swapchains and destroy any whose fences have all completed.
    size_t rdst = 0;
    for (size_t i = 0; i < retired_.size(); ++i) {
        RetiredSwapchain& r = retired_[i];
        if (r.reapable) {
            size_t fdst = 0;
            for (size_t j = 0; j < r.pending_fences.size(); ++j) {
                VkFence f = r.pending_fences[j];
                if (ops_.get_fence_status(ops_.user, f) == VK_SUCCESS)
                    recycle_signaled_fence(f);
                else
                    r.pending_fences[fdst++] = f;
            }
            r.pending_fences.resize(fdst);
            if (r.pending_fences.empty() && r.untracked_fences.empty()) {
                for (VkSemaphore s : r.semaphores)
                    if (s != VK_NULL_HANDLE && ops_.destroy_semaphore)
                        ops_.destroy_semaphore(ops_.user, s);
                if (r.swapchain != VK_NULL_HANDLE && ops_.destroy_swapchain)
                    ops_.destroy_swapchain(ops_.user, r.swapchain);
                ++retired_reaped_;
                continue;
            }
        }
        if (rdst != i)
            retired_[rdst] = std::move(r);
        ++rdst;
    }
    retired_.resize(rdst);
}

void SwapchainMaintenance::wait_image_semaphore_ready(uint32_t image_index) {
    if (!enabled_ || image_index >= image_fences_.size())
        return;
    VkFence f = image_fences_[image_index];
    if (f == VK_NULL_HANDLE || !ops_.get_fence_status)
        return;
    VkResult st = ops_.get_fence_status(ops_.user, f);
    if (st == VK_NOT_READY && ops_.wait_fence) {
        ++fences_waited_before_reuse_;
        st = ops_.wait_fence(ops_.user, f, kImageFenceWaitTimeoutNs);
    }
    if (st == VK_SUCCESS) {
        image_fences_[image_index] = VK_NULL_HANDLE;
        auto it = std::find(active_fences_.begin(), active_fences_.end(), f);
        if (it != active_fences_.end())
            active_fences_.erase(it);
        recycle_signaled_fence(f);
    }
}

const void* SwapchainMaintenance::begin_present(PresentAttach& out, const void* next) {
    out = PresentAttach{};
    if (!enabled_)
        return next;
    const void* head = next;
    out.fence = acquire_fence();
    if (out.fence != VK_NULL_HANDLE) {
        out.fence_info = {VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR};
        out.fence_info.pNext = head;
        out.fence_info.swapchainCount = 1;
        out.fence_info.pFences = &out.fence;
        head = &out.fence_info;
    } else {
        // Without a fence for this present, we cannot prove when the swapchain becomes idle.
        active_reapable_ = false;
    }
    if (has_pending_mode_) {
        out.mode = pending_mode_;
        out.mode_switch = true;
        out.mode_info = {VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR};
        out.mode_info.pNext = head;
        out.mode_info.swapchainCount = 1;
        out.mode_info.pPresentModes = &out.mode;
        head = &out.mode_info;
    }
    return head;
}

void SwapchainMaintenance::end_present(const PresentAttach& attach, uint32_t image_index, VkResult submit_result,
                                       VkResult present_result) {
    const bool present_ok = (present_result == VK_SUCCESS || present_result == VK_SUBOPTIMAL_KHR);
    if (submit_result != VK_SUCCESS) {
        // vkQueuePresentKHR was never executed: fence is still unsignaled and untouched.
        return_unsignaled_fence(attach.fence);
        return;
    }
    if (present_ok) {
        if (attach.fence != VK_NULL_HANDLE) {
            active_fences_.push_back(attach.fence);
            if (image_index < image_fences_.size())
                image_fences_[image_index] = attach.fence;
        }
        if (attach.mode_switch) {
            current_mode_ = attach.mode;
            has_pending_mode_ = false;
            ++mode_switches_in_place_;
        }
    } else {
        // Per VK_KHR_swapchain_maintenance1, a failing vkQueuePresentKHR may never signal its fence. Keep the fence
        // and this swapchain untouched until destroy_all() after vkDeviceWaitIdle.
        if (attach.fence != VK_NULL_HANDLE)
            untracked_fences_.push_back(attach.fence);
        active_reapable_ = false;
    }
}

VkResult SwapchainMaintenance::release_image(VkSwapchainKHR swapchain, uint32_t image_index) {
    if (!enabled_ || !ops_.release_images || swapchain == VK_NULL_HANDLE)
        return VK_ERROR_FEATURE_NOT_PRESENT;
    void* user = (release_images_fn_ != nullptr) ? static_cast<void*>(this) : ops_.user;
    const VkResult r = ops_.release_images(user, swapchain, image_index);
    if (r == VK_SUCCESS)
        ++hidden_images_released_;
    return r;
}

void SwapchainMaintenance::destroy_all() {
    for (auto& r : retired_) {
        for (VkFence f : r.pending_fences)
            destroy_fence_now(f);
        for (VkFence f : r.untracked_fences)
            destroy_fence_now(f);
        for (VkSemaphore s : r.semaphores)
            if (s != VK_NULL_HANDLE && ops_.destroy_semaphore)
                ops_.destroy_semaphore(ops_.user, s);
        if (r.swapchain != VK_NULL_HANDLE && ops_.destroy_swapchain)
            ops_.destroy_swapchain(ops_.user, r.swapchain);
    }
    retired_.clear();
    for (VkFence f : active_fences_)
        destroy_fence_now(f);
    active_fences_.clear();
    image_fences_.clear();
    for (VkFence f : untracked_fences_)
        destroy_fence_now(f);
    untracked_fences_.clear();
    for (VkFence f : free_fences_)
        destroy_fence_now(f);
    free_fences_.clear();
    compatible_modes_.clear();
    has_pending_mode_ = false;
    active_reapable_ = false;
}

SwapchainMaintenance::Stats SwapchainMaintenance::stats() const noexcept {
    Stats s{};
    s.retired_reaped = retired_reaped_;
    s.mode_switches_in_place = mode_switches_in_place_;
    s.fences_waited_before_reuse = fences_waited_before_reuse_;
    s.hidden_images_released = hidden_images_released_;
    s.retired_pending = retired_.size();
    s.active_fences = active_fences_.size();
    s.pooled_fences = free_fences_.size();
    return s;
}

// ---------------------------------------------------------------- presentation targets
bool VkDeviceContext::enables(std::string_view name) const {
    if (name == "storageInputOutput16")
        return caps_.storage_io16;
    return std::find(enabled_.begin(), enabled_.end(), name) != enabled_.end();
}

bool VkDeviceContext::create_offscreen_target(uint32_t w, uint32_t h) {
    present_->target_extent = {w, h};
    present_->swapchain_format = VK_FORMAT_R8G8B8A8_UNORM;
    display_target_w_.store(w, std::memory_order_release);
    display_target_h_.store(h, std::memory_order_release);
    display_target_format_.store(uint32_t(present_->swapchain_format), std::memory_order_release);
    display_target_color_space_.store(uint32_t(VK_COLOR_SPACE_SRGB_NONLINEAR_KHR), std::memory_order_release);
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = present_->swapchain_format;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    // COLOR_ATTACHMENT: the performance HUD is drawn over the picture (perf_hud_draw.h).
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (vkCreateImage(device_, &ici, nullptr, &present_->offscreen_image) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, present_->offscreen_image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        gpu_memory_.card().allocate(memory::MemClass::Target, ai, &present_->offscreen_memory) != VK_SUCCESS)
        return false;
    vkBindImageMemory(device_, present_->offscreen_image, present_->offscreen_memory, 0);
    present_->offscreen_initialized = false;
    return true;
}

VkPresentModeKHR select_swapchain_present_mode(const std::vector<VkPresentModeKHR>& supported, bool timed_fifo,
                                               VsyncMode vsync, bool allow_fifo_latest_ready) noexcept {
    bool has_fifo_latest_ready = false;
    bool has_fifo_relaxed = false;
    bool has_immediate = false;
    bool has_mailbox = false;
    for (VkPresentModeKHR m : supported) {
        if (m == VK_PRESENT_MODE_MAILBOX_KHR)
            has_mailbox = true;
        else if (m == VK_PRESENT_MODE_IMMEDIATE_KHR)
            has_immediate = true;
        else if (m == VK_PRESENT_MODE_FIFO_LATEST_READY_KHR)
            has_fifo_latest_ready = true;
        else if (m == VK_PRESENT_MODE_FIFO_RELAXED_KHR)
            has_fifo_relaxed = true;
    }
    const bool use_fifo_lr = allow_fifo_latest_ready && has_fifo_latest_ready;
    // Timed FIFO queues future frames with explicit PresentTiming targets: keep strict FIFO so targets are not dropped.
    if (vsync == VsyncMode::Auto && timed_fifo)
        return VK_PRESENT_MODE_FIFO_KHR;
    if (vsync == VsyncMode::On)
        return use_fifo_lr ? VK_PRESENT_MODE_FIFO_LATEST_READY_KHR : VK_PRESENT_MODE_FIFO_KHR;
    if (has_mailbox)
        return VK_PRESENT_MODE_MAILBOX_KHR;
    if (has_immediate)
        return VK_PRESENT_MODE_IMMEDIATE_KHR;
    if (use_fifo_lr)
        return VK_PRESENT_MODE_FIFO_LATEST_READY_KHR;
    if (has_fifo_relaxed)
        return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    return VK_PRESENT_MODE_FIFO_KHR;
}

bool surface_has_hdr10_st2084(const std::vector<VkSurfaceFormatKHR>& formats) noexcept {
    for (const auto& f : formats)
        if (f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
            (f.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
             f.format == VK_FORMAT_R16G16B16A16_SFLOAT))
            return true;
    return false;
}

bool should_request_hdr10_swapchain(uint32_t req_color_space, HdrMode hdr_mode, bool surface_supports_hdr10) noexcept {
    return (req_color_space == kDxgiColorSpaceHdr10St2084) && (hdr_mode != HdrMode::Off) && surface_supports_hdr10;
}

bool check_hdr_pq_to_sdr_mismatch(uint32_t req_color_space, VkColorSpaceKHR swapchain_color_space,
                                  bool& active_mismatch) noexcept {
    const bool mismatch =
        (req_color_space == kDxgiColorSpaceHdr10St2084) && (swapchain_color_space != VK_COLOR_SPACE_HDR10_ST2084_EXT);
    if (mismatch && !active_mismatch) {
        active_mismatch = true;
        DIAG(gpu_hdr_pq_to_sdr, "req_color_space=0x%x swapchain_color_space=%d", req_color_space,
             int(swapchain_color_space));
    } else if (!mismatch) {
        active_mismatch = false;
    }
    return mismatch;
}

bool fullscreen_configure_pending(bool has_fullscreen_flag, int32_t window_pixel_w, int32_t window_pixel_h,
                                  uint32_t display_mode_w, uint32_t display_mode_h, uint32_t initial_w,
                                  uint32_t initial_h) noexcept {
    if (window_pixel_w <= 0 || window_pixel_h <= 0)
        return true;
    if (!has_fullscreen_flag)
        return true;
    // Wait until the compositor delivers the fullscreen display extent (e.g. Hyprland sends an intermediate tiled
    // 1920x2081 configure before 3840x2160); the caller bounds this wait and still honors the live pixel extent if a
    // compositor genuinely refuses fullscreen.
    if (display_mode_w > 0 && display_mode_h > 0 &&
        (uint32_t(window_pixel_w) != display_mode_w || uint32_t(window_pixel_h) != display_mode_h)) {
        return true;
    }
    (void)initial_w;
    (void)initial_h;
    return false;
}

VkExtent2D resolve_initial_window_pixel_extent(bool visible, bool fullscreen, int32_t window_pixel_w,
                                               int32_t window_pixel_h, uint32_t display_mode_w, uint32_t display_mode_h,
                                               uint32_t config_w, uint32_t config_h) noexcept {
    // Follow the Proton / winewayland.drv display-mode model: on Wayland tiling compositors (e.g. Hyprland), an
    // xdg_toplevel often receives a pre-map tiled configure (such as 1920x2081 on an occupied 4K workspace) and only
    // delivers the fullscreen configure once the first wl_buffer commits. When fullscreen is explicitly requested and
    // the output's native physical mode is known, latch that display mode so native_display_mode, DLSS, and the first
    // swapchain all start at native fullscreen resolution instead of locking the session to a transient tiled aspect.
    // In windowed/tiled mode (fullscreen == false), trust the compositor-assigned window pixel extent.
    if (visible && fullscreen && display_mode_w > 0 && display_mode_h > 0)
        return {display_mode_w, display_mode_h};
    if (window_pixel_w > 0 && window_pixel_h > 0)
        return {uint32_t(window_pixel_w), uint32_t(window_pixel_h)};
    return {config_w, config_h};
}

bool surface_extent_is_zero(const VkSurfaceCapabilitiesKHR& caps) noexcept {
    return (caps.currentExtent.width != UINT32_MAX &&
            (caps.currentExtent.width == 0 || caps.currentExtent.height == 0)) ||
           caps.maxImageExtent.width == 0 || caps.maxImageExtent.height == 0;
}

VkExtent2D resolve_surface_target_extent(const VkSurfaceCapabilitiesKHR& caps, uint32_t window_pixel_w,
                                         uint32_t window_pixel_h, uint32_t fallback_w, uint32_t fallback_h) noexcept {
    if (surface_extent_is_zero(caps))
        return {0u, 0u};
    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0 && caps.currentExtent.height > 0)
        return caps.currentExtent;
    uint32_t w = (window_pixel_w > 0 && window_pixel_h > 0) ? window_pixel_w : fallback_w;
    uint32_t h = (window_pixel_w > 0 && window_pixel_h > 0) ? window_pixel_h : fallback_h;
    if (caps.maxImageExtent.width > 0) {
        const uint32_t max_w = std::max(caps.minImageExtent.width, caps.maxImageExtent.width);
        w = std::clamp(w, caps.minImageExtent.width, max_w);
    }
    if (caps.maxImageExtent.height > 0) {
        const uint32_t max_h = std::max(caps.minImageExtent.height, caps.maxImageExtent.height);
        h = std::clamp(h, caps.minImageExtent.height, max_h);
    }
    return {w, h};
}

VkExtent2D resolve_native_display_extent(uint32_t configured_w, uint32_t configured_h,
                                         VkExtent2D actual_extent) noexcept {
    if (actual_extent.width >= 2u && actual_extent.height >= 2u) {
        // Tiling Wayland compositors frequently assign odd heights (e.g. 1920x2081 below a panel).
        // Round live surface dimensions down to even so native_display_mode patches accept them
        // and RAGE's half-res Gather4 passes (#24459/#24460) never suffer odd-width UV drift.
        return {actual_extent.width & ~1u, actual_extent.height & ~1u};
    }
    if (configured_w >= 2u && configured_h >= 2u)
        return {configured_w & ~1u, configured_h & ~1u};
    return {configured_w, configured_h};
}

bool check_native_display_extent_mismatch(VkExtent2D patched_extent, VkExtent2D swapchain_extent,
                                          VkExtent2D& last_reported_mismatch) noexcept {
    if (patched_extent.width == 0 || patched_extent.height == 0 || swapchain_extent.width == 0 ||
        swapchain_extent.height == 0) {
        last_reported_mismatch = {0, 0};
        return false;
    }
    const VkExtent2D aligned_swapchain{swapchain_extent.width & ~1u, swapchain_extent.height & ~1u};
    if ((swapchain_extent.width == patched_extent.width && swapchain_extent.height == patched_extent.height) ||
        (aligned_swapchain.width == patched_extent.width && aligned_swapchain.height == patched_extent.height)) {
        last_reported_mismatch = {0, 0};
        return false;
    }
    if (last_reported_mismatch.width != swapchain_extent.width ||
        last_reported_mismatch.height != swapchain_extent.height) {
        last_reported_mismatch = swapchain_extent;
        DIAG(gpu_native_display_mismatch, "patched=%ux%u swapchain=%ux%u", patched_extent.width, patched_extent.height,
             swapchain_extent.width, swapchain_extent.height);
    }
    return true;
}

VkSurfaceFormatKHR select_swapchain_surface_format(const std::vector<VkSurfaceFormatKHR>& formats,
                                                   bool want_hdr10) noexcept {
    if (formats.empty())
        return {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    if (want_hdr10) {
        // Prefer exact 10-bit PQ match for DXGI_FORMAT_R10G10B10A2_UNORM, then BGRA10, then RGBA16F.
        for (VkFormat pref :
             {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_FORMAT_R16G16B16A16_SFLOAT}) {
            for (const auto& f : formats)
                if (f.format == pref && f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT)
                    return f;
        }
    }
    // RGBA8 first: it is the format frame generation writes, so a present queue without graphics can still take
    // generated frames (vk_present_produce direct_fg_supported). Some compositors list BGRA8 first (issue 22).
    for (VkFormat pref : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM})
        for (const auto& f : formats)
            if (f.format == pref && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
                return f;
    return formats[0];
}

VkHdrMetadataEXT make_hdr10_metadata(float max_luminance, float max_fall) noexcept {
    // Standard Rec.2020 / ST.2086 mastering metadata (D65 white) with the display's measured/configured luminance.
    const float peak = (max_luminance >= 100.0f && max_luminance <= 10000.0f) ? max_luminance : 1000.0f;
    const float fall = (max_fall >= 80.0f && max_fall <= peak) ? max_fall : std::min(peak, 400.0f);
    VkHdrMetadataEXT md{VK_STRUCTURE_TYPE_HDR_METADATA_EXT};
    md.displayPrimaryRed = {0.708f, 0.292f};
    md.displayPrimaryGreen = {0.170f, 0.797f};
    md.displayPrimaryBlue = {0.131f, 0.046f};
    md.whitePoint = {0.3127f, 0.3290f};
    md.maxLuminance = peak;
    md.minLuminance = 0.0001f;
    md.maxContentLightLevel = peak;
    md.maxFrameAverageLightLevel = fall;
    return md;
}

VkHdrMetadataEXT make_default_hdr10_metadata() noexcept {
    return make_hdr10_metadata(1000.0f, 400.0f);
}

void VkDeviceContext::refresh_window_hdr_state() noexcept {
    if (!window_state_.window)
        return;
    const SDL_PropertiesID props = SDL_GetWindowProperties(window_state_.window);
    if (!props)
        return;
    const bool hdr_on = SDL_GetBooleanProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false);
    const float sdr_white_mult = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 1.0f);
    const float hdr_headroom = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 1.0f);
    const float sdr_nits = std::clamp(sdr_white_mult * 80.0f, 80.0f, 500.0f);
    const float max_nits = hdr_on ? std::clamp(sdr_nits * std::max(hdr_headroom, 1.25f), 200.0f, 10000.0f) : 100.0f;
    present_->display_hdr_enabled.store(hdr_on, std::memory_order_release);
    present_->display_sdr_white_nits.store(sdr_nits, std::memory_order_release);
    present_->display_hdr_max_nits.store(max_nits, std::memory_order_release);
}

void VkDeviceContext::log_window_created(bool visible, int32_t pixel_w, int32_t pixel_h, VkExtent2D latched,
                                         uint64_t wait_ns, bool still_pending) {
    SDL_Window* const w = window_state_.window;
    if (!w)
        return;
    const int v = SDL_GetVersion();
    const SDL_WindowFlags wf = SDL_GetWindowFlags(w);
    const SDL_DisplayID did = SDL_GetDisplayForWindow(w);
    const char* name = did ? SDL_GetDisplayName(did) : nullptr;
    const SDL_DisplayMode* dm = did ? SDL_GetCurrentDisplayMode(did) : nullptr;
    int screens = 0;
    if (SDL_DisplayID* list = SDL_GetDisplays(&screens))
        SDL_free(list);
    const bool fullscreen = (wf & SDL_WINDOW_FULLSCREEN) != 0;
    window_state_.fullscreen_said = fullscreen;
    window_state_.display_said = did;
    const std::string& asked = config_.output_name;
    const char* match = asked.empty() ? "-" : (name && asked == name) ? "yes" : "no";
    const char* wait = !(visible && config_.display.fullscreen) ? "none" : still_pending ? "timed_out" : "done";
    DIAG_ALWAYS(gfx_window_state,
                "what=created sdl=%d.%d.%d driver=%s visible=%u fullscreen_asked=%u fullscreen=%u flags=%s "
                "window_px=%dx%d latched=%ux%u fullscreen_wait_ms=%.0f wait=%s screen=\"%s\" screens=%d "
                "mode=%dx%d@%.2f density=%.2f output_asked=\"%s\" output_match=%s",
                SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v),
                window_state_.video_driver.c_str(), unsigned(visible), unsigned(config_.display.fullscreen),
                unsigned(fullscreen), window_flag_names(wf).c_str(), pixel_w, pixel_h, latched.width, latched.height,
                double(wait_ns) / 1e6, wait, quoted_field(name).c_str(), screens, dm ? dm->w : 0, dm ? dm->h : 0,
                dm ? double(dm->refresh_rate) : 0.0, dm ? double(dm->pixel_density) : 0.0,
                quoted_field(asked.c_str()).c_str(), match);
}

void VkDeviceContext::log_window_change(const char* event, bool hidden) {
    if (!window_state_.window)
        return;
    // Reads only (the present worker calls it from create_swapchain while the pumping thread may call it too).
    const SDL_WindowFlags wf = SDL_GetWindowFlags(window_state_.window);
    DIAG(gfx_window_state, "what=%s hidden=%u fullscreen=%u flags=%s window_px=%ux%u", event, unsigned(hidden),
         unsigned((wf & SDL_WINDOW_FULLSCREEN) != 0), window_flag_names(wf).c_str(),
         window_pixel_w_.load(std::memory_order_acquire), window_pixel_h_.load(std::memory_order_acquire));
}

DisplayHdrState VkDeviceContext::display_hdr_state() const noexcept {
    DisplayHdrState st{};
    const HdrMode mode = config_.display.hdr_mode;
    const bool surf_hdr =
        (surface_ != VK_NULL_HANDLE) && present_->surface_supports_hdr10.load(std::memory_order_acquire);
    const bool mon_hdr = present_->display_hdr_enabled.load(std::memory_order_acquire);
    if (mode == HdrMode::Off || !surf_hdr || (mode == HdrMode::Auto && !mon_hdr))
        return st;
    const float measured_max = present_->display_hdr_max_nits.load(std::memory_order_acquire);
    const float measured_sdr = present_->display_sdr_white_nits.load(std::memory_order_acquire);
    const float max_nits = config_.display.hdr_max_nits >= 100.0f ? config_.display.hdr_max_nits
                           : (measured_max >= 200.0f)             ? measured_max
                                                                  : 1000.0f;
    const float paper_white = config_.display.hdr_paper_white_nits >= 80.0f ? config_.display.hdr_paper_white_nits
                              : (measured_sdr >= 80.0f)                     ? measured_sdr
                                                                            : 203.0f;
    st.supported = true;
    st.min_nits = 0.0001f;
    st.max_nits = max_nits;
    st.max_full_frame_nits = std::min(max_nits, std::max(400.0f, max_nits * 0.5f));
    st.paper_white_nits = paper_white;
    return st;
}

PresentRect fit_aspect_rect(int32_t src_w, int32_t src_h, int32_t dst_x0, int32_t dst_y0, int32_t dst_x1,
                            int32_t dst_y1) noexcept {
    const int32_t dw = dst_x1 - dst_x0;
    const int32_t dh = dst_y1 - dst_y0;
    if (src_w <= 0 || src_h <= 0 || dw <= 0 || dh <= 0)
        return {dst_x0, dst_y0, dst_x1, dst_y1};
    // When the swapchain exceeds an even-rounded render target by 1 px (e.g. 1920x2080 -> 1920x2081 on a tiled
    // Wayland output), present 1:1 with 1 black padding row/column instead of softening every line via a 2080->2081
    // resample.
    if (dw >= src_w && dh >= src_h && (dw - src_w) <= 1 && (dh - src_h) <= 1)
        return {dst_x0, dst_y0, dst_x0 + src_w, dst_y0 + src_h};
    const int64_t lhs = int64_t(src_w) * int64_t(dh);
    const int64_t rhs = int64_t(src_h) * int64_t(dw);
    if (lhs < rhs) {
        // Destination is wider than source: pillarbox left/right.
        const int32_t fit_w = std::clamp(int32_t((lhs + src_h / 2) / src_h), 1, dw);
        if (dw - fit_w <= 1)
            return {dst_x0, dst_y0, dst_x1, dst_y1};
        const int32_t pad = (dw - fit_w) / 2;
        return {dst_x0 + pad, dst_y0, dst_x0 + pad + fit_w, dst_y1};
    }
    if (lhs > rhs) {
        // Destination is taller than source: letterbox top/bottom.
        const int32_t fit_h = std::clamp(int32_t((rhs + src_w / 2) / src_w), 1, dh);
        if (dh - fit_h <= 1)
            return {dst_x0, dst_y0, dst_x1, dst_y1};
        const int32_t pad = (dh - fit_h) / 2;
        return {dst_x0, dst_y0 + pad, dst_x1, dst_y0 + pad + fit_h};
    }
    return {dst_x0, dst_y0, dst_x1, dst_y1};
}

bool VkDeviceContext::create_swapchain(uint32_t w, uint32_t h) {
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys_, surface_, &caps);
    if (surface_extent_is_zero(caps))
        return false;
    const bool surface_extent_authoritative =
        caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0 && caps.currentExtent.height > 0;
    const VkExtent2D next_extent = resolve_surface_target_extent(caps, window_pixel_w_.load(std::memory_order_acquire),
                                                                 window_pixel_h_.load(std::memory_order_acquire), w, h);
    uint32_t nfmt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys_, surface_, &nfmt, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(nfmt);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys_, surface_, &nfmt, fmts.data());
    const bool surf_hdr10 = present_->swapchain_colorspace_ext && surface_has_hdr10_st2084(fmts);
    present_->surface_supports_hdr10.store(surf_hdr10, std::memory_order_release);
    if (present_->surface_hdr10_said != int(surf_hdr10)) {
        // hdr10 reports whether the surface offers HDR10 ST2084, not whether the swapchain uses it.
        present_->surface_hdr10_said = int(surf_hdr10);
        static constexpr const char* kHdrModes[] = {"auto", "on", "off"};
        DIAG(gpu_present_info, "what=surface driver=%s hdr10=%d colour_space_ext=%d hdr_mode=%s screen_hdr=%d",
             window_state_.video_driver.c_str(), int(surf_hdr10), int(present_->swapchain_colorspace_ext),
             kHdrModes[std::min<size_t>(size_t(config_.display.hdr_mode), 2)],
             int(present_->display_hdr_enabled.load(std::memory_order_acquire)));
    }
    const DisplayHdrState hdr_st = display_hdr_state();
    // Keep HDR10_ST2084 when the game is presenting PQ and the surface still supports it (even if the monitor left
    // HDR mid-run, so Wayland wp_color_management_v1 can tone-map PQ -> SDR instead of treating PQ bytes as sRGB).
    const bool want_hdr10 = present_->swapchain_want_hdr10 && config_.display.hdr_mode != HdrMode::Off && surf_hdr10;
    const VkSurfaceFormatKHR chosen = select_swapchain_surface_format(fmts, want_hdr10);
    present_->swapchain_format = chosen.format;
    present_->swapchain_color_space = chosen.colorSpace;
    // The host paces presentation itself (frame_pacing.h). With timing, frames at or below the refresh rate queue
    // (FIFO) and each waits for its target refresh; otherwise, and above the refresh rate, the newest frame replaces
    // the one before (MAILBOX), falling back to IMMEDIATE when MAILBOX is unavailable so the swapchain adds no wait
    // of its own (DisplayConfig::vsync On forces FIFO; Off forces the non-FIFO preference chain).
    uint32_t npm = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys_, surface_, &npm, nullptr);
    std::vector<VkPresentModeKHR> pms(npm);
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys_, surface_, &npm, pms.data());
    present_->swapchain_supported_modes = pms;
    const VkPresentModeKHR pm = select_swapchain_present_mode(pms, present_->timing_ok && present_->fifo,
                                                              config_.display.vsync, present_->fifo_latest_ready_ok);
    present_->swapchain_transfer_src = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    // With targets, one image is on screen and one or two wait for their refresh: five leave spares so the next frame
    // is acquired before the flip that frees one (with three, 144 fps on 144 Hz fell to 72, q79). With DLSS FG/MFG
    // active, request enough images to cover the generated+real burst without starving acquire.
    uint32_t desired_images = present_->timing_ok ? 5u : 3u;
    if (dlss_fg_active_ || config_.dlss_fg_mode != DlssFgMode::Off) {
        const uint32_t fg_n = dlss_fg_multi_frame_count_ ? dlss_fg_multi_frame_count_
                                                         : host::gfx::dlss_fg_multi_frame_count(config_.dlss_fg_mode);
        desired_images = std::max(desired_images, fg_n + 3u);
    }
    sci.minImageCount = std::max(caps.minImageCount, desired_images);
    if (caps.maxImageCount && sci.minImageCount > caps.maxImageCount)
        sci.minImageCount = caps.maxImageCount;
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = next_extent;
    sci.imageArrayLayers = 1;
    // COLOR_ATTACHMENT (the one usage every surface supports): the performance HUD is drawn over the picture.
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     (present_->swapchain_transfer_src ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = pm;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = present_->swapchain;
    if (present_->timing_ok)
        sci.flags |= PresentTiming::flags();

    std::vector<VkPresentModeKHR> compat_modes;
    VkSwapchainPresentModesCreateInfoKHR pmci{VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR};
    if (present_->swapchain_maint.enabled()) {
        compat_modes = present_->swapchain_maint.query_compatible_modes(phys_, surface_, pm, sci.minImageCount);
        if (compat_modes.size() > 1) {
            pmci.presentModeCount = uint32_t(compat_modes.size());
            pmci.pPresentModes = compat_modes.data();
            pmci.pNext = sci.pNext;
            sci.pNext = &pmci;
        }
    }
    VkSwapchainLatencyCreateInfoNV llci{VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV};
    sci.pNext = low_latency_.chain_swapchain_create(llci, sci.pNext);

    VkSwapchainKHR fresh = VK_NULL_HANDLE;
    const VkResult created = vkCreateSwapchainKHR(device_, &sci, nullptr, &fresh);
    if (created == VK_ERROR_DEVICE_LOST)
        stop_device_lost("vkCreateSwapchainKHR");
    if (created != VK_SUCCESS) {
        DIAG(gpu_vk_error,
             "operation=vkCreateSwapchainKHR code=%d format=%d colour_space=%d present_mode=%d images=%u extent=%ux%u "
             "usage=0x%x flags=0x%x present_modes=%u low_latency=%d old=%d",
             int(created), int(sci.imageFormat), int(sci.imageColorSpace), int(sci.presentMode), sci.minImageCount,
             sci.imageExtent.width, sci.imageExtent.height, unsigned(sci.imageUsage), unsigned(sci.flags),
             pmci.presentModeCount, int(low_latency_.enabled()), int(sci.oldSwapchain != VK_NULL_HANDLE));
        return false;
    }
    VkSwapchainKHR old_sc = present_->swapchain;
    const bool extent_changed = old_sc != VK_NULL_HANDLE && (next_extent.width != present_->swapchain_extent.width ||
                                                             next_extent.height != present_->swapchain_extent.height);
    if (extent_changed) {
        ++present_->surface_generation;
        dlss_->fg_needs_reset.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
            dlss_->fg_hudless_queue.clear();
        }
    }
    present_->target_extent = next_extent;
    present_->swapchain_extent = next_extent;
    display_target_w_.store(next_extent.width, std::memory_order_release);
    display_target_h_.store(next_extent.height, std::memory_order_release);
    display_target_format_.store(uint32_t(present_->swapchain_format), std::memory_order_release);
    display_target_color_space_.store(uint32_t(present_->swapchain_color_space), std::memory_order_release);
    if (surface_extent_authoritative) {
        window_pixel_w_.store(next_extent.width, std::memory_order_release);
        window_pixel_h_.store(next_extent.height, std::memory_order_release);
    }
    std::vector<VkSemaphore> old_sems = std::move(present_->present_done);
    present_->present_done.clear();
    present_->swapchain_images.clear();
    present_->swapchain = fresh;
    uint32_t ni = 0;
    vkGetSwapchainImagesKHR(device_, present_->swapchain, &ni, nullptr);
    present_->swapchain_images.resize(ni);
    vkGetSwapchainImagesKHR(device_, present_->swapchain, &ni, present_->swapchain_images.data());
    VkSemaphoreCreateInfo bsci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    present_->present_done.assign(ni, VK_NULL_HANDLE);
    for (auto& s : present_->present_done)
        vkCreateSemaphore(device_, &bsci, nullptr, &s);
    // Attach Reflex to the new swapchain BEFORE retiring old_sc: present_->swapchain_maint.on_swapchain_created()
    // immediately reaps any already-idle retired swapchains, and concurrent Main/Render threads calling
    // vkSetLatencyMarkerNV / vkLatencySleepNV must never race with vkDestroySwapchainKHR(old_sc).
    low_latency_.attach_swapchain(present_->swapchain, 0);
    // Retires old_sc and its present_->present_done semaphores; when swapchain_maintenance1 is enabled, they are
    // destroyed as soon as all pending present fences on old_sc signal instead of waiting until shutdown.
    present_->swapchain_maint.on_swapchain_created(old_sc, std::move(old_sems), ni, pm, std::move(compat_modes));
    present_->swapchain_is_fifo.store(present_->swapchain_maint.current_present_mode_is_fifo(),
                                      std::memory_order_release);
    if (present_->swapchain_color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT && procs_.set_hdr_metadata) {
        if (hdr_st.supported) {
            window_state_.last_hdr_max_nits = hdr_st.max_nits;
            window_state_.last_hdr_fall_nits = hdr_st.max_full_frame_nits;
        }
        const VkHdrMetadataEXT md =
            make_hdr10_metadata(window_state_.last_hdr_max_nits, window_state_.last_hdr_fall_nits);
        procs_.set_hdr_metadata(device_, 1, &present_->swapchain, &md);
    }
    dlss_->fg_metering_active = false;
    if (window_state_.window) {
        const SDL_WindowFlags wf = SDL_GetWindowFlags(window_state_.window);
        const bool hidden = (wf & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN | SDL_WINDOW_OCCLUDED)) != 0;
        if (window_hidden_.exchange(hidden, std::memory_order_acq_rel) != hidden)
            log_window_change("swapchain_flags", hidden);
    }
    if (present_->timing_ok) {
        VkPresentStageFlagsEXT stages = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
        VkPresentTimingSurfaceCapabilitiesEXT ptc{VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT};
        VkSurfaceCapabilities2KHR sc2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, &ptc};
        VkPhysicalDeviceSurfaceInfo2KHR si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR, nullptr, surface_};
        if (vkGetPhysicalDeviceSurfaceCapabilities2KHR(phys_, &si, &sc2) == VK_SUCCESS && ptc.presentStageQueries)
            stages = ptc.presentStageQueries;
        if (!present_->timing.attach(device_, present_->swapchain, procs_.calibrated_timestamps, pm, stages,
                                     profile_.calibrated_host_domain)) {
            DIAG(gpu_degraded, "type=swapchain_timing");
            present_->timing_ok = false;
            display_target_vrr_.store(false, std::memory_order_release);
        } else {
            display_target_vrr_.store(present_->timing.is_vrr(), std::memory_order_release);
        }
    } else {
        display_target_vrr_.store(false, std::memory_order_release);
    }
    {
        char surface_extent[32];
        if (surface_extent_authoritative)
            std::snprintf(surface_extent, sizeof surface_extent, "%ux%u", caps.currentExtent.width,
                          caps.currentExtent.height);
        else
            std::snprintf(surface_extent, sizeof surface_extent, "any");
        const SDL_WindowFlags wf = window_state_.window ? SDL_GetWindowFlags(window_state_.window) : 0;
        DIAG(gpu_swapchain,
             "extent=%ux%u surface_extent=%s format=%d colour_space=%d mode=%s images=%u timing=%u "
             "transfer_src=%u window_px=%ux%u flags=%s",
             next_extent.width, next_extent.height, surface_extent, int(chosen.format),
             int(chosen.colorSpace), present_mode_name(pm), ni, unsigned(present_->timing_ok),
             unsigned(present_->swapchain_transfer_src), window_pixel_w_.load(std::memory_order_acquire),
             window_pixel_h_.load(std::memory_order_acquire), window_flag_names(wf).c_str());
    }
    return true;
}

void VkDeviceContext::destroy_swapchain() {
    drain_hidden_releases(/*wait_all=*/true);
    if (window_state_.window)
        SDL_EnableScreenSaver();
    low_latency_.shutdown();
    present_->swapchain_maint.destroy_all();
    for (VkSemaphore s : present_->present_done)
        if (s)
            vkDestroySemaphore(device_, s, nullptr);
    present_->present_done.clear();
    if (present_->swapchain)
        vkDestroySwapchainKHR(device_, present_->swapchain, nullptr);
    present_->swapchain = VK_NULL_HANDLE;
    present_->swapchain_images.clear();
    present_->swapchain_supported_modes.clear();
}

void VkDeviceContext::pump_window_events(int wait_timeout_ms) {
    if (!window_state_.window)
        return;
    auto show_cursor_if_hidden = [&]() {
        if (window_state_.cursor_hidden_by_host) {
            SDL_ShowCursor();
            window_state_.cursor_hidden_by_host = false;
        }
    };
    auto refresh_window_pixels = [&]() {
        int pw = 0, ph = 0;
        if (SDL_GetWindowSizeInPixels(window_state_.window, &pw, &ph) && pw > 0 && ph > 0) {
            window_pixel_w_.store(uint32_t(pw), std::memory_order_release);
            window_pixel_h_.store(uint32_t(ph), std::memory_order_release);
        }
    };
    auto handle_event = [&](const SDL_Event& ev) {
        // What of the keyboard reaches the window (rare lines: the first key, focus, F9).
        static bool first_key_seen = false;
        if (ev.type == SDL_EVENT_KEY_DOWN && !first_key_seen) {
            first_key_seen = true;
            DIAG_ALWAYS(gfx_window_input, "first_key scancode=%u", unsigned(ev.key.scancode));
        }
        if (ev.type == SDL_EVENT_WINDOW_FOCUS_GAINED || ev.type == SDL_EVENT_WINDOW_FOCUS_LOST)
            DIAG_ALWAYS(gfx_window_input, "focus=%u", unsigned(ev.type == SDL_EVENT_WINDOW_FOCUS_GAINED));
        if (ev.type == SDL_EVENT_KEY_DOWN && ev.key.scancode == SDL_SCANCODE_F9)
            DIAG_ALWAYS(gfx_window_input, "f9 repeat=%u hidden=%u text_input=%u hud_hook=%u", unsigned(ev.key.repeat),
                        unsigned((SDL_GetWindowFlags(window_state_.window) & SDL_WINDOW_HIDDEN) != 0),
                        unsigned(SDL_TextInputActive(window_state_.window)),
                        unsigned(config_.on_hud_toggle_hotkey != nullptr));
        if (ev.type == SDL_EVENT_QUIT || ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
            show_cursor_if_hidden();
            SDL_EnableScreenSaver();
            if (config_.on_window_close)
                config_.on_window_close();
            return;
        }
        // the settings menu (F10) takes the keyboard and mouse while it is open.
        const bool visible = (SDL_GetWindowFlags(window_state_.window) & SDL_WINDOW_HIDDEN) == 0;
        auto to_menu = [&](int kind, uint32_t scancode, bool down, bool repeat) {
            const int menu = config_.on_menu_input(kind, scancode, down, repeat);
            if (menu == 2 && config_.on_window_event) {
                // the game lets go of every key it holds, so nothing stays pressed behind the menu
                int n = 0;
                const bool* keys = SDL_GetKeyboardState(&n);
                for (int sc = 0; keys && sc < n; ++sc) {
                    if (!keys[sc] || sc == SDL_SCANCODE_F10)
                        continue;
                    SDL_Event up{};
                    up.type = SDL_EVENT_KEY_UP;
                    up.key.scancode = SDL_Scancode(sc);
                    up.key.key = SDL_GetKeyFromScancode(SDL_Scancode(sc), SDL_KMOD_NONE, false);
                    up.key.windowID = SDL_GetWindowID(window_state_.window);
                    up.key.down = false;
                    config_.on_window_event(&up);
                }
            }
            return menu;
        };
        // A gamepad's key for the menu (push_menu_pad_key): the menu's or nobody's, never the game's.
        if (const uint32_t pad = g_menu_pad_event.load(std::memory_order_acquire); pad && ev.type == pad) {
            if (config_.on_menu_input && visible) {
                const auto flags = uint32_t(reinterpret_cast<uintptr_t>(ev.user.data1));
                to_menu(0, uint32_t(ev.user.code), (flags & 1) != 0, (flags & 2) != 0);
            }
            return;
        }
        if (ev.type == SDL_EVENT_TEXT_INPUT && config_.on_menu_text && visible && config_.on_menu_text(ev.text.text))
            return;
        if (config_.on_menu_input && visible) {
            int menu = 0;
            if (ev.type == SDL_EVENT_KEY_DOWN || ev.type == SDL_EVENT_KEY_UP)
                menu = to_menu(0, uint32_t(ev.key.scancode), ev.type == SDL_EVENT_KEY_DOWN, ev.key.repeat);
            else if (ev.type == SDL_EVENT_MOUSE_MOTION || ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                     ev.type == SDL_EVENT_MOUSE_BUTTON_UP || ev.type == SDL_EVENT_MOUSE_WHEEL)
                menu = to_menu(1, 0, false, false);
            if (menu != 0)
                return;
        }
        // Host hotkeys on a visible window (never leaked to guest input):
        //   - Alt+Enter: borderless fullscreen toggle (direct scanout + VRR); F11 goes on to the host, whose
        //     input releases the mouse with it
        //   - F12: native PNG screenshot capture
        //   - F9 (when not typing in text entry): step the performance HUD (off, bar, fps, frame, full) when the host
        //     gave on_hud_toggle_hotkey; otherwise, with diag_hotkeys, the capture burst
        if (ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat &&
            (SDL_GetWindowFlags(window_state_.window) & SDL_WINDOW_HIDDEN) == 0) {
            if ((ev.key.scancode == SDL_SCANCODE_RETURN || ev.key.scancode == SDL_SCANCODE_KP_ENTER) &&
                (ev.key.mod & SDL_KMOD_ALT) != 0) {
                const bool is_fs = (SDL_GetWindowFlags(window_state_.window) & SDL_WINDOW_FULLSCREEN) != 0;
                if (SDL_SetWindowFullscreen(window_state_.window, !is_fs)) {
                    refresh_window_pixels();
                    swapchain_needs_recreate_.store(true, std::memory_order_release);
                }
                return;
            }
            if (ev.key.scancode == SDL_SCANCODE_F12 && config_.on_screenshot_hotkey) {
                config_.on_screenshot_hotkey();
                return;
            }
            if (ev.key.scancode == SDL_SCANCODE_F9 && !SDL_TextInputActive(window_state_.window) &&
                config_.on_hud_toggle_hotkey) {
                config_.on_hud_toggle_hotkey();
                return;
            }
            if (ev.key.scancode == SDL_SCANCODE_F9 && config_.diag_hotkeys) {
                trigger_capture_burst(12, 2);
                DIAG_ALWAYS(gfx_capture_burst,
                            "backbuf=12 pass_frames=2 conservative_barriers=%u include_uint=%u max_slices=%u packet=%u",
                            unsigned(conservative_barriers()), unsigned(config_.capture.include_uint),
                            config_.capture.max_slices, unsigned(config_.capture.dispatch_packet));
                return;
            }
            // Shift+F7 never falls through to the heavier F7 capture.
            if (ev.key.scancode == SDL_SCANCODE_F7 && (ev.key.mod & SDL_KMOD_SHIFT)) {
                if (!SDL_TextInputActive(window_state_.window) && !config_.performance_dir.empty())
                    present_capture_.toggle(config_.performance_dir);
                return;
            }
            if (ev.key.scancode == SDL_SCANCODE_F7 && config_.capture_hotkey) {
                trigger_capture_burst(0, 2);
                DIAG_ALWAYS(gfx_capture_burst, "key=f7 pass_frames=2 watch=%ux%u:%u,%u:%u,%u", config_.capture.watch_w,
                            config_.capture.watch_h, config_.capture.watch_x, config_.capture.watch_y,
                            config_.capture.watch_rx, config_.capture.watch_ry);
                return;
            }
            if (ev.key.scancode == SDL_SCANCODE_F10 && config_.diag_hotkeys) {
                const bool on = toggle_conservative_barriers();
                DIAG_ALWAYS(gfx_diag_barriers, "conservative_barriers=%u", unsigned(on));
                return;
            }
        }
        if (ev.type == SDL_EVENT_MOUSE_MOTION || ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
            ev.type == SDL_EVENT_MOUSE_WHEEL || ev.type == SDL_EVENT_TEXT_EDITING || ev.type == SDL_EVENT_TEXT_INPUT ||
            ev.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
            window_state_.last_mouse_activity_ns = SDL_GetTicksNS();
            show_cursor_if_hidden();
        }
        if (config_.on_window_event)
            config_.on_window_event(&ev);
        // gfx.window_state: the event's name, for the changes that decide what reaches the screen.
        auto event_name = [](uint32_t type) -> const char* {
            switch (type) {
            case SDL_EVENT_WINDOW_MINIMIZED:
                return "minimized";
            case SDL_EVENT_WINDOW_HIDDEN:
                return "hidden";
            case SDL_EVENT_WINDOW_OCCLUDED:
                return "occluded";
            case SDL_EVENT_WINDOW_RESTORED:
                return "restored";
            case SDL_EVENT_WINDOW_SHOWN:
                return "shown";
            case SDL_EVENT_WINDOW_EXPOSED:
                return "exposed";
            case SDL_EVENT_WINDOW_ENTER_FULLSCREEN:
                return "enter_fullscreen";
            case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN:
                return "leave_fullscreen";
            default:
                return "other";
            }
        };
        if (ev.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || ev.type == SDL_EVENT_WINDOW_RESIZED ||
            ev.type == SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED || ev.type == SDL_EVENT_WINDOW_ENTER_FULLSCREEN ||
            ev.type == SDL_EVENT_WINDOW_LEAVE_FULLSCREEN) {
            refresh_window_pixels();
            swapchain_needs_recreate_.store(true, std::memory_order_release);
            const bool fullscreen = (SDL_GetWindowFlags(window_state_.window) & SDL_WINDOW_FULLSCREEN) != 0;
            if (fullscreen != window_state_.fullscreen_said) {
                window_state_.fullscreen_said = fullscreen;
                log_window_change(event_name(ev.type), window_hidden_.load(std::memory_order_acquire));
            }
        } else if (ev.type == SDL_EVENT_WINDOW_HDR_STATE_CHANGED || ev.type == SDL_EVENT_WINDOW_DISPLAY_CHANGED) {
            const bool prev_hdr = present_->display_hdr_enabled.load(std::memory_order_acquire);
            refresh_window_hdr_state();
            if (prev_hdr != present_->display_hdr_enabled.load(std::memory_order_acquire))
                swapchain_needs_recreate_.store(true, std::memory_order_release);
            if (const SDL_DisplayID did = SDL_GetDisplayForWindow(window_state_.window);
                did != 0 && did != window_state_.display_said) {
                window_state_.display_said = did;
                const char* name = SDL_GetDisplayName(did);
                const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(did);
                DIAG(gfx_window_state, "what=screen screen=\"%s\" mode=%dx%d@%.2f density=%.2f hdr=%u",
                     quoted_field(name).c_str(), dm ? dm->w : 0, dm ? dm->h : 0, dm ? double(dm->refresh_rate) : 0.0,
                     dm ? double(dm->pixel_density) : 0.0,
                     unsigned(present_->display_hdr_enabled.load(std::memory_order_acquire)));
            }
        } else if (ev.type == SDL_EVENT_WINDOW_MINIMIZED || ev.type == SDL_EVENT_WINDOW_HIDDEN ||
                   ev.type == SDL_EVENT_WINDOW_OCCLUDED) {
            if (!window_hidden_.exchange(true, std::memory_order_acq_rel))
                log_window_change(event_name(ev.type), true);
            SDL_EnableScreenSaver();
        } else if (ev.type == SDL_EVENT_WINDOW_RESTORED || ev.type == SDL_EVENT_WINDOW_SHOWN ||
                   ev.type == SDL_EVENT_WINDOW_EXPOSED) {
            const bool was_hidden = window_hidden_.exchange(false, std::memory_order_acq_rel);
            if (was_hidden) {
                refresh_window_pixels();
                swapchain_needs_recreate_.store(true, std::memory_order_release);
                log_window_change(event_name(ev.type), false);
            }
            if ((SDL_GetWindowFlags(window_state_.window) & SDL_WINDOW_INPUT_FOCUS) != 0)
                SDL_DisableScreenSaver();
        } else if (ev.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
            SDL_EnableScreenSaver();
        } else if (ev.type == SDL_EVENT_WINDOW_FOCUS_GAINED) {
            if (!window_hidden_.load(std::memory_order_acquire))
                SDL_DisableScreenSaver();
        }
    };
    // The menu's typed text: the window's text input runs while the menu asks for it, and only then.
    auto follow_menu_text = [&]() {
        const bool want = config_.menu_text_wanted && config_.menu_text_wanted();
        if (want == window_state_.menu_text_on)
            return;
        window_state_.menu_text_on = want;
        if (want)
            SDL_StartTextInput(window_state_.window);
        else
            SDL_StopTextInput(window_state_.window);
    };
    follow_menu_text();
    // SDL's event queue is one per process, and the host may read its gamepads from the same SDL on its own thread:
    // the window takes every event but the joystick and gamepad ones (0x600..0x6ff), which stay for the host.
    if (wait_timeout_ms > 0)
        SDL_WaitEventTimeout(nullptr, wait_timeout_ms);
    SDL_PumpEvents();
    SDL_Event ev;
    for (const auto [lo, hi] : {std::pair<Uint32, Uint32>{SDL_EVENT_FIRST, SDL_EVENT_JOYSTICK_AXIS_MOTION - 1},
                                std::pair<Uint32, Uint32>{SDL_EVENT_FINGER_DOWN, SDL_EVENT_LAST}})
        while (SDL_PeepEvents(&ev, 1, SDL_GETEVENT, lo, hi) == 1)
            handle_event(ev);
    follow_menu_text();
    if (config_.after_window_events)
        config_.after_window_events(window_state_.window);
    const uint64_t now_ns = SDL_GetTicksNS();
    const bool rel_now = SDL_GetWindowRelativeMouseMode(window_state_.window);
    if (config_.cursor_policy != 0) {
        // The host's rule instead of the idle one (the relative mouse mode hides the cursor by itself).
        window_state_.was_relative_mouse = rel_now;
        window_state_.cursor_hidden_by_host = false;
        const bool shown = config_.cursor_policy == 2 || (config_.host_cursor_shown && config_.host_cursor_shown());
        if (!rel_now && SDL_CursorVisible() != shown)
            shown ? SDL_ShowCursor() : SDL_HideCursor();
        return;
    }
    if (window_state_.was_relative_mouse && !rel_now) {
        // Leaving relative mouse mode (e.g. pressing Escape to open the Pause menu): restart the idle auto-hide timer
        // and guarantee the OS pointer is immediately visible.
        window_state_.last_mouse_activity_ns = now_ns;
        show_cursor_if_hidden();
        SDL_ShowCursor();
    }
    window_state_.was_relative_mouse = rel_now;
    // Auto-hide the idle desktop pointer during controller play on a visible, focused window (restored immediately
    // on mouse movement, click, text input, or focus loss).
    const SDL_WindowFlags wf = SDL_GetWindowFlags(window_state_.window);
    const bool visible_focused = (wf & (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED | SDL_WINDOW_OCCLUDED)) == 0 &&
                                 (wf & SDL_WINDOW_INPUT_FOCUS) != 0;
    const bool kbm_keep_cursor = config_.keep_cursor_visible && config_.keep_cursor_visible();
    if (visible_focused && !rel_now && !SDL_TextInputActive(window_state_.window) && !kbm_keep_cursor) {
        if (window_state_.last_mouse_activity_ns == 0) {
            window_state_.last_mouse_activity_ns = now_ns;
        } else if (!window_state_.cursor_hidden_by_host &&
                   now_ns - window_state_.last_mouse_activity_ns >= 2'500'000'000ull) {
            SDL_HideCursor();
            window_state_.cursor_hidden_by_host = true;
        }
    } else if (!visible_focused || SDL_TextInputActive(window_state_.window) || (!rel_now && kbm_keep_cursor)) {
        show_cursor_if_hidden();
    }
}

} // namespace host::gfx
