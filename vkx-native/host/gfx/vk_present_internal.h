#pragma once

// Private state and helpers shared exclusively among the presentation translation units
// (vk_present.cpp, vk_present_produce.cpp, vk_present_display.cpp, vk_present_dump.cpp).

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "gfx/vk_backend.h"
#include "gfx/vk_present_state.h"

namespace host::gfx {

struct VkDeviceContext::FrameDumpState {
    static constexpr uint32_t kDumpRingSlots = 4;
    static constexpr uint32_t kHealthRingSlots = 3;

    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    void* staging_map = nullptr;
    uint64_t staging_cap = 0;

    vk_detail::DumpSlot anr_ui{};
    uint64_t anr_ui_next_ns = 0;
    uint32_t anr_snapshot_reported = 0;
    vk_detail::DumpSlot dump_ring[kDumpRingSlots]{};
    uint32_t dump_cursor = 0;
    vk_detail::DumpSlot health_ring[kHealthRingSlots]{};
    uint32_t health_cursor = 0;
    bool dump_at_missing_dir_warned = false;
    std::string dump_dir;
    uint64_t dump_every = 100;
    uint64_t dump_latest_every = 25;
    bool dump_env_loaded = false;
    std::mutex dump_mutex;
    std::condition_variable dump_cv;
    std::mutex screenshot_mutex;
    std::string pending_screenshot_path;
    // take_screenshot (the title's photo mode): the paths callers wait for, and how each ended (0 written, -2 not).
    std::condition_variable screenshot_cv;
    std::unordered_set<std::string> screenshot_waiting;
    std::unordered_map<std::string, int32_t> screenshot_results;
    std::condition_variable dump_idle_cv;
    std::deque<vk_detail::DumpJob> dump_queue;
    uint32_t dump_writing = 0;
    bool stop_dump_writer = false;
    std::thread dump_writer_thread;
};

namespace vk_present_detail {

inline void cmd_image_barrier(VkCommandBuffer cmd, const VkImageMemoryBarrier2& b) noexcept {
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

inline void cmd_copy_to_host_barrier(VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier2 vis{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    vis.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    vis.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    vis.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    vis.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &vis;
    vkCmdPipelineBarrier2(cmd, &dep);
}

PresentedImageReadback unpack_readback(const uint8_t* px, uint32_t w, uint32_t h, VkFormat fmt);
void write_ppm_rgb_from_pixels(const std::string& path, uint32_t tw, uint32_t th, const uint8_t* px, bool bgra,
                               VkFormat fmt = VK_FORMAT_UNDEFINED);
// True when the PNG was written. pq_paper_white_nits > 0: the pixels are HDR10 (PQ, Rec.2020) and are tone mapped to
// sRGB with that paper white (screenshot_tonemap.h).
bool write_png_rgba_from_pixels(const std::string& path, uint32_t tw, uint32_t th, const uint8_t* px, bool bgra,
                                VkFormat fmt = VK_FORMAT_UNDEFINED, float pq_paper_white_nits = 0.0f);

// Attaches `fn` to the first in-flight q0 Retire entry with `vk_serial >= target_serial` so `fn` runs on
// `gfx_completion` strictly after q0 completes `target_serial` without blocking the caller.
// Returns true if deferred (consuming `fn`); returns false if `target_serial` is already retired (or 0 / device lost /
// completion thread inactive), leaving `fn` intact for the caller to run directly.
inline bool try_defer_on_q0_retire(vk_detail::CompletionState& completion, uint64_t target_serial,
                                   const std::atomic<uint64_t>& q0_completed, const std::atomic<bool>& device_lost,
                                   bool async_completion_active, std::function<void()>& fn) {
    if (target_serial == 0 || device_lost.load(std::memory_order_acquire) ||
        q0_completed.load(std::memory_order_acquire) >= target_serial || !async_completion_active) {
        return false;
    }
    std::lock_guard<std::mutex> lk(completion.mutex);
    if (device_lost.load(std::memory_order_acquire) || q0_completed.load(std::memory_order_acquire) >= target_serial)
        return false;
    for (vk_detail::Retire& r : completion.in_flight[0]) {
        if (r.vk_serial >= target_serial) {
            r.callbacks.push_back(std::move(fn));
            return true;
        }
    }
    return false;
}

} // namespace vk_present_detail

} // namespace host::gfx
