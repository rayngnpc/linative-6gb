#pragma once
#include <array>
#include <atomic>
#include <mutex>
#include <vulkan/vulkan.h>

namespace host::gfx {
// Simulation can lead rendering, and the display worker can drop superseded frames.
// Carry the INPUT index through the real PresentX, not a count of swapchain presents.
class AntiLag {
    struct Pair {
        uint64_t game = ~0ull, index = 0;
    };
    std::array<Pair, 32> pending_{};
    std::mutex mutex_;
    std::atomic<uint64_t> rendered_{0};
    uint64_t next_ = 0, last_ = 0;
    PFN_vkAntiLagUpdateAMD update_ = nullptr;
    VkDevice device_ = VK_NULL_HANDLE;

    void send(VkAntiLagStageAMD stage, uint64_t index) const {
        VkAntiLagPresentationInfoAMD info{VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD, nullptr, stage, index};
        // The game clock already enforces the cap. Don't add another driver-side frame limiter.
        VkAntiLagDataAMD data{VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD, nullptr, VK_ANTI_LAG_MODE_ON_AMD, 0, &info};
        update_(device_, &data);
    }

  public:
    void attach(VkDevice device, PFN_vkAntiLagUpdateAMD update) {
        device_ = device;
        update_ = update;
    }
    bool active() const { return update_ != nullptr; }
    void input(uint64_t frame) {
        if (!active() || frame == ~0ull)
            return;
        uint64_t index;
        {
            std::lock_guard lock(mutex_);
            auto& p = pending_[frame % pending_.size()];
            if (p.game == frame)
                return;
            index = ++next_;
            p = {frame, index};
        }
        // May wait for the GPU. Never hold a shared lock across the INPUT call.
        send(VK_ANTI_LAG_STAGE_INPUT_AMD, index);
    }
    void render(uint64_t frame) {
        if (!active())
            return;
        std::lock_guard lock(mutex_);
        auto& p = pending_[frame % pending_.size()];
        rendered_.store(p.game == frame ? p.index : 0, std::memory_order_release);
    }
    uint64_t claim() { return active() ? rendered_.exchange(0, std::memory_order_acq_rel) : 0; }
    void present(uint64_t index) {
        // Display worker only. No marker for a menu without an INPUT, a retry or a generated frame.
        if (!active() || index <= last_)
            return;
        last_ = index;
        send(VK_ANTI_LAG_STAGE_PRESENT_AMD, index);
    }
    void shutdown() {
        if (active() && next_) {
            VkAntiLagDataAMD data{VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD, nullptr, VK_ANTI_LAG_MODE_OFF_AMD, 0, nullptr};
            update_(device_, &data);
        }
        update_ = nullptr;
    }
};
} // namespace host::gfx
