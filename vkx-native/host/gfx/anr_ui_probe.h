#pragma once

#include "gfx/vk_backend.h"

namespace host::gfx::vk_present_detail {

// One small coherent buffer, sampled at most once a second. Only statistics
// reach the log. The last q0 retirement releases the slot even on a partial burst.
struct AnrUiProbe {
    enum Stage : unsigned { Source, Snapshot, Input, Real, RealPlane, Generated };
    static constexpr unsigned zones = 3, points = 32, samples = zones * points;
    static constexpr unsigned max_generated = 5;
    static constexpr uint64_t bytes = (Generated + 3 * max_generated) * samples * sizeof(uint32_t);
    static unsigned before(unsigned index) { return Generated + 3 * (index - 1); }
    static unsigned plane(unsigned index) { return before(index) + 2; }
    static unsigned after(unsigned index) { return before(index) + 1; }

    explicit AnrUiProbe(vk_detail::DumpSlot& buffer) : slot(buffer) { slot.in_use.store(true); }
    ~AnrUiProbe() { slot.in_use.store(false, std::memory_order_release); }
    AnrUiProbe(const AnrUiProbe&) = delete;
    AnrUiProbe& operator=(const AnrUiProbe&) = delete;

    void sample(VkCommandBuffer cmd, unsigned stage, VkImage image, VkImageLayout layout,
                uint32_t x, uint32_t y, uint32_t width, uint32_t height) const;
    void report(uint64_t frame, unsigned count, VkFormat format) const;
    vk_detail::DumpSlot& slot;
};

} // namespace host::gfx::vk_present_detail
