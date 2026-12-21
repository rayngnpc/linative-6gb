#include <mutex>
#include "gfx/vk_debug_labels.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "diag/diag.h"
#include "gfx/vk_backend.h"

namespace host::gfx {

void DebugLabels::load(VkInstance instance, bool extension_enabled, bool requested) {
    begin_ = loaded_begin_ = nullptr;
    end_ = loaded_end_ = nullptr;
    set_name_ = nullptr;
    if (!requested)
        return;
    if (!extension_enabled) {
        DIAG(gpu_degraded, "type=debug_labels why=no_VK_EXT_debug_utils");
        return;
    }
    loaded_begin_ = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
        vkGetInstanceProcAddr(instance, "vkCmdBeginDebugUtilsLabelEXT"));
    loaded_end_ =
        reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(vkGetInstanceProcAddr(instance, "vkCmdEndDebugUtilsLabelEXT"));
    set_name_ = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
        vkGetInstanceProcAddr(instance, "vkSetDebugUtilsObjectNameEXT"));
    if (!loaded_begin_ || !loaded_end_) {
        DIAG(gpu_degraded, "type=debug_labels why=no_entry_points");
        loaded_begin_ = nullptr;
        loaded_end_ = nullptr;
        return;
    }
    begin_ = loaded_begin_;
    end_ = loaded_end_;
}

void DebugLabels::begin_text(VkCommandBuffer cb, const char* fmt, ...) const {
    char text[64];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(text, sizeof text, fmt, ap);
    va_end(ap);
    VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    label.pLabelName = text;
    begin_(cb, &label);
}

void DebugLabels::name(VkDevice device, VkObjectType type, uint64_t handle, const char* fmt, ...) const {
    if (!set_name_ || !handle)
        return;
    char text[64];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(text, sizeof text, fmt, ap);
    va_end(ap);
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = text;
    set_name_(device, &info);
}

void DebugLabels::set_commands_for_test(PFN_vkCmdBeginDebugUtilsLabelEXT begin, PFN_vkCmdEndDebugUtilsLabelEXT end) {
    if (!loaded_begin_)
        return; // off stays off
    begin_ = begin ? begin : loaded_begin_;
    end_ = end ? end : loaded_end_;
}

// ---------------------------------------------------------------- the device's marks
void VkDeviceContext::open_segment_marks_cold(VkCommandBuffer cb, uint32_t rec_id, uint32_t seg, bool begin_range,
                                              uint32_t pass, uint64_t frame) const {
    char name[40];
    std::snprintf(name, sizeof name, "list r%u s%u", rec_id, seg);
    debug_labels_.begin(cb, "%s", name);
    if (begin_range && nvperf_.ranges()) {
        // Stable across frames (perf-frametime): p<pass>#<n>, n counting the pass's segments recorded in this frame.
        static std::mutex mu;
        static uint64_t at_frame = ~uint64_t(0);
        static uint32_t count[257];
        const uint32_t p = pass < 256u ? pass : 256u;
        uint32_t n;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (frame != at_frame) {
                std::memset(count, 0, sizeof count);
                at_frame = frame;
            }
            n = count[p]++;
        }
        char stable[40];
        if (p < 256u)
            std::snprintf(stable, sizeof stable, "p%u#%u", p, n);
        else
            std::snprintf(stable, sizeof stable, "pX#%u", n);
        nvperf_.push_range(cb, stable);
    }
}

void VkDeviceContext::close_segment_marks_cold(VkCommandBuffer cb, bool end_range) const {
    if (end_range && nvperf_.ranges())
        nvperf_.pop_range(cb);
    debug_labels_.end(cb);
}

// Queues and the timeline semaphores by their role (vk_init, once they exist).
void VkDeviceContext::name_debug_objects() const {
    if (!debug_labels_.on())
        return;
    for (uint32_t q = 0; q < vk_queue_count_; ++q) {
        debug_labels_.name(device_, VK_OBJECT_TYPE_QUEUE, uint64_t(reinterpret_cast<uintptr_t>(queues_[q])),
                           "queue q%u", q);
        debug_labels_.name(device_, VK_OBJECT_TYPE_SEMAPHORE, uint64_t(timelines_[q]), "timeline q%u", q);
        if (dedicated_compute())
            debug_labels_.name(device_, VK_OBJECT_TYPE_SEMAPHORE, uint64_t(submit_bufs_.family_bridge[q]),
                               "family bridge q%u", q);
    }
    debug_labels_.name(device_, VK_OBJECT_TYPE_SEMAPHORE, uint64_t(completion_.wake_sem), "completion wake");
}

} // namespace host::gfx
