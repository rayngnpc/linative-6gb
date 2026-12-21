#pragma once

// VK_EXT_debug_utils labels and object names for GPU tools (Nsight Graphics/Systems, RenderDoc), opt-in with
// DiagConfig::debug_labels (GFX_DEBUG_LABELS=1). Labels use the timeline's stable ids, so a span in a capture joins the
// run's own records:
//
//   list r<rec> s<seg>    a recorded segment command buffer: rec is the recording's id (Recording::diag_rec_id, the
//                         id breadcrumbs, fault history and op dumps use), seg its segment index. Baked into the
//                         recording, so every replay of the list carries the same label.
//   fixup t<ticket>       the host's own command buffers, by the submission ticket they belong to;
//   rt t<ticket>          (RT builds), present f<frame> (the present blit, frame as tl::frame_mark numbers it)
//   queue q<n>, timeline q<n>, ...   queue and semaphore object names
//
// Off (the default): no instance extension, and each command buffer pays one predictable branch (on()), never one
// per operation. When on and the instance lacks VK_EXT_debug_utils, a gpu.degraded event says so and labels stay off.

#include <vulkan/vulkan.h>

#include <cstdint>

namespace host::gfx {

class DebugLabels {
  public:
    // After vkCreateInstance (with VK_EXT_debug_utils enabled when requested): loads the entry points when
    // `requested`; on() from here.
    void load(VkInstance instance, bool extension_enabled, bool requested);
    bool on() const noexcept { return begin_ != nullptr; }

    // A label around a command buffer's contents, printf-style name (at most 63 characters). Balanced within one
    // command buffer: begin right after vkBeginCommandBuffer, end right before vkEndCommandBuffer, outside rendering.
    template <class... A> void begin(VkCommandBuffer cb, const char* fmt, A... a) const {
        if (__builtin_expect(on(), 0))
            begin_text(cb, fmt, a...);
    }
    void end(VkCommandBuffer cb) const {
        if (on())
            end_(cb);
    }
    // An object's name (queues, semaphores).
    void name(VkDevice device, VkObjectType type, uint64_t handle, const char* fmt, ...) const
        __attribute__((format(printf, 5, 6)));

    // Tests: replace the command entry points while on (null restores the loaded ones); off stays off.
    void set_commands_for_test(PFN_vkCmdBeginDebugUtilsLabelEXT begin, PFN_vkCmdEndDebugUtilsLabelEXT end);

  private:
    void begin_text(VkCommandBuffer cb, const char* fmt, ...) const __attribute__((format(printf, 3, 4)));
    PFN_vkCmdBeginDebugUtilsLabelEXT begin_ = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT end_ = nullptr;
    PFN_vkSetDebugUtilsObjectNameEXT set_name_ = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT loaded_begin_ = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT loaded_end_ = nullptr;
};

} // namespace host::gfx
