// Exercise the real sampled-view cache and recording failures without a device. These Vulkan entry points are
// local to this test binary. Pipeline creation fails before recording; the slot is already in TRANSFER_DST.
#include "diag/diag.h"
#include "gfx/interface_plane_draw.h"
#include "gfx/vk_backend.h"

#include <cstdio>
#include <memory>
#include <string>

namespace {
VkFormat sampled = VK_FORMAT_UNDEFINED;
bool reject_view = false;
int attempts = 0;
int failures = 0;
void check(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    failures += !ok;
}

template <class F> void skipped_once(const char* reason, F attempt) {
    const auto fd = host::os::memory_file();
    diag::set_events_fd_for_test(fd);
    const bool first = attempt();
    const bool again = attempt();
    diag::set_events_fd_for_test(-1);
    const std::string log = host::os::read_all(fd);
    host::os::close(fd);
    const std::string event = " gpu.interface_plane_skipped ";
    const auto at = log.find(event);
    check(reason, !first && !again && at != log.npos && log.find(event, at + 1) == log.npos &&
                  log.find(std::string("reason=") + reason + " ", at) != log.npos);
}
} // namespace

extern "C" {
void vkGetPhysicalDeviceFormatProperties2(VkPhysicalDevice, VkFormat, VkFormatProperties2* out) {
    static_cast<VkFormatProperties3*>(out->pNext)->optimalTilingFeatures =
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
}
VkResult vkCreateImageView(VkDevice, const VkImageViewCreateInfo* info, const VkAllocationCallbacks*, VkImageView* out) {
    sampled = info->format;
    if (reject_view)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    *out = reinterpret_cast<VkImageView>(1);
    return VK_SUCCESS;
}
void vkDestroyImageView(VkDevice, VkImageView, const VkAllocationCallbacks*) {}
VkResult vkCreateSampler(VkDevice, const VkSamplerCreateInfo*, const VkAllocationCallbacks*, VkSampler* out) {
    *out = reinterpret_cast<VkSampler>(1);
    return VK_SUCCESS;
}
VkResult vkCreateDescriptorSetLayout(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*,
                                     VkDescriptorSetLayout* out) {
    *out = reinterpret_cast<VkDescriptorSetLayout>(1);
    return VK_SUCCESS;
}
VkResult vkCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*,
                                VkPipelineLayout* out) {
    *out = reinterpret_cast<VkPipelineLayout>(1);
    return VK_SUCCESS;
}
VkResult vkCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule* out) {
    *out = reinterpret_cast<VkShaderModule>(1);
    return VK_SUCCESS;
}
void vkDestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {}
VkResult vkCreateGraphicsPipelines(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*,
                                   const VkAllocationCallbacks*, VkPipeline*) {
    ++attempts;
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}
}

int main() {
    using namespace host::gfx;
    auto ctx = std::make_unique<VkDeviceContext>();
    InterfacePlaneDraw draw;
    auto* image = new Image(ctx.get());
    image->format = VK_FORMAT_R8G8B8A8_UNORM;
    image->image = reinterpret_cast<VkImage>(1);
    auto source = [&] { return draw.source_view(*ctx, *image, true); };
    skipped_once("uninitialized", source);
    image->initialized = true;
    skipped_once("empty_destination", [&] { return draw.source_view(*ctx, *image, false); });
    skipped_once("not_sampled", source);
    image->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    reject_view = true;
    skipped_once("no_view", source);
    reject_view = false;
    check("stock_rgba8", source() && sampled == VK_FORMAT_R8G8B8A8_UNORM);
    image->image = VK_NULL_HANDLE;
    image->release();

    image = new Image(ctx.get());
    image->image = reinterpret_cast<VkImage>(2);
    image->format = VK_FORMAT_R8G8B8A8_SRGB;
    image->initialized = true;
    image->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    skipped_once("no_unorm_view", source);
    image->create_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    sampled = VK_FORMAT_UNDEFINED;
    InterfacePlane plane;
    plane.view = source();
    check("srgb_reads_encoded_values", plane.view && sampled == VK_FORMAT_R8G8B8A8_UNORM);
    check("bgra_srgb_sibling", unorm_view_format(VK_FORMAT_B8G8R8A8_SRGB) == VK_FORMAT_B8G8R8A8_UNORM);
    plane.area = {{0, 0}, {2560, 1440}};
    PerfHudTarget target{VK_NULL_HANDLE, VK_FORMAT_B8G8R8A8_UNORM, 2560, 1440};
    VkImageView attachment = VK_NULL_HANDLE;
    auto record = [&] {
        return draw.record(*ctx, VK_NULL_HANDLE, target, attachment, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, 0, plane);
    };
    skipped_once("target_view", record);
    attachment = reinterpret_cast<VkImageView>(3);
    skipped_once("pipeline", record);
    target.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    check("pipeline_failure_is_per_format", !record() && attempts == 2);
    image->image = VK_NULL_HANDLE;
    image->release();
    return failures ? 1 : 0;
}
