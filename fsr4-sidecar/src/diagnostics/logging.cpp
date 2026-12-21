// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 fsr4-vk contributors.
// See LICENSE in the project root.

#include "diagnostics/diagnostics.hpp"
#include "runtime/frame.hpp"
#include "runtime/resources.hpp"

#include <ctime>
#include <fstream>
#include <iomanip>
#include <locale>
#include <mutex>
#include <sstream>

#include <cstdio>

namespace fsr4log {
void pipelineCreated(const char* name, Clock::time_point start) noexcept {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    std::fprintf(stderr, "INFO FSR 4 pipeline created: pipeline=%s create_us=%lld\n", name, static_cast<long long>(us));
}

std::string hexValue(std::uint64_t value) {
    std::ostringstream result;
    result.imbue(std::locale::classic());
    result << "0x" << std::hex << value;
    return result.str();
}

std::string vulkanFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_UNDEFINED:
        return "VK_FORMAT_UNDEFINED";
    case VK_FORMAT_R8_UNORM:
        return "VK_FORMAT_R8_UNORM";
    case VK_FORMAT_R8_UINT:
        return "VK_FORMAT_R8_UINT";
    case VK_FORMAT_R8G8_UNORM:
        return "VK_FORMAT_R8G8_UNORM";
    case VK_FORMAT_R8G8B8A8_UNORM:
        return "VK_FORMAT_R8G8B8A8_UNORM";
    case VK_FORMAT_R8G8B8A8_SNORM:
        return "VK_FORMAT_R8G8B8A8_SNORM";
    case VK_FORMAT_B8G8R8A8_UNORM:
        return "VK_FORMAT_B8G8R8A8_UNORM";
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return "VK_FORMAT_A2B10G10R10_UNORM_PACK32";
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return "VK_FORMAT_B10G11R11_UFLOAT_PACK32";
    case VK_FORMAT_R16_SFLOAT:
        return "VK_FORMAT_R16_SFLOAT";
    case VK_FORMAT_R16G16_SFLOAT:
        return "VK_FORMAT_R16G16_SFLOAT";
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return "VK_FORMAT_R16G16B16A16_SFLOAT";
    case VK_FORMAT_R32_SFLOAT:
        return "VK_FORMAT_R32_SFLOAT";
    case VK_FORMAT_R32_UINT:
        return "VK_FORMAT_R32_UINT";
    case VK_FORMAT_R32G32_SFLOAT:
        return "VK_FORMAT_R32G32_SFLOAT";
    case VK_FORMAT_D32_SFLOAT:
        return "VK_FORMAT_D32_SFLOAT";
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return "VK_FORMAT_D24_UNORM_S8_UINT";
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return "VK_FORMAT_D32_SFLOAT_S8_UINT";
    case VK_FORMAT_R16G16_SNORM:
        return "VK_FORMAT_R16G16_SNORM";
    case VK_FORMAT_R16G16_UNORM:
        return "VK_FORMAT_R16G16_UNORM";
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return "VK_FORMAT_E5B9G9R9_UFLOAT_PACK32";
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return "VK_FORMAT_R32G32B32A32_SFLOAT";
    case VK_FORMAT_R16_UNORM:
        return "VK_FORMAT_R16_UNORM";
    case VK_FORMAT_R16_SNORM:
        return "VK_FORMAT_R16_SNORM";
    case VK_FORMAT_R16_UINT:
        return "VK_FORMAT_R16_UINT";
    case VK_FORMAT_R8G8_UINT:
        return "VK_FORMAT_R8G8_UINT";
    case VK_FORMAT_R8G8B8A8_SRGB:
        return "VK_FORMAT_R8G8B8A8_SRGB";
    case VK_FORMAT_B8G8R8A8_SRGB:
        return "VK_FORMAT_B8G8R8A8_SRGB";

    default:
        return "VkFormat(" + std::to_string(static_cast<int>(format)) + ")";
    }
}

std::string memoryProperties(VkMemoryPropertyFlags flags) {
    std::string result;
    const auto add = [&](VkMemoryPropertyFlags bit, const char* name) {
        if ((flags & bit) != 0) {
            if (!result.empty()) {
                result += '|';
            }
            result += name;
        }
    };
    add(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "device-local");
    add(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, "host-visible");
    add(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, "host-coherent");
    add(VK_MEMORY_PROPERTY_HOST_CACHED_BIT, "host-cached");
    add(VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, "lazily-allocated");
    add(VK_MEMORY_PROPERTY_PROTECTED_BIT, "protected");

    // Include the numeric mask so unknown flags remain visible.
    return (result.empty() ? (flags == 0 ? "none" : "unknown") : result) + " (" + hexValue(flags) +
           ")";
}

const char* descriptorSetName(uint32_t set_index) {
    using namespace fsr4runtime;
    switch (set_index) {
    case descriptor_set::sampled_images:
        return "sampled-images";
    case descriptor_set::model_reads:
        return "model-reads";
    case descriptor_set::samplers:
        return "samplers";
    case descriptor_set::storage_images:
        return "storage-images";
    case descriptor_set::model_writes:
        return "model-writes";
    case descriptor_set::uniform_buffers:
        return "uniform-buffers";
    default:
        return "unknown";
    }
}

std::string describeImage(uint64_t frame, std::string_view role, const fsr4_411::Image& image) {
    std::ostringstream message;
    message << "[resource] frame=" << frame << " role=" << role
            << " present=" << (image.image ? "yes" : "no");

    if (image.image) {
        message << " image=" << handle(image.image) << " view=" << handle(image.view)
                << " format=" << vulkanFormat(image.format) << " active_size=" << image.width << 'x'
                << image.height
                << " backing_size=" << (image.resource_width ? image.resource_width : image.width)
                << 'x' << (image.resource_height ? image.resource_height : image.height)
                << " aspect_flags=" << hexValue(image.aspect);
    }

    return message.str();
}
} // namespace fsr4log
namespace fsr4runtime { void log(const std::string&, fsr4log::Level) noexcept {} }
