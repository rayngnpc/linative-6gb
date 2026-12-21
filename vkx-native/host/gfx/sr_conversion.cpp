#include "gfx/sr_conversion.h"

namespace host::gfx::vendor_sr {
namespace {
constexpr VkFormat half = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr auto src = VK_IMAGE_USAGE_TRANSFER_SRC_BIT, dst = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr auto sample = VK_IMAGE_USAGE_SAMPLED_BIT, store = VK_IMAGE_USAGE_STORAGE_BIT;
constexpr auto read = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, write = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
constexpr auto from = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
constexpr auto to = VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;

bool has(VkPhysicalDevice gpu, VkFormat format, VkFormatFeatureFlags needed) {
    VkFormatProperties props;
    vkGetPhysicalDeviceFormatProperties(gpu, format, &props);
    return (props.optimalTilingFeatures & needed) == needed;
}

void blit(VkCommandBuffer cmd, VkImage from, uint32_t sx, uint32_t sy, VkImage to, uint32_t dx, uint32_t dy, Size s) {
    VkImageBlit region{};
    region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[0] = {int32_t(sx), int32_t(sy), 0};
    region.srcOffsets[1] = {int32_t(sx + s.width), int32_t(sy + s.height), 1};
    region.dstOffsets[0] = {int32_t(dx), int32_t(dy), 0};
    region.dstOffsets[1] = {int32_t(dx + s.width), int32_t(dy + s.height), 1};
    vkCmdBlitImage(cmd, from, VK_IMAGE_LAYOUT_GENERAL, to, VK_IMAGE_LAYOUT_GENERAL, 1, &region, VK_FILTER_NEAREST);
}
} // namespace

bool Surfaces::supports(bool intel) const {
    if (!supported_color(color.format) || !supported_color(output.format) ||
        motion.format != VK_FORMAT_R16G16_SFLOAT || (depth.format != VK_FORMAT_R32_SFLOAT &&
        depth.format != VK_FORMAT_D32_SFLOAT && depth.format != VK_FORMAT_D32_SFLOAT_S8_UINT))
        return false;
    return (color.usage & (intel && color.format == half ? sample : src)) &&
           (depth.usage & (intel ? sample : src)) && (motion.usage & (intel ? sample : src)) &&
           (output.usage & (intel && output.format == half ? store : dst));
}

// FFX binds the guest views directly. A valid transfer path does not imply
// those views can be sampled or stored through (notably EXTENDED_USAGE images).
bool Surfaces::supports_fsr(VkPhysicalDevice gpu) const {
    for (auto s : {color, depth, motion})
        if (!(s.usage & sample) || !has(gpu, s.format, read)) return false;
    auto format = output.format;
    if (format == VK_FORMAT_R8G8B8A8_SRGB) format = VK_FORMAT_R8G8B8A8_UNORM;
    if (format == VK_FORMAT_B8G8R8A8_SRGB) format = VK_FORMAT_B8G8R8A8_UNORM;
    return (output.usage & store) && has(gpu, format, write);
}

Conversion::Plane::~Plane() {
    if (resource.view) vkDestroyImageView(device, resource.view, nullptr);
    if (resource.image) vkDestroyImage(device, resource.image, nullptr);
    if (memory) vkFreeMemory(device, memory, nullptr);
}
bool Conversion::Plane::create(VkPhysicalDevice gpu, VkDevice dev, Size size, bool output) {
    device = dev;
    resource.width = size.width;
    resource.height = size.height;
    resource.format = half;
    resource.read_write = output;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.extent = {size.width, size.height, 1};
    ci.format = half;
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = output ? store | src : sample | dst;
    if (vkCreateImage(dev, &ci, nullptr, &resource.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, resource.image, &req);
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(gpu, &props);
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = resource.image;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dedicated};
    alloc.allocationSize = req.size;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if (!(req.memoryTypeBits & (1u << i)) || !(props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            continue;
        alloc.memoryTypeIndex = i;
        if (vkAllocateMemory(dev, &alloc, nullptr, &memory) == VK_SUCCESS) break;
    }
    if (!memory || vkBindImageMemory(dev, resource.image, memory, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    v.image = resource.image;
    v.viewType = VK_IMAGE_VIEW_TYPE_2D;
    v.format = half;
    v.subresourceRange = resource.subresource_range;
    return vkCreateImageView(dev, &v, nullptr, &resource.view) == VK_SUCCESS;
}

bool Conversion::prepare(VkPhysicalDevice gpu, VkDevice dev, Config c, Surfaces s, bool intel, std::string& why) {
    if (!s.supports(intel)) {
        why = "unsupported SR image format or missing image usage";
        return false;
    }
    const bool copy_in = s.color.format != half, copy_out = s.output.format != half;
    if (!has(gpu, half, read | write) ||
        ((!intel || copy_in) && (!has(gpu, s.color.format, from) || !has(gpu, half, to))) ||
        ((!intel || copy_out) && (!has(gpu, s.output.format, to) || !has(gpu, half, from)))) {
        why = "required SR color or output format features unavailable";
        return false;
    }
    if (intel && (!has(gpu, s.motion.format, read) || !has(gpu, s.depth.format, read))) {
        why = "XeSS depth or motion view cannot be sampled";
        return false;
    }
    // M's canonical color and motion planes can be half or full float depending
    // on the model. Depth/stencil uses a buffer copy of the D32 aspect, not a blit.
    if (!intel && (!has(gpu, s.motion.format, from | to | read) || !has(gpu, VK_FORMAT_R32G32_SFLOAT, to | read) ||
                   !has(gpu, VK_FORMAT_R32G32B32A32_SFLOAT, to | read) || !has(gpu, VK_FORMAT_R32_SFLOAT, to | read) ||
                   !has(gpu, s.depth.format, s.depth.format == VK_FORMAT_R32_SFLOAT ? from : VK_FORMAT_FEATURE_TRANSFER_SRC_BIT))) {
        why = "preset M canonical input format features unavailable";
        return false;
    }
    if (intel && ((copy_in && !color_.create(gpu, dev, c.capacity, false)) ||
                  (copy_out && !output_.create(gpu, dev, c.output, true)))) {
        why = "XeSS RGBA16F conversion image allocation failed";
        return false;
    }
    surfaces_ = s;
    config_ = c;
    return true;
}

bool Conversion::prepare_output(VkPhysicalDevice gpu, VkDevice dev, Size size, Surface output) {
    config_.output = size;
    return (output.usage & dst) && has(gpu, output.format, to) && has(gpu, half, write | from) &&
           output_.create(gpu, dev, size, true);
}

bool Conversion::accepts(const DlssSrEvalParams& p) const {
    auto matches = [](const DlssImageResource& r, Surface s) {
        return r.format == s.format && r.current_layout == VK_IMAGE_LAYOUT_GENERAL && r.restore_layout == VK_IMAGE_LAYOUT_GENERAL;
    };
    return matches(p.color, surfaces_.color) && matches(p.depth, surfaces_.depth) &&
           matches(p.motion_vectors, surfaces_.motion) && matches(p.output, surfaces_.output) &&
           inputs(config_, p, active(p));
}

void Conversion::begin(VkCommandBuffer cmd, DlssSrEvalParams& p) const {
    VkImageMemoryBarrier barriers[2]{};
    uint32_t count = 0;
    for (const auto* plane : {&color_, &output_}) {
        if (!plane->resource.image) continue;
        auto& b = barriers[count++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        // Contents are dead but the previous frame may still be sampling or
        // copying from this plane. Order the discard after those accesses.
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = plane->resource.image;
        b.subresourceRange = plane->resource.subresource_range;
    }
    if (!count) return;
    VkMemoryBarrier guest{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    guest.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    guest.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &guest, 0, nullptr, count, barriers);
    if (color_.resource.image) {
        Size size = active(p);
        blit(cmd, p.color.image, p.color_subrect_x, p.color_subrect_y, color_.resource.image, 0, 0, size);
        p.color = color_.resource;
        p.color_subrect_x = p.color_subrect_y = 0;
        p.render_subrect_width = size.width;
        p.render_subrect_height = size.height;
    }
    if (output_.resource.image) {
        p.output = output_.resource;
        p.output_subrect_x = p.output_subrect_y = 0;
    }
}
void Conversion::finish(VkCommandBuffer cmd, const DlssSrEvalParams& guest) const {
    if (!output_.resource.image) return;
    blit(cmd, output_.resource.image, 0, 0, guest.output.image, guest.output_subrect_x, guest.output_subrect_y, config_.output);
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}
} // namespace host::gfx::vendor_sr
