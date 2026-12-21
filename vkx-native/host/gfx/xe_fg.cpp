#include "gfx/xe_fg.h"
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <map>

namespace host::gfx {
namespace {
struct Frame {
    uint32_t flags;
    float fov, near_z, far_z, jitter[2], scale[2];
};
struct Tensor {
    uint32_t w, h, layers, format;
    const void *data;
    size_t bytes;
};
struct Binding {
    uint32_t slot, type, index, array;
};
struct Command {
    uint32_t id, groups[3], count, push_bytes;
    const uint32_t *words;
    size_t word_count;
    const uint32_t *push;
    const uint32_t *sampler;
    Binding bindings[17];
};
static_assert(sizeof(Command) == 328 && sizeof(Tensor) == 32 && sizeof(Frame) == 32);
using Create = void *(*)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
using Consume = int (*)(void *, const Tensor *, size_t, const Command *, size_t);
using Record = int (*)(void *, const Frame *, void *, Consume);
using Destroy = void (*)(void *);
struct Callbacks {
    Create create;
    Record record;
    Destroy destroy;
};
Callbacks api{}; // installed by the loader before device creation

VkFormat format(uint32_t f) {
    switch (f) {
    case 28:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case 24:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 3:
        return VK_FORMAT_R32G32B32A32_UINT;
    case 17:
        return VK_FORMAT_R32G32_UINT;
    case 52:
        return VK_FORMAT_R8G8_SINT;
    case 61:
        return VK_FORMAT_R8_UNORM;
    case 41:
        return VK_FORMAT_R32_SFLOAT;
    default:
        return VK_FORMAT_UNDEFINED;
    }
}
void barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = b.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
}
struct Resource {
    VkBuffer buffer{};
    VkDeviceSize size{};
    VkImage image{};
    VkImageView view{}, array{};
    VkFormat fmt{};
    bool uploaded = false;
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    uint32_t w{}, h{};
};
struct Pipeline {
    VkPipeline pipeline{};
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    VkSampler sampler{};
};
struct Slab {
    VkDeviceMemory memory{};
    VkDeviceSize size{}, used{};
    uint32_t type{};
    bool image{};
};
} // namespace

extern "C" void vkx_set_xefg_worker(Create create, Record record, Destroy destroy) { api = {create, record, destroy}; }

struct XeFg::State {
    VkDevice device{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceProperties props{};
    std::vector<Slab> slabs;
    std::map<unsigned, Pipeline> pipelines;
    std::map<unsigned, Resource> resources;
    Resource history[3]{}, noise{};
    VkImageView external[8]{};
    VkCommandBuffer cmd{};
    void *model{};
    uint32_t w{}, h{}, rw{}, rh{};
    VkFormat color{}, depth{};
    Frame previous{};
    uint64_t last{};
    bool first = true, failed = false, announced = false;

    ~State() {
        if (model)
            api.destroy(model);
        for (auto &[id, p] : pipelines) {
            vkDestroyPipeline(device, p.pipeline, nullptr);
            vkDestroyPipelineLayout(device, p.layout, nullptr);
            vkDestroyDescriptorSetLayout(device, p.set, nullptr);
            vkDestroySampler(device, p.sampler, nullptr);
        }
        auto release = [&](Resource &r) {
            vkDestroyImageView(device, r.array, nullptr);
            vkDestroyImageView(device, r.view, nullptr);
            vkDestroyImage(device, r.image, nullptr);
            vkDestroyBuffer(device, r.buffer, nullptr);
        };
        for (auto &[id, r] : resources)
            release(r);
        for (auto &r : history)
            release(r);
        release(noise);
        for (auto &s : slabs)
            vkFreeMemory(device, s.memory, nullptr);
    }
    // Pack the model's small resources into separate linear and optimal blocks.
    // No recycling before retirement: one allocation owner per temporal bundle.
    bool bind(Resource &r, const void *data = nullptr, size_t bytes = 0) {
        VkMemoryRequirements req{};
        if (r.image)
            vkGetImageMemoryRequirements(device, r.image, &req);
        else
            vkGetBufferMemoryRequirements(device, r.buffer, &req);
        const auto need = bytes ? (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t type = 0;
        while (type < memory.memoryTypeCount && (!(req.memoryTypeBits & (1u << type)) ||
                                                 (memory.memoryTypes[type].propertyFlags & need) != uint32_t(need)))
            ++type;
        if (type == memory.memoryTypeCount)
            return false;
        Slab *chosen = nullptr;
        VkDeviceSize offset = 0;
        for (auto &s : slabs) {
            if (s.type != type || s.image != bool(r.image))
                continue;
            const auto start = (s.used + req.alignment - 1) & ~(req.alignment - 1);
            if (start <= s.size && req.size <= s.size - start) {
                chosen = &s;
                offset = start;
                break;
            }
        }
        if (!chosen) {
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.memoryTypeIndex = type;
            ai.allocationSize = std::max<VkDeviceSize>(req.size, bytes ? 4u << 20 : 16u << 20);
            VkDeviceMemory m{};
            if (vkAllocateMemory(device, &ai, nullptr, &m) != VK_SUCCESS)
                return false;
            slabs.push_back({m, ai.allocationSize, 0, type, bool(r.image)});
            chosen = &slabs.back();
        }
        chosen->used = offset + req.size;
        if (r.image)
            return vkBindImageMemory(device, r.image, chosen->memory, offset) == VK_SUCCESS;
        if (vkBindBufferMemory(device, r.buffer, chosen->memory, offset) != VK_SUCCESS)
            return false;
        if (bytes) {
            void *ptr = nullptr;
            if (vkMapMemory(device, chosen->memory, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS)
                return false;
            auto *start = static_cast<uint8_t *>(ptr) + offset;
            std::memcpy(start, data, bytes);
            std::memset(start + bytes, 0, r.size - bytes);
            vkUnmapMemory(device, chosen->memory);
        }
        return true;
    }
    bool buffer(Resource &r, uint32_t n, const void *initial, size_t bytes) {
        if (!n || bytes > n || n > props.limits.maxStorageBufferRange)
            return false;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = r.size = n;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        return vkCreateBuffer(device, &info, nullptr, &r.buffer) == VK_SUCCESS && bind(r, initial, bytes);
    }
    bool view(Resource &r, bool array) {
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = r.image;
        info.format = array && r.fmt == VK_FORMAT_R8G8_SINT ? VK_FORMAT_R8G8_UINT : r.fmt;
        info.viewType = (array || r.range.layerCount > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        info.subresourceRange = r.range;
        if (info.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        return vkCreateImageView(device, &info, nullptr, array ? &r.array : &r.view) == VK_SUCCESS;
    }
    bool image(Resource &r, uint32_t width, uint32_t height, uint32_t layers, VkFormat fmt, bool storage) {
        if (!width || !height || !layers || fmt == VK_FORMAT_UNDEFINED || layers > props.limits.maxImageArrayLayers ||
            width > props.limits.maxImageDimension2D || height > props.limits.maxImageDimension2D)
            return false;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.extent = {width, height, 1};
        ci.format = fmt;
        ci.mipLevels = 1;
        ci.arrayLayers = layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage =
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | (storage ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
        if (fmt == VK_FORMAT_R8G8_SINT)
            ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        if (vkCreateImage(device, &ci, nullptr, &r.image) != VK_SUCCESS || !bind(r))
            return false;
        r.fmt = fmt;
        r.w = width;
        r.h = height;
        r.range.layerCount = layers;
        if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT)
            r.range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT)
            r.range.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
        return view(r, false);
    }
    void initialize(Resource &r) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.image = r.image;
        b.subresourceRange = r.range;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
    }
    bool pipeline(const Command &op) {
        if (pipelines.contains(op.id))
            return true;
        auto &p = pipelines[op.id];
        VkDescriptorSetLayoutBinding bindings[17]{};
        for (uint32_t i = 0; i < op.count; i++) {
            const auto &b = op.bindings[i];
            bindings[i] = {b.slot, VkDescriptorType(b.type), 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            if (b.type == VK_DESCRIPTOR_TYPE_SAMPLER && !p.sampler) {
                const auto *s = op.sampler;
                if (!s[1] || !s[2] || !s[3])
                    return false;
                VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                ci.magFilter = VkFilter((s[0] >> 2) & 1);
                ci.minFilter = VkFilter((s[0] >> 4) & 1);
                ci.mipmapMode = VkSamplerMipmapMode(s[0] & 1);
                ci.addressModeU = VkSamplerAddressMode(s[1] - 1);
                ci.addressModeV = VkSamplerAddressMode(s[2] - 1);
                ci.addressModeW = VkSamplerAddressMode(s[3] - 1);
                ci.mipLodBias = std::bit_cast<float>(s[4]);
                ci.minLod = std::bit_cast<float>(s[8]);
                ci.maxLod = std::bit_cast<float>(s[9]);
                ci.borderColor = VkBorderColor(s[7] * 2);
                if (vkCreateSampler(device, &ci, nullptr, &p.sampler) != VK_SUCCESS)
                    return false;
            }
        }
        VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
        set.bindingCount = op.count;
        set.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device, &set, nullptr, &p.set) != VK_SUCCESS)
            return false;
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, op.push_bytes};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &p.set;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(device, &layout, nullptr, &p.layout) != VK_SUCCESS)
            return false;
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = op.word_count * 4;
        module.pCode = op.words;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = p.layout;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.pName = "main";
        if (vkCreateShaderModule(device, &module, nullptr, &ci.stage.module) != VK_SUCCESS)
            return false;
        auto rc = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline);
        vkDestroyShaderModule(device, ci.stage.module, nullptr);
        return rc == VK_SUCCESS;
    }
    bool allocate(uint32_t index, bool array, const Tensor *tensors, size_t count) {
        if (index < 8)
            return true;
        if (index - 8 >= count)
            return false;
        const auto &t = tensors[index - 8];
        auto &r = resources[index];
        if (!r.buffer && !r.image) {
            r.uploaded = t.bytes != 0;
            if (t.format == 0)
                return buffer(r, t.w, t.data, t.bytes);
            if (!image(r, t.w, t.h, t.layers, format(t.format), !t.bytes))
                return false;
            if (t.bytes && (noise.buffer || t.bytes != 1024 || t.w != 32 || t.h != 32 || t.format != 61 ||
                            !buffer(noise, uint32_t(t.bytes), t.data, t.bytes)))
                return false;
        }
        if (array && r.range.layerCount == 1 && !r.array)
            return view(r, true);
        return true;
    }
    bool record(const Tensor *tensors, size_t count, const Command *ops, size_t n) {
        if (count) {
            if (!pipelines.empty())
                return false;
            for (size_t j = 0; j < n; ++j) {
                const auto &op = ops[j];
                if (!op.id) {
                    if (!allocate(op.groups[0], false, tensors, count))
                        return false;
                    continue;
                }
                if (op.count > 17 || op.push_bytes > 204 || !pipeline(op))
                    return false;
                for (unsigned i = 0; i < op.count; ++i) {
                    const auto &b = op.bindings[i];
                    if (!allocate(b.index, b.array, tensors, count))
                        return false;
                }
            }
            return true;
        }
        if (!cmd || pipelines.empty()) return false;
        if (!announced) {
            for (auto &[i, r] : resources) {
                if (r.buffer) {
                    if (!r.uploaded)
                        vkCmdFillBuffer(cmd, r.buffer, 0, VK_WHOLE_SIZE, 0);
                    continue;
                }
                initialize(r);
                if (r.uploaded) {
                    VkBufferImageCopy copy{};
                    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.imageExtent = {r.w, r.h, 1};
                    vkCmdCopyBufferToImage(cmd, noise.buffer, r.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
                } else {
                    VkClearColorValue zero{};
                    vkCmdClearColorImage(cmd, r.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &r.range);
                }
            }
            std::fprintf(stderr, "vkx: XeFG graph %zu kernels, %zu resources in %zu slabs\n", pipelines.size(),
                         resources.size(), slabs.size());
        }
        for (size_t j = 0; j < n; ++j) {
            const auto &op = ops[j];
            barrier(cmd);
            if (!op.id) {
                auto it = resources.find(op.groups[0]);
                if (it == resources.end() || !it->second.buffer)
                    return false;
                vkCmdFillBuffer(cmd, it->second.buffer, 0, VK_WHOLE_SIZE, 0);
                continue;
            }
            auto found = pipelines.find(op.id);
            if (found == pipelines.end() || op.count > 17 || op.push_bytes > 204)
                return false;
            for (unsigned axis = 0; axis < 3; ++axis)
                if (op.groups[axis] > props.limits.maxComputeWorkGroupCount[axis])
                    return false;
            auto &p = found->second;
            VkWriteDescriptorSet writes[17]{};
            VkDescriptorImageInfo images[17]{};
            VkDescriptorBufferInfo buffers[17]{};
            for (unsigned i = 0; i < op.count; ++i) {
                const auto &b = op.bindings[i];
                auto &dest = writes[i];
                dest.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                dest.dstBinding = b.slot;
                dest.descriptorCount = 1;
                dest.descriptorType = VkDescriptorType(b.type);
                auto it = resources.find(b.index);
                if (b.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || b.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
                    if (it == resources.end() || !it->second.buffer)
                        return false;
                    buffers[i] = {it->second.buffer, 0, it->second.size};
                    dest.pBufferInfo = &buffers[i];
                } else {
                    dest.pImageInfo = &images[i];
                    images[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    if (b.type == VK_DESCRIPTOR_TYPE_SAMPLER) {
                        if (!p.sampler)
                            return false;
                        images[i].sampler = p.sampler;
                        continue;
                    }
                    if (b.index < 8)
                        images[i].imageView = external[b.index];
                    else if (it != resources.end())
                        images[i].imageView = b.array && it->second.array ? it->second.array : it->second.view;
                    if (!images[i].imageView)
                        return false;
                }
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, op.count, writes);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, op.push_bytes, op.push);
            vkCmdDispatch(cmd, op.groups[0], op.groups[1], op.groups[2]);
        }
        return true;
    }
};

XeFg::XeFg() : state_(std::make_unique<State>()) {}
XeFg::~XeFg() = default;
bool XeFg::installed() { return api.create && api.record && api.destroy; }
std::shared_ptr<XeFg> XeFg::create(VkPhysicalDevice gpu, VkDevice device, uint32_t rw, uint32_t rh, uint32_t w,
                                   uint32_t h, VkFormat color, VkFormat depth) {
    if (!installed() || !rw || !rh || !w || !h ||
        (color != VK_FORMAT_R8G8B8A8_UNORM && color != VK_FORMAT_A2B10G10R10_UNORM_PACK32) ||
        (depth != VK_FORMAT_D32_SFLOAT && depth != VK_FORMAT_D32_SFLOAT_S8_UINT && depth != VK_FORMAT_R32_SFLOAT))
        return {};
    auto fg = std::shared_ptr<XeFg>(new XeFg());
    auto &s = *fg->state_;
    s.device = device;
    s.w = w;
    s.h = h;
    s.rw = rw;
    s.rh = rh;
    s.color = color;
    s.depth = depth;
    vkGetPhysicalDeviceMemoryProperties(gpu, &s.memory);
    vkGetPhysicalDeviceProperties(gpu, &s.props);
    if (s.props.limits.maxPushConstantsSize < 204)
        return {};
    s.model =
        api.create(s.props.vendorID, s.props.deviceID, w, h, rw, rh, color == VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1);
    if (!s.model || !s.image(s.history[0], w, h, 1, color, false) || !s.image(s.history[1], rw, rh, 1, depth, false) ||
        !s.image(s.history[2], rw, rh, 1, VK_FORMAT_R16G16_SFLOAT, false))
        return {};
    // Create pipelines and tensors at Close, never in the submission loop.
    // The model takes both frames explicitly. The first pair is only a graph
    // description; no GPU commands or history updates are emitted for it.
    Frame dummy{8,1.1f,.1f,10000.f,{0,0},{float(rw),float(rh)}};
    Frame seed[2]{dummy,dummy};
    if (!api.record(s.model,seed,&s,[](void* state,const Tensor* t,size_t n,const Command* ops,size_t count)->int {
        return n && static_cast<State*>(state)->record(t,n,ops,count);
    })) return {};
    return fg;
}

bool XeFg::record(VkCommandBuffer cmd, const DlssFgEvalParams &p, std::string &why) {
    auto &s = *state_;
    auto &out = p.output_interpolated;
    const auto &c = p.backbuffer;
    if (s.failed || !cmd || !c.valid() || !out.valid() || !out.read_write || c.format != s.color ||
        out.format != s.color || c.width != s.w || c.height != s.h || out.width != s.w || out.height != s.h ||
        p.mv_jittered || !p.depth_inverted || !p.depth.valid() || p.depth.format != s.depth || p.depth.width < s.rw ||
        p.depth.height < s.rh || !p.motion_vectors.valid() || p.motion_vectors.format != VK_FORMAT_R16G16_SFLOAT ||
        p.motion_vectors.width < s.rw || p.motion_vectors.height < s.rh || p.depth_subrect_w != s.rw ||
        p.depth_subrect_h != s.rh || p.mv_subrect_w != s.rw || p.mv_subrect_h != s.rh || p.backbuffer_subrect_w ||
        p.backbuffer_subrect_h || p.depth_subrect_x || p.depth_subrect_y || p.mv_subrect_x || p.mv_subrect_y) {
        why = "XeFG: unsupported image, resolution or vector convention";
        return false;
    }
    s.cmd = cmd;
    Frame pair[2]{s.previous,
                  {8,
                   p.camera_fov,
                   p.camera_near,
                   p.camera_far,
                   {p.jitter_offset_x, p.jitter_offset_y},
                   {p.mv_scale_x, p.mv_scale_y}}};
    const bool reset = s.first || p.reset || s.last + 1 != p.backbuffer_frame_id;
    if (s.first)
        for (auto &r : s.history)
            s.initialize(r);
    if (!reset) {
        s.external[1] = s.history[0].view;
        s.external[2] = s.history[1].view;
        s.external[3] = s.history[2].view;
        s.external[4] = c.view;
        s.external[5] = p.depth.view;
        s.external[6] = p.motion_vectors.view;
        s.external[7] = out.view;
        auto consume = [](void *state, const Tensor *t, size_t n, const Command *ops, size_t count) -> int {
            return int(static_cast<State *>(state)->record(t, n, ops, count));
        };
        if (!api.record(s.model, pair, &s, consume)) {
            s.failed = true;
            why = "XeFG model or Vulkan recording failed";
            return false;
        }
        if (!s.announced) {
            std::fprintf(stderr, "vkx: XeFG dispatched\n");
            s.announced = true;
        }
    }
    barrier(cmd);
    const DlssImageResource *input[]{&c, &p.depth, &p.motion_vectors};
    for (int i = 0; i < 3; i++) {
        auto &r = s.history[i];
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {input[i]->subresource_range.aspectMask, 0, 0, 1};
        copy.extent = {r.w, r.h, 1};
        vkCmdCopyImage(cmd, input[i]->image, VK_IMAGE_LAYOUT_GENERAL, r.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        if (!i && reset)
            vkCmdCopyImage(cmd, c.image, VK_IMAGE_LAYOUT_GENERAL, out.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    }
    barrier(cmd);
    s.first = false;
    s.last = p.backbuffer_frame_id;
    s.previous = pair[1];
    return true;
}
} // namespace host::gfx
