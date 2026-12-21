#pragma once

#include "gfx/desc/root_signature.h"
#include "gfx/fssm_used_resources.h"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace host::gfx {

struct GraphicsPacketStage {
    VkShaderStageFlagBits stage;
    uint64_t hash;
    std::vector<uint32_t> spirv;
    std::string description;
    std::vector<std::pair<uint32_t, uint32_t>> specialization;
    uint32_t subgroup_size;
    bool full_subgroups;
    RootLayout root_signature;
    std::vector<uint8_t> container;
    uint32_t payload = 0; // requested index, resolved against the container when the packet is saved
};

struct GraphicsPacketPipeline {
    std::vector<GraphicsPacketStage> stages;
    ShaderUsedTableSlots used_slots;
    uint32_t root_flags = 0;
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
    std::vector<VkPipelineColorBlendAttachmentState> blends;
    VkPipelineRasterizationStateCreateInfo raster{};
    VkPipelineMultisampleStateCreateInfo multisample{};
    VkSampleMask sample_mask = ~0u;
    VkBool32 logic_enable = false;
    VkLogicOp logic_op = VK_LOGIC_OP_COPY;
    uint32_t patch_control_points = 0;
    int32_t depth_clip = -1;
    bool conservative_raster = false;
    bool exact_depth_bias = false;
};

struct GraphicsPacketCapture {
    enum class Launch { Draw, Indexed, Mesh, DrawIndirect, IndexedIndirect, MeshIndirect };
    struct Attachment {
        std::string image;
        VkAttachmentLoadOp load;
        VkAttachmentStoreOp store;
        VkClearValue clear;
    };
    std::shared_ptr<const GraphicsPacketPipeline> pipeline;
    Launch launch{};
    std::array<uint32_t, 5> args{};
    std::array<uint32_t, 38> push{};
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    VkRect2D area{};
    uint32_t layers = 1;
    std::vector<Attachment> colors;
    Attachment depth{}, stencil{};
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<uint32_t> vertex_slots;
    bool has_index = false;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    VkPipelineRasterizationStateCreateInfo raster{};
    VkPipelineDepthStencilStateCreateInfo depth_stencil{};
    std::array<float, 4> blend_constants{};
    VkExtent2D fragment_size{1, 1};

    uint32_t argument_words() const {
        switch (launch) {
        case Launch::Mesh:
        case Launch::MeshIndirect:
            return 3;
        case Launch::Indexed:
        case Launch::IndexedIndirect:
            return 5;
        default:
            return 4;
        }
    }
};

} // namespace host::gfx
